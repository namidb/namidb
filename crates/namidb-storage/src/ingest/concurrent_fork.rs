//! 3.6 fmw: the [`WriterSession`] side of concurrent write statements (see
//! [`crate::concurrent`]): forking, read-set notes, the write set, and the
//! validated apply.

use std::sync::atomic::AtomicU64;
use std::sync::Arc;

use namidb_core::{ConstraintKind, LabelId, NodeId, Schema, Value};

use super::{next_flush_lineage, ClaimState, PendingTypes, WriterSession};
use crate::concurrent::{
    adjacency_key, edge_footprint, edge_key, edge_scan_any_key, edge_type_scan_key, label_scan_key,
    node_key, node_removal_any_key, node_scan_any_key, property_key, ConcurrentConflict,
    ConcurrentLog, ConcurrentWriteSet, ForkState, StagedOp,
};
use crate::error::{Error, Result};
use crate::flush::{EdgeWriteRecord, NodeWriteRecord};
use crate::memtable::{MemKey, MemOp};
use crate::wal::WalSegment;

/// What a finished fork turned into.
#[derive(Debug)]
pub enum ForkOutcome {
    /// Ready to validate and apply.
    Ready(ConcurrentWriteSet),
    /// The statement read something its fork cannot describe (or would have
    /// had to populate an index with a scan): run it the pessimistic way.
    Unsupported(String),
}

/// Every unique-constraint value the new state of a node claims. Creating or
/// keeping such a value depends on no other node holding it, which is
/// exactly what a concurrent write of the same value changes.
fn unique_claims(
    out: &mut crate::concurrent::KeySet,
    schema: &Schema,
    labels: &[String],
    properties: &std::collections::BTreeMap<String, Value>,
) {
    for label in labels {
        if let Some(def) = schema.label(label) {
            for property in &def.properties {
                if !property.unique {
                    continue;
                }
                if let Some(key) = properties
                    .get(&property.name)
                    .and_then(|value| property_key(label, &property.name, value))
                {
                    out.insert(key);
                }
            }
        }
    }
    for constraint in schema.constraints() {
        if constraint.kind != ConstraintKind::Unique || !labels.contains(&constraint.label) {
            continue;
        }
        // A composite tuple is covered by its first member: any node that
        // equals the whole tuple equals that member too.
        if let Some(key) = constraint.properties.first().and_then(|first| {
            properties
                .get(first)
                .and_then(|value| property_key(&constraint.label, first, value))
        }) {
            out.insert(key);
        }
    }
}

impl WriterSession {
    /// The namespace's concurrent-write footprint log.
    pub fn concurrent_log(&self) -> &Arc<ConcurrentLog> {
        &self.concurrent_log
    }

    /// Whether this session is a concurrent-write fork.
    pub fn is_concurrent_fork(&self) -> bool {
        self.concurrent_fork.is_some()
    }

    /// Take a concurrent-write fork: a private session over this writer's
    /// committed and staged state that stages but never commits. Cheap (the
    /// memtables are persistent maps); call it under the writer lock and
    /// release the lock while the statement runs against the fork. The fork
    /// has its own, empty unique index; it never fills one with a label
    /// scan (see [`ForkOutcome::Unsupported`]).
    pub fn fork_for_concurrent_write(&self) -> Result<WriterSession> {
        if self.concurrent_fork.is_some() {
            return Err(Error::invariant("a concurrent-write fork cannot be forked"));
        }
        if self.poisoned {
            return Err(Error::Precondition(
                "writer session is poisoned; reopen it before writing".into(),
            ));
        }
        // A session still waiting for (or abandoned by) its writer claim
        // cannot apply what a fork stages: the caller runs pessimistically.
        if !self.is_claimed() {
            return Err(Error::Precondition(
                "writer session has not claimed the namespace yet".into(),
            ));
        }
        let ticket = self.concurrent_log.begin();
        let (generation, counts, claimants) =
            self.property_index_cache.snapshot_generation_and_cells();
        let fork = ForkState::new(ticket, generation, counts, claimants);
        let unique_index = Arc::new(crate::unique_index::UniqueConstraintIndex::new_for_fork(
            Arc::clone(&fork.flags),
            Arc::clone(&self.concurrent_log),
        ));
        Ok(WriterSession {
            manifest_store: self.manifest_store.clone(),
            wal_store: self.wal_store.clone(),
            fence: self.fence,
            current: self.current.clone(),
            memtable: self.memtable.clone(),
            published_memtable: Arc::clone(&self.published_memtable),
            next_lsn: self.next_lsn,
            durable_lsn: self.durable_lsn,
            dropped_batches: self.dropped_batches,
            next_wal_seq: self.next_wal_seq,
            pending: WalSegment::new(self.pending.seq),
            pending_payloads: Vec::new(),
            // The writer's staged rows (other requests' rows awaiting their
            // group commit) are part of the state the statement reads.
            staged_memtable: self.staged_memtable.clone(),
            pending_node_mutations: self.pending_node_mutations,
            adjacency_cache: self.adjacency_cache.clone(),
            node_cache: self.node_cache.clone(),
            sst_cache: self.sst_cache.clone(),
            property_index_cache: Arc::clone(&self.property_index_cache),
            unique_index,
            store: Arc::clone(&self.store),
            auto_snapshot_every: 0,
            commits_since_snapshot: 0,
            // A fork can never commit: `commit_batch` refuses a poisoned
            // session before any object-store write.
            poisoned: true,
            flush_lineage: next_flush_lineage(),
            staged_unique_overlay_rows_scanned: AtomicU64::new(0),
            // The fork reads this memtable version until it ends: rows a
            // flush releases meanwhile stay counted (`retire_memtable_rows`).
            memtable_pin: self.memtable_pin(),
            pending_types: PendingTypes::default(),
            // Unchecked: the writer checks the fork's rows as it stages them.
            node_keys: Default::default(),
            stored_value_report: None,
            label_dict: self.label_dict.clone(),
            // 3.6 fedge: the writer's staged parallel types (its overlay reads
            // must see those rows as parallel).
            pending_parallel_types: self.pending_parallel_types.clone(),
            // The fork's own rewrites count against its own cap.
            pending_parallel_bytes: 0,
            request_parallel_bytes: 0,
            edge_rows: Default::default(),
            open_report: self.open_report,
            // The fork never claims: it never commits (poisoned) and its
            // writes reach the store only through the claimed writer.
            claim: ClaimState::Claimed,
            fw1: Default::default(),
            concurrent_log: Arc::clone(&self.concurrent_log),
            concurrent_fork: Some(Box::new(fork)),
        })
    }

    /// Record that the statement's result depends on node `id` (found or
    /// not). A no-op on the writer.
    pub fn note_concurrent_node(&self, id: NodeId) {
        if let Some(fork) = &self.concurrent_fork {
            fork.note(node_key(id));
        }
    }

    /// Record that the statement's result depends on which nodes labelled
    /// `label` (any label when empty) hold `property = value`. NULL never
    /// matches and records nothing.
    pub fn note_concurrent_property(&self, label: &str, property: &str, value: &Value) {
        if let Some(fork) = &self.concurrent_fork {
            if let Some(key) = property_key(label, property, value) {
                fork.note(key);
            }
        }
    }

    /// Record that the statement's result depends on the relationships
    /// incident to node `id`.
    pub fn note_concurrent_adjacency(&self, id: NodeId) {
        if let Some(fork) = &self.concurrent_fork {
            fork.note(adjacency_key(id));
        }
    }

    /// Record that the statement's result depends on relationship
    /// `(edge_type, src, dst)`.
    pub fn note_concurrent_edge(&self, edge_type: &str, src: NodeId, dst: NodeId) {
        if let Some(fork) = &self.concurrent_fork {
            fork.note(edge_key(edge_type, src, dst));
        }
    }

    /// 3.6 c-call: record that the statement's result depends on every node
    /// labelled `label` (a search over the label, an algorithm projected on
    /// it). Any later write of a node that carries `label`, removes it, or
    /// deletes a node conflicts.
    pub fn note_concurrent_label_scan(&self, label: &str) {
        if let Some(fork) = &self.concurrent_fork {
            fork.note(label_scan_key(label));
            fork.note(node_removal_any_key());
        }
    }

    /// 3.6 c-call: record that the statement's result depends on every node
    /// (any label): any later node write conflicts.
    pub fn note_concurrent_node_scan(&self) {
        if let Some(fork) = &self.concurrent_fork {
            fork.note(node_scan_any_key());
        }
    }

    /// 3.6 c-call: record that the statement's result depends on every
    /// relationship of `edge_type` (`None`: of every type).
    pub fn note_concurrent_edge_scan(&self, edge_type: Option<&str>) {
        if let Some(fork) = &self.concurrent_fork {
            fork.note(match edge_type {
                Some(edge_type) => edge_type_scan_key(edge_type),
                None => edge_scan_any_key(),
            });
        }
    }

    /// 3.6 c-call: a node upsert is about to drop `labels` from a node (a
    /// `REMOVE n:L`). A staged row shows only the labels a node keeps, so
    /// the label scans it leaves are logged here: directly on the writer
    /// while forks are in flight, and on a fork into its write set, which
    /// logs them when it is applied.
    pub fn note_concurrent_label_removal(&self, labels: &[String]) {
        if labels.is_empty() {
            return;
        }
        match &self.concurrent_fork {
            Some(fork) => {
                let mut extra = fork
                    .extra_footprint
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                for label in labels {
                    extra.insert(label_scan_key(label));
                }
            }
            None => {
                if self.concurrent_log.logging() {
                    let keys: Vec<u64> = labels.iter().map(|l| label_scan_key(l)).collect();
                    self.concurrent_log.record(&keys);
                }
            }
        }
    }

    /// The statement read something a fork cannot describe: it must run the
    /// pessimistic way.
    pub fn note_concurrent_unsupported(&self, reason: &str) {
        if let Some(fork) = &self.concurrent_fork {
            fork.flags.mark_unsupported(reason.to_string());
        }
    }

    /// Why this fork cannot be applied, if it cannot.
    pub fn concurrent_unsupported(&self) -> Option<String> {
        self.concurrent_fork
            .as_ref()
            .and_then(|fork| fork.flags.unsupported())
    }

    /// Footprint of an edge write (the chokepoints call this).
    pub(super) fn log_concurrent_edge(&self, key: &MemKey) {
        if self.concurrent_fork.is_some() || !self.concurrent_log.logging() {
            return;
        }
        if let MemKey::Edge {
            edge_type,
            src,
            dst,
        } = key
        {
            let mut keys = Vec::with_capacity(3);
            edge_footprint(&mut keys, edge_type, *src, *dst);
            self.concurrent_log.record(&keys);
        }
    }

    /// Turn a finished fork into its write set: the staged operations, by
    /// label name, and the read set with every written key added. Consumes
    /// the fork.
    pub fn into_concurrent_write_set(mut self) -> Result<ForkOutcome> {
        // 3.6 c-edges: the fork's rows still in a scope are part of its set.
        self.settle_edge_rows()?;
        let Some(fork) = self.concurrent_fork.take() else {
            return Err(Error::invariant(
                "into_concurrent_write_set on a session that is not a fork",
            ));
        };
        if let Some(reason) = fork.flags.unsupported() {
            return Ok(ForkOutcome::Unsupported(reason));
        }
        let ForkState {
            ticket,
            reads,
            read_cap,
            extra_footprint,
            read_charge,
            memory,
            ..
        } = *fork;
        let extra_footprint: Vec<u64> = extra_footprint
            .into_inner()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .into_iter()
            .collect();
        let mut reads = reads
            .into_inner()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let payloads = std::mem::take(&mut self.pending_payloads);
        let schema = &self.current.manifest.schema;
        let mut ops = Vec::with_capacity(payloads.len());
        let mut bytes = 0usize;
        for (key, _lsn, op) in payloads {
            match (key, op) {
                (MemKey::Node { id }, MemOp::Upsert(payload)) => {
                    bytes += payload.len();
                    let mut record = NodeWriteRecord::decode(&payload)?;
                    let mut labels = Vec::with_capacity(record.labels.len());
                    for raw in &record.labels {
                        let name = self.label_dict.name(LabelId::new(*raw)).ok_or_else(|| {
                            Error::invariant(format!(
                                "staged node {id} references unknown label id {raw}"
                            ))
                        })?;
                        labels.push(name.to_string());
                    }
                    record.labels.clear();
                    // A full-record upsert replaces the version it read.
                    reads.insert(node_key(id));
                    unique_claims(&mut reads, schema, &labels, &record.properties);
                    ops.push(StagedOp::Node { id, labels, record });
                }
                (MemKey::Node { id }, MemOp::Tombstone) => {
                    // A delete depends on the node and (DETACH or not) on its
                    // relationships.
                    reads.insert(node_key(id));
                    reads.insert(adjacency_key(id));
                    ops.push(StagedOp::NodeTombstone { id });
                }
                (
                    MemKey::Edge {
                        edge_type,
                        src,
                        dst,
                    },
                    op,
                ) => {
                    // The relationship replaces the version it read, and its
                    // endpoints must still exist.
                    reads.insert(edge_key(&edge_type, src, dst));
                    reads.insert(node_key(src));
                    reads.insert(node_key(dst));
                    match op {
                        MemOp::Upsert(payload) => {
                            bytes += payload.len();
                            let record = EdgeWriteRecord::decode(&payload)?;
                            ops.push(StagedOp::Edge {
                                edge_type,
                                src,
                                dst,
                                record,
                            });
                        }
                        MemOp::Tombstone => ops.push(StagedOp::EdgeTombstone {
                            edge_type,
                            src,
                            dst,
                        }),
                    }
                }
            }
        }
        if reads.len() > read_cap {
            return Ok(ForkOutcome::Unsupported("read set over its cap".into()));
        }
        // 3.6 c-write: the written keys joined the read set.
        read_charge.set(reads.len());
        // Only the fork's own parallel types: the writer's were cloned in.
        let parallel_types = self
            .pending_parallel_types
            .iter()
            .filter(|edge_type| {
                ops.iter()
                    .any(|op| matches!(op, StagedOp::Edge { edge_type: t, .. } if t == *edge_type))
            })
            .cloned()
            .collect();
        Ok(ForkOutcome::Ready(ConcurrentWriteSet {
            ticket,
            reads,
            ops,
            bytes,
            parallel_types,
            extra_footprint,
            read_charge,
            held_bytes: memory.staged_held(),
            counters: crate::deferred_counters::current(),
        }))
    }

    /// Whether `set` still validates: nothing it read was written since its
    /// fork. Stages nothing; [`Self::apply_concurrent_write_set`] validates
    /// again under the same writer hold.
    pub fn validate_concurrent_write_set(
        &self,
        set: &ConcurrentWriteSet,
    ) -> std::result::Result<(), ConcurrentConflict> {
        if !Arc::ptr_eq(set.ticket.log(), &self.concurrent_log) {
            return Err(ConcurrentConflict::Epoch);
        }
        set.ticket.validate(&set.reads)
    }

    /// Validate `set` against every write staged since its fork and, when
    /// nothing it read changed, stage its operations through the ordinary
    /// chokepoints (in their original order). `Ok(Err(conflict))` stages
    /// nothing: re-run the statement on a fresh fork. An `Err` from staging
    /// leaves a partial prefix staged: roll the request back. The caller
    /// holds the writer lock and commits afterwards as for any statement.
    pub fn apply_concurrent_write_set(
        &mut self,
        set: &ConcurrentWriteSet,
    ) -> Result<std::result::Result<usize, ConcurrentConflict>> {
        if self.concurrent_fork.is_some() {
            return Err(Error::invariant(
                "a concurrent write set is applied to the writer, not to a fork",
            ));
        }
        // 3.6 c-edges: no write-operator scope is open on the writer while a
        // set is applied; rows a cancelled statement left behind are dropped
        // (its request failed). A statement in progress holds the writer
        // mutably, so none of its rows can be here.
        self.abandon_unfinished_edge_rows();
        if let Err(conflict) = self.validate_concurrent_write_set(set) {
            return Ok(Err(conflict));
        }
        // 3.6 fedge: the rows below include parallel relationship rows of
        // these types; the next commit flags them in the manifest. Flagged
        // before staging so a partial prefix is never under-flagged.
        for edge_type in &set.parallel_types {
            self.pending_parallel_types.insert(edge_type.clone());
        }
        for op in &set.ops {
            match op {
                StagedOp::Node { id, labels, record } => {
                    self.upsert_node_with_labels(labels.iter().cloned(), *id, record)?;
                }
                StagedOp::NodeTombstone { id } => {
                    self.tombstone_node("", *id)?;
                }
                StagedOp::Edge {
                    edge_type,
                    src,
                    dst,
                    record,
                } => {
                    self.upsert_edge(edge_type.clone(), *src, *dst, record)?;
                    // 3.6 review: the fork's rewritten parallel rows count
                    // against this batch's staged-bytes cap too.
                    if crate::parallel_edges::is_parallel_properties(&record.properties) {
                        if let Some((_, _, MemOp::Upsert(payload))) = self.pending_payloads.last() {
                            let len = payload.len();
                            self.note_parallel_bytes(len);
                        }
                    }
                }
                StagedOp::EdgeTombstone {
                    edge_type,
                    src,
                    dst,
                } => {
                    self.tombstone_edge(edge_type.clone(), *src, *dst)?;
                }
            }
        }
        // 3.6 c-call: the label scans the fork's `REMOVE n:L` left.
        if !set.extra_footprint.is_empty() && self.concurrent_log.logging() {
            self.concurrent_log.record(&set.extra_footprint);
        }
        crate::concurrent::note_applied(set.ops.len());
        // 3.6 c-write (FMW-7): the attempt's route counters count now that
        // its work is applied.
        if let Some(counters) = &set.counters {
            counters.publish();
        }
        Ok(Ok(set.ops.len()))
    }
}
