//! Topology reads of parallel-relationship types from maintained
//! multiplicity metadata (3.6 c-edges, DMS-4; the format and its upkeep are
//! in [`crate::parallel_meta`]).
//!
//! A topology-only read of a flagged type runs the plain route (manifest
//! counts, CSR, partner lists, which see one entry per physical row) and
//! then gives each row its relationships: the pairs a sidecar or a staged /
//! memtable row names are resolved to their winning version once, in one
//! batched point probe, and a winner the sidecars list under its exact
//! `(src, dst, lsn)` stands for that many relationships. Nothing decodes a
//! property stream. When a flagged type's metadata is incomplete (an older
//! build flagged it and the backfill has not run yet), disabled or
//! unreadable, these return `None` and the caller keeps the property-path
//! reroute.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use namidb_core::NodeId;
use object_store::path::Path;
use object_store::ObjectStoreExt as _;

use super::{EdgeView, Snapshot};
use crate::error::{Error, Result};
use crate::flush::EdgeWriteRecord;
use crate::manifest::SstKind;
use crate::memtable::MemOp;
use crate::parallel_meta::{self, ParTable};
use crate::sst::edges::EdgeDirection;

type Pair = (NodeId, NodeId);

/// Approximate retained bytes of one pair in an ordered set or map.
const CANDIDATE_BYTES: usize = 64;

/// Parsed sidecars of a flagged type's forward SSTs.
pub(crate) struct ParallelTables(Vec<Arc<ParTable>>);

impl ParallelTables {
    fn names_pair(&self, pair: &Pair) -> bool {
        self.0
            .iter()
            .any(|table| table.names_pair(pair.0.as_bytes(), pair.1.as_bytes()))
    }

    fn ordinals_at(&self, pair: &Pair, lsn: u64) -> Option<Vec<u32>> {
        self.0.iter().find_map(|table| {
            table
                .find(pair.0.as_bytes(), pair.1.as_bytes(), lsn)
                .map(|entry| entry.ordinals.to_vec())
        })
    }
}

/// A memtable / staged winner's relationships: `None` when the winner is a
/// tombstone or one relationship at ordinal 0.
fn mem_ordinals(op: &MemOp) -> Result<Option<Vec<u32>>> {
    match op {
        MemOp::Upsert(payload) if parallel_meta::may_hold_reserved(payload) => {
            let record = EdgeWriteRecord::decode(payload)?;
            Ok(parallel_meta::live_ordinals(record.properties)?.filter(|o| o.as_slice() != [0]))
        }
        _ => Ok(None),
    }
}

/// One slim view per relationship of `base`'s row.
fn push_instances(base: EdgeView, ordinals: &[u32], out: &mut Vec<EdgeView>) {
    for &ordinal in ordinals {
        let mut view = base.clone();
        view.ordinal = ordinal;
        out.push(view);
    }
}

/// `NAMIDB_PARALLEL_EDGE_META_NARROW_MAX_BYTES` (default 2 MiB, 3.6
/// cf-edges, PE-3): sidecar bytes one single-pair or single-node read may
/// fetch. Past it (tables not in the process cache) that read takes the
/// property path, which costs what the node's own rows cost, instead of
/// fetching and parsing the whole type's sidecars for one node. `0` lifts
/// the limit (the earlier behaviour).
pub const PARALLEL_EDGE_META_NARROW_MAX_BYTES_ENV: &str =
    "NAMIDB_PARALLEL_EDGE_META_NARROW_MAX_BYTES";

const DEFAULT_NARROW_MAX_BYTES: u64 = 2 << 20;

fn narrow_max_bytes() -> Option<u64> {
    let budget = std::env::var(PARALLEL_EDGE_META_NARROW_MAX_BYTES_ENV)
        .ok()
        .and_then(|raw| raw.trim().parse::<u64>().ok())
        .unwrap_or(DEFAULT_NARROW_MAX_BYTES);
    (budget > 0).then_some(budget)
}

impl Snapshot<'_> {
    /// The sidecars of `edge_type`'s forward SSTs, or `None` when they do
    /// not describe every reserved row of the type. For whole-type reads
    /// (one per query); the parsed tables are charged to the query's memory
    /// hook.
    pub(crate) async fn parallel_tables(&self, edge_type: &str) -> Result<Option<ParallelTables>> {
        self.load_parallel_tables(edge_type, None).await
    }

    /// [`Self::parallel_tables`] for a read of one pair or one node (3.6
    /// cf-edges, PE-3): `None` (the caller's property path) when the tables
    /// not already cached exceed [`PARALLEL_EDGE_META_NARROW_MAX_BYTES_ENV`].
    pub(crate) async fn parallel_tables_narrow(
        &self,
        edge_type: &str,
    ) -> Result<Option<ParallelTables>> {
        self.load_parallel_tables(edge_type, narrow_max_bytes())
            .await
    }

    async fn load_parallel_tables(
        &self,
        edge_type: &str,
        fetch_budget: Option<u64>,
    ) -> Result<Option<ParallelTables>> {
        if !parallel_meta::enabled() {
            return Ok(None);
        }
        let manifest = &self.manifest.manifest;
        let maintained = manifest.parallel_edge_meta.contains_key(edge_type);
        let mut tables = Vec::new();
        let mut to_fetch: Vec<(String, &str, u64)> = Vec::new();
        for &idx in self
            .manifest
            .index
            .scope_descriptors(SstKind::EdgesFwd, edge_type)
        {
            let desc = &manifest.ssts[idx];
            let Some(index) = parallel_meta::descriptor(desc) else {
                if maintained {
                    // This build writes the sidecar for every SST holding a
                    // reserved row: none here.
                    continue;
                }
                return Ok(None);
            };
            let absolute = self.absolute_object_path(&index.path);
            if let Some(table) = parallel_meta::cached_table(&absolute) {
                tables.push(table);
                continue;
            }
            to_fetch.push((absolute, index.path.as_str(), index.size_bytes));
        }
        if let Some(budget) = fetch_budget {
            let bytes: u64 = to_fetch.iter().map(|(_, _, size)| *size).sum();
            if bytes > budget {
                parallel_meta::note_narrow_fallback();
                return Ok(None);
            }
        }
        let mut meter = crate::cancel::RetainMeter::new();
        for (absolute, relative, size) in to_fetch {
            crate::cancel::check()?;
            match self.fetch_parallel_table(&absolute, size).await {
                Ok(table) => {
                    meter.add(table.approx_bytes())?;
                    let table = Arc::new(table);
                    parallel_meta::remember_table(&absolute, table.clone());
                    tables.push(table);
                }
                Err(error) if super::optional_accelerator_fallback(&error) => {
                    tracing::warn!(
                        path = %relative,
                        error = %error,
                        "parallel relationship metadata unavailable; using the property path"
                    );
                    return Ok(None);
                }
                Err(error) => return Err(error),
            }
        }
        Ok(Some(ParallelTables(tables)))
    }

    async fn fetch_parallel_table(&self, absolute: &str, size: u64) -> Result<ParTable> {
        let bytes = self
            .store
            .get(&Path::from(absolute))
            .await?
            .bytes()
            .await
            .map_err(Error::from)?;
        if bytes.len() as u64 != size {
            return Err(Error::Corrupted {
                path: absolute.to_string(),
                detail: format!(
                    "parallel relationship metadata is {} bytes, manifest says {size}",
                    bytes.len()
                ),
            });
        }
        ParTable::decode(absolute, &bytes)
    }

    /// Resolve `candidates` (pairs with no memtable / staged version) to
    /// their winning SST version and record those that stand for anything
    /// but one ordinal-0 relationship.
    async fn resolve_parallel_candidates(
        &self,
        edge_type: &str,
        tables: &ParallelTables,
        candidates: Vec<Pair>,
        out: &mut BTreeMap<Pair, Vec<u32>>,
    ) -> Result<()> {
        if candidates.is_empty() {
            return Ok(());
        }
        parallel_meta::note_resolved(candidates.len());
        let winners = self
            .batch_edge_point_lookup_via_sst(edge_type, &candidates, false)
            .await?;
        for (pair, winner) in candidates.into_iter().zip(winners) {
            if let Some(view) = winner {
                if let Some(ordinals) = tables.ordinals_at(&pair, view.lsn) {
                    out.insert(pair, ordinals);
                }
            }
        }
        Ok(())
    }

    /// Every live pair of `edge_type` whose row stands for anything but one
    /// ordinal-0 relationship, with its live ordinals; `None` without usable
    /// metadata.
    pub(crate) async fn parallel_ordinals_of_type(
        &self,
        edge_type: &str,
    ) -> Result<Option<BTreeMap<Pair, Vec<u32>>>> {
        let Some(tables) = self.parallel_tables(edge_type).await? else {
            parallel_meta::note_fallback();
            return Ok(None);
        };
        let mut out = BTreeMap::new();
        let mut in_memory: BTreeSet<Pair> = BTreeSet::new();
        let keys: Vec<Pair> = self
            .edge_mem_entries_for_type(edge_type)
            .filter_map(|(key, _)| match key {
                crate::memtable::MemKey::Edge { src, dst, .. } => Some((*src, *dst)),
                _ => None,
            })
            .collect();
        for (index, pair) in keys.into_iter().enumerate() {
            if index % crate::cancel::CHECK_STRIDE == 0 {
                crate::cancel::check()?;
            }
            if !in_memory.insert(pair) {
                continue;
            }
            if let Some(entry) = self.edge_mem_entry(edge_type, pair.0, pair.1) {
                if let Some(ordinals) = mem_ordinals(&entry.op)? {
                    out.insert(pair, ordinals);
                }
            }
        }
        // 3.6 cf-edges (PE-3): the candidate set and the answer are charged
        // to the query's memory hook.
        let mut meter = crate::cancel::RetainMeter::new();
        let mut candidates: BTreeSet<Pair> = BTreeSet::new();
        for (index, entry) in tables
            .0
            .iter()
            .flat_map(|table| table.entries.iter())
            .enumerate()
        {
            if index % crate::cancel::CHECK_STRIDE == 0 {
                crate::cancel::check()?;
            }
            let pair = (
                NodeId::from_uuid(uuid::Uuid::from_bytes(entry.src)),
                NodeId::from_uuid(uuid::Uuid::from_bytes(entry.dst)),
            );
            if !in_memory.contains(&pair) && candidates.insert(pair) {
                // The set entry, and the answer's entry with its ordinals.
                meter.add(2 * CANDIDATE_BYTES + entry.ordinals.len() * 4)?;
            }
        }
        self.resolve_parallel_candidates(
            edge_type,
            &tables,
            candidates.into_iter().collect(),
            &mut out,
        )
        .await?;
        parallel_meta::note_answer();
        Ok(Some(out))
    }

    /// Give each row of a topology result its relationships (one view per
    /// live ordinal). Rows that still carry their properties (memtable
    /// sourced) are expanded from them.
    pub(crate) async fn expand_parallel_topology(
        &self,
        edge_type: &str,
        tables: &ParallelTables,
        edges: Vec<EdgeView>,
    ) -> Result<Vec<EdgeView>> {
        let mut ordinals: BTreeMap<Pair, Vec<u32>> = BTreeMap::new();
        let mut candidates: BTreeSet<Pair> = BTreeSet::new();
        for edge in &edges {
            if crate::parallel_edges::is_parallel_properties(&edge.properties) {
                continue;
            }
            let pair = (edge.src, edge.dst);
            if let Some(entry) = self.edge_mem_entry(edge_type, pair.0, pair.1) {
                if let Some(found) = mem_ordinals(&entry.op)? {
                    ordinals.insert(pair, found);
                }
                continue;
            }
            if tables.names_pair(&pair) {
                candidates.insert(pair);
            }
        }
        self.resolve_parallel_candidates(
            edge_type,
            tables,
            candidates.into_iter().collect(),
            &mut ordinals,
        )
        .await?;
        let mut out = Vec::with_capacity(edges.len());
        for edge in edges {
            if crate::parallel_edges::is_parallel_properties(&edge.properties) {
                crate::parallel_edges::expand_into(edge, &mut out)?;
                continue;
            }
            match ordinals.get(&(edge.src, edge.dst)) {
                Some(found) => push_instances(edge, found, &mut out),
                None => out.push(edge),
            }
        }
        parallel_meta::note_answer();
        Ok(out)
    }

    /// Live relationship count of each pair (0 when it holds none) from the
    /// metadata; `None` without usable metadata.
    pub(crate) async fn parallel_instance_counts(
        &self,
        edge_type: &str,
        pairs: &[Pair],
    ) -> Result<Option<Vec<u64>>> {
        let Some(tables) = self.parallel_tables_narrow(edge_type).await? else {
            parallel_meta::note_fallback();
            return Ok(None);
        };
        parallel_meta::note_answer();
        let winners = self
            .batch_edge_point_lookup_via_sst(edge_type, pairs, false)
            .await?;
        parallel_meta::note_resolved(pairs.len());
        let mut out = Vec::with_capacity(pairs.len());
        for (pair, winner) in pairs.iter().zip(winners) {
            let Some(winner) = winner else {
                out.push(0);
                continue;
            };
            let ordinals = match self.edge_mem_entry(edge_type, pair.0, pair.1) {
                Some(entry) => mem_ordinals(&entry.op)?,
                None => tables.ordinals_at(pair, winner.lsn),
            };
            out.push(ordinals.map_or(1, |o| o.len() as u64));
        }
        Ok(Some(out))
    }

    /// Every live relationship of `edge_type` from `src` to `dst`, identity
    /// only (empty properties, one view per ordinal). For a type without
    /// usable metadata this is
    /// [`Self::lookup_edge_instances_via_sst`] (the property path).
    pub async fn lookup_edge_instances_topology(
        &self,
        edge_type: &str,
        src: NodeId,
        dst: NodeId,
    ) -> Result<Vec<EdgeView>> {
        let slim = |ordinal: u32, lsn: u64| EdgeView {
            edge_type: edge_type.to_string(),
            src,
            dst,
            properties: BTreeMap::new(),
            lsn,
            ordinal,
        };
        if !self.edge_type_has_parallel_rows(edge_type) {
            let found = self.contains_edge_via_sst(edge_type, src, dst).await?;
            return Ok(found.then(|| slim(0, 0)).into_iter().collect());
        }
        let Some(tables) = self.parallel_tables_narrow(edge_type).await? else {
            parallel_meta::note_fallback();
            return self
                .lookup_edge_instances_via_sst(edge_type, src, dst)
                .await;
        };
        parallel_meta::note_answer();
        if let Some(entry) = self.edge_mem_entry(edge_type, src, dst) {
            if matches!(entry.op, MemOp::Tombstone) {
                return Ok(Vec::new());
            }
            let lsn = entry.lsn;
            return Ok(match mem_ordinals(&entry.op)? {
                Some(ordinals) => ordinals.into_iter().map(|o| slim(o, lsn)).collect(),
                None => vec![slim(0, lsn)],
            });
        }
        let Some(winner) = self
            .batch_edge_point_lookup_via_sst(edge_type, &[(src, dst)], false)
            .await?
            .pop()
            .flatten()
        else {
            return Ok(Vec::new());
        };
        parallel_meta::note_resolved(1);
        Ok(match tables.ordinals_at(&(src, dst), winner.lsn) {
            Some(ordinals) => ordinals.into_iter().map(|o| slim(o, winner.lsn)).collect(),
            None => vec![slim(0, winner.lsn)],
        })
    }

    /// Every live relationship of `edge_type` incident to `node` in
    /// `direction`, identity only, one view per relationship: the partner
    /// list plus the multiplicity metadata. Without usable metadata, the
    /// row path ([`Self::out_edges_via_sst`] / [`Self::in_edges_via_sst`]).
    pub async fn identity_edge_instances_via_sst(
        &self,
        edge_type: &str,
        node: NodeId,
        direction: EdgeDirection,
    ) -> Result<Vec<EdgeView>> {
        let tables = if self.edge_type_has_parallel_rows(edge_type) {
            match self.parallel_tables_narrow(edge_type).await? {
                Some(tables) => Some(tables),
                None => {
                    parallel_meta::note_fallback();
                    return Ok(match direction {
                        EdgeDirection::Forward => self.out_edges_via_sst(edge_type, node).await?,
                        EdgeDirection::Inverse => self.in_edges_via_sst(edge_type, node).await?,
                    }
                    .edges);
                }
            }
        } else {
            None
        };
        let edges: Vec<EdgeView> = self
            .sorted_partners_via_sst(edge_type, node, direction)
            .await?
            .into_iter()
            .map(|partner| {
                let (src, dst) = match direction {
                    EdgeDirection::Forward => (node, partner),
                    EdgeDirection::Inverse => (partner, node),
                };
                EdgeView {
                    edge_type: edge_type.to_string(),
                    src,
                    dst,
                    properties: BTreeMap::new(),
                    lsn: 0,
                    ordinal: 0,
                }
            })
            .collect();
        match tables {
            Some(tables) => {
                self.expand_parallel_topology(edge_type, &tables, edges)
                    .await
            }
            None => Ok(edges),
        }
    }
}
