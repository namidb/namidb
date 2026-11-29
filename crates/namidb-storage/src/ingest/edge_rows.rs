//! 3.6 c-edges: the writer's read-modify-write path for relationship rows.
//!
//! Every relationship of one `(type, src, dst)` pair lives in one physical
//! row ([`crate::parallel_edges`]), so `CREATE`, `SET r`, `REMOVE r.p` and
//! `DELETE r` on a pair read the row, change one relationship and write the
//! row back. Done one relationship at a time that costs a committed-state
//! snapshot (a manifest clone) and a point read per relationship, and a
//! re-encoded, re-staged copy of the whole row per relationship: n
//! relationships created on one pair in one statement staged O(n^2) bytes.
//!
//! A write operator opens a *scope* ([`WriterSession::begin_edge_row_scope`])
//! around its row loop:
//!
//! * [`WriterSession::preload_edge_rows`] answers the rows of all the pairs
//!   the operator will touch at once: from this cache, then from the staged
//!   batch (memory only), then with ONE committed snapshot and one filtered
//!   pass per edge type (fence and bloom first; for `CREATE` an existence
//!   probe that reads no property, and properties only for the pairs that
//!   already hold a relationship).
//! * Each relationship write then changes the cached, decoded row in place.
//!   A pair with no relationship takes the 3.5.5 path at once (one plain
//!   upsert, nothing re-read).
//! * [`WriterSession::end_edge_row_scope`] (and every chunk boundary through
//!   [`WriterSession::settle_edge_rows`]) stages each changed row once.
//!
//! Outside a scope every call is a scope of its own (the earlier immediate
//! behaviour, minus the overlay snapshot: the staged batch is read first and
//! committed state only when the batch holds nothing for the pair).
//!
//! Safety of the deferral: a row changed in a scope is staged before the
//! batch is sealed or committed, before a request scope opens or closes,
//! before a fork is taken or applied, and is dropped (never staged) when the
//! batch or request is rolled back or discarded. A direct write of the same
//! key ([`WriterSession::upsert_edge`] / [`WriterSession::tombstone_edge`])
//! supersedes the cached row. Readers that run while a scope holds changed
//! rows ([`WriterSession::overlay_snapshot`], [`WriterSession::staged_edge`])
//! see them, so a read can never miss one.
//!
//! `NAMIDB_EDGE_ROW_BATCH=0` turns scopes and preloads off: every
//! relationship write reads and stages its row on its own.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicU64, Ordering};

use namidb_core::NodeId;

use super::{StagedValue, WriterSession};
use crate::error::{Error, Result};
use crate::flush::EdgeWriteRecord;
use crate::memtable::{MemKey, MemOp, MemtableSnapshot};
use crate::parallel_edges::{self, ParallelRow};
use crate::read::EdgeView;

/// `NAMIDB_EDGE_ROW_BATCH` (default on): `0` turns off write-operator scopes,
/// batched relationship-row preloads and the bloom-first existence probe.
pub const EDGE_ROW_BATCH_ENV: &str = "NAMIDB_EDGE_ROW_BATCH";

/// `NAMIDB_EDGE_ROW_SCOPE_MAX_ROWS` (default 65536): distinct pairs one scope
/// keeps decoded; past it the changed rows are staged and the cache restarts.
pub const EDGE_ROW_SCOPE_MAX_ROWS_ENV: &str = "NAMIDB_EDGE_ROW_SCOPE_MAX_ROWS";

const DEFAULT_MAX_ROWS: usize = 65_536;

/// `NAMIDB_EDGE_ROW_SCOPE_MAX_BYTES` (default 32 MiB, 3.6 cf-edges PE-4):
/// estimated decoded bytes one scope keeps; past it the changed rows are
/// staged (where the staged-bytes caps apply) and the cache restarts, and
/// a preload stops hydrating (the rest is read row by row). `0` lifts the
/// bound (the earlier behaviour, rows only).
pub const EDGE_ROW_SCOPE_MAX_BYTES_ENV: &str = "NAMIDB_EDGE_ROW_SCOPE_MAX_BYTES";

const DEFAULT_MAX_BYTES: usize = 32 << 20;

/// Pairs in the first committed read of a bounded preload; later reads
/// are sized from the bytes per row seen so far, so one read overshoots
/// the bound by about one row.
const HYDRATE_FIRST_CHUNK: usize = 16;
const HYDRATE_MAX_CHUNK: usize = 4096;

static PRELOAD_BYTE_STOPS: AtomicU64 = AtomicU64::new(0);
static SCOPE_BYTE_SETTLES: AtomicU64 = AtomicU64::new(0);

/// `(preloads that stopped hydrating at the byte bound, scope settles the
/// byte bound forced)` since start (3.6 cf-edges).
pub fn edge_row_byte_bound_stats() -> (u64, u64) {
    (
        PRELOAD_BYTE_STOPS.load(Ordering::Relaxed),
        SCOPE_BYTE_SETTLES.load(Ordering::Relaxed),
    )
}

fn max_bytes() -> Option<usize> {
    let bound = std::env::var(EDGE_ROW_SCOPE_MAX_BYTES_ENV)
        .ok()
        .and_then(|raw| raw.trim().parse::<usize>().ok())
        .unwrap_or(DEFAULT_MAX_BYTES);
    (bound > 0).then_some(bound)
}

/// Estimated decoded bytes of a cached row.
fn row_bytes(row: &Option<ParallelRow>) -> usize {
    let Some(row) = row else {
        return 96;
    };
    let maps = row
        .primary
        .iter()
        .chain(row.extra.iter().map(|(_, map)| map))
        .fold(0usize, |acc, map| {
            acc.saturating_add(crate::mem_estimate::map_heap_bytes(map))
                .saturating_add(32)
        });
    maps.saturating_add(96)
}

/// `NAMIDB_EDGE_ROW_SETTLE_DROP_BATCH` (default on, 3.6 c-int2): `0` keeps
/// a batch staged after its seal-time relationship-row settle failed.
pub const SETTLE_DROP_BATCH_ENV: &str = "NAMIDB_EDGE_ROW_SETTLE_DROP_BATCH";

static SETTLE_DROPPED_BATCHES: AtomicU64 = AtomicU64::new(0);
static ABANDONED_UNFINISHED: AtomicU64 = AtomicU64::new(0);

/// `(batches dropped because a seal/commit settle failed, unfinished
/// statements whose unstaged relationship rows were dropped)` since start.
pub fn edge_row_settle_stats() -> (u64, u64) {
    (
        SETTLE_DROPPED_BATCHES.load(Ordering::Relaxed),
        ABANDONED_UNFINISHED.load(Ordering::Relaxed),
    )
}

/// Whether scopes and batched preloads are on ([`EDGE_ROW_BATCH_ENV`]).
pub fn edge_row_batch_enabled() -> bool {
    !crate::background::env_flag_off(EDGE_ROW_BATCH_ENV)
}

fn max_rows() -> usize {
    std::env::var(EDGE_ROW_SCOPE_MAX_ROWS_ENV)
        .ok()
        .and_then(|raw| raw.trim().parse::<usize>().ok())
        .filter(|n| *n >= 1)
        .unwrap_or(DEFAULT_MAX_ROWS)
}

type RowKey = (String, NodeId, NodeId);

/// What [`WriterSession::preload_edge_rows`] needs from committed state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EdgeRowPreload {
    /// `CREATE`: whether each pair holds a relationship (no property read);
    /// the full row only for the pairs that do.
    Existence,
    /// `SET` / `REMOVE` / `DELETE` of a relationship: the full row.
    Rows,
}

/// Counters of the relationship-row write path (per session, and
/// process-wide through [`edge_row_global_stats`]).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct EdgeRowStats {
    /// Committed-state snapshots this path built (each clones the manifest).
    pub snapshots: u64,
    /// Batched committed probes (one filtered pass per edge type each).
    pub probe_batches: u64,
    /// Pairs sent to those batched probes.
    pub probed_pairs: u64,
    /// Rows whose properties were read from committed state.
    pub hydrated_rows: u64,
    /// Single-pair committed reads outside a preload.
    pub point_reads: u64,
    /// Relationship writes answered by the scope cache.
    pub cache_hits: u64,
    /// Rows answered by the staged batch without a committed read.
    pub staged_hits: u64,
    /// Physical rows this path staged (each encoded once).
    pub rows_staged: u64,
}

static G_SNAPSHOTS: AtomicU64 = AtomicU64::new(0);
static G_PROBE_BATCHES: AtomicU64 = AtomicU64::new(0);
static G_PROBED_PAIRS: AtomicU64 = AtomicU64::new(0);
static G_HYDRATED: AtomicU64 = AtomicU64::new(0);
static G_POINT_READS: AtomicU64 = AtomicU64::new(0);
static G_CACHE_HITS: AtomicU64 = AtomicU64::new(0);
static G_STAGED_HITS: AtomicU64 = AtomicU64::new(0);
static G_ROWS_STAGED: AtomicU64 = AtomicU64::new(0);

/// Process-wide [`EdgeRowStats`] since start (the `/metrics` source).
pub fn edge_row_global_stats() -> EdgeRowStats {
    EdgeRowStats {
        snapshots: G_SNAPSHOTS.load(Ordering::Relaxed),
        probe_batches: G_PROBE_BATCHES.load(Ordering::Relaxed),
        probed_pairs: G_PROBED_PAIRS.load(Ordering::Relaxed),
        hydrated_rows: G_HYDRATED.load(Ordering::Relaxed),
        point_reads: G_POINT_READS.load(Ordering::Relaxed),
        cache_hits: G_CACHE_HITS.load(Ordering::Relaxed),
        staged_hits: G_STAGED_HITS.load(Ordering::Relaxed),
        rows_staged: G_ROWS_STAGED.load(Ordering::Relaxed),
    }
}

impl EdgeRowStats {
    fn add(&mut self, other: &EdgeRowStats) {
        self.snapshots += other.snapshots;
        self.probe_batches += other.probe_batches;
        self.probed_pairs += other.probed_pairs;
        self.hydrated_rows += other.hydrated_rows;
        self.point_reads += other.point_reads;
        self.cache_hits += other.cache_hits;
        self.staged_hits += other.staged_hits;
        self.rows_staged += other.rows_staged;
        G_SNAPSHOTS.fetch_add(other.snapshots, Ordering::Relaxed);
        G_PROBE_BATCHES.fetch_add(other.probe_batches, Ordering::Relaxed);
        G_PROBED_PAIRS.fetch_add(other.probed_pairs, Ordering::Relaxed);
        G_HYDRATED.fetch_add(other.hydrated_rows, Ordering::Relaxed);
        G_POINT_READS.fetch_add(other.point_reads, Ordering::Relaxed);
        G_CACHE_HITS.fetch_add(other.cache_hits, Ordering::Relaxed);
        G_STAGED_HITS.fetch_add(other.staged_hits, Ordering::Relaxed);
        G_ROWS_STAGED.fetch_add(other.rows_staged, Ordering::Relaxed);
    }
}

#[derive(Debug, Clone)]
struct CachedRow {
    /// `None`: the pair holds no live relationship (absent or tombstoned).
    row: Option<ParallelRow>,
    schema_version: u64,
    /// Changed since it was read or last staged.
    dirty: bool,
    /// A `CREATE` added or replaced a relationship (the row-size cap
    /// applies when it is staged).
    created: bool,
    /// 3.6 cf-edges: [`row_bytes`] when cached.
    bytes: usize,
}

/// Decoded relationship rows of the open write-operator scope.
#[derive(Debug, Default)]
pub(crate) struct EdgeRowCache {
    depth: u32,
    rows: BTreeMap<RowKey, CachedRow>,
    dirty: usize,
    settling: bool,
    stats: EdgeRowStats,
    /// 3.6 cf-edges (PE-4): estimated decoded bytes of `rows`.
    bytes: usize,
}

impl EdgeRowCache {
    fn mark_dirty(&mut self, key: &RowKey) {
        if let Some(entry) = self.rows.get_mut(key) {
            if !entry.dirty {
                entry.dirty = true;
                self.dirty += 1;
            }
        }
    }
}

fn row_key(edge_type: &str, src: NodeId, dst: NodeId) -> RowKey {
    (edge_type.to_string(), src, dst)
}

fn mem_key(key: &RowKey) -> MemKey {
    MemKey::Edge {
        edge_type: key.0.clone(),
        src: key.1,
        dst: key.2,
    }
}

impl WriterSession {
    /// Counters of this session's relationship-row write path.
    pub fn edge_row_stats(&self) -> EdgeRowStats {
        self.edge_rows.stats
    }

    fn note_edge_row_stats(&mut self, delta: EdgeRowStats) {
        self.edge_rows.stats.add(&delta);
    }

    /// Open a write-operator scope (see the module docs). Scopes nest; the
    /// outermost [`Self::end_edge_row_scope`] stages the changed rows.
    pub fn begin_edge_row_scope(&mut self) {
        if edge_row_batch_enabled() {
            self.edge_rows.depth = self.edge_rows.depth.saturating_add(1);
        }
    }

    /// Close a scope opened by [`Self::begin_edge_row_scope`]. The outermost
    /// close stages every changed row (one record per pair) and forgets the
    /// rest.
    pub fn end_edge_row_scope(&mut self) -> Result<()> {
        if self.edge_rows.depth == 0 {
            return self.settle_edge_rows();
        }
        self.edge_rows.depth -= 1;
        if self.edge_rows.depth == 0 {
            self.settle_edge_rows()
        } else {
            Ok(())
        }
    }

    fn edge_rows_scoped(&self) -> bool {
        self.edge_rows.depth > 0
    }

    /// Whether a scope holds rows changed but not staged yet.
    pub(crate) fn has_unstaged_edge_rows(&self) -> bool {
        self.edge_rows.dirty > 0
    }

    /// 3.6 cf-edges: types of the changed, unstaged rows that are parallel.
    pub(super) fn dirty_parallel_row_types(&self) -> BTreeSet<String> {
        if self.edge_rows.dirty == 0 {
            return BTreeSet::new();
        }
        self.edge_rows
            .rows
            .iter()
            .filter(|(_, cached)| {
                cached.dirty && cached.row.as_ref().is_some_and(ParallelRow::is_parallel)
            })
            .map(|((edge_type, _, _), _)| edge_type.clone())
            .collect()
    }

    /// Stage every changed cached row (one record each) and forget every
    /// cached row; the scope, if any, stays open. Returns the last LSN
    /// staged. A failure drops the rows not staged yet (the caller's
    /// statement fails and its request is rolled back).
    pub fn settle_edge_rows(&mut self) -> Result<()> {
        self.settle_edge_rows_lsn().map(|_| ())
    }

    fn settle_edge_rows_lsn(&mut self) -> Result<Option<u64>> {
        if self.edge_rows.rows.is_empty() {
            return Ok(None);
        }
        let rows = std::mem::take(&mut self.edge_rows.rows);
        self.edge_rows.dirty = 0;
        self.edge_rows.bytes = 0;
        self.edge_rows.settling = true;
        let mut staged = 0u64;
        let mut last = None;
        let mut result = Ok(());
        for ((edge_type, src, dst), cached) in rows {
            if !cached.dirty {
                continue;
            }
            match self.put_edge_row_payload(
                &edge_type,
                src,
                dst,
                cached.row,
                cached.schema_version,
                cached.created,
            ) {
                Ok(lsn) => {
                    staged += 1;
                    last = Some(lsn);
                }
                Err(error) => {
                    result = Err(error);
                    break;
                }
            }
        }
        self.edge_rows.settling = false;
        self.note_edge_row_stats(EdgeRowStats {
            rows_staged: staged,
            ..Default::default()
        });
        result.map(|()| last)
    }

    /// [`Self::settle_edge_rows`] at a seal or commit (3.6 c-int2). A
    /// settle that fails part-way has staged a prefix of the scope's rows
    /// and lost the rest, so the batch would hold part of a statement: the
    /// whole uncommitted batch is dropped (as every caller of a failed
    /// commit does) and the error returned, so a retry can never make that
    /// prefix durable. `NAMIDB_EDGE_ROW_SETTLE_DROP_BATCH=0` keeps the
    /// partial batch staged (the earlier 3.6 behaviour).
    pub(crate) fn settle_edge_rows_or_drop_batch(&mut self) -> Result<()> {
        match self.settle_edge_rows() {
            Ok(()) => Ok(()),
            Err(error) => {
                if !crate::background::env_flag_off(SETTLE_DROP_BATCH_ENV) {
                    SETTLE_DROPPED_BATCHES.fetch_add(1, Ordering::Relaxed);
                    tracing::warn!(
                        error = %error,
                        "relationship rows could not be staged at commit; the batch is dropped"
                    );
                    self.discard_batch();
                }
                Err(error)
            }
        }
    }

    /// Drop the rows a statement that never finished left in a scope,
    /// before the next statement stages anything on the writer (a request
    /// scope opens, or a concurrent write set is applied). A statement
    /// running on this writer holds it mutably, so nothing it is still
    /// writing can be here: the rows belong to a dropped (cancelled)
    /// statement whose request is rolled back. 3.6 c-int2: the types only
    /// those rows made parallel are recounted, so they do not stamp the
    /// next commit's format.
    pub(crate) fn abandon_unfinished_edge_rows(&mut self) {
        let dirty = self.has_unstaged_edge_rows();
        if dirty {
            ABANDONED_UNFINISHED.fetch_add(1, Ordering::Relaxed);
            tracing::warn!("dropping relationship rows a cancelled statement left unstaged");
        }
        self.abandon_edge_rows();
        if dirty {
            self.recount_parallel_staging(true);
        }
    }

    /// Forget every cached row without staging it (rollback / discard).
    pub(crate) fn abandon_edge_rows(&mut self) {
        self.edge_rows.rows.clear();
        self.edge_rows.dirty = 0;
        self.edge_rows.bytes = 0;
        self.edge_rows.depth = 0;
    }

    /// A direct write of `key` supersedes its cached row.
    pub(super) fn forget_cached_edge_row(&mut self, key: &MemKey) {
        if self.edge_rows.rows.is_empty() || self.edge_rows.settling {
            return;
        }
        if let MemKey::Edge {
            edge_type,
            src,
            dst,
        } = key
        {
            if let Some(old) = self.edge_rows.rows.remove(&(edge_type.clone(), *src, *dst)) {
                if old.dirty {
                    self.edge_rows.dirty -= 1;
                }
                self.edge_rows.bytes = self.edge_rows.bytes.saturating_sub(old.bytes);
            }
        }
    }

    fn insert_cached_row(&mut self, key: RowKey, mut row: CachedRow) -> Result<()> {
        row.bytes = row_bytes(&row.row);
        if !self.edge_rows.rows.contains_key(&key) {
            let over_rows = self.edge_rows.rows.len() >= max_rows();
            // 3.6 cf-edges (PE-4): decoded bytes are bounded too.
            let over_bytes = !self.edge_rows.rows.is_empty()
                && max_bytes()
                    .is_some_and(|bound| self.edge_rows.bytes.saturating_add(row.bytes) > bound);
            if over_rows || over_bytes {
                if over_bytes && !over_rows {
                    SCOPE_BYTE_SETTLES.fetch_add(1, Ordering::Relaxed);
                }
                // Bounded memory: stage what changed and start over.
                self.settle_edge_rows()?;
            }
        }
        let dirty = row.dirty;
        let bytes = row.bytes;
        if let Some(old) = self.edge_rows.rows.insert(key, row) {
            if old.dirty {
                self.edge_rows.dirty -= 1;
            }
            self.edge_rows.bytes = self.edge_rows.bytes.saturating_sub(old.bytes);
        }
        self.edge_rows.bytes = self.edge_rows.bytes.saturating_add(bytes);
        if dirty {
            self.edge_rows.dirty += 1;
        }
        Ok(())
    }

    /// The staged batch's state for `key`: `None` when the batch holds
    /// nothing for it, `Some(None)` for a staged tombstone.
    fn staged_edge_row(&self, key: &RowKey) -> Result<Option<(Option<ParallelRow>, u64)>> {
        match self
            .staged_memtable
            .get(&mem_key(key))
            .map(|entry| &entry.op)
        {
            Some(MemOp::Upsert(payload)) => {
                let record = EdgeWriteRecord::decode(payload)?;
                Ok(Some((
                    Some(ParallelRow::from_properties(record.properties)?),
                    record.schema_version,
                )))
            }
            Some(MemOp::Tombstone) => Ok(Some((None, 1))),
            None => Ok(None),
        }
    }

    /// Read `key` without the cache: staged batch first, committed state
    /// only when the batch holds nothing for it and `committed_absent` does
    /// not already prove committed state holds nothing.
    async fn read_edge_row_uncached(
        &mut self,
        key: &RowKey,
        committed_absent: bool,
    ) -> Result<(Option<ParallelRow>, u64)> {
        if let Some(found) = self.staged_edge_row(key)? {
            self.note_edge_row_stats(EdgeRowStats {
                staged_hits: 1,
                ..Default::default()
            });
            return Ok(found);
        }
        if committed_absent {
            return Ok((None, 1));
        }
        self.note_edge_row_stats(EdgeRowStats {
            snapshots: 1,
            point_reads: 1,
            ..Default::default()
        });
        let row = {
            let snapshot = self.snapshot();
            snapshot.lookup_edge_row_raw(&key.0, key.1, key.2).await?
        };
        Ok(match row {
            Some(view) => (Some(ParallelRow::from_properties(view.properties)?), 1),
            None => (None, 1),
        })
    }

    /// Make sure `key` is in the cache.
    async fn ensure_edge_row_cached(&mut self, key: &RowKey, committed_absent: bool) -> Result<()> {
        if self.edge_rows.rows.contains_key(key) {
            self.note_edge_row_stats(EdgeRowStats {
                cache_hits: 1,
                ..Default::default()
            });
            return Ok(());
        }
        let (row, schema_version) = self.read_edge_row_uncached(key, committed_absent).await?;
        self.insert_cached_row(
            key.clone(),
            CachedRow {
                row,
                schema_version,
                dirty: false,
                created: false,
                bytes: 0,
            },
        )
    }

    /// Answer the rows of every pair in `groups` (`(edge_type, pairs)`) for
    /// the open scope: from the cache, the staged batch, then ONE committed
    /// snapshot with one filtered pass per edge type. A no-op outside a
    /// scope. Pairs already answered cost nothing.
    pub async fn preload_edge_rows(
        &mut self,
        groups: &[(String, Vec<(NodeId, NodeId)>)],
        mode: EdgeRowPreload,
    ) -> Result<()> {
        if !self.edge_rows_scoped() {
            return Ok(());
        }
        let mut stats = EdgeRowStats::default();
        let mut need: Vec<(&str, Vec<(NodeId, NodeId)>)> = Vec::new();
        let mut staged_rows: Vec<(RowKey, Option<ParallelRow>, u64)> = Vec::new();
        for (edge_type, pairs) in groups {
            let mut rest: BTreeSet<(NodeId, NodeId)> = BTreeSet::new();
            for &(src, dst) in pairs {
                let key = row_key(edge_type, src, dst);
                if self.edge_rows.rows.contains_key(&key) || rest.contains(&(src, dst)) {
                    continue;
                }
                match self.staged_edge_row(&key)? {
                    Some((row, schema_version)) => {
                        stats.staged_hits += 1;
                        staged_rows.push((key, row, schema_version));
                    }
                    None => {
                        rest.insert((src, dst));
                    }
                }
            }
            if !rest.is_empty() {
                need.push((edge_type.as_str(), rest.into_iter().collect()));
            }
        }
        let mut loaded: Vec<(RowKey, Option<ParallelRow>)> = Vec::new();
        let mut loaded_bytes = 0usize;
        let mut hydrated = 0usize;
        if !need.is_empty() {
            stats.snapshots += 1;
            let snapshot = self.snapshot();
            for (edge_type, pairs) in &need {
                crate::cancel::check()?;
                stats.probe_batches += 1;
                stats.probed_pairs += pairs.len() as u64;
                let existing: Vec<(NodeId, NodeId)> = match mode {
                    EdgeRowPreload::Existence => {
                        let live = snapshot
                            .batch_contains_edges_via_sst(edge_type, pairs)
                            .await?;
                        let mut existing = Vec::new();
                        for (&(src, dst), live) in pairs.iter().zip(live) {
                            if live {
                                existing.push((src, dst));
                            } else {
                                loaded.push((row_key(edge_type, src, dst), None));
                            }
                        }
                        existing
                    }
                    EdgeRowPreload::Rows => pairs.clone(),
                };
                if existing.is_empty() {
                    continue;
                }
                // 3.6 cf-edges (PE-4): hydrate in chunks and stop at the
                // scope's byte bound; the pairs left are read row by row
                // when the operator reaches them (the cache settles first).
                let bound = max_bytes();
                let mut at = 0usize;
                while at < existing.len() {
                    let take = match bound {
                        None => existing.len() - at,
                        Some(bound) => {
                            let used = self.edge_rows.bytes.saturating_add(loaded_bytes);
                            if used > bound {
                                PRELOAD_BYTE_STOPS.fetch_add(1, Ordering::Relaxed);
                                break;
                            }
                            if hydrated == 0 || loaded_bytes == 0 {
                                HYDRATE_FIRST_CHUNK
                            } else {
                                let per_row = (loaded_bytes / hydrated).max(1);
                                ((bound - used) / per_row).clamp(1, HYDRATE_MAX_CHUNK)
                            }
                        }
                    };
                    let part = &existing[at..(at + take).min(existing.len())];
                    at += part.len();
                    crate::cancel::check()?;
                    stats.hydrated_rows += part.len() as u64;
                    let rows = snapshot.batch_lookup_edge_rows_raw(edge_type, part).await?;
                    for (&(src, dst), view) in part.iter().zip(rows) {
                        let row = match view {
                            Some(view) => Some(ParallelRow::from_properties(view.properties)?),
                            None => None,
                        };
                        loaded_bytes = loaded_bytes.saturating_add(row_bytes(&row));
                        hydrated += 1;
                        loaded.push((row_key(edge_type, src, dst), row));
                    }
                }
            }
        }
        self.note_edge_row_stats(stats);
        for (key, row, schema_version) in staged_rows {
            self.insert_cached_row(
                key,
                CachedRow {
                    row,
                    schema_version,
                    dirty: false,
                    created: false,
                    bytes: 0,
                },
            )?;
        }
        for (key, row) in loaded {
            self.insert_cached_row(
                key,
                CachedRow {
                    row,
                    schema_version: 1,
                    dirty: false,
                    created: false,
                    bytes: 0,
                },
            )?;
        }
        Ok(())
    }

    /// Run one relationship-row operation in the open scope, or in a scope
    /// of its own (staged at once) when none is open.
    fn begin_op_scope(&mut self) -> bool {
        if self.edge_rows_scoped() {
            false
        } else {
            self.edge_rows.depth = 1;
            true
        }
    }

    /// Close [`Self::begin_op_scope`]: an own scope stages its row now.
    /// Returns the LSN of a row staged by the close.
    /// A failed operation left nothing changed it did not stage itself, so
    /// the close is the same either way.
    fn end_op_scope(&mut self, own: bool) -> Result<Option<u64>> {
        if !own {
            return Ok(None);
        }
        self.edge_rows.depth = 0;
        self.settle_edge_rows_lsn()
    }

    /// `CREATE` one relationship. Returns `(lsn, ordinal)`; the LSN is 0 when
    /// the row waits in an open scope (it is staged when the scope closes).
    ///
    /// With parallel relationships on ([`crate::parallel_edges::enabled`],
    /// the default) an existing relationship of the same type between the
    /// same nodes is kept and the new one gets the next ordinal of the pair;
    /// a pair with no relationship takes the 3.5.5 blind upsert. With them
    /// off this is [`Self::upsert_edge`] (the 3.5.5 replace), except that a
    /// pair already holding parallel relationships keeps all but the first.
    /// `committed_absent`: the caller proved committed state holds no row for
    /// the pair (an endpoint was created by this statement, or a batched
    /// probe or MERGE miss said so), so only the staged batch is read.
    pub async fn create_edge(
        &mut self,
        edge_type: &str,
        src: NodeId,
        dst: NodeId,
        record: &EdgeWriteRecord,
        committed_absent: bool,
    ) -> Result<(u64, u32)> {
        Self::reject_reserved_edge_properties(record)?;
        let key = row_key(edge_type, src, dst);
        if !parallel_edges::enabled()
            && !self.edge_type_has_parallel_rows(edge_type)
            && !self.edge_rows.rows.contains_key(&key)
        {
            return Ok((
                self.upsert_edge(edge_type.to_string(), src, dst, record)?,
                0,
            ));
        }
        let own = self.begin_op_scope();
        let result = self
            .create_edge_cached(&key, record, committed_absent)
            .await;
        let staged = self.end_op_scope(own);
        let (lsn, ordinal) = result?;
        let staged = staged?;
        Ok((lsn.or(staged).unwrap_or(0), ordinal))
    }

    async fn create_edge_cached(
        &mut self,
        key: &RowKey,
        record: &EdgeWriteRecord,
        committed_absent: bool,
    ) -> Result<(Option<u64>, u32)> {
        self.ensure_edge_row_cached(key, committed_absent).await?;
        let enabled = parallel_edges::enabled();
        let entry = self
            .edge_rows
            .rows
            .get_mut(key)
            .ok_or_else(|| Error::invariant("relationship row missing from the scope cache"))?;
        let deferred = match entry.row.as_mut() {
            // The first relationship of the pair: the 3.5.5 upsert, below.
            None => None,
            Some(row) if row.is_empty() => None,
            Some(row) if !enabled => {
                if row.is_parallel() {
                    // 3.5.5 replace on a pair written while the knob was on:
                    // only ordinal 0 is replaced, the others stay.
                    row.primary = Some(record.properties.clone());
                    Some(0)
                } else {
                    None
                }
            }
            Some(row) => {
                let cap = parallel_edges::max_per_pair();
                if row.len() >= cap {
                    return Err(Error::precondition(format!(
                        "relationship limit reached: {cap} `{}` relationships already link \
                         these two nodes (NAMIDB_PARALLEL_EDGES_MAX_PER_PAIR)",
                        key.0
                    )));
                }
                let ordinal = row.push(record.properties.clone())?;
                parallel_edges::note_create(true);
                Some(ordinal)
            }
        };
        if let Some(ordinal) = deferred {
            entry.schema_version = entry.schema_version.max(record.schema_version);
            entry.created = true;
            self.edge_rows.mark_dirty(key);
            // The overlay must see the type as parallel at once.
            self.pending_parallel_types.insert(key.0.clone());
            return Ok((None, ordinal));
        }
        if enabled {
            parallel_edges::note_create(false);
        }
        let lsn = self.upsert_edge(key.0.clone(), key.1, key.2, record)?;
        self.insert_cached_row(
            key.clone(),
            CachedRow {
                row: Some(ParallelRow::single(record.properties.clone())),
                schema_version: record.schema_version,
                dirty: false,
                created: false,
                bytes: 0,
            },
        )?;
        Ok((Some(lsn), 0))
    }

    /// Replace the properties of relationship `ordinal` of the pair (`SET`,
    /// `REMOVE`, `MERGE ... ON MATCH SET`), keeping every other relationship
    /// of the pair. For an edge type that never held parallel rows this is
    /// exactly [`Self::upsert_edge`]. Returns the LSN (0 while the row waits
    /// in an open scope).
    pub async fn update_edge_instance(
        &mut self,
        edge_type: &str,
        src: NodeId,
        dst: NodeId,
        ordinal: u32,
        record: &EdgeWriteRecord,
    ) -> Result<u64> {
        Self::reject_reserved_edge_properties(record)?;
        let key = row_key(edge_type, src, dst);
        if ordinal == 0
            && !self.edge_type_has_parallel_rows(edge_type)
            && !self.edge_rows.rows.contains_key(&key)
        {
            return self.upsert_edge(edge_type.to_string(), src, dst, record);
        }
        let own = self.begin_op_scope();
        let result = self.update_edge_cached(&key, ordinal, record).await;
        let staged = self.end_op_scope(own);
        let lsn = result?;
        let staged = staged?;
        Ok(lsn.or(staged).unwrap_or(0))
    }

    async fn update_edge_cached(
        &mut self,
        key: &RowKey,
        ordinal: u32,
        record: &EdgeWriteRecord,
    ) -> Result<Option<u64>> {
        self.ensure_edge_row_cached(key, false).await?;
        let entry = self
            .edge_rows
            .rows
            .get_mut(key)
            .ok_or_else(|| Error::invariant("relationship row missing from the scope cache"))?;
        let plain = match entry.row.as_mut() {
            // As before: SET of relationship 0 of a pair with no row writes
            // the plain row.
            None if ordinal == 0 => true,
            None => {
                return Err(Error::precondition(
                    "the relationship was deleted earlier in this transaction",
                ))
            }
            Some(row) if ordinal == 0 && !row.is_parallel() => true,
            Some(row) => {
                if !row.set(ordinal, record.properties.clone()) {
                    return Err(Error::precondition(
                        "the relationship was deleted earlier in this transaction",
                    ));
                }
                false
            }
        };
        if !plain {
            entry.schema_version = entry.schema_version.max(record.schema_version);
            self.edge_rows.mark_dirty(key);
            return Ok(None);
        }
        let lsn = self.upsert_edge(key.0.clone(), key.1, key.2, record)?;
        self.insert_cached_row(
            key.clone(),
            CachedRow {
                row: Some(ParallelRow::single(record.properties.clone())),
                schema_version: record.schema_version,
                dirty: false,
                created: false,
                bytes: 0,
            },
        )?;
        Ok(Some(lsn))
    }

    /// `DELETE r`: remove exactly relationship `ordinal` of the pair. Returns
    /// whether it was live. For an edge type that never held parallel rows
    /// this is exactly [`Self::tombstone_edge`].
    pub async fn delete_edge_instance(
        &mut self,
        edge_type: &str,
        src: NodeId,
        dst: NodeId,
        ordinal: u32,
    ) -> Result<bool> {
        let key = row_key(edge_type, src, dst);
        if !self.edge_type_has_parallel_rows(edge_type) && !self.edge_rows.rows.contains_key(&key) {
            self.tombstone_edge(edge_type.to_string(), src, dst)?;
            return Ok(true);
        }
        let own = self.begin_op_scope();
        let result = self.delete_edge_cached(&key, ordinal).await;
        let staged = self.end_op_scope(own);
        let live = result?;
        staged?;
        Ok(live)
    }

    async fn delete_edge_cached(&mut self, key: &RowKey, ordinal: u32) -> Result<bool> {
        self.ensure_edge_row_cached(key, false).await?;
        let entry = self
            .edge_rows
            .rows
            .get_mut(key)
            .ok_or_else(|| Error::invariant("relationship row missing from the scope cache"))?;
        let Some(row) = entry.row.as_mut() else {
            return Ok(false);
        };
        if !row.remove(ordinal) {
            return Ok(false);
        }
        if row.is_empty() {
            entry.row = None;
        }
        self.edge_rows.mark_dirty(key);
        Ok(true)
    }

    /// How many relationships the physical row `(edge_type, src, dst)` holds
    /// as committed + staged (+ the open scope): 0 when absent, 1 for an
    /// ordinary row, the instance count for a parallel row.
    pub async fn edge_relationship_count(
        &self,
        edge_type: &str,
        src: NodeId,
        dst: NodeId,
    ) -> Result<u64> {
        let key = row_key(edge_type, src, dst);
        if let Some(cached) = self.edge_rows.rows.get(&key) {
            return Ok(cached.row.as_ref().map_or(0, |row| row.len() as u64));
        }
        if let Some((row, _)) = self.staged_edge_row(&key)? {
            return Ok(row.map_or(0, |row| row.len() as u64));
        }
        let snapshot = self.snapshot();
        match snapshot.lookup_edge_row_raw(edge_type, src, dst).await? {
            None => Ok(0),
            Some(view) => parallel_edges::instance_count(&view.properties),
        }
    }

    /// [`Self::staged_edge`] for one relationship of the pair.
    pub fn staged_edge_instance(
        &self,
        edge_type: &str,
        src: NodeId,
        dst: NodeId,
        ordinal: u32,
    ) -> Result<StagedValue<EdgeView>> {
        match self.staged_edge(edge_type, src, dst)? {
            StagedValue::Upsert(view) => {
                let mut out = Vec::new();
                parallel_edges::expand_into(view, &mut out)?;
                Ok(match out.into_iter().find(|v| v.ordinal == ordinal) {
                    Some(view) => StagedValue::Upsert(view),
                    None => StagedValue::Tombstone,
                })
            }
            other => Ok(other),
        }
    }

    /// The open scope's changed row for `(edge_type, src, dst)`, as
    /// [`Self::staged_edge`] reports it (reserved property included).
    pub(super) fn scoped_staged_edge(
        &self,
        edge_type: &str,
        src: NodeId,
        dst: NodeId,
    ) -> Option<StagedValue<EdgeView>> {
        if self.edge_rows.dirty == 0 {
            return None;
        }
        let cached = self.edge_rows.rows.get(&row_key(edge_type, src, dst))?;
        if !cached.dirty {
            return None;
        }
        Some(
            match cached.row.clone().and_then(ParallelRow::into_properties) {
                Some(properties) => StagedValue::Upsert(EdgeView {
                    edge_type: edge_type.to_string(),
                    src,
                    dst,
                    properties,
                    lsn: self.next_lsn,
                    ordinal: 0,
                }),
                None => StagedValue::Tombstone,
            },
        )
    }

    /// The RYOW overlay: the staged batch plus, when a scope holds changed
    /// rows (a read inside a write operator), those rows encoded on top.
    pub(super) fn overlay_view(&self) -> Result<MemtableSnapshot> {
        if self.edge_rows.dirty == 0 {
            return Ok(self.staged_memtable.snapshot_view());
        }
        let mut overlay = self.staged_memtable.clone();
        for (key, cached) in &self.edge_rows.rows {
            if !cached.dirty {
                continue;
            }
            let op = match cached.row.clone().and_then(ParallelRow::into_properties) {
                Some(properties) => MemOp::Upsert(
                    EdgeWriteRecord {
                        properties,
                        schema_version: cached.schema_version,
                    }
                    .encode()?,
                ),
                None => MemOp::Tombstone,
            };
            // Above every staged LSN; never allocated, so never durable.
            overlay.apply(mem_key(key), self.next_lsn, op);
        }
        Ok(overlay.snapshot_view())
    }

    /// [`Self::upsert_edge`] for embedded clients (Python `upsert_edge` and
    /// `merge_edges`, 3.6 gate FMT-4): refuses the reserved property name
    /// and never replaces a whole parallel row (that would delete every
    /// other relationship of the pair). On a pair holding parallel
    /// relationships it updates relationship 0, or adds the relationship
    /// when relationship 0 was deleted. A type without parallel rows is
    /// exactly [`Self::upsert_edge`].
    pub async fn upsert_edge_checked(
        &mut self,
        edge_type: &str,
        src: NodeId,
        dst: NodeId,
        record: &EdgeWriteRecord,
    ) -> Result<u64> {
        Self::reject_reserved_edge_properties(record)?;
        let key = row_key(edge_type, src, dst);
        if !self.edge_type_has_parallel_rows(edge_type) && !self.edge_rows.rows.contains_key(&key) {
            return self.upsert_edge(edge_type.to_string(), src, dst, record);
        }
        let row = match self.edge_rows.rows.get(&key) {
            Some(cached) => cached.row.clone(),
            None => self.read_edge_row_uncached(&key, false).await?.0,
        };
        match row {
            Some(row) if row.is_parallel() => {
                if row.primary.is_some() {
                    self.update_edge_instance(edge_type, src, dst, 0, record)
                        .await
                } else {
                    Ok(self
                        .create_edge(edge_type, src, dst, record, false)
                        .await?
                        .0)
                }
            }
            _ => self.upsert_edge(edge_type.to_string(), src, dst, record),
        }
    }
}
