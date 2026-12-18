//! Write side of the storage engine.
//!
//! A [`WriterSession`] owns the in-process state a single writer needs
//! to durably ingest mutations: WAL sequencing, batch building,
//! manifest CAS bumps, memtable application, snapshot handout. It is
//! the orchestration counterpart to [`crate::flush`] (memtable → SSTs)
//! and [`crate::recovery`] (WAL → memtable on cold start) and
//! [`crate::read::Snapshot`] (manifest-pinned query view).
//!
//! ## Loop
//!
//! 1. [`WriterSession::open`] either bootstraps the namespace or claims
//! it (bumping the epoch so any prior writer is fenced). It then
//! runs [`crate::recovery::recover_memtable`] against the current
//! manifest's WAL refs and seeds the in-process LSN + WAL-seq
//! counters from there.
//! 2. `upsert_node` / `tombstone_node` / `upsert_edge` / `tombstone_edge`
//! allocate a fresh LSN and append a [`WalEntry`] to the pending
//! batch in memory. These methods do NOT touch object storage and
//! do NOT mutate the memtable yet.
//! 3. [`WriterSession::commit_batch`] is the durability boundary:
//! a. Seal the pending WAL segment and PUT it with `PutMode::Create`.
//! b. Commit a new manifest version that records the segment under
//! `wal_segments` (CAS).
//! c. Only AFTER both succeed, apply the records to the live
//! memtable. ACK to the caller.
//! On any failure before the manifest CAS lands, the memtable
//! remains untouched and the caller can retry (the pending batch
//! is also preserved on PUT failure).
//! 4. [`WriterSession::flush`] runs [`crate::flush::flush`] against
//! the frozen memtable; on success it clears the WAL refs from
//! the new manifest version (existing behaviour) so future opens
//! won't replay obsolete WAL data.
//! 5. [`WriterSession::snapshot`] hands out a [`Snapshot<'_>`]
//! borrowing the live memtable and pinning the current manifest.
//!
//! ## What's deliberately not here
//!
//! - Auto-batching by time/size threshold. Callers explicitly invoke
//! `commit_batch`; auto-flush land later when the query layer
//! surfaces real workload patterns.
//! - Concurrent writer handover beyond `claim_writer`'s epoch bump.
//! Two simultaneous `open` calls each fence the other but the
//! resulting "ABA" dance is documented as a follow-up; for the
//! single-writer model it's correct.
//! - Background flush / compaction. The caller drives them manually.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, Weak};

use bytes::Bytes;
use object_store::ObjectStore;
use tracing::{debug, instrument};
use uuid::Uuid;

use namidb_core::{
    Constraint, ConstraintKind, DataType, LabelDef, LabelDictionary, NodeId, PropertyDef, Schema,
    Value,
};

use crate::adjacency::{shared_adjacency_cache, AdjacencyCache};
use crate::cache::{shared_sst_cache, SstCache};
use crate::compact::{
    install_prepared, prepare_compaction, CompactionBasis, CompactionOutcome, PreparedCompaction,
};
use crate::error::{Error, Result};
use crate::fence::WriterFence;
use crate::flush::{
    await_all_object_uploads, EdgeWriteRecord, FlushOutcome, NodeWriteRecord, ObjectUploadFuture,
};
use crate::manifest::{
    LoadedManifest, Manifest, ManifestStore, SstKind, SstLevel, TextIndexDescriptor,
    VectorIndexDescriptor, WalSegmentDescriptor,
};
use crate::memtable::{FrozenMemtable, MemKey, MemOp, Memtable, MemtableSnapshot};
use crate::node_cache::{shared_node_cache, NodeViewCache};
use crate::paths::NamespacePaths;
use crate::read::{EdgeView, NodeView, Snapshot};
use crate::recovery::{
    recover_memtable_with_snapshot, write_memtable_snapshot_for_manifest, MemtableSnapshotFile,
    WalEntry, WalOp,
};
use crate::search_lsm_flush::SearchSegmentLimit;
use crate::wal::{WalRecord, WalSegment, WalStore};

// 3.6 fddl: `DROP CONSTRAINT` (field item F1).
#[path = "drop_constraint.rs"]
mod drop_constraint;
pub use drop_constraint::DropConstraintTarget;
// 3.6 fw1: the commit path split into prepare / durable I/O / install, so a
// group commit can make a batch durable off the writer lock.
mod pipeline;
// 3.6 fmw: concurrent write statements (forks, write sets, validated apply).
mod concurrent_fork;
pub use concurrent_fork::ForkOutcome;
// 3.6: unique point seeds for every indexable key type.
mod unique_seed;
pub use pipeline::{
    set_staging_during_commit_cap_for_tests, staged_during_commit_bytes, staging_backlog_refusals,
    staging_during_commit_cap_bytes, staging_during_commit_total_cap_bytes,
};
pub use unique_seed::{
    unique_point_seed_any_type_enabled, unique_point_seed_any_type_stats, unique_population_scans,
    unique_scan_max_rows, unique_scan_projection_enabled, unique_staged_tracking_enabled,
    unique_staged_tracking_stats,
};
// 3.6
pub use pipeline::{set_staging_during_commit_total_cap_for_tests, staging_request_exemptions};
// 3.6 c-edges: batched, deferred relationship-row read-modify-write.
mod edge_rows;
// 3.6 cf-edges: parallel types of a batch and the rewritten-bytes caps.
mod parallel_staging;
pub use edge_rows::{
    edge_row_batch_enabled, edge_row_global_stats, edge_row_settle_stats, EdgeRowPreload,
    EdgeRowStats, EDGE_ROW_BATCH_ENV, EDGE_ROW_SCOPE_MAX_ROWS_ENV, SETTLE_DROP_BATCH_ENV,
};
pub use edge_rows::{edge_row_byte_bound_stats, EDGE_ROW_SCOPE_MAX_BYTES_ENV};
pub use parallel_staging::{
    parallel_staging_stats, PARALLEL_MAX_BATCH_STAGED_BYTES_ENV, PARALLEL_STAGED_PER_REQUEST_ENV,
    PARALLEL_TYPES_FROM_FOLD_ENV,
};
pub use pipeline::{
    group_commit_pipeline_enabled, pipeline_failures, pipelined_commits,
    records_staged_during_commit_io, unique_point_seed_enabled, unique_point_seeds, CommitWait,
};

/// Default number of commits between automatic memtable snapshots.
/// Zero disables auto-snapshotting; callers can still drive it manually
/// via [`WriterSession::write_memtable_snapshot_now`].
const DEFAULT_AUTO_SNAPSHOT_EVERY: u64 = 0;

/// Parse `NAMIDB_MEMTABLE_SNAPSHOT_EVERY` for the auto-snapshot cadence.
/// `0` (or unset) disables; any positive value `N` snapshots after
/// every `N` successful commits.
fn auto_snapshot_every() -> u64 {
    std::env::var("NAMIDB_MEMTABLE_SNAPSHOT_EVERY")
        .ok()
        .and_then(|v| v.parse::<u64>().ok())
        .unwrap_or(DEFAULT_AUTO_SNAPSHOT_EVERY)
}

/// The read-side caches one [`WriterSession`] attaches to every snapshot
/// it emits. [`WriterSession::open`] defaults to [`SessionCaches::shared`]
/// — the lazily-initialised PROCESS-WIDE instances — so N concurrent
/// namespaces hold one set of budgets instead of N (multi-tenant memory
/// safety). Per cache:
///
/// - [`SstCache`]: shared singleton. Keys are absolute object-store paths
///   (namespace-prefixed) and `(absolute path, row-group index)` tuples,
///   so tenants can never collide.
/// - [`NodeViewCache`] / [`AdjacencyCache`]: shared singletons. Their keys
///   embed the namespace prefix (see [`crate::node_cache::NodeCacheKey`] /
///   [`crate::adjacency::AdjacencyKey`]) because the bare
///   `(manifest_version, …)` tuples collide across tenants.
///
/// Hosts that need private instances — tests with tight budgets, or an
/// embedded process opening the SAME namespace prefix on two DIFFERENT
/// object stores (the one identity the namespace-prefixed keys cannot
/// distinguish) — construct their own and pass them to
/// [`WriterSession::open_with_caches`].
#[derive(Clone, Debug, Default)]
pub struct SessionCaches {
    pub sst_cache: Option<SstCache>,
    pub node_cache: Option<Arc<NodeViewCache>>,
    pub adjacency_cache: Option<Arc<AdjacencyCache>>,
}

impl SessionCaches {
    /// The process-wide shared instances (the [`WriterSession::open`]
    /// default). Each is `None` when its `NAMIDB_*` env knob disabled it
    /// at first use; budgets are read once and bound the whole process.
    pub fn shared() -> Self {
        Self {
            sst_cache: shared_sst_cache(),
            node_cache: shared_node_cache(),
            adjacency_cache: shared_adjacency_cache(),
        }
    }

    /// No caches at all. Every read pays the cold path; useful for benches
    /// and tests that must observe uncached behaviour deterministically.
    pub fn none() -> Self {
        Self::default()
    }
}

/// Weak registry of the reconstructible caches owned by live writer sessions.
///
/// These maps deliberately remain outside `NAMIDB_CACHE_MAX_BYTES`: they are
/// transactional/query-planning state rather than immutable shared-cache
/// entries, and evicting one at its own byte threshold would require
/// coordinating with an in-flight write. The process RSS governor can still
/// reclaim them safely at a pressure boundary. Weak handles ensure this
/// registry never extends a writer or snapshot lifetime.
#[derive(Debug)]
struct WriterLocalCacheHandles {
    property: Weak<crate::property_index::PropertyIndexCache>,
    unique: Weak<crate::unique_index::UniqueConstraintIndex>,
}

#[derive(Debug, Default)]
struct WriterLocalCacheRegistry {
    entries: Mutex<Vec<WriterLocalCacheHandles>>,
}

impl WriterLocalCacheRegistry {
    fn register(
        &self,
        property: &Arc<crate::property_index::PropertyIndexCache>,
        unique: &Arc<crate::unique_index::UniqueConstraintIndex>,
    ) {
        let mut entries = self
            .entries
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        // Namespace churn must not turn the weak registry itself into an
        // unbounded allocation between memory-pressure passes.
        entries
            .retain(|entry| entry.property.strong_count() > 0 || entry.unique.strong_count() > 0);
        entries.push(WriterLocalCacheHandles {
            property: Arc::downgrade(property),
            unique: Arc::downgrade(unique),
        });
    }

    fn clear(&self) {
        // Upgrade and prune under the registry lock, then release it before
        // potentially deallocating million-entry maps. Opening an unrelated
        // namespace must not wait on allocator work from this pressure pass.
        let live = {
            let mut entries = self
                .entries
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let registered = std::mem::take(&mut *entries);
            let mut retained = Vec::new();
            let mut live = Vec::with_capacity(registered.len());
            for entry in registered {
                let property = entry.property.upgrade();
                let unique = entry.unique.upgrade();
                let keep = property.is_some() || unique.is_some();
                if keep {
                    live.push((property, unique));
                    retained.push(entry);
                }
            }
            retained.shrink_to_fit();
            *entries = retained;
            live
        };
        for (property, unique) in live {
            if let Some(property) = property {
                // Pressure evicts corpus-sized maps and advances their logical
                // generation, but keeps the O(labels) exact-count vector hot.
                // Pinned snapshots may retain an already-cloned old map; the
                // generation bump prevents them from repopulating it. 3.7
                // o-uniq: the committed memtable's claimant maps stay when
                // they fit their budget (a pass changes no row).
                property.reset_for_memory_pressure();
            }
            if let Some(unique) = unique {
                // Safe with or without a staged overlay: the next probe
                // reconstructs from that exact overlay, while rollback over
                // an empty map is a no-op. Diagnostic counters intentionally
                // live outside `reset` and remain monotonic. 3.7 o-uniq: a
                // unique check in flight finishes on its seed first.
                unique.reset_for_memory_pressure();
            }
        }
    }

    #[cfg(test)]
    fn len(&self) -> usize {
        self.entries
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .len()
    }

    #[cfg(test)]
    fn capacity(&self) -> usize {
        self.entries
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .capacity()
    }
}

fn writer_local_cache_registry() -> &'static WriterLocalCacheRegistry {
    static REGISTRY: OnceLock<WriterLocalCacheRegistry> = OnceLock::new();
    REGISTRY.get_or_init(WriterLocalCacheRegistry::default)
}

/// Outcome of [`WriterSession::commit_batch`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CommitOutcome {
    /// Pending batch was empty; nothing was written.
    Empty,
    /// Segment durable + manifest committed + memtable applied.
    Committed {
        wal_seq: u64,
        last_lsn: u64,
        records: usize,
        manifest_version: u64,
    },
}

/// Last-write-wins state of one key in the writer-private, uncommitted batch.
///
/// `Untouched` is distinct from `Tombstone`: query execution uses that
/// distinction to refresh a materialized row from staged state without
/// falling through to immutable storage after a delete.
#[derive(Debug, Clone, PartialEq)]
pub enum StagedValue<T> {
    Untouched,
    Tombstone,
    Upsert(T),
}

/// Single-writer ingest session.
pub struct WriterSession {
    manifest_store: ManifestStore,
    wal_store: WalStore,
    fence: WriterFence,
    current: LoadedManifest,
    memtable: Memtable,
    /// Immutable snapshot of `memtable` taken at the last successful
    /// commit / flush / open. Readers consume it via `Arc` so multiple
    /// concurrent snapshots share the same allocation without locking
    /// the writer (RFC-021). Refreshed by [`Self::refresh_published`].
    published_memtable: Arc<MemtableSnapshot>,
    next_lsn: u64,
    /// Every record this session staged at or below this LSN is durable:
    /// recovered at open, advanced by each successful commit. Unlike
    /// `next_lsn - 1` it never covers records that were staged and then
    /// discarded. See [`Self::durable_lsn`].
    durable_lsn: u64,
    /// How many times staged records were dropped without being committed
    /// ([`Self::discard_batch`] of a non-empty batch, or a reopen). Carried
    /// across reopens. See [`Self::dropped_batches`].
    dropped_batches: u64,
    next_wal_seq: u64,
    pending: WalSegment,
    pending_payloads: Vec<(MemKey, u64, MemOp)>,
    /// Last-write-wins view of the uncommitted batch. Kept incrementally at
    /// staging time so [`Self::overlay_snapshot`] can clone the persistent
    /// `OrdMap` in O(1), rather than replaying every pending WAL payload on
    /// every correlated RYOW lookup (which made large UNWIND batches O(N²)).
    staged_memtable: Memtable,
    /// O(1) companion to `pending_has_node_mutations()`. Avoids walking the
    /// growing pending history for every overlay/index probe.
    pending_node_mutations: bool,
    /// Edge types this uncommitted batch wrote a parallel relationship row
    /// for. The commit records them in the manifest (and raises its format
    /// stamp) in the same CAS that makes the rows durable; the overlay sees
    /// them at once. See [`crate::parallel_edges`].
    pending_parallel_types: std::collections::BTreeSet<String>,
    /// Payload bytes of the parallel relationship rows staged in this
    /// uncommitted batch (every rewrite of a pair's row counts again: the
    /// batch keeps each version). Capped by
    /// [`crate::parallel_edges::max_staged_bytes`]; recounted from the
    /// surviving payloads whenever the batch is truncated.
    pending_parallel_bytes: usize,
    /// 3.6 cf-edges (PE-5): the part of [`Self::pending_parallel_bytes`] the
    /// current request staged (see `parallel_staging`).
    request_parallel_bytes: usize,
    /// 3.6 c-edges: decoded relationship rows of the open write-operator
    /// scope (see `edge_rows`).
    edge_rows: edge_rows::EdgeRowCache,
    /// CSR adjacency cache shared across every `Snapshot` this writer
    /// emits (RFC-018). By default the PROCESS-WIDE shared instance
    /// ([`crate::adjacency::shared_adjacency_cache`], keys embed the
    /// namespace); `None` when `NAMIDB_ADJACENCY=0` disabled it, in which
    /// case edge lookups walk the legacy SST path. The cache is
    /// `Arc`-shared so query bursts amortise the
    /// per-`(namespace, manifest_version, edge_type, direction)` build cost.
    adjacency_cache: Option<Arc<AdjacencyCache>>,
    /// Cross-snapshot NodeView cache (RFC-019). By default the
    /// PROCESS-WIDE shared instance
    /// ([`crate::node_cache::shared_node_cache`], keys embed the
    /// namespace); `None` when `NAMIDB_NODE_CACHE=0` disabled it. Attached
    /// to every `Snapshot` this writer emits; the 3-tier `lookup_node`
    /// consults it between the per-snapshot L1 and the L3 SST walk.
    node_cache: Option<Arc<NodeViewCache>>,
    /// Process-wide [`SstCache`] (namespace-safe by construction: keys are
    /// absolute object-store paths). Default ON since the cache
    /// now also stores decoded edge property streams, which IC07 at SF1
    /// surfaced as the dominant per-call cost of `edge_lookup_via_sst`.
    /// Set `NAMIDB_SST_CACHE=0` to disable.
    sst_cache: Option<SstCache>,
    /// Cross-snapshot lazy index over `(label, property) → value → NodeId`
    /// (RFC-pending). Always constructed (cheap empty map); the
    /// per-snapshot `Snapshot::lookup_node_by_property` populates it on
    /// the first miss and reuses it from every subsequent snapshot.
    /// Its logical generation advances only on node mutations or relevant
    /// schema/index changes. Edge-only commits and physical flushes preserve it.
    property_index_cache: Arc<crate::property_index::PropertyIndexCache>,
    /// Per-writer transactional index over declared-unique property values
    /// (committed + staged), consulted by [`Self::unique_probe`] so a
    /// constraint-bearing bulk write pays one label scan instead of one per
    /// row. Maintained by the node staging chokepoints
    /// (`upsert_node_with_labels` / `tombstone_node`). Successful commits and
    /// flushes preserve it: they change durability/representation but the
    /// staged chokepoints have already applied the exact logical mutations.
    /// Discard/reopen and external content attachment reset it.
    unique_index: Arc<crate::unique_index::UniqueConstraintIndex>,
    /// Object store handle kept around so [`Self::commit_batch`] can
    /// fire the auto-snapshot path without re-deriving it from the
    /// manifest store. Same `Arc` we hand `Snapshot::new`.
    store: Arc<dyn ObjectStore>,
    /// Auto-snapshot cadence resolved at `open` time. Zero disables.
    auto_snapshot_every: u64,
    /// Commits ago since the last successful snapshot write. Reset
    /// when a snapshot lands; bumped by every non-empty `commit_batch`.
    commits_since_snapshot: u64,
    /// Set when a `commit_batch` retry hits a terminal error it cannot
    /// resolve in-session (an orphan-WAL collision whose re-seq retry
    /// still loses the manifest CAS). The single-writer contract is to
    /// drop the session and reopen on a terminal commit error; this flag
    /// enforces it in code so a contract-violating re-entry issues no
    /// further object-store writes and mints no new orphan segments.
    /// Only a fresh [`Self::open`] clears it.
    poisoned: bool,
    /// Identity of the memtable/manifest lineage an off-lock flush ticket was
    /// cut from (see [`Self::begin_background_flush`]). Process-unique per
    /// session and replaced by every synchronous flush, so a ticket cut
    /// before a reopen or a synchronous flush can never be installed.
    flush_lineage: u64,
    /// Node rows decoded while the generic staged-aware unique String lookup
    /// reconciles an immutable point batch with the complete staged memtable.
    ///
    /// This is a diagnostic counter, not cache state. The query executor's
    /// bounded terminal `UNWIND ... MATCH ... SET` path starts from a clean
    /// transaction and must keep this flat while it updates thousands of wide
    /// nodes: it uses committed point batches plus a scalar, statement-local
    /// overlay instead of repeatedly walking all prior staged embeddings.
    staged_unique_overlay_rows_scanned: AtomicU64,
    /// 3.7: the live memtable's version, as concurrent-write forks hold it.
    /// A fork clones it when it starts; rows that later leave the live
    /// memtable (a flush installs) stay resident for as long as such a fork
    /// runs, and are counted in [`flush_rows_in_flight_bytes`] until then.
    memtable_pin: Arc<MemtablePin>,
    /// First value type written for each DDL placeholder
    /// ([`PropertyDef::type_pending`]); the next flush commits them.
    pending_types: PendingTypes,
    /// 3.8: distinct node property names, checked before a node is staged
    /// ([`crate::node_key_budget`]).
    node_keys: crate::node_key_budget::NodeKeyBudget,
    /// 3.8: what the open found among the rows replayed from the WAL that
    /// the current write checks would refuse (an earlier release
    /// acknowledged them). `None` when nothing.
    stored_value_report: Option<StoredValueReport>,
    /// 3.8: the walk over the rows replayed at open, while it runs on a
    /// thread of its own (see [`Self::settle_replay_scan`]).
    replay_scan: Option<std::thread::JoinHandle<ReplayedRowsScan>>,
    /// Namespace label dictionary. Seeded from the manifest at `open` and
    /// extended as `upsert_node*` interns new label names; stamped onto every
    /// committed manifest so a node's on-row `LabelId`s always resolve to names.
    label_dict: LabelDictionary,
    /// Where the open that created this session spent its time.
    open_report: OpenReport,
    /// Whether this session holds the writer claim (see
    /// [`Self::open_prepared`]).
    claim: ClaimState,
    /// 3.6 fw1 commit pipeline state (the batch in flight, point seeds).
    fw1: pipeline::PipelineState,
    /// 3.6 fmw: the namespace's footprint log of concurrent write statements
    /// (see [`crate::concurrent`]). Carried across a reopen.
    concurrent_log: Arc<crate::concurrent::ConcurrentLog>,
    /// 3.6 fmw: `Some` on a concurrent-write fork (never on the writer).
    concurrent_fork: Option<Box<crate::concurrent::ForkState>>,
}

/// Whether a [`WriterSession`] holds the writer claim of its namespace.
enum ClaimState {
    /// Claimed: the session's epoch fences every earlier writer.
    Claimed,
    /// Opened by [`WriterSession::open_prepared`] and not claimed yet. The
    /// session serves the loaded manifest and its WAL closure; the first
    /// mutating call claims first.
    Pending(Box<PendingClaim>),
    /// The caller gave up on the claim ([`WriterSession::abandon_claim`]);
    /// the session refuses every mutation and every reopen.
    Abandoned,
}

/// What [`WriterSession::complete_claim`] needs, kept from the open.
struct PendingClaim {
    yield_above: Option<crate::fence::Epoch>,
    /// Drawn at open, so a claim retried after a failure keeps its id.
    writer_id: Uuid,
    /// Open start, for [`OpenReport::total`].
    started: std::time::Instant,
    /// A claim that landed whose WAL listing then failed: the retry only
    /// lists again.
    landed: Option<(LoadedManifest, WriterFence, crate::manifest::ClaimReport)>,
}

/// Everything [`WriterSession::assemble`] builds a session from.
struct OpenParts {
    store: Arc<dyn ObjectStore>,
    manifest_store: ManifestStore,
    wal_store: WalStore,
    caches: SessionCaches,
    current: LoadedManifest,
    fence: WriterFence,
    recovered: crate::recovery::RecoveredMemtable,
    next_wal_seq: u64,
    property_index_generation: u64,
    report: OpenReport,
    claim: ClaimState,
}

/// 3.6: whether a deferred-claim open probes for a manifest body
/// past the loaded pointer and claims inline when one is there
/// (`NAMIDB_PREPARED_ORPHAN_PROBE`, default on).
fn prepared_orphan_probe_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        !std::env::var("NAMIDB_PREPARED_ORPHAN_PROBE")
            .is_ok_and(|raw| matches!(raw.trim(), "0" | "false" | "off" | "no"))
    })
}

/// The first WAL sequence above every listed segment (orphans included).
fn next_wal_seq_after(listed: &[crate::wal::WalSegmentRef]) -> u64 {
    listed.last().map(|r| r.seq.saturating_add(1)).unwrap_or(1)
}

/// 3.6: the lowest WAL seq a claim's listing must
/// look above: the highest segment `manifest` references (every segment at
/// or below it is either referenced or older, and only the highest one
/// matters). `None` (list the whole family, the 3.5 claim) when the manifest
/// references no segment or `NAMIDB_CLAIM_WAL_LIST=full`.
fn claim_wal_floor(manifest: &crate::manifest::Manifest) -> Option<u64> {
    if claim_lists_whole_wal() {
        return None;
    }
    manifest
        .wal_segments
        .iter()
        .map(|segment| segment.seq)
        .max()
}

/// `NAMIDB_CLAIM_WAL_LIST=full`: a claim lists the whole WAL family (the
/// 3.5 claim), with neither a floor nor a tail seek.
fn claim_lists_whole_wal() -> bool {
    static FULL: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FULL.get_or_init(|| {
        std::env::var("NAMIDB_CLAIM_WAL_LIST").is_ok_and(|raw| raw.trim() == "full")
    })
}

/// 3.6 r4-uniq (v4-wal-list-restart): how many manifest versions below
/// `manifest` a claim reads to find a WAL floor when `manifest` itself
/// references no segment (`NAMIDB_CLAIM_WAL_FLOOR_HISTORY`, default 6; `0`
/// lists the whole WAL family, the rc4 claim).
fn claim_wal_floor_history() -> u64 {
    static DEPTH: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *DEPTH.get_or_init(|| {
        std::env::var("NAMIDB_CLAIM_WAL_FLOOR_HISTORY")
            .ok()
            .and_then(|raw| raw.trim().parse::<u64>().ok())
            .unwrap_or(6)
    })
}

/// 3.6 r4-uniq (v4-wal-list-restart): a WAL floor for a claim over a
/// manifest that references no segment (everything flushed), read from the
/// nearest older manifest versions that do.
///
/// After a flush the manifest lists no WAL segment, so [`claim_wal_floor`]
/// had no floor and the claim LISTed the whole `wal/` family, which the
/// janitor keeps for the restore-point window (one object per commit, about
/// 8k on a namespace written for hours): about 10 s of blocked writes on an
/// open that replays nothing. Any floor is correct for the next seq: the
/// claim lists every segment above it and takes the next seq strictly
/// above both the floor and the highest one listed, so it is above every
/// visible segment either way; a floor taken from history only keeps the
/// seq sequence what it would have been. Versions are read newest first, a
/// few at a time; a version that is gone or unreadable is skipped, and with
/// no floor found the claim lists the whole family as before.
async fn history_wal_floor(
    manifest_store: &ManifestStore,
    manifest: &crate::manifest::Manifest,
) -> Option<u64> {
    use futures::StreamExt as _;
    let depth = claim_wal_floor_history();
    if depth == 0 || manifest.version == 0 {
        return None;
    }
    let lowest = manifest.version.saturating_sub(depth);
    let versions: Vec<u64> = (lowest..manifest.version).rev().collect();
    for chunk in versions.chunks(3) {
        let found: Vec<Option<u64>> = futures::stream::iter(chunk.iter().copied())
            .map(|version| async move {
                match manifest_store.load_manifest_at(version).await {
                    Ok(older) => claim_wal_floor(&older),
                    Err(_) => None,
                }
            })
            .buffered(chunk.len())
            .collect()
            .await;
        if let Some(floor) = found.into_iter().flatten().max() {
            HISTORY_WAL_FLOORS.fetch_add(1, Ordering::Relaxed);
            return Some(floor);
        }
    }
    None
}

static HISTORY_WAL_FLOORS: AtomicU64 = AtomicU64::new(0);

/// Claims that found their WAL floor in an older manifest version (see
/// [`history_wal_floor`]).
#[doc(hidden)]
pub fn history_wal_floors() -> u64 {
    HISTORY_WAL_FLOORS.load(Ordering::Relaxed)
}

/// How a claim found its next WAL seq (`wal_list_route` in the open log).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum WalListRoute {
    /// No listing (the claim has not run).
    #[default]
    None,
    /// Listed above the highest segment the claimed manifest references.
    Floor,
    /// The manifest references none: the highest segment was found with
    /// one-page probes ([`crate::wal::WalStore::seek_highest_segment`]).
    Seek,
    /// The seek could not conclude and listed the whole family.
    SeekFallback,
    /// Listed above a floor found in older manifest versions
    /// (`NAMIDB_WAL_TAIL_SEEK=off`).
    History,
    /// Listed the whole family.
    Full,
}

impl WalListRoute {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Floor => "floor",
            Self::Seek => "seek",
            Self::SeekFallback => "seek_fallback",
            Self::History => "history",
            Self::Full => "full",
        }
    }
}

/// What finding a claim's next WAL seq cost.
#[derive(Debug, Clone, Copy, Default)]
struct WalListing {
    route: WalListRoute,
    /// One-page LIST probes of a seek.
    probes: u32,
}

/// The next WAL seq above every visible segment, without a lower bound: a
/// tail seek where the store supports it, the whole family otherwise.
async fn next_wal_seq_unbounded(wal_store: &crate::wal::WalStore) -> Result<(u64, WalListing)> {
    if !claim_lists_whole_wal() && wal_store.tail_seek_applies() {
        let seek = wal_store.seek_highest_segment().await?;
        let route = if seek.fell_back {
            WalListRoute::SeekFallback
        } else {
            WalListRoute::Seek
        };
        let next = seek.highest.map_or(1, |seq| seq.saturating_add(1));
        return Ok((
            next,
            WalListing {
                route,
                probes: seek.probes,
            },
        ));
    }
    let listed = wal_store.list_segments().await?;
    Ok((
        next_wal_seq_after(&listed),
        WalListing {
            route: WalListRoute::Full,
            probes: 0,
        },
    ))
}

/// The next WAL seq for a claim over `manifest`, listing only above its
/// [`claim_wal_floor`]; with no floor, a tail seek (3.7) or, with
/// `NAMIDB_WAL_TAIL_SEEK=off`, a floor from older manifest versions.
async fn claim_next_wal_seq(
    wal_store: &crate::wal::WalStore,
    manifest_store: &ManifestStore,
    manifest: &crate::manifest::Manifest,
) -> Result<(u64, WalListing)> {
    let floor = match claim_wal_floor(manifest) {
        Some(floor) => Some((floor, WalListRoute::Floor)),
        None if !claim_lists_whole_wal() && wal_store.tail_seek_applies() => {
            // 3.7: the claimed manifest references no segment (a flushed
            // namespace). Its older versions may not either (claims and
            // maintenance commits of an idle namespace write none), and the
            // family the restore point window keeps can hold hundreds of
            // thousands of segments: find its highest one with a few
            // one-page probes instead.
            return next_wal_seq_unbounded(wal_store).await;
        }
        None => history_wal_floor(manifest_store, manifest)
            .await
            .map(|floor| (floor, WalListRoute::History)),
    };
    let listed = wal_store
        .list_segments_after(floor.map(|(seq, _)| seq))
        .await?;
    let from_floor = floor.map(|(seq, _)| seq.saturating_add(1)).unwrap_or(1);
    let route = floor.map_or(WalListRoute::Full, |(_, route)| route);
    Ok((
        next_wal_seq_after(&listed).max(from_floor),
        WalListing { route, probes: 0 },
    ))
}

/// The refusal a session without a usable claim gives a mutation.
fn claim_refusal(state: &ClaimState) -> Error {
    match state {
        ClaimState::Abandoned => Error::precondition(
            "the writer claim of this namespace session was abandoned; open the namespace again",
        ),
        _ => Error::precondition(
            "the writer claim of this namespace session is still pending; retry the write",
        ),
    }
}

/// Whether an open may create a namespace that has no manifest yet.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OpenBootstrap {
    /// Bootstrap an empty namespace (`manifest/v0.json`, `p0`).
    Create,
    /// Report the namespace as absent and write nothing.
    Never,
}

/// The session of an [`OpenBootstrap::Create`] open, which always yields one.
fn created(opened: Result<Option<WriterSession>>) -> Result<WriterSession> {
    opened?.ok_or_else(|| Error::invariant("a bootstrapping open returned no session"))
}

/// Where a namespace open spent its time, step by step. Logged with
/// "opened namespace writer" and exported by the server as
/// `namidb_namespace_open_seconds{phase}`.
#[derive(Debug, Clone, Copy, Default)]
pub struct OpenReport {
    /// How the current manifest pointer was found.
    pub route: crate::manifest::PointerResolveRoute,
    /// Until the current pointer was known.
    pub resolve: std::time::Duration,
    /// Reading the manifest body (overlaps `resolve` on the advisory route).
    pub body: std::time::Duration,
    /// Decoding the manifest body.
    pub parse: std::time::Duration,
    /// Memtable recovery: snapshot read and WAL replay.
    pub recover: std::time::Duration,
    /// The writer claim: format check, claim body PUT, pointer create and
    /// (inline) advisory PUT, over every claim round.
    pub claim: std::time::Duration,
    pub claim_body_put: std::time::Duration,
    pub claim_pointer_put: std::time::Duration,
    pub claim_advisory: std::time::Duration,
    pub claim_rounds: u32,
    pub claim_advisory_deferred: bool,
    /// LIST of the WAL directory after the claim.
    pub wal_list: std::time::Duration,
    /// How that listing found the next WAL seq.
    pub wal_list_route: WalListRoute,
    /// One-page LIST probes of a tail seek (0 for any other route).
    pub wal_list_probes: u32,
    /// From the start of the open until the session could serve reads.
    pub ready: std::time::Duration,
    /// From the start of the open until the writer claim landed.
    pub total: std::time::Duration,
    /// A fresh namespace was created instead of loaded.
    pub bootstrapped: bool,
    /// The session served reads before its claim (see
    /// [`WriterSession::open_prepared`]).
    pub deferred_claim: bool,
}

impl OpenReport {
    fn record_load(&mut self, load: &crate::manifest::LoadReport) {
        self.route = load.route;
        self.resolve = load.resolve;
        self.body = load.body;
        self.parse = load.parse;
    }

    fn record_wal_list(&mut self, listing: WalListing, elapsed: std::time::Duration) {
        self.wal_list = elapsed;
        self.wal_list_route = listing.route;
        self.wal_list_probes = listing.probes;
    }

    fn record_claim(&mut self, claim: &crate::manifest::ClaimReport, elapsed: std::time::Duration) {
        self.claim = elapsed;
        self.claim_body_put = claim.body_put;
        self.claim_pointer_put = claim.pointer_put;
        self.claim_advisory = claim.advisory;
        self.claim_rounds = claim.rounds;
        self.claim_advisory_deferred = claim.advisory_deferred;
    }

    fn log_opened(
        &self,
        paths: &NamespacePaths,
        wal_segments: usize,
        records_replayed: usize,
        used_snapshot: bool,
    ) {
        let ms = |d: std::time::Duration| d.as_millis() as u64;
        tracing::info!(
            namespace = %paths.namespace(),
            load_ms = ms(self.resolve.max(self.body) + self.parse),
            total_ms = ms(self.total),
            ready_ms = ms(self.ready),
            pointer_resolve = self.route.as_str(),
            resolve_ms = ms(self.resolve),
            body_ms = ms(self.body),
            parse_ms = ms(self.parse),
            recover_ms = ms(self.recover),
            claim_ms = ms(self.claim),
            claim_body_put_ms = ms(self.claim_body_put),
            claim_pointer_put_ms = ms(self.claim_pointer_put),
            claim_advisory_ms = ms(self.claim_advisory),
            claim_advisory_deferred = self.claim_advisory_deferred,
            claim_rounds = self.claim_rounds,
            wal_list_ms = ms(self.wal_list),
            wal_list_route = self.wal_list_route.as_str(),
            wal_list_probes = self.wal_list_probes,
            deferred_claim = self.deferred_claim,
            bootstrapped = self.bootstrapped,
            wal_segments,
            records_replayed,
            used_snapshot,
            "opened namespace writer"
        );
    }
}

impl std::fmt::Debug for WriterSession {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WriterSession")
            .field("manifest_version", &self.current.manifest.version)
            .field("epoch", &self.fence.epoch)
            .field("next_lsn", &self.next_lsn)
            .field("next_wal_seq", &self.next_wal_seq)
            .field("pending_records", &self.pending.records.len())
            .field("memtable_entries", &self.memtable.len())
            .finish()
    }
}

/// Cancellation guard for the destructive [`Memtable::freeze`] transition.
///
/// An async flush can be dropped without returning `Err` (HTTP timeout,
/// disconnected caller, aborted task). In that case ordinary error handling
/// never runs, so the frozen rows must be restored from [`Drop`] before the
/// writer mutex becomes available to another operation. The durable manifest
/// remains authoritative; restoring is safe even if cancellation raced an
/// ambiguous remote commit, because the next CAS/recovery reconciles the
/// session with the latest committed manifest.
struct FrozenMemtableRestoreGuard<'a> {
    memtable: &'a mut Memtable,
    published_memtable: &'a mut Arc<MemtableSnapshot>,
    frozen: Option<FrozenMemtable>,
}

impl<'a> FrozenMemtableRestoreGuard<'a> {
    fn new(
        memtable: &'a mut Memtable,
        published_memtable: &'a mut Arc<MemtableSnapshot>,
        frozen: FrozenMemtable,
    ) -> Self {
        Self {
            memtable,
            published_memtable,
            frozen: Some(frozen),
        }
    }

    fn frozen(&self) -> &FrozenMemtable {
        self.frozen
            .as_ref()
            .expect("flush guard is armed until success or explicit restore")
    }

    /// Preserve the existing explicit `Err` path while sharing its mechanics
    /// with cancellation cleanup.
    fn restore_now(&mut self) {
        if let Some(frozen) = self.frozen.take() {
            self.memtable.restore(frozen);
            *self.published_memtable = Arc::new(self.memtable.snapshot_view());
        }
    }

    /// The committed manifest now references the generated SSTs; dropping the
    /// frozen rows is the successful transition rather than a cancellation.
    fn disarm(&mut self) {
        self.frozen = None;
    }
}

impl Drop for FrozenMemtableRestoreGuard<'_> {
    fn drop(&mut self) {
        self.restore_now();
    }
}

impl WriterSession {
    /// Open or claim a namespace. If the namespace's manifest pointer
    /// does not yet exist, bootstrap it; otherwise bump the epoch via
    /// `claim_writer` to fence any prior writer. After either path,
    /// replay the WAL segments the manifest references and seed
    /// counters so the next allocated LSN follows the last durable one.
    ///
    /// Read-side caches default to the PROCESS-WIDE shared instances
    /// ([`SessionCaches::shared`]): the `NAMIDB_*_BUDGET_MIB` knobs bound
    /// the process, not each session, so a multi-tenant host serving N
    /// namespaces cannot multiply the budgets by N. Use
    /// [`Self::open_with_caches`] to inject private instances.
    pub async fn open(store: Arc<dyn ObjectStore>, paths: NamespacePaths) -> Result<Self> {
        Self::open_with_caches(store, paths, SessionCaches::shared()).await
    }

    /// [`Self::open`] with caller-supplied caches instead of the shared
    /// process-wide instances. `None` slots disable that cache for every
    /// snapshot this session emits.
    pub async fn open_with_caches(
        store: Arc<dyn ObjectStore>,
        paths: NamespacePaths,
        caches: SessionCaches,
    ) -> Result<Self> {
        created(
            Self::open_claiming(
                store,
                paths,
                caches,
                None,
                crate::format::FormatUpgrade::Allow,
                OpenBootstrap::Create,
            )
            .await,
        )
    }

    /// [`Self::open_with_caches`] for a namespace that may not exist: `None`
    /// when it has no manifest, in which case nothing is written (no
    /// bootstrap). The existence check is the open's own first read, so an
    /// existing namespace pays nothing extra for it.
    pub async fn open_if_exists(
        store: Arc<dyn ObjectStore>,
        paths: NamespacePaths,
        caches: SessionCaches,
    ) -> Result<Option<Self>> {
        Self::open_claiming(
            store,
            paths,
            caches,
            None,
            crate::format::FormatUpgrade::Allow,
            OpenBootstrap::Never,
        )
        .await
    }

    /// Open a namespace for reading now and claim it later: load the manifest
    /// and recover its WAL closure, but do not claim the writer epoch. The
    /// returned session serves reads at once (its snapshot is a committed
    /// manifest plus its WAL tail, exactly what [`crate::ReaderSession`]
    /// serves); [`Self::complete_claim`] then claims the namespace. Until it
    /// has, the session is pending: every mutating async call claims first,
    /// and staging a write is refused.
    ///
    /// A namespace without a manifest is bootstrapped (and so claimed) with
    /// [`OpenBootstrap::Create`], or reported as `None` with
    /// [`OpenBootstrap::Never`]. A namespace this build may read but not
    /// write fails here, before serving anything, as [`Self::open`] fails.
    ///
    /// Reads never need the fence, so the claim is off the read path: on a
    /// remote store it saves the claim body PUT, the pointer create and the
    /// WAL listing before the first statement. If another writer commits
    /// between this load and the claim, reads served meanwhile are a
    /// consistent older version and the claim moves the session forward.
    #[instrument(skip(store, paths, caches), fields(namespace = %paths.namespace()))]
    pub async fn open_prepared(
        store: Arc<dyn ObjectStore>,
        paths: NamespacePaths,
        caches: SessionCaches,
        upgrade: crate::format::FormatUpgrade,
        bootstrap: OpenBootstrap,
    ) -> Result<Option<Self>> {
        let manifest_store = ManifestStore::new(store.clone(), paths.clone());
        let wal_store = WalStore::new(store.clone(), paths.clone());
        let started = std::time::Instant::now();
        let mut report = OpenReport {
            deferred_claim: true,
            ..OpenReport::default()
        };
        let loaded = match manifest_store.load_current_fast_reported().await {
            Ok((loaded, load)) => {
                report.record_load(&load);
                loaded
            }
            Err(Error::ObjectStore(object_store::Error::NotFound { .. })) => {
                if bootstrap == OpenBootstrap::Never {
                    return Ok(None);
                }
                // Nothing to read before a claim: bootstrapping claims.
                return Self::open_claiming(
                    store,
                    paths,
                    caches,
                    None,
                    upgrade,
                    OpenBootstrap::Create,
                )
                .await;
            }
            Err(other) => return Err(other),
        };
        // Refuse a namespace this build must not write before serving it, as
        // an inline claim would.
        crate::format::check_upgrade(&store, &paths, &loaded.manifest, upgrade).await?;
        let recover_started = std::time::Instant::now();
        // 3.6: a manifest body one version past the loaded
        // pointer is an interrupted commit (or one in flight). The claim may
        // adopt it, so reads served before the claim would show its writes
        // absent and then present: a client that read "absent" and retried
        // would apply them twice. Such an open claims inline (adopting first,
        // as 3.5 does) before it serves anything. One HEAD, concurrent with
        // the recovery. `NAMIDB_PREPARED_ORPHAN_PROBE=0` skips the probe.
        let orphan_probe = async {
            use object_store::ObjectStoreExt as _;
            if !prepared_orphan_probe_enabled() {
                return Ok(false);
            }
            let next_body = paths.manifest_version(loaded.pointer.version.saturating_add(1));
            match store.head(&next_body).await {
                Ok(_) => Ok::<bool, Error>(true),
                Err(object_store::Error::NotFound { .. }) => Ok(false),
                // Unknown: claim inline, which is always safe.
                Err(_) => Ok(true),
            }
        };
        let (recovered, orphan) = futures::join!(
            recover_memtable_with_snapshot(&loaded.manifest, &wal_store, Some(&store)),
            orphan_probe
        );
        if orphan? {
            tracing::warn!(
                namespace = %paths.namespace(),
                version = loaded.pointer.version.saturating_add(1),
                "manifest body past the current pointer: claiming before serving reads"
            );
            drop(recovered);
            return Self::open_claiming(store, paths, caches, None, upgrade, bootstrap).await;
        }
        let recovered = recovered?;
        report.recover = recover_started.elapsed();
        report.ready = started.elapsed();
        tracing::info!(
            namespace = %paths.namespace(),
            ready_ms = report.ready.as_millis() as u64,
            pointer_resolve = report.route.as_str(),
            resolve_ms = report.resolve.as_millis() as u64,
            body_ms = report.body.as_millis() as u64,
            parse_ms = report.parse.as_millis() as u64,
            recover_ms = report.recover.as_millis() as u64,
            wal_segments = loaded.manifest.wal_segments.len(),
            records_replayed = recovered.records_replayed,
            used_snapshot = recovered.used_snapshot,
            "prepared namespace for reads; writer claim pending"
        );
        let writer_id = Uuid::now_v7();
        // A placeholder fence at the loaded epoch. It never commits: every
        // mutation claims first, which replaces it.
        let fence = WriterFence::with_writer_id(loaded.manifest.epoch, writer_id);
        // The claim commits `loaded + 1`; seeding the logical node generation
        // there now keeps it strictly above any older session's of this
        // namespace in this process (as an inline claim does) and unchanged
        // when the claim lands on this base.
        let property_index_generation = loaded.manifest.version.saturating_add(1);
        Self::assemble(OpenParts {
            store,
            manifest_store,
            wal_store,
            caches,
            current: loaded,
            fence,
            recovered,
            // Unknown until the claim lists the WAL; staging is refused until
            // then.
            next_wal_seq: 0,
            property_index_generation,
            report,
            claim: ClaimState::Pending(Box::new(PendingClaim {
                yield_above: None,
                writer_id,
                started,
                landed: None,
            })),
        })
        .map(Some)
    }

    /// Whether this session holds its namespace's writer claim.
    pub fn is_claimed(&self) -> bool {
        matches!(self.claim, ClaimState::Claimed)
    }

    /// Claim the namespace for a session from [`Self::open_prepared`]: commit
    /// the claim (a new epoch fencing every earlier writer), list the WAL to
    /// pick the next segment sequence, and when the claim had to land on a
    /// newer manifest than the one loaded (another writer committed in
    /// between), recover that manifest's WAL closure and rebuild the session
    /// on it. A no-op for a claimed session.
    ///
    /// On failure the session stays pending and the call may be retried
    /// (the writer id drawn at open is kept); [`Self::abandon_claim`] gives up.
    /// Callers publish [`Self::owned_snapshot`] again afterwards: the
    /// snapshot now carries the claimed manifest.
    pub async fn complete_claim(&mut self) -> Result<()> {
        let (yield_above, writer_id, started, landed) = match &mut self.claim {
            ClaimState::Claimed => return Ok(()),
            ClaimState::Abandoned => return Err(claim_refusal(&self.claim)),
            ClaimState::Pending(pending) => (
                pending.yield_above,
                pending.writer_id,
                pending.started,
                pending.landed.take(),
            ),
        };
        let mut report = self.open_report;
        let (claimed, fence, claim) = match landed {
            Some(landed) => landed,
            None => {
                let claim_started = std::time::Instant::now();
                let mut claim = crate::manifest::ClaimReport::default();
                let (claimed, fence) = self
                    .manifest_store
                    .claim_writer_as(
                        yield_above,
                        Some(self.current.clone()),
                        writer_id,
                        &mut claim,
                    )
                    .await?;
                report.record_claim(&claim, claim_started.elapsed());
                (claimed, fence, claim)
            }
        };
        let list_started = std::time::Instant::now();
        let next_wal_seq = match claim_next_wal_seq(
            &self.wal_store,
            &self.manifest_store,
            &claimed.manifest,
        )
        .await
        {
            Ok((next, listing)) => {
                report.record_wal_list(listing, list_started.elapsed());
                next
            }
            Err(error) => {
                if let ClaimState::Pending(pending) = &mut self.claim {
                    pending.landed = Some((claimed, fence, claim));
                }
                return Err(error);
            }
        };
        let records_replayed;
        let used_snapshot;
        if claimed.manifest.version == self.current.manifest.version.saturating_add(1) {
            // The claim landed on the loaded manifest: same SSTs, same WAL
            // closure, so the recovered memtable, the caches and the logical
            // generation seeded at open all carry over.
            records_replayed = 0;
            used_snapshot = false;
            self.fence = fence;
            self.install_current(claimed);
            self.next_wal_seq = next_wal_seq;
            self.pending = WalSegment::new(next_wal_seq);
            self.claim = ClaimState::Claimed;
        } else {
            // Another writer committed between the load and the claim: open
            // again on the claimed manifest, as an inline claim that retried
            // would have.
            let recover_started = std::time::Instant::now();
            let recovered = recover_memtable_with_snapshot(
                &claimed.manifest,
                &self.wal_store,
                Some(&self.store),
            )
            .await?;
            report.recover += recover_started.elapsed();
            records_replayed = recovered.records_replayed;
            used_snapshot = recovered.used_snapshot;
            let property_index_generation = claimed.manifest.version;
            let dropped_batches = self.dropped_batches;
            let mut rebuilt = Self::assemble(OpenParts {
                store: Arc::clone(&self.store),
                manifest_store: self.manifest_store.clone(),
                wal_store: self.wal_store.clone(),
                caches: SessionCaches {
                    sst_cache: self.sst_cache.clone(),
                    node_cache: self.node_cache.clone(),
                    adjacency_cache: self.adjacency_cache.clone(),
                },
                current: claimed,
                fence,
                recovered,
                next_wal_seq,
                property_index_generation,
                report,
                claim: ClaimState::Claimed,
            })?;
            rebuilt.dropped_batches = dropped_batches;
            *self = rebuilt;
        }
        // Boxed: keeps the open future's type shallow (its layout nests
        // every awaited future).
        Box::pin(self.seed_node_property_keys()).await;
        report.total = started.elapsed();
        self.open_report = report;
        self.open_report.log_opened(
            self.manifest_store.paths(),
            self.current.manifest.wal_segments.len(),
            records_replayed,
            used_snapshot,
        );
        Ok(())
    }

    /// Give up on a pending claim: the session keeps serving its snapshot but
    /// refuses every mutation and [`Self::reopen`] from now on. For a host
    /// that retires this session and opens the namespace afresh instead.
    pub fn abandon_claim(&mut self) {
        if !self.is_claimed() {
            self.claim = ClaimState::Abandoned;
        }
    }

    // 3.6 c-replica
    /// A session that holds no writer claim and never takes one, for a host
    /// that serves the namespace from a read-only follower (a read replica)
    /// but whose plumbing expects a writer handle. Built without I/O from a
    /// manifest the caller loaded, with an empty memtable and no caches: it
    /// serves no reads (the follower publishes those) and refuses every
    /// mutation and reopen, as an abandoned claim does
    /// ([`Self::abandon_claim`]).
    pub fn detached(
        store: Arc<dyn ObjectStore>,
        paths: NamespacePaths,
        current: LoadedManifest,
    ) -> Result<Self> {
        let manifest_store = ManifestStore::new(store.clone(), paths.clone());
        let wal_store = WalStore::new(store.clone(), paths);
        let fence = WriterFence::with_writer_id(current.manifest.epoch, Uuid::now_v7());
        let property_index_generation = current.manifest.version;
        Self::assemble(OpenParts {
            store,
            manifest_store,
            wal_store,
            caches: SessionCaches::none(),
            current,
            fence,
            recovered: crate::recovery::RecoveredMemtable {
                memtable: Memtable::new(),
                max_lsn: 0,
                records_replayed: 0,
                used_snapshot: false,
                lsn_ascending: true,
            },
            next_wal_seq: 0,
            property_index_generation,
            report: OpenReport::default(),
            claim: ClaimState::Abandoned,
        })
    }

    /// Claim first when the session is pending (see [`Self::open_prepared`]).
    /// Every mutating async entry point starts with this.
    async fn ensure_claimed(&mut self) -> Result<()> {
        match self.claim {
            ClaimState::Claimed => Ok(()),
            ClaimState::Pending(_) => self.complete_claim().await,
            ClaimState::Abandoned => Err(claim_refusal(&self.claim)),
        }
    }

    /// Staging needs the WAL sequence the claim picks; refuse it before.
    fn ensure_claimed_for_staging(&mut self) -> Result<()> {
        // Nothing is staged before the open's walk over the replayed rows
        // is merged (names counted, stored values reported).
        self.settle_replay_scan();
        if self.is_claimed() {
            Ok(())
        } else {
            Err(claim_refusal(&self.claim))
        }
    }

    /// [`Self::open_with_caches`] that applies `upgrade` to a namespace in an
    /// older storage format before claiming it (see [`crate::format`]). With
    /// [`crate::format::FormatUpgrade::Refuse`], a namespace a NamiDB 2.x
    /// reader can still read fails with
    /// [`Error::StorageFormatUpgradeRequired`] and is left untouched: no
    /// claim, no manifest commit.
    pub async fn open_with_options(
        store: Arc<dyn ObjectStore>,
        paths: NamespacePaths,
        caches: SessionCaches,
        upgrade: crate::format::FormatUpgrade,
    ) -> Result<Self> {
        created(
            Self::open_claiming(store, paths, caches, None, upgrade, OpenBootstrap::Create).await,
        )
    }

    /// The open behind [`Self::open_with_caches`]; `yield_above` goes to
    /// [`ManifestStore::claim_writer_unless_newer`]. `None` only with
    /// [`OpenBootstrap::Never`] for a namespace without a manifest.
    #[instrument(skip(store, paths, caches), fields(namespace = %paths.namespace()))]
    async fn open_claiming(
        store: Arc<dyn ObjectStore>,
        paths: NamespacePaths,
        caches: SessionCaches,
        yield_above: Option<crate::fence::Epoch>,
        upgrade: crate::format::FormatUpgrade,
        bootstrap: OpenBootstrap,
    ) -> Result<Option<Self>> {
        let manifest_store = ManifestStore::new(store.clone(), paths.clone());
        let wal_store = WalStore::new(store.clone(), paths.clone());

        let started = std::time::Instant::now();
        let mut report = OpenReport::default();
        let mut recovered_early = None;
        // The first load of an open resolves the pointer from the advisory
        // (two round trips); reloads after a lost claim CAS keep the LIST.
        let ((current, fence), listed) = match manifest_store.load_current_fast_reported().await {
            Ok((loaded, load)) => {
                report.record_load(&load);
                // The claim (a manifest commit) and the memtable recovery
                // (snapshot and WAL reads) only share the manifest's WAL
                // closure, so they run together on the loaded manifest. A
                // claim that had to retry over a newer commit may carry a
                // different closure; recovery then runs again on it below.
                // The WAL listing stays behind the claim: only once this
                // writer has fenced the previous one is the highest
                // segment final.
                let loaded_manifest = loaded.manifest.clone();
                let claim = async {
                    let claim_started = std::time::Instant::now();
                    crate::format::check_upgrade(&store, &paths, &loaded.manifest, upgrade).await?;
                    let (claimed, fence, claim) = manifest_store
                        .claim_writer_reported(yield_above, Some(loaded))
                        .await?;
                    let claim_elapsed = claim_started.elapsed();
                    let list_started = std::time::Instant::now();
                    let listed =
                        claim_next_wal_seq(&wal_store, &manifest_store, &claimed.manifest).await?;
                    Ok::<_, Error>((
                        (claimed, fence),
                        listed,
                        claim,
                        claim_elapsed,
                        list_started.elapsed(),
                    ))
                };
                let recover = async {
                    let recover_started = std::time::Instant::now();
                    let recovered =
                        recover_memtable_with_snapshot(&loaded_manifest, &wal_store, Some(&store))
                            .await;
                    (recovered, recover_started.elapsed())
                };
                let (claimed, (recovered, recover_elapsed)) = futures::join!(claim, recover);
                let (claimed, (listed, listing), claim, claim_elapsed, wal_list) = claimed?;
                report.record_claim(&claim, claim_elapsed);
                report.record_wal_list(listing, wal_list);
                if claimed.0.manifest.wal_segments == loaded_manifest.wal_segments {
                    recovered_early = Some(recovered?);
                    report.recover = recover_elapsed;
                }
                (claimed, listed)
            }
            Err(Error::ObjectStore(object_store::Error::NotFound { .. }))
                if bootstrap == OpenBootstrap::Never =>
            {
                return Ok(None);
            }
            Err(Error::ObjectStore(object_store::Error::NotFound { .. })) => {
                report.bootstrapped = true;
                // One writer id for the bootstrap body and the fence, so the
                // session's later commits continue the bootstrap's lineage.
                let writer_id = Uuid::now_v7();
                let loaded = manifest_store.bootstrap(writer_id).await?;
                let fence = WriterFence::with_writer_id(loaded.manifest.epoch, writer_id);
                let list_started = std::time::Instant::now();
                // Above every segment already there, as a full listing
                // answers.
                let (listed, listing) = next_wal_seq_unbounded(&wal_store).await?;
                report.record_wal_list(listing, list_started.elapsed());
                ((loaded, fence), listed)
            }
            Err(other) => return Err(other),
        };

        // Cold-start fast path: if a memtable snapshot is present at
        // `paths.memtable_snapshot()`, seed the in-process memtable
        // from it and skip every WAL record it already covers.
        let recovered = match recovered_early {
            Some(recovered) => recovered,
            None => {
                let recover_started = std::time::Instant::now();
                let recovered =
                    recover_memtable_with_snapshot(&current.manifest, &wal_store, Some(&store))
                        .await?;
                report.recover += recover_started.elapsed();
                recovered
            }
        };
        report.ready = started.elapsed();
        report.total = report.ready;
        report.log_opened(
            &paths,
            current.manifest.wal_segments.len(),
            recovered.records_replayed,
            recovered.used_snapshot,
        );
        // Pick a WAL seq strictly greater than every segment we can see
        // in the object store, not just those the manifest references.
        // Orphan segments (PUT but never committed) must not be
        // re-used because `PutMode::Create` would still refuse them.
        let next_wal_seq = listed;
        // Seed the writer-local logical node generation from durable state.
        // A reopen therefore cannot collide in the process-wide NodeView cache
        // with an older session that started its counter at zero.
        let property_index_generation = current.manifest.version;
        let mut session = Self::assemble(OpenParts {
            store,
            manifest_store,
            wal_store,
            caches,
            current,
            fence,
            recovered,
            next_wal_seq,
            property_index_generation,
            report,
            claim: ClaimState::Claimed,
        })?;
        Box::pin(session.seed_node_property_keys()).await;
        Ok(Some(session))
    }

    /// Build a session from an open's parts: LSN and WAL-sequence counters,
    /// read caches, and the recovered memtable.
    fn assemble(parts: OpenParts) -> Result<Self> {
        let OpenParts {
            store,
            manifest_store,
            wal_store,
            caches,
            current,
            fence,
            recovered,
            next_wal_seq,
            property_index_generation,
            report,
            claim,
        } = parts;
        // Rebase the LSN counter past the highest LSN durably held in any
        // SST, not just what recovery saw in the WAL + memtable snapshot.
        // Once a namespace flushes all its WAL into SSTs, `recovered.max_lsn`
        // drops to 0 — `recover_memtable_with_snapshot` only scans WAL
        // segments and the snapshot, never `manifest.ssts`. Without this
        // max, a cold-reopened all-SST namespace would restart at lsn=1 and
        // the next online write would be silently shadowed by its own older
        // SST row (reads pick the strictly-higher LSN). The SST high-water
        // is the true floor for the next LSN.
        let max_sst_lsn = current
            .manifest
            .ssts
            .iter()
            .map(|sst| sst.max_lsn)
            .max()
            .unwrap_or(0);
        let next_lsn = recovered.max_lsn.max(max_sst_lsn).saturating_add(1).max(1);

        let SessionCaches {
            sst_cache,
            node_cache,
            adjacency_cache,
        } = caches;

        let published_memtable = Arc::new(recovered.memtable.snapshot_view());
        let mut session = Self {
            manifest_store,
            wal_store,
            fence,
            label_dict: current.manifest.label_dict.clone(),
            current,
            memtable: recovered.memtable,
            published_memtable,
            next_lsn,
            durable_lsn: next_lsn.saturating_sub(1),
            dropped_batches: 0,
            next_wal_seq,
            pending: WalSegment::new(next_wal_seq),
            pending_payloads: Vec::new(),
            staged_memtable: Memtable::new(),
            pending_node_mutations: false,
            pending_parallel_types: std::collections::BTreeSet::new(),
            pending_parallel_bytes: 0,
            request_parallel_bytes: 0,
            edge_rows: Default::default(),
            adjacency_cache,
            node_cache,
            sst_cache,
            property_index_cache: Arc::new(
                crate::property_index::PropertyIndexCache::new_at_generation(
                    property_index_generation,
                ),
            ),
            unique_index: Arc::new(crate::unique_index::UniqueConstraintIndex::new()),
            store,
            auto_snapshot_every: auto_snapshot_every(),
            commits_since_snapshot: 0,
            poisoned: false,
            flush_lineage: next_flush_lineage(),
            staged_unique_overlay_rows_scanned: AtomicU64::new(0),
            memtable_pin: Arc::default(),
            pending_types: PendingTypes::default(),
            node_keys: crate::node_key_budget::NodeKeyBudget::from_env()?,
            stored_value_report: None,
            replay_scan: None,
            open_report: report,
            claim,
            fw1: Default::default(),
            concurrent_log: crate::concurrent::ConcurrentLog::new(),
            concurrent_fork: None,
        };
        session.observe_recovered_pending_types()?;
        session.seed_exact_node_counts_from_metadata();
        // Publish this namespace's current immutable-object set to the shared
        // cache before handing out any snapshot. Besides reclaiming stale
        // entries after a reopen, this re-enables admission after registry
        // eviction called `prune_namespace` with an empty live set.
        session.prune_sst_cache();
        writer_local_cache_registry()
            .register(&session.property_index_cache, &session.unique_index);
        session.start_replay_scan();
        session.start_indexed_count_seed();
        Ok(session)
    }

    /// With `NAMIDB_COUNT_SEED_ON_OPEN=1`, seed in the background the node
    /// count and property-presence ledger of every vector-indexed label (with
    /// the presence of its vector-indexed properties) as soon as the
    /// namespace opens. Off by default: the seed reads every page of those
    /// properties, which after a start or wake competed with the first
    /// queries for the object store. The first count that needs the ledger
    /// seeds it on demand instead.
    fn start_indexed_count_seed(&self) {
        if !std::env::var("NAMIDB_COUNT_SEED_ON_OPEN").is_ok_and(|value| value == "1") {
            return;
        }
        let manifest = &self.current.manifest;
        let labels: BTreeSet<String> = manifest
            .vector_indexes
            .iter()
            .map(|index| index.label.clone())
            .collect();
        if labels.is_empty() {
            return;
        }
        let mut pairs: BTreeSet<(String, String)> = BTreeSet::new();
        for index in &manifest.vector_indexes {
            pairs.insert((index.label.clone(), index.property.clone()));
        }
        crate::read::spawn_count_seed(self.owned_snapshot(), labels, pairs);
    }

    /// Refresh [`Self::published_memtable`] from the current `memtable`.
    /// Called by `commit_batch` / `flush` after a successful CAS so
    /// readers picking up a fresh snapshot see the newly-durable
    /// records. O(memtable_size) for the BTreeMap clone.
    fn refresh_published(&mut self) {
        self.published_memtable = Arc::new(self.memtable.snapshot_view());
    }

    /// `bytes` of rows just left the live memtable (a flush installed, or a
    /// flush under the lock ended). Forks that started before still read
    /// the version that holds them: count the rows in
    /// [`flush_rows_in_flight_bytes`] until the last of those forks ends,
    /// and give later forks a fresh version. With no fork holding it the
    /// rows are counted nowhere: nothing in a fork can keep them.
    fn retire_memtable_rows(&mut self, bytes: usize) {
        if bytes == 0 || Arc::strong_count(&self.memtable_pin) == 1 {
            return;
        }
        self.memtable_pin.retire(bytes);
        self.memtable_pin = Arc::default();
    }

    /// The live memtable's version as a concurrent-write fork holds it.
    pub(crate) fn memtable_pin(&self) -> Arc<MemtablePin> {
        Arc::clone(&self.memtable_pin)
    }

    /// Seed exact total/per-label cardinalities from manifest metadata without
    /// a corpus reconciliation on cold open.
    ///
    /// This is safe only when recovery produced no committed memtable entries
    /// and the snapshot proves its node SST key ranges are disjoint. The public
    /// `metadata_node_count` proof also rejects overlapping/legacy descriptor
    /// shapes; every observed label must be answerable before the all-or-nothing
    /// count vector is published. Subsequent node commits can then carry these
    /// O(labels) counts forward by exact old/new-label deltas.
    fn seed_exact_node_counts_from_metadata(&self) {
        if !self.published_memtable.is_empty() {
            return;
        }
        let snapshot = self.snapshot();
        let Some(total) = snapshot.metadata_node_count(None) else {
            return;
        };
        let mut by_label = std::collections::HashMap::new();
        for label in snapshot.observed_labels() {
            let Some(count) = snapshot.metadata_node_count(Some(&label)) else {
                return;
            };
            if count > 0 {
                by_label.insert(label, count);
            }
        }
        let generation = self.property_index_cache.generation();
        self.property_index_cache
            .insert_node_counts_at(generation, total, by_label);
    }

    /// Cross-snapshot lazy property index. Hand it to every `Snapshot`
    /// the writer emits (`Snapshot::with_property_index_cache`) so
    /// warm-path `lookup_node_by_property` calls hit the same `HashMap`.
    pub fn property_index_cache(&self) -> &Arc<crate::property_index::PropertyIndexCache> {
        &self.property_index_cache
    }

    /// Probe the writer's transactional unique-value index: which node
    /// (other than `exclude`) currently holds the given value tuple for
    /// `label`? "Currently" spans committed state AND this writer's staged,
    /// uncommitted batch — the same read-your-own-writes view the flat scan
    /// sees — so a value claimed or freed earlier in the batch is visible.
    ///
    /// The first probe per `(label, property-set)` pays one label scan over
    /// the overlay snapshot to populate the index; subsequent probes are
    /// O(1) and every staged node upsert/tombstone keeps the populated maps
    /// current. Returns [`UniqueProbe::Unindexable`] when a probe value has
    /// no canonical scalar encoding (vector/list/map/null/NaN); the caller
    /// must then fall back to its scan-based check.
    pub async fn unique_probe(
        &self,
        label: &str,
        props: &[(&str, &Value)],
        exclude: Option<NodeId>,
    ) -> Result<crate::unique_index::UniqueProbe> {
        use crate::unique_index::{encode_probe_key, UniqueProbe};
        debug_assert!(
            !props.is_empty(),
            "unique_probe needs at least one property"
        );
        // Canonical constraint identity: property names sorted, values aligned.
        let mut sorted: Vec<(&str, &Value)> = props.to_vec();
        sorted.sort_by(|a, b| a.0.cmp(b.0));
        let names: Vec<String> = sorted.iter().map(|(n, _)| n.to_string()).collect();
        let values: Vec<&Value> = sorted.iter().map(|(_, v)| *v).collect();
        let Some(key) = encode_probe_key(&values) else {
            return Ok(UniqueProbe::Unindexable);
        };
        if let Some(answer) = self.unique_index.probe(label, &names, &key, exclude) {
            return Ok(answer);
        }
        // 3.6 fw1: a single String key the map cannot answer yet is seeded
        // from the committed sidecars (one probe pass over the SSTs, plus the
        // staged overlay) instead of scanning the whole label, whose cost
        // grows with the graph. The seed journals the key like a MERGE seed.
        let single_string = matches!(sorted.as_slice(), [(_, Value::Str(_))]);
        // 3.7 o-uniq: a memory-pressure pass (on its own thread) waits for
        // this check's seed and the probe that reads it, so a reset cannot
        // send the check to a label scan.
        let check = self.unique_index.begin_check();
        let mut seeded = false;
        if let [(property, Value::Str(value))] = sorted.as_slice() {
            seeded = self.try_point_seed_unique(label, property, value).await?;
            if seeded {
                if let Some(answer) = self.unique_index.probe(label, &names, &key, exclude) {
                    return Ok(answer);
                }
            }
        }
        // 3.6: any other indexable key or tuple. 3.7
        // o-uniq: also a String key the String seed declined (a busy
        // writer's staged-size cap, a batch's seed cap on a large label).
        if (!single_string || (!seeded && unique_staged_tracking_enabled()))
            && self
                .try_point_seed_unique_any(label, &names, &values)
                .await?
        {
            if let Some(answer) = self.unique_index.probe(label, &names, &key, exclude) {
                return Ok(answer);
            }
        }
        // A pressure pass deferred meanwhile runs now, before the scan.
        drop(check);
        // 3.6 fmw: a concurrent-write fork never pays a population scan.
        self.unique_index.refuse_population_in_fork(label)?;
        // Not populated yet: one label scan over the RYOW overlay — the same
        // source of truth the per-row scan fallback uses — then re-probe.
        // 3.7 o-uniq: the scan reads only the constraint's properties and
        // keeps only their keys, so the label is never materialised whole
        // (`NAMIDB_UNIQUE_SCAN_PROJECTION=0` reads every property, as 3.6).
        let staged = self.pending_has_node_mutations();
        unique_seed::POPULATION_SCANS.fetch_add(1, Ordering::Relaxed);
        if unique_scan_projection_enabled() {
            // The decoded rows and the keys kept so far are charged to the
            // statement's memory budget while the scan runs, so a label too
            // large for it stops the statement with a memory error instead
            // of growing the process past its limit.
            let mut keys: Vec<(NodeId, crate::unique_index::UniqueKey)> = Vec::new();
            let mut charge = crate::cancel::TransientCharge::new(0)?;
            let mut uncharged = 0usize;
            self.overlay_snapshot()
                .visit_label_with_projection_charged(label, &names, |view| -> Result<()> {
                    if let Some(key) =
                        crate::unique_index::encode_node_key(&names, &view.properties)
                    {
                        uncharged = uncharged
                            .saturating_add(crate::unique_index::unique_key_footprint(&key));
                        keys.push((view.id, key));
                        if uncharged >= POPULATION_CHARGE_STEP {
                            charge.grow(std::mem::take(&mut uncharged))?;
                        }
                    }
                    Ok(())
                })
                .await?;
            self.unique_index
                .populate_keys(label, &names, keys.into_iter(), staged);
            drop(charge);
        } else {
            let views = self.overlay_snapshot().scan_label(label).await?;
            if staged {
                // The overlay already contains staged node mutations whose
                // prior tuples were not observed. Keep the map exact for
                // RYOW, but mark it disposable if this pending batch is
                // rolled back.
                self.unique_index.populate_staged(
                    label,
                    &names,
                    views.iter().map(|v| (v.id, &*v.properties)),
                );
            } else {
                // An empty or edge-only batch cannot affect scan_label: this
                // is a committed node baseline that can stay hot across
                // rollback.
                self.unique_index.populate(
                    label,
                    &names,
                    views.iter().map(|v| (v.id, &*v.properties)),
                );
            }
        }
        Ok(self
            .unique_index
            .probe(label, &names, &key, exclude)
            .unwrap_or(UniqueProbe::Unindexable))
    }

    /// Seed single-String unique probes from the same immutable point-index
    /// path used by MATCH, without a label scan.
    ///
    /// The returned views align with `values` and are already batch-hydrated.
    /// Misses are seeded too, making the subsequent per-row MERGE re-probe
    /// O(1). The transactional map remains explicitly partial: any key not in
    /// this batch still falls back to the authoritative population path.
    ///
    /// When a prior clause/statement has staged node writes, the immutable
    /// batch lookup remains the exact base and only the final LWW node entries
    /// in `staged_memtable` are overlaid. This is bounded by the transaction's
    /// distinct node mutations and never scans the stored label. The resulting
    /// point answers use staged-aware rollback journalling in the writer-local
    /// unique index.
    pub async fn seed_unique_string_candidates(
        &self,
        label: &str,
        property: &str,
        values: &[String],
    ) -> Result<Option<Vec<Option<crate::read::NodeView>>>> {
        if values.is_empty() {
            return Ok(Some(Vec::new()));
        }
        let committed = self
            .snapshot()
            .batch_lookup_nodes_by_property(label, property, values)
            .await?;
        let staged = self.pending_has_node_mutations();
        let views = if !staged {
            committed
        } else {
            let requested: HashSet<&str> = values.iter().map(String::as_str).collect();
            let mut candidates: HashMap<String, Option<NodeView>> =
                HashMap::with_capacity(requested.len());
            for (value, view) in values.iter().zip(committed) {
                candidates.insert(value.clone(), view);
            }

            // A staged mutation shadows its committed row even when it is a
            // tombstone, loses the target label, or changes the unique value.
            // Remember only committed candidates relevant to this point batch;
            // no corpus-sized overlay index is built.
            let committed_value_by_id: HashMap<NodeId, String> = candidates
                .iter()
                .filter_map(|(value, view)| view.as_ref().map(|view| (view.id, value.clone())))
                .collect();
            let target_label_id = self.label_dict.id(label).map(|id| id.get());

            for (key, entry) in self.staged_memtable.iter_nodes() {
                self.staged_unique_overlay_rows_scanned
                    .fetch_add(1, Ordering::Relaxed);
                let MemKey::Node { id } = key else {
                    continue;
                };
                if let Some(value) = committed_value_by_id.get(id) {
                    // Do not erase a newer staged claimant installed earlier
                    // in this id-ordered walk; shadow only this base row.
                    if candidates
                        .get(value)
                        .and_then(Option::as_ref)
                        .is_some_and(|view| view.id == *id)
                    {
                        candidates.insert(value.clone(), None);
                    }
                }

                let MemOp::Upsert(payload) = &entry.op else {
                    continue;
                };
                let record = NodeWriteRecord::decode(payload)?;
                let carries_label = if label.is_empty() {
                    true
                } else {
                    target_label_id
                        .is_some_and(|target| record.labels.binary_search(&target).is_ok())
                };
                if !carries_label {
                    continue;
                }
                let Some(Value::Str(value)) = record.properties.get(property) else {
                    continue;
                };
                let value = value.clone();
                if !requested.contains(value.as_str()) {
                    continue;
                }

                let mut labels = BTreeSet::new();
                for &raw in &record.labels {
                    let name = self
                        .label_dict
                        .name(namidb_core::LabelId::new(raw))
                        .ok_or_else(|| {
                            Error::invariant(format!(
                                "staged node {id} references unknown label id {raw}"
                            ))
                        })?;
                    labels.insert(name.to_string());
                }
                let candidate = NodeView {
                    id: *id,
                    labels: labels.into(),
                    properties: record.properties.into(),
                    lsn: entry.lsn,
                    schema_version: record.schema_version,
                };
                let replace = candidates
                    .get(&value)
                    .and_then(Option::as_ref)
                    .is_none_or(|old| {
                        candidate.lsn > old.lsn
                            || (candidate.lsn == old.lsn && candidate.id < old.id)
                    });
                if replace {
                    candidates.insert(value, Some(candidate));
                }
            }

            values
                .iter()
                .map(|value| candidates.get(value).cloned().flatten())
                .collect()
        };
        let names = vec![property.to_string()];
        let entries = values.iter().zip(&views).map(|(value, view)| {
            let scalar = Value::Str(value.clone());
            let key = crate::unique_index::encode_probe_key(&[&scalar])
                .expect("String unique keys are indexable");
            (key, view.as_ref().map(|node| node.id))
        });
        if staged {
            self.unique_index.seed_staged_keys(label, &names, entries);
        } else {
            self.unique_index
                .seed_committed_keys(label, &names, entries);
        }
        Ok(Some(views))
    }

    /// Resolve a unique String-property batch against committed state only.
    ///
    /// This deliberately neither scans nor overlays `staged_memtable`. It is
    /// safe for the query writer's narrow terminal correlated-SET path, which
    /// admits it only when the statement starts without staged node mutations
    /// and every SET is a property update on the matched alias that cannot
    /// change the lookup key or labels. That caller reconciles repeated keys
    /// from a scalar statement-local map and point-reads only the corresponding
    /// staged node. General RYOW callers must continue to use
    /// [`Self::seed_unique_string_candidates`].
    pub async fn batch_lookup_committed_unique_string_candidates(
        &self,
        label: &str,
        property: &str,
        values: &[String],
    ) -> Result<Vec<Option<crate::read::NodeView>>> {
        self.snapshot()
            .batch_lookup_nodes_by_property(label, property, values)
            .await
    }

    /// Resolve and seed unique String-property keys from committed state only.
    ///
    /// Unlike [`Self::seed_unique_string_candidates`], this method never walks
    /// `staged_memtable`. The caller must prove that none of `values` has been
    /// modified in the current transaction; otherwise installing a committed
    /// hit/miss could overwrite the transactional index's newer claimant.
    ///
    /// The query writer uses this for a narrow terminal single-node MERGE. It
    /// filters every statement-local key through its scalar overlay before
    /// calling here, then lets normal node upserts journal newer claimants in
    /// the transactional unique index. Once another key has been staged, these
    /// still-committed answers are installed through the staged journal so a
    /// later rollback cannot retain transaction-dependent partial-map state.
    pub async fn seed_unmodified_committed_unique_string_candidates(
        &self,
        label: &str,
        property: &str,
        values: &[String],
    ) -> Result<Vec<Option<crate::read::NodeView>>> {
        let views = self
            .snapshot()
            .batch_lookup_nodes_by_property(label, property, values)
            .await?;
        let names = vec![property.to_string()];
        let entries = values.iter().zip(&views).map(|(value, view)| {
            let scalar = Value::Str(value.clone());
            let key = crate::unique_index::encode_probe_key(&[&scalar])
                .expect("String unique keys are indexable");
            (key, view.as_ref().map(|node| node.id))
        });
        if self.pending_has_node_mutations() {
            self.unique_index.seed_staged_keys(label, &names, entries);
        } else {
            self.unique_index
                .seed_committed_keys(label, &names, entries);
        }
        Ok(views)
    }

    /// Diagnostic count of staged node rows walked by generic unique batch
    /// reconciliation. Monotonic for the lifetime of this writer session.
    pub fn staged_unique_overlay_rows_scanned(&self) -> u64 {
        self.staged_unique_overlay_rows_scanned
            .load(Ordering::Relaxed)
    }

    /// The per-writer unique-value index (RFC-026 constraint fast path).
    /// Exposed so tests can assert the probe path actually ran (populate
    /// scans / probe counters) instead of a per-row label scan.
    pub fn unique_index(&self) -> &crate::unique_index::UniqueConstraintIndex {
        self.unique_index.as_ref()
    }

    /// Whether the pending transaction changes the node view. Edge-only
    /// batches leave both node property caches exact and do not turn a
    /// unique-index population over `scan_label` into staged state.
    fn pending_has_node_mutations(&self) -> bool {
        self.pending_node_mutations
    }

    // 3.6 fw1: the node-count and full-text deltas of a commit are built by
    // `pipeline::DeltaInputs`, whose one lookup of the rows' previous versions
    // runs concurrently with the commit's PUTs.

    /// Build the exact delta for every lazily populated committed-memtable
    /// claimant map. Unlike node cardinalities this never consults SSTs: the
    /// old side is the current row for the id in `self.memtable`, and the new
    /// side is the final LWW row in `staged_memtable`.
    ///
    /// Only scalar equality encodings are retained. In particular, embedding
    /// vectors are decoded as part of the node record but are not cloned into
    /// this transient delta.
    /// The final staged version of every changed node, encoded for each
    /// populated memtable vector tail (see [`crate::vector_tail`]). Each
    /// staged record is decoded once, whatever the number of tails.
    #[allow(clippy::type_complexity)]
    fn pending_vector_tail_changes(
        &self,
        specs: &[((String, String), crate::manifest::VectorMetric, usize)],
    ) -> Result<
        HashMap<
            (String, String),
            (
                crate::manifest::VectorMetric,
                usize,
                Vec<crate::property_index::VectorTailChange>,
            ),
        >,
    > {
        let mut out: HashMap<_, _> = specs
            .iter()
            .map(|(pair, metric, dim)| (pair.clone(), (*metric, *dim, Vec::new())))
            .collect();
        if specs.is_empty() {
            return Ok(out);
        }
        for (key, entry) in self.staged_memtable.iter_nodes() {
            let MemKey::Node { id } = key else {
                continue;
            };
            let record = match &entry.op {
                MemOp::Tombstone => None,
                MemOp::Upsert(payload) => Some(NodeWriteRecord::decode(payload)?),
            };
            for ((label, property), (metric, dim, changes)) in out.iter_mut() {
                let tail_entry = crate::read::vector_tail_entry(
                    record.as_ref(),
                    label,
                    property,
                    *metric,
                    *dim,
                    &self.label_dict,
                );
                changes.push((*id, entry.lsn, tail_entry));
            }
        }
        Ok(out)
    }

    fn pending_memtable_claimant_changes(
        &self,
        cached_pairs: &BTreeSet<(String, String)>,
    ) -> Result<crate::property_index::MemtableClaimantDelta> {
        if cached_pairs.is_empty() {
            return Ok(crate::property_index::MemtableClaimantDelta {
                changes_by_pair: HashMap::new(),
                captured_pairs: BTreeSet::new(),
                rows: 0,
                tail_changes: HashMap::new(),
                text_changes: HashMap::new(),
            });
        }
        let indexed_properties: BTreeSet<String> = cached_pairs
            .iter()
            .map(|(_, property)| property.clone())
            .collect();
        let mut cached_labels_by_property: HashMap<String, BTreeSet<String>> = HashMap::new();
        for (label, property) in cached_pairs {
            cached_labels_by_property
                .entry(property.clone())
                .or_default()
                .insert(label.clone());
        }

        fn decode_state(
            entry: Option<&crate::memtable::MemEntry>,
            id: NodeId,
            labels: &LabelDictionary,
            indexed_properties: &BTreeSet<String>,
        ) -> Result<Option<crate::property_index::MemtableClaimantNode>> {
            let Some(entry) = entry else {
                return Ok(None);
            };
            let MemOp::Upsert(payload) = &entry.op else {
                return Ok(None);
            };
            let record = NodeWriteRecord::decode(payload)?;
            let mut resolved_labels = BTreeSet::new();
            for raw in record.labels {
                let label = labels.name(namidb_core::LabelId::new(raw)).ok_or_else(|| {
                    Error::invariant(format!(
                        "memtable claimant delta for node {id} references unknown label id {raw}"
                    ))
                })?;
                resolved_labels.insert(label.to_string());
            }
            let properties = record
                .properties
                .iter()
                .filter(|(name, _)| indexed_properties.contains(*name))
                .filter_map(|(name, value)| {
                    crate::cache::encode_equality_property_value(value)
                        .map(|encoded| (name.clone(), encoded))
                })
                .collect();
            Ok(Some(crate::property_index::MemtableClaimantNode {
                labels: resolved_labels,
                properties,
            }))
        }

        let mut changes_by_pair: HashMap<
            (String, String),
            Vec<crate::property_index::MemtableClaimantPairChange>,
        > = HashMap::new();
        let mut rows = 0usize;
        for (key, new_entry) in self.staged_memtable.iter_nodes() {
            let MemKey::Node { id } = key else {
                continue;
            };
            rows = rows.saturating_add(1);
            let old = decode_state(
                self.memtable.get(key),
                *id,
                &self.label_dict,
                &indexed_properties,
            )?;
            let new = decode_state(Some(new_entry), *id, &self.label_dict, &indexed_properties)?;

            let mut properties = BTreeSet::new();
            if let Some(old) = &old {
                properties.extend(old.properties.keys().map(String::as_str));
            }
            if let Some(new) = &new {
                properties.extend(new.properties.keys().map(String::as_str));
            }

            for property in properties {
                let Some(cached_labels) = cached_labels_by_property.get(property) else {
                    continue;
                };
                let mut relevant_labels = BTreeSet::new();
                if cached_labels.contains("") {
                    relevant_labels.insert("");
                }
                if let Some(old) = &old {
                    relevant_labels.extend(
                        old.labels
                            .iter()
                            .map(String::as_str)
                            .filter(|label| cached_labels.contains(*label)),
                    );
                }
                if let Some(new) = &new {
                    relevant_labels.extend(
                        new.labels
                            .iter()
                            .map(String::as_str)
                            .filter(|label| cached_labels.contains(*label)),
                    );
                }

                for label in relevant_labels {
                    let old_value = old
                        .as_ref()
                        .and_then(|node| node.value_for(label, property))
                        .cloned();
                    let new_value = new
                        .as_ref()
                        .and_then(|node| node.value_for(label, property))
                        .cloned();
                    if old_value == new_value {
                        continue;
                    }
                    changes_by_pair
                        .entry((label.to_string(), property.to_string()))
                        .or_default()
                        .push((*id, old_value, new_value));
                }
            }
        }
        Ok(crate::property_index::MemtableClaimantDelta {
            changes_by_pair,
            captured_pairs: cached_pairs.clone(),
            rows,
            tail_changes: HashMap::new(),
            text_changes: HashMap::new(),
        })
    }

    /// Adjacency cache attached to this writer (RFC-018) — the shared
    /// process-wide instance unless one was injected via
    /// [`Self::open_with_caches`]; `None` when disabled. Exposed so tests
    /// can probe the cache. The hit/miss/build counters are GLOBAL, so
    /// absence proofs should use `namespace_entries`, not `builds`.
    pub fn adjacency_cache(&self) -> Option<&Arc<AdjacencyCache>> {
        self.adjacency_cache.as_ref()
    }

    /// Cross-snapshot NodeView cache attached to this writer (RFC-019) —
    /// the shared process-wide instance unless one was injected via
    /// [`Self::open_with_caches`]; `None` when disabled. Exposed for
    /// tests/observability — hit/miss/insert stats.
    pub fn node_cache(&self) -> Option<&Arc<NodeViewCache>> {
        self.node_cache.as_ref()
    }

    /// Process-wide SST body / metadata / edge-stream cache attached to
    /// this writer — shared unless injected via
    /// [`Self::open_with_caches`]; `None` when disabled. Exposed for
    /// tests/observability.
    pub fn sst_cache(&self) -> Option<&SstCache> {
        self.sst_cache.as_ref()
    }

    /// LSN the next mutation will be assigned.
    pub fn next_lsn(&self) -> u64 {
        self.next_lsn
    }

    /// Highest LSN up to which everything this session staged is durable.
    /// Recovered at open and advanced by every successful commit (including
    /// the one [`Self::flush`] runs first). Records staged and then dropped
    /// are never covered by it unless a later commit passes their LSN, so
    /// pair it with [`Self::dropped_batches`] to tell a committed record
    /// from a dropped one.
    pub fn durable_lsn(&self) -> u64 {
        self.durable_lsn
    }

    /// Number of times staged, not yet durable records were dropped: a
    /// [`Self::discard_batch`] that discarded at least one record, or a
    /// [`Self::reopen`] (which drops the pending batch and may start from a
    /// different LSN high-water). Monotonic for the life of the value,
    /// reopens included. A caller that remembers it next to a staged LSN
    /// knows the record was committed iff this count is unchanged and
    /// [`Self::durable_lsn`] has reached that LSN.
    pub fn dropped_batches(&self) -> u64 {
        self.dropped_batches
    }

    /// Where the open that created this session spent its time.
    pub fn open_report(&self) -> &OpenReport {
        &self.open_report
    }

    /// The manifest store this writer commits through (its object store and
    /// namespace paths). Lets callers read the namespace's committed history
    /// without taking the writer lock.
    pub fn manifest_store(&self) -> &ManifestStore {
        &self.manifest_store
    }

    /// Current manifest version visible to this writer.
    pub fn manifest_version(&self) -> u64 {
        self.current.manifest.version
    }

    /// The manifest this writer last committed or loaded.
    pub fn current_manifest(&self) -> &crate::manifest::Manifest {
        &self.current.manifest
    }

    /// True when a search index of the current manifest has enough delta
    /// segments to compact. Servers request a compaction after a flush when
    /// this holds — also after a flush that failed because a search index
    /// reached its segment cap, which only a compaction can clear.
    pub fn search_compaction_due(&self) -> bool {
        crate::compact::search_compaction_due(&self.current.manifest)
    }

    /// The largest number of L0 SSTs in any single `(kind, scope)` bucket
    /// of the current manifest. A point lookup on a bucket pays an
    /// `O(L0 count)` candidate scan, so this is the worst-case read
    /// amplification right now. The server uses it to trigger compaction
    /// reactively (rather than only on the periodic tick) and to apply a
    /// soft write stall when L0 outpaces compaction (RFC-027 P5).
    pub fn max_l0_bucket_len(&self) -> usize {
        let mut counts: std::collections::HashMap<(SstKind, &str), usize> =
            std::collections::HashMap::new();
        for sst in &self.current.manifest.ssts {
            if sst.level == SstLevel::L0 {
                *counts.entry((sst.kind, sst.scope.as_str())).or_insert(0) += 1;
            }
        }
        counts.values().copied().max().unwrap_or(0)
    }

    /// Best-effort byte size of the live memtable — the committed,
    /// un-flushed working set. The server uses it for the byte-based flush
    /// trigger and write backpressure, so a burst ingest cannot grow the
    /// memtable unboundedly between flush ticks.
    pub fn memtable_bytes(&self) -> usize {
        self.memtable.bytes_estimate()
    }

    /// Number of mutations queued and not yet durable.
    pub fn pending_len(&self) -> usize {
        self.pending.records.len()
    }

    /// Open a request scope over the staged batch (group commit, RFC-034):
    /// capture the batch position and start the unique index's request
    /// journal, so a FAILED statement can be rolled back alone
    /// ([`Self::rollback_staged_request`]) while earlier requests' staged
    /// rows survive for the group's single [`Self::commit_batch`].
    pub fn begin_staged_request(&mut self) -> StageMark {
        // 3.6 c-edges: rows a cancelled statement left in a scope belong to
        // a request that failed; they are never staged.
        self.abandon_unfinished_edge_rows();
        self.unique_index.begin_request();
        self.reset_request_parallel_bytes();
        self.note_staged_request_begin(); // 3.6
        StageMark {
            records: self.pending.records.len(),
            payloads: self.pending_payloads.len(),
            node_mutations: self.pending_node_mutations,
        }
    }

    /// Close the request scope keeping its rows in the batch. The unique
    /// index's request journal merges into the batch journal preserving
    /// first-touch pre-batch values, so a later full [`Self::discard_batch`]
    /// still restores committed state.
    pub fn commit_staged_request(&mut self) {
        self.unique_index.merge_request();
        self.reset_request_parallel_bytes();
        self.note_staged_request_end(false); // 3.6
    }

    /// Roll back everything staged since `mark`, leaving earlier requests'
    /// staged rows intact. The RYOW overlay memtable is rebuilt by replaying
    /// the surviving payloads — it is a pure fold over them — and the unique
    /// index restores the touched tuples to their at-request-start values.
    pub fn rollback_staged_request(&mut self, mark: StageMark) {
        self.abandon_edge_rows();
        // 3.6 fw1: a request never straddles a seal, so its mark is at or
        // past the sealed prefix; clamp anyway so a sealed row is never cut.
        let (sealed_records, sealed_payloads) = self.sealed_prefix().unwrap_or((0, 0));
        debug_assert!(mark.records >= sealed_records && mark.payloads >= sealed_payloads);
        let mark = StageMark {
            records: mark.records.max(sealed_records),
            payloads: mark.payloads.max(sealed_payloads),
            ..mark
        };
        if self.pending_payloads.len() > mark.payloads {
            // 3.6 fmw: staged rows a concurrent-write fork may have read are
            // gone.
            self.concurrent_log.bump_epoch();
        }
        self.pending.records.truncate(mark.records);
        self.pending_payloads.truncate(mark.payloads);
        self.pending_node_mutations = mark.node_mutations;
        let mut rebuilt = Memtable::new();
        for (key, lsn, op) in &self.pending_payloads {
            rebuilt.apply(key.clone(), *lsn, op.clone());
        }
        self.staged_memtable = rebuilt;
        self.unique_index.rollback_request();
        self.pending_types.rollback_to(mark.records);
        self.node_keys.rollback_to(mark.records);
        // 3.6: the rolled-back rows' parallel types must not reach
        // the next commit's manifest (format stamp, fast-path reroute).
        self.recount_parallel_staging(true);
        self.reset_request_parallel_bytes();
        // 3.6: its bytes are no longer staged.
        self.note_staged_request_end(true);
    }

    /// Recompute [`Self::pending_parallel_bytes`] (and, with `retype`,
    /// [`Self::pending_parallel_types`]) from the payloads still staged, after
    /// the batch was truncated or partly committed. Only edge upserts of a
    /// type already pending or flagged can be parallel rows, so a batch
    /// without any pays one pass over the keys and decodes nothing.
    pub(crate) fn recount_parallel_staging(&mut self, retype: bool) {
        let committed = &self.current.manifest;
        if self.pending_parallel_types.is_empty() && committed.parallel_edge_types.is_empty() {
            self.pending_parallel_bytes = 0;
            return;
        }
        let mut types = std::collections::BTreeSet::new();
        let mut bytes = 0usize;
        for (key, _lsn, op) in &self.pending_payloads {
            let (MemKey::Edge { edge_type, .. }, MemOp::Upsert(payload)) = (key, op) else {
                continue;
            };
            if !self.pending_parallel_types.contains(edge_type)
                && !committed.has_parallel_edges(edge_type)
            {
                continue;
            }
            match EdgeWriteRecord::decode(payload) {
                Ok(record)
                    if !crate::parallel_edges::is_parallel_properties(&record.properties) => {}
                // A payload that does not decode keeps its type flagged:
                // over-flagging is safe, under-flagging is not.
                _ => {
                    types.insert(edge_type.clone());
                    bytes = bytes.saturating_add(payload.len());
                }
            }
        }
        self.pending_parallel_bytes = bytes;
        // `NAMIDB_ROLLBACK_PARALLEL_TYPES=0` keeps every pending flag (the
        // earlier 3.6 behaviour); the byte count is always recomputed.
        if retype && !std::env::var("NAMIDB_ROLLBACK_PARALLEL_TYPES").is_ok_and(|v| v.trim() == "0")
        {
            // 3.6 cf-edges (PE-6): from the batch's last-write-wins fold, so
            // a pair made parallel and deleted again flags nothing.
            self.pending_parallel_types = if parallel_staging::from_fold() {
                self.staged_parallel_types()
            } else {
                types
            };
        }
    }

    /// Highest staged (not yet durable) LSN — the group-commit waiter
    /// watermark. `None` when nothing is staged.
    pub fn staged_last_lsn(&self) -> Option<u64> {
        self.pending.records.last().map(|r| r.lsn)
    }

    /// Distinct keys in the incrementally maintained RYOW overlay.
    ///
    /// Normally equal to `pending_len`; lower when a transaction rewrites the
    /// same key. Exposed for observability/regressions around overlay growth.
    pub fn staged_memtable_len(&self) -> usize {
        self.staged_memtable.len()
    }

    /// Return the uncommitted last-write-wins state for `id` without touching
    /// the committed memtable or SSTs.
    ///
    /// This is the cheap point primitive used by the query writer to keep
    /// repeated `SET` rows coherent: a staged hit is O(log pending distinct
    /// keys), while [`StagedValue::Untouched`] tells the caller its already
    /// materialized committed value remains authoritative.
    pub fn staged_node(&self, id: NodeId) -> Result<StagedValue<NodeView>> {
        let Some(entry) = self.staged_memtable.get(&MemKey::Node { id }) else {
            return Ok(StagedValue::Untouched);
        };
        match &entry.op {
            MemOp::Tombstone => Ok(StagedValue::Tombstone),
            MemOp::Upsert(payload) => {
                let record = NodeWriteRecord::decode(payload)?;
                let mut labels = BTreeSet::new();
                for raw in record.labels {
                    let name = self
                        .label_dict
                        .name(namidb_core::LabelId::new(raw))
                        .ok_or_else(|| {
                            Error::invariant(format!(
                                "staged node {id} references unknown label id {raw}"
                            ))
                        })?;
                    labels.insert(name.to_string());
                }
                Ok(StagedValue::Upsert(NodeView {
                    id,
                    labels: labels.into(),
                    properties: record.properties.into(),
                    lsn: entry.lsn,
                    schema_version: record.schema_version,
                }))
            }
        }
    }

    /// Return the uncommitted last-write-wins state for one relationship key
    /// without probing the committed adjacency/SST path.
    pub fn staged_edge(
        &self,
        edge_type: &str,
        src: NodeId,
        dst: NodeId,
    ) -> Result<StagedValue<EdgeView>> {
        // 3.6 c-edges: a row changed in the open write-operator scope.
        if let Some(scoped) = self.scoped_staged_edge(edge_type, src, dst) {
            return Ok(scoped);
        }
        let key = MemKey::Edge {
            edge_type: edge_type.to_string(),
            src,
            dst,
        };
        let Some(entry) = self.staged_memtable.get(&key) else {
            return Ok(StagedValue::Untouched);
        };
        match &entry.op {
            MemOp::Tombstone => Ok(StagedValue::Tombstone),
            MemOp::Upsert(payload) => {
                let record = EdgeWriteRecord::decode(payload)?;
                Ok(StagedValue::Upsert(EdgeView {
                    edge_type: edge_type.to_string(),
                    src,
                    dst,
                    properties: record.properties,
                    lsn: entry.lsn,
                    ordinal: 0,
                }))
            }
        }
    }

    /// Whether the pending transaction changes node labels/properties.
    ///
    /// Query routing uses this to keep committed String point lookups on their
    /// SST sidecars while selecting the writer-private index only when RYOW
    /// node state actually differs.
    pub fn has_staged_node_mutations(&self) -> bool {
        self.pending_node_mutations
    }

    /// `true` when a prior terminal commit failure poisoned this session:
    /// every further `commit_batch` is refused and the caller must drop the
    /// session and reopen the namespace (or call [`Self::reopen`]). The
    /// refusal itself surfaces as [`Error::Precondition`], which user-level
    /// failures also use, so hosts pair this accessor with
    /// [`Error::requires_writer_reopen`] to classify a commit failure.
    pub fn is_poisoned(&self) -> bool {
        self.poisoned
    }

    /// Drop this session's state and re-run [`Self::open`] against the same
    /// store and namespace. This is the "drop the session and reopen" the
    /// commit contract prescribes for a fenced / lost-CAS / poisoned writer,
    /// packaged so a long-lived host can recover in place: on success `self`
    /// IS the fresh session — new epoch (fencing whoever fenced us),
    /// WAL-recovered memtable, empty pending batch, poison cleared. On
    /// failure `self` is left untouched (still broken) and the caller may
    /// retry. Uncommitted pending records are dropped either way; they were
    /// never ACKed, so nothing durable is lost.
    pub async fn reopen(&mut self) -> Result<()> {
        self.reopen_claiming(None).await
    }

    /// [`Self::reopen`] that leaves the namespace to a peer: if another
    /// writer has claimed an epoch newer than this session's, it fails with
    /// [`Error::Fenced`] (leaving `self` untouched) instead of fencing that
    /// writer back. For hosts where something else decides ownership.
    pub async fn reopen_unless_claimed(&mut self) -> Result<()> {
        self.reopen_claiming(Some(self.fence.epoch)).await
    }

    async fn reopen_claiming(&mut self, yield_above: Option<crate::fence::Epoch>) -> Result<()> {
        if matches!(self.claim, ClaimState::Abandoned) {
            // Its host retired this session (and may have opened the
            // namespace again elsewhere); claiming now would fence that.
            return Err(claim_refusal(&self.claim));
        }
        // 3.6 fw1: a sealed batch in flight reaches its definite outcome
        // before the claim, so a durable batch is never reported as dropped.
        // Its failure (the reason for this reopen, usually) drops its rows.
        let _ = self.settle_in_flight().await;
        let store = Arc::clone(&self.store);
        let paths = self.manifest_store.paths().clone();
        // Keep whatever caches this session was opened with — a session
        // opened via `open_with_caches` must not silently swap its private
        // instances for the shared ones on recovery.
        let caches = SessionCaches {
            sst_cache: self.sst_cache.clone(),
            node_cache: self.node_cache.clone(),
            adjacency_cache: self.adjacency_cache.clone(),
        };
        // 3.6 fw1: count a drop only when staged rows are actually dropped
        // (a batch the pipeline just installed above is durable), and only
        // once the claim succeeded: a failed reopen leaves `self` untouched.
        let drops_staged = !self.pending.records.is_empty();
        let drop_floor = self.durable_lsn;
        let dropped_batches = self.dropped_batches;
        let drop_floors = self.take_drop_floors();
        let reopened = created(
            Self::open_claiming(
                store,
                paths,
                caches,
                yield_above,
                crate::format::FormatUpgrade::Allow,
                OpenBootstrap::Create,
            )
            .await,
        );
        let reopened = match reopened {
            Ok(reopened) => reopened,
            Err(error) => {
                self.restore_drop_floors(drop_floors);
                return Err(error);
            }
        };
        // 3.6 fmw: the footprint log outlives the session. The reopened
        // state came from the store, not from the chokepoints, so every fork
        // taken before it conflicts; the cold index forgets its scan labels.
        let concurrent_log = Arc::clone(&self.concurrent_log);
        *self = reopened;
        self.concurrent_log = concurrent_log;
        self.concurrent_log.bump_epoch();
        self.concurrent_log.clear_scan_labels();
        self.dropped_batches = dropped_batches;
        self.restore_drop_floors(drop_floors);
        if drops_staged {
            self.note_drop(drop_floor);
        }
        Ok(())
    }

    /// Drop the uncommitted batch without making it durable, returning the
    /// number of mutations discarded. Used to roll back an explicit
    /// transaction. Safe because staged writes only touch `pending` /
    /// `pending_payloads` (queued) and never the memtable until
    /// `commit_batch` drains them after the manifest CAS, so there is
    /// nothing durable or in-memory to unwind. The WAL sequence is reused
    /// (the discarded segment was never persisted); a skipped `next_lsn` is
    /// harmless (reads always pick the strictly-higher LSN).
    pub fn discard_batch(&mut self) -> usize {
        self.abandon_edge_rows();
        // 3.6 fw1: with a sealed batch in flight only the rows staged after
        // the seal are this caller's to drop.
        if let Some(discarded) = self.discard_after_seal() {
            return discarded;
        }
        let discarded = self.pending.records.len();
        if discarded > 0 {
            self.note_drop(self.durable_lsn);
        }
        self.pending = WalSegment::new(self.pending.seq);
        self.pending_payloads.clear();
        self.staged_memtable = Memtable::new();
        self.pending_node_mutations = false;
        self.pending_parallel_types.clear();
        self.pending_parallel_bytes = 0;
        self.reset_request_parallel_bytes();
        // The unique-value index journals the pre-batch tuple for every
        // touched node. Restore those entries instead of dropping the whole
        // committed index: a timeout after a large write must not make the
        // next MERGE pay a full corpus scan (amplified by any L0 backlog).
        self.unique_index.rollback_staged();
        self.pending_types.rollback_to(0);
        self.node_keys.rollback_to(0);
        self.reset_point_seeds();
        discarded
    }

    /// Every edge type known to this writer — declared in the manifest
    /// schema, present in the current memtable, or persisted in at
    /// least one SST descriptor. Used by the query executor's
    /// `DETACH DELETE` to enumerate incident edges across types.
    pub fn observed_edge_types(&self) -> Vec<String> {
        use std::collections::BTreeSet;

        let mut set: BTreeSet<String> = self
            .current
            .manifest
            .schema
            .edge_types
            .keys()
            .cloned()
            .collect();
        for (key, _) in self.memtable.iter() {
            if let crate::memtable::MemKey::Edge { edge_type, .. } = key {
                set.insert(edge_type.clone());
            }
        }
        // Include edge types that only exist in the staged (uncommitted) batch,
        // so DETACH DELETE inside the same statement/transaction enumerates —
        // and deletes — edges of a type first introduced in that batch. Without
        // this a same-batch `CREATE (a)-[:NEWTYPE]->(b)` survives a subsequent
        // `DETACH DELETE a`, committing a dangling edge to a deleted node.
        // 3.6 fmw: walk the staged overlay (same key set as the pending
        // payloads): a concurrent-write fork inherits the writer's staged
        // rows in the overlay only.
        for (key, _) in self.staged_memtable.iter() {
            if let crate::memtable::MemKey::Edge { edge_type, .. } = key {
                set.insert(edge_type.clone());
            }
        }
        for sst in &self.current.manifest.ssts {
            if matches!(
                sst.kind,
                crate::manifest::SstKind::EdgesFwd | crate::manifest::SstKind::EdgesInv
            ) {
                set.insert(sst.scope.clone());
            }
        }
        set.into_iter().collect()
    }

    /// Build an [`OwnedSnapshot`] pointing at the same published
    /// memtable + manifest [`Self::snapshot`] uses, but without a
    /// borrowed lifetime. Wrap in `Arc` and hand to a
    /// [`SnapshotCell`] so concurrent readers consume it without
    /// holding the writer mutex (RFC-021).
    pub fn owned_snapshot(&self) -> Arc<crate::read::OwnedSnapshot> {
        let (property_index_generation, exact_node_counts, memtable_claimant_cell) =
            self.property_index_cache.snapshot_generation_and_cells();
        Arc::new(crate::read::OwnedSnapshot {
            manifest: self.current.clone(),
            memtable: Arc::clone(&self.published_memtable),
            store: self.manifest_store.store().clone(),
            paths: self.manifest_store.paths().clone(),
            cache: self.sst_cache.clone(),
            ranged_mode: crate::read::RangedMode::Auto,
            ranged_threshold_bytes: crate::read::DEFAULT_RANGED_THRESHOLD_BYTES,
            adjacency_cache: self.adjacency_cache.clone(),
            shared_node_cache: self.node_cache.clone(),
            property_index_cache: Some(self.property_index_cache.clone()),
            property_index_generation: Some(property_index_generation),
            exact_node_counts: Some(exact_node_counts),
            memtable_claimant_cell: Some(memtable_claimant_cell),
        })
    }

    /// Snapshot view of the namespace as of the last successful
    /// [`commit_batch`] / [`flush`] / [`open`]. The snapshot does NOT
    /// see records that have only been queued via `upsert_*` /
    /// `tombstone_*` (they aren't durable yet).
    /// Replace the committed manifest this session builds on. The replaced
    /// one is dropped off the caller's thread (see [`crate::deferred_drop`]):
    /// when this held its last reference, its destructor would otherwise run
    /// under the writer lock.
    fn install_current(&mut self, next: LoadedManifest) {
        #[cfg(feature = "vector-index")]
        forget_retired_vector_segments(&self.current.manifest, &next.manifest);
        let replaced = std::mem::replace(&mut self.current, next);
        crate::deferred_drop::defer(replaced);
    }

    /// The committed manifest this session builds on (shared, never copied).
    pub fn current_loaded(&self) -> &LoadedManifest {
        &self.current
    }

    pub fn snapshot(&self) -> Snapshot<'_> {
        let mut snap = Snapshot::new(
            self.current.clone(),
            &self.published_memtable,
            self.manifest_store.store().clone(),
            self.manifest_store.paths().clone(),
        );
        if let Some(cache) = &self.sst_cache {
            snap = snap.with_cache(cache.clone());
        }
        if let Some(cache) = &self.adjacency_cache {
            snap = snap.with_adjacency_cache(cache.clone());
        }
        if let Some(cache) = &self.node_cache {
            snap = snap.with_shared_node_cache(cache.clone());
        }
        self.attach_property_index_cache(snap)
    }

    /// Attach the shared property-index cache: at its live generation on the
    /// writer, pinned to the captured one on a concurrent-write fork (3.6
    /// fmw), whose state is older than the writer's.
    fn attach_property_index_cache<'a>(&self, snap: Snapshot<'a>) -> Snapshot<'a> {
        match &self.concurrent_fork {
            Some(fork) => snap.with_pinned_property_index_cache(
                self.property_index_cache.clone(),
                fork.generation,
                Arc::clone(&fork.counts),
                Arc::clone(&fork.claimants),
            ),
            None => snap.with_property_index_cache(self.property_index_cache.clone()),
        }
    }

    /// Read-your-own-writes snapshot (RFC-026): the committed
    /// [`snapshot`](Self::snapshot) with this writer's staged-but-
    /// uncommitted batch overlaid on top, so a read sub-plan that runs
    /// after a `CREATE`/`MERGE`/`SET`/`DELETE` in the same statement or
    /// transaction sees the staged work. Reads outside a write context
    /// keep using [`snapshot`](Self::snapshot); there is nothing staged
    /// for them to see.
    ///
    /// When nothing is staged this is exactly [`snapshot`](Self::snapshot)
    /// (same caches, no overlay), so a write statement's first read before
    /// any mutation pays nothing.
    ///
    /// The overlay is an O(1) persistent-map snapshot of `staged_memtable`, so
    /// it reflects exactly what [`commit_batch`](Self::commit_batch) would make
    /// durable without replaying the growing pending WAL on every lookup. The
    /// cross-snapshot NodeView and property-index caches are deliberately
    /// NOT attached when staged node mutations exist: caching an uncommitted
    /// row under the published logical generation would leak it to a concurrent
    /// reader. The immutable
    /// SST/adjacency body caches are safe to keep. Instead, the overlay attaches
    /// the writer-private transactional property index, whose rollback journal
    /// makes committed+staged equality lookups reusable without cross-reader
    /// leakage.
    pub fn overlay_snapshot(&self) -> Snapshot<'_> {
        let staged_node_mutations = self.pending_has_node_mutations();
        if self.staged_memtable.is_empty() && !self.has_unstaged_edge_rows() {
            return self.snapshot();
        }
        // Resolve labels through the writer's live dictionary, not the
        // committed manifest's: a node staged in this batch may carry a
        // label name first interned in the same batch, which the committed
        // `current.manifest.label_dict` does not know about yet. The live
        // dict is a superset, so committed labels still resolve.
        //
        // The committed manifest is shared (an `Arc`): it is copied only when
        // the overlay really differs from it, i.e. a label was interned or a
        // parallel type flagged since the last commit. Otherwise the overlay
        // snapshot shares the committed manifest, as `snapshot` does.
        let mut current = self.current.clone();
        let labels_differ = current.manifest.label_dict != self.label_dict;
        let unmarked_parallel = self
            .pending_parallel_types
            .iter()
            .any(|edge_type| !current.manifest.parallel_edges_marked(edge_type));
        if labels_differ || unmarked_parallel {
            let manifest = Arc::make_mut(&mut current.manifest);
            manifest.label_dict = self.label_dict.clone();
            for edge_type in &self.pending_parallel_types {
                manifest.mark_parallel_edges(edge_type);
            }
        }
        let mut snap = Snapshot::new(
            current,
            &self.published_memtable,
            self.manifest_store.store().clone(),
            self.manifest_store.paths().clone(),
        );
        if let Some(cache) = &self.sst_cache {
            snap = snap.with_cache(cache.clone());
        }
        if let Some(cache) = &self.adjacency_cache {
            snap = snap.with_adjacency_cache(cache.clone());
        }
        // 3.6 c-edges: rows changed in an open write-operator scope too. An
        // encode failure there falls back to the staged batch alone (the
        // scope stages or fails those rows itself).
        let overlay = self
            .overlay_view()
            .unwrap_or_else(|_| self.staged_memtable.snapshot_view());
        snap = snap.with_overlay(overlay);
        if staged_node_mutations {
            // Node values differ from the published generation: only the
            // writer-private transactional postings index is safe.
            snap.with_transactional_property_index(self.unique_index.as_ref(), true)
        } else {
            // Edge-only RYOW leaves every node/cache entry exact.
            if let Some(cache) = &self.node_cache {
                snap = snap.with_shared_node_cache(cache.clone());
            }
            self.attach_property_index_cache(snap)
        }
    }

    /// RYOW snapshot for a statement that can mutate node state.
    ///
    /// Unlike [`Self::overlay_snapshot`], this attaches the writer-private
    /// transactional property postings even before the first mutation. That
    /// lets one-row auto-commit `MERGE` / `MATCH ... SET` sequences retain one
    /// populated map across commits instead of rebuilding the committed
    /// memtable cache after each node write. Edge-only write plans should use
    /// [`Self::overlay_snapshot`] so a cold keyed sweep keeps the immutable
    /// SST-sidecar point path.
    pub fn transactional_overlay_snapshot(&self) -> Snapshot<'_> {
        let staged_node_mutations = self.pending_has_node_mutations();
        self.overlay_snapshot()
            .with_transactional_property_index(self.unique_index.as_ref(), staged_node_mutations)
    }

    /// Schema of the current manifest version. The write path consults it to
    /// enforce declared constraints (e.g. unique properties) before staging
    /// a mutation.
    pub fn schema(&self) -> &namidb_core::Schema {
        &self.current.manifest.schema
    }

    /// The registered vector indexes (committed manifest). The write path consults
    /// these to enforce embedding dimension at write time: a `register_vector_index`
    /// commits immediately and is never part of a staged batch, so `self.current`
    /// is authoritative when a mutation is applied.
    pub fn vector_indexes(&self) -> &[crate::manifest::VectorIndexDescriptor] {
        &self.current.manifest.vector_indexes
    }

    /// Queue a single-label node upsert. Convenience wrapper over
    /// [`upsert_node_with_labels`](Self::upsert_node_with_labels); kept so the
    /// many single-label call sites stay unchanged.
    pub fn upsert_node(
        &mut self,
        label: impl Into<String>,
        id: NodeId,
        record: &NodeWriteRecord,
    ) -> Result<u64> {
        self.upsert_node_with_labels(std::iter::once(label.into()), id, record)
    }

    /// Queue a node upsert carrying a full label set. Allocates an LSN, interns
    /// every label name into the namespace dictionary, stamps the resulting
    /// (sorted, deduped) [`LabelId`](namidb_core::LabelId) values onto the
    /// record, keys the row by `id` alone, and appends to the pending WAL
    /// batch. Returns the LSN.
    pub fn upsert_node_with_labels<I>(
        &mut self,
        labels: I,
        id: NodeId,
        record: &NodeWriteRecord,
    ) -> Result<u64>
    where
        I: IntoIterator<Item = String>,
    {
        // Refused before anything is staged: a value the property pages
        // cannot hold is kept by a flush (the SST is written without property
        // pages), but loses the pages' fast reads, and 3.7.0 cannot flush it.
        crate::flush::check_property_depth(
            &record.properties,
            crate::flush::MAX_PROPERTY_VALUE_DEPTH,
        )?;
        // Likewise a name the property page catalog cannot hold (every name
        // a durable row holds counted first).
        self.settle_replay_scan();
        self.node_keys.check(&record.properties)?;
        // Likewise a value the property pages cannot hold (a Map key past
        // the name limit, too many elements, too many encoded bytes).
        crate::sst::nodes::property_pages::check_node_property_values(&record.properties)?;
        self.stage_node_upsert(labels, id, record)
    }

    /// Stage a node record a concurrent-write fork staged (and so value
    /// checked, in [`Self::upsert_node_with_labels`]) at statement time.
    /// The fork hands its rows over as their encoded payloads, and the decoded
    /// copy no longer marks a value an earlier release acknowledged
    /// ([`Value::Stored`]) that the statement carried unchanged next to the
    /// properties it wrote: checking the values again would refuse the update
    /// of a node holding a value past the page limits (a 1 GiB string, a list
    /// of 50,000,000 elements, a Map key of 10,000,000 bytes) that 3.7.0
    /// accepted. The names are counted against this writer's own budget.
    pub(crate) fn upsert_fork_checked_node(
        &mut self,
        labels: &[String],
        id: NodeId,
        record: &NodeWriteRecord,
    ) -> Result<u64> {
        self.settle_replay_scan();
        self.node_keys.check(&record.properties)?;
        self.stage_node_upsert(labels.iter().cloned(), id, record)
    }

    /// [`Self::upsert_node_with_labels`] without the value checks: stages a
    /// record as a release before 3.8 acknowledged it (a value nested past
    /// 32 levels, a Map key past 1,024 bytes, more than 1,000,000 elements
    /// or 64 MiB), so tests can reproduce a store such a release wrote.
    #[doc(hidden)]
    pub fn upsert_node_unchecked_for_tests<I>(
        &mut self,
        labels: I,
        id: NodeId,
        record: &NodeWriteRecord,
    ) -> Result<u64>
    where
        I: IntoIterator<Item = String>,
    {
        self.stage_node_upsert(labels, id, record)
    }

    fn stage_node_upsert<I>(
        &mut self,
        labels: I,
        id: NodeId,
        record: &NodeWriteRecord,
    ) -> Result<u64>
    where
        I: IntoIterator<Item = String>,
    {
        self.ensure_claimed_for_staging()?;
        let lsn = self.alloc_lsn();
        let mut label_ids: Vec<u32> = labels
            .into_iter()
            .map(|name| self.label_dict.intern(&name).get())
            .collect();
        label_ids.sort_unstable();
        label_ids.dedup();

        let key = MemKey::Node { id };
        // The record as staged carries `label_ids`; encoded without a copy
        // of its properties.
        let payload = NodeWriteRecord::encode_with_labels(record, &label_ids)?;
        let entry = WalEntry {
            key: key.clone(),
            op: WalOp::Upsert(payload.to_vec()),
            lsn,
        };
        self.append_pending(entry, MemOp::Upsert(payload), lsn, key)?;
        // Keep the transactional unique-value index in step with the staged
        // batch: the upsert is a full-record replacement, so the record's
        // label set + property map fully determine the node's tuples.
        let names: Vec<&str> = label_ids
            .iter()
            .filter_map(|&lid| self.label_dict.name(namidb_core::LabelId::new(lid)))
            .collect();
        self.unique_index
            .apply_upsert(id, &names, &record.properties);
        // 3.6 fmw: log the write for concurrent statements in flight.
        if self.concurrent_fork.is_none() && self.concurrent_log.logging() {
            let mut keys = Vec::new();
            crate::concurrent::node_upsert_footprint(&mut keys, id, &names, &record.properties);
            self.concurrent_log.record(&keys);
        }
        self.pending_types.observe(
            &self.current,
            self.pending.records.len() - 1,
            &names,
            &record.properties,
        );
        self.node_keys
            .observe(self.pending.records.len() - 1, &record.properties);
        Ok(lsn)
    }

    /// Queue a node tombstone. Keyed by `id` alone: a tombstone removes the node
    /// from every label scan regardless of which labels it carried, so the
    /// `label` argument is vestigial (kept for call-site compatibility).
    pub fn tombstone_node(&mut self, _label: impl Into<String>, id: NodeId) -> Result<u64> {
        self.ensure_claimed_for_staging()?;
        let lsn = self.alloc_lsn();
        let key = MemKey::Node { id };
        let entry = WalEntry {
            key: key.clone(),
            op: WalOp::Tombstone,
            lsn,
        };
        self.append_pending(entry, MemOp::Tombstone, lsn, key)?;
        self.unique_index.apply_tombstone(id);
        if self.concurrent_fork.is_none() && self.concurrent_log.logging() {
            let mut keys = Vec::new();
            crate::concurrent::node_tombstone_footprint(&mut keys, id);
            self.concurrent_log.record(&keys);
        }
        Ok(lsn)
    }

    /// Queue an edge upsert. Returns the LSN.
    pub fn upsert_edge(
        &mut self,
        edge_type: impl Into<String>,
        src: NodeId,
        dst: NodeId,
        record: &EdgeWriteRecord,
    ) -> Result<u64> {
        crate::flush::check_edge_record_nesting(&record.properties)?;
        let payload = record.encode()?;
        self.stage_edge_payload(edge_type, src, dst, payload)
    }

    /// [`Self::upsert_edge`] for an already encoded record.
    fn stage_edge_payload(
        &mut self,
        edge_type: impl Into<String>,
        src: NodeId,
        dst: NodeId,
        payload: Bytes,
    ) -> Result<u64> {
        self.ensure_claimed_for_staging()?;
        let lsn = self.alloc_lsn();
        let key = MemKey::Edge {
            edge_type: edge_type.into(),
            src,
            dst,
        };
        self.forget_cached_edge_row(&key);
        self.log_concurrent_edge(&key);
        let entry = WalEntry {
            key: key.clone(),
            op: WalOp::Upsert(payload.to_vec()),
            lsn,
        };
        self.append_pending(entry, MemOp::Upsert(payload), lsn, key)?;
        Ok(lsn)
    }

    /// Queue an edge tombstone. Returns the LSN.
    pub fn tombstone_edge(
        &mut self,
        edge_type: impl Into<String>,
        src: NodeId,
        dst: NodeId,
    ) -> Result<u64> {
        self.ensure_claimed_for_staging()?;
        let lsn = self.alloc_lsn();
        let key = MemKey::Edge {
            edge_type: edge_type.into(),
            src,
            dst,
        };
        self.forget_cached_edge_row(&key);
        self.log_concurrent_edge(&key);
        let entry = WalEntry {
            key: key.clone(),
            op: WalOp::Tombstone,
            lsn,
        };
        self.append_pending(entry, MemOp::Tombstone, lsn, key)?;
        Ok(lsn)
    }

    // ── Parallel relationships (3.6, see `crate::parallel_edges`; the
    // instance write API is in `edge_rows`) ─────────────────────────────

    /// Whether `edge_type` may already hold parallel relationship rows, in
    /// the committed manifest or in this uncommitted batch.
    pub fn edge_type_has_parallel_rows(&self, edge_type: &str) -> bool {
        self.current.manifest.has_parallel_edges(edge_type)
            || self.pending_parallel_types.contains(edge_type)
    }

    /// Stage a full physical row, or a tombstone once no relationship is left.
    /// `creates`: the write adds or replaces a relationship (`CREATE`), so
    /// the row-size cap applies; `SET` and `DELETE` of an instance are only
    /// bounded by the batch's staged-bytes cap, so a row that is already
    /// large can always be shrunk.
    pub(super) fn put_edge_row_payload(
        &mut self,
        edge_type: &str,
        src: NodeId,
        dst: NodeId,
        row: Option<crate::parallel_edges::ParallelRow>,
        schema_version: u64,
        creates: bool,
    ) -> Result<u64> {
        let parallel = row.as_ref().is_some_and(|row| row.is_parallel());
        match row.and_then(crate::parallel_edges::ParallelRow::into_properties) {
            None => self.tombstone_edge(edge_type.to_string(), src, dst),
            Some(properties) => {
                let record = EdgeWriteRecord {
                    properties,
                    schema_version,
                };
                if !parallel {
                    return self.upsert_edge(edge_type.to_string(), src, dst, &record);
                }
                // 3.6: the whole row is rewritten and the batch keeps
                // every version, so bound both the row and the batch's
                // rewritten bytes before staging anything.
                crate::flush::check_edge_record_nesting(&record.properties)?;
                let payload = record.encode()?;
                let row_cap = crate::parallel_edges::max_row_bytes();
                if creates && payload.len() > row_cap {
                    return Err(Error::precondition(format!(
                        "the `{edge_type}` relationships between these two nodes would need a \
                         {} byte row, over NAMIDB_PARALLEL_EDGES_MAX_ROW_BYTES={row_cap}",
                        payload.len()
                    )));
                }
                // 3.6 cf-edges (PE-5): charged to the request that staged it.
                let len = payload.len();
                self.admit_parallel_bytes(edge_type, len)?;
                self.pending_parallel_types.insert(edge_type.to_string());
                let lsn = self.stage_edge_payload(edge_type.to_string(), src, dst, payload)?;
                self.note_parallel_bytes(len);
                Ok(lsn)
            }
        }
    }

    pub(super) fn reject_reserved_edge_properties(record: &EdgeWriteRecord) -> Result<()> {
        if record
            .properties
            .keys()
            .any(|name| crate::parallel_edges::is_reserved_property(name))
        {
            return Err(Error::precondition(format!(
                "relationship property name `{}` is reserved",
                crate::parallel_edges::PARALLEL_PROPERTY
            )));
        }
        Ok(())
    }

    /// Durability boundary: seal the pending batch into a WAL segment,
    /// PUT it, CAS a new manifest version that references it, and
    /// only THEN apply the records to the live memtable.
    ///
    /// ## Cadence trade-off
    ///
    /// Each call costs **two object-store round-trips**: one WAL PUT and
    /// one manifest CAS PUT. On loopback / in-memory stores that's
    /// invisible; on real S3 it's the dominant cost of an ingest loop.
    /// Measured against Cloudflare R2 from a laptop the round-trip is
    /// ~750 ms; against same-region EC2 it's ~5–15 ms.
    ///
    /// The caller decides how often to invoke this:
    ///
    /// - **Tight cadence** (e.g. one commit per 1 K rows) → small loss
    /// window if the writer crashes (~1 K records of pending work
    /// re-issued on the next `WriterSession::open`), high network
    /// overhead on slow links.
    /// - **Loose cadence** (e.g. one commit per 100 K rows) → 100 K-row
    /// loss window, ~100 × less network overhead.
    ///
    /// As a calibration point: against R2 from a laptop, 1 M nodes with
    /// `commit_batch` every 10 K rows yields ~6.6 K elem/s (100
    /// round-trips × 750 ms = 75 s of network alone). The same workload
    /// with `commit_batch` every 100 K rows clears 10 K elem/s.
    ///
    /// The engine does not pick a cadence for you. A bulk loader should
    /// commit at memtable-flush boundaries (or larger); an interactive
    /// writer that needs read-your-writes durability should commit
    /// more frequently and pay the round-trips.
    ///
    /// ## Failure modes
    ///
    /// - Transient PUT failure → returns the error; the pending batch is
    /// preserved and the writer can retry. The pending WAL `seq` is
    /// unchanged so a retry hits the same object path.
    /// - WAL seq collision (`PutMode::Create` → `AlreadyExists` →
    /// [`Error::Precondition`]) means an orphan segment already sits at
    /// our `seq`: either our own from a prior attempt whose commit failed
    /// after the WAL PUT, or one injected externally. We re-pick a seq
    /// strictly above every segment now visible and retry the commit
    /// ONCE, body-first. The retry recovers only when the manifest body
    /// at `base+1` is still free (i.e. the prior attempt's body PUT had
    /// failed); otherwise it terminates with `ManifestCommitCas`. A
    /// terminal retry failure poisons the session (see [`Self::open`]).
    /// - Manifest CAS loss → returns `ManifestCommitCas`. The segment is
    /// durable in object storage but the manifest does not yet reference
    /// it; the janitor sweeps the orphan. For the single-writer model the
    /// answer is for the caller to drop the session and reopen, at which
    /// point [`Self::open`]'s defensive `list_segments` picks a fresh seq.
    ///
    /// Callers must treat BOTH `Precondition` and `ManifestCommitCas` from
    /// this method as "drop the session and reopen". No data is lost: the
    /// memtable is untouched until the pointer CAS lands, so a failed
    /// commit never ACKs records it did not make durable and referenced.
    pub async fn commit_batch(&mut self) -> Result<CommitOutcome> {
        // 3.8: a statement's own commit is its `commit_wait` phase.
        crate::op_timing::timed_phase(
            crate::op_timing::WritePhase::CommitWait,
            self.commit_batch_untimed(),
        )
        .await
    }

    /// 3.8: wait until the pointer of the last body-acknowledged commit
    /// (`NAMIDB_COMMIT_ACK=body`, see [`crate::commit_ack`]) has landed, so
    /// other processes see every acknowledged commit. A no-op when none is
    /// owed. A pointer that could not be published poisons the session (the
    /// commit is durable; the next claim publishes it).
    pub async fn settle_owed_pointer(&mut self) -> Result<()> {
        let settled = self.manifest_store.settle_owed_pointer().await;
        if settled.is_err() {
            self.poisoned = true;
        }
        settled
    }

    #[instrument(skip(self), fields(
 manifest_version = self.current.manifest.version,
 pending = self.pending.records.len(),
 ))]
    async fn commit_batch_untimed(&mut self) -> Result<CommitOutcome> {
        self.ensure_claimed().await?;
        // A batch a group committer sealed is installed first (3.6 fw1): the
        // next manifest must build on it.
        self.settle_in_flight().await?;
        // A terminal commit failure poisons the session: the single-writer
        // contract is to drop it and reopen. Enforce that here so a
        // contract-violating retry issues no further object-store writes
        // and mints no new orphan segments.
        if self.poisoned {
            return Err(Error::precondition(
                "writer session poisoned by a prior terminal commit failure; drop and reopen",
            ));
        }
        // 3.6 c-edges: rows a write-operator scope still holds are part of
        // the batch. 3.6 c-int2: a settle that fails part-way would leave a
        // prefix of those rows staged; the batch is dropped instead, so no
        // retry can make a partial statement durable.
        self.settle_edge_rows_or_drop_batch()?;
        if self.pending.is_empty() {
            return Ok(CommitOutcome::Empty);
        }
        // Determinate abort point: nothing has been sent yet, so a
        // write deadline that expired during staging (or an operator cancel)
        // fails the commit HERE with the pending batch preserved — instead of
        // starting an unbounded durability tail. Never probe between the WAL
        // PUT and the pointer CAS: that zone must run to a definite outcome
        // (the CAS resolver owns its indeterminacy).
        crate::cancel::check()?;
        // Prepare changes nothing (a failure before the I/O leaves the batch
        // staged). As before, the I/O itself must run to its outcome: it is
        // aborted only at its determinate `cancel::check` boundaries.
        let plan = self.prepare_commit()?;
        // Boxed: the commit's I/O future is deep; keep callers' layouts shallow.
        let durable = Box::pin(plan.run()).await;
        self.finish_commit(durable, pipeline::OnFailure::KeepPending)
            .await
    }

    /// Build the next manifest version that records the pending WAL
    /// segment at `seq`. Always derived from `self.current` (unchanged on
    /// a failed commit attempt), so the resulting version is `base + 1`
    /// and carries exactly one fresh `wal_segments` descriptor at `seq`.
    #[cfg(test)]
    fn build_next(&self, seq: u64, last_lsn: u64) -> Manifest {
        pipeline::next_manifest(
            &self.current,
            self.fence.writer_id,
            &self.label_dict,
            &self.pending_parallel_types,
            &self.wal_store,
            seq,
            last_lsn,
            xxhash_rust::xxh3::xxh3_64(&self.pending.encode()),
        )
    }

    /// Persist the current memtable to `paths.memtable_snapshot()` so
    /// the next cold start can skip the WAL records the snapshot
    /// already covers. Public so callers that drive the cadence
    /// themselves (cloud worker policies, CLI maintenance commands)
    /// can request a snapshot independently of the auto-tick.
    pub async fn write_memtable_snapshot_now(&mut self) -> Result<()> {
        self.ensure_claimed().await?;
        self.write_memtable_snapshot_inner().await?;
        self.commits_since_snapshot = 0;
        Ok(())
    }

    async fn write_memtable_snapshot_inner(&self) -> Result<()> {
        let entries = self
            .memtable
            .iter()
            .map(|(key, entry)| (key.clone(), entry.lsn, entry.op.clone()));
        let snapshot = MemtableSnapshotFile::from_manifest(&self.current.manifest, entries);
        write_memtable_snapshot_for_manifest(
            &self.store,
            self.manifest_store.paths(),
            &self.current.manifest,
            &snapshot,
        )
        .await
    }

    /// Compact every `(kind, scope)` bucket in L0 that holds more than
    /// one SST into a single L1 SST. No-op if every bucket has ≤1 SST.
    /// Does NOT touch the memtable or the pending batch.
    ///
    /// Single-call form: prepare and install run back-to-back under
    /// whatever lock the caller holds. Hosts that must not stall writes
    /// for the duration of the merge use [`Self::compaction_basis`] /
    /// [`CompactionBasis::prepare`] / [`Self::install_prepared_compaction`]
    /// instead, keeping only the manifest CAS under the writer lock.
    #[instrument(skip(self, schema), fields(
 manifest_version = self.current.manifest.version,
 ))]
    pub async fn compact_l0(&mut self, schema: &Schema) -> Result<CompactionOutcome> {
        self.ensure_claimed().await?;
        let prepared =
            prepare_compaction(&self.manifest_store, &self.fence, &self.current, schema).await?;
        self.install_prepared_compaction(prepared).await
    }

    /// Snapshot everything [`CompactionBasis::prepare`] needs — the manifest
    /// store, the fence, and the current manifest — so the caller can
    /// release the writer lock before the expensive prepare phase (input
    /// GETs, row merges, index rebuilds, output PUTs) and re-take it only
    /// for the brief [`Self::install_prepared_compaction`] CAS. Cheap: two
    /// `Arc`-backed clones plus a manifest clone.
    pub fn compaction_basis(&self) -> CompactionBasis {
        CompactionBasis {
            manifest_store: self.manifest_store.clone(),
            fence: self.fence,
            base: self.current.clone(),
            protected_search: Default::default(),
            write_pressure: false,
        }
    }

    /// Fold a compaction prepared off-lock into the CURRENT manifest —
    /// which may have advanced past the prepare's basis via writes and
    /// flushes; the newer SSTs survive and merge on a later sweep — and
    /// commit it. If another compaction already removed one of the merged
    /// inputs, the install aborts with [`Error::Precondition`], `self` is
    /// untouched, and the prepared bodies are left for the janitor's orphan
    /// sweep. On success, performs the same post-commit bookkeeping as
    /// [`Self::compact_l0`].
    #[instrument(skip(self, prepared), fields(
 manifest_version = self.current.manifest.version,
 prepared_base_version = prepared.base_version(),
 ))]
    pub async fn install_prepared_compaction(
        &mut self,
        prepared: PreparedCompaction,
    ) -> Result<CompactionOutcome> {
        self.ensure_claimed().await?;
        self.settle_in_flight().await?; // 3.6 fw1: no manifest change mid-commit
        let outcome =
            install_prepared(&self.manifest_store, &self.fence, &self.current, prepared).await?;
        self.install_current(outcome.committed.clone());
        // Reclaim cache side-map entries for SSTs this compaction merged away.
        self.prune_sst_cache();
        self.recount_node_property_keys().await;
        Ok(outcome)
    }

    /// Install a full-text index rebuilt with the folding analyzer (see
    /// [`crate::PreparedTextReanalysis`]). Refused with
    /// [`Error::Precondition`], leaving `self` untouched, when the index's
    /// definition or segments moved since the prepare; the caller retries.
    #[cfg(feature = "text-index")]
    pub async fn install_text_reanalysis(
        &mut self,
        prepared: crate::PreparedTextReanalysis,
    ) -> Result<CompactionOutcome> {
        self.ensure_claimed().await?;
        self.settle_in_flight().await?; // 3.6 fw1: no manifest change mid-commit
        self.fence.assert_alive(self.current.manifest.epoch)?;
        let outcome = crate::compact::install_text_reanalysis(
            &self.manifest_store,
            &self.fence,
            &self.current,
            prepared,
        )
        .await?;
        self.install_current(outcome.committed.clone());
        self.prune_sst_cache();
        Ok(outcome)
    }

    /// Drop every `SstCache` tier (raw bodies, row groups, metadata, decoded
    /// streams/readers, property indexes, blooms, vector and text indexes) for
    /// immutable objects the current manifest no longer references.
    ///
    /// Scoped to this session's namespace prefix: the cache is shared
    /// process-wide, and this writer's live set says nothing about sibling
    /// namespaces' entries — pruning them here would evict other tenants'
    /// warm state on every flush/compaction.
    fn prune_sst_cache(&self) {
        let Some(cache) = &self.sst_cache else {
            return;
        };
        let prefix = self.manifest_store.paths().namespace_prefix();
        let prefix = prefix.as_ref();
        let mut live: std::collections::HashSet<String> = std::collections::HashSet::new();
        for descriptor in &self.current.manifest.ssts {
            live.insert(format!("{prefix}/{}", descriptor.path));
            if let Some(bloom) = &descriptor.bloom {
                live.insert(format!("{prefix}/{}", bloom.path));
            }
            for index in &descriptor.unique_property_indices {
                live.insert(format!("{prefix}/{}", index.path));
                if let Some(paged) = &index.paged {
                    live.insert(format!("{prefix}/{}", paged.path));
                }
            }
            for index in &descriptor.equality_property_indices {
                live.insert(format!("{prefix}/{}", index.path));
                if let Some(paged) = &index.paged {
                    live.insert(format!("{prefix}/{}", paged.path));
                }
            }
            if let Some(index) = &descriptor.label_index {
                live.insert(format!("{prefix}/{}", index.path));
            }
            if let Some(locator) = &descriptor.node_locator {
                live.insert(format!("{prefix}/{}", locator.path));
            }
        }
        cache.retain_paths(prefix, &live);
    }

    /// Flush the live memtable iff the current manifest already references
    /// `max_wal_segments` or more WAL segments. No-op below the threshold.
    /// Returns `true` when a flush ran.
    ///
    /// Callers (the cloud worker, the bench loaders) use this after each
    /// `commit_batch` to keep the cold-start cost bounded — without it,
    /// every commit appends a WAL segment to the manifest forever and
    /// `recover_memtable` re-replays the entire history on the next mount.
    /// The engine does NOT auto-flush inside `commit_batch` itself because
    /// some workloads (single-shot LDBC bulk load) prefer to batch the
    /// flush at the end and skip the intermediate SSTs.
    ///
    /// The schema is taken from the current manifest; pass `flush(schema)`
    /// explicitly if you need to flush with a *different* schema version.
    #[instrument(skip(self), fields(
 manifest_version = self.current.manifest.version,
 wal_segments = self.current.manifest.wal_segments.len(),
 ))]
    pub async fn maybe_flush(&mut self, max_wal_segments: usize) -> Result<bool> {
        self.ensure_claimed().await?;
        // `0` is the sentinel for "auto-flush disabled" so the caller can
        // express that in config without a `None`-wrapping ceremony.
        if max_wal_segments == 0 || self.current.manifest.wal_segments.len() < max_wal_segments {
            return Ok(false);
        }
        let schema = self.current.manifest.schema.clone();
        self.flush(schema).await?;
        Ok(true)
    }

    /// Freeze the live memtable and run the SST flush path.
    /// Implicitly commits any pending batch first so the caller doesn't
    /// strand records mid-flush.
    #[instrument(skip(self, schema), fields(
 manifest_version = self.current.manifest.version,
 ))]
    pub async fn flush(&mut self, schema: Schema) -> Result<FlushOutcome> {
        self.ensure_claimed().await?;
        self.settle_replay_scan();
        match self
            .flush_once(schema.clone(), SearchSegmentLimit::Configured)
            .await
        {
            Err(error) if error.is_search_segment_cap() => {
                // A search index is at its segment ceiling. The failed flush
                // changed nothing; consolidate that index's segments now (a
                // bounded, search-only pass) and flush again, rather than
                // refusing the flush until some later compaction runs.
                tracing::info!(%error, "flush at the search segment ceiling; compacting first");
                // Delta runs first: short and proportional to the deltas. A
                // run cannot always free a slot (one huge delta behind the
                // base), so fall back to a full search pass, which rebuilds
                // the base when it must.
                self.compact_search_deltas().await?;
                match self
                    .flush_once(schema.clone(), SearchSegmentLimit::Configured)
                    .await
                {
                    Err(error) if error.is_search_segment_cap() => {
                        self.compact_search_segments().await?;
                        self.flush_once(schema, SearchSegmentLimit::Configured)
                            .await
                    }
                    other => other,
                }
            }
            other => other,
        }
    }

    /// Run one delta-run-only search compaction pass
    /// ([`CompactionBasis::prepare_search_deltas`]) and install it.
    pub async fn compact_search_deltas(&mut self) -> Result<CompactionOutcome> {
        self.ensure_claimed().await?;
        let basis = self.compaction_basis();
        let schema = basis.schema().clone();
        let prepared = basis.prepare_search_deltas(&schema).await?;
        self.install_prepared_compaction(prepared).await
    }

    /// Run one search-only compaction pass ([`CompactionBasis::prepare_search_only`])
    /// against the current manifest and install it.
    pub async fn compact_search_segments(&mut self) -> Result<CompactionOutcome> {
        self.ensure_claimed().await?;
        let basis = self.compaction_basis();
        let schema = basis.schema().clone();
        let prepared = basis.prepare_search_only(&schema).await?;
        self.install_prepared_compaction(prepared).await
    }

    /// [`Self::flush`] without its inline search compaction, for callers that
    /// hold a shared writer lock and must not compact under it: a search
    /// index at `NAMIDB_SEARCH_LSM_MAX_SEGMENTS` takes the delta anyway, up
    /// to the protocol ceiling ([`crate::search_lsm::MAX_ACTIVE_SEARCH_SEGMENTS`]),
    /// and only there fails with [`Error::is_search_segment_cap`], changing
    /// nothing. The caller schedules the compaction.
    pub async fn try_flush(&mut self, schema: Schema) -> Result<FlushOutcome> {
        self.ensure_claimed().await?;
        self.flush_once(schema, SearchSegmentLimit::ProtocolCeiling)
            .await
    }

    async fn flush_once(
        &mut self,
        schema: Schema,
        limit: SearchSegmentLimit,
    ) -> Result<FlushOutcome> {
        self.settle_in_flight().await?; // 3.6 fw1: no manifest change mid-commit
                                        // Any off-lock flush cut before this one covers rows this flush is
                                        // about to write; it must not install afterwards.
        self.flush_lineage = next_flush_lineage();
        let _ = self.commit_batch().await?;
        // An idle writer still owes the advisory of its last commit; every
        // periodic flush tick settles it even when the memtable is empty.
        if let Err(error) = self.manifest_store.publish_pending_advisory().await {
            tracing::warn!(error = %error, "advisory current.json PUT failed; still owed");
        }
        let schema = self.resolve_pending_types(schema).await?;
        if self.memtable.is_empty() {
            self.start_idle_search_generations().await?;
        }
        let frozen = self.memtable.freeze();
        // `freeze` took the rows out of the live memtable: the flush holds
        // them until it ends, and forks that started before may hold them
        // after (see `retire_memtable_rows`).
        let frozen_bytes = frozen.bytes_estimate();
        let _in_flight = FlushRowsInFlight::hold(frozen_bytes);
        let mut restore = FrozenMemtableRestoreGuard::new(
            &mut self.memtable,
            &mut self.published_memtable,
            frozen,
        );
        let outcome = match crate::flush::flush_limited(
            &self.manifest_store,
            &self.fence,
            &self.current,
            restore.frozen(),
            schema,
            limit,
        )
        .await
        {
            Ok(outcome) => {
                restore.disarm();
                outcome
            }
            Err(e) => {
                // The flush failed before the manifest CAS committed the SSTs,
                // so `frozen` is durable in nothing but its WAL segments (still
                // referenced by `self.current`, which we did NOT advance). But
                // `freeze()` already drained those rows out of the live
                // memtable: without restoring them they would vanish from every
                // read, and the next *successful* flush — which clears the WAL
                // segment references — would lose them permanently. Put them
                // back and re-publish so the rows stay visible and the next
                // flush retries them.
                restore.restore_now();
                return Err(e);
            }
        };
        // Release the guard's disjoint mutable field borrows before publishing
        // the newly committed manifest through the rest of the session.
        drop(restore);
        self.retire_memtable_rows(frozen_bytes);
        self.install_current(outcome.committed.clone());
        // Drop cache side-map entries for SSTs this flush superseded, so the
        // (formerly insert-only) metadata/edge-stream/edge-reader maps do not
        // grow without bound under flush/compaction churn.
        self.prune_sst_cache();
        // The flush emptied the live memtable (memtable.freeze() drained
        // it), so the published snapshot must reset to empty too.
        self.refresh_published();
        // A flush only moves the same logical rows from memtable/WAL into
        // immutable SSTs. Both logical property caches remain exact and must
        // stay warm across periodic loader flushes.
        //
        // The claimant tier is physical rather than logical: the fresh SST
        // sidecars now cover these rows and the live memtable is empty. Replace
        // only that snapshot-pinned cell so its memory is released while
        // unique/global logical caches and the NodeView generation stay hot.
        self.property_index_cache.reset_memtable_claimants();
        //
        // Partial UNIQUE maps are different: they duplicate the point answers
        // now present in the freshly committed sidecars. Reclaim them at this
        // generation boundary so incremental MERGE memory is bounded by the
        // rows touched between flushes, not by the lifetime of the writer.
        self.unique_index.drop_partial_maps();
        self.recount_node_property_keys().await;
        Ok(outcome)
    }

    /// Start a Building generation for every search index created over
    /// existing nodes that no flush has started yet (see
    /// [`crate::search_lsm_flush::idle_building_generations`]), so an idle
    /// namespace activates it too. Returns whether a manifest was committed.
    pub async fn start_idle_search_generations(&mut self) -> Result<bool> {
        self.ensure_claimed().await?;
        self.settle_in_flight().await?; // 3.6 fw1: no manifest change mid-commit
        let store = self.manifest_store.store().clone();
        let paths = self.manifest_store.paths().clone();
        let (states, descriptors) = crate::search_lsm_flush::idle_building_generations(
            &store,
            &paths,
            &self.current.manifest,
        )
        .await?;
        if states.is_empty() {
            return Ok(false);
        }
        self.fence.assert_alive(self.current.manifest.epoch)?;
        let mut next = self.current.manifest.next_version(self.fence.writer_id);
        next.ssts.extend(descriptors);
        next.search_lsm.extend(states);
        let committed = self
            .manifest_store
            .commit(&self.fence, &self.current, next)
            .await?;
        self.install_current(committed);
        self.refresh_published();
        Ok(true)
    }

    /// Start a flush whose expensive part runs WITHOUT the writer.
    ///
    /// [`Self::flush`] holds `&mut self` while it encodes the memtable into
    /// SSTs and uploads them, which on a remote store with a large memtable
    /// is seconds to tens of seconds during which no write can run. This is
    /// the same flush split in three:
    ///
    /// 1. `begin_background_flush` (with the writer): commit the pending
    ///    batch, settle pending property types, and checkpoint the memtable
    ///    in O(1) without draining it. Returns `None` when there is nothing
    ///    to flush.
    /// 2. [`BackgroundFlush::build`] (without the writer): build and upload
    ///    the SSTs and search deltas of the checkpoint. Writes keep
    ///    committing to the WAL and memtable meanwhile, and reads keep
    ///    seeing the checkpointed rows in the memtable.
    /// 3. [`Self::install_background_flush`] (with the writer): commit a
    ///    manifest that adds the uploaded objects and retires exactly the WAL
    ///    segments the checkpoint covered, then release the flushed versions
    ///    from the memtable.
    ///
    /// Crash safety is the synchronous flush's: until step 3 commits, the
    /// uploaded objects are unreferenced and every checkpointed row is still
    /// in a WAL segment the manifest lists; after it, those rows are in SSTs
    /// and every later row is in a WAL segment the new manifest keeps. A
    /// failed build changes nothing at all. Step 3 refuses (returning
    /// [`BackgroundFlushInstall::Superseded`]) when anything but WAL commits
    /// changed the manifest since step 1 (a compaction, DDL, a synchronous
    /// flush, a reopen): the rows simply stay in the memtable for the next
    /// flush, and the orphaned objects are swept by the janitor.
    pub async fn begin_background_flush(&mut self) -> Result<Option<BackgroundFlush>> {
        self.ensure_claimed().await?;
        self.settle_replay_scan();
        self.settle_in_flight().await?; // 3.6 fw1: no manifest change mid-commit
        let _ = self.commit_batch().await?;
        if let Err(error) = self.manifest_store.publish_pending_advisory().await {
            tracing::warn!(error = %error, "advisory current.json PUT failed; still owed");
        }
        let schema = self.current.manifest.schema.clone();
        let schema = self.resolve_pending_types(schema).await?;
        if self.memtable.is_empty() {
            self.start_idle_search_generations().await?;
            return Ok(None);
        }
        self.fence.assert_alive(self.current.manifest.epoch)?;
        Ok(Some(BackgroundFlush {
            manifest_store: self.manifest_store.clone(),
            base: self.current.clone(),
            frozen: self.memtable.checkpoint(),
            schema,
            lineage: self.flush_lineage,
            retired_wal_seq: self
                .current
                .manifest
                .wal_segments
                .iter()
                .map(|segment| segment.seq)
                .max(),
        }))
    }

    /// Commit an off-lock flush built by [`BackgroundFlush::build`]. See
    /// [`Self::begin_background_flush`].
    pub async fn install_background_flush(
        &mut self,
        built: BuiltBackgroundFlush,
    ) -> Result<BackgroundFlushInstall> {
        self.ensure_claimed().await?;
        self.settle_in_flight().await?; // 3.6 fw1: no manifest change mid-commit
        let BuiltBackgroundFlush {
            base,
            frozen,
            lineage,
            retired_wal_seq,
            uploaded,
        } = built;
        if lineage != self.flush_lineage {
            return Ok(BackgroundFlushInstall::Superseded);
        }
        // A compaction that committed while the flush was built changed only
        // which objects hold the same logical rows. Rebase onto it instead of
        // throwing the flush away: a superseded flush is redone under the
        // writer lock, which is exactly when writes queue behind it.
        let (uploaded, rebased_barriers) =
            if flush_basis_unchanged(&base.manifest, &self.current.manifest)? {
                (uploaded, Vec::new())
            } else if only_compaction_changed(&base.manifest, &self.current.manifest)? {
                match uploaded.rebase(
                    &base.manifest,
                    &self.current.manifest,
                    self.manifest_store.paths(),
                )? {
                    Some(rebased) => rebased,
                    None => return Ok(BackgroundFlushInstall::Superseded),
                }
            } else {
                return Ok(BackgroundFlushInstall::Superseded);
            };
        if self.poisoned {
            return Err(Error::precondition(
                "writer session poisoned by a prior terminal commit failure; drop and reopen",
            ));
        }
        self.fence.assert_alive(self.current.manifest.epoch)?;
        // Commit whatever is staged first, exactly like a synchronous flush:
        // the manifest below is derived from the then-current one.
        let _ = self.commit_batch().await?;
        let ssts_written = uploaded.ssts_written;
        let bloom_sidecars_written = uploaded.bloom_sidecars_written;
        let mut next = self.current.manifest.next_version(self.fence.writer_id);
        next.label_dict = self.label_dict.clone();
        uploaded.apply(&mut next);
        // Retire exactly the segments the checkpoint covered; the ones
        // committed while the flush was built hold rows it does not.
        if let Some(retired) = retired_wal_seq {
            next.wal_segments.retain(|segment| segment.seq > retired);
        }
        if !rebased_barriers.is_empty() {
            if crate::search_lsm::validate_search_lsm(&next).is_err() {
                tracing::debug!("rebased background flush fails Search-LSM validation; redoing it");
                return Ok(BackgroundFlushInstall::Superseded);
            }
            crate::search_lsm_flush::upload_rebased_barriers(
                self.manifest_store.store(),
                rebased_barriers,
            )
            .await?;
            tracing::debug!(
                version = self.current.manifest.version,
                "rebased background flush onto a concurrent compaction"
            );
        }
        let committed = self
            .manifest_store
            .commit(&self.fence, &self.current, next)
            .await?;
        self.install_current(committed.clone());
        let live_before = self.memtable.bytes_estimate();
        let released = self.memtable.release_flushed(&frozen);
        let released_bytes = live_before.saturating_sub(self.memtable.bytes_estimate());
        self.retire_memtable_rows(released_bytes);
        self.prune_sst_cache();
        self.refresh_published();
        // Same physical-tier resets as a synchronous flush (see `flush`),
        // except that the newest full-text analyses stay while the memtable
        // still holds more rows than one read merges: rows written during
        // the flush stay unflushed, and the next read carries an analysis
        // over the released and new rows instead of analysing every
        // remaining document again (3.8).
        #[cfg(feature = "text-index")]
        let keep_fresh_text = {
            let limit = crate::search_freshness::fresh_text_max_docs();
            limit > 0 && self.memtable.len() > limit / 2
        };
        #[cfg(not(feature = "text-index"))]
        let keep_fresh_text = false;
        if keep_fresh_text {
            self.property_index_cache
                .reset_memtable_claimants_keeping_fresh_text(released_bytes);
        } else {
            self.property_index_cache.reset_memtable_claimants();
        }
        self.unique_index.drop_partial_maps();
        tracing::debug!(
            released,
            remaining = self.memtable.len(),
            version = committed.manifest.version,
            "installed background flush"
        );
        self.recount_node_property_keys().await;
        Ok(BackgroundFlushInstall::Installed(Box::new(FlushOutcome {
            committed,
            ssts_written,
            bloom_sidecars_written,
        })))
    }

    /// Attach offline-built SSTs into a FRESH namespace as ONE new manifest
    /// version (RFC-023). PUTs every body + bloom + unique-property sidecar
    /// via the size-adaptive uploader, then commits `next_version` with
    /// `schema` REPLACING the base schema and `.ssts` extended with the built
    /// descriptors — exactly the "PUT N immutable SSTs, then one CAS" shape
    /// `flush` already uses, minus the in-process memtable build.
    ///
    /// **Fresh-namespace-only.** The schema is a *replace* and the SST set an
    /// *extend-from-empty*, both safe only on a bootstrap namespace with no
    /// SSTs and no WAL segments; importing into a populated namespace would
    /// clobber other labels' schema and orphan their indexes.
    ///
    /// Error contract mirrors `flush`/`commit`: [`Error::Fenced`] ⇒ abort and
    /// drop the session; a lost manifest CAS ⇒ retryable (already-PUT bodies
    /// are harmless orphans the janitor sweeps).
    pub async fn attach_ssts(
        &mut self,
        built: Vec<crate::flush::builder::BuiltSst>,
        schema: Schema,
    ) -> Result<FlushOutcome> {
        self.ensure_claimed().await?;
        self.settle_in_flight().await?; // 3.6 fw1: no manifest change mid-commit
        self.fence.assert_alive(self.current.manifest.epoch)?;
        if !self.current.manifest.ssts.is_empty() || !self.current.manifest.wal_segments.is_empty()
        {
            return Err(Error::invariant(
                "attach_ssts requires a fresh namespace (no SSTs, no WAL segments)",
            ));
        }
        if built.is_empty() {
            return Ok(FlushOutcome {
                committed: self.current.clone(),
                ssts_written: 0,
                bloom_sidecars_written: 0,
            });
        }

        // Preflight every raw LabelId baked into the opaque node bodies before
        // issuing a single PUT. Independently-built SSTs used to carry
        // singleton dictionaries, so A and B both encoded label id 0 and the
        // second label was silently read back as the first. The builder now
        // uses the schema's stable complete mapping; this guard also rejects
        // legacy/conflicting BuiltSst values explicitly instead of committing
        // corrupt label authority.
        let mut names_by_id: std::collections::BTreeMap<u32, String> = self
            .current
            .manifest
            .label_dict
            .iter()
            .map(|(id, name)| (id.get(), name.to_string()))
            .collect();
        let mut ids_by_name: std::collections::BTreeMap<String, u32> = names_by_id
            .iter()
            .map(|(id, name)| (name.clone(), *id))
            .collect();
        for sst in &built {
            for (raw_id, name) in sst.label_entries() {
                if let Some(existing) = names_by_id.get(&raw_id) {
                    if existing != &name {
                        return Err(Error::precondition(format!(
                            "offline SST label dictionary conflict: id {raw_id} means \
                             '{existing}' in one input and '{name}' in another"
                        )));
                    }
                }
                if let Some(existing) = ids_by_name.get(&name) {
                    if *existing != raw_id {
                        return Err(Error::precondition(format!(
                            "offline SST label dictionary conflict: label '{name}' uses \
                             ids {existing} and {raw_id}"
                        )));
                    }
                }
                names_by_id.insert(raw_id, name.clone());
                ids_by_name.insert(name, raw_id);
            }
        }
        let mut attached_label_dict = LabelDictionary::new();
        for (expected, (raw_id, name)) in names_by_id.into_iter().enumerate() {
            let expected = u32::try_from(expected)
                .map_err(|_| Error::invariant("offline label dictionary exceeds u32 ids"))?;
            if raw_id != expected {
                return Err(Error::precondition(format!(
                    "offline SST label dictionary is not contiguous: expected id {expected}, \
                     found {raw_id}"
                )));
            }
            let installed = attached_label_dict.intern(&name).get();
            if installed != raw_id {
                return Err(Error::invariant(
                    "offline label dictionary reconstruction changed a raw id",
                ));
            }
        }

        // 1. Decompose every BuiltSst into its PUT bodies + manifest
        //    descriptor. `into_parts` is the in-crate accessor that reads
        //    PendingSst's private fields (defined inside flush::builder).
        let store = self.manifest_store.store().clone();
        let mut descriptors = Vec::with_capacity(built.len());
        let mut put_futures: Vec<ObjectUploadFuture> = Vec::with_capacity(built.len() * 2);
        let mut bloom_count = 0usize;
        let mut attached_max_lsn = 0u64;
        for b in built {
            let (body_path, body, bloom, sidecars, descriptor) = b.into_parts();
            attached_max_lsn = attached_max_lsn.max(descriptor.max_lsn);
            let store_ref = store.clone();
            put_futures.push(Box::pin(async move {
                crate::flush::put_sidecar_payload(store_ref, &body_path, body).await
            }));
            if let Some((bloom_path, bloom_body)) = bloom {
                bloom_count += 1;
                let store_ref = store.clone();
                put_futures.push(Box::pin(async move {
                    crate::flush::put_object(store_ref, &bloom_path, bloom_body).await
                }));
            }
            for (sidecar_path, sidecar_body) in sidecars {
                let store_ref = store.clone();
                put_futures.push(Box::pin(async move {
                    crate::flush::put_sidecar_payload(store_ref, &sidecar_path, sidecar_body).await
                }));
            }
            descriptors.push(descriptor);
        }
        let ssts_written = descriptors.len();

        // 2. I/O phase — bounded concurrent PUTs. Await every sibling even
        // after one fails so each multipart uploader can run its abort path;
        // queued objects are admitted gradually instead of opening every
        // object upload in the import at once.
        await_all_object_uploads(put_futures).await?;

        // 3. Commit phase — one new manifest version (mirrors flush()).
        let mut next = self.current.manifest.next_version(self.fence.writer_id);
        next.schema = schema; // REPLACE (fresh-namespace-only)
        next.label_dict = attached_label_dict.clone();
        next.ssts.extend(descriptors); // extend == set on a fresh base
        next.wal_segments.clear();
        let committed = self
            .manifest_store
            .commit(&self.fence, &self.current, next)
            .await?;

        // 4. Post-commit fixup (mirror flush()) + the PR#40 next_lsn rebase:
        //    seed past the attached SST high-water so a later online write
        //    cannot be silently shadowed by an attached row.
        self.install_current(committed.clone());
        self.label_dict = attached_label_dict;
        self.next_lsn = self.next_lsn.max(attached_max_lsn.saturating_add(1)).max(1);
        self.refresh_published();
        self.property_index_cache.reset();
        // 3.6 fmw: logical state changed outside the staging chokepoints.
        self.concurrent_log.bump_epoch();
        self.unique_index.reset();

        Ok(FlushOutcome {
            committed,
            ssts_written,
            bloom_sidecars_written: bloom_count,
        })
    }

    /// Register a DiskANN/Vamana vector index — the execution half of
    /// `CREATE VECTOR INDEX` (RFC-030).
    ///
    /// This is a **metadata-only** manifest commit: it appends `desc` to
    /// [`Manifest::vector_indexes`] and commits one new manifest version,
    /// staging **no** memtable rows and writing **no** WAL segment. (It is
    /// DDL, not a row write; routing it through [`commit_batch`](Self::commit_batch)
    /// would stage an empty batch and burn a WAL seq for nothing.) The
    /// compaction build hook materializes the matching `SstKind::VectorGraph`
    /// body lazily on the next sweep — registering the descriptor does not
    /// build the graph.
    ///
    /// Rejects a duplicate index (same `name`, or the same
    /// `(label, property, metric)` target already covered) so two
    /// `CREATE VECTOR INDEX` statements for one property cannot race to build
    /// two graphs over it. With `if_not_exists`, a duplicate is instead a no-op
    /// success returning the current manifest version (`IF NOT EXISTS`); the
    /// int8/cosine misconfiguration check is never suppressed.
    ///
    /// Returns the new manifest version. Error contract mirrors
    /// [`attach_ssts`](Self::attach_ssts): [`Error::Fenced`] ⇒ abort and drop
    /// the session; a lost manifest CAS ⇒ retryable.
    pub async fn register_vector_index(
        &mut self,
        desc: VectorIndexDescriptor,
        if_not_exists: bool,
    ) -> Result<u64> {
        self.ensure_claimed().await?;
        self.settle_in_flight().await?; // 3.6 fw1: no manifest change mid-commit
        self.fence.assert_alive(self.current.manifest.epoch)?;
        // int8 quantization is cosine-only (the scale-invariant Int8Space).
        // Reject the misconfiguration here — fail-fast — rather than committing a
        // descriptor whose `build_body` would later error and wedge EVERY
        // compaction for the namespace (the descriptor lives in the manifest).
        // `IF NOT EXISTS` suppresses only *existence* conflicts, not this
        // misconfiguration, so the check stays unconditional.
        if desc.quantization == crate::manifest::VectorQuantization::Int8
            && desc.metric != crate::manifest::VectorMetric::Cosine
        {
            return Err(Error::precondition(format!(
                "vector index `{}`: int8 quantization requires metric cosine",
                desc.name
            )));
        }
        for existing in &self.current.manifest.vector_indexes {
            if existing.name == desc.name {
                // A same-name index already exists: idempotent no-op under
                // `IF NOT EXISTS`, otherwise an error (mirrors
                // `create_property_index_named`).
                if if_not_exists {
                    return Ok(self.current.manifest.version);
                }
                return Err(Error::precondition(format!(
                    "a vector index named `{}` already exists",
                    desc.name
                )));
            }
            if existing.matches(&desc.label, &desc.property, desc.metric) {
                if if_not_exists {
                    return Ok(self.current.manifest.version);
                }
                return Err(Error::precondition(format!(
                    "a vector index on ({}:{}) with metric `{}` already exists: `{}`",
                    desc.label,
                    desc.property,
                    desc.metric.builtin_name(),
                    existing.name
                )));
            }
        }

        // Mirror attach_ssts/flush: derive the next version (next_version
        // clones vector_indexes forward), push the descriptor, commit, then
        // refresh the published view so subsequent reads plan against the new
        // catalog.
        let mut next = self.current.manifest.next_version(self.fence.writer_id);
        next.search_index_builds
            .retain(|state| state.kind != SstKind::VectorGraph || state.name != desc.name);
        let name = desc.name.clone();
        next.vector_indexes.push(desc);
        let committed = self
            .manifest_store
            .commit(&self.fence, &self.current, next)
            .await?;
        // 3.8: the wait until its first base build is measured.
        crate::search_progress::note_index_created(&name);
        let version = committed.manifest.version;
        self.install_current(committed);
        self.refresh_published();
        self.property_index_cache.reset_preserving_node_counts();
        // 3.6 fmw: logical state changed outside the staging chokepoints.
        self.concurrent_log.bump_epoch();
        self.unique_index.reset();
        Ok(version)
    }

    /// Register a full-text (BM25) index. A **metadata-only** manifest commit
    /// (mirrors [`register_vector_index`](Self::register_vector_index)): appends
    /// `desc` to [`Manifest::text_indexes`], stages no rows and no WAL. The
    /// compaction build hook materializes the `SstKind::TextIndex` body lazily on
    /// the next sweep. Rejects a duplicate by name or by `(label, properties)`
    /// target; with `if_not_exists`, a duplicate is a no-op success returning the
    /// current manifest version. Returns the new manifest version.
    pub async fn register_text_index(
        &mut self,
        desc: TextIndexDescriptor,
        if_not_exists: bool,
    ) -> Result<u64> {
        self.ensure_claimed().await?;
        self.settle_in_flight().await?; // 3.6 fw1: no manifest change mid-commit
        self.fence.assert_alive(self.current.manifest.epoch)?;
        let analyzer = desc.effective_analyzer();
        if analyzer.is_language() && !crate::text::language_analyzers_enabled() {
            return Err(Error::precondition(format!(
                "the `{}` full-text analyzer is disabled on this server \
                 (NAMIDB_TEXT_LANGUAGE_ANALYZERS=0); use 'folded' or 'exact'",
                analyzer.as_str()
            )));
        }
        for existing in &self.current.manifest.text_indexes {
            if existing.name == desc.name {
                // Idempotent no-op under `IF NOT EXISTS`, else an error.
                if if_not_exists {
                    return Ok(self.current.manifest.version);
                }
                return Err(Error::precondition(format!(
                    "a text index named `{}` already exists",
                    desc.name
                )));
            }
            if existing.matches(&desc.label, &desc.properties) {
                if if_not_exists {
                    return Ok(self.current.manifest.version);
                }
                return Err(Error::precondition(format!(
                    "a text index on ({}:{}) already exists: `{}`",
                    desc.label,
                    desc.properties.join(","),
                    existing.name
                )));
            }
        }

        let mut next = self.current.manifest.next_version(self.fence.writer_id);
        next.search_index_builds
            .retain(|state| state.kind != SstKind::TextIndex || state.name != desc.name);
        let name = desc.name.clone();
        next.text_indexes.push(desc);
        // A language analyzer needs a 3.6 reader: raise the stamp in the same
        // commit that makes the index visible.
        crate::format::stamp_feature_formats(&mut next);
        let committed = self
            .manifest_store
            .commit(&self.fence, &self.current, next)
            .await?;
        // 3.8: the wait until its first base build is measured.
        crate::search_progress::note_index_created(&name);
        let version = committed.manifest.version;
        self.install_current(committed);
        self.refresh_published();
        self.property_index_cache.reset_preserving_node_counts();
        // 3.6 fmw: logical state changed outside the staging chokepoints.
        self.concurrent_log.bump_epoch();
        self.unique_index.reset();
        Ok(version)
    }

    /// Drop a vector index — the execution half of `DROP VECTOR INDEX`, the
    /// unregister counterpart of [`register_vector_index`](Self::register_vector_index).
    ///
    /// A **metadata-only** manifest commit that removes the descriptor from
    /// [`Manifest::vector_indexes`] AND drops every `SstKind::VectorGraph`
    /// descriptor scoped to the index in the **same** commit, so no manifest
    /// version ever shows a `.vg` body without its descriptor (the janitor
    /// reclaims the unreferenced bodies on its next sweep). Once committed the
    /// write path stops enforcing the index's dimension and compaction stops
    /// rebuilding the graph — this is the remedy for a misconfigured
    /// `CREATE VECTOR INDEX` (e.g. a wrong `DIMENSION`) that would otherwise
    /// reject writes to the property forever.
    ///
    /// A missing name is an error; with `if_exists` it is instead a no-op
    /// success returning the current manifest version (`IF EXISTS`). Returns
    /// the new manifest version. Error contract mirrors
    /// [`register_vector_index`](Self::register_vector_index).
    pub async fn drop_vector_index(&mut self, name: &str, if_exists: bool) -> Result<u64> {
        self.ensure_claimed().await?;
        self.settle_in_flight().await?; // 3.6 fw1: no manifest change mid-commit
        self.fence.assert_alive(self.current.manifest.epoch)?;
        if !self
            .current
            .manifest
            .vector_indexes
            .iter()
            .any(|d| d.name == name)
        {
            if if_exists {
                return Ok(self.current.manifest.version);
            }
            return Err(Error::precondition(format!(
                "no vector index named `{name}` exists"
            )));
        }

        let mut next = self.current.manifest.next_version(self.fence.writer_id);
        next.vector_indexes.retain(|d| d.name != name);
        next.search_index_builds
            .retain(|state| state.kind != SstKind::VectorGraph || state.name != name);
        next.search_lsm.retain(|state| {
            state.kind != crate::search_lsm::SearchLsmKind::Vector || state.index_name != name
        });
        next.ssts
            .retain(|d| !(d.kind == SstKind::VectorGraph && d.scope == name));
        let committed = self
            .manifest_store
            .commit(&self.fence, &self.current, next)
            .await?;
        let version = committed.manifest.version;
        self.install_current(committed);
        // The manifest no longer references the `.vg` objects. Release both
        // decoded graphs and cached bodies immediately (and reject a late
        // decode from a stale pinned snapshot) instead of waiting for LRU
        // pressure.
        self.prune_sst_cache();
        self.refresh_published();
        self.property_index_cache.reset_preserving_node_counts();
        // 3.6 fmw: logical state changed outside the staging chokepoints.
        self.concurrent_log.bump_epoch();
        Ok(version)
    }

    /// Drop a full-text (BM25) index — the execution half of `DROP INDEX`, the
    /// unregister counterpart of [`register_text_index`](Self::register_text_index)
    /// (mirrors [`drop_vector_index`](Self::drop_vector_index)): removes the
    /// descriptor from [`Manifest::text_indexes`] and every `SstKind::TextIndex`
    /// descriptor scoped to the index in the same metadata-only commit. Once
    /// committed `CALL search.bm25` falls back to the exact flat scan and
    /// compaction stops re-tokenizing the corpus; the `(label, properties)`
    /// slot is free for a corrected `CREATE FULLTEXT INDEX`. A missing name is
    /// an error, or a no-op success with `if_exists`. Returns the new manifest
    /// version.
    pub async fn drop_text_index(&mut self, name: &str, if_exists: bool) -> Result<u64> {
        self.ensure_claimed().await?;
        self.settle_in_flight().await?; // 3.6 fw1: no manifest change mid-commit
        self.fence.assert_alive(self.current.manifest.epoch)?;
        if !self
            .current
            .manifest
            .text_indexes
            .iter()
            .any(|d| d.name == name)
        {
            if if_exists {
                return Ok(self.current.manifest.version);
            }
            return Err(Error::precondition(format!(
                "no text index named `{name}` exists"
            )));
        }

        let dropped_language = self
            .current
            .manifest
            .text_indexes
            .iter()
            .any(|d| d.name == name && d.effective_analyzer().is_language());
        let mut next = self.current.manifest.next_version(self.fence.writer_id);
        next.text_indexes.retain(|d| d.name != name);
        next.search_index_builds
            .retain(|state| state.kind != SstKind::TextIndex || state.name != name);
        next.search_lsm.retain(|state| {
            state.kind != crate::search_lsm::SearchLsmKind::Text || state.index_name != name
        });
        next.ssts
            .retain(|d| !(d.kind == SstKind::TextIndex && d.scope == name));
        // 3.6 rv-search: the last language-analyzer index gone, the stamp
        // returns to the 3.5.x format in this same commit.
        if dropped_language {
            crate::format::relax_after_language_index_drop(&mut next);
        }
        let committed = self
            .manifest_store
            .commit(&self.fence, &self.current, next)
            .await?;
        let version = committed.manifest.version;
        self.install_current(committed);
        // Mirrors vector DROP: purge decoded `.ft` indexes and raw bodies as
        // part of the successful metadata transition.
        self.prune_sst_cache();
        self.refresh_published();
        self.property_index_cache.reset_preserving_node_counts();
        // 3.6 fmw: logical state changed outside the staging chokepoints.
        self.concurrent_log.bump_epoch();
        Ok(version)
    }

    /// `ALTER FULLTEXT INDEX <name> SET OPTIONS {analyzer: …}` (3.8): switch a
    /// full-text index to `target` without dropping it.
    ///
    /// - `target` already serves and nothing is pending: no commit
    ///   ([`TextAnalyzerChange::Unchanged`]).
    /// - `target` already serves but the index is legacy (no analyzer was
    ///   ever chosen; it serves `exact`) or has another change pending: a
    ///   metadata-only commit records `target` as chosen and cancels the
    ///   pending change, which also stops the background migration of a
    ///   legacy index ([`TextAnalyzerChange::Recorded`]).
    /// - The index serves natively (an Active generation with segments): the
    ///   descriptor records `target` as its `pending_analyzer`, and a
    ///   background re-analysis ([`crate::PreparedTextReanalysis`]) rebuilds
    ///   it and switches it in one commit; it keeps serving with the old
    ///   analyzer until then ([`TextAnalyzerChange::Pending`]).
    /// - The index does not serve natively yet (still building, or empty):
    ///   it switches at once and its build starts over with `target`, which
    ///   is what a `DROP` + `CREATE` would do ([`TextAnalyzerChange::Switched`]).
    ///
    /// A language analyzer raises the namespace's storage format when the
    /// index starts using it (the switch or the re-analysis install), never
    /// while it is only pending. A missing name is the error `DROP INDEX`
    /// gives. Returns the manifest version and what happened.
    #[cfg(feature = "text-index")]
    pub async fn alter_text_index_analyzer(
        &mut self,
        name: &str,
        target: crate::text::TextAnalyzer,
    ) -> Result<(u64, TextAnalyzerChange)> {
        self.ensure_claimed().await?;
        self.settle_in_flight().await?; // 3.6 fw1: no manifest change mid-commit
        self.fence.assert_alive(self.current.manifest.epoch)?;
        let Some(current) = self
            .current
            .manifest
            .text_indexes
            .iter()
            .find(|d| d.name == name)
            .cloned()
        else {
            return Err(Error::precondition(format!(
                "no text index named `{name}` exists"
            )));
        };
        if target.is_language() && !crate::text::language_analyzers_enabled() {
            return Err(Error::precondition(format!(
                "the `{}` full-text analyzer is disabled on this server \
                 (NAMIDB_TEXT_LANGUAGE_ANALYZERS=0); use 'folded' or 'exact'",
                target.as_str()
            )));
        }
        let version = self.current.manifest.version;
        let serving = current.effective_analyzer();
        let serves_natively = self.current.manifest.search_lsm.iter().any(|state| {
            state.kind == crate::search_lsm::SearchLsmKind::Text
                && state.index_name == name
                && state.status == crate::search_lsm::SearchLsmStatus::Active
                && !state.segments.is_empty()
        });
        let mut altered = current.clone();
        let change = if target == serving {
            altered.analyzer = Some(target);
            altered.pending_analyzer = None;
            if altered == current {
                return Ok((version, TextAnalyzerChange::Unchanged));
            }
            TextAnalyzerChange::Recorded
        } else if current.pending_analyzer == Some(target) {
            return Ok((version, TextAnalyzerChange::Pending));
        } else if serves_natively {
            altered.pending_analyzer = Some(target);
            TextAnalyzerChange::Pending
        } else {
            altered.analyzer = Some(target);
            altered.pending_analyzer = None;
            TextAnalyzerChange::Switched
        };

        let mut next = self.current.manifest.next_version(self.fence.writer_id);
        for descriptor in &mut next.text_indexes {
            if descriptor.name == name {
                *descriptor = altered.clone();
            }
        }
        if change == TextAnalyzerChange::Switched {
            // The index never served natively: restart its build with the
            // new analyzer, exactly as DROP + CREATE would.
            next.search_index_builds
                .retain(|state| state.kind != SstKind::TextIndex || state.name != name);
            next.search_lsm.retain(|state| {
                state.kind != crate::search_lsm::SearchLsmKind::Text || state.index_name != name
            });
            next.ssts
                .retain(|d| !(d.kind == SstKind::TextIndex && d.scope == name));
            if serving.is_language() && !target.is_language() {
                crate::format::relax_after_language_index_drop(&mut next);
            }
        }
        crate::format::stamp_feature_formats(&mut next);
        let committed = self
            .manifest_store
            .commit(&self.fence, &self.current, next)
            .await?;
        let version = committed.manifest.version;
        self.install_current(committed);
        if change == TextAnalyzerChange::Switched {
            self.prune_sst_cache();
        }
        self.refresh_published();
        self.property_index_cache.reset_preserving_node_counts();
        // 3.6 fmw: logical state changed outside the staging chokepoints.
        self.concurrent_log.bump_epoch();
        Ok((version, change))
    }

    /// Run the re-analysis of text index `name` now, in the caller, holding
    /// this session: prepare, install. For an embedded session that runs no
    /// background maintenance (the server runs it beside compaction
    /// instead). `Ok(false)` when the index has no re-analysis due or cannot
    /// have one yet (no Active generation).
    #[cfg(feature = "text-index")]
    pub async fn reanalyze_text_index_now(&mut self, name: &str) -> Result<bool> {
        self.ensure_claimed().await?;
        let basis = self.compaction_basis();
        let Some(prepared) = basis.prepare_text_reanalysis(name).await? else {
            return Ok(false);
        };
        drop(basis);
        let build_job = prepared.build_job();
        // Nothing can land between the prepare and the install: this
        // session is the only writer and `&mut self` holds it.
        match self.install_text_reanalysis(prepared).await {
            Ok(_) => {
                self.refresh_published();
                Ok(true)
            }
            Err(error) => {
                if let Some(job) = build_job {
                    job.discard().await;
                }
                Err(error)
            }
        }
    }

    /// `CREATE CONSTRAINT … IS UNIQUE`: declare `(label, property)` unique so the
    /// write path rejects duplicate values (`CREATE`/`MERGE`/`SET` and the bulk
    /// API all consult `PropertyDef::unique`). Validates the existing data first
    /// — if a duplicate is already present, the constraint is rejected with
    /// [`Error::Precondition`] (mirroring Neo4j) rather than silently leaving a
    /// violated constraint. A metadata-only schema commit; the next flush emits
    /// the unique sidecar.
    pub async fn create_unique_constraint(&mut self, label: &str, property: &str) -> Result<u64> {
        self.ensure_claimed().await?;
        let props = [property.to_string()];
        self.create_unique_constraint_named(None, label, &props, false)
            .await
    }

    /// `CREATE CONSTRAINT [name] [IF NOT EXISTS] FOR (n:Label) REQUIRE (n.p, …)
    /// IS UNIQUE`. Single-property uniqueness sets [`PropertyDef::unique`] (so
    /// the planner point-lookup + equality sidecar keep working) AND records a
    /// named [`Constraint`]; composite uniqueness records only the
    /// [`Constraint`] and is enforced by a tuple scan on write. Validates the
    /// existing data first — a pre-existing duplicate is rejected with
    /// [`Error::Precondition`]. With `if_not_exists`, an already-present
    /// constraint (by name, by the same label+property-set, or a legacy
    /// single-property `unique` flag) is a no-op returning the current version;
    /// without it, that case is an error.
    pub async fn create_unique_constraint_named(
        &mut self,
        name: Option<&str>,
        label: &str,
        properties: &[String],
        if_not_exists: bool,
    ) -> Result<u64> {
        self.ensure_claimed().await?;
        self.settle_in_flight().await?; // 3.6 fw1: no manifest change mid-commit
        self.fence.assert_alive(self.current.manifest.epoch)?;

        if properties.is_empty() {
            return Err(Error::precondition(
                "a uniqueness constraint requires at least one property",
            ));
        }
        {
            let mut seen = std::collections::HashSet::new();
            for p in properties {
                if !seen.insert(p.as_str()) {
                    return Err(Error::precondition(format!(
                        "property '{p}' is listed twice in the same constraint"
                    )));
                }
            }
        }

        let kind = ConstraintKind::Unique;

        // ── Existence / name-collision checks (borrow the schema, then drop) ──
        let (exists, declared_type) = {
            let schema = &self.current.manifest.schema;
            if let Some(n) = name {
                if let Some(existing) = schema.constraint_named(n) {
                    if !existing.matches(label, properties, kind) {
                        return Err(Error::precondition(format!(
                            "a constraint named '{n}' already exists with a different definition"
                        )));
                    }
                }
            }
            let def_exists = schema
                .constraint_matching(label, properties, kind)
                .is_some();
            // Legacy single-property unique: the flag is set on a manifest that
            // predates named constraints, so there is no list entry yet.
            let legacy_single_exists = properties.len() == 1
                && !def_exists
                && schema
                    .label(label)
                    .and_then(|l| l.properties.iter().find(|p| p.name == properties[0]))
                    .is_some_and(|p| p.unique);
            let declared_type = if properties.len() == 1 {
                schema
                    .label(label)
                    .and_then(|l| l.properties.iter().find(|p| p.name == properties[0]))
                    .filter(|p| !p.type_pending)
                    .map(|p| p.data_type.clone())
            } else {
                None
            };
            (def_exists || legacy_single_exists, declared_type)
        };
        if exists {
            if if_not_exists {
                return Ok(self.current.manifest.version);
            }
            return Err(Error::precondition(format!(
                "a uniqueness constraint on {label}({}) already exists",
                properties.join(", ")
            )));
        }

        // ── Validate existing data; infer the single-property type ───────────
        let single = properties.len() == 1;
        let mut inferred: Option<DataType> = None;
        {
            let snap = self.snapshot();
            let mut seen: std::collections::HashSet<String> = std::collections::HashSet::new();
            // Only the constrained properties are decoded: a label of large
            // rows (embeddings, long text) validates at the cost of its key
            // columns.
            for node in snap
                .scan_label_with_predicates_and_projection(label, &[], Some(properties))
                .await?
            {
                // A row is exempt unless every property is present and non-null.
                let mut key_parts: Vec<String> = Vec::with_capacity(properties.len());
                let mut complete = true;
                for p in properties {
                    match node.properties.get(p) {
                        Some(v) if !matches!(v, Value::Null) => key_parts.push(format!("{v:?}")),
                        _ => {
                            complete = false;
                            break;
                        }
                    }
                }
                if !complete {
                    continue;
                }
                if single && declared_type.is_none() && inferred.is_none() {
                    inferred = value_datatype(node.properties.get(&properties[0]).unwrap());
                }
                // Separate the parts with a control byte so distinct tuples
                // cannot alias (each `{v:?}` part already quotes strings).
                let key = key_parts.join("\u{1}");
                if !seen.insert(key) {
                    let desc = properties
                        .iter()
                        .map(|p| format!("{p}={:?}", node.properties.get(p).unwrap()))
                        .collect::<Vec<_>>()
                        .join(", ");
                    return Err(Error::precondition(format!(
                        "cannot create unique constraint on {label}({}): \
                         duplicate ({desc}) already exists",
                        properties.join(", ")
                    )));
                }
            }
        }

        // ── Commit the schema change ─────────────────────────────────────────
        let mut schema = self.current.manifest.schema.clone();
        if single {
            let (dtype, type_pending) = ddl_property_type(declared_type, inferred);
            upsert_property_flags(
                &mut schema,
                label,
                &properties[0],
                dtype,
                type_pending,
                true,
                false,
            )?;
        }
        let cname = name
            .map(str::to_string)
            .unwrap_or_else(|| Constraint::default_name(label, properties, kind));
        schema.constraints.push(Constraint {
            name: cname,
            label: label.to_string(),
            properties: properties.to_vec(),
            kind,
        });

        let mut next = self.current.manifest.next_version(self.fence.writer_id);
        next.schema = schema;
        self.reconcile_search_catalog(&mut next).await?;
        let committed = self
            .manifest_store
            .commit(&self.fence, &self.current, next)
            .await?;
        let version = committed.manifest.version;
        self.install_current(committed);
        self.refresh_published();
        self.property_index_cache.reset_preserving_node_counts();
        // 3.6 fmw: logical state changed outside the staging chokepoints.
        self.concurrent_log.bump_epoch();
        self.unique_index.reset();
        Ok(version)
    }

    /// `CREATE INDEX … ON :Label(prop)`: declare `(label, property)` indexed so
    /// the flush layer emits a secondary equality-index sidecar (faster
    /// `MATCH (n:Label {prop: …})`). Non-unique; no data validation. A
    /// metadata-only schema commit.
    pub async fn create_property_index(&mut self, label: &str, property: &str) -> Result<u64> {
        self.ensure_claimed().await?;
        self.create_property_index_named(None, label, property, false)
            .await
    }

    /// `CREATE INDEX [name] [IF NOT EXISTS] FOR (n:Label) ON (n.prop)`. The
    /// `name` is accepted for Cypher parity but equality-index names are not
    /// persisted (the index is keyed by `(label, property)`); `SHOW INDEXES`
    /// synthesizes a deterministic name. With `if_not_exists`, an already-indexed
    /// property is a no-op; without it, re-declaring one is an error.
    pub async fn create_property_index_named(
        &mut self,
        _name: Option<&str>,
        label: &str,
        property: &str,
        if_not_exists: bool,
    ) -> Result<u64> {
        self.ensure_claimed().await?;
        self.settle_in_flight().await?; // 3.6 fw1: no manifest change mid-commit
        self.fence.assert_alive(self.current.manifest.epoch)?;
        let already = self
            .current
            .manifest
            .schema
            .label(label)
            .and_then(|l| l.properties.iter().find(|p| p.name == property))
            .is_some_and(|p| p.indexed);
        if already {
            // An explicit CREATE INDEX adopts an automatic index: it becomes
            // an ordinary user index (same sidecar, no rebuild).
            let mut schema = self.current.manifest.schema.clone();
            if let Some(p) = schema
                .labels
                .get_mut(label)
                .and_then(|l| l.properties.iter_mut().find(|p| p.name == property))
                .filter(|p| p.auto_indexed)
            {
                p.auto_indexed = false;
                return self.commit_schema(schema).await;
            }
            if if_not_exists {
                return Ok(self.current.manifest.version);
            }
            return Err(Error::precondition(format!(
                "an index on {label}({property}) already exists"
            )));
        }
        match self
            .alter_property_for_ddl(label, property, false, true, None)
            .await?
        {
            HintedDdlOutcome::Committed(version) => Ok(version),
            HintedDdlOutcome::BasisChanged => Err(Error::invariant(
                "an index DDL without a type hint reported a changed hint basis",
            )),
        }
    }

    /// [`Self::create_property_index_named`] with the property's type
    /// inferred beforehand, off the writer lock, on a published snapshot
    /// ([`PropertyTypeHint::infer`]). The hint is used when the property's
    /// definition is the same in the manifest this commit builds on as in
    /// the snapshot it was inferred from; otherwise nothing is committed and
    /// [`HintedDdlOutcome::BasisChanged`] asks the caller to infer again.
    /// A hint that saw no live value is ignored: the type is then looked up
    /// here, as without a hint, so writes since the snapshot are seen.
    pub async fn create_property_index_hinted(
        &mut self,
        name: Option<&str>,
        label: &str,
        property: &str,
        if_not_exists: bool,
        hint: &PropertyTypeHint,
    ) -> Result<HintedDdlOutcome> {
        self.ensure_claimed().await?;
        self.settle_in_flight().await?; // 3.6 fw1: no manifest change mid-commit
        self.fence.assert_alive(self.current.manifest.epoch)?;
        if hint.label != label || hint.property != property {
            return Err(Error::invariant(
                "a property type hint was inferred for another property",
            ));
        }
        let indexed =
            property_def(&self.current.manifest.schema, label, property).is_some_and(|p| p.indexed);
        if indexed {
            // Adoption of an automatic index, IF NOT EXISTS or the
            // duplicate error: no type to infer.
            return self
                .create_property_index_named(name, label, property, if_not_exists)
                .await
                .map(HintedDdlOutcome::Committed);
        }
        self.alter_property_for_ddl(label, property, false, true, Some(hint))
            .await
    }

    /// Mark `(label, property)` indexed on the engine's own initiative, in the
    /// ordinary equality-sidecar format, flagged
    /// [`PropertyDef::auto_indexed`]. The sidecars themselves are written by
    /// the compaction the caller requests afterwards.
    ///
    /// Declines (without committing) when the property is already indexed or
    /// unique, has no live value to type it from, has a type the equality
    /// sidecar does not cover, or when indexing it would change the catalog
    /// signature of a vector or full-text index: that retires the search
    /// generation and rebuilds it, which no query should trigger implicitly.
    pub async fn create_auto_property_index(
        &mut self,
        label: &str,
        property: &str,
    ) -> Result<AutoIndexOutcome> {
        self.ensure_claimed().await?;
        self.settle_in_flight().await?; // 3.6 fw1: no manifest change mid-commit
        self.fence.assert_alive(self.current.manifest.epoch)?;
        let existing = self
            .current
            .manifest
            .schema
            .label(label)
            .and_then(|l| l.properties.iter().find(|p| p.name == property));
        if existing.is_some_and(|p| p.indexed || p.unique) {
            return Ok(AutoIndexOutcome::AlreadyIndexed);
        }
        let declared = existing
            .filter(|p| !p.type_pending)
            .map(|p| p.data_type.clone());
        let dtype = match declared {
            Some(dtype) => dtype,
            None => match first_live_value_type(&self.snapshot(), label, property).await? {
                Some(dtype) => dtype,
                None => return Ok(AutoIndexOutcome::NoValues),
            },
        };
        if !crate::flush::equality_indexable(&dtype) {
            return Ok(AutoIndexOutcome::UnsupportedType);
        }
        let mut schema = self.current.manifest.schema.clone();
        upsert_property_flags(&mut schema, label, property, dtype, false, false, true)?;
        if let Some(p) = schema
            .labels
            .get_mut(label)
            .and_then(|l| l.properties.iter_mut().find(|p| p.name == property))
        {
            p.auto_indexed = true;
        }
        let rebuilt = search_indexes_resigned_by(&self.current.manifest, &schema);
        if !rebuilt.is_empty() {
            return Ok(AutoIndexOutcome::WouldRebuildSearch(rebuilt));
        }
        let version = self.commit_schema_ddl(schema).await?;
        Ok(AutoIndexOutcome::Created { version })
    }

    /// Shared body of the index DDL: scan the label to infer the property type
    /// when it is not already declared, then commit a schema that marks the
    /// property indexed. (Uniqueness DDL has its own path in
    /// [`create_unique_constraint_named`], which also records the named
    /// [`Constraint`].)
    async fn alter_property_for_ddl(
        &mut self,
        label: &str,
        property: &str,
        unique: bool,
        indexed: bool,
        hint: Option<&PropertyTypeHint>,
    ) -> Result<HintedDdlOutcome> {
        self.fence.assert_alive(self.current.manifest.epoch)?;

        // The declared type wins; otherwise infer it from a live value.
        let current_def = property_def(&self.current.manifest.schema, label, property);
        let declared_type = current_def
            .filter(|p| !p.type_pending)
            .map(|p| p.data_type.clone());

        let inferred = match (declared_type.is_some(), hint) {
            (true, _) => None,
            (false, Some(hint)) if hint.inferred.is_some() => {
                if hint.basis_version != self.current.manifest.version
                    && hint.basis_def.as_ref() != current_def
                {
                    return Ok(HintedDdlOutcome::BasisChanged);
                }
                hint.inferred.clone()
            }
            (false, _) => first_live_value_type(&self.snapshot(), label, property).await?,
        };

        let (dtype, type_pending) = ddl_property_type(declared_type, inferred);
        let mut schema = self.current.manifest.schema.clone();
        upsert_property_flags(
            &mut schema,
            label,
            property,
            dtype,
            type_pending,
            unique,
            indexed,
        )?;
        self.commit_schema_ddl(schema)
            .await
            .map(HintedDdlOutcome::Committed)
    }

    /// Commit an updated schema (metadata-only manifest bump), reconciling
    /// signature-stale search generations (re-signed in place when only their
    /// native-filter set changed, retired otherwise) and resetting the caches whose
    /// contents key off the schema. Shared tail of every property/index DDL.
    /// Commit the first value types durable writes recorded for DDL
    /// placeholders ([`PropertyDef::type_pending`]), so the flush that
    /// follows harvests their sidecars with the real type, and return
    /// `schema` (the caller's flush schema) with the same resolutions.
    ///
    /// Committed as a schema version of its own rather than inside the flush
    /// manifest so that Search-LSM reconciles only the generations whose own
    /// catalog signature changed (`reconcile_search_catalog`), exactly as for
    /// a user-issued DDL. The logical property caches stay
    /// warm: a resolved type changes no value, flag or constraint they
    /// describe. No-op unless a placeholder saw a value.
    async fn resolve_pending_types(&mut self, mut schema: Schema) -> Result<Schema> {
        if self.pending_types.committed.is_empty() {
            return Ok(schema);
        }
        let mut current = self.current.manifest.schema.clone();
        if self.pending_types.apply(&mut current) {
            self.commit_schema(current).await?;
        }
        self.pending_types.apply(&mut schema);
        self.pending_types.committed.clear();
        Ok(schema)
    }

    /// Seed [`Self::node_keys`] with every node property name a durable row
    /// holds: the node SSTs' catalogs, added to the names of the memtable
    /// replayed at open ([`Self::scan_replayed_rows`]). A failed read leaves
    /// the names counted so far, with a warning. A count past the catalog
    /// is noted in [`Self::stored_value_report`].
    async fn seed_node_property_keys(&mut self) {
        match self.snapshot().flushed_node_property_names().await {
            Ok(flushed) => self.node_keys.extend_known(&flushed),
            Err(error) => {
                tracing::warn!(%error, "could not read the flushed node property names at open")
            }
        }
        // With the replayed rows' walk still running, their names are not
        // counted yet: the check follows when it is merged.
        if self.replay_scan.is_none() {
            self.check_node_property_name_count();
        }
    }

    /// Note a count of node property names past the property page catalog
    /// (warning and [`Self::stored_value_report`]).
    fn check_node_property_name_count(&mut self) {
        let names = self.node_keys.len();
        if let Some(limit) = self.node_keys.max_properties() {
            if names > limit {
                tracing::warn!(
                    namespace = %self.manifest_store.paths().namespace_prefix(),
                    names,
                    limit,
                    "the nodes hold more distinct property names than the property page \
                     catalog: node SSTs are written without property pages and new names are \
                     refused until the extra properties are removed"
                );
                self.stored_value_report
                    .get_or_insert_with(StoredValueReport::default)
                    .node_property_names = Some((names, limit));
            }
        }
    }

    /// Start the walk over the rows replayed from the WAL
    /// ([`scan_replayed_rows`]) on a thread of its own, so the open does not
    /// wait for it: it reads the rows the session was assembled from (the
    /// published memtable, an O(1) clone) and changes nothing.
    /// [`Self::settle_replay_scan`] merges what it found before the first
    /// row is staged, the first flush, or when the caller asks. An empty
    /// memtable has nothing to walk. With `NAMIDB_OPEN_SCAN_INLINE=1` (or
    /// when no thread can be started) the walk runs here, as before 3.8.0.
    fn start_replay_scan(&mut self) {
        self.replay_scan = None;
        if self.published_memtable.is_empty() {
            self.apply_replay_scan(ReplayedRowsScan::default());
            return;
        }
        if !std::env::var("NAMIDB_OPEN_SCAN_INLINE").is_ok_and(|value| value == "1") {
            let rows = Arc::clone(&self.published_memtable);
            match std::thread::Builder::new()
                .name("namidb-open-scan".to_string())
                .spawn(move || scan_replayed_rows(&rows))
            {
                Ok(handle) => {
                    self.replay_scan = Some(handle);
                    return;
                }
                Err(error) => {
                    tracing::warn!(%error, "could not start the replayed-rows walk on a thread; walking now");
                }
            }
        }
        let scan = scan_replayed_rows(&self.published_memtable);
        self.apply_replay_scan(scan);
    }

    /// Whether the walk over the replayed rows started at open is still to
    /// be merged ([`Self::settle_replay_scan`]).
    pub fn replay_scan_pending(&self) -> bool {
        self.replay_scan.is_some()
    }

    /// Whether [`Self::settle_replay_scan`] would return without waiting.
    pub fn replay_scan_finished(&self) -> bool {
        self.replay_scan
            .as_ref()
            .is_none_or(std::thread::JoinHandle::is_finished)
    }

    /// Merge the walk over the replayed rows started at open: its property
    /// names join the counted ones, the rows the current write checks would
    /// refuse are reported (with a warning), and the name count is checked
    /// against the catalog. Waits for the walk if it is still running (it
    /// started when the session was assembled, so at most what is left of
    /// it). A no-op once merged. Called before anything is staged and at
    /// the start of a flush, so every write check sees every durable name.
    pub fn settle_replay_scan(&mut self) {
        let Some(handle) = self.replay_scan.take() else {
            return;
        };
        let waited = std::time::Instant::now();
        let scan = match handle.join() {
            Ok(scan) => scan,
            // The walk only reads; a panic there is a bug the inline walk
            // had too. Re-raise it here rather than check writes against
            // a partial count.
            Err(panic) => std::panic::resume_unwind(panic),
        };
        tracing::info!(
            namespace = %self.manifest_store.paths().namespace_prefix(),
            rows = scan.rows,
            names = scan.names.len(),
            walk_ms = scan.elapsed.as_millis() as u64,
            waited_ms = waited.elapsed().as_millis() as u64,
            "counted the property names of the rows replayed at open"
        );
        self.apply_replay_scan(scan);
        self.check_node_property_name_count();
    }

    /// Record what a walk over the replayed rows found (see
    /// [`Self::settle_replay_scan`]); the name count check follows.
    fn apply_replay_scan(&mut self, scan: ReplayedRowsScan) {
        let ReplayedRowsScan { names, report, .. } = scan;
        self.node_keys.extend_known(&names);
        if report.is_empty() {
            self.stored_value_report = None;
        } else {
            tracing::warn!(
                namespace = %self.manifest_store.paths().namespace_prefix(),
                report = %report,
                "rows written before this release hold values the current write checks refuse; \
                 they are kept and read back as stored: the flush writes the node SST holding \
                 them without property pages, and a relationship row nested that deep cannot be \
                 read by 3.7.0 (rewrite or delete these rows to get the pages back)"
            );
            self.stored_value_report = Some(report);
        }
    }

    /// What the open found among the rows replayed from the WAL that the
    /// current write checks would refuse (see [`StoredValueReport`]). Not
    /// known until the open's walk over those rows is merged
    /// ([`Self::settle_replay_scan`]; [`Self::replay_scan_pending`]).
    pub fn stored_value_report(&self) -> Option<&StoredValueReport> {
        self.stored_value_report.as_ref()
    }

    /// Count the node property names again from what the stored rows hold
    /// now (the node SSTs of the current manifest and the memtable), after a
    /// flush or a compaction, so a name whose values were all removed stops
    /// counting against the property page catalog without a reopen. Only
    /// when the count is at least half a ceiling
    /// ([`crate::node_key_budget::NodeKeyBudget::near_limit`]); a failed read
    /// keeps the count as it was.
    async fn recount_node_property_keys(&mut self) {
        self.settle_replay_scan();
        if !self.node_keys.near_limit() {
            return;
        }
        let flushed = match self.snapshot().flushed_node_property_names().await {
            Ok(flushed) => flushed,
            Err(error) => {
                tracing::warn!(%error, "could not recount the flushed node property names");
                return;
            }
        };
        let mut names: std::collections::HashSet<String> = flushed.into_iter().collect();
        for (key, entry) in self.memtable.iter() {
            let (MemKey::Node { .. }, MemOp::Upsert(payload)) = (key, &entry.op) else {
                continue;
            };
            match NodeWriteRecord::decode(payload) {
                Ok(record) => names.extend(record.properties.into_keys()),
                Err(error) => {
                    tracing::warn!(%error, "could not recount a node's property names");
                    return;
                }
            }
        }
        let before = self.node_keys.len();
        self.node_keys.replace_known(names);
        let after = self.node_keys.len();
        if after < before {
            tracing::info!(
                before,
                after,
                "node property names no stored row holds any more were freed"
            );
        }
    }

    /// Seed [`Self::pending_types`] from the memtable replayed at open: rows
    /// written before a restart never passed the staging chokepoint in this
    /// session. Decodes nothing unless some declaration is pending.
    fn observe_recovered_pending_types(&mut self) -> Result<()> {
        if self.memtable.is_empty() || !self.pending_types.refresh(&self.current) {
            return Ok(());
        }
        let mut observed = 0usize;
        for (key, entry) in self.memtable.iter() {
            let (MemKey::Node { .. }, MemOp::Upsert(payload)) = (key, &entry.op) else {
                continue;
            };
            let record = NodeWriteRecord::decode(payload)?;
            let names: Vec<&str> = record
                .labels
                .iter()
                .filter_map(|&lid| self.label_dict.name(namidb_core::LabelId::new(lid)))
                .collect();
            self.pending_types
                .observe(&self.current, observed, &names, &record.properties);
            observed += 1;
            if !self.pending_types.watching() {
                break;
            }
        }
        // Replayed rows are already durable.
        self.pending_types.commit();
        Ok(())
    }

    /// Bring the Search-LSM generations of `next` (a schema change of the
    /// current manifest) in line with its catalog. A change of a label's
    /// native-filter set re-signs the generations on it in place, so they
    /// keep serving and receiving writes while a background base rebuild
    /// adds the new filters (see
    /// [`crate::search_lsm::resign_filter_catalog_generations`]); a
    /// generation stale for any other reason is retired.
    async fn reconcile_search_catalog(&self, next: &mut crate::manifest::Manifest) -> Result<()> {
        #[cfg(any(feature = "vector-index", feature = "text-index"))]
        {
            let resigned =
                crate::search_lsm::resign_filter_catalog_generations(&self.current.manifest, next);
            if !resigned.is_empty() {
                let names = resigned
                    .iter()
                    .map(|&position| next.search_lsm[position].index_name.clone())
                    .collect::<Vec<_>>();
                crate::search_lsm_flush::rewrite_search_barriers(
                    self.manifest_store.store(),
                    self.manifest_store.paths(),
                    next,
                    &resigned,
                )
                .await?;
                tracing::info!(
                    indexes = ?names,
                    "property DDL changed the native-filter catalog; the affected search \
                     indexes keep serving and rebuild their bases in the background"
                );
            }
            let stale = crate::search_lsm::retire_signature_stale_generations(next);
            if !stale.is_empty() {
                tracing::warn!(
                    indexes = ?stale,
                    "property DDL changed the search catalog; retiring the affected search \
                     generations for rebuild"
                );
            }
        }
        #[cfg(not(any(feature = "vector-index", feature = "text-index")))]
        let _ = next;
        Ok(())
    }

    async fn commit_schema_ddl(&mut self, schema: Schema) -> Result<u64> {
        let version = self.commit_schema(schema).await?;
        self.property_index_cache.reset_preserving_node_counts();
        // 3.6 fmw: logical state changed outside the staging chokepoints.
        self.concurrent_log.bump_epoch();
        self.unique_index.reset();
        self.observe_staged_pending_types()?;
        Ok(version)
    }

    /// The manifest half of [`Self::commit_schema_ddl`]: commit `schema` as a
    /// metadata-only version, retiring signature-stale search generations.
    /// Leaves the logical property caches alone, which is only right for a
    /// change that adds or drops no index or constraint.
    async fn commit_schema(&mut self, schema: Schema) -> Result<u64> {
        let mut next = self.current.manifest.next_version(self.fence.writer_id);
        next.schema = schema;
        self.reconcile_search_catalog(&mut next).await?;
        let committed = self
            .manifest_store
            .commit(&self.fence, &self.current, next)
            .await?;
        let version = committed.manifest.version;
        self.install_current(committed);
        self.refresh_published();
        Ok(version)
    }

    /// A DDL can declare a pending placeholder while rows are already staged
    /// (an embedded client's open batch, or another request inside a group
    /// commit window): its inference scan reads committed state only, and
    /// those rows passed the staging chokepoint before the property was
    /// pending. Observe them now, at their own record index, so commit and
    /// rollback treat them like any other staged observation. Decodes nothing
    /// unless a declaration is pending and rows are staged.
    fn observe_staged_pending_types(&mut self) -> Result<()> {
        if self.pending_payloads.is_empty() || !self.pending_types.refresh(&self.current) {
            return Ok(());
        }
        for (index, (key, _, op)) in self.pending_payloads.iter().enumerate() {
            let (MemKey::Node { .. }, MemOp::Upsert(payload)) = (key, op) else {
                continue;
            };
            let record = NodeWriteRecord::decode(payload)?;
            let names: Vec<&str> = record
                .labels
                .iter()
                .filter_map(|&lid| self.label_dict.name(namidb_core::LabelId::new(lid)))
                .collect();
            self.pending_types
                .observe(&self.current, index, &names, &record.properties);
            if !self.pending_types.watching() {
                break;
            }
        }
        Ok(())
    }

    /// `CREATE INDEX [name] [IF NOT EXISTS] FOR (n:Label) ON (n.a, n.b, …)`
    /// — the composite (length >= 2) form. Unlike the single-property flag
    /// on [`namidb_core::schema::PropertyDef`], composite indexes are
    /// recorded as named [`namidb_core::schema::IndexDef`]s in
    /// `Schema.indexes`, DECLARATION order preserved — it defines the tuple
    /// key layout of the posting sidecar. Member properties get their type
    /// declared (inferred from the first live value when absent) WITHOUT
    /// setting the single-property `indexed` flag.
    pub async fn create_composite_index_named(
        &mut self,
        name: Option<&str>,
        label: &str,
        properties: &[String],
        if_not_exists: bool,
    ) -> Result<u64> {
        self.ensure_claimed().await?;
        self.settle_in_flight().await?; // 3.6 fw1: no manifest change mid-commit
        use namidb_core::schema::IndexDef;
        self.fence.assert_alive(self.current.manifest.epoch)?;
        if properties.len() < 2 {
            return Err(Error::precondition(
                "a composite index needs at least two properties; use the \
                 single-property CREATE INDEX form",
            ));
        }
        let mut deduped: Vec<&String> = properties.iter().collect();
        deduped.sort();
        deduped.dedup();
        if deduped.len() != properties.len() {
            return Err(Error::precondition(format!(
                "duplicate property in composite index over {label}: {properties:?}"
            )));
        }
        let name = match name {
            Some(explicit) => explicit.to_string(),
            None => IndexDef::default_name(label, properties),
        };
        if let Some(existing) = self
            .current
            .manifest
            .schema
            .indexes
            .iter()
            .find(|index| index.matches(label, properties))
        {
            if if_not_exists {
                return Ok(self.current.manifest.version);
            }
            return Err(Error::precondition(format!(
                "index `{}` on {label}({}) already exists",
                existing.name,
                existing.properties.join(", ")
            )));
        }
        if self
            .current
            .manifest
            .schema
            .indexes
            .iter()
            .any(|index| index.name == name)
        {
            return Err(Error::precondition(format!(
                "an index named `{name}` already exists"
            )));
        }

        // Resolve each member's type first (immutable phase: the inference
        // scan borrows a snapshot), then mutate and commit.
        let mut member_types: Vec<(String, DataType, bool)> = Vec::with_capacity(properties.len());
        {
            let snap = self.snapshot();
            for property in properties {
                let declared = self
                    .current
                    .manifest
                    .schema
                    .label(label)
                    .and_then(|l| l.properties.iter().find(|p| p.name == *property))
                    .filter(|p| !p.type_pending)
                    .map(|p| p.data_type.clone());
                let inferred = match declared {
                    Some(_) => None,
                    None => first_live_value_type(&snap, label, property).await?,
                };
                let (dtype, type_pending) = ddl_property_type(declared, inferred);
                member_types.push((property.clone(), dtype, type_pending));
            }
        }
        let mut schema = self.current.manifest.schema.clone();
        for (property, dtype, type_pending) in member_types {
            // `false, false`: declare the type only; per-property flags are
            // OR-preserved by `upsert_property_flags`, so an existing
            // single-property index/constraint on a member is untouched.
            upsert_property_flags(
                &mut schema,
                label,
                &property,
                dtype,
                type_pending,
                false,
                false,
            )?;
        }
        schema.indexes.push(IndexDef {
            name,
            label: label.to_string(),
            properties: properties.to_vec(),
        });
        self.commit_schema_ddl(schema).await
    }

    /// `CREATE INDEX [name] [IF NOT EXISTS] FOR ()-[r:T]-() ON (r.p)`.
    ///
    /// Records the index in the manifest (raising its format stamp to
    /// [`crate::rel_index::REL_INDEX_MIN_FORMAT`], so a 3.5.x binary refuses
    /// the namespace) and returns the committed version. Flushes and
    /// compactions build the posting sidecars from then on; forward edge SSTs
    /// that predate the index are rewritten by the next compaction, and until
    /// then lookups on the type decline to the scan.
    pub async fn create_relationship_index_named(
        &mut self,
        name: Option<&str>,
        edge_type: &str,
        property: &str,
        if_not_exists: bool,
    ) -> Result<u64> {
        self.ensure_claimed().await?;
        self.settle_in_flight().await?; // 3.6 fw1: no manifest change mid-commit
        self.fence.assert_alive(self.current.manifest.epoch)?;
        if crate::parallel_edges::is_reserved_property(property) {
            return Err(Error::precondition(format!(
                "relationship property `{property}` is reserved"
            )));
        }
        if let Some(existing) = self
            .current
            .manifest
            .relationship_index(edge_type, property)
        {
            if if_not_exists {
                return Ok(self.current.manifest.version);
            }
            return Err(Error::precondition(format!(
                "index `{}` on ()-[:{edge_type}]-() ({property}) already exists",
                existing.name
            )));
        }
        // 3.6 gate (FMT-3): an operator who must keep namespaces readable by
        // 3.5.x refuses the DDL instead of letting it raise the stamp.
        if !crate::rel_index::ddl_enabled() {
            return Err(Error::precondition(format!(
                "relationship property indexes are disabled on this server \
                 ({}=0): they raise the namespace to storage format {}",
                crate::rel_index::REL_INDEX_DDL_ENV,
                crate::rel_index::REL_INDEX_MIN_FORMAT
            )));
        }
        let name = name
            .map(str::to_string)
            .unwrap_or_else(|| crate::rel_index::default_name(edge_type, property));
        let manifest = &self.current.manifest;
        if manifest
            .relationship_indexes
            .iter()
            .any(|index| index.name == name)
            || manifest
                .schema
                .indexes
                .iter()
                .any(|index| index.name == name)
        {
            return Err(Error::precondition(format!(
                "an index named `{name}` already exists"
            )));
        }
        let mut next = self.current.manifest.next_version(self.fence.writer_id);
        next.relationship_indexes
            .push(crate::manifest::RelationshipIndexDescriptor {
                name,
                edge_type: edge_type.to_string(),
                property: property.to_string(),
            });
        next.require_format(crate::rel_index::REL_INDEX_MIN_FORMAT);
        self.commit_manifest_metadata(next).await
    }

    /// `DROP INDEX name` for a relationship index: `Ok(None)` when no
    /// relationship index has that name (the caller tries the other kinds).
    /// The sidecars already written stay until their SSTs are compacted.
    pub async fn drop_relationship_index(&mut self, name: &str) -> Result<Option<u64>> {
        self.ensure_claimed().await?;
        self.settle_in_flight().await?; // 3.6 fw1: no manifest change mid-commit
        self.fence.assert_alive(self.current.manifest.epoch)?;
        if !self
            .current
            .manifest
            .relationship_indexes
            .iter()
            .any(|index| index.name == name)
        {
            return Ok(None);
        }
        let mut next = self.current.manifest.next_version(self.fence.writer_id);
        next.relationship_indexes.retain(|index| index.name != name);
        self.commit_manifest_metadata(next).await.map(Some)
    }

    async fn commit_manifest_metadata(&mut self, next: crate::manifest::Manifest) -> Result<u64> {
        let committed = self
            .manifest_store
            .commit(&self.fence, &self.current, next)
            .await?;
        let version = committed.manifest.version;
        self.install_current(committed);
        self.refresh_published();
        Ok(version)
    }

    /// Test-only: commit `schema` directly WITHOUT retiring signature-stale
    /// search generations — models the pre-2.1.1 property-DDL bug so the
    /// flush self-heal path can be pinned from integration tests.
    #[doc(hidden)]
    pub async fn commit_schema_without_search_retirement_for_test(
        &mut self,
        schema: namidb_core::Schema,
    ) -> Result<u64> {
        self.ensure_claimed().await?;
        self.settle_in_flight().await?; // 3.6 fw1: no manifest change mid-commit
        self.fence.assert_alive(self.current.manifest.epoch)?;
        let mut next = self.current.manifest.next_version(self.fence.writer_id);
        next.schema = schema;
        let committed = self
            .manifest_store
            .commit(&self.fence, &self.current, next)
            .await?;
        let version = committed.manifest.version;
        self.install_current(committed);
        self.refresh_published();
        self.property_index_cache.reset_preserving_node_counts();
        // 3.6 fmw: logical state changed outside the staging chokepoints.
        self.concurrent_log.bump_epoch();
        self.unique_index.reset();
        Ok(version)
    }

    fn alloc_lsn(&mut self) -> u64 {
        let lsn = self.next_lsn;
        self.next_lsn = self.next_lsn.saturating_add(1);
        lsn
    }

    fn append_pending(&mut self, entry: WalEntry, op: MemOp, lsn: u64, key: MemKey) -> Result<()> {
        let payload = entry.encode()?;
        // 3.6: a fork charges its staged rows to the statement's
        // budget as they grow; the writer bounds what it stages
        // while a sealed commit is in flight.
        let op_bytes = match &op {
            MemOp::Upsert(bytes) => bytes.len(),
            MemOp::Tombstone => 0,
        };
        if let Some(fork) = &self.concurrent_fork {
            // The row bytes, the measure of `ConcurrentWriteSet::bytes` the
            // caller charged after the fork before: the total charged for a
            // fork's write set is unchanged, only charged as it grows.
            fork.hold_staged(op_bytes)?;
        } else {
            self.admit_staging_during_commit(payload.len().saturating_add(op_bytes))?;
        }
        self.pending.push(WalRecord { lsn, payload });
        self.pending_payloads.push((key.clone(), lsn, op.clone()));
        if matches!(key, MemKey::Node { .. }) {
            self.pending_node_mutations = true;
        }
        // `Memtable::apply` replaces the previous entry for the same key, so
        // multiple writes in one transaction retain exactly the highest-LSN
        // operation while the WAL/pending_payloads keep the full history.
        self.staged_memtable.apply(key, lsn, op);
        Ok(())
    }
}

/// What [`WriterSession::resolve_failed_pointer_cas`] needs to prove a
/// durable manifest is THIS commit's: the target version plus the pending
/// WAL segment's content hash (stamped by `build_next`).
struct PointerCasProbe {
    version: u64,
    wal_xxh3: Option<u64>,
}

impl PointerCasProbe {
    fn for_manifest(next: &Manifest) -> Self {
        Self {
            version: next.version,
            wal_xxh3: next.wal_segments.last().and_then(|segment| segment.xxh3),
        }
    }
}

/// Staged-batch position at a request boundary (group commit, RFC-034).
/// Returned by [`WriterSession::begin_staged_request`] and consumed by
/// [`WriterSession::rollback_staged_request`].
#[derive(Debug, Clone, Copy)]
pub struct StageMark {
    records: usize,
    payloads: usize,
    node_mutations: bool,
}

fn next_flush_lineage() -> u64 {
    static NEXT: AtomicU64 = AtomicU64::new(1);
    NEXT.fetch_add(1, Ordering::Relaxed)
}

/// Whether `current` differs from `base` only in what a WAL commit changes
/// (version, writer, timestamp, WAL segment list, label dictionary). Any
/// other difference (SSTs, schema, search state, index catalogs, epoch, and
/// fields added in the future) means an off-lock flush built against `base`
/// may no longer apply to `current`.
fn flush_basis_unchanged(base: &Manifest, current: &Manifest) -> Result<bool> {
    fn stable(manifest: &Manifest) -> Result<serde_json::Value> {
        let mut value = serde_json::to_value(manifest)?;
        if let Some(object) = value.as_object_mut() {
            for volatile in [
                "version",
                "writer_id",
                "created_at",
                "wal_segments",
                "label_dict",
            ] {
                object.remove(volatile);
            }
            strip_parallel_seq(object);
        }
        Ok(value)
    }
    let unchanged = stable(base)? == stable(current)?;
    note_parallel_seq_tolerated(unchanged, base, current);
    Ok(unchanged)
}

/// 3.6: `NAMIDB_FLUSH_TOLERATES_PARALLEL_SEQ` (default
/// on): an off-lock flush (and its rebase onto a compaction) ignores a
/// change of `parallel_edge_meta` that only moved a type's `last_seq`, which
/// every commit writing a parallel relationship of a maintained type does.
/// The flush took nothing from `last_seq` (only which types are maintained,
/// still compared), and its install builds on the current manifest, which
/// keeps the newer value. `0` supersedes the flush on any change (3.6
/// pre-fix: under steady parallel writes every off-lock flush was thrown
/// away and redone under the writer lock).
fn flush_tolerates_parallel_seq() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| !crate::background::env_flag_off("NAMIDB_FLUSH_TOLERATES_PARALLEL_SEQ"))
}

/// Off-lock flush installs whose basis differed only in `last_seq`.
static FLUSH_PARALLEL_SEQ_TOLERATED: AtomicU64 = AtomicU64::new(0);

/// 3.6: background-flush basis checks that passed although a
/// commit moved a parallel relationship type's `last_seq` meanwhile.
pub fn flush_parallel_seq_tolerated() -> u64 {
    FLUSH_PARALLEL_SEQ_TOLERATED.load(Ordering::Relaxed)
}

/// Keep only the key set of `parallel_edge_meta` (see
/// [`flush_tolerates_parallel_seq`]).
fn strip_parallel_seq(object: &mut serde_json::Map<String, serde_json::Value>) {
    if !flush_tolerates_parallel_seq() {
        return;
    }
    if let Some(serde_json::Value::Object(meta)) = object.get_mut("parallel_edge_meta") {
        for entry in meta.values_mut() {
            *entry = serde_json::Value::Null;
        }
    }
}

fn note_parallel_seq_tolerated(passed: bool, base: &Manifest, current: &Manifest) {
    if passed && base.parallel_edge_meta != current.parallel_edge_meta {
        FLUSH_PARALLEL_SEQ_TOLERATED.fetch_add(1, Ordering::Relaxed);
    }
}

/// `true` when `current` differs from `base` only in what a compaction
/// rewrites: the SST set, Search-LSM segment states and search build markers
/// (plus the volatile fields [`flush_basis_unchanged`] ignores). Schema,
/// catalogs, epoch and format must be identical.
fn only_compaction_changed(base: &Manifest, current: &Manifest) -> Result<bool> {
    fn stable(manifest: &Manifest) -> Result<serde_json::Value> {
        let mut value = serde_json::to_value(manifest)?;
        if let Some(object) = value.as_object_mut() {
            for volatile in [
                "version",
                "writer_id",
                "created_at",
                "wal_segments",
                "label_dict",
                "ssts",
                "search_lsm",
                "search_index_builds",
            ] {
                object.remove(volatile);
            }
            strip_parallel_seq(object); // 3.6
        }
        Ok(value)
    }
    // A compaction only rewrites rows that were already durable: it never
    // introduces a newer LSN than the base already held.
    let max_lsn = |manifest: &Manifest| manifest.ssts.iter().map(|sst| sst.max_lsn).max();
    if max_lsn(current) > max_lsn(base) {
        return Ok(false);
    }
    let unchanged = stable(base)? == stable(current)?;
    note_parallel_seq_tolerated(unchanged, base, current);
    Ok(unchanged)
}

/// An off-lock flush cut by [`WriterSession::begin_background_flush`].
#[derive(Debug)]
pub struct BackgroundFlush {
    manifest_store: ManifestStore,
    base: LoadedManifest,
    frozen: crate::memtable::FrozenMemtable,
    schema: Schema,
    lineage: u64,
    retired_wal_seq: Option<u64>,
}

impl BackgroundFlush {
    /// Rows the flush covers.
    pub fn rows(&self) -> usize {
        self.frozen.len()
    }

    /// Build and upload the flush's objects. Needs no writer: run it with
    /// the writer lock released.
    pub async fn build(self) -> Result<BuiltBackgroundFlush> {
        // Off the writer lock nothing can compact first: a generation at its
        // configured ceiling takes the delta anyway (up to the protocol
        // ceiling) while the server prioritises its compaction.
        let uploaded = crate::flush::build_and_upload(
            &self.manifest_store,
            &self.base,
            &self.frozen,
            self.schema,
            crate::search_lsm_flush::SearchSegmentLimit::ProtocolCeiling,
        )
        .await?;
        Ok(BuiltBackgroundFlush {
            base: self.base,
            frozen: self.frozen,
            lineage: self.lineage,
            retired_wal_seq: self.retired_wal_seq,
            uploaded,
        })
    }
}

/// A built and uploaded off-lock flush, ready for
/// [`WriterSession::install_background_flush`].
#[derive(Debug)]
pub struct BuiltBackgroundFlush {
    base: LoadedManifest,
    frozen: crate::memtable::FrozenMemtable,
    lineage: u64,
    retired_wal_seq: Option<u64>,
    uploaded: crate::flush::UploadedFlush,
}

/// Bytes of memtable rows outside the live memtable that are still held, in
/// every namespace of the process (see [`flush_rows_in_flight_bytes`]).
static FLUSH_ROWS_IN_FLIGHT: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

/// 3.7: memtable rows that a flush took out of the live memtable and that
/// are still held, process-wide, in bytes. [`WriterSession::memtable_bytes`]
/// counts the live memtable only, while:
/// - a flush under the writer lock holds the rows it froze until it ends
///   (`freeze` empties the live memtable at once);
/// - a concurrent-write fork reads the memtable version of the moment it
///   started, so the rows a flush releases (when it installs, or when a
///   flush under the lock ends) stay resident until every fork that started
///   before has finished.
///
/// An off-lock flush is not counted between its cut and its install: its
/// rows are still in the live memtable then, and the frozen copy shares
/// them.
pub fn flush_rows_in_flight_bytes() -> usize {
    FLUSH_ROWS_IN_FLIGHT.load(std::sync::atomic::Ordering::Relaxed)
}

/// The live memtable's version as forks hold it (see
/// `WriterSession::memtable_pin`). Rows retired while forks held this
/// version count in [`flush_rows_in_flight_bytes`] until the last holder
/// drops it.
#[derive(Debug, Default)]
pub(crate) struct MemtablePin {
    retired: std::sync::atomic::AtomicUsize,
}

impl MemtablePin {
    fn retire(&self, bytes: usize) {
        self.retired
            .fetch_add(bytes, std::sync::atomic::Ordering::Relaxed);
        FLUSH_ROWS_IN_FLIGHT.fetch_add(bytes, std::sync::atomic::Ordering::Relaxed);
    }
}

impl Drop for MemtablePin {
    fn drop(&mut self) {
        FLUSH_ROWS_IN_FLIGHT.fetch_sub(
            *self.retired.get_mut(),
            std::sync::atomic::Ordering::Relaxed,
        );
    }
}

/// One flush's share of [`flush_rows_in_flight_bytes`], released on drop.
#[derive(Debug)]
struct FlushRowsInFlight(usize);

impl FlushRowsInFlight {
    fn hold(bytes: usize) -> Self {
        FLUSH_ROWS_IN_FLIGHT.fetch_add(bytes, std::sync::atomic::Ordering::Relaxed);
        Self(bytes)
    }
}

impl Drop for FlushRowsInFlight {
    fn drop(&mut self) {
        FLUSH_ROWS_IN_FLIGHT.fetch_sub(self.0, std::sync::atomic::Ordering::Relaxed);
    }
}

/// Outcome of [`WriterSession::install_background_flush`].
#[derive(Debug)]
pub enum BackgroundFlushInstall {
    /// The flush is committed and its rows released from the memtable.
    Installed(Box<FlushOutcome>),
    /// The manifest changed beyond WAL commits since the flush was cut; it
    /// was not installed and its rows stay in the memtable.
    Superseded,
}

/// Convenience: the WAL payload bytes a `WalEntry` produces. Useful
/// for diagnostics or external WAL consumers; the writer itself
/// emits these inside `commit_batch`.
pub fn encode_wal_entry(entry: &WalEntry) -> Result<Bytes> {
    entry.encode()
}

/// Best-effort [`DataType`] for a runtime [`Value`], used to type a property
/// that a constraint/index DDL declares but the schema did not. `None` for
/// values that cannot back a typed column (vectors, lists, maps), where the
/// caller falls back to `Utf8` — write-time uniqueness enforcement is
/// type-agnostic regardless.
fn value_datatype(v: &Value) -> Option<DataType> {
    match v {
        Value::Bool(_) => Some(DataType::Bool),
        Value::I64(_) => Some(DataType::Int64),
        Value::F64(_) => Some(DataType::Float64),
        Value::Str(_) => Some(DataType::Utf8),
        Value::Bytes(_) => Some(DataType::Binary),
        Value::Date(_) => Some(DataType::Date32),
        Value::DateTime(_) => Some(DataType::TimestampMicrosUtc),
        Value::Null
        | Value::Vec(_)
        | Value::VecI8 { .. }
        | Value::List(_)
        | Value::Map(_)
        | Value::Stored(_) => None,
    }
}

/// Eagerly reclaim every entry the process-wide shared caches hold for
/// `paths`' namespace. For a multi-tenant host, call this when evicting a
/// namespace: its `WriterSession` is being dropped anyway, so its CSRs,
/// NodeViews, and decoded SST side-state are dead weight inside the shared
/// budgets. Purely a memory-reclaim operation — leftover entries would
/// still be served correctly (keys embed the namespace and the manifest
/// version), just uselessly.
///
/// `SstCache` tracks every path-bearing foyer tier, including raw bodies and
/// decoded row groups, so all namespace-local entries are dropped eagerly.
pub fn prune_shared_caches(paths: &NamespacePaths) {
    let prefix = paths.namespace_prefix();
    let prefix = prefix.as_ref();
    crate::range_cache::forget_create_only_heads_with_prefix(prefix);
    if let Some(cache) = shared_sst_cache() {
        cache.prune_namespace(prefix);
    }
    if let Some(cache) = shared_node_cache() {
        cache.prune_namespace(prefix);
    }
    if let Some(cache) = shared_adjacency_cache() {
        cache.prune_namespace(prefix);
    }
}

/// Eagerly clear every retained process-wide cache tier.
///
/// Used by the server's total-memory governor when RSS approaches its
/// configured ceiling. This never drops memtables, writer state, or durable
/// data; it only trades subsequent cache/index misses for immediate
/// reclaimability. Writer-local property/constraint maps are included through
/// weak registrations: they are reconstructible from the exact committed or
/// staged snapshot and clearing them never retains a dead writer session.
pub fn clear_shared_caches() {
    if let Some(cache) = shared_sst_cache() {
        cache.clear();
    }
    if let Some(cache) = shared_node_cache() {
        cache.clear();
    }
    if let Some(cache) = shared_adjacency_cache() {
        cache.clear();
    }
    crate::range_cache::clear_shared_range_cache_memory();
    crate::fresh_objects::clear(); // 3.6 r4-uniq
    #[cfg(feature = "vector-index")]
    crate::sst::vector::v6::clear_resident_codes();
    // 3.8: decoded RaBitQ scan pages.
    #[cfg(feature = "vector-index")]
    crate::sst::vector::v5::clear_scan_page_cache();
    writer_local_cache_registry().clear();
    // 3.6 cf-replica (REP-7): followers drop theirs at their next refresh.
    crate::follower::request_cache_shed();
    // 3.6 gate r4 (v4-guard-mem): parsed parallel-relationship sidecars.
    crate::parallel_meta::clear_cache_for_reclaim();
    // 3.7: projected node reads' structural indexes and decoded pages.
    crate::read::clear_projected_read_cache();
    // 3.7: in-memory label membership (inside the adjacency tier's share).
    crate::label_members::clear_label_members();
    // 3.7: decoded relationship property pages.
    crate::edge_property_pages::clear_edge_property_page_cache();
    // 3.7: decoded paged-index pages (inside the range-page tier's share).
    crate::sst::paged_index::clear_index_page_cache();
    // 3.7: decoded full-text posting and dictionary blocks (likewise).
    #[cfg(feature = "text-index")]
    crate::sst::text::v4::clear_text_block_cache();
}

/// DDL placeholder types ([`PropertyDef::type_pending`]) and the first value
/// type written for each. Observations happen at the node staging
/// chokepoint, where the record is already decoded, so resolving a type never
/// re-reads a row; an observation becomes final only when its write is
/// durable, and the next flush commits it.
#[derive(Debug, Default)]
struct PendingTypes {
    /// Manifest version [`Self::watch`] was derived from.
    version: Option<u64>,
    /// label -> its pending properties with no observation yet. Empty in the
    /// common case, which keeps [`Self::observe`] a single branch.
    watch: BTreeMap<String, Vec<String>>,
    /// Observed by staged writes: (staged record index, label, property, type).
    staged: Vec<(usize, String, String, DataType)>,
    /// Observed by durable writes; the first observation wins.
    committed: BTreeMap<(String, String), DataType>,
}

impl PendingTypes {
    /// Re-derive the watch list when the manifest moved. Returns whether any
    /// declaration is still waiting for a value.
    fn refresh(&mut self, current: &LoadedManifest) -> bool {
        let version = current.manifest.version;
        if self.version != Some(version) {
            self.version = Some(version);
            self.watch.clear();
            for (label, def) in &current.manifest.schema.labels {
                let waiting: Vec<String> = def
                    .properties
                    .iter()
                    .filter(|p| p.type_pending && !self.seen(label, &p.name))
                    .map(|p| p.name.clone())
                    .collect();
                if !waiting.is_empty() {
                    self.watch.insert(label.clone(), waiting);
                }
            }
        }
        self.watching()
    }

    fn watching(&self) -> bool {
        !self.watch.is_empty()
    }

    fn seen(&self, label: &str, property: &str) -> bool {
        self.committed
            .contains_key(&(label.to_string(), property.to_string()))
            || self
                .staged
                .iter()
                .any(|(_, l, p, _)| l == label && p == property)
    }

    /// Record the first non-null value a write gives a pending property. Like
    /// the DDL's own inference, the first value decides even when it has no
    /// scalar type (a list, map or vector): that keeps the old `Utf8`.
    fn observe(
        &mut self,
        current: &LoadedManifest,
        record_index: usize,
        labels: &[&str],
        properties: &BTreeMap<String, Value>,
    ) {
        if !self.refresh(current) {
            return;
        }
        for label in labels {
            let Some(waiting) = self.watch.get_mut(*label) else {
                continue;
            };
            waiting.retain(|property| {
                let Some(value) = properties.get(property) else {
                    return true;
                };
                if matches!(value, Value::Null) {
                    return true;
                }
                let dtype = value_datatype(value).unwrap_or(DataType::Utf8);
                self.staged
                    .push((record_index, label.to_string(), property.clone(), dtype));
                false
            });
            if waiting.is_empty() {
                self.watch.remove(*label);
            }
        }
    }

    /// Forget observations made by staged records at or after `records`.
    fn rollback_to(&mut self, records: usize) {
        let before = self.staged.len();
        self.staged.retain(|(index, ..)| *index < records);
        if self.staged.len() != before {
            // The dropped properties are waiting again.
            self.version = None;
        }
    }

    /// The first `records` staged records are durable (3.6 fw1: rows staged
    /// after a sealed batch keep their observations, re-indexed).
    fn commit_prefix(&mut self, records: usize) {
        let mut keep = Vec::new();
        for (index, label, property, dtype) in self.staged.drain(..) {
            if index < records {
                self.committed.entry((label, property)).or_insert(dtype);
            } else {
                keep.push((index - records, label, property, dtype));
            }
        }
        self.staged = keep;
    }

    /// The staged writes are durable: their observations become final.
    fn commit(&mut self) {
        for (_, label, property, dtype) in self.staged.drain(..) {
            self.committed.entry((label, property)).or_insert(dtype);
        }
    }

    /// Resolve every committed observation whose property is still pending in
    /// `schema`. Returns whether `schema` changed.
    fn apply(&self, schema: &mut Schema) -> bool {
        let mut changed = false;
        for ((label, property), dtype) in &self.committed {
            if let Some(p) = schema
                .labels
                .get_mut(label)
                .and_then(|def| def.properties.iter_mut().find(|p| p.name == *property))
                .filter(|p| p.type_pending)
            {
                p.data_type = dtype.clone();
                p.type_pending = false;
                changed = true;
            }
        }
        changed
    }
}

/// The type a DDL statement declares for a property: an existing concrete
/// declaration wins, then the first live value. With neither — the usual
/// "schema first, then load" order — there is nothing to infer from, so the
/// property gets a `Utf8` placeholder marked `type_pending`, which the next
/// flush resolves from the first value written to it (see [`PendingTypes`]).
/// Committing the placeholder as a
/// real `Utf8` would read as a String declaration forever and keep every
/// numeric equality lookup on the scan route.
/// Result of [`WriterSession::create_auto_property_index`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AutoIndexOutcome {
    /// Committed as manifest `version`; the sidecars come with the next
    /// compaction.
    Created { version: u64 },
    /// An index or unique constraint already covers the property.
    AlreadyIndexed,
    /// No live value to infer the property's type from.
    NoValues,
    /// The property's type has no equality sidecar (lists, vectors, dates…).
    UnsupportedType,
    /// Indexing it would change these search indexes' catalog signatures
    /// and so rebuild them; left to an explicit `CREATE INDEX`.
    WouldRebuildSearch(Vec<String>),
}

/// The type `CREATE INDEX` declares for a property the schema does not type
/// yet, inferred from one live value of a published snapshot while the
/// writer lock is free, so writes keep flowing during the lookup
/// ([`WriterSession::create_property_index_hinted`]).
#[derive(Debug, Clone)]
pub struct PropertyTypeHint {
    label: String,
    property: String,
    /// Manifest version of the snapshot the hint was inferred on.
    basis_version: u64,
    /// The property's definition in that manifest.
    basis_def: Option<PropertyDef>,
    /// The type of a live value; `None` when the property is declared or
    /// the snapshot held no value.
    inferred: Option<DataType>,
}

impl PropertyTypeHint {
    /// Infer on `snapshot`: a one-row projected scan, nothing when the
    /// property is already typed.
    pub async fn infer(
        snapshot: &crate::read::OwnedSnapshot,
        label: &str,
        property: &str,
    ) -> Result<Self> {
        let manifest = &snapshot.manifest().manifest;
        let basis_def = property_def(&manifest.schema, label, property).cloned();
        let declared = basis_def.as_ref().is_some_and(|p| !p.type_pending);
        let inferred = if declared {
            None
        } else {
            first_live_value_type(&snapshot.borrow(), label, property).await?
        };
        Ok(Self {
            label: label.to_string(),
            property: property.to_string(),
            basis_version: manifest.version,
            basis_def,
            inferred,
        })
    }

    /// The inferred type, if any (tests and logs).
    pub fn inferred(&self) -> Option<&DataType> {
        self.inferred.as_ref()
    }
}

/// What [`WriterSession::alter_text_index_analyzer`] did.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TextAnalyzerChange {
    /// The index already uses the analyzer and nothing was pending: no
    /// commit.
    Unchanged,
    /// Metadata only: the serving analyzer is now recorded as chosen (a
    /// legacy index asked to stay `exact`), and any pending change is
    /// cancelled.
    Recorded,
    /// The index was not serving natively yet: it uses the new analyzer at
    /// once and its build starts over.
    Switched,
    /// A background re-analysis will rebuild the index with the new
    /// analyzer; it serves with the old one until that installs.
    Pending,
}

impl TextAnalyzerChange {
    /// Stable lower-case name (`unchanged`, `recorded`, `switched`,
    /// `pending`).
    pub fn as_str(self) -> &'static str {
        match self {
            TextAnalyzerChange::Unchanged => "unchanged",
            TextAnalyzerChange::Recorded => "recorded",
            TextAnalyzerChange::Switched => "switched",
            TextAnalyzerChange::Pending => "pending",
        }
    }
}

/// Outcome of [`WriterSession::create_property_index_hinted`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HintedDdlOutcome {
    /// Committed (or an `IF NOT EXISTS` no-op) at this manifest version.
    Committed(u64),
    /// The property's definition changed after the hint's snapshot; nothing
    /// was committed.
    BasisChanged,
}

fn property_def<'a>(schema: &'a Schema, label: &str, property: &str) -> Option<&'a PropertyDef> {
    schema
        .label(label)
        .and_then(|l| l.properties.iter().find(|p| p.name == property))
}

/// The type of one live, non-null value of `label.property` in `snap`: a
/// projected scan that stops at the first row carrying the property, so it
/// never decodes whole nodes (a label of embeddings used to be read in full,
/// under the writer lock, to type one string column).
async fn first_live_value_type(
    snap: &Snapshot<'_>,
    label: &str,
    property: &str,
) -> Result<Option<DataType>> {
    let projection = [property.to_string()];
    let rows = snap
        .scan_label_with_predicates_and_projection_limited(
            label,
            &[crate::sst::predicates::ScanPredicate::IsNotNull {
                column: property.to_string(),
            }],
            Some(&projection),
            1,
        )
        .await?;
    Ok(rows
        .iter()
        .find_map(|row| row.properties.get(property))
        .filter(|value| !matches!(value, Value::Null))
        .and_then(value_datatype))
}

/// Names of the vector/full-text indexes whose catalog signature `schema`
/// would change relative to `manifest` (a change retires and rebuilds the
/// search generation).
fn search_indexes_resigned_by(manifest: &Manifest, schema: &Schema) -> Vec<String> {
    #[cfg(any(feature = "vector-index", feature = "text-index"))]
    {
        use crate::search_lsm::{catalog_signature, SearchLsmKind};
        let mut next = manifest.clone();
        next.schema = schema.clone();
        let mut changed = Vec::new();
        let names = manifest
            .vector_indexes
            .iter()
            .map(|d| (SearchLsmKind::Vector, d.name.clone()))
            .chain(
                manifest
                    .text_indexes
                    .iter()
                    .map(|d| (SearchLsmKind::Text, d.name.clone())),
            );
        for (kind, name) in names {
            if catalog_signature(manifest, kind, &name) != catalog_signature(&next, kind, &name) {
                changed.push(name);
            }
        }
        changed
    }
    #[cfg(not(any(feature = "vector-index", feature = "text-index")))]
    {
        let _ = (manifest, schema);
        Vec::new()
    }
}

fn ddl_property_type(declared: Option<DataType>, inferred: Option<DataType>) -> (DataType, bool) {
    match declared.or(inferred) {
        Some(dtype) => (dtype, false),
        None => (DataType::Utf8, true),
    }
}

/// Mark `(label, property)` unique and/or indexed in `schema`, creating the
/// `LabelDef`/`PropertyDef` when absent (the engine is schemaless, so a
/// constraint may target a property no manifest has declared yet). Existing
/// flags are preserved — a second DDL only ORs its flag in. A pending
/// placeholder type is replaced once a later DDL can infer a concrete one.
fn upsert_property_flags(
    schema: &mut Schema,
    label: &str,
    property: &str,
    dtype: DataType,
    type_pending: bool,
    unique: bool,
    indexed: bool,
) -> Result<()> {
    let label_def = schema
        .labels
        .entry(label.to_string())
        .or_insert_with(|| LabelDef {
            name: label.to_string(),
            properties: Vec::new(),
        });
    if let Some(p) = label_def.properties.iter_mut().find(|p| p.name == property) {
        p.unique = p.unique || unique;
        p.indexed = p.indexed || indexed;
        if p.type_pending && !type_pending {
            p.data_type = dtype;
            p.type_pending = false;
        }
    } else {
        let mut p = PropertyDef::new(property, dtype, true).map_err(Error::Core)?;
        p.unique = unique;
        p.indexed = indexed;
        p.type_pending = type_pending;
        label_def.properties.push(p);
    }
    Ok(())
}

/// 3.7 o-uniq: a population scan charges its kept keys in steps this large.
const POPULATION_CHARGE_STEP: usize = 1 << 20;

/// Forget the resident vector codes of the Search-LSM vector segments that
/// `before` lists and `after` no longer does (merged away by a compaction),
/// so the tail caches hold the live tail (see
/// [`crate::sst::vector::v6::forget_resident_codes`]).
#[cfg(feature = "vector-index")]
pub(crate) fn forget_retired_vector_segments(before: &Manifest, after: &Manifest) {
    use crate::search_lsm::SearchLsmKind;
    let live = |manifest: &Manifest| {
        manifest
            .search_lsm
            .iter()
            .filter(|state| state.kind == SearchLsmKind::Vector)
            .flat_map(|state| state.segments.iter().map(|segment| segment.sst_id))
            .collect::<HashSet<Uuid>>()
    };
    let before = live(before);
    if before.is_empty() {
        return;
    }
    let after = live(after);
    crate::sst::vector::v6::forget_resident_codes(
        before.into_iter().filter(|id| !after.contains(id)),
    );
}

/// Rows replayed at open that the current write checks would refuse
/// because an earlier release acknowledged them: node values the property
/// pages cannot store, relationship rows nested past what 3.7.0 decodes, a
/// node property name count past the catalog. Logged at open and reported by
/// `/v0/health`; the rows themselves are kept and flushed.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct StoredValueReport {
    /// Nodes whose values the property pages cannot store.
    pub nodes: u64,
    /// Up to [`StoredValueReport::SAMPLE`] of them, with the reason.
    pub node_sample: Vec<(NodeId, String)>,
    /// Relationship rows nested past
    /// [`crate::flush::EDGE_RECORD_MAX_JSON_NESTING`].
    pub relationships: u64,
    /// Up to [`StoredValueReport::SAMPLE`] of them: type, source, target and
    /// the row's JSON nesting.
    pub relationship_sample: Vec<(String, NodeId, NodeId, usize)>,
    /// Distinct node property names counted at open, and the catalog limit,
    /// when past it.
    pub node_property_names: Option<(usize, usize)>,
}

/// What a walk over the rows replayed at open found: the distinct node
/// property names they hold, and the rows the current write checks would
/// refuse (an earlier release acknowledged them).
#[derive(Debug, Default)]
pub(crate) struct ReplayedRowsScan {
    names: HashSet<String>,
    report: StoredValueReport,
    /// Rows walked, and how long the walk took.
    rows: usize,
    elapsed: std::time::Duration,
}

#[cfg(test)]
thread_local! {
    /// Rows [`scan_replayed_rows`] walked on this thread (tests).
    static REPLAYED_ROWS_WALKED: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Count the property names of the node rows of `rows` (a memtable replayed
/// from the WAL), and note the rows the current write checks would refuse.
/// Reads only; runs on a thread of its own at open
/// ([`WriterSession::settle_replay_scan`] merges the result).
pub(crate) fn scan_replayed_rows(rows: &MemtableSnapshot) -> ReplayedRowsScan {
    let started = std::time::Instant::now();
    let mut names: HashSet<String> = HashSet::new();
    let mut known = |name: &str| {
        if !names.contains(name) {
            names.insert(name.to_string());
        }
    };
    let mut report = StoredValueReport::default();
    // The names of the previous binary row, by position: replayed rows
    // mostly repeat one layout, so a name equal to the one at its position
    // there is already counted and skips the name set.
    let mut previous: Vec<&str> = Vec::new();
    for (key, entry) in rows.iter() {
        #[cfg(test)]
        REPLAYED_ROWS_WALKED.with(|n| n.set(n.get() + 1));
        let MemOp::Upsert(payload) = &entry.op else {
            continue;
        };
        match key {
            // A binary row (what 3.7.0 and this release write): its names
            // from a walk over the bytes, decoding no value, when the walk
            // also shows every value within the page limits (most rows).
            MemKey::Node { .. }
                if crate::flush::binary_node_payload_properties(payload).is_some_and(|cell| {
                    crate::sst::nodes::property_pages::canonical_map_names_storable(
                        cell,
                        |index, name| {
                            if previous.get(index) != Some(&name) {
                                known(name);
                                match previous.get_mut(index) {
                                    Some(slot) => *slot = name,
                                    None => previous.push(name),
                                }
                            }
                        },
                    )
                }) => {}
            // The names alone, without decoding the values, for a JSON row
            // that cannot hold a value the pages refuse (most of them).
            MemKey::Node { .. }
                if !may_hold_unstorable_value(payload)
                    && json_node_property_names(payload, &mut known).is_ok() => {}
            MemKey::Node { id, .. } => match NodeWriteRecord::decode(payload) {
                Ok(record) => {
                    for name in record.properties.keys() {
                        known(name);
                    }
                    if may_hold_unstorable_value(payload) {
                        if let Some(reason) =
                            crate::sst::nodes::property_pages::node_properties_unstorable(
                                &record.properties,
                            )
                        {
                            report.note_node(*id, reason);
                        }
                    }
                }
                Err(error) => {
                    tracing::warn!(%error, "could not count a replayed node's property names");
                }
            },
            MemKey::Edge {
                edge_type,
                src,
                dst,
            } => {
                // Only a row that 3.7.0 could not decode: a byte scan, of a
                // row long enough to nest that deep.
                let nesting = if payload.len() > 2 * crate::flush::EDGE_RECORD_MAX_JSON_NESTING {
                    crate::flush::json_nesting(payload)
                } else {
                    0
                };
                if nesting > crate::flush::EDGE_RECORD_MAX_JSON_NESTING {
                    report.note_relationship(edge_type, *src, *dst, nesting);
                }
            }
        }
    }
    ReplayedRowsScan {
        names,
        report,
        rows: rows.len(),
        elapsed: started.elapsed(),
    }
}

/// Call `name` with each property name of the JSON node payload `payload`
/// (a [`NodeWriteRecord`]), without decoding the values: serde_json skips
/// them without recursion or allocation. A binary payload is an error, as is
/// anything that is not such a record (the caller then decodes it whole).
fn json_node_property_names(payload: &[u8], name: impl FnMut(&str)) -> Result<()> {
    use serde::de::{DeserializeSeed, Deserializer, IgnoredAny, MapAccess, Visitor};
    if payload.first() == Some(&0) {
        return Err(Error::invariant("binary node payload"));
    }
    struct Key<'n, F>(&'n mut F);
    impl<'de, F: FnMut(&str)> DeserializeSeed<'de> for Key<'_, F> {
        type Value = ();
        fn deserialize<D: Deserializer<'de>>(self, de: D) -> std::result::Result<(), D::Error> {
            de.deserialize_str(self)
        }
    }
    impl<'de, F: FnMut(&str)> Visitor<'de> for Key<'_, F> {
        type Value = ();
        fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("a property name")
        }
        fn visit_str<E>(self, v: &str) -> std::result::Result<(), E> {
            (self.0)(v);
            Ok(())
        }
    }
    struct Names<'n, F>(&'n mut F);
    impl<'de, F: FnMut(&str)> Visitor<'de> for Names<'_, F> {
        type Value = ();
        fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("a property map")
        }
        fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> std::result::Result<(), A::Error> {
            while map.next_key_seed(Key(&mut *self.0))?.is_some() {
                map.next_value::<IgnoredAny>()?;
            }
            Ok(())
        }
    }
    impl<'de, F: FnMut(&str)> DeserializeSeed<'de> for Names<'_, F> {
        type Value = ();
        fn deserialize<D: Deserializer<'de>>(self, de: D) -> std::result::Result<(), D::Error> {
            de.deserialize_map(self)
        }
    }
    struct Record<F>(F);
    impl<'de, F: FnMut(&str)> Visitor<'de> for Record<F> {
        type Value = ();
        fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("a node record")
        }
        fn visit_map<A: MapAccess<'de>>(mut self, mut map: A) -> std::result::Result<(), A::Error> {
            while let Some(key) = map.next_key::<std::borrow::Cow<'de, str>>()? {
                if key == "properties" {
                    map.next_value_seed(Names(&mut self.0))?;
                } else {
                    map.next_value::<IgnoredAny>()?;
                }
            }
            Ok(())
        }
    }
    let mut de = serde_json::Deserializer::from_slice(payload);
    de.deserialize_map(Record(name))?;
    de.end()?;
    Ok(())
}

/// Whether a node payload replayed from the WAL can hold a value the
/// property pages refuse, by its length and nesting alone: a value nested
/// past [`crate::flush::MAX_PROPERTY_VALUE_DEPTH`] levels takes more than
/// ten bytes a level (`{"$list":[`) and nests the record past twice that,
/// and a Map key, an element count or a byte size past the page limits
/// takes more than 1,024 bytes. The open checks the rest without decoding
/// their values again (the scan cost 16 % of a large replay's open).
fn may_hold_unstorable_value(payload: &[u8]) -> bool {
    // The byte bounds below hold for the default page limits; a limit set
    // lower through the environment can refuse a shorter row.
    if !crate::sst::nodes::property_pages::unstorable_limits_at_least_default() {
        return true;
    }
    let depth_bytes = 10 * crate::flush::MAX_PROPERTY_VALUE_DEPTH;
    if payload.len() <= depth_bytes {
        return false;
    }
    if payload.len() > 1024 || payload.first() == Some(&0) {
        return true;
    }
    crate::flush::json_nesting(payload) > 2 + 2 * crate::flush::MAX_PROPERTY_VALUE_DEPTH
}

impl StoredValueReport {
    /// Rows of each kind named in the report.
    pub const SAMPLE: usize = 8;

    fn note_node(&mut self, id: NodeId, reason: String) {
        self.nodes += 1;
        if self.node_sample.len() < Self::SAMPLE {
            self.node_sample.push((id, reason));
        }
    }

    fn note_relationship(&mut self, edge_type: &str, src: NodeId, dst: NodeId, nesting: usize) {
        self.relationships += 1;
        if self.relationship_sample.len() < Self::SAMPLE {
            self.relationship_sample
                .push((edge_type.to_string(), src, dst, nesting));
        }
    }

    pub fn is_empty(&self) -> bool {
        self.nodes == 0 && self.relationships == 0 && self.node_property_names.is_none()
    }
}

impl std::fmt::Display for StoredValueReport {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut parts = Vec::new();
        if self.nodes > 0 {
            let sample: Vec<String> = self
                .node_sample
                .iter()
                .map(|(id, reason)| format!("node {id}: {reason}"))
                .collect();
            parts.push(format!(
                "{} node(s) hold a property value the property pages cannot store ({})",
                self.nodes,
                sample.join("; ")
            ));
        }
        if self.relationships > 0 {
            let sample: Vec<String> = self
                .relationship_sample
                .iter()
                .map(|(edge_type, src, dst, nesting)| {
                    format!("({src})-[:{edge_type}]->({dst}) nested {nesting} JSON levels")
                })
                .collect();
            parts.push(format!(
                "{} relationship row(s) nest deeper than 3.7.0 reads ({})",
                self.relationships,
                sample.join("; ")
            ));
        }
        if let Some((names, limit)) = self.node_property_names {
            parts.push(format!(
                "the nodes hold {names} distinct property names, past the property page \
                 catalog's {limit}"
            ));
        }
        f.write_str(&parts.join("; "))
    }
}

#[cfg(test)]
mod tests {
    /// The open counts replayed property names without decoding values:
    /// the same names as a full decode, escaped names too, at any depth.
    /// Rows replayed at open whose payloads are binary (a list of numbers
    /// makes one, as in 3.7.0) count their property names without decoding
    /// a single record: decoding every replayed row doubled the time from
    /// opening a large unflushed WAL to listening.
    #[tokio::test]
    async fn replayed_binary_rows_count_names_without_decoding() {
        let store: Arc<dyn object_store::ObjectStore> = Arc::new(InMemory::new());
        let paths = crate::paths::NamespacePaths::new(
            "tenants",
            namidb_core::NamespaceId::new("binary-replay").unwrap(),
        );
        let mut writer = WriterSession::open(store.clone(), paths.clone())
            .await
            .unwrap();
        for i in 0..200i64 {
            let mut properties = BTreeMap::from([
                (
                    "l".to_string(),
                    Value::List(vec![Value::I64(i), Value::I64(i + 1)]),
                ),
                ("a".to_string(), Value::I64(i)),
                ("s".to_string(), Value::Str(format!("name-{i}"))),
            ]);
            if i % 50 == 0 {
                properties.insert(format!("extra{i}"), Value::I64(1));
            }
            let record = NodeWriteRecord {
                properties,
                schema_version: 1,
                labels: Vec::new(),
            };
            assert_eq!(record.encode().unwrap().first(), Some(&0), "binary payload");
            writer
                .upsert_node_with_labels(["W".to_string()], NodeId::new(), &record)
                .unwrap();
        }
        writer.commit_batch().await.unwrap();
        drop(writer);

        let mut writer = WriterSession::open(store, paths).await.unwrap();
        // The walk itself, on this thread (the open runs it on its own).
        let before = crate::flush::NODE_RECORD_DECODES.with(|n| n.get());
        let scan = scan_replayed_rows(&writer.published_memtable);
        let decodes = crate::flush::NODE_RECORD_DECODES.with(|n| n.get()) - before;
        assert_eq!(decodes, 0, "replayed rows decoded by the walk");
        // l, a, s and extra0 / extra50 / extra100 / extra150.
        assert_eq!(scan.names.len(), 7);
        assert!(scan.report.is_empty());
        writer.settle_replay_scan();
        assert_eq!(writer.node_keys.len(), 7);
        assert!(writer.stored_value_report().is_none());
    }

    /// The open does not walk the replayed rows before it returns (that
    /// walk made opening a WAL of 2,000,000 unflushed nodes about 0.26 s
    /// slower to listen than 3.7.0): it runs on a thread of its own, and the
    /// first staged row, of any kind, merges it before any check, so a
    /// write never sees a partial name count.
    #[tokio::test]
    async fn open_returns_before_walking_the_replayed_rows() {
        let store: Arc<dyn object_store::ObjectStore> = Arc::new(InMemory::new());
        let paths = crate::paths::NamespacePaths::new(
            "tenants",
            namidb_core::NamespaceId::new("replay-walk-off-open").unwrap(),
        );
        let mut writer = WriterSession::open(store.clone(), paths.clone())
            .await
            .unwrap();
        for i in 0..300i64 {
            let record = NodeWriteRecord {
                properties: BTreeMap::from([
                    ("a".to_string(), Value::I64(i)),
                    (format!("only{}", i % 3), Value::I64(i)),
                ]),
                schema_version: 1,
                labels: Vec::new(),
            };
            writer
                .upsert_node_with_labels(["W".to_string()], NodeId::new(), &record)
                .unwrap();
        }
        writer.commit_batch().await.unwrap();
        drop(writer);

        for staged_first in ["node", "relationship"] {
            let before = REPLAYED_ROWS_WALKED.with(|n| n.get());
            let mut writer = WriterSession::open(store.clone(), paths.clone())
                .await
                .unwrap();
            assert_eq!(
                REPLAYED_ROWS_WALKED.with(|n| n.get()) - before,
                0,
                "the open walked the replayed rows before returning"
            );
            assert!(writer.replay_scan_pending());
            match staged_first {
                "node" => {
                    let record = NodeWriteRecord {
                        properties: BTreeMap::from([("fresh".to_string(), Value::I64(1))]),
                        schema_version: 1,
                        labels: Vec::new(),
                    };
                    writer
                        .upsert_node_with_labels(["W".to_string()], NodeId::new(), &record)
                        .unwrap();
                    assert!(!writer.replay_scan_pending());
                    // a, only0..only2 from the replayed rows, fresh staged.
                    assert_eq!(writer.node_keys.len(), 5);
                }
                _ => {
                    writer
                        .upsert_edge(
                            "R",
                            NodeId::new(),
                            NodeId::new(),
                            &EdgeWriteRecord::default(),
                        )
                        .unwrap();
                    assert!(!writer.replay_scan_pending());
                    assert_eq!(writer.node_keys.len(), 4);
                }
            }
            assert!(writer.stored_value_report().is_none());
            writer.discard_batch();
        }
    }

    #[test]
    fn replayed_property_names_without_decoding_values() {
        let record = NodeWriteRecord {
            properties: BTreeMap::from([
                ("plain".to_string(), Value::I64(1)),
                ("with \"quote\"".to_string(), Value::Str("x".into())),
                (
                    "nested".to_string(),
                    Value::Map(BTreeMap::from([("inner".to_string(), Value::Null)])),
                ),
            ]),
            schema_version: 1,
            labels: vec![2],
        };
        let payload = record.encode().unwrap();
        let mut names = Vec::new();
        super::json_node_property_names(&payload, |name| names.push(name.to_string())).unwrap();
        names.sort();
        let mut want: Vec<String> = record.properties.keys().cloned().collect();
        want.sort();
        assert_eq!(names, want);
        let deep = format!(
            r#"{{"properties":{{"v":{}1{},"w":2}},"schema_version":1}}"#,
            r#"{"$list":["#.repeat(50_000),
            "]}".repeat(50_000)
        );
        let mut names = Vec::new();
        super::json_node_property_names(deep.as_bytes(), |name| names.push(name.to_string()))
            .unwrap();
        assert_eq!(names, ["v", "w"]);
        assert!(super::json_node_property_names(&[0, 1, 2], |_| {}).is_err());
        assert!(!super::may_hold_unstorable_value(&payload));
        assert!(super::may_hold_unstorable_value(deep.as_bytes()));
    }

    use std::collections::BTreeMap;
    use std::sync::Arc;

    use namidb_core::{
        DataType, EdgeTypeDef, LabelDef, NamespaceId, PropertyDef, SchemaBuilder, Value,
    };
    use object_store::memory::InMemory;
    use object_store::ObjectStoreExt;

    use super::*;

    /// A test that runs the process-wide memory-pressure pass
    /// ([`crate::clear_shared_caches`]) holds this for writing: the pass
    /// resets every live writer's property index (a generation bump), so a
    /// test that asserts exact generations holds it for reading and never
    /// runs beside such a pass when the tests share one process
    /// (`cargo test`; nextest gives each test its own).
    static PROCESS_PRESSURE_PASS: tokio::sync::RwLock<()> = tokio::sync::RwLock::const_new(());

    /// A type hint whose property definition changed after its snapshot is
    /// refused without committing; the caller infers again.
    #[tokio::test]
    async fn a_stale_type_hint_commits_nothing() {
        let store: Arc<dyn object_store::ObjectStore> = Arc::new(InMemory::new());
        let paths = crate::paths::NamespacePaths::new(
            "tenants",
            namidb_core::NamespaceId::new("stale-hint").unwrap(),
        );
        let mut writer = WriterSession::open(store, paths).await.unwrap();
        let mut props = BTreeMap::new();
        props.insert("city".to_string(), Value::Str("quito".into()));
        let record = NodeWriteRecord {
            properties: props,
            schema_version: 1,
            ..Default::default()
        };
        writer.upsert_node("Doc", NodeId::new(), &record).unwrap();
        writer.commit_batch().await.unwrap();
        let mut hint = PropertyTypeHint::infer(&writer.owned_snapshot(), "Doc", "city")
            .await
            .unwrap();
        assert_eq!(hint.inferred, Some(DataType::Utf8));
        // As if the snapshot had seen another definition of the property at
        // an older version (a placeholder another DDL since replaced).
        hint.basis_version = 0;
        hint.basis_def = Some(PropertyDef::new("city", DataType::Int64, true).unwrap());
        let before = writer.snapshot().manifest().manifest.version;
        let outcome = writer
            .create_property_index_hinted(None, "Doc", "city", false, &hint)
            .await
            .unwrap();
        assert_eq!(outcome, HintedDdlOutcome::BasisChanged);
        assert_eq!(writer.snapshot().manifest().manifest.version, before);
        // A fresh lookup commits.
        let hint = PropertyTypeHint::infer(&writer.owned_snapshot(), "Doc", "city")
            .await
            .unwrap();
        let outcome = writer
            .create_property_index_hinted(None, "Doc", "city", false, &hint)
            .await
            .unwrap();
        assert!(matches!(outcome, HintedDdlOutcome::Committed(_)));
    }

    #[tokio::test]
    async fn scan_all_node_ids_single_pass_matches_per_label_union() {
        // Multi-label store with flushed + memtable data, a tombstone, and a
        // memtable rewrite of a flushed id: the one-pass id scan must equal
        // the union of per-label scans (all nodes carry labels here) with
        // last-LSN-wins and tombstones dropped.
        let store = make_store();
        let paths = make_paths("scan-all-ids");
        let mut session = WriterSession::open(store, paths).await.unwrap();

        for i in 1..=4u8 {
            session
                .upsert_node("Person", sorted_node_id(i), &node_record("p", None))
                .unwrap();
        }
        for i in 5..=6u8 {
            session
                .upsert_node("Post", sorted_node_id(i), &node_record("q", None))
                .unwrap();
        }
        session.commit_batch().await.unwrap();
        let schema = session.snapshot().manifest().manifest.schema.clone();
        session.flush(schema).await.unwrap();

        // Post-flush deltas: delete one flushed node, rewrite another,
        // add a fresh one.
        session.tombstone_node("Person", sorted_node_id(2)).unwrap();
        session
            .upsert_node("Person", sorted_node_id(3), &node_record("p3", None))
            .unwrap();
        session
            .upsert_node("Post", sorted_node_id(7), &node_record("q7", None))
            .unwrap();
        session.commit_batch().await.unwrap();

        let snap = session.snapshot();
        let mut fast = snap.scan_all_node_ids().await.unwrap();
        fast.sort();

        let mut expected: Vec<NodeId> = Vec::new();
        for label in ["Person", "Post"] {
            for v in snap.scan_label(label).await.unwrap() {
                expected.push(v.id);
            }
        }
        expected.sort();
        expected.dedup();

        assert_eq!(
            fast, expected,
            "one-pass ids must equal the per-label union"
        );
        assert!(!fast.contains(&sorted_node_id(2)), "tombstone dropped");
        assert!(
            fast.contains(&sorted_node_id(7)),
            "memtable-only id present"
        );
        assert_eq!(fast.len(), 6);
    }

    /// A relationship value nested deeper than 3.7.0 could read back (64
    /// levels and more), which 3.7.0 acknowledged without any depth check,
    /// is kept by a 3.8 flush and reads back identically afterwards, as the
    /// 3.8.0 notes say ("readable, deletable and flushed again"). The row is
    /// staged as 3.7.0 staged it (no depth check). Depths 63..=66 and 100.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_deep_relationship_value_an_earlier_release_acknowledged_flushes() {
        for levels in [63usize, 64, 66, 100] {
            let store = make_store();
            let paths = make_paths(&format!("deep-relationship-ack-{levels}"));
            let mut writer = WriterSession::open(store, paths).await.unwrap();
            let (a, b) = (sorted_node_id(1), sorted_node_id(2));
            writer.upsert_node("A", a, &node_record("a", None)).unwrap();
            writer.upsert_node("A", b, &node_record("b", None)).unwrap();
            let mut value = Value::Str("x".into());
            for _ in 0..levels {
                value = Value::List(vec![value]);
            }
            let record = crate::flush::EdgeWriteRecord {
                properties: BTreeMap::from([("v".to_string(), value.clone())]),
                schema_version: 1,
            };
            assert!(crate::flush::check_edge_record_nesting(&record.properties).is_err());
            writer
                .stage_edge_payload("R", a, b, record.encode().unwrap())
                .unwrap();
            writer.commit_batch().await.unwrap();
            let before = writer.snapshot().out_edges("R", a).await.unwrap();
            assert_eq!(before.edges.len(), 1, "{levels}: read before the flush");
            // The storage layer keeps a value past the decode cut as its stored text below
            // 32 levels (reads expand it): compare the JSON text, which must be identical.
            let text = serde_json::to_string(&value).unwrap();
            let got = |v: Option<&Value>| v.map(|v| serde_json::to_string(v).unwrap());
            assert_eq!(
                got(before.edges[0].properties.get("v")),
                Some(text.clone()),
                "{levels}"
            );
            writer
                .flush(Schema::empty())
                .await
                .unwrap_or_else(|e| panic!("{levels} levels: the flush failed: {e}"));
            let after = writer.snapshot().out_edges("R", a).await.unwrap();
            assert_eq!(after.edges.len(), 1, "{levels}: read after the flush");
            assert!(
                got(after.edges[0].properties.get("v")) == Some(text.clone()),
                "{levels}: value differs after the flush"
            );
        }
    }

    fn make_store() -> Arc<dyn ObjectStore> {
        Arc::new(InMemory::new())
    }

    fn make_paths(name: &str) -> NamespacePaths {
        NamespacePaths::new("tenants", NamespaceId::new(name).unwrap())
    }

    fn person_label() -> LabelDef {
        LabelDef {
            name: "Person".into(),
            properties: vec![
                PropertyDef::new("name", DataType::Utf8, false).unwrap(),
                PropertyDef::new("age", DataType::Int32, true).unwrap(),
            ],
        }
    }

    fn knows_edge() -> EdgeTypeDef {
        EdgeTypeDef {
            name: "KNOWS".into(),
            src_label: "Person".into(),
            dst_label: "Person".into(),
            properties: vec![],
        }
    }

    fn sorted_node_id(b: u8) -> NodeId {
        let mut bytes = [0u8; 16];
        bytes[15] = b;
        NodeId::from_uuid(Uuid::from_bytes(bytes))
    }

    fn node_record(name: &str, age: Option<i32>) -> NodeWriteRecord {
        let mut props: BTreeMap<String, Value> = BTreeMap::new();
        props.insert("name".into(), Value::Str(name.into()));
        if let Some(a) = age {
            props.insert("age".into(), Value::I64(a as i64));
        }
        NodeWriteRecord {
            properties: props,
            schema_version: 1,
            ..Default::default()
        }
    }

    fn edge_record() -> EdgeWriteRecord {
        EdgeWriteRecord {
            properties: BTreeMap::new(),
            schema_version: 1,
        }
    }

    fn schema() -> Schema {
        SchemaBuilder::new()
            .label(person_label())
            .unwrap()
            .edge_type(knows_edge())
            .unwrap()
            .build()
    }

    fn unique_name_schema() -> Schema {
        SchemaBuilder::new()
            .label(LabelDef {
                name: "Person".into(),
                properties: vec![
                    PropertyDef::new("name", DataType::Utf8, false)
                        .unwrap()
                        .with_unique(true),
                    PropertyDef::new("age", DataType::Int32, true).unwrap(),
                ],
            })
            .unwrap()
            .edge_type(knows_edge())
            .unwrap()
            .build()
    }

    async fn seeded_two_l0_person_session(ns: &str) -> WriterSession {
        let mut session = WriterSession::open(make_store(), make_paths(ns))
            .await
            .unwrap();
        session
            .upsert_node("Person", sorted_node_id(1), &node_record("Alice", Some(30)))
            .unwrap();
        session.flush(schema()).await.unwrap();
        session
            .upsert_node("Person", sorted_node_id(2), &node_record("Bob", Some(40)))
            .unwrap();
        session.flush(schema()).await.unwrap();
        assert!(
            session.compaction_basis().needs_compaction(),
            "fixture must expose a real two-L0 compaction"
        );
        session
    }

    /// `durable_lsn` advances only on commit and `dropped_batches` counts
    /// every drop of staged records, so together they tell a committed
    /// record from a discarded one. Both survive a reopen correctly.
    #[tokio::test]
    async fn durable_lsn_and_dropped_batches_track_commits_and_drops() {
        let store = make_store();
        let paths = make_paths("ingest-durable-lsn");
        let mut session = WriterSession::open(store.clone(), paths.clone())
            .await
            .unwrap();
        assert_eq!(session.durable_lsn(), 0);
        assert_eq!(session.dropped_batches(), 0);

        session
            .upsert_node("Person", sorted_node_id(1), &node_record("a", None))
            .unwrap();
        let committed = session.staged_last_lsn().unwrap();
        assert!(session.durable_lsn() < committed);
        session.commit_batch().await.unwrap();
        assert_eq!(session.durable_lsn(), committed);
        assert_eq!(session.dropped_batches(), 0);

        // Discarding nothing is not a drop.
        assert_eq!(session.discard_batch(), 0);
        assert_eq!(session.dropped_batches(), 0);

        session
            .upsert_node("Person", sorted_node_id(2), &node_record("b", None))
            .unwrap();
        let discarded = session.staged_last_lsn().unwrap();
        assert_eq!(session.discard_batch(), 1);
        assert!(session.next_lsn() > discarded);
        assert_eq!(session.durable_lsn(), committed);
        assert_eq!(session.dropped_batches(), 1);

        // `flush` commits a staged batch first; that advances durable_lsn.
        session
            .upsert_node("Person", sorted_node_id(3), &node_record("c", None))
            .unwrap();
        let flushed = session.staged_last_lsn().unwrap();
        session.flush(Schema::empty()).await.unwrap();
        assert_eq!(session.durable_lsn(), flushed);

        // A reopen drops whatever is staged and counts as a drop; the
        // recovered durable_lsn is the durable high-water.
        session
            .upsert_node("Person", sorted_node_id(4), &node_record("d", None))
            .unwrap();
        session.reopen().await.unwrap();
        assert_eq!(session.pending_len(), 0);
        assert_eq!(session.dropped_batches(), 2);
        assert_eq!(session.durable_lsn(), flushed);

        drop(session);
        let reopened = WriterSession::open(store, paths).await.unwrap();
        assert_eq!(reopened.durable_lsn(), flushed);
    }

    #[tokio::test]
    async fn open_bootstraps_fresh_namespace() {
        // Exact generations: no process-wide pressure pass may run meanwhile.
        let _no_pass = PROCESS_PRESSURE_PASS.read().await;
        let store = make_store();
        let paths = make_paths("ingest-bootstrap");
        let session = WriterSession::open(store, paths).await.unwrap();
        assert_eq!(session.manifest_version(), 0);
        assert_eq!(session.next_lsn(), 1);
        assert_eq!(session.pending_len(), 0);
        let generation = session.property_index_cache().generation();
        assert!(
            session
                .property_index_cache()
                .node_counts_initialized_at(generation),
            "an empty namespace has an authoritative metadata count of zero"
        );
        assert_eq!(
            session
                .property_index_cache()
                .node_count_at(None, generation),
            Some(0)
        );
    }

    #[tokio::test]
    async fn open_seeds_exact_counts_from_disjoint_sst_metadata() {
        // Exact generations: no process-wide pressure pass may run meanwhile.
        let _no_pass = PROCESS_PRESSURE_PASS.read().await;
        let store = make_store();
        let paths = make_paths("ingest-open-counts-disjoint");
        let mut session = WriterSession::open(store.clone(), paths.clone())
            .await
            .unwrap();
        session
            .upsert_node("Person", sorted_node_id(1), &node_record("Alice", None))
            .unwrap();
        session.flush(schema()).await.unwrap();
        session
            .upsert_node("Person", sorted_node_id(2), &node_record("Bob", None))
            .unwrap();
        session.flush(schema()).await.unwrap();
        assert_eq!(session.snapshot().metadata_node_count(None), Some(2));
        drop(session);

        let reopened = WriterSession::open(store, paths).await.unwrap();
        let generation = reopened.property_index_cache().generation();
        assert!(
            reopened
                .property_index_cache()
                .node_counts_initialized_at(generation),
            "pairwise-disjoint SST ranges are authoritative at open"
        );
        assert_eq!(
            reopened
                .property_index_cache()
                .node_count_at(None, generation),
            Some(2)
        );
        assert_eq!(
            reopened
                .property_index_cache()
                .node_count_at(Some("Person"), generation),
            Some(2)
        );
        assert_eq!(
            reopened
                .property_index_cache()
                .node_count_reconciliation_scans(),
            0
        );
    }

    #[tokio::test]
    async fn open_does_not_seed_counts_from_overlapping_ssts() {
        // Exact generations: no process-wide pressure pass may run meanwhile.
        let _no_pass = PROCESS_PRESSURE_PASS.read().await;
        let store = make_store();
        let paths = make_paths("ingest-open-counts-overlap");
        let mut session = WriterSession::open(store.clone(), paths.clone())
            .await
            .unwrap();
        let id = sorted_node_id(1);
        session
            .upsert_node("Person", id, &node_record("old", None))
            .unwrap();
        session.flush(schema()).await.unwrap();
        session
            .upsert_node("Person", id, &node_record("new", None))
            .unwrap();
        session.flush(schema()).await.unwrap();
        assert!(
            session.snapshot().metadata_node_count(None).is_none(),
            "duplicate-version key ranges must overlap"
        );
        drop(session);

        let reopened = WriterSession::open(store, paths).await.unwrap();
        let generation = reopened.property_index_cache().generation();
        assert!(
            !reopened
                .property_index_cache()
                .node_counts_initialized_at(generation),
            "overlapping SST row counts are not additive"
        );

        let published = reopened.owned_snapshot();
        let scans = reopened
            .property_index_cache()
            .node_count_reconciliation_scans();
        {
            let snapshot = published.borrow();
            assert_eq!(snapshot.count_nodes(Some("Person")).await.unwrap(), 1);
        }
        assert_eq!(
            reopened
                .property_index_cache()
                .node_count_reconciliation_scans()
                - scans,
            1,
            "an overlapping generation reconciles exactly once"
        );

        reopened
            .property_index_cache()
            .reset_preserving_node_counts();
        {
            let snapshot = published.borrow();
            assert_eq!(
                snapshot.count_nodes(Some("Person")).await.unwrap(),
                1,
                "the published snapshot retains its lazily populated exact cell"
            );
        }
        assert_eq!(
            reopened
                .property_index_cache()
                .node_count_reconciliation_scans()
                - scans,
            1,
            "cache pressure must not make the pinned overlap snapshot rescan"
        );
    }

    #[tokio::test]
    async fn open_does_not_seed_counts_when_wal_recovery_populates_memtable() {
        // Exact generations: no process-wide pressure pass may run meanwhile.
        let _no_pass = PROCESS_PRESSURE_PASS.read().await;
        let store = make_store();
        let paths = make_paths("ingest-open-counts-recovery");
        let mut session = WriterSession::open(store.clone(), paths.clone())
            .await
            .unwrap();
        session
            .upsert_node("Person", sorted_node_id(1), &node_record("wal", None))
            .unwrap();
        session.commit_batch().await.unwrap();
        drop(session);

        let reopened = WriterSession::open(store, paths).await.unwrap();
        assert!(
            !reopened.published_memtable.is_empty(),
            "fixture must reopen with a recovered committed memtable"
        );
        let generation = reopened.property_index_cache().generation();
        assert!(
            !reopened
                .property_index_cache()
                .node_counts_initialized_at(generation),
            "manifest-only counts cannot ignore recovered WAL rows"
        );
    }

    #[tokio::test]
    async fn fresh_count_seed_survives_ddl_and_tracks_first_writes() {
        // Exact generations: no process-wide pressure pass may run meanwhile.
        let _no_pass = PROCESS_PRESSURE_PASS.read().await;
        let mut session = WriterSession::open(make_store(), make_paths("ingest-counts-ddl"))
            .await
            .unwrap();
        let opened_generation = session.property_index_cache().generation();
        assert_eq!(
            session
                .property_index_cache()
                .node_count_at(None, opened_generation),
            Some(0)
        );

        session
            .create_property_index("Person", "name")
            .await
            .unwrap();
        let ddl_generation = session.property_index_cache().generation();
        assert!(ddl_generation > opened_generation);
        assert_eq!(
            session
                .property_index_cache()
                .node_count_at(None, ddl_generation),
            Some(0),
            "metadata-only DDL must carry the exact empty count"
        );

        session
            .upsert_node("Person", sorted_node_id(1), &node_record("Alice", None))
            .unwrap();
        session
            .upsert_node("Person", sorted_node_id(2), &node_record("Bob", None))
            .unwrap();
        session.commit_batch().await.unwrap();
        let snapshot = session.snapshot();
        assert_eq!(snapshot.count_nodes(None).await.unwrap(), 2);
        assert_eq!(snapshot.count_nodes(Some("Person")).await.unwrap(), 2);
        assert_eq!(
            session
                .property_index_cache()
                .node_count_reconciliation_scans(),
            0,
            "the first node commit must apply deltas to the seed, not reconcile the corpus"
        );
    }

    #[tokio::test]
    async fn owned_snapshot_pins_exact_counts_across_pressure_and_commit() {
        let mut session =
            WriterSession::open(make_store(), make_paths("ingest-counts-owned-snapshot"))
                .await
                .unwrap();
        session
            .upsert_node("Person", sorted_node_id(1), &node_record("Alice", None))
            .unwrap();
        session.commit_batch().await.unwrap();

        let old = session.owned_snapshot();
        let scans = session
            .property_index_cache()
            .node_count_reconciliation_scans();

        // The RSS governor advances/clears reconstructible property maps
        // without republishing SnapshotCell. Exact counts must stay attached
        // to the already-published OwnedSnapshot.
        session
            .property_index_cache()
            .reset_preserving_node_counts();
        {
            let snapshot = old.borrow();
            assert_eq!(snapshot.count_nodes(Some("Person")).await.unwrap(), 1);
        }
        assert_eq!(
            session
                .property_index_cache()
                .node_count_reconciliation_scans(),
            scans
        );

        session
            .upsert_node("Person", sorted_node_id(2), &node_record("Bob", None))
            .unwrap();
        session.commit_batch().await.unwrap();
        let new = session.owned_snapshot();

        {
            let snapshot = old.borrow();
            assert_eq!(
                snapshot.count_nodes(Some("Person")).await.unwrap(),
                1,
                "a pinned reader must not observe a later generation's count"
            );
        }
        {
            let snapshot = new.borrow();
            assert_eq!(snapshot.count_nodes(Some("Person")).await.unwrap(), 2);
        }
        assert_eq!(
            session
                .property_index_cache()
                .node_count_reconciliation_scans(),
            scans,
            "both generations must answer from their pinned exact cells"
        );
    }

    fn doc_record(embedding: Option<f32>, title: Option<&str>) -> NodeWriteRecord {
        let mut props: BTreeMap<String, Value> = BTreeMap::new();
        if let Some(seed) = embedding {
            props.insert("embedding".into(), Value::Vec(vec![seed, 1.0, 2.0]));
        }
        if let Some(title) = title {
            props.insert("title".into(), Value::Str(title.into()));
        }
        NodeWriteRecord {
            properties: props,
            schema_version: 1,
            ..Default::default()
        }
    }

    /// Model of the live graph for presence-count tests: id -> (labels, has
    /// embedding).
    type CountModel = BTreeMap<u8, (Vec<&'static str>, bool)>;

    fn model_presence(model: &CountModel, label: &str) -> (u64, u64) {
        let nodes = model
            .values()
            .filter(|(labels, _)| labels.contains(&label))
            .count() as u64;
        let present = model
            .values()
            .filter(|(labels, has)| *has && labels.contains(&label))
            .count() as u64;
        (nodes, present)
    }

    fn apply_doc(
        session: &mut WriterSession,
        model: &mut CountModel,
        id: u8,
        labels: Option<Vec<&'static str>>,
        embedded: bool,
    ) {
        match labels {
            None => {
                session.tombstone_node("Doc", sorted_node_id(id)).unwrap();
                model.remove(&id);
            }
            Some(labels) => {
                session
                    .upsert_node_with_labels(
                        labels.iter().map(|l| l.to_string()),
                        sorted_node_id(id),
                        &doc_record(embedded.then_some(id as f32), Some("t")),
                    )
                    .unwrap();
                model.insert(id, (labels, embedded));
            }
        }
    }

    async fn assert_presence(session: &WriterSession, model: &CountModel) {
        let owned = session.owned_snapshot();
        let snapshot = owned.borrow();
        let (nodes, present) = model_presence(model, "Doc");
        assert_eq!(
            snapshot
                .count_nodes_with_property("Doc", "embedding")
                .await
                .unwrap(),
            present
        );
        assert_eq!(snapshot.count_nodes(Some("Doc")).await.unwrap(), nodes);
        assert_eq!(
            snapshot
                .count_nodes_with_property("Doc", "missing")
                .await
                .unwrap(),
            0
        );
    }

    #[tokio::test]
    async fn presence_counts_stay_exact_across_commits_flushes_and_overlapping_ssts() {
        let mut session = WriterSession::open(make_store(), make_paths("ingest-presence-counts"))
            .await
            .unwrap();
        let mut model = CountModel::new();
        for id in 1..=40u8 {
            apply_doc(&mut session, &mut model, id, Some(vec!["Doc"]), id % 3 != 0);
        }
        session.commit_batch().await.unwrap();
        session.flush(Schema::empty()).await.unwrap();
        // A second, overlapping SST: updates, deletes and relabels of flushed
        // ids plus new ones.
        for id in (2..=40u8).step_by(5) {
            apply_doc(&mut session, &mut model, id, Some(vec!["Doc"]), id % 2 == 0);
        }
        apply_doc(&mut session, &mut model, 7, None, false);
        apply_doc(&mut session, &mut model, 8, Some(vec!["Archived"]), true);
        apply_doc(
            &mut session,
            &mut model,
            50,
            Some(vec!["Doc", "Archived"]),
            true,
        );
        session.commit_batch().await.unwrap();
        session.flush(Schema::empty()).await.unwrap();
        // And a memtable tail.
        apply_doc(&mut session, &mut model, 1, Some(vec!["Doc"]), false);
        apply_doc(&mut session, &mut model, 60, Some(vec!["Doc"]), true);
        session.commit_batch().await.unwrap();

        let cache = session.property_index_cache().clone();
        assert_eq!(cache.count_seeds_installed(), 0);
        assert_presence(&session, &model).await;
        let seeds = cache.count_seeds_installed();
        assert!(seeds >= 1, "the first presence count seeds the ledger");

        // Every later count is served by the ledger across commits, flushes
        // and edits that add, remove and relabel embedded nodes.
        for round in 0..4u8 {
            apply_doc(
                &mut session,
                &mut model,
                70 + round,
                Some(vec!["Doc"]),
                true,
            );
            apply_doc(
                &mut session,
                &mut model,
                2 + round,
                Some(vec!["Doc"]),
                round % 2 == 0,
            );
            apply_doc(&mut session, &mut model, 20 + round, None, false);
            apply_doc(
                &mut session,
                &mut model,
                30 + round,
                Some(vec!["Other"]),
                true,
            );
            session.commit_batch().await.unwrap();
            if round % 2 == 1 {
                session.flush(Schema::empty()).await.unwrap();
            }
            let owned = session.owned_snapshot();
            let (_, present) = model_presence(&model, "Doc");
            assert_eq!(
                owned
                    .exact_node_counts
                    .as_ref()
                    .and_then(|cell| cell.presence("Doc", "embedding")),
                Some(present),
                "round {round}: the ledger itself is exact"
            );
            assert_presence(&session, &model).await;
        }
        assert_eq!(
            cache.count_seeds_installed(),
            seeds,
            "every later count is served by the ledger"
        );
    }

    #[tokio::test]
    async fn the_presence_merge_counts_exactly_without_decoding_values() {
        let mut session = WriterSession::open(make_store(), make_paths("ingest-presence-merge"))
            .await
            .unwrap();
        let mut model = CountModel::new();
        for id in 1..=60u8 {
            apply_doc(&mut session, &mut model, id, Some(vec!["Doc"]), id % 3 != 0);
        }
        session.commit_batch().await.unwrap();
        session.flush(Schema::empty()).await.unwrap();
        // Overlapping SST: updates, a delete, a relabel and new ids.
        for id in (2..=60u8).step_by(7) {
            apply_doc(&mut session, &mut model, id, Some(vec!["Doc"]), id % 2 == 0);
        }
        apply_doc(&mut session, &mut model, 7, None, false);
        apply_doc(&mut session, &mut model, 8, Some(vec!["Archived"]), true);
        apply_doc(
            &mut session,
            &mut model,
            61,
            Some(vec!["Doc", "Archived"]),
            true,
        );
        session.commit_batch().await.unwrap();
        session.flush(Schema::empty()).await.unwrap();
        // An explicit null is not presence; then a memtable tail.
        let mut null_embedding = doc_record(None, Some("t"));
        null_embedding
            .properties
            .insert("embedding".into(), Value::Null);
        session
            .upsert_node("Doc", sorted_node_id(9), &null_embedding)
            .unwrap();
        model.insert(9, (vec!["Doc"], false));
        apply_doc(&mut session, &mut model, 1, Some(vec!["Doc"]), false);
        apply_doc(&mut session, &mut model, 62, Some(vec!["Doc"]), true);
        session.commit_batch().await.unwrap();

        let owned = session.owned_snapshot();
        let snapshot = owned.borrow();
        let (_, present) = model_presence(&model, "Doc");
        let decodes_before = crate::sst::nodes::BINARY_PROPS_DECODES.with(|n| n.get());
        let merged = snapshot
            .count_label_presence_merged("Doc", "embedding", u64::MAX)
            .await
            .unwrap();
        assert_eq!(merged, Some(present));
        // 120+ flushed rows hold an embedding; only the three memtable
        // payloads (already in memory) are decoded, never an SST cell.
        assert!(
            crate::sst::nodes::BINARY_PROPS_DECODES.with(|n| n.get()) - decodes_before <= 3,
            "presence is read from SSTs without decoding property cells"
        );
        assert_eq!(
            snapshot
                .count_label_presence_merged("Doc", "missing", u64::MAX)
                .await
                .unwrap(),
            Some(0)
        );
        // A row-group bound the SSTs cannot meet leaves the count to a
        // metered scan instead of reading them.
        let has_pageless_sst = snapshot
            .count_label_presence_merged("Doc", "embedding", 0)
            .await
            .unwrap()
            .is_none();
        let exact = snapshot
            .count_nodes_with_property("Doc", "embedding")
            .await
            .unwrap();
        assert_eq!(exact, present, "pageless SSTs: {has_pageless_sst}");
    }

    #[tokio::test]
    async fn a_presence_count_on_a_stale_snapshot_is_seeded_by_the_next_commit() {
        let mut session = WriterSession::open(make_store(), make_paths("ingest-presence-stale"))
            .await
            .unwrap();
        let mut model = CountModel::new();
        for id in 1..=10u8 {
            apply_doc(&mut session, &mut model, id, Some(vec!["Doc"]), id <= 6);
        }
        session.commit_batch().await.unwrap();
        session.flush(Schema::empty()).await.unwrap();
        let stale = session.owned_snapshot();
        apply_doc(&mut session, &mut model, 11, Some(vec!["Doc"]), true);
        session.commit_batch().await.unwrap();

        // The stale snapshot cannot seed (it would miss doc 11), so it asks
        // the writer; the writer's next commit starts the seed.
        let count = async {
            stale
                .borrow()
                .count_nodes_with_property("Doc", "embedding")
                .await
                .unwrap()
        };
        let mut next = model.clone();
        let commit = async {
            tokio::time::sleep(std::time::Duration::from_millis(50)).await;
            apply_doc(&mut session, &mut next, 12, Some(vec!["Doc"]), true);
            session.commit_batch().await.unwrap();
        };
        let (count, ()) = tokio::join!(count, commit);
        // Never older than the snapshot: 7 at the stale snapshot's
        // generation's successor, 8 once doc 12 committed.
        assert!(count == 8, "got {count}");
        assert_presence(&session, &next).await;
    }

    #[test]
    fn memory_pressure_registry_clears_local_maps_without_resetting_counters() {
        use crate::unique_index::{encode_probe_key, UniqueProbe};
        use std::collections::HashMap;

        // Use an isolated registry: invoking the process-global pressure hook
        // from a parallel unit test could legitimately evict another test's
        // performance cache while it is asserting a warm-path counter.
        let registry = WriterLocalCacheRegistry::default();
        let property = Arc::new(crate::property_index::PropertyIndexCache::new_at_generation(7));
        let unique = Arc::new(crate::unique_index::UniqueConstraintIndex::new());
        registry.register(&property, &unique);

        let node = sorted_node_id(1);
        property.insert(
            "Doc".into(),
            "key".into(),
            Arc::new(HashMap::from([("existing".into(), node)])),
        );
        property.lookup_telemetry().record_unique_lookup();
        let property_lookups = property.unique_lookup_calls();
        let property_generation = property.generation();
        property.insert_node_counts_at(
            property_generation,
            2,
            HashMap::from([("Doc".to_string(), 2)]),
        );

        let names = vec!["key".to_string()];
        let props = BTreeMap::from([("key".to_string(), Value::Str("existing".into()))]);
        unique.populate("Doc", &names, std::iter::once((node, &props)));
        let key_value = Value::Str("existing".into());
        let key = encode_probe_key(&[&key_value]).unwrap();
        assert_eq!(
            unique.probe("Doc", &names, &key, None),
            Some(UniqueProbe::Conflict(node))
        );
        let unique_scans = unique.populate_scans();
        let unique_probes = unique.probes();

        registry.clear();

        assert_eq!(property.get("Doc", "key"), None);
        assert!(
            property.generation() > property_generation,
            "eviction must advance the cache generation"
        );
        let pressure_generation = property.generation();
        assert_eq!(
            property.node_count_at(None, pressure_generation),
            Some(2),
            "pressure eviction must preserve the O(labels) exact-count cache"
        );
        assert_eq!(
            property.node_count_at(Some("Doc"), pressure_generation),
            Some(2)
        );
        property.insert_at(
            "Doc".into(),
            "key".into(),
            Arc::new(HashMap::from([("stale".into(), sorted_node_id(2))])),
            property_generation,
        );
        assert!(
            property.get_at("Doc", "key", pressure_generation).is_none(),
            "a pinned pre-pressure generation cannot repopulate an evicted map"
        );
        assert_eq!(
            property.unique_lookup_calls(),
            property_lookups,
            "diagnostic counters remain monotonic across pressure eviction"
        );
        if crate::unique_index::unique_keep_complete_max_bytes() > 0 {
            // 3.7 o-uniq: a complete map within its byte budget is kept and
            // answers (one more answered probe).
            assert_eq!(
                unique.probe("Doc", &names, &key, None),
                Some(UniqueProbe::Conflict(node)),
                "a complete map survives the pass"
            );
            assert_eq!(unique.probes(), unique_probes + 1);
        } else {
            assert_eq!(
                unique.probe("Doc", &names, &key, None),
                None,
                "the transactional map must be reconstructed on its next probe"
            );
            assert_eq!(unique.probes(), unique_probes);
        }
        assert_eq!(unique.populate_scans(), unique_scans);

        drop(property);
        drop(unique);
        registry.clear();
        assert_eq!(
            registry.len(),
            0,
            "weak registrations must not retain dead sessions"
        );
        assert_eq!(
            registry.capacity(),
            0,
            "clearing the last weak registration must release Vec capacity"
        );
    }

    #[tokio::test]
    async fn register_vector_index_commits_descriptor_and_rejects_duplicates() {
        use crate::manifest::{VectorMetric, VectorQuantization};

        let store = make_store();
        let paths = make_paths("ingest-vecidx");
        let mut session = WriterSession::open(store, paths).await.unwrap();
        assert!(
            session
                .snapshot()
                .manifest()
                .manifest
                .vector_indexes
                .is_empty(),
            "fresh namespace has no vector indexes"
        );

        let desc = VectorIndexDescriptor {
            name: "doc_emb".into(),
            label: "Doc".into(),
            property: "emb".into(),
            dim: 16,
            metric: VectorMetric::Cosine,
            r: 32,
            l_build: 64,
            alpha: 1.2,
            quantization: VectorQuantization::None,
        };
        // Metadata-only commit: no rows staged, manifest version bumps to 1.
        assert_eq!(session.pending_len(), 0);
        let v = session
            .register_vector_index(desc.clone(), false)
            .await
            .unwrap();
        assert_eq!(v, 1);
        assert_eq!(session.pending_len(), 0, "DDL stages no memtable rows");
        let snap = session.snapshot();
        let registered = &snap.manifest().manifest.vector_indexes;
        assert_eq!(registered.len(), 1);
        assert_eq!(registered[0].name, "doc_emb");
        assert_eq!(registered[0].metric, VectorMetric::Cosine);
        drop(snap);

        // Same name → rejected, version unchanged.
        let err = session
            .register_vector_index(desc.clone(), false)
            .await
            .unwrap_err();
        assert!(matches!(err, Error::Precondition(_)), "{err:?}");
        assert_eq!(session.manifest_version(), 1);

        // Same name with `IF NOT EXISTS` → idempotent no-op: Ok(current version),
        // no extra index registered.
        let v_ine = session
            .register_vector_index(desc.clone(), true)
            .await
            .unwrap();
        assert_eq!(v_ine, 1, "IF NOT EXISTS returns the current version");
        assert_eq!(session.manifest_version(), 1);
        assert_eq!(
            session.snapshot().manifest().manifest.vector_indexes.len(),
            1
        );

        // Same (label, property, metric) target under a new name → rejected.
        let dup_target = VectorIndexDescriptor {
            name: "doc_emb2".into(),
            ..desc.clone()
        };
        let err = session
            .register_vector_index(dup_target.clone(), false)
            .await
            .unwrap_err();
        assert!(matches!(err, Error::Precondition(_)), "{err:?}");
        // …but `IF NOT EXISTS` over the same target is a no-op success.
        let v_dup = session
            .register_vector_index(dup_target, true)
            .await
            .unwrap();
        assert_eq!(v_dup, 1, "IF NOT EXISTS target collision is a no-op");

        // A different metric over the same property is a distinct index.
        let other = VectorIndexDescriptor {
            name: "doc_dot".into(),
            metric: VectorMetric::Dot,
            ..desc.clone()
        };
        let v2 = session.register_vector_index(other, false).await.unwrap();
        assert_eq!(v2, 2);
        let snap = session.snapshot();
        assert_eq!(snap.manifest().manifest.vector_indexes.len(), 2);

        // int8 quantization requires cosine — a dot/int8 descriptor is rejected at
        // registration (else it would wedge every later compaction).
        let bad = VectorIndexDescriptor {
            name: "doc_i8_dot".into(),
            property: "emb2".into(),
            metric: VectorMetric::Dot,
            quantization: VectorQuantization::Int8,
            ..desc
        };
        let err = session
            .register_vector_index(bad.clone(), false)
            .await
            .unwrap_err();
        assert!(matches!(err, Error::Precondition(_)), "{err:?}");
        // int8/cosine misconfiguration is NOT suppressed by IF NOT EXISTS.
        let err = session.register_vector_index(bad, true).await.unwrap_err();
        assert!(matches!(err, Error::Precondition(_)), "{err:?}");
    }

    #[cfg(feature = "vector-index")]
    #[allow(clippy::await_holding_lock)]
    #[tokio::test]
    async fn drop_vector_index_removes_descriptor_and_vg_ssts_in_one_commit() {
        // Holds the shared policy-env lock: these assertions depend on the
        // DEFAULT incremental policy (deltas retained, no legacy markers), and
        // a concurrently running consolidation test would otherwise leak
        // force_base=true into this process.
        let _env_lock = crate::test_support::SEARCH_COMPACTION_ENV
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        use crate::manifest::{VectorMetric, VectorQuantization};

        let store = make_store();
        let paths = make_paths("ingest-drop-vecidx");
        let mut session = WriterSession::open_with_caches(
            store,
            paths,
            SessionCaches {
                sst_cache: Some(SstCache::new(8 * 1024 * 1024)),
                ..SessionCaches::none()
            },
        )
        .await
        .unwrap();

        let doc_schema = SchemaBuilder::new()
            .label(LabelDef {
                name: "Doc".into(),
                properties: vec![
                    PropertyDef::new("emb", DataType::FloatVector { dim: 4 }, true).unwrap(),
                ],
            })
            .unwrap()
            .build();
        fn emb_record(v: Vec<f32>) -> NodeWriteRecord {
            let mut props: BTreeMap<String, Value> = BTreeMap::new();
            props.insert("emb".into(), Value::Vec(v));
            NodeWriteRecord {
                properties: props,
                schema_version: 1,
                ..Default::default()
            }
        }
        let desc = VectorIndexDescriptor {
            name: "doc_emb".into(),
            label: "Doc".into(),
            property: "emb".into(),
            dim: 4,
            metric: VectorMetric::Cosine,
            r: 16,
            l_build: 32,
            alpha: 1.2,
            quantization: VectorQuantization::None,
        };
        session
            .register_vector_index(desc.clone(), false)
            .await
            .unwrap();

        // Two flushes → two L0 Nodes SSTs; the authoritative L0→L1 compaction
        // then materializes the `.vg` body for the registered descriptor.
        session
            .upsert_node(
                "Doc",
                sorted_node_id(1),
                &emb_record(vec![1.0, 0.0, 0.0, 0.0]),
            )
            .unwrap();
        session
            .upsert_node(
                "Doc",
                sorted_node_id(2),
                &emb_record(vec![0.0, 1.0, 0.0, 0.0]),
            )
            .unwrap();
        session.flush(doc_schema.clone()).await.unwrap();
        session
            .upsert_node(
                "Doc",
                sorted_node_id(3),
                &emb_record(vec![0.0, 0.0, 1.0, 0.0]),
            )
            .unwrap();
        session.flush(doc_schema.clone()).await.unwrap();
        session.compact_l0(&doc_schema).await.unwrap();
        // Native model: flush minted an Active Search-LSM generation and VG6
        // delta segments; legacy rebuild markers exist only for 2.0.6-store
        // adoption and BasePrefix consolidation, neither of which ran here.
        assert!(
            session.current.manifest.search_index_builds.is_empty(),
            "a native store must not mint legacy rebuild markers"
        );
        assert!(
            session.current.manifest.search_lsm.iter().any(|state| {
                state.kind == crate::search_lsm::SearchLsmKind::Vector
                    && state.index_name == "doc_emb"
                    && state.status == crate::search_lsm::SearchLsmStatus::Active
            }),
            "flush must register an Active vector generation"
        );
        assert!(
            session
                .current
                .manifest
                .ssts
                .iter()
                .any(|d| d.kind == SstKind::VectorGraph
                    && d.scope == "doc_emb"
                    && !crate::search_lsm::is_canonical_search_barrier_descriptor(d)),
            "flush must have written at least one VG6 delta segment body"
        );
        // The index path actually serves (fresh, and the .vg answers the KNN) —
        // not the trivially-equal flat fallback.
        let snap = session.snapshot();
        assert!(!snap.index_outrun_by_nodes("doc_emb", SstKind::VectorGraph));
        let hits = snap
            .vector_search("doc_emb", &[1.0, 0.0, 0.0, 0.0], 1, 16)
            .await
            .unwrap();
        assert_eq!(hits.len(), 1, "the .vg must answer the KNN before the drop");
        assert_eq!(hits[0].0, sorted_node_id(1));
        drop(snap);

        // A registration over the occupied (label, property, metric) slot is
        // still a duplicate at this point.
        let corrected = VectorIndexDescriptor {
            name: "doc_emb_v2".into(),
            dim: 8,
            ..desc.clone()
        };
        let err = session
            .register_vector_index(corrected.clone(), false)
            .await
            .unwrap_err();
        assert!(matches!(err, Error::Precondition(_)), "{err:?}");

        // Missing name: an error without IF EXISTS, a version-preserving no-op
        // with it.
        let err = session.drop_vector_index("nope", false).await.unwrap_err();
        assert!(matches!(err, Error::Precondition(_)), "{err:?}");
        let before = session.manifest_version();
        let v = session.drop_vector_index("nope", true).await.unwrap();
        assert_eq!(v, before, "IF EXISTS on a missing index is a no-op");

        // Drop: the descriptor AND the `.vg` SST refs disappear in ONE commit,
        // so no manifest version shows one without the other.
        let v = session.drop_vector_index("doc_emb", false).await.unwrap();
        assert_eq!(v, before + 1, "one commit removes descriptor + SST refs");
        let m = &session.current.manifest;
        assert!(m.vector_indexes.is_empty(), "descriptor removed");
        assert!(
            !m.ssts.iter().any(|d| d.kind == SstKind::VectorGraph),
            "the .vg SST refs are gone from the same manifest version"
        );
        assert!(
            !m.search_index_builds
                .iter()
                .any(|state| state.kind == SstKind::VectorGraph && state.name == "doc_emb"),
            "DROP must remove the durable build marker too"
        );
        assert!(
            !m.search_lsm.iter().any(|state| {
                state.kind == crate::search_lsm::SearchLsmKind::Vector
                    && state.index_name == "doc_emb"
            }),
            "the same commit must remove the Search-LSM generation"
        );

        // The flat scan still sees every row — dropping the index loses no data.
        let snap = session.snapshot();
        assert_eq!(snap.scan_label("Doc").await.unwrap().len(), 3);
        drop(snap);

        // Recreating the exact same name+descriptor without another write
        // must not inherit the dropped generation marker: the lone L1 node
        // body needs one authoritative maintenance rewrite to rebuild `.vg`.
        session.register_vector_index(desc, false).await.unwrap();
        assert!(
            session.compaction_basis().needs_compaction(),
            "exact DROP+CREATE must schedule a fresh graph build"
        );
        session.drop_vector_index("doc_emb", false).await.unwrap();

        // The slot is free: the corrected re-create (dim 8) is now accepted.
        session
            .register_vector_index(corrected, false)
            .await
            .unwrap();
        // Dropping it again after a drop errors without IF EXISTS.
        session
            .drop_vector_index("doc_emb_v2", false)
            .await
            .unwrap();
        let err = session
            .drop_vector_index("doc_emb_v2", false)
            .await
            .unwrap_err();
        assert!(matches!(err, Error::Precondition(_)), "{err:?}");
    }

    #[cfg(feature = "text-index")]
    #[allow(clippy::await_holding_lock)]
    #[tokio::test]
    async fn drop_text_index_removes_descriptor_and_ft_ssts_and_falls_back() {
        // Holds the shared policy-env lock: these assertions depend on the
        // DEFAULT incremental policy (deltas retained, no legacy markers), and
        // a concurrently running consolidation test would otherwise leak
        // force_base=true into this process.
        let _env_lock = crate::test_support::SEARCH_COMPACTION_ENV
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let store = make_store();
        let paths = make_paths("ingest-drop-ftidx");
        let mut session = WriterSession::open_with_caches(
            store,
            paths,
            SessionCaches {
                sst_cache: Some(SstCache::new(8 * 1024 * 1024)),
                ..SessionCaches::none()
            },
        )
        .await
        .unwrap();

        let note_schema = SchemaBuilder::new()
            .label(LabelDef {
                name: "Note".into(),
                properties: vec![PropertyDef::new("body", DataType::Utf8, true).unwrap()],
            })
            .unwrap()
            .build();
        fn body_record(text: &str) -> NodeWriteRecord {
            let mut props: BTreeMap<String, Value> = BTreeMap::new();
            props.insert("body".into(), Value::Str(text.into()));
            NodeWriteRecord {
                properties: props,
                schema_version: 1,
                ..Default::default()
            }
        }
        let text_desc =
            TextIndexDescriptor::new("note_ft".into(), "Note".into(), vec!["body".into()]);
        session
            .register_text_index(text_desc.clone(), false)
            .await
            .unwrap();

        // Two flushes → two L0 Nodes SSTs; the authoritative L0→L1 compaction
        // then materializes the `.ft` body for the registered descriptor.
        session
            .upsert_node("Note", sorted_node_id(1), &body_record("fox the cat"))
            .unwrap();
        session.flush(note_schema.clone()).await.unwrap();
        session
            .upsert_node("Note", sorted_node_id(2), &body_record("common the dog"))
            .unwrap();
        session.flush(note_schema.clone()).await.unwrap();
        session.compact_l0(&note_schema).await.unwrap();
        // Native model: flush minted an Active Search-LSM generation and FT4
        // delta segments; legacy rebuild markers exist only for 2.0.6-store
        // adoption and BasePrefix consolidation, neither of which ran here.
        assert!(
            session.current.manifest.search_index_builds.is_empty(),
            "a native store must not mint legacy rebuild markers"
        );
        assert!(
            session.current.manifest.search_lsm.iter().any(|state| {
                state.kind == crate::search_lsm::SearchLsmKind::Text
                    && state.index_name == "note_ft"
                    && state.status == crate::search_lsm::SearchLsmStatus::Active
            }),
            "flush must register an Active text generation"
        );
        assert!(
            session
                .current
                .manifest
                .ssts
                .iter()
                .any(|d| d.kind == SstKind::TextIndex
                    && d.scope == "note_ft"
                    && !crate::search_lsm::is_canonical_search_barrier_descriptor(d)),
            "flush must have written at least one FT4 delta segment body"
        );
        // The index path actually serves (`Some`, not the flat fallback).
        let snap = session.snapshot();
        let hits = snap
            .text_search(
                "note_ft",
                "Note",
                &crate::text::TextQuery::from_terms(&["fox".to_string()]),
                None,
            )
            .await
            .unwrap()
            .expect("the .ft must serve before the drop");
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].0, sorted_node_id(1));
        drop(snap);

        // Missing name: an error without IF EXISTS, a version-preserving no-op
        // with it.
        let err = session.drop_text_index("nope", false).await.unwrap_err();
        assert!(matches!(err, Error::Precondition(_)), "{err:?}");
        let before = session.manifest_version();
        let v = session.drop_text_index("nope", true).await.unwrap();
        assert_eq!(v, before, "IF EXISTS on a missing index is a no-op");

        // Drop: the descriptor AND the `.ft` SST refs disappear in ONE commit.
        let v = session.drop_text_index("note_ft", false).await.unwrap();
        assert_eq!(v, before + 1, "one commit removes descriptor + SST refs");
        let m = &session.current.manifest;
        assert!(m.text_indexes.is_empty(), "descriptor removed");
        assert!(
            !m.ssts.iter().any(|d| d.kind == SstKind::TextIndex),
            "the .ft SST refs are gone from the same manifest version"
        );
        assert!(
            !m.search_index_builds
                .iter()
                .any(|state| state.kind == SstKind::TextIndex && state.name == "note_ft"),
            "DROP must remove the durable text build marker"
        );
        assert!(
            !m.search_lsm.iter().any(|state| {
                state.kind == crate::search_lsm::SearchLsmKind::Text
                    && state.index_name == "note_ft"
            }),
            "the same commit must remove the Search-LSM generation"
        );

        // The read path reports "no index" (`None` → the caller flat-scans) and
        // the flat scan still sees the full corpus — the fallback stays correct.
        let snap = session.snapshot();
        assert!(
            snap.text_search(
                "note_ft",
                "Note",
                &crate::text::TextQuery::from_terms(&["fox".to_string()]),
                None,
            )
            .await
            .unwrap()
            .is_none(),
            "a dropped index must not serve"
        );
        assert_eq!(snap.scan_label("Note").await.unwrap().len(), 2);
        drop(snap);

        session.register_text_index(text_desc, false).await.unwrap();
        assert!(
            session.compaction_basis().needs_compaction(),
            "exact text DROP+CREATE must schedule a fresh body build"
        );
        session.drop_text_index("note_ft", false).await.unwrap();

        // The (label, properties) slot is free: a corrected re-create works.
        session
            .register_text_index(
                TextIndexDescriptor::new("note_ft_v2".into(), "Note".into(), vec!["body".into()]),
                false,
            )
            .await
            .unwrap();
        // Dropping it again after a drop errors without IF EXISTS.
        session.drop_text_index("note_ft_v2", false).await.unwrap();
        let err = session
            .drop_text_index("note_ft_v2", false)
            .await
            .unwrap_err();
        assert!(matches!(err, Error::Precondition(_)), "{err:?}");
    }

    /// Multi-bucket fixture for the prepare/install tests: `Doc` nodes with
    /// an embedding + a text body, `REFS` edges, a registered vector index
    /// and a registered text index, spread over two flushes so every bucket
    /// holds two L0 SSTs and the L0→L1 sweep is authoritative (rebuilding
    /// both the `.vg` and the `.ft`).
    #[cfg(all(feature = "vector-index", feature = "text-index"))]
    async fn seeded_multi_bucket_session(ns: &str) -> (WriterSession, Schema) {
        use crate::manifest::{VectorMetric, VectorQuantization};

        fn doc_record(emb: Vec<f32>, body: &str) -> NodeWriteRecord {
            let mut props: BTreeMap<String, Value> = BTreeMap::new();
            props.insert("emb".into(), Value::Vec(emb));
            props.insert("body".into(), Value::Str(body.into()));
            NodeWriteRecord {
                properties: props,
                schema_version: 1,
                ..Default::default()
            }
        }

        let mut session = WriterSession::open(make_store(), make_paths(ns))
            .await
            .unwrap();
        let doc_schema = SchemaBuilder::new()
            .label(LabelDef {
                name: "Doc".into(),
                properties: vec![
                    PropertyDef::new("emb", DataType::FloatVector { dim: 4 }, true).unwrap(),
                    PropertyDef::new("body", DataType::Utf8, true).unwrap(),
                ],
            })
            .unwrap()
            .edge_type(EdgeTypeDef {
                name: "REFS".into(),
                src_label: "Doc".into(),
                dst_label: "Doc".into(),
                properties: vec![],
            })
            .unwrap()
            .build();
        session
            .register_vector_index(
                VectorIndexDescriptor {
                    name: "doc_emb".into(),
                    label: "Doc".into(),
                    property: "emb".into(),
                    dim: 4,
                    metric: VectorMetric::Cosine,
                    r: 16,
                    l_build: 32,
                    alpha: 1.2,
                    quantization: VectorQuantization::None,
                },
                false,
            )
            .await
            .unwrap();
        session
            .register_text_index(
                TextIndexDescriptor::new("doc_ft".into(), "Doc".into(), vec!["body".into()]),
                false,
            )
            .await
            .unwrap();

        session
            .upsert_node(
                "Doc",
                sorted_node_id(1),
                &doc_record(vec![1.0, 0.0, 0.0, 0.0], "fox the cat"),
            )
            .unwrap();
        session
            .upsert_node(
                "Doc",
                sorted_node_id(2),
                &doc_record(vec![0.0, 1.0, 0.0, 0.0], "common the dog"),
            )
            .unwrap();
        session
            .upsert_edge("REFS", sorted_node_id(1), sorted_node_id(2), &edge_record())
            .unwrap();
        session.flush(doc_schema.clone()).await.unwrap();
        session
            .upsert_node(
                "Doc",
                sorted_node_id(3),
                &doc_record(vec![0.0, 0.0, 1.0, 0.0], "common the bird"),
            )
            .unwrap();
        session
            .upsert_edge("REFS", sorted_node_id(2), sorted_node_id(3), &edge_record())
            .unwrap();
        session.flush(doc_schema.clone()).await.unwrap();
        (session, doc_schema)
    }

    /// The prepare/install round-trip must be indistinguishable from the
    /// single-call `compact_l0` on a multi-bucket fixture (nodes + fwd/inv
    /// edges + authoritative `.vg`/`.ft` rebuilds): same outcome counters,
    /// same manifest version, same structural SST contents, same reads.
    #[cfg(all(feature = "vector-index", feature = "text-index"))]
    // Env-guard held across awaits by design: both compactions below OBSERVE
    // the process-global Search-LSM policy env and must see the same value.
    #[allow(clippy::await_holding_lock)]
    #[tokio::test]
    async fn prepared_compaction_round_trip_matches_compact_l0() {
        let _env_lock = crate::test_support::SEARCH_COMPACTION_ENV
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let (mut legacy, schema) = seeded_multi_bucket_session("ingest-prep-rt-legacy").await;
        let (mut split, _) = seeded_multi_bucket_session("ingest-prep-rt-split").await;

        let legacy_out = legacy.compact_l0(&schema).await.unwrap();

        let basis = split.compaction_basis();
        assert!(
            basis.needs_compaction(),
            "two L0s per bucket must plan a merge"
        );
        let prepared = basis.prepare(&schema).await.unwrap();
        assert!(!prepared.is_noop());
        let split_out = split.install_prepared_compaction(prepared).await.unwrap();

        // Same outcome counters and manifest version…
        assert_eq!(
            split_out.source_ssts_removed,
            legacy_out.source_ssts_removed
        );
        assert_eq!(split_out.new_ssts_written, legacy_out.new_ssts_written);
        assert_eq!(
            split_out.bloom_sidecars_written,
            legacy_out.bloom_sidecars_written
        );
        assert_eq!(
            split_out.committed.manifest.version,
            legacy_out.committed.manifest.version
        );

        // …and the same manifest shape. Ids and timestamps are freshly
        // minted per run, so compare the structural content per SST.
        fn shape(m: &Manifest) -> Vec<(&'static str, String, u32, u64, u64)> {
            let mut v: Vec<_> = m
                .ssts
                .iter()
                .map(|d| {
                    (
                        d.kind.path_tag(),
                        d.scope.clone(),
                        d.level.as_u32(),
                        d.row_count,
                        d.max_lsn,
                    )
                })
                .collect();
            v.sort();
            v
        }
        assert_eq!(
            shape(&split_out.committed.manifest),
            shape(&legacy_out.committed.manifest)
        );
        for kind in [SstKind::VectorGraph, SstKind::TextIndex] {
            assert!(
                split_out
                    .committed
                    .manifest
                    .ssts
                    .iter()
                    .any(|d| d.kind == kind),
                "the authoritative rebuild must produce a {kind:?} SST"
            );
        }

        // Reads through the split-committed manifest: point lookup, KNN via
        // the fresh `.vg`, BM25 via the fresh `.ft`.
        let snap = split.snapshot();
        assert!(!snap.index_outrun_by_nodes("doc_emb", SstKind::VectorGraph));
        let v = snap
            .lookup_node("Doc", sorted_node_id(3))
            .await
            .unwrap()
            .unwrap();
        assert_eq!(
            v.properties.get("body"),
            Some(&Value::Str("common the bird".into()))
        );
        let hits = snap
            .vector_search("doc_emb", &[1.0, 0.0, 0.0, 0.0], 1, 16)
            .await
            .unwrap();
        assert_eq!(hits[0].0, sorted_node_id(1));
        let ft = snap
            .text_search(
                "doc_ft",
                "Doc",
                &crate::text::TextQuery::from_terms(&["fox".to_string()]),
                None,
            )
            .await
            .unwrap()
            .expect("the rebuilt .ft must serve");
        assert_eq!(ft[0].0, sorted_node_id(1));
        let outs = snap.out_edges("REFS", sorted_node_id(2)).await.unwrap();
        assert_eq!(outs.edges.len(), 1);
        assert_eq!(outs.edges[0].dst, sorted_node_id(3));
    }

    /// Interleaved write: a prepare taken at version N must install cleanly
    /// after a committed write batch (N+1) and a flush (N+2) advanced the
    /// manifest — the flushed L0 survives alongside the compaction outputs,
    /// the merged inputs are gone, reads stay correct, and the freshness
    /// gate routes index reads to the flat scan because the newer L0 outran
    /// the just-installed `.ft`.
    #[cfg(all(feature = "vector-index", feature = "text-index"))]
    #[allow(clippy::await_holding_lock)]
    #[tokio::test]
    async fn install_after_interleaved_write_and_flush_keeps_l0_and_outputs() {
        // Holds the shared policy-env lock: these assertions depend on the
        // DEFAULT incremental policy (deltas retained, no legacy markers), and
        // a concurrently running consolidation test would otherwise leak
        // force_base=true into this process.
        let _env_lock = crate::test_support::SEARCH_COMPACTION_ENV
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        fn body_record(body: &str) -> NodeWriteRecord {
            let mut props: BTreeMap<String, Value> = BTreeMap::new();
            props.insert("body".into(), Value::Str(body.into()));
            NodeWriteRecord {
                properties: props,
                schema_version: 1,
                ..Default::default()
            }
        }

        let (mut session, schema) = seeded_multi_bucket_session("ingest-prep-interleave").await;
        let base_version = session.manifest_version();
        // Only the structural kinds are merge inputs. Native FT4/VG6 delta
        // segments and the `.slb` barrier are Search-LSM state: the default
        // incremental policy correctly retains them across an L0→L1 node
        // merge, so expecting their removal pins the 2.0.6 rebuild model.
        let inputs: Vec<Uuid> = session
            .current
            .manifest
            .ssts
            .iter()
            .filter(|d| {
                matches!(
                    d.kind,
                    SstKind::Nodes | SstKind::EdgesFwd | SstKind::EdgesInv
                )
            })
            .map(|d| d.id)
            .collect();

        // Prepare from the basis at version N, then let the writer advance…
        let basis = session.compaction_basis();
        let prepared = basis.prepare(&schema).await.unwrap();
        assert!(!prepared.is_noop());
        assert_eq!(prepared.base_version(), base_version);

        // …a committed write batch (N+1)…
        session
            .upsert_node("Doc", sorted_node_id(8), &body_record("common the lizard"))
            .unwrap();
        session.commit_batch().await.unwrap();
        assert_eq!(session.manifest_version(), base_version + 1);

        // …and a flush (N+2) that drains it into a NEW L0 in the same
        // node bucket.
        session.flush(schema.clone()).await.unwrap();
        assert_eq!(session.manifest_version(), base_version + 2);
        // The compat barrier legitimately rotates ids when install rebases
        // coverage, so it is excluded; everything else interleaved — the new
        // Nodes L0 and its VG6/FT4 deltas — must survive the install.
        let interleaved_l0: Vec<Uuid> = session
            .current
            .manifest
            .ssts
            .iter()
            .filter(|d| {
                d.level == SstLevel::L0
                    && !inputs.contains(&d.id)
                    && !crate::search_lsm::is_canonical_search_barrier_descriptor(d)
            })
            .map(|d| d.id)
            .collect();
        assert!(
            !interleaved_l0.is_empty(),
            "the interleaved flush must add an L0"
        );

        // Install folds into the CURRENT manifest (N+2), not the basis.
        let outcome = session.install_prepared_compaction(prepared).await.unwrap();
        assert_eq!(outcome.committed.manifest.version, base_version + 3);
        let m = &outcome.committed.manifest;
        for id in &inputs {
            assert!(
                !m.ssts.iter().any(|d| d.id == *id),
                "merged input {id} must be removed"
            );
        }
        for id in &interleaved_l0 {
            assert!(
                m.ssts.iter().any(|d| d.id == *id),
                "the interleaved L0 {id} must survive the install"
            );
        }
        assert!(
            m.ssts
                .iter()
                .any(|d| d.kind == SstKind::Nodes && d.level == SstLevel(1)),
            "the merged L1 nodes SST must be installed"
        );
        assert!(
            m.ssts
                .iter()
                .any(|d| d.kind == SstKind::TextIndex && d.scope == "doc_ft"),
            "the prepared .ft output must be installed"
        );

        // Reads stay correct across compacted rows AND the interleaved L0…
        let snap = session.snapshot();
        for (id, body) in [(1u8, "fox the cat"), (8u8, "common the lizard")] {
            let v = snap
                .lookup_node("Doc", sorted_node_id(id))
                .await
                .unwrap()
                .unwrap();
            assert_eq!(v.properties.get("body"), Some(&Value::Str(body.into())));
        }
        // …and the 2.0.6 post-install freshness gap no longer exists: the
        // interleaved flush wrote its own FT4/VG6 delta, so coverage stays
        // exact through the install and the index must SERVE node 8 rather
        // than fall back to a flat scan. That gap's elimination is the core
        // design goal of the incremental Search-LSM.
        assert!(!snap.index_outrun_by_nodes("doc_ft", SstKind::TextIndex));
        assert!(!snap.index_outrun_by_nodes("doc_emb", SstKind::VectorGraph));
        let got = snap
            .text_search(
                "doc_ft",
                "Doc",
                &crate::text::TextQuery::from_terms(&["lizard".to_string()]),
                None,
            )
            .await
            .unwrap()
            .expect("exact delta coverage must serve after install");
        assert_eq!(got[0].0, sorted_node_id(8));
        let got = snap
            .text_search(
                "doc_ft",
                "Doc",
                &crate::text::TextQuery::from_terms(&["fox".to_string()]),
                None,
            )
            .await
            .unwrap()
            .expect("the rebased generation must keep serving pre-compaction rows");
        assert_eq!(got[0].0, sorted_node_id(1));
    }

    #[tokio::test]
    async fn install_after_interleaved_data_commit_and_flush_preserves_new_l0() {
        let mut session =
            seeded_two_l0_person_session("ingest-prep-interleave-data-universal").await;
        let basis = session.compaction_basis();
        let compact_schema = basis.schema().clone();
        let prepared = basis.prepare(&compact_schema).await.unwrap();
        let base_version = prepared.base_version();
        let prepared_inputs: Vec<Uuid> =
            session.current.manifest.ssts.iter().map(|d| d.id).collect();

        session
            .upsert_node("Person", sorted_node_id(3), &node_record("Carol", Some(50)))
            .unwrap();
        session.commit_batch().await.unwrap();
        session.flush(compact_schema).await.unwrap();
        assert_eq!(session.manifest_version(), base_version + 2);
        let interleaved_l0: Vec<Uuid> = session
            .current
            .manifest
            .ssts
            .iter()
            .filter(|d| d.level == SstLevel::L0 && !prepared_inputs.contains(&d.id))
            .map(|d| d.id)
            .collect();
        assert_eq!(
            interleaved_l0.len(),
            1,
            "the data flush must add one L0 outside the prepare basis"
        );

        let outcome = session.install_prepared_compaction(prepared).await.unwrap();
        assert_eq!(outcome.committed.manifest.version, base_version + 3);
        for id in prepared_inputs {
            assert!(!outcome.committed.manifest.ssts.iter().any(|d| d.id == id));
        }
        assert!(outcome
            .committed
            .manifest
            .ssts
            .iter()
            .any(|d| interleaved_l0.contains(&d.id)));
        for id in [sorted_node_id(1), sorted_node_id(2), sorted_node_id(3)] {
            assert!(session
                .snapshot()
                .lookup_node("Person", id)
                .await
                .unwrap()
                .is_some());
        }
    }

    #[tokio::test]
    async fn prepared_compaction_rejects_concurrent_schema_ddl() {
        let mut session = seeded_two_l0_person_session("ingest-prep-schema-drift").await;
        let basis = session.compaction_basis();
        let compact_schema = basis.schema().clone();
        let prepared = basis.prepare(&compact_schema).await.unwrap();

        session
            .create_property_index("Person", "name")
            .await
            .unwrap();
        let ddl_manifest = session.current.manifest.clone();
        let err = session
            .install_prepared_compaction(prepared)
            .await
            .unwrap_err();

        assert!(matches!(err, Error::Precondition(_)), "{err:?}");
        assert!(err.to_string().contains("schema changed"), "{err}");
        assert_eq!(
            session.current.manifest, ddl_manifest,
            "rejected install must leave the DDL manifest untouched"
        );
        assert_eq!(
            session
                .manifest_store
                .load_current()
                .await
                .unwrap()
                .manifest,
            ddl_manifest,
            "rejected install must not commit a durable manifest"
        );
    }

    #[tokio::test]
    async fn prepared_compaction_survives_concurrent_search_index_ddl() {
        use crate::manifest::{VectorMetric, VectorQuantization};

        // A Nodes merge does not carry search indexes: a vector or full-text
        // index registered while it was prepared must neither abandon it nor
        // be lost by its install. (Up to 3.4.1 any catalog change abandoned
        // every prepared compaction of the namespace.)
        let mut session = seeded_two_l0_person_session("ingest-prep-search-ddl-drift").await;
        let basis = session.compaction_basis();
        let compact_schema = basis.schema().clone();
        let prepared = basis.prepare(&compact_schema).await.unwrap();
        assert!(!prepared.is_noop());

        session
            .register_vector_index(
                VectorIndexDescriptor {
                    name: "person_vec".into(),
                    label: "Person".into(),
                    property: "embedding".into(),
                    dim: 4,
                    metric: VectorMetric::Cosine,
                    r: 16,
                    l_build: 32,
                    alpha: 1.2,
                    quantization: VectorQuantization::None,
                },
                false,
            )
            .await
            .unwrap();
        session
            .register_text_index(
                TextIndexDescriptor::new("person_ft".into(), "Person".into(), vec!["name".into()]),
                false,
            )
            .await
            .unwrap();
        let ddl_manifest = session.current.manifest.clone();
        session
            .install_prepared_compaction(prepared)
            .await
            .expect("an unrelated search index DDL does not abandon a Nodes merge");

        let installed = session.current.manifest.clone();
        assert!(installed.version > ddl_manifest.version);
        assert_eq!(installed.vector_indexes, ddl_manifest.vector_indexes);
        assert_eq!(installed.text_indexes, ddl_manifest.text_indexes);
        assert_eq!(installed.schema, ddl_manifest.schema);
        crate::search_lsm::validate_search_lsm(&installed).unwrap();
        assert_eq!(
            session
                .manifest_store
                .load_current()
                .await
                .unwrap()
                .manifest,
            installed
        );
    }

    #[tokio::test]
    async fn upsert_then_commit_makes_data_visible_via_snapshot() {
        let store = make_store();
        let paths = make_paths("ingest-upsert");
        let mut session = WriterSession::open(store, paths).await.unwrap();

        let alice = sorted_node_id(1);
        let lsn = session
            .upsert_node("Person", alice, &node_record("Alice", Some(30)))
            .unwrap();
        assert_eq!(lsn, 1);
        assert_eq!(session.pending_len(), 1);

        // Snapshot BEFORE commit: not visible (the queued record lives
        // only inside pending, not in the memtable).
        let pre = session.snapshot();
        assert!(pre.lookup_node("Person", alice).await.unwrap().is_none());
        drop(pre);

        let outcome = session.commit_batch().await.unwrap();
        match outcome {
            CommitOutcome::Committed {
                wal_seq,
                last_lsn,
                records,
                manifest_version,
            } => {
                assert_eq!(wal_seq, 1);
                assert_eq!(last_lsn, 1);
                assert_eq!(records, 1);
                assert_eq!(manifest_version, 1);
            }
            other => panic!("expected Committed, got {other:?}"),
        }

        let post = session.snapshot();
        let view = post.lookup_node("Person", alice).await.unwrap().unwrap();
        assert_eq!(view.lsn, 1);
        assert_eq!(
            view.properties.get("name"),
            Some(&Value::Str("Alice".into()))
        );
    }

    #[tokio::test]
    async fn overlay_snapshot_sees_staged_batch_but_plain_snapshot_does_not() {
        // RFC-026 read-your-own-writes at the storage layer: a writer's
        // staged-but-uncommitted batch is visible through `overlay_snapshot`
        // (a staged upsert appears, a staged tombstone hides a committed
        // row) while `snapshot` keeps showing only committed state.
        let store = make_store();
        let paths = make_paths("ingest-overlay");
        let mut session = WriterSession::open(store, paths).await.unwrap();

        // Commit Alice so there is committed state to overlay on top of.
        let alice = sorted_node_id(1);
        session
            .upsert_node("Person", alice, &node_record("Alice", Some(30)))
            .unwrap();
        session.commit_batch().await.unwrap();

        // Stage Bob (create) and a tombstone of Alice (delete), no commit.
        let bob = sorted_node_id(2);
        session
            .upsert_node("Person", bob, &node_record("Bob", Some(40)))
            .unwrap();
        // A second write to the same key remains two WAL mutations but one
        // highest-LSN overlay entry.
        session
            .upsert_node("Person", bob, &node_record("Bob", Some(41)))
            .unwrap();
        session.tombstone_node("Person", alice).unwrap();
        assert_eq!(session.pending_len(), 3);
        assert_eq!(session.staged_memtable_len(), 2);

        // Plain snapshot: committed only — Alice visible, Bob not.
        let committed = session.snapshot();
        assert!(committed
            .lookup_node("Person", alice)
            .await
            .unwrap()
            .is_some());
        assert!(committed
            .lookup_node("Person", bob)
            .await
            .unwrap()
            .is_none());
        assert_eq!(committed.scan_label("Person").await.unwrap().len(), 1);
        drop(committed);

        // Overlay snapshot: Bob is visible; Alice is hidden by the staged
        // tombstone; the label scan reflects exactly the staged batch.
        let overlay = session.overlay_snapshot();
        let staged_bob = overlay.lookup_node("Person", bob).await.unwrap().unwrap();
        assert_eq!(staged_bob.properties.get("age"), Some(&Value::I64(41)));
        assert!(overlay
            .lookup_node("Person", alice)
            .await
            .unwrap()
            .is_none());
        let scanned = overlay.scan_label("Person").await.unwrap();
        assert_eq!(scanned.len(), 1);
        assert_eq!(scanned[0].id, bob);
        drop(overlay);

        // Nothing staged: overlay_snapshot collapses to the committed view.
        session.discard_batch();
        assert_eq!(session.staged_memtable_len(), 0);
        let after = session.overlay_snapshot();
        assert!(after.lookup_node("Person", alice).await.unwrap().is_some());
        assert!(after.lookup_node("Person", bob).await.unwrap().is_none());
    }

    #[tokio::test]
    async fn flushed_edge_to_missing_endpoint_is_accepted_and_resolves_lazily() {
        // Load-bearing invariant for multi-window / multi-shard bulk loads
        // (RFC-023): an edge may reference an endpoint node not present in the
        // same batch — or anywhere yet. It must be accepted, survive flush,
        // and resolve lazily (None) at query time, never be rejected. A future
        // referential-integrity feature must not silently break this.
        let store = make_store();
        let paths = make_paths("ingest-dangling-edge");
        let mut session = WriterSession::open(store, paths).await.unwrap();

        let alice = sorted_node_id(1);
        let ghost = sorted_node_id(99); // never upserted as a node
        session
            .upsert_node("Person", alice, &node_record("Alice", Some(30)))
            .unwrap();
        // Edge to a non-existent endpoint — must be accepted, not rejected.
        session
            .upsert_edge("KNOWS", alice, ghost, &edge_record())
            .unwrap();
        let _ = session.commit_batch().await.unwrap();
        let outcome = session.flush(schema()).await.unwrap();
        assert!(outcome.committed.manifest.wal_segments.is_empty());

        let snap = session.snapshot();
        // The edge exists and points at the ghost endpoint…
        let out = snap.out_edges("KNOWS", alice).await.unwrap();
        assert_eq!(out.edges.len(), 1);
        assert_eq!(out.edges[0].dst, ghost);
        // …but the endpoint node itself does not resolve.
        assert!(snap.lookup_node("Person", ghost).await.unwrap().is_none());
    }

    #[tokio::test]
    async fn empty_commit_batch_is_noop() {
        let store = make_store();
        let paths = make_paths("ingest-empty");
        let mut session = WriterSession::open(store, paths).await.unwrap();
        let out = session.commit_batch().await.unwrap();
        assert_eq!(out, CommitOutcome::Empty);
        assert_eq!(session.manifest_version(), 0);
    }

    // Regression: a node committed via `commit_batch` (no flush) must be
    // visible to `lookup_node_by_property` even after the cross-snapshot
    // property index has been warmed for that (label, property) pair.
    // Before the fix `commit_batch` did not reset the cache, so a warmed
    // value→NodeId map (frozen on an older snapshot) hid the just-committed
    // record and the lookup returned `None` (read-after-write bug).
    #[tokio::test]
    async fn commit_batch_resets_property_index_for_read_after_write() {
        let store = make_store();
        let paths = make_paths("ingest-ryow-prop-index");
        let mut session = WriterSession::open(store, paths).await.unwrap();

        // Commit Alice.
        let alice = sorted_node_id(1);
        session
            .upsert_node("Person", alice, &node_record("Alice", Some(30)))
            .unwrap();
        let _ = session.commit_batch().await.unwrap();

        // Warm the property-index cache with a miss on a not-yet-existing
        // value, freezing the (Person, name) -> {Alice} map.
        {
            let snap = session.snapshot();
            let miss = snap
                .lookup_node_by_property("Person", "name", "Bob")
                .await
                .unwrap();
            assert!(miss.is_none(), "Bob does not exist yet");
        }

        // Commit Bob via the normal write path (no flush).
        let bob = sorted_node_id(2);
        session
            .upsert_node("Person", bob, &node_record("Bob", Some(40)))
            .unwrap();
        let _ = session.commit_batch().await.unwrap();
        assert!(
            session
                .property_index_cache()
                .get("Person", "name")
                .is_none(),
            "a node commit must invalidate the stale property map before publication"
        );

        // Bob must now be visible BOTH to scan and to property lookup.
        let snap = session.snapshot();
        let scanned = snap.scan_label("Person").await.unwrap();
        assert!(
            scanned.iter().any(|v| v.id == bob),
            "Bob must be visible to scan_label after commit"
        );
        let found = snap
            .lookup_node_by_property("Person", "name", "Bob")
            .await
            .unwrap();
        assert!(
            found.is_some(),
            "Bob committed via commit_batch must be visible to \
             lookup_node_by_property (property index cache reset on commit)"
        );
    }

    #[tokio::test]
    async fn edge_only_commit_keeps_property_index_cache_hot() {
        let store = make_store();
        let paths = make_paths("ingest-edge-commit-prop-index");
        let mut session = WriterSession::open(store, paths).await.unwrap();

        let alice = sorted_node_id(1);
        session
            .upsert_node("Person", alice, &node_record("Alice", Some(30)))
            .unwrap();
        session.commit_batch().await.unwrap();

        // With no node SSTs this miss takes the legacy scan path and leaves a
        // concrete cross-snapshot property map in the writer cache.
        assert!(session
            .snapshot()
            .lookup_node_by_property("Person", "name", "missing")
            .await
            .unwrap()
            .is_none());
        let before = session
            .property_index_cache()
            .get("Person", "name")
            .expect("lookup should populate the property cache");

        session
            .upsert_edge("KNOWS", alice, sorted_node_id(2), &edge_record())
            .unwrap();
        session.commit_batch().await.unwrap();

        let after = session
            .property_index_cache()
            .get("Person", "name")
            .expect("an edge-only commit cannot stale a node property map");
        assert!(
            Arc::ptr_eq(&before, &after),
            "edge-only commit should preserve the exact cached map"
        );
    }

    #[tokio::test]
    async fn batch_unique_lookup_preserves_order_duplicates_misses_and_confirms_stale_claimants() {
        let store = make_store();
        let paths = make_paths("ingest-batch-unique-sidecar");
        let mut session = WriterSession::open_with_caches(
            store,
            paths,
            SessionCaches {
                sst_cache: Some(SstCache::new(8 * 1024 * 1024)),
                ..SessionCaches::none()
            },
        )
        .await
        .unwrap();

        let alice = sorted_node_id(1);
        let bob = sorted_node_id(2);
        let charlie = sorted_node_id(3);
        session
            .upsert_node("Person", alice, &node_record("Alice", Some(30)))
            .unwrap();
        session
            .upsert_node("Person", bob, &node_record("Bob", Some(40)))
            .unwrap();
        session.flush(unique_name_schema()).await.unwrap();

        assert!(session
            .snapshot()
            .manifest()
            .manifest
            .ssts
            .iter()
            .any(|sst| {
                sst.unique_property_indices
                    .iter()
                    .any(|sidecar| sidecar.property == "name")
                    || sst
                        .equality_property_indices
                        .iter()
                        .any(|sidecar| sidecar.property == "name")
            }));

        // The immutable sidecar still claims Bob. The newer memtable renames
        // that same node and adds Charlie, so the batch path must collect both
        // tiers once and confirm current node views in one vectorised read.
        session
            .upsert_node("Person", bob, &node_record("Robert", Some(41)))
            .unwrap();
        session
            .upsert_node("Person", charlie, &node_record("Charlie", Some(25)))
            .unwrap();
        session.commit_batch().await.unwrap();

        let values = vec![
            "Robert".to_string(),
            "missing".to_string(),
            "Alice".to_string(),
            "Robert".to_string(),
            "Bob".to_string(),
            "Charlie".to_string(),
        ];
        let lookup_calls = session.property_index_cache().unique_lookup_calls();
        let claimant_scans = session.property_index_cache().memtable_population_scans();
        let found = session
            .snapshot()
            .batch_lookup_nodes_by_property("Person", "name", &values)
            .await
            .unwrap();
        let ids: Vec<Option<NodeId>> = found
            .iter()
            .map(|view| view.as_ref().map(|view| view.id))
            .collect();
        assert_eq!(
            ids,
            vec![Some(bob), None, Some(alice), Some(bob), None, Some(charlie),]
        );
        assert_eq!(
            session.property_index_cache().unique_lookup_calls() - lookup_calls,
            1,
            "one batch must be one storage-level unique lookup"
        );
        assert_eq!(
            session.property_index_cache().memtable_population_scans() - claimant_scans,
            1,
            "the committed memtable claimant map must be built once per generation"
        );

        let scans_after_first = session.property_index_cache().memtable_population_scans();
        let again = session
            .snapshot()
            .batch_lookup_nodes_by_property("Person", "name", &values)
            .await
            .unwrap();
        assert_eq!(
            again
                .iter()
                .map(|view| view.as_ref().map(|view| view.id))
                .collect::<Vec<_>>(),
            ids
        );
        assert_eq!(
            session.property_index_cache().memtable_population_scans(),
            scans_after_first,
            "a second batch must reuse the claimant map"
        );
    }

    /// A memtable claimant map grows with the buffered rows. Its build now
    /// charges the map to the statement's memory budget as it goes, so a
    /// budget that cannot take it stops the build mid-way with
    /// `MemoryLimit` (everything it charged released), instead of the map
    /// growing where no budget sees it. With
    /// `NAMIDB_CLAIMANT_BUILD_CHARGE=0` the same budget never hears of it.
    #[tokio::test]
    async fn a_claimant_map_build_is_charged_to_the_statement_and_stopped_by_it() {
        struct Budget {
            limit: usize,
            held: std::sync::atomic::AtomicUsize,
            peak: std::sync::atomic::AtomicUsize,
        }
        impl crate::cancel::MemoryHook for Budget {
            fn retain(&self, bytes: usize) -> bool {
                let held = self
                    .held
                    .fetch_add(bytes, std::sync::atomic::Ordering::SeqCst)
                    + bytes;
                self.peak
                    .fetch_max(held, std::sync::atomic::Ordering::SeqCst);
                held <= self.limit
            }
            fn probe(&self) -> bool {
                true
            }
            fn release(&self, bytes: usize) {
                self.held
                    .fetch_sub(bytes, std::sync::atomic::Ordering::SeqCst);
            }
        }
        let budget = |limit| {
            Arc::new(Budget {
                limit,
                held: Default::default(),
                peak: Default::default(),
            })
        };
        async fn lookup(session: &WriterSession, hook: Arc<Budget>) -> Result<Vec<Option<NodeId>>> {
            let snapshot = session.snapshot();
            let values = vec!["p7".to_string(), "missing".to_string()];
            crate::cancel::with_memory_hook(
                Some(hook as Arc<dyn crate::cancel::MemoryHook>),
                async {
                    snapshot
                        .batch_lookup_nodes_by_property("Person", "name", &values)
                        .await
                        .map(|views| {
                            views
                                .iter()
                                .map(|view| view.as_ref().map(|view| view.id))
                                .collect::<Vec<_>>()
                        })
                },
            )
            .await
        }
        let open = |name: &'static str| async move {
            let mut session = WriterSession::open_with_caches(
                make_store(),
                make_paths(name),
                SessionCaches {
                    sst_cache: Some(SstCache::new(8 * 1024 * 1024)),
                    ..SessionCaches::none()
                },
            )
            .await
            .unwrap();
            session
                .upsert_node("Person", sorted_node_id(1), &node_record("Alice", Some(30)))
                .unwrap();
            session.flush(unique_name_schema()).await.unwrap();
            for i in 0..20_000u128 {
                let id = NodeId::from_uuid(Uuid::from_u128(1_000_000 + i));
                session
                    .upsert_node("Person", id, &node_record(&format!("p{i}"), Some(1)))
                    .unwrap();
            }
            session.commit_batch().await.unwrap();
            session
        };
        let expected = vec![Some(NodeId::from_uuid(Uuid::from_u128(1_000_007))), None];
        let entry = crate::property_index::CLAIMANT_ENTRY_BYTES;

        crate::property_index::set_claimant_build_charge_for_tests(Some(true));
        // A budget far smaller than the map: the build stops mid-way.
        let session = open("ingest-claimant-charge-stop").await;
        let (stops, _) = crate::property_index::claimant_build_stats();
        let small = budget(entry * 2_000);
        let refused = lookup(&session, Arc::clone(&small)).await;
        assert!(
            matches!(refused, Err(Error::MemoryLimit)),
            "the budget stopped the build: {refused:?}"
        );
        assert!(crate::property_index::claimant_build_stats().0 > stops);
        assert_eq!(
            small.held.load(std::sync::atomic::Ordering::SeqCst),
            0,
            "a stopped build releases what it charged"
        );
        assert!(
            small.peak.load(std::sync::atomic::Ordering::SeqCst) < entry * 4_000,
            "it stopped close to the limit, not after the whole map"
        );
        // A budget that holds the map: it is charged while it is built and
        // released when the finished map goes to the shared cache.
        let large = budget(usize::MAX / 2);
        assert_eq!(
            lookup(&session, Arc::clone(&large)).await.unwrap(),
            expected
        );
        assert!(
            large.peak.load(std::sync::atomic::Ordering::SeqCst) >= entry * 15_000,
            "the buffered rows' entries were charged"
        );
        assert!(
            large.held.load(std::sync::atomic::Ordering::SeqCst) < entry * 100,
            "only the answer's rows stay charged, not the map"
        );

        // NAMIDB_CLAIMANT_BUILD_CHARGE=0: the small budget never hears of it.
        crate::property_index::set_claimant_build_charge_for_tests(Some(false));
        let session = open("ingest-claimant-charge-off").await;
        let small = budget(entry * 2_000);
        let answered = lookup(&session, Arc::clone(&small)).await;
        crate::property_index::set_claimant_build_charge_for_tests(None);
        assert_eq!(answered.unwrap(), expected);
        assert!(small.peak.load(std::sync::atomic::Ordering::SeqCst) < entry * 2_000);
    }

    /// Rows a flush takes out of the live memtable stay resident while a
    /// fork that started before still reads them: they count in
    /// `flush_rows_in_flight_bytes` until the last such fork ends. An
    /// off-lock flush is not counted between its cut and its install (the
    /// rows are still in the live memtable, which `memtable_bytes` shows),
    /// and rows no fork holds are not counted at all.
    #[tokio::test]
    async fn rows_a_flush_releases_count_until_the_forks_holding_them_end() {
        use std::sync::atomic::Ordering::Relaxed;
        let mut session = WriterSession::open(make_store(), make_paths("ingest-flush-pinned"))
            .await
            .unwrap();
        let fill = |session: &mut WriterSession, base: u128| {
            for i in 0..500u128 {
                let id = NodeId::from_uuid(Uuid::from_u128(base + i));
                session
                    .upsert_node("Person", id, &node_record(&format!("p{base}-{i}"), Some(1)))
                    .unwrap();
            }
        };
        fill(&mut session, 1_000);
        session.commit_batch().await.unwrap();
        let rows = session.memtable_bytes();
        assert!(rows > 0);

        // A fork holds the current version while an off-lock flush runs.
        let fork = session.memtable_pin();
        let flush = session.begin_background_flush().await.unwrap().unwrap();
        let built = flush.build().await.unwrap();
        assert_eq!(fork.retired.load(Relaxed), 0, "not counted before install");
        assert_eq!(session.memtable_bytes(), rows, "still live until install");
        assert!(matches!(
            session.install_background_flush(built).await.unwrap(),
            BackgroundFlushInstall::Installed(_)
        ));
        assert_eq!(session.memtable_bytes(), 0);
        assert_eq!(
            fork.retired.load(Relaxed),
            rows,
            "the fork still holds them"
        );
        assert!(flush_rows_in_flight_bytes() >= rows);
        assert!(
            !Arc::ptr_eq(&fork, &session.memtable_pin()),
            "later forks get a fresh version"
        );
        let held = flush_rows_in_flight_bytes();
        drop(fork);
        assert!(
            flush_rows_in_flight_bytes() <= held - rows,
            "released when the fork ends"
        );

        // No fork: an installed flush counts nothing.
        fill(&mut session, 5_000);
        session.commit_batch().await.unwrap();
        let unpinned = session.memtable_pin();
        drop(unpinned);
        let flush = session.begin_background_flush().await.unwrap().unwrap();
        let built = flush.build().await.unwrap();
        session.install_background_flush(built).await.unwrap();
        assert_eq!(session.memtable_pin.retired.load(Relaxed), 0);

        // A flush under the writer lock empties the live memtable at once:
        // a fork that started before holds the rows after it too.
        fill(&mut session, 9_000);
        session.commit_batch().await.unwrap();
        let rows = session.memtable_bytes();
        let fork = session.memtable_pin();
        session.flush(unique_name_schema()).await.unwrap();
        assert_eq!(fork.retired.load(Relaxed), rows);
    }

    /// Batched writers pinned to the same committed memtable used to build
    /// one claimant map each at the same moment: 16 copies of a map over
    /// every buffered node row, which is what filled a 2 GiB process during
    /// a batched CREATE probe. The build now runs once per committed
    /// memtable and the others take its result.
    #[test]
    fn concurrent_lookups_on_one_memtable_build_its_claimant_map_once() {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let mut session = rt
            .block_on(WriterSession::open_with_caches(
                make_store(),
                make_paths("ingest-claimant-single-flight"),
                SessionCaches {
                    sst_cache: Some(SstCache::new(8 * 1024 * 1024)),
                    ..SessionCaches::none()
                },
            ))
            .unwrap();
        let alice = sorted_node_id(1);
        session
            .upsert_node("Person", alice, &node_record("Alice", Some(30)))
            .unwrap();
        rt.block_on(session.flush(unique_name_schema())).unwrap();
        // Enough buffered rows that every build takes a while.
        let buffered = 20_000u128;
        for i in 0..buffered {
            let id = NodeId::from_uuid(Uuid::from_u128(1_000_000 + i));
            session
                .upsert_node("Person", id, &node_record(&format!("p{i}"), Some(1)))
                .unwrap();
        }
        rt.block_on(session.commit_batch()).unwrap();

        let values = vec!["Alice".to_string(), "p7".to_string(), "missing".to_string()];
        let expected = vec![
            Some(alice),
            Some(NodeId::from_uuid(Uuid::from_u128(1_000_007))),
            None,
        ];
        let scans = session.property_index_cache().memtable_population_scans();
        let threads = 8;
        let barrier = std::sync::Barrier::new(threads);
        let session = &session;
        std::thread::scope(|scope| {
            let handles: Vec<_> = (0..threads)
                .map(|_| {
                    let barrier = &barrier;
                    let values = &values;
                    scope.spawn(move || {
                        let rt = tokio::runtime::Builder::new_current_thread()
                            .enable_all()
                            .build()
                            .unwrap();
                        let snapshot = session.snapshot();
                        barrier.wait();
                        rt.block_on(
                            snapshot.batch_lookup_nodes_by_property("Person", "name", values),
                        )
                        .unwrap()
                        .iter()
                        .map(|view| view.as_ref().map(|view| view.id))
                        .collect::<Vec<_>>()
                    })
                })
                .collect();
            for handle in handles {
                assert_eq!(handle.join().unwrap(), expected);
            }
        });
        assert_eq!(
            session.property_index_cache().memtable_population_scans() - scans,
            1,
            "one committed memtable, one claimant map build"
        );
    }

    /// A node commit that races a claimant build starts its generation with
    /// an empty cell. The next build starts from the last map and applies
    /// only the rows changed since (renames, deletes, relabels, new rows),
    /// and answers exactly as a build over every buffered row.
    #[tokio::test]
    async fn a_claimant_map_catches_up_from_the_last_one_with_the_changed_rows_only() {
        let mut session = WriterSession::open_with_caches(
            make_store(),
            make_paths("ingest-claimant-catch-up"),
            SessionCaches {
                sst_cache: Some(SstCache::new(8 * 1024 * 1024)),
                ..SessionCaches::none()
            },
        )
        .await
        .unwrap();
        let alice = sorted_node_id(1);
        session
            .upsert_node("Person", alice, &node_record("Alice", Some(30)))
            .unwrap();
        session.flush(unique_name_schema()).await.unwrap();
        let id = |i: u128| NodeId::from_uuid(Uuid::from_u128(1_000_000 + i));
        for i in 0..2_000u128 {
            session
                .upsert_node("Person", id(i), &node_record(&format!("p{i}"), Some(1)))
                .unwrap();
        }
        session.commit_batch().await.unwrap();
        async fn lookup(session: &WriterSession, values: Vec<String>) -> Vec<Option<NodeId>> {
            session
                .snapshot()
                .batch_lookup_nodes_by_property("Person", "name", &values)
                .await
                .unwrap()
                .iter()
                .map(|view| view.as_ref().map(|view| view.id))
                .collect()
        }
        assert_eq!(lookup(&session, vec!["p5".into()]).await, vec![Some(id(5))]);
        let cache = session.property_index_cache().clone();
        assert_eq!(cache.claimant_base_count(), 1);

        // Rename one row, delete one, move one to another label, add one.
        session
            .upsert_node("Person", id(5), &node_record("renamed", Some(1)))
            .unwrap();
        session.tombstone_node("Person", id(6)).unwrap();
        let mut moved = node_record("p7", Some(1));
        moved.labels.clear();
        session.upsert_node("Robot", id(7), &moved).unwrap();
        session
            .upsert_node("Person", id(9_999), &node_record("p9999", Some(1)))
            .unwrap();
        session.commit_batch().await.unwrap();
        cache.empty_current_claimant_cell_for_tests();

        let rows = cache.memtable_population_rows();
        let values: Vec<String> = ["p5", "renamed", "p6", "p7", "p8", "p9999", "Alice", "p1999"]
            .iter()
            .map(|value| value.to_string())
            .collect();
        let caught_up = lookup(&session, values.clone()).await;
        assert_eq!(
            caught_up,
            vec![
                None,
                Some(id(5)),
                None,
                None,
                Some(id(8)),
                Some(id(9_999)),
                Some(alice),
                Some(id(1_999)),
            ]
        );
        let examined = cache.memtable_population_rows() - rows;
        assert!(
            examined <= 8,
            "the catch-up must read the changed rows, not all 2,004: read {examined}"
        );

        // The same answers from a build over every buffered row.
        cache.reset_memtable_claimants();
        assert_eq!(cache.claimant_base_count(), 0);
        assert_eq!(lookup(&session, values).await, caught_up);
    }

    /// 3.7 o-uniq: a concurrent-write fork pinned to a generation older than
    /// the kept claimant map catches up from that newer map (the rows that
    /// differ, applied backwards) instead of building its own from every
    /// buffered row, and answers for its own, older state.
    #[tokio::test]
    async fn a_fork_older_than_the_kept_claimant_map_catches_up_from_it() {
        let mut session = WriterSession::open_with_caches(
            make_store(),
            make_paths("ingest-claimant-catch-up-newer"),
            SessionCaches {
                sst_cache: Some(SstCache::new(8 * 1024 * 1024)),
                ..SessionCaches::none()
            },
        )
        .await
        .unwrap();
        let alice = sorted_node_id(1);
        session
            .upsert_node("Person", alice, &node_record("Alice", Some(30)))
            .unwrap();
        session.flush(unique_name_schema()).await.unwrap();
        let id = |i: u128| NodeId::from_uuid(Uuid::from_u128(2_000_000 + i));
        for i in 0..2_000u128 {
            session
                .upsert_node("Person", id(i), &node_record(&format!("p{i}"), Some(1)))
                .unwrap();
        }
        session.commit_batch().await.unwrap();
        async fn lookup(session: &WriterSession, values: &[String]) -> Vec<Option<NodeId>> {
            session
                .snapshot()
                .batch_lookup_nodes_by_property("Person", "name", values)
                .await
                .unwrap()
                .iter()
                .map(|view| view.as_ref().map(|view| view.id))
                .collect()
        }
        // The fork is taken before any claimant map exists.
        let fork = session.fork_for_concurrent_write().unwrap();
        // The writer moves on: a rename, a delete, a relabel and a new row,
        // committed; then it builds the map of its newer state.
        session
            .upsert_node("Person", id(5), &node_record("renamed", Some(1)))
            .unwrap();
        session.tombstone_node("Person", id(6)).unwrap();
        let mut moved = node_record("p7", Some(1));
        moved.labels.clear();
        session.upsert_node("Robot", id(7), &moved).unwrap();
        session
            .upsert_node("Person", id(9_999), &node_record("p9999", Some(1)))
            .unwrap();
        session.commit_batch().await.unwrap();
        let values: Vec<String> = ["p5", "renamed", "p6", "p7", "p8", "p9999", "Alice", "p1999"]
            .iter()
            .map(|value| value.to_string())
            .collect();
        assert_eq!(
            lookup(&session, &values).await,
            vec![
                None,
                Some(id(5)),
                None,
                None,
                Some(id(8)),
                Some(id(9_999)),
                Some(alice),
                Some(id(1_999)),
            ]
        );
        let cache = session.property_index_cache().clone();
        assert_eq!(cache.claimant_base_count(), 1);

        // The fork answers for the state it was taken from.
        let rows = cache.memtable_population_rows();
        let older = lookup(&fork, &values).await;
        assert_eq!(
            older,
            vec![
                Some(id(5)),
                None,
                Some(id(6)),
                Some(id(7)),
                Some(id(8)),
                None,
                Some(alice),
                Some(id(1_999)),
            ]
        );
        let examined = cache.memtable_population_rows() - rows;
        if crate::property_index::claimant_catch_up_enabled()
            && crate::property_index::claimant_catch_up_from_newer_enabled()
        {
            assert!(
                examined <= 8,
                "the fork must catch up from the newer map, not read all 2,000 rows: read {examined}"
            );
        } else {
            // Only an older or equal map: the fork builds its own in full.
            assert!(examined >= 2_000, "read {examined}");
        }
        // The newer map stays the kept one.
        assert_eq!(cache.claimant_base_count(), 1);
        assert_eq!(lookup(&session, &values[..1]).await, vec![None]);
    }

    /// 3.7 o-uniq: a memory-pressure pass keeps the claimant map of the
    /// committed memtable (it fits its budget): the next lookup reads no
    /// buffered row, answers exactly, and a later commit still patches it.
    #[tokio::test]
    async fn a_memory_pressure_pass_keeps_the_claimant_map_of_the_buffered_rows() {
        let _pass = PROCESS_PRESSURE_PASS.write().await;
        let mut session = WriterSession::open_with_caches(
            make_store(),
            make_paths("ingest-claimant-keep-under-pressure"),
            SessionCaches {
                sst_cache: Some(SstCache::new(8 * 1024 * 1024)),
                ..SessionCaches::none()
            },
        )
        .await
        .unwrap();
        let alice = sorted_node_id(1);
        session
            .upsert_node("Person", alice, &node_record("Alice", Some(30)))
            .unwrap();
        session.flush(unique_name_schema()).await.unwrap();
        let id = |i: u128| NodeId::from_uuid(Uuid::from_u128(3_000_000 + i));
        for i in 0..2_000u128 {
            session
                .upsert_node("Person", id(i), &node_record(&format!("p{i}"), Some(1)))
                .unwrap();
        }
        session.commit_batch().await.unwrap();
        async fn lookup(session: &WriterSession, values: &[String]) -> Vec<Option<NodeId>> {
            session
                .snapshot()
                .batch_lookup_nodes_by_property("Person", "name", values)
                .await
                .unwrap()
                .iter()
                .map(|view| view.as_ref().map(|view| view.id))
                .collect()
        }
        let values: Vec<String> = ["p5", "renamed", "Alice", "p1999", "nobody"]
            .iter()
            .map(|value| value.to_string())
            .collect();
        assert_eq!(
            lookup(&session, &values).await,
            vec![Some(id(5)), None, Some(alice), Some(id(1_999)), None]
        );
        let cache = session.property_index_cache().clone();
        let rows = cache.memtable_population_rows();

        crate::clear_shared_caches();

        assert_eq!(
            lookup(&session, &values).await,
            vec![Some(id(5)), None, Some(alice), Some(id(1_999)), None]
        );
        let examined = cache.memtable_population_rows() - rows;
        let keeping = crate::property_index::claimant_catch_up_enabled()
            && crate::property_index::claimant_keep_under_pressure_max_bytes() > 0;
        if keeping {
            assert_eq!(examined, 0, "the pass kept the map");
            assert!(crate::property_index::claimants_kept_under_pressure() >= 1);
        } else {
            // The pass drops it: the lookup reads every buffered row again.
            assert!(examined >= 2_000, "read {examined}");
        }
        // A commit after the pass patches the kept map.
        session
            .upsert_node("Person", id(5), &node_record("renamed", Some(1)))
            .unwrap();
        session.commit_batch().await.unwrap();
        assert_eq!(
            lookup(&session, &values).await,
            vec![None, Some(id(5)), Some(alice), Some(id(1_999)), None]
        );
    }

    #[tokio::test]
    async fn memtable_claimants_carry_incrementally_across_existing_node_auto_commits() {
        const NODE_COUNT: u64 = 2_000;
        const BATCHES: u64 = 20;
        const BATCH_SIZE: u64 = 20;

        let store = make_store();
        let paths = make_paths("ingest-memtable-claimant-carry");
        let mut session = WriterSession::open_with_caches(store, paths, SessionCaches::none())
            .await
            .unwrap();
        let indexed_schema = SchemaBuilder::new()
            .label(LabelDef {
                name: "Article".into(),
                properties: vec![
                    PropertyDef::new("key", DataType::Utf8, false)
                        .unwrap()
                        .with_unique(true),
                    PropertyDef::new("title", DataType::Utf8, false).unwrap(),
                ],
            })
            .unwrap()
            .build();

        let id = |ordinal: u64| {
            let mut bytes = [0u8; 16];
            bytes[8..].copy_from_slice(&ordinal.to_be_bytes());
            NodeId::from_uuid(Uuid::from_bytes(bytes))
        };
        let article = |key: String, title: String, seed: f32| NodeWriteRecord {
            properties: BTreeMap::from([
                ("key".into(), Value::Str(key)),
                ("title".into(), Value::Str(title)),
                ("embedding".into(), Value::Vec(vec![seed; 16])),
            ]),
            schema_version: 1,
            ..Default::default()
        };

        // A loader commit with no queried claimant pair must not decode every
        // embedding merely to carry an empty accelerator.
        for ordinal in 0..NODE_COUNT {
            session
                .upsert_node(
                    "Article",
                    id(ordinal),
                    &article(
                        format!("key-{ordinal:04}"),
                        format!("initial-{ordinal:04}"),
                        ordinal as f32,
                    ),
                )
                .unwrap();
        }
        session.commit_batch().await.unwrap();
        assert_eq!(
            session.property_index_cache().memtable_incremental_rows(),
            0
        );

        // One cold population examines the accumulated memtable once.
        let probes = vec![
            "key-0000".to_string(),
            "missing".to_string(),
            "key-1999".to_string(),
        ];
        let initial = session
            .snapshot()
            .batch_lookup_nodes_by_property("Article", "key", &probes)
            .await
            .unwrap();
        assert_eq!(
            initial
                .iter()
                .map(|view| view.as_ref().map(|view| view.id))
                .collect::<Vec<_>>(),
            vec![Some(id(0)), None, Some(id(1_999))]
        );
        let base_scans = session.property_index_cache().memtable_population_scans();
        let base_rows = session.property_index_cache().memtable_population_rows();
        assert_eq!(base_scans, 1);
        assert_eq!(base_rows, NODE_COUNT);

        // Pin both the old memtable and its claimant cell before subsequent
        // auto-commits advance the writer.
        let old = session.owned_snapshot();

        for batch in 0..BATCHES {
            for offset in 0..BATCH_SIZE {
                let ordinal = batch * BATCH_SIZE + offset;
                let key = if ordinal == 0 {
                    "renamed-0000".to_string()
                } else {
                    format!("key-{ordinal:04}")
                };
                session
                    .upsert_node(
                        "Article",
                        id(ordinal),
                        &article(key, format!("updated-{ordinal:04}"), ordinal as f32 + 0.5),
                    )
                    .unwrap();
            }
            session.commit_batch().await.unwrap();
        }

        assert_eq!(
            session.property_index_cache().memtable_population_scans(),
            base_scans,
            "auto-commits must carry the populated map, not rebuild it"
        );
        assert_eq!(
            session.property_index_cache().memtable_population_rows(),
            base_rows,
            "no auto-commit may rescan the accumulated memtable"
        );
        assert_eq!(
            session.property_index_cache().memtable_incremental_rows(),
            BATCHES * BATCH_SIZE,
            "maintenance work must grow only with final staged rows"
        );

        let current_keys = vec!["key-0000".to_string(), "renamed-0000".to_string()];
        let current = session
            .snapshot()
            .batch_lookup_nodes_by_property("Article", "key", &current_keys)
            .await
            .unwrap();
        assert!(current[0].is_none());
        let renamed = current[1]
            .as_ref()
            .expect("the carried map must add the replacement value");
        assert_eq!(renamed.id, id(0));
        assert_eq!(
            renamed.properties.get("title"),
            Some(&Value::Str("updated-0000".into()))
        );

        let old_keys = vec!["key-0000".to_string()];
        let old_views = old
            .borrow()
            .batch_lookup_nodes_by_property("Article", "key", &old_keys)
            .await
            .unwrap();
        let old_view = old_views[0]
            .as_ref()
            .expect("the pinned pre-commit snapshot keeps its old cell");
        assert_eq!(old_view.id, id(0));
        assert_eq!(
            old_view.properties.get("title"),
            Some(&Value::Str("initial-0000".into()))
        );

        // Memory pressure replaces only the writer's current cell. A fresh
        // lookup rebuilds it once; the pinned old snapshot remains exact.
        session
            .property_index_cache()
            .reset_preserving_node_counts();
        assert!(!session
            .property_index_cache()
            .has_memtable_claimant_indices());
        assert!(session
            .snapshot()
            .batch_lookup_nodes_by_property("Article", "key", &["renamed-0000".to_string()],)
            .await
            .unwrap()[0]
            .is_some());
        assert_eq!(
            session.property_index_cache().memtable_population_scans(),
            base_scans + 1
        );
        assert!(old
            .borrow()
            .batch_lookup_nodes_by_property("Article", "key", &old_keys)
            .await
            .unwrap()[0]
            .is_some());

        // A physical flush transfers coverage to immutable sidecars and
        // releases the current claimant cell without changing logical data.
        session.flush(indexed_schema).await.unwrap();
        assert!(!session
            .property_index_cache()
            .has_memtable_claimant_indices());
        assert!(session
            .snapshot()
            .batch_lookup_nodes_by_property("Article", "key", &["renamed-0000".to_string()],)
            .await
            .unwrap()[0]
            .is_some());
    }

    #[tokio::test]
    async fn memtable_claimant_delta_groups_only_relevant_cached_pairs() {
        let mut session = WriterSession::open_with_caches(
            make_store(),
            make_paths("ingest-memtable-claimant-relevant-pairs"),
            SessionCaches::none(),
        )
        .await
        .unwrap();
        let article = sorted_node_id(1);
        let record = |key: &str, title: &str| NodeWriteRecord {
            properties: BTreeMap::from([
                ("key".into(), Value::Str(key.into())),
                ("title".into(), Value::Str(title.into())),
            ]),
            schema_version: 1,
            ..Default::default()
        };

        session
            .upsert_node("Article", article, &record("old-key", "old-title"))
            .unwrap();
        session.commit_batch().await.unwrap();

        // Populate two real label-scoped pairs from the committed memtable.
        for (property, value) in [("key", "old-key"), ("title", "old-title")] {
            assert!(session
                .snapshot()
                .batch_lookup_nodes_by_property("Article", property, &[value.to_string()],)
                .await
                .unwrap()[0]
                .is_some());
        }
        let cache = Arc::clone(session.property_index_cache());
        let cell = cache.current_memtable_claimant_cell();
        let article_key = cache
            .get_memtable_claimants(&cell, "Article", "key")
            .unwrap();
        // The global key pair is relevant to every label. The Other pairs are
        // deliberately cached but irrelevant to an Article-only mutation.
        cache.insert_memtable_claimants(&cell, "".into(), "key".into(), Arc::clone(&article_key));
        for (label, property) in [("Other", "key"), ("Other", "title"), ("Other", "unused")] {
            cache.insert_memtable_claimants(
                &cell,
                label.into(),
                property.into(),
                Arc::new(Default::default()),
            );
        }

        session
            .upsert_node("Article", article, &record("new-key", "new-title"))
            .unwrap();
        let pairs = cache.memtable_claimant_pairs();
        let delta = session.pending_memtable_claimant_changes(&pairs).unwrap();
        assert_eq!(delta.rows, 1);
        assert_eq!(
            delta
                .changes_by_pair
                .keys()
                .cloned()
                .collect::<BTreeSet<_>>(),
            BTreeSet::from([
                ("".into(), "key".into()),
                ("Article".into(), "key".into()),
                ("Article".into(), "title".into()),
            ]),
            "label-disjoint and missing-property pairs must not receive row deltas"
        );

        session.commit_batch().await.unwrap();
        assert_eq!(cache.memtable_incremental_rows(), 1);
        assert_eq!(
            cache.memtable_incremental_associations(),
            3,
            "maintenance must count only the three affected pair/row associations"
        );
        assert!(cache
            .get_memtable_claimants(&cache.current_memtable_claimant_cell(), "Other", "unused",)
            .is_some());
    }

    #[tokio::test]
    async fn batch_unique_lookup_legacy_store_scans_once_then_reuses_complete_map() {
        let store = make_store();
        let paths = make_paths("ingest-batch-unique-legacy");
        let mut session = WriterSession::open_with_caches(store, paths, SessionCaches::none())
            .await
            .unwrap();
        let alice = sorted_node_id(1);
        let bob = sorted_node_id(2);
        session
            .upsert_node("Person", alice, &node_record("Alice", None))
            .unwrap();
        session
            .upsert_node("Person", bob, &node_record("Bob", None))
            .unwrap();
        // `schema()` does not declare `name` unique/indexed, deliberately
        // producing an old-style Nodes SST without a property sidecar.
        session.flush(schema()).await.unwrap();

        let values = vec![
            "Bob".to_string(),
            "missing".to_string(),
            "Alice".to_string(),
            "Bob".to_string(),
        ];
        let found = session
            .snapshot()
            .batch_lookup_nodes_by_property("Person", "name", &values)
            .await
            .unwrap();
        assert_eq!(
            found
                .iter()
                .map(|view| view.as_ref().map(|view| view.id))
                .collect::<Vec<_>>(),
            vec![Some(bob), None, Some(alice), Some(bob)]
        );
        let complete = session
            .property_index_cache()
            .get("Person", "name")
            .expect("legacy fallback should publish one complete value map");

        let found_again = session
            .snapshot()
            .batch_lookup_nodes_by_property("Person", "name", &values)
            .await
            .unwrap();
        assert_eq!(
            found_again
                .iter()
                .map(|view| view.as_ref().map(|view| view.id))
                .collect::<Vec<_>>(),
            vec![Some(bob), None, Some(alice), Some(bob)]
        );
        assert!(Arc::ptr_eq(
            &complete,
            &session
                .property_index_cache()
                .get("Person", "name")
                .unwrap()
        ));
    }

    #[tokio::test]
    async fn node_cache_generation_survives_edge_commit_and_flush_but_not_node_change_or_reopen() {
        // Exact generations: no process-wide pressure pass may run meanwhile.
        let _no_pass = PROCESS_PRESSURE_PASS.read().await;
        let store = make_store();
        let paths = make_paths("ingest-logical-node-cache-generation");
        let node_cache = Arc::new(NodeViewCache::new(8 * 1024 * 1024));
        let caches = SessionCaches {
            node_cache: Some(node_cache.clone()),
            ..SessionCaches::none()
        };
        let mut session =
            WriterSession::open_with_caches(store.clone(), paths.clone(), caches.clone())
                .await
                .unwrap();
        assert_eq!(
            session.property_index_cache().generation(),
            session.manifest_version(),
            "a fresh/reopened writer seeds its logical generation from the manifest"
        );

        let alice = sorted_node_id(1);
        session
            .upsert_node("Person", alice, &node_record("Alice", Some(30)))
            .unwrap();
        session.commit_batch().await.unwrap();
        let node_generation = session.property_index_cache().generation();
        let warmed = session
            .snapshot()
            .lookup_node("Person", alice)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(
            warmed.properties.get("name"),
            Some(&Value::Str("Alice".into()))
        );

        let hits_before_edge = node_cache.hits();
        session
            .upsert_edge("KNOWS", alice, sorted_node_id(2), &edge_record())
            .unwrap();
        session.commit_batch().await.unwrap();
        assert_eq!(
            session.property_index_cache().generation(),
            node_generation,
            "an edge-only manifest commit must preserve node generation"
        );
        assert!(session
            .snapshot()
            .lookup_node("Person", alice)
            .await
            .unwrap()
            .is_some());
        assert_eq!(
            node_cache.hits(),
            hits_before_edge + 1,
            "the next snapshot should reuse the pre-edge-commit NodeView"
        );

        let hits_before_flush = node_cache.hits();
        session.flush(schema()).await.unwrap();
        assert_eq!(
            session.property_index_cache().generation(),
            node_generation,
            "a representation-only flush must preserve node generation"
        );
        assert!(session
            .snapshot()
            .lookup_node("Person", alice)
            .await
            .unwrap()
            .is_some());
        assert_eq!(
            node_cache.hits(),
            hits_before_flush + 1,
            "the flushed representation must reuse the same logical NodeView"
        );

        let misses_before_mutation = node_cache.misses();
        session
            .upsert_node("Person", alice, &node_record("Alicia", Some(31)))
            .unwrap();
        session.commit_batch().await.unwrap();
        assert_eq!(
            session.property_index_cache().generation(),
            node_generation + 1,
            "a committed node mutation must advance node generation"
        );
        let mutated = session
            .snapshot()
            .lookup_node("Person", alice)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(
            mutated.properties.get("name"),
            Some(&Value::Str("Alicia".into()))
        );
        assert_eq!(
            node_cache.misses(),
            misses_before_mutation + 1,
            "the old NodeView slot must not serve a node mutation"
        );

        let old_generation = session.property_index_cache().generation();
        drop(session);
        let reopened = WriterSession::open_with_caches(store, paths, caches)
            .await
            .unwrap();
        let reopened_generation = reopened.property_index_cache().generation();
        assert_eq!(reopened_generation, reopened.manifest_version());
        assert!(
            reopened_generation > old_generation,
            "reopen must begin above generations cached by the prior writer"
        );
        let misses_before_reopen = node_cache.misses();
        let reopened_view = reopened
            .snapshot()
            .lookup_node("Person", alice)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(
            reopened_view.properties.get("name"),
            Some(&Value::Str("Alicia".into()))
        );
        assert_eq!(
            node_cache.misses(),
            misses_before_reopen + 1,
            "reopen must not collide with a prior writer's logical key"
        );
    }

    #[tokio::test]
    async fn multiple_operations_in_single_batch_apply_atomically() {
        let store = make_store();
        let paths = make_paths("ingest-multi");
        let mut session = WriterSession::open(store, paths).await.unwrap();

        let alice = sorted_node_id(1);
        let bob = sorted_node_id(2);

        session
            .upsert_node("Person", alice, &node_record("Alice", Some(30)))
            .unwrap();
        session
            .upsert_node("Person", bob, &node_record("Bob", None))
            .unwrap();
        session
            .upsert_edge("KNOWS", alice, bob, &edge_record())
            .unwrap();
        session.tombstone_node("Person", alice).unwrap();

        assert_eq!(session.pending_len(), 4);
        let out = session.commit_batch().await.unwrap();
        match out {
            CommitOutcome::Committed {
                records, last_lsn, ..
            } => {
                assert_eq!(records, 4);
                assert_eq!(last_lsn, 4);
            }
            other => panic!("expected Committed, got {other:?}"),
        }

        let snap = session.snapshot();
        // Alice was tombstoned at the highest LSN inside the batch.
        assert!(snap.lookup_node("Person", alice).await.unwrap().is_none());
        // Bob is visible.
        let bob_view = snap.lookup_node("Person", bob).await.unwrap().unwrap();
        assert_eq!(
            bob_view.properties.get("name"),
            Some(&Value::Str("Bob".into()))
        );
        // The edge survives (its src tombstone affects node-side lookups,
        // not the edge SST itself).
        let out_edges = snap.out_edges("KNOWS", alice).await.unwrap();
        assert_eq!(out_edges.edges.len(), 1);
        assert_eq!(out_edges.edges[0].dst, bob);
    }

    #[tokio::test]
    async fn discard_batch_drops_uncommitted_writes() {
        let store = make_store();
        let paths = make_paths("ingest-discard");
        let mut session = WriterSession::open(store, paths).await.unwrap();

        session
            .upsert_node("Person", sorted_node_id(1), &node_record("Alice", Some(30)))
            .unwrap();
        session
            .upsert_node("Person", sorted_node_id(2), &node_record("Bob", None))
            .unwrap();
        assert_eq!(session.pending_len(), 2);

        assert_eq!(session.discard_batch(), 2);
        assert_eq!(session.pending_len(), 0);

        // The discarded ops never reached the memtable, so a commit now is a
        // no-op and nothing is visible.
        assert_eq!(session.commit_batch().await.unwrap(), CommitOutcome::Empty);
        let snap = session.snapshot();
        assert!(snap
            .lookup_node("Person", sorted_node_id(1))
            .await
            .unwrap()
            .is_none());

        // The session is still usable: a fresh write commits and persists.
        session
            .upsert_node("Person", sorted_node_id(3), &node_record("Cara", Some(20)))
            .unwrap();
        let out = session.commit_batch().await.unwrap();
        assert!(matches!(out, CommitOutcome::Committed { records: 1, .. }));
        let snap = session.snapshot();
        assert!(snap
            .lookup_node("Person", sorted_node_id(3))
            .await
            .unwrap()
            .is_some());
    }

    #[tokio::test]
    async fn flush_durably_promotes_pending_then_committed_records() {
        let store = make_store();
        let paths = make_paths("ingest-flush");
        let mut session = WriterSession::open(store.clone(), paths.clone())
            .await
            .unwrap();

        let alice = sorted_node_id(1);
        session
            .upsert_node("Person", alice, &node_record("Alice", Some(30)))
            .unwrap();
        // Note: skip the explicit commit_batch — `flush` should fold any
        // pending records in first.
        let outcome = session.flush(schema()).await.unwrap();
        assert_eq!(outcome.ssts_written, 1);
        assert!(outcome.committed.manifest.wal_segments.is_empty());

        // Now reopen the namespace in a fresh session (cold-start path).
        // The flush cleared the WAL refs, so recovery has nothing to
        // replay and the snapshot still sees Alice via the SST.
        let session2 = WriterSession::open(store, paths).await.unwrap();
        // The WAL was cleared by the flush, but Alice's row lives in an SST
        // at lsn=1. The counter must rebase to 2 (past the SST high-water),
        // NOT reset to 1 — restarting at 1 would let the next online write
        // collide with / be shadowed by that flushed SST row.
        assert_eq!(
            session2.next_lsn(),
            2,
            "no WAL refs, but next_lsn must rebase past the flushed SST's max_lsn (1)"
        );
        let snap = session2.snapshot();
        let view = snap.lookup_node("Person", alice).await.unwrap().unwrap();
        assert_eq!(
            view.properties.get("name"),
            Some(&Value::Str("Alice".into()))
        );
    }

    #[tokio::test]
    async fn cancelled_flush_restores_visibility_and_retries_without_loss() {
        let fault = Arc::new(FaultStore::new(Arc::new(InMemory::new())));
        let store: Arc<dyn ObjectStore> = fault.clone();
        let paths = make_paths("ingest-cancelled-flush");
        let mut session = WriterSession::open(store.clone(), paths.clone())
            .await
            .unwrap();

        let alice = sorted_node_id(1);
        session
            .upsert_node("Person", alice, &node_record("Alice", Some(30)))
            .unwrap();
        session.commit_batch().await.unwrap();
        let before_version = session.manifest_version();
        let before_bytes = session.memtable_bytes();
        assert!(before_bytes > 0);
        assert_eq!(session.current.manifest.wal_segments.len(), 1);

        // Stop the first immutable-body PUT. Reaching this hook proves
        // WriterSession::flush already drained the live memtable with freeze().
        fault.block_next_put_containing("sst/level0/");
        let mut flush = Box::pin(session.flush(schema()));
        tokio::select! {
            blocked = tokio::time::timeout(
                std::time::Duration::from_secs(5),
                fault.wait_for_blocked_put(),
            ) => {
                blocked.expect("flush must reach the blocked SST PUT");
            }
            outcome = &mut flush => {
                panic!("flush completed before the injected cancellation point: {outcome:?}");
            }
        }

        // Model TimeoutLayer/client disconnect/task abort. Dropping the future
        // must synchronously run the restore guard before the session can be
        // used again.
        drop(flush);
        assert_eq!(session.manifest_version(), before_version);
        assert_eq!(session.memtable_bytes(), before_bytes);
        assert_eq!(session.current.manifest.wal_segments.len(), 1);
        let visible = session
            .snapshot()
            .lookup_node("Person", alice)
            .await
            .unwrap()
            .expect("cancelled flush must leave committed WAL data visible");
        assert_eq!(
            visible.properties.get("name"),
            Some(&Value::Str("Alice".into()))
        );

        // The blocking rule was one-shot. A normal retry must promote the
        // restored rows into an SST and clear their WAL reference exactly once.
        let retry = session.flush(schema()).await.unwrap();
        assert_eq!(retry.ssts_written, 1);
        assert!(retry.committed.manifest.wal_segments.is_empty());
        assert_eq!(session.memtable_bytes(), 0);
        drop(session);

        let reopened = WriterSession::open(store, paths).await.unwrap();
        let durable = reopened
            .snapshot()
            .lookup_node("Person", alice)
            .await
            .unwrap()
            .expect("retried flush must survive a cold reopen");
        assert_eq!(
            durable.properties.get("name"),
            Some(&Value::Str("Alice".into()))
        );
    }

    #[tokio::test]
    async fn reopen_after_flush_rebases_next_lsn_and_online_write_wins() {
        // Regression for the silent-shadow bug: after a namespace flushes
        // all its WAL into SSTs and is cold-reopened, the LSN counter must
        // continue past the SST high-water, and a fresh upsert to an
        // already-flushed node must WIN rather than be shadowed by its
        // older SST row.
        let store = make_store();
        let paths = make_paths("ingest-lsn-rebase");

        let alice = sorted_node_id(1);
        let bob = sorted_node_id(2);
        let mut session = WriterSession::open(store.clone(), paths.clone())
            .await
            .unwrap();
        session
            .upsert_node("Person", alice, &node_record("Alice", Some(30)))
            .unwrap();
        let _ = session.commit_batch().await.unwrap();
        session
            .upsert_node("Person", bob, &node_record("Bob", Some(25)))
            .unwrap();
        let _ = session.commit_batch().await.unwrap();
        let outcome = session.flush(schema()).await.unwrap();
        assert!(outcome.committed.manifest.wal_segments.is_empty());

        // The highest LSN (Bob, lsn=2) now lives only in an SST.
        let max_sst_lsn = outcome
            .committed
            .manifest
            .ssts
            .iter()
            .map(|sst| sst.max_lsn)
            .max()
            .unwrap();
        assert_eq!(max_sst_lsn, 2);

        // Cold-reopen: next_lsn rebases past the SST high-water (not to 1).
        let mut session2 = WriterSession::open(store, paths).await.unwrap();
        assert_eq!(session2.next_lsn(), max_sst_lsn + 1);

        // A fresh upsert to the already-flushed Alice must win.
        session2
            .upsert_node("Person", alice, &node_record("Alice2", Some(31)))
            .unwrap();
        let _ = session2.commit_batch().await.unwrap();
        let snap = session2.snapshot();
        let view = snap.lookup_node("Person", alice).await.unwrap().unwrap();
        assert_eq!(
            view.properties.get("name"),
            Some(&Value::Str("Alice2".into())),
            "online upsert after cold-reopen must win over the flushed SST row"
        );
    }

    #[tokio::test]
    async fn reopen_replays_uncommitted_wal_segments() {
        let store = make_store();
        let paths = make_paths("ingest-recovery");

        let alice = sorted_node_id(1);
        let mut session = WriterSession::open(store.clone(), paths.clone())
            .await
            .unwrap();
        session
            .upsert_node("Person", alice, &node_record("Alice", Some(30)))
            .unwrap();
        let _ = session.commit_batch().await.unwrap();
        // Note: we did NOT flush. The WAL segment is referenced by the
        // manifest but the data is not yet in any SST.
        drop(session);

        let session2 = WriterSession::open(store, paths).await.unwrap();
        // The new session bumped epoch via claim_writer; manifest is at
        // v2 (v1 was the wal_segments commit, v2 is the claim).
        assert!(session2.manifest_version() >= 2);
        assert_eq!(
            session2.next_lsn(),
            2,
            "recovery saw lsn=1, next should be 2"
        );
        let snap = session2.snapshot();
        let view = snap.lookup_node("Person", alice).await.unwrap().unwrap();
        assert_eq!(view.lsn, 1);
    }

    #[tokio::test]
    async fn wal_seq_skips_over_orphan_segments_on_reopen() {
        // Simulate a writer crashing between WAL PUT and manifest
        // commit by appending a segment directly to the WAL store and
        // never referencing it from the manifest. A fresh
        // WriterSession::open must NOT try to reuse that seq.
        let store = make_store();
        let paths = make_paths("ingest-orphan");

        // Bootstrap so the manifest exists.
        let session = WriterSession::open(store.clone(), paths.clone())
            .await
            .unwrap();
        drop(session);

        // Manually PUT seq=1 to simulate the orphan.
        let wal_store = WalStore::new(store.clone(), paths.clone());
        let mut orphan_seg = WalSegment::new(1);
        orphan_seg.push(WalRecord {
            lsn: 1,
            payload: WalEntry {
                key: MemKey::Node {
                    id: sorted_node_id(99),
                },
                op: WalOp::Upsert(b"ghost".to_vec()),
                lsn: 1,
            }
            .encode()
            .unwrap(),
        });
        wal_store.append_segment(&orphan_seg).await.unwrap();

        // Reopen: the new session must claim seq=2, not 1.
        let mut session = WriterSession::open(store, paths).await.unwrap();
        let alice = sorted_node_id(1);
        session
            .upsert_node("Person", alice, &node_record("Alice", Some(30)))
            .unwrap();
        let out = session.commit_batch().await.unwrap();
        match out {
            CommitOutcome::Committed { wal_seq, .. } => {
                assert_eq!(wal_seq, 2, "must skip over orphan seq=1");
            }
            other => panic!("expected Committed, got {other:?}"),
        }
    }

    /// `ObjectStore` wrapper that can fail or block the next matching
    use crate::test_support::FaultStore;

    #[tokio::test]
    async fn commit_batch_reseqs_and_recovers_when_base_plus_one_is_free() {
        // An orphan WAL sits at the seq this session picked, AND the
        // attempt-0 manifest body PUT fails transiently (so version
        // base+1 stays free). Fix D must re-seq past the orphan and
        // complete the commit at the fresh seq, in the same call.
        let fault = Arc::new(FaultStore::new(Arc::new(InMemory::new())));
        let store: Arc<dyn ObjectStore> = fault.clone();
        let paths = make_paths("ingest-orphan-recover");

        let mut session = WriterSession::open(store.clone(), paths.clone())
            .await
            .unwrap();

        // Orphan at seq=1 (the seq a fresh bootstrap picks).
        let wal_store = WalStore::new(store.clone(), paths.clone());
        let mut orphan = WalSegment::new(1);
        orphan.push(WalRecord {
            lsn: 1,
            payload: WalEntry {
                key: MemKey::Node {
                    id: sorted_node_id(99),
                },
                op: WalOp::Upsert(b"ghost".to_vec()),
                lsn: 1,
            }
            .encode()
            .unwrap(),
        });
        wal_store.append_segment(&orphan).await.unwrap();

        let alice = sorted_node_id(1);
        session
            .upsert_node("Person", alice, &node_record("Alice", Some(30)))
            .unwrap();

        // Make attempt-0's body PUT (manifest v1) fail once so base+1
        // is free when the retry re-runs put_body.
        let v1 = paths.manifest_version(1);
        fault.fail_next_put_containing(v1.as_ref());

        let out = session.commit_batch().await.unwrap();
        match out {
            CommitOutcome::Committed { wal_seq, .. } => {
                assert_eq!(
                    wal_seq, 2,
                    "Fix D must re-seq past the orphan and commit at 2"
                );
            }
            other => panic!("expected Committed, got {other:?}"),
        }

        // The committed manifest references ONLY the fresh seq, never the
        // orphan seq (rebuilding `next` from scratch, not appending).
        assert_eq!(session.current.manifest.wal_segments.len(), 1);
        assert_eq!(session.current.manifest.wal_segments[0].seq, 2);

        // The real record is durable and visible.
        let snap = session.snapshot();
        let view = snap.lookup_node("Person", alice).await.unwrap().unwrap();
        assert_eq!(view.lsn, 1);
    }

    #[tokio::test]
    async fn commit_batch_orphan_collision_becomes_clean_terminal_cas_and_poisons() {
        // An orphan WAL sits at the session's seq and attempt-0's body
        // PUT succeeds (occupying base+1). The retry cannot reuse base+1,
        // so it terminates with a clean ManifestCommitCas (NOT a bare
        // Precondition), restores the original seq, and poisons the
        // session so a contract-violating re-entry writes nothing.
        let store = make_store();
        let paths = make_paths("ingest-orphan-terminal");

        let mut session = WriterSession::open(store.clone(), paths.clone())
            .await
            .unwrap();

        let wal_store = WalStore::new(store.clone(), paths.clone());
        let mut orphan = WalSegment::new(1);
        orphan.push(WalRecord {
            lsn: 1,
            payload: WalEntry {
                key: MemKey::Node {
                    id: sorted_node_id(99),
                },
                op: WalOp::Upsert(b"ghost".to_vec()),
                lsn: 1,
            }
            .encode()
            .unwrap(),
        });
        wal_store.append_segment(&orphan).await.unwrap();

        let alice = sorted_node_id(1);
        session
            .upsert_node("Person", alice, &node_record("Alice", Some(30)))
            .unwrap();

        let err = session.commit_batch().await.unwrap_err();
        assert!(
            matches!(err, Error::ManifestCommitCas { .. }),
            "orphan collision with an occupied base+1 must surface as a clean terminal CAS, got {err:?}"
        );

        // MUST-FIX 3: the original seq is restored.
        assert_eq!(session.pending.seq, 1);

        // MUST-FIX 4: the session is poisoned; a re-entry short-circuits.
        match session.commit_batch().await.unwrap_err() {
            Error::Precondition(msg) => {
                assert!(
                    msg.contains("poisoned"),
                    "expected poison message, got {msg}"
                )
            }
            other => panic!("expected poisoned Precondition, got {other:?}"),
        }

        // Nothing was applied to the memtable: the batch never ACKed.
        let snap = session.snapshot();
        assert!(snap.lookup_node("Person", alice).await.unwrap().is_none());
    }

    #[tokio::test]
    async fn reopen_repairs_interrupted_commit_and_preserves_acked_data() {
        // Crash in the window between the manifest body PUT and the pointer
        // CAS, with the pipelined WAL PUT already durable. Before the repair,
        // reopen wedged forever: claim_writer built base+1, hit AlreadyExists
        // on the orphan body, and stalled into OrphanManifestBody on every
        // open. Now the orphan is a complete commit — reopen must adopt it
        // and the namespace stays writable with no acked data lost.
        let store = make_store();
        let paths = make_paths("ingest-adopt-orphan");

        let alice = sorted_node_id(1);
        let bob = sorted_node_id(2);
        let mut session = WriterSession::open(store.clone(), paths.clone())
            .await
            .unwrap();
        session
            .upsert_node("Person", alice, &node_record("Alice", Some(30)))
            .unwrap();
        let _ = session.commit_batch().await.unwrap(); // acked

        // Second commit interrupted: WAL PUT + body PUT landed, pointer
        // CAS never ran (the crash window commit_batch pipelines across).
        session
            .upsert_node("Person", bob, &node_record("Bob", None))
            .unwrap();
        let next = session.build_next(session.pending.seq, session.pending.last_lsn());
        session
            .wal_store
            .append_segment(&session.pending)
            .await
            .unwrap();
        session
            .manifest_store
            .put_body(&session.fence, &session.current, &next)
            .await
            .unwrap();
        drop(session); // crash

        let mut session = WriterSession::open(store, paths)
            .await
            .expect("open must repair the stalled commit, not wedge");
        let snap = session.snapshot();
        assert!(
            snap.lookup_node("Person", alice).await.unwrap().is_some(),
            "acked data must survive the repair"
        );
        assert!(
            snap.lookup_node("Person", bob).await.unwrap().is_some(),
            "the adopted commit's durable WAL records must be recovered"
        );
        drop(snap);

        // Writable again.
        let carol = sorted_node_id(3);
        session
            .upsert_node("Person", carol, &node_record("Carol", None))
            .unwrap();
        let out = session.commit_batch().await.unwrap();
        assert!(matches!(out, CommitOutcome::Committed { .. }));
    }

    #[tokio::test]
    async fn reopen_repairs_interrupted_commit_with_missing_wal() {
        // Crash where the body PUT won the pipelined race but the WAL PUT
        // never landed: the orphan references a segment that does not
        // exist. Publishing it would wedge recovery on the missing segment,
        // so reopen must delete the orphan instead — and still succeed.
        let store = make_store();
        let paths = make_paths("ingest-drop-orphan");

        let alice = sorted_node_id(1);
        let bob = sorted_node_id(2);
        let mut session = WriterSession::open(store.clone(), paths.clone())
            .await
            .unwrap();
        session
            .upsert_node("Person", alice, &node_record("Alice", Some(30)))
            .unwrap();
        let _ = session.commit_batch().await.unwrap(); // acked

        session
            .upsert_node("Person", bob, &node_record("Bob", None))
            .unwrap();
        let phantom_seq = session.pending.seq;
        let next = session.build_next(phantom_seq, session.pending.last_lsn());
        // Body PUT only — the WAL PUT "failed" (never landed).
        session
            .manifest_store
            .put_body(&session.fence, &session.current, &next)
            .await
            .unwrap();
        drop(session); // crash

        let mut session = WriterSession::open(store, paths)
            .await
            .expect("open must delete the incomplete orphan, not wedge");
        assert!(
            session
                .current
                .manifest
                .wal_segments
                .iter()
                .all(|s| s.seq != phantom_seq),
            "the phantom WAL segment must never be published"
        );
        let snap = session.snapshot();
        assert!(
            snap.lookup_node("Person", alice).await.unwrap().is_some(),
            "acked data must survive the repair"
        );
        assert!(
            snap.lookup_node("Person", bob).await.unwrap().is_none(),
            "the unacked record whose WAL never landed must not resurface"
        );
        drop(snap);

        let carol = sorted_node_id(3);
        session
            .upsert_node("Person", carol, &node_record("Carol", None))
            .unwrap();
        let out = session.commit_batch().await.unwrap();
        assert!(matches!(out, CommitOutcome::Committed { .. }));
    }

    #[tokio::test]
    async fn commit_batch_after_a_failed_wal_put_next_to_a_landed_body_is_indeterminate() {
        // Attempt 0: the pipelined WAL PUT fails while the body PUT lands.
        // A WAL error can hide a segment that landed with its answer lost,
        // and a peer's stall repair adopts body + segment: the outcome is
        // unknown (3.6, never a plain retryable failure, and the session
        // is poisoned. (3.6.0, and `NAMIDB_COMMIT_OUTCOME_CHECK=0`, kept the
        // session and let the retry adopt its own body.)
        let fault = Arc::new(FaultStore::new(Arc::new(InMemory::new())));
        let store: Arc<dyn ObjectStore> = fault.clone();
        let paths = make_paths("ingest-wal-retry");

        let mut session = WriterSession::open(store.clone(), paths.clone())
            .await
            .unwrap();
        let alice = sorted_node_id(1);
        session
            .upsert_node("Person", alice, &node_record("Alice", Some(30)))
            .unwrap();

        fault.fail_next_put_containing(paths.wal_segment(1).as_ref());
        let err = session.commit_batch().await.unwrap_err();
        assert!(
            err.is_commit_outcome_unknown(),
            "a WAL failure next to a landed body is indeterminate, got {err:?}"
        );
        assert!(session.is_poisoned());
        drop(session);

        // The reopen repairs the interrupted commit (here: no segment, so
        // the slot is fenced and the orphan body removed) and the namespace
        // keeps committing; no orphan wedge is left behind.
        let mut session = WriterSession::open(store.clone(), paths.clone())
            .await
            .unwrap();
        let bob = sorted_node_id(2);
        session
            .upsert_node("Person", bob, &node_record("Bob", Some(31)))
            .unwrap();
        let out = session.commit_batch().await.unwrap();
        assert!(matches!(out, CommitOutcome::Committed { .. }));
        let snap = session.snapshot();
        assert!(snap.lookup_node("Person", bob).await.unwrap().is_some());
        drop(snap);
        drop(session);

        let session = WriterSession::open(store, paths).await.unwrap();
        let snap = session.snapshot();
        assert!(snap.lookup_node("Person", bob).await.unwrap().is_some());
    }

    #[tokio::test]
    async fn max_l0_bucket_len_counts_l0_and_drops_after_compaction() {
        // RFC-027 P5 signal: each flush adds one L0 SST to the node bucket,
        // so the worst-bucket L0 count grows with flushes and collapses to
        // zero L0 once compaction folds them into an L1.
        let store = make_store();
        let paths = make_paths("ingest-l0-count");
        let mut session = WriterSession::open(store, paths).await.unwrap();
        assert_eq!(session.max_l0_bucket_len(), 0);

        for i in 0..3u8 {
            session
                .upsert_node("Person", sorted_node_id(i), &node_record("p", None))
                .unwrap();
            session.flush(schema()).await.unwrap();
        }
        assert_eq!(
            session.max_l0_bucket_len(),
            3,
            "three flushes leave three L0 SSTs in the node bucket"
        );

        session.compact_l0(&schema()).await.unwrap();
        assert_eq!(
            session.max_l0_bucket_len(),
            0,
            "compaction folds the L0 SSTs into an L1, clearing the L0 count"
        );
    }

    #[tokio::test]
    async fn compact_l0_after_two_flushes_collapses_to_single_l1() {
        let store = make_store();
        let paths = make_paths("ingest-compact");
        let mut session = WriterSession::open(store.clone(), paths.clone())
            .await
            .unwrap();

        let alice = sorted_node_id(1);
        let bob = sorted_node_id(2);

        // Flush #1: alice.
        session
            .upsert_node("Person", alice, &node_record("Alice", Some(30)))
            .unwrap();
        let _ = session.flush(schema()).await.unwrap();

        // Flush #2: bob.
        session
            .upsert_node("Person", bob, &node_record("Bob", None))
            .unwrap();
        let _ = session.flush(schema()).await.unwrap();
        assert_eq!(session.current.manifest.ssts.len(), 2);

        // Compaction collapses the two L0 nodes SSTs into one L1.
        let outcome = session.compact_l0(&schema()).await.unwrap();
        assert_eq!(outcome.source_ssts_removed, 2);
        assert_eq!(outcome.new_ssts_written, 1);
        assert_eq!(session.current.manifest.ssts.len(), 1);
        assert_eq!(
            session.current.manifest.ssts[0].level,
            crate::manifest::SstLevel(1)
        );

        // Snapshot still resolves both rows correctly.
        let snap = session.snapshot();
        let v_alice = snap.lookup_node("Person", alice).await.unwrap().unwrap();
        assert_eq!(
            v_alice.properties.get("name"),
            Some(&Value::Str("Alice".into()))
        );
        let v_bob = snap.lookup_node("Person", bob).await.unwrap().unwrap();
        assert_eq!(
            v_bob.properties.get("name"),
            Some(&Value::Str("Bob".into()))
        );
    }

    /// The `needs_compaction` predicate must mirror the planner over the
    /// descriptor metadata, not the naive `max_l0_bucket_len() >= 2`
    /// heuristic: a single L0 above an existing L1 still plans a merge.
    #[tokio::test]
    async fn needs_compaction_tracks_bucket_shape_not_just_l0_count() {
        let store = make_store();
        let paths = make_paths("ingest-needs-compaction");
        let mut session = WriterSession::open(store, paths).await.unwrap();
        assert!(
            !session.compaction_basis().needs_compaction(),
            "an empty namespace has nothing to compact"
        );

        // Two flushed L0s → a merge is planned.
        session
            .upsert_node("Person", sorted_node_id(1), &node_record("Alice", Some(30)))
            .unwrap();
        session.flush(schema()).await.unwrap();
        session
            .upsert_node("Person", sorted_node_id(2), &node_record("Bob", None))
            .unwrap();
        session.flush(schema()).await.unwrap();
        assert!(session.compaction_basis().needs_compaction());

        // A lone L1 → nothing worth rewriting.
        session.compact_l0(&schema()).await.unwrap();
        assert!(
            !session.compaction_basis().needs_compaction(),
            "a single L1 per bucket has nothing to merge"
        );

        // ONE new L0 above the L1: the naive L0-count heuristic says no,
        // but the planner drains it into L1 (two inputs).
        session
            .upsert_node("Person", sorted_node_id(3), &node_record("Carol", None))
            .unwrap();
        session.flush(schema()).await.unwrap();
        assert_eq!(session.max_l0_bucket_len(), 1);
        assert!(
            session.compaction_basis().needs_compaction(),
            "one L0 above an L1 still plans a merge"
        );
    }

    /// Input-vanished abort: installing the SAME prepared compaction twice
    /// must fail cleanly the second time (the first install removed its
    /// inputs), leaving both the session's view and the durable manifest
    /// exactly where the first install put them.
    #[tokio::test]
    async fn double_install_of_the_same_prepared_compaction_aborts_cleanly() {
        let store = make_store();
        let paths = make_paths("ingest-double-install");
        let mut session = WriterSession::open(store, paths).await.unwrap();

        session
            .upsert_node("Person", sorted_node_id(1), &node_record("Alice", Some(30)))
            .unwrap();
        session.flush(schema()).await.unwrap();
        session
            .upsert_node("Person", sorted_node_id(2), &node_record("Bob", None))
            .unwrap();
        session.flush(schema()).await.unwrap();

        let prepared = session.compaction_basis().prepare(&schema()).await.unwrap();
        let first = session
            .install_prepared_compaction(prepared.clone())
            .await
            .unwrap();
        assert_eq!(first.source_ssts_removed, 2);
        let installed_version = session.manifest_version();

        // Same prepared again: its inputs are gone, so the install must
        // abort instead of resurrecting merged-away descriptors.
        let err = session
            .install_prepared_compaction(prepared)
            .await
            .unwrap_err();
        assert!(matches!(err, Error::Precondition(_)), "{err:?}");
        assert_eq!(
            session.manifest_version(),
            installed_version,
            "an aborted install must not commit a manifest version"
        );
        let reloaded = session.manifest_store.load_current().await.unwrap();
        assert_eq!(reloaded.manifest.version, installed_version);

        // Reads keep serving from the intact manifest.
        let snap = session.snapshot();
        for id in [sorted_node_id(1), sorted_node_id(2)] {
            assert!(snap.lookup_node("Person", id).await.unwrap().is_some());
        }
    }

    #[tokio::test]
    async fn maybe_flush_is_a_noop_below_threshold() {
        let store = make_store();
        let paths = make_paths("ingest-maybe-flush-below");
        let mut session = WriterSession::open(store, paths).await.unwrap();

        // One commit → one wal_segment in the manifest.
        session
            .upsert_node("Person", sorted_node_id(1), &node_record("Alice", Some(30)))
            .unwrap();
        session.commit_batch().await.unwrap();
        assert_eq!(session.current.manifest.wal_segments.len(), 1);

        // Threshold 4 > 1 → no-op, no SST flush.
        let flushed = session.maybe_flush(4).await.unwrap();
        assert!(!flushed);
        assert_eq!(session.current.manifest.wal_segments.len(), 1);
        assert_eq!(session.current.manifest.ssts.len(), 0);

        // Threshold 0 → "disabled", still a no-op even when the manifest
        // has segments. Lets callers express "off" without an `Option`.
        let flushed = session.maybe_flush(0).await.unwrap();
        assert!(!flushed);
        assert_eq!(session.current.manifest.wal_segments.len(), 1);
    }

    #[tokio::test]
    async fn maybe_flush_truncates_wal_when_threshold_crossed() {
        // N1 regression: without this, every commit_batch leaves a wal
        // segment in the manifest forever and cold-start replays them
        // all on the next mount. Verify maybe_flush clears them once a
        // configurable threshold is crossed.
        let store = make_store();
        let paths = make_paths("ingest-maybe-flush-threshold");
        let mut session = WriterSession::open(store, paths).await.unwrap();

        for i in 0..3 {
            session
                .upsert_node(
                    "Person",
                    sorted_node_id(i),
                    &node_record(&format!("p{}", i), Some(20 + i as i32)),
                )
                .unwrap();
            session.commit_batch().await.unwrap();
        }
        assert_eq!(session.current.manifest.wal_segments.len(), 3);
        assert_eq!(session.current.manifest.ssts.len(), 0);

        let flushed = session.maybe_flush(3).await.unwrap();
        assert!(flushed);
        // Flush retired the in-flight WAL into SSTs and cleared the
        // segment list — cold-start now just opens the manifest, no
        // replay needed.
        assert_eq!(session.current.manifest.wal_segments.len(), 0);
        assert!(!session.current.manifest.ssts.is_empty());
    }

    #[tokio::test]
    async fn second_open_fences_first() {
        let store = make_store();
        let paths = make_paths("ingest-fence");

        let mut session_a = WriterSession::open(store.clone(), paths.clone())
            .await
            .unwrap();
        let session_b = WriterSession::open(store, paths).await.unwrap();
        // The fresh session_b bumped the epoch; session_a's fence is
        // now stale and any commit_batch must fail with Fenced.
        let alice = sorted_node_id(1);
        session_a
            .upsert_node("Person", alice, &node_record("Alice", Some(30)))
            .unwrap();
        let err = session_a.commit_batch().await.unwrap_err();
        match err {
            Error::Fenced { mine, current } => {
                assert!(mine < current);
            }
            other => panic!("expected Fenced, got {other:?}"),
        }
        // session_b can still ingest cleanly.
        drop(session_b);
    }

    #[tokio::test]
    async fn reopen_recovers_a_fenced_session_in_place() {
        let store = make_store();
        let paths = make_paths("ingest-reopen");

        let mut session_a = WriterSession::open(store.clone(), paths.clone())
            .await
            .unwrap();
        // A durable record from before the fence must survive the reopen.
        let alice = sorted_node_id(1);
        session_a
            .upsert_node("Person", alice, &node_record("Alice", Some(30)))
            .unwrap();
        session_a.commit_batch().await.unwrap();

        // A second open fences session_a; its next commit is terminal.
        let session_b = WriterSession::open(store.clone(), paths.clone())
            .await
            .unwrap();
        drop(session_b);
        session_a
            .upsert_node("Person", sorted_node_id(2), &node_record("Bob", None))
            .unwrap();
        let err = session_a.commit_batch().await.unwrap_err();
        assert!(
            err.requires_writer_reopen(),
            "a fence must classify as drop-and-reopen, got {err:?}"
        );

        // Reopen in place: the session claims a fresh epoch and writes again.
        session_a.reopen().await.unwrap();
        assert!(!session_a.is_poisoned());
        assert_eq!(
            session_a.pending_len(),
            0,
            "the un-ACKed pending batch must not survive the reopen"
        );
        session_a
            .upsert_node("Person", sorted_node_id(3), &node_record("Cara", None))
            .unwrap();
        session_a.commit_batch().await.unwrap();

        let snap = session_a.snapshot();
        assert!(snap.lookup_node("Person", alice).await.unwrap().is_some());
        assert!(snap
            .lookup_node("Person", sorted_node_id(3))
            .await
            .unwrap()
            .is_some());
        assert!(
            snap.lookup_node("Person", sorted_node_id(2))
                .await
                .unwrap()
                .is_none(),
            "the fenced commit was never ACKed and must not resurrect"
        );
    }

    #[tokio::test]
    async fn reopen_clears_a_poisoned_session() {
        // Same orphan-collision terminal failure as the poisoning test
        // above; `reopen` must clear the poison and accept commits again.
        let store = make_store();
        let paths = make_paths("ingest-reopen-poison");

        let mut session = WriterSession::open(store.clone(), paths.clone())
            .await
            .unwrap();
        let wal_store = WalStore::new(store.clone(), paths.clone());
        let mut orphan = WalSegment::new(1);
        orphan.push(WalRecord {
            lsn: 1,
            payload: WalEntry {
                key: MemKey::Node {
                    id: sorted_node_id(99),
                },
                op: WalOp::Upsert(b"ghost".to_vec()),
                lsn: 1,
            }
            .encode()
            .unwrap(),
        });
        wal_store.append_segment(&orphan).await.unwrap();

        session
            .upsert_node("Person", sorted_node_id(1), &node_record("Ada", None))
            .unwrap();
        let err = session.commit_batch().await.unwrap_err();
        assert!(err.requires_writer_reopen(), "got {err:?}");
        assert!(session.is_poisoned());

        // The terminal attempt left an orphan manifest body at base+1 whose
        // WAL slot holds the FOREIGN ghost segment (coinciding last_lsn,
        // different content). The stalled-commit repair must refuse to adopt
        // it — the content hash vetoes — and delete the orphan instead, so
        // reopen succeeds directly, clears the poison, and neither Ada's
        // never-acked write nor the ghost record is resurrected.
        session.reopen().await.unwrap();
        assert!(!session.is_poisoned());
        let snap = session.snapshot();
        assert!(
            snap.lookup_node("Person", sorted_node_id(1))
                .await
                .unwrap()
                .is_none(),
            "the never-acked write must not survive the repair"
        );
        assert!(
            snap.lookup_node("Person", sorted_node_id(99))
                .await
                .unwrap()
                .is_none(),
            "the foreign ghost record must not be adopted"
        );
        drop(snap);
        session
            .upsert_node("Person", sorted_node_id(2), &node_record("Bea", None))
            .unwrap();
        session.commit_batch().await.unwrap();
    }

    #[tokio::test]
    async fn write_memtable_snapshot_now_persists_and_speeds_cold_start() {
        // Writer 1: upsert + commit + snapshot. Writer 2 (cold start)
        // must see the data without replaying any WAL records — the
        // snapshot covers them.
        let store = make_store();
        let paths = make_paths("ingest-auto-snap");

        let mut session = WriterSession::open(store.clone(), paths.clone())
            .await
            .unwrap();
        let alice = sorted_node_id(1);
        session
            .upsert_node("Person", alice, &node_record("Alice", Some(30)))
            .unwrap();
        session.commit_batch().await.unwrap();
        session.write_memtable_snapshot_now().await.unwrap();

        // The blob lives at the canonical path. Use the store directly
        // so the test stays storage-agnostic.
        let head = store.head(&paths.memtable_snapshot()).await.unwrap();
        assert!(head.size > 0);

        // Cold start: a new writer recovers from the snapshot rather
        // than the WAL. Data must still be visible.
        drop(session);
        let session2 = WriterSession::open(store, paths).await.unwrap();
        let snap = session2.snapshot();
        let view = snap.lookup_node("Person", alice).await.unwrap().unwrap();
        assert_eq!(
            view.properties.get("name"),
            Some(&Value::Str("Alice".into()))
        );
        drop(snap);
        // next_lsn must continue from the snapshot's last_lsn, not
        // restart from 1.
        assert!(session2.next_lsn() > 1);
    }

    #[tokio::test]
    async fn stale_snapshot_cannot_resurrect_node_after_full_bucket_tombstone_gc() {
        let store = make_store();
        let paths = make_paths("ingest-snapshot-gc-hwm");
        let alice = sorted_node_id(1);
        let graph_schema = schema();

        let mut session = WriterSession::open(store.clone(), paths.clone())
            .await
            .unwrap();
        session
            .upsert_node("Person", alice, &node_record("Alice", Some(30)))
            .unwrap();
        session.commit_batch().await.unwrap();
        // This v2 snapshot is valid now and contains Alice, but remains at the
        // overwritten cache path after the following flush.
        session.write_memtable_snapshot_now().await.unwrap();
        session.flush(graph_schema.clone()).await.unwrap();

        // Do not write another snapshot: preserve the dangerous pre-delete
        // body, then fully reconcile and GC Alice's upsert+tombstone.
        session.tombstone_node("Person", alice).unwrap();
        session.commit_batch().await.unwrap();
        session.flush(graph_schema.clone()).await.unwrap();
        session.compact_l0(&graph_schema).await.unwrap();
        assert!(
            session
                .current
                .manifest
                .ssts
                .iter()
                .all(|sst| sst.kind != SstKind::Nodes),
            "the fixture must lower the node SST high-water to zero"
        );
        drop(session);

        let reopened = WriterSession::open(store, paths).await.unwrap();
        assert!(
            reopened
                .snapshot()
                .lookup_node("Person", alice)
                .await
                .unwrap()
                .is_none(),
            "the pre-delete snapshot must not resurrect a fully GC'd node"
        );
    }

    // ── Offline SST builder + attach (RFC-023) ──────────────────────────

    #[tokio::test]
    async fn attach_built_node_sst_is_queryable_on_fresh_namespace() {
        use crate::flush::builder::{build_node_sst, NodeInput};
        let store = make_store();
        let paths = make_paths("attach-nodes");

        let id_bytes = {
            let mut b = [0u8; 16];
            b[15] = 1;
            b
        };
        let mut props = BTreeMap::new();
        props.insert("name".to_string(), Value::Str("Alice".into()));
        // Build the SST OUT-OF-BAND — no live writer involved.
        let built = build_node_sst(
            &paths,
            &schema(),
            "Person",
            vec![NodeInput {
                id: id_bytes,
                properties: props,
                tombstone: false,
            }],
        )
        .unwrap()
        .expect("non-empty rows yield a BuiltSst");

        // Attach into a FRESH session on the same paths + store.
        let mut session = WriterSession::open(store, paths).await.unwrap();
        let outcome = session.attach_ssts(vec![built], schema()).await.unwrap();
        assert_eq!(outcome.ssts_written, 1);
        assert_eq!(outcome.committed.manifest.ssts.len(), 1);
        assert!(outcome.committed.manifest.wal_segments.is_empty());

        // The attached node is queryable.
        let alice = NodeId::from_uuid(Uuid::from_bytes(id_bytes));
        let snap = session.snapshot();
        let view = snap.lookup_node("Person", alice).await.unwrap().unwrap();
        assert_eq!(
            view.properties.get("name"),
            Some(&Value::Str("Alice".into()))
        );
    }

    #[tokio::test]
    async fn attach_independently_built_labels_preserves_each_label_id() {
        use crate::flush::builder::{build_node_sst, NodeInput};

        let store = make_store();
        let paths = make_paths("attach-two-labels");
        let attached_schema = SchemaBuilder::new()
            .label(LabelDef {
                name: "Alpha".into(),
                properties: vec![PropertyDef::new("name", DataType::Utf8, false).unwrap()],
            })
            .unwrap()
            .label(LabelDef {
                name: "Beta".into(),
                properties: vec![PropertyDef::new("name", DataType::Utf8, false).unwrap()],
            })
            .unwrap()
            .build();
        let row = |id: u8, name: &str| NodeInput {
            id: *sorted_node_id(id).as_bytes(),
            properties: BTreeMap::from([("name".into(), Value::Str(name.into()))]),
            tombstone: false,
        };

        // Build independently and attach in reverse catalog order. Both
        // builders must still bake Alpha=0/Beta=1 from the shared schema.
        let beta = build_node_sst(&paths, &attached_schema, "Beta", vec![row(2, "beta")])
            .unwrap()
            .unwrap();
        let alpha = build_node_sst(&paths, &attached_schema, "Alpha", vec![row(1, "alpha")])
            .unwrap()
            .unwrap();

        let mut session = WriterSession::open(store, paths).await.unwrap();
        session
            .attach_ssts(vec![beta, alpha], attached_schema)
            .await
            .unwrap();

        let snapshot = session.snapshot();
        let alpha_rows = snapshot.scan_label("Alpha").await.unwrap();
        let beta_rows = snapshot.scan_label("Beta").await.unwrap();
        assert_eq!(
            alpha_rows.iter().map(|row| row.id).collect::<Vec<_>>(),
            vec![sorted_node_id(1)]
        );
        assert_eq!(
            beta_rows.iter().map(|row| row.id).collect::<Vec<_>>(),
            vec![sorted_node_id(2)]
        );
        assert!(alpha_rows[0].labels.contains("Alpha"));
        assert!(!alpha_rows[0].labels.contains("Beta"));
        assert!(beta_rows[0].labels.contains("Beta"));
        assert!(!beta_rows[0].labels.contains("Alpha"));
    }

    #[tokio::test]
    async fn attach_rejects_conflicting_legacy_label_maps_before_io() {
        use crate::flush::builder::{build_node_sst, NodeInput};

        let store = make_store();
        let paths = make_paths("attach-label-conflict");
        let one_label_schema = |name: &str| {
            SchemaBuilder::new()
                .label(LabelDef {
                    name: name.into(),
                    properties: Vec::new(),
                })
                .unwrap()
                .build()
        };
        let alpha_schema = one_label_schema("Alpha");
        let beta_schema = one_label_schema("Beta");
        let alpha = build_node_sst(
            &paths,
            &alpha_schema,
            "Alpha",
            vec![NodeInput {
                id: *sorted_node_id(1).as_bytes(),
                properties: BTreeMap::new(),
                tombstone: false,
            }],
        )
        .unwrap()
        .unwrap();
        let beta = build_node_sst(
            &paths,
            &beta_schema,
            "Beta",
            vec![NodeInput {
                id: *sorted_node_id(2).as_bytes(),
                properties: BTreeMap::new(),
                tombstone: false,
            }],
        )
        .unwrap()
        .unwrap();
        let alpha_body = alpha.relative_path().to_string();
        let beta_body = beta.relative_path().to_string();
        let combined_schema = SchemaBuilder::new()
            .label(alpha_schema.label("Alpha").unwrap().clone())
            .unwrap()
            .label(beta_schema.label("Beta").unwrap().clone())
            .unwrap()
            .build();

        let mut session = WriterSession::open(store.clone(), paths.clone())
            .await
            .unwrap();
        let error = session
            .attach_ssts(vec![alpha, beta], combined_schema)
            .await
            .unwrap_err();
        assert!(
            format!("{error:?}").contains("dictionary conflict"),
            "unexpected error: {error:?}"
        );
        let prefix = paths.namespace_prefix();
        for relative in [alpha_body, beta_body] {
            let absolute =
                object_store::path::Path::from(format!("{}/{}", prefix.as_ref(), relative));
            assert!(
                store.head(&absolute).await.is_err(),
                "preflight must reject before PUT {absolute}"
            );
        }
        assert!(session.current.manifest.ssts.is_empty());
    }

    #[tokio::test]
    async fn attach_into_nonfresh_namespace_is_rejected() {
        use crate::flush::builder::{build_node_sst, NodeInput};
        let store = make_store();
        let paths = make_paths("attach-nonfresh");
        let mut session = WriterSession::open(store, paths.clone()).await.unwrap();
        // Make the namespace non-fresh (a committed WAL segment).
        session
            .upsert_node("Person", sorted_node_id(1), &node_record("Alice", Some(30)))
            .unwrap();
        let _ = session.commit_batch().await.unwrap();

        let built = build_node_sst(
            &paths,
            &schema(),
            "Person",
            vec![NodeInput {
                id: [0u8; 16],
                properties: BTreeMap::new(),
                tombstone: false,
            }],
        )
        .unwrap()
        .unwrap();
        let err = session
            .attach_ssts(vec![built], schema())
            .await
            .unwrap_err();
        assert!(
            format!("{err:?}").contains("fresh"),
            "expected fresh-namespace guard, got {err:?}"
        );
    }

    #[tokio::test]
    async fn builder_dedups_duplicate_node_ids_keeping_last() {
        use crate::flush::builder::{build_node_sst, NodeInput};
        let store = make_store();
        let paths = make_paths("attach-dedup");
        let id = {
            let mut b = [0u8; 16];
            b[15] = 7;
            b
        };
        let mk = |name: &str| {
            let mut p = BTreeMap::new();
            p.insert("name".to_string(), Value::Str(name.into()));
            NodeInput {
                id,
                properties: p,
                tombstone: false,
            }
        };
        // Same id twice — "Old" then "New". Keep-LAST ⇒ "New".
        let built = build_node_sst(&paths, &schema(), "Person", vec![mk("Old"), mk("New")])
            .unwrap()
            .unwrap();
        assert_eq!(built.row_count(), 1, "duplicate ids collapse to one row");

        let mut session = WriterSession::open(store, paths).await.unwrap();
        session.attach_ssts(vec![built], schema()).await.unwrap();
        let node = NodeId::from_uuid(Uuid::from_bytes(id));
        let snap = session.snapshot();
        let view = snap.lookup_node("Person", node).await.unwrap().unwrap();
        assert_eq!(
            view.properties.get("name"),
            Some(&Value::Str("New".into())),
            "keep-last upsert semantics"
        );
    }

    #[tokio::test]
    async fn attach_built_nodes_and_edges_is_traversable() {
        use crate::flush::builder::{build_edge_ssts, build_node_sst, EdgeInput, NodeInput};
        let store = make_store();
        let paths = make_paths("attach-graph");
        let a = {
            let mut b = [0u8; 16];
            b[15] = 1;
            b
        };
        let z = {
            let mut b = [0u8; 16];
            b[15] = 2;
            b
        };
        let node = |id: [u8; 16], name: &str| {
            let mut p = BTreeMap::new();
            p.insert("name".to_string(), Value::Str(name.into()));
            NodeInput {
                id,
                properties: p,
                tombstone: false,
            }
        };
        let nodes = build_node_sst(
            &paths,
            &schema(),
            "Person",
            vec![node(a, "A"), node(z, "Z")],
        )
        .unwrap()
        .unwrap();
        let edges = build_edge_ssts(
            &paths,
            &schema(),
            "KNOWS",
            vec![EdgeInput {
                src: a,
                dst: z,
                properties: BTreeMap::new(),
                tombstone: false,
            }],
        )
        .unwrap();
        assert_eq!(edges.len(), 2, "forward + inverse CSR");

        let mut all = vec![nodes];
        all.extend(edges);
        let mut session = WriterSession::open(store, paths).await.unwrap();
        let outcome = session.attach_ssts(all, schema()).await.unwrap();
        assert_eq!(outcome.ssts_written, 3, "1 node + 2 edge SSTs");

        // The graph is traversable: A -KNOWS-> Z.
        let aid = NodeId::from_uuid(Uuid::from_bytes(a));
        let zid = NodeId::from_uuid(Uuid::from_bytes(z));
        let snap = session.snapshot();
        let out = snap.out_edges("KNOWS", aid).await.unwrap();
        assert_eq!(out.edges.len(), 1);
        assert_eq!(out.edges[0].dst, zid);
    }

    #[tokio::test]
    async fn create_unique_constraint_sets_flag_and_create_index_marks_indexed() {
        let store = make_store();
        let paths = make_paths("ingest-constraint");
        let mut s = WriterSession::open(store, paths).await.unwrap();
        s.upsert_node("Person", NodeId::new(), &node_record("Alice", Some(30)))
            .unwrap();
        s.upsert_node("Person", NodeId::new(), &node_record("Bob", Some(40)))
            .unwrap();
        s.commit_batch().await.unwrap();

        // No duplicates → the unique constraint commits and flips the schema flag.
        let v = s.create_unique_constraint("Person", "name").await.unwrap();
        assert!(v >= 1);
        assert_eq!(s.pending_len(), 0, "DDL stages no memtable rows");
        let snap = s.snapshot();
        let name = snap
            .manifest()
            .manifest
            .schema
            .label("Person")
            .unwrap()
            .properties
            .iter()
            .find(|p| p.name == "name")
            .unwrap();
        assert!(name.unique);
        drop(snap);

        // CREATE INDEX marks the property indexed (non-unique).
        s.create_property_index("Person", "age").await.unwrap();
        let snap = s.snapshot();
        let age = snap
            .manifest()
            .manifest
            .schema
            .label("Person")
            .unwrap()
            .properties
            .iter()
            .find(|p| p.name == "age")
            .unwrap();
        assert!(age.indexed);
    }

    #[tokio::test]
    async fn create_unique_constraint_rejects_when_data_already_violates() {
        let store = make_store();
        let paths = make_paths("ingest-constraint-dup");
        let mut s = WriterSession::open(store, paths).await.unwrap();
        s.upsert_node("Person", NodeId::new(), &node_record("Dup", Some(1)))
            .unwrap();
        s.upsert_node("Person", NodeId::new(), &node_record("Dup", Some(2)))
            .unwrap();
        s.commit_batch().await.unwrap();

        let err = s
            .create_unique_constraint("Person", "name")
            .await
            .unwrap_err();
        assert!(matches!(err, Error::Precondition(_)), "got {err:?}");
        // Rejected before any commit: schema unchanged.
        assert!(s
            .snapshot()
            .manifest()
            .manifest
            .schema
            .label("Person")
            .and_then(|l| l.properties.iter().find(|p| p.name == "name"))
            .map(|p| !p.unique)
            .unwrap_or(true));
    }

    #[tokio::test]
    async fn composite_unique_constraint_rejects_existing_duplicate_tuple() {
        let store = make_store();
        let paths = make_paths("ingest-composite-dup");
        let mut s = WriterSession::open(store, paths).await.unwrap();
        // Two nodes share the same (name, age) tuple.
        s.upsert_node("Person", NodeId::new(), &node_record("Dup", Some(7)))
            .unwrap();
        s.upsert_node("Person", NodeId::new(), &node_record("Dup", Some(7)))
            .unwrap();
        s.commit_batch().await.unwrap();

        let props = vec!["name".to_string(), "age".to_string()];
        let err = s
            .create_unique_constraint_named(None, "Person", &props, false)
            .await
            .unwrap_err();
        assert!(matches!(err, Error::Precondition(_)), "got {err:?}");
        // Nothing recorded: rejected before any commit.
        assert!(s
            .snapshot()
            .manifest()
            .manifest
            .schema
            .constraints
            .is_empty());
    }

    #[tokio::test]
    async fn composite_unique_constraint_allows_distinct_tuples_and_records_it() {
        let store = make_store();
        let paths = make_paths("ingest-composite-ok");
        let mut s = WriterSession::open(store, paths).await.unwrap();
        s.upsert_node("Person", NodeId::new(), &node_record("Ann", Some(7)))
            .unwrap();
        // Same name, different age → the tuple is distinct, so it is allowed.
        s.upsert_node("Person", NodeId::new(), &node_record("Ann", Some(8)))
            .unwrap();
        s.commit_batch().await.unwrap();

        let props = vec!["name".to_string(), "age".to_string()];
        s.create_unique_constraint_named(Some("uq_pa"), "Person", &props, false)
            .await
            .unwrap();
        let snap = s.snapshot();
        let schema = &snap.manifest().manifest.schema;
        assert_eq!(schema.constraints.len(), 1);
        assert_eq!(schema.constraints[0].name, "uq_pa");
        assert_eq!(schema.constraints[0].properties, props);
        // A composite constraint must NOT flip the single-property unique flag.
        let name_unique = schema
            .label("Person")
            .and_then(|l| l.properties.iter().find(|p| p.name == "name"))
            .map(|p| p.unique)
            .unwrap_or(false);
        assert!(!name_unique, "composite must not mark `name` itself unique");
    }

    #[tokio::test]
    async fn unique_constraint_if_not_exists_is_idempotent_else_errors() {
        let store = make_store();
        let paths = make_paths("ingest-ine");
        let mut s = WriterSession::open(store, paths).await.unwrap();
        s.upsert_node("Person", NodeId::new(), &node_record("Ann", Some(1)))
            .unwrap();
        s.commit_batch().await.unwrap();

        let props = vec!["name".to_string()];
        let v1 = s
            .create_unique_constraint_named(None, "Person", &props, false)
            .await
            .unwrap();
        // Re-declaring WITHOUT `IF NOT EXISTS` is an error.
        let err = s
            .create_unique_constraint_named(None, "Person", &props, false)
            .await
            .unwrap_err();
        assert!(matches!(err, Error::Precondition(_)), "got {err:?}");
        // Re-declaring WITH `IF NOT EXISTS` is a no-op (no new manifest version).
        let v2 = s
            .create_unique_constraint_named(None, "Person", &props, true)
            .await
            .unwrap();
        assert_eq!(v2, v1, "IF NOT EXISTS must not commit a new version");
    }

    fn int_record(prop: &str, n: i64) -> NodeWriteRecord {
        let mut props: BTreeMap<String, Value> = BTreeMap::new();
        props.insert(prop.into(), Value::I64(n));
        NodeWriteRecord {
            properties: props,
            schema_version: 1,
            ..Default::default()
        }
    }

    #[tokio::test]
    async fn unique_probe_tracks_committed_staged_and_discarded_writes() {
        use crate::unique_index::UniqueProbe;

        let store = make_store();
        let paths = make_paths("ingest-unique-probe");
        let mut s = WriterSession::open(store, paths).await.unwrap();

        // Committed holder of code=7.
        let x = sorted_node_id(1);
        s.upsert_node("Account", x, &int_record("code", 7)).unwrap();
        s.commit_batch().await.unwrap();

        let seven = Value::I64(7);
        assert_eq!(
            s.unique_probe("Account", &[("code", &seven)], None)
                .await
                .unwrap(),
            UniqueProbe::Conflict(x)
        );
        assert_eq!(
            s.unique_index().populate_scans(),
            1,
            "first probe scans once"
        );
        // A node may keep / rewrite its own value.
        assert_eq!(
            s.unique_probe("Account", &[("code", &seven)], Some(x))
                .await
                .unwrap(),
            UniqueProbe::NoConflict
        );
        assert_eq!(
            s.unique_index().populate_scans(),
            1,
            "warm probes do not rescan"
        );

        // Read-your-own-writes: a STAGED (uncommitted) node claims code=9…
        let y = sorted_node_id(2);
        let nine = Value::I64(9);
        s.upsert_node("Account", y, &int_record("code", 9)).unwrap();
        assert_eq!(
            s.unique_probe("Account", &[("code", &nine)], None)
                .await
                .unwrap(),
            UniqueProbe::Conflict(y)
        );
        // …a staged rewrite frees 9 and claims 10 in the same batch…
        let ten = Value::I64(10);
        s.upsert_node("Account", y, &int_record("code", 10))
            .unwrap();
        assert_eq!(
            s.unique_probe("Account", &[("code", &nine)], None)
                .await
                .unwrap(),
            UniqueProbe::NoConflict
        );
        assert_eq!(
            s.unique_probe("Account", &[("code", &ten)], None)
                .await
                .unwrap(),
            UniqueProbe::Conflict(y)
        );
        // …and a staged tombstone frees 10 too.
        s.tombstone_node("Account", y).unwrap();
        assert_eq!(
            s.unique_probe("Account", &[("code", &ten)], None)
                .await
                .unwrap(),
            UniqueProbe::NoConflict
        );
        assert_eq!(
            s.unique_index().populate_scans(),
            1,
            "staged maintenance must not force rescans"
        );

        // Stage a claim on 11, then discard the batch: the index must undo
        // only the staged state and keep its committed map hot.
        s.upsert_node("Account", y, &int_record("code", 11))
            .unwrap();
        s.discard_batch();
        let eleven = Value::I64(11);
        assert_eq!(
            s.unique_probe("Account", &[("code", &eleven)], None)
                .await
                .unwrap(),
            UniqueProbe::NoConflict
        );
        assert_eq!(
            s.unique_probe("Account", &[("code", &seven)], None)
                .await
                .unwrap(),
            UniqueProbe::Conflict(x)
        );
        assert_eq!(
            s.unique_index().populate_scans(),
            1,
            "discard rolls back touched ids without a corpus rescan"
        );

        // A successful commit promotes the staged map state to the next
        // rollback baseline. Discarding a later rewrite must restore code=12,
        // again without invalidating the populated constraint map.
        let twelve = Value::I64(12);
        s.upsert_node("Account", y, &int_record("code", 12))
            .unwrap();
        s.commit_batch().await.unwrap();
        assert_eq!(
            s.unique_probe("Account", &[("code", &twelve)], None)
                .await
                .unwrap(),
            UniqueProbe::Conflict(y)
        );
        let thirteen = Value::I64(13);
        s.upsert_node("Account", y, &int_record("code", 13))
            .unwrap();
        s.discard_batch();
        assert_eq!(
            s.unique_probe("Account", &[("code", &twelve)], None)
                .await
                .unwrap(),
            UniqueProbe::Conflict(y)
        );
        assert_eq!(
            s.unique_probe("Account", &[("code", &thirteen)], None)
                .await
                .unwrap(),
            UniqueProbe::NoConflict
        );
        assert_eq!(s.unique_index().populate_scans(), 1);

        // Values without a canonical scalar encoding are not indexed.
        let list = Value::List(vec![Value::I64(1)]);
        assert_eq!(
            s.unique_probe("Account", &[("code", &list)], None)
                .await
                .unwrap(),
            UniqueProbe::Unindexable
        );
    }

    #[tokio::test]
    async fn transactional_postings_track_value_label_tombstone_and_lifecycle() {
        let store = make_store();
        let paths = make_paths("ingest-transactional-postings-lifecycle");
        let mut s = WriterSession::open(store.clone(), paths.clone())
            .await
            .unwrap();
        s.create_property_index("Person", "key").await.unwrap();

        let keyed = |value: &str| NodeWriteRecord {
            properties: BTreeMap::from([("key".into(), Value::Str(value.into()))]),
            schema_version: 1,
            ..Default::default()
        };
        let a = sorted_node_id(1);
        let b = sorted_node_id(2);
        let c = sorted_node_id(3);
        s.upsert_node("Person", a, &keyed("red")).unwrap();
        s.upsert_node("Person", b, &keyed("blue")).unwrap();
        s.upsert_node("Person", c, &keyed("gone")).unwrap();
        s.commit_batch().await.unwrap();

        // Populate a committed baseline once. The same `(label, property)` map
        // is used for unique conflict probes and non-unique posting lists.
        let red = Value::Str("red".into());
        assert_eq!(
            s.unique_probe("Person", &[("key", &red)], None)
                .await
                .unwrap(),
            crate::unique_index::UniqueProbe::Conflict(a)
        );
        // 3.6: that probe may seed only its own key (a point seed). Populate
        // the complete committed map the way the scan fallback does.
        let views = s.overlay_snapshot().scan_label("Person").await.unwrap();
        s.unique_index().populate(
            "Person",
            &["key".to_string()],
            views.iter().map(|v| (v.id, &*v.properties)),
        );
        let scans = s.unique_index().populate_scans();

        // Change a label, change another value, and tombstone a third node in
        // one batch. Overlay equality reads must see every mutation without a
        // new population scan.
        s.upsert_node_with_labels(vec!["Other".into()], a, &keyed("red"))
            .unwrap();
        s.upsert_node("Person", b, &keyed("green")).unwrap();
        s.tombstone_node("Person", c).unwrap();
        let overlay = s.overlay_snapshot();
        assert!(overlay
            .lookup_nodes_by_property("Person", "key", "red")
            .await
            .unwrap()
            .is_empty());
        assert_eq!(
            overlay
                .lookup_nodes_by_property("Person", "key", "green")
                .await
                .unwrap()
                .iter()
                .map(|view| view.id)
                .collect::<Vec<_>>(),
            vec![b]
        );
        assert!(overlay
            .lookup_nodes_by_property("Person", "key", "gone")
            .await
            .unwrap()
            .is_empty());
        drop(overlay);
        assert_eq!(s.unique_index().populate_scans(), scans);

        // Rollback restores the warm committed postings exactly.
        s.discard_batch();
        let blue = Value::Str("blue".into());
        let gone = Value::Str("gone".into());
        assert_eq!(
            s.unique_probe("Person", &[("key", &red)], None)
                .await
                .unwrap(),
            crate::unique_index::UniqueProbe::Conflict(a)
        );
        assert_eq!(
            s.unique_probe("Person", &[("key", &blue)], None)
                .await
                .unwrap(),
            crate::unique_index::UniqueProbe::Conflict(b)
        );
        assert_eq!(
            s.unique_probe("Person", &[("key", &gone)], None)
                .await
                .unwrap(),
            crate::unique_index::UniqueProbe::Conflict(c)
        );
        assert_eq!(s.unique_index().populate_scans(), scans);

        // Commit and flush preserve the logical map.
        s.upsert_node_with_labels(vec!["Other".into()], a, &keyed("red"))
            .unwrap();
        s.upsert_node("Person", b, &keyed("green")).unwrap();
        s.tombstone_node("Person", c).unwrap();
        s.commit_batch().await.unwrap();
        let schema = s.schema().clone();
        s.flush(schema).await.unwrap();
        let green = Value::Str("green".into());
        assert_eq!(
            s.unique_probe("Person", &[("key", &green)], None)
                .await
                .unwrap(),
            crate::unique_index::UniqueProbe::Conflict(b)
        );
        assert_eq!(s.unique_index().populate_scans(), scans);

        // Relevant DDL invalidates maps; the next probe rebuilds exactly once.
        s.create_property_index("Person", "secondary")
            .await
            .unwrap();
        assert_eq!(
            s.unique_probe("Person", &[("key", &green)], None)
                .await
                .unwrap(),
            crate::unique_index::UniqueProbe::Conflict(b)
        );
        // 3.6: at most once; a point seed answers the String key without a scan.
        assert!(s.unique_index().populate_scans() <= scans + 1);

        // Reopen owns a fresh transactional index and repopulates from durable
        // state, while still observing the committed label/value/tombstone set.
        drop(s);
        let reopened = WriterSession::open(store, paths).await.unwrap();
        assert_eq!(reopened.unique_index().populate_scans(), 0);
        assert_eq!(
            reopened
                .unique_probe("Person", &[("key", &green)], None)
                .await
                .unwrap(),
            crate::unique_index::UniqueProbe::Conflict(b)
        );
        assert!(reopened.unique_index().populate_scans() <= 1);
    }

    #[tokio::test]
    async fn non_unique_memtable_only_lookup_builds_claimants_once() {
        let mut s = WriterSession::open(make_store(), make_paths("ingest-equality-memtable-only"))
            .await
            .unwrap();
        s.create_property_index("Doc", "key").await.unwrap();
        for i in 0..500u16 {
            let id = NodeId::new();
            let record = NodeWriteRecord {
                properties: BTreeMap::from([("key".into(), Value::Str(i.to_string()))]),
                schema_version: 1,
                ..Default::default()
            };
            s.upsert_node("Doc", id, &record).unwrap();
        }
        s.commit_batch().await.unwrap();

        let claimant_scans = s.property_index_cache().memtable_population_scans();
        let snap = s.snapshot();
        for i in 0..500u16 {
            assert_eq!(
                snap.lookup_nodes_by_property("Doc", "key", &i.to_string())
                    .await
                    .unwrap()
                    .len(),
                1
            );
        }
        assert_eq!(
            s.property_index_cache().memtable_population_scans() - claimant_scans,
            1,
            "a fresh store must index its committed memtable once, not label-scan per key"
        );
    }

    #[tokio::test]
    async fn unique_probe_empty_rollback_keeps_population_hot() {
        use crate::unique_index::UniqueProbe;

        let store = make_store();
        let paths = make_paths("ingest-unique-empty-rollback");
        let mut s = WriterSession::open(store, paths).await.unwrap();
        let x = sorted_node_id(1);
        s.upsert_node("Account", x, &int_record("code", 7)).unwrap();
        s.commit_batch().await.unwrap();

        let seven = Value::I64(7);
        assert_eq!(
            s.unique_probe("Account", &[("code", &seven)], None)
                .await
                .unwrap(),
            UniqueProbe::Conflict(x)
        );
        assert_eq!(s.unique_index().populate_scans(), 1);

        assert_eq!(s.discard_batch(), 0);
        assert_eq!(
            s.unique_probe("Account", &[("code", &seven)], None)
                .await
                .unwrap(),
            UniqueProbe::Conflict(x)
        );
        assert_eq!(
            s.unique_index().populate_scans(),
            1,
            "an empty rollback must not invalidate a warm constraint map"
        );
    }

    #[tokio::test]
    async fn unique_probe_edge_only_rollback_keeps_new_population_hot() {
        use crate::unique_index::UniqueProbe;

        let store = make_store();
        let paths = make_paths("ingest-unique-edge-rollback");
        let mut s = WriterSession::open(store, paths).await.unwrap();
        let x = sorted_node_id(1);
        s.upsert_node("Account", x, &int_record("code", 7)).unwrap();
        s.commit_batch().await.unwrap();

        // Populate the constraint map while an edge is staged. Edges cannot
        // affect scan_label, so this is still a committed node baseline.
        s.upsert_edge("LINK", x, sorted_node_id(2), &edge_record())
            .unwrap();
        let seven = Value::I64(7);
        assert_eq!(
            s.unique_probe("Account", &[("code", &seven)], None)
                .await
                .unwrap(),
            UniqueProbe::Conflict(x)
        );
        assert_eq!(s.unique_index().populate_scans(), 1);

        assert_eq!(s.discard_batch(), 1);
        assert_eq!(
            s.unique_probe("Account", &[("code", &seven)], None)
                .await
                .unwrap(),
            UniqueProbe::Conflict(x)
        );
        assert_eq!(
            s.unique_index().populate_scans(),
            1,
            "rolling back only edges must preserve the node map populated in that batch"
        );
    }

    #[tokio::test]
    async fn unique_probe_population_after_node_staging_is_dropped_on_rollback() {
        use crate::unique_index::UniqueProbe;

        let store = make_store();
        let paths = make_paths("ingest-unique-staged-population");
        let mut s = WriterSession::open(store, paths).await.unwrap();
        let x = sorted_node_id(1);
        s.upsert_node("Account", x, &int_record("code", 7)).unwrap();
        s.commit_batch().await.unwrap();

        // No map exists yet when this node is staged, so there is no
        // pre-batch tuple journal from which to reconstruct a committed map.
        let y = sorted_node_id(2);
        s.upsert_node("Account", y, &int_record("code", 9)).unwrap();
        let nine = Value::I64(9);
        assert_eq!(
            s.unique_probe("Account", &[("code", &nine)], None)
                .await
                .unwrap(),
            UniqueProbe::Conflict(y)
        );
        assert_eq!(s.unique_index().populate_scans(), 1);

        assert_eq!(s.discard_batch(), 1);
        let seven = Value::I64(7);
        assert_eq!(
            s.unique_probe("Account", &[("code", &seven)], None)
                .await
                .unwrap(),
            UniqueProbe::Conflict(x)
        );
        assert_eq!(
            s.unique_index().populate_scans(),
            2,
            "a map first built from staged nodes must be removed and rebuilt"
        );
        assert_eq!(
            s.unique_probe("Account", &[("code", &nine)], None)
                .await
                .unwrap(),
            UniqueProbe::NoConflict
        );
        assert_eq!(s.unique_index().populate_scans(), 2);
    }

    #[tokio::test]
    async fn unique_probe_composite_tuples_and_label_scope() {
        use crate::unique_index::UniqueProbe;

        let store = make_store();
        let paths = make_paths("ingest-unique-probe-composite");
        let mut s = WriterSession::open(store, paths).await.unwrap();

        let a = sorted_node_id(1);
        let mut props: BTreeMap<String, Value> = BTreeMap::new();
        props.insert("name".into(), Value::Str("Ann".into()));
        props.insert("age".into(), Value::I64(30));
        s.upsert_node(
            "Person",
            a,
            &NodeWriteRecord {
                properties: props,
                schema_version: 1,
                ..Default::default()
            },
        )
        .unwrap();
        s.commit_batch().await.unwrap();

        let ann = Value::Str("Ann".into());
        let thirty = Value::I64(30);
        let forty = Value::I64(40);
        // Full tuple match conflicts regardless of the pair order passed in.
        assert_eq!(
            s.unique_probe("Person", &[("name", &ann), ("age", &thirty)], None)
                .await
                .unwrap(),
            UniqueProbe::Conflict(a)
        );
        assert_eq!(
            s.unique_probe("Person", &[("age", &thirty), ("name", &ann)], None)
                .await
                .unwrap(),
            UniqueProbe::Conflict(a)
        );
        // A differing element is no conflict.
        assert_eq!(
            s.unique_probe("Person", &[("name", &ann), ("age", &forty)], None)
                .await
                .unwrap(),
            UniqueProbe::NoConflict
        );
        // The same tuple under a different label is out of scope.
        assert_eq!(
            s.unique_probe("Robot", &[("name", &ann), ("age", &thirty)], None)
                .await
                .unwrap(),
            UniqueProbe::NoConflict
        );
    }

    /// Plan item 10 (25 TB readiness): the search publish path survives a
    /// fault at every PUT it makes — delta segment body, `.slb` barrier,
    /// manifest body, and the consolidation output. After each injected
    /// failure a fresh reader must serve the previous committed state
    /// natively, the retried operation must succeed, and a deleting janitor
    /// sweep must reclaim any half-published object without touching live
    /// state.
    #[cfg(all(feature = "vector-index", feature = "text-index"))]
    #[allow(clippy::await_holding_lock)]
    #[tokio::test]
    async fn search_publish_crash_matrix_stays_serving_and_reclaims() {
        use crate::janitor::sweep_orphans;
        use crate::manifest::TextIndexDescriptor;
        use crate::manifest::{VectorIndexDescriptor, VectorMetric, VectorQuantization};

        // Consolidation (the fourth fault point) needs the deterministic
        // force-base policy; every phase here observes policy-dependent state.
        let _env_lock = crate::test_support::SEARCH_COMPACTION_ENV
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let _env_restore = crate::test_support::SearchCompactionEnvRestore::configure();

        let fault = Arc::new(crate::test_support::FaultStore::new(Arc::new(
            InMemory::new(),
        )));
        let store: Arc<dyn ObjectStore> = fault.clone();
        let paths = make_paths("ingest-search-crash-matrix");
        let mut session = WriterSession::open(store.clone(), paths.clone())
            .await
            .unwrap();
        let dim = 4u32;
        session
            .register_vector_index(
                VectorIndexDescriptor {
                    name: "doc_emb".into(),
                    label: "Doc".into(),
                    property: "embedding".into(),
                    dim,
                    metric: VectorMetric::Cosine,
                    r: 16,
                    l_build: 32,
                    alpha: 1.2,
                    quantization: VectorQuantization::None,
                },
                false,
            )
            .await
            .unwrap();
        session
            .register_text_index(
                TextIndexDescriptor::new("doc_ft".into(), "Doc".into(), vec!["body".into()]),
                false,
            )
            .await
            .unwrap();
        let doc_schema = SchemaBuilder::new()
            .label(LabelDef {
                name: "Doc".into(),
                properties: vec![
                    PropertyDef::new("embedding", DataType::FloatVector { dim }, true).unwrap(),
                    PropertyDef::new("body", DataType::Utf8, true).unwrap(),
                ],
            })
            .unwrap()
            .build();
        let doc = |ordinal: u64| {
            let mut props: BTreeMap<String, Value> = BTreeMap::new();
            let mut embedding = vec![0.0f32; dim as usize];
            embedding[0] = 1.0;
            embedding[1] = ordinal as f32 / 16.0;
            props.insert("embedding".into(), Value::Vec(embedding));
            props.insert("body".into(), Value::Str(format!("alpha doc {ordinal}")));
            NodeWriteRecord {
                properties: props,
                schema_version: 1,
                ..Default::default()
            }
        };
        let probe = vec![1.0f32, 0.0, 0.0, 0.0];

        // Baseline: one flushed batch, natively served.
        for ordinal in 0..6u64 {
            session
                .upsert_node("Doc", NodeId::new(), &doc(ordinal))
                .unwrap();
        }
        session.flush(doc_schema.clone()).await.unwrap();
        // The contract is a READER-NODE's view: the last committed manifest
        // with no writer memtable. The writer's own snapshot legitimately
        // falls back while it holds committed-but-unflushed rows — that is
        // the freshness gate, not a failure.
        async fn assert_serving(
            store: &Arc<dyn ObjectStore>,
            paths: &crate::paths::NamespacePaths,
            probe: &[f32],
            expected: usize,
            label: &str,
        ) {
            use crate::search_lsm::{select_search_read_plan, SearchLsmKind, SearchReadPlan};
            let manifest_store = ManifestStore::new(store.clone(), paths.clone());
            let loaded = manifest_store.load_current().await.unwrap();
            let memtable = Memtable::new();
            let view = memtable.snapshot_view();
            let snap = crate::read::Snapshot::new(loaded, &view, store.clone(), paths.clone());
            let manifest = snap.manifest().manifest.clone();
            for (kind, name) in [
                (SearchLsmKind::Vector, "doc_emb"),
                (SearchLsmKind::Text, "doc_ft"),
            ] {
                let plan = select_search_read_plan(&manifest, kind, name);
                // Both are native-serving plans: delta segments before the
                // consolidation, the single-base fast path after it. Only a
                // flat fallback or a bare legacy body would betray a broken
                // publish.
                assert!(
                    matches!(
                        plan,
                        SearchReadPlan::ActiveSegments { .. }
                            | SearchReadPlan::ActiveLegacyBase { .. }
                    ),
                    "{label}: {name} must keep selecting a native plan, got {plan:?}"
                );
            }
            let hits = snap
                .text_search("doc_ft", "Doc", &crate::text::parse_query("alpha"), None)
                .await
                .unwrap()
                .unwrap_or_else(|| panic!("{label}: text generation must serve"));
            assert_eq!(hits.len(), expected, "{label}: full corpus served");
            let (vector_hits, _) = snap
                .try_vector_search_with_point_count("doc_emb", probe, 3, 32)
                .await
                .unwrap()
                .unwrap_or_else(|| panic!("{label}: vector generation must serve"));
            assert_eq!(vector_hits.len(), 3, "{label}: KNN served");
        }
        assert_serving(&store, &paths, &probe, 6, "baseline").await;

        // Fault 1: the FT4 delta segment body PUT fails mid-flush.
        session.upsert_node("Doc", NodeId::new(), &doc(6)).unwrap();
        fault.fail_next_put_containing(".ft4");
        session.flush(doc_schema.clone()).await.unwrap_err();
        assert_serving(&store, &paths, &probe, 6, "after failed ft4 delta PUT").await;

        // Fault 2: the rotated `.slb` barrier PUT fails on the retry.
        fault.fail_next_put_containing(".slb");
        session.flush(doc_schema.clone()).await.unwrap_err();
        assert_serving(&store, &paths, &probe, 6, "after failed barrier PUT").await;

        // Fault 3: the manifest body PUT fails. The write path may retry the
        // commit internally at a fresh version; either way the corpus must
        // land exactly once.
        fault.fail_next_put_containing("manifest/v");
        let _ = session.flush(doc_schema.clone()).await;
        session.flush(doc_schema.clone()).await.unwrap();
        assert_serving(&store, &paths, &probe, 7, "after manifest fault and retry").await;

        // Fault 4: the consolidation output PUT fails; the generation keeps
        // serving its deltas, and the retried consolidation lands.
        fault.fail_next_put_containing("sst/level1");
        let _ = session.compact_l0(&doc_schema).await;
        assert_serving(&store, &paths, &probe, 7, "after failed consolidation PUT").await;
        session.compact_l0(&doc_schema).await.unwrap();
        assert_serving(&store, &paths, &probe, 7, "after retried consolidation").await;

        // The janitor reclaims whatever half-published objects the faults
        // stranded, without breaking the live state.
        let manifest_store = ManifestStore::new(store.clone(), paths.clone());
        let current = manifest_store.load_current().await.unwrap();
        sweep_orphans(
            &manifest_store,
            current.manifest.version,
            std::time::Duration::ZERO,
            10,
            true,
        )
        .await
        .unwrap();
        assert_serving(&store, &paths, &probe, 7, "after deleting sweep").await;
    }
}
