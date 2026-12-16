//! # namidb-storage
//!
//! LSM storage engine on top of [`object_store::ObjectStore`].
//!
//! ## Modules
//!
//! - [`paths`] — canonical key derivations for namespace layouts.
//! - [`manifest`] — manifest document + CAS commit protocol.
//! - [`fence`] — single-writer epoch fencing primitives.
//! - [`error`] — storage-specific error enum.
//! - `wal`, `memtable`, `sst`, `compaction` — coming online incrementally.

#![warn(rust_2018_idioms)]
#![deny(missing_debug_implementations)]

pub mod adjacency;
pub mod background;
pub mod backup;
pub mod cache;
pub mod cache_budget;
pub mod cache_governor; // 3.8 elastic cache budget
pub mod cache_tiers; // 3.7 per-tier cache metrics
pub mod cancel;
pub mod clock_probe;
pub mod cold_path; // 3.6 fcold
pub mod commit_ack; // 3.8 W10
pub mod compact;
// 3.6 fmw
pub mod concurrent;
pub mod deferred_counters; // 3.6 c-write
pub mod deferred_drop;
pub mod edge_property_pages; // 3.7
pub mod error;
pub mod fence;
pub mod flush;
pub mod flush_pool; // 3.7 S2
                    // 3.6 p2
pub mod follower;
pub mod format;
pub mod fresh_objects; // 3.6 r4-uniq
pub mod ingest;
pub mod janitor;
pub mod label_members; // 3.7 q3-labels
pub mod label_set; // 3.7 q5-shared
pub mod load;
pub mod local;
pub mod manifest;
pub mod manifest_slim; // 3.7 S7
pub mod mem_estimate;
pub mod memtable;
pub mod ndv_fold; // 3.6 c-write
pub mod node_cache;
pub(crate) mod node_key_budget; // 3.8 g5
pub mod node_properties; // 3.8 (Q10)
pub mod op_timing; // 3.8 W1
pub mod parallel_edges;
pub mod parallel_meta; // 3.6 c-edges
pub mod parquet_loader;
pub mod paths;
pub mod pin;
pub mod property_index;
pub mod range_cache;
pub mod read;
pub mod reader;
pub mod recovery;
pub mod rel_index;
pub mod replica_liveness; // 3.6 gate r3 (v3-F2)
pub mod replica_store; // 3.6 c-replica
pub mod restore_point;
pub mod route_telemetry;
pub mod search_freshness;
pub mod search_lsm;
pub(crate) mod search_lsm_flush;
pub mod search_progress;
pub mod search_workspace;
pub mod sidecar_fanout;
pub(crate) mod spooled_object;
pub mod sst;
pub mod statement_waits; // 3.8 S10 per-statement waits
pub mod store_keepalive; // 3.6 fcold
pub mod store_limit;
#[cfg(test)]
pub(crate) mod test_process;
#[cfg(test)]
pub(crate) mod test_support;
pub mod text;
pub mod unique_index;
// Commits maintain the tail in every build; only vector search reads it.
#[cfg(test)]
pub(crate) mod kernel_test_support;
pub mod uri;
#[cfg_attr(not(feature = "vector-index"), allow(dead_code))]
pub(crate) mod vector_tail;
pub mod wal;
// 3.6 p
pub mod warm;
pub mod warm_status; // 3.8 W8
                     // 3.6 t1
pub mod search_query_telemetry;
// 3.6 r
pub mod row_route;
// 3.6 v1
#[cfg_attr(not(feature = "vector-index"), allow(dead_code))]
pub mod vector_telemetry;
// 3.6 c-v2
#[cfg_attr(
    not(any(feature = "vector-index", feature = "text-index")),
    allow(dead_code)
)]
pub mod search_tiers;
// 3.6 t2
#[cfg_attr(
    not(any(feature = "vector-index", feature = "text-index")),
    allow(dead_code)
)]
pub mod search_build;
// 3.6 gate 3 (C2)
#[cfg_attr(
    not(any(feature = "vector-index", feature = "text-index")),
    allow(dead_code)
)]
pub mod search_build_split;

pub use adjacency::{
    adjacency_budget_bytes, adjacency_enabled, adjacency_mode, build_adjacency,
    shared_adjacency_cache, AdjacencyCache, AdjacencyKey, AdjacencyMode, AdjacencySource,
    EdgeAdjacency, EdgeSlice, DEFAULT_ADJACENCY_BUDGET_MIB,
};
pub use backup::{
    copy_namespace_snapshot, copy_namespace_snapshot_resumable, delete_namespace_objects,
    has_manifest_pointer, SnapshotCopyReport,
};
pub use cache::{
    shared_sst_cache, sst_cache_budget_bytes, sst_cache_enabled, EdgeStreamBundle, SstCache,
    DEFAULT_SST_CACHE_BUDGET_MIB,
};
pub use cache_budget::{
    cache_max_bytes, default_cache_max_bytes, replica_process, search_index_cache_max_bytes,
    set_memory_ceiling_bytes, set_replica_process, shared_cache_capacities,
    shared_cache_capacity_bytes, shared_cache_usage_bytes, validate_cache_configuration,
    CacheCapacities, CacheTierFloor, DEFAULT_CACHE_MAX_BYTES,
};
pub use cache_governor::{cache_governor_stats, CacheGovernorStats, ElasticTier};
pub use cache_tiers::{cache_tiers, CacheTierStats, TierBudget};
#[cfg(feature = "text-index")]
pub use compact::PreparedTextReanalysis;
pub use compact::{
    compact_l0_to_l1, compaction_due, install_prepared, prepare_compaction,
    validate_search_lsm_env, CompactionBasis, CompactionOutcome, NodeLayoutMigration,
    PreparedCompaction,
};
pub use error::{Error, Result};
pub use fence::{Epoch, WriterFence};
pub use flush::{flush, EdgeWriteRecord, FlushOutcome, NodeWriteRecord};
pub use format::{
    inspect_storage_format, FormatInspection, FormatUpgrade, NodeSstLayout, StorageFormat,
    LEGACY_STORAGE_FORMAT_VERSION, STORAGE_FORMAT_VERSION,
};
// 3.6 fddl
pub use ingest::DropConstraintTarget;
pub use ingest::{
    clear_shared_caches, prune_shared_caches, AutoIndexOutcome, BackgroundFlush,
    BackgroundFlushInstall, BuiltBackgroundFlush, CommitOutcome, HintedDdlOutcome,
    PropertyTypeHint, SessionCaches, StageMark, StagedValue, StoredValueReport, TextAnalyzerChange,
    WriterSession,
};
// 3.6 fw1: commit pipeline and unique point seeds.
pub use ingest::{
    group_commit_pipeline_enabled, pipeline_failures, pipelined_commits,
    records_staged_during_commit_io, unique_point_seed_enabled, unique_point_seeds, CommitWait,
};
// 3.6 c-write: any-type unique point seeds and the staging backlog bound.
pub use ingest::{
    set_staging_during_commit_cap_for_tests, staged_during_commit_bytes, staging_backlog_refusals,
    staging_during_commit_cap_bytes, staging_during_commit_total_cap_bytes,
    unique_point_seed_any_type_enabled, unique_point_seed_any_type_stats,
};
// 3.7 o-uniq: unique checks on large labels without label scans.
pub use ingest::{
    unique_population_scans, unique_scan_max_rows, unique_scan_projection_enabled,
    unique_staged_tracking_enabled, unique_staged_tracking_stats,
};
pub use unique_index::{
    unique_complete_maps_kept, unique_deferred_resets, unique_keep_complete_max_bytes,
};
// 3.6 cf-writes: staging-cap test hook and counters.
pub use ingest::{
    flush_parallel_seq_tolerated, set_staging_during_commit_total_cap_for_tests,
    staging_request_exemptions,
};
// 3.6 c-edges: relationship rows read and staged once per write operator.
pub use ingest::{
    edge_row_batch_enabled, edge_row_global_stats, edge_row_settle_stats, EdgeRowPreload,
    EdgeRowStats, EDGE_ROW_BATCH_ENV, EDGE_ROW_SCOPE_MAX_ROWS_ENV, SETTLE_DROP_BATCH_ENV,
};
// 3.6 cf-edges: parallel types of a batch, per-request bytes, scope bytes.
pub use ingest::{
    edge_row_byte_bound_stats, parallel_staging_stats, EDGE_ROW_SCOPE_MAX_BYTES_ENV,
    PARALLEL_MAX_BATCH_STAGED_BYTES_ENV, PARALLEL_STAGED_PER_REQUEST_ENV,
    PARALLEL_TYPES_FROM_FOLD_ENV,
};
// 3.6 fmw: concurrent write statements.
pub use clock_probe::{probe_store_clock, ClockProbe, DEFAULT_MAX_CLOCK_SKEW};
pub use concurrent::{ConcurrentConflict, ConcurrentLog, ConcurrentStats, ConcurrentWriteSet};
pub use ingest::flush_rows_in_flight_bytes;
pub use ingest::ForkOutcome;
pub use janitor::{
    descriptor_mandatory_paths, descriptor_object_paths, manifest_object_paths, sweep_orphans,
    sweep_orphans_with, InFlightSteps, JanitorReport, SweepClass, SweepOptions, ThinMark,
    ThinOptions, DEFAULT_MAX_THIN_DELETES, DEFAULT_PIN_RECHECK_EVERY, DEFAULT_SUPERSEDED_MIN_AGE,
    DEFAULT_THIN_GRACE, IN_FLIGHT_VERSIONS_MAX, MIN_THIN_GRACE, THIN_MARK_RULE,
};
pub use local::LocalFileObjectStore;
pub use manifest::{
    KindSpecificStats, Manifest, ManifestStore, NodePropertyPagesDescriptor, SstDescriptor,
    SstKind, SstLevel, WalSegmentDescriptor,
};
pub use memtable::{FrozenMemtable, MemEntry, MemKey, MemOp, Memtable, MemtableSnapshot};
pub use node_cache::{
    node_cache_budget_bytes, node_cache_enabled, shared_node_cache, CachedNodeView, NodeCacheKey,
    NodeKeyScope, NodeKeyScopes, NodeViewCache, DEFAULT_NODE_CACHE_BUDGET_MIB,
};
pub use parquet_loader::{
    load_edges as load_edges_from_parquet, load_nodes as load_nodes_from_parquet, LoadOutcome,
};
pub use paths::{
    accelerator_kind, accelerator_name, AcceleratorKind, AcceleratorName, NamespacePaths,
};
pub use pin::{PinLease, PinScope, RetentionPin, DEFAULT_PIN_TTL};
pub use range_cache::{
    mark_store_paths_immutable, shared_range_cache, ImmutableRangeCache, ImmutableRangeKey,
    PinnedObjectGeneration, PinnedObjectRangeSource, RangeCacheConfig, RangeCacheError,
    RangeCacheStats, DEFAULT_NVME_CACHE_BLOCK_BYTES, DEFAULT_NVME_CACHE_WRITE_BUFFER_BYTES,
    DEFAULT_RAM_PAGE_CACHE_MAX_BYTES, DEFAULT_RANGE_CACHE_MAX_ENTRY_BYTES,
    DEFAULT_RANGE_CACHE_PAGE_BYTES,
};
pub use read::edge_batch_enabled;
pub use read::EqualitySidecarProbeStats;
#[cfg(feature = "vector-index")]
pub use read::VectorFilterSearch;
pub use read::{
    csr_fast_partner_reads_on_this_thread, csr_fast_partners_enabled,
    set_csr_fast_partners_for_tests, NeighbourIds,
};
pub use read::{
    equality_label_prefilter_stats, set_equality_label_prefilter_for_tests,
    set_equality_label_prefilter_paged_for_tests, snapshot_bloom_memo_stats,
    EqualityLabelPrefilterStats,
};
pub use read::{
    equality_sidecar_probe_stats, property_index_population, EdgeListView, EdgeProjection,
    EdgeScanCursor, EdgeView, IndexedNodeFilter, LabelSet, NodeDataIdentity, NodeDataLineage,
    NodeScanCursor, NodeSstSpan, NodeView, OwnedSnapshot, PinnedSnapshot, PrefetchSummary,
    Snapshot, SnapshotCell, VersionPin, PREFETCH_NODE_SST_LIMIT,
};
// 3.6 l
pub use read::{
    equality_sidecar_probe_peak_for_tests, set_equality_sidecar_early_decline_for_tests,
    set_equality_sidecar_probe_concurrency_for_tests, PostingBound,
};
pub use reader::ReaderSession;
// 3.7: decoded paged-index pages kept in memory.
pub use sst::paged_index::{
    clear_index_page_cache, index_page_cache_bytes, index_page_cache_counts,
    set_index_page_cache_for_tests, INDEX_PAGE_CACHE_ENV,
};
// 3.7: short index postings read and warmed by the 4 KiB value page.
pub use sst::paged_index::{
    index_value_pages_enabled, set_index_value_pages_for_tests, INDEX_VALUE_PAGES_ENV,
};
// 3.6 p2
pub use follower::{
    follower_counters, ApplyStats, Follower, FollowerCountersSnapshot, FollowerOptions,
    RefreshOutcome, RefreshRoute,
};
pub use manifest::newer_pointer_counts;
pub use recovery::{
    recover_memtable, recover_memtable_with_snapshot, write_memtable_snapshot,
    MemtableSnapshotEntry, MemtableSnapshotFile, RecoveredMemtable, WalEntry, WalOp,
};
pub use restore_point::{
    list_restore_points, refresh_restore_point_lease, refresh_restore_point_lease_at,
    release_restore_point_lease, resolve_restore_point, restore_point_window, AsOf, RestorePoint,
    RestorePointLease, RestorePointPage, RestorePointResolution, RestorePointWindow,
    MAX_RESTORE_POINT_PAGE,
};
pub use sst::paged_index::set_default_spool_dir;
#[cfg(feature = "vector-index")]
pub use sst::vector::vector_filter_bitmap_searches;
pub use sst::{
    BloomDescriptor, BloomFilter, DegreeHistogram, EdgeDirection, EdgePointLookup, EdgeRecord,
    EdgeSstFinish, EdgeSstReader, EdgeSstStats, EdgeSstWriter, EdgeSstWriterOptions, NodeSstReader,
    NodeSstWriter, NodeSstWriterOptions, PropertyColumnStats, StatScalar,
};
pub use unique_index::UniqueProbe;
pub use uri::{check_uri_within_prefix, parse_store, parse_uri, UriError};
pub use wal::{WalRecord, WalSegment, WalSegmentRef, WalStore};
// 3.6 r
pub use read::{OrderedKeyRange, OrderedPrefixMode};
