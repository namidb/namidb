//! Read-only follower of a namespace another process writes.
//!
//! A [`Follower`] is the long-lived form of [`crate::ReaderSession`]: it never
//! claims the writer epoch, serves the newest committed version it has loaded
//! (SSTs plus the WAL tail the manifest references, so unflushed commits are
//! visible), and moves forward with [`Follower::refresh`]. What it adds:
//!
//! * **Reads never wait for a refresh.** Readers take the published snapshot
//!   from a [`SnapshotCell`] ([`Follower::snapshot`]); a refresh builds the
//!   next snapshot off to the side and publishes it in one store. A refresh
//!   dropped part way (a timeout, a cancelled task) leaves the published
//!   snapshot untouched.
//! * **LIST-free head checks.** [`ManifestStore::newer_pointer`] answers "is
//!   there a newer version" with one HEAD, and finds a head Δ versions ahead
//!   with O(log Δ) HEADs. A LIST of the pointer family (which holds every
//!   version of a restore-point window) is never needed on the refresh path.
//! * **Incremental WAL apply.** When the new manifest's WAL descriptors are a
//!   clean extension of the applied ones (kept segments identical, retired
//!   ones a prefix, added ones newer), the refresh forks the persistent
//!   memtable (O(1)), drops what a flush retired
//!   ([`Memtable::release_through_lsn`]) and replays only the added segments.
//!   Anything else falls back to a full replay. Both share
//!   [`crate::recovery`]'s segment checks.
//! * **One standing retention lease** ([`PinScope::Floor`]) whose floor is the
//!   oldest version an in-process read still uses
//!   ([`SnapshotCell::retention_horizon`]), advanced in place
//!   ([`RetentionPin::advance`]) about once per half TTL instead of one new
//!   lease object per version.
//! * **Per-version read caches.** Each published version gets a fresh
//!   property-index cache (lazy equality maps over the memtable, vector tail,
//!   full-text changed rows; no background count seeds) and shares a
//!   follower-private node-view cache keyed by that version. The writer's
//!   caches are never attached: their generations are the writer's own.
//! * **Identity check.** Now and then (and whenever the lease may have
//!   lapsed) the e-tag of the served pointer is compared with the one loaded,
//!   which catches a namespace dropped and recreated under the same name.
//!
//! A follower writes nothing but its lease. A store without permission to
//! write the lease still serves; then only the sweep's age guards protect the
//! files of the version it reads.
//!
//! Knobs (each restores the 3.5 reader behaviour for its part):
//! `NAMIDB_FOLLOWER_INCREMENTAL=0` replays every advanced version in full,
//! `NAMIDB_FOLLOWER_HEAD_CHECK=list` resolves the head with the pointer LIST,
//! `NAMIDB_FOLLOWER_CACHES=0` serves snapshots without read caches.

use std::sync::atomic::{AtomicBool, AtomicI64, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use futures::StreamExt;
use object_store::{ObjectStore, ObjectStoreExt};
use tokio::sync::{watch, Mutex};
use tracing::{debug, warn};

use crate::cache::SstCache;
use crate::error::{Error, Result};
use crate::manifest::{LoadedManifest, ManifestStore, WalSegmentDescriptor};
use crate::memtable::Memtable;
use crate::node_cache::NodeViewCache;
use crate::paths::NamespacePaths;
use crate::pin::{unix_now, PinScope, RetentionPin, DEFAULT_PIN_TTL};
use crate::property_index::PropertyIndexCache;
use crate::read::{
    OwnedSnapshot, PinnedSnapshot, RangedMode, SnapshotCell, DEFAULT_RANGED_THRESHOLD_BYTES,
};
use crate::recovery::{apply_segment, recover_memtable_with_snapshot};
use crate::wal::WalStore;

/// How many times a load re-reads the head when an object it references
/// vanished mid-load (a sweep reclaimed a version that was superseded).
const LOAD_ATTEMPTS: usize = 3;

/// WAL segment bodies fetched ahead of the incremental replay.
const SEGMENT_READ_AHEAD: usize = 8;

/// A follower whose head was last confirmed this long ago refreshes before
/// the next read, so a forgotten follower cannot serve (or pin) one version
/// forever. Same bound as [`crate::reader::MAX_VERSION_AGE`].
pub const FOLLOWER_MAX_VERSION_AGE: Duration = crate::reader::MAX_VERSION_AGE;

/// Default interval between identity checks of the served pointer.
pub const DEFAULT_IDENTITY_CHECK_INTERVAL: Duration = Duration::from_secs(60);

/// Least time between two writes of the standing lease that only raise its
/// floor. Renewal alone is due once per half TTL (7.5 minutes by default);
/// a floor that waited that long held the sweep's horizon minutes behind
/// the head under sustained ingest, so every sweep had to load (and keep)
/// every manifest version of those minutes: with a replica attached, a
/// 21-minute ingest at about 70 commits a second left the sweep almost
/// nothing to reclaim. The floor now follows the oldest version a read
/// still uses within this interval, at the cost of one small PUT per
/// interval while new versions arrive (none while the namespace is idle).
pub const LEASE_FLOOR_ADVANCE_EVERY: Duration = Duration::from_secs(10);

fn env_flag_off(name: &str) -> bool {
    std::env::var(name).is_ok_and(|v| {
        let v = v.trim();
        v == "0" || v.eq_ignore_ascii_case("off") || v.eq_ignore_ascii_case("false")
    })
}

/// `NAMIDB_FOLLOWER_INCREMENTAL=0`: every advanced version is replayed from
/// scratch, as a 3.5 `ReaderSession` refresh did.
pub(crate) fn incremental_enabled() -> bool {
    !env_flag_off("NAMIDB_FOLLOWER_INCREMENTAL")
}

/// `NAMIDB_FOLLOWER_HEAD_CHECK=list`: resolve the head through the pointer
/// LIST on every refresh, as a 3.5 `ReaderSession` refresh did.
pub(crate) fn head_check_lists() -> bool {
    std::env::var("NAMIDB_FOLLOWER_HEAD_CHECK").is_ok_and(|v| v.trim().eq_ignore_ascii_case("list"))
}

/// `NAMIDB_FOLLOWER_CACHES=0`: follower snapshots carry no read caches, as a
/// 3.5 `ReaderSession` snapshot did.
fn caches_enabled_from_env() -> bool {
    !env_flag_off("NAMIDB_FOLLOWER_CACHES")
}

// 3.6 c-replica
/// `NAMIDB_FOLLOWER_CACHE_CARRY=0`: every advanced version gets fresh read
/// caches (the 3.6 p2 behaviour) instead of carrying them across versions
/// whose logical node data did not change.
fn cache_carry_enabled() -> bool {
    !env_flag_off("NAMIDB_FOLLOWER_CACHE_CARRY")
}

// 3.6 cf-replica (REP-1)
/// `NAMIDB_FOLLOWER_LINEAGE_CHECK=0`: a newer version written by another
/// writer (a takeover, or a recreated namespace past the served version) is
/// applied without first proving that the served version is still part of
/// its history (the 3.6 c-replica behaviour).
fn lineage_check_enabled() -> bool {
    !env_flag_off("NAMIDB_FOLLOWER_LINEAGE_CHECK")
}

// 3.6 cf-replica (REP-7)
/// `NAMIDB_FOLLOWER_CACHE_SHED=0`: memory-pressure reclaims leave follower
/// read caches alone (the 3.6 c-replica behaviour).
fn cache_shed_enabled() -> bool {
    !env_flag_off("NAMIDB_FOLLOWER_CACHE_SHED")
}

/// Bumped by every memory-pressure reclaim ([`request_cache_shed`]); each
/// follower drops its read caches at its next refresh after a bump.
static CACHE_SHED_EPOCH: AtomicU64 = AtomicU64::new(0);

/// Ask every follower in the process to drop its read caches (property-index
/// maps, exact-count cells, node views) at its next refresh. Called by the
/// memory-pressure reclaim; cheap and lock-free.
pub fn request_cache_shed() {
    CACHE_SHED_EPOCH.fetch_add(1, Ordering::Relaxed);
}

// ---------------------------------------------------------------------------
// Shared apply core (also used by `ReaderSession`).

/// What a follower (or a [`crate::ReaderSession`]) has replayed for one
/// manifest version: the manifest, the memtable built from its WAL tail and
/// the WAL descriptors replayed into it.
#[derive(Debug, Clone)]
pub(crate) struct Applied {
    pub manifest: LoadedManifest,
    pub memtable: Memtable,
    /// `manifest.wal_segments`, sorted by `seq`.
    pub segments: Vec<WalSegmentDescriptor>,
    /// Highest LSN replayed (or covered by a memtable checkpoint).
    pub max_lsn: u64,
    /// Every replayed record carried a higher LSN than the one before it;
    /// an incremental step is taken only from a state where this holds.
    pub lsn_ascending: bool,
}

impl Applied {
    pub(crate) fn version(&self) -> u64 {
        self.manifest.manifest.version
    }
}

/// How a refresh built the version it publishes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RefreshRoute {
    /// Nothing newer: the published snapshot stays.
    Unchanged,
    /// A newer version with the same WAL tail (DDL, compaction, a writer
    /// claim): the memtable is reused as is.
    SameWal,
    /// The memtable was forked and only the WAL difference applied.
    Incremental,
    /// The WAL tail was replayed from scratch.
    Full,
}

impl RefreshRoute {
    pub const ALL: [RefreshRoute; 4] = [
        RefreshRoute::Unchanged,
        RefreshRoute::SameWal,
        RefreshRoute::Incremental,
        RefreshRoute::Full,
    ];

    pub fn as_str(self) -> &'static str {
        match self {
            RefreshRoute::Unchanged => "unchanged",
            RefreshRoute::SameWal => "same_wal",
            RefreshRoute::Incremental => "incremental",
            RefreshRoute::Full => "full",
        }
    }
}

/// Work one apply did.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ApplyStats {
    /// WAL segment bodies fetched.
    pub segments_fetched: usize,
    /// WAL records applied to the memtable.
    pub records_applied: usize,
    /// WAL segments a flush retired since the previous version.
    pub segments_retired: usize,
    /// Memtable entries dropped because a flush made them durable in SSTs.
    pub entries_released: usize,
    // 3.6 c-replica
    /// Applied WAL records that wrote a node (only counted on an
    /// incremental step; a full replay leaves it `0`).
    pub node_records_applied: usize,
}

/// The WAL difference between an applied state and a newer manifest, when
/// it is a clean extension.
#[derive(Debug, PartialEq)]
struct WalDiff {
    added: Vec<WalSegmentDescriptor>,
    retired: usize,
    /// Highest `last_lsn` among the retired segments.
    retired_through: Option<u64>,
}

/// Seq-sorted copy of `segments`, or `None` when seqs or `last_lsn`s are not
/// strictly ascending (never written by a writer; replayed in full).
fn sorted_segments(segments: &[WalSegmentDescriptor]) -> Option<Vec<WalSegmentDescriptor>> {
    let mut sorted = segments.to_vec();
    sorted.sort_by_key(|s| s.seq);
    let ascending = sorted
        .windows(2)
        .all(|w| w[0].seq < w[1].seq && w[0].last_lsn < w[1].last_lsn);
    ascending.then_some(sorted)
}

/// The incremental step from `old` to `new` (both seq-sorted), or `None`
/// when it is not a clean extension:
/// * a segment present in both must be identical (seq, path, last_lsn, hash);
/// * the retired segments must all sit below every remaining one (a flush
///   retires a prefix);
/// * the added segments must all sit above every old one.
fn wal_diff(old: &[WalSegmentDescriptor], new: &[WalSegmentDescriptor]) -> Option<WalDiff> {
    let old_max_seq = old.last().map(|s| s.seq);
    let new_min_seq = new.first().map(|s| s.seq);
    let mut added = Vec::new();
    let mut kept = 0usize;
    for segment in new {
        match old.binary_search_by_key(&segment.seq, |s| s.seq) {
            Ok(i) => {
                if old[i] != *segment {
                    return None;
                }
                kept += 1;
            }
            Err(_) => {
                if old_max_seq.is_some_and(|max| segment.seq <= max) {
                    return None;
                }
                added.push(segment.clone());
            }
        }
    }
    let mut retired = 0usize;
    let mut retired_through: Option<u64> = None;
    for segment in old {
        if new.binary_search_by_key(&segment.seq, |s| s.seq).is_ok() {
            continue;
        }
        if new_min_seq.is_some_and(|min| segment.seq >= min) {
            return None;
        }
        retired += 1;
        retired_through =
            Some(retired_through.map_or(segment.last_lsn, |x| x.max(segment.last_lsn)));
    }
    debug_assert_eq!(kept + added.len(), new.len());
    Some(WalDiff {
        added,
        retired,
        retired_through,
    })
}

/// Replay the WAL tail of `manifest` from scratch (seeded by a matching
/// memtable checkpoint, exactly as a writer's recovery is).
pub(crate) async fn apply_full(
    manifest: LoadedManifest,
    wal_store: &WalStore,
    store: &Arc<dyn ObjectStore>,
) -> Result<(Applied, ApplyStats)> {
    let recovered =
        recover_memtable_with_snapshot(&manifest.manifest, wal_store, Some(store)).await?;
    let mut segments = manifest.manifest.wal_segments.clone();
    segments.sort_by_key(|s| s.seq);
    let stats = ApplyStats {
        segments_fetched: segments.len(),
        records_applied: recovered.records_replayed,
        ..ApplyStats::default()
    };
    let lsn_ascending = recovered.lsn_ascending;
    Ok((
        Applied {
            manifest,
            memtable: recovered.memtable,
            segments,
            max_lsn: recovered.max_lsn,
            lsn_ascending,
        },
        stats,
    ))
}

/// Build the state for `next` from `prev`: reuse the memtable when the WAL
/// tail is unchanged, apply only the difference when it is a clean extension
/// (and `NAMIDB_FOLLOWER_INCREMENTAL` is not `0`), else replay in full.
/// Never touches `prev`, so a caller that drops the future part way keeps
/// what it had.
pub(crate) async fn apply_version(
    prev: Option<&Applied>,
    next: LoadedManifest,
    wal_store: &WalStore,
    store: &Arc<dyn ObjectStore>,
) -> Result<(Applied, RefreshRoute, ApplyStats)> {
    let Some(prev) = prev.filter(|p| p.lsn_ascending && incremental_enabled()) else {
        let (applied, stats) = apply_full(next, wal_store, store).await?;
        return Ok((applied, RefreshRoute::Full, stats));
    };
    let diff = sorted_segments(&next.manifest.wal_segments)
        .and_then(|sorted| wal_diff(&prev.segments, &sorted).map(|diff| (sorted, diff)));
    let Some((segments, diff)) = diff else {
        FOLLOWER_COUNTERS.anomalies.fetch_add(1, Ordering::Relaxed);
        debug!(
            version = next.manifest.version,
            "WAL tail is not a clean extension of the applied one; replaying in full"
        );
        let (applied, stats) = apply_full(next, wal_store, store).await?;
        return Ok((applied, RefreshRoute::Full, stats));
    };
    if diff.added.is_empty() && diff.retired == 0 {
        let applied = Applied {
            manifest: next,
            memtable: prev.memtable.clone(),
            segments,
            max_lsn: prev.max_lsn,
            lsn_ascending: true,
        };
        return Ok((applied, RefreshRoute::SameWal, ApplyStats::default()));
    }
    let mut memtable = prev.memtable.clone();
    let mut stats = ApplyStats {
        segments_retired: diff.retired,
        ..ApplyStats::default()
    };
    if let Some(lsn) = diff.retired_through {
        stats.entries_released = memtable.release_through_lsn(lsn);
    }
    let mut max_lsn = prev.max_lsn;
    // Owned descriptors and store per read: borrowed ones trip rustc's
    // higher-ranked `Send` check when a refresh is spawned.
    let reads = diff.added.iter().cloned().map(|desc| {
        let wal = wal_store.clone();
        async move {
            let segment = wal.read_segment(desc.seq).await;
            (desc, segment)
        }
    });
    let mut bodies = futures::stream::iter(reads).buffered(SEGMENT_READ_AHEAD);
    while let Some((desc, segment)) = bodies.next().await {
        let applied = apply_segment(&mut memtable, &desc, segment?, 0)?;
        stats.segments_fetched += 1;
        stats.records_applied += applied.records;
        stats.node_records_applied += applied.node_records;
        let ascending = applied.ascending && applied.first_lsn.is_none_or(|first| first > max_lsn);
        if !ascending {
            // LSNs did not continue past what is applied: the step cannot
            // prove which writes a retired segment covered. Start over.
            FOLLOWER_COUNTERS.anomalies.fetch_add(1, Ordering::Relaxed);
            drop(bodies);
            let (applied, stats) = apply_full(next, wal_store, store).await?;
            return Ok((applied, RefreshRoute::Full, stats));
        }
        max_lsn = max_lsn.max(applied.max_lsn);
    }
    drop(bodies);
    Ok((
        Applied {
            manifest: next,
            memtable,
            segments,
            max_lsn,
            lsn_ascending: true,
        },
        RefreshRoute::Incremental,
        stats,
    ))
}

// ---------------------------------------------------------------------------
// Process-wide counters (rendered by the server's metrics).

#[derive(Debug)]
struct FollowerCounters {
    routes: [AtomicU64; 4],
    records_applied: AtomicU64,
    segments_fetched: AtomicU64,
    entries_released: AtomicU64,
    anomalies: AtomicU64,
    identity_resets: AtomicU64,
    lease_writes: AtomicU64,
    lease_failures: AtomicU64,
    // 3.6 c-replica
    cache_carries: AtomicU64,
    cache_rebuilds: AtomicU64,
    // 3.6 cf-replica
    cache_sheds: AtomicU64,
    lineage_checks: AtomicU64,
    refreshes_coalesced: AtomicU64,
}

static FOLLOWER_COUNTERS: FollowerCounters = FollowerCounters {
    routes: [
        AtomicU64::new(0),
        AtomicU64::new(0),
        AtomicU64::new(0),
        AtomicU64::new(0),
    ],
    records_applied: AtomicU64::new(0),
    segments_fetched: AtomicU64::new(0),
    entries_released: AtomicU64::new(0),
    anomalies: AtomicU64::new(0),
    identity_resets: AtomicU64::new(0),
    lease_writes: AtomicU64::new(0),
    lease_failures: AtomicU64::new(0),
    cache_carries: AtomicU64::new(0),
    cache_rebuilds: AtomicU64::new(0),
    cache_sheds: AtomicU64::new(0),
    lineage_checks: AtomicU64::new(0),
    refreshes_coalesced: AtomicU64::new(0),
};

pub(crate) fn record_refresh(route: RefreshRoute, stats: &ApplyStats) {
    FOLLOWER_COUNTERS.routes[route as usize].fetch_add(1, Ordering::Relaxed);
    FOLLOWER_COUNTERS
        .records_applied
        .fetch_add(stats.records_applied as u64, Ordering::Relaxed);
    FOLLOWER_COUNTERS
        .segments_fetched
        .fetch_add(stats.segments_fetched as u64, Ordering::Relaxed);
    FOLLOWER_COUNTERS
        .entries_released
        .fetch_add(stats.entries_released as u64, Ordering::Relaxed);
}

pub(crate) fn record_identity_reset() {
    FOLLOWER_COUNTERS
        .identity_resets
        .fetch_add(1, Ordering::Relaxed);
}

/// Snapshot of the process-wide follower / reader refresh counters.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct FollowerCountersSnapshot {
    /// Refreshes per [`RefreshRoute`], in [`RefreshRoute::ALL`] order.
    pub routes: [u64; 4],
    pub records_applied: u64,
    pub segments_fetched: u64,
    pub entries_released: u64,
    /// Incremental steps that found an unexpected WAL difference and
    /// replayed in full instead.
    pub anomalies: u64,
    /// Served pointers that turned out replaced (namespace recreated).
    pub identity_resets: u64,
    pub lease_writes: u64,
    pub lease_failures: u64,
    // 3.6 c-replica
    /// Advanced versions whose read caches were carried from the previous
    /// version (no node data changed), and those that got fresh ones.
    pub cache_carries: u64,
    pub cache_rebuilds: u64,
    // 3.6 cf-replica
    /// Read caches dropped after a memory-pressure reclaim.
    pub cache_sheds: u64,
    /// Pointer checks proving that a version from another writer descends
    /// from the served one.
    pub lineage_checks: u64,
    /// Staleness refreshes answered by a confirmation another caller made
    /// while they queued (no store request).
    pub refreshes_coalesced: u64,
}

pub fn follower_counters() -> FollowerCountersSnapshot {
    let c = &FOLLOWER_COUNTERS;
    FollowerCountersSnapshot {
        routes: [
            c.routes[0].load(Ordering::Relaxed),
            c.routes[1].load(Ordering::Relaxed),
            c.routes[2].load(Ordering::Relaxed),
            c.routes[3].load(Ordering::Relaxed),
        ],
        records_applied: c.records_applied.load(Ordering::Relaxed),
        segments_fetched: c.segments_fetched.load(Ordering::Relaxed),
        entries_released: c.entries_released.load(Ordering::Relaxed),
        anomalies: c.anomalies.load(Ordering::Relaxed),
        identity_resets: c.identity_resets.load(Ordering::Relaxed),
        lease_writes: c.lease_writes.load(Ordering::Relaxed),
        lease_failures: c.lease_failures.load(Ordering::Relaxed),
        cache_carries: c.cache_carries.load(Ordering::Relaxed),
        cache_rebuilds: c.cache_rebuilds.load(Ordering::Relaxed),
        cache_sheds: c.cache_sheds.load(Ordering::Relaxed),
        lineage_checks: c.lineage_checks.load(Ordering::Relaxed),
        refreshes_coalesced: c.refreshes_coalesced.load(Ordering::Relaxed),
    }
}

// ---------------------------------------------------------------------------
// Follower.

/// How a [`Follower`] runs. [`FollowerOptions::default`] reads the env knobs.
#[derive(Debug, Clone)]
pub struct FollowerOptions {
    /// SST body cache, shared with anything else in the process (keyed by
    /// immutable object path).
    pub cache: Option<SstCache>,
    /// Attach per-version read caches to published snapshots.
    pub read_caches: bool,
    /// Byte budget of the follower-private node-view cache; `0` disables it.
    pub node_cache_bytes: usize,
    /// How often an unchanged head also has its pointer e-tag compared.
    pub identity_check_interval: Duration,
    /// TTL of the standing retention lease.
    pub lease_ttl: Duration,
}

impl Default for FollowerOptions {
    fn default() -> Self {
        Self {
            cache: None,
            read_caches: caches_enabled_from_env(),
            node_cache_bytes: crate::cache_budget::shared_cache_capacities()
                .node_view_capacity_bytes(),
            identity_check_interval: DEFAULT_IDENTITY_CHECK_INTERVAL,
            lease_ttl: DEFAULT_PIN_TTL,
        }
    }
}

/// What one [`Follower::refresh`] did.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RefreshOutcome {
    /// Version published before the refresh.
    pub from_version: u64,
    /// Version published after it.
    pub version: u64,
    pub route: RefreshRoute,
    pub stats: ApplyStats,
    /// The served pointer had been replaced (namespace recreated).
    pub identity_reset: bool,
}

impl RefreshOutcome {
    pub fn advanced(&self) -> bool {
        self.route != RefreshRoute::Unchanged
    }
}

struct FollowState {
    applied: Applied,
    lease: Option<RetentionPin>,
    /// No lease write is retried before this (read-only credentials).
    lease_retry_at: Option<Instant>,
    node_cache: Option<Arc<NodeViewCache>>,
    last_identity_check: Instant,
    // 3.6 c-replica
    /// The property-index cache of the published version (`None` without
    /// read caches), carried to the next version when its node data is the
    /// same.
    property_cache: Option<Arc<PropertyIndexCache>>,
    // 3.6 cf-replica (REP-7)
    /// [`CACHE_SHED_EPOCH`] as of the last time the read caches were built
    /// or dropped.
    shed_seen: u64,
}

/// A non-claiming, incrementally refreshed view of a namespace. See the
/// module docs.
pub struct Follower {
    manifest_store: ManifestStore,
    wal_store: WalStore,
    options: FollowerOptions,
    /// Shared with a host that serves reads from it (a read replica); only
    /// this follower publishes into it ([`SnapshotCell::reserve_for_follower`]).
    cell: Arc<SnapshotCell>,
    /// Only a refresh, a lease renewal and a release take it; reads never.
    state: Mutex<FollowState>,
    version_tx: watch::Sender<u64>,
    /// Unix ms of the last head check that confirmed the published version
    /// (or published a newer one).
    head_confirmed_ms: AtomicU64,
    // 3.6 gate r3 (v3-F2)
    /// The last confirmation of the published version and of the one it
    /// replaced, so a read can tell how old its snapshot is when it answers.
    confirmations: std::sync::Mutex<Confirmations>,
    /// Unix seconds after which the standing lease may have lapsed; `0`
    /// without a lease.
    lease_lapses_at: AtomicI64,
    released: AtomicBool,
    // 3.6 cf-replica (REP-6)
    /// Set by [`Follower::close`]: no refresh or lease write happens again.
    closed: AtomicBool,
}

impl std::fmt::Debug for Follower {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Follower")
            .field("paths", self.manifest_store.paths())
            .field("version", &self.manifest_version())
            .finish()
    }
}

/// 3.6 gatefix2 (F1): `NAMIDB_REPLICA_CONFIRM_AT_LOOKUP=0` stamps a head
/// confirmed when its refresh finishes (3.6.0-rc2) instead of when the head
/// was looked up.
fn confirm_at_lookup_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !crate::background::env_flag_off("NAMIDB_REPLICA_CONFIRM_AT_LOOKUP"))
}

// 3.6 gate r3 (v3-F2)
/// When the published version and the one before it were last confirmed as
/// the head (Unix ms).
#[derive(Debug, Clone, Copy)]
struct Confirmations {
    version: u64,
    confirmed_ms: u64,
    previous: Option<(u64, u64)>,
}

/// When a refresh's head lookup starts (Unix ms).
fn confirmation_instant() -> u64 {
    now_ms()
}

fn now_ms() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

impl Follower {
    /// Open the namespace for following. Fails with the object store's
    /// `NotFound` when the namespace does not exist: a follower never
    /// creates one.
    pub async fn open(
        store: Arc<dyn ObjectStore>,
        paths: NamespacePaths,
        options: FollowerOptions,
    ) -> Result<Self> {
        // 3.6 gate r3 (v3-F2): the follower's own store work.
        crate::replica_liveness::as_probe(Self::open_inner(store, paths, options)).await
    }

    async fn open_inner(
        store: Arc<dyn ObjectStore>,
        paths: NamespacePaths,
        options: FollowerOptions,
    ) -> Result<Self> {
        let manifest_store = ManifestStore::new(store.clone(), paths.clone());
        let wal_store = WalStore::new(store.clone(), paths.clone());
        let mut head = manifest_store.load_current_fast().await?;
        let mut attempt = 1;
        loop {
            let version = head.manifest.version;
            let mut pending = PendingLease(
                acquire_lease(store.clone(), paths.clone(), version, options.lease_ttl).await,
            );
            // Load-then-pin: once the body is confirmed present after the
            // lease exists, every later sweep keeps this version's closure.
            let loaded = async {
                let body = paths.manifest_version(version);
                store.head(&body).await?;
                apply_full(head.clone(), &wal_store, &store).await
            }
            .await;
            match loaded {
                Ok((applied, stats)) => {
                    let lease = pending.0.take();
                    record_refresh(RefreshRoute::Full, &stats);
                    let node_cache = new_node_cache(&options);
                    let property_cache = new_property_cache(&options, applied.version());
                    let snapshot = build_snapshot(
                        &applied,
                        &store,
                        &paths,
                        &options,
                        node_cache.as_ref(),
                        property_cache.as_ref(),
                    );
                    let cell = Arc::new(SnapshotCell::new(snapshot));
                    cell.reserve_for_follower();
                    let lease_lapses_at = lease
                        .as_ref()
                        .map_or(0, |pin| lapse_instant(pin, options.lease_ttl));
                    let lease_retry_at = lease
                        .is_none()
                        .then(|| Instant::now() + options.lease_ttl / 2);
                    let (version_tx, _) = watch::channel(applied.version());
                    let applied_version = applied.version();
                    let opened_ms = now_ms();
                    return Ok(Self {
                        manifest_store,
                        wal_store,
                        cell,
                        state: Mutex::new(FollowState {
                            applied,
                            lease,
                            lease_retry_at,
                            node_cache,
                            last_identity_check: Instant::now(),
                            property_cache,
                            shed_seen: CACHE_SHED_EPOCH.load(Ordering::Relaxed),
                        }),
                        version_tx,
                        head_confirmed_ms: AtomicU64::new(opened_ms),
                        confirmations: std::sync::Mutex::new(Confirmations {
                            version: applied_version,
                            confirmed_ms: opened_ms,
                            previous: None,
                        }),
                        lease_lapses_at: AtomicI64::new(lease_lapses_at),
                        released: AtomicBool::new(false),
                        closed: AtomicBool::new(false),
                        options,
                    });
                }
                Err(e) => {
                    if let Some(pin) = pending.0.take() {
                        release_pin(pin).await;
                    }
                    match e {
                        Error::ObjectStore(object_store::Error::NotFound { .. })
                            if attempt < LOAD_ATTEMPTS =>
                        {
                            debug!(version, attempt, "follower open raced a sweep; reloading");
                            attempt += 1;
                            head = manifest_store.load_current().await?;
                        }
                        other => return Err(other),
                    }
                }
            }
        }
    }

    /// The snapshot reads run on: the published version, registered with the
    /// follower's retention horizon until the returned handle drops.
    /// Lock-free with respect to refreshes.
    pub fn snapshot(&self) -> PinnedSnapshot {
        self.cell.load()
    }

    pub fn manifest_version(&self) -> u64 {
        self.cell.manifest_version()
    }

    // 3.6 c-replica
    /// The cell reads are served from, for a host that hands it to its read
    /// paths. Reserved for this follower: a plain `store` into it is
    /// refused.
    pub fn snapshot_cell(&self) -> Arc<SnapshotCell> {
        Arc::clone(&self.cell)
    }

    /// The published version, for waiters (`min_version` reads).
    pub fn subscribe(&self) -> watch::Receiver<u64> {
        self.version_tx.subscribe()
    }

    /// Record a head confirmation observed at `observed_ms`; never moves the
    /// staleness clock backwards.
    fn confirm_head(&self, observed_ms: u64) {
        let observed = if confirm_at_lookup_enabled() {
            observed_ms
        } else {
            now_ms()
        };
        self.head_confirmed_ms
            .fetch_max(observed, Ordering::Relaxed);
        // 3.6 gate r3 (v3-F2): only this follower publishes into the cell,
        // so its version is the one just confirmed.
        let version = self.cell.manifest_version();
        let mut log = self.confirmations.lock().unwrap_or_else(|e| e.into_inner());
        if version == log.version {
            log.confirmed_ms = log.confirmed_ms.max(observed);
        } else {
            log.previous = Some((log.version, log.confirmed_ms));
            log.version = version;
            log.confirmed_ms = observed;
        }
    }

    // 3.6 gate r3 (v3-F2)
    /// The published version and when it was last confirmed as the head
    /// (Unix ms), read together.
    pub fn confirmation(&self) -> (u64, u64) {
        let log = self.confirmations.lock().unwrap_or_else(|e| e.into_inner());
        (log.version, log.confirmed_ms)
    }

    // 3.6 gate r3 (v3-F2)
    /// When `version` was last confirmed as the head (Unix ms): known for
    /// the published version and the one it replaced, `None` for older ones.
    pub fn version_confirmed_ms(&self, version: u64) -> Option<u64> {
        let log = self.confirmations.lock().unwrap_or_else(|e| e.into_inner());
        if version == log.version {
            return Some(log.confirmed_ms);
        }
        log.previous
            .filter(|(previous, _)| *previous == version)
            .map(|(_, confirmed_ms)| confirmed_ms)
    }

    /// How long ago the head was last confirmed (the staleness clock).
    pub fn head_age(&self) -> Duration {
        Duration::from_millis(
            now_ms().saturating_sub(self.head_confirmed_ms.load(Ordering::Relaxed)),
        )
    }

    /// Whether the next read should refresh before it is served: the
    /// follower was released, its lease may have lapsed (the files of the
    /// version it serves may be gone), or its head was last confirmed
    /// [`FOLLOWER_MAX_VERSION_AGE`] ago.
    pub fn needs_refresh(&self) -> bool {
        if self.closed.load(Ordering::Acquire) {
            return false;
        }
        let lapses_at = self.lease_lapses_at.load(Ordering::Relaxed);
        self.released.load(Ordering::Acquire)
            || (lapses_at != 0 && unix_now() >= lapses_at)
            || self.head_age() >= FOLLOWER_MAX_VERSION_AGE
    }

    /// Move to the newest committed version. Single-flight: a refresh that
    /// finds another running waits for it and then checks the head again.
    /// Reads keep the published snapshot the whole time.
    ///
    /// Cancel-safe: the next snapshot is published in one step after every
    /// await that builds it, so a refresh dropped part way leaves the
    /// published version (and the follower's state) as it was.
    pub async fn refresh(&self) -> Result<RefreshOutcome> {
        // 3.6 gate r3 (v3-F2): the follower's own store work.
        crate::replica_liveness::as_probe(async {
            let mut state = self.state.lock().await;
            self.refresh_locked(&mut state).await
        })
        .await
    }

    // 3.6 cf-replica (REP-3)
    /// [`Self::refresh`] for a caller that only needs the head confirmed
    /// after `since_ms` (Unix ms, taken when it decided to refresh): when
    /// another refresh confirmed it while this one queued for the state
    /// lock, answer `Unchanged` without a store request. Concurrent stale
    /// reads thus cost one head check, not one each.
    pub async fn refresh_unless_confirmed_since(&self, since_ms: u64) -> Result<RefreshOutcome> {
        crate::replica_liveness::as_probe(self.refresh_unless_confirmed_since_inner(since_ms)).await
    }

    async fn refresh_unless_confirmed_since_inner(&self, since_ms: u64) -> Result<RefreshOutcome> {
        let mut state = self.state.lock().await;
        if self.head_confirmed_ms.load(Ordering::Relaxed) >= since_ms && !self.relock_due(&state) {
            FOLLOWER_COUNTERS
                .refreshes_coalesced
                .fetch_add(1, Ordering::Relaxed);
            let version = state.applied.version();
            return Ok(RefreshOutcome {
                from_version: version,
                version,
                route: RefreshRoute::Unchanged,
                stats: ApplyStats::default(),
                identity_reset: false,
            });
        }
        self.refresh_locked(&mut state).await
    }

    // 3.6 cf-replica (REP-6)
    /// Release the standing lease for good (eviction, shutdown): unlike
    /// [`Self::release`], no later refresh writes a lease again or touches
    /// the store. Reads still served from the published snapshot age past
    /// any staleness bound, since the head is never confirmed again.
    pub async fn close(&self) -> Result<()> {
        self.closed.store(true, Ordering::Release);
        self.release().await
    }

    /// Whether the next refresh must write a lease again and confirm the
    /// served body (after a release or a possible lapse).
    fn relock_due(&self, state: &FollowState) -> bool {
        let lapses_at = self.lease_lapses_at.load(Ordering::Relaxed);
        self.released.load(Ordering::Acquire)
            || state.lease.is_none() && state.lease_retry_at.is_none()
            || (lapses_at != 0 && unix_now() >= lapses_at)
    }

    // 3.6 cf-replica (REP-7)
    /// Whether a memory-pressure reclaim asked for the read caches to go
    /// since they were last built or dropped; marks the request seen.
    fn take_shed_request(&self, state: &mut FollowState) -> bool {
        let epoch = CACHE_SHED_EPOCH.load(Ordering::Relaxed);
        if epoch == state.shed_seen {
            return false;
        }
        state.shed_seen = epoch;
        cache_shed_enabled() && (state.property_cache.is_some() || state.node_cache.is_some())
    }

    /// Fresh, empty read caches for the published version (its property
    /// cache generation is that version, above or equal to every generation
    /// a dropped cache used for the same logical data, and the node-view
    /// cache is new), republished so the old maps are freed once the reads
    /// holding them finish.
    fn shed_caches(&self, state: &mut FollowState) {
        FOLLOWER_COUNTERS
            .cache_sheds
            .fetch_add(1, Ordering::Relaxed);
        let version = state.applied.version();
        if state.property_cache.is_some() {
            state.property_cache = new_property_cache(&self.options, version);
        }
        let replaced = state.node_cache.is_some();
        if replaced {
            state.node_cache = new_node_cache(&self.options);
        }
        let snapshot = build_snapshot(
            &state.applied,
            self.manifest_store.store(),
            self.manifest_store.paths(),
            &self.options,
            state.node_cache.as_ref(),
            state.property_cache.as_ref(),
        );
        self.cell.store_from_follower(snapshot);
        if replaced {
            resize_private_node_caches_after_replacement();
        }
    }

    /// Wait until the published version is at least `min_version`, kicking
    /// refreshes, for at most `budget`. `Ok(false)` when it is still behind
    /// at the budget (the writer has not committed it, or it is not
    /// visible yet).
    pub async fn await_version(&self, min_version: u64, budget: Duration) -> Result<bool> {
        let deadline = tokio::time::Instant::now() + budget;
        let mut rx = self.subscribe();
        loop {
            if *rx.borrow_and_update() >= min_version {
                return Ok(true);
            }
            match tokio::time::timeout_at(deadline, self.refresh()).await {
                Ok(Ok(_)) => {}
                Ok(Err(e)) => return Err(e),
                Err(_) => return Ok(false),
            }
            if *rx.borrow_and_update() >= min_version {
                return Ok(true);
            }
            let pause = tokio::time::Instant::now() + Duration::from_millis(50);
            if tokio::time::timeout_at(pause.min(deadline), rx.changed())
                .await
                .is_err()
                && tokio::time::Instant::now() >= deadline
            {
                return Ok(*rx.borrow() >= min_version);
            }
        }
    }

    /// Periodic upkeep (a timer, every minute or so): refresh when
    /// [`Self::needs_refresh`], else renew the standing lease when it is due,
    /// moving its floor up to the oldest version a read still uses.
    /// Cancel-safe.
    pub async fn maintain(&self) {
        crate::replica_liveness::as_probe(self.maintain_inner()).await
    }

    async fn maintain_inner(&self) {
        let mut state = self.state.lock().await;
        if self.closed.load(Ordering::Acquire) {
            return;
        }
        if self.needs_refresh() {
            if let Err(e) = self.refresh_locked(&mut state).await {
                warn!(error = %e, "follower could not refresh a stale version");
            }
            return;
        }
        self.maintain_lease(&mut state).await;
    }

    /// Delete the standing lease. The follower stays usable: the next read
    /// (see [`Self::needs_refresh`]) or refresh reloads the newest version
    /// under a new lease.
    pub async fn release(&self) -> Result<()> {
        crate::replica_liveness::as_probe(self.release_inner()).await
    }

    async fn release_inner(&self) -> Result<()> {
        let mut state = self.state.lock().await;
        self.released.store(true, Ordering::Release);
        self.lease_lapses_at.store(0, Ordering::Relaxed);
        state.lease_retry_at = None;
        match state.lease.take() {
            Some(pin) => pin.release().await,
            None => Ok(()),
        }
    }

    async fn refresh_locked(&self, state: &mut FollowState) -> Result<RefreshOutcome> {
        let from_version = state.applied.version();
        // 3.6 cf-replica (REP-6): a closed follower never writes a lease or
        // reads the store again.
        if self.closed.load(Ordering::Acquire) {
            return Ok(RefreshOutcome {
                from_version,
                version: from_version,
                route: RefreshRoute::Unchanged,
                stats: ApplyStats::default(),
                identity_reset: false,
            });
        }
        // After a release or a possible lapse, the files of the published
        // version are not known to exist: write a lease again and confirm
        // the head's body after it (load-then-pin), even when nothing new
        // was committed.
        let relock = self.relock_due(state);
        let identity_due =
            relock || state.last_identity_check.elapsed() >= self.options.identity_check_interval;

        // 3.6 gatefix2 (F1): the head is confirmed as of when it was looked
        // up, not when the apply that follows finishes. An apply that hung
        // on the store (an outage) publishes a version that was the head
        // before the outage; stamping it "confirmed now" served it under a
        // fresh lag and past the staleness bound.
        let observed_ms = confirmation_instant();
        let (head, mut identity_reset) =
            find_head(&self.manifest_store, &state.applied.manifest, identity_due).await?;
        let Some(mut head) = head.or_else(|| relock.then(|| state.applied.manifest.clone())) else {
            if identity_due {
                state.last_identity_check = Instant::now();
            }
            self.confirm_head(observed_ms);
            // 3.6 cf-replica (REP-7)
            if self.take_shed_request(state) {
                self.shed_caches(state);
            }
            self.maintain_lease(state).await;
            let stats = ApplyStats::default();
            record_refresh(RefreshRoute::Unchanged, &stats);
            return Ok(RefreshOutcome {
                from_version,
                version: from_version,
                route: RefreshRoute::Unchanged,
                stats,
                identity_reset: false,
            });
        };

        // 3.6 cf-replica (REP-1): a newer version another writer produced
        // (a takeover, or a namespace dropped and recreated past the served
        // version, which `newer_pointer` alone cannot tell apart) is applied
        // on top of the served state only when the served version is still
        // in its history: its pointer is the one we loaded. A replaced
        // pointer is a recreated namespace; a pointer that cannot be
        // compared (pruned, legacy, no e-tags) replays in full with fresh
        // caches.
        let mut lineage_unproven = false;
        {
            let served = &state.applied.manifest;
            let other_writer = head.manifest.epoch != served.manifest.epoch
                || head.manifest.writer_id != served.manifest.writer_id;
            if !identity_reset
                && head.manifest.version != from_version
                && other_writer
                && lineage_check_enabled()
            {
                FOLLOWER_COUNTERS
                    .lineage_checks
                    .fetch_add(1, Ordering::Relaxed);
                match self.manifest_store.pointer_etag(from_version).await? {
                    Some(Some(now)) if served.pointer_etag.as_deref() == Some(now.as_str()) => {}
                    Some(Some(_)) => identity_reset = true,
                    _ => lineage_unproven = true,
                }
            }
        }

        let store = self.manifest_store.store().clone();
        let paths = self.manifest_store.paths().clone();
        // The memtable in hand stays valid after a lapse (it is in memory);
        // only a replaced namespace, or a version whose objects vanished
        // mid-load, is replayed from scratch.
        let mut full = identity_reset || lineage_unproven;
        let mut attempt = 1;
        let (applied, route, stats, replaced_lease) = loop {
            let version = head.manifest.version;
            // A version below the lease's floor (only after the namespace
            // was recreated), or no lease at all after a release or lapse:
            // write a lease that covers it before reading its files.
            // Released in the background if this refresh is dropped before
            // the lease is installed.
            let mut replaced = PendingLease(None);
            let needs_lease = match &state.lease {
                Some(pin) => pin.version() > version || relock,
                None => relock || state.lease_retry_at.is_some_and(|at| Instant::now() >= at),
            };
            if needs_lease {
                let floor = version.min(self.cell.retention_horizon());
                let floor = if identity_reset { version } else { floor };
                match acquire_lease(store.clone(), paths.clone(), floor, self.options.lease_ttl)
                    .await
                {
                    Some(pin) => replaced.0 = Some(pin),
                    None => {
                        state.lease_retry_at = Some(Instant::now() + self.options.lease_ttl / 2)
                    }
                }
            }
            // Sequential awaits rather than an inner `async` block: the
            // block's borrows trip rustc's higher-ranked `Send` check when
            // the refresh is spawned.
            let confirmed = if replaced.0.is_some() {
                let body = paths.manifest_version(version);
                store.head(&body).await.map(|_| ()).map_err(Error::from)
            } else {
                Ok(())
            };
            let built = match confirmed {
                Ok(()) => {
                    let prev = if full { None } else { Some(&state.applied) };
                    apply_version(prev, head.clone(), &self.wal_store, &store).await
                }
                Err(e) => Err(e),
            };
            match built {
                Ok((applied, route, stats)) => break (applied, route, stats, replaced.0.take()),
                Err(e) => {
                    if let Some(pin) = replaced.0.take() {
                        release_pin(pin).await;
                    }
                    match e {
                        Error::ObjectStore(object_store::Error::NotFound { .. })
                            if attempt < LOAD_ATTEMPTS =>
                        {
                            debug!(
                                version,
                                attempt, "follower refresh raced a sweep; reloading"
                            );
                            attempt += 1;
                            head = self.manifest_store.load_current().await?;
                            full = true;
                        }
                        other => return Err(other),
                    }
                }
            }
        };

        // Publish: no await from here until the lease upkeep below.
        let mut node_cache_replaced = false;
        if identity_reset {
            record_identity_reset();
            state.node_cache = new_node_cache(&self.options);
            node_cache_replaced = true;
        }
        // 3.6 c-replica (D): keep the read caches when the step changed no
        // node data, as the writer keeps its own across edge-only commits,
        // flushes and compactions; fresh ones otherwise.
        // 3.6 cf-replica (REP-7): a memory-pressure reclaim drops them.
        let shed = self.take_shed_request(state);
        if shed {
            FOLLOWER_COUNTERS
                .cache_sheds
                .fetch_add(1, Ordering::Relaxed);
            if state.node_cache.is_some() {
                state.node_cache = new_node_cache(&self.options);
                node_cache_replaced = true;
            }
        }
        if state.property_cache.is_some() {
            let carried = !identity_reset
                && !shed
                && cache_carry_enabled()
                && carries_node_caches(&state.applied, &applied, route, &stats);
            if carried {
                FOLLOWER_COUNTERS
                    .cache_carries
                    .fetch_add(1, Ordering::Relaxed);
                if stats.segments_retired > 0 {
                    // A flush moved memtable rows into SSTs: the memtable
                    // claimants are stale, the logical maps are not (as
                    // the writer's flush does).
                    if let Some(cache) = &state.property_cache {
                        cache.reset_memtable_claimants();
                    }
                }
            } else {
                FOLLOWER_COUNTERS
                    .cache_rebuilds
                    .fetch_add(1, Ordering::Relaxed);
                state.property_cache = new_property_cache(&self.options, applied.version());
            }
        }
        let snapshot = build_snapshot(
            &applied,
            &store,
            &paths,
            &self.options,
            state.node_cache.as_ref(),
            state.property_cache.as_ref(),
        );
        let version = applied.version();
        self.cell.store_from_follower(snapshot);
        if node_cache_replaced {
            resize_private_node_caches_after_replacement();
        }
        state.applied = applied;
        self.version_tx.send_replace(version);
        self.confirm_head(observed_ms);
        if identity_due {
            state.last_identity_check = Instant::now();
        }
        let old_lease = match replaced_lease {
            Some(pin) => {
                self.lease_lapses_at.store(
                    lapse_instant(&pin, self.options.lease_ttl),
                    Ordering::Relaxed,
                );
                state.lease_retry_at = None;
                state.lease.replace(pin)
            }
            None => None,
        };
        self.released.store(false, Ordering::Release);
        record_refresh(route, &stats);
        if let Some(old) = old_lease {
            release_pin(old).await;
        }
        self.maintain_lease(state).await;
        Ok(RefreshOutcome {
            from_version,
            version,
            route,
            stats,
            identity_reset,
        })
    }

    /// Renew the standing lease when half its TTL has passed, or raise its
    /// floor to the oldest version an in-process read still uses once that
    /// moved and [`LEASE_FLOOR_ADVANCE_EVERY`] has passed since the last
    /// write. Without a lease (read-only credentials), retry a write once
    /// per half TTL.
    async fn maintain_lease(&self, state: &mut FollowState) {
        let horizon = self.cell.retention_horizon();
        let ttl = self.options.lease_ttl;
        match &mut state.lease {
            Some(pin) => {
                let now = unix_now();
                let renewal_due = now >= pin.expires_at_unix - ttl_secs(ttl) / 2;
                // Written at `expires_at_unix - ttl`: raise the floor at most
                // once per `LEASE_FLOOR_ADVANCE_EVERY`, and only when a read
                // no longer uses the version it names.
                let advance_due = horizon > pin.version()
                    && now
                        >= pin.expires_at_unix - ttl_secs(ttl)
                            + ttl_secs(LEASE_FLOOR_ADVANCE_EVERY);
                if !renewal_due && !advance_due {
                    return;
                }
                FOLLOWER_COUNTERS
                    .lease_writes
                    .fetch_add(1, Ordering::Relaxed);
                match pin.advance(horizon).await {
                    Ok(_) => self
                        .lease_lapses_at
                        .store(lapse_instant(pin, ttl), Ordering::Relaxed),
                    Err(e) => {
                        FOLLOWER_COUNTERS
                            .lease_failures
                            .fetch_add(1, Ordering::Relaxed);
                        warn!(error = %e, "follower could not renew its retention lease");
                    }
                }
            }
            None => {
                if self.released.load(Ordering::Acquire) {
                    return;
                }
                let due = state.lease_retry_at.is_none_or(|at| Instant::now() >= at);
                if !due {
                    return;
                }
                let paths = self.manifest_store.paths();
                match acquire_lease(
                    self.manifest_store.store().clone(),
                    paths.clone(),
                    horizon,
                    ttl,
                )
                .await
                {
                    Some(pin) => {
                        self.lease_lapses_at
                            .store(lapse_instant(&pin, ttl), Ordering::Relaxed);
                        state.lease = Some(pin);
                        state.lease_retry_at = None;
                    }
                    None => state.lease_retry_at = Some(Instant::now() + ttl / 2),
                }
            }
        }
    }

    /// The standing lease's floor version, `None` without a lease.
    pub async fn lease_version(&self) -> Option<u64> {
        self.state
            .lock()
            .await
            .lease
            .as_ref()
            .map(RetentionPin::version)
    }
}

/// The manifest to move to from `served`, or `None` when `served` is still
/// the head; and whether the served pointer turned out replaced (the
/// namespace was dropped and recreated). One HEAD when nothing changed;
/// with `identity_due`, one more to compare the served pointer's e-tag.
/// `NAMIDB_FOLLOWER_HEAD_CHECK=list` resolves the head through the pointer
/// LIST instead (3.5 behaviour, versions compared only).
pub(crate) async fn find_head(
    manifest_store: &ManifestStore,
    served: &LoadedManifest,
    identity_due: bool,
) -> Result<(Option<LoadedManifest>, bool)> {
    let version = served.manifest.version;
    if head_check_lists() {
        let head = manifest_store.load_current().await?;
        if head.manifest.version == version {
            return Ok((None, false));
        }
        let reset = head.manifest.version < version;
        return Ok((Some(head), reset));
    }
    if let Some(newer) = manifest_store.newer_pointer(version).await? {
        let head = manifest_store.load_at_pointer(newer).await?;
        return Ok((Some(head), false));
    }
    if !identity_due {
        return Ok((None, false));
    }
    let same = match manifest_store.pointer_etag(version).await? {
        Some(etag) => match (&etag, &served.pointer_etag) {
            (Some(now), Some(loaded)) => now == loaded,
            // A store without e-tags cannot tell; trust the version.
            _ => true,
        },
        // No pointer at the served version: a legacy namespace (its
        // pointer is `current.json`), or the family was replaced.
        None => false,
    };
    if same {
        return Ok((None, false));
    }
    // A missing namespace surfaces as `NotFound` here; the published
    // snapshot stays and the caller decides.
    let head = manifest_store.load_current().await?;
    if head.manifest.version == version && head.pointer_etag == served.pointer_etag {
        // Legacy namespace, unchanged.
        return Ok((None, false));
    }
    let reset = head.manifest.version <= version;
    Ok((Some(head), reset))
}

fn ttl_secs(ttl: Duration) -> i64 {
    i64::try_from(ttl.as_secs()).unwrap_or(i64::MAX)
}

/// When `pin` may have lapsed: a quarter TTL before its written expiry (the
/// skew budget [`RetentionPin::lapsed`] uses).
fn lapse_instant(pin: &RetentionPin, ttl: Duration) -> i64 {
    pin.expires_at_unix - ttl_secs(ttl) / 4
}

fn new_node_cache(options: &FollowerOptions) -> Option<Arc<NodeViewCache>> {
    (options.read_caches && options.node_cache_bytes > 0).then(|| {
        let cache = Arc::new(NodeViewCache::new(options.node_cache_bytes));
        register_private_node_cache(&cache);
        if crate::cache_budget::replica_process() {
            // 3.8: in a replica process the private caches share the
            // node-view tier's place inside the cache maximum.
            rebalance_private_node_caches();
        }
        cache
    })
}

/// 3.8 (review rS89-5): after a follower replaced its node-view cache and
/// republished the snapshot, size the live private caches again. The new
/// cache was sized while the old one was still held (by the follower state
/// and the published snapshot), so it got a part of the share as if both
/// stayed. Once the old one is released it no longer counts; one a running
/// statement still holds counts until it drops, and the governor thread
/// (which a replica process always runs) gives the rest back on its next
/// tick.
///
/// The publish hands the superseded snapshot (and with it the old cache) to
/// the drop thread ([`crate::deferred_drop`]), so sizing here at once could
/// still count it. The resize goes through the same queue instead: the drop
/// thread takes values in order, so it runs after that snapshot is gone.
/// When the value is dropped inline (deferral off or the queue full) the
/// resize runs at once, as the snapshot was then dropped inline too or is
/// still queued (the governor's next tick covers that last case).
fn resize_private_node_caches_after_replacement() {
    struct ResizeWhenDropped;
    impl Drop for ResizeWhenDropped {
        fn drop(&mut self) {
            rebalance_private_node_caches();
        }
    }
    if crate::cache_budget::replica_process() {
        crate::deferred_drop::defer(ResizeWhenDropped);
    }
}

/// 3.8: the node-view share the private caches of a replica process divide
/// between them (`usize::MAX` = not set yet: the planned share).
static PRIVATE_NODE_SHARE: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(usize::MAX);

/// The node-view tier's share in a replica process (3.8): the elastic cache
/// budget's target, or the planned share.
pub fn private_node_cache_share() -> usize {
    match PRIVATE_NODE_SHARE.load(Ordering::Relaxed) {
        usize::MAX => crate::cache_budget::shared_cache_capacities().node_view_capacity_bytes(),
        share => share,
    }
}

/// Give the private node-view caches of a replica process `share` bytes in
/// all (3.8), divided equally between the live ones.
pub(crate) fn set_private_node_cache_share(share: usize) {
    PRIVATE_NODE_SHARE.store(share, Ordering::Relaxed);
    rebalance_private_node_caches();
}

/// Size every live private cache to an equal part of
/// [`private_node_cache_share`]. A cache a refresh replaced counts while a
/// statement still holds it.
pub(crate) fn rebalance_private_node_caches() {
    let live = live_private_node_caches();
    if live.is_empty() {
        return;
    }
    let each = private_node_cache_share() / live.len();
    for cache in &live {
        if cache.capacity_bytes() != each {
            cache.set_capacity(each);
        }
    }
}

/// The live follower-private node-view caches (3.8).
pub(crate) fn live_private_node_caches() -> Vec<Arc<NodeViewCache>> {
    private_node_caches()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .iter()
        .filter_map(std::sync::Weak::upgrade)
        .collect()
}

/// `(capacity, resident, misses, lookups)` summed over the live private
/// caches (3.8, for the elastic cache budget). The counters go back when a
/// cache is replaced; the governor reads their increase only.
pub(crate) fn private_node_cache_elastic_view() -> (usize, usize, u64, u64) {
    live_private_node_caches().iter().fold(
        (0, 0, 0, 0),
        |(capacity, used, misses, lookups), cache| {
            let cache_misses = cache.misses();
            (
                capacity.saturating_add(cache.capacity_bytes()),
                used.saturating_add(cache.used_bytes()),
                misses.saturating_add(cache_misses),
                lookups.saturating_add(cache_misses.saturating_add(cache.hits())),
            )
        },
    )
}

/// Follower-private node-view caches still alive, for the per-tier cache
/// metrics ([`crate::cache_tiers`]): a replica serves node views from its own
/// cache, not from the process-wide one. Weak handles only, so the registry
/// never keeps a cache alive.
fn private_node_caches() -> &'static std::sync::Mutex<Vec<std::sync::Weak<NodeViewCache>>> {
    static CACHES: std::sync::OnceLock<std::sync::Mutex<Vec<std::sync::Weak<NodeViewCache>>>> =
        std::sync::OnceLock::new();
    CACHES.get_or_init(Default::default)
}

fn register_private_node_cache(cache: &Arc<NodeViewCache>) {
    let mut caches = private_node_caches()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    caches.retain(|cache| cache.strong_count() > 0);
    caches.push(Arc::downgrade(cache));
}

/// `(capacity, resident)` bytes summed over the live follower-private
/// node-view caches. A cache a refresh replaced stays counted while a
/// statement still holds it, because its views are still resident. No hit or
/// miss counters: they would go back when a cache is replaced.
pub fn private_node_cache_bytes() -> (usize, usize) {
    let live = live_private_node_caches();
    live.iter().fold((0, 0), |(capacity, resident), cache| {
        (
            capacity.saturating_add(cache.capacity_bytes()),
            resident.saturating_add(cache.used_bytes()),
        )
    })
}

/// A fresh property-index cache whose generation is `version` (every
/// version above the ones a carried cache served, so node-view keys of
/// different logical states never meet).
fn new_property_cache(options: &FollowerOptions, version: u64) -> Option<Arc<PropertyIndexCache>> {
    options
        .read_caches
        .then(|| Arc::new(PropertyIndexCache::for_follower_version(version)))
}

/// `NAMIDB_FOLLOWER_PARALLEL_META_KEYS_ONLY` (default on, 3.6 cf-edges):
/// `0` compares `parallel_edge_meta` in full when deciding whether a
/// replica carries its caches (the earlier behaviour).
pub const FOLLOWER_PARALLEL_META_KEYS_ONLY_ENV: &str = "NAMIDB_FOLLOWER_PARALLEL_META_KEYS_ONLY";

fn same_parallel_meta(
    prev: &std::collections::BTreeMap<String, crate::parallel_meta::ParallelEdgeMeta>,
    next: &std::collections::BTreeMap<String, crate::parallel_meta::ParallelEdgeMeta>,
) -> bool {
    if crate::background::env_flag_off(FOLLOWER_PARALLEL_META_KEYS_ONLY_ENV) {
        return prev == next;
    }
    // 3.6 cf-writes (WP-3) added the same key-set rule behind its own knob
    // (NAMIDB_REPLICA_CARRY_TOLERATES_PARALLEL_SEQ); either knob at 0 asks
    // for the full comparison.
    crate::parallel_meta::same_maintained_types(prev, next)
}

// 3.6 c-replica (D)
/// Whether the read caches of `prev` stay exact for `next`: the step from
/// one to the other wrote no node and changed no schema, label or index
/// metadata, and every data SST `next` adds holds only records `prev`
/// already had (a flush of its WAL tail or a compaction: LSNs are assigned
/// in commit order, so a record at or below `prev`'s high-water LSN was
/// committed by `prev`). A full replay, an anomaly or anything unexplained
/// gets fresh caches.
fn carries_node_caches(
    prev: &Applied,
    next: &Applied,
    route: RefreshRoute,
    stats: &ApplyStats,
) -> bool {
    use crate::manifest::{Manifest, SstKind};
    if !matches!(route, RefreshRoute::SameWal | RefreshRoute::Incremental) {
        return false;
    }
    if stats.node_records_applied > 0 {
        return false;
    }
    // Exhaustive on purpose: a new manifest field fails to compile here
    // until someone decides whether it may change under carried caches.
    let Manifest {
        version: _,
        epoch: _,
        writer_id: _,
        created_at: _,
        ssts: _,
        wal_segments: _,
        schema,
        label_dict,
        vector_indexes,
        text_indexes,
        search_index_builds,
        search_lsm,
        storage_format,
        parallel_edge_types,
        // 3.6 c-edges metadata. 3.6 cf-edges (PE-7): by key set only;
        // `last_seq` moves on every commit that writes a parallel row and
        // only gates the unflag, never a cached node value.
        parallel_edge_meta,
        relationship_indexes,
    } = &*prev.manifest.manifest;
    let n = &next.manifest.manifest;
    let same_metadata = *schema == n.schema
        && *label_dict == n.label_dict
        && *vector_indexes == n.vector_indexes
        && *text_indexes == n.text_indexes
        && *search_index_builds == n.search_index_builds
        && *search_lsm == n.search_lsm
        && *storage_format == n.storage_format
        && *parallel_edge_types == n.parallel_edge_types
        && same_parallel_meta(parallel_edge_meta, &n.parallel_edge_meta)
        && *relationship_indexes == n.relationship_indexes;
    if !same_metadata {
        return false;
    }
    let old = &prev.manifest.manifest.ssts;
    let high_water = old
        .iter()
        .map(|sst| sst.max_lsn)
        .max()
        .unwrap_or(0)
        .max(prev.max_lsn);
    let old_ids: std::collections::HashSet<_> = old.iter().map(|sst| sst.id).collect();
    n.ssts
        .iter()
        .filter(|sst| !old_ids.contains(&sst.id))
        .all(|sst| {
            matches!(
                sst.kind,
                SstKind::Nodes | SstKind::EdgesFwd | SstKind::EdgesInv
            ) && sst.max_lsn <= high_water
        })
}

/// The published snapshot of `applied`. With read caches: a fresh
/// property-index cache for this version (it is immutable, so nothing ever
/// advances or resets it) and the follower's node-view cache, whose keys
/// carry this version as their generation.
fn build_snapshot(
    applied: &Applied,
    store: &Arc<dyn ObjectStore>,
    paths: &NamespacePaths,
    options: &FollowerOptions,
    node_cache: Option<&Arc<NodeViewCache>>,
    property_cache: Option<&Arc<PropertyIndexCache>>,
) -> Arc<OwnedSnapshot> {
    let (property_index_cache, exact_node_counts, memtable_claimant_cell) = match property_cache {
        Some(cache) if options.read_caches => {
            let (_, counts, claimants) = cache.snapshot_generation_and_cells();
            (Some(Arc::clone(cache)), Some(counts), Some(claimants))
        }
        _ => (None, None, None),
    };
    Arc::new(OwnedSnapshot {
        manifest: applied.manifest.clone(),
        memtable: Arc::new(applied.memtable.snapshot_view()),
        store: store.clone(),
        paths: paths.clone(),
        cache: options.cache.clone(),
        ranged_mode: RangedMode::Auto,
        ranged_threshold_bytes: DEFAULT_RANGED_THRESHOLD_BYTES,
        adjacency_cache: None,
        shared_node_cache: if options.read_caches {
            node_cache.cloned()
        } else {
            None
        },
        property_index_cache,
        property_index_generation: None,
        exact_node_counts,
        memtable_claimant_cell,
    })
}

/// Takes owned handles: a future holding plain references here trips rustc's
/// higher-ranked `Send` check when the caller is spawned.
async fn acquire_lease(
    store: Arc<dyn ObjectStore>,
    paths: NamespacePaths,
    version: u64,
    ttl: Duration,
) -> Option<RetentionPin> {
    FOLLOWER_COUNTERS
        .lease_writes
        .fetch_add(1, Ordering::Relaxed);
    match RetentionPin::acquire_scoped(store, &paths, version, PinScope::Floor, ttl).await {
        Ok(pin) => Some(pin),
        Err(e) => {
            FOLLOWER_COUNTERS
                .lease_failures
                .fetch_add(1, Ordering::Relaxed);
            warn!(error = %e, version, "follower could not write a retention lease");
            None
        }
    }
}

/// A lease written by a refresh still in progress. Dropped with the lease
/// inside (the refresh was cancelled), it releases it in the background
/// instead of leaving it to hold back cleanup until it expires.
struct PendingLease(Option<RetentionPin>);

impl Drop for PendingLease {
    fn drop(&mut self) {
        if let Some(pin) = self.0.take() {
            if let Ok(runtime) = tokio::runtime::Handle::try_current() {
                runtime.spawn(release_pin(pin));
            }
        }
    }
}

async fn release_pin(pin: RetentionPin) {
    if let Err(e) = pin.release().await {
        debug!(error = %e, "failed to release a follower retention lease");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn seg(seq: u64, last_lsn: u64) -> WalSegmentDescriptor {
        WalSegmentDescriptor {
            seq,
            path: format!("wal/{seq}"),
            last_lsn,
            xxh3: Some(seq * 7),
        }
    }

    #[test]
    fn a_commit_adds_one_segment() {
        let diff = wal_diff(&[seg(1, 10)], &[seg(1, 10), seg(2, 12)]).unwrap();
        assert_eq!(diff.added, vec![seg(2, 12)]);
        assert_eq!((diff.retired, diff.retired_through), (0, None));
    }

    #[test]
    fn a_background_flush_retires_a_prefix() {
        let diff = wal_diff(
            &[seg(1, 10), seg(2, 12), seg(3, 14)],
            &[seg(3, 14), seg(4, 20)],
        )
        .unwrap();
        assert_eq!(diff.added, vec![seg(4, 20)]);
        assert_eq!((diff.retired, diff.retired_through), (2, Some(12)));
        // A synchronous flush clears every segment.
        let diff = wal_diff(&[seg(1, 10), seg(2, 12)], &[]).unwrap();
        assert_eq!((diff.retired, diff.retired_through), (2, Some(12)));
        assert!(diff.added.is_empty());
    }

    #[test]
    fn anomalies_are_not_clean_extensions() {
        // A kept segment that changed.
        let mut changed = seg(1, 10);
        changed.xxh3 = Some(99);
        assert!(wal_diff(&[seg(1, 10)], &[changed]).is_none());
        // A hole retired in the middle.
        assert!(wal_diff(
            &[seg(1, 10), seg(2, 12), seg(3, 14)],
            &[seg(1, 10), seg(3, 14)]
        )
        .is_none());
        // An added segment below the newest old one.
        assert!(wal_diff(
            &[seg(1, 10), seg(5, 30)],
            &[seg(1, 10), seg(3, 20), seg(5, 30)]
        )
        .is_none());
        // Descriptors whose LSNs do not ascend with the seq.
        assert!(sorted_segments(&[seg(1, 10), seg(2, 9)]).is_none());
        assert!(sorted_segments(&[seg(2, 12), seg(1, 10)]).is_some());
    }

    // -- end-to-end against a real writer ------------------------------------

    use std::collections::BTreeMap;
    use std::sync::atomic::AtomicUsize;

    use futures::TryStreamExt;
    use namidb_core::{NamespaceId, NodeId, Value};
    use object_store::memory::InMemory;
    use object_store::path::Path;
    use object_store::{
        CopyOptions, GetOptions, GetResult, ListResult, ObjectMeta, PutMultipartOptions,
        PutOptions, PutPayload, PutResult,
    };
    use uuid::Uuid;

    use crate::flush::{EdgeWriteRecord, NodeWriteRecord};
    use crate::ingest::WriterSession;
    use crate::memtable::{MemEntry, MemKey};
    use crate::reader::ReaderSession;

    fn paths(name: &str) -> NamespacePaths {
        NamespacePaths::new("tenants", NamespaceId::new(name).unwrap())
    }

    fn person(name: &str, k: i64) -> NodeWriteRecord {
        let mut properties = BTreeMap::new();
        properties.insert("name".to_string(), Value::Str(name.to_string()));
        properties.insert("k".to_string(), Value::I64(k));
        NodeWriteRecord {
            properties,
            schema_version: 1,
            ..Default::default()
        }
    }

    /// Delegating store that counts LISTs, HEADs, GETs and PUTs, and can
    /// hang every GET whose path contains `stall`.
    #[derive(Debug)]
    struct CountingStore {
        inner: Arc<dyn ObjectStore>,
        lists: AtomicUsize,
        heads: AtomicUsize,
        gets: AtomicUsize,
        puts: AtomicUsize,
        stall: std::sync::Mutex<Option<String>>,
        /// Delay every GET whose path contains the part by the duration.
        slow: std::sync::Mutex<Option<(String, Duration)>>,
    }

    impl CountingStore {
        fn new() -> Arc<Self> {
            Arc::new(Self {
                inner: Arc::new(InMemory::new()),
                lists: AtomicUsize::new(0),
                heads: AtomicUsize::new(0),
                gets: AtomicUsize::new(0),
                puts: AtomicUsize::new(0),
                stall: std::sync::Mutex::new(None),
                slow: std::sync::Mutex::new(None),
            })
        }
        fn reset(&self) {
            for c in [&self.lists, &self.heads, &self.gets, &self.puts] {
                c.store(0, Ordering::SeqCst);
            }
        }
        fn counts(&self) -> (usize, usize, usize, usize) {
            (
                self.lists.load(Ordering::SeqCst),
                self.heads.load(Ordering::SeqCst),
                self.gets.load(Ordering::SeqCst),
                self.puts.load(Ordering::SeqCst),
            )
        }
    }

    impl std::fmt::Display for CountingStore {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("CountingStore")
        }
    }

    #[async_trait::async_trait]
    impl ObjectStore for CountingStore {
        async fn put_opts(
            &self,
            location: &Path,
            payload: PutPayload,
            opts: PutOptions,
        ) -> object_store::Result<PutResult> {
            self.puts.fetch_add(1, Ordering::SeqCst);
            self.inner.put_opts(location, payload, opts).await
        }
        async fn put_multipart_opts(
            &self,
            location: &Path,
            opts: PutMultipartOptions,
        ) -> object_store::Result<Box<dyn object_store::MultipartUpload>> {
            self.inner.put_multipart_opts(location, opts).await
        }
        async fn get_opts(
            &self,
            location: &Path,
            options: GetOptions,
        ) -> object_store::Result<GetResult> {
            if options.head {
                self.heads.fetch_add(1, Ordering::SeqCst);
            } else {
                self.gets.fetch_add(1, Ordering::SeqCst);
                let stalled = self
                    .stall
                    .lock()
                    .unwrap()
                    .as_ref()
                    .is_some_and(|part| location.as_ref().contains(part.as_str()));
                if stalled {
                    std::future::pending::<()>().await;
                }
                let slow = self
                    .slow
                    .lock()
                    .unwrap()
                    .as_ref()
                    .filter(|(part, _)| location.as_ref().contains(part.as_str()))
                    .map(|(_, delay)| *delay);
                if let Some(delay) = slow {
                    tokio::time::sleep(delay).await;
                }
            }
            self.inner.get_opts(location, options).await
        }
        fn list(
            &self,
            prefix: Option<&Path>,
        ) -> futures::stream::BoxStream<'static, object_store::Result<ObjectMeta>> {
            self.lists.fetch_add(1, Ordering::SeqCst);
            self.inner.list(prefix)
        }
        async fn list_with_delimiter(
            &self,
            prefix: Option<&Path>,
        ) -> object_store::Result<ListResult> {
            self.lists.fetch_add(1, Ordering::SeqCst);
            self.inner.list_with_delimiter(prefix).await
        }
        async fn copy_opts(
            &self,
            from: &Path,
            to: &Path,
            options: CopyOptions,
        ) -> object_store::Result<()> {
            self.inner.copy_opts(from, to, options).await
        }
        fn delete_stream(
            &self,
            locations: futures::stream::BoxStream<'static, object_store::Result<Path>>,
        ) -> futures::stream::BoxStream<'static, object_store::Result<Path>> {
            self.inner.delete_stream(locations)
        }
    }

    fn options() -> FollowerOptions {
        FollowerOptions {
            cache: None,
            read_caches: true,
            node_cache_bytes: 8 << 20,
            identity_check_interval: Duration::from_secs(3600),
            lease_ttl: DEFAULT_PIN_TTL,
        }
    }

    fn entries(snap: &OwnedSnapshot) -> Vec<(MemKey, MemEntry)> {
        snap.memtable
            .iter()
            .map(|(k, e)| (k.clone(), e.clone()))
            .collect()
    }

    /// What a read sees: every Person (id, name, k), point lookups by name,
    /// and the label count.
    async fn reads(
        snap: &OwnedSnapshot,
        names: &[String],
    ) -> (Vec<(NodeId, String, i64)>, Vec<Option<NodeId>>, u64) {
        let view = snap.borrow();
        let mut people: Vec<_> = view
            .scan_label("Person")
            .await
            .unwrap()
            .into_iter()
            .map(|n| {
                let name = match n.properties.get("name") {
                    Some(Value::Str(s)) => s.clone(),
                    other => panic!("name {other:?}"),
                };
                let k = match n.properties.get("k") {
                    Some(Value::I64(k)) => *k,
                    other => panic!("k {other:?}"),
                };
                (n.id, name, k)
            })
            .collect();
        people.sort();
        let mut found = Vec::new();
        for name in names {
            found.push(
                view.lookup_node_by_property("Person", "name", name)
                    .await
                    .unwrap()
                    .map(|n| n.id),
            );
        }
        let count = view.count_nodes(Some("Person")).await.unwrap();
        (people, found, count)
    }

    /// The follower, refreshed, serves exactly what a fresh full replay of
    /// the same version serves: the same memtable and the same reads.
    async fn assert_matches_full_replay(
        follower: &Follower,
        store: &Arc<dyn ObjectStore>,
        paths: &NamespacePaths,
        names: &[String],
    ) {
        let fresh = ReaderSession::open(store.clone(), paths.clone(), None)
            .await
            .unwrap();
        let ours = follower.snapshot();
        assert_eq!(ours.manifest_version(), fresh.manifest_version());
        let theirs = fresh.snapshot();
        assert_eq!(entries(&ours), entries(&theirs), "memtables differ");
        assert_eq!(reads(&ours, names).await, reads(&theirs, names).await);
        // Twice: the second pass is served from the per-version caches.
        assert_eq!(reads(&ours, names).await, reads(&theirs, names).await);
    }

    #[tokio::test]
    async fn incremental_refresh_matches_a_full_replay_across_writer_transitions() {
        let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let paths = paths("follow-diff");
        let mut writer = WriterSession::open(store.clone(), paths.clone())
            .await
            .unwrap();
        let mut ids = Vec::new();
        let mut names = Vec::new();
        let put =
            |writer: &mut WriterSession, i: i64, ids: &mut Vec<NodeId>, names: &mut Vec<String>| {
                let id = NodeId::from_uuid(Uuid::now_v7());
                let name = format!("p{i}");
                writer.upsert_node("Person", id, &person(&name, i)).unwrap();
                ids.push(id);
                names.push(name);
            };
        put(&mut writer, 0, &mut ids, &mut names);
        writer.commit_batch().await.unwrap();
        let follower = Follower::open(store.clone(), paths.clone(), options())
            .await
            .unwrap();
        assert_matches_full_replay(&follower, &store, &paths, &names).await;

        // Commits: one new segment each.
        for i in 1..4 {
            put(&mut writer, i, &mut ids, &mut names);
            writer.commit_batch().await.unwrap();
        }
        // An overwrite and a delete.
        writer
            .upsert_node("Person", ids[1], &person("p1", 100))
            .unwrap();
        writer.tombstone_node("Person", ids[2]).unwrap();
        writer.commit_batch().await.unwrap();
        let out = follower.refresh().await.unwrap();
        assert_eq!(out.route, RefreshRoute::Incremental);
        assert_eq!(out.stats.segments_fetched, 4);
        assert_matches_full_replay(&follower, &store, &paths, &names).await;

        // Background flush with a commit landing while it builds: a prefix of
        // the WAL is retired, the newer segment stays.
        let flush = writer.begin_background_flush().await.unwrap().unwrap();
        let built = flush.build().await.unwrap();
        put(&mut writer, 4, &mut ids, &mut names);
        writer
            .upsert_node("Person", ids[0], &person("p0", 50))
            .unwrap();
        writer.commit_batch().await.unwrap();
        writer.install_background_flush(built).await.unwrap();
        let out = follower.refresh().await.unwrap();
        assert_eq!(out.route, RefreshRoute::Incremental);
        assert!(out.stats.segments_retired >= 1, "{out:?}");
        assert!(out.stats.entries_released >= 1, "{out:?}");
        assert!(
            !follower.snapshot().memtable.is_empty(),
            "the late commit stays"
        );
        assert_matches_full_replay(&follower, &store, &paths, &names).await;

        // Synchronous flush: every segment retired.
        let schema = writer.snapshot().manifest().manifest.schema.clone();
        writer.flush(schema).await.unwrap();
        let out = follower.refresh().await.unwrap();
        assert_eq!(out.route, RefreshRoute::Incremental);
        assert!(follower.snapshot().memtable.is_empty());
        assert_matches_full_replay(&follower, &store, &paths, &names).await;

        // A second L0 and a compaction: a newer version, same (empty) WAL.
        put(&mut writer, 5, &mut ids, &mut names);
        writer.commit_batch().await.unwrap();
        let schema = writer.snapshot().manifest().manifest.schema.clone();
        writer.flush(schema).await.unwrap();
        follower.refresh().await.unwrap();
        let schema = writer.snapshot().manifest().manifest.schema.clone();
        let compacted = writer.compact_l0(&schema).await.unwrap();
        assert!(compacted.source_ssts_removed >= 2);
        let out = follower.refresh().await.unwrap();
        assert_eq!(out.route, RefreshRoute::SameWal);
        assert_matches_full_replay(&follower, &store, &paths, &names).await;

        // DDL with unflushed rows in the WAL.
        put(&mut writer, 6, &mut ids, &mut names);
        writer.commit_batch().await.unwrap();
        follower.refresh().await.unwrap();
        writer
            .create_property_index("Person", "name")
            .await
            .unwrap();
        let out = follower.refresh().await.unwrap();
        assert_eq!(out.route, RefreshRoute::SameWal);
        assert_matches_full_replay(&follower, &store, &paths, &names).await;

        // Another writer claims the namespace (epoch change) and keeps
        // committing from the same WAL tail.
        drop(writer);
        let mut writer = WriterSession::open(store.clone(), paths.clone())
            .await
            .unwrap();
        put(&mut writer, 7, &mut ids, &mut names);
        writer.commit_batch().await.unwrap();
        let out = follower.refresh().await.unwrap();
        assert!(matches!(out.route, RefreshRoute::Incremental), "{out:?}");
        assert_matches_full_replay(&follower, &store, &paths, &names).await;

        // Nothing new: one HEAD, nothing published.
        let before = follower.manifest_version();
        let out = follower.refresh().await.unwrap();
        assert_eq!(out.route, RefreshRoute::Unchanged);
        assert_eq!(follower.manifest_version(), before);
    }

    #[tokio::test]
    async fn an_unexpected_wal_difference_replays_in_full() {
        let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let paths = paths("follow-anomaly");
        let mut writer = WriterSession::open(store.clone(), paths.clone())
            .await
            .unwrap();
        for i in 0..3 {
            writer
                .upsert_node(
                    "Person",
                    NodeId::from_uuid(Uuid::now_v7()),
                    &person(&format!("a{i}"), i),
                )
                .unwrap();
            writer.commit_batch().await.unwrap();
        }
        let ms = ManifestStore::new(store.clone(), paths.clone());
        let wal = WalStore::new(store.clone(), paths.clone());
        let head = ms.load_current().await.unwrap();
        let (mut applied, _) = apply_full(head.clone(), &wal, &store).await.unwrap();
        // A kept segment that does not match what was applied.
        applied.segments[0].xxh3 = Some(0xdead);
        let (rebuilt, route, _) = apply_version(Some(&applied), head.clone(), &wal, &store)
            .await
            .unwrap();
        assert_eq!(route, RefreshRoute::Full);
        let (full, _) = apply_full(head.clone(), &wal, &store).await.unwrap();
        let collect = |m: &Memtable| {
            m.iter()
                .map(|(k, e)| (k.clone(), e.clone()))
                .collect::<Vec<_>>()
        };
        assert_eq!(collect(&rebuilt.memtable), collect(&full.memtable));
        // A state whose LSNs were not proven ascending never steps.
        let (mut applied, _) = apply_full(head.clone(), &wal, &store).await.unwrap();
        applied.lsn_ascending = false;
        let (_, route, _) = apply_version(Some(&applied), head, &wal, &store)
            .await
            .unwrap();
        assert_eq!(route, RefreshRoute::Full);
    }

    #[tokio::test]
    async fn head_checks_never_list_and_gallop_in_log_heads() {
        let counting = CountingStore::new();
        let store: Arc<dyn ObjectStore> = counting.clone();
        let paths = paths("follow-heads");
        let mut writer = WriterSession::open(store.clone(), paths.clone())
            .await
            .unwrap();
        writer
            .upsert_node("Person", NodeId::from_uuid(Uuid::now_v7()), &person("a", 1))
            .unwrap();
        writer.commit_batch().await.unwrap();
        let follower = Follower::open(store.clone(), paths.clone(), options())
            .await
            .unwrap();

        // Idle: exactly one HEAD, nothing else.
        counting.reset();
        let out = follower.refresh().await.unwrap();
        assert_eq!(out.route, RefreshRoute::Unchanged);
        assert_eq!(counting.counts(), (0, 1, 0, 0));

        // One commit: HEAD hit + HEAD miss, pointer + body + one segment GET.
        writer
            .upsert_node("Person", NodeId::from_uuid(Uuid::now_v7()), &person("b", 2))
            .unwrap();
        writer.commit_batch().await.unwrap();
        counting.reset();
        let out = follower.refresh().await.unwrap();
        assert_eq!(out.route, RefreshRoute::Incremental);
        assert_eq!(counting.counts(), (0, 2, 3, 0));

        // 100 commits: O(log 100) HEADs, one GET per new segment.
        for i in 0..100 {
            writer
                .upsert_node(
                    "Person",
                    NodeId::from_uuid(Uuid::now_v7()),
                    &person(&format!("c{i}"), i),
                )
                .unwrap();
            writer.commit_batch().await.unwrap();
        }
        counting.reset();
        let out = follower.refresh().await.unwrap();
        assert_eq!(out.route, RefreshRoute::Incremental);
        assert_eq!(out.stats.segments_fetched, 100);
        let (lists, heads, gets, puts) = counting.counts();
        assert_eq!(lists, 0);
        assert!(heads <= 2 * 7 + 2, "{heads} HEADs for 100 versions");
        assert_eq!(gets, 2 + 100);
        assert_eq!(puts, 0, "a refresh writes nothing");
        assert_eq!(follower.manifest_version(), writer.manifest_version());
    }

    #[tokio::test]
    async fn a_dropped_refresh_keeps_the_published_snapshot() {
        let counting = CountingStore::new();
        let store: Arc<dyn ObjectStore> = counting.clone();
        let paths = paths("follow-cancel");
        let mut writer = WriterSession::open(store.clone(), paths.clone())
            .await
            .unwrap();
        let follower = Follower::open(store.clone(), paths.clone(), options())
            .await
            .unwrap();
        let served = follower.manifest_version();
        writer
            .upsert_node("Person", NodeId::from_uuid(Uuid::now_v7()), &person("a", 1))
            .unwrap();
        writer.commit_batch().await.unwrap();
        *counting.stall.lock().unwrap() = Some("/wal/".into());
        let cut = tokio::time::timeout(Duration::from_millis(50), follower.refresh()).await;
        assert!(cut.is_err());
        assert_eq!(follower.manifest_version(), served);
        assert!(follower.snapshot().memtable.is_empty());
        *counting.stall.lock().unwrap() = None;
        let out = follower.refresh().await.unwrap();
        assert_eq!(out.from_version, served);
        assert_eq!(follower.manifest_version(), writer.manifest_version());
        assert_eq!(follower.snapshot().memtable.len(), 1);
    }

    /// 3.6 gatefix2 (F1): a refresh whose apply is slow (a store outage)
    /// confirms the head as of its lookup, so the published version carries
    /// its true age, not a fresh one.
    #[tokio::test]
    async fn a_slow_apply_confirms_the_head_as_of_its_lookup() {
        let counting = CountingStore::new();
        let store: Arc<dyn ObjectStore> = counting.clone();
        let paths = paths("follow-slow-apply");
        let mut writer = WriterSession::open(store.clone(), paths.clone())
            .await
            .unwrap();
        let follower = Follower::open(store.clone(), paths.clone(), options())
            .await
            .unwrap();
        writer
            .upsert_node("Person", NodeId::from_uuid(Uuid::now_v7()), &person("a", 1))
            .unwrap();
        writer.commit_batch().await.unwrap();
        *counting.slow.lock().unwrap() = Some(("/wal/".into(), Duration::from_millis(400)));
        follower.refresh().await.unwrap();
        *counting.slow.lock().unwrap() = None;
        assert_eq!(follower.manifest_version(), writer.manifest_version());
        assert!(
            follower.head_age() >= Duration::from_millis(350),
            "head confirmed {:?} ago",
            follower.head_age()
        );
        // The next refresh finds nothing newer and confirms it fresh.
        follower.refresh().await.unwrap();
        assert!(follower.head_age() < Duration::from_millis(350));
    }

    async fn pin_versions(store: &Arc<dyn ObjectStore>, paths: &NamespacePaths) -> Vec<u64> {
        let metas: Vec<_> = store
            .list(Some(&paths.pins_dir()))
            .try_collect()
            .await
            .unwrap();
        let mut out = Vec::new();
        for meta in metas {
            let body = store
                .get(&meta.location)
                .await
                .unwrap()
                .bytes()
                .await
                .unwrap();
            out.push(
                serde_json::from_slice::<crate::PinLease>(&body)
                    .unwrap()
                    .version,
            );
        }
        out
    }

    #[tokio::test]
    async fn one_standing_lease_advances_to_the_oldest_read_in_use() {
        let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let paths = paths("follow-lease");
        let mut writer = WriterSession::open(store.clone(), paths.clone())
            .await
            .unwrap();
        let follower = Follower::open(store.clone(), paths.clone(), options())
            .await
            .unwrap();
        let opened = follower.manifest_version();
        let held = follower.snapshot();
        for i in 0..10 {
            writer
                .upsert_node(
                    "Person",
                    NodeId::from_uuid(Uuid::now_v7()),
                    &person(&format!("a{i}"), i),
                )
                .unwrap();
            writer.commit_batch().await.unwrap();
            follower.refresh().await.unwrap();
        }
        assert_eq!(
            pin_versions(&store, &paths).await,
            vec![opened],
            "one lease object"
        );

        // Due for renewal while a read still holds the opening version.
        follower
            .state
            .lock()
            .await
            .lease
            .as_mut()
            .unwrap()
            .expires_at_unix = unix_now();
        follower.maintain().await;
        assert_eq!(pin_versions(&store, &paths).await, vec![opened]);

        // That read is done: the floor moves up to the published version.
        drop(held);
        follower
            .state
            .lock()
            .await
            .lease
            .as_mut()
            .unwrap()
            .expires_at_unix = unix_now();
        follower.maintain().await;
        assert_eq!(
            pin_versions(&store, &paths).await,
            vec![writer.manifest_version()]
        );

        // A floor never moves back.
        let mut state = follower.state.lock().await;
        let pin = state.lease.as_mut().unwrap();
        assert!(!pin.advance(opened).await.unwrap());
        assert_eq!(pin.version(), writer.manifest_version());
        drop(state);

        follower.release().await.unwrap();
        assert!(pin_versions(&store, &paths).await.is_empty());
        assert!(follower.needs_refresh());
        follower.maintain().await;
        assert_eq!(pin_versions(&store, &paths).await.len(), 1);
        assert!(!follower.needs_refresh());
    }

    #[tokio::test]
    async fn a_sweep_never_reclaims_a_version_an_in_flight_read_uses() {
        let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let paths = paths("follow-sweep");
        let mut writer = WriterSession::open(store.clone(), paths.clone())
            .await
            .unwrap();
        for name in ["a", "b"] {
            writer
                .upsert_node(
                    "Person",
                    NodeId::from_uuid(Uuid::now_v7()),
                    &person(name, 1),
                )
                .unwrap();
            writer.commit_batch().await.unwrap();
            let schema = writer.snapshot().manifest().manifest.schema.clone();
            writer.flush(schema).await.unwrap();
        }
        let follower = Follower::open(store.clone(), paths.clone(), options())
            .await
            .unwrap();
        let in_flight = follower.snapshot();
        let schema = writer.snapshot().manifest().manifest.schema.clone();
        writer.compact_l0(&schema).await.unwrap();
        follower.refresh().await.unwrap();
        let ms = ManifestStore::new(store.clone(), paths.clone());
        let sweep = || async {
            crate::sweep_orphans(&ms, u64::MAX, Duration::ZERO, 4, true)
                .await
                .unwrap();
        };
        sweep().await;
        assert_eq!(
            in_flight.borrow().scan_label("Person").await.unwrap().len(),
            2
        );
        assert_eq!(
            follower
                .snapshot()
                .borrow()
                .scan_label("Person")
                .await
                .unwrap()
                .len(),
            2
        );

        // Once the read is done and the lease advanced, the old files go.
        let old_ssts: Vec<Path> = in_flight
            .manifest()
            .manifest
            .ssts
            .iter()
            .map(|s| Path::from(format!("{}/{}", paths.namespace_prefix().as_ref(), s.path)))
            .collect();
        drop(in_flight);
        follower
            .state
            .lock()
            .await
            .lease
            .as_mut()
            .unwrap()
            .expires_at_unix = unix_now();
        follower.maintain().await;
        sweep().await;
        for path in &old_ssts {
            assert!(
                store.head(path).await.is_err(),
                "{path} outlived its readers"
            );
        }
        assert_eq!(
            follower
                .snapshot()
                .borrow()
                .scan_label("Person")
                .await
                .unwrap()
                .len(),
            2
        );
    }

    /// The standing lease's floor follows the head within
    /// `LEASE_FLOOR_ADVANCE_EVERY` instead of once per half TTL (with a
    /// replica attached, the floor lagged minutes behind a busy writer and
    /// the sweep reclaimed almost nothing), and still never passes a version
    /// a read uses.
    #[tokio::test]
    async fn the_lease_floor_follows_the_head_soon_but_never_passes_a_read() {
        let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let paths = paths("follow-advance");
        let mut writer = WriterSession::open(store.clone(), paths.clone())
            .await
            .unwrap();
        for name in ["a", "b"] {
            writer
                .upsert_node(
                    "Person",
                    NodeId::from_uuid(Uuid::now_v7()),
                    &person(name, 1),
                )
                .unwrap();
            writer.commit_batch().await.unwrap();
            let schema = writer.snapshot().manifest().manifest.schema.clone();
            writer.flush(schema).await.unwrap();
        }
        let follower = Follower::open(store.clone(), paths.clone(), options())
            .await
            .unwrap();
        let opened = follower.manifest_version();
        let held = follower.snapshot();
        let schema = writer.snapshot().manifest().manifest.schema.clone();
        writer.compact_l0(&schema).await.unwrap();
        follower.refresh().await.unwrap();
        assert!(follower.manifest_version() > opened);
        let ttl = ttl_secs(DEFAULT_PIN_TTL);
        let advance = ttl_secs(LEASE_FLOOR_ADVANCE_EVERY);
        // Backdate the last lease write by `seconds` (renewal not yet due).
        let written_ago = |seconds: i64| {
            let follower = &follower;
            async move {
                follower
                    .state
                    .lock()
                    .await
                    .lease
                    .as_mut()
                    .unwrap()
                    .expires_at_unix = unix_now() + ttl - seconds;
            }
        };
        let ms = ManifestStore::new(store.clone(), paths.clone());
        let sweep = || async {
            crate::sweep_orphans(&ms, u64::MAX, Duration::ZERO, 4, true)
                .await
                .unwrap();
        };

        // A read still holds the opening version: the floor stays there,
        // however long ago the lease was written, and the sweep keeps it.
        written_ago(advance + 1).await;
        follower.maintain().await;
        assert_eq!(pin_versions(&store, &paths).await, vec![opened]);
        sweep().await;
        assert_eq!(held.borrow().scan_label("Person").await.unwrap().len(), 2);

        // The read is done. A lease written just now is not rewritten ...
        drop(held);
        written_ago(0).await;
        follower.maintain().await;
        assert_eq!(pin_versions(&store, &paths).await, vec![opened]);
        // ... but once the advance interval has passed (long before the
        // half-TTL renewal), the floor moves up to the served version.
        written_ago(advance + 1).await;
        follower.maintain().await;
        assert_eq!(
            pin_versions(&store, &paths).await,
            vec![follower.manifest_version()]
        );
        assert!(advance + 1 < ttl / 2);

        // The sweep now reclaims what only the opening version read, and
        // the follower still reads everything.
        let old_bodies = ms.load_manifest_at(opened).await.unwrap();
        sweep().await;
        for sst in &old_bodies.ssts {
            let path = Path::from(format!(
                "{}/{}",
                paths.namespace_prefix().as_ref(),
                sst.path
            ));
            assert!(
                store.head(&path).await.is_err(),
                "{path} outlived its readers"
            );
        }
        assert_eq!(
            follower
                .snapshot()
                .borrow()
                .scan_label("Person")
                .await
                .unwrap()
                .len(),
            2
        );
    }

    #[tokio::test]
    async fn a_dropped_and_recreated_namespace_is_detected() {
        let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let paths = paths("follow-recreate");
        let mut writer = WriterSession::open(store.clone(), paths.clone())
            .await
            .unwrap();
        for i in 0..4 {
            writer
                .upsert_node(
                    "Person",
                    NodeId::from_uuid(Uuid::now_v7()),
                    &person(&format!("old{i}"), i),
                )
                .unwrap();
            writer.commit_batch().await.unwrap();
        }
        let mut opts = options();
        opts.identity_check_interval = Duration::ZERO;
        let follower = Follower::open(store.clone(), paths.clone(), opts)
            .await
            .unwrap();
        assert_eq!(
            follower
                .snapshot()
                .borrow()
                .scan_label("Person")
                .await
                .unwrap()
                .len(),
            4
        );
        drop(writer);

        // Drop every object of the namespace, then recreate it with less
        // history: the new head sits below the version the follower serves.
        let all: Vec<_> = store
            .list(Some(&paths.namespace_prefix()))
            .try_collect()
            .await
            .unwrap();
        for meta in all {
            store.delete(&meta.location).await.unwrap();
        }
        let mut writer = WriterSession::open(store.clone(), paths.clone())
            .await
            .unwrap();
        writer
            .upsert_node(
                "Person",
                NodeId::from_uuid(Uuid::now_v7()),
                &person("new", 9),
            )
            .unwrap();
        writer.commit_batch().await.unwrap();
        assert!(writer.manifest_version() < follower.manifest_version());

        let out = follower.refresh().await.unwrap();
        assert!(out.identity_reset, "{out:?}");
        assert_eq!(out.route, RefreshRoute::Full);
        assert_eq!(follower.manifest_version(), writer.manifest_version());
        let names = vec!["new".to_string(), "old0".to_string()];
        assert_matches_full_replay(&follower, &store, &paths, &names).await;
    }

    #[tokio::test]
    async fn a_missing_namespace_is_never_created() {
        let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let paths = paths("follow-missing");
        let err = Follower::open(store.clone(), paths.clone(), options())
            .await
            .unwrap_err();
        assert!(
            matches!(
                err,
                Error::ObjectStore(object_store::Error::NotFound { .. })
            ),
            "{err:?}"
        );
        let left: Vec<_> = store.list(None).try_collect().await.unwrap();
        assert!(left.is_empty(), "a follower wrote {left:?}");
    }

    #[test]
    fn release_through_lsn_keeps_newer_writes() {
        let id = |b: u8| {
            let mut bytes = [0u8; 16];
            bytes[15] = b;
            NodeId::from_uuid(Uuid::from_bytes(bytes))
        };
        let mut m = Memtable::new();
        m.apply(
            MemKey::Node { id: id(1) },
            1,
            crate::memtable::MemOp::Tombstone,
        );
        m.apply(
            MemKey::Node { id: id(2) },
            2,
            crate::memtable::MemOp::Upsert(bytes::Bytes::from_static(b"x")),
        );
        m.apply(
            MemKey::Node { id: id(2) },
            5,
            crate::memtable::MemOp::Upsert(bytes::Bytes::from_static(b"y")),
        );
        m.apply(
            MemKey::Node { id: id(3) },
            3,
            crate::memtable::MemOp::Upsert(bytes::Bytes::from_static(b"z")),
        );
        assert_eq!(m.release_through_lsn(3), 2);
        let left: Vec<_> = m.iter().map(|(k, e)| (k.clone(), e.lsn)).collect();
        assert_eq!(left, vec![(MemKey::Node { id: id(2) }, 5)]);
        assert_eq!(m.release_through_lsn(10), 1);
        assert!(m.is_empty());
        assert_eq!(m.bytes_estimate(), 0);
    }

    // 3.6 c-replica (D)
    /// A step that writes no node (edges only, a flush of the WAL tail, a
    /// compaction) keeps the published version's read caches; a node
    /// commit gets fresh ones. Every version still reads exactly what a
    /// fresh full replay reads.
    #[tokio::test]
    async fn read_caches_carry_across_steps_that_change_no_node() {
        // Asserts exact values of process-global state that other tests of this
        // binary change: runs alone in a process of its own.
        if !crate::test_process::run_in_own_process(
            module_path!(),
            "read_caches_carry_across_steps_that_change_no_node",
        ) {
            return;
        }
        let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let paths = paths("follow-carry");
        let mut writer = WriterSession::open(store.clone(), paths.clone())
            .await
            .unwrap();
        // The first node flush with key columns on raises the storage format
        // (a step that drops the caches); take it before they are warmed.
        let seed = NodeId::from_uuid(Uuid::now_v7());
        writer
            .upsert_node("Person", seed, &person("seed", 100))
            .unwrap();
        writer.commit_batch().await.unwrap();
        let schema = writer.snapshot().manifest().manifest.schema.clone();
        writer.flush(schema).await.unwrap();
        let mut ids = Vec::new();
        let mut names = vec!["seed".to_string()];
        for i in 0..4 {
            let id = NodeId::from_uuid(Uuid::now_v7());
            let name = format!("p{i}");
            writer.upsert_node("Person", id, &person(&name, i)).unwrap();
            ids.push(id);
            names.push(name);
        }
        writer.commit_batch().await.unwrap();
        let follower = Follower::open(store.clone(), paths.clone(), options())
            .await
            .unwrap();
        // Warm the caches of the first version.
        assert_matches_full_replay(&follower, &store, &paths, &names).await;
        let cache_of = |follower: &Follower| {
            Arc::clone(
                follower
                    .snapshot()
                    .property_index_cache
                    .as_ref()
                    .expect("read caches on"),
            )
        };
        let mut cache = cache_of(&follower);

        // An edge-only commit carries the caches.
        writer
            .upsert_edge("R", ids[0], ids[1], &EdgeWriteRecord::default())
            .unwrap();
        writer.commit_batch().await.unwrap();
        let outcome = follower.refresh().await.unwrap();
        assert_eq!(outcome.route, RefreshRoute::Incremental);
        assert!(Arc::ptr_eq(&cache, &cache_of(&follower)), "edge commit");
        assert_matches_full_replay(&follower, &store, &paths, &names).await;

        // A flush of the WAL tail (node rows move into SSTs) carries them
        // too, with the memtable claimants dropped.
        let schema = writer.snapshot().manifest().manifest.schema.clone();
        writer.flush(schema).await.unwrap();
        follower.refresh().await.unwrap();
        assert!(Arc::ptr_eq(&cache, &cache_of(&follower)), "flush");
        assert_matches_full_replay(&follower, &store, &paths, &names).await;

        // A node commit gets fresh caches.
        let id = NodeId::from_uuid(Uuid::now_v7());
        writer.upsert_node("Person", id, &person("p9", 9)).unwrap();
        names.push("p9".into());
        writer.commit_batch().await.unwrap();
        follower.refresh().await.unwrap();
        assert!(!Arc::ptr_eq(&cache, &cache_of(&follower)), "node commit");
        assert_matches_full_replay(&follower, &store, &paths, &names).await;
        cache = cache_of(&follower);

        // A compaction (after another flush) carries them.
        let schema = writer.snapshot().manifest().manifest.schema.clone();
        writer.flush(schema.clone()).await.unwrap();
        follower.refresh().await.unwrap();
        assert!(Arc::ptr_eq(&cache, &cache_of(&follower)), "second flush");
        writer.compact_l0(&schema).await.unwrap();
        let outcome = follower.refresh().await.unwrap();
        assert!(outcome.advanced());
        assert!(Arc::ptr_eq(&cache, &cache_of(&follower)), "compaction");
        assert_matches_full_replay(&follower, &store, &paths, &names).await;

        // A deleted node is a node write: fresh caches, and the delete shows.
        writer.tombstone_node("Person", ids[2]).unwrap();
        writer.commit_batch().await.unwrap();
        follower.refresh().await.unwrap();
        assert!(!Arc::ptr_eq(&cache, &cache_of(&follower)), "node delete");
        assert_matches_full_replay(&follower, &store, &paths, &names).await;
    }

    // 3.6 cf-replica (REP-1)
    /// A namespace dropped and recreated by another writer until its head is
    /// past the version the follower serves is found by `newer_pointer`
    /// alone, with every step a carry would accept (same schema and labels,
    /// no WAL, LSNs below the old high water). The follower must not keep
    /// the old namespace's caches: it detects the replaced pointer and
    /// serves exactly what a fresh replay serves. A plain writer takeover
    /// still carries.
    #[tokio::test]
    async fn a_namespace_recreated_past_the_served_version_gets_fresh_caches() {
        let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let paths = paths("follow-recreate-past");
        let mut writer = WriterSession::open(store.clone(), paths.clone())
            .await
            .unwrap();
        for b in 0..6 {
            for i in 0..10 {
                let name = format!("old{b}_{i}");
                writer
                    .upsert_node(
                        "Person",
                        NodeId::from_uuid(Uuid::now_v7()),
                        &person(&name, i),
                    )
                    .unwrap();
            }
            writer.commit_batch().await.unwrap();
        }
        let schema = writer.snapshot().manifest().manifest.schema.clone();
        writer.flush(schema).await.unwrap();
        let follower = Follower::open(store.clone(), paths.clone(), options())
            .await
            .unwrap();
        let mut names = vec!["old0_0".to_string(), "old5_9".to_string()];
        // Warm the caches: exact counts and the name -> id map.
        assert_matches_full_replay(&follower, &store, &paths, &names).await;
        let served = follower.manifest_version();
        drop(writer);

        let all: Vec<_> = store
            .list(Some(&paths.namespace_prefix()))
            .try_collect()
            .await
            .unwrap();
        for meta in all {
            store.delete(&meta.location).await.unwrap();
        }
        let mut writer = WriterSession::open(store.clone(), paths.clone())
            .await
            .unwrap();
        let mut ids = Vec::new();
        let mut i = 0;
        while writer.manifest_version() <= served + 2 {
            let id = NodeId::from_uuid(Uuid::now_v7());
            let name = format!("new{i}");
            writer.upsert_node("Person", id, &person(&name, i)).unwrap();
            writer.commit_batch().await.unwrap();
            ids.push(id);
            names.push(name);
            i += 1;
        }
        let schema = writer.snapshot().manifest().manifest.schema.clone();
        writer.flush(schema).await.unwrap();
        assert!(writer.manifest_version() > served);

        let out = follower.refresh().await.unwrap();
        assert!(out.identity_reset, "{out:?}");
        assert_eq!(follower.manifest_version(), writer.manifest_version());
        assert_matches_full_replay(&follower, &store, &paths, &names).await;

        // A writer takeover of the same namespace: the served version is in
        // the new writer's history, so an edge-only step still carries.
        let cache = Arc::clone(follower.snapshot().property_index_cache.as_ref().unwrap());
        let checks = follower_counters().lineage_checks;
        drop(writer);
        let mut writer = WriterSession::open(store.clone(), paths.clone())
            .await
            .unwrap();
        writer
            .upsert_edge("R", ids[0], ids[1], &EdgeWriteRecord::default())
            .unwrap();
        writer.commit_batch().await.unwrap();
        let out = follower.refresh().await.unwrap();
        assert!(!out.identity_reset, "{out:?}");
        assert!(out.advanced());
        assert!(follower_counters().lineage_checks > checks);
        assert!(Arc::ptr_eq(
            &cache,
            follower.snapshot().property_index_cache.as_ref().unwrap()
        ));
        assert_matches_full_replay(&follower, &store, &paths, &names).await;
    }

    // 3.6 cf-replica (REP-7)
    /// A memory-pressure reclaim makes the follower drop its read caches at
    /// its next refresh, even when nothing new was committed, and the
    /// fresh caches still read exactly what a full replay reads.
    #[tokio::test]
    async fn a_reclaim_drops_the_follower_read_caches() {
        let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let paths = paths("follow-shed");
        let mut writer = WriterSession::open(store.clone(), paths.clone())
            .await
            .unwrap();
        let names: Vec<String> = (0..4).map(|i| format!("p{i}")).collect();
        for (i, name) in names.iter().enumerate() {
            writer
                .upsert_node(
                    "Person",
                    NodeId::from_uuid(Uuid::now_v7()),
                    &person(name, i as i64),
                )
                .unwrap();
        }
        writer.commit_batch().await.unwrap();
        let follower = Follower::open(store.clone(), paths.clone(), options())
            .await
            .unwrap();
        assert_matches_full_replay(&follower, &store, &paths, &names).await;
        let cache = Arc::clone(follower.snapshot().property_index_cache.as_ref().unwrap());
        let version = follower.manifest_version();
        // Without a reclaim, an unchanged refresh keeps them.
        follower.refresh().await.unwrap();
        assert!(Arc::ptr_eq(
            &cache,
            follower.snapshot().property_index_cache.as_ref().unwrap()
        ));
        // As if `request_cache_shed` ran (the global epoch is left alone so
        // tests running beside this one keep their caches).
        follower.state.lock().await.shed_seen = u64::MAX;
        let out = follower.refresh().await.unwrap();
        assert_eq!(out.route, RefreshRoute::Unchanged);
        assert_eq!(follower.manifest_version(), version);
        let fresh = Arc::clone(follower.snapshot().property_index_cache.as_ref().unwrap());
        assert!(!Arc::ptr_eq(&cache, &fresh), "the reclaim kept the caches");
        assert_matches_full_replay(&follower, &store, &paths, &names).await;
        // Seen once: the next refresh keeps the fresh ones.
        follower.refresh().await.unwrap();
        assert!(Arc::ptr_eq(
            &fresh,
            follower.snapshot().property_index_cache.as_ref().unwrap()
        ));
    }

    // 3.6 cf-replica (REP-6)
    /// After `close`, no refresh, staleness check or upkeep writes a lease
    /// (or reads the store) again.
    #[tokio::test]
    async fn a_closed_follower_never_writes_a_lease_again() {
        let counting = CountingStore::new();
        let store: Arc<dyn ObjectStore> = counting.clone();
        let paths = paths("follow-close");
        let mut writer = WriterSession::open(store.clone(), paths.clone())
            .await
            .unwrap();
        writer
            .upsert_node("Person", NodeId::from_uuid(Uuid::now_v7()), &person("a", 1))
            .unwrap();
        writer.commit_batch().await.unwrap();
        let follower = Follower::open(store.clone(), paths.clone(), options())
            .await
            .unwrap();
        follower.close().await.unwrap();
        let pins = pin_versions(&store, &paths).await;
        counting.reset();
        writer
            .upsert_node("Person", NodeId::from_uuid(Uuid::now_v7()), &person("b", 2))
            .unwrap();
        writer.commit_batch().await.unwrap();
        counting.reset();
        assert!(!follower.needs_refresh());
        follower.refresh().await.unwrap();
        follower.maintain().await;
        assert!(!follower
            .await_version(u64::MAX, Duration::from_millis(120))
            .await
            .unwrap());
        assert_eq!(
            counting.counts(),
            (0, 0, 0, 0),
            "a closed follower used the store"
        );
        assert_eq!(pin_versions(&store, &paths).await, pins);
    }
}
