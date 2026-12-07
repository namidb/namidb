//! CSR-style adjacency materialised in RAM for fast `Snapshot::edge_lookup`.
//!
//! See [`docs/rfc/018-csr-adjacency.md`](../../../docs/rfc/018-csr-adjacency.md)
//! for motivation, design, and the bench-validated rationale (CSR + cache layers
//! profiling identified per-call SST decode as the dominant cost in IC09 →
//! ~578 ms p50, 353× vs Kùzu).
//!
//! ## Shape
//!
//! For each `(edge SST set, edge_type, direction)` triple, an
//! [`EdgeAdjacency`] holds five parallel arrays — a slim CSR mirror of the
//! on-disk format ([`crate::sst::edges`]):
//!
//! - `keys`: sorted `NodeId`s present as source/dst keys.
//! - `offsets`: `partners[offsets[i]..offsets[i+1]]` are key `i`'s edges.
//! - `partners`: counterpart `NodeId` of every edge (dst for fwd, src for inv).
//! - `lsns`: per-edge LSN.
//! - `tombstones`: per-edge bit; true ⇒ this edge has been deleted at `lsn`.
//!
//! ## Keyed by the immutable SST set (3.7)
//!
//! A CSR is a pure function of the edge SSTs of one `(edge type, direction)`:
//! SST objects are immutable and their paths unique. The cache key is
//! therefore the namespace plus the sorted list of those SST paths
//! ([`AdjacencyKey::for_sst_set`]), not the manifest version. A commit that
//! leaves the edge SSTs of a type alone (every WAL group commit, a node-only
//! flush, an index build) keeps serving the same CSR; only a flush or a
//! compaction of that edge type makes a new one. Memtable edges and
//! tombstones are never in the CSR: readers overlay them at read time with
//! the same last-LSN-wins rule as the SST path.
//!
//! When the new SST set is a superset of a cached one (a flush added SSTs),
//! the build merges the cached CSR with the rows of the added SSTs only
//! instead of decoding every SST again.
//!
//! ## Build off the request path
//!
//! On the default route a missing CSR is built by a background task once
//! the `(edge type, direction)` shows repeated demand; the request that
//! misses, and every request until the build lands, reads the paged SST path,
//! which returns the same topology. Explicit callers
//! (`Snapshot::out_edges_via_csr`) and `NAMIDB_ADJACENCY=1` build inline.
//!
//! ## Slim, not fat
//!
//! The CSR stores topology only. `EdgeView.properties` for SST-sourced edges
//! comes back as an empty map. Memtable-sourced edges keep their full
//! property maps (decoded from the upsert payload, like today). On the
//! default route only the topology reads (`edge_lookup_topology`,
//! `sorted_partners`) use the CSR; `out_edges` / `in_edges`, which return
//! edge properties, stay on the SST path unless `NAMIDB_ADJACENCY=1` forces
//! the slim route for them too.

use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use uuid::Uuid;

use namidb_core::NodeId;

use crate::cache::SstCache;
use crate::cache_budget::{legacy_budget_bytes, shared_cache_capacities};
use crate::error::{Error, Result};
use crate::manifest::{LoadedManifest, SstKind};
use crate::paths::NamespacePaths;
use crate::sst::edges::reader::EdgeSstReader;
use crate::sst::edges::EdgeDirection;

/// Default budget for an [`AdjacencyCache`]: 512 MiB. Override via
/// `NAMIDB_ADJACENCY_BUDGET_MIB`. Without the override the request is the
/// larger of this and a quarter of `NAMIDB_CACHE_MAX_BYTES` (see
/// [`crate::cache_budget`]), scaled like every other tier.
pub const DEFAULT_ADJACENCY_BUDGET_MIB: usize = 512;

/// How the `NAMIDB_ADJACENCY` switch routes edge reads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AdjacencyMode {
    /// `0`, `false`, `no`, `off`, or an unrecognised value: every read stays
    /// on the paged SST path and no CSR is built.
    Off,
    /// Unset (the default): topology reads use a CSR when one is resident,
    /// and a missing CSR is built in the background on demand.
    Default,
    /// `1`, `true`, `yes`, `on`: every edge read, `out_edges` / `in_edges`
    /// included, resolves through the CSR and a missing one is built inline.
    Forced,
}

/// Read the `NAMIDB_ADJACENCY` switch. See [`AdjacencyMode`].
pub fn adjacency_mode() -> AdjacencyMode {
    match std::env::var("NAMIDB_ADJACENCY") {
        Err(_) => AdjacencyMode::Default,
        Ok(value) => match value.trim().to_ascii_lowercase().as_str() {
            "1" | "true" | "yes" | "on" => AdjacencyMode::Forced,
            _ => AdjacencyMode::Off,
        },
    }
}

/// Whether topology reads may use the CSR (default on; `NAMIDB_ADJACENCY=0`
/// turns it off).
pub fn adjacency_enabled() -> bool {
    adjacency_mode() != AdjacencyMode::Off
}

/// Read `NAMIDB_ADJACENCY_BUDGET_MIB` or fall back to [`DEFAULT_ADJACENCY_BUDGET_MIB`].
pub fn adjacency_budget_bytes() -> usize {
    legacy_budget_bytes("NAMIDB_ADJACENCY_BUDGET_MIB", DEFAULT_ADJACENCY_BUDGET_MIB)
}

/// Process-wide shared [`AdjacencyCache`]: one instance for every
/// [`crate::WriterSession`] the process opens. Its ceiling is a share of the
/// process-wide `NAMIDB_CACHE_MAX_BYTES` maximum.
/// Sharing is only sound because [`AdjacencyKey`] embeds the namespace
/// prefix — two tenants can hold SSTs under the same relative path.
///
/// The enable flag and budget are read once, on first use. Returns `None`
/// when `NAMIDB_ADJACENCY` turns adjacency off or
/// `NAMIDB_CACHE_MAX_BYTES=0` at first use.
/// Callers needing a private
/// instance inject one via
/// [`crate::ingest::WriterSession::open_with_caches`].
pub fn shared_adjacency_cache() -> Option<Arc<AdjacencyCache>> {
    static SHARED: OnceLock<Option<Arc<AdjacencyCache>>> = OnceLock::new();
    SHARED
        .get_or_init(|| {
            let capacity = shared_cache_capacities().adjacency_capacity_bytes();
            (adjacency_enabled() && capacity > 0).then(|| Arc::new(AdjacencyCache::new(capacity)))
        })
        .clone()
}

/// Per-key projection of an [`EdgeAdjacency`]. Lifetime-bound to the
/// adjacency it came from — callers copy out the partner / lsn / tombstone
/// they care about while still holding the `Arc<EdgeAdjacency>`.
#[derive(Debug, Clone, Copy)]
pub struct EdgeSlice<'a> {
    pub partners: &'a [NodeId],
    pub lsns: &'a [u64],
    pub tombstones: &'a [bool],
}

impl<'a> EdgeSlice<'a> {
    pub fn len(&self) -> usize {
        self.partners.len()
    }
    pub fn is_empty(&self) -> bool {
        self.partners.is_empty()
    }
}

/// In-RAM CSR slim adjacency for a single
/// `(edge SST set, edge_type, direction)` triple.
#[derive(Debug)]
pub struct EdgeAdjacency {
    pub edge_type: String,
    pub direction: EdgeDirection,
    /// Manifest version of the snapshot that built it. Diagnostics and the
    /// supersede rule only: the cache key is the SST set.
    pub manifest_version: u64,
    keys: Vec<NodeId>,
    offsets: Vec<u32>,
    partners: Vec<NodeId>,
    lsns: Vec<u64>,
    tombstones: Vec<bool>,
}

impl EdgeAdjacency {
    /// Empty adjacency for a `(scope, direction)` group with no SSTs in
    /// the manifest. Memtable overlay still works against it.
    pub fn empty(edge_type: String, direction: EdgeDirection, manifest_version: u64) -> Self {
        Self {
            edge_type,
            direction,
            manifest_version,
            keys: Vec::new(),
            offsets: vec![0],
            partners: Vec::new(),
            lsns: Vec::new(),
            tombstones: Vec::new(),
        }
    }

    /// Count of distinct keys (src for forward, dst for inverse).
    pub fn key_count(&self) -> usize {
        self.keys.len()
    }

    /// Total edges across all keys.
    pub fn edge_count(&self) -> usize {
        self.partners.len()
    }

    /// Look up `key` and return the parallel slices of its edges.
    /// Returns `None` when the key has zero rows in the SSTs.
    pub fn lookup(&self, key: NodeId) -> Option<EdgeSlice<'_>> {
        let idx = self.keys.binary_search(&key).ok()?;
        let lo = self.offsets[idx] as usize;
        let hi = self.offsets[idx + 1] as usize;
        Some(EdgeSlice {
            partners: &self.partners[lo..hi],
            lsns: &self.lsns[lo..hi],
            tombstones: &self.tombstones[lo..hi],
        })
    }

    /// Every `(key, partner, lsn, tombstone)` row in `(key, partner)` order.
    fn rows(&self) -> impl Iterator<Item = ([u8; 16], [u8; 16], u64, bool)> + '_ {
        self.keys.iter().enumerate().flat_map(move |(idx, key)| {
            let lo = self.offsets[idx] as usize;
            let hi = self.offsets[idx + 1] as usize;
            (lo..hi).map(move |i| {
                (
                    *key.as_bytes(),
                    *self.partners[i].as_bytes(),
                    self.lsns[i],
                    self.tombstones[i],
                )
            })
        })
    }

    /// Approximate memory footprint used by [`AdjacencyCache`] for budget
    /// accounting. Counts the buffer-backing storage of each Vec plus a
    /// small overhead allowance.
    pub fn approx_bytes(&self) -> usize {
        self.keys
            .capacity()
            .saturating_mul(16)
            .saturating_add(self.offsets.capacity().saturating_mul(4))
            .saturating_add(self.partners.capacity().saturating_mul(16))
            .saturating_add(self.lsns.capacity().saturating_mul(8))
            .saturating_add(self.tombstones.capacity())
            .saturating_add(self.edge_type.capacity())
            .saturating_add(std::mem::size_of::<Self>())
            .saturating_add(64)
    }
}

/// Identity of the data one CSR was built from.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum AdjacencySource {
    /// The sorted relative paths of the edge SSTs of one
    /// `(edge type, direction)`. SST objects are immutable and their paths
    /// unique, so equal lists mean equal contents.
    SstSet(Arc<[String]>),
    /// A caller-chosen generation label (tests, private caches).
    Generation(u64),
}

/// Hash key for the adjacency cache. Must mirror exactly the tuple that
/// uniquely identifies one CSR — collisions across different SST sets (or,
/// now that the cache is shared process-wide, across namespaces) would
/// surface stale or foreign data.
///
/// `namespace` is the object-store namespace prefix (`<root>/<ns>`, no
/// trailing slash — [`crate::paths::NamespacePaths::namespace_prefix`]);
/// see [`crate::node_cache::NodeCacheKey`] for the rationale.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct AdjacencyKey {
    pub namespace: Arc<str>,
    pub source: AdjacencySource,
    pub edge_type: String,
    pub direction: EdgeDirection,
}

impl AdjacencyKey {
    /// Key labelled by a caller-chosen generation.
    pub fn new(
        namespace: impl Into<Arc<str>>,
        generation: u64,
        edge_type: impl Into<String>,
        direction: EdgeDirection,
    ) -> Self {
        Self {
            namespace: namespace.into(),
            source: AdjacencySource::Generation(generation),
            edge_type: edge_type.into(),
            direction,
        }
    }

    /// Key of the CSR built from exactly the edge SSTs `paths` (any order).
    pub fn for_sst_set(
        namespace: impl Into<Arc<str>>,
        mut paths: Vec<String>,
        edge_type: impl Into<String>,
        direction: EdgeDirection,
    ) -> Self {
        paths.sort_unstable();
        paths.dedup();
        Self {
            namespace: namespace.into(),
            source: AdjacencySource::SstSet(paths.into()),
            edge_type: edge_type.into(),
            direction,
        }
    }

    /// The key a snapshot whose manifest is `manifest` resolves for
    /// `(edge_type, direction)`.
    pub fn for_manifest(
        namespace: Arc<str>,
        manifest: &LoadedManifest,
        edge_type: &str,
        direction: EdgeDirection,
    ) -> Self {
        let paths = manifest
            .index
            .scope_descriptors(sst_kind(direction), edge_type)
            .iter()
            .map(|idx| manifest.manifest.ssts[*idx].path.clone())
            .collect();
        Self::for_sst_set(namespace, paths, edge_type, direction)
    }

    fn sst_set(&self) -> Option<&[String]> {
        match &self.source {
            AdjacencySource::SstSet(paths) => Some(paths),
            AdjacencySource::Generation(_) => None,
        }
    }

    fn same_scope(&self, other: &Self) -> bool {
        self.direction == other.direction
            && self.edge_type == other.edge_type
            && self.namespace == other.namespace
    }
}

fn sst_kind(direction: EdgeDirection) -> SstKind {
    match direction {
        EdgeDirection::Forward => SstKind::EdgesFwd,
        EdgeDirection::Inverse => SstKind::EdgesInv,
    }
}

fn adjacency_entry_weight(key: &AdjacencyKey, adjacency: &EdgeAdjacency) -> usize {
    const MAP_ENTRY_OVERHEAD_BYTES: usize = 192;
    let source_bytes = key.sst_set().map_or(0, |paths| {
        paths.iter().fold(0usize, |total, path| {
            total
                .saturating_add(path.capacity())
                .saturating_add(std::mem::size_of::<String>())
        })
    });
    adjacency
        .approx_bytes()
        .saturating_add(std::mem::size_of::<AdjacencyKey>())
        .saturating_add(key.edge_type.capacity())
        .saturating_add(source_bytes)
        // Arc clones normally share this buffer, but charging it once per
        // entry bounds churn across distinct, arbitrarily long namespaces.
        .saturating_add(key.namespace.len())
        // Hash bucket/load-factor slack, the Arc allocation header and
        // allocator bookkeeping.
        .saturating_add(MAP_ENTRY_OVERHEAD_BYTES)
}

/// Counters surfaced for diagnostics + tests. The cache itself relies only
/// on `used_bytes` for budget gating.
#[derive(Debug, Default)]
struct CacheStats {
    hits: AtomicU64,
    misses: AtomicU64,
    builds: AtomicU64,
    incremental_builds: AtomicU64,
    background_builds: AtomicU64,
    evictions: AtomicU64,
}

/// Distinct snapshots that must miss one key before the default route
/// starts a background build for it (see [`AdjacencyCache::note_demand`]).
pub const ADJACENCY_BUILD_DEMAND_SNAPSHOTS: u32 = 4;

/// Paged lookups one snapshot makes against one `(edge type, direction)`
/// with no resident CSR before it asks for a background build.
pub const ADJACENCY_BUILD_DEMAND_LOOKUPS: u32 = 64;

/// Lower bound of the resident bytes of one CSR edge (partner, LSN and
/// tombstone), used to refuse a background build that cannot fit.
const ADJACENCY_BYTES_PER_EDGE: usize = 16 + 8 + 1;

/// Background builds one [`AdjacencyCache`] runs at once.
const ADJACENCY_MAX_BACKGROUND_BUILDS: usize = 1;

/// Bound of the bookkeeping sets (demand counters, rejected keys).
const ADJACENCY_BOOKKEEPING_MAX: usize = 4096;

/// Process-wide CSR cache shared across `Snapshot`s — by default across
/// every `WriterSession` in the process ([`shared_adjacency_cache`]), so
/// the budget is global; keys embed the namespace so tenants never
/// collide.
///
/// A `HashMap` guarded by a `Mutex` plus a manual budget check on insert.
/// When the inserted entry would push `used_bytes > capacity_bytes`, the
/// least recently used entry is dropped first until it fits. Inserting the
/// CSR of a newer SST set of one `(namespace, edge type, direction)` drops
/// the older sets of that scope: snapshots that still read them hold their
/// own `Arc`.
pub struct AdjacencyCache {
    inner: Mutex<Inner>,
    capacity_bytes: usize,
    stats: Arc<CacheStats>,
}

struct Resident {
    adjacency: Arc<EdgeAdjacency>,
    last_used: u64,
}

struct Inner {
    map: HashMap<AdjacencyKey, Resident>,
    used_bytes: usize,
    tick: u64,
    /// Keys with a background build in flight.
    building: HashSet<AdjacencyKey>,
    /// Keys whose CSR is larger than the whole cache: never built again in
    /// the background (the paged path serves them).
    rejected: HashSet<AdjacencyKey>,
    /// Snapshots that missed a key, for [`AdjacencyCache::note_demand`].
    demand: HashMap<AdjacencyKey, u32>,
}

impl std::fmt::Debug for AdjacencyCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let inner = self.inner.lock().unwrap();
        let entries = inner.map.len();
        let used = inner.used_bytes;
        f.debug_struct("AdjacencyCache")
            .field("entries", &entries)
            .field("used_bytes", &used)
            .field("capacity_bytes", &self.capacity_bytes)
            .field("hits", &self.stats.hits.load(Ordering::Relaxed))
            .field("misses", &self.stats.misses.load(Ordering::Relaxed))
            .field("builds", &self.stats.builds.load(Ordering::Relaxed))
            .field("evictions", &self.stats.evictions.load(Ordering::Relaxed))
            .finish()
    }
}

/// Clears a key's in-flight mark when the background build ends, however it
/// ends (success, error, or the runtime dropping the task).
struct BuildingGuard {
    cache: Arc<AdjacencyCache>,
    key: Option<AdjacencyKey>,
}

impl Drop for BuildingGuard {
    fn drop(&mut self) {
        if let Some(key) = self.key.take() {
            if let Ok(mut inner) = self.cache.inner.lock() {
                inner.building.remove(&key);
            }
        }
    }
}

impl AdjacencyCache {
    pub fn new(capacity_bytes: usize) -> Self {
        Self {
            inner: Mutex::new(Inner {
                map: HashMap::new(),
                used_bytes: 0,
                tick: 0,
                building: HashSet::new(),
                rejected: HashSet::new(),
                demand: HashMap::new(),
            }),
            capacity_bytes,
            stats: Arc::new(CacheStats::default()),
        }
    }

    pub fn capacity_bytes(&self) -> usize {
        self.capacity_bytes
    }

    pub fn used_bytes(&self) -> usize {
        // Resident/cache-owned bytes only. An Arc returned to an active query
        // can outlive eviction, but the cache drops its strong reference (see
        // the adversarial pin test below).
        self.inner.lock().unwrap().used_bytes
    }

    pub fn entries(&self) -> usize {
        self.inner.lock().unwrap().map.len()
    }

    pub fn hits(&self) -> u64 {
        self.stats.hits.load(Ordering::Relaxed)
    }
    pub fn misses(&self) -> u64 {
        self.stats.misses.load(Ordering::Relaxed)
    }
    pub fn builds(&self) -> u64 {
        self.stats.builds.load(Ordering::Relaxed)
    }
    /// Builds that merged a resident CSR with the added SSTs only.
    pub fn incremental_builds(&self) -> u64 {
        self.stats.incremental_builds.load(Ordering::Relaxed)
    }
    /// Builds started off the request path.
    pub fn background_builds(&self) -> u64 {
        self.stats.background_builds.load(Ordering::Relaxed)
    }
    pub fn evictions(&self) -> u64 {
        self.stats.evictions.load(Ordering::Relaxed)
    }

    /// Probe-only fast path. Used internally by `get_or_build`; exposed
    /// so unit tests can verify a build closure was not invoked.
    pub fn get(&self, key: &AdjacencyKey) -> Option<Arc<EdgeAdjacency>> {
        let mut inner = self.inner.lock().unwrap();
        inner.tick = inner.tick.wrapping_add(1);
        let tick = inner.tick;
        match inner.map.get_mut(key) {
            Some(resident) => {
                resident.last_used = tick;
                self.stats.hits.fetch_add(1, Ordering::Relaxed);
                Some(resident.adjacency.clone())
            }
            None => {
                self.stats.misses.fetch_add(1, Ordering::Relaxed);
                None
            }
        }
    }

    /// Resolve `key`, building via `build` on miss. Build closure runs
    /// **outside the lock** so a slow build does not block readers of
    /// other keys; on the race where two builders for the same key
    /// finish concurrently, the second insert is a no-op (the first
    /// winner stays).
    pub async fn get_or_build<F, Fut>(
        &self,
        key: AdjacencyKey,
        build: F,
    ) -> Result<Arc<EdgeAdjacency>>
    where
        F: FnOnce() -> Fut,
        Fut: std::future::Future<Output = Result<EdgeAdjacency>>,
    {
        if let Some(hit) = self.get(&key) {
            return Ok(hit);
        }
        let built = build().await?;
        self.stats.builds.fetch_add(1, Ordering::Relaxed);
        Ok(self.admit(key, Arc::new(built)))
    }

    /// Insert a built CSR (or return the one a racing builder inserted).
    /// An entry larger than the whole cache is returned without being
    /// retained, and remembered so background builds do not repeat it.
    fn admit(&self, key: AdjacencyKey, arc: Arc<EdgeAdjacency>) -> Arc<EdgeAdjacency> {
        let weight = adjacency_entry_weight(&key, &arc);
        let mut inner = self.inner.lock().unwrap();
        inner.tick = inner.tick.wrapping_add(1);
        let tick = inner.tick;
        if let Some(existing) = inner.map.get_mut(&key) {
            // Another caller won the race; discard our build.
            existing.last_used = tick;
            return existing.adjacency.clone();
        }
        inner.demand.remove(&key);
        if self.capacity_bytes == 0 || weight > self.capacity_bytes {
            // Correctness never depends on retention: serve this build to the
            // caller without letting one CSR exceed the cache ceiling.
            if inner.rejected.len() >= ADJACENCY_BOOKKEEPING_MAX {
                inner.rejected.clear();
            }
            inner.rejected.insert(key);
            return arc;
        }
        // A newer SST set of the same scope supersedes the older ones.
        if key.sst_set().is_some() {
            let superseded: Vec<AdjacencyKey> = inner
                .map
                .iter()
                .filter(|(other, resident)| {
                    other.sst_set().is_some()
                        && other.same_scope(&key)
                        && resident.adjacency.manifest_version < arc.manifest_version
                })
                .map(|(other, _)| other.clone())
                .collect();
            for victim_key in superseded {
                if let Some(victim) = inner.map.remove(&victim_key) {
                    inner.used_bytes = inner
                        .used_bytes
                        .saturating_sub(adjacency_entry_weight(&victim_key, &victim.adjacency));
                    self.stats.evictions.fetch_add(1, Ordering::Relaxed);
                }
            }
        }
        // Evict to budget if necessary: least recently used first.
        while inner.used_bytes.saturating_add(weight) > self.capacity_bytes && !inner.map.is_empty()
        {
            let victim_key = inner
                .map
                .iter()
                .min_by_key(|(_, resident)| resident.last_used)
                .map(|(key, _)| key.clone());
            let Some(vk) = victim_key else { break };
            if let Some(victim) = inner.map.remove(&vk) {
                inner.used_bytes = inner
                    .used_bytes
                    .saturating_sub(adjacency_entry_weight(&vk, &victim.adjacency));
                self.stats.evictions.fetch_add(1, Ordering::Relaxed);
            }
        }
        shrink_map_if_sparse(&mut inner.map);
        inner.map.insert(
            key,
            Resident {
                adjacency: arc.clone(),
                last_used: tick,
            },
        );
        inner.used_bytes = inner.used_bytes.saturating_add(weight);
        arc
    }

    /// Count one more snapshot that missed `key`; returns the count so far.
    pub fn note_demand(&self, key: &AdjacencyKey) -> u32 {
        let mut inner = self.inner.lock().unwrap();
        if let Some(count) = inner.demand.get_mut(key) {
            *count = count.saturating_add(1);
            return *count;
        }
        if inner.demand.len() >= ADJACENCY_BOOKKEEPING_MAX {
            inner.demand.clear();
        }
        inner.demand.insert(key.clone(), 1);
        1
    }

    /// The resident CSR of the largest SST set that is a subset of `key`'s,
    /// in the same scope: the base of an incremental build.
    fn incremental_base(&self, key: &AdjacencyKey) -> Option<(Arc<[String]>, Arc<EdgeAdjacency>)> {
        let wanted = key.sst_set()?;
        let inner = self.inner.lock().unwrap();
        inner
            .map
            .iter()
            .filter_map(|(other, resident)| {
                let AdjacencySource::SstSet(paths) = &other.source else {
                    return None;
                };
                (other.same_scope(key)
                    && paths.len() < wanted.len()
                    && paths.iter().all(|path| wanted.binary_search(path).is_ok()))
                .then(|| (paths.clone(), resident.adjacency.clone()))
            })
            .max_by_key(|(paths, _)| paths.len())
    }

    /// Start a background build of the CSR for `key` from `manifest` unless
    /// it is resident, already building, or known not to fit. Returns
    /// whether a build was started. Needs a Tokio runtime; without one it
    /// does nothing (the caller keeps the paged path).
    pub fn request_background_build(
        self: &Arc<Self>,
        key: AdjacencyKey,
        manifest: LoadedManifest,
        store: Arc<dyn object_store::ObjectStore>,
        paths: NamespacePaths,
        sst_cache: Option<SstCache>,
    ) -> bool {
        let Ok(handle) = tokio::runtime::Handle::try_current() else {
            return false;
        };
        // Rows of the SSTs bound the CSR from above (each row is at most one
        // CSR edge): a type that cannot fit is never downloaded and decoded
        // just to be rejected.
        let rows: u64 = manifest
            .index
            .scope_descriptors(sst_kind(key.direction), &key.edge_type)
            .iter()
            .map(|idx| manifest.manifest.ssts[*idx].row_count)
            .sum();
        let estimate = usize::try_from(rows)
            .unwrap_or(usize::MAX)
            .saturating_mul(ADJACENCY_BYTES_PER_EDGE);
        {
            let mut inner = self.inner.lock().unwrap();
            if inner.map.contains_key(&key)
                || inner.building.contains(&key)
                || inner.rejected.contains(&key)
            {
                return false;
            }
            // One background build at a time per cache: a build holds the
            // decoded rows of a whole type, and several at once would spike
            // memory and take the CPU from queries. The paged path answers
            // until a later snapshot asks again.
            if inner.building.len() >= ADJACENCY_MAX_BACKGROUND_BUILDS {
                return false;
            }
            if estimate > self.capacity_bytes {
                if inner.rejected.len() >= ADJACENCY_BOOKKEEPING_MAX {
                    inner.rejected.clear();
                }
                inner.rejected.insert(key);
                return false;
            }
            inner.building.insert(key.clone());
        }
        self.stats.background_builds.fetch_add(1, Ordering::Relaxed);
        let cache = self.clone();
        handle.spawn(async move {
            let guard = BuildingGuard {
                cache: cache.clone(),
                key: Some(key.clone()),
            };
            let edge_type = key.edge_type.clone();
            let direction = key.direction;
            match cache
                .build_for_key(
                    &key,
                    &manifest,
                    store.as_ref(),
                    &paths,
                    sst_cache.as_ref(),
                    true,
                )
                .await
            {
                Ok(adjacency) => {
                    cache.stats.builds.fetch_add(1, Ordering::Relaxed);
                    cache.admit(key, Arc::new(adjacency));
                }
                Err(error) => {
                    tracing::debug!(
                        edge_type = %edge_type,
                        ?direction,
                        error = %error,
                        "background adjacency build failed; the paged path keeps serving"
                    );
                }
            }
            drop(guard);
        });
        true
    }

    /// Resolve `key` inline: resident, or built now (incrementally when a
    /// subset SST set is resident).
    pub async fn get_or_build_for_manifest(
        &self,
        key: AdjacencyKey,
        manifest: &LoadedManifest,
        store: &dyn object_store::ObjectStore,
        paths: &NamespacePaths,
        sst_cache: Option<&SstCache>,
    ) -> Result<Arc<EdgeAdjacency>> {
        if let Some(hit) = self.get(&key) {
            return Ok(hit);
        }
        let built = self
            .build_for_key(&key, manifest, store, paths, sst_cache, false)
            .await?;
        self.stats.builds.fetch_add(1, Ordering::Relaxed);
        Ok(self.admit(key, Arc::new(built)))
    }

    async fn build_for_key(
        &self,
        key: &AdjacencyKey,
        manifest: &LoadedManifest,
        store: &dyn object_store::ObjectStore,
        paths: &NamespacePaths,
        sst_cache: Option<&SstCache>,
        off_thread: bool,
    ) -> Result<EdgeAdjacency> {
        let base = self.incremental_base(key);
        let skip: HashSet<&str> = base
            .as_ref()
            .map(|(set, _)| set.iter().map(String::as_str).collect())
            .unwrap_or_default();
        let bodies = fetch_scope_bodies(
            manifest,
            store,
            paths,
            sst_cache,
            &key.edge_type,
            key.direction,
            &skip,
            // A background build reads the bodies once; admitting whole edge
            // SSTs would push the bounded SST tiers' hot entries out.
            !off_thread,
        )
        .await?;
        if base.is_some() {
            self.stats
                .incremental_builds
                .fetch_add(1, Ordering::Relaxed);
        }
        let base = base.map(|(_, adjacency)| adjacency);
        let edge_type = key.edge_type.clone();
        let direction = key.direction;
        let manifest_version = manifest.manifest.version;
        if off_thread {
            crate::background::spawn_blocking(move || {
                adjacency_from_bodies(edge_type, direction, manifest_version, base, bodies)
            })
            .await
            .map_err(|panic| Error::invariant(format!("adjacency build: {panic}")))?
        } else {
            adjacency_from_bodies(edge_type, direction, manifest_version, base, bodies)
        }
    }

    /// Eagerly drop every CSR belonging to `namespace` (the namespace
    /// prefix embedded in [`AdjacencyKey::namespace`]). Called when a
    /// multi-tenant host evicts a namespace — CSRs are the largest cache
    /// entries per byte, so reclaiming them eagerly matters most here.
    pub fn prune_namespace(&self, namespace: &str) {
        let mut inner = self.inner.lock().unwrap();
        let victims: Vec<AdjacencyKey> = inner
            .map
            .keys()
            .filter(|k| k.namespace.as_ref() == namespace)
            .cloned()
            .collect();
        for key in victims {
            if let Some(victim) = inner.map.remove(&key) {
                inner.used_bytes = inner
                    .used_bytes
                    .saturating_sub(adjacency_entry_weight(&key, &victim.adjacency));
            }
        }
        inner
            .demand
            .retain(|k, _| k.namespace.as_ref() != namespace);
        inner.rejected.retain(|k| k.namespace.as_ref() != namespace);
        shrink_map_if_sparse(&mut inner.map);
    }

    /// Drop every retained CSR while preserving counters and capacity.
    ///
    /// The next graph expansion rebuilds immutable adjacency on demand; this
    /// lets a process-level memory governor reclaim the largest cache tier
    /// before it has to reject new work.
    pub fn clear(&self) {
        // Keep the map and its accounting in one critical section so a
        // concurrent builder cannot insert between clearing residents and
        // resetting their byte counter.
        let mut inner = self.inner.lock().unwrap();
        // `clear()` keeps HashMap buckets proportional to the historical
        // high-water mark. Replace the table so RSS pressure can reclaim that
        // allocation as well as the CSR values.
        inner.map = HashMap::new();
        inner.used_bytes = 0;
        inner.demand = HashMap::new();
    }

    /// Count of CSR entries whose key belongs to `namespace`. Observability
    /// + test probe: with the process-wide shared cache, the global
    /// [`Self::builds`] counter can no longer prove "this namespace built
    /// no CSR", but an entry count scoped to the namespace can.
    pub fn namespace_entries(&self, namespace: &str) -> usize {
        self.inner
            .lock()
            .unwrap()
            .map
            .keys()
            .filter(|k| k.namespace.as_ref() == namespace)
            .count()
    }
}

fn shrink_map_if_sparse(map: &mut HashMap<AdjacencyKey, Resident>) {
    if map.capacity() > 64 && map.len().saturating_mul(2) < map.capacity() {
        map.shrink_to_fit();
    }
}

/// Build an [`EdgeAdjacency`] by scanning every SST belonging to
/// `(want_kind, edge_type)` in the manifest. Each SST is fetched through
/// the supplied `SstCache` (so the second build of the same body is a
/// `Arc::clone`). Per `(key_id, partner_id)`, last-LSN wins across SSTs.
///
/// Complexity: `O(total_edges · log total_edges)` (one sort of the decoded
/// rows). One-time per `(edge SST set, edge_type, direction)`.
pub async fn build_adjacency(
    snapshot_manifest: &LoadedManifest,
    store: &dyn object_store::ObjectStore,
    paths: &NamespacePaths,
    cache: Option<&SstCache>,
    edge_type: &str,
    direction: EdgeDirection,
) -> Result<EdgeAdjacency> {
    namidb_core::profile_scope!("adjacency::build_adjacency");
    let bodies = fetch_scope_bodies(
        snapshot_manifest,
        store,
        paths,
        cache,
        edge_type,
        direction,
        &HashSet::new(),
        true,
    )
    .await?;
    adjacency_from_bodies(
        edge_type.to_string(),
        direction,
        snapshot_manifest.manifest.version,
        None,
        bodies,
    )
}

/// Bodies of the edge SSTs of `(edge_type, direction)` in `manifest`, in
/// manifest scope order, leaving out the relative paths in `skip`.
#[allow(clippy::too_many_arguments)]
async fn fetch_scope_bodies(
    manifest: &LoadedManifest,
    store: &dyn object_store::ObjectStore,
    paths: &NamespacePaths,
    cache: Option<&SstCache>,
    edge_type: &str,
    direction: EdgeDirection,
    skip: &HashSet<&str>,
    admit_bodies: bool,
) -> Result<Vec<bytes::Bytes>> {
    let mut bodies = Vec::new();
    for idx in manifest
        .index
        .scope_descriptors(sst_kind(direction), edge_type)
    {
        let desc = &manifest.manifest.ssts[*idx];
        if skip.contains(desc.path.as_str()) {
            continue;
        }
        let absolute = format!("{}/{}", paths.namespace_prefix().as_ref(), desc.path);
        bodies.push(fetch_body(store, cache, &absolute, admit_bodies).await?);
    }
    Ok(bodies)
}

/// (key bytes, partner bytes, lsn, tombstone, source order) of one row
/// while a CSR is built.
type BuildRow = ([u8; 16], [u8; 16], u64, bool, u32);

/// Materialise a CSR from `base` (an already merged CSR, or none) plus the
/// rows of `bodies`. Per `(key, partner)` the highest LSN wins; on equal
/// LSNs the earlier source (the base, then bodies in order) wins, which is
/// the rule the per-key SST path applies.
fn adjacency_from_bodies(
    edge_type: String,
    direction: EdgeDirection,
    manifest_version: u64,
    base: Option<Arc<EdgeAdjacency>>,
    bodies: Vec<bytes::Bytes>,
) -> Result<EdgeAdjacency> {
    let mut rows: Vec<BuildRow> = Vec::new();
    for (order, body) in bodies.into_iter().enumerate() {
        let reader = EdgeSstReader::open(body)?;
        let scanned = reader.scan_all_edges()?;
        rows.reserve(scanned.len());
        for row in scanned {
            crate::background::pace();
            rows.push((
                row.key_id,
                row.partner_id,
                row.lsn,
                row.tombstone,
                order as u32 + 1,
            ));
        }
    }
    if let Some(base) = &base {
        rows.reserve(base.edge_count());
        rows.extend(base.rows().map(|(k, p, lsn, tomb)| (k, p, lsn, tomb, 0)));
    }
    // Byte order of (key, partner) is the on-disk order and NodeId order.
    // Within one pair: highest LSN first, then the earliest source.
    rows.sort_unstable_by(|a, b| {
        (a.0, a.1)
            .cmp(&(b.0, b.1))
            .then_with(|| b.2.cmp(&a.2))
            .then_with(|| a.4.cmp(&b.4))
    });
    rows.dedup_by(|later, first| later.0 == first.0 && later.1 == first.1);

    let mut keys: Vec<NodeId> = Vec::new();
    let mut offsets: Vec<u32> = vec![0];
    let mut partners: Vec<NodeId> = Vec::with_capacity(rows.len());
    let mut lsns: Vec<u64> = Vec::with_capacity(rows.len());
    let mut tombstones: Vec<bool> = Vec::with_capacity(rows.len());
    if rows.len() > u32::MAX as usize {
        return Err(Error::invariant("adjacency has more than u32::MAX edges"));
    }
    let mut cur_key_bytes: Option<[u8; 16]> = None;
    for (k_bytes, p_bytes, lsn, tomb, _) in rows {
        if cur_key_bytes != Some(k_bytes) {
            if cur_key_bytes.is_some() {
                offsets.push(partners.len() as u32);
            }
            keys.push(NodeId::from_uuid(Uuid::from_bytes(k_bytes)));
            cur_key_bytes = Some(k_bytes);
        }
        partners.push(NodeId::from_uuid(Uuid::from_bytes(p_bytes)));
        lsns.push(lsn);
        tombstones.push(tomb);
    }
    // Sentinel (an empty CSR keeps the single leading zero).
    if !keys.is_empty() {
        offsets.push(partners.len() as u32);
    }
    debug_assert_eq!(offsets.len(), keys.len() + 1);
    keys.shrink_to_fit();
    offsets.shrink_to_fit();

    Ok(EdgeAdjacency {
        edge_type,
        direction,
        manifest_version,
        keys,
        offsets,
        partners,
        lsns,
        tombstones,
    })
}

/// Cache-aware byte fetch. Mirrors `Snapshot::fetch_bytes` but takes the
/// cache by reference so callers don't need to clone it.
async fn fetch_body(
    store: &dyn object_store::ObjectStore,
    cache: Option<&SstCache>,
    absolute: &str,
    admit: bool,
) -> Result<bytes::Bytes> {
    use object_store::ObjectStoreExt;
    if let Some(c) = cache {
        if let Some(hit) = c.get(absolute) {
            return Ok(hit);
        }
    }
    let path = object_store::path::Path::from(absolute);
    let res = store.get(&path).await.map_err(Error::from)?;
    let body = res.bytes().await.map_err(Error::from)?;
    if admit {
        if let Some(c) = cache {
            c.insert(absolute.to_string(), body.clone());
        }
    }
    Ok(body)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn nid(byte: u8) -> NodeId {
        // Deterministic UUID with `byte` in the most significant slot, so
        // `NodeId::Ord` reflects the byte ordering for test predictability.
        let mut b = [0u8; 16];
        b[0] = byte;
        NodeId::from_uuid(Uuid::from_bytes(b))
    }

    fn build_adj_manual(
        edge_type: &str,
        direction: EdgeDirection,
        manifest_version: u64,
        rows: &[(NodeId, NodeId, u64, bool)],
    ) -> EdgeAdjacency {
        // Manually emulate the build process: sort rows, last-LSN wins,
        // materialise into the parallel arrays.
        use std::collections::BTreeMap;
        let mut per_partner: BTreeMap<(NodeId, NodeId), (u64, bool)> = BTreeMap::new();
        for (k, p, lsn, tomb) in rows {
            let entry = per_partner.entry((*k, *p));
            entry
                .and_modify(|(l, t)| {
                    if *lsn > *l {
                        *l = *lsn;
                        *t = *tomb;
                    }
                })
                .or_insert((*lsn, *tomb));
        }
        let mut keys = Vec::new();
        let mut offsets = vec![0];
        let mut partners = Vec::new();
        let mut lsns = Vec::new();
        let mut tombs = Vec::new();
        let mut cur = None;
        for ((k, p), (lsn, tomb)) in per_partner {
            if cur != Some(k) {
                if cur.is_some() {
                    offsets.push(partners.len() as u32);
                }
                keys.push(k);
                cur = Some(k);
            }
            partners.push(p);
            lsns.push(lsn);
            tombs.push(tomb);
        }
        offsets.push(partners.len() as u32);
        EdgeAdjacency {
            edge_type: edge_type.to_string(),
            direction,
            manifest_version,
            keys,
            offsets,
            partners,
            lsns,
            tombstones: tombs,
        }
    }

    #[test]
    fn empty_adjacency_returns_no_edges() {
        let adj = EdgeAdjacency::empty("KNOWS".to_string(), EdgeDirection::Forward, 1);
        assert_eq!(adj.key_count(), 0);
        assert_eq!(adj.edge_count(), 0);
        assert!(adj.lookup(nid(1)).is_none());
    }

    #[test]
    fn lookup_returns_partner_slices() {
        // src=1 → dst=2, dst=3; src=2 → dst=3
        let adj = build_adj_manual(
            "KNOWS",
            EdgeDirection::Forward,
            1,
            &[
                (nid(1), nid(2), 10, false),
                (nid(1), nid(3), 11, false),
                (nid(2), nid(3), 12, false),
            ],
        );
        assert_eq!(adj.key_count(), 2);
        assert_eq!(adj.edge_count(), 3);

        let slice1 = adj.lookup(nid(1)).expect("src=1 present");
        assert_eq!(slice1.partners, &[nid(2), nid(3)]);
        assert_eq!(slice1.lsns, &[10, 11]);
        assert_eq!(slice1.tombstones, &[false, false]);

        let slice2 = adj.lookup(nid(2)).expect("src=2 present");
        assert_eq!(slice2.partners, &[nid(3)]);
        assert_eq!(slice2.lsns, &[12]);

        assert!(adj.lookup(nid(99)).is_none());
    }

    #[test]
    fn build_manual_picks_last_lsn() {
        // Two rows for (1, 2): lsn=10 (tomb=false), lsn=20 (tomb=true).
        // The lsn=20 must win.
        let adj = build_adj_manual(
            "KNOWS",
            EdgeDirection::Forward,
            1,
            &[(nid(1), nid(2), 10, false), (nid(1), nid(2), 20, true)],
        );
        let slice = adj.lookup(nid(1)).unwrap();
        assert_eq!(slice.partners, &[nid(2)]);
        assert_eq!(slice.lsns, &[20]);
        assert_eq!(slice.tombstones, &[true]);
    }

    #[tokio::test]
    async fn cache_returns_same_arc_on_hit() {
        let cache = AdjacencyCache::new(1024 * 1024);
        let key = AdjacencyKey::new("tenants/acme", 1, "KNOWS", EdgeDirection::Forward);
        let key2 = key.clone();
        let built = cache
            .get_or_build(key, || async {
                Ok(EdgeAdjacency::empty(
                    "KNOWS".to_string(),
                    EdgeDirection::Forward,
                    1,
                ))
            })
            .await
            .unwrap();

        // Second resolve must reuse the same `Arc` (the closure should
        // never be invoked here; if it were, it would panic via the
        // assertion below).
        let again = cache
            .get_or_build(key2, || async {
                panic!("build closure must not be invoked on cache hit");
            })
            .await
            .unwrap();

        assert!(Arc::ptr_eq(&built, &again));
        assert_eq!(cache.hits(), 1);
        assert_eq!(cache.builds(), 1);
        assert_eq!(cache.entries(), 1);
    }

    #[tokio::test]
    async fn oversized_adjacency_is_served_but_never_retained() {
        let cache = AdjacencyCache::new(4 * 1024);
        let key = AdjacencyKey::new("tenants/acme", 1, "KNOWS", EdgeDirection::Forward);
        let built = cache
            .get_or_build(key.clone(), || async {
                let mut adjacency = EdgeAdjacency::empty("KNOWS".into(), EdgeDirection::Forward, 1);
                adjacency.partners = vec![nid(2); 1024];
                adjacency.lsns = vec![1; 1024];
                adjacency.tombstones = vec![false; 1024];
                Ok(adjacency)
            })
            .await
            .unwrap();

        assert_eq!(built.edge_count(), 1024);
        assert_eq!(cache.entries(), 0);
        assert_eq!(cache.used_bytes(), 0);
        assert!(cache.get(&key).is_none());
    }

    #[tokio::test]
    async fn zero_capacity_disables_adjacency_retention() {
        let cache = AdjacencyCache::new(0);
        let key = AdjacencyKey::new("tenants/acme", 1, "KNOWS", EdgeDirection::Forward);
        cache
            .get_or_build(key.clone(), || async {
                Ok(EdgeAdjacency::empty(
                    "KNOWS".into(),
                    EdgeDirection::Forward,
                    1,
                ))
            })
            .await
            .unwrap();
        assert_eq!(cache.capacity_bytes(), 0);
        assert_eq!(cache.entries(), 0);
        assert!(cache.get(&key).is_none());
    }

    #[tokio::test]
    async fn cache_evicts_oldest_when_over_budget() {
        // Size from the exact conservative weight: two padded entries fit, so
        // subsequent versions must evict rather than fail individual
        // admission.
        let sample_key = AdjacencyKey::new("tenants/acme", 1, "KNOWS", EdgeDirection::Forward);
        let mut sample = EdgeAdjacency::empty("KNOWS".to_string(), EdgeDirection::Forward, 1);
        sample.tombstones = vec![false; 64];
        let cache =
            AdjacencyCache::new(adjacency_entry_weight(&sample_key, &sample).saturating_mul(2));
        for v in 1..=10u64 {
            cache
                .get_or_build(
                    AdjacencyKey::new("tenants/acme", v, "KNOWS", EdgeDirection::Forward),
                    || async move {
                        let mut adj =
                            EdgeAdjacency::empty("KNOWS".to_string(), EdgeDirection::Forward, v);
                        // Inflate beyond 64 B overhead so the budget bites.
                        adj.tombstones = vec![false; 64];
                        Ok(adj)
                    },
                )
                .await
                .unwrap();
        }
        assert!(
            cache.evictions() > 0,
            "expected at least one eviction, got {}",
            cache.evictions()
        );
        // The most recently inserted entry is still present (LRU).
        let hit = cache.get(&AdjacencyKey::new(
            "tenants/acme",
            10,
            "KNOWS",
            EdgeDirection::Forward,
        ));
        assert!(hit.is_some(), "newest entry must survive");
    }

    #[tokio::test]
    async fn same_triple_different_namespace_is_a_distinct_slot() {
        // Two tenants at the same manifest version with the same
        // (edge_type, direction) must resolve to their OWN CSR — the
        // shared cache must never hand tenant A's topology to tenant B.
        let cache = AdjacencyCache::new(1024 * 1024);
        let build = |ns: &'static str, partner: u8| {
            let key = AdjacencyKey::new(ns, 2, "KNOWS", EdgeDirection::Forward);
            let adj = build_adj_manual(
                "KNOWS",
                EdgeDirection::Forward,
                2,
                &[(nid(1), nid(partner), 10, false)],
            );
            (key, adj)
        };
        let (ka, adj_a) = build("tenants/a", 2);
        let (kb, adj_b) = build("tenants/b", 3);
        cache
            .get_or_build(ka.clone(), || async { Ok(adj_a) })
            .await
            .unwrap();
        cache
            .get_or_build(kb.clone(), || async { Ok(adj_b) })
            .await
            .unwrap();

        let got_a = cache.get(&ka).expect("a hit");
        let got_b = cache.get(&kb).expect("b hit");
        assert_eq!(got_a.lookup(nid(1)).unwrap().partners, &[nid(2)]);
        assert_eq!(got_b.lookup(nid(1)).unwrap().partners, &[nid(3)]);
    }

    #[tokio::test]
    async fn prune_namespace_removes_only_that_namespace() {
        let cache = AdjacencyCache::new(1024 * 1024);
        for (ns, v) in [("tenants/a", 1u64), ("tenants/a", 2), ("tenants/b", 1)] {
            cache
                .get_or_build(
                    AdjacencyKey::new(ns, v, "KNOWS", EdgeDirection::Forward),
                    || async move {
                        Ok(EdgeAdjacency::empty(
                            "KNOWS".to_string(),
                            EdgeDirection::Forward,
                            v,
                        ))
                    },
                )
                .await
                .unwrap();
        }
        assert_eq!(cache.namespace_entries("tenants/a"), 2);
        assert_eq!(cache.namespace_entries("tenants/b"), 1);
        let used_before = cache.used_bytes();

        cache.prune_namespace("tenants/a");
        assert_eq!(cache.namespace_entries("tenants/a"), 0);
        assert_eq!(cache.namespace_entries("tenants/b"), 1);
        assert!(
            cache.used_bytes() < used_before,
            "pruning must release budget bytes"
        );
    }

    #[tokio::test]
    async fn clear_releases_entries_and_accounting_but_cache_remains_usable() {
        let cache = AdjacencyCache::new(1024 * 1024);
        let key = AdjacencyKey::new("tenants/acme", 1, "KNOWS", EdgeDirection::Forward);
        cache
            .get_or_build(key.clone(), || async {
                Ok(build_adj_manual(
                    "KNOWS",
                    EdgeDirection::Forward,
                    1,
                    &[(nid(1), nid(2), 1, false)],
                ))
            })
            .await
            .unwrap();
        assert_eq!(cache.entries(), 1);
        assert!(cache.used_bytes() > 0);
        assert!(cache.inner.lock().unwrap().map.capacity() > 0);

        cache.clear();
        assert_eq!(cache.entries(), 0);
        assert_eq!(cache.used_bytes(), 0);
        assert_eq!(
            cache.inner.lock().unwrap().map.capacity(),
            0,
            "clear must release the HashMap bucket allocation"
        );

        cache
            .get_or_build(key, || async {
                Ok(EdgeAdjacency::empty(
                    "KNOWS".into(),
                    EdgeDirection::Forward,
                    1,
                ))
            })
            .await
            .unwrap();
        assert_eq!(cache.entries(), 1);
        assert!(cache.used_bytes() > 0);
    }

    #[tokio::test]
    async fn eviction_releases_the_cache_arc_while_an_external_pin_survives() {
        let first_key = AdjacencyKey::new("tenants/pins", 1, "KNOWS", EdgeDirection::Forward);
        let first_value = EdgeAdjacency::empty("KNOWS".into(), EdgeDirection::Forward, 1);
        let capacity = adjacency_entry_weight(&first_key, &first_value);
        let cache = AdjacencyCache::new(capacity);

        let pinned = cache
            .get_or_build(first_key.clone(), || async { Ok(first_value) })
            .await
            .unwrap();
        assert_eq!(Arc::strong_count(&pinned), 2, "caller plus cache");

        cache
            .get_or_build(
                AdjacencyKey::new("tenants/pins", 2, "KNOWS", EdgeDirection::Forward),
                || async {
                    Ok(EdgeAdjacency::empty(
                        "KNOWS".into(),
                        EdgeDirection::Forward,
                        2,
                    ))
                },
            )
            .await
            .unwrap();

        assert!(cache.get(&first_key).is_none());
        assert_eq!(
            Arc::strong_count(&pinned),
            1,
            "eviction must release every cache-owned strong reference"
        );
        assert_eq!(pinned.manifest_version, 1);
        assert!(cache.used_bytes() <= cache.capacity_bytes());
    }

    #[tokio::test]
    async fn long_unique_namespaces_are_charged_and_counter_matches_residents() {
        let long_namespace = format!("tenants/{}", "n".repeat(4096));
        let short_key = AdjacencyKey::new("t", 1, "E", EdgeDirection::Forward);
        let long_key = AdjacencyKey::new(long_namespace.clone(), 1, "E", EdgeDirection::Forward);
        let sample = EdgeAdjacency::empty("E".into(), EdgeDirection::Forward, 1);
        assert!(
            adjacency_entry_weight(&long_key, &sample)
                >= adjacency_entry_weight(&short_key, &sample)
                    .saturating_add(long_namespace.len() - 1)
        );

        let per_entry = adjacency_entry_weight(&long_key, &sample);
        let cache = AdjacencyCache::new(per_entry.saturating_mul(3));
        for i in 0..64u64 {
            cache
                .get_or_build(
                    AdjacencyKey::new(
                        format!("tenants/{i}/{}", "x".repeat(4096)),
                        i,
                        "E",
                        EdgeDirection::Forward,
                    ),
                    || async move {
                        Ok(EdgeAdjacency::empty(
                            "E".into(),
                            EdgeDirection::Forward,
                            i,
                        ))
                    },
                )
                .await
                .unwrap();
        }

        let inner = cache.inner.lock().unwrap();
        let recomputed = inner.map.iter().fold(0usize, |total, (key, resident)| {
            total.saturating_add(adjacency_entry_weight(key, &resident.adjacency))
        });
        assert_eq!(inner.used_bytes, recomputed);
        assert!(inner.used_bytes <= cache.capacity_bytes());
        assert!(
            inner.map.len() <= 3,
            "unique namespace allocations must not escape the cache budget"
        );
    }

    #[tokio::test]
    async fn eviction_shrinks_hash_buckets_after_entry_shape_changes() {
        let sample_key = AdjacencyKey::new("t", 1, "E", EdgeDirection::Forward);
        let sample = EdgeAdjacency::empty("E".into(), EdgeDirection::Forward, 1);
        let small_weight = adjacency_entry_weight(&sample_key, &sample);
        let capacity = small_weight.saturating_mul(128);
        let cache = AdjacencyCache::new(capacity);
        for version in 0..128u64 {
            cache
                .get_or_build(
                    AdjacencyKey::new("t", version, "E", EdgeDirection::Forward),
                    || async move {
                        Ok(EdgeAdjacency::empty(
                            "E".into(),
                            EdgeDirection::Forward,
                            version,
                        ))
                    },
                )
                .await
                .unwrap();
        }
        assert!(cache.inner.lock().unwrap().map.capacity() > 64);

        let large_namespace = format!("tenants/{}", "x".repeat(capacity / 2));
        cache
            .get_or_build(
                AdjacencyKey::new(large_namespace, 10_000, "E", EdgeDirection::Forward),
                || async {
                    Ok(EdgeAdjacency::empty(
                        "E".into(),
                        EdgeDirection::Forward,
                        10_000,
                    ))
                },
            )
            .await
            .unwrap();

        let inner = cache.inner.lock().unwrap();
        assert!(inner.used_bytes <= capacity);
        assert!(
            inner.map.capacity() <= inner.map.len().saturating_mul(2).max(64),
            "eviction must release the historical bucket high-water allocation"
        );
    }

    #[test]
    fn adjacency_enabled_reads_env_var() {
        // Snapshot the var; serial within test so we don't race other tests.
        let original = std::env::var("NAMIDB_ADJACENCY").ok();
        std::env::set_var("NAMIDB_ADJACENCY", "1");
        assert!(adjacency_enabled());
        std::env::set_var("NAMIDB_ADJACENCY", "0");
        assert!(!adjacency_enabled());
        std::env::set_var("NAMIDB_ADJACENCY", "true");
        assert!(adjacency_enabled());
        std::env::set_var("NAMIDB_ADJACENCY", "garbage");
        assert!(!adjacency_enabled());
        assert_eq!(adjacency_mode(), AdjacencyMode::Off);
        std::env::set_var("NAMIDB_ADJACENCY", "on");
        assert_eq!(adjacency_mode(), AdjacencyMode::Forced);
        std::env::remove_var("NAMIDB_ADJACENCY");
        assert!(adjacency_enabled(), "the CSR route is on by default (3.7)");
        assert_eq!(adjacency_mode(), AdjacencyMode::Default);
        // Restore.
        match original {
            Some(v) => std::env::set_var("NAMIDB_ADJACENCY", v),
            None => std::env::remove_var("NAMIDB_ADJACENCY"),
        }
    }
}
