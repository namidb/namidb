//! Cross-snapshot `NodeView` cache (RFC-019).
//!
//! Mirror of [`crate::adjacency::AdjacencyCache`] but for the node side.
//! Profile data (`NAMIDB_PROFILE_DUMP=1 NAMIDB_ADJACENCY=1`
//! on IC09) showed `Snapshot::lookup_node` was 99.4% of the wall-clock
//! while the existing per-snapshot cache only hit 9% of calls — the
//! intra-snapshot scope drops the answers after every query and the
//! bench (and any interactive workload) builds a fresh `Snapshot` per
//! query. Cross-snapshot sharing, keyed by `(namespace, logical node
//! generation, label, node_id)`, lets a warmup pay the SST walk once and
//! amortise it across every subsequent query while node data is unchanged. The
//! namespace component makes the process-wide shared instance
//! ([`shared_node_cache`]) safe across tenants.
//!
//! ## Negative caching
//!
//! `CachedNodeView` is `Option<NodeView>`. We **also cache `None`** —
//! a successful resolution to "absent / tombstoned" is still expensive
//! (it pays the same bloom probe + body walk + LSN merge). Caching it
//! is correct because the cache key includes the logical node generation:
//! node mutations advance it, while edge-only commits and physical flushes do
//! not invalidate otherwise exact node views.
//!
//! ## L1 + L2
//!
//! The full lookup path is three tiers:
//!
//! 1. **L1** — `Snapshot::node_cache` (per-snapshot `Mutex<HashMap>`),
//! introduced.
//! 2. **L2** — this cache (`Arc`-shared across snapshots).
//! 3. **L3** — `Snapshot::lookup_node_uncached` (the SST walk).
//!
//! On L3 hit we insert into both L1 and L2, weighing the view once for
//! both ([`WeighedView`]). An L2 hit is served from the L2 alone; before
//! 3.7 it was also copied into L1 (`NAMIDB_NODE_CACHE_L1_PROMOTE=1`).

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::atomic::{AtomicU64, AtomicU8, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock, RwLock};

use namidb_core::NodeId;

use crate::cache_budget::{legacy_budget_bytes, shared_cache_capacities};
use crate::read::NodeView;

/// Default budget for a [`NodeViewCache`]: 256 MiB. Override via
/// `NAMIDB_NODE_CACHE_BUDGET_MIB`.
pub const DEFAULT_NODE_CACHE_BUDGET_MIB: usize = 256;
/// Per-query L1 ceiling when no process-wide cache hit is available.
///
/// This is intentionally small: every concurrent snapshot owns one L1, while
/// the cross-snapshot L2 is already charged to `NAMIDB_CACHE_MAX_BYTES`.
pub const DEFAULT_SNAPSHOT_NODE_CACHE_MAX_BYTES: usize = 1024 * 1024;
pub const SNAPSHOT_NODE_CACHE_MAX_BYTES_ENV: &str = "NAMIDB_SNAPSHOT_NODE_CACHE_MAX_BYTES";

/// Read `NAMIDB_NODE_CACHE` and return `false` only for `"0"`. Anything
/// else (unset, `"1"`, garbage) returns `true`. Default flipped
/// — see [`crate::adjacency::adjacency_enabled`] for the rationale.
pub fn node_cache_enabled() -> bool {
    std::env::var("NAMIDB_NODE_CACHE")
        .map(|v| v != "0")
        .unwrap_or(true)
}

/// Environment switch for [`NodeViewCache::get_many_weighed`]'s shard
/// grouping; `0` / `off` / `false` probes key by key, as before 3.7.
pub const NODE_CACHE_GROUPED_PROBES_ENV: &str = "NAMIDB_NODE_CACHE_GROUPED_PROBES";

fn grouped_probes_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| !crate::background::env_flag_off(NODE_CACHE_GROUPED_PROBES_ENV))
}

/// Environment switch: `1` / `on` / `true` copies a view found in the
/// shared L2 into the snapshot's L1 as well, as before 3.7. By default an
/// L2 hit is served from the L2 alone: the copy cost a write lock, a map
/// insert and two reference-count updates per node, and the L2 serves the
/// next probe of the same view as well as the L1 would.
pub const NODE_CACHE_L1_PROMOTE_ENV: &str = "NAMIDB_NODE_CACHE_L1_PROMOTE";

/// Whether an L2 hit is also copied into the snapshot's L1
/// ([`NODE_CACHE_L1_PROMOTE_ENV`]).
pub fn l1_promotion_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        matches!(
            std::env::var(NODE_CACHE_L1_PROMOTE_ENV)
                .map(|value| value.trim().to_ascii_lowercase())
                .as_deref(),
            Ok("1" | "true" | "on" | "yes")
        )
    })
}

/// Read `NAMIDB_NODE_CACHE_BUDGET_MIB` or fall back to
/// [`DEFAULT_NODE_CACHE_BUDGET_MIB`].
pub fn node_cache_budget_bytes() -> usize {
    legacy_budget_bytes(
        "NAMIDB_NODE_CACHE_BUDGET_MIB",
        DEFAULT_NODE_CACHE_BUDGET_MIB,
    )
}

/// Exact-byte ceiling for one snapshot's short-lived L1 node-view cache.
///
/// The explicit environment value wins.  Otherwise the default is capped by
/// one sixty-fourth of the aggregate shared-cache budget, so selecting
/// `NAMIDB_CACHE_MAX_BYTES=0` also disables this retained L1.  A malformed
/// explicit value fails closed to zero instead of silently creating an
/// unbounded per-query cache.
pub fn snapshot_node_cache_max_bytes() -> usize {
    match std::env::var(SNAPSHOT_NODE_CACHE_MAX_BYTES_ENV) {
        Ok(value) => match value.trim().parse::<usize>() {
            Ok(bytes) => bytes,
            Err(error) => {
                tracing::warn!(
                    value,
                    %error,
                    "disabling snapshot node cache: \
                     NAMIDB_SNAPSHOT_NODE_CACHE_MAX_BYTES must be an exact byte count"
                );
                0
            }
        },
        Err(std::env::VarError::NotPresent) => DEFAULT_SNAPSHOT_NODE_CACHE_MAX_BYTES.min(
            crate::cache_budget::cache_max_bytes()
                .checked_div(64)
                .unwrap_or(0),
        ),
        Err(std::env::VarError::NotUnicode(_)) => {
            tracing::warn!(
                "disabling snapshot node cache: \
                 NAMIDB_SNAPSHOT_NODE_CACHE_MAX_BYTES is not valid UTF-8"
            );
            0
        }
    }
}

/// Process-wide shared [`NodeViewCache`]: one instance for every
/// [`crate::WriterSession`] the process opens. Its legacy
/// `NAMIDB_NODE_CACHE_BUDGET_MIB` ceiling is scaled under the process-wide
/// `NAMIDB_CACHE_MAX_BYTES` maximum.
/// Unlike the [`crate::cache::SstCache`] (whose keys are absolute paths and
/// therefore namespace-safe by construction), sharing this cache is only
/// sound because [`NodeCacheKey`] embeds the namespace prefix — the bare
/// `(logical_generation, label, node_id)` triple collides across tenants.
///
/// The enable flag and budget are read once, on first use. Returns `None`
/// when `NAMIDB_NODE_CACHE=0` or `NAMIDB_CACHE_MAX_BYTES=0` at first use.
/// Callers needing a private
/// instance inject one via
/// [`crate::ingest::WriterSession::open_with_caches`].
pub fn shared_node_cache() -> Option<Arc<NodeViewCache>> {
    static SHARED: OnceLock<Option<Arc<NodeViewCache>>> = OnceLock::new();
    SHARED
        .get_or_init(|| {
            // 3.8: a replica process serves node views from its followers'
            // private caches, which take this tier's share instead
            // (`follower::private_node_cache_share`).
            if crate::cache_budget::replica_process() {
                return None;
            }
            let capacity = shared_cache_capacities().node_view_capacity_bytes();
            (capacity > 0).then(|| Arc::new(NodeViewCache::new(capacity)))
        })
        .clone()
}

/// Env knob: `0` keeps a flushed-corpus-only snapshot
/// ([`crate::read::Snapshot::persisted_only`]) off the shared cache, the
/// 3.5.4 behaviour. Anything else (or unset) attaches it under a
/// [`PERSISTED_GENERATION_DOMAIN`] generation.
pub const PERSISTED_NODE_CACHE_ENV: &str = "NAMIDB_PERSISTED_NODE_CACHE";

/// Whether flushed-corpus-only snapshots share the cross-snapshot cache
/// ([`PERSISTED_NODE_CACHE_ENV`]).
pub fn persisted_node_cache_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        !matches!(
            std::env::var(PERSISTED_NODE_CACHE_ENV)
                .map(|value| value.trim().to_ascii_lowercase())
                .as_deref(),
            Ok("0" | "false" | "off" | "no")
        )
    })
}

/// Generations at or above this bit name an interned flushed-corpus
/// identity, never a writer's logical node generation (those are seeded
/// from the manifest version and advance by one per node commit, so they
/// stay far below 2^63). A flushed-only snapshot and a writer snapshot can
/// therefore never share a slot, even with equal low bits.
pub const PERSISTED_GENERATION_DOMAIN: u64 = 1 << 63;

/// Distinct flushed-corpus identities remembered at once. A forgotten one
/// gets a fresh number when it is seen again: its old slots only miss.
const PERSISTED_IDENTITIES: usize = 1024;

/// What the flushed node data of a namespace is: its node SSTs (sorted ids,
/// immutable objects) and a fingerprint of the schema and label dictionary
/// that decode them. Not the manifest version: a WAL group commit bumps the
/// version without touching any SST.
type PersistedIdentity = (Arc<str>, Vec<uuid::Uuid>, u64);

#[derive(Debug, Default)]
struct PersistedInterner {
    ids: HashMap<PersistedIdentity, u64>,
    order: std::collections::VecDeque<PersistedIdentity>,
    next: u64,
}

static PERSISTED_ATTACHED: AtomicU64 = AtomicU64::new(0);

/// Flushed-corpus-only snapshots attached to the shared cache so far.
pub fn persisted_snapshots_attached() -> u64 {
    PERSISTED_ATTACHED.load(Ordering::Relaxed)
}

/// The cache generation of a flushed-corpus identity: interned (an exact
/// map, so two identities never share a number), in
/// [`PERSISTED_GENERATION_DOMAIN`].
pub(crate) fn persisted_generation(
    namespace: &Arc<str>,
    mut node_ssts: Vec<uuid::Uuid>,
    fingerprint: u64,
) -> u64 {
    static INTERNER: OnceLock<Mutex<PersistedInterner>> = OnceLock::new();
    node_ssts.sort_unstable();
    let key: PersistedIdentity = (namespace.clone(), node_ssts, fingerprint);
    let mut interner = INTERNER
        .get_or_init(Default::default)
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    PERSISTED_ATTACHED.fetch_add(1, Ordering::Relaxed);
    if let Some(id) = interner.ids.get(&key) {
        return *id;
    }
    while interner.ids.len() >= PERSISTED_IDENTITIES {
        let Some(oldest) = interner.order.pop_front() else {
            break;
        };
        interner.ids.remove(&oldest);
    }
    interner.next += 1;
    let id = PERSISTED_GENERATION_DOMAIN | interner.next;
    interner.ids.insert(key.clone(), id);
    interner.order.push_back(key);
    id
}

/// Env knob for the eviction policy of every [`NodeViewCache`]: `fifo`
/// restores the pre-3.7 first-in-first-out order (no probation queue, hits
/// never extend a view's residency). Anything else, or unset, selects the
/// scan-resistant S3-FIFO policy described on [`NodeViewCache`].
pub const NODE_CACHE_EVICTION_ENV: &str = "NAMIDB_NODE_CACHE_EVICTION";

/// Env knob for the number of independently locked shards of the shared
/// cache (rounded down to a power of two, 1 to 256). Unset derives it from
/// the capacity: one shard per 4 MiB, at most 64, so a small cache (a
/// snapshot's L1, a test) stays one exact shard.
pub const NODE_CACHE_SHARDS_ENV: &str = "NAMIDB_NODE_CACHE_SHARDS";

const MIN_SHARD_BYTES: usize = 4 * 1024 * 1024;
const DEFAULT_MAX_SHARDS: usize = 64;
/// Hits a view can bank before main-queue eviction stops granting another
/// pass (the S3-FIFO frequency cap).
const MAX_FREQ: u8 = 3;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum EvictionPolicy {
    /// Small probation FIFO, main FIFO with reinsertion, ghost keys.
    S3Fifo,
    /// Insertion order, nothing else (the pre-3.7 behaviour).
    Fifo,
}

fn eviction_policy() -> EvictionPolicy {
    static POLICY: OnceLock<EvictionPolicy> = OnceLock::new();
    *POLICY.get_or_init(|| {
        match std::env::var(NODE_CACHE_EVICTION_ENV)
            .map(|value| value.trim().to_ascii_lowercase())
            .as_deref()
        {
            Ok("fifo") => EvictionPolicy::Fifo,
            _ => EvictionPolicy::S3Fifo,
        }
    })
}

fn shard_count_for(capacity_bytes: usize) -> usize {
    static OVERRIDE: OnceLock<Option<usize>> = OnceLock::new();
    let wanted = OVERRIDE
        .get_or_init(|| {
            std::env::var(NODE_CACHE_SHARDS_ENV)
                .ok()
                .and_then(|value| value.trim().parse::<usize>().ok())
                .map(|shards| shards.clamp(1, 256))
        })
        .unwrap_or_else(|| (capacity_bytes / MIN_SHARD_BYTES).clamp(1, DEFAULT_MAX_SHARDS));
    // Largest power of two not above `wanted`.
    1usize << (usize::BITS - 1 - wanted.max(1).leading_zeros())
}

/// Per-process random seed of the key hash: node ids are caller-supplied,
/// so the bucket a key lands in must not be predictable from outside.
fn hash_seed() -> u64 {
    static SEED: OnceLock<u64> = OnceLock::new();
    *SEED.get_or_init(|| {
        use std::hash::BuildHasher;
        std::collections::hash_map::RandomState::new().hash_one(0x6e61_6d69_6462_u64)
    })
}

#[inline]
fn folded_multiply(a: u64, b: u64) -> u64 {
    let full = (a as u128).wrapping_mul(b as u128);
    (full as u64) ^ ((full >> 64) as u64)
}

/// A small seeded multiply-fold hasher for the cache's fixed-width slot keys
/// (and the one-time hash of a key scope). The keys are three integers, so
/// SipHash's per-byte cost bought nothing here.
#[derive(Clone, Copy)]
struct SlotHasher {
    acc: u64,
    seed: u64,
}

impl std::hash::Hasher for SlotHasher {
    fn write(&mut self, bytes: &[u8]) {
        let (chunks, rest) = bytes.as_chunks::<8>();
        for chunk in chunks {
            self.write_u64(u64::from_le_bytes(*chunk));
        }
        let mut tail = [0u8; 8];
        tail[..rest.len()].copy_from_slice(rest);
        // The length in the top byte keeps "ab"+"c" and "a"+"bc" apart.
        self.write_u64(u64::from_le_bytes(tail) ^ ((bytes.len() as u64) << 56));
    }

    #[inline]
    fn write_u64(&mut self, value: u64) {
        self.acc = folded_multiply(self.acc ^ value, self.seed ^ 0x9e37_79b9_7f4a_7c15);
    }

    #[inline]
    fn finish(&self) -> u64 {
        folded_multiply(self.acc, 0x2d35_8dcc_aa6c_78a5)
    }
}

#[derive(Clone, Copy)]
struct SlotBuildHasher {
    seed: u64,
}

impl Default for SlotBuildHasher {
    fn default() -> Self {
        Self { seed: hash_seed() }
    }
}

impl std::hash::BuildHasher for SlotBuildHasher {
    type Hasher = SlotHasher;
    #[inline]
    fn build_hasher(&self) -> SlotHasher {
        SlotHasher {
            acc: self.seed,
            seed: self.seed,
        }
    }
}

struct ScopeInner {
    namespace: Arc<str>,
    label: Box<str>,
    /// Seeded hash of `(namespace, label)`, computed once.
    hash: u64,
}

/// The `(namespace, label)` part of a [`NodeCacheKey`], with its hash
/// computed once. A snapshot builds one per label it looks up
/// ([`NodeKeyScopes`]), so a probe hashes three integers instead of two
/// strings and builds its key without allocating.
///
/// Equality is exact: two scopes are equal only when their namespace and
/// label strings are, so the precomputed hash only ever narrows a search and
/// never decides a match. That keeps the shared cache's tenant isolation
/// independent of hash collisions.
#[derive(Clone)]
pub struct NodeKeyScope(Arc<ScopeInner>);

impl NodeKeyScope {
    pub fn new(namespace: impl Into<Arc<str>>, label: &str) -> Self {
        use std::hash::{BuildHasher, Hasher};
        let namespace = namespace.into();
        let mut hasher = SlotBuildHasher::default().build_hasher();
        hasher.write(namespace.as_bytes());
        hasher.write(label.as_bytes());
        let hash = hasher.finish();
        Self(Arc::new(ScopeInner {
            namespace,
            label: label.into(),
            hash,
        }))
    }

    pub fn namespace(&self) -> &str {
        &self.0.namespace
    }

    pub fn label(&self) -> &str {
        &self.0.label
    }

    #[inline]
    fn same(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
            || (self.0.hash == other.0.hash
                && self.0.label == other.0.label
                && self.0.namespace == other.0.namespace)
    }
}

impl std::fmt::Debug for NodeKeyScope {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("NodeKeyScope")
            .field("namespace", &self.namespace())
            .field("label", &self.label())
            .finish()
    }
}

/// The key scopes of one snapshot: one per label it looks nodes up under,
/// built on first use. The unlabelled scope (the batch paths' `""`) is built
/// up front.
pub struct NodeKeyScopes {
    namespace: Arc<str>,
    unlabelled: NodeKeyScope,
    labelled: std::sync::RwLock<Vec<NodeKeyScope>>,
}

/// Labels a snapshot remembers scopes for; any further label builds a
/// one-off scope per key (correct, only slower).
const SNAPSHOT_SCOPE_LABELS: usize = 64;

impl NodeKeyScopes {
    pub fn new(namespace: Arc<str>) -> Self {
        Self {
            unlabelled: NodeKeyScope::new(namespace.clone(), ""),
            namespace,
            labelled: std::sync::RwLock::new(Vec::new()),
        }
    }

    pub fn scope(&self, label: &str) -> NodeKeyScope {
        if label.is_empty() {
            return self.unlabelled.clone();
        }
        let read = |scopes: &[NodeKeyScope]| scopes.iter().find(|s| s.label() == label).cloned();
        if let Some(found) = read(&self.labelled.read().unwrap_or_else(|p| p.into_inner())) {
            return found;
        }
        let mut labelled = self.labelled.write().unwrap_or_else(|p| p.into_inner());
        if let Some(found) = read(&labelled) {
            return found;
        }
        let scope = NodeKeyScope::new(self.namespace.clone(), label);
        if labelled.len() < SNAPSHOT_SCOPE_LABELS {
            labelled.push(scope.clone());
        }
        scope
    }
}

impl std::fmt::Debug for NodeKeyScopes {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("NodeKeyScopes")
            .field("namespace", &self.namespace)
            .finish_non_exhaustive()
    }
}

/// Compound cache key: `(namespace, logical node generation, label,
/// node_id)`.
///
/// `namespace` is the object-store namespace prefix (`<root>/<ns>`, no
/// trailing slash — [`crate::paths::NamespacePaths::namespace_prefix`]).
/// It is part of the key because the cache is shared process-wide: two
/// tenants can hold the same `(logical_generation, label, node_id)` triple
/// with different data (generations count per namespace and node
/// ids are caller-supplied), so omitting it would serve one tenant's rows
/// to another. The namespace and label live in a shared [`NodeKeyScope`]
/// whose hash is computed once, so cloning or hashing a key costs no string
/// work.
#[derive(Clone)]
pub struct NodeCacheKey {
    scope: NodeKeyScope,
    /// Logical node-data generation. Edge-only manifest commits and physical
    /// flushes preserve it; a committed node mutation advances it. The public
    /// field name is retained for source compatibility with 2.0.x callers.
    pub manifest_version: u64,
    pub node_id: NodeId,
}

impl NodeCacheKey {
    pub fn new(
        namespace: impl Into<Arc<str>>,
        manifest_version: u64,
        label: impl AsRef<str>,
        node_id: NodeId,
    ) -> Self {
        Self::with_scope(
            NodeKeyScope::new(namespace, label.as_ref()),
            manifest_version,
            node_id,
        )
    }

    pub fn with_scope(scope: NodeKeyScope, manifest_version: u64, node_id: NodeId) -> Self {
        Self {
            scope,
            manifest_version,
            node_id,
        }
    }

    pub fn namespace(&self) -> &str {
        self.scope.namespace()
    }

    pub fn label(&self) -> &str {
        self.scope.label()
    }

    #[inline]
    fn slot(&self) -> SlotKey {
        SlotKey {
            scope: self.scope.0.hash,
            generation: self.manifest_version,
            id: *self.node_id.as_bytes(),
        }
    }
}

impl PartialEq for NodeCacheKey {
    fn eq(&self, other: &Self) -> bool {
        self.manifest_version == other.manifest_version
            && self.node_id == other.node_id
            && self.scope.same(&other.scope)
    }
}

impl Eq for NodeCacheKey {}

impl std::hash::Hash for NodeCacheKey {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        std::hash::Hash::hash(&self.slot(), state);
    }
}

impl std::fmt::Debug for NodeCacheKey {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("NodeCacheKey")
            .field("namespace", &self.namespace())
            .field("manifest_version", &self.manifest_version)
            .field("label", &self.label())
            .field("node_id", &self.node_id)
            .finish()
    }
}

/// Fixed-width map key: the scope's precomputed hash stands in for its two
/// strings, which the entry keeps and a probe compares exactly.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct SlotKey {
    scope: u64,
    generation: u64,
    id: [u8; 16],
}

impl std::hash::Hash for SlotKey {
    #[inline]
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        state.write_u64(self.scope);
        state.write_u64(self.generation);
        state.write_u64(u64::from_le_bytes(
            self.id[..8].try_into().expect("8 bytes"),
        ));
        state.write_u64(u64::from_le_bytes(
            self.id[8..].try_into().expect("8 bytes"),
        ));
    }
}

/// `None` ⇔ "absent / tombstoned at this manifest version". `Some(view)`
/// ⇔ "materialised NodeView".
pub type CachedNodeView = Option<NodeView>;

/// A cached view with the two sizes the read path needs of it, computed
/// once when the view first enters a cache and carried with it from then on:
/// its share of a cache's budget ([`approx_size`], before the key's part)
/// and the bytes a query's memory account is charged for keeping it
/// ([`NodeView::estimated_bytes`], `0` for a cached absence). A hit hands
/// both back, so neither an L2-to-L1 copy nor the caller's memory charge
/// walks the view's properties again.
#[derive(Clone, Debug)]
pub struct WeighedView {
    pub view: CachedNodeView,
    size: usize,
    retained: usize,
}

impl WeighedView {
    /// Weigh `view` (walks its labels and properties once).
    pub fn new(view: CachedNodeView) -> Self {
        let size = approx_size(&view);
        let retained = view.as_ref().map_or(0, NodeView::estimated_bytes);
        WeighedView {
            view,
            size,
            retained,
        }
    }

    /// [`NodeView::estimated_bytes`] of the view, `0` for an absence.
    pub fn retained_bytes(&self) -> usize {
        self.retained
    }
}

/// Counters of one shard, on its own cache lines so concurrent probes of
/// different shards never write the same line.
#[derive(Debug, Default)]
struct CacheStats {
    hits: AtomicU64,
    misses: AtomicU64,
    inserts: AtomicU64,
    evictions: AtomicU64,
}

struct Entry {
    scope: NodeKeyScope,
    view: CachedNodeView,
    /// 3.8 (Q10): the three sizes are kept in 32 bits (saturated; a view
    /// past 4 GiB is charged 4 GiB), so the map slot is 16 bytes smaller.
    weight: u32,
    /// [`WeighedView::size`] and [`WeighedView::retained`] of `view`, kept
    /// so a hit hands them back without weighing the view again.
    size: u32,
    retained: u32,
    /// Hits since insertion or since the last eviction pass, capped at
    /// [`MAX_FREQ`]. Atomic so a hit only needs the shard's read lock.
    freq: AtomicU8,
    /// Insertion sequence: tells a live queue slot from a stale one.
    seq: u64,
    /// In the main queue (else in the small probation queue).
    main: bool,
    /// Idle epoch of the last insert or hit (3.8, see
    /// [`crate::cache_governor::idle_epoch`]).
    touched: AtomicU8,
}

/// One shard: the map, its two eviction queues, the ghost keys and the byte
/// accounting, under one lock.
///
/// Queues hold `(slot, seq)` pairs and are cleaned lazily: an entry removed
/// or replaced leaves its old pair behind, which eviction skips because the
/// sequence no longer matches, and which [`ShardState::compact_queues`]
/// drops once stale pairs outnumber live ones.
struct ShardState {
    map: HashMap<SlotKey, Entry, SlotBuildHasher>,
    small: VecDeque<(SlotKey, u64)>,
    main: VecDeque<(SlotKey, u64)>,
    /// Hashes of keys evicted from the probation queue without a hit. A miss
    /// that finds its key here was evicted too early and goes straight to the
    /// main queue.
    ghost: VecDeque<u64>,
    ghost_set: HashSet<u64, SlotBuildHasher>,
    small_bytes: usize,
    main_bytes: usize,
    capacity_bytes: usize,
    next_seq: u64,
}

#[repr(align(128))]
struct Shard {
    state: RwLock<ShardState>,
    stats: CacheStats,
}

impl ShardState {
    fn new(capacity_bytes: usize) -> Self {
        Self {
            map: HashMap::with_hasher(SlotBuildHasher::default()),
            small: VecDeque::new(),
            main: VecDeque::new(),
            ghost: VecDeque::new(),
            ghost_set: HashSet::with_hasher(SlotBuildHasher::default()),
            small_bytes: 0,
            main_bytes: 0,
            capacity_bytes,
            next_seq: 0,
        }
    }

    fn used_bytes(&self) -> usize {
        self.small_bytes.saturating_add(self.main_bytes)
    }

    /// The probation queue's share: a tenth of the shard.
    fn small_capacity(&self) -> usize {
        self.capacity_bytes / 10
    }

    fn remove(&mut self, slot: &SlotKey) -> Option<Entry> {
        let entry = self.map.remove(slot)?;
        if entry.main {
            self.main_bytes = self.main_bytes.saturating_sub(entry.weight as usize);
        } else {
            self.small_bytes = self.small_bytes.saturating_sub(entry.weight as usize);
        }
        Some(entry)
    }

    fn push(
        &mut self,
        slot: SlotKey,
        scope: NodeKeyScope,
        weighed: WeighedView,
        weight: usize,
        main: bool,
    ) {
        let seq = self.next_seq;
        self.next_seq += 1;
        // The entry keeps the weight in 32 bits; account what it keeps, so
        // a removal subtracts exactly what this insert added.
        let weight = saturate_u32(weight);
        if main {
            self.main.push_back((slot, seq));
            self.main_bytes = self.main_bytes.saturating_add(weight as usize);
        } else {
            self.small.push_back((slot, seq));
            self.small_bytes = self.small_bytes.saturating_add(weight as usize);
        }
        self.map.insert(
            slot,
            Entry {
                scope,
                view: weighed.view,
                weight,
                size: saturate_u32(weighed.size),
                retained: saturate_u32(weighed.retained),
                freq: AtomicU8::new(0),
                seq,
                main,
                touched: AtomicU8::new(crate::cache_governor::idle_epoch()),
            },
        );
        self.compact_queues(false);
    }

    fn remember_ghost(&mut self, slot: &SlotKey) {
        use std::hash::BuildHasher;
        let hash = self.map.hasher().hash_one(slot);
        if self.ghost_set.insert(hash) {
            self.ghost.push_back(hash);
        }
        let limit = self.map.len().max(64);
        while self.ghost.len() > limit {
            if let Some(old) = self.ghost.pop_front() {
                self.ghost_set.remove(&old);
            }
        }
    }

    fn take_ghost(&mut self, slot: &SlotKey) -> bool {
        use std::hash::BuildHasher;
        let hash = self.map.hasher().hash_one(slot);
        self.ghost_set.remove(&hash)
    }

    /// Evict one entry (S3-FIFO): from the probation queue while it holds
    /// more than its share, else from the main queue. A probation entry hit
    /// since it arrived is promoted to the main queue instead of evicted; a
    /// main entry with banked hits spends one and goes round again. Returns
    /// `false` when nothing is left to evict.
    fn evict_one(&mut self, policy: EvictionPolicy, stats: &CacheStats) -> bool {
        loop {
            let from_small = self.small_bytes > 0
                && (self.small_bytes > self.small_capacity() || self.main_bytes == 0);
            if from_small {
                let Some((slot, seq)) = self.small.pop_front() else {
                    return false;
                };
                let Some(entry) = self.map.get_mut(&slot) else {
                    continue;
                };
                if entry.seq != seq || entry.main {
                    continue;
                }
                if policy == EvictionPolicy::S3Fifo && *entry.freq.get_mut() > 0 {
                    *entry.freq.get_mut() = 0;
                    entry.main = true;
                    let weight = entry.weight as usize;
                    self.small_bytes = self.small_bytes.saturating_sub(weight);
                    self.main_bytes = self.main_bytes.saturating_add(weight);
                    self.main.push_back((slot, seq));
                    continue;
                }
                self.remove(&slot);
                if policy == EvictionPolicy::S3Fifo {
                    self.remember_ghost(&slot);
                }
                stats.evictions.fetch_add(1, Ordering::Relaxed);
                return true;
            }
            let Some((slot, seq)) = self.main.pop_front() else {
                return false;
            };
            let Some(entry) = self.map.get_mut(&slot) else {
                continue;
            };
            if entry.seq != seq || !entry.main {
                continue;
            }
            let freq = entry.freq.get_mut();
            if policy == EvictionPolicy::S3Fifo && *freq > 0 {
                *freq -= 1;
                self.main.push_back((slot, seq));
                continue;
            }
            self.remove(&slot);
            stats.evictions.fetch_add(1, Ordering::Relaxed);
            return true;
        }
    }

    /// Drop stale queue pairs once they outnumber live entries (or always,
    /// with `force`). Amortised O(1) per insert.
    fn compact_queues(&mut self, force: bool) {
        let queued = self.small.len().saturating_add(self.main.len());
        if !force && queued <= self.map.len().saturating_mul(2).saturating_add(1024) {
            return;
        }
        let map = &self.map;
        let live = |main: bool| {
            move |(slot, seq): &(SlotKey, u64)| {
                map.get(slot)
                    .is_some_and(|entry| entry.seq == *seq && entry.main == main)
            }
        };
        self.small.retain(live(false));
        self.main.retain(live(true));
        if force {
            self.small.shrink_to_fit();
            self.main.shrink_to_fit();
        }
    }

    fn shrink_if_sparse(&mut self) {
        if self.map.capacity() > 64 && self.map.len().saturating_mul(2) < self.map.capacity() {
            self.map.shrink_to_fit();
        }
    }
}

/// Process-wide cross-snapshot NodeView cache.
///
/// ## Eviction (S3-FIFO)
///
/// A new view enters a small probation queue (a tenth of the bytes). When
/// the cache is full, probation entries that were not hit again are evicted
/// first and their keys remembered as ghosts; those that were hit move to
/// the main queue. A miss whose key is a ghost goes straight to the main
/// queue. The main queue evicts in insertion order but gives an entry one
/// more pass per hit it banked (up to three). A query that touches more
/// views than fit therefore churns the probation queue instead of flushing
/// the views other queries keep reusing, and a working set larger than the
/// cache keeps the part that fits instead of missing on every view, as a
/// plain first-in-first-out order does. `NAMIDB_NODE_CACHE_EVICTION=fifo`
/// restores that order.
///
/// ## Concurrency
///
/// The cache is split into independently locked shards (by key hash; one
/// per 4 MiB of capacity, at most 64, `NAMIDB_NODE_CACHE_SHARDS` to
/// override). A hit takes its shard's read lock and bumps an atomic
/// frequency, so concurrent hits never serialise; only inserts take the
/// write lock. Each shard owns an equal part of the byte capacity, and its
/// counters sit on their own cache lines.
pub struct NodeViewCache {
    shards: Box<[Shard]>,
    shard_mask: u64,
    /// Byte ceiling now (3.8: the elastic cache budget moves it, see
    /// [`Self::set_capacity`]).
    capacity_bytes: AtomicUsize,
    policy: EvictionPolicy,
    hasher: SlotBuildHasher,
    /// Highest generation per `(namespace, flushed-corpus domain)` seen by
    /// the last [`Self::sweep_dead_generations`] (3.8).
    generation_heads: Mutex<HashMap<(Arc<str>, bool), u64>>,
}

impl std::fmt::Debug for NodeViewCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("NodeViewCache")
            .field("entries", &self.entries())
            .field("used_bytes", &self.used_bytes())
            .field("capacity_bytes", &self.capacity_bytes())
            .field("shards", &self.shards.len())
            .field("policy", &self.policy)
            .field("hits", &self.hits())
            .field("misses", &self.misses())
            .field("inserts", &self.inserts())
            .field("evictions", &self.evictions())
            .finish()
    }
}

impl NodeViewCache {
    pub fn new(capacity_bytes: usize) -> Self {
        Self::with_policy(capacity_bytes, eviction_policy())
    }

    fn with_policy(capacity_bytes: usize, policy: EvictionPolicy) -> Self {
        let count = shard_count_for(capacity_bytes);
        let base = capacity_bytes / count;
        let extra = capacity_bytes % count;
        let shards = (0..count)
            .map(|index| Shard {
                state: RwLock::new(ShardState::new(base + usize::from(index < extra))),
                stats: CacheStats::default(),
            })
            .collect::<Vec<_>>()
            .into_boxed_slice();
        Self {
            shards,
            shard_mask: count as u64 - 1,
            capacity_bytes: AtomicUsize::new(capacity_bytes),
            policy,
            hasher: SlotBuildHasher::default(),
            generation_heads: Mutex::new(HashMap::new()),
        }
    }

    #[inline]
    fn shard(&self, slot: &SlotKey) -> &Shard {
        use std::hash::BuildHasher;
        // Bits well away from both ends: hashbrown takes its bucket index
        // from the low bits and its tag from the top seven.
        let hash = self.hasher.hash_one(slot);
        &self.shards[((hash >> 40) & self.shard_mask) as usize]
    }

    fn read(shard: &Shard) -> std::sync::RwLockReadGuard<'_, ShardState> {
        shard
            .state
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    fn write(shard: &Shard) -> std::sync::RwLockWriteGuard<'_, ShardState> {
        shard
            .state
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    pub fn capacity_bytes(&self) -> usize {
        self.capacity_bytes.load(Ordering::Relaxed)
    }

    /// Move the byte ceiling to `capacity_bytes` (3.8, the elastic cache
    /// budget): each shard gets its equal part and evicts down to it by
    /// the cache's policy at once. The shard count stays the one chosen at
    /// construction. Returns the bytes evicted.
    pub fn set_capacity(&self, capacity_bytes: usize) -> usize {
        let count = self.shards.len();
        let base = capacity_bytes / count;
        let extra = capacity_bytes % count;
        self.capacity_bytes.store(capacity_bytes, Ordering::Relaxed);
        let mut evicted = 0usize;
        for (index, shard) in self.shards.iter().enumerate() {
            let capacity = base + usize::from(index < extra);
            let mut state = Self::write(shard);
            state.capacity_bytes = capacity;
            let before = state.used_bytes();
            while state.used_bytes() > capacity {
                if !state.evict_one(self.policy, &shard.stats) {
                    break;
                }
            }
            evicted = evicted.saturating_add(before.saturating_sub(state.used_bytes()));
            state.shrink_if_sparse();
        }
        evicted
    }

    /// Evict about `bytes` by the cache's policy and keep the ceiling
    /// (3.8, partial reclaim under memory pressure). Returns the bytes
    /// evicted.
    pub fn shed(&self, bytes: usize) -> usize {
        let count = self.shards.len();
        let share = bytes.div_ceil(count);
        let mut evicted = 0usize;
        for shard in self.shards.iter() {
            let mut state = Self::write(shard);
            let before = state.used_bytes();
            let keep = before.saturating_sub(share);
            while state.used_bytes() > keep {
                if !state.evict_one(self.policy, &shard.stats) {
                    break;
                }
            }
            evicted = evicted.saturating_add(before.saturating_sub(state.used_bytes()));
            state.compact_queues(false);
            state.shrink_if_sparse();
        }
        evicted
    }

    /// Evict the views no statement read or inserted for at least
    /// [`crate::cache_governor::IDLE_AGE_SWEEPS`] idle sweeps (3.8, idle
    /// ageing), oldest queue position first, while the cache holds more
    /// than `floor_bytes`. Returns `(entries, bytes)` evicted.
    pub fn evict_idle(&self, floor_bytes: usize) -> (usize, usize) {
        let floor = floor_bytes / self.shards.len();
        let now = crate::cache_governor::idle_epoch();
        let (mut entries, mut bytes) = (0usize, 0usize);
        for shard in self.shards.iter() {
            let mut state = Self::write(shard);
            if state.used_bytes() <= floor {
                continue;
            }
            let state = &mut *state;
            let map = &state.map;
            let idle: Vec<SlotKey> = state
                .small
                .iter()
                .chain(state.main.iter())
                .filter(|(slot, seq)| {
                    map.get(slot).is_some_and(|entry| {
                        entry.seq == *seq
                            && crate::cache_governor::is_idle(
                                now,
                                entry.touched.load(Ordering::Relaxed),
                            )
                    })
                })
                .map(|(slot, _)| *slot)
                .collect();
            for slot in idle {
                if state.used_bytes() <= floor {
                    break;
                }
                if let Some(entry) = state.remove(&slot) {
                    entries += 1;
                    bytes = bytes.saturating_add(entry.weight as usize);
                }
            }
            state.compact_queues(false);
            state.shrink_if_sparse();
        }
        (entries, bytes)
    }

    /// Drop the views of superseded node-data generations (3.8). A view's
    /// key carries the logical node generation of the snapshot that read
    /// it, and a node commit moves every later snapshot of the namespace to
    /// a higher one, so after a write the older views can only serve
    /// snapshots that were already open. Each sweep removes the views
    /// whose generation is below the highest generation the previous sweep
    /// saw for the same namespace (writer and flushed-corpus generations
    /// separately): a snapshot of the older generation that is still open
    /// one sweep interval later only re-reads those views. Returns
    /// `(entries, bytes)` removed.
    pub fn sweep_dead_generations(&self) -> (usize, usize) {
        let previous = std::mem::take(
            &mut *self
                .generation_heads
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner),
        );
        let mut names: HashMap<Arc<str>, usize> = HashMap::new();
        let mut by_name: Vec<Arc<str>> = Vec::new();
        let mut limits: Vec<[Option<u64>; 2]> = Vec::new();
        let mut heads: HashMap<(usize, bool), u64> = HashMap::new();
        let (mut entries, mut bytes) = (0usize, 0usize);
        for shard in self.shards.iter() {
            let mut state = Self::write(shard);
            let state = &mut *state;
            // Scope pointers are stable only while this shard's entries
            // keep them alive, so the pointer memo is per shard.
            let mut by_scope: HashMap<usize, usize> = HashMap::new();
            let (mut freed_small, mut freed_main) = (0usize, 0usize);
            state.map.retain(|slot, entry| {
                let pointer = Arc::as_ptr(&entry.scope.0) as usize;
                let index = *by_scope.entry(pointer).or_insert_with(|| {
                    let name = entry.scope.0.namespace.clone();
                    *names.entry(name.clone()).or_insert_with(|| {
                        by_name.push(name.clone());
                        limits.push([
                            previous.get(&(name.clone(), false)).copied(),
                            previous.get(&(name, true)).copied(),
                        ]);
                        by_name.len() - 1
                    })
                });
                let persisted = slot.generation & PERSISTED_GENERATION_DOMAIN != 0;
                let head = heads.entry((index, persisted)).or_insert(slot.generation);
                *head = (*head).max(slot.generation);
                let dead = limits[index][usize::from(persisted)]
                    .is_some_and(|limit| slot.generation < limit);
                if dead {
                    if entry.main {
                        freed_main = freed_main.saturating_add(entry.weight as usize);
                    } else {
                        freed_small = freed_small.saturating_add(entry.weight as usize);
                    }
                    entries += 1;
                    bytes = bytes.saturating_add(entry.weight as usize);
                }
                !dead
            });
            state.small_bytes = state.small_bytes.saturating_sub(freed_small);
            state.main_bytes = state.main_bytes.saturating_sub(freed_main);
            if freed_small > 0 || freed_main > 0 {
                state.compact_queues(false);
                state.shrink_if_sparse();
            }
        }
        let mut kept = self
            .generation_heads
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        for ((index, persisted), head) in heads {
            kept.insert((by_name[index].clone(), persisted), head);
        }
        (entries, bytes)
    }

    pub fn used_bytes(&self) -> usize {
        // Resident/cache-owned bytes only. `get` returns an owned NodeView
        // clone whose request lifetime is deliberately outside cache
        // residency, matching `shared_cache_usage_bytes`.
        self.shards
            .iter()
            .map(|shard| Self::read(shard).used_bytes())
            .fold(0usize, usize::saturating_add)
    }

    pub fn entries(&self) -> usize {
        self.shards
            .iter()
            .map(|shard| Self::read(shard).map.len())
            .sum()
    }

    fn stat(&self, counter: impl Fn(&CacheStats) -> &AtomicU64) -> u64 {
        self.shards
            .iter()
            .map(|shard| counter(&shard.stats).load(Ordering::Relaxed))
            .fold(0u64, u64::saturating_add)
    }

    pub fn hits(&self) -> u64 {
        self.stat(|stats| &stats.hits)
    }
    pub fn misses(&self) -> u64 {
        self.stat(|stats| &stats.misses)
    }
    pub fn inserts(&self) -> u64 {
        self.stat(|stats| &stats.inserts)
    }
    pub fn evictions(&self) -> u64 {
        self.stat(|stats| &stats.evictions)
    }

    #[inline]
    fn shard_index(&self, slot: &SlotKey) -> usize {
        use std::hash::BuildHasher;
        let hash = self.hasher.hash_one(slot);
        ((hash >> 40) & self.shard_mask) as usize
    }

    /// Look `slot` up in an already locked shard, banking a hit on the
    /// entry. The caller counts the hit or miss.
    #[inline]
    fn probe_locked(
        &self,
        state: &ShardState,
        slot: &SlotKey,
        key: &NodeCacheKey,
    ) -> Option<WeighedView> {
        match state.map.get(slot) {
            Some(entry) if entry.scope.same(&key.scope) => {
                crate::cache_governor::touch(&entry.touched);
                if self.policy == EvictionPolicy::S3Fifo {
                    let freq = entry.freq.load(Ordering::Relaxed);
                    if freq < MAX_FREQ {
                        // A lost race only under-counts one hit.
                        entry.freq.store(freq + 1, Ordering::Relaxed);
                    }
                }
                Some(WeighedView {
                    view: entry.view.clone(),
                    size: entry.size as usize,
                    retained: entry.retained as usize,
                })
            }
            _ => None,
        }
    }

    fn probe(&self, key: &NodeCacheKey) -> Option<WeighedView> {
        let slot = key.slot();
        let shard = self.shard(&slot);
        let hit = self.probe_locked(&Self::read(shard), &slot, key);
        let counter = if hit.is_some() {
            &shard.stats.hits
        } else {
            &shard.stats.misses
        };
        counter.fetch_add(1, Ordering::Relaxed);
        hit
    }

    /// Probe the cache. Returns `Some(cached)` on hit (positive or
    /// negative), `None` on miss. Increments hit/miss counters.
    pub fn get(&self, key: &NodeCacheKey) -> Option<CachedNodeView> {
        self.probe(key).map(|hit| hit.view)
    }

    /// [`Self::get`] with the view's weights (see [`WeighedView`]).
    pub fn get_weighed(&self, key: &NodeCacheKey) -> Option<WeighedView> {
        self.probe(key)
    }

    /// Probe a batch.
    ///
    /// The outer `Option` preserves negative-cache semantics exactly as
    /// [`Self::get`]: `None` is a miss, `Some(None)` is a cached tombstone /
    /// absent result. Output order and duplicates match `keys`.
    pub fn get_many(&self, keys: &[NodeCacheKey]) -> Vec<Option<CachedNodeView>> {
        self.get_many_weighed(keys)
            .into_iter()
            .map(|hit| hit.map(|hit| hit.view))
            .collect()
    }

    /// [`Self::get_many`] with each view's weights (see [`WeighedView`]).
    ///
    /// The keys are probed shard by shard: each shard's read lock is taken
    /// once for all of its keys and its hit and miss counters are added to
    /// once, instead of once per key. Those lock words and counters are
    /// shared by every thread probing the cache, so per-key updates moved
    /// their cache lines between cores on every node of a batch.
    /// `NAMIDB_NODE_CACHE_GROUPED_PROBES=0` probes key by key.
    pub fn get_many_weighed(&self, keys: &[NodeCacheKey]) -> Vec<Option<WeighedView>> {
        if keys.len() < 2 || !grouped_probes_enabled() {
            return keys.iter().map(|key| self.probe(key)).collect();
        }
        let mut order: Vec<(u32, u32)> = keys
            .iter()
            .enumerate()
            .map(|(i, key)| (self.shard_index(&key.slot()) as u32, i as u32))
            .collect();
        order.sort_unstable();
        let mut out: Vec<Option<WeighedView>> = vec![None; keys.len()];
        let mut start = 0;
        while start < order.len() {
            let shard_index = order[start].0;
            let end = start
                + order[start..]
                    .iter()
                    .take_while(|(shard, _)| *shard == shard_index)
                    .count();
            let shard = &self.shards[shard_index as usize];
            let (mut hits, mut misses) = (0u64, 0u64);
            {
                let state = Self::read(shard);
                for &(_, i) in &order[start..end] {
                    let key = &keys[i as usize];
                    let hit = self.probe_locked(&state, &key.slot(), key);
                    if hit.is_some() {
                        hits += 1;
                    } else {
                        misses += 1;
                    }
                    out[i as usize] = hit;
                }
            }
            if hits > 0 {
                shard.stats.hits.fetch_add(hits, Ordering::Relaxed);
            }
            if misses > 0 {
                shard.stats.misses.fetch_add(misses, Ordering::Relaxed);
            }
            start = end;
        }
        out
    }

    /// Insert (or overwrite) the entry for `key`, evicting by the cache's
    /// policy (see [`NodeViewCache`]) until it fits its shard.
    pub fn insert(&self, key: NodeCacheKey, view: CachedNodeView) {
        self.insert_weighed(key, WeighedView::new(view));
    }

    /// [`Self::insert`] of a view already weighed (a hit of another cache,
    /// or one weighed once for both tiers).
    pub fn insert_weighed(&self, key: NodeCacheKey, view: WeighedView) {
        let weight = weighed_entry_weight(&key, &view);
        let slot = key.slot();
        let shard = self.shard(&slot);
        shard.stats.inserts.fetch_add(1, Ordering::Relaxed);
        let mut state = Self::write(shard);
        if state.capacity_bytes == 0 || weight > state.capacity_bytes {
            return;
        }
        // An overwrite keeps the queue the previous view earned. A slot held
        // by another scope (a scope-hash collision) is simply replaced.
        let was_main = state.remove(&slot).map(|previous| previous.main);
        let main = match self.policy {
            EvictionPolicy::Fifo => true,
            EvictionPolicy::S3Fifo => was_main.unwrap_or_else(|| state.take_ghost(&slot)),
        };
        // The new key is not queued yet, so it is never a victim of its own
        // insert.
        while state.used_bytes().saturating_add(weight) > state.capacity_bytes {
            if !state.evict_one(self.policy, &shard.stats) {
                break;
            }
        }
        if state.used_bytes().saturating_add(weight) > state.capacity_bytes {
            return;
        }
        state.shrink_if_sparse();
        state.push(slot, key.scope, view, weight, main);
    }

    /// [`Self::insert`] for a cache that must never evict: the entry is kept
    /// only when it fits in the room left (an existing entry for `key` is
    /// replaced, as by `insert`). A snapshot's small L1 uses this: once a
    /// large expansion has filled it, every further view would only push
    /// out an earlier one of the same query (first in, first out), so the
    /// churn costs a weight computation, two map updates and an eviction
    /// per node and serves no hit the shared L2 would not serve as well.
    pub fn insert_without_eviction(&self, key: NodeCacheKey, view: CachedNodeView) {
        if self.capacity_bytes() == 0 {
            return;
        }
        self.insert_weighed_without_eviction(key, WeighedView::new(view));
    }

    /// [`Self::insert_without_eviction`] of a view already weighed.
    pub fn insert_weighed_without_eviction(&self, key: NodeCacheKey, view: WeighedView) {
        if self.capacity_bytes() == 0 {
            return;
        }
        let slot = key.slot();
        let shard = self.shard(&slot);
        let mut state = Self::write(shard);
        let present = state.map.contains_key(&slot);
        if !present && state.used_bytes() >= state.capacity_bytes {
            return;
        }
        let weight = weighed_entry_weight(&key, &view);
        let was_main = state.remove(&slot).is_some_and(|previous| previous.main);
        if state.used_bytes().saturating_add(weight) > state.capacity_bytes {
            return;
        }
        shard.stats.inserts.fetch_add(1, Ordering::Relaxed);
        let main = was_main || self.policy == EvictionPolicy::Fifo;
        state.push(slot, key.scope, view, weight, main);
    }

    /// Eagerly drop every entry belonging to `namespace` (the namespace
    /// prefix embedded in [`NodeCacheKey::namespace`]). Called when a
    /// multi-tenant host evicts a namespace — its entries in the shared
    /// cache are dead weight (a later reopen continues the same manifest
    /// lineage, so leftover entries would still be CORRECT; this is a
    /// memory-reclaim, not a correctness, operation).
    pub fn prune_namespace(&self, namespace: &str) {
        for shard in self.shards.iter() {
            let state = &mut *Self::write(shard);
            let mut freed_small = 0usize;
            let mut freed_main = 0usize;
            state.map.retain(|_, entry| {
                if entry.scope.namespace() != namespace {
                    return true;
                }
                if entry.main {
                    freed_main = freed_main.saturating_add(entry.weight as usize);
                } else {
                    freed_small = freed_small.saturating_add(entry.weight as usize);
                }
                false
            });
            state.small_bytes = state.small_bytes.saturating_sub(freed_small);
            state.main_bytes = state.main_bytes.saturating_sub(freed_main);
            state.compact_queues(true);
            state.shrink_if_sparse();
        }
    }

    /// Drop every cached node view while preserving counters and capacity.
    ///
    /// Cache contents are never authoritative, so process-level memory
    /// pressure may call this without changing query semantics.
    pub fn clear(&self) {
        for shard in self.shards.iter() {
            let state = &mut *Self::write(shard);
            // `HashMap::clear` retains its peak bucket allocation. Memory-
            // pressure reclamation must return that backing storage too,
            // while the configured logical byte ceiling remains unchanged.
            *state = ShardState::new(state.capacity_bytes);
        }
    }

    /// Count of entries whose key belongs to `namespace`. Observability +
    /// test probe for namespace isolation and [`Self::prune_namespace`].
    pub fn namespace_entries(&self, namespace: &str) -> usize {
        self.shards
            .iter()
            .map(|shard| {
                Self::read(shard)
                    .map
                    .values()
                    .filter(|entry| entry.scope.namespace() == namespace)
                    .count()
            })
            .sum()
    }

    /// Test probe: (summed map bucket capacity, bytes recomputed from the
    /// entries, accounted bytes, live queue pairs, entries).
    #[cfg(test)]
    fn audit(&self) -> (usize, usize, usize, usize, usize) {
        let mut out = (0, 0, 0, 0, 0);
        for shard in self.shards.iter() {
            let state = &mut *Self::write(shard);
            state.compact_queues(true);
            out.0 += state.map.capacity();
            out.1 += state
                .map
                .values()
                .map(|entry| entry.weight as usize)
                .sum::<usize>();
            out.2 += state.used_bytes();
            out.3 += state.small.len() + state.main.len();
            out.4 += state.map.len();
        }
        out
    }
}

#[inline]
fn saturate_u32(bytes: usize) -> u32 {
    u32::try_from(bytes).unwrap_or(u32::MAX)
}

/// Budget weight of one cache entry: the view estimate plus the key's own
/// heap footprint. Charge the namespace allocation once per entry even though
/// keys from one snapshot normally share it through `Arc<str>`. That
/// conservative overcount is what bounds adversarial multi-tenant churn where
/// every entry arrives with a distinct, long namespace allocation.
#[cfg(test)]
fn entry_weight(key: &NodeCacheKey, view: &CachedNodeView) -> usize {
    key_weight(key, approx_size(view))
}

/// [`entry_weight`] from the view size a [`WeighedView`] carries.
fn weighed_entry_weight(key: &NodeCacheKey, view: &WeighedView) -> usize {
    key_weight(key, view.size)
}

fn key_weight(key: &NodeCacheKey, view_size: usize) -> usize {
    // 3.8 (Q10): the layout the shard really keeps per entry, instead of a
    // flat 256-byte allowance on top of payload estimates.
    //
    // The map slot: the key and the entry (the view's inline part, its
    // weights and queue state) plus one control byte, times two: a hash
    // table keeps at most 7/8 of its buckets full and doubles when it grows,
    // so between 8/7 and 16/7 buckets per entry.
    let slot = std::mem::size_of::<(SlotKey, Entry)>().saturating_add(1);
    // One probation/main queue pair (deques double too), one ghost hash in
    // the ghost deque and the ghost set.
    let queues = std::mem::size_of::<(SlotKey, u64)>()
        .saturating_mul(2)
        .saturating_add(std::mem::size_of::<u64>().saturating_mul(4));
    // The entry keeps the key's scope (namespace, label, hash) alive. A
    // scope is shared by the keys of one snapshot but charged per entry:
    // that overcount bounds adversarial multi-tenant churn where every
    // entry arrives with its own, long namespace allocation.
    let scope = std::mem::size_of::<ScopeInner>()
        .saturating_add(2 * std::mem::size_of::<usize>())
        .saturating_add(key.label().len())
        .saturating_add(key.namespace().len());
    view_size
        .saturating_add(slot.saturating_mul(2))
        .saturating_add(queues)
        .saturating_add(scope)
}

/// Heap a cached view holds outside its entry (whose inline part, the
/// [`NodeView`] or the absence, the map slot already counts): its
/// properties ([`crate::node_properties::NodeProperties::heap_bytes`]) and,
/// when not interned, its label set. A cached absence holds nothing more.
fn approx_size(view: &CachedNodeView) -> usize {
    match view {
        None => 0,
        Some(v) => crate::mem_estimate::label_handle_bytes(&v.labels)
            .saturating_add(v.properties.heap_bytes()),
    }
}

#[cfg(test)]
mod tests {
    use std::collections::{BTreeMap, BTreeSet};

    use namidb_core::Value;
    use uuid::Uuid;

    use super::*;

    fn nid(byte: u8) -> NodeId {
        let mut b = [0u8; 16];
        b[0] = byte;
        NodeId::from_uuid(Uuid::from_bytes(b))
    }

    fn make_view(name: &str) -> NodeView {
        let mut props = BTreeMap::new();
        props.insert("name".to_string(), Value::Str(name.into()));
        NodeView {
            id: nid(1),
            labels: BTreeSet::from(["Person".to_string()]).into(),
            properties: props.into(),
            lsn: 10,
            schema_version: 1,
        }
    }

    const NS: &str = "tenants/acme";

    #[test]
    fn entry_sizes_saturate_at_32_bits() {
        assert_eq!(saturate_u32(17), 17);
        assert_eq!(saturate_u32(u32::MAX as usize), u32::MAX);
        assert_eq!(saturate_u32(usize::MAX), u32::MAX);
    }

    /// 3.8 (Q10): a cached view is weighed by what it holds outside its
    /// entry: an interned label set adds nothing, a cached absence nothing,
    /// and a property map its vector, Arc block and values.
    #[test]
    fn view_weight_counts_the_compact_layout() {
        assert_eq!(approx_size(&None), 0);
        let view = make_view("Alice");
        assert!(view.labels.is_interned());
        let size = approx_size(&Some(view.clone()));
        assert_eq!(size, view.properties.heap_bytes());
        // One entry of 48 bytes plus the Arc block plus a 5-byte string:
        // far below the 3.7 estimate (96 bytes per property and label).
        assert!(size < 200, "{size}");
    }

    #[test]
    fn miss_returns_none_increments_misses() {
        let c = NodeViewCache::new(1024 * 1024);
        let k = NodeCacheKey::new(NS, 1, "Person", nid(1));
        assert!(c.get(&k).is_none());
        assert_eq!(c.misses(), 1);
        assert_eq!(c.hits(), 0);
    }

    #[test]
    fn insert_then_get_returns_view() {
        let c = NodeViewCache::new(1024 * 1024);
        let k = NodeCacheKey::new(NS, 1, "Person", nid(1));
        c.insert(k.clone(), Some(make_view("Alice")));
        let got = c.get(&k).expect("hit");
        assert_eq!(got.as_ref().map(|v| v.properties.len()), Some(1));
        assert_eq!(c.hits(), 1);
        assert_eq!(c.inserts(), 1);
    }

    #[test]
    fn insert_without_eviction_keeps_the_first_entries_once_full() {
        let one = NodeCacheKey::new(NS, 1, "Person", nid(1));
        let weight = entry_weight(&one, &Some(make_view("Alice")));
        // Room for two entries, not three.
        let c = NodeViewCache::new(weight * 2 + weight / 2);
        for byte in 1..=3 {
            c.insert_without_eviction(
                NodeCacheKey::new(NS, 1, "Person", nid(byte)),
                Some(make_view("Alice")),
            );
        }
        assert_eq!(c.entries(), 2);
        assert_eq!(c.evictions(), 0);
        assert!(c.get(&one).is_some(), "the first entry stays");
        assert!(c.get(&NodeCacheKey::new(NS, 1, "Person", nid(3))).is_none());
        // Replacing an entry that is already there still works when full.
        c.insert_without_eviction(one.clone(), None);
        assert!(matches!(c.get(&one), Some(None)));
        assert!(c.used_bytes() <= c.capacity_bytes());
    }

    /// 3.8: the elastic cache budget moves the ceiling; a lower one evicts
    /// down at once, a higher one admits more, and a shed keeps the ceiling.
    #[test]
    fn set_capacity_evicts_down_at_once_and_shed_keeps_the_ceiling() {
        let c = NodeViewCache::new(1024 * 1024);
        for i in 0..=255u8 {
            c.insert(
                NodeCacheKey::new(NS, 1, "Person", nid(i)),
                Some(make_view("Alice")),
            );
        }
        let full = c.used_bytes();
        assert!(full > 64 * 1024, "{full}");
        let evicted = c.set_capacity(64 * 1024);
        assert_eq!(c.capacity_bytes(), 64 * 1024);
        assert!(c.used_bytes() <= 64 * 1024);
        assert_eq!(evicted, full - c.used_bytes());
        c.set_capacity(2 * 1024 * 1024);
        for i in 0..=255u8 {
            c.insert(
                NodeCacheKey::new(NS, 2, "Person", nid(i)),
                Some(make_view("Bob")),
            );
        }
        assert!(c.used_bytes() > 64 * 1024);
        let before = c.used_bytes();
        let released = c.shed(before / 2);
        assert!(released >= before / 2 - 4096, "{released} of {before}");
        assert_eq!(c.capacity_bytes(), 2 * 1024 * 1024);
        let (_, recomputed, accounted, _, entries) = c.audit();
        assert_eq!(recomputed, accounted);
        assert_eq!(accounted, c.used_bytes());
        assert!(entries > 0);
    }

    /// 3.8 (memory verdict, missed 3): a sweep drops the views whose
    /// generation is below the highest one the previous sweep saw for the
    /// same namespace and domain, never the newest generation, another
    /// namespace's views, or flushed-corpus views by a writer generation.
    #[test]
    fn superseded_generations_are_dropped_one_sweep_after_a_newer_one_appears() {
        let c = NodeViewCache::new(4 * 1024 * 1024);
        let other = "tenants/other";
        let persisted = PERSISTED_GENERATION_DOMAIN | 3;
        for i in 0..16u8 {
            c.insert(
                NodeCacheKey::new(NS, 5, "Person", nid(i)),
                Some(make_view("a")),
            );
            c.insert(
                NodeCacheKey::new(other, 1, "Person", nid(i)),
                Some(make_view("b")),
            );
            c.insert(
                NodeCacheKey::new(NS, persisted, "Person", nid(i)),
                Some(make_view("c")),
            );
        }
        // The first sweep only records the heads.
        assert_eq!(c.sweep_dead_generations(), (0, 0));
        // A node commit: generation 6 appears for NS, and a new flushed
        // corpus for NS (a higher persisted id).
        for i in 0..4u8 {
            c.insert(
                NodeCacheKey::new(NS, 6, "Person", nid(i)),
                Some(make_view("a2")),
            );
            c.insert(
                NodeCacheKey::new(NS, persisted + 1, "Movie", nid(i)),
                Some(make_view("c2")),
            );
        }
        // Heads of the previous sweep were 5 and `persisted`: nothing is
        // below them yet.
        assert_eq!(c.sweep_dead_generations().0, 0);
        let used = c.used_bytes();
        // Now the heads are 6 and `persisted + 1`.
        let (entries, bytes) = c.sweep_dead_generations();
        assert_eq!(entries, 32, "16 views of generation 5 and 16 flushed ones");
        assert_eq!(c.used_bytes(), used - bytes);
        for i in 0..16u8 {
            assert!(c.get(&NodeCacheKey::new(NS, 5, "Person", nid(i))).is_none());
            assert!(c
                .get(&NodeCacheKey::new(other, 1, "Person", nid(i)))
                .is_some());
        }
        for i in 0..4u8 {
            assert!(c.get(&NodeCacheKey::new(NS, 6, "Person", nid(i))).is_some());
            assert!(c
                .get(&NodeCacheKey::new(NS, persisted + 1, "Movie", nid(i)))
                .is_some());
        }
        let (_, recomputed, accounted, queued, entries_left) = c.audit();
        assert_eq!(recomputed, accounted);
        assert_eq!(queued, entries_left);
    }

    #[test]
    fn negative_cache_returns_inner_none_on_hit() {
        // Cache a negative (key resolved to "absent"). The L2 hit must
        // surface `Some(None)`, not be confused with a cache miss.
        let c = NodeViewCache::new(1024 * 1024);
        let k = NodeCacheKey::new(NS, 1, "Person", nid(7));
        c.insert(k.clone(), None);
        let got = c.get(&k).expect("hit on negative cache");
        assert!(got.is_none(), "cached negative should still hit");
        assert_eq!(c.hits(), 1);
        assert_eq!(c.misses(), 0);
    }

    #[test]
    fn batch_probe_preserves_order_duplicates_and_negative_hits() {
        let c = NodeViewCache::new(1024 * 1024);
        let positive = NodeCacheKey::new(NS, 1, "Person", nid(1));
        let negative = NodeCacheKey::new(NS, 1, "Person", nid(2));
        let missing = NodeCacheKey::new(NS, 1, "Person", nid(3));
        c.insert(positive.clone(), Some(make_view("Alice")));
        c.insert(negative.clone(), None);

        let got = c.get_many(&[negative.clone(), missing, positive.clone(), positive]);
        assert!(matches!(got[0], Some(None)));
        assert!(got[1].is_none());
        assert!(got[2].as_ref().and_then(Option::as_ref).is_some());
        assert!(got[3].as_ref().and_then(Option::as_ref).is_some());
        assert_eq!(c.hits(), 3);
        assert_eq!(c.misses(), 1);
    }

    #[test]
    fn oversized_deep_value_is_never_retained() {
        let c = NodeViewCache::new(4 * 1024);
        let k = NodeCacheKey::new(NS, 1, "Document", nid(1));
        let mut view = make_view("large");
        view.properties
            .make_mut()
            .insert("embedding".into(), Value::Vec(vec![0.5; 2048]));

        c.insert(k.clone(), Some(view));

        assert_eq!(c.entries(), 0);
        assert_eq!(c.used_bytes(), 0);
        assert!(c.get(&k).is_none());
    }

    #[test]
    fn zero_capacity_disables_admission() {
        let c = NodeViewCache::new(0);
        let k = NodeCacheKey::new(NS, 1, "Person", nid(1));
        c.insert(k.clone(), None);
        assert_eq!(c.capacity_bytes(), 0);
        assert_eq!(c.entries(), 0);
        assert!(c.get(&k).is_none());
    }

    #[test]
    fn evicts_oldest_manifest_version_when_over_budget() {
        let padded_view = || {
            let mut view = make_view("padding-padding-padding-padding-padding");
            for i in 0..8 {
                view.properties
                    .make_mut()
                    .insert(format!("k_{i}"), Value::Str("v".repeat(32)));
            }
            view
        };
        // Size the cache from the same deep-accounting function admission
        // uses: two entries fit, so the third must evict rather than being
        // rejected as individually oversized.
        let sample_key = NodeCacheKey::new(NS, 1, "Person", nid(1));
        let sample_view = Some(padded_view());
        let c = NodeViewCache::new(entry_weight(&sample_key, &sample_view) * 2);
        for v in 1..=20u64 {
            let k = NodeCacheKey::new(NS, v, "Person", nid(1));
            c.insert(k, Some(padded_view()));
        }
        assert!(
            c.evictions() > 0,
            "expected at least one eviction, got {}",
            c.evictions()
        );
        // Most-recently-inserted version must survive.
        let k_recent = NodeCacheKey::new(NS, 20, "Person", nid(1));
        assert!(c.get(&k_recent).is_some(), "newest version must survive");
    }

    #[test]
    fn same_triple_different_namespace_is_a_distinct_slot() {
        // Two tenants at the same manifest version with the same
        // (label, node_id) must never see each other's rows.
        let c = NodeViewCache::new(1024 * 1024);
        let ka = NodeCacheKey::new("tenants/a", 2, "Person", nid(1));
        let kb = NodeCacheKey::new("tenants/b", 2, "Person", nid(1));
        c.insert(ka.clone(), Some(make_view("from-a")));
        c.insert(kb.clone(), Some(make_view("from-b")));

        let name = |v: CachedNodeView| match v.unwrap().properties.get("name") {
            Some(Value::Str(s)) => s.clone(),
            other => panic!("unexpected name: {other:?}"),
        };
        assert_eq!(name(c.get(&ka).expect("a hit")), "from-a");
        assert_eq!(name(c.get(&kb).expect("b hit")), "from-b");
    }

    #[test]
    fn prune_namespace_removes_only_that_namespace() {
        let c = NodeViewCache::new(1024 * 1024);
        c.insert(
            NodeCacheKey::new("tenants/a", 2, "Person", nid(1)),
            Some(make_view("a1")),
        );
        c.insert(
            NodeCacheKey::new("tenants/a", 3, "Person", nid(2)),
            Some(make_view("a2")),
        );
        c.insert(
            NodeCacheKey::new("tenants/b", 2, "Person", nid(1)),
            Some(make_view("b1")),
        );
        assert_eq!(c.namespace_entries("tenants/a"), 2);
        assert_eq!(c.namespace_entries("tenants/b"), 1);
        let used_before = c.used_bytes();

        c.prune_namespace("tenants/a");
        assert_eq!(c.namespace_entries("tenants/a"), 0);
        assert_eq!(c.namespace_entries("tenants/b"), 1);
        assert!(
            c.used_bytes() < used_before,
            "pruning must release budget bytes"
        );
        assert!(
            c.get(&NodeCacheKey::new("tenants/b", 2, "Person", nid(1)))
                .is_some(),
            "sibling namespace survives the prune"
        );
        // The pruned entries' order slots are gone too: filling the cache
        // again must not underflow or double-free the byte accounting.
        for v in 1..=5u64 {
            c.insert(
                NodeCacheKey::new("tenants/a", v, "Person", nid(3)),
                Some(make_view("x")),
            );
        }
        assert_eq!(c.namespace_entries("tenants/a"), 5);
    }

    #[test]
    fn clear_releases_views_and_accounting_but_preserves_capacity() {
        let c = NodeViewCache::new(1024 * 1024);
        let key = NodeCacheKey::new(NS, 1, "Person", nid(1));
        c.insert(key.clone(), Some(make_view("Alice")));
        assert_eq!(c.entries(), 1);
        assert!(c.used_bytes() > 0);
        assert!(c.audit().0 > 0);

        c.clear();
        assert_eq!(c.entries(), 0);
        assert_eq!(c.used_bytes(), 0);
        assert_eq!(c.capacity_bytes(), 1024 * 1024);
        assert_eq!(
            c.audit().0,
            0,
            "clear must release the HashMap bucket allocation"
        );
        assert!(c.get(&key).is_none());

        c.insert(key.clone(), Some(make_view("Alice")));
        assert!(c.get(&key).is_some());
    }

    #[test]
    fn long_unique_namespaces_are_charged_and_accounting_stays_consistent() {
        let long_namespace = format!("tenants/{}", "n".repeat(4096));
        let short = NodeCacheKey::new("t", 1, "L", nid(1));
        let long = NodeCacheKey::new(long_namespace.clone(), 1, "L", nid(1));
        assert!(
            entry_weight(&long, &None)
                >= entry_weight(&short, &None).saturating_add(long_namespace.len() - 1),
            "the Arc<str> backing allocation must be part of admission weight"
        );

        let per_entry = entry_weight(&long, &None);
        let c = NodeViewCache::new(per_entry.saturating_mul(3));
        for i in 0..128u8 {
            c.insert(
                NodeCacheKey::new(
                    format!("tenants/{i}/{}", "x".repeat(4096)),
                    i as u64,
                    "L",
                    nid(i),
                ),
                None,
            );
        }

        let (_, recomputed, used, queued, entries) = c.audit();
        assert_eq!(used, recomputed);
        assert_eq!(entries, queued);
        assert!(used <= c.capacity_bytes());
        assert!(
            entries <= 3,
            "unique namespace buffers must not escape the byte ceiling"
        );
    }

    #[test]
    fn eviction_shrinks_hash_buckets_after_a_large_entry_replaces_many_small_ones() {
        let sample_key = NodeCacheKey::new(NS, 1, "L", nid(1));
        let small_weight = entry_weight(&sample_key, &None);
        let capacity = small_weight.saturating_mul(128);
        let c = NodeViewCache::new(capacity);
        for i in 0..128u8 {
            c.insert(NodeCacheKey::new(NS, i as u64, "L", nid(i)), None);
        }
        assert!(c.audit().0 > 64);

        c.insert(
            NodeCacheKey::new(
                format!("tenants/{}", "x".repeat(capacity / 2)),
                10_000,
                "L",
                nid(255),
            ),
            None,
        );

        let (map_capacity, _, used, _, entries) = c.audit();
        assert!(used <= capacity);
        assert!(
            map_capacity <= entries.saturating_mul(2).max(64),
            "eviction must not retain a bucket table sized for the old entry count"
        );
    }

    /// Room for about `entries` unlabelled negative entries in one shard.
    fn cache_for_entries(entries: usize, policy: EvictionPolicy) -> NodeViewCache {
        let weight = entry_weight(&NodeCacheKey::new(NS, 1, "", nid(1)), &None);
        NodeViewCache::with_policy(weight * entries, policy)
    }

    fn wide_nid(n: u32) -> NodeId {
        let mut b = [0u8; 16];
        b[..4].copy_from_slice(&n.to_le_bytes());
        b[15] = 0x5a;
        NodeId::from_uuid(Uuid::from_bytes(b))
    }

    #[test]
    fn a_scan_does_not_flush_views_that_are_reused() {
        for policy in [EvictionPolicy::S3Fifo, EvictionPolicy::Fifo] {
            let c = cache_for_entries(100, policy);
            let hot = (0..20).map(|n| NodeCacheKey::new(NS, 1, "", wide_nid(n)));
            let hot = hot.collect::<Vec<_>>();
            for key in &hot {
                c.insert(key.clone(), None);
            }
            for key in hot.iter().chain(&hot) {
                assert!(c.get(key).is_some());
            }
            // One query walks a thousand views it never revisits.
            for n in 1_000..2_000 {
                c.insert(NodeCacheKey::new(NS, 1, "", wide_nid(n)), None);
            }
            let kept = hot.iter().filter(|key| c.get(key).is_some()).count();
            match policy {
                EvictionPolicy::S3Fifo => {
                    assert_eq!(kept, hot.len(), "the scan churns probation only")
                }
                EvictionPolicy::Fifo => {
                    assert_eq!(kept, 0, "first in, first out flushes everything")
                }
            }
            let (_, recomputed, used, queued, entries) = c.audit();
            assert_eq!(used, recomputed);
            assert_eq!(queued, entries);
            assert!(used <= c.capacity_bytes());
        }
    }

    #[test]
    fn a_working_set_larger_than_the_cache_still_hits_on_the_part_that_fits() {
        let mut hits_by_policy = Vec::new();
        for policy in [EvictionPolicy::S3Fifo, EvictionPolicy::Fifo] {
            let c = cache_for_entries(100, policy);
            let mut late_hits = 0;
            for round in 0..10 {
                for n in 0..150 {
                    let key = NodeCacheKey::new(NS, 1, "", wide_nid(n));
                    if c.get(&key).is_some() {
                        late_hits += usize::from(round >= 3);
                    } else {
                        c.insert(key, None);
                    }
                }
            }
            assert!(c.used_bytes() <= c.capacity_bytes());
            hits_by_policy.push(late_hits);
        }
        // Cycling 150 views through room for 100: FIFO always evicts the
        // view needed next; S3-FIFO keeps most of a stable subset.
        assert_eq!(hits_by_policy[1], 0);
        assert!(
            hits_by_policy[0] >= 7 * 50,
            "S3-FIFO late hits: {}",
            hits_by_policy[0]
        );
    }

    #[test]
    fn a_scope_hash_collision_never_serves_another_scope() {
        let scope = |namespace: &str| {
            NodeKeyScope(Arc::new(ScopeInner {
                namespace: Arc::from(namespace),
                label: "Person".into(),
                hash: 42,
            }))
        };
        let a = NodeCacheKey::with_scope(scope("tenants/a"), 1, nid(1));
        let b = NodeCacheKey::with_scope(scope("tenants/b"), 1, nid(1));
        assert_eq!(a.slot(), b.slot(), "same map slot by construction");
        assert_ne!(a, b);
        let c = NodeViewCache::new(1024 * 1024);
        c.insert(a.clone(), Some(make_view("from-a")));
        assert!(c.get(&b).is_none(), "b must not see a's view");
        c.insert(b.clone(), Some(make_view("from-b")));
        assert!(c.get(&a).is_none(), "b replaced a's slot");
        let got = c.get(&b).expect("b hit").expect("positive");
        assert_eq!(
            got.properties.get("name"),
            Some(&Value::Str("from-b".into()))
        );
        assert_eq!(c.entries(), 1);
        assert_eq!(c.namespace_entries("tenants/a"), 0);
    }

    #[test]
    fn keys_from_separately_built_scopes_share_a_slot() {
        // Two snapshots of one namespace render the prefix separately.
        let first = NodeKeyScopes::new(Arc::from(NS.to_string()));
        let second = NodeKeyScopes::new(Arc::from(NS.to_string()));
        let c = NodeViewCache::new(1024 * 1024);
        c.insert(
            NodeCacheKey::with_scope(first.scope("Person"), 7, nid(3)),
            Some(make_view("Alice")),
        );
        assert!(c
            .get(&NodeCacheKey::with_scope(second.scope("Person"), 7, nid(3)))
            .is_some());
        assert_eq!(
            NodeCacheKey::with_scope(second.scope("Person"), 7, nid(3)),
            NodeCacheKey::new(NS, 7, "Person", nid(3))
        );
        // Other label, generation or namespace: distinct slots.
        assert!(c
            .get(&NodeCacheKey::with_scope(second.scope("Post"), 7, nid(3)))
            .is_none());
        assert!(c
            .get(&NodeCacheKey::with_scope(second.scope(""), 7, nid(3)))
            .is_none());
        assert!(c
            .get(&NodeCacheKey::with_scope(second.scope("Person"), 8, nid(3)))
            .is_none());
        assert!(c
            .get(&NodeCacheKey::new("tenants/other", 7, "Person", nid(3)))
            .is_none());
        // A snapshot hands out one scope per label.
        assert!(Arc::ptr_eq(
            &first.scope("Person").0,
            &first.scope("Person").0
        ));
        assert!(Arc::ptr_eq(&first.scope("").0, &first.scope("").0));
    }

    #[test]
    fn a_sharded_cache_keeps_exact_counters_and_accounting_under_concurrency() {
        let c = Arc::new(NodeViewCache::with_policy(64 << 20, EvictionPolicy::S3Fifo));
        assert!(c.shards.len() > 1, "64 MiB is sharded");
        assert_eq!(
            c.shards
                .iter()
                .map(|shard| NodeViewCache::read(shard).capacity_bytes)
                .sum::<usize>(),
            64 << 20
        );
        let threads = (0..8u32)
            .map(|t| {
                let c = c.clone();
                std::thread::spawn(move || {
                    for n in 0..2_000u32 {
                        let key =
                            NodeCacheKey::new(NS, 1, "Person", wide_nid(n % 500 + t * 10_000));
                        if c.get(&key).is_none() {
                            c.insert(key, Some(make_view("x")));
                        }
                    }
                })
            })
            .collect::<Vec<_>>();
        for thread in threads {
            thread.join().unwrap();
        }
        assert_eq!(c.hits() + c.misses(), 8 * 2_000);
        assert_eq!(c.misses(), 8 * 500, "every key misses once, then hits");
        assert_eq!(c.inserts(), 8 * 500);
        assert_eq!(c.entries(), 8 * 500);
        let (_, recomputed, used, queued, entries) = c.audit();
        assert_eq!(used, recomputed);
        assert_eq!(used, c.used_bytes());
        assert_eq!(queued, entries);
        c.prune_namespace(NS);
        assert_eq!(c.entries(), 0);
        assert_eq!(c.used_bytes(), 0);
        assert_eq!(c.audit().3, 0, "prune drops the queue slots too");
    }

    #[test]
    fn weighed_views_carry_the_weights_an_insert_computes() {
        let key = NodeCacheKey::new(NS, 1, "Person", nid(1));
        let view = Some(make_view("Alice"));
        let weighed = WeighedView::new(view.clone());
        assert_eq!(
            weighed.retained_bytes(),
            view.as_ref().unwrap().estimated_bytes()
        );
        assert_eq!(WeighedView::new(None).retained_bytes(), 0);
        assert_eq!(
            weighed_entry_weight(&key, &weighed),
            entry_weight(&key, &view)
        );
        // An L2 hit copied into an L1 is charged exactly what a fresh
        // insert of the same view is.
        let l2 = NodeViewCache::new(1024 * 1024);
        let l1_copy = NodeViewCache::new(1024 * 1024);
        let l1_fresh = NodeViewCache::new(1024 * 1024);
        l2.insert(key.clone(), view.clone());
        let hit = l2.get_weighed(&key).expect("hit");
        assert_eq!(hit.retained_bytes(), weighed.retained_bytes());
        l1_copy.insert_weighed_without_eviction(key.clone(), hit);
        l1_fresh.insert_without_eviction(key.clone(), view);
        assert_eq!(l1_copy.used_bytes(), l1_fresh.used_bytes());
        assert_eq!(l1_copy.used_bytes(), l2.used_bytes());
        let (_, recomputed, accounted, _, entries) = l1_copy.audit();
        assert_eq!(
            (recomputed, accounted, entries),
            (l2.used_bytes(), l2.used_bytes(), 1)
        );
    }

    #[test]
    fn grouped_batch_probes_keep_order_duplicates_and_exact_counters() {
        // Many shards, keys spread over them, probed in one batch.
        let c = NodeViewCache::new(64 * MIN_SHARD_BYTES);
        assert!(c.shards.len() > 1);
        let keys: Vec<NodeCacheKey> = (0..200u32)
            .map(|n| NodeCacheKey::new(NS, 1, "Person", wide_nid(n)))
            .collect();
        for (n, key) in keys.iter().enumerate() {
            match n % 3 {
                0 => c.insert(key.clone(), Some(make_view(&format!("v{n}")))),
                1 => c.insert(key.clone(), None),
                _ => {}
            }
        }
        let mut probe = keys.clone();
        probe.extend(keys.iter().rev().take(50).cloned());
        let got = c.get_many_weighed(&probe);
        let one_by_one: Vec<Option<CachedNodeView>> = probe.iter().map(|k| c.get(k)).collect();
        assert_eq!(got.len(), probe.len());
        for (i, (hit, single)) in got.iter().zip(&one_by_one).enumerate() {
            let n = if i < 200 { i } else { 199 - (i - 200) };
            match n % 3 {
                0 => {
                    let view = hit.as_ref().and_then(|h| h.view.as_ref()).expect("view");
                    assert_eq!(
                        view.properties.get("name"),
                        Some(&Value::Str(format!("v{n}")))
                    );
                    assert_eq!(
                        hit.as_ref().unwrap().retained_bytes(),
                        view.estimated_bytes()
                    );
                }
                1 => assert!(matches!(hit, Some(h) if h.view.is_none())),
                _ => assert!(hit.is_none()),
            }
            assert_eq!(hit.as_ref().map(|h| h.view.clone()), *single);
        }
        let expected_hits = probe
            .iter()
            .filter(|k| {
                let n = keys.iter().position(|x| x == *k).unwrap();
                n % 3 != 2
            })
            .count() as u64;
        let expected_misses = probe.len() as u64 - expected_hits;
        // Both passes counted: the grouped one and the key-by-key one.
        assert_eq!(c.hits(), 2 * expected_hits);
        assert_eq!(c.misses(), 2 * expected_misses);
        assert_eq!(c.get_many(&probe).len(), probe.len());
        assert_eq!(c.hits(), 3 * expected_hits);
    }

    #[test]
    fn shard_count_follows_capacity() {
        assert_eq!(shard_count_for(0), 1);
        assert_eq!(shard_count_for(1 << 20), 1);
        assert_eq!(shard_count_for(12 << 20), 2);
        assert_eq!(shard_count_for(64 << 20), 16);
        assert_eq!(shard_count_for(1 << 30), 64);
    }

    #[test]
    fn env_var_helpers() {
        let original = std::env::var("NAMIDB_NODE_CACHE").ok();
        std::env::set_var("NAMIDB_NODE_CACHE", "1");
        assert!(node_cache_enabled());
        std::env::set_var("NAMIDB_NODE_CACHE", "0");
        assert!(!node_cache_enabled());
        std::env::remove_var("NAMIDB_NODE_CACHE");
        // flipped the default to ON.
        assert!(node_cache_enabled());
        match original {
            Some(v) => std::env::set_var("NAMIDB_NODE_CACHE", v),
            None => std::env::remove_var("NAMIDB_NODE_CACHE"),
        }
    }
}
