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
//! On L2 hit we promote into L1 so the rest of the snapshot bypasses L2
//! entirely. On L3 hit we insert into both L1 and L2.

use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use namidb_core::{NodeId, Value};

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

/// Compound cache key. Hash by all four fields so two snapshots that share
/// `namespace` + logical node generation see the same slot for the same
/// `(label, node_id)`.
///
/// `namespace` is the object-store namespace prefix (`<root>/<ns>`, no
/// trailing slash — [`crate::paths::NamespacePaths::namespace_prefix`]).
/// It is part of the key because the cache is shared process-wide: two
/// tenants can hold the same `(logical_generation, label, node_id)` triple
/// with different data (generations count per namespace and node
/// ids are caller-supplied), so omitting it would serve one tenant's rows
/// to another. `Arc<str>` keeps per-entry clones at pointer cost — every
/// key of one snapshot shares the same allocation.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct NodeCacheKey {
    pub namespace: Arc<str>,
    /// Logical node-data generation. Edge-only manifest commits and physical
    /// flushes preserve it; a committed node mutation advances it. The public
    /// field name is retained for source compatibility with 2.0.x callers.
    pub manifest_version: u64,
    pub label: String,
    pub node_id: NodeId,
}

impl NodeCacheKey {
    pub fn new(
        namespace: impl Into<Arc<str>>,
        manifest_version: u64,
        label: impl Into<String>,
        node_id: NodeId,
    ) -> Self {
        Self {
            namespace: namespace.into(),
            manifest_version,
            label: label.into(),
            node_id,
        }
    }
}

/// `None` ⇔ "absent / tombstoned at this manifest version". `Some(view)`
/// ⇔ "materialised NodeView".
pub type CachedNodeView = Option<NodeView>;

#[derive(Debug, Default)]
struct CacheStats {
    hits: AtomicU64,
    misses: AtomicU64,
    inserts: AtomicU64,
    evictions: AtomicU64,
}

/// Inner cache state, guarded by one mutex so the map, its eviction order, and
/// the byte accounting stay consistent.
struct Inner {
    /// key → (cached view, insertion sequence). The sequence disambiguates the
    /// eviction-order entry so an overwrite can remove the stale one in O(log n).
    map: HashMap<NodeCacheKey, (CachedNodeView, u64)>,
    /// Eviction order: `(node_generation, seq) → key`. `pop_first` yields the
    /// victim (oldest generation, then oldest insertion) in O(log n) — no
    /// full-map scan or per-key String clone.
    order: BTreeMap<(u64, u64), NodeCacheKey>,
    next_seq: u64,
    used_bytes: usize,
}

/// Process-wide cross-snapshot NodeView cache.
pub struct NodeViewCache {
    inner: Mutex<Inner>,
    capacity_bytes: usize,
    stats: Arc<CacheStats>,
}

impl std::fmt::Debug for NodeViewCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let inner = self.inner.lock().unwrap();
        let entries = inner.map.len();
        let used = inner.used_bytes;
        f.debug_struct("NodeViewCache")
            .field("entries", &entries)
            .field("used_bytes", &used)
            .field("capacity_bytes", &self.capacity_bytes)
            .field("hits", &self.stats.hits.load(Ordering::Relaxed))
            .field("misses", &self.stats.misses.load(Ordering::Relaxed))
            .field("inserts", &self.stats.inserts.load(Ordering::Relaxed))
            .field("evictions", &self.stats.evictions.load(Ordering::Relaxed))
            .finish()
    }
}

impl NodeViewCache {
    pub fn new(capacity_bytes: usize) -> Self {
        Self {
            inner: Mutex::new(Inner {
                map: HashMap::new(),
                order: BTreeMap::new(),
                next_seq: 0,
                used_bytes: 0,
            }),
            capacity_bytes,
            stats: Arc::new(CacheStats::default()),
        }
    }

    pub fn capacity_bytes(&self) -> usize {
        self.capacity_bytes
    }

    pub fn used_bytes(&self) -> usize {
        // Resident/cache-owned bytes only. `get` returns an owned NodeView
        // clone whose request lifetime is deliberately outside cache
        // residency, matching `shared_cache_usage_bytes`.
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
    pub fn inserts(&self) -> u64 {
        self.stats.inserts.load(Ordering::Relaxed)
    }
    pub fn evictions(&self) -> u64 {
        self.stats.evictions.load(Ordering::Relaxed)
    }

    /// Probe the cache. Returns `Some(cached)` on hit (positive or
    /// negative), `None` on miss. Increments hit/miss counters.
    pub fn get(&self, key: &NodeCacheKey) -> Option<CachedNodeView> {
        let inner = self.inner.lock().unwrap();
        match inner.map.get(key) {
            Some((view, _seq)) => {
                self.stats.hits.fetch_add(1, Ordering::Relaxed);
                Some(view.clone())
            }
            None => {
                self.stats.misses.fetch_add(1, Ordering::Relaxed);
                None
            }
        }
    }

    /// Probe a batch under one mutex acquisition.
    ///
    /// The outer `Option` preserves negative-cache semantics exactly as
    /// [`Self::get`]: `None` is a miss, `Some(None)` is a cached tombstone /
    /// absent result. Output order and duplicates match `keys`.
    pub fn get_many(&self, keys: &[NodeCacheKey]) -> Vec<Option<CachedNodeView>> {
        let inner = self.inner.lock().unwrap();
        let mut hits = 0u64;
        let mut misses = 0u64;
        let results = keys
            .iter()
            .map(|key| match inner.map.get(key) {
                Some((view, _seq)) => {
                    hits = hits.saturating_add(1);
                    Some(view.clone())
                }
                None => {
                    misses = misses.saturating_add(1);
                    None
                }
            })
            .collect();
        self.stats.hits.fetch_add(hits, Ordering::Relaxed);
        self.stats.misses.fetch_add(misses, Ordering::Relaxed);
        results
    }

    /// Insert (or overwrite) the entry for `key`. Evicts oldest logical
    /// generations to fit `capacity_bytes` if necessary.
    pub fn insert(&self, key: NodeCacheKey, view: CachedNodeView) {
        let weight = entry_weight(&key, &view);
        self.stats.inserts.fetch_add(1, Ordering::Relaxed);
        if self.capacity_bytes == 0 || weight > self.capacity_bytes {
            return;
        }
        let inner = &mut *self.inner.lock().unwrap();

        // If we're overwriting an existing entry, reclaim its weight and drop
        // its stale eviction-order entry (keyed by its old seq) first.
        if let Some((prev, prev_seq)) = inner.map.get(&key) {
            let prev_weight = entry_weight(&key, prev);
            let prev_order_key = (key.manifest_version, *prev_seq);
            inner.used_bytes = inner.used_bytes.saturating_sub(prev_weight);
            inner.order.remove(&prev_order_key);
        }

        // Evict oldest (node_generation, seq) entries in O(log n) each until the
        // new entry fits. The new key is not yet in `order`, so it is never a
        // victim of its own insert.
        while inner.used_bytes.saturating_add(weight) > self.capacity_bytes {
            let Some((&victim_ord, _)) = inner.order.iter().next() else {
                break; // nothing left to evict
            };
            let victim_key = inner.order.remove(&victim_ord).unwrap();
            if let Some((victim, _)) = inner.map.remove(&victim_key) {
                let victim_weight = entry_weight(&victim_key, &victim);
                inner.used_bytes = inner.used_bytes.saturating_sub(victim_weight);
                self.stats.evictions.fetch_add(1, Ordering::Relaxed);
            }
        }
        shrink_map_if_sparse(inner);

        let seq = inner.next_seq;
        inner.next_seq += 1;
        inner.order.insert((key.manifest_version, seq), key.clone());
        inner.map.insert(key, (view, seq));
        inner.used_bytes = inner.used_bytes.saturating_add(weight);
    }

    /// [`Self::insert`] for a cache that must never evict: the entry is kept
    /// only when it fits in the room left (an existing entry for `key` is
    /// replaced, as by `insert`). A snapshot's small L1 uses this: once a
    /// large expansion has filled it, every further view would only push
    /// out an earlier one of the same query (first in, first out), so the
    /// churn costs a weight computation, two map updates and an eviction
    /// per node and serves no hit the shared L2 would not serve as well.
    pub fn insert_without_eviction(&self, key: NodeCacheKey, view: CachedNodeView) {
        if self.capacity_bytes == 0 {
            return;
        }
        let inner = &mut *self.inner.lock().unwrap();
        let present = inner.map.contains_key(&key);
        if !present && inner.used_bytes >= self.capacity_bytes {
            return;
        }
        let weight = entry_weight(&key, &view);
        if let Some((prev, prev_seq)) = inner.map.remove(&key) {
            let prev_weight = entry_weight(&key, &prev);
            inner.used_bytes = inner.used_bytes.saturating_sub(prev_weight);
            inner.order.remove(&(key.manifest_version, prev_seq));
        }
        if inner.used_bytes.saturating_add(weight) > self.capacity_bytes {
            return;
        }
        self.stats.inserts.fetch_add(1, Ordering::Relaxed);
        let seq = inner.next_seq;
        inner.next_seq += 1;
        inner.order.insert((key.manifest_version, seq), key.clone());
        inner.map.insert(key, (view, seq));
        inner.used_bytes = inner.used_bytes.saturating_add(weight);
    }

    /// Eagerly drop every entry belonging to `namespace` (the namespace
    /// prefix embedded in [`NodeCacheKey::namespace`]). Called when a
    /// multi-tenant host evicts a namespace — its entries in the shared
    /// cache are dead weight (a later reopen continues the same manifest
    /// lineage, so leftover entries would still be CORRECT; this is a
    /// memory-reclaim, not a correctness, operation).
    pub fn prune_namespace(&self, namespace: &str) {
        let inner = &mut *self.inner.lock().unwrap();
        let victims: Vec<(NodeCacheKey, u64)> = inner
            .map
            .iter()
            .filter(|(k, _)| k.namespace.as_ref() == namespace)
            .map(|(k, (_, seq))| (k.clone(), *seq))
            .collect();
        for (key, seq) in victims {
            inner.order.remove(&(key.manifest_version, seq));
            if let Some((view, _)) = inner.map.remove(&key) {
                inner.used_bytes = inner.used_bytes.saturating_sub(entry_weight(&key, &view));
            }
        }
        shrink_map_if_sparse(inner);
    }

    /// Drop every cached node view while preserving counters and capacity.
    ///
    /// Cache contents are never authoritative, so process-level memory
    /// pressure may call this without changing query semantics.
    pub fn clear(&self) {
        let inner = &mut *self.inner.lock().unwrap();
        // `HashMap::clear` retains its peak bucket allocation. Memory-pressure
        // reclamation must return that backing storage too, while the
        // configured logical byte ceiling remains unchanged.
        inner.map = HashMap::new();
        inner.order = BTreeMap::new();
        inner.used_bytes = 0;
    }

    /// Count of entries whose key belongs to `namespace`. Observability +
    /// test probe for namespace isolation and [`Self::prune_namespace`].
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

fn shrink_map_if_sparse(inner: &mut Inner) {
    if inner.map.capacity() > 64 && inner.map.len().saturating_mul(2) < inner.map.capacity() {
        inner.map.shrink_to_fit();
    }
}

/// Budget weight of one cache entry: the view estimate plus the key's own
/// heap footprint. Charge the namespace allocation once per entry even though
/// keys from one snapshot normally share it through `Arc<str>`. That
/// conservative overcount is what bounds adversarial multi-tenant churn where
/// every entry arrives with a distinct, long namespace allocation.
fn entry_weight(key: &NodeCacheKey, view: &CachedNodeView) -> usize {
    const INDEX_OVERHEAD_BYTES: usize = 256;
    approx_size(view)
        // The key is owned once by the HashMap and once by the BTreeMap order
        // index. String::clone allocates a second label buffer; Arc<str>
        // namespace clones share their backing allocation, charged once below.
        .saturating_add(key.label.capacity().saturating_mul(2))
        .saturating_add(key.namespace.len())
        .saturating_add(std::mem::size_of::<NodeCacheKey>().saturating_mul(2))
        // One HashMap bucket plus one BTreeMap node, load-factor slack and
        // allocator headers. Deliberately higher than payload-only estimates.
        .saturating_add(INDEX_OVERHEAD_BYTES)
}

/// Conservative size estimate for a [`CachedNodeView`]. Counts labels +
/// property names and recursively-owned property values.
fn approx_size(view: &CachedNodeView) -> usize {
    const BTREE_ENTRY_OVERHEAD: usize = 96;
    match view {
        None => 32, // overhead allowance for cached-miss
        Some(v) => {
            let labels = v.labels.iter().fold(0usize, |sum, label| {
                sum.saturating_add(label.capacity())
                    .saturating_add(BTREE_ENTRY_OVERHEAD)
            });
            let properties = v.properties.iter().fold(0usize, |sum, (key, value)| {
                sum.saturating_add(key.capacity())
                    .saturating_add(value_deep_size(value))
                    .saturating_add(BTREE_ENTRY_OVERHEAD)
            });
            std::mem::size_of::<NodeView>()
                .saturating_add(labels)
                .saturating_add(properties)
                .saturating_add(128)
        }
    }
}

fn value_deep_size(value: &Value) -> usize {
    const BTREE_ENTRY_OVERHEAD: usize = 96;
    let owned = match value {
        Value::Null
        | Value::Bool(_)
        | Value::I64(_)
        | Value::F64(_)
        | Value::Date(_)
        | Value::DateTime(_) => 0,
        Value::Str(value) => value.capacity(),
        Value::Bytes(value) => value.capacity(),
        Value::Vec(value) => value.capacity().saturating_mul(std::mem::size_of::<f32>()),
        Value::VecI8 { codes, .. } => codes.capacity().saturating_mul(std::mem::size_of::<i8>()),
        Value::List(values) => values
            .capacity()
            .saturating_mul(std::mem::size_of::<Value>())
            .saturating_add(values.iter().fold(0usize, |sum, value| {
                sum.saturating_add(value_deep_size(value))
            })),
        Value::Map(values) => values.iter().fold(0usize, |sum, (key, value)| {
            sum.saturating_add(key.capacity())
                .saturating_add(value_deep_size(value))
                .saturating_add(BTREE_ENTRY_OVERHEAD)
        }),
    };
    std::mem::size_of::<Value>().saturating_add(owned)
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
            labels: BTreeSet::from(["Person".to_string()]),
            properties: props,
            lsn: 10,
            schema_version: 1,
        }
    }

    const NS: &str = "tenants/acme";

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
        assert!(c
            .get(&NodeCacheKey::new(NS, 1, "Person", nid(3)))
            .is_none());
        // Replacing an entry that is already there still works when full.
        c.insert_without_eviction(one.clone(), None);
        assert!(matches!(c.get(&one), Some(None)));
        assert!(c.used_bytes() <= c.capacity_bytes());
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
        assert!(c.inner.lock().unwrap().map.capacity() > 0);

        c.clear();
        assert_eq!(c.entries(), 0);
        assert_eq!(c.used_bytes(), 0);
        assert_eq!(c.capacity_bytes(), 1024 * 1024);
        assert_eq!(
            c.inner.lock().unwrap().map.capacity(),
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

        let inner = c.inner.lock().unwrap();
        let recomputed = inner.map.iter().fold(0usize, |total, (key, (view, _))| {
            total.saturating_add(entry_weight(key, view))
        });
        assert_eq!(inner.used_bytes, recomputed);
        assert_eq!(inner.map.len(), inner.order.len());
        assert!(inner.used_bytes <= c.capacity_bytes());
        assert!(
            inner.map.len() <= 3,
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
        assert!(c.inner.lock().unwrap().map.capacity() > 64);

        c.insert(
            NodeCacheKey::new(
                format!("tenants/{}", "x".repeat(capacity / 2)),
                10_000,
                "L",
                nid(255),
            ),
            None,
        );

        let inner = c.inner.lock().unwrap();
        assert!(inner.used_bytes <= capacity);
        assert!(
            inner.map.capacity() <= inner.map.len().saturating_mul(2).max(64),
            "eviction must not retain a bucket table sized for the old entry count"
        );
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
