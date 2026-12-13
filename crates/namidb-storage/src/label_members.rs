//! Label membership of node SSTs held in memory (3.7).
//!
//! Every node SST carries a label sidecar: a paged B+tree of `(LabelId,
//! NodeId)` keys that lists, for each label, the ids of the SST's live rows
//! carrying it. A membership proof ("which of these endpoints are a
//! `Person`?") used to walk that tree for every batch of ids: a header and
//! footer validation, then one root-to-leaf path per group of ids, every page
//! fetched through the range cache and checked with a CRC each time.
//!
//! This module keeps, per `(label sidecar, label)`, the label's ids as one
//! sorted array decoded once from the same sidecar, so a proof is a binary
//! search in memory. Nothing new is written: the array is a pure function of
//! an immutable object, keyed by the sidecar's path and the SST id, so a
//! commit that does not replace the SST keeps it. Callers keep resolving
//! versions exactly as before (memtable first, newer SSTs before older
//! ones); only the question "does this SST's sidecar list this id under this
//! label" is answered from memory instead of from pages.
//!
//! Loading reads every leaf page of the label, checks each page as the paged
//! path does and requires exactly the manifest's per-label count; anything
//! else keeps the paged path. A label of at most [`INLINE_LOAD_MAX`] ids is
//! loaded by the request that needs it (a few pages, about what one batched
//! probe reads); a larger one is loaded by a background task, and requests
//! keep the paged path until it lands, as the adjacency tier does.
//!
//! The arrays live in one process-wide cache whose byte budget is a share of
//! the graph-topology (adjacency) tier inside `NAMIDB_CACHE_MAX_BYTES`
//! ([`crate::cache_budget::CacheCapacities::label_member_capacity_bytes`]),
//! evicted least recently used first. `NAMIDB_LABEL_MEMBERS=0` turns the
//! route off (every proof reads the sidecar pages, as in 3.6), and so does
//! turning the adjacency tier off.

use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicU64, AtomicU8, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use crate::error::{Error, Result};
use crate::range_cache::PinnedObjectRangeSource;

/// Environment switch; `0` / `off` / `false` / `no` keeps every membership
/// proof on the paged sidecar.
pub const LABEL_MEMBERS_ENV: &str = "NAMIDB_LABEL_MEMBERS";

/// Labels with at most this many ids in an SST are loaded by the request
/// that first needs them; larger ones in the background.
pub const INLINE_LOAD_MAX: u64 = 16 * 1024;

/// Ids read per leaf walk while loading.
const LOAD_PAGE_IDS: usize = 64 * 1024;

/// At most this many background loads run at once.
const MAX_BACKGROUND_LOADS: usize = 2;

/// Bound on the bookkeeping sets (in-flight and rejected keys).
const BOOKKEEPING_MAX: usize = 4096;

/// Test override: 0 = environment, 1 = on, 2 = off.
static OVERRIDE: AtomicU8 = AtomicU8::new(0);

/// Force the route on or off in tests (`None` restores the environment).
pub fn set_label_members_for_tests(enabled: Option<bool>) {
    OVERRIDE.store(
        match enabled {
            None => 0,
            Some(true) => 1,
            Some(false) => 2,
        },
        Ordering::Relaxed,
    );
    if enabled == Some(false) {
        clear_label_members();
    }
}

/// Whether the `NAMIDB_LABEL_MEMBERS` switch allows the route (read once).
pub fn label_members_env_enabled() -> bool {
    static ENV: OnceLock<bool> = OnceLock::new();
    *ENV.get_or_init(|| match std::env::var(LABEL_MEMBERS_ENV) {
        Err(_) => true,
        Ok(value) => !matches!(
            value.trim().to_ascii_lowercase().as_str(),
            "0" | "off" | "false" | "no"
        ),
    })
}

/// Whether membership proofs may use (and load) in-memory label arrays.
pub fn label_members_enabled() -> bool {
    let allowed = match OVERRIDE.load(Ordering::Relaxed) {
        1 => true,
        2 => false,
        _ => label_members_env_enabled(),
    };
    allowed && capacity_bytes() > 0
}

fn capacity_bytes() -> usize {
    crate::cache_budget::shared_cache_capacities().label_member_capacity_bytes()
}

/// The ids one label has in one node SST's sidecar, sorted ascending.
#[derive(Debug)]
pub struct LabelMembers {
    /// Big-endian `u128` of each 16-byte id: the integer order equals the
    /// byte order of the ids, which is the sidecar's key order.
    ids: Box<[u128]>,
}

impl LabelMembers {
    /// Build from ids in strictly ascending order (as a sidecar lists them).
    pub(crate) fn from_sorted(ids: Vec<[u8; 16]>) -> Result<Self> {
        let ids: Box<[u128]> = ids.into_iter().map(u128::from_be_bytes).collect();
        if ids.windows(2).any(|pair| pair[0] >= pair[1]) {
            return Err(Error::invariant(
                "label sidecar ids are not strictly ascending",
            ));
        }
        Ok(Self { ids })
    }

    /// Whether the sidecar lists `id` under this label.
    #[inline]
    pub fn contains(&self, id: &[u8; 16]) -> bool {
        self.ids.binary_search(&u128::from_be_bytes(*id)).is_ok()
    }

    /// Number of ids.
    pub fn len(&self) -> usize {
        self.ids.len()
    }

    /// Whether the label has no ids here.
    pub fn is_empty(&self) -> bool {
        self.ids.is_empty()
    }

    /// The ids strictly after `after` (all of them for `None`), in order.
    pub fn ids_after(&self, after: Option<[u8; 16]>) -> impl Iterator<Item = [u8; 16]> + '_ {
        let start = after.map_or(0, |after| {
            let after = u128::from_be_bytes(after);
            self.ids.partition_point(|id| *id <= after)
        });
        self.ids[start..].iter().map(|id| id.to_be_bytes())
    }

    /// Bytes this array holds.
    pub fn weight(&self) -> usize {
        self.ids.len() * std::mem::size_of::<u128>() + 64
    }
}

/// Identity of one label array: the sidecar object (namespace-qualified
/// path, unique per SST), the SST id it is bound to, and the label.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(crate) struct MembersKey {
    pub sidecar: Arc<str>,
    pub sst_id: [u8; 16],
    pub label_id: u32,
}

struct Resident {
    members: Arc<LabelMembers>,
    weight: usize,
    last_use: u64,
}

#[derive(Default)]
struct Cache {
    map: HashMap<MembersKey, Resident>,
    bytes: usize,
    tick: u64,
    loading: HashSet<MembersKey>,
    rejected: HashSet<MembersKey>,
}

impl Cache {
    fn get(&mut self, key: &MembersKey) -> Option<Arc<LabelMembers>> {
        self.tick += 1;
        let tick = self.tick;
        self.map.get_mut(key).map(|resident| {
            resident.last_use = tick;
            resident.members.clone()
        })
    }

    fn insert(&mut self, key: MembersKey, members: Arc<LabelMembers>, budget: usize) -> bool {
        let weight = members.weight();
        if weight > budget {
            return false;
        }
        if let Some(previous) = self.map.remove(&key) {
            self.bytes = self.bytes.saturating_sub(previous.weight);
        }
        while self.bytes.saturating_add(weight) > budget {
            let Some(victim) = self
                .map
                .iter()
                .min_by_key(|(_, resident)| resident.last_use)
                .map(|(key, _)| key.clone())
            else {
                break;
            };
            if let Some(evicted) = self.map.remove(&victim) {
                self.bytes = self.bytes.saturating_sub(evicted.weight);
                STATS.evictions.fetch_add(1, Ordering::Relaxed);
            }
        }
        self.tick += 1;
        self.bytes = self.bytes.saturating_add(weight);
        self.map.insert(
            key,
            Resident {
                members,
                weight,
                last_use: self.tick,
            },
        );
        true
    }
}

fn cache() -> &'static Mutex<Cache> {
    static CACHE: OnceLock<Mutex<Cache>> = OnceLock::new();
    CACHE.get_or_init(Default::default)
}

#[derive(Default)]
struct Stats {
    hits: AtomicU64,
    ids_answered: AtomicU64,
    loads: AtomicU64,
    background_loads: AtomicU64,
    load_failures: AtomicU64,
    evictions: AtomicU64,
}

static STATS: Stats = Stats {
    hits: AtomicU64::new(0),
    ids_answered: AtomicU64::new(0),
    loads: AtomicU64::new(0),
    background_loads: AtomicU64::new(0),
    load_failures: AtomicU64::new(0),
    evictions: AtomicU64::new(0),
};

/// Counters of the in-memory label route since process start.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct LabelMemberStats {
    /// Probes (one SST, one label, a batch of ids) answered from memory.
    pub hits: u64,
    /// Ids those probes answered.
    pub ids_answered: u64,
    /// Arrays loaded (inline or in the background).
    pub loads: u64,
    /// Of `loads`, the ones started in the background.
    pub background_loads: u64,
    /// Loads that failed a check and left the paged path in charge.
    pub load_failures: u64,
    /// Arrays evicted to stay within the budget.
    pub evictions: u64,
    /// Bytes resident now.
    pub resident_bytes: u64,
    /// Arrays resident now.
    pub resident_arrays: u64,
}

/// Snapshot of the counters.
pub fn label_member_stats() -> LabelMemberStats {
    let (resident_bytes, resident_arrays) = cache()
        .lock()
        .map(|cache| (cache.bytes as u64, cache.map.len() as u64))
        .unwrap_or_default();
    LabelMemberStats {
        hits: STATS.hits.load(Ordering::Relaxed),
        ids_answered: STATS.ids_answered.load(Ordering::Relaxed),
        loads: STATS.loads.load(Ordering::Relaxed),
        background_loads: STATS.background_loads.load(Ordering::Relaxed),
        load_failures: STATS.load_failures.load(Ordering::Relaxed),
        evictions: STATS.evictions.load(Ordering::Relaxed),
        resident_bytes,
        resident_arrays,
    }
}

/// Bytes resident in the label-membership cache.
pub fn label_members_cache_bytes() -> usize {
    cache().lock().map(|cache| cache.bytes).unwrap_or(0)
}

/// Drop every resident array (the memory guard's reclaim, tests).
pub fn clear_label_members() {
    if let Ok(mut cache) = cache().lock() {
        cache.map.clear();
        cache.bytes = 0;
        cache.rejected.clear();
    }
}

/// Count `ids` answered from memory by one probe.
pub(crate) fn record_hit(ids: usize) {
    STATS.hits.fetch_add(1, Ordering::Relaxed);
    STATS.ids_answered.fetch_add(ids as u64, Ordering::Relaxed);
}

/// The resident array for `key`, if any.
pub(crate) fn resident(key: &MembersKey) -> Option<Arc<LabelMembers>> {
    cache().lock().ok()?.get(key)
}

/// What the paged sidecar must prove for a load: the SST it is bound to,
/// the manifest's per-label counts and total.
#[derive(Debug, Clone)]
pub(crate) struct LoadBinding {
    pub per_label_counts: Vec<(u32, u64)>,
    pub posting_count: u64,
    /// The label's count in `per_label_counts`.
    pub expected: u64,
}

/// Read every id of `key.label_id` from the sidecar behind `source`. `None`
/// when the sidecar does not prove exactly `binding.expected` ids.
pub(crate) async fn load(
    source: &PinnedObjectRangeSource,
    key: &MembersKey,
    binding: &LoadBinding,
) -> Result<Option<LabelMembers>> {
    let mut ids: Vec<[u8; 16]> = Vec::with_capacity(usize::try_from(binding.expected).unwrap_or(0));
    let mut after = None;
    loop {
        let (page, stats) = crate::sst::paged_index::page_label_ids_from_source(
            source,
            key.label_id,
            after,
            LOAD_PAGE_IDS,
            key.sst_id,
            &binding.per_label_counts,
        )
        .await?;
        if stats.index_entries != binding.posting_count {
            return Ok(None);
        }
        ids.extend_from_slice(&page.ids);
        if ids.len() as u64 > binding.expected {
            return Ok(None);
        }
        match page.next_after {
            Some(next) if !page.ids.is_empty() => after = Some(next),
            Some(_) => return Ok(None),
            None => break,
        }
    }
    if ids.len() as u64 != binding.expected {
        return Ok(None);
    }
    LabelMembers::from_sorted(ids).map(Some)
}

/// Load `key` now and keep it. `None` when it does not fit or fails a check
/// (the caller keeps the paged path).
pub(crate) async fn load_inline(
    source: &PinnedObjectRangeSource,
    key: MembersKey,
    binding: &LoadBinding,
) -> Result<Option<Arc<LabelMembers>>> {
    match load(source, &key, binding).await {
        Ok(Some(members)) => {
            STATS.loads.fetch_add(1, Ordering::Relaxed);
            let members = Arc::new(members);
            if let Ok(mut cache) = cache().lock() {
                cache.insert(key, members.clone(), capacity_bytes());
            }
            Ok(Some(members))
        }
        Ok(None) => {
            STATS.load_failures.fetch_add(1, Ordering::Relaxed);
            reject(key);
            Ok(None)
        }
        Err(error) => Err(error),
    }
}

fn reject(key: MembersKey) {
    if let Ok(mut cache) = cache().lock() {
        if cache.rejected.len() >= BOOKKEEPING_MAX {
            cache.rejected.clear();
        }
        cache.rejected.insert(key);
    }
}

/// Whether `key` failed a load check or cannot fit, so asking again is
/// pointless.
pub(crate) fn rejected(key: &MembersKey, expected: u64) -> bool {
    let weight = usize::try_from(expected)
        .unwrap_or(usize::MAX)
        .saturating_mul(std::mem::size_of::<u128>());
    weight > capacity_bytes()
        || cache()
            .lock()
            .map(|cache| cache.rejected.contains(key))
            .unwrap_or(true)
}

/// Start loading `key` in the background unless it is resident, loading,
/// rejected, or too many loads run. Needs a Tokio runtime; without one it
/// does nothing.
pub(crate) fn request_background_load(
    source: PinnedObjectRangeSource,
    key: MembersKey,
    binding: LoadBinding,
) {
    request_background_load_with(async move { Ok(source) }, key, binding);
}

/// [`request_background_load`] that also opens the sidecar (its HEAD) in
/// the background task, so the lookup that asks for the load makes no read
/// for it (rW12-1).
pub(crate) fn request_background_load_with<F>(open: F, key: MembersKey, binding: LoadBinding)
where
    F: std::future::Future<Output = Result<PinnedObjectRangeSource>> + Send + 'static,
{
    let Ok(handle) = tokio::runtime::Handle::try_current() else {
        return;
    };
    {
        let Ok(mut cache) = cache().lock() else {
            return;
        };
        if cache.map.contains_key(&key)
            || cache.loading.contains(&key)
            || cache.rejected.contains(&key)
            || cache.loading.len() >= MAX_BACKGROUND_LOADS
        {
            return;
        }
        cache.loading.insert(key.clone());
    }
    STATS.background_loads.fetch_add(1, Ordering::Relaxed);
    handle.spawn(async move {
        struct Loading(Option<MembersKey>);
        impl Drop for Loading {
            fn drop(&mut self) {
                if let (Some(key), Ok(mut cache)) = (self.0.take(), cache().lock()) {
                    cache.loading.remove(&key);
                }
            }
        }
        let _loading = Loading(Some(key.clone()));
        let source = match open.await {
            Ok(source) => source,
            Err(error) => {
                tracing::debug!(
                    %error,
                    "background label-membership load could not open the sidecar"
                );
                return;
            }
        };
        match load_inline(&source, key, &binding).await {
            Ok(_) => {}
            Err(error) => {
                tracing::debug!(
                    %error,
                    "background label-membership load failed; the paged sidecar keeps serving"
                );
            }
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    fn id(n: u8) -> [u8; 16] {
        let mut bytes = [0_u8; 16];
        bytes[0] = n;
        bytes[15] = n.wrapping_mul(7);
        bytes
    }

    #[test]
    fn members_answer_exactly_the_listed_ids() {
        let members = LabelMembers::from_sorted(vec![id(1), id(3), id(200)]).unwrap();
        assert!(members.contains(&id(1)));
        assert!(members.contains(&id(200)));
        assert!(!members.contains(&id(2)));
        assert!(!members.contains(&id(255)));
        let mut other = id(3);
        other[15] ^= 1;
        assert!(!members.contains(&other));
        assert_eq!(members.len(), 3);
        assert_eq!(
            members.ids_after(Some(id(1))).collect::<Vec<_>>(),
            vec![id(3), id(200)]
        );
        assert_eq!(
            members.ids_after(Some(id(2))).collect::<Vec<_>>(),
            vec![id(3), id(200)]
        );
        assert_eq!(members.ids_after(None).count(), 3);
        assert_eq!(members.ids_after(Some(id(200))).count(), 0);
    }

    #[test]
    fn unordered_or_duplicate_ids_are_refused() {
        assert!(LabelMembers::from_sorted(vec![id(3), id(1)]).is_err());
        assert!(LabelMembers::from_sorted(vec![id(3), id(3)]).is_err());
    }

    #[test]
    fn the_cache_evicts_the_least_recently_used_array_to_stay_in_budget() {
        let mut cache = Cache::default();
        let key = |label_id| MembersKey {
            sidecar: Arc::from("ns/a.lbl"),
            sst_id: [1; 16],
            label_id,
        };
        let members = || Arc::new(LabelMembers::from_sorted(vec![id(1), id(2)]).unwrap());
        let weight = members().weight();
        assert!(cache.insert(key(1), members(), weight * 2));
        assert!(cache.insert(key(2), members(), weight * 2));
        assert!(cache.get(&key(1)).is_some());
        assert!(cache.insert(key(3), members(), weight * 2));
        assert!(cache.get(&key(2)).is_none(), "least recently used goes");
        assert!(cache.get(&key(1)).is_some());
        assert!(cache.get(&key(3)).is_some());
        assert_eq!(cache.bytes, weight * 2);
        assert!(!cache.insert(key(4), members(), weight - 1), "never fits");
    }
}
