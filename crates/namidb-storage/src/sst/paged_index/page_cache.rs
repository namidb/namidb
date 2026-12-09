//! Decoded paged-index pages kept in memory (3.7).
//!
//! A point probe of a paged sidecar ([`super::probe_source`]) used to read
//! the 64-byte header and every page on its search path through the range
//! cache, check each page's CRC and parse every entry of it into owned keys
//! and values, only to binary-search one key. An anchor lookup by a unique
//! id paid that on every statement.
//!
//! This cache keeps, per immutable sidecar object (its location and pinned
//! generation), the decoded header and the pages already validated once: the
//! page bytes plus the offset of each entry, so a probe walks the tree with
//! no read, no checksum and no allocation per entry. Small external values
//! (the postings of a unique or selective key) are kept too, checksum-verified
//! on the read that filled them. Nothing on disk changes, and a probe served
//! from here answers exactly what the paged read answers: the same entry
//! search (the leaf binary search is the same comparator over the same
//! entries, an internal page uses a binary search only when its keys were
//! found ordered when it was decoded) and the same external value bytes.
//!
//! The budget is a share of the range-page tier of `NAMIDB_CACHE_MAX_BYTES`
//! (see [`crate::cache_budget::CacheCapacities::index_page_capacity_bytes`]),
//! counted in the shared-cache usage and released by the memory guard's
//! reclaim. Pages are evicted per shard by a clock sweep. Only sources that
//! may use the shared range cache (a real generation pin) are cached.
//! `NAMIDB_INDEX_PAGE_CACHE=0` takes the paged read always.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock, RwLock};

use bytes::Bytes;

use super::{Header, PagedFormat, PagedIndexKind, PAGE_HEADER_SIZE, PAGE_INTERNAL, PAGE_LEAF};

/// Environment switch; `0` / `off` / `false` reads every probe through the
/// paged range reads.
pub const INDEX_PAGE_CACHE_ENV: &str = "NAMIDB_INDEX_PAGE_CACHE";

/// External values longer than this are read through the range cache.
pub(super) const VALUE_CACHE_MAX_BYTES: usize = 512;

const SHARDS: usize = 32;
/// Objects remembered at most; past it the cache starts over.
const MAX_OBJECTS: usize = 64 * 1024;
/// Bookkeeping charged per cached entry on top of its bytes.
const ENTRY_OVERHEAD: usize = 96;

static HITS: AtomicU64 = AtomicU64::new(0);
static MISSES: AtomicU64 = AtomicU64::new(0);
static BYTES: AtomicUsize = AtomicUsize::new(0);

static OVERRIDE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// Whether the environment leaves the cache on (it is on unless
/// `NAMIDB_INDEX_PAGE_CACHE=0`). Sampled once.
pub fn index_page_cache_env_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| !crate::background::env_flag_off(INDEX_PAGE_CACHE_ENV))
}

/// Force the cache on or off for the whole process (`None` = environment).
/// For tests and benchmarks.
pub fn set_index_page_cache_for_tests(enabled: Option<bool>) {
    OVERRIDE.store(
        match enabled {
            None => 0,
            Some(true) => 1,
            Some(false) => 2,
        },
        Ordering::Relaxed,
    );
}

fn budget_bytes() -> usize {
    match OVERRIDE.load(Ordering::Relaxed) {
        2 => return 0,
        1 => {
            let planned =
                crate::cache_budget::shared_cache_capacities().index_page_capacity_bytes();
            return if planned == 0 {
                64 * 1024 * 1024
            } else {
                planned
            };
        }
        _ => {}
    }
    if !index_page_cache_env_enabled() {
        return 0;
    }
    crate::cache_budget::shared_cache_capacities().index_page_capacity_bytes()
}

/// `(probes answered entirely from the cache, probes that read at least one
/// header, page or value)` since process start.
pub fn index_page_cache_counts() -> (u64, u64) {
    (HITS.load(Ordering::Relaxed), MISSES.load(Ordering::Relaxed))
}

/// Bytes the cache holds now.
pub fn index_page_cache_bytes() -> usize {
    BYTES.load(Ordering::Relaxed)
}

/// Drop every cached page (memory-guard reclaim).
pub fn clear_index_page_cache() {
    let cache = cache();
    cache.objects.write().unwrap().clear();
    for shard in &cache.shards {
        let mut shard = shard.lock().unwrap();
        let freed = shard.bytes;
        shard.entries.clear();
        shard.bytes = 0;
        BYTES.fetch_sub(freed, Ordering::Relaxed);
    }
}

pub(super) fn record_probe(served_from_cache: bool) {
    if served_from_cache {
        HITS.fetch_add(1, Ordering::Relaxed);
    } else {
        MISSES.fetch_add(1, Ordering::Relaxed);
    }
}

/// One validated page: its bytes and where each entry starts.
#[derive(Debug)]
pub(super) struct DecodedPage {
    kind: PagedIndexKind,
    format: PagedFormat,
    leaf: bool,
    /// Internal pages only: whether the separator keys are non-decreasing,
    /// so a binary search finds the same child as the linear scan.
    ordered: bool,
    bytes: Bytes,
    offsets: Box<[u16]>,
}

/// A matched leaf entry's value.
pub(super) enum FoundValue<'a> {
    Inline(&'a [u8]),
    External(u64, u32, Option<u32>),
}

impl DecodedPage {
    /// Build from a page already validated and parsed by the paged read's
    /// own parser (`parse_internal` / `parse_leaf`), so every error stays
    /// that parser's. Entry offsets are recomputed with the same layout.
    pub(super) fn from_validated(
        page: &[u8],
        kind: PagedIndexKind,
        format: PagedFormat,
    ) -> Option<Self> {
        let leaf = match page.first().copied()? {
            PAGE_LEAF => true,
            PAGE_INTERNAL => false,
            _ => return None,
        };
        let count = u32::from_le_bytes(page.get(4..8)?.try_into().ok()?) as usize;
        let mut offsets = Vec::with_capacity(count);
        let mut offset = PAGE_HEADER_SIZE;
        for _ in 0..count {
            offsets.push(u16::try_from(offset).ok()?);
            let key_len =
                u16::from_le_bytes(page.get(offset..offset + 2)?.try_into().ok()?) as usize;
            offset = offset.checked_add(2 + key_len)?;
            if leaf {
                if kind.external_values() {
                    offset += 8 + 4 + if format == PagedFormat::V2 { 4 } else { 0 };
                } else {
                    let value_len =
                        u16::from_le_bytes(page.get(offset..offset + 2)?.try_into().ok()?) as usize;
                    offset = offset.checked_add(2 + value_len)?;
                }
            } else {
                offset += 4;
            }
            if offset > page.len() {
                return None;
            }
        }
        let mut decoded = Self {
            kind,
            format,
            leaf,
            ordered: true,
            // A private copy: the read may be a slice of a larger cached
            // block, which this entry must not keep alive.
            bytes: Bytes::copy_from_slice(page),
            offsets: offsets.into_boxed_slice(),
        };
        if !leaf {
            decoded.ordered =
                (1..decoded.offsets.len()).all(|i| decoded.key(i - 1) <= decoded.key(i));
        }
        Some(decoded)
    }

    fn weight(&self) -> usize {
        self.bytes
            .len()
            .saturating_add(self.offsets.len() * 2)
            .saturating_add(ENTRY_OVERHEAD)
    }

    pub(super) fn is_leaf(&self) -> bool {
        self.leaf
    }

    pub(super) fn len(&self) -> usize {
        self.offsets.len()
    }

    fn key_at(&self, offset: u16) -> &[u8] {
        let offset = offset as usize;
        let len = u16::from_le_bytes([self.bytes[offset], self.bytes[offset + 1]]) as usize;
        &self.bytes[offset + 2..offset + 2 + len]
    }

    fn key(&self, index: usize) -> &[u8] {
        self.key_at(self.offsets[index])
    }

    fn after_key(&self, index: usize) -> usize {
        let offset = self.offsets[index] as usize;
        let len = u16::from_le_bytes([self.bytes[offset], self.bytes[offset + 1]]) as usize;
        offset + 2 + len
    }

    fn u32_at(&self, offset: usize) -> u32 {
        u32::from_le_bytes(self.bytes[offset..offset + 4].try_into().unwrap())
    }

    /// The child an internal page sends `key` to: the first separator at
    /// least `key`, else the last child; `None` for an empty page.
    pub(super) fn child_for(&self, key: &[u8]) -> Option<u32> {
        if self.offsets.is_empty() {
            return None;
        }
        let index = if self.ordered {
            self.offsets
                .partition_point(|offset| self.key_at(*offset) < key)
        } else {
            (0..self.offsets.len())
                .find(|&i| key <= self.key(i))
                .unwrap_or(self.offsets.len())
        };
        let index = index.min(self.offsets.len() - 1);
        Some(self.u32_at(self.after_key(index)))
    }

    /// A leaf page's entry for `key`, found by the same binary search the
    /// parsed page uses (the standard slice search over a slice of the same
    /// length with the same comparisons).
    pub(super) fn find(&self, key: &[u8]) -> Option<FoundValue<'_>> {
        let found = self
            .offsets
            .binary_search_by(|offset| self.key_at(*offset).cmp(key))
            .ok()?;
        let at = self.after_key(found);
        if self.kind.external_values() {
            let offset = u64::from_le_bytes(self.bytes[at..at + 8].try_into().unwrap());
            let len = self.u32_at(at + 8);
            let checksum = (self.format == PagedFormat::V2).then(|| self.u32_at(at + 12));
            Some(FoundValue::External(offset, len, checksum))
        } else {
            let len = u16::from_le_bytes([self.bytes[at], self.bytes[at + 1]]) as usize;
            Some(FoundValue::Inline(&self.bytes[at + 2..at + 2 + len]))
        }
    }

    pub(super) fn matches(&self, kind: PagedIndexKind, format: PagedFormat) -> bool {
        self.kind == kind && self.format == format
    }
}

// ── The store ────────────────────────────────────────────────────────

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Slot {
    Header(u64),
    Page(u64),
    Value(u64),
}

#[derive(Clone)]
enum Cached {
    Header(Arc<Header>),
    Page(Arc<DecodedPage>),
    /// A complete external value: its declared length equals these bytes.
    Value(Bytes),
}

impl Cached {
    fn weight(&self) -> usize {
        match self {
            Cached::Header(_) => std::mem::size_of::<Header>() + ENTRY_OVERHEAD,
            Cached::Page(page) => page.weight(),
            Cached::Value(bytes) => bytes.len() + ENTRY_OVERHEAD,
        }
    }
}

struct Entry {
    value: Cached,
    weight: usize,
    referenced: AtomicBool,
}

#[derive(Default)]
struct Shard {
    entries: HashMap<(u64, Slot), Entry>,
    bytes: usize,
}

struct Cache {
    /// store scope and location → (generation, object number). A different
    /// generation at the same location is a different object, and so is the
    /// same location in another store: generations are unique only within
    /// one store (the range cache scopes its keys the same way).
    objects: RwLock<HashMap<String, Vec<(crate::range_cache::PinnedObjectGeneration, u64)>>>,
    next_object: AtomicU64,
    shards: Vec<Mutex<Shard>>,
}

fn cache() -> &'static Cache {
    static CACHE: OnceLock<Cache> = OnceLock::new();
    CACHE.get_or_init(|| Cache {
        objects: RwLock::new(HashMap::new()),
        next_object: AtomicU64::new(1),
        shards: (0..SHARDS).map(|_| Mutex::new(Shard::default())).collect(),
    })
}

fn shard_of(object: u64, slot: Slot) -> usize {
    let raw = match slot {
        Slot::Header(offset) => offset ^ 0x9e37_79b9,
        Slot::Page(offset) => offset,
        Slot::Value(offset) => offset ^ 0x7f4a_7c15,
    };
    let mixed = (raw ^ object.rotate_left(29)).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    (mixed >> 32) as usize % SHARDS
}

/// The cache's handle on one immutable object, for the length of a probe.
pub(super) struct ObjectPages {
    object: u64,
    budget: usize,
    /// Whether any part of the probe was read rather than served.
    pub(super) missed: bool,
}

impl ObjectPages {
    /// The handle for `source`, or `None` when the cache is off or the
    /// source has no generation pin the shared range cache would accept.
    pub(super) fn for_source(source: &crate::range_cache::PinnedObjectRangeSource) -> Option<Self> {
        let budget = budget_bytes();
        if budget == 0 || !source.has_range_cache() {
            return None;
        }
        let location = format!("{}|{}", source.store_scope(), source.location().as_ref());
        let location = location.as_str();
        let generation = source.generation();
        let cache = cache();
        if let Some(found) = cache
            .objects
            .read()
            .unwrap()
            .get(location)
            .and_then(|known| known.iter().find(|(g, _)| g == generation))
            .map(|(_, object)| *object)
        {
            return Some(Self {
                object: found,
                budget,
                missed: false,
            });
        }
        let mut objects = cache.objects.write().unwrap();
        if objects.len() >= MAX_OBJECTS {
            drop(objects);
            clear_index_page_cache();
            objects = cache.objects.write().unwrap();
        }
        let known = objects.entry(location.to_string()).or_default();
        let object = match known.iter().find(|(g, _)| g == generation) {
            Some((_, object)) => *object,
            None => {
                let object = cache.next_object.fetch_add(1, Ordering::Relaxed);
                known.push((generation.clone(), object));
                object
            }
        };
        Some(Self {
            object,
            budget,
            missed: false,
        })
    }

    fn get(&self, slot: Slot) -> Option<Cached> {
        let shard = cache().shards[shard_of(self.object, slot)].lock().unwrap();
        let entry = shard.entries.get(&(self.object, slot))?;
        entry.referenced.store(true, Ordering::Relaxed);
        Some(entry.value.clone())
    }

    fn insert(&self, slot: Slot, value: Cached) {
        let weight = value.weight();
        let shard_budget = self.budget / SHARDS;
        if weight > shard_budget {
            return;
        }
        let mut shard = cache().shards[shard_of(self.object, slot)].lock().unwrap();
        if shard.entries.contains_key(&(self.object, slot)) {
            return;
        }
        if shard.bytes + weight > shard_budget {
            // Clock sweep: entries read since the last sweep get a second
            // chance; the rest go until an eighth of the shard is free.
            let target = shard_budget - shard_budget / 8;
            let target = target.saturating_sub(weight);
            let mut freed = 0usize;
            let mut over = shard.bytes.saturating_sub(target);
            for pass in 0..2 {
                if over == 0 {
                    break;
                }
                shard.entries.retain(|_, entry| {
                    if over == 0 {
                        return true;
                    }
                    if pass == 0 && entry.referenced.swap(false, Ordering::Relaxed) {
                        return true;
                    }
                    over = over.saturating_sub(entry.weight);
                    freed += entry.weight;
                    false
                });
            }
            shard.bytes -= freed;
            BYTES.fetch_sub(freed, Ordering::Relaxed);
        }
        shard.bytes += weight;
        BYTES.fetch_add(weight, Ordering::Relaxed);
        shard.entries.insert(
            (self.object, slot),
            Entry {
                value,
                weight,
                referenced: AtomicBool::new(false),
            },
        );
    }

    pub(super) fn header(&self, base_offset: u64) -> Option<Arc<Header>> {
        match self.get(Slot::Header(base_offset))? {
            Cached::Header(header) => Some(header),
            _ => None,
        }
    }

    pub(super) fn keep_header(&self, base_offset: u64, header: Header) {
        self.insert(Slot::Header(base_offset), Cached::Header(Arc::new(header)));
    }

    pub(super) fn page(
        &self,
        offset: u64,
        kind: PagedIndexKind,
        format: PagedFormat,
    ) -> Option<Arc<DecodedPage>> {
        match self.get(Slot::Page(offset))? {
            Cached::Page(page) if page.matches(kind, format) => Some(page),
            _ => None,
        }
    }

    pub(super) fn keep_page(&self, offset: u64, page: Arc<DecodedPage>) {
        self.insert(Slot::Page(offset), Cached::Page(page));
    }

    /// The complete external value starting at `offset`, when cached with
    /// exactly `len` bytes.
    pub(super) fn value(&self, offset: u64, len: u32) -> Option<Bytes> {
        match self.get(Slot::Value(offset))? {
            Cached::Value(bytes) if bytes.len() == len as usize => Some(bytes),
            _ => None,
        }
    }

    pub(super) fn keep_value(&self, offset: u64, bytes: &[u8]) {
        if bytes.len() <= VALUE_CACHE_MAX_BYTES {
            self.insert(
                Slot::Value(offset),
                Cached::Value(Bytes::copy_from_slice(bytes)),
            );
        }
    }
}
