//! Resident decoded scan pages (3.8, tier `vector_scan_pages`).
//!
//! Every probed RaBitQ page used to be decoded again by every query: its code
//! block came from the range cache (a key hash and a shard lock), its CRC was
//! recomputed, and the page's centre was dequantized and rotated with the
//! query residual. A [`ScanPage`] is what a query needs from a page once that
//! work is done: the checksummed codes transposed for the FastScan kernel
//! ([`super::fastscan`]), the factors as `f32`, and the rotated centre (the
//! rotation is linear, so `P(q − c) = Pq − Pc` and the query is rotated once
//! per search instead of once per page).
//!
//! Each reader keeps one slot per page (no hashing: the page number indexes
//! it), charged to one process-wide byte budget,
//! `NAMIDB_VECTOR_SCAN_CACHE_BYTES` (default a sixteenth of
//! `NAMIDB_CACHE_MAX_BYTES`, in addition to it; `0` keeps none). When a new
//! page does not fit, a clock sweeps the slots of every open reader and
//! evicts pages not used since its last pass; a page that still does not
//! fit is decoded for the query and dropped after it. The memory guard's
//! cache reclamation empties the tier, and a reader's pages are released
//! with the reader.

use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock, Weak};

use super::fastscan::BLOCK_ROWS;

/// One page, decoded for scanning.
#[derive(Debug)]
pub(crate) struct ScanPage {
    pub(crate) rows: usize,
    /// Codes transposed in blocks of [`BLOCK_ROWS`] rows.
    pub(crate) codes: Vec<u8>,
    /// The factors `[a, b, e]` of each row, one array per factor, padded
    /// with zeros to whole blocks.
    pub(crate) additive: Vec<f32>,
    pub(crate) b: Vec<f32>,
    pub(crate) e: Vec<f32>,
    /// The page centre, rotated (`padded` values).
    pub(crate) rotated_center: Vec<f32>,
}

/// The factors of one block's rows.
pub(crate) struct BlockFactors<'a> {
    pub(crate) additive: &'a [f32; BLOCK_ROWS],
    pub(crate) b: &'a [f32; BLOCK_ROWS],
    pub(crate) e: &'a [f32; BLOCK_ROWS],
}

impl ScanPage {
    /// Bytes this page holds (what the tier charges).
    pub(crate) fn bytes(&self) -> usize {
        size_of::<Self>()
            + self.codes.capacity()
            + (self.additive.capacity() + self.b.capacity() + self.e.capacity()) * size_of::<f32>()
            + self.rotated_center.capacity() * size_of::<f32>()
    }

    /// [`Self::bytes`] of a page of `rows` rows decoded as
    /// [`super::RabitqIndex`] decodes it.
    pub(crate) fn bytes_for(rows: usize, code_bytes: usize, padded: usize) -> usize {
        let padded_rows = rows.div_ceil(BLOCK_ROWS) * BLOCK_ROWS;
        size_of::<Self>()
            + super::fastscan::transposed_len(rows, code_bytes)
            + 3 * padded_rows * size_of::<f32>()
            + padded * size_of::<f32>()
    }

    #[inline]
    pub(crate) fn block_factors(&self, block: usize) -> BlockFactors<'_> {
        let start = block * BLOCK_ROWS;
        fn array(values: &[f32], start: usize) -> &[f32; BLOCK_ROWS] {
            values[start..start + BLOCK_ROWS]
                .try_into()
                .expect("factor arrays are padded to whole blocks")
        }
        BlockFactors {
            additive: array(&self.additive, start),
            b: array(&self.b, start),
            e: array(&self.e, start),
        }
    }
}

/// Whether searches use the FastScan path (`NAMIDB_VECTOR_FASTSCAN`, default
/// on; `0`, `off` or `false` keeps the 3.7 per-page rotation and byte table).
pub(crate) fn fastscan_enabled() -> bool {
    #[cfg(test)]
    if let Some(enabled) = FASTSCAN_FOR_TESTS.with(std::cell::Cell::get) {
        return enabled;
    }
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("NAMIDB_VECTOR_FASTSCAN").map_or(true, |value| {
            !matches!(
                value.trim().to_ascii_lowercase().as_str(),
                "0" | "off" | "false"
            )
        })
    })
}

#[cfg(test)]
thread_local! {
    pub(crate) static FASTSCAN_FOR_TESTS: std::cell::Cell<Option<bool>> =
        const { std::cell::Cell::new(None) };
}

fn default_budget() -> usize {
    std::env::var("NAMIDB_VECTOR_SCAN_CACHE_BYTES")
        .ok()
        .and_then(|value| value.trim().parse().ok())
        .unwrap_or_else(|| crate::cache_budget::cache_max_bytes() / 16)
}

/// The process-wide budget, residency and counters of the tier.
pub(crate) struct ScanCache {
    budget: OnceLock<usize>,
    resident: AtomicUsize,
    hits: AtomicU64,
    misses: AtomicU64,
    evictions: AtomicU64,
    registry: Mutex<Registry>,
}

/// Every reader that ever held a page, and the clock hand over their slots.
struct Registry {
    readers: Vec<Weak<Slots>>,
    reader: usize,
    slot: usize,
}

impl ScanCache {
    pub(crate) const fn new() -> Self {
        Self {
            budget: OnceLock::new(),
            resident: AtomicUsize::new(0),
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
            evictions: AtomicU64::new(0),
            registry: Mutex::new(Registry {
                readers: Vec::new(),
                reader: 0,
                slot: 0,
            }),
        }
    }

    #[cfg(test)]
    pub(crate) fn with_budget(budget: usize) -> &'static Self {
        let cache: &'static Self = Box::leak(Box::new(Self::new()));
        let _ = cache.budget.set(budget);
        cache
    }

    pub(crate) fn budget(&self) -> usize {
        *self.budget.get_or_init(default_budget)
    }

    pub(crate) fn resident(&self) -> usize {
        self.resident.load(Ordering::Relaxed)
    }

    pub(crate) fn counts(&self) -> (u64, u64, u64) {
        (
            self.hits.load(Ordering::Relaxed),
            self.misses.load(Ordering::Relaxed),
            self.evictions.load(Ordering::Relaxed),
        )
    }

    /// Count one search's slot lookups.
    pub(crate) fn record(&self, hits: u64, misses: u64) {
        if hits > 0 {
            self.hits.fetch_add(hits, Ordering::Relaxed);
        }
        if misses > 0 {
            self.misses.fetch_add(misses, Ordering::Relaxed);
        }
    }

    fn registry(&self) -> std::sync::MutexGuard<'_, Registry> {
        self.registry
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    fn try_reserve(&self, bytes: usize, budget: usize) -> bool {
        let mut current = self.resident.load(Ordering::Relaxed);
        while current.saturating_add(bytes) <= budget {
            match self.resident.compare_exchange_weak(
                current,
                current + bytes,
                Ordering::Relaxed,
                Ordering::Relaxed,
            ) {
                Ok(_) => return true,
                Err(now) => current = now,
            }
        }
        false
    }

    /// Charge `bytes`, evicting pages not used since the clock last passed
    /// them; `false` (nothing charged) when they cannot be made to fit.
    fn reserve(&self, bytes: usize) -> bool {
        let budget = self.budget();
        if bytes > budget {
            return false;
        }
        if self.try_reserve(bytes, budget) {
            return true;
        }
        let mut registry = self.registry();
        registry.readers.retain(|reader| reader.strong_count() > 0);
        let slots: usize = registry
            .readers
            .iter()
            .filter_map(Weak::upgrade)
            .map(|reader| reader.slots.len())
            .sum();
        // Two passes: the first clears the use bits it finds set.
        let mut steps = 0usize;
        while steps <= slots.saturating_mul(2) {
            if self.try_reserve(bytes, budget) {
                return true;
            }
            let Some((reader, index)) = registry.advance() else {
                break;
            };
            steps += 1;
            let slot = &reader.slots[index];
            if slot.referenced.swap(false, Ordering::Relaxed) {
                continue;
            }
            let taken = slot
                .page
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .take();
            if let Some(page) = taken {
                let freed = page.bytes();
                reader.resident.fetch_sub(freed, Ordering::Relaxed);
                self.resident.fetch_sub(freed, Ordering::Relaxed);
                self.evictions.fetch_add(1, Ordering::Relaxed);
            }
        }
        self.try_reserve(bytes, budget)
    }

    /// Drop every resident page (memory-guard reclamation).
    pub(crate) fn clear(&self) {
        let registry = self.registry();
        for reader in registry.readers.iter().filter_map(Weak::upgrade) {
            for slot in reader.slots.iter() {
                let taken = slot
                    .page
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner())
                    .take();
                if let Some(page) = taken {
                    let freed = page.bytes();
                    reader.resident.fetch_sub(freed, Ordering::Relaxed);
                    self.resident.fetch_sub(freed, Ordering::Relaxed);
                }
            }
        }
    }
}

impl Registry {
    /// The next slot under the clock hand, skipping dropped readers.
    fn advance(&mut self) -> Option<(Arc<Slots>, usize)> {
        let mut wraps = 0usize;
        loop {
            if self.readers.is_empty() {
                return None;
            }
            if self.reader >= self.readers.len() {
                self.reader = 0;
                self.slot = 0;
                wraps += 1;
                if wraps > 2 {
                    return None;
                }
            }
            let Some(reader) = self.readers[self.reader].upgrade() else {
                self.readers.swap_remove(self.reader);
                self.slot = 0;
                continue;
            };
            if self.slot >= reader.slots.len() {
                self.reader += 1;
                self.slot = 0;
                continue;
            }
            let index = self.slot;
            self.slot += 1;
            return Some((reader, index));
        }
    }
}

static SHARED: ScanCache = ScanCache::new();

/// The process-wide tier.
pub(crate) fn shared() -> &'static ScanCache {
    &SHARED
}

/// `(budget, resident)` bytes of the tier, for [`crate::cache_tiers`].
pub fn scan_page_cache_bytes() -> (usize, usize) {
    (SHARED.budget(), SHARED.resident())
}

/// `(hits, misses, evictions)` of the tier since process start.
pub fn scan_page_cache_counts() -> (u64, u64, u64) {
    SHARED.counts()
}

/// Empty the tier (memory-guard reclamation).
pub fn clear_scan_page_cache() {
    SHARED.clear();
}

struct Slot {
    page: Mutex<Option<Arc<ScanPage>>>,
    /// Set by a lookup that found the page; cleared by the clock.
    referenced: AtomicBool,
}

struct Slots {
    cache: &'static ScanCache,
    slots: Box<[Slot]>,
    /// Bytes of this reader's resident pages.
    resident: AtomicUsize,
    registered: AtomicBool,
}

impl Drop for Slots {
    fn drop(&mut self) {
        self.cache
            .resident
            .fetch_sub(*self.resident.get_mut(), Ordering::Relaxed);
    }
}

/// One reader's slots.
pub(crate) struct ScanPages {
    inner: Arc<Slots>,
}

impl std::fmt::Debug for ScanPages {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ScanPages")
            .field("pages", &self.inner.slots.len())
            .field("resident", &self.inner.resident.load(Ordering::Relaxed))
            .finish()
    }
}

impl ScanPages {
    pub(crate) fn new(pages: usize) -> Self {
        Self::new_in(shared(), pages)
    }

    pub(crate) fn new_in(cache: &'static ScanCache, pages: usize) -> Self {
        Self {
            inner: Arc::new(Slots {
                cache,
                slots: (0..pages)
                    .map(|_| Slot {
                        page: Mutex::new(None),
                        referenced: AtomicBool::new(false),
                    })
                    .collect(),
                resident: AtomicUsize::new(0),
                registered: AtomicBool::new(false),
            }),
        }
    }

    pub(crate) fn cache(&self) -> &'static ScanCache {
        self.inner.cache
    }

    /// Bytes of the slots themselves (part of the reader's resident size).
    pub(crate) fn slot_bytes(&self) -> usize {
        self.inner.slots.len() * size_of::<Slot>() + size_of::<Slots>()
    }

    /// Bytes of this reader's resident pages.
    #[cfg(test)]
    pub(crate) fn resident(&self) -> usize {
        self.inner.resident.load(Ordering::Relaxed)
    }

    /// Whether the page is resident (without marking it used).
    pub(crate) fn contains(&self, page: usize) -> bool {
        self.inner.slots.get(page).is_some_and(|slot| {
            slot.page
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .is_some()
        })
    }

    /// The resident page, marking it used.
    pub(crate) fn get(&self, page: usize) -> Option<Arc<ScanPage>> {
        let slot = self.inner.slots.get(page)?;
        let found = slot
            .page
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone();
        if found.is_some() && !slot.referenced.load(Ordering::Relaxed) {
            slot.referenced.store(true, Ordering::Relaxed);
        }
        found
    }

    /// Charge `bytes` for a page about to be decoded, evicting pages not
    /// used lately if needed; `false` when the tier cannot hold it (the
    /// caller then scans the page without decoding it).
    pub(crate) fn reserve(&self, bytes: usize) -> bool {
        let cache = self.inner.cache;
        if cache.budget() == 0 {
            return false;
        }
        if !self.inner.registered.swap(true, Ordering::Relaxed) {
            let mut registry = cache.registry();
            registry.readers.retain(|reader| reader.strong_count() > 0);
            registry.readers.push(Arc::downgrade(&self.inner));
        }
        cache.reserve(bytes)
    }

    /// Give back a [`Self::reserve`] that was not installed.
    pub(crate) fn release(&self, bytes: usize) {
        self.inner
            .cache
            .resident
            .fetch_sub(bytes, Ordering::Relaxed);
    }

    /// Keep `scan` (decoded under a [`Self::reserve`] of `reserved` bytes)
    /// resident; `false` (the reservation released) when another search
    /// installed the page first.
    pub(crate) fn install(&self, page: usize, scan: &Arc<ScanPage>, reserved: usize) -> bool {
        let cache = self.inner.cache;
        let Some(slot) = self.inner.slots.get(page) else {
            self.release(reserved);
            return false;
        };
        let bytes = scan.bytes();
        let mut held = slot
            .page
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if held.is_some() {
            drop(held);
            self.release(reserved);
            return false;
        }
        *held = Some(Arc::clone(scan));
        self.inner.resident.fetch_add(bytes, Ordering::Relaxed);
        // `bytes_for` predicts the size exactly; settle any difference.
        if bytes > reserved {
            cache
                .resident
                .fetch_add(bytes - reserved, Ordering::Relaxed);
        } else if bytes < reserved {
            cache
                .resident
                .fetch_sub(reserved - bytes, Ordering::Relaxed);
        }
        slot.referenced.store(true, Ordering::Relaxed);
        true
    }

    /// Reserve and install in one step (tests).
    #[cfg(test)]
    pub(crate) fn insert(&self, page: usize, scan: &Arc<ScanPage>) -> bool {
        let bytes = scan.bytes();
        if self.contains(page) || !self.reserve(bytes) {
            return false;
        }
        self.install(page, scan, bytes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn page(bytes: usize) -> Arc<ScanPage> {
        let page = ScanPage {
            rows: 1,
            codes: Vec::with_capacity(bytes),
            additive: Vec::new(),
            b: Vec::new(),
            e: Vec::new(),
            rotated_center: Vec::new(),
        };
        Arc::new(page)
    }

    #[test]
    fn the_budget_is_never_exceeded_and_unused_pages_go_first() {
        let unit = page(1000).bytes();
        let cache = ScanCache::with_budget(unit * 3);
        let reader = ScanPages::new_in(cache, 8);
        for index in 0..3 {
            assert!(reader.insert(index, &page(1000)));
        }
        assert_eq!(cache.resident(), unit * 3);
        // Pages 0..3 were just inserted (use bit set); the clock clears the
        // bits on its first pass and evicts page 0 on the second.
        assert!(reader.insert(3, &page(1000)));
        assert_eq!(cache.resident(), unit * 3);
        assert!(reader.get(0).is_none());
        assert_eq!(cache.counts().2, 1);
        // Page 1 is used now, page 2 is not: page 2 goes next.
        assert!(reader.get(1).is_some());
        assert!(reader.insert(4, &page(1000)));
        assert!(reader.get(1).is_some());
        assert!(reader.get(2).is_none());
        assert!(cache.resident() <= unit * 3);
        // A page larger than the budget is never kept.
        assert!(!reader.insert(5, &page(unit * 4)));
        assert!(cache.resident() <= unit * 3);
    }

    #[test]
    fn a_dropped_reader_releases_its_bytes_and_others_can_evict_across_readers() {
        let unit = page(500).bytes();
        let cache = ScanCache::with_budget(unit * 2);
        let first = ScanPages::new_in(cache, 2);
        assert!(first.insert(0, &page(500)));
        assert!(first.insert(1, &page(500)));
        let second = ScanPages::new_in(cache, 2);
        // The first reader's pages are evicted to admit the second's.
        assert!(second.insert(0, &page(500)));
        assert!(cache.resident() <= unit * 2);
        assert_eq!(first.resident() + second.resident(), cache.resident());
        drop(first);
        assert_eq!(cache.resident(), second.resident());
        drop(second);
        assert_eq!(cache.resident(), 0);
    }

    #[test]
    fn clear_empties_every_reader_and_a_zero_budget_keeps_nothing() {
        let unit = page(100).bytes();
        let cache = ScanCache::with_budget(unit * 4);
        let reader = ScanPages::new_in(cache, 4);
        assert!(reader.insert(0, &page(100)));
        assert!(reader.insert(1, &page(100)));
        assert!(!reader.insert(1, &page(100)), "occupied slot");
        cache.clear();
        assert_eq!(cache.resident(), 0);
        assert_eq!(reader.resident(), 0);
        assert!(reader.get(0).is_none());
        let none = ScanCache::with_budget(0);
        let reader = ScanPages::new_in(none, 1);
        assert!(!reader.insert(0, &page(1)));
        assert_eq!(none.resident(), 0);
    }
}
