//! Decoded full-text (FT4) posting and dictionary blocks kept in memory (3.7).
//!
//! A full-text search reads the posting blocks of its terms and the
//! dictionary blocks that locate them. Each block is stored zstd-compressed
//! with a CRC over the compressed bytes and an xxh3 over the raw bytes, and a
//! posting block is then parsed and validated posting by posting. Without
//! this cache every statement paid all of that again for the same immutable
//! blocks: on a warm index, decompressing and parsing blocks was most of the
//! CPU time of a search, because the common terms of a query (a small idf,
//! but long lists) are read in full or nearly so.
//!
//! This cache keeps, per immutable segment object, the blocks already
//! decoded and validated once: posting blocks without positions (what
//! scoring reads), posting blocks with positions (what a phrase term reads;
//! 3.8, kept apart from the former so a block is cached in the form each
//! read needs) and dictionary blocks. An object is identified by its segment id, its
//! content digest (checked against its footer when the reader opened) and
//! its length, and a block by its offset; a hit must also carry the raw
//! checksum the reader's own block reference names, so an entry can only
//! answer for the exact bytes it was decoded from. Nothing on disk changes,
//! and a search served from here scores exactly what the decoded block
//! would have given it.
//!
//! The budget is a share of the range-page tier of `NAMIDB_CACHE_MAX_BYTES`
//! (see [`crate::cache_budget::CacheCapacities::text_block_capacity_bytes`]):
//! the blocks it keeps are decoded copies of pages that tier would otherwise
//! hold. It is counted in the shared-cache usage and released by the memory
//! guard's reclaim. Entries are evicted per shard by a clock sweep.
//! `NAMIDB_TEXT_BLOCK_CACHE=0` decodes every block on every read.
//!
//! The hot path (3.8): a warm search looks blocks up by the hundred, from
//! every search thread at once. A lookup takes its shard's lock for reading
//! only, marks the entry referenced only when the clock has cleared it, and
//! counts its hit or miss in its own shard (each shard on its own cache
//! line), so concurrent searches share no written cache line unless they
//! touch the same shard's entries. The counters `text_block_cache_counts`
//! reports are the sums over the shards.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock, RwLock};

use uuid::Uuid;

use super::{PostingBlock, TermEntry};

/// Environment switch; `0` / `off` / `false` decodes every block per read.
pub const TEXT_BLOCK_CACHE_ENV: &str = "NAMIDB_TEXT_BLOCK_CACHE";

/// Shards of the cache. Each shard's budget is `1 / SHARDS` of the cache's,
/// and a block larger than that is never kept, so more shards would make
/// the larger dictionary blocks uncacheable on a small budget; the shard
/// locks are read locks on the hot path, which is what more shards would
/// have bought.
const SHARDS: usize = 32;
/// Bookkeeping charged per cached entry on top of its decoded bytes (the
/// map slot, the `Arc` header and the `Vec` header).
const ENTRY_OVERHEAD: usize = 112;

static BYTES: AtomicUsize = AtomicUsize::new(0);
static OVERRIDE_BYTES: AtomicUsize = AtomicUsize::new(usize::MAX);

/// Whether the environment leaves the cache on (it is on unless
/// `NAMIDB_TEXT_BLOCK_CACHE=0`). Sampled once.
pub fn text_block_cache_env_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| !crate::background::env_flag_off(TEXT_BLOCK_CACHE_ENV))
}

/// Force the cache's budget for the whole process: `None` = environment and
/// the planned share, `Some(0)` = off, `Some(bytes)` = on with that budget.
/// For tests and benchmarks.
pub fn set_text_block_cache_for_tests(budget: Option<usize>) {
    OVERRIDE_BYTES.store(
        match budget {
            None => usize::MAX,
            Some(bytes) => bytes,
        },
        Ordering::Relaxed,
    );
}

fn budget_bytes() -> usize {
    match OVERRIDE_BYTES.load(Ordering::Relaxed) {
        usize::MAX => {}
        bytes => return bytes,
    }
    if !text_block_cache_env_enabled() {
        return 0;
    }
    // 3.8: the elastic cache budget's target when it governs this tier.
    crate::cache_governor::effective_capacity(
        crate::cache_governor::ElasticTier::TextBlocks,
        crate::cache_budget::shared_cache_capacities().text_block_capacity_bytes(),
    )
}

/// The cache's byte ceiling now (3.8).
pub fn text_block_cache_budget_bytes() -> usize {
    budget_bytes()
}

/// Evict down to the budget now (3.8: after the elastic cache budget
/// lowered it), keeping recently read blocks first. Returns the bytes
/// evicted.
pub fn trim_text_block_cache() -> usize {
    let shard_budget = budget_bytes() / SHARDS;
    evict_shards(|bytes| bytes.saturating_sub(shard_budget), |_| true)
}

/// Evict about `bytes` (3.8, partial reclaim under memory pressure),
/// blocks not read since the last sweep first. Returns the bytes evicted.
pub fn shed_text_block_cache(bytes: usize) -> usize {
    let share = bytes.div_ceil(SHARDS);
    evict_shards(|_| share, |_| true)
}

/// Evict the blocks no search read for at least
/// [`crate::cache_governor::IDLE_AGE_SWEEPS`] idle sweeps (3.8) while the
/// cache holds more than `floor_bytes`. Returns `(entries, bytes)`.
pub fn evict_idle_text_blocks(floor_bytes: usize) -> (usize, usize) {
    let floor = floor_bytes / SHARDS;
    let now = crate::cache_governor::idle_epoch();
    let mut entries = 0usize;
    let bytes = evict_shards(
        |bytes| bytes.saturating_sub(floor),
        |entry: &Entry| {
            let idle = crate::cache_governor::is_idle(now, entry.touched.load(Ordering::Relaxed));
            entries += usize::from(idle);
            idle
        },
    );
    (entries, bytes)
}

/// For each shard, evict up to `over(shard bytes)` bytes of entries that
/// `eligible` accepts: unreferenced entries in a first pass, any in a
/// second. Returns the bytes evicted.
fn evict_shards(over: impl Fn(usize) -> usize, mut eligible: impl FnMut(&Entry) -> bool) -> usize {
    let mut total = 0usize;
    for shard in &cache().shards {
        let mut shard = shard
            .map
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut left = over(shard.bytes);
        if left == 0 {
            continue;
        }
        let mut freed = 0usize;
        for pass in 0..2 {
            if left == 0 {
                break;
            }
            shard.entries.retain(|_, entry| {
                if left == 0 || (pass == 0 && entry.referenced.load(Ordering::Relaxed)) {
                    return true;
                }
                if !eligible(entry) {
                    return true;
                }
                left = left.saturating_sub(entry.weight);
                freed += entry.weight;
                false
            });
        }
        shard.bytes -= freed;
        BYTES.fetch_sub(freed, Ordering::Relaxed);
        total += freed;
    }
    total
}

/// `(blocks served from the cache, blocks decoded from their bytes)` since
/// process start. Only reads the cache could serve are counted.
pub fn text_block_cache_counts() -> (u64, u64) {
    cache()
        .shards
        .iter()
        .fold((0u64, 0u64), |(hits, misses), shard| {
            (
                hits.wrapping_add(shard.hits.load(Ordering::Relaxed)),
                misses.wrapping_add(shard.misses.load(Ordering::Relaxed)),
            )
        })
}

/// Bytes the cache holds now.
pub fn text_block_cache_bytes() -> usize {
    BYTES.load(Ordering::Relaxed)
}

/// Drop every cached block (memory-guard reclaim).
pub fn clear_text_block_cache() {
    for shard in &cache().shards {
        let mut shard = shard
            .map
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let freed = shard.bytes;
        shard.entries = KeyMap::default();
        shard.bytes = 0;
        BYTES.fetch_sub(freed, Ordering::Relaxed);
    }
}

/// One immutable segment object: its segment id, the content digest its
/// footer was validated against, and its length.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) struct BlockObject {
    sst_id: Uuid,
    content_xxh3: u64,
    file_len: u64,
}

impl BlockObject {
    pub(super) fn new(sst_id: Uuid, content_xxh3: u64, file_len: u64) -> Self {
        Self {
            sst_id,
            content_xxh3,
            file_len,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Slot {
    Postings(u64),
    /// The same block decoded with its positions (3.8).
    PositionalPostings(u64),
    Dictionary(u64),
}

#[derive(Clone)]
enum Cached {
    Postings(Arc<PostingBlock>),
    Dictionary(Arc<Vec<TermEntry>>),
}

struct Entry {
    /// The raw-bytes checksum of the block reference it was decoded for.
    raw_xxh3: u64,
    value: Cached,
    weight: usize,
    referenced: AtomicBool,
    /// Idle epoch of the last read or insert (3.8, see
    /// [`crate::cache_governor::idle_epoch`]).
    touched: AtomicU8,
}

/// A multiply-rotate hasher for the cache's keys (segment ids, lengths and
/// offsets the engine wrote, never client input): SipHash was a visible
/// share of a warm search, which looks blocks up by the hundred.
#[derive(Default, Clone, Copy)]
struct KeyHasher(u64);

impl std::hash::Hasher for KeyHasher {
    fn write(&mut self, bytes: &[u8]) {
        for chunk in bytes.chunks(8) {
            let mut word = [0u8; 8];
            word[..chunk.len()].copy_from_slice(chunk);
            self.write_u64(u64::from_le_bytes(word));
        }
    }

    fn write_u64(&mut self, value: u64) {
        self.0 = (self.0.rotate_left(5) ^ value).wrapping_mul(0x51_7c_c1_b7_27_22_0a_95);
    }

    fn write_u8(&mut self, value: u8) {
        self.write_u64(u64::from(value));
    }

    fn write_u32(&mut self, value: u32) {
        self.write_u64(u64::from(value));
    }

    fn write_usize(&mut self, value: usize) {
        self.write_u64(value as u64);
    }

    fn write_isize(&mut self, value: isize) {
        self.write_u64(value as u64);
    }

    fn finish(&self) -> u64 {
        self.0
    }
}

type KeyMap<V> = HashMap<(BlockObject, Slot), V, std::hash::BuildHasherDefault<KeyHasher>>;

#[derive(Default)]
struct ShardMap {
    entries: KeyMap<Entry>,
    bytes: usize,
}

/// One shard: its entries behind a read-write lock and its own lookup
/// counters, on a cache line of its own.
#[derive(Default)]
#[repr(align(128))]
struct Shard {
    map: RwLock<ShardMap>,
    hits: AtomicU64,
    misses: AtomicU64,
}

struct Cache {
    shards: Vec<Shard>,
}

fn cache() -> &'static Cache {
    static CACHE: OnceLock<Cache> = OnceLock::new();
    CACHE.get_or_init(|| Cache {
        shards: (0..SHARDS).map(|_| Shard::default()).collect(),
    })
}

fn shard_of(object: &BlockObject, slot: Slot) -> usize {
    let raw = match slot {
        Slot::Postings(offset) => offset,
        Slot::PositionalPostings(offset) => offset ^ 0x2545_f491,
        Slot::Dictionary(offset) => offset ^ 0x7f4a_7c15,
    };
    let id = object.sst_id.as_u64_pair();
    let mixed = (raw ^ id.0.rotate_left(17) ^ id.1 ^ object.content_xxh3.rotate_left(41))
        .wrapping_mul(0x9e37_79b9_7f4a_7c15);
    (mixed >> 32) as usize % SHARDS
}

/// A decoded block's columns, its header and the entry bookkeeping (3.8:
/// about 10 bytes per posting; 3.7's rows took 40).
fn postings_weight(postings: &PostingBlock) -> usize {
    postings
        .heap_bytes()
        .saturating_add(std::mem::size_of::<PostingBlock>())
        .saturating_add(ENTRY_OVERHEAD)
}

fn dictionary_weight(entries: &Vec<TermEntry>) -> usize {
    entries
        .iter()
        .map(|entry| {
            entry.term.capacity().saturating_add(
                entry
                    .blocks
                    .capacity()
                    .saturating_mul(std::mem::size_of::<super::PostingBlockRef>()),
            )
        })
        .fold(
            entries
                .capacity()
                .saturating_mul(std::mem::size_of::<TermEntry>()),
            usize::saturating_add,
        )
        .saturating_add(ENTRY_OVERHEAD)
}

/// The cache's handle on one immutable segment object.
#[derive(Clone, Copy, Debug)]
pub(super) struct ObjectBlocks {
    object: BlockObject,
}

impl ObjectBlocks {
    /// The handle for `object`, or `None` when the cache is off.
    pub(super) fn for_object(object: BlockObject) -> Option<Self> {
        (budget_bytes() > 0).then_some(Self { object })
    }

    fn get(&self, slot: Slot, raw_xxh3: u64) -> Option<Cached> {
        let shard = &cache().shards[shard_of(&self.object, slot)];
        let map = shard
            .map
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let found = map
            .entries
            .get(&(self.object, slot))
            .filter(|entry| entry.raw_xxh3 == raw_xxh3)
            .map(|entry| {
                // Written only when the clock cleared it: a block read by
                // every search stays a shared (read-only) cache line.
                if !entry.referenced.load(Ordering::Relaxed) {
                    entry.referenced.store(true, Ordering::Relaxed);
                }
                crate::cache_governor::touch(&entry.touched);
                entry.value.clone()
            });
        drop(map);
        if found.is_some() {
            shard.hits.fetch_add(1, Ordering::Relaxed);
        } else {
            shard.misses.fetch_add(1, Ordering::Relaxed);
        }
        found
    }

    /// Whether the cache holds the block at `slot` decoded from bytes whose
    /// raw checksum is `raw_xxh3`, without counting a lookup or marking the
    /// entry referenced: a planner deciding what to read uses it, and the
    /// read that follows counts its own hit.
    fn holds(&self, slot: Slot, raw_xxh3: u64) -> bool {
        cache().shards[shard_of(&self.object, slot)]
            .map
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .entries
            .get(&(self.object, slot))
            .is_some_and(|entry| entry.raw_xxh3 == raw_xxh3)
    }

    fn insert(&self, slot: Slot, raw_xxh3: u64, value: Cached, weight: usize) {
        let budget = budget_bytes();
        let shard_budget = budget / SHARDS;
        if weight > shard_budget {
            return;
        }
        let mut shard = cache().shards[shard_of(&self.object, slot)]
            .map
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if shard.entries.contains_key(&(self.object, slot)) {
            return;
        }
        if shard.bytes + weight > shard_budget {
            // Clock sweep: entries read since the last sweep get a second
            // chance; the rest go until an eighth of the shard is free.
            let target = (shard_budget - shard_budget / 8).saturating_sub(weight);
            let mut over = shard.bytes.saturating_sub(target);
            let mut freed = 0usize;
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
            if shard.bytes + weight > shard_budget {
                return;
            }
        }
        shard.bytes += weight;
        BYTES.fetch_add(weight, Ordering::Relaxed);
        shard.entries.insert(
            (self.object, slot),
            Entry {
                raw_xxh3,
                value,
                weight,
                referenced: AtomicBool::new(false),
                touched: AtomicU8::new(crate::cache_governor::idle_epoch()),
            },
        );
    }

    fn postings_slot(offset: u64, positions: bool) -> Slot {
        if positions {
            Slot::PositionalPostings(offset)
        } else {
            Slot::Postings(offset)
        }
    }

    /// The decoded postings of the block at `offset` whose raw bytes hash to
    /// `raw_xxh3`, with their positions when `positions` (a phrase term's
    /// read), otherwise without.
    pub(super) fn postings(
        &self,
        offset: u64,
        raw_xxh3: u64,
        positions: bool,
    ) -> Option<Arc<PostingBlock>> {
        match self.get(Self::postings_slot(offset, positions), raw_xxh3)? {
            Cached::Postings(postings) => {
                (postings.has_positions() == positions).then_some(postings)
            }
            Cached::Dictionary(_) => None,
        }
    }

    /// Whether the decoded postings of the block at `offset` (raw checksum
    /// `raw_xxh3`) are cached in the form `positions` asks for; see
    /// [`Self::holds`].
    pub(super) fn holds_postings(&self, offset: u64, raw_xxh3: u64, positions: bool) -> bool {
        self.holds(Self::postings_slot(offset, positions), raw_xxh3)
    }

    /// Keep a validated posting block, under the slot of its form (with or
    /// without positions).
    pub(super) fn keep_postings(&self, offset: u64, raw_xxh3: u64, postings: &Arc<PostingBlock>) {
        let weight = postings_weight(postings);
        self.insert(
            Self::postings_slot(offset, postings.has_positions()),
            raw_xxh3,
            Cached::Postings(postings.clone()),
            weight,
        );
    }

    /// The decoded entries of the dictionary block at `offset`.
    pub(super) fn dictionary(&self, offset: u64, raw_xxh3: u64) -> Option<Arc<Vec<TermEntry>>> {
        match self.get(Slot::Dictionary(offset), raw_xxh3)? {
            Cached::Dictionary(entries) => Some(entries),
            Cached::Postings(_) => None,
        }
    }

    /// Keep a validated dictionary block.
    pub(super) fn keep_dictionary(
        &self,
        offset: u64,
        raw_xxh3: u64,
        entries: &Arc<Vec<TermEntry>>,
    ) {
        let weight = dictionary_weight(entries);
        self.insert(
            Slot::Dictionary(offset),
            raw_xxh3,
            Cached::Dictionary(entries.clone()),
            weight,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A planner's presence check counts no lookup and marks nothing
    /// referenced; the read that follows counts one hit; the shard counters
    /// add up to the totals.
    #[test]
    fn presence_checks_count_no_lookup() {
        // Asserts exact process-wide counters: runs alone in its own process.
        if !crate::test_process::run_in_own_process(
            module_path!(),
            "presence_checks_count_no_lookup",
        ) {
            return;
        }
        set_text_block_cache_for_tests(Some(1 << 20));
        let blocks = ObjectBlocks::for_object(BlockObject::new(Uuid::from_u128(0x38), 7, 4_096))
            .expect("cache on");
        let mut builder = super::super::PostingBlockBuilder::new(1, 3, 3, 2, false, 0);
        builder.push(3, 9, 2).expect("fits");
        let postings = Arc::new(builder.finish());
        let before = text_block_cache_counts();
        assert!(!blocks.holds_postings(128, 0xABCD, false));
        blocks.keep_postings(128, 0xABCD, &postings);
        assert!(blocks.holds_postings(128, 0xABCD, false));
        // Another raw checksum is another block.
        assert!(!blocks.holds_postings(128, 0xABCE, false));
        assert_eq!(text_block_cache_counts(), before);
        let shard = &cache().shards[shard_of(&blocks.object, Slot::Postings(128))];
        let entry_referenced = |shard: &Shard| {
            shard
                .map
                .read()
                .unwrap()
                .entries
                .get(&(blocks.object, Slot::Postings(128)))
                .map(|entry| entry.referenced.load(Ordering::Relaxed))
        };
        assert_eq!(entry_referenced(shard), Some(false));
        assert!(Arc::ptr_eq(
            &blocks.postings(128, 0xABCD, false).expect("hit"),
            &postings
        ));
        assert_eq!(entry_referenced(shard), Some(true));
        assert!(blocks.postings(256, 0xABCD, false).is_none());
        assert_eq!(
            text_block_cache_counts(),
            (before.0 + 1, before.1 + 1),
            "one hit and one miss, summed over the shards"
        );
        clear_text_block_cache();
        assert_eq!(text_block_cache_bytes(), 0);
        set_text_block_cache_for_tests(None);
    }

    /// A block decoded with its positions (a phrase term's read) is kept
    /// apart from the same block decoded without: each read finds only the
    /// form it asked for, and both are charged.
    #[test]
    fn positional_postings_are_a_separate_entry() {
        if !crate::test_process::run_in_own_process(
            module_path!(),
            "positional_postings_are_a_separate_entry",
        ) {
            return;
        }
        set_text_block_cache_for_tests(Some(1 << 20));
        let blocks = ObjectBlocks::for_object(BlockObject::new(Uuid::from_u128(0x39), 7, 4_096))
            .expect("cache on");
        let mut plain = super::super::PostingBlockBuilder::new(1, 3, 3, 2, false, 0);
        plain.push(3, 9, 2).expect("fits");
        let plain = Arc::new(plain.finish());
        let mut positional = super::super::PostingBlockBuilder::new(1, 3, 3, 2, true, 2);
        positional.push_position(1);
        positional.push_position(5);
        positional.push(3, 9, 2).expect("fits");
        let positional = Arc::new(positional.finish());
        assert!(positional.has_positions());

        blocks.keep_postings(128, 0xABCD, &positional);
        assert!(blocks.holds_postings(128, 0xABCD, true));
        assert!(!blocks.holds_postings(128, 0xABCD, false));
        assert!(blocks.postings(128, 0xABCD, false).is_none());
        let hit = blocks.postings(128, 0xABCD, true).expect("positional hit");
        assert!(Arc::ptr_eq(&hit, &positional));
        assert_eq!(hit.positions(0), &[1, 5]);
        let one = text_block_cache_bytes();
        assert!(one > 0);

        blocks.keep_postings(128, 0xABCD, &plain);
        assert!(blocks.holds_postings(128, 0xABCD, false));
        let hit = blocks.postings(128, 0xABCD, false).expect("plain hit");
        assert!(Arc::ptr_eq(&hit, &plain));
        assert!(!hit.has_positions());
        assert!(text_block_cache_bytes() > one, "both forms are charged");
        // Another raw checksum is another block, in either form.
        assert!(blocks.postings(128, 0xABCE, true).is_none());
        clear_text_block_cache();
        assert_eq!(text_block_cache_bytes(), 0);
        set_text_block_cache_for_tests(None);
    }
}
