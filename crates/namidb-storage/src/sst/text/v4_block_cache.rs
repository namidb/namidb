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
//! scoring reads; a phrase term reads its positions from the store) and
//! dictionary blocks. An object is identified by its segment id, its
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

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use uuid::Uuid;

use super::{Posting, TermEntry};

/// Environment switch; `0` / `off` / `false` decodes every block per read.
pub const TEXT_BLOCK_CACHE_ENV: &str = "NAMIDB_TEXT_BLOCK_CACHE";

const SHARDS: usize = 32;
/// Bookkeeping charged per cached entry on top of its decoded bytes (the
/// map slot, the `Arc` header and the `Vec` header).
const ENTRY_OVERHEAD: usize = 112;

static HITS: AtomicU64 = AtomicU64::new(0);
static MISSES: AtomicU64 = AtomicU64::new(0);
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
    crate::cache_budget::shared_cache_capacities().text_block_capacity_bytes()
}

/// `(blocks served from the cache, blocks decoded from their bytes)` since
/// process start. Only reads the cache could serve are counted.
pub fn text_block_cache_counts() -> (u64, u64) {
    (HITS.load(Ordering::Relaxed), MISSES.load(Ordering::Relaxed))
}

/// Bytes the cache holds now.
pub fn text_block_cache_bytes() -> usize {
    BYTES.load(Ordering::Relaxed)
}

/// Drop every cached block (memory-guard reclaim).
pub fn clear_text_block_cache() {
    for shard in &cache().shards {
        let mut shard = shard
            .lock()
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
    Dictionary(u64),
}

#[derive(Clone)]
enum Cached {
    Postings(Arc<Vec<Posting>>),
    Dictionary(Arc<Vec<TermEntry>>),
}

struct Entry {
    /// The raw-bytes checksum of the block reference it was decoded for.
    raw_xxh3: u64,
    value: Cached,
    weight: usize,
    referenced: AtomicBool,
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
struct Shard {
    entries: KeyMap<Entry>,
    bytes: usize,
}

struct Cache {
    shards: Vec<Mutex<Shard>>,
}

fn cache() -> &'static Cache {
    static CACHE: OnceLock<Cache> = OnceLock::new();
    CACHE.get_or_init(|| Cache {
        shards: (0..SHARDS).map(|_| Mutex::new(Shard::default())).collect(),
    })
}

fn shard_of(object: &BlockObject, slot: Slot) -> usize {
    let raw = match slot {
        Slot::Postings(offset) => offset,
        Slot::Dictionary(offset) => offset ^ 0x7f4a_7c15,
    };
    let id = object.sst_id.as_u64_pair();
    let mixed = (raw ^ id.0.rotate_left(17) ^ id.1 ^ object.content_xxh3.rotate_left(41))
        .wrapping_mul(0x9e37_79b9_7f4a_7c15);
    (mixed >> 32) as usize % SHARDS
}

fn postings_weight(postings: &Vec<Posting>) -> usize {
    postings
        .capacity()
        .saturating_mul(std::mem::size_of::<Posting>())
        .saturating_add(
            postings
                .iter()
                .map(|posting| posting.positions.capacity() * std::mem::size_of::<u32>())
                .fold(0usize, usize::saturating_add),
        )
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
        let shard = cache().shards[shard_of(&self.object, slot)]
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let found = shard
            .entries
            .get(&(self.object, slot))
            .filter(|entry| entry.raw_xxh3 == raw_xxh3)
            .map(|entry| {
                entry.referenced.store(true, Ordering::Relaxed);
                entry.value.clone()
            });
        drop(shard);
        if found.is_some() {
            HITS.fetch_add(1, Ordering::Relaxed);
        } else {
            MISSES.fetch_add(1, Ordering::Relaxed);
        }
        found
    }

    fn insert(&self, slot: Slot, raw_xxh3: u64, value: Cached, weight: usize) {
        let budget = budget_bytes();
        let shard_budget = budget / SHARDS;
        if weight > shard_budget {
            return;
        }
        let mut shard = cache().shards[shard_of(&self.object, slot)]
            .lock()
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
            },
        );
    }

    /// The decoded postings (without positions) of the block at `offset`
    /// whose raw bytes hash to `raw_xxh3`.
    pub(super) fn postings(&self, offset: u64, raw_xxh3: u64) -> Option<Arc<Vec<Posting>>> {
        match self.get(Slot::Postings(offset), raw_xxh3)? {
            Cached::Postings(postings) => Some(postings),
            Cached::Dictionary(_) => None,
        }
    }

    /// Keep a validated posting block decoded without positions.
    pub(super) fn keep_postings(&self, offset: u64, raw_xxh3: u64, postings: &Arc<Vec<Posting>>) {
        debug_assert!(postings.iter().all(|posting| posting.positions.is_empty()));
        let weight = postings_weight(postings);
        self.insert(
            Slot::Postings(offset),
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
