//! Projected node point reads (3.7).
//!
//! [`Snapshot::batch_lookup_nodes`] answers a batch of ids with whole views:
//! for every id it probes the exact-record tree of each overlapping node SST,
//! decompresses the node's zstd record, decodes every property and inserts
//! the view into the node caches. A caller that reads two small properties
//! of each node (a filter and a sort key over the endpoints of a large
//! expansion) paid all of that per endpoint and kept only the two values.
//!
//! [`Snapshot::batch_lookup_nodes_projected`] returns the same views with
//! their properties restricted to a named set, from two in-memory structures
//! built from what an SST already stores (no new on-disk structure):
//!
//! * a **structural index** per node SST: the SST's `node_id`, `lsn`,
//!   `tombstone`, `__schema_version` and `__labels` Parquet columns (never a
//!   property column), decoded once. A binary search on it gives an id's
//!   physical row, its version and its labels;
//! * **decoded property pages**: the SST's node-property pages (`.npp`)
//!   already hold every row's properties, property by property, in pages
//!   keyed by physical row. A page of one property is decompressed and
//!   decoded once and then answers every id it covers by binary search.
//!
//! Versions are reconciled exactly as `batch_lookup_nodes` does: the
//! memtable first, then the node SSTs in descriptor order, a later source
//! replacing a winner only with a strictly higher LSN; a tombstone wins like
//! any version. The structures are immutable per SST (keyed by its path and
//! id) and shared by every snapshot. They live in one process-wide cache
//! whose byte budget is a share of `NAMIDB_CACHE_MAX_BYTES`, reserved before
//! the other cache tiers are fitted: `NAMIDB_PROJECTED_READ_CACHE_MIB`
//! (default an eighth of the maximum, at most 1 GiB; `0` turns the cache off
//! and with it the route).
//! Whenever a structure cannot be used (an SST without property pages, an
//! SST too large for the budget, a sidecar that fails validation), the call
//! falls back to `batch_lookup_nodes` and projects its views, so the answer
//! never depends on the route. An SST's structural index is built only once
//! the reads that needed it have asked for a sixteenth of its rows; until
//! then they fall back too, so a few small reads never pay for a whole
//! structural scan. [`Snapshot::try_batch_lookup_nodes_projected`] returns
//! nothing instead of falling back, for a caller with a whole-read plan of
//! its own. Property pages are fetched a few at a time.
//! `NAMIDB_PROJECTED_NODE_READS=0` takes the fallback always.
//!
//! 3.7 node directory: each structural index also holds an id hash table
//! ([`node_directory::IdTable`]), and a chunk reconciles versions by input
//! position instead of a map per chunk, reads key columns once per row and
//! lets a filter decide on typed cells ([`ProjectedNodeFilter::decide`])
//! before any value is built. `NAMIDB_NODE_DIRECTORY=0` reads as before.

use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use arrow_array::{Array, BooleanArray, FixedSizeBinaryArray, ListArray, UInt32Array, UInt64Array};
use object_store::path::Path;
use uuid::Uuid;

use namidb_core::{NodeId, Value};

use super::{
    labels_from_ids, node_scan_limited_async, node_view_from_payload,
    optional_accelerator_fallback, NodeView, Snapshot,
};
use crate::error::{Error, Result};
use crate::manifest::SstDescriptor;
use crate::memtable::MemOp;
use crate::sst::nodes::key_columns::{KeyCell, KeyColumn};
use crate::sst::nodes::property_pages::{NodePropertyPageReader, PropertyCell, PropertyPageSpan};
use crate::sst::nodes::{COL_LABELS, COL_LSN, COL_NODE_ID, COL_TOMBSTONE, SCHEMA_VERSION};

#[path = "node_directory.rs"]
mod node_directory;

/// Environment switch; `0` / `off` / `false` always takes the fallback.
pub const PROJECTED_NODE_READS_ENV: &str = "NAMIDB_PROJECTED_NODE_READS";

/// Environment switch of the node directory (3.7); `0` / `off` / `false`
/// finds rows by binary search and reconciles each chunk through a hash map,
/// as the first 3.7 projected reads did.
pub const NODE_DIRECTORY_ENV: &str = "NAMIDB_NODE_DIRECTORY";

static NODE_DIRECTORY_OVERRIDE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
static TYPED_DECISIONS: AtomicU64 = AtomicU64::new(0);

/// Force the node directory on or off for the whole process (`None` =
/// environment). For tests and benchmarks.
pub fn set_node_directory_for_tests(enabled: Option<bool>) {
    NODE_DIRECTORY_OVERRIDE.store(
        match enabled {
            None => 0,
            Some(true) => 1,
            Some(false) => 2,
        },
        Ordering::Relaxed,
    );
}

/// Whether projected reads use the node directory.
pub fn node_directory_enabled() -> bool {
    match NODE_DIRECTORY_OVERRIDE.load(Ordering::Relaxed) {
        1 => return true,
        2 => return false,
        _ => {}
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| !crate::background::env_flag_off(NODE_DIRECTORY_ENV))
}

/// Rows a [`ProjectedNodeFilter`] decided through
/// [`ProjectedNodeFilter::decide`] (typed cells, no value built) since
/// process start.
pub fn projected_read_typed_decisions() -> u64 {
    TYPED_DECISIONS.load(Ordering::Relaxed)
}

/// One node's value of one filter property, as the projected read holds
/// it: a key column's typed cell, or a decoded page's value (`None` when
/// the node lacks the property).
#[derive(Debug, Clone, Copy)]
pub enum FilterCell<'a> {
    Key(KeyCell<'a>),
    Value(Option<&'a Value>),
}

impl FilterCell<'_> {
    /// The cell as [`ProjectedNodeFilter::accepts`] receives it.
    pub fn to_value(self) -> Option<Value> {
        match self {
            FilterCell::Key(cell) => cell.to_value(),
            FilterCell::Value(value) => value.cloned(),
        }
    }
}
/// Byte budget of the projected-read cache, in MiB.
pub use crate::cache_budget::PROJECTED_READ_CACHE_MIB_ENV;

static SERVED: AtomicU64 = AtomicU64::new(0);
static FALLBACKS: AtomicU64 = AtomicU64::new(0);
static RENTED: AtomicU64 = AtomicU64::new(0);
static FILTERED: AtomicU64 = AtomicU64::new(0);
static RANGE_REFUSED: AtomicU64 = AtomicU64::new(0);

/// Nodes a [`ProjectedNodeFilter`] refused by a key-column block's
/// minimum and maximum alone, without evaluating the filter, since process
/// start (counted in [`projected_read_filtered`] too).
pub fn projected_read_range_refused() -> u64 {
    RANGE_REFUSED.load(Ordering::Relaxed)
}

/// `NAMIDB_KEY_COLUMN_RANGES=0` evaluates a projected filter on every row
/// of a key column, never refusing a block by its minimum and maximum.
pub const KEY_COLUMN_RANGES_ENV: &str = "NAMIDB_KEY_COLUMN_RANGES";

static KEY_COLUMN_RANGES_OVERRIDE: std::sync::atomic::AtomicU8 =
    std::sync::atomic::AtomicU8::new(0);

/// Force the key-column block-range refusal on or off for the whole
/// process (`None` = environment). For tests and benchmarks.
pub fn set_key_column_ranges_for_tests(enabled: Option<bool>) {
    KEY_COLUMN_RANGES_OVERRIDE.store(
        match enabled {
            None => 0,
            Some(true) => 1,
            Some(false) => 2,
        },
        Ordering::Relaxed,
    );
}

fn key_column_ranges_enabled() -> bool {
    match KEY_COLUMN_RANGES_OVERRIDE.load(Ordering::Relaxed) {
        1 => return true,
        2 => return false,
        _ => {}
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| !crate::background::env_flag_off(KEY_COLUMN_RANGES_ENV))
}

/// Nodes a [`ProjectedNodeFilter`] dropped on the decoded property pages,
/// before any view was built, since process start.
pub fn projected_read_filtered() -> u64 {
    FILTERED.load(Ordering::Relaxed)
}

/// A predicate over a few properties of a node that a projected read
/// evaluates on the decoded property pages, before it builds a view (3.7).
/// A node it refuses is answered as `None`, like an absent one, and none of
/// its other kept properties is decoded. The caller keeps its own filter
/// above the read: this one may only drop what that filter drops, and may
/// keep anything (a node it cannot decide is kept).
///
/// It is applied only to nodes answered from SST pages; a node whose winning
/// version is in the memtable, and every node of a chunk that falls back to
/// whole records, is returned unfiltered.
pub trait ProjectedNodeFilter: Send + Sync {
    /// The properties the predicate reads, in slot order. The filter is
    /// ignored unless every one of them is in the read's `keep` set.
    fn properties(&self) -> &[String];

    /// Whether the node may pass: `values[i]` is its value of
    /// `properties()[i]`, `None` when it lacks the property and
    /// `Some(Value::Null)` for a stored null.
    fn accepts(&self, values: &[Option<Value>]) -> bool;

    /// Key columns (storage format 4): whether some node whose value of
    /// `properties()[slot]` lies in `[min, max]` (non-null, non-NaN values
    /// of one kind, exact) may pass. When it answers `false` for a key
    /// column's block, every row of that block whose value lies in the range
    /// is refused without [`Self::accepts`]; rows without the property, with
    /// a null or a NaN are still decided by [`Self::accepts`]. It must
    /// therefore only answer `false` when `accepts` would refuse every such
    /// node and could not fail on it. Pages carry no ranges and never call
    /// it. Always `true` is correct.
    fn range_may_pass(&self, _slot: usize, _min: &Value, _max: &Value) -> bool {
        true
    }

    /// 3.7 node directory: [`Self::accepts`] on typed cells, without
    /// building values: `Some(verdict)` only when it is exactly what
    /// `accepts` answers for the same node, `None` to have `accepts` decide.
    /// `cells[i]` is the node's cell of `properties()[i]`. Always `None` is
    /// correct.
    fn decide(&self, _cells: &[FilterCell<'_>]) -> Option<bool> {
        None
    }
}

/// `(chunks answered by the projected route, chunks that fell back because
/// a structure was unusable)` since process start.
pub fn projected_read_counts() -> (u64, u64) {
    (
        SERVED.load(Ordering::Relaxed),
        FALLBACKS.load(Ordering::Relaxed),
    )
}

/// Chunks read whole while an SST's structural index had not yet been
/// asked for enough ids to be worth building (see [`BUILD_DEMAND_DIVISOR`]).
pub fn projected_read_rented() -> u64 {
    RENTED.load(Ordering::Relaxed)
}

/// An SST's structural index is built once the projected reads that needed
/// it have asked, in total, for at least `row_count / BUILD_DEMAND_DIVISOR`
/// ids; until then they read whole records. Building reads the SST's
/// structural columns for every row, so a few small reads (an anchored hop
/// on a cold reader) never pay for it, and a stream of large ones pays for
/// it once, after spending about as much on whole reads.
const BUILD_DEMAND_DIVISOR: u64 = 16;

/// SSTs whose demand is counted at once (see [`demand_reached`]).
const DEMAND_KEYS_MAX: usize = 4096;

/// Add `demand` ids to `key`'s running total; whether it reached the
/// threshold for an SST of `rows` rows.
fn demand_reached(key: &Key, rows: u64, demand: usize) -> bool {
    static DEMAND: OnceLock<Mutex<HashMap<Key, u64>>> = OnceLock::new();
    let Ok(mut map) = DEMAND.get_or_init(Default::default).lock() else {
        return false;
    };
    // An SST that never reaches its threshold (compacted away, or read
    // only a little) would keep its entry for the life of the process;
    // starting the counts over only delays some index builds.
    if map.len() >= DEMAND_KEYS_MAX && !map.contains_key(key) {
        map.clear();
    }
    let total = map.entry(key.clone()).or_insert(0);
    *total = total.saturating_add(demand as u64);
    if total.saturating_mul(BUILD_DEMAND_DIVISOR) >= rows {
        map.remove(key);
        true
    } else {
        false
    }
}

/// Why a chunk did not take the projected route.
enum Miss {
    /// A structural index is not worth building yet.
    Rent,
    /// A structure is unusable or a sparse read is cheaper whole.
    Decline,
}

/// Test override of the switch: 0 = environment, 1 = on, 2 = off.
static SWITCH_OVERRIDE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// Force the route on or off for the whole process (`None` = environment).
/// For tests and benchmarks.
pub fn set_projected_node_reads_for_tests(enabled: Option<bool>) {
    SWITCH_OVERRIDE.store(
        match enabled {
            None => 0,
            Some(true) => 1,
            Some(false) => 2,
        },
        Ordering::Relaxed,
    );
}

/// Whether the projected route is on.
pub fn projected_node_reads_enabled() -> bool {
    match SWITCH_OVERRIDE.load(Ordering::Relaxed) {
        1 => return true,
        2 => return false,
        _ => {}
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| !crate::background::env_flag_off(PROJECTED_NODE_READS_ENV))
        && budget_bytes() > 0
}

/// The projected-read cache's share of the shared cache budget (3.7: inside
/// `NAMIDB_CACHE_MAX_BYTES`, see `cache_budget::projected_read_reservation`).
fn budget_bytes() -> usize {
    crate::cache_budget::shared_cache_capacities().projected_read_capacity_bytes()
}

// ── Structural index ─────────────────────────────────────────────────

#[derive(Debug)]
enum SchemaVersions {
    Constant(u64),
    PerRow(Vec<u64>),
}

/// The structural columns of one node SST, in physical row order (row
/// index = physical ordinal).
#[derive(Debug)]
pub(crate) struct StructuralIndex {
    ids: Vec<[u8; 16]>,
    /// 3.7 node directory: id to row without a binary search (absent when
    /// the switch is off or the rows do not fit).
    directory: Option<node_directory::IdTable>,
    lsns: Vec<u64>,
    /// Bit per row; empty when the SST holds no tombstone.
    tombstones: Vec<u64>,
    row_label_set: Vec<u32>,
    /// Distinct raw `__labels` lists (empty = none stored: the SST scope).
    label_sets: Vec<Vec<u32>>,
    schema_versions: SchemaVersions,
}

impl StructuralIndex {
    fn row_of(&self, id: &[u8; 16]) -> Option<usize> {
        match &self.directory {
            Some(table) => table.find(&self.ids, id),
            None => self.ids.binary_search(id).ok(),
        }
    }

    /// [`Self::row_of`] for many ids, appended to `out` in order.
    fn rows_of(&self, keys: &[&[u8; 16]], out: &mut Vec<Option<usize>>) {
        match &self.directory {
            Some(table) => table.find_batch(&self.ids, keys, out),
            None => out.extend(keys.iter().map(|key| self.ids.binary_search(key).ok())),
        }
    }

    fn is_tombstone(&self, row: usize) -> bool {
        self.tombstones
            .get(row / 64)
            .is_some_and(|word| word & (1u64 << (row % 64)) != 0)
    }

    fn schema_version(&self, row: usize) -> u64 {
        match &self.schema_versions {
            SchemaVersions::Constant(version) => *version,
            SchemaVersions::PerRow(versions) => versions[row],
        }
    }

    fn weight(&self) -> usize {
        self.directory
            .as_ref()
            .map_or(0, node_directory::IdTable::bytes)
            + self.ids.capacity() * 16
            + self.lsns.capacity() * 8
            + self.tombstones.capacity() * 8
            + self.row_label_set.capacity() * 4
            + self
                .label_sets
                .iter()
                .map(|set| 24 + set.capacity() * 4)
                .sum::<usize>()
            + match &self.schema_versions {
                SchemaVersions::Constant(_) => 0,
                SchemaVersions::PerRow(versions) => versions.capacity() * 8,
            }
    }

    /// Bytes a structural index of `rows` rows takes when its schema version
    /// is one for the whole SST (the usual case).
    fn estimate(rows: u64) -> usize {
        let directory = if node_directory_enabled() {
            node_directory::IdTable::estimate(rows)
        } else {
            0
        };
        usize::try_from(rows)
            .unwrap_or(usize::MAX)
            .saturating_mul(16 + 8 + 4 + 1)
            .saturating_add(directory)
    }
}

// ── Decoded property pages ───────────────────────────────────────────

#[derive(Debug)]
enum PageCells {
    /// Every row holds an integer (the common case of ids, dates, counts).
    I64(Vec<i64>),
    Any(Vec<PropertyCell>),
}

/// One page of one property, decoded: rows ascending by ordinal.
#[derive(Debug)]
pub(crate) struct DecodedPage {
    ordinals: Vec<u64>,
    cells: PageCells,
    weight: usize,
}

impl DecodedPage {
    fn from_rows(rows: Vec<(u64, PropertyCell)>) -> Self {
        let mut ordinals = Vec::with_capacity(rows.len());
        let all_int = rows
            .iter()
            .all(|(_, cell)| matches!(cell, PropertyCell::Value(Value::I64(_))));
        let cells = if all_int {
            let mut ints = Vec::with_capacity(rows.len());
            for (ordinal, cell) in rows {
                ordinals.push(ordinal);
                if let PropertyCell::Value(Value::I64(value)) = cell {
                    ints.push(value);
                }
            }
            PageCells::I64(ints)
        } else {
            let mut cells = Vec::with_capacity(rows.len());
            for (ordinal, cell) in rows {
                ordinals.push(ordinal);
                cells.push(cell);
            }
            PageCells::Any(cells)
        };
        let weight = ordinals.capacity() * 8
            + match &cells {
                PageCells::I64(ints) => ints.capacity() * 8,
                PageCells::Any(cells) => cells
                    .iter()
                    .map(|cell| {
                        std::mem::size_of::<PropertyCell>()
                            + match cell {
                                PropertyCell::Value(value) => {
                                    crate::mem_estimate::value_heap_bytes(value)
                                }
                                _ => 0,
                            }
                    })
                    .sum(),
            };
        Self {
            ordinals,
            cells,
            weight,
        }
    }

    /// The cell of `ordinal`: `None` when the row lacks the property,
    /// `Some(Value::Null)` for an explicit null.
    fn value_at(&self, ordinal: u64) -> Option<Value> {
        let at = self.ordinals.binary_search(&ordinal).ok()?;
        match &self.cells {
            PageCells::I64(ints) => Some(Value::I64(ints[at])),
            PageCells::Any(cells) => match &cells[at] {
                PropertyCell::Absent => None,
                PropertyCell::Null => Some(Value::Null),
                PropertyCell::Value(value) => Some(value.clone()),
            },
        }
    }
}

// ── Process-wide cache ───────────────────────────────────────────────

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum Key {
    Structural(String, Uuid),
    Spans(String, Uuid, String),
    Page(String, Uuid, String, u32),
    /// 3.7 key column of one property of one SST (`.npp` format 2).
    Column(String, Uuid, String),
}

#[derive(Debug, Clone)]
enum Entry {
    Structural(Arc<StructuralIndex>),
    Spans(Option<Arc<Vec<PropertyPageSpan>>>),
    Page(Arc<DecodedPage>),
    KeyColumn(Arc<KeyColumn>),
}

#[derive(Debug)]
struct Slot {
    entry: Entry,
    weight: usize,
    referenced: AtomicBool,
}

/// A second-chance (clock) cache: entries are queued in insertion order and
/// an entry read since its last pass gets one more round before eviction.
#[derive(Debug, Default)]
struct Cache {
    map: HashMap<Key, Slot>,
    queue: VecDeque<Key>,
    bytes: usize,
    /// `bytes` by entry kind ([`Entry::part`]), for the per-tier metrics;
    /// the parts always add up to `bytes`.
    parts: [usize; CACHE_PART_COUNT],
}

/// Entry kinds the cache reports its bytes by ([`projected_read_cache_parts`]).
const CACHE_PART_COUNT: usize = 5;
const PART_STRUCTURAL: usize = 0;
const PART_NODE_DIRECTORY: usize = 1;
const PART_SPANS: usize = 2;
const PART_PAGES: usize = 3;
const PART_KEY_COLUMNS: usize = 4;

/// Names of the parts, in [`Cache::parts`] order.
pub const PROJECTED_READ_CACHE_PARTS: [&str; CACHE_PART_COUNT] = [
    "structural_indexes",
    "node_directory",
    "page_spans",
    "property_pages",
    "key_columns",
];

static CACHE_HITS: AtomicU64 = AtomicU64::new(0);
static CACHE_MISSES: AtomicU64 = AtomicU64::new(0);
static CACHE_EVICTIONS: AtomicU64 = AtomicU64::new(0);

impl Entry {
    /// `weight` split by part: a structural index's node directory is
    /// reported on its own, the rest of its weight (and the per-entry
    /// overhead) as the structural part.
    fn parts(&self, weight: usize) -> [usize; CACHE_PART_COUNT] {
        let mut parts = [0; CACHE_PART_COUNT];
        match self {
            Entry::Structural(index) => {
                let directory = index
                    .directory
                    .as_ref()
                    .map_or(0, node_directory::IdTable::bytes)
                    .min(weight);
                parts[PART_NODE_DIRECTORY] = directory;
                parts[PART_STRUCTURAL] = weight - directory;
            }
            Entry::Spans(_) => parts[PART_SPANS] = weight,
            Entry::Page(_) => parts[PART_PAGES] = weight,
            Entry::KeyColumn(_) => parts[PART_KEY_COLUMNS] = weight,
        }
        parts
    }
}

impl Cache {
    fn get(&self, key: &Key) -> Option<Entry> {
        let slot = self.map.get(key)?;
        slot.referenced.store(true, Ordering::Relaxed);
        Some(slot.entry.clone())
    }

    fn account(&mut self, slot: &Slot, added: bool) {
        for (total, part) in self.parts.iter_mut().zip(slot.entry.parts(slot.weight)) {
            *total = if added {
                total.saturating_add(part)
            } else {
                total.saturating_sub(part)
            };
        }
    }

    fn insert(&mut self, key: Key, entry: Entry, weight: usize, budget: usize) {
        let weight = weight.saturating_add(128);
        if weight > budget {
            return;
        }
        if let Some(old) = self.map.remove(&key) {
            self.bytes = self.bytes.saturating_sub(old.weight);
            self.account(&old, false);
            self.queue.retain(|queued| queued != &key);
        }
        let mut passes = self.queue.len().saturating_mul(2);
        while self.bytes.saturating_add(weight) > budget && passes > 0 {
            passes -= 1;
            let Some(victim) = self.queue.pop_front() else {
                break;
            };
            let Some(slot) = self.map.get(&victim) else {
                continue;
            };
            if slot.referenced.swap(false, Ordering::Relaxed) {
                self.queue.push_back(victim);
                continue;
            }
            if let Some(slot) = self.map.remove(&victim) {
                self.bytes = self.bytes.saturating_sub(slot.weight);
                self.account(&slot, false);
                CACHE_EVICTIONS.fetch_add(1, Ordering::Relaxed);
            }
        }
        if self.bytes.saturating_add(weight) > budget {
            return;
        }
        self.bytes = self.bytes.saturating_add(weight);
        self.queue.push_back(key.clone());
        let slot = Slot {
            entry,
            weight,
            referenced: AtomicBool::new(false),
        };
        self.account(&slot, true);
        self.map.insert(key, slot);
    }
}

fn cache() -> &'static Mutex<Cache> {
    static CACHE: OnceLock<Mutex<Cache>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(Cache::default()))
}

fn cache_get(key: &Key) -> Option<Entry> {
    let hit = cache().lock().ok()?.get(key);
    if hit.is_some() {
        CACHE_HITS.fetch_add(1, Ordering::Relaxed);
    }
    hit
}

fn cache_contains(key: &Key) -> bool {
    cache()
        .lock()
        .is_ok_and(|cache| cache.map.contains_key(key))
}

/// Requests of fewer rows than this may be answered by whole records when
/// that reads less than decoding the property pages they need.
const SPARSE_ROWS: usize = 512;

/// `(page, first, end)`: the run `rows[first..end]` of one chunk's rows a
/// property page covers.
type PageRun = (usize, usize, usize);

/// Property pages one chunk fetches and decodes at once.
const PAGE_FETCH_FAN_OUT: usize = 8;

/// Whether `rows` whole records of `desc` (the fallback) cost less than
/// decoding `undecoded_bytes` of property pages: a few ids spread over the
/// pages of a wide property (the k survivors of a top-k reading a text)
/// would decode a page each for one value. Large requests always take the
/// pages, which the next requests then reuse.
fn sparse_read_is_cheaper(desc: &SstDescriptor, rows: usize, undecoded_bytes: u64) -> bool {
    if rows >= SPARSE_ROWS || undecoded_bytes == 0 {
        return false;
    }
    let record_bytes = desc
        .node_locator
        .as_ref()
        .map_or(1024, |locator| locator.size_bytes / desc.row_count.max(1))
        .max(64);
    // A record's raw size is a few times its compressed share of the sidecar.
    let whole_records = (rows as u64).saturating_mul(record_bytes.saturating_mul(3));
    undecoded_bytes > whole_records.saturating_mul(2).saturating_add(256 * 1024)
}

fn cache_insert(key: Key, entry: Entry, weight: usize) {
    // A miss is an entry built from its SST and offered to the cache (a
    // lookup that found nothing and then waited for another builder is
    // counted as the hit it ends with).
    CACHE_MISSES.fetch_add(1, Ordering::Relaxed);
    if let Ok(mut cache) = cache().lock() {
        cache.insert(key, entry, weight, budget_bytes());
    }
}

/// Bytes the projected-read cache holds now.
pub fn projected_read_cache_bytes() -> usize {
    cache().lock().map(|cache| cache.bytes).unwrap_or(0)
}

/// [`projected_read_cache_bytes`] split by part, in
/// [`PROJECTED_READ_CACHE_PARTS`] order; the parts add up to the total.
pub fn projected_read_cache_parts() -> [usize; CACHE_PART_COUNT] {
    cache().lock().map(|cache| cache.parts).unwrap_or_default()
}

/// Budget of the projected-read cache, in bytes.
pub fn projected_read_cache_capacity_bytes() -> usize {
    budget_bytes()
}

/// `(hits, misses, evictions)` of the projected-read cache since process
/// start: lookups answered from it, entries built from an SST and offered to
/// it, and entries evicted to stay within its budget.
pub fn projected_read_cache_counters() -> (u64, u64, u64) {
    (
        CACHE_HITS.load(Ordering::Relaxed),
        CACHE_MISSES.load(Ordering::Relaxed),
        CACHE_EVICTIONS.load(Ordering::Relaxed),
    )
}

/// Drop every cached structural index and decoded page. The memory guard's
/// reclaim calls this with the other shared caches
/// ([`crate::clear_shared_caches`]). Everything it holds is rebuilt from the
/// SSTs on demand.
pub fn clear_projected_read_cache() {
    if let Ok(mut cache) = cache().lock() {
        *cache = Cache::default();
    }
}

/// One builder per key at a time: concurrent statements that miss the same
/// structure wait for the first builder instead of each building it.
async fn single_flight(key: &Key) -> Arc<tokio::sync::Mutex<()>> {
    static INFLIGHT: OnceLock<Mutex<HashMap<Key, std::sync::Weak<tokio::sync::Mutex<()>>>>> =
        OnceLock::new();
    let map = INFLIGHT.get_or_init(Default::default);
    let mut map = map.lock().expect("projected-read in-flight map poisoned");
    if let Some(lock) = map.get(key).and_then(std::sync::Weak::upgrade) {
        return lock;
    }
    map.retain(|_, weak| weak.strong_count() > 0);
    let lock = Arc::new(tokio::sync::Mutex::new(()));
    map.insert(key.clone(), Arc::downgrade(&lock));
    lock
}

// ── Key columns (3.7, `.npp` format 2) ───────────────────────────────

/// Environment switch; `0` / `off` / `false` reads properties from their
/// pages even where a key column exists (the columns are still written;
/// see `NAMIDB_NODE_KEY_COLUMNS` for that).
pub const KEY_COLUMN_READS_ENV: &str = "NAMIDB_KEY_COLUMN_READS";

static KEY_COLUMN_READS_OVERRIDE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
static KEY_COLUMN_LOADS: AtomicU64 = AtomicU64::new(0);

/// Force key-column reads on or off for the whole process (`None` =
/// environment). For tests and benchmarks.
pub fn set_key_column_reads_for_tests(enabled: Option<bool>) {
    KEY_COLUMN_READS_OVERRIDE.store(
        match enabled {
            None => 0,
            Some(true) => 1,
            Some(false) => 2,
        },
        Ordering::Relaxed,
    );
}

/// Key columns loaded into the projected-read cache since process start.
pub fn key_column_loads() -> u64 {
    KEY_COLUMN_LOADS.load(Ordering::Relaxed)
}

fn key_column_reads_enabled() -> bool {
    match KEY_COLUMN_READS_OVERRIDE.load(Ordering::Relaxed) {
        1 => return true,
        2 => return false,
        _ => {}
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| !crate::background::env_flag_off(KEY_COLUMN_READS_ENV))
}

/// Where a property's key column comes from for one chunk.
enum KeyColumnSource {
    Cached(Arc<KeyColumn>),
    /// Not loaded yet: loading decodes this many bytes.
    Unloaded(u64),
}

/// The `(page, first, end)` runs of `rows` (ascending by row) each page of
/// `spans` covers; rows between pages lack the property.
fn page_runs<T>(spans: &[PropertyPageSpan], rows: &[(usize, T)]) -> Vec<PageRun> {
    let mut pages = Vec::new();
    let mut at = 0;
    while at < rows.len() {
        let ordinal = rows[at].0 as u64;
        let page = spans.partition_point(|span| span.last_ordinal < ordinal);
        let Some(span) = spans.get(page) else {
            break;
        };
        if span.first_ordinal > ordinal {
            at += 1;
            continue;
        }
        let end = at + rows[at..].partition_point(|(row, _)| (*row as u64) <= span.last_ordinal);
        pages.push((page, at, end));
        at = end;
    }
    pages
}

// ── The read ─────────────────────────────────────────────────────────

/// The winning version of one id while sources are reconciled.
enum Winner {
    Memtable(Option<NodeView>),
    Sst { desc: usize, row: usize },
}

/// A page-sidecar error the route answers by falling back: the sidecar is
/// missing, fails validation, or refuses the request (a property name past
/// its limits), never a failed read the whole lookup would also hit.
fn declines(error: &Error) -> bool {
    optional_accelerator_fallback(error) || matches!(error, Error::Precondition(_))
}

fn project_view(mut view: NodeView, keep: &BTreeSet<String>) -> NodeView {
    view.properties
        .make_mut()
        .retain(|name, _| keep.contains(name));
    view
}

impl<'a> Snapshot<'a> {
    /// [`Self::batch_lookup_nodes`] with `label = ""` and every view's
    /// properties restricted to `keep`: the same nodes, labels, LSNs and
    /// schema versions, and exactly the properties of `keep` the node has.
    /// See the module documentation for how it avoids decoding whole
    /// records. Output order and duplicates match `ids`.
    pub async fn batch_lookup_nodes_projected(
        &self,
        ids: &[NodeId],
        keep: &BTreeSet<String>,
    ) -> Result<Vec<Option<NodeView>>> {
        namidb_core::profile_scope!("Snapshot::batch_lookup_nodes_projected");
        if ids.is_empty() {
            return Ok(Vec::new());
        }
        if !projected_node_reads_enabled() {
            return self.projected_fallback(ids, keep).await;
        }
        let chunk = super::batch_lookup_chunk_size();
        let mut retained = crate::cancel::RetainMeter::new();
        let mut out = Vec::with_capacity(ids.len());
        for slice in ids.chunks(chunk) {
            crate::cancel::check()?;
            let views = match self.projected_chunk_counted(slice, keep, None).await? {
                Some(views) => views,
                None => self.projected_fallback(slice, keep).await?,
            };
            if retained.active() {
                for view in views.iter().flatten() {
                    retained.add(view.estimated_bytes())?;
                }
            }
            out.extend(views);
        }
        Ok(out)
    }

    /// [`Self::batch_lookup_nodes_projected`] that answers only through the
    /// projected route: `None` (nothing returned) when a chunk would fall
    /// back, so a caller with a better whole-read plan of its own (label
    /// proofs, cached views) can run it instead.
    pub async fn try_batch_lookup_nodes_projected(
        &self,
        ids: &[NodeId],
        keep: &BTreeSet<String>,
    ) -> Result<Option<Vec<Option<NodeView>>>> {
        self.try_batch_lookup_nodes_projected_filtered(ids, keep, None)
            .await
    }

    /// [`Self::try_batch_lookup_nodes_projected`] that evaluates `filter`
    /// on the decoded property pages first: a node it refuses is answered as
    /// `None` without a view (see [`ProjectedNodeFilter`]).
    pub async fn try_batch_lookup_nodes_projected_filtered(
        &self,
        ids: &[NodeId],
        keep: &BTreeSet<String>,
        filter: Option<&dyn ProjectedNodeFilter>,
    ) -> Result<Option<Vec<Option<NodeView>>>> {
        if ids.is_empty() {
            return Ok(Some(Vec::new()));
        }
        if !projected_node_reads_enabled() {
            return Ok(None);
        }
        let chunk = super::batch_lookup_chunk_size();
        let mut retained = crate::cancel::RetainMeter::new();
        let mut out = Vec::with_capacity(ids.len());
        for slice in ids.chunks(chunk) {
            crate::cancel::check()?;
            let Some(views) = self.projected_chunk_counted(slice, keep, filter).await? else {
                return Ok(None);
            };
            if retained.active() {
                for view in views.iter().flatten() {
                    retained.add(view.estimated_bytes())?;
                }
            }
            out.extend(views);
        }
        Ok(Some(out))
    }

    /// [`Self::projected_chunk`], counted; `None` when the chunk misses.
    async fn projected_chunk_counted(
        &self,
        ids: &[NodeId],
        keep: &BTreeSet<String>,
        filter: Option<&dyn ProjectedNodeFilter>,
    ) -> Result<Option<Vec<Option<NodeView>>>> {
        let chunk = if node_directory_enabled() {
            self.projected_chunk_directory(ids, keep, filter).await?
        } else {
            self.projected_chunk(ids, keep, filter).await?
        };
        Ok(match chunk {
            Ok(views) => {
                SERVED.fetch_add(1, Ordering::Relaxed);
                Some(views)
            }
            Err(Miss::Rent) => {
                RENTED.fetch_add(1, Ordering::Relaxed);
                None
            }
            Err(Miss::Decline) => {
                FALLBACKS.fetch_add(1, Ordering::Relaxed);
                None
            }
        })
    }

    async fn projected_fallback(
        &self,
        ids: &[NodeId],
        keep: &BTreeSet<String>,
    ) -> Result<Vec<Option<NodeView>>> {
        Ok(self
            .batch_lookup_nodes("", ids)
            .await?
            .into_iter()
            .map(|view| view.map(|view| project_view(view, keep)))
            .collect())
    }

    /// One chunk through the projected route, or why not (the caller falls
    /// back).
    async fn projected_chunk(
        &self,
        ids: &[NodeId],
        keep: &BTreeSet<String>,
        filter: Option<&dyn ProjectedNodeFilter>,
    ) -> Result<std::result::Result<Vec<Option<NodeView>>, Miss>> {
        // A filter reading a property the read does not keep is ignored.
        let filter = filter.filter(|filter| {
            !filter.properties().is_empty()
                && filter
                    .properties()
                    .iter()
                    .all(|property| keep.contains(property))
        });
        let mut unique: Vec<[u8; 16]> = ids.iter().map(|id| *id.as_bytes()).collect();
        unique.sort_unstable();
        unique.dedup();
        let dict = &self.manifest.manifest.label_dict;

        // Memtable first, as in `batch_lookup_nodes_chunk`.
        let mut winners: HashMap<[u8; 16], (u64, Winner)> = HashMap::new();
        for id_bytes in &unique {
            let id = NodeId::from_uuid(Uuid::from_bytes(*id_bytes));
            if let Some(entry) = self.node_mem_entry(id) {
                let view = match &entry.op {
                    MemOp::Tombstone => None,
                    MemOp::Upsert(payload) => Some(project_view(
                        node_view_from_payload(id, entry.lsn, payload, dict, "")?,
                        keep,
                    )),
                };
                match winners.get(id_bytes) {
                    Some((existing, _)) if *existing >= entry.lsn => {}
                    _ => {
                        winners.insert(*id_bytes, (entry.lsn, Winner::Memtable(view)));
                    }
                }
            }
        }

        // The structural index of every SST the ids overlap (the demand of
        // each is counted even when another one is missing).
        let mut overlapping = Vec::new();
        let mut miss = None;
        for idx in self.manifest.index.node_descriptors() {
            let desc = &self.manifest.manifest.ssts[idx];
            let lo = unique.partition_point(|id| id < &desc.min_key);
            let hi = unique.partition_point(|id| id <= &desc.max_key);
            if lo >= hi {
                continue;
            }
            match self.structural_index(desc, hi - lo).await? {
                Ok(index) => overlapping.push((idx, lo, hi, index)),
                Err(reason) => miss = miss.or(Some(reason)),
            }
        }
        if let Some(reason) = miss {
            return Ok(Err(reason));
        }
        // Node SSTs in descriptor order; a strictly newer LSN replaces.
        let mut indexes: HashMap<usize, Arc<StructuralIndex>> = HashMap::new();
        for (idx, lo, hi, index) in overlapping {
            for id_bytes in &unique[lo..hi] {
                let Some(row) = index.row_of(id_bytes) else {
                    continue;
                };
                let lsn = index.lsns[row];
                match winners.get(id_bytes) {
                    Some((existing, _)) if *existing >= lsn => {}
                    _ => {
                        winners.insert(*id_bytes, (lsn, Winner::Sst { desc: idx, row }));
                    }
                }
            }
            indexes.insert(idx, index);
        }

        // Live SST winners, grouped by SST, in row order.
        let mut by_sst: BTreeMap<usize, Vec<(usize, [u8; 16])>> = BTreeMap::new();
        for (id_bytes, (_, winner)) in &winners {
            if let Winner::Sst { desc, row } = winner {
                if !indexes[desc].is_tombstone(*row) {
                    by_sst.entry(*desc).or_default().push((*row, *id_bytes));
                }
            }
        }
        // Output slots by id: a resolved view is moved into its last slot
        // and cloned only into the others (duplicates are rare).
        let mut slots: HashMap<[u8; 16], Vec<usize>> = HashMap::with_capacity(unique.len());
        for (position, id) in ids.iter().enumerate() {
            slots.entry(*id.as_bytes()).or_default().push(position);
        }
        let mut out: Vec<Option<NodeView>> = vec![None; ids.len()];
        let mut place = |id_bytes: &[u8; 16], view: Option<NodeView>| {
            if let Some(positions) = slots.get(id_bytes) {
                if let Some((last, rest)) = positions.split_last() {
                    for &position in rest {
                        out[position] = view.clone();
                    }
                    out[*last] = view;
                }
            }
        };
        for (idx, mut rows) in by_sst {
            crate::cancel::check()?;
            rows.sort_unstable();
            let desc = &self.manifest.manifest.ssts[idx];
            let index = &indexes[&idx];
            let Some(reader) = self.node_property_reader(desc).await? else {
                return Ok(Err(Miss::Decline));
            };
            if reader.node_count() != desc.row_count {
                return Ok(Err(Miss::Decline));
            }
            // Which page of each kept property every row needs, and what the
            // pages not decoded yet would cost.
            let mut plans: Vec<(&String, Vec<PageRun>)> = Vec::new();
            let mut undecoded_bytes = 0u64;
            // 3.7: a property with a key column (`.npp` format 2) is read
            // from it, one typed array per SST, instead of its pages.
            let mut columns: Vec<(&String, KeyColumnSource)> = Vec::new();
            for property in keep {
                if let Some(source) = self.key_column_source(&reader, desc, property) {
                    if let KeyColumnSource::Unloaded(bytes) = &source {
                        undecoded_bytes = undecoded_bytes.saturating_add(*bytes);
                    }
                    columns.push((property, source));
                    continue;
                }
                let Some(spans) = self.property_spans(&reader, desc, property).await? else {
                    return Ok(Err(Miss::Decline));
                };
                let Some(spans) = spans else {
                    // No row of this SST has the property.
                    continue;
                };
                let mut pages = Vec::new();
                let mut at = 0;
                while at < rows.len() {
                    let ordinal = rows[at].0 as u64;
                    let page = spans.partition_point(|span| span.last_ordinal < ordinal);
                    let Some(span) = spans.get(page) else {
                        break;
                    };
                    if span.first_ordinal > ordinal {
                        // Between two pages: the row lacks the property.
                        at += 1;
                        continue;
                    }
                    let end = at
                        + rows[at..].partition_point(|(row, _)| (*row as u64) <= span.last_ordinal);
                    let cached = cache_contains(&Key::Page(
                        self.sst_cache_path(desc),
                        desc.id,
                        property.clone(),
                        page as u32,
                    ));
                    if !cached {
                        undecoded_bytes = undecoded_bytes.saturating_add(span.decoded_len);
                    }
                    pages.push((page, at, end));
                    at = end;
                }
                plans.push((property, pages));
            }
            if sparse_read_is_cheaper(desc, rows.len(), undecoded_bytes) {
                return Ok(Err(Miss::Decline));
            }
            // Key columns first: each loads once per SST (or is cached); one
            // that fails to load hands its property back to the pages.
            let mut column_plans: Vec<(&String, Vec<PageRun>)> = Vec::new();
            let mut loaded: Vec<(&String, Arc<KeyColumn>)> = Vec::new();
            for (property, source) in columns {
                let column = match source {
                    KeyColumnSource::Cached(column) => Some(column),
                    KeyColumnSource::Unloaded(_) => {
                        self.key_column(&reader, desc, property).await?
                    }
                };
                match column {
                    Some(column) => loaded.push((property, column)),
                    // The column did not load: its pages answer.
                    None => {
                        let Some(spans) = self.property_spans(&reader, desc, property).await?
                        else {
                            return Ok(Err(Miss::Decline));
                        };
                        // A key column exists only where some row has the
                        // property, so its pages exist too; without them the
                        // property is absent from every row.
                        let Some(spans) = spans else {
                            continue;
                        };
                        column_plans.push((property, page_runs(&spans, &rows)));
                    }
                }
            }
            // Fetch and decode the pages a few at a time: on a cold reader each
            // is a round trip of its own. With a filter, its properties' pages
            // and columns come first; the other properties are then read only
            // for the rows it passes.
            let is_filtered = |property: &String| {
                filter.is_some_and(|filter| filter.properties().contains(property))
            };
            let (first, second): (Vec<_>, Vec<_>) = plans
                .iter()
                .chain(column_plans.iter())
                .partition(|(property, _)| filter.is_none() || is_filtered(property));
            let (first_columns, second_columns): (Vec<_>, Vec<_>) = loaded
                .into_iter()
                .partition(|(property, _)| filter.is_none() || is_filtered(property));
            let mut properties: Vec<BTreeMap<String, Value>> = vec![BTreeMap::new(); rows.len()];
            let mut pass: Option<Vec<bool>> = None;
            if let Some(filter) = filter {
                // The filter's values go to one flat array, not to per-row
                // maps: a refused row costs a slot per property, no view.
                let slots = filter.properties();
                let width = slots.len();
                let mut values: Vec<Option<Value>> = vec![None; rows.len() * width];
                let filled = self
                    .fill_planned(
                        &reader,
                        desc,
                        &rows,
                        &first,
                        None,
                        |position, property, value| {
                            if let Some(slot) = slots.iter().position(|name| name == property) {
                                values[position * width + slot] = Some(value);
                            }
                        },
                    )
                    .await?;
                if !filled {
                    return Ok(Err(Miss::Decline));
                }
                // A row whose value of a filter property lies in its key-column
                // block's range, a range the filter refuses as a whole
                // (`ProjectedNodeFilter::range_may_pass`), is refused without
                // evaluating the filter.
                let mut refused = vec![false; rows.len()];
                for (property, column) in &first_columns {
                    let Some(slot) = slots.iter().position(|name| name == *property) else {
                        continue;
                    };
                    let mut verdict: Option<(u64, bool)> = None;
                    for (position, (row, _)) in rows.iter().enumerate() {
                        if refused[position] {
                            continue;
                        }
                        let ordinal = *row as u64;
                        if key_column_ranges_enabled() && column.in_block_range(ordinal) {
                            let window = column.window_of(ordinal);
                            let may_pass = match verdict {
                                Some((at, may_pass)) if at == window => may_pass,
                                _ => {
                                    let may_pass =
                                        column.block_range(ordinal).is_none_or(|(min, max)| {
                                            filter.range_may_pass(slot, &min, &max)
                                        });
                                    verdict = Some((window, may_pass));
                                    may_pass
                                }
                            };
                            if !may_pass {
                                refused[position] = true;
                                continue;
                            }
                        }
                        if let Some(value) = column.get(ordinal).to_value() {
                            values[position * width + slot] = Some(value);
                        }
                    }
                }
                let mut verdicts = Vec::with_capacity(rows.len());
                let mut dropped = 0u64;
                for (position, row_values) in values.chunks_mut(width.max(1)).enumerate() {
                    let accepted = !refused[position] && filter.accepts(row_values);
                    if refused[position] {
                        RANGE_REFUSED.fetch_add(1, Ordering::Relaxed);
                    }
                    if accepted {
                        for (slot, value) in row_values.iter_mut().enumerate() {
                            if let Some(value) = value.take() {
                                properties[position].insert(slots[slot].clone(), value);
                            }
                        }
                    } else {
                        dropped += 1;
                    }
                    verdicts.push(accepted);
                }
                FILTERED.fetch_add(dropped, Ordering::Relaxed);
                pass = Some(verdicts);
            } else if !self
                .fill_planned(
                    &reader,
                    desc,
                    &rows,
                    &first,
                    None,
                    |position, property, value| {
                        properties[position].insert(property.clone(), value);
                    },
                )
                .await?
            {
                return Ok(Err(Miss::Decline));
            }
            let columns_left = if filter.is_none() {
                first_columns
            } else {
                second_columns
            };
            for (property, column) in &columns_left {
                for (position, (row, _)) in rows.iter().enumerate() {
                    if pass.as_ref().is_some_and(|pass| !pass[position]) {
                        continue;
                    }
                    if let Some(value) = column.get(*row as u64).to_value() {
                        properties[position].insert((*property).clone(), value);
                    }
                }
            }
            if !self
                .fill_planned(
                    &reader,
                    desc,
                    &rows,
                    &second,
                    pass.as_deref(),
                    |position, property, value| {
                        properties[position].insert(property.clone(), value);
                    },
                )
                .await?
            {
                return Ok(Err(Miss::Decline));
            }
            let mut label_names: HashMap<u32, crate::read::LabelSet> = HashMap::new();
            for (position, ((row, id_bytes), properties)) in
                rows.into_iter().zip(properties).enumerate()
            {
                if pass.as_ref().is_some_and(|pass| !pass[position]) {
                    // Refused by the filter: answered as `None`.
                    continue;
                }
                let set = index.row_label_set[row];
                let labels = label_names
                    .entry(set)
                    .or_insert_with(|| {
                        labels_from_ids(&index.label_sets[set as usize], dict, &desc.scope)
                    })
                    .clone();
                place(
                    &id_bytes,
                    Some(NodeView {
                        id: NodeId::from_uuid(Uuid::from_bytes(id_bytes)),
                        labels,
                        properties: properties.into(),
                        lsn: index.lsns[row],
                        schema_version: index.schema_version(row),
                    }),
                );
            }
        }
        // Memtable winners (SST tombstones and absent ids stay `None`).
        for (id_bytes, (_, winner)) in winners {
            if let Winner::Memtable(view) = winner {
                place(&id_bytes, view);
            }
        }
        Ok(Ok(out))
    }

    /// [`Self::projected_chunk`] through the node directory (3.7): each
    /// id's row is found through its SSTs' id tables, versions are
    /// reconciled by input position (no map per chunk; a repeated id
    /// resolves to the same version each time), rows are sorted only when a
    /// property is read from its pages, a key column is read once per row,
    /// and a filter decides on typed cells
    /// ([`ProjectedNodeFilter::decide`]) before any value is built. The
    /// answer is the same as [`Self::projected_chunk`]'s.
    async fn projected_chunk_directory(
        &self,
        ids: &[NodeId],
        keep: &BTreeSet<String>,
        filter: Option<&dyn ProjectedNodeFilter>,
    ) -> Result<std::result::Result<Vec<Option<NodeView>>, Miss>> {
        // A filter reading a property the read does not keep is ignored.
        let filter = filter.filter(|filter| {
            !filter.properties().is_empty()
                && filter
                    .properties()
                    .iter()
                    .all(|property| keep.contains(property))
        });
        let dict = &self.manifest.manifest.label_dict;

        /// The winning version of one input position.
        #[derive(Clone, Copy)]
        enum Won {
            Nothing,
            /// `views[at]` of the memtable's versions.
            Memtable {
                lsn: u64,
                at: u32,
            },
            Sst {
                lsn: u64,
                slot: u32,
                row: u32,
            },
        }
        impl Won {
            fn lsn(self) -> Option<u64> {
                match self {
                    Won::Nothing => None,
                    Won::Memtable { lsn, .. } | Won::Sst { lsn, .. } => Some(lsn),
                }
            }
        }

        // Memtable first, as in `batch_lookup_nodes_chunk`.
        let mut winners = vec![Won::Nothing; ids.len()];
        let mut memtable_views: Vec<Option<NodeView>> = Vec::new();
        let memtable_empty =
            self.memtable.is_empty() && self.overlay.as_ref().is_none_or(|o| o.is_empty());
        if !memtable_empty {
            for (position, id) in ids.iter().enumerate() {
                if let Some(entry) = self.node_mem_entry(*id) {
                    let view = match &entry.op {
                        MemOp::Tombstone => None,
                        MemOp::Upsert(payload) => Some(project_view(
                            node_view_from_payload(*id, entry.lsn, payload, dict, "")?,
                            keep,
                        )),
                    };
                    let at = u32::try_from(memtable_views.len())
                        .map_err(|_| Error::invariant("projected chunk exceeds u32"))?;
                    memtable_views.push(view);
                    winners[position] = Won::Memtable { lsn: entry.lsn, at };
                }
            }
        }

        // The structural index of every SST the ids overlap (the demand of
        // each is counted even when another one is missing).
        let Some(low) = ids.iter().map(|id| *id.as_bytes()).min() else {
            return Ok(Ok(Vec::new()));
        };
        let high = ids.iter().map(|id| *id.as_bytes()).max().unwrap_or(low);
        let mut overlapping: Vec<(usize, Arc<StructuralIndex>)> = Vec::new();
        let mut miss = None;
        for idx in self.manifest.index.node_descriptors() {
            let desc = &self.manifest.manifest.ssts[idx];
            if desc.max_key < low || desc.min_key > high {
                continue;
            }
            let demand = ids
                .iter()
                .filter(|id| {
                    let id = id.as_bytes();
                    *id >= desc.min_key && *id <= desc.max_key
                })
                .count();
            if demand == 0 {
                continue;
            }
            match self.structural_index(desc, demand).await? {
                Ok(index) => overlapping.push((idx, index)),
                Err(reason) => miss = miss.or(Some(reason)),
            }
        }
        if let Some(reason) = miss {
            return Ok(Err(reason));
        }
        // Node SSTs in descriptor order; a strictly newer LSN replaces.
        let mut positions: Vec<usize> = Vec::with_capacity(ids.len());
        let mut keys: Vec<&[u8; 16]> = Vec::with_capacity(ids.len());
        let mut found: Vec<Option<usize>> = Vec::with_capacity(ids.len());
        for (slot, (idx, index)) in overlapping.iter().enumerate() {
            let desc = &self.manifest.manifest.ssts[*idx];
            let slot = slot as u32;
            positions.clear();
            keys.clear();
            found.clear();
            for (position, id) in ids.iter().enumerate() {
                let id = id.as_bytes();
                if *id >= desc.min_key && *id <= desc.max_key {
                    positions.push(position);
                    keys.push(id);
                }
            }
            index.rows_of(&keys, &mut found);
            for (&position, row) in positions.iter().zip(&found) {
                let Some(row) = *row else {
                    continue;
                };
                let lsn = index.lsns[row];
                if winners[position]
                    .lsn()
                    .is_some_and(|existing| existing >= lsn)
                {
                    continue;
                }
                let row =
                    u32::try_from(row).map_err(|_| Error::invariant("node SST row exceeds u32"))?;
                winners[position] = Won::Sst { lsn, slot, row };
            }
        }

        // Live SST winners, grouped by SST: `(row, input position)`.
        let mut by_slot: Vec<Vec<(usize, u32)>> = vec![Vec::new(); overlapping.len()];
        let mut out: Vec<Option<NodeView>> = vec![None; ids.len()];
        for (position, won) in winners.iter().enumerate() {
            match *won {
                Won::Nothing => {}
                Won::Memtable { at, .. } => {
                    out[position] = memtable_views[at as usize].take();
                }
                Won::Sst { slot, row, .. } => {
                    if !overlapping[slot as usize].1.is_tombstone(row as usize) {
                        by_slot[slot as usize].push((row as usize, position as u32));
                    }
                }
            }
        }
        for (slot, mut rows) in by_slot.into_iter().enumerate() {
            if rows.is_empty() {
                continue;
            }
            crate::cancel::check()?;
            let (idx, index) = &overlapping[slot];
            let desc = &self.manifest.manifest.ssts[*idx];
            let Some(reader) = self.node_property_reader(desc).await? else {
                return Ok(Err(Miss::Decline));
            };
            if reader.node_count() != desc.row_count {
                return Ok(Err(Miss::Decline));
            }
            let path = self.sst_cache_path(desc);
            // A property with a key column (`.npp` format 2) is read from
            // it; the others from their pages, which need the rows in order.
            let mut undecoded_bytes = 0u64;
            let mut columns: Vec<(&String, KeyColumnSource)> = Vec::new();
            let mut paged: Vec<(&String, Arc<Vec<PropertyPageSpan>>)> = Vec::new();
            for property in keep {
                if let Some(source) = self.key_column_source(&reader, desc, property) {
                    if let KeyColumnSource::Unloaded(bytes) = &source {
                        undecoded_bytes = undecoded_bytes.saturating_add(*bytes);
                    }
                    columns.push((property, source));
                    continue;
                }
                let Some(spans) = self.property_spans(&reader, desc, property).await? else {
                    return Ok(Err(Miss::Decline));
                };
                // `None`: no row of this SST has the property.
                if let Some(spans) = spans {
                    paged.push((property, spans));
                }
            }
            let mut sorted = false;
            let mut plans: Vec<(&String, Vec<PageRun>)> = Vec::new();
            if !paged.is_empty() {
                rows.sort_unstable();
                sorted = true;
                for (property, spans) in &paged {
                    let pages = page_runs(spans, &rows);
                    for &(page, _, _) in &pages {
                        let cached = cache_contains(&Key::Page(
                            path.clone(),
                            desc.id,
                            (*property).clone(),
                            page as u32,
                        ));
                        if !cached {
                            undecoded_bytes =
                                undecoded_bytes.saturating_add(spans[page].decoded_len);
                        }
                    }
                    plans.push((*property, pages));
                }
            }
            if sparse_read_is_cheaper(desc, rows.len(), undecoded_bytes) {
                return Ok(Err(Miss::Decline));
            }
            // Key columns: each loads once per SST (or is cached); one that
            // fails to load hands its property back to the pages.
            let mut column_plans: Vec<(&String, Vec<PageRun>)> = Vec::new();
            let mut loaded: Vec<(&String, Arc<KeyColumn>)> = Vec::new();
            for (property, source) in columns {
                let column = match source {
                    KeyColumnSource::Cached(column) => Some(column),
                    KeyColumnSource::Unloaded(_) => {
                        self.key_column(&reader, desc, property).await?
                    }
                };
                match column {
                    Some(column) => loaded.push((property, column)),
                    None => {
                        let Some(spans) = self.property_spans(&reader, desc, property).await?
                        else {
                            return Ok(Err(Miss::Decline));
                        };
                        let Some(spans) = spans else {
                            continue;
                        };
                        if !sorted {
                            // No property was planned by row yet.
                            rows.sort_unstable();
                            sorted = true;
                        }
                        column_plans.push((property, page_runs(&spans, &rows)));
                    }
                }
            }
            let is_filtered = |property: &String| {
                filter.is_some_and(|filter| filter.properties().contains(property))
            };
            let (first, second): (Vec<_>, Vec<_>) = plans
                .iter()
                .chain(column_plans.iter())
                .partition(|(property, _)| filter.is_none() || is_filtered(property));
            let (first_columns, second_columns): (Vec<_>, Vec<_>) = loaded
                .into_iter()
                .partition(|(property, _)| filter.is_none() || is_filtered(property));
            let mut properties: Vec<BTreeMap<String, Value>> = vec![BTreeMap::new(); rows.len()];
            let mut pass: Option<Vec<bool>> = None;
            if let Some(filter) = filter {
                let slots = filter.properties();
                let width = slots.len();
                // The filter's page values go to one flat array; key-column
                // cells are read in place.
                let mut values: Vec<Option<Value>> = vec![None; rows.len() * width];
                let filled = self
                    .fill_planned(
                        &reader,
                        desc,
                        &rows,
                        &first,
                        None,
                        |position, property, value| {
                            if let Some(slot) = slots.iter().position(|name| name == property) {
                                values[position * width + slot] = Some(value);
                            }
                        },
                    )
                    .await?;
                if !filled {
                    return Ok(Err(Miss::Decline));
                }
                let slot_columns: Vec<Option<&KeyColumn>> = slots
                    .iter()
                    .map(|name| {
                        first_columns
                            .iter()
                            .find(|(property, _)| *property == name)
                            .map(|(_, column)| column.as_ref())
                    })
                    .collect();
                // Each key column's cells first, in one tight loop per
                // column: the reads are independent, so their cache misses
                // overlap instead of waiting one by one inside the filter.
                let gathered: Vec<Option<Vec<KeyCell<'_>>>> = slot_columns
                    .iter()
                    .map(|column| {
                        column.map(|column| {
                            rows.iter()
                                .map(|(row, _)| column.get(*row as u64))
                                .collect()
                        })
                    })
                    .collect();
                let ranges = key_column_ranges_enabled();
                // Per slot and block window, whether its range may pass
                // (judged once per chunk: rows arrive in any order).
                let mut windows: Vec<Vec<Option<bool>>> = vec![Vec::new(); width];
                let mut cells: Vec<FilterCell<'_>> = Vec::with_capacity(width);
                let mut scratch: Vec<Option<Value>> = Vec::with_capacity(width);
                let mut verdicts = Vec::with_capacity(rows.len());
                let (mut dropped, mut by_range, mut typed) = (0u64, 0u64, 0u64);
                for (position, (row, _)) in rows.iter().enumerate() {
                    let ordinal = *row as u64;
                    cells.clear();
                    // A row whose value of a filter property lies in its
                    // key-column block's range, a range the filter refuses
                    // as a whole (`ProjectedNodeFilter::range_may_pass`), is
                    // refused without evaluating the filter.
                    let mut refused = false;
                    for (slot, column) in slot_columns.iter().enumerate() {
                        let cell = match (column, &gathered[slot]) {
                            (Some(column), Some(cells)) => {
                                let cell = cells[position];
                                let ranged = match cell {
                                    KeyCell::Bool(_)
                                    | KeyCell::I64(_)
                                    | KeyCell::Date(_)
                                    | KeyCell::DateTime(_) => true,
                                    KeyCell::F64(value) => !value.is_nan(),
                                    KeyCell::Absent | KeyCell::Null | KeyCell::Str(_) => false,
                                };
                                if ranges && ranged && !refused {
                                    let window = column.window_of(ordinal) as usize;
                                    let judged = &mut windows[slot];
                                    if judged.len() <= window {
                                        judged.resize(window + 1, None);
                                    }
                                    let may_pass = match judged[window] {
                                        Some(may_pass) => may_pass,
                                        None => {
                                            let may_pass = column.block_range(ordinal).is_none_or(
                                                |(min, max)| {
                                                    filter.range_may_pass(slot, &min, &max)
                                                },
                                            );
                                            judged[window] = Some(may_pass);
                                            may_pass
                                        }
                                    };
                                    refused = !may_pass;
                                }
                                FilterCell::Key(cell)
                            }
                            _ => FilterCell::Value(values[position * width + slot].as_ref()),
                        };
                        cells.push(cell);
                    }
                    let accepted = if refused {
                        by_range += 1;
                        false
                    } else {
                        match filter.decide(&cells) {
                            Some(verdict) => {
                                typed += 1;
                                verdict
                            }
                            None => {
                                scratch.clear();
                                scratch.extend(cells.iter().map(|cell| cell.to_value()));
                                filter.accepts(&scratch)
                            }
                        }
                    };
                    if accepted {
                        for (slot, cell) in cells.iter().enumerate() {
                            if let Some(value) = cell.to_value() {
                                properties[position].insert(slots[slot].clone(), value);
                            }
                        }
                    } else {
                        dropped += 1;
                    }
                    verdicts.push(accepted);
                }
                FILTERED.fetch_add(dropped, Ordering::Relaxed);
                RANGE_REFUSED.fetch_add(by_range, Ordering::Relaxed);
                TYPED_DECISIONS.fetch_add(typed, Ordering::Relaxed);
                pass = Some(verdicts);
            } else if !self
                .fill_planned(
                    &reader,
                    desc,
                    &rows,
                    &first,
                    None,
                    |position, property, value| {
                        properties[position].insert(property.clone(), value);
                    },
                )
                .await?
            {
                return Ok(Err(Miss::Decline));
            }
            let columns_left = if filter.is_none() {
                first_columns
            } else {
                second_columns
            };
            for (property, column) in &columns_left {
                for (position, (row, _)) in rows.iter().enumerate() {
                    if pass.as_ref().is_some_and(|pass| !pass[position]) {
                        continue;
                    }
                    if let Some(value) = column.get(*row as u64).to_value() {
                        properties[position].insert((*property).clone(), value);
                    }
                }
            }
            if !self
                .fill_planned(
                    &reader,
                    desc,
                    &rows,
                    &second,
                    pass.as_deref(),
                    |position, property, value| {
                        properties[position].insert(property.clone(), value);
                    },
                )
                .await?
            {
                return Ok(Err(Miss::Decline));
            }
            let mut label_names: HashMap<u32, crate::read::LabelSet> = HashMap::new();
            for (at, ((row, position), properties)) in rows.into_iter().zip(properties).enumerate()
            {
                if pass.as_ref().is_some_and(|pass| !pass[at]) {
                    // Refused by the filter: answered as `None`.
                    continue;
                }
                let set = index.row_label_set[row];
                let labels = label_names
                    .entry(set)
                    .or_insert_with(|| {
                        labels_from_ids(&index.label_sets[set as usize], dict, &desc.scope)
                    })
                    .clone();
                out[position as usize] = Some(NodeView {
                    id: ids[position as usize],
                    labels,
                    properties: properties.into(),
                    lsn: index.lsns[row],
                    schema_version: index.schema_version(row),
                });
            }
        }
        Ok(Ok(out))
    }

    /// Decode the planned pages of `plans` (a few at a time) and fill their
    /// values to `put` (by position in `rows`). With `pass`, only rows it
    /// marks are filled and a page none of them needs is not read. `false`
    /// when a page is unavailable (the chunk declines).
    async fn fill_planned<T>(
        &self,
        reader: &NodePropertyPageReader,
        desc: &SstDescriptor,
        rows: &[(usize, T)],
        plans: &[&(&String, Vec<PageRun>)],
        pass: Option<&[bool]>,
        mut put: impl FnMut(usize, &String, Value),
    ) -> Result<bool> {
        let needed = |at: usize, end: usize| pass.is_none_or(|pass| pass[at..end].contains(&true));
        let wanted: Vec<(&String, PageRun)> = plans
            .iter()
            .flat_map(|(property, pages)| {
                pages
                    .iter()
                    .filter(|&&(_, at, end)| needed(at, end))
                    .map(move |page| (*property, *page))
            })
            .collect();
        for wave in wanted.chunks(PAGE_FETCH_FAN_OUT) {
            let mut fetches = Vec::with_capacity(wave.len());
            for (property, (page, _, _)) in wave {
                fetches.push(self.decoded_page(reader, desc, property, *page));
            }
            let decoded = futures::future::join_all(fetches).await;
            for ((property, (_, at, end)), page) in wave.iter().zip(decoded) {
                let Some(page) = page? else {
                    return Ok(false);
                };
                for position in *at..*end {
                    if pass.is_some_and(|pass| !pass[position]) {
                        continue;
                    }
                    if let Some(value) = page.value_at(rows[position].0 as u64) {
                        put(position, property, value);
                    }
                }
            }
        }
        Ok(true)
    }

    /// The page spans of `property` in `desc` (cached): `Some(None)` when no
    /// row of the SST has it, `None` when the sidecar declines.
    async fn property_spans(
        &self,
        reader: &NodePropertyPageReader,
        desc: &SstDescriptor,
        property: &str,
    ) -> Result<Option<Option<Arc<Vec<PropertyPageSpan>>>>> {
        let key = Key::Spans(self.sst_cache_path(desc), desc.id, property.to_string());
        if let Some(Entry::Spans(spans)) = cache_get(&key) {
            return Ok(Some(spans));
        }
        match reader.property_page_spans(property).await {
            Ok(spans) => {
                let spans = spans.map(Arc::new);
                let weight = spans.as_ref().map_or(0, |spans| spans.len() * 32);
                cache_insert(key, Entry::Spans(spans.clone()), weight);
                Ok(Some(spans))
            }
            Err(error) if declines(&error) => Ok(None),
            Err(error) => Err(error),
        }
    }

    /// Whether `property` has a key column in `reader`'s object: the cached
    /// column, or the decoded bytes loading it would cost. No I/O.
    fn key_column_source(
        &self,
        reader: &NodePropertyPageReader,
        desc: &SstDescriptor,
        property: &str,
    ) -> Option<KeyColumnSource> {
        if !key_column_reads_enabled() {
            return None;
        }
        let meta = reader.key_column_meta(property)?;
        let key = Key::Column(self.sst_cache_path(desc), desc.id, property.to_string());
        if let Some(Entry::KeyColumn(column)) = cache_get(&key) {
            return Some(KeyColumnSource::Cached(column));
        }
        let decoded: u64 = meta
            .blocks
            .iter()
            .map(|block| u64::from(block.decoded_len))
            .sum();
        // A column that cannot be cached (see `key_column`) would be decoded
        // and dropped on every read: its pages answer instead.
        if decoded > (budget_bytes() / 2) as u64 {
            return None;
        }
        Some(KeyColumnSource::Unloaded(decoded))
    }

    /// `property`'s key column of `desc`, loaded once and cached; `None`
    /// when it fails validation (the pages then answer) or does not fit the
    /// cache budget.
    async fn key_column(
        &self,
        reader: &NodePropertyPageReader,
        desc: &SstDescriptor,
        property: &str,
    ) -> Result<Option<Arc<KeyColumn>>> {
        let key = Key::Column(self.sst_cache_path(desc), desc.id, property.to_string());
        if let Some(Entry::KeyColumn(column)) = cache_get(&key) {
            return Ok(Some(column));
        }
        let flight = single_flight(&key).await;
        let _guard = flight.lock().await;
        if let Some(Entry::KeyColumn(column)) = cache_get(&key) {
            return Ok(Some(column));
        }
        let column = match reader.load_key_column(property).await {
            Ok(Some(column)) => Arc::new(column),
            Ok(None) => return Ok(None),
            Err(error) if declines(&error) || matches!(error, Error::Corrupted { .. }) => {
                tracing::warn!(
                    path = %desc.path,
                    property,
                    error = %error,
                    "node key column unavailable; reading its property pages"
                );
                return Ok(None);
            }
            Err(error) => return Err(error),
        };
        let weight = column.estimated_bytes();
        if weight > budget_bytes() / 2 {
            return Ok(None);
        }
        KEY_COLUMN_LOADS.fetch_add(1, Ordering::Relaxed);
        cache_insert(key, Entry::KeyColumn(column.clone()), weight);
        Ok(Some(column))
    }

    async fn decoded_page(
        &self,
        reader: &NodePropertyPageReader,
        desc: &SstDescriptor,
        property: &str,
        page: usize,
    ) -> Result<Option<Arc<DecodedPage>>> {
        let key = Key::Page(
            self.sst_cache_path(desc),
            desc.id,
            property.to_string(),
            u32::try_from(page).map_err(|_| Error::invariant("node property page exceeds u32"))?,
        );
        if let Some(Entry::Page(decoded)) = cache_get(&key) {
            return Ok(Some(decoded));
        }
        let flight = single_flight(&key).await;
        let _guard = flight.lock().await;
        if let Some(Entry::Page(decoded)) = cache_get(&key) {
            return Ok(Some(decoded));
        }
        let rows = match reader.decode_property_page(property, page).await {
            Ok(rows) => rows,
            Err(error) if declines(&error) => return Ok(None),
            Err(error) => return Err(error),
        };
        let decoded = Arc::new(DecodedPage::from_rows(rows));
        cache_insert(key, Entry::Page(decoded.clone()), decoded.weight);
        Ok(Some(decoded))
    }

    /// The structural index of `desc` for a read of `demand` of its ids:
    /// built once enough ids have asked for it (see
    /// [`BUILD_DEMAND_DIVISOR`]); `Miss::Decline` when it does not fit the
    /// budget or the SST has no usable property pages.
    async fn structural_index(
        &self,
        desc: &SstDescriptor,
        demand: usize,
    ) -> Result<std::result::Result<Arc<StructuralIndex>, Miss>> {
        let key = Key::Structural(self.sst_cache_path(desc), desc.id);
        if let Some(Entry::Structural(index)) = cache_get(&key) {
            return Ok(Ok(index));
        }
        if StructuralIndex::estimate(desc.row_count) > budget_bytes() / 4 * 3 {
            return Ok(Err(Miss::Decline));
        }
        // Without property pages the index is of no use: decline before
        // reading anything.
        if desc
            .node_locator
            .as_ref()
            .and_then(|locator| locator.property_pages.as_ref())
            .is_none()
        {
            return Ok(Err(Miss::Decline));
        }
        if !demand_reached(&key, desc.row_count, demand) {
            return Ok(Err(Miss::Rent));
        }
        // 3.7 cold path: the threshold was reached by many reads together
        // (point reads, small hops), not by this one. Build the index in the
        // background and read this one whole, so a small read never waits
        // for a structural scan of the whole SST.
        let own_demand_suffices =
            (demand as u64).saturating_mul(BUILD_DEMAND_DIVISOR) >= desc.row_count;
        if !own_demand_suffices && background_index_builds_enabled() {
            if let Ok(runtime) = tokio::runtime::Handle::try_current() {
                let build = self.structural_build(desc);
                runtime.spawn(async move {
                    let flight = single_flight(&key).await;
                    let _guard = flight.lock().await;
                    if cache_contains(&key) {
                        return;
                    }
                    match build.run().await {
                        Ok(Some(index)) => {
                            let index = Arc::new(index);
                            let weight = index.weight();
                            cache_insert(key, Entry::Structural(index), weight);
                            BACKGROUND_BUILDS.fetch_add(1, Ordering::Relaxed);
                        }
                        Ok(None) => {}
                        Err(error) => {
                            tracing::debug!(%error, "background structural index build failed");
                        }
                    }
                });
                return Ok(Err(Miss::Rent));
            }
        }
        let flight = single_flight(&key).await;
        let _guard = flight.lock().await;
        if let Some(Entry::Structural(index)) = cache_get(&key) {
            return Ok(Ok(index));
        }
        let Some(index) = self.build_structural_index(desc).await? else {
            return Ok(Err(Miss::Decline));
        };
        let index = Arc::new(index);
        cache_insert(key, Entry::Structural(index.clone()), index.weight());
        Ok(Ok(index))
    }

    fn sst_cache_path(&self, desc: &SstDescriptor) -> String {
        format!("{}/{}", self.paths.namespace_prefix().as_ref(), desc.path)
    }

    async fn build_structural_index(
        &self,
        desc: &SstDescriptor,
    ) -> Result<Option<StructuralIndex>> {
        self.structural_build(desc).run().await
    }

    /// What building `desc`'s structural index needs, owned (so a
    /// background task can run it).
    fn structural_build(&self, desc: &SstDescriptor) -> StructuralBuild {
        StructuralBuild {
            store: self.store.clone(),
            absolute: self.sst_cache_path(desc),
            size_bytes: desc.size_bytes,
            row_count: desc.row_count,
            label_def: self.label_def_for_node_sst(desc),
            cache: self.cache.clone(),
        }
    }
}

/// Environment switch of the background structural-index builds (3.7);
/// `0` builds the index inside the read that reaches the threshold, as the
/// first 3.7 builds did.
pub const PROJECTED_BACKGROUND_INDEX_ENV: &str = "NAMIDB_PROJECTED_BACKGROUND_INDEX";

static BACKGROUND_BUILDS: AtomicU64 = AtomicU64::new(0);

/// Structural indexes built in the background since process start.
pub fn projected_background_index_builds() -> u64 {
    BACKGROUND_BUILDS.load(Ordering::Relaxed)
}

fn background_index_builds_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| !crate::background::env_flag_off(PROJECTED_BACKGROUND_INDEX_ENV))
}

/// The inputs of one structural-index build.
struct StructuralBuild {
    store: Arc<dyn object_store::ObjectStore>,
    absolute: String,
    size_bytes: u64,
    row_count: u64,
    label_def: namidb_core::schema::LabelDef,
    cache: Option<crate::cache::SstCache>,
}

impl StructuralBuild {
    async fn run(self) -> Result<Option<StructuralIndex>> {
        let absolute = self.absolute;
        let label_def = self.label_def;
        let cached_metadata = self
            .cache
            .as_ref()
            .and_then(|cache| cache.get_metadata(&absolute));
        let metadata_was_cached = cached_metadata.is_some();
        let (mut stream, metadata) = node_scan_limited_async(
            self.store.clone(),
            Path::from(absolute.clone()),
            self.size_bytes,
            &label_def,
            &[],
            Some(&[]),
            cached_metadata,
        )
        .await?;
        if !metadata_was_cached {
            if let Some(cache) = &self.cache {
                cache.insert_metadata(absolute, metadata);
            }
        }
        let rows = usize::try_from(self.row_count).unwrap_or(usize::MAX);
        let mut ids: Vec<[u8; 16]> = Vec::with_capacity(rows);
        let mut lsns: Vec<u64> = Vec::with_capacity(rows);
        let mut tombstones: Vec<u64> = Vec::new();
        let mut row_label_set: Vec<u32> = Vec::with_capacity(rows);
        let mut label_sets: Vec<Vec<u32>> = Vec::new();
        let mut set_ids: HashMap<Vec<u32>, u32> = HashMap::new();
        let mut versions: Vec<u64> = Vec::with_capacity(rows);
        let mut labels: Vec<u32> = Vec::new();
        while let Some(batches) = stream.next_row_group().await? {
            for batch in batches {
                let batch = batch.map_err(|error| {
                    Error::invariant(format!("structural node index read: {error}"))
                })?;
                crate::cancel::check()?;
                let id_col = batch
                    .column_by_name(COL_NODE_ID)
                    .and_then(|column| column.as_any().downcast_ref::<FixedSizeBinaryArray>())
                    .ok_or_else(|| Error::invariant("node_id column missing"))?;
                let tomb_col = batch
                    .column_by_name(COL_TOMBSTONE)
                    .and_then(|column| column.as_any().downcast_ref::<BooleanArray>())
                    .ok_or_else(|| Error::invariant("tombstone column missing"))?;
                let lsn_col = batch
                    .column_by_name(COL_LSN)
                    .and_then(|column| column.as_any().downcast_ref::<UInt64Array>())
                    .ok_or_else(|| Error::invariant("lsn column missing"))?;
                let version_col = batch
                    .column_by_name(SCHEMA_VERSION)
                    .and_then(|column| column.as_any().downcast_ref::<UInt64Array>())
                    .ok_or_else(|| Error::invariant("__schema_version column missing"))?;
                let label_col = batch
                    .column_by_name(COL_LABELS)
                    .and_then(|column| column.as_any().downcast_ref::<ListArray>());
                for row in 0..batch.num_rows() {
                    let id: [u8; 16] = id_col
                        .value(row)
                        .try_into()
                        .map_err(|_| Error::invariant("node_id row length != 16"))?;
                    if ids.last().is_some_and(|previous| *previous >= id) {
                        // Not strictly ascending: binary search would lie.
                        return Ok(None);
                    }
                    let position = ids.len();
                    ids.push(id);
                    lsns.push(lsn_col.value(row));
                    versions.push(version_col.value(row));
                    if tomb_col.value(row) {
                        let word = position / 64;
                        if tombstones.len() <= word {
                            tombstones.resize(word + 1, 0);
                        }
                        tombstones[word] |= 1u64 << (position % 64);
                    }
                    labels.clear();
                    if let Some(list) = label_col.filter(|list| !list.is_null(row)) {
                        let values = list.value(row);
                        if let Some(values) = values.as_any().downcast_ref::<UInt32Array>() {
                            labels.extend(
                                (0..values.len())
                                    .filter(|&i| !values.is_null(i))
                                    .map(|i| values.value(i)),
                            );
                        }
                    }
                    let set = match set_ids.get(labels.as_slice()) {
                        Some(set) => *set,
                        None => {
                            let set = u32::try_from(label_sets.len())
                                .map_err(|_| Error::invariant("label sets exceed u32"))?;
                            label_sets.push(labels.clone());
                            set_ids.insert(labels.clone(), set);
                            set
                        }
                    };
                    row_label_set.push(set);
                }
            }
        }
        if ids.len() as u64 != self.row_count {
            return Ok(None);
        }
        let schema_versions = match versions.first() {
            Some(first) if versions.iter().all(|version| version == first) => {
                SchemaVersions::Constant(*first)
            }
            None => SchemaVersions::Constant(0),
            Some(_) => SchemaVersions::PerRow(versions),
        };
        let directory = if node_directory_enabled() {
            node_directory::IdTable::build(&ids)
        } else {
            None
        };
        Ok(Some(StructuralIndex {
            ids,
            directory,
            lsns,
            tombstones,
            row_label_set,
            label_sets,
            schema_versions,
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn page(rows: usize) -> Entry {
        Entry::Page(Arc::new(DecodedPage::from_rows(
            (0..rows as u64)
                .map(|ordinal| (ordinal, PropertyCell::Value(Value::I64(ordinal as i64))))
                .collect(),
        )))
    }

    fn key(n: u32) -> Key {
        Key::Page("p".into(), Uuid::nil(), "x".into(), n)
    }

    #[test]
    fn the_node_directory_is_weighed_with_its_structural_index() {
        let ids: Vec<[u8; 16]> = (0..10_000u128)
            .map(|i| ((i + 1) << 64 | 0x5a5a).to_be_bytes())
            .collect();
        let index = |directory| StructuralIndex {
            directory,
            lsns: vec![1; ids.len()],
            tombstones: Vec::new(),
            row_label_set: vec![0; ids.len()],
            label_sets: vec![Vec::new()],
            schema_versions: SchemaVersions::Constant(0),
            ids: ids.clone(),
        };
        let plain = index(None);
        let table = node_directory::IdTable::build(&ids).expect("fits");
        let table_bytes = table.bytes();
        let with = index(Some(table));
        assert_eq!(with.weight(), plain.weight() + table_bytes);
        assert!(table_bytes <= node_directory::IdTable::estimate(ids.len() as u64));
        for (row, id) in ids.iter().enumerate() {
            assert_eq!(with.row_of(id), Some(row));
            assert_eq!(plain.row_of(id), Some(row));
        }
        assert_eq!(with.row_of(&[0xff; 16]), None);
    }

    #[test]
    fn the_cache_stays_within_its_budget_and_keeps_what_is_read() {
        let mut cache = Cache::default();
        let budget = 10 * (16 * 100 + 128 + 64);
        for n in 0..10 {
            cache.insert(key(n), page(100), 16 * 100, budget);
        }
        assert!(cache.bytes <= budget);
        // Read the first entry: it survives the next insertions.
        assert!(cache.get(&key(0)).is_some());
        for n in 10..15 {
            cache.insert(key(n), page(100), 16 * 100, budget);
        }
        assert!(cache.bytes <= budget);
        assert!(cache.get(&key(0)).is_some(), "a referenced entry is kept");
        assert!(
            cache.get(&key(1)).is_none(),
            "an unreferenced old entry is evicted"
        );
        // An entry larger than the budget is never admitted.
        cache.insert(key(99), page(1), budget + 1, budget);
        assert!(cache.get(&key(99)).is_none());
        assert_eq!(cache.map.len(), cache.queue.len());
    }

    #[test]
    fn the_structural_index_waits_for_enough_demand() {
        let key = Key::Structural("demand-test".into(), Uuid::from_u128(7));
        // 1600 rows: built once 100 ids have asked for it, in any number of
        // reads.
        for _ in 0..9 {
            assert!(!demand_reached(&key, 1600, 11));
        }
        assert!(demand_reached(&key, 1600, 1));
        // The count starts over once reached (the index is then cached).
        assert!(!demand_reached(&key, 1600, 99));
        assert!(demand_reached(&key, 1600, 1));
        // A single large read builds at once.
        let other = Key::Structural("demand-test".into(), Uuid::from_u128(8));
        assert!(demand_reached(&other, 1600, 100));
    }

    #[test]
    fn a_decoded_page_answers_by_ordinal() {
        let decoded = DecodedPage::from_rows(vec![
            (3, PropertyCell::Value(Value::Str("a".into()))),
            (7, PropertyCell::Null),
            (9, PropertyCell::Value(Value::I64(4))),
        ]);
        assert_eq!(decoded.value_at(3), Some(Value::Str("a".into())));
        assert_eq!(decoded.value_at(7), Some(Value::Null));
        assert_eq!(decoded.value_at(9), Some(Value::I64(4)));
        assert_eq!(decoded.value_at(4), None);
        let ints = DecodedPage::from_rows(vec![
            (1, PropertyCell::Value(Value::I64(-1))),
            (2, PropertyCell::Value(Value::I64(5))),
        ]);
        assert!(matches!(ints.cells, PageCells::I64(_)));
        assert_eq!(ints.value_at(2), Some(Value::I64(5)));
        assert_eq!(ints.value_at(3), None);
    }

    /// 3.7 per-tier metrics: the cache's bytes by part follow every insert,
    /// replacement and eviction, and always add up to its total.
    #[test]
    fn cache_parts_add_up_through_inserts_replacements_and_evictions() {
        let key = |i: u32| Key::Page("s".into(), Uuid::nil(), "p".into(), i);
        let spans = |i: u32| Key::Spans("s".into(), Uuid::nil(), format!("p{i}"));
        let page = Arc::new(DecodedPage {
            ordinals: vec![1, 2],
            cells: PageCells::I64(vec![3, 4]),
            weight: 0,
        });
        let mut cache = Cache::default();
        let budget = 10 * (1000 + 128);
        let evictions = CACHE_EVICTIONS.load(Ordering::Relaxed);
        for i in 0..6 {
            cache.insert(key(i), Entry::Page(page.clone()), 1000, budget);
            cache.insert(spans(i), Entry::Spans(None), 1000, budget);
            assert_eq!(cache.parts.iter().sum::<usize>(), cache.bytes);
        }
        // Twelve entries of 1128 bytes in a budget of ten: two were evicted.
        assert_eq!(cache.bytes, 10 * 1128);
        assert!(CACHE_EVICTIONS.load(Ordering::Relaxed) >= evictions + 2);
        assert_eq!(
            cache.parts[PART_PAGES] + cache.parts[PART_SPANS],
            cache.bytes
        );
        // A replacement takes the old entry's bytes out of its part.
        cache.insert(key(5), Entry::Spans(None), 2000, budget);
        assert_eq!(cache.parts.iter().sum::<usize>(), cache.bytes);
        assert_eq!(cache.parts[PART_KEY_COLUMNS], 0);
        assert_eq!(cache.parts[PART_STRUCTURAL], 0);
    }
}
