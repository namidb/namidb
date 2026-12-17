//! 3.7: decoded relationship property pages, shared by every snapshot.
//!
//! A relationship read that returns, filters or sorts on a relationship
//! property hydrates the rows of each partner list from the edge SST's
//! property pages. Each read decoded the whole page again (checksum, zstd,
//! one `String` per row) and parsed every row's JSON, for each key: a
//! frontier of many small partner lists paid one page decode per key, so a
//! relationship property cost several microseconds per relationship even
//! when every byte was already in the range cache.
//!
//! This keeps each page decoded in a process-wide cache keyed by store, SST
//! path, stream and page, with its page directory. Edge SSTs are immutable
//! and uniquely named, so an entry never goes stale; a file that is deleted
//! simply ages out. The cache holds decoded copies only and changes nothing
//! that is written: the JSON pages stay exactly as stored.
//!
//! Typed pages (`NAMIDB_EDGE_PROPERTY_TYPED_PAGES`, default on). A page is
//! parsed exactly as before (`serde_json` into `Value`, or into the property
//! map of each row of the overflow stream) and then held compactly:
//! - a declared stream becomes one [`TypedColumn`]: a presence bitmap, a null
//!   bitmap when some row holds an explicit null, and the values of one kind
//!   (`i64`, `f64`, `bool`, date, datetime, or strings in one buffer with
//!   offsets). A stream whose rows mix kinds, or hold lists, maps, bytes or
//!   vectors, keeps its parsed `Value`s;
//! - the overflow stream is split by property name into one column per name
//!   when a page holds at most [`MAX_SHRED_KEYS`] names and the columns are
//!   not much sparser than the maps (otherwise the parsed maps are kept).
//!
//! Reading a row rebuilds exactly the value the parse produced, so a typed
//! page answers the same maps as the parsed one. A whole map per row cost a
//! B-tree node, a key `String` and a `Value` per property (several hundred
//! bytes per relationship); a typed date column costs about 9 bytes per row,
//! so the property pages of a large graph stay resident instead of being
//! evicted and parsed again. `0` keeps the parsed `Value` pages of 3.7's
//! first cut.
//!
//! Budget: `NAMIDB_EDGE_PROPERTY_PAGE_CACHE_MAX_BYTES` (an exact byte count;
//! `0` turns the cache off and every read decodes its pages as before). By
//! default 1/16 of `NAMIDB_CACHE_MAX_BYTES`, at most 256 MiB. Entries are
//! weighed by their heap bytes. Typed, the relationship properties that a
//! large graph's interactive reads touch fit it many times over (about
//! 20 MB for a 3-million-node social graph's dates and years, against
//! several hundred MB as parsed maps). Like the shared edge-reader cache it is in
//! addition to `NAMIDB_CACHE_MAX_BYTES`, and the memory guard's reclaim
//! releases it ([`crate::clear_shared_caches`]).
//!
//! A page that misses is decoded once: concurrent readers of the same page
//! wait for the first reader's decode instead of parsing it again.
//!
//! Any page that is not paged (legacy streams), fails to decode or holds a
//! row that does not parse is not cached: the caller then reads that SST
//! through the string path, which returns exactly the old values or errors.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::ops::Range;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use namidb_core::Value;

use crate::error::Result;
use crate::mem_estimate::{map_heap_bytes, value_heap_bytes};
use crate::sst::edges::paged_reader::PagedEdgeReader;
use crate::sst::edges::property_pages::PropertyPageEntry;

/// Exact byte budget of the cache; `0` turns it off.
pub const EDGE_PROPERTY_PAGE_CACHE_MAX_BYTES_ENV: &str =
    "NAMIDB_EDGE_PROPERTY_PAGE_CACHE_MAX_BYTES";

/// `0` keeps parsed `Value` pages instead of typed columns.
pub const EDGE_PROPERTY_TYPED_PAGES_ENV: &str = "NAMIDB_EDGE_PROPERTY_TYPED_PAGES";

/// The default budget is this fraction of `NAMIDB_CACHE_MAX_BYTES`...
const DEFAULT_BUDGET_DIVISOR: usize = 16;

/// ...at most this much.
const DEFAULT_BUDGET_CEILING: usize = 256 * 1024 * 1024;

/// Entry cap, so the eviction scan stays bounded.
const MAX_ENTRIES: usize = 65_536;

/// Per-entry bookkeeping charged on top of the decoded rows.
const ENTRY_OVERHEAD_BYTES: usize = 160;

/// Most property names one overflow page is split into.
pub(crate) const MAX_SHRED_KEYS: usize = 64;

static HITS: AtomicU64 = AtomicU64::new(0);
static MISSES: AtomicU64 = AtomicU64::new(0);
static WAITS: AtomicU64 = AtomicU64::new(0);

// ── Typed columns ───────────────────────────────────────────────────

fn bit(words: &[u64], index: usize) -> bool {
    words
        .get(index / 64)
        .is_some_and(|word| (word >> (index % 64)) & 1 == 1)
}

fn set_bit(words: &mut [u64], index: usize) {
    words[index / 64] |= 1 << (index % 64);
}

fn slice_bytes<T>(slice: &[T]) -> usize {
    std::mem::size_of_val(slice)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    Bool,
    I64,
    F64,
    Date,
    DateTime,
    Str,
}

fn kind_of(value: &Value) -> Option<Kind> {
    Some(match value {
        Value::Bool(_) => Kind::Bool,
        Value::I64(_) => Kind::I64,
        Value::F64(_) => Kind::F64,
        Value::Date(_) => Kind::Date,
        Value::DateTime(_) => Kind::DateTime,
        Value::Str(_) => Kind::Str,
        _ => return None,
    })
}

/// The values of one kind, indexed by row (a row without a value holds a
/// filler that is never read).
#[derive(Debug)]
enum ColumnData {
    /// Every row with a value holds null.
    Nulls,
    Bool(Box<[u64]>),
    I64(Box<[i64]>),
    F64(Box<[f64]>),
    Date(Box<[i32]>),
    DateTime(Box<[i64]>),
    /// Row `i` is `bytes[ends[i - 1]..ends[i]]` (`ends[-1]` = 0).
    Str {
        ends: Box<[u32]>,
        bytes: Box<str>,
    },
    /// Mixed kinds, or kinds without a column: the parsed values.
    Values(Box<[Option<Value>]>),
}

/// One page of one property: which rows hold a value, which of those hold
/// null, and the values.
#[derive(Debug)]
pub(crate) struct TypedColumn {
    present: Box<[u64]>,
    /// Empty when no row holds null.
    nulls: Box<[u64]>,
    data: ColumnData,
}

impl TypedColumn {
    /// The column of `values` (row `i`'s value, `None` when absent).
    pub(crate) fn build(values: Vec<Option<Value>>) -> Self {
        let rows = values.len();
        let mut kind: Option<Kind> = None;
        let mut any_null = false;
        let mut string_bytes = 0usize;
        let mut mixed = false;
        for value in values.iter().flatten() {
            if matches!(value, Value::Null) {
                any_null = true;
                continue;
            }
            let Some(this) = kind_of(value) else {
                mixed = true;
                break;
            };
            if let Value::Str(text) = value {
                string_bytes = string_bytes.saturating_add(text.len());
            }
            match kind {
                None => kind = Some(this),
                Some(previous) if previous == this => {}
                Some(_) => {
                    mixed = true;
                    break;
                }
            }
        }
        if mixed || string_bytes > u32::MAX as usize {
            return Self {
                present: Box::default(),
                nulls: Box::default(),
                data: ColumnData::Values(values.into_boxed_slice()),
            };
        }
        let words = rows.div_ceil(64);
        let mut present = vec![0u64; words];
        let mut nulls = if any_null {
            vec![0u64; words]
        } else {
            Vec::new()
        };
        for (row, value) in values.iter().enumerate() {
            match value {
                None => {}
                Some(Value::Null) => {
                    set_bit(&mut present, row);
                    set_bit(&mut nulls, row);
                }
                Some(_) => set_bit(&mut present, row),
            }
        }
        let data = match kind {
            None => ColumnData::Nulls,
            Some(Kind::Bool) => {
                let mut bits = vec![0u64; words];
                for (row, value) in values.iter().enumerate() {
                    if let Some(Value::Bool(true)) = value {
                        set_bit(&mut bits, row);
                    }
                }
                ColumnData::Bool(bits.into_boxed_slice())
            }
            Some(Kind::I64) => ColumnData::I64(
                values
                    .iter()
                    .map(|value| match value {
                        Some(Value::I64(v)) => *v,
                        _ => 0,
                    })
                    .collect(),
            ),
            Some(Kind::F64) => ColumnData::F64(
                values
                    .iter()
                    .map(|value| match value {
                        Some(Value::F64(v)) => *v,
                        _ => 0.0,
                    })
                    .collect(),
            ),
            Some(Kind::Date) => ColumnData::Date(
                values
                    .iter()
                    .map(|value| match value {
                        Some(Value::Date(v)) => *v,
                        _ => 0,
                    })
                    .collect(),
            ),
            Some(Kind::DateTime) => ColumnData::DateTime(
                values
                    .iter()
                    .map(|value| match value {
                        Some(Value::DateTime(v)) => *v,
                        _ => 0,
                    })
                    .collect(),
            ),
            Some(Kind::Str) => {
                let mut bytes = String::with_capacity(string_bytes);
                let mut ends = Vec::with_capacity(rows);
                for value in &values {
                    if let Some(Value::Str(text)) = value {
                        bytes.push_str(text);
                    }
                    // Fits: the total was checked against u32::MAX above.
                    ends.push(bytes.len() as u32);
                }
                ColumnData::Str {
                    ends: ends.into_boxed_slice(),
                    bytes: bytes.into_boxed_str(),
                }
            }
        };
        Self {
            present: present.into_boxed_slice(),
            nulls: nulls.into_boxed_slice(),
            data,
        }
    }

    /// Row `row`'s value (`None`: no value), exactly as it was built.
    pub(crate) fn get(&self, row: usize) -> Option<Value> {
        if let ColumnData::Values(values) = &self.data {
            return values.get(row)?.clone();
        }
        if !bit(&self.present, row) {
            return None;
        }
        if bit(&self.nulls, row) {
            return Some(Value::Null);
        }
        Some(match &self.data {
            ColumnData::Nulls | ColumnData::Values(_) => Value::Null,
            ColumnData::Bool(bits) => Value::Bool(bit(bits, row)),
            ColumnData::I64(values) => Value::I64(*values.get(row)?),
            ColumnData::F64(values) => Value::F64(*values.get(row)?),
            ColumnData::Date(values) => Value::Date(*values.get(row)?),
            ColumnData::DateTime(values) => Value::DateTime(*values.get(row)?),
            ColumnData::Str { ends, bytes } => {
                let end = *ends.get(row)? as usize;
                let start = match row {
                    0 => 0,
                    _ => *ends.get(row - 1)? as usize,
                };
                Value::Str(bytes.get(start..end)?.to_string())
            }
        })
    }

    /// Heap bytes held.
    pub(crate) fn heap_bytes(&self) -> usize {
        let data = match &self.data {
            ColumnData::Nulls => 0,
            ColumnData::Bool(bits) => slice_bytes(bits),
            ColumnData::I64(values) | ColumnData::DateTime(values) => slice_bytes(values),
            ColumnData::F64(values) => slice_bytes(values),
            ColumnData::Date(values) => slice_bytes(values),
            ColumnData::Str { ends, bytes } => slice_bytes(ends).saturating_add(bytes.len()),
            ColumnData::Values(values) => values.iter().fold(slice_bytes(values), |total, row| {
                total.saturating_add(row.as_ref().map_or(0, value_heap_bytes))
            }),
        };
        slice_bytes(&self.present)
            .saturating_add(slice_bytes(&self.nulls))
            .saturating_add(data)
    }
}

// ── Decoded pages ───────────────────────────────────────────────────

/// One decoded page of a property stream.
#[derive(Debug)]
pub(crate) enum DecodedPage {
    /// A declared stream's parsed values (typed pages off).
    Values(Vec<Option<Value>>),
    /// The overflow stream's parsed maps (typed pages off, or a page that
    /// does not split into columns).
    Maps(Vec<Option<BTreeMap<String, Value>>>),
    /// A declared stream as one typed column.
    Typed(TypedColumn),
    /// The overflow stream split by property name, sorted by name.
    Shredded(Vec<(Box<str>, TypedColumn)>),
}

impl DecodedPage {
    fn heap_bytes(&self) -> usize {
        match self {
            Self::Values(rows) => rows.iter().fold(
                rows.capacity()
                    .saturating_mul(std::mem::size_of::<Option<Value>>()),
                |total, row| total.saturating_add(row.as_ref().map_or(0, value_heap_bytes)),
            ),
            Self::Maps(rows) => rows.iter().fold(
                rows.capacity()
                    .saturating_mul(std::mem::size_of::<Option<BTreeMap<String, Value>>>()),
                |total, row| total.saturating_add(row.as_ref().map_or(0, map_heap_bytes)),
            ),
            Self::Typed(column) => column.heap_bytes(),
            Self::Shredded(columns) => columns.iter().fold(
                columns
                    .capacity()
                    .saturating_mul(std::mem::size_of::<(Box<str>, TypedColumn)>()),
                |total, (name, column)| {
                    total
                        .saturating_add(name.len())
                        .saturating_add(column.heap_bytes())
                },
            ),
        }
    }

    fn is_overflow(&self) -> bool {
        matches!(self, Self::Maps(_) | Self::Shredded(_))
    }

    /// Whether this is what a decode with typed pages `typed` produces
    /// (overflow maps that do not split are kept either way).
    fn has_form(&self, typed: bool) -> bool {
        match self {
            Self::Values(_) => !typed,
            Self::Typed(_) | Self::Shredded(_) => typed,
            Self::Maps(_) => true,
        }
    }

    /// A declared stream's value at page row `at`.
    fn value(&self, at: usize) -> Option<Value> {
        match self {
            Self::Values(rows) => rows.get(at)?.clone(),
            Self::Typed(column) => column.get(at),
            Self::Maps(_) | Self::Shredded(_) => None,
        }
    }

    /// Put the overflow map of page row `at` into `out` (empty on entry).
    fn fill_map(&self, at: usize, out: &mut BTreeMap<String, Value>) {
        match self {
            Self::Maps(rows) => {
                if let Some(Some(map)) = rows.get(at) {
                    out.clone_from(map);
                }
            }
            Self::Shredded(columns) => {
                for (name, column) in columns {
                    if let Some(value) = column.get(at) {
                        out.insert(name.to_string(), value);
                    }
                }
            }
            Self::Values(_) | Self::Typed(_) => {}
        }
    }

    /// [`Self::fill_map`] keeping only the properties named in `keys`
    /// (sorted): a shredded page reads only those columns, a map page
    /// clones only those values (3.8 relationship projection).
    fn fill_keys(&self, at: usize, keys: &[String], out: &mut BTreeMap<String, Value>) {
        match self {
            Self::Maps(rows) => {
                if let Some(Some(map)) = rows.get(at) {
                    for key in keys {
                        if let Some(value) = map.get(key) {
                            out.insert(key.clone(), value.clone());
                        }
                    }
                }
            }
            Self::Shredded(columns) => {
                for key in keys {
                    if let Ok(index) =
                        columns.binary_search_by(|(name, _)| name.as_ref().cmp(key.as_str()))
                    {
                        if let Some(value) = columns[index].1.get(at) {
                            out.insert(key.clone(), value);
                        }
                    }
                }
            }
            Self::Values(_) | Self::Typed(_) => {}
        }
    }
}

/// Whether pages are held typed (`NAMIDB_EDGE_PROPERTY_TYPED_PAGES`).
pub fn edge_property_typed_pages_enabled() -> bool {
    if let Some(on) = TYPED_TEST_OVERRIDE.with(std::cell::Cell::get) {
        return on;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| !crate::background::env_flag_off(EDGE_PROPERTY_TYPED_PAGES_ENV))
}

/// Parse every row of a decoded page; `None` when any row does not parse.
fn type_rows(rows: Vec<Option<String>>, overflow: bool, typed: bool) -> Option<DecodedPage> {
    if overflow {
        let mut out = Vec::with_capacity(rows.len());
        for row in rows {
            out.push(match row {
                None => None,
                Some(json) => {
                    Some(crate::flush::json_from_str_deep::<BTreeMap<String, Value>>(&json).ok()?)
                }
            });
        }
        Some(if typed {
            shred(out)
        } else {
            DecodedPage::Maps(out)
        })
    } else {
        let mut out = Vec::with_capacity(rows.len());
        for row in rows {
            out.push(match row {
                None => None,
                Some(json) => Some(crate::flush::json_from_str_deep::<Value>(&json).ok()?),
            });
        }
        Some(if typed {
            DecodedPage::Typed(TypedColumn::build(out))
        } else {
            DecodedPage::Values(out)
        })
    }
}

/// Split the overflow maps of one page into one column per property name,
/// or keep the maps when there are too many names or the columns would be
/// much sparser than the maps.
fn shred(rows: Vec<Option<BTreeMap<String, Value>>>) -> DecodedPage {
    let mut names: BTreeSet<&str> = BTreeSet::new();
    let mut cells = 0usize;
    for map in rows.iter().flatten() {
        cells = cells.saturating_add(map.len());
        names.extend(map.keys().map(String::as_str));
        if names.len() > MAX_SHRED_KEYS {
            return DecodedPage::Maps(rows);
        }
    }
    // Each column spends a slot per page row; keep the maps when at most one
    // row in eight holds a name on average.
    if names.len().saturating_mul(rows.len()) > cells.saturating_mul(8).saturating_add(rows.len()) {
        return DecodedPage::Maps(rows);
    }
    let names: Vec<String> = names.into_iter().map(str::to_string).collect();
    let mut columns: Vec<Vec<Option<Value>>> = vec![vec![None; rows.len()]; names.len()];
    for (row, map) in rows.into_iter().enumerate() {
        for (name, value) in map.into_iter().flatten() {
            // Every name was collected above.
            if let Ok(at) = names.binary_search(&name) {
                columns[at][row] = Some(value);
            }
        }
    }
    DecodedPage::Shredded(
        names
            .into_iter()
            .zip(columns)
            .map(|(name, values)| (name.into_boxed_str(), TypedColumn::build(values)))
            .collect(),
    )
}

// ── The cache ───────────────────────────────────────────────────────

#[derive(Clone)]
enum Entry {
    Directory(Arc<Vec<PropertyPageEntry>>),
    Page(Arc<DecodedPage>),
}

/// Store and SST path, stream name, page index (`usize::MAX`: the directory).
type Key = (Arc<str>, String, usize);

struct Cached {
    value: Entry,
    weight: usize,
    touched: u64,
}

#[derive(Default)]
struct Cache {
    entries: HashMap<Key, Cached>,
    bytes: usize,
    clock: u64,
}

impl Cache {
    fn get(&mut self, key: &Key) -> Option<Entry> {
        self.clock = self.clock.wrapping_add(1);
        let clock = self.clock;
        let cached = self.entries.get_mut(key)?;
        cached.touched = clock;
        Some(cached.value.clone())
    }

    /// Insert `value`, evicting the least recently used entries to fit. The
    /// evicted entries are returned so the caller drops them after releasing
    /// the lock.
    fn insert(&mut self, key: Key, value: Entry, weight: usize, budget: usize) -> Vec<Cached> {
        let mut evicted = Vec::new();
        if weight > budget {
            return evicted;
        }
        if let Some(previous) = self.entries.remove(&key) {
            self.bytes = self.bytes.saturating_sub(previous.weight);
            evicted.push(previous);
        }
        if self.entries.len() >= MAX_ENTRIES || self.bytes.saturating_add(weight) > budget {
            // Drop the least recently used eighth (at least enough to fit).
            let mut ages: Vec<u64> = self.entries.values().map(|c| c.touched).collect();
            ages.sort_unstable();
            let mut cut = ages.len() / 8;
            loop {
                let cutoff = ages.get(cut).copied().unwrap_or(u64::MAX);
                let victims: Vec<Key> = self
                    .entries
                    .iter()
                    .filter(|(_, cached)| cached.touched < cutoff)
                    .map(|(key, _)| key.clone())
                    .collect();
                for victim in victims {
                    if let Some(cached) = self.entries.remove(&victim) {
                        self.bytes = self.bytes.saturating_sub(cached.weight);
                        evicted.push(cached);
                    }
                }
                if (self.entries.len() < MAX_ENTRIES && self.bytes.saturating_add(weight) <= budget)
                    || self.entries.is_empty()
                {
                    break;
                }
                cut = cut.saturating_mul(2).max(cut + 1);
                if cut > ages.len() {
                    evicted.extend(self.entries.drain().map(|(_, cached)| cached));
                    self.bytes = 0;
                    break;
                }
            }
        }
        self.clock = self.clock.wrapping_add(1);
        self.bytes = self.bytes.saturating_add(weight);
        self.entries.insert(
            key,
            Cached {
                value,
                weight,
                touched: self.clock,
            },
        );
        evicted
    }
}

fn cache() -> &'static Mutex<Cache> {
    static CACHE: OnceLock<Mutex<Cache>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(Cache::default()))
}

fn cache_get(key: &Key) -> Option<Entry> {
    cache().lock().unwrap().get(key)
}

fn cache_insert(key: Key, value: Entry, weight: usize, budget: usize) {
    let evicted = cache().lock().unwrap().insert(key, value, weight, budget);
    // Freed outside the lock.
    drop(evicted);
}

/// A page being decoded: readers of the same page share one decode.
type Loading = Arc<tokio::sync::OnceCell<Option<Arc<DecodedPage>>>>;

fn loading() -> &'static Mutex<HashMap<Key, Loading>> {
    static LOADING: OnceLock<Mutex<HashMap<Key, Loading>>> = OnceLock::new();
    LOADING.get_or_init(Default::default)
}

/// Removes a finished (or abandoned) decode from [`loading`].
struct LoadingGuard<'a> {
    key: &'a Key,
    cell: &'a Loading,
}

impl Drop for LoadingGuard<'_> {
    fn drop(&mut self) {
        if let Ok(mut map) = loading().lock() {
            if map
                .get(self.key)
                .is_some_and(|current| Arc::ptr_eq(current, self.cell))
            {
                map.remove(self.key);
            }
        }
    }
}

thread_local! {
    static TEST_OVERRIDE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    static TYPED_TEST_OVERRIDE: std::cell::Cell<Option<bool>> =
        const { std::cell::Cell::new(None) };
    static BUDGET_TEST_OVERRIDE: std::cell::Cell<Option<usize>> =
        const { std::cell::Cell::new(None) };
}

/// Turn the cache on or off on the CURRENT thread (`None` restores the
/// process setting). For differential tests on a current-thread runtime.
pub fn set_edge_property_page_cache_for_tests(on: Option<bool>) {
    TEST_OVERRIDE.with(|cell| cell.set(on));
}

/// Turn typed pages on or off on the CURRENT thread (`None` restores the
/// process setting). A cached page of the other form is decoded again.
pub fn set_edge_property_typed_pages_for_tests(on: Option<bool>) {
    TYPED_TEST_OVERRIDE.with(|cell| cell.set(on));
}

/// Override the cache budget on the CURRENT thread (`None` restores the
/// process setting), to make eviction constant in tests.
pub fn set_edge_property_page_budget_for_tests(bytes: Option<usize>) {
    BUDGET_TEST_OVERRIDE.with(|cell| cell.set(bytes));
}

/// The cache's byte budget (`0` when off).
pub fn edge_property_page_cache_budget_bytes() -> usize {
    if TEST_OVERRIDE.with(std::cell::Cell::get) == Some(false) {
        return 0;
    }
    if let Some(bytes) = BUDGET_TEST_OVERRIDE.with(std::cell::Cell::get) {
        return bytes;
    }
    static BYTES: OnceLock<usize> = OnceLock::new();
    *BYTES.get_or_init(
        || match std::env::var(EDGE_PROPERTY_PAGE_CACHE_MAX_BYTES_ENV) {
            Ok(value) => value.trim().parse::<usize>().unwrap_or_else(|error| {
                tracing::warn!(
                    value,
                    %error,
                    "disabling the decoded edge property page cache: the setting must be an exact \
                     byte count"
                );
                0
            }),
            Err(_) => default_budget(crate::cache_budget::cache_max_bytes()),
        },
    )
}

/// The default budget for a cache maximum of `cache_max_bytes`.
fn default_budget(cache_max_bytes: usize) -> usize {
    (cache_max_bytes / DEFAULT_BUDGET_DIVISOR).min(DEFAULT_BUDGET_CEILING)
}

/// Bytes the cache holds now.
pub fn edge_property_page_cache_usage_bytes() -> usize {
    cache().lock().map(|cache| cache.bytes).unwrap_or(0)
}

/// Page reads answered from the cache, and pages decoded into it.
pub fn edge_property_page_cache_counters() -> (u64, u64) {
    (HITS.load(Ordering::Relaxed), MISSES.load(Ordering::Relaxed))
}

/// Page reads that waited for another reader's decode of the same page
/// instead of decoding it again.
pub fn edge_property_page_cache_waits() -> u64 {
    WAITS.load(Ordering::Relaxed)
}

/// Release every cached page (the memory guard's reclaim).
pub fn clear_edge_property_page_cache() {
    let entries = cache().lock().map(|mut cache| {
        cache.bytes = 0;
        std::mem::take(&mut cache.entries)
    });
    drop(entries);
}

/// The decoded pages of one property stream that cover a set of row ranges.
#[derive(Debug)]
pub(crate) struct PageColumn {
    /// `(first row, end row, page)`, sorted by first row.
    pages: Vec<(u64, u64, Arc<DecodedPage>)>,
}

impl PageColumn {
    fn page(&self, row: u64) -> Option<(usize, &DecodedPage)> {
        let at = self.pages.partition_point(|(first, _, _)| *first <= row);
        let (first, end, page) = self.pages.get(at.checked_sub(1)?)?;
        (row < *end).then(|| ((row - first) as usize, page.as_ref()))
    }

    /// The value of `row` of a declared stream (`None`: no value).
    pub(crate) fn value(&self, row: u64) -> Option<Value> {
        let (at, page) = self.page(row)?;
        page.value(at)
    }

    /// Put the overflow map of `row` into `out` (empty on entry).
    pub(crate) fn fill_map(&self, row: u64, out: &mut BTreeMap<String, Value>) {
        if let Some((at, page)) = self.page(row) {
            page.fill_map(at, out);
        }
    }

    /// [`Self::fill_map`] keeping only the properties named in `keys`
    /// (sorted).
    pub(crate) fn fill_keys(&self, row: u64, keys: &[String], out: &mut BTreeMap<String, Value>) {
        if let Some((at, page)) = self.page(row) {
            page.fill_keys(at, keys, out);
        }
    }
}

/// One stream's load: absent from the SST, decoded, or not cacheable (read
/// the SST through the string path instead).
pub(crate) enum ColumnLoad {
    Missing,
    Column(PageColumn),
    Fallback,
}

/// The pages of stream `name` of `reader` that cover `ranges`, decoded and
/// typed through the shared cache. `object_key` names the SST (store token
/// and absolute path). `overflow` selects the overflow stream's map rows.
pub(crate) async fn load_column(
    reader: &PagedEdgeReader,
    object_key: &Arc<str>,
    name: &str,
    ranges: &[Range<u64>],
    overflow: bool,
) -> Result<ColumnLoad> {
    let budget = edge_property_page_cache_budget_bytes();
    if budget == 0 {
        return Ok(ColumnLoad::Fallback);
    }
    let row_count = reader.edge_row_count();
    if ranges
        .iter()
        .any(|range| range.start > range.end || range.end > row_count)
    {
        // The string path reports the bad range.
        return Ok(ColumnLoad::Fallback);
    }
    let dir_key: Key = (object_key.clone(), name.to_string(), usize::MAX);
    let directory = match cache_get(&dir_key) {
        Some(Entry::Directory(directory)) => directory,
        _ => match reader.property_page_directory(name).await? {
            None => return Ok(ColumnLoad::Missing),
            Some(None) => return Ok(ColumnLoad::Fallback),
            Some(Some(entries)) => {
                let directory = Arc::new(entries);
                let weight = directory
                    .capacity()
                    .saturating_mul(std::mem::size_of::<PropertyPageEntry>())
                    .saturating_add(name.len())
                    .saturating_add(ENTRY_OVERHEAD_BYTES);
                cache_insert(dir_key, Entry::Directory(directory.clone()), weight, budget);
                directory
            }
        },
    };
    // Pages overlapping any range, in page order, each once.
    let mut wanted: Vec<usize> = Vec::new();
    for range in ranges {
        if range.is_empty() {
            continue;
        }
        let first = directory
            .partition_point(|page| page.first_row + u64::from(page.row_count) <= range.start);
        for (index, page) in directory.iter().enumerate().skip(first) {
            if page.first_row >= range.end {
                break;
            }
            wanted.push(index);
        }
    }
    wanted.sort_unstable();
    wanted.dedup();
    let typed = edge_property_typed_pages_enabled();
    let mut pages = Vec::with_capacity(wanted.len());
    for index in wanted {
        let entry = directory[index];
        let key: Key = (object_key.clone(), name.to_string(), index);
        let page = match cache_get(&key) {
            Some(Entry::Page(page)) if page.has_form(typed) => {
                HITS.fetch_add(1, Ordering::Relaxed);
                page
            }
            _ => match load_page(reader, key, name, entry, overflow, typed, budget).await {
                Some(page) => page,
                None => return Ok(ColumnLoad::Fallback),
            },
        };
        if page.is_overflow() != overflow {
            return Ok(ColumnLoad::Fallback);
        }
        let end = entry.first_row + u64::from(entry.row_count);
        pages.push((entry.first_row, end, page));
    }
    Ok(ColumnLoad::Column(PageColumn { pages }))
}

/// Decode one page into the cache, once for all concurrent readers of it.
/// `None`: the page could not be read or parsed (use the string path).
async fn load_page(
    reader: &PagedEdgeReader,
    key: Key,
    name: &str,
    entry: PropertyPageEntry,
    overflow: bool,
    typed: bool,
    budget: usize,
) -> Option<Arc<DecodedPage>> {
    let cell: Loading = loading()
        .lock()
        .unwrap()
        .entry(key.clone())
        .or_default()
        .clone();
    let _guard = LoadingGuard {
        key: &key,
        cell: &cell,
    };
    let decoded_here = AtomicBool::new(false);
    let page = cell
        .get_or_init(|| async {
            decoded_here.store(true, Ordering::Relaxed);
            // A decode that finished between this reader's miss and its
            // registration has already filled the cache.
            if let Some(Entry::Page(page)) = cache_get(&key) {
                if page.has_form(typed) {
                    HITS.fetch_add(1, Ordering::Relaxed);
                    return Some(page);
                }
            }
            MISSES.fetch_add(1, Ordering::Relaxed);
            let rows = reader.read_property_page(name, entry).await.ok()?;
            let page = Arc::new(type_rows(rows, overflow, typed)?);
            let weight = page
                .heap_bytes()
                .saturating_add(name.len())
                .saturating_add(ENTRY_OVERHEAD_BYTES);
            cache_insert(key.clone(), Entry::Page(page.clone()), weight, budget);
            Some(page)
        })
        .await
        .clone();
    if !decoded_here.load(Ordering::Relaxed) {
        WAITS.fetch_add(1, Ordering::Relaxed);
    }
    page
}

/// The typed property columns of one edge SST for a set of rows: the
/// overflow stream and every declared stream the SST holds, in the order
/// given. `None` when any stream must be read through the string path.
#[derive(Debug)]
pub(crate) struct TypedEdgeColumns {
    overflow: Option<PageColumn>,
    declared: Vec<(String, PageColumn)>,
}

impl TypedEdgeColumns {
    pub(crate) async fn load(
        reader: &PagedEdgeReader,
        object_key: &Arc<str>,
        declared_names: &[String],
        ranges: &[Range<u64>],
    ) -> Result<Option<Self>> {
        use crate::sst::edges::format::OVERFLOW_JSON_NAME;
        let overflow =
            match load_column(reader, object_key, OVERFLOW_JSON_NAME, ranges, true).await? {
                ColumnLoad::Missing => None,
                ColumnLoad::Column(column) => Some(column),
                ColumnLoad::Fallback => return Ok(None),
            };
        let mut declared = Vec::with_capacity(declared_names.len());
        for name in declared_names {
            match load_column(reader, object_key, name, ranges, false).await? {
                ColumnLoad::Missing => {}
                ColumnLoad::Column(column) => declared.push((name.clone(), column)),
                ColumnLoad::Fallback => return Ok(None),
            }
        }
        Ok(Some(Self { overflow, declared }))
    }

    /// The property map of SST row `row`: the overflow map, then every
    /// declared value over it (the string path's `decode_edge_properties`).
    pub(crate) fn properties(&self, row: u64) -> BTreeMap<String, Value> {
        let mut out = BTreeMap::new();
        if let Some(column) = &self.overflow {
            column.fill_map(row, &mut out);
        }
        for (name, column) in &self.declared {
            if let Some(value) = column.value(row) {
                out.insert(name.clone(), value);
            }
        }
        out
    }

    /// [`Self::properties`] restricted to the properties named in `keys`
    /// (sorted): the same values for those keys, built without the others
    /// (3.8 relationship projection). The caller loads only the declared
    /// streams it keeps.
    pub(crate) fn properties_keys(&self, row: u64, keys: &[String]) -> BTreeMap<String, Value> {
        let mut out = BTreeMap::new();
        if let Some(column) = &self.overflow {
            column.fill_keys(row, keys, &mut out);
        }
        for (name, column) in &self.declared {
            if keys.binary_search(name).is_err() {
                continue;
            }
            if let Some(value) = column.value(row) {
                out.insert(name.clone(), value);
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn page(rows: usize) -> Entry {
        Entry::Page(Arc::new(DecodedPage::Values(vec![None; rows])))
    }

    fn key(n: usize) -> Key {
        (Arc::from("store|sst"), "p".to_string(), n)
    }

    #[test]
    fn the_cache_stays_within_its_budget_and_keeps_recent_pages() {
        let budget = 10_000;
        let mut cache = Cache::default();
        for n in 0..100 {
            cache.insert(key(n), page(4), 1_000, budget);
            assert!(cache.bytes <= budget);
        }
        assert!(cache.get(&key(99)).is_some());
        assert!(cache.get(&key(0)).is_none());
        // An entry larger than the budget is never admitted.
        cache.insert(key(1_000), page(1), budget + 1, budget);
        assert!(cache.get(&key(1_000)).is_none());
    }

    #[test]
    fn eviction_hands_back_what_it_removed_and_the_bytes_add_up() {
        let budget = 8_000;
        let mut cache = Cache::default();
        let mut inserted = 0usize;
        let mut evicted = 0usize;
        for n in 0..200 {
            let weight = 100 + (n * 37) % 900;
            inserted += weight;
            evicted += cache
                .insert(key(n), page(1), weight, budget)
                .iter()
                .map(|cached| cached.weight)
                .sum::<usize>();
            assert!(cache.bytes <= budget);
            assert_eq!(cache.bytes, inserted - evicted);
            assert_eq!(
                cache.bytes,
                cache.entries.values().map(|c| c.weight).sum::<usize>()
            );
        }
        // Every key still cached maps to the entry inserted under it.
        for (k, cached) in &cache.entries {
            assert_eq!(cached.weight, 100 + (k.2 * 37) % 900);
        }
    }

    #[test]
    fn rows_that_do_not_parse_are_not_typed() {
        for typed in [false, true] {
            assert!(type_rows(vec![Some("1".into()), Some("{".into())], false, typed).is_none());
            assert!(type_rows(vec![Some("[1]".into())], true, typed).is_none());
        }
        let Some(DecodedPage::Values(values)) =
            type_rows(vec![Some("7".into()), None], false, false)
        else {
            panic!("declared rows type as values");
        };
        assert_eq!(values.len(), 2);
        assert!(values[1].is_none());
        let Some(DecodedPage::Typed(column)) = type_rows(vec![Some("7".into()), None], false, true)
        else {
            panic!("declared rows type as a column");
        };
        assert_eq!(column.get(0), Some(Value::I64(7)));
        assert_eq!(column.get(1), None);
        assert_eq!(column.get(2), None);
    }

    #[test]
    fn a_column_answers_rows_by_page() {
        let column = PageColumn {
            pages: vec![
                (
                    0,
                    2,
                    Arc::new(DecodedPage::Values(vec![Some(Value::I64(1)), None])),
                ),
                (
                    4,
                    5,
                    Arc::new(DecodedPage::Typed(TypedColumn::build(vec![Some(
                        Value::I64(5),
                    )]))),
                ),
            ],
        };
        assert_eq!(column.value(0), Some(Value::I64(1)));
        assert_eq!(column.value(1), None);
        assert_eq!(column.value(2), None);
        assert_eq!(column.value(4), Some(Value::I64(5)));
        assert_eq!(column.value(5), None);
        let mut map = BTreeMap::new();
        column.fill_map(0, &mut map);
        assert!(map.is_empty());
    }

    fn random_value(rng: &mut rand_chacha::ChaCha8Rng, kind: u32) -> Value {
        use rand::Rng;
        match kind {
            0 => Value::Null,
            1 => Value::Bool(rng.gen()),
            2 => Value::I64(match rng.gen_range(0..4) {
                0 => i64::MIN,
                1 => i64::MAX,
                _ => rng.gen_range(-50..50),
            }),
            3 => Value::F64(match rng.gen_range(0..7) {
                0 => f64::NAN,
                1 => f64::INFINITY,
                2 => f64::NEG_INFINITY,
                3 => -0.0,
                4 => f64::MIN_POSITIVE,
                _ => rng.gen_range(-1e9..1e9),
            }),
            4 => Value::Str(match rng.gen_range(0..4) {
                0 => String::new(),
                1 => "ü€😀".repeat(rng.gen_range(1..30)),
                2 => "y".repeat(rng.gen_range(64..3_000)),
                _ => format!("v{}", rng.gen_range(0..100)),
            }),
            5 => Value::Date(rng.gen()),
            6 => Value::DateTime(rng.gen()),
            7 => Value::List(vec![Value::Null, Value::F64(0.5)]),
            8 => Value::Map(BTreeMap::from([("m".to_string(), Value::Bool(false))])),
            9 => Value::Vec(vec![1.0, 2.5]),
            _ => Value::Bytes(vec![1, 2, rng.gen()]),
        }
    }

    /// Rows as the writer stores them: one JSON text per row, or none.
    fn stored(values: &[Option<Value>]) -> Vec<Option<String>> {
        values
            .iter()
            .map(|value| value.as_ref().map(|v| serde_json::to_string(v).unwrap()))
            .collect()
    }

    #[test]
    fn typed_pages_answer_exactly_the_parsed_values() {
        use rand::{Rng, SeedableRng};
        for seed in 0..300u64 {
            let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(seed);
            let rows = rng.gen_range(0..1_100usize);
            // One kind, one kind plus nulls, or mixed kinds.
            let shape = seed % 3;
            let kind = rng.gen_range(1..11);
            let values: Vec<Option<Value>> = (0..rows)
                .map(|_| match rng.gen_range(0..4) {
                    0 => None,
                    1 if shape > 0 => Some(Value::Null),
                    _ => {
                        let this = if shape == 2 {
                            rng.gen_range(0..11)
                        } else {
                            kind
                        };
                        Some(random_value(&mut rng, this))
                    }
                })
                .collect();
            let json = stored(&values);
            let typed = type_rows(json.clone(), false, true).unwrap();
            let parsed = type_rows(json, false, false).unwrap();
            assert!(matches!(typed, DecodedPage::Typed(_)));
            for at in 0..rows + 2 {
                assert_eq!(
                    format!("{:?}", typed.value(at)),
                    format!("{:?}", parsed.value(at)),
                    "seed {seed} row {at}"
                );
            }
            // A one-kind page of scalars is held in a column, not as values.
            if shape < 2 && kind <= 6 {
                let DecodedPage::Typed(column) = &typed else {
                    unreachable!()
                };
                assert!(!matches!(column.data, ColumnData::Values(_)), "seed {seed}");
            }
            assert!(typed.heap_bytes() > 0 || rows == 0);
        }
    }

    #[test]
    fn split_overflow_pages_answer_exactly_the_parsed_maps() {
        use rand::{Rng, SeedableRng};
        for seed in 0..300u64 {
            let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(seed);
            let rows = rng.gen_range(0..1_100usize);
            let names = match seed % 4 {
                0 => 1,
                1 => 5,
                2 => MAX_SHRED_KEYS + 10,
                _ => 30,
            };
            let kinds: Vec<u32> = (0..names).map(|_| rng.gen_range(0..11)).collect();
            let maps: Vec<Option<BTreeMap<String, Value>>> = (0..rows)
                .map(|_| {
                    if rng.gen_range(0..10) == 0 {
                        return None;
                    }
                    let mut map = BTreeMap::new();
                    for _ in 0..rng.gen_range(0..4) {
                        let n = rng.gen_range(0..names);
                        let kind = if seed % 5 == 0 {
                            rng.gen_range(0..11)
                        } else {
                            kinds[n]
                        };
                        map.insert(format!("p{n}"), random_value(&mut rng, kind));
                    }
                    Some(map)
                })
                .collect();
            let json: Vec<Option<String>> = maps
                .iter()
                .map(|map| map.as_ref().map(|m| serde_json::to_string(m).unwrap()))
                .collect();
            let typed = type_rows(json.clone(), true, true).unwrap();
            let parsed = type_rows(json, true, false).unwrap();
            assert!(typed.is_overflow() && parsed.is_overflow());
            if names <= 5 && rows > 64 {
                assert!(matches!(typed, DecodedPage::Shredded(_)), "seed {seed}");
            }
            if names > MAX_SHRED_KEYS && rows > 200 {
                assert!(matches!(typed, DecodedPage::Maps(_)), "seed {seed}");
            }
            for at in 0..rows + 2 {
                let mut a = BTreeMap::new();
                let mut b = BTreeMap::new();
                typed.fill_map(at, &mut a);
                parsed.fill_map(at, &mut b);
                assert_eq!(format!("{a:?}"), format!("{b:?}"), "seed {seed} row {at}");
            }
        }
    }

    #[test]
    fn a_typed_column_weighs_far_less_than_parsed_maps() {
        // One datetime property per row, as a relationship's creation date.
        let maps: Vec<Option<String>> = (0..1_024)
            .map(|i| {
                Some(format!(
                    "{{\"creationDate\":{{\"$datetime\":{}}}}}",
                    1_000 + i
                ))
            })
            .collect();
        let typed = type_rows(maps.clone(), true, true).unwrap();
        let parsed = type_rows(maps, true, false).unwrap();
        assert!(matches!(typed, DecodedPage::Shredded(_)));
        assert!(typed.heap_bytes() * 10 < parsed.heap_bytes());
        assert!(typed.heap_bytes() < 1_024 * 10);
    }

    #[test]
    fn the_default_budget_is_a_sixteenth_of_the_cache_up_to_a_ceiling() {
        assert_eq!(default_budget(8 << 30), 256 << 20);
        assert_eq!(default_budget(16 << 30), 256 << 20);
        assert_eq!(default_budget(2 << 30), 128 << 20);
        assert_eq!(default_budget(0), 0);
    }
}
