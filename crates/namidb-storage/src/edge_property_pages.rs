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
//! This keeps each page decoded and typed (the parsed `Value` of each row, or
//! the parsed map of the overflow stream) in a process-wide cache keyed by
//! store, SST path, stream and page, with its page directory. Edge SSTs are
//! immutable and uniquely named, so an entry never goes stale; a file that is
//! deleted simply ages out. The cache holds decoded copies only and changes
//! nothing that is written.
//!
//! Budget: `NAMIDB_EDGE_PROPERTY_PAGE_CACHE_MAX_BYTES` (an exact byte count;
//! `0` turns the cache off and every read decodes its pages as before). By
//! default 1/16 of `NAMIDB_CACHE_MAX_BYTES`, at most 256 MiB. Like the shared
//! edge-reader cache it is in addition to `NAMIDB_CACHE_MAX_BYTES`, and the
//! memory guard's reclaim releases it ([`crate::clear_shared_caches`]).
//!
//! Any page that is not paged (legacy streams), fails to decode or holds a
//! row that does not parse is not cached: the caller then reads that SST
//! through the string path, which returns exactly the old values or errors.

use std::collections::BTreeMap;
use std::ops::Range;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use namidb_core::Value;

use crate::error::Result;
use crate::mem_estimate::{map_heap_bytes, value_heap_bytes};
use crate::sst::edges::paged_reader::PagedEdgeReader;
use crate::sst::edges::property_pages::PropertyPageEntry;

/// Exact byte budget of the cache; `0` turns it off.
pub const EDGE_PROPERTY_PAGE_CACHE_MAX_BYTES_ENV: &str =
    "NAMIDB_EDGE_PROPERTY_PAGE_CACHE_MAX_BYTES";

/// Ceiling of the default budget.
const DEFAULT_BUDGET_CEILING: usize = 256 * 1024 * 1024;

/// Entry cap, so the eviction scan stays bounded.
const MAX_ENTRIES: usize = 65_536;

/// Per-entry bookkeeping charged on top of the decoded rows.
const ENTRY_OVERHEAD_BYTES: usize = 160;

static HITS: AtomicU64 = AtomicU64::new(0);
static MISSES: AtomicU64 = AtomicU64::new(0);

/// One decoded page: the typed value of every row of a declared property
/// stream, or the parsed property map of every row of the overflow stream.
#[derive(Debug)]
pub(crate) enum DecodedPage {
    Values(Vec<Option<Value>>),
    Maps(Vec<Option<BTreeMap<String, Value>>>),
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
        }
    }
}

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
    entries: std::collections::HashMap<Key, Cached>,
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

    fn insert(&mut self, key: Key, value: Entry, weight: usize, budget: usize) {
        if weight > budget {
            return;
        }
        if let Some(previous) = self.entries.remove(&key) {
            self.bytes = self.bytes.saturating_sub(previous.weight);
        }
        if self.entries.len() >= MAX_ENTRIES || self.bytes.saturating_add(weight) > budget {
            // Drop the least recently used eighth (at least enough to fit).
            let mut ages: Vec<u64> = self.entries.values().map(|c| c.touched).collect();
            ages.sort_unstable();
            let mut cut = ages.len() / 8;
            loop {
                let cutoff = ages.get(cut).copied().unwrap_or(u64::MAX);
                let mut freed = 0usize;
                self.entries.retain(|_, cached| {
                    if cached.touched < cutoff {
                        freed = freed.saturating_add(cached.weight);
                        false
                    } else {
                        true
                    }
                });
                self.bytes = self.bytes.saturating_sub(freed);
                if (self.entries.len() < MAX_ENTRIES && self.bytes.saturating_add(weight) <= budget)
                    || self.entries.is_empty()
                {
                    break;
                }
                cut = cut.saturating_mul(2).max(cut + 1);
                if cut > ages.len() {
                    self.entries.clear();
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
    }
}

fn cache() -> &'static Mutex<Cache> {
    static CACHE: OnceLock<Mutex<Cache>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(Cache::default()))
}

thread_local! {
    static TEST_OVERRIDE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Turn the cache on or off on the CURRENT thread (`None` restores the
/// process setting). For differential tests on a current-thread runtime.
pub fn set_edge_property_page_cache_for_tests(on: Option<bool>) {
    TEST_OVERRIDE.with(|cell| cell.set(on));
}

/// The cache's byte budget (`0` when off).
pub fn edge_property_page_cache_budget_bytes() -> usize {
    if TEST_OVERRIDE.with(std::cell::Cell::get) == Some(false) {
        return 0;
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
            Err(_) => (crate::cache_budget::cache_max_bytes() / 16).min(DEFAULT_BUDGET_CEILING),
        },
    )
}

/// Bytes the cache holds now.
pub fn edge_property_page_cache_usage_bytes() -> usize {
    cache().lock().map(|cache| cache.bytes).unwrap_or(0)
}

/// Page reads answered from the cache, and pages decoded into it.
pub fn edge_property_page_cache_counters() -> (u64, u64) {
    (HITS.load(Ordering::Relaxed), MISSES.load(Ordering::Relaxed))
}

/// Release every cached page (the memory guard's reclaim).
pub fn clear_edge_property_page_cache() {
    if let Ok(mut cache) = cache().lock() {
        cache.entries.clear();
        cache.bytes = 0;
    }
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

    /// The parsed value of `row` of a declared stream (`None`: no value).
    pub(crate) fn value(&self, row: u64) -> Option<&Value> {
        match self.page(row)? {
            (at, DecodedPage::Values(rows)) => rows.get(at)?.as_ref(),
            _ => None,
        }
    }

    /// The parsed property map of `row` of the overflow stream.
    pub(crate) fn map(&self, row: u64) -> Option<&BTreeMap<String, Value>> {
        match self.page(row)? {
            (at, DecodedPage::Maps(rows)) => rows.get(at)?.as_ref(),
            _ => None,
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
    let cached_dir = cache().lock().unwrap().get(&dir_key);
    let directory = match cached_dir {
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
                cache().lock().unwrap().insert(
                    dir_key,
                    Entry::Directory(directory.clone()),
                    weight,
                    budget,
                );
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
    let mut pages = Vec::with_capacity(wanted.len());
    for index in wanted {
        let entry = directory[index];
        let key: Key = (object_key.clone(), name.to_string(), index);
        let cached = cache().lock().unwrap().get(&key);
        let page = match cached {
            Some(Entry::Page(page)) => {
                HITS.fetch_add(1, Ordering::Relaxed);
                page
            }
            _ => {
                MISSES.fetch_add(1, Ordering::Relaxed);
                let Ok(rows) = reader.read_property_page(name, entry).await else {
                    return Ok(ColumnLoad::Fallback);
                };
                let Some(page) = type_rows(rows, overflow) else {
                    return Ok(ColumnLoad::Fallback);
                };
                let page = Arc::new(page);
                let weight = page
                    .heap_bytes()
                    .saturating_add(name.len())
                    .saturating_add(ENTRY_OVERHEAD_BYTES);
                cache()
                    .lock()
                    .unwrap()
                    .insert(key, Entry::Page(page.clone()), weight, budget);
                page
            }
        };
        if !matches!(
            (overflow, page.as_ref()),
            (true, DecodedPage::Maps(_)) | (false, DecodedPage::Values(_))
        ) {
            return Ok(ColumnLoad::Fallback);
        }
        let end = entry.first_row + u64::from(entry.row_count);
        pages.push((entry.first_row, end, page));
    }
    Ok(ColumnLoad::Column(PageColumn { pages }))
}

/// Parse every row of a decoded page; `None` when any row does not parse.
fn type_rows(rows: Vec<Option<String>>, overflow: bool) -> Option<DecodedPage> {
    if overflow {
        let mut out = Vec::with_capacity(rows.len());
        for row in rows {
            out.push(match row {
                None => None,
                Some(json) => Some(serde_json::from_str::<BTreeMap<String, Value>>(&json).ok()?),
            });
        }
        Some(DecodedPage::Maps(out))
    } else {
        let mut out = Vec::with_capacity(rows.len());
        for row in rows {
            out.push(match row {
                None => None,
                Some(json) => Some(serde_json::from_str::<Value>(&json).ok()?),
            });
        }
        Some(DecodedPage::Values(out))
    }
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
        let mut out = self
            .overflow
            .as_ref()
            .and_then(|column| column.map(row))
            .cloned()
            .unwrap_or_default();
        for (name, column) in &self.declared {
            if let Some(value) = column.value(row) {
                out.insert(name.clone(), value.clone());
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
    fn rows_that_do_not_parse_are_not_typed() {
        assert!(type_rows(vec![Some("1".into()), Some("{".into())], false).is_none());
        assert!(type_rows(vec![Some("[1]".into())], true).is_none());
        let Some(DecodedPage::Values(values)) = type_rows(vec![Some("7".into()), None], false)
        else {
            panic!("declared rows type as values");
        };
        assert_eq!(values.len(), 2);
        assert!(values[1].is_none());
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
                    Arc::new(DecodedPage::Values(vec![Some(Value::I64(5))])),
                ),
            ],
        };
        assert_eq!(column.value(0), Some(&Value::I64(1)));
        assert_eq!(column.value(1), None);
        assert_eq!(column.value(2), None);
        assert_eq!(column.value(4), Some(&Value::I64(5)));
        assert_eq!(column.value(5), None);
        assert!(column.map(0).is_none());
    }
}
