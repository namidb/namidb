//! Parsed statements and their plans, reused across requests (3.7).
//!
//! A client that sends the same parameterized statement again (the normal
//! case for an application, and what every driver does) used to pay for
//! parsing, lowering and optimizing it on every request. For a short read
//! (one node by its key, its neighbours) that was a sixth of the server's
//! CPU per statement. The plan depends only on the statement text and the
//! optimizer statistics ([`StatsCatalog`]), never on parameter values, so
//! both are reused here:
//!
//! * the parse of a statement text, for as long as the entry stays;
//! * its plan, for as long as the catalog it was built against is the
//!   namespace's current one. Every commit gives the namespace a new catalog
//!   (`AppState::catalog_for` builds one per manifest version), and the first
//!   plan request against a newer catalog drops every plan built against the
//!   older one, so a plan is never reused across a change of statistics,
//!   indexes or constraints. A request still planning against an older
//!   catalog plans afresh without touching the cache.
//!
//! The cache is bounded (entries and statement length) and per namespace.
//! `NAMIDB_STATEMENT_CACHE=off` (also `0`, `false`, `no`) turns it off: every
//! request then parses and plans as before.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use namidb_query::parser::ParseError;
use namidb_query::{LogicalPlan, LowerError, Query, StatsCatalog};

/// Statements longer than this are parsed and planned every time: a client
/// that inlines large literals would otherwise fill the cache with entries
/// that never repeat.
const MAX_STATEMENT_BYTES: usize = 16 * 1024;

/// Entries kept per map. A full map gives up one arbitrary entry per insert.
const MAX_ENTRIES: usize = 1024;

/// Statement text kept per map, in bytes. A statement's parse and plan grow
/// with its text (a literal list costs far more as a syntax tree than as
/// text), so the entry count alone let a client that sends many distinct
/// statements near [`MAX_STATEMENT_BYTES`] (inlined id lists) hold hundreds
/// of MiB per namespace that no cache budget or memory-guard reclaim sees.
const MAX_TEXT_BYTES: usize = 2 * 1024 * 1024;

/// Statements at least this long are parsed and planned with the runtime
/// worker's other tasks handed to the rest of the pool first
/// ([`off_worker`]): their parse and plan can take long, and on a small
/// engine (two workers) two of them at once used to leave no worker for the
/// health probes and every other connection.
const OFF_WORKER_STATEMENT_BYTES: usize = 8 * 1024;

/// Run `work` (the parse or plan of a statement of `text_len` bytes) on
/// this thread; for a long statement on a multi-threaded runtime, first
/// hand the worker's other tasks to the rest of the pool
/// ([`tokio::task::block_in_place`]), so they keep being served meanwhile,
/// and when it took long, give the memory its temporaries freed back
/// afterwards ([`crate::memory::return_thread_memory`]).
fn off_worker<T>(text_len: usize, work: impl FnOnce() -> T) -> T {
    if text_len < OFF_WORKER_STATEMENT_BYTES {
        return work();
    }
    let started = std::time::Instant::now();
    let output = match tokio::runtime::Handle::try_current() {
        Ok(handle) if handle.runtime_flavor() == tokio::runtime::RuntimeFlavor::MultiThread => {
            tokio::task::block_in_place(work)
        }
        _ => work(),
    };
    if started.elapsed() >= RETURN_MEMORY_AFTER {
        crate::memory::return_thread_memory();
    }
    output
}

/// A parse or plan that took this long had large temporaries: give them
/// back to the operating system when it ends.
const RETURN_MEMORY_AFTER: std::time::Duration = std::time::Duration::from_millis(50);

static PARSE_HITS: AtomicU64 = AtomicU64::new(0);
static PLAN_HITS: AtomicU64 = AtomicU64::new(0);

/// Statement parses served from the cache (process total).
#[doc(hidden)]
pub fn statement_parse_hits() -> u64 {
    PARSE_HITS.load(Ordering::Relaxed)
}

/// Statement plans served from the cache (process total).
#[doc(hidden)]
pub fn statement_plan_hits() -> u64 {
    PLAN_HITS.load(Ordering::Relaxed)
}

fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        !std::env::var("NAMIDB_STATEMENT_CACHE").is_ok_and(|v| {
            matches!(
                v.trim().to_ascii_lowercase().as_str(),
                "0" | "off" | "false" | "no"
            )
        })
    })
}

#[derive(Default)]
struct Plans {
    /// The catalog every plan in `by_text` was built against. Held, so its
    /// address cannot be reused by another catalog while the plans live.
    catalog: Option<Arc<StatsCatalog>>,
    version: u64,
    by_text: Bounded<Arc<LogicalPlan>>,
}

/// One namespace's statement cache. Shared by the cloned `AppState`s of a
/// namespace, HTTP and Bolt alike.
#[derive(Default)]
pub struct StatementCache {
    parsed: Mutex<Bounded<Arc<Query>>>,
    plans: Mutex<Plans>,
}

/// A map by statement text, bounded by entries ([`MAX_ENTRIES`]) and by the
/// bytes of text it keeps ([`MAX_TEXT_BYTES`]).
struct Bounded<V> {
    map: HashMap<String, V>,
    text_bytes: usize,
}

impl<V> Default for Bounded<V> {
    fn default() -> Self {
        Self {
            map: HashMap::new(),
            text_bytes: 0,
        }
    }
}

impl<V> Bounded<V> {
    fn get(&self, text: &str) -> Option<&V> {
        self.map.get(text)
    }

    #[cfg(test)]
    fn len(&self) -> usize {
        self.map.len()
    }

    #[cfg(test)]
    fn contains_key(&self, text: &str) -> bool {
        self.map.contains_key(text)
    }

    fn clear(&mut self) {
        self.map.clear();
        self.text_bytes = 0;
    }

    /// Keep `value` for `text`, giving up arbitrary other entries until both
    /// bounds hold again.
    fn insert(&mut self, text: &str, value: V) {
        if self.map.insert(text.to_owned(), value).is_some() {
            return;
        }
        self.text_bytes = self.text_bytes.saturating_add(text.len());
        while self.map.len() > MAX_ENTRIES || self.text_bytes > MAX_TEXT_BYTES {
            let Some(evict) = self.map.keys().find(|key| key.as_str() != text).cloned() else {
                break;
            };
            self.map.remove(&evict);
            self.text_bytes = self.text_bytes.saturating_sub(evict.len());
        }
    }
}

impl StatementCache {
    /// The parse of `text`, from the cache or freshly parsed (and kept).
    pub(crate) fn parse(&self, text: &str) -> Result<Arc<Query>, Vec<ParseError>> {
        if !enabled() || text.len() > MAX_STATEMENT_BYTES {
            return off_worker(text.len(), || namidb_query::parse(text)).map(Arc::new);
        }
        if let Some(hit) = self
            .parsed
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(text)
            .cloned()
        {
            PARSE_HITS.fetch_add(1, Ordering::Relaxed);
            return Ok(hit);
        }
        let parsed = Arc::new(off_worker(text.len(), || namidb_query::parse(text))?);
        self.parsed
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(text, Arc::clone(&parsed));
        Ok(parsed)
    }

    /// The plan of `parsed` (the parse of `text`) against `catalog`, the
    /// catalog of manifest `version`: from the cache when it was built
    /// against this very catalog, otherwise planned (and kept when `catalog`
    /// is the newest one seen).
    pub(crate) fn plan(
        &self,
        text: &str,
        parsed: &Query,
        version: u64,
        catalog: &Arc<StatsCatalog>,
    ) -> Result<Arc<LogicalPlan>, LowerError> {
        if !enabled() || text.len() > MAX_STATEMENT_BYTES {
            return off_worker(text.len(), || namidb_query::plan(parsed, catalog)).map(Arc::new);
        }
        {
            let plans = self
                .plans
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if plans
                .catalog
                .as_ref()
                .is_some_and(|c| Arc::ptr_eq(c, catalog))
            {
                if let Some(hit) = plans.by_text.get(text) {
                    PLAN_HITS.fetch_add(1, Ordering::Relaxed);
                    return Ok(Arc::clone(hit));
                }
            }
        }
        let plan = Arc::new(off_worker(text.len(), || {
            namidb_query::plan(parsed, catalog)
        })?);
        let mut plans = self
            .plans
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let same = plans
            .catalog
            .as_ref()
            .is_some_and(|c| Arc::ptr_eq(c, catalog));
        if !same {
            if plans.catalog.is_some() && version < plans.version {
                // Planned against an older catalog than the cached plans:
                // serve it, keep the newer plans.
                return Ok(plan);
            }
            plans.catalog = Some(Arc::clone(catalog));
            plans.version = version;
            plans.by_text.clear();
        }
        plans.by_text.insert(text, Arc::clone(&plan));
        // Executed again at this address: its plan analysis is kept too,
        // without a copy of the plan (large plans are never copied).
        namidb_query::exec::routing_cache::keep(&plan);
        Ok(plan)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const Q: &str = "MATCH (p:Person {id: $id}) RETURN p.name AS name";

    #[test]
    fn a_repeated_statement_reuses_its_parse_and_plan() {
        let cache = StatementCache::default();
        let catalog = Arc::new(StatsCatalog::default());
        let a = cache.parse(Q).unwrap();
        let b = cache.parse(Q).unwrap();
        assert!(Arc::ptr_eq(&a, &b));
        let p1 = cache.plan(Q, &a, 1, &catalog).unwrap();
        let p2 = cache.plan(Q, &b, 1, &catalog).unwrap();
        assert!(Arc::ptr_eq(&p1, &p2));
        // The cached plan is the plan the uncached path builds.
        let fresh = namidb_query::plan(&namidb_query::parse(Q).unwrap(), &catalog).unwrap();
        assert_eq!(
            namidb_query::plan::explain(&p1),
            namidb_query::plan::explain(&fresh)
        );
    }

    #[test]
    fn a_new_catalog_drops_the_plans_of_the_old_one() {
        let cache = StatementCache::default();
        let old = Arc::new(StatsCatalog::default());
        let new = Arc::new(StatsCatalog::default());
        let q = cache.parse(Q).unwrap();
        let p_old = cache.plan(Q, &q, 1, &old).unwrap();
        let p_new = cache.plan(Q, &q, 2, &new).unwrap();
        assert!(!Arc::ptr_eq(&p_old, &p_new));
        // A late request still on the old catalog plans afresh and leaves
        // the newer plans in place.
        let p_late = cache.plan(Q, &q, 1, &old).unwrap();
        assert!(!Arc::ptr_eq(&p_late, &p_old));
        assert!(Arc::ptr_eq(&cache.plan(Q, &q, 2, &new).unwrap(), &p_new));
    }

    #[test]
    fn errors_are_not_cached_and_the_maps_stay_bounded() {
        let cache = StatementCache::default();
        assert!(cache.parse("MATCH (n RETURN n").is_err());
        assert!(cache.parse("MATCH (n RETURN n").is_err());
        let catalog = Arc::new(StatsCatalog::default());
        for i in 0..(MAX_ENTRIES + 50) {
            let text = format!("RETURN {i} AS x");
            let q = cache.parse(&text).unwrap();
            cache.plan(&text, &q, 1, &catalog).unwrap();
        }
        assert!(cache.parsed.lock().unwrap().len() <= MAX_ENTRIES);
        assert!(cache.plans.lock().unwrap().by_text.len() <= MAX_ENTRIES);
        // A statement too long to keep still parses and plans.
        let long = format!("RETURN '{}' AS x", "a".repeat(MAX_STATEMENT_BYTES));
        let q = cache.parse(&long).unwrap();
        cache.plan(&long, &q, 1, &catalog).unwrap();
        assert!(!cache.parsed.lock().unwrap().contains_key(&long));
    }

    #[test]
    fn the_maps_stay_within_their_text_budget() {
        let cache = StatementCache::default();
        let catalog = Arc::new(StatsCatalog::default());
        // Distinct statements just under the per-statement limit, as a client
        // that inlines id lists sends them.
        let list = |i: usize| {
            let mut text = format!("RETURN {i} AS i, [");
            while text.len() < MAX_STATEMENT_BYTES - 16 {
                text.push_str("12345, ");
            }
            text.push_str("0] AS ids");
            text
        };
        for i in 0..400 {
            let text = list(i);
            let q = cache.parse(&text).unwrap();
            cache.plan(&text, &q, 1, &catalog).unwrap();
            let parsed = cache.parsed.lock().unwrap();
            assert!(parsed.text_bytes <= MAX_TEXT_BYTES, "{}", parsed.text_bytes);
            assert!(parsed.contains_key(&text), "the newest statement is kept");
            let plans = cache.plans.lock().unwrap();
            assert!(plans.by_text.text_bytes <= MAX_TEXT_BYTES);
        }
        let parsed = cache.parsed.lock().unwrap();
        assert!(parsed.len() <= MAX_TEXT_BYTES / (MAX_STATEMENT_BYTES - 16));
        assert_eq!(
            parsed.text_bytes,
            parsed.map.keys().map(String::len).sum::<usize>()
        );
    }
}
