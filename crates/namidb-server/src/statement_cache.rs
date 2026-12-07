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
    by_text: HashMap<String, Arc<LogicalPlan>>,
}

/// One namespace's statement cache. Shared by the cloned `AppState`s of a
/// namespace, HTTP and Bolt alike.
#[derive(Default)]
pub struct StatementCache {
    parsed: Mutex<HashMap<String, Arc<Query>>>,
    plans: Mutex<Plans>,
}

fn insert_bounded<V>(map: &mut HashMap<String, V>, text: &str, value: V) {
    if map.len() >= MAX_ENTRIES && !map.contains_key(text) {
        if let Some(evict) = map.keys().next().cloned() {
            map.remove(&evict);
        }
    }
    map.insert(text.to_owned(), value);
}

impl StatementCache {
    /// The parse of `text`, from the cache or freshly parsed (and kept).
    pub(crate) fn parse(&self, text: &str) -> Result<Arc<Query>, Vec<ParseError>> {
        if !enabled() || text.len() > MAX_STATEMENT_BYTES {
            return namidb_query::parse(text).map(Arc::new);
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
        let parsed = Arc::new(namidb_query::parse(text)?);
        insert_bounded(
            &mut self
                .parsed
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner),
            text,
            Arc::clone(&parsed),
        );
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
            return namidb_query::plan(parsed, catalog).map(Arc::new);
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
        let plan = Arc::new(namidb_query::plan(parsed, catalog)?);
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
        insert_bounded(&mut plans.by_text, text, Arc::clone(&plan));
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
}
