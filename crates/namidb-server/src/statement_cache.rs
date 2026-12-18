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
//!
//! 3.8: the cache is also bounded by the memory its entries hold. A
//! statement's plan can be far larger than its text: the plan of a
//! 1,500-step pattern (7.5 KB of text) holds about 200 MB, and an engine
//! that answered eight such distinct statements kept 1.6 GB of plans for
//! good, refusing every statement afterwards for memory nobody was using.
//! Each entry is now measured as it is built (the bytes the building
//! thread kept, [`crate::alloc_count::thread_counted_bytes`]) and charged
//! to one process-wide budget ([`budget_bytes`], set by
//! `NAMIDB_STATEMENT_CACHE_MAX_BYTES`); an entry larger than a quarter of it
//! is not kept, and the memory guard's reclaim empties every namespace's
//! cache ([`clear_all`]).

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock, Weak};

use namidb_query::parser::ParseError;
use namidb_query::{LogicalPlan, LowerError, Query, StatsCatalog};

use crate::plan_cost::PlanCost;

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
/// ([`off_worker`]): their parse can take long, and so can planning a long
/// written pattern (a `CREATE` of thousands of parts), which the plan cost
/// does not count. 3.8: a shorter statement is planned that way too when
/// its cost says so ([`PlanCost::plans_off_worker`]): a short pattern of
/// many relationship steps can take long to plan.
const OFF_WORKER_STATEMENT_BYTES: usize = 8 * 1024;

/// Process-wide budget of the statement caches without a memory ceiling,
/// and the most any ceiling gives them.
const BUDGET_MAX_BYTES: usize = 64 * 1024 * 1024;
/// The least a ceiling gives them.
const BUDGET_MIN_BYTES: usize = 4 * 1024 * 1024;
/// With a memory ceiling, the budget is this fraction of it (1/16).
const BUDGET_CEILING_DIVISOR: usize = 16;
/// An entry larger than this fraction of the budget (1/4) is not kept.
const ENTRY_BUDGET_DIVISOR: usize = 4;

/// Overrides [`budget_bytes`] (bytes; `0` keeps nothing).
pub const STATEMENT_CACHE_MAX_BYTES_ENV: &str = "NAMIDB_STATEMENT_CACHE_MAX_BYTES";

/// Bytes the statement caches of every namespace hold, charged per entry.
static CHARGED: AtomicUsize = AtomicUsize::new(0);
/// Entries not kept because they were larger than an entry may be, or the
/// budget was held by other namespaces' entries.
static NOT_KEPT: AtomicU64 = AtomicU64::new(0);
/// Times [`clear_all`] emptied the caches.
static CLEARS: AtomicU64 = AtomicU64::new(0);
/// Whether this process turned the plan-analysis cache on
/// ([`enable_routing_cache_from_env`]).
static ROUTING_ON: AtomicBool = AtomicBool::new(false);
/// Bytes of plans whose analysis was kept with them
/// (`routing_cache::keep`) that the caches gave up since the analyses were
/// last forgotten.
static ROUTED_GIVEN_UP: AtomicUsize = AtomicUsize::new(0);
/// Times the kept plan analyses were forgotten.
static ANALYSES_FORGOTTEN: AtomicU64 = AtomicU64::new(0);

/// Turn the plan-analysis cache on unless `NAMIDB_ROUTING_CACHE` is
/// `0`/`false`/`off`/`no` (the server binary calls it once at boot).
pub fn enable_routing_cache_from_env() {
    namidb_query::exec::routing_cache::enable_from_env();
    let on = std::env::var("NAMIDB_ROUTING_CACHE")
        .map(|raw| {
            !matches!(
                raw.trim().to_ascii_lowercase().as_str(),
                "0" | "false" | "off" | "no"
            )
        })
        .unwrap_or(true);
    ROUTING_ON.store(on, Ordering::Relaxed);
}

/// 3.8: the analysis of a kept plan (`routing_cache::keep`) is about as
/// large as the plan, and the analysis cache lets it go only when it is
/// full (512 plans), not when the statement cache gives the plan up: one
/// 1,500-step plan kept its 190 MB analysis after the plan was gone.
/// Forget every kept analysis (they are rebuilt on use) once the plans
/// given up since the last time add up to the budget, so what outlives its
/// plan stays within about the budget.
fn routed_plan_given_up(bytes: usize) {
    let given_up = ROUTED_GIVEN_UP
        .fetch_add(bytes, Ordering::Relaxed)
        .saturating_add(bytes);
    if given_up > budget_bytes() {
        forget_plan_analyses();
    }
}

fn forget_plan_analyses() {
    ROUTED_GIVEN_UP.store(0, Ordering::Relaxed);
    if ROUTING_ON.load(Ordering::Relaxed) {
        namidb_query::exec::routing_cache::set_enabled(false);
        namidb_query::exec::routing_cache::set_enabled(true);
        ANALYSES_FORGOTTEN.fetch_add(1, Ordering::Relaxed);
    }
}

/// Times the kept plan analyses were forgotten (process total).
pub fn analyses_forgotten() -> u64 {
    ANALYSES_FORGOTTEN.load(Ordering::Relaxed)
}

/// The process-wide budget of the statement caches, in bytes: a sixteenth
/// of the memory ceiling, between 4 and 64 MiB (64 MiB without a ceiling),
/// or `NAMIDB_STATEMENT_CACHE_MAX_BYTES`.
pub fn budget_bytes() -> usize {
    static SET: OnceLock<Option<usize>> = OnceLock::new();
    if let Some(bytes) = *SET.get_or_init(|| {
        std::env::var(STATEMENT_CACHE_MAX_BYTES_ENV)
            .ok()
            .and_then(|raw| raw.trim().parse::<usize>().ok())
    }) {
        return bytes;
    }
    budget_for_ceiling(crate::memory::process_ceiling())
}

fn budget_for_ceiling(ceiling: usize) -> usize {
    if ceiling == 0 {
        BUDGET_MAX_BYTES
    } else {
        (ceiling / BUDGET_CEILING_DIVISOR).clamp(BUDGET_MIN_BYTES, BUDGET_MAX_BYTES)
    }
}

/// Bytes the statement caches hold now (all namespaces).
pub fn cached_bytes() -> usize {
    CHARGED.load(Ordering::Relaxed)
}

/// Entries not kept for their size (process total).
pub fn entries_not_kept() -> u64 {
    NOT_KEPT.load(Ordering::Relaxed)
}

/// Times the memory guard emptied the statement caches (process total).
pub fn clears() -> u64 {
    CLEARS.load(Ordering::Relaxed)
}

/// Run `work` (the parse of a statement, or a plan) on this thread; when
/// `costly`, on a multi-threaded runtime, first hand the worker's other
/// tasks to the rest of the pool ([`tokio::task::block_in_place`]), so they
/// keep being served meanwhile, and when it took long, give the memory its
/// temporaries freed back afterwards ([`crate::memory::return_thread_memory`]).
fn off_worker<T>(costly: bool, work: impl FnOnce() -> T) -> T {
    if !costly {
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

/// Run `work` and measure what it kept: the bytes this thread allocated in
/// it and did not free ([`crate::alloc_count::thread_counted_bytes`]), or
/// `estimate` without the counting allocator.
fn measured<T>(estimate: usize, work: impl FnOnce() -> T) -> (T, usize) {
    if !crate::alloc_count::thread_counting() {
        return (work(), estimate);
    }
    let before = crate::alloc_count::thread_counted_bytes();
    let output = work();
    let kept = crate::alloc_count::thread_counted_bytes().wrapping_sub(before);
    (output, usize::try_from(kept).unwrap_or(0))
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

/// The maps of one namespace's cache.
#[derive(Default)]
struct Maps {
    parsed: Mutex<Bounded<Arc<Query>>>,
    plans: Mutex<Plans>,
}

impl Maps {
    /// Drop every entry; answers the bytes they were charged.
    fn clear(&self) -> usize {
        let parsed = std::mem::take(
            &mut *self
                .parsed
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner),
        );
        let plans = std::mem::take(
            &mut self
                .plans
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .by_text,
        );
        // Dropped here, outside the locks.
        parsed.charged_bytes() + plans.charged_bytes()
    }
}

/// Every namespace's maps, for [`clear_all`].
fn every_cache() -> &'static Mutex<Vec<Weak<Maps>>> {
    static ALL: OnceLock<Mutex<Vec<Weak<Maps>>>> = OnceLock::new();
    ALL.get_or_init(|| Mutex::new(Vec::new()))
}

/// Empty the statement cache of every namespace (the memory guard's reclaim
/// does at the ceiling: the entries are rebuilt on use). Answers the bytes
/// they were charged.
pub fn clear_all() -> usize {
    let live: Vec<Arc<Maps>> = {
        let mut all = every_cache()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        all.retain(|maps| maps.strong_count() > 0);
        all.iter().filter_map(Weak::upgrade).collect()
    };
    let freed = live.iter().map(|maps| maps.clear()).sum();
    if freed > 0 {
        CLEARS.fetch_add(1, Ordering::Relaxed);
    }
    forget_plan_analyses();
    freed
}

/// One namespace's statement cache. Shared by the cloned `AppState`s of a
/// namespace, HTTP and Bolt alike.
pub struct StatementCache {
    maps: Arc<Maps>,
}

impl Default for StatementCache {
    fn default() -> Self {
        let maps = Arc::new(Maps::default());
        let mut all = every_cache()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if all.len() >= 64 && all.len().is_power_of_two() {
            all.retain(|maps| maps.strong_count() > 0);
        }
        all.push(Arc::downgrade(&maps));
        Self { maps }
    }
}

/// A kept value and the bytes it is charged ([`CHARGED`]), given back when
/// it is dropped.
struct Charged<V> {
    value: V,
    bytes: usize,
    /// A plan whose analysis was kept with it (`routing_cache::keep`).
    routed: bool,
}

impl<V> Drop for Charged<V> {
    fn drop(&mut self) {
        CHARGED.fetch_sub(self.bytes, Ordering::Relaxed);
        if self.routed {
            routed_plan_given_up(self.bytes);
        }
    }
}

/// A map by statement text, bounded by entries ([`MAX_ENTRIES`]), by the
/// bytes of text it keeps ([`MAX_TEXT_BYTES`]) and by the process-wide
/// budget its entries are charged to ([`budget_bytes`]).
struct Bounded<V> {
    map: HashMap<String, Charged<V>>,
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
        self.map.get(text).map(|entry| &entry.value)
    }

    #[cfg(test)]
    fn len(&self) -> usize {
        self.map.len()
    }

    #[cfg(test)]
    fn contains_key(&self, text: &str) -> bool {
        self.map.contains_key(text)
    }

    fn charged_bytes(&self) -> usize {
        self.map.values().map(|entry| entry.bytes).sum()
    }

    fn clear(&mut self) {
        self.map.clear();
        self.text_bytes = 0;
    }

    fn evict_one_other_than(&mut self, text: &str) -> bool {
        let Some(evict) = self.map.keys().find(|key| key.as_str() != text).cloned() else {
            return false;
        };
        self.map.remove(&evict);
        self.text_bytes = self.text_bytes.saturating_sub(evict.len());
        true
    }

    /// Keep `value` for `text`, charged `bytes` (its text included), giving
    /// up arbitrary other entries until every bound holds again. Not kept
    /// (answers `false`) when it alone is larger than an entry may be
    /// ([`ENTRY_BUDGET_DIVISOR`]) or the budget is held by other
    /// namespaces' entries.
    fn insert(&mut self, text: &str, value: V, bytes: usize) -> bool {
        if self.map.contains_key(text) {
            return true;
        }
        let bytes = bytes.saturating_add(text.len());
        let budget = budget_bytes();
        if bytes > budget / ENTRY_BUDGET_DIVISOR {
            NOT_KEPT.fetch_add(1, Ordering::Relaxed);
            return false;
        }
        while self.map.len() >= MAX_ENTRIES
            || self.text_bytes.saturating_add(text.len()) > MAX_TEXT_BYTES
            || CHARGED.load(Ordering::Relaxed).saturating_add(bytes) > budget
        {
            if !self.evict_one_other_than(text) {
                break;
            }
        }
        let mut held = CHARGED.load(Ordering::Acquire);
        loop {
            if held.saturating_add(bytes) > budget {
                NOT_KEPT.fetch_add(1, Ordering::Relaxed);
                return false;
            }
            match CHARGED.compare_exchange_weak(
                held,
                held + bytes,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => break,
                Err(now) => held = now,
            }
        }
        self.text_bytes = self.text_bytes.saturating_add(text.len());
        self.map.insert(
            text.to_owned(),
            Charged {
                value,
                bytes,
                routed: false,
            },
        );
        true
    }

    /// The entry of `text` had its analysis kept with it.
    fn mark_routed(&mut self, text: &str) {
        if let Some(entry) = self.map.get_mut(text) {
            entry.routed = ROUTING_ON.load(Ordering::Relaxed);
        }
    }
}

/// Why a statement was not planned: the planner's own error, or a refusal
/// of the planning admission ([`crate::memory::MemoryGovernor::admit_planning`]).
pub(crate) enum PlanFailure {
    Lower(LowerError),
    Refused(crate::refusal::Refusal),
}

impl StatementCache {
    /// The parse of `text`, from the cache or freshly parsed (and kept).
    pub(crate) fn parse(&self, text: &str) -> Result<Arc<Query>, Vec<ParseError>> {
        let costly = text.len() >= OFF_WORKER_STATEMENT_BYTES;
        if !enabled() || text.len() > MAX_STATEMENT_BYTES {
            return off_worker(costly, || namidb_query::parse(text)).map(Arc::new);
        }
        if let Some(hit) = self
            .maps
            .parsed
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(text)
            .cloned()
        {
            PARSE_HITS.fetch_add(1, Ordering::Relaxed);
            return Ok(hit);
        }
        // A syntax tree is a few times its text.
        let (parsed, bytes) = measured(text.len().saturating_mul(8), || {
            off_worker(costly, || namidb_query::parse(text).map(Arc::new))
        });
        let parsed = parsed?;
        self.maps
            .parsed
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(text, Arc::clone(&parsed), bytes);
        Ok(parsed)
    }

    /// The plan of `parsed` (the parse of `text`) against `catalog`, from
    /// the cache when it was built against this very catalog; otherwise
    /// planned once `memory` admits its planning
    /// ([`crate::memory::MemoryGovernor::admit_planning`], waiting until
    /// the request's admission deadline at most), and kept when `catalog`
    /// is the newest one seen and it fits the budget.
    pub(crate) async fn plan_admitted(
        &self,
        text: &str,
        parsed: &Query,
        version: u64,
        catalog: &Arc<StatsCatalog>,
        memory: &Arc<crate::memory::MemoryGovernor>,
    ) -> Result<Arc<LogicalPlan>, PlanFailure> {
        if let Some(hit) = self.cached_plan(text, catalog) {
            return Ok(hit);
        }
        let cost = PlanCost::of(parsed, text.len());
        let deadline = crate::RequestAdmission::current_or_now(memory.admission_wait()).deadline;
        let _planning = memory
            .admit_planning(cost.planning_bytes(), deadline)
            .await
            .map_err(|refusal| match refusal {
                crate::memory::PlanningRefusal::TooLarge(e) => {
                    PlanFailure::Lower(e.into_lower_error(parsed.span))
                }
                crate::memory::PlanningRefusal::Busy(busy) => PlanFailure::Refused(busy.refusal()),
            })?;
        self.plan_now(text, parsed, version, catalog, cost)
            .map_err(PlanFailure::Lower)
    }

    /// The cached plan of `text`, when it was built against `catalog`.
    fn cached_plan(&self, text: &str, catalog: &Arc<StatsCatalog>) -> Option<Arc<LogicalPlan>> {
        if !enabled() || text.len() > MAX_STATEMENT_BYTES {
            return None;
        }
        let plans = self
            .maps
            .plans
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if !plans
            .catalog
            .as_ref()
            .is_some_and(|c| Arc::ptr_eq(c, catalog))
        {
            return None;
        }
        let hit = plans.by_text.get(text).cloned()?;
        PLAN_HITS.fetch_add(1, Ordering::Relaxed);
        Some(hit)
    }

    /// [`Self::plan_admitted`] without the admission (tests).
    #[cfg(test)]
    pub(crate) fn plan(
        &self,
        text: &str,
        parsed: &Query,
        version: u64,
        catalog: &Arc<StatsCatalog>,
    ) -> Result<Arc<LogicalPlan>, LowerError> {
        if let Some(hit) = self.cached_plan(text, catalog) {
            return Ok(hit);
        }
        self.plan_now(
            text,
            parsed,
            version,
            catalog,
            PlanCost::of(parsed, text.len()),
        )
    }

    /// Plan `parsed` now (off the request worker when `cost` says so) and
    /// keep the plan when it may be kept.
    fn plan_now(
        &self,
        text: &str,
        parsed: &Query,
        version: u64,
        catalog: &Arc<StatsCatalog>,
        cost: PlanCost,
    ) -> Result<Arc<LogicalPlan>, LowerError> {
        let costly = cost.plans_off_worker() || text.len() >= OFF_WORKER_STATEMENT_BYTES;
        let (plan, bytes) = measured(cost.planning_bytes(), || {
            off_worker(costly, || namidb_query::plan(parsed, catalog).map(Arc::new))
        });
        let plan = plan?;
        if !enabled() || text.len() > MAX_STATEMENT_BYTES {
            return Ok(plan);
        }
        let mut plans = self
            .maps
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
        if plans.by_text.insert(text, Arc::clone(&plan), bytes) {
            // Executed again at this address: its plan analysis is kept
            // too, without a copy of the plan (large plans are never
            // copied). A plan the cache does not keep is not registered:
            // its analysis would outlive it.
            namidb_query::exec::routing_cache::keep(&plan);
            plans.by_text.mark_routed(text);
        }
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
        assert!(cache.maps.parsed.lock().unwrap().len() <= MAX_ENTRIES);
        assert!(cache.maps.plans.lock().unwrap().by_text.len() <= MAX_ENTRIES);
        // A statement too long to keep still parses and plans.
        let long = format!("RETURN '{}' AS x", "a".repeat(MAX_STATEMENT_BYTES));
        let q = cache.parse(&long).unwrap();
        cache.plan(&long, &q, 1, &catalog).unwrap();
        assert!(!cache.maps.parsed.lock().unwrap().contains_key(&long));
    }

    fn chain(n: usize, salt: usize) -> String {
        format!(
            "MATCH (a:Deep{salt}){} RETURN count(*) AS c",
            "-->()".repeat(n)
        )
    }

    /// 3.8: an engine that answered a few distinct long patterns kept every
    /// plan (about 200 MB each at 1,500 steps) and refused every statement
    /// after that. A plan larger than a quarter of the budget is planned
    /// and served but not kept, and what is kept stays within the budget.
    #[test]
    fn analyses_kept_with_plans_go_when_their_plans_go() {
        // Turns the process-wide plan-analysis cache on.
        if !crate::test_process::run_in_own_process(
            module_path!(),
            "analyses_kept_with_plans_go_when_their_plans_go",
        ) {
            return;
        }
        std::env::set_var(STATEMENT_CACHE_MAX_BYTES_ENV, (16usize << 20).to_string());
        std::env::set_var("NAMIDB_ROUTING_CACHE", "1");
        enable_routing_cache_from_env();
        assert_eq!(budget_bytes(), 16 << 20);
        let catalog = Arc::new(StatsCatalog::default());
        let cache = StatementCache::default();
        // Plans of 100 steps (a few MB each, with their analyses) kept and
        // given up for newer ones: otherwise every analysis stays until 512
        // plans have been kept.
        for salt in 1..=40 {
            let text = chain(100, salt);
            let q = cache.parse(&text).unwrap();
            let plan = cache.plan(&text, &q, 1, &catalog).unwrap();
            assert!(Arc::ptr_eq(
                &plan,
                &cache.plan(&text, &q, 1, &catalog).unwrap()
            ));
        }
        let forgotten = analyses_forgotten();
        assert!(forgotten >= 1, "the analyses outlived their plans");
        assert!(ROUTED_GIVEN_UP.load(Ordering::Relaxed) <= budget_bytes());
        // The memory guard's reclaim forgets them too.
        clear_all();
        assert!(analyses_forgotten() > forgotten);
        assert_eq!(ROUTED_GIVEN_UP.load(Ordering::Relaxed), 0);
        namidb_query::exec::routing_cache::set_enabled(false);
    }

    /// Long patterns are planned on a thread with the server's statement
    /// stack, as the server plans them.
    #[test]
    fn plans_are_kept_within_the_memory_budget() {
        // Counts every namespace's cached bytes and empties them: other
        // tests of this binary plan statements too.
        if !crate::test_process::run_in_own_process(
            module_path!(),
            "plans_are_kept_within_the_memory_budget",
        ) {
            return;
        }
        std::thread::Builder::new()
            .stack_size(namidb_query::STATEMENT_THREAD_STACK_BYTES)
            .spawn(plans_are_kept_within_the_memory_budget_on_a_statement_stack)
            .unwrap()
            .join()
            .unwrap();
    }

    fn plans_are_kept_within_the_memory_budget_on_a_statement_stack() {
        let catalog = Arc::new(StatsCatalog::default());
        let budget = budget_bytes();
        // Planning 1,100 steps is charged 16 KiB a step (17.2 MiB, the
        // measure without the counting allocator), past a quarter of 64 MiB.
        let big = chain(1_100, 0);
        assert!(
            PlanCost::of(&namidb_query::parse(&big).unwrap(), big.len()).planning_bytes()
                > budget / ENTRY_BUDGET_DIVISOR
        );
        let cache = StatementCache::default();
        let q = cache.parse(&big).unwrap();
        let first = cache.plan(&big, &q, 1, &catalog).unwrap();
        let again = cache.plan(&big, &q, 1, &catalog).unwrap();
        assert!(
            !Arc::ptr_eq(&first, &again),
            "a plan this large is not kept"
        );
        assert!(entries_not_kept() >= 1);
        assert!(!cache.maps.plans.lock().unwrap().by_text.contains_key(&big));
        // Plans of 800 steps (12.5 MiB each) are kept, up to the budget.
        for salt in 1..=8 {
            let text = chain(800, salt);
            let q = cache.parse(&text).unwrap();
            let plan = cache.plan(&text, &q, 1, &catalog).unwrap();
            assert!(cached_bytes() <= budget, "{} > {budget}", cached_bytes());
            assert!(
                Arc::ptr_eq(&plan, &cache.plan(&text, &q, 1, &catalog).unwrap()),
                "the newest one is kept"
            );
        }
        let kept = cache.maps.plans.lock().unwrap().by_text.len();
        assert!(kept < 8, "older plans were given up for newer ones: {kept}");
        // The memory guard's reclaim empties every namespace's cache.
        let other = StatementCache::default();
        let q = other.parse(Q).unwrap();
        other.plan(Q, &q, 1, &catalog).unwrap();
        assert!(cached_bytes() > 0);
        assert!(clear_all() > 0);
        assert_eq!(cached_bytes(), 0);
        assert_eq!(other.maps.plans.lock().unwrap().by_text.len(), 0);
        assert_eq!(cache.maps.parsed.lock().unwrap().len(), 0);
        assert!(clears() >= 1);
        // Rebuilt on use.
        let q = other.parse(Q).unwrap();
        let p1 = other.plan(Q, &q, 1, &catalog).unwrap();
        assert!(Arc::ptr_eq(&p1, &other.plan(Q, &q, 1, &catalog).unwrap()));
    }

    #[test]
    fn the_budget_follows_the_ceiling() {
        assert_eq!(budget_for_ceiling(0), 64 << 20);
        assert_eq!(budget_for_ceiling(429_496_728), 429_496_728 / 16);
        assert_eq!(budget_for_ceiling(32 << 20), 4 << 20);
        assert_eq!(budget_for_ceiling(64 << 30), 64 << 20);
    }

    #[test]
    fn the_maps_stay_within_their_text_budget() {
        // The process-wide cache budget is shared with every other test of
        // this binary.
        if !crate::test_process::run_in_own_process(
            module_path!(),
            "the_maps_stay_within_their_text_budget",
        ) {
            return;
        }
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
            let parsed = cache.maps.parsed.lock().unwrap();
            assert!(parsed.text_bytes <= MAX_TEXT_BYTES, "{}", parsed.text_bytes);
            assert!(parsed.contains_key(&text), "the newest statement is kept");
            let plans = cache.maps.plans.lock().unwrap();
            assert!(plans.by_text.text_bytes <= MAX_TEXT_BYTES);
        }
        let parsed = cache.maps.parsed.lock().unwrap();
        assert!(parsed.len() <= MAX_TEXT_BYTES / (MAX_STATEMENT_BYTES - 16));
        assert_eq!(
            parsed.text_bytes,
            parsed.map.keys().map(String::len).sum::<usize>()
        );
    }
}
