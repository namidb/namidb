//! 3.7: the plan analysis (`PlanRouting::analyze`) kept with the plan.
//!
//! Every execution analysed its plan again: which aliases are read, which
//! properties each node binding needs, which bindings each operator must
//! carry. The answer depends on the plan alone, and a server executes the
//! same cached plan (one allocation, shared) over and over, so the analysis
//! was repeated for every statement: about 4% of the CPU of a short read.
//!
//! The cache is keyed by the address of the plan's root and holds a copy of
//! the plan and the addresses of all its operators. A hit requires all three
//! to be equal (the operator addresses matter: part of the analysis is keyed
//! by them), so a different plan that happens to reuse an address is
//! analysed afresh. Every switch the analysis reads is a process setting in
//! the server, so a hit returns what a fresh analysis would.
//!
//! 3.8: a plan the caller keeps in an `Arc` (the server's statement cache)
//! can be registered with [`keep`]. Its analysis is then kept with a `Weak`
//! to that very allocation instead of a copy of the plan: a hit requires the
//! `Weak` to be alive and to point at the plan being executed, which makes it
//! the same, unchanged plan (a live `Arc` is immutable, and the allocation a
//! `Weak` holds is never reused by another plan). That costs no copy, so it
//! covers large plans too, which are never copied (see [`MAX_PLAN_BYTES`]).
//!
//! Off unless the process turns it on ([`enable_from_env`], called by the
//! server binary; `NAMIDB_ROUTING_CACHE=0` keeps it off): tests flip
//! per-thread switches the analysis reads, between two executions of plans
//! that may share an address.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock, Weak};

use crate::exec::walker::PlanRouting;
use crate::plan::logical::LogicalPlan;

static ENABLED: AtomicBool = AtomicBool::new(false);

/// Plans kept at most; the cache is emptied when it would grow past this.
const MAX_ENTRIES: usize = 512;

/// 3.8: a plan larger than this (its `Debug` form as the measure) is
/// analysed afresh on every execution instead of being copied into the
/// cache. The cache keeps a copy of each plan it analysed, and a plan the
/// statement cache does not keep (a long statement) arrives at a new address
/// every time: 3.7.0 kept up to 512 copies, so a 1,376-step pattern sent four
/// times (about 230 MB a copy) got a 1 GiB engine OOM-killed.
const MAX_PLAN_BYTES: usize = 1024 * 1024;

/// Counts formatted bytes and stops formatting past [`MAX_PLAN_BYTES`].
struct BoundedLen(usize);

impl std::fmt::Write for BoundedLen {
    fn write_str(&mut self, s: &str) -> std::fmt::Result {
        self.0 += s.len();
        if self.0 > MAX_PLAN_BYTES {
            return Err(std::fmt::Error);
        }
        Ok(())
    }
}

/// Whether a copy of `plan` is small enough to keep (cost bounded by
/// [`MAX_PLAN_BYTES`] of formatting).
fn small_enough(plan: &LogicalPlan) -> bool {
    use std::fmt::Write;
    write!(BoundedLen(0), "{plan:?}").is_ok()
}

struct Entry {
    operators: Vec<usize>,
    plan: LogicalPlan,
    routing: Arc<PlanRouting>,
}

/// The analysis of a plan registered with [`keep`]: no copy of the plan, a
/// `Weak` to the caller's allocation.
struct Kept {
    plan: Weak<LogicalPlan>,
    routing: OnceLock<Arc<PlanRouting>>,
}

fn kept() -> &'static Mutex<HashMap<usize, Arc<Kept>>> {
    static KEPT: OnceLock<Mutex<HashMap<usize, Arc<Kept>>>> = OnceLock::new();
    KEPT.get_or_init(|| Mutex::new(HashMap::new()))
}

/// Register `plan`, which the caller keeps and executes again at the same
/// address (the server's statement cache), so its analysis is reused for as
/// long as the caller keeps it, whatever its size. Holds only a `Weak` (the
/// plan's top allocation stays reserved, its contents are freed with the last
/// `Arc`). No effect while the cache is off.
pub fn keep(plan: &Arc<LogicalPlan>) {
    if !ENABLED.load(Ordering::Relaxed) {
        return;
    }
    let root = Arc::as_ptr(plan) as usize;
    let mut map = kept().lock().unwrap_or_else(|e| e.into_inner());
    if let Some(held) = map.get(&root) {
        if held.plan.as_ptr() as usize == root && held.plan.strong_count() > 0 {
            return;
        }
    }
    if map.len() >= MAX_ENTRIES && !map.contains_key(&root) {
        map.retain(|_, held| held.plan.strong_count() > 0);
        if map.len() >= MAX_ENTRIES {
            map.clear();
        }
    }
    map.insert(
        root,
        Arc::new(Kept {
            plan: Arc::downgrade(plan),
            routing: OnceLock::new(),
        }),
    );
}

/// The analysis of `plan` when it is a plan registered with [`keep`] and
/// still kept by its caller.
fn kept_routing(plan: &LogicalPlan, root: usize) -> Option<Arc<PlanRouting>> {
    let held = kept()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(&root)
        .cloned()?;
    let alive = held.plan.upgrade()?;
    if !std::ptr::eq(Arc::as_ptr(&alive), plan) {
        return None;
    }
    let mut fresh = false;
    let routing = held.routing.get_or_init(|| {
        fresh = true;
        Arc::new(PlanRouting::analyze(plan))
    });
    if !fresh {
        HITS.fetch_add(1, Ordering::Relaxed);
    }
    Some(Arc::clone(routing))
}

fn cache() -> &'static Mutex<HashMap<usize, Arc<Entry>>> {
    static CACHE: OnceLock<Mutex<HashMap<usize, Arc<Entry>>>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(HashMap::new()))
}

/// Turn the cache on for this process unless `NAMIDB_ROUTING_CACHE` is
/// `0`/`false`/`off`/`no`.
pub fn enable_from_env() {
    let on = std::env::var("NAMIDB_ROUTING_CACHE")
        .map(|raw| {
            !matches!(
                raw.trim().to_ascii_lowercase().as_str(),
                "0" | "false" | "off" | "no"
            )
        })
        .unwrap_or(true);
    set_enabled(on);
}

/// Turn the cache on or off for this process (off empties it).
pub fn set_enabled(on: bool) {
    ENABLED.store(on, Ordering::Relaxed);
    if !on {
        cache().lock().unwrap_or_else(|e| e.into_inner()).clear();
        kept().lock().unwrap_or_else(|e| e.into_inner()).clear();
    }
}

fn operators(plan: &LogicalPlan, out: &mut Vec<usize>) {
    out.push(plan as *const LogicalPlan as usize);
    for child in plan.children() {
        operators(child, out);
    }
}

/// The analysis of `plan`: from the cache when this very plan (same root and
/// operator addresses, equal contents) was analysed before.
pub(crate) fn routing(plan: &LogicalPlan) -> Arc<PlanRouting> {
    routing_with(plan, ENABLED.load(Ordering::Relaxed))
}

fn routing_with(plan: &LogicalPlan, enabled: bool) -> Arc<PlanRouting> {
    if !enabled {
        return Arc::new(PlanRouting::analyze(plan));
    }
    let root = plan as *const LogicalPlan as usize;
    if let Some(routing) = kept_routing(plan, root) {
        return routing;
    }
    let mut ops = Vec::with_capacity(32);
    operators(plan, &mut ops);
    let held = cache()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(&root)
        .cloned();
    if let Some(entry) = held {
        if entry.operators == ops && entry.plan == *plan {
            HITS.fetch_add(1, Ordering::Relaxed);
            return Arc::clone(&entry.routing);
        }
    }
    let routing = Arc::new(PlanRouting::analyze(plan));
    if !small_enough(plan) {
        return routing;
    }
    let entry = Arc::new(Entry {
        operators: ops,
        plan: plan.clone(),
        routing: Arc::clone(&routing),
    });
    let mut map = cache().lock().unwrap_or_else(|e| e.into_inner());
    if map.len() >= MAX_ENTRIES && !map.contains_key(&root) {
        map.clear();
    }
    map.insert(root, entry);
    routing
}

static HITS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Executions that reused a cached analysis (process total).
pub fn hits() -> u64 {
    HITS.load(Ordering::Relaxed)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn plan(q: &str) -> LogicalPlan {
        crate::optimize::optimize(
            crate::plan::lower(&crate::parser::parse(q).unwrap()).unwrap(),
            &crate::cost::StatsCatalog::empty(),
        )
    }

    /// A statement whose plan's `Debug` form is over 1 MiB: 1,000 steps
    /// with 1,000-byte variable names (a plan's size is linear in its
    /// steps; it was quadratic when each hop listed every earlier
    /// relationship, and 600 plain steps were enough).
    fn large_statement() -> String {
        let pad = "x".repeat(1000);
        let mut q = format!("MATCH (a0{pad}:Deep)");
        for i in 1..=1000 {
            q.push_str(&format!("-->(a{i}{pad})"));
        }
        q.push_str(" RETURN count(*) AS c");
        q
    }

    #[test]
    fn a_large_plan_is_not_copied_into_the_cache() {
        let q = large_statement();
        let big = Box::new(plan(&q));
        assert!(!small_enough(&big));
        let first = routing_with(&big, true);
        assert!(!Arc::ptr_eq(&first, &routing_with(&big, true)));
        assert!(!cache()
            .lock()
            .unwrap()
            .contains_key(&(&*big as *const LogicalPlan as usize)));
        let small = Box::new(plan("MATCH (n:P {k: 1})-[:R]->(m) RETURN m.x"));
        assert!(small_enough(&small));
    }

    /// A long statement's plan, kept by the statement cache and executed
    /// again at the same address, reuses its analysis without being copied
    /// (it was analysed afresh on every execution: 0.15 s for 1,300 steps).
    #[test]
    fn a_kept_large_plan_reuses_its_analysis_without_a_copy() {
        let q = large_statement();
        let big = Arc::new(plan(&q));
        assert!(!small_enough(&big));
        let root = Arc::as_ptr(&big) as usize;
        // Not registered: analysed afresh each time, as before.
        assert!(!Arc::ptr_eq(
            &routing_with(&big, true),
            &routing_with(&big, true)
        ));
        // Registered (only while the cache is on; a direct call here).
        kept().lock().unwrap().insert(
            root,
            Arc::new(Kept {
                plan: Arc::downgrade(&big),
                routing: OnceLock::new(),
            }),
        );
        let first = routing_with(&big, true);
        assert!(Arc::ptr_eq(&first, &routing_with(&big, true)));
        assert!(!cache().lock().unwrap().contains_key(&root), "no copy");
        // An equal plan elsewhere is analysed anew.
        let copy = Arc::new((*big).clone());
        assert!(!Arc::ptr_eq(&first, &routing_with(&copy, true)));
        // Once the caller lets the plan go, the entry no longer answers.
        let weak = Arc::downgrade(&big);
        drop(big);
        assert!(weak.upgrade().is_none());
        assert!(kept_routing(&copy, root).is_none());
        kept().lock().unwrap().remove(&root);
    }

    #[test]
    fn only_the_same_plan_reuses_its_analysis() {
        let a = Box::new(plan("MATCH (n:P {k: 1})-[:R]->(m) RETURN m.x"));
        let first = routing_with(&a, true);
        let again = routing_with(&a, true);
        assert!(Arc::ptr_eq(&first, &again), "same plan, same analysis");
        // An equal plan elsewhere (other operator addresses) is analysed anew.
        let copy = a.clone();
        assert!(!Arc::ptr_eq(&first, &routing_with(&copy, true)));
        // Off: always analysed.
        assert!(!Arc::ptr_eq(&first, &routing_with(&a, false)));
        // A different plan put where the first one was is analysed anew.
        let root = &*a as *const LogicalPlan as usize;
        let mut b = a;
        *b = plan("MATCH (n:P {k: 1})-[:R]->(m) RETURN m.y");
        assert_eq!(&*b as *const LogicalPlan as usize, root);
        assert!(!Arc::ptr_eq(&first, &routing_with(&b, true)));
    }
}
