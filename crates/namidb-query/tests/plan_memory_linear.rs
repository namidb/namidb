//! Planning a long pattern costs memory linear in its relationship steps.
//!
//! Cypher keeps the relationships of one MATCH pattern distinct. The plan
//! used to hold that as one check per pair of relationships (each hop named
//! every earlier one), so a 2,048-step MATCH planned in hundreds of MiB.
//! Each hop now holds one link to the relationships bound before it, shared
//! by every later hop, so the plan grows by a constant per step.
//!
//! The measure is the live heap high-water mark (bytes handed out by the
//! allocator and not yet returned, the counter the server's memory guard
//! reads) while one statement is parsed, lowered, optimised and run on an
//! empty store, on a thread with the server's statement stack.
//!
//! `report_planning_memory` (ignored) prints the table for the step counts
//! in `NAMIDB_PLAN_PROFILE_STEPS` (default `500,1000,1500,2000`).

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Instant;

use namidb_core::id::NamespaceId;
use namidb_storage::{NamespacePaths, WriterSession};
use object_store::memory::InMemory;

use namidb_query::{execute, lower, optimize, parse, Params, StatsCatalog};

struct Peak;

static LIVE: AtomicUsize = AtomicUsize::new(0);
static HIGH: AtomicUsize = AtomicUsize::new(0);

unsafe impl GlobalAlloc for Peak {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let p = unsafe { System.alloc(layout) };
        if !p.is_null() {
            let now = LIVE.fetch_add(layout.size(), Ordering::Relaxed) + layout.size();
            HIGH.fetch_max(now, Ordering::Relaxed);
        }
        p
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) };
        LIVE.fetch_sub(layout.size(), Ordering::Relaxed);
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let p = unsafe { System.realloc(ptr, layout, new_size) };
        if !p.is_null() {
            if new_size >= layout.size() {
                let grow = new_size - layout.size();
                let now = LIVE.fetch_add(grow, Ordering::Relaxed) + grow;
                HIGH.fetch_max(now, Ordering::Relaxed);
            } else {
                LIVE.fetch_sub(layout.size() - new_size, Ordering::Relaxed);
            }
        }
        p
    }
}

#[global_allocator]
static ALLOC: Peak = Peak;

/// The live heap high-water mark above `base` since the last reset.
fn reset() -> usize {
    let now = LIVE.load(Ordering::Relaxed);
    HIGH.store(now, Ordering::Relaxed);
    now
}

fn peak_since(base: usize) -> usize {
    HIGH.load(Ordering::Relaxed).saturating_sub(base)
}

/// The parsed `match_hops(steps)`. Past the parser's step cap the steps
/// are built from a parsed one with their node renamed in turn, the AST the
/// parser would give without the cap (the parse is then not measured).
fn statement(steps: usize) -> Option<namidb_query::Query> {
    if steps <= namidb_query::MAX_PATTERN_STEPS {
        return parse(&match_hops(steps)).ok();
    }
    let mut query = parse("MATCH (a0:Deep)-->(a1) RETURN count(*) AS c").unwrap();
    let namidb_query::parser::Clause::Match(m) = &mut query.head.clauses[0] else {
        panic!("first clause is the MATCH");
    };
    let step = m.patterns[0].element.chain[0].clone();
    m.patterns[0].element.chain = (1..=steps)
        .map(|i| {
            let mut s = step.clone();
            if let Some(b) = s.1.binding.as_mut() {
                b.name = format!("a{i}");
            }
            s
        })
        .collect();
    Some(query)
}

fn match_hops(steps: usize) -> String {
    let mut q = String::from("MATCH (a0:Deep)");
    for i in 1..=steps {
        q.push_str(&format!("-->(a{i})"));
    }
    q.push_str(" RETURN count(*) AS c");
    q
}

#[derive(Debug, Clone, Copy)]
struct Measure {
    steps: usize,
    /// Peak live heap above the start while the statement was parsed,
    /// lowered and optimised (the plan of every earlier phase still held).
    plan_bytes: usize,
    /// Peak live heap above the start while the plan ran on an empty store.
    run_bytes: usize,
    plan_ms: u128,
    run_ms: u128,
}

/// Plan and run `MATCH (a0:Deep)-->...-->(aN) RETURN count(*)` on an empty
/// store. `None` when the statement is refused (parse or lowering).
fn measure(steps: usize) -> Option<Measure> {
    let beyond_parser = steps > namidb_query::MAX_PATTERN_STEPS;
    let prebuilt = if beyond_parser {
        statement(steps)
    } else {
        None
    };
    std::thread::Builder::new()
        .stack_size(namidb_query::STATEMENT_THREAD_STACK_BYTES)
        .spawn(move || {
            let rt = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .unwrap();
            rt.block_on(async move {
                let paths = NamespacePaths::new("t", NamespaceId::new("deep").unwrap());
                let writer = WriterSession::open(Arc::new(InMemory::new()), paths)
                    .await
                    .unwrap();
                let snap = writer.snapshot();
                let catalog = StatsCatalog::from_manifest(&snap.manifest().manifest);
                let base = reset();
                let started = Instant::now();
                let parsed = match prebuilt {
                    Some(query) => query,
                    None => statement(steps)?,
                };
                let lowered = lower(&parsed).ok()?;
                let plan = optimize(lowered, &catalog);
                let plan_ms = started.elapsed().as_millis();
                let plan_bytes = peak_since(base);
                let base_run = reset();
                let started = Instant::now();
                let rows = execute(&plan, &snap, &Params::new()).await.unwrap();
                let run_ms = started.elapsed().as_millis();
                let run_bytes = peak_since(base_run);
                assert_eq!(rows.len(), 1);
                drop(plan);
                drop(parsed);
                Some(Measure {
                    steps,
                    plan_bytes,
                    run_bytes,
                    plan_ms,
                    run_ms,
                })
            })
        })
        .unwrap()
        .join()
        .expect("statement thread panicked")
}

#[test]
#[ignore = "prints a measurement table; run by hand"]
fn report_planning_memory() {
    let steps =
        std::env::var("NAMIDB_PLAN_PROFILE_STEPS").unwrap_or_else(|_| "500,1000,1500,2000".into());
    println!("steps\tplan_peak_bytes\tbytes_per_step\trun_peak_bytes\tplan_ms\trun_ms");
    for n in steps.split(',').map(|s| s.trim().parse::<usize>().unwrap()) {
        match measure(n) {
            Some(m) => println!(
                "{}\t{}\t{}\t{}\t{}\t{}",
                m.steps,
                m.plan_bytes,
                m.plan_bytes / m.steps,
                m.run_bytes,
                m.plan_ms,
                m.run_ms
            ),
            None => println!("{n}\trefused"),
        }
    }
}

#[test]
fn planning_and_running_a_long_pattern_grow_linearly() {
    // Doubling the steps doubles the memory (the pairwise form quadrupled
    // it: 10.3 MB and 39.7 MB to plan 500 and 1,000 steps, 20.8 MB and
    // 82.2 MB to run them on an empty store, in a debug build).
    let small = measure(500).expect("plans");
    let large = measure(1000).expect("plans");
    let plan = large.plan_bytes as f64 / small.plan_bytes as f64;
    let run = large.run_bytes as f64 / small.run_bytes.max(1) as f64;
    assert!(plan < 2.6, "planning grew {plan:.2}x: {small:?} {large:?}");
    assert!(run < 2.6, "running grew {run:.2}x: {small:?} {large:?}");
    // And the cost per step stays far below the planning bound's estimate.
    assert!(
        (large.plan_bytes / large.steps) as u64 * 2 < namidb_query::PLAN_BYTES_PER_STEP,
        "{large:?}"
    );
}
