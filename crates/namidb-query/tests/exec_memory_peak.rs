//! Measured heap against the working-memory budget (issue #203).
//!
//! This binary installs a counting global allocator, so it holds a single
//! test: the allocation counters are process-wide and parallel tests would
//! pollute them. It checks the two properties the budget relies on:
//!
//! 1. the estimate is conservative: for a query that fits, the budget's peak
//!    charge is at least the heap the query really allocated at its peak;
//! 2. the bound holds: when the #203 reproduction is stopped by a budget,
//!    the real heap never grew much past that budget, on the flat and on
//!    the factorised executor (`NAMIDB_FACTORIZE=1`).

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use namidb_core::id::NamespaceId;
use namidb_storage::{NamespacePaths, WriterSession};
use object_store::memory::InMemory;

use namidb_query::{
    execute_factor_path, execute_with_limits, lower, parse, with_query_memory, ExecError, Params,
    QueryMemoryBudget,
};

struct Counting;

static CURRENT: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);

// SAFETY: delegates every call to the system allocator unchanged and only
// updates two atomic counters on the side.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let ptr = System.alloc(layout);
        if !ptr.is_null() {
            let now = CURRENT.fetch_add(layout.size(), Ordering::Relaxed) + layout.size();
            PEAK.fetch_max(now, Ordering::Relaxed);
        }
        ptr
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        System.dealloc(ptr, layout);
        CURRENT.fetch_sub(layout.size(), Ordering::Relaxed);
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let new = System.realloc(ptr, layout, new_size);
        if !new.is_null() {
            if new_size >= layout.size() {
                let grow = new_size - layout.size();
                let now = CURRENT.fetch_add(grow, Ordering::Relaxed) + grow;
                PEAK.fetch_max(now, Ordering::Relaxed);
            } else {
                CURRENT.fetch_sub(layout.size() - new_size, Ordering::Relaxed);
            }
        }
        new
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

const MIB: usize = 1024 * 1024;

/// Run `cypher` under `budget` and return (result, heap growth at peak).
/// `factor` runs the factorised executor (`NAMIDB_FACTORIZE=1`) directly
/// instead of the default flat one.
async fn measured(
    writer: &WriterSession,
    cypher: &str,
    budget: Arc<QueryMemoryBudget>,
    factor: bool,
) -> (Result<usize, ExecError>, usize) {
    let snap = writer.snapshot();
    let plan = lower(&parse(cypher).unwrap()).unwrap();
    let params = Params::new();
    let baseline = CURRENT.load(Ordering::Relaxed);
    PEAK.store(baseline, Ordering::Relaxed);
    let result = if factor {
        with_query_memory(Some(budget), execute_factor_path(&plan, &snap, &params)).await
    } else {
        with_query_memory(
            Some(budget),
            execute_with_limits(&plan, &snap, &params, None, None),
        )
        .await
    }
    .map(|rows| rows.len());
    let grown = PEAK.load(Ordering::Relaxed).saturating_sub(baseline);
    (result, grown)
}

#[tokio::test(flavor = "current_thread")]
async fn budget_estimate_is_conservative_and_bounds_the_real_heap() {
    let paths = NamespacePaths::new("tenants", NamespaceId::new("mem-peak").unwrap());
    let writer = WriterSession::open(Arc::new(InMemory::new()), paths)
        .await
        .unwrap();
    let cypher = |n: usize| format!("UNWIND range(1, {n}) AS i RETURN i, toString(i) AS s");

    // 1. Conservative: a 100k-row result under an ample budget. glibc adds
    //    its own per-block overhead on top of the requested sizes counted
    //    here, which the estimate also covers.
    let budget = Arc::new(QueryMemoryBudget::new(1024 * MIB));
    let (rows, real_peak) = measured(&writer, &cypher(100_000), Arc::clone(&budget), false).await;
    assert_eq!(rows.unwrap(), 100_000);
    let estimated_peak = budget.peak_bytes();
    eprintln!("100k rows: estimated peak {estimated_peak} B, real heap peak {real_peak} B");
    assert!(
        estimated_peak >= real_peak,
        "estimate {estimated_peak} below the real peak {real_peak}"
    );
    // ... but not absurdly so, or ordinary queries would be refused.
    assert!(
        estimated_peak <= real_peak.saturating_mul(3),
        "estimate {estimated_peak} more than 3x the real peak {real_peak}"
    );
    drop(budget);

    // 2. Bounded: the #203 reproduction (600k rows) under 64 MiB stops
    //    while the real heap is still close to the budget. Without the
    //    budget this query allocates several hundred MiB.
    let limit = 64 * MIB;
    let budget = Arc::new(QueryMemoryBudget::new(limit));
    let (rows, real_peak) = measured(&writer, &cypher(600_000), budget, false).await;
    assert!(matches!(rows, Err(ExecError::MemoryLimit(_))), "{rows:?}");
    eprintln!("600k rows under {limit} B: stopped, real heap peak {real_peak} B");
    assert!(
        real_peak <= limit + limit / 4,
        "real heap peaked at {real_peak} bytes under a {limit}-byte budget"
    );

    // 3. The same bound on the factorised executor, for the repro and for
    //    a nested UNWIND whose rows only an aggregate consumes (unmetered,
    //    these reached ~515 MiB and ~760 MiB of real heap).
    // (The nested UNWIND runs on the 3.5.4 copying path: the 3.6 row
    // pipeline folds it into the count without materialising its rows.)
    namidb_query::exec::pipeline::set_row_pipeline_for_tests(Some(false));
    for cypher in [
        cypher(600_000),
        "UNWIND range(1, 1000) AS i UNWIND range(1, 900) AS j RETURN count(*) AS n".to_string(),
    ] {
        let budget = Arc::new(QueryMemoryBudget::new(limit));
        let (rows, real_peak) = measured(&writer, &cypher, budget, true).await;
        assert!(
            matches!(rows, Err(ExecError::MemoryLimit(_))),
            "{cypher}: {rows:?}"
        );
        eprintln!("factorised `{cypher}` under {limit} B: stopped, real heap peak {real_peak} B");
        assert!(
            real_peak <= limit + limit / 4,
            "factorised `{cypher}`: real heap peaked at {real_peak} bytes under a {limit}-byte budget"
        );
    }

    namidb_query::exec::pipeline::set_row_pipeline_for_tests(None);

    // 3. (3.6) The row pipeline answers the nested count with a small real
    //    heap instead of stopping at the budget.
    let budget = Arc::new(QueryMemoryBudget::new(limit));
    let (rows, real_peak) = measured(
        &writer,
        "UNWIND range(1, 1000) AS i UNWIND range(1, 900) AS j RETURN count(*) AS n",
        budget,
        true,
    )
    .await;
    assert_eq!(rows.unwrap(), 1);
    eprintln!("fused nested count: real heap peak {real_peak} B");
    assert!(
        real_peak < 4 * MIB,
        "fused nested count peaked at {real_peak} B"
    );

    // 4. ... and its estimate stays conservative for a query that fits.
    let budget = Arc::new(QueryMemoryBudget::new(1024 * MIB));
    let (rows, real_peak) = measured(&writer, &cypher(100_000), Arc::clone(&budget), true).await;
    assert_eq!(rows.unwrap(), 100_000);
    let estimated_peak = budget.peak_bytes();
    eprintln!(
        "factorised 100k rows: estimated peak {estimated_peak} B, real heap peak {real_peak} B"
    );
    assert!(
        estimated_peak >= real_peak,
        "factorised estimate {estimated_peak} below the real peak {real_peak}"
    );
    assert!(
        estimated_peak <= real_peak.saturating_mul(3),
        "factorised estimate {estimated_peak} more than 3x the real peak {real_peak}"
    );

    // 5. (3.8 Q2) Rows that share node values: 3,600 rows over 60 nodes
    //    carrying 1,024-float lists. Each node is charged once (to the
    //    statement's node ledger), and the estimate still covers the real
    //    heap; charged to every holder (the 3.7 rule) it was far above it.
    let paths = NamespacePaths::new("tenants", NamespaceId::new("mem-peak-nodes").unwrap());
    let mut nodes = WriterSession::open(Arc::new(InMemory::new()), paths)
        .await
        .unwrap();
    for i in 0..60i64 {
        nodes
            .upsert_node(
                "E",
                namidb_core::id::NodeId::new(),
                &namidb_storage::NodeWriteRecord {
                    properties: std::collections::BTreeMap::from([
                        ("i".to_string(), namidb_core::value::Value::I64(i)),
                        (
                            "emb".to_string(),
                            namidb_core::value::Value::List(
                                (0..1024)
                                    .map(|x| namidb_core::value::Value::F64((x + i) as f64))
                                    .collect(),
                            ),
                        ),
                    ]),
                    schema_version: 1,
                    ..Default::default()
                },
            )
            .unwrap();
    }
    nodes.commit_batch().await.unwrap();
    let shared = "MATCH (a:E), (b:E) RETURN a, b";
    let budget = Arc::new(QueryMemoryBudget::new(1024 * MIB));
    let (rows, real_peak) = measured(&nodes, shared, Arc::clone(&budget), false).await;
    assert_eq!(rows.unwrap(), 3600);
    let estimated_peak = budget.peak_bytes();
    namidb_query::exec::memory::set_node_charge_once_for_tests(Some(false));
    let holder = Arc::new(QueryMemoryBudget::new(usize::MAX));
    let (rows, _) = measured(&nodes, shared, Arc::clone(&holder), false).await;
    namidb_query::exec::memory::set_node_charge_once_for_tests(None);
    assert_eq!(rows.unwrap(), 3600);
    let holder_peak = holder.peak_bytes();
    eprintln!(
        "3,600 rows sharing 60 nodes: estimated peak {estimated_peak} B (per holder \
         {holder_peak} B), real heap peak {real_peak} B"
    );
    assert!(
        estimated_peak >= real_peak,
        "estimate {estimated_peak} below the real peak {real_peak}"
    );
    assert!(
        estimated_peak <= real_peak.saturating_mul(3),
        "estimate {estimated_peak} more than 3x the real peak {real_peak}"
    );
    assert!(
        holder_peak > 10 * estimated_peak,
        "{holder_peak} vs {estimated_peak}"
    );
}
