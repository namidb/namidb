//! Every write-path row generator stops at the statement's deadline and
//! under its working-memory budget (3.7 audit).
//!
//! A write `UNWIND` once expanded 50 million rows for up to 92 s and 27 GB
//! under a 1.5 s limit. The write path's other generators are checked the
//! same way here, one test per generator: `UNWIND`, `FOREACH` (alone and
//! inside an `UNWIND`), the write cross product, `MERGE` over a large input
//! and `MERGE` multiplying its rows, `SET`, `REMOVE` and `DELETE` over a
//! large match, a filter over a large written input and a writing `CALL`
//! subquery. Each runs on a statement that would take far longer than its
//! limit, and must fail with the limit's error soon after it, leaving the
//! store unchanged.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::{Duration, Instant};

use namidb_core::id::{NamespaceId, NodeId};
use namidb_core::value::Value as CoreValue;
use namidb_query::{
    execute, execute_write_with_deadline, lower, optimize, parse, with_query_memory, ExecError,
    Params, QueryMemoryBudget, StatsCatalog,
};
use namidb_storage::{NamespacePaths, NodeWriteRecord, WriterSession};
use object_store::memory::InMemory;

const DEADLINE: Duration = Duration::from_millis(300);
/// How long after the deadline the statement may still run.
const GRACE: Duration = Duration::from_millis(1_500);
const MIB: usize = 1024 * 1024;

async fn seed(name: &str, nodes: i64) -> WriterSession {
    let mut writer = WriterSession::open(
        Arc::new(InMemory::new()),
        NamespacePaths::new("tenants", NamespaceId::new(name).unwrap()),
    )
    .await
    .unwrap();
    for i in 0..nodes {
        let mut p = BTreeMap::new();
        p.insert("i".into(), CoreValue::I64(i));
        writer
            .upsert_node(
                "N",
                NodeId::new(),
                &NodeWriteRecord {
                    properties: p,
                    schema_version: 1,
                    ..Default::default()
                },
            )
            .unwrap();
    }
    writer.commit_batch().await.unwrap();
    writer
}

async fn count(writer: &WriterSession, query: &str) -> i64 {
    let plan = lower(&parse(query).unwrap()).unwrap();
    let rows = execute(&plan, &writer.snapshot(), &Params::new())
        .await
        .unwrap();
    match rows[0].bindings.values().next() {
        Some(namidb_query::RuntimeValue::Integer(n)) => *n,
        other => panic!("{query}: {other:?}"),
    }
}

/// `query` on a fresh store of `nodes` `N` nodes must fail with a timeout
/// within the grace period of its deadline, and change nothing.
async fn stops_at_the_deadline(name: &str, nodes: i64, query: &str) {
    let mut writer = seed(name, nodes).await;
    let plan = optimize(
        lower(&parse(query).unwrap()).unwrap(),
        &StatsCatalog::empty(),
    );
    let start = Instant::now();
    let result =
        execute_write_with_deadline(&plan, &mut writer, &Params::new(), Some(start + DEADLINE))
            .await;
    let elapsed = start.elapsed();
    match result {
        Err(ExecError::Timeout) => {}
        other => panic!(
            "{query}: expected a timeout, got {:?}",
            other.map(|o| o.rows.len())
        ),
    }
    assert!(
        elapsed < DEADLINE + GRACE,
        "{query}: stopped {elapsed:?} after start, past {DEADLINE:?} + {GRACE:?}"
    );
    assert_eq!(
        count(&writer, "MATCH (n) RETURN count(n) AS c").await,
        nodes,
        "{query}"
    );
    assert_eq!(
        count(&writer, "MATCH ()-[r]->() RETURN count(r) AS c").await,
        0,
        "{query}"
    );
}

/// `query` under a 64 MiB working-memory budget must fail with the memory
/// limit (a generous deadline only guards the test), and change nothing.
async fn stops_at_the_memory_budget(name: &str, nodes: i64, query: &str) {
    let mut writer = seed(name, nodes).await;
    let plan = optimize(
        lower(&parse(query).unwrap()).unwrap(),
        &StatsCatalog::empty(),
    );
    let start = Instant::now();
    let budget = Arc::new(QueryMemoryBudget::new(64 * MIB));
    let result = with_query_memory(
        Some(budget),
        execute_write_with_deadline(
            &plan,
            &mut writer,
            &Params::new(),
            Some(start + Duration::from_secs(60)),
        ),
    )
    .await;
    match result {
        Err(ExecError::MemoryLimit(_)) => {}
        other => panic!(
            "{query}: expected the memory limit, got {:?} after {:?}",
            other.map(|o| o.rows.len()),
            start.elapsed()
        ),
    }
    assert_eq!(
        count(&writer, "MATCH (n) RETURN count(n) AS c").await,
        nodes,
        "{query}"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn unwind_create_stops_at_the_deadline() {
    stops_at_the_deadline(
        "wgen-unwind",
        0,
        "UNWIND range(1, 20000000) AS i CREATE (:X {i: i})",
    )
    .await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn foreach_stops_at_the_deadline() {
    stops_at_the_deadline(
        "wgen-foreach",
        0,
        "FOREACH (i IN range(1, 20000000) | CREATE (:X {i: i}))",
    )
    .await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn foreach_inside_unwind_stops_at_the_deadline() {
    stops_at_the_deadline(
        "wgen-unwind-foreach",
        0,
        "UNWIND range(1, 20000) AS i FOREACH (j IN range(1, 1000) | CREATE (:X {i: j}))",
    )
    .await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn write_cross_product_stops_at_the_deadline() {
    stops_at_the_deadline(
        "wgen-cross",
        3_000,
        "MATCH (a:N), (b:N) CREATE (a)-[:T]->(b)",
    )
    .await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn merge_over_a_large_input_stops_at_the_deadline() {
    stops_at_the_deadline(
        "wgen-merge",
        0,
        "UNWIND range(1, 20000000) AS i MERGE (:X {i: i})",
    )
    .await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn set_over_a_large_match_stops_at_the_deadline() {
    stops_at_the_deadline(
        "wgen-set",
        3_000,
        "MATCH (a:N), (b:N) WITH a, b SET a.v = b.i",
    )
    .await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn remove_over_a_large_match_stops_at_the_deadline() {
    stops_at_the_deadline(
        "wgen-remove",
        3_000,
        "MATCH (a:N), (b:N) WITH a, b REMOVE a.i",
    )
    .await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn merge_relationships_over_a_large_match_stops_at_the_deadline() {
    stops_at_the_deadline(
        "wgen-merge-rel",
        3_000,
        "MATCH (a:N), (b:N) WITH a, b WHERE a.i < b.i MERGE (a)-[:M]->(b)",
    )
    .await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn writing_call_subquery_stops_at_the_deadline() {
    stops_at_the_deadline(
        "wgen-call",
        0,
        "UNWIND range(1, 20000000) AS i CALL { WITH i CREATE (:X {i: i}) }",
    )
    .await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn filter_and_projection_over_a_written_input_stop_at_the_deadline() {
    stops_at_the_deadline(
        "wgen-filter",
        0,
        "CREATE (z:Z) WITH z UNWIND range(1, 5000) AS i UNWIND range(1, 5000) AS j \
         WITH i, j WHERE i <> j RETURN count(*) AS c",
    )
    .await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn delete_over_a_large_match_stops_at_the_deadline() {
    // Every `b` repeats 6,000 times: the batched delete dedups the targets,
    // so the time goes into the rows.
    stops_at_the_deadline(
        "wgen-delete",
        6_000,
        "MATCH (a:N), (b:N) WITH a, b ORDER BY a.i, b.i DETACH DELETE b",
    )
    .await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn unwind_stops_at_the_memory_budget() {
    stops_at_the_memory_budget(
        "wgen-mem-unwind",
        0,
        "UNWIND range(1, 4000) AS i UNWIND range(1, 4000) AS j CREATE (:X {i: i, j: j})",
    )
    .await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn foreach_list_stops_at_the_memory_budget() {
    stops_at_the_memory_budget(
        "wgen-mem-foreach",
        0,
        "FOREACH (i IN range(1, 50000000) | CREATE (:X {i: i}))",
    )
    .await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn write_cross_product_stops_at_the_memory_budget() {
    stops_at_the_memory_budget(
        "wgen-mem-cross",
        3_000,
        "MATCH (a:N), (b:N) CREATE (a)-[:T]->(b)",
    )
    .await;
}

/// MERGE matching every `N` for each input row multiplies its rows; they are
/// metered as they accumulate (they were not: 3.6 GB under a 256 MiB budget
/// until the write timeout).
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn merge_multiplying_its_rows_stops_at_the_memory_budget() {
    stops_at_the_memory_budget(
        "wgen-mem-merge",
        2_000,
        "UNWIND range(1, 6000) AS i MERGE (n:N) RETURN count(*) AS c",
    )
    .await;
}
