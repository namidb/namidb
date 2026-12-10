//! Per-query working-memory budget (issue #203).
//!
//! A query scoped with a `QueryMemoryBudget` must stop with
//! `ExecError::MemoryLimit` as soon as its estimated working set (result
//! rows, `collect()` lists, sort and DISTINCT state, cross products) would
//! exceed the budget, while queries that fit return exactly what they
//! return without a budget. The row cap keeps working alongside it.

use std::collections::BTreeMap;
use std::sync::Arc;

use namidb_core::id::{NamespaceId, NodeId};
use namidb_core::value::Value as CoreValue;
use namidb_storage::{EdgeWriteRecord, NamespacePaths, NodeWriteRecord, WriterSession};
use object_store::memory::InMemory;

use namidb_query::{
    execute, execute_factor_path, execute_flat_path, execute_with_limits, lower, parse,
    with_query_memory, ExecError, Params, QueryMemoryBudget, QueryMemoryPool, QueryMemoryScope,
    Row,
};

const MIB: usize = 1024 * 1024;

async fn seed(name: &str, people: usize) -> WriterSession {
    let paths = NamespacePaths::new("tenants", NamespaceId::new(name).unwrap());
    let mut writer = WriterSession::open(Arc::new(InMemory::new()), paths)
        .await
        .unwrap();
    for i in 0..people {
        let mut p = BTreeMap::new();
        p.insert("name".into(), CoreValue::Str(format!("person-{i}")));
        writer
            .upsert_node(
                "Person",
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

async fn run(
    writer: &WriterSession,
    cypher: &str,
    budget: Option<Arc<QueryMemoryBudget>>,
    row_cap: Option<usize>,
) -> Result<Vec<Row>, ExecError> {
    let snap = writer.snapshot();
    let plan = lower(&parse(cypher).unwrap()).unwrap();
    with_query_memory(
        budget,
        execute_with_limits(&plan, &snap, &Params::new(), None, row_cap),
    )
    .await
}

/// [`run`] on the factorised executor (`NAMIDB_FACTORIZE=1`), called
/// directly so parallel tests do not race on the environment.
async fn run_factor(
    writer: &WriterSession,
    cypher: &str,
    budget: Option<Arc<QueryMemoryBudget>>,
) -> Result<Vec<Row>, ExecError> {
    let snap = writer.snapshot();
    let plan = lower(&parse(cypher).unwrap()).unwrap();
    with_query_memory(budget, execute_factor_path(&plan, &snap, &Params::new())).await
}

fn expect_query_scope(err: ExecError, limit: usize) {
    match err {
        ExecError::MemoryLimit(exceeded) => {
            assert_eq!(exceeded.scope, QueryMemoryScope::Query);
            assert_eq!(exceeded.limit_bytes, limit);
            assert!(exceeded.required_bytes > limit);
            assert!(!exceeded.is_transient());
        }
        other => panic!("expected MemoryLimit, got {other:?}"),
    }
}

/// The reproduction from #203: a 600k-row UNWIND that OOM-killed a 384 MiB
/// container. Under a 64 MiB budget it must fail fast, typed, and without
/// the budget ever being charged far past its limit (the growth meters stop
/// it mid-flight rather than after the operator finished).
#[tokio::test]
async fn six_hundred_thousand_row_unwind_fails_under_a_small_budget() {
    let writer = seed("mem-repro", 0).await;
    let limit = 64 * MIB;
    let budget = Arc::new(QueryMemoryBudget::new(limit));
    let err = run(
        &writer,
        "UNWIND range(1, 600000) AS i RETURN i, toString(i) AS s",
        Some(Arc::clone(&budget)),
        // The default row cap (1M) is in force too and does not fire.
        Some(1_000_000),
    )
    .await
    .unwrap_err();
    expect_query_scope(err, limit);
    // Never charged past the limit: refusals are not kept.
    assert!(budget.peak_bytes() <= limit, "peak {}", budget.peak_bytes());
    assert!(err_message_names_the_knob(&budget));
}

fn err_message_names_the_knob(budget: &QueryMemoryBudget) -> bool {
    // The Display text is what HTTP and Bolt clients read.
    let text = ExecError::MemoryLimit(namidb_query::QueryMemoryExceeded {
        scope: QueryMemoryScope::Query,
        required_bytes: budget.limit_bytes() + 1,
        limit_bytes: budget.limit_bytes(),
        operator: None,
        rows: None,
    })
    .to_string();
    text.contains("working-memory budget") && text.contains("NAMIDB_QUERY_MEMORY_MAX_BYTES")
}

#[tokio::test]
async fn queries_that_fit_return_the_same_rows() {
    let writer = seed("mem-fits", 50).await;
    let cypher = "UNWIND range(1, 5000) AS i RETURN i, toString(i) AS s ORDER BY i DESC";
    let snap = writer.snapshot();
    let plan = lower(&parse(cypher).unwrap()).unwrap();
    let unbudgeted = execute(&plan, &snap, &Params::new()).await.unwrap();
    let budget = Arc::new(QueryMemoryBudget::new(64 * MIB));
    let budgeted = run(&writer, cypher, Some(Arc::clone(&budget)), None)
        .await
        .unwrap();
    assert_eq!(budgeted, unbudgeted);
    assert_eq!(budgeted.len(), 5000);
    // Only the root result stays charged once the query is done, and it
    // was accounted at a realistic size (5000 narrow rows ~ 3-6 MiB).
    let charged = budget.used_bytes();
    assert!(charged >= 5000 * 650, "charged {charged}");
    assert!(charged < 16 * MIB, "charged {charged}");
    assert!(budget.peak_bytes() >= charged);

    let rows = run(
        &writer,
        "MATCH (p:Person) WHERE p.name STARTS WITH 'person-1' RETURN p.name AS name",
        Some(Arc::new(QueryMemoryBudget::new(64 * MIB))),
        None,
    )
    .await
    .unwrap();
    assert_eq!(rows.len(), 11); // person-1, person-10 .. person-19
}

#[tokio::test]
async fn row_cap_still_fires_first_when_it_is_lower() {
    let writer = seed("mem-rowcap", 0).await;
    let err = run(
        &writer,
        "UNWIND range(1, 900) AS a UNWIND range(1, 900) AS b RETURN a, b",
        Some(Arc::new(QueryMemoryBudget::new(1024 * MIB))),
        Some(1000),
    )
    .await
    .unwrap_err();
    assert!(matches!(err, ExecError::RowCap(1000)), "{err:?}");
}

/// A single row can be arbitrarily wide: `collect()` folds every input row
/// into one list, which a row cap cannot see at all.
#[tokio::test]
async fn collect_into_one_huge_list_is_bounded() {
    let writer = seed("mem-collect", 0).await;
    let limit = 32 * MIB;
    let err = run(
        &writer,
        "UNWIND range(1, 50000) AS i WITH i \
         RETURN collect(toString(i) + '-padding-padding-padding-padding') AS xs",
        Some(Arc::new(QueryMemoryBudget::new(limit))),
        Some(1_000_000),
    )
    .await
    .unwrap_err();
    expect_query_scope(err, limit);
}

#[tokio::test]
async fn sort_and_distinct_state_is_bounded() {
    let writer = seed("mem-sort", 0).await;
    let limit = 48 * MIB;
    for cypher in [
        "UNWIND range(1, 120000) AS i RETURN i, toString(i) AS s ORDER BY s",
        "UNWIND range(1, 120000) AS i RETURN DISTINCT toString(i) AS s",
    ] {
        let err = run(
            &writer,
            cypher,
            Some(Arc::new(QueryMemoryBudget::new(limit))),
            None,
        )
        .await
        .unwrap_err();
        expect_query_scope(err, limit);
    }
}

/// A cross product is refused from its estimated size before it allocates.
#[tokio::test]
async fn cross_product_is_refused_before_it_materialises() {
    let writer = seed("mem-cross", 1500).await;
    let limit = 32 * MIB;
    let budget = Arc::new(QueryMemoryBudget::new(limit));
    let err = run(
        &writer,
        "MATCH (a:Person), (b:Person) RETURN a.name, b.name",
        Some(Arc::clone(&budget)),
        Some(10_000_000),
    )
    .await
    .unwrap_err();
    expect_query_scope(err, limit);
}

/// Several queries that each fit their own budget cannot add up past the
/// shared pool: the one that finds it full gets the transient scope.
#[tokio::test]
async fn shared_pool_is_enforced_across_queries() {
    let writer = seed("mem-pool", 0).await;
    let pool = Arc::new(QueryMemoryPool::new(40 * MIB));
    // Something else holds most of the pool for the duration.
    let holder = QueryMemoryBudget::new(usize::MAX).with_pool(Arc::clone(&pool));
    holder.charge(36 * MIB).unwrap();

    let budget = Arc::new(QueryMemoryBudget::new(64 * MIB).with_pool(Arc::clone(&pool)));
    let err = run(
        &writer,
        "UNWIND range(1, 100000) AS i RETURN i, toString(i) AS s",
        Some(budget),
        None,
    )
    .await
    .unwrap_err();
    match err {
        ExecError::MemoryLimit(exceeded) => {
            assert_eq!(exceeded.scope, QueryMemoryScope::Shared);
            assert!(exceeded.is_transient());
            assert_eq!(exceeded.limit_bytes, 40 * MIB);
        }
        other => panic!("expected a shared-pool MemoryLimit, got {other:?}"),
    }
    // The failed query returned everything it had reserved.
    assert_eq!(pool.reserved_bytes(), 36 * MIB);
    drop(holder);
    assert_eq!(pool.reserved_bytes(), 0);

    // With the pool free again the same query fits.
    let budget = Arc::new(QueryMemoryBudget::new(64 * MIB).with_pool(Arc::clone(&pool)));
    let rows = run(
        &writer,
        "UNWIND range(1, 10000) AS i RETURN i, toString(i) AS s",
        Some(Arc::clone(&budget)),
        None,
    )
    .await
    .unwrap();
    assert_eq!(rows.len(), 10_000);
    assert!(pool.reserved_bytes() > 0);
    drop(budget);
    assert_eq!(pool.reserved_bytes(), 0);
}

/// A correlated subquery evaluated once per outer row must not accumulate
/// every evaluation's output in the account. Over a complete graph of 200
/// people, each `EXISTS` evaluation materialises ~199 expanded rows; kept
/// charged across all 200 outer rows that would be ~40k rows, well past a
/// 16 MiB budget, while any single evaluation fits easily.
#[tokio::test]
async fn per_row_subqueries_do_not_accumulate() {
    let writer = seed_complete_graph("mem-correlated").await;
    let cypher = "MATCH (a:Person) WHERE EXISTS { MATCH (a)-[:KNOWS]->(b:Person) } \
                  RETURN count(a) AS n";
    // Sanity: the budget would be blown if every evaluation stayed charged.
    let one = run(
        &writer,
        "MATCH (a:Person {name: 'person-0'})-[:KNOWS]->(b:Person) RETURN a, b",
        None,
        None,
    )
    .await
    .unwrap();
    let one_evaluation = namidb_query::exec::memory::estimate_row_vec_bytes(&one);
    let limit = 16 * MIB;
    assert!(
        one_evaluation * 200 > limit,
        "one evaluation is {one_evaluation} bytes"
    );

    let budget = Arc::new(QueryMemoryBudget::new(limit));
    let rows = run(&writer, cypher, Some(Arc::clone(&budget)), None)
        .await
        .unwrap();
    assert_eq!(
        rows[0].get("n"),
        Some(&namidb_query::RuntimeValue::Integer(200))
    );
    assert!(budget.used_bytes() < MIB, "used {}", budget.used_bytes());
}

/// The same on the factorised executor, whose SemiApply and PatternList
/// arms run their subqueries once per outer row too: a query that fits
/// must not be refused because every evaluation stayed charged.
#[tokio::test]
async fn factorised_per_row_subqueries_do_not_accumulate() {
    let writer = seed_complete_graph("mem-correlated-factor").await;
    let limit = 16 * MIB;
    for (cypher, check) in [
        (
            "MATCH (a:Person) WHERE EXISTS { MATCH (a)-[:KNOWS]->(b:Person) } \
             RETURN count(a) AS n",
            200i64,
        ),
        (
            "MATCH (a:Person) RETURN a.name AS name, \
             [(a)-[:KNOWS]->(b:Person) | b.name] AS names",
            199,
        ),
    ] {
        let snap = writer.snapshot();
        let plan = lower(&parse(cypher).unwrap()).unwrap();
        let unbudgeted = execute_flat_path(&plan, &snap, &Params::new())
            .await
            .unwrap();
        let budget = Arc::new(QueryMemoryBudget::new(limit));
        let rows = run_factor(&writer, cypher, Some(Arc::clone(&budget)))
            .await
            .unwrap_or_else(|e| panic!("{cypher}: {e}"));
        assert_eq!(rows.len(), unbudgeted.len(), "{cypher}");
        let got = match (rows[0].get("n"), rows[0].get("names")) {
            (Some(namidb_query::RuntimeValue::Integer(n)), _) => *n,
            (_, Some(namidb_query::RuntimeValue::List(names))) => names.len() as i64,
            other => panic!("{cypher}: unexpected {other:?}"),
        };
        assert_eq!(got, check, "{cypher}");
        assert!(
            budget.peak_bytes() < limit / 2,
            "{cypher}: peak {}",
            budget.peak_bytes()
        );
    }
}

/// 200 people with a 256-byte bio, each KNOWS every other one.
async fn seed_complete_graph(name: &str) -> WriterSession {
    let paths = NamespacePaths::new("tenants", NamespaceId::new(name).unwrap());
    let mut writer = WriterSession::open(Arc::new(InMemory::new()), paths)
        .await
        .unwrap();
    let ids: Vec<NodeId> = (0..200).map(|_| NodeId::new()).collect();
    for (i, id) in ids.iter().enumerate() {
        let mut p = BTreeMap::new();
        p.insert("name".into(), CoreValue::Str(format!("person-{i}")));
        p.insert("bio".into(), CoreValue::Str("x".repeat(256)));
        writer
            .upsert_node(
                "Person",
                *id,
                &NodeWriteRecord {
                    properties: p,
                    schema_version: 1,
                    ..Default::default()
                },
            )
            .unwrap();
    }
    for a in &ids {
        for b in &ids {
            if a != b {
                writer
                    .upsert_edge("KNOWS", *a, *b, &EdgeWriteRecord::default())
                    .unwrap();
            }
        }
    }
    writer.commit_batch().await.unwrap();
    writer
}

#[tokio::test]
async fn range_is_checked_before_it_allocates() {
    let writer = seed("mem-range", 0).await;
    let limit = 8 * MIB;
    let err = run(
        &writer,
        "RETURN size(range(1, 5000000)) AS n",
        Some(Arc::new(QueryMemoryBudget::new(limit))),
        None,
    )
    .await
    .unwrap_err();
    expect_query_scope(err, limit);
}

/// The factorised executor (`NAMIDB_FACTORIZE=1`) is metered like the flat
/// one: the #203 reproduction, a nested UNWIND that only an aggregate sees,
/// and a cross product all stop under the budget, and a query that fits
/// returns the flat path's rows.
#[tokio::test]
async fn factorised_path_is_bounded_like_the_flat_path() {
    let writer = seed("mem-factor", 1500).await;
    let limit = 64 * MIB;
    for cypher in [
        "UNWIND range(1, 600000) AS i RETURN i, toString(i) AS s",
        "MATCH (a:Person), (b:Person) RETURN a.name, b.name",
        "UNWIND range(1, 120000) AS i RETURN i, toString(i) AS s ORDER BY s",
    ] {
        let budget = Arc::new(QueryMemoryBudget::new(limit));
        let err = run_factor(&writer, cypher, Some(Arc::clone(&budget)))
            .await
            .expect_err(cypher);
        expect_query_scope(err, limit);
        assert!(
            budget.peak_bytes() <= limit,
            "{cypher}: peak {}",
            budget.peak_bytes()
        );
    }
    // A nested UNWIND that only a count sees: the 3.5.4 copying path
    // materialises its 900k rows and stops under the budget; the 3.6 row
    // pipeline folds the inner UNWIND straight into the count and answers.
    let cypher = "UNWIND range(1, 1000) AS i UNWIND range(1, 900) AS j RETURN count(*) AS n";
    namidb_query::exec::pipeline::set_row_pipeline_for_tests(Some(false));
    let budget = Arc::new(QueryMemoryBudget::new(limit));
    let legacy = run_factor(&writer, cypher, Some(Arc::clone(&budget))).await;
    namidb_query::exec::pipeline::set_row_pipeline_for_tests(None);
    expect_query_scope(legacy.expect_err(cypher), limit);
    assert!(budget.peak_bytes() <= limit);
    let budget = Arc::new(QueryMemoryBudget::new(limit));
    let rows = run_factor(&writer, cypher, Some(Arc::clone(&budget)))
        .await
        .unwrap();
    assert_eq!(
        rows[0].get("n"),
        Some(&namidb_query::RuntimeValue::Integer(900_000))
    );
    assert!(budget.peak_bytes() < MIB, "peak {}", budget.peak_bytes());
    // Same for a collect() over the nested UNWIND: 3.5.4 materialises the
    // 900k rows first; the 3.6 fold keeps only the collected values (900k
    // integers, well under the budget).
    let cypher = "UNWIND range(1, 1000) AS i UNWIND range(1, 900) AS j RETURN collect(j)[0] AS n";
    namidb_query::exec::pipeline::set_row_pipeline_for_tests(Some(false));
    let budget = Arc::new(QueryMemoryBudget::new(limit));
    let legacy = run_factor(&writer, cypher, Some(Arc::clone(&budget))).await;
    namidb_query::exec::pipeline::set_row_pipeline_for_tests(None);
    expect_query_scope(legacy.expect_err(cypher), limit);
    let budget = Arc::new(QueryMemoryBudget::new(limit));
    let rows = run_factor(&writer, cypher, Some(Arc::clone(&budget)))
        .await
        .unwrap();
    assert_eq!(
        rows[0].get("n"),
        Some(&namidb_query::RuntimeValue::Integer(1))
    );
    assert!(budget.peak_bytes() <= limit);

    let cypher = "MATCH (p:Person) WHERE p.name STARTS WITH 'person-1' \
                  UNWIND range(1, 10) AS i RETURN p.name AS name, i ORDER BY name, i";
    let snap = writer.snapshot();
    let plan = lower(&parse(cypher).unwrap()).unwrap();
    let flat = execute_flat_path(&plan, &snap, &Params::new())
        .await
        .unwrap();
    let budget = Arc::new(QueryMemoryBudget::new(limit));
    let factor = run_factor(&writer, cypher, Some(Arc::clone(&budget)))
        .await
        .unwrap();
    assert_eq!(factor, flat);
    assert_eq!(factor.len(), 611 * 10);
    // Only the root result stays charged, at a realistic size.
    let charged = budget.used_bytes();
    assert!(charged >= namidb_query::exec::memory::estimate_row_vec_bytes(&factor) / 2);
    assert!(charged < 32 * MIB, "charged {charged}");
}

/// A k=1 vector search with no index scans the label exactly, and must stay
/// bounded by k, not by the label: here the label's rows (text plus a
/// 64-dimension embedding stored as a bare numeric list, rewritten after a
/// flush so two versions of every node overlap) are several times the
/// budget. Up to 3.4.1 the scan kept every candidate, and the streaming scan
/// that replaced it was still charged for every row it had read, so a
/// large label failed with a 413 although the search keeps one row.
#[tokio::test]
async fn flat_k1_vector_search_is_bounded_by_k_not_by_the_label() {
    const DIM: usize = 64;
    const DOCS: usize = 3_000;
    let paths = NamespacePaths::new("tenants", NamespaceId::new("mem-flat-knn").unwrap());
    let mut writer = WriterSession::open(Arc::new(InMemory::new()), paths)
        .await
        .unwrap();
    let embedding = |i: usize| {
        CoreValue::List(
            (0..DIM)
                .map(|axis| {
                    let value = if axis == 0 {
                        i as f64 / DOCS as f64
                    } else {
                        ((i * 31 + axis * 7) % 101) as f64 / 101.0
                    };
                    CoreValue::F64(value + 0.01)
                })
                .collect(),
        )
    };
    let body = "lorem ipsum dolor sit amet ".repeat(80);
    let ids: Vec<NodeId> = (0..DOCS).map(|_| NodeId::new()).collect();
    for (i, id) in ids.iter().enumerate() {
        let mut p = BTreeMap::new();
        p.insert("title".into(), CoreValue::Str(format!("doc-{i}")));
        p.insert("body".into(), CoreValue::Str(body.clone()));
        writer
            .upsert_node(
                "Doc",
                *id,
                &NodeWriteRecord {
                    properties: p,
                    schema_version: 1,
                    ..Default::default()
                },
            )
            .unwrap();
    }
    writer.commit_batch().await.unwrap();
    writer.flush(Default::default()).await.unwrap();
    // The backfill: every node rewritten with its embedding.
    for (i, id) in ids.iter().enumerate() {
        let mut p = BTreeMap::new();
        p.insert("title".into(), CoreValue::Str(format!("doc-{i}")));
        p.insert("body".into(), CoreValue::Str(body.clone()));
        p.insert("embedding".into(), embedding(i));
        writer
            .upsert_node(
                "Doc",
                *id,
                &NodeWriteRecord {
                    properties: p,
                    schema_version: 1,
                    ..Default::default()
                },
            )
            .unwrap();
    }
    writer.commit_batch().await.unwrap();
    writer.flush(Default::default()).await.unwrap();

    let target = 1_234;
    let CoreValue::List(items) = embedding(target) else {
        unreachable!()
    };
    let query = items
        .iter()
        .map(|item| match item {
            CoreValue::F64(value) => *value as f32,
            _ => unreachable!(),
        })
        .collect::<Vec<f32>>();
    let mut params = Params::new();
    params.insert("q".into(), namidb_query::RuntimeValue::Vector(query));
    // The label is ~3000 x (2 KB of text + 64 numbers), twice over.
    let limit = 2 * MIB;
    let budget = Arc::new(QueryMemoryBudget::new(limit));
    let snap = writer.snapshot();
    let plan = lower(
        &parse(
            "CALL search.vector({label:'Doc', property:'embedding', query:$q, k:1}) \
             YIELD node, score RETURN node.title AS title, score",
        )
        .unwrap(),
    )
    .unwrap();
    let rows = with_query_memory(
        Some(Arc::clone(&budget)),
        execute_with_limits(&plan, &snap, &params, None, None),
    )
    .await
    .expect("a k=1 search fits a budget far below the label's size");
    assert_eq!(rows.len(), 1);
    assert_eq!(
        rows[0].get("title"),
        Some(&namidb_query::RuntimeValue::String(format!("doc-{target}")))
    );
    assert!(budget.peak_bytes() <= limit, "peak {}", budget.peak_bytes());
}

// ─── 3.8 Q2: node values are charged once, not once per holder ───

async fn seed_nodes(
    name: &str,
    label: &str,
    count: usize,
    props: impl Fn(usize) -> BTreeMap<String, CoreValue>,
) -> WriterSession {
    let paths = NamespacePaths::new("tenants", NamespaceId::new(name).unwrap());
    let mut writer = WriterSession::open(Arc::new(InMemory::new()), paths)
        .await
        .unwrap();
    for i in 0..count {
        writer
            .upsert_node(
                label,
                NodeId::new(),
                &NodeWriteRecord {
                    properties: props(i),
                    schema_version: 1,
                    ..Default::default()
                },
            )
            .unwrap();
    }
    writer.commit_batch().await.unwrap();
    writer
}

/// Run `cypher` under a fresh `limit`-byte budget with node values charged
/// once (`true`) or to every holder (`false`, the 3.7 rule), returning the
/// rows and the budget's peak.
async fn run_charging(
    writer: &WriterSession,
    cypher: &str,
    limit: usize,
    once: bool,
) -> (Result<Vec<Row>, ExecError>, usize) {
    namidb_query::exec::memory::set_node_charge_once_for_tests(Some(once));
    let budget = Arc::new(QueryMemoryBudget::new(limit));
    let rows = run(writer, cypher, Some(Arc::clone(&budget)), None).await;
    namidb_query::exec::memory::set_node_charge_once_for_tests(None);
    (rows, budget.peak_bytes())
}

fn count_of(rows: &[Row]) -> i64 {
    match rows[0].bindings.values().next() {
        Some(namidb_query::RuntimeValue::Integer(n)) => *n,
        other => panic!("not a count: {other:?}"),
    }
}

/// 10,000 rows holding one node with a 1 MiB property: 3.7 estimated
/// 10 GiB and refused the statement; charged once it needs a few MiB.
#[tokio::test(flavor = "current_thread")]
async fn rows_sharing_a_large_node_charge_it_once() {
    let writer = seed_nodes("q2-big", "Big", 1, |_| {
        BTreeMap::from([("s".to_string(), CoreValue::Str("x".repeat(MIB)))])
    })
    .await;
    let cypher = "MATCH (h:Big) UNWIND range(1, 10000) AS i \
                  WITH h, i ORDER BY i DESC RETURN count(h) AS c";
    let limit = 64 * MIB;
    let (rows, peak) = run_charging(&writer, cypher, limit, true).await;
    let rows = rows.unwrap();
    assert_eq!(count_of(&rows), 10_000);
    assert!(peak < 20 * MIB, "estimated peak {peak} B");
    let (legacy, _) = run_charging(&writer, cypher, limit, false).await;
    expect_query_scope(legacy.unwrap_err(), limit);
}

/// The cross product of 200 nodes carrying 1,024-float lists: 3.7 refused
/// it before materialising (2.9 GB estimated for 40,000 rows of two shared
/// nodes); charged once it fits a small budget.
#[tokio::test(flavor = "current_thread")]
async fn a_cross_product_of_shared_nodes_charges_each_node_once() {
    let writer = seed_nodes("q2-emb", "E", 200, |i| {
        BTreeMap::from([
            ("i".to_string(), CoreValue::I64(i as i64)),
            (
                "emb".to_string(),
                CoreValue::List(
                    (0..1024)
                        .map(|x| CoreValue::F64(x as f64 + i as f64))
                        .collect(),
                ),
            ),
        ])
    })
    .await;
    let cypher = "MATCH (a:E), (b:E) RETURN count(*) AS c";
    let limit = 256 * MIB;
    let (rows, peak) = run_charging(&writer, cypher, limit, true).await;
    assert_eq!(count_of(&rows.unwrap()), 40_000);
    // 40,000 rows of two references, estimated as the map rows were before
    // 3.7 and checked twice by the product's up-front check: ~70 MiB, not
    // 2.9 GB.
    assert!(peak < 128 * MIB, "estimated peak {peak} B");
    let (legacy, _) = run_charging(&writer, cypher, limit, false).await;
    expect_query_scope(legacy.unwrap_err(), limit);
    // The rows are those of an unbudgeted run (charged per holder, the
    // product's up-front check refuses this one too).
    let cypher = "MATCH (a:E), (b:E) WHERE a.i < 20 AND b.i < 20 RETURN a.i AS x, b.i AS y";
    let (once, _) = run_charging(&writer, cypher, limit, true).await;
    let mut once = once.unwrap();
    let mut free = run(&writer, cypher, None, None).await.unwrap();
    assert_eq!(once.len(), 400);
    let key = |r: &Row| format!("{:?}", r.bindings);
    once.sort_by_key(key);
    free.sort_by_key(key);
    assert_eq!(once, free);
}
