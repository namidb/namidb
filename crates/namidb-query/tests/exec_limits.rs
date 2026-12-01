//! Read-query execution guards: the wall-clock timeout and the operator
//! row cap. A deadline already in the past aborts with `ExecError::Timeout`
//! (a generous deadline or none runs to completion); an operator that would
//! materialise more rows than the cap aborts with `ExecError::RowCap`,
//! including the multiplicative cross product, which is rejected before it
//! materialises.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::{Duration, Instant};

use namidb_core::id::{NamespaceId, NodeId};
use namidb_core::schema::Schema;
use namidb_core::value::Value as CoreValue;
use namidb_storage::{
    EdgeWriteRecord, NamespacePaths, NodeWriteRecord, SessionCaches, SstCache, WriterSession,
};
use object_store::memory::InMemory;
use object_store::ObjectStore;

use namidb_query::exec::plan_limits::{self, Switch};
use namidb_query::{execute_with_limits, lower, parse, ExecError, Params};

fn store() -> Arc<dyn ObjectStore> {
    Arc::new(InMemory::new())
}

fn paths(name: &str) -> NamespacePaths {
    NamespacePaths::new("tenants", NamespaceId::new(name).unwrap())
}

async fn seed(name: &str) -> WriterSession {
    let mut writer = WriterSession::open(store(), paths(name)).await.unwrap();
    for n in ["Alice", "Bob", "Carol"] {
        let mut p = BTreeMap::new();
        p.insert("name".into(), CoreValue::Str(n.into()));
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

#[tokio::test]
async fn past_deadline_aborts_with_timeout() {
    let writer = seed("limits-timeout").await;
    let snap = writer.snapshot();
    let plan = lower(&parse("MATCH (p:Person) RETURN p").unwrap()).unwrap();

    // A deadline already in the past: the per-operator guard fires on the
    // first check.
    let past = Instant::now() - Duration::from_millis(1);
    let err = execute_with_limits(&plan, &snap, &Params::new(), Some(past), None)
        .await
        .expect_err("a past deadline must abort the read");
    assert!(matches!(err, ExecError::Timeout), "got {err:?}");
}

#[tokio::test]
async fn generous_deadline_completes() {
    let writer = seed("limits-ok").await;
    let snap = writer.snapshot();
    let plan = lower(&parse("MATCH (p:Person) RETURN p").unwrap()).unwrap();

    let future = Instant::now() + Duration::from_secs(60);
    let rows = execute_with_limits(&plan, &snap, &Params::new(), Some(future), None)
        .await
        .expect("a generous deadline must not abort");
    assert_eq!(rows.len(), 3);
}

#[tokio::test]
async fn no_deadline_is_unbounded() {
    let writer = seed("limits-none").await;
    let snap = writer.snapshot();
    let plan = lower(&parse("MATCH (p:Person) RETURN p").unwrap()).unwrap();

    let rows = execute_with_limits(&plan, &snap, &Params::new(), None, None)
        .await
        .expect("no deadline runs unbounded");
    assert_eq!(rows.len(), 3);
}

#[tokio::test]
async fn row_cap_aborts_a_scan_over_the_cap() {
    // Three Person nodes; a cap of 2 must reject the scan.
    let writer = seed("limits-rowcap").await;
    let snap = writer.snapshot();
    let plan = lower(&parse("MATCH (p:Person) RETURN p").unwrap()).unwrap();

    let err = execute_with_limits(&plan, &snap, &Params::new(), None, Some(2))
        .await
        .expect_err("a scan over the row cap must abort");
    assert!(matches!(err, ExecError::RowCap(2)), "got {err:?}");
}

/// 200 `Item` nodes chained by `LINK` edges (each node but one has an
/// out-edge). With `flush` the nodes sit in one node SST, where the limited
/// scan can stop early; without it they stay in the memtable.
async fn seed_chain(name: &str, flush: bool) -> (WriterSession, SstCache) {
    let cache = SstCache::new(8 * 1024 * 1024);
    let mut caches = SessionCaches::none();
    caches.sst_cache = Some(cache.clone());
    let mut writer = WriterSession::open_with_caches(store(), paths(name), caches)
        .await
        .unwrap();
    let ids: Vec<NodeId> = (0..200).map(|_| NodeId::new()).collect();
    for id in &ids {
        writer
            .upsert_node("Item", *id, &NodeWriteRecord::default())
            .unwrap();
    }
    for pair in ids.windows(2) {
        writer
            .upsert_edge("LINK", pair[0], pair[1], &EdgeWriteRecord::default())
            .unwrap();
    }
    writer.commit_batch().await.unwrap();
    if flush {
        writer.flush(Schema::empty()).await.unwrap();
    }
    (writer, cache)
}

#[tokio::test]
async fn row_cap_on_unlabelled_scan_reads_one_past_the_cap() {
    let (writer, cache) = seed_chain("limits-rowcap-unlabelled", true).await;
    let snap = writer.snapshot();
    let plan = lower(&parse("MATCH (n) RETURN n").unwrap()).unwrap();

    // 3.6 c-plan: the flushed store knows its exact node count, so the
    // result provably exceeds the cap and the read is refused before it
    // scans anything (NAMIDB_EARLY_ROW_CAP).
    let refused = plan_limits::counters().early_row_cap_refused;
    let err = execute_with_limits(&plan, &snap, &Params::new(), None, Some(2))
        .await
        .expect_err("an unlabelled scan over the row cap must abort");
    assert!(matches!(err, ExecError::RowCap(2)), "got {err:?}");
    assert!(plan_limits::counters().early_row_cap_refused > refused);
    assert_eq!(cache.limited_node_scan_fallbacks(), 0);
    assert_eq!(cache.limited_node_scan_output_rows(), 0);

    // With the early refusal off, the scan still stops one row past the cap.
    plan_limits::set_for_tests(Some(&[Switch::EarlyRowCap]));
    let err = execute_with_limits(&plan, &snap, &Params::new(), None, Some(2)).await;
    plan_limits::set_for_tests(None);
    let err = err.expect_err("an unlabelled scan over the row cap must abort");
    assert!(matches!(err, ExecError::RowCap(2)), "got {err:?}");
    assert_eq!(cache.limited_node_scan_fallbacks(), 0);
    assert_eq!(cache.limited_node_scan_output_rows(), 3);

    let rows = execute_with_limits(&plan, &snap, &Params::new(), None, Some(200))
        .await
        .expect("a cap at the node count must not abort");
    assert_eq!(rows.len(), 200);
}

#[tokio::test]
async fn row_cap_above_the_node_count_keeps_the_plain_scan() {
    // The manifest proves 200 nodes cannot reach a cap of 1000, so the scan
    // stays on the plain read, which caches the SST body for the next query.
    let (writer, cache) = seed_chain("limits-rowcap-plain", true).await;
    let snap = writer.snapshot();
    for query in ["MATCH (n) RETURN n", "MATCH (n:Item) RETURN n"] {
        let plan = lower(&parse(query).unwrap()).unwrap();
        let rows = execute_with_limits(&plan, &snap, &Params::new(), None, Some(1000))
            .await
            .unwrap();
        assert_eq!(rows.len(), 200, "{query}");
    }
    assert_eq!(cache.limited_node_scan_fast_paths(), 0);
    assert_eq!(cache.limited_node_scan_fallbacks(), 0);
}

#[tokio::test]
async fn limit_over_expand_reads_one_round_of_seeds() {
    let (writer, cache) = seed_chain("limits-seed-pull-round", true).await;
    let snap = writer.snapshot();
    let plan = lower(&parse("MATCH (x)-->(y) RETURN x, y LIMIT 1").unwrap()).unwrap();
    let rows = execute_with_limits(&plan, &snap, &Params::new(), None, None)
        .await
        .unwrap();
    assert_eq!(rows.len(), 1);
    assert_eq!(cache.limited_node_scan_fallbacks(), 0);
    assert_eq!(cache.limited_node_scan_output_rows(), 64);
}

#[tokio::test]
async fn row_cap_does_not_trip_when_the_first_seeds_fill_the_limit() {
    let (writer, cache) = seed_chain("limits-rowcap-seed-pull", true).await;
    let snap = writer.snapshot();
    let plan = lower(&parse("MATCH (x)-->(y) RETURN x, y LIMIT 1").unwrap()).unwrap();
    let rows = execute_with_limits(&plan, &snap, &Params::new(), None, Some(10))
        .await
        .expect("one seed fills the limit, far below the cap");
    assert_eq!(rows.len(), 1);
    assert!(cache.limited_node_scan_output_rows() <= 11);

    // Nothing matches, so the pull has to go past the cap and reports it.
    let plan = lower(&parse("MATCH (x)-[:MISSING]->(y) RETURN x, y LIMIT 1").unwrap()).unwrap();
    let err = execute_with_limits(&plan, &snap, &Params::new(), None, Some(10))
        .await
        .expect_err("200 seeds against a cap of 10 must abort");
    assert!(matches!(err, ExecError::RowCap(10)), "got {err:?}");
}

#[tokio::test]
async fn limit_over_expand_scans_memtable_nodes_once() {
    // With nodes in the memtable a limited scan reconciles everything, so
    // the seed pull must not run it round after round.
    let (writer, cache) = seed_chain("limits-seed-pull-memtable", false).await;
    let snap = writer.snapshot();
    let plan = lower(&parse("MATCH (x)-[:MISSING]->(y) RETURN x, y LIMIT 1").unwrap()).unwrap();
    let rows = execute_with_limits(&plan, &snap, &Params::new(), None, None)
        .await
        .unwrap();
    assert!(rows.is_empty());
    assert_eq!(cache.limited_node_scan_fallbacks(), 0);
}

#[tokio::test]
async fn row_cap_at_or_above_result_size_completes() {
    let writer = seed("limits-rowcap-ok").await;
    let snap = writer.snapshot();
    let plan = lower(&parse("MATCH (p:Person) RETURN p").unwrap()).unwrap();

    // Exactly the result size is allowed (cap is "must not exceed").
    let rows = execute_with_limits(&plan, &snap, &Params::new(), None, Some(3))
        .await
        .expect("a cap at the result size must not abort");
    assert_eq!(rows.len(), 3);
}

#[tokio::test]
async fn row_cap_rejects_a_cross_product_before_materialising() {
    // Two Person scans (3 each) crossed = 9 rows; a cap of 5 must abort,
    // and via the pre-multiply check, before building the product.
    let writer = seed("limits-rowcap-cross").await;
    let snap = writer.snapshot();
    let plan = lower(&parse("MATCH (a:Person) MATCH (b:Person) RETURN a, b").unwrap()).unwrap();

    let err = execute_with_limits(&plan, &snap, &Params::new(), None, Some(5))
        .await
        .expect_err("a cross product over the cap must abort");
    assert!(matches!(err, ExecError::RowCap(5)), "got {err:?}");
}

/// Item 60: the row cap must bound MEMORY, not merely veto the result
/// after the full expansion — a bare `UNWIND range(1, 5M)` used to
/// materialise every row (and the whole range list) before the cap was
/// evaluated, OOM-killing a 4 GB container. The range() guard now rejects
/// the list before it allocates, and the unwind loop checks incrementally.
#[tokio::test]
async fn giant_unwind_range_is_rejected_before_it_materialises() {
    let writer = seed("unwind-cap").await;
    let snap = writer.snapshot();

    // The range() materialization guard fires first: the list itself would
    // exceed the cap, so nothing multi-million-sized is ever allocated.
    let plan =
        lower(&parse("UNWIND range(1, 5000000) AS i RETURN count(i) AS n").unwrap()).unwrap();
    let err = execute_with_limits(&plan, &snap, &Params::new(), None, Some(1000))
        .await
        .unwrap_err();
    assert!(
        matches!(&err, ExecError::Eval(e) if e.message.contains("row cap")),
        "range() must be rejected at construction: {err:?}"
    );

    // Per-row lists individually UNDER the cap still trip the INCREMENTAL
    // unwind check once the produced rows multiply past it: 3 rows x
    // 400-item lists = 1200 produced rows against a 1000 cap (each range()
    // passes its own construction guard).
    let plan =
        lower(&parse("MATCH (p:Person) UNWIND range(1, 400) AS i RETURN count(i) AS n").unwrap())
            .unwrap();
    let err = execute_with_limits(&plan, &snap, &Params::new(), None, Some(1000))
        .await
        .unwrap_err();
    assert!(matches!(err, ExecError::RowCap(1000)), "got {err:?}");

    // Without a cap in scope (embedded / CLI), behavior is unchanged.
    let plan = lower(&parse("UNWIND range(1, 5000) AS i RETURN count(i) AS n").unwrap()).unwrap();
    let rows = execute_with_limits(&plan, &snap, &Params::new(), None, None)
        .await
        .unwrap();
    assert_eq!(rows.len(), 1);
}

/// The guard extends to non-UNWIND range() uses when a cap is scoped: a
/// list the statement may not materialise as rows may not be materialised
/// as one giant value either.
#[tokio::test]
async fn range_materialization_respects_the_scoped_cap() {
    let writer = seed("range-cap").await;
    let snap = writer.snapshot();
    let plan = lower(&parse("RETURN size(range(1, 100000)) AS n").unwrap()).unwrap();
    let err = execute_with_limits(&plan, &snap, &Params::new(), None, Some(1000))
        .await
        .unwrap_err();
    assert!(
        matches!(&err, ExecError::Eval(e) if e.message.contains("row cap")),
        "{err:?}"
    );
    // Under the cap: exact size still returned.
    let plan = lower(&parse("RETURN size(range(1, 500)) AS n").unwrap()).unwrap();
    let rows = execute_with_limits(&plan, &snap, &Params::new(), None, Some(1000))
        .await
        .unwrap();
    assert_eq!(rows.len(), 1);
    // Opposite-direction ranges are empty, never rejected.
    let plan = lower(&parse("RETURN size(range(10, 1)) AS n").unwrap()).unwrap();
    let rows = execute_with_limits(&plan, &snap, &Params::new(), None, Some(5))
        .await
        .unwrap();
    assert_eq!(rows.len(), 1);
}
