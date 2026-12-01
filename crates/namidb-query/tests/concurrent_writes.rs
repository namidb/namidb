//! 3.6 fmw: concurrent write statements, deterministic interleavings.
//!
//! Each test forks the writer twice from the same state, runs one statement
//! on each fork (as two concurrent auto-commit statements would), applies
//! and commits the first, and checks that the second no longer validates —
//! then re-runs it on a fresh fork (the retry) or the writer (the
//! pessimistic fallback) and checks the final state is the serial one. A
//! last test checks every acknowledged write is back after a reopen.

use std::collections::BTreeMap;
use std::sync::Arc;

use namidb_core::id::{NamespaceId, NodeId};
use namidb_core::schema::{DataType, LabelDef, PropertyDef, SchemaBuilder};
use namidb_core::value::Value as CoreValue;
use namidb_query::cost::StatsCatalog;
use namidb_query::exec::concurrent::{
    concurrent_ineligibility, run_in_fork, stage_write_prepared, ConcurrentRun, Prepared,
};
use namidb_query::{
    execute, execute_write, lower, optimize, parse, LogicalPlan, Params, RuntimeValue,
};
use namidb_storage::{ConcurrentConflict, NamespacePaths, NodeWriteRecord, WriterSession};
use object_store::memory::InMemory;
use object_store::ObjectStore;

fn paths(name: &str) -> NamespacePaths {
    NamespacePaths::new("tenants", NamespaceId::new(name).unwrap())
}

/// A namespace with `Item {k unique, n}` and `Doc {key unique}`, a few
/// flushed items (so lookups have SSTs and sidecars), and `extra` items
/// staged and committed on top.
async fn open(store: Arc<dyn ObjectStore>, name: &str, extra: &[&str]) -> WriterSession {
    let mut writer = WriterSession::open(Arc::clone(&store), paths(name))
        .await
        .unwrap();
    let schema = SchemaBuilder::new()
        .label(LabelDef {
            name: "Item".into(),
            properties: vec![
                PropertyDef::new("k", DataType::Utf8, false)
                    .unwrap()
                    .with_unique(true),
                PropertyDef::new("n", DataType::Int64, true).unwrap(),
            ],
        })
        .unwrap()
        .label(LabelDef {
            name: "Doc".into(),
            properties: vec![PropertyDef::new("key", DataType::Utf8, false)
                .unwrap()
                .with_unique(true)],
        })
        .unwrap()
        .build();
    for i in 0..4 {
        writer
            .upsert_node(
                "Item",
                NodeId::new(),
                &NodeWriteRecord {
                    properties: BTreeMap::from([
                        ("k".into(), CoreValue::Str(format!("base-{i}"))),
                        ("n".into(), CoreValue::I64(0)),
                    ]),
                    schema_version: 1,
                    ..Default::default()
                },
            )
            .unwrap();
    }
    writer.commit_batch().await.unwrap();
    writer.flush(schema).await.unwrap();
    for key in extra {
        write(&mut writer, &format!("CREATE (:Item {{k: '{key}', n: 0}})")).await;
    }
    writer
}

fn plan(writer: &WriterSession, text: &str) -> LogicalPlan {
    let snapshot = writer.snapshot();
    let catalog = StatsCatalog::from_manifest(&snapshot.manifest().manifest);
    drop(snapshot);
    optimize(lower(&parse(text).unwrap()).unwrap(), &catalog)
}

async fn write(writer: &mut WriterSession, text: &str) -> namidb_query::WriteOutcome {
    let plan = plan(writer, text);
    execute_write(&plan, writer, &Params::new()).await.unwrap()
}

/// Run `text` on a fresh fork of `writer`.
async fn on_fork(writer: &WriterSession, text: &str) -> (LogicalPlan, Prepared) {
    let plan = plan(writer, text);
    assert_eq!(concurrent_ineligibility(&plan), None, "{text}: {plan:?}");
    let fork = writer.fork_for_concurrent_write().unwrap();
    match run_in_fork(&plan, fork, &Params::new(), None).await {
        ConcurrentRun::Ready { outcome, set } => (plan, Prepared { outcome, set }),
        ConcurrentRun::Fallback { reason } => panic!("{text}: fell back ({reason})"),
        ConcurrentRun::Failed { error, .. } => panic!("{text}: failed ({error})"),
    }
}

/// Validate, stage and commit a prepared statement, as the server does.
async fn apply(
    writer: &mut WriterSession,
    plan: &LogicalPlan,
    prepared: Prepared,
) -> Result<namidb_query::WriteOutcome, ConcurrentConflict> {
    writer.validate_concurrent_write_set(&prepared.set)?;
    let outcome = stage_write_prepared(Some(prepared), plan, writer, &Params::new(), None)
        .await
        .map_err(|(e, _)| e)
        .unwrap();
    writer.commit_batch().await.unwrap();
    Ok(outcome)
}

/// `(k, n)` of every Item, sorted.
async fn items(writer: &WriterSession) -> Vec<(String, Option<i64>)> {
    let snapshot = writer.snapshot();
    let mut out: Vec<_> = snapshot
        .scan_label("Item")
        .await
        .unwrap()
        .into_iter()
        .map(|node| {
            let k = match node.properties.get("k") {
                Some(CoreValue::Str(k)) => k.clone(),
                other => panic!("k = {other:?}"),
            };
            let n = match node.properties.get("n") {
                Some(CoreValue::I64(n)) => Some(*n),
                _ => None,
            };
            (k, n)
        })
        .collect();
    out.sort();
    out
}

async fn count(writer: &WriterSession, text: &str) -> i64 {
    let snapshot = writer.snapshot();
    let rows = execute(
        &lower(&parse(text).unwrap()).unwrap(),
        &snapshot,
        &Params::new(),
    )
    .await
    .unwrap();
    match rows[0].get("c") {
        Some(RuntimeValue::Integer(c)) => *c,
        other => panic!("count = {other:?}"),
    }
}

fn store() -> Arc<dyn ObjectStore> {
    Arc::new(InMemory::new())
}

const MERGE_COUNT: &str =
    "MERGE (i:Item {k: 'hot'}) ON CREATE SET i.n = 1 ON MATCH SET i.n = i.n + 1";

#[tokio::test]
async fn two_merges_of_the_same_key_serialize() {
    let mut writer = open(store(), "cw-merge", &[]).await;
    let (plan_a, a) = on_fork(&writer, MERGE_COUNT).await;
    let (plan_b, b) = on_fork(&writer, MERGE_COUNT).await;
    assert_eq!(a.outcome.nodes_created, 1);
    assert_eq!(b.outcome.nodes_created, 1);
    apply(&mut writer, &plan_a, a).await.unwrap();
    assert_eq!(
        apply(&mut writer, &plan_b, b).await.unwrap_err(),
        ConcurrentConflict::Key
    );
    // The retry sees the first MERGE's node and matches it.
    let (plan_b, b) = on_fork(&writer, MERGE_COUNT).await;
    assert_eq!(b.outcome.nodes_created, 0);
    apply(&mut writer, &plan_b, b).await.unwrap();
    let hot: Vec<_> = items(&writer)
        .await
        .into_iter()
        .filter(|(k, _)| k == "hot")
        .collect();
    assert_eq!(hot, vec![("hot".to_string(), Some(2))]);
}

#[tokio::test]
async fn set_on_a_node_the_other_statement_deletes() {
    // Delete first: the SET no longer validates and its retry matches
    // nothing.
    let mut writer = open(store(), "cw-set-del-1", &["a"]).await;
    let set = "MATCH (i:Item {k: 'a'}) SET i.n = 5";
    let delete = "MATCH (i:Item {k: 'a'}) DELETE i";
    let (plan_set, s) = on_fork(&writer, set).await;
    let (plan_del, d) = on_fork(&writer, delete).await;
    apply(&mut writer, &plan_del, d).await.unwrap();
    assert_eq!(
        apply(&mut writer, &plan_set, s).await.unwrap_err(),
        ConcurrentConflict::Key
    );
    let (plan_set, s) = on_fork(&writer, set).await;
    assert_eq!(s.outcome.properties_set, 0);
    apply(&mut writer, &plan_set, s).await.unwrap();
    assert!(items(&writer).await.iter().all(|(k, _)| k != "a"));

    // SET first: the DELETE no longer validates; its retry deletes the
    // updated node.
    let mut writer = open(store(), "cw-set-del-2", &["a"]).await;
    let (plan_set, s) = on_fork(&writer, set).await;
    let (plan_del, d) = on_fork(&writer, delete).await;
    apply(&mut writer, &plan_set, s).await.unwrap();
    assert_eq!(
        apply(&mut writer, &plan_del, d).await.unwrap_err(),
        ConcurrentConflict::Key
    );
    let (plan_del, d) = on_fork(&writer, delete).await;
    assert_eq!(d.outcome.nodes_deleted, 1);
    apply(&mut writer, &plan_del, d).await.unwrap();
    assert!(items(&writer).await.iter().all(|(k, _)| k != "a"));
}

#[tokio::test]
async fn delete_without_detach_against_a_concurrent_relationship() {
    let delete = "MATCH (i:Item {k: 'a'}) DELETE i";
    let link = "MATCH (i:Item {k: 'a'}) CREATE (i)-[:R]->(:Doc {key: 'd1'})";

    // The relationship commits first: the DELETE conflicts, and once it
    // sees the relationship it fails on the writer, as it would serially.
    let mut writer = open(store(), "cw-del-edge-1", &["a"]).await;
    let (plan_del, d) = on_fork(&writer, delete).await;
    let (plan_link, l) = on_fork(&writer, link).await;
    apply(&mut writer, &plan_link, l).await.unwrap();
    assert_eq!(
        apply(&mut writer, &plan_del, d).await.unwrap_err(),
        ConcurrentConflict::Key
    );
    let fork = writer.fork_for_concurrent_write().unwrap();
    match run_in_fork(&plan_del, fork, &Params::new(), None).await {
        ConcurrentRun::Fallback { .. } => {}
        _ => panic!("a DELETE of a connected node must go to the writer"),
    }
    assert!(execute_write(&plan_del, &mut writer, &Params::new())
        .await
        .is_err());
    assert_eq!(
        count(&writer, "MATCH (:Item)-[r:R]->(:Doc) RETURN count(r) AS c").await,
        1
    );

    // The DELETE commits first: the relationship's statement conflicts and
    // its retry finds no node, so no relationship dangles.
    let mut writer = open(store(), "cw-del-edge-2", &["a"]).await;
    let (plan_del, d) = on_fork(&writer, delete).await;
    let (plan_link, l) = on_fork(&writer, link).await;
    apply(&mut writer, &plan_del, d).await.unwrap();
    assert_eq!(
        apply(&mut writer, &plan_link, l).await.unwrap_err(),
        ConcurrentConflict::Key
    );
    let (plan_link, l) = on_fork(&writer, link).await;
    assert_eq!(l.outcome.edges_created, 0);
    apply(&mut writer, &plan_link, l).await.unwrap();
    assert_eq!(
        count(&writer, "MATCH ()-[r:R]->() RETURN count(r) AS c").await,
        0
    );
}

#[tokio::test]
async fn write_skew_is_impossible() {
    // Invariant a.n + b.n <= 1: each statement reads both rows and raises
    // its own only when both are 0. Serially exactly one of them raises.
    let raise_a = "MATCH (a:Item {k: 'a'}), (b:Item {k: 'b'}) WHERE a.n + b.n = 0 SET a.n = 1";
    let raise_b = "MATCH (a:Item {k: 'a'}), (b:Item {k: 'b'}) WHERE a.n + b.n = 0 SET b.n = 1";
    let mut writer = open(store(), "cw-skew", &["a", "b"]).await;
    let (plan_a, a) = on_fork(&writer, raise_a).await;
    let (plan_b, b) = on_fork(&writer, raise_b).await;
    assert_eq!(a.outcome.properties_set, 1);
    assert_eq!(b.outcome.properties_set, 1);
    apply(&mut writer, &plan_a, a).await.unwrap();
    assert_eq!(
        apply(&mut writer, &plan_b, b).await.unwrap_err(),
        ConcurrentConflict::Key
    );
    let (plan_b, b) = on_fork(&writer, raise_b).await;
    assert_eq!(b.outcome.properties_set, 0);
    apply(&mut writer, &plan_b, b).await.unwrap();
    let got: BTreeMap<_, _> = items(&writer).await.into_iter().collect();
    assert_eq!((got["a"], got["b"]), (Some(1), Some(0)));

    // A phantom: a lookup that found nothing conflicts with the insert of
    // what it looked for.
    let (plan_seen, seen) = on_fork(
        &writer,
        "MATCH (i:Item {k: 'q'}) CREATE (:Doc {key: 'saw-q'})",
    )
    .await;
    assert_eq!(seen.outcome.nodes_created, 0);
    let (plan_q, q) = on_fork(&writer, "CREATE (:Item {k: 'q', n: 0})").await;
    apply(&mut writer, &plan_q, q).await.unwrap();
    assert_eq!(
        apply(&mut writer, &plan_seen, seen).await.unwrap_err(),
        ConcurrentConflict::Key
    );
    let (plan_seen, seen) = on_fork(
        &writer,
        "MATCH (i:Item {k: 'q'}) CREATE (:Doc {key: 'saw-q'})",
    )
    .await;
    assert_eq!(seen.outcome.nodes_created, 1);
    apply(&mut writer, &plan_seen, seen).await.unwrap();

    // The same guards over a label scan or an OPTIONAL MATCH never run on
    // a fork: they keep the writer for their whole execution.
    let scan = plan(
        &writer,
        "MATCH (i:Item) WITH count(i) AS c WHERE c < 100 CREATE (:Item {k: 'z'})",
    );
    assert_eq!(concurrent_ineligibility(&scan), Some("label scan"));
    let optional = plan(
        &writer,
        "OPTIONAL MATCH (i:Item {k: 'z'}) WITH i WHERE i IS NULL CREATE (:Item {k: 'z'})",
    );
    assert_eq!(concurrent_ineligibility(&optional), Some("subquery"));
}

#[tokio::test]
async fn a_unique_value_raced_by_two_creates() {
    let create = "CREATE (:Item {k: 'u', n: 1})";
    let mut writer = open(store(), "cw-unique", &[]).await;
    let (plan_a, a) = on_fork(&writer, create).await;
    let (plan_b, b) = on_fork(&writer, create).await;
    apply(&mut writer, &plan_a, a).await.unwrap();
    assert_eq!(
        apply(&mut writer, &plan_b, b).await.unwrap_err(),
        ConcurrentConflict::Key
    );
    // The retry hits the constraint; the writer reports it.
    let fork = writer.fork_for_concurrent_write().unwrap();
    match run_in_fork(&plan_b, fork, &Params::new(), None).await {
        ConcurrentRun::Fallback { .. } => {}
        _ => panic!("a duplicate unique value must go to the writer"),
    }
    let err = execute_write(&plan_b, &mut writer, &Params::new())
        .await
        .unwrap_err();
    assert!(
        matches!(err, namidb_query::ExecError::Constraint(_)),
        "{err:?}"
    );
    let u: Vec<_> = items(&writer)
        .await
        .into_iter()
        .filter(|(k, _)| k == "u")
        .collect();
    assert_eq!(u.len(), 1);
}

#[tokio::test]
async fn disjoint_statements_both_apply() {
    let mut writer = open(store(), "cw-disjoint", &["a", "b"]).await;
    let (plan_a, a) = on_fork(&writer, "MATCH (i:Item {k: 'a'}) SET i.n = 1").await;
    let (plan_b, b) = on_fork(&writer, "MATCH (i:Item {k: 'b'}) SET i.n = 2").await;
    let (plan_c, c) = on_fork(
        &writer,
        "UNWIND range(1, 50) AS x CREATE (:Doc {key: 'doc-' + toString(x)})",
    )
    .await;
    let (plan_d, d) = on_fork(&writer, "MERGE (i:Item {k: 'c'}) ON CREATE SET i.n = 3").await;
    apply(&mut writer, &plan_c, c).await.unwrap();
    apply(&mut writer, &plan_b, b).await.unwrap();
    apply(&mut writer, &plan_d, d).await.unwrap();
    apply(&mut writer, &plan_a, a).await.unwrap();
    let got: BTreeMap<_, _> = items(&writer).await.into_iter().collect();
    assert_eq!(got["a"], Some(1));
    assert_eq!(got["b"], Some(2));
    assert_eq!(got["c"], Some(3));
    assert_eq!(
        count(&writer, "MATCH (d:Doc) RETURN count(d) AS c").await,
        50
    );
}

#[tokio::test]
async fn a_rolled_back_staged_row_conflicts_the_forks_that_saw_it() {
    let mut writer = open(store(), "cw-rollback", &[]).await;
    // Another request stages a row and has not committed yet.
    let mark = writer.begin_staged_request();
    let staged = plan(&writer, "CREATE (:Item {k: 's', n: 7})");
    namidb_query::execute_write_staged(&staged, &mut writer, &Params::new())
        .await
        .unwrap();
    let (plan_a, a) = on_fork(&writer, "MATCH (i:Item {k: 's'}) SET i.n = i.n + 1").await;
    assert_eq!(a.outcome.properties_set, 1);
    // That request fails and rolls back: what the fork read is gone.
    writer.rollback_staged_request(mark);
    assert_eq!(
        apply(&mut writer, &plan_a, a).await.unwrap_err(),
        ConcurrentConflict::Epoch
    );
}

#[tokio::test]
async fn acknowledged_concurrent_writes_survive_a_reopen() {
    let store = store();
    let mut writer = open(Arc::clone(&store), "cw-reopen", &[]).await;
    let mut prepared = Vec::new();
    for i in 0..8 {
        prepared.push(on_fork(&writer, &format!("CREATE (:Item {{k: 'r{i}', n: {i}}})")).await);
    }
    for (plan, p) in prepared {
        apply(&mut writer, &plan, p).await.unwrap();
    }
    let before = items(&writer).await;
    drop(writer);
    let reopened = WriterSession::open(store, paths("cw-reopen"))
        .await
        .unwrap();
    assert_eq!(items(&reopened).await, before);
}

#[test]
fn concurrent_statement_classes() {
    let catalog = StatsCatalog::default();
    let eligible = |text: &str| {
        let plan = optimize(lower(&parse(text).unwrap()).unwrap(), &catalog);
        concurrent_ineligibility(&plan)
    };
    for text in [
        "UNWIND $rows AS r CREATE (:Item {k: r.k, n: r.n})",
        "CREATE (a:Item {k: 'x'})-[:R]->(b:Doc {key: 'y'})",
        "MATCH (i:Item) WHERE id(i) = $id SET i.n = 1",
        "MATCH (i) WHERE id(i) = $id DETACH DELETE i",
    ] {
        assert_eq!(eligible(text), None, "{text}");
    }
    for (text, reason) in [
        ("MATCH (i:Item) SET i.n = 1", "label scan"),
        (
            "MATCH (a:Item)-[:R]->(b) SET b.n = 1",
            "relationship traversal",
        ),
    ] {
        assert_eq!(eligible(text), Some(reason), "{text}");
    }
}

#[tokio::test]
async fn the_self_test_knob_routes_auto_commit_writes_through_a_fork() {
    // Every test in this file also passes with the knob on (the knob only
    // changes how an auto-commit statement executes, never its result).
    std::env::set_var("NAMIDB_CONCURRENT_WRITES_SELFTEST", "1");
    let mut writer = open(store(), "cw-selftest", &["a"]).await;
    let (applied, _) = namidb_query::exec::concurrent::prepared_stats();
    let outcome = write(&mut writer, "MATCH (i:Item {k: 'a'}) SET i.n = 9").await;
    assert_eq!(outcome.properties_set, 1);
    let (after, late) = namidb_query::exec::concurrent::prepared_stats();
    assert!(after > applied);
    assert_eq!(late, 0);
    let got: BTreeMap<_, _> = items(&writer).await.into_iter().collect();
    assert_eq!(got["a"], Some(9));
}
