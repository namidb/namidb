//! 3.6 c-write: concurrent-write forks over integer unique keys (stress-4 /
//! FMW-6) and route counters that only count applied attempts (FMW-7).

use std::collections::BTreeMap;
use std::sync::Arc;

use namidb_core::id::{NamespaceId, NodeId};
use namidb_core::schema::{DataType, LabelDef, PropertyDef, SchemaBuilder};
use namidb_core::value::Value as CoreValue;
use namidb_query::cost::StatsCatalog;
use namidb_query::exec::concurrent::{run_in_fork, stage_write_prepared, ConcurrentRun, Prepared};
use namidb_query::{lower, optimize, parse, LogicalPlan, Params, RuntimeValue};
use namidb_storage::{NamespacePaths, NodeWriteRecord, WriterSession};
use object_store::memory::InMemory;

async fn open(name: &str) -> WriterSession {
    let paths = NamespacePaths::new("tenants", NamespaceId::new(name).unwrap());
    let mut writer = WriterSession::open(Arc::new(InMemory::new()), paths)
        .await
        .unwrap();
    let schema = SchemaBuilder::new()
        .label(LabelDef {
            name: "Acct".into(),
            properties: vec![
                PropertyDef::new("no", DataType::Int64, false)
                    .unwrap()
                    .with_unique(true),
                PropertyDef::new("c", DataType::Int64, true).unwrap(),
            ],
        })
        .unwrap()
        .build();
    for no in 0..20i64 {
        writer
            .upsert_node(
                "Acct",
                NodeId::new(),
                &NodeWriteRecord {
                    properties: BTreeMap::from([
                        ("no".into(), CoreValue::I64(no)),
                        ("c".into(), CoreValue::I64(0)),
                    ]),
                    schema_version: 1,
                    ..Default::default()
                },
            )
            .unwrap();
    }
    writer.commit_batch().await.unwrap();
    writer.flush(schema).await.unwrap();
    writer
}

fn plan(writer: &WriterSession, text: &str) -> LogicalPlan {
    let snapshot = writer.snapshot();
    let catalog = StatsCatalog::from_manifest(&snapshot.manifest().manifest);
    drop(snapshot);
    optimize(lower(&parse(text).unwrap()).unwrap(), &catalog)
}

fn params(pairs: &[(&str, RuntimeValue)]) -> Params {
    pairs
        .iter()
        .map(|(k, v)| (k.to_string(), v.clone()))
        .collect()
}

async fn fork_run(writer: &WriterSession, plan: &LogicalPlan, params: &Params) -> Prepared {
    let fork = writer.fork_for_concurrent_write().unwrap();
    match run_in_fork(plan, fork, params, None).await {
        ConcurrentRun::Ready { outcome, set } => Prepared { outcome, set },
        ConcurrentRun::Fallback { reason } => panic!("fell back to the writer: {reason}"),
        ConcurrentRun::Failed { error, .. } => panic!("failed: {error}"),
    }
}

async fn apply(
    writer: &mut WriterSession,
    plan: &LogicalPlan,
    params: &Params,
    prepared: Prepared,
) -> Result<(), namidb_storage::ConcurrentConflict> {
    writer.validate_concurrent_write_set(&prepared.set)?;
    stage_write_prepared(Some(prepared), plan, writer, params, None)
        .await
        .map_err(|(e, _)| e)
        .unwrap();
    writer.commit_batch().await.unwrap();
    Ok(())
}

async fn counts(writer: &WriterSession) -> BTreeMap<i64, i64> {
    let mut out = BTreeMap::new();
    for node in writer.snapshot().scan_label("Acct").await.unwrap() {
        let (Some(CoreValue::I64(no)), c) = (node.properties.get("no"), node.properties.get("c"))
        else {
            panic!("{:?}", node.properties)
        };
        let c = match c {
            Some(CoreValue::I64(c)) => *c,
            _ => -1,
        };
        assert!(out.insert(*no, c).is_none(), "duplicate no {no}");
    }
    out
}

/// stress-4: MERGE and CREATE over an integer unique key run on a fork
/// (no population scan is refused), a race on the same key conflicts, and
/// the result equals the serial one.
#[tokio::test]
async fn integer_unique_keys_run_on_forks_and_conflict_exactly() {
    if !namidb_storage::unique_point_seed_any_type_enabled()
        || !namidb_storage::unique_point_seed_enabled()
    {
        return;
    }
    let mut writer = open("c-write-int-forks").await;
    let merge = plan(
        &writer,
        "MERGE (a:Acct {no: $no}) ON CREATE SET a.c = 1 ON MATCH SET a.c = a.c + 1",
    );
    let unwind = plan(
        &writer,
        "UNWIND $nos AS no MERGE (a:Acct {no: no}) ON CREATE SET a.c = 1 \
         ON MATCH SET a.c = a.c + 1",
    );
    let create = plan(&writer, "CREATE (:Acct {no: $no, c: 0})");

    // An existing key and a new one, one statement each.
    for no in [3i64, 100] {
        let p = params(&[("no", RuntimeValue::Integer(no))]);
        let prepared = fork_run(&writer, &merge, &p).await;
        apply(&mut writer, &merge, &p, prepared).await.unwrap();
    }
    // A batch over 200 keys, most of them new.
    let nos: Vec<RuntimeValue> = (0..200).map(RuntimeValue::Integer).collect();
    let p = params(&[("nos", RuntimeValue::List(nos))]);
    let prepared = fork_run(&writer, &unwind, &p).await;
    apply(&mut writer, &unwind, &p, prepared).await.unwrap();
    assert!(
        !writer.concurrent_log().needs_scan(&["Acct"]),
        "no fork needed a population scan"
    );

    // Two concurrent CREATEs of one new key: the second conflicts, and its
    // re-run is the unique violation the writer reports.
    let p = params(&[("no", RuntimeValue::Integer(5_000))]);
    let first = fork_run(&writer, &create, &p).await;
    let second = fork_run(&writer, &create, &p).await;
    apply(&mut writer, &create, &p, first).await.unwrap();
    assert!(apply(&mut writer, &create, &p, second).await.is_err());
    let rerun = writer.fork_for_concurrent_write().unwrap();
    assert!(matches!(
        run_in_fork(&create, rerun, &p, None).await,
        ConcurrentRun::Fallback { .. } | ConcurrentRun::Failed { .. }
    ));

    let got = counts(&writer).await;
    let mut expected: BTreeMap<i64, i64> = (0..20).map(|no| (no, 0)).collect();
    *expected.get_mut(&3).unwrap() += 1;
    expected.insert(100, 1);
    for no in 0..200 {
        *expected.entry(no).or_insert(0) += 1;
    }
    expected.insert(5_000, 0);
    assert_eq!(got, expected);
}

/// FMW-7: a discarded fork attempt does not move the route counters; the
/// applied one moves them once.
#[tokio::test]
async fn discarded_fork_attempts_do_not_count() {
    if !namidb_storage::deferred_counters::enabled() {
        return;
    }
    let mut writer = open("c-write-fork-counters").await;
    let delete = plan(&writer, "MATCH (a:Acct {no: $no}) DETACH DELETE a");
    let p = params(&[("no", RuntimeValue::Integer(7))]);
    let before = namidb_query::exec::delete_batch_stats();
    let discarded = fork_run(&writer, &delete, &p).await;
    drop(discarded);
    let retried = fork_run(&writer, &delete, &p).await;
    assert_eq!(
        namidb_query::exec::delete_batch_stats().nodes,
        before.nodes,
        "nothing counts before the writer applies an attempt"
    );
    apply(&mut writer, &delete, &p, retried).await.unwrap();
    let after = namidb_query::exec::delete_batch_stats();
    assert_eq!(
        after.nodes - before.nodes,
        1,
        "one deleted node, counted once"
    );
    assert_eq!(after.operators - before.operators, 1);
}
