//! 3.8: a filter's member set over the flushed corpus is built once per
//! process, on a task of its own, and every statement that needs it waits on
//! that one build until its own deadline. A statement that times out leaves
//! the build running and its answer kept; a String/Bool equality filter is
//! answered from one pass over its property (a partition), so every value
//! of a 64-value tenant column costs one column read. Answers stay exact.
//!
//! The build knobs and counters are process-wide, so this file holds a
//! single test.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::{Duration, Instant};

use namidb_core::id::{NamespaceId, NodeId};
use namidb_core::schema::{DataType, LabelDef, PropertyDef, Schema, SchemaBuilder};
use namidb_core::value::Value as CoreValue;
use namidb_query::{
    cancel_filter_membership_carries, filter_membership_builds, filter_membership_builds_pending,
    filter_membership_carry_pending, filter_membership_ids_for_tests, filter_membership_paths,
    set_filter_membership_builds_for_tests, set_filter_membership_carry_for_tests,
    warm_filter_partitions, with_query_memory, ExecError, QueryMemoryBudget, QueryMemoryPool,
    RuntimeValue,
};
use namidb_storage::{NamespacePaths, NodeWriteRecord, WriterSession};
use object_store::memory::InMemory;
use object_store::ObjectStore;

const LABEL: &str = "Doc";
const TENANTS: usize = 64;

fn schema() -> Schema {
    SchemaBuilder::new()
        .label(LabelDef {
            name: LABEL.into(),
            properties: vec![
                PropertyDef::new("tenant", DataType::Utf8, true).unwrap(),
                PropertyDef::new("vigente", DataType::Bool, true).unwrap(),
                PropertyDef::new("region", DataType::Utf8, true).unwrap(),
            ],
        })
        .unwrap()
        .build()
}

fn record(tenant: usize, vigente: bool) -> NodeWriteRecord {
    let mut properties = BTreeMap::new();
    properties.insert("tenant".into(), CoreValue::Str(format!("t{tenant:02}")));
    properties.insert("vigente".into(), CoreValue::Bool(vigente));
    properties.insert("region".into(), CoreValue::Str(format!("r{}", tenant % 10)));
    NodeWriteRecord {
        properties,
        schema_version: 1,
        ..Default::default()
    }
}

fn paths() -> NamespacePaths {
    NamespacePaths::new("tenants", NamespaceId::new("s8-background").unwrap())
}

fn tenant_filter(tenant: usize) -> RuntimeValue {
    RuntimeValue::Map(
        [(
            "tenant".to_string(),
            RuntimeValue::String(format!("t{tenant:02}")),
        )]
        .into_iter()
        .collect(),
    )
}

fn region_filter(region: usize) -> RuntimeValue {
    RuntimeValue::Map(
        [(
            "region".to_string(),
            RuntimeValue::String(format!("r{region}")),
        )]
        .into_iter()
        .collect(),
    )
}

fn tenants_in(tenants: &[usize]) -> RuntimeValue {
    let list = tenants
        .iter()
        .map(|t| RuntimeValue::String(format!("t{t:02}")))
        .collect();
    RuntimeValue::Map(
        [(
            "tenant".to_string(),
            RuntimeValue::Map(
                [("in".to_string(), RuntimeValue::List(list))]
                    .into_iter()
                    .collect(),
            ),
        )]
        .into_iter()
        .collect(),
    )
}

fn pool() -> &'static Arc<QueryMemoryPool> {
    static POOL: std::sync::OnceLock<Arc<QueryMemoryPool>> = std::sync::OnceLock::new();
    POOL.get_or_init(|| Arc::new(QueryMemoryPool::new(1 << 30)))
}

/// One statement's member set under `deadline` and a pooled memory account.
async fn answer(
    writer: &WriterSession,
    filter: &RuntimeValue,
    deadline: Duration,
) -> Result<Option<Vec<NodeId>>, ExecError> {
    let snapshot = writer.snapshot();
    let budget = Arc::new(QueryMemoryBudget::new(256 << 20).with_pool(pool().clone()));
    with_query_memory(
        Some(budget),
        namidb_storage::cancel::with_deadline(
            Some(Instant::now() + deadline),
            filter_membership_ids_for_tests(&snapshot, LABEL, filter, false),
        ),
    )
    .await
}

fn model_ids(
    docs: &BTreeMap<NodeId, (usize, bool)>,
    keep: impl Fn(usize, bool) -> bool,
) -> Vec<NodeId> {
    docs.iter()
        .filter(|(_, (tenant, vigente))| keep(*tenant, *vigente))
        .map(|(id, _)| *id)
        .collect()
}

async fn settle() {
    let until = Instant::now() + Duration::from_secs(30);
    while filter_membership_builds_pending() || filter_membership_carry_pending() {
        assert!(Instant::now() < until, "a background build never settled");
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
}

fn recomputed() -> u64 {
    filter_membership_paths().3
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn one_background_build_answers_every_statement_and_every_value() {
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let mut writer = WriterSession::open(store, paths()).await.unwrap();
    let mut docs = BTreeMap::new();
    for n in 0..4_000usize {
        let id = NodeId::new();
        // Skewed like the load test's tenants: low values are common.
        let tenant = (n * n) % TENANTS;
        let vigente = n % 3 == 0;
        writer
            .upsert_node(LABEL, id, &record(tenant, vigente))
            .unwrap();
        docs.insert(id, (tenant, vigente));
    }
    writer.commit_batch().await.unwrap();
    writer.flush(schema()).await.unwrap();
    let long = Duration::from_secs(30);

    // 1. Sixteen first statements for sixteen tenant values, each with a
    //    deadline far shorter than the (slowed) column pass: all time out,
    //    the pass runs once, keeps going after them, and its partition then
    //    answers every one of the 64 values without another read.
    // The pass is slowed by 5 s, so "the statements did not wait for it" is
    // read from the pass's own counters (it had not finished when they all
    // returned) rather than from a wall-clock bound a loaded machine crosses.
    set_filter_membership_builds_for_tests(Some(true), None, 5_000);
    let before = filter_membership_builds();
    let recomputed_before = recomputed();
    let started = Instant::now();
    let statements = (0..16)
        .map(|tenant| {
            let writer = &writer;
            async move { answer(writer, &tenant_filter(tenant), Duration::from_millis(300)).await }
        })
        .collect::<Vec<_>>();
    let results = futures::future::join_all(statements).await;
    let returned = filter_membership_builds();
    assert_eq!(
        (returned.partitions_built, returned.completed),
        (before.partitions_built, before.completed),
        "the statements waited for the column pass ({:?}): {returned:?}",
        started.elapsed()
    );
    assert!(
        started.elapsed() < Duration::from_millis(4_500),
        "the statements waited past their deadline: {:?}",
        started.elapsed()
    );
    for (tenant, result) in results.into_iter().enumerate() {
        assert!(
            matches!(result, Err(ExecError::Timeout)),
            "tenant {tenant}: {result:?}"
        );
    }
    let during = filter_membership_builds();
    assert_eq!(during.waits_timed_out - before.waits_timed_out, 16);
    settle().await;
    let after = filter_membership_builds();
    assert_eq!(
        after.partitions_built - before.partitions_built,
        1,
        "one column pass for all values: {after:?}"
    );
    assert_eq!(recomputed() - recomputed_before, 1, "one column read");
    set_filter_membership_builds_for_tests(Some(true), None, 0);
    let served_before = filter_membership_builds();
    for tenant in 0..TENANTS {
        let got = answer(&writer, &tenant_filter(tenant), long)
            .await
            .unwrap_or_else(|error| panic!("tenant {tenant}: {error}"));
        let want = model_ids(&docs, |t, _| t == tenant);
        assert_eq!(got.as_deref(), Some(want.as_slice()), "tenant {tenant}");
    }
    let served = filter_membership_builds();
    assert_eq!(
        recomputed() - recomputed_before,
        1,
        "no read after the partition"
    );
    assert_eq!(
        served.partitions_built, served_before.partitions_built,
        "no second partition"
    );
    // An IN over several values comes from the same partition.
    let got = answer(&writer, &tenants_in(&[1, 4, 9, 63]), long)
        .await
        .unwrap();
    let want = model_ids(&docs, |t, _| [1, 4, 9, 63].contains(&t));
    assert_eq!(got.as_deref(), Some(want.as_slice()), "IN filter");
    assert_eq!(recomputed() - recomputed_before, 1, "IN read nothing");
    assert_eq!(
        pool().reserved_bytes(),
        0,
        "builds returned their reservations"
    );

    // 2. A filter that is not one equality group (two conjuncts) is built
    //    whole, once, and kept.
    let both = RuntimeValue::Map(
        [
            ("tenant".to_string(), RuntimeValue::String("t04".into())),
            ("vigente".to_string(), RuntimeValue::Bool(true)),
        ]
        .into_iter()
        .collect(),
    );
    let before_both = recomputed();
    for round in 0..3 {
        let got = answer(&writer, &both, long).await.unwrap();
        let want = model_ids(&docs, |t, v| t == 4 && v);
        assert_eq!(got.as_deref(), Some(want.as_slice()), "conjunction {round}");
    }
    assert_eq!(recomputed() - before_both, 1, "built once, then kept");

    // 3. A new flushed corpus: a statement joins nothing old; the kept
    //    partition is carried forward through the patch of the new rows,
    //    and answers stay exact.
    let changed = docs.keys().copied().take(40).collect::<Vec<_>>();
    for id in changed {
        let entry = docs.get_mut(&id).unwrap();
        entry.0 = (entry.0 + 1) % TENANTS;
        writer
            .upsert_node(LABEL, id, &record(entry.0, entry.1))
            .unwrap();
    }
    writer.commit_batch().await.unwrap();
    writer.flush(schema()).await.unwrap();
    for tenant in [0, 1, 2, 17] {
        let got = answer(&writer, &tenant_filter(tenant), long).await.unwrap();
        let want = model_ids(&docs, |t, _| t == tenant);
        assert_eq!(
            got.as_deref(),
            Some(want.as_slice()),
            "after flush {tenant}"
        );
    }
    settle().await;

    // 4. A kept set whose carry runs far past the carry wait: the statement
    //    answers from a background build of the new corpus instead of
    //    reading the column itself, and within its deadline.
    set_filter_membership_carry_for_tests(Some(50), Some(400), None, 4_000, false);
    let changed = docs.keys().copied().skip(100).take(20).collect::<Vec<_>>();
    for id in changed {
        let entry = docs.get_mut(&id).unwrap();
        entry.1 = !entry.1;
        writer
            .upsert_node(LABEL, id, &record(entry.0, entry.1))
            .unwrap();
    }
    writer.commit_batch().await.unwrap();
    writer.flush(schema()).await.unwrap();
    let deadline = Duration::from_millis(2_500);
    let before_deferred = filter_membership_builds();
    let started = Instant::now();
    let got = answer(&writer, &both, deadline).await.unwrap();
    assert!(started.elapsed() < deadline);
    let want = model_ids(&docs, |t, v| t == 4 && v);
    assert_eq!(got.as_deref(), Some(want.as_slice()), "deferred carry");
    assert!(
        filter_membership_builds().started > before_deferred.started,
        "the deferred statement went through a build"
    );
    settle().await;
    set_filter_membership_carry_for_tests(None, None, None, 0, false);

    // 5. Over its value cap (ten regions, cap four) a partition is
    //    abandoned and the value is read on its own, exactly.
    set_filter_membership_builds_for_tests(Some(true), Some(4), 0);
    let before_cap = filter_membership_builds();
    let got = answer(&writer, &region_filter(5), long).await.unwrap();
    let want = model_ids(&docs, |t, _| t % 10 == 5);
    assert_eq!(got.as_deref(), Some(want.as_slice()), "over the cap");
    settle().await;
    let after_cap = filter_membership_builds();
    assert_eq!(
        after_cap.partitions_abandoned - before_cap.partitions_abandoned,
        1
    );

    // 6. Background builds off (3.7): every first sighting reads itself.
    set_filter_membership_builds_for_tests(Some(false), None, 0);
    let before_off = filter_membership_builds();
    let read_before = recomputed();
    answer(&writer, &region_filter(6), long).await.unwrap();
    answer(&writer, &region_filter(7), long).await.unwrap();
    assert_eq!(filter_membership_builds().started, before_off.started);
    assert_eq!(recomputed() - read_before, 2, "one read per value");

    // 7. A namespace that closes cancels its queued and running builds.
    //    With the refusal contract and the warm-up report: a statement whose deadline passes while it
    //    waits on the build leaves a warming note on its trace (the server
    //    answers a retryable 503 `warming`, not a 504), and the build is
    //    listed in the namespace's `/v0/health` without holding readiness.
    set_filter_membership_builds_for_tests(Some(true), None, 5_000);
    let before_cancel = filter_membership_builds();
    let flag = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let statement = namidb_storage::op_timing::register_statement(&flag);
    let waiter = namidb_storage::cancel::with_cancel_flag(
        Arc::clone(&flag),
        answer(&writer, &region_filter(8), Duration::from_millis(200)),
    )
    .await;
    assert!(matches!(waiter, Err(ExecError::Timeout)), "{waiter:?}");
    let note = statement
        .trace()
        .stop()
        .expect("the wait on the shared build is noted");
    assert_eq!(note.kind, namidb_storage::op_timing::StopKind::Warming);
    assert_eq!(note.what, "filter_sets");
    assert!(
        namidb_storage::warm_status::shared_builds(paths().namespace_prefix().as_ref())
            .iter()
            .any(|build| build.what == "filter_sets" && !build.before_ready),
        "the running build is listed in the namespace's health"
    );
    drop(statement);
    cancel_filter_membership_carries(paths().namespace_prefix().as_ref());
    settle().await;
    let after_cancel = filter_membership_builds();
    assert!(
        after_cancel.cancelled > before_cancel.cancelled,
        "{before_cancel:?} -> {after_cancel:?}"
    );

    // 8. The open-time warm-up builds nothing without a vector index.
    set_filter_membership_builds_for_tests(None, None, 0);
    let warmed = warm_filter_partitions(&writer.snapshot()).await;
    assert_eq!((warmed.built, warmed.failed), (0, 0));
}
