//! 3.8 (S8, review rS89-1): the background filter-set build queue is
//! bounded and drops work nobody waits for.
//!
//! - A flood of statements with filters never seen, each giving up at once,
//!   leaves nothing queued: a queued build whose last waiter left is dropped
//!   without reading, so after the statements return at most the builds
//!   already reading (`NAMIDB_FILTER_MEMBERSHIP_BUILDS_MAX`) complete a read.
//! - While statements do wait, no more than the per-namespace cap queue; the
//!   rest read their own set inside their deadline (3.7), and every answer
//!   is exact.
//! - A fresh filter after the flood answers as on an empty queue.
//!
//! Process-wide knobs: one test in this file.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::{Duration, Instant};

use namidb_core::id::{NamespaceId, NodeId};
use namidb_core::schema::{DataType, LabelDef, PropertyDef, Schema, SchemaBuilder};
use namidb_core::value::Value as CoreValue;
use namidb_query::{
    filter_membership_builds, filter_membership_builds_pending, filter_membership_ids_for_tests,
    filter_membership_paths, set_filter_membership_builds_for_tests,
    set_filter_membership_queue_for_tests, with_query_memory, ExecError, QueryMemoryBudget,
    QueryMemoryPool, RuntimeValue,
};
use namidb_storage::{NamespacePaths, NodeWriteRecord, WriterSession};
use object_store::memory::InMemory;
use object_store::ObjectStore;

const LABEL: &str = "Doc";
const ROWS: usize = 20_000;
const PER_NAMESPACE: usize = 6;
const SLOTS: u64 = 2;

fn schema() -> Schema {
    SchemaBuilder::new()
        .label(LabelDef {
            name: LABEL.into(),
            properties: vec![
                PropertyDef::new("tenant", DataType::Utf8, true).unwrap(),
                PropertyDef::new("region", DataType::Utf8, true).unwrap(),
            ],
        })
        .unwrap()
        .build()
}

fn tenant_of(n: usize) -> usize {
    n % 64
}

fn region_of(n: usize) -> usize {
    n % 10
}

fn record(n: usize) -> NodeWriteRecord {
    let mut properties = BTreeMap::new();
    properties.insert(
        "tenant".into(),
        CoreValue::Str(format!("t{:02}", tenant_of(n))),
    );
    properties.insert(
        "region".into(),
        CoreValue::Str(format!("r{}", region_of(n))),
    );
    NodeWriteRecord {
        properties,
        schema_version: 1,
        ..Default::default()
    }
}

fn op(name: &str, value: String) -> RuntimeValue {
    RuntimeValue::Map(
        [(name.to_string(), RuntimeValue::String(value))]
            .into_iter()
            .collect(),
    )
}

/// `{region: {gt: r<r>}, tenant: {lt: t<t>}}`: two range conjuncts, no
/// equality, so no partition and no seek: a filter build reads the columns.
fn range_filter(r: usize, t: usize) -> RuntimeValue {
    RuntimeValue::Map(
        [
            ("region".to_string(), op("gt", format!("r{r}"))),
            ("tenant".to_string(), op("lt", format!("t{t:02}"))),
        ]
        .into_iter()
        .collect(),
    )
}

fn pool() -> &'static Arc<QueryMemoryPool> {
    static POOL: std::sync::OnceLock<Arc<QueryMemoryPool>> = std::sync::OnceLock::new();
    POOL.get_or_init(|| Arc::new(QueryMemoryPool::new(1 << 30)))
}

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

async fn settle() {
    let started = Instant::now();
    while filter_membership_builds_pending() {
        assert!(
            started.elapsed() < Duration::from_secs(120),
            "builds never settled: {:?}",
            filter_membership_builds()
        );
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
}

fn recomputed() -> u64 {
    filter_membership_paths().3
}

#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
async fn the_build_queue_is_bounded_and_drops_builds_nobody_waits_for() {
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let paths = NamespacePaths::new("tenants", NamespaceId::new("filter-queue").unwrap());
    let mut writer = WriterSession::open(store, paths).await.unwrap();
    let mut ids = Vec::with_capacity(ROWS);
    for n in 0..ROWS {
        let id = NodeId::new();
        writer.upsert_node(LABEL, id, &record(n)).unwrap();
        ids.push(id);
    }
    writer.commit_batch().await.unwrap();
    writer.flush(schema()).await.unwrap();
    let model = |r: usize, t: usize| {
        let mut want = (0..ROWS)
            .filter(|&n| region_of(n) > r && tenant_of(n) < t)
            .map(|n| ids[n])
            .collect::<Vec<_>>();
        want.sort_unstable();
        want
    };
    set_filter_membership_builds_for_tests(Some(true), None, 0);
    set_filter_membership_queue_for_tests(Some(64), Some(PER_NAMESPACE));

    // 1. 400 statements, each with a filter never seen, each giving up
    //    after 1 ms. Nobody waits once they return: the queued builds are
    //    dropped, and only builds already reading may finish their read.
    let before = filter_membership_builds();
    let filters = (0..10)
        .flat_map(|r| (0..40).map(move |t| (r, t)))
        .collect::<Vec<_>>();
    let flood_filters = filters
        .iter()
        .map(|&(r, t)| range_filter(r, t))
        .collect::<Vec<_>>();
    let started = Instant::now();
    let results = futures::future::join_all(
        flood_filters
            .iter()
            .map(|filter| answer(&writer, filter, Duration::from_millis(1))),
    )
    .await;
    let flood = started.elapsed();
    let recomputed_after_flood = recomputed();
    assert!(
        results
            .iter()
            .all(|result| matches!(result, Err(ExecError::Timeout))),
        "every statement gave up"
    );
    settle().await;
    let drained = filter_membership_builds();
    eprintln!(
        "flood of {} returned in {flood:?}; builds started {}, refused {}, cancelled {}, \
         completed {}; column reads after the statements returned {}",
        filters.len(),
        drained.started - before.started,
        drained.refused - before.refused,
        drained.cancelled - before.cancelled,
        drained.completed - before.completed,
        recomputed() - recomputed_after_flood,
    );
    assert_eq!((drained.queued_now, drained.reading_now), (0, 0));
    assert!(
        recomputed() - recomputed_after_flood <= SLOTS,
        "only builds already reading finish once every statement has gone: {} reads",
        recomputed() - recomputed_after_flood
    );
    assert!(
        drained.cancelled - before.cancelled > 0,
        "abandoned queued builds are dropped: {drained:?}"
    );
    assert_eq!(pool().reserved_bytes(), 0);

    // 2. 40 statements with new filters that do wait: at most the
    //    per-namespace cap queue at once, the others read their own set
    //    (refused), and every answer is exact.
    let before = filter_membership_builds();
    let combos = (0..4)
        .flat_map(|r| (41..51).map(move |t| (r, t)))
        .collect::<Vec<_>>();
    let watch = {
        let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let peak = Arc::new(std::sync::atomic::AtomicU64::new(0));
        let (stop2, peak2) = (stop.clone(), peak.clone());
        let handle = tokio::spawn(async move {
            while !stop2.load(std::sync::atomic::Ordering::Relaxed) {
                peak2.fetch_max(
                    filter_membership_builds().queued_now,
                    std::sync::atomic::Ordering::Relaxed,
                );
                tokio::time::sleep(Duration::from_millis(1)).await;
            }
        });
        (stop, peak, handle)
    };
    let combo_filters = combos
        .iter()
        .map(|&(r, t)| range_filter(r, t))
        .collect::<Vec<_>>();
    let results = futures::future::join_all(
        combo_filters
            .iter()
            .map(|filter| answer(&writer, filter, Duration::from_secs(60))),
    )
    .await;
    watch.0.store(true, std::sync::atomic::Ordering::Relaxed);
    watch.2.await.unwrap();
    for (&(r, t), result) in combos.iter().zip(results) {
        let got = result.unwrap_or_else(|error| panic!("r{r} t{t}: {error}"));
        assert_eq!(got, Some(model(r, t)), "r{r} t{t}");
    }
    settle().await;
    let after = filter_membership_builds();
    let peak = watch.1.load(std::sync::atomic::Ordering::Relaxed);
    eprintln!(
        "40 waiting statements: builds started {}, refused {}, peak queued {peak}",
        after.started - before.started,
        after.refused - before.refused
    );
    assert!(
        peak <= PER_NAMESPACE as u64,
        "queued builds stay within the per-namespace cap: peak {peak}"
    );
    assert_eq!(
        (after.started - before.started) + (after.refused - before.refused),
        combos.len() as u64,
        "each statement either started a build or read its own set: {before:?} -> {after:?}"
    );
    assert!(
        after.refused > before.refused,
        "past the cap statements read their own set: {after:?}"
    );

    // 3. A filter never seen after all this answers like on an empty queue.
    let started = Instant::now();
    let got = answer(&writer, &range_filter(7, 63), Duration::from_secs(30))
        .await
        .unwrap();
    assert_eq!(got, Some(model(7, 63)));
    eprintln!("fresh filter after the flood: {:?}", started.elapsed());
    settle().await;
    assert_eq!(pool().reserved_bytes(), 0);
    set_filter_membership_queue_for_tests(None, None);
    set_filter_membership_builds_for_tests(None, None, 0);
}
