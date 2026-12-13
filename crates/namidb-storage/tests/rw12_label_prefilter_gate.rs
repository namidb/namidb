//! rW12-1: the label prefilter of equality candidates (3.8 W2, A') no longer
//! reads label sidecar pages in the request path by default. On a cold store
//! that read chain cost more dependent round trips than it saved, with or
//! without other-label twins (see `equality_label_prefilter_paged` in
//! read.rs). By default an SST whose label ids are not resident keeps its
//! candidates and has its label loaded in the background; once resident, the
//! next lookups drop the other-label twins without any read.
//! `NAMIDB_EQUALITY_LABEL_PREFILTER_PAGED=1` restores the request-path read.
//! The answers are the ones without the prefilter in every case.
//!
//! One test per file: the prefilter counters and switches are process-wide.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Duration;

use namidb_core::id::{NamespaceId, NodeId};
use namidb_core::schema::{DataType, LabelDef, PropertyDef, Schema, SchemaBuilder};
use namidb_core::value::Value;
use namidb_storage::read::EqualityLabelPrefilterStats;
use namidb_storage::{
    equality_label_prefilter_stats, set_equality_label_prefilter_for_tests,
    set_equality_label_prefilter_paged_for_tests, NamespacePaths, NodeWriteRecord, WriterSession,
};
use object_store::memory::InMemory;
use object_store::ObjectStore;

fn record(value: i64) -> NodeWriteRecord {
    NodeWriteRecord {
        properties: BTreeMap::from([("k".to_string(), Value::I64(value))]),
        schema_version: 1,
        ..Default::default()
    }
}

fn schema() -> Schema {
    let keyed = |label: &str| LabelDef {
        name: label.into(),
        properties: vec![PropertyDef::new("k", DataType::Int64, true)
            .unwrap()
            .with_unique(true)],
    };
    SchemaBuilder::new()
        .label(keyed("Person"))
        .unwrap()
        .label(keyed("Event"))
        .unwrap()
        .build()
}

/// One SST: Person k in 0..200 and Event k in `event_offset..+200`.
async fn namespace(name: &str, event_offset: i64) -> WriterSession {
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let paths = NamespacePaths::new("tenants", NamespaceId::new(name).unwrap());
    let mut w = WriterSession::open(store, paths).await.unwrap();
    for k in 0..200 {
        w.upsert_node("Person", NodeId::new(), &record(k)).unwrap();
        w.upsert_node("Event", NodeId::new(), &record(event_offset + k))
            .unwrap();
    }
    w.commit_batch().await.unwrap();
    w.flush(schema()).await.unwrap();
    w
}

/// Sorted Person ids with k in 0..100, with the prefilter on or off, and
/// how the prefilter's counters moved.
async fn lookup(w: &WriterSession, prefilter: bool) -> (Vec<NodeId>, EqualityLabelPrefilterStats) {
    let values: Vec<Value> = (0..100).map(Value::I64).collect();
    let keep = |_: &namidb_storage::read::NodeView| true;
    set_equality_label_prefilter_for_tests(Some(prefilter));
    let before = equality_label_prefilter_stats();
    let mut ids = w
        .snapshot()
        .indexed_node_ids_by_property_values_capped_where("Person", "k", &values, usize::MAX, &keep)
        .await
        .unwrap()
        .expect("indexed");
    let after = equality_label_prefilter_stats();
    set_equality_label_prefilter_for_tests(None);
    ids.sort();
    let delta = EqualityLabelPrefilterStats {
        resident: after.resident - before.resident,
        paged: after.paged - before.paged,
        skipped: after.skipped - before.skipped,
        dropped: after.dropped - before.dropped,
    };
    (ids, delta)
}

/// Repeat the lookup until its SST answers from resident label ids (the
/// background load landed), at most a few seconds.
async fn lookup_until_resident(w: &WriterSession) -> (Vec<NodeId>, EqualityLabelPrefilterStats) {
    for _ in 0..500 {
        let (ids, stats) = lookup(w, true).await;
        if stats.resident > 0 {
            return (ids, stats);
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    panic!("the background label load never landed");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn label_pages_are_not_read_in_the_request_path_by_default() {
    set_equality_label_prefilter_paged_for_tests(None);

    // 1. No twins (disjoint Event keys): no label read, same answer.
    let w = namespace("rw12-gate-free", 1_000_000).await;
    let (on, stats) = lookup(&w, true).await;
    let (off, _) = lookup(&w, false).await;
    assert_eq!(on, off);
    assert_eq!(on.len(), 100);
    assert_eq!(stats.paged, 0, "{stats:?}");
    assert_eq!(stats.dropped, 0, "{stats:?}");

    // 2. An Event twin on every key. The cold lookup reads no label pages
    // and confirms the twins by their records (as 3.7 did) ...
    let w = namespace("rw12-gate-twins", 0).await;
    let (on, stats) = lookup(&w, true).await;
    let (off, _) = lookup(&w, false).await;
    assert_eq!(on, off);
    assert_eq!(on.len(), 100);
    assert_eq!(stats.paged, 0, "{stats:?}");
    assert_eq!(stats.dropped, 0, "{stats:?}");
    assert_eq!(stats.skipped, 1, "{stats:?}");
    // ... and once the label is resident the twins are dropped unread.
    let (on, stats) = lookup_until_resident(&w).await;
    assert_eq!(on, off);
    assert_eq!(stats.paged, 0, "{stats:?}");
    assert_eq!(stats.dropped, 100, "{stats:?}");

    // 3. With NAMIDB_EQUALITY_LABEL_PREFILTER_PAGED=1 a cold batch reads the
    // label sidecar first and drops the twins on its first lookup.
    set_equality_label_prefilter_paged_for_tests(Some(true));
    let w = namespace("rw12-gate-paged", 0).await;
    let (on, stats) = lookup(&w, true).await;
    let (off, _) = lookup(&w, false).await;
    set_equality_label_prefilter_paged_for_tests(None);
    assert_eq!(on, off);
    assert_eq!(on.len(), 100);
    assert_eq!(stats.paged, 1, "{stats:?}");
    assert_eq!(stats.dropped, 100, "{stats:?}");
}
