//! The label prefilter of equality candidates (3.8) is skipped for a lookup
//! with a single candidate: the confirm reads that record anyway when it
//! carries the label, so the filter could at most spare the read of one
//! record of another label, and it cost every point lookup a key, a
//! resident-set probe and three sets. Two or more candidates (an
//! other-label twin on the key) still go through it. The answers are the
//! ones without the prefilter in every case.
//!
//! One test per file: the prefilter counters and switches are process-wide.

use std::collections::BTreeMap;
use std::sync::Arc;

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

/// One SST: Person k in 0..50 and Event k in `event_offset..+50`.
async fn namespace(name: &str, event_offset: i64) -> WriterSession {
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let paths = NamespacePaths::new("tenants", NamespaceId::new(name).unwrap());
    let mut w = WriterSession::open(store, paths).await.unwrap();
    for k in 0..50 {
        w.upsert_node("Person", NodeId::new(), &record(k)).unwrap();
        w.upsert_node("Event", NodeId::new(), &record(event_offset + k))
            .unwrap();
    }
    w.commit_batch().await.unwrap();
    w.flush(schema()).await.unwrap();
    w
}

/// The Person ids with `k`, with the prefilter on or off, and the sum of
/// the prefilter's decision counters over the lookup.
async fn point(w: &WriterSession, k: i64, prefilter: bool) -> (Vec<NodeId>, u64) {
    set_equality_label_prefilter_for_tests(Some(prefilter));
    let before = equality_label_prefilter_stats();
    let mut ids = w
        .snapshot()
        .indexed_node_ids_by_property_value("Person", "k", &Value::I64(k))
        .await
        .unwrap()
        .expect("indexed");
    let after = equality_label_prefilter_stats();
    set_equality_label_prefilter_for_tests(None);
    ids.sort();
    let moved = |a: &EqualityLabelPrefilterStats, b: &EqualityLabelPrefilterStats| {
        (b.resident - a.resident) + (b.paged - a.paged) + (b.skipped - a.skipped)
    };
    (ids, moved(&before, &after))
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_single_candidate_point_lookup_skips_the_label_prefilter() {
    set_equality_label_prefilter_paged_for_tests(None);

    // 1. No twin on the key: one candidate, the prefilter is not consulted
    // and the answer is the one without it.
    let w = namespace("point-prefilter-single", 1_000_000).await;
    for k in [0_i64, 7, 49] {
        let (on, decisions) = point(&w, k, true).await;
        let (off, _) = point(&w, k, false).await;
        assert_eq!(on, off, "k {k}");
        assert_eq!(on.len(), 1, "k {k}");
        assert_eq!(
            decisions, 0,
            "k {k}: a single candidate went through the prefilter"
        );
    }

    // 2. An Event twin on every key: two candidates, the prefilter still
    // decides them (it keeps them while the label is not resident), and the
    // twin is never part of the answer.
    let w = namespace("point-prefilter-twins", 0).await;
    for k in [0_i64, 7, 49] {
        let (on, decisions) = point(&w, k, true).await;
        let (off, _) = point(&w, k, false).await;
        assert_eq!(on, off, "k {k}");
        assert_eq!(on.len(), 1, "k {k}");
        assert!(
            decisions >= 1,
            "k {k}: two candidates skipped the prefilter"
        );
    }
}
