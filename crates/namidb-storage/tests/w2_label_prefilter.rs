//! 3.8 W2 (A'): an equality lookup of one label drops the candidates the
//! per-SST label sidecars prove belong to other labels before confirming the
//! rest by their records. The answer must be exactly the one without the
//! prefilter: a node posted by an SST that does not hold it under the label
//! (the label was added later, in another SST or in the memtable) is kept,
//! deleted and re-keyed nodes stay out, and the views variant (fix A)
//! returns the same nodes.

use std::collections::BTreeMap;
use std::sync::Arc;

use namidb_core::id::{NamespaceId, NodeId};
use namidb_core::schema::{DataType, LabelDef, PropertyDef, Schema, SchemaBuilder};
use namidb_core::value::Value;
use namidb_storage::{
    equality_label_prefilter_stats, set_equality_label_prefilter_for_tests, NamespacePaths,
    NodeWriteRecord, WriterSession,
};
use object_store::memory::InMemory;
use object_store::ObjectStore;

fn record(k: Value) -> NodeWriteRecord {
    NodeWriteRecord {
        properties: BTreeMap::from([("k".to_string(), k)]),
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

fn labels(names: &[&str]) -> Vec<String> {
    names.iter().map(|name| name.to_string()).collect()
}

#[tokio::test]
async fn label_prefilter_keeps_the_answer_and_drops_other_label_twins() {
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let paths = NamespacePaths::new("tenants", NamespaceId::new("w2-prefilter").unwrap());
    let mut w = WriterSession::open(store, paths).await.unwrap();
    let mut persons = Vec::new();
    let mut events = Vec::new();
    // SST 1: Person and Event share the keys 0..200.
    for k in 0..200i64 {
        let p = NodeId::new();
        let e = NodeId::new();
        w.upsert_node("Person", p, &record(Value::I64(k))).unwrap();
        w.upsert_node("Event", e, &record(Value::I64(k))).unwrap();
        persons.push(p);
        events.push(e);
    }
    w.commit_batch().await.unwrap();
    w.flush(schema()).await.unwrap();
    // SST 2: Event 10 also becomes a Person (posted by SST 1 without the
    // label); Person 20 is deleted; Person 21 re-keyed; Person 22 loses the
    // label.
    w.upsert_node_with_labels(
        labels(&["Event", "Person"]),
        events[10],
        &record(Value::I64(10)),
    )
    .unwrap();
    w.tombstone_node("Person", persons[20]).unwrap();
    w.upsert_node("Person", persons[21], &record(Value::I64(5021)))
        .unwrap();
    w.upsert_node("Event", persons[22], &record(Value::I64(22)))
        .unwrap();
    w.commit_batch().await.unwrap();
    w.flush(schema()).await.unwrap();
    // Memtable: Event 30 becomes a Person; a new Person takes key 21.
    w.upsert_node_with_labels(
        labels(&["Event", "Person"]),
        events[30],
        &record(Value::I64(30)),
    )
    .unwrap();
    let fresh = NodeId::new();
    w.upsert_node("Person", fresh, &record(Value::I64(21)))
        .unwrap();
    w.commit_batch().await.unwrap();

    let values: Vec<Value> = (0..220i64)
        .map(Value::I64)
        .chain([Value::F64(10.0), Value::I64(5021), Value::F64(30.5)])
        .collect();
    let keep = |_: &namidb_storage::read::NodeView| true;
    let snapshot = w.snapshot();
    // rW12-1: request-path label reads are off by default; this test checks
    // the drop rule itself, so it has the first lookup read the sidecars
    // (rw12_label_prefilter_gate.rs covers the default route).
    namidb_storage::set_equality_label_prefilter_paged_for_tests(Some(true));
    let mut answers = Vec::new();
    for prefilter in [false, true] {
        set_equality_label_prefilter_for_tests(Some(prefilter));
        let before = equality_label_prefilter_stats();
        let mut ids = snapshot
            .indexed_node_ids_by_property_values_capped_where(
                "Person",
                "k",
                &values,
                usize::MAX,
                &keep,
            )
            .await
            .unwrap()
            .expect("indexed");
        ids.sort();
        let mut views: Vec<NodeId> = snapshot
            .indexed_nodes_by_property_values_capped_where(
                "Person",
                "k",
                &values,
                usize::MAX,
                &keep,
            )
            .await
            .unwrap()
            .expect("indexed")
            .into_iter()
            .map(|view| view.id)
            .collect();
        views.sort();
        let after = equality_label_prefilter_stats();
        set_equality_label_prefilter_for_tests(None);
        assert_eq!(ids, views, "prefilter {prefilter}");
        if prefilter {
            // The Event twins (other than 10, 22 and 30) are dropped unread.
            assert!(
                after.dropped - before.dropped >= 2 * 190,
                "{before:?} {after:?}"
            );
        }
        answers.push(ids);
    }
    assert_eq!(answers[0], answers[1]);
    let ids = &answers[1];
    for wanted in [events[10], events[30], fresh, persons[0], persons[21]] {
        assert!(ids.contains(&wanted), "{wanted:?}");
    }
    for unwanted in [persons[20], persons[22], events[0], events[11]] {
        assert!(!ids.contains(&unwanted), "{unwanted:?}");
    }
    // 200 Person keys - 20 deleted - 22 unlabelled + Event 10 and 30, with
    // 21 now the fresh node and persons[21] answering 5021.
    assert_eq!(ids.len(), 200 - 2 + 2 + 1);
    namidb_storage::set_equality_label_prefilter_paged_for_tests(None);

    // One key at a time takes the single-value route.
    for prefilter in [false, true] {
        set_equality_label_prefilter_for_tests(Some(prefilter));
        for (k, mut expect) in [
            (10i64, vec![persons[10], events[10]]),
            (11, vec![persons[11]]),
            (22, vec![]),
        ] {
            expect.sort();
            let mut ids = snapshot
                .indexed_node_ids_by_property_value("Person", "k", &Value::I64(k))
                .await
                .unwrap()
                .expect("indexed");
            ids.sort();
            assert_eq!(ids, expect, "k {k} prefilter {prefilter}");
        }
        set_equality_label_prefilter_for_tests(None);
    }
}
