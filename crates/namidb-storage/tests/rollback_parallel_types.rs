//! A rolled-back parallel relationship must not flag its type.
//!
//! Under group commit a failed statement is rolled back alone
//! (`rollback_staged_request`), and a discard with a sealed batch in flight
//! drops only the rows staged after the seal (`discard_after_seal`). Neither
//! may leave the type of a dropped parallel row pending: the next unrelated
//! commit would mark it in the manifest and raise the format stamp to 3,
//! which an older reader refuses, although no parallel row was committed.

use std::collections::BTreeMap;
use std::sync::Arc;

use namidb_core::id::{NamespaceId, NodeId};
use namidb_core::value::Value;
use namidb_storage::{EdgeWriteRecord, NamespacePaths, NodeWriteRecord, WriterSession};
use object_store::memory::InMemory;
use object_store::ObjectStore;

fn record(w: i64) -> EdgeWriteRecord {
    EdgeWriteRecord {
        properties: BTreeMap::from([("w".to_string(), Value::I64(w))]),
        schema_version: 1,
    }
}

async fn open(name: &str) -> WriterSession {
    // Parallel relationships are opt-in since the 3.6 review; every test in
    // this binary needs them, so the knob is set once and never cleared.
    std::env::set_var("NAMIDB_PARALLEL_EDGES", "1");
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let paths = NamespacePaths::new("tenants", NamespaceId::new(name).unwrap());
    WriterSession::open(store, paths).await.unwrap()
}

/// Two nodes and one committed `R` between them (format 2).
async fn seeded(name: &str) -> (WriterSession, NodeId, NodeId) {
    let mut w = open(name).await;
    let (a, b) = (NodeId::new(), NodeId::new());
    for id in [a, b] {
        w.upsert_node("A", id, &NodeWriteRecord::default()).unwrap();
    }
    let (_, ordinal) = w.create_edge("R", a, b, &record(1), false).await.unwrap();
    assert_eq!(ordinal, 0);
    w.commit_batch().await.unwrap();
    assert_stamp(&w, 2);
    (w, a, b)
}

fn assert_stamp(w: &WriterSession, expected: u32) {
    let manifest = w.snapshot().manifest().manifest.clone();
    let format = manifest.storage_format.clone().unwrap();
    assert_eq!(
        (format.version, format.min_reader_version),
        (expected, expected),
        "{format:?}"
    );
    assert_eq!(manifest.has_parallel_edges("R"), expected >= 3);
}

#[tokio::test]
async fn a_rolled_back_request_does_not_flag_its_parallel_type() {
    let (mut w, a, b) = seeded("rb-parallel-request").await;
    // An earlier group member survives the rollback.
    let survivor = NodeId::new();
    let first = w.begin_staged_request();
    w.upsert_node("X", survivor, &NodeWriteRecord::default())
        .unwrap();
    w.commit_staged_request();
    let _ = first;
    // The failed statement staged a second R between the same pair.
    let mark = w.begin_staged_request();
    let (_, ordinal) = w.create_edge("R", a, b, &record(2), false).await.unwrap();
    assert_eq!(ordinal, 1, "the second R is a parallel row");
    assert!(w.edge_type_has_parallel_rows("R"));
    w.rollback_staged_request(mark);
    assert!(!w.edge_type_has_parallel_rows("R"));
    // An unrelated commit keeps the store readable by the previous release.
    w.upsert_node("X", NodeId::new(), &NodeWriteRecord::default())
        .unwrap();
    w.commit_batch().await.unwrap();
    assert_stamp(&w, 2);
    assert_eq!(w.snapshot().scan_edge_type("R").await.unwrap().len(), 1);
    assert_eq!(w.snapshot().scan_label("X").await.unwrap().len(), 2);
}

#[tokio::test]
async fn a_rollback_keeps_an_earlier_members_parallel_type() {
    let (mut w, a, b) = seeded("rb-parallel-keep").await;
    // The first member's parallel R is good and must still be flagged.
    let first = w.begin_staged_request();
    let (_, ordinal) = w.create_edge("R", a, b, &record(2), false).await.unwrap();
    assert_eq!(ordinal, 1);
    w.commit_staged_request();
    let _ = first;
    let mark = w.begin_staged_request();
    w.upsert_node("X", NodeId::new(), &NodeWriteRecord::default())
        .unwrap();
    w.rollback_staged_request(mark);
    assert!(w.edge_type_has_parallel_rows("R"));
    w.commit_batch().await.unwrap();
    assert_stamp(&w, 3);
    assert_eq!(w.snapshot().scan_edge_type("R").await.unwrap().len(), 2);
}

#[tokio::test]
async fn a_discard_after_the_seal_does_not_flag_its_parallel_type() {
    let (mut w, a, b) = seeded("rb-parallel-sealed").await;
    w.upsert_node("X", NodeId::new(), &NodeWriteRecord::default())
        .unwrap();
    let wait = w.seal_commit().await.unwrap().expect("sealed");
    // Staged after the seal, then discarded.
    let (_, ordinal) = w.create_edge("R", a, b, &record(2), false).await.unwrap();
    assert_eq!(ordinal, 1);
    assert_eq!(w.discard_batch(), 1);
    drop(wait);
    w.settle_in_flight().await.unwrap();
    w.upsert_node("X", NodeId::new(), &NodeWriteRecord::default())
        .unwrap();
    w.commit_batch().await.unwrap();
    assert_stamp(&w, 2);
    assert_eq!(w.snapshot().scan_edge_type("R").await.unwrap().len(), 1);
}
