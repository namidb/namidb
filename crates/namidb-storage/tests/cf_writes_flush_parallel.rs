//! 3.6 cf-writes (WP-3): a commit that writes a parallel relationship of a
//! maintained type moves that type's `last_seq` in the manifest; an off-lock
//! flush being built meanwhile still installs (it used to be superseded by
//! every such commit, and after a few attempts redone under the writer
//! lock). The newer `last_seq` survives the install, and nothing is lost.

use std::collections::BTreeMap;
use std::sync::Arc;

use namidb_core::id::{NamespaceId, NodeId};
use namidb_core::value::Value;
use namidb_storage::{
    BackgroundFlushInstall, EdgeWriteRecord, NamespacePaths, NodeWriteRecord, WriterSession,
};
use object_store::memory::InMemory;
use object_store::ObjectStore;

fn record(w: i64) -> EdgeWriteRecord {
    EdgeWriteRecord {
        properties: BTreeMap::from([("w".to_string(), Value::I64(w))]),
        schema_version: 1,
    }
}

fn last_seq(writer: &WriterSession) -> Option<u64> {
    writer
        .snapshot()
        .manifest()
        .manifest
        .parallel_edge_meta
        .get("R")
        .map(|meta| meta.last_seq)
}

/// Relationships of the pair, read two ways (row expansion and the
/// type count, which uses the multiplicity metadata once flushed).
async fn relationships(writer: &WriterSession, a: NodeId, b: NodeId) -> (usize, u64) {
    let snap = writer.snapshot();
    (
        snap.lookup_edge_instances_via_sst("R", a, b)
            .await
            .unwrap()
            .len(),
        snap.count_edge_type("R").await.unwrap(),
    )
}

#[tokio::test]
async fn a_parallel_write_during_a_background_flush_does_not_supersede_it() {
    std::env::remove_var("NAMIDB_PARALLEL_EDGES");
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let paths = NamespacePaths::new("tenants", NamespaceId::new("cf-writes-flush-par").unwrap());
    let mut w = WriterSession::open(Arc::clone(&store), paths.clone())
        .await
        .unwrap();
    let (a, b) = (NodeId::new(), NodeId::new());
    for id in [a, b] {
        w.upsert_node("A", id, &NodeWriteRecord::default()).unwrap();
    }
    w.commit_batch().await.unwrap();
    // Two relationships on one pair: R is parallel and maintained.
    for i in 0..2 {
        w.create_edge("R", a, b, &record(i), false).await.unwrap();
    }
    w.commit_batch().await.unwrap();
    let flagged = last_seq(&w).expect("R is maintained by this build");

    let ticket = w.begin_background_flush().await.unwrap().unwrap();
    // Meanwhile: one more relationship on the pair (a reserved row of R)
    // and a plain node, each in its own commit.
    let (_, ordinal) = w.create_edge("R", a, b, &record(2), false).await.unwrap();
    assert_eq!(ordinal, 2);
    w.commit_batch().await.unwrap();
    let moved = last_seq(&w).unwrap();
    assert!(
        moved > flagged,
        "the commit moved last_seq: {flagged} -> {moved}"
    );
    w.upsert_node("A", NodeId::new(), &NodeWriteRecord::default())
        .unwrap();
    w.commit_batch().await.unwrap();

    let built = ticket.build().await.unwrap();
    let outcome = w.install_background_flush(built).await.unwrap();
    assert!(
        matches!(outcome, BackgroundFlushInstall::Installed(_)),
        "superseded by a last_seq move"
    );
    assert_eq!(
        last_seq(&w),
        Some(moved),
        "the install keeps the newer last_seq"
    );
    assert_eq!(relationships(&w, a, b).await, (3, 3));

    drop(w);
    namidb_storage::prune_shared_caches(&paths);
    let reopened = WriterSession::open(store, paths).await.unwrap();
    assert_eq!(relationships(&reopened, a, b).await, (3, 3));
    assert_eq!(last_seq(&reopened), Some(moved));
    assert_eq!(reopened.snapshot().scan_label("A").await.unwrap().len(), 3);
}
