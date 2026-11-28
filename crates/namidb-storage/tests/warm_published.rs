//! The published-state warmer follows a namespace's snapshot: a commit
//! (no new SST) costs nothing, a flush's new node SST is warmed once, and
//! the loop ends when the namespace is gone.
//!
//! One test function: it reads process-wide counters.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Duration;

use namidb_core::id::{NamespaceId, NodeId};
use namidb_core::schema::Schema;
use namidb_core::value::Value;
use namidb_storage::read::warm_published::{follow_published, manifest_sst_ids};
use namidb_storage::read::SnapshotCell;
use namidb_storage::{NamespacePaths, NodeWriteRecord, WriterSession};
use object_store::memory::InMemory;
use object_store::ObjectStore;

fn item(n: i64) -> NodeWriteRecord {
    let mut props: BTreeMap<String, Value> = BTreeMap::new();
    props.insert("n".into(), Value::I64(n));
    NodeWriteRecord {
        properties: props,
        schema_version: 1,
        ..Default::default()
    }
}

async fn wait_for(mut done: impl FnMut() -> bool) -> bool {
    for _ in 0..200 {
        if done() {
            return true;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    false
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn follows_published_snapshots_and_warms_only_new_ssts() {
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let paths = NamespacePaths::new("tenants", NamespaceId::new("warm-published").unwrap());
    let mut writer = WriterSession::open(store, paths).await.unwrap();
    writer.upsert_node("Item", NodeId::new(), &item(0)).unwrap();
    writer.commit_batch().await.unwrap();
    writer.flush(Schema::empty()).await.unwrap();

    let cell = Arc::new(SnapshotCell::new(writer.owned_snapshot()));
    let opened = cell.load();
    let known = manifest_sst_ids(&opened.manifest().manifest);
    let version = opened.manifest_version();
    drop(opened);
    let alive = Arc::new(std::sync::atomic::AtomicBool::new(true));
    let follower = {
        let cell = Arc::clone(&cell);
        let alive = Arc::clone(&alive);
        tokio::spawn(follow_published(
            move || {
                alive
                    .load(std::sync::atomic::Ordering::SeqCst)
                    .then(|| cell.load())
            },
            known,
            version,
        ))
    };

    // A commit publishes a new version without a new SST: no pass.
    let before = namidb_storage::cold_path::stats();
    writer.upsert_node("Item", NodeId::new(), &item(1)).unwrap();
    writer.commit_batch().await.unwrap();
    cell.store(writer.owned_snapshot());
    tokio::time::sleep(Duration::from_millis(2_500)).await;
    let after_commit = namidb_storage::cold_path::stats();
    assert_eq!(
        after_commit.published_passes, before.published_passes,
        "a commit adds no SST to warm"
    );

    // A flush publishes a node SST: one pass warms it.
    writer.flush(Schema::empty()).await.unwrap();
    cell.store(writer.owned_snapshot());
    assert!(
        wait_for(|| namidb_storage::cold_path::stats().published_passes > before.published_passes)
            .await,
        "the flush's SST is warmed"
    );
    let warmed = namidb_storage::cold_path::stats();
    assert!(warmed.published_node_ssts > before.published_node_ssts);
    assert_eq!(warmed.published_failed, before.published_failed);

    // Nothing new afterwards: no further pass.
    tokio::time::sleep(Duration::from_millis(2_500)).await;
    assert_eq!(
        namidb_storage::cold_path::stats().published_passes,
        warmed.published_passes
    );

    // The namespace goes away: the loop ends.
    alive.store(false, std::sync::atomic::Ordering::SeqCst);
    tokio::time::timeout(Duration::from_secs(5), follower)
        .await
        .expect("the follower ends once the namespace is gone")
        .unwrap();
}
