//! 3.8 (S9, review rS89-5): in a replica process a follower that replaces
//! its private node-view cache keeps its whole part of the node-view share.
//!
//! The replacement cache used to be sized while the old one was still held
//! (by the follower state and the published snapshot), so a lone follower
//! got half the share; only a governor tick sized it back, and with
//! `NAMIDB_CACHE_ELASTIC=off`, `NAMIDB_CACHE_IDLE_SECS=0` and
//! `NAMIDB_NODE_CACHE_DEAD_SWEEP_SECS=0` the governor thread never started,
//! so it stayed at half for good. No governor thread runs in this test.
//!
//! The publish drops the superseded snapshot (which holds the old cache) on
//! the background drop thread, so every check first waits for that queue to
//! drain: before the fix the old cache was then gone and the new one stayed
//! at half the share; an assertion made before the drain could still count
//! both halves and pass.
//!
//! Sets the process-wide replica flag: its own test binary.

use std::collections::BTreeMap;
use std::sync::Arc;

use object_store::memory::InMemory;
use object_store::ObjectStore;
use uuid::Uuid;

use namidb_core::{NamespaceId, NodeId, Value};
use namidb_storage::follower::{
    private_node_cache_bytes, request_cache_shed, Follower, FollowerOptions,
};
use namidb_storage::{
    deferred_drop, set_replica_process, shared_cache_capacities, NamespacePaths, NodeWriteRecord,
    WriterSession,
};

async fn write_one(writer: &mut WriterSession, name: &str) {
    let mut properties = BTreeMap::new();
    properties.insert("name".to_string(), Value::Str(name.to_string()));
    let record = NodeWriteRecord {
        properties,
        schema_version: 0,
        ..Default::default()
    };
    writer
        .upsert_node_with_labels(
            vec!["Person".to_string()],
            NodeId::from_uuid(Uuid::now_v7()),
            &record,
        )
        .unwrap();
    writer.commit_batch().await.unwrap();
}

/// Wait until the drop thread has dropped every value handed to it so far.
fn drain_deferred_drops() {
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
    loop {
        let (deferred, _, dropped) = deferred_drop::stats();
        if dropped >= deferred {
            return;
        }
        assert!(
            std::time::Instant::now() < deadline,
            "drop thread stuck: {deferred} deferred, {dropped} dropped"
        );
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
}

#[tokio::test]
async fn a_lone_follower_keeps_its_share_after_replacing_its_node_view_cache() {
    set_replica_process(true);
    let share = shared_cache_capacities().node_view_capacity_bytes();
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let paths = NamespacePaths::new("tenants", NamespaceId::new("solo").unwrap());
    let mut writer = WriterSession::open(store.clone(), paths.clone())
        .await
        .unwrap();
    write_one(&mut writer, "a").await;
    let options = FollowerOptions {
        read_caches: true,
        ..FollowerOptions::default()
    };
    let follower = Follower::open(store.clone(), paths, options).await.unwrap();
    assert_eq!(private_node_cache_bytes().0, share);

    // A memory-pressure shed replaces the cache on the next refresh.
    request_cache_shed();
    write_one(&mut writer, "b").await;
    follower.refresh().await.unwrap();
    drain_deferred_drops();
    assert_eq!(
        private_node_cache_bytes().0,
        share,
        "the lone follower kept its whole share after the shed"
    );

    // A statement holding the replaced cache keeps it counted (its views are
    // resident) while it runs; once it is done the share comes back on the
    // next sizing (a governor tick or the next replacement).
    let held = follower.snapshot();
    request_cache_shed();
    write_one(&mut writer, "c").await;
    follower.refresh().await.unwrap();
    drain_deferred_drops();
    let (while_held, _) = private_node_cache_bytes();
    assert!(while_held <= share, "never above the share: {while_held}");
    drop(held);
    request_cache_shed();
    write_one(&mut writer, "d").await;
    follower.refresh().await.unwrap();
    drain_deferred_drops();
    assert_eq!(private_node_cache_bytes().0, share);
    follower.close().await.unwrap();
}
