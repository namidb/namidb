//! 3.8 (memory fix G): in a replica process the followers' private
//! node-view caches take the node-view tier's place inside
//! `NAMIDB_CACHE_MAX_BYTES`: no process-wide node-view cache is created,
//! the live private caches divide the share equally, a follower that
//! closes leaves its part to the others, and the tiers inside the maximum
//! still add up to the plan. One test in its own binary: it declares the
//! whole process a replica.

use std::collections::BTreeMap;
use std::sync::Arc;

use object_store::memory::InMemory;
use object_store::ObjectStore;
use uuid::Uuid;

use namidb_core::{NamespaceId, NodeId, Value};
use namidb_storage::follower::FollowerOptions;
use namidb_storage::follower::{private_node_cache_bytes, private_node_cache_share, Follower};
use namidb_storage::{
    cache_tiers, set_replica_process, shared_cache_capacities, NamespacePaths, NodeWriteRecord,
    TierBudget, WriterSession,
};

fn inside_sum() -> usize {
    cache_tiers()
        .iter()
        .filter(|tier| tier.budget == TierBudget::CacheMax)
        .map(|tier| tier.capacity_bytes)
        .sum()
}

#[tokio::test]
async fn follower_caches_share_the_node_view_tier_inside_the_maximum() {
    set_replica_process(true);
    assert!(namidb_storage::node_cache::shared_node_cache().is_none());
    let plan = shared_cache_capacities();
    let share = plan.node_view_capacity_bytes();
    assert!(share > 0);
    let tier = |name: &str| {
        cache_tiers()
            .into_iter()
            .find(|tier| tier.name == name)
            .expect(name)
    };
    assert_eq!(tier("node_views").capacity_bytes, 0);
    let replica = tier("replica_node_views");
    assert_eq!(replica.budget, TierBudget::CacheMax);
    assert_eq!(replica.capacity_bytes, share);
    assert_eq!(inside_sum(), plan.total_capacity_bytes());

    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let mut followers = Vec::new();
    for name in ["replica-a", "replica-b"] {
        let paths = NamespacePaths::new("tenants", NamespaceId::new(name).unwrap());
        let mut writer = WriterSession::open(store.clone(), paths.clone())
            .await
            .unwrap();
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
        let options = FollowerOptions {
            read_caches: true,
            ..FollowerOptions::default()
        };
        followers.push(Follower::open(store.clone(), paths, options).await.unwrap());
    }
    let (capacity, _) = private_node_cache_bytes();
    assert_eq!(private_node_cache_share(), share);
    assert!(
        capacity <= share && capacity + 2 > share,
        "{capacity} vs {share}"
    );
    assert_eq!(inside_sum(), plan.total_capacity_bytes());

    // One follower closes: at the next governor tick the other takes the
    // whole share.
    let closed = followers.pop().unwrap();
    closed.close().await.unwrap();
    drop(closed);
    namidb_storage::cache_governor::run_ticks_for_tests(1);
    let (capacity, _) = private_node_cache_bytes();
    assert_eq!(capacity, share);
}
