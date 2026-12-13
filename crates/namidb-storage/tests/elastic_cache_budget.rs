//! 3.8 elastic cache budget, end to end on the process-wide caches: a
//! node-view tier that fills and keeps missing borrows the free room of the
//! idle graph-topology (CSR) and decoded-text tiers, never below their
//! floors; the tiers inside `NAMIDB_CACHE_MAX_BYTES` still add up to the
//! plan; nothing moves once the misses stop; idle views are evicted down to
//! the floor while the ones in use stay; a partial reclaim sheds bytes and
//! keeps the targets. One test in its own binary, so no other test moves
//! the process-wide caches or the idle epoch while it runs.

use namidb_core::{NodeId, Value};
use namidb_storage::cache_governor::{
    self, cache_governor_stats, effective_capacity, target_bytes, ElasticTier,
};
use namidb_storage::node_cache::{shared_node_cache, NodeCacheKey};
use namidb_storage::read::NodeView;
use namidb_storage::{cache_tiers, shared_cache_capacities, TierBudget};
use uuid::Uuid;

const NS: &str = "tenants/elastic";

fn nid(i: u64) -> NodeId {
    NodeId::from_uuid(Uuid::from_bytes(
        ((i as u128 + 1) << 64 | 0x5e5e).to_be_bytes(),
    ))
}

fn view(i: u64) -> NodeView {
    let mut properties = std::collections::BTreeMap::new();
    properties.insert("name".to_string(), Value::Str(format!("person-{i:08}")));
    NodeView {
        id: nid(i),
        labels: std::collections::BTreeSet::from(["Person".to_string()]).into(),
        properties: properties.into(),
        lsn: 1,
        schema_version: 1,
    }
}

fn key(i: u64) -> NodeCacheKey {
    NodeCacheKey::new(NS, 1, "Person", nid(i))
}

fn inside_sum() -> usize {
    cache_tiers()
        .iter()
        .filter(|tier| tier.budget == TierBudget::CacheMax)
        .map(|tier| tier.capacity_bytes)
        .sum()
}

#[test]
fn tiers_lend_and_borrow_inside_the_maximum_and_idle_entries_age_out() {
    // 64 MiB: node views get a quarter, the CSR tier most of what is left.
    std::env::set_var("NAMIDB_CACHE_MAX_BYTES", (64usize << 20).to_string());
    let plan = shared_cache_capacities();
    let nodes = shared_node_cache().expect("node views on by default");
    let node_base = plan.node_view_capacity_bytes();
    let adjacency_base = plan.adjacency_capacity_bytes();
    assert!(node_base > 0 && adjacency_base > 0);
    assert_eq!(inside_sum(), plan.total_capacity_bytes());
    assert_eq!(target_bytes(ElasticTier::NodeViews), None);

    // Fill the node views, then keep missing: hungry every tick.
    let mut next = 0u64;
    for _ in 0..40 {
        while nodes.used_bytes() * 100 < nodes.capacity_bytes() * 95 {
            nodes.insert(key(next), Some(view(next)));
            next += 1;
        }
        for miss in 0..2_000u64 {
            assert!(nodes.get(&key(u64::MAX / 2 + miss)).is_none());
        }
        cache_governor::run_ticks_for_tests(1);
    }
    let node_target = target_bytes(ElasticTier::NodeViews).expect("governed");
    let adjacency_target = effective_capacity(ElasticTier::Adjacency, adjacency_base);
    assert!(node_target > node_base, "{node_target} <= {node_base}");
    assert_eq!(nodes.capacity_bytes(), node_target);
    assert!(adjacency_target < adjacency_base);
    assert!(adjacency_target >= adjacency_base / 4, "floor kept");
    assert!(nodes.used_bytes() > node_base, "the borrowed room is used");
    assert!(inside_sum() <= plan.total_capacity_bytes());
    assert_eq!(
        inside_sum(),
        plan.total_capacity_bytes(),
        "no idle pool yet"
    );
    let stats = cache_governor_stats();
    assert!(stats.moves > 0 && stats.moved_bytes as usize >= node_target - node_base);

    // No misses: nothing moves.
    let before: Vec<Option<usize>> = ElasticTier::ALL.iter().map(|t| target_bytes(*t)).collect();
    cache_governor::run_ticks_for_tests(5);
    let after: Vec<Option<usize>> = ElasticTier::ALL.iter().map(|t| target_bytes(*t)).collect();
    assert_eq!(before, after);

    // Idle ageing: four sweeps with a few views read between them, then
    // one more: the views not read for five sweeps go, down to the floor.
    let kept: Vec<u64> = (0..64).collect();
    for _ in 0..5 {
        for i in &kept {
            assert!(nodes.get(&key(*i)).is_some());
        }
        cache_governor::run_idle_sweep_for_tests();
    }
    let floor = node_base / 4;
    let used = nodes.used_bytes();
    assert!(used <= floor + 64 * 4096, "{used} > floor {floor}");
    assert!(used >= floor.saturating_sub(4096), "{used} < floor {floor}");
    for i in &kept {
        assert!(nodes.get(&key(*i)).is_some(), "a view in use stays");
    }
    assert!(cache_governor_stats().idle_entries > 0);

    // Partial reclaim: half of what is held goes, the target stays.
    let held = nodes.used_bytes();
    let released = cache_governor::shed(held / 2);
    assert!(released >= held / 4, "{released} of {held}");
    assert_eq!(nodes.capacity_bytes(), node_target);
    assert_eq!(cache_governor_stats().sheds, 1);
}
