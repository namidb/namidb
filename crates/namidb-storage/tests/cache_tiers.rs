//! 3.7 per-tier cache metrics: after a workload that fills the projected
//! reads, the node views and the SST tiers, every registered tier reports
//! exactly its own accounting, the tiers inside `NAMIDB_CACHE_MAX_BYTES` add
//! up to the aggregate the memory guard uses, and the projected-read tier's
//! parts add up to the tier. One test in its own binary, so no other test
//! moves the process-wide caches while it reads them.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use object_store::memory::InMemory;
use object_store::ObjectStore;
use uuid::Uuid;

use namidb_core::{NamespaceId, NodeId, Schema, Value};
use namidb_storage::read::{
    projected_read_cache_bytes, projected_read_cache_capacity_bytes, projected_read_cache_counters,
    projected_read_cache_parts, set_projected_node_reads_for_tests, PROJECTED_READ_CACHE_PARTS,
};
use namidb_storage::{
    cache_tiers, shared_cache_capacities, shared_cache_usage_bytes, CacheTierStats, NamespacePaths,
    NodeWriteRecord, TierBudget, WriterSession,
};

fn nid(i: u64) -> NodeId {
    NodeId::from_uuid(Uuid::from_bytes(
        ((i as u128 + 1) << 64 | 0x7a7a).to_be_bytes(),
    ))
}

/// What each tier's own object says, read directly (not through the
/// registry), as `(capacity, resident, hits, misses, evictions)`.
fn own_accounting(name: &str) -> (usize, usize, Option<u64>, Option<u64>, Option<u64>) {
    let plan = shared_cache_capacities();
    let sst = namidb_storage::shared_sst_cache();
    let sst_usize = |f: fn(&namidb_storage::SstCache) -> usize| sst.as_ref().map_or(0, f);
    let sst_u64 = |f: fn(&namidb_storage::SstCache) -> u64| sst.as_ref().map_or(0, f);
    let nodes = namidb_storage::node_cache::shared_node_cache();
    let adjacency = namidb_storage::adjacency::shared_adjacency_cache();
    match name {
        "sst_bodies" => (
            sst_usize(namidb_storage::SstCache::capacity_bytes),
            sst_usize(namidb_storage::SstCache::usage),
            Some(sst_u64(namidb_storage::SstCache::hits)),
            Some(sst_u64(namidb_storage::SstCache::misses)),
            None,
        ),
        "node_row_groups" => (
            sst_usize(namidb_storage::SstCache::decoded_node_row_groups_capacity_bytes),
            sst_usize(namidb_storage::SstCache::decoded_node_row_groups_usage),
            Some(sst_u64(
                namidb_storage::SstCache::decoded_node_row_group_hits,
            )),
            Some(sst_u64(
                namidb_storage::SstCache::decoded_node_row_group_misses,
            )),
            None,
        ),
        "property_sidecars" => (
            sst_usize(namidb_storage::SstCache::property_sidecar_capacity_bytes),
            sst_usize(namidb_storage::SstCache::property_sidecar_usage_bytes),
            Some(sst_u64(namidb_storage::SstCache::property_sidecar_hits)),
            Some(sst_u64(namidb_storage::SstCache::property_sidecar_misses)),
            None,
        ),
        "sst_metadata" => (
            sst_usize(namidb_storage::SstCache::metadata_capacity_bytes),
            sst_usize(namidb_storage::SstCache::metadata_usage_bytes),
            Some(sst_u64(namidb_storage::SstCache::metadata_hits)),
            Some(sst_u64(namidb_storage::SstCache::metadata_misses)),
            None,
        ),
        "edge_streams" => (
            sst_usize(namidb_storage::SstCache::edge_streams_capacity_bytes),
            sst_usize(namidb_storage::SstCache::edge_streams_usage_bytes),
            Some(sst_u64(namidb_storage::SstCache::edge_streams_hits)),
            Some(sst_u64(namidb_storage::SstCache::edge_streams_misses)),
            None,
        ),
        "edge_readers" => (
            sst_usize(namidb_storage::SstCache::edge_readers_capacity_bytes),
            sst_usize(namidb_storage::SstCache::edge_readers_usage_bytes),
            Some(sst_u64(namidb_storage::SstCache::edge_readers_hits)),
            Some(sst_u64(namidb_storage::SstCache::edge_readers_misses)),
            None,
        ),
        "bloom_filters" => (
            sst_usize(namidb_storage::SstCache::bloom_capacity_bytes),
            sst_usize(namidb_storage::SstCache::bloom_usage_bytes),
            Some(sst_u64(namidb_storage::SstCache::bloom_hits)),
            Some(sst_u64(namidb_storage::SstCache::bloom_misses)),
            None,
        ),
        #[cfg(any(feature = "text-index", feature = "vector-index"))]
        "search_indexes" => (
            sst_usize(namidb_storage::SstCache::search_index_capacity_bytes),
            sst_usize(namidb_storage::SstCache::search_index_usage_bytes),
            None,
            None,
            None,
        ),
        "cache_path_registry" => (
            sst_usize(namidb_storage::SstCache::path_registry_capacity_bytes),
            sst_usize(namidb_storage::SstCache::path_registry_usage_bytes),
            None,
            None,
            None,
        ),
        "range_pages" => {
            let snapshot = namidb_storage::range_cache::shared_range_cache_snapshot();
            let stats = snapshot.as_ref().map(|s| s.stats).unwrap_or_default();
            (
                snapshot
                    .as_ref()
                    .map_or(plan.range_page_capacity_bytes(), |s| s.ram_budget_bytes),
                snapshot.as_ref().map_or(0, |s| s.memory_usage_bytes),
                Some(stats.memory_hits),
                Some(stats.disk_hits + stats.misses),
                None,
            )
        }
        "index_pages" => {
            let (hits, misses) = namidb_storage::index_page_cache_counts();
            (
                plan.index_page_capacity_bytes(),
                namidb_storage::index_page_cache_bytes(),
                Some(hits),
                Some(misses),
                None,
            )
        }
        "node_views" => (
            nodes
                .as_ref()
                .map_or(plan.node_view_capacity_bytes(), |c| c.capacity_bytes()),
            nodes.as_ref().map_or(0, |c| c.used_bytes()),
            Some(nodes.as_ref().map_or(0, |c| c.hits())),
            Some(nodes.as_ref().map_or(0, |c| c.misses())),
            Some(nodes.as_ref().map_or(0, |c| c.evictions())),
        ),
        "adjacency" => (
            adjacency
                .as_ref()
                .map_or(plan.adjacency_capacity_bytes(), |c| c.capacity_bytes()),
            adjacency.as_ref().map_or(0, |c| c.used_bytes()),
            Some(adjacency.as_ref().map_or(0, |c| c.hits())),
            Some(adjacency.as_ref().map_or(0, |c| c.misses())),
            Some(adjacency.as_ref().map_or(0, |c| c.evictions())),
        ),
        "label_members" => {
            let stats = namidb_storage::label_members::label_member_stats();
            (
                plan.label_member_capacity_bytes(),
                stats.resident_bytes as usize,
                None,
                None,
                Some(stats.evictions),
            )
        }
        "projected_reads" => {
            let (hits, misses, evictions) = projected_read_cache_counters();
            (
                plan.projected_read_capacity_bytes(),
                projected_read_cache_bytes(),
                Some(hits),
                Some(misses),
                Some(evictions),
            )
        }
        "replica_node_views" => {
            let (capacity, resident) = namidb_storage::follower::private_node_cache_bytes();
            (capacity, resident, None, None, None)
        }
        "edge_property_pages" => {
            let (hits, misses) =
                namidb_storage::edge_property_pages::edge_property_page_cache_counters();
            (
                namidb_storage::edge_property_pages::edge_property_page_cache_budget_bytes(),
                namidb_storage::edge_property_pages::edge_property_page_cache_usage_bytes(),
                Some(hits),
                Some(misses),
                None,
            )
        }
        "paged_edge_readers" => {
            let (capacity, resident) = namidb_storage::read::shared_edge_reader_cache_bytes();
            (capacity, resident, None, None, None)
        }
        "posting_lengths" => {
            let (capacity, resident) = namidb_storage::read::shared_posting_length_cache_bytes();
            (capacity, resident, None, None, None)
        }
        "catalog_names" => {
            let (capacity, resident) = namidb_storage::read::shared_catalog_name_cache_bytes();
            (capacity, resident, None, None, None)
        }
        "fresh_objects" => (
            namidb_storage::fresh_objects::budget_bytes(),
            namidb_storage::fresh_objects::held_bytes(),
            None,
            None,
            None,
        ),
        "parallel_relationship_meta" => {
            let (capacity, resident) = namidb_storage::parallel_meta::cache_bytes();
            (capacity, resident, None, None, None)
        }
        #[cfg(feature = "vector-index")]
        "vector_codes" => {
            let (capacity, resident) = namidb_storage::sst::vector::v6::resident_code_cache_bytes();
            (capacity, resident, None, None, None)
        }
        #[cfg(feature = "vector-index")]
        "vector_scan_pages" => {
            let (capacity, resident) = namidb_storage::sst::vector::v5::scan_page_cache_bytes();
            let (hits, misses, evictions) =
                namidb_storage::sst::vector::v5::scan_page_cache_counts();
            (
                capacity,
                resident,
                Some(hits),
                Some(misses),
                Some(evictions),
            )
        }
        #[cfg(feature = "vector-index")]
        "vector_delta_rows" => {
            let (capacity, resident) =
                namidb_storage::sst::vector::v6::resident_exact_row_cache_bytes();
            (capacity, resident, None, None, None)
        }
        #[cfg(feature = "text-index")]
        "text_blocks" => {
            let (hits, misses) = namidb_storage::sst::text::v4::text_block_cache_counts();
            (
                plan.text_block_capacity_bytes(),
                namidb_storage::sst::text::v4::text_block_cache_bytes(),
                Some(hits),
                Some(misses),
                None,
            )
        }
        other => panic!("tier {other} has no independent check here: add one"),
    }
}

fn check(tiers: &[CacheTierStats]) -> Result<(), String> {
    for tier in tiers {
        let own = own_accounting(tier.name);
        let reported = (
            tier.capacity_bytes,
            tier.resident_bytes,
            tier.hits,
            tier.misses,
            tier.evictions,
        );
        if reported != own {
            return Err(format!("{}: reported {reported:?}, own {own:?}", tier.name));
        }
    }
    let inside: usize = tiers
        .iter()
        .filter(|tier| tier.budget == TierBudget::CacheMax)
        .map(|tier| tier.resident_bytes)
        .sum();
    if inside != shared_cache_usage_bytes() {
        return Err(format!(
            "cache_max tiers hold {inside}, shared_cache_usage_bytes {}",
            shared_cache_usage_bytes()
        ));
    }
    let parts: usize = projected_read_cache_parts().iter().sum();
    if parts != projected_read_cache_bytes() {
        return Err(format!(
            "projected-read parts {parts} != {}",
            projected_read_cache_bytes()
        ));
    }
    Ok(())
}

#[tokio::test]
async fn every_tier_reports_its_own_accounting() {
    set_projected_node_reads_for_tests(Some(true));
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let paths = NamespacePaths::new("tenants", NamespaceId::new("tiers").unwrap());
    let mut session = WriterSession::open(store, paths).await.unwrap();
    let nodes = 3000u64;
    for round in 0..2u64 {
        for i in 0..nodes {
            let mut properties = BTreeMap::new();
            properties.insert("id".to_string(), Value::I64(i as i64));
            properties.insert(
                "creationDate".to_string(),
                Value::I64(1_000_000 + ((i * 7 + round) % 1000) as i64),
            );
            properties.insert("name".to_string(), Value::Str(format!("n{i}-{round}")));
            let record = NodeWriteRecord {
                properties,
                schema_version: 0,
                ..Default::default()
            };
            session
                .upsert_node_with_labels(vec!["Person".to_string()], nid(i), &record)
                .unwrap();
        }
        session.commit_batch().await.unwrap();
        session.flush(Schema::empty()).await.unwrap();
    }

    let capacity = projected_read_cache_capacity_bytes();
    assert_eq!(
        capacity,
        shared_cache_capacities().projected_read_capacity_bytes()
    );
    {
        let snap = session.snapshot();
        let ids: Vec<NodeId> = (0..nodes).map(nid).collect();
        let keep: BTreeSet<String> = ["creationDate".to_string()].into_iter().collect();
        for chunk in ids.chunks(500) {
            snap.batch_lookup_nodes_projected(chunk, &keep)
                .await
                .unwrap();
            snap.batch_lookup_nodes("", chunk).await.unwrap();
        }
        // Twice, so the second pass hits.
        for chunk in ids.chunks(500) {
            snap.batch_lookup_nodes_projected(chunk, &keep)
                .await
                .unwrap();
        }
    }

    // Background work (an index build started by a read) may still move a
    // tier between two reads: retry until a read is consistent.
    let mut last = String::new();
    let mut ok = false;
    for _ in 0..200 {
        let tiers = cache_tiers();
        match check(&tiers) {
            Ok(()) => {
                ok = true;
                break;
            }
            Err(error) => last = error,
        }
        tokio::time::sleep(std::time::Duration::from_millis(10)).await;
    }
    assert!(ok, "{last}");

    let tiers = cache_tiers();
    let projected = tiers
        .iter()
        .find(|tier| tier.name == "projected_reads")
        .unwrap();
    assert!(projected.resident_bytes > 0, "the workload cached nothing");
    assert!(projected.hits.unwrap() > 0 && projected.misses.unwrap() > 0);
    let parts = projected_read_cache_parts();
    assert_eq!(PROJECTED_READ_CACHE_PARTS[0], "structural_indexes");
    assert!(parts[0] > 0, "{parts:?}");
    let caches: usize = tiers.iter().map(|tier| tier.resident_bytes).sum();
    assert!(caches >= shared_cache_usage_bytes());
    // The capacities inside the maximum are the plan.
    let inside: usize = tiers
        .iter()
        .filter(|tier| tier.budget == TierBudget::CacheMax)
        .map(|tier| tier.capacity_bytes)
        .sum();
    assert_eq!(inside, shared_cache_capacities().total_capacity_bytes());

    // The reclaim empties the projected tier and its parts with it.
    namidb_storage::clear_shared_caches();
    assert_eq!(projected_read_cache_parts(), [0; 5]);
    check(&cache_tiers()).unwrap();
    set_projected_node_reads_for_tests(None);
}
