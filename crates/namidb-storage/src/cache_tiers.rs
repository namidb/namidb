//! Per-tier cache residency (3.7).
//!
//! One table, [`TIERS`], lists every process-wide cache that keeps its own
//! byte accounting: its name, whether its budget is part of
//! `NAMIDB_CACHE_MAX_BYTES`, and where its capacity, resident bytes and
//! counters come from. [`cache_tiers`] reads them; the server renders them as
//! `namidb_cache_tier_*` metrics. Every number is the tier's own accounting,
//! read without changing it: capacities are the ceilings the tier enforces
//! (the [`crate::cache_budget`] plan for the tiers inside the maximum, the
//! tier's own setting otherwise), resident bytes are the weights the tier
//! charges against that ceiling.
//!
//! A new tier is one more line in [`TIERS`]. The tiers marked
//! [`TierBudget::CacheMax`] must add up to
//! [`crate::cache_budget::shared_cache_usage_bytes`] and
//! [`crate::cache_budget::CacheCapacities::total_capacity_bytes`]; a test
//! checks both, so a tier added to the maximum but not here (or the reverse)
//! fails it.

use crate::cache::SstCache;
use crate::cache_budget::{shared_cache_capacities, CacheCapacities};

/// Whether a tier's budget is carved out of `NAMIDB_CACHE_MAX_BYTES`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TierBudget {
    /// Part of `NAMIDB_CACHE_MAX_BYTES` (and of `namidb_cache_resident_bytes`).
    CacheMax,
    /// A budget of its own, in addition to `NAMIDB_CACHE_MAX_BYTES`.
    Own,
}

impl TierBudget {
    /// Label value (`cache_max` or `own`).
    pub fn as_str(self) -> &'static str {
        match self {
            TierBudget::CacheMax => "cache_max",
            TierBudget::Own => "own",
        }
    }
}

/// One tier's numbers at the moment [`cache_tiers`] read them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CacheTierStats {
    pub name: &'static str,
    pub budget: TierBudget,
    /// Byte ceiling the tier enforces now (`0` when it is off).
    pub capacity_bytes: usize,
    /// Bytes the tier charges against that ceiling now.
    pub resident_bytes: usize,
    /// Lookups answered by the tier since process start, when it counts them.
    pub hits: Option<u64>,
    /// Lookups it could not answer (see the tier's line in [`TIERS`]).
    pub misses: Option<u64>,
    /// Entries it evicted to stay within its ceiling, when it counts them.
    pub evictions: Option<u64>,
    /// Entries it refused because one entry is larger than it admits
    /// (3.8), when it counts them.
    pub oversize_rejections: Option<u64>,
}

/// Where one tier's numbers come from.
pub struct Tier {
    name: &'static str,
    budget: TierBudget,
    /// 3.8: a budget that depends on the process (see `replica_budget`).
    budget_fn: Option<fn() -> TierBudget>,
    capacity: fn() -> usize,
    resident: fn() -> usize,
    hits: Option<fn() -> u64>,
    misses: Option<fn() -> u64>,
    evictions: Option<fn() -> u64>,
    oversize: Option<fn() -> u64>,
}

impl std::fmt::Debug for Tier {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Tier")
            .field("name", &self.name)
            .field("budget", &self.budget)
            .finish_non_exhaustive()
    }
}

impl Tier {
    const fn new(
        name: &'static str,
        budget: TierBudget,
        capacity: fn() -> usize,
        resident: fn() -> usize,
    ) -> Self {
        Self {
            name,
            budget,
            budget_fn: None,
            capacity,
            resident,
            hits: None,
            misses: None,
            evictions: None,
            oversize: None,
        }
    }

    const fn lookups(mut self, hits: fn() -> u64, misses: fn() -> u64) -> Self {
        self.hits = Some(hits);
        self.misses = Some(misses);
        self
    }

    const fn evictions(mut self, evictions: fn() -> u64) -> Self {
        self.evictions = Some(evictions);
        self
    }

    const fn oversize(mut self, oversize: fn() -> u64) -> Self {
        self.oversize = Some(oversize);
        self
    }

    const fn budget_by(mut self, budget: fn() -> TierBudget) -> Self {
        self.budget_fn = Some(budget);
        self
    }

    fn read(&self) -> CacheTierStats {
        CacheTierStats {
            name: self.name,
            budget: self.budget_fn.map_or(self.budget, |budget| budget()),
            capacity_bytes: (self.capacity)(),
            resident_bytes: (self.resident)(),
            hits: self.hits.map(|f| f()),
            misses: self.misses.map(|f| f()),
            evictions: self.evictions.map(|f| f()),
            oversize_rejections: self.oversize.map(|f| f()),
        }
    }
}

fn plan() -> CacheCapacities {
    shared_cache_capacities()
}

use crate::cache_governor::{effective_capacity, ElasticTier};

/// 3.8: a tier the elastic cache budget governs reports its target.
fn range_capacity() -> usize {
    effective_capacity(ElasticTier::RangePages, plan().range_page_capacity_bytes())
}

#[cfg(feature = "text-index")]
fn text_capacity() -> usize {
    effective_capacity(ElasticTier::TextBlocks, plan().text_block_capacity_bytes())
}

fn node_view_share() -> usize {
    effective_capacity(ElasticTier::NodeViews, plan().node_view_capacity_bytes())
}

/// The process-wide node-view tier: none in a replica process, where the
/// followers' private caches hold its share.
fn node_view_capacity() -> usize {
    if crate::cache_budget::replica_process() {
        0
    } else {
        node_view_share()
    }
}

fn adjacency_capacity() -> usize {
    effective_capacity(ElasticTier::Adjacency, plan().adjacency_capacity_bytes())
}

/// Follower-private node views: inside the maximum (the node-view share) in
/// a replica process, a budget of their own otherwise.
fn replica_budget() -> TierBudget {
    if crate::cache_budget::replica_process() {
        TierBudget::CacheMax
    } else {
        TierBudget::Own
    }
}

fn replica_capacity() -> usize {
    if crate::cache_budget::replica_process() {
        node_view_share()
    } else {
        crate::follower::private_node_cache_bytes().0
    }
}

fn sst_bytes(f: fn(&SstCache) -> usize) -> usize {
    crate::cache::shared_sst_cache().as_ref().map_or(0, f)
}

fn sst_count(f: fn(&SstCache) -> u64) -> u64 {
    crate::cache::shared_sst_cache().as_ref().map_or(0, f)
}

fn range_stats() -> crate::range_cache::RangeCacheStats {
    crate::range_cache::shared_range_cache_snapshot()
        .map(|snapshot| snapshot.stats)
        .unwrap_or_default()
}

#[cfg(any(feature = "text-index", feature = "vector-index"))]
use crate::cache::SST_TIER_SEARCH_INDEXES;
use crate::cache::{
    sst_oversize_rejections as oversize, SST_TIER_BLOOM_FILTERS, SST_TIER_BODIES,
    SST_TIER_EDGE_READERS, SST_TIER_EDGE_STREAMS, SST_TIER_METADATA, SST_TIER_NODE_ROW_GROUPS,
    SST_TIER_PROPERTY_SIDECARS,
};
use TierBudget::{CacheMax, Own};

/// Every registered tier. One line (one `Tier::new`, with its counters) per
/// tier. For the `SstCache` tiers and the node-view and adjacency caches a
/// miss is a lookup that found nothing; for the projected reads it is an
/// entry built from its SST and offered to the cache; for the index pages
/// hits and misses are probes (a miss read at least one header, page or
/// value); for the RAM range pages a miss is any lookup the RAM tier did not
/// answer (an NVMe hit or a fetch from the store); for the relationship
/// property pages a miss is a page decoded into the cache; for the full-text
/// blocks a miss is a block decoded from its bytes on a read the cache could
/// serve; for the vector scan pages a miss is a probed page decoded from its
/// code block.
#[rustfmt::skip]
pub static TIERS: &[Tier] = &[
    // Inside NAMIDB_CACHE_MAX_BYTES.
    Tier::new("sst_bodies", CacheMax, || plan().sst_body_bytes, || sst_bytes(SstCache::usage))
        .lookups(|| sst_count(SstCache::hits), || sst_count(SstCache::misses))
        .oversize(|| oversize(SST_TIER_BODIES)),
    Tier::new("node_row_groups", CacheMax, || plan().decoded_node_row_group_bytes, || sst_bytes(SstCache::decoded_node_row_groups_usage))
        .lookups(|| sst_count(SstCache::decoded_node_row_group_hits), || sst_count(SstCache::decoded_node_row_group_misses))
        .oversize(|| oversize(SST_TIER_NODE_ROW_GROUPS)),
    Tier::new("property_sidecars", CacheMax, || plan().property_sidecar_bytes, || sst_bytes(SstCache::property_sidecar_usage_bytes))
        .lookups(|| sst_count(SstCache::property_sidecar_hits), || sst_count(SstCache::property_sidecar_misses))
        .oversize(|| oversize(SST_TIER_PROPERTY_SIDECARS)),
    Tier::new("sst_metadata", CacheMax, || plan().sst_metadata_bytes, || sst_bytes(SstCache::metadata_usage_bytes))
        .lookups(|| sst_count(SstCache::metadata_hits), || sst_count(SstCache::metadata_misses))
        .oversize(|| oversize(SST_TIER_METADATA)),
    Tier::new("edge_streams", CacheMax, || plan().edge_stream_bytes, || sst_bytes(SstCache::edge_streams_usage_bytes))
        .lookups(|| sst_count(SstCache::edge_streams_hits), || sst_count(SstCache::edge_streams_misses))
        .oversize(|| oversize(SST_TIER_EDGE_STREAMS)),
    Tier::new("edge_readers", CacheMax, || plan().edge_reader_bytes, || sst_bytes(SstCache::edge_readers_usage_bytes))
        .lookups(|| sst_count(SstCache::edge_readers_hits), || sst_count(SstCache::edge_readers_misses))
        .oversize(|| oversize(SST_TIER_EDGE_READERS)),
    Tier::new("bloom_filters", CacheMax, || plan().bloom_filter_bytes, || sst_bytes(SstCache::bloom_usage_bytes))
        .lookups(|| sst_count(SstCache::bloom_hits), || sst_count(SstCache::bloom_misses))
        .oversize(|| oversize(SST_TIER_BLOOM_FILTERS)),
    #[cfg(any(feature = "text-index", feature = "vector-index"))]
    Tier::new("search_indexes", CacheMax, || plan().search_index_bytes, || sst_bytes(SstCache::search_index_usage_bytes))
        .oversize(|| oversize(SST_TIER_SEARCH_INDEXES)),
    Tier::new("cache_path_registry", CacheMax, || plan().path_registry_bytes, || sst_bytes(SstCache::path_registry_usage_bytes)),
    Tier::new("range_pages", CacheMax, range_capacity, crate::range_cache::shared_range_cache_usage_bytes)
        .lookups(|| range_stats().memory_hits, || { let s = range_stats(); s.disk_hits.saturating_add(s.misses) })
        .oversize(|| range_stats().admission_rejections),
    Tier::new("index_pages", CacheMax, || plan().index_page_capacity_bytes(), crate::sst::paged_index::index_page_cache_bytes)
        .lookups(|| crate::sst::paged_index::index_page_cache_counts().0, || crate::sst::paged_index::index_page_cache_counts().1),
    Tier::new("node_views", CacheMax, node_view_capacity, || crate::node_cache::shared_node_cache().as_ref().map_or(0, |c| c.used_bytes()))
        .lookups(|| crate::node_cache::shared_node_cache().as_ref().map_or(0, |c| c.hits()), || crate::node_cache::shared_node_cache().as_ref().map_or(0, |c| c.misses()))
        .evictions(|| crate::node_cache::shared_node_cache().as_ref().map_or(0, |c| c.evictions())),
    Tier::new("adjacency", CacheMax, adjacency_capacity, || crate::adjacency::shared_adjacency_cache().as_ref().map_or(0, |c| c.used_bytes()))
        .lookups(|| crate::adjacency::shared_adjacency_cache().as_ref().map_or(0, |c| c.hits()), || crate::adjacency::shared_adjacency_cache().as_ref().map_or(0, |c| c.misses()))
        .evictions(|| crate::adjacency::shared_adjacency_cache().as_ref().map_or(0, |c| c.evictions())),
    Tier::new("label_members", CacheMax, || plan().label_member_capacity_bytes(), crate::label_members::label_members_cache_bytes)
        .evictions(|| crate::label_members::label_member_stats().evictions),
    Tier::new("projected_reads", CacheMax, crate::read::projected_read_cache_capacity_bytes, crate::read::projected_read_cache_bytes)
        .lookups(|| crate::read::projected_read_cache_counters().0, || crate::read::projected_read_cache_counters().1)
        .evictions(|| crate::read::projected_read_cache_counters().2),
    #[cfg(feature = "text-index")]
    Tier::new("text_blocks", CacheMax, text_capacity, crate::sst::text::v4::text_block_cache_bytes)
        .lookups(|| crate::sst::text::v4::text_block_cache_counts().0, || crate::sst::text::v4::text_block_cache_counts().1),
    // Inside NAMIDB_CACHE_MAX_BYTES in a replica process (3.8), else a budget of its own.
    Tier::new("replica_node_views", Own, replica_capacity, || crate::follower::private_node_cache_bytes().1)
        .budget_by(replica_budget),
    // Budgets of their own, in addition to NAMIDB_CACHE_MAX_BYTES.
    Tier::new("edge_property_pages", Own, crate::edge_property_pages::edge_property_page_cache_budget_bytes, crate::edge_property_pages::edge_property_page_cache_usage_bytes)
        .lookups(|| crate::edge_property_pages::edge_property_page_cache_counters().0, || crate::edge_property_pages::edge_property_page_cache_counters().1),
    Tier::new("paged_edge_readers", Own, || crate::read::shared_edge_reader_cache_bytes().0, || crate::read::shared_edge_reader_cache_bytes().1),
    Tier::new("posting_lengths", Own, || crate::read::shared_posting_length_cache_bytes().0, || crate::read::shared_posting_length_cache_bytes().1),
    Tier::new("catalog_names", Own, || crate::read::shared_catalog_name_cache_bytes().0, || crate::read::shared_catalog_name_cache_bytes().1),
    Tier::new("fresh_objects", Own, crate::fresh_objects::budget_bytes, crate::fresh_objects::held_bytes),
    Tier::new("parallel_relationship_meta", Own, || crate::parallel_meta::cache_bytes().0, || crate::parallel_meta::cache_bytes().1),
    #[cfg(feature = "vector-index")]
    Tier::new("vector_codes", Own, || crate::sst::vector::v6::resident_code_cache_bytes().0, || crate::sst::vector::v6::resident_code_cache_bytes().1),
    #[cfg(feature = "vector-index")]
    Tier::new("vector_scan_pages", Own, || crate::sst::vector::v5::scan_page_cache_bytes().0, || crate::sst::vector::v5::scan_page_cache_bytes().1)
        .lookups(|| crate::sst::vector::v5::scan_page_cache_counts().0, || crate::sst::vector::v5::scan_page_cache_counts().1)
        .evictions(|| crate::sst::vector::v5::scan_page_cache_counts().2),
    #[cfg(feature = "vector-index")]
    Tier::new("vector_delta_rows", Own, || crate::sst::vector::v6::resident_exact_row_cache_bytes().0, || crate::sst::vector::v6::resident_exact_row_cache_bytes().1),
];

/// Every registered tier's numbers, in [`TIERS`] order.
pub fn cache_tiers() -> Vec<CacheTierStats> {
    TIERS.iter().map(Tier::read).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tier_names_are_unique_label_values() {
        let mut names: Vec<&str> = TIERS.iter().map(|tier| tier.name).collect();
        for name in &names {
            assert!(
                name.bytes().all(|b| b.is_ascii_lowercase() || b == b'_'),
                "{name}"
            );
        }
        names.sort_unstable();
        let before = names.len();
        names.dedup();
        assert_eq!(before, names.len(), "a tier name is registered twice");
    }

    #[test]
    fn the_tiers_inside_the_maximum_add_up_to_the_plan() {
        // 3.8: the elastic tiers report their targets, whose sum the
        // governor keeps at or below the planned shares' (equal until an
        // idle decay gives bytes back to the pool); in this unit-test
        // process it never governs, so the sum is exact.
        let inside: usize = cache_tiers()
            .iter()
            .filter(|tier| tier.budget == TierBudget::CacheMax)
            .map(|tier| tier.capacity_bytes)
            .sum();
        assert_eq!(inside, shared_cache_capacities().total_capacity_bytes());
    }
}
