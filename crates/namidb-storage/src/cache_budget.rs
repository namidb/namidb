//! Process-wide cache capacity planning.
//!
//! The storage caches historically exposed independent per-tier MiB knobs.
//! Those knobs remain ceilings, but [`NAMIDB_CACHE_MAX_BYTES`] now places one
//! deterministic upper bound over every shared cache tier. When the requested
//! ceilings do not fit, all active tiers are scaled proportionally and the
//! rounding remainder is assigned in a stable tier order.
//!
//! [`NAMIDB_CACHE_MAX_BYTES`]: https://github.com/namidb/namidb#configuration

use std::sync::OnceLock;

use crate::adjacency::DEFAULT_ADJACENCY_BUDGET_MIB;
use crate::cache::{
    DEFAULT_BLOOM_FILTER_CACHE_BUDGET_MIB, DEFAULT_DECODED_NODE_RG_CACHE_BUDGET_MIB,
    DEFAULT_EDGE_READER_CACHE_BUDGET_MIB, DEFAULT_EDGE_STREAM_CACHE_BUDGET_MIB,
    DEFAULT_PATH_REGISTRY_CACHE_BUDGET_MIB, DEFAULT_PROPERTY_SIDECAR_CACHE_BUDGET_MIB,
    DEFAULT_SST_CACHE_BUDGET_MIB, DEFAULT_SST_METADATA_CACHE_BUDGET_MIB,
    DEFAULT_TEXT_INDEX_CACHE_BUDGET_MIB, DEFAULT_VECTOR_INDEX_CACHE_BUDGET_MIB,
};
use crate::node_cache::DEFAULT_NODE_CACHE_BUDGET_MIB;
use crate::range_cache::DEFAULT_RAM_PAGE_CACHE_MAX_BYTES;

/// Default aggregate capacity of all process-wide caches: 1 GiB.
pub const DEFAULT_CACHE_MAX_BYTES: usize = 1024 * 1024 * 1024;

/// Without `NAMIDB_NODE_CACHE_BUDGET_MIB`, the node-view tier is reserved
/// `NAMIDB_CACHE_MAX_BYTES / DEFAULT_NODE_VIEW_SHARE_DIVISOR` before the other
/// tiers are fitted into the rest.
///
/// Decoded node views are the last tier a read reaches before an endpoint's
/// properties are in hand, and a miss there re-decodes the record even when
/// every tier below it hits. Fitted proportionally beside the other tiers'
/// legacy requests (about 4 GiB in all), its 256 MiB request got about
/// 65 MiB of the 1 GiB default: a two-hop read that touches a few hundred
/// thousand views then missed on nearly every one, at any eviction policy.
pub const DEFAULT_NODE_VIEW_SHARE_DIVISOR: usize = 4;

/// The in-memory label-membership arrays get `1 / LABEL_MEMBER_SHARE_DIVISOR`
/// of the graph-topology (adjacency) tier. A label array costs 16 bytes per
/// labelled node of an SST; a CSR costs about as much per edge, and graphs
/// have far more edges than nodes.
pub const LABEL_MEMBER_SHARE_DIVISOR: usize = 8;

/// Share of the range-page tier lent to decoded paged-index pages (3.7).
pub const INDEX_PAGE_SHARE_DIVISOR: usize = 16;

/// Share of the range-page tier lent to decoded full-text posting and
/// dictionary blocks (3.7).
pub const TEXT_BLOCK_SHARE_DIVISOR: usize = 8;

const CACHE_TIER_COUNT: usize = 12;

/// Tier names in [`CacheCapacities::as_array`] order (the `cache_tiers`
/// names of the same tiers).
const CACHE_TIER_NAMES: [&str; CACHE_TIER_COUNT] = [
    "sst_bodies",
    "node_row_groups",
    "property_sidecars",
    "sst_metadata",
    "edge_streams",
    "edge_readers",
    "bloom_filters",
    "search_indexes",
    "cache_path_registry",
    "range_pages",
    "node_views",
    "adjacency",
];

/// Working floor of each proportional tier when the requests do not fit
/// the budget `max_bytes` they are fitted into (3.8), in
/// [`CacheCapacities::as_array`] order: raw bodies and edge readers
/// `min(128 MiB, max/16)`, SST metadata and bloom filters
/// `min(64 MiB, max/32)`, the path registry `min(32 MiB, max/64)`, the
/// decoded search indexes `min(256 MiB, max/8)`; `0` for the other tiers.
/// Fitted purely in proportion to the legacy requests, a small maximum left
/// these tiers below what one working set of SST headers, filters and
/// decoded indexes needs, and every statement re-read them from the store
/// (graph reads on a 32 GiB engine made 3.3 store GETs per query with 9,390
/// bloom misses to 346 hits). Together the floors take under a third of the
/// budget, so the other tiers keep the rest in proportion.
fn tier_floors(max_bytes: usize) -> [usize; CACHE_TIER_COUNT] {
    const MIB: usize = 1024 * 1024;
    let mut floors = [0usize; CACHE_TIER_COUNT];
    floors[0] = (128 * MIB).min(max_bytes / 16);
    floors[3] = (64 * MIB).min(max_bytes / 32);
    floors[5] = (128 * MIB).min(max_bytes / 16);
    floors[6] = (64 * MIB).min(max_bytes / 32);
    floors[7] = (256 * MIB).min(max_bytes / 8);
    floors[8] = (32 * MIB).min(max_bytes / 64);
    floors
}

/// One tier with a working floor (3.8; see `tier_floors`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CacheTierFloor {
    /// The tier's `cache_tiers` name.
    pub tier: &'static str,
    /// The floor in the resolved plan.
    pub floor_bytes: usize,
    /// The tier's resolved capacity.
    pub capacity_bytes: usize,
}

impl CacheTierFloor {
    /// An enabled tier left below its floor: only an explicit budget below
    /// the floor does that (a proportional share never goes below it, and a
    /// tier that is off has no capacity at all).
    pub fn is_below(&self) -> bool {
        self.capacity_bytes > 0 && self.capacity_bytes < self.floor_bytes
    }
}

/// Effective capacities after applying the process-wide maximum.
///
/// Individual fields are the hard admission ceilings used by their cache
/// tier. Their sum is always at most [`Self::max_bytes`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CacheCapacities {
    /// Configured aggregate maximum.
    pub max_bytes: usize,
    pub(crate) sst_body_bytes: usize,
    pub(crate) decoded_node_row_group_bytes: usize,
    pub(crate) property_sidecar_bytes: usize,
    pub(crate) sst_metadata_bytes: usize,
    pub(crate) edge_stream_bytes: usize,
    pub(crate) edge_reader_bytes: usize,
    pub(crate) bloom_filter_bytes: usize,
    /// Shared decoded-search-index pool. Vector and full-text indexes are
    /// mutually evictable so either workload can use the whole assignment
    /// instead of being rejected by an artificial per-kind split.
    pub(crate) search_index_bytes: usize,
    /// Path/admission metadata used to keep every `SstCache` tier in sync with
    /// manifests and natural Foyer evictions. This is a real cache tier: its
    /// strings and hash-table nodes are retained independently from values and
    /// therefore must be carved out of the process-wide maximum.
    pub(crate) path_registry_bytes: usize,
    /// RAM portion of the immutable object-range cache. This is kept inside
    /// `NAMIDB_CACHE_MAX_BYTES`; the independently configured NVMe device
    /// capacity is deliberately not part of the process memory budget.
    pub(crate) range_page_bytes: usize,
    pub(crate) node_view_bytes: usize,
    pub(crate) adjacency_bytes: usize,
    /// 3.7: the projected-read cache (structural indexes and decoded
    /// property pages, `read::projected_read`), reserved inside the maximum
    /// before the other tiers are fitted; see
    /// [`projected_read_reservation`]. Not one of the proportional tiers.
    pub(crate) projected_read_bytes: usize,
    /// Working floors of the proportional tiers in the budget they were
    /// fitted into (3.8, see `tier_floors`), in `as_array` order.
    pub(crate) floors: [usize; CACHE_TIER_COUNT],
}

impl CacheCapacities {
    fn requested_from_env(max_bytes: usize) -> Self {
        let sst_enabled = env_enabled("NAMIDB_SST_CACHE");
        let node_enabled = env_enabled("NAMIDB_NODE_CACHE");
        // The CSR tier is on by default (3.7) and `NAMIDB_ADJACENCY=0` turns
        // it off. A CSR is O(edge count) per edge type, so without an explicit
        // `NAMIDB_ADJACENCY_BUDGET_MIB` it asks for the larger of the legacy
        // default and a quarter of the process maximum; the proportional
        // split below still keeps every tier inside that maximum, and a CSR
        // that does not fit is simply served from the paged SST path.
        let adjacency_enabled = crate::adjacency::adjacency_enabled();

        let sst = |name, default_mib| {
            if sst_enabled {
                legacy_budget_bytes(name, default_mib)
            } else {
                0
            }
        };

        Self {
            max_bytes,
            sst_body_bytes: sst("NAMIDB_SST_CACHE_BUDGET_MIB", DEFAULT_SST_CACHE_BUDGET_MIB),
            decoded_node_row_group_bytes: sst(
                "NAMIDB_DECODED_NODE_RG_CACHE_BUDGET_MIB",
                DEFAULT_DECODED_NODE_RG_CACHE_BUDGET_MIB,
            ),
            property_sidecar_bytes: sst(
                "NAMIDB_PROPERTY_SIDECAR_CACHE_BUDGET_MIB",
                DEFAULT_PROPERTY_SIDECAR_CACHE_BUDGET_MIB,
            ),
            sst_metadata_bytes: sst(
                "NAMIDB_SST_METADATA_CACHE_BUDGET_MIB",
                DEFAULT_SST_METADATA_CACHE_BUDGET_MIB,
            ),
            edge_stream_bytes: sst(
                "NAMIDB_EDGE_STREAM_CACHE_BUDGET_MIB",
                DEFAULT_EDGE_STREAM_CACHE_BUDGET_MIB,
            ),
            edge_reader_bytes: sst(
                "NAMIDB_EDGE_READER_CACHE_BUDGET_MIB",
                DEFAULT_EDGE_READER_CACHE_BUDGET_MIB,
            ),
            bloom_filter_bytes: sst(
                "NAMIDB_BLOOM_FILTER_CACHE_BUDGET_MIB",
                DEFAULT_BLOOM_FILTER_CACHE_BUDGET_MIB,
            ),
            search_index_bytes: (if cfg!(feature = "text-index") {
                sst(
                    "NAMIDB_TEXT_INDEX_CACHE_BUDGET_MIB",
                    DEFAULT_TEXT_INDEX_CACHE_BUDGET_MIB,
                )
            } else {
                0
            })
            .saturating_add(if cfg!(feature = "vector-index") {
                sst(
                    "NAMIDB_VECTOR_INDEX_CACHE_BUDGET_MIB",
                    DEFAULT_VECTOR_INDEX_CACHE_BUDGET_MIB,
                )
            } else {
                0
            }),
            path_registry_bytes: sst(
                "NAMIDB_CACHE_PATH_REGISTRY_BUDGET_MIB",
                DEFAULT_PATH_REGISTRY_CACHE_BUDGET_MIB,
            ),
            range_page_bytes: requested_ram_page_cache_bytes_for(max_bytes),
            node_view_bytes: if node_enabled {
                legacy_budget_bytes(
                    "NAMIDB_NODE_CACHE_BUDGET_MIB",
                    DEFAULT_NODE_CACHE_BUDGET_MIB,
                )
            } else {
                0
            },
            adjacency_bytes: if adjacency_enabled {
                if std::env::var_os("NAMIDB_ADJACENCY_BUDGET_MIB").is_some() {
                    legacy_budget_bytes("NAMIDB_ADJACENCY_BUDGET_MIB", DEFAULT_ADJACENCY_BUDGET_MIB)
                } else {
                    (DEFAULT_ADJACENCY_BUDGET_MIB * 1024 * 1024).max(max_bytes / 4)
                }
            } else {
                0
            },
            projected_read_bytes: 0,
            floors: [0; CACHE_TIER_COUNT],
        }
    }

    /// Fit the requests into `max_bytes`: unchanged when they fit;
    /// otherwise in proportion to the requests, except that no tier goes
    /// below its working floor (`tier_floors`, at most its own request).
    /// Floored tiers are fixed at their floor and the others share the rest
    /// in proportion, repeated until no share is below its floor.
    fn scaled_to(mut self, max_bytes: usize) -> Self {
        self.max_bytes = max_bytes;
        let floors = tier_floors(max_bytes);
        self.floors = floors;
        let requested = self.as_array();
        let requested_total = requested
            .iter()
            .fold(0u128, |sum, value| sum + *value as u128);

        if max_bytes == 0 {
            return Self::from_array(max_bytes, [0; CACHE_TIER_COUNT]);
        }
        if requested_total <= max_bytes as u128 {
            return self;
        }

        let mut fixed = [false; CACHE_TIER_COUNT];
        let mut scaled = [0usize; CACHE_TIER_COUNT];
        loop {
            let fixed_bytes: usize = (0..CACHE_TIER_COUNT)
                .filter(|&tier| fixed[tier])
                .map(|tier| scaled[tier])
                .sum();
            let budget = max_bytes.saturating_sub(fixed_bytes);
            let free_requested = (0..CACHE_TIER_COUNT)
                .filter(|&tier| !fixed[tier])
                .fold(0u128, |sum, tier| sum + requested[tier] as u128);
            for tier in (0..CACHE_TIER_COUNT).filter(|&tier| !fixed[tier]) {
                scaled[tier] = (requested[tier] as u128 * budget as u128)
                    .checked_div(free_requested)
                    .unwrap_or(0) as usize;
            }
            let mut newly_fixed = false;
            for tier in 0..CACHE_TIER_COUNT {
                let floor = floors[tier].min(requested[tier]);
                if !fixed[tier] && scaled[tier] < floor {
                    fixed[tier] = true;
                    scaled[tier] = floor;
                    newly_fixed = true;
                }
            }
            if !newly_fixed {
                break;
            }
        }

        // Flooring loses fewer than CACHE_TIER_COUNT bytes. Assign those bytes
        // in stable tier order so the result is exact and reproducible.
        let mut remainder = max_bytes.saturating_sub(scaled.iter().sum());
        while remainder > 0 {
            let mut progressed = false;
            for (tier, (slot, requested_bytes)) in scaled.iter_mut().zip(requested).enumerate() {
                if remainder == 0 {
                    break;
                }
                if !fixed[tier] && *slot < requested_bytes {
                    *slot += 1;
                    remainder -= 1;
                    progressed = true;
                }
            }
            if !progressed {
                break;
            }
        }

        let mut resolved = Self::from_array(max_bytes, scaled);
        resolved.floors = floors;
        resolved
    }

    /// Every tier with a working floor, its floor and its capacity (3.8).
    pub fn tier_floors(&self) -> Vec<CacheTierFloor> {
        let capacities = self.as_array();
        (0..CACHE_TIER_COUNT)
            .filter(|&tier| self.floors[tier] > 0)
            .map(|tier| CacheTierFloor {
                tier: CACHE_TIER_NAMES[tier],
                floor_bytes: self.floors[tier],
                capacity_bytes: capacities[tier],
            })
            .collect()
    }

    /// [`Self::scaled_with_search_reservation`] with the node-view tier's
    /// default share reserved as well (`node_reservation`, `None` when
    /// `NAMIDB_NODE_CACHE_BUDGET_MIB` is set or the tier is off: the tier
    /// then keeps its proportional legacy request). An explicit search
    /// reservation comes first; the node-view share is clamped to what it
    /// leaves; every other tier is fitted into the remainder.
    fn scaled_with_reservations(
        mut self,
        max_bytes: usize,
        search_reservation: Option<usize>,
        node_reservation: Option<usize>,
    ) -> Self {
        let Some(node_reservation) = node_reservation else {
            return self.scaled_with_search_reservation(max_bytes, search_reservation);
        };
        if max_bytes == 0 {
            return self.scaled_to(0);
        }
        let search_reserved = match search_reservation {
            Some(search) if self.search_index_bytes > 0 => search.min(max_bytes),
            _ => 0,
        };
        let node_reserved = node_reservation.min(max_bytes - search_reserved);
        self.node_view_bytes = 0;
        let mut resolved =
            self.scaled_with_search_reservation(max_bytes - node_reserved, search_reservation);
        resolved.max_bytes = max_bytes;
        resolved.node_view_bytes = node_reserved;
        resolved
    }

    /// Resolve an optional dedicated search-index assignment without ever
    /// exceeding the aggregate maximum.
    ///
    /// An explicit `NAMIDB_SEARCH_INDEX_CACHE_MAX_BYTES` is a reservation
    /// inside (not in addition to) `NAMIDB_CACHE_MAX_BYTES`: search gets that
    /// amount first and every other enabled tier is proportionally fitted into
    /// the remainder. Without the override, search participates in the legacy
    /// proportional plan using the sum of the old vector/text requests.
    fn scaled_with_search_reservation(
        mut self,
        max_bytes: usize,
        search_reservation: Option<usize>,
    ) -> Self {
        let Some(search_reservation) = search_reservation else {
            return self.scaled_to(max_bytes);
        };
        if self.search_index_bytes == 0 || max_bytes == 0 {
            return self.scaled_to(max_bytes);
        }

        let reserved = search_reservation.min(max_bytes);
        self.search_index_bytes = 0;
        let mut resolved = self.scaled_to(max_bytes.saturating_sub(reserved));
        resolved.max_bytes = max_bytes;
        resolved.search_index_bytes = reserved;
        resolved
    }

    fn as_array(self) -> [usize; CACHE_TIER_COUNT] {
        [
            self.sst_body_bytes,
            self.decoded_node_row_group_bytes,
            self.property_sidecar_bytes,
            self.sst_metadata_bytes,
            self.edge_stream_bytes,
            self.edge_reader_bytes,
            self.bloom_filter_bytes,
            self.search_index_bytes,
            self.path_registry_bytes,
            self.range_page_bytes,
            self.node_view_bytes,
            self.adjacency_bytes,
        ]
    }

    fn from_array(max_bytes: usize, values: [usize; CACHE_TIER_COUNT]) -> Self {
        Self {
            max_bytes,
            sst_body_bytes: values[0],
            decoded_node_row_group_bytes: values[1],
            property_sidecar_bytes: values[2],
            sst_metadata_bytes: values[3],
            edge_stream_bytes: values[4],
            edge_reader_bytes: values[5],
            bloom_filter_bytes: values[6],
            search_index_bytes: values[7],
            path_registry_bytes: values[8],
            range_page_bytes: values[9],
            node_view_bytes: values[10],
            adjacency_bytes: values[11],
            projected_read_bytes: 0,
            floors: [0; CACHE_TIER_COUNT],
        }
    }

    /// Sum of the nine active `SstCache` tier ceilings, including the bounded
    /// path/admission registry.
    pub fn sst_capacity_bytes(&self) -> usize {
        self.as_array()[..9]
            .iter()
            .fold(0usize, |sum, value| sum.saturating_add(*value))
    }

    /// Effective shared decoded vector/full-text index ceiling.
    pub fn search_index_capacity_bytes(&self) -> usize {
        self.search_index_bytes
    }

    /// Effective ceiling for path/admission registry metadata.
    pub fn path_registry_capacity_bytes(&self) -> usize {
        self.path_registry_bytes
    }

    /// Effective RAM budget assigned to immutable object-range pages.
    ///
    /// For a hybrid cache this includes the Foyer write buffer as well as the
    /// resident memory tier, so enabling NVMe never adds an unaccounted fixed
    /// buffer on top of `NAMIDB_CACHE_MAX_BYTES`.
    pub fn range_page_capacity_bytes(&self) -> usize {
        self.range_page_bytes - self.index_page_capacity_bytes() - self.text_block_capacity_bytes()
    }

    /// Ceiling of the decoded full-text block cache (3.7, see
    /// `sst::text::v4` `v4_block_cache.rs`): `1 / TEXT_BLOCK_SHARE_DIVISOR`
    /// of the range-page tier, taken out of it, so the sum of every tier is
    /// unchanged. The blocks it keeps are decoded copies of pages that tier
    /// would otherwise hold. `0` without the `text-index` feature or when
    /// `NAMIDB_TEXT_BLOCK_CACHE=0`.
    pub fn text_block_capacity_bytes(&self) -> usize {
        #[cfg(feature = "text-index")]
        if crate::sst::text::v4::text_block_cache_env_enabled() {
            return self.range_page_bytes / TEXT_BLOCK_SHARE_DIVISOR;
        }
        0
    }

    /// Ceiling of the decoded paged-index page cache (3.7, see
    /// `sst::paged_index::page_cache`): `1 / INDEX_PAGE_SHARE_DIVISOR` of the
    /// range-page tier, taken out of it, so the sum of every tier is
    /// unchanged. The pages it keeps are decoded copies of pages that tier
    /// would otherwise hold. `0` when `NAMIDB_INDEX_PAGE_CACHE=0`.
    pub fn index_page_capacity_bytes(&self) -> usize {
        if crate::sst::paged_index::index_page_cache_env_enabled() {
            self.range_page_bytes / INDEX_PAGE_SHARE_DIVISOR
        } else {
            0
        }
    }

    /// Effective `NodeViewCache` ceiling.
    pub fn node_view_capacity_bytes(&self) -> usize {
        self.node_view_bytes
    }

    /// Effective `AdjacencyCache` ceiling: the graph-topology tier minus
    /// the share lent to in-memory label membership.
    pub fn adjacency_capacity_bytes(&self) -> usize {
        self.adjacency_bytes - self.label_member_capacity_bytes()
    }

    /// Ceiling of the in-memory label-membership arrays
    /// ([`crate::label_members`]): `1 / LABEL_MEMBER_SHARE_DIVISOR` of the
    /// graph-topology tier, taken out of the adjacency share, so the sum of
    /// every tier is unchanged. `0` when `NAMIDB_LABEL_MEMBERS=0` or the
    /// adjacency tier is off.
    pub fn label_member_capacity_bytes(&self) -> usize {
        if crate::label_members::label_members_env_enabled() {
            self.adjacency_bytes / LABEL_MEMBER_SHARE_DIVISOR
        } else {
            0
        }
    }

    /// Effective projected-read cache ceiling (3.7).
    pub fn projected_read_capacity_bytes(&self) -> usize {
        self.projected_read_bytes
    }

    /// Sum of every effective shared-cache ceiling.
    pub fn total_capacity_bytes(&self) -> usize {
        self.as_array()
            .iter()
            .fold(self.projected_read_bytes, |sum, value| {
                sum.saturating_add(*value)
            })
    }

    /// [`Self::scaled_with_reservations`] with `projected_read` bytes
    /// reserved first (clamped to `max_bytes`): the other tiers, the
    /// node-view share and the search reservation included, are fitted into
    /// what it leaves, so the sum stays within `max_bytes`.
    fn scaled_with_projected_reservation(
        self,
        max_bytes: usize,
        projected_read: usize,
        search_reservation: Option<usize>,
        node_reservation: Option<usize>,
    ) -> Self {
        let projected_read = projected_read.min(max_bytes);
        let rest = max_bytes - projected_read;
        let mut resolved = self.scaled_with_reservations(
            rest,
            search_reservation,
            node_reservation.map(|share| share.min(rest)),
        );
        resolved.max_bytes = max_bytes;
        resolved.projected_read_bytes = projected_read;
        resolved
    }
}

/// Byte budget of the projected-read cache, in MiB (3.7). `0` turns the
/// cache, and with it the projected route, off.
pub const PROJECTED_READ_CACHE_MIB_ENV: &str = "NAMIDB_PROJECTED_READ_CACHE_MIB";

/// The projected-read cache's default share of `NAMIDB_CACHE_MAX_BYTES`.
pub const DEFAULT_PROJECTED_READ_SHARE_DIVISOR: usize = 8;

/// Ceiling of the projected-read cache's default share.
pub const DEFAULT_PROJECTED_READ_CEILING: usize = 1024 * 1024 * 1024;

/// The projected-read cache's reservation inside `max_bytes`:
/// `NAMIDB_PROJECTED_READ_CACHE_MIB` when set (clamped to the maximum),
/// otherwise an eighth of the maximum, at most 1 GiB; `0` when
/// `NAMIDB_PROJECTED_NODE_READS=0` turns the route off.
fn projected_read_reservation(max_bytes: usize) -> usize {
    if crate::background::env_flag_off(crate::read::PROJECTED_NODE_READS_ENV) {
        return 0;
    }
    match std::env::var(PROJECTED_READ_CACHE_MIB_ENV)
        .ok()
        .and_then(|raw| raw.trim().parse::<usize>().ok())
    {
        Some(mib) => mib.saturating_mul(1024 * 1024).min(max_bytes),
        None => {
            (max_bytes / DEFAULT_PROJECTED_READ_SHARE_DIVISOR).min(DEFAULT_PROJECTED_READ_CEILING)
        }
    }
}

fn parse_optional_exact_bytes(
    name: &str,
    raw: Option<std::ffi::OsString>,
    empty_is_unset: bool,
) -> Result<Option<usize>, String> {
    let Some(raw) = raw else {
        return Ok(None);
    };
    let raw = raw
        .into_string()
        .map_err(|_| format!("{name} is not valid UTF-8"))?;
    let raw = raw.trim();
    if raw.is_empty() && empty_is_unset {
        return Ok(None);
    }
    raw.parse::<usize>()
        .map(Some)
        .map_err(|error| format!("{name} must be an exact non-negative byte count: {error}"))
}

/// Validate the aggregate cache configuration before any process-wide cache
/// singleton samples it.
///
/// Storage remains usable as an embedded library when an application does not
/// call this function, but the official server invokes it at startup and
/// fails closed. That prevents a typo in a production memory rail from
/// silently selecting the 1 GiB default.
pub fn validate_cache_configuration() -> Result<(), String> {
    parse_optional_exact_bytes(
        "NAMIDB_CACHE_MAX_BYTES",
        std::env::var_os("NAMIDB_CACHE_MAX_BYTES"),
        false,
    )?;
    parse_optional_exact_bytes(
        "NAMIDB_SEARCH_INDEX_CACHE_MAX_BYTES",
        std::env::var_os("NAMIDB_SEARCH_INDEX_CACHE_MAX_BYTES"),
        true,
    )?;
    // The remaining exact-byte memory rails resolve through their own lazily
    // sampled parsers, each of which falls back to a much larger default on a
    // malformed value. Validating them here keeps a typo in any one of them
    // from silently widening the process memory plan.
    for name in [
        "NAMIDB_RAM_PAGE_CACHE_MAX_BYTES",
        crate::search_workspace::SEARCH_WORKSPACE_MAX_BYTES_ENV,
        crate::search_workspace::SEARCH_MAX_RESULT_BYTES_ENV,
        crate::search_workspace::BM25_MAX_DOCUMENT_BYTES_ENV,
    ] {
        parse_optional_exact_bytes(name, std::env::var_os(name), true)?;
    }
    // An enum, not a byte rail, but a typo must not silently pick a device
    // mode either.
    if let Some(raw) = std::env::var_os(crate::range_cache::NVME_CACHE_DIRECT_IO_ENV) {
        let raw = raw.into_string().map_err(|_| {
            format!(
                "{} is not valid UTF-8",
                crate::range_cache::NVME_CACHE_DIRECT_IO_ENV
            )
        })?;
        if !raw.trim().is_empty() && crate::range_cache::DirectIoMode::parse(&raw).is_none() {
            return Err(format!(
                "{} must be auto, on or off, got {raw:?}",
                crate::range_cache::NVME_CACHE_DIRECT_IO_ENV
            ));
        }
    }
    Ok(())
}

/// 3.8: the process serves as a replica (`--role replica`): set by the
/// server binary at boot, before any cache exists.
static REPLICA_PROCESS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Declare that this process serves only follower namespaces (3.8). The
/// server binary calls it at boot for `--role replica`, before storage
/// opens. The process-wide node-view cache is then never created (a
/// replica reads node views through its followers' private caches), and
/// those private caches share the node-view tier's place inside
/// `NAMIDB_CACHE_MAX_BYTES` instead of each taking a budget of its own on
/// top of it. Embedded users and tests that run primaries and followers in
/// one process leave it unset and keep the 3.7 sizing.
pub fn set_replica_process(replica: bool) {
    REPLICA_PROCESS.store(replica, std::sync::atomic::Ordering::Relaxed);
}

/// Whether [`set_replica_process`] declared a replica process.
pub fn replica_process() -> bool {
    REPLICA_PROCESS.load(std::sync::atomic::Ordering::Relaxed)
}

/// 3.7: the process memory ceiling (`NAMIDB_MEMORY_MAX_BYTES`, resolved)
/// the server runs under, `0` when none; see [`set_memory_ceiling_bytes`].
static MEMORY_CEILING_BYTES: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

/// Share of the memory ceiling the caches get by default (3.7): the
/// statements' working memory may reserve up to 75% of the ceiling (the
/// server's query-memory pool), so caches and statements together fit under
/// it by construction.
pub const DEFAULT_CACHE_CEILING_PERCENT: usize = 25;

/// `NAMIDB_CACHE_MAX_BYTES_FROM_CEILING=0` keeps the 3.6 default (1 GiB
/// whatever the ceiling).
pub const CACHE_MAX_FROM_CEILING_ENV: &str = "NAMIDB_CACHE_MAX_BYTES_FROM_CEILING";

/// Register the process memory ceiling before storage opens. The server
/// calls it once at startup; `0` means none.
pub fn set_memory_ceiling_bytes(bytes: usize) {
    MEMORY_CEILING_BYTES.store(bytes, std::sync::atomic::Ordering::Relaxed);
}

/// The process memory ceiling registered with [`set_memory_ceiling_bytes`]
/// (`0` when none).
pub fn memory_ceiling_bytes() -> usize {
    MEMORY_CEILING_BYTES.load(std::sync::atomic::Ordering::Relaxed)
}

/// The default aggregate cache limit: [`DEFAULT_CACHE_MAX_BYTES`], or less
/// under a small memory ceiling ([`DEFAULT_CACHE_CEILING_PERCENT`] of it).
pub fn default_cache_max_bytes() -> usize {
    default_cache_max_for(
        MEMORY_CEILING_BYTES.load(std::sync::atomic::Ordering::Relaxed),
        std::env::var(CACHE_MAX_FROM_CEILING_ENV)
            .map_or(true, |value| !matches!(value.trim(), "0" | "off" | "false")),
    )
}

fn default_cache_max_for(ceiling: usize, from_ceiling: bool) -> usize {
    if !from_ceiling || ceiling == 0 {
        return DEFAULT_CACHE_MAX_BYTES;
    }
    let share = ((ceiling as u128 * DEFAULT_CACHE_CEILING_PERCENT as u128) / 100) as usize;
    DEFAULT_CACHE_MAX_BYTES.min(share)
}

/// Read the exact-byte aggregate cache limit.
///
/// An unset value uses [`default_cache_max_bytes`]: 1 GiB, or a quarter of
/// the process memory ceiling when that is smaller (3.7). The official server
/// validates malformed values before opening storage. Embedded callers that
/// bypass startup validation retain the historical fallback, but receive an
/// explicit error log instead of a silent, potentially surprising 1 GiB cap.
/// `0` disables all process-wide shared caches.
pub fn cache_max_bytes() -> usize {
    match parse_optional_exact_bytes(
        "NAMIDB_CACHE_MAX_BYTES",
        std::env::var_os("NAMIDB_CACHE_MAX_BYTES"),
        false,
    ) {
        Ok(Some(bytes)) => bytes,
        Ok(None) => default_cache_max_bytes(),
        Err(error) => {
            let fallback = default_cache_max_bytes();
            tracing::error!(
                %error,
                fallback_bytes = fallback,
                "invalid aggregate cache limit; embedded caller bypassed startup validation"
            );
            fallback
        }
    }
}

/// Optional exact-byte reservation for the shared decoded vector/full-text
/// index pool. The value is carved out of [`cache_max_bytes`], never added on
/// top of it. `None` retains proportional legacy allocation; `Some(0)`
/// deliberately disables decoded search-index caching.
pub fn search_index_cache_max_bytes() -> Option<usize> {
    match parse_optional_exact_bytes(
        "NAMIDB_SEARCH_INDEX_CACHE_MAX_BYTES",
        std::env::var_os("NAMIDB_SEARCH_INDEX_CACHE_MAX_BYTES"),
        true,
    ) {
        Ok(bytes) => bytes,
        Err(error) => {
            tracing::error!(
                %error,
                "invalid search-index cache reservation; embedded caller bypassed startup validation"
            );
            None
        }
    }
}

/// The range-page tier's default request is at least
/// `1 / DEFAULT_RANGE_PAGE_SHARE_DIVISOR` of `NAMIDB_CACHE_MAX_BYTES` (3.8).
pub const DEFAULT_RANGE_PAGE_SHARE_DIVISOR: usize = 4;

/// Requested exact-byte RAM budget for immutable object-range pages under
/// the current [`cache_max_bytes`]; see [`requested_ram_page_cache_bytes_for`].
pub fn requested_ram_page_cache_bytes() -> usize {
    requested_ram_page_cache_bytes_for(cache_max_bytes())
}

/// Requested exact-byte RAM budget for immutable object-range pages when the
/// aggregate cache maximum is `max_bytes`.
///
/// An explicit `NAMIDB_RAM_PAGE_CACHE_MAX_BYTES` wins. Otherwise the request
/// is the larger of [`DEFAULT_RAM_PAGE_CACHE_MAX_BYTES`] and a quarter of
/// `max_bytes` (3.8; 3.7 asked for the fixed 1.5 GiB whatever the maximum,
/// so a 77 GB maximum gave the range pages, which hold every paged read and
/// the NVMe tier's RAM side, about 1.2 GB unless the operator set the tier
/// by hand). Like every request it is then fitted into the maximum with the
/// other tiers, so it never raises the process bound.
pub fn requested_ram_page_cache_bytes_for(max_bytes: usize) -> usize {
    match parse_optional_exact_bytes(
        "NAMIDB_RAM_PAGE_CACHE_MAX_BYTES",
        std::env::var_os("NAMIDB_RAM_PAGE_CACHE_MAX_BYTES"),
        true,
    ) {
        Ok(Some(bytes)) => bytes,
        Ok(None) => default_ram_page_cache_request(max_bytes),
        Err(error) => {
            // Resolving to zero here would silently disable an explicitly
            // requested memory tier, which is the opposite of the operator's
            // intent. The official server rejects this at startup; an embedded
            // caller that skipped validation gets the unset behaviour instead.
            tracing::error!(
                %error,
                "invalid RAM page cache reservation; embedded caller bypassed startup validation"
            );
            default_ram_page_cache_request(max_bytes)
        }
    }
}

fn default_ram_page_cache_request(max_bytes: usize) -> usize {
    // This tier SHOULD be on by default: the paged readers — V5/VG6 vector
    // bodies, FT4 postings, paged property indexes and the paged edge CSR —
    // serve point lookups out of small authenticated ranges, and without it
    // every one of those is a real object-store round trip. It is a carve-out
    // of `NAMIDB_CACHE_MAX_BYTES` rather than an addition to it, so enabling
    // it would not raise the process memory bound.
    //
    // Both correctness blockers that kept this tier off are fixed: a RAM-only
    // tier is a pure in-memory cache with no background workers and no runtime
    // affinity (see `RangeCacheBackend`), and an *inferred* immutability pin —
    // a store exposing neither version nor ETag — now refuses the shared cache
    // outright instead of colliding on a constant path+range token (see
    // `PinnedObjectRangeSource::from_create_only_meta`).
    //
    // The remaining gate was test debt — integration tests pinning exact
    // object-store GET counts that a warm cache legitimately reduces. Those
    // assertions were audited when this default flipped ON: barrier pins are
    // HEADs and bypass the cache (still exact), and byte/GET envelopes hold
    // because per-test namespaces give every object a unique cache key, so a
    // test's own first read is still a real store round trip.
    DEFAULT_RAM_PAGE_CACHE_MAX_BYTES.max(max_bytes / DEFAULT_RANGE_PAGE_SHARE_DIVISOR)
}

/// Process-wide effective capacity plan. Environment configuration is sampled
/// once because the shared cache instances cannot be resized after creation.
pub fn shared_cache_capacities() -> CacheCapacities {
    static CAPACITIES: OnceLock<CacheCapacities> = OnceLock::new();
    *CAPACITIES.get_or_init(|| {
        let max_bytes = cache_max_bytes();
        let capacities = CacheCapacities::requested_from_env(max_bytes)
            .scaled_with_projected_reservation(
                max_bytes,
                projected_read_reservation(max_bytes),
                search_index_cache_max_bytes(),
                default_node_view_reservation(max_bytes),
            );
        tracing::info!(
            cache_max_bytes = capacities.max_bytes,
            cache_assigned_bytes = capacities.total_capacity_bytes(),
            sst_cache_bytes = capacities.sst_capacity_bytes(),
            search_index_cache_bytes = capacities.search_index_capacity_bytes(),
            cache_path_registry_bytes = capacities.path_registry_capacity_bytes(),
            range_page_cache_bytes = capacities.range_page_capacity_bytes(),
            index_page_cache_bytes = capacities.index_page_capacity_bytes(),
            text_block_cache_bytes = capacities.text_block_capacity_bytes(),
            node_cache_bytes = capacities.node_view_capacity_bytes(),
            adjacency_cache_bytes = capacities.adjacency_capacity_bytes(),
            label_member_cache_bytes = capacities.label_member_capacity_bytes(),
            projected_read_cache_bytes = capacities.projected_read_capacity_bytes(),
            "resolved process-wide cache capacities"
        );
        // 3.8: the working floors of the proportional tiers. An explicit
        // budget below its floor is honoured, with a warning: only the
        // proportional split is held at the floors.
        for floor in capacities.tier_floors() {
            if floor.is_below() {
                tracing::warn!(
                    tier = floor.tier,
                    capacity_bytes = floor.capacity_bytes,
                    floor_bytes = floor.floor_bytes,
                    "cache tier below its working floor: an explicit budget is smaller than \
                     what one working set needs, expect repeated store reads"
                );
            } else {
                tracing::info!(
                    tier = floor.tier,
                    capacity_bytes = floor.capacity_bytes,
                    floor_bytes = floor.floor_bytes,
                    "cache tier working floor"
                );
            }
        }
        // adjacency_cache_bytes=0 reads like a budget-split bug in the field
        // (fourth field report, item 62); say why.
        if capacities.adjacency_capacity_bytes() == 0 {
            tracing::info!(
                "adjacency (CSR) cache disabled: NAMIDB_ADJACENCY turns it off \
                 or the cache maximum is 0; graph expansions read the paged \
                 edge SST path"
            );
        }
        capacities
    })
}

/// Sum of the effective capacities assigned to all shared cache tiers.
pub fn shared_cache_capacity_bytes() -> usize {
    shared_cache_capacities().total_capacity_bytes()
}

/// Sum of the currently resident, cache-accounted bytes in all shared tiers.
///
/// This reports cache residency only; objects cloned into active queries may
/// outlive their cache entry and are outside this P0 counter.
pub fn shared_cache_usage_bytes() -> usize {
    let sst = crate::cache::shared_sst_cache()
        .as_ref()
        .map_or(0, crate::cache::SstCache::aggregate_usage_bytes);
    let nodes = crate::node_cache::shared_node_cache()
        .as_ref()
        .map_or(0, |cache| cache.used_bytes());
    let adjacency = crate::adjacency::shared_adjacency_cache()
        .as_ref()
        .map_or(0, |cache| cache.used_bytes());
    // 3.8: in a replica process the followers' private node views hold the
    // node-view share inside the maximum (`replica_node_views`).
    let replica_nodes = if replica_process() {
        crate::follower::private_node_cache_bytes().1
    } else {
        0
    };
    let range_pages = crate::range_cache::shared_range_cache_usage_bytes();
    let label_members = crate::label_members::label_members_cache_bytes();
    sst.saturating_add(nodes)
        .saturating_add(replica_nodes)
        .saturating_add(adjacency)
        .saturating_add(label_members)
        .saturating_add(range_pages)
        .saturating_add(crate::read::projected_read_cache_bytes())
        .saturating_add(crate::sst::paged_index::index_page_cache_bytes())
        .saturating_add(text_block_cache_usage_bytes())
}

/// Bytes the decoded full-text block cache holds (0 without `text-index`).
fn text_block_cache_usage_bytes() -> usize {
    #[cfg(feature = "text-index")]
    {
        crate::sst::text::v4::text_block_cache_bytes()
    }
    #[cfg(not(feature = "text-index"))]
    {
        0
    }
}

/// The node-view tier's default reservation (see
/// [`DEFAULT_NODE_VIEW_SHARE_DIVISOR`]): `None` when the tier is off or
/// `NAMIDB_NODE_CACHE_BUDGET_MIB` asks for an explicit proportional request.
fn default_node_view_reservation(max_bytes: usize) -> Option<usize> {
    (env_enabled("NAMIDB_NODE_CACHE") && std::env::var_os("NAMIDB_NODE_CACHE_BUDGET_MIB").is_none())
        .then_some(max_bytes / DEFAULT_NODE_VIEW_SHARE_DIVISOR)
}

pub(crate) fn legacy_budget_bytes(name: &str, default_mib: usize) -> usize {
    let mib = std::env::var(name)
        .ok()
        .and_then(|value| value.parse::<usize>().ok())
        .unwrap_or(default_mib);
    mib.saturating_mul(1024 * 1024)
}

fn env_enabled(name: &str) -> bool {
    std::env::var(name)
        .map(|value| value != "0")
        .unwrap_or(true)
}

#[cfg(test)]
mod tests {
    #[test]
    fn default_cache_max_is_a_quarter_of_a_small_memory_ceiling() {
        const GIB: usize = 1024 * 1024 * 1024;
        // No ceiling, or the switch off: 1 GiB as in 3.6.
        assert_eq!(
            super::default_cache_max_for(0, true),
            DEFAULT_CACHE_MAX_BYTES
        );
        assert_eq!(
            super::default_cache_max_for(GIB, false),
            DEFAULT_CACHE_MAX_BYTES
        );
        // A 2 GiB container's 90% ceiling: a quarter of it.
        let ceiling = 2 * GIB / 10 * 9;
        assert_eq!(super::default_cache_max_for(ceiling, true), ceiling / 4);
        // Large ceilings keep 1 GiB.
        assert_eq!(
            super::default_cache_max_for(16 * GIB, true),
            DEFAULT_CACHE_MAX_BYTES
        );
    }

    use super::*;

    fn requested(values: [usize; CACHE_TIER_COUNT]) -> CacheCapacities {
        CacheCapacities::from_array(usize::MAX, values)
    }

    #[test]
    fn proportional_scaling_never_exceeds_global_max() {
        let mib = 1024 * 1024;
        let legacy = [
            256 * mib,
            256 * mib,
            512 * mib,
            64 * mib,
            256 * mib,
            256 * mib,
            64 * mib,
            1024 * mib,
            32 * mib,
            0,
            256 * mib,
            512 * mib,
        ];
        let plan = requested(legacy).scaled_to(DEFAULT_CACHE_MAX_BYTES);

        assert_eq!(plan.total_capacity_bytes(), DEFAULT_CACHE_MAX_BYTES);
        assert!(plan
            .as_array()
            .iter()
            .zip(legacy)
            .all(|(effective, ceiling)| *effective <= ceiling));
        assert_eq!(
            plan,
            requested(legacy).scaled_to(DEFAULT_CACHE_MAX_BYTES),
            "rounding allocation must be deterministic"
        );
    }

    #[test]
    fn ceilings_are_preserved_when_they_fit() {
        let legacy = [100, 90, 80, 70, 60, 50, 40, 30, 25, 0, 20, 10];
        let plan = requested(legacy).scaled_to(1024);
        assert_eq!(plan.as_array(), legacy);
        assert_eq!(plan.total_capacity_bytes(), legacy.iter().sum::<usize>());
        assert_eq!(
            plan.sst_capacity_bytes(),
            legacy[..9].iter().sum::<usize>(),
            "the path registry is part of the SST/global capacity plan"
        );
    }

    #[test]
    fn zero_max_disables_every_tier() {
        let plan = requested([usize::MAX; CACHE_TIER_COUNT]).scaled_to(0);
        assert_eq!(plan.total_capacity_bytes(), 0);
        assert_eq!(plan.sst_capacity_bytes(), 0);
        assert_eq!(plan.node_view_capacity_bytes(), 0);
        assert_eq!(plan.adjacency_capacity_bytes(), 0);
    }

    #[test]
    fn the_label_member_share_comes_out_of_the_adjacency_tier() {
        let mut values = [0; CACHE_TIER_COUNT];
        values[11] = 800 * 1024 * 1024;
        let plan = requested(values);
        let labels = plan.label_member_capacity_bytes();
        if crate::label_members::label_members_env_enabled() {
            assert_eq!(labels, 100 * 1024 * 1024);
        } else {
            assert_eq!(labels, 0);
        }
        assert_eq!(
            plan.adjacency_capacity_bytes() + labels,
            800 * 1024 * 1024,
            "the two shares add up to the tier, so the total is unchanged"
        );
        assert_eq!(plan.total_capacity_bytes(), 800 * 1024 * 1024);
    }

    #[test]
    fn sub_tier_byte_max_is_distributed_without_overflow() {
        let plan = requested([1; CACHE_TIER_COUNT]).scaled_to(4);
        assert_eq!(plan.as_array(), [1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0]);
        assert_eq!(plan.total_capacity_bytes(), 4);
    }

    #[test]
    fn explicit_search_reservation_is_carved_out_before_other_tiers() {
        let requested = requested([100; CACHE_TIER_COUNT]);
        let plan = requested.scaled_with_search_reservation(1_000, Some(700));

        assert_eq!(plan.search_index_capacity_bytes(), 700);
        assert_eq!(plan.total_capacity_bytes(), 1_000);
        assert_eq!(
            plan.as_array()
                .iter()
                .enumerate()
                .filter(|(index, _)| *index != 7)
                .map(|(_, bytes)| *bytes)
                .sum::<usize>(),
            300
        );
    }

    #[test]
    fn explicit_search_reservation_is_clamped_to_global_max() {
        let plan =
            requested([100; CACHE_TIER_COUNT]).scaled_with_search_reservation(512, Some(4_096));
        assert_eq!(plan.search_index_capacity_bytes(), 512);
        assert_eq!(plan.total_capacity_bytes(), 512);
    }

    /// The 3.6 default plan's requests (no search features), in MiB, with the
    /// adjacency tier's `max / 4` at 1 GiB.
    fn default_requests() -> CacheCapacities {
        let mib = 1024 * 1024;
        requested([
            256 * mib,
            256 * mib,
            512 * mib,
            64 * mib,
            256 * mib,
            256 * mib,
            64 * mib,
            0,
            32 * mib,
            1536 * mib,
            256 * mib,
            512 * mib,
        ])
    }

    /// The default requests with both search features' 1 GiB.
    fn default_requests_with_search() -> CacheCapacities {
        let mut values = default_requests().as_array();
        values[7] = 1024 * 1024 * 1024;
        requested(values)
    }

    /// 3.8: at 64 MiB, 1 GiB and 14 GiB every floored tier keeps at least
    /// its working floor (or its own smaller request), no tier exceeds its
    /// request, and the sum stays within the maximum.
    #[test]
    fn every_tier_keeps_its_working_floor_when_requests_do_not_fit() {
        let mib = 1024 * 1024;
        for max in [64 * mib, 1024 * mib, 14 * 1024 * mib] {
            let requests = default_requests_with_search().as_array();
            let plan = default_requests_with_search().scaled_to(max);
            assert!(plan.total_capacity_bytes() <= max, "{max}");
            let floors = tier_floors(max);
            for (tier, (capacity, request)) in plan.as_array().iter().zip(requests).enumerate() {
                assert!(
                    *capacity >= floors[tier].min(request),
                    "{max}: tier {tier} got {capacity}, floor {}",
                    floors[tier]
                );
                assert!(*capacity <= request, "{max}: tier {tier}");
            }
            assert!(plan.tier_floors().iter().all(|floor| !floor.is_below()));
            assert_eq!(plan.tier_floors().len(), 6);
        }
        // At 64 MiB the floors are max/16, max/32, max/64 and max/8.
        let plan = default_requests_with_search().scaled_to(64 * mib);
        assert!(plan.sst_body_bytes >= 4 * mib && plan.edge_reader_bytes >= 4 * mib);
        assert!(plan.sst_metadata_bytes >= 2 * mib && plan.bloom_filter_bytes >= 2 * mib);
        assert!(plan.path_registry_bytes >= mib && plan.search_index_bytes >= 8 * mib);
        // At 14 GiB they are capped at 128, 64, 32 and 256 MiB.
        assert_eq!(
            tier_floors(14 * 1024 * mib),
            [
                128 * mib,
                0,
                0,
                64 * mib,
                0,
                128 * mib,
                64 * mib,
                256 * mib,
                32 * mib,
                0,
                0,
                0
            ]
        );
        // Requests that fit are not raised to a floor.
        let plan = requested([mib; CACHE_TIER_COUNT]).scaled_to(1024 * mib);
        assert_eq!(plan.as_array(), [mib; CACHE_TIER_COUNT]);
    }

    /// 3.8: an explicit budget below its floor is honoured and reported.
    #[test]
    fn an_explicit_budget_below_its_floor_is_kept_and_reported() {
        let mib = 1024 * 1024;
        let mut values = default_requests_with_search().as_array();
        values[6] = mib; // NAMIDB_BLOOM_FILTER_CACHE_BUDGET_MIB=1
        let plan = requested(values).scaled_to(1024 * mib);
        assert_eq!(plan.bloom_filter_bytes, mib);
        let below: Vec<&str> = plan
            .tier_floors()
            .into_iter()
            .filter(CacheTierFloor::is_below)
            .map(|floor| floor.tier)
            .collect();
        assert_eq!(below, ["bloom_filters"]);
        // A tier that is off is not below its floor.
        values[6] = 0;
        let plan = requested(values).scaled_to(1024 * mib);
        assert!(plan.tier_floors().iter().all(|floor| !floor.is_below()));
    }

    /// 3.8: the range-page tier asks for a quarter of a large maximum and
    /// for 3.7's 1.5 GiB under a small one.
    #[test]
    fn the_range_page_request_grows_with_the_maximum() {
        let gib = 1024 * 1024 * 1024;
        assert_eq!(
            super::default_ram_page_cache_request(0),
            DEFAULT_RAM_PAGE_CACHE_MAX_BYTES
        );
        assert_eq!(
            super::default_ram_page_cache_request(gib),
            DEFAULT_RAM_PAGE_CACHE_MAX_BYTES
        );
        assert_eq!(super::default_ram_page_cache_request(72 * gib), 18 * gib);
    }

    #[test]
    fn the_projected_read_share_is_inside_the_maximum() {
        let mib = 1024 * 1024;
        for max in [
            DEFAULT_CACHE_MAX_BYTES,
            8 * DEFAULT_CACHE_MAX_BYTES,
            64 * mib,
            0,
        ] {
            let projected =
                (max / DEFAULT_PROJECTED_READ_SHARE_DIVISOR).min(DEFAULT_PROJECTED_READ_CEILING);
            let without = default_requests().scaled_with_reservations(
                max,
                None,
                Some(max / DEFAULT_NODE_VIEW_SHARE_DIVISOR),
            );
            let plan = default_requests().scaled_with_projected_reservation(
                max,
                projected,
                None,
                Some(max / DEFAULT_NODE_VIEW_SHARE_DIVISOR),
            );
            assert_eq!(plan.projected_read_capacity_bytes(), projected);
            assert_eq!(plan.max_bytes, max);
            assert!(
                plan.total_capacity_bytes() <= max,
                "{max}: {} assigned",
                plan.total_capacity_bytes()
            );
            // No tier grows to make room.
            for (new, old) in plan.as_array().iter().zip(without.as_array()) {
                assert!(*new <= old);
            }
        }
        // An explicit request larger than the maximum is clamped to it.
        let plan =
            default_requests().scaled_with_projected_reservation(64 * mib, usize::MAX, None, None);
        assert_eq!(plan.projected_read_capacity_bytes(), 64 * mib);
        assert_eq!(plan.total_capacity_bytes(), 64 * mib);
    }

    #[test]
    fn the_node_view_share_is_reserved_before_the_other_tiers_are_fitted() {
        let max = DEFAULT_CACHE_MAX_BYTES;
        let legacy = default_requests().scaled_with_reservations(max, None, None);
        let plan = default_requests().scaled_with_reservations(
            max,
            None,
            Some(max / DEFAULT_NODE_VIEW_SHARE_DIVISOR),
        );
        assert!(legacy.node_view_capacity_bytes() < 70 * 1024 * 1024);
        assert_eq!(plan.node_view_capacity_bytes(), max / 4);
        assert_eq!(plan.total_capacity_bytes(), max);
        assert_eq!(plan.max_bytes, max);
        // Every other tier shrinks in proportion, none grows.
        for (index, (new, old)) in plan.as_array().iter().zip(legacy.as_array()).enumerate() {
            if index != 10 {
                assert!(*new <= old, "tier {index}: {new} > {old}");
            }
        }
        // A large maximum: the share no longer forces the others to scale.
        let big = 8 * DEFAULT_CACHE_MAX_BYTES;
        let plan = default_requests().scaled_with_reservations(big, None, Some(big / 4));
        assert_eq!(plan.node_view_capacity_bytes(), big / 4);
        // The decoded index pages' and full-text blocks' shares come out of
        // the range-page tier.
        assert_eq!(
            plan.range_page_capacity_bytes()
                + plan.index_page_capacity_bytes()
                + plan.text_block_capacity_bytes(),
            1536 * 1024 * 1024
        );
        #[cfg(feature = "text-index")]
        assert_eq!(
            plan.text_block_capacity_bytes(),
            1536 * 1024 * 1024 / TEXT_BLOCK_SHARE_DIVISOR
        );
        assert!(plan.total_capacity_bytes() <= big);
    }

    #[test]
    fn an_explicit_search_reservation_comes_before_the_node_view_share() {
        let plan = requested([100; CACHE_TIER_COUNT]).scaled_with_reservations(
            1_000,
            Some(900),
            Some(250),
        );
        assert_eq!(plan.search_index_capacity_bytes(), 900);
        assert_eq!(plan.node_view_capacity_bytes(), 100);
        assert_eq!(plan.total_capacity_bytes(), 1_000);

        let plan = requested([100; CACHE_TIER_COUNT]).scaled_with_reservations(
            1_000,
            Some(300),
            Some(250),
        );
        assert_eq!(plan.search_index_capacity_bytes(), 300);
        assert_eq!(plan.node_view_capacity_bytes(), 250);
        assert_eq!(plan.total_capacity_bytes(), 1_000);

        let plan = requested([100; CACHE_TIER_COUNT]).scaled_with_reservations(0, None, Some(250));
        assert_eq!(plan.total_capacity_bytes(), 0);
    }

    #[test]
    fn exact_byte_parser_is_strict_but_allows_empty_optional_reservation() {
        assert_eq!(
            parse_optional_exact_bytes(
                "NAMIDB_CACHE_MAX_BYTES",
                Some(" 1073741824 ".into()),
                false,
            ),
            Ok(Some(1_073_741_824))
        );
        assert_eq!(
            parse_optional_exact_bytes(
                "NAMIDB_SEARCH_INDEX_CACHE_MAX_BYTES",
                Some("".into()),
                true,
            ),
            Ok(None)
        );
        assert!(
            parse_optional_exact_bytes("NAMIDB_CACHE_MAX_BYTES", Some("2GiB".into()), false,)
                .unwrap_err()
                .contains("exact non-negative byte count")
        );
        assert!(
            parse_optional_exact_bytes("NAMIDB_CACHE_MAX_BYTES", Some("".into()), false,).is_err()
        );
    }
}
