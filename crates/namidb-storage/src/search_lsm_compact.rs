//! Physical Search-LSM base-compaction planning and CAS rebase.
//!
//! The expensive builders are deliberately separate from this pure contract:
//! a prepare captures one complete active prefix and uploads one immutable
//! full base, then install may replace that prefix only when the generation,
//! catalog, physical descriptors, coverage proof, and every captured list
//! prefix still match. Ordinary flushes append after those prefixes and are
//! preserved.
//!
//! Without `vector-index` or `text-index` no search body can be rebuilt, so the
//! builder half of this module is inert while the pure planning/CAS contract
//! still compiles and is still tested. That build alone waives the resulting
//! dead-code diagnostics.
#![cfg_attr(
    not(any(feature = "vector-index", feature = "text-index")),
    allow(dead_code, unused_imports, unused_variables, unused_mut)
)]

use std::cmp::Reverse;
use std::collections::{BTreeMap, BinaryHeap, HashSet};
use std::ops::Range;
use std::sync::Arc;
use std::time::Instant;

use bytes::Bytes;
use chrono::Utc;
use object_store::path::Path;
use object_store::ObjectStore;
// `head` lives on the 0.13 extension trait and is only reached by the search
// builders, so the import follows the same gate as its single call site.
#[cfg(any(feature = "vector-index", feature = "text-index"))]
use object_store::ObjectStoreExt;
use uuid::Uuid;
use xxhash_rust::xxh3::Xxh3;

use namidb_core::{LabelDef, NodeId, Value};

use crate::error::{Error, Result};
use crate::manifest::{
    KindSpecificStats, LoadedManifest, Manifest, SstDescriptor, SstKind, SstLevel,
};
use crate::memtable::MemtableSnapshot;
use crate::paths::NamespacePaths;
use crate::search_lsm::{
    legacy_base_content_fingerprint, validate_search_lsm, CoverageDisposition, SearchEventRange,
    SearchLsmKind, SearchLsmState, SearchLsmStatus, SearchSegmentFormat, SearchSegmentPayload,
    SearchSegmentRef, SearchSegmentRole, SearchSegmentStats, SearchStatValue,
    MAX_ACTIVE_SEARCH_SEGMENTS,
};
use crate::sst::search_delta::{
    reconcile_node_versions, SearchFilterValue, SearchVersionOperation, SearchVersionRangeSource,
    SearchVersionRecord, SearchVersionTableReader,
};

const SEARCH_LSM_MAX_SEGMENTS_ENV: &str = "NAMIDB_SEARCH_LSM_MAX_SEGMENTS";
const SEARCH_LSM_COMPACT_SEGMENTS_ENV: &str = "NAMIDB_SEARCH_LSM_COMPACT_SEGMENTS";
const SEARCH_LSM_BASE_COMPACT_BYTES_ENV: &str = "NAMIDB_SEARCH_LSM_BASE_COMPACT_BYTES";
const SEARCH_LSM_BASE_STALE_PERCENT_ENV: &str = "NAMIDB_SEARCH_LSM_BASE_STALE_PERCENT";
const SEARCH_LSM_FORCE_BASE_COMPACTION_ENV: &str = "NAMIDB_SEARCH_LSM_FORCE_BASE_COMPACTION";
const SEARCH_LSM_VECTOR_BASE_DELTA_ROWS_ENV: &str = "NAMIDB_SEARCH_LSM_VECTOR_BASE_DELTA_ROWS";
const SEARCH_LSM_VECTOR_BASE_MAX_INPUT_BYTES_ENV: &str =
    "NAMIDB_SEARCH_LSM_VECTOR_BASE_MAX_INPUT_BYTES";
/// 3.8 W4 (ingest-stall fix 3): flat delta rows, as a percent of the base's
/// rows, that make a vector base rebuild due (`0` = only the fixed row bound,
/// the 3.7 rule).
const SEARCH_LSM_VECTOR_BASE_GROWTH_PERCENT_ENV: &str =
    "NAMIDB_SEARCH_LSM_VECTOR_BASE_GROWTH_PERCENT";
/// 3.8 W4: the absolute cap on the flat delta tail. At this many rows a
/// rebuild is due whatever the base size or write pressure.
const SEARCH_LSM_VECTOR_BASE_MAX_DELTA_ROWS_ENV: &str =
    "NAMIDB_SEARCH_LSM_VECTOR_BASE_MAX_DELTA_ROWS";
/// Flush ceiling. Compaction is due long before it (see
/// [`default_delta_trigger`]); the room between the two absorbs the flushes
/// that land while a compaction runs, so a flush is not refused merely because
/// a merge is in progress.
pub(crate) const DEFAULT_SEARCH_LSM_MAX_SEGMENTS: usize = 24;
/// Similar-sized delta segments that make one routine DeltaRun.
const DEFAULT_SEARCH_LSM_TIER_SEGMENTS: usize = 4;
/// Exact (flat) vector rows a generation may hold in delta segments before
/// they are folded into its clustered base. Every query scans the deltas in
/// full, so this bounds the per-query cost of the unclustered tail.
const DEFAULT_SEARCH_LSM_VECTOR_BASE_DELTA_ROWS: u64 = 32 * 1024;
/// Geometric trigger (3.8 W4): a rebuild is due once the flat tail reaches
/// this percent of the base, within the flat-tail cap (see
/// [`vector_flat_tail_cap`]). While the base holds at most cap * 100 / this
/// percent rows each rebuild grows the base by a constant factor; above that
/// a rebuild comes every cap rows, so over a load of N vectors the total
/// rebuild work is O(N^2 / cap) (review rW45-2). By default the cap is what
/// the resident tail caches hold at the index's dimension: 32,768 rows (the
/// 3.7 rule, O(N^2 / 32k)) at 768 and 1024 dimensions, up to 131,072 at
/// small ones. Removing the cap needs a clustered tier for the tail so
/// queries do not scan it exactly, a storage format change 3.8 does not
/// make. 3.7 rebuilt every 32k rows, whatever the base size: 0.58 ms per
/// stored row on every rebuild in the three-node load test.
const DEFAULT_SEARCH_LSM_VECTOR_BASE_GROWTH_PERCENT: u64 = 25;
/// The most rows the default flat-tail cap allows (every query scans the
/// deltas exactly): 4x the 3.7 row bound, reached only where the resident
/// tail caches hold that many rows (see [`default_vector_flat_tail_cap`]).
/// `NAMIDB_SEARCH_LSM_VECTOR_BASE_MAX_DELTA_ROWS` sets the cap directly.
const DEFAULT_SEARCH_LSM_VECTOR_BASE_MAX_DELTA_ROWS: u64 = 128 * 1024;
/// Share, in percent, of the rows the resident tail caches hold that the
/// default flat-tail cap may use (see [`default_vector_flat_tail_cap`]).
const VECTOR_FLAT_TAIL_CACHE_PERCENT: u64 = 75;
/// A generation whose newest delta is at least this old has stopped taking
/// writes: its remaining flat tail is folded into the base even below
/// [`DEFAULT_SEARCH_LSM_VECTOR_BASE_DELTA_ROWS`].
const VECTOR_BASE_IDLE_SECS: i64 = 60;
/// ... but only once the tail is worth a rebuild: at least this many rows and
/// at least 1/[`VECTOR_BASE_IDLE_BASE_FRACTION`] of the base, so a trickle of
/// writes cannot rebuild a large base for every few rows.
const VECTOR_BASE_IDLE_MIN_ROWS: u64 = 1024;
const VECTOR_BASE_IDLE_BASE_FRACTION: u64 = 64;
const DEFAULT_SEARCH_LSM_BASE_COMPACT_BYTES: u64 = 8 * 1024 * 1024 * 1024;
const DEFAULT_SEARCH_LSM_BASE_STALE_PERCENT: u64 = 800;
const MIN_SEARCH_LSM_SEGMENTS: usize = 2;
/// Fetched-but-not-yet-activated Nodes bodies buffered ahead of the base
/// merge. Matches the DeltaRun pipeline's channel depth: enough to overlap
/// fetch latency with build CPU, small enough that lookahead residency stays
/// a constant, not a corpus fraction.
const SEARCH_BASE_FETCH_LOOKAHEAD: usize = 2;
/// Nodes bodies a base build fetches at once (3.8 W3; 3.7 fetched them one
/// at a time). `1` restores the serial fetch.
pub const SEARCH_BASE_FETCH_CONCURRENCY_ENV: &str = "NAMIDB_SEARCH_BASE_FETCH_CONCURRENCY";
const DEFAULT_SEARCH_BASE_FETCH_CONCURRENCY: usize = 8;
/// Bytes of Nodes bodies a base build has in flight at most (one body is
/// always allowed, whatever its size). The bodies are spooled to disk.
const SEARCH_BASE_FETCH_INFLIGHT_BYTES: u64 = 1024 * 1024 * 1024;

/// [`SEARCH_BASE_FETCH_CONCURRENCY_ENV`], clamped to 1..=64.
fn base_fetch_concurrency() -> usize {
    std::env::var(SEARCH_BASE_FETCH_CONCURRENCY_ENV)
        .ok()
        .and_then(|value| value.trim().parse::<usize>().ok())
        .unwrap_or(DEFAULT_SEARCH_BASE_FETCH_CONCURRENCY)
        .clamp(1, 64)
}

fn base_fetch_inflight_bytes() -> u64 {
    SEARCH_BASE_FETCH_INFLIGHT_BYTES
}

/// A spawned fetch that is aborted when its handle is dropped unconsumed
/// (the builder failed, or the pass was dropped).
struct AbortOnDrop<T>(tokio::task::JoinHandle<T>);

impl<T> Drop for AbortOnDrop<T> {
    fn drop(&mut self) {
        self.0.abort();
    }
}
const EMPTY_BASE_CLASSIFIER_VERSION: u16 = 2;
const EMPTY_DELTA_CLASSIFIER_VERSION: u16 = 3;

/// Physical rewrite shape. Milestone one builds an authoritative base prefix;
/// the explicit mode keeps the proof/install API ready for a bounded
/// delta-only run without conflating its suppression and statistics rules.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum SearchCompactionMode {
    BasePrefix,
    DeltaRun,
}

/// Dual physical policy: bounded tail consolidation is the routine path,
/// while the corpus-wide base rebuild requires an explicit, bytes, or
/// accumulated-staleness trigger.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct SearchCompactionPolicy {
    pub(super) delta_trigger_segments: usize,
    pub(super) hard_segment_cap: usize,
    pub(super) base_compact_bytes: u64,
    pub(super) base_stale_percent: u64,
    pub(super) force_base: bool,
    /// Flat vector delta rows that schedule a clustered base rebuild.
    pub(super) vector_base_delta_rows: u64,
    /// Largest input (descriptor bytes) the opportunistic vector base rebuild
    /// may read: the generation's segments when it folds them, else the Nodes
    /// corpus, a large share of which a node scan holds in memory.
    pub(super) vector_base_max_input_bytes: u64,
    /// 3.8 W4: flat delta rows, in percent of the base rows, at which a
    /// rebuild is due when that is above `vector_base_delta_rows` (`0` =
    /// the fixed bound only).
    pub(super) vector_base_growth_percent: u64,
    /// 3.8 W4: the flat tail's absolute cap: a rebuild is due at this many
    /// delta rows (or `vector_base_delta_rows` when larger) whatever else
    /// holds, write pressure included. `None` (no
    /// `NAMIDB_SEARCH_LSM_VECTOR_BASE_MAX_DELTA_ROWS`): derived per index
    /// from what the resident tail caches hold at its dimension (see
    /// [`default_vector_flat_tail_cap`]).
    pub(super) vector_base_max_delta_rows: Option<u64>,
    /// 3.8 W4 (ingest-stall fix 2): writes are being held back by L0 debt.
    /// Opportunistic vector rebuilds (row bound, idle rule, layout or RaBitQ
    /// upgrades) wait, so the Nodes and edge merges that make room for the
    /// writes are not queued behind a corpus-sized rebuild; and a generation
    /// that took no delta for a while is not "idle" (the stall stopped its
    /// flushes). Repairs, the segment cap and the flat-tail cap still fire.
    pub(super) write_pressure: bool,
}

impl SearchCompactionPolicy {
    pub(super) fn from_env() -> Result<Self> {
        let hard_segment_cap =
            parse_segment_env(SEARCH_LSM_MAX_SEGMENTS_ENV, DEFAULT_SEARCH_LSM_MAX_SEGMENTS)?;
        let default_trigger = default_delta_trigger(hard_segment_cap);
        let delta_trigger_segments =
            parse_segment_env(SEARCH_LSM_COMPACT_SEGMENTS_ENV, default_trigger)?
                .min(hard_segment_cap);
        let base_compact_bytes = parse_positive_u64_env(
            SEARCH_LSM_BASE_COMPACT_BYTES_ENV,
            DEFAULT_SEARCH_LSM_BASE_COMPACT_BYTES,
        )?;
        let base_stale_percent = parse_positive_u64_env(
            SEARCH_LSM_BASE_STALE_PERCENT_ENV,
            DEFAULT_SEARCH_LSM_BASE_STALE_PERCENT,
        )?;
        let force_base = parse_bool_env(SEARCH_LSM_FORCE_BASE_COMPACTION_ENV, false)?;
        let vector_base_delta_rows = parse_positive_u64_env(
            SEARCH_LSM_VECTOR_BASE_DELTA_ROWS_ENV,
            DEFAULT_SEARCH_LSM_VECTOR_BASE_DELTA_ROWS,
        )?;
        let vector_base_max_input_bytes =
            match std::env::var_os(SEARCH_LSM_VECTOR_BASE_MAX_INPUT_BYTES_ENV) {
                Some(_) => parse_positive_u64_env(SEARCH_LSM_VECTOR_BASE_MAX_INPUT_BYTES_ENV, 1)?,
                None => default_vector_base_max_input_bytes(),
            };
        let vector_base_growth_percent = parse_u64_env(
            SEARCH_LSM_VECTOR_BASE_GROWTH_PERCENT_ENV,
            DEFAULT_SEARCH_LSM_VECTOR_BASE_GROWTH_PERCENT,
        )?;
        let vector_base_max_delta_rows =
            match std::env::var_os(SEARCH_LSM_VECTOR_BASE_MAX_DELTA_ROWS_ENV) {
                Some(_) => Some(parse_positive_u64_env(
                    SEARCH_LSM_VECTOR_BASE_MAX_DELTA_ROWS_ENV,
                    DEFAULT_SEARCH_LSM_VECTOR_BASE_MAX_DELTA_ROWS,
                )?),
                None => None,
            };
        Ok(Self {
            delta_trigger_segments,
            hard_segment_cap,
            base_compact_bytes,
            base_stale_percent,
            force_base,
            vector_base_delta_rows,
            vector_base_max_input_bytes,
            vector_base_growth_percent,
            vector_base_max_delta_rows,
            write_pressure: false,
        })
    }

    /// This policy for a basis captured while writes are held back by L0
    /// debt (see [`Self::write_pressure`]).
    pub(super) fn under_write_pressure(self, write_pressure: bool) -> Self {
        Self {
            write_pressure,
            ..self
        }
    }

    /// Scheduling cannot surface configuration errors through its boolean
    /// API. Keep it conservative and visible: malformed settings still wake
    /// the prepare phase, whose validated parser returns the actionable error.
    pub(super) fn for_scheduling() -> Self {
        match Self::from_env() {
            Ok(policy) => policy,
            Err(error) => {
                tracing::warn!(
                    error = %error,
                    "invalid Search-LSM compaction policy; scheduling with conservative defaults"
                );
                Self {
                    delta_trigger_segments: default_delta_trigger(DEFAULT_SEARCH_LSM_MAX_SEGMENTS),
                    hard_segment_cap: DEFAULT_SEARCH_LSM_MAX_SEGMENTS,
                    base_compact_bytes: DEFAULT_SEARCH_LSM_BASE_COMPACT_BYTES,
                    base_stale_percent: DEFAULT_SEARCH_LSM_BASE_STALE_PERCENT,
                    force_base: false,
                    vector_base_delta_rows: DEFAULT_SEARCH_LSM_VECTOR_BASE_DELTA_ROWS,
                    vector_base_max_input_bytes: default_vector_base_max_input_bytes(),
                    vector_base_growth_percent: DEFAULT_SEARCH_LSM_VECTOR_BASE_GROWTH_PERCENT,
                    vector_base_max_delta_rows: None,
                    write_pressure: false,
                }
            }
        }
    }
}

/// Every `NAMIDB_SEARCH_LSM_*` variable this engine reads.
const KNOWN_SEARCH_LSM_ENV: [&str; 9] = [
    SEARCH_LSM_MAX_SEGMENTS_ENV,
    SEARCH_LSM_COMPACT_SEGMENTS_ENV,
    SEARCH_LSM_BASE_COMPACT_BYTES_ENV,
    SEARCH_LSM_BASE_STALE_PERCENT_ENV,
    SEARCH_LSM_FORCE_BASE_COMPACTION_ENV,
    SEARCH_LSM_VECTOR_BASE_DELTA_ROWS_ENV,
    SEARCH_LSM_VECTOR_BASE_MAX_INPUT_BYTES_ENV,
    SEARCH_LSM_VECTOR_BASE_GROWTH_PERCENT_ENV,
    SEARCH_LSM_VECTOR_BASE_MAX_DELTA_ROWS_ENV,
];

/// 3.8 W1: names of set `NAMIDB_SEARCH_LSM_*` variables the engine does not
/// read (a typo in a name is otherwise silently ignored).
pub(super) fn unknown_search_lsm_env() -> Vec<String> {
    unknown_search_lsm_names(std::env::vars_os().filter_map(|(name, _)| name.into_string().ok()))
}

fn unknown_search_lsm_names(names: impl Iterator<Item = String>) -> Vec<String> {
    let mut unknown: Vec<String> = names
        .filter(|name| {
            name.starts_with("NAMIDB_SEARCH_LSM_") && !KNOWN_SEARCH_LSM_ENV.contains(&name.as_str())
        })
        .collect();
    unknown.sort();
    unknown
}

#[cfg(test)]
mod env_validation_tests {
    use super::*;

    #[test]
    fn unknown_search_lsm_names_are_reported_known_ones_are_not() {
        let names = [
            "NAMIDB_SEARCH_LSM_MAX_SEGMENTS",
            "NAMIDB_SEARCH_LSM_VECTOR_BASE_DELTA_ROW",
            "NAMIDB_SEARCH_LSM_VECTOR_BASE_DELTA_ROWS",
            "NAMIDB_OTHER",
        ]
        .map(String::from);
        assert_eq!(
            unknown_search_lsm_names(names.into_iter()),
            vec!["NAMIDB_SEARCH_LSM_VECTOR_BASE_DELTA_ROW".to_string()]
        );
    }
}

fn default_delta_trigger(hard_segment_cap: usize) -> usize {
    hard_segment_cap
        .saturating_sub(2)
        .clamp(MIN_SEARCH_LSM_SEGMENTS, DEFAULT_SEARCH_LSM_TIER_SEGMENTS)
        .min(hard_segment_cap)
}

/// Number of segments at which a generation is under segment pressure: the
/// routine size-tiered choice is abandoned for the newest
/// `delta_trigger_segments` deltas whatever their sizes, so the count always
/// comes down well before the flush ceiling.
fn pressure_segments(policy: SearchCompactionPolicy) -> usize {
    policy
        .delta_trigger_segments
        .saturating_mul(2)
        .min(policy.hard_segment_cap.saturating_sub(2))
        .max(policy.delta_trigger_segments)
}

/// Most deltas one pressure-relief DeltaRun merges.
const MAX_PRESSURE_DELTA_RUN: usize = 16;

/// Deltas up to this size always join a tier.
const TIER_SMALL_DELTA_BYTES: u64 = 1024 * 1024;

/// Length of the newest run of similar-sized deltas (size-tiered selection).
///
/// Walking back from the newest delta, an older delta joins the run while it
/// is at most twice everything newer already in the run (or small). Equal
/// flushes therefore merge four at a time, their outputs merge with each other
/// once there are enough of the same size, and a large consolidated delta is
/// rewritten only when newer data has caught up with it: every row is
/// rewritten O(log(rows)) times instead of once per merge (the newest-suffix
/// rule rewrote every consolidated delta on every routine pass).
fn tiered_delta_run_len(state: &SearchLsmState, descriptors: &[SstDescriptor]) -> usize {
    let mut run = 0usize;
    let mut newer_bytes = 0u64;
    for (segment, descriptor) in state.segments.iter().zip(descriptors).rev() {
        if segment.role != SearchSegmentRole::Delta
            || segment.payload != SearchSegmentPayload::Complete
        {
            break;
        }
        let size = descriptor.size_bytes.max(1);
        // Similar-sized: no more than twice the newer ones combined. Small
        // deltas are cheap to rewrite and always tier together.
        if run > 0 && size > TIER_SMALL_DELTA_BYTES && size > newer_bytes.saturating_mul(2) {
            break;
        }
        newer_bytes = newer_bytes.saturating_add(size);
        run += 1;
    }
    run
}

/// Newest complete deltas, contiguous from the physical tail.
fn trailing_delta_len(state: &SearchLsmState) -> usize {
    state
        .segments
        .iter()
        .rev()
        .take_while(|segment| {
            segment.role == SearchSegmentRole::Delta
                && segment.payload == SearchSegmentPayload::Complete
        })
        .count()
}

/// Half of the process's cgroup memory limit, or unbounded without one. A
/// node-scan base rebuild streams the namespace's Nodes bodies through a k-way
/// merge whose resident inputs were measured at ~45% of their total bytes;
/// within half the limit that stays under a quarter of the process. A segment
/// merge streams its inputs, so the same cap on its (much smaller) segment
/// bytes is conservative.
fn default_vector_base_max_input_bytes() -> u64 {
    cgroup_memory_limit_bytes().map_or(u64::MAX, |limit| limit / 2)
}

/// Finite cgroup v2 (then v1) memory limit of this process, if any.
fn cgroup_memory_limit_bytes() -> Option<u64> {
    let own = std::fs::read_to_string("/proc/self/cgroup")
        .ok()
        .and_then(|groups| {
            groups
                .lines()
                .find_map(|line| line.strip_prefix("0::").map(str::to_owned))
        });
    let mut candidates = Vec::new();
    if let Some(own) = own {
        candidates.push(format!(
            "/sys/fs/cgroup{}/memory.max",
            own.trim_end_matches('/')
        ));
    }
    candidates.push("/sys/fs/cgroup/memory.max".to_owned());
    candidates.push("/sys/fs/cgroup/memory/memory.limit_in_bytes".to_owned());
    candidates.into_iter().find_map(|path| {
        let raw = std::fs::read_to_string(path).ok()?;
        let bytes = raw.trim().parse::<u64>().ok()?;
        // cgroup v1 reports "unlimited" as a huge page-aligned value.
        (bytes > 0 && bytes < (1u64 << 60)).then_some(bytes)
    })
}

/// Flat vector rows held in deltas: every query scans them exactly.
///
/// `input_bytes` is what the rebuild would read: the generation's own
/// segments when they can be merged ([`vector_segments_mergeable`]), the
/// namespace's Nodes corpus otherwise.
/// Whether the generation's vector base predates k-means splits: a cosine
/// or Euclidean base whose descriptor lacks the layout tag.
#[cfg(feature = "vector-index")]
fn vector_base_layout_stale(state: &SearchLsmState, descriptors: &[SstDescriptor]) -> bool {
    state
        .segments
        .iter()
        .zip(descriptors)
        .any(|(segment, descriptor)| {
            segment.role == SearchSegmentRole::Base
                && segment.payload == SearchSegmentPayload::Complete
                && matches!(
                    &descriptor.kind_specific,
                    KindSpecificStats::VectorGraph { metric, entry_medoid, .. }
                        if metric != "dot"
                            && *entry_medoid != crate::sst::vector::v5::VECTOR_V5_KMEANS_LAYOUT
                )
        })
}

#[cfg(not(feature = "vector-index"))]
fn vector_base_layout_stale(_: &SearchLsmState, _: &[SstDescriptor]) -> bool {
    false
}

/// Whether this process opened the generation's base and found it written
/// without the RaBitQ navigation section (by a release before it). Such a
/// base serves through its int8 pages; one rebuild, within the same input
/// bound as any other, writes the section. Older releases ignore the section
/// and never consult this, so a rollback triggers no rebuild.
#[cfg(feature = "vector-index")]
fn vector_base_lacks_rabitq(state: &SearchLsmState, descriptors: &[SstDescriptor]) -> bool {
    state
        .segments
        .iter()
        .zip(descriptors)
        .any(|(segment, descriptor)| {
            segment.role == SearchSegmentRole::Base
                && segment.payload == SearchSegmentPayload::Complete
                && segment.format == crate::search_lsm::SearchSegmentFormat::VectorV5Base
                && crate::sst::vector::v5::base_lacks_rabitq(&descriptor.path)
        })
}

#[cfg(not(feature = "vector-index"))]
fn vector_base_lacks_rabitq(_: &SearchLsmState, _: &[SstDescriptor]) -> bool {
    false
}

fn vector_base_rebuild_due(
    state: &SearchLsmState,
    descriptors: &[SstDescriptor],
    policy: SearchCompactionPolicy,
    now: chrono::DateTime<Utc>,
    input_bytes: u64,
    dim: Option<u32>,
) -> Result<bool> {
    if state.kind != SearchLsmKind::Vector || input_bytes > policy.vector_base_max_input_bytes {
        return Ok(false);
    }
    let mut delta_rows = 0u64;
    let mut base_rows = 0u64;
    let mut newest_delta = None;
    for (segment, descriptor) in state.segments.iter().zip(descriptors) {
        match segment.role {
            SearchSegmentRole::Delta => {
                delta_rows = delta_rows
                    .checked_add(segment.mutation_count)
                    .ok_or_else(|| Error::invariant("Search-LSM delta row count overflows"))?;
                newest_delta = newest_delta.max(Some(descriptor.created_at));
            }
            SearchSegmentRole::Base => base_rows = segment.live_payload_count,
        }
    }
    // 3.8 W4: the flat tail's absolute cap holds whatever else does (every
    // query scans the deltas exactly).
    let tail_cap = vector_flat_tail_cap(policy, dim);
    if newest_delta.is_some() && delta_rows >= tail_cap {
        return Ok(true);
    }
    // 3.8 W4 (ingest-stall fix 2): while writes wait for L0 room, every
    // other rebuild is opportunistic and waits for the pressure to end.
    if policy.write_pressure {
        return Ok(false);
    }
    // A base written before k-means splits is rebuilt once, from its own
    // segments when they fold, within the same input bound as any rebuild.
    if vector_base_layout_stale(state, descriptors) {
        return Ok(true);
    }
    if vector_base_lacks_rabitq(state, descriptors) {
        return Ok(true);
    }
    let Some(newest_delta) = newest_delta else {
        return Ok(false);
    };
    if delta_rows >= vector_base_due_rows(policy, base_rows, tail_cap) {
        return Ok(true);
    }
    let idle = now.signed_duration_since(newest_delta).num_seconds() >= VECTOR_BASE_IDLE_SECS;
    Ok(idle
        && delta_rows >= VECTOR_BASE_IDLE_MIN_ROWS
        && delta_rows >= base_rows / VECTOR_BASE_IDLE_BASE_FRACTION)
}

/// Flat delta rows at which a busy generation's base rebuild is due: the
/// fixed row bound, or (3.8 W4, ingest-stall fix 3) the growth percent of the
/// base when that is larger, never above the flat-tail cap `tail_cap`
/// ([`vector_flat_tail_cap`]).
fn vector_base_due_rows(policy: SearchCompactionPolicy, base_rows: u64, tail_cap: u64) -> u64 {
    let geometric = u64::try_from(
        u128::from(base_rows).saturating_mul(u128::from(policy.vector_base_growth_percent)) / 100,
    )
    .unwrap_or(u64::MAX);
    policy.vector_base_delta_rows.max(geometric).min(tail_cap)
}

/// The flat tail's absolute cap for an index of `dim` dimensions: the
/// configured cap, else [`default_vector_flat_tail_cap`]; never below the
/// fixed row bound (an operator who raised that bound keeps it).
fn vector_flat_tail_cap(policy: SearchCompactionPolicy, dim: Option<u32>) -> u64 {
    policy
        .vector_base_max_delta_rows
        .unwrap_or_else(|| default_vector_flat_tail_cap(dim.and_then(resident_tail_rows)))
        .max(policy.vector_base_delta_rows)
        .max(1)
}

/// Flat-tail rows of `dim` dimensions the resident tail caches hold.
#[cfg(feature = "vector-index")]
fn resident_tail_rows(dim: u32) -> Option<u64> {
    Some(crate::sst::vector::v6::resident_tail_rows(dim))
}

/// Without the vector index there are no resident tail caches.
#[cfg(not(feature = "vector-index"))]
fn resident_tail_rows(_dim: u32) -> Option<u64> {
    None
}

/// The default flat-tail cap, given the rows the resident tail caches hold
/// at the index's dimension (`None`: dimension unknown).
///
/// Every query scans the flat tail exactly, from resident codes and rows
/// while they fit their budgets and from pages past them (rW45-2: a 768-dim
/// 128Ki-row tail answered in 0.75 s p50 with the default budgets, 54 ms with
/// every row resident). So the tail may grow past the 3.7 bound only while
/// it stays resident with room to spare: [`VECTOR_FLAT_TAIL_CACHE_PERCENT`]
/// of what the budgets hold, never below the 3.7 bound
/// ([`DEFAULT_SEARCH_LSM_VECTOR_BASE_DELTA_ROWS`]) and never above
/// [`DEFAULT_SEARCH_LSM_VECTOR_BASE_MAX_DELTA_ROWS`].
fn default_vector_flat_tail_cap(resident_rows: Option<u64>) -> u64 {
    let room = resident_rows.map_or(0, |rows| {
        u64::try_from(
            u128::from(rows).saturating_mul(u128::from(VECTOR_FLAT_TAIL_CACHE_PERCENT)) / 100,
        )
        .unwrap_or(u64::MAX)
    });
    room.clamp(
        DEFAULT_SEARCH_LSM_VECTOR_BASE_DELTA_ROWS,
        DEFAULT_SEARCH_LSM_VECTOR_BASE_MAX_DELTA_ROWS,
    )
}

fn parse_positive_u64_env(name: &str, default: u64) -> Result<u64> {
    match std::env::var(name) {
        Ok(value) => {
            let parsed = value.trim().parse::<u64>().map_err(|error| {
                Error::precondition(format!("{name} must be an exact positive integer: {error}"))
            })?;
            if parsed == 0 {
                return Err(Error::precondition(format!(
                    "{name} must be greater than zero"
                )));
            }
            Ok(parsed)
        }
        Err(std::env::VarError::NotPresent) => Ok(default),
        Err(std::env::VarError::NotUnicode(_)) => {
            Err(Error::precondition(format!("{name} is not valid UTF-8")))
        }
    }
}

/// A `u64` setting that may be zero.
fn parse_u64_env(name: &str, default: u64) -> Result<u64> {
    match std::env::var(name) {
        Ok(value) => value.trim().parse::<u64>().map_err(|error| {
            Error::precondition(format!(
                "{name} must be an exact non-negative integer: {error}"
            ))
        }),
        Err(std::env::VarError::NotPresent) => Ok(default),
        Err(std::env::VarError::NotUnicode(_)) => {
            Err(Error::precondition(format!("{name} is not valid UTF-8")))
        }
    }
}

fn parse_bool_env(name: &str, default: bool) -> Result<bool> {
    match std::env::var(name) {
        Ok(value) => match value.trim().to_ascii_lowercase().as_str() {
            "1" | "true" | "yes" | "on" => Ok(true),
            "0" | "false" | "no" | "off" => Ok(false),
            _ => Err(Error::precondition(format!(
                "{name} must be one of 1/0, true/false, yes/no, or on/off"
            ))),
        },
        Err(std::env::VarError::NotPresent) => Ok(default),
        Err(std::env::VarError::NotUnicode(_)) => {
            Err(Error::precondition(format!("{name} is not valid UTF-8")))
        }
    }
}

fn parse_segment_env(name: &str, default: usize) -> Result<usize> {
    match std::env::var(name) {
        Ok(value) => parse_segment_value(name, &value),
        Err(std::env::VarError::NotPresent) => Ok(default),
        Err(std::env::VarError::NotUnicode(_)) => {
            Err(Error::precondition(format!("{name} is not valid UTF-8")))
        }
    }
}

fn parse_segment_value(name: &str, value: &str) -> Result<usize> {
    let parsed = value.trim().parse::<usize>().map_err(|error| {
        Error::precondition(format!("{name} must be an exact integer: {error}"))
    })?;
    if parsed < MIN_SEARCH_LSM_SEGMENTS {
        return Err(Error::precondition(format!(
            "{name} must be at least {MIN_SEARCH_LSM_SEGMENTS}"
        )));
    }
    Ok(parsed.min(MAX_ACTIVE_SEARCH_SEGMENTS))
}

/// Complete active prefix selected for one authoritative full-base rebuild.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct SearchCompactionSelection {
    pub(super) mode: SearchCompactionMode,
    pub(super) captured_state: SearchLsmState,
    /// First captured segment replaced. DeltaRun always selects the physical
    /// suffix; BasePrefix begins at zero.
    pub(super) selected_segment_start: usize,
    pub(super) selected_descriptors: Vec<SstDescriptor>,
    /// Exact compressed event union replaced by the output.
    pub(super) selected_event_ranges: Vec<SearchEventRange>,
    pub(super) captured_coverage_digest: u64,
    pub(super) hard_segment_cap: usize,
}

impl SearchCompactionSelection {
    pub(super) fn selected_ids(&self) -> impl Iterator<Item = uuid::Uuid> + '_ {
        self.selected_descriptors
            .iter()
            .map(|descriptor| descriptor.id)
    }
}

/// One immutable full-base payload already uploaded by the prepare phase.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct PreparedSearchPayload {
    pub(super) descriptor: SstDescriptor,
    pub(super) segment: SearchSegmentRef,
}

/// Logical and physical counters retained for structured diagnostics.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(super) struct SearchCompactionBuildMetrics {
    pub(super) input_bytes: u64,
    pub(super) output_bytes: u64,
    /// Physical source version records examined.
    pub(super) input_rows: u64,
    /// Distinct NodeIds reconciled and point-read from the captured snapshot.
    pub(super) touched_rows: u64,
    pub(super) live_rows: u64,
    /// Peak builder-owned logical RAM, excluding shared object/range caches and
    /// the point-read batch owned by this coordinator.
    pub(super) peak_workspace_bytes: u64,
    pub(super) scratch_bytes: u64,
    /// Accounted bytes written to bounded temporary artifacts/sort runs.
    pub(super) spill_bytes: u64,
    pub(super) prepare_millis: u64,
    /// Peak bytes of simultaneously resident (activated, unexhausted) Nodes
    /// SST input bodies during a BasePrefix merge; 0 for DeltaRun. This is the
    /// bound that keeps a full-corpus rebuild from co-residing the corpus.
    pub(super) peak_resident_input_bytes: u64,
}

/// An immutable full base already uploaded by the prepare phase, or an
/// authoritative empty-corpus proof with no payload object.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct PreparedSearchCompaction {
    pub(super) selection: SearchCompactionSelection,
    pub(super) output: Option<PreparedSearchPayload>,
    /// Required iff `output` is absent. It binds the complete winner scan that
    /// proved the indexed corpus empty.
    pub(super) empty_proof_digest: Option<u64>,
    pub(super) metrics: SearchCompactionBuildMetrics,
}

impl PreparedSearchCompaction {
    pub(super) fn output_descriptor(&self) -> Option<&SstDescriptor> {
        self.output.as_ref().map(|output| &output.descriptor)
    }
}

fn kind_sort_key(kind: SearchLsmKind) -> u8 {
    match kind {
        SearchLsmKind::Vector => 0,
        SearchLsmKind::Text => 1,
    }
}

fn compressed_event_union(
    ranges: impl IntoIterator<Item = SearchEventRange>,
) -> Result<Vec<SearchEventRange>> {
    let mut ranges = ranges.into_iter().collect::<Vec<_>>();
    if ranges.is_empty() || ranges.iter().any(|range| !range.is_valid()) {
        return Err(Error::invariant(
            "Search-LSM compaction prefix has no valid event ownership",
        ));
    }
    ranges.sort_by_key(|range| (range.start, range.end));
    let mut compressed: Vec<SearchEventRange> = Vec::with_capacity(ranges.len());
    for range in ranges {
        if let Some(previous) = compressed.last_mut() {
            if range.start <= previous.end {
                previous.end = previous.end.max(range.end);
                continue;
            }
        }
        compressed.push(range);
    }
    Ok(compressed)
}

fn apply_signed_stat(current: u64, value: SearchStatValue) -> Result<u64> {
    match value {
        SearchStatValue::Absolute(value) => Ok(value),
        SearchStatValue::Delta(value) if value >= 0 => current
            .checked_add(value as u64)
            .ok_or_else(|| Error::invariant("Search-LSM live statistics overflow")),
        SearchStatValue::Delta(value) => current
            .checked_sub(value.unsigned_abs())
            .ok_or_else(|| Error::invariant("Search-LSM live statistics become negative")),
    }
}

fn current_live_count(state: &SearchLsmState) -> Result<u64> {
    let mut current = 0u64;
    for segment in &state.segments {
        let value = match segment.stats {
            SearchSegmentStats::Vector { live_count } => live_count,
            SearchSegmentStats::Text { doc_count, .. } => doc_count,
            SearchSegmentStats::Unknown => {
                return Err(Error::invariant(
                    "active Search-LSM segment has unknown statistics",
                ));
            }
        };
        current = apply_signed_stat(current, value)?;
    }
    Ok(current)
}

fn base_rebuild_needed(
    manifest: &Manifest,
    state: &SearchLsmState,
    descriptors: &[SstDescriptor],
    policy: SearchCompactionPolicy,
) -> Result<bool> {
    // A shadow has only the authenticated version/suppress table. A DeltaRun
    // cannot reconstruct its missing postings, so repair must scan the
    // authoritative Nodes snapshot and publish a complete base.
    if state
        .segments
        .iter()
        .any(|segment| segment.payload == SearchSegmentPayload::ShadowOnly)
    {
        return Ok(true);
    }
    // A generation no native reader accepts (an unsupported format mix, or
    // more segments than the protocol ceiling) is served by a corpus scan
    // for as long as nothing replaces its segments; a full-text base still
    // in the pre-FT4 V3 format is the migration's input. Both are repaired
    // by one base rebuild now, whatever the delta debt: waiting for the byte
    // or staleness threshold left such an index on the scan indefinitely.
    // The rebuilt base is FT4 and complete, so neither fires again.
    if crate::search_lsm::legacy_base_migration_due(state)
        || crate::search_lsm::segment_set_fallback(state).is_some()
    {
        return Ok(true);
    }
    // A schema DDL changed the label's native-filter set and re-signed the
    // generation in place: it serves meanwhile, without a native filter on
    // what some segment lacks. The rebuilt base carries every catalog
    // filter (built from the node corpus, never folded from segments that
    // lack one), so this fires once per change.
    if crate::search_lsm::filter_rebuild_due(manifest, state) {
        return Ok(true);
    }
    let has_delta = state
        .segments
        .iter()
        .any(|segment| segment.role == SearchSegmentRole::Delta);
    let has_consolidatable_state = has_delta || !state.proven_empty_event_ranges.is_empty();
    // An operational force is one-shot debt repayment, not a perpetual
    // rewrite request for an already complete singleton base.
    if policy.force_base && has_consolidatable_state {
        return Ok(true);
    }
    if !has_delta {
        return Ok(false);
    }
    // A large healthy base must not retrigger its own rewrite forever. The byte
    // threshold measures accumulated delta debt only.
    let delta_bytes = state
        .segments
        .iter()
        .zip(descriptors)
        .filter(|(segment, _)| segment.role == SearchSegmentRole::Delta)
        .try_fold(0u64, |total, (_, descriptor)| {
            total
                .checked_add(descriptor.size_bytes)
                .ok_or_else(|| Error::invariant("Search-LSM delta byte count overflows"))
        })?;
    if delta_bytes >= policy.base_compact_bytes {
        return Ok(true);
    }
    let delta_mutations = state
        .segments
        .iter()
        .filter(|segment| segment.role == SearchSegmentRole::Delta)
        .try_fold(0u64, |total, segment| {
            total
                .checked_add(segment.mutation_count)
                .ok_or_else(|| Error::invariant("Search-LSM delta mutation count overflows"))
        })?;
    if delta_mutations == 0 {
        return Ok(false);
    }
    let live = current_live_count(state)?;
    Ok(u128::from(delta_mutations).saturating_mul(100)
        >= u128::from(live.max(1)).saturating_mul(u128::from(policy.base_stale_percent)))
}

/// Select routine bounded delta tails, or a rare authoritative full base when
/// its independent bytes/staleness/explicit trigger fires.
pub(super) fn select_search_compactions(
    manifest: &Manifest,
    policy: SearchCompactionPolicy,
) -> Result<Vec<SearchCompactionSelection>> {
    if policy.delta_trigger_segments < 2
        || policy.hard_segment_cap < 2
        || policy.delta_trigger_segments > policy.hard_segment_cap
        || policy.hard_segment_cap > MAX_ACTIVE_SEARCH_SEGMENTS
        || policy.base_compact_bytes == 0
        || policy.base_stale_percent == 0
        || policy.vector_base_delta_rows == 0
    {
        return Err(Error::precondition(
            "Search-LSM compaction policy has invalid segment bounds",
        ));
    }
    validate_search_lsm(manifest).map_err(|error| {
        Error::precondition(format!(
            "cannot plan physical Search-LSM compaction from invalid state: {error}"
        ))
    })?;

    let now = Utc::now();
    let nodes_bytes = manifest
        .ssts
        .iter()
        .filter(|descriptor| descriptor.kind == SstKind::Nodes)
        .fold(0u64, |total, descriptor| {
            total.saturating_add(descriptor.size_bytes)
        });
    let mut selections = Vec::new();
    for state in manifest
        .search_lsm
        .iter()
        .filter(|state| building_activation_eligible(state))
    {
        if let Some(selection) = select_building_activation(manifest, state, policy)? {
            selections.push(selection);
        }
    }
    for state in manifest
        .search_lsm
        .iter()
        .filter(|state| state.status == SearchLsmStatus::Active && !state.segments.is_empty())
    {
        if state.next_event_seq == 0 {
            return Err(Error::invariant(
                "active Search-LSM with physical segments has a zero event frontier",
            ));
        }
        let mut descriptors = Vec::with_capacity(state.segments.len());
        let mut descriptor_ids = HashSet::with_capacity(state.segments.len());
        for segment in &state.segments {
            let matches = manifest
                .ssts
                .iter()
                .filter(|descriptor| descriptor.id == segment.sst_id)
                .collect::<Vec<_>>();
            let [descriptor] = matches.as_slice() else {
                return Err(Error::invariant(format!(
                    "Search-LSM segment {} is missing or ambiguous during compaction planning",
                    segment.sst_id
                )));
            };
            if descriptor.kind != state.kind.sst_kind()
                || descriptor.scope != state.index_name
                || !descriptor_ids.insert(descriptor.id)
            {
                return Err(Error::invariant(
                    "Search-LSM compaction selected an invalid physical descriptor set",
                ));
            }
            descriptors.push((*descriptor).clone());
        }
        let trailing_deltas = trailing_delta_len(state);
        let tiered_run = tiered_delta_run_len(state, &descriptors);
        let under_pressure = state.segments.len() >= pressure_segments(policy);
        // Size-tiered: merge the newest `delta_trigger_segments` deltas once
        // none of them is larger than the newer ones combined, so a merged
        // output waits for peers of its size instead of being rewritten by
        // every later run (which made each row's rewrites grow with the
        // number of flushes). Under pressure, merge them whatever their sizes.
        let mut delta_run_len = ((tiered_run >= policy.delta_trigger_segments)
            || (under_pressure && trailing_deltas >= policy.delta_trigger_segments))
            .then_some(policy.delta_trigger_segments);
        // At the ceiling, a routine run too short to get back below it used
        // to force a corpus-wide base rebuild. Merging the whole trailing
        // delta tail (bounded) frees the flush slot for the cost of the tail
        // alone; the base remains the route only when the tail cannot.
        if state.segments.len() >= policy.hard_segment_cap {
            let routine_output = delta_run_len
                .map(|len| state.segments.len() - len + 1)
                .unwrap_or(usize::MAX);
            let tail = trailing_deltas.min(MAX_PRESSURE_DELTA_RUN);
            if routine_output >= policy.hard_segment_cap
                && tail >= MIN_SEARCH_LSM_SEGMENTS
                && state.segments.len() - tail + 1 < policy.hard_segment_cap
            {
                delta_run_len = Some(tail);
            }
        }
        let delta_run_output_len = delta_run_len.and_then(|len| {
            state
                .segments
                .len()
                .checked_sub(len)
                .and_then(|retained| retained.checked_add(1))
        });
        // Lowering the configured cap below an existing generation, or
        // reaching cap with Base + too short a delta tail, must still have a
        // route that frees a foreground flush slot.
        let cap_requires_base = state.segments.len() >= policy.hard_segment_cap
            && delta_run_output_len
                .map(|len| len >= policy.hard_segment_cap)
                .unwrap_or(true);
        // A vector base folded from the generation's own segments reads only
        // them; otherwise the rebuild scans the whole Nodes corpus.
        let vector_rebuild_input_bytes = if state.kind == SearchLsmKind::Vector
            && vector_generation_filters(manifest, state)
                .is_some_and(|filters| vector_segments_mergeable(state, &filters))
        {
            descriptors.iter().fold(0u64, |total, descriptor| {
                total.saturating_add(descriptor.size_bytes)
            })
        } else {
            nodes_bytes
        };
        let rebuild_base = base_rebuild_needed(manifest, state, &descriptors, policy)?
            || vector_base_rebuild_due(
                state,
                &descriptors,
                policy,
                now,
                vector_rebuild_input_bytes,
                vector_index_dim(manifest, state),
            )?
            || cap_requires_base;
        let (mode, selected_segment_start) = if rebuild_base {
            (SearchCompactionMode::BasePrefix, 0)
        } else if let Some(run_len) = delta_run_len {
            let start = state
                .segments
                .len()
                .checked_sub(run_len)
                .ok_or_else(|| Error::invariant("Search-LSM delta suffix underflows"))?;
            if state.segments[start..].iter().any(|segment| {
                segment.role != SearchSegmentRole::Delta
                    || segment.payload != SearchSegmentPayload::Complete
            }) {
                return Err(Error::invariant(
                    "Search-LSM DeltaRun selection would include a base or shadow segment",
                ));
            }
            (SearchCompactionMode::DeltaRun, start)
        } else {
            continue;
        };
        let selected_descriptors = descriptors[selected_segment_start..].to_vec();
        let selected_event_ranges = match mode {
            SearchCompactionMode::BasePrefix => {
                let ranges = compressed_event_union(
                    state
                        .segments
                        .iter()
                        .flat_map(|segment| segment.event_ranges.iter().copied())
                        .chain(state.proven_empty_event_ranges.iter().copied()),
                )?;
                if ranges.as_slice() != [SearchEventRange::new(0, state.next_event_seq)] {
                    return Err(Error::invariant(
                        "full-base Search-LSM selection is not one exact contiguous prefix",
                    ));
                }
                ranges
            }
            SearchCompactionMode::DeltaRun => compressed_event_union(
                state.segments[selected_segment_start..]
                    .iter()
                    .flat_map(|segment| segment.event_ranges.iter().copied()),
            )?,
        };
        selections.push(SearchCompactionSelection {
            mode,
            captured_state: state.clone(),
            selected_segment_start,
            selected_descriptors,
            selected_event_ranges,
            captured_coverage_digest: super::input_coverage_digest(&state.coverage)?,
            hard_segment_cap: policy.hard_segment_cap,
        });
    }
    selections.sort_by(|left, right| {
        kind_sort_key(left.captured_state.kind)
            .cmp(&kind_sort_key(right.captured_state.kind))
            .then_with(|| {
                left.captured_state
                    .index_name
                    .cmp(&right.captured_state.index_name)
            })
    });
    Ok(selections)
}

/// The delta runs a search-delta pass may install while bases are built
/// elsewhere: routine runs that start past the protected prefix of their
/// index (shortened to start there when they do not), plus a run over the
/// deltas past that prefix of a generation whose base or activation is due.
/// A Building generation gains one delta per flush until its activation
/// installs; merging them meanwhile keeps it below the flush ceiling.
pub(super) fn delta_runs_past(
    manifest: &Manifest,
    selections: Vec<SearchCompactionSelection>,
    protected: &std::collections::HashMap<(SearchLsmKind, String), usize>,
    policy: SearchCompactionPolicy,
) -> Result<Vec<SearchCompactionSelection>> {
    let mut runs = Vec::new();
    for selection in selections {
        let state = &selection.captured_state;
        let floor = protected
            .get(&(state.kind, state.index_name.clone()))
            .copied();
        match selection.mode {
            SearchCompactionMode::DeltaRun => match floor {
                Some(floor) if selection.selected_segment_start < floor => {
                    if let Some(run) = delta_run_from(manifest, state, floor, policy)? {
                        runs.push(run);
                    }
                }
                _ => runs.push(selection),
            },
            SearchCompactionMode::BasePrefix => {
                let first_delta = state
                    .segments
                    .iter()
                    .position(|segment| segment.role == SearchSegmentRole::Delta)
                    .unwrap_or(state.segments.len());
                let start = floor.unwrap_or(0).max(first_delta);
                if state.segments.len().saturating_sub(start) >= policy.delta_trigger_segments {
                    if let Some(run) = delta_run_from(manifest, state, start, policy)? {
                        runs.push(run);
                    }
                }
            }
        }
    }
    Ok(runs)
}

/// One DeltaRun over `state`'s segments from `start` (the newest
/// [`MAX_PRESSURE_DELTA_RUN`] at most), if at least two complete deltas are
/// there.
fn delta_run_from(
    manifest: &Manifest,
    state: &SearchLsmState,
    start: usize,
    policy: SearchCompactionPolicy,
) -> Result<Option<SearchCompactionSelection>> {
    let start = start.max(state.segments.len().saturating_sub(MAX_PRESSURE_DELTA_RUN));
    let selected = state.segments.get(start..).unwrap_or_default();
    if selected.len() < MIN_SEARCH_LSM_SEGMENTS
        || selected.iter().any(|segment| {
            segment.role != SearchSegmentRole::Delta
                || segment.payload != SearchSegmentPayload::Complete
        })
    {
        return Ok(None);
    }
    let mut descriptors = Vec::with_capacity(selected.len());
    for segment in selected {
        let matches = manifest
            .ssts
            .iter()
            .filter(|descriptor| descriptor.id == segment.sst_id)
            .collect::<Vec<_>>();
        let [descriptor] = matches.as_slice() else {
            return Ok(None);
        };
        descriptors.push((*descriptor).clone());
    }
    Ok(Some(SearchCompactionSelection {
        mode: SearchCompactionMode::DeltaRun,
        captured_state: state.clone(),
        selected_segment_start: start,
        selected_descriptors: descriptors,
        selected_event_ranges: compressed_event_union(
            selected
                .iter()
                .flat_map(|segment| segment.event_ranges.iter().copied()),
        )?,
        captured_coverage_digest: super::input_coverage_digest(&state.coverage)?,
        hard_segment_cap: policy.hard_segment_cap,
    }))
}

/// A Building generation that a physical base build can activate: it has
/// seen at least one flush (events and a barrier).
pub(super) fn building_activation_eligible(state: &SearchLsmState) -> bool {
    state.status == SearchLsmStatus::Building
        && state.next_event_seq > 0
        && state.compat_barrier_sst_id.is_some()
}

/// Whether [`select_search_compactions`] plans the activation of Building
/// generation `state` from `manifest`: it is eligible, every segment resolves
/// to its descriptor, its segments and proven-empty ranges own exactly one
/// contiguous event prefix, all of them are deltas, and there is a corpus to
/// scan. The Nodes merge treats a Building generation as physical (no logical
/// rebuild) only under exactly this predicate, so a generation one route
/// declines is always taken by the other and never left unplanned.
pub(super) fn building_activation_plannable(manifest: &Manifest, state: &SearchLsmState) -> bool {
    building_activation_eligible(state)
        && building_activation_inputs(manifest, state).is_some()
        && manifest
            .ssts
            .iter()
            .any(|descriptor| descriptor.kind == SstKind::Nodes)
}

/// The descriptors and the exact event prefix an activation of `state`
/// replaces, or `None` when its segment set cannot be activated physically.
fn building_activation_inputs(
    manifest: &Manifest,
    state: &SearchLsmState,
) -> Option<(Vec<SstDescriptor>, Vec<SearchEventRange>)> {
    let mut descriptors = Vec::with_capacity(state.segments.len());
    for segment in &state.segments {
        let matches = manifest
            .ssts
            .iter()
            .filter(|descriptor| descriptor.id == segment.sst_id)
            .collect::<Vec<_>>();
        let [descriptor] = matches.as_slice() else {
            return None;
        };
        if descriptor.kind != state.kind.sst_kind() || descriptor.scope != state.index_name {
            return None;
        }
        descriptors.push((*descriptor).clone());
    }
    let ranges = compressed_event_union(
        state
            .segments
            .iter()
            .flat_map(|segment| segment.event_ranges.iter().copied())
            .chain(state.proven_empty_event_ranges.iter().copied()),
    )
    .ok()?;
    if ranges.as_slice() != [SearchEventRange::new(0, state.next_event_seq)]
        || state
            .segments
            .iter()
            .any(|segment| segment.role != SearchSegmentRole::Delta)
    {
        return None;
    }
    Some((descriptors, ranges))
}

/// Plan the activation of a Building generation: one authoritative base over
/// every visible Nodes SST that owns the generation's whole event prefix.
///
/// A generation starts Building when its index is created (or its catalog
/// changes) over existing nodes: its flush deltas describe only later
/// changes. The base scans the corpus once and, on install, replaces every
/// captured segment, covers the Nodes SSTs that predate the generation and
/// flips it Active. Like any BasePrefix it rebases over the flushes that land
/// while it builds, so sustained writes cannot outrun it.
fn select_building_activation(
    manifest: &Manifest,
    state: &SearchLsmState,
    policy: SearchCompactionPolicy,
) -> Result<Option<SearchCompactionSelection>> {
    if !building_activation_plannable(manifest, state) {
        tracing::warn!(
            index = %state.index_name,
            "Building Search-LSM generation cannot be activated by a physical base build; \
             leaving it to the logical rebuild"
        );
        return Ok(None);
    }
    let Some((descriptors, ranges)) = building_activation_inputs(manifest, state) else {
        return Ok(None);
    };
    Ok(Some(SearchCompactionSelection {
        mode: SearchCompactionMode::BasePrefix,
        captured_state: state.clone(),
        selected_segment_start: 0,
        selected_descriptors: descriptors,
        selected_event_ranges: ranges,
        captured_coverage_digest: super::input_coverage_digest(&state.coverage)?,
        hard_segment_cap: policy.hard_segment_cap,
    }))
}

/// Complete an activation once the projected Nodes set is known: every Nodes
/// SST the generation does not cover predates it (flushes cover what they
/// write; a Nodes merge refuses to mix covered and uncovered inputs) and its
/// content is therefore in the activation base, which owns `0..frontier`.
/// Same-scope bodies that are neither segments nor the barrier (legacy bases
/// a logical rebuild left behind) are returned for removal.
pub(super) fn complete_building_activation(
    state: &mut SearchLsmState,
    frontier: u64,
    empty_proof_digest: Option<u64>,
    ssts: &[SstDescriptor],
) -> Result<Vec<Uuid>> {
    if state.status != SearchLsmStatus::Active || frontier == 0 {
        return Err(Error::invariant(
            "Search-LSM activation completion requires an activated generation",
        ));
    }
    let disposition = match empty_proof_digest {
        None => CoverageDisposition::Segment,
        Some(digest) if digest != 0 => CoverageDisposition::ProvenEmpty {
            classifier_version: EMPTY_BASE_CLASSIFIER_VERSION,
            before_after_digest: digest,
        },
        Some(_) => {
            return Err(Error::invariant(
                "empty Search-LSM activation lacks a non-zero winner proof",
            ))
        }
    };
    let visible = ssts
        .iter()
        .filter(|descriptor| descriptor.kind == SstKind::Nodes)
        .map(|descriptor| descriptor.id)
        .collect::<HashSet<_>>();
    state
        .coverage
        .retain(|coverage| visible.contains(&coverage.node_sst_id));
    let covered = state
        .coverage
        .iter()
        .map(|coverage| coverage.node_sst_id)
        .collect::<HashSet<_>>();
    for descriptor in ssts
        .iter()
        .filter(|descriptor| descriptor.kind == SstKind::Nodes && !covered.contains(&descriptor.id))
    {
        state.coverage.push(crate::search_lsm::SearchCoverage {
            node_sst_id: descriptor.id,
            node_sst_max_lsn: descriptor.max_lsn,
            event_ranges: vec![SearchEventRange::new(0, frontier)],
            disposition,
        });
    }
    let data = state
        .segments
        .iter()
        .map(|segment| segment.sst_id)
        .chain(state.compat_barrier_sst_id)
        .collect::<HashSet<_>>();
    Ok(ssts
        .iter()
        .filter(|descriptor| {
            descriptor.kind == state.kind.sst_kind()
                && descriptor.scope == state.index_name
                && !data.contains(&descriptor.id)
        })
        .map(|descriptor| descriptor.id)
        .collect())
}

pub(super) fn search_compaction_needed(
    manifest: &Manifest,
    policy: SearchCompactionPolicy,
) -> bool {
    match select_search_compactions(manifest, policy) {
        Ok(selections) => !selections.is_empty(),
        Err(error) => {
            tracing::warn!(
                error = %error,
                "invalid Search-LSM state/policy during metadata scheduling; waking prepare"
            );
            true
        }
    }
}

fn current_state_for<'a>(
    manifest: &'a Manifest,
    selection: &SearchCompactionSelection,
) -> Result<&'a SearchLsmState> {
    let matching = manifest
        .search_lsm
        .iter()
        .filter(|state| {
            state.kind == selection.captured_state.kind
                && state.index_name == selection.captured_state.index_name
        })
        .collect::<Vec<_>>();
    match matching.as_slice() {
        [state] => Ok(*state),
        _ => Err(Error::precondition(format!(
            "abandoning physical Search-LSM compaction: generation '{}' disappeared or became \
             ambiguous",
            selection.captured_state.index_name
        ))),
    }
}

fn verify_selected_descriptors(
    manifest: &Manifest,
    prepared: &PreparedSearchCompaction,
) -> Result<()> {
    let selection = &prepared.selection;
    let selected_end = selection
        .selected_segment_start
        .checked_add(selection.selected_descriptors.len())
        .ok_or_else(|| Error::invariant("Search-LSM selected segment range overflows"))?;
    let activation = selection.captured_state.status == SearchLsmStatus::Building
        && selection.mode == SearchCompactionMode::BasePrefix;
    if (selection.selected_descriptors.is_empty() && !activation)
        || selected_end != selection.captured_state.segments.len()
        || selection
            .selected_descriptors
            .iter()
            .zip(&selection.captured_state.segments[selection.selected_segment_start..])
            .any(|(descriptor, segment)| descriptor.id != segment.sst_id)
    {
        return Err(Error::invariant(
            "prepared Search-LSM descriptor selection does not match its captured segments",
        ));
    }
    for selected in &selection.selected_descriptors {
        let matches = manifest
            .ssts
            .iter()
            .filter(|descriptor| descriptor.id == selected.id)
            .collect::<Vec<_>>();
        if matches.as_slice() != [selected] {
            return Err(Error::precondition(format!(
                "abandoning physical Search-LSM compaction: selected descriptor {} changed, \
                 disappeared, or became ambiguous",
                selected.id
            )));
        }
    }
    if let Some(output) = prepared.output_descriptor() {
        if manifest
            .ssts
            .iter()
            .any(|descriptor| descriptor.id == output.id)
        {
            return Err(Error::precondition(format!(
                "abandoning physical Search-LSM compaction: output UUID {} is already visible",
                output.id
            )));
        }
    }
    Ok(())
}

fn summed_delta_stats(selection: &SearchCompactionSelection) -> Result<SearchSegmentStats> {
    let selected = &selection.captured_state.segments[selection.selected_segment_start..];
    match selection.captured_state.kind {
        SearchLsmKind::Vector => {
            let mut total = 0i64;
            for segment in selected {
                let SearchSegmentStats::Vector {
                    live_count: SearchStatValue::Delta(value),
                } = segment.stats
                else {
                    return Err(Error::invariant(
                        "DeltaRun selected non-delta vector statistics",
                    ));
                };
                total = total
                    .checked_add(value)
                    .ok_or_else(|| Error::invariant("DeltaRun vector statistics overflow"))?;
            }
            Ok(SearchSegmentStats::Vector {
                live_count: SearchStatValue::Delta(total),
            })
        }
        SearchLsmKind::Text => {
            let mut docs = 0i64;
            let mut total_len = 0i64;
            let mut violations = 0u64;
            for segment in selected {
                let SearchSegmentStats::Text {
                    doc_count: SearchStatValue::Delta(segment_docs),
                    total_len: SearchStatValue::Delta(segment_len),
                    term_df_violation_count,
                } = segment.stats
                else {
                    return Err(Error::invariant(
                        "DeltaRun selected non-delta text statistics",
                    ));
                };
                docs = docs
                    .checked_add(segment_docs)
                    .ok_or_else(|| Error::invariant("DeltaRun text doc statistics overflow"))?;
                total_len = total_len
                    .checked_add(segment_len)
                    .ok_or_else(|| Error::invariant("DeltaRun text length statistics overflow"))?;
                violations = violations
                    .checked_add(term_df_violation_count)
                    .ok_or_else(|| Error::invariant("DeltaRun text violations overflow"))?;
            }
            Ok(SearchSegmentStats::Text {
                doc_count: SearchStatValue::Delta(docs),
                total_len: SearchStatValue::Delta(total_len),
                term_df_violation_count: violations,
            })
        }
    }
}

fn delta_stats_are_zero(stats: SearchSegmentStats) -> bool {
    matches!(
        stats,
        SearchSegmentStats::Vector {
            live_count: SearchStatValue::Delta(0)
        } | SearchSegmentStats::Text {
            doc_count: SearchStatValue::Delta(0),
            total_len: SearchStatValue::Delta(0),
            term_df_violation_count: 0,
        }
    )
}

fn verify_output(prepared: &PreparedSearchCompaction) -> Result<()> {
    verify_output_with(prepared, false)
}

/// [`verify_output`]; `reanalyzed` marks the catch-up delta of an analyzer
/// migration (see [`prepare_text_catch_up`]), whose signed statistics are
/// those of the target analyzer and so differ from the replaced deltas' sum.
fn verify_output_with(prepared: &PreparedSearchCompaction, reanalyzed: bool) -> Result<()> {
    let state = &prepared.selection.captured_state;
    let Some(output) = &prepared.output else {
        if prepared.empty_proof_digest.is_none_or(|digest| digest == 0) {
            return Err(Error::invariant(
                "empty physical Search-LSM output lacks a non-zero winner proof",
            ));
        }
        if prepared.selection.mode == SearchCompactionMode::DeltaRun
            && !reanalyzed
            && !delta_stats_are_zero(summed_delta_stats(&prepared.selection)?)
        {
            return Err(Error::invariant(
                "empty DeltaRun output would discard non-zero authenticated statistics",
            ));
        }
        return Ok(());
    };
    if prepared.empty_proof_digest.is_some() {
        return Err(Error::invariant(
            "physical Search-LSM payload unexpectedly also carries an empty proof",
        ));
    }
    let segment = &output.segment;
    let descriptor = &output.descriptor;
    let expected_format = match (prepared.selection.mode, state.kind) {
        (SearchCompactionMode::BasePrefix, SearchLsmKind::Vector) => {
            SearchSegmentFormat::VectorV5Base
        }
        (SearchCompactionMode::BasePrefix, SearchLsmKind::Text) => SearchSegmentFormat::TextV4,
        (SearchCompactionMode::DeltaRun, SearchLsmKind::Vector) => SearchSegmentFormat::VectorV6,
        (SearchCompactionMode::DeltaRun, SearchLsmKind::Text) => SearchSegmentFormat::TextV4,
    };
    let expected_role = match prepared.selection.mode {
        SearchCompactionMode::BasePrefix => SearchSegmentRole::Base,
        SearchCompactionMode::DeltaRun => SearchSegmentRole::Delta,
    };
    if segment.sst_id != descriptor.id
        || descriptor.kind != state.kind.sst_kind()
        || descriptor.scope != state.index_name
        || segment.role != expected_role
        || segment.format != expected_format
        || segment.event_ranges != prepared.selection.selected_event_ranges
        || segment.min_lsn != descriptor.min_lsn
        || segment.max_lsn != descriptor.max_lsn
        || descriptor.row_count != segment.mutation_count
    {
        return Err(Error::invariant(
            "prepared physical Search-LSM output descriptor/segment binding is inconsistent",
        ));
    }
    match prepared.selection.mode {
        SearchCompactionMode::BasePrefix
            if segment.mutation_count != segment.live_payload_count
                || segment.suppress_count != 0 =>
        {
            return Err(Error::invariant(
                "prepared full base contains non-live operations",
            ));
        }
        SearchCompactionMode::DeltaRun
            if !reanalyzed && segment.stats != summed_delta_stats(&prepared.selection)? =>
        {
            return Err(Error::invariant(
                "prepared DeltaRun statistics do not equal the authenticated source sum",
            ));
        }
        _ => {}
    }
    Ok(())
}

/// Rebase one uploaded full base over append-only foreground flushes.
///
/// `working_state` normally starts as `current_state`, but may already contain
/// the logical coverage rewrite from a simultaneous Nodes compaction. Its
/// segment/proven-empty prefixes must still be byte-identical to current.
pub(super) fn rebase_prepared_search_compaction(
    manifest: &Manifest,
    prepared: &PreparedSearchCompaction,
    working_state: &SearchLsmState,
) -> Result<SearchLsmState> {
    rebase_prepared_search_compaction_with(manifest, prepared, working_state, false)
}

/// [`rebase_prepared_search_compaction`]; `reanalyzed` as in
/// [`verify_output_with`].
pub(super) fn rebase_prepared_search_compaction_with(
    manifest: &Manifest,
    prepared: &PreparedSearchCompaction,
    working_state: &SearchLsmState,
    reanalyzed: bool,
) -> Result<SearchLsmState> {
    let selection = &prepared.selection;
    let captured = &selection.captured_state;
    let current = current_state_for(manifest, selection)?;
    // Coverage may have been rewritten by a Nodes merge meanwhile: events
    // keep their identity across such rewrites, so only the segment and
    // proven-empty prefixes this compaction replaces must be unchanged.
    let delta_at = match selection.mode {
        SearchCompactionMode::BasePrefix => {
            super::verify_search_segments_append_only(captured, current)?;
            selection.selected_segment_start
        }
        SearchCompactionMode::DeltaRun => delta_run_position(captured, current, selection)?,
    };
    if super::input_coverage_digest(&captured.coverage)? != selection.captured_coverage_digest {
        return Err(Error::invariant(
            "prepared Search-LSM coverage digest disagrees with its captured state",
        ));
    }
    verify_selected_descriptors(manifest, prepared)?;
    verify_output_with(prepared, reanalyzed)?;
    if working_state.kind != current.kind
        || working_state.index_name != current.index_name
        || working_state.catalog_signature != current.catalog_signature
        || working_state.generation_id != current.generation_id
        || working_state.status != current.status
        || working_state.next_event_seq != current.next_event_seq
        || working_state.base_frontier != current.base_frontier
        || working_state.segments != current.segments
        || working_state.proven_empty_event_ranges != current.proven_empty_event_ranges
        || working_state.compat_barrier_sst_id != current.compat_barrier_sst_id
        || working_state.equal_lsn_conflict_count != current.equal_lsn_conflict_count
    {
        return Err(Error::precondition(
            "abandoning physical Search-LSM compaction: working state drifted outside a logical \
             Nodes coverage rewrite",
        ));
    }

    let mut rebased = working_state.clone();
    if captured.status == SearchLsmStatus::Building
        && selection.mode == SearchCompactionMode::BasePrefix
    {
        rebased.status = SearchLsmStatus::Active;
    }
    match selection.mode {
        SearchCompactionMode::BasePrefix => {
            if selection.selected_segment_start != 0 {
                return Err(Error::invariant(
                    "BasePrefix Search-LSM compaction does not begin at segment zero",
                ));
            }
            let selected_len = captured.segments.len();
            let mut segments = Vec::with_capacity(
                usize::from(prepared.output.is_some())
                    .saturating_add(current.segments.len().saturating_sub(selected_len)),
            );
            if let Some(output) = &prepared.output {
                segments.push(output.segment.clone());
            }
            segments.extend_from_slice(&current.segments[selected_len..]);
            rebased.segments = segments;
            rebased.base_frontier = prepared.output.as_ref().map(|_| captured.next_event_seq);
            // A base is built with every catalog filter (a fold only from
            // segments that carry them all), so a catalog filter missing
            // from it was omitted over the distinct cap: remember it, or
            // `filter_rebuild_due` would ask for this rebuild again.
            rebased.filters_omitted_over_cap = match &prepared.output {
                Some(output) => crate::search_lsm::catalog_native_filter_properties(
                    manifest,
                    rebased.kind,
                    &rebased.index_name,
                )
                .unwrap_or_default()
                .into_iter()
                .filter(|property| {
                    output
                        .segment
                        .complete_filter_properties
                        .binary_search(property)
                        .is_err()
                })
                .collect(),
                None => Vec::new(),
            };
            let mut proven_empty = Vec::new();
            if prepared.output.is_none() {
                proven_empty.extend(selection.selected_event_ranges.iter().copied());
            }
            // The events proved empty after the capture: on an append-only
            // list the suffix past the captured prefix, on a merged one
            // (3.7 S7) the part at or above the captured frontier, which
            // `verify_search_segments_append_only` proved is all new.
            proven_empty.extend(crate::manifest_slim::events_from(
                &current.proven_empty_event_ranges,
                captured.next_event_seq,
            ));
            rebased.proven_empty_event_ranges = proven_empty;

            // Events exactly empty when first classified are now covered by
            // the authoritative base. An empty corpus instead binds every
            // captured coverage entry to the full winner proof. Append-era
            // coverage ends after the captured frontier and stays untouched.
            for coverage in &mut rebased.coverage {
                if coverage
                    .event_ranges
                    .iter()
                    .all(|range| range.end <= captured.next_event_seq)
                {
                    if prepared.output.is_some() {
                        if matches!(
                            coverage.disposition,
                            CoverageDisposition::ProvenEmpty { .. }
                        ) {
                            coverage.disposition = CoverageDisposition::Segment;
                        }
                    } else {
                        coverage.disposition = CoverageDisposition::ProvenEmpty {
                            classifier_version: EMPTY_BASE_CLASSIFIER_VERSION,
                            before_after_digest: prepared
                                .empty_proof_digest
                                .expect("verified empty proof"),
                        };
                    }
                }
            }
        }
        SearchCompactionMode::DeltaRun => {
            // Where the selected run sits now: its captured position, or
            // after a base that replaced the prefix before it meanwhile.
            let selected_start = delta_at;
            let captured_end = delta_at
                + captured
                    .segments
                    .len()
                    .saturating_sub(selection.selected_segment_start);
            let mut segments = Vec::with_capacity(
                selected_start
                    .saturating_add(usize::from(prepared.output.is_some()))
                    .saturating_add(current.segments.len().saturating_sub(captured_end)),
            );
            segments.extend_from_slice(&current.segments[..selected_start]);
            if let Some(output) = &prepared.output {
                segments.push(output.segment.clone());
            }
            segments.extend_from_slice(&current.segments[captured_end..]);
            rebased.segments = segments;
            rebased.base_frontier = current.base_frontier;

            if prepared.output.is_none() {
                rebased.proven_empty_event_ranges = compressed_event_union(
                    current
                        .proven_empty_event_ranges
                        .iter()
                        .copied()
                        .chain(selection.selected_event_ranges.iter().copied()),
                )?;
                let proof = prepared.empty_proof_digest.expect("verified empty proof");
                for coverage in &mut rebased.coverage {
                    let selected_count = coverage
                        .event_ranges
                        .iter()
                        .filter(|range| {
                            selection
                                .selected_event_ranges
                                .iter()
                                .any(|owner| owner.start <= range.start && range.end <= owner.end)
                        })
                        .count();
                    let overlaps_selection = coverage.event_ranges.iter().any(|range| {
                        selection
                            .selected_event_ranges
                            .iter()
                            .any(|owner| range.start < owner.end && owner.start < range.end)
                    });
                    if selected_count == coverage.event_ranges.len() && selected_count != 0 {
                        coverage.disposition = CoverageDisposition::ProvenEmpty {
                            classifier_version: EMPTY_DELTA_CLASSIFIER_VERSION,
                            before_after_digest: proof,
                        };
                    } else if overlaps_selection
                        && matches!(coverage.disposition, CoverageDisposition::Segment)
                    {
                        return Err(Error::precondition(
                            "empty DeltaRun cannot split one Segment coverage entry across \
                             retained and proven-empty events",
                        ));
                    }
                }
            }
        }
    }
    // Off-lock flushes may take a generation past its configured ceiling (up
    // to the protocol one) while this compaction ran; it still lowers the
    // count, so only the protocol ceiling refuses it.
    if rebased.segments.len() > MAX_ACTIVE_SEARCH_SEGMENTS {
        return Err(Error::precondition(format!(
            "abandoning physical Search-LSM compaction: rebased generation '{}' would retain {} \
             segments above hard cap {}",
            rebased.index_name,
            rebased.segments.len(),
            prepared.selection.hard_segment_cap
        )));
    }
    Ok(rebased)
}

/// Position of a DeltaRun's selected segments in the current generation.
///
/// Normally the generation only advanced append-only from the captured state
/// and the run sits where it was captured. A base build (or the activation of
/// a Building generation) may instead have installed meanwhile over the
/// segments before the run: the delta loop never selects what a base in
/// flight replaces, so the run is still present as one contiguous slice, now
/// after the new base. The run still merges into the same place, so it
/// rebases there instead of abandoning work that is still valid.
fn delta_run_position(
    captured: &SearchLsmState,
    current: &SearchLsmState,
    selection: &SearchCompactionSelection,
) -> Result<usize> {
    let append_only = super::verify_search_segments_append_only(captured, current);
    if append_only.is_ok() {
        return Ok(selection.selected_segment_start);
    }
    let selected = captured
        .segments
        .get(selection.selected_segment_start..)
        .unwrap_or_default();
    let same_generation = current.kind == captured.kind
        && current.index_name == captured.index_name
        && current.catalog_signature == captured.catalog_signature
        && current.generation_id == captured.generation_id
        && current.next_event_seq >= captured.next_event_seq;
    if !same_generation || selected.is_empty() {
        return append_only.map(|()| selection.selected_segment_start);
    }
    let mut positions = (0..=current.segments.len().saturating_sub(selected.len()))
        .filter(|&at| current.segments[at..].starts_with(selected));
    let (Some(at), None) = (positions.next(), positions.next()) else {
        return append_only.map(|()| selection.selected_segment_start);
    };
    let events = |segments: &[crate::search_lsm::SearchSegmentRef]| {
        segments
            .iter()
            .flat_map(|segment| segment.event_ranges.iter().copied())
            .collect::<Vec<_>>()
    };
    let run = events(selected);
    let run_start = run.iter().map(|range| range.start).min();
    let run_end = run.iter().map(|range| range.end).max();
    let (Some(run_start), Some(run_end)) = (run_start, run_end) else {
        return append_only.map(|()| selection.selected_segment_start);
    };
    // The segments before the run must hold only older events and the ones
    // after it only newer events, exactly as when the run was captured.
    let ordered = events(&current.segments[..at])
        .iter()
        .all(|range| range.end <= run_start)
        && events(&current.segments[at + selected.len()..])
            .iter()
            .all(|range| range.start >= run_end);
    if !ordered {
        return append_only.map(|()| selection.selected_segment_start);
    }
    Ok(at)
}

/// Metadata for one planned Nodes SST input. Bodies do not travel here: the
/// producer fetches them in activation order and streams each over a bounded
/// channel, so at most one unactivated body is ever in flight per lookahead
/// slot instead of the corpus co-residing.
struct SearchNodeSourcePlan {
    min_key: [u8; 16],
    max_key: [u8; 16],
    size_bytes: u64,
    label_def: LabelDef,
    scope: String,
}

struct SearchNodeCursor {
    cursor: super::NodeSourceCursor,
    label_def: LabelDef,
    scope: String,
}

struct BuiltSearchCompaction {
    prepared: PreparedSearchCompaction,
    file: Option<std::fs::File>,
}

#[cfg(any(feature = "vector-index", feature = "text-index"))]
#[derive(Debug)]
struct CompactionSearchRangeSource {
    pinned: crate::range_cache::PinnedObjectRangeSource,
}

#[cfg(any(feature = "vector-index", feature = "text-index"))]
#[async_trait::async_trait]
impl SearchVersionRangeSource for CompactionSearchRangeSource {
    async fn read_range(&self, range: Range<u64>) -> Result<Bytes> {
        self.pinned.read_range(range).await
    }

    async fn read_ranges(&self, ranges: &[Range<u64>]) -> Result<Vec<Bytes>> {
        self.pinned.read_ranges(ranges).await
    }
}

/// A whole segment body fetched to the local spool (file-backed), read by
/// range without further object-store requests.
#[cfg(any(feature = "vector-index", feature = "text-index"))]
#[derive(Debug)]
struct LocalSegmentSource {
    body: Bytes,
}

#[cfg(any(feature = "vector-index", feature = "text-index"))]
impl LocalSegmentSource {
    fn slice(&self, range: Range<u64>) -> Result<Bytes> {
        let start = usize::try_from(range.start)
            .map_err(|_| Error::invariant("local segment range start exceeds usize"))?;
        let end = usize::try_from(range.end)
            .map_err(|_| Error::invariant("local segment range end exceeds usize"))?;
        if start > end || end > self.body.len() {
            return Err(Error::invariant(format!(
                "local segment range {start}..{end} leaves its {}-byte body",
                self.body.len()
            )));
        }
        Ok(self.body.slice(start..end))
    }
}

#[cfg(any(feature = "vector-index", feature = "text-index"))]
#[async_trait::async_trait]
impl SearchVersionRangeSource for LocalSegmentSource {
    async fn read_range(&self, range: Range<u64>) -> Result<Bytes> {
        self.slice(range)
    }
}

#[cfg(feature = "vector-index")]
#[async_trait::async_trait]
impl crate::sst::vector::v5::VectorV5RangeSource for LocalSegmentSource {
    async fn read_range(&self, range: Range<u64>) -> Result<Bytes> {
        self.slice(range)
    }
}

/// An Active vector generation whose segments alone hold its whole indexed
/// corpus at full precision: an optional complete clustered base followed by
/// complete VG6 deltas, each advertising every native filter of the
/// generation. A generation is Active only once its segments (plus proven-empty
/// events) describe every node — it starts Active only over an empty
/// namespace, and otherwise is activated by a base over the node corpus — so
/// such a generation needs no node scan to rebuild its base, with or without
/// an existing base.
fn vector_segments_mergeable(state: &SearchLsmState, filters: &[String]) -> bool {
    state.kind == SearchLsmKind::Vector
        && state.status == SearchLsmStatus::Active
        && !state.segments.is_empty()
        && state
            .segments
            .iter()
            .enumerate()
            .all(|(position, segment)| {
                segment.payload == SearchSegmentPayload::Complete
                    && match (segment.role, segment.format) {
                        (SearchSegmentRole::Base, SearchSegmentFormat::VectorV5Base) => {
                            position == 0
                        }
                        (SearchSegmentRole::Delta, SearchSegmentFormat::VectorV6) => true,
                        _ => false,
                    }
                    && filters
                        .iter()
                        .all(|property| segment.complete_filter_properties.contains(property))
            })
}

/// The generation's native-filter properties, when its catalog entry exists.
/// The dimension of the vector index `state` belongs to, when the catalog
/// names exactly one.
fn vector_index_dim(manifest: &Manifest, state: &SearchLsmState) -> Option<u32> {
    let mut matches = manifest
        .vector_indexes
        .iter()
        .filter(|descriptor| descriptor.name == state.index_name);
    match (matches.next(), matches.next()) {
        (Some(descriptor), None) => Some(descriptor.dim),
        _ => None,
    }
}

fn vector_generation_filters(manifest: &Manifest, state: &SearchLsmState) -> Option<Vec<String>> {
    let matches = manifest
        .vector_indexes
        .iter()
        .filter(|descriptor| descriptor.name == state.index_name)
        .collect::<Vec<_>>();
    let [descriptor] = matches.as_slice() else {
        return None;
    };
    Some(crate::search_lsm::vector_native_filter_properties(
        manifest, descriptor,
    ))
}

/// A vector BasePrefix that [`build_vector_segment_merge`] can fold from the
/// generation's segments instead of scanning the node corpus.
fn vector_segment_merge_supported(
    manifest: &Manifest,
    selection: &SearchCompactionSelection,
) -> bool {
    selection.mode == SearchCompactionMode::BasePrefix
        && selection.selected_segment_start == 0
        && selection.selected_descriptors.len() == selection.captured_state.segments.len()
        && vector_generation_filters(manifest, &selection.captured_state)
            .is_some_and(|filters| vector_segments_mergeable(&selection.captured_state, &filters))
}

#[cfg(feature = "text-index")]
fn segment_merge_supported(manifest: &Manifest, selection: &SearchCompactionSelection) -> bool {
    let selected = &selection.captured_state.segments[selection.selected_segment_start..];
    // A base folded from segments keeps only the filters they all carry; a
    // base owed a filter some segment lacks is rebuilt from the nodes.
    let filters_complete = || {
        crate::search_lsm::catalog_native_filter_properties(
            manifest,
            SearchLsmKind::Text,
            &selection.captured_state.index_name,
        )
        .is_some_and(|filters| {
            selected.iter().all(|segment| {
                filters.iter().all(|property| {
                    segment
                        .complete_filter_properties
                        .binary_search(property)
                        .is_ok()
                })
            })
        })
    };
    selection.captured_state.kind == SearchLsmKind::Text
        && (selection.captured_state.status == SearchLsmStatus::Active
            || selection.mode == SearchCompactionMode::DeltaRun)
        && !selected.is_empty()
        && selected.iter().all(|segment| {
            segment.format == SearchSegmentFormat::TextV4
                && segment.payload == SearchSegmentPayload::Complete
        })
        && match selection.mode {
            SearchCompactionMode::DeltaRun => true,
            // A base fold must cover the generation's whole event prefix; a
            // generation whose events do not yet account for every Nodes SST
            // (no base) needs the corpus scan.
            SearchCompactionMode::BasePrefix => {
                selection.selected_segment_start == 0
                    && selected[0].role == SearchSegmentRole::Base
                    && filters_complete()
            }
        }
}

/// Fold the selected FT4 segments into one by merging their postings (see
/// `sst/text/v4_merge.rs`): no node reads and no re-tokenization, so the work
/// is linear in the selected segments' bytes. A DeltaRun yields a signed
/// delta; a BasePrefix over a FT4 base yields the new absolute base.
#[cfg(feature = "text-index")]
async fn build_text_segment_merge(
    store: Arc<dyn ObjectStore>,
    paths: &NamespacePaths,
    base: &LoadedManifest,
    selection: SearchCompactionSelection,
) -> Result<BuiltSearchCompaction> {
    let started = Instant::now();
    let manifest = &base.manifest;
    let matches = manifest
        .text_indexes
        .iter()
        .filter(|descriptor| descriptor.name == selection.captured_state.index_name)
        .collect::<Vec<_>>();
    let [descriptor] = matches.as_slice() else {
        return Err(Error::precondition(
            "text segment merge catalog entry is missing or ambiguous",
        ));
    };
    let descriptor = (*descriptor).clone();
    let selected_segments =
        selection.captured_state.segments[selection.selected_segment_start..].to_vec();
    if selected_segments.len() != selection.selected_descriptors.len() {
        return Err(Error::invariant(
            "text segment merge segment/descriptor cardinality differs",
        ));
    }
    // Every merged source must carry a filter for it to stay complete.
    let catalog_filters = crate::search_lsm::text_native_filter_properties(manifest, &descriptor);
    let filters = catalog_filters
        .into_iter()
        .filter(|property| {
            selected_segments.iter().all(|segment| {
                segment
                    .complete_filter_properties
                    .binary_search(property)
                    .is_ok()
            })
        })
        .collect::<Vec<_>>();

    // One sequential GET per source to the file-backed spool, fetched
    // concurrently: the merge then reads ranges locally.
    let fetches = selection
        .selected_descriptors
        .iter()
        .map(|source| {
            let store = store.clone();
            async move { super::get_sst_body(store.as_ref(), paths, source).await }
        })
        .collect::<Vec<_>>();
    let bodies = futures::future::try_join_all(fetches).await?;
    let mut readers = Vec::with_capacity(bodies.len());
    let mut input_bytes = 0u64;
    for ((body, segment), source_descriptor) in bodies
        .into_iter()
        .zip(&selected_segments)
        .zip(&selection.selected_descriptors)
    {
        input_bytes = input_bytes.saturating_add(source_descriptor.size_bytes);
        let len = body.len() as u64;
        let source: Arc<dyn SearchVersionRangeSource> = Arc::new(LocalSegmentSource { body });
        let reader = crate::sst::text::v4::TextV4Reader::open(
            source,
            len,
            &selection.captured_state,
            segment,
        )
        .await
        .map_err(|error| Error::Corrupted {
            path: source_descriptor.path.clone(),
            detail: error.to_string(),
        })?;
        readers.push(reader);
    }

    let stats = match selection.mode {
        SearchCompactionMode::DeltaRun => {
            let SearchSegmentStats::Text {
                doc_count: SearchStatValue::Delta(doc_count_delta),
                total_len: SearchStatValue::Delta(total_len_delta),
                term_df_violation_count: 0,
            } = summed_delta_stats(&selection)?
            else {
                return Err(Error::invariant(
                    "text DeltaRun selected invalid signed statistics",
                ));
            };
            Some(crate::sst::text::v4::ReconciledTextDeltaStats {
                doc_count_delta,
                total_len_delta,
            })
        }
        SearchCompactionMode::BasePrefix => None,
    };
    let mut config = crate::sst::text::v4::TextV4ExternalBuildConfig::from_env(
        crate::sst::text::v4::TextV4BuildOptions::default(),
    )?;
    config.memory_budget_bytes = super::per_collector_index_build_memory_bytes(1)?
        .ok_or_else(|| Error::invariant("text segment merge has no build memory share"))?;
    let context = crate::sst::text::v4::TextV4BuildContext {
        analyzer: descriptor.effective_analyzer(),
        sst_id: Uuid::now_v7(),
        event_ranges: selection.selected_event_ranges.clone(),
        complete_filter_properties: filters,
    };
    let state = selection.captured_state.clone();
    let merged = crate::background::spawn_blocking(move || {
        crate::sst::text::v4::merge_text_v4_segments(&state, context, config, stats, &readers)
    })
    .await
    .map_err(|error| Error::invariant(format!("text segment merge panicked: {error}")))??;

    let Some(artifact) = merged.artifact else {
        if selection.mode == SearchCompactionMode::DeltaRun {
            return Err(Error::invariant(
                "non-empty text DeltaRun segment merge produced no output",
            ));
        }
        // Every winner is a suppression: the generation is empty.
        return Ok(BuiltSearchCompaction {
            prepared: PreparedSearchCompaction {
                selection,
                output: None,
                empty_proof_digest: Some(merged.winner_digest),
                metrics: SearchCompactionBuildMetrics {
                    input_bytes,
                    input_rows: merged.input_rows,
                    touched_rows: merged.touched_rows,
                    prepare_millis: elapsed_millis(started),
                    ..Default::default()
                },
            },
            file: None,
        });
    };
    let segment = artifact.output.segment.clone();
    if segment.mutation_count != merged.written_rows
        || artifact.output.version_table.record_count != segment.mutation_count
        || artifact.output.object_len != artifact.len
        || (selection.mode == SearchCompactionMode::DeltaRun
            && merged.touched_rows != segment.mutation_count)
    {
        return Err(Error::invariant(
            "text segment merge output counts disagree with its winner stream",
        ));
    }
    let file_name = format!(
        "{}-{}-{}.ft4",
        segment.sst_id.simple(),
        SstKind::TextIndex.path_tag(),
        descriptor.name
    );
    let output_descriptor = SstDescriptor {
        id: segment.sst_id,
        kind: SstKind::TextIndex,
        scope: descriptor.name,
        level: SstLevel(1),
        path: super::relative_sst_path(1, &file_name),
        size_bytes: artifact.len,
        row_count: segment.mutation_count,
        created_at: Utc::now(),
        min_key: artifact.output.version_table.min_node_id,
        max_key: artifact.output.version_table.max_node_id,
        min_lsn: segment.min_lsn,
        max_lsn: segment.max_lsn,
        schema_version_min: 0,
        schema_version_max: 0,
        property_stats: Vec::new(),
        kind_specific: KindSpecificStats::TextIndex {
            doc_count: segment.live_payload_count,
            term_count: 0,
            total_len: merged.live_total_len,
        },
        bloom: None,
        unique_property_indices: Vec::new(),
        equality_property_indices: Vec::new(),
        composite_equality_indices: Vec::new(),
        label_index: None,
        node_locator: None,
        per_label_property_stats: Vec::new(),
        property_keys: None,
    };
    let scratch_bytes = artifact
        .metrics
        .spool_bytes_written
        .saturating_add(artifact.metrics.filter_spool_bytes);
    Ok(BuiltSearchCompaction {
        prepared: PreparedSearchCompaction {
            selection,
            output: Some(PreparedSearchPayload {
                descriptor: output_descriptor,
                segment: segment.clone(),
            }),
            empty_proof_digest: None,
            metrics: SearchCompactionBuildMetrics {
                input_bytes,
                output_bytes: artifact.len,
                input_rows: merged.input_rows,
                touched_rows: merged.touched_rows,
                live_rows: segment.live_payload_count,
                peak_workspace_bytes: artifact.metrics.peak_logical_memory_bytes as u64,
                scratch_bytes,
                spill_bytes: scratch_bytes,
                prepare_millis: elapsed_millis(started),
                peak_resident_input_bytes: 0,
            },
        },
        file: Some(artifact.file),
    })
}

/// Rebuild a vector generation's clustered base from its own segments (see
/// `sst/vector/base_merge.rs`): the base rows and the deltas' winners, at full
/// precision, stream into the same V5 collector a node scan feeds, so the
/// result is that scan's base without reading the node corpus. The work is
/// linear in the selected segments' bytes. `Ok(None)` abandons the rebuild
/// exactly where a node scan would (a single live row).
#[cfg(feature = "vector-index")]
async fn build_vector_segment_merge(
    store: Arc<dyn ObjectStore>,
    paths: &NamespacePaths,
    base: &LoadedManifest,
    selection: SearchCompactionSelection,
) -> Result<Option<BuiltSearchCompaction>> {
    let started = Instant::now();
    let manifest = &base.manifest;
    if !vector_segment_merge_supported(manifest, &selection) {
        return Err(Error::precondition(
            "vector segment merge selected a generation its segments cannot rebuild",
        ));
    }
    let matches = manifest
        .vector_indexes
        .iter()
        .filter(|descriptor| descriptor.name == selection.captured_state.index_name)
        .collect::<Vec<_>>();
    let [descriptor] = matches.as_slice() else {
        return Err(Error::precondition(
            "vector segment merge catalog entry is missing or ambiguous",
        ));
    };
    let descriptor = (*descriptor).clone();
    let filters = crate::search_lsm::vector_native_filter_properties(manifest, &descriptor);
    let segments = selection.captured_state.segments.clone();

    // One sequential GET per source to the file-backed spool, fetched
    // concurrently: the merge then reads ranges locally.
    let fetches = selection
        .selected_descriptors
        .iter()
        .map(|source| {
            let store = store.clone();
            async move { super::get_sst_body(store.as_ref(), paths, source).await }
        })
        .collect::<Vec<_>>();
    let bodies = futures::future::try_join_all(fetches).await?;
    let mut base_reader = None;
    let mut deltas = Vec::with_capacity(bodies.len());
    let mut input_bytes = 0u64;
    for ((body, segment), source_descriptor) in bodies
        .into_iter()
        .zip(&segments)
        .zip(&selection.selected_descriptors)
    {
        if source_descriptor.id != segment.sst_id {
            return Err(Error::invariant(
                "vector segment merge descriptor/segment order differs",
            ));
        }
        input_bytes = input_bytes.saturating_add(source_descriptor.size_bytes);
        let len = body.len() as u64;
        let local = Arc::new(LocalSegmentSource { body });
        let corrupted = |error: Error| Error::Corrupted {
            path: source_descriptor.path.clone(),
            detail: error.to_string(),
        };
        match segment.role {
            SearchSegmentRole::Base => {
                let source: Arc<dyn crate::sst::vector::v5::VectorV5RangeSource> = local;
                let reader = crate::sst::vector::v5::VectorV5Reader::open(source, len)
                    .await
                    .map_err(corrupted)?;
                let (min_key, max_key) = reader.node_id_bounds();
                if reader.point_count() != segment.live_payload_count
                    || reader.point_count() != source_descriptor.row_count
                    || min_key != source_descriptor.min_key
                    || max_key != source_descriptor.max_key
                    || !matches!(
                        segment.stats,
                        SearchSegmentStats::Vector {
                            live_count: SearchStatValue::Absolute(count)
                        } if count == reader.point_count()
                    )
                {
                    return Err(corrupted(Error::invariant(
                        "vector base body disagrees with its descriptor and segment",
                    )));
                }
                base_reader = Some(reader);
            }
            SearchSegmentRole::Delta => {
                let source: Arc<dyn SearchVersionRangeSource> = local;
                let reader = crate::sst::vector::v6::VectorV6Reader::open(
                    source,
                    len,
                    &selection.captured_state,
                    segment,
                    &descriptor,
                )
                .await
                .map_err(corrupted)?;
                if reader.version_reader().reference().record_count != source_descriptor.row_count {
                    return Err(corrupted(Error::invariant(
                        "vector delta version count disagrees with its descriptor",
                    )));
                }
                deltas.push(reader);
            }
        }
    }

    let mut collector = crate::sst::vector::v5::external::VectorV5ExternalBuildConfig::from_env()?;
    collector.memory_budget_bytes = super::per_collector_index_build_memory_bytes(1)?
        .ok_or_else(|| Error::invariant("vector segment merge has no build memory share"))?;
    let options = super::vector_v5_build_options();
    let merge_descriptor = descriptor.clone();
    let merge_filters = filters.clone();
    let merged = crate::background::spawn_blocking(move || {
        crate::sst::vector::base_merge::merge_vector_base(
            crate::sst::vector::base_merge::VectorBaseMergeInput {
                descriptor: &merge_descriptor,
                filter_properties: &merge_filters,
                base: base_reader.as_ref(),
                deltas: &deltas,
                collector,
                options,
            },
        )
    })
    .await
    .map_err(|error| Error::invariant(format!("vector segment merge panicked: {error}")))??;

    let mut digest = winner_hasher(&selection);
    digest.update(&merged.winner_digest.to_le_bytes());
    finish_vector_base(
        selection,
        descriptor,
        filters,
        merged.artifact,
        VectorBaseCounts {
            input_bytes,
            input_rows: merged.input_rows,
            touched_rows: merged.touched_rows,
            live_rows: merged.live_rows,
            empty_proof_digest: digest.digest().max(1),
            merge_workspace_bytes: merged.peak_merge_workspace_bytes as u64,
        },
        started,
    )
}

#[cfg(any(feature = "vector-index", feature = "text-index"))]
async fn open_compaction_search_source(
    store: Arc<dyn ObjectStore>,
    paths: &NamespacePaths,
    descriptor: &SstDescriptor,
) -> Result<Arc<CompactionSearchRangeSource>> {
    let absolute = descriptor_path(paths, descriptor);
    let meta = store.head(&absolute).await?;
    if meta.location != absolute || meta.size != descriptor.size_bytes {
        return Err(Error::Corrupted {
            path: absolute.to_string(),
            detail: format!(
                "Search-LSM compaction source HEAD disagrees with descriptor (location={}, \
                 size={}, expected_size={})",
                meta.location, meta.size, descriptor.size_bytes
            ),
        });
    }
    let pinned =
        crate::range_cache::PinnedObjectRangeSource::from_create_only_meta(store, meta).await?;
    Ok(Arc::new(CompactionSearchRangeSource { pinned }))
}

#[cfg(any(feature = "vector-index", feature = "text-index"))]
#[derive(Debug, Default)]
struct VersionRunCursor {
    page: usize,
    offset: usize,
    records: Vec<SearchVersionRecord>,
}

#[cfg(any(feature = "vector-index", feature = "text-index"))]
impl VersionRunCursor {
    fn current(&self) -> Option<SearchVersionRecord> {
        self.records.get(self.offset).copied()
    }
}

/// Bounded k-way merge over already-sorted NAMISV01 runs. It retains one
/// checksummed page (at most 512 records) per selected source.
#[cfg(any(feature = "vector-index", feature = "text-index"))]
struct VersionRunMerge<'a> {
    readers: Vec<&'a SearchVersionTableReader>,
    cursors: Vec<VersionRunCursor>,
    heap: BinaryHeap<Reverse<([u8; 16], usize)>>,
    input_rows: u64,
    touched_rows: u64,
}

#[cfg(any(feature = "vector-index", feature = "text-index"))]
impl<'a> VersionRunMerge<'a> {
    async fn open(readers: Vec<&'a SearchVersionTableReader>) -> Result<Self> {
        // A DeltaRun selects at least two runs; the analyzer catch-up (see
        // `prepare_text_catch_up`) may read a single one.
        if readers.is_empty() {
            return Err(Error::invariant(
                "Search-LSM version merge requires at least one source run",
            ));
        }
        let input_rows = readers.iter().try_fold(0u64, |total, reader| {
            total
                .checked_add(reader.reference().record_count)
                .ok_or_else(|| Error::invariant("DeltaRun source record count overflows"))
        })?;
        let mut cursors = Vec::with_capacity(readers.len());
        let mut heap = BinaryHeap::with_capacity(readers.len());
        for (source, reader) in readers.iter().enumerate() {
            if reader.page_count() == 0 {
                return Err(Error::Corrupted {
                    path: "<search-delta-version-table>".into(),
                    detail: "selected DeltaRun source has no version pages".into(),
                });
            }
            let records = reader.read_page(0).await?;
            let first = records.first().ok_or_else(|| Error::Corrupted {
                path: "<search-delta-version-table>".into(),
                detail: "selected DeltaRun source begins with an empty version page".into(),
            })?;
            heap.push(Reverse((first.node_id, source)));
            cursors.push(VersionRunCursor {
                page: 0,
                offset: 0,
                records,
            });
        }
        Ok(Self {
            readers,
            cursors,
            heap,
            input_rows,
            touched_rows: 0,
        })
    }

    fn input_rows(&self) -> u64 {
        self.input_rows
    }

    fn touched_rows(&self) -> u64 {
        self.touched_rows
    }

    async fn advance_source(&mut self, source: usize) -> Result<()> {
        let cursor = self
            .cursors
            .get_mut(source)
            .ok_or_else(|| Error::invariant("DeltaRun heap source is out of bounds"))?;
        cursor.offset = cursor
            .offset
            .checked_add(1)
            .ok_or_else(|| Error::invariant("DeltaRun page offset overflows"))?;
        if cursor.offset == cursor.records.len() {
            cursor.page = cursor
                .page
                .checked_add(1)
                .ok_or_else(|| Error::invariant("DeltaRun page ordinal overflows"))?;
            if cursor.page == self.readers[source].page_count() {
                cursor.records.clear();
                cursor.offset = 0;
                return Ok(());
            }
            cursor.records = self.readers[source].read_page(cursor.page).await?;
            cursor.offset = 0;
            if cursor.records.is_empty() {
                return Err(Error::Corrupted {
                    path: "<search-delta-version-table>".into(),
                    detail: "selected DeltaRun source contains an empty version page".into(),
                });
            }
        }
        let next = cursor
            .current()
            .ok_or_else(|| Error::invariant("DeltaRun cursor lost its current record"))?;
        self.heap.push(Reverse((next.node_id, source)));
        Ok(())
    }

    /// Return the next distinct-NodeId winner batch.
    async fn next_batch(&mut self, limit: usize) -> Result<Vec<SearchVersionRecord>> {
        if limit == 0 {
            return Err(Error::precondition(
                "DeltaRun merge batch limit must be positive",
            ));
        }
        let mut output = Vec::with_capacity(limit);
        while output.len() < limit {
            let Some(Reverse((node_id, _))) = self.heap.peek().copied() else {
                break;
            };
            let mut versions = Vec::new();
            while let Some(Reverse((candidate, source))) = self.heap.peek().copied() {
                if candidate != node_id {
                    break;
                }
                self.heap.pop();
                let record = self.cursors[source].current().ok_or_else(|| {
                    Error::invariant("DeltaRun heap points at an exhausted cursor")
                })?;
                if record.node_id != node_id {
                    return Err(Error::invariant(
                        "DeltaRun heap key disagrees with its version record",
                    ));
                }
                versions.push(record);
                self.advance_source(source).await?;
            }
            let winner = reconcile_node_versions(versions).map_err(|error| Error::Corrupted {
                path: "<search-delta-version-tables>".into(),
                detail: error.to_string(),
            })?;
            output.push(winner.ok_or_else(|| {
                Error::invariant("non-empty DeltaRun version group produced no winner")
            })?);
            self.touched_rows = self
                .touched_rows
                .checked_add(1)
                .ok_or_else(|| Error::invariant("DeltaRun touched row count overflows"))?;
        }
        Ok(output)
    }
}

#[cfg(feature = "text-index")]
#[derive(Debug, Default)]
struct TermDeltaRunCursor {
    block: usize,
    offset: usize,
    terms: Vec<crate::sst::text::v4::TextV4TermDelta>,
}

#[cfg(feature = "text-index")]
impl TermDeltaRunCursor {
    fn current(&self) -> Option<&crate::sst::text::v4::TextV4TermDelta> {
        self.terms.get(self.offset)
    }
}

/// Bounded lexical k-way merge of authenticated FT4 per-term signed
/// statistics. Like [`VersionRunMerge`], it retains one checksummed block per
/// source rather than a generation-wide vocabulary.
#[cfg(feature = "text-index")]
struct TermDeltaRunMerge<'a> {
    readers: Vec<&'a crate::sst::text::v4::TextV4Reader>,
    cursors: Vec<TermDeltaRunCursor>,
    heap: BinaryHeap<Reverse<(String, usize)>>,
}

#[cfg(feature = "text-index")]
impl<'a> TermDeltaRunMerge<'a> {
    async fn open(readers: Vec<&'a crate::sst::text::v4::TextV4Reader>) -> Result<Self> {
        let mut cursors = Vec::with_capacity(readers.len());
        let mut heap = BinaryHeap::with_capacity(readers.len());
        for (source, reader) in readers.iter().enumerate() {
            let terms = if reader.term_delta_block_count() == 0 {
                Vec::new()
            } else {
                reader.read_term_delta_block(0).await?
            };
            if reader.term_delta_block_count() != 0 && terms.is_empty() {
                return Err(Error::Corrupted {
                    path: "<text-delta-dictionary>".into(),
                    detail: "FT4 dictionary contains an empty term-delta block".into(),
                });
            }
            if let Some(first) = terms.first() {
                heap.push(Reverse((first.term.clone(), source)));
            }
            cursors.push(TermDeltaRunCursor {
                block: 0,
                offset: 0,
                terms,
            });
        }
        Ok(Self {
            readers,
            cursors,
            heap,
        })
    }

    async fn advance_source(&mut self, source: usize) -> Result<()> {
        let cursor = self
            .cursors
            .get_mut(source)
            .ok_or_else(|| Error::invariant("FT4 term heap source is out of bounds"))?;
        cursor.offset = cursor
            .offset
            .checked_add(1)
            .ok_or_else(|| Error::invariant("FT4 term block offset overflows"))?;
        if cursor.offset == cursor.terms.len() {
            cursor.block = cursor
                .block
                .checked_add(1)
                .ok_or_else(|| Error::invariant("FT4 term block ordinal overflows"))?;
            if cursor.block == self.readers[source].term_delta_block_count() {
                cursor.terms.clear();
                cursor.offset = 0;
                return Ok(());
            }
            cursor.terms = self.readers[source]
                .read_term_delta_block(cursor.block)
                .await?;
            cursor.offset = 0;
            if cursor.terms.is_empty() {
                return Err(Error::Corrupted {
                    path: "<text-delta-dictionary>".into(),
                    detail: "FT4 dictionary contains an empty term-delta block".into(),
                });
            }
        }
        let next = cursor
            .current()
            .ok_or_else(|| Error::invariant("FT4 term cursor lost its current record"))?;
        self.heap.push(Reverse((next.term.clone(), source)));
        Ok(())
    }

    async fn next_batch(
        &mut self,
        limit: usize,
    ) -> Result<Vec<crate::sst::text::v4::TextV4TermDelta>> {
        if limit == 0 {
            return Err(Error::precondition(
                "FT4 term merge batch limit must be positive",
            ));
        }
        let mut output = Vec::with_capacity(limit);
        while output.len() < limit {
            let Some(Reverse((term, _))) = self.heap.peek().cloned() else {
                break;
            };
            let mut delta_df = 0i64;
            while let Some(Reverse((candidate, source))) = self.heap.peek().cloned() {
                if candidate != term {
                    break;
                }
                self.heap.pop();
                let current = self.cursors[source].current().ok_or_else(|| {
                    Error::invariant("FT4 term heap points at an exhausted cursor")
                })?;
                if current.term != term {
                    return Err(Error::invariant(
                        "FT4 term heap key disagrees with its dictionary record",
                    ));
                }
                delta_df =
                    delta_df
                        .checked_add(current.delta_df)
                        .ok_or_else(|| Error::Corrupted {
                            path: "<text-delta-dictionaries>".into(),
                            detail: format!(
                                "signed document frequency for term '{term}' overflows"
                            ),
                        })?;
                self.advance_source(source).await?;
            }
            output.push(crate::sst::text::v4::TextV4TermDelta { term, delta_df });
        }
        Ok(output)
    }
}

/// The registration of a base build that has produced and uploaded its
/// output but not installed it yet: the build stays counted in
/// [`crate::search_progress::builds_in_flight`] until this drops, so an idle
/// stop does not discard an upload the manifest is about to reference.
pub(crate) type SearchBuildHold = Option<Arc<crate::search_progress::BuildGuard>>;

/// Build and upload selected physical Search-LSM rewrites without holding the
/// writer lock.
///
/// Rare BasePrefix work shares one global Node winner scan. Routine DeltaRun
/// work instead scrubs and k-way merges only its selected version tables, then
/// point-reads the touched IDs from this exact [`LoadedManifest`]. Immutable
/// data objects are uploaded before the returned plan can reach manifest CAS.
/// Also returns the base build's registration, for the caller to hold until
/// the install (see [`SearchBuildHold`]).
#[cfg(test)]
pub(super) async fn prepare_search_compactions_held(
    store: Arc<dyn ObjectStore>,
    paths: &NamespacePaths,
    base: &LoadedManifest,
    selections: Vec<SearchCompactionSelection>,
) -> Result<(Vec<PreparedSearchCompaction>, SearchBuildHold)> {
    prepare_search_compactions_with(store, paths, base, selections, true, true, false, None).await
}

/// [`prepare_search_compactions_held`] whose node-corpus full-text base, when
/// the pass scans exactly one, checkpoints durably (or resumes `checkpoint`'s
/// job), see [`crate::search_build`].
pub(super) async fn prepare_search_compactions_checkpointed(
    store: Arc<dyn ObjectStore>,
    paths: &NamespacePaths,
    base: &LoadedManifest,
    selections: Vec<SearchCompactionSelection>,
    checkpoint: Option<BuildCheckpointRequest>,
) -> Result<(Vec<PreparedSearchCompaction>, SearchBuildHold)> {
    prepare_search_compactions_with(
        store, paths, base, selections, true, true, false, checkpoint,
    )
    .await
}

/// How a node-corpus base build of one pass checkpoints
/// ([`crate::search_build`]).
#[derive(Debug, Clone)]
pub(crate) struct BuildCheckpointRequest {
    pub(crate) config: crate::search_build::BuildCheckpointConfig,
    pub(crate) kind: crate::search_build::BuildKind,
    pub(crate) writer_epoch: u64,
    /// The generation's published signature (the job's key). `None`: the
    /// selection's own (a routine base is built against the published one).
    pub(crate) source_signature: Option<String>,
    /// A durable state to continue, validated by the caller against the
    /// current manifest; the build checks it against this basis.
    pub(crate) resume: Option<crate::search_build::BuildCheckpoint>,
}

impl BuildCheckpointRequest {
    /// A fresh routine request from the environment; `None` when disabled.
    pub(crate) fn for_paths(
        paths: &NamespacePaths,
        kind: crate::search_build::BuildKind,
        writer_epoch: u64,
    ) -> Option<Self> {
        crate::search_build::config_for(paths).map(|config| Self {
            config,
            kind,
            writer_epoch,
            source_signature: None,
            resume: None,
        })
    }
}

/// A BasePrefix over every segment of the Active text generation
/// `index_name`, for a base re-tokenized from the node corpus (the analyzer
/// migration: the segments' postings were produced by another analyzer, so
/// they cannot be folded together). `None` when the generation is not Active
/// with segments, or owns no exact event prefix.
#[cfg(feature = "text-index")]
pub(super) fn select_text_reanalysis(
    manifest: &Manifest,
    index_name: &str,
) -> Result<Option<SearchCompactionSelection>> {
    let policy = SearchCompactionPolicy::for_scheduling();
    let Some(state) = manifest
        .search_lsm
        .iter()
        .find(|state| state.kind == SearchLsmKind::Text && state.index_name == index_name)
    else {
        return Ok(None);
    };
    if state.status != SearchLsmStatus::Active || state.segments.is_empty() {
        return Ok(None);
    }
    if !manifest
        .ssts
        .iter()
        .any(|descriptor| descriptor.kind == SstKind::Nodes)
    {
        return Ok(None);
    }
    let mut descriptors = Vec::with_capacity(state.segments.len());
    for segment in &state.segments {
        let matches = manifest
            .ssts
            .iter()
            .filter(|descriptor| descriptor.id == segment.sst_id)
            .collect::<Vec<_>>();
        let [descriptor] = matches.as_slice() else {
            return Ok(None);
        };
        if descriptor.kind != state.kind.sst_kind() || descriptor.scope != state.index_name {
            return Ok(None);
        }
        descriptors.push((*descriptor).clone());
    }
    let Ok(ranges) = compressed_event_union(
        state
            .segments
            .iter()
            .flat_map(|segment| segment.event_ranges.iter().copied())
            .chain(state.proven_empty_event_ranges.iter().copied()),
    ) else {
        return Ok(None);
    };
    if ranges.as_slice() != [SearchEventRange::new(0, state.next_event_seq)] {
        return Ok(None);
    }
    Ok(Some(SearchCompactionSelection {
        mode: SearchCompactionMode::BasePrefix,
        captured_state: state.clone(),
        selected_segment_start: 0,
        selected_descriptors: descriptors,
        selected_event_ranges: ranges,
        captured_coverage_digest: super::input_coverage_digest(&state.coverage)?,
        hard_segment_cap: policy.hard_segment_cap,
    }))
}

/// Build the base a [`select_text_reanalysis`] selection names from the node
/// corpus, under the process-wide one-base-at-a-time gate and the index-build
/// memory budget, never by merging the selected segments; the build
/// checkpoints durably as `checkpoint` says.
#[cfg(feature = "text-index")]
pub(super) async fn prepare_text_reanalysis_checkpointed(
    store: Arc<dyn ObjectStore>,
    paths: &NamespacePaths,
    base: &LoadedManifest,
    selection: SearchCompactionSelection,
    checkpoint: Option<BuildCheckpointRequest>,
) -> Result<(Vec<PreparedSearchCompaction>, SearchBuildHold)> {
    prepare_search_compactions_with(
        store,
        paths,
        base,
        vec![selection],
        true,
        false,
        true,
        checkpoint,
    )
    .await
}

/// Re-tokenize, with the target analyzer, the deltas a flush appended to text
/// index `index_name` while its re-analysis base was being built.
///
/// The base covers the first `basis_segment_count` segments of the basis
/// generation: the corpus as of `basis`. Every segment `current` holds after
/// them was written by the old analyzer. They are replaced by one delta of
/// the target analyzer that moves each document they touch from its state in
/// `basis` (what the new base indexed) to its state in `current`, exactly as
/// a flush would have written it had the index been folded all along: same
/// event ranges, signed statistics derived from the before and after images.
/// Only the touched documents are read, so the cost is that of the writes
/// since the basis, never of the corpus.
///
/// `source_analyzer` is the analyzer the replaced deltas were written with;
/// each touched document's current payload must fingerprint, under it, to the
/// winner those deltas recorded, or the catch-up is refused (the snapshots do
/// not describe the same documents). `source_state` is the generation as
/// those deltas were written (before re-signing): their footers name its
/// lineage.
#[cfg(feature = "text-index")]
#[allow(clippy::too_many_arguments)]
pub(super) async fn prepare_text_catch_up(
    store: Arc<dyn ObjectStore>,
    paths: &NamespacePaths,
    basis: &LoadedManifest,
    current: &LoadedManifest,
    source_state: &SearchLsmState,
    index_name: &str,
    basis_segment_count: usize,
    source_analyzer: crate::text::TextAnalyzer,
) -> Result<PreparedSearchCompaction> {
    const BATCH_ROWS: usize = 512;
    let started = Instant::now();
    let manifest = &current.manifest;
    let policy = SearchCompactionPolicy::for_scheduling();
    let state = manifest
        .search_lsm
        .iter()
        .find(|state| state.kind == SearchLsmKind::Text && state.index_name == index_name)
        .ok_or_else(|| Error::precondition("re-analysis catch-up: text generation disappeared"))?
        .clone();
    let extra = state
        .segments
        .get(basis_segment_count..)
        .filter(|extra| !extra.is_empty())
        .ok_or_else(|| Error::invariant("re-analysis catch-up has no segment to replace"))?;
    let mut selected_descriptors = Vec::with_capacity(extra.len());
    for segment in extra {
        if segment.role != SearchSegmentRole::Delta
            || segment.format != SearchSegmentFormat::TextV4
            || segment.payload != SearchSegmentPayload::Complete
        {
            return Err(Error::precondition(
                "re-analysis catch-up: a segment after the basis is not a complete FT4 delta",
            ));
        }
        if !source_state.segments.contains(segment) {
            return Err(Error::invariant(
                "re-analysis catch-up: source generation lacks a replaced segment",
            ));
        }
        let matches = manifest
            .ssts
            .iter()
            .filter(|descriptor| descriptor.id == segment.sst_id)
            .collect::<Vec<_>>();
        let [descriptor] = matches.as_slice() else {
            return Err(Error::precondition(
                "re-analysis catch-up: a delta descriptor is missing or ambiguous",
            ));
        };
        selected_descriptors.push((*descriptor).clone());
    }
    let selection = SearchCompactionSelection {
        mode: SearchCompactionMode::DeltaRun,
        selected_segment_start: basis_segment_count,
        selected_event_ranges: compressed_event_union(
            extra
                .iter()
                .flat_map(|segment| segment.event_ranges.iter().copied()),
        )?,
        captured_coverage_digest: super::input_coverage_digest(&state.coverage)?,
        hard_segment_cap: policy.hard_segment_cap,
        selected_descriptors,
        captured_state: state.clone(),
    };
    let descriptor = manifest
        .text_indexes
        .iter()
        .find(|descriptor| descriptor.name == index_name)
        .cloned()
        .ok_or_else(|| Error::precondition("re-analysis catch-up: text index disappeared"))?;
    let filters = crate::search_lsm::text_native_filter_properties(manifest, &descriptor);

    let mut readers = Vec::with_capacity(extra.len());
    let mut input_bytes = 0u64;
    for (segment, source_descriptor) in extra.iter().zip(&selection.selected_descriptors) {
        input_bytes = input_bytes.saturating_add(source_descriptor.size_bytes);
        let source = open_compaction_search_source(store.clone(), paths, source_descriptor).await?;
        let source: Arc<dyn SearchVersionRangeSource> = source;
        let reader = crate::sst::text::v4::TextV4Reader::open(
            source,
            source_descriptor.size_bytes,
            source_state,
            segment,
        )
        .await
        .map_err(|error| Error::Corrupted {
            path: source_descriptor.path.clone(),
            detail: error.to_string(),
        })?;
        readers.push(reader);
    }
    let version_readers = readers
        .iter()
        .map(|reader| reader.version_reader())
        .collect::<Vec<_>>();
    let mut winners_merge = VersionRunMerge::open(version_readers).await?;
    let input_rows = winners_merge.input_rows();

    let mut config = crate::sst::text::v4::TextV4ExternalBuildConfig::from_env(
        crate::sst::text::v4::TextV4BuildOptions::default(),
    )?;
    config.memory_budget_bytes = super::per_collector_index_build_memory_bytes(1)?
        .ok_or_else(|| Error::invariant("re-analysis catch-up has no build memory share"))?;
    let analyzer = descriptor.effective_analyzer();
    let build_state = state.clone();
    let build_context = crate::sst::text::v4::TextV4BuildContext {
        analyzer,
        sst_id: Uuid::now_v7(),
        event_ranges: selection.selected_event_ranges.clone(),
        complete_filter_properties: filters.clone(),
    };
    type CatchUpBatch = Vec<crate::sst::text::v4::TextV4Mutation>;
    let (sender, mut receiver) = tokio::sync::mpsc::channel::<CatchUpBatch>(2);
    let builder_handle = crate::background::spawn_blocking(move || {
        let mut builder = crate::sst::text::v4::TextV4ExternalBuilder::with_config(
            &build_state,
            build_context,
            config,
        )?;
        let mut live_total_len = 0u64;
        while let Some(batch) = receiver.blocking_recv() {
            for mutation in batch {
                if mutation.before != mutation.after {
                    if let Some(after) = &mutation.after {
                        live_total_len = live_total_len.saturating_add(
                            crate::text::visit_tokens_with(analyzer, &after.text, |_| {}) as u64,
                        );
                    }
                }
                builder.push(mutation)?;
            }
        }
        Ok::<_, Error>((builder.finish()?, live_total_len))
    });

    let empty_memtable = MemtableSnapshot::empty();
    let before_snapshot =
        crate::read::Snapshot::new(basis.clone(), &empty_memtable, store.clone(), paths.clone());
    let after_snapshot = crate::read::Snapshot::new(
        current.clone(),
        &empty_memtable,
        store.clone(),
        paths.clone(),
    );
    let mut digest = Xxh3::new();
    digest.update(b"NamiDB/TextReanalysisCatchUp/v1");
    let mut touched_rows = 0u64;
    let producer_result: Result<()> = async {
        loop {
            let winners = winners_merge.next_batch(BATCH_ROWS).await?;
            if winners.is_empty() {
                return Ok(());
            }
            touched_rows = touched_rows.saturating_add(winners.len() as u64);
            let ids = winners
                .iter()
                .map(|record| NodeId::from_uuid(Uuid::from_bytes(record.node_id)))
                .collect::<Vec<_>>();
            let (before, after) = tokio::try_join!(
                before_snapshot.batch_lookup_nodes("", &ids),
                after_snapshot.batch_lookup_nodes("", &ids),
            )?;
            if before.len() != winners.len() || after.len() != winners.len() {
                return Err(Error::invariant(
                    "re-analysis catch-up point-read returned the wrong cardinality",
                ));
            }
            let mut batch = Vec::with_capacity(winners.len());
            for ((record, before), after) in winners.into_iter().zip(&before).zip(&after) {
                let before = text_payload_from_node(&descriptor, &filters, before.as_ref());
                let after_payload = text_payload_from_node(&descriptor, &filters, after.as_ref());
                let consistent = match (&record.operation, &after_payload) {
                    (SearchVersionOperation::Live { .. }, Some(payload)) => {
                        crate::sst::text::v4::text_v4_payload_fingerprint(payload, source_analyzer)?
                            == record.payload_fingerprint
                    }
                    (SearchVersionOperation::Suppress, None) => true,
                    _ => false,
                };
                if !consistent {
                    return Err(Error::precondition(
                        "re-analysis catch-up: a document's current payload disagrees with the \
                         delta that recorded it",
                    ));
                }
                digest.update(&record.node_id);
                digest.update(&record.lsn.to_le_bytes());
                batch.push(crate::sst::text::v4::TextV4Mutation {
                    node_id: record.node_id,
                    lsn: record.lsn,
                    before,
                    after: after_payload,
                });
            }
            sender.send(batch).await.map_err(|_| {
                Error::precondition("re-analysis catch-up builder stopped before the last batch")
            })?;
        }
    }
    .await;
    drop(sender);
    let built = builder_handle.await.map_err(|error| {
        Error::invariant(format!("re-analysis catch-up builder panicked: {error}"))
    })?;
    producer_result?;
    let (artifact, live_total_len) = built?;
    let metrics = |output_bytes: u64, live_rows: u64| SearchCompactionBuildMetrics {
        input_bytes,
        output_bytes,
        input_rows,
        touched_rows,
        live_rows,
        prepare_millis: elapsed_millis(started),
        ..Default::default()
    };
    let Some(artifact) = artifact else {
        // Every touched document folds to what the base already holds.
        return Ok(PreparedSearchCompaction {
            selection,
            output: None,
            empty_proof_digest: Some(digest.digest().max(1)),
            metrics: metrics(0, 0),
        });
    };
    let segment = artifact.output.segment.clone();
    let file_name = format!(
        "{}-{}-{}.ft4",
        segment.sst_id.simple(),
        SstKind::TextIndex.path_tag(),
        descriptor.name
    );
    let output_descriptor = SstDescriptor {
        id: segment.sst_id,
        kind: SstKind::TextIndex,
        scope: descriptor.name.clone(),
        level: SstLevel(1),
        path: super::relative_sst_path(1, &file_name),
        size_bytes: artifact.len,
        row_count: segment.mutation_count,
        created_at: Utc::now(),
        min_key: artifact.output.version_table.min_node_id,
        max_key: artifact.output.version_table.max_node_id,
        min_lsn: segment.min_lsn,
        max_lsn: segment.max_lsn,
        schema_version_min: 0,
        schema_version_max: 0,
        property_stats: Vec::new(),
        kind_specific: KindSpecificStats::TextIndex {
            doc_count: segment.live_payload_count,
            term_count: 0,
            total_len: live_total_len,
        },
        bloom: None,
        unique_property_indices: Vec::new(),
        equality_property_indices: Vec::new(),
        composite_equality_indices: Vec::new(),
        label_index: None,
        node_locator: None,
        per_label_property_stats: Vec::new(),
        property_keys: None,
    };
    let output_bytes = artifact.len;
    let file_len = artifact.file.metadata()?.len();
    if file_len != output_bytes {
        return Err(Error::invariant(
            "re-analysis catch-up artifact length disagrees with its descriptor",
        ));
    }
    crate::spooled_object::put_spooled_object(
        store,
        &descriptor_path(paths, &output_descriptor),
        crate::spooled_object::SpooledObject::from_file(artifact.file, file_len),
    )
    .await?;
    let live_rows = segment.live_payload_count;
    Ok(PreparedSearchCompaction {
        selection,
        output: Some(PreparedSearchPayload {
            descriptor: output_descriptor,
            segment,
        }),
        empty_proof_digest: None,
        metrics: metrics(output_bytes, live_rows),
    })
}

/// Serializes Search-LSM base rebuilds across every namespace of a process.
static BASE_REBUILD_GATE: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

/// One analyzer re-analysis base build at a time per process.
///
/// A re-analysis reads the whole node corpus and can run for most of an hour
/// on a large index, so it does not hold [`BASE_REBUILD_GATE`]: routine base
/// builds (a vector base rebuild, a new index's activation, the base of
/// another namespace) keep running beside it. To keep the index-build memory
/// at one budget in total, it first waits for the routine build in flight,
/// then both it and every routine build started while it runs take half of
/// the budget (see [`shared_build_memory`]).
#[cfg(feature = "text-index")]
static TEXT_REANALYSIS_GATE: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

/// Set while a re-analysis base build runs (see [`TEXT_REANALYSIS_GATE`]).
static TEXT_REANALYSIS_ACTIVE: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// Clears [`TEXT_REANALYSIS_ACTIVE`] when the re-analysis build ends, however
/// it ends.
#[cfg(feature = "text-index")]
struct TextReanalysisActive {
    _gate: tokio::sync::MutexGuard<'static, ()>,
}

#[cfg(feature = "text-index")]
impl Drop for TextReanalysisActive {
    fn drop(&mut self) {
        TEXT_REANALYSIS_ACTIVE.store(false, std::sync::atomic::Ordering::SeqCst);
    }
}

/// The build memory of one base collector: `per_collector`, halved while a
/// re-analysis runs beside the routine base builds.
fn shared_build_memory(per_collector: usize) -> usize {
    if TEXT_REANALYSIS_ACTIVE.load(std::sync::atomic::Ordering::SeqCst) {
        (per_collector / 2).max(super::MIN_INDEX_BUILD_MEMORY_PER_COLLECTOR)
    } else {
        per_collector
    }
}

/// [`prepare_search_compactions_held`]; `vector_segment_merge: false` forces every
/// vector base through the node scan (tests compare the two builds).
#[allow(clippy::too_many_arguments)]
async fn prepare_search_compactions_with(
    store: Arc<dyn ObjectStore>,
    paths: &NamespacePaths,
    base: &LoadedManifest,
    selections: Vec<SearchCompactionSelection>,
    vector_segment_merge: bool,
    text_segment_merge: bool,
    reanalysis: bool,
    checkpoint: Option<BuildCheckpointRequest>,
) -> Result<(Vec<PreparedSearchCompaction>, SearchBuildHold)> {
    if selections.is_empty() {
        return Ok((Vec::new(), None));
    }
    let manifest = &base.manifest;
    let (base_selections, delta_selections): (Vec<_>, Vec<_>) = selections
        .into_iter()
        .partition(|selection| selection.mode == SearchCompactionMode::BasePrefix);
    // C2 (3.6 gate 3): a checkpoint describes one builder, so on a large
    // corpus a pass scans for one base and leaves the others planned.
    #[cfg(any(feature = "vector-index", feature = "text-index"))]
    let base_selections = one_scanned_base_per_pass(
        paths,
        manifest,
        base_selections,
        checkpoint.as_ref(),
        vector_segment_merge,
        text_segment_merge,
    );
    // One registration for every base of the pass, folded from segments or
    // scanned from the nodes, from before the gate until the caller installs
    // (or drops) the result. `SHOW INDEXES` reports a Building generation's
    // progress from it.
    let progress = (!base_selections.is_empty()).then(|| {
        Arc::new(crate::search_progress::begin_build(
            base_selections.iter().map(|selection| {
                (
                    selection.captured_state.generation_id,
                    selection.captured_state.index_name.clone(),
                )
            }),
            manifest
                .ssts
                .iter()
                .filter(|descriptor| descriptor.kind == SstKind::Nodes)
                .fold(0u64, |total, descriptor| {
                    total.saturating_add(descriptor.row_count)
                }),
        ))
    });
    // Base rebuilds run one at a time per process: each is bounded by the
    // index-build memory and spool budgets, so several namespaces rebuilding
    // at once (every pre-3.5.1 vector base after an upgrade, say) would
    // multiply both. Delta runs stay concurrent.
    #[cfg(feature = "text-index")]
    let mut reanalysis_active = None;
    let base_gate = if base_selections.is_empty() {
        None
    } else if reanalysis {
        #[cfg(feature = "text-index")]
        {
            let gate = TEXT_REANALYSIS_GATE.lock().await;
            // Wait out the routine build in flight (it holds the full
            // budget); every later one sees the flag and takes half.
            let routine = BASE_REBUILD_GATE.lock().await;
            TEXT_REANALYSIS_ACTIVE.store(true, std::sync::atomic::Ordering::SeqCst);
            drop(routine);
            reanalysis_active = Some(TextReanalysisActive { _gate: gate });
        }
        None
    } else {
        Some(BASE_REBUILD_GATE.lock().await)
    };
    // 3.8 W1: the gate wait is the build's first timed phase.
    if let Some(progress) = &progress {
        progress.gate_passed();
    }
    // A full-text base over FT4 segments folds by merging postings and a
    // vector base over VG5/VG6 segments by merging their rows; only the rest
    // (legacy or shadow bases, Building generations) scan the node corpus.
    let mut built = Vec::with_capacity(base_selections.len() + delta_selections.len());
    // A merge that fails falls back to the node scan, so one unexpected
    // segment never holds back every base of the pass.
    #[cfg(feature = "vector-index")]
    let base_selections = if vector_segment_merge {
        let (merged, mut scanned): (Vec<_>, Vec<_>) = base_selections
            .into_iter()
            .partition(|selection| vector_segment_merge_supported(manifest, selection));
        for selection in merged {
            match build_vector_segment_merge(store.clone(), paths, base, selection.clone()).await {
                Ok(Some(merged)) => built.push(merged),
                // Abandoned like a node scan would be (a single live row).
                Ok(None) => {}
                Err(error) => {
                    tracing::warn!(
                        index = %selection.captured_state.index_name,
                        %error,
                        "vector segment merge failed; rebuilding the base from node documents"
                    );
                    scanned.push(selection);
                }
            }
        }
        scanned
    } else {
        base_selections
    };
    #[cfg(not(feature = "vector-index"))]
    let _ = vector_segment_merge;
    #[cfg(not(feature = "text-index"))]
    let _ = text_segment_merge;
    #[cfg(feature = "text-index")]
    let base_selections = {
        let (merged, mut scanned): (Vec<_>, Vec<_>) =
            base_selections.into_iter().partition(|selection| {
                text_segment_merge && segment_merge_supported(manifest, selection)
            });
        for selection in merged {
            match build_text_segment_merge(store.clone(), paths, base, selection.clone()).await {
                Ok(merged) => built.push(merged),
                Err(error) => {
                    tracing::warn!(
                        index = %selection.captured_state.index_name,
                        %error,
                        "text segment merge failed; rebuilding the base from node documents"
                    );
                    scanned.push(selection);
                }
            }
        }
        scanned
    };

    if !base_selections.is_empty() {
        let mut plan = Vec::new();
        let mut descriptors = Vec::new();
        let mut input_bytes = 0u64;
        for descriptor in manifest
            .ssts
            .iter()
            .filter(|descriptor| descriptor.kind == SstKind::Nodes)
        {
            input_bytes = input_bytes
                .checked_add(descriptor.size_bytes)
                .ok_or_else(|| Error::invariant("Search-LSM compaction input bytes overflow"))?;
            let label_def = if descriptor.scope.is_empty() {
                LabelDef {
                    name: String::new(),
                    properties: Vec::new(),
                }
            } else {
                manifest
                    .schema
                    .label(&descriptor.scope)
                    .cloned()
                    .unwrap_or_else(|| LabelDef {
                        name: descriptor.scope.clone(),
                        properties: Vec::new(),
                    })
            };
            plan.push(SearchNodeSourcePlan {
                min_key: descriptor.min_key,
                max_key: descriptor.max_key,
                size_bytes: descriptor.size_bytes,
                label_def,
                scope: descriptor.scope.clone(),
            });
            descriptors.push(descriptor.clone());
        }
        if plan.is_empty() {
            return Err(Error::invariant(
                "Search-LSM BasePrefix compaction has no Nodes SST inputs",
            ));
        }

        // Durable checkpoints (`crate::search_build`): only a pass that scans
        // exactly one base, whose builder state its document stream (text)
        // or its spool (vector, 3.6 c-t2b) determines.
        #[cfg(any(feature = "vector-index", feature = "text-index"))]
        let checkpoint = match checkpoint
            .filter(|_| base_selections.len() == 1)
            .filter(|request| checkpoint_worthwhile(manifest, &base_selections[0], request))
            .and_then(|request| checkpoint_request_for(paths, &base_selections[0], request))
        {
            Some(request) => {
                open_checkpoint_session(
                    store.clone(),
                    paths,
                    manifest,
                    &base_selections[0],
                    request,
                    progress.clone(),
                )
                .await?
            }
            _ => None,
        };
        #[cfg(not(any(feature = "vector-index", feature = "text-index")))]
        let checkpoint: Option<CheckpointSetup> = {
            let _ = checkpoint;
            None
        };
        let resumed_job = checkpoint
            .as_ref()
            .filter(|setup| setup.session.resumed)
            .and_then(|setup| setup.session.durable_job());
        // Sources a resumed scan already consumed entirely are not fetched.
        let skip = checkpoint
            .as_ref()
            .map(|setup| setup.skipped_sources(&plan))
            .transpose()?
            .unwrap_or_else(|| vec![false; plan.len()]);

        // Producer/consumer pipeline. The merge activates sources in
        // (min_key, ordinal) order, so fetching in that exact order lets the
        // builder receive each body precisely when its heap entry activates.
        // Residency is bounded by activated-unexhausted bodies plus the
        // channel's lookahead — never the corpus.
        let mut fetch_order: Vec<usize> =
            (0..plan.len()).filter(|&ordinal| !skip[ordinal]).collect();
        fetch_order.sort_by_key(|&ordinal| (plan[ordinal].min_key, ordinal));
        let (sender, receiver) =
            tokio::sync::mpsc::channel::<(usize, Bytes)>(SEARCH_BASE_FETCH_LOOKAHEAD);
        let build_manifest = manifest.clone();
        let build_progress = progress
            .clone()
            .ok_or_else(|| Error::invariant("Search-LSM base build is not registered"))?;
        let started = Instant::now();
        tracing::info!(
            input_bytes,
            sources = plan.len(),
            "starting Search-LSM base build; spool scratch scales with input \
             plus the external builders' bounded working sets"
        );
        let builder_handle = crate::background::spawn_blocking(move || {
            build_search_compactions_blocking(
                &build_manifest,
                base_selections,
                plan,
                receiver,
                input_bytes,
                started,
                &build_progress,
                checkpoint,
                skip,
            )
        });
        let fetch_progress = progress.clone();
        // 3.8 W3: up to `base_fetch_concurrency()` bodies are fetched at
        // once (3.7: one after another, a store round trip plus a transfer
        // per Nodes SST on the build's critical path), still delivered in
        // activation order. Bodies are spooled to disk, and the bytes in
        // flight are bounded too, so the scratch stays a constant.
        let producer_result: Result<()> = async {
            let concurrency = base_fetch_concurrency();
            let byte_cap = base_fetch_inflight_bytes();
            let mut pending = fetch_order.into_iter().peekable();
            // Spawned, so the fetches progress while the producer waits for
            // the builder to take the next body; aborted when dropped early.
            let mut in_flight = std::collections::VecDeque::new();
            let mut in_flight_bytes = 0u64;
            loop {
                while let Some(&ordinal) = pending.peek() {
                    let size = descriptors[ordinal].size_bytes;
                    if !in_flight.is_empty()
                        && (in_flight.len() >= concurrency
                            || in_flight_bytes.saturating_add(size) > byte_cap)
                    {
                        break;
                    }
                    pending.next();
                    in_flight_bytes = in_flight_bytes.saturating_add(size);
                    let descriptor = descriptors[ordinal].clone();
                    let (store, paths) = (store.clone(), paths.clone());
                    in_flight.push_back(AbortOnDrop(tokio::spawn(async move {
                        let fetching = Instant::now();
                        let body = super::get_sst_body(store.as_ref(), &paths, &descriptor).await;
                        (ordinal, body, fetching.elapsed())
                    })));
                }
                let Some(mut next) = in_flight.pop_front() else {
                    return Ok(());
                };
                let (ordinal, body, elapsed) = (&mut next.0).await.map_err(|error| {
                    Error::invariant(format!("Search-LSM base fetch task failed: {error}"))
                })?;
                in_flight_bytes = in_flight_bytes.saturating_sub(descriptors[ordinal].size_bytes);
                let body = body?;
                if let Some(progress) = &fetch_progress {
                    progress.add_time("fetch", elapsed);
                }
                if sender.send((ordinal, body)).await.is_err() {
                    // The builder hung up early; its own error surfaces below.
                    return Ok(());
                }
            }
        }
        .await;
        drop(sender);
        let build_result = builder_handle.await.map_err(|error| {
            Error::invariant(format!(
                "Search-LSM base compaction build panicked: {error}"
            ))
        })?;
        // A genuine fetch error outranks the builder's derived channel-closed
        // error; a builder error must not be masked by the send failure it
        // caused.
        let result = producer_result.and(build_result);
        if let (Err(error), Some(job)) = (&result, resumed_job) {
            // A resumed build that fails on its own data (a missing basis body
            // or chunk, a digest or invariant violation) would fail again:
            // drop the job so the next attempt starts fresh. A transient store
            // error or a lost job race keeps it.
            if crate::search_build::resume_failure_is_permanent(error) {
                tracing::warn!(
                    job = %job.job_id(),
                    %error,
                    "resumed search index build failed on its checkpoint; discarding the job"
                );
                crate::search_build::record_resume(
                    job.kind,
                    crate::search_build::ResumeOutcome::Discarded,
                );
                if let Some(progress) = &progress {
                    progress.take_durable_jobs();
                }
                job.discard().await;
            }
        }
        built.extend(result?);
    }

    if let Some(progress) = &progress {
        progress.scan_finished();
        progress.finished();
    }
    drop(base_gate);
    #[cfg(feature = "text-index")]
    drop(reanalysis_active.take());
    for selection in delta_selections {
        built.push(match selection.mode {
            SearchCompactionMode::DeltaRun => {
                build_delta_run_compaction(store.clone(), paths, base, selection).await?
            }
            SearchCompactionMode::BasePrefix => {
                return Err(Error::invariant("BasePrefix routed to the delta runs"))
            }
        });
    }

    let mut prepared = Vec::with_capacity(built.len());
    for built in built {
        let mut upload_ms = 0u64;
        validate_built_compaction(manifest, &built.prepared)?;
        if let Some(file) = built.file {
            let output = built.prepared.output.as_ref().ok_or_else(|| {
                Error::invariant("Search-LSM compaction file has no output descriptor")
            })?;
            let file_len = file.metadata()?.len();
            if file_len != output.descriptor.size_bytes {
                return Err(Error::invariant(
                    "Search-LSM compaction artifact length disagrees with its descriptor",
                ));
            }
            let absolute = descriptor_path(paths, &output.descriptor);
            let uploading = Instant::now();
            crate::spooled_object::put_spooled_object(
                store.clone(),
                &absolute,
                crate::spooled_object::SpooledObject::from_file(file, file_len),
            )
            .await?;
            upload_ms = elapsed_millis(uploading);
        } else if built.prepared.output.is_some() {
            return Err(Error::invariant(
                "Search-LSM compaction output is missing its immutable artifact",
            ));
        }
        tracing::info!(
            index = %built.prepared.selection.captured_state.index_name,
            kind = ?built.prepared.selection.captured_state.kind,
            mode = ?built.prepared.selection.mode,
            input_bytes = built.prepared.metrics.input_bytes,
            output_bytes = built.prepared.metrics.output_bytes,
            input_rows = built.prepared.metrics.input_rows,
            touched_rows = built.prepared.metrics.touched_rows,
            live_rows = built.prepared.metrics.live_rows,
            peak_workspace_bytes = built.prepared.metrics.peak_workspace_bytes,
            peak_resident_input_bytes = built.prepared.metrics.peak_resident_input_bytes,
            scratch_bytes = built.prepared.metrics.scratch_bytes,
            spill_bytes = built.prepared.metrics.spill_bytes,
            prepare_millis = built.prepared.metrics.prepare_millis,
            upload_ms,
            empty = built.prepared.output.is_none(),
            "prepared and uploaded bounded Search-LSM compaction"
        );
        prepared.push(built.prepared);
    }
    Ok((prepared, progress))
}

#[cfg(any(feature = "vector-index", feature = "text-index"))]
async fn build_delta_run_compaction(
    store: Arc<dyn ObjectStore>,
    paths: &NamespacePaths,
    base: &LoadedManifest,
    selection: SearchCompactionSelection,
) -> Result<BuiltSearchCompaction> {
    if selection.mode != SearchCompactionMode::DeltaRun {
        return Err(Error::invariant(
            "DeltaRun builder received a BasePrefix selection",
        ));
    }
    match selection.captured_state.kind {
        SearchLsmKind::Vector => {
            #[cfg(feature = "vector-index")]
            {
                build_vector_delta_run(store, paths, base, selection).await
            }
            #[cfg(not(feature = "vector-index"))]
            {
                let _ = (store, paths, base, selection);
                Err(Error::precondition(
                    "vector DeltaRun compaction requires the vector-index feature",
                ))
            }
        }
        SearchLsmKind::Text => {
            #[cfg(feature = "text-index")]
            {
                if segment_merge_supported(&base.manifest, &selection) {
                    match build_text_segment_merge(store.clone(), paths, base, selection.clone())
                        .await
                    {
                        Ok(built) => return Ok(built),
                        Err(error) => tracing::warn!(
                            index = %selection.captured_state.index_name,
                            %error,
                            "text segment merge failed; rebuilding the run from node documents"
                        ),
                    }
                }
                build_text_delta_run(store, paths, base, selection).await
            }
            #[cfg(not(feature = "text-index"))]
            {
                let _ = (store, paths, base, selection);
                Err(Error::precondition(
                    "text DeltaRun compaction requires the text-index feature",
                ))
            }
        }
    }
}

#[cfg(not(any(feature = "vector-index", feature = "text-index")))]
async fn build_delta_run_compaction(
    _store: Arc<dyn ObjectStore>,
    _paths: &NamespacePaths,
    _base: &LoadedManifest,
    _selection: SearchCompactionSelection,
) -> Result<BuiltSearchCompaction> {
    Err(Error::precondition(
        "physical Search-LSM DeltaRun compaction requires a search-index build feature",
    ))
}

#[cfg(feature = "vector-index")]
fn vector_payload_from_node(
    descriptor: &crate::manifest::VectorIndexDescriptor,
    filters: &[String],
    node: Option<&crate::read::NodeView>,
) -> Option<crate::sst::vector::v6::VectorV6Payload> {
    let node = node?;
    if !node.labels.contains(&descriptor.label) {
        return None;
    }
    let vector = node
        .properties
        .get(&descriptor.property)?
        .embedding_f32(descriptor.dim as usize)?
        .into_owned();
    if vector.len() != descriptor.dim as usize
        || vector.iter().any(|component| !component.is_finite())
    {
        return None;
    }
    Some(crate::sst::vector::v6::VectorV6Payload {
        vector,
        filters: native_filter_payload(&node.properties, filters),
    })
}

#[cfg(feature = "vector-index")]
fn reconcile_vector_payload(
    descriptor: &crate::manifest::VectorIndexDescriptor,
    filters: &[String],
    record: SearchVersionRecord,
    node: Option<&crate::read::NodeView>,
) -> Result<Option<crate::sst::vector::v6::VectorV6Payload>> {
    let payload = vector_payload_from_node(descriptor, filters, node);
    match (record.operation, payload) {
        (SearchVersionOperation::Live { .. }, Some(payload)) => {
            let fingerprint = crate::sst::vector::v6::vector_v6_payload_fingerprint(&payload)?;
            if fingerprint != record.payload_fingerprint {
                return Err(Error::Corrupted {
                    path: "<captured-nodes-snapshot>".into(),
                    detail: format!(
                        "vector payload for NodeId {:02x?} fingerprints to {fingerprint:#x}, \
                         source winner requires {:#x}",
                        record.node_id, record.payload_fingerprint
                    ),
                });
            }
            Ok(Some(payload))
        }
        (SearchVersionOperation::Suppress, None)
            if record.payload_fingerprint
                == crate::sst::search_delta::search_suppress_fingerprint() =>
        {
            Ok(None)
        }
        // Up to 3.4.1 a flush recorded a bare numeric list as no embedding
        // (a suppression); it reads as one now. The delta keeps what it
        // recorded, and the next base build indexes the list.
        (SearchVersionOperation::Suppress, Some(_))
            if record.payload_fingerprint
                == crate::sst::search_delta::search_suppress_fingerprint()
                && node.is_some_and(|node| {
                    matches!(
                        node.properties.get(&descriptor.property),
                        Some(Value::List(_))
                    )
                }) =>
        {
            Ok(None)
        }
        (SearchVersionOperation::Suppress, None) => Err(Error::Corrupted {
            path: "<search-delta-version-tables>".into(),
            detail: format!(
                "suppression for NodeId {:02x?} has a non-canonical fingerprint",
                record.node_id
            ),
        }),
        (SearchVersionOperation::Live { .. }, None)
        | (SearchVersionOperation::Suppress, Some(_)) => Err(Error::Corrupted {
            path: "<captured-nodes-snapshot>".into(),
            detail: format!(
                "vector membership for NodeId {:02x?} disagrees with its source winner",
                record.node_id
            ),
        }),
    }
}

#[cfg(feature = "vector-index")]
/// Scrubs and merges only the selected delta objects. Its sequential work is
/// O(selected-delta bytes); payload hydration is a bounded set of Node point
/// reads and never scans the Nodes corpus.
async fn build_vector_delta_run(
    store: Arc<dyn ObjectStore>,
    paths: &NamespacePaths,
    base: &LoadedManifest,
    selection: SearchCompactionSelection,
) -> Result<BuiltSearchCompaction> {
    const MAX_RECONCILE_BATCH_ROWS: usize = 512;
    let started = Instant::now();

    let manifest = &base.manifest;
    let matches = manifest
        .vector_indexes
        .iter()
        .filter(|descriptor| descriptor.name == selection.captured_state.index_name)
        .collect::<Vec<_>>();
    let [descriptor] = matches.as_slice() else {
        return Err(Error::precondition(
            "vector DeltaRun catalog entry is missing or ambiguous",
        ));
    };
    let descriptor = (*descriptor).clone();
    let filters = crate::search_lsm::vector_native_filter_properties(manifest, &descriptor);
    let selected_segments = &selection.captured_state.segments[selection.selected_segment_start..];
    if selected_segments.len() != selection.selected_descriptors.len() {
        return Err(Error::invariant(
            "vector DeltaRun segment/descriptor cardinality differs",
        ));
    }

    let mut readers = Vec::with_capacity(selected_segments.len());
    let mut input_bytes = 0u64;
    for (segment, source_descriptor) in selected_segments
        .iter()
        .zip(&selection.selected_descriptors)
    {
        if segment.role != SearchSegmentRole::Delta
            || segment.format != SearchSegmentFormat::VectorV6
        {
            return Err(Error::invariant(
                "vector DeltaRun selected a non-VG6 delta source",
            ));
        }
        input_bytes = input_bytes
            .checked_add(source_descriptor.size_bytes)
            .ok_or_else(|| Error::invariant("vector DeltaRun input bytes overflow"))?;
        let source = open_compaction_search_source(store.clone(), paths, source_descriptor).await?;
        let source: Arc<dyn SearchVersionRangeSource> = source;
        let reader = crate::sst::vector::v6::VectorV6Reader::open(
            source,
            source_descriptor.size_bytes,
            &selection.captured_state,
            segment,
            &descriptor,
        )
        .await
        .map_err(|error| Error::Corrupted {
            path: source_descriptor.path.clone(),
            detail: error.to_string(),
        })?;
        reader
            .verify_all()
            .await
            .map_err(|error| Error::Corrupted {
                path: source_descriptor.path.clone(),
                detail: error.to_string(),
            })?;
        readers.push(reader);
    }
    let version_readers = readers
        .iter()
        .map(|reader| reader.version_reader())
        .collect::<Vec<_>>();
    let mut merge = VersionRunMerge::open(version_readers).await?;
    let input_rows = merge.input_rows();
    if input_rows
        != selection
            .selected_descriptors
            .iter()
            .try_fold(0u64, |total, descriptor| {
                total
                    .checked_add(descriptor.row_count)
                    .ok_or_else(|| Error::invariant("vector DeltaRun descriptor rows overflow"))
            })?
    {
        return Err(Error::Corrupted {
            path: "<search-delta-version-tables>".into(),
            detail: "vector source version counts disagree with descriptors".into(),
        });
    }

    let SearchSegmentStats::Vector {
        live_count: SearchStatValue::Delta(authenticated_live_count_delta),
    } = summed_delta_stats(&selection)?
    else {
        return Err(Error::invariant(
            "vector DeltaRun selected invalid signed statistics",
        ));
    };
    let mut config = crate::sst::vector::v6::VectorV6ExternalBuildConfig::from_env(
        crate::sst::vector::v6::VectorV6BuildOptions::default(),
    )?;
    config.memory_budget_bytes = super::per_collector_index_build_memory_bytes(1)?
        .ok_or_else(|| Error::invariant("vector DeltaRun has no build memory share"))?;
    let payload_row_bytes = (descriptor.dim as usize)
        .saturating_mul(std::mem::size_of::<f32>())
        .saturating_add(512)
        .max(1);
    let batch_rows =
        MAX_RECONCILE_BATCH_ROWS.min((config.memory_budget_bytes / 8 / payload_row_bytes).max(1));

    type VectorReconciledBatch = Vec<(
        SearchVersionRecord,
        Option<crate::sst::vector::v6::VectorV6Payload>,
    )>;
    let (sender, mut receiver) = tokio::sync::mpsc::channel::<VectorReconciledBatch>(2);
    let build_state = selection.captured_state.clone();
    let build_descriptor = descriptor.clone();
    let build_context = crate::sst::vector::v6::VectorV6BuildContext {
        sst_id: Uuid::now_v7(),
        event_ranges: selection.selected_event_ranges.clone(),
        complete_filter_properties: filters.clone(),
    };
    let builder_handle = crate::background::spawn_blocking(move || {
        let mut builder = crate::sst::vector::v6::VectorV6ExternalBuilder::with_config_reconciled(
            &build_state,
            &build_descriptor,
            build_context,
            authenticated_live_count_delta,
            config,
        )?;
        while let Some(batch) = receiver.blocking_recv() {
            for (record, payload) in batch {
                builder.push_reconciled(record, payload)?;
            }
        }
        builder.finish()
    });

    let empty_memtable = MemtableSnapshot::empty();
    let snapshot = crate::read::Snapshot::new(base.clone(), &empty_memtable, store, paths.clone());
    let producer_result: Result<()> = async {
        loop {
            let winners = merge.next_batch(batch_rows).await?;
            if winners.is_empty() {
                break;
            }
            let ids = winners
                .iter()
                .map(|record| NodeId::from_uuid(Uuid::from_bytes(record.node_id)))
                .collect::<Vec<_>>();
            let nodes = snapshot.batch_lookup_nodes("", &ids).await?;
            if nodes.len() != winners.len() {
                return Err(Error::invariant(
                    "vector DeltaRun point-read returned the wrong cardinality",
                ));
            }
            let batch = winners
                .into_iter()
                .zip(nodes.iter())
                .map(|(record, node)| {
                    reconcile_vector_payload(&descriptor, &filters, record, node.as_ref())
                        .map(|payload| (record, payload))
                })
                .collect::<Result<Vec<_>>>()?;
            sender.send(batch).await.map_err(|_| {
                Error::precondition("vector DeltaRun builder stopped before consuming all winners")
            })?;
        }
        Ok(())
    }
    .await;
    drop(sender);
    let artifact_result = builder_handle
        .await
        .map_err(|error| Error::invariant(format!("vector DeltaRun builder panicked: {error}")))?;
    producer_result?;
    let artifact = artifact_result?.ok_or_else(|| {
        Error::invariant("non-empty vector DeltaRun source merge produced no output artifact")
    })?;
    let touched_rows = merge.touched_rows();
    if touched_rows == 0 || touched_rows != artifact.output.segment.mutation_count {
        return Err(Error::invariant(
            "vector DeltaRun output count disagrees with reconciled winners",
        ));
    }

    let segment = artifact.output.segment.clone();
    let file_name = format!(
        "{}-{}-{}.vg6",
        segment.sst_id.simple(),
        SstKind::VectorGraph.path_tag(),
        descriptor.name
    );
    let output_descriptor = SstDescriptor {
        id: segment.sst_id,
        kind: SstKind::VectorGraph,
        scope: descriptor.name,
        level: SstLevel(1),
        path: super::relative_sst_path(1, &file_name),
        size_bytes: artifact.len,
        row_count: segment.mutation_count,
        created_at: Utc::now(),
        min_key: artifact.output.version_table.min_node_id,
        max_key: artifact.output.version_table.max_node_id,
        min_lsn: segment.min_lsn,
        max_lsn: segment.max_lsn,
        schema_version_min: 0,
        schema_version_max: 0,
        property_stats: Vec::new(),
        kind_specific: KindSpecificStats::VectorGraph {
            dim: descriptor.dim,
            metric: match descriptor.metric {
                crate::manifest::VectorMetric::Cosine => "cosine",
                crate::manifest::VectorMetric::Dot => "dot",
                crate::manifest::VectorMetric::Euclidean => "euclidean",
            }
            .into(),
            point_count: segment.live_payload_count,
            r: descriptor.r,
            l_build: descriptor.l_build,
            alpha: descriptor.alpha,
            entry_medoid: 0,
        },
        bloom: None,
        unique_property_indices: Vec::new(),
        equality_property_indices: Vec::new(),
        composite_equality_indices: Vec::new(),
        label_index: None,
        node_locator: None,
        per_label_property_stats: Vec::new(),
        property_keys: None,
    };
    let elapsed = elapsed_millis(started);
    let output_bytes = artifact.len;
    let live_rows = segment.live_payload_count;
    let peak_workspace_bytes = artifact.metrics.peak_logical_memory_bytes as u64;
    Ok(BuiltSearchCompaction {
        prepared: PreparedSearchCompaction {
            selection,
            output: Some(PreparedSearchPayload {
                descriptor: output_descriptor,
                segment,
            }),
            empty_proof_digest: None,
            metrics: SearchCompactionBuildMetrics {
                input_bytes,
                output_bytes,
                input_rows,
                touched_rows,
                live_rows,
                peak_workspace_bytes,
                scratch_bytes: output_bytes,
                spill_bytes: output_bytes,
                prepare_millis: elapsed,
                peak_resident_input_bytes: 0,
            },
        },
        file: Some(artifact.file),
    })
}

#[cfg(feature = "text-index")]
fn text_payload_from_node(
    descriptor: &crate::manifest::TextIndexDescriptor,
    filters: &[String],
    node: Option<&crate::read::NodeView>,
) -> Option<crate::sst::text::v4::TextV4Payload> {
    let node = node?;
    if !node.labels.contains(&descriptor.label) {
        return None;
    }
    let parts = descriptor
        .properties
        .iter()
        .filter_map(|property| match node.properties.get(property) {
            Some(Value::Str(value)) => Some(value.as_str()),
            _ => None,
        })
        .collect::<Vec<_>>();
    if parts.is_empty() {
        return None;
    }
    Some(crate::sst::text::v4::TextV4Payload {
        text: parts.join(" "),
        filters: native_filter_payload(&node.properties, filters),
    })
}

#[cfg(feature = "text-index")]
fn reconcile_text_payload(
    descriptor: &crate::manifest::TextIndexDescriptor,
    filters: &[String],
    record: SearchVersionRecord,
    node: Option<&crate::read::NodeView>,
) -> Result<Option<crate::sst::text::v4::TextV4Payload>> {
    let payload = text_payload_from_node(descriptor, filters, node);
    match (record.operation, payload) {
        (SearchVersionOperation::Live { .. }, Some(payload)) => {
            let fingerprint = crate::sst::text::v4::text_v4_payload_fingerprint(
                &payload,
                descriptor.effective_analyzer(),
            )?;
            if fingerprint != record.payload_fingerprint {
                return Err(Error::Corrupted {
                    path: "<captured-nodes-snapshot>".into(),
                    detail: format!(
                        "text payload for NodeId {:02x?} fingerprints to {fingerprint:#x}, \
                         source winner requires {:#x}",
                        record.node_id, record.payload_fingerprint
                    ),
                });
            }
            Ok(Some(payload))
        }
        (SearchVersionOperation::Suppress, None)
            if record.payload_fingerprint
                == crate::sst::search_delta::search_suppress_fingerprint() =>
        {
            Ok(None)
        }
        (SearchVersionOperation::Suppress, None) => Err(Error::Corrupted {
            path: "<search-delta-version-tables>".into(),
            detail: format!(
                "text suppression for NodeId {:02x?} has a non-canonical fingerprint",
                record.node_id
            ),
        }),
        (SearchVersionOperation::Live { .. }, None)
        | (SearchVersionOperation::Suppress, Some(_)) => Err(Error::Corrupted {
            path: "<captured-nodes-snapshot>".into(),
            detail: format!(
                "text membership for NodeId {:02x?} disagrees with its source winner",
                record.node_id
            ),
        }),
    }
}

#[cfg(feature = "text-index")]
enum TextDeltaBuilderMessage {
    Winners(
        Vec<(
            SearchVersionRecord,
            Option<crate::sst::text::v4::TextV4Payload>,
        )>,
    ),
    Terms(Vec<crate::sst::text::v4::TextV4TermDelta>),
}

#[cfg(feature = "text-index")]
/// Scrubs and merges only selected FT4 delta bytes, point-reading just the
/// touched Nodes. Both version and vocabulary merges retain one block per run.
async fn build_text_delta_run(
    store: Arc<dyn ObjectStore>,
    paths: &NamespacePaths,
    base: &LoadedManifest,
    selection: SearchCompactionSelection,
) -> Result<BuiltSearchCompaction> {
    const MAX_RECONCILE_BATCH_ROWS: usize = 512;
    const MAX_TERM_BATCH: usize = 512;
    const ESTIMATED_TEXT_ROW_BYTES: usize = 64 * 1024;
    let started = Instant::now();

    let manifest = &base.manifest;
    let matches = manifest
        .text_indexes
        .iter()
        .filter(|descriptor| descriptor.name == selection.captured_state.index_name)
        .collect::<Vec<_>>();
    let [descriptor] = matches.as_slice() else {
        return Err(Error::precondition(
            "text DeltaRun catalog entry is missing or ambiguous",
        ));
    };
    let descriptor = (*descriptor).clone();
    let filters = crate::search_lsm::text_native_filter_properties(manifest, &descriptor);
    let selected_segments = &selection.captured_state.segments[selection.selected_segment_start..];
    if selected_segments.len() != selection.selected_descriptors.len() {
        return Err(Error::invariant(
            "text DeltaRun segment/descriptor cardinality differs",
        ));
    }

    let mut readers = Vec::with_capacity(selected_segments.len());
    let mut input_bytes = 0u64;
    for (segment, source_descriptor) in selected_segments
        .iter()
        .zip(&selection.selected_descriptors)
    {
        if segment.role != SearchSegmentRole::Delta || segment.format != SearchSegmentFormat::TextV4
        {
            return Err(Error::invariant(
                "text DeltaRun selected a non-FT4 delta source",
            ));
        }
        input_bytes = input_bytes
            .checked_add(source_descriptor.size_bytes)
            .ok_or_else(|| Error::invariant("text DeltaRun input bytes overflow"))?;
        let source = open_compaction_search_source(store.clone(), paths, source_descriptor).await?;
        let source: Arc<dyn SearchVersionRangeSource> = source;
        let reader = crate::sst::text::v4::TextV4Reader::open(
            source,
            source_descriptor.size_bytes,
            &selection.captured_state,
            segment,
        )
        .await
        .map_err(|error| Error::Corrupted {
            path: source_descriptor.path.clone(),
            detail: error.to_string(),
        })?;
        reader
            .verify_all()
            .await
            .map_err(|error| Error::Corrupted {
                path: source_descriptor.path.clone(),
                detail: error.to_string(),
            })?;
        readers.push(reader);
    }
    let version_readers = readers
        .iter()
        .map(|reader| reader.version_reader())
        .collect::<Vec<_>>();
    let mut version_merge = VersionRunMerge::open(version_readers).await?;
    let mut term_merge = TermDeltaRunMerge::open(readers.iter().collect::<Vec<_>>()).await?;
    let input_rows = version_merge.input_rows();
    if input_rows
        != selection
            .selected_descriptors
            .iter()
            .try_fold(0u64, |total, descriptor| {
                total
                    .checked_add(descriptor.row_count)
                    .ok_or_else(|| Error::invariant("text DeltaRun descriptor rows overflow"))
            })?
    {
        return Err(Error::Corrupted {
            path: "<search-delta-version-tables>".into(),
            detail: "text source version counts disagree with descriptors".into(),
        });
    }

    let SearchSegmentStats::Text {
        doc_count: SearchStatValue::Delta(doc_count_delta),
        total_len: SearchStatValue::Delta(total_len_delta),
        term_df_violation_count: 0,
    } = summed_delta_stats(&selection)?
    else {
        return Err(Error::invariant(
            "text DeltaRun selected invalid signed statistics",
        ));
    };
    let stats = crate::sst::text::v4::ReconciledTextDeltaStats {
        doc_count_delta,
        total_len_delta,
    };
    let mut config = crate::sst::text::v4::TextV4ExternalBuildConfig::from_env(
        crate::sst::text::v4::TextV4BuildOptions::default(),
    )?;
    config.memory_budget_bytes = super::per_collector_index_build_memory_bytes(1)?
        .ok_or_else(|| Error::invariant("text DeltaRun has no build memory share"))?;
    let batch_rows = MAX_RECONCILE_BATCH_ROWS
        .min((config.memory_budget_bytes / 8 / ESTIMATED_TEXT_ROW_BYTES).max(1));
    let (sender, mut receiver) = tokio::sync::mpsc::channel::<TextDeltaBuilderMessage>(2);
    let build_state = selection.captured_state.clone();
    let build_context = crate::sst::text::v4::TextV4BuildContext {
        analyzer: descriptor.effective_analyzer(),
        sst_id: Uuid::now_v7(),
        event_ranges: selection.selected_event_ranges.clone(),
        complete_filter_properties: filters.clone(),
    };
    let builder_handle = crate::background::spawn_blocking(move || {
        let mut builder = crate::sst::text::v4::TextV4ExternalBuilder::with_config_reconciled(
            &build_state,
            build_context,
            config,
            stats,
        )?;
        while let Some(message) = receiver.blocking_recv() {
            match message {
                TextDeltaBuilderMessage::Winners(batch) => {
                    for (record, payload) in batch {
                        builder.push_reconciled(record, payload)?;
                    }
                }
                TextDeltaBuilderMessage::Terms(batch) => {
                    for term in batch {
                        builder.push_term_delta(term.term, term.delta_df)?;
                    }
                }
            }
        }
        builder.finish()
    });

    let empty_memtable = MemtableSnapshot::empty();
    let snapshot = crate::read::Snapshot::new(base.clone(), &empty_memtable, store, paths.clone());
    let mut live_total_len = 0u64;
    let producer_result: Result<()> = async {
        loop {
            let winners = version_merge.next_batch(batch_rows).await?;
            if winners.is_empty() {
                break;
            }
            let ids = winners
                .iter()
                .map(|record| NodeId::from_uuid(Uuid::from_bytes(record.node_id)))
                .collect::<Vec<_>>();
            let nodes = snapshot.batch_lookup_nodes("", &ids).await?;
            if nodes.len() != winners.len() {
                return Err(Error::invariant(
                    "text DeltaRun point-read returned the wrong cardinality",
                ));
            }
            let batch = winners
                .into_iter()
                .zip(nodes.iter())
                .map(|(record, node)| {
                    let payload =
                        reconcile_text_payload(&descriptor, &filters, record, node.as_ref())?;
                    if let Some(payload) = &payload {
                        live_total_len = live_total_len
                            .checked_add(crate::text::visit_tokens_with(
                                descriptor.effective_analyzer(),
                                &payload.text,
                                |_| {},
                            ) as u64)
                            .ok_or_else(|| {
                                Error::invariant("text DeltaRun live token count overflows")
                            })?;
                    }
                    Ok((record, payload))
                })
                .collect::<Result<Vec<_>>>()?;
            sender
                .send(TextDeltaBuilderMessage::Winners(batch))
                .await
                .map_err(|_| {
                    Error::precondition(
                        "text DeltaRun builder stopped before consuming all winners",
                    )
                })?;
        }
        loop {
            let terms = term_merge.next_batch(MAX_TERM_BATCH).await?;
            if terms.is_empty() {
                break;
            }
            sender
                .send(TextDeltaBuilderMessage::Terms(terms))
                .await
                .map_err(|_| {
                    Error::precondition(
                        "text DeltaRun builder stopped before consuming all term statistics",
                    )
                })?;
        }
        Ok(())
    }
    .await;
    drop(sender);
    let artifact_result = builder_handle
        .await
        .map_err(|error| Error::invariant(format!("text DeltaRun builder panicked: {error}")))?;
    producer_result?;
    let artifact = artifact_result?.ok_or_else(|| {
        Error::invariant("non-empty text DeltaRun source merge produced no output artifact")
    })?;
    let touched_rows = version_merge.touched_rows();
    if touched_rows == 0 || touched_rows != artifact.output.segment.mutation_count {
        return Err(Error::invariant(
            "text DeltaRun output count disagrees with reconciled winners",
        ));
    }

    let segment = artifact.output.segment.clone();
    let file_name = format!(
        "{}-{}-{}.ft4",
        segment.sst_id.simple(),
        SstKind::TextIndex.path_tag(),
        descriptor.name
    );
    let output_descriptor = SstDescriptor {
        id: segment.sst_id,
        kind: SstKind::TextIndex,
        scope: descriptor.name,
        level: SstLevel(1),
        path: super::relative_sst_path(1, &file_name),
        size_bytes: artifact.len,
        row_count: segment.mutation_count,
        created_at: Utc::now(),
        min_key: artifact.output.version_table.min_node_id,
        max_key: artifact.output.version_table.max_node_id,
        min_lsn: segment.min_lsn,
        max_lsn: segment.max_lsn,
        schema_version_min: 0,
        schema_version_max: 0,
        property_stats: Vec::new(),
        kind_specific: KindSpecificStats::TextIndex {
            doc_count: segment.live_payload_count,
            term_count: 0,
            total_len: live_total_len,
        },
        bloom: None,
        unique_property_indices: Vec::new(),
        equality_property_indices: Vec::new(),
        composite_equality_indices: Vec::new(),
        label_index: None,
        node_locator: None,
        per_label_property_stats: Vec::new(),
        property_keys: None,
    };
    let output_bytes = artifact.len;
    let scratch_bytes = artifact
        .metrics
        .spool_bytes_written
        .saturating_add(artifact.metrics.filter_spool_bytes);
    let live_rows = segment.live_payload_count;
    Ok(BuiltSearchCompaction {
        prepared: PreparedSearchCompaction {
            selection,
            output: Some(PreparedSearchPayload {
                descriptor: output_descriptor,
                segment,
            }),
            empty_proof_digest: None,
            metrics: SearchCompactionBuildMetrics {
                input_bytes,
                output_bytes,
                input_rows,
                touched_rows,
                live_rows,
                peak_workspace_bytes: artifact.metrics.peak_logical_memory_bytes as u64,
                scratch_bytes,
                spill_bytes: scratch_bytes,
                prepare_millis: elapsed_millis(started),
                peak_resident_input_bytes: 0,
            },
        },
        file: Some(artifact.file),
    })
}

pub(super) fn descriptor_path(paths: &NamespacePaths, descriptor: &SstDescriptor) -> Path {
    Path::from(format!(
        "{}/{}",
        paths.namespace_prefix().as_ref(),
        descriptor.path
    ))
}

fn validate_built_compaction(
    manifest: &Manifest,
    prepared: &PreparedSearchCompaction,
) -> Result<()> {
    verify_output(prepared)?;
    let rebased =
        rebase_prepared_search_compaction(manifest, prepared, &prepared.selection.captured_state)?;
    let selected = prepared.selection.selected_ids().collect::<HashSet<_>>();
    let mut projected = manifest.clone();
    projected
        .ssts
        .retain(|descriptor| !selected.contains(&descriptor.id));
    if let Some(output) = &prepared.output {
        projected.ssts.push(output.descriptor.clone());
    }
    let mut rebased = rebased;
    if prepared.selection.captured_state.status == SearchLsmStatus::Building
        && prepared.selection.mode == SearchCompactionMode::BasePrefix
    {
        let retired = complete_building_activation(
            &mut rebased,
            prepared.selection.captured_state.next_event_seq,
            prepared.empty_proof_digest,
            &projected.ssts,
        )?;
        projected
            .ssts
            .retain(|descriptor| !retired.contains(&descriptor.id));
    }
    let position = projected
        .search_lsm
        .iter()
        .position(|state| state.kind == rebased.kind && state.index_name == rebased.index_name)
        .ok_or_else(|| Error::invariant("prepared Search-LSM generation disappeared"))?;
    projected.search_lsm[position] = rebased;
    validate_search_lsm(&projected).map_err(|error| {
        Error::invariant(format!(
            "prepared physical Search-LSM output failed projected validation: {error}"
        ))
    })
}

fn winner_hasher(selection: &SearchCompactionSelection) -> Xxh3 {
    let mut digest = Xxh3::new();
    digest.update(b"NamiDB/SearchLsmBaseWinner/v1");
    digest.update(&[match selection.captured_state.kind {
        SearchLsmKind::Vector => 0,
        SearchLsmKind::Text => 1,
    }]);
    digest.update(selection.captured_state.generation_id.as_bytes());
    digest.update(selection.captured_state.index_name.as_bytes());
    digest.update(selection.captured_state.catalog_signature.as_bytes());
    digest.update(&selection.captured_coverage_digest.to_le_bytes());
    for range in &selection.selected_event_ranges {
        digest.update(&range.start.to_le_bytes());
        digest.update(&range.end.to_le_bytes());
    }
    digest
}

/// The winner digest a build continues with after a checkpoint whose
/// digest was `prefix` (the digest is chained at every checkpoint, so a
/// resumed build and the uninterrupted one agree).
fn chained_winner_hasher(selection: &SearchCompactionSelection, prefix: u64) -> Xxh3 {
    let mut digest = winner_hasher(selection);
    digest.update(b"NamiDB/SearchLsmBaseWinner/chain");
    digest.update(&prefix.to_le_bytes());
    digest
}

fn update_winner_digest(
    digest: &mut Xxh3,
    node_id: [u8; 16],
    lsn: u64,
    live: bool,
    payload_fingerprint: Option<u64>,
) {
    digest.update(&node_id);
    digest.update(&lsn.to_le_bytes());
    digest.update(&[u8::from(live)]);
    match payload_fingerprint {
        Some(fingerprint) => {
            digest.update(&[1]);
            digest.update(&fingerprint.to_le_bytes());
        }
        None => digest.update(&[0]),
    }
}

fn carries_label(
    label_id: Option<u32>,
    label: &str,
    record: &crate::flush::NodeWriteRecord,
    bucket_scope: &str,
) -> bool {
    carries_label_ids(label_id, label, &record.labels, bucket_scope)
}

/// [`carries_label`] on a row's raw `LabelId`s, before its record is decoded.
fn carries_label_ids(
    label_id: Option<u32>,
    label: &str,
    labels: &[u32],
    bucket_scope: &str,
) -> bool {
    match label_id {
        Some(label_id) => {
            labels.contains(&label_id) || (labels.is_empty() && bucket_scope == label)
        }
        None => labels.is_empty() && bucket_scope == label,
    }
}

/// The 3.7 base scan, kept for the parity tests of the 3.8 one: decode and
/// re-encode every winner, then tokenize each member three times.
#[cfg(all(test, feature = "text-index"))]
fn observe_winner_reference(
    source: &mut SearchNodeCursor,
    works: &mut [SearchBuildWork],
) -> Result<()> {
    let (row, record) = source.cursor.materialize_current(&source.label_def)?;
    let record = if matches!(row.op, crate::memtable::MemOp::Tombstone) {
        None
    } else {
        record.as_ref()
    };
    for work in works.iter_mut() {
        match work {
            SearchBuildWork::Text(text) => {
                text.observe_reference(row.id, row.lsn, record, &source.scope)?
            }
            #[allow(unreachable_patterns)]
            other => other.observe(row.id, row.lsn, record, &source.scope)?,
        }
    }
    Ok(())
}

/// Observe the winning version of one node id in every base being built
/// (3.8 W3): a tombstone or a row no build indexes (another label) feeds
/// only the winner digests, exactly as [`SearchBuildWork::observe`] would,
/// without decoding its properties. Only member rows are decoded, and
/// without the payload re-encode a merge output needs.
#[cfg(any(feature = "vector-index", feature = "text-index"))]
fn observe_winner(
    source: &SearchNodeCursor,
    node_id: [u8; 16],
    lsn: u64,
    works: &mut [SearchBuildWork],
) -> Result<()> {
    if source.cursor.current_is_tombstone()? {
        for work in works.iter_mut() {
            work.observe(node_id, lsn, None, &source.scope)?;
        }
        return Ok(());
    }
    let labels = source.cursor.current_labels()?;
    if !works
        .iter()
        .any(|work| work.is_member(&labels, &source.scope))
    {
        for work in works.iter_mut() {
            work.observe_non_member(node_id, lsn);
        }
        return Ok(());
    }
    let record = source.cursor.current_record(&source.label_def)?;
    for work in works.iter_mut() {
        work.observe(node_id, lsn, record.as_ref(), &source.scope)?;
    }
    Ok(())
}

fn native_filter_payload<P: namidb_core::prop_map::PropLookup<Value> + ?Sized>(
    properties: &P,
    filters: &[String],
) -> BTreeMap<String, SearchFilterValue> {
    filters
        .iter()
        .filter_map(|property| {
            properties
                .lookup(property)
                .and_then(SearchFilterValue::from_value)
                .map(|value| (property.clone(), value))
        })
        .collect()
}

#[cfg(any(feature = "vector-index", feature = "text-index"))]
#[allow(clippy::large_enum_variant)] // one instance per index, never collected
enum SearchBuildWork {
    #[cfg(feature = "vector-index")]
    Vector(VectorBaseWork),
    #[cfg(feature = "text-index")]
    Text(TextBaseWork),
}

#[cfg(any(feature = "vector-index", feature = "text-index"))]
impl SearchBuildWork {
    fn observe(
        &mut self,
        node_id: [u8; 16],
        lsn: u64,
        record: Option<&crate::flush::NodeWriteRecord>,
        bucket_scope: &str,
    ) -> Result<()> {
        match self {
            #[cfg(feature = "vector-index")]
            Self::Vector(work) => work.observe(node_id, lsn, record, bucket_scope),
            #[cfg(feature = "text-index")]
            Self::Text(work) => work.observe(node_id, lsn, record, bucket_scope),
        }
    }

    /// Whether a live row with these raw labels is a member of this base's
    /// label (the test [`Self::observe`] applies to the decoded record).
    fn is_member(&self, labels: &[u32], bucket_scope: &str) -> bool {
        match self {
            #[cfg(feature = "vector-index")]
            Self::Vector(work) => {
                carries_label_ids(work.label_id, &work.descriptor.label, labels, bucket_scope)
            }
            #[cfg(feature = "text-index")]
            Self::Text(work) => {
                carries_label_ids(work.label_id, &work.descriptor.label, labels, bucket_scope)
            }
        }
    }

    /// [`Self::observe`] of a live row that is not a member: the winner
    /// digest records a live id without a payload.
    fn observe_non_member(&mut self, node_id: [u8; 16], lsn: u64) {
        let digest = match self {
            #[cfg(feature = "vector-index")]
            Self::Vector(work) => &mut work.digest,
            #[cfg(feature = "text-index")]
            Self::Text(work) => &mut work.digest,
        };
        update_winner_digest(digest, node_id, lsn, true, None);
    }

    fn finish(self, input_bytes: u64, started: Instant) -> Result<Option<BuiltSearchCompaction>> {
        match self {
            #[cfg(feature = "vector-index")]
            Self::Vector(work) => work.finish(input_bytes, started),
            #[cfg(feature = "text-index")]
            Self::Text(work) => work.finish(input_bytes, started),
        }
    }

    /// Builder bytes a checkpoint of `session` would make durable.
    fn pending_checkpoint_bytes(&self, session: &crate::search_build::CheckpointSession) -> u64 {
        match self {
            #[cfg(feature = "vector-index")]
            Self::Vector(work) => work
                .builder
                .spool_len()
                .saturating_sub(session.state.docs_len),
            #[cfg(feature = "text-index")]
            Self::Text(work) => {
                let _ = session;
                work.builder.pending_run_bytes()
            }
        }
    }

    fn checkpoint(
        &mut self,
        session: &mut crate::search_build::CheckpointSession,
        resume_after: Option<[u8; 16]>,
        rows_scanned: u64,
        scan_complete: bool,
    ) -> Result<()> {
        match self {
            #[cfg(feature = "vector-index")]
            Self::Vector(work) => {
                work.checkpoint(session, resume_after, rows_scanned, scan_complete)
            }
            #[cfg(feature = "text-index")]
            Self::Text(work) => work.checkpoint(session, resume_after, rows_scanned, scan_complete),
        }
    }
}

#[cfg(feature = "vector-index")]
struct VectorBaseWork {
    selection: SearchCompactionSelection,
    descriptor: crate::manifest::VectorIndexDescriptor,
    label_id: Option<u32>,
    filters: Vec<String>,
    builder: crate::sst::vector::v5::external::VectorV5ExternalCollector,
    digest: Xxh3,
}

#[cfg(feature = "vector-index")]
impl VectorBaseWork {
    fn observe(
        &mut self,
        node_id: [u8; 16],
        lsn: u64,
        record: Option<&crate::flush::NodeWriteRecord>,
        bucket_scope: &str,
    ) -> Result<()> {
        let Some(record) = record else {
            update_winner_digest(&mut self.digest, node_id, lsn, false, None);
            return Ok(());
        };
        let member = carries_label(self.label_id, &self.descriptor.label, record, bucket_scope);
        let Some(value) = member
            .then(|| record.properties.get(&self.descriptor.property))
            .flatten()
        else {
            update_winner_digest(&mut self.digest, node_id, lsn, true, None);
            return Ok(());
        };
        let Some(vector) = value.embedding_f32(self.descriptor.dim as usize) else {
            update_winner_digest(&mut self.digest, node_id, lsn, true, None);
            return Ok(());
        };
        let vector: &[f32] = &vector;
        if vector.len() != self.descriptor.dim as usize
            || vector.iter().any(|component| !component.is_finite())
        {
            update_winner_digest(&mut self.digest, node_id, lsn, true, None);
            return Ok(());
        }
        // The V5 builder skips zero-norm rows under Cosine because they are not
        // cosine-rankable, so pushing one here would make `input_rows` exceed
        // the indexed `point_count` and trip the count check in `finish`. The
        // node carries the label but contributes no indexable payload, which is
        // exactly the `(member, None)` winner shape used above.
        if self.descriptor.metric == crate::manifest::VectorMetric::Cosine
            && vector.iter().all(|component| *component == 0.0)
        {
            update_winner_digest(&mut self.digest, node_id, lsn, true, None);
            return Ok(());
        }
        let fingerprint_filters = native_filter_payload(&record.properties, &self.filters);
        let fingerprint = crate::sst::vector::v6::vector_v6_payload_fingerprint(
            &crate::sst::vector::v6::VectorV6Payload {
                vector: vector.to_vec(),
                filters: fingerprint_filters,
            },
        )?;
        update_winner_digest(&mut self.digest, node_id, lsn, true, Some(fingerprint));
        // Include every canonical key with Null for absence. This makes the
        // V5 footer advertise the complete filter schema even when a property
        // is absent from every row in one physical page.
        let filters = self
            .filters
            .iter()
            .map(|property| {
                (
                    property.clone(),
                    record
                        .properties
                        .get(property)
                        .cloned()
                        .unwrap_or(Value::Null),
                )
            })
            .collect::<BTreeMap<_, _>>();
        self.builder.push(node_id, vector, &filters)
    }

    /// Make everything observed so far durable (3.6 c-t2b, see
    /// [`crate::search_build`]): upload the spool bytes appended since the
    /// previous checkpoint as one slice and write the next checkpoint with
    /// the collector's counters. A failed upload or write only skips this
    /// checkpoint; a lost job race aborts the build.
    fn checkpoint(
        &mut self,
        session: &mut crate::search_build::CheckpointSession,
        resume_after: Option<[u8; 16]>,
        rows_scanned: u64,
        scan_complete: bool,
    ) -> Result<()> {
        use crate::search_build::{node_hex, record_checkpoint, VectorBuilderCounters};
        let kind = session.kind();
        let index = self.descriptor.name.clone();
        let job = session.state.job_id.clone();
        let skipped = move |what: &str, error: &Error| {
            tracing::warn!(
                index = %index,
                job = %job,
                %error,
                "search index build checkpoint skipped: {what}"
            );
            record_checkpoint(kind, false, 0);
        };
        if let Err(error) = session.ensure_lease() {
            skipped("basis lease", &error);
            return Ok(());
        }
        let previous = session.state.docs_len;
        let spool_len = self.builder.spool_len();
        let mut docs = session.state.docs.clone();
        if spool_len > previous {
            let (file, len, xxh3) = self.builder.copy_spool_tail(previous)?;
            match session.upload_file(file, len, xxh3, "spool") {
                Ok(chunk) => docs.push(chunk),
                Err(error) => {
                    skipped("spool upload", &error);
                    return Ok(());
                }
            }
        }
        let state = self.builder.spool_state();
        if state.spool_len != spool_len {
            return Err(Error::invariant(
                "vector base spool grew while it was checkpointed",
            ));
        }
        let prefix = self.digest.digest();
        let mut next = session.state.clone();
        next.resume_after = resume_after.map(node_hex);
        next.rows_scanned = rows_scanned;
        next.scan_complete = scan_complete;
        next.live_rows = state.input_rows;
        next.live_total_len = 0;
        next.winner_digest_prefix = prefix;
        next.vector = Some(VectorBuilderCounters {
            dim: state
                .dim
                .map(|dim| {
                    u32::try_from(dim)
                        .map_err(|_| Error::invariant("vector base dimension exceeds u32"))
                })
                .transpose()?,
            input_rows: state.input_rows,
            last_node_id: state.last_id.map(node_hex),
            filter_properties: state.filter_properties,
            max_record_wire_bytes: state.max_record_wire_bytes as u64,
            peak_logical_memory_bytes: state.peak_logical_memory_bytes as u64,
        });
        next.runs = Vec::new();
        next.docs = docs;
        next.docs_len = spool_len;
        match session.commit(next) {
            Ok(()) => {
                self.digest = chained_winner_hasher(&self.selection, prefix);
                tracing::info!(
                    index = %self.descriptor.name,
                    job = %session.state.job_id,
                    seq = session.state.seq,
                    rows_scanned,
                    live_rows = state.input_rows,
                    spool_bytes = spool_len,
                    scan_complete,
                    "search index build checkpoint written"
                );
                Ok(())
            }
            Err(error @ Error::Precondition(_)) => Err(error),
            Err(error) => {
                skipped("checkpoint write", &error);
                Ok(())
            }
        }
    }

    fn finish(self, input_bytes: u64, started: Instant) -> Result<Option<BuiltSearchCompaction>> {
        let Self {
            selection,
            descriptor,
            filters,
            builder,
            digest,
            ..
        } = self;
        let input_rows = builder.input_rows();
        let artifact = builder.finish(&descriptor, super::vector_v5_build_options())?;
        finish_vector_base(
            selection,
            descriptor,
            filters,
            artifact,
            VectorBaseCounts {
                input_bytes,
                input_rows,
                touched_rows: input_rows,
                live_rows: input_rows,
                empty_proof_digest: digest.digest().max(1),
                merge_workspace_bytes: 0,
            },
            started,
        )
    }
}

/// Winner-stream counters of one vector base build, node scan or segment
/// merge.
#[cfg(feature = "vector-index")]
struct VectorBaseCounts {
    input_bytes: u64,
    input_rows: u64,
    touched_rows: u64,
    /// Live winners pushed into the V5 collector.
    live_rows: u64,
    /// Non-zero digest binding the winners, used when none is live.
    empty_proof_digest: u64,
    /// Merge-side workspace held before the collector's own build.
    merge_workspace_bytes: u64,
}

/// Turn a finished V5 collector into the prepared base (or empty proof).
#[cfg(feature = "vector-index")]
fn finish_vector_base(
    selection: SearchCompactionSelection,
    descriptor: crate::manifest::VectorIndexDescriptor,
    filters: Vec<String>,
    artifact: Option<crate::sst::vector::v5::external::VectorV5ExternalArtifact>,
    counts: VectorBaseCounts,
    started: Instant,
) -> Result<Option<BuiltSearchCompaction>> {
    let elapsed = elapsed_millis(started);
    let Some(artifact) = artifact else {
        if counts.live_rows != 0 {
            tracing::warn!(
                index = %descriptor.name,
                kind = "vector",
                live_rows = counts.live_rows,
                prepare_millis = elapsed,
                abort_reason = "vector_v5_requires_at_least_two_points",
                "abandoning physical Search-LSM compaction without changing its generation"
            );
            return Ok(None);
        }
        return Ok(Some(BuiltSearchCompaction {
            prepared: PreparedSearchCompaction {
                selection,
                output: None,
                empty_proof_digest: Some(counts.empty_proof_digest.max(1)),
                metrics: SearchCompactionBuildMetrics {
                    input_bytes: counts.input_bytes,
                    input_rows: counts.input_rows,
                    touched_rows: counts.touched_rows,
                    prepare_millis: elapsed,
                    ..Default::default()
                },
            },
            file: None,
        }));
    };
    let input_rows = counts.live_rows;
    let crate::sst::vector::v5::external::VectorV5ExternalArtifact {
        file,
        len,
        stats,
        metrics,
    } = artifact;
    if stats.point_count != input_rows || metrics.input_rows != input_rows {
        return Err(Error::invariant(
            "V5 Search-LSM base counts disagree with its winner stream",
        ));
    }
    let id = Uuid::now_v7();
    let file_name = format!(
        "{}-{}-{}.vg",
        id.simple(),
        SstKind::VectorGraph.path_tag(),
        descriptor.name
    );
    let corpus_max_lsn = selection
        .captured_state
        .coverage
        .iter()
        .map(|coverage| coverage.node_sst_max_lsn)
        .max()
        .unwrap_or(0);
    let output_descriptor = SstDescriptor {
        id,
        kind: SstKind::VectorGraph,
        scope: descriptor.name.clone(),
        level: SstLevel(1),
        path: super::relative_sst_path(1, &file_name),
        size_bytes: len,
        row_count: stats.point_count,
        created_at: Utc::now(),
        min_key: stats.min_node_id,
        max_key: stats.max_node_id,
        min_lsn: 0,
        max_lsn: corpus_max_lsn,
        schema_version_min: 0,
        schema_version_max: 0,
        property_stats: Vec::new(),
        kind_specific: KindSpecificStats::VectorGraph {
            dim: stats.dim,
            metric: stats.metric,
            point_count: stats.point_count,
            r: stats.r,
            l_build: stats.l_build,
            alpha: stats.alpha,
            entry_medoid: stats.entry_medoid,
        },
        bloom: None,
        unique_property_indices: Vec::new(),
        equality_property_indices: Vec::new(),
        composite_equality_indices: Vec::new(),
        label_index: None,
        node_locator: None,
        per_label_property_stats: Vec::new(),
        property_keys: None,
    };
    let segment = SearchSegmentRef {
        sst_id: id,
        role: SearchSegmentRole::Base,
        format: SearchSegmentFormat::VectorV5Base,
        payload: SearchSegmentPayload::Complete,
        event_ranges: selection.selected_event_ranges.clone(),
        min_lsn: output_descriptor.min_lsn,
        max_lsn: output_descriptor.max_lsn,
        mutation_count: stats.point_count,
        live_payload_count: stats.point_count,
        suppress_count: 0,
        content_xxh3: legacy_base_content_fingerprint(
            &output_descriptor,
            SearchSegmentFormat::VectorV5Base,
            &filters,
        ),
        complete_filter_properties: filters,
        stats: SearchSegmentStats::Vector {
            live_count: SearchStatValue::Absolute(stats.point_count),
        },
        equal_lsn_conflict_count: 0,
    };
    Ok(Some(BuiltSearchCompaction {
        prepared: PreparedSearchCompaction {
            selection,
            output: Some(PreparedSearchPayload {
                descriptor: output_descriptor,
                segment,
            }),
            empty_proof_digest: None,
            metrics: SearchCompactionBuildMetrics {
                input_bytes: counts.input_bytes,
                output_bytes: len,
                input_rows: counts.input_rows,
                touched_rows: counts.touched_rows,
                live_rows: input_rows,
                peak_workspace_bytes: (metrics.peak_logical_memory_bytes as u64)
                    .max(counts.merge_workspace_bytes),
                scratch_bytes: metrics.scratch_bytes_written,
                spill_bytes: metrics.scratch_bytes_written,
                prepare_millis: elapsed,
                // A node scan stamps its Nodes residency centrally once the
                // whole merge's peak is known; a segment merge reads none.
                peak_resident_input_bytes: 0,
            },
        },
        file: Some(file),
    }))
}

/// A base build's checkpoint session and, when it resumes a job, what its
/// builder restarts from.
struct CheckpointSetup {
    session: crate::search_build::CheckpointSession,
    #[cfg(feature = "text-index")]
    resume: Option<TextResume>,
    /// 3.6 c-t2b: the restored spool of a resumed vector base build.
    #[cfg(feature = "vector-index")]
    vector_resume: Option<VectorResume>,
    memory_budget_bytes: usize,
}

/// The durable part of a resumed vector base build: its collector spool,
/// downloaded from the checkpoint's slices and digest-verified.
#[cfg(feature = "vector-index")]
struct VectorResume {
    spool: tempfile::NamedTempFile,
}

/// What a verified durable job restores, by kind.
#[cfg(any(feature = "vector-index", feature = "text-index"))]
enum DurableResume {
    #[cfg(feature = "text-index")]
    Text(TextResume),
    #[cfg(feature = "vector-index")]
    Vector(VectorResume),
}

/// The durable part of a resumed full-text base build: its document stream
/// (downloaded and verified) and its runs (read back remotely).
#[cfg(feature = "text-index")]
struct TextResume {
    documents: std::fs::File,
    runs: Vec<(crate::sst::text::run_merge::RemoteRun, u64)>,
}

impl CheckpointSetup {
    /// Planned Nodes SSTs a resumed scan never needs: every key at or below
    /// the checkpoint's last observed node id (all of them once the scan
    /// completed).
    fn skipped_sources(&self, plan: &[SearchNodeSourcePlan]) -> Result<Vec<bool>> {
        if !self.session.resumed {
            return Ok(vec![false; plan.len()]);
        }
        if self.session.state.scan_complete {
            return Ok(vec![true; plan.len()]);
        }
        let after = self.session.state.resume_after_id()?;
        Ok(plan
            .iter()
            .map(|entry| after.is_some_and(|after| entry.max_key <= after))
            .collect())
    }
}

/// Whether a durable job is the build `template` describes (same index,
/// generation, signatures, basis and selection).
#[cfg(any(feature = "vector-index", feature = "text-index"))]
fn same_build(
    template: &crate::search_build::BuildCheckpoint,
    durable: &crate::search_build::BuildCheckpoint,
) -> bool {
    template.job_id == durable.job_id
        && template.kind == durable.kind
        && template.index == durable.index
        && template.generation_id == durable.generation_id
        && template.source_signature == durable.source_signature
        && template.build_signature == durable.build_signature
        && template.status == durable.status
        && template.basis_version == durable.basis_version
        && template.basis_segment_ids == durable.basis_segment_ids
        && template.selected_event_ranges == durable.selected_event_ranges
        && template.coverage_digest == durable.coverage_digest
}

/// The checkpoint request of the one base `selection` a pass scans, or
/// `None` when that base does not checkpoint: a full-text base keeps
/// `request` as it is; a vector base (3.6 c-t2b) checkpoints only as a
/// routine build, and not under `NAMIDB_VECTOR_BUILD_CHECKPOINT=0`.
#[cfg(any(feature = "vector-index", feature = "text-index"))]
fn checkpoint_request_for(
    paths: &NamespacePaths,
    selection: &SearchCompactionSelection,
    mut request: BuildCheckpointRequest,
) -> Option<BuildCheckpointRequest> {
    use crate::search_build::BuildKind;
    match selection.captured_state.kind {
        #[cfg(feature = "text-index")]
        SearchLsmKind::Text if request.kind != BuildKind::VectorBase => Some(request),
        #[cfg(feature = "vector-index")]
        SearchLsmKind::Vector
            if matches!(request.kind, BuildKind::TextBase | BuildKind::VectorBase)
                && request.source_signature.is_none()
                && crate::search_build::vector_checkpoints_enabled(paths) =>
        {
            request.kind = BuildKind::VectorBase;
            Some(request)
        }
        _ => {
            let _ = (paths, &mut request);
            None
        }
    }
}

/// Whether the base build of `selection` is large enough to checkpoint
/// (3.8 W3): a durable job to resume always is; otherwise its estimated
/// member payload ([`estimated_member_bytes`]) must reach the request's
/// `min_member_bytes`. A small build skips the lease, the run and document
/// uploads and the ranged reads of its runs; a stop restarts it.
#[cfg(any(feature = "vector-index", feature = "text-index"))]
fn checkpoint_worthwhile(
    manifest: &Manifest,
    selection: &SearchCompactionSelection,
    request: &BuildCheckpointRequest,
) -> bool {
    if request.resume.is_some() || request.config.min_member_bytes == 0 {
        return true;
    }
    let estimate = estimated_member_bytes(manifest, selection);
    let worthwhile = estimate >= request.config.min_member_bytes;
    if !worthwhile {
        tracing::info!(
            index = %selection.captured_state.index_name,
            estimated_member_bytes = estimate,
            min_member_bytes = request.config.min_member_bytes,
            "small search index base build: no durable checkpoints"
        );
    }
    worthwhile
}

/// An estimate of the bytes of the Nodes rows of the index's label: per
/// Nodes SST, the label's share of its rows (from the label-index counts)
/// times the SST's bytes; a whole SST scoped to the label, or one without
/// counts, counts in full (an over-estimate, which only keeps checkpoints).
#[cfg(any(feature = "vector-index", feature = "text-index"))]
fn estimated_member_bytes(manifest: &Manifest, selection: &SearchCompactionSelection) -> u64 {
    let name = &selection.captured_state.index_name;
    let label = match selection.captured_state.kind {
        SearchLsmKind::Vector => manifest
            .vector_indexes
            .iter()
            .find(|descriptor| &descriptor.name == name)
            .map(|descriptor| descriptor.label.as_str()),
        SearchLsmKind::Text => manifest
            .text_indexes
            .iter()
            .find(|descriptor| &descriptor.name == name)
            .map(|descriptor| descriptor.label.as_str()),
    };
    let Some(label) = label else {
        return u64::MAX;
    };
    let label_id = manifest.label_dict.id(label).map(|id| id.get());
    manifest
        .ssts
        .iter()
        .filter(|descriptor| descriptor.kind == SstKind::Nodes)
        .fold(0u64, |total, descriptor| {
            let share = if !descriptor.scope.is_empty() {
                if descriptor.scope == label {
                    descriptor.size_bytes
                } else {
                    0
                }
            } else {
                match &descriptor.label_index {
                    Some(index)
                        if !index.per_label_counts.is_empty() && descriptor.row_count > 0 =>
                    {
                        let rows = label_id
                            .and_then(|id| {
                                index
                                    .per_label_counts
                                    .iter()
                                    .find(|(label, _)| *label == id)
                                    .map(|(_, count)| *count)
                            })
                            .unwrap_or(0);
                        let share = u128::from(descriptor.size_bytes) * u128::from(rows)
                            / u128::from(descriptor.row_count);
                        u64::try_from(share).unwrap_or(u64::MAX)
                    }
                    _ => descriptor.size_bytes,
                }
            };
            total.saturating_add(share)
        })
}

/// C2 (3.6 gate 3): the base selections a pass keeps when its checkpoints
/// are on and the corpus has at least
/// [`crate::search_build_split::split_min_rows`] Nodes rows: every base
/// folded from its segments, and of the bases that need a corpus scan only
/// one that checkpoints (chosen round-robin across passes, see
/// [`crate::search_build_split::pick`]). A shared scan writes no checkpoint,
/// so a stop during it restarted every build it carried; the bases left out
/// stay planned and the next passes build them, each a resumable job.
/// Otherwise `base_selections` as given.
#[cfg(any(feature = "vector-index", feature = "text-index"))]
fn one_scanned_base_per_pass(
    paths: &NamespacePaths,
    manifest: &Manifest,
    base_selections: Vec<SearchCompactionSelection>,
    checkpoint: Option<&BuildCheckpointRequest>,
    vector_segment_merge: bool,
    text_segment_merge: bool,
) -> Vec<SearchCompactionSelection> {
    let _ = (vector_segment_merge, text_segment_merge);
    let Some(request) = checkpoint else {
        return base_selections;
    };
    if base_selections.len() < 2 {
        return base_selections;
    }
    let Some(min_rows) = crate::search_build_split::split_min_rows(paths) else {
        return base_selections;
    };
    let rows = manifest
        .ssts
        .iter()
        .filter(|descriptor| descriptor.kind == SstKind::Nodes)
        .fold(0u64, |total, descriptor| {
            total.saturating_add(descriptor.row_count)
        });
    if rows < min_rows {
        return base_selections;
    }
    let scans = |selection: &SearchCompactionSelection| -> bool {
        match selection.captured_state.kind {
            #[cfg(feature = "vector-index")]
            SearchLsmKind::Vector => {
                !(vector_segment_merge && vector_segment_merge_supported(manifest, selection))
            }
            #[cfg(feature = "text-index")]
            SearchLsmKind::Text => {
                !(text_segment_merge && segment_merge_supported(manifest, selection))
            }
            #[allow(unreachable_patterns)]
            _ => true,
        }
    };
    let scanned = (0..base_selections.len())
        .filter(|&ordinal| scans(&base_selections[ordinal]))
        .collect::<Vec<_>>();
    if scanned.len() < 2 {
        return base_selections;
    }
    let candidates = scanned
        .iter()
        .copied()
        .filter(|&ordinal| {
            checkpoint_request_for(paths, &base_selections[ordinal], request.clone()).is_some()
        })
        .collect::<Vec<_>>();
    if candidates.is_empty() {
        // None of them would checkpoint: the shared scan loses nothing.
        return base_selections;
    }
    let keys = candidates
        .iter()
        .map(|&ordinal| {
            let state = &base_selections[ordinal].captured_state;
            format!("{:?}:{}", state.kind, state.index_name)
        })
        .collect::<Vec<_>>();
    let keep = candidates[crate::search_build_split::pick(paths, &keys)];
    let mut deferred = Vec::new();
    let kept = base_selections
        .into_iter()
        .enumerate()
        .filter_map(|(ordinal, selection)| {
            if ordinal == keep || !scanned.contains(&ordinal) {
                Some(selection)
            } else {
                deferred.push(selection.captured_state.index_name.clone());
                None
            }
        })
        .collect::<Vec<_>>();
    tracing::info!(
        nodes_rows = rows,
        deferred = %deferred.join(","),
        "search index base builds pending together: this pass builds one so its \
         build checkpoints; the next passes build the others"
    );
    kept
}

/// Prepare the checkpoint session of the one full-text base `selection` this
/// pass scans: continue `request.resume` when it is this exact build and its
/// objects are intact, otherwise start a fresh job (deleting any leftover of
/// the same key). `Err` only for a transient store failure or a job owned by
/// a newer writer.
#[cfg(any(feature = "vector-index", feature = "text-index"))]
async fn open_checkpoint_session(
    store: Arc<dyn ObjectStore>,
    paths: &NamespacePaths,
    manifest: &Manifest,
    selection: &SearchCompactionSelection,
    request: BuildCheckpointRequest,
    progress: SearchBuildHold,
) -> Result<Option<CheckpointSetup>> {
    use crate::search_build::{
        discard_job, job_id, list_job_objects, record_resume, BuildCheckpoint, CheckpointSession,
        ResumeOutcome, TextBuilderCounters, CHECKPOINT_FORMAT,
    };
    let state = &selection.captured_state;
    let source_signature = request
        .source_signature
        .clone()
        .unwrap_or_else(|| state.catalog_signature.clone());
    let job = job_id(
        request.kind,
        &state.index_name,
        state.generation_id,
        &source_signature,
    );
    let memory_budget_bytes = shared_build_memory(
        super::per_collector_index_build_memory_bytes(1)?
            .ok_or_else(|| Error::invariant("Search-LSM compaction has no build memory share"))?,
    );
    let now = Utc::now();
    let template = BuildCheckpoint {
        format: CHECKPOINT_FORMAT,
        job_id: job.clone(),
        kind: request.kind,
        seq: 0,
        writer_epoch: request.writer_epoch,
        index: state.index_name.clone(),
        generation_id: state.generation_id,
        source_signature,
        build_signature: state.catalog_signature.clone(),
        status: state.status,
        basis_version: manifest.version,
        basis_segment_ids: selection.selected_ids().collect(),
        selected_event_ranges: selection
            .selected_event_ranges
            .iter()
            .map(|range| [range.start, range.end])
            .collect(),
        coverage_digest: selection.captured_coverage_digest,
        sst_id: Uuid::now_v7(),
        memory_budget_bytes: memory_budget_bytes as u64,
        resume_after: None,
        rows_scanned: 0,
        scan_complete: false,
        live_rows: 0,
        live_total_len: 0,
        winner_digest_prefix: 0,
        builder: TextBuilderCounters::default(),
        runs: Vec::new(),
        docs: Vec::new(),
        docs_len: 0,
        attempts: 0,
        rows_at_last_attempt: 0,
        created_at: now,
        updated_at: now,
        vector: None,
    };
    let handle = tokio::runtime::Handle::current();
    if let Some(durable) = request.resume.clone() {
        if durable.writer_epoch > request.writer_epoch {
            return Err(Error::precondition(format!(
                "search build job {job} belongs to a newer writer (epoch {} > {})",
                durable.writer_epoch, request.writer_epoch
            )));
        }
        let verdict = if !same_build(&template, &durable) {
            Err((
                "the checkpoint describes another basis or selection",
                ResumeOutcome::Discarded,
            ))
        } else if durable.attempts >= request.config.max_resumes
            && durable.rows_scanned <= durable.rows_at_last_attempt
        {
            Err((
                "resumed repeatedly without progress",
                ResumeOutcome::CrashLoop,
            ))
        } else {
            let loaded = match request.kind {
                #[cfg(feature = "vector-index")]
                crate::search_build::BuildKind::VectorBase => {
                    load_vector_resume(&store, paths, &durable)
                        .await?
                        .map(DurableResume::Vector)
                }
                #[cfg(feature = "text-index")]
                crate::search_build::BuildKind::TextBase
                | crate::search_build::BuildKind::TextReanalysis => {
                    load_text_resume(&store, paths, &durable, &handle)
                        .await?
                        .map(DurableResume::Text)
                }
                #[allow(unreachable_patterns)]
                _ => None,
            };
            match loaded {
                Some(resume) => Ok(resume),
                None => Err((
                    "a checkpointed object is missing or corrupt",
                    ResumeOutcome::Discarded,
                )),
            }
        };
        match verdict {
            Ok(resume) => {
                let memory_budget_bytes =
                    usize::try_from(durable.memory_budget_bytes).map_err(|_| {
                        Error::invariant("build checkpoint memory budget exceeds usize")
                    })?;
                let mut session = CheckpointSession::new(
                    store.clone(),
                    paths.clone(),
                    handle,
                    request.config,
                    durable,
                    true,
                );
                session.ensure_lease_async().await?;
                session.claim(request.writer_epoch).await?;
                session.progress = progress.clone();
                if let Some(progress) = &progress {
                    progress.resumed_at(session.state.rows_scanned);
                    if let Some(job) = session.durable_job() {
                        progress.attach_durable_job(job);
                    }
                }
                record_resume(request.kind, ResumeOutcome::Resumed);
                tracing::info!(
                    index = %session.state.index,
                    job = %session.state.job_id,
                    kind = request.kind.label(),
                    basis_version = session.state.basis_version,
                    rows_scanned = session.state.rows_scanned,
                    scan_complete = session.state.scan_complete,
                    runs = session.state.runs.len(),
                    attempt = session.state.attempts,
                    "resuming search index base build from its checkpoint"
                );
                #[cfg(feature = "text-index")]
                let mut text_resume = None;
                #[cfg(feature = "vector-index")]
                let mut vector_resume = None;
                match resume {
                    #[cfg(feature = "text-index")]
                    DurableResume::Text(resume) => text_resume = Some(resume),
                    #[cfg(feature = "vector-index")]
                    DurableResume::Vector(resume) => vector_resume = Some(resume),
                }
                return Ok(Some(CheckpointSetup {
                    session,
                    #[cfg(feature = "text-index")]
                    resume: text_resume,
                    #[cfg(feature = "vector-index")]
                    vector_resume,
                    memory_budget_bytes,
                }));
            }
            Err((reason, outcome)) => {
                tracing::warn!(
                    index = %state.index_name,
                    job = %job,
                    reason,
                    "discarding search index build checkpoint; building from scratch"
                );
                record_resume(request.kind, outcome);
            }
        }
    }
    // A fresh build supersedes whatever an earlier process left under this
    // job id (a stale or abandoned job).
    if !list_job_objects(store.as_ref(), paths, &job)
        .await?
        .is_empty()
    {
        discard_job(store.as_ref(), paths, &job).await?;
    }
    let mut session = CheckpointSession::new(
        store,
        paths.clone(),
        handle,
        request.config,
        template,
        false,
    );
    session.progress = progress;
    Ok(Some(CheckpointSetup {
        session,
        #[cfg(feature = "text-index")]
        resume: None,
        #[cfg(feature = "vector-index")]
        vector_resume: None,
        memory_budget_bytes,
    }))
}

/// Verify a durable job's objects and download its document stream: the
/// basis lease is live at the basis version, every run chunk has its
/// recorded length, every document chunk its length and digest. `None` when
/// something is missing or wrong (the job is then discarded).
#[cfg(feature = "text-index")]
async fn load_text_resume(
    store: &Arc<dyn ObjectStore>,
    paths: &NamespacePaths,
    durable: &crate::search_build::BuildCheckpoint,
    handle: &tokio::runtime::Handle,
) -> Result<Option<TextResume>> {
    use std::io::Write as _;
    let job = durable.job_id.as_str();
    let lease =
        crate::pin::RetentionPin::read_live_lease(store.as_ref(), &paths.build_pin_object(job))
            .await?;
    if lease.is_none_or(|lease| lease.version != durable.basis_version) {
        return Ok(None);
    }
    // The lease keeps the basis closure; make sure it still exists (a lease
    // that lapsed and came back could have let a sweep take it).
    match crate::manifest::ManifestStore::new(store.clone(), paths.clone())
        .load_manifest_at(durable.basis_version)
        .await
    {
        Ok(_) => {}
        Err(Error::ManifestNotFound(_)) => return Ok(None),
        Err(Error::ObjectStore(object_store::Error::NotFound { .. })) => return Ok(None),
        Err(error) => return Err(error),
    }
    let mut runs = Vec::with_capacity(durable.runs.len());
    for chunk in &durable.runs {
        let path = paths.build_chunk(job, &chunk.name);
        match store.head(&path).await {
            Ok(meta) if meta.size == chunk.len => {}
            Ok(_) | Err(object_store::Error::NotFound { .. }) => return Ok(None),
            Err(error) => return Err(Error::ObjectStore(error)),
        }
        runs.push((
            crate::sst::text::run_merge::RemoteRun {
                store: store.clone(),
                path,
                len: chunk.len,
                handle: handle.clone(),
            },
            chunk.xxh3,
        ));
    }
    let spool = crate::sst::text::v4::TextV4ExternalBuildConfig::from_env(
        crate::sst::text::v4::TextV4BuildOptions::default(),
    )?
    .spool_directory;
    let mut documents = match spool {
        Some(directory) => tempfile::tempfile_in(directory)?,
        None => tempfile::tempfile()?,
    };
    let mut total = 0u64;
    for chunk in &durable.docs {
        let body = match store.get(&paths.build_chunk(job, &chunk.name)).await {
            Ok(result) => result.bytes().await.map_err(Error::ObjectStore)?,
            Err(object_store::Error::NotFound { .. }) => return Ok(None),
            Err(error) => return Err(Error::ObjectStore(error)),
        };
        if body.len() as u64 != chunk.len || xxhash_rust::xxh3::xxh3_64(&body) != chunk.xxh3 {
            return Ok(None);
        }
        documents.write_all(&body)?;
        total += chunk.len;
    }
    if total != durable.docs_len {
        return Ok(None);
    }
    documents.flush()?;
    std::io::Seek::rewind(&mut documents)?;
    Ok(Some(TextResume { documents, runs }))
}

/// Verify a durable vector job and restore its collector spool: the basis
/// lease is live at the basis version, the basis manifest exists, and every
/// spool slice has its recorded length and digest. Slices stream to disk (no
/// slice is held in memory). `None` when something is missing or wrong (the
/// job is then discarded). 3.6 c-t2b.
#[cfg(feature = "vector-index")]
async fn load_vector_resume(
    store: &Arc<dyn ObjectStore>,
    paths: &NamespacePaths,
    durable: &crate::search_build::BuildCheckpoint,
) -> Result<Option<VectorResume>> {
    use futures::StreamExt as _;
    use std::io::Write as _;
    let job = durable.job_id.as_str();
    if durable.vector.is_none() || !durable.runs.is_empty() {
        return Ok(None);
    }
    let lease =
        crate::pin::RetentionPin::read_live_lease(store.as_ref(), &paths.build_pin_object(job))
            .await?;
    if lease.is_none_or(|lease| lease.version != durable.basis_version) {
        return Ok(None);
    }
    match crate::manifest::ManifestStore::new(store.clone(), paths.clone())
        .load_manifest_at(durable.basis_version)
        .await
    {
        Ok(_) => {}
        Err(Error::ManifestNotFound(_)) => return Ok(None),
        Err(Error::ObjectStore(object_store::Error::NotFound { .. })) => return Ok(None),
        Err(error) => return Err(error),
    }
    let config = crate::sst::vector::v5::external::VectorV5ExternalBuildConfig::from_env()?;
    let mut spool =
        crate::sst::vector::v5::external::VectorV5ExternalCollector::resume_spool(&config)?;
    let mut total = 0u64;
    for chunk in &durable.docs {
        let result = match store.get(&paths.build_chunk(job, &chunk.name)).await {
            Ok(result) => result,
            Err(object_store::Error::NotFound { .. }) => return Ok(None),
            Err(error) => return Err(Error::ObjectStore(error)),
        };
        let mut digest = Xxh3::new();
        let mut len = 0u64;
        let mut body = result.into_stream();
        while let Some(bytes) = body.next().await {
            let bytes = bytes.map_err(Error::ObjectStore)?;
            digest.update(&bytes);
            len += bytes.len() as u64;
            if len > chunk.len {
                return Ok(None);
            }
            spool.as_file_mut().write_all(&bytes)?;
        }
        if len != chunk.len || digest.digest() != chunk.xxh3 {
            return Ok(None);
        }
        total += len;
    }
    if total != durable.docs_len {
        return Ok(None);
    }
    spool.as_file_mut().flush()?;
    Ok(Some(VectorResume { spool }))
}

#[cfg(feature = "text-index")]
struct TextBaseWork {
    selection: SearchCompactionSelection,
    descriptor: crate::manifest::TextIndexDescriptor,
    label_id: Option<u32>,
    filters: Vec<String>,
    builder: crate::sst::text::v4::TextV4ExternalBuilder,
    digest: Xxh3,
    live_rows: u64,
    live_total_len: u64,
}

#[cfg(feature = "text-index")]
impl TextBaseWork {
    fn observe(
        &mut self,
        node_id: [u8; 16],
        lsn: u64,
        record: Option<&crate::flush::NodeWriteRecord>,
        bucket_scope: &str,
    ) -> Result<()> {
        let Some(record) = record else {
            update_winner_digest(&mut self.digest, node_id, lsn, false, None);
            return Ok(());
        };
        if !carries_label(self.label_id, &self.descriptor.label, record, bucket_scope) {
            update_winner_digest(&mut self.digest, node_id, lsn, true, None);
            return Ok(());
        }
        let parts = self
            .descriptor
            .properties
            .iter()
            .filter_map(|property| match record.properties.get(property) {
                Some(Value::Str(value)) => Some(value.as_str()),
                _ => None,
            })
            .collect::<Vec<_>>();
        if parts.is_empty() {
            update_winner_digest(&mut self.digest, node_id, lsn, true, None);
            return Ok(());
        }
        let payload = crate::sst::text::v4::TextV4Payload {
            text: parts.join(" "),
            filters: native_filter_payload(&record.properties, &self.filters),
        };
        // 3.8 W3: tokenize once. The fingerprint, the BM25 length and the
        // builder's postings all come from the same token list (3.7 ran the
        // analyzer three times per document); the artifact is unchanged.
        let prepared = crate::sst::text::v4::TextV4PreparedPayload::new(
            &payload,
            self.descriptor.effective_analyzer(),
        )?;
        self.observe_prepared(node_id, lsn, prepared)
    }

    /// 3.7's [`Self::observe`] (three tokenizations), for parity tests.
    #[cfg(test)]
    fn observe_reference(
        &mut self,
        node_id: [u8; 16],
        lsn: u64,
        record: Option<&crate::flush::NodeWriteRecord>,
        bucket_scope: &str,
    ) -> Result<()> {
        let Some(record) = record else {
            update_winner_digest(&mut self.digest, node_id, lsn, false, None);
            return Ok(());
        };
        if !carries_label(self.label_id, &self.descriptor.label, record, bucket_scope) {
            update_winner_digest(&mut self.digest, node_id, lsn, true, None);
            return Ok(());
        }
        let parts = self
            .descriptor
            .properties
            .iter()
            .filter_map(|property| match record.properties.get(property) {
                Some(Value::Str(value)) => Some(value.as_str()),
                _ => None,
            })
            .collect::<Vec<_>>();
        if parts.is_empty() {
            update_winner_digest(&mut self.digest, node_id, lsn, true, None);
            return Ok(());
        }
        let payload = crate::sst::text::v4::TextV4Payload {
            text: parts.join(" "),
            filters: native_filter_payload(&record.properties, &self.filters),
        };
        let analyzer = self.descriptor.effective_analyzer();
        let fingerprint = crate::sst::text::v4::text_v4_payload_fingerprint(&payload, analyzer)?;
        update_winner_digest(&mut self.digest, node_id, lsn, true, Some(fingerprint));
        self.live_rows += 1;
        self.live_total_len +=
            crate::text::visit_tokens_with(analyzer, &payload.text, |_| {}) as u64;
        self.builder.push(crate::sst::text::v4::TextV4Mutation {
            node_id,
            lsn,
            before: None,
            after: Some(payload),
        })
    }

    /// The member half of [`Self::observe`] for a payload already tokenized
    /// (by this thread or by the parallel tokenizer of the base scan).
    fn observe_prepared(
        &mut self,
        node_id: [u8; 16],
        lsn: u64,
        prepared: crate::sst::text::v4::TextV4PreparedPayload,
    ) -> Result<()> {
        update_winner_digest(
            &mut self.digest,
            node_id,
            lsn,
            true,
            Some(prepared.fingerprint),
        );
        self.live_rows = self
            .live_rows
            .checked_add(1)
            .ok_or_else(|| Error::invariant("FT4 Search-LSM base row count overflows"))?;
        self.live_total_len = self
            .live_total_len
            .checked_add(prepared.token_count() as u64)
            .ok_or_else(|| Error::invariant("FT4 Search-LSM base token count overflows"))?;
        self.builder
            .push_prepared(node_id, lsn, None, Some(prepared))
    }

    /// Make everything observed so far durable (see
    /// [`crate::search_build`]): spill the sort buffer, upload the runs and
    /// the new documents, write the next checkpoint. A failed upload or write
    /// only skips this checkpoint; a lost job race aborts the build.
    fn checkpoint(
        &mut self,
        session: &mut crate::search_build::CheckpointSession,
        resume_after: Option<[u8; 16]>,
        rows_scanned: u64,
        scan_complete: bool,
    ) -> Result<()> {
        use crate::search_build::{node_hex, record_checkpoint, ChunkRef, TextBuilderCounters};
        let kind = session.kind();
        let index = self.descriptor.name.clone();
        let job = session.state.job_id.clone();
        let skipped = move |what: &str, error: &Error| {
            tracing::warn!(
                index = %index,
                job = %job,
                %error,
                "search index build checkpoint skipped: {what}"
            );
            record_checkpoint(kind, false, 0);
        };
        self.builder.checkpoint_spill()?;
        if let Err(error) = session.ensure_lease() {
            skipped("basis lease", &error);
            return Ok(());
        }
        let keep_local = !session.config.remote_runs;
        for upload in self.builder.runs_to_upload()? {
            let crate::sst::text::v4::RunUpload {
                index,
                file,
                len,
                payload_xxh3,
            } = upload;
            match session.upload_file(file, len, payload_xxh3, "run") {
                Ok(chunk) => {
                    let remote = crate::sst::text::run_merge::RemoteRun {
                        store: session.store.clone(),
                        path: session.chunk_path(&chunk.name),
                        len: chunk.len,
                        handle: session.handle.clone(),
                    };
                    self.builder
                        .adopt_remote(index, remote, payload_xxh3, keep_local)?;
                }
                Err(error) => {
                    skipped("run upload", &error);
                    return Ok(());
                }
            }
        }
        let previous_docs = session.state.docs_len;
        let (documents, docs_len, docs_xxh3) = self.builder.copy_documents(previous_docs)?;
        let mut docs = session.state.docs.clone();
        if docs_len > 0 {
            match session.upload_file(documents, docs_len, docs_xxh3, "docs") {
                Ok(chunk) => docs.push(chunk),
                Err(error) => {
                    skipped("document upload", &error);
                    return Ok(());
                }
            }
        }
        let runs = self
            .builder
            .durable_runs()
            .ok_or_else(|| Error::invariant("checkpointed text base run has no durable copy"))?
            .into_iter()
            .map(|(remote, xxh3)| {
                remote
                    .path
                    .filename()
                    .map(|name| ChunkRef {
                        name: name.to_owned(),
                        len: remote.len,
                        xxh3,
                    })
                    .ok_or_else(|| Error::invariant("checkpointed run path has no file name"))
            })
            .collect::<Result<Vec<_>>>()?;
        let counters = self.builder.base_counters();
        let prefix = self.digest.digest();
        let mut next = session.state.clone();
        next.resume_after = resume_after.map(node_hex);
        next.rows_scanned = rows_scanned;
        next.scan_complete = scan_complete;
        next.live_rows = self.live_rows;
        next.live_total_len = self.live_total_len;
        next.winner_digest_prefix = prefix;
        next.builder = TextBuilderCounters {
            live_count: counters.live_count,
            min_lsn: counters.min_lsn,
            max_lsn: counters.max_lsn,
            total_len: counters.total_len,
            last_node_id: counters.last_node_id.map(node_hex),
        };
        next.runs = runs;
        next.docs = docs;
        next.docs_len = previous_docs + docs_len;
        match session.commit(next) {
            Ok(()) => {
                self.digest = chained_winner_hasher(&self.selection, prefix);
                tracing::info!(
                    index = %self.descriptor.name,
                    job = %session.state.job_id,
                    seq = session.state.seq,
                    rows_scanned,
                    live_rows = self.live_rows,
                    runs = session.state.runs.len(),
                    scan_complete,
                    "search index build checkpoint written"
                );
                Ok(())
            }
            Err(error @ Error::Precondition(_)) => Err(error),
            Err(error) => {
                skipped("checkpoint write", &error);
                Ok(())
            }
        }
    }

    fn finish(self, input_bytes: u64, started: Instant) -> Result<Option<BuiltSearchCompaction>> {
        let Self {
            selection,
            descriptor,
            builder,
            digest,
            live_rows,
            live_total_len,
            ..
        } = self;
        let artifact = builder.finish()?;
        let elapsed = elapsed_millis(started);
        let Some(artifact) = artifact else {
            if live_rows != 0 {
                return Err(Error::invariant(
                    "FT4 Search-LSM builder lost non-empty winner input",
                ));
            }
            return Ok(Some(BuiltSearchCompaction {
                prepared: PreparedSearchCompaction {
                    selection,
                    output: None,
                    empty_proof_digest: Some(digest.digest().max(1)),
                    metrics: SearchCompactionBuildMetrics {
                        input_bytes,
                        prepare_millis: elapsed,
                        ..Default::default()
                    },
                },
                file: None,
            }));
        };
        let crate::sst::text::v4::TextV4ExternalArtifact {
            file,
            len,
            output,
            metrics,
        } = artifact;
        let segment = output.segment;
        if segment.live_payload_count != live_rows
            || segment.mutation_count != live_rows
            || segment.suppress_count != 0
            || output.version_table.record_count != segment.mutation_count
            || output.version_table.live_count != segment.live_payload_count
            || output.version_table.suppress_count != segment.suppress_count
            || output.version_table.min_lsn != segment.min_lsn
            || output.version_table.max_lsn != segment.max_lsn
            || output.object_len != len
        {
            return Err(Error::invariant(
                "FT4 Search-LSM base footer/count binding disagrees with its winner stream",
            ));
        }
        let file_name = format!(
            "{}-{}-{}.ft4",
            segment.sst_id.simple(),
            SstKind::TextIndex.path_tag(),
            descriptor.name
        );
        let output_descriptor = SstDescriptor {
            id: segment.sst_id,
            kind: SstKind::TextIndex,
            scope: descriptor.name,
            level: SstLevel(1),
            path: super::relative_sst_path(1, &file_name),
            size_bytes: len,
            row_count: live_rows,
            created_at: Utc::now(),
            min_key: output.version_table.min_node_id,
            max_key: output.version_table.max_node_id,
            min_lsn: segment.min_lsn,
            max_lsn: segment.max_lsn,
            schema_version_min: 0,
            schema_version_max: 0,
            property_stats: Vec::new(),
            kind_specific: KindSpecificStats::TextIndex {
                doc_count: live_rows,
                term_count: 0,
                total_len: live_total_len,
            },
            bloom: None,
            unique_property_indices: Vec::new(),
            equality_property_indices: Vec::new(),
            composite_equality_indices: Vec::new(),
            label_index: None,
            node_locator: None,
            per_label_property_stats: Vec::new(),
            property_keys: None,
        };
        Ok(Some(BuiltSearchCompaction {
            prepared: PreparedSearchCompaction {
                selection,
                output: Some(PreparedSearchPayload {
                    descriptor: output_descriptor,
                    segment,
                }),
                empty_proof_digest: None,
                metrics: SearchCompactionBuildMetrics {
                    input_bytes,
                    output_bytes: len,
                    input_rows: live_rows,
                    touched_rows: live_rows,
                    live_rows,
                    peak_workspace_bytes: metrics.peak_logical_memory_bytes as u64,
                    scratch_bytes: metrics
                        .spool_bytes_written
                        .saturating_add(metrics.filter_spool_bytes),
                    spill_bytes: metrics
                        .spool_bytes_written
                        .saturating_add(metrics.filter_spool_bytes),
                    // Stamped centrally once the whole merge's peak is known.
                    peak_resident_input_bytes: 0,
                    prepare_millis: elapsed,
                },
            },
            file: Some(file),
        }))
    }
}

/// At a node-id boundary of the corpus merge (every version of `last_id`
/// consumed): checkpoint the base build (full-text, or vector since 3.6
/// c-t2b) when one is due, or always at the end of the scan
/// (`scan_complete`).
#[cfg(any(feature = "vector-index", feature = "text-index"))]
fn checkpoint_at_boundary(
    checkpoint: &mut Option<CheckpointSetup>,
    works: &mut [SearchBuildWork],
    last_id: Option<[u8; 16]>,
    rows_scanned: u64,
    scan_complete: bool,
    progress: &crate::search_progress::BuildGuard,
) -> Result<()> {
    let (Some(setup), Some(work)) = (checkpoint.as_mut(), works.first_mut()) else {
        return Ok(());
    };
    if last_id.is_some() && setup.session.stop_requested() {
        return Err(Error::Cancelled);
    }
    // 3.8 W1: durable checkpoints are timed as the build's `checkpoint` part.
    if scan_complete {
        let writing = Instant::now();
        let result = work.checkpoint(&mut setup.session, last_id, rows_scanned, true);
        progress.add_time("checkpoint", writing.elapsed());
        return result;
    }
    if last_id.is_some()
        && setup
            .session
            .due(work.pending_checkpoint_bytes(&setup.session))
    {
        let writing = Instant::now();
        let result = work.checkpoint(&mut setup.session, last_id, rows_scanned, false);
        progress.add_time("checkpoint", writing.elapsed());
        result?;
    }
    setup.session.observed_id();
    Ok(())
}

fn elapsed_millis(started: Instant) -> u64 {
    u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX)
}

#[cfg(any(feature = "vector-index", feature = "text-index"))]
#[allow(clippy::too_many_arguments)]
fn build_search_compactions_blocking(
    manifest: &Manifest,
    selections: Vec<SearchCompactionSelection>,
    plan: Vec<SearchNodeSourcePlan>,
    mut bodies: tokio::sync::mpsc::Receiver<(usize, Bytes)>,
    input_bytes: u64,
    started: Instant,
    progress: &crate::search_progress::BuildGuard,
    mut checkpoint: Option<CheckpointSetup>,
    skip: Vec<bool>,
) -> Result<Vec<BuiltSearchCompaction>> {
    let per_builder_memory = match &checkpoint {
        // A checkpointed build keeps the budget it started with: it shapes
        // the artifact's block layout.
        Some(setup) => setup.memory_budget_bytes,
        None => shared_build_memory(
            super::per_collector_index_build_memory_bytes(selections.len())?.ok_or_else(|| {
                Error::invariant("Search-LSM compaction has no build memory share")
            })?,
        ),
    };
    let mut works = Vec::with_capacity(selections.len());
    for selection in selections {
        match selection.captured_state.kind {
            SearchLsmKind::Vector => {
                #[cfg(feature = "vector-index")]
                {
                    let matches = manifest
                        .vector_indexes
                        .iter()
                        .filter(|descriptor| descriptor.name == selection.captured_state.index_name)
                        .collect::<Vec<_>>();
                    let [descriptor] = matches.as_slice() else {
                        return Err(Error::precondition(
                            "vector Search-LSM compaction catalog entry is missing or ambiguous",
                        ));
                    };
                    let filters =
                        crate::search_lsm::vector_native_filter_properties(manifest, descriptor);
                    let mut config =
                        crate::sst::vector::v5::external::VectorV5ExternalBuildConfig::from_env()?;
                    config.memory_budget_bytes = per_builder_memory;
                    // 3.6 c-t2b: a resumed job continues its restored spool.
                    let resume = checkpoint.as_mut().and_then(|setup| {
                        setup
                            .vector_resume
                            .take()
                            .map(|resume| (resume, setup.session.state.clone()))
                    });
                    let (builder, digest) = match resume {
                        Some((resume, state)) => {
                            let counters = state.vector.as_ref().ok_or_else(|| {
                                Error::invariant("vector build checkpoint has no collector state")
                            })?;
                            let expected = crate::sst::vector::v5::external::VectorV5SpoolState {
                                dim: counters.dim.map(|dim| dim as usize),
                                input_rows: counters.input_rows,
                                last_id: counters
                                    .last_node_id
                                    .as_deref()
                                    .map(crate::search_build::parse_node_hex)
                                    .transpose()?,
                                filter_properties: counters.filter_properties.clone(),
                                max_record_wire_bytes: usize::try_from(
                                    counters.max_record_wire_bytes,
                                )
                                .map_err(|_| {
                                    Error::invariant("vector checkpoint row size exceeds usize")
                                })?,
                                peak_logical_memory_bytes: usize::try_from(
                                    counters.peak_logical_memory_bytes,
                                )
                                .map_err(|_| {
                                    Error::invariant("vector checkpoint peak exceeds usize")
                                })?,
                                spool_len: state.docs_len,
                            };
                            (
                                crate::sst::vector::v5::external::VectorV5ExternalCollector::resume(
                                    config,
                                    resume.spool,
                                    &expected,
                                )?,
                                chained_winner_hasher(&selection, state.winner_digest_prefix),
                            )
                        }
                        None => (
                            crate::sst::vector::v5::external::VectorV5ExternalCollector::new(
                                config,
                            )?,
                            winner_hasher(&selection),
                        ),
                    };
                    works.push(SearchBuildWork::Vector(VectorBaseWork {
                        label_id: manifest
                            .label_dict
                            .id(&descriptor.label)
                            .map(|label| label.0),
                        descriptor: (*descriptor).clone(),
                        filters,
                        builder,
                        selection,
                        digest,
                    }));
                }
                #[cfg(not(feature = "vector-index"))]
                {
                    return Err(Error::precondition(
                        "vector Search-LSM compaction requires the vector-index feature",
                    ));
                }
            }
            SearchLsmKind::Text => {
                #[cfg(feature = "text-index")]
                {
                    let matches = manifest
                        .text_indexes
                        .iter()
                        .filter(|descriptor| descriptor.name == selection.captured_state.index_name)
                        .collect::<Vec<_>>();
                    let [descriptor] = matches.as_slice() else {
                        return Err(Error::precondition(
                            "text Search-LSM compaction catalog entry is missing or ambiguous",
                        ));
                    };
                    let filters =
                        crate::search_lsm::text_native_filter_properties(manifest, descriptor);
                    // A checkpointed build names its output up front: the id
                    // is inside the artifact, and a resume must reproduce it.
                    let sst_id = checkpoint
                        .as_ref()
                        .map(|setup| setup.session.state.sst_id)
                        .unwrap_or_else(Uuid::now_v7);
                    #[cfg(test)]
                    let sst_id = text_scan_tests::fixed_sst_id().unwrap_or(sst_id);
                    let mut config = crate::sst::text::v4::TextV4ExternalBuildConfig::from_env(
                        crate::sst::text::v4::TextV4BuildOptions::default(),
                    )?;
                    config.memory_budget_bytes = per_builder_memory;
                    let context = crate::sst::text::v4::TextV4BuildContext {
                        analyzer: descriptor.effective_analyzer(),
                        sst_id,
                        event_ranges: selection.selected_event_ranges.clone(),
                        complete_filter_properties: filters.clone(),
                    };
                    let resume = checkpoint.as_mut().and_then(|setup| {
                        setup
                            .resume
                            .take()
                            .map(|resume| (resume, setup.session.state.clone()))
                    });
                    let (builder, digest, live_rows, live_total_len) = match resume {
                        Some((resume, state)) => {
                            let TextResume {
                                mut documents,
                                runs,
                            } = resume;
                            let expected = crate::sst::text::v4::TextV4BaseCounters {
                                live_count: state.builder.live_count,
                                min_lsn: state.builder.min_lsn,
                                max_lsn: state.builder.max_lsn,
                                total_len: state.builder.total_len,
                                last_node_id: state
                                    .builder
                                    .last_node_id
                                    .as_deref()
                                    .map(crate::search_build::parse_node_hex)
                                    .transpose()?,
                            };
                            let builder = crate::sst::text::v4::TextV4ExternalBuilder::resume_base(
                                &selection.captured_state,
                                context,
                                config,
                                runs,
                                &mut documents,
                                state.docs_len,
                                expected,
                            )?;
                            (
                                builder,
                                chained_winner_hasher(&selection, state.winner_digest_prefix),
                                state.live_rows,
                                state.live_total_len,
                            )
                        }
                        None => (
                            crate::sst::text::v4::TextV4ExternalBuilder::with_config_base(
                                &selection.captured_state,
                                context,
                                config,
                            )?,
                            winner_hasher(&selection),
                            0,
                            0,
                        ),
                    };
                    works.push(SearchBuildWork::Text(TextBaseWork {
                        label_id: manifest
                            .label_dict
                            .id(&descriptor.label)
                            .map(|label| label.0),
                        descriptor: (*descriptor).clone(),
                        filters,
                        builder,
                        selection,
                        digest,
                        live_rows,
                        live_total_len,
                    }));
                }
                #[cfg(not(feature = "text-index"))]
                {
                    return Err(Error::precondition(
                        "text Search-LSM compaction requires the text-index feature",
                    ));
                }
            }
        }
    }

    // Lazy activation, eager release. A cursor exists only between its heap
    // entry activating and its last row being consumed; dropping it unmaps the
    // body and frees its unlinked spool immediately. The comparator matches
    // the producer's send order exactly, so each `blocking_recv` yields the
    // body the activation loop is asking for.
    let mut cursors: Vec<Option<SearchNodeCursor>> = (0..plan.len()).map(|_| None).collect();
    let mut unopened = BinaryHeap::with_capacity(plan.len());
    for (source, entry) in plan.iter().enumerate() {
        if !skip.get(source).copied().unwrap_or(false) {
            unopened.push(Reverse((entry.min_key, source)));
        }
    }
    // A resumed scan consumes the versions of every node id up to the one
    // its checkpoint observed last without observing them again.
    let resume_after = match &checkpoint {
        Some(setup) if setup.session.resumed => setup.session.state.resume_after_id()?,
        _ => None,
    };
    let mut rows_scanned = checkpoint
        .as_ref()
        .filter(|setup| setup.session.resumed)
        .map_or(0, |setup| setup.session.state.rows_scanned);
    let scan_already_complete = checkpoint
        .as_ref()
        .is_some_and(|setup| setup.session.resumed && setup.session.state.scan_complete);
    let mut resident_input_bytes = 0u64;
    let mut peak_resident_input_bytes = 0u64;
    let mut heap: BinaryHeap<Reverse<super::NodeHeapEntry>> = BinaryHeap::with_capacity(plan.len());
    let mut last_id = None;
    loop {
        while let Some(Reverse((hinted_min, source))) = unopened.peek().copied() {
            let active_min = heap.peek().map(|entry| entry.0.id);
            if active_min.is_some_and(|active| hinted_min > active) {
                break;
            }
            unopened.pop();
            let (ordinal, body) =
                crate::background::idle(|| bodies.blocking_recv()).ok_or_else(|| {
                    Error::invariant(
                        "Search-LSM base fetch stream ended before all planned Nodes SSTs arrived",
                    )
                })?;
            if ordinal != source {
                return Err(Error::invariant(
                    "Search-LSM base fetch delivery disagrees with activation order",
                ));
            }
            let entry = &plan[source];
            let cursor = super::NodeSourceCursor::open(&entry.label_def, body)?;
            let mut opened = SearchNodeCursor {
                cursor,
                label_def: entry.label_def.clone(),
                scope: entry.scope.clone(),
            };
            resident_input_bytes = resident_input_bytes.saturating_add(entry.size_bytes);
            peak_resident_input_bytes = peak_resident_input_bytes.max(resident_input_bytes);
            opened.cursor.ensure_positioned()?;
            let Some((id, lsn)) = opened.cursor.peek() else {
                return Err(Error::invariant(
                    "manifest references an empty Nodes SST during Search-LSM compaction",
                ));
            };
            if id != hinted_min {
                return Err(Error::Corrupted {
                    path: "<search-lsm-compaction-input>".into(),
                    detail: "Nodes SST first key disagrees with manifest min_key".into(),
                });
            }
            heap.push(Reverse(super::NodeHeapEntry {
                id,
                lsn,
                src: source,
            }));
            cursors[source] = Some(opened);
        }
        let Some(Reverse(entry)) = heap.pop() else {
            break;
        };
        crate::background::pace();
        if crate::background::deferred() {
            return Err(Error::MemoryLimit);
        }
        let consumed = resume_after.is_some_and(|after| entry.id <= after);
        if !consumed && last_id != Some(entry.id) {
            // Every version of `last_id` is consumed: a clean boundary.
            checkpoint_at_boundary(
                &mut checkpoint,
                &mut works,
                last_id,
                rows_scanned,
                false,
                progress,
            )?;
        }
        if !consumed {
            rows_scanned = rows_scanned.saturating_add(1);
            progress.scanned(1);
        }
        let exhausted = {
            let source = cursors[entry.src]
                .as_mut()
                .ok_or_else(|| Error::invariant("Search-LSM merge popped an inactive source"))?;
            if !consumed && last_id != Some(entry.id) {
                last_id = Some(entry.id);
                #[cfg(all(test, feature = "text-index"))]
                if text_scan_tests::reference_scan() {
                    observe_winner_reference(source, &mut works)?;
                } else {
                    observe_winner(source, entry.id, entry.lsn, &mut works)?;
                }
                #[cfg(not(all(test, feature = "text-index")))]
                observe_winner(source, entry.id, entry.lsn, &mut works)?;
            }
            source.cursor.advance()?;
            match source.cursor.peek() {
                Some((id, lsn)) => {
                    heap.push(Reverse(super::NodeHeapEntry {
                        id,
                        lsn,
                        src: entry.src,
                    }));
                    false
                }
                None => true,
            }
        };
        if exhausted {
            cursors[entry.src] = None;
            resident_input_bytes = resident_input_bytes.saturating_sub(plan[entry.src].size_bytes);
        }
    }

    // A long build (one that already checkpointed) also checkpoints the end
    // of its scan, so a stop during the final merge or the upload resumes
    // with only those left. A short one finishes as it always did.
    if checkpoint
        .as_ref()
        .is_some_and(|setup| setup.session.durable && !scan_already_complete)
    {
        checkpoint_at_boundary(
            &mut checkpoint,
            &mut works,
            last_id.or(resume_after),
            rows_scanned,
            true,
            progress,
        )?;
    }
    progress.scan_finished();
    let mut finished = works
        .into_iter()
        .filter_map(|work| work.finish(input_bytes, started).transpose())
        .collect::<Result<Vec<_>>>()?;
    for built in &mut finished {
        built.prepared.metrics.peak_resident_input_bytes = peak_resident_input_bytes;
    }
    // 3.6 c-t2b: a build abandoned without output (nothing to install)
    // would otherwise resume, and be abandoned again, on every pass.
    if finished.is_empty() {
        if let Some(job) = checkpoint
            .as_ref()
            .and_then(|setup| setup.session.durable_job())
        {
            progress.take_durable_jobs();
            if let Some(setup) = checkpoint.as_ref() {
                setup.session.block_on(job.discard());
            }
        }
    }
    Ok(finished)
}

#[cfg(not(any(feature = "vector-index", feature = "text-index")))]
#[allow(clippy::too_many_arguments)]
fn build_search_compactions_blocking(
    _manifest: &Manifest,
    selections: Vec<SearchCompactionSelection>,
    _plan: Vec<SearchNodeSourcePlan>,
    _bodies: tokio::sync::mpsc::Receiver<(usize, Bytes)>,
    _input_bytes: u64,
    _started: Instant,
    _progress: &crate::search_progress::BuildGuard,
    _checkpoint: Option<CheckpointSetup>,
    _skip: Vec<bool>,
) -> Result<Vec<BuiltSearchCompaction>> {
    if selections.is_empty() {
        Ok(Vec::new())
    } else {
        Err(Error::precondition(
            "physical Search-LSM compaction requires a search-index build feature",
        ))
    }
}

#[cfg(test)]
mod tests {
    #[cfg(any(feature = "vector-index", feature = "text-index"))]
    use std::ops::Range;
    #[cfg(any(feature = "vector-index", feature = "text-index"))]
    use std::sync::Arc;

    #[cfg(any(feature = "vector-index", feature = "text-index"))]
    use bytes::Bytes;
    use chrono::Utc;
    use namidb_core::{DataType, LabelDef, PropertyDef, SchemaBuilder};
    use uuid::Uuid;

    use super::*;
    use crate::fence::Epoch;
    use crate::manifest::{
        KindSpecificStats, SstLevel, VectorIndexDescriptor, VectorMetric, VectorQuantization,
    };
    use crate::search_lsm::{
        legacy_base_content_fingerprint, search_barrier_descriptor, CoverageDisposition,
        SearchCoverage, SearchSegmentFormat, SearchSegmentPayload, SearchSegmentStats,
        SearchStatValue,
    };

    fn descriptor(
        id: Uuid,
        kind: SstKind,
        scope: &str,
        min_lsn: u64,
        max_lsn: u64,
        rows: u64,
    ) -> SstDescriptor {
        SstDescriptor {
            id,
            kind,
            scope: scope.into(),
            level: SstLevel::L0,
            path: format!("sst/level0/{id}.body"),
            size_bytes: 100,
            row_count: rows,
            created_at: Utc::now(),
            min_key: [id.as_bytes()[15]; 16],
            max_key: [id.as_bytes()[15]; 16],
            min_lsn,
            max_lsn,
            schema_version_min: 0,
            schema_version_max: 0,
            property_stats: Vec::new(),
            kind_specific: match kind {
                SstKind::Nodes => KindSpecificStats::Nodes { tombstone_count: 0 },
                SstKind::VectorGraph => KindSpecificStats::VectorGraph {
                    dim: 2,
                    metric: "cosine".into(),
                    point_count: rows,
                    r: 8,
                    l_build: 16,
                    alpha: 1.2,
                    #[cfg(feature = "vector-index")]
                    entry_medoid: crate::sst::vector::v5::VECTOR_V5_KMEANS_LAYOUT,
                    #[cfg(not(feature = "vector-index"))]
                    entry_medoid: 0,
                },
                _ => unreachable!(),
            },
            bloom: None,
            unique_property_indices: Vec::new(),
            equality_property_indices: Vec::new(),
            composite_equality_indices: Vec::new(),
            label_index: None,
            node_locator: None,
            per_label_property_stats: Vec::new(),
            property_keys: None,
        }
    }

    fn delta(id: Uuid, event: u64, lsn: u64) -> SearchSegmentRef {
        SearchSegmentRef {
            sst_id: id,
            role: SearchSegmentRole::Delta,
            format: SearchSegmentFormat::VectorV6,
            payload: SearchSegmentPayload::Complete,
            event_ranges: vec![SearchEventRange::new(event, event + 1)],
            min_lsn: lsn,
            max_lsn: lsn,
            mutation_count: 1,
            live_payload_count: 1,
            suppress_count: 0,
            content_xxh3: lsn + 100,
            complete_filter_properties: Vec::new(),
            stats: SearchSegmentStats::Vector {
                live_count: SearchStatValue::Delta(1),
            },
            equal_lsn_conflict_count: 0,
        }
    }

    fn fixture() -> Manifest {
        let mut manifest = Manifest::empty(Epoch::ZERO, Uuid::now_v7());
        manifest.schema = SchemaBuilder::new()
            .label(LabelDef {
                name: "Doc".into(),
                properties: vec![PropertyDef::new(
                    "embedding",
                    DataType::FloatVector { dim: 2 },
                    false,
                )
                .unwrap()],
            })
            .unwrap()
            .build();
        manifest.vector_indexes.push(VectorIndexDescriptor {
            name: "doc_vec".into(),
            label: "Doc".into(),
            property: "embedding".into(),
            dim: 2,
            metric: VectorMetric::Cosine,
            r: 8,
            l_build: 16,
            alpha: 1.2,
            quantization: VectorQuantization::None,
        });

        let mut segments = Vec::new();
        let mut coverage = Vec::new();
        for event in 0..7u64 {
            let node = Uuid::from_u128(0x100 + u128::from(event));
            manifest.ssts.push(descriptor(
                node,
                SstKind::Nodes,
                "",
                event + 1,
                event + 1,
                1,
            ));
            if event == 3 {
                coverage.push(SearchCoverage {
                    node_sst_id: node,
                    node_sst_max_lsn: event + 1,
                    event_ranges: vec![SearchEventRange::new(event, event + 1)],
                    disposition: CoverageDisposition::ProvenEmpty {
                        classifier_version: 1,
                        before_after_digest: 33,
                    },
                });
                continue;
            }
            let segment_id = Uuid::from_u128(0x200 + u128::from(event));
            manifest.ssts.push(descriptor(
                segment_id,
                SstKind::VectorGraph,
                "doc_vec",
                event + 1,
                event + 1,
                1,
            ));
            segments.push(delta(segment_id, event, event + 1));
            coverage.push(SearchCoverage {
                node_sst_id: node,
                node_sst_max_lsn: event + 1,
                event_ranges: vec![SearchEventRange::new(event, event + 1)],
                disposition: CoverageDisposition::Segment,
            });
        }
        let barrier = Uuid::from_u128(0x300);
        let state = SearchLsmState {
            index_name: "doc_vec".into(),
            kind: SearchLsmKind::Vector,
            catalog_signature: crate::search_lsm::vector_catalog_signature(
                &manifest,
                &manifest.vector_indexes[0],
            ),
            generation_id: Uuid::from_u128(0x400),
            status: SearchLsmStatus::Active,
            next_event_seq: 7,
            base_frontier: None,
            segments,
            proven_empty_event_ranges: vec![SearchEventRange::new(3, 4)],
            coverage,
            compat_barrier_sst_id: Some(barrier),
            equal_lsn_conflict_count: 0,
            filters_omitted_over_cap: Vec::new(),
        };
        let barrier_body = crate::search_lsm::encode_search_barrier(&state).unwrap();
        manifest.ssts.push(search_barrier_descriptor(
            &state,
            barrier,
            SstLevel::L0,
            format!("sst/level0/{barrier}.slb"),
            barrier_body.len() as u64,
        ));
        manifest.search_lsm.push(state);
        validate_search_lsm(&manifest).unwrap();
        manifest
    }

    fn prepared(selection: SearchCompactionSelection) -> PreparedSearchCompaction {
        let id = Uuid::from_u128(0x500);
        let mut output_descriptor = descriptor(id, SstKind::VectorGraph, "doc_vec", 0, 7, 6);
        output_descriptor.level = SstLevel(1);
        let filters = Vec::new();
        let output_segment = SearchSegmentRef {
            sst_id: id,
            role: SearchSegmentRole::Base,
            format: SearchSegmentFormat::VectorV5Base,
            payload: SearchSegmentPayload::Complete,
            event_ranges: vec![SearchEventRange::new(0, 7)],
            min_lsn: 0,
            max_lsn: 7,
            mutation_count: 6,
            live_payload_count: 6,
            suppress_count: 0,
            content_xxh3: legacy_base_content_fingerprint(
                &output_descriptor,
                SearchSegmentFormat::VectorV5Base,
                &filters,
            ),
            complete_filter_properties: filters,
            stats: SearchSegmentStats::Vector {
                live_count: SearchStatValue::Absolute(6),
            },
            equal_lsn_conflict_count: 0,
        };
        PreparedSearchCompaction {
            selection,
            output: Some(PreparedSearchPayload {
                descriptor: output_descriptor,
                segment: output_segment,
            }),
            empty_proof_digest: None,
            metrics: SearchCompactionBuildMetrics::default(),
        }
    }

    fn prepared_delta(selection: SearchCompactionSelection) -> PreparedSearchCompaction {
        assert_eq!(selection.mode, SearchCompactionMode::DeltaRun);
        let id = Uuid::from_u128(0x501);
        let selected = &selection.captured_state.segments[selection.selected_segment_start..];
        let mutation_count = selected.iter().map(|segment| segment.mutation_count).sum();
        let live_payload_count = selected
            .iter()
            .map(|segment| segment.live_payload_count)
            .sum();
        let suppress_count = selected.iter().map(|segment| segment.suppress_count).sum();
        let min_lsn = selected
            .iter()
            .map(|segment| segment.min_lsn)
            .min()
            .unwrap();
        let max_lsn = selected
            .iter()
            .map(|segment| segment.max_lsn)
            .max()
            .unwrap();
        let mut output_descriptor = descriptor(
            id,
            SstKind::VectorGraph,
            "doc_vec",
            min_lsn,
            max_lsn,
            mutation_count,
        );
        output_descriptor.level = SstLevel(1);
        let output_segment = SearchSegmentRef {
            sst_id: id,
            role: SearchSegmentRole::Delta,
            format: SearchSegmentFormat::VectorV6,
            payload: SearchSegmentPayload::Complete,
            event_ranges: selection.selected_event_ranges.clone(),
            min_lsn,
            max_lsn,
            mutation_count,
            live_payload_count,
            suppress_count,
            content_xxh3: 0x501,
            complete_filter_properties: Vec::new(),
            stats: summed_delta_stats(&selection).unwrap(),
            equal_lsn_conflict_count: 0,
        };
        PreparedSearchCompaction {
            selection,
            output: Some(PreparedSearchPayload {
                descriptor: output_descriptor,
                segment: output_segment,
            }),
            empty_proof_digest: None,
            metrics: SearchCompactionBuildMetrics::default(),
        }
    }

    /// Active vector generation of plain deltas: `(size_bytes, rows)` each,
    /// oldest first, every delta created `age_secs` ago.
    fn sized_delta_fixture(deltas: &[(u64, u64)], age_secs: i64) -> Manifest {
        sized_delta_fixture_at(deltas, age_secs, 2)
    }

    /// [`sized_delta_fixture`] for an index of `dim` dimensions.
    fn sized_delta_fixture_at(deltas: &[(u64, u64)], age_secs: i64, dim: u32) -> Manifest {
        let mut manifest = fixture();
        manifest.schema = SchemaBuilder::new()
            .label(LabelDef {
                name: "Doc".into(),
                properties: vec![PropertyDef::new(
                    "embedding",
                    DataType::FloatVector { dim },
                    false,
                )
                .unwrap()],
            })
            .unwrap()
            .build();
        manifest.vector_indexes[0].dim = dim;
        manifest
            .ssts
            .retain(|descriptor| descriptor.kind != SstKind::VectorGraph);
        manifest
            .ssts
            .retain(|descriptor| descriptor.kind != SstKind::Nodes);
        manifest.search_lsm.clear();
        let created_at = Utc::now() - chrono::Duration::seconds(age_secs);
        let mut segments = Vec::new();
        let mut coverage = Vec::new();
        for (event, (size_bytes, rows)) in deltas.iter().enumerate() {
            let event = event as u64;
            let node = Uuid::from_u128(0x1000 + u128::from(event));
            manifest.ssts.push(descriptor(
                node,
                SstKind::Nodes,
                "",
                event + 1,
                event + 1,
                *rows,
            ));
            let segment_id = Uuid::from_u128(0x2000 + u128::from(event));
            let mut segment_descriptor = descriptor(
                segment_id,
                SstKind::VectorGraph,
                "doc_vec",
                event + 1,
                event + 1,
                *rows,
            );
            if let KindSpecificStats::VectorGraph {
                dim: descriptor_dim,
                ..
            } = &mut segment_descriptor.kind_specific
            {
                *descriptor_dim = dim;
            }
            // Sizes are given in MiB, above the small-delta floor.
            segment_descriptor.size_bytes = *size_bytes * 1024 * 1024;
            segment_descriptor.created_at = created_at;
            manifest.ssts.push(segment_descriptor);
            let mut segment = delta(segment_id, event, event + 1);
            segment.mutation_count = *rows;
            segment.live_payload_count = *rows;
            segment.stats = SearchSegmentStats::Vector {
                live_count: SearchStatValue::Delta(*rows as i64),
            };
            segments.push(segment);
            coverage.push(SearchCoverage {
                node_sst_id: node,
                node_sst_max_lsn: event + 1,
                event_ranges: vec![SearchEventRange::new(event, event + 1)],
                disposition: CoverageDisposition::Segment,
            });
        }
        let barrier = Uuid::from_u128(0x3000);
        let state = SearchLsmState {
            index_name: "doc_vec".into(),
            kind: SearchLsmKind::Vector,
            catalog_signature: crate::search_lsm::vector_catalog_signature(
                &manifest,
                &manifest.vector_indexes[0],
            ),
            generation_id: Uuid::from_u128(0x4000),
            status: SearchLsmStatus::Active,
            next_event_seq: deltas.len() as u64,
            base_frontier: None,
            segments,
            proven_empty_event_ranges: Vec::new(),
            coverage,
            compat_barrier_sst_id: Some(barrier),
            equal_lsn_conflict_count: 0,
            filters_omitted_over_cap: Vec::new(),
        };
        let barrier_body = crate::search_lsm::encode_search_barrier(&state).unwrap();
        manifest.ssts.push(search_barrier_descriptor(
            &state,
            barrier,
            SstLevel::L0,
            format!("sst/level0/{barrier}.slb"),
            barrier_body.len() as u64,
        ));
        manifest.search_lsm.push(state);
        validate_search_lsm(&manifest).unwrap();
        manifest
    }

    #[test]
    fn delta_runs_are_size_tiered_and_leave_large_consolidated_deltas_alone() {
        let policy = delta_policy(4, 24);
        // Three fresh flushes behind a large consolidated delta: not due.
        let manifest = sized_delta_fixture(&[(4_000, 40), (100, 1), (100, 1), (100, 1)], 0);
        assert!(select_search_compactions(&manifest, policy)
            .unwrap()
            .is_empty());

        // A fourth equal flush makes the run due; the large delta stays.
        let manifest =
            sized_delta_fixture(&[(4_000, 40), (100, 1), (100, 1), (100, 1), (100, 1)], 0);
        let selection = select_search_compactions(&manifest, policy)
            .unwrap()
            .remove(0);
        assert_eq!(selection.mode, SearchCompactionMode::DeltaRun);
        assert_eq!(selection.selected_segment_start, 1);
        assert_eq!(selection.selected_descriptors.len(), 4);

        // The merged output then waits for peers of its own size: the next
        // run of small flushes does not rewrite it...
        let manifest = sized_delta_fixture(
            &[(400, 4), (100, 1), (100, 1), (100, 1), (100, 1), (100, 1)],
            0,
        );
        let selection = select_search_compactions(&manifest, policy)
            .unwrap()
            .remove(0);
        assert_eq!(selection.selected_segment_start, 2);
        assert_eq!(selection.selected_descriptors.len(), 4);
        // ...and four outputs of one size merge into the next tier.
        let manifest = sized_delta_fixture(&[(400, 4), (400, 4), (400, 4), (400, 4)], 0);
        let selection = select_search_compactions(&manifest, policy)
            .unwrap()
            .remove(0);
        assert_eq!(selection.selected_segment_start, 0);
        assert_eq!(selection.selected_descriptors.len(), 4);
    }

    #[test]
    fn segment_pressure_merges_the_newest_deltas_whatever_their_sizes() {
        // Strictly growing sizes never form a tier...
        let sizes = [(9_000, 9), (5_000, 5), (3_000, 3), (1_000, 1)];
        let policy = delta_policy(4, 24);
        assert!(
            select_search_compactions(&sized_delta_fixture(&sizes, 0), policy)
                .unwrap()
                .is_empty()
        );
        // ...but at the pressure mark (2 x trigger) the newest run is merged.
        let many = [
            (90_000, 90),
            (50_000, 50),
            (30_000, 30),
            (17_000, 17),
            (9_000, 9),
            (5_000, 5),
            (3_000, 3),
            (1_000, 1),
        ];
        let selection = select_search_compactions(&sized_delta_fixture(&many, 0), policy)
            .unwrap()
            .remove(0);
        assert_eq!(selection.mode, SearchCompactionMode::DeltaRun);
        assert_eq!(selection.selected_segment_start, 4);
    }

    #[test]
    fn flat_vector_rows_fold_into_a_clustered_base() {
        let policy = SearchCompactionPolicy {
            vector_base_delta_rows: 1_000,
            vector_base_max_input_bytes: u64::MAX,
            ..delta_policy(4, 24)
        };
        // Below the row bound, a busy generation keeps its flat deltas.
        let manifest = sized_delta_fixture(&[(100, 300), (100, 300)], 0);
        assert!(select_search_compactions(&manifest, policy)
            .unwrap()
            .is_empty());
        // At the bound the deltas are rebuilt into the clustered base: every
        // query scans flat deltas in full.
        let manifest = sized_delta_fixture(&[(100, 600), (100, 600)], 0);
        let selection = select_search_compactions(&manifest, policy)
            .unwrap()
            .remove(0);
        assert_eq!(selection.mode, SearchCompactionMode::BasePrefix);
        // Not when the rebuild would read more Nodes bytes than memory allows.
        let tight = SearchCompactionPolicy {
            vector_base_max_input_bytes: 1,
            ..policy
        };
        assert!(select_search_compactions(&manifest, tight)
            .unwrap()
            .is_empty());
        // An idle generation folds a smaller tail too...
        let manifest = sized_delta_fixture(&[(100, 300), (100, 300)], 0);
        assert!(select_search_compactions(&manifest, policy)
            .unwrap()
            .is_empty());
        let idle = sized_delta_fixture(
            &[
                (100, VECTOR_BASE_IDLE_MIN_ROWS / 2),
                (100, VECTOR_BASE_IDLE_MIN_ROWS / 2),
            ],
            VECTOR_BASE_IDLE_SECS + 5,
        );
        let selection = select_search_compactions(
            &idle,
            SearchCompactionPolicy {
                vector_base_delta_rows: u64::MAX,
                vector_base_max_input_bytes: u64::MAX,
                ..policy
            },
        )
        .unwrap()
        .remove(0);
        assert_eq!(selection.mode, SearchCompactionMode::BasePrefix);
        // ...but not a few stray rows.
        let trickle = sized_delta_fixture(&[(100, 3), (100, 3)], VECTOR_BASE_IDLE_SECS + 5);
        assert!(select_search_compactions(&trickle, policy)
            .unwrap()
            .is_empty());
    }

    /// 3.8 W4 (ingest-stall fix 3): the rebuild row bound grows with the
    /// base, within the flat-tail cap.
    #[test]
    fn the_vector_rebuild_bound_grows_with_the_base_up_to_the_flat_tail_cap() {
        let policy = SearchCompactionPolicy {
            vector_base_delta_rows: 32 * 1024,
            vector_base_growth_percent: 25,
            vector_base_max_delta_rows: Some(128 * 1024),
            ..delta_policy(4, 24)
        };
        let due = |policy, base_rows| {
            vector_base_due_rows(policy, base_rows, vector_flat_tail_cap(policy, Some(768)))
        };
        assert_eq!(due(policy, 0), 32 * 1024);
        assert_eq!(due(policy, 100_000), 32 * 1024);
        assert_eq!(due(policy, 400_000), 100_000);
        assert_eq!(due(policy, 10_000_000), 128 * 1024);
        // 0 % is the 3.7 fixed bound.
        let fixed = SearchCompactionPolicy {
            vector_base_growth_percent: 0,
            ..policy
        };
        assert_eq!(due(fixed, 10_000_000), 32 * 1024);
        // An operator's larger fixed bound is kept above the cap.
        let raised = SearchCompactionPolicy {
            vector_base_delta_rows: 1 << 20,
            ..policy
        };
        assert_eq!(due(raised, 0), 1 << 20);
        assert_eq!(vector_flat_tail_cap(raised, Some(768)), 1 << 20);
    }

    /// rW45-2: by default the flat tail grows past the 3.7 bound only while
    /// the resident tail caches hold it with room to spare, at every
    /// dimension and cache size; it never goes below the 3.7 bound or above
    /// the 3.8 cap.
    #[cfg(feature = "vector-index")]
    #[test]
    fn the_default_flat_tail_cap_stays_within_the_resident_tail_caches() {
        use crate::sst::vector::v6::resident_tail_rows_within;
        // The default budgets: 64 MiB of codes, 128 MiB of decoded rows.
        let (codes, rows) = (64 << 20, 128 << 20);
        let cap = |dim, codes, rows| {
            default_vector_flat_tail_cap(Some(resident_tail_rows_within(dim, codes, rows)))
        };
        // 768 and 1024 dimensions keep the 3.7 bound (43,240 and 32,513
        // resident rows); 384 grows to 3/4 of its 85,598; 128 reaches the cap.
        assert_eq!(cap(1024, codes, rows), 32 * 1024);
        assert_eq!(cap(768, codes, rows), 32 * 1024);
        assert_eq!(cap(384, codes, rows), 64_198);
        assert_eq!(cap(128, codes, rows), 128 * 1024);
        // Larger budgets (NAMIDB_VECTOR_CODE_CACHE_BYTES,
        // NAMIDB_VECTOR_DELTA_EXACT_CACHE_BYTES) let a 768-dim tail grow.
        assert_eq!(cap(768, 2 * codes, 2 * rows), 64_860);
        assert_eq!(cap(768, 8 * codes, 8 * rows), 128 * 1024);
        // No resident rows, or no known dimension: the 3.7 bound.
        assert_eq!(cap(768, codes, 0), 32 * 1024);
        assert_eq!(default_vector_flat_tail_cap(None), 32 * 1024);
        for dim in [2, 8, 64, 128, 256, 384, 512, 768, 1024, 1536, 3072, 4096] {
            for scale in [0, 1, 2, 4, 16] {
                let resident = resident_tail_rows_within(dim, scale * codes, scale * rows);
                let derived = default_vector_flat_tail_cap(Some(resident));
                assert!(
                    (32 * 1024..=128 * 1024).contains(&derived),
                    "dim {dim} x{scale}: {derived}"
                );
                // Above the 3.7 bound only with room to spare in the caches.
                assert!(
                    derived == 32 * 1024
                        || derived * 100 <= resident * VECTOR_FLAT_TAIL_CACHE_PERCENT,
                    "dim {dim} x{scale}: cap {derived} of {resident} resident rows"
                );
            }
        }
    }

    /// rW45-2: with the default caches a 768-dim index keeps the 3.7 flat
    /// tail (43,240 rows fit the 128 MiB of decoded rows), so a busy tail of
    /// 40k rows makes its rebuild due even while writes are held back; the
    /// 3.8.0 W4 cap of 128Ki let it grow to 128Ki rows, past the caches,
    /// where every query re-scored the tail from pages (0.75 s p50). A 128-dim
    /// index still gets the larger tail W4 wanted, which its caches hold.
    #[cfg(feature = "vector-index")]
    #[test]
    fn a_busy_flat_tail_never_outgrows_the_default_tail_caches() {
        let defaults = SearchCompactionPolicy {
            vector_base_delta_rows: DEFAULT_SEARCH_LSM_VECTOR_BASE_DELTA_ROWS,
            vector_base_growth_percent: DEFAULT_SEARCH_LSM_VECTOR_BASE_GROWTH_PERCENT,
            vector_base_max_delta_rows: None,
            vector_base_max_input_bytes: u64::MAX,
            ..delta_policy(4, 24)
        }
        .under_write_pressure(true);
        let due = |dim, rows: u64| {
            let tail = sized_delta_fixture_at(&[(100, rows / 2), (100, rows - rows / 2)], 0, dim);
            select_search_compactions(&tail, defaults)
                .unwrap()
                .iter()
                .any(|selection| selection.mode == SearchCompactionMode::BasePrefix)
        };
        assert!(!due(768, 30_000));
        assert!(due(768, 40_000), "a 768-dim tail past the 3.7 bound");
        assert!(due(1024, 33_000), "a 1024-dim tail past the 3.7 bound");
        assert!(!due(128, 120_000), "a 128-dim tail the caches hold");
        assert!(due(128, 132_000));
    }

    /// Without the vector index the flat tail keeps the 3.7 bound unless an
    /// operator sets the cap.
    #[cfg(not(feature = "vector-index"))]
    #[test]
    fn without_the_vector_index_the_flat_tail_keeps_the_3_7_bound() {
        let derived = SearchCompactionPolicy {
            vector_base_delta_rows: 32 * 1024,
            vector_base_max_delta_rows: None,
            ..delta_policy(4, 24)
        };
        for dim in [None, Some(8), Some(128), Some(768)] {
            assert_eq!(vector_flat_tail_cap(derived, dim), 32 * 1024);
            let set = SearchCompactionPolicy {
                vector_base_max_delta_rows: Some(50_000),
                ..derived
            };
            assert_eq!(vector_flat_tail_cap(set, dim), 50_000);
        }
    }

    /// rW45-2: a manifest that no longer lists a vector segment (merged away
    /// by a compaction) releases its resident codes and rows at once, so the
    /// tail caches are not held by dead entries until they idle out.
    #[cfg(feature = "vector-index")]
    #[test]
    fn merged_away_vector_segments_leave_the_tail_caches_at_install() {
        use crate::sst::vector::v6::{has_resident_codes, install_resident_codes_for_tests};
        let before = sized_delta_fixture(&[(1, 100), (1, 100), (1, 100)], 0);
        let ids: Vec<Uuid> = before.search_lsm[0]
            .segments
            .iter()
            .map(|segment| segment.sst_id)
            .collect();
        // The fixture's segment ids are not used by any reader test, so the
        // process-wide cache holds them only for this test.
        let mut after = before.clone();
        after.search_lsm[0].segments.truncate(1);
        for id in &ids {
            install_resident_codes_for_tests(*id, 10, 20);
        }
        crate::ingest::forget_retired_vector_segments(&before, &after);
        assert!(has_resident_codes(ids[0]), "a live segment keeps its codes");
        assert!(!has_resident_codes(ids[1]));
        assert!(!has_resident_codes(ids[2]));
        // A query still reading the old manifest does not install them again.
        install_resident_codes_for_tests(ids[1], 10, 20);
        assert!(!has_resident_codes(ids[1]));
        // A manifest change that retires nothing forgets nothing.
        crate::ingest::forget_retired_vector_segments(&after, &after);
        assert!(has_resident_codes(ids[0]));
        crate::ingest::forget_retired_vector_segments(
            &after,
            &Manifest::empty(Epoch::ZERO, Uuid::nil()),
        );
        assert!(
            !has_resident_codes(ids[0]),
            "a dropped index forgets them all"
        );
    }

    /// rW45-2: the derived cap follows the index's dimension; an explicit
    /// `NAMIDB_SEARCH_LSM_VECTOR_BASE_MAX_DELTA_ROWS` wins over it at every
    /// dimension (still never below the fixed row bound).
    #[cfg(feature = "vector-index")]
    #[test]
    fn an_explicit_flat_tail_cap_wins_over_the_derived_one() {
        let derived = SearchCompactionPolicy {
            vector_base_delta_rows: 32 * 1024,
            vector_base_growth_percent: 25,
            vector_base_max_delta_rows: None,
            ..delta_policy(4, 24)
        };
        let resident = |dim| default_vector_flat_tail_cap(resident_tail_rows(dim));
        for dim in [8, 128, 768, 1024] {
            assert_eq!(vector_flat_tail_cap(derived, Some(dim)), resident(dim));
        }
        assert_eq!(vector_flat_tail_cap(derived, None), 32 * 1024);
        for explicit in [50_000, 128 * 1024, 1 << 20] {
            let set = SearchCompactionPolicy {
                vector_base_max_delta_rows: Some(explicit),
                ..derived
            };
            for dim in [None, Some(8), Some(128), Some(768), Some(1024)] {
                assert_eq!(vector_flat_tail_cap(set, dim), explicit);
            }
        }
        let below = SearchCompactionPolicy {
            vector_base_max_delta_rows: Some(1_000),
            ..derived
        };
        assert_eq!(vector_flat_tail_cap(below, Some(8)), 32 * 1024);

        // Through planning, under write pressure (only the cap fires there):
        // the fixture's 2-dim index derives the 128Ki cap, so a 120k-row
        // tail waits; an explicit 100k cap makes the rebuild due.
        let pressed = SearchCompactionPolicy {
            vector_base_max_input_bytes: u64::MAX,
            ..derived
        }
        .under_write_pressure(true);
        let tail = sized_delta_fixture(&[(100, 60_000), (100, 60_000)], 0);
        assert_eq!(vector_index_dim(&tail, &tail.search_lsm[0]), Some(2));
        let base_selected = |policy| {
            select_search_compactions(&tail, policy)
                .unwrap()
                .iter()
                .any(|selection| selection.mode == SearchCompactionMode::BasePrefix)
        };
        assert!(!base_selected(pressed));
        assert!(base_selected(SearchCompactionPolicy {
            vector_base_max_delta_rows: Some(100_000),
            ..pressed
        }));
    }

    /// 3.8 W4 (ingest-stall fix 2): under write pressure the row bound and
    /// the idle rule wait; the flat-tail cap does not.
    #[test]
    fn write_pressure_defers_opportunistic_vector_rebuilds_but_not_the_cap() {
        let policy = SearchCompactionPolicy {
            vector_base_delta_rows: 500,
            vector_base_max_delta_rows: Some(1_000),
            vector_base_max_input_bytes: u64::MAX,
            ..delta_policy(4, 24)
        };
        let pressed = policy.under_write_pressure(true);
        let base_selected = |manifest: &Manifest, policy| {
            select_search_compactions(manifest, policy)
                .unwrap()
                .iter()
                .any(|selection| selection.mode == SearchCompactionMode::BasePrefix)
        };
        // Past the row bound, below the cap: due, but not under pressure.
        let busy = sized_delta_fixture(&[(100, 300), (100, 300)], 0);
        assert!(base_selected(&busy, policy));
        assert!(!base_selected(&busy, pressed));
        // At the cap: due under pressure too.
        let capped = sized_delta_fixture(&[(100, 600), (100, 600)], 0);
        assert!(base_selected(&capped, pressed));
        // An idle tail is not idle while writes are held back.
        let relaxed = SearchCompactionPolicy {
            vector_base_delta_rows: u64::MAX,
            ..policy
        };
        let idle = sized_delta_fixture(
            &[
                (100, VECTOR_BASE_IDLE_MIN_ROWS / 2),
                (100, VECTOR_BASE_IDLE_MIN_ROWS / 2),
            ],
            VECTOR_BASE_IDLE_SECS + 5,
        );
        assert!(base_selected(&idle, relaxed));
        assert!(!base_selected(&idle, relaxed.under_write_pressure(true)));
    }

    #[test]
    #[cfg(feature = "vector-index")]
    fn a_base_built_before_kmeans_splits_is_rebuilt_once() {
        let policy = delta_policy(6, 8);
        let mut manifest = compacted_single_base_fixture();
        assert!(select_search_compactions(&manifest, policy)
            .unwrap()
            .is_empty());
        let base = manifest.search_lsm[0].segments[0].sst_id;
        let untag = |manifest: &mut Manifest, metric: &str| {
            let descriptor = manifest
                .ssts
                .iter_mut()
                .find(|descriptor| descriptor.id == base)
                .unwrap();
            descriptor.kind_specific = KindSpecificStats::VectorGraph {
                dim: 2,
                metric: metric.into(),
                point_count: descriptor.row_count,
                r: 8,
                l_build: 16,
                alpha: 1.2,
                entry_medoid: 0,
            };
            let descriptor = descriptor.clone();
            let segment = &mut manifest.search_lsm[0].segments[0];
            if matches!(segment.format, SearchSegmentFormat::VectorV5Base) {
                segment.content_xxh3 = crate::search_lsm::legacy_base_content_fingerprint(
                    &descriptor,
                    segment.format,
                    &segment.complete_filter_properties,
                );
            }
        };
        untag(&mut manifest, "cosine");
        let selection = select_search_compactions(&manifest, policy)
            .unwrap()
            .remove(0);
        assert_eq!(selection.mode, SearchCompactionMode::BasePrefix);
        // Within the same input bound as any vector rebuild.
        let tight = SearchCompactionPolicy {
            vector_base_max_input_bytes: 1,
            ..policy
        };
        assert!(select_search_compactions(&manifest, tight)
            .unwrap()
            .is_empty());
        // Dot-product bases keep direction splits and are left alone.
        untag(&mut manifest, "dot");
        let state = &manifest.search_lsm[0];
        let descriptors: Vec<SstDescriptor> = state
            .segments
            .iter()
            .map(|segment| {
                manifest
                    .ssts
                    .iter()
                    .find(|descriptor| descriptor.id == segment.sst_id)
                    .unwrap()
                    .clone()
            })
            .collect();
        assert!(!vector_base_layout_stale(state, &descriptors));
        untag(&mut manifest, "euclidean");
        let state = &manifest.search_lsm[0];
        let descriptors: Vec<SstDescriptor> = state
            .segments
            .iter()
            .map(|segment| {
                manifest
                    .ssts
                    .iter()
                    .find(|descriptor| descriptor.id == segment.sst_id)
                    .unwrap()
                    .clone()
            })
            .collect();
        assert!(vector_base_layout_stale(state, &descriptors));
    }

    #[cfg(feature = "vector-index")]
    #[test]
    fn a_base_opened_without_a_rabitq_section_is_rebuilt_within_the_memory_gate() {
        let policy = delta_policy(6, 8);
        let mut manifest = compacted_single_base_fixture();
        // The registry is process-wide: give this base an object name no
        // other test shares, so marking it cannot leak into fixtures that
        // run in parallel.
        let base = manifest.search_lsm[0].segments[0].sst_id;
        let path = format!(
            "sst/level1/{}-vector-graph-rabitq-backfill.vg",
            Uuid::new_v4().simple()
        );
        for descriptor in &mut manifest.ssts {
            if descriptor.id == base {
                descriptor.path = path.clone();
            }
        }
        // A legacy base binds its descriptor by fingerprint.
        let segment = &manifest.search_lsm[0].segments[0];
        if validate_search_lsm(&manifest).is_err() {
            let descriptor = manifest.ssts.iter().find(|d| d.id == base).unwrap();
            let fingerprint = legacy_base_content_fingerprint(
                descriptor,
                segment.format,
                &segment.complete_filter_properties,
            );
            manifest.search_lsm[0].segments[0].content_xxh3 = fingerprint;
        }
        validate_search_lsm(&manifest).unwrap();
        assert!(select_search_compactions(&manifest, policy)
            .unwrap()
            .is_empty());
        assert_eq!(
            manifest.search_lsm[0].segments[0].format,
            SearchSegmentFormat::VectorV5Base
        );
        // The read path records a base it opened without the section.
        crate::sst::vector::v5::note_base_without_rabitq(&format!("ns-prefix/{path}"));
        let selection = select_search_compactions(&manifest, policy)
            .unwrap()
            .remove(0);
        assert_eq!(selection.mode, SearchCompactionMode::BasePrefix);
        assert_eq!(selection.selected_segment_start, 0);
        // The same input bound as any vector rebuild applies.
        let tight = SearchCompactionPolicy {
            vector_base_max_input_bytes: 1,
            ..policy
        };
        assert!(select_search_compactions(&manifest, tight)
            .unwrap()
            .is_empty());
        // Another base (e.g. the rebuilt one) is not affected.
        assert!(!crate::sst::vector::v5::base_lacks_rabitq(&format!(
            "sst/level1/{}-vector-graph-rabitq-backfill.vg",
            Uuid::new_v4().simple()
        )));
    }

    fn delta_policy(trigger: usize, hard_cap: usize) -> SearchCompactionPolicy {
        SearchCompactionPolicy {
            delta_trigger_segments: trigger,
            hard_segment_cap: hard_cap,
            base_compact_bytes: u64::MAX,
            base_stale_percent: u64::MAX,
            force_base: false,
            vector_base_delta_rows: u64::MAX,
            vector_base_max_input_bytes: u64::MAX,
            vector_base_growth_percent: 0,
            vector_base_max_delta_rows: Some(u64::MAX),
            write_pressure: false,
        }
    }

    fn base_policy(trigger: usize, hard_cap: usize) -> SearchCompactionPolicy {
        SearchCompactionPolicy {
            force_base: true,
            ..delta_policy(trigger, hard_cap)
        }
    }

    fn compacted_single_base_fixture() -> Manifest {
        let basis = fixture();
        let selection = select_search_compactions(&basis, base_policy(6, 8))
            .unwrap()
            .remove(0);
        let prepared = prepared(selection);
        let rebased =
            rebase_prepared_search_compaction(&basis, &prepared, &basis.search_lsm[0]).unwrap();
        let selected = prepared.selection.selected_ids().collect::<HashSet<_>>();
        let output_descriptor = prepared.output.as_ref().unwrap().descriptor.clone();
        let mut projected = basis;
        projected
            .ssts
            .retain(|descriptor| !selected.contains(&descriptor.id));
        projected.ssts.push(output_descriptor);
        projected.search_lsm[0] = rebased;
        validate_search_lsm(&projected).unwrap();
        projected
    }

    fn two_delta_fixture() -> Manifest {
        let mut manifest = fixture();
        let state = &manifest.search_lsm[0];
        let keep = state.segments[..2]
            .iter()
            .map(|segment| segment.sst_id)
            .chain(
                state.coverage[..2]
                    .iter()
                    .map(|coverage| coverage.node_sst_id),
            )
            .chain(state.compat_barrier_sst_id)
            .collect::<HashSet<_>>();
        manifest
            .ssts
            .retain(|descriptor| keep.contains(&descriptor.id));
        let state = &mut manifest.search_lsm[0];
        state.segments.truncate(2);
        state.coverage.truncate(2);
        state.proven_empty_event_ranges.clear();
        state.next_event_seq = 2;
        validate_search_lsm(&manifest).unwrap();
        manifest
    }

    #[test]
    fn env_segment_policy_rejects_one_and_every_accepted_default_can_progress() {
        for name in [SEARCH_LSM_MAX_SEGMENTS_ENV, SEARCH_LSM_COMPACT_SEGMENTS_ENV] {
            assert!(parse_segment_value(name, "0").is_err());
            assert!(parse_segment_value(name, "1").is_err());
            assert_eq!(parse_segment_value(name, " 2 ").unwrap(), 2);
            assert_eq!(
                parse_segment_value(name, "999").unwrap(),
                MAX_ACTIVE_SEARCH_SEGMENTS
            );
            assert!(parse_segment_value(name, "many").is_err());
        }
        for hard_cap in MIN_SEARCH_LSM_SEGMENTS..=MAX_ACTIVE_SEARCH_SEGMENTS {
            let trigger = default_delta_trigger(hard_cap);
            assert!(
                (MIN_SEARCH_LSM_SEGMENTS..=hard_cap).contains(&trigger),
                "cap {hard_cap} produced trigger {trigger}"
            );
        }
    }

    #[cfg(any(feature = "vector-index", feature = "text-index"))]
    #[derive(Debug)]
    struct MemoryVersionSource {
        body: Bytes,
    }

    #[cfg(any(feature = "vector-index", feature = "text-index"))]
    #[async_trait::async_trait]
    impl SearchVersionRangeSource for MemoryVersionSource {
        async fn read_range(&self, range: Range<u64>) -> Result<Bytes> {
            let start = usize::try_from(range.start).unwrap();
            let end = usize::try_from(range.end).unwrap();
            self.body
                .get(start..end)
                .map(Bytes::copy_from_slice)
                .ok_or_else(|| Error::invariant("test version range is out of bounds"))
        }
    }

    #[cfg(any(feature = "vector-index", feature = "text-index"))]
    async fn version_reader(records: Vec<SearchVersionRecord>) -> SearchVersionTableReader {
        let (body, reference) =
            crate::sst::search_delta::encode_search_version_table(records).unwrap();
        SearchVersionTableReader::open(Arc::new(MemoryVersionSource { body }), reference)
            .await
            .unwrap()
    }

    #[cfg(any(feature = "vector-index", feature = "text-index"))]
    #[tokio::test]
    async fn version_run_merge_keeps_highest_lsn_and_rejects_equal_lsn_conflict() {
        let first = version_reader(vec![
            SearchVersionRecord::live(1_u128.to_be_bytes(), 10, 101, 0),
            SearchVersionRecord::suppress(
                2_u128.to_be_bytes(),
                30,
                crate::sst::search_delta::search_suppress_fingerprint(),
            ),
        ])
        .await;
        let second = version_reader(vec![
            SearchVersionRecord::live(1_u128.to_be_bytes(), 20, 202, 7),
            SearchVersionRecord::live(3_u128.to_be_bytes(), 40, 303, 8),
        ])
        .await;
        let mut merge = VersionRunMerge::open(vec![&first, &second]).await.unwrap();
        let winners = merge.next_batch(8).await.unwrap();
        assert_eq!(winners.len(), 3);
        assert_eq!(winners[0].node_id, 1_u128.to_be_bytes());
        assert_eq!(winners[0].lsn, 20);
        assert_eq!(winners[0].payload_fingerprint, 202);
        assert_eq!(winners[1].node_id, 2_u128.to_be_bytes());
        assert_eq!(winners[2].node_id, 3_u128.to_be_bytes());
        assert_eq!(merge.input_rows(), 4);
        assert_eq!(merge.touched_rows(), 3);
        assert!(merge.next_batch(8).await.unwrap().is_empty());

        let conflict_left = version_reader(vec![SearchVersionRecord::live(
            9_u128.to_be_bytes(),
            55,
            1,
            0,
        )])
        .await;
        let conflict_right = version_reader(vec![SearchVersionRecord::live(
            9_u128.to_be_bytes(),
            55,
            2,
            0,
        )])
        .await;
        let mut conflict = VersionRunMerge::open(vec![&conflict_left, &conflict_right])
            .await
            .unwrap();
        let error = conflict.next_batch(1).await.unwrap_err();
        assert!(matches!(error, Error::Corrupted { .. }));
    }

    #[test]
    fn selection_triggers_before_cap_and_is_deterministic() {
        let manifest = fixture();
        let policy = delta_policy(6, 8);
        let first = select_search_compactions(&manifest, policy).unwrap();
        let second = select_search_compactions(&manifest, policy).unwrap();
        assert_eq!(first, second);
        assert_eq!(first.len(), 1);
        assert_eq!(first[0].mode, SearchCompactionMode::DeltaRun);
        assert_eq!(first[0].selected_segment_start, 0);
        assert_eq!(first[0].selected_descriptors.len(), 6);
        assert_eq!(
            first[0].selected_event_ranges,
            vec![SearchEventRange::new(0, 3), SearchEventRange::new(4, 7)]
        );
        assert_ne!(first[0].captured_coverage_digest, 0);
        assert!(search_compaction_needed(&manifest, policy));

        let later = delta_policy(7, 8);
        assert!(select_search_compactions(&manifest, later)
            .unwrap()
            .is_empty());
        assert!(!search_compaction_needed(&manifest, later));

        let forced = select_search_compactions(&manifest, base_policy(6, 8))
            .unwrap()
            .remove(0);
        assert_eq!(forced.mode, SearchCompactionMode::BasePrefix);
        assert_eq!(
            forced.selected_event_ranges,
            vec![SearchEventRange::new(0, 7)]
        );
    }

    #[test]
    fn cap_two_has_progress_for_base_tail_and_delta_only_states() {
        let mut base_tail = compacted_single_base_fixture();
        let node = Uuid::from_u128(0x107);
        let segment = Uuid::from_u128(0x207);
        base_tail
            .ssts
            .push(descriptor(node, SstKind::Nodes, "", 8, 8, 1));
        base_tail.ssts.push(descriptor(
            segment,
            SstKind::VectorGraph,
            "doc_vec",
            8,
            8,
            1,
        ));
        base_tail.search_lsm[0].segments.push(delta(segment, 7, 8));
        base_tail.search_lsm[0].coverage.push(SearchCoverage {
            node_sst_id: node,
            node_sst_max_lsn: 8,
            event_ranges: vec![SearchEventRange::new(7, 8)],
            disposition: CoverageDisposition::Segment,
        });
        base_tail.search_lsm[0].next_event_seq = 8;
        validate_search_lsm(&base_tail).unwrap();

        let policy = delta_policy(2, 2);
        let base_selection = select_search_compactions(&base_tail, policy)
            .unwrap()
            .remove(0);
        assert_eq!(base_selection.mode, SearchCompactionMode::BasePrefix);

        let deltas = two_delta_fixture();
        let delta_selection = select_search_compactions(&deltas, policy)
            .unwrap()
            .remove(0);
        assert_eq!(delta_selection.mode, SearchCompactionMode::DeltaRun);
        assert_eq!(delta_selection.selected_segment_start, 0);
        assert_eq!(delta_selection.selected_descriptors.len(), 2);
    }

    #[test]
    fn shadow_segment_forces_base_repair_and_complete_singleton_stays_idle() {
        let mut manifest = compacted_single_base_fixture();
        manifest.search_lsm[0].segments[0].payload = SearchSegmentPayload::ShadowOnly;
        validate_search_lsm(&manifest).unwrap();

        let policy = delta_policy(2, 8);
        let repair = select_search_compactions(&manifest, policy)
            .unwrap()
            .remove(0);
        assert_eq!(repair.mode, SearchCompactionMode::BasePrefix);
        assert_eq!(repair.selected_segment_start, 0);

        manifest.search_lsm[0].segments[0].payload = SearchSegmentPayload::Complete;
        validate_search_lsm(&manifest).unwrap();
        assert!(select_search_compactions(&manifest, policy)
            .unwrap()
            .is_empty());
    }

    #[test]
    fn delta_bytes_rebuild_once_even_when_base_is_large_or_forced() {
        let mut manifest = fixture();
        let state = &mut manifest.search_lsm[0];
        state.segments[0].role = SearchSegmentRole::Base;
        state.segments[0].format = SearchSegmentFormat::VectorV5Base;
        state.segments[0].stats = SearchSegmentStats::Vector {
            live_count: SearchStatValue::Absolute(1),
        };
        state.base_frontier = Some(1);
        for segment in &mut state.segments[1..] {
            // Repeated updates of the same singleton retain membership.
            segment.stats = SearchSegmentStats::Vector {
                live_count: SearchStatValue::Delta(0),
            };
        }
        let base_id = state.segments[0].sst_id;
        let base_descriptor = manifest
            .ssts
            .iter_mut()
            .find(|descriptor| descriptor.id == base_id)
            .unwrap();
        base_descriptor.level = SstLevel(1);
        base_descriptor.row_count = 1;
        if let KindSpecificStats::VectorGraph { point_count, .. } =
            &mut base_descriptor.kind_specific
        {
            *point_count = 1;
        }
        state.segments[0].content_xxh3 = legacy_base_content_fingerprint(
            base_descriptor,
            SearchSegmentFormat::VectorV5Base,
            &[],
        );
        validate_search_lsm(&manifest).unwrap();

        let policy = SearchCompactionPolicy {
            delta_trigger_segments: 3,
            hard_segment_cap: 6,
            base_compact_bytes: 50,
            base_stale_percent: u64::MAX,
            force_base: false,
            vector_base_delta_rows: u64::MAX,
            vector_base_max_input_bytes: u64::MAX,
            vector_base_growth_percent: 0,
            vector_base_max_delta_rows: Some(u64::MAX),
            write_pressure: false,
        };
        let selection = select_search_compactions(&manifest, policy)
            .unwrap()
            .remove(0);
        assert_eq!(selection.mode, SearchCompactionMode::BasePrefix);

        let id = Uuid::from_u128(0x502);
        let mut output_descriptor = descriptor(id, SstKind::VectorGraph, "doc_vec", 0, 7, 1);
        output_descriptor.level = SstLevel(1);
        // Deliberately larger than the byte threshold: only delta debt, never a
        // healthy base's own size, may schedule another BasePrefix.
        output_descriptor.size_bytes = policy.base_compact_bytes + 1;
        let output_segment = SearchSegmentRef {
            sst_id: id,
            role: SearchSegmentRole::Base,
            format: SearchSegmentFormat::VectorV5Base,
            payload: SearchSegmentPayload::Complete,
            event_ranges: vec![SearchEventRange::new(0, 7)],
            min_lsn: 0,
            max_lsn: 7,
            mutation_count: 1,
            live_payload_count: 1,
            suppress_count: 0,
            content_xxh3: legacy_base_content_fingerprint(
                &output_descriptor,
                SearchSegmentFormat::VectorV5Base,
                &[],
            ),
            complete_filter_properties: Vec::new(),
            stats: SearchSegmentStats::Vector {
                live_count: SearchStatValue::Absolute(1),
            },
            equal_lsn_conflict_count: 0,
        };
        let prepared = PreparedSearchCompaction {
            selection,
            output: Some(PreparedSearchPayload {
                descriptor: output_descriptor.clone(),
                segment: output_segment,
            }),
            empty_proof_digest: None,
            metrics: SearchCompactionBuildMetrics::default(),
        };
        let rebased =
            rebase_prepared_search_compaction(&manifest, &prepared, &manifest.search_lsm[0])
                .unwrap();
        assert_eq!(rebased.segments.len(), 1);
        assert_eq!(rebased.segments[0].live_payload_count, 1);

        let selected = prepared.selection.selected_ids().collect::<HashSet<_>>();
        let mut projected = manifest;
        projected
            .ssts
            .retain(|descriptor| !selected.contains(&descriptor.id));
        projected.ssts.push(output_descriptor);
        projected.search_lsm[0] = rebased;
        validate_search_lsm(&projected).unwrap();
        assert!(select_search_compactions(&projected, policy)
            .unwrap()
            .is_empty());
        assert!(select_search_compactions(
            &projected,
            SearchCompactionPolicy {
                force_base: true,
                ..policy
            }
        )
        .unwrap()
        .is_empty());
    }

    #[test]
    fn cas_rebase_preserves_append_and_rejects_generation_or_input_drift() {
        let basis = fixture();
        let selection = select_search_compactions(&basis, base_policy(6, 8))
            .unwrap()
            .remove(0);
        let prepared = prepared(selection);

        let mut current = basis.clone();
        let node = Uuid::from_u128(0x107);
        let segment = Uuid::from_u128(0x207);
        current
            .ssts
            .push(descriptor(node, SstKind::Nodes, "", 8, 8, 1));
        current.ssts.push(descriptor(
            segment,
            SstKind::VectorGraph,
            "doc_vec",
            8,
            8,
            1,
        ));
        current.search_lsm[0].segments.push(delta(segment, 7, 8));
        current.search_lsm[0].coverage.push(SearchCoverage {
            node_sst_id: node,
            node_sst_max_lsn: 8,
            event_ranges: vec![SearchEventRange::new(7, 8)],
            disposition: CoverageDisposition::Segment,
        });
        current.search_lsm[0].next_event_seq = 8;

        let rebased =
            rebase_prepared_search_compaction(&current, &prepared, &current.search_lsm[0]).unwrap();
        assert_eq!(rebased.next_event_seq, 8);
        assert_eq!(rebased.base_frontier, Some(7));
        assert_eq!(rebased.segments.len(), 2);
        assert_eq!(
            rebased.segments[0],
            prepared.output.as_ref().unwrap().segment
        );
        assert_eq!(rebased.segments[1].sst_id, segment);
        assert!(rebased.proven_empty_event_ranges.is_empty());
        assert!(matches!(
            rebased.coverage[3].disposition,
            CoverageDisposition::Segment
        ));
        assert_eq!(rebased.coverage.last().unwrap().node_sst_id, node);

        let mut generation_drift = current.clone();
        generation_drift.search_lsm[0].generation_id = Uuid::now_v7();
        assert!(rebase_prepared_search_compaction(
            &generation_drift,
            &prepared,
            &generation_drift.search_lsm[0],
        )
        .is_err());

        let mut input_drift = current;
        let selected = prepared.selection.selected_descriptors[0].id;
        input_drift
            .ssts
            .iter_mut()
            .find(|descriptor| descriptor.id == selected)
            .unwrap()
            .size_bytes += 1;
        assert!(rebase_prepared_search_compaction(
            &input_drift,
            &prepared,
            &input_drift.search_lsm[0],
        )
        .is_err());
    }

    #[test]
    fn delta_rebase_replaces_only_tail_and_preserves_concurrent_append() {
        let basis = fixture();
        let selection = select_search_compactions(&basis, delta_policy(3, 8))
            .unwrap()
            .remove(0);
        assert_eq!(selection.mode, SearchCompactionMode::DeltaRun);
        assert_eq!(selection.selected_segment_start, 3);
        assert_eq!(
            selection.selected_event_ranges,
            vec![SearchEventRange::new(4, 7)]
        );
        let prepared = prepared_delta(selection);

        let mut current = basis;
        let node = Uuid::from_u128(0x107);
        let segment = Uuid::from_u128(0x207);
        current
            .ssts
            .push(descriptor(node, SstKind::Nodes, "", 8, 8, 1));
        current.ssts.push(descriptor(
            segment,
            SstKind::VectorGraph,
            "doc_vec",
            8,
            8,
            1,
        ));
        current.search_lsm[0].segments.push(delta(segment, 7, 8));
        current.search_lsm[0].coverage.push(SearchCoverage {
            node_sst_id: node,
            node_sst_max_lsn: 8,
            event_ranges: vec![SearchEventRange::new(7, 8)],
            disposition: CoverageDisposition::Segment,
        });
        current.search_lsm[0].next_event_seq = 8;

        let rebased =
            rebase_prepared_search_compaction(&current, &prepared, &current.search_lsm[0]).unwrap();
        assert_eq!(
            &rebased.segments[..3],
            &prepared.selection.captured_state.segments[..3]
        );
        assert_eq!(
            rebased.segments[3],
            prepared.output.as_ref().unwrap().segment
        );
        assert_eq!(rebased.segments[4].sst_id, segment);
        assert_eq!(rebased.next_event_seq, 8);
        assert_eq!(rebased.base_frontier, None);
        assert_eq!(
            rebased.proven_empty_event_ranges,
            vec![SearchEventRange::new(3, 4)]
        );
    }

    #[test]
    fn empty_delta_requires_zero_stats_and_rewrites_only_owned_coverage() {
        let mut basis = fixture();
        // The two selected physical deltas have an exact net-zero signed
        // contribution. This exercises the metadata proof path independently
        // of the physical builder's ability to elide every reconciled winner.
        basis.search_lsm[0].segments[4].stats = SearchSegmentStats::Vector {
            live_count: SearchStatValue::Delta(-1),
        };
        validate_search_lsm(&basis).unwrap();
        let selection = select_search_compactions(&basis, delta_policy(2, 8))
            .unwrap()
            .remove(0);
        assert_eq!(
            summed_delta_stats(&selection).unwrap(),
            SearchSegmentStats::Vector {
                live_count: SearchStatValue::Delta(0)
            }
        );
        let prepared = PreparedSearchCompaction {
            selection,
            output: None,
            empty_proof_digest: Some(0x000d_311a),
            metrics: SearchCompactionBuildMetrics::default(),
        };
        let rebased =
            rebase_prepared_search_compaction(&basis, &prepared, &basis.search_lsm[0]).unwrap();
        assert_eq!(rebased.segments.len(), 4);
        assert_eq!(
            rebased.proven_empty_event_ranges,
            vec![SearchEventRange::new(3, 4), SearchEventRange::new(5, 7)]
        );
        for coverage in &rebased.coverage[..5] {
            if coverage.event_ranges == [SearchEventRange::new(3, 4)] {
                assert!(matches!(
                    coverage.disposition,
                    CoverageDisposition::ProvenEmpty {
                        classifier_version: 1,
                        ..
                    }
                ));
            } else {
                assert_eq!(coverage.disposition, CoverageDisposition::Segment);
            }
        }
        for coverage in &rebased.coverage[5..] {
            assert_eq!(
                coverage.disposition,
                CoverageDisposition::ProvenEmpty {
                    classifier_version: EMPTY_DELTA_CLASSIFIER_VERSION,
                    before_after_digest: 0x000d_311a,
                }
            );
        }

        let mut non_zero = prepared;
        non_zero.selection.captured_state.segments[4].stats = SearchSegmentStats::Vector {
            live_count: SearchStatValue::Delta(1),
        };
        assert!(verify_output(&non_zero).is_err());
    }

    #[test]
    fn empty_base_rebase_keeps_append_tail_and_installs_a_proof() {
        let basis = fixture();
        let selection = select_search_compactions(&basis, base_policy(6, 8))
            .unwrap()
            .remove(0);
        let empty_digest = 0xfeed_beef;
        let prepared = PreparedSearchCompaction {
            selection,
            output: None,
            empty_proof_digest: Some(empty_digest),
            metrics: SearchCompactionBuildMetrics::default(),
        };

        let mut current = basis;
        let node = Uuid::from_u128(0x107);
        current
            .ssts
            .push(descriptor(node, SstKind::Nodes, "", 8, 8, 1));
        current.search_lsm[0]
            .proven_empty_event_ranges
            .push(SearchEventRange::new(7, 8));
        current.search_lsm[0].coverage.push(SearchCoverage {
            node_sst_id: node,
            node_sst_max_lsn: 8,
            event_ranges: vec![SearchEventRange::new(7, 8)],
            disposition: CoverageDisposition::ProvenEmpty {
                classifier_version: 1,
                before_after_digest: 77,
            },
        });
        current.search_lsm[0].next_event_seq = 8;

        let rebased =
            rebase_prepared_search_compaction(&current, &prepared, &current.search_lsm[0]).unwrap();
        assert!(rebased.segments.is_empty());
        assert_eq!(rebased.base_frontier, None);
        assert_eq!(
            rebased.proven_empty_event_ranges,
            vec![SearchEventRange::new(0, 7), SearchEventRange::new(7, 8)]
        );
        for coverage in &rebased.coverage[..7] {
            assert_eq!(
                coverage.disposition,
                CoverageDisposition::ProvenEmpty {
                    classifier_version: EMPTY_BASE_CLASSIFIER_VERSION,
                    before_after_digest: empty_digest,
                }
            );
        }
        assert_eq!(
            rebased.coverage[7].disposition,
            CoverageDisposition::ProvenEmpty {
                classifier_version: 1,
                before_after_digest: 77,
            }
        );
    }

    #[test]
    fn cas_rebase_accepts_concurrent_append_above_configured_cap() {
        let basis = fixture();
        let selection = select_search_compactions(&basis, base_policy(6, 8))
            .unwrap()
            .remove(0);
        let prepared = prepared(selection);
        let mut current = basis;

        for event in 7..15u64 {
            let node = Uuid::from_u128(0x100 + u128::from(event));
            let segment = Uuid::from_u128(0x200 + u128::from(event));
            current.ssts.push(descriptor(
                node,
                SstKind::Nodes,
                "",
                event + 1,
                event + 1,
                1,
            ));
            current.ssts.push(descriptor(
                segment,
                SstKind::VectorGraph,
                "doc_vec",
                event + 1,
                event + 1,
                1,
            ));
            current.search_lsm[0]
                .segments
                .push(delta(segment, event, event + 1));
            current.search_lsm[0].coverage.push(SearchCoverage {
                node_sst_id: node,
                node_sst_max_lsn: event + 1,
                event_ranges: vec![SearchEventRange::new(event, event + 1)],
                disposition: CoverageDisposition::Segment,
            });
        }
        current.search_lsm[0].next_event_seq = 15;
        validate_search_lsm(&current).unwrap();

        // Off-lock flushes may take a generation past its configured cap
        // while the compaction ran; the compaction still lowers the count, so
        // it installs. Only the protocol ceiling refuses it.
        let rebased =
            rebase_prepared_search_compaction(&current, &prepared, &current.search_lsm[0]).unwrap();
        assert!(rebased.segments.len() > 8);
        assert!(rebased.segments.len() < current.search_lsm[0].segments.len());
        assert!(rebased.segments.len() <= MAX_ACTIVE_SEARCH_SEGMENTS);
    }

    #[test]
    fn delta_rebase_accepts_concurrent_append_above_configured_cap() {
        // Cap 5 keeps the DeltaRun route; two concurrent appends push the
        // rebased generation past it.
        let basis = fixture();
        let selection = select_search_compactions(&basis, delta_policy(3, 5))
            .unwrap()
            .remove(0);
        let prepared = prepared_delta(selection);
        let mut current = basis;

        for event in 7..9u64 {
            let node = Uuid::from_u128(0x100 + u128::from(event));
            let segment = Uuid::from_u128(0x200 + u128::from(event));
            current.ssts.push(descriptor(
                node,
                SstKind::Nodes,
                "",
                event + 1,
                event + 1,
                1,
            ));
            current.ssts.push(descriptor(
                segment,
                SstKind::VectorGraph,
                "doc_vec",
                event + 1,
                event + 1,
                1,
            ));
            current.search_lsm[0]
                .segments
                .push(delta(segment, event, event + 1));
            current.search_lsm[0].coverage.push(SearchCoverage {
                node_sst_id: node,
                node_sst_max_lsn: event + 1,
                event_ranges: vec![SearchEventRange::new(event, event + 1)],
                disposition: CoverageDisposition::Segment,
            });
        }
        current.search_lsm[0].next_event_seq = 9;
        validate_search_lsm(&current).unwrap();

        // See `cas_rebase_accepts_concurrent_append_above_configured_cap`.
        let rebased =
            rebase_prepared_search_compaction(&current, &prepared, &current.search_lsm[0]).unwrap();
        assert!(rebased.segments.len() > 5);
        assert!(rebased.segments.len() < current.search_lsm[0].segments.len());
    }
}

#[cfg(all(test, feature = "vector-index"))]
#[path = "search_lsm_compact_vector_merge_tests.rs"]
mod vector_merge_tests;

#[cfg(all(test, feature = "text-index"))]
#[path = "search_lsm_compact_text_scan_tests.rs"]
mod text_scan_tests;
