//! 3.6 c-plan: switches and counters of the planner / executor routes that
//! bound work and memory before it is done.
//!
//! * [`Switch::SubqueryLimit`]: a `LIMIT` (or an `ORDER BY ... LIMIT` whose
//!   keys the subqueries do not produce) moves below a chain of subqueries
//!   that add exactly one row per input row (`COUNT { }`, `COLLECT { }`, a
//!   correlated `CALL { ... RETURN count(*) }`, pattern comprehensions), so
//!   they run for the rows the limit keeps instead of every input row
//!   (`NAMIDB_SUBQUERY_LIMIT_PUSHDOWN`).
//! * [`Switch::ExpandAggregateStream`]: an aggregate whose every input row
//!   comes from a single-hop `Expand` (optionally filtered) folds each row as
//!   the expansion produces it, and hydrates the endpoints in bounded waves,
//!   instead of materialising every expanded row first
//!   (`NAMIDB_AGGREGATE_EXPAND_STREAM`; wave size
//!   `NAMIDB_AGGREGATE_EXPAND_WAVE`, default 4096 edges).
//! * [`Switch::EarlyRowCap`]: a read whose result provably holds more rows
//!   than the row cap (exact node counts of whole-label scans the result
//!   returns one row each for) is refused before it runs
//!   (`NAMIDB_EARLY_ROW_CAP`).
//! * [`Switch::UnwindThroughLookups`]: an `UNWIND` below a per-row node
//!   lookup (`MATCH (b:L {key: x})` after the UNWIND) keeps on each element's
//!   row only the bindings read above it, as it already did below a
//!   projection or an aggregate (`NAMIDB_UNWIND_KEEP_LOOKUPS`).
//! * [`Switch::ExpandScanTargets`]: a single-hop `Expand` that reads a few
//!   properties of its labelled endpoints, and has already resolved a large
//!   share of that label one batch at a time, reads the label's projected
//!   columns once and resolves every later endpoint from them
//!   (`NAMIDB_EXPAND_SCAN_TARGETS`).
//! * [`Switch::InParamSets`]: `x IN $list` over a long list probes a hash
//!   set built once per statement instead of comparing every element
//!   (`NAMIDB_IN_PARAM_SETS`, see [`super::in_sets`]).
//! * [`Switch::AggregateHeldRowCap`] (3.7): the streamed single-hop
//!   aggregate counts the groups it holds against the row cap, not the rows
//!   that stream through it (`NAMIDB_AGGREGATE_HELD_ROW_CAP`).
//!
//! Each switch is on by default; `0`, `false`, `off`, `no` or `legacy`
//! restores the previous behaviour. Tests flip them per thread with
//! [`set_for_tests`].

use std::cell::Cell;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;

/// One switchable route of this module.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Switch {
    /// `NAMIDB_SUBQUERY_LIMIT_PUSHDOWN`.
    SubqueryLimit = 0,
    /// `NAMIDB_AGGREGATE_EXPAND_STREAM`.
    ExpandAggregateStream = 1,
    /// `NAMIDB_EARLY_ROW_CAP`.
    EarlyRowCap = 2,
    /// `NAMIDB_UNWIND_KEEP_LOOKUPS`.
    UnwindThroughLookups = 3,
    /// `NAMIDB_EXPAND_SCAN_TARGETS`.
    ExpandScanTargets = 4,
    /// `NAMIDB_IN_PARAM_SETS`.
    InParamSets = 5,
    /// `NAMIDB_AGGREGATE_HELD_ROW_CAP`.
    AggregateHeldRowCap = 6,
}

impl Switch {
    const ALL: [Switch; 7] = [
        Switch::SubqueryLimit,
        Switch::ExpandAggregateStream,
        Switch::EarlyRowCap,
        Switch::UnwindThroughLookups,
        Switch::ExpandScanTargets,
        Switch::InParamSets,
        Switch::AggregateHeldRowCap,
    ];

    fn env_name(self) -> &'static str {
        match self {
            Switch::SubqueryLimit => "NAMIDB_SUBQUERY_LIMIT_PUSHDOWN",
            Switch::ExpandAggregateStream => "NAMIDB_AGGREGATE_EXPAND_STREAM",
            Switch::EarlyRowCap => "NAMIDB_EARLY_ROW_CAP",
            Switch::UnwindThroughLookups => "NAMIDB_UNWIND_KEEP_LOOKUPS",
            Switch::ExpandScanTargets => "NAMIDB_EXPAND_SCAN_TARGETS",
            Switch::InParamSets => "NAMIDB_IN_PARAM_SETS",
            Switch::AggregateHeldRowCap => "NAMIDB_AGGREGATE_HELD_ROW_CAP",
        }
    }

    fn bit(self) -> u8 {
        1 << (self as u8)
    }
}

fn env_off(name: &str) -> bool {
    std::env::var(name).is_ok_and(|v| {
        matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "0" | "false" | "off" | "no" | "legacy"
        )
    })
}

fn env_disabled() -> u8 {
    static DISABLED: OnceLock<u8> = OnceLock::new();
    *DISABLED.get_or_init(|| {
        Switch::ALL
            .iter()
            .filter(|switch| env_off(switch.env_name()))
            .fold(0, |bits, switch| bits | switch.bit())
    })
}

thread_local! {
    static TEST_DISABLED: Cell<Option<u8>> = const { Cell::new(None) };
    static TEST_WAVE: Cell<Option<usize>> = const { Cell::new(None) };
    static TEST_SCAN_MAX: Cell<Option<usize>> = const { Cell::new(None) };
}

/// Override `NAMIDB_EXPAND_SCAN_TARGETS_MAX_BYTES` on this thread (`None`
/// restores it).
#[doc(hidden)]
pub fn set_expand_scan_max_bytes_for_tests(max: Option<usize>) {
    TEST_SCAN_MAX.with(|cell| cell.set(max));
}

pub(crate) fn expand_scan_max_bytes_for_tests() -> Option<usize> {
    TEST_SCAN_MAX.with(Cell::get)
}

/// Whether `switch` is on for this statement.
pub fn enabled(switch: Switch) -> bool {
    let disabled = TEST_DISABLED.with(Cell::get).unwrap_or_else(env_disabled);
    disabled & switch.bit() == 0
}

/// Turn the listed switches off on this thread (`None` restores the
/// environment). For differential tests.
#[doc(hidden)]
pub fn set_for_tests(disabled: Option<&[Switch]>) {
    TEST_DISABLED.with(|cell| {
        cell.set(disabled.map(|switches| switches.iter().fold(0, |bits, s| bits | s.bit())))
    });
}

/// Edges per hydration wave of a streamed Expand -> aggregate
/// (`NAMIDB_AGGREGATE_EXPAND_WAVE`, default 4096, at least 64).
pub(crate) fn aggregate_expand_wave() -> usize {
    if let Some(wave) = TEST_WAVE.with(Cell::get) {
        return wave.max(1);
    }
    static WAVE: OnceLock<usize> = OnceLock::new();
    *WAVE.get_or_init(|| {
        std::env::var("NAMIDB_AGGREGATE_EXPAND_WAVE")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .map_or(4096, |v| v.max(64))
    })
}

/// Override the streamed Expand wave on this thread (`None` restores it).
#[doc(hidden)]
pub fn set_aggregate_expand_wave_for_tests(wave: Option<usize>) {
    TEST_WAVE.with(|cell| cell.set(wave));
}

/// Counters of the routes, for `/v0/metrics`.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct PlanLimitCounters {
    /// Plans whose `LIMIT` was moved below a chain of one-row subqueries.
    pub subquery_limit_pushed: u64,
    /// Aggregates that folded their Expand input as it was produced.
    pub expand_aggregate_streamed: u64,
    /// Reads refused before running because their result provably
    /// exceeded the row cap.
    pub early_row_cap_refused: u64,
    /// Expands that switched to one projected scan of the target label.
    pub expand_scan_targets: u64,
    /// Expands that started that scan and dropped it because the label's
    /// projected rows were larger than the scan's memory allowance.
    pub expand_scan_targets_abandoned: u64,
    /// `IN $list` hash sets built (one per statement and parameter).
    pub in_param_sets_built: u64,
    /// `IN $list` items answered from such a set.
    pub in_param_set_probes: u64,
}

static SUBQUERY_LIMIT_PUSHED: AtomicU64 = AtomicU64::new(0);
static EXPAND_AGGREGATE_STREAMED: AtomicU64 = AtomicU64::new(0);
static EARLY_ROW_CAP_REFUSED: AtomicU64 = AtomicU64::new(0);
static EXPAND_SCAN_TARGETS: AtomicU64 = AtomicU64::new(0);
static EXPAND_SCAN_TARGETS_ABANDONED: AtomicU64 = AtomicU64::new(0);

pub(crate) fn record_subquery_limit_pushed() {
    SUBQUERY_LIMIT_PUSHED.fetch_add(1, Ordering::Relaxed);
}

pub(crate) fn record_expand_aggregate_streamed() {
    EXPAND_AGGREGATE_STREAMED.fetch_add(1, Ordering::Relaxed);
}

pub(crate) fn record_early_row_cap_refused() {
    EARLY_ROW_CAP_REFUSED.fetch_add(1, Ordering::Relaxed);
}

pub(crate) fn record_expand_scan_targets(abandoned: bool) {
    if abandoned {
        EXPAND_SCAN_TARGETS_ABANDONED.fetch_add(1, Ordering::Relaxed);
    } else {
        EXPAND_SCAN_TARGETS.fetch_add(1, Ordering::Relaxed);
    }
}

/// Snapshot of every counter.
pub fn counters() -> PlanLimitCounters {
    PlanLimitCounters {
        subquery_limit_pushed: SUBQUERY_LIMIT_PUSHED.load(Ordering::Relaxed),
        expand_aggregate_streamed: EXPAND_AGGREGATE_STREAMED.load(Ordering::Relaxed),
        early_row_cap_refused: EARLY_ROW_CAP_REFUSED.load(Ordering::Relaxed),
        expand_scan_targets: EXPAND_SCAN_TARGETS.load(Ordering::Relaxed),
        expand_scan_targets_abandoned: EXPAND_SCAN_TARGETS_ABANDONED.load(Ordering::Relaxed),
        in_param_sets_built: super::in_sets::counters().0,
        in_param_set_probes: super::in_sets::counters().1,
    }
}
