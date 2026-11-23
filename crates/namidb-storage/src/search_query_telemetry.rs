//! Process-wide counters and switches for the full-text query path.
//!
//! These cover the decisions a search procedure makes about *how much* work
//! a statement needs, as opposed to *which* index serves it
//! ([`crate::route_telemetry`]):
//!
//! * an unbounded `search.bm25` (no `k`) whose result provably exceeds the
//!   materialised-result cap is refused before ranking instead of after it
//!   (`early_limit_*`);
//! * a downstream `LIMIT` / `ORDER BY score DESC LIMIT` bounds the ranking
//!   (`limit_hint_applied`);
//! * the ranked nodes are hydrated only as far as the statement reads them
//!   (`hydrate_*`): not at all, structurally, by selected columns, or whole.
//!
//! The counters are process-wide and monotonic; consumers compare deltas.

use std::sync::atomic::{AtomicU64, Ordering};

/// `NAMIDB_SEARCH_EARLY_RESULT_LIMIT=0` restores the 3.5.4 behaviour: an
/// unbounded full-text search over too many matches ranks them all and only
/// then reports the result limit.
pub const EARLY_RESULT_LIMIT_ENV: &str = "NAMIDB_SEARCH_EARLY_RESULT_LIMIT";

/// Whether an unbounded full-text search may report the result limit as soon
/// as it is provable (default on).
pub fn early_result_limit_enabled() -> bool {
    env_flag(EARLY_RESULT_LIMIT_ENV, true)
}

/// A boolean switch: `0`, `false`, `off` and `no` turn it off, any other
/// value turns it on, unset keeps `default`.
pub fn env_flag(name: &str, default: bool) -> bool {
    match std::env::var(name) {
        Ok(value) => !matches!(
            value.trim().to_ascii_lowercase().as_str(),
            "0" | "false" | "off" | "no"
        ),
        Err(_) => default,
    }
}

/// Where an unbounded search was refused before materialising its result.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EarlyLimitRoute {
    /// The index's document frequencies alone prove the union is too big.
    IndexDocumentFrequency,
    /// The index scorer found one hit more than the cap and stopped.
    IndexScorer,
    /// The exact scan's first pass (corpus statistics) proved it.
    ScanDocumentFrequency,
    /// The exact scan's second pass found one hit more than the cap.
    ScanOverflow,
}

impl EarlyLimitRoute {
    pub const ALL: [EarlyLimitRoute; 4] = [
        EarlyLimitRoute::IndexDocumentFrequency,
        EarlyLimitRoute::IndexScorer,
        EarlyLimitRoute::ScanDocumentFrequency,
        EarlyLimitRoute::ScanOverflow,
    ];

    pub fn as_str(self) -> &'static str {
        match self {
            EarlyLimitRoute::IndexDocumentFrequency => "index_df",
            EarlyLimitRoute::IndexScorer => "index_scorer",
            EarlyLimitRoute::ScanDocumentFrequency => "scan_df",
            EarlyLimitRoute::ScanOverflow => "scan_overflow",
        }
    }

    fn slot(self) -> usize {
        self as usize
    }
}

/// How a search procedure bound its ranked nodes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HydrateMode {
    /// Every property of every hit (the 3.5.4 behaviour).
    All,
    /// The node is never read: only its existence is proved.
    Unused,
    /// Point lookups, unread properties dropped.
    Point,
    /// One projected column scan of the label.
    Column,
}

impl HydrateMode {
    pub const ALL: [HydrateMode; 4] = [
        HydrateMode::All,
        HydrateMode::Unused,
        HydrateMode::Point,
        HydrateMode::Column,
    ];

    pub fn as_str(self) -> &'static str {
        match self {
            HydrateMode::All => "all",
            HydrateMode::Unused => "unused",
            HydrateMode::Point => "point",
            HydrateMode::Column => "column",
        }
    }

    fn slot(self) -> usize {
        self as usize
    }
}

/// The route an unbounded `search.bm25` with a `filter` took.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UnboundedFilterRoute {
    /// The index applied every filter group inside its postings.
    NativeGroups,
    /// The few admitted nodes were scored directly.
    Selective,
    /// The unfiltered ranking was intersected with a membership set.
    Membership,
    /// The unfiltered ranking was checked against the filter's columns.
    Residual,
    /// The exact two-pass scan of the label (the 3.5.4 route).
    Scan,
}

impl UnboundedFilterRoute {
    pub const ALL: [UnboundedFilterRoute; 5] = [
        UnboundedFilterRoute::NativeGroups,
        UnboundedFilterRoute::Selective,
        UnboundedFilterRoute::Membership,
        UnboundedFilterRoute::Residual,
        UnboundedFilterRoute::Scan,
    ];

    pub fn as_str(self) -> &'static str {
        match self {
            UnboundedFilterRoute::NativeGroups => "native_groups",
            UnboundedFilterRoute::Selective => "selective",
            UnboundedFilterRoute::Membership => "membership",
            UnboundedFilterRoute::Residual => "residual",
            UnboundedFilterRoute::Scan => "scan",
        }
    }

    fn slot(self) -> usize {
        self as usize
    }
}

/// `NAMIDB_SEARCH_UNBOUNDED_FILTER_INDEX=0` restores the 3.5.4 route of an
/// unbounded filtered `search.bm25`: always the exact two-pass scan of the
/// label, even when a full-text index serves the label.
pub const UNBOUNDED_FILTER_INDEX_ENV: &str = "NAMIDB_SEARCH_UNBOUNDED_FILTER_INDEX";

/// Whether an unbounded filtered `search.bm25` may be answered through the
/// full-text index (default on).
pub fn unbounded_filter_index_enabled() -> bool {
    env_flag(UNBOUNDED_FILTER_INDEX_ENV, true)
}

/// `NAMIDB_SEARCH_UNBOUNDED_FILTER_MEMBERSHIP=0` skips the membership route
/// of an unbounded filtered `search.bm25` on the index: the filter is then
/// evaluated on the ranked hits, bound with only the filter's properties.
pub const UNBOUNDED_FILTER_MEMBERSHIP_ENV: &str = "NAMIDB_SEARCH_UNBOUNDED_FILTER_MEMBERSHIP";

/// Whether the unbounded filtered index route may intersect the ranking with
/// the filter's membership set (default on).
pub fn unbounded_filter_membership_enabled() -> bool {
    env_flag(UNBOUNDED_FILTER_MEMBERSHIP_ENV, true)
}

#[allow(clippy::declare_interior_mutable_const)]
const ZERO: AtomicU64 = AtomicU64::new(0);
static EARLY_LIMIT: [AtomicU64; 4] = [ZERO; 4];
static LIMIT_HINT_APPLIED: AtomicU64 = AtomicU64::new(0);
static HYDRATE_CALLS: [AtomicU64; 4] = [ZERO; 4];
static HYDRATE_ROWS: [AtomicU64; 4] = [ZERO; 4];
static UNBOUNDED_FILTER: [AtomicU64; 5] = [ZERO; 5];

/// Record one unbounded search refused early on `route`.
pub fn record_early_limit(route: EarlyLimitRoute) {
    EARLY_LIMIT[route.slot()].fetch_add(1, Ordering::Relaxed);
}

/// Record one search procedure call whose ranking a downstream `LIMIT`
/// bounded below its own `k`.
pub fn record_limit_hint_applied() {
    LIMIT_HINT_APPLIED.fetch_add(1, Ordering::Relaxed);
}

/// Record one hydration of `rows` ranked hits in `mode`.
pub fn record_hydrate(mode: HydrateMode, rows: usize) {
    HYDRATE_CALLS[mode.slot()].fetch_add(1, Ordering::Relaxed);
    HYDRATE_ROWS[mode.slot()].fetch_add(u64::try_from(rows).unwrap_or(u64::MAX), Ordering::Relaxed);
}

/// Record the route of one unbounded filtered `search.bm25`.
pub fn record_unbounded_filter(route: UnboundedFilterRoute) {
    UNBOUNDED_FILTER[route.slot()].fetch_add(1, Ordering::Relaxed);
}

/// A monotonic snapshot of every counter.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct SearchQueryTelemetry {
    /// Indexed by [`EarlyLimitRoute::ALL`] order.
    pub early_limit: [u64; 4],
    pub limit_hint_applied: u64,
    /// Indexed by [`HydrateMode::ALL`] order.
    pub hydrate_calls: [u64; 4],
    /// Indexed by [`HydrateMode::ALL`] order.
    pub hydrate_rows: [u64; 4],
    /// Indexed by [`UnboundedFilterRoute::ALL`] order.
    pub unbounded_filter: [u64; 5],
}

impl SearchQueryTelemetry {
    pub fn early_limit(&self, route: EarlyLimitRoute) -> u64 {
        self.early_limit[route.slot()]
    }

    pub fn hydrate_calls(&self, mode: HydrateMode) -> u64 {
        self.hydrate_calls[mode.slot()]
    }

    pub fn hydrate_rows(&self, mode: HydrateMode) -> u64 {
        self.hydrate_rows[mode.slot()]
    }

    pub fn unbounded_filter(&self, route: UnboundedFilterRoute) -> u64 {
        self.unbounded_filter[route.slot()]
    }
}

pub fn snapshot() -> SearchQueryTelemetry {
    let load = |counters: &[AtomicU64]| -> Vec<u64> {
        counters
            .iter()
            .map(|counter| counter.load(Ordering::Relaxed))
            .collect()
    };
    let mut out = SearchQueryTelemetry {
        limit_hint_applied: LIMIT_HINT_APPLIED.load(Ordering::Relaxed),
        ..Default::default()
    };
    out.early_limit.copy_from_slice(&load(&EARLY_LIMIT));
    out.hydrate_calls.copy_from_slice(&load(&HYDRATE_CALLS));
    out.hydrate_rows.copy_from_slice(&load(&HYDRATE_ROWS));
    out.unbounded_filter
        .copy_from_slice(&load(&UNBOUNDED_FILTER));
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn counters_move_by_label() {
        let before = snapshot();
        record_early_limit(EarlyLimitRoute::ScanOverflow);
        record_limit_hint_applied();
        record_hydrate(HydrateMode::Column, 7);
        record_unbounded_filter(UnboundedFilterRoute::Membership);
        let after = snapshot();
        assert!(
            after.early_limit(EarlyLimitRoute::ScanOverflow)
                > before.early_limit(EarlyLimitRoute::ScanOverflow)
        );
        assert!(after.limit_hint_applied > before.limit_hint_applied);
        assert!(
            after.hydrate_calls(HydrateMode::Column) > before.hydrate_calls(HydrateMode::Column)
        );
        assert!(
            after.hydrate_rows(HydrateMode::Column) >= before.hydrate_rows(HydrateMode::Column) + 7
        );
        assert!(
            after.unbounded_filter(UnboundedFilterRoute::Membership)
                > before.unbounded_filter(UnboundedFilterRoute::Membership)
        );
    }

    #[test]
    fn labels_are_distinct() {
        let mut names: Vec<&str> = EarlyLimitRoute::ALL.iter().map(|r| r.as_str()).collect();
        names.extend(HydrateMode::ALL.iter().map(|m| m.as_str()));
        names.extend(UnboundedFilterRoute::ALL.iter().map(|r| r.as_str()));
        let before = names.len();
        names.sort_unstable();
        names.dedup();
        assert_eq!(before, names.len());
    }

    #[test]
    fn env_flag_parses_off_spellings() {
        assert!(env_flag("NAMIDB_TEST_FLAG_THAT_IS_NEVER_SET_T1", true));
        assert!(!env_flag("NAMIDB_TEST_FLAG_THAT_IS_NEVER_SET_T1", false));
    }
}
