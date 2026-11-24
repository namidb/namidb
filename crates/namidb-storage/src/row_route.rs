//! Process-wide counters for the 3.6 row-pipeline routes: the ordered
//! String-property prefix behind `ORDER BY n.key SKIP s LIMIT l`, and the
//! executor's row-moving paths (owned projections, pruned UNWIND rows,
//! FOREACH scopes). Same contract as [`crate::route_telemetry`]: monotonic,
//! exported by the server's `/metrics`, consumers compare deltas. A route
//! that silently stopped serving shows as a flat counter next to a climbing
//! fallback.

use std::sync::atomic::{AtomicU64, Ordering};

/// Ordered-prefix routes, by how each candidate posting was proven live.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OrderedPrefixRoute {
    /// Proven from sidecar metadata alone (label membership, newest version).
    Light,
    /// Hydrated in full and compared (overlap fallback or `hydrate` mode).
    Hydrated,
    /// The prefix declined because proving it would hydrate more candidates
    /// than a projected scan of the label costs.
    CostDeclined,
    /// A hydrated result row disagreed with its posting: the executor
    /// discarded the indexed answer and ran the exact scan.
    BackstopMismatch,
    /// Result rows built from the postings alone (key-only projection).
    KeyOnlyRows,
    /// Result rows hydrated for the requested window only.
    WindowRows,
    /// A keyset page (`WHERE n.key > $last ORDER BY n.key LIMIT l`) entered
    /// the index at its bound.
    KeysetPage,
}

impl OrderedPrefixRoute {
    pub const ALL: [OrderedPrefixRoute; 7] = [
        OrderedPrefixRoute::Light,
        OrderedPrefixRoute::Hydrated,
        OrderedPrefixRoute::CostDeclined,
        OrderedPrefixRoute::BackstopMismatch,
        OrderedPrefixRoute::KeyOnlyRows,
        OrderedPrefixRoute::WindowRows,
        OrderedPrefixRoute::KeysetPage,
    ];

    pub fn as_str(self) -> &'static str {
        match self {
            OrderedPrefixRoute::Light => "light",
            OrderedPrefixRoute::Hydrated => "hydrated",
            OrderedPrefixRoute::CostDeclined => "cost_declined",
            OrderedPrefixRoute::BackstopMismatch => "backstop_mismatch",
            OrderedPrefixRoute::KeyOnlyRows => "key_only_rows",
            OrderedPrefixRoute::WindowRows => "window_rows",
            OrderedPrefixRoute::KeysetPage => "keyset_page",
        }
    }

    fn slot(self) -> &'static AtomicU64 {
        &ORDERED[self as usize]
    }
}

/// Executor row-moving routes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RowRoute {
    /// A projection consumed its input rows (moved values, freed each input
    /// row as it went) instead of copying them.
    OwnedProjection,
    /// An UNWIND dropped bindings nothing downstream reads before copying
    /// its row onto each element.
    UnwindPruned,
    /// A FOREACH body ran over a scope restricted to the bindings it reads.
    ForeachPruned,
    /// A list loop (reduce, comprehension, quantifier) ran over a scope
    /// restricted to the bindings its body reads.
    LoopScopePruned,
    /// A `reduce` appended to its accumulator in place.
    ReduceInPlace,
    /// An UNWIND folded its elements straight into a streamed aggregate
    /// without materialising a row per element.
    FusedAggregate,
    /// A `TopN` over a label scan read only the sort-key columns, kept a
    /// heap bounded by `SKIP + LIMIT` and hydrated only the window.
    LateTopN,
    /// A label scan ran through its WHERE / WITH chain straight into a
    /// streamed aggregate, materialising neither the scan nor the chain.
    FusedScanAggregate,
}

impl RowRoute {
    pub const ALL: [RowRoute; 8] = [
        RowRoute::OwnedProjection,
        RowRoute::UnwindPruned,
        RowRoute::ForeachPruned,
        RowRoute::LoopScopePruned,
        RowRoute::ReduceInPlace,
        RowRoute::FusedAggregate,
        RowRoute::LateTopN,
        RowRoute::FusedScanAggregate,
    ];

    pub fn as_str(self) -> &'static str {
        match self {
            RowRoute::OwnedProjection => "owned_projection",
            RowRoute::UnwindPruned => "unwind_pruned",
            RowRoute::ForeachPruned => "foreach_pruned",
            RowRoute::LoopScopePruned => "loop_scope_pruned",
            RowRoute::ReduceInPlace => "reduce_in_place",
            RowRoute::FusedAggregate => "fused_aggregate",
            RowRoute::LateTopN => "late_topn",
            RowRoute::FusedScanAggregate => "fused_scan_aggregate",
        }
    }

    fn slot(self) -> &'static AtomicU64 {
        &ROWS[self as usize]
    }
}

static ORDERED: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];
static ROWS: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];

/// Add `count` to an ordered-prefix route counter.
#[inline]
pub fn record_ordered(route: OrderedPrefixRoute, count: usize) {
    if count > 0 {
        route
            .slot()
            .fetch_add(u64::try_from(count).unwrap_or(u64::MAX), Ordering::Relaxed);
    }
}

/// Count one use of an executor row route.
#[inline]
pub fn record_row(route: RowRoute) {
    route.slot().fetch_add(1, Ordering::Relaxed);
}

/// Current value of an ordered-prefix route counter.
pub fn ordered(route: OrderedPrefixRoute) -> u64 {
    route.slot().load(Ordering::Relaxed)
}

/// Current value of an executor row route counter.
pub fn row(route: RowRoute) -> u64 {
    route.slot().load(Ordering::Relaxed)
}
