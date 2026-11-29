//! Switches and route counters of the 3.6 planner routes: anchor choice by
//! selectivity, correlated index lookups, procedure calls after other
//! clauses, and the aggregate working-memory accounting.
//!
//! Each route has an environment switch that restores the 3.5.5 behaviour
//! (`=0`, `false`, `off` or `no`), and counts how often it was taken so an
//! operator can tell from `/v0/metrics` whether a shape took the new route.
//! Planner routes count plans built, executor routes count executions.
//!
//! Tests flip the switches per thread ([`set_for_tests`]); the optimizer runs
//! on the caller's thread, so a differential test can plan a statement with
//! a route on and off side by side.

use std::cell::Cell;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;

/// One switchable route.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Route {
    /// A pattern starts at its most selective node (a unique key, an id, or
    /// a posting the statistics prove small) even when that node is not the
    /// first one written and the first one is filtered or branches
    /// (`NAMIDB_ANCHOR_SELECTIVITY`).
    AnchorSelectivity = 0,
    /// A node pinned by an indexed property of a node an earlier clause
    /// bound (`{uid: x.prop}`, `WHERE y.uid = x.prop`, `y.uid IN x.list`)
    /// is looked up per bound row instead of scanned and hash-joined
    /// (`NAMIDB_CORRELATED_LOOKUP`).
    CorrelatedLookup = 1,
    /// `CALL <procedure>(...)` after `MATCH` / `WITH` / `UNWIND`, with
    /// arguments read from the bound row (`NAMIDB_CALL_AFTER_CLAUSES`).
    CallAfterClauses = 2,
    /// A streamed aggregate (`collect()`, `count(DISTINCT ...)`, ...)
    /// releases its input rows as it folds them and charges what it built
    /// once, not twice (`NAMIDB_AGGREGATE_ACCOUNTING`).
    AggregateAccounting = 3,
    /// 3.6 c-call: `CALL <procedure>(...)` after a write clause, over the
    /// statement's own staged writes (`NAMIDB_CALL_AFTER_WRITE`).
    CallAfterWrite = 4,
    /// 3.6 c-call: a write statement with a search procedure or graph
    /// algorithm may run on a concurrent-write fork, the procedure recorded
    /// as a scan read (`NAMIDB_CONCURRENT_PROCEDURES`).
    ConcurrentProcedures = 5,
}

impl Route {
    const ALL: [Route; 6] = [
        Route::AnchorSelectivity,
        Route::CorrelatedLookup,
        Route::CallAfterClauses,
        Route::AggregateAccounting,
        Route::CallAfterWrite,
        Route::ConcurrentProcedures,
    ];

    fn env_name(self) -> &'static str {
        match self {
            Route::AnchorSelectivity => "NAMIDB_ANCHOR_SELECTIVITY",
            Route::CorrelatedLookup => "NAMIDB_CORRELATED_LOOKUP",
            Route::CallAfterClauses => "NAMIDB_CALL_AFTER_CLAUSES",
            Route::AggregateAccounting => "NAMIDB_AGGREGATE_ACCOUNTING",
            Route::CallAfterWrite => "NAMIDB_CALL_AFTER_WRITE",
            Route::ConcurrentProcedures => "NAMIDB_CONCURRENT_PROCEDURES",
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

/// Bits of the routes the environment turned off, read once.
fn env_disabled() -> u8 {
    static DISABLED: OnceLock<u8> = OnceLock::new();
    *DISABLED.get_or_init(|| {
        Route::ALL
            .iter()
            .filter(|route| env_off(route.env_name()))
            .fold(0, |bits, route| bits | route.bit())
    })
}

thread_local! {
    /// Per-thread override for tests: `Some(bits)` replaces the environment.
    static TEST_DISABLED: Cell<Option<u8>> = const { Cell::new(None) };
}

/// Whether `route` is on for this statement.
pub fn enabled(route: Route) -> bool {
    let disabled = TEST_DISABLED.with(Cell::get).unwrap_or_else(env_disabled);
    disabled & route.bit() == 0
}

/// Turn the listed routes off on this thread (`None` restores the
/// environment). For differential tests.
#[doc(hidden)]
pub fn set_for_tests(disabled: Option<&[Route]>) {
    TEST_DISABLED.with(|cell| {
        cell.set(disabled.map(|routes| routes.iter().fold(0, |bits, r| bits | r.bit())))
    });
}

/// Counters of the routes, for `/v0/metrics`.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct PlanRouteCounters {
    /// Patterns re-anchored at a more selective node by
    /// [`Route::AnchorSelectivity`] (plans built).
    pub anchor_reselected: u64,
    /// Correlated equality lookups planned by [`Route::CorrelatedLookup`].
    pub correlated_lookup: u64,
    /// Correlated `IN` list lookups planned by [`Route::CorrelatedLookup`].
    pub correlated_in_lookup: u64,
    /// Input rows a procedure called after other clauses ran for.
    pub procedure_apply_rows: u64,
    /// Procedure invocations those rows needed (rows with equal arguments
    /// share one).
    pub procedure_apply_calls: u64,
    /// Streamed aggregates that released their consumed input rows.
    pub aggregate_input_released: u64,
    /// Correlated lookups whose index route was declined and that read the
    /// label once for all their bound rows (instead of once per row).
    pub correlated_scan_shared: u64,
    /// Correlated lookups whose non-String values were resolved through the
    /// index in batches (instead of one probe per bound row).
    pub correlated_batched: u64,
}

static ANCHOR_RESELECTED: AtomicU64 = AtomicU64::new(0);
static CORRELATED_LOOKUP: AtomicU64 = AtomicU64::new(0);
static CORRELATED_IN_LOOKUP: AtomicU64 = AtomicU64::new(0);
static PROCEDURE_APPLY_ROWS: AtomicU64 = AtomicU64::new(0);
static PROCEDURE_APPLY_CALLS: AtomicU64 = AtomicU64::new(0);
static AGGREGATE_INPUT_RELEASED: AtomicU64 = AtomicU64::new(0);
static CORRELATED_SCAN_SHARED: AtomicU64 = AtomicU64::new(0);
static CORRELATED_BATCHED: AtomicU64 = AtomicU64::new(0);

pub(crate) fn record_correlated_batch() {
    CORRELATED_BATCHED.fetch_add(1, Ordering::Relaxed);
}

pub(crate) fn record_correlated_scan_shared() {
    CORRELATED_SCAN_SHARED.fetch_add(1, Ordering::Relaxed);
}

pub(crate) fn record_anchor_reselected() {
    ANCHOR_RESELECTED.fetch_add(1, Ordering::Relaxed);
}

pub(crate) fn record_correlated_lookup(in_list: bool) {
    if in_list {
        CORRELATED_IN_LOOKUP.fetch_add(1, Ordering::Relaxed);
    } else {
        CORRELATED_LOOKUP.fetch_add(1, Ordering::Relaxed);
    }
}

pub(crate) fn record_procedure_apply(rows: usize, calls: usize) {
    PROCEDURE_APPLY_ROWS.fetch_add(rows as u64, Ordering::Relaxed);
    PROCEDURE_APPLY_CALLS.fetch_add(calls as u64, Ordering::Relaxed);
}

pub(crate) fn record_aggregate_input_released() {
    AGGREGATE_INPUT_RELEASED.fetch_add(1, Ordering::Relaxed);
}

/// Snapshot of every counter.
pub fn counters() -> PlanRouteCounters {
    PlanRouteCounters {
        anchor_reselected: ANCHOR_RESELECTED.load(Ordering::Relaxed),
        correlated_lookup: CORRELATED_LOOKUP.load(Ordering::Relaxed),
        correlated_in_lookup: CORRELATED_IN_LOOKUP.load(Ordering::Relaxed),
        procedure_apply_rows: PROCEDURE_APPLY_ROWS.load(Ordering::Relaxed),
        procedure_apply_calls: PROCEDURE_APPLY_CALLS.load(Ordering::Relaxed),
        aggregate_input_released: AGGREGATE_INPUT_RELEASED.load(Ordering::Relaxed),
        correlated_scan_shared: CORRELATED_SCAN_SHARED.load(Ordering::Relaxed),
        correlated_batched: CORRELATED_BATCHED.load(Ordering::Relaxed),
    }
}
