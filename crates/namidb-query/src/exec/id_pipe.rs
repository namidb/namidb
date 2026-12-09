//! Expansion pipelines that build rows only where they are kept (3.7).
//!
//! The heavy reads of a statement run in two streamed operators: the fused
//! aggregate over a single hop (`walker::try_fused_expand_aggregate`) and
//! the streamed pipeline under a top-k or an aggregate
//! (`exec::stream_pipe`). Both used to hand every row of their outermost
//! Expand to their consumer by value: a copy of the input row per edge, with
//! the relationship and the endpoint bound into it, which the consumer then
//! read once and dropped. A top-k kept a handful of those rows and a fold
//! kept one value per group, so nearly all of that copying and dropping was
//! waste.
//!
//! Here the consumer only reads the rows of the outermost hop
//! (`walker::ExpandEmit::Borrowed`). The hop copies each input row once and
//! binds every edge of it into that copy in place, overwriting the
//! relationship and the endpoint it bound for the previous edge, and hands
//! the consumer a reference. A row is materialised only where something is
//! kept:
//! - a fold copies the group key values when it creates a group (once per
//!   group) and what an aggregate keeps (`collect`, `firstBy`);
//! - a top-k evaluates its keys on the borrowed row and copies the row only
//!   when it enters the heap;
//! - a projection between the hop and the consumer builds its own (smaller)
//!   row, from the borrowed one when it discards the input bindings.
//!
//! Exactness: the hop binds and emits the same rows in the same order as
//! before (every binding it sets is set again for each edge, so no value of
//! one edge can leak into the next), the Filters and projections above it
//! are evaluated on those rows in plan order, and the consumers' row cap,
//! deadline and memory checks are unchanged. `NAMIDB_ID_PIPELINES=0`
//! restores the copy per edge.

use std::cell::Cell;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;

/// Environment switch; `0` / `off` / `false` / `no` turns the borrowed
/// emission off.
pub const ID_PIPELINES_ENV: &str = "NAMIDB_ID_PIPELINES";

thread_local! {
    static OVERRIDE: Cell<Option<bool>> = const { Cell::new(None) };
}

/// Whether the outermost hop of a streamed pipeline hands its rows to the
/// consumer by reference.
pub fn enabled() -> bool {
    if let Some(forced) = OVERRIDE.with(Cell::get) {
        return forced;
    }
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| !namidb_storage::background::env_flag_off(ID_PIPELINES_ENV))
}

/// Force the borrowed emission on or off for the calling thread (`None`
/// restores the process setting), for differential tests.
pub fn set_id_pipelines_for_tests(enabled: Option<bool>) {
    OVERRIDE.with(|cell| cell.set(enabled));
}

static BORROWED_RUNS: AtomicU64 = AtomicU64::new(0);

/// Streamed operators that consumed their outermost hop by reference since
/// the process started (for route tests).
pub fn borrowed_runs() -> u64 {
    BORROWED_RUNS.load(Ordering::Relaxed)
}

pub(crate) fn record_borrowed_run() {
    BORROWED_RUNS.fetch_add(1, Ordering::Relaxed);
}
