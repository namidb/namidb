//! Process-wide counters for the vector search core: how probes ended, how
//! much exact re-ranking they did and how its rows were fetched.
//!
//! Monotonic counters, exported by the server on `/v0/metrics`; consumers
//! compare deltas. Every counter is one relaxed atomic add on a path that
//! already does I/O or scores thousands of rows.

use std::sync::atomic::{AtomicU64, Ordering};

static MEMBER_PROBE_PARTIAL: AtomicU64 = AtomicU64::new(0);
static MEMBER_PROBE_EXHAUSTIVE: AtomicU64 = AtomicU64::new(0);
static RERANK_SEARCHES: AtomicU64 = AtomicU64::new(0);
static RERANK_WAVES: AtomicU64 = AtomicU64::new(0);
static RERANK_ROWS: AtomicU64 = AtomicU64::new(0);
static RERANK_BUDGET_CUTS: AtomicU64 = AtomicU64::new(0);
static FINE_COALESCED_READS: AtomicU64 = AtomicU64::new(0);
static FINE_COALESCED_RUNS: AtomicU64 = AtomicU64::new(0);
static FINE_COALESCED_PAGES: AtomicU64 = AtomicU64::new(0);
static FINE_COALESCED_HIT_PAGES: AtomicU64 = AtomicU64::new(0);
static PROBED_ROWS: AtomicU64 = AtomicU64::new(0);
static PROBE_SEARCHES: AtomicU64 = AtomicU64::new(0);
static ADAPTIVE_EXTENSIONS: AtomicU64 = AtomicU64::new(0);

/// One member-restricted probe of a clustered base finished: `exhaustive`
/// when it ended on every page (too few members near the query), else it
/// answered from the pages nearest the query.
pub fn record_member_probe(exhaustive: bool) {
    if exhaustive {
        MEMBER_PROBE_EXHAUSTIVE.fetch_add(1, Ordering::Relaxed);
    } else {
        MEMBER_PROBE_PARTIAL.fetch_add(1, Ordering::Relaxed);
    }
}

/// One search re-ranked `rows` rows exactly in `waves` dependent waves;
/// `cut` when its exact-row budget stopped it with candidates left (the
/// ones left are near-ties of the `k`-th score within the code bound).
pub(crate) fn record_rerank(waves: usize, rows: usize, cut: bool) {
    RERANK_SEARCHES.fetch_add(1, Ordering::Relaxed);
    RERANK_WAVES.fetch_add(waves as u64, Ordering::Relaxed);
    RERANK_ROWS.fetch_add(rows as u64, Ordering::Relaxed);
    if cut {
        RERANK_BUDGET_CUTS.fetch_add(1, Ordering::Relaxed);
    }
}

/// One coalesced fine read: `pages` distinct fine pages it needed, `hits`
/// of them already cached, the rest fetched with `runs` requests.
pub(crate) fn record_fine_coalesced(pages: usize, hits: usize, runs: usize) {
    FINE_COALESCED_READS.fetch_add(1, Ordering::Relaxed);
    FINE_COALESCED_PAGES.fetch_add(pages as u64, Ordering::Relaxed);
    FINE_COALESCED_HIT_PAGES.fetch_add(hits as u64, Ordering::Relaxed);
    FINE_COALESCED_RUNS.fetch_add(runs as u64, Ordering::Relaxed);
}

/// One clustered-base probe scored `rows` rows; `extended` when adaptive
/// termination probed past its minimum because further leaves kept
/// contributing.
pub(crate) fn record_probe(rows: usize, extended: bool) {
    PROBE_SEARCHES.fetch_add(1, Ordering::Relaxed);
    PROBED_ROWS.fetch_add(rows as u64, Ordering::Relaxed);
    if extended {
        ADAPTIVE_EXTENSIONS.fetch_add(1, Ordering::Relaxed);
    }
}

/// Snapshot of every counter.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct VectorCoreCounters {
    pub member_probe_partial: u64,
    pub member_probe_exhaustive: u64,
    pub rerank_searches: u64,
    pub rerank_waves: u64,
    pub rerank_rows: u64,
    pub rerank_budget_cuts: u64,
    pub fine_coalesced_reads: u64,
    pub fine_coalesced_runs: u64,
    pub fine_coalesced_pages: u64,
    pub fine_coalesced_hit_pages: u64,
    pub probe_searches: u64,
    pub probed_rows: u64,
    pub adaptive_extensions: u64,
}

pub fn counters() -> VectorCoreCounters {
    let load = |counter: &AtomicU64| counter.load(Ordering::Relaxed);
    VectorCoreCounters {
        member_probe_partial: load(&MEMBER_PROBE_PARTIAL),
        member_probe_exhaustive: load(&MEMBER_PROBE_EXHAUSTIVE),
        rerank_searches: load(&RERANK_SEARCHES),
        rerank_waves: load(&RERANK_WAVES),
        rerank_rows: load(&RERANK_ROWS),
        rerank_budget_cuts: load(&RERANK_BUDGET_CUTS),
        fine_coalesced_reads: load(&FINE_COALESCED_READS),
        fine_coalesced_runs: load(&FINE_COALESCED_RUNS),
        fine_coalesced_pages: load(&FINE_COALESCED_PAGES),
        fine_coalesced_hit_pages: load(&FINE_COALESCED_HIT_PAGES),
        probe_searches: load(&PROBE_SEARCHES),
        probed_rows: load(&PROBED_ROWS),
        adaptive_extensions: load(&ADAPTIVE_EXTENSIONS),
    }
}
