//! Switches and counters of the 3.6 traversal-work paths (field group
//! "ftrav"): batched read-ahead of a capped multi-seed hop, and late
//! materialisation of a paged relationship list.
//!
//! Each path changes how a result is computed, never what it is, and has an
//! environment switch that restores the 3.5.5 behaviour (`=0`):
//!
//! - `NAMIDB_TRAVERSAL_BATCH`: a hop over many seeds under a pushed-down
//!   `LIMIT` reads the seeds' adjacency and resolves their endpoints in
//!   growing batches instead of one seed at a time.
//! - `NAMIDB_REL_PAGE_LATE`: `SKIP s LIMIT n` over an expansion, with or
//!   without `ORDER BY`, proves the rows it skips and hydrates only the page.

use std::cell::Cell;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;

/// One switchable path.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Switch {
    /// Batched read-ahead of a capped multi-seed hop
    /// (`NAMIDB_TRAVERSAL_BATCH`).
    TraversalBatch = 0,
    /// Late materialisation of a paged expansion (`NAMIDB_REL_PAGE_LATE`).
    RelPageLate = 1,
}

impl Switch {
    const ALL: [Switch; 2] = [Switch::TraversalBatch, Switch::RelPageLate];

    fn env_name(self) -> &'static str {
        match self {
            Switch::TraversalBatch => "NAMIDB_TRAVERSAL_BATCH",
            Switch::RelPageLate => "NAMIDB_REL_PAGE_LATE",
        }
    }

    fn bit(self) -> u8 {
        1 << (self as u8)
    }
}

fn env_off(name: &str) -> bool {
    std::env::var(name)
        .map(|raw| matches!(raw.trim(), "0" | "false" | "off" | "no"))
        .unwrap_or(false)
}

fn process_mask() -> u8 {
    static MASK: OnceLock<u8> = OnceLock::new();
    *MASK.get_or_init(|| {
        let legacy = std::env::var("NAMIDB_GRAPH_EXEC_LEGACY")
            .map(|raw| matches!(raw.trim(), "1" | "true" | "on" | "yes"))
            .unwrap_or(false);
        if legacy {
            return 0;
        }
        Switch::ALL
            .iter()
            .filter(|switch| !env_off(switch.env_name()))
            .fold(0u8, |mask, switch| mask | switch.bit())
    })
}

thread_local! {
    static TEST_MASK: Cell<Option<u8>> = const { Cell::new(None) };
    static THREAD_PAGE_HYDRATED: Cell<u64> = const { Cell::new(0) };
}

/// Whether `switch` is on for the current statement.
pub fn enabled(switch: Switch) -> bool {
    let mask = TEST_MASK.with(Cell::get).unwrap_or_else(process_mask);
    mask & switch.bit() != 0
}

/// Mask with every switch on.
pub const ALL_ON: u8 = 0b11;
/// Mask with every switch off: the 3.5.5 paths.
pub const ALL_OFF: u8 = 0;

/// Override the switches on the CURRENT thread (`None` restores the process
/// setting). For differential tests on a current-thread runtime.
pub fn set_switches_for_tests(mask: Option<u8>) {
    TEST_MASK.with(|cell| cell.set(mask));
}

/// Adjacency reads one traversal level keeps in flight when
/// [`Switch::TraversalBatch`] is on (`NAMIDB_TRAVERSAL_READ_CONCURRENCY`,
/// default 64); `default` otherwise. Each read is a short chain of dependent
/// requests, so a level of N nodes costs about `N / concurrency` chains of
/// waiting; the process-wide object-store read limit still bounds the
/// requests of all statements together.
pub(crate) fn read_concurrency(default: usize) -> usize {
    static VALUE: OnceLock<usize> = OnceLock::new();
    if !enabled(Switch::TraversalBatch) {
        return default;
    }
    *VALUE.get_or_init(|| {
        std::env::var("NAMIDB_TRAVERSAL_READ_CONCURRENCY")
            .ok()
            .and_then(|raw| raw.trim().parse::<usize>().ok())
            .filter(|value| *value > 0)
            .unwrap_or(64)
    })
}

static BATCHED_WINDOWS: AtomicU64 = AtomicU64::new(0);
static PAGE_LATE: AtomicU64 = AtomicU64::new(0);
static PAGE_SKIPPED_UNHYDRATED: AtomicU64 = AtomicU64::new(0);
static PAGE_HYDRATED: AtomicU64 = AtomicU64::new(0);
static PAGE_KEY_READS: AtomicU64 = AtomicU64::new(0);
static PAGE_KEY_SCANS: AtomicU64 = AtomicU64::new(0);

/// Process-wide counters of the traversal-work paths.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TraversalWorkCounters {
    /// Seed windows of a capped hop read ahead as one batch.
    pub capped_batched_windows: u64,
    /// Paged expansions served by late materialisation.
    pub page_late: u64,
    /// Rows such pages skipped without hydrating their endpoint.
    pub page_skipped_unhydrated: u64,
    /// Endpoint nodes such pages hydrated (the page itself).
    pub page_hydrated: u64,
    /// Endpoint nodes such pages read for an `ORDER BY` over endpoint
    /// properties (only the key properties are kept).
    pub page_key_reads: u64,
    /// Column-only label scans that read endpoint sort keys for such pages.
    pub page_key_scans: u64,
}

/// Current values of the counters.
pub fn counters() -> TraversalWorkCounters {
    TraversalWorkCounters {
        capped_batched_windows: BATCHED_WINDOWS.load(Ordering::Relaxed),
        page_late: PAGE_LATE.load(Ordering::Relaxed),
        page_skipped_unhydrated: PAGE_SKIPPED_UNHYDRATED.load(Ordering::Relaxed),
        page_hydrated: PAGE_HYDRATED.load(Ordering::Relaxed),
        page_key_reads: PAGE_KEY_READS.load(Ordering::Relaxed),
        page_key_scans: PAGE_KEY_SCANS.load(Ordering::Relaxed),
    }
}

/// Endpoint nodes the late pages run on THIS thread hydrated. For tests.
pub fn thread_page_hydrated_ids() -> u64 {
    THREAD_PAGE_HYDRATED.with(Cell::get)
}

pub(crate) fn record_capped_batched_window() {
    BATCHED_WINDOWS.fetch_add(1, Ordering::Relaxed);
}

pub(crate) fn record_page_late(skipped: usize, hydrated: usize) {
    PAGE_LATE.fetch_add(1, Ordering::Relaxed);
    PAGE_SKIPPED_UNHYDRATED.fetch_add(skipped as u64, Ordering::Relaxed);
    PAGE_HYDRATED.fetch_add(hydrated as u64, Ordering::Relaxed);
    THREAD_PAGE_HYDRATED.with(|cell| cell.set(cell.get().saturating_add(hydrated as u64)));
}

pub(crate) fn record_page_key_reads(ids: usize) {
    PAGE_KEY_READS.fetch_add(ids as u64, Ordering::Relaxed);
}

pub(crate) fn record_page_key_scan() {
    PAGE_KEY_SCANS.fetch_add(1, Ordering::Relaxed);
}
