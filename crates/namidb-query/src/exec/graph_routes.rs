//! Switches and route counters of the 3.6 graph-expansion paths.
//!
//! Every path below changes how a result is computed, never what it is.
//! Each one has an environment switch that restores the 3.5.4 behaviour
//! (`=0`), and `NAMIDB_GRAPH_EXEC_LEGACY=1` turns all of them off at once.
//! Each one also counts how often it served, so an operator can tell from
//! `/v0/metrics` whether a shape took the new route.
//!
//! Tests flip the switches per thread ([`set_switches_for_tests`]), which a
//! `#[tokio::test]` (current-thread runtime) observes for the whole
//! statement, so a differential test can run the old and the new path side
//! by side without disturbing the other tests of its binary.

use std::cell::Cell;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;

/// One switchable 3.6 graph path.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Switch {
    /// Stop an expansion as soon as a pushed-down row budget is met inside
    /// a seed, not only at the next seed (`NAMIDB_EXPAND_CAP_EXIT`).
    CapExit = 0,
    /// Unreferenced (or identity-only) targets of a variable-length
    /// expansion are proven by id instead of hydrated
    /// (`NAMIDB_EXPAND_MULTIHOP_STUB`).
    MultiHopStub = 1,
    /// A single-hop window whose endpoints outgrow one batch is cut into
    /// sub-windows instead of resolving per seed, and hub windows batch
    /// too (`NAMIDB_EXPAND_SUBWINDOWS`).
    SubWindows = 2,
    /// Variable-length expansion runs level by level over a window of seeds
    /// (`NAMIDB_VARLEN_LEVEL`).
    LevelVarLength = 3,
    /// Bound nodes keep only the properties the statement reads
    /// (`NAMIDB_EXPAND_PROJECTION`).
    TargetProjection = 4,
    /// A correlated `[NOT] EXISTS` stops at the first match and runs its
    /// outer rows concurrently (`NAMIDB_SEMI_APPLY_CAPPED`).
    SemiApplyCapped = 5,
    /// The build side of a decorrelated `[NOT] EXISTS` emits each seed once
    /// (`NAMIDB_SEMI_JOIN_SEMI_MODE`).
    SemiJoinSemiMode = 6,
    /// `[NOT] EXISTS` is decorrelated only when the outer side is large
    /// (`NAMIDB_DECORRELATE_COST_GATE`).
    DecorrelateCostGate = 7,
}

impl Switch {
    const ALL: [Switch; 8] = [
        Switch::CapExit,
        Switch::MultiHopStub,
        Switch::SubWindows,
        Switch::LevelVarLength,
        Switch::TargetProjection,
        Switch::SemiApplyCapped,
        Switch::SemiJoinSemiMode,
        Switch::DecorrelateCostGate,
    ];

    fn env_name(self) -> &'static str {
        match self {
            Switch::CapExit => "NAMIDB_EXPAND_CAP_EXIT",
            Switch::MultiHopStub => "NAMIDB_EXPAND_MULTIHOP_STUB",
            Switch::SubWindows => "NAMIDB_EXPAND_SUBWINDOWS",
            Switch::LevelVarLength => "NAMIDB_VARLEN_LEVEL",
            Switch::TargetProjection => "NAMIDB_EXPAND_PROJECTION",
            Switch::SemiApplyCapped => "NAMIDB_SEMI_APPLY_CAPPED",
            Switch::SemiJoinSemiMode => "NAMIDB_SEMI_JOIN_SEMI_MODE",
            Switch::DecorrelateCostGate => "NAMIDB_DECORRELATE_COST_GATE",
        }
    }

    fn bit(self) -> u16 {
        1 << (self as u8)
    }
}

fn env_off(name: &str) -> bool {
    std::env::var(name)
        .map(|raw| matches!(raw.trim(), "0" | "false" | "off" | "no"))
        .unwrap_or(false)
}

/// The process-wide mask of enabled switches, read once from the
/// environment.
fn process_mask() -> u16 {
    static MASK: OnceLock<u16> = OnceLock::new();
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
            .fold(0u16, |mask, switch| mask | switch.bit())
    })
}

thread_local! {
    static TEST_MASK: Cell<Option<u16>> = const { Cell::new(None) };
}

/// Whether `switch` is on for the current statement.
pub fn enabled(switch: Switch) -> bool {
    let mask = TEST_MASK.with(Cell::get).unwrap_or_else(process_mask);
    mask & switch.bit() != 0
}

/// Mask with every switch on.
pub const ALL_ON: u16 = 0xff;
/// Mask with every switch off: the 3.5.4 paths.
pub const ALL_OFF: u16 = 0;

/// Override the switches on the CURRENT thread (`None` restores the
/// process setting). For differential tests.
pub fn set_switches_for_tests(mask: Option<u16>) {
    TEST_MASK.with(|cell| cell.set(mask));
}

/// Mask with every switch on except `off`.
pub fn all_but(off: &[Switch]) -> u16 {
    off.iter().fold(ALL_ON, |mask, switch| mask & !switch.bit())
}

macro_rules! counters {
    ($($field:ident => $static:ident: $doc:literal),* $(,)?) => {
        $(
            #[doc = $doc]
            static $static: AtomicU64 = AtomicU64::new(0);
        )*

        /// Process-wide route counters of the 3.6 graph paths.
        #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
        pub struct GraphRouteCounters {
            $(
                #[doc = $doc]
                pub $field: u64,
            )*
        }

        /// Current values of every graph route counter.
        pub fn counters() -> GraphRouteCounters {
            GraphRouteCounters {
                $($field: $static.load(Ordering::Relaxed),)*
            }
        }
    };
}

counters! {
    cap_exits => CAP_EXITS: "Expansions that stopped inside a seed once a pushed-down row budget was met.",
    multihop_stub_levels => MULTIHOP_STUB_LEVELS: "Variable-length expansion levels whose endpoints were proven by id, not hydrated.",
    expand_subwindows => EXPAND_SUBWINDOWS: "Endpoint batches resolved for a single-hop seed window cut into sub-windows.",
    varlen_level_windows => VARLEN_LEVEL_WINDOWS: "Seed windows of a variable-length expansion run level by level.",
    varlen_level_reads => VARLEN_LEVEL_READS: "Batched adjacency reads of whole variable-length levels.",
    projected_bindings => PROJECTED_BINDINGS: "Node bindings that kept only the properties the statement reads.",
    projected_dropped_properties => PROJECTED_DROPPED_PROPERTIES: "Properties left out of projected node bindings.",
    semi_apply_capped_rows => SEMI_APPLY_CAPPED_ROWS: "Outer rows of a correlated [NOT] EXISTS answered by a first-match probe.",
    semi_join_semi_builds => SEMI_JOIN_SEMI_BUILDS: "Decorrelated [NOT] EXISTS build sides that emitted each seed once.",
    decorrelation_kept => DECORRELATION_KEPT: "Optimizer passes that kept a [NOT] EXISTS correlated because its outer side is anchored or small (planning, not execution).",
    expand_hydrated_ids => EXPAND_HYDRATED_IDS: "Endpoint ids an expansion read as whole nodes (batched or point reads).",
}

thread_local! {
    static THREAD_HYDRATED_IDS: Cell<u64> = const { Cell::new(0) };
}

/// Endpoint ids the expansions run on THIS thread read as whole nodes, since
/// the thread started. For tests (a current-thread runtime runs the whole
/// statement on the test thread).
pub fn thread_expand_hydrated_ids() -> u64 {
    THREAD_HYDRATED_IDS.with(Cell::get)
}

pub(crate) fn record_expand_hydration(ids: usize) {
    bump(&EXPAND_HYDRATED_IDS, ids as u64);
    THREAD_HYDRATED_IDS.with(|cell| cell.set(cell.get().saturating_add(ids as u64)));
}

fn bump(counter: &AtomicU64, by: u64) {
    counter.fetch_add(by, Ordering::Relaxed);
}

pub(crate) fn record_cap_exit() {
    bump(&CAP_EXITS, 1);
}
pub(crate) fn record_multihop_stub_level() {
    bump(&MULTIHOP_STUB_LEVELS, 1);
}
pub(crate) fn record_expand_subwindow() {
    bump(&EXPAND_SUBWINDOWS, 1);
}
pub(crate) fn record_varlen_level_window() {
    bump(&VARLEN_LEVEL_WINDOWS, 1);
}
pub(crate) fn record_varlen_level_read() {
    bump(&VARLEN_LEVEL_READS, 1);
}
pub(crate) fn record_projected_binding(dropped: usize) {
    bump(&PROJECTED_BINDINGS, 1);
    bump(&PROJECTED_DROPPED_PROPERTIES, dropped as u64);
}
pub(crate) fn record_semi_apply_capped(rows: usize) {
    bump(&SEMI_APPLY_CAPPED_ROWS, rows as u64);
}
pub(crate) fn record_semi_join_semi_build() {
    bump(&SEMI_JOIN_SEMI_BUILDS, 1);
}
pub(crate) fn record_decorrelation_kept() {
    bump(&DECORRELATION_KEPT, 1);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn thread_override_wins_and_clears() {
        set_switches_for_tests(Some(ALL_OFF));
        assert!(!enabled(Switch::CapExit));
        set_switches_for_tests(Some(all_but(&[Switch::CapExit])));
        assert!(!enabled(Switch::CapExit));
        assert!(enabled(Switch::LevelVarLength));
        set_switches_for_tests(None);
    }
}
