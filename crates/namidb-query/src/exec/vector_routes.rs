//! Switches and route counters of the 3.6 filtered vector and hybrid paths
//! (and of the filtered text leg's fallbacks).
//!
//! A filtered vector search (`search.vector` / `search.hybrid` with a
//! `filter`, or `MATCH ... WHERE ... ORDER BY similarity LIMIT k`) can be
//! answered by several routes: the index applying the filter natively, a
//! probe restricted to the filter's member set, an exact scan of that set,
//! and so on. Every 3.6 change below alters which route answers and what it
//! costs, never the contract of the answer. Each has an environment switch
//! that restores the 3.5.5 behaviour (`=0`), and
//! `NAMIDB_VECTOR_FILTER_LEGACY=1` turns all of them off at once.
//!
//! Tests flip the switches per thread ([`set_switches_for_tests`], observed
//! by a current-thread `#[tokio::test]`) or for the whole process
//! ([`set_process_switches_for_tests`], for multi-threaded runtimes; such
//! tests serialize themselves).

use std::cell::Cell;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::OnceLock;

/// One switchable 3.6 filtered-vector path.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Switch {
    /// Ask the index from its metadata whether it can apply the filter's
    /// equality groups before probing with them, so a doomed native probe
    /// is never run (`NAMIDB_VECTOR_FILTER_NATIVE_CHECK`).
    NativeCheck = 0,
    /// A filter the index cannot apply, with a known selectivity below
    /// 1/8, sizes its first round to the first widening step that reaches
    /// `1.5 / selectivity` instead of stopping at x8
    /// (`NAMIDB_VECTOR_FILTER_SIZING`).
    BlindSizing = 1,
    /// A filter whose member set holds at most
    /// `NAMIDB_VECTOR_FILTER_EXACT_CAP` nodes scores exactly those nodes
    /// before any index round (`NAMIDB_VECTOR_FILTER_EXACT`).
    ExactSet = 2,
    /// A filter with a known member set the index cannot apply on its own
    /// is answered by a probe that offers only members, sized like an
    /// unfiltered search (`NAMIDB_VECTOR_MEMBER_PROBE`).
    MemberProbe = 3,
    /// Index hits are hydrated in chunks of up to 1024 nodes, two in
    /// flight, instead of 64 at a time one after another
    /// (`NAMIDB_VECTOR_HYDRATE_PIPELINE`).
    HydratePipeline = 4,
    /// An index whose descriptor says int8 but which already returns exact
    /// scores (every clustered base and Search-LSM delta) is not re-scored
    /// from hydrated nodes (`NAMIDB_VECTOR_SKIP_EXACT_RESCORE`).
    SkipExactRescore = 5,
    /// A filtered text ranking that reached its candidate cap scores the
    /// filter's members exactly instead of scanning the label
    /// (`NAMIDB_TEXT_FILTER_MEMBER_SCORE`).
    TextMemberScore = 6,
    /// 3.8: a filter the index decides natively (every conjunct a String/
    /// Bool equality group it holds postings for) is answered without
    /// building its exact member set first; native hits are re-checked on
    /// the rows they hydrate, as for any filter without a set
    /// (`NAMIDB_VECTOR_NATIVE_SKIP_MEMBERSHIP`).
    NativeSkipMembership = 7,
}

impl Switch {
    pub const ALL: [Switch; 8] = [
        Switch::NativeCheck,
        Switch::BlindSizing,
        Switch::ExactSet,
        Switch::MemberProbe,
        Switch::HydratePipeline,
        Switch::SkipExactRescore,
        Switch::TextMemberScore,
        Switch::NativeSkipMembership,
    ];

    fn env_name(self) -> &'static str {
        match self {
            Switch::NativeCheck => "NAMIDB_VECTOR_FILTER_NATIVE_CHECK",
            Switch::BlindSizing => "NAMIDB_VECTOR_FILTER_SIZING",
            Switch::ExactSet => "NAMIDB_VECTOR_FILTER_EXACT",
            Switch::MemberProbe => "NAMIDB_VECTOR_MEMBER_PROBE",
            Switch::HydratePipeline => "NAMIDB_VECTOR_HYDRATE_PIPELINE",
            Switch::SkipExactRescore => "NAMIDB_VECTOR_SKIP_EXACT_RESCORE",
            Switch::TextMemberScore => "NAMIDB_TEXT_FILTER_MEMBER_SCORE",
            Switch::NativeSkipMembership => "NAMIDB_VECTOR_NATIVE_SKIP_MEMBERSHIP",
        }
    }

    fn bit(self) -> u32 {
        1 << (self as u8)
    }
}

fn env_off(name: &str) -> bool {
    std::env::var(name)
        .map(|raw| matches!(raw.trim(), "0" | "false" | "off" | "no"))
        .unwrap_or(false)
}

fn legacy() -> bool {
    static LEGACY: OnceLock<bool> = OnceLock::new();
    *LEGACY.get_or_init(|| {
        std::env::var("NAMIDB_VECTOR_FILTER_LEGACY")
            .map(|raw| matches!(raw.trim(), "1" | "true" | "on" | "yes"))
            .unwrap_or(false)
    })
}

/// The process-wide mask of enabled switches, read once from the
/// environment.
fn env_mask() -> u32 {
    static MASK: OnceLock<u32> = OnceLock::new();
    *MASK.get_or_init(|| {
        if legacy() {
            return 0;
        }
        Switch::ALL
            .iter()
            .filter(|switch| !env_off(switch.env_name()))
            .fold(0u32, |mask, switch| mask | switch.bit())
    })
}

/// `u32::MAX`: no process-wide test override.
static PROCESS_TEST_MASK: AtomicU32 = AtomicU32::new(u32::MAX);

thread_local! {
    static TEST_MASK: Cell<Option<u32>> = const { Cell::new(None) };
}

fn mask() -> u32 {
    if let Some(mask) = TEST_MASK.with(Cell::get) {
        return mask;
    }
    match PROCESS_TEST_MASK.load(Ordering::Relaxed) {
        u32::MAX => env_mask(),
        mask => mask,
    }
}

/// Whether `switch` is on for the current statement.
pub fn enabled(switch: Switch) -> bool {
    mask() & switch.bit() != 0
}

/// Mask with every switch on.
pub const ALL_ON: u32 = 0xff;
/// Mask with every switch off: the 3.5.5 paths.
pub const ALL_OFF: u32 = 0;

/// Mask with every switch on except `off`.
pub fn all_but(off: &[Switch]) -> u32 {
    off.iter().fold(ALL_ON, |mask, switch| mask & !switch.bit())
}

/// Override the switches on the CURRENT thread (`None` restores the
/// process setting). For differential tests on a current-thread runtime.
pub fn set_switches_for_tests(mask: Option<u32>) {
    TEST_MASK.with(|cell| cell.set(mask));
}

/// Override the switches for the whole process (`None` restores the
/// environment). For differential tests on a multi-threaded runtime; a
/// thread override still wins.
pub fn set_process_switches_for_tests(mask: Option<u32>) {
    PROCESS_TEST_MASK.store(mask.unwrap_or(u32::MAX), Ordering::Relaxed);
}

/// Whether a filtered text ranking that reached its candidate cap may score
/// the filter's members exactly instead of scanning the label
/// (`NAMIDB_TEXT_FILTER_MEMBER_SCORE`, default on; also off with the
/// selective route, `NAMIDB_HYBRID_TEXT_FILTER_SELECTIVE_CAP=0`, and with
/// `NAMIDB_VECTOR_FILTER_LEGACY=1`).
pub fn text_member_score_enabled() -> bool {
    enabled(Switch::TextMemberScore)
}

/// Default of [`native_delta_hydrate_max`].
pub const DEFAULT_NATIVE_DELTA_HYDRATE_MAX: usize = 4096;

/// Most unflushed vector rows a natively decided filter re-checks by
/// hydrating them when it skips the member set
/// (`NAMIDB_VECTOR_NATIVE_DELTA_HYDRATE_MAX`, default 4096). With more, the
/// member set is built as before, so a large memtable does not cost one
/// lookup per row on every search.
pub fn native_delta_hydrate_max() -> usize {
    static MAX: OnceLock<usize> = OnceLock::new();
    *MAX.get_or_init(|| {
        std::env::var("NAMIDB_VECTOR_NATIVE_DELTA_HYDRATE_MAX")
            .ok()
            .and_then(|raw| raw.trim().parse::<usize>().ok())
            .unwrap_or(DEFAULT_NATIVE_DELTA_HYDRATE_MAX)
    })
}

static MEMBERSHIP_SKIPPED_NATIVE: AtomicU64 = AtomicU64::new(0);
static MEMBERSHIP_SKIPPED_LATE: AtomicU64 = AtomicU64::new(0);

/// A filtered search skipped its member set because the index decides the
/// filter natively (`late`: an under-filled round then needed the set after
/// all and built it). Only the `vector-index` search calls it.
#[cfg_attr(not(feature = "vector-index"), allow(dead_code))]
pub(crate) fn record_membership_skipped(late: bool) {
    if late {
        MEMBERSHIP_SKIPPED_LATE.fetch_add(1, Ordering::Relaxed);
    } else {
        MEMBERSHIP_SKIPPED_NATIVE.fetch_add(1, Ordering::Relaxed);
    }
}

/// `(skipped because the index decides the filter, then built late by an
/// under-filled round)`, process-wide.
pub fn membership_skipped_totals() -> (u64, u64) {
    (
        MEMBERSHIP_SKIPPED_NATIVE.load(Ordering::Relaxed),
        MEMBERSHIP_SKIPPED_LATE.load(Ordering::Relaxed),
    )
}

/// Default of [`exact_set_cap`]: the flat route reads whole nodes, so the
/// set stays small.
pub const DEFAULT_EXACT_SET_CAP: usize = 1024;
/// Largest accepted [`exact_set_cap`] (the flat route's own eligibility
/// cap).
pub const MAX_EXACT_SET_CAP: usize = 4096;

/// Member sets of at most this many nodes are scored exactly before any
/// index round (`NAMIDB_VECTOR_FILTER_EXACT_CAP`, default 1024, at most
/// 4096; `0` or the `ExactSet` switch off disables it).
pub fn exact_set_cap() -> usize {
    if !enabled(Switch::ExactSet) {
        return 0;
    }
    static CAP: OnceLock<usize> = OnceLock::new();
    *CAP.get_or_init(|| {
        std::env::var("NAMIDB_VECTOR_FILTER_EXACT_CAP")
            .ok()
            .and_then(|raw| raw.trim().parse::<usize>().ok())
            .unwrap_or(DEFAULT_EXACT_SET_CAP)
            .min(MAX_EXACT_SET_CAP)
    })
}

/// Default of [`member_probe_max_selectivity`]: the share at which the
/// 3.5.5 diluted `x8` round is expected to fill `k` (`1.5 / 8`, the same
/// margin the blind sizing uses), so a broader filter keeps that round.
pub const DEFAULT_MEMBER_PROBE_MAX_SELECTIVITY: f64 = 1.5 / 8.0;

/// The member probe answers only filters that admit less than this share
/// of the label (`NAMIDB_VECTOR_MEMBER_PROBE_MAX_SELECTIVITY`, default
/// 0.1875; `1` restores 3.6.0-rc1, where every known member set was
/// probed). A broad filter is cheaper on the diluted round, which reads
/// no id blocks and returns 3.5.5's rows.
pub fn member_probe_max_selectivity() -> f64 {
    static CAP: OnceLock<f64> = OnceLock::new();
    *CAP.get_or_init(|| {
        std::env::var("NAMIDB_VECTOR_MEMBER_PROBE_MAX_SELECTIVITY")
            .ok()
            .and_then(|raw| raw.trim().parse::<f64>().ok())
            .filter(|share| share.is_finite() && *share > 0.0)
            .unwrap_or(DEFAULT_MEMBER_PROBE_MAX_SELECTIVITY)
    })
}

/// 3.6 r3 (ab2-03): whether an eligible member probe runs as the first
/// round (`NAMIDB_VECTOR_MEMBER_PROBE_FIRST=1`, 3.6.0-rc3). By default the
/// 3.5.5 first round runs first and the 3.5.5 member scan follows an
/// under-filled one (see [`member_probe_deferred`]).
pub fn member_probe_first() -> bool {
    if let Some(first) = MEMBER_PROBE_FIRST_TEST.with(Cell::get) {
        return first;
    }
    static FIRST: OnceLock<bool> = OnceLock::new();
    *FIRST.get_or_init(|| {
        std::env::var("NAMIDB_VECTOR_MEMBER_PROBE_FIRST")
            .map(|raw| matches!(raw.trim(), "1" | "true" | "on" | "yes"))
            .unwrap_or(false)
    })
}

/// 3.6 r3 (ab2-03, second pass): whether an eligible member probe takes the
/// member scan's place after an under-filled first round
/// (`NAMIDB_VECTOR_MEMBER_PROBE_DEFERRED=1`). Off by default: the 3.5.5
/// member scan answers there. On a large test store (~386k rows, filters of
/// 2-19 %) the dense probe after the first round read 310-390k rows, as
/// many as the member scan, but scored and re-ranked them all, and cost
/// 1.3-2x the member scan's time; nothing available at plan time (member
/// count, selectivity, the base's page layout is not visible here) predicts
/// the rare base where it reads fewer rows, so the 3.5.5 route stays.
pub fn member_probe_deferred() -> bool {
    if let Some(deferred) = MEMBER_PROBE_DEFERRED_TEST.with(Cell::get) {
        return deferred;
    }
    static DEFERRED: OnceLock<bool> = OnceLock::new();
    *DEFERRED.get_or_init(|| {
        std::env::var("NAMIDB_VECTOR_MEMBER_PROBE_DEFERRED")
            .map(|raw| matches!(raw.trim(), "1" | "true" | "on" | "yes"))
            .unwrap_or(false)
    })
}

/// Force [`member_probe_deferred`] on the CURRENT thread (`None` restores
/// the environment). For differential tests on a current-thread runtime.
pub fn set_member_probe_deferred_for_tests(deferred: Option<bool>) {
    MEMBER_PROBE_DEFERRED_TEST.with(|cell| cell.set(deferred));
}

thread_local! {
    static MEMBER_PROBE_DEFERRED_TEST: Cell<Option<bool>> = const { Cell::new(None) };
    static MEMBER_PROBE_FIRST_TEST: Cell<Option<bool>> = const { Cell::new(None) };
    static THREAD_MEMBER_PROBES_DEFERRED: Cell<u64> = const { Cell::new(0) };
}

static MEMBER_PROBES_DEFERRED: AtomicU64 = AtomicU64::new(0);

/// Force [`member_probe_first`] on the CURRENT thread (`None` restores the
/// environment). For differential tests on a current-thread runtime.
pub fn set_member_probe_first_for_tests(first: Option<bool>) {
    MEMBER_PROBE_FIRST_TEST.with(|cell| cell.set(first));
}

/// A member probe ran after an under-filled first round (in the place of
/// the member scan). Only the `vector-index` search calls it.
#[cfg_attr(not(feature = "vector-index"), allow(dead_code))]
pub(crate) fn record_member_probe_deferred() {
    MEMBER_PROBES_DEFERRED.fetch_add(1, Ordering::Relaxed);
    THREAD_MEMBER_PROBES_DEFERRED.with(|cell| cell.set(cell.get().saturating_add(1)));
}

/// Member probes run after an under-filled first round, process-wide.
pub fn member_probes_deferred_total() -> u64 {
    MEMBER_PROBES_DEFERRED.load(Ordering::Relaxed)
}

/// Member probes run after an under-filled first round on this thread.
pub fn thread_member_probes_deferred() -> u64 {
    THREAD_MEMBER_PROBES_DEFERRED.with(Cell::get)
}

/// The route that answered one filtered vector search (or the dense leg of
/// a filtered hybrid search).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum Route {
    /// The index applied every filter group natively and filled `k`.
    Native = 0,
    /// A probe restricted to the filter's members answered.
    MemberProbe = 1,
    /// Every member was scored from the index's codes (the 3.5.3 member
    /// scan).
    MemberScan = 2,
    /// The index searched a small, complete equality-sidecar set.
    CappedIndex = 3,
    /// An unfiltered index top-k was checked against the filter.
    Diluted = 4,
    /// A small equality-sidecar set was scored exactly (flat route).
    CappedFlat = 5,
    /// The filter's member set was small enough to score exactly before
    /// any index round (flat route).
    MembershipFlat = 6,
    /// A round under-filled and the filter proved selective, so its
    /// admitted nodes were scored exactly (flat route).
    SelectiveFlat = 7,
    /// The filter provably admits no node: answered empty, nothing probed.
    Empty = 8,
    /// The exact scan of the label answered (no usable index, or every
    /// index route under-filled).
    Flat = 9,
}

impl Route {
    pub const ALL: [Route; 10] = [
        Route::Native,
        Route::MemberProbe,
        Route::MemberScan,
        Route::CappedIndex,
        Route::Diluted,
        Route::CappedFlat,
        Route::MembershipFlat,
        Route::SelectiveFlat,
        Route::Empty,
        Route::Flat,
    ];

    pub fn as_str(self) -> &'static str {
        match self {
            Route::Native => "native",
            Route::MemberProbe => "member_probe",
            Route::MemberScan => "member_scan",
            Route::CappedIndex => "capped_index",
            Route::Diluted => "diluted",
            Route::CappedFlat => "capped_flat",
            Route::MembershipFlat => "membership_flat",
            Route::SelectiveFlat => "selective_flat",
            Route::Empty => "empty",
            Route::Flat => "flat",
        }
    }

    fn slot(self) -> usize {
        self as usize
    }
}

/// Why a filtered `search.bm25` / hybrid sparse leg fell back to the exact
/// scan of the label.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum TextFallback {
    /// The widening rounds reached the candidate cap without `k` survivors.
    CandidateCap = 0,
    /// The index referenced a node that no longer exists.
    MissingNode = 1,
    /// The full-text index is still building.
    Building = 2,
    /// No index served the label, or its answer was unusable.
    NoIndex = 3,
    /// Not a scan: the candidate cap was reached and the filter's members
    /// (a small share of the label) were scored exactly instead.
    MemberScored = 4,
    /// Not a scan (3.6 c-v2): the index ranked only the filter's members
    /// (each segment's postings masked to them), before or instead of the
    /// widening rounds.
    MemberMask = 5,
}

impl TextFallback {
    pub const ALL: [TextFallback; 6] = [
        TextFallback::CandidateCap,
        TextFallback::MissingNode,
        TextFallback::Building,
        TextFallback::NoIndex,
        TextFallback::MemberScored,
        TextFallback::MemberMask,
    ];

    pub fn as_str(self) -> &'static str {
        match self {
            TextFallback::CandidateCap => "candidate_cap",
            TextFallback::MissingNode => "missing_node",
            TextFallback::Building => "building",
            TextFallback::NoIndex => "no_index",
            TextFallback::MemberScored => "member_scored",
            TextFallback::MemberMask => "member_mask",
        }
    }
}

#[allow(clippy::declare_interior_mutable_const)]
const ZERO: AtomicU64 = AtomicU64::new(0);
static ROUTES: [AtomicU64; 10] = [ZERO; 10];
static TEXT_FALLBACKS: [AtomicU64; 6] = [ZERO; 6];
static FILTERED_STATEMENTS: AtomicU64 = AtomicU64::new(0);
static FILTERED_ROUNDS: AtomicU64 = AtomicU64::new(0);
static HYDRATE_CALLS: AtomicU64 = AtomicU64::new(0);
static HYDRATE_IDS: AtomicU64 = AtomicU64::new(0);
static RESCORE_SKIPPED: AtomicU64 = AtomicU64::new(0);

thread_local! {
    static THREAD_ROUTES: [Cell<u64>; 10] = const { [const { Cell::new(0) }; 10] };
    static THREAD_ROUNDS: Cell<u64> = const { Cell::new(0) };
    static THREAD_HYDRATE_CALLS: Cell<u64> = const { Cell::new(0) };
    static THREAD_HYDRATE_IDS: Cell<u64> = const { Cell::new(0) };
    static THREAD_TEXT_FALLBACKS: [Cell<u64>; 6] = const { [const { Cell::new(0) }; 6] };
    static THREAD_INDEX_FETCH: Cell<u64> = const { Cell::new(0) };
}

/// One vector index search asked for `count` hits (its `k'`, before the
/// merge truncates to `k`). Per thread only, for tests of the probe width.
#[cfg_attr(not(feature = "vector-index"), allow(dead_code))]
pub(crate) fn record_index_fetch(count: usize) {
    THREAD_INDEX_FETCH.with(|cell| cell.set(cell.get().saturating_add(count as u64)));
}

/// One filtered statement answered by `route` after `rounds` index probes.
pub(crate) fn record_route(route: Route, rounds: usize) {
    ROUTES[route.slot()].fetch_add(1, Ordering::Relaxed);
    FILTERED_STATEMENTS.fetch_add(1, Ordering::Relaxed);
    FILTERED_ROUNDS.fetch_add(rounds as u64, Ordering::Relaxed);
    THREAD_ROUTES.with(|cells| {
        let cell = &cells[route.slot()];
        cell.set(cell.get().saturating_add(1));
    });
    THREAD_ROUNDS.with(|cell| cell.set(cell.get().saturating_add(rounds as u64)));
}

/// One `batch_lookup_nodes` call of `ids` nodes made to hydrate (or
/// re-score) index hits.
#[cfg_attr(not(feature = "vector-index"), allow(dead_code))]
pub(crate) fn record_hydrate_call(ids: usize) {
    HYDRATE_CALLS.fetch_add(1, Ordering::Relaxed);
    HYDRATE_IDS.fetch_add(ids as u64, Ordering::Relaxed);
    THREAD_HYDRATE_CALLS.with(|cell| cell.set(cell.get().saturating_add(1)));
    THREAD_HYDRATE_IDS.with(|cell| cell.set(cell.get().saturating_add(ids as u64)));
}

/// A search on an int8-described index whose scores were already exact
/// skipped its re-score hydration.
#[cfg_attr(not(feature = "vector-index"), allow(dead_code))]
pub(crate) fn record_rescore_skipped() {
    RESCORE_SKIPPED.fetch_add(1, Ordering::Relaxed);
}

/// A filtered text ranking fell back to the exact scan for `reason`.
pub(crate) fn record_text_fallback(reason: TextFallback) {
    TEXT_FALLBACKS[reason as usize].fetch_add(1, Ordering::Relaxed);
    THREAD_TEXT_FALLBACKS.with(|cells| {
        let cell = &cells[reason as usize];
        cell.set(cell.get().saturating_add(1));
    });
}

/// Process-wide counters of the filtered vector and text routes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VectorRouteCounters {
    routes: [u64; 10],
    text_fallbacks: [u64; 6],
    /// Filtered vector statements that recorded a route.
    pub filtered_statements: u64,
    /// Index probes those statements made.
    pub filtered_rounds: u64,
    /// `batch_lookup_nodes` calls made to hydrate or re-score index hits.
    pub hydrate_calls: u64,
    /// Node ids those calls asked for.
    pub hydrate_ids: u64,
    /// Searches whose int8 re-score was skipped because scores were exact.
    pub rescore_skipped: u64,
}

impl VectorRouteCounters {
    pub fn route(&self, route: Route) -> u64 {
        self.routes[route.slot()]
    }

    pub fn text_fallback(&self, reason: TextFallback) -> u64 {
        self.text_fallbacks[reason as usize]
    }
}

/// Current values of every counter.
pub fn counters() -> VectorRouteCounters {
    let mut out = VectorRouteCounters {
        filtered_statements: FILTERED_STATEMENTS.load(Ordering::Relaxed),
        filtered_rounds: FILTERED_ROUNDS.load(Ordering::Relaxed),
        hydrate_calls: HYDRATE_CALLS.load(Ordering::Relaxed),
        hydrate_ids: HYDRATE_IDS.load(Ordering::Relaxed),
        rescore_skipped: RESCORE_SKIPPED.load(Ordering::Relaxed),
        ..Default::default()
    };
    for (slot, counter) in ROUTES.iter().enumerate() {
        out.routes[slot] = counter.load(Ordering::Relaxed);
    }
    for (slot, counter) in TEXT_FALLBACKS.iter().enumerate() {
        out.text_fallbacks[slot] = counter.load(Ordering::Relaxed);
    }
    out
}

/// What the statements run on THIS thread recorded since it started (a
/// current-thread runtime runs a whole statement on the test thread).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ThreadRouteCounts {
    routes: [u64; 10],
    text_fallbacks: [u64; 6],
    /// Index probes made by filtered statements.
    pub rounds: u64,
    /// `batch_lookup_nodes` calls made to hydrate or re-score index hits.
    pub hydrate_calls: u64,
    /// Node ids those calls asked for.
    pub hydrate_ids: u64,
    /// Hits vector index searches asked for (the sum of their `k'`).
    pub index_fetch: u64,
}

impl ThreadRouteCounts {
    pub fn route(&self, route: Route) -> u64 {
        self.routes[route.slot()]
    }

    pub fn text_fallback(&self, reason: TextFallback) -> u64 {
        self.text_fallbacks[reason as usize]
    }

    /// `self - earlier`, field by field.
    pub fn since(&self, earlier: &ThreadRouteCounts) -> ThreadRouteCounts {
        let mut out = ThreadRouteCounts {
            rounds: self.rounds - earlier.rounds,
            hydrate_calls: self.hydrate_calls - earlier.hydrate_calls,
            hydrate_ids: self.hydrate_ids - earlier.hydrate_ids,
            index_fetch: self.index_fetch - earlier.index_fetch,
            ..Default::default()
        };
        for slot in 0..out.routes.len() {
            out.routes[slot] = self.routes[slot] - earlier.routes[slot];
        }
        for slot in 0..out.text_fallbacks.len() {
            out.text_fallbacks[slot] = self.text_fallbacks[slot] - earlier.text_fallbacks[slot];
        }
        out
    }
}

/// Counts recorded on the current thread (for tests).
pub fn thread_counts() -> ThreadRouteCounts {
    let mut out = ThreadRouteCounts {
        rounds: THREAD_ROUNDS.with(Cell::get),
        hydrate_calls: THREAD_HYDRATE_CALLS.with(Cell::get),
        hydrate_ids: THREAD_HYDRATE_IDS.with(Cell::get),
        index_fetch: THREAD_INDEX_FETCH.with(Cell::get),
        ..Default::default()
    };
    THREAD_ROUTES.with(|cells| {
        for (slot, cell) in cells.iter().enumerate() {
            out.routes[slot] = cell.get();
        }
    });
    THREAD_TEXT_FALLBACKS.with(|cells| {
        for (slot, cell) in cells.iter().enumerate() {
            out.text_fallbacks[slot] = cell.get();
        }
    });
    out
}

/// Smallest widening step of the filtered vector search (x8, x32, x128,
/// x512) that reaches `sized`, with the number of rounds left from it
/// (so the x512 ceiling of the widening loop still holds).
#[cfg_attr(not(feature = "vector-index"), allow(dead_code))]
pub(crate) fn first_blind_step_at_least(sized: usize) -> (usize, usize) {
    const STEPS: [usize; 4] = [8, 32, 128, 512];
    for (position, step) in STEPS.iter().enumerate() {
        if *step >= sized {
            return (*step, STEPS.len() - position);
        }
    }
    (512, 1)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn thread_override_wins_and_clears() {
        set_switches_for_tests(Some(ALL_OFF));
        assert!(!enabled(Switch::MemberProbe));
        assert_eq!(exact_set_cap(), 0);
        set_switches_for_tests(Some(all_but(&[Switch::MemberProbe])));
        assert!(!enabled(Switch::MemberProbe));
        assert!(enabled(Switch::HydratePipeline));
        set_switches_for_tests(None);
    }

    #[test]
    fn blind_steps_never_narrow_the_last_round() {
        assert_eq!(first_blind_step_at_least(1), (8, 4));
        assert_eq!(first_blind_step_at_least(9), (32, 3));
        assert_eq!(first_blind_step_at_least(18), (32, 3));
        assert_eq!(first_blind_step_at_least(33), (128, 2));
        assert_eq!(first_blind_step_at_least(512), (512, 1));
        assert_eq!(first_blind_step_at_least(100_000), (512, 1));
    }
}
