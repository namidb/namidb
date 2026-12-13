//! 3.6 fmw: concurrent auto-commit write statements.
//!
//! A write statement used to hold its namespace's writer from the first row
//! it read to its last staged mutation, so concurrent writers queued behind
//! one another. Here an eligible auto-commit statement (HTTP, or a Bolt RUN
//! outside an explicit transaction) instead:
//!
//! 1. takes the writer briefly to fork it — a private session over the
//!    committed and staged state, registered in the namespace's footprint
//!    log ([`namidb_storage::concurrent`]);
//! 2. releases the writer and executes against the fork, recording the
//!    predicates it reads and buffering its writes;
//! 3. retakes the writer, validates that nothing it read was written since
//!    the fork, and stages its writes through the ordinary chokepoints —
//!    then commits exactly as any statement (group commit or inline).
//!
//! A conflict re-runs the statement on a new fork (`NAMIDB_WRITE_CONFLICT_RETRIES`,
//! default 2) and then runs it the 3.5.5 way, holding the writer. So does a
//! statement whose optimistic attempts used up their share of the deadline
//! (`NAMIDB_CONCURRENT_WRITES_DEADLINE_PCT`, default 50) or that the shared
//! memory pool or the process ceiling stopped on a fork. So do DDL,
//! explicit transactions, plans outside the whitelist in
//! [`namidb_query::exec::concurrent`], statements that would need a label
//! scan to populate an index, and anything a fork reports it cannot
//! describe. `NAMIDB_CONCURRENT_WRITES=0` restores 3.5.5 exactly;
//! `NAMIDB_CONCURRENT_WRITES_MAX` (default 64) bounds the forks in flight
//! per namespace (beyond it statements wait for the writer, as before); 3.6
//! c-write adds a process-wide bound (`NAMIDB_CONCURRENT_WRITES_MAX_TOTAL`,
//! default 128). `NAMIDB_CONCURRENT_WRITES_SCALE_BY_CPU=2` opts into the 3.6
//! S1 wider bounds (32 per CPU within 64..=256, and 256), `=1` the 3.6
//! pre-fix CPU scaling.

use std::future::Future;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Instant;

use namidb_query::exec::concurrent::{self as query, ConcurrentRun, Prepared};
use namidb_query::exec::ExecError;
use namidb_query::{LogicalPlan, Params, QueryMemoryBudget, WriteProgress};
use namidb_storage::{ConcurrentConflict, SnapshotCell, WriterSession};
use tokio::sync::OwnedMutexGuard;

fn env_usize(name: &str, default: usize) -> usize {
    std::env::var(name)
        .ok()
        .and_then(|value| value.trim().parse().ok())
        .unwrap_or(default)
}

/// `NAMIDB_CONCURRENT_WRITES_FORK_MEMTABLE_SHARE=1` (default off): before a
/// fork starts, every fork in flight and the new one are each assumed to
/// take up to the buffered rows' bytes in lookups, and the fork starts only
/// when that still leaves the process below its reclaim threshold. It was
/// the guard while a fork's write-lookup map builds were charged to nothing
/// (each fork built its own, uncharged); now those builds are shared and
/// charged to the statement as they grow, and the ledger
/// ([`fork_ledger`]) counts what the forks in flight take. Measured with
/// the guard on: about half the forks of 64 one-row writers held back and
/// a third less throughput, with no kill avoided.
fn fork_memtable_share() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("NAMIDB_CONCURRENT_WRITES_FORK_MEMTABLE_SHARE")
            .is_ok_and(|value| value.trim() == "1")
    })
}

/// Bytes the forks in flight plus one more may still take that resident
/// memory does not show yet (see [`fork_memtable_share`]). The buffered rows
/// are the live memtable plus the rows a flush took out of it that are still
/// held ([`namidb_storage::flush_rows_in_flight_bytes`]: the frozen rows of
/// a flush under the writer lock, and the rows an installed flush released
/// while forks that started before still read them).
/// `NAMIDB_CONCURRENT_WRITES_FORK_FLUSH_ROWS=0` leaves them out (the live
/// memtable alone, as before).
fn fork_uncharged_estimate(live_forks: usize, memtable_bytes: usize) -> usize {
    if !fork_memtable_share() {
        return 0;
    }
    memtable_share_bytes(live_forks, memtable_bytes)
}

fn memtable_share_bytes(live_forks: usize, memtable_bytes: usize) -> usize {
    let flushing = if fork_flush_rows() {
        namidb_storage::flush_rows_in_flight_bytes()
    } else {
        0
    };
    live_forks
        .saturating_add(1)
        .saturating_mul(memtable_bytes.saturating_add(flushing))
}

/// `NAMIDB_CONCURRENT_WRITES_FORK_LEDGER` (default on): fork admission
/// counts what the forks already admitted may still take. Each fork reserves
/// the working set recent forks reached (their statement budgets' peak,
/// which includes everything a fork charges as it grows: staged rows, read
/// set, decoded rows and write-lookup map builds; at least
/// [`FORK_RESERVATION_FLOOR`]) from its start until it ends, and a fork
/// starts only if resident memory plus every reservation in flight plus its
/// own stays below the reclaim threshold. The estimate follows a larger peak
/// at once and decays over about 16 smaller ones. `0` leaves the forks in
/// flight out of the check.
fn fork_ledger() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("NAMIDB_CONCURRENT_WRITES_FORK_LEDGER")
            .map_or(true, |value| value.trim() != "0")
    })
}

/// Smallest reservation a fork takes in the ledger.
const FORK_RESERVATION_FLOOR: usize = 1 << 20;

/// Bytes the forks in flight reserved, process-wide (see [`fork_ledger`]).
static FORK_RESERVED: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
/// Working set recent forks reached (decaying maximum of their peaks).
static FORK_EXPECTED: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// The ledger's reservations in flight and the next fork's reservation.
pub(crate) fn fork_ledger_bytes() -> (usize, usize) {
    (
        FORK_RESERVED.load(Ordering::Relaxed),
        fork_reservation(
            FORK_EXPECTED.load(Ordering::Relaxed),
            crate::memory::process_ceiling(),
        ),
    )
}

/// One fork's reservation from the decaying peak `expected`: at least
/// [`FORK_RESERVATION_FLOOR`] and, 3.8 W9, at most a sixteenth of the
/// process ceiling (when there is one). One fork that peaked high (a large
/// batch) used to make every following fork reserve that peak, so on a
/// small plan a few forks filled the ledger and statements fell back to the
/// writer.
fn fork_reservation(expected: usize, ceiling: usize) -> usize {
    let capped = if ceiling > 0 {
        expected.min(ceiling / FORK_RESERVATION_CEILING_DIVISOR)
    } else {
        expected
    };
    capped.max(FORK_RESERVATION_FLOOR)
}

/// 3.8 W9: a fork reserves at most `ceiling / 16`.
const FORK_RESERVATION_CEILING_DIVISOR: usize = 16;

/// A finished fork reached `peak` bytes: a larger peak becomes the estimate
/// at once, a smaller one moves it down by a sixteenth of the gap.
fn note_fork_peak(peak: usize) {
    let mut old = FORK_EXPECTED.load(Ordering::Relaxed);
    while let Err(actual) = FORK_EXPECTED.compare_exchange_weak(
        old,
        next_fork_expected(old, peak),
        Ordering::Relaxed,
        Ordering::Relaxed,
    ) {
        old = actual;
    }
}

fn next_fork_expected(old: usize, peak: usize) -> usize {
    if peak >= old {
        peak
    } else {
        old - (old - peak) / 16
    }
}

/// One fork's reservation in the ledger, returned when it is dropped.
struct ForkReservation(usize);

impl ForkReservation {
    fn take(bytes: usize) -> Self {
        FORK_RESERVED.fetch_add(bytes, Ordering::Relaxed);
        Self(bytes)
    }
}

impl Drop for ForkReservation {
    fn drop(&mut self) {
        FORK_RESERVED.fetch_sub(self.0, Ordering::Relaxed);
    }
}

/// What the ledger adds to the next fork's admission check, and what that
/// fork reserves: `(0, 0)` with [`fork_ledger`] off.
fn fork_ledger_estimate() -> (usize, usize) {
    if !fork_ledger() {
        return (0, 0);
    }
    let (reserved, next) = fork_ledger_bytes();
    (reserved.saturating_add(next), next)
}

/// `NAMIDB_CONCURRENT_WRITES_ROOM_WAIT` (milliseconds, default 500; `0` =
/// the 3.6 behaviour): a statement that finds no memory room for a fork
/// releases the writer and waits, at most this long and never past its
/// optimistic deadline, for resident memory to come back under the
/// threshold (forks in flight end, freed memory is returned), then checks
/// again under the writer; only then does it run on the writer. Without
/// the wait, every statement of a burst that met a full process ran
/// serially on the writer even when the pressure lasted a moment.
fn room_wait() -> std::time::Duration {
    static WAIT: std::sync::OnceLock<std::time::Duration> = std::sync::OnceLock::new();
    *WAIT.get_or_init(|| {
        let millis = std::env::var("NAMIDB_CONCURRENT_WRITES_ROOM_WAIT")
            .ok()
            .and_then(|raw| raw.trim().parse::<u64>().ok())
            .unwrap_or(500);
        std::time::Duration::from_millis(millis)
    })
}

/// How often a statement waiting for fork room checks it.
const ROOM_WAIT_POLL: std::time::Duration = std::time::Duration::from_millis(10);

/// Statements that waited for fork room, and those that found it.
static ROOM_WAITS: AtomicU64 = AtomicU64::new(0);
static ROOM_WAITS_ADMITTED: AtomicU64 = AtomicU64::new(0);

/// `(waits, admitted)` (see [`room_wait`]).
pub(crate) fn room_wait_counts() -> (u64, u64) {
    (
        ROOM_WAITS.load(Ordering::Relaxed),
        ROOM_WAITS_ADMITTED.load(Ordering::Relaxed),
    )
}

/// How long this statement may wait for fork room: [`room_wait`], cut to
/// what is left of `deadline`. `None` when that is nothing.
fn room_wait_for(
    wait: std::time::Duration,
    deadline: Option<Instant>,
) -> Option<std::time::Duration> {
    let left = deadline.map_or(wait, |deadline| {
        wait.min(deadline.saturating_duration_since(Instant::now()))
    });
    (!left.is_zero()).then_some(left)
}

/// Wait up to `wait` for `has_room`, polling; stops early on a cancel.
/// Whether room was seen.
async fn wait_for_room(wait: std::time::Duration, has_room: impl Fn() -> bool) -> bool {
    let until = tokio::time::Instant::now() + wait;
    loop {
        if cancel_raised() {
            return false;
        }
        if has_room() {
            return true;
        }
        let now = tokio::time::Instant::now();
        if now >= until {
            return false;
        }
        tokio::time::sleep_until(until.min(now + ROOM_WAIT_POLL)).await;
    }
}

fn fork_flush_rows() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("NAMIDB_CONCURRENT_WRITES_FORK_FLUSH_ROWS")
            .map_or(true, |value| value.trim() != "0")
    })
}

/// `NAMIDB_CONCURRENT_WRITES` (default on; `0` = 3.5.5 single-writer
/// execution).
pub(crate) fn enabled() -> bool {
    std::env::var("NAMIDB_CONCURRENT_WRITES").map_or(true, |value| value.trim() != "0")
}

/// `NAMIDB_CONCURRENT_WRITES_MAX`: forks in flight per namespace (default
/// 64; `0` disables; 3.6.0-rc1 had 16). At 16, 32 small-MERGE clients sent a
/// third of their statements to the writer on admission, which made 32
/// clients slower than 16 and their p99 worse than 3.5.5.
pub(crate) fn max_in_flight() -> usize {
    env_usize("NAMIDB_CONCURRENT_WRITES_MAX", default_max_in_flight())
}

/// Default of [`max_in_flight`]. 3.6 c-write (SRV-6): sized from the CPUs
/// the process may use, 32 per CPU within 32..=256 (64 on two CPUs, the
/// fixed default before). `NAMIDB_CONCURRENT_WRITES_MAX=64` restores it.
///
/// 3.6 cf-writes (WP-6): each fork pins a blocking-pool thread for its whole
/// run (I/O waits included), next to the reads and the off-runtime writes on
/// the same 512-thread pool, so 3.6.0 shipped the fixed 64.
///
/// 3.6 S1: with the writer section no longer copying the manifest per fork,
/// 64 forks left many-core hosts idle while statements beyond them queued
/// for the writer (admission fallbacks at 256 connections). The
/// wider bound is 32 per CPU within 64..=256, and [`max_in_flight_total`]
/// keeps at least [`BLOCKING_POOL_RESERVED`] threads of the pool for reads
/// and file I/O. Until its read-interference gate has run, 3.6.1 keeps the
/// 3.6.0 defaults (64 per namespace, 128 per process) and the wider bound is
/// an opt-in: `NAMIDB_CONCURRENT_WRITES_SCALE_BY_CPU=2`. `=1` keeps the 3.6
/// pre-fix scaling (32 per CPU within 32..=256, 128 per process), as in
/// 3.6.0.
fn default_max_in_flight() -> usize {
    match scale_mode() {
        ScaleMode::Fixed => FIXED_MAX_IN_FLIGHT,
        ScaleMode::PreFix => max_in_flight_for_cpus(process_cpus()),
        ScaleMode::Wide => default_max_in_flight_for_cpus(process_cpus()),
    }
}

/// The 3.6.0 per-namespace default.
const FIXED_MAX_IN_FLIGHT: usize = 64;
/// The 3.6.0 process-wide default.
const FIXED_MAX_IN_FLIGHT_TOTAL: usize = 128;
/// Tokio's blocking pool (the server keeps its default size).
const BLOCKING_POOL_THREADS: usize = 512;
/// Blocking-pool threads the fork bound leaves to reads, off-runtime writes
/// and blocking file I/O.
const BLOCKING_POOL_RESERVED: usize = 128;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ScaleMode {
    /// Unset or `NAMIDB_CONCURRENT_WRITES_SCALE_BY_CPU=0`: 3.6.0's fixed
    /// bounds (the default).
    Fixed,
    /// `NAMIDB_CONCURRENT_WRITES_SCALE_BY_CPU=1`: 3.6 pre-fix scaling.
    PreFix,
    /// `NAMIDB_CONCURRENT_WRITES_SCALE_BY_CPU=2`: the 3.6 S1 wider bound
    /// (opt-in).
    Wide,
}

fn scale_mode() -> ScaleMode {
    match std::env::var("NAMIDB_CONCURRENT_WRITES_SCALE_BY_CPU") {
        Ok(value) if value.trim() == "1" => ScaleMode::PreFix,
        Ok(value) if value.trim() == "2" => ScaleMode::Wide,
        _ => ScaleMode::Fixed,
    }
}

/// CPUs the process may use (cgroup quota included), read once: every write
/// statement consults the bound.
fn process_cpus() -> usize {
    static CPUS: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *CPUS
        .get_or_init(|| std::thread::available_parallelism().map_or(2, std::num::NonZeroUsize::get))
}

fn max_in_flight_for_cpus(cpus: usize) -> usize {
    cpus.saturating_mul(32).clamp(32, 256)
}

/// 3.6 S1 wider bound (opt-in): `min(256, 32 x cpus)`, at least the 3.6.0
/// value of 64.
fn default_max_in_flight_for_cpus(cpus: usize) -> usize {
    cpus.saturating_mul(32).clamp(FIXED_MAX_IN_FLIGHT, 256)
}

/// 3.6 c-write (SRV-6): `NAMIDB_CONCURRENT_WRITES_MAX_TOTAL`: forks in
/// flight across every namespace of the process (`0` = no process-wide
/// bound, 3.6.0-rc1). Each runs on a blocking thread and buffers its write
/// set; beyond the bound statements wait for their writer, as in 3.5.5.
/// 3.6 cf-writes (WP-6) defaulted it to 128, and it stays 128. 3.6 S1: with
/// `NAMIDB_CONCURRENT_WRITES_SCALE_BY_CPU=2` it is `min(256, 512 - 128)` =
/// 256, which still leaves [`BLOCKING_POOL_RESERVED`] threads of the
/// 512-thread pool to the reads, the off-runtime writes (one per active
/// namespace) and the blocking file I/O they wait on.
pub(crate) fn max_in_flight_total() -> usize {
    env_usize(
        "NAMIDB_CONCURRENT_WRITES_MAX_TOTAL",
        default_max_in_flight_total(),
    )
}

fn default_max_in_flight_total() -> usize {
    if scale_mode() != ScaleMode::Wide {
        return FIXED_MAX_IN_FLIGHT_TOTAL;
    }
    256.min(BLOCKING_POOL_THREADS - BLOCKING_POOL_RESERVED)
}

/// 3.6 c-write (FMW-3): `NAMIDB_CONCURRENT_WRITES_RELOCK_BOUNDED` (default
/// on): the relocks after the forks wait within the optimistic share of the
/// deadline; past it the statement takes the writer once more with the
/// ordinary lock wait, as a 3.5.5 statement does, and no attempt follows.
/// `0` gives every relock its own full lock wait (3.6.0-rc1).
fn relock_bounded() -> bool {
    std::env::var("NAMIDB_CONCURRENT_WRITES_RELOCK_BOUNDED").map_or(true, |v| v.trim() != "0")
}

/// `NAMIDB_WRITE_CONFLICT_RETRIES`: re-runs after a conflict before the
/// pessimistic path (default 2).
pub(crate) fn conflict_retries() -> usize {
    env_usize("NAMIDB_WRITE_CONFLICT_RETRIES", 2)
}

/// `NAMIDB_CONCURRENT_WRITES_DEADLINE_PCT`: the share (percent, 1..=100) of
/// a statement's write timeout its optimistic attempts may spend together.
/// Default 100 with [`one_deadline`] (the attempts share the statement's one
/// deadline), 50 without it: there the statement then runs the pessimistic
/// way with a fresh write timeout (3.6.0-rc3), and the worst case is this
/// share on top of the write timeout (see [`optimistic_ceiling`]).
pub(crate) fn deadline_pct() -> u32 {
    let default = if one_deadline() { 100 } else { 50 };
    (env_usize("NAMIDB_CONCURRENT_WRITES_DEADLINE_PCT", default).clamp(1, 100)) as u32
}

/// 3.6 r3-write (FIELD2-9): `NAMIDB_WRITE_ONE_DEADLINE` (default on): a
/// write statement has ONE deadline, set when it first holds the writer, and
/// every attempt shares it: the optimistic forks, a pessimistic re-run after
/// a conflict or a fallback, and the writer run itself. Only time spent
/// waiting for the writer (a retake after a fork) or committing other
/// requests' group inline is added back, as 3.5.5 never charged a lock wait
/// to the statement. A fork that runs out of the statement's time answers
/// the timeout at once instead of re-running on the writer. `0` restores
/// 3.6.0-rc3: the forks get [`deadline_pct`] (50 %) of the time and the
/// pessimistic run a fresh full write timeout, so a CPU-bound write over its
/// limit was cut at about 1.5x the limit.
pub(crate) fn one_deadline() -> bool {
    std::env::var("NAMIDB_WRITE_ONE_DEADLINE").map_or(true, |value| value.trim() != "0")
}

/// The deadline a statement's writer run keeps after its writer section
/// committed other requests' group inline for `inline` (rv-commit CP-5: that
/// time is not the statement's). Without [`one_deadline`]: a fresh write
/// timeout, as before.
pub(crate) fn after_inline_commit(
    deadline: Option<Instant>,
    inline: std::time::Duration,
    write_timeout: std::time::Duration,
) -> Option<Instant> {
    if one_deadline() {
        deadline.map(|deadline| deadline + inline)
    } else {
        crate::statement::deadline_after(write_timeout)
    }
}

/// The deadline of the optimistic phase for a statement whose write
/// deadline is `deadline`: [`deadline_pct`] of the time left.
fn optimistic_deadline(deadline: Option<Instant>) -> Option<Instant> {
    let deadline = deadline?;
    let now = Instant::now();
    let left = deadline.saturating_duration_since(now);
    Some(now + left.mul_f64(f64::from(deadline_pct()) / 100.0))
}

/// The longest a write with timeout `write_timeout` can take before its
/// pessimistic run starts: the optimistic share on top of it (zero when
/// concurrent writes are off). The derived HTTP request ceiling covers it.
pub(crate) fn optimistic_ceiling(write_timeout: std::time::Duration) -> std::time::Duration {
    if !enabled() || max_in_flight() == 0 {
        return std::time::Duration::ZERO;
    }
    // 3.6 r3-write: with one deadline the forks add no time of their own,
    // only the writer retakes do; the rc3 cushion (half the timeout) stays.
    let pct = if one_deadline() { 50 } else { deadline_pct() };
    write_timeout.mul_f64(f64::from(pct) / 100.0)
}

// ─── Counters ────────────────────────────────────────────────────────────

static RETRIES: AtomicU64 = AtomicU64::new(0);
static CONFLICT_KEY: AtomicU64 = AtomicU64::new(0);
static CONFLICT_EPOCH: AtomicU64 = AtomicU64::new(0);
static CONFLICT_LOG: AtomicU64 = AtomicU64::new(0);
static IN_FLIGHT: AtomicU64 = AtomicU64::new(0);
static GROUP_BATCHES: AtomicU64 = AtomicU64::new(0);
static GROUP_BATCH_MEMBERS: AtomicU64 = AtomicU64::new(0);
static GROUP_BATCH_MAX: AtomicU64 = AtomicU64::new(0);
// 3.6 c-write
static ATTEMPTS: AtomicU64 = AtomicU64::new(0);
static RELOCKS: AtomicU64 = AtomicU64::new(0);
static RELOCK_DEADLINE: AtomicU64 = AtomicU64::new(0);

/// Why a write statement ran the pessimistic way.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Fallback {
    /// The plan has an operator outside the whitelist.
    Plan,
    /// One of its labels needed a population scan in an earlier fork.
    IndexScan,
    /// `NAMIDB_CONCURRENT_WRITES_MAX` forks were already in flight.
    Admission,
    /// The fork reported a read it cannot describe.
    Unsupported,
    /// The fork failed (a constraint, a runtime error): the writer decides.
    Error,
    /// The write set did not fit the statement's memory budget.
    Budget,
    /// Every retry conflicted.
    Retries,
    /// The optimistic share of the deadline ran out (in a fork, or too
    /// little was left for a retry).
    Timeout,
    /// The shared memory pool or the process ceiling stopped the fork.
    Memory,
}

impl Fallback {
    pub(crate) const ALL: [Fallback; 9] = [
        Fallback::Plan,
        Fallback::IndexScan,
        Fallback::Admission,
        Fallback::Unsupported,
        Fallback::Error,
        Fallback::Budget,
        Fallback::Retries,
        Fallback::Timeout,
        Fallback::Memory,
    ];

    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Fallback::Plan => "plan",
            Fallback::IndexScan => "index_scan",
            Fallback::Admission => "admission",
            Fallback::Unsupported => "unsupported",
            Fallback::Error => "error",
            Fallback::Budget => "budget",
            Fallback::Retries => "retries",
            Fallback::Timeout => "timeout",
            Fallback::Memory => "memory",
        }
    }
}

static FALLBACKS: [AtomicU64; 9] = [
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
];

fn note_fallback(reason: Fallback) {
    FALLBACKS[reason as usize].fetch_add(1, Ordering::Relaxed);
}

fn note_conflict(conflict: ConcurrentConflict) {
    match conflict {
        ConcurrentConflict::Key => &CONFLICT_KEY,
        ConcurrentConflict::Epoch => &CONFLICT_EPOCH,
        ConcurrentConflict::LogOverflow => &CONFLICT_LOG,
    }
    .fetch_add(1, Ordering::Relaxed);
}

/// Record one group commit that acknowledged `members` requests.
pub(crate) fn note_group_batch(members: u64) {
    if members == 0 {
        return;
    }
    GROUP_BATCHES.fetch_add(1, Ordering::Relaxed);
    GROUP_BATCH_MEMBERS.fetch_add(members, Ordering::Relaxed);
    GROUP_BATCH_MAX.fetch_max(members, Ordering::Relaxed);
}

/// Counter snapshot for `/metrics`.
pub(crate) struct ConcurrentWriteMetrics {
    /// Statements whose prepared write set the writer applied.
    pub(crate) optimistic: u64,
    /// Re-runs after a conflict.
    pub(crate) retries: u64,
    /// `(cause, count)` of conflicts found when the writer was retaken.
    pub(crate) conflicts: [(&'static str, u64); 3],
    /// Prepared write sets that no longer validated at the apply itself.
    pub(crate) late_conflicts: u64,
    /// `(reason, count)` of statements run the pessimistic way.
    pub(crate) fallbacks: Vec<(&'static str, u64)>,
    /// Statements executing against a fork right now.
    pub(crate) in_flight: u64,
    /// Group commits, requests they acknowledged, and the largest group.
    pub(crate) group_batches: u64,
    pub(crate) group_batch_members: u64,
    pub(crate) group_batch_max: u64,
    /// 3.6 c-write: fork attempts, writer retakes after them, and retakes
    /// that ran past the optimistic share of the deadline.
    pub(crate) attempts: u64,
    pub(crate) relocks: u64,
    pub(crate) relock_deadline: u64,
}

pub(crate) fn metrics() -> ConcurrentWriteMetrics {
    let (applied, late_conflicts) = query::prepared_stats();
    ConcurrentWriteMetrics {
        optimistic: applied,
        retries: RETRIES.load(Ordering::Relaxed),
        conflicts: [
            ("key", CONFLICT_KEY.load(Ordering::Relaxed)),
            ("epoch", CONFLICT_EPOCH.load(Ordering::Relaxed)),
            ("log_overflow", CONFLICT_LOG.load(Ordering::Relaxed)),
        ],
        late_conflicts,
        fallbacks: Fallback::ALL
            .iter()
            .map(|reason| {
                (
                    reason.as_str(),
                    FALLBACKS[*reason as usize].load(Ordering::Relaxed),
                )
            })
            .collect(),
        in_flight: IN_FLIGHT.load(Ordering::Relaxed),
        group_batches: GROUP_BATCHES.load(Ordering::Relaxed),
        group_batch_members: GROUP_BATCH_MEMBERS.load(Ordering::Relaxed),
        group_batch_max: GROUP_BATCH_MAX.load(Ordering::Relaxed),
        attempts: ATTEMPTS.load(Ordering::Relaxed),
        relocks: RELOCKS.load(Ordering::Relaxed),
        relock_deadline: RELOCK_DEADLINE.load(Ordering::Relaxed),
    }
}

/// 3.6 c-write (FMW-3): retake the writer after a fork. Within the
/// optimistic deadline when [`relock_bounded`]; once that passes, one
/// ordinary bounded retake (the 3.5.5 statement's single lock wait), after
/// which the loop runs no further attempt (the deadline is spent). `None`
/// when the writer could not be retaken.
async fn relock_after_fork<R, F>(
    relock: &mut R,
    deadline: Option<Instant>,
    waited: &mut std::time::Duration,
) -> Option<OwnedMutexGuard<WriterSession>>
where
    R: FnMut() -> F,
    F: Future<Output = Option<OwnedMutexGuard<WriterSession>>>,
{
    let started = Instant::now();
    let held = match deadline.filter(|_| relock_bounded()) {
        Some(deadline) => {
            match tokio::time::timeout_at(tokio::time::Instant::from_std(deadline), relock()).await
            {
                Ok(held) => held,
                Err(_) => {
                    RELOCK_DEADLINE.fetch_add(1, Ordering::Relaxed);
                    relock().await
                }
            }
        }
        None => relock().await,
    };
    *waited += started.elapsed();
    if held.is_some() {
        RELOCKS.fetch_add(1, Ordering::Relaxed);
    }
    held
}

struct InFlight;

impl InFlight {
    fn enter() -> Self {
        IN_FLIGHT.fetch_add(1, Ordering::Relaxed);
        InFlight
    }
}

impl Drop for InFlight {
    fn drop(&mut self) {
        IN_FLIGHT.fetch_sub(1, Ordering::Relaxed);
    }
}

// ─── The optimistic phase ────────────────────────────────────────────────

/// Where the optimistic phase left a statement.
#[allow(
    clippy::large_enum_variant,
    reason = "one value per statement, consumed at once by the caller"
)]
pub(crate) enum Prephase {
    /// The writer is held again. With `prepared`, the statement executed on
    /// a fork and its write set validated a moment ago: stage it with
    /// [`query::stage_write_prepared`] (which re-validates and, on a late
    /// conflict, executes the statement on the writer instead). Without, run
    /// the statement the pessimistic way. `budget` is the statement's memory
    /// budget either way (the prepared one still holds its write set).
    Locked {
        writer: OwnedMutexGuard<WriterSession>,
        prepared: Option<Prepared>,
        budget: Option<Arc<QueryMemoryBudget>>,
        /// 3.6 r3-write (FIELD2-9): the deadline the writer run gets. With
        /// [`one_deadline`], the statement's own deadline plus the time it
        /// waited to retake the writer; without, a fresh write timeout.
        deadline: Option<Instant>,
    },
    /// The writer could not be retaken in time. Nothing was staged.
    Busy,
    /// The statement failed in a way the writer would too (a cancel, its
    /// own memory cap). Nothing was staged. A timeout of the optimistic
    /// share, or a stop by the shared pool or the process ceiling, is not
    /// this: the statement runs on the writer instead.
    Failed {
        error: ExecError,
        progress: WriteProgress,
        budget: Option<Arc<QueryMemoryBudget>>,
    },
}

fn cancel_raised() -> bool {
    namidb_storage::cancel::current_cancel_flag().is_some_and(|flag| flag.load(Ordering::Acquire))
}

/// Run `plan` optimistically when it is eligible. Takes the held `writer`
/// and hands back the plan and parameters with the outcome. `relock` retakes
/// the writer (bounded; `None` when it timed out or the namespace was
/// retired); `new_budget` makes a fresh statement memory budget, one per
/// attempt so a re-run is not charged for the one before. `deadline` is the
/// statement's write deadline: the optimistic attempts together get
/// [`deadline_pct`] of it, and the writer run gets [`Prephase::Locked`]'s
/// `deadline` (3.6 r3-write: the same one, see [`one_deadline`]).
pub(crate) async fn prepare<R, F>(
    writer: OwnedMutexGuard<WriterSession>,
    plan: LogicalPlan,
    params: Params,
    deadline: Option<Instant>,
    snapshot: &SnapshotCell,
    new_budget: impl Fn() -> Option<Arc<QueryMemoryBudget>>,
    mut relock: R,
) -> (Prephase, LogicalPlan, Params)
where
    R: FnMut() -> F,
    F: Future<Output = Option<OwnedMutexGuard<WriterSession>>>,
{
    // 3.6 r3-write (FIELD2-9): the statement's one deadline, and the time
    // it spends waiting to retake the writer (not charged to it).
    let statement_deadline = deadline;
    let timeout_left = deadline.map(|deadline| deadline.saturating_duration_since(Instant::now()));
    let mut waited = std::time::Duration::ZERO;
    let writer_deadline = |waited: std::time::Duration| -> Option<Instant> {
        if one_deadline() {
            statement_deadline.map(|deadline| deadline + waited)
        } else {
            timeout_left.map(|left| Instant::now() + left)
        }
    };
    let max = max_in_flight();
    if !enabled() || max == 0 {
        let budget = new_budget();
        return (
            Prephase::Locked {
                writer,
                prepared: None,
                budget,
                deadline: writer_deadline(waited),
            },
            plan,
            params,
        );
    }
    if query::concurrent_ineligibility(&plan).is_some() {
        note_fallback(Fallback::Plan);
        let budget = new_budget();
        return (
            Prephase::Locked {
                writer,
                prepared: None,
                budget,
                deadline: writer_deadline(waited),
            },
            plan,
            params,
        );
    }
    let labels: Vec<String> = query::concurrent_plan_labels(&plan)
        .into_iter()
        .map(str::to_string)
        .collect();
    let retries = conflict_retries();
    // The optimistic attempts share a part of the deadline; the pessimistic
    // run gets a fresh one from the caller.
    let deadline = optimistic_deadline(deadline);
    let mut writer = writer;
    let mut plan = plan;
    let mut params = params;
    let mut attempt = 0usize;
    let mut room_waited = false;
    let reason = loop {
        let label_refs: Vec<&str> = labels.iter().map(String::as_str).collect();
        if writer.concurrent_log().needs_scan(&label_refs) {
            break Fallback::IndexScan;
        }
        if writer.concurrent_log().live_forks() >= max {
            break Fallback::Admission;
        }
        let total = max_in_flight_total();
        if total > 0 && IN_FLIGHT.load(Ordering::Relaxed) >= total as u64 {
            break Fallback::Admission;
        }
        // 3.6 c-write (SRV-6): the budget exists before the fork, and a
        // shared pool without room for one more statement sends this one to
        // the writer instead of starting a fork that buffers a write set.
        // 3.7: so does a process at its reclaim threshold, whatever the pool
        // holds (the pool shows what forks charged so far, not what they
        // will still take), and one that would reach it with the working set
        // of every fork in flight plus this one (`fork_ledger`), or, when
        // turned on, the buffered rows' worth of lookups per fork
        // (`fork_uncharged_estimate`).
        let budget = new_budget();
        let (ledger, reserve) = fork_ledger_estimate();
        let uncharged = fork_uncharged_estimate(
            writer.concurrent_log().live_forks(),
            writer.memtable_bytes(),
        )
        .saturating_add(ledger);
        if budget
            .as_deref()
            .is_some_and(|budget| !budget.pool_has_room() || !budget.fork_has_room(uncharged))
        {
            // 3.7: wait once, without the writer, for room to come back.
            let wait = room_wait_for(room_wait(), deadline).filter(|_| !room_waited);
            let (Some(wait), Some(probe)) = (wait, budget.clone()) else {
                break Fallback::Memory;
            };
            room_waited = true;
            ROOM_WAITS.fetch_add(1, Ordering::Relaxed);
            // What the writer adds (the buffered rows per fork) cannot be
            // read without it: wait on the ledger's share, then check the
            // whole again under the writer.
            let rows_share = uncharged.saturating_sub(ledger);
            drop(writer);
            let room = wait_for_room(wait, || {
                let (ledger, _) = fork_ledger_estimate();
                probe.pool_has_room() && probe.fork_has_room(ledger.saturating_add(rows_share))
            })
            .await;
            if room {
                ROOM_WAITS_ADMITTED.fetch_add(1, Ordering::Relaxed);
            }
            match relock_after_fork(&mut relock, deadline, &mut waited).await {
                Some(held) => writer = held,
                None => return (Prephase::Busy, plan, params),
            }
            if cancel_raised() {
                return (
                    Prephase::Failed {
                        error: ExecError::Cancelled,
                        progress: WriteProgress::default(),
                        budget: Some(probe),
                    },
                    plan,
                    params,
                );
            }
            continue;
        }
        let fork = match writer.fork_for_concurrent_write() {
            Ok(fork) => fork,
            Err(_) => break Fallback::Error,
        };
        // The fork reads the objects of this manifest: keep them from the
        // janitor until it is done.
        let pin = snapshot.pin_version(writer.manifest_version());
        // Reserve before the writer is released: every admission check runs
        // under the writer, so the next one already sees this fork.
        let reservation = ForkReservation::take(reserve);
        drop(writer);
        ATTEMPTS.fetch_add(1, Ordering::Relaxed);
        let started = Instant::now();
        let (returned_plan, returned_params, run) = {
            let _in_flight = InFlight::enter();
            crate::statement::run_write_off_runtime({
                let budget = budget.clone();
                async move {
                    let run = namidb_query::with_query_memory(
                        budget,
                        query::run_in_fork_reporting(&plan, fork, &params, deadline),
                    )
                    .await;
                    (plan, params, run)
                }
            })
            .await
        };
        drop(pin);
        if let Some(budget) = budget.as_deref() {
            note_fork_peak(budget.peak_bytes());
        }
        drop(reservation);
        let took = started.elapsed();
        plan = returned_plan;
        params = returned_params;
        let (run, fork_progress) = run;
        let (outcome, set) = match run {
            ConcurrentRun::Ready { outcome, set } => (outcome, set),
            ConcurrentRun::Failed { error, progress } => {
                return (
                    Prephase::Failed {
                        error,
                        progress,
                        budget,
                    },
                    plan,
                    params,
                );
            }
            ConcurrentRun::Fallback { reason } => {
                let reason = match reason.as_str() {
                    "error" => Fallback::Error,
                    "timeout" => Fallback::Timeout,
                    "memory" => Fallback::Memory,
                    // 3.6 c-write: a fork stopped by the statement's memory
                    // budget or the process read-set cap.
                    budget if budget.starts_with("budget") => Fallback::Budget,
                    _ => Fallback::Unsupported,
                };
                // 3.6 r3-write (FIELD2-9): the fork used up the statement's
                // one deadline. A re-run on the writer would only overshoot
                // it: answer the timeout now (nothing was staged).
                if reason == Fallback::Timeout
                    && one_deadline()
                    && statement_deadline.is_some_and(|deadline| Instant::now() >= deadline)
                {
                    note_fallback(Fallback::Timeout);
                    return (
                        Prephase::Failed {
                            error: ExecError::Timeout,
                            progress: fork_progress.unwrap_or_default(),
                            budget,
                        },
                        plan,
                        params,
                    );
                }
                match relock_after_fork(&mut relock, deadline, &mut waited).await {
                    Some(held) => writer = held,
                    None => return (Prephase::Busy, plan, params),
                }
                break reason;
            }
        };
        // The buffered write set is the statement's working memory too
        // (3.6 c-write: minus what the fork charged while it staged).
        let over_budget = budget.as_deref().is_some_and(|budget| {
            budget
                .charge(set.bytes().saturating_sub(set.held_bytes()))
                .is_err()
        });
        if cancel_raised() {
            return (
                Prephase::Failed {
                    error: ExecError::Cancelled,
                    progress: WriteProgress::of(&outcome),
                    budget,
                },
                plan,
                params,
            );
        }
        match relock_after_fork(&mut relock, deadline, &mut waited).await {
            Some(held) => writer = held,
            None => return (Prephase::Busy, plan, params),
        }
        // The fork ran without a population scan: a label the scan memo let
        // it probe forks again.
        writer.concurrent_log().note_fork_ran(&label_refs);
        if over_budget {
            break Fallback::Budget;
        }
        match writer.validate_concurrent_write_set(&set) {
            Ok(()) => {
                return (
                    Prephase::Locked {
                        writer,
                        prepared: Some(Prepared { outcome, set }),
                        budget,
                        deadline: writer_deadline(waited),
                    },
                    plan,
                    params,
                );
            }
            Err(conflict) => {
                note_conflict(conflict);
                drop(set);
                if attempt >= retries {
                    break Fallback::Retries;
                }
                // A retry that cannot finish in the optimistic share left
                // would only spend it: run on the writer now.
                if deadline.is_some_and(|deadline| Instant::now() + took >= deadline) {
                    break Fallback::Timeout;
                }
                attempt += 1;
                RETRIES.fetch_add(1, Ordering::Relaxed);
            }
        }
    };
    note_fallback(reason);
    let budget = new_budget();
    (
        Prephase::Locked {
            writer,
            prepared: None,
            budget,
            deadline: writer_deadline(waited),
        },
        plan,
        params,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Fork admission leaves room for the buffered rows once per fork in
    /// flight and for the new one, and those rows include what an installed
    /// flush released while a fork that started before still reads them:
    /// `memtable_bytes()` drops at the install, the fork's memory does not.
    /// Between the flush's cut and its install the rows are still live and
    /// are not counted twice.
    #[tokio::test]
    async fn fork_admission_counts_the_rows_a_flush_released_under_a_fork() {
        // Asserts exact values of process-global state that other tests of this
        // binary change: runs alone in a process of its own.
        if !crate::test_process::run_in_own_process(
            module_path!(),
            "fork_admission_counts_the_rows_a_flush_released_under_a_fork",
        ) {
            return;
        }
        assert!(fork_flush_rows(), "the default");
        let writer_store: Arc<dyn ObjectStore> = Arc::new(object_store::memory::InMemory::new());
        let mut writer = open(writer_store, "fork-admission-flush").await;
        for i in 0..500u128 {
            let id = NodeId::from_uuid(uuid::Uuid::from_u128(1_000 + i));
            let record = NodeWriteRecord {
                properties: BTreeMap::from([("k".into(), CoreValue::Str(format!("k{i}")))]),
                schema_version: 1,
                ..Default::default()
            };
            writer.upsert_node("Item", id, &record).unwrap();
        }
        writer.commit_batch().await.unwrap();
        let memtable = writer.memtable_bytes();
        assert!(memtable > 0);
        let fork = writer.fork_for_concurrent_write().unwrap();
        let before = memtable_share_bytes(3, memtable);
        let flush = writer.begin_background_flush().await.unwrap().unwrap();
        let built = flush.build().await.unwrap();
        assert_eq!(
            memtable_share_bytes(3, memtable),
            before,
            "the cut rows are still live: not counted twice"
        );
        writer.install_background_flush(built).await.unwrap();
        assert_eq!(writer.memtable_bytes(), 0);
        let after = memtable_share_bytes(3, 0);
        assert!(
            after >= before,
            "four forks each leave room for the rows the fork still holds: {before} -> {after}"
        );
        drop(fork);
        assert!(memtable_share_bytes(3, 0) <= after - 4 * memtable);
    }

    /// The ledger: a fork reserves the working set recent forks reached
    /// until it ends, so the next admission sees every fork in flight; a
    /// larger peak raises the estimate at once and smaller ones lower it
    /// slowly.
    /// 3.8 W9: a fork's reservation is capped at a sixteenth of the
    /// ceiling, never below the floor, and uncapped without a ceiling.
    #[test]
    fn a_fork_reserves_at_most_a_sixteenth_of_the_ceiling() {
        let gib = 1usize << 30;
        assert_eq!(fork_reservation(3 * gib, 0), 3 * gib, "no ceiling");
        assert_eq!(fork_reservation(3 * gib, 4 * gib), gib / 4);
        assert_eq!(fork_reservation(100 << 20, 4 * gib), 100 << 20);
        assert_eq!(fork_reservation(0, 4 * gib), FORK_RESERVATION_FLOOR);
        assert_eq!(
            fork_reservation(64 << 20, 8 << 20),
            FORK_RESERVATION_FLOOR,
            "the floor wins over a tiny ceiling"
        );
    }

    #[test]
    fn the_fork_ledger_reserves_what_recent_forks_took() {
        assert!(fork_ledger(), "the default");
        assert_eq!(next_fork_expected(1 << 20, 64 << 20), 64 << 20);
        assert_eq!(next_fork_expected(64 << 20, 0), 60 << 20);
        assert_eq!(next_fork_expected(64 << 20, 32 << 20), 62 << 20);
        note_fork_peak(64 << 20);
        let next = fork_ledger_estimate().1;
        assert!(next >= FORK_RESERVATION_FLOOR);
        // Other tests of this process may run forks meanwhile: compare with
        // what these two reservations add and return.
        let first = ForkReservation::take(next);
        let second = ForkReservation::take(next);
        let in_flight = fork_ledger_bytes().0;
        assert!(in_flight >= 2 * next);
        assert!(fork_ledger_estimate().0 >= in_flight);
        drop(first);
        drop(second);
        assert!(
            fork_ledger_bytes().0 <= in_flight - 2 * next,
            "returned when the forks end"
        );
    }

    #[test]
    fn fallback_reasons_index_their_counters() {
        for (index, reason) in Fallback::ALL.iter().enumerate() {
            assert_eq!(*reason as usize, index);
        }
        assert_eq!(Fallback::ALL.len(), FALLBACKS.len());
    }

    use std::collections::BTreeMap;

    use namidb_core::id::{NamespaceId, NodeId};
    use namidb_core::schema::{DataType, LabelDef, PropertyDef, SchemaBuilder};
    use namidb_core::value::Value as CoreValue;
    use namidb_query::cost::StatsCatalog;
    use namidb_query::RuntimeValue;
    use namidb_storage::{NamespacePaths, NodeWriteRecord};
    use object_store::memory::InMemory;
    use object_store::ObjectStore;

    const MERGE_INC: &str =
        "MERGE (i:Item {k: $k}) ON CREATE SET i.n = 1 ON MATCH SET i.n = i.n + 1";
    const SET_INC: &str = "MATCH (i:Item {k: $k}) SET i.n = i.n + 1";
    const CREATE_DOC: &str = "CREATE (:Doc {key: $key, by: $task})";
    const UNWIND_DOCS: &str = "UNWIND $keys AS key CREATE (:Doc {key: key, by: $task})";

    fn paths(name: &str) -> NamespacePaths {
        NamespacePaths::new("tenants", NamespaceId::new(name).unwrap())
    }

    async fn open(store: Arc<dyn ObjectStore>, name: &str) -> WriterSession {
        let mut writer = WriterSession::open(store, paths(name)).await.unwrap();
        let schema = SchemaBuilder::new()
            .label(LabelDef {
                name: "Item".into(),
                properties: vec![
                    PropertyDef::new("k", DataType::Utf8, false)
                        .unwrap()
                        .with_unique(true),
                    PropertyDef::new("n", DataType::Int64, true).unwrap(),
                ],
            })
            .unwrap()
            .label(LabelDef {
                name: "Doc".into(),
                properties: vec![
                    PropertyDef::new("key", DataType::Utf8, false)
                        .unwrap()
                        .with_unique(true),
                    PropertyDef::new("by", DataType::Int64, true).unwrap(),
                ],
            })
            .unwrap()
            .build();
        writer
            .upsert_node(
                "Item",
                NodeId::new(),
                &NodeWriteRecord {
                    properties: BTreeMap::from([
                        ("k".into(), CoreValue::Str("seed".into())),
                        ("n".into(), CoreValue::I64(0)),
                    ]),
                    schema_version: 1,
                    ..Default::default()
                },
            )
            .unwrap();
        writer.commit_batch().await.unwrap();
        writer.flush(schema).await.unwrap();
        writer
    }

    fn plan_for(writer: &WriterSession, text: &str) -> LogicalPlan {
        let snapshot = writer.snapshot();
        let catalog = StatsCatalog::from_manifest(&snapshot.manifest().manifest);
        drop(snapshot);
        namidb_query::plan(&namidb_query::parse(text).unwrap(), &catalog).unwrap()
    }

    /// `(Item k -> n, Doc key -> by)`.
    async fn state(writer: &WriterSession) -> (BTreeMap<String, i64>, BTreeMap<String, i64>) {
        let snapshot = writer.snapshot();
        let mut items = BTreeMap::new();
        for node in snapshot.scan_label("Item").await.unwrap() {
            let (Some(CoreValue::Str(k)), Some(CoreValue::I64(n))) =
                (node.properties.get("k"), node.properties.get("n"))
            else {
                panic!("malformed item {:?}", node.properties);
            };
            assert!(items.insert(k.clone(), *n).is_none(), "duplicate item {k}");
        }
        let mut docs = BTreeMap::new();
        for node in snapshot.scan_label("Doc").await.unwrap() {
            let (Some(CoreValue::Str(key)), Some(CoreValue::I64(by))) =
                (node.properties.get("key"), node.properties.get("by"))
            else {
                panic!("malformed doc {:?}", node.properties);
            };
            assert!(
                docs.insert(key.clone(), *by).is_none(),
                "duplicate doc {key}"
            );
        }
        (items, docs)
    }

    struct Committed {
        text: &'static str,
        params: Params,
        increments: u64,
        optimistic: bool,
        outcome: (u64, u64),
        /// The counter's value right after this commit (counter statements).
        after: Option<i64>,
    }

    async fn counter(writer: &WriterSession, params: &Params) -> Option<i64> {
        let Some(RuntimeValue::String(k)) = params.get("k") else {
            return None;
        };
        let snapshot = writer.snapshot();
        snapshot
            .scan_label("Item")
            .await
            .unwrap()
            .into_iter()
            .find(|node| node.properties.get("k") == Some(&CoreValue::Str(k.clone())))
            .and_then(|node| match node.properties.get("n") {
                Some(CoreValue::I64(n)) => Some(*n),
                _ => None,
            })
    }

    /// Many concurrent writers over overlapping keys through the real
    /// optimistic phase: the final state equals a serial replay of the
    /// acknowledged statements in commit order, no unique key is held twice,
    /// no increment is lost, and every acknowledged write is back after a
    /// reopen.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn concurrent_writers_match_a_serial_replay_in_commit_order() {
        if !enabled() {
            // `NAMIDB_CONCURRENT_WRITES=0`: there is nothing concurrent to test.
            return;
        }
        let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let writer = open(Arc::clone(&store), "fmw-stress").await;
        let snapshot = Arc::new(SnapshotCell::new(writer.owned_snapshot()));
        let plans = Arc::new(
            [MERGE_INC, SET_INC, CREATE_DOC, UNWIND_DOCS]
                .into_iter()
                .map(|text| (text, plan_for(&writer, text)))
                .collect::<BTreeMap<_, _>>(),
        );
        let writer = Arc::new(tokio::sync::Mutex::new(writer));
        let log = Arc::new(std::sync::Mutex::new(Vec::<Committed>::new()));
        let before = metrics();
        let tasks = 8u64;
        let rounds = 40u64;
        let mut handles = Vec::new();
        for task in 0..tasks {
            let (writer, snapshot, plans, log) = (
                Arc::clone(&writer),
                Arc::clone(&snapshot),
                Arc::clone(&plans),
                Arc::clone(&log),
            );
            handles.push(tokio::spawn(async move {
                let mut seed = 0x9e37_79b9_7f4a_7c15u64 ^ (task + 1).wrapping_mul(0x2545_f491);
                let mut next = move || {
                    seed ^= seed << 13;
                    seed ^= seed >> 7;
                    seed ^= seed << 17;
                    seed
                };
                for round in 0..rounds {
                    let pick = next() % 10;
                    let mut params = Params::new();
                    let text = match pick {
                        0..=3 => {
                            params.insert(
                                "k".into(),
                                RuntimeValue::String(format!("k{}", next() % 4)),
                            );
                            MERGE_INC
                        }
                        4..=5 => {
                            params.insert(
                                "k".into(),
                                RuntimeValue::String(format!("k{}", next() % 5)),
                            );
                            SET_INC
                        }
                        6..=8 => {
                            // A small key space: some creates collide.
                            params.insert(
                                "key".into(),
                                RuntimeValue::String(format!("d{}", next() % 60)),
                            );
                            CREATE_DOC
                        }
                        _ => {
                            let keys = (0..20)
                                .map(|i| RuntimeValue::String(format!("t{task}-{round}-{i}")))
                                .collect();
                            params.insert("keys".into(), RuntimeValue::List(keys));
                            UNWIND_DOCS
                        }
                    };
                    params.insert("task".into(), RuntimeValue::Integer(task as i64));
                    let plan = plans[text].clone();
                    let held = Arc::clone(&writer).lock_owned().await;
                    let relock_writer = Arc::clone(&writer);
                    let (prephase, plan, params) = prepare(
                        held,
                        plan,
                        params,
                        None,
                        &snapshot,
                        || None,
                        || {
                            let writer = Arc::clone(&relock_writer);
                            async move { Some(writer.lock_owned().await) }
                        },
                    )
                    .await;
                    let Prephase::Locked {
                        mut writer,
                        prepared,
                        ..
                    } = prephase
                    else {
                        panic!("the optimistic phase cannot fail here");
                    };
                    let optimistic = prepared.is_some();
                    match query::stage_write_prepared(prepared, &plan, &mut writer, &params, None)
                        .await
                    {
                        Ok(outcome) => {
                            writer.commit_batch().await.unwrap();
                            snapshot.store(writer.owned_snapshot());
                            let after = counter(&writer, &params).await;
                            // Acknowledged, in commit order (still held).
                            log.lock().unwrap().push(Committed {
                                text,
                                params,
                                increments: match text {
                                    MERGE_INC => 1,
                                    SET_INC => outcome.properties_set,
                                    _ => 0,
                                },
                                optimistic,
                                outcome: (outcome.nodes_created, outcome.properties_set),
                                after,
                            });
                        }
                        Err((error, _)) => {
                            writer.discard_batch();
                            assert_eq!(text, CREATE_DOC, "{error}");
                            assert!(matches!(error, ExecError::Constraint(_)), "{error}");
                        }
                    }
                }
            }));
        }
        for handle in handles {
            handle.await.unwrap();
        }
        let after = metrics();
        let writer = Arc::try_unwrap(writer).ok().unwrap().into_inner();
        let (items, docs) = state(&writer).await;

        // Serial replay in commit order, the pessimistic way.
        let log = std::mem::take(&mut *log.lock().unwrap());
        let mut replay = open(Arc::new(InMemory::new()), "fmw-replay").await;
        let mut increments = 0;
        for (index, committed) in log.iter().enumerate() {
            let plan = plan_for(&replay, committed.text);
            let outcome = namidb_query::execute_write(&plan, &mut replay, &committed.params)
                .await
                .unwrap_or_else(|e| panic!("replay of {} failed: {e}", committed.text));
            assert_eq!(
                (
                    outcome.nodes_created,
                    outcome.properties_set,
                    counter(&replay, &committed.params).await
                ),
                (committed.outcome.0, committed.outcome.1, committed.after),
                "commit #{index} ({}, {:?}, optimistic: {}) differs from its serial replay",
                committed.text,
                committed.params,
                committed.optimistic,
            );
            increments += committed.increments;
        }
        assert_eq!(state(&replay).await, (items.clone(), docs.clone()));
        // No lost update: every acknowledged increment is in the counters.
        assert_eq!(items.values().sum::<i64>() as u64, increments);

        // Every acknowledged write is durable: reopen from the WAL/manifest.
        // Prune the process-wide caches first, as the registry does before
        // it reopens a namespace: a memory-pressure pass from a concurrently
        // running test can advance the old session's node generation past
        // the manifest version the reopened session starts from.
        drop(writer);
        namidb_storage::prune_shared_caches(&paths("fmw-stress"));
        let reopened = WriterSession::open(store, paths("fmw-stress"))
            .await
            .unwrap();
        assert_eq!(state(&reopened).await, (items, docs));
        assert!(
            after.optimistic > before.optimistic,
            "no statement ran optimistically"
        );
        eprintln!(
            "fmw stress: {} commits, optimistic +{}, retries +{}, conflicts {:?} -> {:?}, \
             fallbacks {:?}",
            log.len(),
            after.optimistic - before.optimistic,
            after.retries - before.retries,
            before.conflicts,
            after.conflicts,
            after.fallbacks,
        );
    }

    const UNWIND_MERGE: &str = "UNWIND $keys AS key MERGE (i:Item {k: key}) \
                                ON CREATE SET i.n = 1 ON MATCH SET i.n = i.n + 1";

    fn unwind_keys(count: usize) -> Params {
        let mut params = Params::new();
        let keys = (0..count)
            .map(|i| RuntimeValue::String(format!("u{i}")))
            .collect();
        params.insert("keys".into(), RuntimeValue::List(keys));
        params
    }

    /// Stage what `prepare` handed back (the pessimistic run gets its own
    /// fresh deadline, as the server callers give it) and commit.
    async fn finish(prephase: Prephase, plan: &LogicalPlan, params: &Params) {
        let Prephase::Locked {
            mut writer,
            prepared,
            budget,
            ..
        } = prephase
        else {
            panic!(
                "the statement must reach the writer, got {}",
                match prephase {
                    Prephase::Busy => "busy".to_string(),
                    Prephase::Failed { error, .. } => format!("failed: {error}"),
                    Prephase::Locked { .. } => unreachable!(),
                }
            );
        };
        drop(budget);
        query::stage_write_prepared(prepared, plan, &mut writer, params, None)
            .await
            .unwrap();
        writer.commit_batch().await.unwrap();
    }

    /// FMW-1: a timeout raised in an optimistic attempt (here its deadline
    /// had already passed) is not the statement's answer: the writer runs it
    /// with its own fresh deadline, as 3.5.5 did. 3.6 r3-write (FIELD2-9):
    /// only without [`one_deadline`]; see
    /// `a_fork_past_the_one_deadline_answers_the_timeout` for the default.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn an_optimistic_timeout_runs_the_statement_on_the_writer() {
        if !enabled() || one_deadline() {
            return;
        }
        let writer = open(Arc::new(InMemory::new()), "fmw-opt-timeout").await;
        let snapshot = SnapshotCell::new(writer.owned_snapshot());
        let plan = plan_for(&writer, UNWIND_MERGE);
        let params = unwind_keys(400);
        let writer = Arc::new(tokio::sync::Mutex::new(writer));
        let held = Arc::clone(&writer).lock_owned().await;
        let (prephase, plan, params) = prepare(
            held,
            plan,
            params,
            Some(Instant::now()),
            &snapshot,
            || None,
            || {
                let writer = Arc::clone(&writer);
                async move { Some(writer.lock_owned().await) }
            },
        )
        .await;
        finish(prephase, &plan, &params).await;
        let (items, _) = state(&*writer.lock().await).await;
        assert_eq!(items.len(), 401);
    }

    /// FMW-1: a retry after a conflict must not inherit a deadline the
    /// first attempt (and the relock) already spent: the statement still
    /// commits, on the writer.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_retry_after_a_conflict_does_not_time_out_on_a_spent_deadline() {
        if !enabled() {
            return;
        }
        let writer = open(Arc::new(InMemory::new()), "fmw-retry-deadline").await;
        let snapshot = SnapshotCell::new(writer.owned_snapshot());
        let plan = plan_for(&writer, UNWIND_MERGE);
        let conflicting = plan_for(&writer, MERGE_INC);
        let params = unwind_keys(400);
        let writer = Arc::new(tokio::sync::Mutex::new(writer));
        let held = Arc::clone(&writer).lock_owned().await;
        let deadline = Instant::now() + std::time::Duration::from_secs(2);
        let relocks = Arc::new(AtomicU64::new(0));
        let (prephase, plan, params) = prepare(
            held,
            plan,
            params,
            Some(deadline),
            &snapshot,
            || None,
            || {
                let writer = Arc::clone(&writer);
                let relocks = Arc::clone(&relocks);
                let conflicting = conflicting.clone();
                async move {
                    let mut held = writer.lock_owned().await;
                    if relocks.fetch_add(1, Ordering::SeqCst) == 0 {
                        // Another client commits one of the statement's keys
                        // while it ran on its fork, and the writer queue
                        // eats the rest of the deadline.
                        let mut params = Params::new();
                        params.insert("k".into(), RuntimeValue::String("u7".into()));
                        namidb_query::execute_write(&conflicting, &mut held, &params)
                            .await
                            .unwrap();
                        tokio::time::sleep_until(
                            (deadline + std::time::Duration::from_millis(20)).into(),
                        )
                        .await;
                    }
                    Some(held)
                }
            },
        )
        .await;
        finish(prephase, &plan, &params).await;
        let (items, _) = state(&*writer.lock().await).await;
        assert_eq!(items.len(), 401);
        assert_eq!(items["u7"], 2, "the conflicting MERGE and the statement's");
        assert_eq!(items["u8"], 1);
    }

    /// FMW-2: a fork stopped by the shared pool (other statements hold it)
    /// is not the statement's answer: the writer runs it alone with a fresh
    /// budget, as 3.5.5 did.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_shared_pool_stop_in_a_fork_runs_the_statement_on_the_writer() {
        if !enabled() {
            return;
        }
        let writer = open(Arc::new(InMemory::new()), "fmw-opt-pool").await;
        let snapshot = SnapshotCell::new(writer.owned_snapshot());
        let plan = plan_for(&writer, UNWIND_MERGE);
        let params = unwind_keys(400);
        let writer = Arc::new(tokio::sync::Mutex::new(writer));
        let held = Arc::clone(&writer).lock_owned().await;
        // The first budget (the fork's) draws from a pool other statements
        // have exhausted; the later ones find room.
        let budgets = AtomicU64::new(0);
        let exhausted = Arc::new(namidb_query::QueryMemoryPool::new(0));
        let (prephase, plan, params) = prepare(
            held,
            plan,
            params,
            None,
            &snapshot,
            || {
                (budgets.fetch_add(1, Ordering::SeqCst) == 0).then(|| {
                    Arc::new(QueryMemoryBudget::new(usize::MAX).with_pool(Arc::clone(&exhausted)))
                })
            },
            || {
                let writer = Arc::clone(&writer);
                async move { Some(writer.lock_owned().await) }
            },
        )
        .await;
        assert!(exhausted.rejections() > 0, "the fork never met the pool");
        finish(prephase, &plan, &params).await;
        let (items, _) = state(&*writer.lock().await).await;
        assert_eq!(items.len(), 401);
    }

    /// 3.7: a statement that finds no memory room for a fork waits (without
    /// the writer, within its deadline) for room to come back and then runs
    /// on a fork, instead of going straight to the writer.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_statement_waits_for_fork_room_within_its_deadline() {
        if !enabled() || room_wait().is_zero() {
            return;
        }
        assert_eq!(
            room_wait_for(std::time::Duration::from_millis(500), Some(Instant::now())),
            None,
            "a spent deadline does not wait"
        );
        let writer = open(Arc::new(InMemory::new()), "room-wait").await;
        let snapshot = SnapshotCell::new(writer.owned_snapshot());
        let plan = plan_for(&writer, UNWIND_MERGE);
        let params = unwind_keys(400);
        let writer = Arc::new(tokio::sync::Mutex::new(writer));
        let held = Arc::clone(&writer).lock_owned().await;
        // No room for the first checks (a burst holds the memory), room a
        // few polls later.
        let checks = Arc::new(AtomicU64::new(0));
        let attempts = ATTEMPTS.load(Ordering::SeqCst);
        let admitted = room_wait_counts().1;
        let (prephase, plan, params) = prepare(
            held,
            plan,
            params,
            Some(Instant::now() + std::time::Duration::from_secs(10)),
            &snapshot,
            || {
                let checks = Arc::clone(&checks);
                Some(Arc::new(QueryMemoryBudget::new(usize::MAX).with_fork_room(
                    Arc::new(move |_| checks.fetch_add(1, Ordering::SeqCst) >= 3),
                )))
            },
            || {
                let writer = Arc::clone(&writer);
                async move { Some(writer.lock_owned().await) }
            },
        )
        .await;
        assert!(
            matches!(
                prephase,
                Prephase::Locked {
                    prepared: Some(_),
                    ..
                }
            ),
            "the statement ran on the writer instead of waiting for room"
        );
        assert!(ATTEMPTS.load(Ordering::SeqCst) > attempts);
        assert!(room_wait_counts().1 > admitted);
        finish(prephase, &plan, &params).await;
        let (items, _) = state(&*writer.lock().await).await;
        assert_eq!(items.len(), 401);
    }

    /// 3.6 c-write (SRV-6): the per-namespace fork bound follows the CPUs.
    #[test]
    fn the_fork_bound_follows_the_cpu_count() {
        assert_eq!(max_in_flight_for_cpus(1), 32);
        assert_eq!(max_in_flight_for_cpus(2), 64, "the 3.6.0-rc1 default");
        assert_eq!(max_in_flight_for_cpus(4), 128);
        assert_eq!(max_in_flight_for_cpus(64), 256);
        // 3.6 S1 wider bound (opt-in): never below 3.6.0's 64, 256 from 8
        // CPUs.
        assert_eq!(default_max_in_flight_for_cpus(1), 64);
        assert_eq!(default_max_in_flight_for_cpus(2), 64);
        assert_eq!(default_max_in_flight_for_cpus(4), 128);
        assert_eq!(default_max_in_flight_for_cpus(8), 256);
        assert_eq!(default_max_in_flight_for_cpus(32), 256);
        assert_eq!(FIXED_MAX_IN_FLIGHT, 64);
        assert_eq!(FIXED_MAX_IN_FLIGHT_TOTAL, 128);
        const { assert!(BLOCKING_POOL_THREADS - 256 >= BLOCKING_POOL_RESERVED) };
        assert!(default_max_in_flight() >= 32);
        match scale_mode() {
            ScaleMode::Fixed => {
                assert_eq!(default_max_in_flight(), 64);
                assert_eq!(default_max_in_flight_total(), 128);
            }
            ScaleMode::Wide => {
                assert_eq!(
                    default_max_in_flight(),
                    default_max_in_flight_for_cpus(process_cpus())
                );
                assert_eq!(default_max_in_flight_total(), 256);
            }
            ScaleMode::PreFix => assert_eq!(default_max_in_flight_total(), 128),
        }
    }

    /// 3.6 c-write (FMW-3): a retake of the writer that outlasts the
    /// optimistic share of the deadline is abandoned at it; the statement
    /// then takes the writer once with the ordinary wait and runs no further
    /// attempt. It retakes at most once per attempt (plus that one), and the
    /// stalled wait does not add to its latency.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_slow_retake_is_bounded_by_the_optimistic_deadline() {
        if !enabled() || !relock_bounded() {
            return;
        }
        let writer = open(Arc::new(InMemory::new()), "fmw-relock-bound").await;
        let snapshot = SnapshotCell::new(writer.owned_snapshot());
        let plan = plan_for(&writer, UNWIND_MERGE);
        let params = unwind_keys(50);
        let writer = Arc::new(tokio::sync::Mutex::new(writer));
        let held = Arc::clone(&writer).lock_owned().await;
        let calls = Arc::new(AtomicU64::new(0));
        let before = metrics();
        let started = Instant::now();
        let (prephase, plan, params) = prepare(
            held,
            plan,
            params,
            Some(Instant::now() + std::time::Duration::from_millis(400)),
            &snapshot,
            || None,
            || {
                let writer = Arc::clone(&writer);
                let calls = Arc::clone(&calls);
                async move {
                    if calls.fetch_add(1, Ordering::SeqCst) == 0 {
                        // The writer queue is stuck for longer than the
                        // whole statement may take.
                        tokio::time::sleep(std::time::Duration::from_secs(30)).await;
                    }
                    Some(writer.lock_owned().await)
                }
            },
        )
        .await;
        let waited = started.elapsed();
        assert!(
            waited < std::time::Duration::from_secs(10),
            "the stalled retake was waited out: {waited:?}"
        );
        let after = metrics();
        let attempts = after.attempts - before.attempts;
        assert!(attempts >= 1);
        assert!(calls.load(Ordering::SeqCst) <= attempts + 1);
        assert!(after.relock_deadline > before.relock_deadline);
        finish(prephase, &plan, &params).await;
        let (items, _) = state(&*writer.lock().await).await;
        assert_eq!(items.len(), 51);
    }

    /// 3.6 r3-write (FIELD2-9): the statement has one deadline. A fork that
    /// runs past it answers the timeout itself: no re-run on the writer with
    /// a fresh write timeout (rc3 cut a CPU-bound write at about 1.5x its
    /// limit that way), and nothing is staged.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_fork_past_the_one_deadline_answers_the_timeout() {
        if !enabled() || !one_deadline() {
            return;
        }
        let writer = open(Arc::new(InMemory::new()), "r3w-one-deadline").await;
        let snapshot = SnapshotCell::new(writer.owned_snapshot());
        let plan = plan_for(&writer, UNWIND_MERGE);
        let params = unwind_keys(400);
        let writer = Arc::new(tokio::sync::Mutex::new(writer));
        let held = Arc::clone(&writer).lock_owned().await;
        let relocks = Arc::new(AtomicU64::new(0));
        let (prephase, _plan, _params) = prepare(
            held,
            plan,
            params,
            Some(Instant::now()),
            &snapshot,
            || None,
            || {
                let writer = Arc::clone(&writer);
                let relocks = Arc::clone(&relocks);
                async move {
                    relocks.fetch_add(1, Ordering::SeqCst);
                    Some(writer.lock_owned().await)
                }
            },
        )
        .await;
        match prephase {
            Prephase::Failed { error, .. } => {
                assert!(matches!(error, ExecError::Timeout), "{error}");
            }
            Prephase::Locked { .. } => panic!("a spent deadline re-ran on the writer"),
            Prephase::Busy => panic!("busy"),
        }
        assert_eq!(
            relocks.load(Ordering::SeqCst),
            0,
            "the writer is not retaken for a re-run"
        );
        let (items, _) = state(&*writer.lock().await).await;
        assert_eq!(items.len(), 1, "only the seed: nothing was staged");
    }

    /// 3.6 r3-write (FIELD2-9): the writer run after a fallback keeps the
    /// statement's deadline (plus only the time spent retaking the writer),
    /// never a fresh write timeout.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn the_writer_run_keeps_the_statement_deadline() {
        if !enabled() || !one_deadline() {
            return;
        }
        let writer = open(Arc::new(InMemory::new()), "r3w-keeps-deadline").await;
        let snapshot = SnapshotCell::new(writer.owned_snapshot());
        let plan = plan_for(&writer, UNWIND_MERGE);
        let conflicting = plan_for(&writer, MERGE_INC);
        // Large enough that the forks take measurable time of their own.
        let params = unwind_keys(5000);
        let writer = Arc::new(tokio::sync::Mutex::new(writer));
        let held = Arc::clone(&writer).lock_owned().await;
        let started = Instant::now();
        let deadline = started + std::time::Duration::from_secs(60);
        let retaking = Arc::new(std::sync::Mutex::new(std::time::Duration::ZERO));
        let (prephase, plan, params) = prepare(
            held,
            plan,
            params,
            Some(deadline),
            &snapshot,
            || None,
            || {
                let writer = Arc::clone(&writer);
                let conflicting = conflicting.clone();
                let retaking = Arc::clone(&retaking);
                async move {
                    // Every retake finds a conflicting commit and is slow.
                    let began = Instant::now();
                    let mut held = writer.lock_owned().await;
                    let mut params = Params::new();
                    params.insert("k".into(), RuntimeValue::String("u7".into()));
                    namidb_query::execute_write(&conflicting, &mut held, &params)
                        .await
                        .unwrap();
                    tokio::time::sleep(std::time::Duration::from_millis(100)).await;
                    *retaking.lock().unwrap() += began.elapsed();
                    Some(held)
                }
            },
        )
        .await;
        let elapsed = started.elapsed();
        let retaking = *retaking.lock().unwrap();
        assert!(!retaking.is_zero(), "the statement ran on forks");
        let Prephase::Locked {
            deadline: run_deadline,
            prepared,
            ..
        } = &prephase
        else {
            panic!("the statement must reach the writer");
        };
        assert!(prepared.is_none(), "every attempt conflicted");
        let shift = run_deadline
            .expect("a deadline")
            .saturating_duration_since(deadline);
        // Shifted by the retakes only. A fresh write timeout (rc3) would
        // also carry the time the forks themselves ran.
        assert!(shift >= retaking, "{shift:?} < {retaking:?}");
        assert!(
            shift <= retaking + std::time::Duration::from_millis(25),
            "shift {shift:?}, retakes {retaking:?}, elapsed {elapsed:?}"
        );
        finish(prephase, &plan, &params).await;
        let (items, _) = state(&*writer.lock().await).await;
        assert_eq!(items.len(), 5001);
    }

    #[test]
    fn group_batches_track_mean_and_max() {
        let before = metrics();
        note_group_batch(3);
        note_group_batch(0);
        let after = metrics();
        assert_eq!(after.group_batches - before.group_batches, 1);
        assert_eq!(after.group_batch_members - before.group_batch_members, 3);
        assert!(after.group_batch_max >= 3);
    }
}
