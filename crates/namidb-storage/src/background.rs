//! CPU-heavy maintenance (compaction merges, search index builds) on threads
//! of its own at a lower scheduling priority.
//!
//! Reads run on the runtime's blocking pool. Maintenance used to run there
//! too, at the same priority, so on a small engine (two CPUs) a compaction or
//! an index build took half of the CPU from every query for its whole run,
//! and the same statement took several times longer while one was going.
//! [`spawn_blocking`] runs the closure on a dedicated thread whose nice value
//! is raised by [`BACKGROUND_NICE`] (Linux; elsewhere it only isolates), so
//! the kernel gives queries the CPU first and maintenance the rest: it still
//! uses every idle cycle, it only yields when a query wants to run. A
//! dedicated thread is used because an unprivileged process cannot lower a
//! nice value again, and a pool thread would carry the low priority into the
//! next read it runs.
//!
//! `NAMIDB_BACKGROUND_NICE` sets the increment (0 keeps the normal priority).
//!
//! A lower priority only orders threads that wait for the same CPU. A
//! container's CPU limit is a quota over every core of the host, so a
//! maintenance thread on an idle core runs at full speed beside the query,
//! spends the quota, and the kernel then throttles the whole container,
//! queries included. Maintenance therefore also yields by itself:
//!
//! - **Build slots.** At most [`build_threads`] maintenance threads run at
//!   once (`NAMIDB_INDEX_BUILD_THREADS`, default half the CPUs, at least
//!   one); the others wait at their next [`pace`] point. A slot is taken for
//!   a slice of work at a time, so a long build (a full-text re-analysis)
//!   and a short one (a node compaction) share it instead of queueing.
//! - **Yielding to queries.** While a statement runs ([`Foreground`]), a
//!   maintenance thread works one short slice at a time and sleeps between
//!   slices, leaving most of the CPU (and the disk) to the statement
//!   (`NAMIDB_INDEX_BUILD_DUTY_PERCENT`, default
//!   [`DEFAULT_FOREGROUND_DUTY_PERCENT`]); with no statement running it
//!   works at full speed.
//!
//! Both act at [`pace`], which the hot loops of every build call (once per
//! row, record or posting block): it costs a thread-local increment except
//! every [`PACE_CHECK_EVERY`] calls.

use std::cell::Cell;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant};

/// Default nice increment of maintenance threads.
pub const BACKGROUND_NICE: i32 = 10;

fn background_nice() -> i32 {
    static NICE: OnceLock<i32> = OnceLock::new();
    *NICE.get_or_init(|| {
        std::env::var("NAMIDB_BACKGROUND_NICE")
            .ok()
            .and_then(|value| value.trim().parse::<i32>().ok())
            .map(|value| value.clamp(0, 19))
            .unwrap_or(BACKGROUND_NICE)
    })
}

/// Raise the calling thread's nice value by `increment` (Linux only).
fn lower_current_thread_priority(increment: i32) {
    if increment <= 0 {
        return;
    }
    #[cfg(target_os = "linux")]
    {
        // SAFETY: plain syscalls on the calling thread; `setpriority` with
        // PRIO_PROCESS and a thread id changes only that thread on Linux.
        unsafe {
            let tid = libc::syscall(libc::SYS_gettid) as libc::id_t;
            let current = libc::getpriority(libc::PRIO_PROCESS, tid);
            let target = (current + increment).min(19);
            if libc::setpriority(libc::PRIO_PROCESS, tid, target) != 0 {
                tracing::debug!("could not lower a maintenance thread's priority");
            }
        }
    }
}

/// Start `f` on a new low-priority thread now, and return a future of its
/// result (like `tokio::task::spawn_blocking`, the work starts before the
/// future is polled). The error is the panic message when `f` panicked. It
/// cannot be stopped once started; the caller's runtime is entered on the
/// thread, so `f` may use runtime handles.
pub fn spawn_blocking<F, T>(f: F) -> impl std::future::Future<Output = Result<T, String>>
where
    F: FnOnce() -> T + Send + 'static,
    T: Send + 'static,
{
    let (sender, receiver) = tokio::sync::oneshot::channel();
    let handle = tokio::runtime::Handle::try_current().ok();
    let nice = background_nice();
    let spawned = std::thread::Builder::new()
        .name("namidb-maint".into())
        .spawn(move || {
            let _entered = handle.as_ref().map(|handle| handle.enter());
            lower_current_thread_priority(nice);
            let _maintenance = MaintenanceThread::enter();
            let result =
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)).map_err(|panic| {
                    panic
                        .downcast_ref::<&str>()
                        .map(|s| s.to_string())
                        .or_else(|| panic.downcast_ref::<String>().cloned())
                        .unwrap_or_else(|| "maintenance task panicked".to_string())
                });
            let _ = sender.send(result);
        })
        .map_err(|error| format!("could not start a maintenance thread: {error}"));
    async move {
        spawned?;
        receiver
            .await
            .unwrap_or_else(|_| Err("maintenance thread ended without a result".to_string()))
    }
}

/// Default share of the time a maintenance thread works while a statement
/// runs: one [`SLICE`] of work, then a pause four times as long.
pub const DEFAULT_FOREGROUND_DUTY_PERCENT: u32 = 20;

/// Work between two slot hand-offs (and, while a statement runs, between two
/// pauses).
const SLICE: Duration = Duration::from_millis(4);

/// [`pace`] reads the clock once per this many calls.
pub const PACE_CHECK_EVERY: u32 = 64;

/// Longest wait for a build slot. A thread that waited this long runs
/// anyway: slots bound CPU use, they must never be able to deadlock a
/// maintenance thread that holds one while it waits on another.
const MAX_SLOT_WAIT: Duration = Duration::from_millis(250);

/// Maintenance threads allowed to run at once: `NAMIDB_INDEX_BUILD_THREADS`,
/// else half the CPUs this process may use, at least one.
pub fn build_threads() -> usize {
    static THREADS: OnceLock<usize> = OnceLock::new();
    *THREADS.get_or_init(|| {
        std::env::var("NAMIDB_INDEX_BUILD_THREADS")
            .ok()
            .and_then(|value| value.trim().parse::<usize>().ok())
            .filter(|threads| *threads > 0)
            .unwrap_or_else(|| default_build_threads(available_cpus()))
    })
}

/// Half of `cpus`, at least one.
pub fn default_build_threads(cpus: usize) -> usize {
    (cpus / 2).max(1)
}

fn available_cpus() -> usize {
    std::thread::available_parallelism().map_or(1, |n| n.get())
}

/// Percent of the time maintenance works while a statement runs
/// (`NAMIDB_INDEX_BUILD_DUTY_PERCENT`, 1..=100; 100 turns yielding off).
fn foreground_duty_percent() -> u32 {
    static DUTY: OnceLock<u32> = OnceLock::new();
    *DUTY.get_or_init(|| {
        std::env::var("NAMIDB_INDEX_BUILD_DUTY_PERCENT")
            .ok()
            .and_then(|value| value.trim().parse::<u32>().ok())
            .map(|value| value.clamp(1, 100))
            .unwrap_or(DEFAULT_FOREGROUND_DUTY_PERCENT)
    })
}

static FOREGROUND: AtomicUsize = AtomicUsize::new(0);

/// Held for the run of a statement (query, write, DDL): maintenance yields
/// while any is alive.
#[derive(Debug)]
pub struct Foreground(());

impl Foreground {
    pub fn new() -> Self {
        FOREGROUND.fetch_add(1, Ordering::Relaxed);
        Self(())
    }
}

impl Default for Foreground {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for Foreground {
    fn drop(&mut self) {
        FOREGROUND.fetch_sub(1, Ordering::Relaxed);
    }
}

static PARKED: AtomicUsize = AtomicUsize::new(0);

tokio::task_local! {
    /// The statement the current task runs for ([`with_statement`]).
    static STATEMENT: std::sync::Arc<Foreground>;
}

/// Run `fut` on behalf of `statement` (its registered query's
/// [`Foreground`]): a [`Parked`] taken inside it cancels that statement's
/// count, and nobody else's.
pub async fn with_statement<F: std::future::Future>(
    statement: std::sync::Arc<Foreground>,
    fut: F,
) -> F::Output {
    STATEMENT.scope(statement, fut).await
}

/// The statement the current task runs for, if any ([`with_statement`]).
pub fn current_statement() -> Option<std::sync::Arc<Foreground>> {
    STATEMENT.try_with(std::sync::Arc::clone).ok()
}

/// `fut` with the current task's statement in scope, for a task spawned on
/// the statement's behalf (a shielded write section): task-locals do not
/// cross `tokio::spawn`. The spawned task also keeps a share of the
/// statement's [`Foreground`], so the statement stays counted for as long
/// as that task runs, even once the handler that registered it is gone (a
/// client that left, a request timeout).
pub fn carry_statement<F: std::future::Future>(
    fut: F,
) -> impl std::future::Future<Output = F::Output> {
    let statement = current_statement();
    // Boxed: the futures spawned this way (a write section) are large, and
    // both arms below would otherwise hold one inline; it is built and moved
    // on the spawning thread's stack.
    let fut = Box::pin(fut);
    async move {
        match statement {
            Some(statement) => STATEMENT.scope(statement, fut).await,
            None => fut.await,
        }
    }
}

/// 3.8 W4 (ingest-stall fix 5): held by a statement while it waits for the
/// writer, or for memtable or L0 room (the server's write admission). A
/// parked statement uses no CPU, and what it waits for is maintenance: a
/// flush or a compaction pass. Counting it as foreground made every
/// maintenance thread run at the foreground duty cycle for as long as writes
/// were parked behind L0 debt, a priority inversion that slowed the very
/// merge they waited for. While every running statement is parked,
/// maintenance runs at full speed.
///
/// A `Parked` guard cancels exactly one [`Foreground`]. It brings the one it
/// cancels with it, so it can never cancel the count of another, running
/// statement (review findings rW45-3 and, for the shielded write section, its
/// second pass):
/// - inside a statement's scope ([`with_statement`], [`carry_statement`]) it
///   holds a share of that statement's `Foreground`, so the statement stays
///   counted while it waits even if its handler is gone, and the wait itself
///   cancels it: a statement that is parked does not count;
/// - outside any statement it holds a `Foreground` of its own, so the wait
///   neither counts nor cancels anything.
/// One statement holds at most one `Parked` at a time.
#[derive(Debug)]
pub struct Parked {
    cancels: ParkedForeground,
}

/// The [`Foreground`] a [`Parked`] cancels, held only to be released when
/// it drops.
#[derive(Debug)]
#[allow(dead_code)]
enum ParkedForeground {
    Statement(std::sync::Arc<Foreground>),
    Own(Foreground),
}

impl Parked {
    pub fn new() -> Self {
        // The foreground count goes up (or is already held) before the parked
        // count, so the parked count never exceeds it.
        let cancels = match current_statement() {
            Some(statement) => ParkedForeground::Statement(statement),
            None => ParkedForeground::Own(Foreground::new()),
        };
        PARKED.fetch_add(1, Ordering::Relaxed);
        Self { cancels }
    }

    /// Whether this wait cancels a statement's count (it runs inside a
    /// statement's scope) rather than a `Foreground` of its own.
    pub fn cancels_a_statement(&self) -> bool {
        matches!(self.cancels, ParkedForeground::Statement(_))
    }
}

impl Default for Parked {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for Parked {
    fn drop(&mut self) {
        // Before the foreground it cancels is released (the fields drop
        // after this).
        PARKED.fetch_sub(1, Ordering::Relaxed);
    }
}

/// Statements parked now (see [`Parked`]).
pub fn parked_statements() -> usize {
    PARKED.load(Ordering::Relaxed)
}

/// Whether a statement is running, not counting statements parked on write
/// admission ([`Parked`]).
pub fn foreground_active() -> bool {
    FOREGROUND.load(Ordering::Relaxed) > PARKED.load(Ordering::Relaxed)
}

/// What a maintenance thread's slice boundary ([`yield_slice`]) takes for
/// "a statement is running": [`foreground_active`], except on a test thread
/// that set [`FOREGROUND_FOR_TEST`].
fn pacing_sees_foreground() -> bool {
    #[cfg(test)]
    if let Some(forced) = FOREGROUND_FOR_TEST.with(Cell::get) {
        return forced;
    }
    foreground_active()
}

#[cfg(test)]
thread_local! {
    /// Test-only: what [`pacing_sees_foreground`] answers on this thread
    /// instead of the process-wide count. Other tests of the same process
    /// run statements of their own at any time, so a baseline measured "with
    /// no statement running" cannot rely on that count being zero.
    static FOREGROUND_FOR_TEST: Cell<Option<bool>> = const { Cell::new(None) };
    /// Test-only: how long [`yield_slice`] paused this thread for statements.
    static PAUSED_FOR_TEST: Cell<Duration> = const { Cell::new(Duration::ZERO) };
}

// ── Adaptive duty (3.8 W4, ingest-stall fix 5) ──────────────────────────
//
// The duty cycle bounds what maintenance takes from statements, but a
// statement that waits on the object store uses no CPU: with the CPUs idle,
// the fixed 20% duty only slowed maintenance down. The duty in force is the
// configured one, or the CPU the statements leave idle when that is more:
// the process's CPU time minus maintenance threads' own, over the CPUs this
// process may use, sampled at most every [`SPARE_SAMPLE_EVERY`]. Maintenance
// threads stay at the raised nice value, so the kernel still serves
// statements first. `NAMIDB_INDEX_BUILD_DUTY_ADAPTIVE=0` keeps the fixed duty
// (3.7).

/// How often the spare CPU is re-sampled.
const SPARE_SAMPLE_EVERY: Duration = Duration::from_millis(250);
/// Spare CPU (percent) left to statements beyond what they used.
const SPARE_MARGIN_PERCENT: u32 = 10;

/// CPU time (ns) maintenance threads used, added at each slice boundary and
/// when a maintenance thread ends.
static MAINTENANCE_CPU_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn adaptive_duty_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    #[cfg(test)]
    if FIXED_DUTY_FOR_TEST.load(Ordering::Relaxed) {
        return false;
    }
    *ON.get_or_init(|| !env_flag_off("NAMIDB_INDEX_BUILD_DUTY_ADAPTIVE"))
}

/// Tests that measure the configured duty itself turn the adaptive raise off.
#[cfg(test)]
static FIXED_DUTY_FOR_TEST: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// Percent of `capacity_ns` that `statements_ns` left idle.
fn spare_percent_of(statements_ns: u64, capacity_ns: u64) -> u32 {
    if capacity_ns == 0 {
        return 0;
    }
    100 - (u128::from(statements_ns) * 100 / u128::from(capacity_ns)).min(100) as u32
}

/// CPU time of the calling thread, in ns (Linux; 0 elsewhere).
fn thread_cpu_ns() -> u64 {
    #[cfg(target_os = "linux")]
    {
        let mut ts = libc::timespec {
            tv_sec: 0,
            tv_nsec: 0,
        };
        // SAFETY: plain syscall writing into a local timespec.
        if unsafe { libc::clock_gettime(libc::CLOCK_THREAD_CPUTIME_ID, &mut ts) } == 0 {
            return (ts.tv_sec as u64)
                .saturating_mul(1_000_000_000)
                .saturating_add(ts.tv_nsec as u64);
        }
    }
    0
}

/// CPU time of the whole process, in ns (Linux; 0 elsewhere).
fn process_cpu_ns() -> u64 {
    #[cfg(target_os = "linux")]
    {
        let mut ts = libc::timespec {
            tv_sec: 0,
            tv_nsec: 0,
        };
        // SAFETY: plain syscall writing into a local timespec.
        if unsafe { libc::clock_gettime(libc::CLOCK_PROCESS_CPUTIME_ID, &mut ts) } == 0 {
            return (ts.tv_sec as u64)
                .saturating_mul(1_000_000_000)
                .saturating_add(ts.tv_nsec as u64);
        }
    }
    0
}

struct SpareSample {
    at: Instant,
    process_ns: u64,
    maintenance_ns: u64,
    spare_percent: u32,
}

/// Percent of the process's CPUs the statements left idle over the last
/// sample window (0, so the configured duty, before the first window closes
/// and while another thread samples).
fn spare_cpu_percent() -> u32 {
    static SAMPLE: OnceLock<Mutex<SpareSample>> = OnceLock::new();
    let cell = SAMPLE.get_or_init(|| {
        Mutex::new(SpareSample {
            at: Instant::now(),
            process_ns: process_cpu_ns(),
            maintenance_ns: MAINTENANCE_CPU_NS.load(Ordering::Relaxed),
            spare_percent: 0,
        })
    });
    let Ok(mut sample) = cell.try_lock() else {
        return 0;
    };
    let elapsed = sample.at.elapsed();
    if elapsed >= SPARE_SAMPLE_EVERY {
        let process_ns = process_cpu_ns();
        let maintenance_ns = MAINTENANCE_CPU_NS.load(Ordering::Relaxed);
        let statements_ns = process_ns
            .saturating_sub(sample.process_ns)
            .saturating_sub(maintenance_ns.saturating_sub(sample.maintenance_ns));
        let capacity_ns = (elapsed.as_nanos() as u64).saturating_mul(available_cpus() as u64);
        sample.at = Instant::now();
        sample.process_ns = process_ns;
        sample.maintenance_ns = maintenance_ns;
        sample.spare_percent = spare_percent_of(statements_ns, capacity_ns);
    }
    sample.spare_percent
}

/// The duty cycle in force while a statement runs: the configured one, or
/// the spare CPU less [`SPARE_MARGIN_PERCENT`] when adaptive and higher.
pub fn effective_duty_percent() -> u32 {
    let configured = foreground_duty_percent();
    if configured >= 100 || !adaptive_duty_enabled() {
        return configured;
    }
    configured.max(
        spare_cpu_percent()
            .saturating_sub(SPARE_MARGIN_PERCENT)
            .clamp(1, 100),
    )
}

static DUTY_RAISED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static DUTY_CONFIGURED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// `(paused slices at the configured duty, paused slices at a duty raised by
/// spare CPU)` since start (3.8 W4).
pub fn duty_stats() -> (u64, u64) {
    (
        DUTY_CONFIGURED.load(Ordering::Relaxed),
        DUTY_RAISED.load(Ordering::Relaxed),
    )
}

/// For maintenance that runs as an async task (its reads await on the
/// runtime) rather than on a maintenance thread: called after each read,
/// with how long it took. While a statement runs, it sleeps for `worked`
/// scaled by the duty cycle (`NAMIDB_INDEX_BUILD_DUTY_PERCENT`), at most a
/// second, as a maintenance thread pauses between slices; otherwise it
/// returns at once.
pub async fn yield_to_foreground(worked: Duration) {
    if !foreground_active() {
        return;
    }
    let duty = effective_duty_percent();
    if duty >= 100 {
        return;
    }
    let pause = worked.max(SLICE) * (100 - duty) / duty;
    tokio::time::sleep(pause.min(Duration::from_secs(1))).await;
}

/// Counting semaphore of build slots, for plain threads.
struct BuildSlots {
    free: Mutex<usize>,
    released: Condvar,
}

fn build_slots() -> &'static BuildSlots {
    static SLOTS: OnceLock<BuildSlots> = OnceLock::new();
    SLOTS.get_or_init(|| BuildSlots {
        free: Mutex::new(build_threads()),
        released: Condvar::new(),
    })
}

impl BuildSlots {
    /// Take a slot, waiting at most [`MAX_SLOT_WAIT`]; `false` when the
    /// thread goes on without one.
    fn acquire(&self) -> bool {
        let deadline = Instant::now() + MAX_SLOT_WAIT;
        let mut free = self.free.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            if *free > 0 {
                *free -= 1;
                return true;
            }
            let now = Instant::now();
            if now >= deadline {
                return false;
            }
            free = self
                .released
                .wait_timeout(free, deadline - now)
                .unwrap_or_else(|e| e.into_inner())
                .0;
        }
    }

    fn release(&self) {
        let mut free = self.free.lock().unwrap_or_else(|e| e.into_inner());
        *free += 1;
        drop(free);
        self.released.notify_one();
    }
}

#[derive(Clone, Copy)]
struct SliceState {
    holds_slot: bool,
    slice_start: Instant,
    calls: u32,
    /// The thread's CPU time when its CPU was last added to
    /// [`MAINTENANCE_CPU_NS`].
    cpu_ns: u64,
}

thread_local! {
    /// Set on maintenance threads ([`spawn_blocking`]); [`pace`] is a no-op
    /// elsewhere (a read that shares a decoder with a build never yields).
    static MAINTENANCE: Cell<Option<SliceState>> = const { Cell::new(None) };
}

/// Marks the current thread as a maintenance thread for its lifetime and
/// holds its build slot.
struct MaintenanceThread;

impl MaintenanceThread {
    fn enter() -> Self {
        Self::enter_holding(build_slots().acquire())
    }

    /// Mark the thread; `holds_slot` says whether it already holds a slot
    /// (taken for it by `try_take_build_slots`).
    fn enter_holding(holds_slot: bool) -> Self {
        MAINTENANCE.with(|state| {
            state.set(Some(SliceState {
                holds_slot,
                slice_start: Instant::now(),
                calls: 0,
                cpu_ns: thread_cpu_ns(),
            }))
        });
        Self
    }
}

impl Drop for MaintenanceThread {
    fn drop(&mut self) {
        let state = MAINTENANCE.with(|state| state.take());
        if let Some(state) = state {
            note_maintenance_cpu(state.cpu_ns);
        }
        if state.is_some_and(|state| state.holds_slot) {
            build_slots().release();
        }
    }
}

/// 3.8 W5: up to `wanted` build slots that are free right now, taken
/// without waiting. Each one is handed to a helper thread through
/// [`run_as_maintenance_helper`] (with `holds_slot`), or given back with
/// [`release_build_slots`].
#[cfg(feature = "vector-index")]
pub(crate) fn try_take_build_slots(wanted: usize) -> usize {
    let slots = build_slots();
    let mut free = slots.free.lock().unwrap_or_else(|e| e.into_inner());
    let taken = wanted.min(*free);
    *free -= taken;
    taken
}

/// Give back slots taken by [`try_take_build_slots`] that no helper used.
#[cfg(feature = "vector-index")]
pub(crate) fn release_build_slots(count: usize) {
    for _ in 0..count {
        build_slots().release();
    }
}

/// 3.8 W5: run `f` on the calling thread (a helper a build spawned in a
/// thread scope) as a maintenance thread: lower priority, [`pace`] yields
/// to statements and to the memory gate, CPU counted as maintenance.
/// `holds_slot` is whether the caller took a build slot for this helper
/// with [`try_take_build_slots`]; the slot is released when `f` returns.
#[cfg(feature = "vector-index")]
pub(crate) fn run_as_maintenance_helper<T>(holds_slot: bool, f: impl FnOnce() -> T) -> T {
    let already = MAINTENANCE.with(|state| state.get().is_some());
    if already {
        // Nested on a maintenance thread: it already paces; hand the
        // extra slot back now.
        if holds_slot {
            build_slots().release();
        }
        return f();
    }
    lower_current_thread_priority(background_nice());
    let _maintenance = MaintenanceThread::enter_holding(holds_slot);
    f()
}

/// A yield point of maintenance work; call it from every hot loop of a
/// build (per row, record, posting block). On a maintenance thread, at the
/// end of each slice of work it hands its build slot on, pauses while a
/// statement runs, and takes a slot again. Anywhere else it does nothing.
#[inline]
pub fn pace() {
    MAINTENANCE.with(|cell| {
        let Some(mut state) = cell.get() else {
            return;
        };
        state.calls = state.calls.wrapping_add(1);
        if state.calls % PACE_CHECK_EVERY != 0 {
            cell.set(Some(state));
            return;
        }
        if state.slice_start.elapsed() < SLICE {
            cell.set(Some(state));
            return;
        }
        cell.set(Some(yield_slice(state)));
    })
}

/// Add the calling maintenance thread's CPU since `since_ns`; returns its
/// CPU time now.
fn note_maintenance_cpu(since_ns: u64) -> u64 {
    let now = thread_cpu_ns();
    MAINTENANCE_CPU_NS.fetch_add(now.saturating_sub(since_ns), Ordering::Relaxed);
    now
}

#[cold]
fn yield_slice(mut state: SliceState) -> SliceState {
    if state.holds_slot {
        build_slots().release();
    }
    state.cpu_ns = note_maintenance_cpu(state.cpu_ns);
    if pacing_sees_foreground() {
        let configured = foreground_duty_percent();
        let duty = effective_duty_percent();
        if duty < 100 {
            if duty > configured {
                DUTY_RAISED.fetch_add(1, Ordering::Relaxed);
            } else {
                DUTY_CONFIGURED.fetch_add(1, Ordering::Relaxed);
            }
            #[cfg(test)]
            let pause_started = Instant::now();
            std::thread::sleep(SLICE * (100 - duty) / duty);
            #[cfg(test)]
            PAUSED_FOR_TEST.with(|paused| paused.set(paused.get() + pause_started.elapsed()));
        }
    }
    wait_out_memory_pressure();
    state.holds_slot = build_slots().acquire();
    state.slice_start = Instant::now();
    state
}

// ── Memory gate ─────────────────────────────────────────────────────────
//
// Maintenance allocates outside every query account: a merge's decoders and
// writers, a base build's buffers. The process memory governor (the server)
// publishes what it last sampled through [`set_memory_pressure`]; at every
// slice boundary a maintenance thread then
//
// - works at half speed while the process is over its reclaim threshold;
// - stops while it is at its ceiling, for at most
//   `NAMIDB_COMPACTION_PRESSURE_PAUSE` (default 10 s), and, when the ceiling
//   still holds after that, marks the thread deferred: the merge loops see it
//   through [`deferred`] and give their memory back by failing the pass with
//   [`crate::Error::MemoryLimit`], which the caller retries later with a
//   smaller plan instead of the kernel killing the process. A loop that does
//   not check it (a vector or full-text base build) goes on throttled as
//   over the reclaim threshold, and is no longer deferred once the process
//   leaves the ceiling.
//
// `NAMIDB_COMPACTION_MEMORY_GATE=0` turns the gate off (3.5.4 behaviour).

/// The process's memory state as the governor last sampled it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum MemoryPressure {
    /// Below the reclaim threshold, or no governor.
    Normal,
    /// Over the reclaim threshold, under the ceiling.
    Reclaim,
    /// At or over the ceiling.
    Ceiling,
}

static MEMORY_PRESSURE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
static PRESSURE_PAUSES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static PRESSURE_THROTTLES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static PRESSURE_DEFERRALS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Publish the process's memory state (the server's governor calls this on
/// every sample).
pub fn set_memory_pressure(level: MemoryPressure) {
    let raw = match level {
        MemoryPressure::Normal => 0,
        MemoryPressure::Reclaim => 1,
        MemoryPressure::Ceiling => 2,
    };
    MEMORY_PRESSURE.store(raw, Ordering::Relaxed);
}

/// The last published memory state.
pub fn memory_pressure() -> MemoryPressure {
    match MEMORY_PRESSURE.load(Ordering::Relaxed) {
        0 => MemoryPressure::Normal,
        1 => MemoryPressure::Reclaim,
        _ => MemoryPressure::Ceiling,
    }
}

/// Counters of the memory gate since start: `(pauses at the ceiling, slices
/// throttled over the reclaim threshold, passes deferred)`.
pub fn memory_gate_stats() -> (u64, u64, u64) {
    (
        PRESSURE_PAUSES.load(Ordering::Relaxed),
        PRESSURE_THROTTLES.load(Ordering::Relaxed),
        PRESSURE_DEFERRALS.load(Ordering::Relaxed),
    )
}

/// Whether the memory gate is on (`NAMIDB_COMPACTION_MEMORY_GATE`, default
/// on; `0`, `false`, `off` or `no` turn it off).
pub fn memory_gate_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| !env_flag_off("NAMIDB_COMPACTION_MEMORY_GATE"))
}

/// `true` when `name` is set to `0`, `false`, `off` or `no`.
pub fn env_flag_off(name: &str) -> bool {
    matches!(
        std::env::var(name)
            .map(|value| value.trim().to_ascii_lowercase())
            .as_deref(),
        Ok("0" | "false" | "off" | "no")
    )
}

/// Longest stop at the memory ceiling before a maintenance pass is deferred.
fn pressure_pause_limit() -> Duration {
    static LIMIT: OnceLock<Duration> = OnceLock::new();
    *LIMIT.get_or_init(|| {
        std::env::var("NAMIDB_COMPACTION_PRESSURE_PAUSE")
            .ok()
            .and_then(|value| humantime_secs(&value))
            .unwrap_or(Duration::from_secs(10))
    })
}

/// `"10s"`, `"500ms"` or plain seconds.
fn humantime_secs(raw: &str) -> Option<Duration> {
    let raw = raw.trim();
    if let Some(ms) = raw.strip_suffix("ms") {
        return ms.trim().parse::<u64>().ok().map(Duration::from_millis);
    }
    raw.strip_suffix('s')
        .unwrap_or(raw)
        .trim()
        .parse::<u64>()
        .ok()
        .map(Duration::from_secs)
}

const PRESSURE_POLL: Duration = Duration::from_millis(50);

thread_local! {
    /// Set on a maintenance thread whose pause at the memory ceiling ran
    /// out (see [`deferred`]).
    static DEFERRED: Cell<bool> = const { Cell::new(false) };
}

/// Whether this maintenance thread was told to give up its pass because the
/// process stayed at its memory ceiling. The merge loops check it after
/// [`pace`] and fail with [`crate::Error::MemoryLimit`].
#[inline]
pub fn deferred() -> bool {
    DEFERRED.with(|flag| flag.get())
}

fn wait_out_memory_pressure() {
    if !memory_gate_enabled() {
        return;
    }
    let pressure = memory_pressure();
    if pressure != MemoryPressure::Ceiling {
        // Out of the ceiling the thread is no longer deferred: a loop that
        // carried on (one that does not check [`deferred`]) pauses again at
        // the next ceiling. A merge loop gave its pass up already.
        DEFERRED.with(|flag| flag.set(false));
    }
    match pressure {
        MemoryPressure::Normal => {}
        MemoryPressure::Reclaim => {
            PRESSURE_THROTTLES.fetch_add(1, Ordering::Relaxed);
            std::thread::sleep(SLICE);
        }
        MemoryPressure::Ceiling => {
            if deferred() {
                // Still at the ceiling after this thread's pause ran out, and
                // its loop did not give the pass up (a vector or full-text
                // base build does not check `deferred`): it goes on, but no
                // faster than over the reclaim threshold.
                PRESSURE_THROTTLES.fetch_add(1, Ordering::Relaxed);
                std::thread::sleep(SLICE);
                return;
            }
            PRESSURE_PAUSES.fetch_add(1, Ordering::Relaxed);
            let started = Instant::now();
            let limit = pressure_pause_limit();
            while memory_pressure() == MemoryPressure::Ceiling {
                if started.elapsed() >= limit {
                    PRESSURE_DEFERRALS.fetch_add(1, Ordering::Relaxed);
                    DEFERRED.with(|flag| flag.set(true));
                    tracing::warn!(
                        paused_ms = started.elapsed().as_millis() as u64,
                        "memory pressure: deferring a maintenance pass that is still at the \
                         process memory ceiling"
                    );
                    return;
                }
                std::thread::sleep(PRESSURE_POLL);
            }
        }
    }
}

/// Run `wait` (a blocking wait for input: a channel receive) without holding
/// a build slot, so another maintenance thread can work meanwhile.
pub fn idle<T>(wait: impl FnOnce() -> T) -> T {
    let held = MAINTENANCE.with(|cell| {
        let mut state = cell.get()?;
        let held = state.holds_slot;
        state.holds_slot = false;
        cell.set(Some(state));
        Some(held)
    });
    if held == Some(true) {
        build_slots().release();
    }
    let result = wait();
    if held.is_some() {
        let reacquired = build_slots().acquire();
        MAINTENANCE.with(|cell| {
            if let Some(mut state) = cell.get() {
                state.holds_slot = reacquired;
                state.slice_start = Instant::now();
                cell.set(Some(state));
            } else if reacquired {
                build_slots().release();
            }
        });
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn build_threads_default_to_half_the_cpus() {
        assert_eq!(default_build_threads(1), 1);
        assert_eq!(default_build_threads(2), 1);
        assert_eq!(default_build_threads(3), 1);
        assert_eq!(default_build_threads(8), 4);
        assert!(build_threads() >= 1);
    }

    #[test]
    fn pace_is_a_no_op_off_maintenance_threads() {
        let started = Instant::now();
        for _ in 0..1_000_000 {
            pace();
        }
        assert!(started.elapsed() < Duration::from_secs(2));
    }

    /// Units [`paced_units`] does at least: 64 slice-boundary checks.
    const PACED_MIN_UNITS: u64 = 64 * PACE_CHECK_EVERY as u64;

    /// What [`paced_units`] measured on its maintenance thread.
    struct Paced {
        units: u64,
        /// Time the thread worked: its own CPU time (where the platform
        /// reports it), else its wall time less its pauses.
        worked: Duration,
        /// How long the governor paused the thread at its slice boundaries.
        paused: Duration,
    }

    /// Spin `for_how_long` on a maintenance thread, calling `pace` between
    /// units of work, and on until it has done at least
    /// [`PACED_MIN_UNITS`] (on a CPU-starved host the window alone can end
    /// before the thread reaches a slice boundary: "worked 3.975906ms and
    /// paused 0ns"). `foreground`: what its slice boundaries take for "a
    /// statement is running" (`None`: the process-wide count).
    async fn paced_units(for_how_long: Duration, foreground: Option<bool>) -> Paced {
        spawn_blocking(move || {
            FOREGROUND_FOR_TEST.with(|forced| forced.set(foreground));
            PAUSED_FOR_TEST.with(|paused| paused.set(Duration::ZERO));
            let cpu_started = thread_cpu_ns();
            let started = Instant::now();
            let mut units = 0u64;
            while started.elapsed() < for_how_long || units < PACED_MIN_UNITS {
                // ~10 µs of work per unit.
                let unit = Instant::now();
                while unit.elapsed() < Duration::from_micros(10) {
                    std::hint::spin_loop();
                }
                units += 1;
                pace();
            }
            let elapsed = started.elapsed();
            let cpu = thread_cpu_ns().saturating_sub(cpu_started);
            let paused = PAUSED_FOR_TEST.with(Cell::get);
            // The blocking pool reuses the thread.
            FOREGROUND_FOR_TEST.with(|forced| forced.set(None));
            Paced {
                units,
                worked: if cpu > 0 {
                    Duration::from_nanos(cpu)
                } else {
                    elapsed.saturating_sub(paused)
                },
                paused,
            }
        })
        .await
        .unwrap()
    }

    /// While a statement runs, maintenance works a fraction of the time (at
    /// the configured duty: the statement here is idle, so the 3.8 adaptive
    /// raise would otherwise give maintenance the idle CPU).
    ///
    /// The baseline ("alone") is measured with the thread's view of the
    /// statement count forced to none: the count is process-wide, and a
    /// statement another test of this process runs made the baseline yield
    /// too (a plain `cargo test` run failed with "alone 3921 units, beside a
    /// statement 3757"). A statement of another test is held here while the
    /// baseline runs, so that case is part of every run. The second phase
    /// still goes through the real count and this test's own `Foreground`.
    ///
    /// The share is the thread's work (its own CPU time) against the pauses
    /// the governor made it take, not units done in a wall-clock window: on
    /// a host that gives the test thread a tenth of a core, the units of
    /// both phases are bounded by the CPU the host gives, not by the duty,
    /// and the window could not tell them apart ("alone 4997 units, beside
    /// a statement 5017").
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn maintenance_yields_while_a_statement_runs() {
        FIXED_DUTY_FOR_TEST.store(true, Ordering::Relaxed);
        let another_tests_statement = Foreground::new();
        let alone = paced_units(Duration::from_millis(400), Some(false)).await;
        drop(another_tests_statement);
        let statement = Foreground::new();
        let beside = paced_units(Duration::from_millis(400), None).await;
        drop(statement);
        FIXED_DUTY_FOR_TEST.store(false, Ordering::Relaxed);
        // Alone, maintenance never pauses.
        assert!(alone.units > 0);
        assert_eq!(
            alone.paused,
            Duration::ZERO,
            "maintenance paused with no statement running"
        );
        // Beside a statement it works at most half the time. The default
        // duty is 20%: a slice of at most 4 ms of work plus one check
        // interval, then a 16 ms pause, whatever CPU share the host gives.
        assert!(beside.units > 0);
        let worked = beside.worked.as_secs_f64();
        let share = worked / (worked + beside.paused.as_secs_f64());
        assert!(
            share < 0.5,
            "beside a statement maintenance worked {:?} and paused {:?} ({:.0}% of the time)",
            beside.worked,
            beside.paused,
            share * 100.0
        );
    }

    /// 3.8 W4 (ingest-stall fix 5): a statement parked on write admission
    /// does not count as foreground.
    #[tokio::test]
    async fn a_parked_statement_does_not_hold_maintenance_back() {
        let before = parked_statements();
        let statement = std::sync::Arc::new(Foreground::new());
        assert!(foreground_active());
        let parked =
            with_statement(std::sync::Arc::clone(&statement), async { Parked::new() }).await;
        // The wait cancels its statement's count and adds none of its own
        // (the counters are process-global and other tests of this process
        // run statements too, so the guard itself is checked).
        assert!(parked.cancels_a_statement());
        assert_eq!(std::sync::Arc::strong_count(&statement), 2);
        assert!(parked_statements() > before);
        drop(parked);
        drop(statement);
    }

    /// Second pass of review rW45-3: a `Parked` can never cancel the count
    /// of another, running statement. A wait outside any statement brings a
    /// `Foreground` of its own; one inside a statement's scope keeps a share
    /// of that statement's, so a statement whose handler is gone (a shielded
    /// write section whose client left) still counts for the wait.
    #[tokio::test]
    async fn a_parked_wait_never_cancels_another_running_statement() {
        // Outside any statement.
        let running = Foreground::new();
        let parked = Parked::new();
        assert!(!parked.cancels_a_statement());
        assert!(
            foreground_active(),
            "a wait outside any statement cancelled a running statement"
        );
        drop(parked);

        // A statement whose task was spawned for it (carry_statement), and
        // whose handler then went away.
        let (parked_tx, parked_rx) = tokio::sync::oneshot::channel();
        let (release_tx, release_rx) = tokio::sync::oneshot::channel::<()>();
        let handler_statement = std::sync::Arc::new(Foreground::new());
        let section = STATEMENT.sync_scope(handler_statement, || {
            tokio::spawn(carry_statement(async move {
                let parked = Parked::new();
                parked_tx.send(parked.cancels_a_statement()).unwrap();
                let _ = release_rx.await;
                drop(parked);
            }))
        });
        // The handler's scope (and its share) is gone; the section waits.
        assert!(
            parked_rx.await.unwrap(),
            "the section runs for its statement"
        );
        assert!(
            foreground_active(),
            "a section parked after its handler left cancelled a running statement"
        );
        release_tx.send(()).unwrap();
        section.await.unwrap();
        drop(running);
    }

    /// 3.8 W4: the duty in force is never below the configured one, and the
    /// spare CPU is what the statements left of the capacity.
    #[test]
    fn the_adaptive_duty_never_goes_below_the_configured_one() {
        assert!(effective_duty_percent() >= foreground_duty_percent());
        assert_eq!(spare_percent_of(0, 1_000), 100);
        assert_eq!(spare_percent_of(250, 1_000), 75);
        assert_eq!(spare_percent_of(5_000, 1_000), 0);
        assert_eq!(spare_percent_of(5, 0), 0);
    }

    #[tokio::test]
    async fn returns_the_value_and_reports_a_panic() {
        assert_eq!(spawn_blocking(|| 41 + 1).await, Ok(42));
        let error = spawn_blocking(|| -> u8 { panic!("boom") })
            .await
            .unwrap_err();
        assert!(error.contains("boom"), "{error}");
    }

    #[cfg(target_os = "linux")]
    #[tokio::test]
    async fn the_thread_runs_at_a_lower_priority() {
        let base = unsafe { libc::getpriority(libc::PRIO_PROCESS, 0) };
        let inside = spawn_blocking(|| unsafe {
            let tid = libc::syscall(libc::SYS_gettid) as libc::id_t;
            libc::getpriority(libc::PRIO_PROCESS, tid)
        })
        .await
        .unwrap();
        assert!(
            inside > base || base >= 19,
            "base {base}, maintenance {inside}"
        );
        // The caller's own thread keeps its priority.
        let after = unsafe {
            let tid = libc::syscall(libc::SYS_gettid) as libc::id_t;
            libc::getpriority(libc::PRIO_PROCESS, tid)
        };
        assert_eq!(after, base);
    }
}
