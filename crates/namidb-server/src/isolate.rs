//! Read execution on threads of its own.
//!
//! The executor is cooperative: it checks the deadline, the cancel flag and
//! the memory budget every few thousand rows, but a CPU-bound stretch of a
//! query (rows already in the cache, a cross product, a sort) never yields
//! to the async runtime. Run inline on a runtime worker, one such query
//! pinned that worker for its whole run: with as many heavy queries as
//! workers the server stopped answering anything, health checks included,
//! and a client that disconnected (HTTP) or sent RESET / closed the socket
//! (Bolt) could not be noticed until the query finished, because the task
//! that would notice was the one running the query.
//!
//! [`run_read_isolated_until`] runs a read on a blocking-pool thread instead. The
//! operating system schedules those threads preemptively, so a huge query
//! shares the CPU with the others instead of starving them, and the
//! connection task stays free to notice its client. When the awaiting
//! future is dropped (client gone, request timeout, Bolt RESET) it raises
//! the query's cancel flag, and the query stops at its next cooperative
//! check, within milliseconds. Concurrency stays bounded by the read
//! admission gate (`NAMIDB_MAX_CONCURRENT_QUERIES`).

//!
//! 3.8 W7: every isolated read is listed while it runs ([`RUNNING_READS`]):
//! a read whose caller went away is counted as abandoned (it keeps its
//! entry in `/v0/admin/queries`, marked `abandoned`, until it has really
//! stopped), and [`spawn_overrun_watchdog`] logs, once, every read still
//! running long after its deadline and counts it.

use std::collections::HashMap;
use std::future::Future;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// Reads currently executing on an isolated thread, including any whose
/// caller has gone away and that have not reached their next cooperative
/// check yet.
static RUNNING: AtomicUsize = AtomicUsize::new(0);

/// How many reads are executing on isolated threads right now. A read whose
/// client disconnected stops counting once it has actually stopped, so this
/// is how tests (and operators, through the query metrics) can tell that a
/// cancel really ended the work rather than only the response.
#[doc(hidden)]
pub fn running_isolated_reads() -> usize {
    RUNNING.load(Ordering::Acquire)
}

/// 3.8 W7: one isolated read while it runs.
struct ReadEntry {
    started: Instant,
    deadline: Option<Instant>,
    /// Raised when the caller went away before the read finished.
    abandoned: Arc<AtomicBool>,
    /// Logged by the overrun watchdog already.
    warned: bool,
    /// Keeps the statement's `/v0/admin/queries` entry while the read runs.
    keeper: Option<Arc<crate::metrics::EntryKeeper>>,
}

static NEXT_READ: AtomicU64 = AtomicU64::new(0);

fn running_reads() -> &'static Mutex<HashMap<u64, ReadEntry>> {
    static READS: std::sync::OnceLock<Mutex<HashMap<u64, ReadEntry>>> = std::sync::OnceLock::new();
    READS.get_or_init(|| Mutex::new(HashMap::new()))
}

fn lock_reads() -> std::sync::MutexGuard<'static, HashMap<u64, ReadEntry>> {
    running_reads()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

static ABANDONED_RUNNING: AtomicU64 = AtomicU64::new(0);
static OVERRUNS: AtomicU64 = AtomicU64::new(0);

/// Reads whose caller went away while they ran (client gone, request
/// timeout, Bolt RESET).
pub fn abandoned_running_total() -> u64 {
    ABANDONED_RUNNING.load(Ordering::Relaxed)
}

/// Reads the watchdog found still running long after their deadline.
pub fn overruns_total() -> u64 {
    OVERRUNS.load(Ordering::Relaxed)
}

/// Isolated reads running now whose caller is gone.
pub fn abandoned_running_now() -> usize {
    lock_reads()
        .values()
        .filter(|entry| entry.abandoned.load(Ordering::Relaxed))
        .count()
}

/// Decrements [`RUNNING`] and removes the read's entry when the isolated
/// read ends, however it ends.
struct Running(u64);

impl Running {
    fn enter(deadline: Option<Instant>, abandoned: Arc<AtomicBool>) -> Self {
        RUNNING.fetch_add(1, Ordering::AcqRel);
        let id = NEXT_READ.fetch_add(1, Ordering::Relaxed);
        lock_reads().insert(
            id,
            ReadEntry {
                started: Instant::now(),
                deadline,
                abandoned,
                warned: false,
                keeper: crate::metrics::current_entry_keeper(),
            },
        );
        Running(id)
    }
}

impl Drop for Running {
    fn drop(&mut self) {
        // The keeper (and with it the admin entry) goes after the lock.
        let entry = lock_reads().remove(&self.0);
        drop(entry);
        RUNNING.fetch_sub(1, Ordering::AcqRel);
    }
}

/// Raises the query's cancel flag when dropped while armed.
struct CancelOnDrop(Option<Arc<AtomicBool>>, Arc<AtomicBool>);

impl Drop for CancelOnDrop {
    fn drop(&mut self) {
        if let Some(flag) = &self.0 {
            flag.store(true, Ordering::Relaxed);
            // 3.8 W7: the caller left before the read finished.
            if !self.1.swap(true, Ordering::Relaxed) {
                ABANDONED_RUNNING.fetch_add(1, Ordering::Relaxed);
            }
        }
    }
}

/// When a read counts as overrun: twice its time limit after it started,
/// and at least a second past its deadline.
pub(crate) fn overrun_at(started: Instant, deadline: Instant) -> Instant {
    let limit = deadline.saturating_duration_since(started);
    deadline + limit.max(Duration::from_secs(1))
}

/// How often the overrun watchdog looks.
const WATCHDOG_INTERVAL: Duration = Duration::from_secs(1);

/// One pass of the overrun watchdog at `now`: the reads newly overrun, as
/// (elapsed, deadline passed by, abandoned, statement).
fn overrun_pass(now: Instant) -> Vec<(Duration, Duration, bool, Option<String>)> {
    let mut found = Vec::new();
    let mut reads = lock_reads();
    for entry in reads.values_mut() {
        let Some(deadline) = entry.deadline else {
            continue;
        };
        if entry.warned || now < overrun_at(entry.started, deadline) {
            continue;
        }
        entry.warned = true;
        found.push((
            now.saturating_duration_since(entry.started),
            now.saturating_duration_since(deadline),
            entry.abandoned.load(Ordering::Relaxed),
            entry.keeper.as_ref().and_then(|keeper| keeper.statement()),
        ));
    }
    found
}

/// 3.8 W7: start the overrun watchdog. It never holds the list's lock
/// across anything but a scan of it, and logs outside it.
pub(crate) fn spawn_overrun_watchdog(
    mut shutdown: tokio::sync::watch::Receiver<bool>,
) -> tokio::task::JoinHandle<()> {
    tokio::spawn(async move {
        let mut tick = tokio::time::interval(WATCHDOG_INTERVAL);
        tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
        loop {
            if *shutdown.borrow_and_update() {
                break;
            }
            tokio::select! {
                biased;
                changed = shutdown.changed() => {
                    if changed.is_err() {
                        break;
                    }
                }
                _ = tick.tick() => {
                    for (elapsed, past, abandoned, statement) in overrun_pass(Instant::now()) {
                        OVERRUNS.fetch_add(1, Ordering::Relaxed);
                        tracing::warn!(
                            elapsed_ms = elapsed.as_millis() as u64,
                            past_deadline_ms = past.as_millis() as u64,
                            abandoned,
                            statement = statement.as_deref().unwrap_or(""),
                            isolated_reads = running_isolated_reads(),
                            "a read is still running long after its deadline \
                             (namidb_reads_overrun_total); it has no cooperative check \
                             where it is stuck"
                        );
                    }
                }
            }
        }
    })
}

/// Run `fut` on a blocking-pool thread under the cancel flag in scope (the
/// per-query flag the admin cancel flips) or a fresh one. Dropping the
/// returned future before it completes cancels the query; awaiting it
/// returns the query's own output. The memory budget, deadline and row cap
/// must be scoped inside `fut` (task-locals do not cross threads).
#[cfg(test)]
pub(crate) async fn run_read_isolated<T, F>(fut: F) -> T
where
    F: Future<Output = T> + Send + 'static,
    T: Send + 'static,
{
    run_read_isolated_until(None, fut).await
}

/// `run_read_isolated` for a read whose deadline is `deadline` (3.8 W7:
/// the overrun watchdog judges it by that).
pub(crate) async fn run_read_isolated_until<T, F>(deadline: Option<Instant>, fut: F) -> T
where
    F: Future<Output = T> + Send + 'static,
    T: Send + 'static,
{
    run_read_isolated_measured(deadline, fut).await.0
}

/// What one read statement cost besides its wall time (3.8 S10): the CPU
/// time of its own thread and its waits for shared resources (see
/// [`namidb_storage::statement_waits`]).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct StatementCost {
    /// `None` when not measured (a read run inline on a runtime worker).
    pub cpu: Option<std::time::Duration>,
    pub waits: namidb_storage::statement_waits::StatementWaitsSnapshot,
}

impl StatementCost {
    /// The `namidb-statement-stats` response header: microseconds of CPU
    /// (when measured) and of each wait.
    pub(crate) fn header_value(&self) -> String {
        use namidb_storage::statement_waits::WaitKind;
        let mut out = String::with_capacity(96);
        if let Some(cpu) = self.cpu {
            out.push_str(&format!("cpu_us={}; ", cpu.as_micros()));
        }
        out.push_str(&format!(
            "workspace_wait_us={}; store_wait_us={}; object_gate_wait_us={}",
            self.waits.micros(WaitKind::Workspace),
            self.waits.micros(WaitKind::StorePermit),
            self.waits.object_gate_micros(),
        ));
        out
    }
}

/// [`run_read_isolated_until`], also returning the statement's
/// [`StatementCost`] (observed in the process metrics either way).
pub(crate) async fn run_read_isolated_measured<T, F>(
    deadline: Option<Instant>,
    fut: F,
) -> (T, StatementCost)
where
    F: Future<Output = T> + Send + 'static,
    T: Send + 'static,
{
    let flag = namidb_storage::cancel::current_cancel_flag().unwrap_or_default();
    let abandoned = Arc::new(AtomicBool::new(false));
    let mut guard = CancelOnDrop(Some(Arc::clone(&flag)), Arc::clone(&abandoned));
    let handle = tokio::runtime::Handle::current();
    let running = Running::enter(deadline, abandoned);
    let worker = tokio::task::spawn_blocking(move || {
        let _running = running;
        let waits = namidb_storage::statement_waits::StatementWaits::new();
        let cpu_start = namidb_storage::statement_waits::thread_cpu_time();
        let output = handle.block_on(namidb_storage::cancel::with_cancel_flag(
            flag,
            namidb_storage::statement_waits::with_statement_waits(Arc::clone(&waits), fut),
        ));
        let cpu = cpu_start.and_then(|start| {
            namidb_storage::statement_waits::thread_cpu_time().map(|end| end.saturating_sub(start))
        });
        let cost = StatementCost {
            cpu,
            waits: waits.snapshot(),
        };
        namidb_storage::statement_waits::observe_statement(cost.cpu, &cost.waits);
        // 3.7: near the ceiling, hand what this read freed back now.
        crate::memory::after_blocking_statement();
        (output, cost)
    });
    let output = worker.await;
    guard.0 = None;
    match output {
        Ok(output) => output,
        Err(error) => std::panic::resume_unwind(error.into_panic()),
    }
}

/// Run a read inline (on the current task) with a wait account, observing
/// its waits (no CPU: an inline read shares its worker thread).
pub(crate) async fn run_read_inline_measured<F: Future>(fut: F) -> (F::Output, StatementCost) {
    let waits = namidb_storage::statement_waits::StatementWaits::new();
    let output =
        namidb_storage::statement_waits::with_statement_waits(Arc::clone(&waits), fut).await;
    let cost = StatementCost {
        cpu: None,
        waits: waits.snapshot(),
    };
    namidb_storage::statement_waits::observe_statement(None, &cost.waits);
    (output, cost)
}

/// Run a read that borrows connection state (a Bolt explicit transaction's
/// snapshot or writer) and so cannot move to another thread. On a
/// multi-threaded runtime the current worker hands its other tasks to the
/// rest of the pool for the duration ([`tokio::task::block_in_place`]), so
/// a long statement does not stall unrelated connections; the statement's
/// own deadline, cancel flag and memory budget still stop it. On a
/// current-thread runtime (tests) it simply runs inline.
pub(crate) async fn run_inline_unblocking<F: Future>(fut: F) -> F::Output {
    match tokio::runtime::Handle::try_current() {
        Ok(handle) if handle.runtime_flavor() == tokio::runtime::RuntimeFlavor::MultiThread => {
            tokio::task::block_in_place(move || handle.block_on(fut))
        }
        _ => fut.await,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{Duration, Instant};

    /// A CPU-bound "query" that only stops when its cancel flag is raised.
    async fn spin_until_cancelled() -> bool {
        let started = Instant::now();
        while started.elapsed() < Duration::from_secs(30) {
            if namidb_storage::cancel::check().is_err() {
                return true;
            }
            std::hint::spin_loop();
        }
        false
    }

    #[tokio::test(flavor = "current_thread")]
    async fn a_busy_read_does_not_block_the_runtime_and_stops_when_dropped() {
        let flag = Arc::new(AtomicBool::new(false));
        let query = namidb_storage::cancel::with_cancel_flag(
            Arc::clone(&flag),
            run_read_isolated(spin_until_cancelled()),
        );
        // On a single-threaded runtime an inline busy loop would never let
        // this timeout fire.
        let started = Instant::now();
        let outcome = tokio::time::timeout(Duration::from_millis(200), query).await;
        assert!(outcome.is_err(), "the read finished on its own");
        assert!(started.elapsed() < Duration::from_secs(5));
        // Dropping the read raised its flag.
        assert!(flag.load(Ordering::Relaxed));
    }

    // What the read owns (the call sites move their admission permits in)
    // stays held until the work has really stopped, not only until the
    // caller gave up: otherwise clients that disconnect over and over could
    // keep more reads running than the admission gates allow.
    #[tokio::test(flavor = "current_thread")]
    async fn what_the_read_owns_outlives_an_abandoned_caller() {
        let permit = Arc::new(());
        let held = Arc::clone(&permit);
        let read = run_read_isolated(async move {
            let _held = held;
            spin_until_cancelled().await;
            // A stretch without a cooperative check after the cancel.
            std::thread::sleep(Duration::from_millis(300));
        });
        let outcome = tokio::time::timeout(Duration::from_millis(100), read).await;
        assert!(outcome.is_err(), "the read finished on its own");
        assert_eq!(
            Arc::strong_count(&permit),
            2,
            "released before the read stopped"
        );
        let started = Instant::now();
        while Arc::strong_count(&permit) > 1 {
            assert!(started.elapsed() < Duration::from_secs(5), "never released");
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    }

    // 3.8 W7: a read whose caller left is counted, stays listed in the
    // query registry (marked abandoned) until it has really stopped, and
    // the overrun watchdog reports it once.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn an_abandoned_read_stays_listed_until_it_stops_and_overruns_are_reported_once() {
        let registry = Arc::new(crate::metrics::QueryRegistry::default());
        let registered = registry.register(
            crate::metrics::Protocol::Http,
            "w7",
            "MATCH (n) RETURN n // w7 abandoned",
        );
        let release = Arc::new(AtomicBool::new(false));
        let abandoned_before = abandoned_running_total();
        let read = {
            let release = Arc::clone(&release);
            registered.scope(namidb_storage::cancel::with_cancel_flag(
                registered.cancel_flag(),
                run_read_isolated_until(
                    Some(Instant::now() + Duration::from_millis(10)),
                    async move {
                        // No cooperative check: only `release` ends it.
                        while !release.load(Ordering::Relaxed) {
                            std::thread::sleep(Duration::from_millis(5));
                        }
                    },
                ),
            ))
        };
        let outcome = tokio::time::timeout(Duration::from_millis(100), read).await;
        assert!(outcome.is_err(), "the read finished on its own");
        assert!(abandoned_running_total() > abandoned_before);
        drop(registered);
        let listed = registry.list(None);
        assert_eq!(listed.len(), 1, "still running, still listed");
        assert!(listed[0].abandoned);
        assert!(abandoned_running_now() >= 1);
        // Past twice its limit (and a second past the deadline): reported,
        // with its statement, and only once.
        let later = Instant::now() + Duration::from_secs(3);
        let found = overrun_pass(later);
        assert!(found.iter().any(|(_, _, abandoned, statement)| *abandoned
            && statement.as_deref() == Some("MATCH (n) RETURN n // w7 abandoned")));
        assert!(overrun_pass(later)
            .iter()
            .all(|(_, _, _, statement)| statement.as_deref()
                != Some("MATCH (n) RETURN n // w7 abandoned")));
        release.store(true, Ordering::Relaxed);
        let started = Instant::now();
        while !registry.list(None).is_empty() {
            assert!(started.elapsed() < Duration::from_secs(5), "never removed");
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    }

    #[test]
    fn overrun_is_twice_the_limit_and_at_least_a_second_late() {
        let start = Instant::now();
        assert_eq!(
            overrun_at(start, start + Duration::from_secs(30)),
            start + Duration::from_secs(60)
        );
        assert_eq!(
            overrun_at(start, start + Duration::from_millis(100)),
            start + Duration::from_millis(1100)
        );
    }

    #[tokio::test(flavor = "current_thread")]
    async fn the_output_comes_back() {
        assert_eq!(run_read_isolated(async { 42 }).await, 42);
        // 3.8 S10: the measured variant reports the read's own CPU and waits.
        let (value, cost) = run_read_isolated_measured(None, async {
            namidb_storage::statement_waits::record(
                namidb_storage::statement_waits::WaitKind::Workspace,
                Duration::from_micros(250),
            );
            let mut x = 0u64;
            for i in 0..5_000_000u64 {
                x = x.wrapping_mul(31).wrapping_add(i);
            }
            std::hint::black_box(x)
        })
        .await;
        std::hint::black_box(value);
        assert!(cost.cpu.is_some_and(|cpu| cpu > Duration::ZERO), "{cost:?}");
        assert_eq!(
            cost.waits
                .micros(namidb_storage::statement_waits::WaitKind::Workspace),
            250
        );
        let header = cost.header_value();
        assert!(header.starts_with("cpu_us="), "{header}");
        assert!(header.contains("workspace_wait_us=250"), "{header}");
        let (inline, cost) = run_read_inline_measured(async { 7 }).await;
        assert_eq!((inline, cost.cpu), (7, None));
    }
}
