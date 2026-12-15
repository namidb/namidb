//! Parallel legs of `search.hybrid` (3.6 c-v2).
//!
//! A statement runs as one future on one thread: the dense and the sparse
//! leg of a hybrid search already overlap their store round trips
//! (`try_join`), but their CPU sections (code scoring, block-max scoring,
//! filter evaluation) take turns. When the engine has idle CPU the sparse
//! leg runs on a second thread instead, so the statement costs the slower
//! leg, not the sum of both.
//!
//! The choice is automatic and per statement: parallel only when the load
//! signal ([`namidb_storage::load::pressure`]) says the process is idle,
//! the process may use at least two CPUs, the statement runs on a
//! multi-threaded runtime (the current thread hands its runtime duties to
//! the pool while it waits, [`tokio::task::block_in_place`]) and no
//! profile collector is in scope. Otherwise the legs run as before, so a
//! busy or two-CPU engine under load spends nothing extra.
//! `NAMIDB_HYBRID_PARALLEL_LEGS=0` keeps the sequential legs everywhere;
//! `=1` runs them in parallel whenever the runtime allows, whatever the
//! load (for tests and benchmarks).
//!
//! The second thread runs under the statement's own guards, re-scoped from
//! the task-locals in scope: deadline, operator cancel flag, memory budget
//! (and storage memory hook), row cap, auto-index hint sink and the
//! statement's eligibility / membership memos (shared, so both legs still
//! resolve one filter set once). Both legs are joined before the statement
//! goes on; a panic on the second thread resurfaces on the statement's.

use std::cell::Cell;
use std::future::Future;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

use namidb_storage::search_workspace::{SecondsHistogram, SecondsHistogramSnapshot};

/// `NAMIDB_HYBRID_PARALLEL_LEGS`: `auto` (default), `0`/`off`, `1`/`on`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LegsMode {
    Auto,
    Off,
    On,
}

fn env_mode() -> LegsMode {
    static MODE: OnceLock<LegsMode> = OnceLock::new();
    *MODE.get_or_init(|| {
        match std::env::var("NAMIDB_HYBRID_PARALLEL_LEGS")
            .map(|raw| raw.trim().to_ascii_lowercase())
            .as_deref()
        {
            Ok("0" | "false" | "off" | "no") => LegsMode::Off,
            Ok("1" | "true" | "on" | "yes" | "force") => LegsMode::On,
            _ => LegsMode::Auto,
        }
    })
}

thread_local! {
    static MODE_OVERRIDE: Cell<Option<LegsMode>> = const { Cell::new(None) };
}

/// Test hook: force the mode on the current thread (`None` restores the
/// environment).
#[doc(hidden)]
pub fn set_mode_for_tests(mode: Option<LegsMode>) {
    MODE_OVERRIDE.with(|cell| cell.set(mode));
}

fn mode() -> LegsMode {
    MODE_OVERRIDE.with(Cell::get).unwrap_or_else(env_mode)
}

/// 3.8: wall time of each part of a two-leg or one-leg `search.hybrid`:
/// the dense (vector) leg, the sparse (BM25) leg, hydration of the fused
/// results, and the whole procedure.
pub(crate) static HYBRID_DENSE_SECONDS: SecondsHistogram = SecondsHistogram::new();
pub(crate) static HYBRID_SPARSE_SECONDS: SecondsHistogram = SecondsHistogram::new();
pub(crate) static HYBRID_HYDRATE_SECONDS: SecondsHistogram = SecondsHistogram::new();
pub(crate) static HYBRID_TOTAL_SECONDS: SecondsHistogram = SecondsHistogram::new();

/// Snapshots of the `search.hybrid` part histograms, as
/// `(part, histogram)` for `dense`, `sparse`, `hydrate` and `total`.
pub fn hybrid_part_seconds() -> [(&'static str, SecondsHistogramSnapshot); 4] {
    [
        ("dense", HYBRID_DENSE_SECONDS.snapshot()),
        ("sparse", HYBRID_SPARSE_SECONDS.snapshot()),
        ("hydrate", HYBRID_HYDRATE_SECONDS.snapshot()),
        ("total", HYBRID_TOTAL_SECONDS.snapshot()),
    ]
}

static PARALLEL: AtomicU64 = AtomicU64::new(0);
static SEQUENTIAL: AtomicU64 = AtomicU64::new(0);
static SPAWN_FAILED: AtomicU64 = AtomicU64::new(0);

thread_local! {
    static THREAD_PARALLEL: Cell<u64> = const { Cell::new(0) };
}

/// How the two-leg hybrid searches ran, process-wide.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LegsCounters {
    /// The sparse leg ran on a second thread.
    pub parallel: u64,
    /// Both legs ran on the statement's thread.
    pub sequential: u64,
    /// A second thread was chosen but could not be started (the legs ran
    /// on the statement's thread).
    pub spawn_failed: u64,
}

pub fn counters() -> LegsCounters {
    LegsCounters {
        parallel: PARALLEL.load(Ordering::Relaxed),
        sequential: SEQUENTIAL.load(Ordering::Relaxed),
        spawn_failed: SPAWN_FAILED.load(Ordering::Relaxed),
    }
}

/// Parallel runs started from the current thread (for tests).
pub fn thread_parallel_runs() -> u64 {
    THREAD_PARALLEL.with(Cell::get)
}

/// Whether a hybrid search with both legs should run them in parallel now.
/// Counts the decision.
pub(crate) fn choose_parallel() -> bool {
    let parallel = parallel_allowed();
    if parallel {
        PARALLEL.fetch_add(1, Ordering::Relaxed);
        THREAD_PARALLEL.with(|cell| cell.set(cell.get().saturating_add(1)));
    } else {
        SEQUENTIAL.fetch_add(1, Ordering::Relaxed);
    }
    parallel
}

fn parallel_allowed() -> bool {
    let mode = mode();
    if mode == LegsMode::Off || crate::profile::collector_present() {
        return false;
    }
    let multi_thread = tokio::runtime::Handle::try_current()
        .is_ok_and(|handle| handle.runtime_flavor() == tokio::runtime::RuntimeFlavor::MultiThread);
    if !multi_thread {
        return false;
    }
    match mode {
        LegsMode::On => true,
        LegsMode::Off => false,
        LegsMode::Auto => auto_parallel(namidb_storage::load::cpus(), || {
            namidb_storage::load::pressure()
        }),
    }
}

/// The automatic choice: a second thread only with at least two CPUs and
/// an idle process (a busy one already uses its CPUs for other reads).
fn auto_parallel(cpus: usize, pressure: impl FnOnce() -> namidb_storage::load::Pressure) -> bool {
    cpus >= 2 && pressure() == namidb_storage::load::Pressure::Idle
}

/// The statement guards in scope on the current task, to re-scope on the
/// second thread (task-locals do not cross threads).
struct StatementScope {
    deadline: Option<std::time::Instant>,
    cancel: Option<Arc<std::sync::atomic::AtomicBool>>,
    memory_hook: Option<Arc<dyn namidb_storage::cancel::MemoryHook>>,
    budget: Option<Arc<super::memory::QueryMemoryBudget>>,
    row_cap: Option<usize>,
    hints: Option<super::auto_index::AutoIndexHints>,
    memos: super::walker::StatementMemos,
    /// 3.8: an enclosing read-ahead share of the search workspace, if the
    /// caller scoped one, so searches on both threads hold it together.
    search_share: Option<Arc<namidb_storage::search_workspace::StatementSearchShare>>,
    /// 3.8 S10: the statement's wait account, so the second leg's waits
    /// count for the statement too.
    waits: Option<Arc<namidb_storage::statement_waits::StatementWaits>>,
}

impl StatementScope {
    fn capture() -> Self {
        Self {
            deadline: namidb_storage::cancel::current_deadline(),
            cancel: namidb_storage::cancel::current_cancel_flag(),
            memory_hook: namidb_storage::cancel::current_memory_hook(),
            budget: super::memory::current_query_memory(),
            row_cap: super::limits::scoped_row_cap(),
            hints: super::auto_index::current_hints(),
            memos: super::walker::StatementMemos::capture(),
            search_share: namidb_storage::search_workspace::current_statement_search_share(),
            waits: namidb_storage::statement_waits::current(),
        }
    }

    async fn run<F: Future>(self, fut: F) -> F::Output {
        // The leg's future lives on the heap: the scopes below wrap a
        // pointer, so their (debug-build) frames on the leg thread's fixed
        // stack do not grow with the leg.
        let fut = Box::pin(fut);
        let fut = namidb_storage::statement_waits::scoped(self.waits, fut);
        let fut = namidb_storage::search_workspace::with_given_statement_search_share(
            self.search_share,
            fut,
        );
        let fut = self.memos.scope(fut);
        let fut = async move {
            match self.hints {
                Some(hints) => super::auto_index::with_auto_index_hints(hints, fut).await,
                None => fut.await,
            }
        };
        let fut = super::limits::with_limits(self.deadline, self.row_cap, fut);
        let fut = async move {
            match (self.budget, self.memory_hook) {
                // The budget scopes its own storage hook (the same account).
                (Some(budget), _) => super::memory::with_query_memory(Some(budget), fut).await,
                (None, hook) => namidb_storage::cancel::with_memory_hook(hook, fut).await,
            }
        };
        match self.cancel {
            Some(flag) => namidb_storage::cancel::with_cancel_flag(flag, fut).await,
            None => fut.await,
        }
    }
}

/// Stack of the second leg's thread: the server's runtime threads' size
/// (a leg's future is polled on this stack, as the statement's is on its
/// own; a debug build's futures are large).
const LEG_THREAD_STACK_BYTES: usize = crate::STATEMENT_THREAD_STACK_BYTES;

/// Run `first` on this thread and the future `second` makes on a second
/// thread, both to completion, and return both outputs. Only call this
/// after [`choose_parallel`] said so (it needs a multi-threaded runtime).
/// If the second thread cannot be started, `second` runs here after
/// `first`.
pub(crate) fn run_pair<A, MB, B>(first: A, second: MB) -> (A::Output, B::Output)
where
    A: Future,
    MB: FnOnce() -> B + Send,
    B: Future,
    B::Output: Send,
{
    let handle = tokio::runtime::Handle::current();
    let scope = StatementScope::capture();
    let slot = std::sync::Mutex::new(Some((second, scope)));
    tokio::task::block_in_place(|| {
        std::thread::scope(|threads| {
            let handle = &handle;
            let slot = &slot;
            let spawned = std::thread::Builder::new()
                .name("namidb-hybrid-leg".to_string())
                .stack_size(LEG_THREAD_STACK_BYTES)
                .spawn_scoped(threads, move || {
                    let taken = slot
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner)
                        .take();
                    let (second, scope) = taken.expect("the second leg is taken once");
                    handle.block_on(Box::pin(scope.run(second())))
                });
            let first_output = handle.block_on(Box::pin(first));
            let second_output = match spawned {
                Ok(join) => match join.join() {
                    Ok(output) => output,
                    Err(panic) => std::panic::resume_unwind(panic),
                },
                Err(error) => {
                    SPAWN_FAILED.fetch_add(1, Ordering::Relaxed);
                    tracing::warn!(%error, "hybrid search leg thread did not start; running it inline");
                    let taken = slot
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner)
                        .take();
                    let (second, _scope) = taken.expect("an unstarted leg was never taken");
                    // This thread still has the statement's task-locals in
                    // scope (the poll that called us is on the stack).
                    handle.block_on(Box::pin(second()))
                }
            };
            (first_output, second_output)
        })
    })
}

#[cfg(test)]
mod tests {
    use namidb_storage::load::Pressure;

    use super::*;

    #[test]
    fn auto_runs_the_legs_in_parallel_only_with_idle_spare_cpus() {
        assert!(auto_parallel(2, || Pressure::Idle));
        assert!(auto_parallel(16, || Pressure::Idle));
        for pressure in [Pressure::Busy, Pressure::Saturated] {
            assert!(!auto_parallel(2, || pressure));
            assert!(!auto_parallel(16, || pressure));
        }
        assert!(!auto_parallel(1, || Pressure::Idle));
    }

    /// A leg that spins until its statement's cancel flag is raised.
    async fn spin_until_cancelled() -> bool {
        let started = std::time::Instant::now();
        while started.elapsed() < std::time::Duration::from_secs(30) {
            if namidb_storage::cancel::check().is_err() {
                return true;
            }
            std::hint::spin_loop();
        }
        false
    }

    /// PCSB-4: the server runs a read on a thread of its own and cancels it
    /// by raising its cancel flag when the client goes away
    /// (`isolate::run_read_isolated`), not by dropping the blocked future.
    /// That flag reaches both parallel legs, so both stop at once.
    #[test]
    fn a_raised_cancel_flag_stops_both_parallel_legs() {
        let runtime = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .build()
            .unwrap();
        let flag = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let raiser = {
            let flag = Arc::clone(&flag);
            std::thread::spawn(move || {
                std::thread::sleep(std::time::Duration::from_millis(100));
                flag.store(true, Ordering::Relaxed);
            })
        };
        let started = std::time::Instant::now();
        let (first, second) = runtime.block_on(async move {
            tokio::spawn(namidb_storage::cancel::with_cancel_flag(flag, async {
                run_pair(spin_until_cancelled(), spin_until_cancelled)
            }))
            .await
            .unwrap()
        });
        raiser.join().unwrap();
        assert!(first && second, "both legs saw the cancel");
        assert!(started.elapsed() < std::time::Duration::from_secs(10));
    }

    #[test]
    fn off_and_a_current_thread_runtime_keep_the_legs_sequential() {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .build()
            .unwrap();
        set_mode_for_tests(Some(LegsMode::On));
        assert!(!runtime.block_on(async { parallel_allowed() }));
        set_mode_for_tests(None);
        let runtime = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .build()
            .unwrap();
        for (mode, allowed) in [(LegsMode::On, true), (LegsMode::Off, false)] {
            set_mode_for_tests(Some(mode));
            assert_eq!(
                runtime.block_on(async { parallel_allowed() }),
                allowed,
                "{mode:?}"
            );
        }
        set_mode_for_tests(None);
        assert!(!parallel_allowed(), "outside a runtime");
    }
}
