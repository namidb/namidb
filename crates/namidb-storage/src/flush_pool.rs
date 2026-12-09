//! 3.7 S2: the bounded pool a flush builds its SSTs and sidecars on.
//!
//! A flush used to encode everything on one blocking thread: the node SST,
//! each of its sidecars (unique, equality, composite, label index, exact
//! locator, property pages, statistics) and, one edge type after the other,
//! both directions of every edge type. Under batch ingest that one thread
//! was the bound: the memtable reached its hard bound and writes waited for
//! the flush for tens of seconds.
//!
//! Now the independent pieces run on up to [`flush_build_threads`] threads.
//! The pool is scoped to one build (`std::thread::scope`), so nothing
//! outlives the flush and every borrowed row stays valid. Work is handed out
//! dynamically: the calling thread always works, and an extra thread is
//! started only while a permit is free, so nested parallel sections (the
//! node body's chunks inside the node task) never exceed the bound. Results
//! come back in input order, so the output is the same whatever the
//! interleaving.
//!
//! `NAMIDB_FLUSH_BUILD_THREADS=1` runs the 3.6 serial flush code unchanged.

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::Duration;

use crate::error::{Error, Result};

/// Environment knob: threads one flush build may use. `1` restores the 3.6
/// serial flush. Unset (or `0`/`auto`): [`default_flush_build_threads`] of
/// the CPUs the process may use.
pub const FLUSH_BUILD_THREADS_ENV: &str = "NAMIDB_FLUSH_BUILD_THREADS";

/// Hard ceiling of the pool, whatever the knob says.
pub const MAX_FLUSH_BUILD_THREADS: usize = 16;

/// Ceiling of the automatic default.
pub const DEFAULT_MAX_FLUSH_BUILD_THREADS: usize = 8;

/// Memory each pool thread beyond the first is charged when the process has a
/// memory ceiling: the automatic default keeps `threads <= ceiling / this`.
pub const FLUSH_BUILD_BYTES_PER_THREAD: usize = 512 * 1024 * 1024;

/// `0` = not configured: read the environment.
static CONFIGURED: AtomicUsize = AtomicUsize::new(0);

/// Test override; `0` = none.
static OVERRIDE: AtomicUsize = AtomicUsize::new(0);

/// The automatic pool size for `cpus` CPUs: half of them (the other half
/// keeps serving the writes that land during the flush), at least one and
/// at most [`DEFAULT_MAX_FLUSH_BUILD_THREADS`]. Measured: on 2 CPUs a
/// 2-thread pool cost batch writers about a fifth of their throughput while
/// the serial build kept up; on 8 CPUs 4 threads flushed as fast as 8.
pub fn default_flush_build_threads(cpus: usize) -> usize {
    (cpus / 2).clamp(1, DEFAULT_MAX_FLUSH_BUILD_THREADS)
}

/// The automatic pool size for `cpus` CPUs in a process whose memory ceiling
/// is `memory_max_bytes` (`0` = none): [`default_flush_build_threads`],
/// further limited to one thread per [`FLUSH_BUILD_BYTES_PER_THREAD`] of the
/// ceiling (at least one). A 512 MiB or 1 GiB process therefore builds
/// serially whatever its CPU count.
pub fn default_flush_build_threads_within(cpus: usize, memory_max_bytes: usize) -> usize {
    let by_cpu = default_flush_build_threads(cpus);
    if memory_max_bytes == 0 {
        return by_cpu;
    }
    by_cpu.min((memory_max_bytes / FLUSH_BUILD_BYTES_PER_THREAD).max(1))
}

/// Parse the knob: `None` for unset, empty, `0` or `auto`.
fn env_threads() -> Option<usize> {
    let raw = std::env::var(FLUSH_BUILD_THREADS_ENV).ok()?;
    let raw = raw.trim();
    if raw.is_empty() || raw.eq_ignore_ascii_case("auto") {
        return None;
    }
    match raw.parse::<usize>() {
        Ok(0) => None,
        Ok(n) => Some(n.min(MAX_FLUSH_BUILD_THREADS)),
        Err(_) => {
            tracing::warn!(
                value = raw,
                "{FLUSH_BUILD_THREADS_ENV} is not a number; using the automatic size"
            );
            None
        }
    }
}

fn cpus() -> usize {
    static CPUS: OnceLock<usize> = OnceLock::new();
    *CPUS.get_or_init(|| std::thread::available_parallelism().map_or(1, |n| n.get()))
}

/// Size the pool for a process whose memory ceiling is `memory_max_bytes`
/// (`0` = none). An explicit [`FLUSH_BUILD_THREADS_ENV`] wins. Returns the
/// size and whether it came from the knob. The server calls this once at
/// boot; without the call the pool uses the knob or the CPU default.
pub fn configure_flush_build_threads(memory_max_bytes: usize) -> (usize, bool) {
    let (threads, explicit) = match env_threads() {
        Some(n) => (n, true),
        None => (
            default_flush_build_threads_within(cpus(), memory_max_bytes),
            false,
        ),
    };
    CONFIGURED.store(threads, Ordering::Relaxed);
    (threads, explicit)
}

/// Threads one flush build may use (at least one).
pub fn flush_build_threads() -> usize {
    let forced = OVERRIDE.load(Ordering::Relaxed);
    if forced > 0 {
        return forced;
    }
    let configured = CONFIGURED.load(Ordering::Relaxed);
    if configured > 0 {
        return configured;
    }
    static FROM_ENV: OnceLock<usize> = OnceLock::new();
    *FROM_ENV.get_or_init(|| env_threads().unwrap_or_else(|| default_flush_build_threads(cpus())))
}

/// Test hook: force the pool size (`None` restores the configured size).
/// Process-wide: tests that use it must not run concurrently with other
/// flushes whose size matters.
#[doc(hidden)]
pub fn set_flush_build_threads_for_tests(threads: Option<usize>) {
    OVERRIDE.store(
        threads.map_or(0, |n| n.clamp(1, MAX_FLUSH_BUILD_THREADS)),
        Ordering::Relaxed,
    );
}

/// Test hook: when non-zero, flush SST ids are deterministic (see
/// [`set_deterministic_sst_ids_for_tests`]).
static TEST_ID_CLOCK_MS: AtomicU64 = AtomicU64::new(0);

/// Test hook: `Some(ms)` makes the next flushes name their SSTs with UUIDv7
/// ids whose timestamp is `ms` and whose random bits are a hash of the SST's
/// kind and scope, so a serial and a pooled flush of the same memtable can be
/// compared byte for byte. `None` restores fresh `Uuid::now_v7()` ids.
#[doc(hidden)]
pub fn set_deterministic_sst_ids_for_tests(clock_ms: Option<u64>) {
    TEST_ID_CLOCK_MS.store(clock_ms.unwrap_or(0), Ordering::Relaxed);
}

/// The id of a new flush SST of `tag` (its kind and direction) and `scope`.
pub(crate) fn flush_sst_id(tag: &str, scope: &str) -> uuid::Uuid {
    let clock = TEST_ID_CLOCK_MS.load(Ordering::Relaxed);
    if clock == 0 {
        return uuid::Uuid::now_v7();
    }
    let hash = xxhash_rust::xxh3::xxh3_128(format!("{tag}\0{scope}").as_bytes()).to_be_bytes();
    let mut bytes = [0u8; 16];
    bytes[..6].copy_from_slice(&clock.to_be_bytes()[2..]);
    bytes[6..].copy_from_slice(&hash[6..]);
    bytes[6] = 0x70 | (bytes[6] & 0x0F);
    bytes[8] = 0x80 | (bytes[8] & 0x3F);
    uuid::Uuid::from_bytes(bytes)
}

static PEAK_THREADS: AtomicUsize = AtomicUsize::new(0);

/// Most threads one flush build has had running at once since start (for
/// tests and the measurement harness).
pub fn flush_build_peak_threads() -> usize {
    PEAK_THREADS.load(Ordering::Relaxed)
}

static BUILDS: AtomicU64 = AtomicU64::new(0);
static BUILD_ROWS: AtomicU64 = AtomicU64::new(0);
static BUILD_MICROS: AtomicU64 = AtomicU64::new(0);
static SEARCH_MICROS: AtomicU64 = AtomicU64::new(0);
static UPLOAD_MICROS: AtomicU64 = AtomicU64::new(0);
static MAX_BUILD_MICROS: AtomicU64 = AtomicU64::new(0);
static LAST_THREADS: AtomicUsize = AtomicUsize::new(0);

/// Totals of every flush build since start (exported as metrics).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct FlushBuildStats {
    /// Flush builds that uploaded their objects.
    pub builds: u64,
    /// Memtable rows they covered.
    pub rows: u64,
    /// Time spent encoding SSTs and sidecars (the pooled phase).
    pub build_micros: u64,
    /// Time spent building search deltas.
    pub search_micros: u64,
    /// Time spent uploading.
    pub upload_micros: u64,
    /// The longest single SST/sidecar build phase.
    pub max_build_micros: u64,
    /// Threads the last build was allowed (0 before the first).
    pub last_threads: usize,
}

/// See [`FlushBuildStats`].
pub fn flush_build_stats() -> FlushBuildStats {
    FlushBuildStats {
        builds: BUILDS.load(Ordering::Relaxed),
        rows: BUILD_ROWS.load(Ordering::Relaxed),
        build_micros: BUILD_MICROS.load(Ordering::Relaxed),
        search_micros: SEARCH_MICROS.load(Ordering::Relaxed),
        upload_micros: UPLOAD_MICROS.load(Ordering::Relaxed),
        max_build_micros: MAX_BUILD_MICROS.load(Ordering::Relaxed),
        last_threads: LAST_THREADS.load(Ordering::Relaxed),
    }
}

pub(crate) fn record_flush_build(
    rows: usize,
    threads: usize,
    build: Duration,
    search: Duration,
    upload: Duration,
) {
    let micros = |d: Duration| u64::try_from(d.as_micros()).unwrap_or(u64::MAX);
    BUILDS.fetch_add(1, Ordering::Relaxed);
    BUILD_ROWS.fetch_add(rows as u64, Ordering::Relaxed);
    BUILD_MICROS.fetch_add(micros(build), Ordering::Relaxed);
    SEARCH_MICROS.fetch_add(micros(search), Ordering::Relaxed);
    UPLOAD_MICROS.fetch_add(micros(upload), Ordering::Relaxed);
    MAX_BUILD_MICROS.fetch_max(micros(build), Ordering::Relaxed);
    LAST_THREADS.store(threads, Ordering::Relaxed);
}

/// One flush build's thread budget.
pub(crate) struct BuildPool {
    threads: usize,
    /// Extra threads still allowed to start.
    free: AtomicUsize,
}

impl BuildPool {
    pub(crate) fn new(threads: usize) -> Self {
        let threads = threads.clamp(1, MAX_FLUSH_BUILD_THREADS);
        Self {
            threads,
            free: AtomicUsize::new(threads - 1),
        }
    }

    pub(crate) fn threads(&self) -> usize {
        self.threads
    }

    fn try_take(&self, want: usize) -> usize {
        let mut free = self.free.load(Ordering::Relaxed);
        loop {
            let take = free.min(want);
            if take == 0 {
                return 0;
            }
            match self.free.compare_exchange_weak(
                free,
                free - take,
                Ordering::AcqRel,
                Ordering::Relaxed,
            ) {
                Ok(_) => {
                    let running = self.threads - (free - take);
                    PEAK_THREADS.fetch_max(running, Ordering::Relaxed);
                    return take;
                }
                Err(now) => free = now,
            }
        }
    }

    fn give_back(&self, n: usize) {
        if n > 0 {
            self.free.fetch_add(n, Ordering::AcqRel);
        }
    }

    /// Run `f` on every item and return the results in item order. The
    /// calling thread works too; up to `items.len() - 1` extra threads join
    /// while permits are free. The first error in item order is returned (in
    /// parallel every item still runs); a panic is an invariant error.
    pub(crate) fn map<T, R, F>(&self, items: Vec<T>, f: F) -> Result<Vec<R>>
    where
        T: Send,
        R: Send,
        F: Fn(T) -> Result<R> + Sync,
    {
        let n = items.len();
        if n == 0 {
            return Ok(Vec::new());
        }
        let extra = if n > 1 { self.try_take(n - 1) } else { 0 };
        if extra == 0 {
            return items.into_iter().map(f).collect();
        }
        let slots: Vec<Mutex<Option<T>>> = items.into_iter().map(|t| Mutex::new(Some(t))).collect();
        let results: Vec<Mutex<Option<Result<R>>>> = (0..n).map(|_| Mutex::new(None)).collect();
        let next = AtomicUsize::new(0);
        let work = || loop {
            let i = next.fetch_add(1, Ordering::Relaxed);
            if i >= n {
                break;
            }
            let item = slots[i]
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .take()
                .expect("each flush build item is taken once");
            let out = f(item);
            *results[i].lock().unwrap_or_else(|p| p.into_inner()) = Some(out);
        };
        let joined = std::thread::scope(|scope| {
            let handles: Vec<_> = (0..extra)
                .map(|_| {
                    let work = &work;
                    scope.spawn(crate::sst::nodes::with_legacy_node_layout(work))
                })
                .collect();
            work();
            let mut all_ok = true;
            for handle in handles {
                all_ok &= handle.join().is_ok();
            }
            all_ok
        });
        self.give_back(extra);
        if !joined {
            return Err(Error::invariant("flush build thread panicked"));
        }
        results
            .into_iter()
            .map(|slot| {
                slot.into_inner()
                    .unwrap_or_else(|p| p.into_inner())
                    .unwrap_or_else(|| Err(Error::invariant("flush build item did not run")))
            })
            .collect()
    }

    /// Run `a` and `b`, in parallel when a permit is free.
    pub(crate) fn join<RA, RB, A, B>(&self, a: A, b: B) -> Result<(RA, RB)>
    where
        RA: Send,
        RB: Send,
        A: FnOnce() -> Result<RA> + Send,
        B: FnOnce() -> Result<RB> + Send,
    {
        if self.try_take(1) == 0 {
            let ra = a();
            let rb = b();
            return Ok((ra?, rb?));
        }
        let (ra, rb) = std::thread::scope(|scope| {
            let handle = scope.spawn(crate::sst::nodes::with_legacy_node_layout(b));
            let ra = a();
            let rb = handle
                .join()
                .unwrap_or_else(|_| Err(Error::invariant("flush build thread panicked")));
            (ra, rb)
        });
        self.give_back(1);
        Ok((ra?, rb?))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_follows_cpus_and_memory() {
        assert_eq!(default_flush_build_threads(0), 1);
        assert_eq!(default_flush_build_threads(1), 1);
        assert_eq!(default_flush_build_threads(2), 1);
        assert_eq!(default_flush_build_threads(3), 1);
        assert_eq!(default_flush_build_threads(4), 2);
        assert_eq!(default_flush_build_threads(8), 4);
        assert_eq!(
            default_flush_build_threads(64),
            DEFAULT_MAX_FLUSH_BUILD_THREADS
        );
        let mib = 1024 * 1024;
        // 512 MiB / 0.5 CPU, 2 GiB / 1 CPU, 8 GiB / 2 CPUs (90% ceilings).
        assert_eq!(default_flush_build_threads_within(1, 460 * mib), 1);
        assert_eq!(default_flush_build_threads_within(4, 460 * mib), 1);
        assert_eq!(default_flush_build_threads_within(1, 1843 * mib), 1);
        assert_eq!(default_flush_build_threads_within(2, 7372 * mib), 1);
        assert_eq!(default_flush_build_threads_within(8, 7372 * mib), 4);
        assert_eq!(default_flush_build_threads_within(16, 1843 * mib), 3);
        assert_eq!(default_flush_build_threads_within(16, 0), 8);
    }

    #[test]
    fn map_keeps_order_runs_everything_and_bounds_threads() {
        let pool = BuildPool::new(4);
        let live = AtomicUsize::new(0);
        let peak = AtomicUsize::new(0);
        let out = pool
            .map((0..64).collect::<Vec<u32>>(), |i| {
                let now = live.fetch_add(1, Ordering::SeqCst) + 1;
                peak.fetch_max(now, Ordering::SeqCst);
                // Nested sections share the same budget.
                let inner = pool.map(vec![i, i + 1], |x| Ok(x * 2))?;
                std::thread::sleep(std::time::Duration::from_millis(1));
                live.fetch_sub(1, Ordering::SeqCst);
                Ok(inner[0] + inner[1])
            })
            .unwrap();
        assert_eq!(out, (0..64).map(|i| 4 * i + 2).collect::<Vec<_>>());
        assert!(peak.load(Ordering::SeqCst) <= 4);
        assert_eq!(pool.free.load(Ordering::SeqCst), 3);
    }

    #[test]
    fn map_reports_the_first_error_in_item_order() {
        let pool = BuildPool::new(3);
        let ran = AtomicUsize::new(0);
        let err = pool
            .map((0..10).collect::<Vec<u32>>(), |i| {
                ran.fetch_add(1, Ordering::SeqCst);
                if i == 3 || i == 7 {
                    Err(Error::invariant(format!("item {i}")))
                } else {
                    Ok(i)
                }
            })
            .unwrap_err();
        assert!(err.to_string().contains("item 3"), "{err}");
        assert_eq!(ran.load(Ordering::SeqCst), 10);
        assert_eq!(pool.free.load(Ordering::SeqCst), 2);
    }

    #[test]
    fn join_runs_both_sides_serially_without_permits() {
        let pool = BuildPool::new(1);
        let (a, b) = pool.join(|| Ok(1), || Ok(2)).unwrap();
        assert_eq!((a, b), (1, 2));
        let pool = BuildPool::new(2);
        let (a, b) = pool
            .join(
                || Ok(std::thread::current().id()),
                || Ok(std::thread::current().id()),
            )
            .unwrap();
        assert_ne!(a, b);
        assert!(pool
            .join(|| Ok(1), || Err::<u8, _>(Error::invariant("b")))
            .is_err());
        assert_eq!(pool.free.load(Ordering::SeqCst), 1);
    }
}
