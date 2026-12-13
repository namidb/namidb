//! Process-wide transient workspace governor for object-native search.
//!
//! Search accelerators must bound not only retained caches but also compressed
//! range responses, decompressed pages, decoded postings/candidates, and
//! result heaps. This pool serialises or throttles concurrent queries against
//! one byte budget without changing their requested recall or semantics.

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};

use tokio::sync::{OwnedSemaphorePermit, Semaphore};

use crate::error::Error;

/// Exact-byte process-wide transient search-workspace setting.
pub(crate) const SEARCH_WORKSPACE_MAX_BYTES_ENV: &str = "NAMIDB_SEARCH_WORKSPACE_MAX_BYTES";
/// Exact-byte result cap used by APIs whose `k = None` contract materialises
/// every hit.
pub(crate) const SEARCH_MAX_RESULT_BYTES_ENV: &str = "NAMIDB_SEARCH_MAX_RESULT_BYTES";
/// Maximum UTF-8 bytes across the configured string fields of one document
/// analysed by the exact BM25 fallback.
pub(crate) const BM25_MAX_DOCUMENT_BYTES_ENV: &str = "NAMIDB_BM25_MAX_DOCUMENT_BYTES";
/// Smallest default transient workspace shared by all concurrent searches:
/// 256 MiB, the default on a server with up to two CPUs. See
/// [`default_search_workspace_bytes`].
pub(crate) const DEFAULT_SEARCH_WORKSPACE_MAX_BYTES: usize = 256 * 1024 * 1024;
/// Default workspace per CPU above the floor.
const SEARCH_WORKSPACE_BYTES_PER_CPU: usize = 128 * 1024 * 1024;
/// Largest default workspace, whatever the CPU count.
const SEARCH_WORKSPACE_DEFAULT_CEILING: usize = 2 * 1024 * 1024 * 1024;

/// Default for `NAMIDB_SEARCH_WORKSPACE_MAX_BYTES`.
///
/// The server runs about two reads per CPU at once, and every search among
/// them reserves its scoring workspace here. A fixed 256 MiB made an
/// 8-CPU server queue a third or more of its searches on the workspace while
/// the CPUs sat idle. The default therefore grows with the CPUs the process
/// may use: 128 MiB per CPU, at least 256 MiB, at most 2 GiB, and never more
/// than an eighth of `NAMIDB_MEMORY_MAX_BYTES` (when set) above the floor.
pub(crate) fn default_search_workspace_bytes(
    cpus: usize,
    memory_max_bytes: Option<usize>,
) -> usize {
    let by_cpu = SEARCH_WORKSPACE_BYTES_PER_CPU.saturating_mul(cpus).clamp(
        DEFAULT_SEARCH_WORKSPACE_MAX_BYTES,
        SEARCH_WORKSPACE_DEFAULT_CEILING,
    );
    match memory_max_bytes {
        Some(memory) if memory > 0 => {
            by_cpu.min((memory / 8).max(DEFAULT_SEARCH_WORKSPACE_MAX_BYTES))
        }
        _ => by_cpu,
    }
}
/// Searches the workspace is shared between when one plans its batches: the
/// server's default read concurrency (two per CPU, at least four), so every
/// admitted read can hold its share at once.
pub(crate) fn planned_concurrent_searches(cpus: usize) -> usize {
    cpus.saturating_mul(2).max(4)
}
/// Default materialised-result allowance for an unbounded search: 64 MiB.
pub(crate) const DEFAULT_SEARCH_MAX_RESULT_BYTES: usize = 64 * 1024 * 1024;
/// Default exact-fallback document ceiling: 1 MiB of configured string fields.
pub(crate) const DEFAULT_BM25_MAX_DOCUMENT_BYTES: usize = 1024 * 1024;
/// Conservative transient-workspace multiplier for streaming one BM25
/// document.
///
/// One UTF-8 input byte can account for at most one emitted token. The dominant
/// adversarial shape is therefore thousands of unique, very short terms: allow
/// 128 bytes per hash-table entry (owned `String`, count, buckets, allocator
/// slack, and a resize peak), then another 32 bytes per input byte for Unicode
/// lowercase expansion, the rolling tokenizer scratch, and allocator slack.
pub(crate) const BM25_DOCUMENT_WORKSPACE_MULTIPLIER: usize = 160;
#[cfg(test)]
const BM25_UNIQUE_TERM_ENTRY_ESTIMATE_BYTES: usize = 128;
/// Conservative retained/transient allowance for one materialised text hit.
///
/// The query layer may temporarily hold a ranking entry, an output tuple, a
/// deduplication-map entry, and allocator/hash-table overhead for the same
/// logical hit. Keeping this estimate central makes the range-readable,
/// legacy, and exact-fallback paths enforce one contract.
pub(crate) const MATERIALISED_TEXT_RESULT_BYTES_PER_HIT: usize = 320;
/// How often a reservation waiting for workspace re-checks its query's
/// cancel flag and memory account (its deadline wakes it exactly).
const RESERVE_INTERRUPT_POLL: std::time::Duration = std::time::Duration::from_millis(50);

/// `NAMIDB_SEARCH_RESERVE_INTERRUPTIBLE=0`: wait for workspace without
/// honouring the query's deadline or cancel flag (3.5.4 behaviour).
fn reserve_interruptible() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        !matches!(
            std::env::var("NAMIDB_SEARCH_RESERVE_INTERRUPTIBLE").as_deref(),
            Ok("0" | "false" | "off")
        )
    })
}

/// Semaphore accounting granularity. Every reservation rounds upward.
pub(crate) const SEARCH_WORKSPACE_UNIT_BYTES: usize = 4 * 1024;

/// Snapshot of process-wide query-workspace counters.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SearchWorkspaceMetrics {
    /// Effective byte capacity after rounding down to 4-KiB units.
    pub capacity_bytes: usize,
    /// Bytes currently reserved by active query phases.
    pub reserved_bytes: usize,
    /// Process-lifetime high-water mark of reserved bytes.
    pub peak_reserved_bytes: usize,
    /// Reservations granted, including zero-byte reservations.
    pub successful_reservations: u64,
    /// Reservations that observed insufficient immediately available permits
    /// and therefore had to await the fair semaphore.
    pub contended_reservations: u64,
    /// Requests rejected because one query's estimate exceeded total capacity.
    pub rejected_reservations: u64,
    /// Waits that ended because the query timed out, was cancelled or ran
    /// out of memory before the workspace freed up.
    pub interrupted_reservations: u64,
}

/// A byte-accounted, fair Tokio semaphore shared by search implementations.
#[derive(Debug)]
pub(crate) struct SearchWorkspacePool {
    semaphore: Arc<Semaphore>,
    capacity_bytes: usize,
    reserved_bytes: Arc<AtomicUsize>,
    peak_reserved_bytes: Arc<AtomicUsize>,
    successful_reservations: Arc<AtomicU64>,
    contended_reservations: Arc<AtomicU64>,
    rejected_reservations: Arc<AtomicU64>,
    interrupted_reservations: Arc<AtomicU64>,
    planned_searches: usize,
}

static SHARED_SEARCH_WORKSPACE: OnceLock<SearchWorkspacePool> = OnceLock::new();

impl SearchWorkspacePool {
    pub(crate) fn new(configured_capacity_bytes: usize) -> Self {
        // Round down so one semaphore unit can never make the effective
        // assignment exceed the operator's exact-byte ceiling.
        let units =
            (configured_capacity_bytes / SEARCH_WORKSPACE_UNIT_BYTES).min(u32::MAX as usize);
        let capacity_bytes = units.saturating_mul(SEARCH_WORKSPACE_UNIT_BYTES);
        Self {
            semaphore: Arc::new(Semaphore::new(units)),
            capacity_bytes,
            reserved_bytes: Arc::new(AtomicUsize::new(0)),
            peak_reserved_bytes: Arc::new(AtomicUsize::new(0)),
            successful_reservations: Arc::new(AtomicU64::new(0)),
            contended_reservations: Arc::new(AtomicU64::new(0)),
            rejected_reservations: Arc::new(AtomicU64::new(0)),
            interrupted_reservations: Arc::new(AtomicU64::new(0)),
            planned_searches: 1,
        }
    }

    /// Plan each search against `1 / searches` of the pool
    /// ([`Self::planning_budget_bytes`]).
    pub(crate) fn with_planned_searches(mut self, searches: usize) -> Self {
        self.planned_searches = searches.max(1);
        self
    }

    pub(crate) fn capacity_bytes(&self) -> usize {
        self.capacity_bytes
    }

    /// What one search may plan to hold for read-ahead it can do without:
    /// navigation batches beyond one page and rerank waves beyond one page.
    /// It is an equal share of the pool for every read the server runs at
    /// once by default ([`planned_concurrent_searches`]). A search that
    /// sized those batches against the whole pool reserved all of it (or a
    /// quarter, once the 64-page cap bound), so searches ran one or a few at
    /// a time however many CPUs the process had. The minimal plan (one page
    /// of each) is still admitted up to the whole capacity.
    pub(crate) fn planning_budget_bytes(&self) -> usize {
        self.capacity_bytes / self.planned_searches.max(1)
    }

    /// Reserve enough 4-KiB units for `required_bytes`.
    ///
    /// Requests larger than the entire pool fail immediately. Requests that
    /// individually fit wait fairly behind active queries and therefore never
    /// need to lower `k`, probing effort, or any other accuracy control.
    pub(crate) async fn reserve(
        &self,
        operation: &'static str,
        required_bytes: usize,
    ) -> Result<SearchWorkspaceReservation, Error> {
        let units = required_bytes
            .checked_add(SEARCH_WORKSPACE_UNIT_BYTES - 1)
            .map(|bytes| bytes / SEARCH_WORKSPACE_UNIT_BYTES)
            .filter(|units| *units <= u32::MAX as usize);
        let Some(units) = units else {
            self.rejected_reservations.fetch_add(1, Ordering::Relaxed);
            return Err(self.exceeded(operation, required_bytes));
        };
        let reserved_bytes = units.saturating_mul(SEARCH_WORKSPACE_UNIT_BYTES);
        if reserved_bytes > self.capacity_bytes {
            self.rejected_reservations.fetch_add(1, Ordering::Relaxed);
            return Err(self.exceeded(operation, required_bytes));
        }

        if units > self.semaphore.available_permits() {
            self.contended_reservations.fetch_add(1, Ordering::Relaxed);
        }
        tracing::trace!(
            operation,
            required_bytes,
            available_bytes = self.semaphore.available_permits() * SEARCH_WORKSPACE_UNIT_BYTES,
            "search workspace reservation"
        );
        let permit = if units == 0 {
            None
        } else {
            Some(self.acquire(units as u32).await?)
        };
        let previous = self
            .reserved_bytes
            .fetch_add(reserved_bytes, Ordering::AcqRel);
        update_peak(
            &self.peak_reserved_bytes,
            previous.saturating_add(reserved_bytes),
        );
        self.successful_reservations.fetch_add(1, Ordering::Relaxed);

        Ok(SearchWorkspaceReservation {
            permit,
            reserved_bytes,
            current: Arc::clone(&self.reserved_bytes),
        })
    }

    /// The permits of one reservation. Uncontended it is one atomic
    /// exchange. A wait honours the query's guards: it ends with
    /// [`Error::Timeout`] at the scoped deadline, and with the matching
    /// error once the query is cancelled or its memory account refuses
    /// (polled every [`RESERVE_INTERRUPT_POLL`]), instead of holding the
    /// query, its admission slot and its other reservations until another
    /// search finishes. A query past its deadline gives up without
    /// waiting. `NAMIDB_SEARCH_RESERVE_INTERRUPTIBLE=0` waits unguarded as
    /// 3.5.4 did.
    async fn acquire(&self, units: u32) -> Result<OwnedSemaphorePermit, Error> {
        let closed = || Error::invariant("search workspace pool is unexpectedly closed");
        match Arc::clone(&self.semaphore).try_acquire_many_owned(units) {
            Ok(permit) => return Ok(permit),
            Err(tokio::sync::TryAcquireError::Closed) => return Err(closed()),
            Err(tokio::sync::TryAcquireError::NoPermits) => {}
        }
        let acquire = Arc::clone(&self.semaphore).acquire_many_owned(units);
        if !crate::cancel::guarded() || !reserve_interruptible() {
            return acquire.await.map_err(|_| closed());
        }
        // 3.8 W6: a deadline that passes here passed in the queue, behind
        // other statements' searches: the server answers it as a retryable
        // `overloaded` refusal, not as the 504 of a statement that ran out of
        // time doing its own work.
        // A deadline already gone before the wait began is the statement's
        // own time: the plain timeout.
        crate::cancel::check().inspect_err(|_| self.note_interrupted())?;
        let queued_since = std::time::Instant::now();
        let check = || {
            crate::op_timing::note_if_timeout(
                crate::cancel::check(),
                crate::op_timing::StopKind::QueueDeadline,
                "search_workspace",
                queued_since,
            )
            .inspect_err(|_| self.note_interrupted())
        };
        tokio::pin!(acquire);
        loop {
            let poll_at = tokio::time::Instant::now() + RESERVE_INTERRUPT_POLL;
            let wake_at = match crate::cancel::current_deadline() {
                Some(deadline) => poll_at.min(tokio::time::Instant::from_std(deadline)),
                None => poll_at,
            };
            tokio::select! {
                biased;
                permit = &mut acquire => return permit.map_err(|_| closed()),
                () = tokio::time::sleep_until(wake_at) => check()?,
            }
        }
    }

    fn note_interrupted(&self) {
        self.interrupted_reservations
            .fetch_add(1, Ordering::Relaxed);
    }

    pub(crate) fn metrics(&self) -> SearchWorkspaceMetrics {
        SearchWorkspaceMetrics {
            capacity_bytes: self.capacity_bytes,
            reserved_bytes: self.reserved_bytes.load(Ordering::Acquire),
            peak_reserved_bytes: self.peak_reserved_bytes.load(Ordering::Acquire),
            successful_reservations: self.successful_reservations.load(Ordering::Relaxed),
            contended_reservations: self.contended_reservations.load(Ordering::Relaxed),
            rejected_reservations: self.rejected_reservations.load(Ordering::Relaxed),
            interrupted_reservations: self.interrupted_reservations.load(Ordering::Relaxed),
        }
    }

    fn exceeded(&self, operation: &'static str, required_bytes: usize) -> Error {
        Error::QueryWorkspaceExceeded {
            operation,
            required_bytes,
            capacity_bytes: self.capacity_bytes,
        }
    }
}

/// RAII permit returned by [`SearchWorkspacePool::reserve`].
#[derive(Debug)]
pub struct SearchWorkspaceReservation {
    // Dropping this field returns semaphore permits.
    permit: Option<OwnedSemaphorePermit>,
    reserved_bytes: usize,
    current: Arc<AtomicUsize>,
}

impl Drop for SearchWorkspaceReservation {
    fn drop(&mut self) {
        self.current
            .fetch_sub(self.reserved_bytes, Ordering::AcqRel);
        // Keep the permit alive until after accounting has been decremented.
        self.permit.take();
    }
}

pub(crate) fn shared_search_workspace() -> &'static SearchWorkspacePool {
    SHARED_SEARCH_WORKSPACE.get_or_init(|| {
        let memory_max_bytes = std::env::var("NAMIDB_MEMORY_MAX_BYTES")
            .ok()
            .and_then(|raw| raw.trim().parse::<usize>().ok());
        let cpus = std::thread::available_parallelism().map_or(1, |n| n.get());
        let configured = env_bytes(
            SEARCH_WORKSPACE_MAX_BYTES_ENV,
            default_search_workspace_bytes(cpus, memory_max_bytes),
        );
        let pool = SearchWorkspacePool::new(configured)
            .with_planned_searches(planned_concurrent_searches(cpus));
        tracing::info!(
            configured_bytes = configured,
            effective_bytes = pool.capacity_bytes(),
            unit_bytes = SEARCH_WORKSPACE_UNIT_BYTES,
            planning_budget_bytes = pool.planning_budget_bytes(),
            "resolved process-wide search workspace"
        );
        pool
    })
}

/// Return process-wide search-workspace counters if a search already
/// initialised the pool.
///
/// Metrics scrapes deliberately do not initialise the pool or sample its
/// environment configuration as a side effect.
pub fn search_workspace_metrics() -> Option<SearchWorkspaceMetrics> {
    SHARED_SEARCH_WORKSPACE
        .get()
        .map(SearchWorkspacePool::metrics)
}

/// Exact configured ceiling for APIs that materialise every search result.
pub fn search_max_result_bytes() -> usize {
    env_bytes(SEARCH_MAX_RESULT_BYTES_ENV, DEFAULT_SEARCH_MAX_RESULT_BYTES)
}

/// Maximum number of materialised text hits admitted by the process result
/// budget. Query-layer exact fallbacks use the same ceiling as persisted FTS
/// readers so changing execution paths cannot bypass the memory contract.
pub fn search_max_text_result_hits() -> usize {
    search_max_result_bytes() / MATERIALISED_TEXT_RESULT_BYTES_PER_HIT
}

/// Conservative retained/transient estimate for materialised text results.
pub fn estimated_text_result_bytes(hits: usize) -> usize {
    hits.saturating_mul(MATERIALISED_TEXT_RESULT_BYTES_PER_HIT)
}

/// UTF-8 document ceiling for the exact BM25 corpus fallback.
pub fn bm25_max_document_bytes() -> usize {
    env_bytes(BM25_MAX_DOCUMENT_BYTES_ENV, DEFAULT_BM25_MAX_DOCUMENT_BYTES)
}

/// Conservative peak workspace reserved for one streaming BM25 document.
pub fn estimated_bm25_document_workspace_bytes(document_bytes: usize) -> usize {
    document_bytes.saturating_mul(BM25_DOCUMENT_WORKSPACE_MULTIPLIER)
}

/// Acquire process-wide transient workspace for a search phase implemented
/// outside the storage crate (for example the exact Cypher fallback).
pub async fn reserve_search_workspace(
    operation: &'static str,
    required_bytes: usize,
) -> Result<SearchWorkspaceReservation, Error> {
    shared_search_workspace()
        .reserve(operation, required_bytes)
        .await
}

fn env_bytes(name: &str, default: usize) -> usize {
    match std::env::var(name) {
        Ok(value) => match value.trim().parse::<usize>() {
            Ok(bytes) => bytes,
            Err(error) => {
                tracing::warn!(name, value, %error, default, "ignoring invalid byte setting");
                default
            }
        },
        Err(std::env::VarError::NotPresent) => default,
        Err(std::env::VarError::NotUnicode(_)) => {
            tracing::warn!(name, default, "ignoring non-UTF-8 byte setting");
            default
        }
    }
}

fn update_peak(peak: &AtomicUsize, value: usize) {
    let mut observed = peak.load(Ordering::Relaxed);
    while value > observed {
        match peak.compare_exchange_weak(observed, value, Ordering::Relaxed, Ordering::Relaxed) {
            Ok(_) => break,
            Err(actual) => observed = actual,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;
    use std::fmt::Write;

    #[tokio::test]
    async fn reservations_round_up_and_return_permits() {
        let pool = SearchWorkspacePool::new(3 * SEARCH_WORKSPACE_UNIT_BYTES);
        let reservation = pool.reserve("test search", 1).await.unwrap();
        assert_eq!(reservation.reserved_bytes, SEARCH_WORKSPACE_UNIT_BYTES);
        assert_eq!(pool.metrics().reserved_bytes, SEARCH_WORKSPACE_UNIT_BYTES);
        drop(reservation);
        assert_eq!(pool.metrics().reserved_bytes, 0);
    }

    #[tokio::test]
    async fn oversized_reservation_is_explicit_and_does_not_change_usage() {
        let pool = SearchWorkspacePool::new(SEARCH_WORKSPACE_UNIT_BYTES);
        let error = pool
            .reserve("exact vector search", SEARCH_WORKSPACE_UNIT_BYTES + 1)
            .await
            .unwrap_err();
        assert!(matches!(
            error,
            Error::QueryWorkspaceExceeded {
                operation: "exact vector search",
                required_bytes,
                capacity_bytes,
            } if required_bytes == SEARCH_WORKSPACE_UNIT_BYTES + 1
                && capacity_bytes == SEARCH_WORKSPACE_UNIT_BYTES
        ));
        let metrics = pool.metrics();
        assert_eq!(metrics.reserved_bytes, 0);
        assert_eq!(metrics.rejected_reservations, 1);
    }

    #[tokio::test]
    async fn concurrent_reservations_never_exceed_the_pool() {
        let pool = Arc::new(SearchWorkspacePool::new(2 * SEARCH_WORKSPACE_UNIT_BYTES));
        let first = pool
            .reserve("first", 2 * SEARCH_WORKSPACE_UNIT_BYTES)
            .await
            .unwrap();
        let waiting_pool = Arc::clone(&pool);
        let waiter = tokio::spawn(async move {
            waiting_pool
                .reserve("second", SEARCH_WORKSPACE_UNIT_BYTES)
                .await
                .unwrap()
        });
        tokio::task::yield_now().await;
        assert!(!waiter.is_finished());
        drop(first);
        let second = waiter.await.unwrap();
        assert_eq!(pool.metrics().peak_reserved_bytes, pool.capacity_bytes());
        drop(second);
        assert_eq!(pool.metrics().reserved_bytes, 0);
        assert_eq!(pool.metrics().contended_reservations, 1);
    }

    /// 3.8 W6: a deadline that passes while the reservation waits behind
    /// other searches leaves a queue-deadline note on the statement's trace
    /// (the server answers it as `overloaded`); one already gone before the
    /// wait began leaves none (a plain timeout).
    #[tokio::test]
    async fn a_deadline_passed_in_the_queue_is_noted_on_the_statement() {
        use crate::op_timing::{register_statement, StopKind};
        use std::sync::atomic::AtomicBool;
        use std::time::{Duration, Instant};

        let pool = Arc::new(SearchWorkspacePool::new(2 * SEARCH_WORKSPACE_UNIT_BYTES));
        let _held = pool
            .reserve("holder", 2 * SEARCH_WORKSPACE_UNIT_BYTES)
            .await
            .unwrap();

        let flag = Arc::new(AtomicBool::new(false));
        let guard = register_statement(&flag);
        let deadline = Instant::now() + Duration::from_millis(80);
        let waited = crate::cancel::with_cancel_flag(
            Arc::clone(&flag),
            crate::cancel::with_deadline(
                Some(deadline),
                pool.reserve("waiter", SEARCH_WORKSPACE_UNIT_BYTES),
            ),
        )
        .await;
        assert!(matches!(waited, Err(Error::Timeout)), "{waited:?}");
        let note = guard.trace().stop().expect("queue deadline noted");
        assert_eq!(note.kind, StopKind::QueueDeadline);
        assert_eq!(note.what, "search_workspace");
        assert!(note.waited >= Duration::from_millis(60), "{note:?}");

        let late_flag = Arc::new(AtomicBool::new(false));
        let late = register_statement(&late_flag);
        let expired = crate::cancel::with_cancel_flag(
            Arc::clone(&late_flag),
            crate::cancel::with_deadline(
                Some(Instant::now()),
                pool.reserve("late", SEARCH_WORKSPACE_UNIT_BYTES),
            ),
        )
        .await;
        assert!(matches!(expired, Err(Error::Timeout)));
        assert_eq!(late.trace().stop(), None);
    }

    /// A search waiting for workspace another query holds gives up at its
    /// deadline (and at once when the deadline already passed), and on an
    /// operator cancel within one poll, without taking any permit.
    #[tokio::test]
    async fn a_blocked_reservation_ends_at_the_deadline_or_on_cancel() {
        use std::sync::atomic::AtomicBool;
        use std::time::{Duration, Instant};

        let pool = Arc::new(SearchWorkspacePool::new(2 * SEARCH_WORKSPACE_UNIT_BYTES));
        let held = pool
            .reserve("holder", 2 * SEARCH_WORKSPACE_UNIT_BYTES)
            .await
            .unwrap();

        let started = Instant::now();
        let deadline = started + Duration::from_millis(120);
        let waited = crate::cancel::with_deadline(
            Some(deadline),
            pool.reserve("waiter", SEARCH_WORKSPACE_UNIT_BYTES),
        )
        .await;
        let elapsed = started.elapsed();
        assert!(matches!(waited, Err(Error::Timeout)), "{waited:?}");
        assert!(elapsed >= Duration::from_millis(110), "{elapsed:?}");
        assert!(elapsed < Duration::from_secs(2), "{elapsed:?}");

        let started = Instant::now();
        let expired = crate::cancel::with_deadline(
            Some(started),
            pool.reserve("late", SEARCH_WORKSPACE_UNIT_BYTES),
        )
        .await;
        assert!(matches!(expired, Err(Error::Timeout)));
        assert!(started.elapsed() < Duration::from_millis(100));

        let flag = Arc::new(AtomicBool::new(false));
        let waiter = {
            let pool = Arc::clone(&pool);
            let flag = Arc::clone(&flag);
            tokio::spawn(crate::cancel::with_cancel_flag(flag, async move {
                pool.reserve("cancelled", SEARCH_WORKSPACE_UNIT_BYTES)
                    .await
                    .map(|_| ())
            }))
        };
        tokio::time::sleep(Duration::from_millis(30)).await;
        assert!(!waiter.is_finished());
        let flipped = Instant::now();
        flag.store(true, Ordering::Relaxed);
        let cancelled = waiter.await.unwrap();
        assert!(matches!(cancelled, Err(Error::Cancelled)), "{cancelled:?}");
        assert!(flipped.elapsed() < Duration::from_secs(1));

        let metrics = pool.metrics();
        assert_eq!(metrics.interrupted_reservations, 3);
        assert_eq!(metrics.reserved_bytes, 2 * SEARCH_WORKSPACE_UNIT_BYTES);
        drop(held);
        // A free pool admits even a query whose deadline passed: the reads
        // behind the reservation stop it.
        let free =
            crate::cancel::with_deadline(Some(Instant::now()), pool.reserve("free", 1)).await;
        assert!(free.is_ok());
    }

    #[test]
    fn default_bm25_document_and_unbounded_results_fit_one_reservation() {
        let document = estimated_bm25_document_workspace_bytes(DEFAULT_BM25_MAX_DOCUMENT_BYTES);
        // The flat fallback retains one sentinel hit beyond the unbounded
        // result ceiling so it can report truncation rather than return it.
        let results =
            DEFAULT_SEARCH_MAX_RESULT_BYTES.saturating_add(MATERIALISED_TEXT_RESULT_BYTES_PER_HIT);
        assert!(
            document.saturating_add(results) <= DEFAULT_SEARCH_WORKSPACE_MAX_BYTES,
            "defaults must not reject every exact unbounded BM25 query"
        );
    }

    #[test]
    fn default_workspace_grows_with_cpus_within_memory() {
        const MIB: usize = 1024 * 1024;
        // Up to two CPUs: the historical 256 MiB.
        assert_eq!(default_search_workspace_bytes(1, None), 256 * MIB);
        assert_eq!(
            default_search_workspace_bytes(2, Some(4 * 1024 * MIB)),
            256 * MIB
        );
        // Grows per CPU, capped at 2 GiB.
        assert_eq!(default_search_workspace_bytes(8, None), 1024 * MIB);
        assert_eq!(default_search_workspace_bytes(64, None), 2048 * MIB);
        // Never above an eighth of the memory ceiling, never below the floor.
        assert_eq!(
            default_search_workspace_bytes(8, Some(4 * 1024 * MIB)),
            512 * MIB
        );
        assert_eq!(
            default_search_workspace_bytes(8, Some(512 * MIB)),
            256 * MIB
        );
        assert_eq!(default_search_workspace_bytes(8, Some(0)), 1024 * MIB);
    }

    #[test]
    fn bm25_document_multiplier_covers_adversarial_unique_terms_and_cjk() {
        fn assert_model_fits(text: &str) {
            let tokens = crate::text::tokenize(text);
            let unique: HashSet<&str> = tokens.iter().map(String::as_str).collect();
            let unique_map_model = unique.iter().fold(0usize, |bytes, token| {
                bytes.saturating_add(
                    BM25_UNIQUE_TERM_ENTRY_ESTIMATE_BYTES.saturating_add(token.len()),
                )
            });
            let reservation = estimated_bm25_document_workspace_bytes(text.len());
            assert!(
                unique_map_model <= reservation,
                "{} unique tokens require modeled {unique_map_model} bytes, \
                 reservation is {reservation}",
                unique.len()
            );
        }

        // 4,095 distinct overlapping bigrams from one separator-free run.
        let cjk: String = (0x3400..0x4400)
            .map(|codepoint| char::from_u32(codepoint).unwrap())
            .collect();
        assert_model_fits(&cjk);

        // Thousands of small unique terms maximise map-entry overhead relative
        // to retained token bytes.
        let mut short_unique = String::new();
        for i in 0..8_192 {
            write!(&mut short_unique, "t{i:x} ").unwrap();
        }
        assert_model_fits(&short_unique);
    }

    /// Every read the server admits by default (two per CPU, at least four)
    /// can hold a planning share of the pool at the same time.
    #[test]
    fn planning_shares_cover_the_default_read_concurrency() {
        assert_eq!(planned_concurrent_searches(1), 4);
        assert_eq!(planned_concurrent_searches(2), 4);
        assert_eq!(planned_concurrent_searches(8), 16);
        for cpus in [1, 2, 8, 16] {
            let capacity = default_search_workspace_bytes(cpus, None);
            let pool = SearchWorkspacePool::new(capacity)
                .with_planned_searches(planned_concurrent_searches(cpus));
            let reads = planned_concurrent_searches(cpus);
            assert!(pool.planning_budget_bytes() * reads <= pool.capacity_bytes());
            assert!(
                pool.planning_budget_bytes() >= 16 * 1024 * 1024,
                "{cpus} CPUs"
            );
        }
        // A pool built without a share plans against all of it, as before.
        let pool = SearchWorkspacePool::new(64 * 1024 * 1024);
        assert_eq!(pool.planning_budget_bytes(), pool.capacity_bytes());
    }
}
