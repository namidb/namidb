//! Per-statement wait accounting (3.8 S10).
//!
//! A statement can spend its time computing, or waiting for one of three
//! shared resources: search workspace (the fair pool of decoded-search
//! memory), process-wide object-store read permits, and the per-object
//! range-read gates of a pinned object (16 ranged and 128 small reads in
//! flight per object). The process metrics show each wait in aggregate;
//! [`StatementWaits`] adds them up for one statement so a slow statement
//! can say which one it waited on.
//!
//! The server scopes one [`StatementWaits`] around each read statement
//! ([`with_statement_waits`]). Wait sites call [`record`], which adds to the
//! statement in scope (if any) and always to the process histograms. The
//! scope is a tokio task-local, so it follows the statement's own future;
//! a range-cache fetch carries the scope of the statement that started it
//! (a statement that joins a fetch already in flight is not charged for
//! that fetch's waits), and the hybrid's second-thread leg carries it
//! through the query layer's statement scope ([`current`] + [`scoped`]).

use std::future::Future;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Duration;

use crate::search_workspace::{SecondsHistogram, SecondsHistogramSnapshot};

/// What a statement waited for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WaitKind {
    /// The required part of a search workspace reservation.
    Workspace,
    /// A process-wide object-store read permit (`NAMIDB_STORE_MAX_INFLIGHT_READS`).
    StorePermit,
    /// A pinned object's ranged-read gate (16 in flight per object).
    ObjectRangeGate,
    /// A pinned object's small-read gate (128 in flight per object).
    ObjectSmallGate,
}

impl WaitKind {
    pub const ALL: [WaitKind; 4] = [
        WaitKind::Workspace,
        WaitKind::StorePermit,
        WaitKind::ObjectRangeGate,
        WaitKind::ObjectSmallGate,
    ];

    pub fn as_str(self) -> &'static str {
        match self {
            WaitKind::Workspace => "workspace",
            WaitKind::StorePermit => "store_permit",
            WaitKind::ObjectRangeGate => "object_range_gate",
            WaitKind::ObjectSmallGate => "object_small_gate",
        }
    }

    fn index(self) -> usize {
        self as usize
    }
}

/// The waits of one statement, in nanoseconds per [`WaitKind`].
#[derive(Debug, Default)]
pub struct StatementWaits {
    nanos: [AtomicU64; 4],
    waits: [AtomicU64; 4],
}

/// A copy of [`StatementWaits`] at one moment.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct StatementWaitsSnapshot {
    /// Microseconds waited per [`WaitKind`] (indexed as [`WaitKind::ALL`]).
    pub micros: [u64; 4],
    /// Waits per [`WaitKind`] (an immediate grant is not a wait).
    pub waits: [u64; 4],
}

impl StatementWaitsSnapshot {
    pub fn micros(&self, kind: WaitKind) -> u64 {
        self.micros[kind.index()]
    }

    pub fn waits(&self, kind: WaitKind) -> u64 {
        self.waits[kind.index()]
    }

    /// Microseconds waited for either per-object gate.
    pub fn object_gate_micros(&self) -> u64 {
        self.micros(WaitKind::ObjectRangeGate)
            .saturating_add(self.micros(WaitKind::ObjectSmallGate))
    }
}

impl StatementWaits {
    pub fn new() -> Arc<Self> {
        Arc::new(Self::default())
    }

    fn add(&self, kind: WaitKind, waited: Duration) {
        let nanos = u64::try_from(waited.as_nanos()).unwrap_or(u64::MAX);
        self.nanos[kind.index()].fetch_add(nanos, Ordering::Relaxed);
        self.waits[kind.index()].fetch_add(1, Ordering::Relaxed);
    }

    pub fn snapshot(&self) -> StatementWaitsSnapshot {
        StatementWaitsSnapshot {
            micros: std::array::from_fn(|slot| self.nanos[slot].load(Ordering::Relaxed) / 1_000),
            waits: std::array::from_fn(|slot| self.waits[slot].load(Ordering::Relaxed)),
        }
    }
}

tokio::task_local! {
    // `None` inside a scope is the same as no scope: a carried account that
    // was absent. One scope future type for both keeps the wrapper the
    // size of the future it wraps (a hybrid leg's debug-build future is
    // polled on a fixed stack).
    static CURRENT: Option<Arc<StatementWaits>>;
}

/// Run `fut` with `waits` as its statement's wait account.
pub fn with_statement_waits<F: Future>(
    waits: Arc<StatementWaits>,
    fut: F,
) -> impl Future<Output = F::Output> {
    CURRENT.scope(Some(waits), fut)
}

/// The wait account in scope on this task, to carry into work the
/// statement hands to another task (see [`scoped`]).
pub fn current() -> Option<Arc<StatementWaits>> {
    CURRENT.try_with(Option::clone).ok().flatten()
}

/// Run `fut` under `waits` when there is one (a carried [`current`]).
pub fn scoped<F: Future>(
    waits: Option<Arc<StatementWaits>>,
    fut: F,
) -> impl Future<Output = F::Output> {
    CURRENT.scope(waits, fut)
}

static OBJECT_GATE_WAIT: [SecondsHistogram; 2] = [SecondsHistogram::new(), SecondsHistogram::new()];

/// Record that the statement in scope (if any) waited `waited` for `kind`.
/// The per-object gates are also observed in process histograms
/// ([`object_gate_wait_seconds`]) and in the 3.8 W1 per-object cap wait
/// counters ([`crate::op_timing::object_cap_waits`]); workspace and store-permit waits have
/// their own process metrics at their sites.
pub fn record(kind: WaitKind, waited: Duration) {
    match kind {
        WaitKind::ObjectRangeGate => {
            OBJECT_GATE_WAIT[0].observe(waited);
            // 3.8 W1: the same wait in `namidb_store_object_cap_waits_total`.
            crate::op_timing::note_object_cap_wait(false, waited);
        }
        WaitKind::ObjectSmallGate => {
            OBJECT_GATE_WAIT[1].observe(waited);
            crate::op_timing::note_object_cap_wait(true, waited);
        }
        WaitKind::Workspace | WaitKind::StorePermit => {}
    }
    let _ = CURRENT.try_with(|waits| {
        if let Some(waits) = waits {
            waits.add(kind, waited);
        }
    });
}

/// Waits for a pinned object's per-object read gates (`range`, `small`):
/// only acquisitions that had to wait are observed.
pub fn object_gate_wait_seconds() -> [(&'static str, SecondsHistogramSnapshot); 2] {
    [
        ("range", OBJECT_GATE_WAIT[0].snapshot()),
        ("small", OBJECT_GATE_WAIT[1].snapshot()),
    ]
}

static STATEMENT_CPU: SecondsHistogram = SecondsHistogram::new();
static STATEMENT_WAIT: [SecondsHistogram; 4] = [
    SecondsHistogram::new(),
    SecondsHistogram::new(),
    SecondsHistogram::new(),
    SecondsHistogram::new(),
];

/// Observe one finished read statement: the CPU time of its own thread
/// (`None`: not measured, e.g. a read run inline on a runtime worker) and
/// its waits. Every statement is observed in each wait histogram (zero
/// when it did not wait), so `_sum / _count` is the mean wait per
/// statement.
pub fn observe_statement(cpu: Option<Duration>, waits: &StatementWaitsSnapshot) {
    if let Some(cpu) = cpu {
        STATEMENT_CPU.observe(cpu);
    }
    for kind in WaitKind::ALL {
        STATEMENT_WAIT[kind.index()].observe(Duration::from_micros(waits.micros(kind)));
    }
}

/// CPU time per read statement (its own thread; work it hands to other
/// tasks is not included).
pub fn statement_cpu_seconds() -> SecondsHistogramSnapshot {
    STATEMENT_CPU.snapshot()
}

/// Wait per read statement, by [`WaitKind`].
pub fn statement_wait_seconds() -> [(&'static str, SecondsHistogramSnapshot); 4] {
    WaitKind::ALL.map(|kind| (kind.as_str(), STATEMENT_WAIT[kind.index()].snapshot()))
}

/// Acquire one permit of a pinned object's gate `semaphore`, recording a
/// wait as `kind` when none was free.
pub(crate) async fn acquire_gate(
    semaphore: &tokio::sync::Semaphore,
    kind: WaitKind,
) -> Result<tokio::sync::SemaphorePermit<'_>, tokio::sync::AcquireError> {
    if let Ok(permit) = semaphore.try_acquire() {
        return Ok(permit);
    }
    let started = std::time::Instant::now();
    let permit = semaphore.acquire().await;
    record(kind, started.elapsed());
    permit
}

/// [`acquire_gate`] for an owned permit.
pub(crate) async fn acquire_gate_owned(
    semaphore: Arc<tokio::sync::Semaphore>,
    kind: WaitKind,
) -> Result<tokio::sync::OwnedSemaphorePermit, tokio::sync::AcquireError> {
    match Arc::clone(&semaphore).try_acquire_owned() {
        Ok(permit) => return Ok(permit),
        Err(tokio::sync::TryAcquireError::Closed) => {
            return Err(semaphore_closed_error().await);
        }
        Err(tokio::sync::TryAcquireError::NoPermits) => {}
    }
    let started = std::time::Instant::now();
    let permit = semaphore.acquire_owned().await;
    record(kind, started.elapsed());
    permit
}

/// An `AcquireError` (it has no public constructor): what acquiring a
/// closed semaphore returns.
async fn semaphore_closed_error() -> tokio::sync::AcquireError {
    let closed = tokio::sync::Semaphore::new(0);
    closed.close();
    closed
        .acquire()
        .await
        .expect_err("a closed semaphore refuses every acquire")
}

/// CPU time the calling thread has used so far (`CLOCK_THREAD_CPUTIME_ID`),
/// or `None` where the clock is not available.
#[cfg(unix)]
pub fn thread_cpu_time() -> Option<Duration> {
    let mut ts = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    // SAFETY: `clock_gettime` writes one `timespec` through a valid pointer.
    let rc = unsafe { libc::clock_gettime(libc::CLOCK_THREAD_CPUTIME_ID, &mut ts) };
    if rc != 0 {
        return None;
    }
    Some(Duration::new(
        u64::try_from(ts.tv_sec).ok()?,
        u32::try_from(ts.tv_nsec).ok()?,
    ))
}

/// CPU time the calling thread has used so far: not available on this
/// target (no `CLOCK_THREAD_CPUTIME_ID`), so statements report no CPU figure.
#[cfg(not(unix))]
pub fn thread_cpu_time() -> Option<Duration> {
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn waits_add_up_in_scope_and_follow_carried_work() {
        let waits = StatementWaits::new();
        record(WaitKind::Workspace, Duration::from_millis(5));
        assert_eq!(waits.snapshot(), StatementWaitsSnapshot::default());
        with_statement_waits(Arc::clone(&waits), async {
            record(WaitKind::Workspace, Duration::from_millis(2));
            record(WaitKind::StorePermit, Duration::from_micros(300));
            let carried = current();
            tokio::spawn(scoped(carried, async {
                record(WaitKind::ObjectSmallGate, Duration::from_micros(40));
            }))
            .await
            .unwrap();
            // Not carried: a plain spawned task has no account.
            tokio::spawn(async { record(WaitKind::ObjectRangeGate, Duration::from_secs(1)) })
                .await
                .unwrap();
        })
        .await;
        let snap = waits.snapshot();
        assert_eq!(snap.micros(WaitKind::Workspace), 2_000);
        assert_eq!(snap.micros(WaitKind::StorePermit), 300);
        assert_eq!(snap.micros(WaitKind::ObjectSmallGate), 40);
        assert_eq!(snap.micros(WaitKind::ObjectRangeGate), 0);
        assert_eq!(snap.waits(WaitKind::Workspace), 1);
        assert_eq!(snap.object_gate_micros(), 40);
    }

    #[tokio::test]
    async fn a_gate_records_only_a_real_wait() {
        let gate = Arc::new(tokio::sync::Semaphore::new(1));
        let waits = StatementWaits::new();
        let before = object_gate_wait_seconds()[1].1.count;
        with_statement_waits(Arc::clone(&waits), async {
            drop(
                acquire_gate(&gate, WaitKind::ObjectSmallGate)
                    .await
                    .unwrap(),
            );
            let held = acquire_gate_owned(Arc::clone(&gate), WaitKind::ObjectSmallGate)
                .await
                .unwrap();
            assert_eq!(waits.snapshot().waits(WaitKind::ObjectSmallGate), 0);
            let release = tokio::spawn(async move {
                tokio::time::sleep(Duration::from_millis(20)).await;
                drop(held);
            });
            let _second = acquire_gate(&gate, WaitKind::ObjectSmallGate)
                .await
                .unwrap();
            release.await.unwrap();
        })
        .await;
        let snap = waits.snapshot();
        assert_eq!(snap.waits(WaitKind::ObjectSmallGate), 1);
        assert!(snap.micros(WaitKind::ObjectSmallGate) >= 10_000, "{snap:?}");
        assert!(object_gate_wait_seconds()[1].1.count > before);
        let closed = Arc::new(tokio::sync::Semaphore::new(0));
        closed.close();
        assert!(acquire_gate_owned(closed, WaitKind::ObjectRangeGate)
            .await
            .is_err());
    }

    #[test]
    fn statements_are_observed_in_every_wait_histogram() {
        let before = statement_wait_seconds();
        let cpu_before = statement_cpu_seconds().count;
        let mut snap = StatementWaitsSnapshot::default();
        snap.micros[WaitKind::StorePermit as usize] = 1_500;
        observe_statement(Some(Duration::from_millis(3)), &snap);
        observe_statement(None, &StatementWaitsSnapshot::default());
        let after = statement_wait_seconds();
        for (slot, (name, histogram)) in after.iter().enumerate() {
            assert_eq!(*name, WaitKind::ALL[slot].as_str());
            assert!(histogram.count >= before[slot].1.count + 2);
        }
        assert!(after[1].1.sum_micros >= before[1].1.sum_micros + 1_500);
        assert!(statement_cpu_seconds().count > cpu_before);
    }

    #[cfg(unix)]
    #[test]
    fn the_thread_cpu_clock_moves_with_work() {
        let start = thread_cpu_time().expect("CLOCK_THREAD_CPUTIME_ID");
        let mut x = 0u64;
        for i in 0..20_000_000u64 {
            x = x.wrapping_mul(6364136223846793005).wrapping_add(i);
        }
        std::hint::black_box(x);
        assert!(thread_cpu_time().unwrap() > start);
    }
}
