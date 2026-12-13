//! 3.8 (S8): filter membership sets built once per process, off the
//! statement that first needs them.
//!
//! A search filter's exact member set over the flushed corpus
//! ([`super::persisted_filter_membership`]) is read from the filter's column
//! over the whole label the first time a filter value is seen on a node-data
//! lineage. Up to 3.7 every statement read it itself, inside its own
//! deadline: concurrent statements read the same column side by side, and a
//! statement that timed out threw its half-built set away, so after a
//! restart every first filtered search could time out and the next wave paid
//! the same read again.
//!
//! Here the read is a build keyed by `(lineage, filter or partition,
//! watermark)`, single-flight across the process:
//!
//! - the first statement that needs it starts it on a task of its own (its
//!   own cancel flag, a memory account like the carries', and its own time
//!   limit, `NAMIDB_FILTER_MEMBERSHIP_BUILD_TIMEOUT`, default 300 s); every
//!   later statement joins it; each waits only until its own deadline, and a
//!   statement that gives up leaves the build running, so its result is kept
//!   for the next statement;
//! - at most `NAMIDB_FILTER_MEMBERSHIP_BUILDS_MAX` (default 2) builds read at
//!   once; the others wait in a first-in first-out queue instead of reading
//!   side by side. The queue is bounded (`NAMIDB_FILTER_MEMBERSHIP_QUEUE_MAX`,
//!   default 64 filter builds, and
//!   `NAMIDB_FILTER_MEMBERSHIP_QUEUE_MAX_PER_NAMESPACE`, default 16): past
//!   it a statement reads its set itself, as in 3.7. A queued filter build
//!   whose last waiting statement gave up is dropped without reading (one
//!   already reading finishes and is kept), and a build's time limit counts
//!   from when it was queued;
//! - a build tries the property-index seek first, as 3.7 did; when the
//!   seek declines (or is not possible), a filter that is one String/Bool
//!   equality (or IN) on one property reads its column as a *partition* of
//!   that property: one pass keeps the ids of every value (up to
//!   `NAMIDB_FILTER_PARTITION_MAX_VALUES`, default 1024, within
//!   `NAMIDB_FILTER_CACHE_MAX_BYTES`), so the 64 values of a tenant column
//!   cost one read, not 64. The partition is a build of its own and outlives
//!   the filter build that started it. Where the column read only
//!   speculates next to the seek (a small label), it stays the plain 3.7
//!   read, which a serving seek drops;
//! - a kept set whose carry to a newer corpus runs too long
//!   (`Kept::Deferred`) waits for the carry or a build of the new corpus,
//!   whichever answers first, instead of reading the column inside the
//!   statement;
//! - a namespace's builds stop when it closes; a failed build backs off like
//!   a failed carry, and its waiters answer the 3.7 way (their own read).
//!
//! At open the warm-up queues one partition build for every native filter
//! property of every vector index ([`warm_filter_partitions`],
//! `NAMIDB_WARM_FILTER_SETS`, labels of at most
//! `NAMIDB_WARM_FILTER_SETS_MAX_ROWS` rows).
//!
//! Every set answers exactly what the 3.7 read answered: a partition holds,
//! per value, the ids whose newest flushed version carries the label and has
//! exactly that String/Bool value, which is what `alias.property = value`
//! admits (Cypher equality of a String or Bool with any other type is never
//! true). Nothing here changes the storage format; the sets live only in
//! process memory.

use std::collections::{BTreeSet, HashMap};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::Relaxed, Ordering::SeqCst};
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

use futures::future::BoxFuture;
use futures::FutureExt;
use namidb_core::id::NodeId;
use namidb_core::value::Value as CoreValue;
use namidb_storage::{NodeDataLineage, NodeSstSpan, Snapshot};

use super::{
    carry_backoff, compute_filter_membership, filter_cache_max_bytes, filter_membership_max_ids,
    natural_vector_prefilter, persisted_membership_get, persisted_membership_put,
    seek_or_column_membership_with, ExecError, FilterMembership, PersistedMembership,
    PersistedMembershipKey, MEMBERSHIP_RECOMPUTED,
};
use crate::exec::expr::Params;
use crate::parser::{Expression, ExpressionKind};

fn env_on(name: &str) -> bool {
    !matches!(
        std::env::var(name)
            .map(|value| value.trim().to_ascii_lowercase())
            .as_deref(),
        Ok("0" | "false" | "off" | "no")
    )
}

fn env_usize(name: &str, default: usize) -> usize {
    std::env::var(name)
        .ok()
        .and_then(|value| value.trim().parse().ok())
        .unwrap_or(default)
}

/// `NAMIDB_FILTER_MEMBERSHIP_BACKGROUND=0` restores 3.7: every statement
/// reads a set it does not find kept itself, inside its own deadline.
fn background_builds_enabled() -> bool {
    if let Some(on) = test_override(&BACKGROUND_TEST) {
        return on;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| env_on("NAMIDB_FILTER_MEMBERSHIP_BACKGROUND"))
}

/// Builds reading at once (`NAMIDB_FILTER_MEMBERSHIP_BUILDS_MAX`, default 2,
/// at least 1); the others queue.
fn builds_max() -> usize {
    static MAX: OnceLock<usize> = OnceLock::new();
    *MAX.get_or_init(|| env_usize("NAMIDB_FILTER_MEMBERSHIP_BUILDS_MAX", 2).max(1))
}

fn build_slots() -> &'static tokio::sync::Semaphore {
    static SLOTS: OnceLock<tokio::sync::Semaphore> = OnceLock::new();
    SLOTS.get_or_init(|| tokio::sync::Semaphore::new(builds_max()))
}

/// Filter builds that may wait for a read slot at once, process-wide
/// (`NAMIDB_FILTER_MEMBERSHIP_QUEUE_MAX`, default 64, at least 1). A
/// statement whose filter would queue past it (or past the per-namespace
/// cap) reads its set itself inside its deadline, as in 3.7.
fn queue_max() -> usize {
    if let Some(max) = test_override_usize(&QUEUE_MAX_TEST) {
        return max.max(1);
    }
    static MAX: OnceLock<usize> = OnceLock::new();
    *MAX.get_or_init(|| env_usize("NAMIDB_FILTER_MEMBERSHIP_QUEUE_MAX", 64).max(1))
}

/// Filter builds of one namespace that may wait for a read slot at once
/// (`NAMIDB_FILTER_MEMBERSHIP_QUEUE_MAX_PER_NAMESPACE`, default 16, at least
/// 1), so one tenant's stream of new filters cannot fill the process queue.
fn queue_max_per_namespace() -> usize {
    if let Some(max) = test_override_usize(&QUEUE_MAX_PER_NAMESPACE_TEST) {
        return max.max(1);
    }
    static MAX: OnceLock<usize> = OnceLock::new();
    *MAX.get_or_init(|| env_usize("NAMIDB_FILTER_MEMBERSHIP_QUEUE_MAX_PER_NAMESPACE", 16).max(1))
}

/// Partition builds read in slots of their own (as many): a filter build
/// waits on the partition of its property while it holds its slot, so a
/// shared pool could fill with filter builds waiting on partitions that
/// never get one.
fn partition_slots() -> &'static tokio::sync::Semaphore {
    static SLOTS: OnceLock<tokio::sync::Semaphore> = OnceLock::new();
    SLOTS.get_or_init(|| tokio::sync::Semaphore::new(builds_max()))
}

/// A build's own time limit (`NAMIDB_FILTER_MEMBERSHIP_BUILD_TIMEOUT`, in
/// seconds, `s` suffix allowed, default 300).
fn build_timeout() -> Duration {
    static TIMEOUT: OnceLock<Duration> = OnceLock::new();
    *TIMEOUT.get_or_init(|| {
        std::env::var("NAMIDB_FILTER_MEMBERSHIP_BUILD_TIMEOUT")
            .ok()
            .and_then(|value| value.trim().trim_end_matches('s').parse::<u64>().ok())
            .filter(|seconds| *seconds > 0)
            .map_or(Duration::from_secs(300), Duration::from_secs)
    })
}

/// Most distinct values a partition keeps
/// (`NAMIDB_FILTER_PARTITION_MAX_VALUES`, default 1024; `0` turns
/// partitions off).
fn partition_max_values() -> usize {
    if let Some(max) = test_override_usize(&PARTITION_MAX_VALUES_TEST) {
        return max;
    }
    static MAX: OnceLock<usize> = OnceLock::new();
    *MAX.get_or_init(|| env_usize("NAMIDB_FILTER_PARTITION_MAX_VALUES", 1024))
}

/// `NAMIDB_WARM_FILTER_SETS=0` keeps the open-time warm-up from building
/// the partitions of vector-index filter properties.
fn warm_filter_sets_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| env_on("NAMIDB_WARM_FILTER_SETS"))
}

/// Largest label the open-time warm-up partitions
/// (`NAMIDB_WARM_FILTER_SETS_MAX_ROWS`, default 2,000,000).
fn warm_filter_sets_max_rows() -> u64 {
    static MAX: OnceLock<u64> = OnceLock::new();
    *MAX.get_or_init(|| env_usize("NAMIDB_WARM_FILTER_SETS_MAX_ROWS", 2_000_000) as u64)
}

// Test overrides: `u8::MAX` / `usize::MAX` = none.
static BACKGROUND_TEST: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(u8::MAX);
static PARTITION_MAX_VALUES_TEST: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(usize::MAX);
static BUILD_TEST_DELAY_MS: AtomicU64 = AtomicU64::new(0);
static QUEUE_MAX_TEST: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(usize::MAX);
static QUEUE_MAX_PER_NAMESPACE_TEST: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(usize::MAX);

fn test_override(cell: &std::sync::atomic::AtomicU8) -> Option<bool> {
    match cell.load(Relaxed) {
        u8::MAX => None,
        value => Some(value != 0),
    }
}

fn test_override_usize(cell: &std::sync::atomic::AtomicUsize) -> Option<usize> {
    match cell.load(Relaxed) {
        usize::MAX => None,
        value => Some(value),
    }
}

/// Test hook: background builds on or off and the partition value cap
/// (`None` restores the configuration), and a delay injected at the start of
/// every partition build. Process-wide; tests that use it must not run concurrently.
#[doc(hidden)]
pub fn set_filter_membership_builds_for_tests(
    background: Option<bool>,
    partition_max_values: Option<usize>,
    delay_ms: u64,
) {
    BACKGROUND_TEST.store(background.map_or(u8::MAX, u8::from), Relaxed);
    PARTITION_MAX_VALUES_TEST.store(partition_max_values.unwrap_or(usize::MAX), Relaxed);
    BUILD_TEST_DELAY_MS.store(delay_ms, Relaxed);
}

/// Test hook: the process-wide and per-namespace caps on queued filter
/// builds (`None` restores the configuration). Process-wide.
#[doc(hidden)]
pub fn set_filter_membership_queue_for_tests(process: Option<usize>, per_namespace: Option<usize>) {
    QUEUE_MAX_TEST.store(process.unwrap_or(usize::MAX), Relaxed);
    QUEUE_MAX_PER_NAMESPACE_TEST.store(per_namespace.unwrap_or(usize::MAX), Relaxed);
}

static BUILDS_STARTED: AtomicU64 = AtomicU64::new(0);
static BUILDS_JOINED: AtomicU64 = AtomicU64::new(0);
static BUILDS_COMPLETED: AtomicU64 = AtomicU64::new(0);
static BUILDS_FAILED: AtomicU64 = AtomicU64::new(0);
static BUILDS_CANCELLED: AtomicU64 = AtomicU64::new(0);
static BUILDS_REFUSED: AtomicU64 = AtomicU64::new(0);
static BUILD_WAITS_TIMED_OUT: AtomicU64 = AtomicU64::new(0);
static BUILDS_QUEUED: AtomicU64 = AtomicU64::new(0);
static BUILDS_READING: AtomicU64 = AtomicU64::new(0);
static PARTITIONS_BUILT: AtomicU64 = AtomicU64::new(0);
static PARTITIONS_ABANDONED: AtomicU64 = AtomicU64::new(0);
static PARTITION_SETS_SERVED: AtomicU64 = AtomicU64::new(0);
static WARM_BUILT: AtomicU64 = AtomicU64::new(0);
static WARM_SKIPPED: AtomicU64 = AtomicU64::new(0);
static WARM_FAILED: AtomicU64 = AtomicU64::new(0);
static WARM_PENDING: AtomicU64 = AtomicU64::new(0);

/// Background filter-set build totals (process-wide) and what runs now.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct FilterMembershipBuilds {
    /// Builds started (a statement or the warm-up found nothing kept and no
    /// build to join).
    pub started: u64,
    /// Statements that joined a build already running.
    pub joined: u64,
    /// Builds that finished with an answer (a partition that went over its
    /// caps also counts: it answered "abandoned").
    pub completed: u64,
    /// Builds that failed (their waiters read the set themselves; the next
    /// build backs off).
    pub failed: u64,
    /// Builds stopped before they finished: their namespace closed, or,
    /// still queued, every statement waiting on them gave up or their time
    /// limit (which counts from when they were queued) passed.
    pub cancelled: u64,
    /// Statements that read the set themselves without a build: backing off
    /// after a failure, the process at its memory ceiling, or the build
    /// queue at its cap.
    pub refused: u64,
    /// Statements whose deadline passed while they waited on a build (the
    /// build went on; its answer is kept).
    pub waits_timed_out: u64,
    /// Partitions built (one column pass answering every value).
    pub partitions_built: u64,
    /// Partitions given up (more values or bytes than their caps).
    pub partitions_abandoned: u64,
    /// Filter sets answered from a partition.
    pub partition_sets_served: u64,
    /// Open-time partition builds: built, skipped (label too large, no
    /// lineage) and failed.
    pub warm_built: u64,
    pub warm_skipped: u64,
    pub warm_failed: u64,
    /// Builds waiting for a read slot now.
    pub queued_now: u64,
    /// Builds reading now.
    pub reading_now: u64,
    /// Open-time partition builds not finished yet.
    pub warm_pending_now: u64,
}

/// Background filter-set builds: process totals and current state (for the
/// metrics and the readiness report).
pub fn filter_membership_builds() -> FilterMembershipBuilds {
    FilterMembershipBuilds {
        started: BUILDS_STARTED.load(Relaxed),
        joined: BUILDS_JOINED.load(Relaxed),
        completed: BUILDS_COMPLETED.load(Relaxed),
        failed: BUILDS_FAILED.load(Relaxed),
        cancelled: BUILDS_CANCELLED.load(Relaxed),
        refused: BUILDS_REFUSED.load(Relaxed),
        waits_timed_out: BUILD_WAITS_TIMED_OUT.load(Relaxed),
        partitions_built: PARTITIONS_BUILT.load(Relaxed),
        partitions_abandoned: PARTITIONS_ABANDONED.load(Relaxed),
        partition_sets_served: PARTITION_SETS_SERVED.load(Relaxed),
        warm_built: WARM_BUILT.load(Relaxed),
        warm_skipped: WARM_SKIPPED.load(Relaxed),
        warm_failed: WARM_FAILED.load(Relaxed),
        queued_now: BUILDS_QUEUED.load(Relaxed),
        reading_now: BUILDS_READING.load(Relaxed),
        warm_pending_now: WARM_PENDING.load(Relaxed),
    }
}

/// What a build reads: one resolved filter, or every value of one property.
#[derive(Debug, Clone, PartialEq, Eq)]
enum Scope {
    Filter(String),
    Partition { label: String, property: String },
}

#[derive(Clone)]
enum BuildOutcome {
    /// A filter's set (`None`: it admits more than a set keeps).
    Set(Option<Arc<FilterMembership>>),
    /// A partition (`None`: abandoned at its caps).
    Partition(Option<Arc<FilterPartition>>),
    Failed,
}

/// What a build's task and the statements waiting on it share.
struct BuildShared {
    /// The build's own cancel flag (its task-local cancel).
    cancel: Arc<AtomicBool>,
    /// Statements (or the warm-up) waiting on it now.
    waiters: AtomicUsize,
    /// Set once it holds a read slot: from then on it finishes (its answer
    /// is kept for the next statement) even if nobody waits any more.
    reading: AtomicBool,
    /// A partition: never dropped for lack of waiters (it outlives the
    /// filter build or warm-up that started it, and partitions are bounded
    /// by the schema's properties).
    owned: bool,
}

/// One waiter's hold on a build: when the last one goes while the build is
/// still queued, the build is dropped without reading.
struct WaiterGuard(Arc<BuildShared>);

impl WaiterGuard {
    /// Called with the registry lock held, so a joiner never picks up a
    /// build its last waiter is dropping.
    fn new(shared: &Arc<BuildShared>) -> Self {
        shared.waiters.fetch_add(1, SeqCst);
        Self(Arc::clone(shared))
    }
}

impl Drop for WaiterGuard {
    fn drop(&mut self) {
        let _registry = registry()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        // SeqCst against the task's `reading` store and `cancel` load: either
        // this sees it reading, or the task sees the cancel before it reads.
        if self.0.waiters.fetch_sub(1, SeqCst) == 1 && !self.0.owned && !self.0.reading.load(SeqCst)
        {
            self.0.cancel.store(true, SeqCst);
        }
    }
}

/// A waiter's view of a build: its answer, and its hold on it.
struct Done {
    answer: tokio::sync::watch::Receiver<Option<BuildOutcome>>,
    _waiter: WaiterGuard,
}

struct Running {
    lineage: NodeDataLineage,
    scope: Scope,
    watermark: u64,
    id: u64,
    done: tokio::sync::watch::Receiver<Option<BuildOutcome>>,
    shared: Arc<BuildShared>,
}

impl Running {
    /// Still waiting for a read slot (and not dropped).
    fn queued(&self) -> bool {
        !self.shared.reading.load(SeqCst) && !self.shared.cancel.load(SeqCst)
    }
}

struct Backoff {
    lineage: NodeDataLineage,
    scope: Scope,
    failures: u32,
    retry_at: Instant,
}

#[derive(Default)]
struct Registry {
    running: Vec<Running>,
    backoff: Vec<Backoff>,
}

fn registry() -> &'static std::sync::Mutex<Registry> {
    static REGISTRY: OnceLock<std::sync::Mutex<Registry>> = OnceLock::new();
    REGISTRY.get_or_init(Default::default)
}

static BUILD_IDS: AtomicU64 = AtomicU64::new(0);

enum Join {
    /// Wait on this build (of the corpus at `watermark`).
    Wait { done: Done, watermark: u64 },
    /// No build: the caller reads the set itself.
    Refused,
}

/// The running build of `scope` for the corpus at `watermark` (or, with
/// `allow_older`, the newest one for an older corpus), joined.
fn join_running(
    registry: &Registry,
    lineage: &NodeDataLineage,
    scope: &Scope,
    watermark: u64,
    allow_older: bool,
) -> Option<Join> {
    let running = registry
        .running
        .iter()
        .filter(|running| {
            running.lineage == *lineage
                && running.scope == *scope
                && !running.shared.cancel.load(SeqCst)
                && (running.watermark == watermark
                    || (allow_older && running.watermark < watermark))
        })
        .max_by_key(|running| running.watermark)?;
    BUILDS_JOINED.fetch_add(1, Relaxed);
    Some(Join::Wait {
        done: Done {
            answer: running.done.clone(),
            _waiter: WaiterGuard::new(&running.shared),
        },
        watermark: running.watermark,
    })
}

/// [`join_running`] without starting anything.
fn join_only(
    lineage: &NodeDataLineage,
    scope: &Scope,
    watermark: u64,
    allow_older: bool,
) -> Option<Join> {
    let guard = registry()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    join_running(&guard, lineage, scope, watermark, allow_older)
}

/// Join the build of `scope` for the corpus at `watermark` (or, with
/// `allow_older`, the newest one running for an older corpus: its answer is
/// carried forward like any kept set), or start it with `job`.
fn start_or_join(
    lineage: &NodeDataLineage,
    scope: Scope,
    watermark: u64,
    allow_older: bool,
    job: impl FnOnce() -> BoxFuture<'static, Result<BuildOutcome, ExecError>> + Send + 'static,
) -> Join {
    let account =
        crate::exec::memory::current_query_memory().map(|budget| budget.background_account());
    let mut guard = registry()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some(join) = join_running(&guard, lineage, &scope, watermark, allow_older) {
        return join;
    }
    let now = Instant::now();
    guard.backoff.retain(|entry| entry.retry_at > now);
    let failures = guard
        .backoff
        .iter()
        .find(|entry| entry.lineage == *lineage && entry.scope == scope)
        .map(|entry| entry.failures);
    // A filter build queues only within the caps (a partition is bounded by
    // the schema's properties and is not counted): past them the statement
    // reads its set itself, inside its own deadline, as in 3.7.
    let queue_full = matches!(scope, Scope::Filter(_)) && {
        let queued = guard
            .running
            .iter()
            .filter(|running| matches!(running.scope, Scope::Filter(_)) && running.queued());
        let (mut all, mut ours) = (0usize, 0usize);
        for running in queued {
            all += 1;
            if running.lineage.0 == lineage.0 {
                ours += 1;
            }
        }
        all >= queue_max() || ours >= queue_max_per_namespace()
    };
    if failures.is_some() || queue_full || account.as_ref().is_some_and(|a| a.at_process_ceiling())
    {
        BUILDS_REFUSED.fetch_add(1, Relaxed);
        return Join::Refused;
    }
    let id = BUILD_IDS.fetch_add(1, Relaxed);
    let cancel = Arc::new(AtomicBool::new(false));
    let shared = Arc::new(BuildShared {
        cancel: cancel.clone(),
        waiters: AtomicUsize::new(0),
        reading: AtomicBool::new(false),
        owned: matches!(scope, Scope::Partition { .. }),
    });
    let (sender, answer) = tokio::sync::watch::channel(None);
    let done = Done {
        answer: answer.clone(),
        _waiter: WaiterGuard::new(&shared),
    };
    guard.running.push(Running {
        lineage: lineage.clone(),
        scope: scope.clone(),
        watermark,
        id,
        done: answer,
        shared: shared.clone(),
    });
    drop(guard);
    BUILDS_STARTED.fetch_add(1, Relaxed);
    let task_lineage = lineage.clone();
    let (slots, delayed) = match &scope {
        Scope::Partition { .. } => (partition_slots(), true),
        Scope::Filter(_) => (build_slots(), false),
    };
    // 3.8 (W8, integration): listed in the namespace's `/v0/health` while it
    // is queued or reading. It does not hold readiness: the open-time
    // partition warm-up starts after the metadata warm-up, and readiness,
    // once reached, is never taken back.
    let listed = namidb_storage::warm_status::begin_shared_build(
        task_lineage.0.as_ref(),
        "filter_sets",
        false,
    );
    // The build's time limit counts from now: time spent queued is part of
    // it, so nothing waits for a slot without bound.
    let deadline = Instant::now() + build_timeout();
    tokio::spawn(async move {
        let _listed = listed;
        // Queue for a read slot, first in first out (one acquire, kept
        // across the polls of the cancel flag). A namespace that closes
        // meanwhile, the last waiter leaving, or the time limit passing
        // drops the queued build without reading.
        BUILDS_QUEUED.fetch_add(1, Relaxed);
        let acquire = slots.acquire();
        tokio::pin!(acquire);
        let permit = loop {
            if cancel.load(SeqCst) {
                break None;
            }
            if Instant::now() >= deadline {
                cancel.store(true, SeqCst);
                break None;
            }
            tokio::select! {
                permit = &mut acquire => break permit.ok(),
                () = tokio::time::sleep(Duration::from_millis(50)) => {}
            }
        };
        BUILDS_QUEUED.fetch_sub(1, Relaxed);
        let permit = permit.filter(|_| {
            // Reading from here on, unless the last waiter left first.
            shared.reading.store(true, SeqCst);
            !cancel.load(SeqCst)
        });
        let outcome = match permit {
            None => Err(ExecError::Cancelled),
            Some(permit) => {
                BUILDS_READING.fetch_add(1, Relaxed);
                // Its own cancel flag, deadline and memory account: no
                // statement's deadline, cancel or disconnect reaches it
                // (task-locals do not cross `spawn`), and the account's
                // reservation returns when it ends, however it ends.
                let run = namidb_storage::cancel::with_cancel_flag(
                    cancel.clone(),
                    namidb_storage::cancel::with_deadline(
                        Some(deadline),
                        crate::exec::memory::with_query_memory(account, async move {
                            if delayed {
                                test_delay().await?;
                            }
                            job().await
                        }),
                    ),
                );
                let outcome = std::panic::AssertUnwindSafe(run)
                    .catch_unwind()
                    .await
                    .unwrap_or_else(|_| {
                        Err(ExecError::Runtime(
                            "filter membership build panicked".into(),
                        ))
                    });
                BUILDS_READING.fetch_sub(1, Relaxed);
                drop(permit);
                outcome
            }
        };
        let mut registry = registry()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        registry.running.retain(|running| running.id != id);
        let outcome = match outcome {
            Ok(outcome) => {
                BUILDS_COMPLETED.fetch_add(1, Relaxed);
                outcome
            }
            Err(_) if cancel.load(SeqCst) => {
                BUILDS_CANCELLED.fetch_add(1, Relaxed);
                BuildOutcome::Failed
            }
            Err(error) => {
                BUILDS_FAILED.fetch_add(1, Relaxed);
                let failures = registry
                    .backoff
                    .iter()
                    .find(|entry| entry.lineage == task_lineage && entry.scope == scope)
                    .map_or(0, |entry| entry.failures)
                    .saturating_add(1);
                registry
                    .backoff
                    .retain(|entry| !(entry.lineage == task_lineage && entry.scope == scope));
                tracing::warn!(
                    %error,
                    failures,
                    "filter membership build failed; statements read the set themselves until \
                     the back-off ends"
                );
                registry.backoff.push(Backoff {
                    lineage: task_lineage,
                    scope,
                    failures,
                    retry_at: Instant::now() + carry_backoff(failures),
                });
                BuildOutcome::Failed
            }
        };
        drop(registry);
        let _ = sender.send(Some(outcome));
    });
    Join::Wait { done, watermark }
}

async fn test_delay() -> Result<(), ExecError> {
    let delay = BUILD_TEST_DELAY_MS.load(Relaxed);
    let until = Instant::now() + Duration::from_millis(delay);
    while Instant::now() < until {
        crate::exec::limits::check_deadline()?;
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    Ok(())
}

/// Wait for a build's answer until the statement's own deadline (or its
/// cancel). `shortcut` is asked between polls and may answer first (a carry
/// that settled). A statement that gives up leaves the build running.
async fn await_build(
    done: Done,
    mut shortcut: impl FnMut() -> Option<Option<Arc<FilterMembership>>>,
) -> Result<Result<BuildOutcome, Option<Arc<FilterMembership>>>, ExecError> {
    // The hold on the build lives as long as this wait (dropped on every
    // return, and when the statement's future is dropped).
    let Done {
        answer: mut done,
        _waiter: _hold,
    } = done;
    let waiting_since = Instant::now();
    loop {
        if let Some(outcome) = done.borrow_and_update().clone() {
            return Ok(Ok(outcome));
        }
        if let Some(answer) = shortcut() {
            return Ok(Err(answer));
        }
        tokio::select! {
            changed = done.changed() => {
                if changed.is_err() && done.borrow().is_none() {
                    // The task ended without an answer (aborted at runtime
                    // shutdown): read the set the 3.7 way.
                    return Ok(Ok(BuildOutcome::Failed));
                }
            }
            () = tokio::time::sleep(Duration::from_millis(20)) => {}
        }
        if let Err(error) = crate::exec::limits::check_deadline() {
            // The statement's deadline (or cancel) ends its wait, not the
            // build: what the build finds is kept for the next statement.
            // 3.8 (W6/W8, integration): a deadline that passes while the
            // shared build is still queued or reading is answered as a
            // retryable 503 `warming`, not as the statement's own 504.
            BUILD_WAITS_TIMED_OUT.fetch_add(1, Relaxed);
            if matches!(error, ExecError::Timeout) {
                namidb_storage::op_timing::note_stop(
                    namidb_storage::op_timing::StopKind::Warming,
                    "filter_sets",
                    waiting_since.elapsed(),
                );
            }
            return Err(error);
        }
    }
}

/// What [`kept_set`] found.
pub(super) enum Built {
    /// The set over the reader's own corpus.
    Set(Option<Arc<FilterMembership>>),
    /// A set over an older corpus is kept now: carry it forward.
    KeptOlder,
    /// No build answered: the caller reads the set itself (3.7).
    Foreground,
}

/// The flushed corpus's set of `filter` when nothing is kept for it (see
/// the module docs): from a kept partition of its property (or one being
/// built) when it is one String/Bool equality group, else from a build of the
/// whole filter, shared by every statement that needs it and run off the
/// statement. That build tries the property index first, as 3.7 did; its
/// column read, for a partitionable filter, is the partition of the property.
#[allow(clippy::too_many_arguments)]
pub(super) async fn kept_set(
    snapshot: &Snapshot<'_>,
    lineage: &NodeDataLineage,
    cache_key: &PersistedMembershipKey,
    watermark: u64,
    ssts: &[NodeSstSpan],
    label: &str,
    alias: &str,
    properties: &BTreeSet<String>,
    filter: &Expression,
    params: &Params,
    allow_older: bool,
) -> Result<Built, ExecError> {
    if !background_builds_enabled() {
        return Ok(Built::Foreground);
    }
    let spec =
        partition_spec(filter, alias, params, properties).filter(|_| partition_max_values() > 0);
    if let Some((property, values)) = &spec {
        let mut partition = partition_get(lineage, label, property, watermark)
            .filter(|partition| allow_older || partition.watermark == watermark);
        if partition.is_none() {
            let scope = Scope::Partition {
                label: label.to_string(),
                property: property.clone(),
            };
            if let Some(Join::Wait { done, .. }) =
                join_only(lineage, &scope, watermark, allow_older)
            {
                if let Ok(BuildOutcome::Partition(built)) = await_build(done, || None).await? {
                    partition = built;
                }
            }
        }
        if let Some(partition) = partition {
            let membership = partition.membership(values);
            let own = partition.watermark == watermark;
            persisted_membership_put(
                cache_key.clone(),
                Arc::new(PersistedMembership {
                    membership: membership.clone(),
                    watermark: partition.watermark,
                    ssts: if own {
                        ssts.to_vec()
                    } else {
                        partition.ssts.clone()
                    },
                }),
            );
            PARTITION_SETS_SERVED.fetch_add(1, Relaxed);
            return Ok(if own {
                Built::Set(membership)
            } else {
                Built::KeptOlder
            });
        }
    }
    let join = start_or_join(
        lineage,
        Scope::Filter(cache_key.1.clone()),
        watermark,
        allow_older,
        filter_job(
            snapshot, cache_key, watermark, ssts, label, alias, properties, filter, params, spec,
        ),
    );
    match join {
        Join::Wait {
            done,
            watermark: built_for,
        } => Ok(match await_build(done, || None).await? {
            Ok(BuildOutcome::Set(membership)) if built_for == watermark => Built::Set(membership),
            Ok(BuildOutcome::Set(_)) => Built::KeptOlder,
            _ => Built::Foreground,
        }),
        Join::Refused => Ok(Built::Foreground),
    }
}

/// The flushed corpus's set of `filter` while its kept set's carry runs
/// past the carry wait (`Kept::Deferred`): the carry (`carry`, when one is
/// in flight) or a build of the new corpus, whichever answers first. `None`:
/// neither can answer (backing off, memory ceiling); read it yourself.
#[allow(clippy::too_many_arguments)]
pub(super) async fn deferred_set(
    snapshot: &Snapshot<'_>,
    lineage: &NodeDataLineage,
    key: &str,
    label: &str,
    alias: &str,
    properties: &BTreeSet<String>,
    filter: &Expression,
    params: &Params,
    carry: Option<tokio::sync::watch::Receiver<bool>>,
) -> Result<Option<Option<Arc<FilterMembership>>>, ExecError> {
    if !background_builds_enabled() {
        return Ok(None);
    }
    let mut ssts = snapshot.persisted_node_ssts();
    ssts.sort_unstable_by_key(|span| span.id);
    let watermark = ssts.iter().map(|span| span.max_lsn).max().unwrap_or(0);
    let cache_key: PersistedMembershipKey = (lineage.clone(), key.to_string());
    let join = start_or_join(
        lineage,
        Scope::Filter(key.to_string()),
        watermark,
        false,
        filter_job(
            snapshot,
            &cache_key,
            watermark,
            &ssts,
            label,
            alias,
            properties,
            filter,
            params,
            partition_spec(filter, alias, params, properties)
                .filter(|_| partition_max_values() > 0),
        ),
    );
    let Join::Wait { done, .. } = join else {
        return Ok(None);
    };
    let mut carry = carry;
    let answer = await_build(done, || {
        let settled = carry.as_ref().is_some_and(|carry| *carry.borrow());
        if !settled {
            return None;
        }
        carry = None;
        persisted_membership_get(&cache_key, watermark)
            .filter(|kept| kept.watermark == watermark)
            .map(|kept| kept.membership.clone())
    })
    .await?;
    Ok(match answer {
        Ok(BuildOutcome::Set(membership)) => Some(membership),
        Ok(_) => None,
        Err(carried) => Some(carried),
    })
}

/// The job that builds one filter's set over the flushed corpus (the 3.7
/// statement-side read: through a property index when one serves it, else
/// from the filter's columns) and keeps it. With `spec` (a partitionable
/// filter), a partition of the property that is kept by the time the job
/// runs answers at once, and the column read is the partition's build (or
/// joins it), so the next value of the property reads nothing.
#[allow(clippy::too_many_arguments)]
fn filter_job(
    snapshot: &Snapshot<'_>,
    cache_key: &PersistedMembershipKey,
    watermark: u64,
    ssts: &[NodeSstSpan],
    label: &str,
    alias: &str,
    properties: &BTreeSet<String>,
    filter: &Expression,
    params: &Params,
    spec: Option<(String, Vec<CoreValue>)>,
) -> impl FnOnce() -> BoxFuture<'static, Result<BuildOutcome, ExecError>> + Send + 'static {
    let persisted = snapshot.persisted_only();
    let cache_key = cache_key.clone();
    let ssts = ssts.to_vec();
    let (label, alias) = (label.to_string(), alias.to_string());
    let properties = properties.clone();
    let (filter, params) = (filter.clone(), params.clone());
    move || {
        async move {
            let lineage = cache_key.0.clone();
            let kept_now = spec.as_ref().and_then(|(property, values)| {
                partition_get(&lineage, &label, property, watermark)
                    .filter(|partition| partition.watermark == watermark)
                    .map(|partition| partition.membership(values))
            });
            let membership = match kept_now {
                Some(membership) => {
                    PARTITION_SETS_SERVED.fetch_add(1, Relaxed);
                    membership
                }
                None => {
                    // A partition is built only where the seek runs first
                    // and declines: where the column read only speculates
                    // next to the seek (a small label), a seek that serves
                    // drops it, as in 3.7, and nothing more is read.
                    let partitioned = std::sync::atomic::AtomicBool::new(false);
                    let column = |speculative: bool| {
                        let spec = spec.as_ref().filter(|_| !speculative);
                        partitioned.store(spec.is_some(), Relaxed);
                        let (persisted, lineage, ssts) = (&persisted, &lineage, &ssts);
                        let (label, alias) = (&label, &alias);
                        let (properties, filter, params) = (&properties, &filter, &params);
                        Box::pin(async move {
                            match spec {
                                Some((property, values)) => {
                                    partition_column(
                                        persisted, lineage, label, alias, properties, filter,
                                        params, property, values, watermark, ssts,
                                    )
                                    .await
                                }
                                None => {
                                    compute_filter_membership(
                                        persisted, label, alias, properties, filter, params,
                                    )
                                    .await
                                }
                            }
                        })
                    };
                    let resolved = seek_or_column_membership_with(
                        &persisted,
                        &label,
                        &alias,
                        &properties,
                        &filter,
                        &params,
                        column,
                    )
                    .await?;
                    // A partition's read is counted where it is built.
                    if resolved.1 && !partitioned.load(Relaxed) {
                        MEMBERSHIP_RECOMPUTED.fetch_add(1, Relaxed);
                    }
                    resolved.0
                }
            };
            persisted_membership_put(
                cache_key,
                Arc::new(PersistedMembership {
                    membership: membership.clone(),
                    watermark,
                    ssts,
                }),
            );
            Ok(BuildOutcome::Set(membership))
        }
        .boxed()
    }
}

/// The column route of a partitionable filter inside a filter build: the
/// partition of its property over this corpus (kept, being built, or built
/// now on a task of its own, so a seek that serves first does not stop it),
/// or, when the partition goes over its caps, the filter's own column read.
#[allow(clippy::too_many_arguments)]
async fn partition_column(
    persisted: &Snapshot<'_>,
    lineage: &NodeDataLineage,
    label: &str,
    alias: &str,
    properties: &BTreeSet<String>,
    filter: &Expression,
    params: &Params,
    property: &str,
    values: &[CoreValue],
    watermark: u64,
    ssts: &[NodeSstSpan],
) -> Result<Option<Arc<FilterMembership>>, ExecError> {
    let mut partition = partition_get(lineage, label, property, watermark)
        .filter(|partition| partition.watermark == watermark);
    if partition.is_none() {
        let join = start_or_join(
            lineage,
            Scope::Partition {
                label: label.to_string(),
                property: property.to_string(),
            },
            watermark,
            false,
            partition_job(persisted, lineage, label, property, watermark, ssts),
        );
        if let Join::Wait { done, .. } = join {
            if let Ok(BuildOutcome::Partition(built)) = await_build(done, || None).await? {
                partition = built;
            }
        }
    }
    if let Some(partition) = partition {
        PARTITION_SETS_SERVED.fetch_add(1, Relaxed);
        return Ok(partition.membership(values));
    }
    let membership =
        compute_filter_membership(persisted, label, alias, properties, filter, params).await?;
    MEMBERSHIP_RECOMPUTED.fetch_add(1, Relaxed);
    Ok(membership)
}

fn partition_job(
    snapshot: &Snapshot<'_>,
    lineage: &NodeDataLineage,
    label: &str,
    property: &str,
    watermark: u64,
    ssts: &[NodeSstSpan],
) -> impl FnOnce() -> BoxFuture<'static, Result<BuildOutcome, ExecError>> + Send + 'static {
    let persisted = snapshot.persisted_only();
    let key = (lineage.clone(), label.to_string(), property.to_string());
    let ssts = ssts.to_vec();
    move || {
        async move {
            let partition = build_partition(&persisted, &key.1, &key.2, watermark, ssts).await?;
            match &partition {
                Some(partition) => {
                    PARTITIONS_BUILT.fetch_add(1, Relaxed);
                    MEMBERSHIP_RECOMPUTED.fetch_add(1, Relaxed);
                    partition_put(key, partition.clone());
                }
                None => {
                    PARTITIONS_ABANDONED.fetch_add(1, Relaxed);
                }
            }
            Ok(BuildOutcome::Partition(partition))
        }
        .boxed()
    }
}

/// `(property, values)` when `filter` is exactly one String/Bool equality
/// or IN on `alias.property`: then the filter admits a node iff its value is
/// one of `values`, and a partition of the property answers it.
fn partition_spec(
    filter: &Expression,
    alias: &str,
    params: &Params,
    properties: &BTreeSet<String>,
) -> Option<(String, Vec<CoreValue>)> {
    use crate::parser::ast::BinaryOp;
    if properties.len() != 1 {
        return None;
    }
    let single_conjunct = matches!(
        &filter.kind,
        ExpressionKind::Binary {
            op: BinaryOp::Eq,
            ..
        } | ExpressionKind::In { .. }
    );
    if !single_conjunct {
        return None;
    }
    let mut groups = natural_vector_prefilter(filter, alias, params).groups;
    if groups.len() != 1 {
        return None;
    }
    let (property, values) = groups.pop()?;
    (properties.contains(&property)
        && !values.is_empty()
        && values
            .iter()
            .all(|value| matches!(value, CoreValue::Str(_) | CoreValue::Bool(_))))
    .then_some((property, values))
}

/// Every String/Bool value of one property over one flushed corpus, with
/// the ids (sorted) of the label's nodes that hold it.
pub(super) struct FilterPartition {
    strings: HashMap<String, Arc<Vec<NodeId>>>,
    bools: [Arc<Vec<NodeId>>; 2],
    /// Live label nodes the pass visited.
    visited: usize,
    watermark: u64,
    ssts: Vec<NodeSstSpan>,
    bytes: usize,
}

impl FilterPartition {
    fn ids(&self, value: &CoreValue) -> Option<&Arc<Vec<NodeId>>> {
        match value {
            CoreValue::Str(text) => self.strings.get(text.as_str()),
            CoreValue::Bool(flag) => Some(&self.bools[usize::from(*flag)]),
            _ => None,
        }
    }

    /// The set `alias.property IN values` admits (one value: `=`).
    fn membership(&self, values: &[CoreValue]) -> Option<Arc<FilterMembership>> {
        let ids = if let [value] = values {
            self.ids(value).cloned().unwrap_or_default()
        } else {
            let mut ids = values
                .iter()
                .filter_map(|value| self.ids(value))
                .flat_map(|ids| ids.iter().copied())
                .collect::<Vec<_>>();
            ids.sort_unstable();
            ids.dedup();
            Arc::new(ids)
        };
        (ids.len() <= filter_membership_max_ids()).then(|| {
            Arc::new(FilterMembership {
                ids,
                visited: self.visited,
                from_index: false,
            })
        })
    }
}

/// One pass over `property` of every `label` node in the flushed corpus.
/// `None` when it holds more distinct values than
/// [`partition_max_values`] or more ids than the filter cache keeps: it stops
/// as soon as either is passed.
async fn build_partition(
    persisted: &Snapshot<'_>,
    label: &str,
    property: &str,
    watermark: u64,
    ssts: Vec<NodeSstSpan>,
) -> Result<Option<Arc<FilterPartition>>, ExecError> {
    enum Visit {
        Overflow,
        Failed(ExecError),
    }
    impl From<namidb_storage::Error> for Visit {
        fn from(error: namidb_storage::Error) -> Self {
            Visit::Failed(error.into())
        }
    }
    let started = Instant::now();
    let max_values = partition_max_values();
    let budget = filter_cache_max_bytes();
    let projection = vec![property.to_string()];
    let mut strings: HashMap<String, Vec<NodeId>> = HashMap::new();
    let mut bools: [Vec<NodeId>; 2] = [Vec::new(), Vec::new()];
    let mut visited = 0usize;
    let mut bytes = 0usize;
    let id_bytes = std::mem::size_of::<NodeId>();
    let result = persisted
        .visit_label_with_projection::<_, Visit>(label, &projection, |view| {
            crate::exec::limits::check_deadline().map_err(Visit::Failed)?;
            visited += 1;
            match view.properties.get(property) {
                Some(CoreValue::Str(text)) => match strings.get_mut(text.as_str()) {
                    Some(ids) => ids.push(view.id),
                    None => {
                        if strings.len() >= max_values {
                            return Err(Visit::Overflow);
                        }
                        bytes += text.len() + 64;
                        strings.insert(text.clone(), vec![view.id]);
                    }
                },
                Some(CoreValue::Bool(flag)) => bools[usize::from(*flag)].push(view.id),
                _ => return Ok(()),
            }
            bytes += id_bytes;
            if bytes > budget {
                return Err(Visit::Overflow);
            }
            if visited.is_multiple_of(65_536) {
                // What the pass holds so far, against its own account.
                crate::exec::memory::hold_bytes(bytes).map_err(Visit::Failed)?;
            }
            Ok(())
        })
        .await;
    match result {
        Ok(()) => {}
        Err(Visit::Overflow) => {
            tracing::info!(
                label,
                property,
                visited,
                values = strings.len(),
                "filter partition over its caps; each filter value is built on its own"
            );
            return Ok(None);
        }
        Err(Visit::Failed(error)) => return Err(error),
    }
    let sorted = |mut ids: Vec<NodeId>| {
        ids.sort_unstable();
        ids.dedup();
        Arc::new(ids)
    };
    let [no, yes] = bools;
    let partition = FilterPartition {
        strings: strings
            .into_iter()
            .map(|(value, ids)| (value, sorted(ids)))
            .collect(),
        bools: [sorted(no), sorted(yes)],
        visited,
        watermark,
        bytes: bytes + ssts.len() * std::mem::size_of::<NodeSstSpan>() + 256,
        ssts,
    };
    tracing::debug!(
        target: "namidb::search_timing",
        label,
        property,
        visited,
        values = partition.strings.len(),
        bytes = partition.bytes,
        ms = started.elapsed().as_secs_f64() * 1e3,
        "filter partition built"
    );
    Ok(Some(Arc::new(partition)))
}

type PartitionKey = (NodeDataLineage, String, String);

/// Kept partitions: the two newest corpora per key, least recently used
/// first, within `NAMIDB_FILTER_CACHE_MAX_BYTES` (a budget of their own, next
/// to the filter sets').
#[allow(clippy::type_complexity)]
fn partitions() -> &'static std::sync::Mutex<(Vec<(PartitionKey, Arc<FilterPartition>)>, usize)> {
    static CACHE: OnceLock<std::sync::Mutex<(Vec<(PartitionKey, Arc<FilterPartition>)>, usize)>> =
        OnceLock::new();
    CACHE.get_or_init(Default::default)
}

/// The kept partition with the highest watermark at or below `watermark`.
fn partition_get(
    lineage: &NodeDataLineage,
    label: &str,
    property: &str,
    watermark: u64,
) -> Option<Arc<FilterPartition>> {
    let mut guard = partitions()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let (entries, _) = &mut *guard;
    let position = entries
        .iter()
        .enumerate()
        .filter(|(_, ((l, lab, prop), part))| {
            l == lineage && lab == label && prop == property && part.watermark <= watermark
        })
        .max_by_key(|(_, (_, part))| part.watermark)
        .map(|(position, _)| position)?;
    let entry = entries.remove(position);
    let partition = entry.1.clone();
    entries.push(entry);
    Some(partition)
}

fn partition_put(key: PartitionKey, partition: Arc<FilterPartition>) {
    let budget = filter_cache_max_bytes();
    if partition.bytes > budget {
        return;
    }
    let mut guard = partitions()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let (entries, used) = &mut *guard;
    entries.retain(|(cached, part)| {
        let replaced = *cached == key && part.watermark == partition.watermark;
        if replaced {
            *used = used.saturating_sub(part.bytes);
        }
        !replaced
    });
    *used += partition.bytes;
    entries.push((key.clone(), partition));
    let mut watermarks = entries
        .iter()
        .filter(|(cached, _)| *cached == key)
        .map(|(_, part)| part.watermark)
        .collect::<Vec<_>>();
    if watermarks.len() > 2 {
        watermarks.sort_unstable_by(|a, b| b.cmp(a));
        let floor = watermarks[1];
        entries.retain(|(cached, part)| {
            let dropped = *cached == key && part.watermark < floor;
            if dropped {
                *used = used.saturating_sub(part.bytes);
            }
            !dropped
        });
    }
    while *used > budget && !entries.is_empty() {
        let (_, old) = entries.remove(0);
        *used = used.saturating_sub(old.bytes);
    }
}

/// Stop every build of `namespace_prefix` (the namespace closes) and drop
/// its partitions and back-off records. A build only fills a process cache,
/// so stopping it at any point loses nothing durable.
pub(super) fn cancel_namespace(namespace_prefix: &str) {
    let mut registry = registry()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    for running in &registry.running {
        if running.lineage.0.as_ref() == namespace_prefix {
            running.shared.cancel.store(true, SeqCst);
        }
    }
    registry
        .backoff
        .retain(|entry| entry.lineage.0.as_ref() != namespace_prefix);
    drop(registry);
    let mut guard = partitions()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let (entries, used) = &mut *guard;
    entries.retain(|((lineage, _, _), part)| {
        let keep = lineage.0.as_ref() != namespace_prefix;
        if !keep {
            *used = used.saturating_sub(part.bytes);
        }
        keep
    });
}

/// Test hook: whether any build is queued or running.
#[doc(hidden)]
pub fn filter_membership_builds_pending() -> bool {
    !registry()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .running
        .is_empty()
}

/// What [`warm_filter_partitions`] did.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct WarmFilterSets {
    /// Partitions built (or found built by a statement first).
    pub built: usize,
    /// Properties skipped: label over `NAMIDB_WARM_FILTER_SETS_MAX_ROWS`,
    /// partition over its caps.
    pub skipped: usize,
    /// Builds that failed.
    pub failed: usize,
    pub elapsed: Duration,
}

/// Open-time warm-up: build the partition of every native filter property
/// of every vector index (the String/Bool properties the index keeps
/// postings for), one after another, after the metadata warm-up, so the
/// first filtered searches that need a member set find it. Off with
/// `NAMIDB_WARM_FILTER_SETS=0`; a label over
/// `NAMIDB_WARM_FILTER_SETS_MAX_ROWS` rows is skipped. A statement that needs
/// one of these partitions meanwhile joins its build. Each build starts only
/// once no statement runs (or after the warm-up's longest deferral).
pub async fn warm_filter_partitions(snapshot: &Snapshot<'_>) -> WarmFilterSets {
    match filter_partition_warm(snapshot) {
        Some(warm) => warm.run().await,
        None => WarmFilterSets::default(),
    }
}

/// What [`warm_filter_partitions`] reads, prepared from a snapshot so the
/// caller can let the snapshot (and its memtable) go before the builds run:
/// it holds only the flushed corpus. `None` when there is nothing to build
/// (turned off, no vector index with filter properties, or a snapshot that
/// names no node-data lineage).
pub fn filter_partition_warm(snapshot: &Snapshot<'_>) -> Option<FilterPartitionWarm> {
    if !warm_filter_sets_enabled() || !background_builds_enabled() || partition_max_values() == 0 {
        return None;
    }
    // The lineage of the statements' snapshots (the flushed-only snapshot
    // carries no property-index cache, so it names none).
    let lineage = snapshot.node_data_lineage()?;
    let persisted = snapshot.persisted_only();
    let manifest = &persisted.manifest().manifest;
    let wanted = manifest
        .vector_indexes
        .iter()
        .flat_map(|descriptor| {
            namidb_storage::search_lsm::vector_native_filter_properties(manifest, descriptor)
                .into_iter()
                .map(|property| (descriptor.label.clone(), property))
        })
        .collect::<BTreeSet<_>>();
    if wanted.is_empty() {
        return None;
    }
    let mut ssts = persisted.persisted_node_ssts();
    ssts.sort_unstable_by_key(|span| span.id);
    let watermark = ssts.iter().map(|span| span.max_lsn).max().unwrap_or(0);
    Some(FilterPartitionWarm {
        persisted,
        lineage,
        wanted: wanted.into_iter().collect(),
        watermark,
        ssts,
    })
}

/// See [`filter_partition_warm`].
pub struct FilterPartitionWarm {
    persisted: Snapshot<'static>,
    lineage: NodeDataLineage,
    wanted: Vec<(String, String)>,
    watermark: u64,
    ssts: Vec<NodeSstSpan>,
}

impl FilterPartitionWarm {
    /// Build the partitions one after another (see
    /// [`warm_filter_partitions`]).
    pub async fn run(self) -> WarmFilterSets {
        let started = Instant::now();
        let mut summary = WarmFilterSets::default();
        // Every unit added here is taken off again however `run` ends: the
        // registry drops this future when the namespace closes or is
        // evicted mid-warm, and a dropped future runs no code after its
        // `.await`, so the remainder comes off in the guard's `Drop`.
        struct Pending(u64);
        impl Drop for Pending {
            fn drop(&mut self) {
                WARM_PENDING.fetch_sub(self.0, Relaxed);
            }
        }
        WARM_PENDING.fetch_add(self.wanted.len() as u64, Relaxed);
        let mut pending = Pending(self.wanted.len() as u64);
        for (label, property) in &self.wanted {
            let outcome = warm_one(
                &self.persisted,
                &self.lineage,
                label,
                property,
                self.watermark,
                &self.ssts,
            )
            .await;
            pending.0 -= 1;
            WARM_PENDING.fetch_sub(1, Relaxed);
            let counter = match outcome {
                WarmOne::Built => {
                    summary.built += 1;
                    &WARM_BUILT
                }
                WarmOne::Skipped => {
                    summary.skipped += 1;
                    &WARM_SKIPPED
                }
                WarmOne::Failed => {
                    summary.failed += 1;
                    &WARM_FAILED
                }
            };
            counter.fetch_add(1, Relaxed);
        }
        summary.elapsed = started.elapsed();
        tracing::info!(
            built = summary.built,
            skipped = summary.skipped,
            failed = summary.failed,
            elapsed_ms = summary.elapsed.as_millis() as u64,
            "warmed vector-index filter partitions"
        );
        summary
    }
}

enum WarmOne {
    Built,
    Skipped,
    Failed,
}

async fn warm_one(
    persisted: &Snapshot<'static>,
    lineage: &NodeDataLineage,
    label: &str,
    property: &str,
    watermark: u64,
    ssts: &[NodeSstSpan],
) -> WarmOne {
    if persisted
        .manifest_label_population(label)
        .is_none_or(|rows| rows > warm_filter_sets_max_rows())
    {
        return WarmOne::Skipped;
    }
    if partition_get(lineage, label, property, watermark)
        .is_some_and(|partition| partition.watermark == watermark)
    {
        return WarmOne::Built;
    }
    // After the statements running now (bounded by the warm-up's own
    // longest deferral), as the other open-time bulk reads.
    let _ =
        namidb_storage::warm::background_scope(namidb_storage::warm::yield_to_foreground()).await;
    let join = start_or_join(
        lineage,
        Scope::Partition {
            label: label.to_string(),
            property: property.to_string(),
        },
        watermark,
        false,
        partition_job(persisted, lineage, label, property, watermark, ssts),
    );
    let Join::Wait { done, .. } = join else {
        return WarmOne::Failed;
    };
    match await_build(done, || None).await {
        Ok(Ok(BuildOutcome::Partition(Some(_)))) => WarmOne::Built,
        Ok(Ok(BuildOutcome::Partition(None))) => WarmOne::Skipped,
        _ => WarmOne::Failed,
    }
}
