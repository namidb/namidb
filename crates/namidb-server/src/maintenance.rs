//! Shared background-compaction scheduling.
//!
//! Single-tenant and registry namespaces use the same two-phase pass:
//! capture a basis briefly under the writer mutex, prepare every selected
//! bucket off-lock, then re-acquire the mutex only to validate and publish
//! the manifest.
//!
//! [`CompactionScheduler`] is a per-namespace single-flight scheduler. A
//! trigger either starts the sole worker, reserves the sole pending follow-up,
//! or is coalesced into that follow-up. Pending work stores only its trigger:
//! the worker captures a fresh basis when the follow-up actually starts. This
//! both bounds task growth under a flush storm and prevents a stale
//! compaction basis from retaining a large manifest while it waits.

use std::sync::{Arc, Mutex as StdMutex};
use std::time::{Duration, Instant};

use namidb_storage::{CompactionOutcome, JanitorReport, SnapshotCell, SweepOptions, WriterSession};
use tokio::sync::{watch, Mutex, RwLock, RwLockReadGuard, RwLockWriteGuard};
use tokio::task::JoinHandle;
use tracing::{error, info, warn};

use crate::metrics::{
    CompactionPhase, CompactionStatus, CompactionTrigger, Metrics, WriterLockKind,
};
use crate::recovery::{self, WriterHealth};

#[derive(Debug, Default)]
struct SchedulerState {
    worker_active: bool,
    pending: Option<CompactionTrigger>,
    #[cfg(test)]
    workers_started: u64,
    #[cfg(test)]
    passes_started: u64,
}

/// Per-namespace single-flight compaction scheduler.
///
/// At most one worker is alive and at most one follow-up pass is pending.
/// This is deliberately a synchronous state machine: trigger admission never
/// awaits and therefore never creates a FIFO waiter task or retains a
/// compaction basis. The worker takes a fresh basis at the beginning of every
/// pass.
#[derive(Debug, Default)]
pub(crate) struct CompactionScheduler {
    state: StdMutex<SchedulerState>,
    idle: tokio::sync::Notify,
    /// Fair exclusion between immutable compaction output publication and the
    /// orphan janitor. Compaction passes hold a read guard from before their
    /// first input GET through manifest install; a sweep holds the write
    /// guard while it lists and deletes. Tokio's write-preferring FIFO lock
    /// prevents a trigger stream from starving a queued janitor.
    maintenance_gate: RwLock<()>,
    /// Node/edge/search-base prepares of this namespace running now (the
    /// short search-delta passes are not counted). The relief flush skips
    /// this namespace while one runs (see
    /// [`crate::memory::relief_flush_allowed_for`]).
    long_prepares: std::sync::atomic::AtomicUsize,
    /// The full-text re-analysis running for this namespace, if any (see
    /// [`maybe_start_text_reanalysis`]). It runs beside the compaction
    /// worker, not inside it, and outside `maintenance_gate`.
    #[cfg(feature = "text-index")]
    text_reanalysis: StdMutex<Option<TextReanalysisSlot>>,
    /// Search indexes some pass of this namespace is building a base for
    /// (the worker's search pass or the first-build lane's), with the
    /// segment prefix that base replaces. A search pass leaves them alone.
    search_in_flight: StdMutex<SearchKeys>,
    /// 3.8: whether the first-build lane of this namespace is running,
    /// and whether a DDL asked for it again while it ran.
    #[cfg_attr(
        not(any(feature = "vector-index", feature = "text-index")),
        allow(dead_code)
    )]
    first_build_lane: std::sync::atomic::AtomicBool,
    #[cfg_attr(
        not(any(feature = "vector-index", feature = "text-index")),
        allow(dead_code)
    )]
    first_build_again: std::sync::atomic::AtomicBool,
    /// 3.8: when the running pass started (until its
    /// Nodes and edge merges installed), and how long that took in the last
    /// pass that merged any: the `Retry-After` of an L0-stall refusal.
    room_pass_started: StdMutex<Option<Instant>>,
    last_room_pass_ms: std::sync::atomic::AtomicU64,
    /// One off-writer-lock flush build of this namespace at a time, held
    /// from before the flush's cut to its install. The
    /// periodic flush and the flush before a search index DDL would
    /// otherwise both build the same memtable, and only one of the two can
    /// install (flush lineage): the DDL waits for a flush in flight to
    /// install and then flushes what is left.
    flush_build: Arc<tokio::sync::Mutex<()>>,
    /// Periodic sweeps (or window refreshes) of this namespace waiting for
    /// the write side of `maintenance_gate` without queueing on it: the
    /// worker does not start a new pass, nor the next step
    /// of its pass ([`PassGate::PerStep`]), while one waits, so the sweep
    /// comes between two steps; other passes (the first-build
    /// lane, an admin drain) are not held back by the waiting sweep.
    sweeps_waiting: std::sync::atomic::AtomicUsize,
    sweep_wait_changed: tokio::sync::Notify,
    /// Passes holding the read side of `maintenance_gate` now (any kind:
    /// worker, first-build lane, admin drain; see [`PassGuard`]). A loop of
    /// back-to-back passes lets a waiting sweep in between two of its passes
    /// only when no other pass holds the gate.
    passes_holding: std::sync::atomic::AtomicUsize,
    /// Loops of back-to-back passes running now (the first-build lane, an
    /// admin drain; see [`BackToBackLoop`]). A periodic sweep that takes the
    /// gate while one runs gets the busy budget: the loop waits for it
    /// (check pass 2).
    back_to_back_loops: std::sync::atomic::AtomicUsize,
    /// The worker's Nodes merge in flight and the first-build lane's base
    /// installs, see [`MergeActivationHandshake`].
    merge_activation: StdMutex<MergeActivationHandshake>,
    merge_activation_changed: tokio::sync::Notify,
    /// Every compaction step of this namespace from before it takes its
    /// basis to after it installed or discarded its uploads, with that basis
    /// once taken (see [`StepInFlight`]). A periodic sweep that runs beside
    /// steps keeps what they read and write
    /// ([`Self::protect_steps_in_flight`]).
    steps_in_flight: StdMutex<StepsInFlight>,
    /// One sweep or restore point window refresh of this namespace at a
    /// time (periodic, admin, at open). The maintenance gate did this alone
    /// until a periodic sweep could run beside compaction steps without it.
    /// Taken after the gate by a caller that takes both.
    sweep_slot: tokio::sync::Mutex<()>,
    /// Test override: periodic sweeps never run beside steps on this
    /// scheduler ([`sweep_beside_steps_enabled`] decides otherwise).
    #[cfg(test)]
    beside_steps_off: std::sync::atomic::AtomicBool,
}

/// [`CompactionScheduler::steps_in_flight`].
#[derive(Debug, Default)]
struct StepsInFlight {
    next_id: u64,
    /// Start (registration) and basis version, by step id.
    steps: std::collections::BTreeMap<u64, (StartedAt, Option<u64>)>,
}

/// When something that uploads objects a sweep must keep started (a
/// compaction step, a text re-analysis), on both clocks: the monotonic one,
/// which a host wall-clock step does not move, and the wall clock, which
/// object ages on a local-disk store follow (their `last_modified` is the
/// host's time). Its age ([`Self::age`]) is the larger of the two, so a
/// forward wall-clock step, or a suspend, that makes an upload look older
/// makes the step look older too, and a backward step changes nothing.
#[derive(Debug, Clone, Copy)]
struct StartedAt {
    monotonic: Instant,
    wall: chrono::DateTime<chrono::Utc>,
}

impl StartedAt {
    fn now() -> Self {
        Self {
            monotonic: Instant::now(),
            wall: chrono::Utc::now(),
        }
    }

    /// The age to protect uploads by, judged at `now` (the clock the sweep
    /// judges object ages against).
    fn age(&self, now: chrono::DateTime<chrono::Utc>) -> Duration {
        let wall = (now - self.wall).to_std().unwrap_or(Duration::ZERO);
        self.monotonic.elapsed().max(wall)
    }
}

/// One compaction step registered in
/// [`CompactionScheduler::steps_in_flight`] while it lives. Registered
/// before the step takes its basis (so before it reads or uploads
/// anything); the basis version is recorded under the writer lock that
/// captured it; dropped after the step installed its outputs or discarded
/// them, or when the step is abandoned.
pub(crate) struct StepInFlight<'a> {
    scheduler: &'a CompactionScheduler,
    id: u64,
}

impl StepInFlight<'_> {
    /// The step's basis is manifest `version`.
    fn took_basis(&self, version: u64) {
        if let Some(step) = self
            .scheduler
            .steps_in_flight
            .lock()
            .expect("steps in flight poisoned")
            .steps
            .get_mut(&self.id)
        {
            step.1 = Some(version);
        }
    }
}

impl Drop for StepInFlight<'_> {
    fn drop(&mut self) {
        self.scheduler
            .steps_in_flight
            .lock()
            .expect("steps in flight poisoned")
            .steps
            .remove(&self.id);
    }
}

/// The sweep guard: the sweep slot, and the write side of the maintenance
/// gate unless the sweep runs beside compaction steps
/// ([`CompactionScheduler::periodic_sweep_guard`]).
pub(crate) struct SweepGuard<'a> {
    scheduler: &'a CompactionScheduler,
    gate: Option<RwLockWriteGuard<'a, ()>>,
    _slot: tokio::sync::MutexGuard<'a, ()>,
}

impl<'a> SweepGuard<'a> {
    /// The scheduler whose steps in flight the sweep must keep what they
    /// read and write for ([`guarded_cycle`]); `None` when this guard holds
    /// the gate, so no step is in flight.
    pub(crate) fn beside_steps(&self) -> Option<&'a CompactionScheduler> {
        self.gate.is_none().then_some(self.scheduler)
    }
}

/// A search generation as the handshake names it: its kind and its key.
type SearchGenerationKey = (namidb_storage::search_lsm::SearchLsmKind, String);

/// Keeps the first-build lane from activating a generation under a Nodes
/// merge the worker prepared while that generation was Building.
/// Such a merge captured the generation as Building, so its install
/// is abandoned once the lane's base has activated it, and minutes of L0
/// relief are redone. A base installed after the merge is rebased over it
/// and activates with exact answers, and a merge whose basis already holds
/// the active generation installs after the base. So:
/// - without write pressure, a Nodes merge does not take its basis while a
///   first base is being built (the index goes active first; the merge is
///   not urgent). It re-checks the pressure while it waits and goes ahead
///   as soon as there is some;
/// - a first base whose generation a Nodes merge in flight captured as
///   Building (under pressure, or a merge that started before the base)
///   waits for that merge to install or fail before it installs;
/// - while a first base waits to install or installs, no Nodes merge takes
///   its basis, so the merge after it cannot capture the generation as
///   Building either.
///
/// A merge that captured none of the base's generations (one prepared
/// before the DDL, which the catalog change abandons anyway) does not hold
/// the base back.
#[derive(Debug, Default)]
struct MergeActivationHandshake {
    /// Nodes merges in flight (the worker's, an admin drain's), from before
    /// their basis to their install, by id: the Building generations each
    /// basis holds (`None` until the basis is taken).
    merges: Vec<(u64, Option<Vec<SearchGenerationKey>>)>,
    next_merge: u64,
    /// First-build bases being built (from their plan to their install).
    lane_builds: usize,
    /// First-build bases waiting to install or installing.
    lane_installs: usize,
}

/// A first-build base being built (see [`MergeActivationHandshake`]).
struct LaneBuild<'a>(&'a CompactionScheduler);

impl Drop for LaneBuild<'_> {
    fn drop(&mut self) {
        self.0
            .merge_activation
            .lock()
            .expect("merge handshake poisoned")
            .lane_builds -= 1;
        self.0.merge_activation_changed.notify_waiters();
    }
}

/// A Nodes merge in flight (see [`MergeActivationHandshake`]).
struct NodesMergeInFlight<'a>(&'a CompactionScheduler, u64);

impl NodesMergeInFlight<'_> {
    /// Record the Building generations the merge's basis holds.
    fn captured(&self, manifest: &namidb_storage::manifest::Manifest) {
        let building = manifest
            .search_lsm
            .iter()
            .filter(|state| state.status == namidb_storage::search_lsm::SearchLsmStatus::Building)
            .map(|state| (state.kind, state.index_name.clone()))
            .collect();
        if let Some(entry) = self
            .0
            .merge_activation
            .lock()
            .expect("merge handshake poisoned")
            .merges
            .iter_mut()
            .find(|(id, _)| *id == self.1)
        {
            entry.1 = Some(building);
        }
    }
}

impl Drop for NodesMergeInFlight<'_> {
    fn drop(&mut self) {
        self.0
            .merge_activation
            .lock()
            .expect("merge handshake poisoned")
            .merges
            .retain(|(id, _)| *id != self.1);
        self.0.merge_activation_changed.notify_waiters();
    }
}

/// A lane base waiting to install or installing (see
/// [`MergeActivationHandshake`]).
struct LaneInstall<'a>(&'a CompactionScheduler);

impl Drop for LaneInstall<'_> {
    fn drop(&mut self) {
        self.0
            .merge_activation
            .lock()
            .expect("merge handshake poisoned")
            .lane_installs -= 1;
        self.0.merge_activation_changed.notify_waiters();
    }
}

/// Longest a waiter of the merge handshake sleeps before it looks again (a
/// missed wake-up only costs this).
const MERGE_HANDSHAKE_POLL: Duration = Duration::from_millis(100);

/// How often a sweep waiting between passes retries the gate.
const SWEEP_GATE_POLL: Duration = Duration::from_millis(20);

/// A sweep's announcement that it waits for the gate (see
/// [`CompactionScheduler::between_passes_sweep_guard`]).
struct SweepWaiting<'a>(&'a CompactionScheduler);

impl<'a> SweepWaiting<'a> {
    fn announce(scheduler: &'a CompactionScheduler) -> Self {
        scheduler
            .sweeps_waiting
            .fetch_add(1, std::sync::atomic::Ordering::AcqRel);
        Self(scheduler)
    }
}

impl Drop for SweepWaiting<'_> {
    fn drop(&mut self) {
        self.0
            .sweeps_waiting
            .fetch_sub(1, std::sync::atomic::Ordering::AcqRel);
        self.0.sweep_wait_changed.notify_waiters();
    }
}

/// One pass's hold on the read side of the maintenance gate
/// ([`CompactionScheduler::compaction_guard`]), counted in
/// `passes_holding` while it lives.
struct PassGuard<'a> {
    scheduler: &'a CompactionScheduler,
    _read: RwLockReadGuard<'a, ()>,
}

impl Drop for PassGuard<'_> {
    fn drop(&mut self) {
        // Runs before `_read` is released: a loop that sees no holder left
        // may find the gate still held for an instant, which only costs the
        // waiting sweep one of its polls.
        self.scheduler
            .passes_holding
            .fetch_sub(1, std::sync::atomic::Ordering::AcqRel);
    }
}

/// A loop of back-to-back passes (the first-build lane, an admin drain),
/// counted in `back_to_back_loops` while it lives.
pub(crate) struct BackToBackLoop<'a>(&'a CompactionScheduler);

impl Drop for BackToBackLoop<'_> {
    fn drop(&mut self) {
        self.0
            .back_to_back_loops
            .fetch_sub(1, std::sync::atomic::Ordering::AcqRel);
    }
}

/// What [`CompactionScheduler::text_reanalysis`] records about the running
/// re-analysis.
#[cfg(feature = "text-index")]
#[derive(Debug)]
struct TextReanalysisSlot {
    /// `None` until the task has chosen its index.
    index: Option<String>,
    /// Segments of that index the new base replaces.
    prefix: usize,
    started: StartedAt,
}

/// What [`CompactionScheduler::periodic_sweep_guard`] got (3.8).
pub(crate) struct PeriodicSweepEntry<'a> {
    /// The sweep guard: with the gate, no compaction pass runs while it is
    /// held; without it ([`Self::beside_steps`]), the sweep keeps what the
    /// steps in flight read and write ([`SweepGuard::beside_steps`]).
    pub(crate) guard: SweepGuard<'a>,
    /// The burst had not drained within the idle wait (or a pass was queued
    /// when the guard came, or a first-build lane or admin drain runs, or
    /// the sweep runs beside steps): the sweep runs under the busy budget.
    pub(crate) between_passes: bool,
    /// The gate did not come within [`SWEEP_GATE_TRY`]: the sweep runs
    /// beside the compaction steps in flight.
    pub(crate) beside_steps: bool,
    /// From the start of the wait to the guard.
    pub(crate) waited: Duration,
}

impl PeriodicSweepEntry<'_> {
    /// Count the entry and log a sweep that runs between passes.
    pub(crate) fn observe(&self, namespace: &str, metrics: &Metrics) {
        metrics.observe_periodic_sweep_entry(self.between_passes, self.beside_steps, self.waited);
        if self.beside_steps {
            info!(
                namespace,
                waited_ms = self.waited.as_millis() as u64,
                "a compaction step is still running; the orphan sweep runs beside it and keeps \
                 what the steps in flight read and write"
            );
        } else if self.between_passes {
            info!(
                namespace,
                waited_ms = self.waited.as_millis() as u64,
                "compaction is still busy; the orphan sweep runs between two passes"
            );
        }
    }
}

/// Default of `NAMIDB_SWEEP_BUSY_BUDGET`.
pub(crate) const DEFAULT_SWEEP_BUSY_BUDGET: Duration = Duration::from_secs(5);

/// Retired manifest versions one sweep between passes loads at most
/// ; the next one loads the next ones. Loading also stops
/// at the middle of the budget; this cap bounds the memory of the
/// superseded set. At 64, with one deletion at a time, the sweeps of a
/// 1.5 M-document ingest fell behind (12 GB in the store after the idle).
pub(crate) const BUSY_SWEEP_MAX_RETIRED_VERSIONS: usize = 1024;

/// How long a periodic sweep that runs between two compaction passes may go
/// on deleting (`NAMIDB_SWEEP_BUSY_BUDGET`, a duration such as `5s`; default
/// 5 s; `0s` = no budget, the 3.8 behaviour). Such a sweep holds the
/// maintenance gate, so every pass waits for it: it deletes in concurrent
/// batches and stops at the budget, starts no retired-manifest load past
/// the middle of the budget (and loads at most
/// [`BUSY_SWEEP_MAX_RETIRED_VERSIONS`]), and the next tick resumes it. Unbounded, the
/// sweeps of a 1.5 M-document ingest held the gate 7.6 to 41.2 s each.
pub(crate) fn sweep_busy_budget() -> Duration {
    static BUDGET: std::sync::OnceLock<Duration> = std::sync::OnceLock::new();
    *BUDGET.get_or_init(|| {
        parse_sweep_busy_budget(std::env::var("NAMIDB_SWEEP_BUSY_BUDGET").ok().as_deref())
    })
}

fn parse_sweep_busy_budget(raw: Option<&str>) -> Duration {
    match raw.map(str::trim).filter(|raw| !raw.is_empty()) {
        None => DEFAULT_SWEEP_BUSY_BUDGET,
        Some(raw) => humantime::parse_duration(raw).unwrap_or_else(|e| {
            warn!(
                value = raw,
                error = %e,
                "NAMIDB_SWEEP_BUSY_BUDGET is not a duration; using the default"
            );
            DEFAULT_SWEEP_BUSY_BUDGET
        }),
    }
}

/// `options` for a periodic sweep: one that runs between two passes gets the
/// busy budget ([`sweep_busy_budget`]) from now; one that found compaction
/// idle runs to the end.
pub(crate) fn busy_sweep_options(
    options: SweepOptions,
    between_passes: bool,
    budget: Duration,
) -> SweepOptions {
    if !between_passes || budget.is_zero() {
        return options;
    }
    SweepOptions {
        deadline: Some(std::time::Instant::now() + budget),
        max_retired_versions: BUSY_SWEEP_MAX_RETIRED_VERSIONS,
        ..options
    }
}

/// Whether a periodic cycle's sweep stopped at its budget, so the next tick
/// sweeps again instead of waiting for the next due one.
pub(crate) fn sweep_stopped_by_budget(cycle: &GuardedCycle) -> bool {
    matches!(cycle, GuardedCycle::Swept(Ok(report)) if report.stopped_by_budget)
}

/// How long a periodic sweep waits for the maintenance gate between two
/// compaction steps before it runs beside the steps in flight instead
/// ([`CompactionScheduler::periodic_sweep_guard`]). Part of the idle wait,
/// not added to it.
pub(crate) const SWEEP_GATE_TRY: Duration = Duration::from_secs(5);

/// Extra age a sweep beside compaction steps leaves to unreferenced objects,
/// beyond the age of the oldest step in flight: covers clock skew between
/// this host and the object store's `last_modified`, as for a re-analysis.
const STEP_SWEEP_MARGIN: Duration = Duration::from_secs(15 * 60);

/// `NAMIDB_SWEEP_BESIDE_STEPS` (default on): a periodic sweep that does not
/// get the maintenance gate within [`SWEEP_GATE_TRY`] runs beside the
/// compaction steps in flight. `0` (or `false`, `off`, `no`) waits for the
/// gate without a bound, as 3.8.0-rc did.
pub(crate) fn sweep_beside_steps_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(
            std::env::var("NAMIDB_SWEEP_BESIDE_STEPS")
                .map(|value| value.trim().to_ascii_lowercase())
                .as_deref(),
            Ok("0" | "false" | "off" | "no")
        )
    })
}

/// Default of `NAMIDB_SWEEP_IDLE_WAIT` (3.8).
pub(crate) const DEFAULT_SWEEP_IDLE_WAIT: Duration = Duration::from_secs(30);

/// How long a periodic sweep waits for the compaction scheduler to go idle
/// before it runs between two passes instead (`NAMIDB_SWEEP_IDLE_WAIT`, a
/// duration such as `30s`; default 30 s; `0s` never waits for idle).
pub(crate) fn sweep_idle_wait() -> Duration {
    static WAIT: std::sync::OnceLock<Duration> = std::sync::OnceLock::new();
    *WAIT.get_or_init(|| {
        parse_sweep_idle_wait(std::env::var("NAMIDB_SWEEP_IDLE_WAIT").ok().as_deref())
    })
}

fn parse_sweep_idle_wait(raw: Option<&str>) -> Duration {
    match raw.map(str::trim).filter(|raw| !raw.is_empty()) {
        None => DEFAULT_SWEEP_IDLE_WAIT,
        Some(raw) => humantime::parse_duration(raw).unwrap_or_else(|e| {
            warn!(
                value = raw,
                error = %e,
                "NAMIDB_SWEEP_IDLE_WAIT is not a duration; using the default"
            );
            DEFAULT_SWEEP_IDLE_WAIT
        }),
    }
}

/// Extra age a sweep must leave to objects while a re-analysis runs, beyond
/// its elapsed time: covers clock skew between this host and the object
/// store's `last_modified`.
#[cfg(feature = "text-index")]
const TEXT_REANALYSIS_SWEEP_MARGIN: std::time::Duration = std::time::Duration::from_secs(15 * 60);

/// Longest `Retry-After` of an L0-stall refusal (3.8).
pub(crate) const L0_STALL_RETRY_AFTER_MAX_SECS: u64 = 60;

/// L0 SSTs in one bucket at which a compaction pass treats writes as held
/// back (3.8): the soft write stall, or half the hard
/// bound without one; `0` = never. Set from the server settings at start.
static WRITE_PRESSURE_L0: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(24);

/// Set the L0 depth at which compaction passes put the Nodes and edge merges
/// first ([`run_compaction_pass`]): the soft stall `soft_l0`, or half the
/// hard bound `hard_l0` when the soft stall is off; `0` when both are off.
/// `NAMIDB_COMPACTION_WRITE_PRESSURE_FIRST=0` turns it off (3.7 order).
pub(crate) fn configure_write_pressure_l0(soft_l0: usize, hard_l0: usize) {
    let threshold = write_pressure_threshold(
        soft_l0,
        hard_l0,
        !namidb_storage::background::env_flag_off("NAMIDB_COMPACTION_WRITE_PRESSURE_FIRST"),
    );
    WRITE_PRESSURE_L0.store(threshold, std::sync::atomic::Ordering::Relaxed);
}

fn write_pressure_threshold(soft_l0: usize, hard_l0: usize, enabled: bool) -> usize {
    if !enabled {
        0
    } else if soft_l0 > 0 {
        soft_l0
    } else {
        (hard_l0 / 2).max(usize::from(hard_l0 > 0))
    }
}

/// Deepest L0 bucket of `manifest` (as `CompactionBasis::max_l0_bucket_len`).
pub(crate) fn max_l0_bucket_len(manifest: &namidb_storage::manifest::Manifest) -> usize {
    let mut counts: std::collections::HashMap<(namidb_storage::manifest::SstKind, &str), usize> =
        std::collections::HashMap::new();
    for sst in &manifest.ssts {
        if sst.level == namidb_storage::manifest::SstLevel::L0 {
            *counts.entry((sst.kind, sst.scope.as_str())).or_insert(0) += 1;
        }
    }
    counts.values().copied().max().unwrap_or(0)
}

/// Whether writes are held back by L0 debt in the published state now.
fn write_pressure_now(snapshot: &SnapshotCell) -> Option<usize> {
    let threshold = WRITE_PRESSURE_L0.load(std::sync::atomic::Ordering::Relaxed);
    if threshold == 0 {
        return None;
    }
    let pinned = snapshot.load();
    let l0 = max_l0_bucket_len(&pinned.manifest().manifest);
    (l0 >= threshold).then_some(l0)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Admission {
    StartWorker,
    QueuedFollowUp,
    Coalesced,
}

impl CompactionScheduler {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    /// Whether a node/edge/search-base prepare of this namespace is running.
    pub(crate) fn long_prepare_in_flight(&self) -> bool {
        self.long_prepares
            .load(std::sync::atomic::Ordering::Relaxed)
            > 0
    }

    /// Count one long prepare of this namespace for the guard's lifetime.
    pub(crate) fn enter_long_prepare(&self) -> LongPrepare<'_> {
        self.long_prepares
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        LongPrepare(&self.long_prepares)
    }

    fn admit(&self, trigger: CompactionTrigger) -> Admission {
        let mut state = self.state.lock().expect("compaction scheduler poisoned");
        if !state.worker_active {
            state.worker_active = true;
            #[cfg(test)]
            {
                state.workers_started += 1;
            }
            return Admission::StartWorker;
        }
        if state.pending.is_none() {
            state.pending = Some(trigger);
            Admission::QueuedFollowUp
        } else {
            Admission::Coalesced
        }
    }

    fn pass_started(&self) {
        #[cfg(test)]
        {
            self.state
                .lock()
                .expect("compaction scheduler poisoned")
                .passes_started += 1;
        }
    }

    /// Select the one pending follow-up, or atomically make the scheduler
    /// idle. A trigger racing this transition either becomes that follow-up
    /// (if it wins first) or starts the next sole worker (if it wins second);
    /// it cannot be lost.
    fn next_trigger_or_stop(&self) -> Option<CompactionTrigger> {
        let mut state = self.state.lock().expect("compaction scheduler poisoned");
        match state.pending.take() {
            Some(trigger) => Some(trigger),
            None => {
                state.worker_active = false;
                self.idle.notify_waiters();
                None
            }
        }
    }

    fn worker_dropped(&self) {
        let mut state = self.state.lock().expect("compaction scheduler poisoned");
        state.worker_active = false;
        state.pending = None;
        self.idle.notify_waiters();
    }

    /// Wait until the currently scheduled burst has drained. Callers do not
    /// need this for trigger admission; it is useful when maintenance wants
    /// to sequence a janitor sweep after compaction.
    pub(crate) async fn wait_idle(&self) {
        loop {
            let notified = self.idle.notified();
            tokio::pin!(notified);
            // `notified()` does not join the wait list until first poll.
            // Enable it before checking state so `notify_waiters()` cannot
            // race through the check/await gap.
            notified.as_mut().enable();
            let worker_active = self
                .state
                .lock()
                .expect("compaction scheduler poisoned")
                .worker_active;
            if !worker_active {
                return;
            }
            notified.await;
        }
    }

    /// Guard one compaction pass against an overlapping orphan sweep.
    async fn compaction_guard(&self) -> PassGuard<'_> {
        let read = self.maintenance_gate.read().await;
        self.passes_holding
            .fetch_add(1, std::sync::atomic::Ordering::AcqRel);
        PassGuard {
            scheduler: self,
            _read: read,
        }
    }

    /// The guard for the next pass of a loop that runs passes back to back
    /// and re-takes the gate for each one (the first-build lane, an admin
    /// drain); `after_a_pass` is false for the loop's first pass.
    ///
    /// Such a loop drops its guard and takes the next one with nothing in
    /// between, so a sweep waiting between passes
    /// ([`Self::between_passes_sweep_guard`], which only polls the gate)
    /// would wait out the whole loop, up to 128 drain passes, with the worker
    /// parked meanwhile. So after each of its passes the
    /// loop lets a waiting sweep take the gate first, and then waits for the
    /// sweep itself (bounded by [`sweep_busy_budget`]). It does so only when
    /// no other pass holds the gate: while one does, the sweep cannot get in
    /// anyway, and the loop must not queue behind a running pass AND the
    /// sweep; it lets the sweep in after its next pass
    /// instead (two such loops running at once defer it until one of them
    /// ends). The loop's first pass never waits for a waiting sweep.
    ///
    /// The loop holds a [`BackToBackLoop`] ([`Self::enter_back_to_back_loop`])
    /// for its whole run, so a sweep that takes the gate meanwhile runs under
    /// the busy budget even when the compaction worker is idle: the loop is
    /// not the worker, and without it such a sweep had no deadline and the
    /// loop waited for all of it (check pass 2).
    async fn back_to_back_pass_guard(&self, after_a_pass: bool) -> PassGuard<'_> {
        if after_a_pass {
            self.let_a_waiting_sweep_in().await;
        }
        self.compaction_guard().await
    }

    /// Count a loop of back-to-back passes for the guard's lifetime.
    pub(crate) fn enter_back_to_back_loop(&self) -> BackToBackLoop<'_> {
        self.back_to_back_loops
            .fetch_add(1, std::sync::atomic::Ordering::AcqRel);
        BackToBackLoop(self)
    }

    /// Whether a loop of back-to-back passes runs now.
    fn back_to_back_loop_running(&self) -> bool {
        self.back_to_back_loops
            .load(std::sync::atomic::Ordering::Acquire)
            > 0
    }

    /// See [`Self::back_to_back_pass_guard`]: returns once no sweep waits
    /// (one that waited has taken the gate), or once another pass holds the
    /// gate.
    async fn let_a_waiting_sweep_in(&self) {
        use std::sync::atomic::Ordering;
        loop {
            let changed = self.sweep_wait_changed.notified();
            tokio::pin!(changed);
            changed.as_mut().enable();
            if self.sweeps_waiting.load(Ordering::Acquire) == 0
                || self.passes_holding.load(Ordering::Acquire) > 0
            {
                return;
            }
            // The sweep takes the gate within one of its polls; a pass that
            // takes the gate meanwhile is seen within one of these.
            let _ = tokio::time::timeout(SWEEP_GATE_POLL, changed).await;
        }
    }

    /// Exclude every current or newly-triggered compaction pass while the
    /// caller lists and deletes orphaned immutable objects (an admin sweep,
    /// the window refresh at open): the gate, then the sweep slot.
    pub(crate) async fn sweep_guard(&self) -> SweepGuard<'_> {
        let gate = self.maintenance_gate.write().await;
        SweepGuard {
            scheduler: self,
            gate: Some(gate),
            _slot: self.sweep_slot.lock().await,
        }
    }

    /// The guard of a periodic restore point window refresh with no sweep:
    /// the sweep slot only. A refresh writes the window lease and deletes
    /// nothing, so compaction steps go on; the slot keeps it from racing
    /// another refresh (an admin sweep's).
    pub(crate) async fn window_refresh_guard(&self) -> SweepGuard<'_> {
        SweepGuard {
            scheduler: self,
            gate: None,
            _slot: self.sweep_slot.lock().await,
        }
    }

    /// Register a compaction step ([`StepInFlight`]) until the returned
    /// guard drops.
    pub(crate) fn enter_step(&self) -> StepInFlight<'_> {
        let mut steps = self
            .steps_in_flight
            .lock()
            .expect("steps in flight poisoned");
        let id = steps.next_id;
        steps.next_id += 1;
        steps.steps.insert(id, (StartedAt::now(), None));
        StepInFlight {
            scheduler: self,
            id,
        }
    }

    /// Compaction steps registered now.
    #[cfg(test)]
    pub(crate) fn steps_in_flight(&self) -> usize {
        self.steps_in_flight
            .lock()
            .expect("steps in flight poisoned")
            .steps
            .len()
    }

    /// `options` for a sweep that runs beside compaction steps
    /// ([`namidb_storage::InFlightSteps`]). Called once the pass has fixed
    /// its clock ([`SweepOptions::now`]): a step registered later uploads
    /// after that clock, so the margin keeps its outputs too, and takes its
    /// basis at or above the horizon the caller computed before.
    pub(crate) fn protect_steps_in_flight(&self, options: SweepOptions) -> SweepOptions {
        let mut options = options;
        let steps = self
            .steps_in_flight
            .lock()
            .expect("steps in flight poisoned");
        // Ages are judged against the clock the sweep fixed: on a local-disk
        // store a forward host clock step since the step started makes its
        // uploads look that much older, and its wall-clock age with them.
        let now = options.now.unwrap_or_else(chrono::Utc::now);
        let oldest = steps
            .steps
            .values()
            .map(|(started, _)| started.age(now))
            .max();
        let mut in_flight = namidb_storage::InFlightSteps::new(
            oldest.unwrap_or(Duration::ZERO) + STEP_SWEEP_MARGIN,
        );
        for basis in steps.steps.values().filter_map(|(_, basis)| *basis) {
            if !in_flight.keep_version(basis) {
                // More steps than the set holds: keep every version from
                // this basis up (always safe, only more to load).
                options.retention_horizon = options.retention_horizon.min(basis);
            }
        }
        options.in_flight = Some(in_flight);
        options
    }

    /// Whether periodic sweeps of this scheduler may run beside steps.
    fn beside_steps_enabled(&self) -> bool {
        #[cfg(test)]
        let off = self
            .beside_steps_off
            .load(std::sync::atomic::Ordering::Relaxed);
        #[cfg(not(test))]
        let off = false;
        !off && sweep_beside_steps_enabled()
    }

    /// Test override: never run periodic sweeps of this scheduler beside
    /// steps (the 3.8.0-rc behaviour).
    #[cfg(test)]
    pub(crate) fn disable_sweeps_beside_steps(&self) {
        self.beside_steps_off
            .store(true, std::sync::atomic::Ordering::Relaxed);
    }

    /// The flush build slot (`flush_build`): one off-lock flush of this
    /// namespace at a time, from before its cut to its install.
    pub(crate) async fn flush_build_slot(&self) -> tokio::sync::OwnedMutexGuard<()> {
        Arc::clone(&self.flush_build).lock_owned().await
    }

    /// The sweep guard for the periodic maintenance loop, taken between two
    /// passes without queueing on the gate.
    ///
    /// Queued on the fair gate, a sweep waiting behind a long pass held back
    /// every pass that asked after it (the first-build lane of a `CREATE
    /// INDEX`, an admin drain) for the rest of that pass AND the whole sweep.
    /// Here the sweep only announces that it waits: the compaction worker
    /// does not start its next pass while a sweep waits
    /// ([`Self::yield_to_waiting_sweep`]), so the sweep still cannot be
    /// starved by a trigger stream, and the gate is taken as soon as no pass
    /// holds it. The first-build lane and admin drains are not held back
    /// by the waiting sweep and let it in after their current pass
    /// ([`Self::back_to_back_pass_guard`]).
    pub(crate) async fn between_passes_sweep_guard(&self) -> RwLockWriteGuard<'_, ()> {
        if let Ok(guard) = self.maintenance_gate.try_write() {
            return guard;
        }
        let _waiting = SweepWaiting::announce(self);
        loop {
            if let Ok(guard) = self.maintenance_gate.try_write() {
                return guard;
            }
            tokio::time::sleep(SWEEP_GATE_POLL).await;
        }
    }

    /// A first-build base is planned: it is being built until the guard
    /// drops ([`MergeActivationHandshake`]).
    fn lane_build(&self) -> LaneBuild<'_> {
        self.merge_activation
            .lock()
            .expect("merge handshake poisoned")
            .lane_builds += 1;
        LaneBuild(self)
    }

    /// A pass is about to take a Nodes merge basis: wait while a first-build
    /// base waits to install or installs, and, while `under_pressure` says
    /// no, while one is being built; then mark the merge in flight
    /// ([`MergeActivationHandshake`]). `None` when cancelled.
    async fn begin_nodes_merge(
        &self,
        under_pressure: impl Fn() -> bool,
        cancel: Option<&watch::Receiver<bool>>,
    ) -> Option<NodesMergeInFlight<'_>> {
        let mut logged = false;
        loop {
            let changed = self.merge_activation_changed.notified();
            tokio::pin!(changed);
            changed.as_mut().enable();
            let (installs, builds) = {
                let handshake = self
                    .merge_activation
                    .lock()
                    .expect("merge handshake poisoned");
                (handshake.lane_installs, handshake.lane_builds)
            };
            // The pressure is read outside the handshake's lock.
            if installs == 0 && (builds == 0 || under_pressure()) {
                let mut handshake = self
                    .merge_activation
                    .lock()
                    .expect("merge handshake poisoned");
                if handshake.lane_installs == 0 {
                    let id = handshake.next_merge;
                    handshake.next_merge += 1;
                    handshake.merges.push((id, None));
                    return Some(NodesMergeInFlight(self, id));
                }
            }
            if is_cancelled(cancel) {
                return None;
            }
            if !logged {
                logged = true;
                info!(
                    "Nodes merge waits for the first base of a new search index to install \
                     (no write pressure)"
                );
            }
            let _ = tokio::time::timeout(MERGE_HANDSHAKE_POLL, changed).await;
        }
    }

    /// A first-build base for `keys` is ready to install: wait while a Nodes
    /// merge in flight captured one of those generations as Building
    /// (or has not taken its basis yet), so the base installs after it
    /// ([`MergeActivationHandshake`]). `None` when cancelled.
    async fn lane_install_slot(
        &self,
        keys: &[(namidb_storage::search_lsm::SearchLsmKind, String)],
        cancel: Option<&watch::Receiver<bool>>,
    ) -> Option<LaneInstall<'_>> {
        self.merge_activation
            .lock()
            .expect("merge handshake poisoned")
            .lane_installs += 1;
        let slot = LaneInstall(self);
        let mut logged = false;
        loop {
            let changed = self.merge_activation_changed.notified();
            tokio::pin!(changed);
            changed.as_mut().enable();
            let conflict = self
                .merge_activation
                .lock()
                .expect("merge handshake poisoned")
                .merges
                .iter()
                .any(|(_, building)| match building {
                    None => true,
                    Some(building) => building.iter().any(|key| keys.contains(key)),
                });
            if !conflict {
                return Some(slot);
            }
            if is_cancelled(cancel) {
                return None;
            }
            if !logged {
                logged = true;
                info!(
                    indexes = ?keys,
                    "first search base waits for the Nodes merge in flight to install before it \
                     activates (the merge captured the index as building)"
                );
            }
            let _ = tokio::time::timeout(MERGE_HANDSHAKE_POLL, changed).await;
        }
    }

    /// Called by the compaction worker before each step of a pass
    /// ([`PassGate::PerStep`]): wait while a periodic sweep waits for the
    /// gate, so it comes between two steps.
    async fn yield_to_waiting_sweep(&self) {
        use std::sync::atomic::Ordering;
        loop {
            let changed = self.sweep_wait_changed.notified();
            tokio::pin!(changed);
            changed.as_mut().enable();
            if self.sweeps_waiting.load(Ordering::Acquire) == 0 {
                return;
            }
            // The timeout bounds a missed wake-up; the sweep takes the gate
            // within one of its own polls once no pass holds it.
            let _ = tokio::time::timeout(SWEEP_GATE_POLL * 5, changed).await;
        }
    }

    /// The sweep guard for a periodic sweep (3.8). Takes the sweep slot,
    /// waits for the current burst to drain, then for the gate between two
    /// steps, and runs beside the steps in flight when neither came: the
    /// sweep starts at most [`sweep_idle_wait`] (at least
    /// [`SWEEP_GATE_TRY`]) after it is due, whatever step runs.
    ///
    /// With the gate, the sweep is safe because no step is in flight: every
    /// pass (worker, first-build lane, admin drain) holds the read side of
    /// `maintenance_gate` from its basis to its install, or to the discard
    /// of an abandoned prepare's uploads. Every step of a worker pass takes
    /// the gate for itself ([`PassGate::PerStep`]) and the worker starts no
    /// new step while a sweep waits for the gate, so the gate usually comes
    /// as soon as the steps in flight end. A single step can run for minutes
    /// under sustained ingest (a Nodes merge took 449 s once), and a sweep
    /// that waited for it did not run for that long. So after
    /// [`SWEEP_GATE_TRY`] the sweep stops waiting and runs beside the steps
    /// in flight, without the gate: [`guarded_cycle`] then keeps every
    /// manifest version a step in flight reads and every object one may
    /// have uploaded ([`Self::protect_steps_in_flight`],
    /// [`namidb_storage::InFlightSteps`]). Such a sweep runs under the busy
    /// budget like one between passes.
    ///
    /// Waiting for idle first only spares a short burst the sweep's pause.
    /// Under sustained ingest the scheduler never goes idle: 3.7 waited for
    /// it without a bound, so the sweep never ran and superseded objects
    /// piled up in the store (and the restore point window refresh and the
    /// read-fence probe of the same loop stopped with it).
    ///
    /// `NAMIDB_SWEEP_BESIDE_STEPS=0` restores the 3.8.0-rc wait: at most
    /// `idle_wait` for idle, then for the gate without a bound.
    pub(crate) async fn periodic_sweep_guard(&self, idle_wait: Duration) -> PeriodicSweepEntry<'_> {
        // Tokio's clock (the same as the system's outside tests) so tests can
        // measure the wait in virtual time.
        let started = tokio::time::Instant::now();
        if !self.beside_steps_enabled() {
            let drained = tokio::time::timeout(idle_wait, self.wait_idle())
                .await
                .is_ok();
            // The gate first, then the slot, as an admin sweep takes them.
            let gate = self.between_passes_sweep_guard().await;
            let slot = self.sweep_slot.lock().await;
            let between_passes =
                !drained || self.worker_active() || self.back_to_back_loop_running();
            return PeriodicSweepEntry {
                guard: SweepGuard {
                    scheduler: self,
                    gate: Some(gate),
                    _slot: slot,
                },
                between_passes,
                beside_steps: false,
                waited: started.elapsed(),
            };
        }
        let drained =
            tokio::time::timeout(idle_wait.saturating_sub(SWEEP_GATE_TRY), self.wait_idle())
                .await
                .is_ok();
        // The slot, then at most `SWEEP_GATE_TRY` for the gate: a caller
        // that holds the gate and waits for the slot (an admin sweep) waits
        // at most that long plus this sweep, which runs beside it.
        let slot = self.sweep_slot.lock().await;
        let gate = self.sweep_gate_within(SWEEP_GATE_TRY).await;
        let beside_steps = gate.is_none();
        // A first-build lane or an admin drain waits for the sweep before
        // its next pass, like the worker: the sweep runs under the budget.
        let between_passes =
            beside_steps || !drained || self.worker_active() || self.back_to_back_loop_running();
        PeriodicSweepEntry {
            guard: SweepGuard {
                scheduler: self,
                gate,
                _slot: slot,
            },
            between_passes,
            beside_steps,
            waited: started.elapsed(),
        }
    }

    /// The write side of the gate if it comes within `wait`, taken between
    /// two passes without queueing on the gate
    /// ([`Self::between_passes_sweep_guard`]); `None` otherwise.
    async fn sweep_gate_within(&self, wait: Duration) -> Option<RwLockWriteGuard<'_, ()>> {
        if let Ok(guard) = self.maintenance_gate.try_write() {
            return Some(guard);
        }
        tokio::time::timeout(wait, self.between_passes_sweep_guard())
            .await
            .ok()
    }

    /// Whether a compaction worker of this namespace is running or queued.
    fn worker_active(&self) -> bool {
        self.state
            .lock()
            .expect("compaction scheduler poisoned")
            .worker_active
    }

    /// `options` for a sweep of this namespace now. A running re-analysis
    /// uploads its outputs over most of an hour without holding the
    /// maintenance gate (that would stall every compaction pass behind the
    /// sweep queued on it), so the sweep keeps every object younger than the
    /// re-analysis instead. What it reads is held by its retention pin.
    pub(crate) fn sweep_options(&self, options: SweepOptions) -> SweepOptions {
        #[cfg(feature = "text-index")]
        {
            let mut options = options;
            if let Some(slot) = self
                .text_reanalysis
                .lock()
                .expect("text re-analysis slot poisoned")
                .as_ref()
            {
                options.min_age = options
                    .min_age
                    .max(slot.started.age(chrono::Utc::now()) + TEXT_REANALYSIS_SWEEP_MARGIN);
            }
            options
        }
        #[cfg(not(feature = "text-index"))]
        options
    }

    /// Search indexes no routine base build may replace from `basis`: the
    /// one a re-analysis is rebuilding (its basis prefix), and every other
    /// text index still waiting for one, pre-folding or with a pending
    /// `ALTER` (prefix 0, so its delta runs keep consolidating). A base
    /// rebuilt for them now would be built with the old analyzer only to be
    /// rebuilt again with the new one.
    fn reanalysis_protected(
        &self,
        basis: &namidb_storage::CompactionBasis,
        namespace: &str,
    ) -> SearchKeys {
        #[cfg_attr(not(feature = "text-index"), allow(unused_mut))]
        let mut keys = SearchKeys::new();
        #[cfg(feature = "text-index")]
        {
            if !text_reanalysis_enabled() {
                return keys;
            }
            if let Some(TextReanalysisSlot {
                index: Some(index),
                prefix,
                ..
            }) = self
                .text_reanalysis
                .lock()
                .expect("text re-analysis slot poisoned")
                .as_ref()
            {
                keys.insert(
                    (
                        namidb_storage::search_lsm::SearchLsmKind::Text,
                        index.clone(),
                    ),
                    *prefix,
                );
            }
            let retry = TEXT_REANALYSIS_RETRY
                .lock()
                .expect("text re-analysis retry map poisoned");
            for index in basis.reanalysis_text_indexes() {
                let given_up = retry
                    .get(&(namespace.to_owned(), index.clone()))
                    .is_some_and(|(failures, _)| *failures >= TEXT_REANALYSIS_MAX_FAILURES);
                if !given_up {
                    keys.entry((namidb_storage::search_lsm::SearchLsmKind::Text, index))
                        .or_insert(0);
                }
            }
        }
        #[cfg(not(feature = "text-index"))]
        let _ = (basis, namespace);
        keys
    }

    /// Seconds a write refused at the L0 hard bound should wait before it
    /// retries (3.8): what the running pass is
    /// expected to need until its Nodes and edge merges install, judged by
    /// the last such pass, within 1..=[`L0_STALL_RETRY_AFTER_MAX_SECS`]. With
    /// no pass running, or none measured yet, the overload default.
    pub(crate) fn l0_stall_retry_after_secs(&self) -> u64 {
        let started = *self
            .room_pass_started
            .lock()
            .expect("room pass clock poisoned");
        let last = self
            .last_room_pass_ms
            .load(std::sync::atomic::Ordering::Relaxed);
        match started {
            Some(started) if last > 0 => {
                let elapsed = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);
                last.saturating_sub(elapsed)
                    .div_ceil(1000)
                    .clamp(1, L0_STALL_RETRY_AFTER_MAX_SECS)
            }
            _ => crate::OVERLOAD_RETRY_AFTER_SECS,
        }
    }

    fn room_pass_begin(&self) {
        *self
            .room_pass_started
            .lock()
            .expect("room pass clock poisoned") = Some(Instant::now());
    }

    /// The Nodes and edge step of the running pass ended; `merged` when it
    /// installed a merge (only those passes measure the time to room).
    fn room_pass_end(&self, merged: bool) {
        let started = self
            .room_pass_started
            .lock()
            .expect("room pass clock poisoned")
            .take();
        if let (true, Some(started)) = (merged, started) {
            self.last_room_pass_ms.store(
                u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX),
                std::sync::atomic::Ordering::Relaxed,
            );
        }
    }

    #[cfg(test)]
    fn stats(&self) -> (bool, bool, u64, u64) {
        let state = self.state.lock().expect("compaction scheduler poisoned");
        (
            state.worker_active,
            state.pending.is_some(),
            state.workers_started,
            state.passes_started,
        )
    }
}

/// RAII reset for cancellation, abort, or panic. A namespace being evicted
/// aborts its tracked worker; without this guard a scheduler reused by tests
/// or shutdown code would remain permanently marked active.
struct WorkerLease {
    scheduler: Arc<CompactionScheduler>,
    armed: bool,
}

impl WorkerLease {
    fn new(scheduler: Arc<CompactionScheduler>) -> Self {
        Self {
            scheduler,
            armed: true,
        }
    }

    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for WorkerLease {
    fn drop(&mut self) {
        if self.armed {
            self.scheduler.worker_dropped();
        }
    }
}

/// Terminal result of one scheduled pass.
#[derive(Debug)]
pub(crate) enum CompactionPass {
    /// Namespace retirement cancelled this pass before manifest installation.
    Cancelled,
    /// The captured manifest shape did not require a merge.
    Noop,
    /// One prepared result was installed.
    Applied {
        outcome: Box<CompactionOutcome>,
        l0_before: usize,
        l0_after: usize,
    },
}

/// Advance this namespace's restore point window lease before a sweep
/// ([`namidb_storage::restore_point`]), or release it when `retention` is
/// zero. The lease lives `retention` plus twice the maintenance `interval`
/// (at least the default pin TTL) past each refresh, so it cannot lapse
/// between two ticks. A failed refresh leaves the previous lease in force
/// (it is still unexpired), so the sweep that follows stays safe; it is
/// logged and retried on the next tick.
///
/// `now` is the cycle's cutoff time ([`StoreClock::now`]: the earlier of
/// the object store's time and the host's): the floor's
/// cutoff (`now - retention`) and the held lease's expiry are judged
/// against it, so a host clock that runs fast cannot advance the floor
/// (which never moves back) past history the window still promises.
pub(crate) async fn keep_restore_point_window(
    manifest_store: &namidb_storage::ManifestStore,
    retention: std::time::Duration,
    interval: std::time::Duration,
    namespace: &str,
    now: chrono::DateTime<chrono::Utc>,
) {
    let margin = interval
        .saturating_mul(2)
        .max(namidb_storage::DEFAULT_PIN_TTL);
    match namidb_storage::refresh_restore_point_lease_at(manifest_store, retention, margin, now)
        .await
    {
        Ok(Some(lease)) => tracing::debug!(
            namespace,
            floor = lease.floor.version,
            since = %lease.floor.created_at,
            "restore point window refreshed"
        ),
        Ok(None) => {}
        Err(e) => error!(namespace, error = %e, "restore point window refresh failed"),
    }
}

/// The engine's deletion guards (see `--sweep-max-clock-skew`,
/// `--sweep-every-ticks`, `--sweep-pin-recheck-every`). They only ever make
/// deletion rarer, so they are on by default. Process-wide: the binary sets
/// them once with [`configure_sweep_guards`] before it serves.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SweepGuards {
    /// Largest store-minus-local clock difference at which a maintenance
    /// cycle (or an admin sweep) still refreshes the restore point window
    /// and deletes; beyond it, or when the probe fails, it does neither.
    /// Zero turns the probe off (3.6.0 behaviour: local time).
    pub max_clock_skew: std::time::Duration,
    /// The periodic sweep runs on the first maintenance tick after open and
    /// then every this many ticks; the window lease is still refreshed every
    /// tick. `1` sweeps every tick (3.6.0 behaviour).
    pub every_ticks: u32,
    /// Re-check the retention pin leases every this many deletions within a
    /// pass, and stop the pass when one landed below its horizon. `0` keeps
    /// only the re-check before the first deletion (3.6.0 behaviour).
    pub pin_recheck_every: usize,
    /// Thin restore points (`--sweep-thin-accelerators`): the one setting
    /// here that deletes more, so it is off (`None`) by default. See
    /// [`namidb_storage::ThinOptions`].
    pub thin: Option<namidb_storage::ThinOptions>,
}

impl Default for SweepGuards {
    fn default() -> Self {
        Self {
            max_clock_skew: namidb_storage::DEFAULT_MAX_CLOCK_SKEW,
            every_ticks: 1,
            pin_recheck_every: namidb_storage::DEFAULT_PIN_RECHECK_EVERY,
            thin: None,
        }
    }
}

static SWEEP_GUARDS: std::sync::OnceLock<SweepGuards> = std::sync::OnceLock::new();

/// Set the process's [`SweepGuards`] (the first call wins). Unset, every
/// namespace runs with [`SweepGuards::default`].
pub fn configure_sweep_guards(guards: SweepGuards) {
    let guards = SweepGuards {
        every_ticks: guards.every_ticks.max(1),
        ..guards
    };
    if SWEEP_GUARDS.set(guards).is_err() {
        warn!("sweep guards were already configured; keeping the first setting");
    }
}

/// The process's [`SweepGuards`].
pub(crate) fn sweep_guards() -> SweepGuards {
    SWEEP_GUARDS.get().copied().unwrap_or_default()
}

/// This process's clock as the deletion guards read it. A plain function so
/// a test can run the host clock fast or slow.
#[derive(Clone, Copy)]
pub(crate) struct LocalClock(pub(crate) fn() -> chrono::DateTime<chrono::Utc>);

impl LocalClock {
    pub(crate) fn now(&self) -> chrono::DateTime<chrono::Utc> {
        (self.0)()
    }
}

impl Default for LocalClock {
    fn default() -> Self {
        Self(chrono::Utc::now)
    }
}

impl std::fmt::Debug for LocalClock {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("LocalClock")
    }
}

impl PartialEq for LocalClock {
    fn eq(&self, other: &Self) -> bool {
        std::ptr::fn_addr_eq(self.0, other.0)
    }
}

impl Eq for LocalClock {}

/// The sweep settings a server runs with (see `Config::sweep_min_age`,
/// `Config::sweep_superseded_min_age`, `Config::sweep_delete`), the
/// restore point window the sweep refreshes first, and the deletion guards
/// ([`SweepGuards`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct SweepSettings {
    pub(crate) min_age: std::time::Duration,
    pub(crate) superseded_min_age: std::time::Duration,
    pub(crate) delete: bool,
    /// The restore point window (`Config::restore_point_retention`); zero
    /// when it is off.
    pub(crate) restore_point_retention: std::time::Duration,
    /// The maintenance interval, which sizes the window lease's renewal
    /// margin (`Config::compaction_interval`).
    pub(crate) interval: std::time::Duration,
    pub(crate) guards: SweepGuards,
    pub(crate) clock: LocalClock,
}

impl Default for SweepSettings {
    /// What the CLI defaults to.
    fn default() -> Self {
        Self {
            min_age: std::time::Duration::from_secs(24 * 3600),
            superseded_min_age: namidb_storage::DEFAULT_SUPERSEDED_MIN_AGE,
            delete: true,
            restore_point_retention: std::time::Duration::ZERO,
            interval: std::time::Duration::ZERO,
            guards: sweep_guards(),
            clock: LocalClock::default(),
        }
    }
}

impl SweepSettings {
    /// The periodic sweep's options at `horizon`.
    pub(crate) fn options(&self, horizon: u64) -> SweepOptions {
        SweepOptions {
            retention_horizon: horizon,
            min_age: self.min_age,
            superseded_min_age: self.superseded_min_age,
            // Only a diagnostics hint: the sweep discovers every level.
            max_level: 1,
            delete: self.delete,
            exact_window: false,
            // Set from the clock probe by `guarded_cycle`.
            now: None,
            pin_recheck_every: self.guards.pin_recheck_every,
            thin: self.guards.thin,
            // Set by the periodic loop for a sweep between passes
            // ([`busy_sweep_options`]); the admin sweep runs to the end.
            deadline: None,
            max_retired_versions: 0,
            // Set by `guarded_cycle` for a sweep beside compaction steps.
            in_flight: None,
        }
    }

    /// Whether the periodic loop sweeps on its `tick`-th tick (1-based):
    /// on the first one after open, then every `every_ticks`.
    pub(crate) fn sweep_due(&self, tick: u64) -> bool {
        let every = u64::from(self.guards.every_ticks.max(1));
        tick == 1 || tick.is_multiple_of(every)
    }
}

/// The object store's clock for one maintenance cycle.
#[derive(Debug, Clone, Copy)]
pub(crate) enum StoreClock {
    /// The probe is off (`--sweep-max-clock-skew 0`): local time.
    Unchecked,
    /// Probed, and within the allowed skew.
    Checked(namidb_storage::ClockProbe),
}

impl StoreClock {
    /// The instant this cycle judges ages, lease expiry and the window floor
    /// against: the earlier of the store's time and this host's time. Every
    /// cutoff then lands no later than either clock puts it, so a sweep never
    /// deletes anything the 3.6.0 rule (host time) would keep, nor anything
    /// the store's own time would keep: within the allowed skew a host clock
    /// that runs slow keeps the 3.6.0 cutoffs, and one that runs fast is
    /// pulled back to the store's time.
    pub(crate) fn now(&self, clock: LocalClock) -> chrono::DateTime<chrono::Utc> {
        let local = clock.now();
        match self {
            Self::Unchecked => local,
            Self::Checked(probe) => probe.store_now_at(local).min(local),
        }
    }

    fn skew_secs(&self) -> Option<i64> {
        match self {
            Self::Unchecked => None,
            Self::Checked(probe) => Some(probe.skew_secs()),
        }
    }
}

/// Why a maintenance cycle refreshed nothing and deleted nothing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum ClockRefusal {
    /// The host and the store disagree by more than the allowed skew.
    Skewed { skew_secs: i64, max_secs: u64 },
    /// The probe's PUT or HEAD failed.
    ProbeFailed(String),
}

impl ClockRefusal {
    /// The admin sweep's 503 body.
    pub(crate) fn body(&self) -> serde_json::Value {
        match self {
            Self::Skewed {
                skew_secs,
                max_secs,
            } => serde_json::json!({
                "error": "clock_skew",
                "skew_secs": skew_secs,
                "max_skew_secs": max_secs,
            }),
            Self::ProbeFailed(detail) => serde_json::json!({
                "error": "clock_probe_failed",
                "detail": detail,
            }),
        }
    }
}

/// G2: read the object store's clock before anything this cycle refreshes
/// or deletes ([`namidb_storage::clock_probe`]). `Err` means the cycle must
/// neither refresh the window nor sweep (nor delete an expired lease, which
/// the sweep does first).
pub(crate) async fn check_store_clock(
    manifest_store: &namidb_storage::ManifestStore,
    settings: &SweepSettings,
    namespace: &str,
    metrics: &Metrics,
) -> Result<StoreClock, ClockRefusal> {
    let max = settings.guards.max_clock_skew;
    if max.is_zero() {
        return Ok(StoreClock::Unchecked);
    }
    let clock = settings.clock;
    match namidb_storage::probe_store_clock(
        manifest_store.store().as_ref(),
        manifest_store.paths(),
        || clock.now(),
    )
    .await
    {
        Ok(probe) => {
            metrics.observe_clock_skew(probe.skew_secs());
            if probe.within(max) {
                Ok(StoreClock::Checked(probe))
            } else {
                metrics.count_sweep_skip(crate::metrics::SweepSkip::ClockSkew);
                warn!(
                    namespace,
                    skew_secs = probe.skew_secs(),
                    max_skew_secs = max.as_secs(),
                    "host clock disagrees with the object store; no window refresh and no sweep this cycle"
                );
                Err(ClockRefusal::Skewed {
                    skew_secs: probe.skew_secs(),
                    max_secs: max.as_secs(),
                })
            }
        }
        Err(e) => {
            metrics.count_sweep_skip(crate::metrics::SweepSkip::ProbeFailed);
            warn!(
                namespace,
                error = %e,
                "object store clock probe failed; no window refresh and no sweep this cycle"
            );
            Err(ClockRefusal::ProbeFailed(e.to_string()))
        }
    }
}

/// What [`guarded_cycle`] did.
#[derive(Debug)]
#[allow(clippy::large_enum_variant)] // one per cycle, matched once
pub(crate) enum GuardedCycle {
    /// Nothing was due: no window, no sweep.
    Idle,
    /// The clock check refused the cycle: nothing refreshed, nothing deleted.
    Refused(ClockRefusal),
    /// The window was refreshed (when on); no sweep was asked for.
    Refreshed,
    /// The window was refreshed (when on) and the sweep ran.
    Swept(namidb_storage::Result<JanitorReport>),
}

/// One maintenance cycle behind the deletion guards: probe the store's
/// clock (G2), refresh the restore point window at the cycle's cutoff time
/// ([`StoreClock::now`]), then, when `sweep` is given, run the sweep at that
/// time with the pin
/// re-check between deletions (G4). The caller holds the scheduler's sweep
/// guard, with or without `sweep`: the guard also serialises the window
/// refreshes of the periodic loop and of an admin sweep. Two refreshes that
/// read the same held lease could otherwise land out of order and write a
/// floor back below the one a running sweep reclaimed under, and a floor
/// whose body is gone restarts the window at the current version.
///
/// The window is refreshed before the sweep reads the pins, so the sweep
/// keeps exactly the configured history.
///
/// `beside_steps` is the scheduler whose compaction steps may be in flight
/// (the caller's [`SweepGuard::beside_steps`]): once the cycle has fixed its
/// clock, the sweep keeps what they read and write
/// ([`CompactionScheduler::protect_steps_in_flight`]).
pub(crate) async fn guarded_cycle(
    manifest_store: &namidb_storage::ManifestStore,
    settings: &SweepSettings,
    sweep: Option<SweepOptions>,
    beside_steps: Option<&CompactionScheduler>,
    namespace: &str,
    metrics: &Metrics,
) -> GuardedCycle {
    let retention = settings.restore_point_retention;
    if sweep.is_none() && retention.is_zero() {
        return GuardedCycle::Idle;
    }
    let clock = match check_store_clock(manifest_store, settings, namespace, metrics).await {
        Ok(clock) => clock,
        Err(refusal) => return GuardedCycle::Refused(refusal),
    };
    if !retention.is_zero() {
        keep_restore_point_window(
            manifest_store,
            retention,
            settings.interval,
            namespace,
            clock.now(settings.clock),
        )
        .await;
    }
    let Some(options) = sweep else {
        return GuardedCycle::Refreshed;
    };
    let options = SweepOptions {
        now: Some(clock.now(settings.clock)),
        ..options
    };
    // After the clock is fixed (see `protect_steps_in_flight`).
    let options = match beside_steps {
        Some(scheduler) => scheduler.protect_steps_in_flight(options),
        None => options,
    };
    let result = run_sweep(manifest_store, options, namespace, metrics)
        .await
        .map(|mut report| {
            report.clock_skew_secs = clock.skew_secs();
            if report.aborted_by_pin {
                metrics.count_sweep_pin_abort();
            }
            report
        });
    GuardedCycle::Swept(result)
}

/// Open (or release, when retention is off) the restore point window when a
/// namespace's maintenance starts. Releasing needs no clock; opening or
/// advancing it waits for a clock probe within the allowed skew, like every
/// later refresh. The caller holds the sweep guard ([`guarded_cycle`]).
pub(crate) async fn open_restore_point_window(
    manifest_store: &namidb_storage::ManifestStore,
    settings: &SweepSettings,
    namespace: &str,
    metrics: &Metrics,
) {
    if settings.restore_point_retention.is_zero() {
        keep_restore_point_window(
            manifest_store,
            std::time::Duration::ZERO,
            settings.interval,
            namespace,
            settings.clock.now(),
        )
        .await;
        return;
    }
    let _ = guarded_cycle(manifest_store, settings, None, None, namespace, metrics).await;
}

/// Run one orphan sweep for a namespace, log it, and publish the store
/// accounting it measured. The caller holds the scheduler's
/// [`CompactionScheduler::sweep_guard`], so no compaction prepare is between
/// upload and install while objects are classified and deleted.
pub(crate) async fn run_sweep(
    manifest_store: &namidb_storage::ManifestStore,
    options: SweepOptions,
    namespace: &str,
    metrics: &Metrics,
) -> namidb_storage::Result<JanitorReport> {
    let started = Instant::now();
    let report = namidb_storage::sweep_orphans_with(manifest_store, options).await?;
    // The sweep's own duration (its wait for a guard is logged before it),
    // and whether it ran beside compaction steps or with the gate held.
    let elapsed_ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);
    let beside_steps = options.in_flight.is_some();
    if options.delete {
        metrics.observe_thin(&report);
    }
    if report.thin_candidates > 0 || report.thin_deleted > 0 || report.thin_marks_corrupt > 0 {
        info!(
            namespace,
            dry_run = !options.delete,
            candidates = report.thin_candidates,
            candidate_bytes = report.thin_candidate_bytes,
            marked = report.thin_marked,
            due = report.thin_due,
            deleted = report.thin_deleted,
            bytes_deleted = report.thin_bytes_deleted,
            skipped_live = report.thin_skipped_live,
            marks_pending = report.thin_marks_pending,
            marks_corrupt = report.thin_marks_corrupt,
            "restore point thinning"
        );
    }
    if report.aborted_by_pin {
        // Nothing was listed: keep the previous accounting.
        return Ok(report);
    }
    if report.stopped_by_budget {
        // Part of the store was listed: keep the previous accounting.
        info!(
            namespace,
            deleted = report.orphans_deleted,
            bytes_freed = report.bytes_freed,
            superseded = report.superseded_reclaimed,
            retired_versions_loaded = report.retired_versions_loaded,
            live_versions_loaded = report.live_versions_loaded,
            wal_segments = report.wal_segments_reclaimed,
            manifest_snapshots = report.manifest_snapshots_reclaimed,
            beside_steps,
            elapsed_ms,
            "orphan sweep on a busy store stopped at its budget; the next tick resumes it"
        );
        return Ok(report);
    }
    metrics.observe_store_bytes(namespace, &report);
    if report.has_activity() || report.superseded_reclaimed > 0 {
        info!(
            namespace,
            found = report.orphans_found,
            deleted = report.orphans_deleted,
            bytes_freed = report.bytes_freed,
            superseded = report.superseded_reclaimed,
            superseded_bytes_freed = report.superseded_bytes_freed,
            retired_versions_loaded = report.retired_versions_loaded,
            live_versions_loaded = report.live_versions_loaded,
            manifest_snapshots = report.manifest_snapshots_reclaimed,
            manifest_bytes_freed = report.manifest_bytes_freed,
            pointer_files = report.pointer_files_reclaimed,
            pointer_bytes_freed = report.pointer_bytes_freed,
            wal_segments = report.wal_segments_reclaimed,
            wal_bytes_freed = report.wal_bytes_freed,
            memtable_snapshots = report.memtable_snapshots_reclaimed,
            memtable_snapshot_bytes_freed = report.memtable_snapshot_bytes_freed,
            restore_window_retained = report.restore_window_retained,
            restore_window_bytes = report.restore_window_bytes,
            build_objects = report.build_objects,
            build_objects_reclaimed = report.build_objects_reclaimed,
            build_bytes_freed = report.build_bytes_freed,
            build_basis_retained = report.build_basis_retained,
            build_basis_retained_bytes = report.build_basis_retained_bytes,
            skipped_too_young = report.skipped_too_young,
            store_sst_bytes = report.store_sst_bytes,
            store_wal_bytes = report.store_wal_bytes,
            store_manifest_bytes = report.store_manifest_bytes,
            live_bytes = report.live_bytes(),
            exact_window = report.exact_window,
            dry_run = !options.delete,
            beside_steps,
            elapsed_ms,
            "orphan sweep"
        );
    } else {
        tracing::debug!(
            namespace,
            store_sst_bytes = report.store_sst_bytes,
            store_wal_bytes = report.store_wal_bytes,
            store_manifest_bytes = report.store_manifest_bytes,
            live_bytes = report.live_bytes(),
            "orphan sweep found nothing to reclaim"
        );
    }
    Ok(report)
}

/// Delete objects a compaction prepare uploaded that the manifest did not
/// end up referencing (see [`run_scoped_pass`]). Best effort: a failure is
/// logged and the object is left for the janitor's `min_age` path.
async fn discard_unreferenced_uploads(
    store: &std::sync::Arc<dyn object_store::ObjectStore>,
    namespace_prefix: &str,
    relative_paths: Vec<String>,
    namespace: &str,
) {
    use object_store::ObjectStoreExt;
    if relative_paths.is_empty() {
        return;
    }
    let mut deleted = 0usize;
    let mut bytes = 0u64;
    for relative in &relative_paths {
        let path = object_store::path::Path::from(format!("{namespace_prefix}/{relative}"));
        let size = match store.head(&path).await {
            Ok(meta) => meta.size,
            Err(object_store::Error::NotFound { .. }) => continue,
            Err(error) => {
                warn!(namespace, %path, %error, "could not stat an abandoned compaction upload; leaving it to the sweep");
                continue;
            }
        };
        match store.delete(&path).await {
            Ok(()) | Err(object_store::Error::NotFound { .. }) => {
                deleted += 1;
                bytes = bytes.saturating_add(size);
            }
            Err(error) => {
                warn!(namespace, %path, %error, "could not delete an abandoned compaction upload; leaving it to the sweep");
            }
        }
    }
    info!(
        namespace,
        objects = deleted,
        bytes,
        "discarded compaction uploads the manifest does not reference"
    );
}

/// Request compaction for one namespace.
///
/// Returns a handle only when this request starts the namespace's sole worker.
/// The caller may track that one handle for namespace retirement. A request
/// arriving while a worker runs reserves one basis-fresh follow-up; further
/// requests are represented by the `coalesced` metric and allocate no task.
#[allow(clippy::too_many_arguments)]
pub(crate) fn request_compaction(
    scheduler: &Arc<CompactionScheduler>,
    trigger: CompactionTrigger,
    writer: &Arc<Mutex<WriterSession>>,
    snapshot: &Arc<SnapshotCell>,
    writer_health: &Arc<WriterHealth>,
    namespace: &str,
    metrics: &Arc<Metrics>,
    cancel: Option<watch::Receiver<bool>>,
) -> Option<JoinHandle<()>> {
    match scheduler.admit(trigger) {
        Admission::QueuedFollowUp => return None,
        Admission::Coalesced => {
            metrics.observe_compaction_result(trigger, CompactionStatus::Coalesced, 0, 0, 0, 0);
            return None;
        }
        Admission::StartWorker => {}
    }

    // Construct the lease before spawning. If eviction aborts the task before
    // its first poll, dropping the unpolled future still resets admission.
    let lease = WorkerLease::new(Arc::clone(scheduler));
    let writer = Arc::clone(writer);
    let snapshot = Arc::clone(snapshot);
    let writer_health = Arc::clone(writer_health);
    let namespace = namespace.to_string();
    let metrics = Arc::clone(metrics);
    Some(tokio::spawn(async move {
        run_worker(
            lease,
            trigger,
            writer,
            snapshot,
            writer_health,
            namespace,
            metrics,
            cancel,
        )
        .await;
    }))
}

/// Schedule the base build of a full-text or vector index a DDL just
/// created (3.8). The DDL already started its Building generation
/// (when the memtable was empty after its flush), so a search pass can build
/// the base now instead of at the next flush or maintenance tick.
///
/// `owner` is the registry incarnation the DDL ran on (`None` single-tenant,
/// where the worker is detached as before). Both the worker and the
/// first-build lane started here belong to it: they observe its maintenance
/// cancellation and eviction aborts and joins them, so neither outlives the
/// incarnation and touches its replacement.
#[cfg(any(feature = "vector-index", feature = "text-index"))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn schedule_new_search_index_build(
    scheduler: &Arc<CompactionScheduler>,
    writer: &Arc<Mutex<WriterSession>>,
    snapshot: &Arc<SnapshotCell>,
    writer_health: &Arc<WriterHealth>,
    namespace: &str,
    metrics: &Arc<Metrics>,
    owner: Option<&crate::registry::NamespaceState>,
) {
    if owner.is_some_and(crate::registry::NamespaceState::is_retired) {
        return;
    }
    let cancel = owner.map(crate::registry::NamespaceState::maintenance_cancel);
    // An idle worker starts with the search passes: the base is built first.
    // A busy one (a Nodes merge after a bulk load can take minutes) would
    // build it only after its pass; the first-build lane builds it now.
    if request_owned_compaction(
        scheduler,
        CompactionTrigger::Ddl,
        writer,
        snapshot,
        writer_health,
        namespace,
        metrics,
        owner,
    ) {
        return;
    }
    if !env_flag_on(FIRST_BUILD_LANE_ENV) {
        return;
    }
    use std::sync::atomic::Ordering;
    if scheduler.first_build_lane.swap(true, Ordering::AcqRel) {
        scheduler.first_build_again.store(true, Ordering::Release);
        return;
    }
    let lane_flag = FirstBuildLaneFlag::claimed(Arc::clone(scheduler));
    let scheduler = Arc::clone(scheduler);
    let writer = Arc::clone(writer);
    let snapshot = Arc::clone(snapshot);
    let writer_health = Arc::clone(writer_health);
    let metrics = Arc::clone(metrics);
    let namespace = namespace.to_owned();
    let handle = tokio::spawn(async move {
        run_first_build_lane(
            lane_flag,
            &scheduler,
            &writer,
            &snapshot,
            &writer_health,
            &namespace,
            &metrics,
            cancel.as_ref(),
        )
        .await;
    });
    if let Some(owner) = owner {
        owner.adopt_maintenance_task(handle);
    }
}

/// [`request_compaction`] on behalf of a request that ran on `owner`, the
/// registry incarnation (`None` single-tenant, where the worker is detached
/// as before). The worker it starts observes the incarnation's maintenance
/// cancellation and is tracked with its maintenance tasks, so eviction
/// cancels and joins it and it never outlives the incarnation.
/// Nothing starts for a retired incarnation. `true` when a worker
/// started; `false` when the trigger went to a running one (or none ran).
#[allow(clippy::too_many_arguments)]
pub(crate) fn request_owned_compaction(
    scheduler: &Arc<CompactionScheduler>,
    trigger: CompactionTrigger,
    writer: &Arc<Mutex<WriterSession>>,
    snapshot: &Arc<SnapshotCell>,
    writer_health: &Arc<WriterHealth>,
    namespace: &str,
    metrics: &Arc<Metrics>,
    owner: Option<&crate::registry::NamespaceState>,
) -> bool {
    if owner.is_some_and(crate::registry::NamespaceState::is_retired) {
        return false;
    }
    let Some(handle) = request_compaction(
        scheduler,
        trigger,
        writer,
        snapshot,
        writer_health,
        namespace,
        metrics,
        owner.map(crate::registry::NamespaceState::maintenance_cancel),
    ) else {
        return false;
    };
    if let Some(owner) = owner {
        owner.adopt_maintenance_task(handle);
    }
    true
}

/// The first-build lane's claim on [`CompactionScheduler::first_build_lane`]:
/// released when the lane is aborted or dropped (eviction aborts it), unless
/// the lane released it itself on its normal way out.
#[cfg(any(feature = "vector-index", feature = "text-index"))]
struct FirstBuildLaneFlag {
    scheduler: Arc<CompactionScheduler>,
    armed: bool,
}

#[cfg(any(feature = "vector-index", feature = "text-index"))]
impl FirstBuildLaneFlag {
    fn claimed(scheduler: Arc<CompactionScheduler>) -> Self {
        Self {
            scheduler,
            armed: true,
        }
    }

    /// The lane handles the flag from here on (its normal exit path).
    fn disarm(mut self) {
        self.armed = false;
    }
}

#[cfg(any(feature = "vector-index", feature = "text-index"))]
impl Drop for FirstBuildLaneFlag {
    fn drop(&mut self) {
        if self.armed {
            self.scheduler
                .first_build_lane
                .store(false, std::sync::atomic::Ordering::Release);
        }
    }
}

/// `NAMIDB_SEARCH_FIRST_BUILD_LANE` (default on): the first base of an index
/// a DDL created is built beside a busy compaction worker (3.8).
#[cfg(any(feature = "vector-index", feature = "text-index"))]
const FIRST_BUILD_LANE_ENV: &str = "NAMIDB_SEARCH_FIRST_BUILD_LANE";

#[cfg(any(feature = "vector-index", feature = "text-index"))]
fn env_flag_on(name: &str) -> bool {
    !matches!(
        std::env::var(name)
            .map(|value| value.trim().to_ascii_lowercase())
            .as_deref(),
        Ok("0" | "false" | "off" | "no")
    )
}

/// Most first-build passes one run of the lane makes (each builds the bases
/// planned when it starts; a DDL during one asks for another).
#[cfg(any(feature = "vector-index", feature = "text-index"))]
const FIRST_BUILD_LANE_MAX_PASSES: usize = 16;

/// Build the first base of every Building generation, beside the worker
/// (3.8). Only those bases: opportunistic rebuilds, delta runs and the
/// Nodes and edge merges stay with the worker, and a base either builds is
/// registered in [`CompactionScheduler::search_in_flight`], so the two never
/// build the same one. The install is an ordinary search compaction install:
/// it rebases over whatever the worker installed meanwhile. A Nodes merge
/// that captured the generation as Building is not thrown away by the
/// activation: the base installs after it, and without write pressure no
/// such merge starts while the base builds
/// ([`MergeActivationHandshake`]). A merge prepared before the DDL is still
/// abandoned by the catalog change and redone by the worker's next pass.
#[cfg(any(feature = "vector-index", feature = "text-index"))]
#[allow(clippy::too_many_arguments)]
async fn run_first_build_lane(
    lane_flag: FirstBuildLaneFlag,
    scheduler: &Arc<CompactionScheduler>,
    writer: &Arc<Mutex<WriterSession>>,
    snapshot: &Arc<SnapshotCell>,
    writer_health: &Arc<WriterHealth>,
    namespace: &str,
    metrics: &Arc<Metrics>,
    cancel: Option<&watch::Receiver<bool>>,
) {
    use std::sync::atomic::Ordering;
    let started = Instant::now();
    let mut passes = 0usize;
    let _loop = scheduler.enter_back_to_back_loop();
    loop {
        scheduler.first_build_again.store(false, Ordering::Release);
        let mut progress = false;
        while passes < FIRST_BUILD_LANE_MAX_PASSES {
            if is_cancelled(cancel) {
                // Evicted: the flag goes with the dropped lane.
                return;
            }
            // A waiting periodic sweep goes between two of the lane's passes.
            let _maintenance_guard = scheduler.back_to_back_pass_guard(passes > 0).await;
            passes += 1;
            if is_cancelled(cancel) {
                return;
            }
            match run_scoped_pass(
                scheduler,
                PassScope::FirstBuilds,
                CompactionTrigger::Ddl,
                writer,
                snapshot,
                writer_health,
                namespace,
                metrics,
                cancel,
                &scheduler.search_in_flight,
                false,
            )
            .await
            {
                Ok(CompactionPass::Applied { .. }) => progress = true,
                Ok(CompactionPass::Noop | CompactionPass::Cancelled) => break,
                Err(error) => {
                    // The worker's next search pass plans the same base.
                    warn!(namespace, %error, "first search base build failed; the compaction worker retries it");
                    break;
                }
            }
        }
        // A DDL that found the lane running asked for one more round.
        if passes < FIRST_BUILD_LANE_MAX_PASSES
            && scheduler.first_build_again.swap(false, Ordering::AcqRel)
        {
            continue;
        }
        scheduler.first_build_lane.store(false, Ordering::Release);
        // One that arrived between the check and the reset runs the lane
        // again rather than waiting for the worker.
        if passes < FIRST_BUILD_LANE_MAX_PASSES
            && scheduler.first_build_again.swap(false, Ordering::AcqRel)
            && !scheduler.first_build_lane.swap(true, Ordering::AcqRel)
        {
            continue;
        }
        info!(
            namespace,
            passes,
            progress,
            elapsed_ms = started.elapsed().as_millis() as u64,
            "first search base build lane done"
        );
        // The flag was released above (or handed to the next round's
        // claim); the guard must not release a later lane's claim.
        lane_flag.disarm();
        return;
    }
}

#[allow(clippy::too_many_arguments)]
async fn run_worker(
    mut lease: WorkerLease,
    mut trigger: CompactionTrigger,
    writer: Arc<Mutex<WriterSession>>,
    snapshot: Arc<SnapshotCell>,
    writer_health: Arc<WriterHealth>,
    namespace: String,
    metrics: Arc<Metrics>,
    cancel: Option<watch::Receiver<bool>>,
) {
    let scheduler = Arc::clone(&lease.scheduler);
    loop {
        if is_cancelled(cancel.as_ref()) {
            metrics.observe_compaction_result(trigger, CompactionStatus::Cancelled, 0, 0, 0, 0);
            return;
        }
        // Close the wait_idle→sweep race: even if a janitor observed the
        // scheduler idle immediately before this trigger, either a step's
        // read guard wins and the sweep waits for that step's install, or
        // the fair write guard wins and the step cannot upload an
        // unreferenced body during it. Each step of the pass takes the gate
        // for itself, and a periodic sweep waiting for the gate goes before
        // the next step ([`PassGate::PerStep`]).
        scheduler.pass_started();
        match run_compaction_pass(
            &scheduler,
            trigger,
            &writer,
            &snapshot,
            &writer_health,
            &namespace,
            &metrics,
            cancel.as_ref(),
            PassGate::PerStep,
        )
        .await
        {
            Ok(CompactionPass::Applied {
                outcome,
                l0_before,
                l0_after,
            }) => {
                info!(
                    namespace = %namespace,
                    ?trigger,
                    removed = outcome.source_ssts_removed,
                    written = outcome.new_ssts_written,
                    l0_before,
                    l0_after,
                    "compacted L0 backlog"
                );
            }
            Ok(CompactionPass::Cancelled) => return,
            Ok(CompactionPass::Noop) => {}
            // A prepare abandoned at its install because the manifest moved
            // under it (another pass, a DDL) is expected and redone by the
            // next pass: not an error.
            Err(error @ namidb_storage::Error::Precondition(_)) => {
                warn!(
                    namespace = %namespace,
                    ?trigger,
                    %error,
                    "background compaction pass abandoned at its install; the next pass redoes it"
                );
            }
            // The runtime is stopping (a clean shutdown) and cancelled the
            // store task this pass waited for: the pass did not install, and
            // the next start redoes it from the manifest. Work the process
            // cancelled itself is not an error.
            Err(error) if cancelled_by_runtime_shutdown(&error) => {
                info!(
                    namespace = %namespace,
                    ?trigger,
                    %error,
                    "background compaction pass cancelled by shutdown; the next start redoes it"
                );
                return;
            }
            Err(error) => {
                error!(
                    namespace = %namespace,
                    ?trigger,
                    %error,
                    "background compaction failed"
                );
            }
        }

        match scheduler.next_trigger_or_stop() {
            Some(next) => {
                trigger = next;
                // Give ready foreground work a scheduling opportunity between
                // passes during a sustained trigger stream.
                tokio::task::yield_now().await;
            }
            None => {
                lease.disarm();
                return;
            }
        }
    }
}

/// Outcome of an operator-requested drain.
#[derive(Debug, Default, serde::Serialize)]
pub(crate) struct DrainSummary {
    pub passes: usize,
    pub l0_before: usize,
    pub l0_after: usize,
    pub source_ssts_removed: usize,
    pub new_ssts_written: usize,
    pub manifest_version: u64,
    /// True when the drain stopped on its pass bound rather than because
    /// nothing was left to merge — the caller should run it again.
    pub truncated: bool,
    /// Set when a pass failed after earlier passes had already committed. The
    /// committed work is real and is reported; the caller decides whether to
    /// retry. Reporting a 500 here would throw away a true account of what
    /// landed.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    /// Passes abandoned because a background compactor installed first. Not
    /// an error: the work was done by the other pass, and this drain
    /// re-prepared against the manifest it left. Reported because a drain
    /// that spends most of its passes losing races is a signal in itself.
    #[serde(skip_serializing_if = "usize_is_zero")]
    pub races_lost: usize,
}

fn usize_is_zero(value: &usize) -> bool {
    *value == 0
}

/// Bound on passes for one drain request, so a pathological churn rate
/// cannot pin the writer forever. Each pass merges at least one bucket, so
/// this is generous for any real L0 depth.
const MAX_DRAIN_PASSES: usize = 128;

/// Consecutive passes this drain may lose to a background compactor before
/// giving up and reporting.
///
/// The drain does NOT go through [`CompactionScheduler::admit`] — it runs
/// its passes directly — so a worker started by something else (a
/// `CREATE INDEX` schedules one for its own backfill) can install between
/// this drain's prepare and its install. The prepared plan then names an
/// input the winner already merged away, and storage abandons it with a
/// `Precondition`, which `run_compaction_pass` already labels `Stale`: the
/// work happened, just not by this pass. Re-preparing against the manifest
/// the winner left is the correct response.
///
/// Bounded, and deliberately far below `MAX_DRAIN_PASSES`: each retry pays
/// a full prepare, so a drain that cannot win in this many consecutive
/// attempts should report rather than burn the writer.
const MAX_CONSECUTIVE_RACES_LOST: usize = 8;

/// Drain L0 by running compaction passes back to back until nothing is left
/// to merge. This is the "catch up before you serve" step after a bulk
/// load: leaving L0 hundreds of files deep made the NEXT load an order of
/// magnitude slower (449.9s vs 45.8s for the same 9,756 writes), and the
/// periodic scheduler is deliberately incremental (one bucket per tick), so
/// there was no way to ask for it.
pub(crate) async fn drain_compaction(
    scheduler: &CompactionScheduler,
    writer: &Mutex<WriterSession>,
    snapshot: &SnapshotCell,
    writer_health: &WriterHealth,
    namespace: &str,
    metrics: &Metrics,
    cancel: Option<&watch::Receiver<bool>>,
) -> namidb_storage::Result<DrainSummary> {
    let mut summary = DrainSummary::default();
    let mut consecutive_races_lost = 0_usize;
    let _loop = scheduler.enter_back_to_back_loop();
    for pass in 0..MAX_DRAIN_PASSES {
        // Same exclusion the scheduler takes around every pass. Without it a
        // concurrent orphan sweep can delete an object this pass is about to
        // reference: the drain reaches the same storage by the same route, so
        // it needs the same guard. Re-acquired per pass, and a periodic sweep
        // waiting for the gate goes between two passes, so the sweep is not
        // starved for the whole drain.
        let _maintenance_guard = scheduler.back_to_back_pass_guard(pass > 0).await;
        if is_cancelled(cancel) {
            summary.observe_idle(writer).await;
            return Ok(summary);
        }
        let attempt = run_compaction_pass(
            scheduler,
            CompactionTrigger::Admin,
            writer,
            snapshot,
            writer_health,
            namespace,
            metrics,
            cancel,
            PassGate::HeldByCaller,
        )
        .await;
        match attempt {
            Ok(CompactionPass::Applied {
                outcome,
                l0_before,
                l0_after,
            }) => {
                if pass == 0 {
                    summary.l0_before = l0_before;
                }
                summary.passes += 1;
                summary.l0_after = l0_after;
                summary.source_ssts_removed += outcome.source_ssts_removed;
                summary.new_ssts_written += outcome.new_ssts_written;
                summary.manifest_version = outcome.committed.manifest.version;
                consecutive_races_lost = 0;
            }
            Ok(CompactionPass::Noop | CompactionPass::Cancelled) => {
                // Read the depth back rather than trusting the last applied
                // pass: concurrent flushes may have refilled L0 since, and a
                // script that polls until `l0_after == 0` must not be told 0
                // while files are already stacking up again.
                summary.observe_idle(writer).await;
                return Ok(summary);
            }
            // Losing the install race is not a failure of the drain — the
            // merge it prepared was performed by whoever won, and the right
            // response is to re-prepare against the manifest they left.
            // Answering 500 here made `POST /v0/admin/compact` fail outright
            // whenever a `CREATE INDEX` had just scheduled its own backfill
            // pass, which is precisely when an operator reaches for it.
            Err(namidb_storage::Error::Precondition(_))
                if consecutive_races_lost < MAX_CONSECUTIVE_RACES_LOST =>
            {
                consecutive_races_lost += 1;
                summary.races_lost += 1;
                continue;
            }
            // A pass can lose the manifest install race to a concurrent
            // writer. Whatever earlier passes committed is durable and real,
            // so report it instead of turning the whole drain into a 500 that
            // implies nothing happened.
            Err(error) if summary.passes > 0 => {
                summary.error = Some(error.to_string());
                summary.observe_idle(writer).await;
                return Ok(summary);
            }
            Err(error) => return Err(error),
        }
    }
    summary.truncated = true;
    Ok(summary)
}

impl DrainSummary {
    /// Record the L0 depth and manifest version actually visible now.
    async fn observe_idle(&mut self, writer: &Mutex<WriterSession>) {
        let guard = writer.lock().await;
        let observed = guard.compaction_basis().max_l0_bucket_len();
        if self.passes == 0 {
            self.l0_before = observed;
        }
        self.l0_after = observed;
        self.manifest_version = guard.snapshot().manifest().manifest.version;
    }
}

/// How one compaction pass holds the maintenance gate.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PassGate {
    /// The caller holds the read side for the whole pass (an admin drain,
    /// which lets a waiting sweep in between two of its passes).
    HeldByCaller,
    /// Every step of the pass (each search delta run, the base builds, the
    /// Nodes and edge merges: each takes its own basis and installs or
    /// discards its own uploads) takes the read side for itself, and a
    /// periodic sweep waiting for the gate goes before the next step (the
    /// compaction worker). Under sustained ingest one pass chains minutes of
    /// steps, and the waiting sweep used to get the gate only once the whole
    /// pass had ended: in a 21-minute soak with 8 writers it waited 357 s
    /// once and then did not run for the last 10 minutes. Now it waits for
    /// the steps in flight only.
    PerStep,
}

/// The gate for one step of a pass ([`PassGate`]); `None` when the caller
/// holds it for the whole pass.
async fn step_guard(scheduler: &CompactionScheduler, gate: PassGate) -> Option<PassGuard<'_>> {
    match gate {
        PassGate::HeldByCaller => None,
        PassGate::PerStep => {
            scheduler.yield_to_waiting_sweep().await;
            Some(scheduler.compaction_guard().await)
        }
    }
}

/// The gate for one concurrent search delta run beside the long steps of a
/// pass ([`PassGate::PerStep`]). Unlike [`step_guard`], it yields to a
/// waiting sweep only while no other step holds the gate: while a long step
/// (a Nodes merge, a base build) holds it, the sweep cannot get in anyway,
/// and parking the delta runs for the whole long step would let the
/// indexes' delta segments pile up toward their ceiling (a flush that would
/// pass it is refused). The sweep still gets the gate once the long step
/// ends, behind at most one delta run.
async fn delta_step_guard(
    scheduler: &CompactionScheduler,
    gate: PassGate,
) -> Option<PassGuard<'_>> {
    match gate {
        PassGate::HeldByCaller => None,
        PassGate::PerStep => {
            scheduler.let_a_waiting_sweep_in().await;
            Some(scheduler.compaction_guard().await)
        }
    }
}

/// Run one compaction attempt without holding the writer mutex across its
/// expensive phase. Every invocation captures a fresh basis; only the
/// scheduler and the operator drain call this function.
#[allow(clippy::too_many_arguments)]
async fn run_compaction_pass(
    scheduler: &CompactionScheduler,
    trigger: CompactionTrigger,
    writer: &Mutex<WriterSession>,
    snapshot: &SnapshotCell,
    writer_health: &WriterHealth,
    namespace: &str,
    metrics: &Metrics,
    cancel: Option<&watch::Receiver<bool>>,
    gate: PassGate,
) -> namidb_storage::Result<CompactionPass> {
    // Search segments first, in a pass of their own: every flush that touches
    // an indexed label adds one, and neither a Nodes merge (which reads and
    // rewrites the corpus) nor a base build may hold back the cheap delta
    // consolidations that keep each index below its segment ceiling.
    let in_flight = &scheduler.search_in_flight;
    // 3.8: with writes held back by L0 debt, the
    // Nodes and edge merges that make room for them go first. Only the first
    // base of a Building generation (an index a user just created and waits
    // for) still runs ahead of them; every other base build or activation
    // runs after them, and the opportunistic vector rebuilds wait for the
    // pressure to end (`CompactionBasis::under_write_pressure`). 3.7 ran a
    // corpus-sized vector rebuild in front of the L0 merge in every pass, and
    // a stall made the index look idle, which made that rebuild due.
    let pressure = write_pressure_now(snapshot);
    let write_pressure = pressure.is_some();
    if let Some(l0) = pressure {
        info!(
            namespace,
            ?trigger,
            l0,
            "write pressure: Nodes and edge merges run before search base builds; \
             opportunistic vector rebuilds wait"
        );
    }
    let mut applied = None;
    let first_deltas = {
        let _step = step_guard(scheduler, gate).await;
        run_scoped_pass(
            scheduler,
            PassScope::SearchDeltas,
            trigger,
            writer,
            snapshot,
            writer_health,
            namespace,
            metrics,
            cancel,
            in_flight,
            write_pressure,
        )
        .await
    };
    match first_deltas {
        Ok(CompactionPass::Cancelled) => return Ok(CompactionPass::Cancelled),
        Ok(pass @ CompactionPass::Applied { .. }) => applied = Some(pass),
        Ok(CompactionPass::Noop) => {}
        Err(error) => {
            warn!(namespace, ?trigger, scope = ?PassScope::SearchDeltas, %error, "search compaction pass failed");
        }
    }

    // The long passes — base builds/activations, then the Nodes and edge
    // merges — can take minutes on a large corpus. Delta runs keep landing
    // meanwhile, for every index the long passes are not consolidating
    // themselves: a delta installed under a base being built for the same
    // index would change the segment prefix the base replaces.
    let long_done = std::sync::atomic::AtomicBool::new(false);
    let wake = tokio::sync::Notify::new();
    let steps: &[PassScope] = if write_pressure {
        &[
            PassScope::FirstBuilds,
            PassScope::WithoutSearch,
            PassScope::SearchOnly,
        ]
    } else {
        &[PassScope::SearchOnly, PassScope::WithoutSearch]
    };
    let long = async {
        let mut search_applied = None;
        let mut full = None;
        scheduler.room_pass_begin();
        for &step in steps {
            let step_gate = step_guard(scheduler, gate).await;
            let result = run_scoped_pass(
                scheduler,
                step,
                trigger,
                writer,
                snapshot,
                writer_health,
                namespace,
                metrics,
                cancel,
                in_flight,
                write_pressure,
            )
            .await;
            drop(step_gate);
            if step == PassScope::WithoutSearch {
                scheduler.room_pass_end(matches!(result, Ok(CompactionPass::Applied { .. })));
                let cancelled = matches!(result, Ok(CompactionPass::Cancelled));
                full = Some(result);
                if cancelled {
                    break;
                }
                continue;
            }
            match result {
                Ok(CompactionPass::Cancelled) => {
                    full = Some(Ok(CompactionPass::Cancelled));
                    break;
                }
                Ok(pass @ CompactionPass::Applied { .. }) => {
                    search_applied.get_or_insert(pass);
                }
                Ok(CompactionPass::Noop) => {}
                Err(error) => {
                    // The next pass plans the remaining search work again; a
                    // persistent failure is reported by the periodic passes.
                    warn!(namespace, ?trigger, scope = ?step, %error, "search compaction pass failed");
                }
            }
        }
        // A pass cancelled before its Nodes and edge step leaves the clock.
        scheduler.room_pass_end(false);
        long_done.store(true, std::sync::atomic::Ordering::Release);
        wake.notify_one();
        full.unwrap_or(Ok(CompactionPass::Noop))
            .map(|full| match (search_applied, full) {
                (Some(applied), CompactionPass::Noop) => applied,
                (_, full) => full,
            })
    };
    let deltas = async {
        let mut delta_applied = None;
        loop {
            let _ = tokio::time::timeout(CONCURRENT_DELTA_INTERVAL, wake.notified()).await;
            if long_done.load(std::sync::atomic::Ordering::Acquire) || is_cancelled(cancel) {
                return delta_applied;
            }
            let step_gate = delta_step_guard(scheduler, gate).await;
            // The long steps may have ended while this one let a sweep in.
            if long_done.load(std::sync::atomic::Ordering::Acquire) || is_cancelled(cancel) {
                return delta_applied;
            }
            let result = run_scoped_pass(
                scheduler,
                PassScope::SearchDeltas,
                trigger,
                writer,
                snapshot,
                writer_health,
                namespace,
                metrics,
                cancel,
                in_flight,
                write_pressure,
            )
            .await;
            drop(step_gate);
            match result {
                Ok(pass @ CompactionPass::Applied { .. }) => delta_applied = Some(pass),
                Ok(CompactionPass::Cancelled) => return delta_applied,
                Ok(CompactionPass::Noop) => {}
                Err(error) => {
                    warn!(namespace, ?trigger, scope = ?PassScope::SearchDeltas, %error, "concurrent search delta pass failed");
                }
            }
        }
    };
    let (full, delta_applied) = tokio::join!(long, deltas);
    let full = full?;
    let pass = match (applied.or(delta_applied), full) {
        (_, CompactionPass::Cancelled) => return Ok(CompactionPass::Cancelled),
        (Some(applied), CompactionPass::Noop) => applied,
        (_, full) => full,
    };
    Ok(pass)
}

/// How soon after a namespace opens the first maintenance pass runs when
/// work is already due ([`resume_pass_due`]), instead of one maintenance
/// interval (300 s by default) later. With no writes there is no flush to
/// trigger it, so a base rebuild a restart interrupted (a native-filter
/// rebuild, a RaBitQ backfill, a `BUILDING` activation) or a full-text
/// re-analysis would otherwise wait out the whole first interval. Long
/// enough for the open itself (pre-open, warm-up) to settle first.
pub(crate) const RESUME_PASS_DELAY: std::time::Duration = std::time::Duration::from_secs(20);

/// Whether the published state already holds maintenance work: anything a
/// compaction pass would do, or a full-text index to re-analyse (pre-folding,
/// or with a pending `ALTER`). Metadata only.
pub(crate) fn resume_pass_due(snapshot: &SnapshotCell) -> bool {
    let pinned = snapshot.load();
    let manifest = &pinned.manifest().manifest;
    #[cfg(feature = "text-index")]
    let reanalysis_due = text_reanalysis_enabled()
        && manifest
            .text_indexes
            .iter()
            .any(|descriptor| descriptor.needs_reanalysis());
    #[cfg(not(feature = "text-index"))]
    let reanalysis_due = false;
    reanalysis_due || namidb_storage::compaction_due(manifest)
}

/// Disables the background analyzer migration of pre-folding full-text
/// indexes when set to `0`, `false` or `off`. Those indexes keep working
/// with their original analyzer either way. It also stops the rebuild an
/// `ALTER FULLTEXT INDEX` asks for, so such an ALTER is refused while it is
/// set (3.8).
#[cfg(feature = "text-index")]
pub(crate) const TEXT_REANALYSIS_ENV: &str = "NAMIDB_TEXT_REANALYSIS";

#[cfg(feature = "text-index")]
pub(crate) fn text_reanalysis_enabled() -> bool {
    !matches!(
        std::env::var(TEXT_REANALYSIS_ENV)
            .map(|value| value.trim().to_ascii_lowercase())
            .as_deref(),
        Ok("0" | "false" | "off" | "no")
    )
}

/// Consecutive failed re-analyses of one index after which this process
/// stops trying (until restart) and lets routine maintenance rebuild the
/// index with its original analyzer again. A lost race does not count: the
/// catch-up follows concurrent writes, so only an error or a change of the
/// index itself fails a re-analysis.
#[cfg(feature = "text-index")]
const TEXT_REANALYSIS_MAX_FAILURES: u32 = 5;

/// Catch-up rounds run without the writer lock before the last one runs
/// under it. Each round only covers the writes of the previous one, so the
/// locked round is short.
#[cfg(feature = "text-index")]
const TEXT_REANALYSIS_UNLOCKED_CATCH_UPS: usize = 3;

/// Retry delay after the `failures`-th failure.
#[cfg(feature = "text-index")]
fn text_reanalysis_backoff(failures: u32) -> std::time::Duration {
    const BASE: std::time::Duration = std::time::Duration::from_secs(60);
    const MAX: std::time::Duration = std::time::Duration::from_secs(60 * 60);
    BASE.saturating_mul(1u32 << failures.min(6)).min(MAX)
}

/// Per `(namespace, index)` failure count and earliest next attempt.
#[cfg(feature = "text-index")]
type TextReanalysisRetry = std::collections::HashMap<(String, String), (u32, Instant)>;

#[cfg(feature = "text-index")]
static TEXT_REANALYSIS_RETRY: std::sync::LazyLock<StdMutex<TextReanalysisRetry>> =
    std::sync::LazyLock::new(Default::default);

/// Re-analyses started, installed, failed, and failures that made this
/// process stop trying an index (`namidb_text_reanalysis_total`).
#[cfg(feature = "text-index")]
static TEXT_REANALYSIS_OUTCOMES: [std::sync::atomic::AtomicU64; 4] = [
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
];

#[cfg(feature = "text-index")]
#[derive(Clone, Copy)]
enum ReanalysisOutcome {
    Started = 0,
    Done = 1,
    Failed = 2,
    GaveUp = 3,
}

#[cfg(feature = "text-index")]
fn record_reanalysis_outcome(outcome: ReanalysisOutcome) {
    TEXT_REANALYSIS_OUTCOMES[outcome as usize].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

/// `(outcome, count)` of full-text re-analyses since start, for
/// `namidb_text_reanalysis_total{outcome}`.
#[cfg(feature = "text-index")]
pub(crate) fn text_reanalysis_counters() -> [(&'static str, u64); 4] {
    let load = |i: usize| TEXT_REANALYSIS_OUTCOMES[i].load(std::sync::atomic::Ordering::Relaxed);
    [
        ("started", load(0)),
        ("done", load(1)),
        ("failed", load(2)),
        ("gave_up", load(3)),
    ]
}

/// The `analyzerState` this process knows for full-text index `descriptor`
/// of `namespace` beyond what the manifest says (see
/// `namidb_query::show_indexes_rows_with`): `MIGRATION_OFF` while
/// `NAMIDB_TEXT_REANALYSIS=0` keeps a due re-analysis from running,
/// `MIGRATING` while it runs, `MIGRATION_FAILED` once it failed
/// [`TEXT_REANALYSIS_MAX_FAILURES`] times. `None` when no re-analysis is due
/// or it is simply waiting for its turn.
#[cfg(feature = "text-index")]
pub(crate) fn text_reanalysis_state(
    scheduler: &CompactionScheduler,
    namespace: &str,
    descriptor: &namidb_storage::manifest::TextIndexDescriptor,
) -> Option<&'static str> {
    text_reanalysis_state_with(scheduler, namespace, descriptor, text_reanalysis_enabled())
}

/// [`text_reanalysis_state`] with the `NAMIDB_TEXT_REANALYSIS` switch given.
#[cfg(feature = "text-index")]
fn text_reanalysis_state_with(
    scheduler: &CompactionScheduler,
    namespace: &str,
    descriptor: &namidb_storage::manifest::TextIndexDescriptor,
    enabled: bool,
) -> Option<&'static str> {
    if !descriptor.needs_reanalysis() {
        return None;
    }
    if !enabled {
        return Some("MIGRATION_OFF");
    }
    let running = scheduler
        .text_reanalysis
        .lock()
        .expect("text re-analysis slot poisoned")
        .as_ref()
        .is_some_and(|slot| slot.index.as_deref() == Some(descriptor.name.as_str()));
    if running {
        return Some("MIGRATING");
    }
    let given_up = TEXT_REANALYSIS_RETRY
        .lock()
        .expect("text re-analysis retry map poisoned")
        .get(&(namespace.to_owned(), descriptor.name.clone()))
        .is_some_and(|(failures, _)| *failures >= TEXT_REANALYSIS_MAX_FAILURES);
    given_up.then_some("MIGRATION_FAILED")
}

/// Forget the failures of `index`'s re-analysis in this process, so it is
/// tried again at once: an `ALTER FULLTEXT INDEX` asked for a new one.
#[cfg(feature = "text-index")]
pub(crate) fn reset_text_reanalysis_failures(namespace: &str, index: &str) {
    TEXT_REANALYSIS_RETRY
        .lock()
        .expect("text re-analysis retry map poisoned")
        .remove(&(namespace.to_owned(), index.to_owned()));
}

/// Releases [`CompactionScheduler::text_reanalysis`] however the task ends.
#[cfg(feature = "text-index")]
struct TextReanalysisLease(Arc<CompactionScheduler>);

#[cfg(feature = "text-index")]
impl Drop for TextReanalysisLease {
    fn drop(&mut self) {
        *self
            .0
            .text_reanalysis
            .lock()
            .expect("text re-analysis slot poisoned") = None;
    }
}

/// Start rebuilding one full-text index of `namespace` with its re-analysis
/// target (the accent-folding analyzer for a pre-folding index, or the
/// analyzer an `ALTER FULLTEXT INDEX` asked for), unless one is already
/// running or none is due.
///
/// The rebuild reads the whole corpus and can take most of an hour on a
/// large index, so it runs in a task of its own beside the compaction
/// worker: L0 merges, delta consolidations and other base builds go on
/// meanwhile, and the orphan sweep keeps its outputs through
/// [`CompactionScheduler::sweep_options`]. The index keeps serving with its
/// old analyzer until the new base and the catch-up of the writes made
/// during the build install together (see
/// `namidb_storage::PreparedTextReanalysis`).
#[cfg(feature = "text-index")]
pub(crate) fn maybe_start_text_reanalysis(
    scheduler: &Arc<CompactionScheduler>,
    writer: &Arc<Mutex<WriterSession>>,
    snapshot: &Arc<SnapshotCell>,
    writer_health: &Arc<WriterHealth>,
    namespace: &str,
    cancel: Option<watch::Receiver<bool>>,
) -> Option<JoinHandle<()>> {
    if !text_reanalysis_enabled() || is_cancelled(cancel.as_ref()) {
        return None;
    }
    // Cheap check on the published snapshot first: most namespaces have no
    // index waiting for one, and this runs on every maintenance tick.
    let any_due = snapshot
        .load()
        .manifest()
        .manifest
        .text_indexes
        .iter()
        .any(|descriptor| descriptor.needs_reanalysis());
    if !any_due {
        return None;
    }
    {
        let mut slot = scheduler
            .text_reanalysis
            .lock()
            .expect("text re-analysis slot poisoned");
        if slot.is_some() {
            return None;
        }
        *slot = Some(TextReanalysisSlot {
            index: None,
            prefix: 0,
            started: StartedAt::now(),
        });
    }
    let lease = TextReanalysisLease(Arc::clone(scheduler));
    let writer = Arc::clone(writer);
    let snapshot = Arc::clone(snapshot);
    let writer_health = Arc::clone(writer_health);
    let namespace = namespace.to_owned();
    Some(tokio::spawn(async move {
        let _lease = lease;
        let work = run_text_reanalysis(&_lease.0, &writer, &snapshot, &writer_health, &namespace);
        match cancel {
            Some(mut cancel) => {
                tokio::select! {
                    biased;
                    _ = cancel.wait_for(|cancelled| *cancelled) => {
                        info!(namespace, "full-text re-analysis stopped: namespace closing");
                    }
                    () = work => {}
                }
            }
            None => work.await,
        }
    }))
}

/// Body of the task [`maybe_start_text_reanalysis`] spawns.
#[cfg(feature = "text-index")]
async fn run_text_reanalysis(
    scheduler: &CompactionScheduler,
    writer: &Mutex<WriterSession>,
    snapshot: &SnapshotCell,
    writer_health: &WriterHealth,
    namespace: &str,
) {
    // The catch-up reads the basis documents, so hold the retention horizon
    // at the basis for the whole rebuild.
    let (basis, _pin) = {
        let guard = writer.lock().await;
        let basis = guard.compaction_basis();
        let pin = snapshot.pin_version(basis.manifest_version());
        (basis, pin)
    };
    let now = Instant::now();
    let candidate = {
        let retry = TEXT_REANALYSIS_RETRY
            .lock()
            .expect("text re-analysis retry map poisoned");
        basis.reanalysis_text_indexes().into_iter().find(|index| {
            retry
                .get(&(namespace.to_owned(), index.clone()))
                .is_none_or(|(failures, next)| {
                    *failures < TEXT_REANALYSIS_MAX_FAILURES && *next <= now
                })
        })
    };
    let Some(index) = candidate else {
        return;
    };
    let prefix = basis
        .base_manifest()
        .search_lsm
        .iter()
        .find(|state| {
            state.kind == namidb_storage::search_lsm::SearchLsmKind::Text
                && state.index_name == index
        })
        .map_or(0, |state| state.segments.len());
    if let Some(slot) = scheduler
        .text_reanalysis
        .lock()
        .expect("text re-analysis slot poisoned")
        .as_mut()
    {
        slot.index = Some(index.clone());
        slot.prefix = prefix;
    }
    let key = (namespace.to_owned(), index.clone());
    let record_failure = |error: &namidb_storage::Error| {
        let mut retry = TEXT_REANALYSIS_RETRY
            .lock()
            .expect("text re-analysis retry map poisoned");
        let entry = retry.entry(key.clone()).or_insert((0, Instant::now()));
        entry.1 = Instant::now() + text_reanalysis_backoff(entry.0);
        entry.0 = entry.0.saturating_add(1);
        record_reanalysis_outcome(ReanalysisOutcome::Failed);
        if entry.0 >= TEXT_REANALYSIS_MAX_FAILURES {
            record_reanalysis_outcome(ReanalysisOutcome::GaveUp);
            error!(
                namespace,
                index = %index,
                failures = entry.0,
                %error,
                "full-text re-analysis failed repeatedly; the index keeps its original \
                 analyzer until the next restart"
            );
        } else {
            warn!(namespace, index = %index, %error, "full-text re-analysis failed; will retry");
        }
    };
    let target = basis
        .base_manifest()
        .text_indexes
        .iter()
        .find(|descriptor| descriptor.name == index)
        .and_then(|descriptor| descriptor.reanalysis_target())
        .map_or("?", |target| target.as_str());
    info!(namespace, index = %index, target, "rebuilding full-text index with a new analyzer");
    record_reanalysis_outcome(ReanalysisOutcome::Started);
    let started = Instant::now();
    let prepared = match basis.prepare_text_reanalysis(&index).await {
        Ok(Some(prepared)) => prepared,
        Ok(None) => return,
        // Stopped, not failed: the next start continues (from its durable
        // checkpoint when it wrote one) without a backoff.
        Err(namidb_storage::Error::Cancelled) => {
            info!(namespace, index = %index, "full-text re-analysis stopped before its install");
            return;
        }
        Err(error) => {
            record_failure(&error);
            return;
        }
    };
    drop(basis);
    if prepared.resumed() {
        info!(
            namespace,
            index = %index,
            basis_version = prepared.base_version(),
            "full-text re-analysis resumed from its durable checkpoint"
        );
    }
    // The durable checkpoint job of the base build: an install deletes it;
    // an abandoned rebuild deletes it here (see `namidb_storage::search_build`).
    let build_job = prepared.build_job();
    let (result, uploaded) =
        catch_up_and_install(prepared, writer, snapshot, writer_health, namespace).await;
    if let Some(job) = build_job {
        let discard = match &result {
            Ok(()) => false,
            // The generation was re-signed, or an ALTER changed the target:
            // the job's key no longer applies.
            Err(TextReanalysisEnd::Restart(_) | TextReanalysisEnd::Superseded(_)) => true,
            // A lost race or a transient failure keeps the job: the retry
            // resumes it (its scan is complete, so only the final merge and
            // the catch-up run again). A broken job is dropped.
            Err(TextReanalysisEnd::Failed(error)) => {
                namidb_storage::search_build::resume_failure_is_permanent(error)
            }
        };
        if discard {
            job.discard().await;
        }
    }
    match &result {
        Ok(()) => {
            TEXT_REANALYSIS_RETRY
                .lock()
                .expect("text re-analysis retry map poisoned")
                .remove(&key);
            record_reanalysis_outcome(ReanalysisOutcome::Done);
            info!(
                namespace,
                index = %index,
                target,
                elapsed_ms = started.elapsed().as_millis() as u64,
                "full-text index now uses its new analyzer"
            );
        }
        Err(TextReanalysisEnd::Restart(error)) => info!(
            namespace,
            index = %index,
            %error,
            "full-text re-analysis restarts: a property index or constraint changed the \
             index's native filters while it was being rebuilt"
        ),
        Err(TextReanalysisEnd::Superseded(error)) => info!(
            namespace,
            index = %index,
            %error,
            "full-text re-analysis superseded: an ALTER FULLTEXT INDEX changed the index's \
             analyzer while it was being rebuilt"
        ),
        Err(TextReanalysisEnd::Failed(error)) => record_failure(error),
    }
    // Uploads the manifest does not reference now (a refused install, or
    // superseded catch-up attempts) are this task's alone: delete them.
    if !uploaded.is_empty() {
        let discard = {
            let guard = writer.lock().await;
            let live = namidb_storage::manifest_object_paths(guard.current_manifest());
            let unreferenced: Vec<String> = uploaded
                .into_iter()
                .filter(|path| !live.contains(path))
                .collect();
            (!unreferenced.is_empty()).then(|| {
                let manifest_store = guard.manifest_store();
                (
                    manifest_store.store().clone(),
                    manifest_store
                        .paths()
                        .namespace_prefix()
                        .as_ref()
                        .to_string(),
                    unreferenced,
                )
            })
        };
        if let Some((store, prefix, unreferenced)) = discard {
            discard_unreferenced_uploads(&store, &prefix, unreferenced, namespace).await;
        }
    }
}

/// Catch the prepared rebuild up with the writes made since its basis and
/// install it. Returns the outcome and every object the rebuild uploaded.
///
/// Catch-up rounds run without the writer lock while writes keep landing;
/// the last one runs under it, so the install covers the last of them. Each
/// round only re-tokenizes what landed during the previous one.
#[cfg(feature = "text-index")]
async fn catch_up_and_install(
    mut prepared: namidb_storage::PreparedTextReanalysis,
    writer: &Mutex<WriterSession>,
    snapshot: &SnapshotCell,
    writer_health: &WriterHealth,
    namespace: &str,
) -> (Result<(), TextReanalysisEnd>, Vec<String>) {
    // An abandoned rebuild, and whether it was abandoned only because a
    // filter DDL re-signed the generation (see `TextReanalysisEnd`).
    let abandon = |error: namidb_storage::Error,
                   prepared: &namidb_storage::PreparedTextReanalysis,
                   manifest: &namidb_storage::manifest::Manifest| {
        let end = if matches!(error, namidb_storage::Error::Precondition(_))
            && prepared.outrun_by_filter_resign(manifest)
        {
            TextReanalysisEnd::Restart(error)
        } else {
            superseded_or_failed(error, prepared.index_name(), prepared.target(), manifest)
        };
        (Err(end), prepared.uploaded_object_paths())
    };
    for round in 0..=TEXT_REANALYSIS_UNLOCKED_CATCH_UPS {
        let mut guard = writer.lock().await;
        let caught_up = match prepared.caught_up_with(guard.current_manifest()) {
            Ok(caught_up) => caught_up,
            Err(error) => return abandon(error, &prepared, guard.current_manifest()),
        };
        if !caught_up {
            let current = guard.compaction_basis();
            if round < TEXT_REANALYSIS_UNLOCKED_CATCH_UPS {
                drop(guard);
                if let Err(error) = current.catch_up_text_reanalysis(&mut prepared).await {
                    return abandon(error, &prepared, current.base_manifest());
                }
                continue;
            }
            if let Err(error) = current.catch_up_text_reanalysis(&mut prepared).await {
                return abandon(error, &prepared, current.base_manifest());
            }
        }
        let uploaded = prepared.uploaded_object_paths();
        let (index_name, target) = (prepared.index_name().to_owned(), prepared.target());
        let result = guard.install_text_reanalysis(prepared).await;
        match &result {
            Ok(_) => snapshot.store(guard.owned_snapshot()),
            Err(namidb_storage::Error::Precondition(_)) => {}
            Err(error) => {
                recovery::recover_writer_if_needed(
                    &mut guard,
                    snapshot,
                    writer_health,
                    namespace,
                    error,
                )
                .await;
            }
        }
        return (
            result.map(|_| ()).map_err(|error| {
                superseded_or_failed(error, &index_name, target, guard.current_manifest())
            }),
            uploaded,
        );
    }
    unreachable!("the last catch-up round always installs or fails")
}

/// A refused re-analysis of `index` toward `target` is superseded, not
/// failed, when `manifest` no longer asks for that target: an ALTER changed
/// (or cancelled) it, or the index was dropped.
#[cfg(feature = "text-index")]
fn superseded_or_failed(
    error: namidb_storage::Error,
    index: &str,
    target: namidb_storage::text::TextAnalyzer,
    manifest: &namidb_storage::manifest::Manifest,
) -> TextReanalysisEnd {
    let still_wanted = manifest
        .text_indexes
        .iter()
        .find(|descriptor| descriptor.name == index)
        .and_then(|descriptor| descriptor.reanalysis_target())
        == Some(target);
    if matches!(error, namidb_storage::Error::Precondition(_)) && !still_wanted {
        TextReanalysisEnd::Superseded(error)
    } else {
        TextReanalysisEnd::Failed(error)
    }
}

/// How a re-analysis that did not install ended.
#[cfg(feature = "text-index")]
enum TextReanalysisEnd {
    /// A property-index or constraint DDL re-signed the generation for a
    /// new native-filter set while the base was being built. Not a failure:
    /// the next attempt starts from the re-signed generation and its base
    /// carries the new filter, which also settles the filter rebuild.
    Restart(namidb_storage::Error),
    /// The index no longer asks for this target: an `ALTER FULLTEXT INDEX`
    /// changed or cancelled it, or the index was dropped. Not a failure; the
    /// next attempt (if any) targets what the index asks for now.
    Superseded(namidb_storage::Error),
    Failed(namidb_storage::Error),
}

/// Search indexes a long pass is building a base for, with the segment prefix
/// that base replaces.
type SearchKeys =
    std::collections::HashMap<(namidb_storage::search_lsm::SearchLsmKind, String), usize>;

/// How often delta consolidations run while a long pass is in flight.
const CONCURRENT_DELTA_INTERVAL: std::time::Duration = std::time::Duration::from_secs(5);

/// Releases the search indexes a pass registered as in flight.
struct InFlightSearch<'a> {
    set: &'a StdMutex<SearchKeys>,
    keys: Vec<((namidb_storage::search_lsm::SearchLsmKind, String), usize)>,
}

impl Drop for InFlightSearch<'_> {
    fn drop(&mut self) {
        let mut set = self.set.lock().expect("in-flight search set poisoned");
        for (key, _) in &self.keys {
            set.remove(key);
        }
    }
}

/// Which part of the namespace one pass consolidates.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PassScope {
    /// Search-LSM delta runs only (`CompactionBasis::prepare_search_deltas`).
    SearchDeltas,
    /// Search-LSM base builds and Building activations
    /// (`CompactionBasis::prepare_search_bases`); delta runs keep running in
    /// their own passes meanwhile.
    SearchOnly,
    /// Nodes and edges (`CompactionBasis::prepare_without_search`); the
    /// search passes above already ran.
    WithoutSearch,
    /// 3.8: [`Self::SearchOnly`] for the first base of Building
    /// generations only, run by the first-build lane beside the worker.
    #[cfg_attr(
        not(any(feature = "vector-index", feature = "text-index")),
        allow(dead_code)
    )]
    FirstBuilds,
}

#[allow(clippy::too_many_arguments)]
async fn run_scoped_pass(
    scheduler: &CompactionScheduler,
    scope: PassScope,
    trigger: CompactionTrigger,
    writer: &Mutex<WriterSession>,
    snapshot: &SnapshotCell,
    writer_health: &WriterHealth,
    namespace: &str,
    metrics: &Metrics,
    cancel: Option<&watch::Receiver<bool>>,
    in_flight: &StdMutex<SearchKeys>,
    write_pressure: bool,
) -> namidb_storage::Result<CompactionPass> {
    // The worker's Nodes merge, from before its basis to its install, and
    // the lane's base install wait for each other.
    let nodes_merge = if scope == PassScope::WithoutSearch {
        match scheduler
            .begin_nodes_merge(|| write_pressure_now(snapshot).is_some(), cancel)
            .await
        {
            Some(merge) => Some(merge),
            None => {
                metrics.observe_compaction_result(trigger, CompactionStatus::Cancelled, 0, 0, 0, 0);
                return Ok(CompactionPass::Cancelled);
            }
        }
    } else {
        None
    };
    // Registered from before the basis to after the install or the discard
    // of the uploads (it drops last): a periodic sweep beside this step
    // keeps its basis and everything it uploads.
    let step = scheduler.enter_step();
    let basis = {
        let wait_started = Instant::now();
        let writer = writer.lock().await;
        metrics.observe_writer_lock(
            WriterLockKind::CompactionBasis,
            wait_started.elapsed(),
            true,
        );
        let _hold = metrics.writer_hold(WriterLockKind::CompactionBasis);
        if is_cancelled(cancel) {
            metrics.observe_compaction_result(trigger, CompactionStatus::Cancelled, 0, 0, 0, 0);
            return Ok(CompactionPass::Cancelled);
        }
        let basis = writer
            .compaction_basis()
            .under_write_pressure(write_pressure);
        step.took_basis(basis.base_manifest().version);
        if let Some(merge) = &nodes_merge {
            merge.captured(basis.base_manifest());
        }
        basis
    };
    // A search pass leaves alone the segment prefix another in-flight pass is
    // building a base over; a SearchOnly pass registers its own for the delta
    // passes that run while it builds.
    // A base pass protects, plans and registers under one lock of the set,
    // so two base passes (the worker's and the first-build lane's) never
    // plan the same base.
    let (basis, _in_flight_guard) = match scope {
        PassScope::WithoutSearch => (basis, None),
        PassScope::SearchDeltas | PassScope::SearchOnly | PassScope::FirstBuilds => {
            let mut set = in_flight.lock().expect("in-flight search set poisoned");
            let mut protected = set.clone();
            for (key, prefix) in scheduler.reanalysis_protected(&basis, namespace) {
                protected.entry(key).or_insert(prefix);
            }
            if scope == PassScope::FirstBuilds {
                // Only the first base of a Building generation: every
                // other generation is left to the worker.
                for state in &basis.base_manifest().search_lsm {
                    if state.status != namidb_storage::search_lsm::SearchLsmStatus::Building {
                        protected
                            .entry((state.kind, state.index_name.clone()))
                            .or_insert(0);
                    }
                }
            }
            let basis = basis.protecting_search_prefixes(protected);
            let guard = (scope != PassScope::SearchDeltas).then(|| {
                let keys = basis.planned_search_bases();
                set.extend(keys.iter().cloned());
                InFlightSearch {
                    set: in_flight,
                    keys,
                }
            });
            (basis, guard)
        }
    };

    let l0_before = basis.max_l0_bucket_len();
    let due = match scope {
        PassScope::SearchDeltas => basis.search_delta_compaction_due(),
        PassScope::SearchOnly | PassScope::FirstBuilds => !basis.planned_search_bases().is_empty(),
        PassScope::WithoutSearch => basis.needs_compaction(),
    };
    if !due {
        if scope != PassScope::WithoutSearch {
            // Not a pass of its own for the metrics: the full pass follows.
            return Ok(CompactionPass::Noop);
        }
        metrics.observe_compaction_result(
            trigger,
            CompactionStatus::Noop,
            l0_before,
            l0_before,
            0,
            0,
        );
        return Ok(CompactionPass::Noop);
    }
    // Without write pressure, a Nodes merge waits for this first base.
    let _lane_build = (scope == PassScope::FirstBuilds).then(|| scheduler.lane_build());

    // A long pass started at the memory ceiling would only add its working
    // set to what the governor is already trying to give back.
    if scope != PassScope::SearchDeltas && compaction_start_deferred() {
        metrics.observe_compaction_result(
            trigger,
            CompactionStatus::Deferred,
            l0_before,
            l0_before,
            0,
            0,
        );
        info!(
            namespace,
            ?trigger,
            ?scope,
            "memory pressure: deferring a compaction pass"
        );
        return Ok(CompactionPass::Noop);
    }

    // Storage moves the synchronous node/edge merges and Vamana/BM25 builds
    // to Tokio's blocking pool; this outer future retains async object-store
    // I/O without monopolising a reactor thread.
    let schema = basis.schema().clone();
    let prepare_started = Instant::now();
    let in_flight_prepare =
        (scope != PassScope::SearchDeltas).then(|| scheduler.enter_long_prepare());
    let prepared = match scope {
        PassScope::SearchDeltas => basis.prepare_search_deltas(&schema).await,
        PassScope::SearchOnly | PassScope::FirstBuilds => basis.prepare_search_bases(&schema).await,
        PassScope::WithoutSearch => basis.prepare_without_search(&schema).await,
    };
    drop(in_flight_prepare);
    let prepared = match prepared {
        Err(namidb_storage::Error::MemoryLimit) => {
            // The memory gate stopped the merge at the ceiling and it gave
            // its memory back. Plan smaller merges until one completes; the
            // next trigger retries.
            metrics.observe_compaction_phase(
                trigger,
                CompactionPhase::Prepare,
                prepare_started.elapsed(),
            );
            metrics.observe_compaction_result(
                trigger,
                CompactionStatus::Deferred,
                l0_before,
                l0_before,
                0,
                0,
            );
            namidb_storage::compact::note_compaction_memory_deferral();
            warn!(
                namespace,
                ?trigger,
                ?scope,
                max_l0_inputs = namidb_storage::compact::max_l0_inputs(),
                "memory pressure: compaction pass deferred at the memory ceiling"
            );
            return Ok(CompactionPass::Noop);
        }
        Ok(prepared) => {
            metrics.observe_compaction_phase(
                trigger,
                CompactionPhase::Prepare,
                prepare_started.elapsed(),
            );
            prepared
        }
        Err(error) => {
            metrics.observe_compaction_phase(
                trigger,
                CompactionPhase::Prepare,
                prepare_started.elapsed(),
            );
            metrics.observe_compaction_result(
                trigger,
                CompactionStatus::PrepareError,
                l0_before,
                l0_before,
                0,
                0,
            );
            return Err(error);
        }
    };
    if is_cancelled(cancel) {
        metrics.observe_compaction_result(
            trigger,
            CompactionStatus::Cancelled,
            l0_before,
            l0_before,
            0,
            0,
        );
        return Ok(CompactionPass::Cancelled);
    }

    // What this prepare uploaded, computed off-lock. Anything the basis
    // manifest references is manifest history, not ours to discard, whatever
    // `uploaded_object_paths` reports.
    let uploaded: Vec<String> = {
        let uploaded = prepared.uploaded_object_paths();
        if uploaded.is_empty() {
            uploaded
        } else {
            let base = namidb_storage::manifest_object_paths(basis.base_manifest());
            uploaded
                .into_iter()
                .filter(|path| !base.contains(path))
                .collect()
        }
    };

    // A first-build lane base installs after a Nodes merge in flight that
    // captured its generation as Building.
    let _lane_install = if scope == PassScope::FirstBuilds {
        let keys: Vec<_> = basis
            .planned_search_bases()
            .into_iter()
            .map(|(key, _)| key)
            .collect();
        match scheduler.lane_install_slot(&keys, cancel).await {
            Some(slot) => Some(slot),
            None => {
                metrics.observe_compaction_result(
                    trigger,
                    CompactionStatus::Cancelled,
                    l0_before,
                    l0_before,
                    0,
                    0,
                );
                return Ok(CompactionPass::Cancelled);
            }
        }
    } else {
        None
    };

    // A long prepare may make foreground tasks runnable. Yield before joining
    // the FIFO writer queue so already-ready client work gets a chance to
    // enqueue; once acquired, only manifest validation/CAS runs under it.
    tokio::task::yield_now().await;
    let install_wait_started = Instant::now();
    let mut writer = writer.lock().await;
    let install_wait = install_wait_started.elapsed();
    metrics.observe_writer_lock(WriterLockKind::CompactionInstall, install_wait, true);
    metrics.observe_compaction_phase(trigger, CompactionPhase::InstallWait, install_wait);
    let install_hold = metrics.writer_hold(WriterLockKind::CompactionInstall);
    if is_cancelled(cancel) {
        metrics.observe_compaction_result(
            trigger,
            CompactionStatus::Cancelled,
            l0_before,
            writer.max_l0_bucket_len(),
            0,
            0,
        );
        return Ok(CompactionPass::Cancelled);
    }

    let install_started = Instant::now();
    let install = writer.install_prepared_compaction(prepared).await;

    // Uploads the manifest does not reference after the install: everything
    // on a lost precondition (refused before the CAS), or the part of the
    // plan an applied install dropped. Both outcomes leave the manifest
    // referencing exactly what was installed, and only this prepare knows
    // these paths, so nothing can reference them later. Any other error is
    // ambiguous (the CAS may have landed): leave the uploads to the janitor.
    // Not done inside `install_prepared` itself, whose callers may install a
    // cloned plan again.
    let discard = match &install {
        Ok(_) | Err(namidb_storage::Error::Precondition(_)) if !uploaded.is_empty() => {
            let live = namidb_storage::manifest_object_paths(writer.current_manifest());
            let unreferenced: Vec<String> = uploaded
                .into_iter()
                .filter(|path| !live.contains(path))
                .collect();
            (!unreferenced.is_empty()).then(|| {
                let manifest_store = writer.manifest_store();
                (
                    manifest_store.store().clone(),
                    manifest_store
                        .paths()
                        .namespace_prefix()
                        .as_ref()
                        .to_string(),
                    unreferenced,
                )
            })
        }
        _ => None,
    };

    let result = match install {
        Ok(outcome) => {
            let l0_after = writer.max_l0_bucket_len();
            let status = if outcome.source_ssts_removed > 0 {
                snapshot.store(writer.owned_snapshot());
                CompactionStatus::Applied
            } else {
                CompactionStatus::Noop
            };
            metrics.observe_compaction_result(
                trigger,
                status,
                l0_before,
                l0_after,
                outcome.source_ssts_removed,
                outcome.new_ssts_written,
            );
            metrics.observe_compaction_phase(
                trigger,
                CompactionPhase::InstallHold,
                install_started.elapsed(),
            );
            if scope == PassScope::WithoutSearch {
                namidb_storage::compact::note_compaction_completed();
            }
            if outcome.source_ssts_removed > 0 {
                Ok(CompactionPass::Applied {
                    outcome: Box::new(outcome),
                    l0_before,
                    l0_after,
                })
            } else {
                Ok(CompactionPass::Noop)
            }
        }
        Err(error) => {
            let status = if matches!(error, namidb_storage::Error::Precondition(_)) {
                // A competing compaction won the install race. Its result is
                // already current; the abandoned immutable outputs are swept.
                CompactionStatus::Stale
            } else {
                CompactionStatus::InstallError
            };
            let l0_after = writer.max_l0_bucket_len();
            metrics.observe_compaction_result(trigger, status, l0_before, l0_after, 0, 0);
            if !is_cancelled(cancel) {
                recovery::recover_writer_if_needed(
                    &mut writer,
                    snapshot,
                    writer_health,
                    namespace,
                    &error,
                )
                .await;
            }
            // Recovery (not just manifest CAS) runs while this writer guard is
            // held. Include it so the metric reports the foreground-visible
            // critical section instead of understating S3 failure stalls.
            metrics.observe_compaction_phase(
                trigger,
                CompactionPhase::InstallHold,
                install_started.elapsed(),
            );
            Err(error)
        }
    };
    drop(install_hold);
    drop(writer);
    // Still under this pass's compaction guard and registered as in flight,
    // so a sweep neither lists under the gate nor deletes these beside the
    // step; the deletes run off the writer lock.
    if let Some((store, prefix, unreferenced)) = discard {
        discard_unreferenced_uploads(&store, &prefix, unreferenced, namespace).await;
    }
    drop(step);
    result
}

/// Counts one long prepare in [`CompactionScheduler::long_prepares`] for its
/// lifetime.
pub(crate) struct LongPrepare<'a>(&'a std::sync::atomic::AtomicUsize);

impl Drop for LongPrepare<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
    }
}

/// Whether a long compaction pass should not start now: the maintenance
/// memory gate is on and the process is at its memory ceiling.
fn compaction_start_deferred() -> bool {
    namidb_storage::background::memory_gate_enabled()
        && namidb_storage::background::memory_pressure()
            == namidb_storage::background::MemoryPressure::Ceiling
}

fn is_cancelled(cancel: Option<&watch::Receiver<bool>>) -> bool {
    cancel.is_some_and(|receiver| *receiver.borrow())
}

/// Whether `error` comes from a task the runtime cancelled (a store call's
/// blocking task dropped while the runtime shuts down), at any depth of its
/// source chain.
fn cancelled_by_runtime_shutdown(error: &namidb_storage::Error) -> bool {
    let mut current: Option<&(dyn std::error::Error + 'static)> = Some(error);
    while let Some(cause) = current {
        if cause
            .downcast_ref::<tokio::task::JoinError>()
            .is_some_and(tokio::task::JoinError::is_cancelled)
        {
            return true;
        }
        current = cause.source();
    }
    false
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Arc;
    use std::time::Duration;

    use async_trait::async_trait;
    use namidb_core::{NodeId, Schema, Value};
    use namidb_storage::{NodeWriteRecord, WriterSession};
    use object_store::ObjectStore;
    use tokio::sync::Notify;

    use super::*;
    use crate::AppState;

    /// Blocks the first compaction SST GET on an explicit barrier. WAL,
    /// manifest, and flush traffic passes through immediately.
    #[derive(Debug)]
    struct BlockFirstSstGet {
        inner: Arc<dyn ObjectStore>,
        should_block: AtomicBool,
        started: Notify,
        release: Notify,
    }

    impl std::fmt::Display for BlockFirstSstGet {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            write!(f, "BlockFirstSstGet({})", self.inner)
        }
    }

    #[async_trait]
    impl ObjectStore for BlockFirstSstGet {
        async fn put_opts(
            &self,
            location: &object_store::path::Path,
            payload: object_store::PutPayload,
            opts: object_store::PutOptions,
        ) -> object_store::Result<object_store::PutResult> {
            self.inner.put_opts(location, payload, opts).await
        }

        async fn put_multipart_opts(
            &self,
            location: &object_store::path::Path,
            opts: object_store::PutMultipartOptions,
        ) -> object_store::Result<Box<dyn object_store::MultipartUpload>> {
            self.inner.put_multipart_opts(location, opts).await
        }

        async fn get_opts(
            &self,
            location: &object_store::path::Path,
            options: object_store::GetOptions,
        ) -> object_store::Result<object_store::GetResult> {
            if location.as_ref().contains("/sst/")
                && self.should_block.swap(false, Ordering::SeqCst)
            {
                self.started.notify_one();
                self.release.notified().await;
            }
            self.inner.get_opts(location, options).await
        }

        fn list(
            &self,
            prefix: Option<&object_store::path::Path>,
        ) -> futures::stream::BoxStream<'static, object_store::Result<object_store::ObjectMeta>>
        {
            self.inner.list(prefix)
        }

        async fn list_with_delimiter(
            &self,
            prefix: Option<&object_store::path::Path>,
        ) -> object_store::Result<object_store::ListResult> {
            self.inner.list_with_delimiter(prefix).await
        }

        async fn copy_opts(
            &self,
            from: &object_store::path::Path,
            to: &object_store::path::Path,
            options: object_store::CopyOptions,
        ) -> object_store::Result<()> {
            self.inner.copy_opts(from, to, options).await
        }

        fn delete_stream(
            &self,
            locations: futures::stream::BoxStream<
                'static,
                object_store::Result<object_store::path::Path>,
            >,
        ) -> futures::stream::BoxStream<'static, object_store::Result<object_store::path::Path>>
        {
            self.inner.delete_stream(locations)
        }
    }

    fn record(name: &str) -> NodeWriteRecord {
        NodeWriteRecord {
            properties: BTreeMap::from([("name".into(), Value::Str(name.into()))]),
            schema_version: 0,
            labels: vec![],
        }
    }

    async fn commit_and_flush(state: &AppState, id: NodeId, name: &str) {
        let mut writer = state.writer.lock().await;
        writer
            .upsert_node("Person", id, &record(name))
            .expect("stage node");
        writer.commit_batch().await.expect("commit node");
        writer.flush(Schema::empty()).await.expect("flush node");
        state.snapshot.store(writer.owned_snapshot());
    }

    fn request_for_state(
        state: &AppState,
        scheduler: &Arc<CompactionScheduler>,
        trigger: CompactionTrigger,
    ) -> Option<JoinHandle<()>> {
        request_compaction(
            scheduler,
            trigger,
            &state.writer,
            &state.snapshot,
            &state.writer_health,
            &state.namespace,
            &state.metrics,
            None,
        )
    }

    /// A pre-folding full-text index is re-analysed in a task beside the
    /// compaction worker: while the rebuild is held inside its corpus read,
    /// flushes keep landing, the worker still merges the L0 backlog, the
    /// legacy index keeps serving (no routine base rebuild of it), and the
    /// sweep keeps objects younger than the rebuild. When the rebuild is
    /// released, the writes made meanwhile are caught up and installed with
    /// it, and the slot is released.
    #[cfg(feature = "text-index")]
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn text_reanalysis_runs_beside_compaction_and_catches_up() {
        use namidb_storage::manifest::TextIndexDescriptor;
        use namidb_storage::text::{parse_query_with, TextAnalyzer};

        let (_unused, paths) =
            namidb_storage::parse_uri("memory://text-reanalysis-beside").unwrap();
        let blocking_store = Arc::new(BlockFirstSstGet {
            inner: Arc::new(object_store::memory::InMemory::new()),
            should_block: AtomicBool::new(false),
            started: Notify::new(),
            release: Notify::new(),
        });
        let store: Arc<dyn ObjectStore> = blocking_store.clone();
        let mut writer = WriterSession::open(store, paths).await.unwrap();
        writer
            .register_text_index(
                TextIndexDescriptor {
                    analyzer: None,
                    ..TextIndexDescriptor::new("doc_ft".into(), "Doc".into(), vec!["body".into()])
                },
                false,
            )
            .await
            .unwrap();
        let body = |text: &str| NodeWriteRecord {
            properties: BTreeMap::from([("body".into(), Value::Str(text.into()))]),
            schema_version: 0,
            labels: vec![],
        };
        for n in 0..20 {
            writer
                .upsert_node(
                    "Doc",
                    NodeId::new(),
                    &body(&format!("la pensión número {n}")),
                )
                .unwrap();
        }
        writer.commit_batch().await.unwrap();
        writer.flush(Schema::empty()).await.unwrap();
        writer.compact_l0(&Schema::empty()).await.unwrap();
        let state = AppState::new(writer, None, "text-reanalysis-beside".into());
        {
            let writer = state.writer.lock().await;
            state.snapshot.store(writer.owned_snapshot());
        }
        let analyzer = |state: &AppState| {
            let state = state.clone();
            async move {
                state
                    .writer
                    .lock()
                    .await
                    .current_manifest()
                    .text_indexes
                    .iter()
                    .find(|descriptor| descriptor.name == "doc_ft")
                    .and_then(|descriptor| descriptor.analyzer)
            }
        };
        assert_eq!(analyzer(&state).await, None);

        // Hold the rebuild at its first corpus read.
        blocking_store.should_block.store(true, Ordering::SeqCst);
        let scheduler = Arc::clone(&state.compaction_scheduler);
        let reanalysis = maybe_start_text_reanalysis(
            &scheduler,
            &state.writer,
            &state.snapshot,
            &state.writer_health,
            &state.namespace,
            None,
        )
        .expect("a legacy index starts a re-analysis");
        tokio::time::timeout(Duration::from_secs(10), blocking_store.started.notified())
            .await
            .expect("the re-analysis reaches its corpus read");
        assert!(
            maybe_start_text_reanalysis(
                &scheduler,
                &state.writer,
                &state.snapshot,
                &state.writer_health,
                &state.namespace,
                None,
            )
            .is_none(),
            "one re-analysis per namespace"
        );
        let swept = scheduler.sweep_options(SweepOptions {
            min_age: Duration::ZERO,
            ..SweepSettings::default().options(0)
        });
        assert!(swept.min_age >= TEXT_REANALYSIS_SWEEP_MARGIN);

        // Writes keep landing: an L0 backlog, and a new indexed document.
        for n in 0..4 {
            commit_and_flush(&state, NodeId::new(), &format!("p{n}")).await;
        }
        let fresh = NodeId::new();
        {
            let mut writer = state.writer.lock().await;
            writer
                .upsert_node("Doc", fresh, &body("Jubilación anticipada"))
                .unwrap();
            writer.commit_batch().await.unwrap();
            writer.flush(Schema::empty()).await.unwrap();
            state.snapshot.store(writer.owned_snapshot());
        }
        let backlog = state.writer.lock().await.max_l0_bucket_len();
        assert!(backlog >= 4, "backlog {backlog}");

        // The worker merges it while the rebuild is still held.
        let worker = request_for_state(&state, &scheduler, CompactionTrigger::Reactive)
            .expect("worker starts");
        tokio::time::timeout(Duration::from_secs(30), worker)
            .await
            .expect("compaction is not held behind the re-analysis")
            .unwrap();
        let after = state.writer.lock().await.max_l0_bucket_len();
        assert!(after < backlog, "L0 {backlog} -> {after}");
        assert_eq!(
            analyzer(&state).await,
            None,
            "the legacy index still serves"
        );
        assert!(!reanalysis.is_finished());

        blocking_store.release.notify_one();
        tokio::time::timeout(Duration::from_secs(60), reanalysis)
            .await
            .expect("the re-analysis finishes")
            .unwrap();
        assert_eq!(analyzer(&state).await, Some(TextAnalyzer::Folded));
        let hits = state
            .writer
            .lock()
            .await
            .snapshot()
            .text_search(
                "doc_ft",
                "Doc",
                &parse_query_with(TextAnalyzer::Folded, "JUBILACION"),
                Some(10),
            )
            .await
            .unwrap()
            .expect("the folded index serves");
        assert_eq!(
            hits.iter().map(|(id, _)| *id).collect::<Vec<_>>(),
            vec![fresh]
        );
        assert_eq!(
            scheduler
                .sweep_options(SweepOptions {
                    min_age: Duration::ZERO,
                    ..SweepSettings::default().options(0)
                })
                .min_age,
            Duration::ZERO,
            "the slot is released"
        );
    }

    /// Closing the namespace stops an in-flight re-analysis: the task ends
    /// without installing anything, the slot (and with it the sweep floor) is
    /// released, and the cancellation is not counted as a failure, so the
    /// next start runs it to completion.
    #[cfg(feature = "text-index")]
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn text_reanalysis_stops_when_the_namespace_closes() {
        use namidb_storage::manifest::TextIndexDescriptor;
        use namidb_storage::text::TextAnalyzer;

        let (_unused, paths) =
            namidb_storage::parse_uri("memory://text-reanalysis-cancel").unwrap();
        let blocking_store = Arc::new(BlockFirstSstGet {
            inner: Arc::new(object_store::memory::InMemory::new()),
            should_block: AtomicBool::new(false),
            started: Notify::new(),
            release: Notify::new(),
        });
        let store: Arc<dyn ObjectStore> = blocking_store.clone();
        let mut writer = WriterSession::open(store, paths).await.unwrap();
        writer
            .register_text_index(
                TextIndexDescriptor {
                    analyzer: None,
                    ..TextIndexDescriptor::new("doc_ft".into(), "Doc".into(), vec!["body".into()])
                },
                false,
            )
            .await
            .unwrap();
        for n in 0..10 {
            writer
                .upsert_node(
                    "Doc",
                    NodeId::new(),
                    &NodeWriteRecord {
                        properties: BTreeMap::from([(
                            "body".into(),
                            Value::Str(format!("pensión {n}")),
                        )]),
                        schema_version: 0,
                        labels: vec![],
                    },
                )
                .unwrap();
        }
        writer.commit_batch().await.unwrap();
        writer.flush(Schema::empty()).await.unwrap();
        writer.compact_l0(&Schema::empty()).await.unwrap();
        let state = AppState::new(writer, None, "text-reanalysis-cancel".into());
        {
            let writer = state.writer.lock().await;
            state.snapshot.store(writer.owned_snapshot());
        }
        let analyzer = || async {
            state
                .writer
                .lock()
                .await
                .current_manifest()
                .text_indexes
                .iter()
                .find(|descriptor| descriptor.name == "doc_ft")
                .and_then(|descriptor| descriptor.analyzer)
        };
        let scheduler = Arc::clone(&state.compaction_scheduler);
        let floor = |scheduler: &CompactionScheduler| {
            scheduler
                .sweep_options(SweepOptions {
                    min_age: Duration::ZERO,
                    ..SweepSettings::default().options(0)
                })
                .min_age
        };

        blocking_store.should_block.store(true, Ordering::SeqCst);
        let (cancel_tx, cancel_rx) = watch::channel(false);
        let task = maybe_start_text_reanalysis(
            &scheduler,
            &state.writer,
            &state.snapshot,
            &state.writer_health,
            &state.namespace,
            Some(cancel_rx),
        )
        .expect("a legacy index starts a re-analysis");
        tokio::time::timeout(Duration::from_secs(10), blocking_store.started.notified())
            .await
            .expect("the re-analysis reaches its corpus read");
        assert!(floor(&scheduler) >= TEXT_REANALYSIS_SWEEP_MARGIN);
        cancel_tx.send(true).unwrap();
        tokio::time::timeout(Duration::from_secs(10), task)
            .await
            .expect("cancellation stops the task while its read is still held")
            .unwrap();
        assert_eq!(floor(&scheduler), Duration::ZERO, "the slot is released");
        assert_eq!(analyzer().await, None, "nothing was installed");
        blocking_store.release.notify_one();

        // Not a failure: the next start (no backoff) completes it.
        let (_open_tx, open_rx) = watch::channel(false);
        let task = maybe_start_text_reanalysis(
            &scheduler,
            &state.writer,
            &state.snapshot,
            &state.writer_health,
            &state.namespace,
            Some(open_rx),
        )
        .expect("restarts right away");
        tokio::time::timeout(Duration::from_secs(60), task)
            .await
            .expect("the re-analysis finishes")
            .unwrap();
        assert_eq!(analyzer().await, Some(TextAnalyzer::Folded));
        assert!(
            maybe_start_text_reanalysis(
                &scheduler,
                &state.writer,
                &state.snapshot,
                &state.writer_health,
                &state.namespace,
                None,
            )
            .is_none(),
            "no legacy index is left"
        );
    }

    /// A re-analysis that stopped mid-build (the process went away after a
    /// durable checkpoint) continues from that checkpoint once the namespace
    /// is open again, installs, and leaves no build object behind.
    #[cfg(feature = "text-index")]
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn text_reanalysis_resumes_its_checkpoint_after_a_reopen() {
        use namidb_storage::manifest::TextIndexDescriptor;
        use namidb_storage::search_build::{self, BuildCheckpointConfig, BuildKind};
        use namidb_storage::text::TextAnalyzer;

        let name = "text-reanalysis-resume";
        let (_unused, paths) = namidb_storage::parse_uri(&format!("memory://{name}")).unwrap();
        let store: Arc<dyn ObjectStore> = Arc::new(object_store::memory::InMemory::new());
        let mut writer = WriterSession::open(store.clone(), paths.clone())
            .await
            .unwrap();
        writer
            .register_text_index(
                TextIndexDescriptor {
                    analyzer: None,
                    ..TextIndexDescriptor::new("doc_ft".into(), "Doc".into(), vec!["body".into()])
                },
                false,
            )
            .await
            .unwrap();
        for n in 0..120 {
            writer
                .upsert_node(
                    "Doc",
                    NodeId::new(),
                    &NodeWriteRecord {
                        properties: BTreeMap::from([(
                            "body".into(),
                            Value::Str(format!("pensión jubilar {n}")),
                        )]),
                        schema_version: 0,
                        labels: vec![],
                    },
                )
                .unwrap();
        }
        writer.commit_batch().await.unwrap();
        writer.flush(Schema::empty()).await.unwrap();
        writer.compact_l0(&Schema::empty()).await.unwrap();
        let namespace = paths.namespace().as_str().to_owned();
        let config = |stop_after| BuildCheckpointConfig {
            interval: Duration::from_secs(3600),
            bytes: u64::MAX,
            ttl: Duration::from_secs(3600),
            max_resumes: 3,
            remote_runs: true,
            min_member_bytes: 0,
            every_ids: Some(15),
            stop_after,
        };
        let jobs = || async {
            search_build::list_jobs(store.as_ref(), &paths)
                .await
                .unwrap()
        };
        let before = search_build::counters(BuildKind::TextReanalysis);

        // First process: stops after its second checkpoint.
        search_build::set_config_override(&namespace, Some(config(Some(2))));
        let state = AppState::new(writer, None, name.into());
        {
            let writer = state.writer.lock().await;
            state.snapshot.store(writer.owned_snapshot());
        }
        let scheduler = Arc::clone(&state.compaction_scheduler);
        let task = maybe_start_text_reanalysis(
            &scheduler,
            &state.writer,
            &state.snapshot,
            &state.writer_health,
            &state.namespace,
            None,
        )
        .expect("a legacy index starts a re-analysis");
        tokio::time::timeout(Duration::from_secs(60), task)
            .await
            .expect("the stopped re-analysis ends")
            .unwrap();
        assert_eq!(jobs().await.len(), 1, "the stop left a durable job");
        drop(scheduler);
        drop(state);

        // Second process.
        search_build::set_config_override(&namespace, Some(config(None)));
        let writer = WriterSession::open(store.clone(), paths.clone())
            .await
            .unwrap();
        let state = AppState::new(writer, None, name.into());
        {
            let writer = state.writer.lock().await;
            state.snapshot.store(writer.owned_snapshot());
        }
        let scheduler = Arc::clone(&state.compaction_scheduler);
        let task = maybe_start_text_reanalysis(
            &scheduler,
            &state.writer,
            &state.snapshot,
            &state.writer_health,
            &state.namespace,
            None,
        )
        .expect("the stop was not a failure: it restarts right away");
        tokio::time::timeout(Duration::from_secs(60), task)
            .await
            .expect("the resumed re-analysis finishes")
            .unwrap();
        let analyzer = state
            .writer
            .lock()
            .await
            .current_manifest()
            .text_indexes
            .iter()
            .find(|descriptor| descriptor.name == "doc_ft")
            .and_then(|descriptor| descriptor.analyzer);
        assert_eq!(analyzer, Some(TextAnalyzer::Folded));
        let after = search_build::counters(BuildKind::TextReanalysis);
        assert!(after.resumed > before.resumed, "{after:?}");
        assert!(after.completed > before.completed, "{after:?}");
        for _ in 0..200 {
            if jobs().await.is_empty() {
                break;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        assert!(jobs().await.is_empty(), "the installed job is deleted");
        let mut rendered = String::new();
        crate::metrics::render_search_build(&mut rendered);
        assert!(rendered.contains(
            "namidb_search_build_resumes_total{kind=\"text_reanalysis\",outcome=\"resumed\"}"
        ));
        search_build::set_config_override(&namespace, None);
    }

    /// Barrier-based fairness and burst-coalescing regression:
    ///
    /// * the sole worker blocks inside the first pass's SST GET;
    /// * foreground writes create two more L0 files without waiting for it;
    /// * a 64-trigger burst allocates no additional task and reserves exactly
    ///   one follow-up pass;
    /// * that follow-up captures a fresh basis and drains the L0 files flushed
    ///   after the first pass began.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn burst_has_one_worker_one_fresh_follow_up_and_no_fifo_tasks() {
        let (_unused, paths) = namidb_storage::parse_uri("memory://maintenance-fairness").unwrap();
        let blocking_store = Arc::new(BlockFirstSstGet {
            inner: Arc::new(object_store::memory::InMemory::new()),
            // Armed below, immediately before the compaction trigger. Flush
            // itself reads SSTs back (it mirrors equality sidecars into their
            // paged form), so arming at construction lets the setup flushes
            // consume the one-shot barrier and deadlock the test against a
            // `release` that is only sent once the worker is in flight.
            should_block: AtomicBool::new(false),
            started: Notify::new(),
            release: Notify::new(),
        });
        let store: Arc<dyn ObjectStore> = blocking_store.clone();
        let writer = WriterSession::open(store, paths).await.unwrap();
        let state = AppState::new(writer, None, "maintenance-fairness".into());

        commit_and_flush(&state, NodeId::new(), "first").await;
        commit_and_flush(&state, NodeId::new(), "second").await;
        assert_eq!(state.writer.lock().await.max_l0_bucket_len(), 2);

        blocking_store.should_block.store(true, Ordering::SeqCst);
        let scheduler = Arc::new(CompactionScheduler::new());
        let worker = request_for_state(&state, &scheduler, CompactionTrigger::Periodic)
            .expect("the first trigger must start the sole worker");

        tokio::time::timeout(Duration::from_secs(10), blocking_store.started.notified())
            .await
            .expect("compaction prepare must reach the SST GET barrier");

        // The prepare is now definitely in flight. Foreground commit+flush
        // must still acquire the writer mutex; two flushes also create enough
        // post-basis L0 work to require the pending follow-up.
        let interleaved_a = NodeId::new();
        tokio::time::timeout(
            Duration::from_secs(10),
            commit_and_flush(&state, interleaved_a, "interleaved-a"),
        )
        .await
        .expect("foreground writer must not wait for prepare");
        let interleaved_b = NodeId::new();
        tokio::time::timeout(
            Duration::from_secs(10),
            commit_and_flush(&state, interleaved_b, "interleaved-b"),
        )
        .await
        .expect("second foreground writer must not wait for prepare");
        assert_eq!(state.writer.lock().await.max_l0_bucket_len(), 4);

        for _ in 0..64 {
            assert!(
                request_for_state(&state, &scheduler, CompactionTrigger::Reactive).is_none(),
                "a burst while active must never allocate another worker task"
            );
        }
        assert_eq!(
            scheduler.stats(),
            (true, true, 1, 1),
            "one worker and one pending pass must bound the blocked burst"
        );

        blocking_store.release.notify_one();
        tokio::time::timeout(Duration::from_secs(15), worker)
            .await
            .expect("the two-pass burst must drain")
            .expect("compaction worker must not panic");
        tokio::time::timeout(Duration::from_secs(30), scheduler.wait_idle())
            .await
            .expect("the compaction scheduler must reach idle");
        assert_eq!(
            scheduler.stats(),
            (false, false, 1, 2),
            "the burst must execute only its active pass and one follow-up"
        );
        assert_eq!(
            state.writer.lock().await.max_l0_bucket_len(),
            0,
            "the fresh follow-up basis must include both interleaved flushes"
        );

        let pinned = state.snapshot.load();
        let borrowed = pinned.borrow();
        for id in [interleaved_a, interleaved_b] {
            assert!(
                borrowed.lookup_node("Person", id).await.unwrap().is_some(),
                "a commit that landed during prepare must survive both installs"
            );
        }
        let rendered = state.metrics.render();
        let compactions: Vec<&str> = rendered
            .lines()
            .filter(|line| line.starts_with("namidb_compactions_total{"))
            .collect();
        assert!(
            rendered
                .contains("namidb_compactions_total{trigger=\"periodic\",status=\"applied\"} 1"),
            "{compactions:?}"
        );
        assert!(
            rendered
                .contains("namidb_compactions_total{trigger=\"reactive\",status=\"applied\"} 1"),
            "{compactions:?}"
        );
        assert!(
            rendered
                .contains("namidb_compactions_total{trigger=\"reactive\",status=\"coalesced\"} 63"),
            "{compactions:?}"
        );
    }

    /// `wait_idle()` alone cannot protect a janitor: a reactive trigger may
    /// arrive immediately after it returns. The sweep write guard must fence
    /// that newly-started worker before its first SST GET/output upload. This
    /// makes even a zero-age orphan sweep safe.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn sweep_guard_excludes_trigger_racing_after_idle_observation() {
        let (_unused, paths) =
            namidb_storage::parse_uri("memory://maintenance-sweep-exclusion").unwrap();
        let blocking_store = Arc::new(BlockFirstSstGet {
            inner: Arc::new(object_store::memory::InMemory::new()),
            // Armed after the setup flushes: those read SSTs back and would
            // otherwise consume the one-shot barrier the compaction needs.
            should_block: AtomicBool::new(false),
            started: Notify::new(),
            release: Notify::new(),
        });
        let store: Arc<dyn ObjectStore> = blocking_store.clone();
        let writer = WriterSession::open(store, paths).await.unwrap();
        let state = AppState::new(writer, None, "maintenance-sweep-exclusion".into());
        // Guarded so a setup flush that blocks on the store barrier fails
        // legibly instead of hanging the whole CI job.
        tokio::time::timeout(
            Duration::from_secs(30),
            commit_and_flush(&state, NodeId::new(), "first"),
        )
        .await
        .expect("setup flush must not block on the SST barrier");
        tokio::time::timeout(
            Duration::from_secs(30),
            commit_and_flush(&state, NodeId::new(), "second"),
        )
        .await
        .expect("second setup flush must not block on the SST barrier");

        blocking_store.should_block.store(true, Ordering::SeqCst);
        let scheduler = Arc::new(CompactionScheduler::new());
        tokio::time::timeout(Duration::from_secs(30), scheduler.wait_idle())
            .await
            .expect("the compaction scheduler must reach idle");
        let sweep_guard = scheduler.sweep_guard().await;
        let worker = request_for_state(&state, &scheduler, CompactionTrigger::Reactive)
            .expect("the racing trigger starts the sole worker");

        assert!(
            tokio::time::timeout(
                Duration::from_millis(100),
                blocking_store.started.notified()
            )
            .await
            .is_err(),
            "compaction reached an immutable SST while the sweep guard was held"
        );

        drop(sweep_guard);
        tokio::time::timeout(Duration::from_secs(10), blocking_store.started.notified())
            .await
            .expect("compaction must begin after the sweep guard is released");
        blocking_store.release.notify_one();
        tokio::time::timeout(Duration::from_secs(15), worker)
            .await
            .expect("compaction must finish after the sweep")
            .expect("worker must not panic");
        assert_eq!(
            state.writer.lock().await.max_l0_bucket_len(),
            0,
            "the deferred worker must still drain its captured backlog"
        );
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn retirement_during_prepare_never_installs_on_the_old_writer() {
        let (_unused, paths) =
            namidb_storage::parse_uri("memory://maintenance-cancel-install").unwrap();
        let blocking_store = Arc::new(BlockFirstSstGet {
            inner: Arc::new(object_store::memory::InMemory::new()),
            // Armed after the setup flushes: those read SSTs back and would
            // otherwise consume the one-shot barrier the compaction needs.
            should_block: AtomicBool::new(false),
            started: Notify::new(),
            release: Notify::new(),
        });
        let store: Arc<dyn ObjectStore> = blocking_store.clone();
        let writer = WriterSession::open(store, paths).await.unwrap();
        let state = AppState::new(writer, None, "maintenance-cancel-install".into());
        // Guarded so a setup flush that blocks on the store barrier fails
        // legibly instead of hanging the whole CI job.
        tokio::time::timeout(
            Duration::from_secs(30),
            commit_and_flush(&state, NodeId::new(), "first"),
        )
        .await
        .expect("setup flush must not block on the SST barrier");
        tokio::time::timeout(
            Duration::from_secs(30),
            commit_and_flush(&state, NodeId::new(), "second"),
        )
        .await
        .expect("second setup flush must not block on the SST barrier");

        blocking_store.should_block.store(true, Ordering::SeqCst);
        let scheduler = Arc::new(CompactionScheduler::new());
        let (cancel_tx, cancel_rx) = watch::channel(false);
        let worker = request_compaction(
            &scheduler,
            CompactionTrigger::Periodic,
            &state.writer,
            &state.snapshot,
            &state.writer_health,
            &state.namespace,
            &state.metrics,
            Some(cancel_rx),
        )
        .expect("first trigger starts a worker");

        tokio::time::timeout(Duration::from_secs(10), blocking_store.started.notified())
            .await
            .expect("prepare must reach the blocked SST GET");
        cancel_tx.send_replace(true);
        blocking_store.release.notify_one();
        tokio::time::timeout(Duration::from_secs(15), worker)
            .await
            .expect("cancelled prepare must terminate")
            .expect("worker must not panic");

        tokio::time::timeout(Duration::from_secs(30), scheduler.wait_idle())
            .await
            .expect("the compaction scheduler must reach idle");
        assert_eq!(
            state.writer.lock().await.max_l0_bucket_len(),
            2,
            "retirement after prepare starts must leave the old manifest untouched"
        );
        assert!(state
            .metrics
            .render()
            .contains("namidb_compactions_total{trigger=\"periodic\",status=\"cancelled\"} 1"));
    }

    /// The operator drain is the "catch up before you serve" step: it must
    /// leave L0 empty in one call, attribute the work to the `admin` trigger,
    /// and report what it did so a bulk-load script can log it.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn admin_drain_empties_l0_and_reports_the_work() {
        let (store, paths) = namidb_storage::parse_uri("memory://maintenance-drain").unwrap();
        let writer = WriterSession::open(store, paths).await.unwrap();
        let state = AppState::new(writer, None, "maintenance-drain".into());

        let ids: Vec<NodeId> = (0..4).map(|_| NodeId::new()).collect();
        for (i, id) in ids.iter().enumerate() {
            commit_and_flush(&state, *id, &format!("n{i}")).await;
        }
        assert_eq!(state.writer.lock().await.max_l0_bucket_len(), 4);

        let scheduler = CompactionScheduler::new();
        let summary = drain_compaction(
            &scheduler,
            &state.writer,
            &state.snapshot,
            &state.writer_health,
            &state.namespace,
            &state.metrics,
            None,
        )
        .await
        .expect("drain must succeed");

        assert_eq!(summary.l0_before, 4);
        assert_eq!(summary.l0_after, 0, "the drain must leave nothing in L0");
        assert!(summary.passes >= 1);
        assert!(summary.source_ssts_removed >= 4);
        assert!(summary.new_ssts_written >= 1);
        assert!(!summary.truncated);
        assert_eq!(
            state.writer.lock().await.max_l0_bucket_len(),
            0,
            "the caller-visible state must match the summary"
        );

        // Every row written before the drain must still be readable through
        // the published snapshot — a drain is a reorganisation, not a loss.
        let pinned = state.snapshot.load();
        let borrowed = pinned.borrow();
        for id in &ids {
            assert!(
                borrowed.lookup_node("Person", *id).await.unwrap().is_some(),
                "compacted rows must survive the drain"
            );
        }

        assert!(
            state
                .metrics
                .render()
                .contains("namidb_compactions_total{trigger=\"admin\",status=\"applied\"}"),
            "operator drains must be attributable in /v0/metrics"
        );
    }

    /// Draining an already-clean store is a cheap, honest no-op: no passes,
    /// no error, and a summary that still reports the real L0 depth so a
    /// script can assert on it unconditionally.
    #[tokio::test]
    async fn admin_drain_on_a_clean_store_is_a_no_op() {
        let (store, paths) = namidb_storage::parse_uri("memory://maintenance-drain-clean").unwrap();
        let writer = WriterSession::open(store, paths).await.unwrap();
        let state = AppState::new(writer, None, "maintenance-drain-clean".into());
        commit_and_flush(&state, NodeId::new(), "only").await;

        let scheduler = CompactionScheduler::new();
        let summary = drain_compaction(
            &scheduler,
            &state.writer,
            &state.snapshot,
            &state.writer_health,
            &state.namespace,
            &state.metrics,
            None,
        )
        .await
        .expect("drain must succeed on a store below the compaction threshold");

        assert_eq!(summary.passes, 0);
        assert_eq!(summary.l0_before, summary.l0_after);
        assert_eq!(summary.source_ssts_removed, 0);
        assert!(!summary.truncated);
        assert!(
            summary.manifest_version > 0,
            "a no-op drain still reports the manifest it observed"
        );
    }

    /// A cancelled drain (shutdown mid-drain) returns what it managed rather
    /// than an error, so the endpoint reports a partial result instead of a
    /// 500 during a rolling restart.
    #[tokio::test]
    async fn admin_drain_stops_on_cancellation() {
        let (store, paths) =
            namidb_storage::parse_uri("memory://maintenance-drain-cancel").unwrap();
        let writer = WriterSession::open(store, paths).await.unwrap();
        let state = AppState::new(writer, None, "maintenance-drain-cancel".into());
        for i in 0..4 {
            commit_and_flush(&state, NodeId::new(), &format!("n{i}")).await;
        }

        let (cancel_tx, cancel_rx) = watch::channel(false);
        cancel_tx.send_replace(true);
        let scheduler = CompactionScheduler::new();
        let summary = drain_compaction(
            &scheduler,
            &state.writer,
            &state.snapshot,
            &state.writer_health,
            &state.namespace,
            &state.metrics,
            Some(&cancel_rx),
        )
        .await
        .expect("a cancelled drain reports progress, it does not fail");

        assert_eq!(summary.passes, 0);
        assert_eq!(summary.l0_before, 4, "the observed depth is still reported");
        assert!(!summary.truncated);
    }

    /// The drain must take the same janitor exclusion the scheduler takes.
    /// Without it an orphan sweep can delete an object a pass is about to
    /// reference — the drain reaches the same storage by the same route, so
    /// it needs the same guard.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn admin_drain_waits_for_an_in_progress_orphan_sweep() {
        let (store, paths) = namidb_storage::parse_uri("memory://maintenance-drain-sweep").unwrap();
        let writer = WriterSession::open(store, paths).await.unwrap();
        let state = Arc::new(AppState::new(
            writer,
            None,
            "maintenance-drain-sweep".into(),
        ));
        for i in 0..4 {
            commit_and_flush(&state, NodeId::new(), &format!("n{i}")).await;
        }
        let scheduler = Arc::new(CompactionScheduler::new());

        // Hold the sweep (write) guard, as a janitor listing orphans would.
        let sweep = scheduler.sweep_guard().await;

        let drain_state = Arc::clone(&state);
        let drain_scheduler = Arc::clone(&scheduler);
        let drain = tokio::spawn(async move {
            drain_compaction(
                &drain_scheduler,
                &drain_state.writer,
                &drain_state.snapshot,
                &drain_state.writer_health,
                &drain_state.namespace,
                &drain_state.metrics,
                None,
            )
            .await
        });

        // While the sweep holds the gate the drain must not compact.
        tokio::time::sleep(Duration::from_millis(150)).await;
        assert!(
            !drain.is_finished(),
            "the drain must wait for the orphan sweep instead of compacting under it"
        );
        assert_eq!(
            state.writer.lock().await.max_l0_bucket_len(),
            4,
            "no pass may have installed while the sweep held the gate"
        );

        drop(sweep);
        let summary = tokio::time::timeout(Duration::from_secs(30), drain)
            .await
            .expect("the drain must proceed once the sweep releases")
            .expect("drain task must not panic")
            .expect("drain must succeed");
        assert_eq!(summary.l0_after, 0);
        assert!(summary.passes >= 1);
    }

    /// Records the path of every write below `/sst/`.
    #[derive(Debug)]
    struct RecordSstPuts {
        inner: Arc<dyn ObjectStore>,
        puts: StdMutex<Vec<object_store::path::Path>>,
    }

    impl RecordSstPuts {
        fn new(inner: Arc<dyn ObjectStore>) -> Self {
            Self {
                inner,
                puts: StdMutex::new(Vec::new()),
            }
        }

        fn take(&self) -> Vec<object_store::path::Path> {
            std::mem::take(&mut *self.puts.lock().unwrap())
        }

        fn record(&self, location: &object_store::path::Path) {
            if location.as_ref().contains("/sst/") {
                self.puts.lock().unwrap().push(location.clone());
            }
        }
    }

    impl std::fmt::Display for RecordSstPuts {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            write!(f, "RecordSstPuts({})", self.inner)
        }
    }

    #[async_trait]
    impl ObjectStore for RecordSstPuts {
        async fn put_opts(
            &self,
            location: &object_store::path::Path,
            payload: object_store::PutPayload,
            opts: object_store::PutOptions,
        ) -> object_store::Result<object_store::PutResult> {
            self.record(location);
            self.inner.put_opts(location, payload, opts).await
        }

        async fn put_multipart_opts(
            &self,
            location: &object_store::path::Path,
            opts: object_store::PutMultipartOptions,
        ) -> object_store::Result<Box<dyn object_store::MultipartUpload>> {
            self.record(location);
            self.inner.put_multipart_opts(location, opts).await
        }

        async fn get_opts(
            &self,
            location: &object_store::path::Path,
            options: object_store::GetOptions,
        ) -> object_store::Result<object_store::GetResult> {
            self.inner.get_opts(location, options).await
        }

        fn list(
            &self,
            prefix: Option<&object_store::path::Path>,
        ) -> futures::stream::BoxStream<'static, object_store::Result<object_store::ObjectMeta>>
        {
            self.inner.list(prefix)
        }

        async fn list_with_delimiter(
            &self,
            prefix: Option<&object_store::path::Path>,
        ) -> object_store::Result<object_store::ListResult> {
            self.inner.list_with_delimiter(prefix).await
        }

        async fn copy_opts(
            &self,
            from: &object_store::path::Path,
            to: &object_store::path::Path,
            options: object_store::CopyOptions,
        ) -> object_store::Result<()> {
            self.inner.copy_opts(from, to, options).await
        }

        fn delete_stream(
            &self,
            locations: futures::stream::BoxStream<
                'static,
                object_store::Result<object_store::path::Path>,
            >,
        ) -> futures::stream::BoxStream<'static, object_store::Result<object_store::path::Path>>
        {
            self.inner.delete_stream(locations)
        }
    }

    /// 3.8: the first base of a full-text
    /// index a DDL created is built by the first-build lane while the
    /// compaction worker is stuck in a long Nodes merge, so the index becomes
    /// active without waiting for that pass. The worker's pass then still
    /// installs or is redone; nothing is lost.
    #[cfg(feature = "text-index")]
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_new_text_index_goes_active_beside_a_busy_compaction_worker() {
        use namidb_storage::manifest::TextIndexDescriptor;
        use namidb_storage::search_lsm::{SearchLsmKind, SearchLsmStatus};

        let (_unused, paths) = namidb_storage::parse_uri("memory://w11-first-build-lane").unwrap();
        let blocking = Arc::new(BlockFirstSstGet {
            inner: Arc::new(object_store::memory::InMemory::new()),
            should_block: AtomicBool::new(false),
            started: Notify::new(),
            release: Notify::new(),
        });
        let store: Arc<dyn ObjectStore> = blocking.clone();
        let writer = WriterSession::open(store, paths).await.unwrap();
        let state = AppState::new(writer, None, "w11-first-build-lane".into());
        let mut ids = Vec::new();
        for flush in 0..2 {
            let mut writer = state.writer.lock().await;
            for n in 0..50 {
                let id = NodeId::new();
                ids.push(id);
                writer
                    .upsert_node(
                        "Doc",
                        id,
                        &NodeWriteRecord {
                            properties: BTreeMap::from([(
                                "body".into(),
                                Value::Str(format!("pension {flush} {n}")),
                            )]),
                            schema_version: 0,
                            labels: vec![],
                        },
                    )
                    .unwrap();
            }
            writer.commit_batch().await.unwrap();
            writer.flush(Schema::empty()).await.unwrap();
            state.snapshot.store(writer.owned_snapshot());
        }

        // The worker's Nodes merge stops at its first input GET.
        let scheduler = Arc::clone(&state.compaction_scheduler);
        blocking.should_block.store(true, Ordering::SeqCst);
        let worker = request_for_state(&state, &scheduler, CompactionTrigger::Reactive)
            .expect("the trigger starts the worker");
        tokio::time::timeout(Duration::from_secs(10), blocking.started.notified())
            .await
            .expect("the worker's merge reaches its first input GET");

        // The DDL, as `apply_create_fulltext_index` runs it.
        {
            let mut writer = state.writer.lock().await;
            writer
                .register_text_index(
                    TextIndexDescriptor::new("doc_ft".into(), "Doc".into(), vec!["body".into()]),
                    false,
                )
                .await
                .unwrap();
            writer.start_idle_search_generations().await.unwrap();
            state.snapshot.store(writer.owned_snapshot());
        }
        schedule_new_search_index_build(
            &scheduler,
            &state.writer,
            &state.snapshot,
            &state.writer_health,
            &state.namespace,
            &state.metrics,
            None,
        );

        let status = || async {
            state
                .writer
                .lock()
                .await
                .current_manifest()
                .search_lsm
                .iter()
                .find(|g| g.kind == SearchLsmKind::Text && g.index_name == "doc_ft")
                .map(|g| g.status)
        };
        let started = Instant::now();
        while status().await != Some(SearchLsmStatus::Active) {
            assert!(
                started.elapsed() < Duration::from_secs(30),
                "the index must go active beside the busy worker: {:?}",
                status().await
            );
            assert!(!worker.is_finished(), "the worker must still be blocked");
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        assert!(!worker.is_finished(), "the worker must still be blocked");

        blocking.release.notify_one();
        tokio::time::timeout(Duration::from_secs(30), worker)
            .await
            .expect("the worker ends once released")
            .unwrap();
        tokio::time::timeout(Duration::from_secs(30), scheduler.wait_idle())
            .await
            .expect("the scheduler drains");
        assert_eq!(status().await, Some(SearchLsmStatus::Active));
        let pinned = state.snapshot.load();
        for id in ids {
            assert!(
                pinned
                    .borrow()
                    .lookup_node("Doc", id)
                    .await
                    .unwrap()
                    .is_some(),
                "every node survives both passes"
            );
        }
    }

    /// The worker's Nodes merge, prepared while a new index's
    /// generation is Building (the first-build lane had it in flight, so the
    /// worker's own search step left it alone), is not thrown away when the
    /// lane's base activates that generation: the base installs after the
    /// merge. Both install, the index goes active with every document, and
    /// L0 is merged.
    #[cfg(feature = "text-index")]
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn the_first_build_lane_does_not_throw_away_the_workers_nodes_merge() {
        use namidb_storage::manifest::{SstKind, SstLevel, TextIndexDescriptor};
        use namidb_storage::search_lsm::{SearchLsmKind, SearchLsmStatus};

        let (_unused, paths) = namidb_storage::parse_uri("memory://rw3-2-lane-merge").unwrap();
        let blocking = Arc::new(BlockFirstSstGet {
            inner: Arc::new(object_store::memory::InMemory::new()),
            should_block: AtomicBool::new(false),
            started: Notify::new(),
            release: Notify::new(),
        });
        let store: Arc<dyn ObjectStore> = blocking.clone();
        let writer = WriterSession::open(store, paths).await.unwrap();
        let state = AppState::new(writer, None, "rw3-2-lane-merge".into());
        let mut ids = Vec::new();
        for flush in 0..2 {
            let mut writer = state.writer.lock().await;
            for n in 0..50 {
                let id = NodeId::new();
                ids.push(id);
                writer
                    .upsert_node(
                        "Doc",
                        id,
                        &NodeWriteRecord {
                            properties: BTreeMap::from([(
                                "body".into(),
                                Value::Str(format!("pension {flush} {n}")),
                            )]),
                            schema_version: 0,
                            labels: vec![],
                        },
                    )
                    .unwrap();
            }
            writer.commit_batch().await.unwrap();
            writer.flush(Schema::empty()).await.unwrap();
            state.snapshot.store(writer.owned_snapshot());
        }
        // The DDL: the generation is Building before the worker's merge.
        {
            let mut writer = state.writer.lock().await;
            writer
                .register_text_index(
                    TextIndexDescriptor::new("doc_ft".into(), "Doc".into(), vec!["body".into()]),
                    false,
                )
                .await
                .unwrap();
            writer.start_idle_search_generations().await.unwrap();
            state.snapshot.store(writer.owned_snapshot());
        }
        let key = (SearchLsmKind::Text, "doc_ft".to_string());
        let scheduler = Arc::clone(&state.compaction_scheduler);
        // As if the lane had the base in flight: the worker's search step
        // leaves it alone, and its Nodes merge captures it as Building.
        scheduler
            .search_in_flight
            .lock()
            .unwrap()
            .insert(key.clone(), 0);
        blocking.should_block.store(true, Ordering::SeqCst);
        let worker = request_for_state(&state, &scheduler, CompactionTrigger::Reactive)
            .expect("the trigger starts the worker");
        tokio::time::timeout(Duration::from_secs(10), blocking.started.notified())
            .await
            .expect("the worker's merge reaches its first input GET");
        scheduler.search_in_flight.lock().unwrap().remove(&key);

        // The lane builds the base beside the blocked merge.
        schedule_new_search_index_build(
            &scheduler,
            &state.writer,
            &state.snapshot,
            &state.writer_health,
            &state.namespace,
            &state.metrics,
            None,
        );
        let status = || async {
            state
                .writer
                .lock()
                .await
                .current_manifest()
                .search_lsm
                .iter()
                .find(|g| g.kind == SearchLsmKind::Text && g.index_name == "doc_ft")
                .map(|g| g.status)
        };
        // The base must not activate under the merge in flight.
        tokio::time::sleep(Duration::from_millis(1500)).await;
        assert_eq!(
            status().await,
            Some(SearchLsmStatus::Building),
            "the lane activated the generation under the worker's Nodes merge"
        );
        assert!(!worker.is_finished(), "the worker must still be blocked");

        blocking.release.notify_one();
        tokio::time::timeout(Duration::from_secs(30), worker)
            .await
            .expect("the worker ends once released")
            .unwrap();
        let started = Instant::now();
        while status().await != Some(SearchLsmStatus::Active) {
            assert!(
                started.elapsed() < Duration::from_secs(30),
                "the index goes active after the merge: {:?}",
                status().await
            );
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        let l0_nodes = state
            .writer
            .lock()
            .await
            .current_manifest()
            .ssts
            .iter()
            .filter(|sst| sst.kind == SstKind::Nodes && sst.level == SstLevel::L0)
            .count();
        assert_eq!(l0_nodes, 0, "the worker's Nodes merge was abandoned");
        let pinned = state.snapshot.load();
        for id in ids {
            assert!(
                pinned
                    .borrow()
                    .lookup_node("Doc", id)
                    .await
                    .unwrap()
                    .is_some(),
                "every node survives both installs"
            );
        }
    }

    /// Without write pressure a Nodes merge waits for a first
    /// base being built; under pressure it goes ahead. While a first base
    /// waits to install or installs, no merge starts at all.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_nodes_merge_waits_for_a_first_base_only_without_write_pressure() {
        let scheduler = CompactionScheduler::new();
        let short = Duration::from_millis(300);
        let long = Duration::from_secs(5);

        let build = scheduler.lane_build();
        assert!(
            tokio::time::timeout(short, scheduler.begin_nodes_merge(|| false, None))
                .await
                .is_err(),
            "without pressure the merge waits for the first base"
        );
        let merge = tokio::time::timeout(long, scheduler.begin_nodes_merge(|| true, None))
            .await
            .expect("under pressure the merge goes ahead")
            .expect("not cancelled");
        drop(merge);
        let (cancel_tx, cancel) = watch::channel(false);
        cancel_tx.send(true).unwrap();
        assert!(
            tokio::time::timeout(long, scheduler.begin_nodes_merge(|| false, Some(&cancel)))
                .await
                .expect("a cancelled wait ends")
                .is_none()
        );
        drop(build);
        let merge = tokio::time::timeout(long, scheduler.begin_nodes_merge(|| false, None))
            .await
            .expect("once the base is installed the merge goes ahead")
            .expect("not cancelled");
        drop(merge);

        let slot = tokio::time::timeout(long, scheduler.lane_install_slot(&[], None))
            .await
            .expect("no merge in flight")
            .expect("not cancelled");
        assert!(
            tokio::time::timeout(short, scheduler.begin_nodes_merge(|| true, None))
                .await
                .is_err(),
            "no merge starts while a first base installs"
        );
        drop(slot);
        let merge = tokio::time::timeout(long, scheduler.begin_nodes_merge(|| false, None))
            .await
            .expect("the install is done")
            .expect("not cancelled");
        // A merge that has not taken its basis yet holds the install back.
        let waiting = tokio::time::timeout(short, scheduler.lane_install_slot(&[], None)).await;
        assert!(
            waiting.is_err(),
            "the install waits for the merge in flight"
        );
        drop(merge);
        assert!(scheduler.merge_activation.lock().unwrap().merges.is_empty());
        assert_eq!(scheduler.merge_activation.lock().unwrap().lane_installs, 0);
        assert_eq!(scheduler.merge_activation.lock().unwrap().lane_builds, 0);
    }

    /// 3.8: `NAMIDB_SWEEP_IDLE_WAIT` parses durations; anything else
    /// keeps the default.
    #[test]
    fn the_sweep_idle_wait_parses_durations() {
        assert_eq!(parse_sweep_idle_wait(None), DEFAULT_SWEEP_IDLE_WAIT);
        assert_eq!(parse_sweep_idle_wait(Some(" ")), DEFAULT_SWEEP_IDLE_WAIT);
        assert_eq!(parse_sweep_idle_wait(Some("0s")), Duration::ZERO);
        assert_eq!(parse_sweep_idle_wait(Some("2m")), Duration::from_secs(120));
        assert_eq!(parse_sweep_idle_wait(Some("soon")), DEFAULT_SWEEP_IDLE_WAIT);
    }

    /// 3.8: under sustained ingest the scheduler never goes idle. The
    /// periodic sweep still gets its guard, between two passes: it waits
    /// for the running pass to end (never starts during one) and keeps the
    /// next pass out until it is done.
    // Virtual time: every wait below is a
    // tokio timer, so the timing assertions hold however loaded the machine.
    #[tokio::test(start_paused = true)]
    async fn a_periodic_sweep_runs_between_passes_when_compaction_never_goes_idle() {
        let scheduler = Arc::new(CompactionScheduler::new());
        let metrics = Metrics::new("test", Duration::ZERO);

        // Idle: the guard comes at once.
        let entry = tokio::time::timeout(
            Duration::from_secs(5),
            scheduler.periodic_sweep_guard(Duration::from_secs(60)),
        )
        .await
        .expect("an idle scheduler gives the guard at once");
        assert!(!entry.between_passes);
        entry.observe("ns", &metrics);
        drop(entry);

        // A worker that always has another pass to run, as under sustained
        // ingest: the 3.7 wait for idle never ends.
        assert_eq!(
            scheduler.admit(CompactionTrigger::Reactive),
            Admission::StartWorker
        );
        assert!(
            tokio::time::timeout(Duration::from_millis(200), scheduler.wait_idle())
                .await
                .is_err(),
            "the scheduler must look busy"
        );

        // A pass runs: it holds the read side from its basis to its install.
        let (in_pass_tx, in_pass_rx) = tokio::sync::oneshot::channel();
        let pass_done = Arc::new(AtomicBool::new(false));
        let pass = {
            let scheduler = Arc::clone(&scheduler);
            let pass_done = Arc::clone(&pass_done);
            tokio::spawn(async move {
                let _guard = scheduler.compaction_guard().await;
                in_pass_tx.send(()).unwrap();
                tokio::time::sleep(Duration::from_millis(300)).await;
                pass_done.store(true, Ordering::SeqCst);
            })
        };
        in_pass_rx.await.unwrap();
        let entry = tokio::time::timeout(
            Duration::from_secs(10),
            scheduler.periodic_sweep_guard(Duration::from_millis(50)),
        )
        .await
        .expect("the sweep must not wait for an idle that never comes");
        assert!(
            pass_done.load(Ordering::SeqCst),
            "the sweep started while a pass was between its basis and its install"
        );
        assert!(entry.between_passes);
        assert!(
            entry.waited >= Duration::from_millis(200),
            "{:?}",
            entry.waited
        );
        pass.await.unwrap();
        assert!(
            tokio::time::timeout(Duration::from_millis(100), scheduler.compaction_guard())
                .await
                .is_err(),
            "the next pass must wait for the sweep"
        );
        entry.observe("ns", &metrics);
        drop(entry);
        drop(
            tokio::time::timeout(Duration::from_secs(5), scheduler.compaction_guard())
                .await
                .expect("the next pass starts once the sweep ends"),
        );
        scheduler.worker_dropped();

        let text = metrics.render();
        assert!(
            text.contains("namidb_sweep_periodic_total{entry=\"idle\"} 1"),
            "{text}"
        );
        assert!(
            text.contains("namidb_sweep_periodic_total{entry=\"between_passes\"} 1"),
            "{text}"
        );
        assert!(!text.contains("namidb_sweep_periodic_last_start_seconds 0\n"));
    }

    /// A periodic sweep waiting for a running pass does not
    /// queue on the gate, so a pass that asks after it (the first-build lane
    /// of a `CREATE INDEX`, an admin drain) starts at once instead of after
    /// the running pass AND the whole sweep. The sweep still runs between
    /// passes, once the gate is free.
    // Virtual time: every wait below is a
    // tokio timer, so the timing assertions hold however loaded the machine.
    #[tokio::test(start_paused = true)]
    async fn a_waiting_periodic_sweep_does_not_hold_back_the_first_build_lane() {
        use tokio::time::Instant;
        let scheduler = Arc::new(CompactionScheduler::new());
        assert_eq!(
            scheduler.admit(CompactionTrigger::Reactive),
            Admission::StartWorker
        );
        let (in_pass_tx, in_pass_rx) = tokio::sync::oneshot::channel();
        let pass_done = Arc::new(AtomicBool::new(false));
        let pass = {
            let scheduler = Arc::clone(&scheduler);
            let pass_done = Arc::clone(&pass_done);
            tokio::spawn(async move {
                let _guard = scheduler.compaction_guard().await;
                in_pass_tx.send(()).unwrap();
                tokio::time::sleep(Duration::from_millis(1500)).await;
                pass_done.store(true, Ordering::SeqCst);
            })
        };
        in_pass_rx.await.unwrap();
        let started = Instant::now();
        let sweep = {
            let scheduler = Arc::clone(&scheduler);
            let pass_done = Arc::clone(&pass_done);
            tokio::spawn(async move {
                let entry = scheduler.periodic_sweep_guard(Duration::ZERO).await;
                let after_pass = pass_done.load(Ordering::SeqCst);
                // The sweep itself.
                tokio::time::sleep(Duration::from_millis(1000)).await;
                (entry.between_passes, after_pass)
            })
        };
        tokio::time::sleep(Duration::from_millis(200)).await;
        // The first-build lane of a DDL (or an admin drain) wants a pass.
        let asked = started.elapsed();
        let lane_guard =
            tokio::time::timeout(Duration::from_secs(10), scheduler.compaction_guard())
                .await
                .expect("the lane gets its pass");
        let got = started.elapsed();
        drop(lane_guard);
        pass.await.unwrap();
        let (between_passes, after_pass) = sweep.await.unwrap();
        assert!(between_passes, "the sweep ran between passes");
        assert!(
            after_pass,
            "the sweep started while a pass was between its basis and its install"
        );
        scheduler.worker_dropped();
        assert!(
            got < Duration::from_millis(1200),
            "the first-build lane waited behind the waiting sweep: asked at {asked:?}, \
             got the gate at {got:?} (the running pass ends at about 1.5 s)"
        );
    }

    /// The sweep no longer queues on the gate, so the worker
    /// yields to it between two passes: a worker with back-to-back passes
    /// (sustained ingest) cannot starve it, and no pass runs while it does.
    // Virtual time: every wait below is a
    // tokio timer, so the timing assertions hold however loaded the machine.
    #[tokio::test(start_paused = true)]
    async fn a_busy_worker_lets_a_waiting_sweep_in_between_two_passes() {
        let scheduler = Arc::new(CompactionScheduler::new());
        let stop = Arc::new(AtomicBool::new(false));
        let in_pass = Arc::new(AtomicBool::new(false));
        let worker = {
            let scheduler = Arc::clone(&scheduler);
            let stop = Arc::clone(&stop);
            let in_pass = Arc::clone(&in_pass);
            tokio::spawn(async move {
                let mut passes = 0u32;
                while !stop.load(Ordering::SeqCst) {
                    // As `run_worker` does before every pass.
                    scheduler.yield_to_waiting_sweep().await;
                    let _guard = scheduler.compaction_guard().await;
                    in_pass.store(true, Ordering::SeqCst);
                    tokio::time::sleep(Duration::from_millis(100)).await;
                    in_pass.store(false, Ordering::SeqCst);
                    passes += 1;
                }
                passes
            })
        };
        tokio::time::sleep(Duration::from_millis(150)).await;
        for _ in 0..3 {
            let guard = tokio::time::timeout(
                Duration::from_secs(5),
                scheduler.between_passes_sweep_guard(),
            )
            .await
            .expect("a worker with back-to-back passes starved the sweep");
            assert!(
                !in_pass.load(Ordering::SeqCst),
                "a pass ran while the sweep held the gate"
            );
            tokio::time::sleep(Duration::from_millis(150)).await;
            assert!(!in_pass.load(Ordering::SeqCst));
            drop(guard);
            tokio::time::sleep(Duration::from_millis(250)).await;
        }
        stop.store(true, Ordering::SeqCst);
        let passes = worker.await.unwrap();
        assert!(passes >= 3, "the worker kept running passes: {passes}");
    }

    /// A worker pass chains steps (search deltas, base builds, the Nodes
    /// and edge merges, with delta runs beside the long steps), each taking
    /// the gate for itself ([`PassGate::PerStep`]): a waiting periodic sweep
    /// gets the gate once the steps in flight end, not once the whole pass
    /// has ended (under sustained ingest one pass ran for more than ten
    /// minutes, and the sweep with it), and no step runs while it holds the
    /// gate. A caller that holds the gate for the whole pass (an admin
    /// drain) takes none per step.
    // Virtual time: every wait below is a
    // tokio timer, so the timing assertions hold however loaded the machine.
    #[tokio::test(start_paused = true)]
    async fn a_waiting_sweep_gets_the_gate_between_two_steps_of_one_pass() {
        use std::sync::atomic::AtomicUsize;
        use tokio::time::Instant;
        let scheduler = Arc::new(CompactionScheduler::new());
        assert!(step_guard(&scheduler, PassGate::HeldByCaller)
            .await
            .is_none());
        // The worker is running (a sweep that takes the gate now runs
        // between passes, under the budget).
        assert!(matches!(
            scheduler.admit(CompactionTrigger::Periodic),
            Admission::StartWorker
        ));
        let in_step = Arc::new(AtomicUsize::new(0));
        let pass = {
            let scheduler = Arc::clone(&scheduler);
            let in_step = Arc::clone(&in_step);
            tokio::spawn(async move {
                let started = Instant::now();
                // As `run_compaction_pass` does: three long steps of 500 ms
                // one after the other, and short delta steps beside them.
                let long_done = AtomicBool::new(false);
                let long = async {
                    for _ in 0..3 {
                        let _step = step_guard(&scheduler, PassGate::PerStep).await;
                        in_step.fetch_add(1, Ordering::SeqCst);
                        tokio::time::sleep(Duration::from_millis(500)).await;
                        in_step.fetch_sub(1, Ordering::SeqCst);
                    }
                    long_done.store(true, Ordering::SeqCst);
                };
                let deltas = async {
                    while !long_done.load(Ordering::SeqCst) {
                        tokio::time::sleep(Duration::from_millis(50)).await;
                        let _step = delta_step_guard(&scheduler, PassGate::PerStep).await;
                        if long_done.load(Ordering::SeqCst) {
                            break;
                        }
                        in_step.fetch_add(1, Ordering::SeqCst);
                        tokio::time::sleep(Duration::from_millis(30)).await;
                        in_step.fetch_sub(1, Ordering::SeqCst);
                    }
                };
                tokio::join!(long, deltas);
                started.elapsed()
            })
        };
        tokio::time::sleep(Duration::from_millis(100)).await;
        let asked = Instant::now();
        let entry = tokio::time::timeout(
            Duration::from_secs(10),
            scheduler.periodic_sweep_guard(Duration::ZERO),
        )
        .await
        .expect("the sweep never got the gate");
        let waited = asked.elapsed();
        assert!(entry.between_passes, "the worker was running");
        assert_eq!(
            in_step.load(Ordering::SeqCst),
            0,
            "a step ran while the sweep held the gate"
        );
        // The first long step ends at about 500 ms; the whole pass at about
        // 1.5 s, plus the time the sweep holds the gate.
        assert!(
            waited < Duration::from_millis(1000),
            "the sweep waited {waited:?} for the gate: it waited for the whole pass, \
             not for the step in flight"
        );
        tokio::time::sleep(Duration::from_millis(200)).await;
        assert_eq!(in_step.load(Ordering::SeqCst), 0);
        drop(entry);
        let pass_took = tokio::time::timeout(Duration::from_secs(10), pass)
            .await
            .expect("the pass did not go on after the sweep")
            .unwrap();
        assert!(pass_took >= Duration::from_millis(1700), "{pass_took:?}");
        scheduler.worker_dropped();
    }

    /// While a long step holds the gate and a sweep waits for it, the delta
    /// runs beside the long step keep landing at their interval (they used
    /// to park for the whole long step, 329 s beside a 258 s merge in a
    /// soak, so delta segments could reach their ceiling), and the sweep
    /// still gets the gate within the long step plus one delta run.
    // Virtual time: every wait below is a
    // tokio timer, so the timing assertions hold however loaded the machine.
    #[tokio::test(start_paused = true)]
    async fn delta_runs_go_on_beside_a_long_step_while_a_sweep_waits() {
        use std::sync::atomic::AtomicUsize;
        use tokio::time::Instant;
        let scheduler = Arc::new(CompactionScheduler::new());
        assert!(matches!(
            scheduler.admit(CompactionTrigger::Periodic),
            Admission::StartWorker
        ));
        let in_step = Arc::new(AtomicUsize::new(0));
        let delta_runs = Arc::new(AtomicUsize::new(0));
        let long_step_ended = Arc::new(std::sync::Mutex::new(None::<Instant>));
        let pass = {
            let scheduler = Arc::clone(&scheduler);
            let in_step = Arc::clone(&in_step);
            let delta_runs = Arc::clone(&delta_runs);
            let long_step_ended = Arc::clone(&long_step_ended);
            tokio::spawn(async move {
                let long_done = AtomicBool::new(false);
                let long = async {
                    for _ in 0..2 {
                        let step = step_guard(&scheduler, PassGate::PerStep).await;
                        in_step.fetch_add(1, Ordering::SeqCst);
                        tokio::time::sleep(Duration::from_millis(1500)).await;
                        in_step.fetch_sub(1, Ordering::SeqCst);
                        drop(step);
                        long_step_ended
                            .lock()
                            .unwrap()
                            .get_or_insert_with(Instant::now);
                    }
                    long_done.store(true, Ordering::SeqCst);
                };
                let deltas = async {
                    while !long_done.load(Ordering::SeqCst) {
                        tokio::time::sleep(Duration::from_millis(50)).await;
                        let _step = delta_step_guard(&scheduler, PassGate::PerStep).await;
                        if long_done.load(Ordering::SeqCst) {
                            break;
                        }
                        in_step.fetch_add(1, Ordering::SeqCst);
                        delta_runs.fetch_add(1, Ordering::SeqCst);
                        tokio::time::sleep(Duration::from_millis(30)).await;
                        in_step.fetch_sub(1, Ordering::SeqCst);
                    }
                };
                tokio::join!(long, deltas);
            })
        };
        tokio::time::sleep(Duration::from_millis(200)).await;
        let sweep = {
            let scheduler = Arc::clone(&scheduler);
            let in_step = Arc::clone(&in_step);
            tokio::spawn(async move {
                let entry = scheduler.periodic_sweep_guard(Duration::ZERO).await;
                let got = Instant::now();
                assert_eq!(
                    in_step.load(Ordering::SeqCst),
                    0,
                    "a step ran while the sweep held the gate"
                );
                tokio::time::sleep(Duration::from_millis(100)).await;
                assert_eq!(in_step.load(Ordering::SeqCst), 0);
                drop(entry);
                got
            })
        };
        // The sweep now waits behind the first long step (ends at ~1.5 s).
        tokio::time::sleep(Duration::from_millis(300)).await;
        let before = delta_runs.load(Ordering::SeqCst);
        tokio::time::sleep(Duration::from_millis(800)).await;
        let during = delta_runs.load(Ordering::SeqCst) - before;
        assert!(
            during >= 4,
            "delta runs stopped beside the long step while a sweep waited: {during} in 800 ms"
        );
        let got = tokio::time::timeout(Duration::from_secs(10), sweep)
            .await
            .expect("the sweep never got the gate")
            .unwrap();
        let ended = long_step_ended
            .lock()
            .unwrap()
            .expect("first long step ended");
        let after_long = got.saturating_duration_since(ended);
        assert!(
            after_long < Duration::from_millis(1000),
            "the sweep got the gate {after_long:?} after the long step ended: more than one delta run"
        );
        tokio::time::timeout(Duration::from_secs(10), pass)
            .await
            .expect("the pass did not go on after the sweep")
            .unwrap();
        scheduler.worker_dropped();
    }

    /// A loop of
    /// back-to-back passes (an admin drain, up to 128 passes; the
    /// first-build lane, up to 16) re-takes the gate with nothing in
    /// between, so a sweep waiting between passes only got the gate once the
    /// whole loop ended (2.9 s for 30 passes of 100 ms, while the fair gate
    /// let it in after 51 ms). The loop now lets a waiting sweep in after
    /// its current pass, and no pass of it runs while the sweep holds the
    /// gate.
    // Virtual time: every wait below is a
    // tokio timer, so the timing assertions hold however loaded the machine.
    #[tokio::test(start_paused = true)]
    async fn back_to_back_drain_passes_let_a_waiting_sweep_in_within_one_pass() {
        use tokio::time::Instant;
        let scheduler = Arc::new(CompactionScheduler::new());
        let in_pass = Arc::new(AtomicBool::new(false));
        let drain = {
            let scheduler = Arc::clone(&scheduler);
            let in_pass = Arc::clone(&in_pass);
            tokio::spawn(async move {
                let started = Instant::now();
                for pass in 0..30 {
                    // As `drain_compaction` takes the gate for each pass.
                    let _guard = scheduler.back_to_back_pass_guard(pass > 0).await;
                    in_pass.store(true, Ordering::SeqCst);
                    tokio::time::sleep(Duration::from_millis(100)).await;
                    in_pass.store(false, Ordering::SeqCst);
                }
                started.elapsed()
            })
        };
        tokio::time::sleep(Duration::from_millis(150)).await;
        for round in 0..3 {
            let asked = Instant::now();
            let guard = tokio::time::timeout(
                Duration::from_secs(10),
                scheduler.between_passes_sweep_guard(),
            )
            .await
            .expect("the sweep gets the gate");
            let waited = asked.elapsed();
            assert!(
                !in_pass.load(Ordering::SeqCst),
                "a drain pass ran while the sweep held the gate"
            );
            // About one 100 ms pass, plus the polls of the sweep and of the
            // drain; the whole drain is 3 s.
            assert!(
                waited < Duration::from_millis(450),
                "round {round}: the sweep waited {waited:?} for a drain of back-to-back passes"
            );
            // The sweep itself; the drain waits for it.
            tokio::time::sleep(Duration::from_millis(150)).await;
            assert!(!in_pass.load(Ordering::SeqCst));
            drop(guard);
            tokio::time::sleep(Duration::from_millis(250)).await;
        }
        let drain_total = drain.await.unwrap();
        // 30 passes of 100 ms and three sweeps of 150 ms.
        assert!(
            drain_total >= Duration::from_millis(3400),
            "the drain ran all its passes: {drain_total:?}"
        );
    }

    /// A loop of back-to-back passes lets a waiting
    /// sweep in only when no other pass holds the gate. While a long worker
    /// pass runs, the sweep cannot get in, and the loop's passes go on rather
    /// than queue behind that pass AND the sweep (the first fix's property,
    /// now for every pass of the loop, not only its first).
    // Virtual time: every wait below is a
    // tokio timer, so the timing assertions hold however loaded the machine.
    #[tokio::test(start_paused = true)]
    async fn back_to_back_passes_do_not_wait_for_a_sweep_that_waits_for_another_pass() {
        use tokio::time::Instant;
        let scheduler = Arc::new(CompactionScheduler::new());
        let (in_pass_tx, in_pass_rx) = tokio::sync::oneshot::channel();
        let pass_done = Arc::new(AtomicBool::new(false));
        let pass = {
            let scheduler = Arc::clone(&scheduler);
            let pass_done = Arc::clone(&pass_done);
            tokio::spawn(async move {
                let _guard = scheduler.compaction_guard().await;
                in_pass_tx.send(()).unwrap();
                tokio::time::sleep(Duration::from_millis(1500)).await;
                pass_done.store(true, Ordering::SeqCst);
            })
        };
        in_pass_rx.await.unwrap();
        let started = Instant::now();
        let sweep = {
            let scheduler = Arc::clone(&scheduler);
            let pass_done = Arc::clone(&pass_done);
            tokio::spawn(async move {
                let guard = scheduler.between_passes_sweep_guard().await;
                let after_pass = pass_done.load(Ordering::SeqCst);
                tokio::time::sleep(Duration::from_millis(500)).await;
                drop(guard);
                after_pass
            })
        };
        tokio::time::sleep(Duration::from_millis(100)).await;
        // The first-build lane: five passes of 100 ms.
        for pass in 0..5 {
            let _guard = tokio::time::timeout(
                Duration::from_secs(10),
                scheduler.back_to_back_pass_guard(pass > 0),
            )
            .await
            .expect("the lane gets its pass");
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
        let lane_done = started.elapsed();
        pass.await.unwrap();
        assert!(
            sweep.await.unwrap(),
            "the sweep started while a pass held the gate"
        );
        assert!(
            lane_done < Duration::from_millis(1200),
            "the lane queued behind the running pass and the waiting sweep: \
             its five passes ended at {lane_done:?} (the running pass ends at about 1.5 s)"
        );
    }

    /// A sweep that takes the gate while an
    /// admin drain (or the first-build lane) runs passes back to back, with
    /// no compaction worker running, runs under the busy budget: the loop
    /// waits for it before its next pass. Before, `between_passes` looked at
    /// the worker only, so such a sweep had no deadline (a 1.5 M-document
    /// ingest measured 7.6 to 41.2 s unbudgeted sweeps).
    // Virtual time: every wait below is a
    // tokio timer, so the timing assertions hold however loaded the machine.
    #[tokio::test(start_paused = true)]
    async fn a_sweep_let_in_between_drain_passes_runs_under_the_busy_budget() {
        let scheduler = Arc::new(CompactionScheduler::new());
        let (started_tx, started_rx) = tokio::sync::oneshot::channel();
        // The loop as drain_compaction runs it (no `admit`: no worker).
        let drain = {
            let scheduler = Arc::clone(&scheduler);
            tokio::spawn(async move {
                let _loop = scheduler.enter_back_to_back_loop();
                let mut started_tx = Some(started_tx);
                for pass in 0..20 {
                    let _guard = scheduler.back_to_back_pass_guard(pass > 0).await;
                    if let Some(tx) = started_tx.take() {
                        let _ = tx.send(());
                    }
                    tokio::time::sleep(Duration::from_millis(20)).await;
                }
            })
        };
        started_rx.await.unwrap();
        assert!(!scheduler.worker_active(), "no compaction worker runs");
        let entry = tokio::time::timeout(
            Duration::from_secs(10),
            scheduler.periodic_sweep_guard(DEFAULT_SWEEP_IDLE_WAIT),
        )
        .await
        .expect("the sweep gets the gate between two drain passes");
        let options = busy_sweep_options(
            SweepOptions {
                retention_horizon: 0,
                min_age: Duration::from_secs(3600),
                superseded_min_age: Duration::from_secs(3600),
                max_level: 0,
                delete: true,
                exact_window: false,
                now: None,
                pin_recheck_every: 1000,
                thin: None,
                deadline: None,
                max_retired_versions: 0,
                in_flight: None,
            },
            entry.between_passes,
            DEFAULT_SWEEP_BUSY_BUDGET,
        );
        assert!(
            entry.between_passes,
            "a sweep let in between two drain passes runs between passes"
        );
        assert!(options.deadline.is_some(), "it has the busy budget");
        assert_eq!(
            options.max_retired_versions,
            BUSY_SWEEP_MAX_RETIRED_VERSIONS
        );
        drop(entry);
        drain.await.unwrap();

        // With no loop and no worker, a sweep still runs to its end.
        let entry = scheduler
            .periodic_sweep_guard(DEFAULT_SWEEP_IDLE_WAIT)
            .await;
        assert!(
            !entry.between_passes,
            "idle: the sweep is not between passes"
        );
    }

    #[test]
    fn the_busy_sweep_budget_parses_durations() {
        assert_eq!(parse_sweep_busy_budget(None), DEFAULT_SWEEP_BUSY_BUDGET);
        assert_eq!(parse_sweep_busy_budget(Some("")), DEFAULT_SWEEP_BUSY_BUDGET);
        assert_eq!(parse_sweep_busy_budget(Some("2s")), Duration::from_secs(2));
        assert_eq!(parse_sweep_busy_budget(Some("0s")), Duration::ZERO);
        assert_eq!(
            parse_sweep_busy_budget(Some("soon")),
            DEFAULT_SWEEP_BUSY_BUDGET
        );
        let options = SweepSettings::default().options(7);
        let idle = busy_sweep_options(options, false, Duration::from_secs(5));
        assert!(idle.deadline.is_none() && idle.max_retired_versions == 0);
        let off = busy_sweep_options(options, true, Duration::ZERO);
        assert!(off.deadline.is_none() && off.max_retired_versions == 0);
        let busy = busy_sweep_options(options, true, Duration::from_secs(5));
        assert!(busy.deadline.is_some());
        assert_eq!(busy.max_retired_versions, BUSY_SWEEP_MAX_RETIRED_VERSIONS);
    }

    /// 3.8, end to end: while compaction stays busy, the periodic sweep
    /// waits for the running pass to install, keeps what a reader pinned to
    /// an older manifest still needs, and reclaims the merged-away inputs
    /// once that reader lets go. The data stays readable throughout.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn the_periodic_sweep_reclaims_merged_inputs_while_compaction_stays_busy() {
        let (_unused, paths) =
            namidb_storage::parse_uri("memory://maintenance-sweep-under-load").unwrap();
        let blocking = Arc::new(BlockFirstSstGet {
            inner: Arc::new(object_store::memory::InMemory::new()),
            should_block: AtomicBool::new(false),
            started: Notify::new(),
            release: Notify::new(),
        });
        let store: Arc<dyn ObjectStore> = blocking.clone();
        let writer = WriterSession::open(store.clone(), paths.clone())
            .await
            .unwrap();
        let state = Arc::new(AppState::new(
            writer,
            None,
            "maintenance-sweep-under-load".into(),
        ));
        let ids = [NodeId::new(), NodeId::new()];
        for (id, name) in ids.iter().zip(["first", "second"]) {
            tokio::time::timeout(Duration::from_secs(30), commit_and_flush(&state, *id, name))
                .await
                .expect("setup flush must not block on the SST barrier");
        }
        let inputs =
            namidb_storage::manifest_object_paths(state.writer.lock().await.current_manifest());
        assert!(!inputs.is_empty());
        let listed = || async {
            use futures::TryStreamExt;
            store
                .list(None)
                .map_ok(|meta| meta.location.to_string())
                .try_collect::<Vec<_>>()
                .await
                .unwrap()
        };
        let present = |all: &[String], rel: &str| all.iter().any(|path| path.ends_with(rel));
        // A reader that started before the merge.
        let pinned = state.snapshot.load();

        let scheduler = Arc::clone(&state.compaction_scheduler);
        blocking.should_block.store(true, Ordering::SeqCst);
        let worker = request_for_state(&state, &scheduler, CompactionTrigger::Reactive)
            .expect("the trigger starts the worker");
        tokio::time::timeout(Duration::from_secs(10), blocking.started.notified())
            .await
            .expect("the pass reaches its first input GET");

        let manifest_store = namidb_storage::ManifestStore::new(store.clone(), paths.clone());
        let settings = SweepSettings {
            superseded_min_age: Duration::ZERO,
            ..SweepSettings::default()
        };
        let sweep_once = {
            let state = Arc::clone(&state);
            let manifest_store = manifest_store.clone();
            move || {
                let state = Arc::clone(&state);
                let manifest_store = manifest_store.clone();
                async move {
                    let entry = state
                        .compaction_scheduler
                        .periodic_sweep_guard(Duration::from_millis(50))
                        .await;
                    let horizon = state.snapshot.retention_horizon();
                    let report = run_sweep(
                        &manifest_store,
                        settings.options(horizon),
                        &state.namespace,
                        &state.metrics,
                    )
                    .await
                    .expect("sweep");
                    (entry.between_passes, report)
                }
            }
        };
        let first = tokio::spawn(sweep_once());
        tokio::time::sleep(Duration::from_millis(200)).await;
        assert!(
            !first.is_finished(),
            "the sweep must not run while a pass is between its basis and its install"
        );
        blocking.release.notify_one();
        let (between_passes, report) = tokio::time::timeout(Duration::from_secs(30), first)
            .await
            .expect("the sweep runs once the pass has installed")
            .unwrap();
        assert!(between_passes, "the worker was still active");
        // Only what no retained version needs (the flushed WAL segments, the
        // retired manifest bodies) may go; the inputs are checked below.
        assert_eq!(report.orphans_deleted, 0, "{report:?}");
        tokio::time::timeout(Duration::from_secs(30), worker)
            .await
            .expect("the worker ends")
            .unwrap();
        let merged =
            namidb_storage::manifest_object_paths(state.writer.lock().await.current_manifest());
        assert!(
            inputs.iter().any(|rel| !merged.contains(rel)),
            "the pass must have merged its inputs away"
        );
        let all = listed().await;
        for rel in &inputs {
            assert!(
                present(&all, rel),
                "{rel} is still needed by the pinned reader"
            );
        }
        for id in ids {
            assert!(pinned
                .borrow()
                .lookup_node("Person", id)
                .await
                .unwrap()
                .is_some());
        }
        drop(pinned);

        // Compaction stays busy: the scheduler never goes idle again.
        assert_eq!(
            scheduler.admit(CompactionTrigger::Periodic),
            Admission::StartWorker
        );
        let (between_passes, report) = tokio::time::timeout(Duration::from_secs(30), sweep_once())
            .await
            .expect("the sweep must not wait for an idle that never comes");
        assert!(between_passes);
        assert!(report.superseded_reclaimed > 0, "{report:?}");
        let all = listed().await;
        for rel in inputs.iter().filter(|rel| !merged.contains(*rel)) {
            assert!(
                !present(&all, rel),
                "merged-away input {rel} must be reclaimed"
            );
        }
        for rel in &merged {
            assert!(present(&all, rel), "live object {rel} must stay");
        }
        let current = state.snapshot.load();
        for id in ids {
            assert!(current
                .borrow()
                .lookup_node("Person", id)
                .await
                .unwrap()
                .is_some());
        }
        scheduler.worker_dropped();
    }

    async fn run_nodes_pass(state: &AppState) -> namidb_storage::Result<CompactionPass> {
        let in_flight = StdMutex::new(SearchKeys::new());
        run_scoped_pass(
            &state.compaction_scheduler,
            PassScope::WithoutSearch,
            CompactionTrigger::Periodic,
            &state.writer,
            &state.snapshot,
            &state.writer_health,
            &state.namespace,
            &state.metrics,
            None,
            &in_flight,
            false,
        )
        .await
    }

    /// A prepare whose install loses its precondition (a competing compaction
    /// merged its inputs first) uploaded objects no manifest will ever
    /// reference: the pass deletes them right away instead of leaving them
    /// for the janitor's `min_age`. The competing compaction's installed
    /// outputs stay.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn abandoned_prepare_uploads_are_discarded_after_a_lost_install() {
        use object_store::ObjectStoreExt;
        let (_unused, paths) =
            namidb_storage::parse_uri("memory://maintenance-discard-abandoned").unwrap();
        let blocking = Arc::new(BlockFirstSstGet {
            inner: Arc::new(object_store::memory::InMemory::new()),
            should_block: AtomicBool::new(false),
            started: Notify::new(),
            release: Notify::new(),
        });
        let recording = Arc::new(RecordSstPuts::new(blocking.clone()));
        let store: Arc<dyn ObjectStore> = recording.clone();
        let writer = WriterSession::open(store.clone(), paths).await.unwrap();
        let state = AppState::new(writer, None, "maintenance-discard-abandoned".into());
        for name in ["first", "second"] {
            tokio::time::timeout(
                Duration::from_secs(30),
                commit_and_flush(&state, NodeId::new(), name),
            )
            .await
            .expect("setup flush must not block on the SST barrier");
        }
        recording.take();
        blocking.should_block.store(true, Ordering::SeqCst);

        // The pass captures its basis, then blocks on its first input GET.
        // Meanwhile a competing compaction merges the same inputs.
        let competing = async {
            tokio::time::timeout(Duration::from_secs(10), blocking.started.notified())
                .await
                .expect("prepare must reach the blocked SST GET");
            state
                .writer
                .lock()
                .await
                .compact_l0(&Schema::empty())
                .await
                .expect("competing compaction");
            let installed = recording.take();
            blocking.release.notify_one();
            installed
        };
        let (pass, installed) = tokio::join!(run_nodes_pass(&state), competing);
        assert!(
            matches!(pass, Err(namidb_storage::Error::Precondition(_))),
            "the pass must lose its install: {pass:?}"
        );
        let abandoned = recording.take();
        assert!(!installed.is_empty());
        assert!(
            !abandoned.is_empty(),
            "the abandoned prepare must have uploaded its merge output"
        );
        for path in &abandoned {
            assert!(
                store.head(path).await.is_err(),
                "abandoned upload {path} must be discarded"
            );
        }
        let live =
            namidb_storage::manifest_object_paths(state.writer.lock().await.current_manifest());
        for path in &installed {
            assert!(
                store.head(path).await.is_ok(),
                "installed output {path} must stay"
            );
            assert!(live.iter().any(|rel| path.as_ref().ends_with(rel.as_str())));
        }
        assert!(state
            .metrics
            .render()
            .contains("namidb_compactions_total{trigger=\"periodic\",status=\"stale\"} 1"));
    }

    /// A successful install keeps every object its prepare uploaded.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn installed_prepare_uploads_are_kept() {
        use object_store::ObjectStoreExt;
        let (inner, paths) =
            namidb_storage::parse_uri("memory://maintenance-discard-installed").unwrap();
        let recording = Arc::new(RecordSstPuts::new(inner));
        let store: Arc<dyn ObjectStore> = recording.clone();
        let writer = WriterSession::open(store.clone(), paths).await.unwrap();
        let state = AppState::new(writer, None, "maintenance-discard-installed".into());
        for name in ["first", "second"] {
            commit_and_flush(&state, NodeId::new(), name).await;
        }
        recording.take();
        let pass = run_nodes_pass(&state).await.expect("pass installs");
        assert!(matches!(pass, CompactionPass::Applied { .. }), "{pass:?}");
        let uploaded = recording.take();
        assert!(!uploaded.is_empty());
        let live =
            namidb_storage::manifest_object_paths(state.writer.lock().await.current_manifest());
        for path in &uploaded {
            assert!(store.head(path).await.is_ok(), "{path} must stay");
            assert!(
                live.iter().any(|rel| path.as_ref().ends_with(rel.as_str())),
                "{path} is referenced by the current manifest"
            );
        }
    }

    /// Where [`PausingStore`] holds a compaction step.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    enum StepStage {
        /// At its first input GET: nothing read yet.
        BeforeInputsAreRead,
        /// Before its second output PUT: one output uploaded, more to come.
        WhileOutputsAreWritten,
        /// Before the manifest body PUT of its install: every output
        /// uploaded, nothing committed.
        BetweenUploadAndCommit,
        /// Before the pointer CAS of its install: the body is written, the
        /// commit is not published.
        AboutToCommit,
    }

    /// Holds one compaction step at a [`StepStage`] until released, records
    /// the SST objects uploaded since it was armed, and lists every object
    /// whose name contains `planted-` two hours older than it is.
    #[derive(Debug)]
    struct PausingStore {
        inner: Arc<dyn ObjectStore>,
        armed: std::sync::Mutex<Option<StepStage>>,
        sst_puts: std::sync::atomic::AtomicUsize,
        uploads: std::sync::Mutex<Vec<object_store::path::Path>>,
        paused: Notify,
        release: Notify,
    }

    impl PausingStore {
        fn new(inner: Arc<dyn ObjectStore>) -> Self {
            Self {
                inner,
                armed: std::sync::Mutex::new(None),
                sst_puts: std::sync::atomic::AtomicUsize::new(0),
                uploads: std::sync::Mutex::new(Vec::new()),
                paused: Notify::new(),
                release: Notify::new(),
            }
        }

        fn arm(&self, stage: StepStage) {
            self.sst_puts.store(0, Ordering::SeqCst);
            self.uploads.lock().unwrap().clear();
            *self.armed.lock().unwrap() = Some(stage);
        }

        fn uploads(&self) -> Vec<object_store::path::Path> {
            self.uploads.lock().unwrap().clone()
        }

        /// Pause here when `stage` is armed and `hit` holds; disarms.
        async fn maybe_pause(&self, stage: StepStage, hit: bool) {
            let take = {
                let mut armed = self.armed.lock().unwrap();
                let take = hit && *armed == Some(stage);
                if take {
                    *armed = None;
                }
                take
            };
            if take {
                self.paused.notify_one();
                self.release.notified().await;
            }
        }

        async fn before_put(&self, location: &object_store::path::Path) {
            let path = location.as_ref();
            if path.contains("/sst/") {
                let n = self.sst_puts.fetch_add(1, Ordering::SeqCst) + 1;
                self.maybe_pause(StepStage::WhileOutputsAreWritten, n == 2)
                    .await;
            } else if path.contains("/manifest/pointer/") {
                self.maybe_pause(StepStage::AboutToCommit, true).await;
            } else if path.contains("/manifest/v") {
                self.maybe_pause(StepStage::BetweenUploadAndCommit, true)
                    .await;
            }
        }

        fn after_put(&self, location: &object_store::path::Path) {
            if location.as_ref().contains("/sst/") {
                self.uploads.lock().unwrap().push(location.clone());
            }
        }
    }

    impl std::fmt::Display for PausingStore {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            write!(f, "PausingStore({})", self.inner)
        }
    }

    #[async_trait]
    impl ObjectStore for PausingStore {
        async fn put_opts(
            &self,
            location: &object_store::path::Path,
            payload: object_store::PutPayload,
            opts: object_store::PutOptions,
        ) -> object_store::Result<object_store::PutResult> {
            self.before_put(location).await;
            let out = self.inner.put_opts(location, payload, opts).await;
            self.after_put(location);
            out
        }

        async fn put_multipart_opts(
            &self,
            location: &object_store::path::Path,
            opts: object_store::PutMultipartOptions,
        ) -> object_store::Result<Box<dyn object_store::MultipartUpload>> {
            self.before_put(location).await;
            let out = self.inner.put_multipart_opts(location, opts).await;
            self.after_put(location);
            out
        }

        async fn get_opts(
            &self,
            location: &object_store::path::Path,
            options: object_store::GetOptions,
        ) -> object_store::Result<object_store::GetResult> {
            self.maybe_pause(
                StepStage::BeforeInputsAreRead,
                location.as_ref().contains("/sst/"),
            )
            .await;
            self.inner.get_opts(location, options).await
        }

        fn list(
            &self,
            prefix: Option<&object_store::path::Path>,
        ) -> futures::stream::BoxStream<'static, object_store::Result<object_store::ObjectMeta>>
        {
            use futures::StreamExt;
            self.inner
                .list(prefix)
                .map(|meta| {
                    meta.map(|mut meta| {
                        if meta.location.as_ref().contains("planted-") {
                            meta.last_modified -= chrono::Duration::hours(2);
                        }
                        meta
                    })
                })
                .boxed()
        }

        async fn list_with_delimiter(
            &self,
            prefix: Option<&object_store::path::Path>,
        ) -> object_store::Result<object_store::ListResult> {
            self.inner.list_with_delimiter(prefix).await
        }

        async fn copy_opts(
            &self,
            from: &object_store::path::Path,
            to: &object_store::path::Path,
            options: object_store::CopyOptions,
        ) -> object_store::Result<()> {
            self.inner.copy_opts(from, to, options).await
        }

        fn delete_stream(
            &self,
            locations: futures::stream::BoxStream<
                'static,
                object_store::Result<object_store::path::Path>,
            >,
        ) -> futures::stream::BoxStream<'static, object_store::Result<object_store::path::Path>>
        {
            self.inner.delete_stream(locations)
        }
    }

    /// Every object the published manifest references, and every one an
    /// unpublished manifest body above it references (a commit whose pointer
    /// is owed), as absolute paths.
    async fn referenced_objects(
        store: &Arc<dyn ObjectStore>,
        paths: &namidb_storage::NamespacePaths,
    ) -> Vec<object_store::path::Path> {
        use futures::TryStreamExt;
        let manifest_store = namidb_storage::ManifestStore::new(store.clone(), paths.clone());
        let current = manifest_store.load_current().await.unwrap().manifest;
        let mut rels = namidb_storage::manifest_object_paths(&current);
        let bodies: Vec<_> = store
            .list(Some(&paths.manifest_dir()))
            .try_collect::<Vec<_>>()
            .await
            .unwrap();
        for meta in bodies {
            let Some(version) = meta
                .location
                .filename()
                .and_then(|name| name.strip_prefix('v'))
                .and_then(|name| name.strip_suffix(".json"))
                .and_then(|hex| u64::from_str_radix(hex, 16).ok())
            else {
                continue;
            };
            if version > current.version {
                let above = manifest_store.load_manifest_at(version).await.unwrap();
                rels.extend(namidb_storage::manifest_object_paths(&above));
            }
        }
        let prefix = paths.namespace_prefix();
        rels.into_iter()
            .map(|rel| object_store::path::Path::from(format!("{}/{rel}", prefix.as_ref())))
            .collect()
    }

    async fn assert_all_exist(
        store: &Arc<dyn ObjectStore>,
        objects: &[object_store::path::Path],
        what: &str,
    ) {
        use object_store::ObjectStoreExt;
        for path in objects {
            assert!(store.head(path).await.is_ok(), "{what}: {path} was deleted");
        }
    }

    async fn assert_rows_readable(state: &AppState, ids: &[NodeId]) {
        let snapshot = state.snapshot.load();
        for id in ids {
            assert!(
                snapshot
                    .borrow()
                    .lookup_node("Person", *id)
                    .await
                    .unwrap()
                    .is_some(),
                "node {id:?} lost"
            );
        }
    }

    /// A periodic sweep with the tightest guards (every unprotected object is
    /// reclaimable at once), run the way the maintenance loop runs it.
    async fn periodic_sweep(
        state: &AppState,
        manifest_store: &namidb_storage::ManifestStore,
        idle_wait: Duration,
    ) -> (bool, Duration, JanitorReport) {
        let settings = SweepSettings {
            min_age: Duration::ZERO,
            superseded_min_age: Duration::ZERO,
            ..SweepSettings::default()
        };
        periodic_sweep_with(state, manifest_store, idle_wait, settings).await
    }

    /// [`periodic_sweep`] with these settings.
    async fn periodic_sweep_with(
        state: &AppState,
        manifest_store: &namidb_storage::ManifestStore,
        idle_wait: Duration,
        settings: SweepSettings,
    ) -> (bool, Duration, JanitorReport) {
        let entry = state
            .compaction_scheduler
            .periodic_sweep_guard(idle_wait)
            .await;
        let horizon = state.snapshot.retention_horizon();
        let options = busy_sweep_options(
            state
                .compaction_scheduler
                .sweep_options(settings.options(horizon)),
            entry.between_passes,
            Duration::ZERO,
        );
        let cycle = guarded_cycle(
            manifest_store,
            &settings,
            Some(options),
            entry.guard.beside_steps(),
            &state.namespace,
            &state.metrics,
        )
        .await;
        let GuardedCycle::Swept(Ok(report)) = cycle else {
            panic!("the sweep did not run: {cycle:?}");
        };
        (entry.beside_steps, entry.waited, report)
    }

    /// A periodic sweep in the middle of a long Nodes merge, at `stage`,
    /// runs beside it (it does not wait for the step), keeps everything the
    /// step reads and has uploaded and everything a manifest references, and
    /// removes a true orphan. Without `crash`, the step then installs; with
    /// it, the process dies at that point and the store is reopened, and a
    /// sweep then removes what the dead step left and keeps everything the
    /// manifest references. The data reads back either way.
    async fn sweep_in_the_middle_of_a_merge(stage: StepStage, crash: bool) {
        use object_store::ObjectStoreExt;
        let name = format!("maintenance-beside-{stage:?}-{crash}").to_lowercase();
        let (_unused, paths) = namidb_storage::parse_uri(&format!("memory://{name}")).unwrap();
        let inner: Arc<dyn ObjectStore> = Arc::new(object_store::memory::InMemory::new());
        let pausing = Arc::new(PausingStore::new(inner.clone()));
        let store: Arc<dyn ObjectStore> = pausing.clone();
        let writer = WriterSession::open(store.clone(), paths.clone())
            .await
            .unwrap();
        let state = Arc::new(AppState::new(writer, None, name.clone()));
        let manifest_store = namidb_storage::ManifestStore::new(store.clone(), paths.clone());
        let ids = [NodeId::new(), NodeId::new(), NodeId::new()];
        for (id, label) in ids.iter().zip(["first", "second", "third"]) {
            commit_and_flush(&state, *id, label).await;
        }
        let orphan = paths.sst_object(0, "planted-orphan.parquet");
        store
            .put(
                &orphan,
                object_store::PutPayload::from(b"abandoned".to_vec()),
            )
            .await
            .unwrap();
        let inputs = referenced_objects(&store, &paths).await;

        // The step holds the gate, as every step of a worker pass does.
        pausing.arm(stage);
        let step = {
            let state = Arc::clone(&state);
            tokio::spawn(async move {
                let _gate = state.compaction_scheduler.compaction_guard().await;
                run_nodes_pass(&state).await
            })
        };
        tokio::time::timeout(Duration::from_secs(30), pausing.paused.notified())
            .await
            .unwrap_or_else(|_| panic!("the merge never reached {stage:?}"));
        assert_eq!(state.compaction_scheduler.steps_in_flight(), 1);
        // What the step uploaded so far (before the competing compaction
        // below, whose outputs a manifest references).
        let uploaded = pausing.uploads();
        if stage == StepStage::BeforeInputsAreRead {
            // Another compaction merges the same inputs away meanwhile, so
            // only the step's basis still references them.
            let mut writer = state.writer.lock().await;
            writer
                .compact_l0(&Schema::empty())
                .await
                .expect("competing compaction");
            state.snapshot.store(writer.owned_snapshot());
        }
        match stage {
            StepStage::BeforeInputsAreRead => assert!(uploaded.is_empty()),
            StepStage::WhileOutputsAreWritten => assert_eq!(uploaded.len(), 1),
            StepStage::BetweenUploadAndCommit | StepStage::AboutToCommit => {
                assert!(uploaded.len() >= 2, "{uploaded:?}")
            }
        }

        // The sweep is due: it does not wait for the step.
        let (beside, waited, report) = tokio::time::timeout(
            Duration::from_secs(60),
            periodic_sweep(&state, &manifest_store, Duration::ZERO),
        )
        .await
        .expect("the sweep waited for the step in flight");
        assert!(beside, "the step holds the gate: the sweep runs beside it");
        assert!(waited >= SWEEP_GATE_TRY, "{waited:?}");
        assert_all_exist(&store, &inputs, "an input of the step in flight").await;
        assert_all_exist(&store, &uploaded, "an upload of the step in flight").await;
        assert_all_exist(
            &store,
            &referenced_objects(&store, &paths).await,
            "a manifest reference",
        )
        .await;
        assert!(
            store.head(&orphan).await.is_err(),
            "a true orphan must be removed beside the step: {report:?}"
        );
        if stage == StepStage::BeforeInputsAreRead {
            assert_eq!(report.in_flight_versions_kept, 1, "{report:?}");
        }
        if matches!(
            stage,
            StepStage::WhileOutputsAreWritten | StepStage::BetweenUploadAndCommit
        ) {
            // Referenced by nothing yet: kept only because the step runs.
            assert!(report.skipped_in_flight >= uploaded.len(), "{report:?}");
        }

        if crash {
            // The process dies with the step at `stage`.
            step.abort();
            assert!(step.await.unwrap_err().is_cancelled());
            assert_eq!(state.compaction_scheduler.steps_in_flight(), 0);
            drop(state);
            let writer = WriterSession::open(store.clone(), paths.clone())
                .await
                .unwrap();
            let reopened = AppState::new(writer, None, name);
            let (beside, _, after) =
                periodic_sweep(&reopened, &manifest_store, Duration::ZERO).await;
            assert!(!beside, "no step runs after the reopen");
            let referenced = referenced_objects(&store, &paths).await;
            assert_all_exist(&store, &referenced, "a manifest reference after the reopen").await;
            for path in &uploaded {
                if !referenced.contains(path) {
                    assert!(
                        store.head(path).await.is_err(),
                        "{path}, left by the dead step, must be removed: {after:?}"
                    );
                }
            }
            assert_rows_readable(&reopened, &ids).await;
            return;
        }

        pausing.release.notify_one();
        let pass = tokio::time::timeout(Duration::from_secs(60), step)
            .await
            .expect("the step ends")
            .unwrap();
        if stage == StepStage::BeforeInputsAreRead {
            // It read every input (none was deleted) and then lost its
            // install to the competing compaction.
            assert!(
                matches!(pass, Err(namidb_storage::Error::Precondition(_))),
                "{pass:?}"
            );
        } else {
            assert!(
                matches!(pass, Ok(CompactionPass::Applied { .. })),
                "{pass:?}"
            );
        }
        assert_eq!(state.compaction_scheduler.steps_in_flight(), 0);
        let (_, _, after) = periodic_sweep(&state, &manifest_store, Duration::ZERO).await;
        let referenced = referenced_objects(&store, &paths).await;
        assert_all_exist(&store, &referenced, "a manifest reference after the step").await;
        // The merged-away inputs are reclaimed once no step reads them.
        for path in inputs.iter().filter(|path| !referenced.contains(path)) {
            assert!(store.head(path).await.is_err(), "{path}: {after:?}");
        }
        assert_rows_readable(&state, &ids).await;
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_sweep_before_a_merge_reads_its_inputs_keeps_them() {
        sweep_in_the_middle_of_a_merge(StepStage::BeforeInputsAreRead, false).await;
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_sweep_while_a_merge_writes_its_outputs_keeps_them() {
        sweep_in_the_middle_of_a_merge(StepStage::WhileOutputsAreWritten, false).await;
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_sweep_between_a_merge_upload_and_its_commit_keeps_the_upload() {
        sweep_in_the_middle_of_a_merge(StepStage::BetweenUploadAndCommit, false).await;
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_sweep_while_a_merge_publishes_its_commit_keeps_the_upload() {
        sweep_in_the_middle_of_a_merge(StepStage::AboutToCommit, false).await;
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_crash_before_a_merge_reads_its_inputs_loses_nothing() {
        sweep_in_the_middle_of_a_merge(StepStage::BeforeInputsAreRead, true).await;
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_crash_while_a_merge_writes_its_outputs_loses_nothing() {
        sweep_in_the_middle_of_a_merge(StepStage::WhileOutputsAreWritten, true).await;
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_crash_between_a_merge_upload_and_its_commit_loses_nothing() {
        sweep_in_the_middle_of_a_merge(StepStage::BetweenUploadAndCommit, true).await;
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_crash_while_a_merge_publishes_its_commit_loses_nothing() {
        sweep_in_the_middle_of_a_merge(StepStage::AboutToCommit, true).await;
    }

    /// The host clock two hours ahead of the one that stamped every object
    /// so far: a forward wall-clock step after they were written.
    fn two_hours_ahead() -> chrono::DateTime<chrono::Utc> {
        chrono::Utc::now() + chrono::Duration::hours(2)
    }

    /// On a local-disk store object ages follow the host's wall clock. A
    /// forward wall-clock step of two hours while a merge is between its
    /// upload and its commit makes its uploads look two hours old, while
    /// the step's monotonic age does not grow. A periodic sweep beside the
    /// step, with a minimum age below that (zero here), keeps the uploads:
    /// the step's age counts the wall-clock step too. The merge then
    /// installs and the data reads back.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_forward_clock_step_does_not_expose_the_uploads_of_a_step_in_flight() {
        let name = "maintenance-beside-forward-clock-step".to_owned();
        let (_unused, paths) = namidb_storage::parse_uri(&format!("memory://{name}")).unwrap();
        let inner: Arc<dyn ObjectStore> = Arc::new(object_store::memory::InMemory::new());
        let pausing = Arc::new(PausingStore::new(inner.clone()));
        let store: Arc<dyn ObjectStore> = pausing.clone();
        let writer = WriterSession::open(store.clone(), paths.clone())
            .await
            .unwrap();
        let state = Arc::new(AppState::new(writer, None, name.clone()));
        let manifest_store = namidb_storage::ManifestStore::new(store.clone(), paths.clone());
        let ids = [NodeId::new(), NodeId::new(), NodeId::new()];
        for (id, label) in ids.iter().zip(["first", "second", "third"]) {
            commit_and_flush(&state, *id, label).await;
        }
        let inputs = referenced_objects(&store, &paths).await;

        pausing.arm(StepStage::BetweenUploadAndCommit);
        let step = {
            let state = Arc::clone(&state);
            tokio::spawn(async move {
                let _gate = state.compaction_scheduler.compaction_guard().await;
                run_nodes_pass(&state).await
            })
        };
        tokio::time::timeout(Duration::from_secs(30), pausing.paused.notified())
            .await
            .expect("the merge never reached its commit");
        let uploaded = pausing.uploads();
        assert!(uploaded.len() >= 2, "{uploaded:?}");

        // The host clock jumps two hours forward. On a local-disk store the
        // store's time is the host's, so the clock probe sees no skew: the
        // in-memory store's stamps stay where they were, so the probe is
        // off here (`--sweep-max-clock-skew 0`, local time).
        let settings = SweepSettings {
            min_age: Duration::ZERO,
            superseded_min_age: Duration::ZERO,
            guards: SweepGuards {
                max_clock_skew: Duration::ZERO,
                ..sweep_guards()
            },
            clock: LocalClock(two_hours_ahead),
            ..SweepSettings::default()
        };
        let (beside, _, report) = tokio::time::timeout(
            Duration::from_secs(60),
            periodic_sweep_with(&state, &manifest_store, Duration::ZERO, settings),
        )
        .await
        .expect("the sweep waited for the step in flight");
        assert!(beside, "the step holds the gate: the sweep runs beside it");
        assert_all_exist(&store, &inputs, "an input of the step in flight").await;
        assert_all_exist(&store, &uploaded, "an upload of the step in flight").await;
        assert!(report.skipped_in_flight >= uploaded.len(), "{report:?}");

        pausing.release.notify_one();
        let pass = tokio::time::timeout(Duration::from_secs(60), step)
            .await
            .expect("the step ends")
            .unwrap();
        assert!(
            matches!(pass, Ok(CompactionPass::Applied { .. })),
            "{pass:?}"
        );
        let referenced = referenced_objects(&store, &paths).await;
        assert_all_exist(&store, &referenced, "a manifest reference after the step").await;
        assert_rows_readable(&state, &ids).await;
    }

    /// A full-text re-analysis that started before a forward wall-clock step
    /// raises a sweep's minimum age by that step too (its uploads on a
    /// local-disk store look that much older); a backward step leaves the
    /// monotonic age.
    #[cfg(feature = "text-index")]
    #[test]
    fn a_reanalysis_floor_counts_a_forward_wall_clock_step() {
        let scheduler = CompactionScheduler::new();
        let floor = |scheduler: &CompactionScheduler| {
            scheduler
                .sweep_options(SweepOptions {
                    min_age: Duration::ZERO,
                    ..SweepSettings::default().options(0)
                })
                .min_age
        };
        let started = |wall: chrono::DateTime<chrono::Utc>| StartedAt {
            monotonic: Instant::now(),
            wall,
        };
        // The host clock moved two hours forward since the re-analysis started.
        *scheduler.text_reanalysis.lock().unwrap() = Some(TextReanalysisSlot {
            index: None,
            prefix: 0,
            started: started(chrono::Utc::now() - chrono::Duration::hours(2)),
        });
        let ahead = floor(&scheduler);
        assert!(
            ahead >= Duration::from_secs(2 * 3600) + TEXT_REANALYSIS_SWEEP_MARGIN,
            "{ahead:?}"
        );
        // The host clock moved two hours back: the monotonic age stands.
        *scheduler.text_reanalysis.lock().unwrap() = Some(TextReanalysisSlot {
            index: None,
            prefix: 0,
            started: started(chrono::Utc::now() + chrono::Duration::hours(2)),
        });
        let behind = floor(&scheduler);
        assert!(behind >= TEXT_REANALYSIS_SWEEP_MARGIN, "{behind:?}");
        assert!(
            behind < TEXT_REANALYSIS_SWEEP_MARGIN + Duration::from_secs(60),
            "{behind:?}"
        );
    }

    /// The age of a step that started before a forward wall-clock step is at
    /// least that step; a backward one leaves the monotonic age.
    #[test]
    fn a_step_age_counts_a_forward_wall_clock_step() {
        let started = StartedAt::now();
        let ahead = started.age(chrono::Utc::now() + chrono::Duration::hours(2));
        assert!(ahead >= Duration::from_secs(2 * 3600), "{ahead:?}");
        let behind = started.age(chrono::Utc::now() - chrono::Duration::hours(2));
        assert!(behind < Duration::from_secs(60), "{behind:?}");
    }

    /// The sweep starts within its idle wait (30 s by default) of being
    /// due, whatever step runs: here the worker never goes idle and one step
    /// holds the gate for an hour. It waits for idle, then at most
    /// `SWEEP_GATE_TRY` for the gate (announced, so the worker starts no new
    /// step meanwhile), then runs beside the step; the worker's next step
    /// does not wait for it. With the 3.8.0-rc behaviour the sweep waits for
    /// the step. Virtual time: nothing here depends on how loaded the
    /// machine is.
    #[tokio::test(start_paused = true)]
    async fn a_sweep_starts_within_its_bound_beside_an_hour_long_step() {
        for beside in [true, false] {
            let scheduler = Arc::new(CompactionScheduler::new());
            if !beside {
                scheduler.disable_sweeps_beside_steps();
            }
            assert_eq!(
                scheduler.admit(CompactionTrigger::Periodic),
                Admission::StartWorker
            );
            let (held_tx, held_rx) = tokio::sync::oneshot::channel();
            let long_step = {
                let scheduler = Arc::clone(&scheduler);
                tokio::spawn(async move {
                    let _step = step_guard(&scheduler, PassGate::PerStep).await;
                    held_tx.send(()).unwrap();
                    tokio::time::sleep(Duration::from_secs(3600)).await;
                })
            };
            held_rx.await.unwrap();
            let due = tokio::time::Instant::now();
            let entry = tokio::time::timeout(
                Duration::from_secs(600),
                scheduler.periodic_sweep_guard(DEFAULT_SWEEP_IDLE_WAIT),
            )
            .await;
            if !beside {
                assert!(entry.is_err(), "the 3.8.0-rc sweep waits for the step");
                long_step.abort();
                scheduler.worker_dropped();
                continue;
            }
            let entry = entry.expect("the sweep waited for the hour-long step");
            let started = due.elapsed();
            assert!(started <= DEFAULT_SWEEP_IDLE_WAIT, "{started:?}");
            assert!(
                started >= DEFAULT_SWEEP_IDLE_WAIT - SWEEP_GATE_TRY,
                "{started:?}"
            );
            assert!(entry.beside_steps && entry.between_passes);
            assert!(entry.guard.beside_steps().is_some());
            // No longer waiting: the worker's next step starts beside the
            // sweep.
            tokio::time::timeout(
                Duration::from_secs(1),
                step_guard(&scheduler, PassGate::PerStep),
            )
            .await
            .expect("the next step waited for a sweep that runs beside it");
            drop(entry);
            long_step.abort();
            scheduler.worker_dropped();
        }
    }

    /// One compaction step of `scope`, as the worker runs it.
    #[cfg(feature = "text-index")]
    async fn run_scope_pass(
        state: &AppState,
        scope: PassScope,
    ) -> namidb_storage::Result<CompactionPass> {
        let in_flight = StdMutex::new(SearchKeys::new());
        run_scoped_pass(
            &state.compaction_scheduler,
            scope,
            CompactionTrigger::Periodic,
            &state.writer,
            &state.snapshot,
            &state.writer_health,
            &state.namespace,
            &state.metrics,
            None,
            &in_flight,
            false,
        )
        .await
    }

    /// A periodic sweep in the middle of a search delta run (the deltas of a
    /// full-text index consolidated), at `stage`, keeps everything the run
    /// reads and has uploaded and everything a manifest references; with
    /// `crash` the run dies there and the store is reopened. The sweep runs
    /// with the tightest guards, so only the steps-in-flight rule protects.
    #[cfg(feature = "text-index")]
    async fn sweep_in_the_middle_of_a_delta_run(stage: StepStage, crash: bool) {
        use namidb_storage::manifest::TextIndexDescriptor;
        use object_store::ObjectStoreExt;
        let name = format!("maintenance-beside-delta-{stage:?}-{crash}").to_lowercase();
        let (_unused, paths) = namidb_storage::parse_uri(&format!("memory://{name}")).unwrap();
        let inner: Arc<dyn ObjectStore> = Arc::new(object_store::memory::InMemory::new());
        let pausing = Arc::new(PausingStore::new(inner.clone()));
        let store: Arc<dyn ObjectStore> = pausing.clone();
        let mut writer = WriterSession::open(store.clone(), paths.clone())
            .await
            .unwrap();
        writer
            .register_text_index(
                TextIndexDescriptor::new("doc_ft".into(), "Doc".into(), vec!["body".into()]),
                false,
            )
            .await
            .unwrap();
        let state = Arc::new(AppState::new(writer, None, name.clone()));
        let body = |text: String| NodeWriteRecord {
            properties: BTreeMap::from([("body".into(), Value::Str(text))]),
            schema_version: 0,
            labels: vec![],
        };
        let mut ids = Vec::new();
        let mut flush_docs = |round: usize| {
            let state = Arc::clone(&state);
            let new_ids: Vec<NodeId> = (0..5).map(|_| NodeId::new()).collect();
            ids.extend(new_ids.iter().copied());
            async move {
                let mut writer = state.writer.lock().await;
                for (n, id) in new_ids.iter().enumerate() {
                    writer
                        .upsert_node("Doc", *id, &body(format!("pension number {round} {n}")))
                        .unwrap();
                }
                writer.commit_batch().await.unwrap();
                writer.flush(Schema::empty()).await.unwrap();
                state.snapshot.store(writer.owned_snapshot());
            }
        };
        let delta_due = |state: Arc<AppState>| async move {
            state
                .writer
                .lock()
                .await
                .compaction_basis()
                .search_delta_compaction_due()
        };
        for round in 0..6 {
            flush_docs(round).await;
        }
        let mut round = 6;
        while !delta_due(Arc::clone(&state)).await {
            // A base first, if the index wants one; then more deltas.
            let _ = run_scope_pass(&state, PassScope::FirstBuilds).await;
            let _ = run_scope_pass(&state, PassScope::SearchOnly).await;
            for _ in 0..6 {
                flush_docs(round).await;
                round += 1;
            }
            assert!(round < 60, "no search delta run became due");
        }
        let orphan = paths.sst_object(0, "planted-orphan.parquet");
        store
            .put(
                &orphan,
                object_store::PutPayload::from(b"abandoned".to_vec()),
            )
            .await
            .unwrap();
        let inputs = referenced_objects(&store, &paths).await;

        pausing.arm(stage);
        let step = {
            let state = Arc::clone(&state);
            tokio::spawn(async move {
                let _gate = state.compaction_scheduler.compaction_guard().await;
                run_scope_pass(&state, PassScope::SearchDeltas).await
            })
        };
        tokio::time::timeout(Duration::from_secs(30), pausing.paused.notified())
            .await
            .unwrap_or_else(|_| panic!("the delta run never reached {stage:?}"));
        assert_eq!(state.compaction_scheduler.steps_in_flight(), 1);
        let uploaded = pausing.uploads();
        if stage == StepStage::BeforeInputsAreRead {
            // A competing delta run merges the same deltas away meanwhile,
            // so only the paused run's basis still references them.
            let competing = run_scope_pass(&state, PassScope::SearchDeltas)
                .await
                .expect("competing delta run");
            assert!(
                matches!(competing, CompactionPass::Applied { .. }),
                "{competing:?}"
            );
            let current = referenced_objects(&store, &paths).await;
            assert!(
                inputs.iter().any(|path| !current.contains(path)),
                "the competing run merged nothing away"
            );
        }

        let (beside, _waited, report) = tokio::time::timeout(
            Duration::from_secs(60),
            periodic_sweep(&state, &manifest_store_of(&store, &paths), Duration::ZERO),
        )
        .await
        .expect("the sweep waited for the delta run in flight");
        assert!(beside, "the run holds the gate: the sweep runs beside it");
        assert_all_exist(&store, &inputs, "an input of the delta run in flight").await;
        assert_all_exist(&store, &uploaded, "an upload of the delta run in flight").await;
        assert_all_exist(
            &store,
            &referenced_objects(&store, &paths).await,
            "a manifest reference",
        )
        .await;
        assert!(
            store.head(&orphan).await.is_err(),
            "a true orphan must be removed beside the run: {report:?}"
        );

        if crash {
            step.abort();
            assert!(step.await.unwrap_err().is_cancelled());
            assert_eq!(state.compaction_scheduler.steps_in_flight(), 0);
            let ids = ids.clone();
            drop(state);
            let writer = WriterSession::open(store.clone(), paths.clone())
                .await
                .unwrap();
            let reopened = AppState::new(writer, None, name);
            let _ = periodic_sweep(
                &reopened,
                &manifest_store_of(&store, &paths),
                Duration::ZERO,
            )
            .await;
            assert_all_exist(
                &store,
                &referenced_objects(&store, &paths).await,
                "a manifest reference after the reopen",
            )
            .await;
            assert_docs_readable(&reopened, &ids).await;
            return;
        }
        pausing.release.notify_one();
        let pass = tokio::time::timeout(Duration::from_secs(60), step)
            .await
            .expect("the run ends")
            .unwrap();
        if stage != StepStage::BeforeInputsAreRead {
            assert!(
                matches!(pass, Ok(CompactionPass::Applied { .. })),
                "{pass:?}"
            );
        }
        assert_eq!(state.compaction_scheduler.steps_in_flight(), 0);
        let _ = periodic_sweep(&state, &manifest_store_of(&store, &paths), Duration::ZERO).await;
        assert_all_exist(
            &store,
            &referenced_objects(&store, &paths).await,
            "a manifest reference after the run",
        )
        .await;
        // Reopen from the store: everything the manifest names loads.
        let ids = ids.clone();
        drop(state);
        let writer = WriterSession::open(store.clone(), paths.clone())
            .await
            .unwrap();
        let reopened = AppState::new(writer, None, name);
        assert_docs_readable(&reopened, &ids).await;
    }

    #[cfg(feature = "text-index")]
    fn manifest_store_of(
        store: &Arc<dyn ObjectStore>,
        paths: &namidb_storage::NamespacePaths,
    ) -> namidb_storage::ManifestStore {
        namidb_storage::ManifestStore::new(store.clone(), paths.clone())
    }

    #[cfg(feature = "text-index")]
    async fn assert_docs_readable(state: &AppState, ids: &[NodeId]) {
        let snapshot = state.snapshot.load();
        for id in ids {
            assert!(
                snapshot
                    .borrow()
                    .lookup_node("Doc", *id)
                    .await
                    .unwrap()
                    .is_some(),
                "doc {id:?} lost"
            );
        }
    }

    #[cfg(feature = "text-index")]
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_sweep_before_a_delta_run_reads_its_inputs_keeps_them() {
        sweep_in_the_middle_of_a_delta_run(StepStage::BeforeInputsAreRead, false).await;
    }

    #[cfg(feature = "text-index")]
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_sweep_between_a_delta_run_upload_and_its_commit_keeps_the_upload() {
        sweep_in_the_middle_of_a_delta_run(StepStage::BetweenUploadAndCommit, false).await;
    }

    #[cfg(feature = "text-index")]
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_sweep_while_a_delta_run_publishes_its_commit_keeps_the_upload() {
        sweep_in_the_middle_of_a_delta_run(StepStage::AboutToCommit, false).await;
    }

    #[cfg(feature = "text-index")]
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_crash_between_a_delta_run_upload_and_its_commit_loses_nothing() {
        sweep_in_the_middle_of_a_delta_run(StepStage::BetweenUploadAndCommit, true).await;
    }

    /// A refresh of the restore point window takes the sweep slot only:
    /// it does not wait for a step that holds the gate, and an admin sweep
    /// (the gate, then the slot) waits for it.
    #[tokio::test(start_paused = true)]
    async fn a_window_refresh_does_not_wait_for_a_step() {
        let scheduler = Arc::new(CompactionScheduler::new());
        let gate = scheduler.compaction_guard().await;
        let refresh =
            tokio::time::timeout(Duration::from_secs(1), scheduler.window_refresh_guard())
                .await
                .expect("the refresh waited for the step");
        assert!(refresh.beside_steps().is_some());
        drop(gate);
        assert!(
            tokio::time::timeout(Duration::from_secs(1), scheduler.sweep_guard())
                .await
                .is_err(),
            "an admin sweep must wait for a refresh in progress"
        );
        drop(refresh);
        let admin = scheduler.sweep_guard().await;
        assert!(admin.beside_steps().is_none());
    }

    /// G2: within the allowed skew the cycle judges every cutoff at the
    /// earlier of the two clocks, so the guard never deletes anything that
    /// either the host clock (3.6.0) or the store's clock would keep.
    #[test]
    fn the_cycle_judges_cutoffs_at_the_earlier_clock() {
        fn local() -> chrono::DateTime<chrono::Utc> {
            chrono::DateTime::from_timestamp(1_800_000_000, 0).unwrap()
        }
        let clock = LocalClock(local);
        let probe = |store_offset_secs: i64| {
            StoreClock::Checked(namidb_storage::ClockProbe::from_instants(
                local() + chrono::Duration::seconds(store_offset_secs),
                local(),
                local(),
            ))
        };
        // Store ahead (host slow): the host's time, as 3.6.0 judged.
        assert_eq!(probe(120).now(clock), local());
        // Store behind (host fast): the store's time.
        assert_eq!(
            probe(-120).now(clock),
            local() - chrono::Duration::seconds(119)
        );
        // In step, and with the probe off: the host's time.
        assert_eq!(probe(0).now(clock), local());
        assert_eq!(StoreClock::Unchecked.now(clock), local());
    }

    /// G6: the sweep runs on the first tick and then on every Nth; 1 (the
    /// default) and 0 (treated as 1) sweep every tick.
    /// 3.8: the `Retry-After` of an L0-stall
    /// refusal is what the running pass still needs, judged by the last
    /// pass that merged, within 1..=60 s.
    #[test]
    fn the_l0_stall_retry_after_follows_the_running_pass() {
        let scheduler = CompactionScheduler::new();
        assert_eq!(
            scheduler.l0_stall_retry_after_secs(),
            crate::OVERLOAD_RETRY_AFTER_SECS,
            "nothing measured yet"
        );
        scheduler
            .last_room_pass_ms
            .store(20_000, std::sync::atomic::Ordering::Relaxed);
        assert_eq!(
            scheduler.l0_stall_retry_after_secs(),
            crate::OVERLOAD_RETRY_AFTER_SECS,
            "no pass running"
        );
        scheduler.room_pass_begin();
        let secs = scheduler.l0_stall_retry_after_secs();
        assert!((19..=20).contains(&secs), "{secs}");
        scheduler
            .last_room_pass_ms
            .store(3_600_000, std::sync::atomic::Ordering::Relaxed);
        assert_eq!(
            scheduler.l0_stall_retry_after_secs(),
            L0_STALL_RETRY_AFTER_MAX_SECS
        );
        // A pass that merged nothing does not measure.
        scheduler.room_pass_end(false);
        assert_eq!(
            scheduler
                .last_room_pass_ms
                .load(std::sync::atomic::Ordering::Relaxed),
            3_600_000
        );
        scheduler.room_pass_begin();
        scheduler.room_pass_end(true);
        assert!(
            scheduler
                .last_room_pass_ms
                .load(std::sync::atomic::Ordering::Relaxed)
                < 1_000
        );
    }

    /// 3.8: the pressure threshold follows the soft
    /// stall, or half the hard bound without one.
    #[test]
    fn the_write_pressure_threshold_follows_the_stall_settings() {
        assert_eq!(write_pressure_threshold(24, 64, true), 24);
        assert_eq!(write_pressure_threshold(0, 64, true), 32);
        assert_eq!(write_pressure_threshold(0, 1, true), 1);
        assert_eq!(write_pressure_threshold(0, 0, true), 0);
        assert_eq!(write_pressure_threshold(24, 64, false), 0);
    }

    #[test]
    fn the_sweep_is_due_on_the_first_tick_and_every_nth() {
        let due = |every: u32| -> Vec<u64> {
            let settings = SweepSettings {
                guards: SweepGuards {
                    every_ticks: every,
                    ..SweepGuards::default()
                },
                ..SweepSettings::default()
            };
            (1..=25).filter(|&t| settings.sweep_due(t)).collect()
        };
        assert_eq!(due(1), (1..=25).collect::<Vec<_>>());
        assert_eq!(due(0), (1..=25).collect::<Vec<_>>());
        assert_eq!(due(12), vec![1, 12, 24]);
    }

    /// 3.8: the runtime `analyzerState` overlay of `SHOW INDEXES`.
    #[cfg(feature = "text-index")]
    #[test]
    fn reanalysis_state_overlays_migrating_failed_and_off() {
        use namidb_storage::manifest::TextIndexDescriptor;
        use namidb_storage::text::TextAnalyzer;
        let namespace = "q4-overlay-states";
        let scheduler = CompactionScheduler::new();
        let chosen = TextIndexDescriptor::with_analyzer(
            "chosen_ft".into(),
            "Doc".into(),
            vec!["body".into()],
            TextAnalyzer::Exact,
        );
        let legacy = TextIndexDescriptor {
            analyzer: None,
            ..TextIndexDescriptor::new("legacy_ft".into(), "Doc".into(), vec!["a".into()])
        };
        let pending = TextIndexDescriptor {
            pending_analyzer: Some(TextAnalyzer::Spanish),
            ..TextIndexDescriptor::new("pending_ft".into(), "Doc".into(), vec!["b".into()])
        };
        let state = |descriptor: &TextIndexDescriptor, enabled: bool| {
            text_reanalysis_state_with(&scheduler, namespace, descriptor, enabled)
        };
        // Nothing due: the manifest state stands, whatever the switch says.
        assert_eq!(state(&chosen, true), None);
        assert_eq!(state(&chosen, false), None);
        // Due and waiting for its turn: the manifest state (LEGACY / PENDING).
        assert_eq!(state(&legacy, true), None);
        assert_eq!(state(&pending, true), None);
        // The switch is off.
        assert_eq!(state(&legacy, false), Some("MIGRATION_OFF"));
        assert_eq!(state(&pending, false), Some("MIGRATION_OFF"));
        // The rebuild of one index runs now.
        *scheduler.text_reanalysis.lock().unwrap() = Some(TextReanalysisSlot {
            index: Some("pending_ft".into()),
            prefix: 1,
            started: StartedAt::now(),
        });
        assert_eq!(state(&pending, true), Some("MIGRATING"));
        assert_eq!(state(&legacy, true), None);
        *scheduler.text_reanalysis.lock().unwrap() = None;
        // Five failures: this process stopped trying.
        TEXT_REANALYSIS_RETRY.lock().unwrap().insert(
            (namespace.to_owned(), "legacy_ft".to_owned()),
            (TEXT_REANALYSIS_MAX_FAILURES, Instant::now()),
        );
        assert_eq!(state(&legacy, true), Some("MIGRATION_FAILED"));
        // An ALTER forgets the failures.
        reset_text_reanalysis_failures(namespace, "legacy_ft");
        assert_eq!(state(&legacy, true), None);
    }

    /// A store task cancelled by the runtime's shutdown is a cancelled
    /// pass, logged as information, not "background compaction failed";
    /// a task that failed on its own still is an error.
    #[tokio::test]
    async fn a_store_task_cancelled_by_shutdown_is_not_a_compaction_failure() {
        let task = tokio::spawn(std::future::pending::<()>());
        task.abort();
        let cancelled = task.await.unwrap_err();
        assert!(cancelled.is_cancelled());
        let error = namidb_storage::Error::ObjectStore(object_store::Error::JoinError {
            source: cancelled,
        });
        assert!(super::cancelled_by_runtime_shutdown(&error), "{error}");

        let panicked = tokio::spawn(async { panic!("store task failed") })
            .await
            .unwrap_err();
        assert!(panicked.is_panic());
        let error =
            namidb_storage::Error::ObjectStore(object_store::Error::JoinError { source: panicked });
        assert!(!super::cancelled_by_runtime_shutdown(&error), "{error}");
        let error = namidb_storage::Error::Io(std::io::Error::other("disk"));
        assert!(!super::cancelled_by_runtime_shutdown(&error), "{error}");
    }
}
