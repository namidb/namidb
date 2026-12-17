//! 3.8 W8: the warm-up state of an opened namespace, for a readiness that
//! means "answers at normal latency".
//!
//! Before 3.8 a namespace reported ready (`/v0/health` 200) as soon as it
//! was open, and the open-time warm-up (`prefetch_read_metadata`) ran after
//! that, unseen. The first statements after a start or a wake paid what the
//! warm-up had not read yet, and the first label count or filtered vector
//! search after a restart could outlast the statement timeout on a node that
//! said it was ready.
//!
//! A [`WarmStatus`] records each warm-up phase (pending, running, done,
//! skipped, failed), its time, bytes and items. The phases that decide
//! readiness are the metadata (node and edge SST metadata, search index
//! readers), the vector codes and the full-text metadata and posting heads
//! (each bounded by its share of the range cache's RAM budget, as before),
//! and the label count seeds (bounded by rows, bytes and time, see
//! [`CountSeedBudget`]), then the filter membership partitions of the
//! vector-index filter properties ([`PHASE_FILTER_SETS`], bounded by
//! [`filter_sets_max_wait`]). The sidecar leaves stay a background phase: no
//! statement waits on them the way searches wait on codes and text
//! metadata. Shared builds that other code registers with
//! [`begin_shared_build`] (`before_ready = true`) also hold readiness while
//! they run during the warm-up.
//!
//! Readiness is bounded: past `NAMIDB_READY_MAX_WAIT` (default 60 s) from
//! the open, a warm-up that is still running no longer holds it (state
//! `timed_out`), and a failed phase never does (state `failed`). Once ready,
//! a namespace stays ready: a build that starts later is listed, but does not
//! turn readiness off again.
//!
//! Nothing here makes the warm-up yield to statements: that was the 3.6 r3
//! behaviour that was reverted (see `crate::warm`).

use std::collections::BTreeSet;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde::Serialize;

use crate::read::PinnedSnapshot;

/// Node and edge SST metadata, node-record index pages and the search
/// index readers (vector routing levels, full-text segment readers).
pub const PHASE_METADATA: &str = "metadata";
/// RaBitQ code and id blocks of the opened vector bases.
pub const PHASE_VECTOR_CODES: &str = "vector_codes";
/// FT4 dictionaries, document and version tables and posting-list heads.
pub const PHASE_TEXT_METADATA: &str = "text_metadata";
/// Background label count seeds for labels whose count the manifest cannot
/// answer.
pub const PHASE_COUNT_SEEDS: &str = "count_seeds";
/// Paged node sidecar navigation and leaves (background: not waited for).
pub const PHASE_SIDECAR_LEAVES: &str = "sidecar_leaves";
/// 3.8 (S8): the filter membership partitions of every vector-index filter
/// property, built after the metadata and the count seeds (run by the
/// server: `namidb_query::filter_partition_warm`). Holds readiness for at
/// most [`filter_sets_max_wait`], then goes on in the background.
pub const PHASE_FILTER_SETS: &str = "filter_sets";

/// Env: the longest the filter-set warm-up holds readiness (`20s`, `1500ms`
/// or a number of seconds; default 20 s). Past it the partitions go on
/// building in the background; `0` never holds readiness for them.
pub const FILTER_SETS_MAX_WAIT_ENV: &str = "NAMIDB_WARM_FILTER_SETS_MAX_WAIT";

/// See [`FILTER_SETS_MAX_WAIT_ENV`].
pub fn filter_sets_max_wait() -> Duration {
    env_duration(FILTER_SETS_MAX_WAIT_ENV, Duration::from_secs(20))
}

/// The phases of [`prefetch_read_metadata_with`](crate::read::Snapshot::prefetch_read_metadata_with).
pub const PREFETCH_PHASES: &[&str] = &[
    PHASE_METADATA,
    PHASE_VECTOR_CODES,
    PHASE_TEXT_METADATA,
    PHASE_SIDECAR_LEAVES,
];

/// Env: the longest a running warm-up holds readiness (`60s`, `1500ms` or a
/// number of seconds; default 60 s).
pub const READY_MAX_WAIT_ENV: &str = "NAMIDB_READY_MAX_WAIT";
const DEFAULT_READY_MAX_WAIT: Duration = Duration::from_secs(60);

/// State of one warm-up phase.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum PhaseState {
    Pending,
    Running,
    Done,
    Skipped,
    Failed,
}

impl PhaseState {
    fn finished(self) -> bool {
        matches!(self, Self::Done | Self::Skipped | Self::Failed)
    }
}

#[derive(Debug)]
struct PhaseRecord {
    name: &'static str,
    before_ready: bool,
    state: PhaseState,
    reason: Option<String>,
    started: Option<Instant>,
    elapsed: Option<Duration>,
    bytes: u64,
    items: u64,
}

/// One phase as `/v0/health` reports it.
#[derive(Clone, Debug, Serialize)]
pub struct PhaseReport {
    pub name: &'static str,
    pub state: PhaseState,
    /// Whether readiness waits for this phase.
    pub before_ready: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// Time the phase has run (so far, while running).
    pub elapsed_ms: u64,
    pub bytes: u64,
    pub items: u64,
}

/// A shared build in progress, as `/v0/health` reports it.
#[derive(Clone, Debug, Serialize)]
pub struct SharedBuildReport {
    pub what: String,
    pub elapsed_ms: u64,
    /// Whether it holds readiness while the namespace is still warming.
    pub before_ready: bool,
}

/// The `warm` object of `/v0/health`.
#[derive(Clone, Debug, Serialize)]
pub struct WarmReport {
    /// `off` (no warm-up), `warming`, `warm`, `failed` (a phase failed;
    /// ready anyway) or `timed_out` (still warming past the bound; ready).
    pub state: &'static str,
    /// Whether `/v0/health?ready=warm` answers 200.
    pub ready: bool,
    /// Unix time of the open, in ms.
    pub started_at_ms: u64,
    pub elapsed_ms: u64,
    /// Time from the open to readiness, once ready.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ready_ms: Option<u64>,
    pub max_wait_ms: u64,
    /// `running` while a background phase still runs, else `done`.
    pub background: &'static str,
    pub phases: Vec<PhaseReport>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub shared_builds: Vec<SharedBuildReport>,
}

/// Readiness verdict of [`WarmStatus::readiness`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Readiness {
    pub ready: bool,
    pub state: &'static str,
    /// For a 503: when to ask again.
    pub retry_after: Duration,
}

/// Warm-up state of one opened namespace.
#[derive(Debug)]
pub struct WarmStatus {
    on: bool,
    started: Instant,
    started_unix_ms: u64,
    max_wait: Duration,
    key: OnceLock<String>,
    phases: Mutex<Vec<PhaseRecord>>,
    ready_after: OnceLock<Duration>,
}

impl WarmStatus {
    /// No warm-up runs: state `off`, always ready.
    pub fn off() -> Arc<Self> {
        Arc::new(Self::build(false, Duration::ZERO))
    }

    /// A warm-up that is about to start, with every phase pending.
    pub fn started(max_wait: Duration) -> Arc<Self> {
        Arc::new(Self::build(true, max_wait))
    }

    /// [`Self::started`] with `NAMIDB_READY_MAX_WAIT`, or [`Self::off`] when
    /// `enabled` is false.
    pub fn for_open(enabled: bool) -> Arc<Self> {
        if enabled {
            Self::started(ready_max_wait())
        } else {
            Self::off()
        }
    }

    fn build(on: bool, max_wait: Duration) -> Self {
        let phase = |name, before_ready| PhaseRecord {
            name,
            before_ready,
            state: PhaseState::Pending,
            reason: None,
            started: None,
            elapsed: None,
            bytes: 0,
            items: 0,
        };
        let phases = if on {
            vec![
                phase(PHASE_METADATA, true),
                phase(PHASE_VECTOR_CODES, true),
                phase(PHASE_TEXT_METADATA, true),
                phase(PHASE_COUNT_SEEDS, true),
                phase(PHASE_FILTER_SETS, true),
                phase(PHASE_SIDECAR_LEAVES, false),
            ]
        } else {
            Vec::new()
        };
        let ready_after = OnceLock::new();
        if !on {
            let _ = ready_after.set(Duration::ZERO);
        }
        Self {
            on,
            started: Instant::now(),
            started_unix_ms: SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|since| u64::try_from(since.as_millis()).unwrap_or(u64::MAX))
                .unwrap_or(0),
            max_wait,
            key: OnceLock::new(),
            phases: Mutex::new(phases),
            ready_after,
        }
    }

    /// Whether a warm-up runs at all.
    pub fn is_on(&self) -> bool {
        self.on
    }

    /// The namespace prefix whose [`begin_shared_build`] entries this status
    /// lists (set once, by the warm-up).
    pub fn set_key(&self, key: &str) {
        let _ = self.key.set(key.to_string());
    }

    fn with_phase(&self, name: &str, update: impl FnOnce(&mut PhaseRecord)) {
        if !self.on {
            return;
        }
        {
            let mut phases = self
                .phases
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if let Some(phase) = phases.iter_mut().find(|phase| phase.name == name) {
                update(phase);
            }
        }
        self.note_ready();
    }

    /// `name` started.
    pub fn begin(&self, name: &str) {
        self.with_phase(name, |phase| {
            if phase.state == PhaseState::Pending {
                phase.state = PhaseState::Running;
                phase.started = Some(Instant::now());
            }
        });
    }

    /// Add to `name`'s bytes and items while it runs.
    pub fn progress(&self, name: &str, bytes: u64, items: u64) {
        self.with_phase(name, |phase| {
            phase.bytes = phase.bytes.saturating_add(bytes);
            phase.items = phase.items.saturating_add(items);
        });
    }

    fn end(&self, name: &str, state: PhaseState, reason: Option<String>, bytes: u64, items: u64) {
        self.with_phase(name, |phase| {
            if phase.state.finished() {
                return;
            }
            phase.state = state;
            phase.reason = reason;
            phase.elapsed = Some(phase.started.map_or(Duration::ZERO, |at| at.elapsed()));
            phase.bytes = phase.bytes.saturating_add(bytes);
            phase.items = phase.items.saturating_add(items);
        });
    }

    /// `name` finished, having read `bytes` and handled `items`.
    pub fn finish(&self, name: &str, bytes: u64, items: u64) {
        self.end(name, PhaseState::Done, None, bytes, items);
    }

    /// `name` finished with a note (a budget it stopped at, ...).
    pub fn finish_with(&self, name: &str, reason: impl Into<String>) {
        self.end(name, PhaseState::Done, Some(reason.into()), 0, 0);
    }

    /// `name` did not run, and will not.
    pub fn skip(&self, name: &str, reason: impl Into<String>) {
        self.end(name, PhaseState::Skipped, Some(reason.into()), 0, 0);
    }

    /// `name` stopped on an error.
    pub fn fail(&self, name: &str, reason: impl Into<String>) {
        self.end(name, PhaseState::Failed, Some(reason.into()), 0, 0);
    }

    /// Every phase of `names` that has not finished stopped on `reason`.
    pub fn fail_unfinished(&self, names: &[&str], reason: &str) {
        for name in names {
            self.fail(name, reason);
        }
    }

    /// `name` no longer holds readiness (its time budget passed); it may go
    /// on running in the background.
    pub fn release(&self, name: &str) {
        self.with_phase(name, |phase| phase.before_ready = false);
    }

    fn blocking(&self, phases: &[PhaseRecord]) -> bool {
        phases
            .iter()
            .any(|phase| phase.before_ready && !phase.state.finished())
            || self
                .key
                .get()
                .is_some_and(|key| shared_builds(key).iter().any(|build| build.before_ready))
    }

    fn compute(&self) -> Readiness {
        if !self.on {
            return Readiness {
                ready: true,
                state: "off",
                retry_after: Duration::ZERO,
            };
        }
        let phases = self
            .phases
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let failed = phases.iter().any(|phase| phase.state == PhaseState::Failed);
        let blocking = self.blocking(&phases);
        drop(phases);
        let elapsed = self.started.elapsed();
        let ready_after = self.ready_after.get().copied();
        let waiting = blocking && ready_after.is_none() && elapsed < self.max_wait;
        let state = if waiting {
            "warming"
        } else if failed {
            "failed"
        } else if !blocking {
            "warm"
        } else if ready_after.is_some_and(|after| after < self.max_wait) {
            // Ready already; a build that started since is only listed.
            "warm"
        } else {
            "timed_out"
        };
        let ready = state != "warming";
        // Ask again soon while the warm-up is young, less often later, never
        // past the bound.
        let retry_after = (elapsed / 4)
            .clamp(Duration::from_millis(500), Duration::from_secs(5))
            .min(self.max_wait.saturating_sub(elapsed))
            .max(Duration::from_millis(100));
        Readiness {
            ready,
            state,
            retry_after,
        }
    }

    fn note_ready(&self) {
        if self.ready_after.get().is_some() {
            return;
        }
        let verdict = self.compute();
        if verdict.ready {
            let after = self.started.elapsed();
            if self.ready_after.set(after).is_ok() {
                tracing::info!(
                    state = verdict.state,
                    ready_ms = u64::try_from(after.as_millis()).unwrap_or(u64::MAX),
                    namespace = self.key.get().map(String::as_str).unwrap_or(""),
                    "namespace warm-up: ready"
                );
            }
        }
    }

    /// Whether `/v0/health?ready=warm` should answer 200 now.
    pub fn readiness(&self) -> Readiness {
        self.note_ready();
        self.compute()
    }

    /// Time from the open to readiness, once ready.
    pub fn ready_after(&self) -> Option<Duration> {
        self.ready_after.get().copied()
    }

    /// The `warm` object of `/v0/health`.
    pub fn report(&self) -> WarmReport {
        let verdict = self.readiness();
        let phases = self
            .phases
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let background = if phases
            .iter()
            .any(|phase| !phase.before_ready && phase.state == PhaseState::Running)
        {
            "running"
        } else {
            "done"
        };
        let phase_reports = phases
            .iter()
            .map(|phase| PhaseReport {
                name: phase.name,
                state: phase.state,
                before_ready: phase.before_ready,
                reason: phase.reason.clone(),
                elapsed_ms: duration_ms(
                    phase
                        .elapsed
                        .or_else(|| phase.started.map(|at| at.elapsed()))
                        .unwrap_or(Duration::ZERO),
                ),
                bytes: phase.bytes,
                items: phase.items,
            })
            .collect();
        drop(phases);
        WarmReport {
            state: verdict.state,
            ready: verdict.ready,
            started_at_ms: self.started_unix_ms,
            elapsed_ms: duration_ms(self.started.elapsed()),
            ready_ms: self.ready_after().map(duration_ms),
            max_wait_ms: duration_ms(self.max_wait),
            background,
            phases: phase_reports,
            shared_builds: self
                .key
                .get()
                .map(|key| shared_builds(key))
                .unwrap_or_default(),
        }
    }
}

fn duration_ms(duration: Duration) -> u64 {
    u64::try_from(duration.as_millis()).unwrap_or(u64::MAX)
}

/// `60s`, `1500ms`, `2m` or a plain number of seconds.
pub(crate) fn parse_duration(raw: &str) -> Option<Duration> {
    let raw = raw.trim().to_ascii_lowercase();
    let (number, unit) = match raw.find(|c: char| !c.is_ascii_digit()) {
        Some(at) => raw.split_at(at),
        None => (raw.as_str(), "s"),
    };
    let value: u64 = number.parse().ok()?;
    match unit.trim() {
        "ms" => Some(Duration::from_millis(value)),
        "s" | "" => Some(Duration::from_secs(value)),
        "m" => Some(Duration::from_secs(value.saturating_mul(60))),
        _ => None,
    }
}

fn env_duration(name: &str, default: Duration) -> Duration {
    std::env::var(name)
        .ok()
        .and_then(|raw| parse_duration(&raw))
        .unwrap_or(default)
}

fn env_u64(name: &str, default: u64) -> u64 {
    std::env::var(name)
        .ok()
        .and_then(|raw| raw.trim().replace('_', "").parse().ok())
        .unwrap_or(default)
}

/// `NAMIDB_READY_MAX_WAIT`.
pub fn ready_max_wait() -> Duration {
    env_duration(READY_MAX_WAIT_ENV, DEFAULT_READY_MAX_WAIT)
}

// ── shared builds ───────────────────────────────────────────────────────

#[derive(Debug)]
struct SharedBuild {
    id: u64,
    key: String,
    what: String,
    started: Instant,
    before_ready: bool,
}

fn builds() -> &'static Mutex<Vec<SharedBuild>> {
    static BUILDS: OnceLock<Mutex<Vec<SharedBuild>>> = OnceLock::new();
    BUILDS.get_or_init(|| Mutex::new(Vec::new()))
}

static NEXT_BUILD: AtomicU64 = AtomicU64::new(1);

/// Registration of a shared build; dropping it ends the build.
#[derive(Debug)]
pub struct SharedBuildGuard {
    id: u64,
}

impl Drop for SharedBuildGuard {
    fn drop(&mut self) {
        builds()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .retain(|build| build.id != self.id);
    }
}

/// Register a build that statements of the namespace under `key` (its
/// storage prefix) may wait on: a label count seed, a filter-membership set.
/// It is listed in that namespace's `/v0/health` while the guard lives.
/// With `before_ready`, a namespace that is still warming stays not-ready
/// until it ends (bounded by `NAMIDB_READY_MAX_WAIT`). A statement whose
/// deadline passes while it waits on such a build should note it with
/// `op_timing::note_if_timeout(StopKind::Warming, ...)`, so that it is
/// refused as a retryable `warming`, not a 504.
pub fn begin_shared_build(
    key: impl Into<String>,
    what: impl Into<String>,
    before_ready: bool,
) -> SharedBuildGuard {
    let id = NEXT_BUILD.fetch_add(1, Ordering::Relaxed);
    builds()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .push(SharedBuild {
            id,
            key: key.into(),
            what: what.into(),
            started: Instant::now(),
            before_ready,
        });
    SharedBuildGuard { id }
}

/// The shared builds running for the namespace under `key`.
pub fn shared_builds(key: &str) -> Vec<SharedBuildReport> {
    builds()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .iter()
        .filter(|build| build.key == key)
        .map(|build| SharedBuildReport {
            what: build.what.clone(),
            elapsed_ms: duration_ms(build.started.elapsed()),
            before_ready: build.before_ready,
        })
        .collect()
}

// ── count seeds at open ─────────────────────────────────────────────────

/// Env: labels estimated above this many rows are not seeded at open
/// (default 50,000,000; `0` turns the phase off).
pub const COUNT_SEED_MAX_ROWS_ENV: &str = "NAMIDB_WARM_COUNT_SEED_MAX_ROWS";
/// Env: labels whose SST bytes are estimated above this are not seeded at
/// open (default 8 GiB).
pub const COUNT_SEED_MAX_BYTES_ENV: &str = "NAMIDB_WARM_COUNT_SEED_MAX_BYTES";
/// Env: the longest the seeds hold readiness (default 20 s); a seed running
/// then finishes in the background, and labels not started yet are left to
/// the statements that count them.
pub const COUNT_SEED_MAX_WAIT_ENV: &str = "NAMIDB_WARM_COUNT_SEED_MAX_WAIT";

/// Seeds of one label tried at open before it is left to statements.
const COUNT_SEED_ATTEMPTS: u32 = 3;

/// Env: a read replica reconciles its label counts at open when its node
/// SSTs hold at most this many rows (default 5,000,000; the reconciliation
/// keeps every node's id and labels while it runs, about 100 bytes a node).
pub const COUNT_RECONCILE_MAX_ROWS_ENV: &str = "NAMIDB_WARM_COUNT_RECONCILE_MAX_ROWS";

/// Env: the most bytes of node rows the replica reconciliation may keep
/// while it runs (default a sixteenth of `NAMIDB_MEMORY_MAX_BYTES`, or
/// 512 MiB without a ceiling). Past it, or under memory pressure, the
/// reconciliation stops and the counts are left to statements.
pub const COUNT_RECONCILE_MAX_BYTES_ENV: &str = "NAMIDB_WARM_COUNT_RECONCILE_MAX_BYTES";

/// The default of [`COUNT_RECONCILE_MAX_BYTES_ENV`] under `ceiling`.
fn default_reconcile_max_bytes(ceiling: usize) -> u64 {
    if ceiling == 0 {
        512 << 20
    } else {
        (ceiling / 16) as u64
    }
}

/// Bounds of the open-time count seeds.
#[derive(Clone, Copy, Debug)]
pub struct CountSeedBudget {
    pub max_rows: u64,
    pub max_bytes: u64,
    pub max_wait: Duration,
    /// Replica only: the node rows above which the warm-up does not
    /// reconcile the label counts.
    pub max_reconcile_rows: u64,
    /// Replica only: the bytes of rows the reconciliation may keep (its
    /// memory account; it stops past them or under memory pressure).
    pub max_reconcile_bytes: u64,
}

impl CountSeedBudget {
    pub fn from_env() -> Self {
        Self {
            max_rows: env_u64(COUNT_SEED_MAX_ROWS_ENV, 50_000_000),
            max_bytes: env_u64(COUNT_SEED_MAX_BYTES_ENV, 8 << 30),
            max_wait: env_duration(COUNT_SEED_MAX_WAIT_ENV, Duration::from_secs(20)),
            max_reconcile_rows: env_u64(COUNT_RECONCILE_MAX_ROWS_ENV, 5_000_000),
            max_reconcile_bytes: env_u64(
                COUNT_RECONCILE_MAX_BYTES_ENV,
                default_reconcile_max_bytes(crate::cache_budget::memory_ceiling_bytes()),
            ),
        }
    }
}

/// The replica side of [`warm_count_seeds`]: one `count_nodes` of the first
/// label the snapshot cannot count, which reconciles and installs every
/// label's count at the snapshot's version. It runs in a task of its own:
/// readiness waits for it at most `budget.max_wait`, then it finishes in the
/// background.
async fn warm_count_reconcile(
    pinned: PinnedSnapshot,
    status: &Arc<WarmStatus>,
    budget: CountSeedBudget,
) {
    const PHASE: &str = PHASE_COUNT_SEEDS;
    let unknown: Option<String> = {
        let snapshot = pinned.borrow();
        snapshot
            .observed_labels()
            .into_iter()
            .find(|label| snapshot.cached_node_count(Some(label)).is_none())
    };
    let Some(label) = unknown else {
        status.finish(PHASE, 0, 0);
        return;
    };
    let rows: u64 = pinned
        .manifest
        .index
        .node_descriptors()
        .into_iter()
        .map(|idx| pinned.manifest.manifest.ssts[idx].row_count)
        .fold(0, u64::saturating_add);
    if budget.max_reconcile_rows == 0 || rows > budget.max_reconcile_rows {
        status.skip(
            PHASE,
            format!(
                "replica: {rows} node rows over {COUNT_RECONCILE_MAX_ROWS_ENV} ({}); counts \
                 left to statements",
                budget.max_reconcile_rows
            ),
        );
        return;
    }
    if memory_tight() {
        status.skip(PHASE, "memory pressure: counts left to statements");
        return;
    }
    status.begin(PHASE);
    let task_status = Arc::clone(status);
    // The reconciliation keeps every node's id and labels while it runs: it
    // runs under a memory account of its own (statements run it under
    // theirs), so it stops instead of growing past its bytes or into memory
    // pressure. A stopped reconciliation installs nothing.
    let account: Arc<dyn crate::cancel::MemoryHook> = Arc::new(ReconcileMemory {
        limit: usize::try_from(budget.max_reconcile_bytes).unwrap_or(usize::MAX),
        used: std::sync::atomic::AtomicUsize::new(0),
    });
    let task = tokio::spawn(async move {
        let counted = crate::cancel::with_memory_hook(
            Some(account),
            pinned.borrow().count_nodes(Some(&label)),
        )
        .await;
        match counted {
            Ok(_) => task_status.finish(PHASE, 0, 1),
            Err(crate::Error::MemoryLimit) => task_status.skip(
                PHASE,
                format!(
                    "replica: the reconciliation went over {COUNT_RECONCILE_MAX_BYTES_ENV} ({}) \
                     or met memory pressure; counts left to statements",
                    budget.max_reconcile_bytes
                ),
            ),
            Err(error) => task_status.fail(PHASE, format!("replica count reconciliation: {error}")),
        }
    });
    if tokio::time::timeout(budget.max_wait, task).await.is_err() {
        // Still counting: readiness no longer waits; the task records the
        // phase when it ends.
        status.release(PHASE);
    }
}

/// The memory account of the replica reconciliation: refuses more retained
/// rows past `limit` bytes, and stops it under memory pressure.
struct ReconcileMemory {
    limit: usize,
    used: std::sync::atomic::AtomicUsize,
}

impl crate::cancel::MemoryHook for ReconcileMemory {
    fn retain(&self, bytes: usize) -> bool {
        let used = self
            .used
            .fetch_add(bytes, Ordering::Relaxed)
            .saturating_add(bytes);
        used <= self.limit && !memory_tight()
    }

    fn probe(&self) -> bool {
        !memory_tight()
    }

    fn release(&self, bytes: usize) {
        let mut used = self.used.load(Ordering::Relaxed);
        loop {
            match self.used.compare_exchange_weak(
                used,
                used.saturating_sub(bytes),
                Ordering::Relaxed,
                Ordering::Relaxed,
            ) {
                Ok(_) => return,
                Err(now) => used = now,
            }
        }
    }

    fn hold(&self, bytes: usize) -> bool {
        self.retain(bytes)
    }
}

/// Rows and SST bytes of `label` in the node SSTs of `owned`: an upper
/// bound (an overlapping row is counted in every SST that holds it; the
/// seed reads only structural columns, far less than these bytes).
fn label_estimate(owned: &crate::read::OwnedSnapshot, label: &str) -> (u64, u64) {
    let manifest = &owned.manifest.manifest;
    let label_id = manifest.label_dict.id(label).map(|id| id.get());
    let mut rows = 0_u64;
    let mut bytes = 0_u64;
    for idx in owned.manifest.index.node_descriptors() {
        let desc = &manifest.ssts[idx];
        let in_label = match &desc.label_index {
            Some(index) if !index.per_label_counts.is_empty() => label_id
                .and_then(|id| {
                    index
                        .per_label_counts
                        .iter()
                        .find(|(candidate, _)| *candidate == id)
                        .map(|(_, count)| *count)
                })
                .unwrap_or(0),
            _ if !desc.scope.is_empty() => {
                if desc.scope == label {
                    desc.row_count
                } else {
                    0
                }
            }
            _ => desc.row_count,
        };
        rows = rows.saturating_add(in_label);
        if desc.row_count > 0 {
            let share = u128::from(desc.size_bytes) * u128::from(in_label.min(desc.row_count))
                / u128::from(desc.row_count);
            bytes = bytes.saturating_add(u64::try_from(share).unwrap_or(u64::MAX));
        }
    }
    (rows, bytes)
}

fn memory_tight() -> bool {
    crate::background::memory_pressure() >= crate::background::MemoryPressure::Reclaim
}

/// Seed, one label at a time (smallest first), the exact count of every
/// label whose count the snapshot cannot answer from metadata, within
/// `budget`, recording the [`PHASE_COUNT_SEEDS`] phase on `status`. `load`
/// returns the namespace's current published snapshot (`None` once it is
/// gone). Each seed is the same background seed a counting statement starts
/// (see `Snapshot::count_nodes`); a statement that counts a label before its
/// seed has finished counts it itself, as before (or, with
/// `NAMIDB_COUNT_WAIT_FOR_SEED=1`, waits for the seed).
///
/// A read replica's snapshot has no background seeds (its cache belongs to
/// one manifest version): there the warm-up runs, once, the reconciliation
/// the first counting statement would run (every node's id and labels, all
/// label counts installed at that version), when the namespace's node rows
/// are at most [`CountSeedBudget::max_reconcile_rows`].
pub async fn warm_count_seeds<L>(mut load: L, status: &Arc<WarmStatus>, budget: CountSeedBudget)
where
    L: FnMut() -> Option<PinnedSnapshot> + Send,
{
    const PHASE: &str = PHASE_COUNT_SEEDS;
    if budget.max_rows == 0 {
        status.skip(PHASE, format!("{COUNT_SEED_MAX_ROWS_ENV}=0"));
        return;
    }
    let Some(pinned) = load() else {
        status.skip(PHASE, "namespace closed");
        return;
    };
    let Some(cache) = pinned.property_index_cache.clone() else {
        status.skip(PHASE, "no count ledger on this snapshot");
        return;
    };
    if cache.count_seeds_off() {
        warm_count_reconcile(pinned, status, budget).await;
        return;
    }
    let mut labels: Vec<(u64, String)> = Vec::new();
    let mut over_budget = 0_u64;
    {
        let snapshot = pinned.borrow();
        for label in snapshot.observed_labels() {
            if snapshot.cached_node_count(Some(&label)).is_some() {
                continue;
            }
            let (rows, bytes) = label_estimate(&pinned, &label);
            if rows > budget.max_rows || bytes > budget.max_bytes {
                over_budget += 1;
                continue;
            }
            labels.push((rows, label));
        }
    }
    drop(pinned);
    labels.sort();
    status.begin(PHASE);
    if labels.is_empty() {
        if over_budget > 0 {
            status.finish_with(
                PHASE,
                format!("{over_budget} label(s) over the row/byte budget left to statements"),
            );
        } else {
            status.finish(PHASE, 0, 0);
        }
        return;
    }
    let started = Instant::now();
    let mut seeded = 0_u64;
    let mut left = 0_u64;
    let mut released = false;
    let mut failed = 0_u64;
    'labels: for (index, (_, label)) in labels.iter().enumerate() {
        let single: BTreeSet<String> = [label.clone()].into_iter().collect();
        // Seeds of this label that ended without a count (a store error, or a
        // commit that poisoned it): after a few, the label is the statements'.
        let mut attempts = 0_u32;
        loop {
            if memory_tight() {
                status.skip(PHASE, "memory pressure: seeds left to statements");
                return;
            }
            let Some(pinned) = load() else {
                status.skip(PHASE, "namespace closed");
                return;
            };
            if pinned.borrow().cached_node_count(Some(label)).is_some() {
                seeded += 1;
                status.progress(PHASE, 0, 1);
                break;
            }
            if !cache.count_seed_running() {
                if started.elapsed() >= budget.max_wait {
                    // Out of time: no new seed; the rest is the
                    // statements' (each starts its own seed).
                    left = (labels.len() - index) as u64;
                    break 'labels;
                }
                if attempts >= COUNT_SEED_ATTEMPTS {
                    failed += 1;
                    break;
                }
                // Fails while another seed runs or when a commit moved past
                // this snapshot; the next round tries again on the newer one.
                if crate::read::spawn_count_seed(pinned.arc(), single.clone(), BTreeSet::new()) {
                    attempts += 1;
                }
            }
            drop(pinned);
            if !released && started.elapsed() >= budget.max_wait {
                // The running seed finishes in the background; readiness
                // no longer waits for it.
                status.release(PHASE);
                released = true;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    }
    if left > 0 || over_budget > 0 || failed > 0 {
        status.finish_with(
            PHASE,
            format!(
                "seeded {seeded}; {left} label(s) past the time budget, {over_budget} over \
                 the row/byte budget and {failed} whose seed failed left to statements"
            ),
        );
    } else {
        status.finish(PHASE, 0, 0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn off_is_ready_at_once() {
        let status = WarmStatus::off();
        let verdict = status.readiness();
        assert!(verdict.ready);
        assert_eq!(verdict.state, "off");
        let report = status.report();
        assert!(report.phases.is_empty());
        assert_eq!(report.ready_ms, Some(0));
    }

    #[test]
    fn ready_once_every_before_ready_phase_finished() {
        let status = WarmStatus::started(Duration::from_secs(60));
        assert_eq!(status.readiness().state, "warming");
        status.begin(PHASE_METADATA);
        status.finish(PHASE_METADATA, 10, 3);
        status.finish(PHASE_VECTOR_CODES, 1000, 1);
        status.skip(PHASE_TEXT_METADATA, "no text index");
        assert!(!status.readiness().ready);
        status.begin(PHASE_COUNT_SEEDS);
        status.begin(PHASE_SIDECAR_LEAVES);
        assert!(!status.readiness().ready);
        status.finish(PHASE_COUNT_SEEDS, 0, 2);
        // The filter-set partitions come after the count seeds and hold
        // readiness too.
        assert!(!status.readiness().ready);
        status.begin(PHASE_FILTER_SETS);
        assert!(!status.readiness().ready);
        status.finish(PHASE_FILTER_SETS, 0, 2);
        // The sidecar leaves are a background phase.
        let verdict = status.readiness();
        assert!(verdict.ready, "{verdict:?}");
        assert_eq!(verdict.state, "warm");
        let report = status.report();
        assert_eq!(report.background, "running");
        assert!(report.ready_ms.is_some());
        let metadata = &report.phases[0];
        assert_eq!(metadata.state, PhaseState::Done);
        assert_eq!((metadata.bytes, metadata.items), (10, 3));
        let text = report
            .phases
            .iter()
            .find(|phase| phase.name == PHASE_TEXT_METADATA)
            .unwrap();
        assert_eq!(text.state, PhaseState::Skipped);
        assert_eq!(text.reason.as_deref(), Some("no text index"));
    }

    #[test]
    fn a_failed_phase_is_ready_with_state_failed() {
        let status = WarmStatus::started(Duration::from_secs(60));
        status.begin(PHASE_METADATA);
        status.fail_unfinished(PREFETCH_PHASES, "memory limit");
        // The count seeds and the filter sets still run and hold readiness.
        assert!(!status.readiness().ready);
        status.finish(PHASE_COUNT_SEEDS, 0, 0);
        assert!(!status.readiness().ready);
        status.skip(PHASE_FILTER_SETS, "nothing to warm");
        let verdict = status.readiness();
        assert!(verdict.ready);
        assert_eq!(verdict.state, "failed");
    }

    #[test]
    fn the_bound_ends_the_wait() {
        // A 1 s bound (it was 30 ms, which a loaded machine could pass
        // before the first readiness check).
        let bound = Duration::from_secs(1);
        let status = WarmStatus::started(bound);
        status.begin(PHASE_METADATA);
        let first = status.readiness();
        assert!(!first.ready);
        // The hint never points past the bound.
        let retry = first.retry_after;
        assert!(retry <= bound, "{retry:?}");
        std::thread::sleep(bound + Duration::from_millis(100));
        let verdict = status.readiness();
        assert!(verdict.ready);
        assert_eq!(verdict.state, "timed_out");
    }

    #[test]
    fn a_released_phase_no_longer_holds_readiness() {
        let status = WarmStatus::started(Duration::from_secs(60));
        for phase in PREFETCH_PHASES {
            status.finish(phase, 0, 0);
        }
        status.begin(PHASE_COUNT_SEEDS);
        status.begin(PHASE_FILTER_SETS);
        assert!(!status.readiness().ready);
        status.release(PHASE_COUNT_SEEDS);
        assert!(!status.readiness().ready, "the filter sets still hold it");
        status.release(PHASE_FILTER_SETS);
        assert!(status.readiness().ready);
        assert_eq!(status.report().background, "running");
    }

    #[test]
    fn shared_builds_hold_readiness_only_while_warming() {
        let key = "w8-test/shared-builds";
        let status = WarmStatus::started(Duration::from_secs(60));
        status.set_key(key);
        for phase in PREFETCH_PHASES {
            status.finish(phase, 0, 0);
        }
        status.finish(PHASE_FILTER_SETS, 0, 0);
        let build = begin_shared_build(key, "filter_sets", true);
        let other = begin_shared_build("w8-test/other", "filter_sets", true);
        status.finish(PHASE_COUNT_SEEDS, 0, 0);
        assert!(!status.readiness().ready, "a before-ready build holds it");
        assert_eq!(status.report().shared_builds.len(), 1);
        drop(build);
        assert!(status.readiness().ready);
        // Ready is latched: a later build is listed, readiness stays.
        let late = begin_shared_build(key, "count_seed", true);
        let report = status.report();
        assert!(report.ready);
        assert_eq!(report.state, "warm");
        assert_eq!(report.shared_builds[0].what, "count_seed");
        drop(late);
        drop(other);
        assert!(status.report().shared_builds.is_empty());
    }

    #[test]
    fn durations_parse() {
        assert_eq!(parse_duration("60"), Some(Duration::from_secs(60)));
        assert_eq!(parse_duration("60s"), Some(Duration::from_secs(60)));
        assert_eq!(parse_duration("1500ms"), Some(Duration::from_millis(1500)));
        assert_eq!(parse_duration(" 2m "), Some(Duration::from_secs(120)));
        assert_eq!(parse_duration("x"), None);
        assert_eq!(parse_duration("5h"), None);
    }
}
