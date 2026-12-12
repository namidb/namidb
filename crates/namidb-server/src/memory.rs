//! Process-wide resident-memory admission and pressure relief.
//!
//! `NAMIDB_CACHE_MAX_BYTES` bounds retained cache entries, not the complete
//! process. A loader also owns memtables, transactional indexes, active query
//! rows, allocator arenas, and transient flush/compaction buffers. This
//! governor observes RSS/working-set bytes directly and provides a second,
//! opt-in ceiling for admitting new Cypher work.

use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use std::{collections::HashSet, path::PathBuf};

/// Disabled by default for backward compatibility.
pub const DEFAULT_MEMORY_MAX_BYTES: usize = 0;
/// Fraction of a finite cgroup hard limit used by the `auto` admission rail.
///
/// The remaining ten percent is deliberately outside NamiDB's admission
/// ceiling. It covers allocations already in flight, allocator/runtime
/// overhead, and the delay between two 500 ms watchdog samples before the
/// kernel's OOM killer reaches the container limit.
pub const AUTO_MEMORY_LIMIT_PERCENT: usize = 90;
/// Share of `NAMIDB_MEMORY_MAX_BYTES` one query may use for its working set
/// when `NAMIDB_QUERY_MEMORY_MAX_BYTES` is `auto` (the default).
///
/// Half the ceiling lets the largest admitted query coexist with the
/// memtable, the caches and a few smaller queries, and still covers the
/// copies the HTTP response makes of the result.
pub const AUTO_QUERY_MEMORY_PERCENT: usize = 50;
/// Share of `NAMIDB_MEMORY_MAX_BYTES` that all in-flight queries together
/// may reserve for working memory. The rest is for everything the
/// per-query accounting does not see: memtables, caches, flush and
/// compaction buffers, connection state.
pub const QUERY_MEMORY_POOL_PERCENT: usize = 75;
/// Share of the memory available to the process (the smaller of physical
/// memory and a finite cgroup limit) one query may use when
/// `NAMIDB_QUERY_MEMORY_MAX_BYTES` is `auto` and no process ceiling is
/// configured. Before this default a server without
/// `NAMIDB_MEMORY_MAX_BYTES` had no per-query bound at all, so one query
/// could grow until the kernel killed the process.
pub const AUTO_QUERY_MEMORY_SYSTEM_PERCENT: usize = 25;

const CGROUP_ROOT: &str = "/sys/fs/cgroup";
const SELF_CGROUP: &str = "/proc/self/cgroup";
// cgroup v1 reports values close to i64::MAX for "unlimited" instead of a
// textual `max`. No realistic container allocation belongs in this range.
const CGROUP_V1_UNLIMITED_FLOOR: u128 = 1u128 << 60;

const RECLAIM_PERCENT: usize = 90;
const RESUME_PERCENT: usize = 80;
const HARD_RECLAIM_COOLDOWN: Duration = Duration::from_secs(1);

// 3.6 c-cold: trim the allocator before clearing the read caches.
/// `NAMIDB_CONCURRENT_WRITES_FORK_PRESSURE_GATE=0`: a concurrent-write fork
/// starts whatever the process's resident memory (3.6). By default a
/// statement runs on the writer instead while the process is at or above
/// the reclaim threshold.
pub const FORK_PRESSURE_GATE_ENV: &str = "NAMIDB_CONCURRENT_WRITES_FORK_PRESSURE_GATE";

fn fork_pressure_gate() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var(FORK_PRESSURE_GATE_ENV).map_or(true, |value| value.trim() != "0")
    })
}

/// `NAMIDB_RECLAIM_TRIM_FIRST=0`: every reclaim clears the caches (3.5.5).
pub const RECLAIM_TRIM_FIRST_ENV: &str = "NAMIDB_RECLAIM_TRIM_FIRST";
/// Shortest gap between two trim-only reclaims.
const TRIM_ONLY_MIN_INTERVAL: Duration = Duration::from_secs(30);
static RECLAIM_TRIM_ONLY: AtomicU64 = AtomicU64::new(0);
static RECLAIM_CLEARED: AtomicU64 = AtomicU64::new(0);
/// 3.8: reclaim passes a partial shed of the elastic cache tiers was enough
/// for (`namidb_storage::cache_governor::shed`).
static RECLAIM_SHED: AtomicU64 = AtomicU64::new(0);

fn reclaim_trim_first() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(
            std::env::var(RECLAIM_TRIM_FIRST_ENV)
                .map(|value| value.trim().to_ascii_lowercase())
                .as_deref(),
            Ok("0" | "false" | "off" | "no")
        )
    })
}

/// Reclaim passes that only trimmed the allocator, and passes that cleared
/// the read caches (3.6 c-cold).
pub fn reclaim_outcomes() -> (u64, u64) {
    (
        RECLAIM_TRIM_ONLY.load(Ordering::Relaxed),
        RECLAIM_CLEARED.load(Ordering::Relaxed),
    )
}

/// Reclaim passes that a partial shed of the elastic cache tiers was enough
/// for, without clearing every cache (3.8).
pub fn reclaim_sheds() -> u64 {
    RECLAIM_SHED.load(Ordering::Relaxed)
}
const WATCHDOG_INTERVAL: Duration = Duration::from_millis(500);
/// How often a statement waiting for memory headroom re-samples it.
const ADMISSION_POLL: Duration = Duration::from_millis(25);
/// How long an unbroken run of refused admissions has to last before it stops
/// reading as a transient spike and starts being logged as an outage.
const SUSTAINED_PRESSURE_SECS: u64 = 10;
/// A rejection run ends when nothing has been refused for this long. Sized
/// well above the one-second logging window so an ordinary retry cadence
/// keeps a genuine outage's run alive.
const STREAK_GAP_SECS: u64 = 5;
/// How many in-flight statements a pressure line names, and how much of each.
const PRESSURE_HOLDERS_LOGGED: usize = 3;
const PRESSURE_STATEMENT_CHARS: usize = 160;

/// Cut a statement to at most [`PRESSURE_STATEMENT_CHARS`] CHARACTERS.
///
/// `String::truncate` takes a BYTE offset and panics when it lands inside a
/// multi-byte character — and the release profile sets `panic = "abort"`, so
/// on a non-ASCII statement that would have killed the process from the
/// memory-rejection path: a crash introduced by the very diagnostic meant to
/// explain crashes. Counting characters cannot land mid-character.
fn clamp_statement(statement: &str) -> String {
    match statement.char_indices().nth(PRESSURE_STATEMENT_CHARS) {
        Some((byte_offset, _)) => format!("{}…", &statement[..byte_offset]),
        None => statement.to_string(),
    }
}

/// Parse an exact-byte process ceiling or resolve `auto` from the current
/// container's finite cgroup memory limit.
///
/// `auto` intentionally fails startup when the process has no finite cgroup
/// limit. Falling back to a percentage of host RAM would be unsafe on a shared
/// machine and silently resolving to zero would disable the very safety rail
/// the operator requested.
pub fn resolve_memory_max_bytes(raw: &str) -> Result<usize, String> {
    let raw = raw.trim();
    if raw.eq_ignore_ascii_case("auto") {
        let hard_limit = finite_cgroup_memory_limit_bytes().ok_or_else(|| {
            "NAMIDB_MEMORY_MAX_BYTES=auto requires a finite cgroup memory limit; \
             set an exact byte count or start the container with --memory/Compose mem_limit"
                .to_string()
        })?;
        return Ok(percent(hard_limit, AUTO_MEMORY_LIMIT_PERCENT));
    }
    raw.parse::<usize>().map_err(|error| {
        format!("NAMIDB_MEMORY_MAX_BYTES must be an exact byte count, 0, or auto: {error}")
    })
}

/// Parse the per-query working-memory budget (`NAMIDB_QUERY_MEMORY_MAX_BYTES`).
///
/// `auto` derives it from the process ceiling: [`AUTO_QUERY_MEMORY_PERCENT`]
/// of `memory_max_bytes`. Without a ceiling it is
/// [`AUTO_QUERY_MEMORY_SYSTEM_PERCENT`] of the memory available to the
/// process (physical memory, or a smaller cgroup limit), so a single query
/// can never take the whole machine by default; it is off only where that
/// memory cannot be read. `0` disables the budget; any other value is an
/// exact byte count and also applies without a process ceiling.
pub fn resolve_query_memory_max_bytes(raw: &str, memory_max_bytes: usize) -> Result<usize, String> {
    resolve_query_memory_max_bytes_with(raw, memory_max_bytes, namidb_query::system_memory_bytes())
}

/// [`resolve_query_memory_max_bytes`] with the available memory passed in.
pub fn resolve_query_memory_max_bytes_with(
    raw: &str,
    memory_max_bytes: usize,
    system_memory_bytes: Option<usize>,
) -> Result<usize, String> {
    let raw = raw.trim();
    if raw.is_empty() || raw.eq_ignore_ascii_case("auto") {
        if memory_max_bytes == 0 {
            return Ok(system_memory_bytes
                .map_or(0, |bytes| percent(bytes, AUTO_QUERY_MEMORY_SYSTEM_PERCENT)));
        }
        return Ok(percent(memory_max_bytes, AUTO_QUERY_MEMORY_PERCENT));
    }
    raw.parse::<usize>().map_err(|error| {
        format!("NAMIDB_QUERY_MEMORY_MAX_BYTES must be an exact byte count, 0, or auto: {error}")
    })
}

/// Current finite cgroup hard limit, if one is configured.
///
/// cgroup v2 is preferred. The v1 fallback keeps the official image safe on
/// older Docker hosts. Errors and the respective unlimited sentinels return
/// `None`; callers decide whether absence is fatal.
pub fn finite_cgroup_memory_limit_bytes() -> Option<usize> {
    cgroup_memory_limit_paths()
        .into_iter()
        .find_map(|(path, v1)| {
            std::fs::read_to_string(path)
                .ok()
                .and_then(|raw| parse_cgroup_limit(&raw, v1))
        })
}

fn parse_cgroup_limit(raw: &str, v1: bool) -> Option<usize> {
    let raw = raw.trim();
    if raw.is_empty() || raw.eq_ignore_ascii_case("max") {
        return None;
    }
    let bytes = raw.parse::<u128>().ok()?;
    if bytes == 0 || (v1 && bytes >= CGROUP_V1_UNLIMITED_FLOOR) {
        return None;
    }
    usize::try_from(bytes).ok()
}

fn cgroup_memory_limit_paths() -> Vec<(PathBuf, bool)> {
    let mut candidates = Vec::new();
    if let Ok(membership) = std::fs::read_to_string(SELF_CGROUP) {
        for line in membership.lines() {
            let mut fields = line.splitn(3, ':');
            let Some(_hierarchy) = fields.next() else {
                continue;
            };
            let Some(controllers) = fields.next() else {
                continue;
            };
            let Some(relative) = fields.next() else {
                continue;
            };
            if controllers.is_empty() {
                if let Some(mut directory) = cgroup_directory(CGROUP_ROOT, relative) {
                    directory.push("memory.max");
                    candidates.push((directory, false));
                }
            } else if controllers
                .split(',')
                .any(|controller| controller == "memory")
            {
                if let Some(mut directory) =
                    cgroup_directory(&format!("{CGROUP_ROOT}/memory"), relative)
                {
                    directory.push("memory.limit_in_bytes");
                    candidates.push((directory, true));
                }
            }
        }
    }

    // Container cgroup namespaces commonly expose the current group directly
    // at the mount root. These fallbacks also cover hosts where
    // `/proc/self/cgroup` is hidden but the controller file is mounted.
    candidates.push((PathBuf::from(CGROUP_ROOT).join("memory.max"), false));
    candidates.push((
        PathBuf::from(CGROUP_ROOT)
            .join("memory")
            .join("memory.limit_in_bytes"),
        true,
    ));

    let mut seen = HashSet::new();
    candidates.retain(|(path, _)| seen.insert(path.clone()));
    candidates
}

fn cgroup_directory(root: &str, relative: &str) -> Option<PathBuf> {
    let mut out = PathBuf::from(root);
    for component in std::path::Path::new(relative).components() {
        match component {
            std::path::Component::RootDir | std::path::Component::CurDir => {}
            std::path::Component::Normal(component) => out.push(component),
            // The membership path is kernel-owned, nevertheless refuse
            // traversal rather than allowing a malformed mount/proc fixture
            // to make startup read an arbitrary host file.
            std::path::Component::ParentDir | std::path::Component::Prefix(_) => return None,
        }
    }
    Some(out)
}

#[derive(Debug, Default)]
struct ReclaimState {
    running: bool,
    last_started: Option<Instant>,
}

/// A rejected admission with the current measured resident set and any
/// conservative working-set headroom requested before allocating.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MemoryPressure {
    pub resident_bytes: usize,
    pub requested_headroom_bytes: usize,
    pub max_bytes: usize,
}

/// Process-wide memory governor shared by HTTP, Bolt, and every namespace.
#[derive(Debug)]
pub struct MemoryGovernor {
    max_bytes: usize,
    reclaim_bytes: usize,
    resume_bytes: usize,
    resident_bytes: AtomicUsize,
    pressure_active: AtomicBool,
    /// Set on the governor that runs the process watchdog: only it publishes
    /// its samples to storage's maintenance memory gate, so a governor built
    /// for one request path (or a test) cannot hold maintenance back.
    publishes_pressure: AtomicBool,
    /// At most one blocking-pool reclaim job may be queued or running.
    ///
    /// `ReclaimState::running` protects the actual cache clear, but setting it
    /// only inside the blocking closure is too late: a request burst could
    /// enqueue hundreds of closures first. This gate spans queue + execution.
    reclaim_job_scheduled: AtomicBool,
    /// Completion generation for hard-limit admissions that arrived while the
    /// one reclaim job was already queued. A watch channel avoids lost wakeups
    /// without retaining one task per notification.
    reclaim_completed: tokio::sync::watch::Sender<u64>,
    reclaim_state: Mutex<ReclaimState>,
    reclaim_events: AtomicU64,
    rejected_queries: AtomicU64,
    /// Monotonic base for [`Self::last_rejection_warn_secs`].
    created_at: Instant,
    /// Whole seconds since `created_at`, offset by one so zero means "never",
    /// of the last rejection WARN. Rate-limits pressure logging to one line
    /// per second: enough to make sustained pressure greppable without
    /// letting a retry storm own the log.
    last_rejection_warn_secs: AtomicU64,
    /// Start of the current unbroken run of rejections, in the same offset
    /// seconds; zero means "not currently rejecting". A run that outlives
    /// [`SUSTAINED_PRESSURE_SECS`] stops being a transient spike and starts
    /// being an outage, and is logged as one.
    rejection_streak_started_secs: AtomicU64,
    /// When the last refusal arrived, so a run can expire on a quiet gap
    /// rather than on a single successful admission.
    last_rejection_secs: AtomicU64,
    /// 3.6 c-cold: when the last trim-only reclaim ran, in milliseconds
    /// since `created_at` plus one (zero: never).
    last_trim_only_millis: AtomicU64,
    /// In-flight statements, for naming the queries that are actually holding
    /// the memory when an admission is refused. Set once at server start;
    /// absent in embedded/unit contexts, which simply log without statements.
    query_registry: std::sync::OnceLock<Arc<crate::metrics::QueryRegistry>>,
    /// Working-set headroom promised to authenticated Bolt requests that have
    /// passed RSS admission but have not finished decode/execution yet.
    reserved_headroom_bytes: AtomicUsize,
    admin_flush_gate: Arc<tokio::sync::Semaphore>,
    /// Compaction drains get their OWN single-flight gate. Sharing the flush
    /// gate would let an operator drain — which legitimately runs for minutes
    /// — hold the memory-pressure escape hatch shut for its whole duration,
    /// so the one operation that relieves pressure would be unavailable
    /// exactly while the server was under it.
    admin_compact_gate: Arc<tokio::sync::Semaphore>,
    /// Per-query working-memory budget in bytes (issue #203); zero disables
    /// it. Already clamped to the shared pool's capacity.
    query_memory_max_bytes: usize,
    /// Working-memory pool shared by every in-flight query, present when a
    /// process ceiling is configured.
    query_memory_pool: Option<Arc<namidb_query::QueryMemoryPool>>,
    /// Running queries stopped because the process reached its ceiling.
    query_memory_process_stops: AtomicU64,
    /// How long a new statement waits in line for memory headroom before it
    /// is refused (zero: refuse at once, the historical behaviour). A
    /// burst that briefly pushes resident memory to the ceiling used to turn
    /// straight into 503s even though the running queries were about to
    /// finish and give their memory back; queued work now waits for that.
    admission_wait: Duration,
    /// How resident memory is sampled; a fixed value in tests, where other
    /// tests sharing the process move the real resident set at random.
    resident_sampler: fn() -> Option<usize>,
    /// 3.7: how long an admission may reuse the previous admission's
    /// resident-memory sample instead of reading procfs again (zero: sample
    /// on every admission). Only a sample below the reclaim threshold is
    /// reused; see [`Self::recent_admission_sample`].
    sample_reuse: Duration,
    /// When an admission last sampled, in nanoseconds since `created_at`
    /// plus one (zero: never).
    last_admission_sample_nanos: AtomicU64,
}

/// Default for [`MemoryGovernor`]'s admission sample reuse window, and the
/// variable that overrides it (milliseconds; `0` samples every admission).
const SAMPLE_REUSE_DEFAULT: Duration = Duration::from_millis(2);
pub const SAMPLE_REUSE_ENV: &str = "NAMIDB_MEMORY_SAMPLE_REUSE_MS";

fn sample_reuse_from_env() -> Duration {
    static REUSE: std::sync::OnceLock<Duration> = std::sync::OnceLock::new();
    *REUSE.get_or_init(|| match std::env::var(SAMPLE_REUSE_ENV) {
        Ok(v) => v
            .trim()
            .parse::<u64>()
            .map(Duration::from_millis)
            .unwrap_or(SAMPLE_REUSE_DEFAULT),
        Err(_) => SAMPLE_REUSE_DEFAULT,
    })
}

/// RAII reservation against [`MemoryGovernor`]'s total-memory ceiling.
///
/// The session retains this from pre-decode admission through request
/// handling. Cancellation and every error path release it automatically.
#[derive(Debug)]
pub struct MemoryHeadroomReservation {
    governor: Arc<MemoryGovernor>,
    bytes: usize,
}

impl Drop for MemoryHeadroomReservation {
    fn drop(&mut self) {
        if self.bytes > 0 {
            let previous = self
                .governor
                .reserved_headroom_bytes
                .fetch_sub(self.bytes, Ordering::AcqRel);
            debug_assert!(previous >= self.bytes);
        }
    }
}

impl MemoryGovernor {
    pub fn new(max_bytes: usize) -> Self {
        let (reclaim_completed, _) = tokio::sync::watch::channel(0);
        Self {
            max_bytes,
            reclaim_bytes: percent(max_bytes, RECLAIM_PERCENT),
            resume_bytes: percent(max_bytes, RESUME_PERCENT),
            resident_bytes: AtomicUsize::new(0),
            pressure_active: AtomicBool::new(false),
            publishes_pressure: AtomicBool::new(false),
            reclaim_job_scheduled: AtomicBool::new(false),
            reclaim_completed,
            reclaim_state: Mutex::new(ReclaimState::default()),
            reclaim_events: AtomicU64::new(0),
            rejected_queries: AtomicU64::new(0),
            created_at: Instant::now(),
            last_rejection_warn_secs: AtomicU64::new(0),
            rejection_streak_started_secs: AtomicU64::new(0),
            last_rejection_secs: AtomicU64::new(0),
            last_trim_only_millis: AtomicU64::new(0),
            query_registry: std::sync::OnceLock::new(),
            reserved_headroom_bytes: AtomicUsize::new(0),
            admin_flush_gate: Arc::new(tokio::sync::Semaphore::new(1)),
            admin_compact_gate: Arc::new(tokio::sync::Semaphore::new(1)),
            query_memory_max_bytes: 0,
            query_memory_pool: None,
            query_memory_process_stops: AtomicU64::new(0),
            admission_wait: Duration::ZERO,
            resident_sampler: sample_resident_bytes,
            sample_reuse: sample_reuse_from_env(),
            last_admission_sample_nanos: AtomicU64::new(0),
        }
        .with_query_memory_max_bytes(percent(max_bytes, AUTO_QUERY_MEMORY_PERCENT))
    }

    /// Set the per-query working-memory budget (issue #203). Zero disables
    /// it. With a process ceiling, queries also reserve from a pool of
    /// [`QUERY_MEMORY_POOL_PERCENT`] of it, and a budget larger than that
    /// pool is clamped to it. [`Self::new`] starts from the `auto` value.
    pub fn with_query_memory_max_bytes(mut self, per_query_bytes: usize) -> Self {
        let pool_bytes = percent(self.max_bytes, QUERY_MEMORY_POOL_PERCENT);
        if per_query_bytes == 0 {
            self.query_memory_max_bytes = 0;
            self.query_memory_pool = None;
        } else if self.max_bytes > 0 {
            self.query_memory_max_bytes = per_query_bytes.min(pool_bytes).max(1);
            self.query_memory_pool = Some(Arc::new(namidb_query::QueryMemoryPool::new(pool_bytes)));
        } else {
            self.query_memory_max_bytes = per_query_bytes;
            self.query_memory_pool = None;
        }
        self
    }

    /// Let admissions wait up to `wait` for memory headroom instead of being
    /// refused on the first over-ceiling sample (builder style).
    pub fn with_admission_wait(mut self, wait: Duration) -> Self {
        self.admission_wait = wait;
        self
    }

    /// Sample resident memory with `sampler` instead of the process's real
    /// resident set (tests in a shared process need a stable value).
    #[doc(hidden)]
    pub fn with_resident_sampler(mut self, sampler: fn() -> Option<usize>) -> Self {
        self.resident_sampler = sampler;
        // A test's sampler answers what the test needs at each step.
        self.sample_reuse = Duration::ZERO;
        self
    }

    /// Reuse admission samples for up to `reuse` (builder style; zero
    /// samples on every admission).
    #[doc(hidden)]
    pub fn with_sample_reuse(mut self, reuse: Duration) -> Self {
        self.sample_reuse = reuse;
        self
    }

    /// How long an admission may wait for memory headroom.
    pub fn admission_wait(&self) -> Duration {
        self.admission_wait
    }

    /// Whether the shared query working-memory pool can take another
    /// statement: at least an eighth of one query's budget (and never more
    /// than an eighth of the pool) must be unreserved. Admitting into a full
    /// pool only moves the refusal from the queue, where it can wait, into
    /// the running statement, where it is an error.
    pub fn query_pool_has_room(&self) -> bool {
        let Some(pool) = &self.query_memory_pool else {
            return true;
        };
        let floor = (self.query_memory_max_bytes / 8).min(pool.capacity_bytes() / 8);
        pool.reserved_bytes().saturating_add(floor) <= pool.capacity_bytes()
    }

    /// Wait, until `deadline` or this governor's own admission wait,
    /// whichever comes first, for the process to be below its ceiling and
    /// the query pool to have room. Reclaim runs as in
    /// [`Self::admit_query`]; the refusal after the deadline carries the
    /// last observation.
    ///
    /// A governor without an admission wait checks only the ceiling, once:
    /// a full pool is then left to the statement's own reservation, which
    /// fails with the same retryable 503.
    pub async fn await_query_headroom(
        self: &Arc<Self>,
        deadline: tokio::time::Instant,
    ) -> Result<(), MemoryPressure> {
        let deadline = self.effective_deadline(Some(deadline));
        let wait_for_pool = !self.admission_wait.is_zero();
        // Counts this read as queued (`namidb_storage::load`) from its first
        // wait on; a read with headroom at the first check never counts.
        let mut queued: Option<namidb_storage::load::QueuedRead> = None;
        loop {
            let resident = match self.observe_admission_resident() {
                Some(initial) => self.reclaim_off_worker(initial).await,
                None => 0,
            };
            let pressure = Self::projected_pressure(resident, 0, self.max_bytes);
            if pressure.is_none() && (!wait_for_pool || self.query_pool_has_room()) {
                return Ok(());
            }
            let now = tokio::time::Instant::now();
            if now >= deadline {
                let pressure = pressure.unwrap_or(MemoryPressure {
                    resident_bytes: resident,
                    requested_headroom_bytes: 0,
                    max_bytes: self.max_bytes,
                });
                self.note_rejection(&pressure);
                return Err(pressure);
            }
            queued.get_or_insert_with(namidb_storage::load::QueuedRead::enter);
            tokio::time::sleep_until(deadline.min(now + ADMISSION_POLL)).await;
        }
    }

    /// The effective per-query working-memory budget; zero when disabled.
    pub fn query_memory_max_bytes(&self) -> usize {
        self.query_memory_max_bytes
    }

    /// The pool every in-flight query reserves working memory from.
    pub fn query_memory_pool(&self) -> Option<&Arc<namidb_query::QueryMemoryPool>> {
        self.query_memory_pool.as_ref()
    }

    /// Running queries stopped by the resident-memory probe.
    pub fn query_memory_process_stops(&self) -> u64 {
        self.query_memory_process_stops.load(Ordering::Relaxed)
    }

    /// A fresh working-memory budget for one statement, or `None` when the
    /// budget is disabled. Scope it around execution with
    /// [`namidb_query::with_query_memory`] and keep it alive while the
    /// result is being turned into a response.
    ///
    /// With a process ceiling the budget also probes resident memory as the
    /// query grows, so a query is stopped with a memory-pressure error when
    /// the process as a whole reaches the ceiling (other queries, memtables
    /// and caches included), instead of the kernel killing the process.
    pub fn query_budget(self: &Arc<Self>) -> Option<Arc<namidb_query::QueryMemoryBudget>> {
        if self.query_memory_max_bytes == 0 {
            return None;
        }
        let mut budget = namidb_query::QueryMemoryBudget::new(self.query_memory_max_bytes);
        if let Some(pool) = &self.query_memory_pool {
            budget = budget.with_pool(Arc::clone(pool));
        }
        if self.max_bytes > 0 {
            let governor = Arc::clone(self);
            budget = budget.with_probe(Arc::new(move || governor.probe_running_query()));
            if fork_pressure_gate() {
                let governor = Arc::clone(self);
                budget = budget
                    .with_fork_room(Arc::new(move |uncharged| governor.fork_has_room(uncharged)));
            }
        }
        Some(Arc::new(budget))
    }

    /// Whether a concurrent-write fork may start: the process stays below
    /// the reclaim threshold ([`RECLAIM_PERCENT`] of the ceiling) with
    /// `uncharged` more bytes: what the forks already running and this one
    /// may still take that resident memory does not show yet (the fork
    /// ledger's reservations). Otherwise the statement runs on the writer,
    /// queued behind it, where the writer's own index answers it.
    fn fork_has_room(&self, uncharged: usize) -> bool {
        let Some(resident) = (self.resident_sampler)() else {
            return true;
        };
        self.resident_bytes.store(resident, Ordering::Relaxed);
        resident.saturating_add(uncharged) < self.reclaim_bytes
    }

    /// Resident-memory probe for a running query: `Some((resident, max))`
    /// when the process is at or above its ceiling.
    fn probe_running_query(&self) -> Option<(usize, usize)> {
        let resident = (self.resident_sampler)()?;
        self.resident_bytes.store(resident, Ordering::Relaxed);
        if resident < self.max_bytes {
            return None;
        }
        self.query_memory_process_stops
            .fetch_add(1, Ordering::Relaxed);
        if self.should_log_rejection() {
            tracing::warn!(
                resident_bytes = resident,
                max_bytes = self.max_bytes,
                in_flight = %self.pressure_holders(),
                "memory pressure: stopping a running query that is still growing at the \
                 process memory ceiling"
            );
        }
        Some((resident, self.max_bytes))
    }

    /// Sample current RSS/working-set and admit a new query only while it is
    /// below the configured maximum.
    ///
    /// At 90% we first clear reconstructible storage caches and ask glibc to
    /// return free arenas on the official Linux image. The sample is repeated
    /// before deciding whether to reject, so successful reclaim does not
    /// produce a spurious 503. Hysteresis normally re-arms below 80%; a
    /// successful pass that gets back below 90% also re-arms immediately.
    /// While the hard ceiling remains exceeded, a monotonic one-second
    /// cooldown permits another pass without allowing retry storms to clear
    /// the same caches concurrently.
    ///
    /// Checks once and refuses at once: the form for callers that must not
    /// wait (a statement inside an explicit write transaction holds the
    /// single writer, and its own staged memory cannot drop before COMMIT).
    /// Queued work uses [`Self::admit_query_until`].
    pub async fn admit_query(self: &Arc<Self>) -> Result<(), MemoryPressure> {
        self.admit_query_until(None).await
    }

    /// [`Self::admit_query`] that waits in line for headroom until
    /// `deadline` (capped by this governor's [`Self::admission_wait`]),
    /// re-sampling and reclaiming every few milliseconds, and refuses only
    /// then: a burst that briefly pushes resident memory to the ceiling
    /// waits for the running statements to give their memory back instead
    /// of turning straight into 503s. `None`, or a governor without an
    /// admission wait, checks once.
    pub async fn admit_query_until(
        self: &Arc<Self>,
        deadline: Option<tokio::time::Instant>,
    ) -> Result<(), MemoryPressure> {
        // Keep the ordinary below-threshold path to one cheap RSS sample.
        // Cache destruction and `malloc_trim`, however, can walk millions of
        // allocations and must never run on an async serving worker.
        if self.max_bytes == 0 {
            return Ok(());
        }
        let deadline = self.effective_deadline(deadline);
        loop {
            let Some(initial) = self.observe_admission_resident() else {
                return Ok(());
            };
            let resident = self.reclaim_off_worker(initial).await;
            let Some(pressure) = Self::projected_pressure(resident, 0, self.max_bytes) else {
                return Ok(());
            };
            let now = tokio::time::Instant::now();
            if now >= deadline {
                self.note_rejection(&pressure);
                return Err(pressure);
            }
            tokio::time::sleep_until(deadline.min(now + ADMISSION_POLL)).await;
        }
    }

    /// The caller's admission deadline capped by this governor's own
    /// admission wait; "now" (check once) when either is absent.
    fn effective_deadline(&self, deadline: Option<tokio::time::Instant>) -> tokio::time::Instant {
        let now = tokio::time::Instant::now();
        match deadline {
            Some(deadline) => deadline.min(now + self.admission_wait),
            None => now,
        }
    }

    /// Publish the in-flight query registry so refusals can name the
    /// statements holding the memory. Idempotent; the first caller wins.
    pub fn attach_query_registry(&self, registry: Arc<crate::metrics::QueryRegistry>) {
        let _ = self.query_registry.set(registry);
    }

    /// Count one refused admission and say so, at most once per second.
    ///
    /// Three things an operator needs and used to have to infer: the reason
    /// and the numbers behind it, WHICH statements are holding the memory
    /// (the refused query is usually innocent — it is the long-running ones
    /// already inside that matter), and a severity that matches reality. A
    /// brief spike is a warning; refusing continuously for
    /// [`SUSTAINED_PRESSURE_SECS`] is an outage and logs at ERROR, so the
    /// standard `grep -iE "error|fatal"` sweep that operators actually run
    /// finds it. A silent 503 storm is how a memory-driven restart ends up
    /// looking like a process that died for no reason.
    fn note_rejection(&self, pressure: &MemoryPressure) {
        self.rejected_queries.fetch_add(1, Ordering::Relaxed);
        let streak_secs = self.note_rejection_streak();
        if !self.should_log_rejection() {
            return;
        }
        let holders = self.pressure_holders();
        let rejected_queries = self.rejected_queries.load(Ordering::Relaxed);
        if streak_secs >= SUSTAINED_PRESSURE_SECS {
            tracing::error!(
                resident_bytes = pressure.resident_bytes,
                requested_headroom_bytes = pressure.requested_headroom_bytes,
                max_bytes = pressure.max_bytes,
                rejected_queries,
                sustained_secs = streak_secs,
                in_flight = %holders,
                "memory pressure: sustained rejection of new queries; the server \
                 has been refusing work continuously and is at its configured \
                 memory ceiling"
            );
        } else {
            tracing::warn!(
                resident_bytes = pressure.resident_bytes,
                requested_headroom_bytes = pressure.requested_headroom_bytes,
                max_bytes = pressure.max_bytes,
                rejected_queries,
                in_flight = %holders,
                "memory pressure: rejecting new query admissions"
            );
        }
    }

    /// Extend the current rejection run and return its length in seconds.
    ///
    /// A run continues only while refusals keep ARRIVING: if nothing was
    /// refused for [`STREAK_GAP_SECS`], the next refusal starts a fresh run.
    /// Two failure modes make that the right rule rather than the obvious
    /// ones. Ending the run on any successful admission looks correct and
    /// isn't: under partial pressure some requests still succeed, so a real
    /// outage would be reset continuously and never escalate. Never expiring
    /// it is equally wrong in the other direction: one transient refusal, then
    /// hours of healthy service, then a second refusal would be reported as a
    /// multi-hour sustained outage. Gap-based expiry is the only one of the
    /// three that reports both cases honestly.
    fn note_rejection_streak(&self) -> u64 {
        let now = self.now_secs();
        let previous = self.last_rejection_secs.swap(now, Ordering::Relaxed);
        let continuing = previous != 0 && now.saturating_sub(previous) <= STREAK_GAP_SECS;
        if !continuing {
            self.rejection_streak_started_secs
                .store(now, Ordering::Relaxed);
            return 0;
        }
        // Claiming 0 -> now starts a run; a racing caller reads the winner's
        // start instead of resetting it, so a burst cannot pin the run at zero.
        match self.rejection_streak_started_secs.compare_exchange(
            0,
            now,
            Ordering::Relaxed,
            Ordering::Relaxed,
        ) {
            Ok(_) => 0,
            Err(started) => now.saturating_sub(started),
        }
    }

    /// The longest-running in-flight statements, which are the ones actually
    /// occupying the memory being refused to someone else.
    fn pressure_holders(&self) -> String {
        let Some(registry) = self.query_registry.get() else {
            return "unavailable".to_string();
        };
        let running = registry.list(None);
        if running.is_empty() {
            return "none".to_string();
        }
        let total = running.len();
        let named: Vec<String> = running
            .into_iter()
            .take(PRESSURE_HOLDERS_LOGGED)
            .map(|q| {
                format!(
                    "[{}ms {} {} {}]",
                    q.elapsed_ms,
                    q.protocol,
                    q.namespace,
                    clamp_statement(&q.statement)
                )
            })
            .collect();
        if total > named.len() {
            format!(
                "{} of {total} longest-running: {}",
                named.len(),
                named.join(" ")
            )
        } else {
            format!("{total} running: {}", named.join(" "))
        }
    }

    fn now_secs(&self) -> u64 {
        self.created_at.elapsed().as_secs().saturating_add(1)
    }

    fn should_log_rejection(&self) -> bool {
        // Offset by one so the very first rejection (elapsed < 1s) still
        // logs; the compare-exchange elects one logger per one-second window.
        let now_secs = self.created_at.elapsed().as_secs().saturating_add(1);
        let last = self.last_rejection_warn_secs.load(Ordering::Relaxed);
        now_secs > last
            && self
                .last_rejection_warn_secs
                .compare_exchange(last, now_secs, Ordering::Relaxed, Ordering::Relaxed)
                .is_ok()
    }

    /// Atomically reserve projected decode/runtime headroom after normal RSS
    /// sampling and reclaim.
    ///
    /// The compare/exchange includes reservations held by every concurrent
    /// request, so multiple individually admissible frames cannot all race
    /// past the same remaining process headroom.
    ///
    /// Checks once and refuses at once; queued work uses
    /// [`Self::reserve_query_headroom_until`].
    pub async fn reserve_query_headroom(
        self: &Arc<Self>,
        additional_bytes: usize,
    ) -> Result<MemoryHeadroomReservation, MemoryPressure> {
        self.reserve_query_headroom_until(additional_bytes, None)
            .await
    }

    /// [`Self::reserve_query_headroom`] that waits in line for headroom
    /// until `deadline` (capped by [`Self::admission_wait`]); `None` checks
    /// once. The refusal is counted once, at the deadline.
    pub async fn reserve_query_headroom_until(
        self: &Arc<Self>,
        additional_bytes: usize,
        deadline: Option<tokio::time::Instant>,
    ) -> Result<MemoryHeadroomReservation, MemoryPressure> {
        if self.max_bytes == 0 {
            return Ok(MemoryHeadroomReservation {
                governor: Arc::clone(self),
                bytes: 0,
            });
        }
        let deadline = self.effective_deadline(deadline);
        loop {
            let Some(initial) = self.observe_admission_resident() else {
                return Ok(MemoryHeadroomReservation {
                    governor: Arc::clone(self),
                    bytes: 0,
                });
            };
            let resident = self.reclaim_off_worker(initial).await;
            let now = tokio::time::Instant::now();
            // A request larger than the whole ceiling can never fit: refuse
            // it at once instead of holding it in line until the deadline.
            let hopeless = additional_bytes >= self.max_bytes;
            let last_try = hopeless || now >= deadline;
            match self.try_reserve_observed_quiet(resident, additional_bytes, last_try) {
                Ok(reservation) => return Ok(reservation),
                Err(pressure) if last_try => return Err(pressure),
                Err(_) => tokio::time::sleep_until(deadline.min(now + ADMISSION_POLL)).await,
            }
        }
    }

    #[cfg(test)]
    fn try_reserve_observed(
        self: &Arc<Self>,
        resident_bytes: usize,
        additional_bytes: usize,
    ) -> Result<MemoryHeadroomReservation, MemoryPressure> {
        self.try_reserve_observed_quiet(resident_bytes, additional_bytes, true)
    }

    /// [`Self::try_reserve_observed`] that counts and logs a refusal only
    /// when `final_attempt` (a waiting admission retries silently).
    fn try_reserve_observed_quiet(
        self: &Arc<Self>,
        resident_bytes: usize,
        additional_bytes: usize,
        final_attempt: bool,
    ) -> Result<MemoryHeadroomReservation, MemoryPressure> {
        let note = |pressure: &MemoryPressure| {
            if final_attempt {
                self.note_rejection(pressure);
            }
        };
        loop {
            let reserved = self.reserved_headroom_bytes.load(Ordering::Acquire);
            let projected_headroom = reserved.saturating_add(additional_bytes);
            if let Some(pressure) =
                Self::projected_pressure(resident_bytes, projected_headroom, self.max_bytes)
            {
                note(&pressure);
                return Err(pressure);
            }
            let next = reserved.checked_add(additional_bytes).ok_or_else(|| {
                let pressure = MemoryPressure {
                    resident_bytes,
                    requested_headroom_bytes: usize::MAX,
                    max_bytes: self.max_bytes,
                };
                note(&pressure);
                pressure
            })?;
            match self.reserved_headroom_bytes.compare_exchange_weak(
                reserved,
                next,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => {
                    return Ok(MemoryHeadroomReservation {
                        governor: Arc::clone(self),
                        bytes: additional_bytes,
                    });
                }
                Err(_) => continue,
            }
        }
    }

    fn projected_pressure(
        resident_bytes: usize,
        requested_headroom_bytes: usize,
        max_bytes: usize,
    ) -> Option<MemoryPressure> {
        (max_bytes > 0 && resident_bytes.saturating_add(requested_headroom_bytes) >= max_bytes)
            .then_some(MemoryPressure {
                resident_bytes,
                requested_headroom_bytes,
                max_bytes,
            })
    }

    /// The previous admission's sample when it is younger than
    /// `sample_reuse` and below the reclaim threshold (or the governor has no
    /// ceiling). Reading `/proc/self/status` on every admission cost a short
    /// read about a twelfth of its CPU; a sample a few milliseconds old says
    /// as much about a process far from its ceiling. Near the threshold every
    /// admission samples afresh, and a running query's own probe
    /// ([`Self::query_budget`]) always samples.
    fn recent_admission_sample(&self) -> Option<usize> {
        if self.sample_reuse.is_zero() {
            return None;
        }
        let last = self.last_admission_sample_nanos.load(Ordering::Acquire);
        if last == 0 {
            return None;
        }
        let now = self.created_at.elapsed().as_nanos() as u64 + 1;
        if now.saturating_sub(last) > self.sample_reuse.as_nanos() as u64 {
            return None;
        }
        let resident = self.resident_bytes.load(Ordering::Relaxed);
        (self.max_bytes == 0 || resident < self.reclaim_bytes).then_some(resident)
    }

    fn observe_admission_resident(&self) -> Option<usize> {
        if let Some(resident) = self.recent_admission_sample() {
            return Some(resident);
        }
        let resident = self.observe_resident()?;
        if !self.sample_reuse.is_zero() {
            let now = self.created_at.elapsed().as_nanos() as u64 + 1;
            self.last_admission_sample_nanos
                .store(now, Ordering::Release);
        }
        Some(resident)
    }

    fn observe_resident(&self) -> Option<usize> {
        let resident = (self.resident_sampler)()?;
        self.resident_bytes.store(resident, Ordering::Relaxed);
        // Every sample, not only the ones that start a reclaim: maintenance
        // held at the ceiling must see the process come back under it.
        self.publish_pressure(resident);
        if resident <= self.resume_bytes {
            self.pressure_active.store(false, Ordering::Release);
        }
        Some(resident)
    }

    /// Whether the current sample can start a useful reclaim pass.
    ///
    /// During an active 90%-to-100% pressure episode one clear is enough:
    /// requests continue but do not enqueue no-op blocking jobs. At the hard
    /// ceiling, another pass becomes eligible only after the monotonic retry
    /// cooldown.
    fn reclaim_job_due(&self, resident: usize) -> bool {
        if resident < self.reclaim_bytes {
            return false;
        }
        if !self.pressure_active.load(Ordering::Acquire) {
            return true;
        }
        if resident < self.max_bytes {
            return false;
        }
        let now = Instant::now();
        let state = self
            .reclaim_state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        !state.running
            && state
                .last_started
                .is_none_or(|last| now.duration_since(last) >= HARD_RECLAIM_COOLDOWN)
    }

    fn try_schedule_reclaim(self: &Arc<Self>, resident: usize) -> Option<ReclaimJobPermit> {
        if !self.reclaim_job_due(resident)
            || self
                .reclaim_job_scheduled
                .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
                .is_err()
        {
            return None;
        }
        Some(ReclaimJobPermit(Arc::clone(self)))
    }

    async fn reclaim_off_worker(self: &Arc<Self>, initial: usize) -> usize {
        // 3.7: without a ceiling there is nothing to reclaim for
        // (`reclaim_if_needed` returns at once). Every read admission used
        // to queue that no-op on the blocking pool anyway (a zero reclaim
        // threshold is always "reached"), and the admissions that found it
        // queued waited for it and sampled procfs a second time.
        if self.max_bytes == 0 {
            return initial;
        }
        let Some(permit) = self.try_schedule_reclaim(initial) else {
            // At the hard ceiling, do not reject from a sample taken while
            // the one useful reclaim is still in flight. Subscribe before the
            // second gate check so completion cannot be lost between them.
            if initial >= self.max_bytes && self.reclaim_job_scheduled.load(Ordering::Acquire) {
                let mut completed = self.reclaim_completed.subscribe();
                if self.reclaim_job_scheduled.load(Ordering::Acquire) {
                    let _ = completed.changed().await;
                }
                return self.observe_resident().unwrap_or(initial);
            }
            return initial;
        };
        let governor = Arc::clone(self);
        match tokio::task::spawn_blocking(move || {
            // Dropping the queued closure without running it also drops this
            // permit, so runtime shutdown cannot leave the scheduling gate set.
            let _permit = permit;
            governor.reclaim_if_needed()
        })
        .await
        {
            Ok(Some(after)) => after,
            Ok(None) => initial,
            Err(error) => {
                tracing::error!(%error, "resident-memory reclaim task failed");
                // We have a valid pre-spawn sample. Preserve fail-closed
                // behavior at the configured hard ceiling if the blocking
                // worker itself failed.
                initial
            }
        }
    }

    /// Sample RSS and reclaim reconstructible state when pressure thresholds
    /// require it, without classifying the observation as a query admission.
    ///
    /// Both foreground admission and the process watchdog use this exact
    /// single-flight/hysteresis path. Keeping rejection accounting outside it
    /// ensures an idle process under pressure does not manufacture "rejected
    /// query" metrics merely because the watchdog ticked.
    pub(crate) fn reclaim_if_needed(&self) -> Option<usize> {
        // Keep the default-disabled path genuinely free: sampling RSS reads
        // procfs / asks the OS, and must not become per-query overhead for
        // deployments that did not opt into this governor.
        if self.max_bytes == 0 {
            return None;
        }
        let Some(mut resident) = sample_resident_bytes() else {
            // Unsupported/temporarily unavailable sampling must not turn an
            // otherwise healthy server into a permanent fail-closed outage.
            return None;
        };
        self.resident_bytes.store(resident, Ordering::Relaxed);
        self.publish_pressure(resident);

        let new_pressure_episode = resident >= self.reclaim_bytes
            && self
                .pressure_active
                .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
                .is_ok();
        let reclaim = self.try_begin_reclaim(new_pressure_episode, resident >= self.max_bytes);
        if reclaim {
            // 3.6 c-cold: return the allocator's free pages first. Much of a
            // high resident set after an ingest burst is memory already
            // freed but still mapped; when trimming alone brings the process
            // back under the reclaim threshold, the warm read caches (which
            // otherwise cost every following statement its cold round trips
            // again) stay. Bounded to one trim-only pass per
            // `TRIM_ONLY_MIN_INTERVAL`, so a process that keeps refilling
            // its heap still clears caches.
            let trimmed_enough = reclaim_trim_first() && self.trim_only_due() && {
                trim_allocator();
                match sample_resident_bytes() {
                    Some(after) => {
                        resident = after;
                        self.resident_bytes.store(after, Ordering::Relaxed);
                        self.publish_pressure(after);
                        after < self.reclaim_bytes
                    }
                    None => false,
                }
            };
            // 3.8: shed part of the elastic cache tiers (least valuable
            // first, at most half of each) before clearing them all; the
            // caches that still pay for themselves stay warm when that is
            // enough. `NAMIDB_CACHE_RECLAIM_SHED=0` skips it.
            let shed_enough =
                !trimmed_enough && namidb_storage::cache_governor::reclaim_shed_enabled() && {
                    let want = resident.saturating_sub(self.resume_bytes);
                    let released = namidb_storage::cache_governor::shed(want);
                    released > 0 && {
                        trim_allocator();
                        match sample_resident_bytes() {
                            Some(after) => {
                                resident = after;
                                self.resident_bytes.store(after, Ordering::Relaxed);
                                self.publish_pressure(after);
                                after < self.reclaim_bytes
                            }
                            None => false,
                        }
                    }
                };
            if trimmed_enough {
                RECLAIM_TRIM_ONLY.fetch_add(1, Ordering::Relaxed);
            } else if shed_enough {
                RECLAIM_SHED.fetch_add(1, Ordering::Relaxed);
            } else {
                namidb_storage::clear_shared_caches();
                trim_allocator();
                RECLAIM_CLEARED.fetch_add(1, Ordering::Relaxed);
                if let Some(after) = sample_resident_bytes() {
                    resident = after;
                    self.resident_bytes.store(after, Ordering::Relaxed);
                    self.publish_pressure(after);
                }
            }
            self.reclaim_events.fetch_add(1, Ordering::Relaxed);
            self.finish_reclaim(resident);
        }

        if resident <= self.resume_bytes {
            self.pressure_active.store(false, Ordering::Release);
        } else if reclaim && resident >= self.reclaim_bytes {
            // Caches are gone and the allocator trimmed, yet the process is
            // still over the reclaim threshold: what remains reconstructible
            // is the memtables. Flush them rather than reject queries until
            // a periodic tick happens to. Each namespace's flush loop decides
            // for itself (see `relief_flush_allowed_for`), so one
            // namespace's long merge does not keep every other namespace's
            // memtable in memory.
            request_pressure_flush();
        }

        Some(resident)
    }

    /// Tell storage's maintenance memory gate what the last sample showed.
    fn publish_pressure(&self, resident: usize) {
        use namidb_storage::background::{set_memory_pressure, MemoryPressure};
        note_allocator_pressure(self.max_bytes, resident);
        if !self.publishes_pressure.load(Ordering::Relaxed) {
            return;
        }
        set_memory_pressure(if self.max_bytes == 0 {
            MemoryPressure::Normal
        } else if resident >= self.max_bytes {
            MemoryPressure::Ceiling
        } else if resident >= self.reclaim_bytes {
            MemoryPressure::Reclaim
        } else {
            MemoryPressure::Normal
        });
    }

    /// Start the one process-wide pressure watchdog.
    ///
    /// Cache reclamation and `malloc_trim` can walk/deallocate a large working
    /// set, so each pass runs on Tokio's blocking pool rather than occupying a
    /// serving worker. Missed ticks are skipped and every pass is awaited,
    /// guaranteeing there is never more than one watchdog job in flight.
    pub(crate) fn spawn_watchdog(
        self: Arc<Self>,
        mut shutdown: tokio::sync::watch::Receiver<bool>,
    ) -> tokio::task::JoinHandle<()> {
        self.publishes_pressure.store(true, Ordering::Relaxed);
        tokio::spawn(async move {
            let mut tick = tokio::time::interval(WATCHDOG_INTERVAL);
            tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
            loop {
                {
                    // `watch::Receiver::wait_for` returns a borrowed `Ref`.
                    // Keeping that value in `select!` while the tick branch
                    // awaits `spawn_blocking` makes the watchdog future
                    // non-`Send`. Consume the current value before selecting
                    // and wait only for the next change notification below.
                    let stop = *shutdown.borrow_and_update();
                    if stop {
                        break;
                    }
                }
                tokio::select! {
                    biased;
                    changed = shutdown.changed() => {
                        if changed.is_err() {
                            break;
                        }
                    },
                    _ = tick.tick() => {
                        if let Some(initial) = self.observe_resident() {
                            let _ = self.reclaim_off_worker(initial).await;
                        }
                    }
                }
            }
            // No more samples: do not leave maintenance held at a stale level.
            self.publishes_pressure.store(false, Ordering::Relaxed);
            namidb_storage::background::set_memory_pressure(
                namidb_storage::background::MemoryPressure::Normal,
            );
        })
    }

    /// Serialize operator-requested compaction drains process-wide, on a gate
    /// of their own so a minutes-long drain never blocks the flush that
    /// relieves memory pressure.
    pub(crate) async fn admin_compact_permit(
        self: &Arc<Self>,
    ) -> tokio::sync::OwnedSemaphorePermit {
        Arc::clone(&self.admin_compact_gate)
            .acquire_owned()
            .await
            .expect("admin compact gate is never closed")
    }

    /// Serialize operator-requested flushes process-wide.
    ///
    /// A flush is deliberately allowed while Cypher admission is closed
    /// because it can release a large memtable. Its SST build temporarily
    /// amplifies memory, though, so multi-tenant callers must never run several
    /// relief flushes concurrently. The owned permit can move into a
    /// post-flush blocking allocator trim, keeping the gate closed even if the
    /// HTTP request waiting on that trim is cancelled.
    pub(crate) async fn admin_flush_permit(self: &Arc<Self>) -> tokio::sync::OwnedSemaphorePermit {
        Arc::clone(&self.admin_flush_gate)
            .acquire_owned()
            .await
            .expect("admin flush semaphore is never closed")
    }

    /// 3.6 c-cold: whether a trim-only reclaim may run now (at most one per
    /// [`TRIM_ONLY_MIN_INTERVAL`]); records the attempt.
    fn trim_only_due(&self) -> bool {
        let now = self.created_at.elapsed().as_millis() as u64 + 1;
        let last = self.last_trim_only_millis.load(Ordering::Relaxed);
        let interval = TRIM_ONLY_MIN_INTERVAL.as_millis() as u64;
        if last != 0 && now.saturating_sub(last) < interval {
            return false;
        }
        self.last_trim_only_millis.store(now, Ordering::Relaxed);
        true
    }

    fn try_begin_reclaim(&self, new_pressure_episode: bool, at_hard_limit: bool) -> bool {
        let now = Instant::now();
        let mut state = self
            .reclaim_state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if state.running {
            return false;
        }
        let hard_retry_due = at_hard_limit
            && state
                .last_started
                .is_none_or(|last| now.duration_since(last) >= HARD_RECLAIM_COOLDOWN);
        if !new_pressure_episode && !hard_retry_due {
            return false;
        }
        state.running = true;
        state.last_started = Some(now);
        true
    }

    fn finish_reclaim(&self, resident: usize) {
        if resident < self.reclaim_bytes {
            // This pass actually relieved the pressure episode. Re-arm at the
            // threshold it crossed so repopulated caches can trigger another
            // pass; the 80% hysteresis remains for natural (non-reclaim) decay.
            self.pressure_active.store(false, Ordering::Release);
        }
        let mut state = self
            .reclaim_state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        state.running = false;
    }

    /// Refresh the resident-byte gauge without applying admission/reclaim.
    pub fn sample(&self) -> Option<usize> {
        let resident = (self.resident_sampler)()?;
        self.resident_bytes.store(resident, Ordering::Relaxed);
        Some(resident)
    }

    pub fn max_bytes(&self) -> usize {
        self.max_bytes
    }

    pub fn resident_bytes(&self) -> usize {
        self.resident_bytes.load(Ordering::Relaxed)
    }

    pub fn reclaim_events(&self) -> u64 {
        self.reclaim_events.load(Ordering::Relaxed)
    }

    pub fn rejected_queries(&self) -> u64 {
        self.rejected_queries.load(Ordering::Relaxed)
    }

    /// Projected request working sets currently promised by admission guards.
    ///
    /// Exposed inside the server crate for deterministic protocol tests and
    /// metrics; it is not a resident-byte measurement.
    pub fn reserved_headroom_bytes(&self) -> usize {
        self.reserved_headroom_bytes.load(Ordering::Acquire)
    }

    pub fn over_limit(&self) -> bool {
        self.max_bytes > 0 && self.resident_bytes() >= self.max_bytes
    }

    #[cfg(test)]
    fn observe_for_test(&self, resident: usize) -> Result<bool, MemoryPressure> {
        self.resident_bytes.store(resident, Ordering::Relaxed);
        if self.max_bytes == 0 {
            return Ok(false);
        }
        let reclaim = resident >= self.reclaim_bytes
            && self
                .pressure_active
                .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
                .is_ok();
        if resident <= self.resume_bytes {
            self.pressure_active.store(false, Ordering::Release);
        }
        if resident >= self.max_bytes {
            return Err(MemoryPressure {
                resident_bytes: resident,
                requested_headroom_bytes: 0,
                max_bytes: self.max_bytes,
            });
        }
        Ok(reclaim)
    }
}

/// Owns the queue-to-completion scheduling slot for one blocking reclaim job.
struct ReclaimJobPermit(Arc<MemoryGovernor>);

impl Drop for ReclaimJobPermit {
    fn drop(&mut self) {
        self.0.reclaim_job_scheduled.store(false, Ordering::Release);
        self.0.reclaim_completed.send_modify(|generation| {
            *generation = generation.wrapping_add(1);
        });
    }
}

fn percent(value: usize, percentage: usize) -> usize {
    ((value as u128 * percentage as u128) / 100).min(usize::MAX as u128) as usize
}

/// Process-wide wake-up for every namespace's flush loop, raised when a
/// reclaim pass leaves the process over its reclaim threshold.
fn pressure_flush_notify() -> &'static tokio::sync::Notify {
    static NOTIFY: std::sync::OnceLock<tokio::sync::Notify> = std::sync::OnceLock::new();
    NOTIFY.get_or_init(tokio::sync::Notify::new)
}

/// Relief flushes a namespace skipped because its own compaction was
/// preparing.
static RELIEF_FLUSHES_SKIPPED: AtomicU64 = AtomicU64::new(0);

/// Relief flushes skipped while the namespace's compaction prepared
/// (metrics).
pub fn relief_flushes_skipped() -> u64 {
    RELIEF_FLUSHES_SKIPPED.load(Ordering::Relaxed)
}

/// Whether a namespace's flush loop answers a relief-flush request (see
/// [`pressure_flush_requested`]): always with
/// `NAMIDB_PRESSURE_FLUSH_DURING_COMPACTION=1` (3.5.4 behaviour), otherwise
/// unless that namespace is preparing a node, edge or search-base merge. The
/// pressure is then most likely that merge's working set, which the
/// maintenance memory gate pauses, and a flush would add another SST build
/// on top of it plus one more L0 for it to merge; the memtable keeps its own
/// hard bound meanwhile. Other namespaces still flush. A skip is counted.
pub(crate) fn relief_flush_allowed_for(
    scheduler: &crate::maintenance::CompactionScheduler,
) -> bool {
    if relief_flush_always() || !scheduler.long_prepare_in_flight() {
        return true;
    }
    RELIEF_FLUSHES_SKIPPED.fetch_add(1, Ordering::Relaxed);
    false
}

fn relief_flush_always() -> bool {
    static ALWAYS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let always = *ALWAYS.get_or_init(|| {
        matches!(
            std::env::var("NAMIDB_PRESSURE_FLUSH_DURING_COMPACTION")
                .map(|value| value.trim().to_ascii_lowercase())
                .as_deref(),
            Ok("1" | "true" | "on" | "yes")
        )
    });
    always
}

/// Wake every flush loop now waiting (see [`pressure_flush_requested`]).
pub(crate) fn request_pressure_flush() {
    pressure_flush_notify().notify_waiters();
}

/// Resolves when a reclaim pass asks the flush loops to give the memtables'
/// memory back.
pub(crate) async fn pressure_flush_requested() {
    pressure_flush_notify().notified().await;
}

fn sample_resident_bytes() -> Option<usize> {
    // Anonymous + shared resident memory on Linux: clean file-backed pages
    // (compaction's mapped spool inputs) are reclaimable and must not hold
    // the process "at its ceiling" (see `process_resident_bytes`).
    namidb_query::process_resident_bytes()
        .or_else(|| memory_stats::memory_stats().map(|stats| stats.physical_mem))
}

/// Allocator-specific "give free memory back to the OS" hook.
///
/// The server binary installs one for the global allocator it links (see
/// `main.rs`); the library cannot know which allocator the final binary uses.
static ALLOCATOR_RECLAIM: std::sync::OnceLock<fn()> = std::sync::OnceLock::new();

/// Register how the process's global allocator returns free pages to the
/// operating system. Called once by the binary that picks the allocator;
/// later calls are ignored.
pub fn set_allocator_reclaim(reclaim: fn()) {
    let _ = ALLOCATOR_RECLAIM.set(reclaim);
}

/// 3.7: how the global allocator changes how soon it returns freed memory
/// (see [`note_allocator_pressure`]); installed by the binary like
/// [`set_allocator_reclaim`].
static ALLOCATOR_PRESSURE_HOOK: std::sync::OnceLock<fn(bool)> = std::sync::OnceLock::new();

/// Whether the allocator is in its prompt-return mode.
static ALLOCATOR_PRESSURE: AtomicBool = AtomicBool::new(false);

/// `NAMIDB_ALLOCATOR_PRESSURE_RETURN` (default on; `0` = 3.6 behaviour):
/// near the memory ceiling the allocator returns freed memory at once, and
/// a statement run on a blocking thread hands that thread's free pages back
/// when it ends.
pub const ALLOCATOR_PRESSURE_RETURN_ENV: &str = "NAMIDB_ALLOCATOR_PRESSURE_RETURN";

fn allocator_pressure_return() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var(ALLOCATOR_PRESSURE_RETURN_ENV)
            .map_or(true, |value| !matches!(value.trim(), "0" | "off" | "false"))
    })
}

/// Register the allocator's prompt-return switch (`true` = return freed
/// memory at once, `false` = the normal delay). Later calls are ignored.
pub fn set_allocator_pressure_hook(hook: fn(bool)) {
    let _ = ALLOCATOR_PRESSURE_HOOK.set(hook);
}

/// Prompt-return mode starts at this share of the ceiling (the 80% the
/// governor resumes at, before the 90% reclaim threshold)...
const ALLOCATOR_PRESSURE_ON_PERCENT: usize = RESUME_PERCENT;
/// ... and ends below this one.
const ALLOCATOR_PRESSURE_OFF_PERCENT: usize = 75;

/// Next prompt-return state from the current one and a resident sample.
fn allocator_pressure_next(current: bool, max_bytes: usize, resident: usize) -> bool {
    if max_bytes == 0 {
        return false;
    }
    if current {
        resident >= percent(max_bytes, ALLOCATOR_PRESSURE_OFF_PERCENT)
    } else {
        resident >= percent(max_bytes, ALLOCATOR_PRESSURE_ON_PERCENT)
    }
}

/// 3.7: switch the allocator's prompt-return mode from a resident sample.
///
/// The allocator (mimalloc) keeps freed memory committed for a delay (ten
/// seconds, see `main.rs`) and keeps the pages a thread freed in that
/// thread's heap until the thread allocates again. Under a burst of
/// concurrent writes the statements run on many blocking threads; in a
/// 2 GiB container resident memory stayed above the reclaim threshold after
/// the burst with an empty memtable and the caches cleared, statements fell
/// back to the writer and admissions were refused. From 80% of the ceiling
/// the delay is zero, and a statement that ends on a blocking thread
/// returns that thread's free pages ([`after_blocking_statement`]); below
/// 75% the normal delay comes back.
pub(crate) fn note_allocator_pressure(max_bytes: usize, resident: usize) {
    if !allocator_pressure_return() {
        return;
    }
    // Fast path: no crossing for this sample.
    let current = ALLOCATOR_PRESSURE.load(Ordering::Relaxed);
    if allocator_pressure_next(current, max_bytes, resident) == current {
        return;
    }
    // Samples are published from several paths (admission, watchdog,
    // reclaim). Decide and apply a crossing under one lock, so two
    // concurrent crossings cannot leave the mode and the allocator's
    // setting disagreeing (mode off with the delay at zero, or mode on with
    // the long delay) until the next crossing.
    static TRANSITION: Mutex<()> = Mutex::new(());
    let _transition = TRANSITION
        .lock()
        .unwrap_or_else(|poison| poison.into_inner());
    let current = ALLOCATOR_PRESSURE.load(Ordering::Relaxed);
    let next = allocator_pressure_next(current, max_bytes, resident);
    if next != current {
        if let Some(hook) = ALLOCATOR_PRESSURE_HOOK.get() {
            hook(next);
        }
        ALLOCATOR_PRESSURE.store(next, Ordering::Release);
        tracing::debug!(prompt_return = next, resident, max_bytes, "allocator mode");
    }
}

/// Whether the allocator is in prompt-return mode now.
pub fn allocator_pressure_mode() -> bool {
    ALLOCATOR_PRESSURE.load(Ordering::Relaxed)
}

/// Statements that returned their blocking thread's free pages when they
/// ended (see [`after_blocking_statement`]).
static THREAD_RETURNS: AtomicU64 = AtomicU64::new(0);

pub fn allocator_thread_returns() -> u64 {
    THREAD_RETURNS.load(Ordering::Relaxed)
}

/// Called on a blocking thread when the statement it ran ends: in
/// prompt-return mode, give this thread's free pages back now (the
/// allocator cannot reach another thread's heap, and an idle pool thread
/// keeps them until it runs again).
pub(crate) fn after_blocking_statement() {
    if allocator_pressure_mode() {
        if let Some(reclaim) = ALLOCATOR_RECLAIM.get() {
            reclaim();
            THREAD_RETURNS.fetch_add(1, Ordering::Relaxed);
        }
    }
}

/// Ask the allocator(s) to return wholly free pages to the OS: the global
/// allocator through its registered hook, and glibc's heap (still used by
/// C dependencies that call `malloc` directly) through `malloc_trim`.
pub(crate) fn trim_allocator() {
    if let Some(reclaim) = ALLOCATOR_RECLAIM.get() {
        reclaim();
    }
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    // SAFETY: `malloc_trim(0)` has no pointer preconditions and only asks the
    // process-global glibc allocator to release wholly free pages.
    unsafe {
        libc::malloc_trim(0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn a_pressure_flush_wakes_every_waiting_flush_loop() {
        let first = tokio::spawn(pressure_flush_requested());
        let second = tokio::spawn(pressure_flush_requested());
        // Let both register before the wake-up.
        tokio::time::sleep(std::time::Duration::from_millis(20)).await;
        request_pressure_flush();
        tokio::time::timeout(std::time::Duration::from_secs(1), async {
            first.await.unwrap();
            second.await.unwrap();
        })
        .await
        .expect("both flush loops woke");
    }

    #[test]
    fn resident_measure_excludes_reclaimable_file_pages() {
        let status = "Name:\tnamidb\nVmRSS:\t  900000 kB\nRssAnon:\t  300000 kB\n\
                      RssFile:\t  590000 kB\nRssShmem:\t   10000 kB\n";
        assert_eq!(
            namidb_query::exec::parse_unreclaimable_resident(status),
            Some(310_000 * 1024)
        );
        assert_eq!(
            namidb_query::exec::parse_unreclaimable_resident("VmRSS: 1 kB\n"),
            None
        );
    }

    #[test]
    fn memory_limit_parser_accepts_exact_bytes_and_rejects_ambiguous_units() {
        assert_eq!(resolve_memory_max_bytes("0"), Ok(0));
        assert_eq!(resolve_memory_max_bytes(" 3758096384 "), Ok(3_758_096_384));
        let error = resolve_memory_max_bytes("4GiB").unwrap_err();
        assert!(error.contains("exact byte count, 0, or auto"));
    }

    #[test]
    fn cgroup_limit_parser_rejects_unlimited_and_overflow_sentinels() {
        assert_eq!(parse_cgroup_limit("max\n", false), None);
        assert_eq!(parse_cgroup_limit("0", false), None);
        assert_eq!(
            parse_cgroup_limit("4294967296", false),
            usize::try_from(4_294_967_296u64).ok()
        );
        assert_eq!(
            parse_cgroup_limit(&(CGROUP_V1_UNLIMITED_FLOOR - 1).to_string(), true),
            usize::try_from(CGROUP_V1_UNLIMITED_FLOOR - 1).ok()
        );
        assert_eq!(
            parse_cgroup_limit(&CGROUP_V1_UNLIMITED_FLOOR.to_string(), true),
            None
        );
        assert_eq!(
            parse_cgroup_limit(&(usize::MAX as u128 + 1).to_string(), false),
            None
        );
    }

    #[test]
    fn cgroup_membership_paths_stay_beneath_the_controller_mount() {
        assert_eq!(
            cgroup_directory("/sys/fs/cgroup", "/tenant.slice/namidb.service"),
            Some(PathBuf::from("/sys/fs/cgroup/tenant.slice/namidb.service"))
        );
        assert_eq!(
            cgroup_directory("/sys/fs/cgroup", "/"),
            Some(PathBuf::from("/sys/fs/cgroup"))
        );
        assert_eq!(
            cgroup_directory("/sys/fs/cgroup", "../../etc"),
            None,
            "kernel membership text must never be allowed to escape the mount"
        );
    }

    #[tokio::test]
    async fn disabled_governor_never_rejects() {
        let governor = Arc::new(MemoryGovernor::new(0));
        assert_eq!(governor.admit_query().await, Ok(()));
        assert_eq!(
            governor.resident_bytes(),
            0,
            "disabled admission must not sample or mutate the RSS gauge"
        );
        assert_eq!(governor.observe_for_test(usize::MAX), Ok(false));
    }

    #[test]
    fn allocator_prompt_return_starts_at_80_percent_and_ends_below_75() {
        assert!(!allocator_pressure_next(false, 0, usize::MAX), "no ceiling");
        assert!(!allocator_pressure_next(false, 1_000, 799));
        assert!(allocator_pressure_next(false, 1_000, 800));
        assert!(allocator_pressure_next(true, 1_000, 760), "hysteresis");
        assert!(allocator_pressure_next(true, 1_000, 750));
        assert!(!allocator_pressure_next(true, 1_000, 749));
    }

    static HOOK_CALLS: AtomicU64 = AtomicU64::new(0);
    static HOOK_LAST: AtomicBool = AtomicBool::new(false);
    fn record_hook(on: bool) {
        HOOK_CALLS.fetch_add(1, Ordering::SeqCst);
        HOOK_LAST.store(on, Ordering::SeqCst);
    }

    /// The governor's samples switch the allocator's prompt-return mode
    /// once per crossing, not once per sample.
    #[test]
    fn governor_samples_switch_the_allocator_mode_on_crossings_only() {
        // Asserts exact values of process-global state that other tests of this
        // binary change: runs alone in a process of its own.
        if !crate::test_process::run_in_own_process(
            module_path!(),
            "governor_samples_switch_the_allocator_mode_on_crossings_only",
        ) {
            return;
        }
        set_allocator_pressure_hook(record_hook);
        let governor = MemoryGovernor::new(1_000);
        governor.publish_pressure(500);
        assert_eq!(HOOK_CALLS.load(Ordering::SeqCst), 0);
        governor.publish_pressure(850);
        governor.publish_pressure(900);
        assert_eq!(HOOK_CALLS.load(Ordering::SeqCst), 1);
        assert!(HOOK_LAST.load(Ordering::SeqCst) && allocator_pressure_mode());
        governor.publish_pressure(760);
        assert_eq!(HOOK_CALLS.load(Ordering::SeqCst), 1);
        governor.publish_pressure(700);
        assert_eq!(HOOK_CALLS.load(Ordering::SeqCst), 2);
        assert!(!HOOK_LAST.load(Ordering::SeqCst) && !allocator_pressure_mode());
    }

    #[test]
    fn reclaim_has_hysteresis_and_limit_rejects() {
        let governor = MemoryGovernor::new(1_000);
        assert_eq!(governor.observe_for_test(899), Ok(false));
        assert_eq!(governor.observe_for_test(900), Ok(true));
        assert_eq!(governor.observe_for_test(950), Ok(false));
        assert_eq!(
            governor.observe_for_test(1_000),
            Err(MemoryPressure {
                resident_bytes: 1_000,
                requested_headroom_bytes: 0,
                max_bytes: 1_000,
            })
        );
        assert_eq!(governor.observe_for_test(800), Ok(false));
        assert_eq!(governor.observe_for_test(900), Ok(true));
    }

    #[test]
    fn projected_headroom_rejects_before_allocation_and_saturates() {
        assert_eq!(
            MemoryGovernor::projected_pressure(800, 200, 1_000),
            Some(MemoryPressure {
                resident_bytes: 800,
                requested_headroom_bytes: 200,
                max_bytes: 1_000,
            }),
            "reaching the ceiling with the projected decode working set must reject"
        );
        assert!(
            MemoryGovernor::projected_pressure(800, 199, 1_000).is_none(),
            "one byte below the projected ceiling remains admissible"
        );
        assert_eq!(
            MemoryGovernor::projected_pressure(1, usize::MAX, usize::MAX),
            Some(MemoryPressure {
                resident_bytes: 1,
                requested_headroom_bytes: usize::MAX,
                max_bytes: usize::MAX,
            }),
            "overflow must conservatively saturate instead of wrapping"
        );
        assert!(
            MemoryGovernor::projected_pressure(usize::MAX, usize::MAX, 0).is_none(),
            "a disabled governor remains disabled regardless of headroom"
        );
    }

    #[test]
    fn headroom_reservations_are_atomic_and_drop_readmits() {
        let governor = Arc::new(MemoryGovernor::new(1_000));
        let first = governor
            .try_reserve_observed(100, 400)
            .expect("first projected working set fits");
        assert_eq!(
            governor.reserved_headroom_bytes.load(Ordering::Acquire),
            400
        );

        let rejected = governor
            .try_reserve_observed(100, 500)
            .expect_err("concurrent reservations must be included in projection");
        assert_eq!(rejected.resident_bytes, 100);
        assert_eq!(rejected.requested_headroom_bytes, 900);

        drop(first);
        assert_eq!(governor.reserved_headroom_bytes.load(Ordering::Acquire), 0);
        let second = governor
            .try_reserve_observed(100, 500)
            .expect("dropping the first guard must readmit the second");
        assert_eq!(
            governor.reserved_headroom_bytes.load(Ordering::Acquire),
            500
        );
        drop(second);

        assert!(governor.try_reserve_observed(1, usize::MAX).is_err());
        assert_eq!(
            governor.reserved_headroom_bytes.load(Ordering::Acquire),
            0,
            "overflow rejection must not leak a reservation"
        );
    }

    #[tokio::test]
    async fn disabled_headroom_reservation_is_a_zero_byte_guard() {
        let governor = Arc::new(MemoryGovernor::new(0));
        let guard = governor
            .reserve_query_headroom(usize::MAX)
            .await
            .expect("disabled governor never rejects");
        assert_eq!(guard.bytes, 0);
        assert_eq!(governor.reserved_headroom_bytes.load(Ordering::Acquire), 0);
    }

    #[test]
    fn reclaim_is_single_flight_and_hard_retries_are_cooled_down() {
        let governor = MemoryGovernor::new(1_000);
        assert!(governor.try_begin_reclaim(true, false));
        assert!(
            !governor.try_begin_reclaim(false, true),
            "a second caller must not overlap an active clear"
        );
        governor.finish_reclaim(950);
        assert!(
            !governor.try_begin_reclaim(false, true),
            "hard-limit retries are rate limited"
        );

        {
            let mut state = governor.reclaim_state.lock().unwrap();
            state.last_started = Some(Instant::now() - HARD_RECLAIM_COOLDOWN);
        }
        assert!(governor.try_begin_reclaim(false, true));
        governor.pressure_active.store(true, Ordering::Release);
        governor.finish_reclaim(850);
        assert!(
            !governor.pressure_active.load(Ordering::Acquire),
            "an effective clear below 90% must re-arm pressure detection"
        );
    }

    #[tokio::test]
    async fn blocking_reclaim_jobs_are_pre_gated_across_queue_and_cooldown() {
        let governor = Arc::new(MemoryGovernor::new(1_000));
        let permit = governor
            .try_schedule_reclaim(900)
            .expect("first pressure observer schedules one job");
        assert!(
            governor.try_schedule_reclaim(900).is_none(),
            "a burst cannot enqueue a second blocking job before the first starts"
        );
        let mut completed = governor.reclaim_completed.subscribe();
        drop(permit);
        tokio::time::timeout(Duration::from_secs(1), completed.changed())
            .await
            .expect("dropping a queued/running permit notifies hard-limit waiters")
            .expect("the governor retains its completion sender");

        governor.pressure_active.store(true, Ordering::Release);
        assert!(
            governor.try_schedule_reclaim(950).is_none(),
            "one clear serves the active soft-pressure episode"
        );
        {
            let mut state = governor.reclaim_state.lock().unwrap();
            state.last_started = Some(Instant::now());
        }
        assert!(
            governor.try_schedule_reclaim(1_000).is_none(),
            "hard-pressure retries respect the cooldown before queueing"
        );
        {
            let mut state = governor.reclaim_state.lock().unwrap();
            state.last_started = Some(Instant::now() - HARD_RECLAIM_COOLDOWN);
        }
        assert!(
            governor.try_schedule_reclaim(1_000).is_some(),
            "one hard-pressure retry is admitted after the cooldown"
        );
    }

    /// 3.6 c-cold: at most one trim-only reclaim per interval; the next
    /// pass inside it clears the caches.
    #[test]
    fn trim_only_reclaims_are_rate_limited() {
        let mut governor = MemoryGovernor::new(1_000);
        // As if the process had been up for two intervals.
        if let Some(earlier) = Instant::now().checked_sub(TRIM_ONLY_MIN_INTERVAL * 2) {
            governor.created_at = earlier;
        }
        assert!(governor.trim_only_due(), "the first pass may trim only");
        assert!(
            !governor.trim_only_due(),
            "a second pass within the interval clears"
        );
        let interval = TRIM_ONLY_MIN_INTERVAL.as_millis() as u64;
        let last = governor.last_trim_only_millis.load(Ordering::Relaxed);
        governor
            .last_trim_only_millis
            .store(last.saturating_sub(interval + 1).max(1), Ordering::Relaxed);
        assert!(governor.trim_only_due(), "after the interval it may again");
    }

    #[test]
    fn maintenance_reclaim_never_counts_as_a_rejected_query() {
        let governor = MemoryGovernor::new(1);
        let _ = governor.reclaim_if_needed();
        assert_eq!(governor.rejected_queries(), 0);
    }

    #[test]
    fn rejection_warn_rate_limiter_logs_first_then_holds_within_a_window() {
        let governor = MemoryGovernor::new(1);
        assert!(
            governor.should_log_rejection(),
            "the first rejection must always log"
        );
        // A later window is only elected when now advances past the recorded
        // second; force "recorded in the far future" to model the same-window
        // case without depending on wall-clock granularity.
        governor
            .last_rejection_warn_secs
            .store(u64::MAX, Ordering::Relaxed);
        assert!(
            !governor.should_log_rejection(),
            "a rejection inside an already-logged window must stay quiet"
        );
    }

    #[tokio::test]
    async fn watchdog_samples_without_requests_and_stops_on_shutdown() {
        let sampling_supported = sample_resident_bytes().is_some();
        let governor = Arc::new(MemoryGovernor::new(usize::MAX));
        let (shutdown_tx, shutdown_rx) = tokio::sync::watch::channel(false);
        let handle = Arc::clone(&governor).spawn_watchdog(shutdown_rx);

        if sampling_supported {
            tokio::time::timeout(Duration::from_secs(2), async {
                while governor.resident_bytes() == 0 {
                    tokio::task::yield_now().await;
                }
            })
            .await
            .expect("watchdog must sample RSS without a foreground request");
        }
        assert_eq!(governor.rejected_queries(), 0);

        shutdown_tx.send(true).unwrap();
        tokio::time::timeout(Duration::from_secs(1), handle)
            .await
            .expect("watchdog must observe process shutdown")
            .expect("watchdog task must exit cleanly");
    }

    #[tokio::test]
    async fn admin_flush_gate_is_process_wide_single_flight() {
        let governor = Arc::new(MemoryGovernor::new(0));
        let first = governor.admin_flush_permit().await;
        assert!(
            tokio::time::timeout(Duration::from_millis(10), governor.admin_flush_permit())
                .await
                .is_err(),
            "a second relief flush must wait for the process-wide permit"
        );
        drop(first);
        let _second = tokio::time::timeout(Duration::from_secs(1), governor.admin_flush_permit())
            .await
            .expect("dropping the first permit must unblock the next flush");
    }

    #[tokio::test]
    async fn owned_admin_flush_permit_survives_cancelled_trim_waiter() {
        let governor = Arc::new(MemoryGovernor::new(0));
        let first = governor.admin_flush_permit().await;
        let (started_tx, started_rx) = tokio::sync::oneshot::channel();
        let (release_tx, release_rx) = std::sync::mpsc::channel();
        let trim = tokio::task::spawn_blocking(move || {
            let _first = first;
            let _ = started_tx.send(());
            release_rx
                .recv()
                .expect("test must release the simulated trim");
        });
        started_rx.await.expect("simulated trim must start");

        // Dropping/aborting a waiter does not cancel spawn_blocking. The owned
        // permit lives in the closure, so a disconnected admin request cannot
        // admit a second flush while its allocator trim is still running.
        trim.abort();
        assert!(
            tokio::time::timeout(Duration::from_millis(10), governor.admin_flush_permit())
                .await
                .is_err(),
            "the detached blocking trim must retain the process-wide gate"
        );
        release_tx.send(()).unwrap();
        let _second = tokio::time::timeout(Duration::from_secs(1), governor.admin_flush_permit())
            .await
            .expect("finishing the detached trim must release the gate");
    }

    /// A refusal has to name the statements holding the memory. Without the
    /// registry attached (embedded/unit contexts) it says so rather than
    /// claiming nothing is running.
    #[test]
    fn pressure_holders_name_the_longest_running_statements() {
        let governor = MemoryGovernor::new(1);
        assert_eq!(governor.pressure_holders(), "unavailable");

        let registry = Arc::new(crate::metrics::QueryRegistry::default());
        governor.attach_query_registry(Arc::clone(&registry));
        assert_eq!(governor.pressure_holders(), "none");

        let _held = registry.register(
            crate::metrics::Protocol::Http,
            "tenant",
            "MATCH (v:VENTA) RETURN count(v)",
        );
        let holders = governor.pressure_holders();
        assert!(holders.contains("1 running"), "got {holders}");
        assert!(holders.contains("MATCH (v:VENTA)"), "got {holders}");
        assert!(holders.contains("http"), "got {holders}");
    }

    /// Only the first `PRESSURE_HOLDERS_LOGGED` statements are named, and the
    /// line says how many it left out — a silent truncation would read as
    /// "that is everything that was running".
    #[test]
    fn pressure_holders_report_what_they_omit() {
        let governor = MemoryGovernor::new(1);
        let registry = Arc::new(crate::metrics::QueryRegistry::default());
        governor.attach_query_registry(Arc::clone(&registry));
        let _held: Vec<_> = (0..PRESSURE_HOLDERS_LOGGED + 4)
            .map(|i| {
                registry.register(
                    crate::metrics::Protocol::Bolt,
                    "tenant",
                    &format!("MATCH (n:L{i}) RETURN n"),
                )
            })
            .collect();
        let holders = governor.pressure_holders();
        assert!(
            holders.contains(&format!(
                "{PRESSURE_HOLDERS_LOGGED} of {} longest-running",
                PRESSURE_HOLDERS_LOGGED + 4
            )),
            "got {holders}"
        );
    }

    /// With an admission wait, a statement arriving over the ceiling waits
    /// in line until its deadline and only then is refused (counted once,
    /// not once per re-sample); without a deadline, or without a governor
    /// wait, it is refused at once.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn admission_waits_for_headroom_until_its_deadline() {
        // A few bytes: the process is always over this ceiling.
        let immediate = Arc::new(MemoryGovernor::new(1));
        let started = Instant::now();
        assert!(immediate.admit_query().await.is_err());
        let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
        assert!(
            immediate.admit_query_until(Some(deadline)).await.is_err(),
            "a governor without an admission wait never waits"
        );
        assert!(started.elapsed() < Duration::from_millis(500));

        // 4 KiB: always exceeded, yet larger than the 16-byte request below.
        let waiting =
            Arc::new(MemoryGovernor::new(4096).with_admission_wait(Duration::from_millis(150)));
        // The no-deadline forms keep failing fast, even with a governor
        // wait: callers holding the writer must not sleep on memory.
        let started = Instant::now();
        assert!(waiting.admit_query().await.is_err());
        assert!(waiting.reserve_query_headroom(16).await.is_err());
        assert!(started.elapsed() < Duration::from_millis(100));
        assert_eq!(waiting.rejected_queries(), 2);

        // A far deadline is capped by the governor's own wait.
        let far = tokio::time::Instant::now() + Duration::from_secs(30);
        let started = Instant::now();
        assert!(waiting.admit_query_until(Some(far)).await.is_err());
        assert!(started.elapsed() >= Duration::from_millis(150));
        assert!(started.elapsed() < Duration::from_secs(5));
        assert_eq!(
            waiting.rejected_queries(),
            3,
            "one refusal, not one per poll"
        );

        // A near deadline wins over the governor's wait.
        let near = tokio::time::Instant::now() + Duration::from_millis(60);
        let started = Instant::now();
        assert!(waiting
            .reserve_query_headroom_until(16, Some(near))
            .await
            .is_err());
        assert!(started.elapsed() >= Duration::from_millis(60));
        assert!(started.elapsed() < Duration::from_millis(150));
        assert_eq!(waiting.rejected_queries(), 4);

        // A request larger than the whole ceiling can never fit: no waiting.
        let started = Instant::now();
        assert!(waiting
            .reserve_query_headroom_until(usize::MAX, Some(far))
            .await
            .is_err());
        assert!(started.elapsed() < Duration::from_millis(150));

        let deadline = tokio::time::Instant::now() + Duration::from_millis(100);
        let started = Instant::now();
        assert!(waiting.await_query_headroom(deadline).await.is_err());
        assert!(started.elapsed() >= Duration::from_millis(100));

        // Without an admission wait the pool is not waited for: a full pool
        // is refused by the statement's own reservation instead.
        let immediate = Arc::new(MemoryGovernor::new(64 << 30));
        let pool = Arc::clone(immediate.query_memory_pool().unwrap());
        let holder = namidb_query::QueryMemoryBudget::new(usize::MAX).with_pool(Arc::clone(&pool));
        holder.charge(pool.capacity_bytes() - (1 << 20)).unwrap();
        assert!(!immediate.query_pool_has_room());
        let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
        let started = Instant::now();
        assert!(immediate.await_query_headroom(deadline).await.is_ok());
        assert!(started.elapsed() < Duration::from_secs(1));
        drop(holder);

        // No ceiling: always admitted at once.
        let open = Arc::new(MemoryGovernor::new(0).with_admission_wait(Duration::from_secs(5)));
        let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
        let started = Instant::now();
        assert!(open.await_query_headroom(deadline).await.is_ok());
        assert!(open.admit_query_until(Some(deadline)).await.is_ok());
        assert!(started.elapsed() < Duration::from_secs(1));
    }

    /// A run starts at zero and is measured from its start, not restarted by
    /// each new refusal.
    #[test]
    fn rejection_streak_starts_at_zero_and_measures_from_its_start() {
        let governor = MemoryGovernor::new(1);
        assert_eq!(governor.note_rejection_streak(), 0, "a new run starts at 0");
        let started = governor
            .rejection_streak_started_secs
            .load(Ordering::Relaxed);
        assert_ne!(started, 0, "an active run must record its start");

        // A second refusal within the gap is the SAME run: the start is
        // preserved, so the run can grow to the escalation threshold.
        assert_eq!(governor.note_rejection_streak(), 0);
        assert_eq!(
            governor
                .rejection_streak_started_secs
                .load(Ordering::Relaxed),
            started,
            "a continuing refusal must not restart the run"
        );
    }

    /// A quiet gap ends a run. One transient refusal, a long healthy period,
    /// then another refusal must NOT be reported as a multi-hour outage.
    #[test]
    fn a_quiet_gap_ends_the_rejection_run() {
        let governor = MemoryGovernor::new(1);
        assert_eq!(governor.note_rejection_streak(), 0);
        let first_start = governor
            .rejection_streak_started_secs
            .load(Ordering::Relaxed);

        // Backdate both clocks well past the gap, as an idle hour would.
        let long_ago = governor.now_secs().saturating_sub(3_600);
        governor
            .rejection_streak_started_secs
            .store(long_ago, Ordering::Relaxed);
        governor
            .last_rejection_secs
            .store(long_ago, Ordering::Relaxed);

        assert_eq!(
            governor.note_rejection_streak(),
            0,
            "a refusal after a long quiet gap starts a NEW run, not a 3600s one"
        );
        assert!(
            governor
                .rejection_streak_started_secs
                .load(Ordering::Relaxed)
                >= first_start,
            "the new run must be stamped now, not left in the past"
        );
    }

    /// A successful admission must NOT end a run: under partial pressure some
    /// requests still succeed, and resetting on those would mean a real
    /// outage never escalates.
    #[tokio::test]
    async fn a_successful_admission_does_not_end_the_rejection_run() {
        // Ceiling 0 disables the governor, so admission always succeeds.
        let governor = Arc::new(MemoryGovernor::new(0));
        governor.note_rejection_streak();
        let started = governor
            .rejection_streak_started_secs
            .load(Ordering::Relaxed);
        assert_ne!(started, 0);

        governor
            .admit_query()
            .await
            .expect("disabled governor admits");
        let _reservation = governor
            .reserve_query_headroom(1)
            .await
            .expect("disabled governor reserves");

        assert_eq!(
            governor
                .rejection_streak_started_secs
                .load(Ordering::Relaxed),
            started,
            "an interleaved success must leave the run intact"
        );
    }

    /// The statement clamp counts CHARACTERS. `String::truncate` takes a byte
    /// offset and panics inside a multi-byte character, and release builds
    /// abort on panic — so a Spanish statement would have killed the process
    /// from the memory-rejection path.
    #[test]
    fn statement_clamp_never_splits_a_multibyte_character() {
        // Every character is multi-byte, so a byte-offset cut is near-certain
        // to land mid-character.
        let statement = "ñ".repeat(PRESSURE_STATEMENT_CHARS * 2);
        let clamped = clamp_statement(&statement);
        assert!(clamped.ends_with('…'), "an elided statement must say so");
        assert_eq!(
            clamped.chars().filter(|c| *c == 'ñ').count(),
            PRESSURE_STATEMENT_CHARS
        );

        // A realistic accented query, and the boundary cases.
        let accented = format!(
            "MATCH (p:PRODUCTO) WHERE p.descripción = 'ñandú' RETURN p{}",
            "á".repeat(PRESSURE_STATEMENT_CHARS)
        );
        assert!(clamp_statement(&accented).ends_with('…'));
        assert_eq!(clamp_statement("corta"), "corta");
        assert_eq!(clamp_statement(""), "");
        let exact = "é".repeat(PRESSURE_STATEMENT_CHARS);
        assert_eq!(
            clamp_statement(&exact),
            exact,
            "a statement exactly at the limit is not elided"
        );
    }

    static SAMPLED: AtomicUsize = AtomicUsize::new(0);

    fn sampled() -> Option<usize> {
        Some(SAMPLED.load(Ordering::Relaxed))
    }

    /// Only the watchdog's governor tells maintenance what it sampled, on
    /// every sample, so the gate also sees the process come back down.
    /// (Stays under the ceiling: the gate is process-wide and other tests
    /// compact concurrently.)
    #[test]
    fn the_watchdog_governor_publishes_every_sample_to_the_maintenance_gate() {
        use namidb_storage::background::{memory_pressure, MemoryPressure};
        let other = MemoryGovernor::new(1000).with_resident_sampler(sampled);
        SAMPLED.store(950, Ordering::Relaxed);
        other.observe_resident();
        assert_eq!(memory_pressure(), MemoryPressure::Normal);

        let watchdog = MemoryGovernor::new(1000).with_resident_sampler(sampled);
        watchdog.publishes_pressure.store(true, Ordering::Relaxed);
        watchdog.observe_resident();
        assert_eq!(memory_pressure(), MemoryPressure::Reclaim);
        SAMPLED.store(100, Ordering::Relaxed);
        watchdog.observe_resident();
        assert_eq!(memory_pressure(), MemoryPressure::Normal);
    }

    static REUSE_VALUE: AtomicUsize = AtomicUsize::new(0);
    static REUSE_CALLS: AtomicUsize = AtomicUsize::new(0);

    fn counted() -> Option<usize> {
        REUSE_CALLS.fetch_add(1, Ordering::SeqCst);
        Some(REUSE_VALUE.load(Ordering::SeqCst))
    }

    /// 3.7: admissions far from the ceiling reuse a recent sample; near the
    /// reclaim threshold every admission samples afresh.
    #[test]
    fn admissions_reuse_a_recent_sample_only_far_from_the_ceiling() {
        let reuse = Duration::from_secs(3600);
        REUSE_VALUE.store(100, Ordering::SeqCst);
        let far = MemoryGovernor::new(1000)
            .with_resident_sampler(counted)
            .with_sample_reuse(reuse);
        let before = REUSE_CALLS.load(Ordering::SeqCst);
        for _ in 0..3 {
            assert_eq!(far.observe_admission_resident(), Some(100));
        }
        assert_eq!(REUSE_CALLS.load(Ordering::SeqCst) - before, 1);

        REUSE_VALUE.store(950, Ordering::SeqCst);
        let near = MemoryGovernor::new(1000)
            .with_resident_sampler(counted)
            .with_sample_reuse(reuse);
        let before = REUSE_CALLS.load(Ordering::SeqCst);
        for _ in 0..3 {
            assert_eq!(near.observe_admission_resident(), Some(950));
        }
        assert_eq!(REUSE_CALLS.load(Ordering::SeqCst) - before, 3);

        // The process sampler of a governor without a ceiling: the second
        // admission within the window reuses the first one's sample.
        let real = MemoryGovernor::new(0).with_sample_reuse(reuse);
        if real.observe_admission_resident().is_some() {
            assert!(real.recent_admission_sample().is_some());
        }

        // No reuse window (a test sampler's default): every admission samples.
        REUSE_VALUE.store(100, Ordering::SeqCst);
        let every = MemoryGovernor::new(1000).with_resident_sampler(counted);
        let before = REUSE_CALLS.load(Ordering::SeqCst);
        for _ in 0..3 {
            every.observe_admission_resident();
        }
        assert_eq!(REUSE_CALLS.load(Ordering::SeqCst) - before, 3);
    }

    /// 3.7: a governor without a ceiling neither queues a reclaim pass nor
    /// waits for one another admission queued.
    #[tokio::test]
    async fn admissions_without_a_ceiling_never_wait_for_a_reclaim() {
        let governor = Arc::new(MemoryGovernor::new(0));
        governor
            .reclaim_job_scheduled
            .store(true, Ordering::Release);
        let resident = tokio::time::timeout(Duration::from_secs(5), governor.reclaim_off_worker(7))
            .await
            .expect("an admission without a ceiling waited for a reclaim pass");
        assert_eq!(resident, 7);
        governor
            .reclaim_job_scheduled
            .store(false, Ordering::Release);
        let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
        governor.await_query_headroom(deadline).await.unwrap();
        assert!(!governor.reclaim_job_scheduled.load(Ordering::Acquire));
    }
}
