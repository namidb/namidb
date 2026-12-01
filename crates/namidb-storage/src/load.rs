//! Process load signal for the read path.
//!
//! Some read-path work is optional: a speculative column read raced against
//! an index seek, or several index probes in flight for one lookup. On an
//! idle engine that work buys latency; on a busy one it takes CPU from
//! statements that need it. This module gives the code making those choices
//! a cheap view of how loaded the process is.
//!
//! Two inputs feed it:
//!
//! - **Read counts**, kept by the server: [`AdmittedRead`] while a read holds
//!   its admission (it is executing) and [`QueuedRead`] while one waits for
//!   admission. Both are RAII guards over process-wide atomics.
//! - **CPU use**, sampled every [`SAMPLE_INTERVAL`] by the task that
//!   [`spawn_cpu_sampler`] starts: the process's CPU time against the CPUs it
//!   may use, smoothed, plus CPU throttling and pressure stall information
//!   from its cgroup when the kernel exposes them.
//!
//! [`pressure`] folds both into a [`Pressure`] level with two or three
//! relaxed atomic loads: no syscall, no lock.
//!
//! Embedded users (the Python binding, tests, tools) never start the sampler
//! and never enter a guard, so they always see [`Pressure::Idle`], which is
//! the behaviour from before this module. `NAMIDB_LOAD_AWARE=0` forces the
//! same in the server.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, AtomicU8, AtomicUsize, Ordering};
use std::sync::OnceLock;
use std::time::{Duration, Instant};

/// Env knob: `0`/`false`/`off`/`no` makes [`pressure`] always report
/// [`Pressure::Idle`] and keeps the CPU sampler from starting, which is the
/// 3.5.4 behaviour. Anything else (or unset) leaves it on.
pub const LOAD_AWARE_ENV: &str = "NAMIDB_LOAD_AWARE";

/// How often the CPU sampler takes a reading.
pub const SAMPLE_INTERVAL: Duration = Duration::from_millis(250);

/// Sentinel for an unknown CPU reading.
const BUSY_UNKNOWN: u32 = u32::MAX;

static ADMITTED_READS: AtomicUsize = AtomicUsize::new(0);
static QUEUED_READS: AtomicUsize = AtomicUsize::new(0);
/// Smoothed process CPU use, per mille of the CPUs it may use.
static CPU_BUSY_PERMILLE: AtomicU32 = AtomicU32::new(BUSY_UNKNOWN);
/// The CPU-derived [`Pressure`] the sampler last settled on.
static CPU_LEVEL: AtomicU8 = AtomicU8::new(Pressure::Idle as u8);
/// Number of sampler tasks running (0 or 1 in a server).
static SAMPLERS: AtomicUsize = AtomicUsize::new(0);
/// Test override for [`cpus`]; zero means none.
static CPUS_OVERRIDE: AtomicUsize = AtomicUsize::new(0);
/// Test override for [`enabled`]: 0 none, 1 on, 2 off.
static ENABLED_OVERRIDE: AtomicU8 = AtomicU8::new(0);

/// How loaded the process is, from the point of view of one running read.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum Pressure {
    /// Spare CPU: optional work may run.
    Idle = 0,
    /// Other reads hold about half the CPUs, or the CPUs are mostly busy.
    Busy = 1,
    /// Reads wait for admission, other reads outnumber the CPUs, or the CPUs
    /// are saturated.
    Saturated = 2,
}

impl Pressure {
    pub const ALL: [Pressure; 3] = [Pressure::Idle, Pressure::Busy, Pressure::Saturated];

    pub fn as_str(self) -> &'static str {
        match self {
            Pressure::Idle => "idle",
            Pressure::Busy => "busy",
            Pressure::Saturated => "saturated",
        }
    }

    fn from_u8(raw: u8) -> Self {
        match raw {
            0 => Pressure::Idle,
            1 => Pressure::Busy,
            _ => Pressure::Saturated,
        }
    }
}

/// Whether load-aware decisions are on ([`LOAD_AWARE_ENV`]).
pub fn enabled() -> bool {
    match ENABLED_OVERRIDE.load(Ordering::Relaxed) {
        1 => return true,
        2 => return false,
        _ => {}
    }
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| parse_enabled(std::env::var(LOAD_AWARE_ENV).ok().as_deref()))
}

fn parse_enabled(raw: Option<&str>) -> bool {
    !matches!(
        raw.map(|value| value.trim().to_ascii_lowercase())
            .as_deref(),
        Some("0" | "false" | "off" | "no")
    )
}

/// CPUs this process may use (the cgroup quota when one is set).
pub fn cpus() -> usize {
    let forced = CPUS_OVERRIDE.load(Ordering::Relaxed);
    if forced > 0 {
        return forced;
    }
    static CPUS: OnceLock<usize> = OnceLock::new();
    *CPUS.get_or_init(|| {
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
    })
}

/// Test hook: pretend the process may use `cpus` CPUs (`None` restores the
/// real count). Process-wide; tests that use it must not run concurrently
/// with other tests that read [`pressure`].
#[doc(hidden)]
pub fn set_cpus_for_tests(cpus: Option<usize>) {
    CPUS_OVERRIDE.store(cpus.unwrap_or(0), Ordering::Relaxed);
}

/// Test hook: force [`enabled`] (`None` restores the env knob).
#[doc(hidden)]
pub fn set_enabled_for_tests(enabled: Option<bool>) {
    let raw = match enabled {
        None => 0,
        Some(true) => 1,
        Some(false) => 2,
    };
    ENABLED_OVERRIDE.store(raw, Ordering::Relaxed);
}

/// Test hook: set the CPU-derived level and reading as the sampler would
/// (`None` = unknown reading, level Idle).
#[doc(hidden)]
pub fn set_cpu_reading_for_tests(busy_ratio: Option<f64>, level: Pressure) {
    CPU_BUSY_PERMILLE.store(
        busy_ratio.map_or(BUSY_UNKNOWN, ratio_to_permille),
        Ordering::Relaxed,
    );
    CPU_LEVEL.store(level as u8, Ordering::Relaxed);
}

/// Held by a read for as long as it is admitted (executing). The server
/// creates one with each read admission; dropping it, on any path including
/// a panic, takes the read off the count.
#[derive(Debug)]
#[must_use = "the read counts as admitted only while the guard lives"]
pub struct AdmittedRead(());

impl AdmittedRead {
    pub fn enter() -> Self {
        ADMITTED_READS.fetch_add(1, Ordering::Relaxed);
        crate::store_keepalive::note_foreground(); // 3.6 fcold
        Self(())
    }
}

impl Drop for AdmittedRead {
    fn drop(&mut self) {
        ADMITTED_READS.fetch_sub(1, Ordering::Relaxed);
    }
}

/// Held by a read while it waits for admission (a concurrency slot or
/// memory headroom).
#[derive(Debug)]
#[must_use = "the read counts as queued only while the guard lives"]
pub struct QueuedRead(());

impl QueuedRead {
    pub fn enter() -> Self {
        QUEUED_READS.fetch_add(1, Ordering::Relaxed);
        Self(())
    }
}

impl Drop for QueuedRead {
    fn drop(&mut self) {
        QUEUED_READS.fetch_sub(1, Ordering::Relaxed);
    }
}

/// Reads currently admitted.
pub fn admitted_reads() -> usize {
    ADMITTED_READS.load(Ordering::Relaxed)
}

/// Reads currently waiting for admission.
pub fn queued_reads() -> usize {
    QUEUED_READS.load(Ordering::Relaxed)
}

/// Statements running or waiting to run. Background work that should yield
/// to foreground reads (a warm-up prefetch, say) waits while this is
/// non-zero.
pub fn foreground_statements() -> usize {
    admitted_reads().saturating_add(queued_reads())
}

/// The smoothed CPU use (0.0 to 1.0 of the CPUs this process may use), or
/// `None` before the sampler's second reading or where it cannot read.
pub fn cpu_busy_ratio() -> Option<f64> {
    match CPU_BUSY_PERMILLE.load(Ordering::Relaxed) {
        BUSY_UNKNOWN => None,
        permille => Some(f64::from(permille) / 1000.0),
    }
}

/// Current load as seen by a read that is itself admitted.
///
/// The count part treats the caller as one of the admitted reads, so a lone
/// statement is never held back by its own presence, also on 1-2 CPU
/// engines. Always [`Pressure::Idle`] when [`enabled`] is false.
pub fn pressure() -> Pressure {
    if !enabled() {
        return Pressure::Idle;
    }
    classify(
        admitted_reads(),
        queued_reads(),
        cpus(),
        Pressure::from_u8(CPU_LEVEL.load(Ordering::Relaxed)),
    )
}

/// The pure rule behind [`pressure`]: the higher of the count level and the
/// CPU level.
///
/// - Saturated when any read waits for admission, or the other admitted
///   reads are at least as many as the CPUs.
/// - Busy when the other admitted reads number at least half the CPUs.
pub fn classify(admitted: usize, queued: usize, cpus: usize, cpu_level: Pressure) -> Pressure {
    let cpus = cpus.max(1);
    let others = admitted.saturating_sub(1);
    let count_level = if queued > 0 || others >= cpus {
        Pressure::Saturated
    } else if others.saturating_mul(2) >= cpus {
        Pressure::Busy
    } else {
        Pressure::Idle
    };
    count_level.max(cpu_level)
}

/// Whether optional speculative work may start now.
pub fn speculation_allowed() -> bool {
    pressure() == Pressure::Idle
}

/// How many of `configured` concurrent sub-requests (index probes, say) to
/// run at the current load: all of them when idle, half (at least two) when
/// busy, two when saturated. Never more than `configured`.
pub fn scaled_fanout(configured: usize) -> usize {
    scale_fanout(configured, pressure())
}

/// The pure rule behind [`scaled_fanout`].
pub fn scale_fanout(configured: usize, pressure: Pressure) -> usize {
    match pressure {
        Pressure::Idle => configured,
        Pressure::Busy => (configured / 2).max(2).min(configured),
        Pressure::Saturated => configured.min(2),
    }
}

/// A point-in-time view of every load input, for metrics.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LoadSnapshot {
    pub enabled: bool,
    pub admitted_reads: usize,
    pub queued_reads: usize,
    pub cpus: usize,
    pub cpu_busy_ratio: Option<f64>,
    pub cpu_level: Pressure,
    /// What [`pressure`] would return to one more read admitted now.
    pub pressure: Pressure,
    pub sampler_running: bool,
}

pub fn snapshot() -> LoadSnapshot {
    let enabled = enabled();
    let admitted_reads = admitted_reads();
    let queued_reads = queued_reads();
    let cpus = cpus();
    let cpu_level = Pressure::from_u8(CPU_LEVEL.load(Ordering::Relaxed));
    // The caller is not a read: ask as one more admitted read would.
    let pressure = if enabled {
        classify(
            admitted_reads.saturating_add(1),
            queued_reads,
            cpus,
            cpu_level,
        )
    } else {
        Pressure::Idle
    };
    LoadSnapshot {
        enabled,
        admitted_reads,
        queued_reads,
        cpus,
        cpu_busy_ratio: cpu_busy_ratio(),
        cpu_level,
        pressure,
        sampler_running: SAMPLERS.load(Ordering::Relaxed) > 0,
    }
}

// ---------------------------------------------------------------------------
// CPU sampler

/// Thresholds with hysteresis, as fractions of the CPUs this process may use.
const BUSY_ENTER: f64 = 0.55;
const BUSY_LEAVE: f64 = 0.40;
const SATURATED_ENTER: f64 = 0.85;
const SATURATED_LEAVE: f64 = 0.70;
/// `cpu.pressure` "some avg10" (percent of wall time some task stalled
/// waiting for a CPU) at or above which the level is Saturated.
const PSI_SATURATED: f64 = 20.0;
/// Weight of the newest reading in the moving average (about one second of
/// memory at a 250 ms interval).
const EWMA_ALPHA: f64 = 0.5;

/// Next CPU level from the current one and a smoothed reading, with
/// hysteresis so the level does not flap around a threshold. A throttled
/// period since the last reading means at least Busy; a CPU stall above
/// [`PSI_SATURATED`] means Saturated.
pub fn next_cpu_level(
    current: Pressure,
    busy: f64,
    throttled: bool,
    psi_some_avg10: Option<f64>,
) -> Pressure {
    let by_busy = match current {
        Pressure::Idle if busy >= SATURATED_ENTER => Pressure::Saturated,
        Pressure::Idle if busy >= BUSY_ENTER => Pressure::Busy,
        Pressure::Idle => Pressure::Idle,
        Pressure::Busy if busy >= SATURATED_ENTER => Pressure::Saturated,
        Pressure::Busy if busy < BUSY_LEAVE => Pressure::Idle,
        Pressure::Busy => Pressure::Busy,
        Pressure::Saturated if busy < BUSY_LEAVE => Pressure::Idle,
        Pressure::Saturated if busy < SATURATED_LEAVE => Pressure::Busy,
        Pressure::Saturated => Pressure::Saturated,
    };
    let mut level = by_busy;
    if throttled {
        level = level.max(Pressure::Busy);
    }
    if psi_some_avg10.is_some_and(|stall| stall >= PSI_SATURATED) {
        level = Pressure::Saturated;
    }
    level
}

fn ratio_to_permille(ratio: f64) -> u32 {
    if !ratio.is_finite() {
        return BUSY_UNKNOWN;
    }
    (ratio.clamp(0.0, 1.0) * 1000.0).round() as u32
}

/// `usage_usec` and `nr_throttled` from a cgroup v2 `cpu.stat`.
pub fn parse_cgroup_cpu_stat(text: &str) -> (Option<u64>, Option<u64>) {
    let mut usage = None;
    let mut throttled = None;
    for line in text.lines() {
        let mut fields = line.split_whitespace();
        match (fields.next(), fields.next()) {
            (Some("usage_usec"), Some(value)) => usage = value.parse().ok(),
            (Some("nr_throttled"), Some(value)) => throttled = value.parse().ok(),
            _ => {}
        }
    }
    (usage, throttled)
}

/// `some avg10` from a PSI `cpu.pressure` file.
pub fn parse_cpu_pressure(text: &str) -> Option<f64> {
    let line = text.lines().find(|line| line.starts_with("some "))?;
    line.split_whitespace()
        .find_map(|field| field.strip_prefix("avg10="))
        .and_then(|value| value.parse().ok())
}

/// User plus system CPU time, in clock ticks, from `/proc/self/stat`. The
/// command name (field 2) may hold spaces and parentheses, so fields are
/// counted from the last `)`.
pub fn parse_proc_stat_ticks(text: &str) -> Option<u64> {
    let rest = &text[text.rfind(')')? + 1..];
    let mut fields = rest.split_whitespace();
    // `rest` starts at field 3 (state); utime and stime are fields 14 and 15.
    let utime: u64 = fields.nth(11)?.parse().ok()?;
    let stime: u64 = fields.next()?.parse().ok()?;
    Some(utime.saturating_add(stime))
}

/// Clock ticks per second for `/proc/self/stat` (`USER_HZ`).
fn clock_ticks_per_second() -> u64 {
    #[cfg(unix)]
    {
        // SAFETY: sysconf has no preconditions.
        let ticks = unsafe { libc::sysconf(libc::_SC_CLK_TCK) };
        if ticks > 0 {
            return ticks as u64;
        }
    }
    100
}

/// The process's cgroup v2 directory and whether it is the root of its
/// cgroup namespace (a container's own group).
fn own_cgroup_v2_dir(root: &Path, membership: &str) -> Option<(PathBuf, bool)> {
    let relative = membership
        .lines()
        .find_map(|line| line.strip_prefix("0::"))?
        .trim();
    let mut out = root.to_path_buf();
    let mut is_root = true;
    for component in Path::new(relative).components() {
        match component {
            std::path::Component::RootDir | std::path::Component::CurDir => {}
            std::path::Component::Normal(part) => {
                out.push(part);
                is_root = false;
            }
            std::path::Component::ParentDir | std::path::Component::Prefix(_) => return None,
        }
    }
    Some((out, is_root))
}

/// Where the sampler reads from.
#[derive(Debug, Clone)]
struct CpuSources {
    /// The process's cgroup v2 directory, when there is one.
    cgroup: Option<PathBuf>,
    /// Read CPU time from the cgroup (a container's own group, which holds
    /// only this process tree) rather than from `/proc/self/stat` (a shared
    /// group, a session on a host, holds other processes too).
    usage_from_cgroup: bool,
}

impl CpuSources {
    fn discover() -> Self {
        let root = Path::new("/sys/fs/cgroup");
        let found = std::fs::read_to_string("/proc/self/cgroup")
            .ok()
            .and_then(|membership| own_cgroup_v2_dir(root, &membership))
            .filter(|(dir, _)| dir.join("cpu.stat").is_file());
        match found {
            Some((dir, is_root)) => Self {
                cgroup: Some(dir),
                usage_from_cgroup: is_root,
            },
            None => Self {
                cgroup: None,
                usage_from_cgroup: false,
            },
        }
    }
}

/// One raw reading.
#[derive(Debug, Clone, Copy, Default)]
struct CpuReading {
    /// Cumulative CPU time in microseconds.
    cpu_micros: Option<u64>,
    nr_throttled: Option<u64>,
    psi_some_avg10: Option<f64>,
}

fn read_cpu(sources: &CpuSources, ticks_per_second: u64) -> CpuReading {
    let mut reading = CpuReading::default();
    if let Some(dir) = &sources.cgroup {
        if let Ok(text) = std::fs::read_to_string(dir.join("cpu.stat")) {
            let (usage, throttled) = parse_cgroup_cpu_stat(&text);
            reading.nr_throttled = throttled;
            if sources.usage_from_cgroup {
                reading.cpu_micros = usage;
            }
        }
        reading.psi_some_avg10 = std::fs::read_to_string(dir.join("cpu.pressure"))
            .ok()
            .as_deref()
            .and_then(parse_cpu_pressure);
    }
    if reading.cpu_micros.is_none() {
        reading.cpu_micros = std::fs::read_to_string("/proc/self/stat")
            .ok()
            .as_deref()
            .and_then(parse_proc_stat_ticks)
            .map(|ticks| ticks.saturating_mul(1_000_000) / ticks_per_second.max(1));
    }
    reading
}

/// Smoothing and level state between readings.
#[derive(Debug, Default)]
struct CpuTracker {
    last: Option<(Instant, CpuReading)>,
    ewma: Option<f64>,
    level: Option<Pressure>,
}

impl CpuTracker {
    /// Fold a reading taken at `now` in; returns the smoothed busy ratio and
    /// the new level, or `None` while there is no usable interval yet.
    fn observe(
        &mut self,
        now: Instant,
        reading: CpuReading,
        cpus: usize,
    ) -> Option<(f64, Pressure)> {
        let previous = self.last.replace((now, reading));
        let (then, before) = previous?;
        let wall = now.saturating_duration_since(then).as_secs_f64();
        let (Some(used_after), Some(used_before)) = (reading.cpu_micros, before.cpu_micros) else {
            return None;
        };
        if wall <= 0.0 {
            return None;
        }
        let used = used_after.saturating_sub(used_before) as f64 / 1_000_000.0;
        let ratio = (used / (wall * cpus.max(1) as f64)).clamp(0.0, 1.0);
        let smoothed = match self.ewma {
            None => ratio,
            Some(previous) => previous + EWMA_ALPHA * (ratio - previous),
        };
        self.ewma = Some(smoothed);
        let throttled = matches!(
            (reading.nr_throttled, before.nr_throttled),
            (Some(after), Some(before)) if after > before
        );
        let level = next_cpu_level(
            self.level.unwrap_or(Pressure::Idle),
            smoothed,
            throttled,
            reading.psi_some_avg10,
        );
        self.level = Some(level);
        Some((smoothed, level))
    }
}

struct SamplerRunning;

impl SamplerRunning {
    fn enter() -> Self {
        SAMPLERS.fetch_add(1, Ordering::Relaxed);
        Self
    }
}

impl Drop for SamplerRunning {
    fn drop(&mut self) {
        // The last sampler to stop leaves no stale reading behind.
        if SAMPLERS.fetch_sub(1, Ordering::Relaxed) == 1 {
            CPU_BUSY_PERMILLE.store(BUSY_UNKNOWN, Ordering::Relaxed);
            CPU_LEVEL.store(Pressure::Idle as u8, Ordering::Relaxed);
        }
    }
}

/// Start the CPU sampler: a task that reads the process's CPU use every
/// [`SAMPLE_INTERVAL`] until `shutdown` turns true or its sender is dropped.
/// Returns `None` (and starts nothing) when [`enabled`] is false. Each
/// reading is a few small reads of kernel-generated files; where none is
/// readable the CPU part stays unknown and only the read counts apply.
pub fn spawn_cpu_sampler(
    mut shutdown: tokio::sync::watch::Receiver<bool>,
) -> Option<tokio::task::JoinHandle<()>> {
    if !enabled() {
        return None;
    }
    let sources = CpuSources::discover();
    let ticks_per_second = clock_ticks_per_second();
    tracing::debug!(
        cgroup = ?sources.cgroup,
        usage_from_cgroup = sources.usage_from_cgroup,
        cpus = cpus(),
        "load sampler started"
    );
    Some(tokio::spawn(async move {
        let _running = SamplerRunning::enter();
        let mut tracker = CpuTracker::default();
        let mut tick = tokio::time::interval(SAMPLE_INTERVAL);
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
                    let reading = read_cpu(&sources, ticks_per_second);
                    if let Some((busy, level)) = tracker.observe(Instant::now(), reading, cpus()) {
                        CPU_BUSY_PERMILLE.store(ratio_to_permille(busy), Ordering::Relaxed);
                        CPU_LEVEL.store(level as u8, Ordering::Relaxed);
                    }
                }
            }
        }
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Tests that touch the process-wide counters or overrides run one at a
    /// time.
    static SERIAL: std::sync::Mutex<()> = std::sync::Mutex::new(());

    fn serial() -> std::sync::MutexGuard<'static, ()> {
        SERIAL
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    #[test]
    fn guards_count_while_alive_and_after_a_panic() {
        let _serial = serial();
        let (admitted, queued) = (admitted_reads(), queued_reads());
        let read = AdmittedRead::enter();
        let wait = QueuedRead::enter();
        assert_eq!(admitted_reads(), admitted + 1);
        assert_eq!(queued_reads(), queued + 1);
        assert_eq!(foreground_statements(), admitted + queued + 2);
        drop(wait);
        assert_eq!(queued_reads(), queued);
        drop(read);
        assert_eq!(admitted_reads(), admitted);

        let panicked = std::panic::catch_unwind(|| {
            let _read = AdmittedRead::enter();
            let _wait = QueuedRead::enter();
            panic!("statement failed");
        });
        assert!(panicked.is_err());
        assert_eq!(admitted_reads(), admitted);
        assert_eq!(queued_reads(), queued);
    }

    #[test]
    fn classify_counts_other_reads_against_the_cpus() {
        use Pressure::*;
        // A lone statement is idle on any CPU count, even one.
        for cpus in [1, 2, 4, 8] {
            assert_eq!(classify(1, 0, cpus, Idle), Idle, "cpus={cpus}");
            assert_eq!(classify(0, 0, cpus, Idle), Idle, "cpus={cpus}");
        }
        // 4 CPUs: others 0-1 idle, 2-3 busy, 4+ saturated.
        assert_eq!(classify(2, 0, 4, Idle), Idle);
        assert_eq!(classify(3, 0, 4, Idle), Busy);
        assert_eq!(classify(4, 0, 4, Idle), Busy);
        assert_eq!(classify(5, 0, 4, Idle), Saturated);
        // 2 CPUs: a second statement is busy, a third saturates.
        assert_eq!(classify(2, 0, 2, Idle), Busy);
        assert_eq!(classify(3, 0, 2, Idle), Saturated);
        // Anyone queued saturates.
        assert_eq!(classify(1, 1, 8, Idle), Saturated);
        // The CPU level raises, never lowers.
        assert_eq!(classify(1, 0, 8, Busy), Busy);
        assert_eq!(classify(1, 0, 8, Saturated), Saturated);
        assert_eq!(classify(9, 0, 8, Idle), Saturated);
        // Zero CPUs is treated as one.
        assert_eq!(classify(2, 0, 0, Idle), Saturated);
    }

    #[test]
    fn fanout_scales_down_and_never_up() {
        use Pressure::*;
        assert_eq!(scale_fanout(8, Idle), 8);
        assert_eq!(scale_fanout(8, Busy), 4);
        assert_eq!(scale_fanout(8, Saturated), 2);
        assert_eq!(scale_fanout(3, Busy), 2);
        assert_eq!(scale_fanout(1, Busy), 1);
        assert_eq!(scale_fanout(1, Saturated), 1);
        assert_eq!(scale_fanout(0, Saturated), 0);
        for configured in 0..40 {
            for pressure in Pressure::ALL {
                assert!(scale_fanout(configured, pressure) <= configured);
            }
        }
    }

    #[test]
    fn pressure_reads_counts_cpu_level_and_the_switch() {
        let _serial = serial();
        set_cpus_for_tests(Some(4));
        set_enabled_for_tests(Some(true));
        set_cpu_reading_for_tests(None, Pressure::Idle);
        let base = admitted_reads();
        assert_eq!(base, 0, "no guard outlives its test");
        let guards: Vec<_> = (0..3).map(|_| AdmittedRead::enter()).collect();
        assert_eq!(pressure(), Pressure::Busy);
        assert!(!speculation_allowed());
        assert_eq!(scaled_fanout(8), 4);
        let more: Vec<_> = (0..2).map(|_| AdmittedRead::enter()).collect();
        assert_eq!(pressure(), Pressure::Saturated);
        assert_eq!(scaled_fanout(8), 2);
        drop(more);
        drop(guards);
        assert_eq!(pressure(), Pressure::Idle);
        assert!(speculation_allowed());

        set_cpu_reading_for_tests(Some(0.9), Pressure::Saturated);
        assert_eq!(pressure(), Pressure::Saturated);
        assert_eq!(cpu_busy_ratio(), Some(0.9));
        let view = snapshot();
        assert_eq!(view.cpu_level, Pressure::Saturated);
        assert_eq!(view.pressure, Pressure::Saturated);
        assert_eq!(view.cpus, 4);
        set_cpu_reading_for_tests(Some(0.1), Pressure::Idle);
        let _two: Vec<_> = (0..2).map(|_| AdmittedRead::enter()).collect();
        // Two running: a third admitted read sees two others on four CPUs.
        assert_eq!(snapshot().pressure, Pressure::Busy);
        assert_eq!(pressure(), Pressure::Idle);
        drop(_two);

        // NAMIDB_LOAD_AWARE=0: idle whatever the inputs.
        set_enabled_for_tests(Some(false));
        let _held: Vec<_> = (0..6).map(|_| AdmittedRead::enter()).collect();
        let _waiting = QueuedRead::enter();
        assert_eq!(pressure(), Pressure::Idle);
        assert!(speculation_allowed());
        assert_eq!(scaled_fanout(8), 8);

        set_cpu_reading_for_tests(None, Pressure::Idle);
        set_enabled_for_tests(None);
        set_cpus_for_tests(None);
    }

    #[test]
    fn env_switch_parsing() {
        assert!(parse_enabled(None));
        assert!(parse_enabled(Some("1")));
        assert!(parse_enabled(Some("on")));
        assert!(parse_enabled(Some("")));
        for off in ["0", "false", "OFF", " no "] {
            assert!(!parse_enabled(Some(off)), "{off}");
        }
    }

    #[test]
    fn cpu_level_hysteresis() {
        use Pressure::*;
        assert_eq!(next_cpu_level(Idle, 0.50, false, None), Idle);
        assert_eq!(next_cpu_level(Idle, 0.55, false, None), Busy);
        assert_eq!(next_cpu_level(Idle, 0.90, false, None), Saturated);
        // Busy holds between the leave and enter thresholds.
        assert_eq!(next_cpu_level(Busy, 0.45, false, None), Busy);
        assert_eq!(next_cpu_level(Busy, 0.39, false, None), Idle);
        assert_eq!(next_cpu_level(Busy, 0.85, false, None), Saturated);
        // Saturated holds down to its leave threshold.
        assert_eq!(next_cpu_level(Saturated, 0.75, false, None), Saturated);
        assert_eq!(next_cpu_level(Saturated, 0.60, false, None), Busy);
        assert_eq!(next_cpu_level(Saturated, 0.10, false, None), Idle);
        // Throttling lifts to Busy; a CPU stall saturates.
        assert_eq!(next_cpu_level(Idle, 0.10, true, None), Busy);
        assert_eq!(next_cpu_level(Saturated, 0.90, true, None), Saturated);
        assert_eq!(next_cpu_level(Idle, 0.10, false, Some(19.9)), Idle);
        assert_eq!(next_cpu_level(Idle, 0.10, false, Some(35.0)), Saturated);
    }

    #[test]
    fn parses_cgroup_cpu_stat() {
        let text = "usage_usec 123456789\nuser_usec 100000000\nsystem_usec 23456789\n\
                    core_sched.force_idle_usec 0\nnr_periods 5000\nnr_throttled 17\n\
                    throttled_usec 400000\nnr_bursts 0\nburst_usec 0\n";
        assert_eq!(parse_cgroup_cpu_stat(text), (Some(123_456_789), Some(17)));
        // No CPU controller limits: no throttling lines.
        assert_eq!(
            parse_cgroup_cpu_stat("usage_usec 42\nuser_usec 40\nsystem_usec 2\n"),
            (Some(42), None)
        );
        assert_eq!(
            parse_cgroup_cpu_stat("garbage\nusage_usec x\n"),
            (None, None)
        );
    }

    #[test]
    fn parses_cpu_pressure() {
        let text = "some avg10=12.34 avg60=5.00 avg300=1.00 total=123456\n\
                    full avg10=0.00 avg60=0.00 avg300=0.00 total=0\n";
        assert_eq!(parse_cpu_pressure(text), Some(12.34));
        assert_eq!(
            parse_cpu_pressure("full avg10=3.00 avg60=0 avg300=0 total=0\n"),
            None
        );
        assert_eq!(parse_cpu_pressure(""), None);
    }

    #[test]
    fn parses_proc_self_stat() {
        // Field 14 utime = 1500, field 15 stime = 250.
        let text = "4242 (namidb-server) S 1 4242 4242 0 -1 4194560 9000 0 3 0 \
                    1500 250 0 0 20 0 18 0 1234 567890 1234 18446744073709551615";
        assert_eq!(parse_proc_stat_ticks(text), Some(1750));
        // A command name with spaces and parentheses.
        let odd = "7 (a) b (c)) R 1 7 7 0 -1 0 0 0 0 0 11 22 0 0 20 0 1 0 1 1 1";
        assert_eq!(parse_proc_stat_ticks(odd), Some(33));
        assert_eq!(parse_proc_stat_ticks("7 (short) R 1"), None);
        assert_eq!(parse_proc_stat_ticks("no parenthesis"), None);
    }

    #[test]
    fn finds_the_own_cgroup_v2_directory() {
        let root = Path::new("/sys/fs/cgroup");
        assert_eq!(
            own_cgroup_v2_dir(root, "0::/\n"),
            Some((PathBuf::from("/sys/fs/cgroup"), true))
        );
        assert_eq!(
            own_cgroup_v2_dir(root, "0::/user.slice/session-1.scope\n"),
            Some((
                PathBuf::from("/sys/fs/cgroup/user.slice/session-1.scope"),
                false
            ))
        );
        // cgroup v1 only: no unified line.
        assert_eq!(own_cgroup_v2_dir(root, "4:cpu,cpuacct:/x\n"), None);
        assert_eq!(own_cgroup_v2_dir(root, "0::/../../etc\n"), None);
    }

    #[test]
    fn tracker_smooths_and_settles_a_level() {
        let start = Instant::now();
        let mut tracker = CpuTracker::default();
        let reading = |micros| CpuReading {
            cpu_micros: Some(micros),
            ..CpuReading::default()
        };
        // First reading: no interval yet.
        assert!(tracker.observe(start, reading(0), 2).is_none());
        // 0.5 s of CPU over 0.25 s on 2 CPUs: 100 %.
        let (busy, level) = tracker
            .observe(start + Duration::from_millis(250), reading(500_000), 2)
            .unwrap();
        assert!((busy - 1.0).abs() < 1e-9);
        assert_eq!(level, Pressure::Saturated);
        // Then idle: the average halves each tick and the level steps down.
        let (busy, level) = tracker
            .observe(start + Duration::from_millis(500), reading(500_000), 2)
            .unwrap();
        assert!((busy - 0.5).abs() < 1e-9);
        assert_eq!(level, Pressure::Busy);
        let (busy, level) = tracker
            .observe(start + Duration::from_millis(750), reading(500_000), 2)
            .unwrap();
        assert!((busy - 0.25).abs() < 1e-9);
        assert_eq!(level, Pressure::Idle);
        // An unreadable source keeps the last state.
        assert!(tracker
            .observe(start + Duration::from_secs(1), CpuReading::default(), 2)
            .is_none());
    }

    #[test]
    fn sampler_stops_on_shutdown_and_clears_its_reading() {
        let _serial = serial();
        set_enabled_for_tests(Some(true));
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        runtime.block_on(async {
            let (tx, rx) = tokio::sync::watch::channel(false);
            let handle = spawn_cpu_sampler(rx).expect("enabled sampler starts");
            tokio::time::sleep(SAMPLE_INTERVAL * 3).await;
            assert!(snapshot().sampler_running);
            tx.send(true).unwrap();
            tokio::time::timeout(Duration::from_secs(5), handle)
                .await
                .expect("sampler stops")
                .unwrap();
        });
        assert!(!snapshot().sampler_running);
        assert_eq!(cpu_busy_ratio(), None);
        assert_eq!(CPU_LEVEL.load(Ordering::Relaxed), Pressure::Idle as u8);

        set_enabled_for_tests(Some(false));
        let started = runtime.block_on(async {
            let (_tx, rx) = tokio::sync::watch::channel(false);
            spawn_cpu_sampler(rx).is_some()
        });
        assert!(!started, "disabled starts nothing");
        set_enabled_for_tests(None);
    }
}
