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

// ───────────────────── 3.8: the memory guard's basis ─────────────────────

/// `NAMIDB_MEMORY_GUARD_BASIS`: what the ceiling is compared with.
/// `in_use` (default): memory the process uses, the live heap counted by
/// the server's allocator wrapper ([`crate::alloc_count`]) plus shared
/// resident pages plus what was resident outside the heap at startup
/// (thread stacks, static data). Resident memory stays a backstop: over the
/// ceiling it makes every thread hand its free pages back, and at
/// [`BACKSTOP_PERCENT`] of the ceiling it refuses and stops work even when
/// the memory in use is under it. `rss`: compare the resident set, as
/// before 3.8 (the allocator wrapper keeps counting, which is cheaper than
/// checking the switch at every allocation, but nothing reads the count).
pub const GUARD_BASIS_ENV: &str = "NAMIDB_MEMORY_GUARD_BASIS";
/// Resident memory, as a share of the ceiling, at which the `in_use` guard
/// refuses and stops work whatever the memory in use (memory outside the
/// counted heap: C libraries, buffers the kernel maps, fragmentation).
pub const BACKSTOP_PERCENT: usize = 105;
/// `NAMIDB_MEMORY_SMALL_PLAN=0`: no small-plan defaults (3.7 values) below
/// [`SMALL_PLAN_MAX_BYTES`].
pub const SMALL_PLAN_ENV: &str = "NAMIDB_MEMORY_SMALL_PLAN";
/// Ceilings under this get the small-plan defaults: the allocator returns
/// freed memory at once while resident memory is near the ceiling with a
/// large share of it in use ([`PROMPT_IN_USE_ENV`]), a query-pool admission
/// floor of at most 64 MiB, and cache reclaim at 85%.
/// The per-query `auto` budget stays [`AUTO_QUERY_MEMORY_PERCENT`] (25% on
/// small engines made them answer 413 `query_memory_limit` to statements
/// 3.7.0 answered, with no measurement showing what it prevented).
pub const SMALL_PLAN_MAX_BYTES: usize = 8 << 30;
const SMALL_PLAN_RECLAIM_PERCENT: usize = 85;
const SMALL_PLAN_POOL_FLOOR_MAX_BYTES: usize = 64 << 20;
const THREAD_KEEP_ALIVE: Duration = Duration::from_secs(60);
/// `NAMIDB_ALLOCATOR_PROMPT_IN_USE_PERCENT` (default 40 under an 8 GiB
/// ceiling, off at 8 GiB and above or with [`SMALL_PLAN_ENV`] `=0`; `0` =
/// off): the allocator's prompt-return mode (freed memory goes back to the
/// operating system at once, see [`note_allocator_pressure`]) also starts
/// when the memory in use reaches this share of the ceiling (3.7.0's rule
/// alone waits for 80% of the ceiling resident). Started that way, it lasts
/// while the memory in use stays within [`PROMPT_IN_USE_HYSTERESIS_PERCENT`]
/// points of this share and resident memory reached
/// [`PROMPT_STAY_RESIDENT_PERCENT`] of the ceiling within the last
/// [`PROMPT_STAY_WINDOW`] (or while it is over the 75% the resident rule
/// ends at). Needs the `in_use` basis.
///
/// The allocator keeps freed memory committed for its purge delay (10 s,
/// as in 3.7.0) so that a statement that runs again soon finds its pages
/// still mapped; in prompt-return mode a read that reuses its working
/// memory faults it in again on every statement (a blob-scanning read took
/// 1.7-2x 3.7.0's time). A 1 GiB engine under sustained 768-dimensional
/// vector writes holds 26-75% of its ceiling in use, frees 30-60 MB a
/// second and, with freed memory kept for any delay, reached its resident
/// backstop; it needs the mode for as long as the load lasts, while its
/// resident set swings between about 45% and 95% of the ceiling. A small
/// engine that mostly reads with its cache full holds about 30% in use
/// (the cache budget of a hosted plan is about 31% of its ceiling) and,
/// in prompt-return mode, under 55% resident: 3.8.0 release candidates
/// kept the mode from 30% in use alone, and that read took 1.6-1.8x
/// 3.7.0's time on a 410 MiB ceiling with its cache full.
pub const PROMPT_IN_USE_ENV: &str = "NAMIDB_ALLOCATOR_PROMPT_IN_USE_PERCENT";
const DEFAULT_PROMPT_IN_USE_PERCENT: usize = 40;
/// How far under [`PROMPT_IN_USE_ENV`] the memory in use may fall while
/// prompt return started by it lasts.
const PROMPT_IN_USE_HYSTERESIS_PERCENT: usize = 15;
/// Prompt return started by the memory in use lasts while resident memory
/// reached this share of the ceiling within [`PROMPT_STAY_WINDOW`]: in
/// prompt-return mode a write load's resident memory swings from one
/// second to the next, so the current sample alone would switch the mode
/// back and forth, and an engine that has stayed under this share for the
/// window has room for the allocator's delay.
pub const PROMPT_STAY_RESIDENT_PERCENT: usize = 60;
/// See [`PROMPT_STAY_RESIDENT_PERCENT`].
pub const PROMPT_STAY_WINDOW: Duration = Duration::from_secs(60);
/// `NAMIDB_MEMORY_PURGE_IDLE_MS` (default 2000 under an 8 GiB ceiling, off
/// at 8 GiB and above or with [`SMALL_PLAN_ENV`] `=0`; `0` = off): once no
/// statement has run or started for this
/// long, every runtime thread hands its free pages back if the allocator
/// holds at least [`IDLE_PURGE_MIN_BYTES`] (or 1% of the ceiling) more than
/// is in use. Needs a ceiling and the `in_use` basis.
///
/// The purge costs the next statement: every thread takes fresh pages from
/// the kernel again (page faults). On an 8 GiB or larger ceiling 3.7 never
/// purged when idle and the busy-time purges ([`PURGE_RETAINED_ENV`], the
/// reclaim and probe purges near the ceiling) still return memory, so the
/// idle purge is a small-plan default only.
pub const PURGE_IDLE_ENV: &str = "NAMIDB_MEMORY_PURGE_IDLE_MS";
const DEFAULT_PURGE_IDLE: Duration = Duration::from_secs(2);
const IDLE_PURGE_MIN_BYTES: usize = 32 << 20;
/// `NAMIDB_MEMORY_PURGE_RETAINED_PERCENT` (default 10; `0` = off): while
/// statements run, a purge also runs (at most every
/// [`PURGE_MIN_INTERVAL`]) when resident memory exceeds the memory in use by
/// this share of the ceiling.
pub const PURGE_RETAINED_ENV: &str = "NAMIDB_MEMORY_PURGE_RETAINED_PERCENT";
const DEFAULT_PURGE_RETAINED_PERCENT: usize = 10;
/// Shortest gap between two process-wide purges, at the ceiling and below.
const PURGE_MIN_INTERVAL_AT_CEILING: Duration = Duration::from_secs(1);
const PURGE_MIN_INTERVAL: Duration = Duration::from_secs(5);
/// How long the idle-thread sweep holds each runtime thread it reached, so
/// one thread does not take two of its tasks.
const SWEEP_WAIT: Duration = Duration::from_millis(50);

/// 3.8: request body bytes (all requests together, counted as they arrive)
/// HTTP requests may hold while they read their bodies ahead of the idle
/// grant ([`MemoryGovernor::reserve_query_headroom_before_body`]). A request
/// whose next bytes do not fit waits for room until its admission deadline.
/// Nothing is counted for a body before it arrives, so clients slow to send
/// theirs hold back no one else.
pub const IDLE_PREREAD_MAX_BYTES: usize = 4 << 20;

/// 3.8: the most a request whose body is larger than
/// [`IDLE_PREREAD_MAX_BYTES`] by its declared size (a chunked body counts at
/// the body limit) may read ahead of the idle grant; a longer body is
/// refused for memory.
pub const IDLE_PREREAD_UNSIZED_BYTES: usize = IDLE_PREREAD_MAX_BYTES / 4;
const SWEEP_MAX_THREADS: usize = 1024;
/// Over the ceiling, a running statement is stopped only when it holds the
/// most working memory; past this grace any statement that probes stops.
const VICTIM_GRACE: Duration = Duration::from_secs(1);

/// What the guard compares with the ceiling (see [`GUARD_BASIS_ENV`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GuardBasis {
    InUse,
    Rss,
}

impl GuardBasis {
    pub fn as_str(self) -> &'static str {
        match self {
            GuardBasis::InUse => "in_use",
            GuardBasis::Rss => "rss",
        }
    }
}

/// Parse a [`GUARD_BASIS_ENV`] value (`None`/empty: the default).
pub fn parse_guard_basis(raw: Option<&str>) -> Result<GuardBasis, String> {
    match raw.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
        None | Some("") | Some("in_use") | Some("in-use") | Some("inuse") => Ok(GuardBasis::InUse),
        Some("rss") | Some("resident") => Ok(GuardBasis::Rss),
        Some(other) => Err(format!(
            "{GUARD_BASIS_ENV} must be in_use or rss, not {other:?}"
        )),
    }
}

/// The configured basis; a malformed value (which the server refuses at
/// startup) reads as the default here.
pub fn guard_basis() -> GuardBasis {
    static BASIS: std::sync::OnceLock<GuardBasis> = std::sync::OnceLock::new();
    *BASIS.get_or_init(|| {
        parse_guard_basis(std::env::var(GUARD_BASIS_ENV).ok().as_deref())
            .unwrap_or(GuardBasis::InUse)
    })
}

fn small_plan_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(
            std::env::var(SMALL_PLAN_ENV)
                .map(|value| value.trim().to_ascii_lowercase())
                .as_deref(),
            Ok("0" | "false" | "off" | "no")
        )
    })
}

/// Whether a process ceiling of `max_bytes` gets the small-plan defaults.
pub fn small_plan(max_bytes: usize) -> bool {
    small_plan_with(max_bytes, small_plan_enabled())
}

fn small_plan_with(max_bytes: usize, enabled: bool) -> bool {
    enabled && max_bytes > 0 && max_bytes < SMALL_PLAN_MAX_BYTES
}

/// Share of the ceiling at which reconstructible caches are reclaimed.
fn reclaim_percent_for(max_bytes: usize) -> usize {
    if small_plan(max_bytes) {
        SMALL_PLAN_RECLAIM_PERCENT
    } else {
        RECLAIM_PERCENT
    }
}

/// Share of the ceiling one query's `auto` budget gets: the same on every
/// plan.
pub fn auto_query_memory_percent(_max_bytes: usize) -> usize {
    AUTO_QUERY_MEMORY_PERCENT
}

/// `NAMIDB_RUNTIME_THREAD_KEEP_ALIVE_MS`: how long an idle blocking-pool
/// thread is kept (default 60 s, as in 3.7.0).
///
/// The 3.8.0 release candidates kept idle threads 10 s under an 8 GiB
/// ceiling so that an exiting thread gave its heap back sooner; a read load
/// that keeps starting threads then faulted its working memory in again
/// (a blob-scanning read on a 921 MiB engine averaged 81-84 ms against
/// about 76 ms with 60 s). Idle threads now give their free pages back at
/// every process-wide purge instead, also while statements run in
/// prompt-return mode ([`global_purge`]).
pub const THREAD_KEEP_ALIVE_ENV: &str = "NAMIDB_RUNTIME_THREAD_KEEP_ALIVE_MS";

/// How long an idle runtime thread is kept: [`THREAD_KEEP_ALIVE_ENV`]
/// decides when set.
pub fn runtime_thread_keep_alive(_max_bytes: usize) -> Duration {
    match std::env::var(THREAD_KEEP_ALIVE_ENV) {
        Ok(_) => duration_ms_env(THREAD_KEEP_ALIVE_ENV, THREAD_KEEP_ALIVE),
        Err(_) => THREAD_KEEP_ALIVE,
    }
}

/// Ceilings under this turn transparent huge pages off for the process
/// from the start ([`transparent_huge_pages_off`]); ceilings from this up
/// to [`SMALL_PLAN_MAX_BYTES`] turn them off only while the allocator is
/// in prompt-return mode ([`transparent_huge_pages_follow_prompt`]).
pub const THP_OFF_FROM_START_MAX_BYTES: usize = 2 << 30;

/// Whether a ceiling of `max_bytes` turns transparent huge pages off for
/// the process from the start (a ceiling under
/// [`THP_OFF_FROM_START_MAX_BYTES`] with the small-plan defaults, unless
/// the operator set mimalloc's own `MIMALLOC_ALLOW_THP`, given here as
/// `allow_thp_set`).
///
/// With the kernel's THP mode `always`, the allocator's heap is backed by
/// 2 MiB pages: memory it frees and purges (64 KiB at a time) stays
/// resident while any other part of the same 2 MiB page is used, and the
/// kernel's background collapse fills purged ranges in again. On a 1 GiB
/// engine taking vector writes that left 450-530 MB resident beyond the
/// memory in use, enough for the cgroup to kill the process: one write
/// burst there goes from a quiet engine to its ceiling within seconds.
pub fn transparent_huge_pages_off(max_bytes: usize, allow_thp_set: bool) -> bool {
    !allow_thp_set && small_plan(max_bytes) && max_bytes < THP_OFF_FROM_START_MAX_BYTES
}

/// Whether a ceiling of `max_bytes` turns transparent huge pages off while
/// the allocator is in prompt-return mode and back on when it ends (a
/// small plan at or over [`THP_OFF_FROM_START_MAX_BYTES`], unless the
/// operator set `MIMALLOC_ALLOW_THP`).
///
/// Off from the start, a 4 GiB engine (3.2 GiB ceiling) flushed and
/// compacted a store with 40,000 property names 4-9% slower than 3.7.0,
/// which kept them; with them on, a 60-minute 768-dimensional write load
/// at that size stayed within its ceiling. Turning them off does not split
/// pages that are already huge; it stops new ones.
pub fn transparent_huge_pages_follow_prompt(max_bytes: usize, allow_thp_set: bool) -> bool {
    !allow_thp_set && small_plan(max_bytes) && max_bytes >= THP_OFF_FROM_START_MAX_BYTES
}

/// The share of the ceiling in use at which a ceiling of `max_bytes`
/// starts prompt return (see [`PROMPT_IN_USE_ENV`]; `0`: never by the
/// memory in use).
pub fn prompt_in_use_percent(max_bytes: usize) -> usize {
    static SET: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    let set = *SET.get_or_init(|| {
        std::env::var(PROMPT_IN_USE_ENV)
            .ok()
            .and_then(|value| value.trim().parse::<usize>().ok())
            .map(|value| value.min(100))
    });
    prompt_in_use_percent_with(set, max_bytes)
}

fn prompt_in_use_percent_with(set: Option<usize>, max_bytes: usize) -> usize {
    set.unwrap_or(if small_plan(max_bytes) {
        DEFAULT_PROMPT_IN_USE_PERCENT
    } else {
        0
    })
}

fn duration_ms_env(name: &str, default: Duration) -> Duration {
    match std::env::var(name) {
        Ok(v) => v
            .trim()
            .parse::<u64>()
            .map(Duration::from_millis)
            .unwrap_or(default),
        Err(_) => default,
    }
}

/// The idle purge delay for a ceiling of `max_bytes`: the variable when
/// set, else [`DEFAULT_PURGE_IDLE`] on a small plan and off above it.
fn purge_idle(max_bytes: usize) -> Duration {
    static IDLE: std::sync::OnceLock<Option<Duration>> = std::sync::OnceLock::new();
    let set = *IDLE.get_or_init(|| {
        std::env::var(PURGE_IDLE_ENV)
            .is_ok()
            .then(|| duration_ms_env(PURGE_IDLE_ENV, DEFAULT_PURGE_IDLE))
    });
    purge_idle_with(set, max_bytes)
}

fn purge_idle_with(set: Option<Duration>, max_bytes: usize) -> Duration {
    set.unwrap_or(if small_plan(max_bytes) {
        DEFAULT_PURGE_IDLE
    } else {
        Duration::ZERO
    })
}

fn purge_retained_percent() -> usize {
    static PCT: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *PCT.get_or_init(|| {
        std::env::var(PURGE_RETAINED_ENV)
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(DEFAULT_PURGE_RETAINED_PERCENT)
    })
}

/// The process ceiling the server runs with (zero: none), for code that
/// sizes things from it without a governor at hand.
static PROCESS_CEILING: AtomicUsize = AtomicUsize::new(0);

/// Record the process ceiling (`run_with_memory_limits`).
pub fn set_process_ceiling(max_bytes: usize) {
    PROCESS_CEILING.store(max_bytes, Ordering::Relaxed);
}

/// The process ceiling recorded by [`set_process_ceiling`].
pub fn process_ceiling() -> usize {
    PROCESS_CEILING.load(Ordering::Relaxed)
}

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
        // Half the ceiling on every plan.
        return Ok(percent(
            memory_max_bytes,
            auto_query_memory_percent(memory_max_bytes),
        ));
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
    /// What the guard compared with the ceiling: the memory in use
    /// ([`PressureBasis::InUse`]) or the resident set (the other two).
    pub resident_bytes: usize,
    pub requested_headroom_bytes: usize,
    pub max_bytes: usize,
    /// 3.8: the resident set at the same sample.
    pub rss_bytes: usize,
    /// 3.8: which limit refused.
    pub basis: PressureBasis,
}

/// 3.8: which measure reached its limit (`details.basis` of a
/// `memory_pressure` refusal, `basis` label of the guard metrics).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PressureBasis {
    /// The memory in use reached the ceiling.
    InUse,
    /// The resident set reached the ceiling (`NAMIDB_MEMORY_GUARD_BASIS=rss`,
    /// or no counting allocator in this process).
    Rss,
    /// The memory in use was under the ceiling but the resident set reached
    /// [`BACKSTOP_PERCENT`] of it after the allocator gave its free pages back.
    RssBackstop,
}

impl PressureBasis {
    pub fn as_str(self) -> &'static str {
        match self {
            PressureBasis::InUse => "in_use",
            PressureBasis::Rss => "rss",
            PressureBasis::RssBackstop => "rss_backstop",
        }
    }

    fn index(self) -> usize {
        match self {
            PressureBasis::InUse => 0,
            PressureBasis::Rss => 1,
            PressureBasis::RssBackstop => 2,
        }
    }

    const ALL: [PressureBasis; 3] = [
        PressureBasis::InUse,
        PressureBasis::Rss,
        PressureBasis::RssBackstop,
    ];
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
    /// 3.8: how the memory in use is sampled; `None` guards on the
    /// resident set (`NAMIDB_MEMORY_GUARD_BASIS=rss`, no counting
    /// allocator, or a test's resident sampler).
    in_use_sampler: Option<fn() -> Option<usize>>,
    /// 3.8: the last value compared with the ceiling (the memory in use,
    /// or the resident set without an in-use sampler).
    guard_bytes: AtomicUsize,
    /// 3.8: running statements' budgets, to stop only the largest one at
    /// the ceiling. Dead entries are pruned as it grows.
    holders: Mutex<Vec<std::sync::Weak<namidb_query::QueryMemoryBudget>>>,
    holders_prune_at: AtomicUsize,
    /// 3.8: when a running statement's probe first saw the process over
    /// its limit in the current episode (milliseconds since `created_at`
    /// plus one; zero: not over).
    over_since_millis: AtomicU64,
    /// 3.8: admission refusals and running stops by [`PressureBasis`].
    refusals_by_basis: [AtomicU64; 3],
    stops_by_basis: [AtomicU64; 3],
    /// 3.8: the memory statements being planned may take at once, in
    /// [`PLANNING_UNIT_BYTES`] permits ([`Self::admit_planning`]).
    planning_gate: Arc<tokio::sync::Semaphore>,
    /// 3.8: what `planning_gate` holds in all, in bytes.
    planning_capacity: usize,
    /// 3.8: planning bytes admitted and not yet released.
    planning_reserved: Arc<AtomicUsize>,
    /// 3.8: statements refused by the planning admission (busy, too large).
    planning_refusals: [AtomicU64; 2],
    /// 3.8: one statement at a time is admitted over the ceiling while no
    /// statement is running ([`Self::reserve_query_headroom_until`]).
    idle_grant: Arc<tokio::sync::Semaphore>,
    idle_grants: AtomicU64,
    /// 3.8: body bytes that arrived ahead of the idle grant and are held
    /// until their request takes it or ends ([`IDLE_PREREAD_MAX_BYTES`]).
    idle_preread_bytes: AtomicUsize,
    /// Whether a running statement probes the process ceiling (always,
    /// outside tests of admission alone; [`Self::without_running_probe`]).
    running_probe: bool,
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
    /// 3.8: held when this request was admitted over the ceiling because
    /// nothing was running ([`MemoryGovernor::reserve_query_headroom_until`]).
    idle_grant: Option<tokio::sync::OwnedSemaphorePermit>,
    /// 3.8: set instead of `idle_grant` by
    /// [`MemoryGovernor::reserve_query_headroom_before_body`]: the request
    /// may read its body and then ask for the grant.
    idle_preread: Option<IdlePreread>,
}

impl MemoryHeadroomReservation {
    /// 3.8: whether this request was admitted over the ceiling while the
    /// process was idle: its later memory checks let it through
    /// ([`crate::RequestAdmission::holds_idle_grant`]).
    pub fn holds_idle_grant(&self) -> bool {
        self.idle_grant.is_some()
    }

    /// 3.8: the body allowance of a request that is to read its body before
    /// it asks for the idle grant (it holds no grant and no headroom).
    pub fn take_idle_preread(&mut self) -> Option<IdlePreread> {
        self.idle_preread.take()
    }

    fn unreserved(governor: &Arc<MemoryGovernor>) -> Self {
        Self {
            governor: Arc::clone(governor),
            bytes: 0,
            idle_grant: None,
            idle_preread: None,
        }
    }
}

/// 3.8: the read-ahead of a request that reads its body before it takes
/// the idle grant. The bytes it has read ([`Self::try_charge`]) count
/// against [`IDLE_PREREAD_MAX_BYTES`] until it is dropped; bytes that have
/// not arrived count for nothing.
#[derive(Debug)]
pub struct IdlePreread {
    governor: Arc<MemoryGovernor>,
    /// The most body bytes this request may read ahead of the grant.
    max_bytes: usize,
    /// What it has read so far (counted in the governor).
    charged: usize,
}

impl IdlePreread {
    /// The most body bytes this request may read before it asks for the
    /// idle grant; a longer body is refused for memory
    /// ([`MemoryGovernor::refuse_unread_body`]).
    pub fn max_bytes(&self) -> usize {
        self.max_bytes
    }

    /// Count `more` arrived body bytes against the read-ahead of all
    /// requests; `false` (nothing counted) while that has no room for them.
    pub fn try_charge(&mut self, more: usize) -> bool {
        let shared = &self.governor.idle_preread_bytes;
        let mut current = shared.load(Ordering::Acquire);
        loop {
            let Some(next) = current.checked_add(more) else {
                return false;
            };
            if next > IDLE_PREREAD_MAX_BYTES {
                return false;
            }
            match shared.compare_exchange_weak(current, next, Ordering::AcqRel, Ordering::Acquire) {
                Ok(_) => {
                    self.charged += more;
                    return true;
                }
                Err(seen) => current = seen,
            }
        }
    }
}

impl Drop for IdlePreread {
    fn drop(&mut self) {
        self.governor
            .idle_preread_bytes
            .fetch_sub(self.charged, Ordering::AcqRel);
    }
}

/// 3.8: what an admission over the ceiling may do with the idle grant.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum IdleGrantUse {
    /// Checked once (no deadline): never.
    Never,
    /// Take it now.
    Take,
    /// An HTTP request whose body has not been read: read it first (up to
    /// the given bytes, or [`IDLE_PREREAD_UNSIZED_BYTES`] when that is more
    /// than the whole read-ahead allowance), counting what arrives, then
    /// take the grant (never the grant before the body).
    AfterBody(usize),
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
            reclaim_bytes: percent(max_bytes, reclaim_percent_for(max_bytes)),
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
            in_use_sampler: default_in_use_sampler(),
            guard_bytes: AtomicUsize::new(0),
            holders: Mutex::new(Vec::new()),
            holders_prune_at: AtomicUsize::new(HOLDERS_PRUNE_MIN),
            over_since_millis: AtomicU64::new(0),
            refusals_by_basis: Default::default(),
            stops_by_basis: Default::default(),
            planning_gate: Arc::new(tokio::sync::Semaphore::new(0)),
            planning_capacity: 0,
            planning_reserved: Arc::new(AtomicUsize::new(0)),
            planning_refusals: Default::default(),
            idle_grant: Arc::new(tokio::sync::Semaphore::new(1)),
            idle_grants: AtomicU64::new(0),
            idle_preread_bytes: AtomicUsize::new(0),
            running_probe: true,
        }
        .with_query_memory_max_bytes(percent(max_bytes, auto_query_memory_percent(max_bytes)))
    }

    /// 3.8: guard on `basis` (builder style). `InUse` needs the counting
    /// allocator; without it the governor keeps guarding on the resident
    /// set.
    pub fn with_guard_basis(mut self, basis: GuardBasis) -> Self {
        self.in_use_sampler = match basis {
            GuardBasis::InUse => {
                in_use_available().then_some(sample_in_use_bytes as fn() -> Option<usize>)
            }
            GuardBasis::Rss => None,
        };
        self
    }

    /// 3.8: sample the resident set with `rss` and the memory in use with
    /// `in_use` (tests: the `in_use` basis with fixed values).
    #[doc(hidden)]
    pub fn with_samplers(
        mut self,
        rss: fn() -> Option<usize>,
        in_use: fn() -> Option<usize>,
    ) -> Self {
        self.resident_sampler = rss;
        self.in_use_sampler = Some(in_use);
        self.sample_reuse = Duration::ZERO;
        self
    }

    /// 3.8: what this governor compares with its ceiling.
    pub fn basis(&self) -> GuardBasis {
        if self.in_use_sampler.is_some() {
            GuardBasis::InUse
        } else {
            GuardBasis::Rss
        }
    }

    /// 3.8: the resident set at which the `in_use` guard refuses whatever
    /// the memory in use (the ceiling itself on the `rss` basis).
    fn backstop_bytes(&self) -> usize {
        if self.in_use_sampler.is_some() {
            percent(self.max_bytes, BACKSTOP_PERCENT)
        } else {
            self.max_bytes
        }
    }

    /// 3.8: sample the resident set and, on the `in_use` basis, the
    /// memory in use (capped at the resident set: memory allocated but never
    /// touched is not resident). Stores both and returns the value the guard
    /// compares with the ceiling.
    fn sample_guard(&self) -> Option<usize> {
        let rss = (self.resident_sampler)()?;
        self.resident_bytes.store(rss, Ordering::Relaxed);
        let guard = match self.in_use_sampler {
            Some(in_use) => in_use().map_or(rss, |bytes| bytes.min(rss)),
            None => rss,
        };
        self.guard_bytes.store(guard, Ordering::Relaxed);
        Some(guard)
    }

    /// 3.8: whether `guard` (with `headroom` more requested) is over a
    /// limit: the ceiling for the guard value, or the backstop for the
    /// resident set of the same sample.
    fn guard_pressure(&self, guard: usize, headroom: usize) -> Option<MemoryPressure> {
        if self.max_bytes == 0 {
            return None;
        }
        let rss = self.resident_bytes.load(Ordering::Relaxed);
        if guard.saturating_add(headroom) >= self.max_bytes {
            return Some(MemoryPressure {
                resident_bytes: guard,
                requested_headroom_bytes: headroom,
                max_bytes: self.max_bytes,
                rss_bytes: rss.max(guard),
                basis: self.ceiling_basis(),
            });
        }
        if self.in_use_sampler.is_some() && rss.saturating_add(headroom) >= self.backstop_bytes() {
            return Some(MemoryPressure {
                resident_bytes: rss,
                requested_headroom_bytes: headroom,
                max_bytes: self.max_bytes,
                rss_bytes: rss,
                basis: PressureBasis::RssBackstop,
            });
        }
        None
    }

    /// 3.8: [`Self::guard_pressure`] for an admission check after the
    /// first one: a request that holds the idle grant passes.
    fn admission_pressure(&self, guard: usize, headroom: usize) -> Option<MemoryPressure> {
        if idle_grant_in_scope() {
            return None;
        }
        self.guard_pressure(guard, headroom)
    }

    /// 3.8: whether the guard would refuse a statement now and something is
    /// running whose end can give memory back. With nothing running the
    /// guard reclaims (the watchdog, every tick) and then admits one
    /// statement at a time, so the readiness probe does not report the
    /// engine unavailable for memory then.
    pub fn refusing_for_memory(&self) -> bool {
        self.over_limit() && !(self.idle_now() && self.idle_admission_enabled())
    }

    /// 3.8: whether the idle grant exists at all. It needs the per-query
    /// budget: a statement admitted over the ceiling must still be stopped
    /// by the running-statement probe, which rides on that budget. With
    /// `NAMIDB_QUERY_MEMORY_MAX_BYTES=0` nothing could stop it, so an engine
    /// over its ceiling refuses as 3.7.0 did.
    fn idle_admission_enabled(&self) -> bool {
        self.query_memory_max_bytes > 0
    }

    /// 3.8: the basis a refusal at the ceiling itself reports.
    fn ceiling_basis(&self) -> PressureBasis {
        if self.in_use_sampler.is_some() {
            PressureBasis::InUse
        } else {
            PressureBasis::Rss
        }
    }

    /// 3.8: whether no statement is running (the idle-thread sweep only
    /// runs then). Unknown without the query registry.
    fn idle_now(&self) -> bool {
        self.query_registry
            .get()
            .is_some_and(|registry| registry.running_count() == 0)
    }

    /// 3.8: the memory in use at the last sample (the resident set on
    /// the `rss` basis).
    pub fn guard_bytes(&self) -> usize {
        self.guard_bytes.load(Ordering::Relaxed)
    }

    /// 3.8: admission refusals of this governor by basis.
    pub fn refusals_by_basis(&self) -> [(PressureBasis, u64); 3] {
        PressureBasis::ALL.map(|basis| {
            (
                basis,
                self.refusals_by_basis[basis.index()].load(Ordering::Relaxed),
            )
        })
    }

    /// 3.8: running statements stopped by this governor, by basis.
    pub fn stops_by_basis(&self) -> [(PressureBasis, u64); 3] {
        PressureBasis::ALL.map(|basis| {
            (
                basis,
                self.stops_by_basis[basis.index()].load(Ordering::Relaxed),
            )
        })
    }

    /// The cache-reclaim threshold in bytes.
    pub fn reclaim_bytes(&self) -> usize {
        self.reclaim_bytes
    }

    fn millis_since_created(&self) -> u64 {
        u64::try_from(self.created_at.elapsed().as_millis())
            .unwrap_or(u64::MAX)
            .saturating_add(1)
    }

    /// 3.8: remember a running statement's budget (see `holders`).
    fn register_holder(&self, budget: &Arc<namidb_query::QueryMemoryBudget>) {
        let mut holders = self
            .holders
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if holders.len() >= self.holders_prune_at.load(Ordering::Relaxed) {
            holders.retain(|holder| holder.strong_count() > 0);
            self.holders_prune_at.store(
                holders.len().saturating_mul(2).max(HOLDERS_PRUNE_MIN),
                Ordering::Relaxed,
            );
        }
        holders.push(Arc::downgrade(budget));
    }

    /// 3.8: whether the statement owning `me` should be the one stopped:
    /// no other running statement holds more working memory, or the process
    /// has been over its limit for [`VICTIM_GRACE`] (the largest one may not
    /// be probing).
    fn is_victim(
        &self,
        me: &std::sync::OnceLock<std::sync::Weak<namidb_query::QueryMemoryBudget>>,
    ) -> bool {
        let over_since = self.over_since_millis.load(Ordering::Relaxed);
        if over_since != 0
            && self.millis_since_created().saturating_sub(over_since)
                >= VICTIM_GRACE.as_millis() as u64
        {
            return true;
        }
        let Some(me) = me.get().and_then(std::sync::Weak::upgrade) else {
            return true;
        };
        // 3.8: `used_bytes` is only the rows and operator state; the
        // node values a statement holds are charged on top of it. The
        // largest holder is judged by everything charged.
        let mine = me.charged_bytes();
        let holders = self
            .holders
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        !holders.iter().any(|holder| {
            holder
                .upgrade()
                .is_some_and(|other| !Arc::ptr_eq(&other, &me) && other.charged_bytes() > mine)
        })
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
        self.planning_capacity = planning_capacity_for(self.max_bytes, pool_bytes);
        self.planning_gate = Arc::new(tokio::sync::Semaphore::new(planning_units(
            self.planning_capacity,
        )));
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
        // 3.8: one fixed value is the resident set: guard on it.
        self.in_use_sampler = None;
        // A test's sampler answers what the test needs at each step.
        self.sample_reuse = Duration::ZERO;
        self
    }

    /// Tests of admission alone (builder style): a running statement does
    /// not probe the process ceiling, so a test sampler that keeps the
    /// process over it decides admission only, not how long the admitted
    /// statement may run before a probe stops it.
    #[doc(hidden)]
    pub fn without_running_probe(mut self) -> Self {
        self.running_probe = false;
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
    /// than an eighth of the pool; on a 3.8 small plan never more than a
    /// sixteenth of it nor 64 MiB) must be unreserved. Admitting into a full
    /// pool only moves the refusal from the queue, where it can wait, into
    /// the running statement, where it is an error.
    pub fn query_pool_has_room(&self) -> bool {
        let Some(pool) = &self.query_memory_pool else {
            return true;
        };
        let floor = pool_admission_floor(
            self.query_memory_max_bytes,
            pool.capacity_bytes(),
            small_plan(self.max_bytes),
        );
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
            let pressure = self.admission_pressure(resident, 0);
            if pressure.is_none() && (!wait_for_pool || self.query_pool_has_room()) {
                return Ok(());
            }
            let now = tokio::time::Instant::now();
            if now >= deadline {
                let pressure = pressure.unwrap_or(MemoryPressure {
                    resident_bytes: resident,
                    requested_headroom_bytes: 0,
                    max_bytes: self.max_bytes,
                    rss_bytes: self.resident_bytes.load(Ordering::Relaxed),
                    basis: self.ceiling_basis(),
                });
                self.note_rejection(&pressure);
                return Err(pressure);
            }
            queued.get_or_insert_with(namidb_storage::load::QueuedRead::enter);
            tokio::time::sleep_until(deadline.min(now + ADMISSION_POLL)).await;
        }
    }

    /// The non-blocking check a read repeats once it waited for its
    /// slot, after [`Self::await_query_headroom`] passed before that wait:
    /// the guard below the ceiling (on the admission sample, reused when
    /// recent) and, with an admission wait, room in the query pool. Starts
    /// no reclaim and counts no refusal: the caller gives its slot back and
    /// waits again, and the final refusal is counted by
    /// [`Self::refuse_after_recheck`].
    pub(crate) fn headroom_after_slot_wait(&self) -> Result<(), MemoryPressure> {
        if self.max_bytes == 0 && self.query_memory_pool.is_none() {
            return Ok(());
        }
        let resident = self.observe_admission_resident().unwrap_or(0);
        if let Some(pressure) = self.admission_pressure(resident, 0) {
            return Err(pressure);
        }
        if !self.admission_wait.is_zero() && !self.query_pool_has_room() {
            return Err(MemoryPressure {
                resident_bytes: resident,
                requested_headroom_bytes: 0,
                max_bytes: self.max_bytes,
                rss_bytes: self.resident_bytes.load(Ordering::Relaxed),
                basis: self.ceiling_basis(),
            });
        }
        Ok(())
    }

    /// Count `pressure` as a refusal (the read's window ended after a
    /// failed [`Self::headroom_after_slot_wait`]).
    pub(crate) fn refuse_after_recheck(&self, pressure: MemoryPressure) -> MemoryPressure {
        self.note_rejection(&pressure);
        pressure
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
        // 3.8: the probe knows its own budget, so that at the ceiling
        // only the statement holding the most working memory is stopped.
        let me: Arc<std::sync::OnceLock<std::sync::Weak<namidb_query::QueryMemoryBudget>>> =
            Arc::default();
        if self.max_bytes > 0 {
            let governor = Arc::clone(self);
            let probe_me = Arc::clone(&me);
            if self.running_probe {
                budget =
                    budget.with_probe(Arc::new(move || governor.probe_running_query(&probe_me)));
            }
            if fork_pressure_gate() {
                let governor = Arc::clone(self);
                budget = budget
                    .with_fork_room(Arc::new(move |uncharged| governor.fork_has_room(uncharged)));
            }
        }
        let budget = Arc::new(budget);
        if self.max_bytes > 0 {
            let _ = me.set(Arc::downgrade(&budget));
            self.register_holder(&budget);
        }
        Some(budget)
    }

    /// Whether a concurrent-write fork may start: the process stays below
    /// the reclaim threshold ([`RECLAIM_PERCENT`] of the ceiling) with
    /// `uncharged` more bytes: what the forks already running and this one
    /// may still take that resident memory does not show yet (the fork
    /// ledger's reservations). Otherwise the statement runs on the writer,
    /// queued behind it, where the writer's own index answers it.
    fn fork_has_room(&self, uncharged: usize) -> bool {
        // 3.8: the guard value (memory in use on the default basis).
        let Some(resident) = self.sample_guard() else {
            return true;
        };
        resident.saturating_add(uncharged) < self.reclaim_bytes
    }

    /// Memory probe for a running query: `Some((bytes, max))` when this
    /// query is to stop because the process is at its limit.
    ///
    /// 3.8: the limit is the memory in use reaching the ceiling, or the
    /// resident set reaching the backstop. A resident set over the ceiling
    /// with the memory in use under it first makes every thread give its
    /// free pages back ([`global_purge`], at most once a second process
    /// wide) and is sampled again. Of the statements running at that point
    /// only the one holding the most working memory stops (`me` is the
    /// probing statement's budget); after [`VICTIM_GRACE`] over the limit
    /// any probing statement stops.
    fn probe_running_query(
        &self,
        me: &std::sync::OnceLock<std::sync::Weak<namidb_query::QueryMemoryBudget>>,
    ) -> Option<(usize, usize)> {
        let mut guard = self.sample_guard()?;
        let rss = self.resident_bytes.load(Ordering::Relaxed);
        if self.in_use_sampler.is_some()
            && guard < self.max_bytes
            && rss >= self.max_bytes
            && purge_due(true)
        {
            global_purge(PurgeTrigger::Probe, false);
            guard = self.sample_guard()?;
        }
        let Some(pressure) = self.guard_pressure(guard, 0) else {
            self.over_since_millis.store(0, Ordering::Relaxed);
            return None;
        };
        let _ = self.over_since_millis.compare_exchange(
            0,
            self.millis_since_created(),
            Ordering::Relaxed,
            Ordering::Relaxed,
        );
        if !self.is_victim(me) {
            return None;
        }
        self.query_memory_process_stops
            .fetch_add(1, Ordering::Relaxed);
        self.stops_by_basis[pressure.basis.index()].fetch_add(1, Ordering::Relaxed);
        if self.should_log_rejection() {
            tracing::warn!(
                guard_bytes = pressure.resident_bytes,
                resident_bytes = pressure.rss_bytes,
                basis = pressure.basis.as_str(),
                max_bytes = self.max_bytes,
                in_flight = %self.pressure_holders(),
                "memory pressure: stopping the running query holding the most working \
                 memory at the process memory ceiling"
            );
        }
        Some((pressure.resident_bytes, self.max_bytes))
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
            let Some(pressure) = self.admission_pressure(resident, 0) else {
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

    /// 3.8: the idle grant, when no statement is running (none registered,
    /// none being planned) and no other request holds it.
    fn try_idle_grant(&self) -> Option<tokio::sync::OwnedSemaphorePermit> {
        if !self.idle_grant_open() {
            return None;
        }
        let grant = Arc::clone(&self.idle_grant).try_acquire_owned().ok()?;
        // Checked again with the grant held: a statement that registered
        // in between keeps the process busy.
        if !self.idle_now() {
            return None;
        }
        self.idle_grants.fetch_add(1, Ordering::Relaxed);
        if self.should_log_rejection() {
            tracing::warn!(
                guard_bytes = self.guard_bytes.load(Ordering::Relaxed),
                resident_bytes = self.resident_bytes.load(Ordering::Relaxed),
                max_bytes = self.max_bytes,
                "memory pressure with no statement running after a reclaim: admitting one \
                 statement at a time"
            );
        }
        Some(grant)
    }

    /// 3.8: whether a request would get the idle grant now: enabled, no
    /// statement running or being planned.
    fn idle_grant_open(&self) -> bool {
        self.idle_admission_enabled()
            && self.idle_now()
            && self.planning_reserved.load(Ordering::Acquire) == 0
    }

    /// 3.8: a read-ahead of at most `max_bytes` when the idle grant is
    /// free now. Nothing is counted until body bytes arrive
    /// ([`IdlePreread::try_charge`]), so a request whose client is slow to
    /// send its body holds nothing back.
    fn try_idle_preread(self: &Arc<Self>, max_bytes: usize) -> Option<IdlePreread> {
        if !self.idle_grant_open() || self.idle_grant.available_permits() == 0 {
            return None;
        }
        Some(IdlePreread {
            governor: Arc::clone(self),
            max_bytes,
            charged: 0,
        })
    }

    /// 3.8: body bytes held by requests reading ahead of the idle grant
    /// ([`IDLE_PREREAD_MAX_BYTES`]).
    #[doc(hidden)]
    pub fn idle_preread_bytes(&self) -> usize {
        self.idle_preread_bytes.load(Ordering::Acquire)
    }

    /// 3.8: the refusal of a request that holds the idle grant but would
    /// open a namespace that is not open (recovering a cold writer over the
    /// ceiling only adds memory); counted as a refused admission.
    /// 3.8: the refusal of a request that read its body ahead of the idle
    /// grant and found it longer than its read-ahead allowance
    /// ([`IdlePreread::max_bytes`]), or whose body did not arrive by its
    /// admission deadline; counted as a refused admission.
    pub(crate) fn refuse_unread_body(&self, body_bytes: usize) -> MemoryPressure {
        let pressure = MemoryPressure {
            resident_bytes: self.guard_bytes.load(Ordering::Relaxed),
            requested_headroom_bytes: body_bytes,
            max_bytes: self.max_bytes,
            rss_bytes: self.resident_bytes.load(Ordering::Relaxed),
            basis: self.ceiling_basis(),
        };
        self.note_rejection(&pressure);
        pressure
    }

    pub(crate) fn refuse_cold_open(&self) -> MemoryPressure {
        let pressure = MemoryPressure {
            resident_bytes: self.guard_bytes.load(Ordering::Relaxed),
            requested_headroom_bytes: 0,
            max_bytes: self.max_bytes,
            rss_bytes: self.resident_bytes.load(Ordering::Relaxed),
            basis: self.ceiling_basis(),
        };
        self.note_rejection(&pressure);
        pressure
    }

    /// 3.8: statements admitted over the ceiling because nothing was
    /// running (process total).
    pub fn idle_grants(&self) -> u64 {
        self.idle_grants.load(Ordering::Relaxed)
    }

    /// 3.8: what statements being planned may take at once (zero: no
    /// limit), and what they hold now.
    pub fn planning_bytes(&self) -> (usize, usize) {
        (
            self.planning_capacity,
            self.planning_reserved.load(Ordering::Relaxed),
        )
    }

    /// 3.8: planning admissions refused as `[busy, too_large]`.
    pub fn planning_refusals(&self) -> [u64; 2] {
        [
            self.planning_refusals[0].load(Ordering::Relaxed),
            self.planning_refusals[1].load(Ordering::Relaxed),
        ]
    }

    /// 3.8: admit the planning of a statement estimated to take `bytes` at
    /// its peak ([`crate::plan_cost::PlanCost::planning_bytes`]).
    ///
    /// Planning cannot be stopped half way the way execution is (its memory
    /// is not charged to the query budget as it grows), so it is admitted up
    /// front: what every statement being planned may take together is
    /// bounded ([`planning_capacity_for`]), and a planning starts only when
    /// the memory in use plus its estimate stays under the ceiling. It waits
    /// in line (first come, first served) until `deadline` at most, capped
    /// by this governor's admission wait, then is refused with a retryable
    /// 503; a statement whose planning alone is past the bound is refused at
    /// once (413). Small plans (under [`PLANNING_GATE_MIN_BYTES`]) and a
    /// governor without a ceiling are not counted.
    pub async fn admit_planning(
        self: &Arc<Self>,
        bytes: usize,
        deadline: tokio::time::Instant,
    ) -> Result<PlanningPermit, PlanningRefusal> {
        let none = PlanningPermit {
            _permit: None,
            reserved: None,
        };
        if self.max_bytes == 0 || self.planning_capacity == 0 || bytes < PLANNING_GATE_MIN_BYTES {
            return Ok(none);
        }
        if bytes > self.planning_capacity {
            self.planning_refusals[1].fetch_add(1, Ordering::Relaxed);
            return Err(PlanningRefusal::TooLarge(PlanningTooLarge {
                needed_bytes: bytes,
                capacity_bytes: self.planning_capacity,
            }));
        }
        let units = u32::try_from(planning_units(bytes)).unwrap_or(u32::MAX);
        let deadline = self.effective_deadline(Some(deadline));
        let mut pressure = None;
        loop {
            let permit = match tokio::time::timeout_at(
                deadline,
                Arc::clone(&self.planning_gate).acquire_many_owned(units),
            )
            .await
            {
                Ok(Ok(permit)) => Some(permit),
                // Never closed; a timeout ends the wait below.
                Ok(Err(_)) | Err(_) => None,
            };
            if let Some(permit) = permit {
                let guard = match self.observe_admission_resident() {
                    Some(initial) => self.reclaim_off_worker(initial).await,
                    None => 0,
                };
                pressure = self.admission_pressure(guard, bytes);
                if pressure.is_none() {
                    self.planning_reserved.fetch_add(bytes, Ordering::AcqRel);
                    return Ok(PlanningPermit {
                        _permit: Some(permit),
                        reserved: Some((Arc::clone(&self.planning_reserved), bytes)),
                    });
                }
                // The memory in use leaves no room: let the others in line
                // go first and look again shortly.
                drop(permit);
            }
            let now = tokio::time::Instant::now();
            if now >= deadline {
                self.planning_refusals[0].fetch_add(1, Ordering::Relaxed);
                if let Some(pressure) = &pressure {
                    self.note_rejection(pressure);
                }
                return Err(PlanningRefusal::Busy(PlanningBusy {
                    needed_bytes: bytes,
                    capacity_bytes: self.planning_capacity,
                    planning_bytes: self.planning_reserved.load(Ordering::Relaxed),
                    pressure,
                }));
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
        self.refusals_by_basis[pressure.basis.index()].fetch_add(1, Ordering::Relaxed);
        let streak_secs = self.note_rejection_streak();
        if !self.should_log_rejection() {
            return;
        }
        let holders = self.pressure_holders();
        let rejected_queries = self.rejected_queries.load(Ordering::Relaxed);
        if streak_secs >= SUSTAINED_PRESSURE_SECS {
            tracing::error!(
                guard_bytes = pressure.resident_bytes,
                resident_bytes = pressure.rss_bytes,
                basis = pressure.basis.as_str(),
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
                guard_bytes = pressure.resident_bytes,
                resident_bytes = pressure.rss_bytes,
                basis = pressure.basis.as_str(),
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
        // 3.8: only a request with an admission deadline (a new HTTP request,
        // an auto-commit Bolt RUN) carries the idle grant to its later checks.
        let idle = if deadline.is_some() {
            IdleGrantUse::Take
        } else {
            IdleGrantUse::Never
        };
        self.reserve_headroom(additional_bytes, deadline, idle)
            .await
    }

    /// 3.8: [`Self::reserve_query_headroom_until`] for an HTTP request whose
    /// body (`body_bytes` at most) has not been read yet. Where that would
    /// give the idle grant, it gives an [`IdlePreread`] allowance instead
    /// ([`MemoryHeadroomReservation::take_idle_preread`]): the request reads
    /// its body without holding the grant and then asks again with
    /// [`Self::reserve_query_headroom_until`]. A client slow to send its body
    /// so no longer holds every other statement off while the engine is over
    /// its ceiling with nothing running. The request never takes the grant
    /// before its body; the body bytes it holds meanwhile count against
    /// [`IDLE_PREREAD_MAX_BYTES`] as they arrive, and the caller bounds the
    /// read by `deadline`. A `body_bytes` larger than that allowance may
    /// read [`IDLE_PREREAD_UNSIZED_BYTES`].
    pub async fn reserve_query_headroom_before_body(
        self: &Arc<Self>,
        additional_bytes: usize,
        body_bytes: usize,
        deadline: tokio::time::Instant,
    ) -> Result<MemoryHeadroomReservation, MemoryPressure> {
        self.reserve_headroom(
            additional_bytes,
            Some(deadline),
            IdleGrantUse::AfterBody(body_bytes),
        )
        .await
    }

    async fn reserve_headroom(
        self: &Arc<Self>,
        additional_bytes: usize,
        deadline: Option<tokio::time::Instant>,
        idle: IdleGrantUse,
    ) -> Result<MemoryHeadroomReservation, MemoryPressure> {
        if self.max_bytes == 0 {
            return Ok(MemoryHeadroomReservation::unreserved(self));
        }
        let deadline = self.effective_deadline(deadline);
        loop {
            let Some(initial) = self.observe_admission_resident() else {
                return Ok(MemoryHeadroomReservation::unreserved(self));
            };
            let resident = self.reclaim_off_worker(initial).await;
            let now = tokio::time::Instant::now();
            // A request larger than the whole ceiling can never fit: refuse
            // it at once instead of holding it in line until the deadline.
            let hopeless = additional_bytes >= self.max_bytes;
            let last_try = hopeless || now >= deadline;
            match self.try_reserve_observed_quiet(resident, additional_bytes, false) {
                Ok(reservation) => return Ok(reservation),
                Err(pressure) => {
                    // 3.8: nothing is running, so nothing will give memory
                    // back by finishing, and the reclaim above already ran:
                    // waiting only turns the engine away for good (it
                    // refused every statement and its readiness probe for
                    // as long as it idled). Admit one request at a time.
                    if idle != IdleGrantUse::Never && !hopeless {
                        if let IdleGrantUse::AfterBody(body_bytes) = idle {
                            // A request whose body has not arrived never takes
                            // the grant. It reads its body first, counting the
                            // bytes as they arrive (so slow clients hold
                            // nothing back), within its admission deadline. A
                            // body larger than the whole read-ahead allowance
                            // (a chunked body counts at the body limit) may
                            // read a quarter of it and is refused for memory
                            // past that, as every statement over the ceiling
                            // was before idle admission.
                            let ask = if body_bytes > IDLE_PREREAD_MAX_BYTES {
                                IDLE_PREREAD_UNSIZED_BYTES
                            } else {
                                body_bytes
                            };
                            if let Some(preread) = self.try_idle_preread(ask) {
                                let mut reservation = MemoryHeadroomReservation::unreserved(self);
                                reservation.idle_preread = Some(preread);
                                return Ok(reservation);
                            }
                        } else if let Some(grant) = self.try_idle_grant() {
                            let mut reservation = MemoryHeadroomReservation::unreserved(self);
                            reservation.idle_grant = Some(grant);
                            return Ok(reservation);
                        }
                    }
                    if last_try {
                        self.note_rejection(&pressure);
                        return Err(pressure);
                    }
                    tokio::time::sleep_until(deadline.min(now + ADMISSION_POLL)).await;
                }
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
            if let Some(pressure) = self.guard_pressure(resident_bytes, projected_headroom) {
                note(&pressure);
                return Err(pressure);
            }
            let next = reserved.checked_add(additional_bytes).ok_or_else(|| {
                let pressure = MemoryPressure {
                    resident_bytes,
                    requested_headroom_bytes: usize::MAX,
                    max_bytes: self.max_bytes,
                    rss_bytes: self.resident_bytes.load(Ordering::Relaxed),
                    basis: self.ceiling_basis(),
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
                    let mut reservation = MemoryHeadroomReservation::unreserved(self);
                    reservation.bytes = additional_bytes;
                    return Ok(reservation);
                }
                Err(_) => continue,
            }
        }
    }

    /// The `rss`-basis check of a resident sample (no backstop): kept for
    /// the projection tests; governors use [`Self::guard_pressure`].
    #[cfg(test)]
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
                rss_bytes: resident_bytes,
                basis: PressureBasis::Rss,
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
        // 3.8: the guard value, reused only while the resident set is
        // also under the reclaim threshold (a resident set over it may need
        // a purge).
        let resident = self.resident_bytes.load(Ordering::Relaxed);
        let guard = self.guard_bytes.load(Ordering::Relaxed);
        (self.max_bytes == 0 || resident.max(guard) < self.reclaim_bytes).then_some(guard)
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

    /// Sample (see [`Self::sample_guard`]) and return the guard value.
    fn observe_resident(&self) -> Option<usize> {
        let resident = self.sample_guard()?;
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
    /// 3.8: the measure the reclaim decisions use. The guard value,
    /// except on the in-use basis while the resident set is at or above the
    /// backstop: what is resident then decides, as on the rss basis, so the
    /// caches are cleared instead of the process refusing every statement
    /// on a resident set a purge cannot bring down (fragmentation, memory
    /// outside the counted heap).
    fn reclaim_measure(&self, guard: usize) -> usize {
        let rss = self.resident_bytes.load(Ordering::Relaxed);
        if self.in_use_sampler.is_some() && rss >= self.backstop_bytes() {
            guard.max(rss)
        } else {
            guard
        }
    }

    fn reclaim_job_due(&self, resident: usize) -> bool {
        let resident = self.reclaim_measure(resident);
        if resident < self.reclaim_bytes {
            // 3.8: the memory in use is under the threshold but the
            // resident set is over it: what the allocator keeps can go back
            // (a purge-only pass), rate limited.
            let rss = self.resident_bytes.load(Ordering::Relaxed);
            return self.in_use_sampler.is_some()
                && rss >= self.reclaim_bytes
                && purge_due_peek(rss >= self.max_bytes);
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
            if self.guard_pressure(initial, 0).is_some()
                && self.reclaim_job_scheduled.load(Ordering::Acquire)
            {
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
        let Some(mut guard) = self.sample_guard() else {
            // Unsupported/temporarily unavailable sampling must not turn an
            // otherwise healthy server into a permanent fail-closed outage.
            return None;
        };
        self.publish_pressure(guard);

        // 3.8: the memory in use is under the reclaim threshold but the
        // resident set is over it. That gap is free memory the allocator
        // keeps (in idle threads' heaps, or committed for its purge delay):
        // make every thread hand it back instead of clearing warm caches.
        let rss = self.resident_bytes.load(Ordering::Relaxed);
        if self.in_use_sampler.is_some()
            && guard < self.reclaim_bytes
            && rss >= self.reclaim_bytes
            && purge_due(rss >= self.max_bytes)
        {
            global_purge(PurgeTrigger::Reclaim, self.idle_now());
            if let Some(after) = self.sample_guard() {
                guard = after;
                self.publish_pressure(after);
            }
        }
        // The reclaim decisions below use `resident`: the guard value, or at
        // or above the backstop the resident set (see `reclaim_measure`).
        // Callers get the guard value.
        let mut resident = self.reclaim_measure(guard);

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
            // its heap still clears caches. 3.8: the trim reaches every
            // runtime thread ([`global_purge`]), not only this one.
            let trimmed_enough = reclaim_trim_first() && self.trim_only_due() && {
                global_purge(PurgeTrigger::Reclaim, self.idle_now());
                match self.sample_guard() {
                    Some(after) => {
                        guard = after;
                        self.publish_pressure(after);
                        resident = self.reclaim_measure(after);
                        resident < self.reclaim_bytes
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
                    // Judged like every other step of this pass (3.8): a
                    // purge on every runtime thread, then the guard measure
                    // (in use, or RSS at the backstop) from the governor's
                    // own sampler, not a fresh RSS read on this thread.
                    released > 0 && {
                        global_purge(PurgeTrigger::Reclaim, self.idle_now());
                        match self.sample_guard() {
                            Some(after) => {
                                guard = after;
                                self.publish_pressure(after);
                                resident = self.reclaim_measure(after);
                                resident < self.reclaim_bytes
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
                // 3.8: the parses and plans kept for reuse are rebuilt on
                // use too.
                crate::statement_cache::clear_all();
                global_purge(PurgeTrigger::Reclaim, self.idle_now());
                RECLAIM_CLEARED.fetch_add(1, Ordering::Relaxed);
                if let Some(after) = self.sample_guard() {
                    guard = after;
                    self.publish_pressure(after);
                    resident = self.reclaim_measure(after);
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

        Some(guard)
    }

    /// Tell storage's maintenance memory gate what the last sample showed.
    fn publish_pressure(&self, resident: usize) {
        use namidb_storage::background::{set_memory_pressure, MemoryPressure};
        // 3.8: `resident` is the guard value. The allocator's
        // prompt-return mode follows the resident set (what it returns is
        // resident, not in use), and the backstop counts as the ceiling.
        let (rss, in_use) = if self.in_use_sampler.is_some() {
            (self.resident_bytes.load(Ordering::Relaxed), Some(resident))
        } else {
            (resident, None)
        };
        note_allocator_pressure(self.max_bytes, rss, in_use);
        if !self.publishes_pressure.load(Ordering::Relaxed) {
            return;
        }
        set_memory_pressure(if self.max_bytes == 0 {
            MemoryPressure::Normal
        } else if resident >= self.max_bytes || rss >= self.backstop_bytes() {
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
            let mut idle = IdlePurge::default();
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
                        // 3.8: give retained allocator memory back once
                        // the process is idle, or when it grows large.
                        if let Some(trigger) = self.background_purge_due(&mut idle, Instant::now()) {
                            let sweep = sweep_for(trigger, allocator_pressure_mode());
                            let running = self.running_statements();
                            let _ = tokio::task::spawn_blocking(move || {
                                global_purge(trigger, sweep == Sweep::Idle);
                                if sweep == Sweep::Busy {
                                    sweep_idle_runtime_threads_while_busy(running);
                                }
                            })
                            .await;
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

    /// Statements running now (the registry's count, or admitted reads).
    fn running_statements(&self) -> usize {
        match self.query_registry.get() {
            Some(registry) => registry.running_count(),
            None => namidb_storage::load::admitted_reads(),
        }
    }

    /// 3.8: whether the watchdog should purge now (see
    /// [`PURGE_IDLE_ENV`] and [`PURGE_RETAINED_ENV`]), from the last sample.
    /// Only on the `in_use` basis, where the retained part is known.
    fn background_purge_due(&self, idle: &mut IdlePurge, now: Instant) -> Option<PurgeTrigger> {
        if self.in_use_sampler.is_none() || self.max_bytes == 0 {
            return None;
        }
        let rss = self.resident_bytes.load(Ordering::Relaxed);
        let retained = rss.saturating_sub(self.guard_bytes.load(Ordering::Relaxed));
        let (running, started) = match self.query_registry.get() {
            Some(registry) => (registry.running_count(), Some(registry.started_total())),
            None => (namidb_storage::load::admitted_reads(), None),
        };
        // A statement that started and finished between two ticks is
        // activity too: short reads almost never run at a tick, and an idle
        // period that spans them purged under steady traffic.
        let running = running + usize::from(idle.started_since_last_tick(started));
        idle.next(
            now,
            running,
            retained,
            self.max_bytes,
            purge_idle(self.max_bytes),
            busy_retained_percent(allocator_pressure_mode(), purge_retained_percent()),
        )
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
        // 3.8: refreshes the in-use gauge too; answers the resident set.
        self.sample_guard()?;
        Some(self.resident_bytes.load(Ordering::Relaxed))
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
                rss_bytes: resident,
                basis: PressureBasis::Rss,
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

/// 3.8: the planning admission counts memory in units of this many bytes.
pub const PLANNING_UNIT_BYTES: usize = 1024 * 1024;

/// 3.8: statements whose planning is estimated below this are not counted
/// by the planning admission (a short read plans in kilobytes).
pub const PLANNING_GATE_MIN_BYTES: usize = PLANNING_UNIT_BYTES;

/// 3.8: the most of the memory ceiling that statements being planned may
/// take at once.
pub const PLANNING_MAX_PERCENT: usize = 80;

fn planning_units(bytes: usize) -> usize {
    bytes.div_ceil(PLANNING_UNIT_BYTES)
}

/// 3.8: what statements being planned may take at once under a memory
/// ceiling of `max_bytes` whose query pool is `pool_bytes`: the pool, or the
/// planner's own floor ([`namidb_query::PLAN_MEMORY_FLOOR_BYTES`], which
/// lets 20,480 relationship steps plan whatever the query budget) when that is
/// larger, but never more than [`PLANNING_MAX_PERCENT`] of the ceiling. Zero
/// (no limit) without a ceiling.
///
/// Before, every statement could take the floor (320 MiB) on its own, so on
/// an engine with a 410 MiB ceiling in a 512 MiB container two concurrent
/// 1,300-step patterns got the process killed by the kernel.
fn planning_capacity_for(max_bytes: usize, pool_bytes: usize) -> usize {
    if max_bytes == 0 {
        return 0;
    }
    let floor = usize::try_from(namidb_query::PLAN_MEMORY_FLOOR_BYTES).unwrap_or(usize::MAX);
    pool_bytes
        .max(floor)
        .min(percent(max_bytes, PLANNING_MAX_PERCENT))
}

/// 3.8: a statement's planning admission ([`MemoryGovernor::admit_planning`]),
/// held while it is planned.
#[derive(Debug)]
pub struct PlanningPermit {
    _permit: Option<tokio::sync::OwnedSemaphorePermit>,
    reserved: Option<(Arc<AtomicUsize>, usize)>,
}

impl Drop for PlanningPermit {
    fn drop(&mut self) {
        if let Some((reserved, bytes)) = self.reserved.take() {
            reserved.fetch_sub(bytes, Ordering::AcqRel);
        }
    }
}

/// 3.8: why the planning admission refused a statement.
#[derive(Debug)]
pub enum PlanningRefusal {
    /// Its planning alone needs more than statements being planned may take
    /// at once on this engine: deterministic, a 413.
    TooLarge(PlanningTooLarge),
    /// Other statements being planned (or the memory in use) leave no room
    /// for it within its admission window: retryable, a 503.
    Busy(PlanningBusy),
}

/// 3.8: [`PlanningRefusal::TooLarge`].
#[derive(Debug, Clone, Copy)]
pub struct PlanningTooLarge {
    pub needed_bytes: usize,
    pub capacity_bytes: usize,
}

impl PlanningTooLarge {
    /// The planner's own refusal of a plan over its memory bound (the
    /// documented 413 `query_memory_limit`), with this engine's numbers.
    pub fn into_lower_error(
        self,
        span: namidb_query::parser::SourceSpan,
    ) -> namidb_query::LowerError {
        namidb_query::LowerError {
            kind: namidb_query::LowerErrorKind::PlanMemoryLimit,
            message: format!(
                "planning this statement needs about {} bytes, more than the {} bytes \
                 statements may take for planning on this engine ({}% of \
                 NAMIDB_MEMORY_MAX_BYTES at most): its patterns have about {} relationship \
                 steps (about {} bytes each); split it into several statements or give \
                 the engine more memory",
                self.needed_bytes,
                self.capacity_bytes,
                PLANNING_MAX_PERCENT,
                self.needed_bytes as u64 / namidb_query::PLAN_BYTES_PER_STEP,
                namidb_query::PLAN_BYTES_PER_STEP
            ),
            span,
        }
    }
}

/// 3.8: [`PlanningRefusal::Busy`].
#[derive(Debug, Clone, Copy)]
pub struct PlanningBusy {
    pub needed_bytes: usize,
    pub capacity_bytes: usize,
    pub planning_bytes: usize,
    /// The guard's verdict when it was what refused.
    pub pressure: Option<MemoryPressure>,
}

impl PlanningBusy {
    /// The retryable `memory_pressure` refusal (`details.reason`
    /// `planning`), with a `Retry-After`.
    pub(crate) fn refusal(&self) -> crate::refusal::Refusal {
        let why = match self.pressure {
            Some(p) => format!(
                "memory in use {} bytes (resident {}) plus the {} bytes its planning needs \
                 would reach the configured maximum {} bytes",
                p.resident_bytes, p.rss_bytes, self.needed_bytes, p.max_bytes
            ),
            None => format!(
                "statements being planned hold {} of the {} bytes planning may take at once \
                 and this one needs about {} more",
                self.planning_bytes, self.capacity_bytes, self.needed_bytes
            ),
        };
        crate::refusal::Refusal::new(
            "memory_pressure",
            format!(
                "process memory pressure: {why}; no room freed up within the admission \
                 window, retry"
            ),
        )
        .detail("reason", "planning")
        .detail("planning_needed_bytes", self.needed_bytes as u64)
        .detail("planning_held_bytes", self.planning_bytes as u64)
        .detail("planning_capacity_bytes", self.capacity_bytes as u64)
        .retry_after(crate::refusal::memory_retry_after())
    }
}

/// 3.8: whether the current task serves a request that holds the idle grant.
fn idle_grant_in_scope() -> bool {
    crate::RequestAdmission::current_holds_idle_grant()
}

/// Unreserved pool bytes a statement needs to be admitted: an eighth of
/// one query's budget, at most an eighth of the pool; 3.8 small plans:
/// at most a sixteenth of the pool and at most 64 MiB.
fn pool_admission_floor(per_query_bytes: usize, pool_bytes: usize, small: bool) -> usize {
    if small {
        (per_query_bytes / 8)
            .min(pool_bytes / 16)
            .min(SMALL_PLAN_POOL_FLOOR_MAX_BYTES)
    } else {
        (per_query_bytes / 8).min(pool_bytes / 8)
    }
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
    // the process "at its ceiling" (see `process_resident_bytes`). 3.8:
    // read here so the shared part is kept for the in-use measure.
    if let Some((anon, shmem)) = status_rss_parts() {
        SHMEM_BYTES.store(shmem, Ordering::Relaxed);
        return Some(anon.saturating_add(shmem));
    }
    namidb_query::process_resident_bytes()
        .or_else(|| memory_stats::memory_stats().map(|stats| stats.physical_mem))
}

// ───────────────────── 3.8: memory in use ─────────────────────

/// `RssShmem` at the last resident sample (shared memory is not in the
/// counted heap but cannot be reclaimed by the allocator either).
static SHMEM_BYTES: AtomicUsize = AtomicUsize::new(0);
/// Resident anonymous memory outside the counted heap at the first in-use
/// sample (thread stacks, static data, allocator metadata).
static IN_USE_BASELINE: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
/// Holder lists shorter than this are not pruned.
const HOLDERS_PRUNE_MIN: usize = 64;

/// `(RssAnon, RssShmem)` of this process in bytes, Linux only.
fn status_rss_parts() -> Option<(usize, usize)> {
    #[cfg(target_os = "linux")]
    {
        let status = std::fs::read_to_string("/proc/self/status").ok()?;
        parse_rss_parts(&status)
    }
    #[cfg(not(target_os = "linux"))]
    {
        None
    }
}

/// `(RssAnon, RssShmem)` of a `/proc/<pid>/status` body in bytes; `None`
/// without `RssAnon` (kernels before 4.5).
fn parse_rss_parts(status: &str) -> Option<(usize, usize)> {
    let field = |name: &str| -> Option<usize> {
        status.lines().find_map(|line| {
            let rest = line.strip_prefix(name)?.strip_prefix(':')?;
            let kib: usize = rest.trim().trim_end_matches("kB").trim().parse().ok()?;
            Some(kib.saturating_mul(1024))
        })
    };
    Some((field("RssAnon")?, field("RssShmem").unwrap_or(0)))
}

/// Whether this process counts its live heap (the server binary installs
/// [`crate::alloc_count::CountingAlloc`]; library users and tests do not).
pub fn in_use_available() -> bool {
    crate::alloc_count::live_heap_bytes().is_some()
}

fn default_in_use_sampler() -> Option<fn() -> Option<usize>> {
    (guard_basis() == GuardBasis::InUse && in_use_available())
        .then_some(sample_in_use_bytes as fn() -> Option<usize>)
}

/// Memory the process uses, in bytes: the live heap, plus shared resident
/// pages, plus what was resident outside the heap at the first sample.
/// `None` without the counting allocator.
pub fn sample_in_use_bytes() -> Option<usize> {
    let live = crate::alloc_count::live_heap_bytes()?;
    Some(
        live.saturating_add(SHMEM_BYTES.load(Ordering::Relaxed))
            .saturating_add(in_use_baseline_bytes()),
    )
}

/// The startup part of [`sample_in_use_bytes`], measured once: resident
/// anonymous memory minus the live heap at that moment. It goes stale
/// (stacks of threads started later, memory C libraries allocate); the
/// resident backstop covers what it misses.
pub fn in_use_baseline_bytes() -> usize {
    *IN_USE_BASELINE.get_or_init(|| {
        let live = crate::alloc_count::live_heap_bytes().unwrap_or(0);
        status_rss_parts().map_or(0, |(anon, _)| anon.saturating_sub(live))
    })
}

/// Measure the startup baseline now (the server calls it once its runtime
/// threads exist, before it opens any data).
pub fn init_in_use_baseline() -> usize {
    let _ = sample_resident_bytes();
    in_use_baseline_bytes()
}

/// What the configured guard measures right now: the memory in use (capped
/// at the resident set) on the `in_use` basis with the counting allocator,
/// else the resident set (3.8's live-memory bound reads it).
pub(crate) fn sample_guard_bytes() -> Option<usize> {
    let rss = sample_resident_bytes()?;
    if guard_basis() == GuardBasis::InUse {
        if let Some(in_use) = sample_in_use_bytes() {
            return Some(in_use.min(rss));
        }
    }
    Some(rss)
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
/// What started the prompt-return mode ([`Prompt::as_u8`]).
static ALLOCATOR_PROMPT: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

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

/// The allocator's prompt-return mode and what started it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Prompt {
    Off,
    /// 3.7.0's rule: from 80% of the ceiling resident, until under 75%.
    Resident,
    /// From [`PROMPT_IN_USE_ENV`] of the ceiling in use (see there).
    InUse,
}

impl Prompt {
    fn on(self) -> bool {
        self != Prompt::Off
    }

    fn as_u8(self) -> u8 {
        match self {
            Prompt::Off => 0,
            Prompt::Resident => 1,
            Prompt::InUse => 2,
        }
    }

    fn from_u8(value: u8) -> Prompt {
        match value {
            1 => Prompt::Resident,
            2 => Prompt::InUse,
            _ => Prompt::Off,
        }
    }
}

/// Next prompt-return state from the current one, a resident sample, the
/// memory in use (`None` on the `rss` basis), the share of the ceiling in
/// use that starts prompt return (`in_use_percent`, [`PROMPT_IN_USE_ENV`];
/// `0`: off) and whether resident memory reached
/// [`PROMPT_STAY_RESIDENT_PERCENT`] of the ceiling within
/// [`PROMPT_STAY_WINDOW`] (`recently_near`).
fn allocator_pressure_next_with(
    current: Prompt,
    max_bytes: usize,
    resident: usize,
    in_use: Option<usize>,
    in_use_percent: usize,
    recently_near: bool,
) -> Prompt {
    if max_bytes == 0 {
        return Prompt::Off;
    }
    let in_use_at = |share: usize| {
        in_use_percent > 0 && in_use.is_some_and(|in_use| in_use >= percent(max_bytes, share))
    };
    let resident_at = |share: usize| resident >= percent(max_bytes, share);
    if in_use_at(in_use_percent) {
        return Prompt::InUse;
    }
    let stays_by_in_use = current == Prompt::InUse
        && recently_near
        && in_use_at(
            in_use_percent
                .saturating_sub(PROMPT_IN_USE_HYSTERESIS_PERCENT)
                .max(1),
        );
    if stays_by_in_use {
        Prompt::InUse
    } else if resident_at(ALLOCATOR_PRESSURE_ON_PERCENT)
        || (current.on() && resident_at(ALLOCATOR_PRESSURE_OFF_PERCENT))
    {
        Prompt::Resident
    } else {
        Prompt::Off
    }
}

/// When resident memory last reached [`PROMPT_STAY_RESIDENT_PERCENT`] of
/// the ceiling, in milliseconds of [`purge_clock_millis`] (zero: never).
static PROMPT_NEAR_MILLIS: AtomicU64 = AtomicU64::new(0);

/// Record a resident sample for [`PROMPT_STAY_WINDOW`] and say whether
/// resident memory reached [`PROMPT_STAY_RESIDENT_PERCENT`] within it.
fn note_prompt_near(max_bytes: usize, resident: usize) -> bool {
    let now = purge_clock_millis();
    if max_bytes > 0 && resident >= percent(max_bytes, PROMPT_STAY_RESIDENT_PERCENT) {
        PROMPT_NEAR_MILLIS.store(now, Ordering::Relaxed);
        return true;
    }
    near_within_window(PROMPT_NEAR_MILLIS.load(Ordering::Relaxed), now)
}

/// Whether a resident sample near the ceiling at `last` (zero: never) is
/// within [`PROMPT_STAY_WINDOW`] of `now`.
fn near_within_window(last: u64, now: u64) -> bool {
    last != 0 && now.saturating_sub(last) <= PROMPT_STAY_WINDOW.as_millis() as u64
}

/// The retained share that starts a busy purge (see [`PURGE_RETAINED_ENV`]):
/// only in prompt-return mode (`prompt`), i.e. when resident memory or the
/// memory in use is near the ceiling. Elsewhere the allocator's own delay
/// returns retained memory: a busy purge far from the ceiling made the next
/// statements fault their memory in again for nothing (on a 921 MiB engine
/// it fired every 5 s under a read load holding 100-200 MiB retained), and
/// on a large plan whose retained memory sits in huge pages it returned
/// nothing and fired every 5 s for as long as the engine stayed idle.
fn busy_retained_percent(prompt: bool, configured: usize) -> usize {
    if prompt {
        configured
    } else {
        0
    }
}

/// 3.7: switch the allocator's prompt-return mode from a resident sample
/// (3.8: and from the memory in use with resident memory near the ceiling
/// on a small plan, [`PROMPT_IN_USE_ENV`]).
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
pub(crate) fn note_allocator_pressure(max_bytes: usize, resident: usize, in_use: Option<usize>) {
    if !allocator_pressure_return() {
        return;
    }
    let in_use_percent = prompt_in_use_percent(max_bytes);
    let recently_near = in_use_percent > 0 && note_prompt_near(max_bytes, resident);
    // Fast path: no change for this sample.
    let current = Prompt::from_u8(ALLOCATOR_PROMPT.load(Ordering::Relaxed));
    if allocator_pressure_next_with(
        current,
        max_bytes,
        resident,
        in_use,
        in_use_percent,
        recently_near,
    ) == current
    {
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
    let current = Prompt::from_u8(ALLOCATOR_PROMPT.load(Ordering::Relaxed));
    let next = allocator_pressure_next_with(
        current,
        max_bytes,
        resident,
        in_use,
        in_use_percent,
        recently_near,
    );
    if next.on() != current.on() {
        if let Some(hook) = ALLOCATOR_PRESSURE_HOOK.get() {
            hook(next.on());
        }
        ALLOCATOR_PRESSURE.store(next.on(), Ordering::Release);
        tracing::debug!(
            prompt_return = next.on(),
            resident,
            ?in_use,
            max_bytes,
            "allocator mode"
        );
    }
    ALLOCATOR_PROMPT.store(next.as_u8(), Ordering::Release);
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

/// 3.8: give the calling thread's free pages back now, whatever the mode.
/// Called after a long statement was parsed or planned: its planning
/// temporaries (hundreds of MB for a long pattern) are freed by then, and
/// the next long statement may plan on another thread, whose heap cannot
/// reuse them (two 1,800-step plans in a row passed 1 GiB that way).
pub(crate) fn return_thread_memory() {
    if let Some(reclaim) = ALLOCATOR_RECLAIM.get() {
        reclaim();
        THREAD_RETURNS.fetch_add(1, Ordering::Relaxed);
    }
}

/// Called on a blocking thread when the statement it ran ends: give this
/// thread's free pages back now if a process-wide purge ran since it last
/// did (3.8, [`global_purge`]), or in prompt-return mode (the allocator
/// cannot reach another thread's heap, and an idle pool thread keeps them
/// until it runs again).
pub(crate) fn after_blocking_statement() {
    if collect_if_purged() {
        return;
    }
    if allocator_pressure_mode() {
        if let Some(reclaim) = ALLOCATOR_RECLAIM.get() {
            reclaim();
            THREAD_RETURNS.fetch_add(1, Ordering::Relaxed);
        }
    }
}

// ─────────────── 3.8: process-wide allocator purge ───────────────
//
// mimalloc returns a thread's free pages only when that thread collects
// (`mi_collect` reaches the calling thread's heap and the shared arenas).
// The runtime's idle blocking threads, which hold the pages the reads they
// ran freed, never run anything, so before 3.8 their memory stayed resident
// until the thread exited (60 s keep-alive). A purge now bumps an epoch;
// every runtime thread collects once per epoch: blocking threads when a
// statement they ran ends, async workers when they park, any runtime
// thread when it stops, and, when no statement is running, idle blocking
// threads reached by a short sweep of tasks.

/// What started a process-wide purge (`trigger` label of
/// `namidb_memory_purges_total`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PurgeTrigger {
    /// A reclaim pass: the resident set over the reclaim threshold.
    Reclaim,
    /// A running statement's probe saw the resident set over the ceiling.
    Probe,
    /// No statement ran for [`PURGE_IDLE_ENV`].
    Idle,
    /// The retained part passed [`PURGE_RETAINED_ENV`] while busy.
    Retained,
}

impl PurgeTrigger {
    pub const ALL: [PurgeTrigger; 4] = [
        PurgeTrigger::Reclaim,
        PurgeTrigger::Probe,
        PurgeTrigger::Idle,
        PurgeTrigger::Retained,
    ];

    pub fn as_str(self) -> &'static str {
        match self {
            PurgeTrigger::Reclaim => "reclaim",
            PurgeTrigger::Probe => "probe",
            PurgeTrigger::Idle => "idle",
            PurgeTrigger::Retained => "retained",
        }
    }

    fn index(self) -> usize {
        match self {
            PurgeTrigger::Reclaim => 0,
            PurgeTrigger::Probe => 1,
            PurgeTrigger::Idle => 2,
            PurgeTrigger::Retained => 3,
        }
    }
}

static PURGE_EPOCH: AtomicU64 = AtomicU64::new(0);
static PURGES: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
static EPOCH_COLLECTS: AtomicU64 = AtomicU64::new(0);
static SWEEP_TASKS: AtomicU64 = AtomicU64::new(0);
/// When the last purge ran, in milliseconds of [`purge_clock_millis`]
/// (zero: never).
static LAST_PURGE_MILLIS: AtomicU64 = AtomicU64::new(0);
/// Runtime threads alive (started minus stopped) and how many of them are
/// async workers, from the runtime's thread hooks (`main.rs`).
static RUNTIME_THREADS: AtomicUsize = AtomicUsize::new(0);
static RUNTIME_WORKERS: AtomicUsize = AtomicUsize::new(0);

thread_local! {
    /// The purge epoch this thread last collected for.
    static PURGE_SEEN: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

fn purge_clock_millis() -> u64 {
    static EPOCH: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();
    let epoch = *EPOCH.get_or_init(Instant::now);
    u64::try_from(epoch.elapsed().as_millis())
        .unwrap_or(u64::MAX)
        .saturating_add(1)
}

fn purge_interval(at_ceiling: bool) -> u64 {
    if at_ceiling {
        PURGE_MIN_INTERVAL_AT_CEILING.as_millis() as u64
    } else {
        PURGE_MIN_INTERVAL.as_millis() as u64
    }
}

/// Whether a purge may run now (at most one per [`PURGE_MIN_INTERVAL`], or
/// per [`PURGE_MIN_INTERVAL_AT_CEILING`] at the ceiling), without claiming.
fn purge_due_peek(at_ceiling: bool) -> bool {
    let last = LAST_PURGE_MILLIS.load(Ordering::Relaxed);
    last == 0 || purge_clock_millis().saturating_sub(last) >= purge_interval(at_ceiling)
}

/// [`purge_due_peek`] that claims the slot, so concurrent callers do not
/// all purge.
fn purge_due(at_ceiling: bool) -> bool {
    let last = LAST_PURGE_MILLIS.load(Ordering::Relaxed);
    let now = purge_clock_millis();
    (last == 0 || now.saturating_sub(last) >= purge_interval(at_ceiling))
        && LAST_PURGE_MILLIS
            .compare_exchange(last, now, Ordering::Relaxed, Ordering::Relaxed)
            .is_ok()
}

/// Make every runtime thread hand its free pages back: bump the epoch,
/// collect on this thread (and trim glibc's heap), and with
/// `sweep_idle_threads` reach the idle blocking threads too.
pub(crate) fn global_purge(trigger: PurgeTrigger, sweep_idle_threads: bool) {
    let epoch = PURGE_EPOCH.fetch_add(1, Ordering::AcqRel).wrapping_add(1);
    LAST_PURGE_MILLIS.store(purge_clock_millis(), Ordering::Relaxed);
    PURGES[trigger.index()].fetch_add(1, Ordering::Relaxed);
    let _ = PURGE_SEEN.try_with(|seen| seen.set(epoch));
    trim_allocator();
    if sweep_idle_threads {
        sweep_idle_runtime_threads();
    }
}

/// How a watchdog purge reaches the idle blocking threads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Sweep {
    /// It does not.
    None,
    /// No statement runs: one task per blocking thread, each held until
    /// all started ([`sweep_idle_runtime_threads`]).
    Idle,
    /// Statements run: fewer tasks than idle threads, none held
    /// ([`sweep_idle_runtime_threads_while_busy`]).
    Busy,
}

/// How a watchdog purge (`trigger`) reaches the idle blocking threads:
/// when idle, and (3.8.0) for a busy retained purge in prompt-return mode
/// (`prompt`). A blocking thread that ran nothing since the last purge
/// keeps its free pages, including memory other threads freed for it,
/// until it runs again or exits; under a sustained load near the ceiling
/// some pool threads are always idle, and with 3.7.0's 60 s keep-alive
/// they would hold that memory for up to a minute.
fn sweep_for(trigger: PurgeTrigger, prompt: bool) -> Sweep {
    match trigger {
        PurgeTrigger::Idle => Sweep::Idle,
        PurgeTrigger::Retained if prompt => Sweep::Busy,
        PurgeTrigger::Retained | PurgeTrigger::Reclaim | PurgeTrigger::Probe => Sweep::None,
    }
}

/// Blocking threads a sweep while statements run leaves alone, besides
/// the purging thread and one per running statement (flushes, merges and
/// file reads also run on the pool).
const BUSY_SWEEP_SPARE_THREADS: usize = 4;

/// How many tasks a sweep while `running` statements run starts with
/// `alive` blocking threads: fewer than the threads that are likely idle,
/// so that it never makes the runtime start a thread. (A task the runtime
/// cannot hand to an idle thread starts a new one, and a sweep every 5 s
/// also keeps every thread it reaches from reaching its keep-alive: a
/// sweep of every thread while statements ran grew a 1 GiB engine's pool
/// from 36 to 129 threads in ten minutes.)
fn busy_sweep_tasks(alive: usize, running: usize) -> usize {
    alive
        .saturating_sub(1 + running + BUSY_SWEEP_SPARE_THREADS)
        .min(SWEEP_MAX_THREADS)
}

/// Reach idle blocking threads while statements run (prompt-return mode):
/// short tasks that only collect, not held, fewer than the idle threads
/// ([`busy_sweep_tasks`]). A thread may take more than one; it collects
/// once per purge.
fn sweep_idle_runtime_threads_while_busy(running: usize) {
    let Ok(handle) = tokio::runtime::Handle::try_current() else {
        return;
    };
    for _ in 0..busy_sweep_tasks(blocking_threads_alive(), running) {
        SWEEP_TASKS.fetch_add(1, Ordering::Relaxed);
        drop(handle.spawn_blocking(|| {
            collect_if_purged();
        }));
    }
}

/// Collect this thread's free pages if a purge ran since it last did.
fn collect_if_purged() -> bool {
    let epoch = PURGE_EPOCH.load(Ordering::Acquire);
    let stale = PURGE_SEEN
        .try_with(|seen| {
            let stale = seen.get() != epoch;
            if stale {
                seen.set(epoch);
            }
            stale
        })
        .unwrap_or(false);
    if !stale {
        return false;
    }
    if let Some(reclaim) = ALLOCATOR_RECLAIM.get() {
        reclaim();
        EPOCH_COLLECTS.fetch_add(1, Ordering::Relaxed);
    }
    true
}

/// Reach the idle blocking threads: one short task per blocking thread
/// alive, each collecting and then waiting (up to [`SWEEP_WAIT`]) for the
/// others to start, so one thread does not take two. Called only when no
/// statement is running, so nearly every blocking thread is idle; a task
/// that finds none idle makes the runtime start a thread, which has
/// nothing to collect and leaves after its keep-alive.
fn sweep_idle_runtime_threads() {
    let Ok(handle) = tokio::runtime::Handle::try_current() else {
        return;
    };
    let threads = blocking_threads_alive()
        .saturating_sub(1)
        .min(SWEEP_MAX_THREADS);
    if threads == 0 {
        return;
    }
    let gate = Arc::new((Mutex::new(threads), std::sync::Condvar::new()));
    let deadline = Instant::now() + SWEEP_WAIT;
    for _ in 0..threads {
        let gate = Arc::clone(&gate);
        SWEEP_TASKS.fetch_add(1, Ordering::Relaxed);
        drop(handle.spawn_blocking(move || {
            collect_if_purged();
            let (left, all_started) = &*gate;
            let mut left = left
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            *left = left.saturating_sub(1);
            if *left == 0 {
                all_started.notify_all();
                return;
            }
            loop {
                let now = Instant::now();
                if *left == 0 || now >= deadline {
                    break;
                }
                left = all_started
                    .wait_timeout(left, deadline - now)
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .0;
            }
        }));
    }
}

fn blocking_threads_alive() -> usize {
    RUNTIME_THREADS
        .load(Ordering::Relaxed)
        .saturating_sub(RUNTIME_WORKERS.load(Ordering::Relaxed))
}

/// The runtime's async worker count (`main.rs`).
pub fn set_runtime_workers(workers: usize) {
    RUNTIME_WORKERS.store(workers, Ordering::Relaxed);
}

/// Runtime hook: a runtime thread (worker or blocking) started.
pub fn on_runtime_thread_start() {
    RUNTIME_THREADS.fetch_add(1, Ordering::Relaxed);
}

/// Runtime hook: a runtime thread is about to stop; give its free pages
/// back now rather than leaving them for the next purge.
pub fn on_runtime_thread_stop() {
    let mut alive = RUNTIME_THREADS.load(Ordering::Relaxed);
    while alive > 0 {
        match RUNTIME_THREADS.compare_exchange_weak(
            alive,
            alive - 1,
            Ordering::Relaxed,
            Ordering::Relaxed,
        ) {
            Ok(_) => break,
            Err(actual) => alive = actual,
        }
    }
    if let Some(reclaim) = ALLOCATOR_RECLAIM.get() {
        reclaim();
    }
}

/// Runtime hook: an async worker parks; collect once per purge epoch.
pub fn on_runtime_thread_park() {
    let _ = collect_if_purged();
}

/// Process-wide purges by trigger (metrics).
pub fn purges_by_trigger() -> [(PurgeTrigger, u64); 4] {
    PurgeTrigger::ALL.map(|trigger| (trigger, PURGES[trigger.index()].load(Ordering::Relaxed)))
}

/// Per-thread collections a purge caused, and sweep tasks started
/// (metrics).
pub fn purge_thread_work() -> (u64, u64) {
    (
        EPOCH_COLLECTS.load(Ordering::Relaxed),
        SWEEP_TASKS.load(Ordering::Relaxed),
    )
}

/// The watchdog's idle-purge state (see [`MemoryGovernor::background_purge_due`]).
#[derive(Debug, Default)]
struct IdlePurge {
    idle_since: Option<Instant>,
    purged_this_idle: bool,
    /// Statements started by the last tick (the registry's count).
    seen_started: Option<u64>,
}

impl IdlePurge {
    /// Whether a statement started since the previous tick (`started`: the
    /// registry's count of statements started so far, if known).
    fn started_since_last_tick(&mut self, started: Option<u64>) -> bool {
        let Some(started) = started else {
            return false;
        };
        let before = self.seen_started.replace(started);
        before.is_some_and(|before| before != started)
    }

    /// One watchdog tick: `running` statements, `retained` bytes (resident
    /// minus in use) under a ceiling of `max_bytes`. Idle: once per idle
    /// period, after `idle_after` with nothing running, when at least
    /// [`IDLE_PURGE_MIN_BYTES`] (or 1% of the ceiling) is retained. Busy:
    /// when `retained_percent` of the ceiling is retained, rate limited.
    fn next(
        &mut self,
        now: Instant,
        running: usize,
        retained: usize,
        max_bytes: usize,
        idle_after: Duration,
        retained_percent: usize,
    ) -> Option<PurgeTrigger> {
        if running == 0 {
            let since = *self.idle_since.get_or_insert(now);
            if !idle_after.is_zero()
                && !self.purged_this_idle
                && now.duration_since(since) >= idle_after
                && retained >= IDLE_PURGE_MIN_BYTES.max(max_bytes / 100)
            {
                self.purged_this_idle = true;
                return Some(PurgeTrigger::Idle);
            }
        } else {
            self.idle_since = None;
            self.purged_this_idle = false;
        }
        (retained_percent > 0
            && retained >= percent(max_bytes, retained_percent).max(1)
            && purge_due(false))
        .then_some(PurgeTrigger::Retained)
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
        let next = |current: bool, max, resident| {
            let current = if current {
                Prompt::Resident
            } else {
                Prompt::Off
            };
            allocator_pressure_next_with(current, max, resident, None, 0, false).on()
        };
        assert!(!next(false, 0, usize::MAX), "no ceiling");
        assert!(!next(false, 1_000, 799));
        assert!(next(false, 1_000, 800));
        assert!(next(true, 1_000, 760), "hysteresis");
        assert!(next(true, 1_000, 750));
        assert!(!next(true, 1_000, 749));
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
        // A ceiling above the 3.8 small-plan range (reclaim at 90%).
        let k = 1usize << 30;
        let governor = MemoryGovernor::new(1_000 * k);
        assert_eq!(governor.observe_for_test(899 * k), Ok(false));
        assert_eq!(governor.observe_for_test(900 * k), Ok(true));
        assert_eq!(governor.observe_for_test(950 * k), Ok(false));
        assert_eq!(
            governor.observe_for_test(1_000 * k),
            Err(MemoryPressure {
                resident_bytes: 1_000 * k,
                requested_headroom_bytes: 0,
                max_bytes: 1_000 * k,
                rss_bytes: 1_000 * k,
                basis: PressureBasis::Rss,
            })
        );
        assert_eq!(governor.observe_for_test(800 * k), Ok(false));
        assert_eq!(governor.observe_for_test(900 * k), Ok(true));
        // 3.8: a small plan reclaims at 85%.
        if small_plan_enabled() {
            let small = MemoryGovernor::new(1_000);
            assert_eq!(small.observe_for_test(849), Ok(false));
            assert_eq!(small.observe_for_test(850), Ok(true));
        }
    }

    #[test]
    fn projected_headroom_rejects_before_allocation_and_saturates() {
        assert_eq!(
            MemoryGovernor::projected_pressure(800, 200, 1_000),
            Some(MemoryPressure {
                resident_bytes: 800,
                requested_headroom_bytes: 200,
                max_bytes: 1_000,
                rss_bytes: 800,
                basis: PressureBasis::Rss,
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
                rss_bytes: 1,
                basis: PressureBasis::Rss,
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
        // Above the 3.8 small-plan range: reclaim at 90%.
        let k = 1usize << 30;
        let governor = MemoryGovernor::new(1_000 * k);
        assert!(governor.try_begin_reclaim(true, false));
        assert!(
            !governor.try_begin_reclaim(false, true),
            "a second caller must not overlap an active clear"
        );
        governor.finish_reclaim(950 * k);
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
        governor.finish_reclaim(850 * k);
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

    fn fixed_rss_100_mib() -> Option<usize> {
        Some(100 << 20)
    }

    fn fixed_in_use_10_mib() -> Option<usize> {
        Some(10 << 20)
    }

    /// 3.8: what statements being planned may take together scales with the
    /// ceiling: the query pool, or the planner's floor when that is larger,
    /// never more than 80% of the ceiling. On the 410 MiB engine that two
    /// concurrent 1,300-step patterns got killed (the floor of 320 MiB each
    /// for 640 MiB in a 512 MiB container), together they get 320 MiB.
    #[test]
    fn planning_capacity_fits_under_the_ceiling() {
        let floor = namidb_query::PLAN_MEMORY_FLOOR_BYTES as usize;
        let small = 429_496_728usize;
        let pool = percent(small, QUERY_MEMORY_POOL_PERCENT);
        assert_eq!(planning_capacity_for(small, pool), floor);
        assert!(floor <= percent(small, PLANNING_MAX_PERCENT));
        let pro = 1_717_986_916usize;
        assert_eq!(
            planning_capacity_for(pro, percent(pro, QUERY_MEMORY_POOL_PERCENT)),
            percent(pro, QUERY_MEMORY_POOL_PERCENT)
        );
        let tiny = 256usize << 20;
        assert_eq!(
            planning_capacity_for(tiny, percent(tiny, QUERY_MEMORY_POOL_PERCENT)),
            percent(tiny, PLANNING_MAX_PERCENT)
        );
        assert_eq!(planning_capacity_for(0, 0), 0);
        let governor = MemoryGovernor::new(small);
        assert_eq!(governor.planning_bytes(), (floor, 0));
    }

    /// 3.8: two plans that do not fit together are planned one after the
    /// other; one that never fits is refused at once (413); one that waits
    /// past its deadline is refused retryably (503).
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn concurrent_plans_are_admitted_within_the_planning_capacity() {
        let max = 429_496_728usize;
        let governor = Arc::new(
            MemoryGovernor::new(max)
                .with_samplers(fixed_rss_100_mib, fixed_in_use_10_mib)
                .with_admission_wait(Duration::from_secs(5)),
        );
        let (capacity, _) = governor.planning_bytes();
        // Two statements of 17,280 relationship steps across their
        // patterns: 270 MiB of planning each.
        let plan = 17_280usize * namidb_query::PLAN_BYTES_PER_STEP as usize;
        assert!(plan < capacity && 2 * plan > capacity);
        let far = tokio::time::Instant::now() + Duration::from_secs(5);
        let first = governor.admit_planning(plan, far).await.unwrap();
        assert_eq!(governor.planning_bytes().1, plan);
        // The second waits for the first ...
        let near = tokio::time::Instant::now() + Duration::from_millis(80);
        let started = Instant::now();
        match governor.admit_planning(plan, near).await {
            Err(PlanningRefusal::Busy(busy)) => {
                assert_eq!(busy.planning_bytes, plan);
                assert!(busy.pressure.is_none());
                let refusal = busy.refusal();
                assert_eq!(
                    refusal.status(),
                    axum::http::StatusCode::SERVICE_UNAVAILABLE
                );
                assert!(refusal.retryable());
            }
            other => panic!("expected a busy refusal, got {other:?}"),
        }
        assert!(started.elapsed() >= Duration::from_millis(80));
        // ... and is admitted as soon as the first ends.
        let waiter = {
            let governor = Arc::clone(&governor);
            tokio::spawn(async move { governor.admit_planning(plan, far).await.map(|_| ()) })
        };
        tokio::time::sleep(Duration::from_millis(50)).await;
        assert!(!waiter.is_finished());
        drop(first);
        tokio::time::timeout(Duration::from_secs(2), waiter)
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        assert_eq!(governor.planning_bytes().1, 0);
        // Two statements of 10,000 steps (about 160 MB each) plan together.
        let small_plan = 10_000usize * namidb_query::PLAN_BYTES_PER_STEP as usize;
        let a = governor.admit_planning(small_plan, far).await.unwrap();
        let b = tokio::time::timeout(
            Duration::from_millis(500),
            governor.admit_planning(small_plan, far),
        )
        .await
        .unwrap()
        .unwrap();
        drop((a, b));
        // Past the capacity: a 413 at once.
        let started = Instant::now();
        match governor.admit_planning(capacity + 1, far).await {
            Err(PlanningRefusal::TooLarge(too)) => {
                let e = too.into_lower_error(namidb_query::parser::SourceSpan::new(0, 0));
                assert_eq!(e.kind, namidb_query::LowerErrorKind::PlanMemoryLimit);
            }
            other => panic!("expected too large, got {other:?}"),
        }
        assert!(started.elapsed() < Duration::from_millis(50));
        assert_eq!(governor.planning_refusals(), [1, 1]);
        // Small plans and an engine without a ceiling are not counted.
        let _free = governor
            .admit_planning(PLANNING_GATE_MIN_BYTES - 1, far)
            .await
            .unwrap();
        assert_eq!(governor.planning_bytes().1, 0);
        let open = Arc::new(MemoryGovernor::new(0));
        assert!(open.admit_planning(usize::MAX / 2, far).await.is_ok());
    }

    /// 3.8: planning memory is linear in the steps (16 KiB charged per
    /// step), so on the 1.6 GB engine four distinct 1,500-step `MATCH`es
    /// planned at once are all admitted at once. With the estimate of one
    /// name per pair of relationships (about 360 MB each) the fourth waited
    /// behind the other three, and could be refused when its window ended.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn four_long_plans_are_planned_together_on_a_small_engine() {
        let max = 1_717_986_916usize;
        let governor = Arc::new(
            MemoryGovernor::new(max)
                .with_samplers(fixed_rss_100_mib, fixed_in_use_10_mib)
                .with_admission_wait(Duration::from_secs(5)),
        );
        let (capacity, _) = governor.planning_bytes();
        let plans: Vec<usize> = (0..4)
            .map(|i| {
                let text = format!(
                    "MATCH (a:Deep{i}){} RETURN count(*) AS c",
                    "-->()".repeat(1_500)
                );
                let parsed = namidb_query::parse(&text).unwrap();
                crate::plan_cost::PlanCost::of(&parsed, text.len()).planning_bytes()
            })
            .collect();
        for &bytes in &plans {
            // Counted by the planning admission, at 16 KiB per step.
            assert_eq!(bytes, 1_500 * 16 * 1024);
            assert!(bytes >= PLANNING_GATE_MIN_BYTES);
        }
        assert!(plans.iter().sum::<usize>() < capacity);
        // All four at once, none waiting: a deadline that leaves no room to
        // wait for another to end.
        let near = tokio::time::Instant::now() + Duration::from_millis(100);
        let admitted = futures::future::join_all(
            plans
                .iter()
                .map(|&bytes| governor.admit_planning(bytes, near)),
        )
        .await;
        let permits: Vec<PlanningPermit> = admitted
            .into_iter()
            .map(|r| r.expect("every plan is admitted"))
            .collect();
        assert_eq!(governor.planning_bytes().1, plans.iter().sum::<usize>());
        assert_eq!(governor.planning_refusals(), [0, 0]);
        drop(permits);
        assert_eq!(governor.planning_bytes().1, 0);

        // The longest statement the parser accepts (2,048 steps, 32 MiB of
        // planning): ten plan at once on a 410 MiB ceiling (320 MiB for
        // planning), the eleventh waits for one of them.
        let small = Arc::new(
            MemoryGovernor::new(429_496_728)
                .with_samplers(fixed_rss_100_mib, fixed_in_use_10_mib)
                .with_admission_wait(Duration::from_secs(5)),
        );
        let longest = crate::plan_cost::PlanCost {
            steps: namidb_query::MAX_PATTERN_STEPS,
            ..Default::default()
        }
        .planning_bytes();
        assert_eq!(longest, 32 << 20);
        let near = tokio::time::Instant::now() + Duration::from_millis(100);
        let ten: Vec<PlanningPermit> =
            futures::future::join_all((0..10).map(|_| small.admit_planning(longest, near)))
                .await
                .into_iter()
                .map(|r| r.expect("ten 2,048-step plans fit"))
                .collect();
        let near = tokio::time::Instant::now() + Duration::from_millis(60);
        assert!(matches!(
            small.admit_planning(longest, near).await,
            Err(PlanningRefusal::Busy(_))
        ));
        drop(ten);
    }

    /// 3.8: a plan whose estimate does not fit under the ceiling with the
    /// memory in use waits for memory, then is refused retryably, naming
    /// the guard.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn planning_waits_for_the_memory_in_use() {
        fn in_use_300_mib() -> Option<usize> {
            Some(300 << 20)
        }
        let governor = Arc::new(
            MemoryGovernor::new(429_496_728)
                .with_samplers(in_use_300_mib, in_use_300_mib)
                .with_admission_wait(Duration::from_secs(5)),
        );
        let near = tokio::time::Instant::now() + Duration::from_millis(60);
        match governor.admit_planning(200 << 20, near).await {
            Err(PlanningRefusal::Busy(busy)) => {
                let pressure = busy.pressure.expect("the guard refused");
                assert_eq!(pressure.requested_headroom_bytes, 200 << 20);
            }
            other => panic!("expected a busy refusal, got {other:?}"),
        }
        assert!(governor
            .admit_planning(
                64 << 20,
                tokio::time::Instant::now() + Duration::from_secs(1)
            )
            .await
            .is_ok());
    }

    /// 3.8: over the ceiling with no statement running, waiting cannot help
    /// (nothing will end and give memory back): after the reclaim, one
    /// request at a time is admitted, and its later checks pass. While a
    /// statement runs, the guard refuses as before, and the readiness probe
    /// reports pressure only then.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn an_idle_engine_over_its_ceiling_admits_one_request_at_a_time() {
        fn over() -> Option<usize> {
            Some(2 << 30)
        }
        let governor = Arc::new(
            MemoryGovernor::new(1 << 30)
                .with_resident_sampler(over)
                .with_admission_wait(Duration::from_millis(200)),
        );
        // Without the registry nobody knows it is idle: refused as before.
        let near = || Some(tokio::time::Instant::now() + Duration::from_millis(50));
        assert!(governor
            .reserve_query_headroom_until(1024, near())
            .await
            .is_err());
        let registry = Arc::new(crate::metrics::QueryRegistry::default());
        governor.attach_query_registry(Arc::clone(&registry));
        let _ = governor.sample();
        assert!(governor.over_limit());
        assert!(!governor.refusing_for_memory(), "idle: the probe answers");

        let started = Instant::now();
        let first = governor
            .reserve_query_headroom_until(1024, near())
            .await
            .expect("idle: admitted after the reclaim");
        assert!(
            started.elapsed() < Duration::from_millis(40),
            "without waiting"
        );
        assert!(first.holds_idle_grant());
        assert_eq!(governor.idle_grants(), 1);
        // A second one waits while the first holds the grant.
        assert!(governor
            .reserve_query_headroom_until(1024, near())
            .await
            .is_err());
        // The first one's later checks pass inside its request.
        let mut admission = crate::RequestAdmission::starting_now(Duration::from_millis(50));
        admission.idle_grant = true;
        let later = admission
            .scope(async {
                (
                    governor
                        .await_query_headroom(tokio::time::Instant::now())
                        .await,
                    governor.admit_query_until(near()).await,
                    governor.headroom_after_slot_wait(),
                )
            })
            .await;
        assert!(later.0.is_ok() && later.1.is_ok() && later.2.is_ok());
        // Outside it they do not.
        assert!(governor.admit_query().await.is_err());
        drop(first);
        // A running statement: refused, and the probe reports pressure.
        let running = registry.register(crate::metrics::Protocol::Http, "ns", "RETURN 1");
        assert!(governor.refusing_for_memory());
        assert!(governor
            .reserve_query_headroom_until(1024, near())
            .await
            .is_err());
        drop(running);
        assert!(governor
            .reserve_query_headroom_until(1024, near())
            .await
            .unwrap()
            .holds_idle_grant());
    }

    /// 3.8 idle admission needs the per-query budget: with
    /// `NAMIDB_QUERY_MEMORY_MAX_BYTES=0` the running-statement probe does
    /// not exist, so a statement admitted over the ceiling could grow the
    /// process until the kernel kills it. Over the ceiling with nothing
    /// running the engine then refuses as 3.7.0 did, and its readiness probe
    /// says so.
    #[tokio::test]
    async fn without_a_per_query_budget_an_idle_engine_over_its_ceiling_refuses() {
        fn over() -> Option<usize> {
            Some(2 << 30)
        }
        let governor = Arc::new(
            MemoryGovernor::new(1 << 30)
                .with_query_memory_max_bytes(0)
                .with_resident_sampler(over)
                .with_admission_wait(Duration::from_millis(200)),
        );
        assert!(governor.query_budget().is_none(), "the budget is off");
        let registry = Arc::new(crate::metrics::QueryRegistry::default());
        governor.attach_query_registry(Arc::clone(&registry));
        let _ = governor.sample();
        assert!(governor.over_limit());
        assert!(
            governor.refusing_for_memory(),
            "no idle admission: the probe reports the pressure"
        );
        let near = || Some(tokio::time::Instant::now() + Duration::from_millis(50));
        assert!(governor
            .reserve_query_headroom_until(1024, near())
            .await
            .is_err());
        assert!(governor
            .reserve_query_headroom_before_body(1024, 64, tokio::time::Instant::now())
            .await
            .is_err());
        assert_eq!(governor.idle_grants(), 0);
    }

    /// 3.8: an HTTP request whose body is unread gets a read-ahead allowance
    /// instead of the idle grant; the grant stays free for a request whose
    /// statement is ready. The allowance counts body bytes as they arrive:
    /// requests whose bodies have not arrived (whatever size they declare)
    /// hold nothing back, and the bytes held together never pass
    /// [`IDLE_PREREAD_MAX_BYTES`].
    #[tokio::test]
    async fn a_request_reads_its_body_before_it_takes_the_idle_grant() {
        fn over() -> Option<usize> {
            Some(2 << 30)
        }
        let governor = Arc::new(
            MemoryGovernor::new(1 << 30)
                .with_resident_sampler(over)
                .with_admission_wait(Duration::from_millis(200)),
        );
        let registry = Arc::new(crate::metrics::QueryRegistry::default());
        governor.attach_query_registry(Arc::clone(&registry));
        let _ = governor.sample();
        let near = tokio::time::Instant::now() + Duration::from_millis(50);
        let mut first = governor
            .reserve_query_headroom_before_body(1024, 1 << 20, near)
            .await
            .expect("idle: a read-ahead allowance");
        assert!(!first.holds_idle_grant());
        let mut preread = first.take_idle_preread().expect("an allowance");
        assert_eq!(preread.max_bytes(), 1 << 20);
        assert_eq!(governor.idle_grants(), 0, "no grant taken yet");
        // The grant is still free for a request that is ready.
        let ready = governor
            .reserve_query_headroom_until(1024, Some(near))
            .await
            .expect("the grant is free");
        assert!(ready.holds_idle_grant());
        drop(ready);
        // Declared sizes count for nothing: far more than the whole
        // allowance in declared bodies (and bodies of unknown size) still
        // each get a read-ahead, without the grant.
        let grants_before = governor.idle_grants();
        let mut more = Vec::new();
        for i in 0..64 {
            let declared = if i % 2 == 0 {
                1 << 20
            } else {
                IDLE_PREREAD_MAX_BYTES + 1
            };
            let mut next = governor
                .reserve_query_headroom_before_body(1024, declared, near)
                .await
                .expect("nothing has arrived: room");
            let next = next.take_idle_preread().expect("an allowance");
            let expected = if i % 2 == 0 {
                1 << 20
            } else {
                IDLE_PREREAD_UNSIZED_BYTES
            };
            assert_eq!(next.max_bytes(), expected);
            more.push(next);
        }
        assert_eq!(governor.idle_preread_bytes(), 0, "nothing arrived");
        assert_eq!(governor.idle_grants(), grants_before, "no grant taken");
        // Bytes that arrive are counted, up to the allowance of all requests.
        assert!(preread.try_charge(1 << 20));
        for held in more.iter_mut().take((IDLE_PREREAD_MAX_BYTES >> 20) - 1) {
            assert!(held.try_charge(1 << 20));
        }
        assert_eq!(governor.idle_preread_bytes(), IDLE_PREREAD_MAX_BYTES);
        assert!(!more[10].try_charge(1), "the allowance is full");
        // A request that ends gives its bytes back.
        drop(preread);
        assert!(more[10].try_charge(1 << 20), "room again");
        // The grant is still free for a request that is ready.
        let ready = governor
            .reserve_query_headroom_until(1024, Some(tokio::time::Instant::now()))
            .await
            .expect("the grant is still free");
        assert!(ready.holds_idle_grant());
        drop(ready);
        drop(more);
        assert_eq!(governor.idle_preread_bytes(), 0);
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

    // ───────────────────────── 3.8 ─────────────────────────

    static W9_RSS: AtomicUsize = AtomicUsize::new(0);
    static W9_IN_USE: AtomicUsize = AtomicUsize::new(0);
    fn guard_rss() -> Option<usize> {
        Some(W9_RSS.load(Ordering::SeqCst))
    }
    fn guard_in_use() -> Option<usize> {
        Some(W9_IN_USE.load(Ordering::SeqCst))
    }

    fn purges(trigger: PurgeTrigger) -> u64 {
        purges_by_trigger()
            .into_iter()
            .find(|(t, _)| *t == trigger)
            .map_or(0, |(_, n)| n)
    }

    /// The design's test: with the resident set over the ceiling and the
    /// memory in use under it, an admission is not refused and one purge
    /// runs; at the backstop it is refused (basis rss_backstop); the same
    /// samples on the rss basis are refused (basis rss).
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn the_in_use_guard_purges_instead_of_refusing_for_retained_memory() {
        // Exact purge counts and the process-wide purge clock: own process.
        if !crate::test_process::run_in_own_process(
            module_path!(),
            "the_in_use_guard_purges_instead_of_refusing_for_retained_memory",
        ) {
            return;
        }
        let max = 1usize << 30;
        let governor = Arc::new(MemoryGovernor::new(max).with_samplers(guard_rss, guard_in_use));
        assert_eq!(governor.basis(), GuardBasis::InUse);
        W9_IN_USE.store(max / 2, Ordering::SeqCst);
        W9_RSS.store(max + max / 50, Ordering::SeqCst); // 102% of the ceiling
        let before = purges(PurgeTrigger::Reclaim);
        governor
            .admit_query()
            .await
            .expect("retained memory over the ceiling must not refuse");
        assert_eq!(purges(PurgeTrigger::Reclaim) - before, 1, "one purge ran");
        assert_eq!(governor.rejected_queries(), 0);
        assert_eq!(governor.guard_bytes(), max / 2);

        // A second admission within the purge interval does not purge again.
        governor.admit_query().await.unwrap();
        assert_eq!(purges(PurgeTrigger::Reclaim) - before, 1);

        // At the backstop the resident set refuses whatever is in use.
        W9_RSS.store(max + max / 10, Ordering::SeqCst); // 110%
        let refused = governor.admit_query().await.expect_err("backstop");
        assert_eq!(refused.basis, PressureBasis::RssBackstop);
        assert_eq!(refused.rss_bytes, max + max / 10);

        // In use at the ceiling refuses on the in_use basis.
        W9_RSS.store(max + max / 50, Ordering::SeqCst);
        W9_IN_USE.store(max, Ordering::SeqCst);
        let refused = governor
            .admit_query()
            .await
            .expect_err("in use at the ceiling");
        assert_eq!(refused.basis, PressureBasis::InUse);
        assert_eq!(refused.resident_bytes, max);
        let by_basis = governor.refusals_by_basis();
        assert_eq!(by_basis[PressureBasis::InUse.index()].1, 1);
        assert_eq!(by_basis[PressureBasis::RssBackstop.index()].1, 1);

        // The rss basis refuses the first sample above (102%).
        W9_IN_USE.store(max / 2, Ordering::SeqCst);
        let rss = Arc::new(MemoryGovernor::new(max).with_resident_sampler(guard_rss));
        assert_eq!(rss.basis(), GuardBasis::Rss);
        let refused = rss.admit_query().await.expect_err("rss basis");
        assert_eq!(refused.basis, PressureBasis::Rss);
    }

    static W9V_RSS: AtomicUsize = AtomicUsize::new(0);
    static W9V_IN_USE: AtomicUsize = AtomicUsize::new(0);
    fn vector_guard_rss() -> Option<usize> {
        Some(W9V_RSS.load(Ordering::SeqCst))
    }
    fn vector_guard_in_use() -> Option<usize> {
        Some(W9V_IN_USE.load(Ordering::SeqCst))
    }

    static W9B_RSS: AtomicUsize = AtomicUsize::new(0);
    static W9B_IN_USE: AtomicUsize = AtomicUsize::new(0);
    fn backstop_guard_rss() -> Option<usize> {
        Some(W9B_RSS.load(Ordering::SeqCst))
    }
    fn backstop_guard_in_use() -> Option<usize> {
        Some(W9B_IN_USE.load(Ordering::SeqCst))
    }

    /// A resident set at the backstop that no purge brings down (measured:
    /// a 20 MB ceiling under the process's own footprint) clears the caches
    /// as the rss basis does, instead of refusing every statement while the
    /// caches stay.
    #[test]
    fn the_backstop_clears_caches_when_a_purge_does_not_help() {
        let max = 1usize << 30;
        W9B_IN_USE.store(max / 10, Ordering::SeqCst);
        W9B_RSS.store(max / 100 * 90, Ordering::SeqCst);
        let governor =
            MemoryGovernor::new(max).with_samplers(backstop_guard_rss, backstop_guard_in_use);
        // Resident over the reclaim threshold, under the backstop: purge
        // only, the caches stay.
        let _ = governor.reclaim_if_needed();
        assert_eq!(
            governor.reclaim_events(),
            0,
            "purge only under the backstop"
        );
        // Resident at 110% of the ceiling, in use at 10%: a full reclaim.
        W9B_RSS.store(max + max / 10, Ordering::SeqCst);
        // The watchdog samples first, then asks whether a pass is due.
        assert_eq!(governor.sample(), Some(max + max / 10));
        assert!(governor.reclaim_job_due(max / 10));
        let _ = governor.reclaim_if_needed();
        assert_eq!(governor.reclaim_events(), 1, "the caches were cleared");
    }

    /// Over the ceiling only the statement holding the most working memory
    /// stops; after the grace any probing statement does.
    #[test]
    fn only_the_largest_holder_stops_at_the_ceiling() {
        let max = 1usize << 30;
        W9V_RSS.store(max / 10, Ordering::SeqCst);
        W9V_IN_USE.store(max / 10, Ordering::SeqCst);
        let mut governor =
            MemoryGovernor::new(max).with_samplers(vector_guard_rss, vector_guard_in_use);
        // As if up for a while, so the grace below can be back-dated.
        if let Some(earlier) = Instant::now().checked_sub(Duration::from_secs(60)) {
            governor.created_at = earlier;
        }
        let governor = Arc::new(governor);
        let large = governor.query_budget().expect("budget");
        let small = governor.query_budget().expect("budget");
        large.charge(100 << 20).expect("under the ceiling");
        small.charge(1 << 20).expect("under the ceiling");
        let cell = |budget: &Arc<namidb_query::QueryMemoryBudget>| {
            let cell = std::sync::OnceLock::new();
            let _ = cell.set(Arc::downgrade(budget));
            cell
        };
        let (large_me, small_me) = (cell(&large), cell(&small));
        assert!(governor.probe_running_query(&small_me).is_none());

        // In use over the ceiling (resident above it too).
        W9V_IN_USE.store(max + 1, Ordering::SeqCst);
        W9V_RSS.store(max + (max / 20), Ordering::SeqCst);
        assert!(
            governor.probe_running_query(&small_me).is_none(),
            "a smaller holder keeps running"
        );
        let stopped = governor
            .probe_running_query(&large_me)
            .expect("the largest stops");
        assert_eq!(stopped, (max + 1, max));
        assert_eq!(governor.stops_by_basis()[PressureBasis::InUse.index()].1, 1);

        // Past the grace the smaller one stops too.
        let past = governor
            .millis_since_created()
            .saturating_sub(VICTIM_GRACE.as_millis() as u64 + 1)
            .max(1);
        governor.over_since_millis.store(past, Ordering::SeqCst);
        assert!(governor.probe_running_query(&small_me).is_some());

        // Back under: the episode ends.
        W9V_IN_USE.store(max / 10, Ordering::SeqCst);
        W9V_RSS.store(max / 10, Ordering::SeqCst);
        assert!(governor.probe_running_query(&small_me).is_none());
        assert_eq!(governor.over_since_millis.load(Ordering::SeqCst), 0);
        drop(small);
        assert!(
            governor.probe_running_query(&small_me).is_none(),
            "a finished statement's cell is harmless"
        );
    }

    #[test]
    fn guard_basis_parses_and_refuses_junk() {
        assert_eq!(parse_guard_basis(None), Ok(GuardBasis::InUse));
        assert_eq!(parse_guard_basis(Some(" ")), Ok(GuardBasis::InUse));
        assert_eq!(parse_guard_basis(Some("IN_USE")), Ok(GuardBasis::InUse));
        assert_eq!(parse_guard_basis(Some("rss")), Ok(GuardBasis::Rss));
        assert!(parse_guard_basis(Some("heap")).is_err());
    }

    /// Small-plan defaults apply below 8 GiB with a ceiling, and the
    /// switch turns them off.
    #[test]
    fn small_plan_defaults_apply_under_eight_gibibytes() {
        let gib = 1usize << 30;
        assert!(!small_plan_with(0, true), "no ceiling");
        assert!(small_plan_with(6 * gib, true));
        assert!(!small_plan_with(8 * gib, true));
        assert!(!small_plan_with(6 * gib, false), "switched off");
        if small_plan_enabled() {
            assert_eq!(reclaim_percent_for(6 * gib), 85);
            assert_eq!(reclaim_percent_for(64 * gib), 90);
            // The 3.7 per-query budget on every plan.
            assert_eq!(auto_query_memory_percent(6 * gib), 50);
            assert_eq!(auto_query_memory_percent(64 * gib), 50);
            // 3.7.0's keep-alive on every plan.
            assert_eq!(runtime_thread_keep_alive(6 * gib), Duration::from_secs(60));
            assert_eq!(runtime_thread_keep_alive(64 * gib), Duration::from_secs(60));
            assert_eq!(prompt_in_use_percent_with(None, 6 * gib), 40);
            assert_eq!(prompt_in_use_percent_with(None, 64 * gib), 0);
            // Huge pages off from the start under a 2 GiB ceiling, off in
            // prompt-return mode from 2 GiB to 8 GiB, and never over an
            // operator's MIMALLOC_ALLOW_THP.
            assert!(transparent_huge_pages_off(gib / 5 * 4, false));
            assert!(transparent_huge_pages_off(1_717_986_918, false));
            assert!(!transparent_huge_pages_off(gib / 5 * 4, true));
            assert!(!transparent_huge_pages_follow_prompt(gib / 5 * 4, false));
            assert!(!transparent_huge_pages_off(3_435_973_836, false));
            assert!(transparent_huge_pages_follow_prompt(3_435_973_836, false));
            assert!(transparent_huge_pages_follow_prompt(6 * gib, false));
            assert!(!transparent_huge_pages_follow_prompt(6 * gib, true));
            assert!(!transparent_huge_pages_off(64 * gib, false));
            assert!(!transparent_huge_pages_follow_prompt(64 * gib, false));
            assert!(!transparent_huge_pages_off(0, false), "no ceiling");
            assert!(!transparent_huge_pages_follow_prompt(0, false));
            // The dp-agent's plans keep their 3.7.0 budgets (Free, Pro,
            // Scale ceilings: 80% of the container).
            for (ceiling, budget) in [
                (429_496_728usize, 214_748_364usize),
                (1_717_986_918, 858_993_459),
                (6_871_947_673, 3_435_973_836),
            ] {
                assert_eq!(
                    resolve_query_memory_max_bytes_with("auto", ceiling, None).unwrap(),
                    budget
                );
            }
            let governor = MemoryGovernor::new(6 * gib);
            assert_eq!(governor.reclaim_bytes(), percent(6 * gib, 85));
            assert_eq!(governor.query_memory_max_bytes(), percent(6 * gib, 50));
        }
        // Pool floor: small plans need at most 64 MiB (and a sixteenth).
        let pool = percent(6 * gib, 75);
        let per = percent(6 * gib, 50);
        assert_eq!(pool_admission_floor(per, pool, true), 64 << 20);
        assert_eq!(pool_admission_floor(per, pool, false), per / 8);
        assert_eq!(pool_admission_floor(16 << 20, 64 << 20, true), 2 << 20);
        assert_eq!(pool_admission_floor(16 << 20, 64 << 20, false), 2 << 20);
        assert_eq!(pool_admission_floor(64 << 20, 64 << 20, true), 4 << 20);
    }

    /// Prompt return by the memory in use: from 40% of the ceiling in use,
    /// then while 25% is in use and resident memory reached 60% of the
    /// ceiling within the last minute. A 410 MiB engine reading with its
    /// cache full (31% in use; in prompt-return mode 45-55% resident,
    /// 75-80% without) entered the mode while its cache filled and, with
    /// 3.8.0 release candidates (30% in use, until under 25%), never left
    /// it: a blob-scanning read took 1.6-1.8x 3.7.0's time. It now leaves
    /// a minute after its resident set settles, and only 3.7.0's rule (80%
    /// resident, until under 75%) takes it back. A 1 GiB engine under a
    /// sustained vector write load (36-70% in use, its resident set
    /// swinging between 45% and 95%) stays in the mode.
    #[test]
    fn prompt_return_by_the_memory_in_use_ends_once_resident_memory_settles() {
        let max = 429_496_728usize;
        let pct = prompt_in_use_percent_with(None, max);
        if small_plan_enabled() {
            assert_eq!(pct, 40);
        }
        assert_eq!(prompt_in_use_percent_with(Some(0), max), 0, "0 = off");
        assert_eq!(prompt_in_use_percent_with(Some(30), 64 << 30), 30);
        assert_eq!(prompt_in_use_percent_with(None, 0), 0, "no ceiling");
        let rule = 40;
        let next = allocator_pressure_next_with;
        let at = |share| percent(max, share);
        use Prompt::{InUse, Off, Resident};
        // The cache fill: 70% in use.
        assert_eq!(next(Off, max, at(83), Some(at(70)), rule, true), InUse);
        // Steady reads: 31% in use, resident 46% in the mode; it lasts
        // while a sample reached 60% within the minute...
        assert_eq!(next(InUse, max, at(46), Some(at(31)), rule, true), InUse);
        // ...and ends after a minute without one.
        assert_eq!(next(InUse, max, at(46), Some(at(31)), rule, false), Off);
        // Without the mode the same engine holds 75-80% resident: 31% in
        // use does not start it, 80% resident does (3.7.0's rule), and
        // that ends under 75% whatever is in use.
        assert_eq!(next(Off, max, at(79), Some(at(31)), rule, true), Off);
        assert_eq!(next(Off, max, at(80), Some(at(31)), rule, true), Resident);
        assert_eq!(
            next(Resident, max, at(75), Some(at(31)), rule, true),
            Resident
        );
        assert_eq!(next(Resident, max, at(46), Some(at(31)), rule, true), Off);
        // In use under the hysteresis ends it; resident memory still over
        // 75% keeps it under 3.7.0's rule.
        assert_eq!(next(InUse, max, at(46), Some(at(25) - 1), rule, true), Off);
        assert_eq!(next(InUse, max, at(46), Some(at(25)), rule, true), InUse);
        assert_eq!(
            next(InUse, max, at(76), Some(at(25) - 1), rule, false),
            Resident
        );
        // 40% in use starts it from any mode.
        assert_eq!(
            next(Resident, max, at(76), Some(at(40)), rule, false),
            InUse
        );
        assert_eq!(next(Off, max, at(30), Some(at(40) - 1), rule, false), Off);
        // Without the memory in use (rss basis) or with the rule off: the
        // resident rule alone, as 3.7.0.
        assert_eq!(next(Off, max, at(79), None, rule, true), Off);
        assert_eq!(next(Off, max, at(79), Some(max), 0, true), Off);
        assert_eq!(next(Off, max, at(80), None, 0, false), Resident);
        assert_eq!(next(InUse, max, at(74), Some(max), 0, true), Off);
        // A 1 GiB engine's write load (samples: 47% in use at 65%
        // resident, 36% at 57%).
        let w = 858_993_459usize;
        let mib = 1usize << 20;
        assert_eq!(next(Off, w, 532 * mib, Some(385 * mib), rule, true), InUse);
        assert_eq!(
            next(InUse, w, 465 * mib, Some(295 * mib), rule, true),
            InUse
        );
        // The window: 60 s after the last sample near the ceiling.
        assert!(near_within_window(1_000, 61_000));
        assert!(!near_within_window(1_000, 61_001));
        assert!(!near_within_window(0, 10), "never near");
    }

    /// In prompt-return mode a busy retained purge also reaches the idle
    /// blocking threads (they keep the pages they and other threads freed
    /// for them until they run again or exit, up to the 60 s keep-alive),
    /// with fewer tasks than idle threads so that the runtime starts none;
    /// outside it only the idle purge does, as before.
    #[test]
    fn a_busy_purge_sweeps_idle_threads_only_in_prompt_return_mode() {
        assert_eq!(sweep_for(PurgeTrigger::Idle, false), Sweep::Idle);
        assert_eq!(sweep_for(PurgeTrigger::Idle, true), Sweep::Idle);
        assert_eq!(sweep_for(PurgeTrigger::Retained, true), Sweep::Busy);
        assert_eq!(sweep_for(PurgeTrigger::Retained, false), Sweep::None);
        assert_eq!(sweep_for(PurgeTrigger::Reclaim, true), Sweep::None);
        assert_eq!(sweep_for(PurgeTrigger::Probe, true), Sweep::None);
        // 36 threads, 3 statements running: the purging thread, 3 and 4
        // spare are left alone.
        assert_eq!(busy_sweep_tasks(36, 3), 28);
        assert_eq!(busy_sweep_tasks(6, 3), 0);
        assert_eq!(busy_sweep_tasks(0, 0), 0);
    }

    /// A sweep while statements run starts no runtime thread: a pool of
    /// idle blocking threads keeps its size across many sweeps.
    #[test]
    fn a_busy_sweep_does_not_grow_the_blocking_pool() {
        if !crate::test_process::run_in_own_process(
            module_path!(),
            "a_busy_sweep_does_not_grow_the_blocking_pool",
        ) {
            return;
        }
        let rt = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(1)
            .thread_keep_alive(Duration::from_secs(60))
            .on_thread_start(on_runtime_thread_start)
            .on_thread_stop(on_runtime_thread_stop)
            .enable_all()
            .build()
            .unwrap();
        set_runtime_workers(1);
        rt.block_on(async {
            // Sixteen blocking threads; then four of them stay busy (four
            // running statements) while the others are idle.
            let start = Arc::new(std::sync::Barrier::new(16));
            let (release, busy_until) = std::sync::mpsc::channel::<()>();
            let busy_until = Arc::new(Mutex::new(busy_until));
            let mut busy = Vec::new();
            let mut done = Vec::new();
            for i in 0..16 {
                let start = Arc::clone(&start);
                let busy_until = Arc::clone(&busy_until);
                let task = tokio::task::spawn_blocking(move || {
                    start.wait();
                    if i < 4 {
                        let _ = busy_until.lock().unwrap().recv();
                    }
                });
                if i < 4 {
                    busy.push(task);
                } else {
                    done.push(task);
                }
            }
            for task in done {
                task.await.unwrap();
            }
            let before = blocking_threads_alive();
            assert!(before >= 16, "{before}");
            for _ in 0..50 {
                tokio::task::spawn_blocking(|| {
                    global_purge(PurgeTrigger::Retained, false);
                    sweep_idle_runtime_threads_while_busy(4);
                })
                .await
                .unwrap();
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
            assert_eq!(blocking_threads_alive(), before, "the pool grew");
            for _ in 0..4 {
                release.send(()).unwrap();
            }
            for task in busy {
                task.await.unwrap();
            }
        });
    }

    /// A threshold of 5 % or less still ends prompt return once nothing is
    /// in use and resident memory is low (the hysteresis must not reach 0).
    #[test]
    fn a_low_in_use_threshold_still_ends_prompt_return() {
        let max = 921usize << 20;
        for pct in [1usize, 3, 5] {
            assert!(
                !allocator_pressure_next_with(Prompt::InUse, max, 0, Some(0), pct, true).on(),
                "prompt return never ends with NAMIDB_ALLOCATOR_PROMPT_IN_USE_PERCENT={pct}"
            );
        }
    }

    /// A 9 GiB engine holding 2 GiB resident with 0.5 GiB in use (the rest
    /// in huge pages no purge returns) is far from its ceiling: the watchdog
    /// starts no busy purge. Before, it purged every 5 s for as long as it
    /// stayed in that state (118 purges in 600 s idle), each returning
    /// nothing.
    #[test]
    fn a_large_engine_far_from_its_ceiling_starts_no_busy_purge() {
        // Reads process-global state (the purge clock, the allocator mode):
        // runs alone in a process of its own.
        if !crate::test_process::run_in_own_process(
            module_path!(),
            "a_large_engine_far_from_its_ceiling_starts_no_busy_purge",
        ) {
            return;
        }
        fn rss() -> Option<usize> {
            Some(2 << 30)
        }
        fn in_use() -> Option<usize> {
            Some(512 << 20)
        }
        // A 921 MiB engine serving reads: 260 MiB resident, 130 MiB in use
        // (the retained 130 MiB is what the next read reuses).
        fn small_rss() -> Option<usize> {
            Some(260 << 20)
        }
        fn small_in_use() -> Option<usize> {
            Some(130 << 20)
        }
        // (Ticks inside the small plan's 2 s idle delay: the once-per-idle
        // purge is not what this checks.)
        for (governor, ticks) in [
            (
                MemoryGovernor::new(9 << 30).with_samplers(rss, in_use),
                30u64,
            ),
            (
                MemoryGovernor::new(921 << 20).with_samplers(small_rss, small_in_use),
                4,
            ),
        ] {
            let mut idle = IdlePurge::default();
            let t0 = Instant::now();
            for tick in 0..ticks {
                governor.sample_guard();
                let now = t0 + Duration::from_millis(500 * tick);
                assert_eq!(
                    governor.background_purge_due(&mut idle, now),
                    None,
                    "ceiling {} tick {tick}",
                    governor.max_bytes
                );
            }
        }
    }

    /// The busy retained purge runs only in prompt-return mode: far from the
    /// ceiling it made reads fault their memory in again, and on a large
    /// idle plan with huge-page-backed retained memory it fired every 5 s
    /// and returned nothing.
    #[test]
    fn the_busy_retained_purge_waits_for_prompt_return() {
        assert_eq!(busy_retained_percent(false, 10), 0);
        assert_eq!(busy_retained_percent(true, 10), 10);
        assert_eq!(busy_retained_percent(true, 0), 0, "0 = off");
        // Through the watchdog's decision: retained memory far over the
        // share, but not in prompt-return mode, starts no busy purge.
        let max = 9usize << 30;
        let mut idle = IdlePurge::default();
        let now = Instant::now();
        let retained = percent(max, 17);
        for tick in 0..20u64 {
            let at = now + Duration::from_millis(500 * tick);
            assert_eq!(
                idle.next(
                    at,
                    1,
                    retained,
                    max,
                    Duration::ZERO,
                    busy_retained_percent(false, 10)
                ),
                None
            );
        }
    }

    /// The watchdog's idle purge runs once per idle period after the idle
    /// delay, only with enough retained; activity re-arms it.
    #[test]
    fn idle_purges_run_once_per_idle_period() {
        let max = 4usize << 30;
        let idle_after = Duration::from_secs(2);
        let mut idle = IdlePurge::default();
        let t0 = Instant::now();
        let big = 512usize << 20;
        // The retained trigger is off here (0%), so only idle can fire.
        assert_eq!(idle.next(t0, 3, big, max, idle_after, 0), None, "busy");
        assert_eq!(idle.next(t0, 0, big, max, idle_after, 0), None, "just idle");
        let later = t0 + Duration::from_millis(2_100);
        assert_eq!(
            idle.next(later, 0, 1 << 20, max, idle_after, 0),
            None,
            "too little retained"
        );
        assert_eq!(
            idle.next(later, 0, big, max, idle_after, 0),
            Some(PurgeTrigger::Idle)
        );
        assert_eq!(
            idle.next(later + Duration::from_secs(5), 0, big, max, idle_after, 0),
            None,
            "once per idle period"
        );
        assert_eq!(
            idle.next(later, 1, big, max, idle_after, 0),
            None,
            "activity"
        );
        let again = later + Duration::from_secs(10);
        assert_eq!(idle.next(again, 0, big, max, idle_after, 0), None);
        assert_eq!(
            idle.next(again + idle_after, 0, big, max, idle_after, 0),
            Some(PurgeTrigger::Idle),
            "re-armed by activity"
        );
        assert_eq!(
            IdlePurge::default().next(again, 0, big, max, Duration::ZERO, 0),
            None,
            "idle purge off"
        );
    }

    /// Steady short statements keep the idle purge from firing but do not
    /// hold back the busy purge: with a fifth of a small ceiling retained,
    /// the retained purge runs while statements keep starting; once they
    /// stop, the idle purge fires after the idle delay.
    #[test]
    fn steady_short_statements_still_get_the_retained_purge_and_idle_after() {
        // The process-wide purge clock decides `purge_due`: own process.
        if !crate::test_process::run_in_own_process(
            module_path!(),
            "steady_short_statements_still_get_the_retained_purge_and_idle_after",
        ) {
            return;
        }
        let max = 1usize << 30;
        let idle_after = purge_idle_with(None, max);
        assert_eq!(
            idle_after, DEFAULT_PURGE_IDLE,
            "a 1 GiB ceiling is a small plan"
        );
        let retained = percent(max, 20);
        let mut idle = IdlePurge::default();
        let mut started = 0u64;
        let t0 = Instant::now();
        // First tick: the registry count is seen once, nothing to compare.
        assert!(!idle.started_since_last_tick(Some(started)));
        let mut triggers = Vec::new();
        // A short statement between every two ticks for 10 s.
        for tick in 1..=20u64 {
            started += 1;
            let running = usize::from(idle.started_since_last_tick(Some(started)));
            assert_eq!(running, 1, "tick {tick}");
            let now = t0 + Duration::from_millis(500 * tick);
            if let Some(trigger) = idle.next(now, running, retained, max, idle_after, 10) {
                triggers.push(trigger);
            }
        }
        assert!(
            triggers.first() == Some(&PurgeTrigger::Retained)
                && triggers.iter().all(|t| *t == PurgeTrigger::Retained),
            "{triggers:?}"
        );
        // Traffic stops: no new statement, idle after the delay (the
        // retained trigger is left out here: 0%).
        let stop = t0 + Duration::from_millis(500 * 21);
        assert!(!idle.started_since_last_tick(Some(started)));
        assert_eq!(idle.next(stop, 0, retained, max, idle_after, 0), None);
        assert_eq!(
            idle.next(stop + idle_after, 0, retained, max, idle_after, 0),
            Some(PurgeTrigger::Idle)
        );
    }

    /// A statement that starts and ends between two ticks keeps the
    /// process out of idle, and the idle purge is a small-plan default.
    #[test]
    fn short_statements_between_ticks_are_activity_and_idle_purge_is_small_plan_only() {
        let mut idle = IdlePurge::default();
        assert!(!idle.started_since_last_tick(None));
        assert!(!idle.started_since_last_tick(Some(5)), "first tick");
        assert!(!idle.started_since_last_tick(Some(5)), "nothing new");
        assert!(idle.started_since_last_tick(Some(6)), "one started");
        assert!(!idle.started_since_last_tick(Some(6)));
        let max = 4usize << 30;
        let idle_after = Duration::from_secs(2);
        let big = 512usize << 20;
        let t0 = Instant::now();
        let mut idle = IdlePurge::default();
        let mut started = 0u64;
        // A short statement between every two ticks for 10 s: never idle.
        for tick in 0..20u64 {
            started += 1;
            let now = t0 + Duration::from_millis(500 * tick);
            let running = usize::from(idle.started_since_last_tick(Some(started)));
            if tick > 0 {
                assert_eq!(
                    idle.next(now, running, big, max, idle_after, 0),
                    None,
                    "tick {tick}"
                );
            }
        }
        assert_eq!(purge_idle_with(None, 4 << 30), DEFAULT_PURGE_IDLE);
        assert_eq!(purge_idle_with(None, 30 << 30), Duration::ZERO);
        assert_eq!(purge_idle_with(None, 0), Duration::ZERO);
        let set = Some(Duration::from_millis(500));
        assert_eq!(purge_idle_with(set, 30 << 30), Duration::from_millis(500));
    }

    #[test]
    fn rss_parts_parse_anon_and_shared() {
        let status = "Name:\tnamidb\nVmRSS:\t  900000 kB\nRssAnon:\t  300000 kB\n\
                      RssFile:\t  590000 kB\nRssShmem:\t   10000 kB\n";
        assert_eq!(
            parse_rss_parts(status),
            Some((300_000 * 1024, 10_000 * 1024))
        );
        assert_eq!(parse_rss_parts("VmRSS:\t1 kB\n"), None, "old kernels");
        assert_eq!(
            parse_rss_parts("RssAnon:\t2 kB\n"),
            Some((2048, 0)),
            "no shared line"
        );
    }

    /// A purge bumps the epoch; a thread collects once per epoch.
    #[test]
    fn a_thread_collects_once_per_purge_epoch() {
        // Process-wide epoch and hook: own process.
        if !crate::test_process::run_in_own_process(
            module_path!(),
            "a_thread_collects_once_per_purge_epoch",
        ) {
            return;
        }
        static COLLECTS: AtomicU64 = AtomicU64::new(0);
        fn reclaim() {
            COLLECTS.fetch_add(1, Ordering::SeqCst);
        }
        set_allocator_reclaim(reclaim);
        assert!(!collect_if_purged(), "no purge yet");
        global_purge(PurgeTrigger::Idle, true);
        let after_purge = COLLECTS.load(Ordering::SeqCst);
        assert_eq!(after_purge, 1, "the purging thread collected");
        assert!(!collect_if_purged(), "the purging thread is current");
        let other = std::thread::spawn(|| (collect_if_purged(), collect_if_purged()));
        assert_eq!(other.join().unwrap(), (true, false));
        assert_eq!(COLLECTS.load(Ordering::SeqCst), 2);
        assert_eq!(purges(PurgeTrigger::Idle), 1);
        assert!(purge_thread_work().0 >= 1);
        // Rate limit: a purge just ran.
        assert!(!purge_due_peek(true));
    }
}
