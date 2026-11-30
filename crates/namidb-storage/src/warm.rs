//! Open-time warm-up controls: how a namespace's read metadata is warmed
//! after it opens, and how that warm-up stays out of the way of statements.
//!
//! When a namespace opens, a background task
//! ([`crate::read::Snapshot::prefetch_read_metadata`]) reads what its first
//! queries would otherwise fetch one round trip at a time. It runs in two
//! phases:
//!
//! - **Phase 1**, small and on the first query's critical path: node SST
//!   footers, edge readers, search index footers. It runs at full speed.
//! - **Phase 2**, bulk tiers: vector code blocks and full-text dictionaries,
//!   document tables and posting heads, often hundreds of MB. It runs inside
//!   [`background_scope`]. Inside that scope each bulk read (one span of at
//!   most [`WARM_SPAN_BYTES`]) first calls [`yield_to_foreground`], which
//!   waits while statements are running or queued
//!   ([`crate::load::foreground_statements`]), for at most
//!   [`max_defer`] per span so the warm-up always finishes. Spans go out one
//!   at a time instead of four.
//!
//! Every behaviour here has an environment switch back to 3.5.4:
//!
//! | Variable | Default | 3.5.4 |
//! |---|---|---|
//! | `NAMIDB_WARM_YIELD` | on | `0`: no yielding, four spans in flight |
//! | `NAMIDB_WARM_YIELD_MAX_DEFER_MS` | 2000 | (n/a) |
//! | `NAMIDB_WARM_OPEN_YIELD` | off (3.6 r3; `1` yields at open too, 3.6.0-rc3) | off: the open-time warm-up does not yield |
//! | `NAMIDB_PREFETCH_NODE_FANOUT` | 8 | `1`: node footers one at a time |
//! | `NAMIDB_TEXT_SEGMENT_OPEN` | `fanout` | `serial` |
//! | `NAMIDB_TEXT_READER_CACHE` | on | `0`: reopen every segment per statement |
//! | `NAMIDB_TEXT_PREFETCH` | `partial` | `legacy`: all-or-nothing metadata, block-at-a-time head walk |
//! | `NAMIDB_TEXT_PREFIX_EXPAND` | `batched` | `serial` |
//!
//! The counters below are exported on `/v0/metrics` by the server.

use std::future::Future;
use std::sync::atomic::{AtomicU64, AtomicU8, Ordering};
use std::sync::OnceLock;
use std::time::{Duration, Instant};

/// Env knob for [`yield_enabled`].
pub const WARM_YIELD_ENV: &str = "NAMIDB_WARM_YIELD";
/// Env knob for [`open_warm_yields`].
pub const WARM_OPEN_YIELD_ENV: &str = "NAMIDB_WARM_OPEN_YIELD";
/// Env knob for [`max_defer`], in milliseconds.
pub const WARM_YIELD_MAX_DEFER_ENV: &str = "NAMIDB_WARM_YIELD_MAX_DEFER_MS";
/// Env knob for [`node_prefetch_fanout`].
pub const PREFETCH_NODE_FANOUT_ENV: &str = "NAMIDB_PREFETCH_NODE_FANOUT";
/// Env knob for [`text_segment_open_fanout`].
pub const TEXT_SEGMENT_OPEN_ENV: &str = "NAMIDB_TEXT_SEGMENT_OPEN";
/// Env knob for [`text_reader_cache_enabled`].
pub const TEXT_READER_CACHE_ENV: &str = "NAMIDB_TEXT_READER_CACHE";
/// Env knob for [`text_prefetch_partial`].
pub const TEXT_PREFETCH_ENV: &str = "NAMIDB_TEXT_PREFETCH";
/// Env knob for [`text_prefix_expand_batched`].
pub const TEXT_PREFIX_EXPAND_ENV: &str = "NAMIDB_TEXT_PREFIX_EXPAND";

/// Default longest wait of one phase-2 span for statements to finish.
pub const DEFAULT_MAX_DEFER: Duration = Duration::from_millis(2_000);
/// Longest configurable wait per span.
const MAX_MAX_DEFER: Duration = Duration::from_secs(60);
/// How often a deferred span looks at the statement count again.
pub const YIELD_POLL: Duration = Duration::from_millis(20);
/// Bytes of one phase-2 bulk read: the span the range cache reads in one
/// request.
pub const WARM_SPAN_BYTES: u64 = 8 * 1024 * 1024;
/// Spans in flight for a phase-2 read without yielding (3.5.4).
pub const LEGACY_WARM_PARALLEL_SPANS: usize = 4;
/// Default node SST footer reads in flight while warming.
pub const DEFAULT_NODE_PREFETCH_FANOUT: usize = 8;

fn env_off(raw: Option<&str>) -> bool {
    matches!(
        raw.map(|value| value.trim().to_ascii_lowercase())
            .as_deref(),
        Some("0" | "false" | "off" | "no")
    )
}

fn env_is(raw: Option<&str>, legacy: &str) -> bool {
    raw.map(|value| value.trim().eq_ignore_ascii_case(legacy))
        .unwrap_or(false)
}

fn env(name: &str) -> Option<String> {
    std::env::var(name).ok()
}

/// Test override for [`yield_enabled`]: 0 none, 1 on, 2 off.
static YIELD_OVERRIDE: AtomicU8 = AtomicU8::new(0);

/// Whether phase-2 reads yield to statements (`NAMIDB_WARM_YIELD`).
pub fn yield_enabled() -> bool {
    match YIELD_OVERRIDE.load(Ordering::Relaxed) {
        1 => return true,
        2 => return false,
        _ => {}
    }
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| !env_off(env(WARM_YIELD_ENV).as_deref()))
}

/// Test override for [`open_warm_yields`]: 0 none, 1 on, 2 off.
static OPEN_YIELD_OVERRIDE: AtomicU8 = AtomicU8::new(0);

/// Whether the OPEN-TIME warm-up's bulk tiers run inside
/// [`background_scope`] and so yield to statements
/// (`NAMIDB_WARM_OPEN_YIELD=1`, 3.6.0-rc3). Off by default since 3.6 r3
/// (ab2-01): the bulk tiers (vector codes, full-text metadata) are exactly
/// what the first search statements after an open read, so deferring them
/// while statements run made each of those statements fetch its blocks
/// itself, one dependent round at a time. On the 386k-row gate store the
/// warm-up took 65-71 s instead of 17 s (60 s of it deferred), and a cold
/// filtered vector search fetched 95 MB in 2,348 requests where 3.5.5
/// found its codes warmed. With it off the open-time warm-up is 3.5.5's:
/// four spans in flight, no waiting. The published-state warm-up
/// (`crate::warm_published`) still yields per [`yield_enabled`].
pub fn open_warm_yields() -> bool {
    match OPEN_YIELD_OVERRIDE.load(Ordering::Relaxed) {
        1 => return true,
        2 => return false,
        _ => {}
    }
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        matches!(
            env(WARM_OPEN_YIELD_ENV)
                .map(|value| value.trim().to_ascii_lowercase())
                .as_deref(),
            Some("1" | "true" | "on" | "yes")
        )
    })
}

/// Force [`open_warm_yields`] in tests (`None` restores the environment).
pub fn set_open_warm_yields_for_tests(enabled: Option<bool>) {
    let value = match enabled {
        None => 0,
        Some(true) => 1,
        Some(false) => 2,
    };
    OPEN_YIELD_OVERRIDE.store(value, Ordering::Relaxed);
}

/// Run the open-time warm-up's bulk tiers: inside [`background_scope`]
/// with `NAMIDB_WARM_OPEN_YIELD=1`, else directly (3.5.5: no yielding).
pub async fn open_bulk_scope<F: Future>(work: F) -> F::Output {
    if open_warm_yields() {
        background_scope(work).await
    } else {
        work.await
    }
}

/// Force [`yield_enabled`] in tests (`None` restores the environment).
pub fn set_yield_enabled_for_tests(enabled: Option<bool>) {
    let value = match enabled {
        None => 0,
        Some(true) => 1,
        Some(false) => 2,
    };
    YIELD_OVERRIDE.store(value, Ordering::Relaxed);
}

/// Test override for [`max_defer`] in milliseconds; `u64::MAX` means none.
static MAX_DEFER_OVERRIDE_MS: AtomicU64 = AtomicU64::new(u64::MAX);

/// Longest wait of one phase-2 span (`NAMIDB_WARM_YIELD_MAX_DEFER_MS`).
pub fn max_defer() -> Duration {
    let forced = MAX_DEFER_OVERRIDE_MS.load(Ordering::Relaxed);
    if forced != u64::MAX {
        return Duration::from_millis(forced);
    }
    static DEFER: OnceLock<Duration> = OnceLock::new();
    *DEFER.get_or_init(|| parse_max_defer(env(WARM_YIELD_MAX_DEFER_ENV).as_deref()))
}

fn parse_max_defer(raw: Option<&str>) -> Duration {
    raw.and_then(|value| value.trim().parse::<u64>().ok())
        .map(Duration::from_millis)
        .map(|value| value.min(MAX_MAX_DEFER))
        .unwrap_or(DEFAULT_MAX_DEFER)
}

/// Force [`max_defer`] in tests (`None` restores the environment).
pub fn set_max_defer_for_tests(defer: Option<Duration>) {
    MAX_DEFER_OVERRIDE_MS.store(
        defer.map_or(u64::MAX, |value| value.as_millis() as u64),
        Ordering::Relaxed,
    );
}

/// Node SST footer reads in flight while warming
/// (`NAMIDB_PREFETCH_NODE_FANOUT`, 1..=64; 1 is the 3.5.4 serial loop).
pub fn node_prefetch_fanout() -> usize {
    static FANOUT: OnceLock<usize> = OnceLock::new();
    *FANOUT.get_or_init(|| parse_fanout(env(PREFETCH_NODE_FANOUT_ENV).as_deref()))
}

fn parse_fanout(raw: Option<&str>) -> usize {
    raw.and_then(|value| value.trim().parse::<usize>().ok())
        .filter(|value| *value > 0)
        .map(|value| value.min(64))
        .unwrap_or(DEFAULT_NODE_PREFETCH_FANOUT)
}

/// Whether a full-text generation opens its segments concurrently and
/// overlaps them with the barrier check (`NAMIDB_TEXT_SEGMENT_OPEN`, any
/// value but `serial`).
pub fn text_segment_open_fanout() -> bool {
    static FANOUT: OnceLock<bool> = OnceLock::new();
    *FANOUT.get_or_init(|| !env_is(env(TEXT_SEGMENT_OPEN_ENV).as_deref(), "serial"))
}

/// Whether opened FT4 segment readers are kept across statements
/// (`NAMIDB_TEXT_READER_CACHE`).
pub fn text_reader_cache_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| !env_off(env(TEXT_READER_CACHE_ENV).as_deref()))
}

/// Whether the FT4 open-time warm-up is partial (dictionary first, then
/// version pages, then the document table, each when it fits) with a
/// chunked, bounded posting-head walk, instead of the 3.5.4 all-or-nothing
/// metadata read and block-at-a-time head walk (`NAMIDB_TEXT_PREFETCH`, any
/// value but `legacy`).
pub fn text_prefetch_partial() -> bool {
    static PARTIAL: OnceLock<bool> = OnceLock::new();
    *PARTIAL.get_or_init(|| !env_is(env(TEXT_PREFETCH_ENV).as_deref(), "legacy"))
}

/// Whether FT4 prefix expansion reads its candidate dictionary blocks in
/// one coalesced read (`NAMIDB_TEXT_PREFIX_EXPAND`, any value but `serial`).
pub fn text_prefix_expand_batched() -> bool {
    static BATCHED: OnceLock<bool> = OnceLock::new();
    *BATCHED.get_or_init(|| !env_is(env(TEXT_PREFIX_EXPAND_ENV).as_deref(), "serial"))
}

tokio::task_local! {
    static BACKGROUND: ();
}

/// Run `work` as phase-2 warm-up: bulk reads inside it yield to statements
/// (see the module docs). Only the task that awaits the returned future is
/// in the scope, not tasks it spawns.
pub async fn background_scope<F: Future>(work: F) -> F::Output {
    BACKGROUND.scope((), work).await
}

/// Whether the current task runs inside [`background_scope`] with yielding
/// on.
pub fn in_background_scope() -> bool {
    yield_enabled() && BACKGROUND.try_with(|_| ()).is_ok()
}

/// Statements a phase-2 span waits for.
fn foreground() -> usize {
    let count = crate::load::foreground_statements();
    #[cfg(test)]
    let count = count + TEST_FOREGROUND.load(Ordering::Relaxed);
    count
}

/// Unit tests stand in for statements with this instead of
/// [`crate::load::AdmittedRead`], whose process-wide count other tests
/// assert exactly.
#[cfg(test)]
pub(crate) static TEST_FOREGROUND: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

/// RAII stand-in for a running statement in unit tests.
#[cfg(test)]
#[derive(Debug)]
pub(crate) struct TestStatement(());

#[cfg(test)]
impl TestStatement {
    pub(crate) fn enter() -> Self {
        TEST_FOREGROUND.fetch_add(1, Ordering::Relaxed);
        Self(())
    }
}

#[cfg(test)]
impl Drop for TestStatement {
    fn drop(&mut self) {
        TEST_FOREGROUND.fetch_sub(1, Ordering::Relaxed);
    }
}

static SPANS_DEFERRED: AtomicU64 = AtomicU64::new(0);
static SPANS_EXPIRED: AtomicU64 = AtomicU64::new(0);
static SPANS_IMMEDIATE: AtomicU64 = AtomicU64::new(0);
static DEFERRED_MICROS: AtomicU64 = AtomicU64::new(0);

/// Inside [`background_scope`], wait while any statement runs or waits for
/// admission, polling every [`YIELD_POLL`] for at most [`max_defer`].
/// Returns how long it waited. Outside the scope (or with
/// `NAMIDB_WARM_YIELD=0`) it returns at once. Dropping the future stops the
/// wait, so a cancelled warm-up never lingers here.
pub async fn yield_to_foreground() -> Duration {
    if !in_background_scope() {
        return Duration::ZERO;
    }
    if foreground() == 0 {
        SPANS_IMMEDIATE.fetch_add(1, Ordering::Relaxed);
        return Duration::ZERO;
    }
    let started = Instant::now();
    let limit = max_defer();
    let mut expired = false;
    while foreground() > 0 {
        let waited = started.elapsed();
        if waited >= limit {
            expired = true;
            break;
        }
        tokio::time::sleep(YIELD_POLL.min(limit - waited)).await;
    }
    let waited = started.elapsed();
    SPANS_DEFERRED.fetch_add(1, Ordering::Relaxed);
    if expired {
        SPANS_EXPIRED.fetch_add(1, Ordering::Relaxed);
    }
    DEFERRED_MICROS.fetch_add(waited.as_micros() as u64, Ordering::Relaxed);
    waited
}

static TEXT_OPEN_FANOUT: AtomicU64 = AtomicU64::new(0);
static TEXT_OPEN_SERIAL: AtomicU64 = AtomicU64::new(0);
static TEXT_READER_HITS: AtomicU64 = AtomicU64::new(0);
static TEXT_READER_MISSES: AtomicU64 = AtomicU64::new(0);
static TEXT_READER_REBIND_MISSES: AtomicU64 = AtomicU64::new(0);
static TEXT_META_DICTIONARY: AtomicU64 = AtomicU64::new(0);
static TEXT_META_VERSIONS: AtomicU64 = AtomicU64::new(0);
static TEXT_META_DOC_TABLE: AtomicU64 = AtomicU64::new(0);
static TEXT_META_SKIPPED: AtomicU64 = AtomicU64::new(0);
static TEXT_HEAD_WALKS: AtomicU64 = AtomicU64::new(0);
static TEXT_HEAD_WALKS_SKIPPED: AtomicU64 = AtomicU64::new(0);
static TEXT_HEAD_DICTIONARY_READS: AtomicU64 = AtomicU64::new(0);
static TEXT_PREFIX_BATCHED: AtomicU64 = AtomicU64::new(0);
static TEXT_PREFIX_SERIAL: AtomicU64 = AtomicU64::new(0);

/// One full-text generation opened (`fanout` or serial).
#[cfg_attr(not(feature = "text-index"), allow(dead_code))]
pub(crate) fn note_text_generation_open(fanout: bool) {
    if fanout {
        TEXT_OPEN_FANOUT.fetch_add(1, Ordering::Relaxed);
    } else {
        TEXT_OPEN_SERIAL.fetch_add(1, Ordering::Relaxed);
    }
}

/// Outcome of one FT4 reader-cache lookup.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(not(feature = "text-index"), allow(dead_code))]
pub(crate) enum ReaderLookup {
    Hit,
    Miss,
    /// A reader is cached at the path but is bound to another generation or
    /// segment reference; the segment is reopened.
    RebindMiss,
}

#[cfg_attr(not(feature = "text-index"), allow(dead_code))]
pub(crate) fn note_text_reader_lookup(outcome: ReaderLookup) {
    match outcome {
        ReaderLookup::Hit => &TEXT_READER_HITS,
        ReaderLookup::Miss => &TEXT_READER_MISSES,
        ReaderLookup::RebindMiss => &TEXT_READER_REBIND_MISSES,
    }
    .fetch_add(1, Ordering::Relaxed);
}

/// Bytes the partial FT4 metadata warm-up read, per component, and whether
/// some component did not fit.
#[cfg_attr(not(feature = "text-index"), allow(dead_code))]
pub(crate) fn note_text_metadata(dictionary: u64, versions: u64, doc_table: u64, skipped: bool) {
    TEXT_META_DICTIONARY.fetch_add(dictionary, Ordering::Relaxed);
    TEXT_META_VERSIONS.fetch_add(versions, Ordering::Relaxed);
    TEXT_META_DOC_TABLE.fetch_add(doc_table, Ordering::Relaxed);
    if skipped {
        TEXT_META_SKIPPED.fetch_add(1, Ordering::Relaxed);
    }
}

/// One posting-head walk run (`walked`) or skipped because its segment's
/// dictionary was not resident.
#[cfg_attr(not(feature = "text-index"), allow(dead_code))]
pub(crate) fn note_text_head_walk(walked: bool) {
    if walked {
        TEXT_HEAD_WALKS.fetch_add(1, Ordering::Relaxed);
    } else {
        TEXT_HEAD_WALKS_SKIPPED.fetch_add(1, Ordering::Relaxed);
    }
}

/// Dictionary reads (each one call to the source) a head walk issued.
#[cfg_attr(not(feature = "text-index"), allow(dead_code))]
pub(crate) fn note_text_head_dictionary_reads(reads: u64) {
    TEXT_HEAD_DICTIONARY_READS.fetch_add(reads, Ordering::Relaxed);
}

#[cfg_attr(not(feature = "text-index"), allow(dead_code))]
pub(crate) fn note_text_prefix_expand(batched: bool) {
    if batched {
        TEXT_PREFIX_BATCHED.fetch_add(1, Ordering::Relaxed);
    } else {
        TEXT_PREFIX_SERIAL.fetch_add(1, Ordering::Relaxed);
    }
}

/// Process-wide warm-up and full-text open counters.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct WarmStats {
    /// Phase-2 spans that found no statement and went at once.
    pub spans_immediate: u64,
    /// Phase-2 spans that waited for statements.
    pub spans_deferred: u64,
    /// Of those, spans that stopped waiting at [`max_defer`].
    pub spans_expired: u64,
    /// Total time phase-2 spans waited.
    pub deferred_micros: u64,
    pub text_open_fanout: u64,
    pub text_open_serial: u64,
    pub text_reader_hits: u64,
    pub text_reader_misses: u64,
    pub text_reader_rebind_misses: u64,
    pub text_meta_dictionary_bytes: u64,
    pub text_meta_version_bytes: u64,
    pub text_meta_doc_table_bytes: u64,
    /// Segments whose warm-up left a component out for the budget.
    pub text_meta_partial: u64,
    pub text_head_walks: u64,
    pub text_head_walks_skipped: u64,
    pub text_head_dictionary_reads: u64,
    pub text_prefix_batched: u64,
    pub text_prefix_serial: u64,
}

/// Current [`WarmStats`].
pub fn stats() -> WarmStats {
    let load = |counter: &AtomicU64| counter.load(Ordering::Relaxed);
    WarmStats {
        spans_immediate: load(&SPANS_IMMEDIATE),
        spans_deferred: load(&SPANS_DEFERRED),
        spans_expired: load(&SPANS_EXPIRED),
        deferred_micros: load(&DEFERRED_MICROS),
        text_open_fanout: load(&TEXT_OPEN_FANOUT),
        text_open_serial: load(&TEXT_OPEN_SERIAL),
        text_reader_hits: load(&TEXT_READER_HITS),
        text_reader_misses: load(&TEXT_READER_MISSES),
        text_reader_rebind_misses: load(&TEXT_READER_REBIND_MISSES),
        text_meta_dictionary_bytes: load(&TEXT_META_DICTIONARY),
        text_meta_version_bytes: load(&TEXT_META_VERSIONS),
        text_meta_doc_table_bytes: load(&TEXT_META_DOC_TABLE),
        text_meta_partial: load(&TEXT_META_SKIPPED),
        text_head_walks: load(&TEXT_HEAD_WALKS),
        text_head_walks_skipped: load(&TEXT_HEAD_WALKS_SKIPPED),
        text_head_dictionary_reads: load(&TEXT_HEAD_DICTIONARY_READS),
        text_prefix_batched: load(&TEXT_PREFIX_BATCHED),
        text_prefix_serial: load(&TEXT_PREFIX_SERIAL),
    }
}

/// Split `ranges` (in input order) into consecutive groups whose blocks
/// add up to at most `span` bytes and whose extent (lowest start to
/// highest end) is at most `span`. A single larger block forms a group of
/// its own. Returns index ranges into `ranges`.
#[cfg_attr(
    not(any(feature = "text-index", feature = "vector-index")),
    allow(dead_code)
)]
pub(crate) fn span_groups(
    ranges: &[std::ops::Range<u64>],
    span: u64,
) -> Vec<std::ops::Range<usize>> {
    let span = span.max(1);
    let mut groups = Vec::new();
    let mut start = 0usize;
    let (mut low, mut high, mut bytes) = (u64::MAX, 0u64, 0u64);
    for (index, range) in ranges.iter().enumerate() {
        let next_low = low.min(range.start);
        let next_high = high.max(range.end);
        let next_bytes = bytes.saturating_add(range.end.saturating_sub(range.start));
        if index > start && (next_high - next_low > span || next_bytes > span) {
            groups.push(start..index);
            start = index;
            low = range.start;
            high = range.end;
            bytes = range.end.saturating_sub(range.start);
        } else {
            low = next_low;
            high = next_high;
            bytes = next_bytes;
        }
    }
    if start < ranges.len() {
        groups.push(start..ranges.len());
    }
    groups
}

/// Read `ranges` as warm-up blocks through `read`, one [`WARM_SPAN_BYTES`]
/// group at a time with [`yield_to_foreground`] before each group. Results
/// keep input order. Callers use this only inside [`background_scope`].
#[cfg_attr(
    not(any(feature = "text-index", feature = "vector-index")),
    allow(dead_code)
)]
pub(crate) async fn read_gated<'a, F, Fut>(
    ranges: &'a [std::ops::Range<u64>],
    mut read: F,
) -> crate::error::Result<Vec<bytes::Bytes>>
where
    F: FnMut(&'a [std::ops::Range<u64>]) -> Fut,
    Fut: Future<Output = crate::error::Result<Vec<bytes::Bytes>>>,
{
    let mut out = Vec::with_capacity(ranges.len());
    for group in span_groups(ranges, WARM_SPAN_BYTES) {
        crate::cancel::check()?;
        yield_to_foreground().await;
        let members = &ranges[group];
        let bodies = read(members).await?;
        if bodies.len() != members.len() {
            return Err(crate::error::Error::invariant(
                "warm-up read returned the wrong block count",
            ));
        }
        out.extend(bodies);
    }
    Ok(out)
}

/// Serialises the tests that flip the process-wide yield overrides.
#[cfg(test)]
pub(crate) static TEST_SERIAL: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn env_parsing() {
        assert!(env_off(Some("0")));
        assert!(env_off(Some(" Off ")));
        assert!(!env_off(Some("1")));
        assert!(!env_off(None));
        assert!(env_is(Some("serial"), "serial"));
        assert!(env_is(Some(" SERIAL"), "serial"));
        assert!(!env_is(Some("fanout"), "serial"));
        assert!(!env_is(None, "serial"));
        assert_eq!(parse_max_defer(None), DEFAULT_MAX_DEFER);
        assert_eq!(parse_max_defer(Some("150")), Duration::from_millis(150));
        assert_eq!(parse_max_defer(Some("999999999")), MAX_MAX_DEFER);
        assert_eq!(parse_max_defer(Some("x")), DEFAULT_MAX_DEFER);
        assert_eq!(parse_fanout(None), DEFAULT_NODE_PREFETCH_FANOUT);
        assert_eq!(parse_fanout(Some("1")), 1);
        assert_eq!(parse_fanout(Some("0")), DEFAULT_NODE_PREFETCH_FANOUT);
        assert_eq!(parse_fanout(Some("1000")), 64);
    }

    #[test]
    fn span_groups_bound_bytes_and_extent() {
        assert!(span_groups(&[], 10).is_empty());
        let ranges = [0..4, 4..8, 8..12, 30..31, 31..40, 100..200];
        // 0..12 (extent 12 > 10 at the third block) splits after 0..8.
        let groups = span_groups(&ranges, 10);
        assert_eq!(groups, vec![0..2, 2..3, 3..5, 5..6]);
        for group in &groups {
            let members = &ranges[group.clone()];
            let low = members.iter().map(|r| r.start).min().unwrap();
            let high = members.iter().map(|r| r.end).max().unwrap();
            assert!(high - low <= 10 || members.len() == 1);
        }
        // Unsorted and repeated input keeps its order and covers every index.
        let ranges = [50..52, 0..2, 50..52, 1..3];
        let groups = span_groups(&ranges, 100);
        assert_eq!(groups, vec![0..4]);
        let groups = span_groups(&ranges, 4);
        assert_eq!(groups.iter().map(|g| g.len()).sum::<usize>(), 4);
    }

    #[tokio::test]
    async fn yield_waits_for_statements_up_to_the_limit_and_only_in_scope() {
        let _serial = TEST_SERIAL.lock().await;
        set_yield_enabled_for_tests(Some(true));
        set_max_defer_for_tests(Some(Duration::from_millis(120)));
        // Outside the scope nothing waits, even with a statement running.
        let guard = TestStatement::enter();
        assert_eq!(yield_to_foreground().await, Duration::ZERO);
        // Inside it, a held statement defers the span up to the limit.
        let before = stats();
        let waited = background_scope(yield_to_foreground()).await;
        assert!(waited >= Duration::from_millis(120), "{waited:?}");
        assert!(waited < Duration::from_millis(1_000), "{waited:?}");
        let after = stats();
        assert!(after.spans_deferred > before.spans_deferred);
        assert!(after.spans_expired > before.spans_expired);
        // Released mid-wait: the span goes as soon as the statement ends.
        set_max_defer_for_tests(Some(Duration::from_secs(10)));
        let release = tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(60)).await;
            drop(guard);
        });
        let waited = background_scope(yield_to_foreground()).await;
        release.await.unwrap();
        assert!(waited >= Duration::from_millis(40), "{waited:?}");
        assert!(waited < Duration::from_secs(5), "{waited:?}");
        // Off: the 3.5.4 behaviour, never waits.
        let _held = TestStatement::enter();
        set_yield_enabled_for_tests(Some(false));
        assert!(!background_scope(async { in_background_scope() }).await);
        assert_eq!(
            background_scope(yield_to_foreground()).await,
            Duration::ZERO
        );
        set_yield_enabled_for_tests(None);
        set_max_defer_for_tests(None);
    }

    #[tokio::test]
    async fn dropped_wait_is_cancelled() {
        let _serial = TEST_SERIAL.lock().await;
        set_yield_enabled_for_tests(Some(true));
        set_max_defer_for_tests(Some(Duration::from_secs(30)));
        let _held = TestStatement::enter();
        let started = Instant::now();
        let outcome = tokio::time::timeout(
            Duration::from_millis(80),
            background_scope(yield_to_foreground()),
        )
        .await;
        assert!(outcome.is_err(), "the wait outlives the timeout");
        assert!(started.elapsed() < Duration::from_secs(5));
        set_yield_enabled_for_tests(None);
        set_max_defer_for_tests(None);
    }
}
