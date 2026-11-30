//! Cold-path controls: what a statement pays the first time it reads data
//! that is not resident yet, and what keeps warm state warm.
//!
//! Four independent mechanisms, each with a switch back to the 3.5.5
//! behaviour:
//!
//! | Variable | Default | 3.5.5 |
//! |---|---|---|
//! | `NAMIDB_TEXT_SEGMENT_SEARCH` | `concurrent` | `serial`: score full-text segments one after another |
//! | `NAMIDB_LOOKUP_PROBE_FANOUT` | 16 | `1`: probe unique/equality sidecars and confirm candidates one at a time |
//! | `NAMIDB_WARM_PUBLISHED` | on | `0`: what a flush or compaction publishes stays cold until a statement reads it |
//! | `NAMIDB_WARM_PUBLISHED_POLL_MS` | 1000 | (n/a) |
//! | `NAMIDB_WARM_TEXT_FIRST` | off (3.6 r3) | off: the open-time warm-up loads sidecar leaves, then vector codes, then full-text metadata (`1`: text metadata, sidecar leaves, then codes, 3.6.0-rc3) |
//! | `NAMIDB_WARM_SIDECARS_LAST` | off (3.6 r3) | `1`: sidecar leaves after the codes and text metadata, yielding to statements |
//! | `NAMIDB_STORE_KEEPALIVE_SECS` | 20 | `0`: no keep-alive, idle object-store connections expire |
//!
//! See [`crate::store_keepalive`] for the keep-alive's other settings.
//!
//! The counters below are exported on `/v0/metrics` by the server.

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::OnceLock;
use std::time::Duration;

/// Env knob for [`text_segment_search_concurrent`].
pub const TEXT_SEGMENT_SEARCH_ENV: &str = "NAMIDB_TEXT_SEGMENT_SEARCH";
/// Env knob for [`lookup_probe_fanout`].
pub const LOOKUP_PROBE_FANOUT_ENV: &str = "NAMIDB_LOOKUP_PROBE_FANOUT";
/// Env knob for [`warm_published_enabled`].
pub const WARM_PUBLISHED_ENV: &str = "NAMIDB_WARM_PUBLISHED";
/// Env knob for [`warm_published_poll`].
pub const WARM_PUBLISHED_POLL_ENV: &str = "NAMIDB_WARM_PUBLISHED_POLL_MS";
/// Env knob for [`warm_text_first`].
pub const WARM_TEXT_FIRST_ENV: &str = "NAMIDB_WARM_TEXT_FIRST";
/// Env knob for [`warm_sidecars_last`].
pub const WARM_SIDECARS_LAST_ENV: &str = "NAMIDB_WARM_SIDECARS_LAST";

/// Default sidecar probes / candidate confirmations in flight per lookup.
pub const DEFAULT_LOOKUP_PROBE_FANOUT: usize = 16;
/// Largest configurable [`lookup_probe_fanout`].
const MAX_LOOKUP_PROBE_FANOUT: usize = 64;
/// Default interval at which the published-state warmer looks for a new
/// snapshot.
pub const DEFAULT_WARM_PUBLISHED_POLL: Duration = Duration::from_millis(1_000);

/// The first scoring round of every full-text segment runs concurrently only
/// while a round asks each segment for at most this many candidates (k up
/// to 256 at the default over-fetch); larger or unbounded searches keep the
/// one-segment-at-a-time loop, so the candidates held at once stay bounded
/// (at most this many per segment, a few MB for a whole generation).
pub const TEXT_CONCURRENT_ROUND_MAX_CANDIDATES: usize = 1_024;

fn env(name: &str) -> Option<String> {
    std::env::var(name).ok()
}

fn env_off(raw: Option<&str>) -> bool {
    matches!(
        raw.map(|value| value.trim().to_ascii_lowercase())
            .as_deref(),
        Some("0" | "false" | "off" | "no")
    )
}

/// Test override: 0 none, 1 concurrent, 2 serial.
static TEXT_SEARCH_OVERRIDE: AtomicUsize = AtomicUsize::new(0);

/// Whether a full-text search scores its segments concurrently
/// (`NAMIDB_TEXT_SEGMENT_SEARCH`, `serial` restores the 3.5.5 loop).
pub fn text_segment_search_concurrent() -> bool {
    match TEXT_SEARCH_OVERRIDE.load(Ordering::Relaxed) {
        1 => return true,
        2 => return false,
        _ => {}
    }
    static CONCURRENT: OnceLock<bool> = OnceLock::new();
    *CONCURRENT.get_or_init(|| {
        !env(TEXT_SEGMENT_SEARCH_ENV)
            .is_some_and(|value| value.trim().eq_ignore_ascii_case("serial"))
    })
}

/// Force [`text_segment_search_concurrent`] in tests (`None` restores the
/// environment). Callers serialise on [`TEST_SERIAL`].
pub fn set_text_segment_search_concurrent_for_tests(concurrent: Option<bool>) {
    TEXT_SEARCH_OVERRIDE.store(
        match concurrent {
            None => 0,
            Some(true) => 1,
            Some(false) => 2,
        },
        Ordering::Relaxed,
    );
}

/// Test override for [`lookup_probe_fanout`]; 0 means none.
static LOOKUP_FANOUT_OVERRIDE: AtomicUsize = AtomicUsize::new(0);

/// Sidecar probes (and candidate confirmations) a unique or equality
/// property lookup keeps in flight (`NAMIDB_LOOKUP_PROBE_FANOUT`, 1..=64;
/// 1 is the 3.5.5 one-at-a-time loop).
pub fn lookup_probe_fanout() -> usize {
    let forced = LOOKUP_FANOUT_OVERRIDE.load(Ordering::Relaxed);
    if forced != 0 {
        return forced;
    }
    static FANOUT: OnceLock<usize> = OnceLock::new();
    *FANOUT.get_or_init(|| parse_fanout(env(LOOKUP_PROBE_FANOUT_ENV).as_deref()))
}

fn parse_fanout(raw: Option<&str>) -> usize {
    raw.and_then(|value| value.trim().parse::<usize>().ok())
        .filter(|fanout| *fanout > 0)
        .unwrap_or(DEFAULT_LOOKUP_PROBE_FANOUT)
        .min(MAX_LOOKUP_PROBE_FANOUT)
}

/// Force [`lookup_probe_fanout`] in tests (`None` restores the environment).
pub fn set_lookup_probe_fanout_for_tests(fanout: Option<usize>) {
    LOOKUP_FANOUT_OVERRIDE.store(fanout.unwrap_or(0), Ordering::Relaxed);
}

/// Whether the server warms what each flush or compaction publishes
/// (`NAMIDB_WARM_PUBLISHED`).
pub fn warm_published_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| !env_off(env(WARM_PUBLISHED_ENV).as_deref()))
}

/// How often the published-state warmer looks at the namespace's snapshot
/// (`NAMIDB_WARM_PUBLISHED_POLL_MS`, 50 ms to 60 s).
pub fn warm_published_poll() -> Duration {
    static POLL: OnceLock<Duration> = OnceLock::new();
    *POLL.get_or_init(|| {
        env(WARM_PUBLISHED_POLL_ENV)
            .and_then(|value| value.trim().parse::<u64>().ok())
            .map(|ms| Duration::from_millis(ms.clamp(50, 60_000)))
            .unwrap_or(DEFAULT_WARM_PUBLISHED_POLL)
    })
}

/// Whether the open-time warm-up loads full-text metadata (and the sidecar
/// leaves) before vector codes (`NAMIDB_WARM_TEXT_FIRST=1`; off by default
/// since 3.6 r3: the 3.5.5 order, codes first).
pub fn warm_text_first() -> bool {
    static FIRST: OnceLock<bool> = OnceLock::new();
    *FIRST.get_or_init(|| {
        matches!(
            env(WARM_TEXT_FIRST_ENV)
                .map(|value| value.trim().to_ascii_lowercase())
                .as_deref(),
            Some("1" | "true" | "on" | "yes")
        )
    })
}

/// Whether the open-time warm-up loads the sidecar leaves last, after the
/// vector codes and full-text metadata, yielding to statements
/// (`NAMIDB_WARM_SIDECARS_LAST=1`). Off by default (3.6 r3): leaves first.
/// The RAM range cache is full after an open of a large store (548 MB on
/// the gate store's 6 GiB engine), so whatever is warmed first is evicted
/// first; leaves warmed after the codes evicted code blocks the first
/// filtered searches then fetched again (1,143 range fetches for a cold
/// range-filtered vector search where 3.5.5, which warms no leaves, needed
/// 674, and leaves first needed 626-630).
pub fn warm_sidecars_last() -> bool {
    static LAST: OnceLock<bool> = OnceLock::new();
    *LAST.get_or_init(|| {
        matches!(
            env(WARM_SIDECARS_LAST_ENV)
                .map(|value| value.trim().to_ascii_lowercase())
                .as_deref(),
            Some("1" | "true" | "on" | "yes")
        )
    })
}

/// Serialises tests that force the process-wide overrides above.
#[doc(hidden)]
pub static TEST_SERIAL: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

static TEXT_SEARCH_CONCURRENT: AtomicU64 = AtomicU64::new(0);
static TEXT_SEARCH_SERIAL: AtomicU64 = AtomicU64::new(0);
static LOOKUP_PROBES_CONCURRENT: AtomicU64 = AtomicU64::new(0);
static LOOKUP_PROBES_SERIAL: AtomicU64 = AtomicU64::new(0);
static PUBLISHED_PASSES: AtomicU64 = AtomicU64::new(0);
static PUBLISHED_NODE_SSTS: AtomicU64 = AtomicU64::new(0);
static PUBLISHED_EDGE_SSTS: AtomicU64 = AtomicU64::new(0);
static PUBLISHED_TEXT_SEGMENTS: AtomicU64 = AtomicU64::new(0);
static PUBLISHED_VECTOR_BASES: AtomicU64 = AtomicU64::new(0);
static PUBLISHED_BYTES: AtomicU64 = AtomicU64::new(0);
static PUBLISHED_FAILED: AtomicU64 = AtomicU64::new(0);

#[cfg_attr(
    not(any(feature = "text-index", feature = "vector-index")),
    allow(dead_code)
)]
pub(crate) fn note_text_segment_search(concurrent: bool) {
    if concurrent {
        TEXT_SEARCH_CONCURRENT.fetch_add(1, Ordering::Relaxed);
    } else {
        TEXT_SEARCH_SERIAL.fetch_add(1, Ordering::Relaxed);
    }
}

pub(crate) fn note_lookup_probes(concurrent: bool) {
    if concurrent {
        LOOKUP_PROBES_CONCURRENT.fetch_add(1, Ordering::Relaxed);
    } else {
        LOOKUP_PROBES_SERIAL.fetch_add(1, Ordering::Relaxed);
    }
}

/// What one published-state warm pass loaded.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PublishedWarmSummary {
    /// Node SSTs whose footer (and record index pages) were read.
    pub node_ssts: usize,
    /// Edge SSTs whose reader and bloom filter were read.
    pub edge_ssts: usize,
    /// Full-text segments whose read metadata was warmed.
    pub text_segments: usize,
    /// Vector bases whose code blocks were warmed.
    pub vector_bases: usize,
    /// Bytes the bulk tiers loaded (text metadata and heads, vector codes).
    pub bulk_bytes: u64,
}

impl PublishedWarmSummary {
    /// Nothing new was warmed.
    pub fn is_empty(&self) -> bool {
        *self == Self::default()
    }
}

pub(crate) fn note_published_pass(summary: &PublishedWarmSummary) {
    PUBLISHED_PASSES.fetch_add(1, Ordering::Relaxed);
    PUBLISHED_NODE_SSTS.fetch_add(summary.node_ssts as u64, Ordering::Relaxed);
    PUBLISHED_EDGE_SSTS.fetch_add(summary.edge_ssts as u64, Ordering::Relaxed);
    PUBLISHED_TEXT_SEGMENTS.fetch_add(summary.text_segments as u64, Ordering::Relaxed);
    PUBLISHED_VECTOR_BASES.fetch_add(summary.vector_bases as u64, Ordering::Relaxed);
    PUBLISHED_BYTES.fetch_add(summary.bulk_bytes, Ordering::Relaxed);
}

pub(crate) fn note_published_failure() {
    PUBLISHED_FAILED.fetch_add(1, Ordering::Relaxed);
}

/// Process-wide cold-path counters.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ColdPathStats {
    /// Full-text searches that scored their segments concurrently.
    pub text_search_concurrent: u64,
    /// Multi-segment full-text searches scored one segment at a time.
    pub text_search_serial: u64,
    /// Property lookups that probed their sidecars concurrently.
    pub lookup_probes_concurrent: u64,
    /// Property lookups that probed several sidecars one at a time.
    pub lookup_probes_serial: u64,
    /// Published-state warm passes that found something new.
    pub published_passes: u64,
    pub published_node_ssts: u64,
    pub published_edge_ssts: u64,
    pub published_text_segments: u64,
    pub published_vector_bases: u64,
    pub published_bytes: u64,
    /// Published-state warm passes that stopped on an error.
    pub published_failed: u64,
}

/// Read the counters.
pub fn stats() -> ColdPathStats {
    ColdPathStats {
        text_search_concurrent: TEXT_SEARCH_CONCURRENT.load(Ordering::Relaxed),
        text_search_serial: TEXT_SEARCH_SERIAL.load(Ordering::Relaxed),
        lookup_probes_concurrent: LOOKUP_PROBES_CONCURRENT.load(Ordering::Relaxed),
        lookup_probes_serial: LOOKUP_PROBES_SERIAL.load(Ordering::Relaxed),
        published_passes: PUBLISHED_PASSES.load(Ordering::Relaxed),
        published_node_ssts: PUBLISHED_NODE_SSTS.load(Ordering::Relaxed),
        published_edge_ssts: PUBLISHED_EDGE_SSTS.load(Ordering::Relaxed),
        published_text_segments: PUBLISHED_TEXT_SEGMENTS.load(Ordering::Relaxed),
        published_vector_bases: PUBLISHED_VECTOR_BASES.load(Ordering::Relaxed),
        published_bytes: PUBLISHED_BYTES.load(Ordering::Relaxed),
        published_failed: PUBLISHED_FAILED.load(Ordering::Relaxed),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fanout_parses_with_bounds() {
        assert_eq!(parse_fanout(None), DEFAULT_LOOKUP_PROBE_FANOUT);
        assert_eq!(parse_fanout(Some("1")), 1);
        assert_eq!(parse_fanout(Some(" 8 ")), 8);
        assert_eq!(parse_fanout(Some("0")), DEFAULT_LOOKUP_PROBE_FANOUT);
        assert_eq!(parse_fanout(Some("junk")), DEFAULT_LOOKUP_PROBE_FANOUT);
        assert_eq!(parse_fanout(Some("1000")), MAX_LOOKUP_PROBE_FANOUT);
    }
}
