//! 3.8 (Q9): where the fixed cost of an HTTP read goes.
//!
//! A statement that does almost nothing (`RETURN 1`, one node by its key)
//! still pays for the request around it: the JSON body, the statement and
//! plan cache, the read admission, the move to a thread of its own and back,
//! and the response. `namidb_statement_overhead_seconds{phase}` splits every
//! HTTP read into those phases so that cost can be seen on a running server:
//!
//! - `intake`: from the request's arrival (the memory admission in front of
//!   the JSON extractor) to the start of the statement: body read and
//!   decoding, replica and version-token checks, the in-flight registration.
//! - `parse`: the statement text to a syntax tree (or the cache hit).
//! - `params`: the JSON parameters to runtime values.
//! - `plan`: the snapshot, its statistics catalog and the plan (or the cache
//!   hit), and the authorization hook.
//! - `admit`: the read admission (slots, lanes, memory headroom), waits
//!   included.
//! - `hop`: moving the read to its own thread and back (zero for a read that
//!   runs on the connection's worker).
//! - `exec`: the executor.
//! - `body`: the response's memory charge and its bytes.
//!
//! Each observation is a handful of relaxed atomic increments; the buckets
//! are fine enough (5 us up) to tell a microsecond phase from a millisecond
//! one. `NAMIDB_STATEMENT_OVERHEAD_METRICS=0` stops recording.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;
use std::time::{Duration, Instant};

/// The phases, in the order a read passes them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Phase {
    Intake = 0,
    Parse,
    Params,
    Plan,
    Admit,
    Hop,
    Exec,
    Body,
}

const PHASES: [(Phase, &str); 8] = [
    (Phase::Intake, "intake"),
    (Phase::Parse, "parse"),
    (Phase::Params, "params"),
    (Phase::Plan, "plan"),
    (Phase::Admit, "admit"),
    (Phase::Hop, "hop"),
    (Phase::Exec, "exec"),
    (Phase::Body, "body"),
];

/// Bucket upper bounds in seconds.
const BOUNDS_S: [f64; 15] = [
    0.000_005, 0.000_01, 0.000_025, 0.000_05, 0.000_1, 0.000_25, 0.000_5, 0.001, 0.002_5, 0.005,
    0.01, 0.025, 0.05, 0.1, 1.0,
];

/// Bucket upper bounds in nanoseconds (the same values).
const BOUNDS_NS: [u64; 15] = [
    5_000,
    10_000,
    25_000,
    50_000,
    100_000,
    250_000,
    500_000,
    1_000_000,
    2_500_000,
    5_000_000,
    10_000_000,
    25_000_000,
    50_000_000,
    100_000_000,
    1_000_000_000,
];

struct Fine {
    counts: [AtomicU64; BOUNDS_NS.len() + 1],
    sum_nanos: AtomicU64,
    count: AtomicU64,
}

impl Fine {
    const fn new() -> Self {
        Self {
            counts: [const { AtomicU64::new(0) }; BOUNDS_NS.len() + 1],
            sum_nanos: AtomicU64::new(0),
            count: AtomicU64::new(0),
        }
    }

    fn observe(&self, elapsed: Duration) {
        let nanos = u64::try_from(elapsed.as_nanos()).unwrap_or(u64::MAX);
        let idx = BOUNDS_NS
            .iter()
            .position(|&bound| nanos <= bound)
            .unwrap_or(BOUNDS_NS.len());
        self.counts[idx].fetch_add(1, Ordering::Relaxed);
        self.sum_nanos.fetch_add(nanos, Ordering::Relaxed);
        self.count.fetch_add(1, Ordering::Relaxed);
    }
}

/// Shards of the histograms: every read records eight phases, so one set of
/// counters shared by every thread would be a cache line each statement
/// fights over. Each thread records into one shard; a scrape sums them.
const SHARDS: usize = 16;

/// One shard: a histogram per phase, aligned so shards share no line.
#[repr(align(128))]
struct Shard([Fine; PHASES.len()]);

static HISTOGRAMS: [Shard; SHARDS] =
    [const { Shard([const { Fine::new() }; PHASES.len()]) }; SHARDS];

/// This thread's shard.
fn shard() -> &'static Shard {
    use std::sync::atomic::AtomicUsize;
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    thread_local! {
        static INDEX: usize = NEXT.fetch_add(1, Ordering::Relaxed) % SHARDS;
    }
    &HISTOGRAMS[INDEX.with(|index| *index)]
}

fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        !std::env::var("NAMIDB_STATEMENT_OVERHEAD_METRICS").is_ok_and(|v| {
            matches!(
                v.trim().to_ascii_lowercase().as_str(),
                "0" | "off" | "false" | "no"
            )
        })
    })
}

tokio::task_local! {
    /// rQ911-3: where the `intake` lap of a statement after the first of a
    /// statement list starts (the end of the statement before it), instead
    /// of the request's arrival.
    static INTAKE_FROM: Instant;
}

/// Run `fut` (one statement of a list, not the first) with its intake
/// counted from `from`.
pub(crate) async fn with_intake_from<F: std::future::Future>(from: Instant, fut: F) -> F::Output {
    INTAKE_FROM.scope(from, fut).await
}

/// Where the current statement's intake starts: `arrived` (the request's
/// arrival), or the start [`with_intake_from`] set for a later statement
/// of a list.
pub(crate) fn intake_from(arrived: Instant) -> Instant {
    INTAKE_FROM.try_with(|from| *from).unwrap_or(arrived)
}

/// The phase clock of one read: each [`Self::lap`] notes the time since
/// the previous lap (or the start) under a phase, and [`Self::commit`]
/// records the noted phases (a statement that turns out not to be a read
/// simply drops its clock).
pub(crate) struct Clock {
    last: Instant,
    laps: [Option<Duration>; PHASES.len()],
}

impl Clock {
    /// A clock whose first lap counts from `since`.
    pub(crate) fn since(since: Instant) -> Self {
        Self {
            last: since,
            laps: [None; PHASES.len()],
        }
    }

    /// Note the time since the previous lap under `phase` (added to what the
    /// phase already has).
    pub(crate) fn lap(&mut self, phase: Phase) {
        let now = Instant::now();
        self.add(phase, now.saturating_duration_since(self.last));
        self.last = now;
    }

    /// Note `elapsed` under `phase` without moving the clock.
    pub(crate) fn add(&mut self, phase: Phase, elapsed: Duration) {
        let slot = &mut self.laps[phase as usize];
        *slot = Some(slot.unwrap_or_default().saturating_add(elapsed));
    }

    /// Restart the clock without noting anything.
    pub(crate) fn skip(&mut self) {
        self.last = Instant::now();
    }

    /// Record every noted phase.
    pub(crate) fn commit(self) {
        if !enabled() {
            return;
        }
        let shard = shard();
        for (i, lap) in self.laps.iter().enumerate() {
            if let Some(lap) = lap {
                shard.0[i].observe(*lap);
            }
        }
    }
}

/// The part of a read that runs where its executor runs (its own thread,
/// or the connection's worker): when it got there, when the executor
/// finished, when the body was built.
pub(crate) struct ThreadLaps {
    entered: Instant,
    executed: Option<Instant>,
    left: Option<Instant>,
}

impl ThreadLaps {
    /// The read starts running here.
    pub(crate) fn enter() -> Self {
        Self {
            entered: Instant::now(),
            executed: None,
            left: None,
        }
    }

    /// The executor finished.
    pub(crate) fn executed(&mut self) {
        self.executed = Some(Instant::now());
    }

    /// The body is built; the read hands its output back.
    pub(crate) fn leave(&mut self) {
        self.left = Some(Instant::now());
    }

    /// Note `hop` (from `spawned` to [`Self::enter`], and from
    /// [`Self::leave`] to now), `exec` and `body` on `clock`, and move the
    /// clock to now.
    pub(crate) fn note(self, clock: &mut Clock, spawned: Instant) {
        let back = Instant::now();
        let executed = self.executed.unwrap_or(self.entered);
        let left = self.left.unwrap_or(executed);
        let hop = self
            .entered
            .saturating_duration_since(spawned)
            .saturating_add(back.saturating_duration_since(left));
        clock.add(Phase::Hop, hop);
        clock.add(
            Phase::Exec,
            executed.saturating_duration_since(self.entered),
        );
        clock.add(Phase::Body, left.saturating_duration_since(executed));
        clock.last = back;
    }
}

/// Observations of one phase (for tests).
#[cfg(test)]
pub(crate) fn count(phase: Phase) -> u64 {
    HISTOGRAMS
        .iter()
        .map(|shard| shard.0[phase as usize].count.load(Ordering::Relaxed))
        .sum()
}

/// The `namidb_statement_overhead_seconds` family.
pub(crate) fn render(out: &mut String) {
    use std::fmt::Write as _;
    let _ = writeln!(
        out,
        "# HELP namidb_statement_overhead_seconds Time an HTTP read spends in each phase \
         (3.8): intake (body read and decoding to the statement start), parse, params, plan \
         (catalog, plan cache, authorization), admit (read admission, waits included), hop \
         (to its own thread and back; 0 when it runs on the connection's worker), exec, body \
         (response charge and bytes)."
    );
    let _ = writeln!(out, "# TYPE namidb_statement_overhead_seconds histogram");
    for (phase, name) in PHASES {
        let sum = |field: &dyn Fn(&Fine) -> &AtomicU64| -> u64 {
            HISTOGRAMS
                .iter()
                .map(|shard| field(&shard.0[phase as usize]).load(Ordering::Relaxed))
                .sum()
        };
        let total = sum(&|h| &h.count);
        let mut cumulative = 0u64;
        for (i, bound) in BOUNDS_S.iter().enumerate() {
            cumulative += sum(&|h| &h.counts[i]);
            let _ = writeln!(
                out,
                "namidb_statement_overhead_seconds_bucket{{phase=\"{name}\",le=\"{bound:?}\"}} {}",
                cumulative.min(total)
            );
        }
        let _ = writeln!(
            out,
            "namidb_statement_overhead_seconds_bucket{{phase=\"{name}\",le=\"+Inf\"}} {total}"
        );
        let sum_s = sum(&|h| &h.sum_nanos) as f64 / 1e9;
        let _ = writeln!(
            out,
            "namidb_statement_overhead_seconds_sum{{phase=\"{name}\"}} {sum_s}"
        );
        let _ = writeln!(
            out,
            "namidb_statement_overhead_seconds_count{{phase=\"{name}\"}} {total}"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// rQ911-3: a later statement of a list counts its intake from where
    /// the list handed it over, the first from the request's arrival.
    #[tokio::test]
    async fn intake_counts_from_the_hand_over_of_a_later_statement() {
        let arrived = Instant::now() - Duration::from_secs(5);
        assert_eq!(intake_from(arrived), arrived);
        let handed = Instant::now();
        let seen = with_intake_from(handed, async { intake_from(arrived) }).await;
        assert_eq!(seen, handed);
        assert_eq!(intake_from(arrived), arrived, "only inside the scope");
    }

    #[test]
    fn bounds_agree() {
        for (s, ns) in BOUNDS_S.iter().zip(BOUNDS_NS) {
            assert_eq!((s * 1e9).round() as u64, ns);
        }
    }

    #[test]
    fn a_lap_lands_in_its_bucket_and_renders() {
        let fine = Fine::new();
        fine.observe(Duration::from_micros(3));
        fine.observe(Duration::from_micros(7));
        fine.observe(Duration::from_secs(5));
        assert_eq!(fine.counts[0].load(Ordering::Relaxed), 1);
        assert_eq!(fine.counts[1].load(Ordering::Relaxed), 1);
        assert_eq!(fine.counts[BOUNDS_NS.len()].load(Ordering::Relaxed), 1);
        assert_eq!(fine.count.load(Ordering::Relaxed), 3);

        let mut out = String::new();
        render(&mut out);
        assert!(out.contains("# TYPE namidb_statement_overhead_seconds histogram"));
        for (_, name) in PHASES {
            assert!(out.contains(&format!(
                "namidb_statement_overhead_seconds_bucket{{phase=\"{name}\",le=\"5e-6\"}}"
            )));
            assert!(out.contains(&format!(
                "namidb_statement_overhead_seconds_count{{phase=\"{name}\"}}"
            )));
        }
    }
}
