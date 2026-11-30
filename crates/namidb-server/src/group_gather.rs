//! 3.6 r3-write (FIELD2-4): the pipelined group committer gathers the
//! writers it just acknowledged before it seals the next batch.
//!
//! With the 3.6 fw1 pipeline the committer seals the next batch the moment
//! the previous one installs. The writers that batch acknowledged are then
//! still on their way back (response, next request, fork, stage): they miss
//! the seal and wait for a whole commit in flight before their own. Under a
//! closed loop of N writers the batches settle into two alternating halves of
//! N/2, each statement waits about two commit round trips, and at 8 writers
//! on a 30 ms store the server acknowledged fewer statements per second than
//! 3.5.5, whose committer queued for the writer behind the returning
//! statements and so caught them.
//!
//! Here, after it installs a batch the committer waits, without the writer,
//! while writers are arriving: until as many statements have arrived as the
//! install acknowledged and every one of them has staged (or failed), and
//! never longer than a bound that follows the store
//! ([`GatherState::budget`]: half the last commit's I/O, at most
//! `NAMIDB_GROUP_COMMIT_GATHER_MAX_MS`). With nobody acknowledged it seals at
//! once, and the group window after an idle wake-up only waits while some
//! statement is arriving: a lone writer never waits for company. A gather
//! that runs out of time halves the next bound (company that does not come
//! is not waited for again), and one that completes restores it.
//!
//! Only when the next batch is sealed changes: what is staged, acknowledged
//! or rolled back is exactly as before. `NAMIDB_GROUP_COMMIT_ADAPTIVE=0`
//! restores 3.6.0-rc3 (seal at once, fixed window).

use std::collections::BTreeSet;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// `NAMIDB_GROUP_COMMIT_ADAPTIVE` (default on): gather returning writers
/// before sealing, and wait out the group window only while statements are
/// arriving. `0` = 3.6.0-rc3. Read on every pass (tests switch it).
pub(crate) fn adaptive() -> bool {
    std::env::var("NAMIDB_GROUP_COMMIT_ADAPTIVE").map_or(true, |value| value.trim() != "0")
}

/// `NAMIDB_GROUP_COMMIT_GATHER_MAX_MS` (default 50): the longest a gather
/// waits.
fn gather_max() -> Duration {
    Duration::from_millis(
        std::env::var("NAMIDB_GROUP_COMMIT_GATHER_MAX_MS")
            .ok()
            .and_then(|raw| raw.trim().parse::<u64>().ok())
            .unwrap_or(50),
    )
}

/// `NAMIDB_GROUP_COMMIT_GATHER_PCT` (default 50, 1..=100): the share of the
/// last commit's I/O time a gather may wait. Gathering pays while the
/// writers return faster than a commit takes; this keeps a gather from
/// costing more than a fraction of one.
fn gather_pct() -> u32 {
    std::env::var("NAMIDB_GROUP_COMMIT_GATHER_PCT")
        .ok()
        .and_then(|raw| raw.trim().parse::<u32>().ok())
        .unwrap_or(50)
        .clamp(1, 100)
}

/// After this many shortened bounds in a row the next gather probes the full
/// bound again.
const PROBE_EVERY: u32 = 32;

/// The smallest bound a run of misses shrinks to.
const MIN_BUDGET: Duration = Duration::from_millis(1);

static GATHERS: AtomicU64 = AtomicU64::new(0);
static GATHERS_COMPLETE: AtomicU64 = AtomicU64::new(0);
static GATHER_WAIT_US: AtomicU64 = AtomicU64::new(0);
static WINDOWS_SKIPPED: AtomicU64 = AtomicU64::new(0);

/// `(gathers, gathers that saw every expected writer, total gather wait in
/// microseconds, group windows skipped because nobody was arriving)`.
pub fn gather_stats() -> (u64, u64, u64, u64) {
    (
        GATHERS.load(Ordering::Relaxed),
        GATHERS_COMPLETE.load(Ordering::Relaxed),
        GATHER_WAIT_US.load(Ordering::Relaxed),
        WINDOWS_SKIPPED.load(Ordering::Relaxed),
    )
}

/// Per-namespace gathering state, owned by its [`crate::GroupCommit`].
#[derive(Debug, Default)]
pub(crate) struct GatherState {
    /// Arrival sequence: one per write statement that took the writer.
    arrivals: AtomicU64,
    /// Sequence numbers of the statements between their arrival and their
    /// registration (or failure).
    active: Mutex<BTreeSet<u64>>,
    /// Group waiters acknowledged so far (all paths that settle).
    acked: AtomicU64,
    /// Wakes a gather on every departure.
    changed: tokio::sync::Notify,
    /// The committer's adaptive bound (only the committer task touches it).
    bound: Mutex<Bound>,
}

#[derive(Debug, Default)]
struct Bound {
    /// The last commit's durable I/O time.
    last_io: Duration,
    /// Halvings since the last complete gather.
    halvings: u32,
    /// Shortened gathers since the last full one.
    shortened: u32,
}

/// A statement between its arrival at the writer and its registration with
/// the group (or its failure). Dropping it is the departure.
#[must_use]
pub(crate) struct Arrival {
    state: Arc<GatherState>,
    seq: u64,
}

impl Drop for Arrival {
    fn drop(&mut self) {
        self.state
            .active
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(&self.seq);
        self.state.changed.notify_waiters();
    }
}

impl GatherState {
    /// A write statement took the writer: count it until it departs.
    pub(crate) fn arrive(self: &Arc<Self>) -> Arrival {
        let seq = self.arrivals.fetch_add(1, Ordering::AcqRel);
        self.active
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(seq);
        Arrival {
            state: Arc::clone(self),
            seq,
        }
    }

    pub(crate) fn note_acked(&self, acked: u64) {
        self.acked.fetch_add(acked, Ordering::AcqRel);
    }

    pub(crate) fn acked(&self) -> u64 {
        self.acked.load(Ordering::Acquire)
    }

    /// The next arrival's sequence number.
    pub(crate) fn mark(&self) -> u64 {
        self.arrivals.load(Ordering::Acquire)
    }

    fn arrived_since(&self, mark: u64) -> u64 {
        self.mark().saturating_sub(mark)
    }

    fn active_since(&self, mark: u64) -> bool {
        self.active
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .range(mark..)
            .next()
            .is_some()
    }

    fn any_active(&self) -> bool {
        !self
            .active
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .is_empty()
    }

    /// Record the durable I/O time of the commit that just finished.
    pub(crate) fn note_io(&self, io: Duration) {
        self.bound
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .last_io = io;
    }

    /// How long the next gather may wait.
    fn budget(&self) -> Duration {
        let mut bound = self
            .bound
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let full = gather_max().min(bound.last_io.mul_f64(f64::from(gather_pct()) / 100.0));
        if bound.halvings == 0 {
            return full;
        }
        bound.shortened += 1;
        if bound.shortened >= PROBE_EVERY {
            bound.shortened = 0;
            return full;
        }
        (full / 2u32.saturating_pow(bound.halvings.min(16))).max(MIN_BUDGET.min(full))
    }

    fn note_outcome(&self, complete: bool) {
        let mut bound = self
            .bound
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if complete {
            bound.halvings = 0;
            bound.shortened = 0;
        } else {
            bound.halvings = bound.halvings.saturating_add(1);
        }
    }

    /// Wait until `expected` statements arrived after `mark` and none of
    /// them is still on its way to the group, or until `budget`. True when
    /// they all made it.
    async fn wait_for(&self, mark: u64, expected: u64, budget: Duration) -> bool {
        let until = tokio::time::Instant::now() + budget;
        loop {
            let changed = self.changed.notified();
            tokio::pin!(changed);
            changed.as_mut().enable();
            if self.arrived_since(mark) >= expected && !self.active_since(mark) {
                return true;
            }
            if tokio::time::Instant::now() >= until {
                return false;
            }
            tokio::select! {
                () = &mut changed => {}
                () = tokio::time::sleep_until(until) => {}
            }
        }
    }

    /// After an install that acknowledged `acked` writers (the arrival mark
    /// taken under the writer at that install): wait, off the writer, for
    /// them to come back. A no-op when nobody was acknowledged.
    pub(crate) async fn gather(&self, mark: u64, acked: u64) {
        if acked == 0 {
            return;
        }
        let budget = self.budget();
        if budget.is_zero() {
            return;
        }
        GATHERS.fetch_add(1, Ordering::Relaxed);
        let started = Instant::now();
        let complete = self.wait_for(mark, acked, budget).await;
        GATHER_WAIT_US.fetch_add(started.elapsed().as_micros() as u64, Ordering::Relaxed);
        if complete {
            GATHERS_COMPLETE.fetch_add(1, Ordering::Relaxed);
        }
        self.note_outcome(complete);
    }

    /// The group window after an idle wake-up: wait while some statement is
    /// arriving (at most `window`), not at all when none is.
    pub(crate) async fn window(&self, window: Duration) {
        if !self.any_active() {
            WINDOWS_SKIPPED.fetch_add(1, Ordering::Relaxed);
            return;
        }
        let until = tokio::time::Instant::now() + window;
        loop {
            let changed = self.changed.notified();
            tokio::pin!(changed);
            changed.as_mut().enable();
            if !self.any_active() || tokio::time::Instant::now() >= until {
                return;
            }
            tokio::select! {
                () = &mut changed => {}
                () = tokio::time::sleep_until(until) => {}
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn a_gather_ends_when_the_acknowledged_writers_are_back() {
        let state = Arc::new(GatherState::default());
        state.note_io(Duration::from_secs(10));
        let mark = state.mark();
        let waiting = {
            let state = Arc::clone(&state);
            tokio::spawn(async move { state.wait_for(mark, 2, Duration::from_secs(5)).await })
        };
        let first = state.arrive();
        let second = state.arrive();
        tokio::time::sleep(Duration::from_millis(20)).await;
        assert!(!waiting.is_finished(), "two arrivals still on their way");
        drop(first);
        tokio::time::sleep(Duration::from_millis(20)).await;
        assert!(!waiting.is_finished(), "one arrival still on its way");
        drop(second);
        assert!(waiting.await.unwrap());
    }

    #[tokio::test]
    async fn a_statement_from_before_the_install_is_not_waited_for() {
        let state = Arc::new(GatherState::default());
        let long = state.arrive();
        let mark = state.mark();
        let back = state.arrive();
        drop(back);
        assert!(state.wait_for(mark, 1, Duration::from_secs(5)).await);
        drop(long);
    }

    #[tokio::test]
    async fn misses_shrink_the_bound_and_a_success_restores_it() {
        let state = GatherState::default();
        state.note_io(Duration::from_millis(80));
        let full = state.budget();
        assert_eq!(full, Duration::from_millis(40).min(gather_max()));
        state.note_outcome(false);
        assert!(state.budget() < full);
        state.note_outcome(false);
        state.note_outcome(false);
        assert!(state.budget() <= full / 4);
        state.note_outcome(true);
        assert_eq!(state.budget(), full);
    }

    #[tokio::test]
    async fn the_window_is_skipped_when_nobody_arrives() {
        let state = Arc::new(GatherState::default());
        let started = Instant::now();
        state.window(Duration::from_secs(5)).await;
        assert!(started.elapsed() < Duration::from_secs(1));
        let arriving = state.arrive();
        let waiting = {
            let state = Arc::clone(&state);
            tokio::spawn(async move { state.window(Duration::from_secs(5)).await })
        };
        tokio::time::sleep(Duration::from_millis(20)).await;
        assert!(!waiting.is_finished());
        drop(arriving);
        waiting.await.unwrap();
    }
}
