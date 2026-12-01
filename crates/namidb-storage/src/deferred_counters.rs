//! 3.6 c-write (FMW-7): process-wide counters that a discarded attempt must
//! not move.
//!
//! A concurrent write statement first runs against a fork of the writer
//! (see [`crate::concurrent`]). When the fork conflicts, falls back or
//! fails, its work is thrown away and the statement runs again, so a route
//! counter bumped inside the fork would count the statement twice. Counters
//! that describe what a statement did (deleted nodes, created
//! relationships, unique point seeds, ...) are therefore bumped through
//! [`add`]: inside a [`scope`] the increment is buffered, and the buffer is
//! published only by [`Deferred::publish`] (the writer applied the fork's
//! write set). Dropping the buffer discards it. Outside a scope [`add`] is
//! an ordinary `fetch_add`.
//!
//! `NAMIDB_DEFERRED_FORK_COUNTERS=0` counts every attempt again (3.6.0-rc1).

use std::future::Future;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

/// Whether fork attempts buffer their counters (default on).
pub fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| !crate::background::env_flag_off("NAMIDB_DEFERRED_FORK_COUNTERS"))
}

/// Increments buffered by one attempt, by counter.
#[derive(Debug, Default)]
pub struct Deferred {
    entries: Mutex<Vec<(&'static AtomicU64, u64)>>,
}

impl Deferred {
    fn push(&self, counter: &'static AtomicU64, by: u64) {
        let mut entries = self
            .entries
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(entry) = entries
            .iter_mut()
            .find(|(seen, _)| std::ptr::eq(*seen, counter))
        {
            entry.1 = entry.1.saturating_add(by);
        } else {
            entries.push((counter, by));
        }
    }

    /// Apply every buffered increment to its counter and empty the buffer.
    pub fn publish(&self) {
        let entries = std::mem::take(
            &mut *self
                .entries
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner),
        );
        for (counter, by) in entries {
            counter.fetch_add(by, Ordering::Relaxed);
        }
    }

    /// Buffered increments (tests).
    pub fn pending(&self) -> u64 {
        self.entries
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .iter()
            .map(|(_, by)| *by)
            .sum()
    }
}

tokio::task_local! {
    static DEFERRED: Arc<Deferred>;
}

/// Run `fut` with its counters buffered in `deferred`.
pub async fn scope<F: Future>(deferred: Arc<Deferred>, fut: F) -> F::Output {
    if !enabled() {
        return fut.await;
    }
    DEFERRED.scope(deferred, fut).await
}

/// The buffer in scope, if any.
pub fn current() -> Option<Arc<Deferred>> {
    DEFERRED.try_with(Arc::clone).ok()
}

/// Add `by` to `counter`, buffered when an attempt's scope is active.
pub fn add(counter: &'static AtomicU64, by: u64) {
    if by == 0 {
        return;
    }
    if DEFERRED
        .try_with(|deferred| deferred.push(counter, by))
        .is_err()
    {
        counter.fetch_add(by, Ordering::Relaxed);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    static PROBE: AtomicU64 = AtomicU64::new(0);

    #[tokio::test]
    async fn buffered_increments_move_the_counter_only_when_published() {
        let before = PROBE.load(Ordering::Relaxed);
        add(&PROBE, 1);
        assert_eq!(PROBE.load(Ordering::Relaxed), before + 1, "unscoped");

        let discarded = Arc::new(Deferred::default());
        scope(Arc::clone(&discarded), async {
            add(&PROBE, 5);
            add(&PROBE, 2);
        })
        .await;
        if !enabled() {
            return;
        }
        assert_eq!(discarded.pending(), 7);
        drop(discarded);
        assert_eq!(PROBE.load(Ordering::Relaxed), before + 1, "discarded");

        let applied = Arc::new(Deferred::default());
        scope(Arc::clone(&applied), async { add(&PROBE, 3) }).await;
        assert_eq!(
            PROBE.load(Ordering::Relaxed),
            before + 1,
            "not yet published"
        );
        applied.publish();
        applied.publish();
        assert_eq!(PROBE.load(Ordering::Relaxed), before + 4, "published once");
    }
}
