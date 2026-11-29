//! 3.6 c-write (SRV-8): a primary whose writer claim is still pending
//! honours a client's minimum version.
//!
//! With the deferred claim, a freshly opened namespace serves reads from the
//! manifest it loaded while its writer claim completes in the background.
//! If another process committed in between (an overlapping handover), that
//! manifest can be older than the version a client carries in
//! `X-NamiDB-Min-Version` or a Bolt bookmark, and the read would be served
//! stale. A request whose minimum version is above the published one now
//! waits, bounded, for the pending claim to land (the claim publishes the
//! claimed head) before it runs. A namespace without a pending claim is at
//! its own head and nothing waits, as before.
//!
//! `NAMIDB_MIN_VERSION_CLAIM_WAIT_MS` (default 10000) bounds the wait; `0`
//! never waits (3.6.0-rc1).

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::Duration;

use namidb_storage::SnapshotCell;
use tokio::sync::watch;

static WAITS: AtomicU64 = AtomicU64::new(0);
static TIMEOUTS: AtomicU64 = AtomicU64::new(0);

/// `(waits, timeouts)` of minimum-version waits on a pending claim.
pub(crate) fn stats() -> (u64, u64) {
    (
        WAITS.load(Ordering::Relaxed),
        TIMEOUTS.load(Ordering::Relaxed),
    )
}

fn wait_bound() -> Duration {
    static BOUND: OnceLock<Duration> = OnceLock::new();
    *BOUND.get_or_init(|| {
        Duration::from_millis(
            std::env::var("NAMIDB_MIN_VERSION_CLAIM_WAIT_MS")
                .ok()
                .and_then(|raw| raw.trim().parse::<u64>().ok())
                .unwrap_or(10_000),
        )
    })
}

/// Pending claims, by the address of the namespace's snapshot cell.
fn pending() -> &'static Mutex<HashMap<usize, watch::Receiver<bool>>> {
    static PENDING: OnceLock<Mutex<HashMap<usize, watch::Receiver<bool>>>> = OnceLock::new();
    PENDING.get_or_init(|| Mutex::new(HashMap::new()))
}

fn key(cell: &SnapshotCell) -> usize {
    std::ptr::from_ref(cell) as usize
}

/// A namespace's pending writer claim. Registered at open, before the
/// claim task starts, and moved into it: dropping it (the claim landed,
/// failed or was abandoned) releases every waiter.
#[derive(Debug)]
pub(crate) struct PendingClaim {
    key: usize,
    done: watch::Sender<bool>,
}

/// Register the pending claim of the namespace whose snapshot is `cell`.
/// The caller keeps `cell` alive for as long as the returned guard (the
/// claim task holds the namespace state).
pub(crate) fn register(cell: &SnapshotCell) -> PendingClaim {
    let (done, receiver) = watch::channel(false);
    let key = key(cell);
    pending()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(key, receiver);
    PendingClaim { key, done }
}

impl Drop for PendingClaim {
    fn drop(&mut self) {
        let mut map = pending()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        // Only our own entry: a namespace reopened since has its own.
        if map
            .get(&self.key)
            .is_some_and(|receiver| receiver.same_channel(&self.done.subscribe()))
        {
            map.remove(&self.key);
        }
        drop(map);
        let _ = self.done.send(true);
    }
}

/// Whether the namespace whose snapshot is `cell` has a pending claim.
#[cfg(test)]
pub(crate) fn is_pending(cell: &SnapshotCell) -> bool {
    pending()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .contains_key(&key(cell))
}

/// Wait, bounded, until `cell` publishes at least `min` or its pending claim
/// finishes. Returns at once when no claim is pending.
pub(crate) async fn wait_for_version(cell: &SnapshotCell, min: u64) {
    let bound = wait_bound();
    if bound.is_zero() || cell.manifest_version() >= min {
        return;
    }
    let receiver = pending()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(&key(cell))
        .cloned();
    let Some(mut receiver) = receiver else {
        return;
    };
    WAITS.fetch_add(1, Ordering::Relaxed);
    let waited = tokio::time::timeout(bound, async {
        // A closed channel (the claim task is gone) also ends the wait.
        let _ = receiver.wait_for(|done| *done).await;
    })
    .await;
    if waited.is_err() {
        TIMEOUTS.fetch_add(1, Ordering::Relaxed);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn a_wait_ends_when_the_pending_claim_lands() {
        let store: std::sync::Arc<dyn object_store::ObjectStore> =
            std::sync::Arc::new(object_store::memory::InMemory::new());
        let paths = namidb_storage::NamespacePaths::new(
            "tenants",
            namidb_core::id::NamespaceId::new("claim-wait").unwrap(),
        );
        let writer = namidb_storage::WriterSession::open(store, paths)
            .await
            .unwrap();
        let cell = std::sync::Arc::new(SnapshotCell::new(writer.owned_snapshot()));
        let head = cell.manifest_version();

        // No pending claim: nothing waits, whatever the client asks.
        let (waits, _) = stats();
        wait_for_version(&cell, head + 5).await;
        assert_eq!(stats().0, waits);

        // A pending claim: the wait lasts until the claim is released.
        let claim = register(&cell);
        assert!(is_pending(&cell));
        let waiter = {
            let cell = std::sync::Arc::clone(&cell);
            tokio::spawn(async move { wait_for_version(&cell, head + 5).await })
        };
        tokio::time::sleep(Duration::from_millis(50)).await;
        assert!(!waiter.is_finished(), "the read waits for the claim");
        drop(claim);
        tokio::time::timeout(Duration::from_secs(5), waiter)
            .await
            .expect("released by the claim")
            .unwrap();
        assert!(!is_pending(&cell));
        assert!(stats().0 > waits);
        // At or below the published version nothing waits either.
        let _claim = register(&cell);
        let (waits, _) = stats();
        wait_for_version(&cell, head).await;
        assert_eq!(stats().0, waits);
    }
}
