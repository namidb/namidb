//! Drop superseded state off the writer's critical section.
//!
//! Installing a commit replaces the writer's [`crate::LoadedManifest`] and
//! publishing replaces the shared snapshot. When the replaced value holds the
//! last reference to a manifest (a `Vec` of SST descriptors with nested
//! property statistics, tens of KB to MBs), its destructor runs wherever the
//! last reference goes: under the writer lock, serializing every other
//! writer behind it. [`defer`] hands such a value to one background thread
//! instead.
//!
//! The channel is bounded ([`QUEUE`]); when it is full (or the thread could
//! not start) the value is dropped inline, as before, so memory never grows
//! without bound behind a slow drop. `NAMIDB_DEFERRED_DROP=0` drops inline
//! always (the 3.6 behaviour).

use std::any::Any;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{sync_channel, SyncSender, TrySendError};
use std::sync::{Mutex, OnceLock};

/// Values waiting for the drop thread before [`defer`] drops inline.
const QUEUE: usize = 1024;

type Boxed = Box<dyn Any + Send>;

static SENDER: OnceLock<Option<Mutex<SyncSender<Boxed>>>> = OnceLock::new();
static DEFERRED: AtomicU64 = AtomicU64::new(0);
static INLINE: AtomicU64 = AtomicU64::new(0);
static DROPPED: AtomicU64 = AtomicU64::new(0);

/// `NAMIDB_DEFERRED_DROP` (default on; `0` drops superseded manifests and
/// snapshots inline under the writer lock, as 3.6.0 did).
pub fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        !std::env::var("NAMIDB_DEFERRED_DROP")
            .is_ok_and(|raw| matches!(raw.trim(), "0" | "false" | "off" | "no"))
    })
}

fn sender() -> Option<&'static Mutex<SyncSender<Boxed>>> {
    SENDER
        .get_or_init(|| {
            let (tx, rx) = sync_channel::<Boxed>(QUEUE);
            std::thread::Builder::new()
                .name("namidb-drop".into())
                .spawn(move || {
                    while let Ok(value) = rx.recv() {
                        drop(value);
                        DROPPED.fetch_add(1, Ordering::Release);
                    }
                })
                .ok()
                .map(|_| Mutex::new(tx))
        })
        .as_ref()
}

/// Drop `value` on the background drop thread (see the module docs). A
/// value whose last reference lives elsewhere only loses one count there.
pub fn defer<T: Send + 'static>(value: T) {
    if !enabled() {
        INLINE.fetch_add(1, Ordering::Relaxed);
        drop(value);
        return;
    }
    let Some(sender) = sender() else {
        INLINE.fetch_add(1, Ordering::Relaxed);
        drop(value);
        return;
    };
    let sent = {
        let sender = sender
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        sender.try_send(Box::new(value))
    };
    match sent {
        Ok(()) => {
            DEFERRED.fetch_add(1, Ordering::Relaxed);
        }
        // Full or gone: drop here, after the sender lock is released.
        Err(TrySendError::Full(value) | TrySendError::Disconnected(value)) => {
            INLINE.fetch_add(1, Ordering::Relaxed);
            drop(value);
        }
    }
}

/// `(values handed to the drop thread, values dropped inline because the
/// queue was full or deferral is off, values the drop thread has dropped)`.
pub fn stats() -> (u64, u64, u64) {
    (
        DEFERRED.load(Ordering::Relaxed),
        INLINE.load(Ordering::Relaxed),
        DROPPED.load(Ordering::Acquire),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    /// Records the thread that ran its destructor.
    struct Probe(Arc<Mutex<Option<std::thread::ThreadId>>>);

    impl Drop for Probe {
        fn drop(&mut self) {
            *self.0.lock().unwrap() = Some(std::thread::current().id());
        }
    }

    #[test]
    fn deferred_value_drops_on_the_drop_thread() {
        let seen = Arc::new(Mutex::new(None));
        defer(Probe(Arc::clone(&seen)));
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        while seen.lock().unwrap().is_none() {
            assert!(std::time::Instant::now() < deadline, "drop never ran");
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        let dropped_on = seen.lock().unwrap().unwrap();
        assert_ne!(dropped_on, std::thread::current().id());
    }
}
