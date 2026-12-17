//! Bounds on serving a search index while unflushed writes touch its corpus.
//!
//! A full-text read merges the memtable's documents of the indexed label into
//! the index answer (scored from their memtable values, with the corpus
//! statistics corrected for them), so a write no longer turns the next
//! `search.bm25` into an `O(corpus)` scan. That merge costs `O(fresh
//! documents)` per query; past [`fresh_text_max_docs`] the reads of a
//! committed memtable share one analysis of its documents instead (3.8;
//! before, each read took the exact flat scan), built by the first read and
//! carried from one committed memtable to the next over the ids each commit
//! changed (so reads during a bulk load do not re-analyse every unflushed
//! document after each commit), and ask the namespace's flush loop for an
//! early flush, which folds the documents into the index and restores the
//! native route. A read whose memtable has no analysis to carry on its own
//! chain (a background flush started a new one, a commit did not compute
//! its text changes) carries the newest analysis the writer built for the
//! index over the rows that differ between the two memtables, forgetting
//! the rows a flush released; at most two analyses of whole memtables are
//! built at a time, and a read past the bound that needs one waits for a
//! slot (within the bound it merges its documents by itself). The
//! analyses are bounded together by [`fresh_text_shared_max_bytes`]. A read
//! that cannot use a shared analysis (a transaction overlay, native filter
//! groups, the memory bound) still takes the exact flat scan past the
//! bound, counts it and logs it once per snapshot.

use std::collections::HashSet;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};

/// Default fresh-document bound of one full-text read.
pub const DEFAULT_FRESH_TEXT_MAX_DOCS: usize = 5_000;

/// Fresh documents a full-text read collects on its own; past it the reads
/// of a committed memtable share one analysis, or take the flat scan
/// (`NAMIDB_SEARCH_FRESH_TEXT_MAX_DOCS`, default 5 000; 0 never merges).
pub fn fresh_text_max_docs() -> usize {
    static VALUE: OnceLock<usize> = OnceLock::new();
    *VALUE.get_or_init(|| {
        std::env::var("NAMIDB_SEARCH_FRESH_TEXT_MAX_DOCS")
            .ok()
            .and_then(|value| value.trim().parse::<usize>().ok())
            .unwrap_or(DEFAULT_FRESH_TEXT_MAX_DOCS)
    })
}

/// `NAMIDB_SEARCH_FRESH_TEXT_SHARED_MAX_BYTES`: the most memory the shared
/// analyses of unflushed full-text documents (see
/// [`fresh_text_max_docs`]) may hold together in the process. Default: an
/// eighth of the process memory ceiling (`NAMIDB_MEMORY_MAX_BYTES`), or
/// 1 GiB without one. An analysis that would pass it is not built: its reads
/// take the exact scan past the bound, as before 3.8.
pub const FRESH_TEXT_SHARED_MAX_BYTES_ENV: &str = "NAMIDB_SEARCH_FRESH_TEXT_SHARED_MAX_BYTES";
const DEFAULT_FRESH_TEXT_SHARED_MAX_BYTES: usize = 1 << 30;
const FRESH_TEXT_SHARED_CEILING_DIVISOR: usize = 8;

static FRESH_TEXT_SHARED_BYTES: AtomicUsize = AtomicUsize::new(0);

/// The bound of [`FRESH_TEXT_SHARED_MAX_BYTES_ENV`].
pub fn fresh_text_shared_max_bytes() -> usize {
    static CONFIGURED: OnceLock<Option<usize>> = OnceLock::new();
    #[cfg(test)]
    if let Some(bytes) = test_shared_max_bytes() {
        return bytes;
    }
    let configured = *CONFIGURED.get_or_init(|| {
        std::env::var(FRESH_TEXT_SHARED_MAX_BYTES_ENV)
            .ok()
            .and_then(|value| value.trim().replace('_', "").parse::<usize>().ok())
    });
    configured.unwrap_or_else(|| match crate::cache_budget::memory_ceiling_bytes() {
        0 => DEFAULT_FRESH_TEXT_SHARED_MAX_BYTES,
        ceiling => ceiling / FRESH_TEXT_SHARED_CEILING_DIVISOR,
    })
}

#[cfg(test)]
static TEST_SHARED_MAX_BYTES: AtomicUsize = AtomicUsize::new(usize::MAX);

#[cfg(test)]
fn test_shared_max_bytes() -> Option<usize> {
    match TEST_SHARED_MAX_BYTES.load(Ordering::Relaxed) {
        usize::MAX => None,
        bytes => Some(bytes),
    }
}

/// Tests: override the bound (`None` restores the configured one).
#[cfg(all(test, feature = "text-index"))]
pub(crate) fn set_fresh_text_shared_max_bytes_for_tests(bytes: Option<usize>) {
    TEST_SHARED_MAX_BYTES.store(bytes.unwrap_or(usize::MAX), Ordering::Relaxed);
}

/// Bytes the shared analyses of unflushed full-text documents hold now.
pub fn fresh_text_shared_bytes() -> usize {
    FRESH_TEXT_SHARED_BYTES.load(Ordering::Relaxed)
}

/// Whether `bytes` more would still fit the bound (a check before work that
/// is then charged with [`FreshTextCharge`]).
#[cfg(feature = "text-index")]
pub(crate) fn fresh_text_fits(bytes: usize) -> bool {
    fresh_text_shared_bytes().saturating_add(bytes) <= fresh_text_shared_max_bytes()
}

/// Memory held by a part of a shared analysis, counted in
/// [`fresh_text_shared_bytes`] until it is dropped.
#[cfg(feature = "text-index")]
#[derive(Debug)]
pub(crate) struct FreshTextCharge(usize);

#[cfg(feature = "text-index")]
impl FreshTextCharge {
    /// Charge `bytes`; `None` when they would pass the bound.
    pub(crate) fn try_new(bytes: usize) -> Option<Self> {
        let max = fresh_text_shared_max_bytes();
        let mut current = FRESH_TEXT_SHARED_BYTES.load(Ordering::Relaxed);
        loop {
            let next = current.checked_add(bytes).filter(|next| *next <= max)?;
            match FRESH_TEXT_SHARED_BYTES.compare_exchange_weak(
                current,
                next,
                Ordering::AcqRel,
                Ordering::Relaxed,
            ) {
                Ok(_) => return Some(Self(bytes)),
                Err(actual) => current = actual,
            }
        }
    }
}

#[cfg(feature = "text-index")]
impl Drop for FreshTextCharge {
    fn drop(&mut self) {
        FRESH_TEXT_SHARED_BYTES.fetch_sub(self.0, Ordering::AcqRel);
    }
}

/// An analysis was not built because it would pass
/// [`fresh_text_shared_max_bytes`]: logged once per minute, an early flush
/// requested (the reads take the exact scan past the bound meanwhile).
#[cfg(feature = "text-index")]
pub(crate) fn note_shared_over_bound(namespace: &str, index: &str) {
    static LAST: Mutex<Option<std::time::Instant>> = Mutex::new(None);
    let first = {
        let mut last = LAST.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        let due = last.is_none_or(|at| at.elapsed() >= std::time::Duration::from_secs(60));
        if due {
            *last = Some(std::time::Instant::now());
        }
        due
    };
    if first {
        tracing::warn!(
            namespace,
            index,
            held_bytes = fresh_text_shared_bytes(),
            max_bytes = fresh_text_shared_max_bytes(),
            setting = FRESH_TEXT_SHARED_MAX_BYTES_ENV,
            "full-text analysis of unflushed documents would pass its memory bound; \
             reads past the fresh-document bound take the exact scan until the flush"
        );
    }
    request_flush(namespace);
}

fn flush_notify() -> &'static tokio::sync::Notify {
    static NOTIFY: OnceLock<tokio::sync::Notify> = OnceLock::new();
    NOTIFY.get_or_init(tokio::sync::Notify::new)
}

fn flush_requests() -> &'static Mutex<HashSet<String>> {
    static REQUESTS: OnceLock<Mutex<HashSet<String>>> = OnceLock::new();
    REQUESTS.get_or_init(|| Mutex::new(HashSet::new()))
}

/// Ask the flush loop of `namespace` for an early flush. Non-blocking and
/// coalesced: repeated requests before the loop wakes are one flush. A
/// request made while the loop is busy stays recorded, and the next request
/// wakes it again.
pub fn request_flush(namespace: &str) {
    flush_requests()
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .insert(namespace.to_string());
    flush_notify().notify_waiters();
}

/// Resolves when some namespace asked for an early flush; the loop then
/// calls [`take_flush_request`] for its own namespace.
pub async fn flush_requested() {
    flush_notify().notified().await;
}

/// Whether `namespace` asked for an early flush since the last call (and
/// clears the request).
pub fn take_flush_request(namespace: &str) -> bool {
    flush_requests()
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .remove(namespace)
}

/// Record a read that found more fresh documents than it merges: counted
/// in `/metrics`, logged once per `(namespace, snapshot)`, and an early flush
/// requested.
#[cfg(feature = "text-index")]
pub(crate) fn note_overflow(
    namespace: &str,
    index: &str,
    snapshot_key: (u64, usize),
    fresh: usize,
) {
    crate::route_telemetry::record_text_fresh_overflow();
    static LOGGED: OnceLock<Mutex<Option<(String, u64, usize)>>> = OnceLock::new();
    let key = (namespace.to_string(), snapshot_key.0, snapshot_key.1);
    let first = {
        let mut logged = LOGGED
            .get_or_init(|| Mutex::new(None))
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if logged.as_ref() == Some(&key) {
            false
        } else {
            *logged = Some(key);
            true
        }
    };
    if first {
        tracing::info!(
            namespace,
            index,
            fresh_documents = fresh,
            limit = fresh_text_max_docs(),
            "full-text read takes the exact scan: more unflushed documents than it merges; \
             early flush requested"
        );
    }
    request_flush(namespace);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn a_flush_request_wakes_the_loop_once_per_namespace() {
        let waiter = tokio::spawn(flush_requested());
        tokio::task::yield_now().await;
        request_flush("fresh-a");
        request_flush("fresh-a");
        tokio::time::timeout(std::time::Duration::from_secs(5), waiter)
            .await
            .expect("woken")
            .unwrap();
        assert!(take_flush_request("fresh-a"));
        assert!(!take_flush_request("fresh-a"));
        assert!(!take_flush_request("fresh-b"));
    }
}
