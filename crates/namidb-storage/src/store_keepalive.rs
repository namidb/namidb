//! Keep a remote object store's connections warm while the engine is used.
//!
//! The HTTP client closes connections idle for longer than its pool idle
//! timeout (60 s, `NAMIDB_STORE_POOL_IDLE_TIMEOUT`), and object-store front
//! ends commonly close idle keep-alive connections after a similar time. A
//! statement that arrives after a minute or two without traffic then opened
//! every connection it needed again (TCP and TLS handshakes, two to three
//! round trips each) on its critical path, once per wave of concurrent
//! reads, even when the data it read was resident everywhere else.
//!
//! While statements have run in the last
//! `NAMIDB_STORE_KEEPALIVE_ACTIVE_SECS` (default 900), a background task
//! sends `NAMIDB_STORE_KEEPALIVE_CONNECTIONS` (default 4) concurrent HEAD
//! requests of one fixed key every `NAMIDB_STORE_KEEPALIVE_SECS` (default
//! 20; `0` turns it off, the 3.5.5 behaviour). The key need not exist: a
//! 404 answer keeps the connection as well as a 200. Each ping is bounded by
//! a 5 s timeout and never retried; a store that is dropped ends its task.
//! An engine with no statements for the active window sends nothing, so
//! idle engines do not generate requests.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock, Weak};
use std::time::{Duration, Instant};

use object_store::path::Path;
use object_store::{ObjectStore, ObjectStoreExt};

/// Env knob for [`interval`], in seconds (`0` disables the keep-alive).
pub const KEEPALIVE_SECS_ENV: &str = "NAMIDB_STORE_KEEPALIVE_SECS";
/// Env knob for [`connections`].
pub const KEEPALIVE_CONNECTIONS_ENV: &str = "NAMIDB_STORE_KEEPALIVE_CONNECTIONS";
/// Env knob for [`active_window`], in seconds.
pub const KEEPALIVE_ACTIVE_SECS_ENV: &str = "NAMIDB_STORE_KEEPALIVE_ACTIVE_SECS";

/// Default ping interval: well inside a 60 s idle timeout.
pub const DEFAULT_INTERVAL: Duration = Duration::from_secs(20);
/// Default connections kept warm.
pub const DEFAULT_CONNECTIONS: usize = 4;
/// Default window after the last statement during which pings are sent.
pub const DEFAULT_ACTIVE_WINDOW: Duration = Duration::from_secs(900);
/// Longest a single ping may take.
const PING_TIMEOUT: Duration = Duration::from_secs(5);
/// The key every ping asks for.
pub const KEEPALIVE_KEY: &str = ".namidb-keepalive";

fn env_secs(name: &str) -> Option<u64> {
    std::env::var(name)
        .ok()
        .and_then(|value| value.trim().trim_end_matches('s').parse::<u64>().ok())
}

/// Ping interval (`NAMIDB_STORE_KEEPALIVE_SECS`, 1 to 3600 s); `None` when
/// the keep-alive is off.
pub fn interval() -> Option<Duration> {
    static INTERVAL: OnceLock<Option<Duration>> = OnceLock::new();
    *INTERVAL.get_or_init(|| parse_interval(env_secs(KEEPALIVE_SECS_ENV)))
}

fn parse_interval(raw: Option<u64>) -> Option<Duration> {
    match raw {
        Some(0) => None,
        Some(secs) => Some(Duration::from_secs(secs.min(3_600))),
        None => Some(DEFAULT_INTERVAL),
    }
}

/// Concurrent pings per tick (`NAMIDB_STORE_KEEPALIVE_CONNECTIONS`, 1 to 32).
pub fn connections() -> usize {
    static CONNECTIONS: OnceLock<usize> = OnceLock::new();
    *CONNECTIONS.get_or_init(|| {
        std::env::var(KEEPALIVE_CONNECTIONS_ENV)
            .ok()
            .and_then(|value| value.trim().parse::<usize>().ok())
            .filter(|connections| *connections > 0)
            .unwrap_or(DEFAULT_CONNECTIONS)
            .min(32)
    })
}

/// How long after the last statement pings continue
/// (`NAMIDB_STORE_KEEPALIVE_ACTIVE_SECS`).
pub fn active_window() -> Duration {
    static WINDOW: OnceLock<Duration> = OnceLock::new();
    *WINDOW.get_or_init(|| {
        env_secs(KEEPALIVE_ACTIVE_SECS_ENV)
            .map(Duration::from_secs)
            .unwrap_or(DEFAULT_ACTIVE_WINDOW)
    })
}

fn anchor() -> Instant {
    static ANCHOR: OnceLock<Instant> = OnceLock::new();
    *ANCHOR.get_or_init(Instant::now)
}

/// Milliseconds since [`anchor`] of the last statement, plus one (0: never).
static LAST_FOREGROUND_MS: AtomicU64 = AtomicU64::new(0);
static PINGS_OK: AtomicU64 = AtomicU64::new(0);
static PINGS_FAILED: AtomicU64 = AtomicU64::new(0);
static TICKS_SKIPPED_IDLE: AtomicU64 = AtomicU64::new(0);

/// Record that a statement is running now (called on every read
/// admission; one relaxed store).
pub fn note_foreground() {
    let ms = anchor().elapsed().as_millis() as u64;
    LAST_FOREGROUND_MS.store(ms.saturating_add(1), Ordering::Relaxed);
}

/// Whether a statement ran within `window` of now.
pub fn recently_active(window: Duration) -> bool {
    let last = LAST_FOREGROUND_MS.load(Ordering::Relaxed);
    if last == 0 {
        return false;
    }
    let now = anchor().elapsed().as_millis() as u64;
    now.saturating_sub(last - 1) <= window.as_millis() as u64
}

/// Keep-alive counters.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct KeepaliveStats {
    /// Pings answered (any HTTP answer, 404 included).
    pub pings_ok: u64,
    /// Pings that failed or timed out.
    pub pings_failed: u64,
    /// Ticks skipped because no statement ran within the active window.
    pub ticks_skipped_idle: u64,
}

/// Read the counters.
pub fn stats() -> KeepaliveStats {
    KeepaliveStats {
        pings_ok: PINGS_OK.load(Ordering::Relaxed),
        pings_failed: PINGS_FAILED.load(Ordering::Relaxed),
        ticks_skipped_idle: TICKS_SKIPPED_IDLE.load(Ordering::Relaxed),
    }
}

/// Start the keep-alive task of a remote `store` when the keep-alive is on
/// and a Tokio runtime is running. The task holds the store weakly and ends
/// once it is dropped.
pub fn spawn_for(store: &Arc<dyn ObjectStore>) {
    let Some(every) = interval() else {
        return;
    };
    let Ok(runtime) = tokio::runtime::Handle::try_current() else {
        return;
    };
    let weak = Arc::downgrade(store);
    runtime.spawn(keep_warm(weak, every, connections(), active_window()));
}

/// The keep-alive loop of one store (see the module docs).
pub async fn keep_warm(
    store: Weak<dyn ObjectStore>,
    every: Duration,
    connections: usize,
    window: Duration,
) {
    keep_warm_while(store, every, connections, move || recently_active(window)).await
}

/// [`keep_warm`] with the activity test supplied by the caller.
async fn keep_warm_while(
    store: Weak<dyn ObjectStore>,
    every: Duration,
    connections: usize,
    active: impl Fn() -> bool,
) {
    let key = Path::from(KEEPALIVE_KEY);
    loop {
        tokio::time::sleep(every).await;
        let Some(store) = store.upgrade() else {
            return;
        };
        if !active() {
            TICKS_SKIPPED_IDLE.fetch_add(1, Ordering::Relaxed);
            continue;
        }
        let pings = (0..connections.max(1)).map(|_| {
            let store = Arc::clone(&store);
            let key = key.clone();
            async move { tokio::time::timeout(PING_TIMEOUT, store.head(&key)).await }
        });
        for outcome in futures::future::join_all(pings).await {
            match outcome {
                Ok(Ok(_)) | Ok(Err(object_store::Error::NotFound { .. })) => {
                    PINGS_OK.fetch_add(1, Ordering::Relaxed);
                }
                Ok(Err(error)) => {
                    PINGS_FAILED.fetch_add(1, Ordering::Relaxed);
                    tracing::debug!(%error, "object store keep-alive ping failed");
                }
                Err(_) => {
                    PINGS_FAILED.fetch_add(1, Ordering::Relaxed);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;

    use futures::stream::BoxStream;
    use object_store::memory::InMemory;
    use object_store::{
        CopyOptions, GetOptions, GetResult, ListResult, MultipartUpload, ObjectMeta,
        PutMultipartOptions, PutOptions, PutPayload, PutResult,
    };

    #[test]
    fn interval_parses() {
        assert_eq!(parse_interval(None), Some(DEFAULT_INTERVAL));
        assert_eq!(parse_interval(Some(0)), None);
        assert_eq!(parse_interval(Some(5)), Some(Duration::from_secs(5)));
        assert_eq!(
            parse_interval(Some(99_999)),
            Some(Duration::from_secs(3_600))
        );
    }

    /// Counts GET/HEAD requests and the most in flight at once.
    #[derive(Debug, Default)]
    struct CountingStore {
        inner: InMemory,
        gets: AtomicUsize,
        in_flight: AtomicUsize,
        max_in_flight: AtomicUsize,
    }

    impl std::fmt::Display for CountingStore {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            write!(f, "CountingStore")
        }
    }

    #[async_trait::async_trait]
    impl ObjectStore for CountingStore {
        async fn put_opts(
            &self,
            location: &Path,
            payload: PutPayload,
            opts: PutOptions,
        ) -> object_store::Result<PutResult> {
            self.inner.put_opts(location, payload, opts).await
        }
        async fn put_multipart_opts(
            &self,
            location: &Path,
            opts: PutMultipartOptions,
        ) -> object_store::Result<Box<dyn MultipartUpload>> {
            self.inner.put_multipart_opts(location, opts).await
        }
        async fn get_opts(
            &self,
            location: &Path,
            options: GetOptions,
        ) -> object_store::Result<GetResult> {
            self.gets.fetch_add(1, Ordering::SeqCst);
            let now = self.in_flight.fetch_add(1, Ordering::SeqCst) + 1;
            self.max_in_flight.fetch_max(now, Ordering::SeqCst);
            tokio::time::sleep(Duration::from_millis(5)).await;
            let result = self.inner.get_opts(location, options).await;
            self.in_flight.fetch_sub(1, Ordering::SeqCst);
            result
        }
        fn delete_stream(
            &self,
            locations: BoxStream<'static, object_store::Result<Path>>,
        ) -> BoxStream<'static, object_store::Result<Path>> {
            self.inner.delete_stream(locations)
        }
        fn list(
            &self,
            prefix: Option<&Path>,
        ) -> BoxStream<'static, object_store::Result<ObjectMeta>> {
            self.inner.list(prefix)
        }
        async fn list_with_delimiter(
            &self,
            prefix: Option<&Path>,
        ) -> object_store::Result<ListResult> {
            self.inner.list_with_delimiter(prefix).await
        }
        async fn copy_opts(
            &self,
            from: &Path,
            to: &Path,
            options: CopyOptions,
        ) -> object_store::Result<()> {
            self.inner.copy_opts(from, to, options).await
        }
    }

    #[tokio::test]
    async fn pings_only_while_active_and_ends_with_the_store() {
        use std::sync::atomic::AtomicBool;
        let counting = Arc::new(CountingStore::default());
        let store: Arc<dyn ObjectStore> = counting.clone();
        let active = Arc::new(AtomicBool::new(false));
        let probe = {
            let active = Arc::clone(&active);
            move || active.load(Ordering::SeqCst)
        };
        let before = stats();
        let task = tokio::spawn(keep_warm_while(
            Arc::downgrade(&store),
            Duration::from_millis(20),
            3,
            probe,
        ));
        // Idle: nothing is sent.
        tokio::time::sleep(Duration::from_millis(120)).await;
        assert_eq!(counting.gets.load(Ordering::SeqCst), 0, "idle: no ping");
        assert!(stats().ticks_skipped_idle > before.ticks_skipped_idle);

        // Active: every tick sends `connections` concurrent HEADs.
        active.store(true, Ordering::SeqCst);
        tokio::time::sleep(Duration::from_millis(150)).await;
        active.store(false, Ordering::SeqCst);
        tokio::time::sleep(Duration::from_millis(60)).await;
        let gets = counting.gets.load(Ordering::SeqCst);
        assert!(gets >= 3, "{gets} pings");
        assert_eq!(gets % 3, 0, "whole ticks of three");
        assert_eq!(counting.max_in_flight.load(Ordering::SeqCst), 3);
        assert!(
            stats().pings_ok >= before.pings_ok + 3,
            "404 counts as answered"
        );

        // Dropping the store ends the task.
        drop(store);
        drop(counting);
        tokio::time::timeout(Duration::from_secs(2), task)
            .await
            .expect("the task ends once the store is dropped")
            .unwrap();
    }

    #[test]
    fn activity_window_follows_the_last_statement() {
        // Only this test writes the clock directly; statements elsewhere
        // can only make it more recent.
        note_foreground();
        assert!(recently_active(Duration::from_secs(60)));
    }
}
