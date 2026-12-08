//! 3.6 gate round 3 (r3-replica, v3-F2): whether a read replica's object
//! store still answers, and failing the replica's store requests fast once it
//! does not.
//!
//! A store outage that drops packets (rather than refusing connections) left
//! every request a replica statement had issued waiting in the HTTP client
//! until its own timeout: reads admitted at the start of the outage hung for
//! the whole statement timeout and could then answer with a snapshot far past
//! the staleness bound. [`LivenessStore`] watches the store instead:
//!
//! * the store is *silent* while at least one request is in flight and none
//!   has had an answer (any response from the store, an error status
//!   included) for [`StoreLiveness::silence`];
//! * the first observation of that silence *declares* the store unreachable
//!   (counted, logged once, [`StoreLiveness::epoch`] moves), and the
//!   declaration holds until the store answers a request again;
//! * while it holds, a statement's request (anything not run under
//!   [`as_probe`]) fails after [`STATEMENT_GRACE`] with a retryable error,
//!   in-flight ones included; the follower's own requests (head checks,
//!   applies, leases: [`as_probe`]) keep the silence budget each, so the
//!   follower finds out quickly when the store is back.
//!
//! Nothing here ever reaches a primary: only a replica's store is wrapped.

use std::future::Future;
use std::ops::Range;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use bytes::Bytes;
use futures::stream::{BoxStream, StreamExt};
use object_store::path::Path;
use object_store::{
    CopyOptions, GetOptions, GetResult, GetResultPayload, ListResult, MultipartUpload, ObjectMeta,
    ObjectStore, PutMultipartOptions, PutOptions, PutPayload, PutResult, RenameOptions,
};
use tokio::time::Instant;

/// How long a statement's request may wait while the store is declared
/// unreachable: enough for a store that has just come back to answer.
pub const STATEMENT_GRACE: Duration = Duration::from_millis(250);

/// How often a waiting request looks at the declaration.
const TICK: Duration = Duration::from_millis(100);

static FAILED_FAST: AtomicU64 = AtomicU64::new(0);
static DECLARED: AtomicU64 = AtomicU64::new(0);

/// Store requests a replica failed because its store was declared
/// unreachable (process-wide).
pub fn failed_fast() -> u64 {
    FAILED_FAST.load(Ordering::Relaxed)
}

/// Times a replica's store was declared unreachable (process-wide).
pub fn declared_outages() -> u64 {
    DECLARED.load(Ordering::Relaxed)
}

tokio::task_local! {
    static PROBE: ();
}

/// Run `fut` as the follower's own store work (head checks, applies,
/// leases): its requests keep the whole silence budget while the store is
/// declared unreachable, so the follower notices the store coming back.
pub async fn as_probe<F: Future>(fut: F) -> F::Output {
    if PROBE.try_with(|_| ()).is_ok() {
        return fut.await;
    }
    PROBE.scope((), fut).await
}

pub(crate) fn is_probe() -> bool {
    PROBE.try_with(|_| ()).is_ok()
}

#[derive(Debug, Default)]
struct LiveState {
    in_flight: usize,
    /// Since when requests have been waiting without any answer.
    silent_since: Option<Instant>,
}

/// The shared view of one replica store. See the module docs.
#[derive(Debug)]
pub struct StoreLiveness {
    silence: Duration,
    statement_grace: Duration,
    state: Mutex<LiveState>,
    declared: AtomicBool,
    epoch: AtomicU64,
}

impl StoreLiveness {
    /// `silence` zero: never declare (every request waits as long as the
    /// inner store makes it).
    pub fn new(silence: Duration) -> Arc<Self> {
        Arc::new(Self {
            silence,
            statement_grace: STATEMENT_GRACE,
            state: Mutex::new(LiveState::default()),
            declared: AtomicBool::new(false),
            epoch: AtomicU64::new(0),
        })
    }

    /// The silence after which the store is declared unreachable.
    pub fn silence(&self) -> Duration {
        self.silence
    }

    /// How many times this store was declared unreachable. A read that saw
    /// it move overlapped an outage.
    pub fn epoch(&self) -> u64 {
        self.epoch.load(Ordering::Acquire)
    }

    /// Whether the store is declared unreachable now (declaring it when the
    /// silence has just run out).
    pub fn unreachable(&self) -> bool {
        if self.silence.is_zero() {
            return false;
        }
        if self.declared.load(Ordering::Acquire) {
            return true;
        }
        let state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let silent = state.in_flight > 0
            && state
                .silent_since
                .is_some_and(|since| since.elapsed() >= self.silence);
        if silent && !self.declared.swap(true, Ordering::AcqRel) {
            self.epoch.fetch_add(1, Ordering::AcqRel);
            DECLARED.fetch_add(1, Ordering::Relaxed);
            tracing::warn!(
                silence_ms = self.silence.as_millis() as u64,
                in_flight = state.in_flight,
                "read replica: the object store has not answered; failing statement reads fast \
                 until it does"
            );
        }
        silent || self.declared.load(Ordering::Acquire)
    }

    fn begin(&self) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        state.in_flight += 1;
        if state.silent_since.is_none() {
            state.silent_since = Some(Instant::now());
        }
    }

    fn end(&self, answered: bool) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        state.in_flight = state.in_flight.saturating_sub(1);
        if answered {
            state.silent_since = (state.in_flight > 0).then(Instant::now);
            if self.declared.swap(false, Ordering::AcqRel) {
                tracing::info!("read replica: the object store answers again");
            }
        } else if state.in_flight == 0 && !self.declared.load(Ordering::Acquire) {
            state.silent_since = None;
        }
    }

    /// Run one store request under the watch.
    async fn watch<T>(
        &self,
        location: &str,
        fut: impl Future<Output = object_store::Result<T>>,
    ) -> object_store::Result<T> {
        if self.silence.is_zero() {
            return fut.await;
        }
        let grace = if is_probe() {
            self.silence
        } else {
            self.statement_grace
        };
        let started = Instant::now();
        self.begin();
        let mut ending = Ending {
            live: self,
            answered: false,
        };
        tokio::pin!(fut);
        loop {
            tokio::select! {
                biased;
                result = &mut fut => {
                    ending.answered = answered(&result);
                    return result;
                }
                () = tokio::time::sleep(TICK) => {
                    if started.elapsed() >= grace && self.unreachable() {
                        FAILED_FAST.fetch_add(1, Ordering::Relaxed);
                        return Err(unreachable_error(location));
                    }
                }
            }
        }
    }
}

struct Ending<'a> {
    live: &'a StoreLiveness,
    answered: bool,
}

impl Drop for Ending<'_> {
    fn drop(&mut self) {
        self.live.end(self.answered);
    }
}

/// Whether the store answered (any response, an error status included).
fn answered<T>(result: &object_store::Result<T>) -> bool {
    match result {
        Ok(_) => true,
        Err(e) => matches!(
            e,
            object_store::Error::NotFound { .. }
                | object_store::Error::AlreadyExists { .. }
                | object_store::Error::Precondition { .. }
                | object_store::Error::NotModified { .. }
                | object_store::Error::PermissionDenied { .. }
                | object_store::Error::Unauthenticated { .. }
        ),
    }
}

/// The error a request fails with while the store is declared unreachable.
#[derive(Debug)]
pub struct StoreUnreachable {
    location: String,
}

impl std::fmt::Display for StoreUnreachable {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "the object store has not answered this read replica (reading {}); retry, or read \
             from the primary",
            self.location
        )
    }
}

impl std::error::Error for StoreUnreachable {}

fn unreachable_error(location: &str) -> object_store::Error {
    object_store::Error::Generic {
        store: "ReplicaStore",
        source: Box::new(StoreUnreachable {
            location: location.to_string(),
        }),
    }
}

/// Wraps a replica's store with a [`StoreLiveness`] watch on its reads.
/// Writes (leases only, on a replica) pass through unwatched.
#[derive(Debug)]
pub struct LivenessStore {
    inner: Arc<dyn ObjectStore>,
    live: Arc<StoreLiveness>,
}

impl LivenessStore {
    pub fn wrap(inner: Arc<dyn ObjectStore>, live: Arc<StoreLiveness>) -> Arc<dyn ObjectStore> {
        Arc::new(Self { inner, live })
    }
}

impl std::fmt::Display for LivenessStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "LivenessStore({})", self.inner)
    }
}

/// Watch every item of a streamed answer (a body's chunks, a listing's
/// pages) as one request.
fn watched_stream<T: Send + 'static>(
    stream: BoxStream<'static, object_store::Result<T>>,
    live: Arc<StoreLiveness>,
    location: String,
    probe: bool,
) -> BoxStream<'static, object_store::Result<T>> {
    futures::stream::unfold(Some(stream), move |stream| {
        let live = Arc::clone(&live);
        let location = location.clone();
        async move {
            let mut stream = stream?;
            let next = async {
                match stream.next().await {
                    Some(chunk) => chunk.map(Some),
                    None => Ok(None),
                }
            };
            let next = if probe {
                as_probe(live.watch(&location, next)).await
            } else {
                live.watch(&location, next).await
            };
            match next {
                Ok(Some(chunk)) => Some((Ok(chunk), Some(stream))),
                Ok(None) => None,
                Err(e) => Some((Err(e), None)),
            }
        }
    })
    .boxed()
}

#[async_trait::async_trait]
impl ObjectStore for LivenessStore {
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
        let mut result = self
            .live
            .watch(location.as_ref(), self.inner.get_opts(location, options))
            .await?;
        if self.live.silence.is_zero() {
            return Ok(result);
        }
        if let GetResultPayload::Stream(_) = &result.payload {
            let GetResultPayload::Stream(stream) = std::mem::replace(
                &mut result.payload,
                GetResultPayload::Stream(futures::stream::empty().boxed()),
            ) else {
                unreachable!("checked above")
            };
            result.payload = GetResultPayload::Stream(watched_stream(
                stream,
                Arc::clone(&self.live),
                location.to_string(),
                is_probe(),
            ));
        }
        Ok(result)
    }

    async fn get_ranges(
        &self,
        location: &Path,
        ranges: &[Range<u64>],
    ) -> object_store::Result<Vec<Bytes>> {
        self.live
            .watch(location.as_ref(), self.inner.get_ranges(location, ranges))
            .await
    }

    fn delete_stream(
        &self,
        locations: BoxStream<'static, object_store::Result<Path>>,
    ) -> BoxStream<'static, object_store::Result<Path>> {
        self.inner.delete_stream(locations)
    }

    fn list(&self, prefix: Option<&Path>) -> BoxStream<'static, object_store::Result<ObjectMeta>> {
        let stream = self.inner.list(prefix);
        if self.live.silence.is_zero() {
            return stream;
        }
        let location = prefix.map(|p| p.to_string()).unwrap_or_default();
        watched_stream(stream, Arc::clone(&self.live), location, is_probe())
    }

    fn list_with_offset(
        &self,
        prefix: Option<&Path>,
        offset: &Path,
    ) -> BoxStream<'static, object_store::Result<ObjectMeta>> {
        let stream = self.inner.list_with_offset(prefix, offset);
        if self.live.silence.is_zero() {
            return stream;
        }
        let location = prefix.map(|p| p.to_string()).unwrap_or_default();
        watched_stream(stream, Arc::clone(&self.live), location, is_probe())
    }

    async fn list_with_delimiter(&self, prefix: Option<&Path>) -> object_store::Result<ListResult> {
        let location = prefix.map(|p| p.to_string()).unwrap_or_default();
        self.live
            .watch(&location, self.inner.list_with_delimiter(prefix))
            .await
    }

    async fn copy_opts(
        &self,
        from: &Path,
        to: &Path,
        options: CopyOptions,
    ) -> object_store::Result<()> {
        self.inner.copy_opts(from, to, options).await
    }

    async fn rename_opts(
        &self,
        from: &Path,
        to: &Path,
        options: RenameOptions,
    ) -> object_store::Result<()> {
        self.inner.rename_opts(from, to, options).await
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use object_store::memory::InMemory;
    use object_store::ObjectStoreExt;
    use std::sync::atomic::AtomicUsize;

    /// Delegating store whose GETs hang while `blocked` is set (a store that
    /// drops packets), or whose path contains `slow_part`, counting the GETs
    /// that reached it.
    #[derive(Debug)]
    struct Blockable {
        inner: InMemory,
        blocked: AtomicBool,
        slow_part: Mutex<Option<&'static str>>,
        gets: AtomicUsize,
    }

    impl std::fmt::Display for Blockable {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("Blockable")
        }
    }

    #[async_trait::async_trait]
    impl ObjectStore for Blockable {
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
            let slow = |b: &Self| {
                b.slow_part
                    .lock()
                    .unwrap()
                    .is_some_and(|part| location.as_ref().contains(part))
            };
            while self.blocked.load(Ordering::SeqCst) || slow(self) {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
            self.inner.get_opts(location, options).await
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

    async fn setup(
        silence: Duration,
    ) -> (Arc<Blockable>, Arc<StoreLiveness>, Arc<dyn ObjectStore>) {
        let blockable = Arc::new(Blockable {
            inner: InMemory::new(),
            blocked: AtomicBool::new(false),
            slow_part: Mutex::new(None),
            gets: AtomicUsize::new(0),
        });
        blockable
            .inner
            .put(&Path::from("ns/a"), PutPayload::from_static(b"abc"))
            .await
            .unwrap();
        blockable
            .inner
            .put(&Path::from("ns/slow"), PutPayload::from_static(b"s"))
            .await
            .unwrap();
        let live = StoreLiveness::new(silence);
        let inner: Arc<dyn ObjectStore> = blockable.clone();
        let store = LivenessStore::wrap(inner, Arc::clone(&live));
        (blockable, live, store)
    }

    /// v3-F2: a statement's read issued just before the store goes silent
    /// fails once the silence is declared (not at the client's own timeout),
    /// and every later statement read fails within the grace, while the
    /// store answering again clears the declaration at once.
    #[tokio::test(start_paused = true)]
    async fn a_silent_store_fails_statement_reads_fast_and_recovers() {
        let silence = Duration::from_secs(2);
        let (blockable, live, store) = setup(silence).await;
        assert_eq!(
            store
                .get(&Path::from("ns/a"))
                .await
                .unwrap()
                .bytes()
                .await
                .unwrap()
                .as_ref(),
            b"abc"
        );
        blockable.blocked.store(true, Ordering::SeqCst);
        let started = Instant::now();
        let err = store
            .get_range(&Path::from("ns/a"), 0..2)
            .await
            .unwrap_err();
        let waited = started.elapsed();
        assert!(err.to_string().contains("has not answered"), "{err}");
        assert!(
            waited >= silence && waited <= silence + 2 * TICK,
            "{waited:?}"
        );
        assert!(live.unreachable());
        assert_eq!(live.epoch(), 1);
        // Declared: the next statement read fails within the grace, at most
        // one request reaches the store for it.
        let before = blockable.gets.load(Ordering::SeqCst);
        let started = Instant::now();
        assert!(store.head(&Path::from("ns/a")).await.is_err());
        assert!(
            started.elapsed() <= STATEMENT_GRACE + 2 * TICK,
            "{:?}",
            started.elapsed()
        );
        assert_eq!(blockable.gets.load(Ordering::SeqCst) - before, 1);
        // A probe keeps the whole silence budget.
        let started = Instant::now();
        assert!(as_probe(store.head(&Path::from("ns/a"))).await.is_err());
        assert!(started.elapsed() >= silence, "{:?}", started.elapsed());
        // The store answers again: the first answered request clears it.
        blockable.blocked.store(false, Ordering::SeqCst);
        store.head(&Path::from("ns/a")).await.unwrap();
        assert!(!live.unreachable());
        assert_eq!(live.epoch(), 1);
        // A read slower than the statement grace but answered within the
        // silence is never cut short.
        blockable.blocked.store(true, Ordering::SeqCst);
        let slow = {
            let store = Arc::clone(&store);
            tokio::spawn(async move { store.head(&Path::from("ns/a")).await })
        };
        tokio::time::sleep(silence / 2).await;
        blockable.blocked.store(false, Ordering::SeqCst);
        slow.await.unwrap().unwrap();
        assert!(!live.unreachable());
    }

    /// `NAMIDB_REPLICA_STORE_SILENCE=0`: nothing is declared and a hung read
    /// waits as long as the inner store makes it (3.6.0-rc3).
    #[tokio::test(start_paused = true)]
    async fn zero_silence_never_declares() {
        let (blockable, live, store) = setup(Duration::ZERO).await;
        blockable.blocked.store(true, Ordering::SeqCst);
        let hung = tokio::time::timeout(
            Duration::from_secs(30),
            store.get_range(&Path::from("ns/a"), 0..2),
        )
        .await;
        assert!(hung.is_err(), "the knob off waits as before");
        assert!(!live.unreachable());
        assert_eq!(live.epoch(), 0);
    }

    /// A slow request is never cut short while other requests are answered
    /// (a large download on a busy, healthy store), and a probe that runs
    /// longer than the silence alone does declare.
    #[tokio::test(start_paused = true)]
    async fn answers_from_other_requests_keep_the_store_alive() {
        let silence = Duration::from_secs(1);
        let (blockable, live, store) = setup(silence).await;
        *blockable.slow_part.lock().unwrap() = Some("slow");
        let slow = {
            let store = Arc::clone(&store);
            tokio::spawn(async move { store.get(&Path::from("ns/slow")).await.map(|_| ()) })
        };
        for _ in 0..20 {
            tokio::time::sleep(Duration::from_millis(200)).await;
            store.head(&Path::from("ns/a")).await.unwrap();
        }
        assert!(!live.unreachable());
        *blockable.slow_part.lock().unwrap() = None;
        slow.await.unwrap().unwrap();
        assert_eq!(live.epoch(), 0);
        assert!(!is_probe());
    }

    /// A body that stops mid-stream counts as silence: the statement reading
    /// it fails once the silence is declared.
    #[tokio::test(start_paused = true)]
    async fn a_body_that_stops_mid_stream_is_silence() {
        let silence = Duration::from_secs(1);
        let live = StoreLiveness::new(silence);
        let stalled: BoxStream<'static, object_store::Result<Bytes>> =
            futures::stream::once(async { Ok(Bytes::from_static(b"x")) })
                .chain(futures::stream::pending())
                .boxed();
        let mut stream = watched_stream(stalled, Arc::clone(&live), "ns/b".into(), false);
        assert_eq!(stream.next().await.unwrap().unwrap().as_ref(), b"x");
        let started = Instant::now();
        assert!(stream.next().await.unwrap().is_err());
        assert!(started.elapsed() <= silence + 2 * TICK);
        assert!(stream.next().await.is_none());
        assert_eq!(live.epoch(), 1);
    }
}
