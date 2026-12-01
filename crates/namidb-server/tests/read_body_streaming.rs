//! 3.6 gate r4 (T03.B): a large read result's HTTP body is built on the
//! query's thread, one row's JSON map at a time, instead of as one
//! `serde_json` tree of the whole result on the runtime worker.
//!
//! The process allocator is wrapped to track the live heap, so the test can
//! see how much the response path holds at its peak: with the rc4 path
//! (`NAMIDB_HTTP_READ_BODY=legacy`) the rows, the whole tree and the text
//! are live together; streamed, the tree never exists. Both bodies must be
//! byte for byte the same. A pure-compute statement also makes no store
//! request at all (its open-time warm-up is the only reader of the store).
//!
//! One test function per binary: the heap counters are process-wide.

use std::alloc::{GlobalAlloc, Layout, System};
use std::fmt;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;

use axum::body::{to_bytes, Body};
use axum::http::{Request, StatusCode};
use futures::stream::BoxStream;
use namidb_core::id::NamespaceId;
use namidb_server::{build_router, set_read_body_on_query_thread_for_tests, AppState};
use namidb_storage::{NamespacePaths, WriterSession};
use object_store::memory::InMemory;
use object_store::path::Path;
use object_store::{
    CopyOptions, GetOptions, GetResult, ListResult, MultipartUpload, ObjectMeta, ObjectStore,
    PutMultipartOptions, PutOptions, PutPayload, PutResult,
};
use tower::ServiceExt;

struct Tracking;

static LIVE: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);

unsafe impl GlobalAlloc for Tracking {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let ptr = System.alloc(layout);
        if !ptr.is_null() {
            let live = LIVE.fetch_add(layout.size(), Ordering::Relaxed) + layout.size();
            PEAK.fetch_max(live, Ordering::Relaxed);
        }
        ptr
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        System.dealloc(ptr, layout);
        LIVE.fetch_sub(layout.size(), Ordering::Relaxed);
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let out = System.realloc(ptr, layout, new_size);
        if !out.is_null() {
            if new_size >= layout.size() {
                let grow = new_size - layout.size();
                let live = LIVE.fetch_add(grow, Ordering::Relaxed) + grow;
                PEAK.fetch_max(live, Ordering::Relaxed);
            } else {
                LIVE.fetch_sub(layout.size() - new_size, Ordering::Relaxed);
            }
        }
        out
    }
}

#[global_allocator]
static GLOBAL: Tracking = Tracking;

/// Counts every request the engine makes to the store.
#[derive(Debug)]
struct Counting {
    inner: Arc<dyn ObjectStore>,
    requests: Arc<AtomicU64>,
}

impl fmt::Display for Counting {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Counting({})", self.inner)
    }
}

impl Counting {
    fn note(&self) {
        self.requests.fetch_add(1, Ordering::Relaxed);
    }
}

#[async_trait::async_trait]
impl ObjectStore for Counting {
    async fn put_opts(
        &self,
        location: &Path,
        payload: PutPayload,
        opts: PutOptions,
    ) -> object_store::Result<PutResult> {
        self.note();
        self.inner.put_opts(location, payload, opts).await
    }

    async fn put_multipart_opts(
        &self,
        location: &Path,
        opts: PutMultipartOptions,
    ) -> object_store::Result<Box<dyn MultipartUpload>> {
        self.note();
        self.inner.put_multipart_opts(location, opts).await
    }

    async fn get_opts(
        &self,
        location: &Path,
        options: GetOptions,
    ) -> object_store::Result<GetResult> {
        self.note();
        self.inner.get_opts(location, options).await
    }

    fn delete_stream(
        &self,
        locations: BoxStream<'static, object_store::Result<Path>>,
    ) -> BoxStream<'static, object_store::Result<Path>> {
        self.note();
        self.inner.delete_stream(locations)
    }

    fn list(&self, prefix: Option<&Path>) -> BoxStream<'static, object_store::Result<ObjectMeta>> {
        self.note();
        self.inner.list(prefix)
    }

    async fn list_with_delimiter(&self, prefix: Option<&Path>) -> object_store::Result<ListResult> {
        self.note();
        self.inner.list_with_delimiter(prefix).await
    }

    async fn copy_opts(
        &self,
        from: &Path,
        to: &Path,
        options: CopyOptions,
    ) -> object_store::Result<()> {
        self.note();
        self.inner.copy_opts(from, to, options).await
    }
}

const ROWS: usize = 50_000;

async fn post(app: &axum::Router, query: &str) -> (StatusCode, bytes::Bytes) {
    let body = serde_json::to_vec(&serde_json::json!({ "query": query })).unwrap();
    let response = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v0/cypher")
                .header("content-type", "application/json")
                .header(axum::http::header::CONTENT_LENGTH, body.len().to_string())
                .body(Body::from(body))
                .unwrap(),
        )
        .await
        .unwrap();
    let status = response.status();
    assert_eq!(
        response
            .headers()
            .get(axum::http::header::CONTENT_TYPE)
            .unwrap(),
        "application/json"
    );
    (
        status,
        to_bytes(response.into_body(), usize::MAX).await.unwrap(),
    )
}

/// Heap the request held at its peak above what was live when it started.
async fn peak_of(app: &axum::Router, query: &str) -> (usize, bytes::Bytes) {
    let base = LIVE.load(Ordering::Relaxed);
    PEAK.store(base, Ordering::Relaxed);
    let (status, body) = post(app, query).await;
    assert_eq!(status, StatusCode::OK, "{}", String::from_utf8_lossy(&body));
    (PEAK.load(Ordering::Relaxed).saturating_sub(base), body)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_large_read_body_is_streamed_without_a_result_tree() {
    let requests = Arc::new(AtomicU64::new(0));
    let store: Arc<dyn ObjectStore> = Arc::new(Counting {
        inner: Arc::new(InMemory::new()),
        requests: Arc::clone(&requests),
    });
    let writer = WriterSession::open(
        store,
        NamespacePaths::new("tenants", NamespaceId::new("rows").unwrap()),
    )
    .await
    .unwrap();
    let app = build_router(AppState::new(writer, None, "rows".into()));
    let query = format!("UNWIND range(1, {ROWS}) AS x RETURN x");

    // Warm both paths once (lazy statics, thread pools).
    for on in [false, true] {
        set_read_body_on_query_thread_for_tests(Some(on));
        post(&app, &query).await;
    }

    // A pure-compute statement reads nothing from the store.
    let before = requests.load(Ordering::Relaxed);
    set_read_body_on_query_thread_for_tests(Some(true));
    let (streamed_peak, streamed) = peak_of(&app, &query).await;
    let streamed_requests = requests.load(Ordering::Relaxed) - before;
    set_read_body_on_query_thread_for_tests(Some(false));
    let (legacy_peak, legacy) = peak_of(&app, &query).await;
    set_read_body_on_query_thread_for_tests(None);

    assert_eq!(
        streamed_requests, 0,
        "a pure-compute read made store requests"
    );
    // Identical bytes.
    assert_eq!(streamed.len(), legacy.len());
    assert!(
        streamed == legacy,
        "the streamed body differs from the rc4 body"
    );
    let parsed: serde_json::Value = serde_json::from_slice(&streamed).unwrap();
    assert_eq!(parsed["rows"].as_array().unwrap().len(), ROWS);
    assert_eq!(parsed["rows"][ROWS - 1]["x"], ROWS as i64);

    // The rc4 path holds a `serde_json` map per row on top of the rows and
    // the text; streamed, only the rows and the text. A map per row is at
    // least as large as the row it renders, so the streamed peak is well
    // under the legacy one.
    eprintln!("peak above base: streamed {streamed_peak} B, legacy {legacy_peak} B");
    assert!(
        streamed_peak.saturating_mul(4) < legacy_peak.saturating_mul(3),
        "streamed peak {streamed_peak} B is not under 3/4 of the rc4 path's {legacy_peak} B"
    );
}
