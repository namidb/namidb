//! 3.8 W8: readiness that means "normal latency".
//!
//! `/v0/health` reports the open-time warm-up (`warm`: state, phases, bytes,
//! time to ready), and `/v0/health?ready=warm` answers 503 `warming` (with
//! `Retry-After`) until the phases that decide readiness are done: the read
//! metadata, the vector codes, the full-text metadata and the label count
//! seeds. The plain probe keeps its old answer. Each case serves a namespace
//! reopened over a store that is slow (or failing) from the reopen on:
//!
//! 1. slow store: 503 `warming` first, then 200 with state `warm`; the label
//!    count the manifest cannot answer (two overlapping node SSTs) was seeded
//!    during the warm-up, so the first count after ready reads nothing;
//! 2. warm-up off: state `off` and 200 at once;
//! 3. failing store: 200 with state `failed`, the failed phases listed;
//! 4. a warm-up slower than the bound: 200 with state `timed_out` once
//!    `NAMIDB_READY_MAX_WAIT` (here 300 ms) has passed.

use std::collections::BTreeMap;
use std::fmt;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use futures::stream::BoxStream;
use namidb_core::id::{NamespaceId, NodeId};
use namidb_core::schema::{DataType, LabelDef, PropertyDef, SchemaBuilder};
use namidb_core::value::Value as CoreValue;
use namidb_storage::{NamespacePaths, NodeWriteRecord, WriterSession};
use object_store::memory::InMemory;
use object_store::path::Path;
use object_store::{
    CopyOptions, GetOptions, GetResult, ListResult, MultipartUpload, ObjectMeta, ObjectStore,
    PutMultipartOptions, PutOptions, PutPayload, PutResult,
};

/// Nodes per flush; the second flush also rewrites the first node, so the
/// two node SSTs overlap and the manifest cannot count the label.
const PER_FLUSH: usize = 200;

/// A store whose reads can be slowed down or failed, and counted.
#[derive(Debug)]
struct Gate {
    inner: Arc<dyn ObjectStore>,
    latency_ms: Arc<AtomicU64>,
    fail: Arc<AtomicBool>,
    gets: Arc<AtomicU64>,
}

impl fmt::Display for Gate {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Gate({})", self.inner)
    }
}

#[async_trait::async_trait]
impl ObjectStore for Gate {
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
        self.gets.fetch_add(1, Ordering::Relaxed);
        let latency = self.latency_ms.load(Ordering::Relaxed);
        if latency > 0 {
            tokio::time::sleep(Duration::from_millis(latency)).await;
        }
        if self.fail.load(Ordering::Relaxed) {
            return Err(object_store::Error::Generic {
                store: "gate",
                source: "reads are failing".into(),
            });
        }
        self.inner.get_opts(location, options).await
    }

    fn delete_stream(
        &self,
        locations: BoxStream<'static, object_store::Result<Path>>,
    ) -> BoxStream<'static, object_store::Result<Path>> {
        self.inner.delete_stream(locations)
    }

    fn list(&self, prefix: Option<&Path>) -> BoxStream<'static, object_store::Result<ObjectMeta>> {
        self.inner.list(prefix)
    }

    async fn list_with_delimiter(&self, prefix: Option<&Path>) -> object_store::Result<ListResult> {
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

struct Fixture {
    writer: WriterSession,
    latency_ms: Arc<AtomicU64>,
    fail: Arc<AtomicBool>,
    gets: Arc<AtomicU64>,
}

fn node(k: usize) -> NodeWriteRecord {
    let mut properties = BTreeMap::new();
    properties.insert("k".to_string(), CoreValue::I64(k as i64));
    properties.insert("body".to_string(), CoreValue::Str(format!("passage {k}")));
    NodeWriteRecord {
        properties,
        schema_version: 0,
        labels: vec![],
    }
}

/// Two overlapping flushes of `Doc` nodes, then a reopen (a restart: a new
/// writer with nothing seeded), over a store that is fast until the reopen.
async fn reopened(namespace: &str) -> Fixture {
    let latency_ms = Arc::new(AtomicU64::new(0));
    let fail = Arc::new(AtomicBool::new(false));
    let gets = Arc::new(AtomicU64::new(0));
    let store: Arc<dyn ObjectStore> = Arc::new(Gate {
        inner: Arc::new(InMemory::new()),
        latency_ms: Arc::clone(&latency_ms),
        fail: Arc::clone(&fail),
        gets: Arc::clone(&gets),
    });
    let paths = NamespacePaths::new("tenants", NamespaceId::new(namespace).unwrap());
    let schema = || {
        SchemaBuilder::new()
            .label(LabelDef {
                name: "Doc".into(),
                properties: vec![
                    PropertyDef::new("k", DataType::Int64, true).unwrap(),
                    PropertyDef::new("body", DataType::Utf8, true).unwrap(),
                ],
            })
            .unwrap()
            .build()
    };
    {
        let mut writer = WriterSession::open(Arc::clone(&store), paths.clone())
            .await
            .unwrap();
        let first = NodeId::new();
        for k in 0..PER_FLUSH {
            let id = if k == 0 { first } else { NodeId::new() };
            writer
                .upsert_node_with_labels(["Doc".to_string()], id, &node(k))
                .unwrap();
        }
        writer.commit_batch().await.unwrap();
        writer.flush(schema()).await.unwrap();
        writer
            .upsert_node_with_labels(["Doc".to_string()], first, &node(10_000))
            .unwrap();
        for k in PER_FLUSH..2 * PER_FLUSH {
            writer
                .upsert_node_with_labels(["Doc".to_string()], NodeId::new(), &node(k))
                .unwrap();
        }
        writer.commit_batch().await.unwrap();
        writer.flush(schema()).await.unwrap();
    }
    let writer = WriterSession::open(store, paths).await.unwrap();
    Fixture {
        writer,
        latency_ms,
        fail,
        gets,
    }
}

async fn serve(state: namidb_server::AppState) -> std::net::SocketAddr {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let app = namidb_server::build_router(state);
    tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });
    addr
}

struct Answer {
    status: u16,
    retry_after: Option<String>,
    body: serde_json::Value,
}

async fn get(addr: std::net::SocketAddr, path: &str) -> Answer {
    let response = reqwest::Client::new()
        .get(format!("http://{addr}{path}"))
        .send()
        .await
        .unwrap();
    let status = response.status().as_u16();
    let retry_after = response
        .headers()
        .get("retry-after")
        .map(|value| value.to_str().unwrap().to_string());
    let body = serde_json::from_str(&response.text().await.unwrap()).unwrap();
    Answer {
        status,
        retry_after,
        body,
    }
}

async fn cypher(addr: std::net::SocketAddr, query: &str) -> serde_json::Value {
    let response = reqwest::Client::new()
        .post(format!("http://{addr}/v0/cypher"))
        .json(&serde_json::json!({ "query": query }))
        .send()
        .await
        .unwrap();
    assert_eq!(response.status().as_u16(), 200);
    serde_json::from_str(&response.text().await.unwrap()).unwrap()
}

/// Poll `?ready=warm` until 200; returns the first 503 seen (if any) and the
/// 200, failing after `limit`.
async fn until_ready(addr: std::net::SocketAddr, limit: Duration) -> (Option<Answer>, Answer) {
    let started = Instant::now();
    let mut first_warming = None;
    loop {
        let answer = get(addr, "/v0/health?ready=warm").await;
        match answer.status {
            200 => return (first_warming, answer),
            503 => {
                if first_warming.is_none() {
                    first_warming = Some(answer);
                }
            }
            other => panic!("unexpected status {other}: {}", answer.body),
        }
        assert!(
            started.elapsed() < limit,
            "not ready within {limit:?}: {}",
            first_warming.as_ref().unwrap().body
        );
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
}

fn phase<'a>(warm: &'a serde_json::Value, name: &str) -> &'a serde_json::Value {
    warm["phases"]
        .as_array()
        .unwrap()
        .iter()
        .find(|phase| phase["name"] == name)
        .unwrap_or_else(|| panic!("no phase {name} in {warm}"))
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn ready_warm_waits_for_the_warm_up_and_seeds_counts() {
    let fixture = reopened("w8-slow").await;
    fixture.latency_ms.store(25, Ordering::Relaxed);
    let state = namidb_server::AppState::new(fixture.writer, None, "w8-slow".into())
        .with_warm_up_for_tests(true, Duration::from_secs(60));
    let addr = serve(state).await;

    let (warming, ready) = until_ready(addr, Duration::from_secs(60)).await;
    let warming = warming.expect("a warm-up over a 25 ms store is not instant");
    assert_eq!(warming.body["code"], "warming", "{}", warming.body);
    assert_eq!(warming.body["retryable"], true);
    assert_eq!(warming.body["status"], "warming");
    assert_eq!(warming.body["details"]["what"], "namespace_warm_up");
    assert_eq!(warming.body["warm"]["state"], "warming");
    assert_eq!(warming.body["warm"]["ready"], false);
    assert!(warming.retry_after.is_some(), "a retryable 503 says when");

    assert_eq!(ready.body["warm"]["state"], "warm", "{}", ready.body);
    assert_eq!(ready.body["warm"]["ready"], true);
    assert!(ready.body["warm"]["ready_ms"].as_u64().is_some());
    assert_eq!(phase(&ready.body["warm"], "metadata")["state"], "done");
    let seeds = phase(&ready.body["warm"], "count_seeds");
    assert_eq!(seeds["state"], "done", "{seeds}");
    assert!(
        seeds["items"].as_u64().unwrap() >= 1,
        "the Doc count was seeded: {seeds}"
    );
    assert_eq!(
        phase(&ready.body["warm"], "sidecar_leaves")["before_ready"],
        false
    );

    // 3.8 W11: /v0/metrics reports the warm state too.
    let metrics = reqwest::Client::new()
        .get(format!("http://{addr}/v0/metrics"))
        .send()
        .await
        .unwrap()
        .text()
        .await
        .unwrap();
    for line in [
        "namidb_warm_namespaces{state=\"warm\"} 1",
        "namidb_warm_namespaces{state=\"warming\"} 0",
        "namidb_warm_ready_namespaces 1",
    ] {
        assert!(metrics.contains(line), "{line} missing");
    }

    // The plain probe is the old readiness: 200 while warming too (checked
    // here once warm; its body carries the same report).
    let plain = get(addr, "/v0/health").await;
    assert_eq!(plain.status, 200);
    assert_eq!(plain.body["warm"]["state"], "warm");

    // The seeded count answers without reading the store.
    let before = fixture.gets.load(Ordering::Relaxed);
    let started = Instant::now();
    let rows = cypher(addr, "MATCH (n:Doc) RETURN count(n) AS c").await;
    let reads = fixture.gets.load(Ordering::Relaxed) - before;
    assert_eq!(rows["rows"][0]["c"], 2 * PER_FLUSH as u64, "{rows}");
    assert_eq!(
        reads,
        0,
        "the first count after ready read {reads} objects in {:?}",
        started.elapsed()
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn warm_up_off_is_ready_at_once() {
    let fixture = reopened("w8-off").await;
    fixture.latency_ms.store(25, Ordering::Relaxed);
    let state = namidb_server::AppState::new(fixture.writer, None, "w8-off".into())
        .with_warm_up_for_tests(false, Duration::from_secs(60));
    let addr = serve(state).await;
    let answer = get(addr, "/v0/health?ready=warm").await;
    assert_eq!(answer.status, 200, "{}", answer.body);
    assert_eq!(answer.body["warm"]["state"], "off");
    assert_eq!(answer.body["warm"]["phases"], serde_json::json!([]));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_failed_warm_up_is_ready_with_state_failed() {
    let fixture = reopened("w8-fail").await;
    fixture.fail.store(true, Ordering::Relaxed);
    let state = namidb_server::AppState::new(fixture.writer, None, "w8-fail".into())
        .with_warm_up_for_tests(true, Duration::from_secs(60));
    let addr = serve(state).await;
    let (_, ready) = until_ready(addr, Duration::from_secs(30)).await;
    let warm = &ready.body["warm"];
    assert_eq!(warm["state"], "failed", "{warm}");
    assert_eq!(phase(warm, "metadata")["state"], "failed");
    assert!(phase(warm, "metadata")["reason"].as_str().is_some());
    // The seeds fail too and are left to statements.
    assert_ne!(phase(warm, "count_seeds")["state"], "running", "{warm}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_ready_bound_ends_the_wait() {
    let fixture = reopened("w8-bound").await;
    fixture.latency_ms.store(400, Ordering::Relaxed);
    let started = Instant::now();
    let state = namidb_server::AppState::new(fixture.writer, None, "w8-bound".into())
        .with_warm_up_for_tests(true, Duration::from_millis(300));
    let addr = serve(state).await;
    let (warming, ready) = until_ready(addr, Duration::from_secs(10)).await;
    assert!(warming.is_some(), "a 400 ms store is not warm at once");
    assert!(started.elapsed() >= Duration::from_millis(300));
    let warm = &ready.body["warm"];
    assert_eq!(warm["state"], "timed_out", "{warm}");
    assert_eq!(warm["ready"], true);
    assert_eq!(warm["max_wait_ms"], 300);
}
