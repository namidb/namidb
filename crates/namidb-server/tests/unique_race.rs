//! 3.7 o-uniq: writers racing on colliding unique keys, against a model.
//!
//! Twelve closed-loop writers create, batch-create, delete, re-key, MERGE and
//! delete-then-re-create nodes whose unique key comes from a small range, so
//! most statements collide with another writer's key, while a flusher flushes
//! and compacts underneath them (keys move from the staged batch to the
//! memtable, the frozen memtable being flushed and the SSTs) and the store's
//! PUTs are slow enough that rows stage behind in-flight commits. The label
//! is "large" for this binary (`NAMIDB_UNIQUE_SCAN_MAX_ROWS`), so every
//! unique check takes the point-seed route, with the staged-row tracking.
//!
//! Checked: a reader never sees two nodes with one key; a statement that
//! deletes a key and creates it again is never refused; and for every key
//! the acknowledged effects (created minus deleted, re-keys in minus out)
//! equal the final count, which is 0 or 1. After a reopen of the store
//! (WAL replay) the counts are unchanged.
//!
//! Single-test binary: it sets environment knobs before the first use.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use axum::body::{to_bytes, Body};
use axum::http::{Request, StatusCode};
use object_store::ObjectStore;
use tokio::sync::Mutex;
use tower::ServiceExt;

const WRITERS: u64 = 12;
const KEYS: i64 = 240;
const RUN: Duration = Duration::from_secs(4);
const PUT_DELAY: Duration = Duration::from_millis(8);

/// Every PUT (WAL segment, manifest body, pointer) waits `delay`.
#[derive(Debug)]
struct SlowPuts {
    inner: Arc<dyn ObjectStore>,
    delay: Duration,
    puts: AtomicU64,
}

impl std::fmt::Display for SlowPuts {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "SlowPuts({})", self.inner)
    }
}

#[async_trait::async_trait]
impl ObjectStore for SlowPuts {
    async fn put_opts(
        &self,
        location: &object_store::path::Path,
        payload: object_store::PutPayload,
        opts: object_store::PutOptions,
    ) -> object_store::Result<object_store::PutResult> {
        self.puts.fetch_add(1, Ordering::Relaxed);
        tokio::time::sleep(self.delay).await;
        self.inner.put_opts(location, payload, opts).await
    }

    async fn put_multipart_opts(
        &self,
        location: &object_store::path::Path,
        opts: object_store::PutMultipartOptions,
    ) -> object_store::Result<Box<dyn object_store::MultipartUpload>> {
        self.inner.put_multipart_opts(location, opts).await
    }

    async fn get_opts(
        &self,
        location: &object_store::path::Path,
        options: object_store::GetOptions,
    ) -> object_store::Result<object_store::GetResult> {
        self.inner.get_opts(location, options).await
    }

    fn list(
        &self,
        prefix: Option<&object_store::path::Path>,
    ) -> futures::stream::BoxStream<'static, object_store::Result<object_store::ObjectMeta>> {
        self.inner.list(prefix)
    }

    async fn list_with_delimiter(
        &self,
        prefix: Option<&object_store::path::Path>,
    ) -> object_store::Result<object_store::ListResult> {
        self.inner.list_with_delimiter(prefix).await
    }

    async fn copy_opts(
        &self,
        from: &object_store::path::Path,
        to: &object_store::path::Path,
        options: object_store::CopyOptions,
    ) -> object_store::Result<()> {
        self.inner.copy_opts(from, to, options).await
    }

    fn delete_stream(
        &self,
        locations: futures::stream::BoxStream<
            'static,
            object_store::Result<object_store::path::Path>,
        >,
    ) -> futures::stream::BoxStream<'static, object_store::Result<object_store::path::Path>> {
        self.inner.delete_stream(locations)
    }
}

async fn call(
    app: &axum::Router,
    method: &str,
    uri: &str,
    body: Option<serde_json::Value>,
) -> (StatusCode, serde_json::Value) {
    let bytes = body
        .map(|b| serde_json::to_vec(&b).unwrap())
        .unwrap_or_default();
    let request = Request::builder()
        .method(method)
        .uri(uri)
        .header("content-type", "application/json")
        .header("content-length", bytes.len().to_string())
        .body(Body::from(bytes))
        .unwrap();
    let response = app.clone().oneshot(request).await.unwrap();
    let status = response.status();
    let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
    let json = serde_json::from_slice(&body)
        .unwrap_or_else(|_| serde_json::Value::String(String::from_utf8_lossy(&body).into()));
    (status, json)
}

async fn cypher(
    app: &axum::Router,
    query: &str,
    params: serde_json::Value,
) -> (StatusCode, serde_json::Value) {
    call(
        app,
        "POST",
        "/v0/cypher",
        Some(serde_json::json!({ "query": query, "params": params })),
    )
    .await
}

fn outcome(json: &serde_json::Value, field: &str) -> i64 {
    json["write_outcome"][field].as_i64().unwrap_or(0)
}

/// A refusal the model allows: the unique constraint.
fn refused_by_constraint(status: StatusCode, json: &serde_json::Value) -> bool {
    status == StatusCode::CONFLICT && json.to_string().contains("constraint")
}

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
    fn key(&mut self) -> i64 {
        self.below(KEYS as u64) as i64
    }
}

/// Net acknowledged effect per key.
type Model = Arc<Mutex<BTreeMap<i64, i64>>>;

async fn add(model: &Model, key: i64, delta: i64) {
    if delta != 0 {
        *model.lock().await.entry(key).or_default() += delta;
    }
}

async fn counts(app: &axum::Router) -> BTreeMap<i64, i64> {
    let (status, json) = cypher(
        app,
        "MATCH (u:U) WHERE u.k < $hot RETURN u.k AS k, count(*) AS c",
        serde_json::json!({ "hot": KEYS }),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{json}");
    json["rows"]
        .as_array()
        .unwrap()
        .iter()
        .map(|row| (row["k"].as_i64().unwrap(), row["c"].as_i64().unwrap()))
        .collect()
}

async fn writer_loop(
    app: axum::Router,
    model: Model,
    seed: u64,
    stop_at: Instant,
    ops: Arc<AtomicU64>,
) {
    let mut rng = Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1);
    while Instant::now() < stop_at {
        let pick = rng.below(100);
        if pick < 25 {
            let k = rng.key();
            let (status, json) = cypher(
                &app,
                "CREATE (:U {k: $k, w: $w})",
                serde_json::json!({"k": k, "w": seed}),
            )
            .await;
            if status == StatusCode::OK {
                assert_eq!(outcome(&json, "nodes_created"), 1, "{json}");
                add(&model, k, 1).await;
            } else {
                assert!(
                    refused_by_constraint(status, &json),
                    "create {k}: {status} {json}"
                );
            }
        } else if pick < 45 {
            // A batch, sometimes with a duplicate inside it.
            let n = 2 + rng.below(30) as usize;
            let mut ks: Vec<i64> = (0..n).map(|_| rng.key()).collect();
            if rng.below(4) != 0 {
                ks.sort_unstable();
                ks.dedup();
            }
            let (status, json) = cypher(
                &app,
                "UNWIND $ks AS k CREATE (:U {k: k})",
                serde_json::json!({ "ks": ks }),
            )
            .await;
            if status == StatusCode::OK {
                let mut distinct = ks.clone();
                distinct.sort_unstable();
                distinct.dedup();
                assert_eq!(
                    distinct.len(),
                    ks.len(),
                    "a batch with a duplicate key was accepted: {ks:?}"
                );
                assert_eq!(outcome(&json, "nodes_created"), ks.len() as i64, "{json}");
                for k in ks {
                    add(&model, k, 1).await;
                }
            } else {
                assert!(
                    refused_by_constraint(status, &json),
                    "batch {ks:?}: {status} {json}"
                );
            }
        } else if pick < 60 {
            let k = rng.key();
            let (status, json) = cypher(
                &app,
                "MATCH (u:U {k: $k}) DELETE u",
                serde_json::json!({"k": k}),
            )
            .await;
            assert_eq!(status, StatusCode::OK, "delete {k}: {json}");
            add(&model, k, -outcome(&json, "nodes_deleted")).await;
        } else if pick < 75 {
            let (a, b) = (rng.key(), rng.key());
            let (status, json) = cypher(
                &app,
                "MATCH (u:U {k: $a}) SET u.k = $b",
                serde_json::json!({"a": a, "b": b}),
            )
            .await;
            if status == StatusCode::OK {
                let moved = outcome(&json, "properties_set");
                add(&model, a, -moved).await;
                add(&model, b, moved).await;
            } else {
                assert!(
                    refused_by_constraint(status, &json),
                    "rekey {a}->{b}: {status} {json}"
                );
            }
        } else if pick < 88 {
            // Freed and claimed again in one statement: never refused.
            let k = rng.key();
            let (status, json) = cypher(
                &app,
                "OPTIONAL MATCH (u:U {k: $k}) DELETE u WITH count(*) AS gone CREATE (:U {k: $k})",
                serde_json::json!({"k": k}),
            )
            .await;
            assert_eq!(status, StatusCode::OK, "delete+create {k}: {json}");
            add(&model, k, 1 - outcome(&json, "nodes_deleted")).await;
        } else {
            let k = rng.key();
            let (status, json) = cypher(
                &app,
                "MERGE (u:U {k: $k}) ON CREATE SET u.m = 1",
                serde_json::json!({"k": k}),
            )
            .await;
            assert_eq!(status, StatusCode::OK, "merge {k}: {json}");
            add(&model, k, outcome(&json, "nodes_created")).await;
        }
        ops.fetch_add(1, Ordering::Relaxed);
    }
}

async fn open_app(store: Arc<dyn ObjectStore>) -> axum::Router {
    let (_discard, paths) = namidb_storage::parse_uri("memory://o-uniq-race").unwrap();
    let writer = namidb_storage::WriterSession::open(store, paths)
        .await
        .unwrap();
    let state = namidb_server::AppState::new(writer, None, "o-uniq-race".into())
        .with_query_timeout(Duration::ZERO)
        .with_write_timeout(Duration::from_secs(60))
        .with_query_row_cap(0)
        .with_group_commit(Duration::from_millis(5));
    namidb_server::statement::spawn_group_committer(&state);
    namidb_server::build_router(state)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 6)]
async fn racing_writers_on_colliding_unique_keys_match_the_model() {
    std::env::set_var("NAMIDB_UNIQUE_SCAN_MAX_ROWS", "100");
    let store: Arc<dyn ObjectStore> = Arc::new(SlowPuts {
        inner: Arc::new(object_store::memory::InMemory::new()),
        delay: PUT_DELAY,
        puts: AtomicU64::new(0),
    });
    let app = open_app(Arc::clone(&store)).await;
    let (status, json) = cypher(
        &app,
        "CREATE CONSTRAINT u_k IF NOT EXISTS FOR (u:U) REQUIRE u.k IS UNIQUE",
        serde_json::json!({}),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{json}");
    // Cold keys make the label large; every other hot key starts held.
    let (status, json) = cypher(
        &app,
        "UNWIND range(0, 1999) AS i CREATE (:U {k: 1000000 + i})",
        serde_json::json!({}),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{json}");
    let model: Model = Arc::new(Mutex::new(BTreeMap::new()));
    let evens: Vec<i64> = (0..KEYS).step_by(2).collect();
    let (status, json) = cypher(
        &app,
        "UNWIND $ks AS k CREATE (:U {k: k})",
        serde_json::json!({ "ks": evens }),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{json}");
    for k in evens {
        add(&model, k, 1).await;
    }
    let (status, json) = call(&app, "POST", "/v0/admin/flush", None).await;
    assert_eq!(status, StatusCode::OK, "{json}");

    let stop_at = Instant::now() + RUN;
    let ops = Arc::new(AtomicU64::new(0));
    let mut tasks = Vec::new();
    for seed in 1..=WRITERS {
        tasks.push(tokio::spawn(writer_loop(
            app.clone(),
            Arc::clone(&model),
            seed,
            stop_at,
            Arc::clone(&ops),
        )));
    }
    // A reader: never two nodes with one key.
    let reader = {
        let app = app.clone();
        tokio::spawn(async move {
            let mut reads = 0u64;
            while Instant::now() < stop_at {
                for (k, c) in counts(&app).await {
                    assert!(c <= 1, "key {k} held by {c} nodes at once");
                }
                reads += 1;
                tokio::time::sleep(Duration::from_millis(40)).await;
            }
            reads
        })
    };
    // Flushes and compactions underneath the writers.
    let maintenance = {
        let app = app.clone();
        tokio::spawn(async move {
            let mut round = 0u64;
            while Instant::now() < stop_at {
                tokio::time::sleep(Duration::from_millis(350)).await;
                let uri = if round % 3 == 2 {
                    "/v0/admin/compact"
                } else {
                    "/v0/admin/flush"
                };
                let (status, json) = call(&app, "POST", uri, None).await;
                assert!(status.is_success(), "{uri}: {status} {json}");
                round += 1;
            }
            round
        })
    };
    for task in tasks {
        task.await.unwrap();
    }
    let reads = reader.await.unwrap();
    let rounds = maintenance.await.unwrap();
    let ops = ops.load(Ordering::Relaxed);
    eprintln!("{ops} statements, {reads} duplicate checks, {rounds} flush/compact rounds");
    assert!(ops > 200, "only {ops} statements ran");

    let model: BTreeMap<i64, i64> = model.lock().await.clone();
    let check = |found: &BTreeMap<i64, i64>, context: &str| {
        for k in 0..KEYS {
            let want = model.get(&k).copied().unwrap_or(0);
            let got = found.get(&k).copied().unwrap_or(0);
            assert!(
                (0..=1).contains(&want),
                "{context}: model has {want} holders of {k}"
            );
            assert_eq!(got, want, "{context}: key {k}");
        }
    };
    check(&counts(&app).await, "live");
    drop(app);
    // Reopen: the WAL tail and the flushed state give the same answer.
    let app = open_app(Arc::clone(&store)).await;
    check(&counts(&app).await, "reopened");
    let (tracking_maps, seeds_past_cap) = namidb_storage::unique_staged_tracking_stats();
    eprintln!(
        "unique maps tracking staged rows: {tracking_maps}; seeds past the batch cap on a large \
         label: {seeds_past_cap}"
    );
    if namidb_storage::unique_staged_tracking_enabled() {
        assert!(tracking_maps > 0, "the checks took the tracking route");
    }
}
