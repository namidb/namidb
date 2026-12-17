//! 3.6 r3-write (FIELD2-4): with the fw1 pipeline the group committer sealed
//! the next batch the moment the previous one installed, so the writers that
//! batch acknowledged always missed it: under a closed loop of N writers the
//! batches alternated between two halves of N/2 and each statement waited
//! about two commit round trips. At 8 writers on a 30 ms store that was
//! fewer statements per second than 3.5.5.
//!
//! This drives 8 closed-loop writers (pausing 2 to 23 ms between an
//! acknowledgement and the next statement) against a store whose PUTs take
//! 40 ms,
//! once with `NAMIDB_GROUP_COMMIT_ADAPTIVE=0` (rc3) and once with the
//! default, and counts the members of each group commit: gathering puts
//! (nearly) every writer in every batch. The acknowledged increments must
//! match the stored counters exactly in both runs.
//!
//! The gathered run waits for the writers up to the whole of the last
//! commit's I/O time (`NAMIDB_GROUP_COMMIT_GATHER_PCT=100`, bound 500 ms)
//! instead of the default half of it, at most 50 ms. With the default a
//! loaded test machine (writers scheduled late) let gathers run out of
//! time, which halves the next bound, and the mean batch fell to about 5 of
//! 8 although gathering worked (failed in 2 of 3 full-suite runs on a shared
//! machine, passed alone). What is compared is unchanged: rc3's batches
//! alternate between halves of the writers whatever the bound, and with
//! time to come back the gathered batches take nearly all of them. The
//! default bound itself is covered by the unit tests of `group_gather`.
//!
//! Single-test binary: it switches environment knobs and reads
//! process-wide counters.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use axum::body::{to_bytes, Body};
use axum::http::{Request, StatusCode};
use object_store::ObjectStore;
use tower::ServiceExt;

const WRITERS: usize = 8;
const PUT_DELAY: Duration = Duration::from_millis(40);
const RUN: Duration = Duration::from_secs(4);
/// Writer `i` pauses `THINK_BASE + i * THINK_STEP` (2 to 23 ms) between its
/// acknowledgement and its next statement, as clients with different round
/// trips would. Without a pause the in-process writers came back within
/// microseconds, all at once, and on a fast host inside rc3's 5 ms group
/// window, so rc3 caught them all too (mean batch 8.00 of 8) and the
/// comparison failed although gathering worked. Spread over more than the
/// window, the returning writers split rc3's batches, while all of them
/// return well inside the 50 ms gather bound.
const THINK_BASE: Duration = Duration::from_millis(2);
const THINK_STEP: Duration = Duration::from_millis(3);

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

async fn send(
    app: &axum::Router,
    query: &str,
    params: serde_json::Value,
) -> (StatusCode, serde_json::Value) {
    let body =
        serde_json::to_vec(&serde_json::json!({ "query": query, "params": params })).unwrap();
    let request = Request::builder()
        .method("POST")
        .uri("/v0/cypher")
        .header("content-type", "application/json")
        .header("content-length", body.len().to_string())
        .body(Body::from(body))
        .unwrap();
    let response = app.clone().oneshot(request).await.unwrap();
    let status = response.status();
    let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
    let json = serde_json::from_slice(&body)
        .unwrap_or_else(|_| serde_json::Value::String(String::from_utf8_lossy(&body).into()));
    (status, json)
}

async fn metric(app: &axum::Router, name: &str) -> f64 {
    let request = Request::builder()
        .uri("/v0/metrics")
        .body(Body::empty())
        .unwrap();
    let response = app.clone().oneshot(request).await.unwrap();
    let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
    let text = String::from_utf8_lossy(&body);
    text.lines()
        .find_map(|line| {
            let (key, value) = line.rsplit_once(' ')?;
            (key == name).then(|| value.parse::<f64>().ok()).flatten()
        })
        .unwrap_or(0.0)
}

struct Run {
    acked: u64,
    batches: f64,
    members: f64,
}

/// `WRITERS` closed-loop clients, each incrementing its own key, for `RUN`.
async fn run(app: &axum::Router, tag: &str) -> Run {
    let batches_before = metric(app, "namidb_group_commit_batches_total").await;
    let members_before = metric(app, "namidb_group_commit_batch_members_total").await;
    let stop_at = Instant::now() + RUN;
    let acked = Arc::new(AtomicU64::new(0));
    let mut tasks = Vec::new();
    for writer in 0..WRITERS {
        let app = app.clone();
        let acked = Arc::clone(&acked);
        let key = format!("{tag}-{writer}");
        let think = THINK_BASE + THINK_STEP * writer as u32;
        tasks.push(tokio::spawn(async move {
            let mut mine = 0i64;
            while Instant::now() < stop_at {
                let (status, json) = send(
                    &app,
                    "MERGE (i:Item {k: $k}) ON CREATE SET i.n = 1 ON MATCH SET i.n = i.n + 1",
                    serde_json::json!({ "k": key }),
                )
                .await;
                assert_eq!(status, StatusCode::OK, "{json}");
                mine += 1;
                acked.fetch_add(1, Ordering::Relaxed);
                tokio::time::sleep(think).await;
            }
            (key, mine)
        }));
    }
    for task in tasks {
        let (key, mine) = task.await.unwrap();
        let (status, json) = send(
            app,
            "MATCH (i:Item {k: $k}) RETURN i.n AS n",
            serde_json::json!({ "k": key }),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{json}");
        assert_eq!(
            json["rows"][0]["n"].as_i64(),
            Some(mine),
            "{key}: every acknowledged increment is stored, once"
        );
    }
    Run {
        acked: acked.load(Ordering::Relaxed),
        batches: metric(app, "namidb_group_commit_batches_total").await - batches_before,
        members: metric(app, "namidb_group_commit_batch_members_total").await - members_before,
    }
}

/// A namespace of its own on a fresh slow store, its group committer, the
/// unique constraint the writers rely on, and the router. Each mode gets its
/// own: the committer reads `NAMIDB_GROUP_COMMIT_ADAPTIVE` once per pass and a
/// pass lasts as long as statements keep arriving, so a committer whose pass
/// began before the switch could carry the old mode into the next run (the
/// next run's writers keep that pass alive). It also starts each mode with no
/// gathering state left by the other.
async fn serve(name: &str) -> (axum::Router, Arc<SlowPuts>) {
    let (_discard, paths) = namidb_storage::parse_uri(&format!("memory://{name}")).unwrap();
    let store = Arc::new(SlowPuts {
        inner: Arc::new(object_store::memory::InMemory::new()),
        delay: PUT_DELAY,
        puts: AtomicU64::new(0),
    });
    let writer = namidb_storage::WriterSession::open(store.clone() as Arc<dyn ObjectStore>, paths)
        .await
        .unwrap();
    let state = namidb_server::AppState::new(writer, None, name.into())
        .with_query_timeout(Duration::ZERO)
        .with_write_timeout(Duration::from_secs(30))
        .with_query_row_cap(0)
        .with_group_commit(Duration::from_millis(5));
    namidb_server::statement::spawn_group_committer(&state);
    let app = namidb_server::build_router(state);
    let (status, json) = send(
        &app,
        "CREATE CONSTRAINT item_k IF NOT EXISTS FOR (i:Item) REQUIRE i.k IS UNIQUE",
        serde_json::json!({}),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{json}");
    (app, store)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_pipelined_committer_gathers_the_writers_it_acknowledged() {
    // The switch is set before the committer of its run starts.
    std::env::set_var("NAMIDB_GROUP_COMMIT_ADAPTIVE", "0");
    let (rc3_app, _rc3_store) = serve("r3w-gather-rc3").await;
    let rc3 = run(&rc3_app, "off").await;
    std::env::remove_var("NAMIDB_GROUP_COMMIT_ADAPTIVE");
    // Read on every gather: a bound that scheduling delays on a loaded
    // machine do not run out (see the module docs).
    std::env::set_var("NAMIDB_GROUP_COMMIT_GATHER_PCT", "100");
    std::env::set_var("NAMIDB_GROUP_COMMIT_GATHER_MAX_MS", "500");
    let (app, store) = serve("r3w-gather").await;
    let puts_before = store.puts.load(Ordering::Relaxed);
    let gathered = run(&app, "on").await;
    let puts = store.puts.load(Ordering::Relaxed) - puts_before;

    let mean = |run: &Run| run.members / run.batches.max(1.0);
    eprintln!(
        "rc3: {} acked, {} batches, mean {:.2}; gathered: {} acked, {} batches, mean {:.2}, \
         {puts} PUTs",
        rc3.acked,
        rc3.batches,
        mean(&rc3),
        gathered.acked,
        gathered.batches,
        mean(&gathered),
    );
    assert!(rc3.acked > 0 && gathered.acked > 0);
    // rc3 alternates two halves of the writers; gathering takes nearly all.
    assert!(
        mean(&gathered) >= 0.75 * WRITERS as f64,
        "gathered mean batch {:.2}",
        mean(&gathered)
    );
    assert!(
        mean(&gathered) >= mean(&rc3) + 1.5,
        "gathered {:.2} vs rc3 {:.2}",
        mean(&gathered),
        mean(&rc3)
    );
    // Fewer commits for the same statements: fewer object-store writes per
    // acknowledged statement, and more statements in the same time.
    assert!(
        (gathered.acked as f64) >= 1.2 * rc3.acked as f64,
        "gathered {} vs rc3 {} statements",
        gathered.acked,
        rc3.acked
    );
    assert!(
        (puts as f64) / (gathered.acked as f64) < 4.0 / (0.75 * WRITERS as f64) + 0.2,
        "{puts} PUTs for {} statements",
        gathered.acked
    );
}
