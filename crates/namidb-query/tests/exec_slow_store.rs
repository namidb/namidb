//! Deadlines and cancels on a store whose reads are slow, as a cold remote
//! one is.
//!
//! - A variable-length pattern into a bound endpoint that binds its path,
//!   and an `allShortestPaths` that binds its path, read the node reached at
//!   every hop with one point lookup. The walk only probed the query's guards
//!   every few thousand edges, so when each lookup cost milliseconds it ran
//!   minutes past its deadline, and kept running after the client had gone.
//!   The point lookup now probes the guards itself. (`allShortestPaths` no
//!   longer reads a node per hop: it reads the nodes of the returned paths.)
//! - A deadline that fires inside a storage read is the query timeout, like
//!   one an executor probe sees.
//! - A flat vector scan times out on time (its row-group probe is unit
//!   tested in storage), and a zero cosine query does not read the store.

use std::collections::BTreeMap;
use std::fmt;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use futures::stream::BoxStream;
use namidb_core::id::{NamespaceId, NodeId};
use namidb_core::schema::{DataType, LabelDef, PropertyDef, SchemaBuilder};
use namidb_core::value::Value as CoreValue;
use namidb_query::{
    execute_with_limits, lower, optimize, parse, ExecError, LogicalPlan, Params, StatsCatalog,
};
use namidb_storage::{
    EdgeWriteRecord, NamespacePaths, NodeWriteRecord, SessionCaches, WriterSession,
};
use object_store::memory::InMemory;
use object_store::path::Path;
use object_store::{
    CopyOptions, GetOptions, GetResult, ListResult, MultipartUpload, ObjectMeta, ObjectStore,
    PutMultipartOptions, PutOptions, PutPayload, PutResult,
};

/// How late the timeout may arrive.
const GRACE: Duration = Duration::from_secs(1);
/// What one read costs once the store is slowed down.
const READ_LATENCY: Duration = Duration::from_millis(4);
/// The layered graph: `LAYERS` layers of `WIDTH` nodes, every node joined to
/// every node of the next layer.
const LAYERS: usize = 6;
const WIDTH: usize = 5;
/// Bytes of text per node: what makes each lookup's page decode cost
/// milliseconds.
const BODY: usize = 64 * 1024;

/// Incompressible-ish text, distinct per node.
fn body(k: usize, len: usize) -> String {
    let mut x = (k as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    (0..len)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            char::from(b'a' + (x % 26) as u8)
        })
        .collect()
}

/// Delays every read by `latency_us` (none at 0), like a cold remote store.
#[derive(Debug)]
struct SlowReads {
    inner: Arc<dyn ObjectStore>,
    latency_us: Arc<AtomicU64>,
    reads: Arc<AtomicUsize>,
    /// When each slowed read started.
    log: Arc<Mutex<Vec<Instant>>>,
}

impl fmt::Display for SlowReads {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "SlowReads({})", self.inner)
    }
}

#[async_trait::async_trait]
impl ObjectStore for SlowReads {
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
        let latency = self.latency_us.load(Ordering::Relaxed);
        if latency > 0 {
            self.reads.fetch_add(1, Ordering::Relaxed);
            self.log.lock().unwrap().push(Instant::now());
            tokio::time::sleep(Duration::from_micros(latency)).await;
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

struct Graph {
    writer: WriterSession,
    latency_us: Arc<AtomicU64>,
    reads: Arc<AtomicUsize>,
    log: Arc<Mutex<Vec<Instant>>>,
}

impl Graph {
    /// Every read from now on costs `latency`.
    fn slow_down(&self, latency: Duration) {
        self.latency_us
            .store(latency.as_micros() as u64, Ordering::Relaxed);
    }
}

/// The layered graph, flushed and uncached. Its snapshots read node rows
/// with ranged requests, the route a large SST takes, so every point lookup
/// pays the store's latency.
async fn graph(name: &str) -> Graph {
    graph_of(name, WIDTH, BODY).await
}

/// [`graph`] with `width` nodes per layer of `body_len` bytes of text each.
async fn graph_of(name: &str, width: usize, body_len: usize) -> Graph {
    // Every test here measures a cold reader of a slow store: none of the
    // bytes it reads may be served from this process's own uploads (3.6
    // r4-uniq fresh objects). The override is process-wide, so it is set
    // before any test of this binary writes, not only by the ones that
    // count reads.
    namidb_storage::fresh_objects::set_budget_for_tests(Some(0));
    let latency_us = Arc::new(AtomicU64::new(0));
    let reads = Arc::new(AtomicUsize::new(0));
    let log = Arc::new(Mutex::new(Vec::new()));
    let store: Arc<dyn ObjectStore> = Arc::new(SlowReads {
        inner: Arc::new(InMemory::new()),
        latency_us: Arc::clone(&latency_us),
        reads: Arc::clone(&reads),
        log: Arc::clone(&log),
    });
    let paths = NamespacePaths::new("tenants", NamespaceId::new(name).unwrap());
    // No caches: every lookup reads the store, as on a cold one.
    let mut writer = WriterSession::open_with_caches(store, paths, SessionCaches::none())
        .await
        .unwrap();
    let mut ids = Vec::with_capacity(LAYERS * width);
    for k in 0..LAYERS * width {
        let id = NodeId::new();
        let mut properties = BTreeMap::new();
        properties.insert("k".to_string(), CoreValue::I64(k as i64));
        properties.insert("name".to_string(), CoreValue::Str(format!("d{k}")));
        properties.insert("body".to_string(), CoreValue::Str(body(k, body_len)));
        writer
            .upsert_node_with_labels(
                ["Doc".to_string()],
                id,
                &NodeWriteRecord {
                    properties,
                    schema_version: 0,
                    labels: vec![],
                },
            )
            .unwrap();
        ids.push(id);
    }
    for layer in 0..LAYERS - 1 {
        for from in 0..width {
            for to in 0..width {
                writer
                    .upsert_edge(
                        "LINKS",
                        ids[layer * width + from],
                        ids[(layer + 1) * width + to],
                        &EdgeWriteRecord::default(),
                    )
                    .unwrap();
            }
        }
    }
    writer.commit_batch().await.unwrap();
    let schema = SchemaBuilder::new()
        .label(LabelDef {
            name: "Doc".into(),
            properties: vec![
                PropertyDef::new("k", DataType::Int64, true).unwrap(),
                PropertyDef::new("name", DataType::Utf8, true)
                    .unwrap()
                    .with_unique(true),
                PropertyDef::new("body", DataType::Utf8, true).unwrap(),
            ],
        })
        .unwrap()
        .build();
    writer.flush(schema).await.unwrap();
    Graph {
        writer,
        latency_us,
        reads,
        log,
    }
}

fn plan(query: &str) -> LogicalPlan {
    optimize(
        lower(&parse(query).unwrap()).unwrap(),
        &StatsCatalog::empty(),
    )
}

/// The far endpoint: the first node of the last layer.
fn far() -> i64 {
    ((LAYERS - 1) * WIDTH) as i64
}

/// A path-binding var-length count into a bound endpoint, its CALL-subquery
/// form and a bounded path listing.
fn queries() -> Vec<String> {
    let t = far();
    vec![
        format!(
            "MATCH (a:Doc {{k: 0}}), (b:Doc {{k: {t}}}) \
             MATCH q = (a)-[:LINKS*1..10]-(b) RETURN count(q) AS c"
        ),
        format!(
            "MATCH (a:Doc {{k: 0}}), (b:Doc {{k: {t}}}) \
             CALL {{ WITH a, b MATCH q = (a)-[:LINKS*1..10]-(b) RETURN count(q) AS c }} \
             RETURN c"
        ),
        format!(
            "MATCH (a:Doc {{k: 0}}), (b:Doc {{k: {t}}}) \
             MATCH q = (a)-[:LINKS*1..10]-(b) RETURN length(q) AS l LIMIT 100000"
        ),
    ]
}

/// `allShortestPaths` binding its path used to read the node reached at
/// every hop of every walk, and so ran into the deadline like the walks
/// above. It now keeps node ids during the search and reads the nodes of the
/// paths it returns, once each: on the slow store it answers all 625
/// shortest paths with a few dozen node reads.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn all_shortest_paths_read_only_the_nodes_of_their_paths() {
    let g = graph("all-shortest-reads").await;
    let snap = g.writer.snapshot().with_ranged_reads(true);
    g.slow_down(READ_LATENCY);
    let t = far();
    let query = format!(
        "MATCH (a:Doc {{k: 0}}), (b:Doc {{k: {t}}}) \
         MATCH p = allShortestPaths((a)-[:LINKS*..10]-(b)) \
         RETURN count(*) AS n, min(length(p)) AS l, max(size(nodes(p))) AS s"
    );
    let plan = plan(&query);
    let before = g.reads.load(Ordering::Relaxed);
    let rows = execute_with_limits(&plan, &snap, &Params::new(), None, None)
        .await
        .expect(&query);
    let reads = g.reads.load(Ordering::Relaxed) - before;
    let row = &rows[0].bindings;
    let n = (WIDTH as i64).pow(LAYERS as u32 - 2);
    assert_eq!(row["n"], namidb_query::RuntimeValue::Integer(n), "{query}");
    assert_eq!(
        row["l"],
        namidb_query::RuntimeValue::Integer(LAYERS as i64 - 1)
    );
    assert_eq!(row["s"], namidb_query::RuntimeValue::Integer(LAYERS as i64));
    assert!(reads < 400, "{query}: {reads} store reads");
}

/// The walks of [`queries`] on the [`WIDE`] graph, their endpoints found by
/// the unique `name`.
fn wide_queries() -> Vec<String> {
    let (a, b) = ("d0".to_string(), format!("d{}", (LAYERS - 1) * WIDE));
    vec![
        format!(
            "MATCH (a:Doc {{name: '{a}'}}), (b:Doc {{name: '{b}'}}) \
             MATCH q = (a)-[:LINKS*1..10]-(b) RETURN count(q) AS c"
        ),
        format!(
            "MATCH (a:Doc {{name: '{a}'}}), (b:Doc {{name: '{b}'}}) \
             CALL {{ WITH a, b MATCH q = (a)-[:LINKS*1..10]-(b) RETURN count(q) AS c }} \
             RETURN c"
        ),
        format!(
            "MATCH (a:Doc {{name: '{a}'}}), (b:Doc {{name: '{b}'}}) \
             MATCH q = (a)-[:LINKS*1..10]-(b) RETURN length(q) AS l LIMIT 100000"
        ),
    ]
}

/// Nodes per layer of the deadline test's graph (about 46 MB of node text).
const WIDE: usize = 120;
/// What one read costs in the deadline test.
const DEADLINE_READ_LATENCY: Duration = Duration::from_millis(40);

/// A path-binding walk on a slow store stops at its deadline while it is
/// reading the store, long before it would have finished those reads.
///
/// Through 3.7 the walk read the node reached at every hop with a point
/// lookup that paid the store's latency, so a fixed one-second deadline
/// always fired between slow reads. A 3.8 reader keeps what it has read for
/// the statement (the node SST's bloom, its pages), so the walk reads the
/// store for a few dozen sequential lookups and parallel reads of the node
/// pages, and then runs on memory: with a fixed deadline the test saw a
/// CPU-bound walk and too few reads, and a deadline placed late in the reads
/// left too little read time after it to tell a walk that stops from one
/// that reads on. So a first run on a cold reader records when the reads
/// happen, and the measured run, on another cold reader of the same graph,
/// gets its deadline halfway through that read time. It must time out
/// before half of the read time still ahead of the deadline has passed. A
/// read-through the statement stops waiting for may finish on the cache's
/// own task (it fills the cache for other readers), so what is measured is
/// when the statement returns, not when the store goes quiet.
/// (`NAMIDB_RANGE_CACHE_INTERRUPTIBLE_READS=0` with
/// `NAMIDB_RANGE_READ_INTERRUPTIBLE=0`, the 3.5.4 reads that wait out every
/// read, fail this test.)
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_slow_path_walk_stops_at_its_deadline() {
    for (i, query) in wide_queries().into_iter().enumerate() {
        let plan = plan(&query);
        let cold_run = |name: String, deadline: Duration| {
            let plan = &plan;
            async move {
                let g = graph_of(&name, WIDE, BODY).await;
                g.slow_down(DEADLINE_READ_LATENCY);
                let snap = g.writer.snapshot().with_ranged_reads(true);
                let start = Instant::now();
                // A walk that ignores its deadline fails the test instead of
                // hanging it.
                let r = tokio::time::timeout(
                    deadline + Duration::from_secs(10),
                    execute_with_limits(plan, &snap, &Params::new(), Some(start + deadline), None),
                )
                .await
                .ok();
                let elapsed = start.elapsed();
                let log: Vec<Duration> = g
                    .log
                    .lock()
                    .unwrap()
                    .iter()
                    .map(|t| t.saturating_duration_since(start))
                    .collect();
                (r, elapsed, log)
            }
        };
        // Calibration: the walk outlives a deadline far past its reads.
        let (r, _, log) = cold_run(format!("trail-deadline-cal-{i}"), Duration::from_secs(5)).await;
        assert!(
            matches!(r, Some(Err(ExecError::Timeout))),
            "{query}: {r:?} (None: still running 10 s past its deadline)"
        );
        assert!(
            log.len() > 75,
            "{query}: {} reads on a cold reader",
            log.len()
        );
        let (first, last) = (log[0], *log.last().unwrap());
        let deadline = first + (last - first) / 2;
        // The read time still ahead of the deadline, the last read included.
        let ahead = last + DEADLINE_READ_LATENCY - deadline;
        assert!(
            ahead >= 8 * DEADLINE_READ_LATENCY,
            "{query}: only {ahead:?} of reads after the deadline ({} reads, {first:?} to {last:?})",
            log.len()
        );

        let (r, elapsed, measured) = cold_run(format!("trail-deadline-{i}"), deadline).await;
        let late = elapsed.saturating_sub(deadline);
        let before = measured.iter().filter(|t| **t < deadline).count();
        let quiet = measured
            .iter()
            .filter(|t| **t < deadline)
            .map(|t| deadline - *t)
            .min();
        eprintln!(
            "{query}: calibration {} reads {first:?}..{last:?}; deadline {deadline:?}, \
             {ahead:?} of reads ahead; stopped {late:?} after it, {before} reads before it, \
             the last {quiet:?} before it",
            log.len()
        );
        assert!(
            matches!(r, Some(Err(ExecError::Timeout))),
            "{query}: {r:?} after {elapsed:?} (None: still running 10 s past its deadline)"
        );
        assert!(
            late < ahead / 2,
            "{query}: stopped {late:?} after its deadline, with {ahead:?} of reads ahead of it"
        );
        // The walk really was reading the store when the deadline hit.
        assert!(
            quiet.is_some_and(|q| q < 4 * DEADLINE_READ_LATENCY),
            "{query}: the walk's last read before the deadline: {quiet:?} before it"
        );
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_slow_path_walk_stops_when_cancelled() {
    let g = graph("trail-cancel").await;
    let snap = g.writer.snapshot().with_ranged_reads(true);
    g.slow_down(READ_LATENCY);
    for query in queries() {
        let plan = plan(&query);
        let flag = Arc::new(AtomicBool::new(false));
        let delay = Duration::from_millis(300);
        let flipper = {
            let flag = Arc::clone(&flag);
            std::thread::spawn(move || {
                std::thread::sleep(delay);
                flag.store(true, Ordering::Relaxed);
                Instant::now()
            })
        };
        let result = namidb_storage::cancel::with_cancel_flag(
            flag,
            execute_with_limits(&plan, &snap, &Params::new(), None, None),
        )
        .await;
        let stopped = Instant::now();
        let cancelled_at = flipper.join().unwrap();
        let err = result.expect_err(&query);
        assert!(
            matches!(
                err,
                ExecError::Cancelled | ExecError::Storage(namidb_storage::Error::Cancelled)
            ),
            "{query}: {err:?}"
        );
        assert!(
            stopped.duration_since(cancelled_at) < GRACE,
            "{query}: kept running {:?} after the cancel",
            stopped.duration_since(cancelled_at)
        );
    }
}

/// A deadline that fires inside a storage read (here the batch property
/// lookup behind `UNWIND $names ... MATCH (d {name: i})`) is the query's
/// timeout. Storage reported it as its own timeout error, which bypassed the
/// conversion and reached clients as a 500 with a transient, auto-retried
/// code.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_deadline_inside_a_storage_read_is_a_timeout() {
    let g = graph("storage-deadline").await;
    let snap = g.writer.snapshot();
    // With the unique constraint in the catalog the MATCH is one batch
    // lookup of every name.
    let plan = optimize(
        lower(&parse("UNWIND $names AS i MATCH (d:Doc {name: i}) RETURN count(d) AS c").unwrap())
            .unwrap(),
        &StatsCatalog::from_manifest(&snap.manifest().manifest),
    );
    assert!(
        namidb_query::explain(&plan).contains("NodeByPropertyValue"),
        "{}",
        namidb_query::explain(&plan)
    );
    let mut params = Params::new();
    params.insert(
        "names".into(),
        namidb_query::RuntimeValue::List(
            (0..LAYERS * WIDTH)
                .map(|k| namidb_query::RuntimeValue::String(format!("d{k}")))
                .collect(),
        ),
    );
    // Every read outlasts the whole deadline, so it fires inside the first
    // storage read the lookup makes, not at an executor probe before it.
    g.slow_down(Duration::from_millis(400));
    let start = Instant::now();
    let err = execute_with_limits(
        &plan,
        &snap,
        &params,
        Some(start + Duration::from_millis(100)),
        None,
    )
    .await
    .expect_err("the lookup cannot finish in 100 ms");
    assert!(matches!(err, ExecError::Timeout), "{err:?}");
}

/// Embedding width for the vector tests.
const DIM: usize = 64;

/// `ssts` flushes of 40 `:Doc` nodes with an embedding each, uncached, so
/// a flat scan reads every SST from the store.
async fn embedded_docs(name: &str, ssts: usize) -> Graph {
    // Every test here measures a cold reader of a slow store: none of the
    // bytes it reads may be served from this process's own uploads (3.6
    // r4-uniq fresh objects). The override is process-wide, so it is set
    // before any test of this binary writes, not only by the ones that
    // count reads.
    namidb_storage::fresh_objects::set_budget_for_tests(Some(0));
    let latency_us = Arc::new(AtomicU64::new(0));
    let reads = Arc::new(AtomicUsize::new(0));
    let log = Arc::new(Mutex::new(Vec::new()));
    let store: Arc<dyn ObjectStore> = Arc::new(SlowReads {
        inner: Arc::new(InMemory::new()),
        latency_us: Arc::clone(&latency_us),
        reads: Arc::clone(&reads),
        log: Arc::clone(&log),
    });
    let paths = NamespacePaths::new("tenants", NamespaceId::new(name).unwrap());
    let mut writer = WriterSession::open_with_caches(store, paths, SessionCaches::none())
        .await
        .unwrap();
    let schema = || {
        SchemaBuilder::new()
            .label(LabelDef {
                name: "Doc".into(),
                properties: vec![PropertyDef::new("k", DataType::Int64, true).unwrap()],
            })
            .unwrap()
            .build()
    };
    for sst in 0..ssts {
        for i in 0..40 {
            let k = sst * 40 + i;
            let mut properties = BTreeMap::new();
            properties.insert("k".to_string(), CoreValue::I64(k as i64));
            let embedding: Vec<f32> = (0..DIM)
                .map(|d| ((k * 31 + d * 7) % 97) as f32 / 97.0 + 0.01)
                .collect();
            properties.insert("embedding".to_string(), CoreValue::Vec(embedding));
            writer
                .upsert_node_with_labels(
                    ["Doc".to_string()],
                    NodeId::new(),
                    &NodeWriteRecord {
                        properties,
                        schema_version: 0,
                        labels: vec![],
                    },
                )
                .unwrap();
        }
        writer.commit_batch().await.unwrap();
        writer.flush(schema()).await.unwrap();
    }
    Graph {
        writer,
        latency_us,
        reads,
        log,
    }
}

fn query_vector(value: f32) -> Params {
    let mut params = Params::new();
    params.insert(
        "v".into(),
        namidb_query::RuntimeValue::Vector(vec![value; DIM]),
    );
    params
}

/// With no vector index the search is the exact flat scan of the label.
const FLAT_COSINE: &str =
    "CALL search.vector({label: 'Doc', property: 'embedding', query: $v, k: 5}) \
                           YIELD node, score RETURN node.k AS k, score";

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_flat_vector_scan_stops_at_its_deadline() {
    let g = embedded_docs("flat-scan-deadline", 48).await;
    let snap = g.writer.snapshot();
    let plan = plan(FLAT_COSINE);
    // A read in flight when the deadline passes still completes, so the
    // overshoot is at least one SST's few reads; keep them short.
    g.slow_down(Duration::from_millis(100));
    let timeout = Duration::from_millis(300);
    let start = Instant::now();
    let err = execute_with_limits(
        &plan,
        &snap,
        &query_vector(0.5),
        Some(start + timeout),
        None,
    )
    .await
    .expect_err("48 SSTs at 100 ms a read cannot be scanned in 300 ms");
    let elapsed = start.elapsed();
    assert!(matches!(err, ExecError::Timeout), "{err:?}");
    assert!(elapsed < timeout + GRACE, "timed out after {elapsed:?}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_zero_cosine_query_answers_empty_without_a_scan() {
    let g = embedded_docs("zero-cosine", 3).await;
    let snap = g.writer.snapshot();
    g.slow_down(Duration::from_millis(250));
    let before = g.reads.load(Ordering::Relaxed);
    let rows = execute_with_limits(&plan(FLAT_COSINE), &snap, &query_vector(0.0), None, None)
        .await
        .unwrap();
    assert!(rows.is_empty(), "{rows:?}");
    assert_eq!(
        g.reads.load(Ordering::Relaxed),
        before,
        "a zero cosine query read the store"
    );
}
