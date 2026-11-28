//! Object-store round trips of one small auto-commit write statement.
//!
//! On a remote object store every request costs tens of milliseconds and
//! a small write's latency is the number of requests it issues one after
//! another. This file records every request a statement makes, from the
//! apply through the acknowledged commit, on a graph with several flushed
//! generations (so lookups have SSTs to probe), and pins the counts.

use std::collections::BTreeMap;
use std::fmt;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use futures::stream::BoxStream;
use namidb_core::id::{NamespaceId, NodeId};
use namidb_core::schema::{DataType, LabelDef, PropertyDef, SchemaBuilder};
use namidb_core::value::Value as CoreValue;
use namidb_query::cost::StatsCatalog;
use namidb_query::{
    execute_write_staged, lower, optimize, parse, LogicalPlan, Params, RuntimeValue,
};
use namidb_storage::{NamespacePaths, NodeWriteRecord, WriterSession};
use object_store::memory::InMemory;
use object_store::path::Path;
use object_store::{
    CopyOptions, GetOptions, GetResult, ListResult, MultipartUpload, ObjectMeta, ObjectStore,
    PutMultipartOptions, PutOptions, PutPayload, PutResult,
};

#[derive(Clone, Debug)]
struct Request {
    op: &'static str,
    path: String,
    start_us: u64,
    end_us: u64,
}

/// Records every request with its start/end time and can add a fixed
/// latency to each one, so serial chains show up as elapsed time.
#[derive(Debug)]
struct RecordingStore {
    inner: Arc<dyn ObjectStore>,
    log: Mutex<Vec<Request>>,
    recording: AtomicBool,
    latency_us: AtomicU64,
    epoch: Mutex<Instant>,
}

impl RecordingStore {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            inner: Arc::new(InMemory::new()),
            log: Mutex::new(Vec::new()),
            recording: AtomicBool::new(false),
            latency_us: AtomicU64::new(0),
            epoch: Mutex::new(Instant::now()),
        })
    }

    fn start(&self) {
        *self.epoch.lock().unwrap() = Instant::now();
        self.log.lock().unwrap().clear();
        self.recording.store(true, Ordering::SeqCst);
    }

    fn stop(&self) -> Vec<Request> {
        self.recording.store(false, Ordering::SeqCst);
        std::mem::take(&mut *self.log.lock().unwrap())
    }

    async fn around<T>(
        &self,
        op: &'static str,
        path: &Path,
        fut: impl std::future::Future<Output = T>,
    ) -> T {
        let recording = self.recording.load(Ordering::SeqCst);
        let epoch = *self.epoch.lock().unwrap();
        let start_us = epoch.elapsed().as_micros() as u64;
        let latency = self.latency_us.load(Ordering::SeqCst);
        if latency > 0 {
            tokio::time::sleep(Duration::from_micros(latency)).await;
        }
        let out = fut.await;
        if recording {
            self.log.lock().unwrap().push(Request {
                op,
                path: path.to_string(),
                start_us,
                end_us: epoch.elapsed().as_micros() as u64,
            });
        }
        out
    }
}

impl fmt::Display for RecordingStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "RecordingStore")
    }
}

#[async_trait::async_trait]
impl ObjectStore for RecordingStore {
    async fn put_opts(
        &self,
        location: &Path,
        payload: PutPayload,
        opts: PutOptions,
    ) -> object_store::Result<PutResult> {
        self.around(
            "PUT",
            location,
            self.inner.put_opts(location, payload, opts),
        )
        .await
    }

    async fn put_multipart_opts(
        &self,
        location: &Path,
        opts: PutMultipartOptions,
    ) -> object_store::Result<Box<dyn MultipartUpload>> {
        self.around(
            "PUT_MULTIPART",
            location,
            self.inner.put_multipart_opts(location, opts),
        )
        .await
    }

    async fn get_opts(
        &self,
        location: &Path,
        options: GetOptions,
    ) -> object_store::Result<GetResult> {
        let op = if options.head { "HEAD" } else { "GET" };
        self.around(op, location, self.inner.get_opts(location, options))
            .await
    }

    fn delete_stream(
        &self,
        locations: BoxStream<'static, object_store::Result<Path>>,
    ) -> BoxStream<'static, object_store::Result<Path>> {
        self.inner.delete_stream(locations)
    }

    fn list(&self, prefix: Option<&Path>) -> BoxStream<'static, object_store::Result<ObjectMeta>> {
        if self.recording.load(Ordering::SeqCst) {
            self.log.lock().unwrap().push(Request {
                op: "LIST",
                path: prefix.map(|p| p.to_string()).unwrap_or_default(),
                start_us: 0,
                end_us: 0,
            });
        }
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
        self.around("COPY", to, self.inner.copy_opts(from, to, options))
            .await
    }
}

fn schema() -> namidb_core::schema::Schema {
    SchemaBuilder::new()
        .label(LabelDef {
            name: "Doc".into(),
            properties: vec![PropertyDef::new("key", DataType::Utf8, false)
                .unwrap()
                .with_unique(true)],
        })
        .unwrap()
        .build()
}

fn doc(key: String) -> NodeWriteRecord {
    NodeWriteRecord {
        properties: BTreeMap::from([("key".into(), CoreValue::Str(key))]),
        schema_version: 1,
        ..Default::default()
    }
}

fn plan_for(writer: &WriterSession, cypher: &str) -> LogicalPlan {
    let query = parse(cypher).unwrap();
    let snapshot = writer.snapshot();
    let catalog = StatsCatalog::from_manifest(&snapshot.manifest().manifest);
    drop(snapshot);
    optimize(lower(&query).unwrap(), &catalog)
}

fn params(key: &str) -> Params {
    let mut p = Params::new();
    p.insert("k".into(), RuntimeValue::String(key.into()));
    p.insert("v".into(), RuntimeValue::Integer(7));
    p
}

/// Longest chain of requests where each starts after the previous one
/// ended: the number of round trips the statement waited for one after the
/// other (each request carries the injected latency).
fn serial_round_trips(log: &[Request]) -> usize {
    let mut sorted: Vec<&Request> = log.iter().filter(|r| r.op != "LIST").collect();
    sorted.sort_by_key(|r| r.end_us);
    let mut chain = vec![0usize; sorted.len()];
    for i in 0..sorted.len() {
        let before = (0..i)
            .filter(|&j| sorted[j].end_us <= sorted[i].start_us)
            .map(|j| chain[j])
            .max()
            .unwrap_or(0);
        chain[i] = before + 1;
    }
    chain.into_iter().max().unwrap_or(0)
}

fn summarize(label: &str, log: &[Request]) -> String {
    let mut out = format!(
        "{label}: {} requests, {} serial\n",
        log.len(),
        serial_round_trips(log)
    );
    for r in log {
        out.push_str(&format!(
            "  {:>8}..{:>8} us {:<5} {}\n",
            r.start_us, r.end_us, r.op, r.path
        ));
    }
    out
}

const LATENCY_US: u64 = 20_000;

/// A graph with `generations` flushed node SSTs holding unique keys.
async fn seeded(name: &str, generations: usize) -> (Arc<RecordingStore>, WriterSession) {
    let store = RecordingStore::new();
    let paths = NamespacePaths::new("tenants", NamespaceId::new(name).unwrap());
    let mut writer = WriterSession::open(store.clone(), paths).await.unwrap();
    for generation in 0..generations {
        for i in 0..200 {
            writer
                .upsert_node("Doc", NodeId::new(), &doc(format!("doc-{generation}-{i}")))
                .unwrap();
        }
        writer.commit_batch().await.unwrap();
        writer.flush(schema()).await.unwrap();
    }
    store.latency_us.store(LATENCY_US, Ordering::SeqCst);
    (store, writer)
}

struct Measured {
    apply: Vec<Request>,
    commit: Vec<Request>,
}

async fn one_statement(
    store: &RecordingStore,
    writer: &mut WriterSession,
    cypher: &str,
    params: &Params,
) -> Measured {
    let plan = plan_for(writer, cypher);
    store.start();
    execute_write_staged(&plan, writer, params).await.unwrap();
    let apply = store.stop();
    store.start();
    writer.commit_batch().await.unwrap();
    let commit = store.stop();
    Measured { apply, commit }
}

fn assert_commit_is_two_round_trips(m: &Measured, what: &str) {
    let wal_puts = m
        .commit
        .iter()
        .filter(|r| r.op == "PUT" && r.path.contains("/wal/"))
        .count();
    assert_eq!(
        wal_puts,
        1,
        "{what}: one WAL PUT per commit\n{}",
        summarize("commit", &m.commit)
    );
    assert_eq!(
        serial_round_trips(&m.commit),
        2,
        "{what}: WAL || manifest body, then the pointer CAS\n{}",
        summarize("commit", &m.commit)
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_small_write_waits_for_few_round_trips() {
    let (store, mut writer) = seeded("small-write-round-trips", 6).await;

    // Cold MERGE of an existing key: the unique sidecars of the six SSTs are
    // probed concurrently (3.5.5 walked them one after the other: 31 serial
    // requests here), then the one node record is read.
    let m = one_statement(
        &store,
        &mut writer,
        "MERGE (d:Doc {key: $k}) SET d.v = $v",
        &params("doc-2-17"),
    )
    .await;
    let report = summarize("apply", &m.apply);
    assert!(serial_round_trips(&m.apply) <= 12, "cold MERGE\n{report}");
    assert_commit_is_two_round_trips(&m, "cold MERGE");

    // Warm MERGE of a new key: one concurrent pass over the SST leaves.
    let m = one_statement(
        &store,
        &mut writer,
        "MERGE (d:Doc {key: $k}) SET d.v = $v",
        &params("new-1"),
    )
    .await;
    let report = summarize("apply", &m.apply);
    assert!(
        serial_round_trips(&m.apply) <= 2,
        "warm MERGE of a new key\n{report}"
    );
    assert_commit_is_two_round_trips(&m, "warm MERGE");

    // CREATE with a unique key the writer's index cannot answer: a point
    // probe of the sidecars, never a scan of the label's node SSTs.
    let m = one_statement(
        &store,
        &mut writer,
        "CREATE (:Doc {key: $k, v: $v})",
        &params("new-2"),
    )
    .await;
    let report = summarize("apply", &m.apply);
    assert!(
        m.apply.iter().all(|r| !r.path.ends_with("nodes.parquet")),
        "CREATE must not scan the label\n{report}"
    );
    assert!(serial_round_trips(&m.apply) <= 2, "CREATE\n{report}");
    assert_commit_is_two_round_trips(&m, "CREATE");
}

fn rows_param(keys: &[String]) -> Params {
    let mut p = Params::new();
    p.insert(
        "rows".into(),
        RuntimeValue::List(
            keys.iter()
                .map(|k| {
                    RuntimeValue::Map(BTreeMap::from([(
                        "k".to_string(),
                        RuntimeValue::String(k.clone()),
                    )]))
                })
                .collect(),
        ),
    );
    p
}

/// P3: the round trips a batch of keys waits for do not grow with the number
/// of SSTs the graph has accumulated.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_key_batch_costs_one_probe_pass_whatever_the_sst_count() {
    let mut serial = Vec::new();
    for generations in [2usize, 8] {
        let (store, mut writer) =
            seeded(&format!("key-batch-{generations}-ssts"), generations).await;
        let mut keys: Vec<String> = (0..60)
            .map(|i| format!("doc-{}-{}", i % generations, i))
            .collect();
        keys.extend((0..20).map(|i| format!("fresh-{i}")));
        let m = one_statement(
            &store,
            &mut writer,
            "UNWIND $rows AS r MERGE (d:Doc {key: r.k}) SET d.v = 1",
            &rows_param(&keys),
        )
        .await;
        assert_commit_is_two_round_trips(&m, "UNWIND MERGE");
        serial.push((
            generations,
            serial_round_trips(&m.apply),
            summarize("apply", &m.apply),
        ));

        // A batch CREATE of new unique keys seeds them in one pass.
        let fresh: Vec<String> = (0..50).map(|i| format!("created-{i}")).collect();
        let m = one_statement(
            &store,
            &mut writer,
            "UNWIND $rows AS r CREATE (:Doc {key: r.k})",
            &rows_param(&fresh),
        )
        .await;
        let report = summarize("apply", &m.apply);
        assert!(
            m.apply.iter().all(|r| !r.path.ends_with("nodes.parquet")),
            "batch CREATE must not scan the label ({generations} SSTs)\n{report}"
        );
        assert!(
            serial_round_trips(&m.apply) <= 4,
            "batch CREATE ({generations} SSTs)\n{report}"
        );
        assert_commit_is_two_round_trips(&m, "UNWIND CREATE");
    }
    let (_, few, few_report) = &serial[0];
    let (_, many, many_report) = &serial[1];
    assert!(
        *many <= *few + 1,
        "8 SSTs must not cost more sequential round trips than 2 SSTs:\n\
         2 SSTs: {few_report}\n8 SSTs: {many_report}"
    );
}
