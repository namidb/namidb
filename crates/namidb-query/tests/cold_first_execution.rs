//! What a first execution reads after a restart and the open-time warm-up,
//! and after a flush, the published-state warm-up and an idle period.
//!
//! A store whose every GET takes a fixed latency records each request (path,
//! range, start); the elapsed time over that latency is the longest chain of
//! dependent rounds. Run with `--nocapture` to see every request.
#![cfg(feature = "text-index")]

use std::collections::BTreeMap;
use std::fmt;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use futures::stream::BoxStream;
use namidb_core::id::{NamespaceId, NodeId};
use namidb_core::schema::{DataType, LabelDef, PropertyDef, Schema, SchemaBuilder};
use namidb_core::value::Value as CoreValue;
use namidb_query::{execute, lower, optimize, parse, Params, RuntimeValue, StatsCatalog};
use namidb_storage::manifest::TextIndexDescriptor;
use namidb_storage::read::SnapshotCell;
use namidb_storage::{
    EdgeWriteRecord, NamespacePaths, NodeWriteRecord, SessionCaches, WriterSession,
};
use object_store::memory::InMemory;
use object_store::path::Path;
use object_store::{
    CopyOptions, GetOptions, GetResult, ListResult, MultipartUpload, ObjectMeta, ObjectStore,
    PutMultipartOptions, PutOptions, PutPayload, PutResult,
};

/// Every test of this binary holds this for its whole body:
/// `clear_shared_caches`, the projected-read switch and the process-wide read
/// caches decide how many requests a cold or warm read makes, and each test
/// clears or switches them and counts those requests.
static SERIAL: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

const LATENCY: Duration = Duration::from_millis(20);

#[derive(Debug, Clone)]
struct Get {
    path: String,
    range: String,
    at_ms: u128,
}

#[derive(Debug)]
struct RecordingStore {
    inner: InMemory,
    on: AtomicBool,
    in_flight: AtomicUsize,
    max_in_flight: AtomicUsize,
    log: Mutex<Vec<Get>>,
    t0: Mutex<Instant>,
}

impl RecordingStore {
    fn start(&self) {
        self.log.lock().unwrap().clear();
        self.max_in_flight.store(0, Ordering::SeqCst);
        *self.t0.lock().unwrap() = Instant::now();
        self.on.store(true, Ordering::SeqCst);
    }
    fn stop(&self) -> Vec<Get> {
        self.on.store(false, Ordering::SeqCst);
        std::mem::take(&mut *self.log.lock().unwrap())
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
        if !self.on.load(Ordering::SeqCst) {
            return self.inner.get_opts(location, options).await;
        }
        let at_ms = self.t0.lock().unwrap().elapsed().as_millis();
        self.log.lock().unwrap().push(Get {
            path: location.to_string(),
            range: format!("{:?} head={}", options.range, options.head),
            at_ms,
        });
        let now = self.in_flight.fetch_add(1, Ordering::SeqCst) + 1;
        self.max_in_flight.fetch_max(now, Ordering::SeqCst);
        tokio::time::sleep(LATENCY).await;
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
    fn list(&self, prefix: Option<&Path>) -> BoxStream<'static, object_store::Result<ObjectMeta>> {
        if self.on.load(Ordering::SeqCst) {
            self.log.lock().unwrap().push(Get {
                path: format!("LIST {prefix:?}"),
                range: String::new(),
                at_ms: self.t0.lock().unwrap().elapsed().as_millis(),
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
        self.inner.copy_opts(from, to, options).await
    }
}

fn schema() -> Schema {
    SchemaBuilder::new()
        .label(LabelDef {
            name: "Item".into(),
            properties: vec![PropertyDef::new("uid", DataType::Utf8, false)
                .unwrap()
                .with_unique(true)],
        })
        .unwrap()
        .label(LabelDef {
            name: "Doc".into(),
            properties: vec![
                PropertyDef::new("key", DataType::Utf8, false)
                    .unwrap()
                    .with_unique(true),
                PropertyDef::new("body", DataType::Utf8, true).unwrap(),
            ],
        })
        .unwrap()
        .build()
}

fn rec(props: Vec<(&str, CoreValue)>) -> NodeWriteRecord {
    let mut properties = BTreeMap::new();
    for (k, v) in props {
        properties.insert(k.to_string(), v);
    }
    NodeWriteRecord {
        properties,
        schema_version: 1,
        ..Default::default()
    }
}

const WORDS: [&str; 12] = [
    "alpha", "beta", "gamma", "delta", "storage", "graph", "engine", "index", "vector", "item",
    "search", "query",
];

fn body(n: usize) -> String {
    let mut out = String::new();
    for w in 0..40 {
        out.push_str(WORDS[(n * 7 + w * 3) % WORDS.len()]);
        out.push(' ');
        if w % 5 == 0 {
            out.push_str(&format!("t{} ", (n + w) % 97));
        }
    }
    out
}

async fn build(store: Arc<dyn ObjectStore>, paths: NamespacePaths, flushes: usize, compact: bool) {
    let mut writer = WriterSession::open(store, paths).await.unwrap();
    writer
        .register_text_index(
            TextIndexDescriptor::new("doc_ft".into(), "Doc".into(), vec!["body".into()]),
            false,
        )
        .await
        .unwrap();
    let per = 600;
    for f in 0..flushes {
        for i in 0..per {
            let n = f * per + i;
            let item = NodeId::new();
            let doc = NodeId::new();
            writer
                .upsert_node(
                    "Item",
                    item,
                    &rec(vec![("uid", CoreValue::Str(format!("u-{n}")))]),
                )
                .unwrap();
            writer
                .upsert_node(
                    "Doc",
                    doc,
                    &rec(vec![
                        ("key", CoreValue::Str(format!("d-{n}"))),
                        ("body", CoreValue::Str(body(n))),
                    ]),
                )
                .unwrap();
            writer
                .upsert_edge(
                    "R",
                    item,
                    doc,
                    &EdgeWriteRecord {
                        properties: BTreeMap::new(),
                        schema_version: 1,
                    },
                )
                .unwrap();
        }
        writer.commit_batch().await.unwrap();
        writer.flush(schema()).await.unwrap();
    }
    if compact {
        writer.compact_l0(&schema()).await.unwrap();
    }
}

fn summarize(label: &str, gets: &[Get], elapsed: Duration) {
    let rounds = elapsed.as_secs_f64() / LATENCY.as_secs_f64();
    eprintln!(
        "== {label}: {} requests, {:.1} rounds, {:?}",
        gets.len(),
        rounds,
        elapsed
    );
    for g in gets {
        let short = g.path.rsplit('/').take(2).collect::<Vec<_>>();
        eprintln!(
            "   {:>5} ms  {:<70} {}",
            g.at_ms,
            format!("{}/{}", short.get(1).unwrap_or(&""), short[0]),
            g.range
        );
    }
}

async fn run(
    snapshot: &namidb_storage::read::Snapshot<'_>,
    query: &str,
    params: &Params,
) -> Vec<namidb_query::Row> {
    let catalog = StatsCatalog::from_manifest(&snapshot.manifest().manifest);
    let plan = optimize(lower(&parse(query).unwrap()).unwrap(), &catalog);
    execute(&plan, snapshot, params).await.unwrap()
}

struct Measured {
    requests: usize,
    /// Elapsed time over the store latency (includes CPU time).
    rounds: f64,
    /// Waves of requests: a request that starts after an earlier wave's
    /// first request could have completed opens a new wave. The longest
    /// chain of dependent requests, independent of CPU speed.
    waves: usize,
    rows: Vec<String>,
}

fn waves(gets: &[Get]) -> usize {
    let mut starts: Vec<u128> = gets.iter().map(|get| get.at_ms).collect();
    starts.sort_unstable();
    let latency = LATENCY.as_millis();
    let mut waves = 0;
    let mut wave_end = 0u128;
    for start in starts {
        if waves == 0 || start >= wave_end {
            waves += 1;
            wave_end = start + latency;
        }
    }
    waves
}

async fn measure(
    recording: &RecordingStore,
    cell: &SnapshotCell,
    label: &str,
    query: &str,
    params: &Params,
) -> Measured {
    let pinned = cell.load();
    let owned = pinned.arc();
    let snapshot = owned.borrow();
    recording.start();
    let t = Instant::now();
    let rows = run(&snapshot, query, params).await;
    let elapsed = t.elapsed();
    let gets = recording.stop();
    summarize(&format!("{label} rows={}", rows.len()), &gets, elapsed);
    let mut rows: Vec<String> = rows.iter().map(|row| format!("{row:?}")).collect();
    rows.sort();
    Measured {
        requests: gets.len(),
        rounds: elapsed.as_secs_f64() / LATENCY.as_secs_f64(),
        waves: waves(&gets),
        rows,
    }
}

const LOOKUP: &str = "MATCH (i:Item {uid: $x})-[:R]->(d:Doc) RETURN d.body AS b";
const BM25: &str = "CALL search.bm25({label: 'Doc', text_properties: ['body'], query: $q, k: 10}) \
                    YIELD node, score RETURN node.key AS k, score";

fn lookup_params(n: usize) -> Params {
    let mut params = Params::new();
    params.insert("x".into(), RuntimeValue::String(format!("u-{n}")));
    params
}

fn text_params() -> Params {
    let mut params = Params::new();
    params.insert("q".into(), RuntimeValue::String("gamma t42".into()));
    params
}

/// Cold (after a restart and the open-time warm-up) and warm costs of a
/// lookup + expand and of a full-text search, then of a lookup into what a
/// later flush published, after the published-state warm-up and an idle
/// period. Returns (cold lookup, warm lookup, cold bm25, warm bm25,
/// published lookup).
async fn scenario(
    name: &str,
    flushes: usize,
    compact: bool,
) -> (Measured, Measured, Measured, Measured, Measured) {
    let recording = Arc::new(RecordingStore {
        inner: InMemory::new(),
        on: AtomicBool::new(false),
        in_flight: AtomicUsize::new(0),
        max_in_flight: AtomicUsize::new(0),
        log: Mutex::new(Vec::new()),
        t0: Mutex::new(Instant::now()),
    });
    let store: Arc<dyn ObjectStore> = recording.clone();
    let paths = NamespacePaths::new("tenants", NamespaceId::new(name).unwrap());
    build(store.clone(), paths.clone(), flushes, compact).await;
    // Restart: every process-wide cache is empty, a fresh session opens.
    namidb_storage::clear_shared_caches();
    namidb_storage::prune_shared_caches(&paths);
    let mut writer =
        WriterSession::open_if_exists(store.clone(), paths.clone(), SessionCaches::shared())
            .await
            .unwrap()
            .unwrap();
    let cell = SnapshotCell::new(writer.owned_snapshot());
    let known = {
        let pinned = cell.load();
        let owned = pinned.arc();
        let snapshot = owned.borrow();
        let summary = snapshot.prefetch_read_metadata().await.unwrap();
        eprintln!("{name} prefetch: {summary:?}");
        namidb_storage::read::warm_published::manifest_sst_ids(&snapshot.manifest().manifest)
    };
    let x = flushes * 600 / 2 + 7;
    let cold = measure(
        &recording,
        &cell,
        &format!("{name} lookup cold"),
        LOOKUP,
        &lookup_params(x),
    )
    .await;
    let warm = measure(
        &recording,
        &cell,
        &format!("{name} lookup warm"),
        LOOKUP,
        &lookup_params(x),
    )
    .await;
    let bm25_cold = measure(
        &recording,
        &cell,
        &format!("{name} bm25 cold"),
        BM25,
        &text_params(),
    )
    .await;
    let bm25_warm = measure(
        &recording,
        &cell,
        &format!("{name} bm25 warm"),
        BM25,
        &text_params(),
    )
    .await;

    // A later write burst and flush publish a new node SST; the
    // published-state warm-up warms it, then nothing happens for a while.
    let first_new = flushes * 600;
    for i in 0..300 {
        let n = first_new + i;
        let item = NodeId::new();
        let doc = NodeId::new();
        writer
            .upsert_node(
                "Item",
                item,
                &rec(vec![("uid", CoreValue::Str(format!("u-{n}")))]),
            )
            .unwrap();
        writer
            .upsert_node(
                "Doc",
                doc,
                &rec(vec![
                    ("key", CoreValue::Str(format!("d-{n}"))),
                    ("body", CoreValue::Str(body(n))),
                ]),
            )
            .unwrap();
        writer
            .upsert_edge(
                "R",
                item,
                doc,
                &EdgeWriteRecord {
                    properties: BTreeMap::new(),
                    schema_version: 1,
                },
            )
            .unwrap();
    }
    writer.commit_batch().await.unwrap();
    writer.flush(schema()).await.unwrap();
    cell.store(writer.owned_snapshot());
    {
        let pinned = cell.load();
        let owned = pinned.arc();
        let snapshot = owned.borrow();
        let summary = snapshot.prefetch_published_metadata(&known).await.unwrap();
        eprintln!("{name} published warm: {summary:?}");
    }
    tokio::time::sleep(Duration::from_secs(2)).await;
    let published = measure(
        &recording,
        &cell,
        &format!("{name} lookup into published after idle"),
        LOOKUP,
        &lookup_params(first_new + 123),
    )
    .await;
    (cold, warm, bm25_cold, bm25_warm, published)
}

/// A first execution after a restart and the warm-up costs a small, bounded
/// number of dependent object-store rounds, on a compacted store and on a
/// deep L0, and returns what the repeat returns; so does a lookup into what
/// a later flush published, after an idle period.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn cold_first_execution_is_a_few_concurrent_rounds() {
    let _serial = SERIAL.lock().await;
    for (name, flushes, compact) in [("cold-compacted", 6, true), ("cold-deep", 12, false)] {
        let (cold, warm, bm25_cold, bm25_warm, published) = scenario(name, flushes, compact).await;
        eprintln!(
            "{name}: lookup cold {} req / {} waves / {:.1} rounds, warm {} req; bm25 cold {} req / \
             {} waves / {:.1} rounds; published {} req / {} waves / {:.1} rounds",
            cold.requests,
            cold.waves,
            cold.rounds,
            warm.requests,
            bm25_cold.requests,
            bm25_cold.waves,
            bm25_cold.rounds,
            published.requests,
            published.waves,
            published.rounds
        );
        assert_eq!(cold.rows.len(), 1, "{name}");
        assert_eq!(
            cold.rows, warm.rows,
            "{name}: the cold answer is the warm one"
        );
        assert_eq!(
            bm25_cold.rows, bm25_warm.rows,
            "{name}: the cold ranking is the warm one"
        );
        assert_eq!(bm25_cold.rows.len(), 10, "{name}");
        assert_eq!(published.rows.len(), 1, "{name}");
        assert_eq!(warm.requests, 0, "{name}: the repeat reads nothing");
        // 3.6 before this change: 13 requests in 13 waves (13-14 rounds),
        // all but the two record reads navigation (`NAMIDB_WARM_SIDECARS=0`
        // reproduces it). Now: the item's record, then the document's.
        assert!(cold.requests <= 4, "{name}: {} requests", cold.requests);
        assert!(
            cold.waves <= 3,
            "{name}: cold lookup took {} waves",
            cold.waves
        );
        assert!(
            bm25_cold.waves <= 3,
            "{name}: cold bm25 took {} waves",
            bm25_cold.waves
        );
        assert!(
            published.requests <= 4,
            "{name}: {} requests",
            published.requests
        );
        assert!(
            published.waves <= 3,
            "{name}: lookup into the published SST took {} waves",
            published.waves
        );
    }
}

/// 3.7: a cold point read costs the same object-store requests with the
/// projected endpoint reads on as with them off (round 2's projected route
/// first took 6 dependent requests where the whole read takes 2): a small
/// read never builds a structural index or opens property pages on a cold
/// reader, it reads the records whole. Both runs return the same rows.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_cold_point_read_costs_no_more_with_projected_reads() {
    use namidb_storage::read::set_projected_node_reads_for_tests;
    let _serial = SERIAL.lock().await;
    let mut measured = Vec::new();
    for on in [false, true] {
        set_projected_node_reads_for_tests(Some(on));
        let name = format!("cold-projected-{on}");
        let (cold, warm, _, _, published) = scenario(&name, 6, true).await;
        eprintln!(
            "{name}: cold {} req / {} waves, warm {} req, published {} req / {} waves",
            cold.requests, cold.waves, warm.requests, published.requests, published.waves
        );
        measured.push((cold, published));
    }
    set_projected_node_reads_for_tests(None);
    let (off_cold, off_published) = &measured[0];
    let (on_cold, on_published) = &measured[1];
    assert_eq!(on_cold.rows, off_cold.rows);
    assert_eq!(on_published.rows, off_published.rows);
    assert!(
        on_cold.requests <= off_cold.requests && on_cold.waves <= off_cold.waves,
        "cold: on {} req / {} waves, off {} req / {} waves",
        on_cold.requests,
        on_cold.waves,
        off_cold.requests,
        off_cold.waves
    );
    assert!(
        on_published.requests <= off_published.requests
            && on_published.waves <= off_published.waves,
        "published: on {} req / {} waves, off {} req / {} waves",
        on_published.requests,
        on_published.waves,
        off_published.requests,
        off_published.waves
    );
}
