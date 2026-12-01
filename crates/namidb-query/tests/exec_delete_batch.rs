//! Batched DELETE / DETACH DELETE.
//!
//! Deleting a node used to cost several times creating it: every deleted
//! node re-listed the edge types, took a fresh snapshot per type and ran a
//! property-hydrating adjacency lookup per type and direction, and an
//! inverse lookup walked every memtable edge of the type (including the
//! delete's own tombstones). These tests pin the batched route:
//!
//! * the object-store reads of a DETACH DELETE over flushed SSTs stay a small
//! constant per batch instead of growing per node (counted with a store
//! that records every GET), and are a fraction of the 3.5.5 per-row route;
//! * the end state equals the per-row route's (differential), on a graph
//! with several edge types, both directions, edges inside the batch,
//! memtable and staged edges;
//! * exact semantics: a connected node still refuses a bare DELETE, counts
//! are exact (self-loops and repeated rows count once), and a deleted
//! unique key can be created again in the same and in the next statement.

// Tests serialise on a process-wide std mutex (they share env knobs and
// counters) and each runs on its own current-thread runtime, so holding
// the guard across awaits only orders whole tests.
#![allow(clippy::await_holding_lock)]

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use futures::stream::BoxStream;
use namidb_core::id::{NamespaceId, NodeId};
use namidb_core::schema::{DataType, LabelDef, PropertyDef, SchemaBuilder};
use namidb_core::value::Value as CoreValue;
use namidb_query::cost::StatsCatalog;
use namidb_query::{
    execute_write, execute_write_staged, lower, optimize, parse, Params, RuntimeValue,
};
use namidb_storage::{EdgeWriteRecord, NamespacePaths, NodeWriteRecord, WriterSession};
use object_store::memory::InMemory;
use object_store::path::Path;
use object_store::{
    CopyOptions, GetOptions, GetResult, ListResult, MultipartUpload, ObjectMeta, ObjectStore,
    PutMultipartOptions, PutOptions, PutPayload, PutResult,
};

/// The route knob is process-wide; tests that flip it or count reads run one
/// at a time.
static SERIAL: Mutex<()> = Mutex::new(());

fn serial() -> std::sync::MutexGuard<'static, ()> {
    let guard = SERIAL.lock().unwrap_or_else(|poison| poison.into_inner());
    // Raw reads, not the pages the shared range cache rounds to; set before
    // any store is touched, whichever test runs first.
    std::env::set_var("NAMIDB_RAM_PAGE_CACHE_MAX_BYTES", "0");
    guard
}

/// Parse, lower and optimize like the server does.
fn plan(text: &str) -> namidb_query::LogicalPlan {
    optimize(
        lower(&parse(text).unwrap()).unwrap(),
        &StatsCatalog::empty(),
    )
}

fn set_route(batched: bool) {
    std::env::set_var("NAMIDB_DELETE_BATCH", if batched { "1" } else { "0" });
}

/// Counts every GET (not HEAD) the engine issues.
#[derive(Debug)]
struct CountingStore {
    inner: Arc<dyn ObjectStore>,
    gets: AtomicU64,
}

impl fmt::Display for CountingStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "CountingStore({})", self.inner)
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
        if !options.head {
            self.gets.fetch_add(1, Ordering::Relaxed);
        }
        self.inner.get_opts(location, options).await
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

    fn delete_stream(
        &self,
        locations: BoxStream<'static, object_store::Result<Path>>,
    ) -> BoxStream<'static, object_store::Result<Path>> {
        self.inner.delete_stream(locations)
    }
}

fn splitmix(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e3779b97f4a7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
    x ^ (x >> 31)
}

/// Random ids so every SST spans the whole key range.
fn rid(n: u64) -> NodeId {
    let mut bytes = [0u8; 16];
    bytes[..8].copy_from_slice(&splitmix(n).to_be_bytes());
    bytes[8..].copy_from_slice(&splitmix(n ^ 0x5151).to_be_bytes());
    NodeId::from_uuid(uuid::Uuid::from_bytes(bytes))
}

fn node(k: String) -> NodeWriteRecord {
    let mut properties = BTreeMap::new();
    properties.insert("k".into(), CoreValue::Str(k));
    // Filler standing in for a document body: a delete must not read it.
    properties.insert(
        "body".into(),
        CoreValue::Str(format!("{:064x}", 0u8).repeat(8)),
    );
    NodeWriteRecord {
        properties,
        schema_version: 1,
        ..Default::default()
    }
}

fn edge(note: &str) -> EdgeWriteRecord {
    let mut properties = BTreeMap::new();
    properties.insert("note".into(), CoreValue::Str(note.into()));
    EdgeWriteRecord {
        properties,
        schema_version: 1,
    }
}

const HUBS: u64 = 10;

/// `n` Doc nodes; each has `R1` out to a Hub, `R2` in from its own Item,
/// `R3` out to the next Doc (edges inside the deleted set), and Items have
/// unrelated `U` edges to Hubs that must survive. Written in two flushes, so
/// every edge type has two overlapping L0 SSTs per direction.
async fn fixture(store: Arc<dyn ObjectStore>, paths: NamespacePaths, n: u64) {
    let mut writer = WriterSession::open(store, paths).await.unwrap();
    let doc = |i: u64| rid(1_000_000 + i);
    let item = |i: u64| rid(2_000_000 + i);
    let hub = |h: u64| rid(3_000_000 + h);
    for h in 0..HUBS {
        writer
            .upsert_node("Hub", hub(h), &node(format!("h{h}")))
            .unwrap();
    }
    for half in 0..2u64 {
        for i in (half..n).step_by(2) {
            writer
                .upsert_node("Doc", doc(i), &node(format!("d{i}")))
                .unwrap();
            writer
                .upsert_node("Item", item(i), &node(format!("i{i}")))
                .unwrap();
            writer
                .upsert_edge("R1", doc(i), hub(i % HUBS), &edge("r1"))
                .unwrap();
            writer
                .upsert_edge("R2", item(i), doc(i), &edge("r2"))
                .unwrap();
            writer
                .upsert_edge("R3", doc(i), doc((i + 1) % n), &edge("r3"))
                .unwrap();
            writer
                .upsert_edge("U", item(i), hub(i % HUBS), &edge("u"))
                .unwrap();
        }
        writer.commit_batch().await.unwrap();
        let schema = writer.snapshot().manifest().manifest.schema.clone();
        writer.flush(schema).await.unwrap();
    }
}

async fn edge_count(writer: &WriterSession, edge_type: &str) -> usize {
    writer
        .snapshot()
        .scan_edge_type(edge_type)
        .await
        .unwrap()
        .len()
}

/// GETs issued by `MATCH (d:Doc) DETACH DELETE d` on a reopened writer over
/// the flushed fixture, plus its outcome.
async fn detach_delete_reads(name: &str, n: u64) -> (u64, namidb_query::WriteOutcome) {
    let counting = Arc::new(CountingStore {
        inner: Arc::new(InMemory::new()),
        gets: AtomicU64::new(0),
    });
    let store: Arc<dyn ObjectStore> = counting.clone();
    let paths = NamespacePaths::new("tenants", NamespaceId::new(name).unwrap());
    fixture(store.clone(), paths.clone(), n).await;
    let mut writer = WriterSession::open(store, paths).await.unwrap();
    let delete = plan("MATCH (d:Doc) DETACH DELETE d");
    let before = counting.gets.load(Ordering::Relaxed);
    let outcome = execute_write(&delete, &mut writer, &Params::new())
        .await
        .unwrap();
    let gets = counting.gets.load(Ordering::Relaxed) - before;
    assert_eq!(outcome.nodes_deleted, n, "{name}");
    // R1 + R2 + R3 per Doc; R3 joins two deleted Docs but counts once.
    assert_eq!(outcome.edges_deleted, 3 * n, "{name}");
    for edge_type in ["R1", "R2", "R3"] {
        assert_eq!(
            edge_count(&writer, edge_type).await,
            0,
            "{name} {edge_type}"
        );
    }
    assert_eq!(
        edge_count(&writer, "U").await,
        n as usize,
        "{name} U survives"
    );
    let snap = writer.snapshot();
    assert!(snap.scan_label("Doc").await.unwrap().is_empty(), "{name}");
    assert_eq!(snap.scan_label("Item").await.unwrap().len(), n as usize);
    assert_eq!(snap.scan_label("Hub").await.unwrap().len(), HUBS as usize);
    (gets, outcome)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn detach_delete_reads_stay_constant_per_batch() {
    // Counts the reads of a cold reader: none of the bytes it reads may be
    // served from this process's own uploads (3.6 r4-uniq fresh objects).
    namidb_storage::fresh_objects::set_budget_for_tests(Some(0));
    let _guard = serial();

    set_route(true);
    let incident_before = namidb_storage::read::incident_batch_stats();
    let (small, _) = detach_delete_reads("delete-batch-small", 100).await;
    let incident = namidb_storage::read::incident_batch_stats();
    // One discovery call per edge type and direction for the one batch.
    assert_eq!(incident.calls - incident_before.calls, 4 * 2);
    assert_eq!(incident.keys - incident_before.keys, 4 * 2 * 100);
    let (large, _) = detach_delete_reads("delete-batch-large", 400).await;

    set_route(false);
    let (per_row, _) = detach_delete_reads("delete-batch-per-row", 400).await;
    set_route(true);

    eprintln!("GETs: batched n=100 {small}, batched n=400 {large}, per-row n=400 {per_row}");
    // Four times the nodes may not cost four times the reads: the edge
    // discovery is one scan per SST, independent of the batch size.
    assert!(
        large <= small * 2 + 16,
        "batched delete reads grew with the node count: n=100 {small}, n=400 {large}"
    );
    // At most one object-store read per deleted node, all included (the
    // label scan that finds the nodes and the commit).
    assert!(
        large <= 400,
        "batched delete issued {large} GETs for 400 nodes"
    );
    assert!(
        per_row >= large * 10,
        "the per-row route should issue many more reads: per-row {per_row}, batched {large}"
    );
}

/// Final graph state by content (ids differ between runs): the `k` of every
/// live node per label, and every edge per type as `(label:k, label:k)`.
type State = (Vec<BTreeSet<String>>, Vec<BTreeSet<(String, String)>>);

async fn state(writer: &WriterSession) -> State {
    let snap = writer.snapshot();
    let mut nodes = Vec::new();
    let mut names: BTreeMap<NodeId, String> = BTreeMap::new();
    for label in ["A", "B", "C"] {
        let mut keys = BTreeSet::new();
        for n in snap.scan_label(label).await.unwrap() {
            let key = format!("{label}:{:?}", n.properties.get("k"));
            names.insert(n.id, key.clone());
            keys.insert(key);
        }
        nodes.push(keys);
    }
    let mut edges = Vec::new();
    for edge_type in ["R", "S", "T"] {
        let mut set = BTreeSet::new();
        for e in snap.scan_edge_type(edge_type).await.unwrap() {
            let end = |id: NodeId| {
                names
                    .get(&id)
                    .cloned()
                    .unwrap_or_else(|| format!("dangling {id}"))
            };
            set.insert((end(e.src), end(e.dst)));
        }
        edges.push(set);
    }
    (nodes, edges)
}

async fn run(writer: &mut WriterSession, text: &str) -> namidb_query::WriteOutcome {
    execute_write(&plan(text), writer, &Params::new())
        .await
        .unwrap_or_else(|error| panic!("{text}: {error}"))
}

/// Same statements under both routes; the end states must be equal.
async fn differential_scenario(name: &str) -> (State, Vec<(u64, u64)>) {
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let paths = NamespacePaths::new("tenants", NamespaceId::new(name).unwrap());
    let mut writer = WriterSession::open(store, paths).await.unwrap();
    // Flushed part.
    run(
        &mut writer,
        "UNWIND range(0, 29) AS i CREATE (:A {k: i, g: i % 3})",
    )
    .await;
    run(&mut writer, "UNWIND range(0, 9) AS i CREATE (:B {k: i})").await;
    run(
        &mut writer,
        "MATCH (a:A), (b:B) WHERE a.k % 10 = b.k CREATE (a)-[:R]->(b)",
    )
    .await;
    run(
        &mut writer,
        "MATCH (a:A), (x:A) WHERE x.k = (a.k + 3) % 30 CREATE (a)-[:S]->(x)",
    )
    .await;
    let schema = writer.snapshot().manifest().manifest.schema.clone();
    writer.flush(schema).await.unwrap();
    // Committed, unflushed part: T edges from B into A, both directions.
    run(
        &mut writer,
        "MATCH (b:B), (a:A) WHERE a.k = b.k * 3 + b.k % 3 CREATE (b)-[:T]->(a), (a)-[:T]->(b)",
    )
    .await;
    let mut counts = Vec::new();
    // Group 0 of A: edges to B, the S ring inside the group (both ends
    // deleted) and T edges both ways.
    let o = run(&mut writer, "MATCH (a:A) WHERE a.g = 0 DETACH DELETE a").await;
    counts.push((o.nodes_deleted, o.edges_deleted));
    // Staged in the same transaction: create edges then detach-delete.
    let staged = plan(
        "MATCH (a:A {k: 1}), (c:B {k: 9}) \
         CREATE (a)-[:T]->(c), (c)-[:T]->(a), (:C {k: 1})-[:R]->(a)",
    );
    execute_write_staged(&staged, &mut writer, &Params::new())
        .await
        .unwrap();
    let detach = plan("MATCH (a:A) WHERE a.g = 1 DETACH DELETE a");
    let o = execute_write_staged(&detach, &mut writer, &Params::new())
        .await
        .unwrap();
    counts.push((o.nodes_deleted, o.edges_deleted));
    writer.commit_batch().await.unwrap();
    // A bare DELETE of disconnected nodes.
    run(&mut writer, "CREATE (:C {k: 2}), (:C {k: 3})").await;
    let o = run(&mut writer, "MATCH (c:C) WHERE c.k > 1 DELETE c").await;
    counts.push((o.nodes_deleted, o.edges_deleted));
    // Relationship targets only.
    let o = run(&mut writer, "MATCH (:A)-[r:S]->(:A) DELETE r").await;
    counts.push((o.nodes_deleted, o.edges_deleted));
    (state(&writer).await, counts)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn batched_route_matches_per_row_route() {
    let _guard = serial();
    set_route(false);
    let per_row = differential_scenario("delete-diff-per-row").await;
    set_route(true);
    let batched = differential_scenario("delete-diff-batched").await;
    assert_eq!(batched.0, per_row.0, "surviving nodes and edges");
    // Neither route has repeated rows or self-loops here, so the counts
    // agree as well.
    assert_eq!(batched.1, per_row.1, "(nodes, edges) deleted per statement");
    // And the end state is the expected one: only group 2 of A survives,
    // and no edge touches a deleted node.
    let (nodes, edges) = &batched.0;
    assert_eq!(nodes[0].len(), 10, "only group 2 of A survives: {nodes:?}");
    for set in edges {
        for (src, dst) in set {
            assert!(
                !src.starts_with("dangling") && !dst.starts_with("dangling"),
                "edge ({src}, {dst}) touches a deleted node"
            );
        }
    }
    assert!(edges[1].is_empty(), "the S ring was deleted by DELETE r");
    assert!(!edges[2].is_empty(), "T edges of surviving nodes remain");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn batched_delete_keeps_exact_semantics() {
    let _guard = serial();
    set_route(true);
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let paths = NamespacePaths::new("tenants", NamespaceId::new("delete-semantics").unwrap());
    let mut writer = WriterSession::open(store, paths).await.unwrap();
    // A flush with an empty memtable does not install a schema.
    run(&mut writer, "CREATE (:Item {k: 'seed'})").await;
    let schema = SchemaBuilder::new()
        .label(LabelDef {
            name: "Item".into(),
            properties: vec![PropertyDef::new("k", DataType::Utf8, false)
                .unwrap()
                .with_unique(true)],
        })
        .unwrap()
        .build();
    writer.flush(schema).await.unwrap();

    let duplicate = plan("CREATE (:Item {k: 'seed'})");
    assert!(
        execute_write(&duplicate, &mut writer, &Params::new())
            .await
            .is_err(),
        "the unique constraint is in force"
    );

    // A connected node refuses a bare DELETE, and nothing is committed.
    run(
        &mut writer,
        "CREATE (:Item {k: 'a'})-[:R]->(:Item {k: 'b'})",
    )
    .await;
    let bare = plan("MATCH (n:Item {k: 'b'}) DELETE n");
    let error = execute_write(&bare, &mut writer, &Params::new())
        .await
        .unwrap_err();
    assert!(error.to_string().contains("DETACH DELETE"), "{error}");
    assert!(error.to_string().contains("found R"), "{error}");
    assert_eq!(edge_count(&writer, "R").await, 1);
    assert_eq!(writer.snapshot().scan_label("Item").await.unwrap().len(), 3);

    // Deleting the relationship and the node in one statement is allowed,
    // whichever order the targets are written in.
    let o = run(
        &mut writer,
        "MATCH (a:Item {k: 'a'})-[r:R]->(b) DELETE a, r",
    )
    .await;
    assert_eq!((o.nodes_deleted, o.edges_deleted), (1, 1));
    assert_eq!(edge_count(&writer, "R").await, 0);

    // Repeated rows and self-loops count once.
    run(
        &mut writer,
        "CREATE (h:Item {k: 'hub'}), (h)-[:R]->(h), (h)-[:R]->(:Item {k: 'x'}), (h)-[:R]->(:Item {k: 'y'})",
    )
    .await;
    let o = run(
        &mut writer,
        "MATCH (h:Item {k: 'hub'})-[:R]->(t) DETACH DELETE h",
    )
    .await;
    assert_eq!(o.nodes_deleted, 1, "three rows bind the same node");
    assert_eq!(o.edges_deleted, 3, "the self-loop is one relationship");
    assert_eq!(edge_count(&writer, "R").await, 0);

    // A deleted unique key is free again in the same statement...
    let o = run(
        &mut writer,
        "MATCH (n:Item {k: 'x'}) DETACH DELETE n WITH count(*) AS gone CREATE (:Item {k: 'x'})",
    )
    .await;
    assert_eq!((o.nodes_deleted, o.nodes_created), (1, 1));
    // ...and in the next one.
    run(&mut writer, "MATCH (n:Item {k: 'y'}) DETACH DELETE n").await;
    run(&mut writer, "CREATE (:Item {k: 'y'})").await;
    let keys: BTreeSet<String> = writer
        .snapshot()
        .scan_label("Item")
        .await
        .unwrap()
        .into_iter()
        .map(|n| match n.properties.get("k") {
            Some(CoreValue::Str(k)) => k.clone(),
            other => panic!("k was {other:?}"),
        })
        .collect();
    assert_eq!(
        keys,
        ["b", "seed", "x", "y"]
            .into_iter()
            .map(String::from)
            .collect()
    );
    // And a duplicate is still refused.
    let duplicate = plan("CREATE (:Item {k: 'y'})");
    assert!(execute_write(&duplicate, &mut writer, &Params::new())
        .await
        .is_err());

    // DELETE NULL is a no-op; a non-entity target is an error.
    let o = run(&mut writer, "OPTIONAL MATCH (n:Item {k: 'none'}) DELETE n").await;
    assert_eq!(o.nodes_deleted, 0);
    if let Ok(parsed) = parse("WITH 1 AS v DELETE v") {
        if let Ok(lowered) = lower(&parsed) {
            let error = execute_write(&lowered, &mut writer, &Params::new())
                .await
                .unwrap_err();
            assert!(error.to_string().contains("DELETE target"), "{error}");
        }
    }

    // Returning the deleted node still returns its properties.
    run(&mut writer, "CREATE (:Item {k: 'ret', note: 'kept'})").await;
    let o = run(
        &mut writer,
        "MATCH (n:Item {k: 'ret'}) DETACH DELETE n RETURN n.note AS note",
    )
    .await;
    assert_eq!(
        o.rows[0].get("note"),
        Some(&RuntimeValue::String("kept".into()))
    );
}
