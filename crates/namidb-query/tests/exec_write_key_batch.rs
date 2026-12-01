//! 3.6 gate r3 (FIELD2-2, F5): a write statement's correlated lookups by
//! non-String keys (`UNWIND $rows AS row MATCH (a:A {k: row.s}), (b:B {k:
//! row.d}) CREATE (a)-[:R]->(b)` over integer keys) are resolved for the
//! whole input in one batch, like String keys, instead of one point read
//! per row.
//!
//! Each statement runs on a freshly opened writer without caches over a
//! counting store that delays every GET by a fixed virtual time on a paused
//! clock: the virtual time a statement takes, divided by that delay, is the
//! number of dependent object-store round trips on its critical path. The
//! rows are compared with the per-row route (`NAMIDB_WRITE_KEY_BATCH=0`).
//!
//! The tests run one at a time ([`serial`]): the object-store read limit
//! and the build gate are process-wide.

#![allow(clippy::await_holding_lock)]

use std::collections::BTreeMap;
use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Duration;

use futures::stream::BoxStream;
use namidb_core::id::{NamespaceId, NodeId};
use namidb_core::schema::{DataType, LabelDef, PropertyDef, SchemaBuilder};
use namidb_core::value::Value as CoreValue;
use namidb_query::cost::StatsCatalog;
use namidb_query::exec::concurrent::{run_in_fork, ConcurrentRun};
use namidb_query::exec::write_key_batch::set_enabled_for_tests;
use namidb_query::{
    execute_write_staged, lower, optimize, parse, LogicalPlan, Params, RuntimeValue,
};
use namidb_storage::{NamespacePaths, NodeWriteRecord, SessionCaches, WriterSession};
use object_store::memory::InMemory;
use object_store::path::Path;
use object_store::{
    CopyOptions, GetOptions, GetResult, ListResult, MultipartUpload, ObjectMeta, ObjectStore,
    PutMultipartOptions, PutOptions, PutPayload, PutResult,
};

static SERIAL: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn serial() -> std::sync::MutexGuard<'static, ()> {
    SERIAL
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// Counts GETs; every GET waits `delay_ms` of (paused, virtual) time.
#[derive(Debug)]
struct CountingStore {
    inner: Arc<dyn ObjectStore>,
    delay_ms: AtomicU64,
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
        self.gets.fetch_add(1, Ordering::SeqCst);
        let delay = self.delay_ms.load(Ordering::Relaxed);
        if delay > 0 {
            tokio::time::sleep(Duration::from_millis(delay)).await;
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

/// Nodes per label.
const NODES: i64 = 400;
/// Virtual delay of every GET.
const DELAY_MS: u64 = 10;

struct Fixture {
    counting: Arc<CountingStore>,
    store: Arc<dyn ObjectStore>,
    paths: NamespacePaths,
}

fn node(props: Vec<(&str, CoreValue)>) -> NodeWriteRecord {
    NodeWriteRecord {
        properties: props
            .into_iter()
            .map(|(k, v)| (k.to_string(), v))
            .collect::<BTreeMap<_, _>>(),
        schema_version: 1,
        ..Default::default()
    }
}

/// `A` and `B` with a unique Int64 `k`, `S` with a unique String `name`,
/// `P` with a NON-unique indexed Int64 `id` (every id below 40 twice), one
/// flush. `A` also holds the float key 1000.5.
async fn fixture(name: &str) -> Fixture {
    // Raw reads, not the pages the shared range cache rounds to.
    std::env::set_var("NAMIDB_RAM_PAGE_CACHE_MAX_BYTES", "0");
    let counting = Arc::new(CountingStore {
        inner: Arc::new(InMemory::new()),
        delay_ms: AtomicU64::new(0),
        gets: AtomicU64::new(0),
    });
    let store: Arc<dyn ObjectStore> = counting.clone();
    let paths = NamespacePaths::new("tenants", NamespaceId::new(name).unwrap());
    let mut w =
        WriterSession::open_with_caches(store.clone(), paths.clone(), SessionCaches::none())
            .await
            .unwrap();
    let unique_int = |label: &str| LabelDef {
        name: label.into(),
        properties: vec![PropertyDef::new("k", DataType::Int64, true)
            .unwrap()
            .with_unique(true)],
    };
    let schema = SchemaBuilder::new()
        .label(unique_int("A"))
        .unwrap()
        .label(unique_int("B"))
        .unwrap()
        .label(LabelDef {
            name: "S".into(),
            properties: vec![PropertyDef::new("name", DataType::Utf8, true)
                .unwrap()
                .with_unique(true)],
        })
        .unwrap()
        .label(LabelDef {
            name: "P".into(),
            properties: vec![PropertyDef::new("id", DataType::Int64, true)
                .unwrap()
                .with_indexed(true)],
        })
        .unwrap()
        .build();
    for i in 0..NODES {
        w.upsert_node("A", NodeId::new(), &node(vec![("k", CoreValue::I64(i))]))
            .unwrap();
        w.upsert_node(
            "B",
            NodeId::new(),
            &node(vec![("k", CoreValue::I64(i * 2))]),
        )
        .unwrap();
        w.upsert_node(
            "S",
            NodeId::new(),
            &node(vec![("name", CoreValue::Str(format!("s{i}")))]),
        )
        .unwrap();
        let copies = if i < 40 { 2 } else { 1 };
        for c in 0..copies {
            w.upsert_node(
                "P",
                NodeId::new(),
                &node(vec![
                    ("id", CoreValue::I64(i)),
                    ("tag", CoreValue::Str(format!("p{i}-{c}"))),
                ]),
            )
            .unwrap();
        }
    }
    w.upsert_node(
        "A",
        NodeId::new(),
        &node(vec![("k", CoreValue::F64(1000.5))]),
    )
    .unwrap();
    w.commit_batch().await.unwrap();
    w.flush(schema).await.unwrap();
    drop(w);
    Fixture {
        counting,
        store,
        paths,
    }
}

#[derive(Debug, Clone, Copy)]
struct Work {
    gets: u64,
    rounds: u64,
}

async fn cold_writer(f: &Fixture) -> WriterSession {
    WriterSession::open_with_caches(f.store.clone(), f.paths.clone(), SessionCaches::none())
        .await
        .unwrap()
}

fn plan(writer: &WriterSession, text: &str) -> LogicalPlan {
    let snapshot = writer.snapshot();
    let catalog = StatsCatalog::from_manifest(&snapshot.manifest().manifest);
    drop(snapshot);
    optimize(lower(&parse(text).unwrap()).unwrap(), &catalog)
}

fn sorted_rows(rows: &[namidb_query::exec::row::Row]) -> Vec<String> {
    let mut out: Vec<String> = rows
        .iter()
        .map(|row| format!("{:?}", row.bindings))
        .collect();
    out.sort();
    out
}

/// Run `setup` (unmeasured, left staged) then `query` (also staged) on a
/// cold writer with the batch `on` or off, then discard the batch so the
/// fixture store is unchanged; return the sorted rows and the measured work.
async fn run(
    f: &Fixture,
    setup: &[&str],
    query: &str,
    params: &Params,
    on: bool,
) -> (Vec<String>, Work) {
    let mut writer = cold_writer(f).await;
    set_enabled_for_tests(Some(on));
    for text in setup {
        let p = plan(&writer, text);
        execute_write_staged(&p, &mut writer, &Params::new())
            .await
            .unwrap_or_else(|e| panic!("{text} (batch {on}): {e}"));
    }
    let p = plan(&writer, query);
    f.counting.delay_ms.store(DELAY_MS, Ordering::SeqCst);
    let gets = f.counting.gets.load(Ordering::SeqCst);
    let started = tokio::time::Instant::now();
    let outcome = execute_write_staged(&p, &mut writer, params).await;
    let work = Work {
        gets: f.counting.gets.load(Ordering::SeqCst) - gets,
        rounds: started.elapsed().as_millis() as u64 / DELAY_MS,
    };
    f.counting.delay_ms.store(0, Ordering::SeqCst);
    set_enabled_for_tests(None);
    let outcome = outcome.unwrap_or_else(|e| panic!("{query}: {e}"));
    writer.discard_batch();
    (sorted_rows(&outcome.rows), work)
}

fn pair_rows(n: i64, salt: i64) -> Params {
    // Integer keys, integral and fractional floats, misses, a String that
    // must not match an integer, a null.
    let mut rows: Vec<RuntimeValue> = (0..n)
        .map(|i| {
            let s = (i * 7 + salt) % (NODES + 20);
            let d = (i * 13 + salt) % (2 * NODES);
            RuntimeValue::Map(BTreeMap::from([
                ("s".to_string(), RuntimeValue::Integer(s)),
                ("d".to_string(), RuntimeValue::Integer(d)),
            ]))
        })
        .collect();
    let extra = [
        (RuntimeValue::Float(7.0), RuntimeValue::Float(14.0)),
        (RuntimeValue::Float(1000.5), RuntimeValue::Integer(2)),
        (RuntimeValue::Float(7.5), RuntimeValue::Integer(2)),
        (RuntimeValue::String("7".into()), RuntimeValue::Integer(2)),
        (RuntimeValue::Null, RuntimeValue::Integer(2)),
        (RuntimeValue::Integer(3), RuntimeValue::Float(4.0)),
    ];
    for (s, d) in extra {
        rows.push(RuntimeValue::Map(BTreeMap::from([
            ("s".to_string(), s),
            ("d".to_string(), d),
        ])));
    }
    let mut p = Params::new();
    p.insert("rows".into(), RuntimeValue::List(rows));
    p
}

const PAIRS: &str = "UNWIND $rows AS row MATCH (a:A {k: row.s}), (b:B {k: row.d}) \
                     CREATE (a)-[:R]->(b) RETURN a.k AS s, b.k AS d";

/// FIELD2-2: the integer-keyed relationship load costs a bounded number of
/// round trips whatever its row count, with the per-row route's rows.
#[tokio::test(start_paused = true)]
async fn integer_keyed_relationship_load_is_one_batch() {
    // Counts the reads of a cold reader: none of the bytes it reads may be
    // served from this process's own uploads (3.6 r4-uniq fresh objects).
    namidb_storage::fresh_objects::set_budget_for_tests(Some(0));
    let _serial = serial();
    let f = fixture("wkb-pairs").await;
    let small = pair_rows(20, 1);
    let large = pair_rows(300, 1);
    let (old_rows, old_work) = run(&f, &[], PAIRS, &large, false).await;
    let (new_rows, new_work) = run(&f, &[], PAIRS, &large, true).await;
    let (_, small_work) = run(&f, &[], PAIRS, &small, true).await;
    eprintln!("per-row {old_work:?}\nbatched {new_work:?}\nsmall   {small_work:?}");
    assert!(old_rows.len() > 100, "{}", old_rows.len());
    assert_eq!(old_rows, new_rows);
    // One sidecar probe pass and one batched node read per label: the
    // critical path does not grow with the rows (the per-row route paid a
    // dependent chain of reads per row).
    assert!(
        new_work.rounds <= small_work.rounds + 8,
        "round trips grew with the rows: {new_work:?} vs {small_work:?}"
    );
    assert!(
        new_work.rounds * 10 < old_work.rounds,
        "{new_work:?} vs {old_work:?}"
    );
    assert!(
        new_work.gets * 4 < old_work.gets,
        "{new_work:?} vs {old_work:?}"
    );

    // The String form of the same load, for scale: the integer form must
    // not be more than a few round trips behind it.
    let strings: Vec<RuntimeValue> = (0..300)
        .map(|i| {
            RuntimeValue::Map(BTreeMap::from([
                (
                    "s".to_string(),
                    RuntimeValue::String(format!("s{}", (i * 7) % 420)),
                ),
                ("d".to_string(), RuntimeValue::Integer((i * 13) % 800)),
            ]))
        })
        .collect();
    let mut p = Params::new();
    p.insert("rows".into(), RuntimeValue::List(strings));
    let (_, string_work) = run(
        &f,
        &[],
        "UNWIND $rows AS row MATCH (a:S {name: row.s}), (b:B {k: row.d}) \
         CREATE (a)-[:R]->(b) RETURN a.name AS s, b.k AS d",
        &p,
        true,
    )
    .await;
    eprintln!("string  {string_work:?}");
    assert!(
        new_work.rounds <= string_work.rounds * 2 + 8,
        "{new_work:?} vs {string_work:?}"
    );
}

/// FIELD2-2 (RYOW): with node mutations already staged, the writer's unique
/// index is seeded for the whole batch; created, re-keyed and deleted keys
/// are seen exactly as the per-row route sees them.
#[tokio::test(start_paused = true)]
async fn staged_writes_are_seen_by_the_batched_lookup() {
    // Counts the reads of a cold reader: none of the bytes it reads may be
    // served from this process's own uploads (3.6 r4-uniq fresh objects).
    namidb_storage::fresh_objects::set_budget_for_tests(Some(0));
    let _serial = serial();
    let f = fixture("wkb-ryow").await;
    let setup = [
        "UNWIND range(5000, 5009) AS i CREATE (:A {k: i})",
        "MATCH (a:A {k: 3}) SET a.k = 9000",
        "MATCH (a:A {k: 4}) DETACH DELETE a",
    ];
    let mut keys: Vec<RuntimeValue> = (0..200)
        .map(|i| RuntimeValue::Integer(i * 3 % 450))
        .collect();
    keys.extend(
        [
            RuntimeValue::Integer(5003),
            RuntimeValue::Float(5004.0),
            RuntimeValue::Integer(9000),
            RuntimeValue::Integer(3),
            RuntimeValue::Integer(4),
            RuntimeValue::Float(1000.5),
        ]
        .into_iter(),
    );
    let rows: Vec<RuntimeValue> = keys
        .into_iter()
        .enumerate()
        .map(|(i, k)| {
            RuntimeValue::Map(BTreeMap::from([
                ("k".to_string(), k),
                ("v".to_string(), RuntimeValue::Integer(i as i64)),
            ]))
        })
        .collect();
    let mut p = Params::new();
    p.insert("rows".into(), RuntimeValue::List(rows));
    let query = "UNWIND $rows AS row MATCH (a:A {k: row.k}) SET a.v = row.v \
                 RETURN row.k AS asked, a.k AS k, a.v AS v";
    let (old_rows, old_work) = run(&f, &setup, query, &p, false).await;
    let (new_rows, new_work) = run(&f, &setup, query, &p, true).await;
    eprintln!("per-row {old_work:?}\nbatched {new_work:?}");
    assert_eq!(old_rows, new_rows);
    for wanted in [
        "Integer(5003)",
        "Float(5004.0)",
        "Integer(9000)",
        "Float(1000.5)",
    ] {
        assert!(
            new_rows
                .iter()
                .any(|row| row.contains(&format!("\"asked\": {wanted}"))),
            "{wanted} must bind: {new_rows:?}"
        );
    }
    for gone in ["Integer(3)", "Integer(4)"] {
        assert!(
            !new_rows
                .iter()
                .any(|row| row.contains(&format!("\"asked\": {gone},"))),
            "{gone} must not bind"
        );
    }
    assert!(
        new_work.rounds * 4 < old_work.rounds,
        "{new_work:?} vs {old_work:?}"
    );
}

/// F5: a NON-unique indexed integer lookup inside a write (bulk relationship
/// load) is one batch too, with the per-row route's rows (duplicates
/// included).
#[tokio::test(start_paused = true)]
async fn non_unique_integer_lookup_in_a_write_is_one_batch() {
    // Counts the reads of a cold reader: none of the bytes it reads may be
    // served from this process's own uploads (3.6 r4-uniq fresh objects).
    namidb_storage::fresh_objects::set_budget_for_tests(Some(0));
    let _serial = serial();
    let f = fixture("wkb-multi").await;
    let rows: Vec<RuntimeValue> = (0..200)
        .map(|i| {
            RuntimeValue::Map(BTreeMap::from([
                ("a".to_string(), RuntimeValue::Integer((i * 11) % 430)),
                ("b".to_string(), RuntimeValue::Integer((i * 3) % 60)),
            ]))
        })
        .collect();
    let mut p = Params::new();
    p.insert("rows".into(), RuntimeValue::List(rows));
    let query = "UNWIND $rows AS r MATCH (a:P {id: r.a}), (b:P {id: r.b}) \
                 CREATE (a)-[:K]->(b) RETURN a.tag AS a, b.tag AS b";
    let (old_rows, old_work) = run(&f, &[], query, &p, false).await;
    let (new_rows, new_work) = run(&f, &[], query, &p, true).await;
    eprintln!("per-row {old_work:?}\nbatched {new_work:?}");
    assert!(old_rows.len() > 200, "{}", old_rows.len());
    assert_eq!(old_rows, new_rows);
    assert!(
        new_work.rounds * 10 < old_work.rounds,
        "{new_work:?} vs {old_work:?}"
    );
}

/// FIELD2-2: in a concurrent-write fork the integer-keyed load runs
/// optimistically (the per-row route gave the fork up: a unique probe it
/// could not answer needed a population scan).
#[tokio::test(start_paused = true)]
async fn integer_keyed_load_runs_on_a_fork() {
    let _serial = serial();
    let f = fixture("wkb-fork").await;
    let writer = cold_writer(&f).await;
    let p = plan(&writer, PAIRS);
    let params = pair_rows(300, 5);
    set_enabled_for_tests(Some(true));
    let fork = writer.fork_for_concurrent_write().unwrap();
    let run = run_in_fork(&p, fork, &params, None).await;
    set_enabled_for_tests(None);
    match run {
        ConcurrentRun::Ready { outcome, .. } => assert!(outcome.edges_created > 100),
        ConcurrentRun::Fallback { reason } => panic!("fell back to the writer: {reason}"),
        ConcurrentRun::Failed { error, .. } => panic!("failed: {error}"),
    }
    assert!(!writer.concurrent_log().needs_scan(&["A", "B"]));
}

/// stress-r2-2: an integer unique key whose property name another label
/// declares as a String unique key is answered from the shared equality
/// sidecar (which now also harvests the numbers), so a point MERGE runs on a
/// fork; the ordered String route over the other label is unchanged.
#[tokio::test]
async fn shared_name_integer_unique_key_runs_on_a_fork() {
    let _serial = serial();
    let paths = NamespacePaths::new("tenants", NamespaceId::new("wkb-shared").unwrap());
    let mut w = WriterSession::open(Arc::new(InMemory::new()), paths)
        .await
        .unwrap();
    let schema = SchemaBuilder::new()
        .label(LabelDef {
            name: "I".into(),
            properties: vec![PropertyDef::new("k", DataType::Int64, true)
                .unwrap()
                .with_unique(true)],
        })
        .unwrap()
        .label(LabelDef {
            name: "S".into(),
            properties: vec![PropertyDef::new("k", DataType::Utf8, true)
                .unwrap()
                .with_unique(true)],
        })
        .unwrap()
        .build();
    for i in 0..50i64 {
        w.upsert_node(
            "I",
            NodeId::new(),
            &node(vec![
                ("k", CoreValue::I64(1000 + i)),
                ("c", CoreValue::I64(0)),
            ]),
        )
        .unwrap();
        w.upsert_node(
            "S",
            NodeId::new(),
            &node(vec![("k", CoreValue::Str(format!("s{i:02}")))]),
        )
        .unwrap();
    }
    w.commit_batch().await.unwrap();
    w.flush(schema).await.unwrap();
    let descriptor = w
        .snapshot()
        .manifest()
        .manifest
        .ssts
        .iter()
        .flat_map(|sst| sst.equality_property_indices.clone())
        .find(|d| d.property == "k")
        .expect("k has an equality sidecar");
    assert!(descriptor.numeric_complete, "{descriptor:?}");

    let merge = plan(
        &w,
        "MERGE (n:I {k: $k}) ON CREATE SET n.c = 1 ON MATCH SET n.c = n.c + 1 RETURN n.c AS c",
    );
    let mut p = Params::new();
    p.insert("k".into(), RuntimeValue::Integer(1001));
    let fork = w.fork_for_concurrent_write().unwrap();
    match run_in_fork(&merge, fork, &p, None).await {
        ConcurrentRun::Ready { outcome, .. } => {
            assert_eq!(outcome.rows.len(), 1);
            assert_eq!(outcome.rows[0].get("c"), Some(&RuntimeValue::Integer(1)));
        }
        ConcurrentRun::Fallback { reason } => panic!("fell back to the writer: {reason}"),
        ConcurrentRun::Failed { error, .. } => panic!("failed: {error}"),
    }
    assert!(!w.concurrent_log().needs_scan(&["I"]));

    // The ordered String route over :S still returns exactly the strings.
    let snapshot = w.snapshot();
    let catalog = StatsCatalog::from_manifest(&snapshot.manifest().manifest);
    let q = optimize(
        lower(&parse("MATCH (s:S) RETURN s.k AS k ORDER BY s.k LIMIT 5").unwrap()).unwrap(),
        &catalog,
    );
    let rows = namidb_query::execute(&q, &snapshot, &Params::new())
        .await
        .unwrap();
    let got: Vec<String> = rows.iter().map(|r| format!("{:?}", r.get("k"))).collect();
    let want: Vec<String> = (0..5)
        .map(|i| format!("{:?}", Some(&RuntimeValue::String(format!("s{i:02}")))))
        .collect();
    assert_eq!(got, want);
    // And an equality on :I by an integral float finds the integer key.
    let q = optimize(
        lower(&parse("MATCH (n:I) WHERE n.k = 1007.0 RETURN n.k AS k").unwrap()).unwrap(),
        &catalog,
    );
    let rows = namidb_query::execute(&q, &snapshot, &Params::new())
        .await
        .unwrap();
    assert_eq!(rows.len(), 1);
}
