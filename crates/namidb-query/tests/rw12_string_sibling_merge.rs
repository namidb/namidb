//! rW12-3 (review of 3.8 W2): the sibling-lookup merge also covers String
//! keys. `UNWIND $rows AS row MATCH (a:L {k: row.s}) MATCH (b:L {k: row.d})`
//! resolves both endpoint key lists in one batched lookup when `k` is a
//! String (UUID strings are a common relationship key), not only for
//! integers. Every configuration returns the rows of the per-row route; the
//! store delays every GET by a fixed virtual time on a paused clock, so
//! virtual time / delay = dependent round trips.

#![allow(clippy::await_holding_lock)]

use std::collections::BTreeMap;
use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Duration;

use futures::stream::BoxStream;
use namidb_core::id::{NamespaceId, NodeId};
use namidb_core::schema::{DataType, LabelDef, PropertyDef, Schema, SchemaBuilder};
use namidb_core::value::Value as CoreValue;
use namidb_query::cost::StatsCatalog;
use namidb_query::exec::write_key_batch::{set_enabled_for_tests, set_single_hydration_for_tests};
use namidb_query::exec::writer::set_sibling_lookup_merge_for_tests;
use namidb_query::{
    execute_write_staged, lower, optimize, parse, LogicalPlan, Params, RuntimeValue,
};
use namidb_storage::{
    set_equality_label_prefilter_for_tests, NamespacePaths, NodeWriteRecord, SessionCaches,
    WriterSession,
};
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

/// Nodes of each label sharing the key range `0..NODES`.
const NODES: i64 = 300;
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

/// `Person` and `Event`: unique String `name`; `Tag` and `Place`: indexed
/// String `name`.
fn schema() -> Schema {
    let keyed = |label: &str, unique: bool| {
        let property = PropertyDef::new("name", DataType::Utf8, true).unwrap();
        LabelDef {
            name: label.into(),
            properties: vec![if unique {
                property.with_unique(true)
            } else {
                property.with_indexed(true)
            }],
        }
    };
    SchemaBuilder::new()
        .label(keyed("Person", true))
        .unwrap()
        .label(keyed("Event", true))
        .unwrap()
        .label(keyed("Tag", false))
        .unwrap()
        .label(keyed("Place", false))
        .unwrap()
        .build()
}

async fn cypher(writer: &mut WriterSession, text: &str) {
    let p = plan(writer, text);
    execute_write_staged(&p, writer, &Params::new())
        .await
        .unwrap_or_else(|e| panic!("{text}: {e}"));
    writer.commit_batch().await.unwrap();
}

/// Person / Event (unique) and Tag / Place (indexed, every Tag name below
/// 40 twice) over the same String keys, then a second SST and memtable
/// changes: a label added, one removed, a node deleted, a node re-keyed.
async fn fixture(name: &str) -> Fixture {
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
    for i in 0..NODES {
        let key = || CoreValue::Str(format!("n{i}"));
        w.upsert_node("Person", NodeId::new(), &node(vec![("name", key())]))
            .unwrap();
        if i % 3 == 0 {
            w.upsert_node("Event", NodeId::new(), &node(vec![("name", key())]))
                .unwrap();
        }
        for _ in 0..if i < 40 { 2 } else { 1 } {
            w.upsert_node("Tag", NodeId::new(), &node(vec![("name", key())]))
                .unwrap();
        }
        if i % 4 == 0 {
            w.upsert_node("Place", NodeId::new(), &node(vec![("name", key())]))
                .unwrap();
        }
    }
    w.commit_batch().await.unwrap();
    w.flush(schema()).await.unwrap();
    for text in [
        "MATCH (p:Person {name: 'n201'}) DETACH DELETE p",
        "MATCH (e:Event {name: 'n201'}) SET e:Person",
        "MATCH (p:Person {name: 'n7'}) REMOVE p:Person",
        "MATCH (p:Person {name: 'n8'}) DETACH DELETE p",
        "MATCH (p:Person {name: 'n10'}) SET p.name = 'n10x'",
        "MATCH (t:Tag {name: 'n12'}) REMOVE t:Tag",
        "MATCH (e:Place {name: 'n16'}) SET e:Tag",
    ] {
        cypher(&mut w, text).await;
    }
    w.flush(schema()).await.unwrap();
    for text in [
        "MATCH (p:Person {name: 'n11'}) SET p.name = 'n11y'",
        "MATCH (e:Place {name: 'n20'}) SET e:Tag",
        "CREATE (:Person {name: 'fresh'})",
    ] {
        cypher(&mut w, text).await;
    }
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

/// Run `query` on a cold writer (after `staged`, a statement left staged
/// and uncommitted, when given) with the sibling merge on or off and the
/// non-String key batch on or off; the sorted rows and the work.
async fn run(
    f: &Fixture,
    staged: Option<&str>,
    query: &str,
    params: &Params,
    key_batch: bool,
    merge: bool,
) -> (Vec<String>, Work) {
    let mut writer =
        WriterSession::open_with_caches(f.store.clone(), f.paths.clone(), SessionCaches::none())
            .await
            .unwrap();
    if let Some(text) = staged {
        let p = plan(&writer, text);
        execute_write_staged(&p, &mut writer, &Params::new())
            .await
            .unwrap_or_else(|e| panic!("{text}: {e}"));
        assert!(writer.has_staged_node_mutations());
    }
    set_enabled_for_tests(Some(key_batch));
    set_equality_label_prefilter_for_tests(Some(true));
    set_sibling_lookup_merge_for_tests(Some(merge));
    set_single_hydration_for_tests(Some(true));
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
    set_equality_label_prefilter_for_tests(None);
    set_sibling_lookup_merge_for_tests(None);
    set_single_hydration_for_tests(None);
    let outcome = outcome.unwrap_or_else(|e| panic!("{query}: {e}"));
    writer.discard_batch();
    (sorted_rows(&outcome.rows), work)
}

/// String keys over the whole range, the changed keys, misses, duplicates,
/// a null and an integer.
fn pair_rows(n: i64) -> Params {
    let key = |x: i64| RuntimeValue::String(format!("n{x}"));
    let mut rows: Vec<RuntimeValue> = (0..n)
        .map(|i| {
            let s = (i * 7 + 3) % (NODES + 20);
            let d = (i * 13 + 5) % (NODES + 20);
            RuntimeValue::Map(BTreeMap::from([
                ("s".to_string(), key(s)),
                ("d".to_string(), key(d)),
            ]))
        })
        .collect();
    let s = |v: &str| RuntimeValue::String(v.into());
    let extra = [
        (s("n10x"), s("n11y")),
        (s("n10"), s("n11")),
        (s("fresh"), s("n201")),
        (s("n7"), s("n8")),
        (s("n12"), s("n16")),
        (s("n20"), s("n20")),
        (RuntimeValue::Null, s("n2")),
        (RuntimeValue::Integer(5), s("n2")),
        (s("n2"), s("n2")),
    ];
    for (a, b) in extra {
        rows.push(RuntimeValue::Map(BTreeMap::from([
            ("s".to_string(), a),
            ("d".to_string(), b),
        ])));
    }
    let mut p = Params::new();
    p.insert("rows".into(), RuntimeValue::List(rows));
    p
}

fn pairs(label: &str) -> String {
    format!(
        "UNWIND $rows AS row MATCH (a:{label} {{name: row.s}}) MATCH (b:{label} {{name: row.d}}) \
         CREATE (a)-[:R]->(b) RETURN a.name AS s, b.name AS d, id(a) AS ia, id(b) AS ib"
    )
}

/// rW12-3: with the sibling merge on, both endpoint MATCHes of a unique
/// String key resolve in one batched lookup: the same rows as with it off
/// (and as the per-row route), with fewer reads and dependent round trips.
#[tokio::test(start_paused = true)]
async fn unique_string_endpoints_share_one_lookup() {
    namidb_storage::fresh_objects::set_budget_for_tests(Some(0));
    let _serial = serial();
    let f = fixture("rw12-3-unique").await;
    let params = pair_rows(400);
    let query = pairs("Person");
    let (truth, per_row) = run(&f, None, &query, &params, false, false).await;
    let (off_rows, off) = run(&f, None, &query, &params, true, false).await;
    let (on_rows, on) = run(&f, None, &query, &params, true, true).await;
    eprintln!("RW12-3 unique per-row {per_row:?} | merge off {off:?} | merge on {on:?}");
    assert!(truth.len() > 300, "{}", truth.len());
    assert_eq!(truth, off_rows);
    assert_eq!(truth, on_rows);
    assert!(on.gets < off.gets, "{on:?} vs {off:?}");
    assert!(on.rounds < off.rounds, "{on:?} vs {off:?}");
}

/// rW12-3: the same for an indexed (non-unique) String key.
#[tokio::test(start_paused = true)]
async fn indexed_string_endpoints_share_one_lookup() {
    namidb_storage::fresh_objects::set_budget_for_tests(Some(0));
    let _serial = serial();
    let f = fixture("rw12-3-indexed").await;
    let params = pair_rows(300);
    let query = pairs("Tag");
    let (truth, per_row) = run(&f, None, &query, &params, false, false).await;
    let (off_rows, off) = run(&f, None, &query, &params, true, false).await;
    let (on_rows, on) = run(&f, None, &query, &params, true, true).await;
    eprintln!("RW12-3 indexed per-row {per_row:?} | merge off {off:?} | merge on {on:?}");
    assert!(truth.len() > 300, "{}", truth.len());
    assert_eq!(truth, off_rows);
    assert_eq!(truth, on_rows);
    assert!(on.gets < off.gets, "{on:?} vs {off:?}");
    assert!(on.rounds < off.rounds, "{on:?} vs {off:?}");
}

/// rW12-3: an outer key that reads the inner binding is not in the shared
/// batch and takes the outer operator's own lookup; staged node mutations
/// turn the merge off. Both keep the rows.
#[tokio::test(start_paused = true)]
async fn dependent_and_staged_string_siblings_keep_the_rows() {
    namidb_storage::fresh_objects::set_budget_for_tests(Some(0));
    let _serial = serial();
    let f = fixture("rw12-3-dependent").await;
    let params = pair_rows(120);
    for (label, query) in [
        (
            "Person",
            "UNWIND $rows AS row MATCH (a:Person {name: row.s}) \
             MATCH (b:Person {name: a.name}) CREATE (a)-[:R]->(b) \
             RETURN a.name AS s, b.name AS d, id(a) AS ia, id(b) AS ib",
        ),
        (
            "Tag",
            "UNWIND $rows AS row MATCH (a:Tag {name: row.s}) \
             MATCH (b:Tag {name: a.name}) CREATE (a)-[:R]->(b) \
             RETURN a.name AS s, b.name AS d, id(a) AS ia, id(b) AS ib",
        ),
    ] {
        let (truth, _) = run(&f, None, query, &params, false, false).await;
        let (rows, _) = run(&f, None, query, &params, true, true).await;
        assert!(!truth.is_empty(), "{label}");
        assert_eq!(truth, rows, "{label}");
    }
    // The staged nodes get a fresh id in every run: compare names only.
    let staged = "CREATE (:Person {name: 'n5000'}), (:Tag {name: 'n3'})";
    let params = pair_rows(200);
    for label in ["Person", "Tag"] {
        let query = format!(
            "UNWIND $rows AS row MATCH (a:{label} {{name: row.s}}) \
             MATCH (b:{label} {{name: row.d}}) CREATE (a)-[:R]->(b) \
             RETURN a.name AS s, b.name AS d"
        );
        let (truth, _) = run(&f, Some(staged), &query, &params, false, false).await;
        let (rows, _) = run(&f, Some(staged), &query, &params, true, true).await;
        assert!(truth.len() > 100, "{label} {}", truth.len());
        assert_eq!(truth, rows, "{label}");
    }
}
