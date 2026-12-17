//! 3.8: relationship endpoints. A write statement's correlated lookups
//! `UNWIND $rows AS row MATCH (a:L {k: row.s}) MATCH (b:L {k: row.d})
//! CREATE (a)-[:R]->(b)` used to
//!
//! - confirm every equality candidate by reading its whole record, also the
//!   nodes of OTHER labels that hold the same value (the equality sidecars
//!   are per property across labels): A', the label prefilter, drops those
//!   from the label sidecars first;
//! - confirm 256 candidates per batched read, one batch after the other:
//!   now one batched read;
//! - read the matched nodes a second time to bind them (fix A);
//! - resolve the two MATCHes one after the other: now one batched lookup.
//!
//! Every configuration must return exactly the rows of the per-row route
//! with all of it off. The store delays every GET by a fixed virtual time
//! on a paused clock, so virtual time / delay = dependent round trips.
//!
//! The fixture spreads the cases over two SSTs and the memtable: labels
//! added and removed after a flush, a re-keyed node, a deleted node, an
//! other-label twin re-keyed in the memtable, integral floats, misses.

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

fn schema() -> Schema {
    let keyed = |label: &str, unique: bool| {
        let property = PropertyDef::new("k", DataType::Int64, true).unwrap();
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

/// `Person` and `Event` (unique `k`), `Tag` and `Place` (indexed `k`, every
/// `Tag` key below 40 twice) over the same keys; `Event` and `Place` records
/// are large. Then labels, keys and nodes change in a second SST and in the
/// memtable.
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
    let payload = "x".repeat(2_000);
    for i in 0..NODES + 40 {
        if i < NODES {
            w.upsert_node(
                "Person",
                NodeId::new(),
                &node(vec![("k", CoreValue::I64(i))]),
            )
            .unwrap();
            let copies = if i < 40 { 2 } else { 1 };
            for _ in 0..copies {
                w.upsert_node("Tag", NodeId::new(), &node(vec![("k", CoreValue::I64(i))]))
                    .unwrap();
            }
        }
        w.upsert_node(
            "Event",
            NodeId::new(),
            &node(vec![
                ("k", CoreValue::I64(i)),
                ("payload", CoreValue::Str(payload.clone())),
            ]),
        )
        .unwrap();
        w.upsert_node(
            "Place",
            NodeId::new(),
            &node(vec![
                ("k", CoreValue::I64(i)),
                ("payload", CoreValue::Str(payload.clone())),
            ]),
        )
        .unwrap();
    }
    w.commit_batch().await.unwrap();
    w.flush(schema()).await.unwrap();
    // Second SST: a label added to other-label twins, a label removed, a
    // node deleted, a node re-keyed.
    for text in [
        "MATCH (e:Event) WHERE e.k >= 300 AND e.k < 310 SET e:Person",
        "MATCH (e:Place) WHERE e.k >= 300 AND e.k < 310 SET e:Tag",
        "MATCH (p:Person {k: 7}) REMOVE p:Person",
        "MATCH (p:Person {k: 8}) DETACH DELETE p",
        "MATCH (p:Person {k: 9}) SET p.k = 9999",
        "MATCH (t:Tag {k: 12}) REMOVE t:Tag",
    ] {
        cypher(&mut w, text).await;
    }
    w.flush(schema()).await.unwrap();
    // Memtable only (committed, not flushed).
    for text in [
        "MATCH (e:Event) WHERE e.k >= 310 AND e.k < 320 SET e:Person",
        "MATCH (e:Place) WHERE e.k >= 310 AND e.k < 320 SET e:Tag",
        "MATCH (e:Event {k: 5}) SET e.k = 5005",
        "MATCH (p:Person {k: 11}) SET p.k = 11.0",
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

/// Which parts of the 3.8 endpoint resolution are on.
#[derive(Debug, Clone, Copy)]
struct Config {
    key_batch: bool,
    prefilter: bool,
    merge: bool,
    single: bool,
}

const PER_ROW: Config = Config {
    key_batch: false,
    prefilter: false,
    merge: false,
    single: false,
};
const BATCHED_37: Config = Config {
    key_batch: true,
    prefilter: false,
    merge: false,
    single: false,
};
const W2: Config = Config {
    key_batch: true,
    prefilter: true,
    merge: true,
    single: true,
};

/// Run `query` on a cold writer with `config`, then discard the batch so the
/// fixture store is unchanged; the sorted rows, the work, and how many
/// candidates the label prefilter dropped.
async fn run(
    f: &Fixture,
    query: &str,
    params: &Params,
    config: Config,
) -> (Vec<String>, Work, u64) {
    let mut writer =
        WriterSession::open_with_caches(f.store.clone(), f.paths.clone(), SessionCaches::none())
            .await
            .unwrap();
    set_enabled_for_tests(Some(config.key_batch));
    set_equality_label_prefilter_for_tests(Some(config.prefilter));
    set_sibling_lookup_merge_for_tests(Some(config.merge));
    set_single_hydration_for_tests(Some(config.single));
    let p = plan(&writer, query);
    let filtered = namidb_storage::op_timing::equality_confirmations().label_filtered;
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
    let filtered = namidb_storage::op_timing::equality_confirmations().label_filtered - filtered;
    let outcome = outcome.unwrap_or_else(|e| panic!("{query} ({config:?}): {e}"));
    writer.discard_batch();
    (sorted_rows(&outcome.rows), work, filtered)
}

/// Keys over both labels' ranges, the changed keys, integral floats, a
/// fractional float, a String, a null, misses.
fn pair_rows(n: i64) -> Params {
    let mut rows: Vec<RuntimeValue> = (0..n)
        .map(|i| {
            let s = (i * 7 + 3) % (NODES + 45);
            let d = (i * 13 + 5) % (NODES + 45);
            RuntimeValue::Map(BTreeMap::from([
                ("s".to_string(), RuntimeValue::Integer(s)),
                ("d".to_string(), RuntimeValue::Integer(d)),
            ]))
        })
        .collect();
    let extra = [
        (RuntimeValue::Float(7.0), RuntimeValue::Float(305.0)),
        (RuntimeValue::Integer(9999), RuntimeValue::Integer(5005)),
        (RuntimeValue::Integer(9), RuntimeValue::Integer(5)),
        (RuntimeValue::Integer(11), RuntimeValue::Float(11.0)),
        (RuntimeValue::Integer(8), RuntimeValue::Integer(315)),
        (RuntimeValue::Integer(12), RuntimeValue::Integer(312)),
        (RuntimeValue::Float(7.5), RuntimeValue::Integer(2)),
        (RuntimeValue::String("7".into()), RuntimeValue::Integer(2)),
        (RuntimeValue::Null, RuntimeValue::Integer(2)),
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

fn pairs(label: &str) -> String {
    format!(
        "UNWIND $rows AS row MATCH (a:{label} {{k: row.s}}) MATCH (b:{label} {{k: row.d}}) \
         CREATE (a)-[:R]->(b) RETURN a.k AS s, b.k AS d, id(a) AS ia, id(b) AS ib"
    )
}

/// Unique keys: the same rows in every configuration; the label prefilter
/// drops the `Event` twins; the 3.8 route needs fewer reads and fewer
/// dependent round trips than the 3.7 batch.
#[tokio::test(start_paused = true)]
async fn unique_endpoints_match_the_per_row_route_with_fewer_round_trips() {
    namidb_storage::fresh_objects::set_budget_for_tests(Some(0));
    let _serial = serial();
    let f = fixture("w2-unique").await;
    let params = pair_rows(400);
    let query = pairs("Person");
    let (truth, per_row, _) = run(&f, &query, &params, PER_ROW).await;
    let (old_rows, old, _) = run(&f, &query, &params, BATCHED_37).await;
    let (new_rows, new, filtered) = run(&f, &query, &params, W2).await;
    // The cold run reads no label sidecar (the prefilter uses only
    // resident label ids and asks for the labels in the background); once
    // they are resident, the twins are dropped before any record is read.
    tokio::time::sleep(Duration::from_secs(5)).await;
    let (warm_rows, warm, warm_filtered) = run(&f, &query, &params, W2).await;
    eprintln!(
        "per-row {per_row:?}\n3.7     {old:?}\nw2      {new:?} label_filtered {filtered}\nw2 warm {warm:?} label_filtered {warm_filtered}"
    );
    assert!(truth.len() > 300, "{}", truth.len());
    assert_eq!(truth, old_rows);
    assert_eq!(truth, new_rows);
    assert_eq!(truth, warm_rows);
    // Each of the ~300 looked-up keys below 300 has an `Event` twin.
    assert!(
        warm_filtered >= 250,
        "label prefilter dropped {warm_filtered}"
    );
    assert!(new.gets < old.gets, "{new:?} vs {old:?}");
    assert!(new.rounds < old.rounds, "{new:?} vs {old:?}");
    assert!(warm.rounds <= new.rounds, "{warm:?} vs {new:?}");
    // Each part alone keeps the rows.
    for config in [
        Config {
            prefilter: false,
            ..W2
        },
        Config { merge: false, ..W2 },
        Config {
            single: false,
            ..W2
        },
        Config {
            key_batch: false,
            ..W2
        },
    ] {
        let (rows, work, _) = run(&f, &query, &params, config).await;
        eprintln!("{config:?} {work:?}");
        assert_eq!(truth, rows, "{config:?}");
    }
}

/// Non-unique indexed keys (several nodes per key): the same rows in every
/// configuration.
#[tokio::test(start_paused = true)]
async fn indexed_endpoints_match_the_per_row_route() {
    namidb_storage::fresh_objects::set_budget_for_tests(Some(0));
    let _serial = serial();
    let f = fixture("w2-indexed").await;
    let params = pair_rows(300);
    let query = pairs("Tag");
    let (truth, per_row, _) = run(&f, &query, &params, PER_ROW).await;
    let (old_rows, old, _) = run(&f, &query, &params, BATCHED_37).await;
    let (new_rows, new, filtered) = run(&f, &query, &params, W2).await;
    // Dropped from resident label ids once the background loads
    // landed (see the unique test).
    tokio::time::sleep(Duration::from_secs(5)).await;
    let (warm_rows, warm, warm_filtered) = run(&f, &query, &params, W2).await;
    eprintln!(
        "per-row {per_row:?}\n3.7     {old:?}\nw2      {new:?} label_filtered {filtered}\nw2 warm {warm:?} label_filtered {warm_filtered}"
    );
    assert!(truth.len() > 300, "{}", truth.len());
    assert_eq!(truth, old_rows);
    assert_eq!(truth, new_rows);
    assert_eq!(truth, warm_rows);
    assert!(
        warm_filtered >= 200,
        "label prefilter dropped {warm_filtered}"
    );
    assert!(new.rounds < old.rounds, "{new:?} vs {old:?}");
}

/// A MATCH whose key reads the other endpoint cannot be resolved with it;
/// the merged route still answers what it can and the rest per row.
#[tokio::test(start_paused = true)]
async fn dependent_sibling_key_keeps_the_rows() {
    namidb_storage::fresh_objects::set_budget_for_tests(Some(0));
    let _serial = serial();
    let f = fixture("w2-dependent").await;
    let params = pair_rows(120);
    let query = "UNWIND $rows AS row MATCH (a:Person {k: row.s}) MATCH (b:Person {k: a.k + 1}) \
                 CREATE (a)-[:R]->(b) RETURN a.k AS s, b.k AS d";
    let (truth, _, _) = run(&f, query, &params, PER_ROW).await;
    let (new_rows, _, _) = run(&f, query, &params, W2).await;
    assert!(truth.len() > 50, "{}", truth.len());
    assert_eq!(truth, new_rows);
}
