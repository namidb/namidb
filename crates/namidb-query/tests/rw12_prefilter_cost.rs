//! rW12 (review of 3.8 W2), derived from w2_endpoint_resolution.rs: what
//! the label prefilter and the one-batch confirm cost on a cold store, with
//! and without other-label twins, with the RAM page cache off (default here)
//! or on (`RW12_KEEP_PAGE_CACHE=1`); the numbers are printed as `RW12` lines.
//! 3.8 W2: relationship endpoints. A write statement's correlated lookups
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
    paths: std::sync::Mutex<BTreeMap<String, u64>>,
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
        if self.delay_ms.load(Ordering::Relaxed) > 0 {
            let name = location
                .as_ref()
                .rsplit('/')
                .next()
                .unwrap_or("")
                .to_string();
            let kind = name
                .split_once('.')
                .map(|(_, ext)| ext.to_string())
                .unwrap_or(name);
            *self.paths.lock().unwrap().entry(kind).or_default() += 1;
        }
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
    let keyed = |label: &str| LabelDef {
        name: label.into(),
        properties: vec![
            PropertyDef::new("k", DataType::Int64, true)
                .unwrap()
                .with_unique(true),
            PropertyDef::new("name", DataType::Utf8, true)
                .unwrap()
                .with_unique(true),
        ],
    };
    SchemaBuilder::new()
        .label(keyed("Person"))
        .unwrap()
        .label(keyed("Event"))
        .unwrap()
        .build()
}

/// Person and Event in ONE SST with DISJOINT keys (no other-label twins:
/// Person k in 0..n, Event k in 10_000_000..), the collision-free shape.
async fn fixture(name: &str, n: i64) -> Fixture {
    fixture_shaped(name, n, 10_000_000).await
}

/// Person and Event in ONE SST, Event k = Person k + `event_offset` (0: an
/// other-label twin on every key).
async fn fixture_shaped(name: &str, n: i64, event_offset: i64) -> Fixture {
    if std::env::var_os("RW12_KEEP_PAGE_CACHE").is_none() {
        std::env::set_var("NAMIDB_RAM_PAGE_CACHE_MAX_BYTES", "0");
    }
    let counting = Arc::new(CountingStore {
        inner: Arc::new(InMemory::new()),
        delay_ms: AtomicU64::new(0),
        gets: AtomicU64::new(0),
        paths: Default::default(),
    });
    let store: Arc<dyn ObjectStore> = counting.clone();
    let paths = NamespacePaths::new("tenants", NamespaceId::new(name).unwrap());
    let mut w =
        WriterSession::open_with_caches(store.clone(), paths.clone(), SessionCaches::none())
            .await
            .unwrap();
    for i in 0..n {
        w.upsert_node(
            "Person",
            NodeId::new(),
            &node(vec![
                ("k", CoreValue::I64(i)),
                ("name", CoreValue::Str(format!("p{i}"))),
            ]),
        )
        .unwrap();
        w.upsert_node(
            "Event",
            NodeId::new(),
            &node(vec![
                ("k", CoreValue::I64(event_offset + i)),
                ("name", CoreValue::Str(format!("e{i}"))),
            ]),
        )
        .unwrap();
    }
    w.commit_batch().await.unwrap();
    w.flush(schema()).await.unwrap();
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

async fn run(
    f: &Fixture,
    query: &str,
    params: &Params,
    prefilter: bool,
    merge: bool,
) -> (Vec<String>, Work) {
    let mut writer =
        WriterSession::open_with_caches(f.store.clone(), f.paths.clone(), SessionCaches::none())
            .await
            .unwrap();
    set_enabled_for_tests(Some(true));
    set_equality_label_prefilter_for_tests(Some(prefilter));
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

fn pair_rows(n: i64, range: i64, strings: bool) -> Params {
    let rows: Vec<RuntimeValue> = (0..n)
        .map(|i| {
            let s = (i * 7 + 3) % range;
            let d = (i * 13 + 5) % range;
            let v = |x: i64| {
                if strings {
                    RuntimeValue::String(format!("p{x}"))
                } else {
                    RuntimeValue::Integer(x)
                }
            };
            RuntimeValue::Map(BTreeMap::from([
                ("s".to_string(), v(s)),
                ("d".to_string(), v(d)),
            ]))
        })
        .collect();
    let mut p = Params::new();
    p.insert("rows".into(), RuntimeValue::List(rows));
    p
}

fn pairs(key: &str) -> String {
    format!(
        "UNWIND $rows AS row MATCH (a:Person {{{key}: row.s}}) MATCH (b:Person {{{key}: row.d}}) \
         CREATE (a)-[:R]->(b) RETURN id(a) AS ia, id(b) AS ib"
    )
}

async fn compare(name: &str, n: i64) {
    let f = fixture(name, n).await;
    for (key, strings) in [("k", false), ("name", true)] {
        let params = pair_rows(400, n, strings);
        let query = pairs(key);
        // Order check: sibling merge off and on, before anything else.
        let b0 = namidb_query::exec::write_key_batch::stats();
        f.counting.paths.lock().unwrap().clear();
        let (_, m_off) = run(&f, &query, &params, false, false).await;
        eprintln!(
            "RW12 {name} {key} merge off GETs by object kind {:?}",
            f.counting.paths.lock().unwrap()
        );
        f.counting.paths.lock().unwrap().clear();
        let b1 = namidb_query::exec::write_key_batch::stats();
        let (_, m_on) = run(&f, &query, &params, false, true).await;
        eprintln!(
            "RW12 {name} {key} merge on GETs by object kind {:?}",
            f.counting.paths.lock().unwrap()
        );
        let b2 = namidb_query::exec::write_key_batch::stats();
        let (_, m_off2) = run(&f, &query, &params, false, false).await;
        eprintln!(
            "RW12 {name} n={n} key={key} (prefilter off): merge off {m_off:?} batch {:?} | merge on {m_on:?} batch {:?} | merge off again {m_off2:?}",
            (b1.0 - b0.0, b1.1 - b0.1),
            (b2.0 - b1.0, b2.1 - b1.1)
        );
        // Prefilter OFF first, so the ON run starts with no resident label
        // members (the process-wide label-members cache is cold for it).
        let (off_rows, off) = run(&f, &query, &params, false, true).await;
        let (on_rows, on) = run(&f, &query, &params, true, true).await;
        let (on2_rows, on2) = run(&f, &query, &params, true, true).await;
        let (nomerge_rows, nomerge) = run(&f, &query, &params, true, false).await;
        eprintln!(
            "RW12 {name} n={n} key={key}: prefilter off {off:?} | on (cold members) {on:?} | on again {on2:?} | on, sibling merge off {nomerge:?}"
        );
        assert_eq!(off_rows, on_rows);
        assert_eq!(off_rows, on2_rows);
        assert_eq!(off_rows, nomerge_rows);
        assert_eq!(off_rows.len(), 400);
    }
}

#[tokio::test(start_paused = true)]
async fn collision_free_small_labels() {
    namidb_storage::fresh_objects::set_budget_for_tests(Some(0));
    let _serial = serial();
    compare("rw12-small", 2_000).await;
}

#[tokio::test(start_paused = true)]
async fn collision_free_large_labels() {
    namidb_storage::fresh_objects::set_budget_for_tests(Some(0));
    let _serial = serial();
    compare("rw12-large", 40_000).await;
}

#[tokio::test(start_paused = true)]
async fn small_labels_bigger_batch_without_merge() {
    namidb_storage::fresh_objects::set_budget_for_tests(Some(0));
    let _serial = serial();
    let f = fixture("rw12-small-800", 2_000).await;
    for rows in [200, 400, 800, 1200] {
        let params = pair_rows(rows, 2_000, false);
        let query = pairs("k");
        let (_, off) = run(&f, &query, &params, false, false).await;
        let (_, on) = run(&f, &query, &params, false, true).await;
        eprintln!("RW12 small rows={rows}: merge off {off:?} | merge on {on:?}");
    }
}

/// `NAMIDB_EQUALITY_CONFIRM_BATCH` as the storage reads it: `None` for the
/// default one batch (unset or 0), else the candidates per batched read.
fn confirm_batch_setting() -> Option<usize> {
    std::env::var("NAMIDB_EQUALITY_CONFIRM_BATCH")
        .ok()
        .and_then(|value| value.trim().parse::<usize>().ok())
        .filter(|&n| n > 0)
}

/// Each run on its own fresh store (cold process-wide caches for its paths),
/// so it can run with the RAM page cache on (RW12_KEEP_PAGE_CACHE=1).
#[tokio::test(start_paused = true)]
async fn small_labels_fresh_store_per_run() {
    namidb_storage::fresh_objects::set_budget_for_tests(Some(0));
    let _serial = serial();
    let batch = confirm_batch_setting();
    for rows in [400u64, 800, 1200] {
        for merge in [false, true] {
            let f = fixture(&format!("rw12-fresh-{rows}-{merge}"), 2_000).await;
            let params = pair_rows(rows as i64, 2_000, false);
            let (_, work) = run(&f, &pairs("k"), &params, false, merge).await;
            eprintln!(
                "RW12 fresh small rows={rows} merge={merge} confirm batch={batch:?}: {work:?} kinds {:?}",
                f.counting.paths.lock().unwrap()
            );
            // rW12-2: the batch's dense record reads are a few block
            // requests, not one GET per record (776-2,518 GETs before).
            // - Default (one batch), with or without a RAM page cache: at
            //   most 64 GETs for every batch size here.
            // - The 3.7 batches (NAMIDB_EQUALITY_CONFIRM_BATCH=256 or more),
            //   with or without a RAM page cache: each batch is read on its
            //   own, so the GETs grow with the rows (116 for 800 rows without
            //   a cache); bounded at one GET per 8 keys looked up (2 per
            //   row), well below one per key.
            // - Smaller batches are not bounded here.
            let bound = match batch {
                None => 64,
                Some(n) if n >= 256 => 2 * rows / 8,
                Some(n) => {
                    eprintln!("RW12 fresh: NAMIDB_EQUALITY_CONFIRM_BATCH={n} is not bounded here");
                    continue;
                }
            };
            assert!(
                work.gets <= bound,
                "rows={rows} merge={merge} confirm batch={batch:?}: {work:?} > {bound} GETs (one GET per record?)"
            );
        }
    }
}

/// The label prefilter's own cost when there are NO other-label twins:
/// fresh store per run (cold caches), page cache as configured.
#[tokio::test(start_paused = true)]
async fn prefilter_cost_without_twins_fresh_store_per_run() {
    namidb_storage::fresh_objects::set_budget_for_tests(Some(0));
    let _serial = serial();
    for n in [2_000i64, 40_000] {
        for rows in [100i64, 400] {
            let mut cold_rounds = Vec::new();
            for prefilter in [false, true] {
                let f = fixture(&format!("rw12-pf-{n}-{rows}-{prefilter}"), n).await;
                let params = pair_rows(rows, n, false);
                let (r1, first) = run(&f, &pairs("k"), &params, prefilter, true).await;
                let kinds1 = f.counting.paths.lock().unwrap().clone();
                f.counting.paths.lock().unwrap().clear();
                // Let any background label-members load land, then again.
                tokio::time::sleep(std::time::Duration::from_secs(5)).await;
                let (r2, second) = run(&f, &pairs("k"), &params, prefilter, true).await;
                assert_eq!(r1, r2);
                eprintln!(
                    "RW12 pf n={n} rows={rows} prefilter={prefilter}: first {first:?} {kinds1:?} | second {second:?} {:?}",
                    f.counting.paths.lock().unwrap()
                );
                cold_rounds.push(first.rounds);
            }
            // rW12-1: the prefilter adds no dependent round trip to a cold
            // twin-free batch (its background label load overlaps it).
            assert!(
                cold_rounds[1] <= cold_rounds[0],
                "n={n} rows={rows}: prefilter on {} rounds, off {}",
                cold_rounds[1],
                cold_rounds[0]
            );
        }
    }
}

/// rW12-1: the same with an other-label twin on every key, where the label
/// prefilter has candidates to drop: cold first run and warm second run,
/// fresh store per run, page cache as configured.
#[tokio::test(start_paused = true)]
async fn prefilter_cost_with_twins_fresh_store_per_run() {
    namidb_storage::fresh_objects::set_budget_for_tests(Some(0));
    let _serial = serial();
    for n in [2_000i64, 40_000] {
        for rows in [100i64, 400] {
            let mut cold_rounds = Vec::new();
            for prefilter in [false, true] {
                let f = fixture_shaped(&format!("rw12-tw-{n}-{rows}-{prefilter}"), n, 0).await;
                let params = pair_rows(rows, n, false);
                let filtered = namidb_storage::op_timing::equality_confirmations().label_filtered;
                let (r1, first) = run(&f, &pairs("k"), &params, prefilter, true).await;
                let filtered1 =
                    namidb_storage::op_timing::equality_confirmations().label_filtered - filtered;
                let kinds1 = f.counting.paths.lock().unwrap().clone();
                f.counting.paths.lock().unwrap().clear();
                tokio::time::sleep(std::time::Duration::from_secs(5)).await;
                let filtered = namidb_storage::op_timing::equality_confirmations().label_filtered;
                let (r2, second) = run(&f, &pairs("k"), &params, prefilter, true).await;
                let filtered2 =
                    namidb_storage::op_timing::equality_confirmations().label_filtered - filtered;
                assert_eq!(r1, r2);
                assert_eq!(r1.len() as i64, rows);
                eprintln!(
                    "RW12 twins n={n} rows={rows} prefilter={prefilter}: first {first:?} filtered {filtered1} {kinds1:?} | second {second:?} filtered {filtered2} {:?}",
                    f.counting.paths.lock().unwrap()
                );
                cold_rounds.push(first.rounds);
                if prefilter {
                    // Dropped from resident label ids once loaded.
                    assert!(filtered2 > 0, "n={n} rows={rows}");
                }
            }
            assert!(
                cold_rounds[1] <= cold_rounds[0],
                "n={n} rows={rows}: prefilter on {} rounds, off {}",
                cold_rounds[1],
                cold_rounds[0]
            );
        }
    }
}
