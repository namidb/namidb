//! Storage work of two-hop neighbourhoods and of paged relationship lists.
//!
//! A two-hop neighbourhood `(a {key})-[:R]-(b)-[:S]-(c)` whose frontier `b`
//! holds a few hundred nodes must read each level's adjacency as one batched
//! pass and hydrate only the nodes whose properties are returned: the number
//! of dependent object-store round trips must not grow with the frontier.
//!
//! A paged relationship list `(a {key})-[r:R]->(b) ... SKIP s LIMIT n` must
//! not hydrate the `s` rows that SKIP discards: without ORDER BY the skipped
//! rows are only proven to exist, and with ORDER BY on a relationship or
//! endpoint property only the sort keys of every row are read and only the
//! page is hydrated.
//!
//! Each shape runs on a cold reader over a counting store that counts every
//! GET and delays it by a fixed virtual time on a paused clock, so the
//! virtual time a statement takes, divided by that delay, is the number of
//! dependent object-store round trips on its critical path (GETs in flight
//! together count once), whatever the machine's speed. The rows are compared
//! with the 3.5.5 paths (`NAMIDB_TRAVERSAL_BATCH=0`, `NAMIDB_REL_PAGE_LATE=0`).
//!
//! The tests run one at a time ([`serial`]): flushes share a process-wide
//! build gate whose bounded wait a paused clock would skip straight past,
//! and the object-store read limit is process-wide too, so a concurrent
//! test would add its requests to another's round count.

// Each test runs on its own current-thread runtime; the serialising std
// mutex guard only orders whole tests.
#![allow(clippy::await_holding_lock)]

use std::collections::BTreeMap;
use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Duration;

use futures::stream::BoxStream;
use namidb_core::id::{NamespaceId, NodeId};
use namidb_core::value::Value as CoreValue;
use namidb_query::exec::traversal_work::{self, set_switches_for_tests};
use namidb_query::{execute_flat_path, lower, optimize, parse, Params, RuntimeValue, StatsCatalog};
use namidb_storage::manifest::LoadedManifest;
use namidb_storage::memtable::Memtable;
use namidb_storage::read::Snapshot;
use namidb_storage::{
    EdgeWriteRecord, NamespacePaths, NodeWriteRecord, SessionCaches, SstCache, WriterSession,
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

fn splitmix(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e3779b97f4a7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
    x ^ (x >> 31)
}

/// Random ids, so every node SST spans the whole key range.
fn random_id(n: u64) -> NodeId {
    let mut bytes = [0u8; 16];
    bytes[..8].copy_from_slice(&splitmix(n).to_be_bytes());
    bytes[8..].copy_from_slice(&splitmix(n ^ 0xABCD).to_be_bytes());
    NodeId::from_uuid(uuid::Uuid::from_bytes(bytes))
}

/// Incompressible filler standing in for large text or embeddings.
fn blob(n: u64, words: u64) -> String {
    (0..words)
        .map(|w| format!("{:016x}", splitmix(n << 16 | w)))
        .collect()
}

fn node(key: String, n: i64, filler: String) -> NodeWriteRecord {
    let mut properties = BTreeMap::new();
    properties.insert("key".into(), CoreValue::Str(key));
    properties.insert("n".into(), CoreValue::I64(n));
    properties.insert("body".into(), CoreValue::Str(filler));
    NodeWriteRecord {
        properties,
        schema_version: 1,
        ..Default::default()
    }
}

fn edge(w: i64) -> EdgeWriteRecord {
    let mut properties = BTreeMap::new();
    properties.insert("w".into(), CoreValue::I64(w));
    EdgeWriteRecord {
        properties,
        schema_version: 1,
    }
}

struct Fixture {
    counting: Arc<CountingStore>,
    store: Arc<dyn ObjectStore>,
    paths: NamespacePaths,
    manifest: LoadedManifest,
    /// Set when part of the graph lives only in the writer's memtable.
    writer: Option<WriterSession>,
}

async fn open(name: &str) -> (Arc<CountingStore>, Arc<dyn ObjectStore>, NamespacePaths) {
    // Raw reads, not the pages the shared range cache rounds to.
    std::env::set_var("NAMIDB_RAM_PAGE_CACHE_MAX_BYTES", "0");
    let counting = Arc::new(CountingStore {
        inner: Arc::new(InMemory::new()),
        delay_ms: AtomicU64::new(0),
        gets: AtomicU64::new(0),
    });
    let store: Arc<dyn ObjectStore> = counting.clone();
    let paths = NamespacePaths::new("tenants", NamespaceId::new(name).unwrap());
    (counting, store, paths)
}

async fn finish(
    counting: Arc<CountingStore>,
    store: Arc<dyn ObjectStore>,
    paths: NamespacePaths,
) -> Fixture {
    let manifest = namidb_storage::manifest::ManifestStore::new(store.clone(), paths.clone())
        .load_current()
        .await
        .unwrap();
    Fixture {
        counting,
        store,
        paths,
        manifest,
        writer: None,
    }
}

/// Frontier size of the two-hop fixture.
const FRONTIER: u64 = 400;

/// `a0` reaches FRONTIER `B` nodes over `R` (half outgoing, half incoming)
/// and every `B` reaches three of 600 `C` nodes over `S` (two outgoing, one
/// incoming). Two flushes, so the node SSTs overlap. With `s_in_memtable`
/// the `S` relationships are committed but never flushed.
async fn two_hop_fixture(s_in_memtable: bool) -> Fixture {
    let (counting, store, paths) = open(if s_in_memtable {
        "two-hop-memtable"
    } else {
        "two-hop-work"
    })
    .await;
    let mut w =
        WriterSession::open_with_caches(store.clone(), paths.clone(), SessionCaches::none())
            .await
            .unwrap();
    let a = random_id(0);
    w.upsert_node("A", a, &node("a0".into(), 0, blob(0, 8)))
        .unwrap();
    // A second anchor with a small frontier.
    let a_small = random_id(1);
    w.upsert_node("A", a_small, &node("a1".into(), 1, blob(1, 8)))
        .unwrap();
    for c in 0..600u64 {
        w.upsert_node(
            "C",
            random_id(200_000 + c),
            &node(format!("c{c}"), c as i64, blob(200_000 + c, 32)),
        )
        .unwrap();
    }
    w.commit_batch().await.unwrap();
    let schema = w.snapshot().manifest().manifest.schema.clone();
    w.flush(schema).await.unwrap();
    for b in 0..FRONTIER {
        let id = random_id(100_000 + b);
        w.upsert_node(
            "B",
            id,
            &node(format!("b{b}"), b as i64, blob(100_000 + b, 32)),
        )
        .unwrap();
        if b % 2 == 0 {
            w.upsert_edge("R", a, id, &edge(b as i64)).unwrap();
        } else {
            w.upsert_edge("R", id, a, &edge(b as i64)).unwrap();
        }
        if b < 6 {
            w.upsert_edge("R", a_small, id, &edge(b as i64)).unwrap();
        }
        if s_in_memtable {
            continue;
        }
        for k in 0..3u64 {
            let c = random_id(200_000 + (b * 3 + k) % 600);
            if k < 2 {
                w.upsert_edge("S", id, c, &edge(k as i64)).unwrap();
            } else {
                w.upsert_edge("S", c, id, &edge(k as i64)).unwrap();
            }
        }
    }
    w.commit_batch().await.unwrap();
    let schema = w.snapshot().manifest().manifest.schema.clone();
    w.flush(schema).await.unwrap();
    if s_in_memtable {
        for b in 0..FRONTIER {
            let id = random_id(100_000 + b);
            for k in 0..3u64 {
                let c = random_id(200_000 + (b * 3 + k) % 600);
                if k < 2 {
                    w.upsert_edge("S", id, c, &edge(k as i64)).unwrap();
                } else {
                    w.upsert_edge("S", c, id, &edge(k as i64)).unwrap();
                }
            }
        }
        w.commit_batch().await.unwrap();
        let mut f = finish(counting, store, paths).await;
        f.writer = Some(w);
        return f;
    }
    drop(w);
    finish(counting, store, paths).await
}

/// Relationships of the paging fixture.
const REL_PAGE: u64 = 3_000;

/// `a0` has REL_PAGE outgoing `R` relationships to distinct `B` nodes with
/// a large body each; `w` and `b.n` are permutations of the rows.
async fn rel_page_fixture() -> Fixture {
    let (counting, store, paths) = open("rel-page-work").await;
    let mut w =
        WriterSession::open_with_caches(store.clone(), paths.clone(), SessionCaches::none())
            .await
            .unwrap();
    let a = random_id(0);
    w.upsert_node("A", a, &node("a0".into(), 0, blob(0, 8)))
        .unwrap();
    for b in 0..REL_PAGE {
        let id = random_id(100_000 + b);
        let n = (b * 7919) % REL_PAGE;
        w.upsert_node("B", id, &node(format!("b{b:05}"), n as i64, blob(b, 32)))
            .unwrap();
        w.upsert_edge("R", a, id, &edge(((b * 104_729) % REL_PAGE) as i64))
            .unwrap();
        if b == REL_PAGE / 2 {
            w.commit_batch().await.unwrap();
            let schema = w.snapshot().manifest().manifest.schema.clone();
            w.flush(schema).await.unwrap();
        }
    }
    w.commit_batch().await.unwrap();
    let schema = w.snapshot().manifest().manifest.schema.clone();
    w.flush(schema).await.unwrap();
    drop(w);
    finish(counting, store, paths).await
}

#[derive(Debug, Clone, Copy, Default)]
struct Work {
    /// Object-store GETs.
    gets: u64,
    /// Dependent object-store round trips on the critical path.
    rounds: u64,
    /// Endpoint nodes read whole (expansion hydration plus page hydration).
    hydrated: u64,
}

/// Virtual delay of every GET.
const DELAY_MS: u64 = 10;

/// Run `query` on a cold reader with the 3.6 traversal paths `on` or off;
/// return the rows (sorted unless `ordered`) and the work it took.
async fn run(f: &Fixture, query: &str, on: bool, ordered: bool) -> (Vec<String>, Work) {
    // The counts are those of the whole-read routes; the projected endpoint
    // reads (3.7, a structural index built per SST) are switched off.
    namidb_storage::read::set_projected_node_reads_for_tests(Some(false));
    set_switches_for_tests(Some(if on {
        traversal_work::ALL_ON
    } else {
        traversal_work::ALL_OFF
    }));
    let catalog = StatsCatalog::from_manifest(&f.manifest.manifest);
    let plan = optimize(lower(&parse(query).unwrap()).unwrap(), &catalog);
    let memtable = Memtable::new();
    let view = memtable.snapshot_view();
    let cache = SstCache::new(64 * 1024 * 1024);
    let snapshot = match &f.writer {
        Some(w) => w.snapshot().with_cache(cache),
        None => Snapshot::new(f.manifest.clone(), &view, f.store.clone(), f.paths.clone())
            .with_cache(cache),
    };
    let mut params = Params::new();
    params.insert("x".into(), RuntimeValue::String("a0".into()));
    f.counting.delay_ms.store(DELAY_MS, Ordering::SeqCst);
    let started = tokio::time::Instant::now();
    let gets = f.counting.gets.load(Ordering::SeqCst);
    let hydrated = namidb_query::exec::graph_routes::thread_expand_hydrated_ids()
        + traversal_work::thread_page_hydrated_ids();
    let rows = execute_flat_path(&plan, &snapshot, &params).await;
    let work = Work {
        gets: f.counting.gets.load(Ordering::SeqCst) - gets,
        rounds: started.elapsed().as_millis() as u64 / DELAY_MS,
        hydrated: namidb_query::exec::graph_routes::thread_expand_hydrated_ids()
            + traversal_work::thread_page_hydrated_ids()
            - hydrated,
    };
    f.counting.delay_ms.store(0, Ordering::SeqCst);
    set_switches_for_tests(None);
    let mut rows: Vec<String> = rows
        .unwrap_or_else(|e| panic!("{query}: {e}"))
        .into_iter()
        .map(|row| format!("{:?}", row.bindings))
        .collect();
    if !ordered {
        rows.sort();
    }
    (rows, work)
}

#[tokio::test(start_paused = true)]
async fn two_hop_neighbourhood_is_batched_per_level() {
    // Counts the reads of a cold reader: none of the bytes it reads may be
    // served from this process's own uploads (3.6 r4-uniq fresh objects).
    namidb_storage::fresh_objects::set_budget_for_tests(Some(0));
    let _serial = serial();
    let f = two_hop_fixture(false).await;
    let shapes = [
        "MATCH (a:A {key: $x})-[:R]-(b)-[:S]-(c) RETURN c.key AS c",
        "MATCH (a:A {key: $x})-[:R]->(b)-[:S]->(c) RETURN c.key AS c",
        "MATCH (a:A {key: $x})-[:R]-(b)-[:S]-(c) RETURN DISTINCT c.key AS c",
        "MATCH (a:A {key: $x})-[:R]-(b)-[:S]-(c) RETURN b.key AS b, c.key AS c",
        "MATCH (a:A {key: $x})-[:R]-(b)-[:S]-(c) RETURN count(*) AS n",
        "MATCH (a:A {key: $x})-[:R]-(b)-[:S]-(c) RETURN DISTINCT id(c) AS c",
        "MATCH (a:A {key: $x})-[:R]-(b:B)-[:S]-(c:C) RETURN c",
        "MATCH (a:A {key: $x})-[:R|S*1..2]-(c) RETURN DISTINCT c.key AS c",
    ];
    let limited = [
        "MATCH (a:A {key: $x})-[:R]-(b)-[:S]-(c) RETURN c.key AS c LIMIT 50",
        "MATCH (a:A {key: $x})-[:R]->(b)-[:S]->(c) RETURN b.key AS b, c.key AS c LIMIT 300",
        "MATCH (a:A {key: $x})-[:R]-(b)-[:S]-(c) RETURN DISTINCT c.key AS c LIMIT 50",
        "MATCH (a:A {key: $x})-[:R|S*2..2]-(c:C) RETURN c.key AS c LIMIT 50",
    ];
    for q in shapes {
        let (old, old_work) = run(&f, q, false, false).await;
        let (new, new_work) = run(&f, q, true, false).await;
        let small = q.replace("$x", "'a1'");
        let (_, small_work) = run(&f, &small, true, false).await;
        eprintln!("{q}\n  3.5.5 {old_work:?}\n  3.6   {new_work:?}\n  small {small_work:?}");
        assert!(!old.is_empty(), "{q} must return rows");
        assert_eq!(old, new, "rows differ for {q}");
        // Each level is one concurrent pass. One adjacency read is a chain of
        // about four dependent requests, so reading the frontier node by node
        // would cost about 4 * FRONTIER rounds; concurrently, the only
        // remaining bound is the per-file cap on reads in flight (paid once
        // per relationship type, which a level reads one after the other).
        let types = if q.contains("R|S") { 2 } else { 1 };
        assert!(
            new_work.rounds <= small_work.rounds + types * FRONTIER / 2,
            "{q}: rounds grew with the frontier: {new_work:?} vs {small_work:?}"
        );
    }
    for q in limited {
        let (old, old_work) = run(&f, q, false, false).await;
        let (new, new_work) = run(&f, q, true, false).await;
        eprintln!("{q}\n  3.5.5 {old_work:?}\n  3.6   {new_work:?}");
        let n: usize = q.rsplit(' ').next().unwrap().parse().unwrap();
        assert_eq!(new.len(), n, "{q}");
        assert_eq!(old.len(), new.len(), "{q}");
        // A LIMIT prefix of a batched read is still a prefix of the result
        // (rows compared as sets of the full result).
        let (full, _) = run(&f, q.rsplit_once(" LIMIT").unwrap().0, true, false).await;
        for row in &new {
            assert!(full.contains(row), "{q}: {row} is not a result row");
        }
        let types = if q.contains("R|S") { 2 } else { 1 };
        assert!(
            new_work.rounds <= types * FRONTIER / 2 && new_work.rounds < old_work.rounds,
            "{q}: a LIMIT over the frontier read it node by node: {new_work:?} vs {old_work:?}"
        );
    }
}

#[tokio::test(start_paused = true)]
async fn skip_over_relationships_hydrates_only_the_page() {
    // Counts the reads of a cold reader: none of the bytes it reads may be
    // served from this process's own uploads (3.6 r4-uniq fresh objects).
    namidb_storage::fresh_objects::set_budget_for_tests(Some(0));
    let _serial = serial();
    let f = rel_page_fixture().await;
    let shapes = [
        (
            "MATCH (a:A {key: $x})-[r:R]->(b) RETURN b.key AS k, r.w AS w SKIP 2900 LIMIT 50",
            true,
        ),
        (
            "MATCH (a:A {key: $x})-[r:R]->(b) RETURN b.key AS k, r.w AS w ORDER BY r.w SKIP 2900 LIMIT 50",
            true,
        ),
        (
            "MATCH (a:A {key: $x})-[r:R]->(b) RETURN b.key AS k, r.w AS w ORDER BY b.n DESC SKIP 2900 LIMIT 50",
            true,
        ),
        (
            "MATCH (a:A {key: $x})-[r:R]->(b:B) RETURN b AS b ORDER BY b.key SKIP 2950 LIMIT 50",
            true,
        ),
        (
            "MATCH (a:A {key: $x})-[r:R]->(b:B) RETURN b.key AS k, r ORDER BY r.w DESC, b.key SKIP 1000 LIMIT 20",
            true,
        ),
    ];
    for (q, ordered) in shapes {
        let (old, old_work) = run(&f, q, false, ordered).await;
        let (new, new_work) = run(&f, q, true, ordered).await;
        eprintln!("{q}\n  3.5.5 {old_work:?}\n  3.6   {new_work:?}");
        assert!(!old.is_empty(), "{q} must return rows");
        assert_eq!(old, new, "rows differ for {q}");
        assert!(
            new_work.hydrated <= 60,
            "{q}: rows SKIP discards were hydrated: {new_work:?}"
        );
        // An unlabelled endpoint sort key still reads one record per
        // candidate (keeping only the key); everything else reads the page.
        // rW12-2: with no range cache (this file runs without one) a dense
        // record batch is read in coalesced blocks, so the 3.5.5 path that
        // hydrates every row no longer costs a read per row either (89 GETs
        // for 3,000 rows, 3,087 before; with ORDER BY r.w 55 GETs against
        // the page's 70). The page is held to a fifth of a read per skipped
        // row: the bound the 3.5.5 comparison gave (5 x 3,053-3,087 GETs).
        if !q.contains("(b) RETURN") || !q.contains("ORDER BY b.") {
            let skipped: u64 = q
                .split(" SKIP ")
                .nth(1)
                .and_then(|rest| rest.split(' ').next())
                .and_then(|n| n.parse().ok())
                .expect("every shape has a SKIP");
            assert!(
                new_work.gets * 5 < skipped,
                "{q}: the skipped rows still cost a read each: {new_work:?} vs {old_work:?}"
            );
        }
    }
}

#[tokio::test(start_paused = true)]
async fn two_hop_over_memtable_relationships_batches_the_endpoints() {
    // Counts the reads of a cold reader: none of the bytes it reads may be
    // served from this process's own uploads (3.6 r4-uniq fresh objects).
    namidb_storage::fresh_objects::set_budget_for_tests(Some(0));
    let _serial = serial();
    let f = two_hop_fixture(true).await;
    for q in [
        "MATCH (a:A {key: $x})-[:R]-(b)-[:S]-(c) RETURN c.key AS c",
        "MATCH (a:A {key: $x})-[:R]-(b)-[:S]-(c) RETURN c.key AS c LIMIT 200",
    ] {
        let (old, old_work) = run(&f, q, false, false).await;
        let (new, new_work) = run(&f, q, true, false).await;
        let small = q.replace("$x", "'a1'");
        let (_, small_work) = run(&f, &small, true, false).await;
        eprintln!("{q}\n  3.5.5 {old_work:?}\n  3.6   {new_work:?}\n  small {small_work:?}");
        assert!(!old.is_empty(), "{q} must return rows");
        if !q.contains("LIMIT") {
            assert_eq!(old, new, "rows differ for {q}");
        } else {
            assert_eq!(old.len(), new.len(), "{q}");
        }
        assert!(
            new_work.rounds <= small_work.rounds + FRONTIER / 2,
            "{q}: rounds grew with the frontier: {new_work:?} vs {small_work:?}"
        );
        assert!(
            new_work.rounds * 2 < old_work.rounds,
            "{q}: endpoints still resolved seed by seed: {new_work:?} vs {old_work:?}"
        );
    }
}

#[tokio::test(start_paused = true)]
async fn late_page_counts_its_route() {
    // Counts the reads of a cold reader: none of the bytes it reads may be
    // served from this process's own uploads (3.6 r4-uniq fresh objects).
    namidb_storage::fresh_objects::set_budget_for_tests(Some(0));
    let _serial = serial();
    let f = rel_page_fixture().await;
    let before = traversal_work::counters();
    let q = "MATCH (a:A {key: $x})-[r:R]->(b:B) RETURN b.key AS k SKIP 10 LIMIT 5";
    let (old, _) = run(&f, q, false, true).await;
    let (new, _) = run(&f, q, true, true).await;
    assert_eq!(old, new);
    let after = traversal_work::counters();
    assert!(after.page_late > before.page_late);
    assert!(after.page_skipped_unhydrated >= before.page_skipped_unhydrated + 10);
}
