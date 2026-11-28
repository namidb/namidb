//! What the rest of a statement needs from a search procedure is pushed into
//! it, and the rows never change:
//!
//! * a `LIMIT` (optionally `ORDER BY score DESC`) over `search.bm25`'s
//!   best-first rows bounds its ranking (`limit_hint`);
//! * the `node` column is bound only as far as the statement reads it
//!   (`node_projection`): not at all, by id and labels, by named
//!   properties, or whole.
//!
//! Every check is differential: the same statement planned with the
//! pushdown switched off (the 3.5.4 plans) is the oracle, on every index
//! layout, with unflushed writes, ties in the scores, SKIP, filters and
//! params. Seeded corpora stand in for a property test: each seed builds
//! its own corpus and statement mix.

// Tests serialise on a process-wide std mutex (they share env knobs and
// counters); holding the guard across awaits only orders whole tests.
#![allow(clippy::await_holding_lock)]
#![cfg(all(feature = "text-index", feature = "vector-index"))]

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex, MutexGuard};

use namidb_core::id::{NamespaceId, NodeId};
use namidb_core::schema::{DataType, LabelDef, PropertyDef, Schema, SchemaBuilder};
use namidb_core::value::Value as CoreValue;
use namidb_query::{
    execute, lower, optimize, parse, ExecError, Params, Row, RuntimeValue, StatsCatalog,
};
use namidb_storage::manifest::{
    TextIndexDescriptor, VectorIndexDescriptor, VectorMetric, VectorQuantization,
};
use namidb_storage::search_query_telemetry::{self as telemetry};
use namidb_storage::{NamespacePaths, NodeWriteRecord, Snapshot, WriterSession};
use object_store::memory::InMemory;
use object_store::ObjectStore;

const LABEL: &str = "Doc";
const DIM: usize = 4;

static ENV: Mutex<()> = Mutex::new(());

/// Process-wide switches this binary flips; every test holds the lock.
const SWITCHES: [&str; 2] = [
    "NAMIDB_SEARCH_LIMIT_PUSHDOWN",
    "NAMIDB_SEARCH_NODE_PROJECTION",
];

fn lock() -> MutexGuard<'static, ()> {
    let guard = ENV.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    for name in SWITCHES {
        std::env::remove_var(name);
    }
    std::env::remove_var("NAMIDB_SEARCH_HYDRATE_COLUMN_MIN");
    std::env::remove_var("NAMIDB_SEARCH_HYDRATE_COLUMN_RATIO");
    guard
}

fn schema() -> Schema {
    SchemaBuilder::new()
        .label(LabelDef {
            name: LABEL.into(),
            properties: vec![
                PropertyDef::new("title", DataType::Utf8, true).unwrap(),
                PropertyDef::new("body", DataType::Utf8, true).unwrap(),
                PropertyDef::new("n", DataType::Int64, true).unwrap(),
                PropertyDef::new("flag", DataType::Bool, true).unwrap(),
            ],
        })
        .unwrap()
        .build()
}

/// Deterministic pseudo-random source.
struct Lcg(u64);

impl Lcg {
    fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        self.0 >> 33
    }

    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }

    /// Words from a tiny vocabulary, so documents tie on score.
    fn text(&mut self, words: usize) -> String {
        const VOCAB: [&str; 10] = [
            "graph", "store", "query", "index", "vector", "text", "node", "edge", "plan", "cache",
        ];
        (0..words)
            .map(|_| VOCAB[self.below(VOCAB.len() as u64) as usize])
            .collect::<Vec<_>>()
            .join(" ")
    }
}

fn record(rng: &mut Lcg, ordinal: i64) -> NodeWriteRecord {
    let mut properties = BTreeMap::new();
    properties.insert("title".into(), CoreValue::Str(rng.text(2)));
    let words = 3 + rng.below(4) as usize;
    properties.insert("body".into(), CoreValue::Str(rng.text(words)));
    properties.insert("n".into(), CoreValue::I64(ordinal));
    properties.insert("flag".into(), CoreValue::Bool(rng.below(3) == 0));
    properties.insert(
        "emb".into(),
        CoreValue::Vec(
            (0..DIM)
                .map(|_| (rng.below(1000) as f32 + 1.0) / 1000.0)
                .collect(),
        ),
    );
    NodeWriteRecord {
        properties,
        schema_version: 1,
        ..Default::default()
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Layout {
    Flat,
    Ft4Base,
    Ft4Segments,
    Merging,
}

const LAYOUTS: [Layout; 4] = [
    Layout::Flat,
    Layout::Ft4Base,
    Layout::Ft4Segments,
    Layout::Merging,
];

struct Fixture {
    writer: WriterSession,
    ids: Vec<NodeId>,
}

async fn fixture(seed: u64, layout: Layout, docs: usize) -> Fixture {
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let name = format!("push-{seed}-{layout:?}").to_lowercase();
    let paths = NamespacePaths::new("tenants", NamespaceId::new(&name).unwrap());
    let mut writer = WriterSession::open(store, paths).await.unwrap();
    if layout != Layout::Flat {
        writer
            .register_text_index(
                TextIndexDescriptor::new(
                    "doc_text".into(),
                    LABEL.into(),
                    vec!["title".into(), "body".into()],
                ),
                false,
            )
            .await
            .unwrap();
        writer
            .register_vector_index(
                VectorIndexDescriptor {
                    name: "doc_emb".into(),
                    label: LABEL.into(),
                    property: "emb".into(),
                    dim: DIM as u32,
                    metric: VectorMetric::Cosine,
                    r: 16,
                    l_build: 32,
                    alpha: 1.2,
                    quantization: VectorQuantization::None,
                },
                false,
            )
            .await
            .unwrap();
    }
    let mut rng = Lcg(seed);
    let ids: Vec<NodeId> = (0..docs).map(|_| NodeId::new()).collect();
    let first = if layout == Layout::Ft4Segments {
        docs * 2 / 3
    } else {
        docs
    };
    for (i, id) in ids.iter().enumerate().take(first) {
        writer
            .upsert_node(LABEL, *id, &record(&mut rng, i as i64))
            .unwrap();
    }
    writer.commit_batch().await.unwrap();
    writer.flush(schema()).await.unwrap();
    writer.compact_l0(&schema()).await.unwrap();
    if layout == Layout::Ft4Segments {
        for (i, id) in ids.iter().enumerate().skip(first) {
            writer
                .upsert_node(LABEL, *id, &record(&mut rng, i as i64))
                .unwrap();
        }
        // Rewrites and a delete in a delta.
        for id in ids.iter().take(5) {
            writer
                .upsert_node(LABEL, *id, &record(&mut rng, 900))
                .unwrap();
        }
        writer.tombstone_node(LABEL, ids[7]).unwrap();
        writer.commit_batch().await.unwrap();
        writer.flush(schema()).await.unwrap();
    }
    if layout == Layout::Merging {
        // Unflushed: rewrites of text and of other properties, deletes,
        // a new document.
        for id in ids.iter().skip(3).take(4) {
            writer
                .upsert_node(LABEL, *id, &record(&mut rng, 800))
                .unwrap();
        }
        writer.tombstone_node(LABEL, ids[11]).unwrap();
        writer.tombstone_node(LABEL, ids[12]).unwrap();
        writer
            .upsert_node(LABEL, NodeId::new(), &record(&mut rng, 700))
            .unwrap();
        writer.commit_batch().await.unwrap();
    }
    Fixture { writer, ids }
}

fn params(rng: &mut Lcg) -> Params {
    const QUERIES: [&str; 6] = [
        "graph",
        "store query",
        "index vector text",
        "node",
        "pla*",
        "\"graph store\"",
    ];
    let mut params = Params::new();
    params.insert(
        "q".into(),
        RuntimeValue::String(QUERIES[rng.below(QUERIES.len() as u64) as usize].into()),
    );
    params.insert("n".into(), RuntimeValue::Integer(1 + rng.below(12) as i64));
    params.insert("s".into(), RuntimeValue::Integer(rng.below(6) as i64));
    params.insert(
        "v".into(),
        RuntimeValue::List(
            (0..DIM)
                .map(|_| RuntimeValue::Float((rng.below(1000) as f64 + 1.0) / 1000.0))
                .collect(),
        ),
    );
    params
}

/// `Ok(rows)` with each row rendered to a stable string, or the error text.
async fn run(
    snapshot: &Snapshot<'_>,
    cypher: &str,
    params: &Params,
) -> Result<Vec<String>, String> {
    let query = parse(cypher).unwrap_or_else(|error| panic!("parse {cypher}: {error:?}"));
    let plan = optimize(lower(&query).unwrap(), &StatsCatalog::empty());
    match execute(&plan, snapshot, params).await {
        Ok(rows) => Ok(rows.iter().map(render).collect()),
        Err(ExecError::Storage(error)) => Err(error.to_string()),
        Err(error) => Err(format!("{error}")),
    }
}

fn render(row: &Row) -> String {
    let mut out = String::new();
    for (name, value) in &row.bindings {
        out.push_str(&format!("{name}={};", render_value(value)));
    }
    out
}

fn render_value(value: &RuntimeValue) -> String {
    match value {
        RuntimeValue::Float(f) => format!("f{:016x}", f.to_bits()),
        RuntimeValue::Node(node) => format!(
            "node({},{:?},{:?})",
            node.id.0,
            node.labels,
            node.properties
                .iter()
                .map(|(k, v)| format!("{k}:{}", render_value(v)))
                .collect::<Vec<_>>()
        ),
        RuntimeValue::List(items) => format!(
            "[{}]",
            items.iter().map(render_value).collect::<Vec<_>>().join(",")
        ),
        other => format!("{other:?}"),
    }
}

fn set_switch(name: &str, on: bool) {
    if on {
        std::env::remove_var(name);
    } else {
        std::env::set_var(name, "0");
    }
}

/// Run `cypher` with `switch` off (oracle) and on; the outcomes must match.
async fn assert_same(
    snapshot: &Snapshot<'_>,
    switch: &str,
    cypher: &str,
    params: &Params,
    context: &str,
) {
    set_switch(switch, false);
    let oracle = run(snapshot, cypher, params).await;
    set_switch(switch, true);
    let pushed = run(snapshot, cypher, params).await;
    assert_eq!(pushed, oracle, "{context}: {cypher} {params:?}");
}

const BM25: &str = "CALL search.bm25({label: 'Doc', text_properties: ['title', 'body'], query: $q";

fn limit_shapes() -> Vec<String> {
    vec![
        format!("{BM25}}}) YIELD node, score RETURN node.n AS n, score LIMIT $n"),
        format!("{BM25}}}) YIELD node, score RETURN node.n AS n, score SKIP $s LIMIT $n"),
        format!("{BM25}}}) YIELD node, score RETURN node.n AS n, score ORDER BY score DESC LIMIT $n"),
        format!(
            "{BM25}}}) YIELD node, score RETURN node.n AS n, score AS s ORDER BY s DESC SKIP $s LIMIT 3"
        ),
        format!("{BM25}, k: 4}}) YIELD node, score RETURN node.n AS n, score LIMIT $n"),
        format!("{BM25}, k: 40}}) YIELD node, score RETURN node.n AS n, score LIMIT $n"),
        format!(
            "{BM25}, filter: {{flag: true}}}}) YIELD node, score RETURN node.n AS n, score LIMIT $n"
        ),
        format!(
            "{BM25}, filter: {{flag: false}}}}) YIELD node, score \
             RETURN node.n AS n, score ORDER BY score DESC SKIP $s LIMIT $n"
        ),
        format!(
            "{BM25}}}) YIELD node, score WITH node, score LIMIT $n RETURN node.title AS t, score"
        ),
        format!("{BM25}}}) YIELD node RETURN node LIMIT 2"),
        format!("{BM25}}}) YIELD node, score RETURN node.n AS n LIMIT 0"),
    ]
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_limit_over_bm25_returns_the_rows_of_the_full_ranking() {
    let _guard = lock();
    for seed in [3u64, 17, 101] {
        for layout in LAYOUTS {
            let fixture = fixture(seed, layout, 60).await;
            let snapshot = fixture.writer.snapshot();
            let mut rng = Lcg(seed ^ 0x5eed);
            for shape in limit_shapes() {
                for _ in 0..3 {
                    let params = params(&mut rng);
                    assert_same(
                        &snapshot,
                        "NAMIDB_SEARCH_LIMIT_PUSHDOWN",
                        &shape,
                        &params,
                        &format!("seed {seed} {layout:?}"),
                    )
                    .await;
                }
            }
        }
    }
}

/// The hint is what bounds the ranking: the counter moves only when a
/// limit narrows the call.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_hint_is_applied_only_when_it_narrows_the_call() {
    let _guard = lock();
    let fixture = fixture(5, Layout::Ft4Base, 40).await;
    let snapshot = fixture.writer.snapshot();
    let mut params = Params::new();
    params.insert("q".into(), RuntimeValue::String("graph".into()));
    let applied = |before: telemetry::SearchQueryTelemetry| {
        telemetry::snapshot().limit_hint_applied - before.limit_hint_applied
    };
    for (cypher, expected) in [
        (format!("{BM25}}}) YIELD node RETURN node.n LIMIT 3"), 1),
        (
            format!("{BM25}, k: 2}}) YIELD node RETURN node.n LIMIT 3"),
            0,
        ),
        (format!("{BM25}}}) YIELD node RETURN node.n"), 0),
        (
            format!("{BM25}}}) YIELD node, score RETURN node.n ORDER BY score ASC LIMIT 3"),
            0,
        ),
    ] {
        let before = telemetry::snapshot();
        run(&snapshot, &cypher, &params).await.unwrap();
        assert_eq!(applied(before), expected, "{cypher}");
    }
    let _ = fixture.ids;
}

const VECTOR: &str = "CALL search.vector({label: 'Doc', property: 'emb', query: $v, k: 8";
const QUERY_NODES: &str = "CALL db.index.vector.queryNodes('doc_emb', 8, $v";
const HYBRID: &str = "CALL search.hybrid({label: 'Doc', query_text: $q, \
                      text_properties: ['title', 'body'], query_vector: $v, \
                      vector_property: 'emb', k: 8";

fn projection_shapes(layout: Layout) -> Vec<String> {
    let mut shapes = vec![
        format!("{BM25}}}) YIELD node RETURN count(*) AS c"),
        format!("{BM25}}}) YIELD node, score RETURN node.title AS t, score"),
        format!("{BM25}}}) YIELD node, score RETURN id(node) AS i, labels(node) AS l, score"),
        format!("{BM25}}}) YIELD node RETURN count(node) AS c, collect(node.n) AS ns"),
        format!("{BM25}}}) YIELD node, score WITH node, score WHERE node.flag RETURN node.n AS n, score"),
        format!(
            "{BM25}}}) YIELD node, score WITH node AS d, score \
             RETURN d.title AS t, d.n AS n, score ORDER BY n"
        ),
        format!("{BM25}, filter: {{flag: true}}}}) YIELD node, score RETURN node.n AS n, score"),
        format!("{BM25}}}) YIELD node, score RETURN node, score"),
        format!("{BM25}}}) YIELD node RETURN node.missing AS m, node.n AS n"),
        format!("{VECTOR}}}) YIELD node, score RETURN node.n AS n, score"),
        format!(
            "{VECTOR}, filter: {{flag: true}}}}) YIELD node, score RETURN node.title AS t, score"
        ),
        format!("{VECTOR}}}) YIELD node RETURN count(*) AS c"),
        format!("{HYBRID}}}) YIELD node, score RETURN node.title AS t, score"),
        format!(
            "{HYBRID}, filter: {{flag: false}}}}) YIELD node, score RETURN id(node) AS i, score"
        ),
        format!("{HYBRID}}}) YIELD node RETURN count(*) AS c"),
    ];
    if layout != Layout::Flat {
        shapes.extend([
            format!("{QUERY_NODES}) YIELD node, score RETURN node.n AS n, score"),
            format!("{QUERY_NODES}, {{filter: {{flag: true}}}}) YIELD node, score RETURN labels(node) AS l, score"),
            format!("{QUERY_NODES}) YIELD node RETURN count(*) AS c"),
        ]);
    }
    shapes
}

/// Hydration route a run is forced through.
#[derive(Clone, Copy, Debug)]
enum Route {
    Point,
    Column,
}

fn force_route(route: Route) {
    match route {
        Route::Point => std::env::set_var("NAMIDB_SEARCH_HYDRATE_COLUMN_RATIO", "0"),
        Route::Column => {
            std::env::set_var("NAMIDB_SEARCH_HYDRATE_COLUMN_MIN", "1");
            std::env::set_var("NAMIDB_SEARCH_HYDRATE_COLUMN_RATIO", "1000000000");
        }
    }
}

fn clear_route() {
    std::env::remove_var("NAMIDB_SEARCH_HYDRATE_COLUMN_MIN");
    std::env::remove_var("NAMIDB_SEARCH_HYDRATE_COLUMN_RATIO");
}

async fn assert_projection_same(
    snapshot: &Snapshot<'_>,
    cypher: &str,
    params: &Params,
    context: &str,
) {
    set_switch("NAMIDB_SEARCH_NODE_PROJECTION", false);
    let oracle = run(snapshot, cypher, params).await;
    set_switch("NAMIDB_SEARCH_NODE_PROJECTION", true);
    for route in [Route::Point, Route::Column] {
        force_route(route);
        let projected = run(snapshot, cypher, params).await;
        clear_route();
        assert_eq!(
            projected, oracle,
            "{context} {route:?}: {cypher} {params:?}"
        );
    }
}

/// Write a node with a second label through Cypher (the label set lives in
/// the record).
async fn add_multi_label(writer: &mut WriterSession, n: i64) {
    let write = lower(
        &parse(&format!(
            "CREATE (:Doc:Extra {{title: 'graph store', body: 'graph store query graph', \
             n: {n}, flag: true, emb: [0.5, 0.5, 0.5, 0.5]}})"
        ))
        .unwrap(),
    )
    .unwrap();
    namidb_query::execute_write(&write, writer, &Params::new())
        .await
        .unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_projected_node_binds_exactly_what_the_whole_node_would_show() {
    let _guard = lock();
    for seed in [7u64, 29] {
        for layout in LAYOUTS {
            let mut fixture = fixture(seed, layout, 60).await;
            add_multi_label(&mut fixture.writer, 5000).await;
            if layout != Layout::Merging {
                fixture.writer.commit_batch().await.unwrap();
                fixture.writer.flush(schema()).await.unwrap();
            }
            add_multi_label(&mut fixture.writer, 5001).await;
            fixture.writer.commit_batch().await.unwrap();
            let snapshot = fixture.writer.snapshot();
            let mut rng = Lcg(seed ^ 0xc01);
            for shape in projection_shapes(layout) {
                for _ in 0..2 {
                    let params = params(&mut rng);
                    assert_projection_same(
                        &snapshot,
                        &shape,
                        &params,
                        &format!("seed {seed} {layout:?}"),
                    )
                    .await;
                }
            }
        }
    }
}

/// Both pushdowns together, against both off.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn limit_and_projection_compose() {
    let _guard = lock();
    for layout in LAYOUTS {
        let fixture = fixture(41, layout, 60).await;
        let snapshot = fixture.writer.snapshot();
        let mut rng = Lcg(41);
        for shape in [
            format!("{BM25}}}) YIELD node, score RETURN node.title AS t, score LIMIT $n"),
            format!("{BM25}}}) YIELD node RETURN id(node) AS i SKIP $s LIMIT $n"),
            format!(
                "{BM25}}}) YIELD node, score WITH node, score ORDER BY score DESC LIMIT $n \
                 RETURN node.n AS n, score"
            ),
        ] {
            let params = params(&mut rng);
            set_switch("NAMIDB_SEARCH_NODE_PROJECTION", false);
            set_switch("NAMIDB_SEARCH_LIMIT_PUSHDOWN", false);
            let oracle = run(&snapshot, &shape, &params).await;
            set_switch("NAMIDB_SEARCH_NODE_PROJECTION", true);
            set_switch("NAMIDB_SEARCH_LIMIT_PUSHDOWN", true);
            let pushed = run(&snapshot, &shape, &params).await;
            assert_eq!(pushed, oracle, "{layout:?}: {shape}");
        }
    }
}

/// The hydration route a projection takes is visible in the counters.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_hydration_route_is_counted() {
    use telemetry::HydrateMode;
    let _guard = lock();
    let fixture = fixture(9, Layout::Ft4Base, 60).await;
    let snapshot = fixture.writer.snapshot();
    let mut params = Params::new();
    params.insert("q".into(), RuntimeValue::String("graph".into()));
    let delta = |before: &telemetry::SearchQueryTelemetry, mode| {
        telemetry::snapshot().hydrate_calls(mode) - before.hydrate_calls(mode)
    };
    for (cypher, route, mode) in [
        (
            format!("{BM25}}}) YIELD node RETURN node"),
            None,
            HydrateMode::All,
        ),
        (
            format!("{BM25}}}) YIELD node RETURN count(*) AS c"),
            None,
            HydrateMode::Unused,
        ),
        (
            format!("{BM25}}}) YIELD node RETURN node.n AS n"),
            Some(Route::Point),
            HydrateMode::Point,
        ),
        (
            format!("{BM25}}}) YIELD node RETURN node.n AS n"),
            Some(Route::Column),
            HydrateMode::Column,
        ),
    ] {
        if let Some(route) = route {
            force_route(route);
        }
        let before = telemetry::snapshot();
        run(&snapshot, &cypher, &params).await.unwrap();
        clear_route();
        assert!(delta(&before, mode) >= 1, "{cypher} {mode:?}");
    }
}

/// The column route stays deadline-aware and memory-bounded.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_column_route_honours_deadline_and_memory() {
    let _guard = lock();
    let fixture = fixture(13, Layout::Ft4Base, 400).await;
    let snapshot = fixture.writer.snapshot();
    let mut params = Params::new();
    params.insert("q".into(), RuntimeValue::String("graph".into()));
    let cypher = format!("{BM25}}}) YIELD node RETURN node.title AS t, node.body AS b");
    let query = parse(&cypher).unwrap();
    let plan = optimize(lower(&query).unwrap(), &StatsCatalog::empty());
    force_route(Route::Column);
    // An expired deadline: the bind stops instead of finishing the scan.
    let expired = namidb_query::execute_with_limits(
        &plan,
        &snapshot,
        &params,
        Some(std::time::Instant::now()),
        None,
    )
    .await;
    // A tiny memory budget: the projected rows are charged.
    let tight = namidb_query::with_query_memory(
        Some(Arc::new(namidb_query::QueryMemoryBudget::new(4 * 1024))),
        namidb_query::execute(&plan, &snapshot, &params),
    )
    .await;
    clear_route();
    assert!(matches!(expired, Err(ExecError::Timeout)), "{expired:?}");
    assert!(
        tight.is_err(),
        "a 4 KiB budget held {} rows",
        tight.map(|r| r.len()).unwrap_or(0)
    );
    let _ = fixture.ids;
}
