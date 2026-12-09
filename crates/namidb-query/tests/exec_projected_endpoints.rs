//! Projected endpoint reads (3.7, `NAMIDB_PROJECTED_NODE_READS`): every
//! query runs with the route on and off on randomised graphs (declared and
//! schemaless properties, multi-label endpoints, newer versions in a second
//! SST, unflushed writes and deletes) and the rows must be identical, in
//! order. Plus: the route is taken where the consumer keeps only some of an
//! endpoint's properties, and not where it keeps the whole node.

// Tests serialise on a process-wide std mutex (they share the switch and
// the route counters).
#![allow(clippy::await_holding_lock)]

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex, MutexGuard};

use namidb_core::id::{NamespaceId, NodeId};
use namidb_core::schema::{DataType, LabelDef, PropertyDef, Schema, SchemaBuilder};
use namidb_core::value::Value as CoreValue;
use namidb_query::exec::endpoint_prefilter::{
    set_endpoint_prefilter_for_tests, set_projected_var_length_for_tests,
};
use namidb_query::{
    execute_with_limits, lower, optimize, parse, LogicalPlan, Params, Row, RuntimeValue,
    StatsCatalog,
};
use namidb_storage::read::{
    projected_read_counts, projected_read_filtered, set_projected_node_reads_for_tests,
};
use namidb_storage::{EdgeWriteRecord, NamespacePaths, NodeWriteRecord, WriterSession};
use object_store::memory::InMemory;
use object_store::ObjectStore;

static SERIAL: Mutex<()> = Mutex::new(());

fn serial() -> MutexGuard<'static, ()> {
    SERIAL
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// Restores the process setting when dropped, even on panic.
struct Route;

impl Route {
    fn set(on: bool) -> Self {
        set_projected_node_reads_for_tests(Some(on));
        Route
    }
}

impl Drop for Route {
    fn drop(&mut self) {
        set_projected_node_reads_for_tests(None);
    }
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n.max(1)
    }
    fn chance(&mut self, pct: u64) -> bool {
        self.below(100) < pct
    }
}

fn schema() -> Schema {
    let props = || {
        vec![
            PropertyDef::new("k", DataType::Int64, true).unwrap(),
            PropertyDef::new("name", DataType::Utf8, true).unwrap(),
            PropertyDef::new("mid", DataType::Int64, true).unwrap(),
            PropertyDef::new("date", DataType::Int64, true).unwrap(),
            PropertyDef::new("score", DataType::Float64, true).unwrap(),
            PropertyDef::new("text", DataType::Utf8, true).unwrap(),
        ]
    };
    let mut builder = SchemaBuilder::new();
    for name in ["Person", "Msg", "Tag"] {
        builder = builder
            .label(LabelDef {
                name: name.into(),
                properties: props(),
            })
            .unwrap();
    }
    builder.build()
}

fn record(props: Vec<(&str, CoreValue)>) -> NodeWriteRecord {
    NodeWriteRecord {
        properties: props
            .into_iter()
            .map(|(k, v)| (k.to_string(), v))
            .collect::<BTreeMap<_, _>>(),
        schema_version: 0,
        labels: vec![],
    }
}

struct Graph {
    writer: WriterSession,
}

/// People who know each other, messages created by them (dates with many
/// ties, some missing; scores with NaN and missing; some messages without
/// text), tags on messages. Part flushed, part in the memtable, some
/// deletes.
async fn graph(seed: u64, people: usize, msgs: usize) -> Graph {
    let mut rng = Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1);
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let paths = NamespacePaths::new(
        "tenants",
        NamespaceId::new(format!("proj-{seed}-{people}-{msgs}")).unwrap(),
    );
    let mut w = WriterSession::open(store, paths).await.unwrap();
    let mut persons = Vec::new();
    for i in 0..people {
        let id = NodeId::new();
        let mut props = vec![
            ("k", CoreValue::I64(rng.below(3) as i64)),
            ("mid", CoreValue::I64(i as i64)),
        ];
        if !rng.chance(10) {
            props.push(("name", CoreValue::Str(format!("p{}", rng.below(6)))));
        }
        w.upsert_node_with_labels(["Person".to_string()], id, &record(props))
            .unwrap();
        persons.push(id);
    }
    let mut tags = Vec::new();
    for i in 0..4 {
        let id = NodeId::new();
        w.upsert_node_with_labels(
            ["Tag".to_string()],
            id,
            &record(vec![(
                "name",
                CoreValue::Str(["a", "b", "c", "d"][i].into()),
            )]),
        )
        .unwrap();
        tags.push(id);
    }
    let mut messages = Vec::new();
    for i in 0..msgs {
        let id = NodeId::new();
        let mut props = vec![("mid", CoreValue::I64(1000 + rng.below(msgs as u64) as i64))];
        if !rng.chance(12) {
            props.push(("date", CoreValue::I64(rng.below(9) as i64)));
        }
        match rng.below(10) {
            0 => props.push(("score", CoreValue::F64(f64::NAN))),
            1 => {}
            _ => props.push(("score", CoreValue::F64((rng.below(5) as f64) / 2.0))),
        }
        if rng.chance(70) {
            props.push(("text", CoreValue::Str(format!("t{i}-{}", "x".repeat(40)))));
        } else {
            props.push(("name", CoreValue::Str(format!("n{i}"))));
        }
        // Some messages carry a second label.
        let labels = if rng.chance(30) {
            vec!["Msg".to_string(), "Post".to_string()]
        } else {
            vec!["Msg".to_string()]
        };
        w.upsert_node_with_labels(labels, id, &record(props))
            .unwrap();
        messages.push(id);
    }
    let mut edges: Vec<(&str, NodeId, NodeId)> = Vec::new();
    for _ in 0..people * 3 {
        let a = persons[rng.below(people as u64) as usize];
        let b = persons[rng.below(people as u64) as usize];
        if a != b {
            edges.push(("KNOWS", a, b));
        }
    }
    for &m in &messages {
        // A few prolific creators: many ties among one creator's messages.
        let p = if rng.chance(40) {
            persons[rng.below(3) as usize]
        } else {
            persons[rng.below(people as u64) as usize]
        };
        edges.push(("C", m, p));
        for _ in 0..rng.below(3) {
            edges.push(("TAGGED", m, tags[rng.below(4) as usize]));
        }
    }
    let split = edges.len() * 2 / 3;
    for (t, s, d) in &edges[..split] {
        w.upsert_edge(*t, *s, *d, &EdgeWriteRecord::default())
            .unwrap();
    }
    w.commit_batch().await.unwrap();
    // Declared columns on even seeds, schemaless properties on odd ones.
    w.flush(if seed.is_multiple_of(2) {
        schema()
    } else {
        Schema::empty()
    })
    .await
    .unwrap();
    // Rewrite some messages into a second SST: newer versions win.
    for (i, &m) in messages.iter().enumerate() {
        if i % 9 == 4 {
            let props = vec![
                ("mid", CoreValue::I64(5000 + i as i64)),
                ("date", CoreValue::I64(rng.below(9) as i64)),
            ];
            w.upsert_node_with_labels(["Msg".to_string()], m, &record(props))
                .unwrap();
        }
    }
    w.commit_batch().await.unwrap();
    w.flush(if seed.is_multiple_of(2) {
        schema()
    } else {
        Schema::empty()
    })
    .await
    .unwrap();
    for (t, s, d) in &edges[split..] {
        w.upsert_edge(*t, *s, *d, &EdgeWriteRecord::default())
            .unwrap();
    }
    for (t, s, d) in edges.iter().skip(5).step_by(17) {
        w.tombstone_edge(*t, *s, *d).unwrap();
    }
    if rng.chance(50) {
        let victim = messages[rng.below(msgs as u64) as usize];
        w.tombstone_node("Msg", victim).unwrap();
    }
    w.commit_batch().await.unwrap();
    Graph { writer: w }
}

fn render(v: &RuntimeValue) -> String {
    match v {
        RuntimeValue::Node(n) => {
            let props: Vec<String> = n
                .properties
                .iter()
                .map(|(k, v)| format!("{k}:{}", render(v)))
                .collect();
            format!(
                "N({:?};{:?};{})",
                n.id,
                n.labels.iter().collect::<Vec<_>>(),
                props.join(",")
            )
        }
        RuntimeValue::List(xs) => {
            format!("[{}]", xs.iter().map(render).collect::<Vec<_>>().join(","))
        }
        RuntimeValue::Float(f) => format!("{f:?}"),
        other => format!("{other:?}"),
    }
}

fn rows_text(rows: &[Row]) -> Vec<String> {
    rows.iter()
        .map(|r| {
            r.bindings
                .iter()
                .map(|(k, v)| format!("{k}={}", render(v)))
                .collect::<Vec<_>>()
                .join(",")
        })
        .collect()
}

fn plan_of(q: &str) -> LogicalPlan {
    optimize(
        lower(&parse(q).unwrap_or_else(|e| panic!("parse `{q}`: {e:?}"))).unwrap(),
        &StatsCatalog::empty(),
    )
}

fn params() -> Params {
    let mut p = Params::new();
    p.insert("max".into(), RuntimeValue::Integer(6));
    p.insert("lo".into(), RuntimeValue::Integer(2));
    p.insert("k".into(), RuntimeValue::Integer(1));
    p
}

async fn run(g: &Graph, q: &str, on: bool) -> Result<Vec<Row>, String> {
    let _route = Route::set(on);
    let plan = plan_of(q);
    let snapshot = g.writer.snapshot();
    execute_with_limits(&plan, &snapshot, &params(), None, None)
        .await
        .map_err(|e| e.to_string())
}

const QUERIES: &[&str] = &[
    // A filter and sort keys on the endpoint (late binding of the k kept).
    "MATCH (p:Person)<-[:C]-(m:Msg) WHERE m.date < $max \
     RETURN p.name AS n, m.mid AS mid, coalesce(m.text, m.name) AS t, m.date AS d \
     ORDER BY d DESC, mid ASC LIMIT 7",
    "MATCH (r:Person {k: $k})-[:KNOWS*1..2]-(f:Person) WHERE NOT f = r \
     WITH collect(DISTINCT f) AS fs UNWIND fs AS f \
     MATCH (f)<-[:C]-(m:Msg) WHERE m.date < $max \
     RETURN f.name AS n, m.mid AS mid, coalesce(m.text, m.name) AS t \
     ORDER BY m.date DESC, m.mid ASC LIMIT 6",
    "MATCH (a:Person {k: $k})-[:KNOWS]-(f:Person)<-[:C]-(m:Msg) WHERE m.date <= $max \
     RETURN f.name AS n, m.mid AS mid, m.text AS t \
     ORDER BY m.date DESC, toInteger(m.mid) ASC LIMIT 5",
    // Plain projections of endpoint properties, with and without order.
    "MATCH (p:Person)<-[:C]-(m:Msg) RETURN p.mid AS pm, m.mid AS mid, m.score AS s, m.nope AS x \
     ORDER BY pm, mid",
    "MATCH (p:Person)<-[:C]-(m) RETURN m.mid AS mid, m.date AS d ORDER BY mid, d",
    "MATCH (p:Person)<-[:C]-(m:Post) RETURN m.mid AS mid, m.text AS t ORDER BY mid, t",
    "MATCH (p:Person)<-[:C]-(m:Msg:Post) WHERE m.date > 1 RETURN m.mid AS mid ORDER BY mid",
    "MATCH (p:Person)<-[:C]-(m:Msg) RETURN labels(m) AS l, m.mid AS mid ORDER BY mid, l",
    "MATCH (p:Person)<-[:C]-(m:Msg) WITH m WHERE m:Post RETURN m.mid AS mid ORDER BY mid",
    "MATCH (p:Person) OPTIONAL MATCH (p)<-[:C]-(m:Msg) \
     RETURN p.mid AS pm, m.mid AS mm, m.text AS t ORDER BY pm, mm, t",
    "MATCH (m:Msg)-[:C]->(p:Person) WHERE p.name STARTS WITH 'p' \
     RETURN m.mid AS mid, p.name AS n ORDER BY mid, n",
    "MATCH (p:Person)-[:KNOWS]-(q:Person) RETURN q.name AS n, count(*) AS c ORDER BY n",
    // Aggregates over endpoint properties.
    "MATCH (f:Person)<-[:C]-(m:Msg)-[:TAGGED]->(t:Tag) \
     RETURN f.mid AS fm, collect(m.mid) AS ms, count(*) AS c ORDER BY fm",
    "MATCH (f:Person)<-[:C]-(m:Msg) WITH f, m.date AS d RETURN count(d) AS c, sum(d) AS s",
    "MATCH (a:Person {k: $k})-[:KNOWS]-(f:Person) WITH DISTINCT f \
     MATCH (f)<-[:C]-(m:Msg), (m)-[:TAGGED]->(t:Tag) WHERE m.date >= $lo \
     WITH f, CASE WHEN t.name = 'a' THEN 1 ELSE 0 END AS x \
     WITH f, sum(x) AS sx RETURN f.mid AS fm, sx ORDER BY sx DESC, fm LIMIT 10",
    // The whole node: not projected.
    "MATCH (p:Person {k: $k})<-[:C]-(m:Msg) RETURN m ORDER BY m.mid",
];

#[tokio::test]
async fn projected_endpoint_reads_match_whole_reads() {
    let _guard = serial();
    let (served_before, _) = projected_read_counts();
    for seed in 0..24u64 {
        let g = graph(
            seed,
            12 + (seed as usize % 20),
            60 + (seed as usize * 7) % 120,
        )
        .await;
        for q in QUERIES {
            let off = run(&g, q, false).await;
            let on = run(&g, q, true).await;
            match (&off, &on) {
                (Ok(off), Ok(on)) => assert_eq!(
                    rows_text(on),
                    rows_text(off),
                    "seed {seed}: projected rows differ for\n  {q}\nplan:\n{}",
                    namidb_query::explain(&plan_of(q))
                ),
                _ => panic!("seed {seed}: `{q}`: off {off:?} on {on:?}"),
            }
        }
    }
    let (served_after, _) = projected_read_counts();
    assert!(
        served_after > served_before,
        "the projected route was never taken"
    );
}

/// Restores the shared-endpoint-values setting when dropped.
struct Shared;

impl Shared {
    fn set(on: bool) -> Self {
        namidb_query::exec::walker::set_shared_endpoint_values_for_tests(Some(on));
        Shared
    }
}

impl Drop for Shared {
    fn drop(&mut self) {
        namidb_query::exec::walker::set_shared_endpoint_values_for_tests(None);
    }
}

/// 3.7 `NAMIDB_SHARED_ENDPOINT_VALUES`: a projected hop hands every row a
/// shared value built once per endpoint; the rows are the ones each row's
/// own value gave.
#[tokio::test]
async fn shared_endpoint_values_match_per_row_values() {
    let _guard = serial();
    let before = namidb_query::exec::walker::shared_endpoint_value_batches();
    for seed in 0..16u64 {
        let g = graph(
            seed,
            10 + (seed as usize % 17),
            50 + (seed as usize * 11) % 140,
        )
        .await;
        for q in QUERIES {
            let off = {
                let _shared = Shared::set(false);
                run(&g, q, true).await
            };
            let on = {
                let _shared = Shared::set(true);
                run(&g, q, true).await
            };
            match (&off, &on) {
                (Ok(off), Ok(on)) => assert_eq!(
                    rows_text(on),
                    rows_text(off),
                    "seed {seed}: shared endpoint values differ for\n  {q}"
                ),
                _ => panic!("seed {seed}: `{q}`: off {off:?} on {on:?}"),
            }
        }
    }
    assert!(
        namidb_query::exec::walker::shared_endpoint_value_batches() > before,
        "no endpoint batch was answered with shared values"
    );
}

#[tokio::test]
async fn the_route_is_taken_only_for_projected_endpoints() {
    let _guard = serial();
    let g = graph(8, 20, 150).await;
    let cases: &[(&str, bool)] = &[(QUERIES[0], true), (QUERIES[3], true), (QUERIES[15], false)];
    for (q, taken) in cases {
        let (before, _) = projected_read_counts();
        run(&g, q, true).await.unwrap();
        let (after, _) = projected_read_counts();
        assert_eq!(
            after > before,
            *taken,
            "{q}\nplan:\n{}",
            namidb_query::explain(&plan_of(q))
        );
        let (before, fallbacks) = projected_read_counts();
        run(&g, q, false).await.unwrap();
        assert_eq!(
            projected_read_counts(),
            (before, fallbacks),
            "switched off: {q}"
        );
    }
}

/// Shapes the endpoint-filter pushdown and the variable-length projected
/// route reach (3.7): a filter on the endpoint's own properties right after
/// a streamed hop, between two hops, in a fused aggregate, with nulls and
/// missing values, beside filters that read other bindings (not pushed), an
/// OPTIONAL hop (not pushed), a filter that raises an error, and
/// variable-length hops binding projected endpoints.
const PREFILTER_QUERIES: &[&str] = &[
    "MATCH (a:Person {k: $k})-[:KNOWS]-(f:Person) WITH DISTINCT f \
     MATCH (f)<-[:C]-(m), (m)-[:TAGGED]->(t:Tag) WHERE $max > m.date >= $lo \
     WITH f, CASE WHEN t.name = 'a' THEN 1 ELSE 0 END AS x \
     WITH f, sum(x) AS sx RETURN f.mid AS fm, sx ORDER BY sx DESC, fm LIMIT 10",
    "MATCH (f:Person)<-[:C]-(m:Msg)-[:TAGGED]->(t:Tag) WHERE m.date IN [1, 3, 5] \
     RETURN f.mid AS fm, collect(m.mid) AS ms, count(*) AS c ORDER BY fm",
    "MATCH (f:Person)<-[:C]-(m:Msg) WHERE m.date >= $lo AND m.score < 2.0 \
     RETURN f.mid AS fm, count(m) AS c, sum(m.date) AS s ORDER BY fm",
    "MATCH (f:Person)<-[:C]-(m:Msg) WHERE m.date IS NULL OR m.text STARTS WITH 't1' \
     RETURN f.mid AS fm, count(*) AS c ORDER BY fm",
    "MATCH (f:Person)<-[:C]-(m:Msg) WHERE m.mid > f.mid + 1000 \
     RETURN f.mid AS fm, count(*) AS c ORDER BY fm",
    "MATCH (f:Person)<-[:C]-(m:Msg) WHERE m.date < $max WITH f, m WHERE m.mid % 2 = 0 \
     RETURN f.mid AS fm, collect(m.mid) AS ms ORDER BY fm",
    "MATCH (f:Person) OPTIONAL MATCH (f)<-[:C]-(m:Msg) WHERE m.date > $lo \
     RETURN f.mid AS fm, count(m) AS c ORDER BY fm",
    "MATCH (p:Person)<-[:C]-(m:Msg) WHERE toInteger(m.date) * 2 >= $lo \
     RETURN m.mid AS mid, m.date AS d ORDER BY d DESC, mid LIMIT 9",
    "MATCH (p:Person)<-[:C]-(m:Msg) WHERE m.mid / (m.date - m.date) > 1 RETURN count(*) AS c",
    "MATCH (r:Person {k: $k})-[:KNOWS*1..2]-(f:Person) WHERE NOT f = r \
     RETURN f.mid AS fm, f.name AS n ORDER BY fm, n",
    "MATCH (r:Person {k: $k})-[:KNOWS*1..3]->(f) RETURN f.mid AS fm, count(*) AS c ORDER BY fm",
    "MATCH (r:Person {k: $k})-[:KNOWS*1..2]-(f:Person)<-[:C]-(m:Msg) WHERE m.date < $max \
     RETURN f.mid AS fm, count(m) AS c ORDER BY fm",
    "MATCH p = (r:Person {k: $k})-[:KNOWS*1..2]-(f:Person) RETURN f.mid AS fm, length(p) AS l \
     ORDER BY fm, l",
    // A streamed top-k whose keys read only the endpoint: its running cut
    // goes to the read (ties on the date, NaN and missing scores).
    "MATCH (r:Person {k: $k})-[:KNOWS]-(f:Person) WITH DISTINCT f \
     MATCH (f)<-[:C]-(m:Msg) RETURN f.mid AS fm, m.mid AS mid \
     ORDER BY m.date DESC, m.score ASC LIMIT 7",
    "MATCH (r:Person {k: $k})-[:KNOWS*1..2]-(f:Person) WITH collect(DISTINCT f) AS fs \
     UNWIND fs AS f MATCH (f)<-[:C]-(m:Msg) WHERE m.date < $max \
     RETURN f.mid AS fm, m.mid AS mid, m.text AS t \
     ORDER BY m.date DESC, m.mid ASC SKIP 3 LIMIT 4",
    "MATCH (p:Person)<-[:C]-(m:Msg) RETURN p.mid AS pm, m.mid AS mid \
     ORDER BY m.score DESC, m.date LIMIT 5",
];

/// Restores the pushdown and variable-length switches when dropped.
struct Pushdown;

impl Pushdown {
    fn set(on: bool) -> Self {
        set_endpoint_prefilter_for_tests(Some(on));
        set_projected_var_length_for_tests(Some(on));
        Pushdown
    }
}

impl Drop for Pushdown {
    fn drop(&mut self) {
        set_endpoint_prefilter_for_tests(None);
        set_projected_var_length_for_tests(None);
    }
}

#[tokio::test]
async fn endpoint_filters_on_pages_and_projected_levels_match_whole_reads() {
    let _guard = serial();
    let filtered_before = projected_read_filtered();
    for seed in 0..16u64 {
        let g = graph(
            seed,
            12 + (seed as usize % 20),
            60 + (seed as usize * 7) % 120,
        )
        .await;
        for q in PREFILTER_QUERIES.iter().chain(QUERIES) {
            let base = {
                let _pushdown = Pushdown::set(false);
                run(&g, q, false).await
            };
            for pushdown in [false, true] {
                let _pushdown = Pushdown::set(pushdown);
                let on = run(&g, q, true).await;
                match (&base, &on) {
                    (Ok(base), Ok(on)) => assert_eq!(
                        rows_text(on),
                        rows_text(base),
                        "seed {seed} pushdown {pushdown}: rows differ for\n  {q}\nplan:\n{}",
                        namidb_query::explain(&plan_of(q))
                    ),
                    // The same error either way.
                    (Err(base), Err(on)) => assert_eq!(base, on, "{q}"),
                    _ => panic!("seed {seed}: `{q}`: whole {base:?} pushdown {on:?}"),
                }
            }
        }
    }
    assert!(
        projected_read_filtered() > filtered_before,
        "no endpoint was ever dropped on the pages"
    );
}

/// The levels of a variable-length expansion read their endpoints through
/// the projected route as views, also with shared endpoint values on: a
/// level walks through endpoints of any label, so the single hop's shared
/// row values (which reject other labels) must not answer it. When they
/// did, every traversed endpoint fell back to a point read of its own.
#[tokio::test]
async fn projected_levels_take_views_with_shared_endpoint_values_on() {
    let _guard = serial();
    let queries = [
        "MATCH (r:Person {k: $k})-[:KNOWS*1..2]-(f:Person) RETURN f.name AS n ORDER BY n",
        "MATCH (r:Person {k: $k})-[:KNOWS*0..3]-(f) RETURN f.mid AS m, count(*) AS c ORDER BY m",
        "MATCH (m:Msg)-[:C*1..2]->(p:Person) RETURN p.name AS n, count(*) AS c ORDER BY n",
    ];
    for seed in 0..6u64 {
        let g = graph(seed, 14 + seed as usize, 80 + seed as usize * 13).await;
        for q in queries {
            let mut runs = Vec::new();
            for shared in [false, true] {
                let _shared = Shared::set(shared);
                let _pushdown = Pushdown::set(true);
                let before = namidb_query::exec::graph_routes::thread_expand_hydrated_ids();
                let rows = run(&g, q, true).await.expect(q);
                let hydrated =
                    namidb_query::exec::graph_routes::thread_expand_hydrated_ids() - before;
                runs.push((rows_text(&rows), hydrated));
            }
            assert_eq!(runs[0].0, runs[1].0, "seed {seed}: rows differ for {q}");
            assert_eq!(
                runs[0].1, runs[1].1,
                "seed {seed}: shared endpoint values changed the endpoint reads of {q}"
            );
        }
    }
}
