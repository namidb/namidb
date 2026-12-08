//! Streamed expansions under a top-k or an aggregate (3.7): every query runs
//! with the pipeline on and off (`NAMIDB_STREAM_PIPE`, flipped per thread)
//! on randomised graphs, and the rows must be identical, in order: ties and
//! nulls (and NaN) in the sort keys, SKIP and LIMIT, DISTINCT, OPTIONAL,
//! relationship bindings, chained expansions and aggregates. Plus the
//! routes taken, and the row cap: an expansion larger than the cap answers
//! its top-k when streamed, and a result larger than the cap is still
//! refused.

// Tests serialise on a process-wide std mutex (they share the switch and
// the route counters) and each runs on its own current-thread runtime.
#![allow(clippy::await_holding_lock)]

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex, MutexGuard};

use namidb_core::id::{NamespaceId, NodeId};
use namidb_core::schema::{DataType, LabelDef, PropertyDef, Schema, SchemaBuilder};
use namidb_core::value::Value as CoreValue;
use namidb_query::exec::stream_pipe::{set_stream_pipe_for_tests, stream_pipe_counts};
use namidb_query::{
    execute_with_limits, lower, optimize, parse, LogicalPlan, Params, Row, RuntimeValue,
    StatsCatalog,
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
struct Pipe;

impl Pipe {
    fn set(on: bool) -> Self {
        set_stream_pipe_for_tests(Some(on));
        Pipe
    }
}

impl Drop for Pipe {
    fn drop(&mut self) {
        set_stream_pipe_for_tests(None);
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
        NamespaceId::new(format!("pipe-{seed}-{people}-{msgs}")).unwrap(),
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
        w.upsert_node_with_labels(["Msg".to_string()], id, &record(props))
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
    w.flush(schema()).await.unwrap();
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

async fn run(g: &Graph, q: &str, on: bool, row_cap: Option<usize>) -> Result<Vec<Row>, String> {
    let _pipe = Pipe::set(on);
    let plan = plan_of(q);
    let snapshot = g.writer.snapshot();
    execute_with_limits(&plan, &snapshot, &params(), None, row_cap)
        .await
        .map_err(|e| e.to_string())
}

const TOPN: &[&str] = &[
    // A filter and keys on the endpoint, its text returned.
    "MATCH (p:Person)<-[:C]-(m:Msg) WHERE m.date < $max \
     RETURN p.name AS n, m.mid AS mid, coalesce(m.text, m.name) AS t, m.date AS d \
     ORDER BY d DESC, mid ASC LIMIT 7",
    "MATCH (p:Person)<-[:C]-(m:Msg) RETURN m ORDER BY m.date DESC LIMIT 5",
    "MATCH (p:Person)<-[:C]-(m:Msg) RETURN p, m ORDER BY m.date SKIP 3 LIMIT 4",
    "MATCH (p:Person)<-[:C]-(m:Msg) RETURN m.mid AS mid, m.score AS s \
     ORDER BY m.score DESC, m.mid LIMIT 9",
    "MATCH (p:Person)<-[:C]-(m:Msg) RETURN m.mid AS mid, m.score AS s \
     ORDER BY m.score ASC LIMIT 9",
    "MATCH (r:Person {k: $k})-[:KNOWS*1..2]-(f:Person) WHERE NOT f = r \
     WITH collect(DISTINCT f) AS fs UNWIND fs AS f \
     MATCH (f)<-[:C]-(m:Msg) WHERE m.date < $max \
     RETURN f.name AS n, m.mid AS mid, coalesce(m.text, m.name) AS t \
     ORDER BY m.date DESC, m.mid ASC LIMIT 6",
    "MATCH (a:Person {k: $k})-[:KNOWS]-(f:Person)<-[:C]-(m:Msg) WHERE m.date <= $max \
     RETURN f.name AS n, m.mid AS mid, m.text AS t \
     ORDER BY m.date DESC, toInteger(m.mid) ASC LIMIT 5",
    "MATCH (p:Person)<-[:C]-(m:Msg) RETURN DISTINCT m.date AS d ORDER BY d DESC LIMIT 3",
    "MATCH (p:Person) OPTIONAL MATCH (p)<-[:C]-(m:Msg) \
     RETURN p.mid AS pm, m.mid AS mm, m.text AS t ORDER BY m.date DESC, pm LIMIT 8",
    "MATCH (p:Person)<-[:C]-(m:Msg) WHERE id(m) IS NOT NULL \
     RETURN m.mid AS mid ORDER BY m.date, mid LIMIT 4",
    // Keys that do not read the endpoint: it is bound late from a stub.
    "MATCH (m:Msg)-[:C]->(p:Person) RETURN p.name AS n, p.mid AS pm, m.mid AS mid \
     ORDER BY m.date DESC, m.mid LIMIT 5",
    // A relationship binding and a chain through a second hop.
    "MATCH (p:Person)<-[c:C]-(m:Msg)-[:TAGGED]->(t:Tag) WHERE m.date >= $lo \
     RETURN p.mid AS pm, t.name AS tn, m.mid AS mid, c IS NULL AS cn \
     ORDER BY tn DESC, m.date, mid LIMIT 10",
    // A projection between the expansion and the top-k.
    "MATCH (p:Person)<-[:C]-(m:Msg) WITH p, m, m.date * 2 AS dd WHERE dd > 3 \
     RETURN p.mid AS pm, dd, m.text AS t ORDER BY dd DESC, pm LIMIT 6",
    "MATCH (p:Person)<-[:C]-(m:Msg) RETURN m.mid AS mid ORDER BY m.date DESC LIMIT 0",
    "MATCH (p:Person)<-[:C]-(m:Msg) RETURN m.mid AS mid ORDER BY m.date DESC SKIP 1000 LIMIT 5",
];

const AGGREGATES: &[&str] = &[
    // Chained hops, a projection, then the aggregate.
    "MATCH (a:Person {k: $k})-[:KNOWS]-(f:Person) WITH DISTINCT f \
     MATCH (f)<-[:C]-(m:Msg), (m)-[:TAGGED]->(t:Tag) WHERE m.date >= $lo \
     WITH f, CASE WHEN t.name = 'a' THEN 1 ELSE 0 END AS x, \
          CASE WHEN t.name = 'b' THEN 1 ELSE 0 END AS y \
     WITH f, sum(x) AS sx, sum(y) AS sy WHERE sx > 0 OR sy > 0 \
     RETURN f.mid AS fm, sx, sy, sx + sy AS s ORDER BY s DESC, fm LIMIT 10",
    "MATCH (f:Person)<-[:C]-(m:Msg)-[:TAGGED]->(t:Tag) \
     RETURN f.mid AS fm, collect(m.mid) AS ms, count(*) AS c",
    "MATCH (f:Person)<-[:C]-(m:Msg)-[:TAGGED]->(t:Tag) WITH f, t, m.score AS s \
     RETURN t.name AS tn, avg(s) AS a, min(s) AS lo, max(s) AS hi, sum(s) AS su",
    "MATCH (f:Person)<-[r:C]-(m:Msg)-[:TAGGED]->(t:Tag) \
     RETURN t.name AS tn, count(r) AS c, count(DISTINCT f) AS df",
    // Two hops to the same label, distinct relationships.
    "MATCH (f:Person)<-[:C]-(m:Msg)-[:TAGGED]->(t:Tag {name: 'a'}), (m)-[:TAGGED]->(tag:Tag) \
     WHERE NOT t = tag RETURN tag.name AS tn, count(m) AS c ORDER BY c DESC, tn",
    "MATCH (f:Person)<-[:C]-(m:Msg) WITH f, m.date AS d RETURN count(d) AS c, sum(d) AS s",
];

async fn compare(g: &Graph, seed: u64, queries: &[&str]) {
    for q in queries {
        let off = run(g, q, false, None).await;
        let on = run(g, q, true, None).await;
        match (&off, &on) {
            (Ok(off), Ok(on)) => assert_eq!(
                rows_text(on),
                rows_text(off),
                "seed {seed}: streamed rows differ for\n  {q}\nplan:\n{}",
                namidb_query::explain(&plan_of(q))
            ),
            _ => panic!("seed {seed}: `{q}`: off {off:?} on {on:?}"),
        }
    }
}

#[tokio::test]
async fn streamed_topn_matches_materialised() {
    let _guard = serial();
    for seed in 0..30u64 {
        let g = graph(
            seed,
            12 + (seed as usize % 20),
            60 + (seed as usize * 7) % 120,
        )
        .await;
        compare(&g, seed, TOPN).await;
    }
}

#[tokio::test]
async fn streamed_aggregate_matches_materialised() {
    let _guard = serial();
    for seed in 0..30u64 {
        let g = graph(
            seed,
            12 + (seed as usize % 20),
            60 + (seed as usize * 7) % 120,
        )
        .await;
        compare(&g, seed, AGGREGATES).await;
    }
}

#[tokio::test]
async fn the_streamed_routes_are_taken() {
    let _guard = serial();
    let g = graph(7, 20, 150).await;
    let cases: &[(&str, (u64, u64, u64))] = &[
        (TOPN[0], (1, 1, 0)),
        (TOPN[5], (1, 1, 0)),
        (TOPN[6], (1, 1, 0)),
        // `id(m)` reads the endpoint whole: streamed, not bound late.
        (TOPN[9], (1, 0, 0)),
        (TOPN[12], (1, 0, 0)),
        (AGGREGATES[0], (0, 0, 1)),
    ];
    // 3.7: with it on, the columnar route (`exec::col_agg`) answers the
    // aggregate first.
    namidb_query::exec::col_agg::set_columnar_aggregate_for_tests(Some(false));
    for (q, (topn, late, agg)) in cases {
        let before = stream_pipe_counts();
        run(&g, q, true, None).await.unwrap();
        let after = stream_pipe_counts();
        assert_eq!(
            (after.0 - before.0, after.1 - before.1, after.2 - before.2),
            (*topn, *late, *agg),
            "{q}\nplan:\n{}",
            namidb_query::explain(&plan_of(q))
        );
        let before = stream_pipe_counts();
        run(&g, q, false, None).await.unwrap();
        assert_eq!(stream_pipe_counts(), before, "switched off: {q}");
    }
    namidb_query::exec::col_agg::set_columnar_aggregate_for_tests(None);
}

#[tokio::test]
async fn an_expansion_over_the_row_cap_answers_its_top_k() {
    let _guard = serial();
    // Person 0 created some 190 of the 1,000 messages.
    let g = graph(3, 10, 1000).await;
    let cap = Some(100);
    for q in [
        "MATCH (p:Person {mid: 0})<-[:C]-(m:Msg) WHERE m.date < $max \
         RETURN m.mid AS mid, m.text AS t ORDER BY m.date DESC, mid LIMIT 5",
        "MATCH (p:Person {mid: 0})<-[:C]-(m:Msg)-[:TAGGED]->(t:Tag) \
         RETURN m.mid AS mid, t.name AS tn ORDER BY tn, m.date, mid LIMIT 5",
        "MATCH (p:Person {mid: 0})<-[:C]-(m:Msg)-[:TAGGED]->(t:Tag) WITH t, m.date AS d \
         RETURN t.name AS tn, count(d) AS c, sum(d) AS s",
    ] {
        let off = run(&g, q, false, cap).await;
        assert!(
            off.as_ref().err().is_some_and(|e| e.contains("row cap")),
            "materialised `{q}` should hit the row cap: {off:?}"
        );
        let on = run(&g, q, true, cap).await.unwrap_or_else(|e| {
            panic!(
                "streamed `{q}`: {e}\n{}",
                namidb_query::explain(&plan_of(q))
            )
        });
        let full = run(&g, q, false, None).await.unwrap();
        assert_eq!(rows_text(&on), rows_text(&full), "{q}");
    }
    // A result larger than the cap is still refused.
    let q = "MATCH (p:Person {mid: 0})<-[:C]-(m:Msg) RETURN m.mid AS mid ORDER BY m.date LIMIT 150";
    let on = run(&g, q, true, cap).await;
    assert!(
        on.as_ref().err().is_some_and(|e| e.contains("row cap")),
        "a 150-row result over a 100-row cap: {on:?}"
    );
    // So is a window whose SKIP keeps more rows than the cap in the heap,
    // as the materialising path refuses it, over one hop and over two.
    for q in [
        "MATCH (p:Person {mid: 0})<-[:C]-(m:Msg) RETURN m.mid AS mid ORDER BY m.date SKIP 120 LIMIT 3",
        "MATCH (p:Person {mid: 0})<-[:C]-(m:Msg)-[:TAGGED]->(t:Tag) \
         RETURN m.mid AS mid ORDER BY m.date, mid SKIP 120 LIMIT 3",
    ] {
        let on = run(&g, q, true, cap).await;
        assert!(
            on.as_ref().err().is_some_and(|e| e.contains("row cap")),
            "a SKIP 120 window over a 100-row cap: `{q}` {on:?}"
        );
        assert_eq!(
            rows_text(&run(&g, q, true, None).await.unwrap()),
            rows_text(&run(&g, q, false, None).await.unwrap()),
            "{q}"
        );
    }
}
