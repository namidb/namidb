//! Late work under a top-k over expansions (3.7, `exec::late_expand`):
//! the outermost Expand of a streamed top-k fed in chunks under the heap's
//! cut (`NAMIDB_LATE_EXPAND_TOPN`), and a top-k ranked below a trailing
//! Expand whose keys it does not read (`NAMIDB_TOPN_BELOW_EXPAND`). Every
//! query runs with both routes on and off, with the streamed pipeline on
//! and off, on randomised graphs (part flushed, part in the memtable,
//! updates and deletes after the flush), and the rows must be identical,
//! in order: ties across input rows, SKIP and LIMIT 0, null, NaN and
//! missing keys, mixed directions and mixed key types, and hops that
//! give an input row no, one or several rows. Plus the routes taken and
//! the EXPLAIN line of the rule.

// Tests serialise on a process-wide std mutex (they share the switches and
// the route counters) and each runs on its own current-thread runtime.
#![allow(clippy::await_holding_lock)]

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex, MutexGuard};

use namidb_core::id::{NamespaceId, NodeId};
use namidb_core::schema::{DataType, LabelDef, PropertyDef, Schema, SchemaBuilder};
use namidb_core::value::Value as CoreValue;
use namidb_query::exec::late_expand::{late_expand_counts, set_cut_chunks_for_tests};
use namidb_query::exec::stream_pipe::set_stream_pipe_for_tests;
use namidb_query::optimize::topn_below_expand::set_enabled_for_tests as set_below_for_tests;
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

/// The switches of one run; restores the process settings when dropped.
struct Switches;

impl Switches {
    fn set(pipe: bool, chunks: bool, below: bool) -> Self {
        set_stream_pipe_for_tests(Some(pipe));
        set_cut_chunks_for_tests(Some(chunks));
        set_below_for_tests(Some(below));
        Switches
    }
}

impl Drop for Switches {
    fn drop(&mut self) {
        set_stream_pipe_for_tests(None);
        set_cut_chunks_for_tests(None);
        set_below_for_tests(None);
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

fn msg_props(rng: &mut Rng, i: usize, msgs: usize) -> Vec<(&'static str, CoreValue)> {
    let mut props = vec![("mid", CoreValue::I64(1000 + rng.below(msgs as u64) as i64))];
    if !rng.chance(12) {
        props.push(("date", CoreValue::I64(rng.below(9) as i64)));
    }
    match rng.below(10) {
        0 => props.push(("score", CoreValue::F64(f64::NAN))),
        1 => {}
        _ => props.push(("score", CoreValue::F64((rng.below(5) as f64) / 2.0))),
    }
    // A key of mixed types: an integer, a string or nothing.
    match rng.below(4) {
        0 => props.push(("mix", CoreValue::I64(rng.below(4) as i64))),
        1 => props.push(("mix", CoreValue::Str(format!("s{}", rng.below(3))))),
        2 => props.push(("mix", CoreValue::F64(rng.below(3) as f64))),
        _ => {}
    }
    if rng.chance(70) {
        props.push(("text", CoreValue::Str(format!("t{i}-{}", "x".repeat(40)))));
    } else {
        props.push(("name", CoreValue::Str(format!("n{i}"))));
    }
    props
}

/// People who know each other, messages created by them (dates with many
/// ties, some missing; scores with NaN; a key of mixed types), replies
/// between messages, tags on some messages (none, one or several). Part
/// flushed, part in the memtable; after the flush some messages are
/// rewritten, some deleted and a person is deleted.
async fn graph(seed: u64, people: usize, msgs: usize) -> Graph {
    let mut rng = Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1);
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let paths = NamespacePaths::new(
        "tenants",
        NamespaceId::new(format!("late-{seed}-{people}-{msgs}")).unwrap(),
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
        let props = msg_props(&mut rng, i, msgs);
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
    for (i, &m) in messages.iter().enumerate() {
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
        if i > 0 && rng.chance(60) {
            edges.push(("REPLY", m, messages[rng.below(i as u64) as usize]));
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
    // Newer versions in the memtable win over the flushed ones.
    for (i, &m) in messages.iter().enumerate().skip(3).step_by(11) {
        let props = msg_props(&mut rng, i, msgs);
        w.upsert_node_with_labels(["Msg".to_string()], m, &record(props))
            .unwrap();
    }
    for &m in messages.iter().skip(7).step_by(29) {
        w.tombstone_node("Msg", m).unwrap();
    }
    if rng.chance(50) {
        let victim = persons[rng.below(people as u64) as usize];
        w.tombstone_node("Person", victim).unwrap();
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
    p.insert("n".into(), RuntimeValue::Integer(4));
    p
}

async fn run(
    g: &Graph,
    q: &str,
    pipe: bool,
    late: bool,
    row_cap: Option<usize>,
) -> Result<Vec<Row>, String> {
    let _switches = Switches::set(pipe, late, late);
    let plan = plan_of(q);
    let snapshot = g.writer.snapshot();
    execute_with_limits(&plan, &snapshot, &params(), None, row_cap)
        .await
        .map_err(|e| e.to_string())
}

/// Top-ks over a chain whose outermost endpoint carries the keys (the cut
/// route, many input rows into the last hop).
const CUT: &[&str] = &[
    "MATCH (a:Person)-[:KNOWS]-(f:Person)<-[:C]-(m:Msg) WHERE m.date <= $max \
     RETURN f.mid AS fm, m.mid AS mid, m.text AS t, m.date AS d \
     ORDER BY d DESC, toInteger(mid) ASC LIMIT 5",
    "MATCH (a:Person)-[:KNOWS]-(f:Person)<-[:C]-(m:Msg) WHERE m.date < $max \
     RETURN f.name AS n, m.mid AS mid, coalesce(m.text, m.name) AS t \
     ORDER BY m.date DESC, m.mid ASC SKIP 3 LIMIT 4",
    "MATCH (a:Person)-[:KNOWS]-(f:Person)<-[:C]-(m:Msg) WHERE m.date >= $lo \
     RETURN m.mid AS mid, m.score AS s ORDER BY m.score DESC, m.mid LIMIT 9",
    "MATCH (a:Person)-[:KNOWS]-(f:Person)<-[:C]-(m:Msg) WHERE m.mid > 0 \
     RETURN m.mid AS mid, m.mix AS x ORDER BY m.mix, m.mid DESC LIMIT 7",
    "MATCH (r:Person {k: $k})-[:KNOWS*1..2]-(f:Person) WHERE NOT f = r \
     WITH collect(DISTINCT f) AS fs UNWIND fs AS f \
     MATCH (f)<-[:C]-(m:Msg) WHERE m.date < $max \
     RETURN f.name AS n, m.mid AS mid, coalesce(m.text, m.name) AS t \
     ORDER BY m.date DESC, m.mid ASC LIMIT 6",
    "MATCH (p:Person) WITH p MATCH (p)<-[:C]-(m:Msg) WHERE m.date < $max \
     RETURN p.mid AS pm, m.mid AS mid ORDER BY m.date, m.mid LIMIT 3",
    "MATCH (p:Person) WITH p MATCH (p)<-[:C]-(m:Msg) WHERE m.date < $max \
     RETURN m.mid AS mid ORDER BY m.date DESC LIMIT 0",
    "MATCH (p:Person) WITH p MATCH (p)<-[:C]-(m:Msg) WHERE m.date IS NULL OR m.date > 1 \
     RETURN m.mid AS mid, m.text AS t ORDER BY m.date DESC, m.mid LIMIT 8",
];

/// Top-ks whose keys are bound before a trailing hop.
const BELOW: &[&str] = &[
    // Keys of the message, a hop to its creator (one row per input).
    "MATCH (m:Msg)-[:C]->(p:Person) RETURN p.name AS n, p.mid AS pm, m.mid AS mid \
     ORDER BY m.date DESC, m.mid LIMIT 5",
    "MATCH (m:Msg)-[:C]->(p:Person) RETURN p, m.mid AS mid ORDER BY m.date, m.mid SKIP 4 LIMIT 6",
    "MATCH (m:Msg)-[:C]->(p:Person) RETURN p.mid AS pm, m.mid AS mid ORDER BY m.date LIMIT 0",
    "MATCH (m:Msg)-[:C]->(p:Person) RETURN p.mid AS pm, m.mid AS mid \
     ORDER BY m.score DESC, m.mid ASC LIMIT 7",
    "MATCH (m:Msg)-[:C]->(p:Person) RETURN p.mid AS pm, m.mid AS mid, m.mix AS x \
     ORDER BY m.mix DESC, m.date ASC LIMIT 9",
    // Ties only: every row ranks by its position.
    "MATCH (m:Msg)-[:C]->(p:Person) RETURN p.mid AS pm, m.mid AS mid ORDER BY m.k LIMIT 6",
    // The chain of IC8's shape: replies to a person's messages, then the
    // reply's creator.
    "MATCH (s:Person)<-[:C]-(:Msg)<-[:REPLY]-(c:Msg)-[:C]->(p:Person) \
     RETURN p.mid AS pm, p.name AS pn, c.date AS d, c.mid AS cm, c.text AS t \
     ORDER BY d DESC, cm ASC LIMIT 6",
    "MATCH (s:Person {k: $k})<-[:C]-(:Msg)<-[:REPLY]-(c:Msg)-[:C]->(p:Person) \
     RETURN p.mid AS pm, c.mid AS cm ORDER BY c.date DESC, c.mid ASC SKIP 2 LIMIT 3",
    // A hop that gives an input none, one or several rows (tags), with a
    // relationship binding returned.
    "MATCH (m:Msg)-[r:TAGGED]->(t:Tag) RETURN m.mid AS mid, t.name AS tn, r IS NULL AS rn \
     ORDER BY m.date DESC, m.mid LIMIT 7",
    "MATCH (m:Msg)-[:TAGGED]->(t:Tag) RETURN m.mid AS mid, t.name AS tn \
     ORDER BY m.date, m.mid SKIP 5 LIMIT 40",
    "MATCH (p:Person)<-[:C]-(m:Msg)-[:TAGGED]->(t:Tag) RETURN p.mid AS pm, m.mid AS mid, t.name AS tn \
     ORDER BY p.mid DESC, m.date LIMIT 11",
    // Expands into nothing: ranked once, then left to the plain path.
    "MATCH (m:Msg)-[:C]->(t:Tag) RETURN m.mid AS mid ORDER BY m.date LIMIT 5",
    // Most inputs expand into nothing (replies are rarer than messages).
    "MATCH (m:Msg)<-[:REPLY]-(c:Msg) RETURN m.mid AS mid, c.mid AS cm \
     ORDER BY m.date DESC, m.mid LIMIT $n",
    // OPTIONAL: every input row gives at least one row.
    "MATCH (m:Msg) OPTIONAL MATCH (m)-[:TAGGED]->(t:Tag) \
     RETURN m.mid AS mid, t.name AS tn ORDER BY m.date DESC, m.mid LIMIT 8",
    // Keys that read the hop: the rule does not apply.
    "MATCH (m:Msg)-[:C]->(p:Person) RETURN p.mid AS pm, m.mid AS mid \
     ORDER BY p.mid, m.date LIMIT 5",
    // A key that can fail is not evaluated early: the rule does not apply.
    "MATCH (m:Msg)-[:C]->(p:Person) RETURN p.mid AS pm, m.mid AS mid \
     ORDER BY toInteger(m.mid) DESC LIMIT 5",
];

async fn compare(g: &Graph, seed: u64, queries: &[&str]) {
    for q in queries {
        for pipe in [true, false] {
            let off = run(g, q, pipe, false, None).await;
            let on = run(g, q, pipe, true, None).await;
            match (&off, &on) {
                (Ok(off), Ok(on)) => assert_eq!(
                    rows_text(on),
                    rows_text(off),
                    "seed {seed} (pipe {pipe}): rows differ for\n  {q}\nplan:\n{}",
                    namidb_query::explain(&plan_of(q))
                ),
                _ => panic!("seed {seed}: `{q}`: off {off:?} on {on:?}"),
            }
        }
    }
}

#[tokio::test]
async fn chunked_cut_matches_unchunked() {
    let _guard = serial();
    for seed in 0..24u64 {
        let g = graph(
            seed,
            12 + (seed as usize % 25),
            60 + (seed as usize * 13) % 300,
        )
        .await;
        compare(&g, seed, CUT).await;
    }
}

#[tokio::test]
async fn topn_below_expand_matches_the_full_top_k() {
    let _guard = serial();
    for seed in 0..24u64 {
        let g = graph(
            seed,
            12 + (seed as usize % 25),
            60 + (seed as usize * 13) % 300,
        )
        .await;
        compare(&g, seed, BELOW).await;
    }
}

/// (chunked last hops, top-ks below a hop, re-rankings); `None`: not checked.
type Expected = (Option<u64>, u64, Option<u64>);

#[tokio::test]
async fn the_late_routes_are_taken() {
    let _guard = serial();
    let g = graph(5, 30, 400).await;
    // `None`: not checked.
    let cases: &[(&str, Expected)] = &[
        (CUT[0], (Some(1), 0, Some(0))),
        (CUT[4], (Some(1), 0, Some(0))),
        (BELOW[0], (Some(0), 1, Some(0))),
        (BELOW[6], (None, 1, None)),
        // Nothing to expand into: ranked once, then the plain path.
        (BELOW[11], (Some(0), 1, Some(1))),
        (BELOW[14], (None, 0, Some(0))),
        (BELOW[15], (Some(0), 0, Some(0))),
    ];
    for (q, (chunked, below, reranks)) in cases {
        let before = late_expand_counts();
        run(&g, q, true, true, None).await.unwrap();
        let after = late_expand_counts();
        assert_eq!(
            after.1 - before.1,
            *below,
            "{q}\nplan:\n{}",
            namidb_query::explain(&plan_of(q))
        );
        if let Some(chunked) = chunked {
            assert_eq!(after.0 - before.0, *chunked, "chunked last hops of {q}");
        }
        if let Some(reranks) = reranks {
            assert_eq!(after.2 - before.2, *reranks, "re-rankings of {q}");
        }
        let before = late_expand_counts();
        run(&g, q, true, false, None).await.unwrap();
        assert_eq!(late_expand_counts(), before, "switched off: {q}");
    }
}

#[tokio::test]
async fn explain_names_the_rule() {
    let _guard = serial();
    let g = graph(2, 12, 60).await;
    let snapshot = g.writer.snapshot();
    let notes = |q: &str, on: bool| {
        set_below_for_tests(Some(on));
        let mut out = Vec::new();
        namidb_query::plan::explain::collect_route_notes(&plan_of(q), &snapshot, &mut out);
        set_below_for_tests(None);
        out
    };
    let rule = "# route: TopN below Expand → ranks the rows before the hop to p first";
    assert!(
        notes(BELOW[0], true).iter().any(|l| l == rule),
        "{:?}",
        notes(BELOW[0], true)
    );
    assert!(!notes(BELOW[0], false)
        .iter()
        .any(|l| l.contains("TopN below")));
    assert!(!notes(BELOW[14], true)
        .iter()
        .any(|l| l.contains("TopN below")));
}

#[tokio::test]
async fn the_row_cap_still_applies() {
    let _guard = serial();
    let g = graph(3, 10, 600).await;
    let cap = Some(100);
    // A window larger than the cap is refused on both paths.
    let q = "MATCH (m:Msg)-[:C]->(p:Person) RETURN m.mid AS mid ORDER BY m.date LIMIT 150";
    for late in [false, true] {
        let res = run(&g, q, true, late, cap).await;
        assert!(
            res.as_ref().err().is_some_and(|e| e.contains("row cap")),
            "a 150-row window over a 100-row cap (late {late}): {res:?}"
        );
    }
    // A window within it answers the same.
    let q = "MATCH (m:Msg)-[:C]->(p:Person) RETURN p.mid AS pm, m.mid AS mid ORDER BY m.date, m.mid LIMIT 5";
    assert_eq!(
        rows_text(&run(&g, q, true, true, cap).await.unwrap()),
        rows_text(&run(&g, q, true, false, None).await.unwrap()),
    );
}
