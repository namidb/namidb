//! Columnar expand-to-aggregate (3.7, `exec::col_agg`): every query runs with
//! the route on and off (`NAMIDB_COLUMNAR_AGGREGATE`, flipped per thread) on
//! randomised graphs, and the rows must be identical, in order, or both runs
//! must fail with the same error. The graphs mix flushed and unflushed data:
//! property updates and removals after the flush, explicit nulls, a property
//! that changes type between files, label changes, a second label, deleted
//! nodes and relationships, and a relationship type with parallel
//! relationships (which keeps the row path). Plus the route taken, and the
//! row cap.

// Tests serialise on a process-wide std mutex (they share the switch and the
// route counter) and each runs on its own current-thread runtime.
#![allow(clippy::await_holding_lock)]

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex, MutexGuard};

use namidb_core::id::{NamespaceId, NodeId};
use namidb_core::value::Value as CoreValue;
use namidb_query::cost::StatsCatalog;
use namidb_query::exec::col_agg::{columnar_aggregate_runs, set_columnar_aggregate_for_tests};
use namidb_query::{
    execute_with_limits, execute_write, lower, optimize, parse, LogicalPlan, Params, Row,
    RuntimeValue,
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
struct Switch;

impl Switch {
    fn set(on: bool) -> Self {
        set_columnar_aggregate_for_tests(Some(on));
        Switch
    }
}

impl Drop for Switch {
    fn drop(&mut self) {
        set_columnar_aggregate_for_tests(None);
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

async fn flush(w: &mut WriterSession) {
    let schema = w.snapshot().manifest().manifest.schema.clone();
    w.flush(schema).await.unwrap();
}

async fn write(w: &mut WriterSession, text: &str) {
    let plan = lower(&parse(text).unwrap()).unwrap();
    execute_write(&plan, w, &Params::new())
        .await
        .unwrap_or_else(|e| panic!("{text}: {e}"));
    w.commit_batch().await.unwrap();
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
    if rng.chance(60) {
        props.push(("text", CoreValue::Str(format!("t{i}-{}", "x".repeat(40)))));
    }
    props
}

/// People who know each other, messages created by them, tags on messages.
/// Part flushed, part rewritten after the flush (type changes, nulls,
/// removed properties, label changes), part only in the memtable, some
/// deletes; with `second_flush`, the updates are flushed into a second file
/// and more land in the memtable on top.
async fn graph(seed: u64, people: usize, msgs: usize, second_flush: bool) -> Graph {
    let mut rng = Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1);
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let paths = NamespacePaths::new(
        "tenants",
        NamespaceId::new(format!("colagg-{seed}-{people}-{msgs}-{second_flush}")).unwrap(),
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
    for i in 0..5 {
        let id = NodeId::new();
        let mut props = vec![("name", CoreValue::Str(["a", "b", "c", "d", "e"][i].into()))];
        props.push(("id", CoreValue::I64(i as i64)));
        w.upsert_node_with_labels(["Tag".to_string()], id, &record(props))
            .unwrap();
        tags.push(id);
    }
    let mut messages = Vec::new();
    for i in 0..msgs {
        let id = NodeId::new();
        let props = msg_props(&mut rng, i, msgs);
        // Some messages carry a second label.
        let labels: Vec<String> = if rng.chance(30) {
            vec!["Msg".into(), "Post".into()]
        } else {
            vec!["Msg".into()]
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
        let p = if rng.chance(40) {
            persons[rng.below(3) as usize]
        } else {
            persons[rng.below(people as u64) as usize]
        };
        edges.push(("C", m, p));
        for _ in 0..rng.below(4) {
            edges.push(("TAGGED", m, tags[rng.below(5) as usize]));
        }
    }
    let split = edges.len() * 2 / 3;
    let weight = |rng: &mut Rng, t: &str| {
        let mut rec = EdgeWriteRecord::default();
        if t == "TAGGED" && !rng.chance(15) {
            rec.properties
                .insert("w".into(), CoreValue::I64(rng.below(6) as i64));
        }
        rec
    };
    for (t, s, d) in &edges[..split] {
        let rec = weight(&mut rng, t);
        w.upsert_edge(*t, *s, *d, &rec).unwrap();
    }
    w.commit_batch().await.unwrap();
    let schema = w.snapshot().manifest().manifest.schema.clone();
    w.flush(schema).await.unwrap();
    for (t, s, d) in &edges[split..] {
        let rec = weight(&mut rng, t);
        w.upsert_edge(*t, *s, *d, &rec).unwrap();
    }
    // Some flushed relationships get a new weight in the memtable.
    for (t, s, d) in edges[..split].iter().step_by(9) {
        let rec = weight(&mut rng, t);
        w.upsert_edge(*t, *s, *d, &rec).unwrap();
    }
    for (t, s, d) in edges.iter().skip(5).step_by(17) {
        w.tombstone_edge(*t, *s, *d).unwrap();
    }
    // Rewrites after the flush: the newer version must win.
    for (i, &m) in messages.iter().enumerate() {
        match rng.below(12) {
            // `date` becomes a string in the newer version.
            0 => {
                let mut props = msg_props(&mut rng, i, msgs);
                props.retain(|(k, _)| *k != "date");
                props.push(("date", CoreValue::Str(format!("d{}", rng.below(4)))));
                w.upsert_node_with_labels(["Msg".to_string()], m, &record(props))
                    .unwrap();
            }
            // An explicit null.
            1 => {
                let mut props = msg_props(&mut rng, i, msgs);
                props.retain(|(k, _)| *k != "date");
                props.push(("date", CoreValue::Null));
                w.upsert_node_with_labels(["Msg".to_string()], m, &record(props))
                    .unwrap();
            }
            // `date` removed, new values elsewhere.
            2 => {
                let mut props = msg_props(&mut rng, i, msgs);
                props.retain(|(k, _)| *k != "date");
                w.upsert_node_with_labels(["Msg".to_string()], m, &record(props))
                    .unwrap();
            }
            // Label change: the message is no longer a Msg.
            3 => {
                let props = msg_props(&mut rng, i, msgs);
                w.upsert_node_with_labels(["Note".to_string()], m, &record(props))
                    .unwrap();
            }
            // Gains the second label.
            4 => {
                let props = msg_props(&mut rng, i, msgs);
                w.upsert_node_with_labels(
                    ["Msg".to_string(), "Post".to_string()],
                    m,
                    &record(props),
                )
                .unwrap();
            }
            _ => {}
        }
    }
    if rng.chance(70) {
        let victim = messages[rng.below(msgs as u64) as usize];
        w.tombstone_node("Msg", victim).unwrap();
    }
    if rng.chance(50) {
        let victim = tags[rng.below(5) as usize];
        w.tombstone_node("Tag", victim).unwrap();
    }
    // A tag renamed in the memtable.
    let renamed = tags[rng.below(5) as usize];
    w.upsert_node_with_labels(
        ["Tag".to_string()],
        renamed,
        &record(vec![
            ("name", CoreValue::Str("z".into())),
            ("id", CoreValue::I64(9)),
        ]),
    )
    .unwrap();
    w.commit_batch().await.unwrap();
    if second_flush {
        flush(&mut w).await;
        for (i, &m) in messages.iter().enumerate().step_by(7) {
            let props = msg_props(&mut rng, i, msgs);
            w.upsert_node_with_labels(["Msg".to_string()], m, &record(props))
                .unwrap();
        }
        for _ in 0..msgs / 5 {
            let m = messages[rng.below(msgs as u64) as usize];
            w.upsert_edge(
                "TAGGED",
                m,
                tags[rng.below(5) as usize],
                &EdgeWriteRecord::default(),
            )
            .unwrap();
        }
        w.commit_batch().await.unwrap();
    }
    // A relationship type with parallel relationships: P between the first
    // two people, twice.
    write(
        &mut w,
        "MATCH (a:Person {mid: 0}), (b:Person {mid: 1}) CREATE (a)-[:P {w: 1}]->(b)",
    )
    .await;
    write(
        &mut w,
        "MATCH (a:Person {mid: 0}), (b:Person {mid: 1}) CREATE (a)-[:P {w: 2}]->(b)",
    )
    .await;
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

fn plan_of(g: &Graph, q: &str) -> LogicalPlan {
    let snap = g.writer.snapshot();
    let catalog = StatsCatalog::from_manifest(&snap.manifest().manifest);
    optimize(
        lower(&parse(q).unwrap_or_else(|e| panic!("parse `{q}`: {e:?}"))).unwrap(),
        &catalog,
    )
}

fn params() -> Params {
    let mut p = Params::new();
    p.insert("max".into(), RuntimeValue::Integer(6));
    p.insert("lo".into(), RuntimeValue::Integer(2));
    p.insert("k".into(), RuntimeValue::Integer(1));
    p.insert("tag".into(), RuntimeValue::String("a".into()));
    p
}

async fn run(g: &Graph, q: &str, on: bool, row_cap: Option<usize>) -> Result<Vec<Row>, String> {
    let _switch = Switch::set(on);
    let plan = plan_of(g, q);
    let snapshot = g.writer.snapshot();
    execute_with_limits(&plan, &snapshot, &params(), None, row_cap)
        .await
        .map_err(|e| e.to_string())
}

/// Shapes the route takes.
const TAKEN: &[&str] = &[
    // Hops from a bound person, DISTINCT over two nodes, a projection of
    // CASE over a property, sums, a filter on the sums and a top-k.
    "MATCH (a:Person {k: $k})-[:KNOWS]-(f:Person), (f)<-[:C]-(m:Msg)-[:TAGGED]->(t) \
     WITH DISTINCT t, m \
     WITH t, CASE WHEN $lo <= m.date AND m.date < $max THEN 1 ELSE 0 END AS v, \
          CASE WHEN m.date < $lo THEN 1 ELSE 0 END AS iv \
     WITH t, sum(v) AS pc, sum(iv) AS ic WHERE pc > 0 AND ic = 0 \
     RETURN t.name AS tn, pc ORDER BY pc DESC, tn LIMIT 10",
    // An UNWIND of friends, a filter on a tag decided against a seed value,
    // a second hop from an earlier endpoint, relationship uniqueness.
    "MATCH (a:Person {k: $k})-[:KNOWS*1..2]-(f:Person) WHERE NOT a = f \
     WITH collect(DISTINCT f) AS fs, $tag AS want UNWIND fs AS f \
     MATCH (f)<-[:C]-(m:Msg)-[:TAGGED]->(t:Tag) WHERE t.name = want \
     MATCH (m)-[:TAGGED]->(tag:Tag) WHERE NOT t = tag \
     RETURN tag.name AS tn, count(m) AS c ORDER BY c DESC, tn LIMIT 10",
    "MATCH (f:Person)-[:KNOWS]-(x:Person) WITH DISTINCT x, x.k AS want \
     MATCH (x)<-[:C]-(m:Msg)-[:TAGGED]->(t:Tag) WHERE t.id <= want \
     RETURN x.mid AS xm, count(*) AS c, collect(t.name) AS ns",
    // collect() of nodes and of properties keeps the row path's order.
    "MATCH (f:Person)<-[:C]-(m:Msg)-[:TAGGED]->(t:Tag) \
     RETURN f.mid AS fm, collect(m.mid) AS ms, collect(t) AS ts, count(*) AS c",
    "MATCH (f:Person)<-[:C]-(m:Msg) RETURN f, collect(m) AS ms",
    // min / max / count over a property that changes type.
    "MATCH (f:Person)<-[:C]-(m:Msg) \
     RETURN f.mid AS fm, min(m.date) AS lo, max(m.date) AS hi, count(m.date) AS n",
    // Grouped by properties.
    "MATCH (p:Person)<-[:C]-(m:Msg)-[:TAGGED]->(t:Tag) \
     RETURN t.name AS tn, m.date AS d, count(*) AS c",
    // Two labels on the endpoint.
    "MATCH (p:Person)<-[:C]-(m:Msg:Post) RETURN p.mid AS pm, count(m) AS c",
    "MATCH (p:Person)<-[:C]-(m:Msg:Post) RETURN p.mid AS pm, collect(m.mid) AS ms",
    // A filter on the endpoint, DISTINCT inside the aggregate.
    "MATCH (p:Person)<-[:C]-(m:Msg) WHERE m.date >= $lo \
     RETURN p.name AS n, count(*) AS c, collect(DISTINCT m.mid) AS ms",
    "MATCH (p:Person)<-[:C]-(m:Msg) WHERE m.score > 0.5 OR m.text IS NULL \
     RETURN p.k AS k, avg(m.score) AS a, sum(m.score) AS s",
    // An unlabelled endpoint: existence decides.
    "MATCH (p:Person)<-[:C]-(m) RETURN p.mid AS pm, count(m) AS c",
    "MATCH (p:Person)<-[:C]-(m) RETURN p.mid AS pm, collect(id(m)) AS ms",
    // Relationship uniqueness inside one pattern.
    "MATCH (a:Person)-[:KNOWS]->(b:Person)<-[:KNOWS]-(c:Person) \
     RETURN a.mid AS am, count(c) AS n, count(DISTINCT c) AS dn",
    // DISTINCT over a node and a value.
    "MATCH (p:Person)<-[:C]-(m:Msg) WITH DISTINCT p, m.date AS d \
     RETURN p.mid AS pm, count(d) AS c, collect(d) AS ds",
    // A null source from an OPTIONAL MATCH matches nothing.
    "MATCH (t:Tag) OPTIONAL MATCH (t)<-[:TAGGED]-(m:Msg) WITH t, m \
     MATCH (m)-[:C]->(p:Person) RETURN t.name AS tn, count(p) AS c",
    // A filter between the hops that reads two endpoints.
    "MATCH (p:Person)<-[:C]-(m:Msg)-[:TAGGED]->(t:Tag) WHERE m.date > t.id \
     RETURN p.mid AS pm, count(*) AS c",
    // No group key; an empty input still yields one row.
    "MATCH (p:Person {mid: -1})<-[:C]-(m:Msg)-[:TAGGED]->(t:Tag) RETURN count(*) AS c",
    "MATCH (p:Person)<-[:C]-(m:Msg)-[:TAGGED]->(t:Tag) RETURN count(*) AS c, count(DISTINCT t) AS dt",
    // A relationship property filter, and the relationship in the fold.
    "MATCH (f:Person)<-[:C]-(m:Msg)-[r:TAGGED]->(t:Tag) WHERE r.w > $lo \
     RETURN t.name AS tn, collect(f.mid) AS fs, count(*) AS c",
    "MATCH (a:Person {k: $k})-[:KNOWS]-(f:Person) WITH DISTINCT f \
     MATCH (f)<-[:C]-(m:Msg)<-[r:TAGGED]-(x) WHERE r.w >= $k RETURN x, collect(f) AS fs",
    "MATCH (m:Msg)-[r:TAGGED]->(t:Tag) RETURN t.name AS tn, count(r) AS c, sum(r.w) AS s",
    "MATCH (m:Msg)-[r:TAGGED]->(t:Tag) WHERE r.w IS NULL RETURN t.name AS tn, collect(r) AS rs",
    // OPTIONAL as the last hop: a source without a surviving edge is padded.
    "MATCH (p:Person) OPTIONAL MATCH (p)<-[:C]-(m:Msg) RETURN p.mid AS pm, collect(m.mid) AS ms",
    "MATCH (a:Person {k: $k})-[:KNOWS]-(f:Person) WITH DISTINCT f \
     OPTIONAL MATCH (f)<-[:C]-(m:Msg:Post) RETURN f, collect(m) AS ms, count(m) AS c",
    "MATCH (t:Tag) OPTIONAL MATCH (t)<-[:TAGGED]-(m:Msg) WITH t, m \
     OPTIONAL MATCH (m)-[:C]->(p:Person) RETURN t.name AS tn, count(p) AS c, collect(p.mid) AS ps",
    // An error: sum() over a property that is sometimes a string.
    "MATCH (p:Person)<-[:C]-(m:Msg) RETURN p.mid AS pm, sum(m.date) AS s",
];

/// Shapes the route leaves to the row path.
const LEFT: &[&str] = &[
    // A relationship variable read after a later hop.
    "MATCH (m:Msg)-[r:TAGGED]->(t:Tag)<-[:TAGGED]-(o:Msg) WHERE r.w > o.date \
     RETURN t.name AS tn, count(*) AS c",
    // A type with parallel relationships.
    "MATCH (a:Person)-[:P]->(b:Person) RETURN a.mid AS am, count(b) AS c",
    // Variable length.
    "MATCH (p:Person)-[:KNOWS*1..2]->(q:Person) RETURN p.mid AS pm, collect(q.mid) AS qs",
    // Several relationship types on one hop.
    "MATCH (p:Person)<-[:C|TAGGED]-(m:Msg) RETURN p.mid AS pm, count(m) AS c",
    // A pattern predicate.
    "MATCH (p:Person)<-[:C]-(m:Msg) WHERE (m)-[:TAGGED]->() RETURN p.mid AS pm, count(m) AS c",
    // Hops of any type, and several types then any type.
    "MATCH (p:Person)<-[]-(m) RETURN p.mid AS pm, count(m) AS c",
    "MATCH (a)-[r1:C|TAGGED]->(b)-[r2]->(c) RETURN b.name AS g, min(c.mid) AS mn",
];

async fn compare(g: &Graph, seed: u64, queries: &[&str], row_cap: Option<usize>) {
    for q in queries {
        let off = run(g, q, false, row_cap).await;
        let on = run(g, q, true, row_cap).await;
        match (&off, &on) {
            (Ok(off), Ok(on)) => assert_eq!(
                rows_text(on),
                rows_text(off),
                "seed {seed}: columnar rows differ for\n  {q}\nplan:\n{}",
                namidb_query::explain(&plan_of(g, q))
            ),
            (Err(off), Err(on)) => assert_eq!(on, off, "seed {seed}: errors differ for {q}"),
            _ => panic!("seed {seed}: `{q}`: off {off:?} on {on:?}"),
        }
        // Endpoints resolved one at a time, each hop's memo starting over
        // at every window: the same rows and errors.
        namidb_query::exec::plan_limits::set_aggregate_expand_wave_for_tests(Some(1));
        namidb_query::exec::col_agg::set_columnar_memo_bytes_for_tests(Some(0));
        let small = run(g, q, true, row_cap).await;
        namidb_query::exec::plan_limits::set_aggregate_expand_wave_for_tests(None);
        namidb_query::exec::col_agg::set_columnar_memo_bytes_for_tests(None);
        match (&on, &small) {
            (Ok(on), Ok(small)) => assert_eq!(
                rows_text(small),
                rows_text(on),
                "seed {seed}: one-endpoint windows differ for\n  {q}"
            ),
            (Err(on), Err(small)) => assert_eq!(small, on, "seed {seed}: errors differ for {q}"),
            _ => panic!("seed {seed}: `{q}`: windows {on:?} one {small:?}"),
        }
    }
}

#[tokio::test]
async fn columnar_aggregate_matches_the_row_path() {
    let _guard = serial();
    for seed in 0..24u64 {
        let g = graph(
            seed,
            10 + (seed as usize % 20),
            50 + (seed as usize * 11) % 150,
            seed % 2 == 1,
        )
        .await;
        compare(&g, seed, TAKEN, None).await;
        compare(&g, seed, LEFT, None).await;
    }
}

#[tokio::test]
async fn columnar_aggregate_over_compacted_files_matches() {
    let _guard = serial();
    for seed in 100..106u64 {
        let mut g = graph(seed, 25, 160, true).await;
        let schema = g.writer.snapshot().manifest().manifest.schema.clone();
        flush(&mut g.writer).await;
        g.writer.compact_l0(&schema).await.unwrap();
        compare(&g, seed, TAKEN, None).await;
    }
}

#[tokio::test]
async fn the_columnar_route_is_taken_where_it_applies() {
    let _guard = serial();
    let g = graph(7, 20, 150, true).await;
    for q in TAKEN {
        // Counting-only shapes the planner turns into a path count.
        if namidb_query::explain(&plan_of(&g, q)).contains("PathCount") {
            continue;
        }
        let before = columnar_aggregate_runs();
        let _ = run(&g, q, true, None).await;
        assert!(
            columnar_aggregate_runs() > before,
            "not taken: {q}\nplan:\n{}",
            namidb_query::explain(&plan_of(&g, q))
        );
        let before = columnar_aggregate_runs();
        let _ = run(&g, q, false, None).await;
        assert_eq!(columnar_aggregate_runs(), before, "switched off: {q}");
    }
    for q in LEFT {
        let before = columnar_aggregate_runs();
        let _ = run(&g, q, true, None).await;
        assert_eq!(
            columnar_aggregate_runs(),
            before,
            "taken: {q}\nplan:\n{}",
            namidb_query::explain(&plan_of(&g, q))
        );
    }
}

#[tokio::test]
async fn the_row_cap_counts_the_groups_held() {
    let _guard = serial();
    let g = graph(3, 10, 600, false).await;
    // Many paths, few groups: answered under a small cap.
    let q = "MATCH (p:Person)<-[:C]-(m:Msg)-[:TAGGED]->(t:Tag) RETURN t.name AS tn, count(*) AS c";
    let on = run(&g, q, true, Some(50)).await.unwrap();
    let off = run(&g, q, false, None).await.unwrap();
    assert_eq!(rows_text(&on), rows_text(&off));
    // Groups past the cap are refused.
    let q = "MATCH (p:Person)<-[:C]-(m:Msg) RETURN m.mid AS mm, id(m) AS i, count(*) AS c";
    let on = run(&g, q, true, Some(20)).await;
    assert!(
        on.as_ref().err().is_some_and(|e| e.contains("row cap")),
        "{on:?}"
    );
}

/// A memoised endpoint filter is decided once per distinct value of the
/// seed bindings it reads. `-0.0` and `0.0` group together (`=` calls them
/// equal) but a filter can still tell them apart (`1.0 / x` is -inf or
/// +inf, `'a' + x` renders the sign), so they must not share decisions.
#[tokio::test]
async fn seed_values_that_group_together_keep_their_own_filter_decisions() {
    let _guard = serial();
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let paths = NamespacePaths::new("tenants", NamespaceId::new("colagg-zero").unwrap());
    let mut w = WriterSession::open(store, paths).await.unwrap();
    write(
        &mut w,
        "CREATE (a:Person {mid: 1}), (b:Msg {mid: 2, score: -5.0, text: 'a-0.0'}), \
         (c:Msg {mid: 3, score: 5.0, text: 'a0.0'}), (d:Msg {mid: 4, score: 0.0}), \
         (a)<-[:C]-(b), (a)<-[:C]-(c), (a)<-[:C]-(d), (b)-[:TAGGED]->(c), (c)-[:TAGGED]->(d)",
    )
    .await;
    let g = Graph { writer: w };
    let queries = [
        "UNWIND [0.0, -0.0, 2.0] AS x MATCH (p:Person {mid: 1}) MATCH (p)<-[:C]-(m) \
         WHERE m.score < 1.0 / x RETURN x, count(*) AS c, collect(m.mid) AS ms",
        "UNWIND [-0.0, 0.0, 2.0] AS x MATCH (p:Person {mid: 1}) MATCH (p)<-[:C]-(m) \
         WHERE m.score < 1.0 / x RETURN x, count(*) AS c, collect(m.mid) AS ms",
        "UNWIND [-0.0, 0.0] AS x MATCH (p:Person {mid: 1}) MATCH (p)<-[:C]-(m) \
         WHERE m.text = 'a' + x RETURN x, count(*) AS c, collect(m.mid) AS ms",
        "UNWIND [[0.0], [-0.0]] AS x MATCH (p:Person {mid: 1}) MATCH (p)<-[:C]-(m)-[:TAGGED]->(t) \
         WHERE t.score < 1.0 / x[0] RETURN count(*) AS c, collect(t.mid) AS ts",
    ];
    compare(&g, 0, &queries, None).await;
    // The route answers these, and the row path's answer is the one above.
    let before = columnar_aggregate_runs();
    let rows = run(&g, queries[0], true, None).await.unwrap();
    assert!(columnar_aggregate_runs() > before, "not taken");
    assert_eq!(
        rows_text(&rows),
        vec![
            "c=Integer(3),ms=[Integer(2),Integer(3),Integer(4)],x=0.0".to_string(),
            "c=Integer(2),ms=[Integer(2),Integer(4)],x=2.0".to_string(),
        ]
    );
}
