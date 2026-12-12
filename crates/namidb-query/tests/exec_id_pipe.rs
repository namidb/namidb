//! Streamed expansions whose consumer reads the outermost hop's rows in
//! place (`NAMIDB_ID_PIPELINES`, 3.7): every query runs three ways on
//! randomised graphs (the materialising path, the streamed path with a copy
//! per edge, and the streamed path with borrowed rows) and the rows must be
//! identical, in order. The graphs hold parallel relationships, self-loops,
//! missing properties and relationship properties; the queries cover nulls,
//! OPTIONAL, DISTINCT, count(x) against count(*), collect order, duplicates
//! in IN lists, ties in ORDER BY, SKIP and LIMIT 0, relationship uniqueness
//! within a pattern and projections between the hops and the consumer.

// Tests serialise on a process-wide std mutex (they share the switches and
// the route counter) and each runs on its own current-thread runtime.
#![allow(clippy::await_holding_lock)]

use std::sync::{Arc, Mutex, MutexGuard};

use namidb_core::id::NamespaceId;
use namidb_query::exec::id_pipe::{borrowed_runs, set_id_pipelines_for_tests};
use namidb_query::exec::stream_pipe::set_stream_pipe_for_tests;
use namidb_query::{
    execute_with_limits, execute_write, lower, optimize, parse, LogicalPlan, Params, Row,
    RuntimeValue, StatsCatalog,
};
use namidb_storage::{NamespacePaths, WriterSession};
use object_store::memory::InMemory;
use object_store::ObjectStore;

static SERIAL: Mutex<()> = Mutex::new(());

fn serial() -> MutexGuard<'static, ()> {
    SERIAL
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// Sets both switches for the calling thread; restores the process
/// settings when dropped, even on panic.
struct Mode;

impl Mode {
    fn set(stream: bool, ids: bool) -> Self {
        set_stream_pipe_for_tests(Some(stream));
        set_id_pipelines_for_tests(Some(ids));
        Mode
    }
}

impl Drop for Mode {
    fn drop(&mut self) {
        set_stream_pipe_for_tests(None);
        set_id_pipelines_for_tests(None);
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

fn parallel_edges_on() {
    static ON: std::sync::Once = std::sync::Once::new();
    ON.call_once(|| std::env::set_var("NAMIDB_PARALLEL_EDGES", "1"));
}

async fn write(w: &mut WriterSession, text: &str) {
    let plan = lower(&parse(text).unwrap()).unwrap();
    execute_write(&plan, w, &Params::new())
        .await
        .unwrap_or_else(|e| panic!("{text}: {e}"));
    w.commit_batch().await.unwrap();
}

/// `people` P nodes and a few Q nodes; R relationships between P nodes
/// (parallel ones, self-loops, a weight `w` that is sometimes missing), S
/// relationships from P to Q. The first part is flushed, the rest stays in
/// the memtable, and a few relationships and a node are deleted.
async fn graph(seed: u64, people: usize) -> WriterSession {
    parallel_edges_on();
    let mut rng = Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1);
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let paths = NamespacePaths::new(
        "tenants",
        NamespaceId::new(format!("idpipe-{seed}-{people}")).unwrap(),
    );
    let mut w = WriterSession::open(store, paths).await.unwrap();
    let mut creates = Vec::new();
    for i in 0..people {
        let mut props = vec![format!("id: {i}")];
        if !rng.chance(15) {
            props.push(format!("n: 'p{}'", rng.below(5)));
        }
        if !rng.chance(20) {
            props.push(format!("x: {}", rng.below(4)));
        }
        creates.push(format!("(:P {{{}}})", props.join(", ")));
    }
    for i in 0..4 {
        let mut props = vec![format!("id: {}", 1000 + i)];
        if i != 3 {
            props.push(format!("n: 'q{i}'"));
        }
        props.push(format!("x: {}", rng.below(3)));
        creates.push(format!("(:Q {{{}}})", props.join(", ")));
    }
    write(&mut w, &format!("CREATE {}", creates.join(", "))).await;
    let edges = people * 3;
    for e in 0..edges {
        let a = rng.below(people as u64);
        // Self-loops and repeated pairs (parallel relationships).
        let b = match rng.below(10) {
            0 => a,
            1 | 2 => (a + 1) % people as u64,
            _ => rng.below(people as u64),
        };
        let weight = if rng.chance(15) {
            String::new()
        } else {
            format!(" {{w: {}}}", rng.below(5))
        };
        write(
            &mut w,
            &format!("MATCH (a:P {{id: {a}}}), (b:P {{id: {b}}}) CREATE (a)-[:R{weight}]->(b)"),
        )
        .await;
        if rng.chance(50) {
            let q = 1000 + rng.below(4);
            write(
                &mut w,
                &format!("MATCH (a:P {{id: {a}}}), (q:Q {{id: {q}}}) CREATE (a)-[:S]->(q)"),
            )
            .await;
        }
        if e == edges * 2 / 3 {
            let schema = w.snapshot().manifest().manifest.schema.clone();
            w.flush(schema).await.unwrap();
        }
    }
    write(
        &mut w,
        &format!(
            "MATCH (a:P {{id: {}}})-[r:R]->() WITH r LIMIT 1 DELETE r",
            rng.below(people as u64)
        ),
    )
    .await;
    write(
        &mut w,
        &format!(
            "MATCH (a:P {{id: {}}}) DETACH DELETE a",
            rng.below(people as u64)
        ),
    )
    .await;
    w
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
    p.insert("lo".into(), RuntimeValue::Integer(1));
    p.insert("hi".into(), RuntimeValue::Integer(3));
    p.insert(
        "ids".into(),
        RuntimeValue::List(
            [1, 2, 2, 5, 5, 5, 7]
                .into_iter()
                .map(RuntimeValue::Integer)
                .collect(),
        ),
    );
    p
}

async fn run(
    w: &WriterSession,
    q: &str,
    stream: bool,
    ids: bool,
    row_cap: Option<usize>,
) -> Result<Vec<Row>, String> {
    let _mode = Mode::set(stream, ids);
    let plan = plan_of(q);
    let snapshot = w.snapshot();
    execute_with_limits(&plan, &snapshot, &params(), None, row_cap)
        .await
        .map_err(|e| e.to_string())
}

const QUERIES: &[&str] = &[
    // Fused single-hop aggregates: node groups, collect order, nulls.
    "MATCH (p:P)-[r:R]->(q:P) WHERE r.w > $lo RETURN q, collect(p.n) AS ns",
    "MATCH (p:P)-[r:R]->(q:P) RETURN q.n AS n, count(*) AS c, count(q.x) AS cx, \
     count(r.w) AS cw, collect(r.w) AS ws",
    "MATCH (p:P)-[:R]->(q:P) WHERE NOT p = q \
     RETURN p.id AS id, count(DISTINCT q) AS d, sum(q.x) AS s, collect(q.id) AS qs",
    "MATCH (p:P)-[r:R]->(p) RETURN p.id AS id, count(r) AS loops",
    "MATCH (p:P) OPTIONAL MATCH (p)-[r:S]->(q:Q) \
     RETURN p.id AS id, count(q) AS c, count(*) AS s, collect(q.n) AS qn",
    "MATCH (p:P)-[r:R]->(q:P) WHERE q.id IN $ids AND r.w IS NOT NULL \
     RETURN q.id AS id, sum(r.w) AS s, min(r.w) AS lo, max(r.w) AS hi, avg(r.w) AS a",
    "MATCH (p:P)-[:R]->(q:P) WITH collect(DISTINCT q) AS qs \
     MATCH (a:P)-[:R]->(b:P) WHERE b IN qs + qs RETURN a.id AS id, count(b) AS c",
    "MATCH (p:P)-[r:R]->(q:P) RETURN count(*) AS c, count(r) AS cr, collect(DISTINCT q.n) AS ns",
    // Top-k over one hop: ties, nulls in keys, SKIP, LIMIT 0, DISTINCT.
    "MATCH (p:P)-[r:R]->(q:P) WHERE r.w >= $lo \
     RETURN p.id AS a, q.id AS b, r.w AS w ORDER BY w DESC LIMIT 5",
    "MATCH (p:P)-[r:R]->(q:P) RETURN p.id AS a, q.n AS n ORDER BY q.n, r.w DESC SKIP 3 LIMIT 6",
    "MATCH (p:P)-[r:R]->(q:P) RETURN q ORDER BY q.x DESC LIMIT 4",
    "MATCH (p:P)-[r:R]->(q:P) RETURN p.id AS a ORDER BY r.w LIMIT 0",
    "MATCH (p:P)-[r:R]->(q:P) RETURN DISTINCT q.x AS x ORDER BY x DESC LIMIT 3",
    "MATCH (p:P) OPTIONAL MATCH (p)-[:S]->(q:Q) \
     RETURN p.id AS a, q.n AS n ORDER BY q.x DESC, a LIMIT 8",
    // Chains: relationship uniqueness, parallel relationships, projections.
    "MATCH (a:P)-[r1:R]->(b:P)-[r2:R]->(c:P) RETURN a.id AS a, c.id AS c, r2.w AS w \
     ORDER BY w DESC, a, c LIMIT 9",
    "MATCH (a:P)-[:R]->(b:P)-[:S]->(q:Q) WHERE q.x >= $lo \
     RETURN q.n AS n, count(*) AS c, collect(a.id) AS ids",
    "MATCH (a:P)-[:R]->(b:P)-[:R]->(c:P) WHERE NOT a = c \
     RETURN a.id AS a, count(c) AS n, count(DISTINCT c) AS d",
    "MATCH (a:P)-[:R]->(b:P) WITH a, b.x * 2 AS y WHERE y > 2 \
     MATCH (a)-[:S]->(q:Q) RETURN q.n AS n, sum(y) AS s, count(*) AS c",
    "MATCH (a:P)-[:R]->(b:P)-[:S]->(q:Q) WITH b, q, CASE WHEN q.x = 1 THEN 1 ELSE 0 END AS one \
     RETURN b.id AS b, sum(one) AS s ORDER BY s DESC, b LIMIT 5",
    "MATCH (a:P {id: 1})-[:R*1..2]-(f:P) WHERE NOT f = a WITH collect(DISTINCT f) AS fs \
     UNWIND fs AS f MATCH (f)-[r:R]->(g:P) \
     RETURN f.id AS f, g.id AS g, r.w AS w ORDER BY w DESC, f, g LIMIT 7",
    "MATCH (a:P)-[:R]->(b:P)-[:S]->(q:Q) WITH a, q RETURN q, count(a) AS c",
    "MATCH (a:P)-[:R]->(b:P)-[:S]->(q:Q) RETURN a.id AS a, q.n AS n ORDER BY n DESC, a LIMIT 0",
];

async fn compare(w: &WriterSession, seed: u64) {
    for q in QUERIES {
        let plain = run(w, q, false, false, None).await;
        let copied = run(w, q, true, false, None).await;
        let borrowed = run(w, q, true, true, None).await;
        match (&plain, &copied, &borrowed) {
            (Ok(plain), Ok(copied), Ok(borrowed)) => {
                assert_eq!(
                    rows_text(copied),
                    rows_text(plain),
                    "seed {seed}: streamed (copied) rows differ for\n  {q}"
                );
                assert_eq!(
                    rows_text(borrowed),
                    rows_text(plain),
                    "seed {seed}: borrowed rows differ for\n  {q}\nplan:\n{}",
                    namidb_query::explain(&plan_of(q))
                );
            }
            _ => panic!("seed {seed}: `{q}`: {plain:?} / {copied:?} / {borrowed:?}"),
        }
    }
}

#[tokio::test]
async fn borrowed_rows_match_copied_and_materialised() {
    let _guard = serial();
    for seed in 0..12u64 {
        let w = graph(seed, 10 + (seed as usize % 9)).await;
        compare(&w, seed).await;
    }
}

#[tokio::test]
async fn the_borrowed_route_is_taken_and_switched_off() {
    let _guard = serial();
    let w = graph(42, 14).await;
    // The fused single-hop aggregate, a streamed top-k over two hops and a
    // streamed aggregate over two hops.
    for q in [QUERIES[0], QUERIES[14], QUERIES[15]] {
        let before = borrowed_runs();
        run(&w, q, true, true, None).await.unwrap();
        assert!(borrowed_runs() > before, "borrowed route not taken: {q}");
        let before = borrowed_runs();
        run(&w, q, true, false, None).await.unwrap();
        assert_eq!(borrowed_runs(), before, "switched off: {q}");
    }
}

#[tokio::test]
async fn the_row_cap_is_kept() {
    let _guard = serial();
    let w = graph(5, 16).await;
    // Under every cap, borrowed and copied rows give the same answer, or
    // both refuse it with the row cap.
    for cap in [3, 8, 20, 40, 90, 1000] {
        for q in QUERIES {
            let copied = run(&w, q, true, false, Some(cap)).await;
            let borrowed = run(&w, q, true, true, Some(cap)).await;
            match (&copied, &borrowed) {
                (Ok(copied), Ok(borrowed)) => {
                    assert_eq!(rows_text(borrowed), rows_text(copied), "cap {cap}: {q}")
                }
                (Err(copied), Err(borrowed)) => {
                    assert!(
                        copied.contains("row cap") && borrowed.contains("row cap"),
                        "cap {cap}: {q}: {copied} / {borrowed}"
                    )
                }
                // The borrowed route counts the rows the Filters right after
                // an inner Expand keep, the copied one every row the Expand
                // produced; since 3.8 (Q6) a filter on a computed alias puts a
                // tolerant copy there, so the borrowed route may answer what
                // the copied one refuses. It then answers as without a cap.
                (Err(copied), Ok(borrowed)) if copied.contains("row cap") => {
                    let uncapped = run(&w, q, true, true, None).await.unwrap();
                    assert_eq!(rows_text(borrowed), rows_text(&uncapped), "cap {cap}: {q}")
                }
                _ => panic!("cap {cap}: `{q}`: copied {copied:?} borrowed {borrowed:?}"),
            }
        }
    }
}
