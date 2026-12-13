//! Graph-reading list comprehensions answered a window of rows at a time
//! (3.8, `exec::batched_list`): every query runs with the route on and off,
//! on randomised graphs (persons with zero, one or many messages, messages
//! with and without tags, lists with nulls, duplicates and non-node values,
//! rows in two SSTs and in the memtable), and the rows, in order, or the
//! error must be the same. Plus: the route serves (the comparison is not
//! vacuous), a window whose element raises is answered by the serial loop,
//! and one window runs one batched `[NOT] EXISTS` instead of one per row.

// Tests serialise on a process-wide std mutex (they share the counters).
#![allow(clippy::await_holding_lock)]

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex, MutexGuard};

use namidb_core::id::NamespaceId;
use namidb_core::schema::{EdgeTypeDef, LabelDef, Schema, SchemaBuilder};
use namidb_query::cost::StatsCatalog;
use namidb_query::exec::batched_list::{counters, set_for_tests};
use namidb_query::{
    execute_with_limits, execute_write, lower, optimize, parse, LogicalPlan, Params, Row,
    RuntimeValue,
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

/// Sets the route's switch for the current thread; restores it when dropped.
struct Switch;

impl Switch {
    fn set(on: bool) -> Self {
        set_for_tests(Some(on));
        Switch
    }
}

impl Drop for Switch {
    fn drop(&mut self) {
        set_for_tests(None);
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
    let mut builder = SchemaBuilder::new();
    for name in ["P", "M", "T"] {
        builder = builder
            .label(LabelDef {
                name: name.into(),
                properties: vec![],
            })
            .unwrap();
    }
    for (name, src, dst) in [
        ("K", "P", "P"),
        ("CR", "M", "P"),
        ("TAG", "M", "T"),
        ("INT", "P", "T"),
    ] {
        builder = builder
            .edge_type(EdgeTypeDef {
                name: name.into(),
                src_label: src.into(),
                dst_label: dst.into(),
                properties: vec![],
            })
            .unwrap();
    }
    builder.build()
}

async fn write(w: &mut WriterSession, text: &str, params: &Params) {
    let plan = lower(&parse(text).unwrap()).unwrap();
    execute_write(&plan, w, params)
        .await
        .unwrap_or_else(|e| panic!("{text}: {e}"));
    w.commit_batch().await.unwrap();
}

fn map(entries: Vec<(&str, RuntimeValue)>) -> RuntimeValue {
    RuntimeValue::Map(
        entries
            .into_iter()
            .map(|(k, v)| (k.to_string(), v))
            .collect::<BTreeMap<_, _>>(),
    )
}

fn pairs(list: &[(i64, i64)]) -> RuntimeValue {
    RuntimeValue::List(
        list.iter()
            .map(|(a, b)| {
                map(vec![
                    ("a", RuntimeValue::Integer(*a)),
                    ("b", RuntimeValue::Integer(*b)),
                ])
            })
            .collect(),
    )
}

/// `people` persons (`k` in 0..3), up to `max_posts` messages per person
/// (`v` is 0 on about one in `zero_every` of them, for a division that
/// raises), eight tags, random tags per message and interests per person,
/// and random `K` relationships.
async fn graph(seed: u64, people: i64, max_posts: u64, zero_every: u64) -> WriterSession {
    let mut rng = Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1);
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let paths = NamespacePaths::new(
        "tenants",
        NamespaceId::new(format!("blist-{seed}")).unwrap(),
    );
    let mut w = WriterSession::open(store, paths).await.unwrap();
    let persons: Vec<RuntimeValue> = (0..people)
        .map(|i| {
            map(vec![
                ("mid", RuntimeValue::Integer(i)),
                ("k", RuntimeValue::Integer(i % 3)),
            ])
        })
        .collect();
    let mut p = Params::new();
    p.insert("rows".into(), RuntimeValue::List(persons));
    write(
        &mut w,
        "UNWIND $rows AS r CREATE (n:P {mid: r.mid, k: r.k})",
        &p,
    )
    .await;
    write(
        &mut w,
        "UNWIND range(0, 7) AS i CREATE (:T {mid: 5000 + i})",
        &Params::new(),
    )
    .await;
    let mut posts = Vec::new();
    let mut creators = Vec::new();
    let mut next = 10_000i64;
    for a in 0..people {
        for _ in 0..rng.below(max_posts + 1) {
            let v = if zero_every > 0 && rng.below(zero_every) == 0 {
                0
            } else {
                1 + rng.below(9) as i64
            };
            posts.push(map(vec![
                ("mid", RuntimeValue::Integer(next)),
                ("v", RuntimeValue::Integer(v)),
            ]));
            creators.push((next, a));
            next += 1;
        }
    }
    p.insert("rows".into(), RuntimeValue::List(posts));
    write(
        &mut w,
        "UNWIND $rows AS r CREATE (n:M {mid: r.mid, v: r.v})",
        &p,
    )
    .await;
    let mut tags = Vec::new();
    for (post, _) in &creators {
        for _ in 0..rng.below(3) {
            tags.push((*post, 5000 + rng.below(8) as i64));
        }
    }
    let mut interests = Vec::new();
    for a in 0..people {
        for _ in 0..rng.below(3) {
            interests.push((a, 5000 + rng.below(8) as i64));
        }
    }
    let mut knows = Vec::new();
    for a in 0..people {
        for _ in 0..2 {
            knows.push((a, rng.below(people as u64) as i64));
        }
        if rng.chance(10) {
            knows.push((a, a));
        }
    }
    let create_cr = "UNWIND $rows AS r MATCH (m:M {mid: r.a}) MATCH (p:P {mid: r.b}) \
                     CREATE (m)-[:CR]->(p)";
    let create_tag = "UNWIND $rows AS r MATCH (m:M {mid: r.a}) MATCH (t:T {mid: r.b}) \
                      CREATE (m)-[:TAG]->(t)";
    let create_int = "UNWIND $rows AS r MATCH (p:P {mid: r.a}) MATCH (t:T {mid: r.b}) \
                      CREATE (p)-[:INT]->(t)";
    let create_k = "UNWIND $rows AS r MATCH (a:P {mid: r.a}) MATCH (b:P {mid: r.b}) \
                    CREATE (a)-[:K]->(b)";
    let half = tags.len() / 2;
    let mut rows = Params::new();
    rows.insert("rows".into(), pairs(&creators));
    write(&mut w, create_cr, &rows).await;
    rows.insert("rows".into(), pairs(&tags[..half]));
    write(&mut w, create_tag, &rows).await;
    rows.insert("rows".into(), pairs(&knows));
    write(&mut w, create_k, &rows).await;
    w.flush(schema()).await.unwrap();
    // A second SST, then the memtable.
    rows.insert("rows".into(), pairs(&interests));
    write(&mut w, create_int, &rows).await;
    w.flush(schema()).await.unwrap();
    rows.insert("rows".into(), pairs(&tags[half..]));
    write(&mut w, create_tag, &rows).await;
    write(
        &mut w,
        "MATCH (m:M)-[r:TAG]->(t:T) WHERE (m.mid * 7 + t.mid) % 11 = 3 DELETE r",
        &Params::new(),
    )
    .await;
    w
}

fn params() -> Params {
    let mut p = Params::new();
    p.insert("k".into(), RuntimeValue::Integer(1));
    p.insert("n".into(), RuntimeValue::Integer(3));
    p
}

fn plan_of(w: &WriterSession, q: &str) -> LogicalPlan {
    let snap = w.snapshot();
    let catalog = StatsCatalog::from_manifest(&snap.manifest().manifest);
    optimize(
        lower(&parse(q).unwrap_or_else(|e| panic!("parse `{q}`: {e:?}"))).unwrap(),
        &catalog,
    )
}

fn rows_text(rows: &[Row]) -> Vec<String> {
    rows.iter().map(|r| format!("{:?}", r.bindings)).collect()
}

async fn run(w: &WriterSession, q: &str, on: bool) -> Result<Vec<String>, String> {
    let _switch = Switch::set(on);
    let plan = plan_of(w, q);
    let snapshot = w.snapshot();
    execute_with_limits(&plan, &snapshot, &params(), None, None)
        .await
        .map(|rows| rows_text(&rows))
        .map_err(|e| e.to_string())
}

const QUERIES: &[&str] = &[
    // The ic10 shape: a collected list, then a comprehension over it whose
    // predicate is a pattern through a bound node of the row.
    "MATCH (a:P {k: $k})-[:K]-(f:P) WITH DISTINCT f, a \
     OPTIONAL MATCH (f)<-[:CR]-(m:M) WITH f, collect(m) AS ms, a \
     RETURN f.mid AS f, size(ms) AS n, \
            size([x IN ms WHERE (x)-[:TAG]->()<-[:INT]-(a)]) AS common \
     ORDER BY common DESC, f ASC",
    "MATCH (a:P {k: $k})-[:K]-(f:P) WITH DISTINCT f, a \
     OPTIONAL MATCH (f)<-[:CR]-(m:M) WITH f, collect(m) AS ms, a \
     RETURN f.mid AS f, [x IN ms WHERE (x)-[:TAG]->()<-[:INT]-(a) | x.mid] AS common",
    // Negated, with a projection, with a filter before the pattern.
    "MATCH (f:P) OPTIONAL MATCH (f)<-[:CR]-(m:M) WITH f, collect(m) AS ms \
     RETURN f.mid AS f, [x IN ms WHERE NOT (x)-[:TAG]->() | x.mid * 2] AS untagged",
    "MATCH (f:P) OPTIONAL MATCH (f)<-[:CR]-(m:M) WITH f, collect(m) AS ms \
     RETURN f.mid AS f, [x IN ms WHERE x.v > 4 AND (x)-[:TAG]->(:T) | x.v] AS vs",
    // Lists with duplicates, nulls and the empty list.
    "MATCH (f:P) OPTIONAL MATCH (f)<-[:CR]-(m:M) WITH f, collect(m) + collect(m) AS ms \
     RETURN f.mid AS f, size([x IN ms WHERE (x)-[:TAG]->()]) AS n",
    "MATCH (f:P) OPTIONAL MATCH (f)<-[:CR]-(m:M) \
     WITH f, CASE WHEN f.mid % 3 = 0 THEN null ELSE collect(m) END AS ms \
     RETURN f.mid AS f, [x IN ms WHERE (x)-[:TAG]->()] AS tagged",
    "MATCH (f:P) WITH f, CASE WHEN f.mid % 2 = 0 THEN [] ELSE [f] END AS l \
     RETURN f.mid AS f, size([x IN l WHERE (x)-[:K]->()]) AS n",
    // Errors: a predicate that raises on some elements, a list element
    // that is not a node.
    "MATCH (f:P) OPTIONAL MATCH (f)<-[:CR]-(m:M) WITH f, collect(m) AS ms \
     RETURN f.mid AS f, [x IN ms WHERE 10 / x.v > 1 AND (x)-[:TAG]->()] AS l",
    "MATCH (f:P) OPTIONAL MATCH (f)<-[:CR]-(m:M) WITH f, collect(m) AS ms \
     RETURN f.mid AS f, [x IN ms + [f.mid] WHERE (x)-[:TAG]->()] AS l",
    // Under a LIMIT, and with an aggregate above.
    "MATCH (f:P) OPTIONAL MATCH (f)<-[:CR]-(m:M) WITH f, collect(m) AS ms \
     RETURN f.mid AS f, size([x IN ms WHERE (x)-[:TAG]->()]) AS n LIMIT $n",
    "MATCH (f:P) OPTIONAL MATCH (f)<-[:CR]-(m:M) WITH f, collect(m) AS ms \
     WITH f.k AS k, size([x IN ms WHERE (x)-[:TAG]->()]) AS n RETURN k, sum(n) AS s",
    // The pattern reads two outer nodes.
    "MATCH (a:P {k: $k})-[:K]-(f:P) \
     OPTIONAL MATCH (f)<-[:CR]-(m:M) WITH a, f, collect(m) AS ms \
     RETURN a.mid AS a, f.mid AS f, size([x IN ms WHERE (x)-[:CR]->(a) OR (x)-[:CR]->(f)]) AS n",
];

#[tokio::test]
async fn batched_list_comprehensions_answer_as_the_serial_loop() {
    let _serial = serial();
    let (rows0, windows0, _) = counters();
    for seed in 1..=4u64 {
        let w = graph(seed, 40 + seed as i64 * 7, 6, 9).await;
        for q in QUERIES {
            let off = run(&w, q, false).await;
            let on = run(&w, q, true).await;
            assert_eq!(on, off, "seed {seed}: {q}");
        }
    }
    let (rows1, windows1, _) = counters();
    assert!(
        rows1 > rows0 && windows1 > windows0,
        "the batched route never served: {rows0}->{rows1}"
    );
}

/// A window whose batched run fails (an element whose predicate raises) is
/// answered by the serial loop: the same error, and the route records the
/// hand-back.
#[tokio::test]
async fn a_raising_element_hands_the_window_back() {
    let _serial = serial();
    let w = graph(11, 30, 4, 2).await;
    let q = "MATCH (f:P) OPTIONAL MATCH (f)<-[:CR]-(m:M) WITH f, collect(m) AS ms \
             RETURN f.mid AS f, [x IN ms WHERE 10 / x.v > 1 AND (x)-[:TAG]->()] AS l";
    let (_, _, fallback0) = counters();
    let off = run(&w, q, false).await;
    let on = run(&w, q, true).await;
    assert!(off.is_err(), "the data must make the predicate raise");
    assert_eq!(on, off);
    let (_, _, fallback1) = counters();
    assert!(fallback1 > fallback0, "the window was not handed back");
}

/// One window of outer rows runs one batched `[NOT] EXISTS`, not one per
/// row: the serial loop runs the subplan once per row.
#[tokio::test]
async fn one_window_runs_one_semi_batch() {
    let _serial = serial();
    let w = graph(5, 60, 5, 0).await;
    let q = "MATCH (f:P) OPTIONAL MATCH (f)<-[:CR]-(m:M) WITH f, collect(m) AS ms \
             RETURN f.mid AS f, size([x IN ms WHERE (x)-[:TAG]->()]) AS n";
    let runs = |on: bool| {
        let w = &w;
        async move {
            // Rows of the serial loop: its runs plus the rows that reused a
            // memoised run (equal lists).
            let serial = || {
                let c = namidb_query::exec::subquery_memo::apply_run_counters();
                c[2] + c[3]
            };
            let before = serial();
            let rows = run(w, q, on).await.unwrap();
            (rows, serial() - before)
        }
    };
    let (off_rows, off_runs) = runs(false).await;
    let (_, windows0, _) = counters();
    let (on_rows, on_runs) = runs(true).await;
    let (_, windows1, _) = counters();
    assert_eq!(on_rows, off_rows);
    assert_eq!(
        off_runs - on_runs,
        60,
        "the serial loop runs the comprehension once per row, the batched route never"
    );
    assert_eq!(windows1 - windows0, 1, "60 rows fit one window");
}

/// Expand targets collected into lists read only by identity (3.8,
/// `exec::id_lists`) bind as id-only stubs: the same rows, in order, or the
/// same error, with the analysis on and off, for reads it admits and reads
/// it must refuse.
const ID_LIST_QUERIES: &[&str] = &[
    // Admitted: size, IS NULL, IN, =, an index, a comprehension whose
    // predicate walks from the element, a count.
    "MATCH (f:P) OPTIONAL MATCH (f)<-[:CR]-(m:M) WITH f, collect(m) AS ms \
     RETURN f.mid AS f, size(ms) AS n, ms IS NULL AS z, size([x IN ms WHERE (x)-[:TAG]->()]) AS t",
    "MATCH (a:P {k: $k})-[:K]-(f:P) WITH DISTINCT f, a \
     OPTIONAL MATCH (f)<-[:CR]-(m:M) WITH f, collect(m) AS ms, a \
     WITH f, size(ms) AS n, size([x IN ms WHERE (x)-[:TAG]->()<-[:INT]-(a)]) AS c \
     RETURN f.mid AS f, c - (n - c) AS score ORDER BY score DESC, f ASC LIMIT 5",
    "MATCH (f:P) OPTIONAL MATCH (f)<-[:CR]-(m:M) WITH f, collect(m) AS ms \
     MATCH (f)<-[:CR]-(y:M) RETURN f.mid AS f, count(y) AS n, sum(CASE WHEN y IN ms THEN 1 ELSE 0 END) AS s",
    "MATCH (f:P) OPTIONAL MATCH (f)<-[:CR]-(m:M) WITH f, collect(m) AS ms \
     RETURN f.mid AS f, size([x IN ms WHERE x = ms[0]]) AS firsts, id(ms[0]) IS NULL AS none",
    "MATCH (f:P) OPTIONAL MATCH (f)<-[:CR]-(m:M) WITH f, collect(m) AS ms \
     UNWIND ms AS x RETURN f.mid AS f, count(x) AS n, count(DISTINCT x) AS d",
    // Refused: a property, labels, the whole value, a sort key, a write.
    "MATCH (f:P) OPTIONAL MATCH (f)<-[:CR]-(m:M) WITH f, collect(m) AS ms \
     RETURN f.mid AS f, [x IN ms | x.v] AS vs",
    "MATCH (f:P) OPTIONAL MATCH (f)<-[:CR]-(m:M) WITH f, collect(m) AS ms \
     RETURN f.mid AS f, [x IN ms | labels(x)] AS ls",
    "MATCH (f:P) OPTIONAL MATCH (f)<-[:CR]-(m:M) WITH f, collect(m) AS ms \
     RETURN f.mid AS f, ms[0] AS first",
    "MATCH (f:P) OPTIONAL MATCH (f)<-[:CR]-(m:M) WITH f, collect(m) AS ms \
     UNWIND ms AS x RETURN f.mid AS f, x.mid AS m ORDER BY m",
    "MATCH (f:P) OPTIONAL MATCH (f)<-[:CR]-(m:M) WITH f, collect(m) AS ms \
     UNWIND ms AS x WITH f, x ORDER BY x.v, f.mid RETURN f.mid AS f, id(x) IS NULL AS n",
    "MATCH (f:P) OPTIONAL MATCH (f)<-[:CR]-(m:M) WITH f, collect(m) AS ms \
     RETURN f.mid AS f, [x IN ms WHERE x:M | 1] AS ls",
    "MATCH (f:P) OPTIONAL MATCH (f)<-[:CR]-(m:M) WITH f, collect(m) AS ms \
     RETURN f.mid AS f, size([x IN ms WHERE (x)-[:TAG]->(:T) | properties(x)]) AS n",
    "MATCH (f:P) OPTIONAL MATCH (f)<-[:CR]-(m:M) WITH f, collect(m) + [] AS ms \
     RETURN f.mid AS f, size(ms) AS n",
];

#[tokio::test]
async fn id_only_collected_targets_answer_as_hydrated_ones() {
    let _serial = serial();
    for seed in 1..=3u64 {
        let w = graph(seed + 20, 30 + seed as i64 * 5, 5, 0).await;
        for q in ID_LIST_QUERIES.iter().chain(QUERIES) {
            namidb_query::exec::id_lists::set_for_tests(Some(false));
            let off = run(&w, q, true).await;
            namidb_query::exec::id_lists::set_for_tests(Some(true));
            let on = run(&w, q, true).await;
            namidb_query::exec::id_lists::set_for_tests(None);
            assert_eq!(on, off, "seed {seed}: {q}");
        }
    }
}

/// The ic10 shape hydrates the friends and nothing of the collected
/// messages with the analysis on; every message with it off.
#[tokio::test]
async fn collected_messages_are_not_hydrated() {
    let _serial = serial();
    let w = graph(31, 50, 6, 0).await;
    let q = "MATCH (a:P {k: $k})-[:K]-(f:P) WITH DISTINCT f, a \
             OPTIONAL MATCH (f)<-[:CR]-(m:M) WITH f, collect(m) AS ms, a \
             WITH f, size(ms) AS n, size([x IN ms WHERE (x)-[:TAG]->()<-[:INT]-(a)]) AS c \
             RETURN f.mid AS f, c - (n - c) AS score ORDER BY score DESC, f ASC";
    let messages = run(&w, "MATCH (m:M) RETURN count(m) AS n", true)
        .await
        .unwrap();
    let hydrated = |on: bool| {
        let w = &w;
        async move {
            namidb_query::exec::id_lists::set_for_tests(Some(on));
            let before = namidb_query::exec::graph_routes::thread_expand_hydrated_ids();
            let rows = run(w, q, true).await.unwrap();
            let after = namidb_query::exec::graph_routes::thread_expand_hydrated_ids();
            namidb_query::exec::id_lists::set_for_tests(None);
            (rows, after - before)
        }
    };
    let (off_rows, off_hydrated) = hydrated(false).await;
    let (on_rows, on_hydrated) = hydrated(true).await;
    assert_eq!(on_rows, off_rows);
    assert!(
        on_hydrated + 20 < off_hydrated,
        "messages still hydrated: on {on_hydrated}, off {off_hydrated} ({messages:?})"
    );
}
