//! Traversal shapes of 3.8 (`exec::traversal_shapes`, `exec::fast_keys`,
//! the tolerant pushed copy of filters on computed aliases): every query runs
//! with all the switches on and with all of them off, on randomised graphs
//! (undirected and directed hops, self-loops, parallel relationships, both
//! orientations of a pair, rows in two SSTs and in the memtable, values that
//! make a predicate raise), and the rows, in order, or the error must be the
//! same. Plus: the routes serve (the comparison is not vacuous), a pushed
//! LIMIT over the endpoint BFS returns the prefix of the unlimited answer,
//! and the exact-length-two walk resolves only distinct endpoints.

// Tests serialise on a process-wide std mutex (they share the counters).
#![allow(clippy::await_holding_lock)]

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex, MutexGuard};

use namidb_core::id::NamespaceId;
use namidb_core::schema::{EdgeTypeDef, LabelDef, Schema, SchemaBuilder};
use namidb_query::cost::StatsCatalog;
use namidb_query::exec::graph_routes::thread_expand_hydrated_ids;
use namidb_query::exec::traversal_shapes::{
    set_bfs_filters_for_tests, set_chain_for_tests, thread_route_count, EndpointRoute,
};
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

/// Sets every 3.8 traversal-shape switch for the current thread; restores
/// them when dropped.
struct Switches;

impl Switches {
    fn set(on: bool) -> Self {
        set_bfs_filters_for_tests(Some(on));
        set_chain_for_tests(Some(on));
        namidb_query::exec::fast_keys::set_for_tests(Some(on));
        namidb_query::optimize::pushdown::set_pushdown_computed_for_tests(Some(on));
        Switches
    }
}

impl Drop for Switches {
    fn drop(&mut self) {
        set_bfs_filters_for_tests(None);
        set_chain_for_tests(None);
        namidb_query::exec::fast_keys::set_for_tests(None);
        namidb_query::optimize::pushdown::set_pushdown_computed_for_tests(None);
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
    for name in ["P", "C"] {
        builder = builder
            .label(LabelDef {
                name: name.into(),
                properties: vec![],
            })
            .unwrap();
    }
    builder
        .edge_type(EdgeTypeDef {
            name: "K".into(),
            src_label: "P".into(),
            dst_label: "P".into(),
            properties: vec![],
        })
        .unwrap()
        .edge_type(EdgeTypeDef {
            name: "LOC".into(),
            src_label: "P".into(),
            dst_label: "C".into(),
            properties: vec![],
        })
        .unwrap()
        .build()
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

/// `people` persons (`k` in 0..3, a birthday in epoch milliseconds, or a
/// string for one in `bad_birthdays` of them; every fourth also `:Q`), five
/// cities, and random `K` relationships: self-loops, parallel copies and
/// reverse copies included.
async fn graph(seed: u64, people: i64, bad_birthdays: u64) -> WriterSession {
    let mut rng = Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1);
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let paths = NamespacePaths::new(
        "tenants",
        NamespaceId::new(format!("shapes-{seed}")).unwrap(),
    );
    let mut w = WriterSession::open(store, paths).await.unwrap();
    let mut persons = Vec::new();
    for i in 0..people {
        let birthday = if bad_birthdays > 0 && rng.below(bad_birthdays) == 0 {
            RuntimeValue::String("soon".into())
        } else {
            // Spread over a year, from 2000-01-01.
            RuntimeValue::Integer(946_684_800_000 + rng.below(365) as i64 * 86_400_000)
        };
        persons.push(map(vec![
            ("mid", RuntimeValue::Integer(i)),
            ("k", RuntimeValue::Integer(i % 3)),
            ("b", birthday),
        ]));
    }
    let mut p = Params::new();
    p.insert("rows".into(), RuntimeValue::List(persons));
    write(
        &mut w,
        "UNWIND $rows AS r CREATE (n:P {mid: r.mid, k: r.k, b: r.b})",
        &p,
    )
    .await;
    write(
        &mut w,
        "MATCH (n:P) WHERE n.mid % 4 = 0 SET n:Q",
        &Params::new(),
    )
    .await;
    write(
        &mut w,
        "UNWIND range(0, 4) AS i CREATE (:C {mid: 1000 + i})",
        &Params::new(),
    )
    .await;
    let mut knows = Vec::new();
    for a in 0..people {
        for _ in 0..3 {
            let b = if rng.chance(4) {
                a
            } else {
                rng.below(people as u64) as i64
            };
            knows.push(map(vec![
                ("a", RuntimeValue::Integer(a)),
                ("b", RuntimeValue::Integer(b)),
            ]));
            if rng.chance(8) {
                // A parallel copy.
                knows.push(map(vec![
                    ("a", RuntimeValue::Integer(a)),
                    ("b", RuntimeValue::Integer(b)),
                ]));
            }
            if rng.chance(8) {
                // The reverse orientation.
                knows.push(map(vec![
                    ("a", RuntimeValue::Integer(b)),
                    ("b", RuntimeValue::Integer(a)),
                ]));
            }
        }
    }
    let mut locs = Vec::new();
    for a in 0..people {
        for _ in 0..(1 + rng.below(2)) {
            locs.push(map(vec![
                ("a", RuntimeValue::Integer(a)),
                ("c", RuntimeValue::Integer(1000 + rng.below(5) as i64)),
            ]));
        }
    }
    let create_k = "UNWIND $rows AS r MATCH (a:P {mid: r.a}) MATCH (b:P {mid: r.b}) \
                    CREATE (a)-[:K]->(b)";
    let create_l = "UNWIND $rows AS r MATCH (a:P {mid: r.a}) MATCH (c:C {mid: r.c}) \
                    CREATE (a)-[:LOC]->(c)";
    let split = knows.len() * 2 / 3;
    let mut rows = Params::new();
    rows.insert("rows".into(), RuntimeValue::List(knows[..split].to_vec()));
    write(&mut w, create_k, &rows).await;
    rows.insert("rows".into(), RuntimeValue::List(locs));
    write(&mut w, create_l, &rows).await;
    w.flush(schema()).await.unwrap();
    // A second SST, then the memtable: the rest, and some deletes.
    rows.insert(
        "rows".into(),
        RuntimeValue::List(knows[split..split + (knows.len() - split) / 2].to_vec()),
    );
    write(&mut w, create_k, &rows).await;
    w.flush(schema()).await.unwrap();
    rows.insert(
        "rows".into(),
        RuntimeValue::List(knows[split + (knows.len() - split) / 2..].to_vec()),
    );
    write(&mut w, create_k, &rows).await;
    write(
        &mut w,
        "MATCH (a:P)-[r:K]->(b:P) WHERE (a.mid * 7 + b.mid) % 13 = 3 DELETE r",
        &Params::new(),
    )
    .await;
    w
}

fn params() -> Params {
    let mut p = Params::new();
    p.insert("k".into(), RuntimeValue::Integer(1));
    p.insert("month".into(), RuntimeValue::Integer(3));
    p.insert("n".into(), RuntimeValue::Integer(4));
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
    let _switches = Switches::set(on);
    let plan = plan_of(w, q);
    let snapshot = w.snapshot();
    execute_with_limits(&plan, &snapshot, &params(), None, None)
        .await
        .map(|rows| rows_text(&rows))
        .map_err(|e| e.to_string())
}

const QUERIES: &[&str] = &[
    // C1: Filters between the DISTINCT and the endpoint BFS.
    "MATCH (a:P {k: $k})-[:K*1..2]-(f) WHERE NOT a = f WITH DISTINCT f RETURN f.mid AS m",
    "MATCH (a:P {k: $k})-[:K*1..2]-(f:P) WHERE NOT (a = f) WITH DISTINCT f RETURN f.mid AS m",
    "MATCH (a:P)-[:K*1..2]-(f:Q) WHERE f.mid <> a.mid + 1 RETURN DISTINCT f.mid AS m",
    "MATCH (a:P)-[:K*0..2]-(f) WHERE f.k > a.k RETURN DISTINCT f.mid AS m",
    "MATCH (a:P {k: 0})-[:K*1..3]->(f) WHERE f.k <> a.k AND f.mid > 2 RETURN DISTINCT f.mid AS m",
    "MATCH (a:P {k: $k})-[:K*1..2]-(f) WHERE NOT a = f RETURN DISTINCT f.mid AS m ORDER BY m DESC",
    "MATCH (a:P)-[:K*1..2]-(f) WHERE 10 / (f.k - a.k) > 1 RETURN DISTINCT f.mid AS m",
    "MATCH (a:P {k: $k})-[ks:K*1..2]-(f) WHERE size(ks) > 1 RETURN DISTINCT f.mid AS m",
    "MATCH (a:P)-[:K*1..2]-(f) WHERE rand() < 2 RETURN DISTINCT f.mid AS m",
    "MATCH (a:P {k: $k})-[:K*1..2]-(f) WHERE NOT a = f WITH DISTINCT f \
     MATCH (f)-[:LOC]->(c:C) RETURN c.mid AS c, count(*) AS n",
    // C2: chains of row-local operators, and the exact length two.
    "MATCH (a:P)-[:K*2..2]-(f) RETURN DISTINCT f.mid AS m",
    "MATCH (a:P)-[:K*2..2]->(f:Q) WITH DISTINCT a, f RETURN a.mid AS a, f.mid AS f",
    "MATCH (a:P {k: $k})-[:K*2..2]-(f) WITH DISTINCT f, a RETURN f.mid AS f, a.mid AS a",
    "MATCH (a:P {k: $k})-[:K*2..2]-(f), (f)-[:LOC]->(c:C) \
     WHERE NOT f = a AND NOT (f)-[:K]-(a) \
     WITH a, c, f, f.mid % 7 AS bd WHERE bd > 2 \
     WITH DISTINCT f, c, a RETURN f.mid AS f, c.mid AS c, a.mid AS a",
    "MATCH (a:P {k: $k})-[:K*2..2]-(f), (f)-[:LOC]->(c:C) \
     WHERE NOT f = a AND NOT (f)-[:K]-(a) \
     WITH a, c, f, datetime({epochMillis: f.b}) AS bd \
     WHERE (bd.month = $month AND bd.day >= 10) OR (bd.month = ($month % 12) + 1 AND bd.day < 20) \
     WITH DISTINCT f, c, a \
     OPTIONAL MATCH (f)<-[:K]-(x:Q) WITH f, c, collect(x) AS xs, a \
     RETURN f.mid AS f, c.mid AS c, size(xs) AS n ORDER BY n DESC, f ASC LIMIT 7",
    "MATCH (a:P {k: $k})-[:K*1..2]-(f)-[:LOC]->(c) WITH DISTINCT f, c RETURN f.mid AS f, c.mid AS c",
    "MATCH (a:P)-[:K*0..2]-(f) WHERE a.k = 2 WITH DISTINCT a.mid AS am, f.mid AS fm RETURN am, fm",
    "MATCH (a:P {k: $k})-[r:K]-(x), (x)-[:K*2..2]-(f) WITH DISTINCT f, a RETURN f.mid AS f, a.mid AS a",
    "MATCH (a:P {k: $k})-[:K*2..2]-(f) WITH a, f, f.mid * 2 AS d WHERE d > 10 \
     WITH DISTINCT f, d RETURN f.mid AS f, d",
    "MATCH (a:P {k: $k})-[:K*2..2]-(f) WITH a, f WHERE EXISTS { MATCH (f)-[:LOC]->(:C) } \
     WITH DISTINCT a, f RETURN a.mid AS a, f.mid AS f",
    "MATCH (a:P {k: $k})-[ks:K*2..2]-(f) WITH DISTINCT f, size(ks) AS n RETURN f.mid AS f, n",
    "MATCH (a:P)-[:K*2..2]-(f) WITH DISTINCT f, a.mid + rand() * 0 AS z RETURN f.mid AS f",
    // D1: a filter on a computed alias, with values that make it raise.
    "MATCH (a:P {k: $k})-[:K]-(f) WITH a, f, datetime({epochMillis: f.b}) AS bd \
     WHERE bd.month = $month RETURN a.mid AS a, f.mid AS f",
    "MATCH (a:P {k: $k})-[:K]-(f)-[:LOC]->(c:C) WITH a, c, f, toInteger(f.mid) % 5 AS r \
     WHERE r = 2 OR c.mid = 1001 RETURN a.mid AS a, f.mid AS f, c.mid AS c",
    // F1: DISTINCT and grouping keys of nodes, integers and other kinds.
    "MATCH (a:P)-[:K]-(b) WITH DISTINCT a, b RETURN a.mid AS a, b.mid AS b",
    "MATCH (a:P)-[:K]-(b) RETURN a, count(*) AS c",
    "MATCH (a:P)-[:K]-(b) RETURN a.k AS k, b.k AS bk, collect(b.mid) AS ms",
    "UNWIND [1, 1.0, '1', null, true, [1], {a: 1}, 1, -0.0, 0.0, false] AS x RETURN DISTINCT x",
    "UNWIND [1, 1.0, '1', null, true, 1, null, 'a', [1, 2], [1, 2]] AS x RETURN x, count(*) AS c",
    "MATCH (a:P)-[:K]-(b) RETURN a, b.k AS bk, count(*) AS c, count(DISTINCT b) AS d",
];

#[tokio::test]
async fn traversal_shapes_answer_as_without_them() {
    let _serial = serial();
    let before: Vec<u64> = EndpointRoute::ALL
        .iter()
        .map(|route| thread_route_count(*route))
        .collect();
    for seed in 1..=4u64 {
        // Seed 4: some birthdays are strings, so the datetime filter raises.
        let w = graph(seed, 30, if seed == 4 { 6 } else { 0 }).await;
        for q in QUERIES {
            let expected = run(&w, q, false).await;
            let got = run(&w, q, true).await;
            assert_eq!(got, expected, "seed {seed}: {q}");
        }
    }
    // Every route served.
    for (route, before) in EndpointRoute::ALL.iter().zip(before) {
        assert!(
            thread_route_count(*route) > before,
            "route {} never served",
            route.label()
        );
    }
}

#[tokio::test]
async fn the_comparison_is_not_vacuous() {
    let _serial = serial();
    let w = graph(2, 30, 0).await;
    for q in [QUERIES[0], QUERIES[10], QUERIES[13]] {
        let rows = run(&w, q, true).await.unwrap();
        assert!(rows.len() > 3, "{q}: {rows:?}");
    }
    let w = graph(4, 30, 6).await;
    let err = run(&w, QUERIES[14], true).await;
    assert!(err.is_err(), "{err:?}");
    let err = run(&w, QUERIES[6], true).await;
    assert!(err.is_err(), "{err:?}");
}

#[tokio::test]
async fn a_pushed_limit_over_the_endpoint_bfs_returns_the_prefix() {
    // 3.7 counted an endpoint once per seed that reached it against the
    // LIMIT, and could stop with fewer distinct rows than asked for.
    let _serial = serial();
    for seed in 1..=4u64 {
        let w = graph(seed, 40, 0).await;
        for (limited, full) in [
            (
                "MATCH (a:P)-[:K*1..2]-(f) RETURN DISTINCT f.mid AS m LIMIT 25",
                "MATCH (a:P)-[:K*1..2]-(f) RETURN DISTINCT f.mid AS m",
            ),
            (
                "MATCH (a:P)-[:K*1..2]-(f) WHERE f.k <> a.k RETURN DISTINCT f.mid AS m LIMIT 20",
                "MATCH (a:P)-[:K*1..2]-(f) WHERE f.k <> a.k RETURN DISTINCT f.mid AS m",
            ),
        ] {
            for on in [true, false] {
                let full = run(&w, full, on).await.unwrap();
                let limited = run(&w, limited, on).await.unwrap();
                let n = limited.len();
                assert_eq!(limited, full[..n.min(full.len())].to_vec(), "{seed}");
                assert_eq!(n, full.len().min(if n == 25 { 25 } else { 20 }), "{seed}");
            }
        }
    }
}

#[tokio::test]
async fn the_exact_length_two_walk_binds_each_endpoint_once() {
    let _serial = serial();
    let w = graph(3, 60, 0).await;
    let q = "MATCH (a:P {k: $k})-[:K*2..2]-(f) WITH DISTINCT f, a RETURN f.mid AS f, a.mid AS a";
    let hydrated = |on: bool| {
        let w = &w;
        async move {
            let before = thread_expand_hydrated_ids();
            let rows = run(w, q, on).await.unwrap();
            (rows, thread_expand_hydrated_ids() - before)
        }
    };
    let walked_before = thread_route_count(EndpointRoute::ChainExact2);
    let (on_rows, on_hydrated) = hydrated(true).await;
    assert!(thread_route_count(EndpointRoute::ChainExact2) > walked_before);
    let (off_rows, off_hydrated) = hydrated(false).await;
    assert_eq!(on_rows, off_rows);
    assert!(
        on_hydrated < off_hydrated,
        "the walk resolves distinct endpoints only ({on_hydrated} vs {off_hydrated})"
    );
}

#[tokio::test]
async fn the_endpoint_bfs_keeps_the_plain_paths_endpoints_and_order() {
    // The 3.7 BFS claimed a node's slot in a level before the trail check:
    // the walk back to the seed along the relationship it left by took the
    // seed's slot, and the return through a second relationship was dropped.
    // Compared here with the plain path (a key that reads the seed keeps the
    // BFS out; the switches are off so no 3.8 route takes it either).
    let _serial = serial();
    for seed in 1..=4u64 {
        let w = graph(seed, 30, 0).await;
        for start in 0..30 {
            let bfs =
                format!("MATCH (a:P {{mid: {start}}})-[:K*1..2]-(f) RETURN DISTINCT f.mid AS m");
            let plain = format!(
                "MATCH (a:P {{mid: {start}}})-[:K*1..2]-(f) RETURN DISTINCT f.mid AS m, a.mid - a.mid AS z"
            );
            let bfs = run(&w, &bfs, false).await.unwrap();
            let plain: Vec<String> = run(&w, &plain, false)
                .await
                .unwrap()
                .into_iter()
                .map(|row| row.replace(", \"z\": Integer(0)", ""))
                .collect();
            assert_eq!(bfs, plain, "seed {seed} start {start}");
        }
    }
    // The smallest case: two relationships between a and b.
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let paths = NamespacePaths::new("tenants", NamespaceId::new("shapes-two").unwrap());
    let mut w = WriterSession::open(store, paths).await.unwrap();
    write(
        &mut w,
        "CREATE (a:P {mid: 0})-[:K]->(b:P {mid: 1}), (b)-[:K]->(a)",
        &Params::new(),
    )
    .await;
    let rows = run(
        &w,
        "MATCH (a:P {mid: 0})-[:K*1..2]-(f) RETURN DISTINCT f.mid AS m",
        true,
    )
    .await
    .unwrap();
    assert_eq!(rows, vec!["{\"m\": Integer(1)}", "{\"m\": Integer(0)}"]);
}

#[tokio::test]
async fn the_new_routes_keep_out_of_undirected_walks_past_two_hops() {
    // Undirected, the endpoint BFS proves the seed is its own endpoint only
    // through two relationships to one neighbour; a triangle back to the
    // seed (three hops) is pruned by its visited set. The 3.8 routes take a
    // range past two hops only when a Filter drops the seed.
    let _serial = serial();
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let paths = NamespacePaths::new("tenants", NamespaceId::new("shapes-tri").unwrap());
    let mut w = WriterSession::open(store, paths).await.unwrap();
    write(
        &mut w,
        "CREATE (a:P {mid: 0, k: 1})-[:K]->(b:P {mid: 1, k: 1}), (b)-[:K]->(c:P {mid: 2, k: 1}), \
         (c)-[:K]->(a), (c)-[:K]->(:P {mid: 3, k: 1}), (a)-[:LOC]->(:C {mid: 9})",
        &Params::new(),
    )
    .await;
    let m = |n: i64| format!("{{\"m\": Integer({n})}}");
    for q in [
        // A Filter that keeps the seed: the plain path.
        "MATCH (a:P {mid: 0})-[:K*1..3]-(f) WHERE f.k = a.k RETURN DISTINCT f.mid AS m",
        // A chain that keeps the seed: the plain path.
        "MATCH (a:P {mid: 0})-[:K*1..3]-(f)-[:LOC]->(g) WITH DISTINCT f, a RETURN f.mid AS m",
    ] {
        let mut rows = run(&w, q, true).await.unwrap();
        rows.sort();
        rows.dedup();
        assert!(rows.contains(&m(0)), "{q}: {rows:?}");
        let mut plain = run(&w, q, false).await.unwrap();
        plain.sort();
        plain.dedup();
        assert_eq!(rows, plain, "{q}");
    }
    let before = thread_route_count(EndpointRoute::BfsFiltered);
    let rows = run(
        &w,
        "MATCH (a:P {mid: 0})-[:K*1..3]-(f) WHERE NOT a = f AND f.k = 1 RETURN DISTINCT f.mid AS m",
        true,
    )
    .await
    .unwrap();
    assert_eq!(rows, vec![m(1), m(2), m(3)]);
    assert!(thread_route_count(EndpointRoute::BfsFiltered) > before);
}

#[tokio::test]
async fn a_filter_on_a_computed_alias_gets_a_tolerant_copy_below() {
    let _serial = serial();
    let w = graph(1, 30, 0).await;
    let q = "MATCH (a:P {k: $k})-[:K*2..2]-(f), (f)-[:LOC]->(c:C) \
             WHERE NOT f = a AND NOT (f)-[:K]-(a) \
             WITH a, c, f, datetime({epochMillis: f.b}) AS bd \
             WHERE (bd.month = $month AND bd.day >= 10) OR (bd.month = ($month % 12) + 1 AND bd.day < 20) \
             WITH DISTINCT f, c, a RETURN f.mid AS f";
    let explain = |on: bool| {
        let _switches = Switches::set(on);
        namidb_query::plan::explain::explain(&plan_of(&w, q))
    };
    let before = namidb_query::optimize::pushdown::tolerant_copies_planned();
    let on = explain(true);
    assert!(namidb_query::optimize::pushdown::tolerant_copies_planned() > before);
    let off = explain(false);
    assert!(!off.contains("prefilter"), "{off}");
    // The copy sits below the anti-join, right above the two-hop Expand,
    // and the filter itself stays above the projection.
    let lines: Vec<&str> = on.lines().collect();
    let at = |needle: &str| {
        lines
            .iter()
            .position(|l| l.contains(needle))
            .unwrap_or_else(|| panic!("{needle} not in\n{on}"))
    };
    let copy = at("(prefilter)");
    assert!(copy > at("AntiSemiApply"), "{on}");
    assert!(copy < at("length=2"), "{on}");
    assert!(at("Filter ((((bd.month") < at("Project [a=a"), "{on}");
    // One copy, however many optimizer rounds ran.
    assert_eq!(on.matches("prefilter").count(), 1, "{on}");
}
