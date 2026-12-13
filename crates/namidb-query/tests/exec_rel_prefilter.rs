//! Relationship predicates and values on the adjacency read (3.8,
//! `exec::rel_prefilter`): every query runs with the prefilter and the
//! projection each on and off, on randomised graphs (mixed property kinds,
//! absent and null properties, declared and schemaless properties, parallel
//! relationships, self-loops, rows in two SSTs and in the memtable, updates
//! and deletes), and the rows (in order) or the error must be the ones both
//! switches off give. Plus: a refused relationship's far node is never
//! hydrated, and the counters move.

// Tests serialise on a process-wide std mutex (they share the counters).
#![allow(clippy::await_holding_lock)]

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex, MutexGuard};

use namidb_core::id::NamespaceId;
use namidb_core::schema::{DataType, EdgeTypeDef, LabelDef, PropertyDef, Schema, SchemaBuilder};
use namidb_query::cost::StatsCatalog;
use namidb_query::exec::graph_routes::thread_expand_hydrated_ids;
use namidb_query::exec::rel_prefilter::{
    rel_prefilter_counters, rel_projection_expands, set_rel_prefilter_for_tests,
    set_rel_projection_for_tests,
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

/// Sets both switches for the current thread; restores them when dropped.
struct Switches;

impl Switches {
    fn set(prefilter: bool, projection: bool) -> Self {
        set_rel_prefilter_for_tests(Some(prefilter));
        set_rel_projection_for_tests(Some(projection));
        Switches
    }
}

impl Drop for Switches {
    fn drop(&mut self) {
        set_rel_prefilter_for_tests(None);
        set_rel_projection_for_tests(None);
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

fn schema(declared: bool) -> Schema {
    let rel_props = if declared {
        vec![PropertyDef::new("x", DataType::Int64, true).unwrap()]
    } else {
        Vec::new()
    };
    let mut builder = SchemaBuilder::new();
    for name in ["P", "F"] {
        builder = builder
            .label(LabelDef {
                name: name.into(),
                properties: vec![],
            })
            .unwrap();
    }
    builder
        .edge_type(EdgeTypeDef {
            name: "M".into(),
            src_label: "F".into(),
            dst_label: "P".into(),
            properties: rel_props,
        })
        .unwrap()
        .edge_type(EdgeTypeDef {
            name: "K".into(),
            src_label: "P".into(),
            dst_label: "P".into(),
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

/// A relationship property of mixed kinds: mostly integers, some floats,
/// strings, booleans, and absent (a null is not stored).
fn mixed(rng: &mut Rng) -> RuntimeValue {
    match rng.below(20) {
        0..=12 => RuntimeValue::Integer(rng.below(10) as i64),
        13 | 14 => RuntimeValue::Float(rng.below(20) as f64 / 2.0),
        15 => RuntimeValue::String(["a", "b", "ab", "m"][rng.below(4) as usize].into()),
        16 => RuntimeValue::Bool(rng.chance(50)),
        _ => RuntimeValue::Null,
    }
}

async fn graph(seed: u64) -> WriterSession {
    let mut rng = Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1);
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let paths = NamespacePaths::new(
        "tenants",
        NamespaceId::new(format!("relpre-{seed}")).unwrap(),
    );
    let mut w = WriterSession::open(store, paths).await.unwrap();
    let declared = seed.is_multiple_of(2);
    let people = 24i64;
    let forums = 10i64;
    let mut p = Params::new();
    p.insert("np".into(), RuntimeValue::Integer(people - 1));
    p.insert("nf".into(), RuntimeValue::Integer(forums - 1));
    write(
        &mut w,
        "UNWIND range(0, $np) AS i CREATE (:P {mid: i, k: i % 3})",
        &p,
    )
    .await;
    write(
        &mut w,
        "UNWIND range(0, $nf) AS i CREATE (:F {mid: 100 + i, title: 't' + toString(i)})",
        &p,
    )
    .await;
    let mut members = Vec::new();
    for f in 0..forums {
        for person in 0..people {
            if rng.chance(45) {
                members.push(map(vec![
                    ("f", RuntimeValue::Integer(100 + f)),
                    ("p", RuntimeValue::Integer(person)),
                    ("d", mixed(&mut rng)),
                    ("x", RuntimeValue::Integer(rng.below(5) as i64)),
                ]));
                // A parallel relationship of the same pair.
                if rng.chance(15) {
                    members.push(map(vec![
                        ("f", RuntimeValue::Integer(100 + f)),
                        ("p", RuntimeValue::Integer(person)),
                        ("d", mixed(&mut rng)),
                        ("x", RuntimeValue::Integer(rng.below(5) as i64)),
                    ]));
                }
            }
        }
    }
    let mut knows = Vec::new();
    for a in 0..people {
        for _ in 0..3 {
            let b = if rng.chance(5) {
                a
            } else {
                rng.below(people as u64) as i64
            };
            let s = if rng.chance(15) {
                RuntimeValue::Null
            } else {
                RuntimeValue::Integer(rng.below(10) as i64)
            };
            knows.push(map(vec![
                ("a", RuntimeValue::Integer(a)),
                ("b", RuntimeValue::Integer(b)),
                ("s", s),
            ]));
        }
    }
    let split_m = members.len() * 2 / 3;
    let split_k = knows.len() * 2 / 3;
    let create_m = "UNWIND $rows AS r MATCH (f:F {mid: r.f}) MATCH (p:P {mid: r.p}) \
                    CREATE (f)-[:M {d: r.d, x: r.x}]->(p)";
    let create_k = "UNWIND $rows AS r MATCH (a:P {mid: r.a}) MATCH (b:P {mid: r.b}) \
                    CREATE (a)-[:K {s: r.s}]->(b)";
    let mut rows = Params::new();
    rows.insert(
        "rows".into(),
        RuntimeValue::List(members[..split_m].to_vec()),
    );
    write(&mut w, create_m, &rows).await;
    rows.insert("rows".into(), RuntimeValue::List(knows[..split_k].to_vec()));
    write(&mut w, create_k, &rows).await;
    w.flush(schema(declared)).await.unwrap();
    // A second SST: newer values for some relationships.
    write(
        &mut w,
        "MATCH (f:F)-[r:M]->(p:P) WHERE (f.mid + p.mid) % 5 = 1 SET r.d = p.mid % 10",
        &Params::new(),
    )
    .await;
    w.flush(schema(declared)).await.unwrap();
    // The memtable: the rest of the relationships, updates and deletes.
    rows.insert(
        "rows".into(),
        RuntimeValue::List(members[split_m..].to_vec()),
    );
    write(&mut w, create_m, &rows).await;
    rows.insert("rows".into(), RuntimeValue::List(knows[split_k..].to_vec()));
    write(&mut w, create_k, &rows).await;
    write(
        &mut w,
        "MATCH (f:F)-[r:M]->(p:P) WHERE (f.mid * 3 + p.mid) % 7 = 2 SET r.d = 'z'",
        &Params::new(),
    )
    .await;
    write(
        &mut w,
        "MATCH (f:F)-[r:M]->(p:P) WHERE (f.mid + 2 * p.mid) % 11 = 0 DELETE r",
        &Params::new(),
    )
    .await;
    w
}

fn params() -> Params {
    let mut p = Params::new();
    p.insert("lo".into(), RuntimeValue::Integer(3));
    p.insert("hi".into(), RuntimeValue::Integer(7));
    p.insert("flo".into(), RuntimeValue::Float(2.5));
    p.insert("s".into(), RuntimeValue::String("ab".into()));
    p.insert(
        "set".into(),
        RuntimeValue::List(vec![
            RuntimeValue::Integer(1),
            RuntimeValue::Integer(4),
            RuntimeValue::String("a".into()),
            RuntimeValue::Float(1.5),
        ]),
    );
    p.insert("k".into(), RuntimeValue::Integer(0));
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

async fn run(
    w: &WriterSession,
    q: &str,
    prefilter: bool,
    projection: bool,
) -> Result<Vec<String>, String> {
    let _switches = Switches::set(prefilter, projection);
    let plan = plan_of(w, q);
    let snapshot = w.snapshot();
    execute_with_limits(&plan, &snapshot, &params(), None, None)
        .await
        .map(|rows| rows_text(&rows))
        .map_err(|e| e.to_string())
}

const QUERIES: &[&str] = &[
    // The row Expand, with and without an order.
    "MATCH (f:F)-[r:M]->(p:P) WHERE r.d > $lo RETURN f.mid AS f, p.mid AS p, r.d AS d, r.x AS x \
     ORDER BY f, p, d, x",
    "MATCH (f:F)-[r:M]->(p:P) WHERE r.d >= $lo AND r.d < $hi RETURN f.mid AS f, p.mid AS p, r.x AS x",
    "MATCH (p:P)<-[r:M]-(f:F) WHERE r.d < $flo RETURN p.mid AS p, f.title AS t, r.d AS d",
    "MATCH (f:F)-[r:M]->(p:P) WHERE r.d IN $set RETURN f.mid AS f, p.mid AS p, r.d AS d",
    "MATCH (f:F)-[r:M]->(p:P) WHERE r.d IN [2, 'a', 5.0] RETURN f.mid AS f, p.mid AS p",
    "MATCH (f:F)-[r:M]->(p:P) WHERE r.d = $s OR r.d STARTS WITH 'a' RETURN f.mid AS f, p.mid AS p",
    "MATCH (f:F)-[r:M]->(p:P) WHERE r.d IS NULL RETURN f.mid AS f, p.mid AS p, r.x AS x",
    "MATCH (f:F)-[r:M]->(p:P) WHERE r.d IS NOT NULL AND r.x <> 2 RETURN f.mid AS f, p.mid AS p",
    "MATCH (f:F)-[r:M]->(p:P) WHERE r.nope = 1 RETURN f.mid AS f",
    "MATCH (f:F)-[r:M]->(p:P) WHERE r.d > 2 AND p.k = $k RETURN f.mid AS f, p.mid AS p",
    "MATCH (f:F)-[r:M]->(p:P) WHERE p.k = $k AND r.d > 2 RETURN f.mid AS f, p.mid AS p",
    "MATCH (f:F)-[r:M]->(p:P) WHERE r.d > f.mid - 100 RETURN f.mid AS f, p.mid AS p",
    // The whole relationship, or reads the projection must not narrow.
    "MATCH (f:F)-[r:M]->(p:P) WHERE r.d > $lo RETURN r, p.mid AS p",
    "MATCH (f:F)-[r:M]->(p:P) WHERE r.x IS NOT NULL RETURN properties(r) AS pr, keys(r) AS ks",
    "MATCH (f:F)-[r:M]->(p:P) RETURN f.mid AS f, p.mid AS p, r{.d} AS m1, r{.*} AS m2, type(r) AS t \
     ORDER BY f, p",
    "MATCH (f:F)-[r:M]->(p:P) WHERE r.d > $lo RETURN startNode(r).mid AS s, endNode(r).mid AS e, \
     id(r) AS i",
    "MATCH (f:F)-[r:M]->(p:P) WITH r, p WHERE r.d > 1 RETURN r.d AS d, p.mid AS p",
    "MATCH (f:F)-[r:M]->(p:P) WHERE r._id IS NOT NULL AND r.d > 1 RETURN count(*) AS c",
    "MATCH (f:F)-[r:M]->(p:P) WITH f, collect(r) AS rs RETURN f.mid AS f, size(rs) AS n ORDER BY f",
    // Aggregates over the hop (fused and columnar routes).
    "MATCH (f:F)-[r:M]->(p:P) WHERE r.d > $lo RETURN f.mid AS f, count(*) AS c, collect(p.mid) AS ps \
     ORDER BY f",
    "MATCH (f:F)-[r:M]->(p:P) WHERE r.d > $lo RETURN count(*) AS c, sum(r.x) AS sx",
    "MATCH (p:P)<-[r:M]-(f:F) WHERE r.d <= $hi RETURN p.mid AS p, count(f) AS c, max(r.d) AS m",
    "MATCH (a:P {k: $k})-[:K*1..2]-(fr:P) WHERE NOT a = fr WITH DISTINCT fr \
     MATCH (fr)<-[m:M]-(f:F) WHERE m.d > $lo WITH f, collect(fr) AS frs \
     RETURN f.mid AS f, size(frs) AS n ORDER BY n DESC, f",
    "MATCH (a:P {k: $k})-[:K*1..2]-(fr:P) WHERE NOT a = fr WITH DISTINCT fr \
     MATCH (fr)<-[m:M]-(f:F) WHERE m.d > $lo WITH f, collect(fr) AS frs \
     OPTIONAL MATCH (f)-[:M]->(x:P) WHERE x IN frs WITH f, count(x) AS c \
     RETURN f.title AS t, c ORDER BY c DESC, f.mid ASC LIMIT 5",
    // Chains (streamed pipeline) and top-k.
    "MATCH (a:P)-[k:K]->(b:P)<-[m:M]-(f:F) WHERE k.s < $hi AND m.d > $lo \
     RETURN a.mid AS a, b.mid AS b, f.mid AS f ORDER BY a, b, f LIMIT 15",
    "MATCH (a:P)-[k:K]->(b:P)<-[m:M]-(f:F) WHERE k.s < $hi AND m.d > $lo \
     RETURN a.mid AS a, b.mid AS b, f.mid AS f, m.x AS x",
    "MATCH (a:P {k: $k})-[k:K]->(b:P) WHERE k.s > 2 RETURN b.mid AS b, k.s AS s \
     ORDER BY s DESC, b LIMIT 4",
    // OPTIONAL: the pushed copy must not change what is padded.
    "MATCH (p:P) OPTIONAL MATCH (p)<-[m:M]-(f:F) WHERE m.d > $lo \
     RETURN p.mid AS p, f.mid AS f, m.d AS d ORDER BY p, f, d",
    "MATCH (p:P) OPTIONAL MATCH (p)<-[m:M]-(f:F) WHERE m.d IS NULL \
     RETURN p.mid AS p, f.mid AS f ORDER BY p, f",
    // Expand-into and undirected hops (self-loops).
    "MATCH (f:F)-[:M]->(p:P) WITH DISTINCT f, p MATCH (f)-[r:M]->(p) WHERE r.d > 1 \
     RETURN f.mid AS f, p.mid AS p, r.d AS d ORDER BY f, p, d",
    "MATCH (a:P)-[k:K]-(b:P) WHERE k.s >= 5 RETURN a.mid AS a, b.mid AS b, k.s AS s ORDER BY a, b, s",
    "MATCH (a:P)-[k:K]-(b:P) WHERE k.s IS NULL RETURN count(*) AS c",
    // A variable-length relationship list is never pushed.
    "MATCH (a:P {k: $k})-[ks:K*1..2]->(b:P) WHERE all(k IN ks WHERE k.s > 1) \
     RETURN a.mid AS a, b.mid AS b ORDER BY a, b",
    // Errors raised by a predicate stay errors.
    "MATCH (f:F)-[r:M]->(p:P) WHERE r.d / (r.x - 2) > 1 RETURN count(*) AS c",
    "MATCH (f:F)-[r:M]->(p:P) WHERE r.d > 1 AND r.d / (r.x - 2) >= 0 RETURN count(*) AS c",
    "MATCH (f:F)-[r:M]->(p:P) WHERE toInteger(r.d) > 1 RETURN f.mid AS f, p.mid AS p",
];

#[tokio::test]
async fn relationship_reads_answer_as_without_them() {
    let _serial = serial();
    let (_, dropped_before) = rel_prefilter_counters();
    let projected_before = rel_projection_expands();
    for seed in 1..=4u64 {
        let w = graph(seed).await;
        for q in QUERIES {
            let expected = run(&w, q, false, false).await;
            for (prefilter, projection) in [(true, true), (true, false), (false, true)] {
                let got = run(&w, q, prefilter, projection).await;
                assert_eq!(
                    got, expected,
                    "seed {seed} prefilter={prefilter} projection={projection}: {q}"
                );
            }
        }
    }
    // Both changes took part (the comparison is not vacuous).
    assert!(rel_prefilter_counters().1 > dropped_before);
    assert!(rel_projection_expands() > projected_before);
}

#[tokio::test]
async fn some_queries_return_rows_and_some_raise() {
    // Guards the differential test against a vacuous graph.
    let _serial = serial();
    let w = graph(2).await;
    let rows = run(&w, QUERIES[0], true, true).await.unwrap();
    assert!(rows.len() > 5, "{rows:?}");
    let err = run(
        &w,
        "MATCH (f:F)-[r:M]->(p:P) WHERE r.d / (r.x - 2) > 1 RETURN count(*) AS c",
        true,
        true,
    )
    .await;
    assert!(err.is_err(), "{err:?}");
}

/// One person, a member of 300 forums with join dates 0..300: only the
/// forums of the relationships the filter keeps are hydrated.
async fn memberships() -> WriterSession {
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let paths = NamespacePaths::new("tenants", NamespaceId::new("relpre-work").unwrap());
    let mut w = WriterSession::open(store, paths).await.unwrap();
    write(
        &mut w,
        "CREATE (:P {mid: 0}) WITH 1 AS one UNWIND range(0, 299) AS i \
         CREATE (:F {mid: 100 + i, title: 't' + toString(i), body: 'x'})",
        &Params::new(),
    )
    .await;
    write(
        &mut w,
        "MATCH (p:P {mid: 0}) MATCH (f:F) CREATE (f)-[:M {d: f.mid - 100, x: 1}]->(p)",
        &Params::new(),
    )
    .await;
    w.flush(schema(false)).await.unwrap();
    w
}

async fn hydrated(w: &WriterSession, q: &str, on: bool) -> (Vec<String>, u64) {
    let _switches = Switches::set(on, on);
    // 3.8 (Q8): late binding would defer the forum past the grouping and
    // hide what the prefilter saves; this measures the prefilter alone.
    namidb_query::exec::late_bind::set_for_tests(Some(false));
    let plan = plan_of(w, q);
    let snapshot = w.snapshot();
    let mut p = Params::new();
    p.insert("lo".into(), RuntimeValue::Integer(289));
    let before = thread_expand_hydrated_ids();
    let rows = execute_with_limits(&plan, &snapshot, &p, None, None)
        .await
        .unwrap();
    namidb_query::exec::late_bind::set_for_tests(None);
    (rows_text(&rows), thread_expand_hydrated_ids() - before)
}

#[tokio::test]
async fn refused_relationships_do_not_hydrate_their_far_node() {
    let _serial = serial();
    let w = memberships().await;
    for q in [
        "MATCH (p:P {mid: 0})<-[m:M]-(f:F) WHERE m.d > $lo RETURN f.title AS t ORDER BY t",
        "MATCH (p:P {mid: 0})<-[m:M]-(f:F) WHERE m.d > $lo RETURN f.title AS t, count(*) AS c \
         ORDER BY t",
        "MATCH (p:P {mid: 0})<-[m:M]-(f:F) WHERE m.d > $lo WITH f, collect(p) AS ps \
         RETURN f.title AS t, size(ps) AS n ORDER BY t",
    ] {
        let (kept_before, dropped_before) = rel_prefilter_counters();
        let projected_before = rel_projection_expands();
        let (on_rows, on_hydrated) = hydrated(&w, q, true).await;
        let (kept_after, dropped_after) = rel_prefilter_counters();
        let (off_rows, off_hydrated) = hydrated(&w, q, false).await;
        assert_eq!(on_rows, off_rows, "{q}");
        assert_eq!(on_rows.len(), 10, "{q}: {on_rows:?}");
        assert!(
            off_hydrated >= 300,
            "{q}: without the prefilter every forum is hydrated ({off_hydrated})"
        );
        assert!(
            on_hydrated <= 10,
            "{q}: only the kept relationships' forums are hydrated ({on_hydrated})"
        );
        assert_eq!(dropped_after - dropped_before, 290, "{q}");
        assert_eq!(kept_after - kept_before, 10, "{q}");
        assert!(rel_projection_expands() > projected_before, "{q}");
    }
}
