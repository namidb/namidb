//! Late binding across Aggregate / TopN (3.8, `exec::late_bind`): every
//! query runs with late binding on and off, on randomised graphs (persons
//! with one or two labels, messages with and without content, likes with a
//! timestamp, rows in two SSTs and in the memtable), and the rows, in order
//! and with every node value compared whole (labels and properties), or the
//! error, must be the same. Plus: the hydrations run (the comparison is not
//! vacuous), and for the ic7 shape the nodes read above the grouping are the
//! groups', not the like rows'.

// Tests serialise on a process-wide std mutex (they share the counters).
#![allow(clippy::await_holding_lock)]

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex, MutexGuard};

use namidb_core::id::NamespaceId;
use namidb_core::schema::{EdgeTypeDef, LabelDef, Schema, SchemaBuilder};
use namidb_query::cost::StatsCatalog;
use namidb_query::exec::late_bind::{late_bind_counts, set_for_tests};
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

/// Sets the switch for the current thread; restores it when dropped.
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
    for name in ["P", "M", "X"] {
        builder = builder
            .label(LabelDef {
                name: name.into(),
                properties: vec![],
            })
            .unwrap();
    }
    for (name, src, dst) in [("K", "P", "P"), ("CR", "M", "P"), ("LIKES", "P", "M")] {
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

fn triples(list: &[(i64, i64, i64)]) -> RuntimeValue {
    RuntimeValue::List(
        list.iter()
            .map(|(a, b, t)| {
                map(vec![
                    ("a", RuntimeValue::Integer(*a)),
                    ("b", RuntimeValue::Integer(*b)),
                    ("t", RuntimeValue::Integer(*t)),
                ])
            })
            .collect(),
    )
}

/// `people` persons (`k` in 0..3, about one in four also labelled `X`),
/// up to `max_posts` messages each (content on about two in three, an
/// image name on the rest), random likes with a timestamp (ties included)
/// and random `K` relationships.
async fn graph(seed: u64, people: i64, max_posts: u64) -> WriterSession {
    let mut rng = Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1);
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let paths = NamespacePaths::new(
        "tenants",
        NamespaceId::new(format!("lbind-{seed}")).unwrap(),
    );
    let mut w = WriterSession::open(store, paths).await.unwrap();
    let mut plain = Vec::new();
    let mut tagged = Vec::new();
    for i in 0..people {
        let row = map(vec![
            ("mid", RuntimeValue::Integer(i)),
            ("k", RuntimeValue::Integer(i % 3)),
            ("name", RuntimeValue::String(format!("p{}", i % 17))),
            (
                "bio",
                RuntimeValue::String("x".repeat(1 + (i as usize % 40))),
            ),
        ]);
        if rng.chance(25) {
            tagged.push(row);
        } else {
            plain.push(row);
        }
    }
    let mut p = Params::new();
    p.insert("rows".into(), RuntimeValue::List(plain));
    write(
        &mut w,
        "UNWIND $rows AS r CREATE (n:P {mid: r.mid, k: r.k, name: r.name, bio: r.bio})",
        &p,
    )
    .await;
    p.insert("rows".into(), RuntimeValue::List(tagged));
    write(
        &mut w,
        "UNWIND $rows AS r CREATE (n:P:X {mid: r.mid, k: r.k, name: r.name, bio: r.bio})",
        &p,
    )
    .await;
    let mut posts = Vec::new();
    let mut creators = Vec::new();
    let mut next = 10_000i64;
    for a in 0..people {
        for _ in 0..rng.below(max_posts + 1) {
            let mut entries = vec![
                ("mid", RuntimeValue::Integer(next)),
                ("cd", RuntimeValue::Integer(1_000 + rng.below(50) as i64)),
            ];
            if rng.chance(66) {
                entries.push(("content", RuntimeValue::String(format!("c{next}"))));
            } else {
                entries.push(("image", RuntimeValue::String(format!("i{next}.png"))));
            }
            posts.push(map(entries));
            creators.push((next, a, 0));
            next += 1;
        }
    }
    p.insert("rows".into(), RuntimeValue::List(posts));
    write(
        &mut w,
        "UNWIND $rows AS r CREATE (n:M {mid: r.mid, cd: r.cd, content: r.content, image: r.image})",
        &p,
    )
    .await;
    let mut likes = Vec::new();
    for (post, _, _) in &creators {
        for _ in 0..rng.below(4) {
            likes.push((
                rng.below(people as u64) as i64,
                *post,
                2_000 + rng.below(30) as i64,
            ));
        }
    }
    let mut knows = Vec::new();
    for a in 0..people {
        for _ in 0..2 {
            knows.push((a, rng.below(people as u64) as i64, 0));
        }
    }
    let create_cr = "UNWIND $rows AS r MATCH (m:M {mid: r.a}) MATCH (p:P {mid: r.b}) \
                     CREATE (m)-[:CR]->(p)";
    let create_likes = "UNWIND $rows AS r MATCH (p:P {mid: r.a}) MATCH (m:M {mid: r.b}) \
                        CREATE (p)-[:LIKES {t: r.t}]->(m)";
    let create_k = "UNWIND $rows AS r MATCH (a:P {mid: r.a}) MATCH (b:P {mid: r.b}) \
                    CREATE (a)-[:K]->(b)";
    let half = likes.len() / 2;
    let mut rows = Params::new();
    rows.insert("rows".into(), triples(&creators));
    write(&mut w, create_cr, &rows).await;
    rows.insert("rows".into(), triples(&likes[..half]));
    write(&mut w, create_likes, &rows).await;
    w.flush(schema()).await.unwrap();
    rows.insert("rows".into(), triples(&knows));
    write(&mut w, create_k, &rows).await;
    w.flush(schema()).await.unwrap();
    // The memtable: the other likes, and changed properties.
    rows.insert("rows".into(), triples(&likes[half..]));
    write(&mut w, create_likes, &rows).await;
    write(
        &mut w,
        "MATCH (p:P) WHERE p.mid % 5 = 2 SET p.name = 'renamed', p.extra = p.mid",
        &Params::new(),
    )
    .await;
    w
}

fn params() -> Params {
    let mut p = Params::new();
    p.insert("k".into(), RuntimeValue::Integer(1));
    p.insert("n".into(), RuntimeValue::Integer(4));
    p.insert("pid".into(), RuntimeValue::Integer(3));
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

const IC7: &str = "MATCH (person:P {mid: $pid})<-[:CR]-(message:M)<-[like:LIKES]-(liker:P) \
     WITH liker, message, like.t AS likeTime, person \
     ORDER BY likeTime DESC, toInteger(message.mid) ASC \
     WITH liker, head(collect({msg: message, likeTime: likeTime})) AS latestLike, person \
     RETURN liker.mid AS personId, liker.name AS personFirstName, liker.bio AS personLastName, \
            latestLike.likeTime AS likeCreationDate, latestLike.msg.mid AS commentOrPostId, \
            coalesce(latestLike.msg.content, latestLike.msg.image) AS commentOrPostContent, \
            latestLike.likeTime - latestLike.msg.cd AS latency, \
            not((liker)-[:K]-(person)) AS isNew \
     ORDER BY likeCreationDate DESC, toInteger(personId) ASC LIMIT 20";

const QUERIES: &[&str] = &[
    IC7,
    // The same over every person (larger groups), whole values returned.
    "MATCH (person:P)<-[:CR]-(message:M)<-[like:LIKES]-(liker:P) \
     WITH liker, message, like.t AS likeTime ORDER BY likeTime DESC, message.mid ASC \
     WITH liker, head(collect({msg: message, t: likeTime})) AS latest \
     RETURN liker, latest ORDER BY latest.t DESC, liker.mid LIMIT $n",
    // A grouping key read whole, by labels, keys and properties above.
    "MATCH (a:P {k: $k})-[:K]->(b:P) WITH b, count(*) AS c \
     RETURN b, labels(b) AS l, keys(b) AS ks, properties(b) AS ps, c ORDER BY c DESC, b.mid",
    "MATCH (a:P {k: $k})-[:K]->(b) WITH b, count(*) AS c WHERE b:X RETURN b.mid AS m, c ORDER BY m",
    // A top-k alone; SKIP, a parameter LIMIT.
    "MATCH (a:P {k: $k})-[:K]->(b:P) RETURN b.name AS n, b.bio AS bio, b.mid AS m \
     ORDER BY m DESC SKIP 1 LIMIT $n",
    "MATCH (a:P)-[:K]->(b:P) WITH a, b ORDER BY a.mid LIMIT 7 RETURN a.mid AS a, b",
    // Collected lists read through head(), an index, UNWIND.
    "MATCH (a:P {k: $k})-[:K]->(b:P) WITH a, collect(b) AS bs \
     RETURN a.mid AS a, head(bs).name AS h, bs[1].bio AS second, size(bs) AS n ORDER BY a",
    "MATCH (a:P {k: $k})-[:K]->(b:P) WITH a, collect(b) AS bs UNWIND bs AS x \
     RETURN a.mid AS a, x.mid AS x, x.extra AS e ORDER BY a, x",
    // OPTIONAL: null targets in the groups.
    "MATCH (p:P) OPTIONAL MATCH (p)<-[:CR]-(m:M) WITH p, m, count(*) AS c \
     RETURN p.mid AS p, m.content AS mc, m.image AS mi, c ORDER BY p, mc, mi",
    "MATCH (p:P) OPTIONAL MATCH (p)<-[:CR]-(m:M) WITH p, collect(m) AS ms \
     RETURN p.mid AS p, head(ms) AS first ORDER BY p",
    // Identity reads below: equality, IN, id(), DISTINCT, a further hop, EXISTS.
    "MATCH (a:P {k: $k})-[:K]->(b:P) WHERE a <> b WITH DISTINCT b \
     MATCH (b)<-[:CR]-(m:M) WITH b, count(m) AS c, collect(id(b)) AS ids \
     RETURN b.name AS n, c, size(ids) AS s ORDER BY c DESC, n LIMIT $n",
    "MATCH (a:P {k: $k})-[:K]->(b:P) WITH a, b, EXISTS { (b)-[:K]->(a) } AS back \
     WITH b, count(*) AS c, sum(CASE WHEN back THEN 1 ELSE 0 END) AS backs \
     RETURN b.bio AS bio, c, backs, EXISTS { (b)<-[:CR]-(:M) } AS writes ORDER BY bio, c",
    // Property reads below and above, a filter above the grouping.
    "MATCH (a:P {k: $k})-[:K]->(b:P) WITH b, b.k AS bk, count(*) AS c \
     WHERE c > 0 RETURN b.name AS n, bk, c ORDER BY n, bk",
    // An error above the hydration (division by a property that is 0).
    "MATCH (a:P {k: $k})-[:K]->(b:P) WITH b, count(*) AS c RETURN 10 / (b.mid % 3) AS v ORDER BY v",
    // A top-k ranking groups by a count, then by a property of the late node
    // (rows behind the window's count are left out before the hydration).
    "MATCH (a:P)-[:K]->(b:P)<-[:CR]-(m:M) WITH b, count(m) AS c \
     RETURN b.name AS n, b.mid AS id, c ORDER BY c DESC, b.mid ASC LIMIT 3",
    "MATCH (a:P)-[:K]->(b:P)<-[:CR]-(m:M) WITH b, count(m) AS c \
     RETURN b.name AS n, c ORDER BY c DESC, toInteger(b.mid) DESC SKIP 2 LIMIT 3",
    // A later key that could raise keeps every row.
    "MATCH (a:P)-[:K]->(b:P)<-[:CR]-(m:M) WITH b, count(m) AS c \
     RETURN b.name AS n, c ORDER BY c DESC, 10 / (b.mid % 4) LIMIT 3",
    // The ic11 shape: the hop filters most rows, the top-k reads the node.
    "MATCH (a:P {mid: $pid})-[:K*1..2]-(f:P) WHERE a <> f WITH DISTINCT f \
     MATCH (f)<-[:CR]-(m:M) WHERE m.content IS NOT NULL \
     RETURN f.mid AS id, f.name AS n, m.cd AS cd ORDER BY cd ASC, id DESC LIMIT 5",
    // A variable-length target grouped.
    "MATCH (a:P {mid: $pid})-[:K*1..2]-(f:P) WITH f, count(*) AS c \
     RETURN f.name AS n, f.bio AS bio, c ORDER BY c DESC, n, bio LIMIT 10",
];

#[tokio::test]
async fn late_binding_answers_as_the_plain_binding() {
    let _serial = serial();
    let c0 = late_bind_counts();
    for seed in 1..=4u64 {
        let w = graph(seed, 30 + seed as i64 * 9, 5).await;
        for q in QUERIES {
            let off = run(&w, q, false).await;
            let on = run(&w, q, true).await;
            assert_eq!(on, off, "seed {seed}: {q}");
        }
    }
    let c1 = late_bind_counts();
    assert!(
        c1.hydrations > c0.hydrations && c1.nodes > c0.nodes && c1.pruned > c0.pruned,
        "late binding never hydrated or pruned: {c0:?} -> {c1:?}"
    );
}

/// ic7: the liker is hydrated once per group above the grouping, and the
/// message once per returned row above the top-k.
#[tokio::test]
async fn ic7_hydrates_the_groups_and_the_returned_rows_only() {
    let _serial = serial();
    let w = graph(11, 60, 6).await;
    let _switch = Switch::set(true);
    let plan = plan_of(&w, IC7);
    let snapshot = w.snapshot();
    let c0 = late_bind_counts();
    let rows = execute_with_limits(&plan, &snapshot, &params(), None, None)
        .await
        .unwrap();
    let c1 = late_bind_counts();
    let (n0, n1) = (c0.nodes, c1.nodes);
    assert_eq!(
        c1.hydrations - c0.hydrations,
        2,
        "one hydration per late alias"
    );
    // Rows rewritten: the groups the top-k ranks (liker), then the returned
    // rows (message).
    let groups = (c1.rows - c0.rows) as usize - rows.len();
    assert!(rows.len() <= 20 && !rows.is_empty());
    // Distinct nodes read: one per group plus at most one per returned row.
    assert!(
        (n1 - n0) as usize <= groups + rows.len(),
        "{} nodes for {groups} groups and {} rows",
        n1 - n0,
        rows.len()
    );
    let explain = namidb_query::exec::late_bind::explain_notes(&plan);
    assert_eq!(explain.len(), 2, "{explain:?}");
    assert!(
        explain[0].starts_with("# late binding: liker bound as an id-only stub below TopN, hydrated in the rows it ranks"),
        "{explain:?}"
    );
    assert!(explain[1].starts_with("# late binding: message bound with mid below TopN"));
}

/// A top-k that would rank its input materialised goes back to its plain
/// routes (here the streamed pipeline, which holds no more than its heap)
/// when that input passes the row cap: same answer as with late binding off.
#[tokio::test]
async fn a_top_k_whose_input_passes_the_row_cap_falls_back() {
    let _serial = serial();
    let w = graph(5, 80, 2).await;
    let q = "MATCH (a:P)-[:K]->(b:P)-[:K]->(c:P) WHERE a <> c \
             RETURN c.name AS n, b.mid AS m ORDER BY m DESC, n LIMIT 3";
    let run_capped = |on: bool| {
        let w = &w;
        async move {
            let _switch = Switch::set(on);
            let plan = plan_of(w, q);
            let snapshot = w.snapshot();
            execute_with_limits(&plan, &snapshot, &params(), None, Some(200))
                .await
                .map(|rows| rows_text(&rows))
                .map_err(|e| e.to_string())
        }
    };
    let c0 = late_bind_counts();
    let off = run_capped(false).await;
    let on = run_capped(true).await;
    let c1 = late_bind_counts();
    assert!(off.is_ok(), "{off:?}");
    assert_eq!(on, off);
    assert_eq!(c1.fallbacks - c0.fallbacks, 1, "{c0:?} -> {c1:?}");
}
