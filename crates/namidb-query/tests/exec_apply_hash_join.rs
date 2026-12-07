//! 3.7: a correlated `Apply` over a chain of hops (a whole-pattern
//! `OPTIONAL MATCH`, `WHERE x IN <collected list>` included) answered as a
//! hash join over the window's distinct keys.
//!
//! Differential: every statement runs with the join off (one subplan run per
//! row, the oracle) and on, over random graphs with parallel relationships,
//! self-loops and a store that is part flushed, part memtable. The rows must
//! be the same, in the same order.

use std::collections::BTreeMap;
use std::sync::Arc;

use namidb_core::id::{NamespaceId, NodeId};
use namidb_core::schema::{DataType, EdgeTypeDef, LabelDef, PropertyDef, Schema, SchemaBuilder};
use namidb_core::value::Value as CoreValue;
use namidb_query::exec::apply_join;
use namidb_query::exec::memory::{with_query_memory, QueryMemoryBudget};
use namidb_query::{execute, lower, optimize, parse, Params, StatsCatalog};
use namidb_storage::{EdgeWriteRecord, NamespacePaths, NodeWriteRecord, WriterSession};
use object_store::memory::InMemory;
use object_store::ObjectStore;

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
}

fn schema() -> Schema {
    let props = || {
        vec![
            PropertyDef::new("id", DataType::Int64, false).unwrap(),
            PropertyDef::new("w", DataType::Int64, false).unwrap(),
        ]
    };
    let mut builder = SchemaBuilder::new();
    for label in ["P", "G", "Q"] {
        builder = builder
            .label(LabelDef {
                name: label.into(),
                properties: props(),
            })
            .unwrap();
    }
    for (name, src, dst) in [
        ("K", "P", "P"),
        ("I", "P", "G"),
        ("C", "Q", "P"),
        ("O", "G", "Q"),
        ("M", "G", "P"),
    ] {
        let properties = if name == "I" {
            vec![PropertyDef::new("since", DataType::Int64, true).unwrap()]
        } else {
            vec![]
        };
        builder = builder
            .edge_type(EdgeTypeDef {
                name: name.into(),
                src_label: src.into(),
                dst_label: dst.into(),
                properties,
            })
            .unwrap();
    }
    builder.build()
}

fn node(id: i64) -> NodeWriteRecord {
    let mut properties = BTreeMap::new();
    properties.insert("id".to_string(), CoreValue::I64(id));
    properties.insert("w".to_string(), CoreValue::I64(id % 3));
    NodeWriteRecord {
        properties,
        schema_version: 1,
        ..Default::default()
    }
}

fn edge(since: Option<i64>) -> EdgeWriteRecord {
    let mut properties = BTreeMap::new();
    if let Some(since) = since {
        properties.insert("since".to_string(), CoreValue::I64(since));
    }
    EdgeWriteRecord {
        properties,
        schema_version: 1,
    }
}

/// People `P`, groups `G` and posts `Q`: `K` between people (self-loops
/// included), `I` person -> group (with `since`), `M` group -> person, each
/// post created by one person (`C`) in one group (`O`), some posts twice in
/// a group (parallel `O`). The last third of the writes stays unflushed.
async fn random_graph(name: &str, seed: u64) -> WriterSession {
    const PEOPLE: usize = 40;
    const GROUPS: usize = 10;
    const POSTS: usize = 160;
    let mut rng = Lcg(seed);
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let paths = NamespacePaths::new("tenants", NamespaceId::new(name).unwrap());
    let mut writer = WriterSession::open(store, paths).await.unwrap();
    let p: Vec<NodeId> = (0..PEOPLE).map(|_| NodeId::new()).collect();
    let g: Vec<NodeId> = (0..GROUPS).map(|_| NodeId::new()).collect();
    let q: Vec<NodeId> = (0..POSTS).map(|_| NodeId::new()).collect();
    for round in 0..3 {
        let part = |n: usize| n * round / 3..n * (round + 1) / 3;
        for i in part(PEOPLE) {
            writer.upsert_node("P", p[i], &node(i as i64)).unwrap();
        }
        for i in part(GROUPS) {
            writer
                .upsert_node("G", g[i], &node(1000 + i as i64))
                .unwrap();
        }
        for i in part(POSTS) {
            writer
                .upsert_node("Q", q[i], &node(2000 + i as i64))
                .unwrap();
        }
        for _ in part(PEOPLE * 3) {
            let a = rng.below(PEOPLE as u64) as usize;
            let b = if rng.below(10) == 0 {
                a
            } else {
                rng.below(PEOPLE as u64) as usize
            };
            writer.upsert_edge("K", p[a], p[b], &edge(None)).unwrap();
        }
        for _ in part(PEOPLE * 3) {
            let a = rng.below(PEOPLE as u64) as usize;
            let t = rng.below(GROUPS as u64) as usize;
            let since = (rng.below(5) != 0).then(|| rng.below(100) as i64);
            writer.upsert_edge("I", p[a], g[t], &edge(since)).unwrap();
            if rng.below(3) == 0 {
                writer.upsert_edge("M", g[t], p[a], &edge(None)).unwrap();
            }
        }
        for i in part(POSTS) {
            let by = rng.below(PEOPLE as u64) as usize;
            let t = rng.below(GROUPS as u64) as usize;
            writer.upsert_edge("C", q[i], p[by], &edge(None)).unwrap();
            writer.upsert_edge("O", g[t], q[i], &edge(None)).unwrap();
            if rng.below(8) == 0 {
                let u = rng.below(GROUPS as u64) as usize;
                writer.upsert_edge("O", g[u], q[i], &edge(None)).unwrap();
            }
        }
        writer.commit_batch().await.unwrap();
        if round == 1 {
            writer.flush(schema()).await.unwrap();
        }
    }
    writer
}

const QUERIES: &[&str] = &[
    // New groups: posts in each group by the friends who joined it.
    "MATCH (me:P {id: 0})-[:K*1..2]-(f) WHERE NOT me = f WITH DISTINCT f \
     MATCH (f)-[i:I]->(g) WHERE i.since > 20 WITH g, collect(f) AS fs \
     OPTIONAL MATCH (f)<-[:C]-(q)<-[:O]-(g) WHERE f IN fs \
     WITH g, count(q) AS n RETURN g.id AS g, n ORDER BY n DESC, g ASC LIMIT 7",
    // The same rows unaggregated: padded groups keep one NULL row.
    "MATCH (me:P {id: 1})-[:K*1..2]-(f) WHERE NOT me = f WITH DISTINCT f \
     MATCH (f)-[:I]->(g) WITH g, collect(f) AS fs \
     OPTIONAL MATCH (f)<-[:C]-(q)<-[:O]-(g) WHERE f IN fs \
     RETURN g.id AS g, q.id AS q, f.id AS f, size(fs) AS s",
    // Duplicates and nulls in the list, an empty list.
    "MATCH (g:G) OPTIONAL MATCH (g)-[:M]->(x:P) WITH g, collect(x) AS xs \
     WITH g, xs + [null] + xs AS fs \
     OPTIONAL MATCH (g)-[:O]->(q)-[:C]->(f) WHERE f IN fs \
     RETURN g.id AS g, count(q) AS n, collect(f.id) AS who",
    "MATCH (g:G) WITH g, [] AS fs \
     OPTIONAL MATCH (g)-[:O]->(q)-[:C]->(f) WHERE f IN fs RETURN g.id AS g, q.id AS q",
    // Duplicated input rows sharing a key.
    "MATCH (a:P)-[:K]-(b:P) OPTIONAL MATCH (b)-[:I]->(g:G)-[:M]->(a) \
     RETURN a.id AS a, b.id AS b, g.id AS g",
    // A residual on both sides, and a filter inside the chain.
    "MATCH (a:P) OPTIONAL MATCH (a)-[:K]->(b)-[:I]->(g:G) WHERE g.w = a.w \
     RETURN a.id AS a, b.id AS b, g.id AS g",
    "MATCH (a:P) WHERE a.w = 1 OPTIONAL MATCH (a)-[:K]->(b:P)-[i:I]->(g) \
     WHERE b.w <> a.w AND i.since IS NOT NULL RETURN a.id AS a, b.id AS b, g.id AS g, i.since AS s",
    // Both ends bound (the last hop joins two bound nodes).
    "MATCH (a:P)-[:I]->(g:G) OPTIONAL MATCH (a)-[:K]->(b)-[:I]->(g) \
     RETURN a.id AS a, g.id AS g, b.id AS b",
    // Relationship uniqueness inside the optional pattern.
    "MATCH (a:P) OPTIONAL MATCH (a)-[s:K]-(c)-[t:K]-(d) WHERE d.w = 2 \
     RETURN a.id AS a, c.id AS c, d.id AS d",
    // A relationship bound earlier and re-used inside the pattern.
    "MATCH (a:P)-[r:K]->(b:P) OPTIONAL MATCH (b)-[s:K]->(c)-[:K]->(a) \
     RETURN a.id AS a, b.id AS b, c.id AS c",
    // A NULL key: the earlier OPTIONAL MATCH matched nothing.
    "MATCH (g:G) OPTIONAL MATCH (g)-[:M]->(x:P {w: 2}) \
     OPTIONAL MATCH (x)-[:I]->(h)-[:M]->(y) RETURN g.id AS g, x.id AS x, h.id AS h, y.id AS y",
    // Two optional patterns in a row, the second over the first's rows.
    "MATCH (a:P) WHERE a.id < 10 OPTIONAL MATCH (a)-[:I]->(g)-[:O]->(q) \
     OPTIONAL MATCH (q)-[:C]->(c)-[:K]->(a) RETURN a.id AS a, q.id AS q, c.id AS c",
    // Hop targets read only by identity in the residual, not above.
    "MATCH (a:P) OPTIONAL MATCH (a)-[:K]->(b)-[:K]->(c) WHERE c = a \
     RETURN a.id AS a, count(b) AS n ORDER BY a",
    "MATCH (a:P)-[:K]-(x) WITH a, collect(x) AS xs \
     OPTIONAL MATCH (a)-[:I]->(g)-[:M]->(c) WHERE NOT c IN xs AND c <> a \
     RETURN a.id AS a, count(g) AS n ORDER BY a",
    "MATCH (a:P)-[:K]-(x) WITH a, collect(x) AS xs \
     OPTIONAL MATCH (a)-[:I]->(g)-[:M]->(c:P) WHERE c IN xs OR c.w = 1 \
     RETURN a.id AS a, count(g) AS n, collect(labels(c)) AS l ORDER BY a",
    // A correlated CALL subquery over a chain.
    "MATCH (g:G) CALL { WITH g MATCH (g)-[:O]->(q)-[:C]->(f) RETURN count(f) AS n } \
     RETURN g.id AS g, n",
    // A residual that errors on some pair: the error is the per-row one.
    "MATCH (a:P) WHERE a.id < 5 OPTIONAL MATCH (a)-[:I]->(g)-[:O]->(q) \
     WHERE toInteger(q.id) / (q.w - q.w + a.w) > 0 RETURN a.id AS a, q.id AS q",
];

/// Statements whose walks carry bindings that nothing above reads (a
/// collected list above all), and statements that do read them later.
const CARRIED: &[&str] = &[
    "MATCH (me:P {id: 0})-[:K*1..2]-(f) WHERE NOT me = f WITH me, collect(DISTINCT f) AS fs \
     MATCH (q:Q)-[:C]->(z) WHERE z IN fs RETURN count(q) AS n",
    "MATCH (me:P {id: 2})-[:K*1..2]-(f) WHERE NOT me = f WITH me, collect(DISTINCT f) AS fs \
     MATCH (g:G)-[:O]->(q:Q)-[:C]->(z) WHERE z IN fs RETURN g.id AS g, count(q) AS n ORDER BY g",
    // The list is read after the walk.
    "MATCH (me:P {id: 3})-[:K]-(f) WITH me, collect(f) AS fs \
     MATCH (q:Q)-[:C]->(z) WHERE z IN fs RETURN q.id AS q, size(fs) AS s, me.id AS me",
    "MATCH (me:P {id: 3})-[:K]-(f) WITH me, collect(f) AS fs \
     MATCH (q:Q)-[:C]->(z) WHERE z IN fs RETURN *",
    "MATCH (me:P {id: 3})-[:K]-(f) WITH me, collect(f) AS fs \
     MATCH (q:Q)-[:C]->(z) WHERE z IN fs WITH * RETURN q.id AS q, size(fs) AS s",
    "MATCH (me:P {id: 4})-[:K]-(f) WITH me, collect(f) AS fs \
     MATCH (q:Q)-[:C]->(z) WHERE z IN fs WITH DISTINCT me, fs, z RETURN me.id AS me, z.id AS z",
    "MATCH (me:P {id: 4})-[:K]-(f) WITH me, collect(f) AS fs \
     MATCH (q:Q)-[:C]->(z) WHERE z IN fs \
     RETURN q.id AS q, [x IN fs WHERE x.w = z.w | x.id] AS same, EXISTS { MATCH (z)-[:K]->(y) WHERE y IN fs } AS e",
    "MATCH (me:P {id: 5})-[:K]-(f) WITH me, collect(f) AS fs \
     MATCH (q:Q)-[:C]->(z) WHERE z IN fs \
     CALL { WITH fs, z RETURN size([x IN fs WHERE x = z]) AS k } RETURN q.id AS q, k",
    "MATCH (me:P {id: 5})-[:K]-(f) WITH me, collect(f) AS fs \
     MATCH (q:Q)-[:C]->(z) WHERE z IN fs RETURN q.id AS q UNION \
     MATCH (me:P {id: 6})-[:K]-(f) WITH me, collect(f) AS fs \
     MATCH (q:Q)-[:C]->(z) WHERE z IN fs RETURN q.id AS q",
    // Optional patterns and correlated lists, carried and read.
    "MATCH (g:G) OPTIONAL MATCH (g)-[:M]->(x) WITH g, collect(x) AS xs \
     OPTIONAL MATCH (g)-[:O]->(q)-[:C]->(f) WHERE f IN xs RETURN g.id AS g, q.id AS q",
    "MATCH (g:G) OPTIONAL MATCH (g)-[:M]->(x) WITH g, collect(x) AS xs \
     OPTIONAL MATCH (g)-[:O]->(q)-[:C]->(f) WHERE f IN xs RETURN g.id AS g, q.id AS q, xs",
    "MATCH (g:G) WITH g, [(g)-[:M]->(x) | x.id] AS ids \
     UNWIND ids AS i MATCH (p:P {id: i})-[:I]->(h) RETURN g.id AS g, i, h.id AS h, size(ids) AS s",
    "MATCH (a:P)-[r:K]->(b) WITH a, collect(r) AS rs, count(*) AS c \
     MATCH (a)-[s:K]->(d) WHERE s IN rs RETURN a.id AS a, d.id AS d, c",
];

async fn run(writer: &WriterSession, query: &str) -> Result<Vec<String>, String> {
    let snapshot = writer.snapshot();
    let catalog = StatsCatalog::from_manifest(&snapshot.manifest().manifest);
    let plan = optimize(lower(&parse(query).unwrap()).unwrap(), &catalog);
    match execute(&plan, &snapshot, &Params::new()).await {
        Ok(rows) => Ok(rows.iter().map(|r| format!("{:?}", r.bindings)).collect()),
        Err(e) => Err(format!("{e}")),
    }
}

#[tokio::test]
async fn the_hash_join_answers_as_the_per_row_apply_does() {
    let before = apply_join::joined_rows();
    for seed in 1..=8u64 {
        let writer = random_graph(&format!("apply-join-{seed}"), seed).await;
        for query in QUERIES {
            apply_join::set_for_tests(Some(false));
            let off = run(&writer, query).await;
            apply_join::set_for_tests(Some(true));
            let on = run(&writer, query).await;
            apply_join::set_for_tests(None);
            assert_eq!(off, on, "seed {seed}: `{query}`");
        }
    }
    assert!(
        apply_join::joined_rows() > before,
        "no row was answered through the join"
    );
}

#[tokio::test]
async fn bindings_nothing_reads_are_not_carried_and_answers_stay() {
    for seed in 1..=6u64 {
        let writer = random_graph(&format!("apply-join-carry-{seed}"), seed).await;
        for query in CARRIED.iter().chain(QUERIES) {
            apply_join::set_carry_for_tests(Some(false));
            apply_join::set_for_tests(Some(false));
            let off = run(&writer, query).await;
            apply_join::set_carry_for_tests(Some(true));
            let carry = run(&writer, query).await;
            apply_join::set_for_tests(Some(true));
            let both = run(&writer, query).await;
            apply_join::set_carry_for_tests(None);
            apply_join::set_for_tests(None);
            assert_eq!(off, carry, "seed {seed}, liveness: `{query}`");
            assert_eq!(off, both, "seed {seed}, liveness and join: `{query}`");
        }
    }
}

/// OPTIONAL semantics: a group with no match keeps count 0, a NULL in the
/// list matches nothing, and duplicates in the list do not duplicate rows.
#[tokio::test]
async fn optional_groups_keep_their_zero_counts() {
    let writer = random_graph("apply-join-zero", 3).await;
    apply_join::set_for_tests(Some(true));
    let rows = run(
        &writer,
        "MATCH (g:G) WITH g, [null] AS fs \
         OPTIONAL MATCH (g)-[:O]->(q)-[:C]->(f) WHERE f IN fs \
         RETURN g.id AS g, count(q) AS n ORDER BY g",
    )
    .await
    .unwrap();
    assert_eq!(rows.len(), 10);
    assert!(
        rows.iter().all(|r| r.contains("\"n\": Integer(0)")),
        "{rows:?}"
    );
    let once = run(
        &writer,
        "MATCH (g:G)-[:O]->(:Q)-[:C]->(p:P) WITH g, collect(DISTINCT p) AS fs \
         OPTIONAL MATCH (g)-[:O]->(q)-[:C]->(f) WHERE f IN fs RETURN g.id AS g, count(q) AS n ORDER BY g",
    )
    .await
    .unwrap();
    let twice = run(
        &writer,
        "MATCH (g:G)-[:O]->(:Q)-[:C]->(p:P) WITH g, collect(DISTINCT p) AS fs \
         WITH g, fs + fs AS fs \
         OPTIONAL MATCH (g)-[:O]->(q)-[:C]->(f) WHERE f IN fs RETURN g.id AS g, count(q) AS n ORDER BY g",
    )
    .await
    .unwrap();
    apply_join::set_for_tests(None);
    assert_eq!(once, twice);
}

/// A group with many more posts than the others (a hub key): under a
/// working-memory budget the per-row runs fit, the join answers the same
/// rows within it, and a budget too small for either is refused cleanly.
#[tokio::test]
async fn the_join_stays_within_the_memory_budget() {
    let mut writer = random_graph("apply-join-budget", 5).await;
    let hub = NodeId::new();
    writer.upsert_node("G", hub, &node(1999)).unwrap();
    let people: Vec<NodeId> = (0..20).map(|_| NodeId::new()).collect();
    for (i, p) in people.iter().enumerate() {
        writer.upsert_node("P", *p, &node(3000 + i as i64)).unwrap();
        writer.upsert_edge("I", *p, hub, &edge(Some(50))).unwrap();
    }
    for i in 0..3000 {
        let q = NodeId::new();
        writer.upsert_node("Q", q, &node(10_000 + i)).unwrap();
        writer.upsert_edge("O", hub, q, &edge(None)).unwrap();
        writer
            .upsert_edge("C", q, people[i as usize % people.len()], &edge(None))
            .unwrap();
    }
    writer.commit_batch().await.unwrap();
    let query = "MATCH (f:P)-[:I]->(g:G) WITH g, collect(f) AS fs \
                 OPTIONAL MATCH (f)<-[:C]-(q)<-[:O]-(g) WHERE f IN fs \
                 RETURN g.id AS g, count(q) AS n ORDER BY g";
    let snapshot = writer.snapshot();
    let catalog = StatsCatalog::from_manifest(&snapshot.manifest().manifest);
    let plan = optimize(lower(&parse(query).unwrap()).unwrap(), &catalog);
    let params = Params::new();
    let under = |bytes: usize, on: bool| {
        let plan = &plan;
        let snapshot = &snapshot;
        let params = &params;
        async move {
            apply_join::set_for_tests(Some(on));
            let budget = std::sync::Arc::new(QueryMemoryBudget::new(bytes));
            let out = with_query_memory(Some(budget), execute(plan, snapshot, params))
                .await
                .map(|rows| {
                    rows.iter()
                        .map(|r| format!("{:?}", r.bindings))
                        .collect::<Vec<_>>()
                })
                .map_err(|e| format!("{e}"));
            apply_join::set_for_tests(None);
            out
        }
    };
    let off = under(512 << 20, false).await.expect("per-row runs fit");
    let on = under(512 << 20, true).await.expect("the join fits");
    assert_eq!(off, on);
    assert!(off.iter().any(|r| r.contains("Integer(1999)")));
    let refused = under(64 << 10, true).await;
    assert!(
        matches!(&refused, Err(e) if e.contains("memory")),
        "{refused:?}"
    );
}
