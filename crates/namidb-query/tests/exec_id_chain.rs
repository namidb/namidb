//! Id-only correlated chains (3.7, `exec::id_chain`): `[NOT] EXISTS` over a
//! chain that ends on a bound node, `OPTIONAL MATCH` chains read above by
//! identity, and pattern comprehensions / `COUNT` subqueries of constants
//! answer exactly what the row paths answer.
//!
//! Every check is differential: the same statement with the id route off
//! is the oracle (rows compared in order), on random graphs with a flushed
//! part, an unflushed part, deleted nodes whose relationships remain,
//! deleted relationships, label changes, self-loops, nodes carrying two of
//! the chain's labels (so a path can walk one relationship twice), null
//! lists, duplicates in lists and lists holding non-node values.

mod cypher_support;

use std::collections::BTreeMap;
use std::sync::Arc;

use namidb_core::id::{NamespaceId, NodeId};
use namidb_core::schema::{DataType, EdgeTypeDef, LabelDef, PropertyDef, Schema, SchemaBuilder};
use namidb_core::value::Value as CoreValue;
use namidb_query::exec::id_chain;
use namidb_query::{execute, execute_write, lower, optimize, parse, Params, StatsCatalog};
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
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
}

fn schema() -> Schema {
    let mut builder = SchemaBuilder::new();
    for label in ["P", "C", "M", "T", "G"] {
        builder = builder
            .label(LabelDef {
                name: label.into(),
                properties: vec![PropertyDef::new("id", DataType::Int64, false).unwrap()],
            })
            .unwrap();
    }
    for (name, src, dst) in [
        ("HC", "C", "P"),
        ("RO", "C", "M"),
        ("HT", "M", "T"),
        ("HI", "P", "T"),
        ("K", "P", "P"),
        ("HM", "G", "P"),
        ("CO", "G", "M"),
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

fn edge(d: Option<i64>) -> EdgeWriteRecord {
    let mut properties = BTreeMap::new();
    if let Some(d) = d {
        properties.insert("d".to_string(), CoreValue::I64(d));
    }
    EdgeWriteRecord {
        properties,
        schema_version: 1,
    }
}

const PEOPLE: usize = 30;
const COMMENTS: usize = 140;
const MESSAGES: usize = 40;
const TAGS: usize = 10;
const GROUPS: usize = 8;

/// Write the nodes and relationships whose index falls in `part` (0: the
/// flushed part, 1: the unflushed part).
#[allow(clippy::too_many_arguments)]
fn write_part(
    writer: &mut WriterSession,
    rng: &mut Lcg,
    part: usize,
    p: &[NodeId],
    c: &[NodeId],
    m: &[NodeId],
    t: &[NodeId],
    g: &[NodeId],
) {
    let mine = |i: usize, n: usize| (i * 5 >= n * 4) == (part == 1);
    for (i, id) in p.iter().enumerate().filter(|(i, _)| mine(*i, PEOPLE)) {
        writer.upsert_node("P", *id, &node(i as i64)).unwrap();
    }
    for (i, id) in t.iter().enumerate().filter(|(i, _)| mine(*i, TAGS)) {
        writer.upsert_node("T", *id, &node(500 + i as i64)).unwrap();
    }
    for (i, id) in g.iter().enumerate().filter(|(i, _)| mine(*i, GROUPS)) {
        writer.upsert_node("G", *id, &node(700 + i as i64)).unwrap();
    }
    for (i, id) in m.iter().enumerate().filter(|(i, _)| mine(*i, MESSAGES)) {
        writer
            .upsert_node("M", *id, &node(1000 + i as i64))
            .unwrap();
        writer
            .upsert_edge("HC", *id, p[rng.below(PEOPLE)], &edge(None))
            .unwrap();
        for _ in 0..2 {
            writer
                .upsert_edge("HT", *id, t[rng.below(TAGS)], &edge(None))
                .unwrap();
        }
    }
    for (i, id) in c.iter().enumerate().filter(|(i, _)| mine(*i, COMMENTS)) {
        writer
            .upsert_node("C", *id, &node(2000 + i as i64))
            .unwrap();
        writer
            .upsert_edge("HC", *id, p[rng.below(PEOPLE)], &edge(None))
            .unwrap();
        // Replies to a message, to a comment, or (rarely) to itself.
        let roll = rng.below(20);
        let target = if roll < 13 {
            m[rng.below(MESSAGES)]
        } else if roll < 19 {
            c[rng.below(COMMENTS)]
        } else {
            *id
        };
        writer.upsert_edge("RO", *id, target, &edge(None)).unwrap();
        writer
            .upsert_edge("HT", *id, t[rng.below(TAGS)], &edge(None))
            .unwrap();
    }
    for (i, id) in p.iter().enumerate().filter(|(i, _)| mine(*i, PEOPLE)) {
        for _ in 0..3 {
            writer
                .upsert_edge("HI", *id, t[rng.below(TAGS)], &edge(None))
                .unwrap();
        }
        for _ in 0..2 {
            let other = if rng.below(12) == 0 {
                *id
            } else {
                p[rng.below(PEOPLE)]
            };
            writer.upsert_edge("K", *id, other, &edge(None)).unwrap();
        }
        let _ = i;
    }
    for (_, id) in g.iter().enumerate().filter(|(i, _)| mine(*i, GROUPS)) {
        for _ in 0..5 {
            writer
                .upsert_edge(
                    "HM",
                    *id,
                    p[rng.below(PEOPLE)],
                    &edge(Some(rng.below(6) as i64)),
                )
                .unwrap();
        }
        for _ in 0..6 {
            writer
                .upsert_edge("CO", *id, m[rng.below(MESSAGES)], &edge(None))
                .unwrap();
        }
    }
}

async fn write(writer: &mut WriterSession, query: &str) {
    let catalog = StatsCatalog::from_manifest(&writer.snapshot().manifest().manifest);
    let plan = optimize(lower(&parse(query).unwrap()).unwrap(), &catalog);
    execute_write(&plan, writer, &Params::new())
        .await
        .unwrap_or_else(|e| panic!("`{query}`: {e:?}"));
}

async fn corpus(seed: u64) -> WriterSession {
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let paths = NamespacePaths::new("tenants", NamespaceId::new(format!("idc-{seed}")).unwrap());
    let mut writer = WriterSession::open(store, paths).await.unwrap();
    let mut rng = Lcg(seed);
    let ids = |n: usize| (0..n).map(|_| NodeId::new()).collect::<Vec<_>>();
    let (p, c, m, t, g) = (
        ids(PEOPLE),
        ids(COMMENTS),
        ids(MESSAGES),
        ids(TAGS),
        ids(GROUPS),
    );
    write_part(&mut writer, &mut rng, 0, &p, &c, &m, &t, &g);
    writer.commit_batch().await.unwrap();
    writer.flush(schema()).await.unwrap();
    writer.compact_l0(&schema()).await.unwrap();
    write_part(&mut writer, &mut rng, 1, &p, &c, &m, &t, &g);
    // Deleted nodes whose relationships stay behind, and deleted
    // relationships, on both parts.
    for k in 0..3 {
        writer.tombstone_node("M", m[rng.below(MESSAGES)]).unwrap();
        writer.tombstone_node("C", c[rng.below(COMMENTS)]).unwrap();
        let _ = k;
    }
    for _ in 0..6 {
        let at = rng.below(COMMENTS);
        let _ = writer.tombstone_edge("RO", c[at], m[rng.below(MESSAGES)]);
    }
    writer.commit_batch().await.unwrap();
    // Label changes: some comments are messages too (so a chain can walk
    // one creator relationship twice), some people lose their label.
    write(&mut writer, "MATCH (x:C) WHERE x.id % 9 = 0 SET x:M").await;
    write(
        &mut writer,
        "MATCH (x:P) WHERE x.id % 13 = 5 REMOVE x:P SET x:Q",
    )
    .await;
    writer.commit_batch().await.unwrap();
    writer
}

const QUERIES: &[&str] = &[
    // Pattern comprehensions of constants over a chain, per relationship of
    // a path (both orientations, the end read through a property).
    "MATCH (x:P)-[r:K]-(y:P) RETURN x.id AS x, y.id AS y, \
     [q IN [r] | reduce(w = 0.0, v IN [(a:P)<-[:HC]-(:C)-[:RO]->(:M)-[:HC]->(b:P) \
       WHERE (a.id = startNode(q).id AND b.id = endNode(q).id) \
          OR (a.id = endNode(q).id AND b.id = startNode(q).id) | 1.0] | w + v)] AS w",
    "MATCH (x:P)-[r:K]-(y:P) RETURN x.id AS x, y.id AS y, \
     [q IN [r] | reduce(w = 0.0, v IN [(a:P)<-[:HC]-(:C)-[:RO]->(:C)-[:HC]->(b:P) \
       WHERE (a.id = startNode(q).id AND b.id = endNode(q).id) \
          OR (a.id = endNode(q).id AND b.id = startNode(q).id) | 0.5] | w + v)] AS w",
    // From a bound node, end unread, then read by property and by identity.
    "MATCH (a:P) RETURN a.id AS a, size([(a)<-[:HC]-(:C)-[:RO]->(m)-[:HT]->(t:T) | 1]) AS n",
    "MATCH (a:P) RETURN a.id AS a, [(a)-[:K]-(:P)-[:K]-(b:P) WHERE b.w = a.w | 'x'] AS xs",
    "MATCH (a:P) RETURN a.id AS a, [(a)-[:K]->(:P)-[:K]->(b) WHERE b <> a | 7] AS xs",
    "MATCH (a:P) RETURN a.id AS a, COUNT { (a)<-[:HC]-(c:C)-[:RO]->(:M) } AS n",
    "MATCH (a:P) RETURN a.id AS a, COUNT { (a)<-[:HC]-(:C)-[:RO]->(:C)-[:HC]->(b:P) WHERE b.w > 0 } AS n",
    // A projection that reads the chain keeps the row path.
    "MATCH (a:P) RETURN a.id AS a, [(a)<-[:HC]-(:C)-[:RO]->(m:M) | m.id] AS ms",
    // [NOT] EXISTS over a chain ending on a bound node.
    "MATCH (me:P {id: 0}) MATCH (me)-[:K]-(f:P)<-[:HC]-(m:M) WITH me, f, collect(m) AS ms \
     RETURN f.id AS f, size([p IN ms WHERE (p)-[:HT]->()<-[:HI]-(me)]) AS c",
    "MATCH (me:P), (m:M) WHERE me.id < 6 AND NOT (m)-[:HT]->(:T)<-[:HI]-(me) \
     RETURN me.id AS me, m.id AS m",
    "MATCH (me:P), (m:M) WHERE me.id < 6 AND (m)<-[:RO]-(:C)-[:HC]->(me) \
     RETURN me.id AS me, m.id AS m",
    "MATCH (a:P), (b:P) WHERE a.id < 5 AND (a)-[:K]-(:P)-[:K]-(b) RETURN a.id AS a, b.id AS b",
    // OPTIONAL MATCH chains with IN tests on node lists.
    "MATCH (me:P {id: 2})-[:K*1..2]-(f:P) WHERE f <> me WITH DISTINCT f \
     MATCH (f)<-[h:HM]-(g:G) WHERE h.d > 1 WITH g, collect(f) AS fs \
     OPTIONAL MATCH (g)-[:CO]->(m)-[:HC]->(f) WHERE f IN fs \
     RETURN g.id AS g, count(m) AS n ORDER BY n DESC, g",
    "MATCH (g:G) WITH g, [null, 1, 'a'] + [(g)-[:HM]->(p:P) | p] AS fs \
     OPTIONAL MATCH (g)-[:CO]->(m)-[:HC]->(f) WHERE f IN fs RETURN g.id AS g, count(m) AS n",
    "MATCH (g:G) WITH g, null AS fs \
     OPTIONAL MATCH (g)-[:CO]->(m)-[:HC]->(f) WHERE f IN fs RETURN g.id AS g, count(m) AS n",
    "MATCH (g:G) WITH g, [(g)-[:HM]->(p:P) | p] + [(g)-[:HM]->(p:P) | p] AS fs \
     OPTIONAL MATCH (g)-[:CO]->(m:M)-[:HC]->(f:P) WHERE f IN fs \
     RETURN g.id AS g, count(m) AS n, count(DISTINCT m) AS d",
    "MATCH (g:G) WITH g, [(g)-[:HM]->(p:P) | p] AS fs \
     OPTIONAL MATCH (g)-[:CO]->(m)-[:HT]->(t:T) WHERE t IN [] RETURN g.id AS g, count(m) AS n",
    // The OPTIONAL chain's node read by value keeps the row path.
    "MATCH (g:G) WITH g, [(g)-[:HM]->(p:P) | p] AS fs \
     OPTIONAL MATCH (g)-[:CO]->(m)-[:HC]->(f) WHERE f IN fs RETURN g.id AS g, collect(m.id) AS ms",
    "MATCH (g:G) WITH g, [(g)-[:HM]->(p:P) | p] AS fs \
     OPTIONAL MATCH (g)-[:CO]->(m)-[:HC]->(f) WHERE f IN fs RETURN g.id AS g, m",
];

async fn run(writer: &WriterSession, query: &str) -> String {
    let snapshot = writer.snapshot();
    let catalog = StatsCatalog::from_manifest(&snapshot.manifest().manifest);
    let plan = optimize(lower(&parse(query).unwrap()).unwrap(), &catalog);
    match execute(&plan, &snapshot, &Params::new()).await {
        Ok(rows) => format!("{:?}", rows.iter().map(|r| &r.bindings).collect::<Vec<_>>()),
        Err(e) => format!("error {e:?}"),
    }
}

#[tokio::test]
async fn id_chains_answer_as_the_row_paths_on_random_graphs() {
    let before = id_chain::counters();
    // Each seed runs with the columnar aggregate (`exec::col_agg`) off and on
    // (as shipped): with it on, the streamed tails must still be left to the
    // id-chain route.
    let mut with_columnar = before;
    for columnar in [false, true] {
        if columnar {
            with_columnar = id_chain::counters();
        }
        namidb_query::exec::col_agg::set_columnar_aggregate_for_tests(Some(columnar));
        for seed in 1..=8u64 {
            let writer = corpus(seed).await;
            for query in QUERIES {
                id_chain::set_for_tests(Some(false));
                let off = run(&writer, query).await;
                id_chain::set_for_tests(Some(true));
                let on = run(&writer, query).await;
                id_chain::set_for_tests(None);
                assert!(!off.starts_with("error"), "seed {seed}: `{query}`: {off}");
                assert_eq!(off, on, "seed {seed} columnar {columnar}: `{query}`");
            }
        }
    }
    namidb_query::exec::col_agg::set_columnar_aggregate_for_tests(None);
    let after = id_chain::counters();
    assert!(after.0 > before.0, "no start node was walked by id");
    assert!(after.1 > before.1, "no walk was reused from the memo");
    assert!(after.2 > before.2, "no [NOT] EXISTS row took the id route");
    assert!(after.3 > before.3, "no OPTIONAL row took the id route");
    assert!(after.4 > before.4, "no streamed tail took the id route");
    assert!(
        after.4 > with_columnar.4,
        "the columnar aggregate took every streamed tail"
    );
    assert!(
        after.5 > before.5,
        "no chain declined (repeated relationship)"
    );
}

/// OPTIONAL chains with a list test on the last node (3.8, LDBC ic5): the
/// late proof (only the paths ending on a listed node, only their nodes
/// proved) answers as the proving walk and as the row path, with deleted
/// nodes whose relationships remain, label changes and repeated
/// relationships in the corpus.
const LATE_PROOF_QUERIES: &[&str] = &[
    "MATCH (g:G) WITH g, [(g)-[:HM]->(p:P) | p][0..1] AS fs \
     OPTIONAL MATCH (g)-[:CO]->(m)-[:HC]->(f) WHERE f IN fs RETURN g.id AS g, count(m) AS n",
    "MATCH (g:G) WITH g, [(g)-[:HM]->(p:P) | p][0..2] AS fs \
     OPTIONAL MATCH (g)-[:CO]->(m)-[:HC]->(f) WHERE f IN fs \
     RETURN g.id AS g, count(m) AS n, count(DISTINCT m) AS d, count(DISTINCT f) AS e",
    "MATCH (g:G) WITH g, [(g)-[:HM]->(p:P) | p][0..2] + [null, 3] AS fs \
     OPTIONAL MATCH (g)-[:CO]->(m:M)-[:HC]->(f:P) WHERE f IN fs \
     RETURN g.id AS g, count(m) AS n",
    "MATCH (g:G) WITH g, [(g)-[:HM]->(p:P) | p][0..1] AS fs \
     OPTIONAL MATCH (g)-[:CO]->(m)-[:HC]-(f) WHERE f IN fs RETURN g.id AS g, count(m) AS n",
    "MATCH (me:P {id: 2})-[:K]-(f:P) WITH DISTINCT f \
     MATCH (f)<-[h:HM]-(g:G) WITH g, collect(f) AS fs \
     OPTIONAL MATCH (g)-[:CO]->(m)-[:HC]->(f) WHERE f IN fs \
     RETURN g.id AS g, count(m) AS n ORDER BY n DESC, g",
    "MATCH (g:G) WITH g, [(g)-[:HM]->(p:P) | p][0..1] AS fs \
     OPTIONAL MATCH (g)-[:CO]->(m)-[:HC]->(f) WHERE f IN fs \
     WITH g, m, f RETURN g.id AS g, count(*) AS n, count(DISTINCT id(f)) AS d",
    "MATCH (g:G) WITH g, [(g)-[:HM]->(p:P) | p][0..1] AS fs \
     OPTIONAL MATCH (c:C)-[:RO]->(m)-[:HC]->(f) WHERE f IN fs AND c.id % 2 = 0 \
     RETURN count(m) AS n",
    "MATCH (p:P) WITH p, [(p)-[:K]-(q:P) | q] AS qs \
     OPTIONAL MATCH (p)<-[:HC]-(c:C)-[:RO]->(m:M)-[:HC]->(f:P) WHERE f IN qs \
     RETURN p.id AS p, count(c) AS n, count(DISTINCT m) AS d",
    "MATCH (p:P) WITH p, [(p)-[:K]-(q) | q] AS qs \
     OPTIONAL MATCH (p)<-[:HC]-(c)-[:RO]->(m)-[:HC]->(f) WHERE f IN qs AND m IN [] \
     RETURN p.id AS p, count(c) AS n",
];

#[tokio::test]
async fn late_proof_answers_as_the_proving_walk() {
    let before = id_chain::late_proof_counter();
    for seed in 1..=8u64 {
        let writer = corpus(seed).await;
        for query in LATE_PROOF_QUERIES.iter().chain(QUERIES) {
            id_chain::set_for_tests(Some(false));
            let rows = run(&writer, query).await;
            id_chain::set_for_tests(Some(true));
            id_chain::set_late_proof_for_tests(Some(false));
            let proving = run(&writer, query).await;
            id_chain::set_late_proof_for_tests(Some(true));
            let late = run(&writer, query).await;
            id_chain::set_late_proof_for_tests(None);
            id_chain::set_for_tests(None);
            assert!(!rows.starts_with("error"), "seed {seed}: `{query}`: {rows}");
            assert_eq!(rows, proving, "seed {seed} proving: `{query}`");
            assert_eq!(rows, late, "seed {seed} late proof: `{query}`");
        }
    }
    let after = id_chain::late_proof_counter();
    assert!(after > before, "the late proof never served");
}
