//! Statement-scoped reuse of correlated subquery answers and bound-end
//! edge sets (3.7): the same rows with the memo and the sets on as with both
//! off, on random graphs with parallel relationships and self-loops, and
//! write statements that read their own writes are unaffected.

mod cypher_support;

use std::collections::BTreeMap;

use cypher_support::*;
use namidb_core::id::NodeId;
use namidb_core::value::Value as CoreValue;
use namidb_query::exec::subquery_memo;
use namidb_query::{execute_write, lower, optimize, parse, Params, StatsCatalog};
use namidb_storage::{EdgeWriteRecord, NodeWriteRecord, WriterSession};

/// Small deterministic generator (no extra dependency).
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

/// `P {id}` people and `G {id}` groups; `K` between people (self-loops
/// included), `I` person -> group, `M` group -> person.
async fn random_graph(name: &str, seed: u64, people: usize, groups: usize) -> WriterSession {
    let mut rng = Lcg(seed);
    let mut writer = empty(name).await;
    let node = |id: i64| {
        let mut props: BTreeMap<String, CoreValue> = BTreeMap::new();
        props.insert("id".into(), CoreValue::I64(id));
        props.insert("w".into(), CoreValue::I64(id % 3));
        NodeWriteRecord {
            properties: props,
            schema_version: 1,
            ..Default::default()
        }
    };
    let p: Vec<NodeId> = (0..people).map(|_| NodeId::new()).collect();
    let g: Vec<NodeId> = (0..groups).map(|_| NodeId::new()).collect();
    for (i, id) in p.iter().enumerate() {
        writer.upsert_node("P", *id, &node(i as i64)).unwrap();
    }
    for (i, id) in g.iter().enumerate() {
        writer
            .upsert_node("G", *id, &node(1000 + i as i64))
            .unwrap();
    }
    let edge = || EdgeWriteRecord {
        properties: BTreeMap::new(),
        schema_version: 1,
    };
    for _ in 0..people * 3 {
        let a = rng.below(people as u64) as usize;
        let b = if rng.below(10) == 0 {
            a
        } else {
            rng.below(people as u64) as usize
        };
        writer.upsert_edge("K", p[a], p[b], &edge()).unwrap();
    }
    for _ in 0..people * 4 {
        let a = rng.below(people as u64) as usize;
        let t = rng.below(groups as u64) as usize;
        writer.upsert_edge("I", p[a], g[t], &edge()).unwrap();
        if rng.below(3) == 0 {
            writer.upsert_edge("M", g[t], p[a], &edge()).unwrap();
        }
    }
    writer.commit_batch().await.unwrap();
    writer
}

/// Run a write statement through the write executor.
async fn write(writer: &mut WriterSession, query: &str) -> Vec<namidb_query::Row> {
    let catalog = StatsCatalog::from_manifest(&writer.snapshot().manifest().manifest);
    let plan = optimize(lower(&parse(query).unwrap()).unwrap(), &catalog);
    execute_write(&plan, writer, &Params::new())
        .await
        .unwrap_or_else(|e| panic!("`{query}`: {e:?}"))
        .rows
}

fn canon(rows: &[namidb_query::Row]) -> Vec<String> {
    let mut out: Vec<String> = rows.iter().map(|r| format!("{:?}", r.bindings)).collect();
    out.sort();
    out
}

const QUERIES: &[&str] = &[
    // Pattern predicate against one bound end, per row of a list (IC10's shape).
    "MATCH (me:P {id: 0}) MATCH (f:P)-[:K]-(x) WITH me, f, collect(x) AS xs \
     RETURN f.id AS f, size([y IN xs WHERE (y)-[:I]->()<-[:I]-(me)]) AS c",
    // NOT pattern against a bound end, with duplicate rows (friends of friends).
    "MATCH (me:P {id: 1})-[:K*2..2]-(f) WHERE NOT f = me AND NOT (f)-[:K]-(me) \
     RETURN f.id AS f",
    "MATCH (me:P {id: 2}), (f:P) WHERE (f)-[:K]->(me) RETURN f.id AS f",
    "MATCH (me:P {id: 2}), (f:P) WHERE (me)-[:K]->(f) RETURN f.id AS f",
    "MATCH (g:G), (f:P) WHERE (f)-[:I]->(g) AND NOT (g)-[:M]->(f) RETURN g.id AS g, f.id AS f",
    // Pattern comprehension per row, correlated values repeating.
    "MATCH (a:P)-[:K]-(b:P) RETURN a.id AS a, b.id AS b, \
     [(b)-[:I]->(g:G) | g.id] AS gs",
    "MATCH (a:P)-[:K]-(b:P) RETURN a.id AS a, \
     size([(b)-[:I]->(g:G)<-[:I]-(c:P) WHERE c.w = a.w | c.id]) AS n",
    // A relationship-valued correlation (IC14's shape).
    "MATCH (a:P)-[r:K]-(b:P) RETURN a.id AS a, b.id AS b, \
     [x IN [r] | size([(s:P)-[:I]->(:G)<-[:I]-(t:P) WHERE s = startNode(x) AND t = endNode(x) | 1])] AS w",
    // Correlated CALL subqueries with repeated imported values.
    "MATCH (a:P)-[:K]-(b:P) CALL { WITH b MATCH (b)-[:I]->(g:G) RETURN count(g) AS n } \
     RETURN a.id AS a, b.id AS b, n",
    "MATCH (a:P)-[:K]-(b:P) OPTIONAL MATCH (b)-[:I]->(g:G)-[:M]->(a) RETURN a.id AS a, g.id AS g",
    "MATCH (a:P)-[:K]-(b:P) RETURN a.id AS a, EXISTS { MATCH (b)-[:I]->(:G)-[:M]->(b) } AS e",
    // Self-loop on a bound pair.
    "MATCH (a:P), (b:P) WHERE a = b AND (a)-[:K]-(b) RETURN a.id AS a",
    // Volatile calls keep running per row.
    "MATCH (a:P)-[:K]-(b:P) RETURN count([x IN [(b)-[:I]->(g) | rand()] WHERE x >= 0]) AS n",
];

async fn run_all(writer: &WriterSession, switches: (bool, bool, bool)) -> Vec<Vec<String>> {
    subquery_memo::set_switches_for_tests(Some(switches));
    let mut out = Vec::new();
    for query in QUERIES {
        out.push(canon(&rows(writer, query).await));
    }
    subquery_memo::set_switches_for_tests(None);
    out
}

#[tokio::test]
async fn memo_and_bound_end_sets_change_no_answer_on_random_graphs() {
    for seed in 1..=6u64 {
        let writer = random_graph(&format!("subquery-memo-{seed}"), seed, 40, 8).await;
        let off = run_all(&writer, (false, false, false)).await;
        let before = subquery_memo::counters();
        for switches in [
            (true, false, false),
            (false, true, false),
            (false, false, true),
            (true, true, true),
        ] {
            let on = run_all(&writer, switches).await;
            for (i, (a, b)) in off.iter().zip(&on).enumerate() {
                assert_eq!(a, b, "seed {seed}, switches {switches:?}: `{}`", QUERIES[i]);
            }
        }
        let after = subquery_memo::counters();
        assert!(after.0 > before.0, "the memo never answered a row");
        assert!(after.2 > before.2, "no bound-end set was read");
        assert!(after.3 > before.3, "no pair probe was answered from a set");
        assert!(after.4 > before.4, "no [NOT] EXISTS ran batched");
    }
}

/// Parallel relationships of one pair stay one row each when the bound-end
/// set says the pair is joined.
#[tokio::test]
async fn parallel_relationships_keep_their_multiplicity() {
    let mut writer = graph("subquery-memo-parallel").await;
    write(
        &mut writer,
        "MATCH (a:T {id: 1}), (b:T {id: 2}) CREATE (a)-[:R]->(b), (a)-[:R]->(b)",
    )
    .await;
    writer.commit_batch().await.unwrap();
    let q = "MATCH (b:T {id: 2}) UNWIND range(1, 50) AS k MATCH (a:T) \
             MATCH (a)-[r:R]->(b) RETURN a.id AS a, count(r) AS v";
    subquery_memo::set_switches_for_tests(Some((false, false, false)));
    let off = canon(&rows(&writer, q).await);
    subquery_memo::set_switches_for_tests(Some((true, true, true)));
    let on = canon(&rows(&writer, q).await);
    subquery_memo::set_switches_for_tests(None);
    assert_eq!(off, on);
}

/// A write statement reads its own writes: the per-row checks after a
/// CREATE see the new relationships (no memo or set spans the write).
#[tokio::test]
async fn writes_read_their_own_writes() {
    let mut writer = graph("subquery-memo-writes").await;
    subquery_memo::set_switches_for_tests(Some((true, true, true)));
    let out = write(
        &mut writer,
        "MATCH (a:T {id: 6}), (b:T) WHERE b.id < 6 CREATE (a)-[:R]->(b) \
         WITH a, b RETURN b.id AS b, EXISTS { MATCH (a)-[:R]->(b) } AS e",
    )
    .await;
    assert_eq!(out.len(), 5);
    for row in &out {
        assert_eq!(row.get("e"), Some(&RuntimeValue::Bool(true)), "{row:?}");
    }
    writer.commit_batch().await.unwrap();
    let v = value(
        &writer,
        "MATCH (a:T {id: 6}) UNWIND range(1, 40) AS k MATCH (b:T) \
         WHERE (a)-[:R]->(b) RETURN count(*) AS v",
    )
    .await;
    subquery_memo::set_switches_for_tests(None);
    assert_eq!(v, i(5 * 40));
}
