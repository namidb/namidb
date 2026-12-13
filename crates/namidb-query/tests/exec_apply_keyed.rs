//! 3.8 (Q1): correlated subplans answered once per distinct imported value,
//! the hash join's WHERE split into a build part (once per chain row) and a
//! probe part, and the hash join and id-chain walk under a LIMIT.
//!
//! Differential: every statement runs with the statement memo, the hash join
//! and the id-chain walk off (one subplan run per row, the oracle) and with
//! each of them on, over random graphs with parallel relationships,
//! self-loops and a store that is part flushed, part memtable. The rows must
//! be the same, in the same order, and an error must be the same error.

use std::collections::BTreeMap;
use std::sync::Arc;

use namidb_core::id::{NamespaceId, NodeId};
use namidb_core::schema::{DataType, EdgeTypeDef, LabelDef, PropertyDef, Schema, SchemaBuilder};
use namidb_core::value::Value as CoreValue;
use namidb_query::exec::{apply_join, id_chain, subquery_memo};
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

/// Statements over correlated subplans whose imported values repeat.
const QUERIES: &[&str] = &[
    // OPTIONAL MATCH whose WHERE reads an outer variable the pattern does not.
    "MATCH (a:P)-[:K]->(c:P) OPTIONAL MATCH (a)-[:I]->(g:G) WHERE g.w <> c.w \
     RETURN a.id AS a, c.id AS c, g.id AS g",
    // ... through an EXISTS / COUNT subquery, and an inline property map.
    "MATCH (a:P)-[:K]->(c:P) OPTIONAL MATCH (a)-[:I]->(g:G) WHERE EXISTS { MATCH (g)-[:M]->(c) } \
     RETURN a.id AS a, c.id AS c, g.id AS g",
    "MATCH (a:P)-[:K]->(c:P) OPTIONAL MATCH (a)-[:I]->(g:G) \
     WHERE COUNT { MATCH (g)-[:M]->(y) WHERE y.w = c.w } > 0 RETURN a.id AS a, c.id AS c, g.id AS g",
    "MATCH (a:P)-[:K]->(c:P) OPTIONAL MATCH (a)-[:I]->(g:G {w: c.w}) \
     RETURN a.id AS a, c.id AS c, g.id AS g",
    // A pattern naming no outer variable.
    "MATCH (a:P) WHERE a.id < 3 OPTIONAL MATCH (g:G {id: 1000}) RETURN a.id AS a, g.id AS g",
    // The app's shape: two OPTIONAL MATCH, the second filtered, and the
    // same with a probe-side predicate.
    "MATCH (g:G) OPTIONAL MATCH (g)-[:O]->(q:Q) OPTIONAL MATCH (g)-[:O]->(r:Q) WHERE r.w = 1 \
     RETURN g.id AS g, q.id AS q, r.id AS r",
    "MATCH (g:G) OPTIONAL MATCH (g)-[:O]->(q:Q) OPTIONAL MATCH (g)-[:O]->(r:Q) \
     WHERE r.w = 1 AND r.id > q.id RETURN g.id AS g, q.id AS q, r.id AS r",
    "MATCH (g:G) OPTIONAL MATCH (g)-[:O]->(q:Q) OPTIONAL MATCH (g)-[:O]->(r:Q) \
     WHERE r.id > q.id AND r.w = 1 RETURN g.id AS g, q.id AS q, r.id AS r",
    // Correlated CALL with aggregates, COUNT {}, COLLECT {}, comprehensions.
    "MATCH (a:P)-[:K]-(b:P) CALL (b) { MATCH (b)-[:I]->(g:G) RETURN count(g) AS n, collect(g.id) AS gs } \
     RETURN a.id AS a, b.id AS b, n, gs",
    "MATCH (a:P)-[:K]-(b:P) RETURN a.id AS a, COUNT { MATCH (b)-[:I]->(g:G) WHERE g.w <> a.w } AS n",
    "MATCH (a:P)-[:K]-(b:P) RETURN a.id AS a, b.id AS b, COLLECT { MATCH (b)-[:I]->(g:G) RETURN g.id } AS gs",
    "MATCH (a:P)-[:K]-(b:P) RETURN a.id AS a, size([(b)-[:I]->(g:G) WHERE g.w = 0 | g.id]) + 1 AS n",
    "MATCH (a:P)-[:K]-(b:P) WITH a, b ORDER BY a.id, b.id \
     RETURN a.id AS a, sum(size([(b)-[:I]->(g:G) | g.id])) AS n",
    // NULL keys.
    "MATCH (g:G) OPTIONAL MATCH (g)-[:M]->(x:P {w: 2}) WITH g, x \
     CALL (x) { OPTIONAL MATCH (x)-[:I]->(h) RETURN count(h) AS n } RETURN g.id AS g, x.id AS x, n",
    // Float keys: 0.0 and -0.0 are different answers, NaN never repeats.
    "UNWIND [0.0, -0.0, 1.5, 0.0, -0.0, 0.0 / 0.0, 0.0 / 0.0, 1.5] AS x MATCH (a:P) WHERE a.id < 3 \
     CALL (a, x) { MATCH (a)-[:K]->(b) RETURN count(b) AS n, toString(x) AS t } RETURN a.id AS a, n, t",
    // A node key from a projected binding, other columns varying.
    "MATCH (a:P)-[:K]-(b:P) WITH b, a.id AS ai \
     CALL (b) { MATCH (b)-[:I]->(g) RETURN collect(g.id) AS gs } RETURN ai, b.id AS b, gs",
    // Keys repeating across the concurrent loop's segments.
    "UNWIND range(1, 700) AS i MATCH (a:P {id: i % 7}) \
     CALL (a) { MATCH (a)-[:K]->(b) RETURN count(b) AS n } RETURN i, n",
    "UNWIND range(1, 700) AS i MATCH (a:P {id: i % 5}) \
     OPTIONAL MATCH (a)-[:I]->(g:G) WHERE g.w = 1 RETURN i, g.id AS g",
    // Id-chain OPTIONAL shape, repeated rows.
    "MATCH (g:G)<-[:I]-(f:P) WITH g, collect(f) AS fs UNWIND range(1, 5) AS k \
     OPTIONAL MATCH (g)-[:O]->(q)-[:C]->(x) WHERE x IN fs RETURN g.id AS g, k, q.id AS q",
];

/// Statements under a LIMIT (the hash join and the id-chain walk under a
/// cap); each runs with every limit in [`LIMITS`].
const CAPPED: &[&str] = &[
    "MATCH (g:G) OPTIONAL MATCH (g)-[:O]->(q:Q) OPTIONAL MATCH (g)-[:O]->(r:Q) WHERE r.w = 1 \
     RETURN g.id AS g, q.id AS q, r.id AS r",
    "MATCH (a:P)-[:K]-(c) OPTIONAL MATCH (a)-[:I]->(g:G) WHERE g.w = 1 \
     RETURN a.id AS a, c.id AS c, g.id AS g",
    "MATCH (a:P)-[:K]->(c:P) OPTIONAL MATCH (a)-[:I]->(g:G) WHERE g.w <> c.w \
     RETURN a.id AS a, c.id AS c, g.id AS g",
    "MATCH (g:G)<-[:I]-(f:P) WITH g, collect(f) AS fs UNWIND range(1, 5) AS k \
     OPTIONAL MATCH (g)-[:O]->(q)-[:C]->(x) WHERE x IN fs RETURN g.id AS g, k, q.id AS q",
    "UNWIND range(1, 3000) AS i MATCH (a:P {id: i % 40}) \
     OPTIONAL MATCH (a)-[:I]->(g:G)-[:M]->(x) WHERE x IN [a] RETURN i, g.id AS g",
    // Errors on some rows: only rows before the cap may raise them.
    "MATCH (g:G) OPTIONAL MATCH (g)-[:O]->(q:Q) OPTIONAL MATCH (g)-[:O]->(r:Q) \
     WHERE 10 / (r.id - 2050) > 0 RETURN g.id AS g, q.id AS q, r.id AS r",
    "MATCH (g:G) OPTIONAL MATCH (g)-[:O]->(q:Q) OPTIONAL MATCH (g)-[:O]->(r:Q) \
     WHERE r.w = 1 AND 10 / (r.id - q.id) > 0 RETURN g.id AS g, q.id AS q, r.id AS r",
];

const LIMITS: &[usize] = &[1, 2, 7, 17, 1000];

/// Statements that raise an error on some row (the error must be the
/// oracle's); every other statement must succeed.
const ERRORING: &[&str] = &[
    "MATCH (a:P)-[:K]-(b:P) CALL (b) { MATCH (b)-[:I]->(g) RETURN sum(10 / (b.id - 7)) AS n } \
     RETURN a.id AS a, n",
    "MATCH (g:G) OPTIONAL MATCH (g)-[:O]->(q:Q) OPTIONAL MATCH (g)-[:O]->(r:Q) \
     WHERE 10 / (r.id - 2050) > 0 RETURN g.id AS g, q.id AS q, r.id AS r",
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

/// `(statement memo, hash join, id-chain walk)` switch sets.
const MODES: &[(bool, bool, bool)] = &[
    (true, false, false),
    (false, true, false),
    (false, false, true),
    (true, true, true),
];

async fn run_in(
    writer: &WriterSession,
    query: &str,
    (memo, join, chain): (bool, bool, bool),
) -> Result<Vec<String>, String> {
    subquery_memo::set_switches_for_tests(Some((memo, memo, memo)));
    apply_join::set_for_tests(Some(join));
    id_chain::set_for_tests(Some(chain));
    let out = run(writer, query).await;
    subquery_memo::set_switches_for_tests(None);
    apply_join::set_for_tests(None);
    id_chain::set_for_tests(None);
    out
}

async fn differential(writer: &WriterSession, seed: u64, query: &str) {
    let oracle = run_in(writer, query, (false, false, false)).await;
    if !ERRORING.contains(&query) {
        assert!(oracle.is_ok(), "seed {seed}: `{query}`: {oracle:?}");
    }
    for &mode in MODES {
        let on = run_in(writer, query, mode).await;
        assert_eq!(oracle, on, "seed {seed}, mode {mode:?}: `{query}`");
    }
}

#[tokio::test]
async fn repeated_keys_answer_as_one_run_per_row_does() {
    for seed in 1..=6u64 {
        let writer = random_graph(&format!("apply-keyed-{seed}"), seed).await;
        for query in QUERIES.iter().chain(ERRORING) {
            differential(&writer, seed, query).await;
        }
    }
}

#[tokio::test]
async fn capped_applies_answer_as_one_run_per_row_does() {
    for seed in 1..=5u64 {
        let writer = random_graph(&format!("apply-keyed-cap-{seed}"), seed).await;
        for query in CAPPED {
            for limit in LIMITS {
                let capped = format!("{query} LIMIT {limit}");
                let oracle = run_in(&writer, &capped, (false, false, false)).await;
                if let Ok(rows) = &oracle {
                    assert!(rows.len() <= *limit, "`{capped}`");
                }
                for &mode in MODES {
                    let on = run_in(&writer, &capped, mode).await;
                    assert_eq!(oracle, on, "seed {seed}, mode {mode:?}: `{capped}`");
                }
            }
        }
    }
}
