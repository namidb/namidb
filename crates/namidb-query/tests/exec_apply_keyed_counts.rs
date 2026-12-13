//! 3.8 (Q1): the route counters prove the work is done once. This file
//! holds ONE test, so the process-wide counters move only for it (under
//! plain `cargo test` the tests of one file share a process).

use std::collections::BTreeMap;
use std::sync::Arc;

use namidb_core::id::{NamespaceId, NodeId};
use namidb_core::schema::{DataType, EdgeTypeDef, LabelDef, PropertyDef, Schema, SchemaBuilder};
use namidb_core::value::Value as CoreValue;
use namidb_query::exec::{apply_join, subquery_memo};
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

async fn run(writer: &WriterSession, query: &str) -> Vec<String> {
    let snapshot = writer.snapshot();
    let catalog = StatsCatalog::from_manifest(&snapshot.manifest().manifest);
    let plan = optimize(lower(&parse(query).unwrap()).unwrap(), &catalog);
    execute(&plan, &snapshot, &Params::new())
        .await
        .unwrap_or_else(|e| panic!("`{query}`: {e}"))
        .iter()
        .map(|r| format!("{:?}", r.bindings))
        .collect()
}

#[tokio::test]
async fn repeated_keys_run_once_and_the_filter_is_built_once() {
    let writer = random_graph("apply-keyed-counts", 4).await;

    // 700 equal rows: one subplan run, 699 reused answers.
    for query in [
        "MATCH (a:P {id: 1}) UNWIND range(1, 700) AS i WITH a \
         CALL (a) { MATCH (a)-[:K]-(b) WHERE b.w <= 1 RETURN count(b) AS n } RETURN sum(n) AS s",
        "MATCH (a:P {id: 1}) UNWIND range(1, 700) AS i WITH a \
         RETURN sum(COUNT { MATCH (a)-[:K]-(b) WHERE b.w <= 1 }) AS s",
        "MATCH (a:P {id: 1}) UNWIND range(1, 700) AS i WITH a \
         RETURN sum(size([(a)-[:K]-(b) WHERE b.w <= 1 | b.id])) AS s",
    ] {
        let before = subquery_memo::apply_run_counters();
        let on = run(&writer, query).await;
        let after = subquery_memo::apply_run_counters();
        let ran = (after[0] - before[0]) + (after[2] - before[2]);
        let reused = (after[1] - before[1]) + (after[3] - before[3]);
        assert_eq!((ran, reused), (1, 699), "`{query}`");
        subquery_memo::set_switches_for_tests(Some((false, false, false)));
        let before = subquery_memo::apply_run_counters();
        let off = run(&writer, query).await;
        let after = subquery_memo::apply_run_counters();
        subquery_memo::set_switches_for_tests(None);
        assert_eq!(on, off, "`{query}`");
        let ran = (after[0] - before[0]) + (after[2] - before[2]);
        assert_eq!(ran, 700, "memo off: one run per row for `{query}`");
    }

    // The app's shape: the second OPTIONAL MATCH's WHERE is evaluated once
    // per chain row (the build side), never per (row x chain row) pair.
    let query = "MATCH (g:G) WITH g ORDER BY g.id LIMIT 1 \
                 OPTIONAL MATCH (g)-[:O]->(q:Q) OPTIONAL MATCH (g)-[:O]->(r:Q) WHERE r.w = 1 \
                 RETURN count(*) AS c";
    let degree = run(
        &writer,
        "MATCH (g:G) WITH g ORDER BY g.id LIMIT 1 MATCH (g)-[:O]->(q:Q) RETURN count(*) AS c",
    )
    .await;
    let (rows0, build0, probe0) = apply_join::counters();
    let on = run(&writer, query).await;
    let (rows1, build1, probe1) = apply_join::counters();
    assert!(rows1 > rows0, "the join answered no row");
    assert_eq!(
        probe1 - probe0,
        0,
        "no predicate is left for the probe side"
    );
    assert!(build1 > build0, "the WHERE ran on the build side");
    // One evaluation per chain row: at most the group's degree.
    let d: u64 = degree[0]
        .split("Integer(")
        .nth(1)
        .and_then(|t| t.split(')').next())
        .and_then(|n| n.parse().ok())
        .expect("a count");
    assert!(
        build1 - build0 <= d,
        "{} build evaluations for degree {d}",
        build1 - build0
    );
    apply_join::set_for_tests(Some(false));
    let off = run(&writer, query).await;
    apply_join::set_for_tests(None);
    assert_eq!(on, off);

    // Under a LIMIT the join still answers (3.8).
    let (rows0, _, _) = apply_join::counters();
    run(
        &writer,
        "MATCH (g:G) OPTIONAL MATCH (g)-[:O]->(q:Q) OPTIONAL MATCH (g)-[:O]->(r:Q) WHERE r.w = 1 \
         RETURN g.id AS g, q.id AS q, r.id AS r LIMIT 5",
    )
    .await;
    let (rows1, _, _) = apply_join::counters();
    assert!(rows1 > rows0, "the join answered no row under a LIMIT");
}
