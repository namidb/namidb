//! 3.7: a path read only through `length()` walks the topology
//! (`exec::path_length`).
//!
//! Differential: each statement runs with the analysis on and off, on a
//! graph with parallel relationships, relationship properties, a flushed
//! batch and an unflushed batch on top. Rows must be equal in order.

use std::collections::BTreeMap;
use std::sync::Arc;

use namidb_core::id::{NamespaceId, NodeId};
use namidb_core::schema::{DataType, LabelDef, PropertyDef, Schema, SchemaBuilder};
use namidb_core::value::Value as CoreValue;
use namidb_query::exec::path_length;
use namidb_query::{execute, lower, optimize, parse, Params, StatsCatalog};
use namidb_storage::{EdgeWriteRecord, NamespacePaths, NodeWriteRecord, WriterSession};
use object_store::memory::InMemory;
use object_store::ObjectStore;

const PEOPLE: usize = 40;

fn schema() -> Schema {
    SchemaBuilder::new()
        .label(LabelDef {
            name: "P".into(),
            properties: vec![
                PropertyDef::new("k", DataType::Int64, true).unwrap(),
                PropertyDef::new("f", DataType::Utf8, true).unwrap(),
            ],
        })
        .unwrap()
        .build()
}

struct Rng(u64);
impl Rng {
    fn below(&mut self, n: u64) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0 % n
    }
}

async fn fixture(seed: u64) -> WriterSession {
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let paths = NamespacePaths::new("tenants", NamespaceId::new("len-paths").unwrap());
    let mut w = WriterSession::open(store, paths).await.unwrap();
    let mut rng = Rng(seed);
    let people: Vec<NodeId> = (0..PEOPLE).map(|_| NodeId::new()).collect();
    for (k, id) in people.iter().enumerate() {
        let mut properties = BTreeMap::new();
        properties.insert("k".to_string(), CoreValue::I64(k as i64));
        properties.insert("f".to_string(), CoreValue::Str(format!("f{}", k % 5)));
        w.upsert_node(
            "P",
            *id,
            &NodeWriteRecord {
                properties,
                schema_version: 1,
                ..Default::default()
            },
        )
        .unwrap();
    }
    for batch in 0..2 {
        for _ in 0..70 {
            let a = people[rng.below(PEOPLE as u64) as usize];
            let b = people[rng.below(PEOPLE as u64) as usize];
            let mut properties = BTreeMap::new();
            properties.insert("w".to_string(), CoreValue::I64(rng.below(100) as i64));
            w.upsert_edge(
                "R",
                a,
                b,
                &EdgeWriteRecord {
                    properties,
                    schema_version: 1,
                },
            )
            .unwrap();
        }
        w.commit_batch().await.unwrap();
        // The first batch is flushed (SSTs, the adjacency), the second stays
        // in the memtable on top.
        if batch == 0 {
            w.flush(schema()).await.unwrap();
        }
    }
    w
}

async fn run(w: &WriterSession, query: &str, on: bool) -> String {
    let snapshot = w.snapshot();
    let catalog = StatsCatalog::from_manifest(&snapshot.manifest().manifest);
    let plan = optimize(lower(&parse(query).unwrap()).unwrap(), &catalog);
    path_length::set_enabled_for_tests(Some(on));
    let out = execute(&plan, &snapshot, &Params::new()).await;
    path_length::set_enabled_for_tests(None);
    match out {
        Ok(rows) => format!("{rows:?}"),
        Err(e) => format!("error: {e}"),
    }
}

const QUERIES: &[&str] = &[
    "MATCH p = (a:P {k: 0})-[:R*1..3]-(b:P) RETURN b.k AS b, length(p) AS l",
    "MATCH p = (a:P {k: 1})-[:R*1..3]->(b:P) WHERE length(p) >= 2 RETURN b.k AS b, length(p) AS l",
    "MATCH (a:P {k: 2}), (b:P {f: 'f3'}) WHERE a <> b \
     MATCH p = shortestPath((a)-[:R*1..3]-(b)) \
     WITH min(length(p)) AS d, b ORDER BY d, b.k RETURN b.k AS b, d",
    "MATCH (a:P {k: 3}), (b:P) WHERE a <> b \
     MATCH p = allShortestPaths((a)-[:R*1..4]-(b)) RETURN b.k AS b, length(p) AS l, count(*) AS n",
    "MATCH p = (a:P)-[:R*2..2]->(b:P) RETURN count(*) AS n, sum(length(p)) AS s",
    // Read through more than length(): keeps the full read (the oracle side).
    "MATCH p = (a:P {k: 4})-[:R*1..2]->(b:P) RETURN [r IN relationships(p) | r.w] AS ws, length(p) AS l",
];

#[tokio::test]
async fn length_only_paths_answer_as_before() {
    for seed in [7u64, 42, 1234] {
        let w = fixture(seed).await;
        for q in QUERIES {
            let got = run(&w, q, true).await;
            let want = run(&w, q, false).await;
            assert_eq!(got, want, "seed {seed}: `{q}`");
            assert!(!got.starts_with("error"), "{q}: {got}");
        }
    }
}
