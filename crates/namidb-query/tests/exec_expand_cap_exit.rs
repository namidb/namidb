//! A pushed-down `LIMIT` stops a variable-length expansion inside its seed.
//!
//! `MATCH (a {..})-[:R*1..k]->(b) RETURN b LIMIT n` used to enumerate the
//! whole k-hop neighbourhood of a seed before the budget was looked at (it
//! was only checked between seeds). Emission inside a seed is hop-major and
//! deterministic, so stopping once `n` rows are out yields a prefix of the
//! uncapped stream. The rows must be exactly that prefix and exactly what
//! the 3.5.4 path returns, while touching far fewer endpoints.

use std::collections::BTreeMap;
use std::sync::Arc;

use namidb_core::id::{NamespaceId, NodeId};
use namidb_core::value::Value as CoreValue;
use namidb_query::exec::graph_routes::{self, set_switches_for_tests, Switch};
use namidb_query::{execute, lower, optimize, parse, Params, RuntimeValue, StatsCatalog};
use namidb_storage::{EdgeWriteRecord, NamespacePaths, NodeWriteRecord, WriterSession};
use object_store::memory::InMemory;
use object_store::ObjectStore;

fn rec(n: i64) -> NodeWriteRecord {
    let mut properties = BTreeMap::new();
    properties.insert("n".to_string(), CoreValue::I64(n));
    properties.insert("pad".to_string(), CoreValue::Str("x".repeat(64)));
    NodeWriteRecord {
        properties,
        schema_version: 0,
        ..Default::default()
    }
}

/// A seed `A{n:0}` with a 3-level tree of fan-out 24 below it over `R`
/// (24 + 576 + 13,824 nodes), all `B`. Flushed.
async fn fixture() -> WriterSession {
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let paths = NamespacePaths::new("tenants", NamespaceId::new("cap-exit").unwrap());
    let mut w = WriterSession::open(store, paths).await.unwrap();
    let seed = NodeId::new();
    w.upsert_node("A", seed, &rec(0)).unwrap();
    let mut level = vec![seed];
    let mut n = 1i64;
    for _ in 0..3 {
        let mut next = Vec::new();
        for parent in &level {
            for _ in 0..24 {
                let child = NodeId::new();
                w.upsert_node("B", child, &rec(n)).unwrap();
                n += 1;
                w.upsert_edge("R", *parent, child, &EdgeWriteRecord::default())
                    .unwrap();
                next.push(child);
            }
        }
        level = next;
    }
    w.commit_batch().await.unwrap();
    let schema = w.schema().clone();
    w.flush(schema).await.unwrap();
    w
}

async fn ns(w: &WriterSession, q: &str) -> Vec<i64> {
    let snap = w.snapshot();
    let catalog = StatsCatalog::from_manifest(&snap.manifest().manifest);
    let plan = optimize(lower(&parse(q).unwrap()).unwrap(), &catalog);
    execute(&plan, &snap, &Params::new())
        .await
        .unwrap()
        .into_iter()
        .map(|row| match row.get("n") {
            Some(RuntimeValue::Integer(n)) => *n,
            other => panic!("n: {other:?}"),
        })
        .collect()
}

#[tokio::test]
async fn limit_stops_inside_the_seed_and_keeps_the_prefix() {
    let w = fixture().await;
    let full = ns(&w, "MATCH (a:A {n: 0})-[:R*1..3]->(b) RETURN b.n AS n").await;
    assert_eq!(full.len(), 24 + 576 + 13_824);
    for limit in [1usize, 10, 30, 700] {
        let q = format!("MATCH (a:A {{n: 0}})-[:R*1..3]->(b) RETURN b.n AS n LIMIT {limit}");
        let q_whole = format!("MATCH (a:A {{n: 0}})-[:R*1..3]->(b) RETURN b AS b LIMIT {limit}");

        set_switches_for_tests(Some(graph_routes::ALL_OFF));
        let old = ns(&w, &q).await;
        let before = graph_routes::thread_expand_hydrated_ids();
        let snap = w.snapshot();
        let plan = optimize(
            lower(&parse(&q_whole).unwrap()).unwrap(),
            &StatsCatalog::default(),
        );
        let old_whole = execute(&plan, &snap, &Params::new()).await.unwrap();
        let old_cost = graph_routes::thread_expand_hydrated_ids() - before;

        set_switches_for_tests(Some(graph_routes::all_but(&[])));
        let exits = graph_routes::counters().cap_exits;
        let new = ns(&w, &q).await;
        let before = graph_routes::thread_expand_hydrated_ids();
        let new_whole = execute(&plan, &snap, &Params::new()).await.unwrap();
        let new_cost = graph_routes::thread_expand_hydrated_ids() - before;
        set_switches_for_tests(None);

        assert_eq!(new, full[..limit].to_vec(), "LIMIT {limit} is the prefix");
        assert_eq!(old, new, "LIMIT {limit}: same rows as 3.5.4");
        assert_eq!(old_whole, new_whole, "LIMIT {limit}: same whole nodes");
        assert!(graph_routes::counters().cap_exits > exits);
        assert!(
            new_cost <= old_cost,
            "LIMIT {limit}: hydrated {new_cost} endpoints, 3.5.4 hydrated {old_cost}"
        );
        if limit <= 30 {
            assert!(
                new_cost * 10 < old_cost,
                "LIMIT {limit}: the in-seed exit must skip the deeper levels \
                 ({new_cost} vs {old_cost} endpoints hydrated)"
            );
        }
    }
    // The capped switch alone, everything else on, gives the same rows.
    set_switches_for_tests(Some(graph_routes::all_but(&[Switch::CapExit])));
    let off = ns(
        &w,
        "MATCH (a:A {n: 0})-[:R*1..3]->(b) RETURN b.n AS n LIMIT 10",
    )
    .await;
    set_switches_for_tests(None);
    assert_eq!(off, full[..10].to_vec());
}
