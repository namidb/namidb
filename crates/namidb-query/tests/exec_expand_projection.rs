//! Expand targets and id / property lookups bind only the properties the
//! statement reads.
//!
//! The projection-pushdown analysis already knew, per alias, which
//! properties are read; it only fed node scans. Expand targets and lookups
//! were bound with every property (a 2 KB text and an embedding per row for
//! `RETURN b.small`). Every whole-value use must still see the whole node:
//! `RETURN b`, `collect(b)`, `properties(b)`, `keys(b)`, `WITH b AS c`,
//! `b = c`, writes, `nodes(p)`, and an alias that a UNION branch returns
//! whole. Each query runs on the 3.5.4 path and the 3.6 path and the rows
//! must be identical.

use std::collections::BTreeMap;
use std::sync::Arc;

use namidb_core::id::{NamespaceId, NodeId};
use namidb_core::value::Value as CoreValue;
use namidb_query::exec::graph_routes::{self, set_switches_for_tests};
use namidb_query::{execute, lower, optimize, parse, Params, StatsCatalog};
use namidb_storage::{EdgeWriteRecord, NamespacePaths, NodeWriteRecord, WriterSession};
use object_store::memory::InMemory;
use object_store::ObjectStore;

fn fat(n: i64) -> NodeWriteRecord {
    let mut properties = BTreeMap::new();
    properties.insert("small".to_string(), CoreValue::I64(n));
    properties.insert("uid".to_string(), CoreValue::Str(format!("u{n}")));
    properties.insert("text".to_string(), CoreValue::Str("x".repeat(2048)));
    properties.insert(
        "emb".to_string(),
        CoreValue::Vec((0..64).map(|i| (i as f32 + n as f32) / 100.0).collect()),
    );
    NodeWriteRecord {
        properties,
        schema_version: 0,
        ..Default::default()
    }
}

async fn fixture() -> WriterSession {
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let paths = NamespacePaths::new("tenants", NamespaceId::new("expand-projection").unwrap());
    let mut w = WriterSession::open(store, paths).await.unwrap();
    let a: Vec<NodeId> = (0..20).map(|_| NodeId::new()).collect();
    let b: Vec<NodeId> = (0..60).map(|_| NodeId::new()).collect();
    for (i, id) in a.iter().enumerate() {
        w.upsert_node("A", *id, &fat(i as i64)).unwrap();
    }
    for (i, id) in b.iter().enumerate() {
        w.upsert_node("B", *id, &fat(100 + i as i64)).unwrap();
    }
    for (i, src) in a.iter().enumerate() {
        for k in 0..5 {
            w.upsert_edge(
                "R",
                *src,
                b[(i * 3 + k) % b.len()],
                &EdgeWriteRecord::default(),
            )
            .unwrap();
        }
    }
    for (i, src) in b.iter().enumerate() {
        w.upsert_edge("R", *src, b[(i + 1) % b.len()], &EdgeWriteRecord::default())
            .unwrap();
    }
    w.commit_batch().await.unwrap();
    let schema = w.schema().clone();
    w.flush(schema).await.unwrap();
    // One memtable node with an edge.
    let late = NodeId::new();
    w.upsert_node("B", late, &fat(999)).unwrap();
    w.upsert_edge("R", a[0], late, &EdgeWriteRecord::default())
        .unwrap();
    w.commit_batch().await.unwrap();
    w
}

async fn run(w: &WriterSession, q: &str, mask: u16) -> Vec<String> {
    set_switches_for_tests(Some(mask));
    let snap = w.snapshot();
    let catalog = StatsCatalog::from_manifest(&snap.manifest().manifest);
    let plan = optimize(lower(&parse(q).unwrap()).unwrap(), &catalog);
    let rows = execute(&plan, &snap, &Params::new()).await;
    set_switches_for_tests(None);
    let mut rows: Vec<String> = rows
        .unwrap_or_else(|e| panic!("{q}: {e}"))
        .into_iter()
        .map(|row| format!("{:?}", row.bindings))
        .collect();
    rows.sort();
    rows
}

#[tokio::test]
async fn projected_bindings_return_the_same_rows() {
    let w = fixture().await;
    let queries = [
        // Projected (property reads only).
        "MATCH (a:A)-[:R]->(b) RETURN b.small AS s",
        "MATCH (a:A)-[:R]->(b) WHERE b.small > 105 RETURN a.uid AS a, b.small AS s",
        "MATCH (a:A)-[:R]->(b) RETURN b.small AS s ORDER BY s DESC LIMIT 7",
        "MATCH (a:A)-[:R*1..2]->(b) RETURN a.small AS a, b.small AS s",
        "MATCH (a:A)-[:R*0..2]->(b) RETURN b.small AS s, b.uid AS u",
        "MATCH (a:A {uid: 'u3'})-[:R]->(b) RETURN b.small AS s",
        "MATCH (b:B) WHERE b.uid = 'u105' RETURN b.small AS s",
        "MATCH (a:A)-[:R]->(b) RETURN labels(b) AS l, id(b) AS i, b.small AS s",
        "MATCH (a:A) OPTIONAL MATCH (a)-[:R]->(b:A) RETURN a.small AS a, b.small AS s",
        // Whole-value uses keep everything.
        "MATCH (a:A)-[:R]->(b) RETURN b",
        "MATCH (a:A)-[:R]->(b) RETURN a.small AS a, collect(b) AS bs",
        "MATCH (a:A)-[:R]->(b) RETURN properties(b) AS p",
        "MATCH (a:A)-[:R]->(b) RETURN keys(b) AS k",
        "MATCH (a:A)-[:R]->(b) RETURN *",
        "MATCH (a:A)-[:R]->(b) WITH * RETURN b",
        "MATCH (a:A)-[:R]->(b) RETURN b['text'] AS t",
        "MATCH (a:A)-[:R]->(b) RETURN CASE WHEN b.small > 0 THEN b END AS x",
        "MATCH (a:A)-[:R]->(b) WITH b AS c RETURN c.text AS t, c.small AS s",
        "MATCH (a:A)-[:R]->(b) WITH b AS c RETURN c",
        "MATCH (a:A {uid: 'u2'})-[:R]->(b) MATCH (c:B) WHERE b = c RETURN b.small AS s",
        "MATCH (a:A)-[:R]->(b)-[:R]->(c) RETURN b = c AS same, c.small AS s",
        "MATCH p = (a:A)-[:R*1..2]->(b) RETURN nodes(p) AS ns",
        "MATCH p = (a:A)-[:R]->(b) RETURN b.small AS s, last(nodes(p)) AS l",
        "MATCH (a:A)-[:R]->(b) RETURN b.small AS x UNION ALL MATCH (a:A)-[:R]->(b) RETURN b AS x",
        "MATCH (a:A)-[:R]->(b) RETURN b AS x UNION MATCH (b:B)-[:R]->(a) RETURN a.small AS x",
        "MATCH (a:A)-[:R]->(b) WHERE EXISTS { MATCH (b)-[:R]->(c) WHERE c.small > 110 } RETURN b.small AS s",
        "MATCH (a:A)-[:R]->(b) RETURN [ (b)-[:R]->(c) | c.small ] AS cs",
        "MATCH (a:A)-[:R]->(b) RETURN [ (b)-[:R]->(c) | c ] AS cs",
    ];
    // The dropped-property counter sees what a binding leaves out of a
    // whole view; the projected reads (3.7: variable-length levels too)
    // return views that already hold only the kept properties.
    namidb_storage::read::set_projected_node_reads_for_tests(Some(false));
    let before = graph_routes::counters();
    for q in queries {
        let old = run(&w, q, graph_routes::ALL_OFF).await;
        let new = run(&w, q, graph_routes::ALL_ON).await;
        assert!(!old.is_empty(), "{q} must return rows to mean anything");
        assert!(old == new, "rows differ for {q}");
    }
    let after = graph_routes::counters();
    assert!(after.projected_bindings > before.projected_bindings);
    assert!(
        after.projected_dropped_properties > before.projected_dropped_properties,
        "the text and embedding properties were left out of projected bindings"
    );
    namidb_storage::read::set_projected_node_reads_for_tests(None);
}

#[tokio::test]
async fn writes_through_a_projected_alias_keep_every_property() {
    for mask in [graph_routes::ALL_OFF, graph_routes::ALL_ON] {
        let mut w = fixture().await;
        set_switches_for_tests(Some(mask));
        let q = "MATCH (a:A {uid: 'u1'})-[:R]->(b) SET b.small = b.small + 1000";
        let snap_plan = {
            let snap = w.snapshot();
            let catalog = StatsCatalog::from_manifest(&snap.manifest().manifest);
            optimize(lower(&parse(q).unwrap()).unwrap(), &catalog)
        };
        namidb_query::execute_write(&snap_plan, &mut w, &Params::new())
            .await
            .unwrap();
        set_switches_for_tests(None);
        let rows = run(
            &w,
            "MATCH (b:B) WHERE b.small >= 1000 RETURN b.small AS s, size(b.text) AS t, size(b.emb) AS e",
            graph_routes::ALL_OFF,
        )
        .await;
        assert_eq!(rows.len(), 5, "{rows:?}");
        assert!(
            rows.iter()
                .all(|r| r.contains("Integer(2048)") && r.contains("Integer(64)")),
            "a write through the alias must not drop unread properties: {rows:?}"
        );
    }
}
