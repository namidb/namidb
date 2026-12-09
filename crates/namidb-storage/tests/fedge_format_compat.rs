//! Format gating for parallel relationships and relationship indexes.
//!
//! One sequential test: it toggles `NAMIDB_PARALLEL_EDGES` (on by default
//! since 3.6 c-edges), which no other test in this binary may observe.

use std::collections::BTreeMap;
use std::sync::Arc;

use namidb_core::id::{NamespaceId, NodeId};
use namidb_core::value::Value;
use namidb_storage::{EdgeWriteRecord, NamespacePaths, NodeWriteRecord, WriterSession};
use object_store::memory::InMemory;
use object_store::ObjectStore;

fn record(w: i64) -> EdgeWriteRecord {
    EdgeWriteRecord {
        properties: BTreeMap::from([("w".to_string(), Value::I64(w))]),
        schema_version: 1,
    }
}

async fn open(store: Arc<dyn ObjectStore>, name: &str) -> WriterSession {
    let paths = NamespacePaths::new("tenants", NamespaceId::new(name).unwrap());
    WriterSession::open(store, paths).await.unwrap()
}

async fn pair(writer: &mut WriterSession) -> (NodeId, NodeId) {
    let (a, b) = (NodeId::new(), NodeId::new());
    for id in [a, b] {
        writer
            .upsert_node("A", id, &NodeWriteRecord::default())
            .unwrap();
    }
    (a, b)
}

#[tokio::test]
async fn unused_features_write_the_old_format_and_used_ones_gate_it() {
    // Node key columns (format 4) have their own gate, tested in
    // node_key_columns.rs; this binary checks the relationship features.
    namidb_storage::sst::nodes::property_pages::set_node_key_columns_for_tests(Some(false));
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());

    // 1. A store that never uses either feature: no new manifest keys, and
    //    the stamp a 3.5.5 binary accepts (format 2, readers >= 2).
    let mut w = open(store.clone(), "fedge-compat-plain").await;
    let (a, b) = pair(&mut w).await;
    let (_, ordinal) = w.create_edge("R", a, b, &record(1), false).await.unwrap();
    assert_eq!(ordinal, 0);
    w.upsert_edge("S".to_string(), b, a, &record(2)).unwrap();
    w.commit_batch().await.unwrap();
    let schema = w.snapshot().manifest().manifest.schema.clone();
    w.flush(schema).await.unwrap();
    let manifest = (*w.snapshot().manifest().manifest).clone();
    let format = manifest.storage_format.clone().unwrap();
    assert_eq!(
        (
            format.version,
            format.min_reader_version,
            format.min_writer_version
        ),
        (2, 2, 2)
    );
    let json = serde_json::to_string(&manifest).unwrap();
    assert!(!json.contains("parallel_edge_types"), "{json}");
    assert!(!json.contains("relationship_indexes"), "{json}");
    assert!(!json.contains("__namidb_parallel"), "{json}");
    let edges = w.snapshot().scan_edge_type("R").await.unwrap();
    assert_eq!(edges.len(), 1);
    assert!(!edges[0].properties.contains_key("__namidb_parallel"));

    // 2. NAMIDB_PARALLEL_EDGES=0: a second CREATE replaces (3.5.5).
    std::env::set_var("NAMIDB_PARALLEL_EDGES", "0");
    let (_, ordinal) = w.create_edge("R", a, b, &record(5), false).await.unwrap();
    w.commit_batch().await.unwrap();
    std::env::remove_var("NAMIDB_PARALLEL_EDGES");
    assert_eq!(ordinal, 0);
    let edges = w.snapshot().scan_edge_type("R").await.unwrap();
    assert_eq!(edges.len(), 1);
    assert_eq!(edges[0].properties.get("w"), Some(&Value::I64(5)));
    assert_eq!(
        w.snapshot()
            .manifest()
            .manifest
            .storage_format
            .as_ref()
            .unwrap()
            .min_reader_version,
        2
    );

    // 3. On (NAMIDB_PARALLEL_EDGES=1, also the default since 3.6 c-edges):
    //    a parallel relationship marks the type and raises the stamp in the
    //    same commit, so a 3.5.5 reader refuses the store.
    std::env::set_var("NAMIDB_PARALLEL_EDGES", "1");
    let (_, ordinal) = w.create_edge("R", a, b, &record(6), false).await.unwrap();
    assert_eq!(ordinal, 1);
    w.commit_batch().await.unwrap();
    let manifest = w.snapshot().manifest().manifest.clone();
    assert!(manifest.has_parallel_edges("R"));
    assert!(!manifest.has_parallel_edges("S"));
    let format = manifest.storage_format.clone().unwrap();
    assert_eq!((format.version, format.min_reader_version), (3, 3));
    assert_eq!(w.snapshot().scan_edge_type("R").await.unwrap().len(), 2);
    assert_eq!(w.snapshot().count_edge_type("R").await.unwrap(), 2);
    // Deleting one keeps the other; the ordinal is never reused.
    assert!(w.delete_edge_instance("R", a, b, 0).await.unwrap());
    assert!(!w.delete_edge_instance("R", a, b, 0).await.unwrap());
    let (_, ordinal) = w.create_edge("R", a, b, &record(7), false).await.unwrap();
    assert_eq!(ordinal, 2);
    w.commit_batch().await.unwrap();
    let mut weights: Vec<Value> = w
        .snapshot()
        .lookup_edge_instances_via_sst("R", a, b)
        .await
        .unwrap()
        .into_iter()
        .map(|e| e.properties["w"].clone())
        .collect();
    weights.sort_by_key(|v| format!("{v:?}"));
    assert_eq!(weights, vec![Value::I64(6), Value::I64(7)]);
    // A user may not write the reserved property.
    let mut bad = record(1);
    bad.properties
        .insert("__namidb_parallel".into(), Value::Bool(true));
    assert!(w.create_edge("R", a, b, &bad, false).await.is_err());

    std::env::remove_var("NAMIDB_PARALLEL_EDGES");

    // 4. A relationship index on a fresh store raises the stamp too.
    let mut w2 = open(store.clone(), "fedge-compat-rix").await;
    w2.create_relationship_index_named(None, "R", "w", false)
        .await
        .unwrap();
    let format = w2
        .snapshot()
        .manifest()
        .manifest
        .storage_format
        .clone()
        .unwrap();
    assert_eq!(format.min_reader_version, 3);
}
