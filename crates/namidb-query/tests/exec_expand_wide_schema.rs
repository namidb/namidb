//! An unlabelled endpoint on a schema with more than 8 labels is proven to
//! exist from the label sidecar, not hydrated.
//!
//! 3.5.4 declined the existence proof once a node SST held more than 8
//! labels, so `MATCH (a:L0)-[:R]->() RETURN count(*)` read every endpoint
//! as a whole node. One test function: the 3.5.4 cap override is
//! process-wide.

use std::collections::BTreeMap;
use std::sync::Arc;

use namidb_core::id::{NamespaceId, NodeId};
use namidb_core::value::Value as CoreValue;
use namidb_query::exec::graph_routes;
use namidb_query::{execute, lower, optimize, parse, Params, StatsCatalog};
use namidb_storage::read::set_existence_probe_max_labels_for_tests;
use namidb_storage::{EdgeWriteRecord, NamespacePaths, NodeWriteRecord, WriterSession};
use object_store::memory::InMemory;
use object_store::ObjectStore;

fn rec(n: i64) -> NodeWriteRecord {
    let mut properties = BTreeMap::new();
    properties.insert("n".to_string(), CoreValue::I64(n));
    NodeWriteRecord {
        properties,
        schema_version: 0,
        ..Default::default()
    }
}

#[tokio::test]
async fn twelve_label_existence_hydrates_nothing() {
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let paths = NamespacePaths::new("tenants", NamespaceId::new("wide-expand").unwrap());
    let mut w = WriterSession::open(store, paths).await.unwrap();
    let mut by_label: Vec<Vec<NodeId>> = Vec::new();
    let mut n = 0i64;
    for label in 0..12 {
        let count = if label == 0 { 50 } else { 30 };
        let ids: Vec<NodeId> = (0..count).map(|_| NodeId::new()).collect();
        for id in &ids {
            w.upsert_node(&format!("L{label}"), *id, &rec(n)).unwrap();
            n += 1;
        }
        by_label.push(ids);
    }
    // Every L0 node points at 6 nodes spread over every label.
    for (i, src) in by_label[0].iter().enumerate() {
        for k in 0..6 {
            let label = (i + k) % 12;
            let dst = by_label[label][(i * 5 + k) % by_label[label].len()];
            w.upsert_edge("R", *src, dst, &EdgeWriteRecord::default())
                .unwrap();
        }
    }
    w.commit_batch().await.unwrap();
    let schema = w.schema().clone();
    w.flush(schema).await.unwrap();
    let snap = w.snapshot();
    let catalog = StatsCatalog::from_manifest(&snap.manifest().manifest);
    let q = "MATCH (a:L0)-[:R]->() RETURN count(*) AS c";
    let plan = optimize(lower(&parse(q).unwrap()).unwrap(), &catalog);

    set_existence_probe_max_labels_for_tests(None);
    let before = graph_routes::thread_expand_hydrated_ids();
    let new = execute(&plan, &snap, &Params::new()).await.unwrap();
    let hydrated_new = graph_routes::thread_expand_hydrated_ids() - before;

    set_existence_probe_max_labels_for_tests(Some(8));
    let before = graph_routes::thread_expand_hydrated_ids();
    let old = execute(&plan, &snap, &Params::new()).await.unwrap();
    let hydrated_old = graph_routes::thread_expand_hydrated_ids() - before;
    set_existence_probe_max_labels_for_tests(None);

    assert_eq!(new, old);
    assert_eq!(
        hydrated_new, 0,
        "the 12-label existence proof hydrated endpoints"
    );
    assert!(
        hydrated_old > 0,
        "3.5.4 hydrated every endpoint past 8 labels"
    );
}
