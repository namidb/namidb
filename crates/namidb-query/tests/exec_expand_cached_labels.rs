//! A warm single hop with a target label decides the endpoints the node
//! caches already hold from the labels of those cached views: the same rows
//! as the cold run, and only the endpoints the caches do not hold go to the
//! label sidecar.

use std::collections::BTreeMap;
use std::sync::Arc;

use namidb_core::id::{NamespaceId, NodeId};
use namidb_core::schema::{DataType, LabelDef, PropertyDef, SchemaBuilder};
use namidb_core::value::Value as CoreValue;
use namidb_storage::{
    EdgeWriteRecord, NamespacePaths, NodeViewCache, NodeWriteRecord, SessionCaches, SstCache,
    WriterSession,
};
use object_store::memory::InMemory;
use object_store::ObjectStore;

use namidb_query::{execute, lower, parse, Params};

const PER_LABEL: usize = 60;

fn named(name: &str) -> NodeWriteRecord {
    let mut props: BTreeMap<String, CoreValue> = BTreeMap::new();
    props.insert("name".into(), CoreValue::Str(name.into()));
    NodeWriteRecord {
        properties: props,
        schema_version: 1,
        ..Default::default()
    }
}

fn names(rows: &[namidb_query::Row]) -> Vec<String> {
    let mut out: Vec<String> = rows
        .iter()
        .map(|row| format!("{:?}", row.get("n")))
        .collect();
    out.sort();
    out
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_warm_hop_takes_endpoint_labels_from_cached_views() {
    // This counts the label-sidecar probes of the whole-read path; the
    // projected endpoint reads (3.7) consult neither the sidecar nor the
    // caches, so they are switched off here.
    namidb_storage::read::set_projected_node_reads_for_tests(Some(false));
    let node_cache = Arc::new(NodeViewCache::new(256 << 20));
    let sst_cache = SstCache::new(256 * 1024 * 1024);
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let paths = NamespacePaths::new(
        "tenants",
        NamespaceId::new("exec-expand-cached-labels").unwrap(),
    );
    let mut writer = WriterSession::open_with_caches(
        store,
        paths,
        SessionCaches {
            sst_cache: Some(sst_cache.clone()),
            node_cache: Some(node_cache.clone()),
            adjacency_cache: None,
        },
    )
    .await
    .unwrap();

    let hub = NodeId::new();
    writer.upsert_node("Person", hub, &named("hub")).unwrap();
    for ordinal in 0..PER_LABEL {
        for label in ["Green", "Red"] {
            let id = NodeId::new();
            writer
                .upsert_node(label, id, &named(&format!("{label}-{ordinal}")))
                .unwrap();
            writer
                .upsert_edge("KNOWS", hub, id, &EdgeWriteRecord::default())
                .unwrap();
        }
    }
    writer.commit_batch().await.unwrap();
    let mut schema = SchemaBuilder::new();
    for label in ["Person", "Green", "Red"] {
        schema = schema
            .label(LabelDef {
                name: label.into(),
                properties: vec![PropertyDef::new("name", DataType::Utf8, false).unwrap()],
            })
            .unwrap();
    }
    writer.flush(schema.build()).await.unwrap();

    let green = lower(
        &parse("MATCH (h:Person {name: 'hub'})-[:KNOWS]->(t:Green) RETURN t.name AS n").unwrap(),
    )
    .unwrap();
    let snapshot = writer.snapshot();
    let before = sst_cache.label_membership_candidates();
    let cold = execute(&green, &snapshot, &Params::new()).await.unwrap();
    let cold_candidates = sst_cache.label_membership_candidates() - before;
    assert_eq!(cold.len(), PER_LABEL);

    // A fresh snapshot: only the shared node cache carries the views over.
    let snapshot = writer.snapshot();
    let before = sst_cache.label_membership_candidates();
    let warm = execute(&green, &snapshot, &Params::new()).await.unwrap();
    let warm_candidates = sst_cache.label_membership_candidates() - before;
    assert_eq!(names(&warm), names(&cold));
    assert!(
        warm_candidates < cold_candidates,
        "the cached :Green views decide their own endpoints \
         (cold {cold_candidates} candidates probed, warm {warm_candidates})"
    );

    // The :Red endpoints were proven non-members, never hydrated: a hop
    // asking for them still finds every one of them.
    let red = lower(
        &parse("MATCH (h:Person {name: 'hub'})-[:KNOWS]->(t:Red) RETURN t.name AS n").unwrap(),
    )
    .unwrap();
    let rows = execute(&red, &writer.snapshot(), &Params::new())
        .await
        .unwrap();
    assert_eq!(rows.len(), PER_LABEL);
    let rows_again = execute(&red, &writer.snapshot(), &Params::new())
        .await
        .unwrap();
    assert_eq!(names(&rows_again), names(&rows));
    // And a hop over both labels at once sees each endpoint once.
    let any =
        lower(&parse("MATCH (h:Person {name: 'hub'})-[:KNOWS]->(t) RETURN t.name AS n").unwrap())
            .unwrap();
    let all = execute(&any, &writer.snapshot(), &Params::new())
        .await
        .unwrap();
    assert_eq!(all.len(), 2 * PER_LABEL);
}
