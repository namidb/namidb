//! A compaction whose prepare overlaps a flush still installs (3.6 c-int2).
//!
//! Since 3.6 c-write a flush folds the NDV sketches of the older level-0
//! node descriptors into the one it adds (their sketches become markers).
//! A compaction prepared before that flush then saw its inputs "changed"
//! and was abandoned as stale, so under steady ingest the periodic
//! compaction could be starved while level 0 grows. The install now accepts
//! an input whose only change is that fold; every node and every NDV key
//! survives the install.

use std::collections::BTreeMap;
use std::sync::Arc;

use namidb_core::id::{NamespaceId, NodeId};
use namidb_core::value::Value;
use namidb_storage::manifest::{SstKind, SstLevel};
use namidb_storage::{NamespacePaths, NodeWriteRecord, WriterSession};
use object_store::memory::InMemory;
use object_store::ObjectStore;

fn record(name: &str) -> NodeWriteRecord {
    NodeWriteRecord {
        properties: BTreeMap::from([("name".into(), Value::Str(name.into()))]),
        schema_version: 0,
        labels: vec![],
    }
}

async fn commit_and_flush(writer: &mut WriterSession, ids: &[NodeId], tag: &str) {
    for (i, id) in ids.iter().enumerate() {
        writer
            .upsert_node("Person", *id, &record(&format!("{tag}-{i}")))
            .unwrap();
    }
    writer.commit_batch().await.unwrap();
    let schema = writer.snapshot().manifest().manifest.schema.clone();
    writer.flush(schema).await.unwrap();
}

fn l0_nodes(writer: &WriterSession) -> Vec<namidb_storage::manifest::SstDescriptor> {
    writer
        .snapshot()
        .manifest()
        .manifest
        .ssts
        .iter()
        .filter(|d| d.kind == SstKind::Nodes && d.level == SstLevel::L0)
        .cloned()
        .collect()
}

#[tokio::test]
async fn a_compaction_prepared_before_a_flush_installs_after_it() {
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let paths = NamespacePaths::new("tenants", NamespaceId::new("c-int2-fold").unwrap());
    let mut w = WriterSession::open(store, paths).await.unwrap();

    let mut all = Vec::new();
    for tag in ["first", "second"] {
        let ids: Vec<NodeId> = (0..20).map(|_| NodeId::new()).collect();
        commit_and_flush(&mut w, &ids, tag).await;
        all.extend(ids);
    }
    let before = l0_nodes(&w);
    assert_eq!(before.len(), 2, "two level-0 node SSTs");

    // Prepare off the writer, then a flush lands before the install.
    let basis = w.compaction_basis();
    let schema = w.snapshot().manifest().manifest.schema.clone();
    let prepared = basis.prepare(&schema).await.unwrap();
    let ids: Vec<NodeId> = (0..20).map(|_| NodeId::new()).collect();
    commit_and_flush(&mut w, &ids, "interleaved").await;
    all.extend(ids);

    // The flush folded the inputs' sketches (the case this test is about).
    let after = l0_nodes(&w);
    let folded = before
        .iter()
        .filter(|input| {
            after
                .iter()
                .any(|now| now.id == input.id && now != *input)
        })
        .count();
    assert!(
        namidb_storage::ndv_fold::fold_enabled(),
        "the fold is on by default"
    );
    assert!(folded > 0, "the interleaved flush changed a prepared input");

    let tolerated = namidb_storage::ndv_fold::fold_tolerated_inputs();
    let outcome = w.install_prepared_compaction(prepared).await.unwrap();
    assert!(
        outcome.source_ssts_removed >= 2,
        "the prepared compaction installs ({} removed)",
        outcome.source_ssts_removed
    );
    assert!(namidb_storage::ndv_fold::fold_tolerated_inputs() > tolerated);

    // Every node is still there, and every (label, property) key still has
    // a live real sketch (a holder), so no NDV is lost.
    let snapshot = w.snapshot();
    for id in &all {
        assert!(
            snapshot.lookup_node("Person", *id).await.unwrap().is_some(),
            "node {id} survives"
        );
    }
    let manifest = &snapshot.manifest().manifest;
    let mut keys = BTreeMap::new();
    for descriptor in manifest.ssts.iter().filter(|d| d.kind == SstKind::Nodes) {
        for stat in &descriptor.per_label_property_stats {
            let real = stat
                .ndv_estimate
                .as_ref()
                .is_some_and(|bytes| namidb_storage::ndv_fold::marker_target(bytes).is_none());
            *keys
                .entry((stat.label_id, stat.property.clone()))
                .or_insert(false) |= real;
        }
    }
    assert!(!keys.is_empty(), "the node SSTs carry stats");
    assert!(
        keys.values().all(|real| *real),
        "every key keeps a real sketch: {keys:?}"
    );
}
