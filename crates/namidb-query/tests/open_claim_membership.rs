//! A kept search-filter membership survives the session's first commit after
//! its open.
//!
//! The kept set is keyed by the snapshot's node-data lineage, which includes
//! the manifest's writer id and epoch. Before 3.6 a claim wrote one writer id
//! into its manifest and committed later versions under another, so every set
//! built between the open and the first commit was rebuilt cold after it.

use std::collections::BTreeMap;
use std::sync::Arc;

use namidb_core::id::{NamespaceId, NodeId};
use namidb_core::schema::{DataType, LabelDef, PropertyDef, Schema, SchemaBuilder};
use namidb_core::value::Value as CoreValue;
use namidb_query::{filter_membership_ids_for_tests, filter_membership_paths, RuntimeValue};
use namidb_storage::ingest::OpenBootstrap;
use namidb_storage::{NamespacePaths, NodeWriteRecord, SessionCaches, WriterSession};
use object_store::memory::InMemory;
use object_store::ObjectStore;

const LABEL: &str = "Doc";

/// The path counters are process-wide: the tests run one at a time.
static SERIAL: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

fn schema() -> Schema {
    SchemaBuilder::new()
        .label(LabelDef {
            name: LABEL.into(),
            properties: vec![PropertyDef::new("flag", DataType::Bool, true).unwrap()],
        })
        .unwrap()
        .build()
}

fn paths(name: &str) -> NamespacePaths {
    NamespacePaths::new("tenants", NamespaceId::new(name).unwrap())
}

fn record(flag: bool) -> NodeWriteRecord {
    let mut properties = BTreeMap::new();
    properties.insert("flag".into(), CoreValue::Bool(flag));
    NodeWriteRecord {
        properties,
        schema_version: 1,
        ..Default::default()
    }
}

fn flag_filter() -> RuntimeValue {
    RuntimeValue::Map(
        [("flag".to_string(), RuntimeValue::Bool(true))]
            .into_iter()
            .collect(),
    )
}

/// A namespace with 40 flushed `Doc` rows, half of them flagged; the writer
/// that made it is gone.
async fn seed(store: &Arc<dyn ObjectStore>, ns: &NamespacePaths) {
    let mut writer = WriterSession::open(store.clone(), ns.clone())
        .await
        .unwrap();
    for n in 0..40 {
        writer
            .upsert_node(LABEL, NodeId::new(), &record(n % 2 == 0))
            .unwrap();
    }
    writer.commit_batch().await.unwrap();
    writer.flush(schema()).await.unwrap();
}

/// Serve the flag filter through the kept-set path and check it against a
/// full read; returns (reused, recomputed) deltas of that read.
async fn read(writer: &WriterSession, expected: usize, context: &str) -> (u64, u64) {
    let snapshot = writer.snapshot();
    let (reused, _, _, recomputed) = filter_membership_paths();
    let served = filter_membership_ids_for_tests(&snapshot, LABEL, &flag_filter(), false)
        .await
        .unwrap()
        .expect("served");
    let (reused_after, _, _, recomputed_after) = filter_membership_paths();
    let exact = filter_membership_ids_for_tests(&snapshot, LABEL, &flag_filter(), true)
        .await
        .unwrap()
        .expect("exact");
    assert_eq!(served, exact, "{context}");
    assert_eq!(served.len(), expected, "{context}");
    (reused_after - reused, recomputed_after - recomputed)
}

#[tokio::test]
async fn a_set_kept_after_the_claim_is_reused_after_the_first_commit() {
    let _serial = SERIAL.lock().await;
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let ns = paths("kept-after-claim");
    seed(&store, &ns).await;
    let mut writer = WriterSession::open(store.clone(), ns.clone())
        .await
        .unwrap();
    let (_, recomputed) = read(&writer, 20, "after the open").await;
    assert_eq!(recomputed, 1, "the first read builds the set");
    // The first commit of the session (no flush): same SSTs, same lineage.
    writer
        .upsert_node(LABEL, NodeId::new(), &record(true))
        .unwrap();
    writer.commit_batch().await.unwrap();
    let (reused, recomputed) = read(&writer, 21, "after the first commit").await;
    assert_eq!(
        recomputed, 0,
        "the first commit must not invalidate the kept set"
    );
    assert_eq!(reused, 1, "the kept set is reused");
}

#[tokio::test]
async fn a_set_kept_before_a_deferred_claim_is_rebuilt_once_then_reused() {
    let _serial = SERIAL.lock().await;
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let ns = paths("kept-before-claim");
    seed(&store, &ns).await;
    let mut writer = WriterSession::open_prepared(
        store.clone(),
        ns.clone(),
        SessionCaches::shared(),
        Default::default(),
        OpenBootstrap::Never,
    )
    .await
    .unwrap()
    .expect("exists");
    assert!(!writer.is_claimed());
    let (_, recomputed) = read(&writer, 20, "before the claim").await;
    assert_eq!(recomputed, 1);
    let (reused, recomputed) = read(&writer, 20, "again before the claim").await;
    assert_eq!((reused, recomputed), (1, 0));
    writer.complete_claim().await.unwrap();
    // The claim starts a new lineage (new epoch and writer): one rebuild.
    let (_, recomputed) = read(&writer, 20, "after the claim").await;
    assert_eq!(recomputed, 1);
    writer
        .upsert_node(LABEL, NodeId::new(), &record(true))
        .unwrap();
    writer.commit_batch().await.unwrap();
    let (reused, recomputed) = read(&writer, 21, "after the first commit").await;
    assert_eq!((reused, recomputed), (1, 0));
}
