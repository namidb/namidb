//! Plan item 34 companion: the route counters must move with the REAL
//! serving decision — a native text serve increments the native counter, a
//! freshness-gated decline increments the fallback counter.
#![cfg(feature = "text-index")]

use std::collections::BTreeMap;
use std::sync::Arc;

use namidb_core::id::{NamespaceId, NodeId};
use namidb_core::schema::{DataType, LabelDef, PropertyDef, Schema, SchemaBuilder};
use namidb_core::value::Value as CoreValue;
use namidb_storage::manifest::TextIndexDescriptor;
use namidb_storage::{route_telemetry, NamespacePaths, NodeWriteRecord, WriterSession};
use object_store::memory::InMemory;
use object_store::ObjectStore;

fn schema() -> Schema {
    SchemaBuilder::new()
        .label(LabelDef {
            name: "Doc".into(),
            properties: vec![PropertyDef::new("body", DataType::Utf8, true).unwrap()],
        })
        .unwrap()
        .build()
}

fn doc(body: &str) -> NodeWriteRecord {
    let mut props = BTreeMap::new();
    props.insert("body".to_string(), CoreValue::Str(body.to_string()));
    NodeWriteRecord {
        properties: props,
        schema_version: 1,
        ..Default::default()
    }
}

#[tokio::test]
async fn route_counters_track_native_serves_and_freshness_fallbacks() {
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let paths = NamespacePaths::new("tenants", NamespaceId::new("route-telemetry").unwrap());
    let mut writer = WriterSession::open(store, paths).await.unwrap();
    writer
        .register_text_index(
            TextIndexDescriptor::new("doc_ft".into(), "Doc".into(), vec!["body".into()]),
            false,
        )
        .await
        .unwrap();
    writer
        .upsert_node("Doc", NodeId::new(), &doc("alpha one"))
        .unwrap();
    writer
        .upsert_node("Doc", NodeId::new(), &doc("beta two"))
        .unwrap();
    writer.commit_batch().await.unwrap();
    writer.flush(schema()).await.unwrap();
    writer.compact_l0(&schema()).await.unwrap();

    // Clean snapshot: the index serves and the NATIVE counter moves.
    let before = route_telemetry::snapshot();
    let snapshot = writer.snapshot();
    let outcome = snapshot
        .text_search(
            "doc_ft",
            "Doc",
            &namidb_storage::text::parse_query("alpha"),
            None,
        )
        .await
        .unwrap();
    assert!(outcome.is_some(), "the clean snapshot must serve natively");
    drop(snapshot);
    let after = route_telemetry::snapshot();
    assert!(
        after.text_native > before.text_native,
        "a native serve must move the native counter"
    );

    // Dirty memtable: the fresh document is merged into the native answer
    // and both the native and the merged counters move.
    writer
        .upsert_node("Doc", NodeId::new(), &doc("gamma three"))
        .unwrap();
    writer.commit_batch().await.unwrap();
    let before = route_telemetry::snapshot();
    let snapshot = writer.snapshot();
    let outcome = snapshot
        .text_search(
            "doc_ft",
            "Doc",
            &namidb_storage::text::parse_query("alpha"),
            None,
        )
        .await
        .unwrap();
    assert!(outcome.is_some(), "the dirty snapshot merges, not scans");
    let after = route_telemetry::snapshot();
    assert!(after.text_native > before.text_native);
    assert!(
        after.text_fresh_merged > before.text_fresh_merged,
        "a merged serve must move the fresh-merged counter"
    );

    // 3.8: a prefix that the fresh document carries is expanded over it
    // too and served natively (before, it declined).
    let before = route_telemetry::snapshot();
    let outcome = snapshot
        .text_search(
            "doc_ft",
            "Doc",
            &namidb_storage::text::parse_query("gam*"),
            None,
        )
        .await
        .unwrap();
    assert!(
        outcome.is_some_and(|hits| hits.len() == 1),
        "a prefix the fresh document carries is merged, not scanned"
    );
    let after = route_telemetry::snapshot();
    assert!(after.text_native > before.text_native);
    assert!(after.text_fresh_merged > before.text_fresh_merged);
    drop(snapshot);

    // A transaction's staged writes past the fresh-document bound decline
    // (no shared analysis covers a transaction), and FALLBACK moves.
    for ordinal in 0..=namidb_storage::search_freshness::fresh_text_max_docs() {
        writer
            .upsert_node("Doc", NodeId::new(), &doc(&format!("staged {ordinal}")))
            .unwrap();
    }
    let before = route_telemetry::snapshot();
    let outcome = writer
        .overlay_snapshot()
        .text_search(
            "doc_ft",
            "Doc",
            &namidb_storage::text::parse_query("alpha"),
            None,
        )
        .await
        .unwrap();
    assert!(
        outcome.is_none(),
        "past the bound a transaction must decline"
    );
    let after = route_telemetry::snapshot();
    assert!(
        after.text_fallback > before.text_fallback,
        "a freshness decline must move the fallback counter"
    );
}
