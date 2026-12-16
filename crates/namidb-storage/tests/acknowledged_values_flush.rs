//! Node values a release before 3.8 acknowledged but the node property
//! pages cannot store (nested past 32 levels, a Map key past 1,024 bytes,
//! more than 1,000,000 elements, more than 64 MiB) no longer block every
//! flush of their namespace: the flush writes the node SST without property
//! pages (the SST body and the exact record keep every value) and marks it
//! in the manifest, the open reports the rows, and the values read back
//! identically after a flush, a reopen and a compaction. New writes of such
//! values are still refused at statement time.

use std::collections::BTreeMap;
use std::sync::Arc;

use namidb_core::id::{NamespaceId, NodeId};
use namidb_core::schema::Schema;
use namidb_core::value::Value;
use namidb_storage::ingest::OpenBootstrap;
use namidb_storage::manifest::SstKind;
use namidb_storage::{NamespacePaths, NodeWriteRecord, SessionCaches, WriterSession};
use object_store::memory::InMemory;
use object_store::ObjectStore;

fn paths(name: &str) -> NamespacePaths {
    NamespacePaths::new("tenants", NamespaceId::new(name).unwrap())
}

fn lists_around(levels: usize, leaf: Value) -> Value {
    let mut value = leaf;
    for _ in 0..levels {
        value = Value::List(vec![value]);
    }
    value
}

/// One value of each class the property pages refuse, plus a plain one.
fn classes() -> Vec<(&'static str, Value)> {
    let long_key = "k".repeat(1025);
    vec![
        ("depth 40", lists_around(40, Value::Str("x".into()))),
        // Past serde_json's default recursion limit once encoded as JSON.
        ("depth 100", lists_around(100, Value::I64(7))),
        (
            "Map key of 1,025 bytes",
            Value::Map(BTreeMap::from([(long_key, Value::I64(1))])),
        ),
        (
            "1,000,001 elements",
            Value::List((0..1_000_001).map(Value::I64).collect()),
        ),
        (
            "64 MiB and 16 bytes",
            Value::Str("v".repeat(64 * 1024 * 1024 + 16)),
        ),
        ("plain", Value::Str("plain".into())),
    ]
}

fn record(value: Value) -> NodeWriteRecord {
    NodeWriteRecord {
        properties: BTreeMap::from([("v".to_string(), value), ("k".into(), Value::I64(1))]),
        schema_version: 1,
        ..Default::default()
    }
}

async fn check_all(writer: &WriterSession, rows: &[(NodeId, &str, Value)], stage: &str) {
    let snapshot = writer.snapshot();
    for (id, class, value) in rows {
        let node = snapshot
            .lookup_node_by_id(*id)
            .await
            .unwrap_or_else(|e| panic!("{stage}: {class}: {e}"))
            .unwrap_or_else(|| panic!("{stage}: {class}: node missing"));
        assert!(
            node.properties.get("v") == Some(value),
            "{stage}: {class}: value differs"
        );
    }
    let scanned = snapshot.scan_label("Old").await.unwrap();
    assert_eq!(scanned.len(), rows.len(), "{stage}: label scan");
    for (id, class, value) in rows {
        let node = scanned
            .iter()
            .find(|node| node.id == *id)
            .unwrap_or_else(|| panic!("{stage}: {class}: missing from the scan"));
        assert!(
            node.properties.get("v") == Some(value),
            "{stage}: {class}: scanned value differs"
        );
    }
}

fn refused_node_ssts(writer: &WriterSession) -> (usize, usize) {
    let snapshot = writer.snapshot();
    let nodes: Vec<_> = snapshot
        .manifest()
        .manifest
        .ssts
        .iter()
        .filter(|sst| sst.kind == SstKind::Nodes)
        .cloned()
        .collect();
    let refused = nodes
        .iter()
        .filter(|sst| namidb_storage::manifest::node_property_pages_refused(sst).is_some())
        .count();
    (nodes.len(), refused)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn values_an_earlier_release_acknowledged_flush_and_read_back() {
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let ns = paths("acknowledged-values");
    let mut writer = WriterSession::open(store.clone(), ns.clone())
        .await
        .unwrap();
    let mut rows = Vec::new();
    for (class, value) in classes() {
        let id = NodeId::new();
        // The checked path refuses each of them now (except the plain one).
        let refused = writer
            .upsert_node_with_labels(["Old".to_string()], id, &record(value.clone()))
            .is_err();
        assert_eq!(refused, class != "plain", "{class}");
        writer
            .upsert_node_unchecked_for_tests(["Old".to_string()], id, &record(value.clone()))
            .unwrap();
        rows.push((id, class, value));
    }
    writer.commit_batch().await.unwrap();
    check_all(&writer, &rows, "memtable").await;
    drop(writer);

    // An open that defers its writer claim (as a server's does) reports
    // them before the claim.
    let prepared = WriterSession::open_prepared(
        store.clone(),
        ns.clone(),
        SessionCaches::none(),
        Default::default(),
        OpenBootstrap::Never,
    )
    .await
    .unwrap()
    .expect("the namespace exists");
    assert!(!prepared.is_claimed());
    assert_eq!(
        prepared.stored_value_report().map(|report| report.nodes),
        Some(5)
    );
    drop(prepared);

    // The open reports the replayed rows the pages cannot store.
    let mut writer = WriterSession::open(store.clone(), ns.clone())
        .await
        .unwrap();
    let report = writer
        .stored_value_report()
        .expect("the open reports the rows")
        .clone();
    assert_eq!(report.nodes, 5, "{report}");
    let text = report.to_string();
    for needle in ["depth", "Map key", "elements", "bytes"] {
        assert!(text.contains(needle), "{needle}: {text}");
    }
    check_all(&writer, &rows, "replayed").await;

    // The flush writes them (without property pages for that SST).
    writer.flush(Schema::empty()).await.unwrap();
    assert_eq!(writer.memtable_bytes(), 0);
    assert_eq!(refused_node_ssts(&writer), (1, 1));
    check_all(&writer, &rows, "flushed").await;

    // A second SST with pages, then a compaction of both.
    let later = NodeId::new();
    writer
        .upsert_node_with_labels(["Old".to_string()], later, &record(Value::I64(5)))
        .unwrap();
    writer.commit_batch().await.unwrap();
    writer.flush(Schema::empty()).await.unwrap();
    assert_eq!(refused_node_ssts(&writer), (2, 1));
    rows.push((later, "later", Value::I64(5)));
    check_all(&writer, &rows, "two SSTs").await;
    writer.compact_l0(&Schema::empty()).await.unwrap();
    assert_eq!(refused_node_ssts(&writer), (1, 1));
    check_all(&writer, &rows, "compacted").await;
    drop(writer);

    let writer = WriterSession::open(store.clone(), ns.clone())
        .await
        .unwrap();
    assert!(writer.stored_value_report().is_none());
    check_all(&writer, &rows, "reopened").await;
    drop(writer);

    // Once the rows are rewritten to storable values, the next merge writes
    // the property pages again.
    let mut writer = WriterSession::open(store.clone(), ns).await.unwrap();
    for (id, class, _) in &rows[..5] {
        writer
            .upsert_node_with_labels(
                ["Old".to_string()],
                *id,
                &record(Value::Str((*class).into())),
            )
            .unwrap();
    }
    writer.commit_batch().await.unwrap();
    writer.flush(Schema::empty()).await.unwrap();
    writer.compact_l0(&Schema::empty()).await.unwrap();
    assert_eq!(refused_node_ssts(&writer), (1, 0));
}
