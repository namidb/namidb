//! 3.6 c-write (CP-6): what a writer stages behind a sealed commit whose
//! durable I/O is still in flight is bounded in bytes; past the bound a
//! statement fails with the retryable `StagingBacklog` error, nothing of it
//! is staged, and staging resumes once the in-flight batch settles.

use std::collections::BTreeMap;
use std::sync::Arc;

use namidb_core::id::{NamespaceId, NodeId};
use namidb_core::value::Value as CoreValue;
use namidb_storage::{NamespacePaths, NodeWriteRecord, WriterSession};
use object_store::memory::InMemory;
use object_store::ObjectStore;

fn record(i: usize) -> NodeWriteRecord {
    NodeWriteRecord {
        properties: BTreeMap::from([
            ("k".into(), CoreValue::Str(format!("row-{i}"))),
            ("pad".into(), CoreValue::Str("x".repeat(200))),
        ]),
        schema_version: 1,
        ..Default::default()
    }
}

#[tokio::test]
async fn staging_behind_an_in_flight_commit_is_bounded_and_retryable() {
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let paths = NamespacePaths::new("tenants", NamespaceId::new("c-write-backlog").unwrap());
    let mut writer = WriterSession::open(Arc::clone(&store), paths.clone())
        .await
        .unwrap();
    namidb_storage::set_staging_during_commit_cap_for_tests(Some(4 * 1024));

    // No batch in flight: staging is not bounded by the cap.
    for i in 0..40 {
        writer
            .upsert_node("Doc", NodeId::new(), &record(i))
            .unwrap();
    }
    let sealed = writer.seal_commit().await.unwrap();
    assert!(sealed.is_some(), "a batch is in flight");

    // Behind it: accepted up to the cap, then refused.
    let before = namidb_storage::staging_backlog_refusals();
    let mut staged = 0usize;
    let refused = loop {
        match writer.upsert_node("Doc", NodeId::new(), &record(100 + staged)) {
            Ok(_) => staged += 1,
            Err(error) => break error,
        }
        assert!(staged < 1000, "the cap never refused");
    };
    assert!(
        matches!(
            refused,
            namidb_storage::Error::StagingBacklog {
                cap_bytes: 4096,
                ..
            }
        ),
        "{refused}"
    );
    assert!(staged > 0 && staged < 40, "{staged} rows fit 4 KiB");
    assert_eq!(namidb_storage::staging_backlog_refusals(), before + 1);
    let behind = namidb_storage::staged_during_commit_bytes();
    assert!(behind > 0 && behind <= 4096, "accounted: {behind}");

    // Settled: nothing is behind a commit in flight, staging is accepted
    // again.
    writer.settle_in_flight().await.unwrap();
    assert_eq!(namidb_storage::staged_during_commit_bytes(), 0);
    writer
        .upsert_node("Doc", NodeId::new(), &record(9_999))
        .unwrap();
    writer.commit_batch().await.unwrap();
    namidb_storage::set_staging_during_commit_cap_for_tests(Some(0));
    writer
        .upsert_node("Doc", NodeId::new(), &record(19_999))
        .unwrap();
    assert!(writer.seal_commit().await.unwrap().is_some());
    for i in 0..200 {
        // `0` = unbounded (3.6.0-rc1).
        writer
            .upsert_node("Doc", NodeId::new(), &record(20_000 + i))
            .unwrap();
    }
    writer.commit_batch().await.unwrap();
    namidb_storage::set_staging_during_commit_cap_for_tests(None);

    // Exactly the accepted rows are durable: the refused one never was.
    drop(writer);
    namidb_storage::prune_shared_caches(&paths);
    let reopened = WriterSession::open(store, paths).await.unwrap();
    let rows = reopened.snapshot().scan_label("Doc").await.unwrap();
    assert_eq!(rows.len(), 40 + staged + 1 + 1 + 200);
    let refused_key = CoreValue::Str(format!("row-{}", 100 + staged));
    assert!(rows
        .iter()
        .all(|row| row.properties.get("k") != Some(&refused_key)));
}
