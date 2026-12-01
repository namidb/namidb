//! 3.6 cf-writes: the staging-during-commit caps (CP-6) never fail a
//! statement midway for its own size (WP-1), a rolled-back statement's bytes
//! leave the counters (WP-2), and the process-wide cap refuses only a writer
//! over its fair share (WP-2).
//!
//! One sequential test: the caps and counters are process-wide.

use std::collections::BTreeMap;
use std::sync::Arc;

use namidb_core::id::{NamespaceId, NodeId};
use namidb_core::value::Value as CoreValue;
use namidb_storage::{Error, NamespacePaths, NodeWriteRecord, WriterSession};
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

async fn open(store: &Arc<dyn ObjectStore>, name: &str) -> (WriterSession, NamespacePaths) {
    let paths = NamespacePaths::new("tenants", NamespaceId::new(name).unwrap());
    let writer = WriterSession::open(Arc::clone(store), paths.clone())
        .await
        .unwrap();
    (writer, paths)
}

/// Stage `n` rows and seal them: a batch is in flight and stays so until
/// `settle_in_flight`.
async fn in_flight(writer: &mut WriterSession, from: usize, n: usize) {
    for i in from..from + n {
        writer
            .upsert_node("Doc", NodeId::new(), &record(i))
            .unwrap();
    }
    assert!(writer.seal_commit().await.unwrap().is_some());
}

async fn durable_rows(store: &Arc<dyn ObjectStore>, paths: NamespacePaths) -> usize {
    namidb_storage::prune_shared_caches(&paths);
    let reopened = WriterSession::open(Arc::clone(store), paths).await.unwrap();
    reopened.snapshot().scan_label("Doc").await.unwrap().len()
}

#[tokio::test]
async fn staging_caps_bound_the_backlog_not_the_statement() {
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    namidb_storage::set_staging_during_commit_cap_for_tests(Some(4 * 1024));

    // ── WP-1: a statement admitted behind an in-flight commit runs to its
    // end although it alone stages far past the cap.
    let (mut a, a_paths) = open(&store, "cf-writes-a").await;
    in_flight(&mut a, 0, 10).await;
    let _mark = a.begin_staged_request();
    for i in 0..200 {
        a.upsert_node("Doc", NodeId::new(), &record(1_000 + i))
            .unwrap_or_else(|e| panic!("row {i} of the statement refused: {e}"));
    }
    a.commit_staged_request();
    let behind = namidb_storage::staged_during_commit_bytes();
    assert!(behind > 4 * 1024, "its bytes are counted: {behind}");

    // The next statement starts behind that backlog: refused at its first
    // row, nothing of it staged.
    let mark = a.begin_staged_request();
    let refused = a
        .upsert_node("Doc", NodeId::new(), &record(9_000))
        .unwrap_err();
    assert!(
        matches!(
            refused,
            Error::StagingBacklog {
                cap_bytes: 4096,
                ..
            }
        ),
        "{refused}"
    );
    a.rollback_staged_request(mark);
    assert_eq!(namidb_storage::staged_during_commit_bytes(), behind);

    // ── WP-2: a rolled-back statement's bytes leave the counters.
    a.settle_in_flight().await.unwrap();
    assert_eq!(namidb_storage::staged_during_commit_bytes(), 0);
    a.commit_batch().await.unwrap();
    in_flight(&mut a, 2_000, 5).await;
    let mark = a.begin_staged_request();
    for i in 0..50 {
        a.upsert_node("Doc", NodeId::new(), &record(3_000 + i))
            .unwrap();
    }
    assert!(namidb_storage::staged_during_commit_bytes() > 4 * 1024);
    a.rollback_staged_request(mark);
    assert_eq!(
        namidb_storage::staged_during_commit_bytes(),
        0,
        "the rolled-back rows are no longer staged"
    );
    // So the next small statement of the namespace is not refused for them
    // (it was: 503 write_backlog until the committer installed).
    let _mark = a.begin_staged_request();
    a.upsert_node("Doc", NodeId::new(), &record(4_000)).unwrap();
    a.commit_staged_request();
    // Outside a request the cap counts every row (3.6.0 rule).
    let mut outside = 0usize;
    let refused = loop {
        match a.upsert_node("Doc", NodeId::new(), &record(5_000 + outside)) {
            Ok(_) => outside += 1,
            Err(error) => break error,
        }
        assert!(outside < 1_000, "the cap never refused");
    };
    assert!(matches!(refused, Error::StagingBacklog { .. }), "{refused}");
    a.settle_in_flight().await.unwrap();
    a.commit_batch().await.unwrap();

    // ── WP-2 (process-wide): a writer over the total cap but under its
    // share is admitted; the one over its share is refused.
    namidb_storage::set_staging_during_commit_cap_for_tests(Some(0));
    namidb_storage::set_staging_during_commit_total_cap_for_tests(Some(8 * 1024));
    in_flight(&mut a, 6_000, 5).await;
    let _mark = a.begin_staged_request();
    for i in 0..100 {
        a.upsert_node("Doc", NodeId::new(), &record(7_000 + i))
            .unwrap();
    }
    a.commit_staged_request();
    assert!(namidb_storage::staged_during_commit_bytes() > 8 * 1024);
    let (mut e, e_paths) = open(&store, "cf-writes-e").await;
    in_flight(&mut e, 0, 3).await;
    // Outside a request, so only the fair share admits it.
    e.upsert_node("Doc", NodeId::new(), &record(100))
        .expect("a writer that staged nothing is not refused for another's backlog");
    let refused = a
        .upsert_node("Doc", NodeId::new(), &record(8_000))
        .unwrap_err();
    assert!(
        matches!(
            refused,
            Error::StagingBacklog {
                cap_bytes: 8192,
                ..
            }
        ),
        "{refused}"
    );
    e.settle_in_flight().await.unwrap();
    e.commit_batch().await.unwrap();
    a.settle_in_flight().await.unwrap();
    a.commit_batch().await.unwrap();
    assert_eq!(namidb_storage::staged_during_commit_bytes(), 0);
    namidb_storage::set_staging_during_commit_cap_for_tests(None);
    namidb_storage::set_staging_during_commit_total_cap_for_tests(None);

    // Exactly the accepted rows are durable.
    drop(a);
    drop(e);
    assert_eq!(
        durable_rows(&store, a_paths).await,
        10 + 200 + 5 + 1 + outside + 5 + 100
    );
    assert_eq!(durable_rows(&store, e_paths).await, 3 + 1);
}
