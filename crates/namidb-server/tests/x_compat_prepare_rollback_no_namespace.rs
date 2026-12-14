//! xCompat-1 (second pass): `--prepare-rollback` is the operator's check
//! before starting 3.7, so a step that found no namespace at all (a wrong
//! store URI, a mistyped `ns=`, an empty store) must not pass it. It exits
//! with its own code (3) instead of 0; a store whose every namespace exists
//! and is readable by 3.7 still exits 0. Its own process: the commit-ack mode
//! is process-wide.

use std::collections::BTreeMap;
use std::sync::Arc;

use namidb_core::id::{NamespaceId, NodeId};
use namidb_core::value::Value;
use namidb_server::prepare_rollback::{self, EXIT_NO_NAMESPACE};
use namidb_storage::commit_ack::{self, CommitAck};
use namidb_storage::{NamespacePaths, NodeWriteRecord, WriterSession};
use object_store::ObjectStore;

async fn write_rows(store: &Arc<dyn ObjectStore>, ns: &str, rows: i64) {
    let paths = NamespacePaths::new("", NamespaceId::new(ns).unwrap());
    let mut writer = WriterSession::open(store.clone(), paths).await.unwrap();
    for i in 0..rows {
        writer
            .upsert_node(
                "T",
                NodeId::new(),
                &NodeWriteRecord {
                    properties: BTreeMap::from([("i".to_string(), Value::I64(i))]),
                    schema_version: 1,
                    ..Default::default()
                },
            )
            .unwrap();
        writer.commit_batch().await.unwrap();
    }
}

#[tokio::test]
async fn no_namespace_found_is_not_a_passed_check() {
    commit_ack::set_commit_ack_for_tests(Some(CommitAck::Pointer));
    assert_eq!(prepare_rollback::refusal(), None);
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().display().to_string();

    // A store directory that does not exist (a wrong URI).
    let missing = format!("file://{root}/nosuchstore");
    assert_eq!(
        prepare_rollback::run_cli(&missing, true).await.unwrap(),
        EXIT_NO_NAMESPACE,
        "multi-tenant, no such store"
    );
    assert_eq!(
        prepare_rollback::run_cli(&format!("{missing}?ns=prod"), false)
            .await
            .unwrap(),
        EXIT_NO_NAMESPACE,
        "single-tenant, no such store"
    );

    // An empty store.
    let empty = format!("file://{root}/empty");
    std::fs::create_dir_all(dir.path().join("empty")).unwrap();
    assert_eq!(
        prepare_rollback::run_cli(&empty, true).await.unwrap(),
        EXIT_NO_NAMESPACE,
        "multi-tenant, empty store"
    );

    // A store with one namespace, and a top-level prefix that holds no
    // manifest (not a namespace).
    let full = format!("file://{root}/full");
    let (store, _) = namidb_storage::parse_uri(&format!("{full}?ns=prod")).unwrap();
    write_rows(&store, "prod", 3).await;
    std::fs::create_dir_all(dir.path().join("full/stray")).unwrap();
    std::fs::write(dir.path().join("full/stray/note.txt"), b"not a namespace").unwrap();

    // A mistyped ns= names a namespace without a manifest pointer.
    assert_eq!(
        prepare_rollback::run_cli(&format!("{full}?ns=prdo"), false)
            .await
            .unwrap(),
        EXIT_NO_NAMESPACE,
        "single-tenant, mistyped ns"
    );
    // The right one, and the whole store: every namespace found is
    // readable by 3.7, so the check passes.
    assert_eq!(
        prepare_rollback::run_cli(&format!("{full}?ns=prod"), false)
            .await
            .unwrap(),
        0,
        "single-tenant, existing ns"
    );
    assert_eq!(
        prepare_rollback::run_cli(&full, true).await.unwrap(),
        0,
        "multi-tenant, one namespace and a stray prefix"
    );
    commit_ack::set_commit_ack_for_tests(None);
}
