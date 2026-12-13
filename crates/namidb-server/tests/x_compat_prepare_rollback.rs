//! xCompat-1: after a 3.8 server ran with `NAMIDB_COMMIT_ACK=body`, the
//! `--prepare-rollback` step relaxes every namespace of a multi-tenant store
//! stamped storage format 5 (also those no request opened), leaves the others
//! untouched, and leaves every namespace readable by a format-4 reader (3.7)
//! with all its rows. Its own process: the commit-ack mode is process-wide.

use std::collections::BTreeMap;
use std::sync::Arc;

use namidb_core::id::{NamespaceId, NodeId};
use namidb_core::value::Value;
use namidb_server::prepare_rollback::{self, Action};
use namidb_storage::commit_ack::{self, CommitAck};
use namidb_storage::format::StorageFormat;
use namidb_storage::manifest::ManifestStore;
use namidb_storage::{NamespacePaths, NodeWriteRecord, WriterSession};
use object_store::memory::InMemory;
use object_store::ObjectStore;

fn paths(ns: &str) -> NamespacePaths {
    NamespacePaths::new("", NamespaceId::new(ns).unwrap())
}

async fn write_rows(store: &Arc<dyn ObjectStore>, ns: &str, rows: i64) {
    let mut writer = WriterSession::open(store.clone(), paths(ns)).await.unwrap();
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

async fn stamp(store: &Arc<dyn ObjectStore>, ns: &str) -> Option<StorageFormat> {
    ManifestStore::new(store.clone(), paths(ns))
        .load_current()
        .await
        .unwrap()
        .manifest
        .storage_format
        .clone()
}

fn is_555(stamp: &Option<StorageFormat>) -> bool {
    stamp
        .as_ref()
        .is_some_and(|s| (s.version, s.min_reader_version, s.min_writer_version) == (5, 5, 5))
}

#[tokio::test]
async fn every_body_mode_namespace_is_relaxed_and_the_others_are_left_alone() {
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    commit_ack::set_commit_ack_for_tests(Some(CommitAck::Pointer));
    write_rows(&store, "c", 3).await;
    commit_ack::set_commit_ack_for_tests(Some(CommitAck::Body));
    write_rows(&store, "a", 5).await;
    write_rows(&store, "b", 7).await;
    assert!(is_555(&stamp(&store, "a").await));
    assert!(is_555(&stamp(&store, "b").await));
    assert!(!is_555(&stamp(&store, "c").await));
    // In body mode the step refuses (its own claim would stamp 5 again).
    assert!(prepare_rollback::refusal().is_some());

    // What the documented single-tenant step did on a multi-tenant store:
    // a pointer-mode open of the default namespace only. a and b stay at 5.
    commit_ack::set_commit_ack_for_tests(Some(CommitAck::Pointer));
    assert_eq!(prepare_rollback::refusal(), None);
    drop(
        WriterSession::open(store.clone(), paths("default"))
            .await
            .unwrap(),
    );
    assert!(is_555(&stamp(&store, "a").await));
    assert!(is_555(&stamp(&store, "b").await));

    let outcomes = prepare_rollback::prepare_store(store.clone())
        .await
        .unwrap();
    for outcome in &outcomes {
        eprintln!("{}", outcome.line());
    }
    let action = |ns: &str| {
        outcomes
            .iter()
            .find(|o| o.namespace == ns)
            .unwrap_or_else(|| panic!("{ns} missing from {outcomes:?}"))
            .action
    };
    assert_eq!(outcomes.len(), 4, "{outcomes:?}");
    assert_eq!(action("a"), Action::Relaxed);
    assert_eq!(action("b"), Action::Relaxed);
    assert_eq!(action("c"), Action::Unchanged);
    assert_eq!(action("default"), Action::Unchanged);
    for (ns, rows) in [("a", 5usize), ("b", 7), ("c", 3)] {
        let current = ManifestStore::new(store.clone(), paths(ns))
            .load_current()
            .await
            .unwrap();
        namidb_storage::format::ensure_readable_by(&current.manifest, 4)
            .unwrap_or_else(|e| panic!("{ns}: {e}"));
        let writer = WriterSession::open(store.clone(), paths(ns)).await.unwrap();
        let found = writer.snapshot().scan_label("T").await.unwrap().len();
        assert_eq!(found, rows, "{ns}");
    }
    // A second run finds nothing left to do.
    let again = prepare_rollback::prepare_store(store.clone())
        .await
        .unwrap();
    assert!(
        again.iter().all(|o| o.action == Action::Unchanged),
        "{again:?}"
    );
    commit_ack::set_commit_ack_for_tests(None);
}
