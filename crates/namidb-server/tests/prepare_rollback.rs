//! xCompat-1: after a 3.8 server ran with `NAMIDB_COMMIT_ACK=body`, the
//! `--prepare-rollback` step relaxes every namespace of a multi-tenant store
//! stamped storage format 5 (also those no request opened), leaves the others
//! untouched, and leaves every namespace readable by a format-4 reader (3.7)
//! with all its rows. Its own process: the commit-ack mode is process-wide.
//!
//! It includes a namespace a body-mode writer claimed and died in before the
//! claim's pointer landed (what a body-mode multi-tenant server leaves when
//! it stops while opening a namespace): its pointer still names a 2/2/2
//! manifest, above which sits a 5/5/5 body that 3.7's stall repair reads and
//! refuses. The step must relax that one too.

use std::collections::BTreeMap;
use std::fmt;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;

use futures::stream::BoxStream;

use namidb_core::id::{NamespaceId, NodeId};
use namidb_core::value::Value;
use namidb_server::prepare_rollback::{self, Action};
use namidb_storage::commit_ack::{self, CommitAck};
use namidb_storage::format::StorageFormat;
use namidb_storage::manifest::ManifestStore;
use namidb_storage::{NamespacePaths, NodeWriteRecord, WriterSession};
use object_store::memory::InMemory;
use object_store::path::Path;
use object_store::{
    CopyOptions, GetOptions, GetResult, ListResult, MultipartUpload, ObjectMeta, ObjectStore,
    ObjectStoreExt, PutMultipartOptions, PutOptions, PutPayload, PutResult,
};

/// Holds every manifest pointer create while `hold` is set (the writer
/// "dies" before its pointer lands); everything else goes to `inner`.
#[derive(Debug)]
struct HoldPointers {
    inner: Arc<dyn ObjectStore>,
    hold: AtomicBool,
}

impl fmt::Display for HoldPointers {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "HoldPointers")
    }
}

#[async_trait::async_trait]
impl ObjectStore for HoldPointers {
    async fn put_opts(
        &self,
        location: &Path,
        payload: PutPayload,
        opts: PutOptions,
    ) -> object_store::Result<PutResult> {
        if self.hold.load(Ordering::SeqCst) && location.as_ref().contains("manifest/pointer/p") {
            std::future::pending::<()>().await;
        }
        self.inner.put_opts(location, payload, opts).await
    }
    async fn put_multipart_opts(
        &self,
        location: &Path,
        opts: PutMultipartOptions,
    ) -> object_store::Result<Box<dyn MultipartUpload>> {
        self.inner.put_multipart_opts(location, opts).await
    }
    async fn get_opts(
        &self,
        location: &Path,
        options: GetOptions,
    ) -> object_store::Result<GetResult> {
        self.inner.get_opts(location, options).await
    }
    fn delete_stream(
        &self,
        locations: BoxStream<'static, object_store::Result<Path>>,
    ) -> BoxStream<'static, object_store::Result<Path>> {
        self.inner.delete_stream(locations)
    }
    fn list(&self, prefix: Option<&Path>) -> BoxStream<'static, object_store::Result<ObjectMeta>> {
        self.inner.list(prefix)
    }
    async fn list_with_delimiter(&self, prefix: Option<&Path>) -> object_store::Result<ListResult> {
        self.inner.list_with_delimiter(prefix).await
    }
    async fn copy_opts(
        &self,
        from: &Path,
        to: &Path,
        options: CopyOptions,
    ) -> object_store::Result<()> {
        self.inner.copy_opts(from, to, options).await
    }
}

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

/// Versions of the manifest bodies of `ns` above its current pointer.
async fn bodies_above_pointer(store: &Arc<dyn ObjectStore>, ns: &str) -> Vec<u64> {
    let current = ManifestStore::new(store.clone(), paths(ns))
        .load_current()
        .await
        .unwrap()
        .manifest
        .version;
    let listing = store
        .list_with_delimiter(Some(&paths(ns).manifest_dir()))
        .await
        .unwrap();
    let mut above: Vec<u64> = listing
        .objects
        .iter()
        .filter_map(|meta| {
            let name = meta.location.filename()?;
            u64::from_str_radix(name.strip_prefix('v')?.strip_suffix(".json")?, 16).ok()
        })
        .filter(|version| *version > current)
        .collect();
    above.sort_unstable();
    above
}

/// What a 3.7 claim checks: the current manifest and every body above the
/// current pointer (its stall repair reads them) open at format 4.
async fn readable_by_37(store: &Arc<dyn ObjectStore>, ns: &str) -> Result<(), String> {
    let manifests = ManifestStore::new(store.clone(), paths(ns));
    let current = manifests.load_current().await.unwrap();
    namidb_storage::format::ensure_readable_by(&current.manifest, 4)
        .map_err(|e| format!("{ns} current: {e}"))?;
    for version in bodies_above_pointer(store, ns).await {
        let body = store
            .get(&paths(ns).manifest_version(version))
            .await
            .unwrap()
            .bytes()
            .await
            .unwrap();
        let manifest: namidb_storage::manifest::Manifest = serde_json::from_slice(&body).unwrap();
        namidb_storage::format::ensure_readable_by(&manifest, 4)
            .map_err(|e| format!("{ns} body v{version} above the pointer: {e}"))?;
    }
    Ok(())
}

/// A body-mode writer claims `ns` and dies before the claim's pointer
/// lands: the claim's 5/5/5 body sits above the pointer.
async fn body_mode_claim_dies_before_its_pointer(inner: &Arc<dyn ObjectStore>, ns: &str) {
    let held = Arc::new(HoldPointers {
        inner: inner.clone(),
        hold: AtomicBool::new(true),
    });
    let store: Arc<dyn ObjectStore> = held.clone();
    let ns_owned = ns.to_string();
    let claim = tokio::spawn(async move {
        let writer = WriterSession::open(store, paths(&ns_owned)).await;
        // If the open returns with its pointer owed, keep the session alive
        // (its pointer create is held) until the task is aborted.
        let _writer = writer;
        std::future::pending::<()>().await;
    });
    for _ in 0..500 {
        if !bodies_above_pointer(inner, ns).await.is_empty() {
            break;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    claim.abort();
    let _ = claim.await;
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
    // d: written in pointer mode, then a body-mode claim that died before
    // its pointer landed.
    commit_ack::set_commit_ack_for_tests(Some(CommitAck::Pointer));
    write_rows(&store, "d", 4).await;
    commit_ack::set_commit_ack_for_tests(Some(CommitAck::Body));
    body_mode_claim_dies_before_its_pointer(&store, "d").await;
    assert!(is_555(&stamp(&store, "a").await));
    assert!(is_555(&stamp(&store, "b").await));
    assert!(!is_555(&stamp(&store, "c").await));
    assert!(!is_555(&stamp(&store, "d").await));
    let above = bodies_above_pointer(&store, "d").await;
    assert!(!above.is_empty(), "d: no body above the pointer");
    assert!(
        readable_by_37(&store, "d").await.is_err(),
        "d: 3.7 would open it"
    );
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
    assert_eq!(outcomes.len(), 5, "{outcomes:?}");
    assert_eq!(action("a"), Action::Relaxed);
    assert_eq!(action("b"), Action::Relaxed);
    assert_eq!(action("c"), Action::Unchanged);
    assert_eq!(action("d"), Action::Relaxed);
    assert_eq!(action("default"), Action::Unchanged);
    for (ns, rows) in [("a", 5usize), ("b", 7), ("c", 3), ("d", 4)] {
        readable_by_37(&store, ns)
            .await
            .unwrap_or_else(|e| panic!("{e}"));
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
