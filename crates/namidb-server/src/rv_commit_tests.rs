//! Group commit answers around the pipelined committer (rv-commit review):
//! CP-1 a failed in-flight commit settled by a non-committer path keeps its
//! error, CP-2 an inline group commit republishes before it acknowledges,
//! CP-5 the inline group commit leaves a batch in flight to the committer.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;

use futures::stream::BoxStream;
use namidb_core::id::{NamespaceId, NodeId};
use namidb_core::value::Value as CoreValue;
use namidb_storage::{NamespacePaths, NodeWriteRecord, SnapshotCell, WriterSession};
use object_store::memory::InMemory;
use object_store::path::Path;
use object_store::{
    CopyOptions, GetOptions, GetResult, ListResult, MultipartUpload, ObjectMeta, ObjectStore,
    PutMultipartOptions, PutOptions, PutPayload, PutResult,
};

use crate::recovery::WriterHealth;
use crate::{GroupCommit, SharedCommitError, GROUP_ROWS_DROPPED};

/// `lose_pointer`: the next pointer create lands but answers a transport
/// error, and every manifest read fails until `fail_manifest_reads` is
/// cleared, so the commit's outcome cannot be resolved (indeterminate).
/// `hold_wal`: WAL PUTs wait until released.
#[derive(Debug)]
struct ChaosStore {
    inner: InMemory,
    lose_pointer: AtomicBool,
    fail_manifest_reads: AtomicBool,
    hold_wal: AtomicBool,
    released: tokio::sync::Notify,
}

impl ChaosStore {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            inner: InMemory::new(),
            lose_pointer: AtomicBool::new(false),
            fail_manifest_reads: AtomicBool::new(false),
            hold_wal: AtomicBool::new(false),
            released: tokio::sync::Notify::new(),
        })
    }

    fn release_wal(&self) {
        self.hold_wal.store(false, Ordering::SeqCst);
        self.released.notify_waiters();
    }

    fn reads_fail(&self, location: Option<&Path>) -> bool {
        self.fail_manifest_reads.load(Ordering::SeqCst)
            && location.is_none_or(|l| l.as_ref().contains("manifest"))
    }
}

fn injected() -> object_store::Error {
    object_store::Error::Generic {
        store: "ChaosStore",
        source: "injected transport failure".into(),
    }
}

impl std::fmt::Display for ChaosStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "ChaosStore")
    }
}

#[async_trait::async_trait]
impl ObjectStore for ChaosStore {
    async fn put_opts(
        &self,
        location: &Path,
        payload: PutPayload,
        opts: PutOptions,
    ) -> object_store::Result<PutResult> {
        if location.as_ref().contains("/wal/") {
            loop {
                let released = self.released.notified();
                if !self.hold_wal.load(Ordering::SeqCst) {
                    break;
                }
                released.await;
            }
        }
        if location.as_ref().contains("pointer/") && self.lose_pointer.swap(false, Ordering::SeqCst)
        {
            self.inner.put_opts(location, payload, opts).await?;
            self.fail_manifest_reads.store(true, Ordering::SeqCst);
            return Err(injected());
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
        if self.reads_fail(Some(location)) {
            return Err(injected());
        }
        self.inner.get_opts(location, options).await
    }

    fn delete_stream(
        &self,
        locations: BoxStream<'static, object_store::Result<Path>>,
    ) -> BoxStream<'static, object_store::Result<Path>> {
        self.inner.delete_stream(locations)
    }

    fn list(&self, prefix: Option<&Path>) -> BoxStream<'static, object_store::Result<ObjectMeta>> {
        if self.reads_fail(prefix) {
            return Box::pin(futures::stream::once(async { Err(injected()) }));
        }
        self.inner.list(prefix)
    }

    async fn list_with_delimiter(&self, prefix: Option<&Path>) -> object_store::Result<ListResult> {
        if self.reads_fail(prefix) {
            return Err(injected());
        }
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

fn item(key: &str) -> NodeWriteRecord {
    NodeWriteRecord {
        properties: std::collections::BTreeMap::from([(
            "id".to_string(),
            CoreValue::Str(key.to_string()),
        )]),
        schema_version: 1,
        ..Default::default()
    }
}

fn paths(name: &str) -> NamespacePaths {
    NamespacePaths::new("tenants", NamespaceId::new(name).unwrap())
}

async fn answer(
    ack: tokio::sync::oneshot::Receiver<Result<(), SharedCommitError>>,
) -> Result<(), String> {
    tokio::time::timeout(Duration::from_secs(5), ack)
        .await
        .expect("the waiter is answered")
        .expect("the waiter is answered, not dropped")
        .map_err(|shared| shared.0.to_string())
}

/// CP-1: a pipelined commit whose pointer create landed but whose outcome
/// could not be resolved is settled by a reopen or by a DDL (not by the
/// committer). Its waiter must get the indeterminate error, never "rolled
/// back, safe to retry": the row IS durable. A row staged after the seal is
/// definitely gone and keeps the rolled-back answer.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_failed_in_flight_commit_settled_elsewhere_keeps_its_error() {
    for via_ddl in [false, true] {
        let chaos = ChaosStore::new();
        let ns = paths(&format!("rv-cp1-{via_ddl}"));
        let store = chaos.clone() as Arc<dyn ObjectStore>;
        let mut writer = WriterSession::open(store.clone(), ns.clone())
            .await
            .unwrap();
        let group = GroupCommit::new(Duration::from_millis(1));

        let a = NodeId::new();
        writer.upsert_node("Item", a, &item("a")).unwrap();
        let ack_a = group.register(&writer);
        chaos.lose_pointer.store(true, Ordering::SeqCst);
        let wait = writer.seal_commit().await.unwrap().expect("sealed");
        let b = NodeId::new();
        writer.upsert_node("Item", b, &item("b")).unwrap();
        let ack_b = group.register(&writer);
        tokio::time::timeout(Duration::from_secs(10), wait.io_done())
            .await
            .unwrap();
        chaos.fail_manifest_reads.store(false, Ordering::SeqCst);

        // A path other than the committer installs the failure.
        if via_ddl {
            assert!(writer.create_property_index("Other", "p").await.is_err());
            writer.reopen().await.unwrap();
        } else {
            writer.reopen().await.unwrap();
        }
        group.settle(&writer);

        let answered_a = answer(ack_a).await;
        let error = answered_a.expect_err("the commit failed");
        assert!(
            !error.contains(GROUP_ROWS_DROPPED),
            "via_ddl={via_ddl}: an indeterminate commit was reported rolled back: {error}"
        );
        assert!(
            error.contains("indeterminate"),
            "via_ddl={via_ddl}: {error}"
        );
        let answered_b = answer(ack_b).await.expect_err("dropped");
        assert!(
            answered_b.contains(GROUP_ROWS_DROPPED),
            "via_ddl={via_ddl}: a row staged after the seal is rolled back: {answered_b}"
        );

        let reader = WriterSession::open(store.clone(), ns.clone())
            .await
            .unwrap();
        assert!(
            reader
                .snapshot()
                .lookup_node("Item", a)
                .await
                .unwrap()
                .is_some(),
            "via_ddl={via_ddl}: the row is durable"
        );
        assert!(reader
            .snapshot()
            .lookup_node("Item", b)
            .await
            .unwrap()
            .is_none());
    }
}

/// CP-2: a DDL (or a maintenance install) settles the in-flight batch and
/// then changes nothing, so it does not republish. The next inline group
/// commit must republish before it acknowledges the batch's waiter.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_inline_group_commit_republishes_before_it_acks() {
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let ns = paths("rv-cp2");
    let mut writer = WriterSession::open(store, ns).await.unwrap();
    let snapshot = SnapshotCell::new(writer.owned_snapshot());
    let health = WriterHealth::new();
    let group = GroupCommit::new(Duration::from_millis(1));

    let a = NodeId::new();
    writer.upsert_node("Item", a, &item("a")).unwrap();
    let ack = group.register(&writer);
    let wait = writer.seal_commit().await.unwrap().expect("sealed");
    wait.io_done().await;
    // What every manifest-mutating WriterSession method does first.
    writer.settle_in_flight().await.unwrap().expect("installed");
    // The published snapshot does not show the row yet; with nothing left
    // staged or in flight, only the republish at the top of
    // `commit_group_locked` can make it visible before the ack.
    assert!(snapshot
        .load()
        .borrow()
        .lookup_node("Item", a)
        .await
        .unwrap()
        .is_none());
    assert_eq!(writer.pending_len(), 0);

    crate::commit_group_locked(&group, &mut writer, &snapshot, &health, "rv-cp2")
        .await
        .unwrap();
    answer(ack).await.expect("acknowledged");
    let pinned = snapshot.load();
    assert!(
        pinned
            .borrow()
            .lookup_node("Item", a)
            .await
            .unwrap()
            .is_some(),
        "an acknowledged write is visible to the next read (RFC-021)"
    );
}

/// CP-5: with a batch in flight, the inline group commit returns at once
/// instead of waiting for the committer's I/O under the writer lock.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_inline_group_commit_leaves_a_batch_in_flight_to_the_committer() {
    let chaos = ChaosStore::new();
    let store = chaos.clone() as Arc<dyn ObjectStore>;
    let mut writer = WriterSession::open(store, paths("rv-cp5")).await.unwrap();
    let snapshot = SnapshotCell::new(writer.owned_snapshot());
    let health = WriterHealth::new();
    let group = GroupCommit::new(Duration::from_millis(1));

    writer
        .upsert_node("Item", NodeId::new(), &item("a"))
        .unwrap();
    let _ack_a = group.register(&writer);
    chaos.hold_wal.store(true, Ordering::SeqCst);
    let wait = writer.seal_commit().await.unwrap().expect("sealed");
    writer
        .upsert_node("Item", NodeId::new(), &item("b"))
        .unwrap();
    let _ack_b = group.register(&writer);
    tokio::time::sleep(Duration::from_millis(20)).await;

    let inline = tokio::time::timeout(
        Duration::from_millis(500),
        crate::statement::commit_group_if_due(&group, &mut writer, &snapshot, &health, "rv-cp5"),
    )
    .await;
    chaos.release_wal();
    assert!(
        inline.is_ok(),
        "the inline group commit waited for the in-flight I/O under the writer lock"
    );
    wait.io_done().await;
    assert!(writer.settle_in_flight().await.unwrap().is_some());
}
