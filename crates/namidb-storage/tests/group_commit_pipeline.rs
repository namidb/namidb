//! The group-commit pipeline (3.6): a sealed batch becomes durable with the
//! writer free, rows staged meanwhile ride the next single WAL PUT, a failed
//! in-flight commit drops every staged row, and readers never see a row
//! before it is durable.

use std::collections::BTreeMap;
use std::fmt;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;

use futures::stream::BoxStream;
use namidb_core::id::{NamespaceId, NodeId};
use namidb_core::value::Value as CoreValue;
use namidb_storage::{CommitOutcome, NamespacePaths, NodeWriteRecord, StagedValue, WriterSession};
use object_store::memory::InMemory;
use object_store::path::Path;
use object_store::{
    CopyOptions, GetOptions, GetResult, ListResult, MultipartUpload, ObjectMeta, ObjectStore,
    PutMultipartOptions, PutOptions, PutPayload, PutResult,
};

/// Can hold or fail WAL PUTs, and counts them.
#[derive(Debug)]
struct GateStore {
    inner: Arc<dyn ObjectStore>,
    wal_puts: AtomicUsize,
    hold_wal: AtomicBool,
    fail_wal: AtomicBool,
    released: tokio::sync::Notify,
}

impl GateStore {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            inner: Arc::new(InMemory::new()),
            wal_puts: AtomicUsize::new(0),
            hold_wal: AtomicBool::new(false),
            fail_wal: AtomicBool::new(false),
            released: tokio::sync::Notify::new(),
        })
    }

    fn release(&self) {
        self.hold_wal.store(false, Ordering::SeqCst);
        self.released.notify_waiters();
    }
}

impl fmt::Display for GateStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "GateStore")
    }
}

#[async_trait::async_trait]
impl ObjectStore for GateStore {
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
            if self.fail_wal.load(Ordering::SeqCst) {
                return Err(object_store::Error::Generic {
                    store: "gate",
                    source: "injected WAL PUT failure".into(),
                });
            }
            self.wal_puts.fetch_add(1, Ordering::SeqCst);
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

fn doc(key: &str) -> NodeWriteRecord {
    NodeWriteRecord {
        properties: BTreeMap::from([("key".to_string(), CoreValue::Str(key.to_string()))]),
        schema_version: 1,
        ..Default::default()
    }
}

fn paths(name: &str) -> NamespacePaths {
    NamespacePaths::new("tenants", NamespaceId::new(name).unwrap())
}

async fn committed(store: &Arc<GateStore>, ns: &NamespacePaths, id: NodeId) -> bool {
    let reader = WriterSession::open(store.clone() as Arc<dyn ObjectStore>, ns.clone())
        .await
        .unwrap();
    let found = reader.snapshot().lookup_node("Doc", id).await.unwrap();
    found.is_some()
}

fn staged(writer: &WriterSession, id: NodeId) -> bool {
    matches!(writer.staged_node(id).unwrap(), StagedValue::Upsert(_))
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn rows_staged_during_the_io_ride_the_next_single_wal_put() {
    let gate = GateStore::new();
    let ns = paths("pipeline-next-put");
    let mut writer = WriterSession::open(gate.clone() as Arc<dyn ObjectStore>, ns.clone())
        .await
        .unwrap();
    let a = NodeId::new();
    writer.upsert_node("Doc", a, &doc("a")).unwrap();
    let a_lsn = writer.staged_last_lsn().unwrap();

    gate.hold_wal.store(true, Ordering::SeqCst);
    let wait = writer
        .seal_commit()
        .await
        .unwrap()
        .expect("a batch to seal");
    assert_eq!(wait.last_lsn(), a_lsn);
    assert_eq!(writer.in_flight_last_lsn(), Some(a_lsn));

    // The writer is free while A's PUT hangs: B stages and sees A (RYOW).
    let b = NodeId::new();
    let c = NodeId::new();
    writer.upsert_node("Doc", b, &doc("b")).unwrap();
    writer.upsert_node("Doc", c, &doc("c")).unwrap();
    assert!(
        staged(&writer, a),
        "the sealed row stays visible to stagers"
    );
    assert!(staged(&writer, b));
    // Readers do not see A before it is durable.
    assert!(writer
        .snapshot()
        .lookup_node("Doc", a)
        .await
        .unwrap()
        .is_none());
    assert!(writer.durable_lsn() < a_lsn);

    gate.release();
    tokio::time::timeout(Duration::from_secs(10), wait.io_done())
        .await
        .unwrap();
    let outcome = writer.settle_in_flight().await.unwrap().expect("installed");
    assert!(
        matches!(outcome, CommitOutcome::Committed { records: 1, .. }),
        "{outcome:?}"
    );
    assert_eq!(writer.durable_lsn(), a_lsn);
    assert!(writer
        .snapshot()
        .lookup_node("Doc", a)
        .await
        .unwrap()
        .is_some());
    assert!(writer
        .snapshot()
        .lookup_node("Doc", b)
        .await
        .unwrap()
        .is_none());
    assert_eq!(writer.pending_len(), 2, "B and C stay staged");
    assert!(staged(&writer, b) && !staged(&writer, a));
    assert_eq!(gate.wal_puts.load(Ordering::SeqCst), 1);

    // One more PUT makes B and C durable together.
    let wait = writer.seal_commit().await.unwrap().expect("B and C");
    wait.io_done().await;
    let outcome = writer.settle_in_flight().await.unwrap().unwrap();
    assert!(
        matches!(outcome, CommitOutcome::Committed { records: 2, .. }),
        "{outcome:?}"
    );
    assert_eq!(gate.wal_puts.load(Ordering::SeqCst), 2);
    assert_eq!(writer.pending_len(), 0);
    assert!(
        writer.seal_commit().await.unwrap().is_none(),
        "nothing left"
    );

    for id in [a, b, c] {
        assert!(committed(&gate, &ns, id).await, "durable after reopen");
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_failed_in_flight_commit_drops_every_staged_row() {
    let gate = GateStore::new();
    let ns = paths("pipeline-shared-fate");
    let mut writer = WriterSession::open(gate.clone() as Arc<dyn ObjectStore>, ns.clone())
        .await
        .unwrap();
    let a = NodeId::new();
    writer.upsert_node("Doc", a, &doc("a")).unwrap();
    gate.hold_wal.store(true, Ordering::SeqCst);
    gate.fail_wal.store(true, Ordering::SeqCst);
    let wait = writer.seal_commit().await.unwrap().unwrap();
    let b = NodeId::new();
    writer.upsert_node("Doc", b, &doc("b")).unwrap();
    let dropped_before = writer.dropped_batches();
    gate.release();
    wait.io_done().await;
    let a_lsn = writer.in_flight_last_lsn().unwrap();
    assert!(writer.settle_in_flight().await.is_err());
    assert!(writer.rows_dropped_since(dropped_before, a_lsn));
    assert_eq!(
        writer.pending_len(),
        0,
        "B may have read A: it is dropped too"
    );
    assert!(!staged(&writer, a) && !staged(&writer, b));
    assert!(writer.dropped_batches() > dropped_before);
    assert!(writer.in_flight_last_lsn().is_none());

    // The session keeps working once the store does. The failed commit's
    // manifest body may have landed without its WAL segment: the host
    // reopens after a commit error, which repairs or discards it.
    gate.fail_wal.store(false, Ordering::SeqCst);
    writer.reopen().await.unwrap();
    let d = NodeId::new();
    writer.upsert_node("Doc", d, &doc("d")).unwrap();
    writer.commit_batch().await.unwrap();
    assert!(!committed(&gate, &ns, a).await);
    assert!(!committed(&gate, &ns, b).await);
    assert!(committed(&gate, &ns, d).await);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn discard_and_commit_batch_respect_the_sealed_batch() {
    let gate = GateStore::new();
    let ns = paths("pipeline-discard");
    let mut writer = WriterSession::open(gate.clone() as Arc<dyn ObjectStore>, ns.clone())
        .await
        .unwrap();
    let a = NodeId::new();
    writer.upsert_node("Doc", a, &doc("a")).unwrap();
    let a_lsn = writer.staged_last_lsn().unwrap();
    let registered = writer.dropped_batches();
    gate.hold_wal.store(true, Ordering::SeqCst);
    let wait = writer.seal_commit().await.unwrap().unwrap();

    // A rolled-back statement after the seal drops only its own rows.
    let b = NodeId::new();
    writer.upsert_node("Doc", b, &doc("b")).unwrap();
    let b_lsn = writer.staged_last_lsn().unwrap();
    assert_eq!(writer.discard_batch(), 1);
    assert!(staged(&writer, a), "the sealed batch survives the discard");
    assert!(!staged(&writer, b));
    // A group waiter of A is not told its rows were dropped; one of B is.
    assert!(writer.dropped_batches() > registered);
    assert!(!writer.rows_dropped_since(registered, a_lsn));
    assert!(writer.rows_dropped_since(registered, b_lsn));

    // commit_batch installs the in-flight batch before committing its own.
    let c = NodeId::new();
    writer.upsert_node("Doc", c, &doc("c")).unwrap();
    let releaser = {
        let gate = gate.clone();
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(50)).await;
            gate.release();
        })
    };
    let outcome = tokio::time::timeout(Duration::from_secs(10), writer.commit_batch())
        .await
        .unwrap()
        .unwrap();
    releaser.await.unwrap();
    wait.io_done().await;
    assert!(
        matches!(outcome, CommitOutcome::Committed { records: 1, .. }),
        "{outcome:?}"
    );
    assert!(writer.in_flight_last_lsn().is_none());
    assert_eq!(writer.pending_len(), 0);
    assert!(committed(&gate, &ns, a).await);
    assert!(!committed(&gate, &ns, b).await);
    assert!(committed(&gate, &ns, c).await);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_sealed_unique_key_is_still_claimed_for_later_stagers() {
    let gate = GateStore::new();
    let ns = paths("pipeline-unique");
    let mut writer = WriterSession::open(gate.clone() as Arc<dyn ObjectStore>, ns.clone())
        .await
        .unwrap();
    writer.create_unique_constraint("Doc", "key").await.unwrap();
    let key = CoreValue::Str("k1".into());
    // Populate the map before staging so its journal is exercised.
    assert!(matches!(
        writer
            .unique_probe("Doc", &[("key", &key)], None)
            .await
            .unwrap(),
        namidb_storage::unique_index::UniqueProbe::NoConflict
    ));
    let a = NodeId::new();
    writer.upsert_node("Doc", a, &doc("k1")).unwrap();
    gate.hold_wal.store(true, Ordering::SeqCst);
    gate.fail_wal.store(true, Ordering::SeqCst);
    let wait = writer.seal_commit().await.unwrap().unwrap();
    assert!(
        matches!(
            writer.unique_probe("Doc", &[("key", &key)], None).await.unwrap(),
            namidb_storage::unique_index::UniqueProbe::Conflict(id) if id == a
        ),
        "a later statement must see the sealed claimant"
    );
    gate.release();
    wait.io_done().await;
    assert!(writer.settle_in_flight().await.is_err());
    assert!(
        matches!(
            writer
                .unique_probe("Doc", &[("key", &key)], None)
                .await
                .unwrap(),
            namidb_storage::unique_index::UniqueProbe::NoConflict
        ),
        "the dropped claimant is forgotten"
    );
}
