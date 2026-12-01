//! The durable zone of a commit (WAL PUT, manifest body PUT, pointer CAS)
//! is never stopped part way by the process store limiter: a statement's
//! deadline that fires while the WAL PUT waits for a write permit must not
//! leave the manifest body behind at `base + 1` (rv-commit CP-4).

use std::collections::BTreeMap;
use std::fmt;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use futures::stream::BoxStream;
use namidb_core::id::{NamespaceId, NodeId};
use namidb_core::value::Value as CoreValue;
use namidb_storage::store_limit::{LimitedStore, StoreLimits};
use namidb_storage::{NamespacePaths, NodeWriteRecord, WriterSession};
use object_store::memory::InMemory;
use object_store::path::Path;
use object_store::{
    CopyOptions, GetOptions, GetResult, ListResult, MultipartUpload, ObjectMeta, ObjectStore,
    ObjectStoreExt as _, PutMultipartOptions, PutOptions, PutPayload, PutResult,
};

/// Holds every put under `hold/` until released (a stand-in for a flush or
/// compaction upload that keeps the only write permit).
#[derive(Debug)]
struct HoldStore {
    inner: InMemory,
    holding: AtomicBool,
    entered: tokio::sync::Notify,
    released: tokio::sync::Notify,
}

impl fmt::Display for HoldStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "HoldStore")
    }
}

#[async_trait::async_trait]
impl ObjectStore for HoldStore {
    async fn put_opts(
        &self,
        location: &Path,
        payload: PutPayload,
        opts: PutOptions,
    ) -> object_store::Result<PutResult> {
        if location.as_ref().starts_with("hold/") {
            self.entered.notify_one();
            loop {
                let released = self.released.notified();
                if !self.holding.load(Ordering::SeqCst) {
                    break;
                }
                released.await;
            }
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

/// A string that does not compress well (6 bits of entropy per byte).
fn noise(len: usize, mut seed: u64) -> String {
    const ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    (0..len)
        .map(|_| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            ALPHABET[(seed & 63) as usize] as char
        })
        .collect()
}

fn doc(i: u64) -> NodeWriteRecord {
    NodeWriteRecord {
        properties: BTreeMap::from([
            ("i".to_string(), CoreValue::I64(i as i64)),
            (
                "s".to_string(),
                CoreValue::Str(noise(600 * 1024, i.wrapping_add(0x9e37_79b9_7f4a_7c15))),
            ),
        ]),
        schema_version: 1,
        ..Default::default()
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_deadline_never_interrupts_a_large_commit_between_its_wal_put_and_its_cas() {
    let hold = Arc::new(HoldStore {
        inner: InMemory::new(),
        holding: AtomicBool::new(true),
        entered: tokio::sync::Notify::new(),
        released: tokio::sync::Notify::new(),
    });
    // One write permit; puts up to 1 MiB bypass it (the shipped default).
    let limits = StoreLimits::new(0, 1).with_small_put_bypass(1024 * 1024);
    let store: Arc<dyn ObjectStore> = Arc::new(LimitedStore::new(
        hold.clone() as Arc<dyn ObjectStore>,
        limits,
    ));
    let ns = NamespacePaths::new("tenants", NamespaceId::new("durable-zone").unwrap());
    let mut writer = WriterSession::open(store.clone(), ns.clone())
        .await
        .unwrap();

    // A flush-sized upload takes the only write permit and hangs.
    let entered = hold.entered.notified();
    let upload = {
        let store = store.clone();
        tokio::spawn(async move {
            store
                .put(
                    &Path::from("hold/part"),
                    PutPayload::from(vec![7u8; 2 * 1024 * 1024]),
                )
                .await
        })
    };
    tokio::time::timeout(Duration::from_secs(5), entered)
        .await
        .expect("the upload holds the write permit");

    // A statement whose WAL segment is over the bypass, under a deadline.
    let ids: Vec<NodeId> = (0..4).map(|_| NodeId::new()).collect();
    for (i, id) in ids.iter().enumerate() {
        writer.upsert_node("Doc", *id, &doc(i as u64)).unwrap();
    }
    let deadline = Instant::now() + Duration::from_millis(300);
    let first = tokio::time::timeout(
        Duration::from_secs(10),
        namidb_storage::cancel::with_deadline(Some(deadline), writer.commit_batch()),
    )
    .await
    .expect("the commit reaches an outcome");

    hold.holding.store(false, Ordering::SeqCst);
    hold.released.notify_waiters();
    upload.await.unwrap().unwrap();

    // The commit ran to its outcome without waiting for the permit.
    first.expect("a commit's durable zone takes no write permit");

    // The next, unrelated commit is not collateral damage.
    let after = NodeId::new();
    writer.upsert_node("Doc", after, &doc(99)).unwrap();
    writer
        .commit_batch()
        .await
        .expect("the next commit succeeds (no orphan manifest body at base + 1)");

    let reader = WriterSession::open(store.clone(), ns.clone())
        .await
        .unwrap();
    for id in ids.iter().chain(std::iter::once(&after)) {
        assert!(
            reader
                .snapshot()
                .lookup_node("Doc", *id)
                .await
                .unwrap()
                .is_some(),
            "durable after reopen"
        );
    }
}
