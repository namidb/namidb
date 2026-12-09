//! 3.6 gate round 4 (r4-uniq, v4-wal-list-restart): reopening a flushed
//! namespace lists only the WAL segments above the newest one an older
//! manifest version references, not the whole family the restore-point
//! window keeps.
//!
//! Every commit leaves `wal/<seq>.wal` behind for as long as restore points
//! reach back (days), and a flush leaves a manifest that references none of
//! them. The claim then had no floor and LISTed the whole family (about 8k
//! objects, 10 s of blocked writes, on an aged store) although nothing needed
//! replay. These tests count the WAL keys the reopen lists, check the next
//! commit continues the seq sequence, and that an orphan segment above the
//! floor (a commit that crashed before its pointer landed) is still seen.

use std::collections::BTreeMap;
use std::fmt;
use std::sync::{Arc, Mutex};

use futures::stream::BoxStream;
use futures::StreamExt;
use namidb_core::id::{NamespaceId, NodeId};
use namidb_core::schema::Schema;
use namidb_core::value::Value;
use namidb_storage::{NamespacePaths, NodeWriteRecord, WriterSession};
use object_store::memory::InMemory;
use object_store::path::Path;
use object_store::{
    CopyOptions, GetOptions, GetResult, ListResult, MultipartUpload, ObjectMeta, ObjectStore,
    ObjectStoreExt, PutMultipartOptions, PutOptions, PutPayload, PutResult,
};

#[derive(Debug)]
struct CountingStore {
    inner: Arc<dyn ObjectStore>,
    /// WAL keys returned by listings (what an S3 `start-after` LIST pages).
    wal_listed: Arc<Mutex<usize>>,
}

impl fmt::Display for CountingStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "CountingStore")
    }
}

fn count_wal(
    counter: Arc<Mutex<usize>>,
    stream: BoxStream<'static, object_store::Result<ObjectMeta>>,
) -> BoxStream<'static, object_store::Result<ObjectMeta>> {
    stream
        .inspect(move |item| {
            if let Ok(meta) = item {
                if meta.location.as_ref().contains("/wal/") {
                    *counter.lock().unwrap() += 1;
                }
            }
        })
        .boxed()
}

#[async_trait::async_trait]
impl ObjectStore for CountingStore {
    async fn put_opts(
        &self,
        location: &Path,
        payload: PutPayload,
        opts: PutOptions,
    ) -> object_store::Result<PutResult> {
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
        count_wal(self.wal_listed.clone(), self.inner.list(prefix))
    }

    fn list_with_offset(
        &self,
        prefix: Option<&Path>,
        offset: &Path,
    ) -> BoxStream<'static, object_store::Result<ObjectMeta>> {
        count_wal(
            self.wal_listed.clone(),
            self.inner.list_with_offset(prefix, offset),
        )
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
        properties: BTreeMap::from([("key".to_string(), Value::Str(key.to_string()))]),
        schema_version: 1,
        ..Default::default()
    }
}

async fn wal_seqs(store: &Arc<dyn ObjectStore>, paths: &NamespacePaths) -> Vec<u64> {
    let dir = Path::from(format!("{}/wal", paths.namespace_prefix().as_ref()));
    let mut seqs: Vec<u64> = store
        .list(Some(&dir))
        .filter_map(|meta| async move {
            let meta = meta.ok()?;
            let name = meta.location.filename()?.strip_suffix(".wal")?.to_string();
            u64::from_str_radix(&name, 16).ok()
        })
        .collect()
        .await;
    seqs.sort_unstable();
    seqs
}

/// `commits` single-row commits, a flush, a few metadata-only versions on
/// top (claims of earlier restarts), then a reopen. Returns the store, the
/// WAL keys the reopen listed and the WAL seqs before the reopen.
async fn flushed_namespace(
    name: &str,
    commits: usize,
    orphan: bool,
) -> (Arc<dyn ObjectStore>, NamespacePaths, usize, Vec<u64>) {
    // These tests pin the history floor, the route a claim takes with the
    // 3.7 tail seek off (`tests/wal_tail_seek.rs` covers the seek).
    std::env::set_var("NAMIDB_WAL_TAIL_SEEK", "off");
    let wal_listed = Arc::new(Mutex::new(0usize));
    let counting = Arc::new(CountingStore {
        inner: Arc::new(InMemory::new()),
        wal_listed: wal_listed.clone(),
    });
    let store: Arc<dyn ObjectStore> = counting;
    let paths = NamespacePaths::new("tenants", NamespaceId::new(name).unwrap());
    let mut writer = WriterSession::open(Arc::clone(&store), paths.clone())
        .await
        .unwrap();
    for i in 0..commits {
        writer
            .upsert_node("Doc", NodeId::new(), &doc(&format!("d{i}")))
            .unwrap();
        writer.commit_batch().await.unwrap();
    }
    writer.flush(Schema::empty()).await.unwrap();
    drop(writer);
    // Two restarts without writes: claim versions with no segment either.
    for _ in 0..2 {
        let writer = WriterSession::open(Arc::clone(&store), paths.clone())
            .await
            .unwrap();
        drop(writer);
    }
    let before = wal_seqs(&store, &paths).await;
    if orphan {
        // A commit that PUT its segment and died before its pointer landed.
        let seq = before.last().copied().unwrap_or(0) + 1;
        store
            .put(
                &Path::from(format!(
                    "{}/wal/{seq:016x}.wal",
                    paths.namespace_prefix().as_ref()
                )),
                PutPayload::from_static(b"orphan"),
            )
            .await
            .unwrap();
    }
    *wal_listed.lock().unwrap() = 0;
    let mut writer = WriterSession::open(Arc::clone(&store), paths.clone())
        .await
        .unwrap();
    let listed = *wal_listed.lock().unwrap();
    // The next commit must land on a fresh seq.
    writer
        .upsert_node("Doc", NodeId::new(), &doc("after-reopen"))
        .unwrap();
    writer.commit_batch().await.unwrap();
    let count = writer.snapshot().scan_label("Doc").await.unwrap().len();
    assert_eq!(count, commits + 1, "every acknowledged row is readable");
    drop(writer);
    (store, paths, listed, before)
}

#[tokio::test]
async fn a_flushed_namespace_reopens_without_listing_its_retained_wal() {
    let commits = 60;
    let floors_before = namidb_storage::ingest::history_wal_floors();
    let (store, paths, listed, before) = flushed_namespace("r4-wal-floor", commits, false).await;
    assert_eq!(
        before.len(),
        commits,
        "the flushed segments are all retained"
    );
    // rc4 listed all 60 retained segments here.
    assert!(
        listed <= 1,
        "the reopen listed {listed} WAL keys of {} retained",
        before.len()
    );
    assert!(namidb_storage::ingest::history_wal_floors() > floors_before);
    let after = wal_seqs(&store, &paths).await;
    assert_eq!(
        after.last().copied(),
        Some(before.last().copied().unwrap() + 1),
        "the next commit continues the seq sequence"
    );
}

#[tokio::test]
async fn an_orphan_segment_above_the_history_floor_is_still_seen() {
    let commits = 20;
    let (store, paths, listed, before) = flushed_namespace("r4-wal-orphan", commits, true).await;
    let max = before.last().copied().unwrap();
    assert!(listed <= 2, "listed {listed}");
    let after = wal_seqs(&store, &paths).await;
    assert!(after.contains(&(max + 1)), "the orphan is left alone");
    assert_eq!(
        after.last().copied(),
        Some(max + 2),
        "the next commit lands above the orphan"
    );
}
