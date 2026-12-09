//! 3.7: a writer claim over a flushed namespace finds the next WAL seq with
//! a few one-page probes instead of listing the WAL family the restore point
//! window keeps, and picks the seq a full listing would.
//!
//! Each test builds a namespace whose current manifest and its recent
//! history reference no segment (a flush, then claims of an idle namespace),
//! with a long family of retained segments below, and checks the reopen:
//! how many WAL keys and listing requests it paid, the route it took, the
//! seq the next commit lands on, and that every acknowledged row (and no
//! unacknowledged one) is readable. The recovery cases around the listing
//! are covered too: segments after the manifest's position (a crash before a
//! flush), a crashed writer's trailing segment, a retried segment create, a
//! fenced writer still writing, a concurrent sweep of old segments and a
//! store that ignores the listing offset.

use std::collections::BTreeMap;
use std::fmt;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;

use futures::stream::BoxStream;
use futures::StreamExt;
use namidb_core::id::{NamespaceId, NodeId};
use namidb_core::schema::Schema;
use namidb_core::value::Value;
use namidb_storage::ingest::{OpenBootstrap, WalListRoute};
use namidb_storage::wal::{WalRecord, WalSegment};
use namidb_storage::{NamespacePaths, NodeWriteRecord, SessionCaches, WriterSession};
use object_store::memory::InMemory;
use object_store::path::Path;
use object_store::{
    CopyOptions, GetOptions, GetResult, ListResult, MultipartUpload, ObjectMeta, ObjectStore,
    ObjectStoreExt, PutMode, PutMultipartOptions, PutOptions, PutPayload, PutResult,
};

/// Keys an S3 listing returns per request.
const PAGE: usize = 1000;

#[derive(Debug, Default)]
struct Counters {
    /// WAL keys handed out by listings.
    wal_keys: AtomicUsize,
    /// Listing requests under `wal/`, a request per page.
    wal_requests: AtomicUsize,
}

#[derive(Debug)]
struct TestStore {
    inner: Arc<dyn ObjectStore>,
    counters: Arc<Counters>,
    /// Page from the start whatever the offset (a store that ignores it).
    ignore_offset: bool,
    /// The next WAL segment create lands and then answers `AlreadyExists`,
    /// as a create retried after a lost response does.
    lose_next_wal_response: AtomicBool,
}

impl fmt::Display for TestStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "TestStore")
    }
}

impl TestStore {
    fn new(ignore_offset: bool) -> Arc<Self> {
        Arc::new(Self {
            inner: Arc::new(InMemory::new()),
            counters: Arc::new(Counters::default()),
            ignore_offset,
            lose_next_wal_response: AtomicBool::new(false),
        })
    }

    fn reset(&self) -> (usize, usize) {
        (
            self.counters.wal_keys.swap(0, Ordering::SeqCst),
            self.counters.wal_requests.swap(0, Ordering::SeqCst),
        )
    }

    fn counted(
        &self,
        prefix: Option<&Path>,
        stream: BoxStream<'static, object_store::Result<ObjectMeta>>,
    ) -> BoxStream<'static, object_store::Result<ObjectMeta>> {
        if !prefix.is_some_and(|p| p.as_ref().ends_with("/wal")) {
            return stream;
        }
        let counters = Arc::clone(&self.counters);
        counters.wal_requests.fetch_add(1, Ordering::SeqCst);
        let mut served = 0usize;
        stream
            .inspect(move |item| {
                if item.is_ok() {
                    if served > 0 && served.is_multiple_of(PAGE) {
                        counters.wal_requests.fetch_add(1, Ordering::SeqCst);
                    }
                    served += 1;
                    counters.wal_keys.fetch_add(1, Ordering::SeqCst);
                }
            })
            .boxed()
    }
}

#[async_trait::async_trait]
impl ObjectStore for TestStore {
    async fn put_opts(
        &self,
        location: &Path,
        payload: PutPayload,
        opts: PutOptions,
    ) -> object_store::Result<PutResult> {
        let is_wal_create =
            location.as_ref().contains("/wal/") && matches!(opts.mode, PutMode::Create);
        if is_wal_create && self.lose_next_wal_response.swap(false, Ordering::SeqCst) {
            self.inner.put_opts(location, payload, opts).await?;
            return Err(object_store::Error::AlreadyExists {
                path: location.to_string(),
                source: "the first response was lost".into(),
            });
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
        self.counted(prefix, self.inner.list(prefix))
    }

    fn list_with_offset(
        &self,
        prefix: Option<&Path>,
        offset: &Path,
    ) -> BoxStream<'static, object_store::Result<ObjectMeta>> {
        if self.ignore_offset {
            return self.counted(prefix, self.inner.list(prefix));
        }
        self.counted(prefix, self.inner.list_with_offset(prefix, offset))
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

fn paths(name: &str) -> NamespacePaths {
    NamespacePaths::new("tenants", NamespaceId::new(name).unwrap())
}

async fn wal_seqs(store: &TestStore, paths: &NamespacePaths) -> Vec<u64> {
    let dir = paths.wal_dir();
    let mut seqs: Vec<u64> = store
        .inner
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

/// Retained segments `from..=to`: what the restore point window keeps of
/// commits long flushed. Never referenced again, so never read.
async fn retained(store: &TestStore, paths: &NamespacePaths, from: u64, to: u64) {
    let mut seg = WalSegment::new(0);
    seg.push(WalRecord {
        lsn: 1,
        payload: bytes::Bytes::from_static(b"retained"),
    });
    let body = seg.encode();
    futures::stream::iter(from..=to)
        .for_each_concurrent(64, |seq| {
            let body = body.clone();
            async move {
                store
                    .inner
                    .put(&paths.wal_segment(seq), PutPayload::from(body))
                    .await
                    .unwrap();
            }
        })
        .await;
}

async fn commit_rows(writer: &mut WriterSession, prefix: &str, rows: usize) {
    for i in 0..rows {
        writer
            .upsert_node("Doc", NodeId::new(), &doc(&format!("{prefix}{i}")))
            .unwrap();
        writer.commit_batch().await.unwrap();
    }
}

async fn doc_count(writer: &WriterSession) -> usize {
    writer.snapshot().scan_label("Doc").await.unwrap().len()
}

/// A namespace with `retain` retained segments, `rows` committed rows, a
/// flush, and `idle_claims` reopens without writes.
async fn idle_namespace(
    store: &Arc<TestStore>,
    paths: &NamespacePaths,
    retain: u64,
    rows: usize,
    idle_claims: usize,
) {
    retained(store, paths, 1, retain).await;
    let dyn_store: Arc<dyn ObjectStore> = store.clone();
    let mut writer = WriterSession::open(Arc::clone(&dyn_store), paths.clone())
        .await
        .unwrap();
    commit_rows(&mut writer, "d", rows).await;
    writer.flush(Schema::empty()).await.unwrap();
    drop(writer);
    for _ in 0..idle_claims {
        drop(
            WriterSession::open(Arc::clone(&dyn_store), paths.clone())
                .await
                .unwrap(),
        );
    }
}

async fn open_prepared_and_claim(store: &Arc<TestStore>, paths: &NamespacePaths) -> WriterSession {
    let dyn_store: Arc<dyn ObjectStore> = store.clone();
    let mut writer = WriterSession::open_prepared(
        dyn_store,
        paths.clone(),
        SessionCaches::none(),
        namidb_storage::format::FormatUpgrade::Allow,
        OpenBootstrap::Never,
    )
    .await
    .unwrap()
    .unwrap();
    writer.complete_claim().await.unwrap();
    writer
}

#[tokio::test]
async fn an_idle_flushed_namespace_claims_without_listing_its_retained_wal() {
    let store = TestStore::new(false);
    let paths = paths("tail-idle");
    let retain = 12_000;
    idle_namespace(&store, &paths, retain, 10, 8).await;
    let before = wal_seqs(&store, &paths).await;
    let max = *before.last().unwrap();
    assert_eq!(before.len() as u64, retain + 10);

    for (round, prepared) in [false, true].into_iter().enumerate() {
        store.reset();
        let mut writer = if prepared {
            open_prepared_and_claim(&store, &paths).await
        } else {
            let dyn_store: Arc<dyn ObjectStore> = store.clone();
            WriterSession::open(dyn_store, paths.clone()).await.unwrap()
        };
        let (keys, requests) = store.reset();
        let report = *writer.open_report();
        assert_eq!(report.wal_list_route, WalListRoute::Seek);
        assert!(report.wal_list_probes > 0);
        // A full listing pays 13 requests and 12k keys here; the seek a few
        // one-page probes whatever the family's size.
        assert!(requests <= 70, "listing requests {requests}");
        assert_eq!(
            requests, report.wal_list_probes as usize,
            "one request per probe"
        );
        assert!(keys <= requests * PAGE, "listed {keys} WAL keys");
        assert_eq!(doc_count(&writer).await, 10 + round);
        commit_rows(&mut writer, if prepared { "p" } else { "i" }, 1).await;
        // Flushed again: the next open has no floor either.
        writer.flush(Schema::empty()).await.unwrap();
        drop(writer);
    }
    let after = wal_seqs(&store, &paths).await;
    // The two commits continue the sequence exactly as after a full listing.
    assert_eq!(after.len(), before.len() + 2);
    assert_eq!(after[after.len() - 2..], [max + 1, max + 2]);
}

#[tokio::test]
async fn segments_after_the_manifest_position_replay_after_a_crash() {
    let store = TestStore::new(false);
    let paths = paths("tail-crash");
    idle_namespace(&store, &paths, 5_000, 4, 8).await;
    // Commits without a flush, then the process dies: the manifest
    // references these segments and the reopen replays them.
    let dyn_store: Arc<dyn ObjectStore> = store.clone();
    let mut writer = WriterSession::open(Arc::clone(&dyn_store), paths.clone())
        .await
        .unwrap();
    commit_rows(&mut writer, "unflushed", 3).await;
    drop(writer);
    let before = wal_seqs(&store, &paths).await;
    let max = *before.last().unwrap();
    store.reset();
    let mut writer = open_prepared_and_claim(&store, &paths).await;
    let report = *writer.open_report();
    assert_eq!(report.wal_list_route, WalListRoute::Floor);
    let (keys, _) = store.reset();
    assert!(keys <= 3, "listed {keys} WAL keys above the floor");
    assert_eq!(
        doc_count(&writer).await,
        7,
        "every acknowledged row replays"
    );
    commit_rows(&mut writer, "next", 1).await;
    drop(writer);
    assert_eq!(wal_seqs(&store, &paths).await.last(), Some(&(max + 1)));
}

#[tokio::test]
async fn a_crashed_writers_trailing_segment_is_seen_and_not_replayed() {
    let store = TestStore::new(false);
    let paths = paths("tail-orphan");
    idle_namespace(&store, &paths, 4_000, 5, 8).await;
    let max = *wal_seqs(&store, &paths).await.last().unwrap();
    // A commit that PUT its segment and died before its pointer landed,
    // with a gap below it (a seq a sweep reclaimed).
    let mut seg = WalSegment::new(max + 2);
    seg.push(WalRecord {
        lsn: 999_999,
        payload: bytes::Bytes::from_static(b"never acknowledged"),
    });
    store
        .inner
        .put(&paths.wal_segment(max + 2), PutPayload::from(seg.encode()))
        .await
        .unwrap();
    let mut writer = open_prepared_and_claim(&store, &paths).await;
    assert_eq!(writer.open_report().wal_list_route, WalListRoute::Seek);
    assert_eq!(doc_count(&writer).await, 5, "the orphan is not replayed");
    commit_rows(&mut writer, "after", 1).await;
    assert_eq!(doc_count(&writer).await, 6);
    drop(writer);
    let after = wal_seqs(&store, &paths).await;
    assert_eq!(
        after.last(),
        Some(&(max + 3)),
        "the next commit lands above it"
    );
    assert!(after.contains(&(max + 2)), "the orphan is left alone");
}

#[tokio::test]
async fn a_retried_segment_create_counts_as_written() {
    let store = TestStore::new(false);
    let paths = paths("tail-retried");
    idle_namespace(&store, &paths, 3_000, 2, 8).await;
    let dyn_store: Arc<dyn ObjectStore> = store.clone();
    let mut writer = WriterSession::open(Arc::clone(&dyn_store), paths.clone())
        .await
        .unwrap();
    store.lose_next_wal_response.store(true, Ordering::SeqCst);
    commit_rows(&mut writer, "retried", 1).await;
    assert!(!store.lose_next_wal_response.load(Ordering::SeqCst));
    writer.flush(Schema::empty()).await.unwrap();
    drop(writer);
    for _ in 0..8 {
        drop(
            WriterSession::open(Arc::clone(&dyn_store), paths.clone())
                .await
                .unwrap(),
        );
    }
    let max = *wal_seqs(&store, &paths).await.last().unwrap();
    let mut writer = open_prepared_and_claim(&store, &paths).await;
    assert_eq!(writer.open_report().wal_list_route, WalListRoute::Seek);
    assert_eq!(doc_count(&writer).await, 3);
    commit_rows(&mut writer, "next", 1).await;
    drop(writer);
    assert_eq!(wal_seqs(&store, &paths).await.last(), Some(&(max + 1)));
}

#[tokio::test]
async fn a_fenced_writer_still_writing_does_not_cost_a_full_listing() {
    let store = TestStore::new(false);
    let paths = paths("tail-fenced");
    idle_namespace(&store, &paths, 6_000, 3, 8).await;
    let dyn_store: Arc<dyn ObjectStore> = store.clone();
    let mut old = WriterSession::open(Arc::clone(&dyn_store), paths.clone())
        .await
        .unwrap();
    // A new writer claims (fencing `old`) and picks its next seq now.
    let mut new = open_prepared_and_claim(&store, &paths).await;
    // The fenced writer's commit still PUTs its segment into the slot the
    // new writer picked, and loses the manifest.
    old.upsert_node("Doc", NodeId::new(), &doc("fenced"))
        .unwrap();
    assert!(old.commit_batch().await.is_err(), "the fenced commit fails");
    drop(old);
    let orphan_max = *wal_seqs(&store, &paths).await.last().unwrap();
    store.reset();
    // The new writer's segment create collides with that orphan: it re-picks
    // a seq above it, listing only above the collided slot (the whole family
    // before 3.7), and retries once. That retry can still lose to its own
    // first manifest body and answer a retryable error, as in 3.6.
    new.upsert_node("Doc", NodeId::new(), &doc("new")).unwrap();
    let committed = new.commit_batch().await.is_ok();
    let (keys, _) = store.reset();
    assert!(keys <= 2, "the re-pick listed {keys} WAL keys");
    drop(new);
    let mut writer = open_prepared_and_claim(&store, &paths).await;
    let expected = 3 + usize::from(committed);
    assert_eq!(
        doc_count(&writer).await,
        expected,
        "the fenced write is not visible"
    );
    commit_rows(&mut writer, "after", 1).await;
    assert_eq!(doc_count(&writer).await, expected + 1);
    drop(writer);
    let last = *wal_seqs(&store, &paths).await.last().unwrap();
    assert!(last > orphan_max, "the next commit lands above the orphan");
}

#[tokio::test]
async fn a_concurrent_sweep_of_old_segments_leaves_the_next_seq_unchanged() {
    let store = TestStore::new(false);
    let paths = paths("tail-sweep");
    idle_namespace(&store, &paths, 20_000, 2, 8).await;
    let max = *wal_seqs(&store, &paths).await.last().unwrap();
    let inner = Arc::clone(&store.inner);
    let sweep_paths = paths.clone();
    let sweep = tokio::spawn(async move {
        for seq in 1..=15_000u64 {
            inner.delete(&sweep_paths.wal_segment(seq)).await.unwrap();
            if seq % 250 == 0 {
                tokio::task::yield_now().await;
            }
        }
    });
    let mut writer = open_prepared_and_claim(&store, &paths).await;
    sweep.await.unwrap();
    commit_rows(&mut writer, "next", 1).await;
    drop(writer);
    assert_eq!(wal_seqs(&store, &paths).await.last(), Some(&(max + 1)));
}

#[tokio::test]
async fn a_store_that_ignores_the_offset_lists_the_family_and_answers_right() {
    let store = TestStore::new(true);
    let paths = paths("tail-no-offset");
    idle_namespace(&store, &paths, 3_500, 2, 8).await;
    let max = *wal_seqs(&store, &paths).await.last().unwrap();
    let mut writer = open_prepared_and_claim(&store, &paths).await;
    assert_eq!(
        writer.open_report().wal_list_route,
        WalListRoute::SeekFallback
    );
    commit_rows(&mut writer, "next", 1).await;
    drop(writer);
    assert_eq!(wal_seqs(&store, &paths).await.last(), Some(&(max + 1)));
}

#[tokio::test]
async fn a_new_namespace_over_existing_segments_starts_above_them() {
    let store = TestStore::new(false);
    let paths = paths("tail-bootstrap");
    retained(&store, &paths, 1, 2_500).await;
    let dyn_store: Arc<dyn ObjectStore> = store.clone();
    let mut writer = WriterSession::open(dyn_store, paths.clone()).await.unwrap();
    assert!(writer.open_report().bootstrapped);
    assert_eq!(writer.open_report().wal_list_route, WalListRoute::Seek);
    commit_rows(&mut writer, "first", 1).await;
    drop(writer);
    assert_eq!(wal_seqs(&store, &paths).await.last(), Some(&2_501));
}
