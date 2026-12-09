//! The namespace open path: pointer resolve, the writer claim and reads
//! served before the claim.
//!
//! A counting store pins how many requests (and which) an open issues, since
//! on a remote store every dependent round trip is open latency; a gate on
//! pointer creates holds a claim open so the tests can observe a session
//! that serves reads while its claim is pending.

use std::collections::BTreeMap;
use std::fmt;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use futures::stream::BoxStream;
use namidb_core::id::{NamespaceId, NodeId};
use namidb_core::schema::Schema;
use namidb_core::value::Value as CoreValue;
use namidb_storage::fence::Epoch;
use namidb_storage::ingest::OpenBootstrap;
use namidb_storage::manifest::{ManifestPointer, ManifestStore, PointerResolveRoute};
use namidb_storage::{NamespacePaths, NodeWriteRecord, SessionCaches, WriterSession};
use object_store::memory::InMemory;
use object_store::path::Path;
use object_store::{
    CopyOptions, GetOptions, GetResult, ListResult, MultipartUpload, ObjectMeta, ObjectStore,
    ObjectStoreExt, PutMultipartOptions, PutOptions, PutPayload, PutResult,
};

/// Environment knobs read by the open path are process-global.
static ENV: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

async fn env_lock() -> tokio::sync::MutexGuard<'static, ()> {
    ENV.lock().await
}

/// One request the store saw.
#[derive(Debug, Clone, PartialEq, Eq)]
enum Op {
    Get(String),
    Head(String),
    Put(String),
    List(String),
}

#[derive(Debug)]
struct CountingStore {
    inner: Arc<dyn ObjectStore>,
    log: Mutex<Vec<Op>>,
    /// While set, every pointer create waits for `release_pointers`.
    hold_pointers: AtomicBool,
    released: tokio::sync::Notify,
    /// Pointer creates that reached the store (or the gate).
    pointer_puts: AtomicUsize,
    /// The next pointer create lands and then reports `AlreadyExists`, as a
    /// retried create whose first response was lost does.
    lose_next_pointer_response: AtomicBool,
}

impl CountingStore {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            inner: Arc::new(InMemory::new()),
            log: Mutex::new(Vec::new()),
            hold_pointers: AtomicBool::new(false),
            released: tokio::sync::Notify::new(),
            pointer_puts: AtomicUsize::new(0),
            lose_next_pointer_response: AtomicBool::new(false),
        })
    }

    fn take_log(&self) -> Vec<Op> {
        std::mem::take(&mut *self.log.lock().unwrap())
    }

    fn record(&self, op: Op) {
        self.log.lock().unwrap().push(op);
    }

    fn hold_pointers(&self) {
        self.hold_pointers.store(true, Ordering::SeqCst);
    }

    fn release_pointers(&self) {
        self.hold_pointers.store(false, Ordering::SeqCst);
        self.released.notify_waiters();
    }
}

impl fmt::Display for CountingStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "CountingStore")
    }
}

fn is_pointer(location: &Path) -> bool {
    location.as_ref().contains("/manifest/pointer/")
}

#[async_trait::async_trait]
impl ObjectStore for CountingStore {
    async fn put_opts(
        &self,
        location: &Path,
        payload: PutPayload,
        opts: PutOptions,
    ) -> object_store::Result<PutResult> {
        self.record(Op::Put(location.as_ref().to_string()));
        if is_pointer(location) {
            self.pointer_puts.fetch_add(1, Ordering::SeqCst);
            while self.hold_pointers.load(Ordering::SeqCst) {
                let released = self.released.notified();
                if !self.hold_pointers.load(Ordering::SeqCst) {
                    break;
                }
                released.await;
            }
            if self
                .lose_next_pointer_response
                .swap(false, Ordering::SeqCst)
            {
                self.inner.put_opts(location, payload, opts).await?;
                return Err(object_store::Error::AlreadyExists {
                    path: location.as_ref().to_string(),
                    source: "the first attempt landed; its response was lost".into(),
                });
            }
        }
        self.inner.put_opts(location, payload, opts).await
    }

    async fn put_multipart_opts(
        &self,
        location: &Path,
        opts: PutMultipartOptions,
    ) -> object_store::Result<Box<dyn MultipartUpload>> {
        self.record(Op::Put(location.as_ref().to_string()));
        self.inner.put_multipart_opts(location, opts).await
    }

    async fn get_opts(
        &self,
        location: &Path,
        options: GetOptions,
    ) -> object_store::Result<GetResult> {
        if options.head {
            self.record(Op::Head(location.as_ref().to_string()));
        } else {
            self.record(Op::Get(location.as_ref().to_string()));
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
        self.record(Op::List(
            prefix.map(|p| p.as_ref().to_string()).unwrap_or_default(),
        ));
        self.inner.list(prefix)
    }

    async fn list_with_delimiter(&self, prefix: Option<&Path>) -> object_store::Result<ListResult> {
        self.record(Op::List(
            prefix.map(|p| p.as_ref().to_string()).unwrap_or_default(),
        ));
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
    let mut properties = BTreeMap::new();
    properties.insert("key".to_string(), CoreValue::Str(key.to_string()));
    NodeWriteRecord {
        properties,
        schema_version: 1,
        ..Default::default()
    }
}

fn paths(name: &str) -> NamespacePaths {
    NamespacePaths::new("tenants", NamespaceId::new(name).unwrap())
}

fn caches() -> SessionCaches {
    SessionCaches::none()
}

/// A namespace with `flushed` rows in SSTs and `tail` rows only in the WAL.
async fn seed(store: &Arc<dyn ObjectStore>, ns: &NamespacePaths, flushed: usize, tail: usize) {
    let mut writer = WriterSession::open_with_caches(store.clone(), ns.clone(), caches())
        .await
        .unwrap();
    for i in 0..flushed {
        writer
            .upsert_node("Doc", NodeId::new(), &doc(&format!("f{i}")))
            .unwrap();
    }
    writer.commit_batch().await.unwrap();
    if flushed > 0 {
        writer.flush(Schema::empty()).await.unwrap();
    }
    for i in 0..tail {
        writer
            .upsert_node("Doc", NodeId::new(), &doc(&format!("t{i}")))
            .unwrap();
        writer.commit_batch().await.unwrap();
    }
}

async fn keys(session: &WriterSession) -> Vec<String> {
    let owned = session.owned_snapshot();
    let snapshot = owned.borrow();
    let mut keys: Vec<String> = snapshot
        .scan_label("Doc")
        .await
        .unwrap()
        .into_iter()
        .filter_map(|node| match node.properties.get("key") {
            Some(CoreValue::Str(key)) => Some(key.clone()),
            _ => None,
        })
        .collect();
    keys.sort();
    keys
}

async fn advisory_version(store: &Arc<dyn ObjectStore>, ns: &NamespacePaths) -> u64 {
    let body = store
        .get(&ns.current_pointer())
        .await
        .unwrap()
        .bytes()
        .await
        .unwrap();
    serde_json::from_slice::<ManifestPointer>(&body)
        .unwrap()
        .version
}

/// Point the advisory `current.json` at the current version, as a writer's
/// next flush tick would.
async fn settle_advisory(store: &Arc<dyn ObjectStore>, ns: &NamespacePaths) {
    let current = ManifestStore::new(store.clone(), ns.clone())
        .load_current()
        .await
        .unwrap();
    store
        .put(
            &ns.current_pointer(),
            PutPayload::from(serde_json::to_vec(&current.pointer).unwrap()),
        )
        .await
        .unwrap();
}

// ----- one writer id per open --------------------------------------------

#[tokio::test]
async fn claim_fence_and_first_commit_name_one_writer() {
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let ns = paths("writer-id");
    seed(&store, &ns, 0, 1).await;

    let mut writer = WriterSession::open_with_caches(store.clone(), ns.clone(), caches())
        .await
        .unwrap();
    let claim_writer = writer.current_manifest().writer_id;
    let claim_epoch = writer.current_manifest().epoch;
    let lineage_at_claim = writer.snapshot().node_data_lineage();
    writer
        .upsert_node("Doc", NodeId::new(), &doc("after-claim"))
        .unwrap();
    writer.commit_batch().await.unwrap();
    assert_eq!(
        writer.current_manifest().writer_id,
        claim_writer,
        "the first commit after the claim must name the claiming writer"
    );
    assert_eq!(writer.current_manifest().epoch, claim_epoch);
    // A data commit keeps the node-data lineage the claim started, so filter
    // memberships kept across it stay valid.
    assert_eq!(writer.snapshot().node_data_lineage(), lineage_at_claim);
    let durable = ManifestStore::new(store.clone(), ns.clone())
        .load_current()
        .await
        .unwrap();
    assert_eq!(durable.manifest.writer_id, claim_writer);
}

#[tokio::test]
async fn bootstrap_body_and_later_commits_name_one_writer() {
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let ns = paths("writer-id-bootstrap");
    let mut writer = WriterSession::open_with_caches(store.clone(), ns.clone(), caches())
        .await
        .unwrap();
    let v0_writer = writer.current_manifest().writer_id;
    writer.upsert_node("Doc", NodeId::new(), &doc("a")).unwrap();
    writer.commit_batch().await.unwrap();
    assert_eq!(writer.current_manifest().writer_id, v0_writer);
}

#[tokio::test]
async fn a_claim_that_loses_a_round_keeps_its_writer_id() {
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let ns = paths("writer-id-retry");
    seed(&store, &ns, 0, 1).await;
    // The current writer commits after `stale` was loaded (same epoch, so a
    // CAS loss rather than a fence): the claim's first round loses.
    let mut holder = WriterSession::open_with_caches(store.clone(), ns.clone(), caches())
        .await
        .unwrap();
    let manifests = ManifestStore::new(store.clone(), ns.clone());
    let stale = manifests.load_current().await.unwrap();
    holder
        .upsert_node("Doc", NodeId::new(), &doc("holder"))
        .unwrap();
    holder.commit_batch().await.unwrap();
    let writer_id = uuid::Uuid::now_v7();
    let mut report = Default::default();
    let (claimed, fence) = manifests
        .claim_writer_as(None, Some(stale.clone()), writer_id, &mut report)
        .await
        .unwrap();
    assert!(report.rounds >= 2, "the stale base must cost a round");
    assert_eq!(fence.writer_id, writer_id);
    assert_eq!(claimed.manifest.writer_id, writer_id);
    assert!(claimed.manifest.version > stale.manifest.version + 1);
}

#[tokio::test]
async fn a_claim_whose_pointer_response_was_lost_adopts_its_own_version() {
    let counting = CountingStore::new();
    let store: Arc<dyn ObjectStore> = counting.clone();
    let ns = paths("lost-pointer-response");
    seed(&store, &ns, 0, 1).await;
    let before = ManifestStore::new(store.clone(), ns.clone())
        .load_current()
        .await
        .unwrap()
        .manifest;
    counting
        .lose_next_pointer_response
        .store(true, Ordering::SeqCst);
    let writer = WriterSession::open_with_caches(store.clone(), ns.clone(), caches())
        .await
        .expect("a claim whose own pointer landed must not report itself as a fence");
    assert_eq!(writer.manifest_version(), before.version + 1);
    assert_eq!(writer.current_manifest().epoch, before.epoch.next());
}

// ----- the claim's advisory ----------------------------------------------

#[tokio::test]
async fn the_claim_defers_its_advisory_to_the_next_flush_tick() {
    let _env = env_lock().await;
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let ns = paths("claim-advisory");
    seed(&store, &ns, 0, 1).await;
    settle_advisory(&store, &ns).await;
    let before = advisory_version(&store, &ns).await;
    let mut writer = WriterSession::open_with_caches(store.clone(), ns.clone(), caches())
        .await
        .unwrap();
    assert_eq!(writer.manifest_version(), before + 1);
    assert_eq!(
        advisory_version(&store, &ns).await,
        before,
        "the claim must not wait for its advisory PUT"
    );
    assert!(writer.manifest_store().has_pending_advisory());
    assert!(writer.open_report().claim_advisory_deferred);
    // An idle flush tick settles it.
    writer.flush(Schema::empty()).await.unwrap();
    assert!(!writer.manifest_store().has_pending_advisory());
    assert_eq!(
        advisory_version(&store, &ns).await,
        writer.manifest_version()
    );

    // NAMIDB_CLAIM_ADVISORY=inline restores the inline PUT.
    drop(writer);
    std::env::set_var("NAMIDB_CLAIM_ADVISORY", "inline");
    let writer = WriterSession::open_with_caches(store.clone(), ns.clone(), caches()).await;
    std::env::remove_var("NAMIDB_CLAIM_ADVISORY");
    let writer = writer.unwrap();
    assert!(!writer.manifest_store().has_pending_advisory());
    assert!(!writer.open_report().claim_advisory_deferred);
    assert_eq!(
        advisory_version(&store, &ns).await,
        writer.manifest_version()
    );
}

// ----- pointer resolve ----------------------------------------------------

/// Requests of a fast load, by kind.
fn summarize(log: &[Op]) -> (usize, usize, usize) {
    let lists = log.iter().filter(|op| matches!(op, Op::List(_))).count();
    let heads = log.iter().filter(|op| matches!(op, Op::Head(_))).count();
    let gets = log.iter().filter(|op| matches!(op, Op::Get(_))).count();
    (lists, heads, gets)
}

#[tokio::test]
async fn the_advisory_resolves_the_current_manifest_in_two_round_trips() {
    let _env = env_lock().await;
    let counting = CountingStore::new();
    let store: Arc<dyn ObjectStore> = counting.clone();
    let ns = paths("fast-resolve");
    seed(&store, &ns, 4, 3).await;
    let manifests = ManifestStore::new(store.clone(), ns.clone());
    // Settle the advisory so it names the current version.
    settle_advisory(&store, &ns).await;
    let truth = manifests.load_current().await.unwrap();
    counting.take_log();

    let (fast, report) = manifests.load_current_fast_reported().await.unwrap();
    let log = counting.take_log();
    assert_eq!(report.route, PointerResolveRoute::Advisory);
    assert_eq!(fast.manifest, truth.manifest);
    assert_eq!(fast.pointer, truth.pointer);
    let (lists, heads, gets) = summarize(&log);
    assert_eq!(lists, 0, "no LIST on the advisory route: {log:?}");
    // current.json, then p<v> and the body, a GET of p<v+1> (absent) and a
    // HEAD of p<v+2> (3.7 lookahead), all in the second round trip.
    assert_eq!((heads, gets), (1, 4), "{log:?}");
    assert_eq!(
        log[0],
        Op::Get(ns.current_pointer().as_ref().to_string()),
        "the advisory is the first (and only dependent) read"
    );

    // The LIST route issues a LIST and more requests for the same result.
    let (listed, report) = manifests.load_current_reported().await.unwrap();
    assert_eq!(report.route, PointerResolveRoute::List);
    assert_eq!(listed.manifest, truth.manifest);
    assert!(summarize(&counting.take_log()).0 >= 1);

    // NAMIDB_POINTER_RESOLVE=list sends the fast load down the LIST route.
    std::env::set_var("NAMIDB_POINTER_RESOLVE", "list");
    let forced = manifests.load_current_fast_reported().await;
    std::env::remove_var("NAMIDB_POINTER_RESOLVE");
    let (forced, report) = forced.unwrap();
    assert_eq!(report.route, PointerResolveRoute::List);
    assert_eq!(forced.manifest, truth.manifest);
}

#[tokio::test]
async fn an_advisory_one_behind_costs_one_more_head() {
    let _env = env_lock().await;
    let counting = CountingStore::new();
    let store: Arc<dyn ObjectStore> = counting.clone();
    let ns = paths("fast-resolve-lag");
    seed(&store, &ns, 0, 3).await;
    let manifests = ManifestStore::new(store.clone(), ns.clone());
    let truth = manifests.load_current().await.unwrap();
    // Every commit defers its advisory: it names the version before current.
    assert_eq!(
        advisory_version(&store, &ns).await + 1,
        truth.manifest.version
    );
    counting.take_log();
    let (fast, report) = manifests.load_current_fast_reported().await.unwrap();
    let log = counting.take_log();
    assert_eq!(report.route, PointerResolveRoute::AdvisoryForward);
    assert_eq!(fast.manifest, truth.manifest);
    let (lists, heads, gets) = summarize(&log);
    assert_eq!(lists, 0, "{log:?}");
    // Round 2 reads p<v+1> (it exists) and probes p<v+2> (the gap) beside
    // p<v> and its body; round 3 reads the body of v+1. No forward walk.
    assert_eq!(heads, 1, "{log:?}");
    assert_eq!(gets, 5, "{log:?}");
    assert_eq!(
        log.iter()
            .filter(|op| **op
                == Op::Get(
                    ns.pointer_version(truth.manifest.version)
                        .as_ref()
                        .to_string()
                ))
            .count(),
        1,
        "the head pointer is read once: {log:?}"
    );
}

/// 3.7: an advisory many versions behind (an idle namespace claimed on
/// every wake whose advisory was never sent) is walked sixteen pointers per
/// round trip, to the version the one-at-a-time walk finds.
#[tokio::test]
async fn an_advisory_far_behind_is_walked_in_batches() {
    let _env = env_lock().await;
    for lag in [2u64, 3, 17, 18, 21, 40] {
        let counting = CountingStore::new();
        let store: Arc<dyn ObjectStore> = counting.clone();
        let ns = paths(&format!("fast-resolve-lag-{lag}"));
        seed(&store, &ns, 0, lag as usize + 1).await;
        let manifests = ManifestStore::new(store.clone(), ns.clone());
        let truth = manifests.load_current().await.unwrap();
        // An advisory naming `current - lag`, as its own commit wrote it.
        let stale_version = truth.pointer.version - lag;
        let stale = store
            .get(&ns.pointer_version(stale_version))
            .await
            .unwrap()
            .bytes()
            .await
            .unwrap();
        store
            .put(&ns.current_pointer(), PutPayload::from(stale))
            .await
            .unwrap();
        counting.take_log();
        let (fast, report) = manifests.load_current_fast_reported().await.unwrap();
        let log = counting.take_log();
        assert_eq!(report.route, PointerResolveRoute::AdvisoryForward);
        assert_eq!(fast.manifest, truth.manifest, "lag {lag}");
        assert_eq!(fast.pointer, truth.pointer, "lag {lag}");
        let (lists, heads, _) = summarize(&log);
        assert_eq!(lists, 0, "{log:?}");
        // HEAD p<v+2>, then batches of 16 from there up to the gap.
        let batches = (lag - 2) / 16 + 1;
        assert_eq!(heads as u64, 1 + 16 * batches, "lag {lag}: {log:?}");
    }
}

#[tokio::test]
async fn a_legacy_namespace_falls_back_to_the_list_route() {
    let _env = env_lock().await;
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let ns = paths("legacy-pointer");
    seed(&store, &ns, 0, 2).await;
    let manifests = ManifestStore::new(store.clone(), ns.clone());
    let truth = manifests.load_current().await.unwrap();
    // Rewrite it into the pre-family layout: current.json is the pointer and
    // there is no pointer family.
    let pointer_bytes = serde_json::to_vec(&truth.pointer).unwrap();
    let mut family = Vec::new();
    {
        use futures::TryStreamExt;
        let mut listed = store.list(Some(&ns.pointer_dir()));
        while let Some(meta) = listed.try_next().await.unwrap() {
            family.push(meta.location);
        }
    }
    for location in family {
        store.delete(&location).await.unwrap();
    }
    store
        .put(&ns.current_pointer(), PutPayload::from(pointer_bytes))
        .await
        .unwrap();
    let (fast, report) = manifests.load_current_fast_reported().await.unwrap();
    assert_eq!(report.route, PointerResolveRoute::Fallback);
    assert_eq!(fast.manifest, truth.manifest);
    // And a writer opens it.
    let writer = WriterSession::open_with_caches(store.clone(), ns.clone(), caches())
        .await
        .unwrap();
    assert_eq!(writer.open_report().route, PointerResolveRoute::Fallback);
    assert_eq!(writer.manifest_version(), truth.manifest.version + 1);
}

#[tokio::test]
async fn an_advisory_naming_a_reclaimed_pointer_falls_back() {
    let _env = env_lock().await;
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let ns = paths("reclaimed-advisory");
    seed(&store, &ns, 0, 3).await;
    let manifests = ManifestStore::new(store.clone(), ns.clone());
    let truth = manifests.load_current().await.unwrap();
    // An advisory naming p0, whose pointer is gone.
    let stale = ManifestPointer {
        version: 0,
        epoch: Epoch::ZERO,
        manifest_path: ns.manifest_version(0).as_ref().to_string(),
    };
    store.delete(&ns.pointer_version(0)).await.unwrap();
    store
        .put(
            &ns.current_pointer(),
            PutPayload::from(serde_json::to_vec(&stale).unwrap()),
        )
        .await
        .unwrap();
    let (fast, report) = manifests.load_current_fast_reported().await.unwrap();
    assert_eq!(report.route, PointerResolveRoute::Fallback);
    assert_eq!(fast.manifest, truth.manifest);
}

#[tokio::test]
async fn an_advisory_whose_body_is_reclaimed_still_resolves_forward() {
    let _env = env_lock().await;
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let ns = paths("reclaimed-advisory-body");
    seed(&store, &ns, 0, 3).await;
    let manifests = ManifestStore::new(store.clone(), ns.clone());
    let truth = manifests.load_current().await.unwrap();
    let lagging = advisory_version(&store, &ns).await;
    assert!(lagging < truth.manifest.version);
    // The janitor may reclaim a body below the horizon while the advisory
    // keeps its pointer.
    store.delete(&ns.manifest_version(lagging)).await.unwrap();
    let (fast, report) = manifests.load_current_fast_reported().await.unwrap();
    assert_eq!(report.route, PointerResolveRoute::AdvisoryForward);
    assert_eq!(fast.manifest, truth.manifest);
}

// ----- open without bootstrap ---------------------------------------------

#[tokio::test]
async fn open_if_exists_on_a_missing_namespace_writes_nothing() {
    let counting = CountingStore::new();
    let store: Arc<dyn ObjectStore> = counting.clone();
    let ns = paths("missing");
    assert!(
        WriterSession::open_if_exists(store.clone(), ns.clone(), caches())
            .await
            .unwrap()
            .is_none()
    );
    assert!(WriterSession::open_prepared(
        store.clone(),
        ns.clone(),
        caches(),
        Default::default(),
        OpenBootstrap::Never,
    )
    .await
    .unwrap()
    .is_none());
    let log = counting.take_log();
    assert!(
        !log.iter().any(|op| matches!(op, Op::Put(_))),
        "an open of a missing namespace must not write: {log:?}"
    );
    let mut objects = store.list(None);
    use futures::StreamExt;
    assert!(objects.next().await.is_none(), "the store stays empty");
}

#[tokio::test]
async fn open_if_exists_opens_and_claims_an_existing_namespace() {
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let ns = paths("exists");
    seed(&store, &ns, 2, 2).await;
    let before = ManifestStore::new(store.clone(), ns.clone())
        .load_current()
        .await
        .unwrap();
    let writer = WriterSession::open_if_exists(store.clone(), ns.clone(), caches())
        .await
        .unwrap()
        .expect("an existing namespace opens");
    assert!(writer.is_claimed());
    assert_eq!(writer.manifest_version(), before.manifest.version + 1);
    assert_eq!(keys(&writer).await.len(), 4);
}

// ----- deferred claim -------------------------------------------------------

async fn prepare(store: &Arc<dyn ObjectStore>, ns: &NamespacePaths) -> WriterSession {
    WriterSession::open_prepared(
        store.clone(),
        ns.clone(),
        caches(),
        Default::default(),
        OpenBootstrap::Create,
    )
    .await
    .unwrap()
    .expect("prepared")
}

#[tokio::test]
async fn reads_are_served_before_the_claim_with_the_wal_tail_visible() {
    let counting = CountingStore::new();
    let store: Arc<dyn ObjectStore> = counting.clone();
    let ns = paths("read-before-claim");
    seed(&store, &ns, 3, 2).await;
    let loaded = ManifestStore::new(store.clone(), ns.clone())
        .load_current()
        .await
        .unwrap();
    counting.take_log();
    let pointer_puts_before = counting.pointer_puts.load(Ordering::SeqCst);
    counting.hold_pointers();

    let mut session = tokio::time::timeout(Duration::from_secs(10), prepare(&store, &ns))
        .await
        .expect("the open must not wait for the claim");
    assert!(!session.is_claimed());
    assert_eq!(
        counting.pointer_puts.load(Ordering::SeqCst),
        pointer_puts_before
    );
    let log = counting.take_log();
    assert!(
        !log.iter().any(|op| matches!(op, Op::Put(_))),
        "a prepared open writes nothing: {log:?}"
    );
    assert!(
        !log.iter().any(|op| matches!(op, Op::List(_))),
        "a prepared open lists nothing: {log:?}"
    );
    // Flushed rows and the WAL tail are both visible before the claim.
    assert_eq!(
        keys(&session).await,
        vec!["f0", "f1", "f2", "t0", "t1"]
            .into_iter()
            .map(String::from)
            .collect::<Vec<_>>()
    );
    assert_eq!(session.manifest_version(), loaded.manifest.version);
    assert!(session.open_report().deferred_claim);

    // Staging is refused until the claim.
    assert!(session
        .upsert_node("Doc", NodeId::new(), &doc("x"))
        .is_err());

    // The claim waits on the held pointer create; release it.
    let claim = tokio::spawn(async move {
        session.complete_claim().await.unwrap();
        session
    });
    tokio::time::sleep(Duration::from_millis(50)).await;
    assert!(!claim.is_finished());
    counting.release_pointers();
    let mut session = claim.await.unwrap();
    assert!(session.is_claimed());
    assert_eq!(session.manifest_version(), loaded.manifest.version + 1);
    assert_eq!(
        session.current_manifest().epoch,
        loaded.manifest.epoch.next()
    );
    assert_eq!(keys(&session).await.len(), 5);
    let report = *session.open_report();
    assert!(report.total >= report.ready);
    assert_eq!(report.claim_rounds, 1);

    // Writes work after the claim, and continue the WAL past every segment.
    session
        .upsert_node("Doc", NodeId::new(), &doc("w"))
        .unwrap();
    session.commit_batch().await.unwrap();
    assert_eq!(keys(&session).await.len(), 6);
    drop(session);
    let reopened = WriterSession::open_with_caches(store.clone(), ns.clone(), caches())
        .await
        .unwrap();
    assert_eq!(keys(&reopened).await.len(), 6);
}

/// 3.6 gatefix2 (C1/F3): a manifest body one version past the current
/// pointer is an interrupted commit the claim may adopt. A deferred-claim
/// open must not serve reads that omit it (a client reading "absent" and
/// retrying would apply it twice), so it claims inline, adopting first.
#[tokio::test]
async fn a_prepared_open_over_an_orphan_body_claims_before_serving() {
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let ns = paths("prepared-orphan");
    seed(&store, &ns, 1, 1).await;
    let loaded = ManifestStore::new(store.clone(), ns.clone())
        .load_current()
        .await
        .unwrap();
    let orphan = loaded.manifest.next_version(uuid::Uuid::now_v7());
    store
        .put_opts(
            &ns.manifest_version(orphan.version),
            PutPayload::from(serde_json::to_vec(&orphan).unwrap()),
            PutOptions::from(object_store::PutMode::Create),
        )
        .await
        .unwrap();
    let session = prepare(&store, &ns).await;
    assert!(
        session.is_claimed(),
        "an orphan body is adopted before reads"
    );
    // The orphan became the current version and the claim landed on it.
    assert_eq!(session.manifest_version(), orphan.version + 1);
    assert!(store
        .head(&ns.pointer_version(orphan.version))
        .await
        .is_ok());
    assert_eq!(keys(&session).await.len(), 2);

    // Without an orphan the open stays deferred.
    let ns2 = paths("prepared-no-orphan");
    seed(&store, &ns2, 1, 1).await;
    assert!(!prepare(&store, &ns2).await.is_claimed());
}

#[tokio::test]
async fn a_write_on_a_pending_session_claims_first() {
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let ns = paths("write-claims");
    seed(&store, &ns, 0, 1).await;
    let mut session = prepare(&store, &ns).await;
    let loaded_version = session.manifest_version();
    // Any mutating async entry point claims first.
    session.flush(Schema::empty()).await.unwrap();
    assert!(session.is_claimed());
    assert!(session.manifest_version() > loaded_version);
    session
        .upsert_node("Doc", NodeId::new(), &doc("b"))
        .unwrap();
    session.commit_batch().await.unwrap();
    assert_eq!(keys(&session).await.len(), 2);
}

#[tokio::test]
async fn every_mutating_entry_point_claims_a_pending_session() {
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let ns = paths("entry-points");
    seed(&store, &ns, 2, 0).await;
    type Step = for<'a> fn(
        &'a mut WriterSession,
    ) -> std::pin::Pin<
        Box<dyn std::future::Future<Output = namidb_storage::Result<()>> + 'a>,
    >;
    let steps: Vec<(&str, Step)> = vec![
        ("commit_batch", |w| {
            Box::pin(async move { w.commit_batch().await.map(|_| ()) })
        }),
        ("write_memtable_snapshot_now", |w| {
            Box::pin(async move { w.write_memtable_snapshot_now().await })
        }),
        ("maybe_flush", |w| {
            Box::pin(async move { w.maybe_flush(0).await.map(|_| ()) })
        }),
        ("try_flush", |w| {
            Box::pin(async move { w.try_flush(Schema::empty()).await.map(|_| ()) })
        }),
        ("begin_background_flush", |w| {
            Box::pin(async move { w.begin_background_flush().await.map(|_| ()) })
        }),
        ("compact_l0", |w| {
            Box::pin(async move { w.compact_l0(&Schema::empty()).await.map(|_| ()) })
        }),
        ("start_idle_search_generations", |w| {
            Box::pin(async move { w.start_idle_search_generations().await.map(|_| ()) })
        }),
        ("create_property_index", |w| {
            Box::pin(async move { w.create_property_index("Doc", "key").await.map(|_| ()) })
        }),
        ("drop_vector_index", |w| {
            Box::pin(async move { w.drop_vector_index("none", true).await.map(|_| ()) })
        }),
        ("drop_text_index", |w| {
            Box::pin(async move { w.drop_text_index("none", true).await.map(|_| ()) })
        }),
    ];
    for (name, step) in steps {
        let mut session = prepare(&store, &ns).await;
        let loaded = session.current_manifest().clone();
        assert!(!session.is_claimed(), "{name}");
        // The step may succeed or refuse for its own reasons; what matters is
        // that it never ran on the unclaimed session.
        let _ = step(&mut session).await;
        assert!(session.is_claimed(), "{name} must claim first");
        assert!(
            session.current_manifest().epoch > loaded.epoch,
            "{name} ran under the claimed epoch"
        );
    }
}

#[tokio::test]
async fn a_claim_over_a_concurrent_commit_moves_the_session_forward() {
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let ns = paths("claim-over-commit");
    seed(&store, &ns, 2, 1).await;
    // The current writer, still alive, commits between our load and our
    // claim (same epoch: our claim loses a CAS round and lands on top).
    let mut holder = WriterSession::open_with_caches(store.clone(), ns.clone(), caches())
        .await
        .unwrap();
    let mut session = prepare(&store, &ns).await;
    let loaded_version = session.manifest_version();
    assert_eq!(keys(&session).await.len(), 3);
    let generation_before = session.property_index_cache().generation();
    holder
        .upsert_node("Doc", NodeId::new(), &doc("holder"))
        .unwrap();
    holder.commit_batch().await.unwrap();
    session.complete_claim().await.unwrap();
    assert_eq!(session.manifest_version(), loaded_version + 2);
    // The peer's committed row is part of the claimed session.
    assert_eq!(keys(&session).await.len(), 4);
    assert!(session.property_index_cache().generation() > generation_before);
    session
        .upsert_node("Doc", NodeId::new(), &doc("ours"))
        .unwrap();
    session.commit_batch().await.unwrap();
    assert_eq!(keys(&session).await.len(), 5);
}

#[tokio::test]
async fn a_claim_over_a_concurrent_claim_is_fenced_and_stays_pending() {
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let ns = paths("claim-over-claim");
    seed(&store, &ns, 0, 1).await;
    let mut session = prepare(&store, &ns).await;
    // A peer claims between our load and our claim: as for an inline claim
    // whose base went stale under a newer epoch, ours steps aside.
    let _peer = WriterSession::open_with_caches(store.clone(), ns.clone(), caches())
        .await
        .unwrap();
    let error = session.complete_claim().await.unwrap_err();
    assert!(
        matches!(error, namidb_storage::Error::Fenced { .. }),
        "{error:?}"
    );
    assert!(!session.is_claimed());
    assert!(session
        .upsert_node("Doc", NodeId::new(), &doc("x"))
        .is_err());
}

#[tokio::test]
async fn a_fenced_or_abandoned_claim_refuses_mutations_and_reopen() {
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let ns = paths("abandoned-claim");
    seed(&store, &ns, 0, 1).await;
    let mut session = prepare(&store, &ns).await;
    session.abandon_claim();
    assert!(!session.is_claimed());
    assert!(session.commit_batch().await.is_err());
    assert!(session.complete_claim().await.is_err());
    assert!(session.reopen().await.is_err());
    assert!(session
        .upsert_node("Doc", NodeId::new(), &doc("x"))
        .is_err());
    // It still serves its snapshot.
    assert_eq!(keys(&session).await.len(), 1);
    // Nothing was claimed: the store still names the seeded version.
    let durable = ManifestStore::new(store.clone(), ns.clone())
        .load_current()
        .await
        .unwrap();
    assert_eq!(durable.manifest.version, session.manifest_version());
}

#[tokio::test]
async fn a_failed_claim_can_be_retried_and_keeps_its_writer_id() {
    let counting = CountingStore::new();
    let store: Arc<dyn ObjectStore> = counting.clone();
    let ns = paths("claim-retry");
    seed(&store, &ns, 0, 1).await;
    let mut session = prepare(&store, &ns).await;
    // The first attempt's pointer create lands but reports a competitor; the
    // claim recognises itself, so even this path succeeds on the first call.
    counting
        .lose_next_pointer_response
        .store(true, Ordering::SeqCst);
    session.complete_claim().await.unwrap();
    let writer_id = session.current_manifest().writer_id;
    session
        .upsert_node("Doc", NodeId::new(), &doc("x"))
        .unwrap();
    session.commit_batch().await.unwrap();
    assert_eq!(session.current_manifest().writer_id, writer_id);
}

#[tokio::test]
async fn generations_stay_above_an_older_session_of_the_same_process() {
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let ns = paths("generation-floor");
    let mut first = WriterSession::open_with_caches(store.clone(), ns.clone(), caches())
        .await
        .unwrap();
    for i in 0..5 {
        first
            .upsert_node("Doc", NodeId::new(), &doc(&format!("{i}")))
            .unwrap();
        first.commit_batch().await.unwrap();
    }
    let old_generation = first.property_index_cache().generation();
    drop(first);
    let session = prepare(&store, &ns).await;
    assert!(
        session.property_index_cache().generation() > old_generation,
        "a prepared session's node generation must be above the previous \
         incarnation's ({} vs {old_generation})",
        session.property_index_cache().generation()
    );
}

#[tokio::test]
async fn deferred_and_inline_claims_serve_identical_sessions() {
    // Differential: the same durable state opened through the inline claim
    // and through prepare + claim yields the same rows, version, WAL
    // continuation and next commit.
    for (flushed, tail) in [(0, 0), (0, 3), (5, 0), (5, 4)] {
        let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let ns_inline = paths(&format!("diff-inline-{flushed}-{tail}"));
        let ns_deferred = paths(&format!("diff-deferred-{flushed}-{tail}"));
        seed(&store, &ns_inline, flushed, tail).await;
        seed(&store, &ns_deferred, flushed, tail).await;
        let mut inline = WriterSession::open_with_caches(store.clone(), ns_inline, caches())
            .await
            .unwrap();
        let mut deferred = prepare(&store, &ns_deferred).await;
        deferred.complete_claim().await.unwrap();
        assert_eq!(keys(&inline).await, keys(&deferred).await);
        assert_eq!(inline.manifest_version(), deferred.manifest_version());
        assert_eq!(inline.next_lsn(), deferred.next_lsn());
        assert_eq!(
            inline.property_index_cache().generation(),
            deferred.property_index_cache().generation()
        );
        for session in [&mut inline, &mut deferred] {
            session
                .upsert_node("Doc", NodeId::new(), &doc("new"))
                .unwrap();
            session.commit_batch().await.unwrap();
        }
        assert_eq!(keys(&inline).await, keys(&deferred).await);
        assert_eq!(inline.manifest_version(), deferred.manifest_version());
    }
}

// ----- latency bench (ignored; run with --ignored --nocapture) -------------

/// Adds a fixed round-trip time to every request, like a remote store.
#[derive(Debug)]
struct LatencyStore {
    inner: Arc<dyn ObjectStore>,
    rtt: Duration,
    on: AtomicBool,
}

impl fmt::Display for LatencyStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "LatencyStore")
    }
}

impl LatencyStore {
    async fn wait(&self) {
        if self.on.load(Ordering::SeqCst) {
            tokio::time::sleep(self.rtt).await;
        }
    }
}

#[async_trait::async_trait]
impl ObjectStore for LatencyStore {
    async fn put_opts(
        &self,
        location: &Path,
        payload: PutPayload,
        opts: PutOptions,
    ) -> object_store::Result<PutResult> {
        self.wait().await;
        self.inner.put_opts(location, payload, opts).await
    }

    async fn put_multipart_opts(
        &self,
        location: &Path,
        opts: PutMultipartOptions,
    ) -> object_store::Result<Box<dyn MultipartUpload>> {
        self.wait().await;
        self.inner.put_multipart_opts(location, opts).await
    }

    async fn get_opts(
        &self,
        location: &Path,
        options: GetOptions,
    ) -> object_store::Result<GetResult> {
        self.wait().await;
        self.inner.get_opts(location, options).await
    }

    fn delete_stream(
        &self,
        locations: BoxStream<'static, object_store::Result<Path>>,
    ) -> BoxStream<'static, object_store::Result<Path>> {
        self.inner.delete_stream(locations)
    }

    fn list(&self, prefix: Option<&Path>) -> BoxStream<'static, object_store::Result<ObjectMeta>> {
        use futures::StreamExt;
        let inner = self.inner.list(prefix);
        if !self.on.load(Ordering::SeqCst) {
            return inner;
        }
        let rtt = self.rtt;
        futures::stream::once(async move {
            tokio::time::sleep(rtt).await;
            inner
        })
        .flatten()
        .boxed()
    }

    async fn list_with_delimiter(&self, prefix: Option<&Path>) -> object_store::Result<ListResult> {
        self.wait().await;
        self.inner.list_with_delimiter(prefix).await
    }

    async fn copy_opts(
        &self,
        from: &Path,
        to: &Path,
        options: CopyOptions,
    ) -> object_store::Result<()> {
        self.wait().await;
        self.inner.copy_opts(from, to, options).await
    }
}

#[tokio::test]
#[ignore = "latency bench; run explicitly"]
async fn open_latency_bench_at_60ms_rtt() {
    let _env = env_lock().await;
    let rtt_ms: u64 = std::env::var("OPEN_BENCH_RTT_MS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(60);
    let latency = Arc::new(LatencyStore {
        inner: Arc::new(InMemory::new()),
        rtt: Duration::from_millis(rtt_ms),
        on: AtomicBool::new(false),
    });
    let store: Arc<dyn ObjectStore> = latency.clone();
    let ns = paths("open-bench");
    // A namespace with flushed SSTs, a WAL tail and a retained pointer family.
    seed(&store, &ns, 200, 6).await;
    {
        let mut writer = WriterSession::open_with_caches(store.clone(), ns.clone(), caches())
            .await
            .unwrap();
        for i in 0..40 {
            writer
                .upsert_node("Doc", NodeId::new(), &doc(&format!("x{i}")))
                .unwrap();
            writer.commit_batch().await.unwrap();
        }
    }
    latency.on.store(true, Ordering::SeqCst);
    let rounds = 5;
    let mut rows = Vec::new();
    for (label, list, inline_advisory, deferred) in [
        (
            "3.5.4 open (LIST resolve, inline claim + advisory)",
            true,
            true,
            false,
        ),
        ("open, LIST resolve, deferred advisory", true, false, false),
        (
            "open, advisory resolve, deferred advisory",
            false,
            false,
            false,
        ),
        (
            "prepared (reads before claim), advisory resolve",
            false,
            false,
            true,
        ),
    ] {
        let mut ready = Vec::new();
        let mut total = Vec::new();
        for _ in 0..rounds {
            if list {
                std::env::set_var("NAMIDB_POINTER_RESOLVE", "list");
            }
            if inline_advisory {
                std::env::set_var("NAMIDB_CLAIM_ADVISORY", "inline");
            }
            let started = std::time::Instant::now();
            let mut session = if deferred {
                prepare(&store, &ns).await
            } else {
                WriterSession::open_with_caches(store.clone(), ns.clone(), caches())
                    .await
                    .unwrap()
            };
            let ready_at = started.elapsed();
            session.complete_claim().await.unwrap();
            let total_at = started.elapsed();
            std::env::remove_var("NAMIDB_POINTER_RESOLVE");
            std::env::remove_var("NAMIDB_CLAIM_ADVISORY");
            // Settle the advisory like a flush tick would, so every round
            // starts from the same shape.
            session.flush(Schema::empty()).await.unwrap();
            ready.push(ready_at.as_secs_f64() * 1000.0);
            total.push(total_at.as_secs_f64() * 1000.0);
        }
        ready.sort_by(f64::total_cmp);
        total.sort_by(f64::total_cmp);
        rows.push(format!(
            "{label}: ready p50 {:.0} ms (min {:.0}, max {:.0}); claimed p50 {:.0} ms",
            ready[rounds / 2],
            ready[0],
            ready[rounds - 1],
            total[rounds / 2]
        ));
    }
    println!("open latency at {rtt_ms} ms per request, {rounds} rounds:");
    for row in rows {
        println!("  {row}");
    }
}
