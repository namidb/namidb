//! 3.6 S1 (writer diet and outcome classification).
//!
//! - The committed manifest is shared, never deep-copied, by a fork, a
//!   snapshot and an installed commit; a new version never mutates its base;
//!   the superseded manifest is dropped off the writer's thread.
//! - A commit whose pointer a peer's stall repair published (exact bytes) is
//!   a success; an ambiguous answer after its WAL segment and body landed is
//!   indeterminate; a version another commit owns stays a plain loss.
//! - The happy path still makes 4 PUTs in 2 dependent rounds and no read.

use std::collections::BTreeMap;
use std::fmt;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use futures::stream::BoxStream;
use namidb_core::id::{NamespaceId, NodeId};
use namidb_core::value::Value as CoreValue;
use namidb_storage::manifest::{ManifestPointer, ManifestStore};
use namidb_storage::{Error, NamespacePaths, NodeWriteRecord, WriterSession};
use object_store::memory::InMemory;
use object_store::path::Path;
use object_store::{
    CopyOptions, GetOptions, GetResult, ListResult, MultipartUpload, ObjectMeta, ObjectStore,
    PutMode, PutMultipartOptions, PutOptions, PutPayload, PutResult,
};

/// One recorded request: kind, path, and the global sequence numbers at its
/// start and end (to tell dependent rounds from overlapping ones).
#[derive(Clone, Debug)]
struct Request {
    op: &'static str,
    path: String,
    start: u64,
    end: u64,
}

/// Records requests while `recording`, can hold the first PUT to one path
/// until released, and can fail every GET of a path.
#[derive(Debug)]
struct FaultStore {
    inner: InMemory,
    recording: AtomicBool,
    log: Mutex<Vec<Request>>,
    clock: AtomicU64,
    hold: Mutex<Option<String>>,
    held: tokio::sync::Notify,
    is_held: AtomicBool,
    release: tokio::sync::Notify,
    released: AtomicBool,
    fail_gets: Mutex<Option<String>>,
}

impl FaultStore {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            inner: InMemory::new(),
            recording: AtomicBool::new(false),
            log: Mutex::new(Vec::new()),
            clock: AtomicU64::new(0),
            hold: Mutex::new(None),
            held: tokio::sync::Notify::new(),
            is_held: AtomicBool::new(false),
            release: tokio::sync::Notify::new(),
            released: AtomicBool::new(false),
            fail_gets: Mutex::new(None),
        })
    }

    fn start(&self) {
        self.log.lock().unwrap().clear();
        self.recording.store(true, Ordering::SeqCst);
    }

    fn stop(&self) -> Vec<Request> {
        self.recording.store(false, Ordering::SeqCst);
        std::mem::take(&mut *self.log.lock().unwrap())
    }

    fn hold_first_put(&self, path: &Path) {
        self.released.store(false, Ordering::SeqCst);
        self.is_held.store(false, Ordering::SeqCst);
        *self.hold.lock().unwrap() = Some(path.as_ref().to_string());
    }

    async fn wait_held(&self) {
        loop {
            let held = self.held.notified();
            if self.is_held.load(Ordering::SeqCst) {
                return;
            }
            held.await;
        }
    }

    fn release_held(&self) {
        self.released.store(true, Ordering::SeqCst);
        self.release.notify_waiters();
    }

    fn fail_gets_of(&self, path: Option<&Path>) {
        *self.fail_gets.lock().unwrap() = path.map(|p| p.as_ref().to_string());
    }

    async fn around<T>(
        &self,
        op: &'static str,
        path: &Path,
        call: impl std::future::Future<Output = T>,
    ) -> T {
        let start = self.clock.fetch_add(1, Ordering::SeqCst);
        if self.recording.load(Ordering::SeqCst) {
            // A remote store's latency, so overlapping requests overlap.
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        let out = call.await;
        let end = self.clock.fetch_add(1, Ordering::SeqCst);
        if self.recording.load(Ordering::SeqCst) {
            self.log.lock().unwrap().push(Request {
                op,
                path: path.as_ref().to_string(),
                start,
                end,
            });
        }
        out
    }
}

impl fmt::Display for FaultStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "FaultStore")
    }
}

fn injected() -> object_store::Error {
    object_store::Error::Generic {
        store: "FaultStore",
        source: "injected transport failure".into(),
    }
}

#[async_trait::async_trait]
impl ObjectStore for FaultStore {
    async fn put_opts(
        &self,
        location: &Path,
        payload: PutPayload,
        opts: PutOptions,
    ) -> object_store::Result<PutResult> {
        let hold = {
            let mut hold = self.hold.lock().unwrap();
            if hold.as_deref() == Some(location.as_ref()) {
                hold.take()
            } else {
                None
            }
        };
        if hold.is_some() {
            self.is_held.store(true, Ordering::SeqCst);
            self.held.notify_waiters();
            loop {
                let release = self.release.notified();
                if self.released.load(Ordering::SeqCst) {
                    break;
                }
                release.await;
            }
        }
        self.around(
            "PUT",
            location,
            self.inner.put_opts(location, payload, opts),
        )
        .await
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
        let op = if options.head { "HEAD" } else { "GET" };
        if !options.head && self.fail_gets.lock().unwrap().as_deref() == Some(location.as_ref()) {
            return self.around(op, location, async { Err(injected()) }).await;
        }
        self.around(op, location, self.inner.get_opts(location, options))
            .await
    }

    fn delete_stream(
        &self,
        locations: BoxStream<'static, object_store::Result<Path>>,
    ) -> BoxStream<'static, object_store::Result<Path>> {
        if self.recording.load(Ordering::SeqCst) {
            self.log.lock().unwrap().push(Request {
                op: "DELETE",
                path: String::new(),
                start: 0,
                end: 0,
            });
        }
        self.inner.delete_stream(locations)
    }

    fn list(&self, prefix: Option<&Path>) -> BoxStream<'static, object_store::Result<ObjectMeta>> {
        if self.recording.load(Ordering::SeqCst) {
            self.log.lock().unwrap().push(Request {
                op: "LIST",
                path: prefix.map(|p| p.as_ref().to_string()).unwrap_or_default(),
                start: 0,
                end: 0,
            });
        }
        self.inner.list(prefix)
    }

    async fn list_with_delimiter(&self, prefix: Option<&Path>) -> object_store::Result<ListResult> {
        if self.recording.load(Ordering::SeqCst) {
            self.log.lock().unwrap().push(Request {
                op: "LIST",
                path: prefix.map(|p| p.as_ref().to_string()).unwrap_or_default(),
                start: 0,
                end: 0,
            });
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

async fn open_with_rows(store: &Arc<FaultStore>, ns: &NamespacePaths) -> WriterSession {
    let dyn_store = store.clone() as Arc<dyn ObjectStore>;
    let mut writer = WriterSession::open(dyn_store, ns.clone()).await.unwrap();
    for i in 0..3 {
        writer
            .upsert_node("Doc", NodeId::new(), &doc(&format!("seed-{i}")))
            .unwrap();
        writer.commit_batch().await.unwrap();
    }
    writer
}

fn body_hash(manifest: &namidb_storage::manifest::Manifest) -> u64 {
    xxhash_rust::xxh3::xxh3_64(&serde_json::to_vec(manifest).unwrap())
}

// ─── (a) Arc manifest ─────────────────────────────────────────────────────

#[tokio::test]
async fn a_fork_a_snapshot_and_an_overlay_share_the_committed_manifest() {
    let store = FaultStore::new();
    let ns = paths("s1-share");
    let mut writer = open_with_rows(&store, &ns).await;
    // Something staged (the group commit's usual state when a fork starts).
    writer
        .upsert_node("Doc", NodeId::new(), &doc("staged"))
        .unwrap();

    let fork = writer.fork_for_concurrent_write().unwrap();
    assert!(
        fork.current_loaded()
            .shares_manifest_with(writer.current_loaded()),
        "a fork deep-copied the committed manifest"
    );
    assert!(Arc::ptr_eq(
        &fork.current_loaded().manifest,
        &writer.current_loaded().manifest
    ));
    {
        let snapshot = writer.snapshot();
        assert!(snapshot
            .manifest()
            .shares_manifest_with(writer.current_loaded()));
    }
    {
        // Staged rows whose labels the committed manifest already knows:
        // the read-your-own-writes overlay shares it too.
        let overlay = fork.overlay_snapshot();
        assert!(overlay
            .manifest()
            .shares_manifest_with(writer.current_loaded()));
    }
    let owned = writer.owned_snapshot();
    assert!(owned
        .manifest()
        .shares_manifest_with(writer.current_loaded()));
    drop(fork);

    // A label interned since the last commit needs its own copy, and only
    // the overlay gets it.
    writer
        .upsert_node("Fresh", NodeId::new(), &doc("fresh"))
        .unwrap();
    let overlay = writer.overlay_snapshot();
    assert!(!Arc::ptr_eq(
        &overlay.manifest().manifest,
        &writer.current_loaded().manifest
    ));
    assert!(overlay.manifest().manifest.label_dict.id("Fresh").is_some());
    assert!(writer
        .current_loaded()
        .manifest
        .label_dict
        .id("Fresh")
        .is_none());
}

#[tokio::test]
async fn a_new_version_never_mutates_its_base_and_install_shares_it() {
    let store = FaultStore::new();
    let ns = paths("s1-base");
    let mut writer = open_with_rows(&store, &ns).await;
    let base = writer.current_loaded().clone();
    let before = body_hash(&base.manifest);
    let version = base.manifest.version;

    writer
        .upsert_node("Doc", NodeId::new(), &doc("next"))
        .unwrap();
    writer.commit_batch().await.unwrap();

    assert_eq!(writer.manifest_version(), version + 1);
    assert_eq!(base.manifest.version, version);
    assert_eq!(
        body_hash(&base.manifest),
        before,
        "the commit changed the manifest it was built on"
    );
    assert!(!Arc::ptr_eq(
        &base.manifest,
        &writer.current_loaded().manifest
    ));
    // The installed manifest is the one the commit built and the snapshot
    // publishes, not a copy of it.
    let snapshot = writer.owned_snapshot();
    assert!(snapshot
        .manifest()
        .shares_manifest_with(writer.current_loaded()));
}

#[tokio::test]
async fn the_superseded_manifest_is_dropped_off_the_writer_thread() {
    let store = FaultStore::new();
    let ns = paths("s1-drop");
    let mut writer = open_with_rows(&store, &ns).await;
    let weak = Arc::downgrade(&writer.current_loaded().manifest);
    let (deferred_before, inline_before, _) = namidb_storage::deferred_drop::stats();

    writer
        .upsert_node("Doc", NodeId::new(), &doc("next"))
        .unwrap();
    writer.commit_batch().await.unwrap();

    let (deferred_after, inline_after, _) = namidb_storage::deferred_drop::stats();
    assert!(
        deferred_after > deferred_before,
        "install handed nothing to the drop thread"
    );
    assert_eq!(
        inline_after, inline_before,
        "a superseded manifest was dropped on the writer's thread"
    );
    // The drop thread releases it.
    let deadline = std::time::Instant::now() + Duration::from_secs(10);
    while weak.upgrade().is_some() {
        assert!(std::time::Instant::now() < deadline, "never dropped");
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
}

// ─── (b) outcome classification ───────────────────────────────────────────

/// Writer A lands its WAL segment and body for `v+1`; its pointer create is
/// held. Peer B claims the namespace: the stall repair adopts A's orphan
/// (publishing A's exact pointer bytes) and B claims `v+2`. A's create then
/// meets `AlreadyExists`. Returns A's result, A and the store.
async fn peer_repairs_between_rounds(
    name: &str,
    fail_pointer_get: bool,
) -> (
    Result<namidb_storage::CommitOutcome, Error>,
    WriterSession,
    Arc<FaultStore>,
    NamespacePaths,
    NodeId,
    u64,
) {
    let store = FaultStore::new();
    let ns = paths(name);
    let mut writer = open_with_rows(&store, &ns).await;
    let version = writer.manifest_version() + 1;
    let pointer = ns.pointer_version(version);
    let id = NodeId::new();
    writer.upsert_node("Doc", id, &doc("a")).unwrap();
    store.hold_first_put(&pointer);
    let commit = tokio::spawn(async move {
        let outcome = writer.commit_batch().await;
        (outcome, writer)
    });
    tokio::time::timeout(Duration::from_secs(10), store.wait_held())
        .await
        .expect("A reached its pointer create");

    let peer = ManifestStore::new(store.clone() as Arc<dyn ObjectStore>, ns.clone());
    let (claimed, _fence) = tokio::time::timeout(Duration::from_secs(30), peer.claim_writer())
        .await
        .expect("the peer claim finished")
        .expect("the peer claimed");
    assert_eq!(
        claimed.manifest.version,
        version + 1,
        "B claimed over A's adopted commit"
    );

    if fail_pointer_get {
        store.fail_gets_of(Some(&pointer));
    }
    store.release_held();
    let (outcome, writer) = tokio::time::timeout(Duration::from_secs(10), commit)
        .await
        .expect("A answered")
        .unwrap();
    store.fail_gets_of(None);
    (outcome, writer, store, ns, id, version)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_commit_a_peer_repair_published_is_a_success() {
    let (outcome, mut writer, store, ns, id, version) =
        peer_repairs_between_rounds("s1-adopted", false).await;
    outcome.expect("a commit a peer published with our exact bytes is committed");
    assert_eq!(writer.manifest_version(), version);
    assert!(!writer.is_poisoned());

    // Durable: a fresh session (over B's claim) reads it.
    let reader = WriterSession::open(store.clone() as Arc<dyn ObjectStore>, ns.clone())
        .await
        .unwrap();
    assert!(reader
        .snapshot()
        .lookup_node("Doc", id)
        .await
        .unwrap()
        .is_some());
    drop(reader);

    // The next commit of A meets the newer epoch: a fence, as before.
    writer
        .upsert_node("Doc", NodeId::new(), &doc("after"))
        .unwrap();
    let err = writer.commit_batch().await.unwrap_err();
    assert!(err.requires_writer_reopen(), "{err:?}");
    assert!(!err.is_commit_outcome_unknown(), "{err:?}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_unreadable_pointer_after_a_lost_create_is_indeterminate() {
    let (outcome, writer, store, ns, id, _) = peer_repairs_between_rounds("s1-unknown", true).await;
    let err = outcome.expect_err("the outcome could not be proven");
    assert!(
        err.is_commit_outcome_unknown(),
        "an ambiguous answer after R1 was reported as {err:?}"
    );
    assert!(err.to_string().contains("indeterminate"), "{err}");
    assert!(
        writer.is_poisoned(),
        "an unknown outcome must poison the session"
    );
    // It was in fact durable: never a retry-safe failure.
    let reader = WriterSession::open(store.clone() as Arc<dyn ObjectStore>, ns)
        .await
        .unwrap();
    assert!(reader
        .snapshot()
        .lookup_node("Doc", id)
        .await
        .unwrap()
        .is_some());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_version_another_writer_owns_stays_a_plain_loss() {
    // B's claim body takes `v+1` before A's commit: A's body create loses to
    // another writer id, which is definitive (and retry-safe).
    let store = FaultStore::new();
    let ns = paths("s1-lost");
    let mut writer = open_with_rows(&store, &ns).await;
    let peer = ManifestStore::new(store.clone() as Arc<dyn ObjectStore>, ns.clone());
    peer.claim_writer().await.unwrap();
    writer
        .upsert_node("Doc", NodeId::new(), &doc("late"))
        .unwrap();
    let err = writer.commit_batch().await.unwrap_err();
    assert!(
        matches!(err, Error::Fenced { .. } | Error::ManifestCommitCas { .. }),
        "{err:?}"
    );
    assert!(!err.is_commit_outcome_unknown());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_pointer_naming_another_body_after_our_first_round_is_a_cas_loss() {
    // A's WAL segment and body land; before its pointer create, a pointer
    // for `v+1` naming ANOTHER body appears. Nothing can publish A's body
    // any more: a definitive CAS loss, not an unknown outcome.
    let store = FaultStore::new();
    let ns = paths("s1-other-body");
    let mut writer = open_with_rows(&store, &ns).await;
    let version = writer.manifest_version() + 1;
    let pointer = ns.pointer_version(version);
    writer.upsert_node("Doc", NodeId::new(), &doc("a")).unwrap();
    store.hold_first_put(&pointer);
    let commit = tokio::spawn(async move {
        let outcome = writer.commit_batch().await;
        (outcome, writer)
    });
    store.wait_held().await;
    let epoch = {
        let manifests = ManifestStore::new(store.clone() as Arc<dyn ObjectStore>, ns.clone());
        manifests.load_current().await.unwrap().manifest.epoch
    };
    let foreign = ManifestPointer {
        version,
        epoch,
        manifest_path: format!("{}/manifest/elsewhere.json", ns.namespace_prefix().as_ref()),
    };
    store
        .put_opts(
            &pointer,
            PutPayload::from(serde_json::to_vec(&foreign).unwrap()),
            PutOptions::from(PutMode::Create),
        )
        .await
        .unwrap();
    store.release_held();
    let (outcome, writer) = commit.await.unwrap();
    let err = outcome.unwrap_err();
    assert!(matches!(err, Error::ManifestCommitCas { .. }), "{err:?}");
    assert!(!writer.is_poisoned());
}

// ─── (d) request counts ───────────────────────────────────────────────────

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_small_commit_makes_four_puts_in_two_rounds_and_no_read() {
    let store = FaultStore::new();
    let ns = paths("s1-count");
    let mut writer = open_with_rows(&store, &ns).await;
    for i in 0..3 {
        writer
            .upsert_node("Doc", NodeId::new(), &doc(&format!("k{i}")))
            .unwrap();
        store.start();
        writer.commit_batch().await.unwrap();
        let log = store.stop();
        let count = |op: &str| log.iter().filter(|r| r.op == op).count();
        assert_eq!(count("PUT"), 4, "commit {i}: {log:?}");
        assert_eq!(count("GET"), 0, "commit {i}: {log:?}");
        assert_eq!(count("HEAD"), 0, "commit {i}: {log:?}");
        assert_eq!(count("LIST"), 0, "commit {i}: {log:?}");
        assert_eq!(count("DELETE"), 0, "commit {i}: {log:?}");
        let find = |needle: &str| {
            log.iter()
                .find(|r| r.path.contains(needle))
                .unwrap_or_else(|| panic!("no {needle} in {log:?}"))
                .clone()
        };
        let wal = find("/wal/");
        let body = log
            .iter()
            .find(|r| r.path.contains("/manifest/v"))
            .expect("body")
            .clone();
        let pointer = find("/manifest/pointer/");
        let advisory = find("current.json");
        // Round 1: WAL || body. Round 2: pointer || owed advisory.
        assert!(wal.start < body.end && body.start < wal.end, "{log:?}");
        assert!(
            pointer.start > wal.end && pointer.start > body.end,
            "{log:?}"
        );
        assert!(advisory.start > body.end, "{log:?}");
    }
}
