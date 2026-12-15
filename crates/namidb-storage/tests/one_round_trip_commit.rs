//! 3.8 W10: the one-round-trip commit (`NAMIDB_COMMIT_ACK=body`), attacked.
//!
//! A commit is acknowledged once its WAL segment and manifest body landed;
//! its pointer is created afterwards. These tests hold, lose and fail the
//! pointer creates, kill the writer at every store mutation of a workload,
//! race a claimant against a writer that still owes its pointer, run the
//! janitor over an unpublished commit, and check the storage format gate.
//! The invariant every test checks: every acknowledged row is there after
//! the next open (no data loss), no row that was never written appears, and
//! the pointer family stays contiguous.
//!
//! The acknowledgement point is process-wide, so the tests of this file run
//! one at a time (a gate), each setting the mode it needs.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;

use futures::stream::BoxStream;
use futures::StreamExt;
use namidb_core::id::{NamespaceId, NodeId};
use namidb_core::schema::Schema;
use namidb_core::value::Value;
use namidb_storage::commit_ack::{self, CommitAck};
use namidb_storage::manifest::ManifestStore;
use namidb_storage::{Error, NamespacePaths, NodeWriteRecord, SessionCaches, WriterSession};
use object_store::memory::InMemory;
use object_store::path::Path;
use object_store::{
    CopyOptions, GetOptions, GetResult, ListResult, MultipartUpload, ObjectMeta, ObjectStore,
    ObjectStoreExt, PutMultipartOptions, PutOptions, PutPayload, PutResult,
};

static GATE: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

/// Serialize the tests of this file and set the acknowledgement point.
async fn gate(ack: CommitAck) -> tokio::sync::MutexGuard<'static, ()> {
    let guard = GATE.lock().await;
    commit_ack::set_commit_ack_for_tests(Some(ack));
    commit_ack::set_owed_pointer_attempts_for_tests(None);
    guard
}

fn store_error(what: &'static str) -> object_store::Error {
    object_store::Error::Generic {
        store: "fault",
        source: what.into(),
    }
}

fn is_pointer(location: &Path) -> bool {
    location.as_ref().contains("/manifest/pointer/p")
}

/// Holds, fails or loses the answer of pointer creates; everything else
/// goes straight to `inner`.
#[derive(Debug)]
struct FaultStore {
    inner: Arc<InMemory>,
    hold: AtomicBool,
    released: tokio::sync::Notify,
    /// Pointer creates still to fail before they reach the store
    /// (`usize::MAX`: all of them).
    fail: AtomicUsize,
    /// Pointer creates still to land and then answer with an error.
    land_then_fail: AtomicUsize,
    pointer_puts: AtomicUsize,
}

impl FaultStore {
    fn new(inner: Arc<InMemory>) -> Arc<Self> {
        Arc::new(Self {
            inner,
            hold: AtomicBool::new(false),
            released: tokio::sync::Notify::new(),
            fail: AtomicUsize::new(0),
            land_then_fail: AtomicUsize::new(0),
            pointer_puts: AtomicUsize::new(0),
        })
    }

    fn hold(&self) {
        self.hold.store(true, Ordering::SeqCst);
    }

    fn release(&self) {
        self.hold.store(false, Ordering::SeqCst);
        self.released.notify_waiters();
    }

    fn take(counter: &AtomicUsize) -> bool {
        let mut n = counter.load(Ordering::SeqCst);
        loop {
            let next = match n {
                0 => return false,
                usize::MAX => return true,
                n => n - 1,
            };
            match counter.compare_exchange(n, next, Ordering::SeqCst, Ordering::SeqCst) {
                Ok(_) => return true,
                Err(now) => n = now,
            }
        }
    }
}

impl fmt::Display for FaultStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "FaultStore")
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
        if is_pointer(location) {
            self.pointer_puts.fetch_add(1, Ordering::SeqCst);
            loop {
                let released = self.released.notified();
                if !self.hold.load(Ordering::SeqCst) {
                    break;
                }
                released.await;
            }
            if Self::take(&self.fail) {
                return Err(store_error("pointer create failed"));
            }
            if Self::take(&self.land_then_fail) {
                let _ = self.inner.put_opts(location, payload, opts).await;
                return Err(store_error("pointer create answer lost"));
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

/// A store that dies at its `crash_at`-th mutation (before or after the
/// mutation lands); every request after that fails.
#[derive(Debug)]
struct CrashStore {
    inner: Arc<InMemory>,
    mutations: AtomicUsize,
    crash_at: usize,
    land_then_fail: bool,
    crashed: AtomicBool,
}

impl CrashStore {
    fn new(inner: Arc<InMemory>, crash_at: usize, land_then_fail: bool) -> Arc<Self> {
        Arc::new(Self {
            inner,
            mutations: AtomicUsize::new(0),
            crash_at,
            land_then_fail,
            crashed: AtomicBool::new(false),
        })
    }

    fn alive(&self) -> object_store::Result<()> {
        if self.crashed.load(Ordering::SeqCst) {
            Err(store_error("the process died"))
        } else {
            Ok(())
        }
    }

    /// `Ok(true)`: perform the mutation, then fail.
    fn mutation(&self) -> object_store::Result<bool> {
        self.alive()?;
        let n = self.mutations.fetch_add(1, Ordering::SeqCst);
        if n == self.crash_at {
            self.crashed.store(true, Ordering::SeqCst);
            if self.land_then_fail {
                return Ok(true);
            }
            return Err(store_error("the process died"));
        }
        Ok(false)
    }
}

impl fmt::Display for CrashStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "CrashStore")
    }
}

#[async_trait::async_trait]
impl ObjectStore for CrashStore {
    async fn put_opts(
        &self,
        location: &Path,
        payload: PutPayload,
        opts: PutOptions,
    ) -> object_store::Result<PutResult> {
        let fail_after = self.mutation()?;
        let result = self.inner.put_opts(location, payload, opts).await;
        if fail_after {
            return Err(store_error("the process died"));
        }
        result
    }

    async fn put_multipart_opts(
        &self,
        location: &Path,
        opts: PutMultipartOptions,
    ) -> object_store::Result<Box<dyn MultipartUpload>> {
        if self.mutation()? {
            return Err(store_error("the process died"));
        }
        self.inner.put_multipart_opts(location, opts).await
    }

    async fn get_opts(
        &self,
        location: &Path,
        options: GetOptions,
    ) -> object_store::Result<GetResult> {
        self.alive()?;
        self.inner.get_opts(location, options).await
    }

    fn delete_stream(
        &self,
        locations: BoxStream<'static, object_store::Result<Path>>,
    ) -> BoxStream<'static, object_store::Result<Path>> {
        if self.crashed.load(Ordering::SeqCst) {
            return futures::stream::once(async { Err(store_error("the process died")) }).boxed();
        }
        self.inner.delete_stream(locations)
    }

    fn list(&self, prefix: Option<&Path>) -> BoxStream<'static, object_store::Result<ObjectMeta>> {
        if self.crashed.load(Ordering::SeqCst) {
            return futures::stream::once(async { Err(store_error("the process died")) }).boxed();
        }
        self.inner.list(prefix)
    }

    async fn list_with_delimiter(&self, prefix: Option<&Path>) -> object_store::Result<ListResult> {
        self.alive()?;
        self.inner.list_with_delimiter(prefix).await
    }

    async fn copy_opts(
        &self,
        from: &Path,
        to: &Path,
        options: CopyOptions,
    ) -> object_store::Result<()> {
        if self.mutation()? {
            return Err(store_error("the process died"));
        }
        self.inner.copy_opts(from, to, options).await
    }
}

fn tenant(name: &str) -> NamespacePaths {
    NamespacePaths::new("tenants", NamespaceId::new(name).unwrap())
}

fn doc(key: &str) -> NodeWriteRecord {
    NodeWriteRecord {
        properties: BTreeMap::from([("key".to_string(), Value::Str(key.to_string()))]),
        schema_version: 1,
        ..Default::default()
    }
}

async fn open(store: Arc<dyn ObjectStore>, paths: &NamespacePaths) -> WriterSession {
    WriterSession::open_with_caches(store, paths.clone(), SessionCaches::none())
        .await
        .unwrap()
}

async fn keys(writer: &WriterSession) -> BTreeSet<String> {
    writer
        .snapshot()
        .scan_label("Doc")
        .await
        .unwrap()
        .into_iter()
        .map(|view| match view.properties.get("key") {
            Some(Value::Str(key)) => key.clone(),
            other => panic!("unexpected key {other:?}"),
        })
        .collect()
}

async fn commit_one(writer: &mut WriterSession, key: &str) -> namidb_storage::Result<()> {
    writer.upsert_node("Doc", NodeId::new(), &doc(key))?;
    writer.commit_batch().await.map(|_| ())
}

/// Versions of every pointer `p<N>` present.
async fn pointer_versions(inner: &InMemory, paths: &NamespacePaths) -> BTreeSet<u64> {
    inner
        .list(Some(&paths.pointer_dir()))
        .filter_map(|meta| async move {
            let meta = meta.ok()?;
            let name = meta.location.filename()?.to_string();
            let hex = name.strip_prefix('p')?.strip_suffix(".json")?;
            u64::from_str_radix(hex, 16).ok()
        })
        .collect()
        .await
}

async fn body_exists(inner: &InMemory, paths: &NamespacePaths, version: u64) -> bool {
    inner.head(&paths.manifest_version(version)).await.is_ok()
}

/// The pointer family has no gap from its lowest member to its highest.
async fn assert_contiguous(inner: &InMemory, paths: &NamespacePaths, context: &str) {
    let versions = pointer_versions(inner, paths).await;
    if let (Some(lo), Some(hi)) = (versions.first(), versions.last()) {
        let expected: BTreeSet<u64> = (*lo..=*hi).collect();
        assert_eq!(versions, expected, "{context}: pointer family has a gap");
    }
}

async fn stamp_of(inner: &Arc<InMemory>, paths: &NamespacePaths) -> namidb_storage::StorageFormat {
    ManifestStore::new(inner.clone(), paths.clone())
        .load_current()
        .await
        .unwrap()
        .manifest
        .storage_format
        .clone()
        .expect("stamped")
}

/// The commit is acknowledged while its pointer create cannot land; other
/// processes see the previous version until it does, the writer's own
/// process sees the row at once, and the namespace is stamped format 5.
#[tokio::test]
async fn a_commit_is_acknowledged_before_its_pointer_lands() {
    let _gate = gate(CommitAck::Body).await;
    let inner = Arc::new(InMemory::new());
    let fault = FaultStore::new(inner.clone());
    let paths = tenant("w10-ack");
    let mut writer = open(fault.clone(), &paths).await;
    let v0 = writer.manifest_version();
    let before = commit_ack::stats();

    fault.hold();
    tokio::time::timeout(Duration::from_secs(10), commit_one(&mut writer, "a"))
        .await
        .expect("the commit must not wait for its pointer")
        .unwrap();
    assert_eq!(writer.manifest_version(), v0 + 1);
    assert!(writer.manifest_store().has_owed_pointer());
    assert!(body_exists(&inner, &paths, v0 + 1).await);
    assert!(!pointer_versions(&inner, &paths).await.contains(&(v0 + 1)));
    let reader = ManifestStore::new(inner.clone(), paths.clone());
    assert_eq!(reader.load_current().await.unwrap().manifest.version, v0);
    assert_eq!(reader.newer_pointer(v0).await.unwrap(), None);
    assert!(keys(&writer).await.contains("a"), "read your own write");

    fault.release();
    writer.settle_owed_pointer().await.unwrap();
    assert!(!writer.manifest_store().has_owed_pointer());
    assert_eq!(reader.newer_pointer(v0).await.unwrap(), Some(v0 + 1));
    let current = reader.load_current().await.unwrap();
    assert_eq!(current.manifest.version, v0 + 1);
    let stamp = current.manifest.storage_format.clone().unwrap();
    assert_eq!(
        (
            stamp.version,
            stamp.min_reader_version,
            stamp.min_writer_version
        ),
        (5, 5, 5)
    );
    let after = commit_ack::stats();
    assert!(after.body_acks > before.body_acks);
    assert!(after.owed_published > before.owed_published);

    // Another process opening it finds the row.
    drop(writer);
    let reopened = open(inner.clone(), &paths).await;
    assert!(keys(&reopened).await.contains("a"));
}

/// Back-to-back commits: each one's first round settles the previous
/// pointer, so at most one pointer is owed and the family stays contiguous.
#[tokio::test]
async fn back_to_back_commits_keep_one_pointer_owed_and_the_family_contiguous() {
    let _gate = gate(CommitAck::Body).await;
    let inner = Arc::new(InMemory::new());
    let paths = tenant("w10-chain");
    let mut writer = open(inner.clone(), &paths).await;
    let v0 = writer.manifest_version();
    for i in 0..20 {
        commit_one(&mut writer, &format!("k{i}")).await.unwrap();
        let version = writer.manifest_version();
        // Every pointer below the newest commit exists.
        let pointers = pointer_versions(&inner, &paths).await;
        for v in v0..version {
            assert!(pointers.contains(&v), "commit {i}: p{v} missing");
        }
        assert_contiguous(&inner, &paths, &format!("commit {i}")).await;
    }
    writer.settle_owed_pointer().await.unwrap();
    assert!(pointer_versions(&inner, &paths)
        .await
        .contains(&writer.manifest_version()));
    // A flush (a 2-round-trip manifest commit) settles first too.
    commit_one(&mut writer, "last").await.unwrap();
    writer.flush(Schema::empty()).await.unwrap();
    assert!(!writer.manifest_store().has_owed_pointer());
    assert_contiguous(&inner, &paths, "after flush").await;
    let expected: BTreeSet<String> = (0..20)
        .map(|i| format!("k{i}"))
        .chain(["last".to_string()])
        .collect();
    drop(writer);
    let reopened = open(inner.clone(), &paths).await;
    assert_eq!(keys(&reopened).await, expected);
}

/// The writer dies after the acknowledgement, before its pointer landed:
/// the next open's claim publishes it (stall repair) and the row is there.
#[tokio::test]
async fn a_writer_that_dies_before_its_pointer_loses_nothing() {
    let _gate = gate(CommitAck::Body).await;
    let inner = Arc::new(InMemory::new());
    let fault = FaultStore::new(inner.clone());
    let paths = tenant("w10-die");
    let mut writer = open(fault.clone(), &paths).await;
    commit_one(&mut writer, "before").await.unwrap();
    writer.settle_owed_pointer().await.unwrap();
    let v = writer.manifest_version();
    fault.hold();
    commit_one(&mut writer, "acked").await.unwrap();
    // The process dies: its pointer create never lands.
    drop(writer);
    assert!(!pointer_versions(&inner, &paths).await.contains(&(v + 1)));

    let reopened = open(inner.clone(), &paths).await;
    let found = keys(&reopened).await;
    assert!(found.contains("acked"), "acknowledged row lost: {found:?}");
    assert!(found.contains("before"));
    assert!(pointer_versions(&inner, &paths).await.contains(&(v + 1)));
    assert_contiguous(&inner, &paths, "after the repair").await;
    // The dead writer's create, released late, finds its own bytes there.
    fault.release();
}

/// The largest unpublished chain a body-acknowledging writer can leave: one
/// acknowledged commit whose pointer is owed and the next commit's WAL
/// segment and body. A claim publishes both.
#[tokio::test]
async fn a_chain_of_two_unpublished_bodies_is_published_by_the_claim() {
    let _gate = gate(CommitAck::Body).await;
    let inner = Arc::new(InMemory::new());
    let fault = FaultStore::new(inner.clone());
    let paths = tenant("w10-two");
    let mut writer = open(fault.clone(), &paths).await;
    let v0 = writer.manifest_version();
    fault.hold();
    commit_one(&mut writer, "a").await.unwrap();
    let second = tokio::spawn(async move {
        let result = commit_one(&mut writer, "b").await;
        (writer, result)
    });
    // Wait until the second commit's body landed (its round then waits for
    // the first pointer), then kill it.
    for _ in 0..500 {
        if body_exists(&inner, &paths, v0 + 2).await {
            break;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    assert!(body_exists(&inner, &paths, v0 + 2).await);
    tokio::time::sleep(Duration::from_millis(50)).await;
    assert!(
        !second.is_finished(),
        "the second commit waits for p{}",
        v0 + 1
    );
    second.abort();
    let _ = second.await;

    let reopened = open(inner.clone(), &paths).await;
    let found = keys(&reopened).await;
    assert!(found.contains("a"), "acknowledged row lost: {found:?}");
    // `b` was never acknowledged; its WAL segment and body both landed, so
    // the repair publishes it (at-least-once).
    assert!(found.contains("b"), "{found:?}");
    let pointers = pointer_versions(&inner, &paths).await;
    assert!(pointers.contains(&(v0 + 1)) && pointers.contains(&(v0 + 2)));
    assert_contiguous(&inner, &paths, "after the chain repair").await;
    fault.release();
}

/// A pointer create that landed but whose answer was lost is retried into
/// `AlreadyExists` with the same bytes: a success, the session carries on.
#[tokio::test]
async fn a_lost_pointer_answer_is_retried_into_success() {
    let _gate = gate(CommitAck::Body).await;
    let inner = Arc::new(InMemory::new());
    let fault = FaultStore::new(inner.clone());
    let paths = tenant("w10-lost");
    let mut writer = open(fault.clone(), &paths).await;
    let before = commit_ack::stats();
    fault.land_then_fail.store(1, Ordering::SeqCst);
    commit_one(&mut writer, "a").await.unwrap();
    writer.settle_owed_pointer().await.unwrap();
    let after = commit_ack::stats();
    assert!(after.owed_retries > before.owed_retries);
    assert!(after.owed_published_by_peer > before.owed_published_by_peer);
    commit_one(&mut writer, "b").await.unwrap();
    writer.settle_owed_pointer().await.unwrap();
    assert!(!writer.is_poisoned());
    assert_contiguous(&inner, &paths, "after the lost answer").await;
    drop(writer);
    let reopened = open(inner.clone(), &paths).await;
    let found = keys(&reopened).await;
    assert!(found.contains("a") && found.contains("b"), "{found:?}");
}

/// A pointer that never lands: the next commit reports an unknown outcome
/// (never success), the session is poisoned, and the next claim publishes
/// the acknowledged commit.
#[tokio::test]
async fn a_pointer_that_never_lands_poisons_the_session_and_the_claim_publishes_it() {
    let _gate = gate(CommitAck::Body).await;
    let inner = Arc::new(InMemory::new());
    let fault = FaultStore::new(inner.clone());
    let paths = tenant("w10-never");
    commit_ack::set_owed_pointer_attempts_for_tests(Some(3));
    let mut writer = open(fault.clone(), &paths).await;
    fault.fail.store(usize::MAX, Ordering::SeqCst);
    commit_one(&mut writer, "acked").await.unwrap();
    let next = commit_one(&mut writer, "unknown").await;
    assert!(
        matches!(next, Err(Error::CommitOutcomeUnknown { .. })),
        "{next:?}"
    );
    let after = commit_one(&mut writer, "refused").await;
    assert!(after.is_err(), "a poisoned session must not commit");
    assert!(writer.is_poisoned());
    assert!(commit_ack::stats().owed_failures > 0);
    drop(writer);
    fault.fail.store(0, Ordering::SeqCst);

    let reopened = open(inner.clone(), &paths).await;
    let found = keys(&reopened).await;
    assert!(found.contains("acked"), "acknowledged row lost: {found:?}");
    assert!(!found.contains("refused"), "{found:?}");
    assert_contiguous(&inner, &paths, "after the claim").await;
}

/// A claimant takes over while the old writer still owes its pointer: the
/// claim adopts the acknowledged commit; the old writer's owed create then
/// finds its own bytes, and its next commit is fenced (never acknowledged).
#[tokio::test]
async fn a_zombie_writers_acknowledged_commit_survives_the_claim() {
    let _gate = gate(CommitAck::Body).await;
    let inner = Arc::new(InMemory::new());
    let fault = FaultStore::new(inner.clone());
    let paths = tenant("w10-zombie");
    let mut zombie = open(fault.clone(), &paths).await;
    commit_one(&mut zombie, "z0").await.unwrap();
    zombie.settle_owed_pointer().await.unwrap();
    fault.hold();
    commit_one(&mut zombie, "z1").await.unwrap();

    // A new process claims the namespace (its own store, no faults).
    let claimant = open(inner.clone(), &paths).await;
    let found = keys(&claimant).await;
    assert!(
        found.contains("z1"),
        "zombie's acknowledged row lost: {found:?}"
    );

    fault.release();
    zombie.settle_owed_pointer().await.unwrap();
    let fenced = commit_one(&mut zombie, "z2").await;
    assert!(fenced.is_err(), "a fenced writer acknowledged {fenced:?}");

    // The fenced attempt left its WAL segment at the claimant's next seq; as
    // in 3.7 the claimant's next commit then loses its body to its own
    // first-round body and must reopen (`ManifestCommitCas`), so reopen it
    // first, as a server does after any commit error.
    drop(claimant);
    let mut claimant = open(inner.clone(), &paths).await;
    commit_one(&mut claimant, "c0").await.unwrap();
    claimant.settle_owed_pointer().await.unwrap();
    drop(claimant);
    drop(zombie);
    let reopened = open(inner.clone(), &paths).await;
    let found = keys(&reopened).await;
    let expected: BTreeSet<String> = ["z0", "z1", "c0"].iter().map(|s| s.to_string()).collect();
    assert_eq!(found, expected);
    assert_contiguous(&inner, &paths, "after the takeover").await;
}

/// The janitor keeps what an unpublished body references, at any age: a
/// sweep with no age guard between the death and the next claim must not
/// take the acknowledged commit's WAL segment.
#[tokio::test]
async fn the_janitor_keeps_the_wal_segment_of_an_unpublished_commit() {
    let _gate = gate(CommitAck::Body).await;
    let inner = Arc::new(InMemory::new());
    let fault = FaultStore::new(inner.clone());
    let paths = tenant("w10-janitor");
    let mut writer = open(fault.clone(), &paths).await;
    commit_one(&mut writer, "a").await.unwrap();
    writer.settle_owed_pointer().await.unwrap();
    fault.hold();
    commit_one(&mut writer, "b").await.unwrap();
    drop(writer);

    let ms = ManifestStore::new(inner.clone(), paths.clone());
    let current = ms.load_current().await.unwrap().manifest.version;
    let report = namidb_storage::sweep_orphans(&ms, current, Duration::ZERO, 4, true)
        .await
        .unwrap();
    eprintln!("sweep: {report:?}");

    let reopened = open(inner.clone(), &paths).await;
    let found = keys(&reopened).await;
    assert!(found.contains("a") && found.contains("b"), "{found:?}");
    fault.release();
}

/// Format 5 while the body acknowledgement is on: an older release (format
/// 4) refuses the namespace. A writer started with the setting off relaxes
/// the stamp at its claim, and the older release can read it again.
#[tokio::test]
async fn format_5_gates_older_releases_until_a_pointer_mode_claim() {
    let guard = gate(CommitAck::Body).await;
    let inner = Arc::new(InMemory::new());
    let paths = tenant("w10-format");
    let mut writer = open(inner.clone(), &paths).await;
    commit_one(&mut writer, "a").await.unwrap();
    writer.settle_owed_pointer().await.unwrap();
    drop(writer);
    let current = ManifestStore::new(inner.clone(), paths.clone())
        .load_current()
        .await
        .unwrap();
    assert!(namidb_storage::format::ensure_readable_by(&current.manifest, 4).is_err());
    assert!(namidb_storage::format::ensure_writable_by(&current.manifest, 4).is_err());
    assert!(namidb_storage::format::ensure_readable(&current.manifest).is_ok());

    commit_ack::set_commit_ack_for_tests(Some(CommitAck::Pointer));
    let mut writer = open(inner.clone(), &paths).await;
    let stamp = stamp_of(&inner, &paths).await;
    assert!(stamp.min_reader_version <= 4, "{stamp:?}");
    let current = ManifestStore::new(inner.clone(), paths.clone())
        .load_current()
        .await
        .unwrap();
    assert!(namidb_storage::format::ensure_readable_by(&current.manifest, 4).is_ok());
    commit_one(&mut writer, "b").await.unwrap();
    assert!(!writer.manifest_store().has_owed_pointer());
    let found = keys(&writer).await;
    assert!(found.contains("a") && found.contains("b"));
    drop(writer);
    drop(guard);
}

/// A body-acknowledging writer that crashes with an owed pointer, reopened
/// by a writer with the setting off: the claim publishes the commit and
/// relaxes the stamp in one go.
#[tokio::test]
async fn a_pointer_mode_claim_publishes_an_owed_commit_and_relaxes_the_stamp() {
    let _gate = gate(CommitAck::Body).await;
    let inner = Arc::new(InMemory::new());
    let fault = FaultStore::new(inner.clone());
    let paths = tenant("w10-switch");
    let mut writer = open(fault.clone(), &paths).await;
    fault.hold();
    commit_one(&mut writer, "acked").await.unwrap();
    drop(writer);
    commit_ack::set_commit_ack_for_tests(Some(CommitAck::Pointer));
    let reopened = open(inner.clone(), &paths).await;
    assert!(keys(&reopened).await.contains("acked"));
    let stamp = stamp_of(&inner, &paths).await;
    assert!(stamp.min_reader_version <= 4, "{stamp:?}");
    fault.release();
}

#[derive(Default)]
struct Outcome {
    attempted: BTreeSet<String>,
    acked: BTreeSet<String>,
}

/// Open, commit twelve rows one batch each with two flushes in between;
/// stop at the first error (the process dies there).
async fn workload(store: Arc<dyn ObjectStore>, paths: &NamespacePaths) -> Outcome {
    let mut out = Outcome::default();
    out.acked.extend(["base0".to_string(), "base1".to_string()]);
    let Ok(mut writer) =
        WriterSession::open_with_caches(store, paths.clone(), SessionCaches::none()).await
    else {
        return out;
    };
    for i in 0..12 {
        let key = format!("r{i}");
        out.attempted.insert(key.clone());
        match commit_one(&mut writer, &key).await {
            Ok(()) => {
                out.acked.insert(key);
            }
            Err(_) => return out,
        }
        if (i == 4 || i == 9) && writer.flush(Schema::empty()).await.is_err() {
            return out;
        }
    }
    out
}

async fn base_namespace(inner: &Arc<InMemory>, paths: &NamespacePaths) {
    let mut writer = open(inner.clone(), paths).await;
    commit_one(&mut writer, "base0").await.unwrap();
    commit_one(&mut writer, "base1").await.unwrap();
    writer.flush(Schema::empty()).await.unwrap();
}

/// Kill a body-acknowledging writer at every mutation of the workload (its
/// claim, each WAL append, each body and owed pointer, each flush), with the
/// mutation lost or landed; reopen alternately with the body and the
/// pointer acknowledgement and require every acknowledged row, no row that
/// was never written, a contiguous pointer family, and a working next
/// commit.
#[tokio::test]
async fn a_body_acknowledging_writer_killed_at_any_step_loses_no_acknowledged_row() {
    let guard = gate(CommitAck::Body).await;
    // A dead store fails every owed pointer attempt: two attempts keep the
    // runs short (the default backs off for about five seconds).
    commit_ack::set_owed_pointer_attempts_for_tests(Some(2));
    let total = {
        let inner = Arc::new(InMemory::new());
        let paths = tenant("w10-crash-count");
        base_namespace(&inner, &paths).await;
        let store = CrashStore::new(inner.clone(), usize::MAX, false);
        let out = workload(store.clone(), &paths).await;
        assert_eq!(out.acked.len(), 14);
        store.mutations.load(Ordering::SeqCst)
    };
    assert!(total > 30, "the workload made {total} mutations");
    let mut runs = 0usize;
    let mut lost_unacked = 0usize;
    for at in 0..=total {
        for land in [false, true] {
            commit_ack::set_commit_ack_for_tests(Some(CommitAck::Body));
            let inner = Arc::new(InMemory::new());
            let paths = tenant(&format!("w10-crash-{at}-{land}"));
            base_namespace(&inner, &paths).await;
            let crashing = CrashStore::new(inner.clone(), at, land);
            let out = workload(crashing.clone(), &paths).await;
            drop(crashing);

            // The next process: half the runs with the setting off.
            let reopen_ack = if at % 2 == 0 {
                CommitAck::Body
            } else {
                CommitAck::Pointer
            };
            commit_ack::set_commit_ack_for_tests(Some(reopen_ack));
            let mut writer = open(inner.clone(), &paths).await;
            let recovered = keys(&writer).await;
            let context = format!("at {at} land {land} reopen {reopen_ack:?}");
            for key in &out.acked {
                assert!(
                    recovered.contains(key),
                    "{context}: acknowledged {key} lost; recovered {recovered:?}"
                );
            }
            for key in &recovered {
                assert!(
                    key.starts_with("base") || out.attempted.contains(key),
                    "{context}: {key} was never written"
                );
            }
            lost_unacked += out.attempted.len() + 2 - out.acked.len();
            assert_contiguous(&inner, &paths, &context).await;
            if reopen_ack == CommitAck::Pointer {
                let stamp = stamp_of(&inner, &paths).await;
                assert!(stamp.min_reader_version <= 4, "{context}: {stamp:?}");
            }
            commit_one(&mut writer, "post").await.unwrap();
            writer.settle_owed_pointer().await.unwrap();
            drop(writer);
            let writer = open(inner.clone(), &paths).await;
            let mut expected = recovered.clone();
            expected.insert("post".to_string());
            assert_eq!(keys(&writer).await, expected, "{context}");
            assert_contiguous(&inner, &paths, &context).await;
            runs += 1;
        }
    }
    eprintln!("w10 crash runs {runs} over {total} mutations ({lost_unacked} unacknowledged rows)");
    commit_ack::set_owed_pointer_attempts_for_tests(None);
    drop(guard);
}

/// With the setting off nothing changes: the pointer is created before the
/// acknowledgement and nothing is owed.
#[tokio::test]
async fn the_pointer_acknowledgement_is_unchanged() {
    let _gate = gate(CommitAck::Pointer).await;
    let inner = Arc::new(InMemory::new());
    let fault = FaultStore::new(inner.clone());
    let paths = tenant("w10-pointer");
    let mut writer = open(fault.clone(), &paths).await;
    let before = fault.pointer_puts.load(Ordering::SeqCst);
    commit_one(&mut writer, "a").await.unwrap();
    assert!(!writer.manifest_store().has_owed_pointer());
    assert_eq!(fault.pointer_puts.load(Ordering::SeqCst), before + 1);
    assert!(pointer_versions(&inner, &paths)
        .await
        .contains(&writer.manifest_version()));
    let stamp = stamp_of(&inner, &paths).await;
    assert!(stamp.min_reader_version <= 4, "{stamp:?}");
}
