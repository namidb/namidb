//! 3.6 S1 outcome classification through the group commit: a sealed group
//! whose pointer a peer's stall repair published (with this commit's exact
//! bytes) acknowledges every member; one whose outcome the store leaves
//! ambiguous answers every member "unknown", which neither HTTP nor Bolt
//! reports as a retryable class.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use futures::stream::BoxStream;
use namidb_core::id::{NamespaceId, NodeId};
use namidb_core::value::Value as CoreValue;
use namidb_storage::manifest::ManifestStore;
use namidb_storage::{NamespacePaths, NodeWriteRecord, SnapshotCell, WriterSession};
use object_store::memory::InMemory;
use object_store::path::Path;
use object_store::{
    CopyOptions, GetOptions, GetResult, ListResult, MultipartUpload, ObjectMeta, ObjectStore,
    PutMultipartOptions, PutOptions, PutPayload, PutResult,
};

use crate::recovery::WriterHealth;
use crate::{GroupCommit, SharedCommitError};

/// Holds the first PUT to `hold` until released; fails GETs of `fail_get`.
#[derive(Debug)]
struct HoldStore {
    inner: InMemory,
    hold: Mutex<Option<String>>,
    is_held: AtomicBool,
    held: tokio::sync::Notify,
    released: AtomicBool,
    release: tokio::sync::Notify,
    fail_get: Mutex<Option<String>>,
}

impl HoldStore {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            inner: InMemory::new(),
            hold: Mutex::new(None),
            is_held: AtomicBool::new(false),
            held: tokio::sync::Notify::new(),
            released: AtomicBool::new(false),
            release: tokio::sync::Notify::new(),
            fail_get: Mutex::new(None),
        })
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

    fn release(&self) {
        self.released.store(true, Ordering::SeqCst);
        self.release.notify_waiters();
    }
}

impl std::fmt::Display for HoldStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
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
        let take = {
            let mut hold = self.hold.lock().unwrap();
            if hold.as_deref() == Some(location.as_ref()) {
                hold.take()
            } else {
                None
            }
        };
        if take.is_some() {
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
        if !options.head && self.fail_get.lock().unwrap().as_deref() == Some(location.as_ref()) {
            return Err(object_store::Error::Generic {
                store: "HoldStore",
                source: "injected transport failure".into(),
            });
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
) -> Result<(), SharedCommitError> {
    tokio::time::timeout(Duration::from_secs(10), ack)
        .await
        .expect("the waiter is answered")
        .expect("the waiter is answered, not dropped")
}

/// Three statements join one sealed group; its WAL segment and body land,
/// its pointer create is held while a peer claims (the stall repair
/// publishes the group's pointer), then the create meets `AlreadyExists`.
/// `fail_pointer_get` makes the read-back fail. Returns the three answers.
async fn group_across_a_peer_repair(
    name: &str,
    fail_pointer_get: bool,
) -> (
    Vec<Result<(), SharedCommitError>>,
    Arc<HoldStore>,
    NamespacePaths,
    Vec<NodeId>,
) {
    let store = HoldStore::new();
    let ns = paths(name);
    let mut writer = WriterSession::open(store.clone() as Arc<dyn ObjectStore>, ns.clone())
        .await
        .unwrap();
    writer
        .upsert_node("Item", NodeId::new(), &item("seed"))
        .unwrap();
    writer.commit_batch().await.unwrap();
    let snapshot = SnapshotCell::new(writer.owned_snapshot());
    let health = WriterHealth::new();
    let group = GroupCommit::new(Duration::from_millis(1));

    let ids: Vec<NodeId> = (0..3).map(|_| NodeId::new()).collect();
    let mut acks = Vec::new();
    for (i, id) in ids.iter().enumerate() {
        writer
            .upsert_node("Item", *id, &item(&format!("s{i}")))
            .unwrap();
        acks.push(group.register(&writer));
    }
    let version = writer.manifest_version() + 1;
    let pointer = ns.pointer_version(version);
    *store.hold.lock().unwrap() = Some(pointer.as_ref().to_string());
    let wait = writer.seal_commit().await.unwrap().expect("sealed");
    tokio::time::timeout(Duration::from_secs(10), store.wait_held())
        .await
        .expect("the group reached its pointer create");

    let peer = ManifestStore::new(store.clone() as Arc<dyn ObjectStore>, ns.clone());
    let (claimed, _) = tokio::time::timeout(Duration::from_secs(30), peer.claim_writer())
        .await
        .expect("the peer claim finished")
        .expect("the peer claimed");
    assert_eq!(claimed.manifest.version, version + 1);

    if fail_pointer_get {
        *store.fail_get.lock().unwrap() = Some(pointer.as_ref().to_string());
    }
    store.release();
    tokio::time::timeout(Duration::from_secs(10), wait.io_done())
        .await
        .unwrap();
    // The committer's install (or the inline path's) answers the group.
    let _ = crate::install_in_flight_locked(&group, &mut writer, &snapshot, &health, name).await;
    *store.fail_get.lock().unwrap() = None;
    let mut answers = Vec::new();
    for ack in acks {
        answers.push(answer(ack).await);
    }
    (answers, store, ns, ids)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_group_a_peer_repair_published_acks_every_member() {
    let (answers, store, ns, ids) = group_across_a_peer_repair("s1-group-ok", false).await;
    for (i, answer) in answers.iter().enumerate() {
        assert!(
            answer.is_ok(),
            "member {i} of a durable group was answered {:?}",
            answer.as_ref().err().map(|e| e.0.to_string())
        );
    }
    let reader = WriterSession::open(store as Arc<dyn ObjectStore>, ns)
        .await
        .unwrap();
    for id in ids {
        assert!(reader
            .snapshot()
            .lookup_node("Item", id)
            .await
            .unwrap()
            .is_some());
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_ambiguous_group_answers_every_member_unknown_never_transient() {
    let (answers, _store, _ns, _ids) = group_across_a_peer_repair("s1-group-unknown", true).await;
    let mut messages = Vec::new();
    for answer in answers {
        let shared = answer.expect_err("the outcome could not be proven");
        let error = shared.0.as_ref();
        assert!(crate::is_commit_outcome_unknown(error), "{error}");
        // HTTP: 500 with the unknown-outcome code and a non-retryable class.
        let (status, code) = crate::exec_error_classification(error);
        assert_eq!(status, axum::http::StatusCode::INTERNAL_SERVER_ERROR);
        assert_eq!(code, Some(crate::COMMIT_OUTCOME_UNKNOWN_CODE));
        let (neo4j, _) = crate::exec_error_taxonomy(error);
        assert!(!neo4j.starts_with("Neo.TransientError"), "{neo4j}");
        // Bolt: never the class drivers retry automatically.
        let bolt = crate::bolt::map_exec_err_ref(error);
        assert!(
            !bolt.code().starts_with("Neo.TransientError"),
            "{}",
            bolt.code()
        );
        messages.push(error.to_string());
    }
    // Shared fate: one answer for the whole group.
    assert!(
        messages.windows(2).all(|pair| pair[0] == pair[1]),
        "{messages:?}"
    );
}

/// The group-ACK timeout keeps its own message, now with the same class.
#[test]
fn the_group_ack_timeout_is_the_same_unknown_class() {
    let error = namidb_query::exec::ExecError::Runtime(crate::GROUP_ACK_INDETERMINATE.into());
    assert!(crate::is_commit_outcome_unknown(&error));
    assert_eq!(
        crate::exec_error_classification(&error).1,
        Some(crate::COMMIT_OUTCOME_UNKNOWN_CODE)
    );
    let error = namidb_query::exec::ExecError::Storage(namidb_storage::Error::Fenced {
        mine: 1,
        current: 2,
    });
    assert!(!crate::is_commit_outcome_unknown(&error));
}
