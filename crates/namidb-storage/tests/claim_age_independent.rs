//! 3.6 gate round 3 (claim): the writer claim after a crash costs the same
//! number of object-store requests whatever the age of the namespace.
//!
//! A kill -9 between a commit's manifest body PUT and its pointer create
//! leaves an orphan body at `current + 1`. The next open claims inline and
//! adopts it before serving reads. Each claim round lost to that body used to
//! reload the head through a LIST of the pointer family, which holds one
//! object per version kept for restore points, so the outage grew with the
//! store's age (about 2.4 ms per version on an S3-compatible store). These
//! tests build the same namespace with 100 and with 10,000 versions in the
//! family and pin that the open issues the same requests, LIST pages
//! included, and never lists the manifest directory.

use std::collections::BTreeMap;
use std::fmt;
use std::sync::{Arc, Mutex};

use futures::stream::BoxStream;
use futures::StreamExt;
use namidb_core::id::{NamespaceId, NodeId};
use namidb_core::schema::Schema;
use namidb_core::value::Value as CoreValue;
use namidb_storage::fence::Epoch;
use namidb_storage::ingest::OpenBootstrap;
use namidb_storage::manifest::{ManifestPointer, ManifestStore};
use namidb_storage::{Error, NamespacePaths, NodeWriteRecord, SessionCaches, WriterSession};
use object_store::memory::InMemory;
use object_store::path::Path;
use object_store::{
    CopyOptions, GetOptions, GetResult, ListResult, MultipartUpload, ObjectMeta, ObjectStore,
    ObjectStoreExt, PutMode, PutMultipartOptions, PutOptions, PutPayload, PutResult,
};

/// S3 returns at most this many keys per LIST page.
const LIST_PAGE: usize = 1000;

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
enum Op {
    Get(String),
    Head(String),
    Put(String),
    /// A LIST call: its prefix and how many objects it returned.
    List(String, usize),
}

#[derive(Debug)]
struct CountingStore {
    inner: Arc<dyn ObjectStore>,
    log: Arc<Mutex<Vec<Op>>>,
}

impl CountingStore {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            inner: Arc::new(InMemory::new()),
            log: Arc::new(Mutex::new(Vec::new())),
        })
    }

    fn take_log(&self) -> Vec<Op> {
        std::mem::take(&mut *self.log.lock().unwrap())
    }

    fn record(&self, op: Op) {
        self.log.lock().unwrap().push(op);
    }
}

impl fmt::Display for CountingStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "CountingStore")
    }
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
        let prefix_str = prefix.map(|p| p.as_ref().to_string()).unwrap_or_default();
        let listed = self.inner.list(prefix).collect::<Vec<_>>();
        let log = self.log.clone();
        // Record the call with the number of objects it returned once the
        // caller has drained it (a LIST is paginated by that count).
        futures::stream::once(async move {
            let items = listed.await;
            log.lock().unwrap().push(Op::List(prefix_str, items.len()));
            futures::stream::iter(items)
        })
        .flatten()
        .boxed()
    }

    async fn list_with_delimiter(&self, prefix: Option<&Path>) -> object_store::Result<ListResult> {
        let res = self.inner.list_with_delimiter(prefix).await?;
        self.record(Op::List(
            prefix.map(|p| p.as_ref().to_string()).unwrap_or_default(),
            res.objects.len() + res.common_prefixes.len(),
        ));
        Ok(res)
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

fn paths(name: &str) -> NamespacePaths {
    NamespacePaths::new("tenants", NamespaceId::new(name).unwrap())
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

/// A namespace with SSTs and a WAL tail whose pointer family then grows to
/// `versions` committed versions past the seed (as a store keeping restore
/// points for days does), every body and pointer durable and the advisory at
/// the head. Returns the head version.
async fn aged(store: &Arc<dyn ObjectStore>, ns: &NamespacePaths, versions: u64) -> u64 {
    let mut writer =
        WriterSession::open_with_caches(store.clone(), ns.clone(), SessionCaches::none())
            .await
            .unwrap();
    writer
        .upsert_node("Doc", NodeId::new(), &doc("flushed"))
        .unwrap();
    writer.commit_batch().await.unwrap();
    writer.flush(Schema::empty()).await.unwrap();
    writer
        .upsert_node("Doc", NodeId::new(), &doc("tail"))
        .unwrap();
    writer.commit_batch().await.unwrap();
    drop(writer);
    let loaded = ManifestStore::new(store.clone(), ns.clone())
        .load_current()
        .await
        .unwrap();
    // Later versions carry the same SSTs and WAL closure: only the family
    // grows, which is what made the claim slower with age.
    let mut manifest = (*loaded.manifest).clone();
    let mut pointer = loaded.pointer.clone();
    for _ in 0..versions {
        manifest = manifest.next_version(manifest.writer_id);
        let body = ns.manifest_version(manifest.version);
        store
            .put_opts(
                &body,
                PutPayload::from(serde_json::to_vec(&manifest).unwrap()),
                PutOptions::from(PutMode::Create),
            )
            .await
            .unwrap();
        pointer = ManifestPointer {
            version: manifest.version,
            epoch: manifest.epoch,
            manifest_path: body.as_ref().to_string(),
        };
        store
            .put_opts(
                &ns.pointer_version(manifest.version),
                PutPayload::from(serde_json::to_vec(&pointer).unwrap()),
                PutOptions::from(PutMode::Create),
            )
            .await
            .unwrap();
    }
    store
        .put(
            &ns.current_pointer(),
            PutPayload::from(serde_json::to_vec(&pointer).unwrap()),
        )
        .await
        .unwrap();
    pointer.version
}

/// Leave the orphan body of an interrupted commit at `head + 1`: a complete
/// commit (nothing new to make durable) whose pointer was never created.
async fn plant_orphan(store: &Arc<dyn ObjectStore>, ns: &NamespacePaths) -> u64 {
    let loaded = ManifestStore::new(store.clone(), ns.clone())
        .load_current()
        .await
        .unwrap();
    let orphan = loaded.manifest.next_version(uuid::Uuid::now_v7());
    store
        .put_opts(
            &ns.manifest_version(orphan.version),
            PutPayload::from(serde_json::to_vec(&orphan).unwrap()),
            PutOptions::from(PutMode::Create),
        )
        .await
        .unwrap();
    orphan.version
}

/// The requests of one open over an orphan, with version numbers masked so
/// two namespaces of different ages compare equal.
#[derive(Debug, PartialEq, Eq)]
struct OpenCost {
    gets: usize,
    heads: usize,
    puts: usize,
    lists: usize,
    list_pages: usize,
    manifest_lists: usize,
}

async fn open_over_orphan(versions: u64) -> OpenCost {
    let counting = CountingStore::new();
    let store: Arc<dyn ObjectStore> = counting.clone();
    let ns = paths(&format!("aged-{versions}"));
    let head = aged(&store, &ns, versions).await;
    let orphan = plant_orphan(&store, &ns).await;
    assert_eq!(orphan, head + 1);
    counting.take_log();

    let session = WriterSession::open_prepared(
        store.clone(),
        ns.clone(),
        SessionCaches::none(),
        Default::default(),
        OpenBootstrap::Create,
    )
    .await
    .unwrap()
    .expect("an existing namespace opens");
    assert!(session.is_claimed(), "an orphan is adopted before serving");
    assert_eq!(
        session.manifest_version(),
        orphan + 1,
        "the orphan was adopted exactly once and the claim landed on it"
    );
    assert!(store.head(&ns.pointer_version(orphan)).await.is_ok());
    let log = counting.take_log();
    let mut cost = OpenCost {
        gets: 0,
        heads: 0,
        puts: 0,
        lists: 0,
        list_pages: 0,
        manifest_lists: 0,
    };
    for op in &log {
        match op {
            Op::Get(_) => cost.gets += 1,
            Op::Head(_) => cost.heads += 1,
            Op::Put(_) => cost.puts += 1,
            Op::List(prefix, n) => {
                cost.lists += 1;
                cost.list_pages += n.div_ceil(LIST_PAGE).max(1);
                if prefix.contains("/manifest") {
                    cost.manifest_lists += 1;
                }
            }
        }
    }
    eprintln!("versions={versions} cost={cost:?} log={log:#?}");
    cost
}

/// stress-r2-1: an open over an orphan costs the same requests and LIST
/// pages at 100 and at 10,000 versions, and lists no manifest directory.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_orphan_claim_costs_the_same_at_any_pointer_version() {
    let young = open_over_orphan(100).await;
    let old = open_over_orphan(10_000).await;
    assert_eq!(
        young, old,
        "the claim must not grow with the pointer family"
    );
    assert_eq!(
        old.manifest_lists, 0,
        "the claim must not list the pointer family or the manifest bodies"
    );
}

/// A writer whose base fell below the sweep horizon (a peer claimed and
/// committed past it, and the janitor reclaimed the pointers in between)
/// still learns it is fenced when its next body create loses: the head is
/// found from the advisory, not from `p<base+1>`, which is gone.
#[tokio::test]
async fn a_lost_body_create_below_the_sweep_horizon_is_fenced() {
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let ns = paths("stale-base");
    let ms = ManifestStore::new(store.clone(), ns.clone());
    ms.bootstrap(uuid::Uuid::now_v7()).await.unwrap();
    let (stale, stale_fence) = ms.claim_writer().await.unwrap();
    let (mut peer, peer_fence) = ms.claim_writer().await.unwrap();
    for _ in 0..8 {
        let next = peer.manifest.next_version(peer_fence.writer_id);
        peer = ms.commit(&peer_fence, &peer, next).await.unwrap();
    }
    assert!(peer.manifest.epoch > stale.manifest.epoch);
    // The janitor reclaims every pointer below the advisory's version but
    // a recent window (here, all of them below the head).
    for v in 0..peer.pointer.version {
        store.delete(&ns.pointer_version(v)).await.unwrap();
    }
    let err = ms
        .commit(
            &stale_fence,
            &stale,
            stale.manifest.next_version(stale_fence.writer_id),
        )
        .await
        .unwrap_err();
    match err {
        Error::Fenced { mine, current } => {
            assert_eq!(mine, stale_fence.epoch.as_u64());
            assert_eq!(current, peer.manifest.epoch.as_u64());
        }
        other => panic!("expected Fenced, got {other:?}"),
    }
    assert_eq!(peer_fence.epoch, Epoch(stale_fence.epoch.as_u64() + 1));
}
