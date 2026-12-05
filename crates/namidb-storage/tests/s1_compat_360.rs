//! 3.6 S1: states this build can leave in a bucket, for a 3.6.0 claim.
//!
//! The writer diet and the outcome classification change no object format,
//! so every state a crash of this build can leave must be one a 3.6.0
//! engine claims and repairs. This test writes those states into an
//! S3-compatible bucket; a harness then starts a 3.6.0 engine on the same
//! bucket and checks what it reads (and that it keeps writing):
//!
//! - `s1c-clean`: committed rows, one flush, the advisory still owed;
//! - `s1c-r1`: a commit whose WAL segment and body landed and whose pointer
//!   create never ran (the process died between the two rounds): a 3.6.0
//!   stall repair adopts it;
//! - `s1c-wal`: only the WAL segment of a commit landed;
//! - `s1c-body`: only the manifest body of a commit landed;
//! - `s1c-adopted`: a commit a peer's repair published and this build
//!   reported as committed.
//!
//! It runs only with `NAMIDB_S1_COMPAT_URI` set to the `s3://bucket?..`
//! store URI a multi-tenant server serves (flat layout), and prints one
//! `S1C <ns> must=<keys> may=<keys>` line per namespace: the keys a claim
//! must read and the ones it may read.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use futures::stream::BoxStream;
use namidb_core::id::NodeId;
use namidb_core::value::Value as CoreValue;
use namidb_storage::manifest::ManifestStore;
use namidb_storage::{NamespacePaths, NodeWriteRecord, WriterSession};
use object_store::path::Path;
use object_store::{
    CopyOptions, GetOptions, GetResult, ListResult, MultipartUpload, ObjectMeta, ObjectStore,
    ObjectStoreExt, PutMultipartOptions, PutOptions, PutPayload, PutResult,
};

/// Forwards everything, except that a PUT to a path containing the armed
/// needle never completes (the request is never sent): a process that died
/// with that request outstanding.
#[derive(Debug)]
struct Stall {
    inner: Arc<dyn ObjectStore>,
    needle: Mutex<Option<String>>,
    stalled: AtomicBool,
}

impl std::fmt::Display for Stall {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Stall")
    }
}

#[async_trait::async_trait]
impl ObjectStore for Stall {
    async fn put_opts(
        &self,
        location: &Path,
        payload: PutPayload,
        opts: PutOptions,
    ) -> object_store::Result<PutResult> {
        let stall = self
            .needle
            .lock()
            .unwrap()
            .as_deref()
            .is_some_and(|needle| location.as_ref().contains(needle));
        if stall {
            self.stalled.store(true, Ordering::SeqCst);
            std::future::pending::<()>().await;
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
    let mut properties = BTreeMap::new();
    properties.insert("key".to_string(), CoreValue::Str(key.to_string()));
    NodeWriteRecord {
        properties,
        schema_version: 1,
        ..Default::default()
    }
}

struct Ns {
    stall: Arc<Stall>,
    store: Arc<dyn ObjectStore>,
    paths: NamespacePaths,
}

fn open_ns(uri: &str, name: &str) -> Ns {
    // The multi-tenant server's flat layout: namespaces at the store root.
    let inner = namidb_storage::uri::parse_store(uri).expect("store URI");
    let paths = NamespacePaths::new("", namidb_core::id::NamespaceId::new(name).unwrap());
    let stall = Arc::new(Stall {
        inner,
        needle: Mutex::new(None),
        stalled: AtomicBool::new(false),
    });
    Ns {
        store: stall.clone() as Arc<dyn ObjectStore>,
        stall,
        paths,
    }
}

async fn seeded(ns: &Ns, prefix: &str, commits: usize) -> (WriterSession, Vec<String>) {
    let mut writer = WriterSession::open(ns.store.clone(), ns.paths.clone())
        .await
        .unwrap();
    let mut keys = Vec::new();
    for i in 0..commits {
        let key = format!("{prefix}-{i}");
        writer
            .upsert_node("Doc", NodeId::new(), &doc(&key))
            .unwrap();
        writer.commit_batch().await.unwrap();
        keys.push(key);
    }
    (writer, keys)
}

/// The WAL seq the next commit uses (no flush ran in these namespaces, so
/// the manifest lists every segment).
fn next_seq(writer: &WriterSession) -> u64 {
    writer
        .current_loaded()
        .manifest
        .wal_segments
        .iter()
        .map(|segment| segment.seq)
        .max()
        .expect("seeded commits")
        + 1
}

async fn exists(store: &Arc<dyn ObjectStore>, path: &Path) -> bool {
    store.head(path).await.is_ok()
}

/// Stage `key`, stall every PUT whose path contains `needle`, start the
/// commit, wait until `landed` exist and the stalled PUT was reached, then
/// abandon the commit (the process "dies").
async fn die_mid_commit(
    ns: &Ns,
    mut writer: WriterSession,
    key: &str,
    needle: String,
    landed: Vec<Path>,
) {
    writer.upsert_node("Doc", NodeId::new(), &doc(key)).unwrap();
    *ns.stall.needle.lock().unwrap() = Some(needle);
    let task = tokio::spawn(async move {
        let _ = writer.commit_batch().await;
        writer
    });
    let deadline = std::time::Instant::now() + Duration::from_secs(60);
    loop {
        let mut all = ns.stall.stalled.load(Ordering::SeqCst);
        for path in &landed {
            all &= exists(&ns.store, path).await;
        }
        if all {
            break;
        }
        assert!(
            std::time::Instant::now() < deadline,
            "the commit never got there"
        );
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    task.abort();
    let _ = task.await;
}

fn report(name: &str, must: &[String], may: &[String]) {
    println!("S1C {name} must={} may={}", must.join(","), may.join(","));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn leave_states_for_a_360_claim() {
    let Ok(uri) = std::env::var("NAMIDB_S1_COMPAT_URI") else {
        eprintln!("NAMIDB_S1_COMPAT_URI unset: nothing to leave");
        return;
    };

    // Committed rows, a flush in between, the advisory owed.
    {
        let ns = open_ns(&uri, "s1c-clean");
        let (mut writer, mut keys) = seeded(&ns, "clean", 3).await;
        writer
            .flush(namidb_core::schema::Schema::empty())
            .await
            .unwrap();
        for i in 3..5 {
            let key = format!("clean-{i}");
            writer
                .upsert_node("Doc", NodeId::new(), &doc(&key))
                .unwrap();
            writer.commit_batch().await.unwrap();
            keys.push(key);
        }
        report("s1c-clean", &keys, &[]);
    }

    // Round 1 landed, the pointer create never ran: a stall repair adopts
    // it (the WAL segment holds this commit's exact bytes).
    {
        let ns = open_ns(&uri, "s1c-r1");
        let (writer, keys) = seeded(&ns, "r1", 2).await;
        let next = writer.manifest_version() + 1;
        let wal = next_seq(&writer);
        die_mid_commit(
            &ns,
            writer,
            "r1-stalled",
            ns.paths.pointer_version(next).as_ref().to_string(),
            vec![ns.paths.manifest_version(next), ns.paths.wal_segment(wal)],
        )
        .await;
        report("s1c-r1", &[keys, vec!["r1-stalled".into()]].concat(), &[]);
    }

    // Only the WAL segment landed.
    {
        let ns = open_ns(&uri, "s1c-wal");
        let (writer, keys) = seeded(&ns, "wal", 2).await;
        let next = writer.manifest_version() + 1;
        let wal = next_seq(&writer);
        die_mid_commit(
            &ns,
            writer,
            "wal-stalled",
            ns.paths.manifest_version(next).as_ref().to_string(),
            vec![ns.paths.wal_segment(wal)],
        )
        .await;
        report("s1c-wal", &keys, &["wal-stalled".into()]);
    }

    // Only the manifest body landed.
    {
        let ns = open_ns(&uri, "s1c-body");
        let (writer, keys) = seeded(&ns, "body", 2).await;
        let next = writer.manifest_version() + 1;
        let wal = next_seq(&writer);
        die_mid_commit(
            &ns,
            writer,
            "body-stalled",
            ns.paths.wal_segment(wal).as_ref().to_string(),
            vec![ns.paths.manifest_version(next)],
        )
        .await;
        report("s1c-body", &keys, &["body-stalled".into()]);
    }

    // A commit a peer (of this build) repaired and published while this
    // writer's pointer create was outstanding.
    {
        let ns = open_ns(&uri, "s1c-adopted");
        let (writer, keys) = seeded(&ns, "adopted", 2).await;
        let next = writer.manifest_version() + 1;
        let wal = next_seq(&writer);
        die_mid_commit(
            &ns,
            writer,
            "adopted-stalled",
            ns.paths.pointer_version(next).as_ref().to_string(),
            vec![ns.paths.manifest_version(next), ns.paths.wal_segment(wal)],
        )
        .await;
        *ns.stall.needle.lock().unwrap() = None;
        let peer = ManifestStore::new(ns.store.clone(), ns.paths.clone());
        let (claimed, _) = peer.claim_writer().await.unwrap();
        assert_eq!(claimed.manifest.version, next + 1, "the peer adopted it");
        let mut peer_writer = WriterSession::open(ns.store.clone(), ns.paths.clone())
            .await
            .unwrap();
        peer_writer
            .upsert_node("Doc", NodeId::new(), &doc("adopted-peer"))
            .unwrap();
        peer_writer.commit_batch().await.unwrap();
        report(
            "s1c-adopted",
            &[keys, vec!["adopted-stalled".into(), "adopted-peer".into()]].concat(),
            &[],
        );
    }
}
