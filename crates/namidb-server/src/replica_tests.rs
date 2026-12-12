//! 3.6 c-replica: read replica role, end to end in process (synthetic data).

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;

use axum::body::{to_bytes, Body};
use axum::http::{Request, StatusCode};
use axum::Router;
use namidb_bolt::{Backend, BackendError};
use namidb_core::NamespaceId;
use namidb_storage::{NamespacePaths, WriterSession};
use object_store::memory::InMemory;
use object_store::path::Path;
use object_store::{
    CopyOptions, GetOptions, GetResult, ListResult, ObjectMeta, ObjectStore, PutMultipartOptions,
    PutOptions, PutPayload, PutResult,
};
use tower::ServiceExt;

use crate::replica::{self, ReplicaSettings};
use crate::{build_router, AppState};

/// Delegating store that counts the mutations reaching it, split into
/// retention leases and everything else.
#[derive(Debug, Default)]
struct WriteLog {
    leases: AtomicUsize,
    other: AtomicUsize,
    /// Set: every read fails (the store is unreachable).
    unreachable: std::sync::atomic::AtomicBool,
    // 3.6 cf-replica
    /// GETs and HEADs that reached the store.
    reads: AtomicUsize,
    /// Set: every GET/HEAD takes a few ms (a remote store).
    slow: std::sync::atomic::AtomicBool,
}

impl WriteLog {
    fn check(&self, location: &str) -> object_store::Result<()> {
        if self.unreachable.load(Ordering::SeqCst) {
            return Err(object_store::Error::Generic {
                store: "Recording",
                source: format!("unreachable: {location}").into(),
            });
        }
        Ok(())
    }
}

#[derive(Debug)]
struct Recording {
    inner: Arc<dyn ObjectStore>,
    log: Arc<WriteLog>,
}

impl Recording {
    fn note(&self, location: &Path) {
        if namidb_storage::replica_store::is_lease_path(location) {
            self.log.leases.fetch_add(1, Ordering::SeqCst);
        } else {
            self.log.other.fetch_add(1, Ordering::SeqCst);
        }
    }
}

impl std::fmt::Display for Recording {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Recording")
    }
}

#[async_trait::async_trait]
impl ObjectStore for Recording {
    async fn put_opts(
        &self,
        location: &Path,
        payload: PutPayload,
        opts: PutOptions,
    ) -> object_store::Result<PutResult> {
        self.note(location);
        self.inner.put_opts(location, payload, opts).await
    }
    async fn put_multipart_opts(
        &self,
        location: &Path,
        opts: PutMultipartOptions,
    ) -> object_store::Result<Box<dyn object_store::MultipartUpload>> {
        self.note(location);
        self.inner.put_multipart_opts(location, opts).await
    }
    async fn get_opts(
        &self,
        location: &Path,
        options: GetOptions,
    ) -> object_store::Result<GetResult> {
        self.log.check(location.as_ref())?;
        self.log.reads.fetch_add(1, Ordering::SeqCst);
        if self.log.slow.load(Ordering::SeqCst) {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        self.inner.get_opts(location, options).await
    }
    fn list(
        &self,
        prefix: Option<&Path>,
    ) -> futures::stream::BoxStream<'static, object_store::Result<ObjectMeta>> {
        use futures::StreamExt;
        if let Err(e) = self.log.check("list") {
            return futures::stream::once(async move { Err(e) }).boxed();
        }
        self.inner.list(prefix)
    }
    async fn list_with_delimiter(&self, prefix: Option<&Path>) -> object_store::Result<ListResult> {
        self.log.check("list")?;
        self.inner.list_with_delimiter(prefix).await
    }
    async fn copy_opts(
        &self,
        from: &Path,
        to: &Path,
        options: CopyOptions,
    ) -> object_store::Result<()> {
        self.note(to);
        self.inner.copy_opts(from, to, options).await
    }
    fn delete_stream(
        &self,
        locations: futures::stream::BoxStream<'static, object_store::Result<Path>>,
    ) -> futures::stream::BoxStream<'static, object_store::Result<Path>> {
        use futures::StreamExt;
        let log = Arc::clone(&self.log);
        let counted = locations.inspect(move |location| {
            if let Ok(location) = location {
                if namidb_storage::replica_store::is_lease_path(location) {
                    log.leases.fetch_add(1, Ordering::SeqCst);
                } else {
                    log.other.fetch_add(1, Ordering::SeqCst);
                }
            }
        });
        self.inner.delete_stream(counted.boxed())
    }
}

fn paths(name: &str) -> NamespacePaths {
    NamespacePaths::new("", NamespaceId::new(name).unwrap())
}

fn settings() -> Arc<ReplicaSettings> {
    Arc::new(ReplicaSettings {
        poll_interval: Duration::from_millis(20),
        idle_poll_interval: Duration::from_millis(50),
        max_staleness: Duration::from_secs(5),
        min_version_wait: Duration::from_millis(1500),
        ..ReplicaSettings::default()
    })
}

async fn primary(store: Arc<dyn ObjectStore>, paths: NamespacePaths) -> AppState {
    let namespace = paths.namespace().as_str().to_string();
    let writer = WriterSession::open(store, paths).await.unwrap();
    AppState::new(writer, None, namespace)
}

/// A single-tenant replica state over `store` (the replica's view goes
/// through a recording store, under the read-only wrapper), and the log of
/// what reached the recording store from the replica.
async fn replica_on(
    store: Arc<dyn ObjectStore>,
    paths: NamespacePaths,
    settings: Arc<ReplicaSettings>,
) -> (AppState, Arc<WriteLog>) {
    let log = Arc::new(WriteLog::default());
    let recording: Arc<dyn ObjectStore> = Arc::new(Recording {
        inner: store,
        log: Arc::clone(&log),
    });
    let store = replica::replica_store(recording);
    let namespace = paths.namespace().as_str().to_string();
    let link = replica::open_link(store.clone(), paths.clone(), settings)
        .await
        .unwrap();
    let writer = replica::detached_writer(store, paths, &link).unwrap();
    let state = replica::into_replica_state(AppState::new(writer, None, namespace), link);
    (state, log)
}

struct Answer {
    status: StatusCode,
    body: serde_json::Value,
    version: Option<u64>,
    role: Option<String>,
    lag: Option<u64>,
}

async fn send(app: &Router, request: Request<Body>) -> Answer {
    let response = app.clone().oneshot(request).await.unwrap();
    let status = response.status();
    let (version, role, lag) = {
        let header = |name: &str| {
            response
                .headers()
                .get(name)
                .map(|v| v.to_str().unwrap().to_string())
        };
        (
            header("x-namidb-version").map(|v| v.parse::<u64>().unwrap()),
            header("x-namidb-role"),
            header("x-namidb-replica-lag-ms").map(|v| v.parse::<u64>().unwrap()),
        )
    };
    let bytes = to_bytes(response.into_body(), usize::MAX).await.unwrap();
    let body = serde_json::from_slice(&bytes).unwrap_or(serde_json::Value::Null);
    Answer {
        status,
        body,
        version,
        role,
        lag,
    }
}

async fn cypher(app: &Router, query: &str, min_version: Option<u64>) -> Answer {
    let bytes = serde_json::to_vec(&serde_json::json!({ "query": query })).unwrap();
    let mut request = Request::builder()
        .method("POST")
        .uri("/v0/cypher")
        .header("content-type", "application/json")
        .header(axum::http::header::CONTENT_LENGTH, bytes.len().to_string());
    if let Some(min) = min_version {
        request = request.header("x-namidb-min-version", min.to_string());
    }
    send(app, request.body(Body::from(bytes)).unwrap()).await
}

fn int(answer: &Answer, column: &str) -> i64 {
    answer.body["rows"][0][column]
        .as_i64()
        .unwrap_or_else(|| panic!("{column} in {:?}", answer.body))
}

/// The follower serves every committed version in order and never a torn
/// one: each commit adds one `Doc` and one `Item` together, and every read
/// (with or without a minimum version, during flushes and compactions on
/// the primary) sees them in step at a version that never goes back.
#[tokio::test]
async fn a_replica_sees_every_commit_in_order_and_never_a_torn_state() {
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let paths = paths("rep-order");
    let primary = primary(store.clone(), paths.clone()).await;
    let primary_app = build_router(primary.clone());
    assert_eq!(
        cypher(&primary_app, "CREATE (:Doc {k: 0})", None)
            .await
            .status,
        StatusCode::OK
    );
    let (replica, log) = replica_on(store.clone(), paths.clone(), settings()).await;
    let link = replica.replica.clone().unwrap();
    let (stop_tx, stop_rx) = tokio::sync::watch::channel(false);
    let follow = replica::spawn_follow_loop(Arc::clone(&link), stop_rx);
    let replica_app = build_router(replica.clone());

    // A reader that never asks for a version: monotone and never torn.
    let reader = {
        let app = replica_app.clone();
        let mut stop = stop_tx.subscribe();
        tokio::spawn(async move {
            let mut last = 0u64;
            let mut reads = 0usize;
            loop {
                if *stop.borrow_and_update() {
                    break;
                }
                let answer = cypher(
                    &app,
                    "MATCH (d:Doc) WITH count(d) AS docs \
                     OPTIONAL MATCH (i:Item) RETURN docs, count(i) AS items",
                    None,
                )
                .await;
                assert_eq!(answer.status, StatusCode::OK, "{:?}", answer.body);
                assert_eq!(answer.role.as_deref(), Some("replica"));
                assert!(answer.lag.is_some());
                let version = answer.version.unwrap();
                assert!(
                    version >= last,
                    "a replica read went back: {version} < {last}"
                );
                last = version;
                assert_eq!(
                    int(&answer, "docs"),
                    int(&answer, "items") + 1,
                    "torn read at version {version}"
                );
                reads += 1;
                tokio::task::yield_now().await;
            }
            reads
        })
    };

    let mut previous = 0u64;
    for i in 1..=24i64 {
        let written = cypher(
            &primary_app,
            &format!("CREATE (:Doc {{k: {i}}})-[:R]->(:Item {{k: {i}}})"),
            None,
        )
        .await;
        assert_eq!(written.status, StatusCode::OK, "{:?}", written.body);
        let version = written.version.unwrap();
        assert!(version > previous);
        previous = version;
        // Read-your-writes through the replica.
        let read = cypher(
            &replica_app,
            "MATCH (d:Doc) WITH count(d) AS docs \
             OPTIONAL MATCH (i:Item) RETURN docs, count(i) AS items",
            Some(version),
        )
        .await;
        assert_eq!(read.status, StatusCode::OK, "{:?}", read.body);
        assert!(read.version.unwrap() >= version);
        assert_eq!(int(&read, "docs"), i + 1);
        assert_eq!(int(&read, "items"), i);
        // Exercise flush (WAL prefix retired) and compaction on the primary
        // while the replica serves.
        if i % 6 == 0 {
            let mut w = primary.writer.lock().await;
            let schema = w.snapshot().manifest().manifest.schema.clone();
            w.flush(schema.clone()).await.unwrap();
            if i % 12 == 0 {
                w.compact_l0(&schema).await.unwrap();
            }
            primary.snapshot.store(w.owned_snapshot());
        }
    }
    // Every version, in order: refreshed after each commit, a follower
    // publishes exactly the committed sequence.
    let mut seen = link.follower.subscribe();
    let mut versions = Vec::new();
    for i in 0..5i64 {
        let written = cypher(
            &primary_app,
            &format!("CREATE (:Doc {{k: {}}})-[:R]->(:Item {{k: 0}})", 100 + i),
            None,
        )
        .await;
        let version = written.version.unwrap();
        assert!(link
            .follower
            .await_version(version, Duration::from_secs(5))
            .await
            .unwrap());
        versions.push(*seen.borrow_and_update());
        assert!(versions.windows(2).all(|w| w[0] < w[1]), "{versions:?}");
    }
    stop_tx.send(true).unwrap();
    let reads = reader.await.unwrap();
    assert!(reads > 0);
    follow.await.unwrap();
    // The replica wrote nothing but its lease.
    assert_eq!(log.other.load(Ordering::SeqCst), 0);
    assert!(log.leases.load(Ordering::SeqCst) >= 1);
}

/// `X-NamiDB-Min-Version` waits for a version committed meanwhile, and a
/// version nobody commits answers 503 `replica_behind` at the budget with
/// the replica's version.
#[tokio::test]
async fn min_version_waits_then_answers_replica_behind() {
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let paths = paths("rep-minv");
    let primary_app = build_router(primary(store.clone(), paths.clone()).await);
    let first = cypher(&primary_app, "CREATE (:Doc {k: 1})", None).await;
    let v1 = first.version.unwrap();
    let mut s = (*settings()).clone();
    s.min_version_wait = Duration::from_millis(400);
    let (replica, _) = replica_on(store.clone(), paths.clone(), Arc::new(s)).await;
    let replica_app = build_router(replica);

    // Committed 100 ms into the wait: served.
    let writer = {
        let app = primary_app.clone();
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(100)).await;
            cypher(&app, "CREATE (:Doc {k: 2})", None)
                .await
                .version
                .unwrap()
        })
    };
    let read = cypher(
        &replica_app,
        "MATCH (d:Doc) RETURN count(d) AS c",
        Some(v1 + 1),
    )
    .await;
    let v2 = writer.await.unwrap();
    assert_eq!(read.status, StatusCode::OK, "{:?}", read.body);
    assert!(read.version.unwrap() > v1);
    assert_eq!(int(&read, "c"), 2);

    // Never committed: refused at the budget, typed and retryable.
    let started = std::time::Instant::now();
    let behind = cypher(
        &replica_app,
        "MATCH (d:Doc) RETURN count(d) AS c",
        Some(v2 + 50),
    )
    .await;
    assert!(started.elapsed() >= Duration::from_millis(350));
    assert!(started.elapsed() < Duration::from_secs(5));
    assert_eq!(behind.status, StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(behind.body["code"], "replica_behind");
    assert_eq!(behind.body["min_version"], v2 + 50);
    assert_eq!(behind.version, Some(v2));
    assert_eq!(behind.role.as_deref(), Some("replica"));
    // A malformed minimum is ignored, as on a primary.
    let bytes = serde_json::to_vec(&serde_json::json!({ "query": "RETURN 1 AS one" })).unwrap();
    let request = Request::builder()
        .method("POST")
        .uri("/v0/cypher")
        .header("content-type", "application/json")
        .header("x-namidb-min-version", "soon")
        .header(axum::http::header::CONTENT_LENGTH, bytes.len().to_string())
        .body(Body::from(bytes))
        .unwrap();
    assert_eq!(send(&replica_app, request).await.status, StatusCode::OK);
}

/// Every write surface of a replica answers "not the primary" (HTTP 421
/// `not_primary`, Bolt `NotALeader`) before anything runs, and nothing but
/// the lease ever reaches the store.
#[tokio::test]
async fn every_write_surface_is_refused_and_nothing_is_written() {
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let paths = paths("rep-refuse");
    let primary_app = build_router(primary(store.clone(), paths.clone()).await);
    cypher(&primary_app, "CREATE (:Doc {k: 1})", None).await;
    let refused_before = namidb_storage::replica_store::refused_writes();
    let (replica, log) = replica_on(store.clone(), paths.clone(), settings()).await;
    let app = build_router(replica.clone());
    let version_before = replica.snapshot.manifest_version();

    for query in [
        "CREATE (:Doc {k: 2})",
        "MATCH (d:Doc) SET d.k = 3",
        "MATCH (d:Doc) DETACH DELETE d",
        "MERGE (:Doc {k: 4})",
        "CREATE INDEX FOR (d:Doc) ON (d.k)",
        "CREATE CONSTRAINT FOR (d:Doc) REQUIRE d.k IS UNIQUE",
        "DROP CONSTRAINT doc_k IF EXISTS",
        "UNWIND range(1, 3) AS i CALL { WITH i CREATE (:Doc {k: i}) } IN TRANSACTIONS OF 1 ROWS",
    ] {
        let answer = cypher(&app, query, None).await;
        assert_eq!(
            answer.status,
            StatusCode::MISDIRECTED_REQUEST,
            "{query}: {:?}",
            answer.body
        );
        assert_eq!(answer.body["code"], "not_primary", "{query}");
        assert_eq!(answer.role.as_deref(), Some("replica"));
        let message = answer.body["error"].as_str().unwrap();
        assert!(!message.contains("://") && !message.contains("127.0.0.1"));
    }
    // Reads still work.
    let read = cypher(&app, "MATCH (d:Doc) RETURN count(d) AS c", None).await;
    assert_eq!(read.status, StatusCode::OK);
    assert_eq!(int(&read, "c"), 1);
    // Admin routes that write are refused; the query list is served.
    for uri in [
        "/v0/admin/flush",
        "/v0/admin/compact",
        "/v0/admin/sweep",
        "/v0/admin/backup",
    ] {
        let request = Request::builder()
            .method("POST")
            .uri(uri)
            .header("content-type", "application/json")
            .body(Body::from("{}"))
            .unwrap();
        let answer = send(&app, request).await;
        assert_eq!(answer.status, StatusCode::MISDIRECTED_REQUEST, "{uri}");
    }
    let request = Request::builder()
        .uri("/v0/admin/queries")
        .body(Body::empty())
        .unwrap();
    assert_eq!(send(&app, request).await.status, StatusCode::OK);

    // Bolt: write statements and write-mode BEGIN.
    let backend =
        crate::bolt::ServerBackend::new(replica.clone(), Arc::new(std::sync::Mutex::new(None)));
    let refused = backend
        .run("CREATE (:Doc {k: 9})", Default::default())
        .await
        .unwrap_err();
    assert!(
        matches!(refused, BackendError::NotALeader(_)),
        "{refused:?}"
    );
    assert_eq!(refused.code(), "Neo.ClientError.Cluster.NotALeader");
    let refused = backend
        .run("CREATE INDEX FOR (d:Doc) ON (d.k)", Default::default())
        .await
        .unwrap_err();
    assert!(
        matches!(refused, BackendError::NotALeader(_)),
        "{refused:?}"
    );
    let refused = backend.begin_tx().await.unwrap_err();
    assert!(
        matches!(refused, BackendError::NotALeader(_)),
        "{refused:?}"
    );
    // A read-mode transaction serves; a write inside it keeps the access
    // mode error.
    backend.begin_tx_on_mode(None, true).await.unwrap();
    let rows = backend
        .run_in_tx("MATCH (d:Doc) RETURN count(d) AS c", Default::default())
        .await
        .unwrap();
    assert_eq!(rows.rows.len(), 1);
    assert!(backend
        .run_in_tx("CREATE (:Doc)", Default::default())
        .await
        .is_err());
    backend.rollback_tx().await.unwrap();
    let read = backend
        .run("MATCH (d:Doc) RETURN count(d) AS c", Default::default())
        .await
        .unwrap();
    assert_eq!(read.rows.len(), 1);

    assert_eq!(replica.snapshot.manifest_version(), version_before);
    assert_eq!(
        log.other.load(Ordering::SeqCst),
        0,
        "a replica wrote a namespace object"
    );
    assert_eq!(
        namidb_storage::replica_store::refused_writes(),
        refused_before,
        "a write reached the replica store"
    );
}

/// Bolt bookmarks: a replica waits for the bookmarked version (and refuses
/// with `BookmarkTimeout` when it never comes); foreign bookmarks are
/// ignored.
#[tokio::test]
async fn bolt_bookmarks_wait_on_a_replica() {
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let paths = paths("rep-bolt");
    let primary_app = build_router(primary(store.clone(), paths.clone()).await);
    cypher(&primary_app, "CREATE (:Doc {k: 1})", None).await;
    let mut s = (*settings()).clone();
    s.min_version_wait = Duration::from_millis(300);
    let (replica, _) = replica_on(store.clone(), paths.clone(), Arc::new(s)).await;
    let backend =
        crate::bolt::ServerBackend::new(replica.clone(), Arc::new(std::sync::Mutex::new(None)));
    let v2 = cypher(&primary_app, "CREATE (:Doc {k: 2})", None)
        .await
        .version
        .unwrap();
    let bookmark = |raw: &str| namidb_bolt::Bookmark::parse(raw).unwrap();
    backend
        .await_version(None, &[bookmark(&format!("namidb:rep-bolt:v{v2}"))])
        .await
        .unwrap();
    assert!(replica.snapshot.manifest_version() >= v2);
    // Another database's bookmark does not make it wait.
    backend
        .await_version(None, &[bookmark("namidb:other:v999999")])
        .await
        .unwrap();
    let late = backend
        .await_version(None, &[bookmark(&format!("namidb:rep-bolt:v{}", v2 + 40))])
        .await
        .unwrap_err();
    assert!(matches!(late, BackendError::BookmarkTimeout(_)), "{late:?}");
    assert_eq!(
        late.code(),
        "Neo.TransientError.Transaction.BookmarkTimeout"
    );
}

/// The primary compacts and sweeps under the replica's reads: a read in
/// flight on the old version and reads after the refresh both succeed.
#[tokio::test]
async fn primary_compaction_and_sweep_during_replica_reads() {
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let paths = paths("rep-sweep");
    let primary = primary(store.clone(), paths.clone()).await;
    let primary_app = build_router(primary.clone());
    for i in 0..3 {
        cypher(&primary_app, &format!("CREATE (:Doc {{k: {i}}})"), None).await;
        let mut w = primary.writer.lock().await;
        let schema = w.snapshot().manifest().manifest.schema.clone();
        w.flush(schema).await.unwrap();
        primary.snapshot.store(w.owned_snapshot());
    }
    let (replica, _) = replica_on(store.clone(), paths.clone(), settings()).await;
    let app = build_router(replica.clone());
    let in_flight = replica.snapshot.load();
    {
        let mut w = primary.writer.lock().await;
        let schema = w.snapshot().manifest().manifest.schema.clone();
        w.compact_l0(&schema).await.unwrap();
        primary.snapshot.store(w.owned_snapshot());
    }
    let after = cypher(&primary_app, "CREATE (:Doc {k: 9})", None).await;
    let ms = namidb_storage::ManifestStore::new(store.clone(), paths.clone());
    let horizon = primary.snapshot.retention_horizon();
    namidb_storage::sweep_orphans(&ms, horizon, Duration::ZERO, 4, true)
        .await
        .unwrap();
    // The old version still reads (its files are leased).
    assert_eq!(in_flight.borrow().scan_label("Doc").await.unwrap().len(), 3);
    drop(in_flight);
    let read = cypher(&app, "MATCH (d:Doc) RETURN count(d) AS c", after.version).await;
    assert_eq!(read.status, StatusCode::OK, "{:?}", read.body);
    assert_eq!(int(&read, "c"), 4);
    namidb_storage::sweep_orphans(
        &ms,
        primary.snapshot.retention_horizon(),
        Duration::ZERO,
        4,
        true,
    )
    .await
    .unwrap();
    let read = cypher(&app, "MATCH (d:Doc) RETURN count(d) AS c", None).await;
    assert_eq!(int(&read, "c"), 4);
}

/// Restarting either side: a new replica opens at the newest version; a
/// primary that restarts (claims the namespace again) is followed on.
#[tokio::test]
async fn restart_of_primary_or_replica_is_followed() {
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let paths = paths("rep-restart");
    let first = primary(store.clone(), paths.clone()).await;
    let primary_app = build_router(first.clone());
    cypher(&primary_app, "CREATE (:Doc {k: 1})", None).await;
    let (replica, _) = replica_on(store.clone(), paths.clone(), settings()).await;
    let app = build_router(replica.clone());
    assert_eq!(
        int(
            &cypher(&app, "MATCH (d:Doc) RETURN count(d) AS c", None).await,
            "c"
        ),
        1
    );

    // The primary restarts: the old session goes, a new one claims.
    drop(primary_app);
    drop(first);
    let second = primary(store.clone(), paths.clone()).await;
    let primary_app = build_router(second);
    let written = cypher(&primary_app, "CREATE (:Doc {k: 2})", None).await;
    let read = cypher(&app, "MATCH (d:Doc) RETURN count(d) AS c", written.version).await;
    assert_eq!(read.status, StatusCode::OK, "{:?}", read.body);
    assert_eq!(int(&read, "c"), 2);

    // The replica restarts: it releases its lease and a new one opens at
    // the head.
    replica.replica.as_ref().unwrap().release().await;
    drop(app);
    drop(replica);
    let written = cypher(&primary_app, "CREATE (:Doc {k: 3})", None).await;
    let (replica, _) = replica_on(store.clone(), paths.clone(), settings()).await;
    assert_eq!(
        replica.snapshot.manifest_version(),
        written.version.unwrap()
    );
    let app = build_router(replica);
    assert_eq!(
        int(
            &cypher(&app, "MATCH (d:Doc) RETURN count(d) AS c", None).await,
            "c"
        ),
        3
    );
}

/// Readiness reports role, version and lag; a store that stops answering
/// turns it (and reads past the staleness bound) into 503 `replica_stale`.
#[tokio::test]
async fn health_reports_lag_and_goes_stale_without_the_store() {
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let paths = paths("rep-health");
    let primary_app = build_router(primary(store.clone(), paths.clone()).await);
    cypher(&primary_app, "CREATE (:Doc {k: 1})", None).await;
    let mut s = (*settings()).clone();
    s.max_staleness = Duration::from_millis(200);
    s.min_version_wait = Duration::from_millis(200);
    let (replica, log) = replica_on(store.clone(), paths.clone(), Arc::new(s)).await;
    let app = build_router(replica.clone());
    let health = send(
        &app,
        Request::builder()
            .uri("/v0/health")
            .body(Body::empty())
            .unwrap(),
    )
    .await;
    assert_eq!(health.status, StatusCode::OK, "{:?}", health.body);
    assert_eq!(health.body["role"], "replica");
    assert_eq!(
        health.body["manifest_version"],
        replica.snapshot.manifest_version()
    );
    // 3.7: the stamp of the version the replica serves.
    let stamp = replica
        .snapshot
        .load()
        .manifest()
        .manifest
        .storage_format
        .clone()
        .expect("a stamped manifest");
    assert_eq!(
        health.body["namespace_storage_format"]["min_reader_version"], stamp.min_reader_version,
        "{:?}",
        health.body
    );
    assert_eq!(
        health.body["namespace_storage_format"]["version"],
        stamp.version
    );
    assert!(health.body["lag_ms"].as_u64().unwrap() < 200);

    // The store becomes unreachable: the head cannot be confirmed any more.
    log.unreachable.store(true, Ordering::SeqCst);
    tokio::time::sleep(Duration::from_millis(300)).await;
    let health = send(
        &app,
        Request::builder()
            .uri("/v0/health")
            .body(Body::empty())
            .unwrap(),
    )
    .await;
    assert_eq!(
        health.status,
        StatusCode::SERVICE_UNAVAILABLE,
        "{:?}",
        health.body
    );
    assert_eq!(health.body["stale"], true);
    let read = cypher(&app, "RETURN 1 AS one", None).await;
    assert_eq!(read.status, StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(read.body["code"], "replica_stale");
    // Reachable again: the next read confirms the head and is served.
    log.unreachable.store(false, Ordering::SeqCst);
    let read = cypher(&app, "RETURN 1 AS one", None).await;
    assert_eq!(read.status, StatusCode::OK, "{:?}", read.body);
}

/// E: with a primary URL, a replica learns of a commit from the primary's
/// head long-poll, long before its (here one minute) store poll interval.
#[tokio::test]
async fn the_head_long_poll_carries_commits_to_the_replica() {
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let paths = paths("rep-poll");
    let primary_state = primary(store.clone(), paths.clone()).await;
    let primary_app = build_router(primary_state.clone());
    cypher(&primary_app, "CREATE (:Doc {k: 1})", None).await;
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let server = tokio::spawn(std::future::IntoFuture::into_future(axum::serve(
        listener,
        primary_app.clone(),
    )));

    // The route itself: waits for a newer version, or answers at the wait.
    let v1 = primary_state.snapshot.manifest_version();
    let quick = send(
        &primary_app,
        Request::builder()
            .uri(format!("/v0/replication/head?after={v1}&wait_ms=100"))
            .body(Body::empty())
            .unwrap(),
    )
    .await;
    assert_eq!(quick.status, StatusCode::OK);
    assert_eq!(quick.body["version"], v1);
    assert_eq!(quick.body["role"], "primary");

    let mut s = (*settings()).clone();
    s.poll_interval = Duration::from_secs(60);
    s.idle_poll_interval = Duration::from_secs(60);
    s.primary_url = Some(format!("http://{addr}"));
    s.head_wait = Duration::from_secs(10);
    let (replica, _) = replica_on(store.clone(), paths.clone(), Arc::new(s)).await;
    let link = replica.replica.clone().unwrap();
    let (stop_tx, stop_rx) = tokio::sync::watch::channel(false);
    let follow = replica::spawn_follow_loop(Arc::clone(&link), stop_rx);
    tokio::time::sleep(Duration::from_millis(100)).await;
    let written = cypher(&primary_app, "CREATE (:Doc {k: 2})", None).await;
    let version = written.version.unwrap();
    let mut seen = link.follower.subscribe();
    let reached = tokio::time::timeout(Duration::from_secs(5), seen.wait_for(|v| *v >= version))
        .await
        .is_ok();
    assert!(reached, "the replica did not follow the long-poll");
    stop_tx.send(true).unwrap();
    follow.await.unwrap();
    server.abort();
}

/// Multi-tenant replica: a missing namespace is 404 and never created; an
/// existing one is followed and its writes refused.
#[tokio::test]
async fn multi_tenant_replica_never_creates_a_namespace() {
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    // A namespace written by a primary.
    let primary_app = build_router(primary(store.clone(), paths("rep-mt")).await);
    cypher(&primary_app, "CREATE (:Doc {k: 1})", None).await;

    let log = Arc::new(WriteLog::default());
    let recording: Arc<dyn ObjectStore> = Arc::new(Recording {
        inner: store.clone(),
        log: Arc::clone(&log),
    });
    let metrics = crate::metrics::Metrics::new("test", Duration::ZERO);
    let registry = crate::registry::NamespaceRegistry::new(
        replica::replica_store(recording),
        String::new(),
        0,
        Duration::from_secs(3600),
        metrics.clone(),
        crate::registry::MaintenanceConfig::default(),
    )
    .with_replica(settings());
    let shared = crate::shared::SharedAppState::new(
        Arc::new(registry),
        Arc::new(crate::auth::AuthConfig::open()),
        metrics,
        Duration::ZERO,
        Duration::ZERO,
        0,
        0,
        Duration::ZERO,
        0,
        0,
        Duration::ZERO,
        "rep-mt".into(),
    );
    let app = crate::build_multi_tenant_router(shared.clone());
    let post = |uri: &'static str, query: &'static str| {
        let bytes = serde_json::to_vec(&serde_json::json!({ "query": query })).unwrap();
        Request::builder()
            .method("POST")
            .uri(uri)
            .header("content-type", "application/json")
            .header(axum::http::header::CONTENT_LENGTH, bytes.len().to_string())
            .body(Body::from(bytes))
            .unwrap()
    };
    let missing = send(&app, post("/rep-missing/v0/cypher", "RETURN 1 AS one")).await;
    assert_eq!(missing.status, StatusCode::NOT_FOUND, "{:?}", missing.body);
    assert_eq!(missing.body["code"], "namespace_not_found");
    let read = send(
        &app,
        post("/rep-mt/v0/cypher", "MATCH (d:Doc) RETURN count(d) AS c"),
    )
    .await;
    assert_eq!(read.status, StatusCode::OK, "{:?}", read.body);
    assert_eq!(int(&read, "c"), 1);
    assert_eq!(read.role.as_deref(), Some("replica"));
    let write = send(&app, post("/rep-mt/v0/cypher", "CREATE (:Doc {k: 2})")).await;
    assert_eq!(write.status, StatusCode::MISDIRECTED_REQUEST);
    let admin = send(&app, post("/rep-mt/v0/admin/flush", "")).await;
    assert_eq!(admin.status, StatusCode::MISDIRECTED_REQUEST);
    let health = send(
        &app,
        Request::builder()
            .uri("/rep-mt/v0/health")
            .body(Body::empty())
            .unwrap(),
    )
    .await;
    assert_eq!(health.status, StatusCode::OK);
    assert_eq!(health.body["role"], "replica");
    // Nothing was created for the missing namespace, nothing written at all
    // but leases.
    use futures::TryStreamExt;
    let created: Vec<_> = store
        .list(Some(&Path::from("rep-missing")))
        .try_collect()
        .await
        .unwrap();
    assert!(created.is_empty());
    assert_eq!(log.other.load(Ordering::SeqCst), 0);
    // Eviction-style quiesce releases the lease.
    let ns = shared.registry.get_if_open("rep-mt").await.unwrap();
    let link = ns.replica.clone().unwrap();
    drop(ns);
    link.release().await;
    assert!(link.follower.lease_version().await.is_none());
}

// ---------------------------------------------------------------------------
// 3.6 cf-replica: follow loop pacing, staleness bound, early refusals.

/// A stand-in primary head route: `ahead` answers a version above `after`
/// at once (a primary on another store); otherwise it holds the long-poll
/// for its `wait_ms` and answers `after` (an idle primary). Counts requests.
async fn stub_primary(ahead: bool) -> (String, Arc<AtomicUsize>, tokio::task::JoinHandle<()>) {
    use std::collections::HashMap;
    let hits = Arc::new(AtomicUsize::new(0));
    let counted = Arc::clone(&hits);
    let app = Router::new().route(
        "/v0/replication/head",
        axum::routing::get(
            move |axum::extract::Query(q): axum::extract::Query<HashMap<String, String>>| {
                let counted = Arc::clone(&counted);
                async move {
                    counted.fetch_add(1, Ordering::SeqCst);
                    let num = |k: &str| q.get(k).and_then(|v| v.parse::<u64>().ok()).unwrap_or(0);
                    let after = num("after");
                    if ahead {
                        return axum::Json(serde_json::json!({ "version": after + 1 }));
                    }
                    tokio::time::sleep(Duration::from_millis(num("wait_ms").min(25_000))).await;
                    axum::Json(serde_json::json!({ "version": after }))
                }
            },
        ),
    );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let server = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    (format!("http://{addr}"), hits, server)
}

/// REP-2: a primary that keeps announcing a version the replica's store
/// does not show (another store or root) must not turn the follow loop
/// into a busy loop: the asks are spaced, then the loop polls the store.
#[tokio::test]
async fn a_primary_ahead_of_the_store_does_not_spin_the_follow_loop() {
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let paths = paths("rep-ahead");
    let primary_app = build_router(primary(store.clone(), paths.clone()).await);
    cypher(&primary_app, "CREATE (:Doc {k: 1})", None).await;
    let (url, hits, server) = stub_primary(true).await;
    let mut s = (*settings()).clone();
    s.poll_interval = Duration::from_millis(100);
    s.idle_poll_interval = Duration::from_secs(4);
    s.primary_url = Some(url);
    s.head_wait = Duration::from_secs(10);
    let (replica, log) = replica_on(store.clone(), paths.clone(), Arc::new(s)).await;
    let link = replica.replica.clone().unwrap();
    let (stop_tx, stop_rx) = tokio::sync::watch::channel(false);
    let reads_before = log.reads.load(Ordering::SeqCst);
    let follow = replica::spawn_follow_loop(Arc::clone(&link), stop_rx);
    tokio::time::sleep(Duration::from_secs(1)).await;
    stop_tx.send(true).unwrap();
    follow.await.unwrap();
    server.abort();
    let asked = hits.load(Ordering::SeqCst);
    assert!(asked <= 12, "{asked} head asks in 1 s");
    let reads = log.reads.load(Ordering::SeqCst) - reads_before;
    assert!(reads <= 40, "{reads} store reads in 1 s");
}

/// REP-3 (a): long-poll mode keeps the staleness bound against an idle
/// primary that holds every long-poll for as long as it is asked to: the
/// wait is capped at half the bound, so the store check comes in time,
/// and reads are served (even with a zero version wait).
#[tokio::test]
async fn long_poll_mode_keeps_the_staleness_bound_with_an_idle_primary() {
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let paths = paths("rep-idle");
    let primary_app = build_router(primary(store.clone(), paths.clone()).await);
    cypher(&primary_app, "CREATE (:Doc {k: 1})", None).await;
    let (url, _hits, server) = stub_primary(false).await;
    let mut s = (*settings()).clone();
    s.poll_interval = Duration::from_secs(60);
    s.idle_poll_interval = Duration::from_secs(60);
    s.max_staleness = Duration::from_millis(600);
    s.min_version_wait = Duration::ZERO;
    s.primary_url = Some(url);
    s.head_wait = Duration::from_secs(25);
    let (replica, _) = replica_on(store.clone(), paths.clone(), Arc::new(s)).await;
    let app = build_router(replica.clone());
    let link = replica.replica.clone().unwrap();
    let (stop_tx, stop_rx) = tokio::sync::watch::channel(false);
    let follow = replica::spawn_follow_loop(Arc::clone(&link), stop_rx);
    let mut worst = 0;
    for _ in 0..40 {
        tokio::time::sleep(Duration::from_millis(50)).await;
        worst = worst.max(link.lag_ms());
    }
    assert!(worst < 600, "head unconfirmed for {worst} ms");
    let read = cypher(&app, "MATCH (d:Doc) RETURN count(d) AS c", None).await;
    assert_eq!(read.status, StatusCode::OK, "{:?}", read.body);
    stop_tx.send(true).unwrap();
    follow.await.unwrap();
    server.abort();
}

/// REP-3 (b, c): a stale read refreshes inline even with a zero version
/// wait, and concurrent stale reads share one head check instead of
/// queueing one store round trip each.
#[tokio::test]
async fn stale_reads_refresh_once_and_a_zero_wait_does_not_cancel_it() {
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let paths = paths("rep-stale");
    let primary_app = build_router(primary(store.clone(), paths.clone()).await);
    cypher(&primary_app, "CREATE (:Doc {k: 1})", None).await;
    let mut s = (*settings()).clone();
    s.max_staleness = Duration::from_millis(200);
    s.min_version_wait = Duration::ZERO;
    let (replica, log) = replica_on(store.clone(), paths.clone(), Arc::new(s)).await;
    log.slow.store(true, Ordering::SeqCst);
    let app = build_router(replica.clone());
    tokio::time::sleep(Duration::from_millis(300)).await;
    let read = cypher(&app, "RETURN 1 AS one", None).await;
    assert_eq!(read.status, StatusCode::OK, "{:?}", read.body);

    let link = replica.replica.clone().unwrap();
    tokio::time::sleep(Duration::from_millis(300)).await;
    let before = log.reads.load(Ordering::SeqCst);
    let admitted = futures::future::join_all((0..32).map(|_| link.admit(None))).await;
    assert!(admitted.iter().all(Result::is_ok), "{admitted:?}");
    let reads = log.reads.load(Ordering::SeqCst) - before;
    assert!(reads <= 4, "32 stale reads cost {reads} store reads");
}

/// REP-8: a write sent to a replica with a read-your-writes version is
/// refused as `not_primary` at once, not after the version wait.
#[tokio::test]
async fn a_write_is_refused_before_the_version_wait() {
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let paths = paths("rep-early");
    let primary_app = build_router(primary(store.clone(), paths.clone()).await);
    cypher(&primary_app, "CREATE (:Doc {k: 1})", None).await;
    let (replica, _) = replica_on(store.clone(), paths.clone(), settings()).await;
    let app = build_router(replica.clone());
    let future = replica.snapshot.manifest_version() + 1000;
    let started = std::time::Instant::now();
    let write = cypher(&app, "MATCH (d:Doc) SET d.k = 2", Some(future)).await;
    assert_eq!(
        write.status,
        StatusCode::MISDIRECTED_REQUEST,
        "{:?}",
        write.body
    );
    assert_eq!(write.body["code"], "not_primary");
    assert!(
        started.elapsed() < Duration::from_millis(1000),
        "{:?}",
        started.elapsed()
    );
    // EXPLAIN of a write runs nothing and is still answered.
    let explain = cypher(&app, "EXPLAIN CREATE (:Doc {k: 3})", None).await;
    assert_ne!(
        explain.status,
        StatusCode::MISDIRECTED_REQUEST,
        "{:?}",
        explain.body
    );
    // A read with the same version still waits and answers replica_behind.
    let read = cypher(&app, "MATCH (d:Doc) RETURN count(d) AS c", Some(future)).await;
    assert_eq!(read.status, StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(read.body["code"], "replica_behind");

    // Bolt: a write auto-commit RUN or write BEGIN with bookmarks is
    // refused before the wait.
    let backend =
        crate::bolt::ServerBackend::new(replica.clone(), Arc::new(std::sync::Mutex::new(None)));
    let refused = backend
        .refuse_before_bookmark_wait(None, false, Some("CREATE (:Doc {k: 4})"))
        .await
        .expect("a write is refused early");
    assert_eq!(refused.code(), "Neo.ClientError.Cluster.NotALeader");
    assert!(backend
        .refuse_before_bookmark_wait(None, false, Some("MATCH (d:Doc) RETURN d"))
        .await
        .is_none());
    assert!(backend
        .refuse_before_bookmark_wait(None, false, None)
        .await
        .is_some());
    assert!(backend
        .refuse_before_bookmark_wait(None, true, None)
        .await
        .is_none());
}

/// REP-4, REP-5: on a replica, Bolt ROUTE names no writer (or the primary
/// when its address is configured); a write BEGIN served as a read
/// transaction gets the read budget, and a write inside it is a routing
/// error (`NotALeader`), not `AccessMode`.
#[tokio::test]
async fn bolt_on_a_replica_routes_writes_away_and_reads_under_the_read_budget() {
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let paths = paths("rep-route");
    let primary_app = build_router(primary(store.clone(), paths.clone()).await);
    cypher(&primary_app, "CREATE (:Doc {k: 1})", None).await;
    let mut s = (*settings()).clone();
    s.write_begin_as_read = true;
    let (replica, _) = replica_on(store.clone(), paths.clone(), Arc::new(s.clone())).await;
    let backend =
        crate::bolt::ServerBackend::new(replica.clone(), Arc::new(std::sync::Mutex::new(None)));
    assert_eq!(backend.route_writers(), Some(Vec::new()));
    s.primary_bolt_address = Some("primary.internal:7687".into());
    assert_eq!(
        replica::route_writers(&s),
        Some(vec!["primary.internal:7687".to_string()])
    );

    let config = namidb_bolt::TxConfig {
        timeout: Some(Duration::from_secs(600)),
        metadata: None,
    };
    let budget = backend
        .begin_tx_with_config(None, false, &config)
        .await
        .unwrap();
    let read_budget =
        crate::bolt_timeout::tx_budget(&config, true, replica.write_timeout, replica.query_timeout);
    assert_eq!(budget, read_budget);
    let rows = backend
        .run_in_tx("MATCH (d:Doc) RETURN count(d) AS c", Default::default())
        .await;
    assert!(rows.is_ok(), "{:?}", rows.err());
    let write = backend
        .run_in_tx("CREATE (:Doc {k: 2})", Default::default())
        .await
        .unwrap_err();
    assert_eq!(
        write.code(),
        "Neo.ClientError.Cluster.NotALeader",
        "{write:?}"
    );
    backend.rollback_tx().await.unwrap();
}

/// REP-6: once a replica link is released (eviction, shutdown), a request
/// still holding it never writes a lease again.
#[tokio::test]
async fn a_released_link_never_writes_a_lease_again() {
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let paths = paths("rep-closed");
    let primary_app = build_router(primary(store.clone(), paths.clone()).await);
    cypher(&primary_app, "CREATE (:Doc {k: 1})", None).await;
    let (replica, log) = replica_on(store.clone(), paths.clone(), settings()).await;
    let link = replica.replica.clone().unwrap();
    link.release().await;
    let leases = log.leases.load(Ordering::SeqCst);
    cypher(&primary_app, "CREATE (:Doc {k: 2})", None).await;
    let _ = link.admit(None).await;
    let _ = link
        .admit(Some(replica.snapshot.manifest_version() + 1))
        .await;
    link.follower.maintain().await;
    assert_eq!(log.leases.load(Ordering::SeqCst), leases);
    assert!(link.follower.lease_version().await.is_none());
}

/// 3.8 W8: a replica has no background count seeds, so its warm-up runs the
/// count reconciliation the first counting statement would run: once
/// `?ready=warm` answers 200, the first count of a label the manifest cannot
/// count (two overlapping node SSTs) reads nothing from the store.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_replica_warm_up_reconciles_counts_before_ready() {
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let paths = paths("rep-warm");
    let primary_app = build_router(primary(store.clone(), paths.clone()).await);
    let flush = |app: Router| async move {
        let request = Request::builder()
            .method("POST")
            .uri("/v0/admin/flush")
            .header("content-type", "application/json")
            .body(Body::from("{}"))
            .unwrap();
        assert_eq!(send(&app, request).await.status, StatusCode::OK);
    };
    cypher(
        &primary_app,
        "UNWIND range(1, 300) AS k CREATE (:Doc {k: k})",
        None,
    )
    .await;
    flush(primary_app.clone()).await;
    cypher(
        &primary_app,
        "MATCH (d:Doc) WHERE d.k = 1 SET d.touched = true",
        None,
    )
    .await;
    let written = cypher(
        &primary_app,
        "UNWIND range(301, 400) AS k CREATE (:Doc {k: k})",
        None,
    )
    .await;
    flush(primary_app.clone()).await;
    assert!(written.version.is_some());

    let (replica, log) = replica_on(store.clone(), paths.clone(), settings()).await;
    let replica = replica.with_warm_up_for_tests(true, Duration::from_secs(60));
    let app = build_router(replica);
    let started = std::time::Instant::now();
    let health = loop {
        let request = Request::builder()
            .uri("/v0/health?ready=warm")
            .body(Body::empty())
            .unwrap();
        let answer = send(&app, request).await;
        if answer.status == StatusCode::OK {
            break answer.body;
        }
        assert_eq!(
            answer.status,
            StatusCode::SERVICE_UNAVAILABLE,
            "{}",
            answer.body
        );
        assert_eq!(answer.body["code"], "warming", "{}", answer.body);
        assert!(
            started.elapsed() < Duration::from_secs(30),
            "{}",
            answer.body
        );
        tokio::time::sleep(Duration::from_millis(10)).await;
    };
    assert_eq!(health["role"], "replica");
    let seeds = health["warm"]["phases"]
        .as_array()
        .unwrap()
        .iter()
        .find(|phase| phase["name"] == "count_seeds")
        .unwrap()
        .clone();
    assert_eq!(seeds["state"], "done", "{health}");
    assert_eq!(
        seeds["items"], 1,
        "the replica reconciled its counts: {seeds}"
    );
    let before = log.reads.load(Ordering::SeqCst);
    let count = cypher(&app, "MATCH (d:Doc) RETURN count(d) AS c", None).await;
    assert_eq!(int(&count, "c"), 400);
    assert_eq!(
        log.reads.load(Ordering::SeqCst) - before,
        0,
        "the first count after ready read the store"
    );
}
