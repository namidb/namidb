//! 3.6 gate r3 (r3-replica): answer-time staleness of replica reads, fast
//! failure of statement reads on a silent store (v3-F2), lease release at
//! the shutdown signal (F4) and the Bolt write refusal's text (F6).
//! Synthetic data only.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use axum::body::{to_bytes, Body};
use axum::http::{Request, StatusCode};
use axum::response::IntoResponse;
use axum::{Json, Router};
use futures::stream::BoxStream;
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
use crate::replica_answer::{self, Verdict};
use crate::{build_router, AppState};

/// Delegating store whose GETs hang while their path contains `blocked`
/// (a store that drops packets), counting the GETs that reached a blocked
/// path.
#[derive(Debug)]
struct Blocking {
    inner: Arc<dyn ObjectStore>,
    blocked: Mutex<Option<&'static str>>,
    blocked_gets: AtomicUsize,
    /// GETs that hung (and were then dropped or released).
    hanging: AtomicBool,
}

impl Blocking {
    fn blocks(&self, location: &Path) -> bool {
        self.blocked
            .lock()
            .unwrap()
            .is_some_and(|part| location.as_ref().contains(part))
    }
}

impl std::fmt::Display for Blocking {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Blocking")
    }
}

#[async_trait::async_trait]
impl ObjectStore for Blocking {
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
    ) -> object_store::Result<Box<dyn object_store::MultipartUpload>> {
        self.inner.put_multipart_opts(location, opts).await
    }
    async fn get_opts(
        &self,
        location: &Path,
        options: GetOptions,
    ) -> object_store::Result<GetResult> {
        if self.blocks(location) {
            self.blocked_gets.fetch_add(1, Ordering::SeqCst);
            self.hanging.store(true, Ordering::SeqCst);
            while self.blocks(location) {
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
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

fn paths(name: &str) -> NamespacePaths {
    NamespacePaths::new("", NamespaceId::new(name).unwrap())
}

fn settings(max_staleness: Duration) -> Arc<ReplicaSettings> {
    Arc::new(ReplicaSettings {
        poll_interval: Duration::from_millis(20),
        idle_poll_interval: Duration::from_millis(50),
        max_staleness,
        min_version_wait: Duration::from_millis(1500),
        ..ReplicaSettings::default()
    })
}

async fn primary(store: Arc<dyn ObjectStore>, paths: NamespacePaths) -> AppState {
    let namespace = paths.namespace().as_str().to_string();
    let writer = WriterSession::open(store, paths).await.unwrap();
    AppState::new(writer, None, namespace)
}

/// A single-tenant replica over `store` (through a [`Blocking`] wrapper),
/// its reads watched with `silence`.
async fn replica_on(
    store: Arc<dyn ObjectStore>,
    paths: NamespacePaths,
    settings: Arc<ReplicaSettings>,
    silence: Duration,
) -> (AppState, Arc<Blocking>) {
    let blocking = Arc::new(Blocking {
        inner: store,
        blocked: Mutex::new(None),
        blocked_gets: AtomicUsize::new(0),
        hanging: AtomicBool::new(false),
    });
    let inner: Arc<dyn ObjectStore> = blocking.clone();
    let store = replica_answer::watched_replica_store(inner, silence);
    let namespace = paths.namespace().as_str().to_string();
    let link = replica::open_link(store.clone(), paths.clone(), settings)
        .await
        .unwrap();
    let writer = replica::detached_writer(store, paths, &link).unwrap();
    let state = replica::into_replica_state(AppState::new(writer, None, namespace), link);
    (state, blocking)
}

struct Answer {
    status: StatusCode,
    body: serde_json::Value,
    lag: Option<u64>,
}

async fn cypher(app: &Router, query: &str) -> Answer {
    let bytes = serde_json::to_vec(&serde_json::json!({ "query": query })).unwrap();
    let request = Request::builder()
        .method("POST")
        .uri("/v0/cypher")
        .header("content-type", "application/json")
        .header(axum::http::header::CONTENT_LENGTH, bytes.len().to_string())
        .body(Body::from(bytes))
        .unwrap();
    let response = app.clone().oneshot(request).await.unwrap();
    let status = response.status();
    let lag = response
        .headers()
        .get("x-namidb-replica-lag-ms")
        .map(|v| v.to_str().unwrap().parse::<u64>().unwrap());
    let bytes = to_bytes(response.into_body(), usize::MAX).await.unwrap();
    let body = serde_json::from_slice(&bytes).unwrap_or(serde_json::Value::Null);
    Answer { status, body, lag }
}

async fn flush(primary: &AppState) {
    let mut w = primary.writer.lock().await;
    let schema = w.snapshot().manifest().manifest.schema.clone();
    w.flush(schema).await.unwrap();
    primary.snapshot.store(w.owned_snapshot());
}

/// v3-F2: a read admitted on a fresh head whose version the follower has
/// since moved past is judged by its own snapshot's age when it answers,
/// not by the (fresh) head's: the answer that rc3 served as 200 under a lag
/// header of a few hundred ms is refused, and the lag reported is the
/// snapshot's.
#[tokio::test]
async fn a_read_is_judged_by_its_snapshot_age_when_it_answers() {
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let paths = paths("ra-age");
    let primary_app = build_router(primary(store.clone(), paths.clone()).await);
    primary_app_create(&primary_app, 1).await;
    let bound = Duration::from_millis(300);
    let (replica, _) = replica_on(
        store.clone(),
        paths.clone(),
        settings(bound),
        Duration::ZERO,
    )
    .await;
    let link = replica.replica.clone().unwrap();
    link.follower.refresh().await.unwrap();
    let admitted = link.ticket();
    assert!(matches!(
        replica_answer::verdict(&link, &admitted, true, false),
        Verdict::Serve { lag_ms } if lag_ms < 300
    ));
    // The primary commits; the follower moves on and keeps confirming the
    // new head, so the head age stays small throughout.
    primary_app_create(&primary_app, 2).await;
    link.follower.refresh().await.unwrap();
    let started = Instant::now();
    while started.elapsed() < bound + Duration::from_millis(150) {
        link.follower.refresh().await.unwrap();
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    assert!(link.lag_ms() < 100, "head age {}", link.lag_ms());
    match replica_answer::verdict(&link, &admitted, true, false) {
        Verdict::Stale { lag_ms } => assert!(lag_ms >= 400, "{lag_ms}"),
        other => panic!("served past the bound: {other:?}"),
    }
    // A read admitted now is fresh.
    let fresh = link.ticket();
    assert!(matches!(
        replica_answer::verdict(&link, &fresh, true, false),
        Verdict::Serve { lag_ms } if lag_ms < 100
    ));
    // The answer-time lag of an ordinary read is the snapshot's age.
    let app = build_router(replica.clone());
    let read = cypher(&app, "MATCH (d:Doc) RETURN count(d) AS c").await;
    assert_eq!(read.status, StatusCode::OK, "{:?}", read.body);
    assert_eq!(read.body["rows"][0]["c"], 2);
    assert!(read.lag.unwrap() < 300);
}

async fn primary_app_create(app: &Router, k: i64) {
    let read = cypher(app, &format!("CREATE (:Doc {{k: {k}}})")).await;
    assert_eq!(read.status, StatusCode::OK, "{:?}", read.body);
}

/// 3.7 o-replica: a replica read that waits for a read slot while the
/// primary commits moves to the snapshot published when it gets the slot.
/// It answers 200 with the data committed during its wait, under a lag of
/// its new snapshot, where it used to run on the snapshot it planned
/// against at arrival and be refused `replica_stale` once the wait passed
/// the bound (its data really was that old).
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_read_queued_for_its_slot_runs_on_the_snapshot_published_when_admitted() {
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let paths = paths("ra-repin");
    let primary_app = build_router(primary(store.clone(), paths.clone()).await);
    primary_app_create(&primary_app, 1).await;
    let bound = Duration::from_millis(400);
    let (mut replica, _) = replica_on(
        store.clone(),
        paths.clone(),
        settings(bound),
        Duration::ZERO,
    )
    .await;
    // One read slot, held by the test: the read below queues for it.
    let gate = Arc::new(tokio::sync::Semaphore::new(1));
    replica.query_gate = Some(Arc::clone(&gate));
    let held = Arc::clone(&gate).acquire_owned().await.unwrap();
    let link = replica.replica.clone().unwrap();
    link.follower.refresh().await.unwrap();
    let repinned_before = replica_answer::reads_repinned();
    let app = build_router(replica.clone());
    let read =
        tokio::spawn(async move { cypher(&app, "MATCH (d:Doc) RETURN d.k AS k ORDER BY k").await });
    // The read is admitted fresh and planned against version 1's data.
    tokio::time::sleep(Duration::from_millis(100)).await;
    assert!(!read.is_finished());
    // While it queues, the primary commits twice and the follower keeps
    // confirming the head, past the staleness bound.
    primary_app_create(&primary_app, 2).await;
    link.follower.refresh().await.unwrap();
    primary_app_create(&primary_app, 3).await;
    let started = Instant::now();
    while started.elapsed() < bound + Duration::from_millis(200) {
        link.follower.refresh().await.unwrap();
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    assert!(link.lag_ms() < 200, "head age {}", link.lag_ms());
    drop(held);
    let read = read.await.unwrap();
    assert_eq!(read.status, StatusCode::OK, "{:?}", read.body);
    let rows = read.body["rows"].as_array().unwrap();
    assert_eq!(rows.len(), 3, "{:?}", read.body);
    assert!(read.lag.unwrap() < 300, "lag {:?}", read.lag);
    assert!(replica_answer::reads_repinned() > repinned_before);
    // A read that did not queue keeps its snapshot (nothing newer).
    let app = build_router(replica.clone());
    let again = cypher(&app, "MATCH (d:Doc) RETURN count(d) AS c").await;
    assert_eq!(again.status, StatusCode::OK, "{:?}", again.body);
    assert_eq!(again.body["rows"][0]["c"], 3);
}

/// 3.7 vops: a read the read admission turned away (503 `overloaded`) while
/// the follower's head is past the staleness bound answers `replica_stale`,
/// store outage or not: a replica that cannot vouch for its data sends the
/// client to the primary instead of asking it to retry the replica. Within
/// the bound the refusal stays `overloaded`.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn an_admission_refusal_past_the_bound_answers_replica_stale() {
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let paths = paths("ra-overload-stale");
    let primary_app = build_router(primary(store.clone(), paths.clone()).await);
    primary_app_create(&primary_app, 1).await;
    let bound = Duration::from_millis(300);
    let (replica, _) = replica_on(
        store.clone(),
        paths.clone(),
        settings(bound),
        Duration::from_millis(400),
    )
    .await;
    let link = replica.replica.clone().unwrap();
    let overloaded = || {
        (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(serde_json::json!({"code": "overloaded"})),
        )
            .into_response()
    };
    let body_of = |answer: axum::response::Response| async move {
        let status = answer.status();
        let body = to_bytes(answer.into_body(), usize::MAX).await.unwrap();
        (status, String::from_utf8_lossy(&body).into_owned())
    };
    link.follower.refresh().await.unwrap();
    let fresh = link.ticket();
    let (status, body) = body_of(replica_answer::answer_http(overloaded(), &link, &fresh)).await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
    assert!(body.contains("overloaded"), "{body}");
    // Nothing confirms the head (no follow loop here): past the bound, with
    // the store answering.
    tokio::time::sleep(bound + Duration::from_millis(150)).await;
    assert!(link.follower.head_age() > bound);
    assert!(!link.liveness.as_ref().unwrap().unreachable());
    let (status, body) = body_of(replica_answer::answer_http(overloaded(), &link, &fresh)).await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
    assert!(body.contains("replica_stale"), "{body}");
}

/// A policy hook that allows only its first `allowed` checks.
struct AllowFirst {
    allowed: usize,
    checks: AtomicUsize,
}

#[async_trait::async_trait]
impl crate::authz::AuthzHook for AllowFirst {
    async fn check(
        &self,
        _principal: &crate::auth::Principal,
        _namespace: &str,
        _plan: &namidb_query::LogicalPlan,
    ) -> Result<(), crate::authz::Denied> {
        if self.checks.fetch_add(1, Ordering::SeqCst) < self.allowed {
            Ok(())
        } else {
            Err(crate::authz::Denied::new("denied by policy"))
        }
    }
}

/// 3.7 vops: a replica read that moves to a newer snapshot after its slot
/// is planned again, and the plan it runs must be one the authorization
/// hook judged. A hook that allows the first plan but not the second keeps
/// the read on its first plan and snapshot: it answers the data it was
/// planned against, never the re-planned read the hook refused.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_re_planned_replica_read_passes_the_authorization_hook_again() {
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let paths = paths("ra-repin-authz");
    let primary_app = build_router(primary(store.clone(), paths.clone()).await);
    primary_app_create(&primary_app, 1).await;
    // A bound the queued read cannot pass, so its old snapshot still serves.
    let bound = Duration::from_secs(30);
    let (mut replica, _) = replica_on(
        store.clone(),
        paths.clone(),
        settings(bound),
        Duration::ZERO,
    )
    .await;
    let hook = Arc::new(AllowFirst {
        allowed: 1,
        checks: AtomicUsize::new(0),
    });
    replica.authz = hook.clone();
    let gate = Arc::new(tokio::sync::Semaphore::new(1));
    replica.query_gate = Some(Arc::clone(&gate));
    let held = Arc::clone(&gate).acquire_owned().await.unwrap();
    let link = replica.replica.clone().unwrap();
    link.follower.refresh().await.unwrap();
    let app = build_router(replica.clone());
    let read =
        tokio::spawn(async move { cypher(&app, "MATCH (d:Doc) RETURN d.k AS k ORDER BY k").await });
    tokio::time::sleep(Duration::from_millis(100)).await;
    assert!(!read.is_finished());
    // Newer versions are published while it queues.
    primary_app_create(&primary_app, 2).await;
    primary_app_create(&primary_app, 3).await;
    link.follower.refresh().await.unwrap();
    drop(held);
    let read = read.await.unwrap();
    assert_eq!(read.status, StatusCode::OK, "{:?}", read.body);
    // The re-planned plan was shown to the hook (a second check), refused,
    // and the read answered from the snapshot of its first plan.
    assert_eq!(hook.checks.load(Ordering::SeqCst), 2);
    let rows = read.body["rows"].as_array().unwrap();
    assert_eq!(rows.len(), 1, "{:?}", read.body);
}

/// v3-F2: a replica read whose store request hangs (the store drops
/// packets) answers 503 `replica_stale` once the silence is declared, not
/// at the statement timeout; while the declaration holds, every further
/// statement read fails within the grace with one store request each; when
/// the store answers again, reads are served.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_read_hung_on_a_silent_store_answers_replica_stale_fast() {
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let paths = paths("ra-silent");
    let primary = primary(store.clone(), paths.clone()).await;
    let primary_app = build_router(primary.clone());
    for k in 0..3 {
        primary_app_create(&primary_app, k).await;
        flush(&primary).await;
    }
    let silence = Duration::from_millis(600);
    let (replica, blocking) = replica_on(
        store.clone(),
        paths.clone(),
        settings(Duration::from_secs(5)),
        silence,
    )
    .await;
    let app = build_router(replica.clone());
    let link = replica.replica.clone().unwrap();
    *blocking.blocked.lock().unwrap() = Some("/sst/");
    let started = Instant::now();
    let read = cypher(&app, "MATCH (d:Doc) RETURN sum(d.k) AS c").await;
    let waited = started.elapsed();
    assert!(
        blocking.blocked_gets.load(Ordering::SeqCst) >= 1,
        "the read never reached the store: {:?}",
        read.body
    );
    assert_eq!(
        read.status,
        StatusCode::SERVICE_UNAVAILABLE,
        "{:?}",
        read.body
    );
    assert_eq!(read.body["code"], "replica_stale");
    assert!(waited < silence + Duration::from_millis(1500), "{waited:?}");
    assert!(link.liveness.as_ref().unwrap().unreachable());
    // Declared: each further read fails within the grace, one blocked GET
    // each at most (nothing waits in store retries).
    for _ in 0..5 {
        let before = blocking.blocked_gets.load(Ordering::SeqCst);
        let started = Instant::now();
        let read = cypher(&app, "MATCH (d:Doc) RETURN sum(d.k) AS c").await;
        assert_eq!(
            read.status,
            StatusCode::SERVICE_UNAVAILABLE,
            "{:?}",
            read.body
        );
        assert_eq!(read.body["code"], "replica_stale");
        assert!(
            started.elapsed() < Duration::from_millis(900),
            "{:?}",
            started.elapsed()
        );
        let gets = blocking.blocked_gets.load(Ordering::SeqCst) - before;
        assert!(gets <= 4, "{gets} blocked GETs for one read");
    }
    // The store answers again.
    *blocking.blocked.lock().unwrap() = None;
    let read = cypher(&app, "MATCH (d:Doc) RETURN sum(d.k) AS c").await;
    assert_eq!(read.status, StatusCode::OK, "{:?}", read.body);
    assert_eq!(read.body["rows"][0]["c"], 3);
    assert!(!link.liveness.as_ref().unwrap().unreachable());
}

/// v3-F2: the same hung read with the watch off (`NAMIDB_REPLICA_STORE_SILENCE=0`)
/// waits for as long as the store does (the 3.6.0-rc3 behaviour this
/// replaces).
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn without_the_watch_a_hung_read_waits_for_the_store() {
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let paths = paths("ra-unwatched");
    let primary = primary(store.clone(), paths.clone()).await;
    let primary_app = build_router(primary.clone());
    primary_app_create(&primary_app, 1).await;
    flush(&primary).await;
    let (replica, blocking) = replica_on(
        store.clone(),
        paths.clone(),
        settings(Duration::from_secs(5)),
        Duration::ZERO,
    )
    .await;
    let app = build_router(replica.clone());
    *blocking.blocked.lock().unwrap() = Some("/sst/");
    let hung = tokio::time::timeout(
        Duration::from_millis(1500),
        cypher(&app, "MATCH (d:Doc) RETURN sum(d.k) AS c"),
    )
    .await;
    assert!(hung.is_err(), "the read answered without its store");
    assert!(blocking.hanging.load(Ordering::SeqCst));
    *blocking.blocked.lock().unwrap() = None;
}

/// v3-F2: an admission-queue refusal (503 `overloaded`) or a statement
/// timeout of a read that overlapped a declared outage is answered 503
/// `replica_stale`; the same errors on a healthy replica stay as they are.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn server_errors_during_an_outage_answer_replica_stale() {
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let paths = paths("ra-errors");
    let primary_app = build_router(primary(store.clone(), paths.clone()).await);
    primary_app_create(&primary_app, 1).await;
    let silence = Duration::from_millis(400);
    let (replica, blocking) = replica_on(
        store.clone(),
        paths.clone(),
        settings(Duration::from_secs(5)),
        silence,
    )
    .await;
    let link = replica.replica.clone().unwrap();
    let overloaded = || {
        (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(serde_json::json!({"code": "overloaded"})),
        )
            .into_response()
    };
    let healthy = link.ticket();
    let answer = replica_answer::answer_http(overloaded(), &link, &healthy);
    assert_eq!(answer.status(), StatusCode::SERVICE_UNAVAILABLE);
    let body = to_bytes(answer.into_body(), usize::MAX).await.unwrap();
    assert!(String::from_utf8_lossy(&body).contains("overloaded"));
    // An outage starts after the read was admitted.
    *blocking.blocked.lock().unwrap() = Some("/");
    let hung = {
        let link = Arc::clone(&link);
        tokio::spawn(async move { link.follower.refresh().await })
    };
    let started = Instant::now();
    while !link.liveness.as_ref().unwrap().unreachable() {
        assert!(started.elapsed() < Duration::from_secs(5), "never declared");
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    for answer in [
        overloaded(),
        StatusCode::GATEWAY_TIMEOUT.into_response(),
        StatusCode::INTERNAL_SERVER_ERROR.into_response(),
    ] {
        let answer = replica_answer::answer_http(answer, &link, &healthy);
        assert_eq!(answer.status(), StatusCode::SERVICE_UNAVAILABLE);
        let body = to_bytes(answer.into_body(), usize::MAX).await.unwrap();
        assert!(String::from_utf8_lossy(&body).contains("replica_stale"));
    }
    // A client error is the statement's own and stays.
    let answer =
        replica_answer::answer_http(StatusCode::BAD_REQUEST.into_response(), &link, &healthy);
    assert_eq!(answer.status(), StatusCode::BAD_REQUEST);
    *blocking.blocked.lock().unwrap() = None;
    let _ = hung.await;
}

/// F4: the shutdown signal deletes the replica's lease at once, before
/// (and regardless of) any drain; without a signal nothing is released.
#[tokio::test]
async fn the_shutdown_signal_releases_the_lease_before_the_drains() {
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let paths = paths("ra-shutdown");
    let primary_app = build_router(primary(store.clone(), paths.clone()).await);
    primary_app_create(&primary_app, 1).await;
    let (replica, _) = replica_on(
        store.clone(),
        paths.clone(),
        settings(Duration::from_secs(5)),
        Duration::ZERO,
    )
    .await;
    let link = replica.replica.clone().unwrap();
    let pins = || async {
        let listed: Vec<_> =
            futures::TryStreamExt::try_collect::<Vec<_>>(store.list(Some(&paths.pins_dir())))
                .await
                .unwrap();
        listed.len()
    };
    assert_eq!(pins().await, 1);
    let (tx, rx) = tokio::sync::watch::channel(false);
    let handle = replica_answer::spawn_release_on_signal(rx, {
        let link = Arc::clone(&link);
        move || vec![link]
    });
    tokio::time::sleep(Duration::from_millis(50)).await;
    assert_eq!(pins().await, 1, "released without a signal");
    let signalled = Instant::now();
    tx.send_replace(true);
    handle.await.unwrap();
    assert!(signalled.elapsed() < Duration::from_secs(1));
    assert_eq!(pins().await, 0);
    // A dropped sender (the signal task died) releases nothing.
    let (tx, rx) = tokio::sync::watch::channel(false);
    let handle = replica_answer::spawn_release_on_signal(rx, Vec::new);
    drop(tx);
    handle.await.unwrap();
}

/// F6: a Bolt write refused by a replica keeps its routing code and tells
/// the user where writes go.
#[test]
fn the_bolt_write_refusal_names_the_primary_endpoint() {
    let refused = replica::Refusal::NotPrimary.into_bolt();
    assert_eq!(refused.code(), "Neo.ClientError.Cluster.NotALeader");
    let message = refused.message();
    assert!(
        message.contains("send writes to the primary endpoint"),
        "{message}"
    );
    assert!(message.contains("neo4j://"), "{message}");
}
