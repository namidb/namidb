//! Statement lifecycle (3.6): a long write neither starves the server nor
//! outlives its client, a write that runs out of time says how far it got,
//! a request can set its own timeout, a grouped write is acknowledged
//! without waiting for every statement queued for the writer, and vector
//! parameters can travel packed.
//!
//! Single-test binary: the counters it reads are process-wide.

use std::time::{Duration, Instant};

use axum::body::{to_bytes, Body};
use axum::http::{Request, StatusCode};
use base64::Engine as _;
use tower::ServiceExt;

/// CPU-bound for minutes inside a write statement (the aggregation runs
/// before the CREATE, with the writer held), while holding little memory:
/// it only ever stops when cancelled or out of time.
const ENDLESS_WRITE: &str = "UNWIND range(1, 1000000) AS i \
     WITH sum(reduce(s = 0, x IN range(1, 5000) | s + x)) AS t CREATE (:A {t: t})";

fn post(body: serde_json::Value) -> Request<Body> {
    let body = serde_json::to_vec(&body).unwrap();
    Request::builder()
        .method("POST")
        .uri("/v0/cypher")
        .header("content-type", "application/json")
        .header("content-length", body.len().to_string())
        .body(Body::from(body))
        .unwrap()
}

fn query(q: &str) -> Request<Body> {
    post(serde_json::json!({ "query": q }))
}

async fn send(app: &axum::Router, request: Request<Body>) -> (StatusCode, serde_json::Value) {
    let response = app.clone().oneshot(request).await.unwrap();
    let status = response.status();
    let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
    let json = serde_json::from_slice(&body)
        .unwrap_or_else(|_| serde_json::Value::String(String::from_utf8_lossy(&body).into()));
    (status, json)
}

async fn wait_for(what: &str, limit: Duration, mut done: impl FnMut() -> bool) {
    let started = Instant::now();
    while !done() {
        assert!(
            started.elapsed() < limit,
            "{what} did not happen within {limit:?}"
        );
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
}

async fn count(app: &axum::Router, label: &str) -> i64 {
    let (status, json) = send(
        app,
        query(&format!("MATCH (n:{label}) RETURN count(n) AS n")),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{json}");
    json["rows"][0]["n"].as_i64().unwrap()
}

async fn make_app(name: &str, group_window: Duration) -> (axum::Router, namidb_server::AppState) {
    let (store, paths) = namidb_storage::parse_uri(&format!("memory://{name}")).unwrap();
    let writer = namidb_storage::WriterSession::open(store, paths)
        .await
        .unwrap();
    let state = namidb_server::AppState::new(writer, None, name.into())
        .with_query_timeout(Duration::ZERO)
        .with_write_timeout(Duration::from_secs(30))
        .with_query_row_cap(0)
        .with_group_commit(group_window);
    namidb_server::statement::spawn_group_committer(&state);
    (namidb_server::build_router(state.clone()), state)
}

// One runtime worker: before 3.6 the write's apply ran on it, so nothing
// else was answered while the write ran.
#[tokio::test(flavor = "multi_thread", worker_threads = 1)]
async fn statement_lifecycle() {
    let (app, _state) = make_app("lifecycle", Duration::ZERO).await;

    // ── 1. A long write runs off the runtime: RETURN 1 is still answered.
    let cancelled_before = namidb_server::statement::writes_cancelled_on_disconnect();
    let endless = tokio::spawn(app.clone().oneshot(query(ENDLESS_WRITE)));
    wait_for(
        "the endless write to start",
        Duration::from_secs(10),
        || namidb_server::statement::running_off_runtime_writes() == 1,
    )
    .await;
    let started = Instant::now();
    let (status, json) = tokio::time::timeout(
        Duration::from_secs(10),
        send(&app, query("RETURN 1 AS one")),
    )
    .await
    .expect("a trivial read must not wait for a running write");
    assert_eq!(status, StatusCode::OK, "{json}");
    assert!(
        started.elapsed() < Duration::from_secs(2),
        "RETURN 1 took {:?} next to a running write",
        started.elapsed()
    );

    // ── 2. Its client leaves: the write stops and the writer is free.
    endless.abort();
    assert!(endless.await.unwrap_err().is_cancelled());
    wait_for(
        "the abandoned write to stop",
        Duration::from_secs(5),
        || namidb_server::statement::running_off_runtime_writes() == 0,
    )
    .await;
    assert!(namidb_server::statement::writes_cancelled_on_disconnect() > cancelled_before);
    let (status, json) = tokio::time::timeout(
        Duration::from_secs(5),
        send(&app, query("CREATE (:B {k: 1})")),
    )
    .await
    .expect("the writer must be free once the abandoned write stopped");
    assert_eq!(status, StatusCode::OK, "{json}");
    assert_eq!(count(&app, "A").await, 0, "nothing of the abandoned write");
    assert_eq!(count(&app, "B").await, 1);

    // ── 3. A per-request timeout, and the progress of a stopped write.
    let started = Instant::now();
    let (status, json) = send(
        &app,
        post(serde_json::json!({
            "query": "UNWIND range(1, 200000) AS i \
                      CREATE (:C {i: i, s: reduce(s = 0, x IN range(1, 2000) | s + x)})",
            "timeout_ms": 300,
        })),
    )
    .await;
    let took = started.elapsed();
    assert_eq!(status, StatusCode::GATEWAY_TIMEOUT, "{json}");
    assert!(took < Duration::from_secs(5), "took {took:?}");
    assert_eq!(json["code"], "timeout", "{json}");
    assert_eq!(json["committed"], false, "{json}");
    assert_eq!(json["timeout_ms"], 300, "{json}");
    let created = json["progress"]["nodes_created"].as_u64().unwrap();
    assert!(created > 0 && created < 200_000, "{json}");
    let error = json["error"].as_str().unwrap();
    assert!(
        error.contains("Nothing was committed") && error.contains("nodes created"),
        "{error}"
    );
    assert_eq!(count(&app, "C").await, 0, "a stopped write commits nothing");

    // A request cannot raise its timeout past the server's (no
    // NAMIDB_WRITE_TIMEOUT_MAX here): asking for an hour still runs under
    // the configured 30 s, and a short request is unaffected.
    let (status, json) = send(
        &app,
        post(serde_json::json!({ "query": "CREATE (:D {k: 1})", "timeout_ms": 3_600_000 })),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{json}");

    // ── 4. Packed vector parameters equal the JSON-list spelling.
    let floats = [0.5f32, -1.25, 2.0, 0.0, 1e-3, 3.75];
    let bytes: Vec<u8> = floats.iter().flat_map(|f| f.to_le_bytes()).collect();
    let packed = base64::engine::general_purpose::STANDARD.encode(&bytes);
    let packed_before = namidb_server::statement::packed_vector_params();
    let (status, json) = send(
        &app,
        post(serde_json::json!({
            "query": "CREATE (:V {k: 1, e: $e})",
            "params": { "e": { "$f32_b64": packed } },
        })),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{json}");
    assert!(namidb_server::statement::packed_vector_params() > packed_before);
    let as_list: Vec<f64> = floats.iter().map(|f| f64::from(*f)).collect();
    let (status, json) = send(
        &app,
        post(serde_json::json!({
            "query": "CREATE (:V {k: 2, e: $e})",
            "params": { "e": as_list },
        })),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{json}");
    let (status, json) = send(
        &app,
        query("MATCH (v:V) RETURN v.k AS k, v.e AS e ORDER BY k"),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{json}");
    let rows = json["rows"].as_array().unwrap();
    assert_eq!(rows.len(), 2, "{json}");
    assert_eq!(
        rows[0]["e"], rows[1]["e"],
        "packed and list spellings differ: {json}"
    );
    assert_eq!(rows[0]["e"], serde_json::json!(as_list), "{json}");
    // A malformed packed vector is a client error, not a stored map.
    let (status, json) = send(
        &app,
        post(serde_json::json!({
            "query": "CREATE (:V {k: 3, e: $e})",
            "params": { "e": { "$f32_b64": "AAAAAAA" } },
        })),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{json}");
    assert!(json.to_string().contains("$f32_b64"), "{json}");
    assert_eq!(count(&app, "V").await, 2);

    // ── 5. A grouped write is acknowledged without waiting for every
    // statement queued for the writer ahead of the committer.
    let (grouped, _gstate) = make_app("lifecycle-group", Duration::from_millis(300)).await;
    let inline_before = namidb_server::statement::group_commits_inline();
    let small_started = Instant::now();
    let small = tokio::spawn({
        let grouped = grouped.clone();
        async move { send(&grouped, query("CREATE (:G {k: 1})")).await }
    });
    tokio::time::sleep(Duration::from_millis(50)).await;
    let long_write = |grouped: axum::Router| async move {
        send(
            &grouped,
            post(serde_json::json!({ "query": ENDLESS_WRITE, "timeout_ms": 1500 })),
        )
        .await
    };
    let first = tokio::spawn(long_write(grouped.clone()));
    tokio::time::sleep(Duration::from_millis(20)).await;
    let second = tokio::spawn(long_write(grouped.clone()));
    let (status, json) = tokio::time::timeout(Duration::from_secs(20), small)
        .await
        .expect("the grouped write must be acknowledged")
        .unwrap();
    let acked_in = small_started.elapsed();
    assert_eq!(status, StatusCode::OK, "{json}");
    assert!(
        !second.is_finished(),
        "the grouped write waited for the second long statement ({acked_in:?})"
    );
    assert!(
        acked_in < Duration::from_millis(2800),
        "acknowledged after {acked_in:?}"
    );
    // 3.6 fmw: with concurrent writes the long statements run on forks and
    // do not hold the writer, so the committer itself commits the group and
    // no statement has to commit it inline.
    if std::env::var("NAMIDB_CONCURRENT_WRITES").as_deref() == Ok("0") {
        assert!(namidb_server::statement::group_commits_inline() > inline_before);
    }
    let (status, json) = first.await.unwrap();
    assert_eq!(status, StatusCode::GATEWAY_TIMEOUT, "{json}");
    let (status, json) = second.await.unwrap();
    assert_eq!(status, StatusCode::GATEWAY_TIMEOUT, "{json}");
    assert_eq!(count(&grouped, "G").await, 1);
    assert_eq!(count(&grouped, "A").await, 0);
}
