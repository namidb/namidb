//! 3.6 fcy: several statements per HTTP request (`statements`) and
//! `CALL { … } IN TRANSACTIONS [OF n ROWS]`, through the real router.
//! The batch tests count commits through the manifest version: every batch
//! is its own transaction, so it advances the version once.

use std::sync::Arc;

use axum::body::{to_bytes, Body};
use axum::http::{Request, StatusCode};
use namidb_core::id::NamespaceId;
use namidb_server::{build_router, AppState};
use namidb_storage::{NamespacePaths, WriterSession};
use object_store::memory::InMemory;
use serde_json::{json, Value};
use tower::ServiceExt;

async fn app(name: &str) -> (axum::Router, AppState) {
    let writer = WriterSession::open(
        Arc::new(InMemory::new()),
        NamespacePaths::new("tenants", NamespaceId::new(name).unwrap()),
    )
    .await
    .unwrap();
    let state = AppState::new(writer, None, name.into());
    (build_router(state.clone()), state)
}

async fn post(app: &axum::Router, body: Value) -> (StatusCode, Value) {
    let bytes = serde_json::to_vec(&body).unwrap();
    let response = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v0/cypher")
                .header("content-type", "application/json")
                .header(axum::http::header::CONTENT_LENGTH, bytes.len().to_string())
                .body(Body::from(bytes))
                .unwrap(),
        )
        .await
        .unwrap();
    let status = response.status();
    let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
    let value = serde_json::from_slice(&body)
        .unwrap_or_else(|_| Value::String(String::from_utf8_lossy(&body).into_owned()));
    (status, value)
}

async fn query(app: &axum::Router, q: &str) -> (StatusCode, Value) {
    post(app, json!({ "query": q })).await
}

async fn count(app: &axum::Router, q: &str) -> i64 {
    let (status, body) = query(app, q).await;
    assert_eq!(status, StatusCode::OK, "{q}: {body}");
    body["rows"][0]["c"]
        .as_i64()
        .unwrap_or_else(|| panic!("{q}: {body}"))
}

fn version(state: &AppState) -> u64 {
    state.snapshot.load().manifest().manifest.version
}

#[tokio::test]
async fn statements_run_in_order_with_ddl_and_one_result_each() {
    let (app, _) = app("fcy-multi").await;
    let (status, body) = post(
        &app,
        json!({
            "statements": [
                {"query": "CREATE CONSTRAINT a_k IF NOT EXISTS FOR (n:A) REQUIRE n.k IS UNIQUE"},
                {"statement": "UNWIND $rows AS r CREATE (:A {k: r})", "parameters": {"rows": [1, 2]}},
                "MATCH (n:A) RETURN count(n) AS c",
                {"query": "MATCH (n:A) WHERE n.k = $k RETURN n.k AS k"}
            ],
            "params": {"k": 2}
        }),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let results = body["results"].as_array().unwrap();
    assert_eq!(results.len(), 4);
    assert_eq!(results[1]["write_outcome"]["nodes_created"], 2);
    assert_eq!(results[2]["rows"][0]["c"], 2);
    assert_eq!(results[3]["rows"][0]["k"], 2);

    // The single form is unchanged.
    let (status, body) = query(&app, "RETURN 1 AS v").await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body["rows"][0]["v"], 1);
    assert!(body.get("results").is_none());
}

#[tokio::test]
async fn statements_stop_at_the_first_failure_and_name_it() {
    let (app, _) = app("fcy-multi-fail").await;
    let (status, body) = post(
        &app,
        json!({"statements": [
            "CREATE (:B {k: 1})",
            "MATCH (n:B) RETURN n.k AS k LIMIT -1",
            "CREATE (:B {k: 2})"
        ]}),
    )
    .await;
    assert!(status.is_client_error(), "{status} {body}");
    assert_eq!(body["failed_statement"], 1, "{body}");
    assert_eq!(body["results"].as_array().unwrap().len(), 1);
    assert!(body["error"].is_string(), "{body}");
    // The first statement stays committed; the third never ran.
    assert_eq!(count(&app, "MATCH (n:B) RETURN count(n) AS c").await, 1);

    let (status, _) = post(
        &app,
        json!({"query": "RETURN 1", "statements": ["RETURN 1"]}),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    let (status, _) = post(&app, json!({"statements": []})).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
}

#[tokio::test]
async fn in_transactions_commits_each_batch_on_its_own() {
    let (app, state) = app("fcy-itx").await;
    let before = version(&state);
    let (status, body) = query(
        &app,
        "UNWIND range(1, 25) AS i CALL (i) { CREATE (:Item {i: i}) } IN TRANSACTIONS OF 10 ROWS",
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["transactions"]["committed_batches"], 3, "{body}");
    assert_eq!(body["transactions"]["committed_rows"], 25);
    assert_eq!(body["write_outcome"]["nodes_created"], 25);
    assert!(
        version(&state) >= before + 3,
        "three batches commit three times: {} -> {}",
        before,
        version(&state)
    );
    assert_eq!(count(&app, "MATCH (n:Item) RETURN count(n) AS c").await, 25);

    // Node imports are re-read per batch; the importing-WITH form works too.
    let (status, body) = query(
        &app,
        "MATCH (n:Item) CALL { WITH n SET n.j = n.i * 2 } IN TRANSACTIONS OF 4 ROWS",
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["transactions"]["committed_batches"], 7);
    assert_eq!(
        count(&app, "MATCH (n:Item) RETURN sum(n.j) AS c").await,
        (1..=25).map(|i| i * 2).sum::<i64>()
    );

    // Batched delete.
    let (status, body) = query(
        &app,
        "MATCH (n:Item) CALL (n) { DETACH DELETE n } IN TRANSACTIONS OF 7 ROWS",
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["transactions"]["committed_batches"], 4);
    assert_eq!(body["write_outcome"]["nodes_deleted"], 25);
    assert_eq!(count(&app, "MATCH (n:Item) RETURN count(n) AS c").await, 0);
}

#[tokio::test]
async fn in_transactions_failure_reports_committed_batches() {
    let (app, _) = app("fcy-itx-fail").await;
    let (status, _) = query(
        &app,
        "CREATE CONSTRAINT u_u IF NOT EXISTS FOR (n:U) REQUIRE n.u IS UNIQUE",
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let (status, body) = query(
        &app,
        "UNWIND [1, 2, 3, 3, 4] AS u CALL (u) { CREATE (:U {u: u}) } IN TRANSACTIONS OF 2 ROWS",
    )
    .await;
    assert!(!status.is_success(), "{body}");
    assert_eq!(body["transactions"]["committed_batches"], 1, "{body}");
    assert_eq!(body["transactions"]["failed_batch"], 1, "{body}");
    assert!(body["error"].is_string(), "{body}");
    // Only the first batch is durable.
    assert_eq!(count(&app, "MATCH (n:U) RETURN count(n) AS c").await, 2);
}

#[tokio::test]
async fn in_transactions_rejects_unsafe_shapes() {
    let (app, _) = app("fcy-itx-shapes").await;
    let (status, body) = query(
        &app,
        "UNWIND [1] AS i CALL (i) { CREATE (:A) } IN TRANSACTIONS RETURN 1 AS x",
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    let (status, _) = query(&app, "CREATE (:P)-[:R {w: 1}]->(:Q)").await;
    assert_eq!(status, StatusCode::OK);
    // A relationship cannot be re-read per batch: SET on it is refused…
    let (status, body) = query(
        &app,
        "MATCH ()-[r:R]->() CALL (r) { SET r.w = 2 } IN TRANSACTIONS",
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    // …while an identity-only use is fine.
    let (status, body) = query(
        &app,
        "MATCH ()-[r:R]->() CALL (r) { DELETE r } IN TRANSACTIONS",
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["write_outcome"]["edges_deleted"], 1);
}
