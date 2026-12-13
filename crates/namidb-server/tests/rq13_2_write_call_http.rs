//! rQ13-2 (already in 3.7.0): a correlated writing CALL subquery whose body
//! MATCHes before it writes, or RETURNs, answered HTTP 500 ("operator … is
//! not allowed in a FOREACH body"), in every form: importing WITH,
//! CALL (x), CALL (*), and IN TRANSACTIONS. Through the real router.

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

#[tokio::test]
async fn in_transactions_body_that_matches_before_it_writes() {
    let (app, _) = app("rq132-itx").await;
    let (status, body) = query(&app, "UNWIND range(1, 5) AS i CREATE (:P {i: i})").await;
    assert_eq!(status, StatusCode::OK, "{body}");
    for (k, q) in [
        "UNWIND $rows AS row CALL { WITH row MATCH (p:P {i: row.i}) CREATE (:IT {i: p.i, k: 0}) } \
         IN TRANSACTIONS OF 2 ROWS",
        "UNWIND $rows AS row CALL (row) { MATCH (p:P) WHERE p.i = row.i CREATE (:IT {i: p.i, k: 1}) } \
         IN TRANSACTIONS OF 2 ROWS",
        "UNWIND $rows AS row CALL (*) { MATCH (p:P {i: row.i}) CREATE (:IT {i: p.i, k: 2}) } \
         IN TRANSACTIONS OF 2 ROWS",
        "UNWIND $rows AS row CALL (row) { MATCH (p:P) WHERE p.i >= row.i WITH p ORDER BY p.i LIMIT 1 \
         CREATE (:IT {i: p.i, k: 3}) } IN TRANSACTIONS",
    ]
    .iter()
    .enumerate()
    {
        let (status, body) = post(
            &app,
            json!({"query": q, "params": {"rows": [{"i": 1}, {"i": 3}, {"i": 5}]}}),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{q}: {body}");
        assert_eq!(body["write_outcome"]["nodes_created"], 3, "{q}: {body}");
        assert_eq!(
            count(
                &app,
                &format!("MATCH (n:IT {{k: {k}}}) RETURN sum(n.i) AS c")
            )
            .await,
            9,
            "{q}"
        );
    }
    // A later batch reads what an earlier batch committed.
    let (status, body) = query(
        &app,
        "UNWIND [4, 4, 4, 4] AS x CALL (x) { OPTIONAL MATCH (c:C {k: x}) WITH c, x WHERE c IS NULL \
         CREATE (:C {k: x}) } IN TRANSACTIONS OF 1 ROWS",
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(count(&app, "MATCH (c:C) RETURN count(c) AS c").await, 1);
}

#[tokio::test]
async fn returning_writing_call_bodies_answer() {
    let (app, _) = app("rq132-ret").await;
    let (status, body) = query(&app, "CREATE (:L {name: 'a'}), (:L {name: 'b'})").await;
    assert_eq!(status, StatusCode::OK, "{body}");
    for q in [
        "MATCH (l:L) CALL (l) { CREATE (m:SW {n: l.name}) RETURN m } RETURN count(m) AS c",
        "MATCH (l:L) CALL (l) { MERGE (m:SW2 {n: l.name}) RETURN m } RETURN count(m) AS c",
        "MATCH (l:L) CALL (*) { CREATE (m:SW3 {n: l.name}) RETURN m } RETURN count(m) AS c",
        "UNWIND ['a', 'b'] AS x CALL (x) { MATCH (l:L) WHERE l.name >= x WITH l ORDER BY l.name \
         LIMIT 1 CREATE (m:SW4 {n: l.name}) RETURN m } RETURN count(m) AS c",
    ] {
        assert_eq!(count(&app, q).await, 2, "{q}");
    }
    assert_eq!(
        count(
            &app,
            "MATCH (m) WHERE m:SW OR m:SW2 OR m:SW3 OR m:SW4 RETURN count(m) AS c"
        )
        .await,
        8
    );
    // A body that fails part-way leaves nothing behind (statement atomicity).
    let (status, body) = query(
        &app,
        "UNWIND [1, 0] AS x CALL (x) { MATCH (l:L {name: 'a'}) CREATE (:F {v: 1 / x}) RETURN 1 AS one } \
         RETURN count(*) AS c",
    )
    .await;
    assert!(!status.is_success(), "{status} {body}");
    assert_eq!(count(&app, "MATCH (f:F) RETURN count(f) AS c").await, 0);
}
