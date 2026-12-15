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

/// Second pass of rQ13-2 over HTTP: a unit body (no RETURN) keeps each
/// outer row once and its variables stay local, and an updating clause
/// right after a writing CALL runs once per row (3.7.0 answered 200 and
/// created nothing for a trailing CREATE or MERGE).
#[tokio::test]
async fn unit_bodies_keep_outer_rows_and_trailing_writes_run() {
    let (app, _) = app("rq132-unit").await;
    let (status, body) = query(
        &app,
        "UNWIND [1, 2] AS i CREATE (:P {i: i}) CREATE (:L {name: 'L' + toString(i)})",
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    for (q, want) in [
        (
            "UNWIND [1, 2, 3] AS x CALL (x) { MATCH (p:P {i: x}) CREATE (:IT {i: p.i}) } \
             RETURN count(*) AS c",
            3,
        ),
        (
            "UNWIND [1] AS x CALL (x) { MATCH (p:P) CREATE (:IT {i: p.i}) } RETURN count(*) AS c",
            1,
        ),
        (
            "UNWIND [1, 2] AS x CALL { WITH x UNWIND [1, 2, 3] AS k CREATE (:IT {k: k}) } \
             RETURN count(*) AS c",
            2,
        ),
        (
            "UNWIND [1, 2, 3] AS x CALL (*) { MATCH (p:P {i: x}) CREATE (:IT {i: p.i}) } \
             RETURN count(*) AS c",
            3,
        ),
    ] {
        assert_eq!(count(&app, q).await, want, "{q}");
    }
    let (status, body) = query(
        &app,
        "MATCH (p:L) WITH p, 1 AS x CALL (x) { MATCH (p:P {i: x}) CREATE (:IT {i: p.i}) } \
         RETURN p.name AS n ORDER BY n",
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["rows"], json!([{"n": "L1"}, {"n": "L2"}]), "{body}");
    let (status, body) = query(
        &app,
        "MATCH (p:L) WITH p, 1 AS x CALL (x) { MATCH (p:P {i: x}) CREATE (:IT {i: p.i}) } \
         SET p.touched = true",
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(
        count(
            &app,
            "MATCH (n:L) WHERE n.touched = true RETURN count(n) AS c"
        )
        .await,
        2
    );
    assert_eq!(
        count(
            &app,
            "MATCH (n:P) WHERE n.touched = true RETURN count(n) AS c"
        )
        .await,
        0
    );
    for (k, q) in [
        "UNWIND [1, 2, 3] AS x CALL (x) { CREATE (:IT {x: x}) } CREATE (:After {k: 0, x: x})",
        "UNWIND [1, 2, 3] AS x CALL { WITH x CREATE (:IT {x: x}) } CREATE (:After {k: 1, x: x})",
        "UNWIND [1, 2, 3] AS x CALL (x) { CREATE (:IT {x: x}) } MERGE (:After {k: 2, x: x})",
        "UNWIND [1, 2, 3] AS x CALL (x) { MATCH (p:P) CREATE (:IT {i: p.i}) } \
         CREATE (:After {k: 3, x: x})",
        "UNWIND [1, 2, 3] AS x CALL { CREATE (:IT) } CREATE (:After {k: 4, x: x})",
    ]
    .iter()
    .enumerate()
    {
        let (status, body) = query(&app, q).await;
        assert_eq!(status, StatusCode::OK, "{q}: {body}");
        assert_eq!(
            count(
                &app,
                &format!("MATCH (a:After {{k: {k}}}) RETURN count(a) AS c")
            )
            .await,
            3,
            "{q}: {body}"
        );
    }
}

/// `CALL { … } IN TRANSACTIONS` followed by another clause is refused with
/// a client error and writes nothing; the same body as one transaction
/// (no IN TRANSACTIONS) followed by the clause runs both per row.
#[tokio::test]
async fn in_transactions_followed_by_another_clause() {
    let (app, _) = app("rq132-itx-after").await;
    let (status, body) = query(
        &app,
        "UNWIND [1, 2, 3] AS x CALL (x) { CREATE (:IT {x: x}) } IN TRANSACTIONS OF 2 ROWS \
         CREATE (:After {x: x})",
    )
    .await;
    assert!(status.is_client_error(), "{status} {body}");
    assert_eq!(count(&app, "MATCH (n) RETURN count(n) AS c").await, 0);
    let (status, body) = query(
        &app,
        "UNWIND [1, 2, 3] AS x CALL (x) { MATCH (p:P) CREATE (:IT {x: x}) } \
         IN TRANSACTIONS OF 2 ROWS RETURN count(*) AS c",
    )
    .await;
    assert!(status.is_client_error(), "{status} {body}");
    assert_eq!(count(&app, "MATCH (n) RETURN count(n) AS c").await, 0);
    // The batched form on its own still runs every row's body.
    let (status, body) = query(
        &app,
        "UNWIND [1, 2, 3] AS x CALL (x) { UNWIND [1, 2] AS k CREATE (:IT {x: x, k: k}) } \
         IN TRANSACTIONS OF 2 ROWS",
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(count(&app, "MATCH (n:IT) RETURN count(n) AS c").await, 6);
    let (status, body) = query(
        &app,
        "UNWIND [1, 2, 3] AS x CALL (x) { CREATE (:IT2 {x: x}) } CREATE (:After {x: x})",
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(count(&app, "MATCH (n:After) RETURN count(n) AS c").await, 3);
}

/// A writing unit CALL as the first clause runs once over one empty row,
/// and the clause after it runs once too, whether the body yields one row,
/// many or none (3.7.0 dropped the trailing write).
#[tokio::test]
async fn first_clause_unit_call_then_a_write() {
    let (app, _) = app("rq132-first").await;
    for (q, it, after) in [
        ("CALL { CREATE (:IT) } CREATE (:After)", 1, 1),
        (
            "CALL { UNWIND [1, 2, 3] AS k CREATE (:IT {k: k}) } CREATE (:After)",
            4,
            2,
        ),
        (
            "CALL { MATCH (n:Missing) CREATE (:IT) } CREATE (:After)",
            4,
            3,
        ),
    ] {
        let (status, body) = query(&app, q).await;
        assert_eq!(status, StatusCode::OK, "{q}: {body}");
        assert_eq!(
            count(&app, "MATCH (n:IT) RETURN count(n) AS c").await,
            it,
            "{q}"
        );
        assert_eq!(
            count(&app, "MATCH (n:After) RETURN count(n) AS c").await,
            after,
            "{q}"
        );
    }
    let (status, body) = query(&app, "CALL { CREATE (:IT) } RETURN 1 AS c").await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["rows"].as_array().map(Vec::len), Some(1), "{body}");
    assert_eq!(count(&app, "MATCH (n:IT) RETURN count(n) AS c").await, 5);
}
