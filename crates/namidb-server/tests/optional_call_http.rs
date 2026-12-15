//! 3.8 (Q3): `OPTIONAL CALL`, `CALL (*) { … }` (also with IN
//! TRANSACTIONS) and pattern comprehensions in the new clause positions,
//! through the real router: the status codes and the rows a client sees.

use std::sync::Arc;

use axum::body::{to_bytes, Body};
use axum::http::{Request, StatusCode};
use namidb_core::id::NamespaceId;
use namidb_server::{build_router, AppState};
use namidb_storage::{NamespacePaths, WriterSession};
use object_store::memory::InMemory;
use serde_json::{json, Value};
use tower::ServiceExt;

async fn app(name: &str) -> axum::Router {
    let writer = WriterSession::open(
        Arc::new(InMemory::new()),
        NamespacePaths::new("tenants", NamespaceId::new(name).unwrap()),
    )
    .await
    .unwrap();
    build_router(AppState::new(writer, None, name.into()))
}

async fn query(app: &axum::Router, q: &str) -> (StatusCode, Value) {
    let bytes = serde_json::to_vec(&json!({ "query": q })).unwrap();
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

async fn ok(app: &axum::Router, q: &str) -> Value {
    let (status, body) = query(app, q).await;
    assert_eq!(status, StatusCode::OK, "{q}: {body}");
    body
}

async fn seed(app: &axum::Router) {
    ok(
        app,
        "CREATE (l1:L {name: 'L1'}), (l2:L {name: 'L2'}), (:L {name: 'L3'}), \
                (l1)-[:T]->(:A {num: 1}), (l1)-[:T]->(:A {num: 2}), (l2)-[:T]->(:A {num: 3}), \
                (:Doc {body: 'alpha beta'}), (:Doc {body: 'gamma'})",
    )
    .await;
}

#[tokio::test]
async fn optional_call_answers_with_null_rows() {
    let app = app("q3-http-optcall").await;
    seed(&app).await;
    let body = ok(
        &app,
        "UNWIND ['alpha', 'zzz'] AS q \
         OPTIONAL CALL search.bm25({label: 'Doc', text_property: 'body', query: q}) YIELD node \
         RETURN q, node.body AS b ORDER BY q",
    )
    .await;
    assert_eq!(
        body["rows"],
        json!([{"q": "alpha", "b": "alpha beta"}, {"q": "zzz", "b": null}]),
        "{body}"
    );
    let body = ok(
        &app,
        "MATCH (l:L) OPTIONAL CALL (l) { MATCH (l)-[:T]->(a) RETURN a.num AS n } \
         RETURN l.name AS l, n ORDER BY l, n",
    )
    .await;
    assert_eq!(
        body["rows"],
        json!([
            {"l": "L1", "n": 1}, {"l": "L1", "n": 2}, {"l": "L2", "n": 3}, {"l": "L3", "n": null}
        ]),
        "{body}"
    );
    assert_eq!(body["columns"], json!(["l", "n"]));
}

#[tokio::test]
async fn optional_call_refusals_are_client_errors() {
    let app = app("q3-http-optcall-refuse").await;
    seed(&app).await;
    for q in [
        "MATCH (l:L) OPTIONAL CALL (l) { CREATE (l)-[:T]->(:A) RETURN 1 AS one } RETURN one",
        "OPTIONAL CALL db.labels()",
        "OPTIONAL WITH 1 AS x RETURN x",
    ] {
        let (status, body) = query(&app, q).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{q}: {body}");
    }
    let (_, body) = query(&app, "OPTIONAL WITH 1 AS x RETURN x").await;
    assert!(
        body["error"]
            .as_str()
            .is_some_and(|e| e.contains("expected `MATCH` or `CALL` after `OPTIONAL`")),
        "{body}"
    );
}

#[tokio::test]
async fn call_star_is_accepted() {
    let app = app("q3-http-call-star").await;
    seed(&app).await;
    // 3.7 answered 400 ("CALL (*) { … } is not supported").
    let body = ok(
        &app,
        "MATCH (l:L) WITH l, range(1, 500) AS unused \
         CALL (*) { MATCH (l)-[:T]->(a) RETURN count(a) AS c } RETURN l.name AS l, c ORDER BY l",
    )
    .await;
    assert_eq!(
        body["rows"],
        json!([{"l": "L1", "c": 2}, {"l": "L2", "c": 1}, {"l": "L3", "c": 0}]),
        "{body}"
    );
    let (status, body) = query(&app, "MATCH (l:L) CALL (*) { RETURN 1 AS l } RETURN l").await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
}

#[tokio::test]
async fn call_star_in_transactions_imports_what_the_body_reads() {
    let app = app("q3-http-call-star-itx").await;
    let body = ok(
        &app,
        "UNWIND range(1, 9) AS i WITH i, 'unused' AS other \
         CALL (*) { CREATE (:Item {i: i}) } IN TRANSACTIONS OF 4 ROWS",
    )
    .await;
    assert_eq!(body["transactions"]["committed_batches"], 3, "{body}");
    assert_eq!(body["write_outcome"]["nodes_created"], 9, "{body}");
    let body = ok(&app, "MATCH (n:Item) RETURN sum(n.i) AS s").await;
    assert_eq!(body["rows"][0]["s"], 45);
    // Node imports are re-read per batch, as with CALL (n).
    let body = ok(
        &app,
        "MATCH (n:Item) CALL (*) { SET n.j = n.i * 2 } IN TRANSACTIONS OF 5 ROWS",
    )
    .await;
    assert_eq!(body["transactions"]["committed_batches"], 2, "{body}");
    let body = ok(&app, "MATCH (n:Item) RETURN sum(n.j) AS s").await;
    assert_eq!(body["rows"][0]["s"], 90);
}

#[tokio::test]
async fn pattern_comprehensions_in_new_positions_answer() {
    let app = app("q3-http-pc").await;
    seed(&app).await;
    ok(
        &app,
        "MATCH (l:L) CREATE (:C {of: l.name, n: size([(l)-[:T]->(a) | a.num])})",
    )
    .await;
    let body = ok(&app, "MATCH (c:C) RETURN c.of AS l, c.n AS n ORDER BY l").await;
    assert_eq!(
        body["rows"],
        json!([{"l": "L1", "n": 2}, {"l": "L2", "n": 1}, {"l": "L3", "n": 0}]),
        "{body}"
    );
    let body = ok(
        &app,
        "MATCH (l:L {name: 'L1'}) MATCH (a:A {num: size([(l)-[:T]->(x) | x])}) RETURN a.num AS n",
    )
    .await;
    assert_eq!(body["rows"], json!([{"n": 2}]), "{body}");
    // The one position left names itself.
    let (status, body) = query(
        &app,
        "MATCH (l:L) RETURN reduce(s = 0, x IN [l] | s + size([(x)-[:T]->(a) | a])) AS v",
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    assert!(
        body["error"]
            .as_str()
            .is_some_and(|e| e.contains("reduce() body")),
        "{body}"
    );
}
