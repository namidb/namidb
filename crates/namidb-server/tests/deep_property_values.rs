//! A property value nested deeper than the storage keeps (32 levels of lists
//! or maps) is refused with a 400 before anything is staged, however it is
//! built: a literal, an HTTP parameter, `reduce`, a list comprehension,
//! `collect`, `SET` or `MERGE ... ON CREATE SET`, on a node or a
//! relationship. 3.7.0 acknowledged such writes; from 33 levels every flush
//! then failed, and from about 62 levels every read of the namespace failed
//! too, also after a restart, and the node could not be deleted. Here every
//! acknowledged write flushes and reads back, also after a restart.

use std::sync::Arc;

use axum::body::{to_bytes, Body};
use axum::http::{Request, StatusCode};
use object_store::memory::InMemory;
use object_store::ObjectStore;
use serde_json::{json, Value};
use tower::ServiceExt;

async fn send(app: &axum::Router, query: &str, params: Value) -> (StatusCode, Value) {
    let body = serde_json::to_vec(&json!({ "query": query, "params": params })).unwrap();
    let request = Request::builder()
        .method("POST")
        .uri("/v0/cypher")
        .header("content-type", "application/json")
        .header("content-length", body.len().to_string())
        .body(Body::from(body))
        .unwrap();
    let response = app.clone().oneshot(request).await.unwrap();
    let status = response.status();
    let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
    let json = serde_json::from_slice(&body)
        .unwrap_or_else(|_| Value::String(String::from_utf8_lossy(&body).into()));
    (status, json)
}

async fn flush(app: &axum::Router) -> (StatusCode, String) {
    let request = Request::builder()
        .method("POST")
        .uri("/v0/admin/flush")
        .body(Body::empty())
        .unwrap();
    let response = app.clone().oneshot(request).await.unwrap();
    let status = response.status();
    let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
    (status, String::from_utf8_lossy(&body).into_owned())
}

async fn open(store: &Arc<dyn ObjectStore>, name: &str) -> axum::Router {
    let (_discard, paths) = namidb_storage::parse_uri(&format!("memory://{name}")).unwrap();
    let writer = namidb_storage::WriterSession::open(store.clone(), paths)
        .await
        .unwrap();
    namidb_server::build_router(namidb_server::AppState::new(writer, None, name.into()))
}

/// A list nested `depth` levels: `[[...[]...]]` with the innermost empty
/// list at depth `depth`.
fn nested_json(depth: usize) -> Value {
    let mut value = json!([]);
    for _ in 0..depth {
        value = json!([value]);
    }
    value
}

fn reduce_list(depth: usize) -> String {
    format!("reduce(acc = [], i IN range(1, {depth}) | [acc])")
}

fn reduce_map(depth: usize) -> String {
    format!("reduce(acc = {{}}, i IN range(1, {depth}) | {{a: acc}})")
}

async fn count(app: &axum::Router, query: &str) -> i64 {
    let (status, body) = send(app, query, json!({})).await;
    assert_eq!(status, StatusCode::OK, "{query}: {body}");
    body["rows"][0]["c"]
        .as_i64()
        .unwrap_or_else(|| panic!("{query}: {body}"))
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn values_deeper_than_the_storage_keeps_are_refused_and_the_rest_flushes() {
    let name = "deep-property-values";
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let app = open(&store, name).await;
    let (status, body) = send(
        &app,
        "CREATE (:Q {k: 0})-[:R {k: 0}]->(:Q {k: 1})",
        json!({}),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");

    let mut refused = Vec::new();
    for depth in [33usize, 62, 64] {
        refused.push((
            format!("CREATE (:P {{p: {}}})", reduce_list(depth)),
            json!({}),
        ));
        refused.push((
            format!("CREATE (:P {{p: {}}})", reduce_map(depth)),
            json!({}),
        ));
        refused.push((
            "CREATE (:P {p: $v})".to_string(),
            json!({ "v": nested_json(depth) }),
        ));
        refused.push((
            format!("CREATE (n:P) SET n.p = {}", reduce_list(depth)),
            json!({}),
        ));
        refused.push((
            format!(
                "MERGE (n:P {{k: 'm{depth}'}}) ON CREATE SET n.p = {}",
                reduce_list(depth)
            ),
            json!({}),
        ));
        refused.push((
            format!("CREATE (:P {{p: [x IN [1] | {}]}})", reduce_list(depth - 1)),
            json!({}),
        ));
        refused.push((
            format!(
                "UNWIND [1, 2] AS i WITH collect({}) AS c CREATE (:P {{p: c}})",
                reduce_list(depth - 1)
            ),
            json!({}),
        ));
        refused.push((
            "MATCH (a:Q {k: 0}), (b:Q {k: 1}) CREATE (a)-[:R {p: $v}]->(b)".to_string(),
            json!({ "v": nested_json(depth) }),
        ));
        refused.push((
            format!("MATCH (:Q)-[r:R]->(:Q) SET r.p = {}", reduce_list(depth)),
            json!({}),
        ));
    }
    for (query, params) in &refused {
        let (status, body) = send(&app, query, params.clone()).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{query}: {body}");
        assert_eq!(body["code"], "eval_error", "{query}: {body}");
    }
    // Nothing of a refused statement was staged.
    assert_eq!(count(&app, "MATCH (n:P) RETURN count(n) AS c").await, 0);
    assert_eq!(
        count(
            &app,
            "MATCH (:Q)-[r:R]->(:Q) WHERE r.p IS NOT NULL RETURN count(r) AS c"
        )
        .await,
        0
    );

    // 32 levels are stored, also as a parameter, on a relationship and on a
    // second relationship of the same pair.
    for query in [
        format!("CREATE (:P {{k: 'l', p: {}}})", reduce_list(32)),
        format!("CREATE (:P {{k: 'm', p: {}}})", reduce_map(32)),
        format!("MATCH (:Q)-[r:R]->(:Q) SET r.p = {}", reduce_list(32)),
        format!(
            "MATCH (a:Q {{k: 0}}), (b:Q {{k: 1}}) CREATE (a)-[:R {{p: {}}}]->(b)",
            reduce_list(32)
        ),
    ] {
        let (status, body) = send(&app, &query, json!({})).await;
        assert_eq!(status, StatusCode::OK, "{query}: {body}");
    }
    let (status, body) = send(
        &app,
        "CREATE (:P {k: 'param', p: $v})",
        json!({ "v": nested_json(32) }),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");

    let (status, body) = flush(&app).await;
    assert!(status.is_success(), "flush: {status} {body}");
    assert_eq!(count(&app, "MATCH (n:P) RETURN count(n) AS c").await, 3);
    assert_eq!(
        count(&app, "MATCH (:Q)-[r:R]->(:Q) RETURN count(r) AS c").await,
        2
    );
    let (status, body) = send(
        &app,
        "MATCH (n:P {k: 'param'}) RETURN n.p = $v AS same",
        json!({ "v": nested_json(32) }),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["rows"][0]["same"], true, "{body}");
    drop(app);

    // A restart reads the same.
    let app = open(&store, name).await;
    assert_eq!(count(&app, "MATCH (n:P) RETURN count(n) AS c").await, 3);
    assert_eq!(
        count(&app, "MATCH (:Q)-[r:R]->(:Q) RETURN count(r) AS c").await,
        2
    );
    let (status, body) = send(&app, "MATCH (n:P) DETACH DELETE n", json!({})).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let (status, body) = flush(&app).await;
    assert!(status.is_success(), "flush: {status} {body}");
    assert_eq!(count(&app, "MATCH (n:P) RETURN count(n) AS c").await, 0);
}
