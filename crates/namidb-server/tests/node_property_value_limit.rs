//! A node property value the property pages cannot store is refused with a
//! 400 before anything is staged: a Map key longer than the property name
//! limit (1,024 bytes), a value with more than 1,000,000 elements, an
//! encoded value larger than 64 MiB. 3.7.0 acknowledged each of these, then
//! failed every flush of the namespace. After the refusals nothing is
//! staged, the flush succeeds, and values at the limits are still accepted
//! and flushed.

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

async fn count(app: &axum::Router, query: &str) -> i64 {
    let (status, body) = send(app, query, json!({})).await;
    assert_eq!(status, StatusCode::OK, "{query}: {body}");
    body["rows"][0]["c"]
        .as_i64()
        .unwrap_or_else(|| panic!("{query}: {body}"))
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn node_property_values_the_pages_cannot_store_are_refused_before_staging() {
    let name = "node-property-value-limit";
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let (_discard, paths) = namidb_storage::parse_uri(&format!("memory://{name}")).unwrap();
    let writer = namidb_storage::WriterSession::open(store.clone(), paths)
        .await
        .unwrap();
    let app = namidb_server::build_router(namidb_server::AppState::new(writer, None, name.into()));

    let long_key = "k".repeat(1_025);
    let longer_key = "k".repeat(1_100);
    let refused: Vec<(String, Value, &str)> = vec![
        (
            "CREATE (:N {m: $m})".into(),
            json!({ "m": { long_key.clone(): 1 } }),
            "NAMIDB_NODE_PROPERTY_MAX_NAME_BYTES",
        ),
        (
            format!("CREATE (:N {{m: {{{longer_key}: 1}}}})"),
            json!({}),
            "NAMIDB_NODE_PROPERTY_MAX_NAME_BYTES",
        ),
        (
            "CREATE (:N {l: range(1, 1000001)})".into(),
            json!({}),
            "NAMIDB_NODE_PROPERTY_MAX_VALUE_ELEMENTS",
        ),
        (
            // 900,000 strings of 86 characters: about 82 MB encoded.
            format!(
                "CREATE (:N {{l: [i IN range(1, 900000) | '{}' + toString(1000000 + i)]}})",
                "x".repeat(79)
            ),
            json!({}),
            "NAMIDB_NODE_PROPERTY_MAX_VALUE_BYTES",
        ),
        (
            "CREATE (n:N) SET n.m = $m".into(),
            json!({ "m": { long_key.clone(): 1 } }),
            "NAMIDB_NODE_PROPERTY_MAX_NAME_BYTES",
        ),
    ];
    for (query, params, setting) in &refused {
        let (status, body) = send(&app, query, params.clone()).await;
        let shown: String = query.chars().take(80).collect();
        assert_eq!(status, StatusCode::BAD_REQUEST, "{shown}: {body}");
        let text = body.to_string();
        assert!(
            text.contains(setting),
            "{shown}: the refusal names {setting}: {body}"
        );
    }
    assert_eq!(count(&app, "MATCH (n:N) RETURN count(n) AS c").await, 0);
    let (status, body) = flush(&app).await;
    assert_eq!(status, StatusCode::OK, "flush after the refusals: {body}");

    // At the limits: accepted, and flushed.
    let key = "k".repeat(1_024);
    for (query, params) in [
        ("CREATE (:N {m: $m})", json!({ "m": { key: 1 } })),
        ("CREATE (:N {l: range(1, 999999)})", json!({})),
    ] {
        let (status, body) = send(&app, query, params).await;
        assert_eq!(status, StatusCode::OK, "{query}: {body}");
    }
    let (status, body) = flush(&app).await;
    assert_eq!(status, StatusCode::OK, "flush at the limits: {body}");
    assert_eq!(count(&app, "MATCH (n:N) RETURN count(n) AS c").await, 2);
}
