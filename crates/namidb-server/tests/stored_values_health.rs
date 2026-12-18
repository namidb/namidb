//! A namespace whose WAL holds rows an earlier release acknowledged but the
//! current write checks refuse (here a node value nested 40 levels, which
//! 3.7.0 acknowledged and then could not flush) reports them in
//! `/v0/health` as `stored_values` from its open, also when the server sets
//! its fence policy, and its flush writes them.

use std::collections::BTreeMap;
use std::sync::Arc;

use axum::body::{to_bytes, Body};
use axum::http::{Request, StatusCode};
use namidb_core::id::NodeId;
use namidb_core::value::Value;
use namidb_storage::NodeWriteRecord;
use object_store::memory::InMemory;
use object_store::ObjectStore;
use serde_json::Value as Json;
use tower::ServiceExt;

async fn call(
    app: &axum::Router,
    method: &str,
    uri: &str,
    body: Option<Json>,
) -> (StatusCode, Json) {
    let body = body
        .map(|b| serde_json::to_vec(&b).unwrap())
        .unwrap_or_default();
    let request = Request::builder()
        .method(method)
        .uri(uri)
        .header("content-type", "application/json")
        .body(Body::from(body))
        .unwrap();
    let response = app.clone().oneshot(request).await.unwrap();
    let status = response.status();
    let bytes = to_bytes(response.into_body(), usize::MAX).await.unwrap();
    let json = serde_json::from_slice(&bytes)
        .unwrap_or_else(|_| Json::String(String::from_utf8_lossy(&bytes).into()));
    (status, json)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn health_reports_rows_the_checks_refuse_and_the_flush_keeps_them() {
    let name = "stored-values-health";
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let (_discard, paths) = namidb_storage::parse_uri(&format!("memory://{name}")).unwrap();
    let mut deep = Value::Str("x".into());
    for _ in 0..40 {
        deep = Value::List(vec![deep]);
    }
    {
        let mut writer = namidb_storage::WriterSession::open(store.clone(), paths.clone())
            .await
            .unwrap();
        let record = NodeWriteRecord {
            properties: BTreeMap::from([
                ("v".to_string(), deep.clone()),
                ("k".into(), Value::I64(1)),
            ]),
            schema_version: 1,
            ..Default::default()
        };
        writer
            .upsert_node_unchecked_for_tests(["Old".to_string()], NodeId::new(), &record)
            .unwrap();
        writer.commit_batch().await.unwrap();
    }

    let writer = namidb_storage::WriterSession::open(store.clone(), paths)
        .await
        .unwrap();
    let state = namidb_server::AppState::new(writer, None, name.into())
        .with_fence_policy(namidb_server::recovery::FencePolicy::Steal);
    let app = namidb_server::build_router(state);
    // The open walks the replayed rows on a thread of its own: the server
    // reports them once that walk ends (here within milliseconds).
    let mut health = serde_json::Value::Null;
    for _ in 0..1000 {
        let (status, body) = call(&app, "GET", "/v0/health", None).await;
        assert_eq!(status, StatusCode::OK, "{body}");
        health = body;
        if health.get("stored_values").is_some_and(|v| !v.is_null()) {
            break;
        }
        tokio::time::sleep(std::time::Duration::from_millis(10)).await;
    }
    let stored = health["stored_values"].as_str().unwrap_or_default();
    assert!(
        stored.contains("1 node(s)") && stored.contains("depth exceeds 32"),
        "{health}"
    );
    assert!(health.get("flush").is_none(), "{health}");

    let (status, body) = call(&app, "POST", "/v0/admin/flush", None).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let (status, body) = call(
        &app,
        "POST",
        "/v0/cypher",
        Some(serde_json::json!({"query": "MATCH (n:Old) RETURN n.v AS v", "params": {}})),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let mut expected = serde_json::json!("x");
    for _ in 0..40 {
        expected = serde_json::json!([expected]);
    }
    assert_eq!(body["rows"][0]["v"], expected);
    // A new write of such a value is still refused.
    let (status, body) = call(
        &app,
        "POST",
        "/v0/cypher",
        Some(serde_json::json!({
            "query": "CREATE (:Old {v: reduce(acc = 'x', i IN range(1, 40) | [acc])})",
            "params": {}
        })),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
}
