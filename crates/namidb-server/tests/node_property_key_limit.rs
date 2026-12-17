//! A node write that would give the namespace more distinct node property
//! names than the property pages hold (`NAMIDB_NODE_PROPERTY_MAX_PROPERTIES`,
//! 65,536 by default; lowered here) is refused with a 400 before anything is
//! staged, whatever the form: CREATE, SET, SET +=, MERGE, an UNWIND batch, a
//! parameter map. 3.7.0 acknowledged such writes, then every flush and
//! compaction of the namespace failed. The count is exact at the limit, also
//! after a restart (seeded from the flushed catalogs and the replayed
//! memtable), and a store that already holds too many names (written with a
//! higher limit, as 3.7.0 did) opens, reads, reports it in `/v0/health`,
//! and flushes (without property pages for that SST). Names no node holds
//! any more are freed at the next flush, or at the next compaction when they
//! were already flushed, without a restart.
//!
//! One test: the limit is a process-wide setting.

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

async fn compact(app: &axum::Router) -> (StatusCode, String) {
    let request = Request::builder()
        .method("POST")
        .uri("/v0/admin/compact")
        .body(Body::empty())
        .unwrap();
    let response = app.clone().oneshot(request).await.unwrap();
    let status = response.status();
    let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
    (status, String::from_utf8_lossy(&body).into_owned())
}

async fn health(app: &axum::Router) -> Value {
    let request = Request::builder()
        .method("GET")
        .uri("/v0/health")
        .body(Body::empty())
        .unwrap();
    let response = app.clone().oneshot(request).await.unwrap();
    let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
    serde_json::from_slice(&body).unwrap()
}

async fn open(store: &Arc<dyn ObjectStore>, name: &str) -> axum::Router {
    let (_discard, paths) = namidb_storage::parse_uri(&format!("memory://{name}")).unwrap();
    let writer = namidb_storage::WriterSession::open(store.clone(), paths)
        .await
        .unwrap();
    namidb_server::build_router(namidb_server::AppState::new(writer, None, name.into()))
}

async fn count(app: &axum::Router, query: &str) -> i64 {
    let (status, body) = send(app, query, json!({})).await;
    assert_eq!(status, StatusCode::OK, "{query}: {body}");
    body["rows"][0]["c"]
        .as_i64()
        .unwrap_or_else(|| panic!("{query}: {body}"))
}

/// `{p<from>: 1, ..., p<to - 1>: 1}` as Cypher map text.
fn props(prefix: &str, from: usize, to: usize) -> String {
    let items: Vec<String> = (from..to).map(|i| format!("{prefix}{i}: 1")).collect();
    format!("{{{}}}", items.join(", "))
}

fn props_json(prefix: &str, from: usize, to: usize) -> Value {
    Value::Object(
        (from..to)
            .map(|i| (format!("{prefix}{i}"), json!(1)))
            .collect(),
    )
}

fn set_limit(limit: usize) {
    std::env::set_var("NAMIDB_NODE_PROPERTY_MAX_PROPERTIES", limit.to_string());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn node_property_names_past_the_catalog_limit_are_refused_before_staging() {
    let name = "node-property-key-limit";
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    set_limit(64);
    let app = open(&store, name).await;
    for query in [
        (format!("CREATE (:A {})", props("p", 0, 40))),
        (format!("CREATE (:B {})", props("p", 10, 50))),
        (format!("CREATE (:C {})", props("p", 0, 10))),
    ] {
        let (status, body) = send(&app, &query, json!({})).await;
        assert_eq!(status, StatusCode::OK, "{query}: {body}");
    }
    // 50 names now. Every form that would add 15 more is refused.
    let refused: Vec<(String, Value)> = vec![
        (format!("CREATE (:D {})", props("q", 0, 15)), json!({})),
        (
            "CREATE (:D $m)".into(),
            json!({ "m": props_json("q", 0, 15) }),
        ),
        (
            format!("MATCH (n:C) SET n += {}", props("q", 0, 15)),
            json!({}),
        ),
        (
            format!(
                "MATCH (n:C) SET {}",
                (0..15)
                    .map(|i| format!("n.q{i} = 1"))
                    .collect::<Vec<_>>()
                    .join(", ")
            ),
            json!({}),
        ),
        (format!("MERGE (n:D {})", props("q", 0, 15)), json!({})),
        (
            format!(
                "MERGE (n:D {{k: 1}}) ON CREATE SET n += {}",
                props("q", 0, 14)
            ),
            json!({}),
        ),
        (
            "UNWIND $rows AS row CREATE (n:D) SET n = row".into(),
            json!({ "rows": (0..15).map(|i| json!({ format!("q{i}"): i })).collect::<Vec<_>>() }),
        ),
        // A first row that fits and a later one that does not: nothing stays.
        (
            "UNWIND $rows AS row CREATE (n:D) SET n += row".into(),
            json!({ "rows": [props_json("q", 0, 10), props_json("q", 10, 15)] }),
        ),
    ];
    for (query, params) in &refused {
        let (status, body) = send(&app, query, params.clone()).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{query}: {body}");
        assert_eq!(body["code"], "eval_error", "{query}: {body}");
        let message = body.to_string();
        assert!(
            message.contains("NAMIDB_NODE_PROPERTY_MAX_PROPERTIES=64"),
            "{query}: {body}"
        );
    }
    assert_eq!(count(&app, "MATCH (n:D) RETURN count(n) AS c").await, 0);
    assert_eq!(
        count(
            &app,
            "MATCH (n:C) WHERE n.q0 IS NOT NULL RETURN count(n) AS c"
        )
        .await,
        0
    );
    // A name the catalog cannot hold: empty, or over 1,024 bytes.
    for key in [String::new(), "x".repeat(1025)] {
        let mut map = serde_json::Map::new();
        map.insert(key, json!(1));
        let (status, body) = send(&app, "CREATE (:E $m)", json!({ "m": map })).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    }
    // Exactly at the limit: 14 more fit, then one more does not, while
    // names already stored stay writable.
    let (status, body) = send(
        &app,
        &format!("CREATE (:D {})", props("q", 0, 14)),
        json!({}),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let (status, body) = send(&app, "CREATE (:D {q99: 1})", json!({})).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    let (status, body) = send(
        &app,
        &format!("CREATE (:F {})", props("p", 0, 50)),
        json!({}),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let (status, body) = flush(&app).await;
    assert!(status.is_success(), "flush: {status} {body}");
    drop(app);

    // After a restart the count comes from the flushed catalog.
    let app = open(&store, name).await;
    let (status, body) = send(&app, "CREATE (:D {q99: 1})", json!({})).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    let (status, body) = send(&app, "MATCH (n:D) REMOVE n.q13", json!({})).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let (status, body) = send(&app, "CREATE (:D {q0: 2})", json!({})).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(count(&app, "MATCH (n:D) RETURN count(n) AS c").await, 2);
    let (status, body) = flush(&app).await;
    assert!(status.is_success(), "flush: {status} {body}");
    drop(app);

    // Names nobody holds any more are freed at the next flush (a name only
    // the memtable held) or compaction (a name already flushed), without a
    // restart: 3.8.0 release candidates freed them only on reopen.
    let freed = "node-property-key-limit-freed";
    let app = open(&store, freed).await;
    for query in [
        format!("CREATE (:Keep {})", props("p", 0, 40)),
        format!("CREATE (:Gone {})", props("g", 0, 24)),
    ] {
        let (status, body) = send(&app, &query, json!({})).await;
        assert_eq!(status, StatusCode::OK, "{query}: {body}");
    }
    let (status, body) = send(&app, "CREATE (:Keep {fresh0: 1})", json!({})).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "64 names: {body}");
    let (status, body) = send(&app, "MATCH (n:Gone) DETACH DELETE n", json!({})).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let (status, body) = flush(&app).await;
    assert!(status.is_success(), "flush: {status} {body}");
    let (status, body) = send(&app, "CREATE (:Keep {fresh0: 1})", json!({})).await;
    assert_eq!(
        status,
        StatusCode::OK,
        "the deleted node's names were never flushed: freed at the flush: {body}"
    );
    // 41 names. Flush 23 more, delete them: still held by the flushed SST
    // until a compaction drops the deleted node.
    let (status, body) = send(
        &app,
        &format!("CREATE (:Gone {})", props("h", 0, 23)),
        json!({}),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let (status, body) = flush(&app).await;
    assert!(status.is_success(), "flush: {status} {body}");
    let (status, body) = send(&app, "MATCH (n:Gone) DETACH DELETE n", json!({})).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let (status, body) = flush(&app).await;
    assert!(status.is_success(), "flush: {status} {body}");
    let (status, body) = send(&app, "CREATE (:Keep {fresh1: 1})", json!({})).await;
    assert_eq!(
        status,
        StatusCode::BAD_REQUEST,
        "flushed names stay: {body}"
    );
    let (status, body) = compact(&app).await;
    assert!(status.is_success(), "compact: {status} {body}");
    let (status, body) = send(&app, "CREATE (:Keep {fresh1: 1})", json!({})).await;
    assert_eq!(status, StatusCode::OK, "freed by the compaction: {body}");
    assert_eq!(count(&app, "MATCH (n:Keep) RETURN count(n) AS c").await, 3);
    assert_eq!(count(&app, "MATCH (n:Gone) RETURN count(n) AS c").await, 0);
    drop(app);

    // A store written past the limit (here with a higher one, as 3.7.0
    // allowed): it opens, reads, reports the names in `/v0/health`, and
    // flushes (the node SST is written without property pages; its values
    // read back from the SST body), new names are refused until the extra
    // properties are gone, and then a compaction frees them.
    let poisoned = "node-property-key-limit-poisoned";
    set_limit(1000);
    let app = open(&store, poisoned).await;
    let (status, body) = send(
        &app,
        &format!("CREATE (n:P {})", props("p", 0, 60)),
        json!({}),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let (status, body) = send(
        &app,
        &format!("CREATE (n:X {})", props("x", 0, 20)),
        json!({}),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    drop(app);
    set_limit(64);
    let app = open(&store, poisoned).await;
    // A write sent as soon as the server answers is checked against every
    // name the replayed rows hold, though the open counts them on a thread
    // of its own: staging waits for that count.
    let (status, body) = send(&app, "CREATE (:P {fresh: 1})", json!({})).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    // Reported once the open's walk over the replayed rows ends (also when
    // a write merged it first).
    let mut health = health(&app).await;
    for _ in 0..1000 {
        if health.get("stored_values").is_some_and(|v| !v.is_null()) {
            break;
        }
        tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        health = self::health(&app).await;
    }
    let stored = health["stored_values"].as_str().unwrap_or_default();
    assert!(stored.contains("80 distinct property names"), "{health}");
    assert!(health.get("flush").is_none(), "{health}");
    assert_eq!(count(&app, "MATCH (n:P) RETURN count(n) AS c").await, 1);
    assert_eq!(count(&app, "MATCH (n:X) RETURN n.x19 AS c").await, 1);
    let (status, body) = flush(&app).await;
    assert!(
        status.is_success(),
        "a flush writes every acknowledged row: {status} {body}"
    );
    assert_eq!(count(&app, "MATCH (n:X) RETURN n.x19 AS c").await, 1);
    assert_eq!(count(&app, "MATCH (n:P) RETURN n.p59 AS c").await, 1);
    let (status, body) = send(&app, "CREATE (:P {fresh: 1})", json!({})).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    let (status, body) = send(&app, "CREATE (:P {p1: 7})", json!({})).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let (status, body) = send(&app, "MATCH (n:X) DETACH DELETE n", json!({})).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let (status, body) = flush(&app).await;
    assert!(
        status.is_success(),
        "flush after the repair: {status} {body}"
    );
    let (status, body) = compact(&app).await;
    assert!(status.is_success(), "compact: {status} {body}");
    let (status, body) = send(&app, "CREATE (:P {fresh: 1})", json!({})).await;
    assert_eq!(
        status,
        StatusCode::OK,
        "61 names after the compaction: {body}"
    );
    assert_eq!(count(&app, "MATCH (n:P) RETURN count(n) AS c").await, 3);
    assert_eq!(
        count(&app, "MATCH (n:P {p1: 7}) RETURN count(n) AS c").await,
        1
    );
    let (status, body) = flush(&app).await;
    assert!(status.is_success(), "flush: {status} {body}");
    drop(app);
    let app = open(&store, poisoned).await;
    assert_eq!(count(&app, "MATCH (n:P) RETURN count(n) AS c").await, 3);
    assert_eq!(count(&app, "MATCH (n:X) RETURN count(n) AS c").await, 0);
    assert_eq!(count(&app, "MATCH (n:P) RETURN n.p59 AS c").await, 1);
    std::env::remove_var("NAMIDB_NODE_PROPERTY_MAX_PROPERTIES");
}
