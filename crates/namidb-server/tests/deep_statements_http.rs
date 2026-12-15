//! 3.8 (f8): one request must never be able to abort the server process.
//!
//! A single statement with thousands of chained clauses, UNION parts,
//! nested `CALL { … }` / `FOREACH` blocks, pattern steps, label
//! alternatives or chained property accesses drove a recursive pass (the
//! parser, lowering, the optimiser, `EXPLAIN`, execution, the plan's drop)
//! past the query thread's stack: the process aborted with "stack
//! overflow", 3.7.0 included (4,096 chained `WITH` clauses on both). Past
//! the parser's depth limit such a statement is now refused with the
//! ordinary 400 `parse_error` before anything recurses, and the server
//! keeps serving.

use std::sync::Arc;

use axum::body::{to_bytes, Body};
use axum::http::{Request, StatusCode};
use namidb_core::id::NamespaceId;
use namidb_server::{build_router, AppState};
use namidb_storage::{NamespacePaths, WriterSession};
use object_store::memory::InMemory;
use serde_json::{json, Value};
use tower::ServiceExt;

async fn query(app: &axum::Router, body: Value) -> (StatusCode, Value) {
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

/// The deep shapes, `n` levels each.
fn deep(n: usize) -> Vec<(&'static str, String)> {
    let mut call_nested = "RETURN 1 AS x".to_string();
    for _ in 0..n {
        call_nested = format!("CALL {{ {call_nested} }} RETURN x");
    }
    vec![
        (
            "with",
            format!("WITH 1 AS s{} RETURN s", " WITH s + 1 AS s".repeat(n)),
        ),
        (
            "with_write",
            format!(
                "WITH 1 AS s{} CREATE (:Deep {{n: s}}) RETURN s",
                " WITH s + 1 AS s".repeat(n)
            ),
        ),
        (
            "explain_with",
            format!(
                "EXPLAIN WITH 1 AS s{} RETURN s",
                " WITH s + 1 AS s".repeat(n)
            ),
        ),
        (
            "union",
            (0..n)
                .map(|i| format!("RETURN {i} AS x"))
                .collect::<Vec<_>>()
                .join(" UNION "),
        ),
        ("call_nested", call_nested),
        (
            "foreach_nested",
            format!(
                "CREATE (n:F) {}SET n.v = 1{}",
                "FOREACH (x IN [1] | ".repeat(n),
                ")".repeat(n)
            ),
        ),
        (
            "match_hops",
            format!("MATCH (a:Deep){} RETURN count(*) AS c", "-->()".repeat(n)),
        ),
        (
            "label_alternatives",
            format!(
                "MATCH (n:{}) RETURN count(n) AS c",
                (0..n)
                    .map(|i| format!("L{i}"))
                    .collect::<Vec<_>>()
                    .join("|")
            ),
        ),
        (
            "property_chain",
            format!("WITH {{a: 1}} AS m RETURN m{} AS x", ".a".repeat(n)),
        ),
    ]
}

/// Statements parse on the thread that serves the request and reads run on
/// the runtime's blocking threads; a test build's frames are larger than a
/// release server's, so give both far more room than its 64 MiB.
fn on_big_stack(f: impl FnOnce() + Send + 'static) {
    std::thread::Builder::new()
        .stack_size(1024 * 1024 * 1024)
        .spawn(f)
        .unwrap()
        .join()
        .expect("the test thread panicked");
}

#[test]
fn deep_statements_get_a_400_and_the_server_keeps_serving() {
    on_big_stack(|| {
        tokio::runtime::Builder::new_current_thread()
            .enable_all()
            // Reads run on the runtime's blocking threads, as in the server.
            .thread_stack_size(1024 * 1024 * 1024)
            .build()
            .unwrap()
            .block_on(async {
                let writer = WriterSession::open(
                    Arc::new(InMemory::new()),
                    NamespacePaths::new("tenants", NamespaceId::new("f8-deep").unwrap()),
                )
                .await
                .unwrap();
                let app = build_router(AppState::new(writer, None, "f8-deep".into()));
                for (shape, statement) in deep(65_536) {
                    let (status, body) = query(&app, json!({ "query": statement })).await;
                    assert_eq!(status, StatusCode::BAD_REQUEST, "{shape}: {body}");
                    assert_eq!(body["code"], "parse_error", "{shape}: {body}");
                    let message = body["error"].as_str().unwrap_or_default();
                    assert!(message.contains("too deep"), "{shape}: {message}");
                }
                // Moderately deep statements answer as before.
                let (status, body) = query(
                    &app,
                    json!({ "query": format!(
                        "WITH 1 AS s{} RETURN s",
                        " WITH s + 1 AS s".repeat(64)
                    ) }),
                )
                .await;
                assert_eq!(status, StatusCode::OK, "{body}");
                assert_eq!(body["rows"], json!([{"s": 65}]), "{body}");
                // Nested parameters past the JSON nesting bound are a 400 too.
                let nested: Value =
                    serde_json::from_str(&format!("{}1{}", "[".repeat(100), "]".repeat(100)))
                        .unwrap();
                let (status, _) = query(
                    &app,
                    json!({ "query": "RETURN size($p) AS n", "params": { "p": nested } }),
                )
                .await;
                assert_eq!(status, StatusCode::OK);
                let raw = format!(
                    "{{\"query\": \"RETURN $p AS p\", \"params\": {{\"p\": {}1{}}}}}",
                    "[".repeat(100_000),
                    "]".repeat(100_000)
                );
                let response = app
                    .clone()
                    .oneshot(
                        Request::builder()
                            .method("POST")
                            .uri("/v0/cypher")
                            .header("content-type", "application/json")
                            .header(axum::http::header::CONTENT_LENGTH, raw.len().to_string())
                            .body(Body::from(raw))
                            .unwrap(),
                    )
                    .await
                    .unwrap();
                assert!(response.status().is_client_error(), "{}", response.status());
                let (status, body) = query(&app, json!({ "query": "RETURN 1 AS one" })).await;
                assert_eq!(status, StatusCode::OK, "{body}");
            });
    });
}
