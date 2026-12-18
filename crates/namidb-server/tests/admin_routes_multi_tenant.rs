//! Regression, multi-tenant router: with the Cypher request cap
//! full, the operator routes (statement list, cancel, flush) answer instead
//! of being refused with 503 `gate: "http"` (3.7 queued them; 3.8 shed
//! them with the Cypher load they exist to relieve). Single-test binary:
//! the read gate and the HTTP cap are process-wide and set from env.

use std::sync::Arc;
use std::time::{Duration, Instant};

use axum::body::{to_bytes, Body};
use axum::http::{Request, StatusCode};
use namidb_server::auth::AuthConfig;
use namidb_server::build_multi_tenant_router;
use namidb_server::memory::MemoryGovernor;
use namidb_server::metrics::Metrics;
use namidb_server::registry::{MaintenanceConfig, NamespaceRegistry};
use namidb_server::shared::SharedAppState;
use tower::ServiceExt;

#[derive(Debug)]
struct Answer {
    status: StatusCode,
    body: String,
    elapsed: Duration,
}

async fn send(app: axum::Router, method: &str, uri: &str, query: Option<&str>) -> Answer {
    let body = match query {
        Some(query) => serde_json::to_vec(&serde_json::json!({ "query": query })).unwrap(),
        None => Vec::new(),
    };
    let started = Instant::now();
    let response = app
        .oneshot(
            Request::builder()
                .method(method)
                .uri(uri)
                .header("content-type", "application/json")
                .header("content-length", body.len().to_string())
                .body(Body::from(body))
                .unwrap(),
        )
        .await
        .unwrap();
    let status = response.status();
    let bytes = to_bytes(response.into_body(), usize::MAX).await.unwrap();
    Answer {
        status,
        body: String::from_utf8_lossy(&bytes).into_owned(),
        elapsed: started.elapsed(),
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn operator_routes_answer_while_the_cypher_cap_is_full() {
    std::env::set_var("NAMIDB_MAX_CONCURRENT_QUERIES", "1");
    std::env::set_var("NAMIDB_QUERY_ADMISSION_WAIT_MS", "8000");
    std::env::set_var("NAMIDB_HTTP_MAX_CONCURRENCY", "2");
    // The opt-in HTTP shed: operator routes answer with it on too.
    std::env::set_var("NAMIDB_HTTP_SHED", "1");

    let dir = tempfile::tempdir().unwrap();
    let store = namidb_storage::parse_store(&format!("file://{}", dir.path().display())).unwrap();
    let metrics = Metrics::new(env!("CARGO_PKG_VERSION"), Duration::ZERO);
    let registry = Arc::new(NamespaceRegistry::new(
        store,
        String::new(),
        0,
        Duration::from_secs(3600),
        metrics.clone(),
        MaintenanceConfig::default(),
    ));
    let shared = SharedAppState::new_with_memory(
        registry,
        Arc::new(AuthConfig::open()),
        metrics,
        Duration::from_secs(30),
        Duration::from_secs(30),
        0,
        0,
        Duration::ZERO,
        0,
        0,
        Arc::new(MemoryGovernor::new(0)),
        Duration::from_secs(5),
        "default".to_string(),
    );
    let app = build_multi_tenant_router(shared);
    let seeded = send(
        app.clone(),
        "POST",
        "/ns/v0/cypher",
        Some("CREATE (:Q {v: 1})"),
    )
    .await;
    assert_eq!(seeded.status, StatusCode::OK, "{seeded:?}");

    // Hold the one read slot; two reads queue behind it and hold both
    // request permits.
    let plan = {
        let q = namidb_query::parse("MATCH (n:X) RETURN count(n) AS n").unwrap();
        namidb_query::plan(&q, &namidb_query::StatsCatalog::empty()).unwrap()
    };
    let held = namidb_server::acquire_read_admission(&plan, None)
        .await
        .expect("the one slot");
    let in_flight: Vec<_> = (0..2)
        .map(|_| {
            let app = app.clone();
            tokio::spawn(async move {
                send(
                    app,
                    "POST",
                    "/ns/v0/cypher",
                    Some("MATCH (q:Q) RETURN count(q) AS c"),
                )
                .await
            })
        })
        .collect();
    let started = Instant::now();
    loop {
        let text = send(app.clone(), "GET", "/v0/metrics", None).await.body;
        if text.contains("namidb_read_queue_depth{gate=\"read_slots\"} 2") {
            break;
        }
        assert!(started.elapsed() < Duration::from_secs(5), "never queued");
        tokio::time::sleep(Duration::from_millis(5)).await;
    }

    // The cap is full: one more Cypher request is not admitted at once.
    std::env::set_var("NAMIDB_QUERY_ADMISSION_WAIT_MS", "300");
    let over = send(
        app.clone(),
        "POST",
        "/ns/v0/cypher",
        Some("RETURN 1 AS one"),
    )
    .await;
    assert_eq!(over.status, StatusCode::SERVICE_UNAVAILABLE, "{over:?}");
    assert!(over.body.contains("\"gate\":\"http\""), "{over:?}");

    // The operator routes answer, without waiting for a Cypher permit: a
    // request through the cap would now wait 20 s for one (and then be
    // refused with `gate: http`); these answer well inside that, however
    // loaded the machine.
    std::env::set_var("NAMIDB_QUERY_ADMISSION_WAIT_MS", "20000");
    for (method, uri) in [
        ("GET", "/ns/v0/admin/queries"),
        ("POST", "/ns/v0/admin/queries/999999/cancel"),
        ("POST", "/ns/v0/admin/flush"),
    ] {
        let answer = send(app.clone(), method, uri, None).await;
        assert!(
            !answer.body.contains("\"gate\":\"http\""),
            "{method} {uri} refused by the Cypher cap: {answer:?}"
        );
        assert!(
            answer.elapsed < Duration::from_secs(10),
            "{method} {uri} waited behind the Cypher cap: {answer:?}"
        );
        if uri.ends_with("/queries") {
            assert_eq!(answer.status, StatusCode::OK, "{answer:?}");
        }
    }

    drop(held);
    for request in in_flight {
        let answer = request.await.unwrap();
        assert_eq!(answer.status, StatusCode::OK, "{answer:?}");
    }
}
