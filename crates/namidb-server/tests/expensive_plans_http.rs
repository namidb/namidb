//! 3.8: a statement that is expensive to plan but short (under 8 KiB of
//! text) is planned off the request workers, so the liveness probe keeps
//! answering while it plans.

use std::time::{Duration, Instant};

use axum::body::{to_bytes, Body};
use axum::http::{Request, StatusCode};
use tower::ServiceExt;

async fn send(app: axum::Router, method: &str, uri: &str, query: Option<String>) -> StatusCode {
    let body = match query {
        Some(query) => serde_json::to_vec(&serde_json::json!({ "query": query })).unwrap(),
        None => Vec::new(),
    };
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
    let _ = to_bytes(response.into_body(), usize::MAX).await.unwrap();
    status
}

/// One request worker, as on a 1-CPU engine, with the server's statement
/// stack (a test build's frames are larger than a release server's, so
/// four times as much).
#[test]
fn short_statements_that_are_expensive_to_plan_leave_the_probes_answering() {
    tokio::runtime::Builder::new_multi_thread()
        .worker_threads(1)
        .thread_stack_size(4 * namidb_query::STATEMENT_THREAD_STACK_BYTES)
        .enable_all()
        .build()
        .unwrap()
        .block_on(expensive_plans_leave_livez_answering());
}

async fn expensive_plans_leave_livez_answering() {
    let (store, paths) = namidb_storage::parse_uri("memory://expensive-plans").unwrap();
    let writer = namidb_storage::WriterSession::open(store, paths)
        .await
        .unwrap();
    let state = namidb_server::AppState::new(writer, None, "plans".into());
    let app = namidb_server::build_router(state);

    // Four distinct 1,600-step patterns: just under 8 KiB of text each (so
    // the text size alone does not move them), about 1.3 million
    // relationship pairs to keep distinct each.
    let statements: Vec<String> = (0..4)
        .map(|i| {
            format!(
                "MATCH (a:Deep{i}){} RETURN count(*) AS c",
                "-->()".repeat(1_600)
            )
        })
        .collect();
    assert!(statements.iter().all(|s| s.len() < 8 * 1024));
    let started = Instant::now();
    let running: Vec<_> = statements
        .into_iter()
        .map(|q| tokio::spawn(send(app.clone(), "POST", "/v0/cypher", Some(q))))
        .collect();
    // The probes run on the runtime's one worker, as the requests do.
    let mut worst = Duration::ZERO;
    let mut probes = 0;
    while running.iter().any(|r| !r.is_finished()) {
        let probe_started = Instant::now();
        let status = tokio::spawn(send(app.clone(), "GET", "/v0/livez", None))
            .await
            .unwrap();
        assert_eq!(status, StatusCode::OK);
        worst = worst.max(probe_started.elapsed());
        probes += 1;
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    let planned_for = started.elapsed();
    for r in running {
        assert_eq!(r.await.unwrap(), StatusCode::OK);
    }
    // Since planning is linear in the steps these plans take a fraction of
    // what they did (four of them in about 0.1 s on a loaded development
    // machine, where two 900-step ones took seconds before), so the run is
    // no longer required to outlast the probe bound; that the cost moves
    // them off the workers is checked in `plan_cost`'s tests.
    assert!(probes >= 1, "{probes} probes in {planned_for:?}");
    assert!(
        worst < Duration::from_millis(250),
        "/v0/livez took {worst:?} while four statements planned for {planned_for:?}"
    );
}
