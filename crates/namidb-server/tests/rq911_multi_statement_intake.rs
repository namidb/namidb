//! rQ911-3 regression (the review repro, as its own process so no other
//! test's requests add to the histogram): in a statement list, the
//! `intake` phase of `namidb_statement_overhead_seconds` counted every
//! earlier statement of the request, because each statement's clock started
//! at the request's arrival.

use std::time::{Duration, Instant};

use axum::body::{to_bytes, Body};
use tower::ServiceExt;

async fn post(app: &axum::Router, body: serde_json::Value) -> (axum::http::StatusCode, String) {
    let response = app
        .clone()
        .oneshot(
            axum::http::Request::builder()
                .method("POST")
                .uri("/v0/cypher")
                .header("content-type", "application/json")
                .body(Body::from(serde_json::to_vec(&body).unwrap()))
                .unwrap(),
        )
        .await
        .unwrap();
    let status = response.status();
    let bytes = to_bytes(response.into_body(), usize::MAX).await.unwrap();
    (status, String::from_utf8_lossy(&bytes).into_owned())
}

async fn intake_sum(app: &axum::Router) -> Duration {
    let response = app
        .clone()
        .oneshot(
            axum::http::Request::builder()
                .uri("/v0/metrics")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    let bytes = to_bytes(response.into_body(), usize::MAX).await.unwrap();
    let text = String::from_utf8_lossy(&bytes);
    let seconds = text
        .lines()
        .find_map(|l| l.strip_prefix("namidb_statement_overhead_seconds_sum{phase=\"intake\"} "))
        .and_then(|v| v.trim().parse::<f64>().ok())
        .expect("intake sum");
    Duration::from_secs_f64(seconds)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn multi_statement_intake_is_not_the_previous_statements() {
    let (store, paths) = namidb_storage::parse_uri("memory://rq911-intake").unwrap();
    let writer = namidb_storage::WriterSession::open(store, paths)
        .await
        .unwrap();
    let app = namidb_server::build_router(namidb_server::AppState::new(
        writer,
        None,
        "rq911-intake".into(),
    ));
    let slow = "UNWIND range(1, 2000000) AS x RETURN count(x) AS c";
    // The slow read alone, to know what it costs.
    let started = Instant::now();
    let (status, body) = post(&app, serde_json::json!({ "query": slow })).await;
    assert_eq!(status, axum::http::StatusCode::OK, "{body}");
    let slow_took = started.elapsed();
    assert!(slow_took >= Duration::from_millis(20), "{slow_took:?}");
    // Both in one request: slow first, then a trivial read.
    let before = intake_sum(&app).await;
    let (status, body) = post(
        &app,
        serde_json::json!({ "statements": [slow, "RETURN 1 AS x"] }),
    )
    .await;
    assert_eq!(status, axum::http::StatusCode::OK, "{body}");
    let intake = intake_sum(&app).await.saturating_sub(before);
    eprintln!("intake {intake:?} for a list whose first statement takes {slow_took:?}");
    assert!(
        intake < slow_took / 4,
        "intake recorded {intake:?} for a two-statement request whose first statement \
         takes {slow_took:?}: the second statement's intake counted the first one"
    );
}
