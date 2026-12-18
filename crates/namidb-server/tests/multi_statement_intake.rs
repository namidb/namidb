//! Regression (as its own process so no other
//! test's requests add to the histogram): in a statement list, the
//! `intake` phase of `namidb_statement_overhead_seconds` counted every
//! earlier statement of the request, because each statement's clock started
//! at the request's arrival.

use std::time::Duration;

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

/// The sum and count of one phase of `namidb_statement_overhead_seconds`.
async fn phase(app: &axum::Router, name: &str) -> (Duration, u64) {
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
    let value = |prefix: String| {
        text.lines()
            .find_map(|l| l.strip_prefix(prefix.as_str()))
            .and_then(|v| v.trim().parse::<f64>().ok())
            .unwrap_or_else(|| panic!("{prefix}"))
    };
    let sum = value(format!(
        "namidb_statement_overhead_seconds_sum{{phase=\"{name}\"}} "
    ));
    let count = value(format!(
        "namidb_statement_overhead_seconds_count{{phase=\"{name}\"}} "
    ));
    (Duration::from_secs_f64(sum), count as u64)
}

/// Compared within the one request (both phases measured by the same
/// clock at the same time), not against a separate timing of the slow
/// statement: a loaded host stretches both alike. With the defect the
/// second statement's intake holds the whole first statement, so the
/// intake of the request is at least the first statement's execution;
/// without it the intake is a small part of the execution.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn multi_statement_intake_is_not_the_previous_statements() {
    let (store, paths) = namidb_storage::parse_uri("memory://statement-intake").unwrap();
    let writer = namidb_storage::WriterSession::open(store, paths)
        .await
        .unwrap();
    let app = namidb_server::build_router(namidb_server::AppState::new(
        writer,
        None,
        "statement-intake".into(),
    ));
    let slow = "UNWIND range(1, 2000000) AS x RETURN count(x) AS c";
    // Warm the plan cache and the runtime once.
    let (status, body) = post(&app, serde_json::json!({ "query": slow })).await;
    assert_eq!(status, axum::http::StatusCode::OK, "{body}");
    // Both in one request: slow first, then a trivial read.
    let (intake_before, intakes_before) = phase(&app, "intake").await;
    let (exec_before, execs_before) = phase(&app, "exec").await;
    let (status, body) = post(
        &app,
        serde_json::json!({ "statements": [slow, "RETURN 1 AS x"] }),
    )
    .await;
    assert_eq!(status, axum::http::StatusCode::OK, "{body}");
    let (intake_after, intakes_after) = phase(&app, "intake").await;
    let (exec_after, execs_after) = phase(&app, "exec").await;
    assert_eq!(
        intakes_after - intakes_before,
        2,
        "one intake per statement"
    );
    assert_eq!(execs_after - execs_before, 2, "one execution per statement");
    let intake = intake_after.saturating_sub(intake_before);
    let exec = exec_after.saturating_sub(exec_before);
    eprintln!("intake {intake:?}, execution {exec:?} for the two-statement request");
    assert!(
        intake < exec / 2,
        "intake recorded {intake:?} for a two-statement request whose statements \
         executed for {exec:?}: the second statement's intake counted the first one"
    );
}
