//! 3.7: anchored reads that recently ran short take the short-read lane
//! when every read slot is taken, instead of queueing behind long reads; a
//! statement must earn it, loses it on a slow run, and the lane is bounded.
//! Single-test binary (the gates are process-wide OnceLocks configured from
//! env).

use std::time::{Duration, Instant};

use axum::body::{to_bytes, Body};
use axum::http::{Request, StatusCode};
use tower::ServiceExt;

/// Not anchored: a label scan with an aggregate.
const SCAN: &str = "MATCH (q:Q) RETURN count(q) AS one";
/// Anchored but not a point read: a variable-length walk from a lookup.
const WALK: &str = "MATCH (n) WHERE id(n) = 'missing' MATCH (n)-[:R*0..]->(m) RETURN m.v AS v";
/// The same shape under another text: it has no history yet.
const NEW_WALK: &str = "MATCH (n) WHERE id(n) = 'missing' MATCH (n)-[:S*0..]->(m) RETURN m.v AS v";

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn short_reads_take_the_lane_once_they_have_run_short() {
    std::env::set_var("NAMIDB_MAX_CONCURRENT_QUERIES", "1");
    std::env::set_var("NAMIDB_SHORT_READ_SLOTS", "1");
    std::env::set_var("NAMIDB_QUERY_ADMISSION_WAIT_MS", "150");

    let (store, paths) = namidb_storage::parse_uri("memory://short-lane").unwrap();
    let writer = namidb_storage::WriterSession::open(store, paths)
        .await
        .unwrap();
    let state = namidb_server::AppState::new(writer, None, "short-lane".into());
    let app = namidb_server::build_router(state);
    let post = |app: axum::Router, query: &'static str| async move {
        let body = serde_json::to_vec(&serde_json::json!({ "query": query })).unwrap();
        let response = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v0/cypher")
                    .header("content-type", "application/json")
                    .header("content-length", body.len().to_string())
                    .body(Body::from(body))
                    .unwrap(),
            )
            .await
            .unwrap();
        let status = response.status();
        let bytes = to_bytes(response.into_body(), usize::MAX).await.unwrap();
        (status, String::from_utf8_lossy(&bytes).into_owned())
    };
    let plan = |query: &str| {
        let q = namidb_query::parse(query).unwrap();
        namidb_query::plan(&q, &namidb_query::StatsCatalog::empty()).unwrap()
    };

    // The walk runs short three times on a free read slot.
    let (status, alone) = post(app.clone(), WALK).await;
    assert_eq!(status, StatusCode::OK, "{alone}");
    for _ in 0..2 {
        let (status, body) = post(app.clone(), WALK).await;
        assert_eq!(status, StatusCode::OK, "{body}");
        assert_eq!(body, alone);
    }

    // The only read slot is taken.
    let slot = namidb_server::acquire_read_admission(&plan(SCAN), None)
        .await
        .expect("the read slot is free");

    // A scan waits for the whole window and is refused, as before; so is an
    // anchored read with no history.
    let (status, body) = post(app.clone(), SCAN).await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE, "{body}");
    let (status, body) = post(app.clone(), NEW_WALK).await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE, "{body}");

    // The walk that earned the lane is admitted at once, same answer.
    let laned = namidb_server::short_reads::short_reads_on_lane();
    let started = Instant::now();
    let (status, body) = post(app.clone(), WALK).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body, alone);
    assert!(
        started.elapsed() < Duration::from_millis(150),
        "the short read waited for the read slot: {:?}",
        started.elapsed()
    );
    assert_eq!(namidb_server::short_reads::short_reads_on_lane(), laned + 1);

    // The lane is bounded: with its one slot taken, the walk waits like any
    // read and is refused at the end of the window.
    let key = namidb_server::short_reads::statement_key(WALK);
    let lane = namidb_server::acquire_read_admission_for_statement(
        &plan(WALK),
        Some(key),
        None,
        None,
        tokio::time::Instant::now() + Duration::from_secs(5),
        None,
    )
    .await
    .expect("the lane slot is free");
    assert_eq!(namidb_server::short_reads::short_reads_on_lane(), laned + 2);
    let (status, body) = post(app.clone(), WALK).await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE, "{body}");

    // A lane run of the walk going past the budget (50 ms by default)
    // blocks further lane admissions of it before it even ends.
    tokio::time::sleep(Duration::from_millis(80)).await;
    drop(slot);
    let slot = namidb_server::acquire_read_admission(&plan(SCAN), None)
        .await
        .expect("the read slot is free again");
    let blocked = tokio::spawn(post(app.clone(), WALK));
    tokio::time::sleep(Duration::from_millis(20)).await;
    // The slow lane run ends: one run over the budget resets the streak, so
    // the walk must earn the lane again and still waits for the read slot.
    drop(lane);
    let (status, body) = blocked.await.unwrap();
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE, "{body}");

    // With the read slot free again, reads use it, not the lane.
    drop(slot);
    let laned = namidb_server::short_reads::short_reads_on_lane();
    let (status, body) = post(app.clone(), WALK).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body, alone);
    assert_eq!(namidb_server::short_reads::short_reads_on_lane(), laned);
}
