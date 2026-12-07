//! 3.7: bounded point reads take the point-read lane when every read slot
//! is taken, instead of queueing behind long reads; the lane is bounded,
//! and every other read still queues. Single-test binary (the gates are
//! process-wide OnceLocks configured from env).

use std::time::{Duration, Instant};

use axum::body::{to_bytes, Body};
use axum::http::{Request, StatusCode};
use tower::ServiceExt;

/// Not a point read: a label scan with an aggregate.
const SCAN: &str = "MATCH (q:Q) RETURN count(q) AS one";
/// A point read: a lookup by id and one hop.
const POINT: &str = "MATCH (n) WHERE id(n) = 'missing' MATCH (n)-[:R]->(m) RETURN m.v AS v";

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn point_reads_take_the_lane_while_the_read_slots_are_full() {
    std::env::set_var("NAMIDB_MAX_CONCURRENT_QUERIES", "1");
    std::env::set_var("NAMIDB_POINT_READ_SLOTS", "1");
    std::env::set_var("NAMIDB_QUERY_ADMISSION_WAIT_MS", "150");

    let (store, paths) = namidb_storage::parse_uri("memory://lane").unwrap();
    let writer = namidb_storage::WriterSession::open(store, paths)
        .await
        .unwrap();
    let state = namidb_server::AppState::new(writer, None, "lane".into());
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

    // Both reads answer the same rows whichever slot they run on.
    let (status, alone) = post(app.clone(), POINT).await;
    assert_eq!(status, StatusCode::OK, "{alone}");

    // The only read slot is taken.
    let slot = namidb_server::acquire_read_admission(&plan(SCAN), None)
        .await
        .expect("the read slot is free");

    // A scan waits for the whole window and is refused, as before.
    let (status, body) = post(app.clone(), SCAN).await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE, "{body}");

    // A point read is admitted on the lane at once, with the same answer.
    let laned = namidb_server::statement::point_reads_on_lane();
    let started = Instant::now();
    let (status, body) = post(app.clone(), POINT).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body, alone);
    assert!(
        started.elapsed() < Duration::from_millis(150),
        "the point read waited for the read slot: {:?}",
        started.elapsed()
    );
    assert_eq!(namidb_server::statement::point_reads_on_lane(), laned + 1);

    // The lane is bounded: with its one slot taken too, a point read waits
    // like any read and is refused at the end of the window.
    let lane = namidb_server::acquire_read_admission(&plan(POINT), None)
        .await
        .expect("the lane slot is free");
    assert_eq!(namidb_server::statement::point_reads_on_lane(), laned + 2);
    let (status, body) = post(app.clone(), POINT).await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE, "{body}");

    // A point read waiting for either takes whichever frees first.
    let waiting = tokio::spawn(post(app.clone(), POINT));
    tokio::time::sleep(Duration::from_millis(30)).await;
    drop(lane);
    let (status, body) = waiting.await.unwrap();
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body, alone);

    // With the read slot free again, a point read uses it, not the lane.
    drop(slot);
    let laned = namidb_server::statement::point_reads_on_lane();
    let (status, body) = post(app.clone(), POINT).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(namidb_server::statement::point_reads_on_lane(), laned);
}
