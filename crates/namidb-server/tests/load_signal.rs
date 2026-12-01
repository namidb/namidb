//! Read admission feeds the process load signal (`namidb_storage::load`).
//! Single-test binary: the read gate is a process-wide OnceLock configured
//! from env, and the load counts are process totals, so this test must own
//! the process.

use std::time::Duration;

use axum::body::{to_bytes, Body};
use axum::http::{Request, StatusCode};
use namidb_storage::load;
use tower::ServiceExt;

async fn metrics(app: &axum::Router) -> String {
    let response = app
        .clone()
        .oneshot(
            Request::builder()
                .method("GET")
                .uri("/v0/metrics")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let bytes = to_bytes(response.into_body(), usize::MAX).await.unwrap();
    String::from_utf8(bytes.to_vec()).unwrap()
}

fn sample(text: &str, series: &str) -> Option<String> {
    text.lines()
        .find_map(|line| line.strip_prefix(series)?.strip_prefix(' '))
        .map(str::to_string)
}

async fn wait_until(mut done: impl FnMut() -> bool) {
    let deadline = std::time::Instant::now() + Duration::from_secs(5);
    while !done() {
        assert!(
            std::time::Instant::now() < deadline,
            "condition not reached"
        );
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn read_admission_counts_admitted_and_queued_reads() {
    // MUST run before anything touches the gate: one permit, 2 s window.
    std::env::set_var("NAMIDB_MAX_CONCURRENT_QUERIES", "1");
    std::env::set_var("NAMIDB_QUERY_ADMISSION_WAIT_MS", "2000");
    load::set_cpus_for_tests(Some(4));

    let (store, paths) = namidb_storage::parse_uri("memory://load-signal").unwrap();
    let writer = namidb_storage::WriterSession::open(store, paths)
        .await
        .unwrap();
    let state = namidb_server::AppState::new(writer, None, "load-signal".into());
    let app = namidb_server::build_router(state);

    let plan = {
        let q = namidb_query::parse("MATCH (n:X) RETURN count(n) AS n").unwrap();
        namidb_query::plan(&q, &namidb_query::StatsCatalog::empty()).unwrap()
    };

    assert_eq!(load::admitted_reads(), 0);
    assert_eq!(load::queued_reads(), 0);
    let text = metrics(&app).await;
    assert_eq!(sample(&text, "namidb_reads_admitted").as_deref(), Some("0"));
    assert_eq!(sample(&text, "namidb_reads_queued").as_deref(), Some("0"));
    assert_eq!(
        sample(&text, "namidb_load_pressure{level=\"idle\"}").as_deref(),
        Some("1")
    );
    assert_eq!(
        sample(&text, "namidb_load_pressure{level=\"saturated\"}").as_deref(),
        Some("0")
    );
    assert_eq!(
        sample(&text, "namidb_load_aware_enabled").as_deref(),
        Some("1")
    );
    assert!(text.contains("# TYPE namidb_cpu_busy_ratio gauge"));

    // An admitted read counts while it holds its admission.
    let held = namidb_server::acquire_read_admission(&plan, None)
        .await
        .expect("first admission must succeed");
    assert_eq!(load::admitted_reads(), 1);
    assert_eq!(
        load::pressure(),
        load::Pressure::Idle,
        "a lone read is idle"
    );
    let text = metrics(&app).await;
    assert_eq!(sample(&text, "namidb_reads_admitted").as_deref(), Some("1"));

    // A second read waits for the slot: queued, not admitted, and anyone
    // queued makes the level saturated.
    let waiting = tokio::spawn({
        let plan = plan.clone();
        async move {
            let admission = namidb_server::acquire_read_admission(&plan, None).await;
            assert!(
                admission.is_ok(),
                "the queued read is admitted in its window"
            );
            let admitted_while_running = load::admitted_reads();
            drop(admission);
            admitted_while_running
        }
    });
    wait_until(|| load::queued_reads() == 1).await;
    assert_eq!(load::admitted_reads(), 1);
    assert_eq!(load::pressure(), load::Pressure::Saturated);
    let text = metrics(&app).await;
    assert_eq!(sample(&text, "namidb_reads_queued").as_deref(), Some("1"));
    assert_eq!(
        sample(&text, "namidb_load_pressure{level=\"saturated\"}").as_deref(),
        Some("1")
    );

    // Freeing the slot moves it from queued to admitted, then both leave.
    drop(held);
    let admitted_while_running = waiting.await.unwrap();
    assert_eq!(admitted_while_running, 1);
    assert_eq!(load::queued_reads(), 0);
    assert_eq!(load::admitted_reads(), 0);

    // A read that gives up in the queue leaves no count behind.
    let held = namidb_server::acquire_read_admission(&plan, None)
        .await
        .unwrap();
    let abandoned = tokio::spawn({
        let plan = plan.clone();
        async move {
            let _ = namidb_server::acquire_read_admission(&plan, None).await;
        }
    });
    wait_until(|| load::queued_reads() == 1).await;
    abandoned.abort();
    assert!(abandoned.await.unwrap_err().is_cancelled());
    assert_eq!(load::queued_reads(), 0);
    drop(held);
    assert_eq!(load::admitted_reads(), 0);

    // A served HTTP read leaves the counts where they were.
    let body = serde_json::to_vec(&serde_json::json!({ "query": "RETURN 1 AS one" })).unwrap();
    let response = app
        .clone()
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
    assert_eq!(response.status(), StatusCode::OK);
    // The admission may be released just after the response is built.
    wait_until(|| load::admitted_reads() == 0).await;
    assert_eq!(load::queued_reads(), 0);
    load::set_cpus_for_tests(None);
}
