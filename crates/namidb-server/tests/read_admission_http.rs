//! 3.8: read admission end to end over HTTP. Single-test binary: the
//! read gate and the admission settings are process-wide and configured
//! from env, so this test owns the process.

use std::time::{Duration, Instant};

use axum::body::{to_bytes, Body};
use axum::http::{Request, StatusCode};
use tower::ServiceExt;

const GATED: &str = "MATCH (q:Q) RETURN count(q) AS one";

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
    let retry_after = response
        .headers()
        .get("retry-after")
        .map(|v| v.to_str().unwrap().to_string());
    let bytes = to_bytes(response.into_body(), usize::MAX).await.unwrap();
    Answer {
        status,
        body: String::from_utf8_lossy(&bytes).into_owned(),
        retry_after,
        elapsed: started.elapsed(),
    }
}

#[derive(Debug)]
struct Answer {
    status: StatusCode,
    body: String,
    retry_after: Option<String>,
    elapsed: Duration,
}

async fn cypher(app: axum::Router, query: &'static str) -> Answer {
    send(app, "POST", "/v0/cypher", Some(query)).await
}

fn metric(text: &str, line_prefix: &str) -> u64 {
    text.lines()
        .find_map(|line| line.strip_prefix(line_prefix))
        .and_then(|rest| rest.trim().parse::<f64>().ok())
        .map(|v| v as u64)
        .unwrap_or_else(|| panic!("no metric {line_prefix} in\n{text}"))
}

async fn wait_for(what: &str, mut cond: impl FnMut() -> bool) {
    let started = Instant::now();
    while !cond() {
        assert!(started.elapsed() < Duration::from_secs(5), "{what}");
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn admission_refuses_early_sheds_http_and_counts_abandoned_reads() {
    // MUST run before anything touches the gate: one slot (explicit, so no
    // adaptive growth and no long-read class), a 20 s window (far from what
    // "at once" takes on a loaded machine) and a queue of at most two reads.
    std::env::set_var("NAMIDB_MAX_CONCURRENT_QUERIES", "1");
    std::env::set_var("NAMIDB_QUERY_ADMISSION_WAIT_MS", "20000");
    std::env::set_var("NAMIDB_READ_QUEUE_MAX", "2");

    let (store, paths) = namidb_storage::parse_uri("memory://w7-admission").unwrap();
    let writer = namidb_storage::WriterSession::open(store, paths)
        .await
        .unwrap();
    let state = namidb_server::AppState::new(writer, None, "w7".into());
    let app = namidb_server::build_router(state.clone());

    let plan = {
        let q = namidb_query::parse("MATCH (n:X) RETURN count(n) AS n").unwrap();
        namidb_query::plan(&q, &namidb_query::StatsCatalog::empty()).unwrap()
    };
    let held = namidb_server::acquire_read_admission(&plan, None)
        .await
        .expect("the one slot");

    // Two reads queue behind the held slot.
    let queued: Vec<_> = (0..2)
        .map(|_| tokio::spawn(cypher(app.clone(), GATED)))
        .collect();
    let metrics_text = || async { send(app.clone(), "GET", "/v0/metrics", None).await.body };
    let started = Instant::now();
    loop {
        let text = metrics_text().await;
        if metric(&text, "namidb_read_queue_depth{gate=\"read_slots\"} ") == 2 {
            break;
        }
        assert!(started.elapsed() < Duration::from_secs(5), "never queued");
        tokio::time::sleep(Duration::from_millis(5)).await;
    }

    // The third is refused at once, not after the 20 s window.
    let refused = cypher(app.clone(), GATED).await;
    assert_eq!(
        refused.status,
        StatusCode::SERVICE_UNAVAILABLE,
        "{refused:?}"
    );
    assert!(
        refused.elapsed < Duration::from_secs(10),
        "an early refusal answers at once, not after the 20 s window: {:?}",
        refused.elapsed
    );
    assert!(
        refused.body.contains("\"code\":\"overloaded\""),
        "{refused:?}"
    );
    assert!(
        refused.body.contains("\"reason\":\"queue_full\""),
        "{refused:?}"
    );
    assert!(
        refused.body.contains("\"gate\":\"read_slots\""),
        "{refused:?}"
    );
    assert!(
        refused.body.contains("NAMIDB_READ_QUEUE_MAX"),
        "{refused:?}"
    );
    let retry_after: u64 = refused
        .retry_after
        .as_deref()
        .expect("retryable refusals carry Retry-After")
        .parse()
        .unwrap();
    assert!((1..=36).contains(&retry_after), "{retry_after}");

    // Releasing the slot serves both queued reads.
    drop(held);
    for request in queued {
        let answer = request.await.unwrap();
        assert_eq!(answer.status, StatusCode::OK, "{answer:?}");
    }

    // A client that leaves while queued is counted as abandoned.
    let text = metrics_text().await;
    let abandoned_before = metric(&text, "namidb_reads_abandoned_total{stage=\"queued\"} ");
    let held = namidb_server::acquire_read_admission(&plan, None)
        .await
        .unwrap();
    let leaver = tokio::spawn(cypher(app.clone(), GATED));
    let started = Instant::now();
    loop {
        let text = metrics_text().await;
        if metric(&text, "namidb_read_queue_depth{gate=\"read_slots\"} ") == 1 {
            break;
        }
        assert!(started.elapsed() < Duration::from_secs(5), "never queued");
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    leaver.abort();
    assert!(leaver.await.unwrap_err().is_cancelled());
    let text = metrics_text().await;
    assert_eq!(
        metric(&text, "namidb_reads_abandoned_total{stage=\"queued\"} "),
        abandoned_before + 1
    );
    assert_eq!(
        metric(&text, "namidb_read_queue_depth{gate=\"read_slots\"} "),
        0
    );
    assert!(
        metric(
            &text,
            "namidb_read_admission_refusals_total{gate=\"read_slots\",reason=\"queue_full\"} "
        ) >= 1
    );
    assert!(
        text.contains("namidb_read_slots{kind=\"base\"} 1"),
        "{text}"
    );
    assert!(text.contains("namidb_read_slots{kind=\"max\"} 1"), "{text}");
    assert!(text.contains("namidb_read_admission_wait_seconds_count"));

    // A request over the full HTTP cap waits for a permit at most the
    // admission window (1 s here) and is then refused (refusing at
    // once turned away bursts 3.7 served); the probes, the metrics and the
    // operator routes still answer. A router built with a cap of
    // two: two queued reads hold both request permits.
    std::env::set_var("NAMIDB_HTTP_MAX_CONCURRENCY", "2");
    // The HTTP shed is opt-in (by default requests wait, as in 3.7).
    std::env::set_var("NAMIDB_HTTP_SHED", "1");
    // The two reads that fill the cap get a 6 s admission window, so they
    // are still queued (and then served) after the 1 s the refused request
    // waits for a permit.
    std::env::set_var("NAMIDB_QUERY_ADMISSION_WAIT_MS", "6000");
    let capped = namidb_server::build_router(state);
    let in_flight: Vec<_> = (0..2)
        .map(|_| tokio::spawn(cypher(capped.clone(), GATED)))
        .collect();
    let started = Instant::now();
    loop {
        let text = send(capped.clone(), "GET", "/v0/metrics", None).await.body;
        if metric(&text, "namidb_read_queue_depth{gate=\"read_slots\"} ") == 2 {
            break;
        }
        assert!(started.elapsed() < Duration::from_secs(5), "never queued");
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    std::env::set_var("NAMIDB_QUERY_ADMISSION_WAIT_MS", "1000");
    let shed = cypher(capped.clone(), GATED).await;
    assert_eq!(shed.status, StatusCode::SERVICE_UNAVAILABLE, "{shed:?}");
    // Its own 1 s window, not the 6 s one of the reads holding the cap.
    assert!(
        shed.elapsed >= Duration::from_millis(950) && shed.elapsed < Duration::from_secs(5),
        "refused after waiting the 1 s window for a permit: {shed:?}"
    );
    assert!(shed.body.contains("\"gate\":\"http\""), "{shed:?}");
    assert!(shed.body.contains("\"reason\":\"queue_full\""), "{shed:?}");
    assert!(shed.retry_after.is_some(), "{shed:?}");
    for probe in ["/v0/health", "/v0/livez", "/v0/version", "/v0/metrics"] {
        let answer = send(capped.clone(), "GET", probe, None).await;
        assert!(
            answer.status.is_success(),
            "{probe} must answer while the cap is full: {answer:?}"
        );
    }
    // The operator escape hatches are outside the Cypher cap. A
    // request through the cap would now wait 20 s for a permit (and then be
    // refused with `gate: http`); these answer well inside that, however
    // loaded the machine.
    std::env::set_var("NAMIDB_QUERY_ADMISSION_WAIT_MS", "20000");
    let listed = send(capped.clone(), "GET", "/v0/admin/queries", None).await;
    assert_eq!(listed.status, StatusCode::OK, "{listed:?}");
    assert!(listed.elapsed < Duration::from_secs(10), "{listed:?}");
    let cancel = send(
        capped.clone(),
        "POST",
        "/v0/admin/queries/999999/cancel",
        None,
    )
    .await;
    assert!(
        !cancel.body.contains("\"gate\":\"http\"") && cancel.elapsed < Duration::from_secs(10),
        "cancel must not wait for or be refused by the Cypher cap: {cancel:?}"
    );
    let flush = send(capped.clone(), "POST", "/v0/admin/flush", None).await;
    assert!(
        !flush.body.contains("\"gate\":\"http\""),
        "flush must not be refused by the Cypher cap: {flush:?}"
    );
    let text = send(capped.clone(), "GET", "/v0/metrics", None).await.body;
    assert!(
        metric(
            &text,
            "namidb_read_admission_refusals_total{gate=\"http\",reason=\"queue_full\"} "
        ) >= 1
    );
    drop(held);
    for request in in_flight {
        let answer = request.await.unwrap();
        assert_eq!(answer.status, StatusCode::OK, "{answer:?}");
    }
    wait_for("the slot comes back", || {
        namidb_storage::load::admitted_reads() == 0
    })
    .await;
}
