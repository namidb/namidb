//! 3.8: the `expected_wait` early refusal end to end
//! over HTTP. Once the read gate's drain rate is measured, a read whose
//! place in the queue divided by that rate is more than 1.2 x its admission
//! window is refused at once with 503 `overloaded`, `reason:
//! expected_wait`, instead of waiting out the window. Single-test binary:
//! the read gate and the admission settings are process-wide and read from
//! env once.

use std::time::{Duration, Instant};

use axum::body::{to_bytes, Body};
use axum::http::{Request, StatusCode};
use tower::ServiceExt;

const GATED: &str = "MATCH (q:Q) RETURN count(q) AS one";

#[derive(Debug)]
struct Answer {
    status: StatusCode,
    body: String,
    retry_after: Option<String>,
    /// The order in which the answer arrived among the reads sent together.
    arrived: usize,
}

async fn send(app: axum::Router, method: &str, uri: &str, query: Option<&str>) -> Answer {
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
    let retry_after = response
        .headers()
        .get("retry-after")
        .map(|v| v.to_str().unwrap().to_string());
    let bytes = to_bytes(response.into_body(), usize::MAX).await.unwrap();
    Answer {
        status,
        body: String::from_utf8_lossy(&bytes).into_owned(),
        retry_after,
        arrived: 0,
    }
}

fn metric(text: &str, line_prefix: &str) -> f64 {
    text.lines()
        .find_map(|line| line.strip_prefix(line_prefix))
        .and_then(|rest| rest.trim().parse::<f64>().ok())
        .unwrap_or(0.0)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
async fn a_read_whose_turn_comes_after_its_window_is_refused_at_once() {
    // Before anything touches the gate: one slot (explicit: no adaptive
    // growth, no long-read class), a 1 s admission window, no fixed queue
    // bound (the default).
    std::env::set_var("NAMIDB_MAX_CONCURRENT_QUERIES", "1");
    std::env::set_var("NAMIDB_QUERY_ADMISSION_WAIT_MS", "1000");
    std::env::remove_var("NAMIDB_READ_QUEUE_MAX");
    // The early refusal is opt-in (off by default, as in 3.7).
    std::env::set_var("NAMIDB_ADMISSION_EARLY_REFUSE", "1");

    let (store, paths) = namidb_storage::parse_uri("memory://w11-expected-wait").unwrap();
    let writer = namidb_storage::WriterSession::open(store, paths)
        .await
        .unwrap();
    let state = namidb_server::AppState::new(writer, None, "w11".into());
    let app = namidb_server::build_router(state);
    let plan = std::sync::Arc::new({
        let q = namidb_query::parse("MATCH (n:X) RETURN count(n) AS n").unwrap();
        namidb_query::plan(&q, &namidb_query::StatsCatalog::empty()).unwrap()
    });

    // Measure the drain rate: two holders take the one slot in turn for
    // 100 ms each, so every release happens with the other one waiting (a
    // saturated completion), about ten a second, until the meter has the
    // samples it needs. Not a fixed window: on a host that gives the test
    // little CPU, 2.5 s once held only 19 of the 20 (the bound below only
    // keeps a broken meter from hanging the test).
    let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let holders: Vec<_> = (0..2)
        .map(|_| {
            let plan = std::sync::Arc::clone(&plan);
            let stop = std::sync::Arc::clone(&stop);
            tokio::spawn(async move {
                while !stop.load(std::sync::atomic::Ordering::Acquire) {
                    let admitted = namidb_server::acquire_read_admission(&plan, None)
                        .await
                        .expect("a holder waits at most one hold");
                    tokio::time::sleep(Duration::from_millis(100)).await;
                    drop(admitted);
                }
            })
        })
        .collect();
    let measuring_since = Instant::now();
    loop {
        let text = send(app.clone(), "GET", "/v0/metrics", None).await.body;
        let measured = metric(&text, "namidb_read_drain_samples ") >= 20.0
            && text.contains("\nnamidb_read_drain_per_second ");
        if measured || measuring_since.elapsed() > Duration::from_secs(60) {
            break;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    stop.store(true, std::sync::atomic::Ordering::Release);
    for holder in holders {
        holder.await.unwrap();
    }
    let text = send(app.clone(), "GET", "/v0/metrics", None).await.body;
    let samples = metric(&text, "namidb_read_drain_samples ");
    let rate = metric(&text, "namidb_read_drain_per_second ");
    assert!(
        samples >= 20.0,
        "the meter needs 20 saturated completions: {samples}"
    );
    assert!((4.0..=25.0).contains(&rate), "rate {rate}");

    // The slot stays taken for longer than the window. At ~10 reads/s, a
    // read at place p expects p/10 s against 1.2 x ~1 s: the first dozen
    // queue, the rest are refused at once.
    let held = namidb_server::acquire_read_admission(&plan, None)
        .await
        .unwrap();
    let order = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let reads: Vec<_> = (0..24)
        .map(|_| {
            let app = app.clone();
            let order = std::sync::Arc::clone(&order);
            tokio::spawn(async move {
                let mut answer = send(app, "POST", "/v0/cypher", Some(GATED)).await;
                answer.arrived = order.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
                answer
            })
        })
        .collect();
    let mut answers = Vec::new();
    for read in reads {
        answers.push(read.await.unwrap());
    }
    drop(held);

    let early: Vec<&Answer> = answers
        .iter()
        .filter(|a| a.body.contains("\"reason\":\"expected_wait\""))
        .collect();
    assert!(
        !early.is_empty(),
        "no expected_wait refusal among {answers:#?}"
    );
    for refused in &early {
        assert_eq!(
            refused.status,
            StatusCode::SERVICE_UNAVAILABLE,
            "{refused:?}"
        );
        assert!(
            refused.body.contains("\"code\":\"overloaded\""),
            "{refused:?}"
        );
        assert!(refused.body.contains("\"retryable\":true"), "{refused:?}");
        let retry_after: u64 = refused
            .retry_after
            .as_deref()
            .expect("retryable refusals carry Retry-After")
            .parse()
            .unwrap();
        assert!(retry_after >= 1, "{retry_after}");
    }
    // The reads that queued were not refused early: they waited (and, with
    // the slot held past the window, ran out of it).
    let queued = answers.len() - early.len();
    assert!(
        (4..=20).contains(&queued),
        "about a dozen reads fit in the window: {queued} queued, {} refused early",
        early.len()
    );
    // An early refusal answers at once, not after the window: every one
    // arrived before any read that queued (those answer only when their
    // window ends, the slot being held throughout). Order, not elapsed
    // time: a loaded host delays both kinds alike.
    let last_early = early.iter().map(|a| a.arrived).max().unwrap();
    let first_queued = answers
        .iter()
        .filter(|a| !a.body.contains("\"reason\":\"expected_wait\""))
        .map(|a| a.arrived)
        .min()
        .unwrap();
    assert!(
        last_early < first_queued,
        "an early refusal answered after a read that waited out its window: {answers:#?}"
    );
    let text = send(app.clone(), "GET", "/v0/metrics", None).await.body;
    assert!(
        metric(
            &text,
            "namidb_read_admission_refusals_total{gate=\"read_slots\",reason=\"expected_wait\"} "
        ) >= early.len() as f64,
        "{text}"
    );
}
