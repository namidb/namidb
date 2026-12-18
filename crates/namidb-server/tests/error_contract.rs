//! 3.8: the refusal contract end to end over HTTP.
//!
//! * With load shedding on (`NAMIDB_ADMISSION_EARLY_REFUSE=1`), a scan
//!   that waits for the scan gate's only permit is refused with a
//!   retryable 503 `overloaded` (`details.gate: "scan"`) when the admission
//!   window passes, with `Retry-After` and `retry_after_ms`, instead of
//!   waiting until its deadline is gone and then answering a 504 (3.7, and
//!   the default: the scan permit's wait has no bound of its own;
//!   `scan_gate_default_wait.rs`).
//! * The statement holding the permit runs out of time executing: 504
//!   `timeout`, not retryable, no `Retry-After`, with `queued_ms`,
//!   `executed_ms` and `timeout_ms`.
//! * A search that needs more than the whole search workspace is a 413
//!   `search_workspace_capacity`, not retryable (3.7: a retryable 503).
//! * A request cut by the HTTP request ceiling gets a JSON 408
//!   `request_timeout` body (3.7: an empty body).
//!
//! Single-test binary: it sets process-global env knobs before the gates'
//! lazy initialization.

use std::time::{Duration, Instant};

use tokio::net::TcpStream;

const NS: &str = "w6-contract";
const TOKEN: &str = "test-token";

async fn boot() -> String {
    let http_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let http_addr = http_listener.local_addr().unwrap();
    drop(http_listener);
    let config = namidb_server::Config {
        store_uri: format!("memory://{NS}"),
        listen: http_addr,
        auth_token: Some(TOKEN.into()),
        auth_tokens_file: None,
        auth_tokens_reload_interval: std::time::Duration::ZERO,
        no_auth: false,
        backup_target_uri: None,
        group_commit_window: Duration::ZERO,
        #[cfg(feature = "jwt")]
        jwt: None,
        #[cfg(feature = "pdp")]
        pdp_url: None,
        flush_interval: Duration::ZERO,
        compaction_interval: Duration::ZERO,
        sweep_min_age: Duration::ZERO,
        sweep_superseded_min_age: Duration::ZERO,
        sweep_delete: false,
        restore_point_retention: Duration::ZERO,
        bolt_listen: None,
        bolt_max_message_bytes: 64 << 20,
        bolt_tx_timeout: Duration::ZERO,
        // A 3 s limit: a 1.5 s admission window.
        query_timeout: Duration::from_secs(3),
        write_timeout: Duration::from_secs(30),
        query_row_cap: 0,
        compaction_l0_trigger: 0,
        write_stall_l0: 0,
        write_stall_delay: Duration::ZERO,
        memtable_flush_bytes: 0,
        memtable_stall_bytes: 0,
        writer_lock_timeout: Duration::from_secs(5),
        tls_cert: None,
        tls_key: None,
        slow_query_threshold: Duration::ZERO,
        multi_tenant: false,
        default_namespace: NS.to_string(),
        max_namespaces: 100,
        namespace_idle_timeout: Duration::from_secs(3600),
        fence_policy: Default::default(),
        http_max_body_bytes: namidb_server::DEFAULT_HTTP_CYPHER_BODY_LIMIT_BYTES,
        // Short, so a request that raised its own limit is cut with a 408.
        http_request_timeout: Some(Duration::from_secs(5)),
    };
    tokio::spawn(async move {
        if let Err(e) = namidb_server::run(config).await {
            eprintln!("server exited: {e}");
        }
    });
    for _ in 0..100 {
        if TcpStream::connect(http_addr).await.is_ok() {
            break;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    format!("http://{http_addr}")
}

struct Answer {
    status: u16,
    retry_after: Option<String>,
    body: serde_json::Value,
    elapsed: Duration,
}

async fn cypher(base: &str, body: serde_json::Value) -> Answer {
    let started = Instant::now();
    let response = reqwest::Client::new()
        .post(format!("{base}/v0/cypher"))
        .bearer_auth(TOKEN)
        .json(&body)
        .send()
        .await
        .unwrap();
    let status = response.status().as_u16();
    let retry_after = response
        .headers()
        .get("retry-after")
        .map(|v| v.to_str().unwrap().to_string());
    let text = response.text().await.unwrap();
    Answer {
        status,
        retry_after,
        body: serde_json::from_str(&text).unwrap_or(serde_json::Value::String(text)),
        elapsed: started.elapsed(),
    }
}

/// CPU-bound for far longer than any limit here, without materialising
/// rows, in small steps: it notices its time limit promptly, so the
/// holder's 504 comes at its limit (the order check below relies on it).
const HEAVY: &str = "MATCH (p:Person) UNWIND range(1, 4000000) AS j \
     RETURN sum(j % (p.seq + 7)) AS c";

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn refusals_follow_the_contract_over_http() {
    std::env::set_var("NAMIDB_MAX_CONCURRENT_SCANS", "1");
    std::env::set_var("NAMIDB_SCAN_GATE_MIN_ROWS", "0");
    std::env::set_var("NAMIDB_ADMISSION_EARLY_REFUSE", "1");
    std::env::set_var("NAMIDB_SEARCH_WORKSPACE_MAX_BYTES", "16384");
    std::env::set_var("NAMIDB_QUERY_TIMEOUT_MAX", "60s");
    let base = boot().await;

    let parts: Vec<String> = (0..500)
        .map(|i| format!("(:Person {{seq: {i}, bio: 'alpha beta gamma {i}'}})"))
        .collect();
    let created = cypher(
        &base,
        serde_json::json!({ "query": format!("CREATE {}", parts.join(", ")) }),
    )
    .await;
    assert_eq!(created.status, 200, "{}", created.body);

    // ── the scan gate ──────────────────────────────────────────────────
    let holder = {
        let base = base.clone();
        tokio::spawn(async move { cypher(&base, serde_json::json!({ "query": HEAVY })).await })
    };
    tokio::time::sleep(Duration::from_millis(300)).await;
    let waiter = cypher(&base, serde_json::json!({ "query": HEAVY })).await;
    assert_eq!(waiter.status, 503, "{}", waiter.body);
    assert_eq!(waiter.body["code"], "overloaded");
    assert_eq!(waiter.body["retryable"], true);
    assert_eq!(waiter.body["details"]["gate"], "scan");
    assert_eq!(waiter.body["details"]["reason"], "window");
    let retry_ms = waiter.body["retry_after_ms"].as_u64().unwrap();
    assert!((1000..=36_000).contains(&retry_ms), "{}", waiter.body);
    let header: u64 = waiter.retry_after.as_deref().unwrap().parse().unwrap();
    assert_eq!(header, retry_ms.div_ceil(1000), "{}", waiter.body);
    // Refused at the end of the 1.5 s window, not after the 3 s limit: the
    // holder, which started 300 ms earlier, runs until its own 3 s limit,
    // so it is still running when the waiter's window ends (1.2 s before).
    // Order, not elapsed time: a loaded host delays both alike.
    assert!(
        !holder.is_finished(),
        "the waiter was answered only after the holder's 3 s limit ({:?}): {}",
        waiter.elapsed,
        waiter.body
    );

    let holder = holder.await.unwrap();
    assert_eq!(holder.status, 504, "{}", holder.body);
    assert_eq!(holder.body["code"], "timeout");
    assert_eq!(holder.body["retryable"], false);
    assert!(holder.retry_after.is_none());
    assert!(holder.body.get("retry_after_ms").is_none());
    assert_eq!(holder.body["details"]["timeout_ms"], 3000);
    // Admitted at once and cut while executing: it spent its limit running,
    // not queueing.
    let queued_ms = holder.body["details"]["queued_ms"].as_u64().unwrap();
    let executed_ms = holder.body["details"]["executed_ms"].as_u64().unwrap();
    assert!(queued_ms < executed_ms, "{}", holder.body);
    assert!(queued_ms + executed_ms >= 2900, "{}", holder.body);

    // ── a search larger than the whole workspace ───────────────────────
    let search = cypher(
        &base,
        serde_json::json!({
            "query": "CALL search.bm25({label:'Person', query:'alpha beta', text_property:'bio', k:5}) \
                      YIELD node, score RETURN count(node) AS c"
        }),
    )
    .await;
    assert_eq!(search.status, 413, "{}", search.body);
    assert_eq!(search.body["code"], "search_workspace_capacity");
    assert_eq!(search.body["retryable"], false);
    assert!(search.retry_after.is_none());
    assert_eq!(
        search.body["neo4j_code"],
        "Neo.ClientError.Statement.ResourceLimitExceeded"
    );
    assert_eq!(
        search.body["details"]["setting"],
        "NAMIDB_SEARCH_WORKSPACE_MAX_BYTES"
    );

    // ── the HTTP request ceiling ───────────────────────────────────────
    // A storage-free statement (no scan permit) that raised its own limit
    // past the 5 s request ceiling.
    let cut = cypher(
        &base,
        serde_json::json!({
            "query": "UNWIND range(1, 1000) AS x RETURN sum(size(reduce(s = '', i IN range(1, 100000) | s + 'x'))) AS c",
            "timeout_ms": 30000
        }),
    )
    .await;
    assert_eq!(cut.status, 408, "{}", cut.body);
    assert_eq!(cut.body["code"], "request_timeout");
    assert_eq!(cut.body["retryable"], false);
    assert!(cut.retry_after.is_none());
}
