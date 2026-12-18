//! 3.8: with default settings a read that queues for a scan permit waits
//! for it as in 3.7 (no bound of its own: the read's time limit and the
//! HTTP request ceiling bound it) and is answered once the permit frees,
//! even after its admission window has passed. 3.8.0 candidates refused it
//! with a 503 `overloaded` (`gate: "scan"`, `reason: "window"`) at the end of
//! the window; that refusal is now opt-in with
//! `NAMIDB_ADMISSION_EARLY_REFUSE=1` (`error_contract.rs`).
//!
//! Single-test binary: it sets process-global env knobs before the gates'
//! lazy initialization.

use std::time::{Duration, Instant};

use tokio::net::TcpStream;

const NS: &str = "scan-gate-default";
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
        http_request_timeout: None,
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
async fn a_queued_scan_waits_past_its_window_and_is_answered() {
    std::env::set_var("NAMIDB_MAX_CONCURRENT_SCANS", "1");
    std::env::set_var("NAMIDB_SCAN_GATE_MIN_ROWS", "0");
    std::env::remove_var("NAMIDB_ADMISSION_EARLY_REFUSE");
    let base = boot().await;

    let parts: Vec<String> = (0..500)
        .map(|i| format!("(:Person {{seq: {i}}})"))
        .collect();
    let created = cypher(
        &base,
        serde_json::json!({ "query": format!("CREATE {}", parts.join(", ")) }),
    )
    .await;
    assert_eq!(created.status, 200, "{}", created.body);

    // The holder takes the only scan permit and keeps it until its own
    // 2.4 s limit; the waiter arrives 300 ms later with the server's 3 s
    // limit, so its 1.5 s admission window ends about 0.6 s before the
    // permit frees, and it still has about 0.9 s to run after that.
    let holder = {
        let base = base.clone();
        tokio::spawn(async move {
            cypher(
                &base,
                serde_json::json!({ "query": HEAVY, "timeout_ms": 2400 }),
            )
            .await
        })
    };
    tokio::time::sleep(Duration::from_millis(300)).await;
    let waiter = cypher(
        &base,
        serde_json::json!({ "query": "MATCH (p:Person) WHERE p.seq >= 0 RETURN count(p) AS c" }),
    )
    .await;
    let holder = holder.await.unwrap();
    assert_eq!(holder.status, 504, "{}", holder.body);
    assert_eq!(
        waiter.status, 200,
        "refused after {:?}: {}",
        waiter.elapsed, waiter.body
    );
    assert_eq!(waiter.body["rows"][0]["c"], 500, "{}", waiter.body);
    // It was answered after the end of its window: it really waited.
    assert!(
        waiter.elapsed >= Duration::from_millis(1500),
        "{:?}",
        waiter.elapsed
    );
}
