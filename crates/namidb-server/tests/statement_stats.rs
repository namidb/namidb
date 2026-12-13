//! 3.8 S10: a read statement sent with `"stats": true` answers with the
//! `namidb-statement-stats` header (its CPU and waits, in microseconds), a
//! request without it does not, and every read statement is observed in the
//! statement-cost metrics.

use std::time::Duration;

use tokio::net::TcpStream;

const NS: &str = "statement-stats";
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
        query_timeout: Duration::from_secs(30),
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

async fn post(base: &str, body: serde_json::Value) -> reqwest::Response {
    reqwest::Client::new()
        .post(format!("{base}/v0/cypher"))
        .bearer_auth(TOKEN)
        .json(&body)
        .send()
        .await
        .unwrap()
}

fn metric_value(text: &str, series: &str) -> f64 {
    text.lines()
        .find_map(|line| line.strip_prefix(series))
        .and_then(|rest| rest.trim().parse::<f64>().ok())
        .unwrap_or_else(|| panic!("missing {series}"))
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn stats_true_returns_the_statement_cost_header() {
    let base = boot().await;
    let response = post(
        &base,
        serde_json::json!({ "query": "UNWIND range(1, 200) AS i CREATE (:Item {i: i})" }),
    )
    .await;
    assert_eq!(response.status().as_u16(), 200);
    let metrics = |base: String| async move {
        reqwest::get(format!("{base}/v0/metrics"))
            .await
            .unwrap()
            .text()
            .await
            .unwrap()
    };
    let before = metric_value(
        &metrics(base.clone()).await,
        "namidb_read_statement_wait_seconds_count{kind=\"workspace\"}",
    );

    let read = "MATCH (n:Item) WHERE n.i % 7 = 0 RETURN count(n) AS c";
    let plain = post(&base, serde_json::json!({ "query": read })).await;
    assert_eq!(plain.status().as_u16(), 200);
    assert!(plain.headers().get("namidb-statement-stats").is_none());

    let with_stats = post(&base, serde_json::json!({ "query": read, "stats": true })).await;
    assert_eq!(with_stats.status().as_u16(), 200);
    let header = with_stats
        .headers()
        .get("namidb-statement-stats")
        .expect("stats header")
        .to_str()
        .unwrap()
        .to_string();
    let body: serde_json::Value = with_stats.json().await.unwrap();
    assert_eq!(body["rows"][0]["c"].as_i64(), Some(28), "{body}");
    for field in [
        "workspace_wait_us=",
        "store_wait_us=",
        "object_gate_wait_us=",
    ] {
        assert!(header.contains(field), "{field} missing in {header}");
    }
    // A read runs isolated (its CPU is measured) unless it is a trivial
    // inline read; either way the fields parse as numbers.
    for part in header.split("; ") {
        let (_, value) = part.split_once('=').expect(&header);
        value.parse::<u64>().expect(&header);
    }

    let text = metrics(base.clone()).await;
    let after = metric_value(
        &text,
        "namidb_read_statement_wait_seconds_count{kind=\"workspace\"}",
    );
    assert!(after >= before + 2.0, "{before} -> {after}");
    assert!(text.contains("namidb_read_statement_cpu_seconds_count "));
    assert!(text.contains("namidb_range_object_gate_wait_seconds_count{gate=\"small\"} "));
}
