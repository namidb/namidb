//! Regression. Before the fix, the 3.8 read admission turned the HTTP
//! in-flight cap (NAMIDB_HTTP_MAX_CONCURRENCY, default 1024) from a waiting cap (3.7: tower GlobalConcurrencyLimitLayer, excess
//! requests queue) into an immediate 503: requests over the cap that 3.7
//! served were refused, and so were the operator routes
//! (/v0/admin/queries, cancel, flush) that sat inside the cap. Now a request
//! over the cap waits up to the admission window for a permit, and the
//! operator routes have their own cap. A small cap stands in for 1024.

use std::time::{Duration, Instant};

use tokio::net::TcpStream;

const TOKEN: &str = "test-token";

async fn boot(ns: &str) -> String {
    let http_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let http_addr = http_listener.local_addr().unwrap();
    drop(http_listener);
    let config = namidb_server::Config {
        store_uri: format!("memory://{ns}"),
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
        write_timeout: Duration::from_secs(5),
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
        default_namespace: ns.to_string(),
        max_namespaces: 100,
        namespace_idle_timeout: Duration::from_secs(3600),
        fence_policy: Default::default(),
        http_max_body_bytes: namidb_server::DEFAULT_HTTP_CYPHER_BODY_LIMIT_BYTES,
        http_request_timeout: Some(Duration::from_secs(60)),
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

/// Storage-free (trivial admission, no read slot), ~0.3 s of CPU.
const SLOW: &str = "UNWIND range(1, 120) AS x \
     RETURN sum(size(reduce(s = '', i IN range(1, 20000) | s + 'x'))) AS c";

async fn burst(base: &str, n: usize) -> (usize, usize, usize, u16) {
    let client = reqwest::Client::new();
    let mut tasks = Vec::new();
    for _ in 0..n {
        let client = client.clone();
        let base = base.to_string();
        tasks.push(tokio::spawn(async move {
            client
                .post(format!("{base}/v0/cypher"))
                .bearer_auth(TOKEN)
                .json(&serde_json::json!({ "query": SLOW }))
                .send()
                .await
                .unwrap()
                .status()
                .as_u16()
        }));
    }
    tokio::time::sleep(Duration::from_millis(20)).await;
    let admin = client
        .get(format!("{base}/v0/admin/queries"))
        .bearer_auth(TOKEN)
        .send()
        .await
        .unwrap()
        .status()
        .as_u16();
    let (mut ok, mut shed, mut other) = (0, 0, 0);
    for t in tasks {
        match t.await.unwrap() {
            200 => ok += 1,
            503 => shed += 1,
            _ => other += 1,
        }
    }
    (ok, shed, other, admin)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
async fn requests_over_the_http_cap_wait_as_in_3_7() {
    std::env::set_var("NAMIDB_HTTP_MAX_CONCURRENCY", "4");
    // Opt-in shedding: a request waits up to the admission window.
    std::env::set_var("NAMIDB_HTTP_SHED", "1");
    let base = boot("rw67-shed").await;
    let started = Instant::now();
    let (ok, shed, other, admin) = burst(&base, 24).await;
    eprintln!(
        "NAMIDB_HTTP_SHED=1: 200={ok} 503={shed} other={other} admin_queries={admin} in {:?}",
        started.elapsed()
    );

    // The default: the 3.7 waiting cap.
    std::env::remove_var("NAMIDB_HTTP_SHED");
    let base37 = boot("rw67-wait").await;
    let started = Instant::now();
    let (ok37, shed37, other37, admin37) = burst(&base37, 24).await;
    eprintln!("default (3.7 layer): 200={ok37} 503={shed37} other={other37} admin_queries={admin37} in {:?}", started.elapsed());
    assert_eq!(ok37, 24, "the default (3.7) layer serves every request");
    assert_eq!(admin37, 200);
    assert_eq!(
        ok, 24,
        "NAMIDB_HTTP_SHED=1: {shed} of 24 requests refused that 3.7 served"
    );
    assert_eq!(admin, 200, "/v0/admin/queries while the cap is full");
}
