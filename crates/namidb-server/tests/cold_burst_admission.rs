//! rW67-2 / xDefaults-2 regression (the review repro, kept). Before the
//! fix, W7's cold queue bound (NAMIDB_READ_QUEUE_COLD_MAX, then 16 x read
//! slots, at least 64 by default) applied whenever the drain meter held
//! fewer than 20 saturated completions over 2 whole seconds in the last
//! 10 s: not only after a restart but after every 10 s without saturation.
//! A burst of fast reads from idle got immediate 503 queue_full for every
//! read past the bound, though the queue drains well inside the window
//! (3.7 served them all). With defaults, every burst here must be served.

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
        // 6 s ceiling: a statement list stops (503) once more than 1 s has
        // passed before its next statement.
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

const READ: &str = "MATCH (p:Person) WHERE p.seq >= 0 RETURN count(p) AS c";

async fn post(client: &reqwest::Client, base: &str, query: &str) -> (u16, String) {
    let r = client
        .post(format!("{base}/v0/cypher"))
        .bearer_auth(TOKEN)
        .json(&serde_json::json!({ "query": query }))
        .send()
        .await
        .unwrap();
    let s = r.status().as_u16();
    (s, r.text().await.unwrap())
}

async fn burst(base: &str, n: usize) -> (usize, usize, Vec<String>) {
    let client = reqwest::Client::new();
    let mut tasks = Vec::new();
    for _ in 0..n {
        let client = client.clone();
        let base = base.to_string();
        tasks.push(tokio::spawn(
            async move { post(&client, &base, READ).await },
        ));
    }
    let (mut ok, mut refused, mut reasons) = (0, 0, Vec::new());
    for t in tasks {
        let (s, body) = t.await.unwrap();
        if s == 200 {
            ok += 1;
        } else {
            refused += 1;
            if reasons.len() < 2 {
                reasons.push(format!("{s} {body:.300}"));
            }
        }
    }
    (ok, refused, reasons)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
async fn a_burst_from_idle_is_served() {
    std::env::set_var("NAMIDB_MAX_CONCURRENT_QUERIES", "1");
    let base = boot("rw67-cold").await;
    let client = reqwest::Client::new();
    let parts: Vec<String> = (0..3000)
        .map(|i| format!("(:Person {{seq: {i}}})"))
        .collect();
    let (s, b) = post(&client, &base, &format!("CREATE {}", parts.join(", "))).await;
    assert_eq!(s, 200, "{b}");
    let started = Instant::now();
    let (s, _) = post(&client, &base, READ).await;
    eprintln!("one read: {s} in {:?}", started.elapsed());

    let started = Instant::now();
    let fresh = burst(&base, 200).await;
    eprintln!(
        "fresh burst of 200: ok {} refused {} in {:?} {:?}",
        fresh.0,
        fresh.1,
        started.elapsed(),
        fresh.2
    );

    // Warm the meter: keep the gate saturated for 4 s.
    let until = Instant::now() + Duration::from_secs(4);
    while Instant::now() < until {
        let _ = burst(&base, 40).await;
    }
    let started = Instant::now();
    let warm = burst(&base, 200).await;
    eprintln!(
        "warm burst of 200: ok {} refused {} in {:?} {:?}",
        warm.0,
        warm.1,
        started.elapsed(),
        warm.2
    );

    tokio::time::sleep(Duration::from_secs(12)).await;
    let started = Instant::now();
    let idle = burst(&base, 200).await;
    eprintln!(
        "burst of 200 after 12 s idle: ok {} refused {} in {:?} {:?}",
        idle.0,
        idle.1,
        started.elapsed(),
        idle.2
    );
    assert_eq!(
        (fresh.1, idle.1),
        (0, 0),
        "bursts refused although the queue drains in well under the window"
    );
}
