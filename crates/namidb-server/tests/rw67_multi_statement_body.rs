//! rW67-1 regression (review repro, kept): the W6 response layer (`refusal::normalize`) drops the
//! body of an error answer larger than 256 KiB. A statement list that stops
//! after earlier statements ran carries those statements' results in its
//! error body, so a big earlier result makes the whole answer an empty body:
//! the client loses `failed_statement`, `retryable: false` and the results
//! of statements that were committed. For a 503 the layer even adds
//! `Retry-After` back, so a client that follows the contract retries the
//! list and applies the earlier writes twice.
//!
//! Expected (3.7 and the module docs of multi_statement.rs): the error body
//! with `failed_statement` and `results`, and (W6) `retryable: false` with no
//! `Retry-After`.

use std::time::{Duration, Instant};

use tokio::net::TcpStream;

const NS: &str = "rw67-multi";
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
        query_timeout: Duration::from_secs(5),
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
        default_namespace: NS.to_string(),
        max_namespaces: 100,
        namespace_idle_timeout: Duration::from_secs(3600),
        fence_policy: Default::default(),
        http_max_body_bytes: namidb_server::DEFAULT_HTTP_CYPHER_BODY_LIMIT_BYTES,
        // 6 s ceiling: a statement list stops (503) once more than 1 s has
        // passed before its next statement.
        http_request_timeout: Some(Duration::from_secs(6)),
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
    raw_len: usize,
    body: serde_json::Value,
}

async fn cypher(base: &str, body: &serde_json::Value) -> Answer {
    let response = reqwest::Client::new()
        .post(format!("{base}/v0/cypher"))
        .bearer_auth(TOKEN)
        .json(body)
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
        raw_len: text.len(),
        body: serde_json::from_str(&text).unwrap_or(serde_json::Value::String(text)),
    }
}

async fn count(base: &str, label: &str) -> i64 {
    let a = cypher(
        base,
        &serde_json::json!({ "query": format!("MATCH (n:{label}) RETURN count(n) AS c") }),
    )
    .await;
    assert_eq!(a.status, 200, "{}", a.body);
    a.body["rows"][0]["c"].as_i64().unwrap()
}

/// A write whose own answer is ~300 KB (1,500 rows of ~200 bytes).
fn big_write(label: &str) -> serde_json::Value {
    let pad = "x".repeat(190);
    serde_json::json!({
        "query": format!(
            "UNWIND range(1, 1500) AS i CREATE (n:{label} {{i: i, pad: '{pad}'}}) \
             RETURN n.i AS i, n.pad AS pad"
        )
    })
}

/// A read that takes some CPU time and answers one small row.
const SLOW: &str = "UNWIND range(1, 20) AS x \
     RETURN sum(size(reduce(s = '', i IN range(1, 20000) | s + 'x'))) AS c";

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_statement_list_error_keeps_its_body() {
    // 450 KB combined-answer bound: two 300 KB answers exceed it.
    std::env::set_var("NAMIDB_HTTP_MULTI_RESPONSE_MAX_BYTES", "450000");
    let base = boot().await;

    // ── 503: the request ceiling is nearly spent after a big write ─────
    let mut statements = vec![big_write("Dup")];
    for _ in 0..40 {
        statements.push(serde_json::json!({ "query": SLOW }));
    }
    let list = serde_json::json!({ "statements": statements });
    let started = Instant::now();
    let answer = cypher(&base, &list).await;
    eprintln!(
        "ceiling stop: status {} retry-after {:?} body bytes {} elapsed {:?} body head {:.300}",
        answer.status,
        answer.retry_after,
        answer.raw_len,
        started.elapsed(),
        answer.body.to_string()
    );
    assert_eq!(count(&base, "Dup").await, 1500, "the first write ran once");
    let mut problems = Vec::new();
    assert_eq!(
        answer.status, 503,
        "the list must stop on the request ceiling for this test to mean anything"
    );
    if answer.status == 503 {
        if answer.raw_len > 0 {
            if answer.body["failed_statement"]
                .as_u64()
                .is_none_or(|i| i == 0)
            {
                problems.push(format!(
                    "503 list stop: failed_statement {}",
                    answer.body["failed_statement"]
                ));
            }
            if answer.body["retryable"] != serde_json::Value::Bool(false) {
                problems.push(format!(
                    "503 list stop: retryable {}",
                    answer.body["retryable"]
                ));
            }
            if answer.body["code"] != "unavailable" {
                problems.push(format!("503 list stop: code {}", answer.body["code"]));
            }
            let first = &answer.body["results"][0]["rows"];
            if first.as_array().map(|r| r.len()) != Some(1500) {
                problems.push(
                    "503 list stop: the committed write's 1,500 rows are not returned".into(),
                );
            }
        }
        if answer.raw_len == 0 {
            problems.push("503 list stop: empty body (failed_statement, results lost)".to_string());
        }
        if answer.retry_after.is_some() {
            problems.push(format!(
                "503 list stop after a committed write carries Retry-After {:?}",
                answer.retry_after
            ));
            // A client that follows the contract (503 + Retry-After) retries.
            let again = cypher(&base, &list).await;
            eprintln!("retry: status {}", again.status);
            let dup = count(&base, "Dup").await;
            if dup != 1500 {
                problems.push(format!(
                    "after the advised retry the first write is applied twice: {dup} :Dup nodes"
                ));
            }
        }
    } else {
        eprintln!(
            "NOTE: the list did not stop on the ceiling (status {})",
            answer.status
        );
    }

    // ── 413: the combined answer would be too large ─────────────────────
    let list = serde_json::json!({ "statements": [big_write("Big1"), big_write("Big2"), {"query": "RETURN 1 AS one"}] });
    let answer = cypher(&base, &list).await;
    eprintln!(
        "size stop: status {} retry-after {:?} body bytes {} body head {:.300}",
        answer.status,
        answer.retry_after,
        answer.raw_len,
        answer.body.to_string()
    );
    assert_eq!(answer.status, 413);
    if answer.raw_len == 0 {
        problems.push(
            "413 list stop: empty body (failed_statement and the committed statement's results lost)"
                .to_string(),
        );
    } else {
        if answer.body["failed_statement"] != 1 || answer.body["retryable"] != false {
            problems.push(format!(
                "413 list stop: failed_statement {} retryable {}",
                answer.body["failed_statement"], answer.body["retryable"]
            ));
        }
        if answer.body["results"].as_array().map(|r| r.len()) != Some(1) {
            problems.push("413 list stop: the first statement's result is not returned".into());
        }
    }
    if answer.retry_after.is_some() {
        problems.push("413 list stop carries Retry-After".into());
    }
    assert_eq!(count(&base, "Big1").await, 1500);
    assert_eq!(count(&base, "Big2").await, 1500);
    assert!(problems.is_empty(), "{problems:#?}");
}
