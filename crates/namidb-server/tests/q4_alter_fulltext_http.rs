//! 3.8 Q4 over HTTP: `SHOW INDEXES` reports each full-text index's analyzer,
//! its state and its options, and `ALTER FULLTEXT INDEX … SET OPTIONS
//! {analyzer: …}` switches an index that serves natively without dropping
//! it: searches keep answering with the old analyzer until the background
//! re-analysis installs, then with the new one. `pension` and `pensión` are
//! different terms on an `exact` index and one term after the switch to
//! `folded`; `pensiones` joins them under `spanish`.
#![cfg(feature = "text-index")]

use std::time::{Duration, Instant};

use serde_json::{json, Value};
use tokio::net::TcpStream;

const NS: &str = "q4-alter-fulltext";
const ROUNDS: usize = 30;
const BODIES: [&str; 4] = [
    "La pensión jubilar se calcula sobre el último sueldo",
    "plain ascii text about pension rules",
    "Ação judicial sobre a indenização",
    "Las pensiones de viudez",
];

async fn boot() -> String {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    drop(listener);
    let config = namidb_server::Config {
        store_uri: format!("memory://{NS}"),
        listen: addr,
        auth_token: None,
        auth_tokens_file: None,
        auth_tokens_reload_interval: Duration::ZERO,
        no_auth: true,
        backup_target_uri: None,
        group_commit_window: Duration::ZERO,
        #[cfg(feature = "jwt")]
        jwt: None,
        #[cfg(feature = "pdp")]
        pdp_url: None,
        flush_interval: Duration::from_millis(300),
        compaction_interval: Duration::from_secs(2),
        compaction_l0_trigger: 0,
        sweep_min_age: Duration::from_secs(3600),
        sweep_superseded_min_age: Duration::from_secs(3600),
        sweep_delete: false,
        restore_point_retention: Duration::ZERO,
        bolt_listen: None,
        bolt_max_message_bytes: 64 << 20,
        bolt_tx_timeout: Duration::ZERO,
        query_timeout: Duration::from_secs(30),
        write_timeout: Duration::from_secs(30),
        query_row_cap: 0,
        write_stall_l0: 0,
        write_stall_delay: Duration::ZERO,
        memtable_flush_bytes: 0,
        memtable_stall_bytes: 0,
        writer_lock_timeout: Duration::from_secs(30),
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
        if let Err(e) = namidb_server::run_with_memory_limits(config, 0, 0).await {
            eprintln!("server exited: {e}");
        }
    });
    for _ in 0..200 {
        if TcpStream::connect(addr).await.is_ok() {
            break;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    format!("http://{addr}")
}

async fn cypher(base: &str, query: &str, params: Value) -> (u16, Value) {
    let response = reqwest::Client::new()
        .post(format!("{base}/v0/cypher"))
        .json(&json!({ "query": query, "params": params }))
        .send()
        .await
        .unwrap();
    let status = response.status().as_u16();
    let body = response.text().await.unwrap();
    let value = serde_json::from_str(&body).unwrap_or(Value::String(body));
    (status, value)
}

async fn ok(base: &str, query: &str, params: Value) -> Value {
    let (status, body) = cypher(base, query, params).await;
    assert_eq!(status, 200, "{query}: {body}");
    body
}

async fn admin(base: &str, action: &str) {
    let response = reqwest::Client::new()
        .post(format!("{base}/v0/admin/{action}"))
        .send()
        .await
        .unwrap();
    assert_eq!(response.status().as_u16(), 200, "admin {action}");
}

async fn metric(base: &str, name: &str) -> f64 {
    let text = reqwest::get(format!("{base}/v0/metrics"))
        .await
        .unwrap()
        .text()
        .await
        .unwrap();
    text.lines()
        .find_map(|line| line.strip_prefix(name)?.trim().parse().ok())
        .unwrap_or_else(|| panic!("no metric {name}"))
}

async fn show(base: &str) -> Value {
    let body = ok(base, "SHOW INDEXES", json!({})).await;
    let columns: Vec<&str> = body["columns"]
        .as_array()
        .unwrap()
        .iter()
        .map(|c| c.as_str().unwrap())
        .collect();
    assert_eq!(
        columns[5..],
        [
            "state",
            "populationPercent",
            "migrationPercent",
            "analyzer",
            "analyzerState",
            "options"
        ]
    );
    body["rows"]
        .as_array()
        .unwrap()
        .iter()
        .find(|row| row["name"] == "doc_ft")
        .cloned()
        .expect("doc_ft listed")
}

async fn hits(base: &str, word: &str) -> i64 {
    let body = ok(
        base,
        "CALL search.bm25({label: 'Doc', text_properties: ['body'], query: $q, k: 1000}) \
         YIELD node RETURN count(node) AS n",
        json!({ "q": word }),
    )
    .await;
    body["rows"][0]["n"].as_i64().unwrap()
}

async fn wait_for(base: &str, what: &str, done: impl Fn(&Value) -> bool) -> Value {
    let deadline = Instant::now() + Duration::from_secs(60);
    loop {
        let row = show(base).await;
        if done(&row) {
            return row;
        }
        assert!(Instant::now() < deadline, "{what}: {row}");
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn alter_fulltext_index_switches_the_analyzer_without_a_drop() {
    let base = boot().await;
    ok(
        &base,
        "CREATE FULLTEXT INDEX doc_ft ON :Doc(body) OPTIONS {analyzer: 'exact'}",
        json!({}),
    )
    .await;
    ok(
        &base,
        "UNWIND range(1, $rounds) AS i UNWIND $bodies AS body \
         CREATE (:Doc {body: body + ' r' + toString(i)})",
        json!({ "rounds": ROUNDS, "bodies": BODIES }),
    )
    .await;
    admin(&base, "flush").await;
    admin(&base, "compact").await;
    let row = wait_for(&base, "the exact index comes online", |row| {
        row["state"] == "ONLINE"
    })
    .await;
    assert_eq!(row["analyzer"], "exact");
    assert_eq!(row["analyzerState"], "CHOSEN");
    assert_eq!(row["options"]["indexProvider"], "fulltext-1.0");
    assert_eq!(row["options"]["indexConfig"]["fulltext.analyzer"], "exact");
    assert_eq!(row["options"]["indexConfig"]["fulltext.stopwords"], false);
    let rounds = ROUNDS as i64;
    assert_eq!(hits(&base, "pension").await, rounds);
    assert_eq!(hits(&base, "pensión").await, rounds);
    assert_eq!(hits(&base, "pensiones").await, rounds);
    let started = metric(&base, "namidb_text_reanalysis_total{outcome=\"started\"}").await;
    let done = metric(&base, "namidb_text_reanalysis_total{outcome=\"done\"}").await;

    // Errors first: a missing index, a bad option, stop words without a
    // language, ALTER inside EXPLAIN-free composition.
    let (status, body) = cypher(
        &base,
        "ALTER FULLTEXT INDEX nope SET OPTIONS {analyzer: 'folded'}",
        json!({}),
    )
    .await;
    assert_eq!(status, 400, "{body}");
    assert!(
        body.to_string().contains("no text index named `nope`"),
        "{body}"
    );
    let (status, body) = cypher(
        &base,
        "ALTER FULLTEXT INDEX doc_ft SET OPTIONS {analyzer: 'klingon'}",
        json!({}),
    )
    .await;
    assert_eq!(status, 400, "{body}");
    let (status, body) = cypher(
        &base,
        "ALTER FULLTEXT INDEX doc_ft SET OPTIONS {stopwords: true}",
        json!({}),
    )
    .await;
    assert_eq!(status, 400, "{body}");
    assert!(
        body.to_string().contains("needs a language analyzer"),
        "{body}"
    );
    // Asking for what it already uses changes nothing.
    ok(
        &base,
        "ALTER FULLTEXT INDEX doc_ft SET OPTIONS {analyzer: 'exact'}",
        json!({}),
    )
    .await;
    assert_eq!(show(&base).await["analyzerState"], "CHOSEN");

    // exact -> folded: the old analyzer serves until the switch.
    ok(
        &base,
        "ALTER FULLTEXT INDEX doc_ft SET OPTIONS {analyzer: 'folded'}",
        json!({}),
    )
    .await;
    let row = show(&base).await;
    assert_eq!(row["analyzer"], "exact", "{row}");
    assert_eq!(row["state"], "ONLINE", "{row}");
    assert!(
        ["PENDING", "MIGRATING", "CHOSEN"].contains(&row["analyzerState"].as_str().unwrap()),
        "{row}"
    );
    let row = wait_for(&base, "the folded rebuild installs", |row| {
        row["analyzer"] == "folded" && row["analyzerState"] == "CHOSEN"
    })
    .await;
    assert_eq!(row["state"], "ONLINE");
    assert!(row["options"]["indexConfig"]
        .get("fulltext.pending_analyzer")
        .is_none());
    assert_eq!(hits(&base, "pension").await, 2 * rounds);
    assert_eq!(hits(&base, "pensión").await, 2 * rounds);
    assert_eq!(hits(&base, "PENSION").await, 2 * rounds);
    assert_eq!(hits(&base, "pensiones").await, rounds);

    // folded -> spanish with stop words: the stemmer joins the plural.
    ok(
        &base,
        "ALTER FULLTEXT INDEX doc_ft SET OPTIONS {analyzer: 'spanish', stopwords: true}",
        json!({}),
    )
    .await;
    let row = wait_for(&base, "the spanish rebuild installs", |row| {
        row["analyzer"] == "spanish" && row["analyzerState"] == "CHOSEN"
    })
    .await;
    assert_eq!(row["options"]["indexConfig"]["fulltext.stopwords"], true);
    assert_eq!(hits(&base, "pensiones").await, 3 * rounds);
    assert_eq!(hits(&base, "pension").await, 3 * rounds);

    assert!(
        metric(&base, "namidb_text_reanalysis_total{outcome=\"started\"}").await >= started + 2.0
    );
    assert!(metric(&base, "namidb_text_reanalysis_total{outcome=\"done\"}").await >= done + 2.0);
}
