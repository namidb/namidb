//! 3.6 fddl over HTTP: `DROP CONSTRAINT` (both forms, `IF EXISTS`), the
//! live-name schema listing behind `CALL db.labels()` /
//! `CALL db.relationshipTypes()`, and `MERGE` without a unique constraint.

use std::time::Duration;

use tokio::net::TcpStream;

const NS: &str = "fddl-http";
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

async fn cypher(base: &str, query: &str) -> (u16, String) {
    let response = reqwest::Client::new()
        .post(format!("{base}/v0/cypher"))
        .bearer_auth(TOKEN)
        .json(&serde_json::json!({ "query": query }))
        .send()
        .await
        .unwrap();
    (response.status().as_u16(), response.text().await.unwrap())
}

async fn ok(base: &str, query: &str) -> String {
    let (status, body) = cypher(base, query).await;
    assert_eq!(status, 200, "{query}: {body}");
    body
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn drop_constraint_listing_and_unkeyed_merge_over_http() {
    let base = boot().await;

    // DROP CONSTRAINT by name.
    ok(
        &base,
        "CREATE CONSTRAINT uq_a_key FOR (n:A) REQUIRE n.key IS UNIQUE",
    )
    .await;
    ok(&base, "CREATE (:A {key: 'x'})").await;
    let (status, body) = cypher(&base, "CREATE (:A {key: 'x'})").await;
    assert_ne!(status, 200, "duplicate must be refused: {body}");
    assert!(ok(&base, "SHOW CONSTRAINTS").await.contains("uq_a_key"));
    ok(&base, "DROP CONSTRAINT uq_a_key").await;
    assert!(!ok(&base, "SHOW CONSTRAINTS").await.contains("uq_a_key"));
    assert!(!ok(&base, "SHOW INDEXES").await.contains("uq_a_key"));
    ok(&base, "CREATE (:A {key: 'x'})").await;
    assert!(ok(&base, "MATCH (n:A {key: 'x'}) RETURN count(n) AS c")
        .await
        .contains("\"c\":2"));
    let (status, body) = cypher(&base, "DROP CONSTRAINT uq_a_key").await;
    assert_eq!(status, 400, "missing constraint: {body}");
    ok(&base, "DROP CONSTRAINT uq_a_key IF EXISTS").await;
    // Inside an explicit statement it is not standalone DDL.
    let (status, _) = cypher(&base, "DROP CONSTRAINT uq_a_key RETURN 1").await;
    assert_ne!(status, 200);

    // DROP CONSTRAINT by definition (Neo4j 4 syntax), then re-create.
    ok(&base, "CREATE CONSTRAINT ON (n:B) ASSERT n.k IS UNIQUE").await;
    ok(&base, "DROP CONSTRAINT ON (n:B) ASSERT n.k IS UNIQUE").await;
    assert!(!ok(&base, "SHOW CONSTRAINTS").await.contains("\"B\""));
    ok(&base, "CREATE CONSTRAINT ON (n:B) ASSERT n.k IS UNIQUE").await;
    assert!(ok(&base, "SHOW CONSTRAINTS").await.contains("\"B\""));

    // Schema listing: a label / type whose last element was deleted goes.
    ok(&base, "CREATE (:Gone {k: 1})-[:GONE_REL]->(:Kept {k: 2})").await;
    let labels = ok(&base, "CALL db.labels()").await;
    assert!(labels.contains("\"Gone\""), "{labels}");
    ok(&base, "MATCH (n:Gone) DETACH DELETE n").await;
    let labels = ok(&base, "CALL db.labels()").await;
    assert!(!labels.contains("\"Gone\""), "{labels}");
    assert!(labels.contains("\"Kept\""), "{labels}");
    // B has no node but keeps its constraint, so it stays listed.
    assert!(labels.contains("\"B\""), "{labels}");
    let types = ok(&base, "CALL db.relationshipTypes()").await;
    assert!(!types.contains("GONE_REL"), "{types}");

    // MERGE without a constraint: match or create.
    let body = ok(
        &base,
        "MERGE (n:Item {k: 'a'}) ON CREATE SET n.c = 1 RETURN n.c AS c",
    )
    .await;
    assert!(body.contains("\"c\":1"), "{body}");
    let body = ok(
        &base,
        "MERGE (n:Item {k: 'a'}) ON MATCH SET n.c = 2 RETURN n.c AS c",
    )
    .await;
    assert!(body.contains("\"c\":2"), "{body}");
    assert!(ok(&base, "MATCH (n:Item) RETURN count(n) AS c")
        .await
        .contains("\"c\":1"));

    let metrics = reqwest::Client::new()
        .get(format!("{base}/v0/metrics"))
        .send()
        .await
        .unwrap()
        .text()
        .await
        .unwrap();
    assert!(
        metrics.contains("namidb_drop_constraint_total{outcome=\"dropped\"} 2"),
        "{metrics}"
    );
    assert!(metrics.contains("namidb_schema_listing_names_total{decision=\"hidden_empty\"}"));
    assert!(metrics.contains("namidb_merge_unkeyed_lookups_total{route=\"pushdown_scan\"}"));
}
