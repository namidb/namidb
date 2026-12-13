//! 3.8 W3: a `CREATE FULLTEXT INDEX` / `CREATE VECTOR INDEX` over rows that
//! are still in the memtable flushes them first, starts the index's
//! Building generation at once and schedules its base build: the index goes
//! ONLINE without waiting for a flush tick or a maintenance pass, and its
//! first base covers every row (no full-text or vector delta is built for
//! rows that existed before the DDL). Searches answer exactly.
//!
//! The flush and maintenance intervals are an hour here, so nothing but the
//! DDL can make the index ONLINE within the test's deadline. With
//! `NAMIDB_INDEX_DDL_FLUSH_FIRST=0` (3.7 behaviour) it would stay BUILDING.
#![cfg(all(feature = "text-index", feature = "vector-index"))]

use std::collections::BTreeMap;
use std::time::{Duration, Instant};

use namidb_storage::search_lsm::{SearchLsmKind, SearchLsmStatus, SearchSegmentRole};
use namidb_storage::ManifestStore;
use serde_json::{json, Value};
use tokio::net::TcpStream;

const NS: &str = "w3-ddl";
const NOTES: usize = 600;
const DIM: usize = 8;

async fn boot(store_uri: String) -> String {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    drop(listener);
    let config = namidb_server::Config {
        store_uri,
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
        flush_interval: Duration::from_secs(3600),
        compaction_interval: Duration::from_secs(3600),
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
        fence_policy: namidb_server::recovery::FencePolicy::Yield,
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

async fn cypher(base: &str, query: &str, params: Value) -> Value {
    let response = reqwest::Client::new()
        .post(format!("{base}/v0/cypher"))
        .json(&json!({ "query": query, "params": params }))
        .send()
        .await
        .unwrap();
    let status = response.status().as_u16();
    let body = response.text().await.unwrap();
    assert_eq!(status, 200, "{query}: {body}");
    serde_json::from_str(&body).unwrap()
}

fn body(seed: usize) -> String {
    let words = ["graph", "storage", "engine", "index", "vector", "lexical"];
    format!(
        "{} {} w{} doc{seed}",
        words[seed % words.len()],
        words[(seed / 7) % words.len()],
        seed % 31,
    )
}

fn embedding(seed: usize) -> Vec<f64> {
    let mut state = (seed as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..DIM)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            ((state >> 11) as f64 / (1u64 << 53) as f64) - 0.5
        })
        .collect()
}

/// `state` of every search index.
async fn states(base: &str) -> BTreeMap<String, String> {
    let body = cypher(base, "SHOW INDEXES", json!({})).await;
    body["rows"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|row| row["type"] == "FULLTEXT" || row["type"] == "VECTOR")
        .map(|row| {
            (
                row["name"].as_str().unwrap().to_string(),
                row["state"].as_str().unwrap().to_string(),
            )
        })
        .collect()
}

async fn wait_online(base: &str, index: &str, deadline: Duration) -> Duration {
    let started = Instant::now();
    loop {
        let states = states(base).await;
        if states.get(index).map(String::as_str) == Some("ONLINE") {
            return started.elapsed();
        }
        assert!(
            started.elapsed() < deadline,
            "{index} not ONLINE after {deadline:?}: {states:?}"
        );
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
}

/// `(status, roles of its segments)` of a search index's generation.
async fn generation(
    manifests: &ManifestStore,
    kind: SearchLsmKind,
    index: &str,
) -> (SearchLsmStatus, Vec<SearchSegmentRole>) {
    let loaded = manifests.load_current().await.unwrap();
    let state = loaded
        .manifest
        .search_lsm
        .iter()
        .find(|state| state.kind == kind && state.index_name == index)
        .unwrap_or_else(|| panic!("{index} has a generation"));
    (
        state.status,
        state.segments.iter().map(|segment| segment.role).collect(),
    )
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_search_index_over_unflushed_rows_goes_online_from_one_base() {
    let dir = tempfile::tempdir().unwrap();
    let store_uri = format!("file://{}?ns={NS}", dir.path().display());
    let base = boot(store_uri.clone()).await;
    let (store, paths) = namidb_storage::parse_uri(&store_uri).unwrap();
    let manifests = ManifestStore::new(store, paths);

    // Rows only in the memtable: no flush runs for an hour.
    let rows = (0..NOTES)
        .map(|id| json!({ "id": id, "body": body(id), "embedding": embedding(id) }))
        .collect::<Vec<_>>();
    cypher(
        &base,
        "UNWIND $rows AS r CREATE (:Note {id: r.id, body: r.body, embedding: r.embedding})",
        json!({ "rows": rows }),
    )
    .await;
    let before = manifests.load_current().await.unwrap();
    assert!(
        !before
            .manifest
            .ssts
            .iter()
            .any(|sst| sst.kind == namidb_storage::SstKind::Nodes),
        "the rows are still unflushed"
    );

    cypher(
        &base,
        "CREATE FULLTEXT INDEX note_ft ON :Note(body)",
        json!({}),
    )
    .await;
    let text_wait = wait_online(&base, "note_ft", Duration::from_secs(60)).await;
    cypher(
        &base,
        &format!("CREATE VECTOR INDEX note_vec ON :Note(embedding) METRIC cosine DIMENSION {DIM}"),
        json!({}),
    )
    .await;
    let vector_wait = wait_online(&base, "note_vec", Duration::from_secs(60)).await;
    eprintln!("ONLINE after: text {text_wait:?}, vector {vector_wait:?}");

    // Each generation is one base: no delta was built for the rows the
    // DDL flushed, and the base replaced nothing.
    for (kind, index) in [
        (SearchLsmKind::Text, "note_ft"),
        (SearchLsmKind::Vector, "note_vec"),
    ] {
        let (status, roles) = generation(&manifests, kind, index).await;
        assert_eq!(status, SearchLsmStatus::Active, "{index}");
        assert_eq!(roles, vec![SearchSegmentRole::Base], "{index}");
    }

    // Exact answers: every row of the word, from the index.
    let hits = cypher(
        &base,
        "CALL search.bm25({label: 'Note', text_properties: ['body'], query: 'lexical', k: 1000}) \
         YIELD node RETURN node.id AS id ORDER BY id",
        json!({}),
    )
    .await;
    let got = hits["rows"]
        .as_array()
        .unwrap()
        .iter()
        .map(|row| row["id"].as_i64().unwrap() as usize)
        .collect::<Vec<_>>();
    let expected = (0..NOTES)
        .filter(|&id| body(id).split(' ').any(|word| word == "lexical"))
        .collect::<Vec<_>>();
    assert_eq!(got, expected);

    // A second identical DDL is a no-op and flushes nothing.
    cypher(
        &base,
        "UNWIND range(1000, 1009) AS i CREATE (:Note {id: i, body: 'lexical late'})",
        json!({}),
    )
    .await;
    let version = manifests.load_current().await.unwrap().manifest.version;
    cypher(
        &base,
        "CREATE FULLTEXT INDEX note_ft IF NOT EXISTS ON :Note(body)",
        json!({}),
    )
    .await;
    assert_eq!(
        manifests.load_current().await.unwrap().manifest.version,
        version,
        "IF NOT EXISTS on an existing index commits nothing"
    );
}
