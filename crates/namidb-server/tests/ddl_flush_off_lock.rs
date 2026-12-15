//! Review findings rW3-1 and xConc-4: the flush a `CREATE FULLTEXT INDEX` /
//! `CREATE VECTOR INDEX` runs before it commits (3.8 W3) must not hold the
//! writer. It flushed the whole memtable under the writer mutex, including
//! the search deltas of every index that already exists, so every write
//! waited behind it and was refused at the writer-lock timeout (21-36 s with
//! 200k-400k passages on a test machine).
//!
//! Here every SST upload is held while the DDL's flush runs, over rows that
//! an existing full-text index covers. Writes must keep committing within
//! the writer-lock timeout meanwhile; once the uploads resume the DDL
//! commits, no row is lost, and both indexes answer exactly.
#![cfg(all(feature = "text-index", feature = "vector-index"))]

use std::fmt;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use futures::stream::BoxStream;
use object_store::path::Path;
use object_store::{
    CopyOptions, GetOptions, GetResult, ListResult, MultipartUpload, ObjectMeta, ObjectStore,
    PutMultipartOptions, PutOptions, PutPayload, PutResult,
};
use serde_json::{json, Value};
use tokio::net::TcpStream;

const WRITER_LOCK_TIMEOUT: Duration = Duration::from_secs(2);

/// Holds every SST upload while `hold` is set.
#[derive(Debug)]
struct StallSstUploads {
    inner: Arc<dyn ObjectStore>,
    gate: Arc<Gate>,
}

#[derive(Debug, Default)]
struct Gate {
    hold: AtomicBool,
    stalled: AtomicUsize,
    released: tokio::sync::Notify,
}

impl Gate {
    async fn pass(&self, location: &Path) {
        if !location.as_ref().contains("/sst/") && !location.as_ref().starts_with("sst/") {
            return;
        }
        let mut counted = false;
        while self.hold.load(Ordering::SeqCst) {
            let released = self.released.notified();
            if !counted {
                self.stalled.fetch_add(1, Ordering::SeqCst);
                counted = true;
            }
            if !self.hold.load(Ordering::SeqCst) {
                break;
            }
            released.await;
        }
    }
}

impl fmt::Display for StallSstUploads {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "StallSstUploads({})", self.inner)
    }
}

#[async_trait::async_trait]
impl ObjectStore for StallSstUploads {
    async fn put_opts(
        &self,
        location: &Path,
        payload: PutPayload,
        opts: PutOptions,
    ) -> object_store::Result<PutResult> {
        self.gate.pass(location).await;
        self.inner.put_opts(location, payload, opts).await
    }

    async fn put_multipart_opts(
        &self,
        location: &Path,
        opts: PutMultipartOptions,
    ) -> object_store::Result<Box<dyn MultipartUpload>> {
        self.gate.pass(location).await;
        self.inner.put_multipart_opts(location, opts).await
    }

    async fn get_opts(
        &self,
        location: &Path,
        options: GetOptions,
    ) -> object_store::Result<GetResult> {
        self.inner.get_opts(location, options).await
    }

    fn delete_stream(
        &self,
        locations: BoxStream<'static, object_store::Result<Path>>,
    ) -> BoxStream<'static, object_store::Result<Path>> {
        self.inner.delete_stream(locations)
    }

    fn list(&self, prefix: Option<&Path>) -> BoxStream<'static, object_store::Result<ObjectMeta>> {
        self.inner.list(prefix)
    }

    async fn list_with_delimiter(&self, prefix: Option<&Path>) -> object_store::Result<ListResult> {
        self.inner.list_with_delimiter(prefix).await
    }

    async fn copy_opts(
        &self,
        from: &Path,
        to: &Path,
        options: CopyOptions,
    ) -> object_store::Result<()> {
        self.inner.copy_opts(from, to, options).await
    }
}

/// The store layer is process-wide: tests that install one run one at a time.
static LAYER_LOCK: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

async fn boot(store_uri: String, namespace: &str, flush_interval: Duration) -> String {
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
        flush_interval,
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
        // A write that has to wait for the writer this long fails with 503.
        writer_lock_timeout: WRITER_LOCK_TIMEOUT,
        tls_cert: None,
        tls_key: None,
        slow_query_threshold: Duration::ZERO,
        multi_tenant: false,
        default_namespace: namespace.to_string(),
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
        .timeout(Duration::from_secs(60))
        .json(&json!({ "query": query, "params": params }))
        .send()
        .await
        .unwrap();
    let status = response.status().as_u16();
    let body = response.text().await.unwrap();
    (
        status,
        serde_json::from_str(&body).unwrap_or(Value::String(body)),
    )
}

async fn cypher_ok(base: &str, query: &str, params: Value) -> Value {
    let (status, body) = cypher(base, query, params).await;
    assert_eq!(status, 200, "{query}: {body}");
    body
}

async fn index_state(base: &str, index: &str) -> Option<String> {
    let body = cypher_ok(base, "SHOW INDEXES", json!({})).await;
    body["rows"]
        .as_array()
        .unwrap()
        .iter()
        .find(|row| row["name"] == index)
        .and_then(|row| row["state"].as_str().map(str::to_string))
}

async fn wait_online(base: &str, index: &str) {
    let started = Instant::now();
    loop {
        let state = index_state(base, index).await;
        if state.as_deref() == Some("ONLINE") {
            return;
        }
        assert!(
            started.elapsed() < Duration::from_secs(120),
            "{index} not ONLINE: {state:?}"
        );
        // The rows written while the DDL's flush ran reach the new index
        // through a flush; the periodic one is an hour away here.
        let _ = reqwest::Client::new()
            .post(format!("{base}/v0/admin/flush"))
            .send()
            .await;
        tokio::time::sleep(Duration::from_millis(200)).await;
    }
}

async fn ids_of(base: &str, query: &str) -> Vec<i64> {
    let body = cypher_ok(base, query, json!({})).await;
    body["rows"]
        .as_array()
        .unwrap()
        .iter()
        .map(|row| row["id"].as_i64().unwrap())
        .collect()
}

async fn writes_keep_committing_while_the_ddl_flush_uploads(ddl: &str, new_index: &str) {
    let _serial = LAYER_LOCK.lock().await;
    let gate = Arc::new(Gate::default());
    {
        let gate = Arc::clone(&gate);
        namidb_storage::uri::set_store_layer(Some(Arc::new(move |inner| {
            Arc::new(StallSstUploads {
                inner,
                gate: Arc::clone(&gate),
            }) as Arc<dyn ObjectStore>
        })));
    }
    let namespace = format!("ddl-off-lock-{new_index}");
    // Nothing but the DDL (and the test's admin flush) flushes.
    let base = boot(
        format!("memory://{namespace}"),
        &namespace,
        Duration::from_secs(3600),
    )
    .await;
    namidb_storage::uri::set_store_layer(None);

    let rows = (0..400)
        .map(|id| {
            json!({
                "id": id,
                "text": format!("lexical w{} doc{id}", id % 13),
                "title": format!("title t{}", id % 11),
                "embedding": [((id % 7) as f64) + 1.0, ((id % 5) as f64) + 1.0, 1.0, 0.5],
            })
        })
        .collect::<Vec<_>>();
    let insert = "UNWIND $rows AS r \
                  CREATE (:P {id: r.id, text: r.text, title: r.title, embedding: r.embedding})";
    // An existing full-text index (over nodes already there: an index over
    // an empty label starts with the first flush of one of its nodes) ...
    cypher_ok(&base, insert, json!({ "rows": rows[..200] })).await;
    cypher_ok(&base, "CREATE FULLTEXT INDEX p_text ON :P(text)", json!({})).await;
    wait_online(&base, "p_text").await;
    // ... and rows in the memtable it covers: their delta is part of the
    // DDL's flush (the expensive part in the finding).
    cypher_ok(&base, insert, json!({ "rows": rows[200..] })).await;

    // Hold every SST upload, then start the DDL: its flush stalls uploading.
    gate.hold.store(true, Ordering::SeqCst);
    let ddl_base = base.clone();
    let ddl_query = ddl.to_string();
    let ddl_task = tokio::spawn(async move { cypher(&ddl_base, &ddl_query, json!({})).await });
    let started = Instant::now();
    while gate.stalled.load(Ordering::SeqCst) == 0 {
        assert!(
            started.elapsed() < Duration::from_secs(30),
            "the DDL's flush never started uploading"
        );
        tokio::time::sleep(Duration::from_millis(20)).await;
    }

    // The DDL's flush is stuck uploading. Writes must not wait for it.
    for round in 0..3i64 {
        let started = Instant::now();
        let (status, body) = cypher(
            &base,
            &format!(
                "UNWIND range(1, 10) AS i CREATE (:P {{id: 1000 + 10 * {round} + i, \
                 text: 'lexical late', title: 'title late', embedding: [1.0, 2.0, 1.0, 0.5]}})"
            ),
            json!({}),
        )
        .await;
        let waited = started.elapsed();
        assert_eq!(
            status, 200,
            "a write during the DDL's flush was refused after {waited:?}: {body}"
        );
        assert!(
            waited < WRITER_LOCK_TIMEOUT,
            "a write waited {waited:?} behind the DDL's flush"
        );
    }
    assert!(
        !ddl_task.is_finished(),
        "the DDL must still be waiting for its flush"
    );

    // Let the uploads through: the DDL commits and nothing is lost.
    gate.hold.store(false, Ordering::SeqCst);
    gate.released.notify_waiters();
    let (status, body) = tokio::time::timeout(Duration::from_secs(60), ddl_task)
        .await
        .expect("the DDL ends once its flush can upload")
        .unwrap();
    assert_eq!(status, 200, "{ddl}: {body}");

    let count = cypher_ok(&base, "MATCH (p:P) RETURN count(p) AS n", json!({})).await;
    assert_eq!(count["rows"][0]["n"], 430, "every committed row survives");
    wait_online(&base, new_index).await;
    wait_online(&base, "p_text").await;

    // Exact answers from the existing index, over every row.
    let expected = (0..400)
        .filter(|id| id % 13 == 3)
        .map(i64::from)
        .collect::<Vec<_>>();
    let got = ids_of(
        &base,
        "CALL search.bm25({label: 'P', text_properties: ['text'], query: 'w3', k: 1000}) \
         YIELD node RETURN node.id AS id ORDER BY id",
    )
    .await;
    assert_eq!(got, expected);
    let late = ids_of(
        &base,
        "CALL search.bm25({label: 'P', text_properties: ['text'], query: 'late', k: 1000}) \
         YIELD node RETURN node.id AS id ORDER BY id",
    )
    .await;
    assert_eq!(late, (1001..=1030).collect::<Vec<i64>>());
    if new_index == "p_title" {
        let titles = ids_of(
            &base,
            "CALL search.bm25({label: 'P', text_properties: ['title'], query: 't4', k: 1000}) \
             YIELD node RETURN node.id AS id ORDER BY id",
        )
        .await;
        assert_eq!(
            titles,
            (0..400)
                .filter(|id| id % 11 == 4)
                .map(i64::from)
                .collect::<Vec<_>>()
        );
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn create_fulltext_index_does_not_hold_the_writer_for_its_flush() {
    writes_keep_committing_while_the_ddl_flush_uploads(
        "CREATE FULLTEXT INDEX p_title ON :P(title)",
        "p_title",
    )
    .await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn create_vector_index_does_not_hold_the_writer_for_its_flush() {
    writes_keep_committing_while_the_ddl_flush_uploads(
        "CREATE VECTOR INDEX p_vec ON :P(embedding) METRIC cosine DIMENSION 4",
        "p_vec",
    )
    .await;
}

/// Review rW3-1: the DDL's flush and the periodic flush build one at a time.
/// A periodic flush in flight (here stuck uploading) already holds the rows
/// the DDL would flush; building them a second time beside it doubles the
/// work, and only one of the two can install. The DDL waits for it instead,
/// while writes keep committing, and then flushes what is left.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_ddl_flush_waits_for_a_periodic_flush_in_flight() {
    let _serial = LAYER_LOCK.lock().await;
    let gate = Arc::new(Gate::default());
    {
        let gate = Arc::clone(&gate);
        namidb_storage::uri::set_store_layer(Some(Arc::new(move |inner| {
            Arc::new(StallSstUploads {
                inner,
                gate: Arc::clone(&gate),
            }) as Arc<dyn ObjectStore>
        })));
    }
    let namespace = "ddl-flush-serial";
    let base = boot(
        format!("memory://{namespace}"),
        namespace,
        Duration::from_millis(100),
    )
    .await;
    namidb_storage::uri::set_store_layer(None);

    let rows = (0..400)
        .map(|id| json!({ "id": id, "text": format!("lexical w{} doc{id}", id % 13) }))
        .collect::<Vec<_>>();
    let insert = "UNWIND $rows AS r CREATE (:P {id: r.id, text: r.text})";
    cypher_ok(&base, insert, json!({ "rows": rows[..200] })).await;
    cypher_ok(&base, "CREATE FULLTEXT INDEX p_text ON :P(text)", json!({})).await;
    wait_online(&base, "p_text").await;

    // The periodic flush of the next rows gets stuck uploading.
    gate.hold.store(true, Ordering::SeqCst);
    cypher_ok(&base, insert, json!({ "rows": rows[200..] })).await;
    let started = Instant::now();
    let mut last = 0;
    let mut stable_since = Instant::now();
    loop {
        let now = gate.stalled.load(Ordering::SeqCst);
        if now != last {
            last = now;
            stable_since = Instant::now();
        }
        if last > 0 && stable_since.elapsed() > Duration::from_millis(500) {
            break;
        }
        assert!(
            started.elapsed() < Duration::from_secs(30),
            "the periodic flush never started uploading"
        );
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    let periodic_uploads = last;

    let ddl_base = base.clone();
    let ddl = tokio::spawn(async move {
        cypher(&ddl_base, "CREATE FULLTEXT INDEX p_id ON :P(id)", json!({})).await
    });
    // Writes go on while the DDL waits for the flush in flight.
    for round in 0..3i64 {
        let started = Instant::now();
        let (status, body) = cypher(
            &base,
            &format!("CREATE (:P {{id: {}, text: 'lexical late'}})", 1000 + round),
            json!({}),
        )
        .await;
        assert_eq!(status, 200, "a write during the DDL was refused: {body}");
        assert!(started.elapsed() < WRITER_LOCK_TIMEOUT);
    }
    tokio::time::sleep(Duration::from_millis(1000)).await;
    assert_eq!(
        gate.stalled.load(Ordering::SeqCst),
        periodic_uploads,
        "the DDL built a second flush of the rows a periodic flush was uploading"
    );
    assert!(!ddl.is_finished(), "the DDL waits for the flush in flight");

    gate.hold.store(false, Ordering::SeqCst);
    gate.released.notify_waiters();
    let (status, body) = tokio::time::timeout(Duration::from_secs(60), ddl)
        .await
        .expect("the DDL ends once the flush in flight installs")
        .unwrap();
    assert_eq!(status, 200, "{body}");
    let count = cypher_ok(&base, "MATCH (p:P) RETURN count(p) AS n", json!({})).await;
    assert_eq!(count["rows"][0]["n"], 403, "every committed row survives");
    wait_online(&base, "p_id").await;
    wait_online(&base, "p_text").await;
    let got = ids_of(
        &base,
        "CALL search.bm25({label: 'P', text_properties: ['text'], query: 'w3', k: 1000}) \
         YIELD node RETURN node.id AS id ORDER BY id",
    )
    .await;
    assert_eq!(
        got,
        (0..400)
            .filter(|id| id % 13 == 3)
            .map(i64::from)
            .collect::<Vec<_>>()
    );
}
