//! Values a release before 3.8 acknowledged at depths the 3.8 write checks
//! refuse (here 100 and 3,000 levels of lists on a node and on a
//! relationship) read back as written over HTTP, and every update of the
//! record's OTHER properties or labels is accepted, as 3.7.0 accepted it:
//! the acknowledged value rides along unchanged, through the flush, the
//! compaction and a restart, and the rows can be deleted. A new value that
//! deep is still refused at statement time.

use std::collections::BTreeMap;
use std::sync::Arc;

use axum::body::{to_bytes, Body};
use axum::http::{Request, StatusCode};
use namidb_core::id::NodeId;
use namidb_core::value::Value;
use namidb_storage::{EdgeWriteRecord, NodeWriteRecord};
use object_store::memory::InMemory;
use object_store::ObjectStore;
use tower::ServiceExt;

async fn call(app: &axum::Router, uri: &str, body: Option<String>) -> (StatusCode, String) {
    let request = Request::builder()
        .method("POST")
        .uri(uri)
        .header("content-type", "application/json")
        .body(body.map(Body::from).unwrap_or_else(Body::empty))
        .unwrap();
    let response = app.clone().oneshot(request).await.unwrap();
    let status = response.status();
    let bytes = to_bytes(response.into_body(), usize::MAX).await.unwrap();
    (status, String::from_utf8_lossy(&bytes).into_owned())
}

async fn cypher(app: &axum::Router, query: &str) -> (StatusCode, String) {
    let body = serde_json::to_string(&serde_json::json!({ "query": query })).unwrap();
    call(app, "/v0/cypher", Some(body)).await
}

async fn ok(app: &axum::Router, query: &str) -> String {
    let (status, body) = cypher(app, query).await;
    assert_eq!(
        status,
        StatusCode::OK,
        "{query}: {}",
        &body[..body.len().min(400)]
    );
    body
}

/// The stored (tagged) JSON text of `levels` lists around the string "x".
fn tagged(levels: usize) -> String {
    format!(
        r#"{}"x"{}"#,
        r#"{"$list":["#.repeat(levels),
        "]}".repeat(levels)
    )
}

/// How the HTTP API answers the same value.
fn plain(levels: usize) -> String {
    format!(r#"{}"x"{}"#, "[".repeat(levels), "]".repeat(levels))
}

async fn open(store: &Arc<dyn ObjectStore>, name: &str) -> axum::Router {
    let (_discard, paths) = namidb_storage::parse_uri(&format!("memory://{name}")).unwrap();
    let writer = namidb_storage::WriterSession::open(store.clone(), paths)
        .await
        .unwrap();
    namidb_server::build_router(namidb_server::AppState::new(writer, None, name.into()))
}

async fn check_reads(app: &axum::Router, levels: usize, stage: &str) {
    let want = plain(levels);
    let node = ok(app, "MATCH (n:A {id: 3}) RETURN n.v AS v").await;
    assert!(node.contains(&want), "{levels} {stage}: node value differs");
    let rel = ok(
        app,
        "MATCH (:A {id: 1})-[r:R]->(:A {id: 2}) RETURN r.v AS v",
    )
    .await;
    assert!(
        rel.contains(&want),
        "{levels} {stage}: relationship value differs"
    );
}

/// Run on a runtime configured as the server's (`main.rs`): statements are
/// parsed, planned and evaluated on threads with
/// [`namidb_query::STATEMENT_THREAD_STACK_BYTES`] of stack. A value read back
/// is expanded into the tree it was written as, and converting, answering and
/// dropping that tree walks it once per level on those threads.
#[test]
fn updates_of_other_properties_carry_values_an_earlier_release_acknowledged() {
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .thread_stack_size(namidb_query::STATEMENT_THREAD_STACK_BYTES)
        .enable_all()
        .build()
        .unwrap();
    // `block_on` would poll the test body on the test harness's own thread
    // (2 MiB); spawned, it runs on a worker sized like the server's.
    runtime
        .block_on(runtime.spawn(updates_carry_values()))
        .unwrap()
}

async fn updates_carry_values() {
    for levels in [40usize, 100, 3_000] {
        let name = format!("acknowledged-updates-{levels}");
        let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let (_discard, paths) = namidb_storage::parse_uri(&format!("memory://{name}")).unwrap();
        {
            // Staged as 3.7.0 staged them: no depth check.
            let mut writer = namidb_storage::WriterSession::open(store.clone(), paths.clone())
                .await
                .unwrap();
            let value = tagged(levels);
            let node = NodeWriteRecord::decode(
                format!(r#"{{"properties":{{"id":3,"k":1,"v":{value}}},"schema_version":1}}"#)
                    .as_bytes(),
            )
            .unwrap();
            writer
                .upsert_node_unchecked_for_tests(["A".to_string()], NodeId::new(), &node)
                .unwrap();
            let (a, b) = (NodeId::new(), NodeId::new());
            for (id, key) in [(a, 1), (b, 2)] {
                let end = NodeWriteRecord {
                    properties: BTreeMap::from([("id".to_string(), Value::I64(key))]),
                    schema_version: 1,
                    ..Default::default()
                };
                writer
                    .upsert_node_with_labels(["A".to_string()], id, &end)
                    .unwrap();
            }
            let edge = EdgeWriteRecord::decode(
                format!(r#"{{"properties":{{"k":1,"v":{value}}},"schema_version":1}}"#).as_bytes(),
            )
            .unwrap();
            writer.upsert_edge("R", a, b, &edge).unwrap();
            writer.commit_batch().await.unwrap();
        }

        let app = open(&store, &name).await;
        check_reads(&app, levels, "open").await;
        for query in [
            "MATCH (n:A {id: 3}) SET n.g = 1",
            "MATCH (n:A {id: 3}) SET n:Extra",
            "MATCH (n:A {id: 3}) REMOVE n.k",
            "MATCH (n:A {id: 3}) SET n += {h: 2}",
            "MERGE (n:A {id: 3}) ON MATCH SET n.m = 1",
            "MATCH (n:A {id: 3}) SET n.g = 5, n.h = 6",
            "MATCH (n:A {id: 3}) REMOVE n:Extra",
            "MATCH (n:A {id: 3}) SET n:Extra",
            "MATCH (:A {id: 1})-[r:R]->(:A {id: 2}) SET r.k2 = 1",
            "MATCH (:A)-[r:R]->(:A) SET r += {k3: 3}",
            "MATCH (:A)-[r:R]->(:A) REMOVE r.k",
        ] {
            ok(&app, query).await;
        }
        // A new value that deep is still refused before anything is staged.
        let (status, body) = cypher(
            &app,
            "MATCH (n:A {id: 3}) SET n.w = reduce(acc = [], i IN range(1, 40) | [acc])",
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
        check_reads(&app, levels, "updated").await;
        let other = ok(
            &app,
            "MATCH (n:A {id: 3}) RETURN n.g AS g, n.h AS h, n.m AS m, n.k AS k, \
             'Extra' IN labels(n) AS extra",
        )
        .await;
        assert!(
            other.contains(r#""g":5"#)
                && other.contains(r#""h":6"#)
                && other.contains(r#""m":1"#)
                && other.contains(r#""k":null"#)
                && other.contains(r#""extra":true"#),
            "{other}"
        );
        let rel = ok(
            &app,
            "MATCH (:A)-[r:R]->(:A) RETURN r.k AS k, r.k2 AS k2, r.k3 AS k3",
        )
        .await;
        assert!(
            rel.contains(r#""k":null"#) && rel.contains(r#""k2":1"#) && rel.contains(r#""k3":3"#),
            "{rel}"
        );

        let (status, body) = call(&app, "/v0/admin/flush", None).await;
        assert_eq!(status, StatusCode::OK, "{levels}: flush: {body}");
        check_reads(&app, levels, "flushed").await;
        ok(&app, "MATCH (n:A {id: 3}) SET n.g = 7").await;
        let (status, body) = call(&app, "/v0/admin/flush", None).await;
        assert_eq!(status, StatusCode::OK, "{levels}: second flush: {body}");
        let (status, body) = call(&app, "/v0/admin/compact", None).await;
        assert_eq!(status, StatusCode::OK, "{levels}: compaction: {body}");
        check_reads(&app, levels, "compacted").await;
        drop(app);

        let app = open(&store, &name).await;
        check_reads(&app, levels, "restarted").await;
        ok(&app, "MATCH (:A)-[r:R]->(:A) DELETE r").await;
        ok(&app, "MATCH (n:A {id: 3}) DETACH DELETE n").await;
        let (status, body) = call(&app, "/v0/admin/flush", None).await;
        assert_eq!(
            status,
            StatusCode::OK,
            "{levels}: flush after delete: {body}"
        );
        let count = ok(&app, "MATCH (n:A) RETURN count(n) AS c").await;
        assert!(count.contains(r#""c":2"#), "{count}");
        let rels = ok(&app, "MATCH (:A)-[r:R]->(:A) RETURN count(r) AS c").await;
        assert!(rels.contains(r#""c":0"#), "{rels}");
    }
}

/// Values past the property page limits that 3.7.0 acknowledged (more
/// than 1,000,000 elements, a string past 64 MiB, a Map key past 1,024
/// bytes): updates of the node's other properties and labels are accepted
/// over HTTP (whose auto-commit statements stage through a concurrent-write
/// fork), the values read back unchanged through the flush, the compaction
/// and a restart, and a new value past a limit is still refused.
#[test]
fn updates_of_nodes_holding_values_past_the_page_limits_are_accepted() {
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .thread_stack_size(namidb_query::STATEMENT_THREAD_STACK_BYTES)
        .enable_all()
        .build()
        .unwrap();
    runtime
        .block_on(runtime.spawn(updates_carry_large_values()))
        .unwrap()
}

async fn updates_carry_large_values() {
    const ELEMENTS: i64 = 1_000_001;
    const BYTES: usize = 64 * 1024 * 1024 + 1;
    const KEY: usize = 1_025;
    let name = "acknowledged-large-updates";
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let (_discard, paths) = namidb_storage::parse_uri(&format!("memory://{name}")).unwrap();
    {
        let mut writer = namidb_storage::WriterSession::open(store.clone(), paths.clone())
            .await
            .unwrap();
        let values = [
            (1, Value::List((0..ELEMENTS).map(Value::I64).collect())),
            (2, Value::Str("x".repeat(BYTES))),
            (
                3,
                Value::Map(BTreeMap::from([("k".repeat(KEY), Value::I64(1))])),
            ),
        ];
        for (id, value) in values {
            let record = NodeWriteRecord {
                properties: BTreeMap::from([
                    ("id".to_string(), Value::I64(id)),
                    ("k".to_string(), Value::I64(1)),
                    ("v".to_string(), value),
                ]),
                schema_version: 1,
                ..Default::default()
            };
            // Staged as 3.7.0 staged them: no page limits.
            writer
                .upsert_node_unchecked_for_tests(["B".to_string()], NodeId::new(), &record)
                .unwrap();
        }
        writer.commit_batch().await.unwrap();
    }
    async fn check(app: &axum::Router, stage: &str) {
        let body = ok(
            app,
            "MATCH (n:B) RETURN n.id AS id, CASE n.id WHEN 3 THEN size(keys(n.v)[0]) \
             ELSE size(n.v) END AS s ORDER BY id",
        )
        .await;
        let want = format!(
            r#""rows":[{{"id":1,"s":{ELEMENTS}}},{{"id":2,"s":{BYTES}}},{{"id":3,"s":{KEY}}}]"#
        );
        assert!(body.contains(&want), "{stage}: {body}");
    }
    let app = open(&store, name).await;
    check(&app, "open").await;
    for query in [
        "MATCH (n:B) SET n.g = 1",
        "MATCH (n:B) SET n:Extra",
        "MATCH (n:B) REMOVE n.k",
        "MATCH (n:B) SET n += {h: 2}",
        "MATCH (n:B {id: 2}) SET n.g = 5, n.h = 6",
        "MATCH (n:B) REMOVE n:Extra",
    ] {
        ok(&app, query).await;
    }
    for query in [
        &"MATCH (n:B {id: 1}) SET n.w = range(1, 1000001)".to_string(),
        &format!(
            "MATCH (n:B {{id: 1}}) SET n.w = {{`{}`: 1}}",
            "k".repeat(KEY)
        ),
    ] {
        let (status, body) = cypher(&app, query).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{}: {body}", &query[..60]);
    }
    let other = ok(
        &app,
        "MATCH (n:B) RETURN n.id AS id, n.g AS g, n.h AS h, n.k AS k, \
         'Extra' IN labels(n) AS extra ORDER BY id",
    )
    .await;
    assert!(
        other.contains(r#"{"extra":false,"g":1,"h":2,"id":1,"k":null}"#)
            && other.contains(r#"{"extra":false,"g":5,"h":6,"id":2,"k":null}"#),
        "{other}"
    );
    check(&app, "updated").await;
    let (status, body) = call(&app, "/v0/admin/flush", None).await;
    assert_eq!(status, StatusCode::OK, "flush: {body}");
    ok(&app, "MATCH (n:B) SET n.g = 7").await;
    let (status, body) = call(&app, "/v0/admin/flush", None).await;
    assert_eq!(status, StatusCode::OK, "second flush: {body}");
    let (status, body) = call(&app, "/v0/admin/compact", None).await;
    assert_eq!(status, StatusCode::OK, "compaction: {body}");
    check(&app, "compacted").await;
    drop(app);
    let app = open(&store, name).await;
    check(&app, "restarted").await;
    ok(&app, "MATCH (n:B) SET n.g = 8").await;
    ok(&app, "MATCH (n:B) DETACH DELETE n").await;
    let (status, body) = call(&app, "/v0/admin/flush", None).await;
    assert_eq!(status, StatusCode::OK, "flush after delete: {body}");
    let count = ok(&app, "MATCH (n:B) RETURN count(n) AS c").await;
    assert!(count.contains(r#""c":0"#), "{count}");
}
