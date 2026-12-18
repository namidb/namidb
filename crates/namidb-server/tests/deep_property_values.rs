//! A node property value nested deeper than the node property pages keep (32
//! levels of lists or maps) is refused with a 400 before anything is staged,
//! however it is built: a literal, an HTTP parameter, `reduce`, a list
//! comprehension, `collect`, `SET` or `MERGE ... ON CREATE SET`. 3.7.0
//! acknowledged such writes; from 33 levels every flush then failed, and from
//! about 62 levels every read of the namespace failed too, also after a
//! restart, and the node could not be deleted. Relationship values keep what
//! 3.7.0 stored and read back: up to 62 levels (58 for a further relationship
//! of the same type between the same two nodes); one level more is refused.
//! Here every acknowledged write flushes, compacts and reads back, also after
//! a restart.

use std::sync::Arc;

use axum::body::{to_bytes, Body};
use axum::http::{Request, StatusCode};
use object_store::memory::InMemory;
use object_store::ObjectStore;
use serde_json::{json, Value};
use tower::ServiceExt;

async fn send(app: &axum::Router, query: &str, params: Value) -> (StatusCode, Value) {
    let body = serde_json::to_vec(&json!({ "query": query, "params": params })).unwrap();
    let request = Request::builder()
        .method("POST")
        .uri("/v0/cypher")
        .header("content-type", "application/json")
        .header("content-length", body.len().to_string())
        .body(Body::from(body))
        .unwrap();
    let response = app.clone().oneshot(request).await.unwrap();
    let status = response.status();
    let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
    let json = serde_json::from_slice(&body)
        .unwrap_or_else(|_| Value::String(String::from_utf8_lossy(&body).into()));
    (status, json)
}

async fn flush(app: &axum::Router) -> (StatusCode, String) {
    let request = Request::builder()
        .method("POST")
        .uri("/v0/admin/flush")
        .body(Body::empty())
        .unwrap();
    let response = app.clone().oneshot(request).await.unwrap();
    let status = response.status();
    let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
    (status, String::from_utf8_lossy(&body).into_owned())
}

async fn open(store: &Arc<dyn ObjectStore>, name: &str) -> axum::Router {
    let (_discard, paths) = namidb_storage::parse_uri(&format!("memory://{name}")).unwrap();
    let writer = namidb_storage::WriterSession::open(store.clone(), paths)
        .await
        .unwrap();
    namidb_server::build_router(namidb_server::AppState::new(writer, None, name.into()))
}

/// A list nested `depth` levels: `[[...[]...]]` with the innermost empty
/// list at depth `depth`.
fn nested_json(depth: usize) -> Value {
    let mut value = json!([]);
    for _ in 0..depth {
        value = json!([value]);
    }
    value
}

fn reduce_list(depth: usize) -> String {
    format!("reduce(acc = [], i IN range(1, {depth}) | [acc])")
}

fn reduce_map(depth: usize) -> String {
    format!("reduce(acc = {{}}, i IN range(1, {depth}) | {{a: acc}})")
}

async fn count(app: &axum::Router, query: &str) -> i64 {
    let (status, body) = send(app, query, json!({})).await;
    assert_eq!(status, StatusCode::OK, "{query}: {body}");
    body["rows"][0]["c"]
        .as_i64()
        .unwrap_or_else(|| panic!("{query}: {body}"))
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn values_deeper_than_the_storage_keeps_are_refused_and_the_rest_flushes() {
    let name = "deep-property-values";
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let app = open(&store, name).await;
    let (status, body) = send(
        &app,
        "CREATE (:Q {k: 0})-[:R {k: 0}]->(:Q {k: 1})",
        json!({}),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");

    let mut refused = Vec::new();
    for depth in [33usize, 62, 64] {
        refused.push((
            format!("CREATE (:P {{p: {}}})", reduce_list(depth)),
            json!({}),
        ));
        refused.push((
            format!("CREATE (:P {{p: {}}})", reduce_map(depth)),
            json!({}),
        ));
        refused.push((
            "CREATE (:P {p: $v})".to_string(),
            json!({ "v": nested_json(depth) }),
        ));
        refused.push((
            format!("CREATE (n:P) SET n.p = {}", reduce_list(depth)),
            json!({}),
        ));
        refused.push((
            format!(
                "MERGE (n:P {{k: 'm{depth}'}}) ON CREATE SET n.p = {}",
                reduce_list(depth)
            ),
            json!({}),
        ));
        refused.push((
            format!("CREATE (:P {{p: [x IN [1] | {}]}})", reduce_list(depth - 1)),
            json!({}),
        ));
        refused.push((
            format!(
                "UNWIND [1, 2] AS i WITH collect({}) AS c CREATE (:P {{p: c}})",
                reduce_list(depth - 1)
            ),
            json!({}),
        ));
        if depth > 62 {
            refused.push((
                "MATCH (a:Q {k: 0}), (b:Q {k: 1}) CREATE (a)-[:R {p: $v}]->(b)".to_string(),
                json!({ "v": nested_json(depth) }),
            ));
            refused.push((
                format!("MATCH (:Q)-[r:R]->(:Q) SET r.p = {}", reduce_list(depth)),
                json!({}),
            ));
        }
    }
    for (query, params) in &refused {
        let (status, body) = send(&app, query, params.clone()).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{query}: {body}");
        assert_eq!(body["code"], "eval_error", "{query}: {body}");
    }
    // Nothing of a refused statement was staged.
    assert_eq!(count(&app, "MATCH (n:P) RETURN count(n) AS c").await, 0);
    assert_eq!(
        count(
            &app,
            "MATCH (:Q)-[r:R]->(:Q) WHERE r.p IS NOT NULL RETURN count(r) AS c"
        )
        .await,
        0
    );

    // 32 levels are stored, also as a parameter, on a relationship and on a
    // second relationship of the same pair.
    for query in [
        format!("CREATE (:P {{k: 'l', p: {}}})", reduce_list(32)),
        format!("CREATE (:P {{k: 'm', p: {}}})", reduce_map(32)),
        format!("MATCH (:Q)-[r:R]->(:Q) SET r.p = {}", reduce_list(32)),
        format!(
            "MATCH (a:Q {{k: 0}}), (b:Q {{k: 1}}) CREATE (a)-[:R {{p: {}}}]->(b)",
            reduce_list(32)
        ),
    ] {
        let (status, body) = send(&app, &query, json!({})).await;
        assert_eq!(status, StatusCode::OK, "{query}: {body}");
    }
    let (status, body) = send(
        &app,
        "CREATE (:P {k: 'param', p: $v})",
        json!({ "v": nested_json(32) }),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");

    let (status, body) = flush(&app).await;
    assert!(status.is_success(), "flush: {status} {body}");
    assert_eq!(count(&app, "MATCH (n:P) RETURN count(n) AS c").await, 3);
    assert_eq!(
        count(&app, "MATCH (:Q)-[r:R]->(:Q) RETURN count(r) AS c").await,
        2
    );
    let (status, body) = send(
        &app,
        "MATCH (n:P {k: 'param'}) RETURN n.p = $v AS same",
        json!({ "v": nested_json(32) }),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["rows"][0]["same"], true, "{body}");
    drop(app);

    // A restart reads the same.
    let app = open(&store, name).await;
    assert_eq!(count(&app, "MATCH (n:P) RETURN count(n) AS c").await, 3);
    assert_eq!(
        count(&app, "MATCH (:Q)-[r:R]->(:Q) RETURN count(r) AS c").await,
        2
    );
    let (status, body) = send(&app, "MATCH (n:P) DETACH DELETE n", json!({})).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let (status, body) = flush(&app).await;
    assert!(status.is_success(), "flush: {status} {body}");
    assert_eq!(count(&app, "MATCH (n:P) RETURN count(n) AS c").await, 0);
}

async fn compact(app: &axum::Router) -> (StatusCode, String) {
    let request = Request::builder()
        .method("POST")
        .uri("/v0/admin/compact")
        .body(Body::empty())
        .unwrap();
    let response = app.clone().oneshot(request).await.unwrap();
    let status = response.status();
    let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
    (status, String::from_utf8_lossy(&body).into_owned())
}

/// `levels` lists around one string: `[[...['x']...]]`.
fn lists_around_x(levels: usize) -> Value {
    let mut value = json!("x");
    for _ in 0..levels {
        value = json!([value]);
    }
    value
}

fn reduce_lists_around_x(levels: usize) -> String {
    format!("reduce(acc = 'x', i IN range(1, {levels}) | [acc])")
}

fn reduce_maps_around_x(levels: usize) -> String {
    format!("reduce(acc = 'x', i IN range(1, {levels}) | {{a: acc}})")
}

/// 3.7.0 wrote, flushed, compacted, reopened and read back relationship
/// values 62 levels deep (58 for a second relationship of one type between
/// the same nodes) and failed every flush and read one level deeper. 3.8.0
/// keeps exactly that: the deepest value is stored and read back equal
/// through flush, compaction and a restart, and one more level is refused
/// with nothing staged.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn relationship_values_keep_the_depth_3_7_stored() {
    let name = "deep-relationship-values";
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let app = open(&store, name).await;
    let (status, body) = send(
        &app,
        "CREATE (:Q {k: 0}), (:Q {k: 1}), (:Q {k: 2}), (:Q {k: 3}), (:Q {k: 4}), (:Q {k: 5})",
        json!({}),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");

    let accepted = [
        format!(
            "MATCH (a:Q {{k: 0}}), (b:Q {{k: 1}}) CREATE (a)-[:R {{t: 'list', p: {}}}]->(b)",
            reduce_lists_around_x(62)
        ),
        format!(
            "MATCH (a:Q {{k: 1}}), (b:Q {{k: 2}}) CREATE (a)-[:R {{t: 'map', p: {}}}]->(b)",
            reduce_maps_around_x(62)
        ),
        "MATCH (a:Q {k: 2}), (b:Q {k: 3}) CREATE (a)-[:R {t: 'param', p: $v}]->(b)".to_string(),
        format!(
            "MATCH (a:Q {{k: 3}}), (b:Q {{k: 4}}) CREATE (a)-[r:R {{t: 'set'}}]->(b) SET r.p = {}",
            reduce_lists_around_x(62)
        ),
        // A second relationship of one type between the same nodes.
        "MATCH (a:Q {k: 4}), (b:Q {k: 5}) CREATE (a)-[:R {t: 'first'}]->(b)".to_string(),
        format!(
            "MATCH (a:Q {{k: 4}}), (b:Q {{k: 5}}) CREATE (a)-[:R {{t: 'parallel', p: {}}}]->(b)",
            reduce_lists_around_x(58)
        ),
    ];
    for query in &accepted {
        let (status, body) = send(&app, query, json!({ "v": lists_around_x(62) })).await;
        assert_eq!(status, StatusCode::OK, "{query}: {body}");
    }
    let refused = [
        format!(
            "MATCH (a:Q {{k: 0}}), (b:Q {{k: 2}}) CREATE (a)-[:R {{p: {}}}]->(b)",
            reduce_lists_around_x(63)
        ),
        format!(
            "MATCH (a:Q {{k: 0}}), (b:Q {{k: 2}}) CREATE (a)-[:R {{p: {}}}]->(b)",
            reduce_maps_around_x(63)
        ),
        "MATCH (a:Q {k: 0}), (b:Q {k: 2}) CREATE (a)-[:R {p: $v63}]->(b)".to_string(),
        format!(
            "MATCH (:Q {{k: 0}})-[r:R]->(:Q {{k: 1}}) SET r.p = {}",
            reduce_lists_around_x(63)
        ),
        format!(
            "MATCH (a:Q {{k: 4}}), (b:Q {{k: 5}}) CREATE (a)-[:R {{p: {}}}]->(b)",
            reduce_lists_around_x(59)
        ),
        // An empty list counts as a level, as it did in 3.7.0's rows.
        format!(
            "MATCH (a:Q {{k: 0}}), (b:Q {{k: 2}}) CREATE (a)-[:R {{p: {}}}]->(b)",
            reduce_list(62)
        ),
    ];
    for query in &refused {
        let (status, body) = send(&app, query, json!({ "v63": lists_around_x(63) })).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{query}: {body}");
        assert_eq!(body["code"], "eval_error", "{query}: {body}");
        assert!(body.to_string().contains("levels deep"), "{query}: {body}");
    }

    let expect = |app: axum::Router, when: &'static str| async move {
        assert_eq!(
            count(&app, "MATCH (:Q)-[r:R]->(:Q) RETURN count(r) AS c").await,
            6,
            "{when}"
        );
        for (t, levels, maps) in [
            ("list", 62, false),
            ("map", 62, true),
            ("param", 62, false),
            ("set", 62, false),
            ("parallel", 58, false),
        ] {
            let (status, body) = send(
                &app,
                "MATCH (:Q)-[r:R {t: $t}]->(:Q) RETURN r.p AS p",
                json!({ "t": t }),
            )
            .await;
            assert_eq!(status, StatusCode::OK, "{when} {t}: {body}");
            let mut want = json!("x");
            for _ in 0..levels {
                want = if maps {
                    json!({ "a": want })
                } else {
                    json!([want])
                };
            }
            assert_eq!(body["rows"][0]["p"], want, "{when} {t}");
        }
    };
    expect(app.clone(), "before the flush").await;
    let (status, body) = flush(&app).await;
    assert!(status.is_success(), "flush: {status} {body}");
    expect(app.clone(), "after the flush").await;
    // A second SST, then a merge of both.
    let (status, body) = send(&app, "CREATE (:Other {k: 1})", json!({})).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let (status, body) = flush(&app).await;
    assert!(status.is_success(), "flush: {status} {body}");
    let (status, body) = compact(&app).await;
    assert!(status.is_success(), "compact: {status} {body}");
    expect(app.clone(), "after the compaction").await;
    drop(app);
    let app = open(&store, name).await;
    expect(app.clone(), "after a restart").await;
    let (status, body) = flush(&app).await;
    assert!(
        status.is_success(),
        "flush after the restart: {status} {body}"
    );
}
