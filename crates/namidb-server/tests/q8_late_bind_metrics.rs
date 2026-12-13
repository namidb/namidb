//! 3.8 (Q8) over HTTP: LDBC Interactive 7's liker is bound as an id-only
//! stub below the grouping and its message with `id` only, both are
//! hydrated where the statement reads them (the rows the final top-k ranks,
//! the rows it returns), the answer is the plain one, EXPLAIN names the late
//! bindings, and the counters are exported on `/v0/metrics`. Single-test
//! binary: the counters are process totals.

use axum::body::{to_bytes, Body};
use axum::http::{Request, StatusCode};
use tower::ServiceExt;

async fn call(app: &axum::Router, method: &str, uri: &str, body: Body) -> (StatusCode, String) {
    let response = app
        .clone()
        .oneshot(
            Request::builder()
                .method(method)
                .uri(uri)
                .header("content-type", "application/json")
                .body(body)
                .unwrap(),
        )
        .await
        .unwrap();
    let status = response.status();
    let bytes = to_bytes(response.into_body(), usize::MAX).await.unwrap();
    (status, String::from_utf8(bytes.to_vec()).unwrap())
}

async fn ok(app: &axum::Router, query: &str, params: serde_json::Value) -> serde_json::Value {
    let body = serde_json::json!({ "query": query, "params": params }).to_string();
    let (status, text) = call(app, "POST", "/v0/cypher", Body::from(body)).await;
    let out = serde_json::from_str(&text).unwrap_or(serde_json::json!({ "raw": text }));
    assert_eq!(status, StatusCode::OK, "`{query}`: {out}");
    out
}

async fn metrics(app: &axum::Router) -> String {
    let (status, text) = call(app, "GET", "/v0/metrics", Body::empty()).await;
    assert_eq!(status, StatusCode::OK);
    text
}

fn sample(text: &str, series: &str) -> u64 {
    text.lines()
        .find_map(|line| line.strip_prefix(series)?.strip_prefix(' '))
        .unwrap_or_else(|| panic!("no series {series}"))
        .parse::<f64>()
        .unwrap() as u64
}

const HYDRATIONS: &str = "namidb_late_bind_total{event=\"hydrations\"}";
const NODES: &str = "namidb_late_bind_total{event=\"nodes\"}";

const IC7: &str = "MATCH (person:Person {id: $personId})<-[:HAS_CREATOR]-(message:Message)<-[like:LIKES]-(liker:Person) \
     WITH liker, message, like.creationDate AS likeTime, person \
     ORDER BY likeTime DESC, toInteger(message.id) ASC \
     WITH liker, head(collect({msg: message, likeTime: likeTime})) AS latestLike, person \
     RETURN liker.id AS personId, liker.firstName AS personFirstName, \
            latestLike.likeTime AS likeCreationDate, latestLike.msg.id AS commentOrPostId, \
            coalesce(latestLike.msg.content, latestLike.msg.imageFile) AS commentOrPostContent, \
            not((liker)-[:KNOWS]-(person)) AS isNew \
     ORDER BY likeCreationDate DESC, toInteger(personId) ASC LIMIT 2";

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn ldbc_ic7_binds_late_and_answers_the_same() {
    let (store, paths) = namidb_storage::parse_uri("memory://q8-late").unwrap();
    let writer = namidb_storage::WriterSession::open(store, paths)
        .await
        .unwrap();
    let state = namidb_server::AppState::new(writer, None, "q8-late".into());
    let app = namidb_server::build_router(state);

    // Person 0 wrote messages 10 (content) and 11 (an image). Persons 1-4
    // like them: 1 likes 10 at t=5 and 11 at t=7, 2 likes 10 at t=6, 3
    // likes 11 at t=7, 4 likes 10 at t=1. 1 knows 0.
    ok(
        &app,
        "UNWIND range(0, 4) AS i CREATE (:Person {id: i, firstName: 'p' + toString(i)})",
        serde_json::json!({}),
    )
    .await;
    ok(
        &app,
        "MATCH (p:Person {id: 0}) CREATE (p)<-[:HAS_CREATOR]-(:Message {id: 10, content: 'hello', creationDate: 0}), \
         (p)<-[:HAS_CREATOR]-(:Message {id: 11, imageFile: 'a.png', creationDate: 0})",
        serde_json::json!({}),
    )
    .await;
    ok(
        &app,
        "UNWIND [[1, 10, 5], [1, 11, 7], [2, 10, 6], [3, 11, 7], [4, 10, 1]] AS e \
         MATCH (p:Person {id: e[0]}) MATCH (m:Message {id: e[1]}) \
         CREATE (p)-[:LIKES {creationDate: e[2]}]->(m)",
        serde_json::json!({}),
    )
    .await;
    ok(
        &app,
        "MATCH (a:Person {id: 1}), (b:Person {id: 0}) CREATE (a)-[:KNOWS]->(b)",
        serde_json::json!({}),
    )
    .await;
    let (status, text) = call(&app, "POST", "/v0/admin/flush", Body::empty()).await;
    assert_eq!(status, StatusCode::OK, "{text}");

    let text = metrics(&app).await;
    assert!(text.contains("# TYPE namidb_late_bind_total counter"));
    for event in ["hydrations", "nodes", "rows", "pruned", "fallbacks"] {
        sample(
            &text,
            &format!("namidb_late_bind_total{{event=\"{event}\"}}"),
        );
    }

    let explain = ok(
        &app,
        &format!("EXPLAIN {IC7}"),
        serde_json::json!({"personId": 0}),
    )
    .await;
    let explain = explain.to_string();
    assert!(
        explain.contains("# late binding: liker bound as an id-only stub below TopN"),
        "{explain}"
    );
    assert!(
        explain.contains(
            "# late binding: message bound with id below TopN, hydrated above it (all properties)"
        ),
        "{explain}"
    );

    let before = metrics(&app).await;
    let out = ok(&app, IC7, serde_json::json!({"personId": 0})).await;
    assert_eq!(
        out["rows"],
        serde_json::json!([
            {"personId": 1, "personFirstName": "p1", "likeCreationDate": 7,
             "commentOrPostId": 11, "commentOrPostContent": "a.png", "isNew": false},
            {"personId": 3, "personFirstName": "p3", "likeCreationDate": 7,
             "commentOrPostId": 11, "commentOrPostContent": "a.png", "isNew": true}
        ]),
        "{out}"
    );
    let after = metrics(&app).await;
    assert_eq!(sample(&after, HYDRATIONS) - sample(&before, HYDRATIONS), 2);
    // At most the four likers' groups and the two returned messages (one
    // distinct): the likers are not hydrated per like.
    assert!(sample(&after, NODES) - sample(&before, NODES) <= 5);
}
