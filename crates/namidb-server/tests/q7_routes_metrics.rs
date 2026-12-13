//! 3.8 (Q7) over HTTP: LDBC Interactive 10's comprehension over a collected
//! list is answered by the batched list route, the collected posts are
//! bound by identity (not hydrated), Interactive 5's OPTIONAL chain with a
//! list test is walked with the late proof, the answers are the expected
//! ones, and the counters are exported on `/v0/metrics`. Single-test binary:
//! the counters are process totals.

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

async fn cypher(
    app: &axum::Router,
    query: &str,
    params: serde_json::Value,
) -> (StatusCode, serde_json::Value) {
    let body = serde_json::json!({ "query": query, "params": params }).to_string();
    let (status, text) = call(app, "POST", "/v0/cypher", Body::from(body)).await;
    (
        status,
        serde_json::from_str(&text).unwrap_or(serde_json::json!({ "raw": text })),
    )
}

async fn ok(app: &axum::Router, query: &str, params: serde_json::Value) -> serde_json::Value {
    let (status, out) = cypher(app, query, params).await;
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

const ROWS: &str = "namidb_batched_list_total{event=\"rows\"}";
const WINDOWS: &str = "namidb_batched_list_total{event=\"windows\"}";
const FALLBACK: &str = "namidb_batched_list_total{event=\"fallback\"}";
const LATE: &str = "namidb_id_chain_late_proof_total";
const HYDRATED: &str = "namidb_expand_hydrated_nodes_total";

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn ldbc_ic10_and_ic5_tails_take_the_q7_routes() {
    let (store, paths) = namidb_storage::parse_uri("memory://q7-routes").unwrap();
    let writer = namidb_storage::WriterSession::open(store, paths)
        .await
        .unwrap();
    let state = namidb_server::AppState::new(writer, None, "q7-routes".into());
    let app = namidb_server::build_router(state);

    // Person 0 knows 1, 2, 3. Person p has p posts (ids 10p + k); tags 100
    // and 101; person 0 is interested in tag 100; a post is tagged 100 when
    // k is even, 101 otherwise. Forum 50 contains every post of 1 and 2,
    // forum 51 those of 3; 1 and 3 are members of 50, 2 of 51.
    ok(
        &app,
        "UNWIND range(0, 3) AS i CREATE (:Person {id: i})",
        serde_json::json!({}),
    )
    .await;
    ok(
        &app,
        "UNWIND [[0, 1], [0, 2], [0, 3]] AS e MATCH (a:Person {id: e[0]}) \
         MATCH (b:Person {id: e[1]}) CREATE (a)-[:KNOWS]->(b)",
        serde_json::json!({}),
    )
    .await;
    ok(
        &app,
        "CREATE (:Tag {id: 100}), (:Tag {id: 101})",
        serde_json::json!({}),
    )
    .await;
    ok(
        &app,
        "MATCH (p:Person) WHERE p.id > 0 UNWIND range(1, p.id) AS k \
         MATCH (t:Tag {id: 100 + k % 2}) \
         CREATE (p)<-[:HAS_CREATOR]-(:Post {id: 10 * p.id + k, content: 'x'})-[:HAS_TAG]->(t)",
        serde_json::json!({}),
    )
    .await;
    ok(
        &app,
        "MATCH (p:Person {id: 0}), (t:Tag {id: 100}) CREATE (p)-[:HAS_INTEREST]->(t)",
        serde_json::json!({}),
    )
    .await;
    ok(
        &app,
        "CREATE (:Forum {id: 50, title: 'f50'}), (:Forum {id: 51, title: 'f51'})",
        serde_json::json!({}),
    )
    .await;
    ok(
        &app,
        "MATCH (p:Person)<-[:HAS_CREATOR]-(m:Post) WHERE p.id > 0 \
         MATCH (f:Forum {id: CASE WHEN p.id = 3 THEN 51 ELSE 50 END}) \
         CREATE (f)-[:CONTAINER_OF]->(m)",
        serde_json::json!({}),
    )
    .await;
    ok(
        &app,
        "UNWIND [[50, 1], [50, 3], [51, 2]] AS e MATCH (f:Forum {id: e[0]}) \
         MATCH (p:Person {id: e[1]}) CREATE (f)-[:HAS_MEMBER {joinDate: 5}]->(p)",
        serde_json::json!({}),
    )
    .await;
    let (status, text) = call(&app, "POST", "/v0/admin/flush", Body::empty()).await;
    assert_eq!(status, StatusCode::OK, "{text}");

    let text = metrics(&app).await;
    for series in [ROWS, WINDOWS, FALLBACK, LATE] {
        sample(&text, series);
    }
    assert!(text.contains("# TYPE namidb_batched_list_total counter"));
    assert!(text.contains("# TYPE namidb_id_chain_late_proof_total counter"));

    // Interactive 10's tail: posts collected per friend, the comprehension
    // counts those with a tag person 0 is interested in.
    let before = metrics(&app).await;
    let out = ok(
        &app,
        "MATCH (person:Person {id: 0})-[:KNOWS]-(friend) \
         OPTIONAL MATCH (friend)<-[:HAS_CREATOR]-(post:Post) \
         WITH friend, collect(post) AS posts, person \
         WITH friend, size(posts) AS postCount, \
              size([p IN posts WHERE (p)-[:HAS_TAG]->()<-[:HAS_INTEREST]-(person)]) AS commonPostCount \
         RETURN friend.id AS id, postCount, commonPostCount ORDER BY id",
        serde_json::json!({}),
    )
    .await;
    assert_eq!(
        out["rows"],
        serde_json::json!([
            {"id": 1, "postCount": 1, "commonPostCount": 0},
            {"id": 2, "postCount": 2, "commonPostCount": 1},
            {"id": 3, "postCount": 3, "commonPostCount": 1}
        ]),
        "{out}"
    );
    let after = metrics(&app).await;
    assert_eq!(sample(&after, ROWS) - sample(&before, ROWS), 3);
    assert_eq!(sample(&after, WINDOWS) - sample(&before, WINDOWS), 1);
    assert_eq!(sample(&after, FALLBACK), sample(&before, FALLBACK));
    // Three friends hydrated (for friend.id); none of the six posts.
    assert_eq!(sample(&after, HYDRATED) - sample(&before, HYDRATED), 3);

    // Interactive 5's tail: posts per forum created by a member friend.
    let before = metrics(&app).await;
    let out = ok(
        &app,
        "MATCH (person:Person {id: 0})-[:KNOWS]-(friend) \
         MATCH (friend)<-[m:HAS_MEMBER]-(forum) WHERE m.joinDate > 1 \
         WITH forum, collect(friend) AS friends \
         OPTIONAL MATCH (friend)<-[:HAS_CREATOR]-(post)<-[:CONTAINER_OF]-(forum) \
         WHERE friend IN friends \
         WITH forum, count(post) AS postCount \
         RETURN forum.title AS forumName, postCount ORDER BY postCount DESC, forumName",
        serde_json::json!({}),
    )
    .await;
    // Forum 50: members 1 and 3, posts of 1 (one); forum 51: member 2, no
    // post of 2 in it.
    assert_eq!(
        out["rows"],
        serde_json::json!([
            {"forumName": "f50", "postCount": 1},
            {"forumName": "f51", "postCount": 0}
        ]),
        "{out}"
    );
    let after = metrics(&app).await;
    assert!(
        sample(&after, LATE) > sample(&before, LATE),
        "no late proof"
    );
}
