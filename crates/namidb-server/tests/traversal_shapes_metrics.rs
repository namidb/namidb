//! 3.8 (Q6) over HTTP: LDBC Interactive 11's and 10's friend stages take the
//! distinct-endpoint routes (a Filter between the DISTINCT and the
//! variable-length hop; a chain of hops, an anti-join and a computed-alias
//! filter over an exact length of two), the answers are the expected ones,
//! the tolerant pushed copy shows in EXPLAIN, and the counters are exported
//! on `/v0/metrics`. Single-test binary: the counters are process totals.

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

const FILTERED: &str = "namidb_endpoint_distinct_total{route=\"bfs_filtered\"}";
const EXACT2: &str = "namidb_endpoint_distinct_total{route=\"chain_exact2\"}";
const COPIES: &str = "namidb_pushdown_computed_copies_total";

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn ldbc_friend_stages_take_the_distinct_endpoint_routes() {
    let (store, paths) = namidb_storage::parse_uri("memory://traversal-shapes").unwrap();
    let writer = namidb_storage::WriterSession::open(store, paths)
        .await
        .unwrap();
    let state = namidb_server::AppState::new(writer, None, "traversal-shapes".into());
    let app = namidb_server::build_router(state);

    // A person 0 with friends 1..=4 (1 and 2 know each other, 4 knows 13
    // twice), friends of friends 10..=13; even ids live in city A, odd ones
    // in B. Birthdays (1970): 0-4 on June 1, 10 on November 25, 11 on
    // November 10, 12 on December 5, 13 on January 3.
    ok(
        &app,
        "UNWIND [[0, 13046400000], [1, 13046400000], [2, 13046400000], [3, 13046400000], \
         [4, 13046400000], [10, 28339200000], [11, 27043200000], [12, 29203200000], \
         [13, 172800000]] AS p CREATE (:Person {id: p[0], birthday: p[1]})",
        serde_json::json!({}),
    )
    .await;
    ok(
        &app,
        "UNWIND [[0, 1], [0, 2], [0, 3], [0, 4], [1, 2], [1, 10], [2, 10], [2, 11], [3, 12], \
         [4, 13], [4, 13]] AS e \
         MATCH (a:Person {id: e[0]}) MATCH (b:Person {id: e[1]}) CREATE (a)-[:KNOWS]->(b)",
        serde_json::json!({}),
    )
    .await;
    ok(
        &app,
        "CREATE (:City {name: 'A'}), (:City {name: 'B'})",
        serde_json::json!({}),
    )
    .await;
    ok(
        &app,
        "MATCH (p:Person), (c:City) WHERE (p.id % 2 = 0) = (c.name = 'A') \
         CREATE (p)-[:IS_LOCATED_IN]->(c)",
        serde_json::json!({}),
    )
    .await;
    let (status, text) = call(&app, "POST", "/v0/admin/flush", Body::empty()).await;
    assert_eq!(status, StatusCode::OK, "{text}");

    let text = metrics(&app).await;
    for series in [FILTERED, EXACT2, COPIES] {
        sample(&text, series);
    }
    assert!(text.contains("# TYPE namidb_endpoint_distinct_total counter"));
    assert!(text.contains("# TYPE namidb_pushdown_computed_copies_total counter"));

    // Interactive 11's friend stage.
    let before = metrics(&app).await;
    let out = ok(
        &app,
        "MATCH (person:Person {id: $personId})-[:KNOWS*1..2]-(friend:Person) \
         WHERE NOT (person = friend) WITH DISTINCT friend \
         RETURN friend.id AS id ORDER BY id",
        serde_json::json!({ "personId": 0 }),
    )
    .await;
    let after = metrics(&app).await;
    let ids: Vec<i64> = out["rows"]
        .as_array()
        .unwrap()
        .iter()
        .map(|r| r["id"].as_i64().unwrap())
        .collect();
    assert_eq!(ids, [1, 2, 3, 4, 10, 11, 12, 13], "{out}");
    assert!(sample(&after, FILTERED) > sample(&before, FILTERED));

    // Interactive 10's friend stage: friends of friends who are not friends,
    // born from the 21st of month $month to the 21st of the next.
    let ic10 = "MATCH (person:Person {id: $personId})-[:KNOWS*2..2]-(friend), \
                (friend)-[:IS_LOCATED_IN]->(city:City) \
                WHERE NOT friend = person AND NOT (friend)-[:KNOWS]-(person) \
                WITH person, city, friend, datetime({epochMillis: friend.birthday}) AS birthday \
                WHERE (birthday.month = $month AND birthday.day >= 21) \
                   OR (birthday.month = ($month % 12) + 1 AND birthday.day < 22) \
                WITH DISTINCT friend, city, person \
                RETURN friend.id AS id, city.name AS city ORDER BY id";
    let before = metrics(&app).await;
    let out = ok(
        &app,
        ic10,
        serde_json::json!({ "personId": 0, "month": 11 }),
    )
    .await;
    let after = metrics(&app).await;
    // From November 21 to December 21: 10 and 12.
    assert_eq!(
        out["rows"],
        serde_json::json!([{ "id": 10, "city": "A" }, { "id": 12, "city": "A" }]),
        "{out}"
    );
    assert!(sample(&after, EXACT2) > sample(&before, EXACT2));
    assert!(sample(&after, COPIES) > sample(&before, COPIES));
    // From December 21 to January 21: 13.
    let out = ok(
        &app,
        ic10,
        serde_json::json!({ "personId": 0, "month": 12 }),
    )
    .await;
    assert_eq!(
        out["rows"],
        serde_json::json!([{ "id": 13, "city": "B" }]),
        "{out}"
    );

    let explain = ok(
        &app,
        &format!("EXPLAIN {ic10}"),
        serde_json::json!({ "personId": 0, "month": 11 }),
    )
    .await;
    assert!(explain.to_string().contains("(prefilter)"), "{explain}");
}
