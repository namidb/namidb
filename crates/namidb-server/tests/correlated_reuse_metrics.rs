//! 3.8 (Q1) over HTTP: the correlated-subquery route counters are exported
//! on `/v0/metrics`, and they show the app's two-OPTIONAL-MATCH statement
//! evaluating its filter once per neighbour (not once per row x neighbour)
//! and a correlated `CALL` over 300 equal rows running its body once.
//! Single-test binary: the counters are process totals.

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

async fn cypher(app: &axum::Router, query: &str) -> serde_json::Value {
    let body = serde_json::json!({ "query": query }).to_string();
    let (status, text) = call(app, "POST", "/v0/cypher", Body::from(body)).await;
    assert_eq!(status, StatusCode::OK, "`{query}`: {text}");
    serde_json::from_str(&text).unwrap()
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

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn route_counters_show_each_answer_computed_once() {
    let (store, paths) = namidb_storage::parse_uri("memory://correlated-reuse").unwrap();
    let writer = namidb_storage::WriterSession::open(store, paths)
        .await
        .unwrap();
    let state = namidb_server::AppState::new(writer, None, "correlated-reuse".into());
    let app = namidb_server::build_router(state);

    cypher(
        &app,
        "CREATE (l:Ley {nombre: 'COIP'}) WITH l UNWIND range(1, 300) AS i \
         CREATE (l)-[:TIENE]->(:Articulo {num: i})",
    )
    .await;

    let text = metrics(&app).await;
    for series in [
        "namidb_apply_join_total{event=\"rows\"}",
        "namidb_apply_join_total{event=\"build_evaluations\"}",
        "namidb_apply_join_total{event=\"probe_evaluations\"}",
        "namidb_subquery_memo_total{event=\"hits\"}",
        "namidb_subquery_memo_total{event=\"batched_rows\"}",
        "namidb_id_chain_total{event=\"declined\"}",
        "namidb_apply_subplan_runs_total{path=\"concurrent\",outcome=\"run\"}",
        "namidb_apply_subplan_runs_total{path=\"serial\",outcome=\"reused\"}",
    ] {
        sample(&text, series);
    }
    assert!(text.contains("# TYPE namidb_apply_join_total counter"));

    // The app's shape: 300 rows from the first OPTIONAL MATCH, each probing
    // the same 300 neighbours filtered by `b.num <= 2`.
    let before = metrics(&app).await;
    let out = cypher(
        &app,
        "MATCH (l:Ley {nombre: 'COIP'}) OPTIONAL MATCH (l)-[:TIENE]->(a:Articulo) \
         OPTIONAL MATCH (l)-[:TIENE]->(b:Articulo) WHERE b.num <= 2 RETURN count(*) AS c",
    )
    .await;
    let after = metrics(&app).await;
    assert_eq!(out["rows"][0]["c"], 600);
    let delta = |series: &str| sample(&after, series) - sample(&before, series);
    assert_eq!(delta("namidb_apply_join_total{event=\"rows\"}"), 300);
    assert_eq!(
        delta("namidb_apply_join_total{event=\"build_evaluations\"}"),
        300,
        "one evaluation per neighbour"
    );
    assert_eq!(
        delta("namidb_apply_join_total{event=\"probe_evaluations\"}"),
        0
    );

    // A correlated CALL over 300 equal rows: one run, 299 reused answers.
    let before = metrics(&app).await;
    let out = cypher(
        &app,
        "MATCH (l:Ley {nombre: 'COIP'}) UNWIND range(1, 300) AS i WITH l \
         CALL (l) { MATCH (l)-[:TIENE]->(b:Articulo) WHERE b.num <= 2 RETURN count(b) AS n } \
         RETURN sum(n) AS s",
    )
    .await;
    let after = metrics(&app).await;
    assert_eq!(out["rows"][0]["s"], 600);
    let delta = |series: &str| sample(&after, series) - sample(&before, series);
    let runs = delta("namidb_apply_subplan_runs_total{path=\"concurrent\",outcome=\"run\"}")
        + delta("namidb_apply_subplan_runs_total{path=\"serial\",outcome=\"run\"}");
    let reused = delta("namidb_apply_subplan_runs_total{path=\"concurrent\",outcome=\"reused\"}")
        + delta("namidb_apply_subplan_runs_total{path=\"serial\",outcome=\"reused\"}");
    assert_eq!((runs, reused), (1, 299));
}
