//! 3.8 (Q5) over HTTP: a filter on a relationship property is decided as each
//! relationship is read, so the far nodes of the refused relationships are
//! never read as whole nodes; the counters are exported on `/v0/metrics`; the
//! whole relationship (`RETURN r`, `properties(r)`, `keys(r)`, `r{.*}`) still
//! comes back with every property. Single-test binary: the counters are
//! process totals.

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

const KEPT: &str = "namidb_rel_prefilter_edges_total{outcome=\"kept\"}";
const DROPPED: &str = "namidb_rel_prefilter_edges_total{outcome=\"dropped\"}";
const PROJECTED: &str = "namidb_rel_projection_expands_total";
const HYDRATED: &str = "namidb_expand_hydrated_nodes_total";

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn relationship_filters_skip_the_refused_far_nodes() {
    let (store, paths) = namidb_storage::parse_uri("memory://rel-read").unwrap();
    let writer = namidb_storage::WriterSession::open(store, paths)
        .await
        .unwrap();
    let state = namidb_server::AppState::new(writer, None, "rel-read".into());
    let app = namidb_server::build_router(state);

    // One person, a member of 300 forums with join dates 0..300.
    cypher(
        &app,
        "CREATE (p:Person {id: 0}) WITH p UNWIND range(0, 299) AS i \
         CREATE (p)<-[:HAS_MEMBER {joinDate: i, role: 'm' + toString(i)}]-\
         (:Forum {id: 100 + i, title: 't' + toString(1000 + i)})",
    )
    .await;
    let (status, text) = call(&app, "POST", "/v0/admin/flush", Body::empty()).await;
    assert_eq!(status, StatusCode::OK, "{text}");

    let text = metrics(&app).await;
    for series in [KEPT, DROPPED, PROJECTED] {
        sample(&text, series);
    }
    assert!(text.contains("# TYPE namidb_rel_prefilter_edges_total counter"));
    assert!(text.contains("# TYPE namidb_rel_projection_expands_total counter"));

    // LDBC Interactive 5's hop: only the 10 kept forums are read.
    let before = metrics(&app).await;
    let out = cypher(
        &app,
        "MATCH (p:Person {id: 0})<-[m:HAS_MEMBER]-(f:Forum) WHERE m.joinDate > 289 \
         RETURN f.title AS t, m.joinDate AS d ORDER BY d",
    )
    .await;
    let after = metrics(&app).await;
    let rows = out["rows"].as_array().unwrap();
    assert_eq!(rows.len(), 10, "{out}");
    assert_eq!(rows[0]["t"], "t1290");
    assert_eq!(rows[9]["d"], 299);
    let delta = |series: &str| sample(&after, series) - sample(&before, series);
    assert_eq!(delta(DROPPED), 290);
    assert_eq!(delta(KEPT), 10);
    assert!(delta(PROJECTED) >= 1);
    assert!(
        delta(HYDRATED) <= 11,
        "only the kept forums (and the person) are read whole: {}",
        delta(HYDRATED)
    );

    // The whole relationship keeps every property.
    let out = cypher(
        &app,
        "MATCH (p:Person {id: 0})<-[m:HAS_MEMBER]-(f:Forum) WHERE m.joinDate = 7 \
         RETURN properties(m) AS pr, keys(m) AS ks, m{.*} AS mm, m AS r",
    )
    .await;
    let row = &out["rows"][0];
    let whole = serde_json::json!({"joinDate": 7, "role": "m7"});
    assert_eq!(row["pr"], whole, "{out}");
    assert_eq!(row["mm"], whole, "{out}");
    let mut keys: Vec<String> = row["ks"]
        .as_array()
        .unwrap()
        .iter()
        .map(|k| k.as_str().unwrap().to_string())
        .collect();
    keys.sort();
    assert_eq!(keys, ["joinDate", "role"]);
    assert_eq!(row["r"]["properties"], whole, "{out}");
}
