//! 3.8 W1: the write path, the commit and compaction report where their time
//! goes on `/v0/metrics`, so the split of a write statement is measured
//! instead of inferred.
//!
//! One namespace with group commit and one without; each runs node batches,
//! an edge batch whose endpoints resolve through the shared `id` equality
//! sidecar (another label holds the same ids), a flush and a compaction, and
//! the test reads the new series back.
//!
//! Single-test binary: it reads process-wide histograms.

use std::sync::Arc;
use std::time::Duration;

use axum::body::{to_bytes, Body};
use axum::http::{Request, StatusCode};
use object_store::ObjectStore;
use tower::ServiceExt;

async fn send(
    app: &axum::Router,
    query: &str,
    params: serde_json::Value,
) -> (StatusCode, serde_json::Value) {
    let body =
        serde_json::to_vec(&serde_json::json!({ "query": query, "params": params })).unwrap();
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
        .unwrap_or_else(|_| serde_json::Value::String(String::from_utf8_lossy(&body).into()));
    (status, json)
}

async fn admin(app: &axum::Router, path: &str) {
    let request = Request::builder()
        .method("POST")
        .uri(path)
        .body(Body::empty())
        .unwrap();
    let response = app.clone().oneshot(request).await.unwrap();
    let status = response.status();
    let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
    assert!(
        status.is_success(),
        "{path}: {status} {}",
        String::from_utf8_lossy(&body)
    );
}

async fn metrics(app: &axum::Router) -> String {
    let request = Request::builder()
        .uri("/v0/metrics")
        .body(Body::empty())
        .unwrap();
    let response = app.clone().oneshot(request).await.unwrap();
    let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
    String::from_utf8_lossy(&body).into_owned()
}

fn value(text: &str, name: &str) -> f64 {
    text.lines()
        .find_map(|line| {
            let (key, value) = line.rsplit_once(' ')?;
            (key == name).then(|| value.parse::<f64>().ok()).flatten()
        })
        .unwrap_or(0.0)
}

async fn serve(name: &str, group_commit: bool) -> axum::Router {
    let (_discard, paths) = namidb_storage::parse_uri(&format!("memory://{name}")).unwrap();
    let store: Arc<dyn ObjectStore> = Arc::new(object_store::memory::InMemory::new());
    let writer = namidb_storage::WriterSession::open(store, paths)
        .await
        .unwrap();
    let mut state = namidb_server::AppState::new(writer, None, name.into())
        .with_query_timeout(Duration::ZERO)
        .with_write_timeout(Duration::from_secs(30))
        .with_query_row_cap(0);
    if group_commit {
        state = state.with_group_commit(Duration::from_millis(2));
        namidb_server::statement::spawn_group_committer(&state);
    }
    namidb_server::build_router(state)
}

async fn workload(app: &axum::Router) {
    let (status, json) = send(
        app,
        "CREATE INDEX person_id IF NOT EXISTS FOR (p:Person) ON (p.id)",
        serde_json::json!({}),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{json}");
    // Two flushes of Person and Event nodes sharing the same integer ids, so
    // a labelled lookup of a Person id also finds an Event candidate, and
    // two L0 files to merge.
    for round in 0..2i64 {
        let ids: Vec<i64> = (round * 50..round * 50 + 50).collect();
        for label in ["Person", "Event"] {
            let (status, json) = send(
                app,
                &format!("UNWIND $ids AS i CREATE (:{label} {{id: i, name: 'n' + toString(i)}})"),
                serde_json::json!({ "ids": ids }),
            )
            .await;
            assert_eq!(status, StatusCode::OK, "{json}");
        }
        admin(app, "/v0/admin/flush").await;
    }
    let pairs: Vec<[i64; 2]> = (0..40).map(|i| [i, i + 1]).collect();
    let (status, json) = send(
        app,
        "UNWIND $pairs AS p MATCH (a:Person {id: p[0]}) MATCH (b:Person {id: p[1]}) \
         CREATE (a)-[:KNOWS]->(b)",
        serde_json::json!({ "pairs": pairs }),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{json}");
    let (status, json) = send(
        app,
        "MATCH (:Person)-[k:KNOWS]->(:Person) RETURN count(k) AS n",
        serde_json::json!({}),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{json}");
    assert_eq!(json["rows"][0]["n"].as_i64(), Some(40), "{json}");
    admin(app, "/v0/admin/flush").await;
    admin(app, "/v0/admin/compact").await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn write_phases_commit_io_and_compaction_buckets_are_measured() {
    let grouped = serve("w1-timing-group", true).await;
    let inline = serve("w1-timing-inline", false).await;
    let before = metrics(&grouped).await;
    workload(&grouped).await;
    workload(&inline).await;
    let after = metrics(&grouped).await;
    let delta = |series: &str| value(&after, series) - value(&before, series);

    // Every commit request is timed.
    for part in ["wal_put", "body_put", "pointer_cas"] {
        assert!(
            delta(&format!(
                "namidb_commit_io_seconds_count{{part=\"{part}\"}}"
            )) > 0.0,
            "{part}"
        );
    }
    // A write statement's phases: the endpoints of the edge batch resolve
    // through the index, the plan runs (on a fork or on the writer), and the
    // statement waits for durability (the group's commit or its own).
    let phase = |name: &str| {
        delta(&format!(
            "namidb_write_phase_seconds_count{{protocol=\"http\",phase=\"{name}\"}}"
        ))
    };
    assert!(phase("resolve") > 0.0, "resolve");
    assert!(phase("execute") + phase("stage") > 0.0, "execute/stage");
    assert!(phase("commit_wait") > 0.0, "commit_wait");
    assert!(
        delta("namidb_writer_lock_hold_seconds_count{purpose=\"http\"}") > 0.0,
        "statement hold"
    );
    assert!(
        delta("namidb_writer_lock_hold_seconds_count{purpose=\"flush\"}") > 0.0,
        "flush hold"
    );
    // The Event ids collide with the Person ids in the shared sidecar: some
    // candidates were dropped for their label, by the label sidecars before
    // any read (3.8 W2) or after reading them back.
    assert!(
        delta("namidb_equality_confirmations_total{outcome=\"candidates\"}") > 0.0,
        "candidates"
    );
    assert!(
        delta("namidb_equality_confirmations_total{outcome=\"other_label\"}")
            + delta("namidb_equality_confirmations_total{outcome=\"label_filtered\"}")
            > 0.0,
        "other_label / label_filtered"
    );
    assert!(
        delta("namidb_equality_confirmations_total{outcome=\"confirmed\"}") > 0.0,
        "confirmed"
    );
    // The compaction merged the Nodes bucket and timed its steps.
    for step in ["get", "merge", "put"] {
        assert!(
            delta(&format!(
                "namidb_compaction_bucket_seconds_count{{kind=\"nodes\",step=\"{step}\"}}"
            )) > 0.0,
            "{step}"
        );
    }
    // The new histograms stay well formed: +Inf equals the count.
    for line in after.lines().filter(|line| {
        line.contains("le=\"+Inf\"")
            && [
                "namidb_commit_io_seconds",
                "namidb_write_phase_seconds",
                "namidb_writer_lock_hold_seconds",
                "namidb_compaction_bucket_seconds",
                "namidb_store_request_seconds",
            ]
            .iter()
            .any(|name| line.starts_with(name))
    }) {
        let (key, inf) = line.rsplit_once(' ').unwrap();
        let count_key = key
            .replace("_bucket{", "_count{")
            .replace(",le=\"+Inf\"", "");
        assert_eq!(
            inf.parse::<f64>().unwrap(),
            value(&after, &count_key),
            "{line}"
        );
    }
}
