//! The load-aware read path (speculation, probe fan-out, early decline,
//! cooperative yields, multi-value lookups) is visible on `/v0/metrics`.

use axum::body::{to_bytes, Body};
use axum::http::{Request, StatusCode};
use tower::ServiceExt;

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn load_aware_read_series_are_exported() {
    let (store, paths) = namidb_storage::parse_uri("memory://load-aware-metrics").unwrap();
    let writer = namidb_storage::WriterSession::open(store, paths)
        .await
        .unwrap();
    let state = namidb_server::AppState::new(writer, None, "load-aware-metrics".into());
    let app = namidb_server::build_router(state);
    let response = app
        .oneshot(
            Request::builder()
                .method("GET")
                .uri("/v0/metrics")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let bytes = to_bytes(response.into_body(), usize::MAX).await.unwrap();
    let text = String::from_utf8(bytes.to_vec()).unwrap();
    let value = |series: &str| -> f64 {
        text.lines()
            .find_map(|line| line.strip_prefix(series)?.strip_prefix(' '))
            .unwrap_or_else(|| panic!("{series} is not exported"))
            .parse()
            .unwrap()
    };
    for reason in ["load", "off", "known_serves", "known_declines"] {
        assert!(
            value(&format!(
                "namidb_filter_membership_speculation_skipped_total{{reason=\"{reason}\"}}"
            )) >= 0.0
        );
    }
    for series in [
        "namidb_filter_membership_seek_conjuncts_skipped_total",
        "namidb_filter_membership_speculative_dropped_seconds_total",
        "namidb_cooperative_yields_total",
        "namidb_equality_sidecar_probe_early_declined_total",
        "namidb_equality_sidecar_probe_fanout_reduced_total",
        "namidb_equality_multi_value_lookups_total",
    ] {
        assert!(value(series) >= 0.0, "{series}");
        assert!(
            text.contains(&format!("# TYPE {series} counter")),
            "{series} is typed"
        );
    }
}
