//! 3.8 (S8): the filtered cold-start series (native skips, background
//! member-set builds, partitions, the open-time warm-up and the builds in
//! flight) are on `/v0/metrics`.

use axum::body::{to_bytes, Body};
use axum::http::{Request, StatusCode};
use tower::ServiceExt;

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn filter_membership_build_series_are_exported() {
    let (store, paths) = namidb_storage::parse_uri("memory://s8-build-metrics").unwrap();
    let writer = namidb_storage::WriterSession::open(store, paths)
        .await
        .unwrap();
    let state = namidb_server::AppState::new(writer, None, "s8-build-metrics".into());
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
    let families = [
        (
            "namidb_filter_membership_skipped_total",
            "reason",
            &["native", "native_late"][..],
            "counter",
        ),
        (
            "namidb_filter_membership_builds_total",
            "outcome",
            &[
                "started",
                "joined",
                "completed",
                "failed",
                "cancelled",
                "refused",
                "wait_timed_out",
            ][..],
            "counter",
        ),
        (
            "namidb_filter_membership_partition_total",
            "outcome",
            &["built", "abandoned", "served"][..],
            "counter",
        ),
        (
            "namidb_filter_membership_warm_total",
            "outcome",
            &["built", "skipped", "failed"][..],
            "counter",
        ),
        (
            "namidb_filter_membership_builds",
            "state",
            &["queued", "reading", "warm_pending"][..],
            "gauge",
        ),
    ];
    for (family, label, values, kind) in families {
        assert!(
            text.contains(&format!("# TYPE {family} {kind}")),
            "{family} is typed {kind}"
        );
        for v in values {
            let series = format!("{family}{{{label}=\"{v}\"}}");
            assert!(value(&series) >= 0.0, "{series}");
        }
    }
    // Nothing is building in a fresh process.
    assert_eq!(
        value("namidb_filter_membership_builds{state=\"reading\"}"),
        0.0
    );
}
