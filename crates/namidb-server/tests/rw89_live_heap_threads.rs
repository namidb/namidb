//! rW89-1 / xConc-2 regression: the live-heap count (W9 `CountingAlloc`,
//! installed here as the test binary's global allocator) must not drift
//! when threads started outside the tokio runtime exit. Before the fix
//! such a thread exited with its unflushed delta (up to 16 KiB, either
//! sign): a thread that allocates its result for a caller to free moved
//! the count by about -4 KiB per thread, every parallel `search.hybrid`
//! (one leg thread per statement) by +113 to +257 B, and every maintenance
//! job (`namidb_storage::background::spawn_blocking`) by about -7.8 KiB,
//! for the life of the process. Built from the reviewers' reproducers
//! (rw89_count_drift.rs, vxconc2_live_heap_drift.rs).
//!
//! The counters are process-wide and every thread's exit now flushes into
//! them, so the three checks run one after another in one test: no other
//! test thread exits while one measures.

use std::time::Duration;

use axum::body::{to_bytes, Body};
use axum::http::{Request, StatusCode};
use tower::ServiceExt;

use namidb_server::alloc_count::{counted_bytes, flush_thread, CountingAlloc, FLUSH_BYTES};

#[global_allocator]
static COUNTING: CountingAlloc<std::alloc::System> = CountingAlloc::new(std::alloc::System);

#[test]
fn exited_threads_leave_the_live_heap_count_where_it_was() {
    threads_returning_their_result_leave_the_count_where_it_was();
    maintenance_jobs_leave_the_count_where_it_was();
    parallel_hybrid_statements_leave_the_count_where_it_was();
}

/// The mechanism: threads that allocate their result and hand it to the
/// caller, which frees it. Nothing is leaked, so the count comes back to
/// where it started (within this thread's own unflushed delta).
fn threads_returning_their_result_leave_the_count_where_it_was() {
    let threads = 5_000usize;
    for flush_in_child in [false, true] {
        flush_thread();
        let before = counted_bytes();
        for _ in 0..threads {
            let v = std::thread::spawn(move || {
                let v = vec![1u8; 4096];
                if flush_in_child {
                    flush_thread();
                }
                v
            })
            .join()
            .unwrap();
            drop(v);
        }
        flush_thread();
        let drift = counted_bytes() - before;
        println!("spawned: {threads} threads, flush_in_child={flush_in_child}: drift {drift} B");
        assert!(
            drift.abs() <= FLUSH_BYTES,
            "{threads} threads moved the count by {drift} B (flush_in_child={flush_in_child})"
        );
    }

    // Scoped helper threads, as the W5 parallel builds start per stage.
    flush_thread();
    let before = counted_bytes();
    for _ in 0..500 {
        let parts: Vec<Vec<u64>> = std::thread::scope(|scope| {
            let handles: Vec<_> = (0..8)
                .map(|i| scope.spawn(move || vec![i as u64; 300]))
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        drop(parts);
    }
    flush_thread();
    let drift = counted_bytes() - before;
    println!("scoped: 4,000 helper threads: drift {drift} B");
    assert!(
        drift.abs() <= FLUSH_BYTES,
        "scoped helpers drifted {drift} B"
    );
}

/// Maintenance jobs: one fresh std thread each.
fn maintenance_jobs_leave_the_count_where_it_was() {
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    rt.block_on(async {
        let _ = namidb_storage::background::spawn_blocking(move || vec![0u8; 8_000]).await;
    });
    flush_thread();
    let before = counted_bytes();
    rt.block_on(async {
        for _ in 0..2_000 {
            let out = namidb_storage::background::spawn_blocking(move || vec![1u8; 8_000])
                .await
                .unwrap();
            drop(out);
        }
    });
    flush_thread();
    let drift = counted_bytes() - before;
    println!("maintenance: 2,000 jobs: drift {drift} B");
    assert!(
        drift.abs() <= FLUSH_BYTES,
        "2,000 maintenance jobs that freed everything moved the count by {drift} B"
    );
}

async fn cypher(app: axum::Router, query: &str, params: serde_json::Value) -> (StatusCode, String) {
    let body =
        serde_json::to_vec(&serde_json::json!({ "query": query, "params": params })).unwrap();
    let response = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v0/cypher")
                .header("content-type", "application/json")
                .header("content-length", body.len().to_string())
                .body(Body::from(body))
                .unwrap(),
        )
        .await
        .unwrap();
    let status = response.status();
    let bytes = to_bytes(response.into_body(), usize::MAX).await.unwrap();
    (status, String::from_utf8_lossy(&bytes).into_owned())
}

fn embedding(seed: usize) -> Vec<f64> {
    let mut state = (seed as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..16)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state % 1000) as f64 / 1000.0
        })
        .collect()
}

/// The engine path: search.hybrid with its legs forced parallel (one leg
/// thread per statement), warm, measured in two windows of 2,000.
fn parallel_hybrid_statements_leave_the_count_where_it_was() {
    std::env::set_var("NAMIDB_HYBRID_PARALLEL_LEGS", "on");
    namidb_server::alloc_count::mark_installed();
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(4)
        .enable_all()
        .build()
        .unwrap();
    rt.block_on(async {
        let (store, paths) = namidb_storage::parse_uri("memory://rw89-drift").unwrap();
        let writer = namidb_storage::WriterSession::open(store, paths)
            .await
            .unwrap();
        let state = namidb_server::AppState::new(writer, None, "rw89".into());
        let app = namidb_server::build_router(state.clone());
        for chunk in 0..4 {
            let rows: Vec<serde_json::Value> = (chunk * 100..(chunk + 1) * 100)
                .map(|i| {
                    serde_json::json!({
                        "id": i,
                        "title": format!("graph database article {i} vector search"),
                        "body": format!("body text number {} about storage engines and queries", i % 17),
                        "embedding": embedding(i),
                    })
                })
                .collect();
            let (status, body) = cypher(
                app.clone(),
                "UNWIND $rows AS r CREATE (:Doc {id: r.id, title: r.title, body: r.body, \
                 embedding: r.embedding})",
                serde_json::json!({ "rows": rows }),
            )
            .await;
            assert_eq!(status, StatusCode::OK, "{body}");
        }
        const HYBRID: &str = "CALL search.hybrid({label: 'Doc', query_text: $q, \
             text_properties: ['title', 'body'], query_vector: $v, vector_property: 'embedding', \
             k: 10}) YIELD node, score RETURN node.id AS id, score";
        let run = |n: usize| {
            let app = app.clone();
            async move {
                for i in 0..n {
                    let (status, body) = cypher(
                        app.clone(),
                        HYBRID,
                        serde_json::json!({ "q": "graph storage", "v": embedding(i % 50) }),
                    )
                    .await;
                    assert_eq!(status, StatusCode::OK, "{body}");
                }
            }
        };
        // Warm every cache the statements fill.
        run(400).await;
        tokio::time::sleep(Duration::from_millis(200)).await;
        let w0 = counted_bytes();
        run(2_000).await;
        tokio::time::sleep(Duration::from_millis(200)).await;
        let w1 = counted_bytes();
        run(2_000).await;
        tokio::time::sleep(Duration::from_millis(200)).await;
        let w2 = counted_bytes();
        println!(
            "hybrid legs=on: counted live heap {w0} -> {w1} -> {w2}; window drifts {} and {} B",
            w1 - w0,
            w2 - w1
        );
        // Before the fix: +226,000 to +514,000 B per window, linear.
        assert!(
            (w1 - w0).abs() < 64 * 1024 && (w2 - w1).abs() < 64 * 1024,
            "the live-heap count drifts with parallel legs: {} and {} B per 2,000 statements",
            w1 - w0,
            w2 - w1
        );
    });
}
