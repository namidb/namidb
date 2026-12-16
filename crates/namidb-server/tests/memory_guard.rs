//! 3.8 W9: the memory guard compares the memory in use, not the resident
//! set, end to end over HTTP. Single-test binary: it installs the counting
//! allocator as this process's global allocator and moves the process's
//! resident set on purpose (an anonymous mapping the allocator does not
//! see, standing for memory the allocator keeps after it was freed).

use std::sync::Arc;
use std::time::Duration;

use axum::body::{to_bytes, Body};
use axum::http::{Request, StatusCode};
use tower::ServiceExt;

use namidb_server::alloc_count::CountingAlloc;
use namidb_server::memory::{GuardBasis, MemoryGovernor};

#[global_allocator]
static COUNTING: CountingAlloc<std::alloc::System> = CountingAlloc::new(std::alloc::System);

async fn send(
    app: axum::Router,
    method: &str,
    uri: &str,
    query: Option<&str>,
) -> (StatusCode, String) {
    let body = match query {
        Some(query) => serde_json::to_vec(&serde_json::json!({ "query": query })).unwrap(),
        None => Vec::new(),
    };
    let response = app
        .oneshot(
            Request::builder()
                .method(method)
                .uri(uri)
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

/// Anonymous memory touched page by page: resident, but not in the
/// allocator's live count.
struct Touched {
    ptr: *mut libc::c_void,
    len: usize,
}

impl Touched {
    fn new(len: usize) -> Self {
        // SAFETY: a fresh private anonymous mapping; checked below.
        let ptr = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                len,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        assert_ne!(ptr, libc::MAP_FAILED, "mmap");
        let bytes = ptr.cast::<u8>();
        let mut offset = 0;
        while offset < len {
            // SAFETY: inside the mapping just created, writable.
            unsafe { bytes.add(offset).write_volatile(1) };
            offset += 4096;
        }
        Self { ptr, len }
    }
}

impl Drop for Touched {
    fn drop(&mut self) {
        // SAFETY: the mapping created in `new`, unmapped once.
        unsafe { libc::munmap(self.ptr, self.len) };
    }
}

fn rss_now() -> usize {
    let status = std::fs::read_to_string("/proc/self/status").unwrap();
    let field = |name: &str| -> usize {
        status
            .lines()
            .find_map(|line| line.strip_prefix(name))
            .and_then(|rest| {
                rest.trim_start_matches(':')
                    .trim()
                    .trim_end_matches("kB")
                    .trim()
                    .parse::<usize>()
                    .ok()
            })
            .unwrap_or(0)
            * 1024
    };
    field("RssAnon") + field("RssShmem")
}

/// Map and touch enough to bring the resident set to `target` bytes.
fn raise_rss_to(target: usize) -> Option<Touched> {
    let now = rss_now();
    (target > now).then(|| Touched::new(target - now))
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_guard_admits_retained_memory_and_refuses_at_the_backstop() {
    if !cfg!(target_os = "linux") {
        return;
    }
    namidb_server::alloc_count::mark_installed();
    assert!(namidb_server::memory::in_use_available());
    namidb_server::memory::init_in_use_baseline();

    let (store, paths) = namidb_storage::parse_uri("memory://w9-guard").unwrap();
    let writer = namidb_storage::WriterSession::open(store, paths)
        .await
        .unwrap();
    let state = namidb_server::AppState::new(writer, None, "w9".into());
    let app = namidb_server::build_router(state.clone());
    let (status, body) = send(
        app.clone(),
        "POST",
        "/v0/cypher",
        Some("UNWIND range(1, 50) AS i CREATE (:W {i: i})"),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");

    // A ceiling 96 MiB above what the process holds now.
    let base = rss_now().max(namidb_server::memory::sample_in_use_bytes().unwrap());
    let max = base + (96 << 20);
    let governor = Arc::new(MemoryGovernor::new(max).with_admission_wait(Duration::ZERO));
    assert_eq!(governor.basis(), GuardBasis::InUse);
    let app =
        namidb_server::build_router(state.clone().with_memory_governor(Arc::clone(&governor)));
    const READ: &str = "MATCH (w:W) RETURN count(w) AS n";

    // Resident at 101% of the ceiling, in use well under it: admitted.
    let retained = raise_rss_to(max + max / 100);
    let rss = governor.sample().unwrap();
    assert!(rss >= max, "resident {rss} under the ceiling {max}");
    assert!(
        governor.guard_bytes() < max,
        "in use {} reached {max}",
        governor.guard_bytes()
    );
    let (status, body) = send(app.clone(), "POST", "/v0/cypher", Some(READ)).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert!(body.contains("50"), "{body}");
    let (_, metrics) = send(app.clone(), "GET", "/v0/metrics", None).await;
    let purges = metrics
        .lines()
        .find_map(|line| line.strip_prefix("namidb_memory_purges_total{trigger=\"reclaim\"} "))
        .and_then(|n| n.trim().parse::<u64>().ok())
        .expect("purge metric");
    assert!(purges >= 1, "a purge ran instead of a refusal\n{metrics}");
    assert!(
        metrics.contains("namidb_memory_guard_basis{basis=\"in_use\"} 1"),
        "{metrics}"
    );
    assert!(
        metrics.contains("namidb_memory_live_heap_bytes "),
        "{metrics}"
    );

    // Resident at 110%: the backstop refuses, whatever is in use, while a
    // statement runs (3.8: with nothing running the guard admits one
    // statement at a time after its reclaim; checked below).
    let running = state.metrics.queries().register(
        namidb_server::metrics::Protocol::Http,
        "w9",
        "MATCH (n) RETURN n",
    );
    let more = raise_rss_to(max + max / 10);
    let (status, body) = send(app.clone(), "POST", "/v0/cypher", Some(READ)).await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE, "{body}");
    assert!(body.contains("\"code\":\"memory_pressure\""), "{body}");
    assert!(body.contains("\"basis\":\"rss_backstop\""), "{body}");
    let (_, metrics) = send(app.clone(), "GET", "/v0/metrics", None).await;
    assert!(
        metrics.contains(
            "namidb_memory_guard_refusals_total{stage=\"admission\",basis=\"rss_backstop\"} 1"
        ),
        "{metrics}"
    );
    drop(more);

    // The same 101% on the rss basis is refused (the 3.7 behaviour).
    let rss_basis = Arc::new(
        MemoryGovernor::new(max)
            .with_admission_wait(Duration::ZERO)
            .with_guard_basis(GuardBasis::Rss),
    );
    let rss_app =
        namidb_server::build_router(state.clone().with_memory_governor(Arc::clone(&rss_basis)));
    assert!(
        rss_now() >= max,
        "still over the ceiling after unmapping the second region"
    );
    let (status, body) = send(rss_app.clone(), "POST", "/v0/cypher", Some(READ)).await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE, "{body}");
    assert!(body.contains("\"basis\":\"rss\""), "{body}");

    // 3.8: nothing running any more: still over the ceiling, admitted after
    // the reclaim, one at a time.
    drop(running);
    assert_eq!(
        state.metrics.queries().running_count(),
        0,
        "{:?}",
        state.metrics.queries().list(None).len()
    );
    let (status, body) = send(rss_app, "POST", "/v0/cypher", Some(READ)).await;
    assert_eq!(
        status,
        StatusCode::OK,
        "{body} idle grants {}",
        rss_basis.idle_grants()
    );

    // Back under the ceiling: admitted on both.
    drop(retained);
    let (status, body) = send(app, "POST", "/v0/cypher", Some(READ)).await;
    assert_eq!(status, StatusCode::OK, "{body}");
}
