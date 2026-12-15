//! rW1011-3: with `NAMIDB_COMMIT_ACK=body` a commit is acknowledged before
//! its manifest pointer `p<N>` is created, by a task of its own. A
//! single-tenant server that shut down right after its last acknowledged
//! commit dropped that task with the runtime, so other processes (replicas,
//! backups, read-only opens) missed the commit until a writer claimed the
//! namespace again. The shutdown path now settles it first
//! (`settle_writer_on_shutdown`, after the HTTP and Bolt drains).
//!
//! Each case runs the server's writer on a runtime of its own, commits one
//! row over HTTP while every pointer create takes 400 ms, then shuts the
//! runtime down as `main` does (`shutdown_timeout(5 s)`). One test function:
//! the acknowledgement point is a process-wide override.

use std::collections::BTreeSet;
use std::sync::Arc;
use std::time::Duration;

use axum::body::{to_bytes, Body};
use axum::http::{Request, StatusCode};
use futures::StreamExt;
use object_store::memory::InMemory;
use object_store::ObjectStore;
use tower::ServiceExt;

use namidb_storage::commit_ack::{self, CommitAck};

const POINTER_DELAY: Duration = Duration::from_millis(400);

/// Every pointer create (`.../manifest/pointer/p<N>.json`) waits
/// [`POINTER_DELAY`], as a slow store round trip would; everything else goes
/// straight to `inner`.
#[derive(Debug)]
struct SlowPointers {
    inner: Arc<InMemory>,
}

impl std::fmt::Display for SlowPointers {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "SlowPointers")
    }
}

#[async_trait::async_trait]
impl ObjectStore for SlowPointers {
    async fn put_opts(
        &self,
        location: &object_store::path::Path,
        payload: object_store::PutPayload,
        opts: object_store::PutOptions,
    ) -> object_store::Result<object_store::PutResult> {
        if location.as_ref().contains("/manifest/pointer/p") {
            tokio::time::sleep(POINTER_DELAY).await;
        }
        self.inner.put_opts(location, payload, opts).await
    }

    async fn put_multipart_opts(
        &self,
        location: &object_store::path::Path,
        opts: object_store::PutMultipartOptions,
    ) -> object_store::Result<Box<dyn object_store::MultipartUpload>> {
        self.inner.put_multipart_opts(location, opts).await
    }

    async fn get_opts(
        &self,
        location: &object_store::path::Path,
        options: object_store::GetOptions,
    ) -> object_store::Result<object_store::GetResult> {
        self.inner.get_opts(location, options).await
    }

    fn list(
        &self,
        prefix: Option<&object_store::path::Path>,
    ) -> futures::stream::BoxStream<'static, object_store::Result<object_store::ObjectMeta>> {
        self.inner.list(prefix)
    }

    async fn list_with_delimiter(
        &self,
        prefix: Option<&object_store::path::Path>,
    ) -> object_store::Result<object_store::ListResult> {
        self.inner.list_with_delimiter(prefix).await
    }

    async fn copy_opts(
        &self,
        from: &object_store::path::Path,
        to: &object_store::path::Path,
        options: object_store::CopyOptions,
    ) -> object_store::Result<()> {
        self.inner.copy_opts(from, to, options).await
    }

    fn delete_stream(
        &self,
        locations: futures::stream::BoxStream<
            'static,
            object_store::Result<object_store::path::Path>,
        >,
    ) -> futures::stream::BoxStream<'static, object_store::Result<object_store::path::Path>> {
        self.inner.delete_stream(locations)
    }
}

async fn send(app: &axum::Router, query: &str) -> (StatusCode, String) {
    let body = serde_json::to_vec(&serde_json::json!({ "query": query })).unwrap();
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
    (status, String::from_utf8_lossy(&body).into_owned())
}

/// Versions of every pointer `p<N>` in `inner`.
fn pointer_versions(inner: &InMemory, paths: &namidb_storage::NamespacePaths) -> BTreeSet<u64> {
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    rt.block_on(async {
        inner
            .list(Some(&paths.pointer_dir()))
            .filter_map(|meta| async move {
                let meta = meta.ok()?;
                let name = meta.location.filename()?.to_string();
                let hex = name.strip_prefix('p')?.strip_suffix(".json")?;
                u64::from_str_radix(hex, 16).ok()
            })
            .collect()
            .await
    })
}

struct Outcome {
    /// The manifest version of the acknowledged commit.
    acked: u64,
    /// Whether its pointer was still owed when the commit answered.
    owed_at_ack: bool,
    /// What `settle_writer_on_shutdown` returned (`None`: not called).
    settled: Option<bool>,
    pointers: BTreeSet<u64>,
}

/// One server lifetime: open, commit one row over HTTP, optionally settle
/// as the single-tenant shutdown path does, drop the runtime as `main` does.
fn lifetime(name: &str, group_commit: bool, settle_on_shutdown: bool) -> Outcome {
    let inner = Arc::new(InMemory::new());
    let (_discard, paths) = namidb_storage::parse_uri(&format!("memory://{name}")).unwrap();
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .unwrap();
    let (acked, owed_at_ack, settled) = rt.block_on({
        let store: Arc<dyn ObjectStore> = Arc::new(SlowPointers {
            inner: Arc::clone(&inner),
        });
        let paths = paths.clone();
        async move {
            let writer = namidb_storage::WriterSession::open(store, paths)
                .await
                .unwrap();
            let mut state = namidb_server::AppState::new(writer, None, name.into());
            if group_commit {
                state = state.with_group_commit(Duration::from_millis(1));
                namidb_server::statement::spawn_group_committer(&state);
            }
            let app = namidb_server::build_router(state.clone());
            let (status, body) = send(&app, "CREATE (:Doc {k: 'last'})").await;
            assert_eq!(status, StatusCode::OK, "{body}");
            let (acked, owed_at_ack) = {
                let writer = state.writer.lock().await;
                (
                    writer.manifest_version(),
                    writer.manifest_store().has_owed_pointer(),
                )
            };
            let settled = if settle_on_shutdown {
                Some(
                    namidb_server::settle_writer_on_shutdown(
                        &state,
                        namidb_server::SHUTDOWN_SETTLE_BOUND,
                    )
                    .await,
                )
            } else {
                None
            };
            (acked, owed_at_ack, settled)
        }
    });
    // `main`: the runtime gets 5 s for blocking work; async tasks are dropped
    // at their next await.
    rt.shutdown_timeout(Duration::from_secs(5));
    Outcome {
        acked,
        owed_at_ack,
        settled,
        pointers: pointer_versions(&inner, &paths),
    }
}

#[test]
fn a_single_tenant_shutdown_lands_the_last_acknowledged_commits_pointer() {
    commit_ack::set_commit_ack_for_tests(Some(CommitAck::Body));
    let mut failures = Vec::new();
    for group_commit in [false, true] {
        // The mechanism (the 3.8 shutdown path before rW1011-3 took no
        // settle step): dropping the runtime drops the owed pointer create.
        let before = lifetime(
            &format!("rw1011-before-{group_commit}"),
            group_commit,
            false,
        );
        println!(
            "group_commit={group_commit}, no settle: acked v{} (owed at ack: {}), pointers {:?}",
            before.acked, before.owed_at_ack, before.pointers
        );
        assert!(
            before.owed_at_ack,
            "group_commit={group_commit}: the body-acknowledged commit must answer before its \
             pointer lands (else this test proves nothing)"
        );
        assert!(
            !before.pointers.contains(&before.acked),
            "group_commit={group_commit}: without the settle step the pointer of v{} was expected \
             to be lost with the runtime: {:?}",
            before.acked,
            before.pointers
        );

        // The fix: the shutdown path's settle step lands it.
        let after = lifetime(&format!("rw1011-after-{group_commit}"), group_commit, true);
        println!(
            "group_commit={group_commit}, settle on shutdown: acked v{} (owed at ack: {}), \
             settled {:?}, pointers {:?}",
            after.acked, after.owed_at_ack, after.settled, after.pointers
        );
        if after.settled != Some(true) || !after.pointers.contains(&after.acked) {
            failures.push(format!(
                "group_commit={group_commit}: the pointer of the last acknowledged commit v{} is \
                 missing after shutdown (settled {:?}, pointers {:?})",
                after.acked, after.settled, after.pointers
            ));
        }
    }
    commit_ack::set_commit_ack_for_tests(None);
    assert!(failures.is_empty(), "{failures:#?}");
}
