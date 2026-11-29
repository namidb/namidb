//! 3.6 c-t2b: background sweep of dead resumable-build jobs after a
//! namespace opens ([`namidb_storage::search_build::sweep_dead_jobs`]).
//!
//! A job another engine finished (a rollback that rebuilt the index), or
//! whose index was dropped, re-created or re-signed, can never resume; its
//! `build/<job>/` chunks and its lease used to stay until the janitor's
//! `min_age` (and the lease held a basis for its 72 h TTL). This sweep
//! deletes them shortly after the open, off the first statement's path: it
//! starts after `NAMIDB_SEARCH_BUILD_OPEN_SWEEP_DELAY_MS`, inspects at most
//! `NAMIDB_SEARCH_BUILD_OPEN_SWEEP_MAX_JOBS` jobs, stops at a deadline or on
//! eviction, and costs one LIST of `build/` plus one of `manifest/pins/` on
//! a namespace without leftovers. `NAMIDB_SEARCH_BUILD_OPEN_SWEEP=0` turns
//! it off.

use std::time::Duration;

use namidb_storage::search_build::{self, OpenSweepConfig, OpenSweepOutcome};
use namidb_storage::ManifestStore;
use tokio::sync::watch;

/// Upper bound on one open sweep.
const DEADLINE: Duration = Duration::from_secs(120);

/// Spawn the sweep for one opened namespace. `cancel` (eviction) stops it
/// between store requests.
pub(crate) fn spawn_open_sweep(
    manifest_store: ManifestStore,
    namespace: String,
    cancel: Option<watch::Receiver<bool>>,
) {
    let Some(config) = OpenSweepConfig::from_env() else {
        return;
    };
    let Ok(handle) = tokio::runtime::Handle::try_current() else {
        return;
    };
    handle.spawn(run(manifest_store, namespace, cancel, config));
}

async fn run(
    manifest_store: ManifestStore,
    namespace: String,
    cancel: Option<watch::Receiver<bool>>,
    config: OpenSweepConfig,
) {
    let cancelled = async move {
        match cancel {
            Some(mut cancel) => {
                let _ = cancel.wait_for(|evicted| *evicted).await;
            }
            None => std::future::pending::<()>().await,
        }
    };
    let work = async {
        tokio::time::sleep(config.delay).await;
        tokio::time::timeout(
            DEADLINE,
            search_build::sweep_dead_jobs(&manifest_store, config.max_jobs),
        )
        .await
    };
    tokio::select! {
        biased;
        _ = cancelled => {}
        result = work => match result {
            Ok(Ok(sweep)) => {
                let outcome = OpenSweepOutcome::of(&sweep);
                search_build::record_open_sweep(outcome, Some(&sweep));
                if outcome == OpenSweepOutcome::Reclaimed || sweep.truncated {
                    tracing::info!(
                        namespace = %namespace,
                        jobs_listed = sweep.jobs_listed,
                        jobs_kept = sweep.jobs_kept,
                        jobs_reclaimed = sweep.jobs_reclaimed,
                        objects_deleted = sweep.objects_deleted,
                        leases_deleted = sweep.leases_deleted,
                        truncated = sweep.truncated,
                        "dead search index build jobs swept after open"
                    );
                }
            }
            Ok(Err(error)) => {
                search_build::record_open_sweep(OpenSweepOutcome::Failed, None);
                tracing::warn!(
                    namespace = %namespace,
                    %error,
                    "dead search index build sweep failed; the janitor reclaims them later"
                );
            }
            Err(_) => {
                search_build::record_open_sweep(OpenSweepOutcome::Failed, None);
                tracing::warn!(
                    namespace = %namespace,
                    "dead search index build sweep hit its deadline"
                );
            }
        },
    }
}
