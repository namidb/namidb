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
//!
//! It deletes, so it runs behind the same guards as the orphan sweep
//! ([`OpenSweepGate`]): only once this engine holds the namespace's writer
//! claim (a deferred claim finishes after the open, and a previous writer
//! this process has not fenced may still be building), and only after a
//! clock probe within `--sweep-max-clock-skew`, judging job ages and build
//! leases at the earlier of the object store's time and the host's time.

use std::sync::{Arc, Weak};
use std::time::Duration;

use namidb_storage::search_build::{self, OpenSweepConfig, OpenSweepOutcome};
use namidb_storage::{ManifestStore, WriterSession};
use tokio::sync::{watch, Mutex};

use crate::maintenance::SweepSettings;
use crate::metrics::Metrics;

/// What the open sweep waits for and checks before it deletes anything.
pub(crate) struct OpenSweepGate {
    /// The namespace's writer: the sweep waits for its mutex (a deferred
    /// claim holds it until it finishes) and runs only when it is claimed.
    /// Weak, so the sweep never keeps an evicted writer alive.
    pub(crate) writer: Weak<Mutex<WriterSession>>,
    /// The clock probe's settings (`guards.max_clock_skew`, the host clock).
    pub(crate) settings: SweepSettings,
    pub(crate) metrics: Arc<Metrics>,
}

/// Upper bound on one open sweep.
const DEADLINE: Duration = Duration::from_secs(120);

/// Spawn the sweep for one opened namespace. `cancel` (eviction) stops it
/// between store requests.
pub(crate) fn spawn_open_sweep(
    manifest_store: ManifestStore,
    namespace: String,
    cancel: Option<watch::Receiver<bool>>,
    gate: OpenSweepGate,
) {
    let Some(config) = OpenSweepConfig::from_env() else {
        return;
    };
    let Ok(handle) = tokio::runtime::Handle::try_current() else {
        return;
    };
    handle.spawn(run(manifest_store, namespace, cancel, config, gate));
}

/// Why the open sweep deleted nothing before it looked at the jobs.
#[derive(Debug, PartialEq, Eq)]
enum Refused {
    NotClaimed,
    Clock,
}

/// Wait for the writer claim, then probe the store's clock (G1, G2). `Ok`
/// carries the instant to judge ages and leases at.
async fn pass_gate(
    manifest_store: &ManifestStore,
    namespace: &str,
    gate: &OpenSweepGate,
) -> Result<chrono::DateTime<chrono::Utc>, Refused> {
    let Some(writer) = gate.writer.upgrade() else {
        return Err(Refused::NotClaimed);
    };
    let claimed = writer.lock().await.is_claimed();
    drop(writer);
    if !claimed {
        return Err(Refused::NotClaimed);
    }
    match crate::maintenance::check_store_clock(
        manifest_store,
        &gate.settings,
        namespace,
        &gate.metrics,
    )
    .await
    {
        Ok(clock) => Ok(clock.now(gate.settings.clock)),
        Err(_) => Err(Refused::Clock),
    }
}

async fn run(
    manifest_store: ManifestStore,
    namespace: String,
    cancel: Option<watch::Receiver<bool>>,
    config: OpenSweepConfig,
    gate: OpenSweepGate,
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
        let now = pass_gate(&manifest_store, &namespace, &gate).await?;
        Ok::<_, Refused>(
            tokio::time::timeout(
                DEADLINE,
                search_build::sweep_dead_jobs_at(&manifest_store, config.max_jobs, now),
            )
            .await,
        )
    };
    tokio::select! {
        biased;
        _ = cancelled => {}
        result = work => match result {
            Err(refused) => {
                search_build::record_open_sweep(OpenSweepOutcome::Failed, None);
                tracing::warn!(
                    namespace = %namespace,
                    reason = ?refused,
                    "dead search index build sweep skipped: no writer claim, or the clock check refused it"
                );
            }
            Ok(result) => match result {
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
        },
    }
}

#[cfg(test)]
mod tests {
    use namidb_storage::NamespacePaths;
    use object_store::{ObjectStore, ObjectStoreExt, PutPayload};

    use super::*;
    use crate::maintenance::{LocalClock, SweepGuards};

    fn fast() -> chrono::DateTime<chrono::Utc> {
        chrono::Utc::now() + chrono::Duration::days(2)
    }

    /// A namespace with one commit, and the writer this engine opened on it:
    /// claimed, or with its deferred claim still pending.
    async fn namespace(
        name: &str,
        claimed: bool,
    ) -> (Arc<dyn ObjectStore>, NamespacePaths, WriterSession) {
        let (store, paths) = namidb_storage::parse_uri(&format!("memory://{name}")).unwrap();
        {
            let mut seed = WriterSession::open(store.clone(), paths.clone())
                .await
                .unwrap();
            seed.upsert_node(
                "Doc",
                namidb_core::id::NodeId::new(),
                &namidb_storage::NodeWriteRecord {
                    properties: std::collections::BTreeMap::from([(
                        "i".to_string(),
                        namidb_core::value::Value::I64(1),
                    )]),
                    schema_version: 1,
                    ..Default::default()
                },
            )
            .unwrap();
            seed.commit_batch().await.unwrap();
        }
        let writer = if claimed {
            WriterSession::open(store.clone(), paths.clone())
                .await
                .unwrap()
        } else {
            WriterSession::open_prepared(
                store.clone(),
                paths.clone(),
                namidb_storage::SessionCaches::shared(),
                namidb_storage::format::FormatUpgrade::Allow,
                namidb_storage::ingest::OpenBootstrap::Never,
            )
            .await
            .unwrap()
            .unwrap()
        };
        assert_eq!(writer.is_claimed(), claimed);
        (store, paths, writer)
    }

    /// G1 and G2 on the open-time build sweep. A build job left without a
    /// checkpoint or lease, written moments ago, is young by the store's
    /// clock. A host clock two days fast makes it look dead: with the probe
    /// on the sweep is refused and keeps it, with the probe off (the 3.6.0
    /// rule) it is deleted. An engine whose writer claim is still pending
    /// deletes nothing even with the probe off.
    #[tokio::test]
    async fn the_open_build_sweep_needs_the_claim_and_the_store_clock() {
        let on = SweepGuards::default();
        let off = SweepGuards {
            max_clock_skew: Duration::ZERO,
            ..on
        };
        type Clock = fn() -> chrono::DateTime<chrono::Utc>;
        let cases: [(&str, SweepGuards, Clock, bool, bool); 4] = [
            ("fast-guarded", on, fast, true, false),
            ("fast-unguarded", off, fast, true, true),
            ("synced", on, chrono::Utc::now, true, false),
            ("unclaimed", off, fast, false, false),
        ];
        for (name, guards, clock, claimed, deleted) in cases {
            let (store, paths, writer) = namespace(&format!("open-sweep-{name}"), claimed).await;
            let chunk = paths.build_chunk("job-left", "chunk-000000.bin");
            store
                .put(&chunk, PutPayload::from_static(b"chunk"))
                .await
                .unwrap();
            let metrics = Metrics::new(env!("CARGO_PKG_VERSION"), Duration::ZERO);
            let writer = Arc::new(Mutex::new(writer));
            let gate = OpenSweepGate {
                writer: Arc::downgrade(&writer),
                settings: SweepSettings {
                    guards,
                    clock: LocalClock(clock),
                    ..SweepSettings::default()
                },
                metrics: Arc::clone(&metrics),
            };
            run(
                ManifestStore::new(store.clone(), paths.clone()),
                name.to_owned(),
                None,
                OpenSweepConfig {
                    delay: Duration::ZERO,
                    max_jobs: 64,
                },
                gate,
            )
            .await;
            assert_eq!(store.head(&chunk).await.is_err(), deleted, "{name}");
            if name == "fast-guarded" {
                assert_eq!(
                    metrics.sweep_skips(crate::metrics::SweepSkip::ClockSkew),
                    1,
                    "{name}"
                );
            }
        }
    }
}
