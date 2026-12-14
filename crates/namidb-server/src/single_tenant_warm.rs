//! 3.6 c-cold: the open-time read-metadata warm-up and the published-state
//! warm-up for a single-tenant server.
//!
//! The multi-tenant registry warms every namespace it opens
//! (`registry::spawn_metadata_prefetch`) and then follows what each flush
//! or compaction publishes. A single-tenant server did neither: its first
//! statements paid every footer, record index, edge reader, bloom filter,
//! full-text dictionary and vector routing level one dependent round trip at
//! a time, and what a flush published stayed cold until a statement read it.
//! This runs the same two passes once the namespace is open.
//!
//! `NAMIDB_SINGLE_TENANT_WARM=0` turns it off (3.5.5 behaviour);
//! `NAMIDB_PREFETCH=0` turns off both modes' open-time warm-up and
//! `NAMIDB_WARM_PUBLISHED=0` both modes' published-state warm-up.

use std::sync::Arc;

use namidb_storage::read::SnapshotCell;
use namidb_storage::warm_status::{self, WarmStatus};

/// Env knob: `0` (or `off`/`false`/`no`) restores the single-tenant start
/// without any warm-up.
pub const SINGLE_TENANT_WARM_ENV: &str = "NAMIDB_SINGLE_TENANT_WARM";

fn env_off(name: &str) -> bool {
    matches!(
        std::env::var(name)
            .map(|value| value.trim().to_ascii_lowercase())
            .as_deref(),
        Ok("0" | "false" | "off" | "no")
    )
}

/// Whether the single-tenant warm-up runs.
pub fn single_tenant_warm_enabled() -> bool {
    !env_off(SINGLE_TENANT_WARM_ENV) && !env_off("NAMIDB_PREFETCH")
}

/// The warm-up state a single-tenant server reports in `/v0/health`
/// (3.8 W8): `off` when the warm-up does not run.
pub fn status_for_open() -> Arc<WarmStatus> {
    WarmStatus::for_open(single_tenant_warm_enabled())
}

/// Start the warm-up for the single-tenant namespace behind `cell`,
/// recording its phases on `status` (from [`status_for_open`]). Reads
/// metadata and, within their RAM budgets, the vector codes and full-text
/// metadata; seeds the label counts the manifest cannot answer (bounded,
/// see `namidb_storage::warm_status::CountSeedBudget`). Never delays a
/// statement; `/v0/health?ready=warm` waits for it. The follow loop holds
/// the cell for the process lifetime, as the server does.
pub fn spawn(cell: Arc<SnapshotCell>, namespace: String, status: Arc<WarmStatus>) {
    if !single_tenant_warm_enabled() || !status.is_on() {
        return;
    }
    crate::metrics::count_single_tenant_warm("started");
    tokio::spawn(async move {
        let pinned = cell.load();
        let opened_ids =
            namidb_storage::read::warm_published::manifest_sst_ids(&pinned.manifest().manifest);
        let opened_version = pinned.manifest_version();
        let owned = pinned.arc();
        // The open-time pass must not pin this snapshot's memtable for
        // longer than it runs.
        drop(pinned);
        let seed_cell = Arc::clone(&cell);
        let (outcome, ()) = {
            let snapshot = owned.borrow();
            tokio::join!(
                snapshot.prefetch_read_metadata_with(Some(&status)),
                warm_status::warm_count_seeds(
                    move || Some(seed_cell.load()),
                    &status,
                    warm_status::CountSeedBudget::from_env(),
                )
            )
        };
        // 3.8 (S8): then the partitions of every vector-index filter
        // property (`NAMIDB_WARM_FILTER_SETS`), on a task of their own so the
        // published-state follow below starts now. Over the flushed corpus
        // only: it pins no memtable.
        let partitions = namidb_query::filter_partition_warm(&owned.borrow());
        drop(owned);
        {
            let status = Arc::clone(&status);
            tokio::spawn(async move { warm_filter_sets(partitions, &status).await });
        }
        match outcome {
            Ok(summary) => {
                crate::metrics::count_single_tenant_warm("warmed");
                tracing::info!(
                    namespace = %namespace,
                    node_ssts = summary.node_ssts,
                    edge_ssts = summary.edge_ssts,
                    node_record_pages = summary.node_record_pages,
                    vector_indexes = summary.vector_indexes,
                    text_indexes = summary.text_indexes,
                    vector_code_bytes = summary.vector_code_bytes,
                    text_meta_bytes = summary.text_meta_bytes,
                    text_head_bytes = summary.text_head_bytes,
                    elapsed_ms = summary.elapsed.as_millis() as u64,
                    total_elapsed_ms = summary.total_elapsed.as_millis() as u64,
                    "prefetched namespace read metadata"
                );
            }
            Err(error) => {
                crate::metrics::count_single_tenant_warm("failed");
                status.fail_unfinished(warm_status::PREFETCH_PHASES, &error.to_string());
                tracing::warn!(
                    namespace = %namespace,
                    error = %error,
                    "namespace metadata prefetch stopped"
                );
            }
        }
        if !namidb_storage::cold_path::warm_published_enabled() {
            return;
        }
        namidb_storage::read::warm_published::follow_published(
            move || Some(cell.load()),
            opened_ids,
            opened_version,
        )
        .await;
    });
}

/// 3.8 (S8 with W8): the open-time filter membership partitions as the
/// [`warm_status::PHASE_FILTER_SETS`] phase of `status`: readiness waits for
/// them for at most `NAMIDB_WARM_FILTER_SETS_MAX_WAIT` (then they go on in
/// the background), so `/v0/health?ready=warm` does not answer 200 while the
/// first filtered vector searches would still wait on a partition build.
/// `None` (turned off, no vector-index filter property): the phase is
/// skipped. Never left pending: a caller that drops this future records the
/// phase itself (the registry skips it when the namespace closes).
pub(crate) async fn warm_filter_sets(
    partitions: Option<namidb_query::FilterPartitionWarm>,
    status: &WarmStatus,
) {
    const PHASE: &str = warm_status::PHASE_FILTER_SETS;
    let Some(partitions) = partitions else {
        status.skip(
            PHASE,
            "no vector-index filter property to partition (or NAMIDB_WARM_FILTER_SETS=0)",
        );
        return;
    };
    status.begin(PHASE);
    let max_wait = warm_status::filter_sets_max_wait();
    let run = partitions.run();
    tokio::pin!(run);
    let summary = tokio::select! {
        summary = &mut run => summary,
        () = tokio::time::sleep(max_wait) => {
            status.release(PHASE);
            tracing::info!(
                max_wait_ms = max_wait.as_millis() as u64,
                "filter-set warm-up past its readiness wait; it goes on in the background"
            );
            run.await
        }
    };
    status.progress(PHASE, 0, summary.built as u64);
    status.finish_with(
        PHASE,
        format!(
            "built {}, skipped {}, failed {}",
            summary.built, summary.skipped, summary.failed
        ),
    );
}
