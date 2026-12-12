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

/// Start the warm-up for the single-tenant namespace behind `cell`. Reads
/// metadata only, in the background; never delays a statement (the bulk
/// tiers yield to running statements, see `namidb_storage::warm`). The
/// follow loop holds the cell for the process lifetime, as the server does.
pub fn spawn(cell: Arc<SnapshotCell>, namespace: String) {
    if !single_tenant_warm_enabled() {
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
        let outcome = {
            let snapshot = owned.borrow();
            snapshot.prefetch_read_metadata().await
        };
        // 3.8 (S8): then the partitions of every vector-index filter
        // property (`NAMIDB_WARM_FILTER_SETS`), on a task of their own so the
        // published-state follow below starts now. Over the flushed corpus
        // only: it pins no memtable.
        let partitions = namidb_query::filter_partition_warm(&owned.borrow());
        drop(owned);
        if let Some(partitions) = partitions {
            tokio::spawn(partitions.run());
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
