//! Warm what a flush or a compaction publishes.
//!
//! The open-time warm-up ([`Snapshot::prefetch_read_metadata`]) runs once,
//! when a namespace opens. Every flush afterwards publishes new node and
//! edge SSTs and new full-text / vector segments, and every compaction
//! replaces them with merged ones: objects no statement has read yet. The
//! first statement after a flush or compaction (typically the first one
//! after a quiet minute, since the periodic flush and the compaction it
//! triggers run while nobody queries) then paid the cold open of all of
//! them: footers, dictionaries, version tables, one dependent round trip
//! after another.
//!
//! [`follow_published`] watches a namespace's published snapshot and, when
//! a new one adds objects, runs [`Snapshot::prefetch_published_metadata`]
//! over those objects only: the same reads the open-time warm-up makes,
//! phase 1 at full speed (it is small) and the bulk tiers inside
//! [`crate::warm::background_scope`], so they wait for running statements.
//! Memory stays within the caches the reads fill (the range cache, the SST
//! metadata cache, the reader cache), each bounded by its own budget, and
//! the bulk tiers use the same fractions of the range cache's RAM budget as
//! the open-time warm-up. `NAMIDB_WARM_PUBLISHED=0` turns it off.

use std::collections::HashSet;
use std::future::Future;
#[cfg(any(feature = "vector-index", feature = "text-index"))]
use std::sync::Arc;

use futures::StreamExt as _;
use uuid::Uuid;

use super::{
    prefetch_check, PinnedSnapshot, Snapshot, SstDescriptor, SstKind, PREFETCH_EDGE_SST_LIMIT,
    PREFETCH_NODE_SST_LIMIT,
};
use crate::cold_path::PublishedWarmSummary;
use crate::error::{Error, Result};
use crate::manifest::Manifest;

/// Ids of every SST a manifest references.
pub fn manifest_sst_ids(manifest: &Manifest) -> HashSet<Uuid> {
    manifest.ssts.iter().map(|desc| desc.id).collect()
}

impl Snapshot<'_> {
    /// Warm the read metadata of the objects of this snapshot that `known`
    /// does not list (see the module docs): node SST footers and record
    /// index pages, edge readers and bloom filters, and for every search
    /// index with a new segment, the new segments' footers, then (yielding
    /// to statements) their full-text dictionaries, version and document
    /// tables, posting heads and vector code blocks. Errors stop the pass
    /// and are returned; nothing depends on it having run.
    pub async fn prefetch_published_metadata(
        &self,
        known: &HashSet<Uuid>,
    ) -> Result<PublishedWarmSummary> {
        let fresh: HashSet<Uuid> = self
            .manifest
            .manifest
            .ssts
            .iter()
            .map(|desc| desc.id)
            .filter(|id| !known.contains(id))
            .collect();
        let mut summary = PublishedWarmSummary::default();
        if fresh.is_empty() {
            return Ok(summary);
        }
        let prefix = self.paths.namespace_prefix();
        let node_fanout = crate::warm::node_prefetch_fanout();
        let node_descs: Vec<&SstDescriptor> = self
            .manifest
            .index
            .node_descriptors()
            .into_iter()
            .map(|idx| &self.manifest.manifest.ssts[idx])
            .filter(|desc| fresh.contains(&desc.id))
            .take(PREFETCH_NODE_SST_LIMIT)
            .collect();
        let nodes = async {
            let mut opens: Vec<futures::future::BoxFuture<'_, Result<()>>> = Vec::new();
            for desc in &node_descs {
                let desc: &SstDescriptor = desc;
                let prefix = &prefix;
                opens.push(Box::pin(async move {
                    prefetch_check()?;
                    let absolute = format!("{}/{}", prefix.as_ref(), desc.path);
                    self.node_sst_metadata(desc, &absolute).await?;
                    if crate::manifest::node_locator_has_exact_records(desc) {
                        if let Some(locator) = desc
                            .node_locator
                            .as_ref()
                            .filter(|locator| locator.entry_count == desc.row_count)
                        {
                            let absolute = format!("{}/{}", prefix.as_ref(), locator.path);
                            let source = self
                                .pinned_sidecar_source(&absolute, Some(locator.size_bytes))
                                .await?;
                            crate::sst::paged_index::prefetch_node_record_index(&source).await?;
                        }
                    }
                    Ok(())
                }));
            }
            let mut opened = futures::stream::iter(opens).buffer_unordered(node_fanout.max(1));
            let mut count = 0usize;
            while let Some(result) = opened.next().await {
                result?;
                count += 1;
            }
            Ok::<_, Error>(count)
        };
        let edge_descs: Vec<&SstDescriptor> = self
            .manifest
            .manifest
            .ssts
            .iter()
            .filter(|desc| matches!(desc.kind, SstKind::EdgesFwd | SstKind::EdgesInv))
            .filter(|desc| fresh.contains(&desc.id))
            .take(PREFETCH_EDGE_SST_LIMIT)
            .collect();
        let edges = async {
            let mut opens: Vec<futures::future::BoxFuture<'_, Result<()>>> = Vec::new();
            for desc in &edge_descs {
                let desc: &SstDescriptor = desc;
                let prefix = &prefix;
                opens.push(Box::pin(async move {
                    prefetch_check()?;
                    let absolute = format!("{}/{}", prefix.as_ref(), desc.path);
                    self.bloom_filter(desc).await?;
                    self.fetch_paged_edge_reader(&absolute).await?;
                    Ok(())
                }));
            }
            let mut opened = futures::stream::iter(opens).buffer_unordered(8);
            let mut count = 0usize;
            while let Some(result) = opened.next().await {
                result?;
                count += 1;
            }
            Ok::<_, Error>(count)
        };
        let search = self.open_published_search_segments(&fresh);
        // 3.6 c-cold: the new SSTs' paged sidecars.
        let sidecars = self.prefetch_node_sidecar_navigation(&node_descs);
        let (node_ssts, edge_ssts, search, sidecars) =
            futures::try_join!(nodes, edges, search, sidecars)?;
        #[allow(unused_variables)]
        let (vector_bases, text_segments) = search;
        summary.node_ssts = node_ssts;
        summary.edge_ssts = edge_ssts;
        #[cfg(feature = "text-index")]
        {
            summary.text_segments = text_segments.len();
        }
        #[cfg(feature = "vector-index")]
        {
            summary.vector_bases = vector_bases.len();
        }
        // Phase 2, the bulk tiers, yielding to statements. Full-text
        // metadata first: it is what every full-text statement reads before
        // its first posting, and far smaller than a vector base's codes.
        summary.bulk_bytes = crate::warm::background_scope(async {
            #[allow(unused_mut)]
            let mut bytes = 0u64;
            #[cfg(feature = "text-index")]
            if !text_segments.is_empty() {
                let (meta, heads) = self.prefetch_text_metadata(&text_segments).await?;
                bytes = bytes.saturating_add(meta).saturating_add(heads);
            }
            bytes = bytes.saturating_add(self.prefetch_node_sidecar_leaves(sidecars).await?);
            #[cfg(feature = "vector-index")]
            if !vector_bases.is_empty() {
                bytes = bytes.saturating_add(self.prefetch_vector_codes(&vector_bases).await?);
            }
            Ok::<_, Error>(bytes)
        })
        .await?;
        Ok(summary)
    }

    /// Open the new segments of every search index that has one; returns
    /// the new vector bases and FT4 readers.
    async fn open_published_search_segments(
        &self,
        fresh: &HashSet<Uuid>,
    ) -> Result<(PublishedVectorBases, PublishedTextReaders)> {
        #[allow(unused_mut)]
        let mut vector_bases: PublishedVectorBases = Default::default();
        #[allow(unused_mut)]
        let mut text_segments: PublishedTextReaders = Default::default();
        #[cfg(any(feature = "text-index", feature = "vector-index"))]
        for state in &self.manifest.manifest.search_lsm {
            if !state
                .segments
                .iter()
                .any(|segment| fresh.contains(&segment.sst_id))
            {
                continue;
            }
            prefetch_check()?;
            match state.kind {
                #[cfg(feature = "text-index")]
                crate::search_lsm::SearchLsmKind::Text => {
                    text_segments.extend(
                        super::search_lsm_read::published_text_readers(
                            self,
                            &state.index_name,
                            fresh,
                        )
                        .await?,
                    );
                }
                #[cfg(feature = "vector-index")]
                crate::search_lsm::SearchLsmKind::Vector => {
                    vector_bases.extend(
                        super::search_lsm_read::published_vector_bases(
                            self,
                            &state.index_name,
                            fresh,
                        )
                        .await?,
                    );
                }
                #[allow(unreachable_patterns)]
                _ => {}
            }
        }
        #[cfg(not(any(feature = "text-index", feature = "vector-index")))]
        let _ = fresh;
        Ok((vector_bases, text_segments))
    }
}

#[cfg(feature = "vector-index")]
type PublishedVectorBases = Vec<Arc<crate::sst::vector::v5::VectorV5Reader>>;
#[cfg(not(feature = "vector-index"))]
type PublishedVectorBases = Vec<()>;
#[cfg(feature = "text-index")]
type PublishedTextReaders = Vec<Arc<crate::sst::text::v4::TextV4Reader>>;
#[cfg(not(feature = "text-index"))]
type PublishedTextReaders = Vec<()>;

/// Follow a namespace's published snapshot until `load` returns `None` (the
/// namespace is gone) and warm what each new snapshot adds (see the module
/// docs). `known` lists the SSTs already warm (the snapshot the open-time
/// warm-up read) and `known_version` its manifest version. The caller stops
/// it early by dropping the future (eviction). Polls every
/// [`crate::cold_path::warm_published_poll`]; a version that adds no SST
/// (every commit) costs one comparison of SST id sets.
pub async fn follow_published<L>(mut load: L, mut known: HashSet<Uuid>, mut known_version: u64)
where
    L: FnMut() -> Option<PinnedSnapshot> + Send,
{
    let poll = crate::cold_path::warm_published_poll();
    loop {
        tokio::time::sleep(poll).await;
        let Some(pinned) = load() else {
            return;
        };
        let version = pinned.manifest_version();
        if version == known_version {
            continue;
        }
        known_version = version;
        let ids = manifest_sst_ids(&pinned.manifest().manifest);
        if ids.is_subset(&known) {
            // Commits add no SST; a compaction that only removed some does
            // not either. Forget the removed ones.
            known = ids;
            continue;
        }
        let outcome = warm_pinned(&pinned, &known).await;
        drop(pinned);
        match outcome {
            Ok(summary) => {
                if !summary.is_empty() {
                    crate::cold_path::note_published_pass(&summary);
                    tracing::debug!(
                        version,
                        node_ssts = summary.node_ssts,
                        edge_ssts = summary.edge_ssts,
                        text_segments = summary.text_segments,
                        vector_bases = summary.vector_bases,
                        bulk_bytes = summary.bulk_bytes,
                        "warmed published read metadata"
                    );
                }
            }
            Err(error) => {
                crate::cold_path::note_published_failure();
                tracing::debug!(version, %error, "published read metadata warm-up stopped");
            }
        }
        // Whatever happened, these objects are no longer new: a failed pass
        // is not retried (statements read them on demand as before).
        known = ids;
    }
}

#[allow(clippy::manual_async_fn)] // the explicit `+ Send` bound is the point
fn warm_pinned<'a>(
    pinned: &'a PinnedSnapshot,
    known: &'a HashSet<Uuid>,
) -> impl Future<Output = Result<PublishedWarmSummary>> + Send + 'a {
    async move {
        let owned = pinned.arc();
        let snapshot = owned.borrow();
        snapshot.prefetch_published_metadata(known).await
    }
}
