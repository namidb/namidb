//! 3.6 c-cold: warm the paged sidecars of node SSTs.
//!
//! The open-time warm-up ([`Snapshot::prefetch_read_metadata`]) and the
//! published-state warm-up warmed node SST footers, the node-record trees'
//! internal levels, edge readers and bloom filters, and search metadata, but
//! none of the paged sidecars a point lookup walks first: the property
//! sidecar of `MATCH (n:L {key: $v})` (HEAD, header, internal page, leaf,
//! posting), the record tree's leaves and the label-membership tree (HEAD,
//! header and footer, internal page, leaf). Measured on a compacted store,
//! a cold `MATCH (i:L {key: $v})-[:R]->(d:M) RETURN d.p` after a start and a
//! complete warm-up paid 13 requests in 13 dependent rounds, every one of
//! them but the two record reads navigation; the repeat paid none.
//!
//! This warms, for every node SST the caller selects:
//!
//! 1. navigation (header, label footer, internal levels) of each paged
//!    property sidecar (unique, equality, composite), the label-membership
//!    sidecar and the node-record tree, and the object HEAD every probe
//!    starts with; small, at full speed with the other metadata;
//! 2. inside [`crate::warm::background_scope`] (waiting for running
//!    statements before each tree), the leaf pages and short postings of as
//!    many of those trees as fit [`leaf_budget_bytes`], smallest first.
//!
//! Everything lands in the shared range cache, whose RAM budget bounds it and
//! which evicts it only to make room, and tier 2 first of all (see
//! [`crate::range_cache::evict_first_scope`]); the node records (the data)
//! are never read here. `NAMIDB_WARM_SIDECARS=0` restores 3.6 before this change,
//! `navigation` keeps tier 1 only.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;

use futures::StreamExt as _;

use super::{prefetch_check, Snapshot, SstDescriptor};
use crate::error::{Error, Result};
use crate::manifest::PropertyIndexFormat;
use crate::range_cache::PinnedObjectRangeSource;
use crate::sst::paged_index::{
    warm_paged_leaves, warm_paged_navigation, PagedLeafPlan, PagedTreeShape,
};

/// Env knob: `0`/`off` none, `navigation` tier 1 only, default both tiers.
pub const WARM_SIDECARS_ENV: &str = "NAMIDB_WARM_SIDECARS";

/// How far the sidecar warm-up goes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SidecarWarmMode {
    Off,
    Navigation,
    Leaves,
}

fn parse_mode(raw: Option<&str>) -> SidecarWarmMode {
    match raw
        .map(|value| value.trim().to_ascii_lowercase())
        .as_deref()
    {
        Some("0" | "off" | "false" | "no") => SidecarWarmMode::Off,
        Some("navigation" | "nav") => SidecarWarmMode::Navigation,
        _ => SidecarWarmMode::Leaves,
    }
}

/// The configured [`SidecarWarmMode`] (`NAMIDB_WARM_SIDECARS`).
pub fn sidecar_warm_mode() -> SidecarWarmMode {
    static MODE: OnceLock<SidecarWarmMode> = OnceLock::new();
    *MODE.get_or_init(|| parse_mode(std::env::var(WARM_SIDECARS_ENV).ok().as_deref()))
}

/// Env knob for [`navigation_deferred`]: `0`/`off` warms sidecar navigation
/// in phase 1 again, at full speed (3.6 rc3).
pub const WARM_SIDECAR_NAV_DEFER_ENV: &str = "NAMIDB_WARM_SIDECAR_NAV_DEFER";

/// Whether the open-time warm-up reads sidecar navigation at the start of
/// phase 2, each tree waiting for running statements, instead of in phase 1
/// beside the metadata the first statements wait for (3.6 gate 3,
/// FIELD2-8).
pub fn navigation_deferred() -> bool {
    static DEFERRED: OnceLock<bool> = OnceLock::new();
    *DEFERRED.get_or_init(|| {
        !matches!(
            std::env::var(WARM_SIDECAR_NAV_DEFER_ENV)
                .map(|value| value.trim().to_ascii_lowercase())
                .as_deref(),
            Ok("0" | "off" | "false" | "no")
        )
    })
}

/// Trees whose navigation one pass warms at once.
const NAVIGATION_FANOUT: usize = 16;
/// Trees whose leaves one pass warms at once.
const LEAF_FANOUT: usize = 4;

/// Bytes one pass may spend on leaves and postings: an eighth of the range
/// cache's RAM budget (the text tier takes a quarter, vector codes half).
pub fn leaf_budget_bytes() -> u64 {
    crate::range_cache::shared_range_cache_snapshot()
        .map_or(0, |cache| cache.ram_budget_bytes as u64 / 8)
}

static TREES: AtomicU64 = AtomicU64::new(0);
static NAVIGATION_BYTES: AtomicU64 = AtomicU64::new(0);
static LEAF_TREES: AtomicU64 = AtomicU64::new(0);
static LEAF_PAGES: AtomicU64 = AtomicU64::new(0);
static POSTINGS: AtomicU64 = AtomicU64::new(0);
static LEAF_BYTES: AtomicU64 = AtomicU64::new(0);

/// Process-wide sidecar warm-up counters.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SidecarWarmStats {
    /// Trees whose navigation was warmed.
    pub trees: u64,
    pub navigation_bytes: u64,
    /// Trees whose leaves were warmed.
    pub leaf_trees: u64,
    pub leaf_pages: u64,
    pub postings: u64,
    pub leaf_bytes: u64,
}

/// Read the counters.
pub fn stats() -> SidecarWarmStats {
    SidecarWarmStats {
        trees: TREES.load(Ordering::Relaxed),
        navigation_bytes: NAVIGATION_BYTES.load(Ordering::Relaxed),
        leaf_trees: LEAF_TREES.load(Ordering::Relaxed),
        leaf_pages: LEAF_PAGES.load(Ordering::Relaxed),
        postings: POSTINGS.load(Ordering::Relaxed),
        leaf_bytes: LEAF_BYTES.load(Ordering::Relaxed),
    }
}

/// One tree tier 1 warmed, for tier 2.
pub(crate) struct WarmedTree {
    source: PinnedObjectRangeSource,
    plan: PagedLeafPlan,
}

/// The paged sidecars of `desc`: (path relative to the namespace, size,
/// shape).
fn paged_sidecars(desc: &SstDescriptor) -> Vec<(&str, u64, PagedTreeShape)> {
    let mut out = Vec::new();
    for index in &desc.unique_property_indices {
        if let Some(paged) = &index.paged {
            out.push((
                paged.path.as_str(),
                paged.size_bytes,
                PagedTreeShape::Property,
            ));
        } else if index.format == PropertyIndexFormat::PagedV1 {
            out.push((
                index.path.as_str(),
                index.size_bytes,
                PagedTreeShape::Property,
            ));
        }
    }
    for index in &desc.equality_property_indices {
        if let Some(paged) = &index.paged {
            out.push((
                paged.path.as_str(),
                paged.size_bytes,
                PagedTreeShape::Property,
            ));
        } else if index.format == PropertyIndexFormat::PagedV1 {
            out.push((
                index.path.as_str(),
                index.size_bytes,
                PagedTreeShape::Property,
            ));
        }
    }
    for index in &desc.composite_equality_indices {
        if let Some(paged) = &index.paged {
            out.push((
                paged.path.as_str(),
                paged.size_bytes,
                PagedTreeShape::Property,
            ));
        } else if index.format == PropertyIndexFormat::PagedV1 {
            out.push((
                index.path.as_str(),
                index.size_bytes,
                PagedTreeShape::Property,
            ));
        }
    }
    if let Some(label) = &desc.label_index {
        if label.format == PropertyIndexFormat::PagedV1 {
            out.push((
                label.path.as_str(),
                label.size_bytes,
                PagedTreeShape::LabelMembership,
            ));
        }
    }
    if crate::manifest::node_locator_has_exact_records(desc) {
        if let Some(locator) = desc
            .node_locator
            .as_ref()
            .filter(|locator| locator.entry_count == desc.row_count)
        {
            out.push((
                locator.path.as_str(),
                locator.size_bytes,
                PagedTreeShape::NodeRecords,
            ));
        }
    }
    out
}

impl Snapshot<'_> {
    /// Tier 1 over the paged sidecars of `descs`: returns the trees tier 2
    /// may warm. A tree that cannot be read is skipped (a probe reads it on
    /// demand, and reports what is wrong with it); a statement-level
    /// interrupt stops the pass.
    pub(crate) async fn prefetch_node_sidecar_navigation(
        &self,
        descs: &[&SstDescriptor],
    ) -> Result<Vec<WarmedTree>> {
        // A source without a range cache warms nothing (see
        // `warm_paged_navigation`); the shared cache is created lazily by
        // the first source, so it is not checked here.
        if sidecar_warm_mode() == SidecarWarmMode::Off {
            return Ok(Vec::new());
        }
        let prefix = self.paths.namespace_prefix();
        let prefix = prefix.as_ref();
        let mut opens: Vec<futures::future::BoxFuture<'_, Result<Option<WarmedTree>>>> = Vec::new();
        for desc in descs {
            for (path, size, shape) in paged_sidecars(desc) {
                let absolute = format!("{prefix}/{path}");
                opens.push(Box::pin(async move {
                    prefetch_check()?;
                    // Inside `background_scope` (the deferred open-time
                    // pass), wait for running statements first; a no-op
                    // elsewhere.
                    let _ = crate::warm::yield_to_foreground().await;
                    let warmed = async {
                        let source = self.pinned_sidecar_source(&absolute, Some(size)).await?;
                        let plan = warm_paged_navigation(&source, shape).await?;
                        Ok::<_, Error>(plan.map(|plan| WarmedTree { source, plan }))
                    }
                    .await;
                    match warmed {
                        Ok(tree) => Ok(tree),
                        Err(error) if is_interrupt(&error) => Err(error),
                        Err(error) => {
                            tracing::debug!(path = %absolute, %error, "sidecar warm-up skipped a tree");
                            Ok(None)
                        }
                    }
                }));
            }
        }
        let mut opened = futures::stream::iter(opens).buffer_unordered(NAVIGATION_FANOUT);
        let mut trees = Vec::new();
        while let Some(result) = opened.next().await {
            if let Some(tree) = result? {
                TREES.fetch_add(1, Ordering::Relaxed);
                NAVIGATION_BYTES.fetch_add(tree.plan.navigation_bytes, Ordering::Relaxed);
                trees.push(tree);
            }
        }
        Ok(trees)
    }

    /// Tier 2 over `trees`: leaves and short postings, smallest trees
    /// first, within [`leaf_budget_bytes`]. Call inside
    /// [`crate::warm::background_scope`]: each tree waits for running
    /// statements first. Returns the bytes warmed.
    pub(crate) async fn prefetch_node_sidecar_leaves(
        &self,
        mut trees: Vec<WarmedTree>,
    ) -> Result<u64> {
        if sidecar_warm_mode() != SidecarWarmMode::Leaves || trees.is_empty() {
            return Ok(0);
        }
        // Leaves first, smallest trees first, as many as fit; then the
        // short postings of the selected equality trees, again smallest
        // first. Each tree spends at most its allowance, and the
        // allowances fit the budget, so the pass does.
        let mut budget = leaf_budget_bytes();
        trees.sort_by_key(|tree| tree.plan.leaf_cost());
        let mut selected: Vec<(WarmedTree, bool, u64)> = Vec::new();
        for tree in trees {
            let cost = tree.plan.leaf_cost();
            if cost == 0 || cost > budget {
                continue;
            }
            budget -= cost;
            selected.push((tree, false, cost));
        }
        let mut by_postings: Vec<usize> = (0..selected.len())
            .filter(|&index| selected[index].0.plan.posting_cost() > 0)
            .collect();
        by_postings.sort_by_key(|&index| selected[index].0.plan.posting_cost());
        for index in by_postings {
            let cost = selected[index].0.plan.posting_cost();
            if cost > budget {
                break;
            }
            budget -= cost;
            selected[index].1 = true;
            selected[index].2 += cost;
        }
        let warms = selected
            .into_iter()
            .map(|(tree, postings, allowance)| async move {
                prefetch_check()?;
                let _ = crate::warm::yield_to_foreground().await;
                let mut remaining = allowance;
                match warm_paged_leaves(&tree.source, &tree.plan, postings, &mut remaining).await {
                    Ok(warmed) => Ok(warmed),
                    Err(error) if is_interrupt(&error) => Err(error),
                    Err(error) => {
                        tracing::debug!(%error, "sidecar leaf warm-up skipped a tree");
                        Ok(Default::default())
                    }
                }
            });
        // 3.6 r4: leaves and postings are speculative (no statement has
        // asked for them), so they are the first entries the RAM tier
        // evicts, before the vector codes and text metadata warmed ahead of
        // them, until a statement uses them (`NAMIDB_WARM_EVICT_FIRST=0`:
        // ordinary entries, 3.6.0-rc4).
        crate::range_cache::evict_first_scope(async move {
            let mut warming = futures::stream::iter(warms).buffer_unordered(LEAF_FANOUT);
            let mut bytes = 0u64;
            while let Some(result) = warming.next().await {
                let warmed = result?;
                if warmed.leaf_pages > 0 {
                    LEAF_TREES.fetch_add(1, Ordering::Relaxed);
                }
                LEAF_PAGES.fetch_add(warmed.leaf_pages as u64, Ordering::Relaxed);
                POSTINGS.fetch_add(warmed.postings as u64, Ordering::Relaxed);
                LEAF_BYTES.fetch_add(warmed.bytes, Ordering::Relaxed);
                bytes = bytes.saturating_add(warmed.bytes);
            }
            Ok(bytes)
        })
        .await
    }
}

fn is_interrupt(error: &Error) -> bool {
    matches!(
        error,
        Error::Timeout | Error::Cancelled | Error::MemoryLimit
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mode_parsing() {
        assert_eq!(parse_mode(None), SidecarWarmMode::Leaves);
        assert_eq!(parse_mode(Some("0")), SidecarWarmMode::Off);
        assert_eq!(parse_mode(Some(" Off ")), SidecarWarmMode::Off);
        assert_eq!(parse_mode(Some("navigation")), SidecarWarmMode::Navigation);
        assert_eq!(parse_mode(Some("1")), SidecarWarmMode::Leaves);
    }
}
