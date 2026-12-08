//! 3.6 c-cold: warming whole paged sidecar trees into the range cache.
//!
//! A cold point lookup walks one paged sidecar per step of its plan (the
//! property sidecar for its key, the node-record tree for the row, the label
//! membership tree for the label check), and each walk is a chain of
//! dependent reads: header, internal levels, leaf, external value. The
//! open-time warm-up used to warm only the node-record tree's internal
//! levels, so the first `MATCH (n:L {key: $v})-[:R]->(m:M)` after a start
//! paid about a dozen dependent round trips, all of them navigation.
//!
//! Two tiers, both entering the range cache as the exact
//! [`ReadGranularity::Block`] entries a probe reads, fetched with a few large
//! GETs per tree ([`PinnedObjectRangeSource::prime_blocks`]):
//!
//! 1. [`warm_paged_navigation`]: the header (and a label tree's footer) and
//!    the internal levels. Small, a few pages per tree.
//! 2. [`warm_paged_leaves`]: every leaf page, and for an equality tree the
//!    postings of at most [`WARM_MAX_POSTING_BYTES`] each, so a probe needs no
//!    read at all. Bounded by the caller's byte budget, a tree at a time.
//!
//! Node records themselves (the row payload) are data and are never warmed
//! here.

use std::ops::Range;

use super::{
    external_value_range, header_range_at, page_range_at, parse_leaf, Header, LeafValue,
    PagedFormat, PagedIndexKind, HEADER_SIZE, LABEL_FOOTER_BYTES, PAGE_SIZE,
    PREFETCH_NODE_RECORD_INTERNAL_PAGES, SHORT_VALUE_MAX_BYTES, VALUE_PAGE_BYTES,
};
use crate::error::{Error, Result};
use crate::range_cache::{PinnedObjectRangeSource, ReadGranularity};

/// Largest external posting tier 2 warms (unique keys and short equality
/// postings); longer postings are read on demand.
pub const WARM_MAX_POSTING_BYTES: u32 = 4096;
/// Span of one warm-up GET.
const WARM_SPAN_BYTES: u64 = 1024 * 1024;
/// Gap a warm-up span reads through.
const WARM_MAX_GAP_BYTES: u64 = 64 * 1024;
/// Spans in flight per tree.
const WARM_PARALLEL_SPANS: usize = 4;

/// Which paged sidecar a tree is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PagedTreeShape {
    /// A unique or equality property sidecar (single or composite key).
    Property,
    /// A label membership sidecar (header plus binding footer).
    LabelMembership,
    /// The exact node-record tree of a `.nloc2` locator.
    NodeRecords,
}

/// What tier 1 learned about a tree, for tier 2.
#[derive(Debug, Clone)]
pub struct PagedLeafPlan {
    base_offset: u64,
    kind: PagedIndexKind,
    format: PagedFormat,
    leaf_count: u32,
    entry_count: u64,
    values_offset: u64,
    /// Bytes tier 1 warmed.
    pub navigation_bytes: u64,
}

impl PagedLeafPlan {
    /// What warming the tree's leaf pages charges against a budget.
    pub fn leaf_cost(&self) -> u64 {
        u64::from(self.leaf_count).saturating_mul(PAGE_SIZE as u64 + ENTRY_OVERHEAD_BYTES)
    }

    /// Estimated charge of its short postings (one cached block per key,
    /// unique-sized); zero for a tree without external postings.
    pub fn posting_cost(&self) -> u64 {
        if self.kind != PagedIndexKind::Equality {
            return 0;
        }
        if super::index_value_pages_enabled() {
            // Short postings are primed as the value pages that hold them
            // (one entry per page, not per key).
            let page = VALUE_PAGE_BYTES;
            let pages = self
                .entry_count
                .saturating_mul(UNIQUE_POSTING_BYTES)
                .div_ceil(page)
                .saturating_add(1);
            return pages.saturating_mul(page + ENTRY_OVERHEAD_BYTES);
        }
        self.entry_count
            .saturating_mul(UNIQUE_POSTING_BYTES + ENTRY_OVERHEAD_BYTES)
    }
}

/// A single-id posting.
const UNIQUE_POSTING_BYTES: u64 = 16;

async fn prime(
    source: &PinnedObjectRangeSource,
    blocks: &[Range<u64>],
) -> Result<Vec<bytes::Bytes>> {
    if blocks.is_empty() {
        return Ok(Vec::new());
    }
    source
        .prime_blocks_with_gap(
            blocks,
            WARM_SPAN_BYTES,
            WARM_MAX_GAP_BYTES,
            WARM_PARALLEL_SPANS,
        )
        .await
}

fn decode_any(bytes: &[u8]) -> Result<Header> {
    if bytes.len() < HEADER_SIZE {
        return Err(Error::invariant("invalid paged-index header"));
    }
    let kind = PagedIndexKind::from_byte(bytes[8])?;
    Header::decode(bytes, kind)
}

/// Tier 1 for the tree `shape` in `source`: header(s), a label tree's
/// footer and the internal levels (all of them when they number at most
/// [`PREFETCH_NODE_RECORD_INTERNAL_PAGES`], else the root). `Ok(None)` when
/// the object is not a range-readable V2 tree or the source has no range
/// cache (a probe then takes its own route; nothing to warm).
pub async fn warm_paged_navigation(
    source: &PinnedObjectRangeSource,
    shape: PagedTreeShape,
) -> Result<Option<PagedLeafPlan>> {
    crate::cancel::check()?;
    if !source.has_range_cache() {
        return Ok(None);
    }
    let mut bytes = 0u64;
    let (header, base_offset) = match shape {
        PagedTreeShape::Property => {
            let raw = source
                .read_range_as(header_range_at(0)?, ReadGranularity::Block)
                .await?;
            bytes += raw.len() as u64;
            let Ok(header) = decode_any(&raw) else {
                return Ok(None);
            };
            if !matches!(
                header.kind,
                PagedIndexKind::Unique | PagedIndexKind::Equality
            ) {
                return Ok(None);
            }
            (header, 0)
        }
        PagedTreeShape::LabelMembership => {
            let size = source.object_size();
            let Some(footer_start) = size.checked_sub(LABEL_FOOTER_BYTES as u64) else {
                return Ok(None);
            };
            if footer_start < HEADER_SIZE as u64 {
                return Ok(None);
            }
            // The two exact ranges the label binding check reads.
            let parts = source
                .read_ranges_as(
                    &[header_range_at(0)?, footer_start..size],
                    ReadGranularity::Block,
                )
                .await?;
            bytes += parts.iter().map(|part| part.len() as u64).sum::<u64>();
            let Some(raw) = parts.first() else {
                return Ok(None);
            };
            let Ok(header) = Header::decode(raw, PagedIndexKind::LabelMembership) else {
                return Ok(None);
            };
            (header, 0)
        }
        PagedTreeShape::NodeRecords => {
            let raw = source
                .read_range_as(header_range_at(0)?, ReadGranularity::Block)
                .await?;
            bytes += raw.len() as u64;
            let Ok(locator) = Header::decode(&raw, PagedIndexKind::NodeLocator) else {
                return Ok(None);
            };
            let base = locator.values_offset;
            let raw = source
                .read_range_as(header_range_at(base)?, ReadGranularity::Block)
                .await?;
            bytes += raw.len() as u64;
            let Ok(header) = Header::decode(&raw, PagedIndexKind::NodeRecord) else {
                return Ok(None);
            };
            (header, base)
        }
    };
    if header.format != PagedFormat::V2 {
        // V1 trees have no integrity envelope; probes read them through the
        // authoritative fallback, never these pages.
        return Ok(None);
    }
    let internal = header.leaf_count..header.page_count;
    let pages: Vec<u32> = if internal.len() as u64 <= u64::from(PREFETCH_NODE_RECORD_INTERNAL_PAGES)
        && internal.contains(&header.root_page)
    {
        internal.collect()
    } else {
        vec![header.root_page]
    };
    let ranges = pages
        .iter()
        .map(|page| page_range_at(base_offset, *page))
        .collect::<Result<Vec<_>>>()?;
    let primed = prime(source, &ranges).await?;
    bytes += primed.iter().map(|page| page.len() as u64).sum::<u64>();
    let values_offset = base_offset
        .checked_add(header.values_offset)
        .ok_or_else(|| Error::invariant("paged-index values offset overflow"))?;
    Ok(Some(PagedLeafPlan {
        base_offset,
        kind: header.kind,
        format: header.format,
        leaf_count: header.leaf_count,
        entry_count: header.entry_count,
        values_offset,
        navigation_bytes: bytes,
    }))
}

/// What tier 2 warmed for one tree.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PagedLeafWarm {
    pub leaf_pages: usize,
    pub postings: usize,
    pub bytes: u64,
}

/// Leaf pages tier 2 reads (and parses) at a time, so a tree's leaves
/// never sit in memory at once outside the cache (1 MiB).
const LEAF_CHUNK_PAGES: u32 = 256;
/// What a cached block costs beyond its bytes (its key and the cache's own
/// entry), charged against the budget so millions of short postings cannot
/// pass for a few megabytes.
const ENTRY_OVERHEAD_BYTES: u64 = 256;

/// Tier 2: every leaf page of `plan`'s tree, when [`PagedLeafPlan::leaf_cost`]
/// fits `remaining` (which is charged), then, with `postings`, the short
/// postings of an equality tree, as many as still fit, [`LEAF_CHUNK_PAGES`]
/// leaves at a time. Nothing is read when the leaves do not fit.
pub async fn warm_paged_leaves(
    source: &PinnedObjectRangeSource,
    plan: &PagedLeafPlan,
    postings: bool,
    remaining: &mut u64,
) -> Result<PagedLeafWarm> {
    let mut warmed = PagedLeafWarm::default();
    let leaf_cost = plan.leaf_cost();
    if plan.leaf_count == 0 || leaf_cost > *remaining {
        return Ok(warmed);
    }
    *remaining -= leaf_cost;
    let mut postings_fit = postings && plan.kind == PagedIndexKind::Equality;
    // Short postings go in as the value pages a probe's value read looks up
    // (see `PagedRangeSource::read_values`), each page charged once.
    let value_pages = super::index_value_pages_enabled();
    let object_size = source.object_size();
    let mut primed_value_pages: std::collections::BTreeSet<u64> = Default::default();
    let mut first = 0u32;
    while first < plan.leaf_count {
        crate::cancel::check()?;
        let end = first.saturating_add(LEAF_CHUNK_PAGES).min(plan.leaf_count);
        let ranges = (first..end)
            .map(|page| page_range_at(plan.base_offset, page))
            .collect::<Result<Vec<_>>>()?;
        first = end;
        let pages = prime(source, &ranges).await?;
        warmed.leaf_pages += pages.len();
        warmed.bytes = warmed
            .bytes
            .saturating_add((pages.len() * PAGE_SIZE) as u64);
        if !postings_fit {
            continue;
        }
        // Postings are written in key order, so a chunk's postings are
        // neighbours in the value region.
        let mut postings: Vec<Range<u64>> = Vec::new();
        let mut value_page_ranges: Vec<Range<u64>> = Vec::new();
        let mut paged_postings = 0usize;
        'pages: for page in &pages {
            // A page that fails validation is left to the probe, which
            // reports it.
            let Ok(entries) = parse_leaf(page, plan.kind, plan.format) else {
                continue;
            };
            for entry in entries {
                let LeafValue::External(offset, len, _) = entry.value else {
                    continue;
                };
                if len == 0 || len > WARM_MAX_POSTING_BYTES {
                    continue;
                }
                let range = external_value_range(plan.values_offset, offset, len as usize)?;
                if value_pages
                    && u64::from(len) <= SHORT_VALUE_MAX_BYTES
                    && range.end <= object_size
                {
                    for page in super::value_pages_covering(&range, object_size) {
                        if primed_value_pages.contains(&page.start) {
                            continue;
                        }
                        let cost = (page.end - page.start) + ENTRY_OVERHEAD_BYTES;
                        if cost > *remaining {
                            postings_fit = false;
                            break 'pages;
                        }
                        *remaining -= cost;
                        primed_value_pages.insert(page.start);
                        value_page_ranges.push(page);
                    }
                    paged_postings += 1;
                    continue;
                }
                let cost = u64::from(len) + ENTRY_OVERHEAD_BYTES;
                if cost > *remaining {
                    postings_fit = false;
                    break 'pages;
                }
                *remaining -= cost;
                postings.push(range);
            }
        }
        drop(pages);
        if !value_page_ranges.is_empty() {
            value_page_ranges.sort_by_key(|range| range.start);
            let primed = prime(source, &value_page_ranges).await?;
            warmed.postings += paged_postings;
            warmed.bytes = warmed
                .bytes
                .saturating_add(primed.iter().map(|page| page.len() as u64).sum::<u64>());
        }
        postings.sort_by_key(|range| (range.start, range.end));
        postings.dedup();
        // Priming needs disjoint blocks; overlapping postings (never written
        // by the builders) are left to the probe.
        let mut disjoint: Vec<Range<u64>> = Vec::with_capacity(postings.len());
        for range in postings {
            if disjoint.last().is_some_and(|last| range.start < last.end) {
                continue;
            }
            disjoint.push(range);
        }
        let primed = prime(source, &disjoint).await?;
        warmed.postings += primed.len();
        warmed.bytes = warmed.bytes.saturating_add(
            disjoint
                .iter()
                .map(|range| range.end - range.start)
                .sum::<u64>(),
        );
    }
    Ok(warmed)
}
