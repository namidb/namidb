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
    PREFETCH_NODE_RECORD_INTERNAL_PAGES,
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
    values_offset: u64,
    /// Bytes tier 1 warmed.
    pub navigation_bytes: u64,
}

impl PagedLeafPlan {
    /// Bytes of the tree's leaf pages.
    pub fn leaf_bytes(&self) -> u64 {
        u64::from(self.leaf_count).saturating_mul(PAGE_SIZE as u64)
    }
}

async fn prime(source: &PinnedObjectRangeSource, blocks: &[Range<u64>]) -> Result<Vec<bytes::Bytes>> {
    if blocks.is_empty() {
        return Ok(Vec::new());
    }
    source
        .prime_blocks_with_gap(blocks, WARM_SPAN_BYTES, WARM_MAX_GAP_BYTES, WARM_PARALLEL_SPANS)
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
            if !matches!(header.kind, PagedIndexKind::Unique | PagedIndexKind::Equality) {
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

/// Tier 2: every leaf page of `plan`'s tree, when they fit `remaining`
/// (which is charged), then the short postings of an equality tree, as many
/// as still fit. Nothing is read when the leaves do not fit.
pub async fn warm_paged_leaves(
    source: &PinnedObjectRangeSource,
    plan: &PagedLeafPlan,
    remaining: &mut u64,
) -> Result<PagedLeafWarm> {
    let mut warmed = PagedLeafWarm::default();
    let leaf_bytes = plan.leaf_bytes();
    if leaf_bytes == 0 || leaf_bytes > *remaining {
        return Ok(warmed);
    }
    crate::cancel::check()?;
    let ranges = (0..plan.leaf_count)
        .map(|page| page_range_at(plan.base_offset, page))
        .collect::<Result<Vec<_>>>()?;
    let pages = prime(source, &ranges).await?;
    *remaining = remaining.saturating_sub(leaf_bytes);
    warmed.leaf_pages = pages.len();
    warmed.bytes = leaf_bytes;
    if plan.kind != PagedIndexKind::Equality {
        return Ok(warmed);
    }
    let mut postings: Vec<Range<u64>> = Vec::new();
    let mut posting_bytes = 0u64;
    'pages: for page in &pages {
        // A page that fails validation is left to the probe, which reports it.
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
            let next = posting_bytes.saturating_add(u64::from(len));
            if next > *remaining {
                break 'pages;
            }
            posting_bytes = next;
            postings.push(external_value_range(
                plan.values_offset,
                offset,
                len as usize,
            )?);
        }
    }
    postings.sort_by_key(|range| (range.start, range.end));
    postings.dedup();
    // Priming needs disjoint blocks; overlapping postings (never written by
    // the builders) are left to the probe.
    let mut disjoint: Vec<Range<u64>> = Vec::with_capacity(postings.len());
    for range in postings {
        if disjoint.last().is_some_and(|last| range.start < last.end) {
            continue;
        }
        disjoint.push(range);
    }
    let charged: u64 = disjoint.iter().map(|range| range.end - range.start).sum();
    let primed = prime(source, &disjoint).await?;
    *remaining = remaining.saturating_sub(charged);
    warmed.postings = primed.len();
    warmed.bytes = warmed.bytes.saturating_add(charged);
    Ok(warmed)
}
