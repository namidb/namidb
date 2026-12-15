//! Query-scoped Search-LSM reader coordination.
//!
//! Manifest selection is pure and lives in `search_lsm`. This module owns the
//! physical all-or-nothing boundary: it pins the barrier and every referenced
//! object before a query, opens all native readers, and reconciles their
//! version tables without retaining a corpus-sized winner map.

use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet, BinaryHeap};
use std::sync::Arc;

use object_store::path::Path;
use uuid::Uuid;

use namidb_core::{NodeId, Value};

use super::{optional_accelerator_fallback, SearchObjectRangeSource, Snapshot};
use crate::error::{Error, Result};
use crate::manifest::{SstDescriptor, VectorMetric};
use crate::search_lsm::{
    select_search_read_plan, validate_search_barrier, SearchLsmKind, SearchLsmState,
    SearchReadPlan, SearchSegmentFormat, SearchSegmentRef, SearchSegmentRole, SearchSegmentStats,
    SearchStatValue,
};
use crate::sst::search_delta::{
    SearchFilterValue, SearchVersionOperation, SearchVersionRangeSource, SearchVersionRecord,
    SearchVersionTableReader,
};
#[cfg(feature = "vector-index")]
use crate::sst::vector::v5::VectorMemberFilter;

const WINNER_PROBE_BATCH: usize = 512;
/// Version-table probe chunks one vector reconciliation keeps in flight.
#[cfg(feature = "vector-index")]
const RECONCILE_FANOUT: usize = 4;

/// [`RECONCILE_FANOUT`], or `NAMIDB_VECTOR_RECONCILE_FANOUT` (1 probes the
/// chunks one after another, as 3.5.4 did).
#[cfg(feature = "vector-index")]
fn reconcile_fanout() -> usize {
    static FANOUT: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *FANOUT.get_or_init(|| {
        std::env::var("NAMIDB_VECTOR_RECONCILE_FANOUT")
            .ok()
            .and_then(|raw| raw.trim().parse::<usize>().ok())
            .filter(|fanout| *fanout > 0)
            .unwrap_or(RECONCILE_FANOUT)
            .min(16)
    })
}
/// Segment lookups inside one query are independent object-store reads. Issuing
/// them serially turns a generation of N segments into N dependent round trips
/// before anything can be scored, which dominates cold latency far more than
/// the bytes involved. Ordered buffering keeps every fold deterministic.
const SEARCH_SEGMENT_FANOUT: usize = 16;
#[cfg(feature = "vector-index")]
const COORDINATOR_VECTOR_CANDIDATE_BYTES: usize = 512;
#[cfg(feature = "text-index")]
const COORDINATOR_TEXT_TERM_BYTES: usize = 192;
/// Candidates fetched per segment per requested hit. Reconciliation only ever
/// *removes* rows a newer segment supersedes, so a small multiple almost always
/// survives in full; the refill loop covers the case where it does not.
#[cfg(feature = "text-index")]
const TEXT_SEGMENT_OVERFETCH: usize = 4;

#[cfg(feature = "vector-index")]
#[derive(Debug)]
enum OpenedVectorSegment {
    V5Base {
        segment: SearchSegmentRef,
        reader: Arc<crate::sst::vector::v5::VectorV5Reader>,
    },
    V6 {
        segment: SearchSegmentRef,
        reader: Arc<crate::sst::vector::v6::VectorV6Reader>,
    },
}

#[cfg(feature = "vector-index")]
impl OpenedVectorSegment {
    fn segment(&self) -> &SearchSegmentRef {
        match self {
            Self::V5Base { segment, .. } | Self::V6 { segment, .. } => segment,
        }
    }

    fn local_live_count(&self) -> u64 {
        match self {
            Self::V5Base { reader, .. } => reader.point_count(),
            Self::V6 { segment, .. } => segment.live_payload_count,
        }
    }

    fn resident_metadata_bytes(&self) -> usize {
        match self {
            Self::V5Base { reader, .. } => reader.resident_metadata_bytes(),
            Self::V6 { reader, .. } => reader.resident_metadata_bytes(),
        }
    }

    fn supports_filter_property(&self, property: &str) -> bool {
        self.segment()
            .complete_filter_properties
            .binary_search_by(|candidate| candidate.as_str().cmp(property))
            .is_ok()
            && match self {
                Self::V5Base { reader, .. } => reader.supports_filter_property(property),
                Self::V6 { reader, .. } => reader.supports_filter_property(property),
            }
    }

    fn version_reader(&self) -> Option<&SearchVersionTableReader> {
        match self {
            Self::V5Base { .. } => None,
            Self::V6 { reader, .. } => Some(reader.version_reader()),
        }
    }
}

#[cfg(feature = "vector-index")]
#[derive(Debug)]
struct OpenedVectorGeneration {
    state: SearchLsmState,
    segments: Vec<OpenedVectorSegment>,
    point_count: u64,
    metric: VectorMetric,
}

#[cfg(feature = "text-index")]
#[derive(Debug)]
struct OpenedTextSegment {
    segment: SearchSegmentRef,
    reader: OpenedTextReader,
}

/// The reader of one text segment. A generation's base may still be the
/// range-readable V3 object an older engine built (wrapped in place when the
/// Search-LSM was introduced); every delta, and every base built since, is
/// FT4. The V3 base has no version table: any delta record for a document
/// supersedes the base's copy of it.
#[cfg(feature = "text-index")]
#[derive(Debug)]
enum OpenedTextReader {
    V3Base(Arc<crate::sst::text::TextIndexV3Reader>),
    V4(Arc<crate::sst::text::v4::TextV4Reader>),
}

#[cfg(feature = "text-index")]
impl OpenedTextSegment {
    fn supports_filter_property(&self, property: &str) -> bool {
        match &self.reader {
            // V3 carries no filter postings: a filtered query widens an
            // unfiltered ranked prefix instead (still natively).
            OpenedTextReader::V3Base(_) => false,
            OpenedTextReader::V4(reader) => {
                self.segment
                    .complete_filter_properties
                    .binary_search_by(|candidate| candidate.as_str().cmp(property))
                    .is_ok()
                    && reader.supports_filter_property(property)
            }
        }
    }

    fn v4(&self) -> Option<&Arc<crate::sst::text::v4::TextV4Reader>> {
        match &self.reader {
            OpenedTextReader::V3Base(_) => None,
            OpenedTextReader::V4(reader) => Some(reader),
        }
    }

    fn version_reader(&self) -> Option<&SearchVersionTableReader> {
        self.v4().map(|reader| reader.version_reader())
    }

    /// Role-relative `df` contribution: absolute for a base, signed for a
    /// delta.
    async fn term_df(&self, term: &str) -> Result<i64> {
        match &self.reader {
            OpenedTextReader::V3Base(reader) => i64::try_from(reader.term_doc_freq(term).await?)
                .map_err(|_| Error::invariant("text v3 document frequency overflows i64")),
            OpenedTextReader::V4(reader) => reader.term_delta_df(term).await,
        }
    }

    async fn expand_prefix_terms(&self, prefix: &str, limit: usize) -> Result<Vec<String>> {
        match &self.reader {
            OpenedTextReader::V3Base(reader) => reader.expand_prefix_terms(prefix, limit).await,
            OpenedTextReader::V4(reader) => reader.expand_prefix_terms(prefix, limit).await,
        }
    }

    /// Documents physically present in this segment (a V3 base still counts
    /// the ones newer deltas supersede).
    fn local_document_count(&self) -> u64 {
        match &self.reader {
            OpenedTextReader::V3Base(reader) => reader.doc_count(),
            OpenedTextReader::V4(reader) => reader.live_document_count(),
        }
    }

    fn resident_metadata_bytes(&self) -> usize {
        match &self.reader {
            OpenedTextReader::V3Base(reader) => reader.estimated_resident_bytes(),
            OpenedTextReader::V4(reader) => reader.resident_metadata_bytes(),
        }
    }
}

#[cfg(feature = "text-index")]
#[derive(Debug)]
struct OpenedTextGeneration {
    state: SearchLsmState,
    segments: Vec<OpenedTextSegment>,
    document_count: u64,
    total_document_len: u64,
}

#[cfg(feature = "text-index")]
impl OpenedTextGeneration {
    /// The compatibility barrier and every segment/footer binding have
    /// already been pinned and validated by `open_text_generation`. These
    /// additional checks prove that no winner reconciliation is necessary.
    fn authoritative_single_base(&self, dirty_ids: &[[u8; 16]]) -> Option<&OpenedTextSegment> {
        if !dirty_ids.is_empty()
            || self.state.segments.len() != 1
            || self.segments.len() != 1
            || self.state.equal_lsn_conflict_count != 0
        {
            return None;
        }
        let segment = &self.segments[0];
        let reader = segment.v4()?;
        // A singleton segment holds the whole corpus when it is either the
        // base, or the first delta of the generation (a delta applied to the
        // empty corpus at event 0). Either way its relative statistics are
        // absolute, so the only extra condition is coverage: every event of
        // the generation is in the segment or in a range proven to change no
        // indexed text. Flushes that touch no indexed property (an embedding
        // backfill, writes to other labels) only add proven-empty ranges, and
        // must not demote a complete segment to the exhaustive reconciled
        // scorer.
        let (documents, total_len) = match (segment.segment.role, segment.segment.stats) {
            (
                SearchSegmentRole::Base,
                SearchSegmentStats::Text {
                    doc_count: SearchStatValue::Absolute(documents),
                    total_len: SearchStatValue::Absolute(total_len),
                    term_df_violation_count: 0,
                },
            ) => (documents, total_len),
            (
                SearchSegmentRole::Delta,
                SearchSegmentStats::Text {
                    doc_count: SearchStatValue::Delta(documents),
                    total_len: SearchStatValue::Delta(total_len),
                    term_df_violation_count: 0,
                },
            ) => (
                u64::try_from(documents).ok()?,
                u64::try_from(total_len).ok()?,
            ),
            _ => return None,
        };
        let event_range = segment.segment.event_ranges.as_slice();
        if event_range.len() != 1
            || event_range[0].start != 0
            || !events_fully_covered(
                event_range[0],
                &self.state.proven_empty_event_ranges,
                self.state.next_event_seq,
            )
            || (segment.segment.role == SearchSegmentRole::Base
                && self.state.base_frontier != Some(event_range[0].end))
            || segment.segment.format != SearchSegmentFormat::TextV4
            || segment.segment.suppress_count != 0
            || segment.segment.equal_lsn_conflict_count != 0
            || segment.segment.mutation_count != segment.segment.live_payload_count
            || segment.segment.live_payload_count != documents
            || documents != self.document_count
            || total_len != self.total_document_len
            || reader.live_document_count() != documents
            || u64::try_from(reader.delta_docs()).ok() != Some(documents)
            || u64::try_from(reader.delta_total_len()).ok() != Some(total_len)
            || self.state.segments.first() != Some(&segment.segment)
            || reader.segment() != &segment.segment
        {
            return None;
        }
        Some(segment)
    }
}

/// Whether `segment` (starting at event 0) plus the proven-empty ranges cover
/// exactly the events `[0, next_event_seq)`, with no gap and no overlap.
#[cfg(feature = "text-index")]
fn events_fully_covered(
    segment: crate::search_lsm::SearchEventRange,
    proven_empty: &[crate::search_lsm::SearchEventRange],
    next_event_seq: u64,
) -> bool {
    if segment.start != 0 || !segment.is_valid() {
        return false;
    }
    let mut ranges = proven_empty.to_vec();
    ranges.sort_by_key(|range| range.start);
    let mut covered = segment.end;
    for range in ranges {
        if !range.is_valid() || range.start != covered {
            return false;
        }
        covered = range.end;
    }
    covered == next_event_seq && next_event_seq > 0
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum WinnerOperation {
    Live,
    Suppress,
}

impl From<SearchVersionOperation> for WinnerOperation {
    fn from(operation: SearchVersionOperation) -> Self {
        match operation {
            SearchVersionOperation::Live { .. } => Self::Live,
            SearchVersionOperation::Suppress => Self::Suppress,
        }
    }
}

#[derive(Debug)]
struct WinnerBatch {
    records: Vec<Option<SearchVersionRecord>>,
    conflict: bool,
}

/// Search-LSM routing result. `NotActive` lets the caller retain the legacy
/// base path; `Unavailable` means the selected active generation must fall
/// back atomically rather than serving a partial segment set.
#[derive(Debug)]
pub(super) enum ActiveSearch<T> {
    NotActive,
    Unavailable,
    Ready(T),
}

#[cfg(feature = "vector-index")]
#[derive(Debug)]
pub(super) struct CoordinatedVectorResult {
    pub hits: Vec<(NodeId, f32)>,
    pub point_count: u64,
    /// Exact only when every eligible candidate was exhausted; otherwise the
    /// sentinel prevents callers from claiming completeness from a partial
    /// native-filter enumeration.
    pub eligible_count: usize,
}

#[cfg(feature = "vector-index")]
#[derive(Debug)]
pub(super) enum CoordinatedVectorFilterResult {
    Applied(CoordinatedVectorResult),
    Unsupported,
}

#[cfg(any(feature = "text-index", feature = "vector-index"))]
fn active_state(
    snapshot: &Snapshot<'_>,
    kind: SearchLsmKind,
    index_name: &str,
) -> ActiveSearch<(SearchLsmState, Uuid)> {
    match select_search_read_plan(&snapshot.manifest.manifest, kind, index_name) {
        SearchReadPlan::ActiveSegments {
            state,
            barrier_sst_id,
        } => ActiveSearch::Ready((state, barrier_sst_id)),
        SearchReadPlan::Legacy { .. } | SearchReadPlan::ActiveLegacyBase { .. } => {
            ActiveSearch::NotActive
        }
        SearchReadPlan::FlatFallback(reason) => {
            tracing::debug!(
                index = index_name,
                ?kind,
                ?reason,
                "Search-LSM coordinator selected exact fallback"
            );
            ActiveSearch::Unavailable
        }
    }
}

#[cfg(any(feature = "text-index", feature = "vector-index"))]
fn unique_descriptor<'a>(
    snapshot: &'a Snapshot<'_>,
    id: Uuid,
    state: &SearchLsmState,
) -> Option<&'a SstDescriptor> {
    let mut matches = snapshot
        .manifest
        .manifest
        .ssts
        .iter()
        .filter(|descriptor| descriptor.id == id);
    let descriptor = matches.next()?;
    if matches.next().is_some()
        || descriptor.kind != state.kind.sst_kind()
        || descriptor.scope != state.index_name
    {
        return None;
    }
    Some(descriptor)
}

#[cfg(any(feature = "text-index", feature = "vector-index"))]
async fn pin_descriptor(
    snapshot: &Snapshot<'_>,
    descriptor: &SstDescriptor,
) -> Result<Option<Arc<SearchObjectRangeSource>>> {
    crate::cancel::check()?;
    let absolute = format!(
        "{}/{}",
        snapshot.paths.namespace_prefix().as_ref(),
        descriptor.path
    );
    let path = Path::from(absolute.as_str());
    // Search SSTs live at create-only UUID paths: reuse this process's
    // earlier stat of the object instead of a HEAD round trip per segment and
    // barrier on every query (a failed read through the source drops it).
    let meta = match crate::range_cache::head_create_only(&snapshot.store, &path).await {
        Ok(meta) => meta,
        Err(error) => {
            let error = Error::ObjectStore(error);
            if optional_accelerator_fallback(&error) {
                tracing::warn!(
                    path = %descriptor.path,
                    error = %error,
                    "Search-LSM object disappeared; falling back atomically"
                );
                return Ok(None);
            }
            return Err(error);
        }
    };
    if meta.location != path || meta.size != descriptor.size_bytes {
        tracing::warn!(
            path = %descriptor.path,
            manifest_size = descriptor.size_bytes,
            object_size = meta.size,
            "Search-LSM object identity/size disagrees with descriptor"
        );
        return Ok(None);
    }
    match SearchObjectRangeSource::new(snapshot.store.clone(), meta).await {
        Ok(source) => Ok(Some(Arc::new(source))),
        Err(error) if optional_accelerator_fallback(&error) => {
            tracing::warn!(
                path = %descriptor.path,
                error = %error,
                "Search-LSM object could not be generation-pinned"
            );
            Ok(None)
        }
        Err(error) => Err(error),
    }
}

#[cfg(any(feature = "text-index", feature = "vector-index"))]
async fn validate_and_pin_generation_barrier(
    snapshot: &Snapshot<'_>,
    state: &SearchLsmState,
    barrier_sst_id: Uuid,
) -> Result<bool> {
    let Some(descriptor) = unique_descriptor(snapshot, barrier_sst_id, state) else {
        return Ok(false);
    };
    let Some(source) = pin_descriptor(snapshot, descriptor).await? else {
        return Ok(false);
    };
    let body = match source.read(0..source.file_len()).await {
        Ok(body) => body,
        Err(error) if optional_accelerator_fallback(&error) => return Ok(false),
        Err(error) => return Err(error),
    };
    if body.len() as u64 != descriptor.size_bytes {
        return Ok(false);
    }
    if let Err(error) = validate_search_barrier(state, &body) {
        tracing::warn!(
            index = %state.index_name,
            generation = %state.generation_id,
            error = %error,
            "Search-LSM barrier validation failed"
        );
        return Ok(false);
    }
    Ok(true)
}

fn apply_stat(role: SearchSegmentRole, current: u64, value: SearchStatValue) -> Option<u64> {
    match (role, value) {
        (SearchSegmentRole::Base, SearchStatValue::Absolute(value)) => Some(value),
        (SearchSegmentRole::Delta, SearchStatValue::Delta(delta)) if delta >= 0 => {
            current.checked_add(delta as u64)
        }
        (SearchSegmentRole::Delta, SearchStatValue::Delta(delta)) => {
            current.checked_sub(delta.unsigned_abs())
        }
        _ => None,
    }
}

fn vector_live_count(state: &SearchLsmState) -> Option<u64> {
    let mut live = 0u64;
    for segment in &state.segments {
        let SearchSegmentStats::Vector { live_count } = segment.stats else {
            return None;
        };
        live = apply_stat(segment.role, live, live_count)?;
    }
    Some(live)
}

fn text_live_stats(state: &SearchLsmState) -> Option<(u64, u64)> {
    let (mut documents, mut total_len) = (0u64, 0u64);
    for segment in &state.segments {
        let SearchSegmentStats::Text {
            doc_count,
            total_len: segment_len,
            term_df_violation_count: 0,
        } = segment.stats
        else {
            return None;
        };
        documents = apply_stat(segment.role, documents, doc_count)?;
        total_len = apply_stat(segment.role, total_len, segment_len)?;
        if documents == 0 && total_len != 0 {
            return None;
        }
    }
    Some((documents, total_len))
}

fn metadata_fits_workspace(bytes: usize) -> bool {
    bytes <= crate::search_workspace::shared_search_workspace().capacity_bytes()
}

/// Open one segment of an active vector generation. `Ok(None)` is an exact
/// fallback (missing/corrupt optional object), never an error.
#[cfg(feature = "vector-index")]
async fn open_vector_segment(
    snapshot: &Snapshot<'_>,
    state: &SearchLsmState,
    segment: &crate::search_lsm::SearchSegmentRef,
    catalog: &crate::manifest::VectorIndexDescriptor,
) -> Result<Option<OpenedVectorSegment>> {
    let Some(descriptor) = unique_descriptor(snapshot, segment.sst_id, state) else {
        return Ok(None);
    };
    // A clustered base is immutable at a create-only path and its reader
    // retains only the centroid footer: reuse it across queries instead of
    // paying a HEAD plus the footer read (~1 MiB at 400k x 1024d) each time.
    let cache_key = format!(
        "{}/{}",
        snapshot.paths.namespace_prefix().as_ref(),
        descriptor.path
    );
    if segment.format == SearchSegmentFormat::VectorV5Base {
        if let Some(reader) = snapshot
            .cache
            .as_ref()
            .and_then(|cache| cache.get_vector_v5_reader(&cache_key))
        {
            let wrapped = super::VectorSearchIndex::Ranged(reader.clone());
            if reader.file_len() == descriptor.size_bytes
                && super::active_vector_base_matches(&wrapped, descriptor, segment)
            {
                return Ok(Some(OpenedVectorSegment::V5Base {
                    segment: segment.clone(),
                    reader,
                }));
            }
        }
    }
    let Some(source) = pin_descriptor(snapshot, descriptor).await? else {
        return Ok(None);
    };
    let opened = match segment.format {
        SearchSegmentFormat::VectorV5Base => {
            let source: Arc<dyn crate::sst::vector::v5::VectorV5RangeSource> = source;
            let reader =
                match crate::sst::vector::v5::VectorV5Reader::open(source, descriptor.size_bytes)
                    .await
                {
                    Ok(reader) => Arc::new(reader),
                    Err(error) if optional_accelerator_fallback(&error) => {
                        tracing::warn!(
                            path = %descriptor.path,
                            error = %error,
                            "Search-LSM V5 base validation failed"
                        );
                        return Ok(None);
                    }
                    Err(error) => return Err(error),
                };
            let wrapped = super::VectorSearchIndex::Ranged(reader.clone());
            if !super::active_vector_base_matches(&wrapped, descriptor, segment) {
                return Ok(None);
            }
            // A base written before the RaBitQ section serves through its
            // int8 pages; the planner rebuilds it (memory-gated) to add one.
            if reader.rabitq_absent() {
                crate::sst::vector::v5::note_base_without_rabitq(&descriptor.path);
            }
            if let Some(cache) = snapshot.cache.as_ref() {
                cache.insert_vector_v5_reader(cache_key, reader.clone());
            }
            OpenedVectorSegment::V5Base {
                segment: segment.clone(),
                reader,
            }
        }
        SearchSegmentFormat::VectorV6 => {
            let source: Arc<dyn SearchVersionRangeSource> = source;
            let reader = match crate::sst::vector::v6::VectorV6Reader::open(
                source,
                descriptor.size_bytes,
                state,
                segment,
                catalog,
            )
            .await
            {
                Ok(reader) => Arc::new(reader),
                Err(error) if optional_accelerator_fallback(&error) => {
                    tracing::warn!(
                        path = %descriptor.path,
                        error = %error,
                        "Search-LSM VG6 footer/lineage validation failed"
                    );
                    return Ok(None);
                }
                Err(error) => return Err(error),
            };
            OpenedVectorSegment::V6 {
                segment: segment.clone(),
                reader,
            }
        }
        _ => return Ok(None),
    };
    Ok(Some(opened))
}

#[cfg(feature = "vector-index")]
async fn open_vector_generation(
    snapshot: &Snapshot<'_>,
    index_name: &str,
) -> Result<ActiveSearch<OpenedVectorGeneration>> {
    let (state, barrier_sst_id) = match active_state(snapshot, SearchLsmKind::Vector, index_name) {
        ActiveSearch::NotActive => return Ok(ActiveSearch::NotActive),
        ActiveSearch::Unavailable => return Ok(ActiveSearch::Unavailable),
        ActiveSearch::Ready(value) => value,
    };
    if !validate_and_pin_generation_barrier(snapshot, &state, barrier_sst_id).await? {
        return Ok(ActiveSearch::Unavailable);
    }
    let mut catalog_matches = snapshot
        .manifest
        .manifest
        .vector_indexes
        .iter()
        .filter(|descriptor| descriptor.name == index_name);
    let Some(catalog) = catalog_matches.next() else {
        return Ok(ActiveSearch::Unavailable);
    };
    if catalog_matches.next().is_some() {
        return Ok(ActiveSearch::Unavailable);
    }
    let catalog = catalog.clone();
    let point_count = match vector_live_count(&state) {
        Some(value) => value,
        None => return Ok(ActiveSearch::Unavailable),
    };
    let mut segments = Vec::with_capacity(state.segments.len());
    let mut resident_bytes = segments
        .capacity()
        .saturating_mul(std::mem::size_of::<OpenedVectorSegment>());
    // Segment footers are independent reads: open them concurrently so a
    // generation costs one round trip of footers, not one per segment.
    let opens = state
        .segments
        .iter()
        .map(|segment| open_vector_segment(snapshot, &state, segment, &catalog))
        .collect::<Vec<_>>();
    let opened_segments: Vec<Result<Option<OpenedVectorSegment>>> = {
        use futures::StreamExt as _;
        futures::stream::iter(opens)
            .buffered(SEARCH_SEGMENT_FANOUT)
            .collect()
            .await
    };
    for opened in opened_segments {
        let Some(opened) = opened? else {
            return Ok(ActiveSearch::Unavailable);
        };
        resident_bytes = match resident_bytes.checked_add(opened.resident_metadata_bytes()) {
            Some(value) => value,
            None => return Ok(ActiveSearch::Unavailable),
        };
        if !metadata_fits_workspace(resident_bytes) {
            tracing::warn!(
                index = index_name,
                resident_bytes,
                "Search-LSM vector metadata exceeds query workspace"
            );
            return Ok(ActiveSearch::Unavailable);
        }
        segments.push(opened);
    }
    if segments.len() != state.segments.len()
        || segments
            .iter()
            .any(|segment| segment.segment().sst_id.is_nil())
    {
        return Ok(ActiveSearch::Unavailable);
    }
    Ok(ActiveSearch::Ready(OpenedVectorGeneration {
        state,
        segments,
        point_count,
        metric: catalog.metric,
    }))
}

/// Open every active vector and text generation of `snapshot` once, so the
/// next query finds segment metadata resident: object stats, vector base
/// footers (centroid and routing levels, kept by the reader cache) and the
/// barrier and FT4 dictionary blocks (kept by the range cache, in memory and
/// on the disk tier when one is configured). Each generation is bounded by
/// the same metadata-in-workspace check a query applies. Returns how many
/// vector and text generations it opened, and the indexes served by a single
/// legacy-format base instead (the caller warms those through the base path).
pub(super) async fn prefetch_search_metadata(
    snapshot: &Snapshot<'_>,
    #[cfg(feature = "vector-index")] bases: &mut Vec<Arc<crate::sst::vector::v5::VectorV5Reader>>,
    #[cfg(feature = "text-index")] text_segments: &mut Vec<Arc<crate::sst::text::v4::TextV4Reader>>,
) -> Result<(usize, usize, Vec<(SearchLsmKind, String)>)> {
    #[allow(unused_mut)]
    let mut not_active = Vec::new();
    #[allow(unused_mut)]
    let mut vectors = 0usize;
    #[cfg(feature = "vector-index")]
    for index in &snapshot.manifest.manifest.vector_indexes {
        crate::cancel::check()?;
        match open_vector_generation(snapshot, &index.name).await? {
            ActiveSearch::Ready(generation) => {
                vectors += 1;
                for segment in &generation.segments {
                    if let OpenedVectorSegment::V5Base { reader, .. } = segment {
                        bases.push(reader.clone());
                    }
                }
            }
            ActiveSearch::NotActive => not_active.push((SearchLsmKind::Vector, index.name.clone())),
            ActiveSearch::Unavailable => {}
        }
    }
    #[allow(unused_mut)]
    let mut texts = 0usize;
    #[cfg(feature = "text-index")]
    for index in &snapshot.manifest.manifest.text_indexes {
        crate::cancel::check()?;
        match open_text_generation(snapshot, &index.name).await? {
            ActiveSearch::Ready(generation) => {
                texts += 1;
                for segment in &generation.segments {
                    if let OpenedTextReader::V4(reader) = &segment.reader {
                        text_segments.push(reader.clone());
                    }
                }
            }
            ActiveSearch::NotActive => not_active.push((SearchLsmKind::Text, index.name.clone())),
            ActiveSearch::Unavailable => {}
        }
    }
    Ok((vectors, texts, not_active))
}

/// The FT4 readers of `index_name`'s active generation whose segment is one
/// of `segment_ids`, opened as a query opens them (kept by the reader
/// cache): what [`super::Snapshot::prefetch_published_metadata`] warms after
/// a flush or compaction published those segments.
#[cfg(feature = "text-index")]
pub(super) async fn published_text_readers(
    snapshot: &Snapshot<'_>,
    index_name: &str,
    segment_ids: &std::collections::HashSet<Uuid>,
) -> Result<Vec<Arc<crate::sst::text::v4::TextV4Reader>>> {
    let ActiveSearch::Ready(generation) = open_text_generation(snapshot, index_name).await? else {
        return Ok(Vec::new());
    };
    Ok(generation
        .segments
        .iter()
        .filter(|segment| segment_ids.contains(&segment.segment.sst_id))
        .filter_map(|segment| match &segment.reader {
            OpenedTextReader::V4(reader) => Some(reader.clone()),
            OpenedTextReader::V3Base(_) => None,
        })
        .collect())
}

/// The V5 bases of `index_name`'s active vector generation whose segment is
/// one of `segment_ids` (see [`published_text_readers`]).
#[cfg(feature = "vector-index")]
pub(super) async fn published_vector_bases(
    snapshot: &Snapshot<'_>,
    index_name: &str,
    segment_ids: &std::collections::HashSet<Uuid>,
) -> Result<Vec<Arc<crate::sst::vector::v5::VectorV5Reader>>> {
    let ActiveSearch::Ready(generation) = open_vector_generation(snapshot, index_name).await?
    else {
        return Ok(Vec::new());
    };
    Ok(generation
        .segments
        .iter()
        .filter_map(|segment| match segment {
            OpenedVectorSegment::V5Base { segment, reader }
                if segment_ids.contains(&segment.sst_id) =>
            {
                Some(reader.clone())
            }
            _ => None,
        })
        .collect())
}

#[cfg(feature = "text-index")]
async fn open_text_generation(
    snapshot: &Snapshot<'_>,
    index_name: &str,
) -> Result<ActiveSearch<OpenedTextGeneration>> {
    open_text_generation_with(snapshot, index_name, false).await
}

/// [`open_text_generation`]; with `legacy_base`, a generation whose only
/// segment is a wrapped V3 base opens here too (instead of `NotActive`,
/// which sends the caller to the legacy base reader). A read that merges
/// unflushed documents needs the generation's coordinator for that.
#[cfg(feature = "text-index")]
async fn open_text_generation_with(
    snapshot: &Snapshot<'_>,
    index_name: &str,
    legacy_base: bool,
) -> Result<ActiveSearch<OpenedTextGeneration>> {
    open_text_generation_mode(snapshot, index_name, legacy_base, TextOpenMode::from_env()).await
}

/// How [`open_text_generation_mode`] opens a generation's segments.
#[cfg(feature = "text-index")]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct TextOpenMode {
    /// Open every segment concurrently (up to [`SEARCH_SEGMENT_FANOUT`])
    /// and overlap the opens with the barrier check. Off: the barrier
    /// first, then one segment at a time (3.5.4).
    fanout: bool,
    /// Reuse FT4 readers kept in the process-wide SST cache across
    /// statements, and keep the ones this open makes.
    reader_cache: bool,
}

#[cfg(all(test, feature = "text-index"))]
tokio::task_local! {
    /// Tests pin the open mode (and optionally the workspace capacity the
    /// resident check uses) for one task instead of the environment.
    static TEST_TEXT_OPEN: (TextOpenMode, Option<usize>);
}

#[cfg(feature = "text-index")]
impl TextOpenMode {
    fn from_env() -> Self {
        #[cfg(test)]
        if let Ok((mode, _)) = TEST_TEXT_OPEN.try_with(|value| *value) {
            return mode;
        }
        Self {
            fanout: crate::warm::text_segment_open_fanout(),
            reader_cache: crate::warm::text_reader_cache_enabled(),
        }
    }

    #[cfg(test)]
    const LEGACY: Self = Self {
        fanout: false,
        reader_cache: false,
    };
}

#[cfg(feature = "text-index")]
async fn open_text_generation_mode(
    snapshot: &Snapshot<'_>,
    index_name: &str,
    legacy_base: bool,
    mode: TextOpenMode,
) -> Result<ActiveSearch<OpenedTextGeneration>> {
    let active = match active_state(snapshot, SearchLsmKind::Text, index_name) {
        ActiveSearch::NotActive if legacy_base => {
            match select_search_read_plan(
                &snapshot.manifest.manifest,
                SearchLsmKind::Text,
                index_name,
            ) {
                SearchReadPlan::ActiveLegacyBase {
                    state,
                    barrier_sst_id,
                    ..
                } => ActiveSearch::Ready((state, barrier_sst_id)),
                _ => ActiveSearch::NotActive,
            }
        }
        other => other,
    };
    let (state, barrier_sst_id) = match active {
        ActiveSearch::NotActive => return Ok(ActiveSearch::NotActive),
        ActiveSearch::Unavailable => return Ok(ActiveSearch::Unavailable),
        ActiveSearch::Ready(value) => value,
    };
    crate::warm::note_text_generation_open(mode.fanout);
    let stats = text_live_stats(&state);
    let segments = if mode.fanout && stats.is_some() {
        // The barrier is one whole-object read, independent of the
        // segments: run both at once. The barrier still decides first: when
        // it fails the generation is unavailable whatever the segments did
        // (their errors included), exactly as when it ran alone first.
        let barrier = validate_and_pin_generation_barrier(snapshot, &state, barrier_sst_id);
        let opens = open_text_segments_fanout(snapshot, &state, index_name, mode);
        futures::pin_mut!(barrier, opens);
        match futures::future::select(barrier, opens).await {
            futures::future::Either::Left((barrier, opens)) => {
                if !barrier? {
                    return Ok(ActiveSearch::Unavailable);
                }
                opens.await
            }
            futures::future::Either::Right((opened, barrier)) => {
                if !barrier.await? {
                    return Ok(ActiveSearch::Unavailable);
                }
                opened
            }
        }
    } else {
        if !validate_and_pin_generation_barrier(snapshot, &state, barrier_sst_id).await? {
            return Ok(ActiveSearch::Unavailable);
        }
        if stats.is_none() {
            return Ok(ActiveSearch::Unavailable);
        }
        open_text_segments_serial(snapshot, &state, index_name, mode).await
    };
    let Some((document_count, total_document_len)) = stats else {
        return Ok(ActiveSearch::Unavailable);
    };
    let Some(segments) = segments? else {
        return Ok(ActiveSearch::Unavailable);
    };
    if segments.len() != state.segments.len() {
        return Ok(ActiveSearch::Unavailable);
    }
    Ok(ActiveSearch::Ready(OpenedTextGeneration {
        state,
        segments,
        document_count,
        total_document_len,
    }))
}

/// Running resident-metadata total of a generation's opened segments, with
/// the workspace check every open applies after each segment.
#[cfg(feature = "text-index")]
struct TextResidentBudget {
    bytes: usize,
}

#[cfg(feature = "text-index")]
impl TextResidentBudget {
    fn new(segments: usize) -> Self {
        Self {
            bytes: segments.saturating_mul(std::mem::size_of::<OpenedTextSegment>()),
        }
    }

    /// Add one opened segment; `false` when the generation no longer fits.
    fn admit(&mut self, index_name: &str, opened: &OpenedTextSegment) -> bool {
        self.bytes = match self.bytes.checked_add(opened.resident_metadata_bytes()) {
            Some(value) => value,
            None => return false,
        };
        #[cfg(test)]
        let fits = match TEST_TEXT_OPEN.try_with(|value| value.1) {
            Ok(Some(capacity)) => self.bytes <= capacity,
            _ => metadata_fits_workspace(self.bytes),
        };
        #[cfg(not(test))]
        let fits = metadata_fits_workspace(self.bytes);
        if !fits {
            if matches!(opened.reader, OpenedTextReader::V4(_)) {
                tracing::warn!(
                    index = index_name,
                    resident_bytes = self.bytes,
                    "Search-LSM text metadata exceeds query workspace"
                );
            }
            return false;
        }
        true
    }
}

/// Open every segment, one at a time, stopping at the first that cannot
/// serve (`Ok(None)`). The 3.5.4 order.
#[cfg(feature = "text-index")]
async fn open_text_segments_serial(
    snapshot: &Snapshot<'_>,
    state: &SearchLsmState,
    index_name: &str,
    mode: TextOpenMode,
) -> Result<Option<Vec<OpenedTextSegment>>> {
    let mut segments = Vec::with_capacity(state.segments.len());
    let mut budget = TextResidentBudget::new(segments.capacity());
    for (position, segment) in state.segments.iter().enumerate() {
        let Some(opened) = open_text_segment(snapshot, state, position, segment, mode).await?
        else {
            return Ok(None);
        };
        if !budget.admit(index_name, &opened) {
            return Ok(None);
        }
        segments.push(opened);
    }
    Ok(Some(segments))
}

/// [`open_text_segments_serial`] with up to [`SEARCH_SEGMENT_FANOUT`]
/// segment opens in flight. Results are consumed in segment order and the
/// stream is dropped at the first segment that cannot serve or that leaves
/// the workspace budget, so the outcome (including which error surfaces)
/// is the serial one; at most [`SEARCH_SEGMENT_FANOUT`] footers beyond the
/// budget are ever held at once.
#[cfg(feature = "text-index")]
async fn open_text_segments_fanout(
    snapshot: &Snapshot<'_>,
    state: &SearchLsmState,
    index_name: &str,
    mode: TextOpenMode,
) -> Result<Option<Vec<OpenedTextSegment>>> {
    use futures::StreamExt as _;
    // Collected eagerly: see `probe_winners` for why no closure may sit in
    // the stream type.
    let opens = state
        .segments
        .iter()
        .enumerate()
        .map(|(position, segment)| open_text_segment(snapshot, state, position, segment, mode))
        .collect::<Vec<_>>();
    let mut opened_stream = futures::stream::iter(opens).buffered(SEARCH_SEGMENT_FANOUT);
    let mut segments = Vec::with_capacity(state.segments.len());
    let mut budget = TextResidentBudget::new(segments.capacity());
    while let Some(opened) = opened_stream.next().await {
        let Some(opened) = opened? else {
            return Ok(None);
        };
        if !budget.admit(index_name, &opened) {
            return Ok(None);
        }
        segments.push(opened);
    }
    Ok(Some(segments))
}

/// Open the segment at `position` of `state`. `Ok(None)` is an exact
/// fallback (missing, mismatched or corrupt optional object), never an
/// error.
#[cfg(feature = "text-index")]
async fn open_text_segment(
    snapshot: &Snapshot<'_>,
    state: &SearchLsmState,
    position: usize,
    segment: &SearchSegmentRef,
    mode: TextOpenMode,
) -> Result<Option<OpenedTextSegment>> {
    let Some(descriptor) = unique_descriptor(snapshot, segment.sst_id, state) else {
        return Ok(None);
    };
    if segment.format == SearchSegmentFormat::TextV3Base {
        // Only as the generation's base, bound to the descriptor and
        // statistics its wrap recorded.
        if position != 0 || segment.role != SearchSegmentRole::Base {
            return Ok(None);
        }
        let reader = match snapshot.fetch_text_search_index(descriptor).await {
            Ok(Some(index @ super::TextSearchIndex::Ranged(_)))
                if super::active_text_base_matches(&index, descriptor, segment) =>
            {
                match index {
                    super::TextSearchIndex::Ranged(reader) => reader,
                    super::TextSearchIndex::Legacy(_) => unreachable!("matched Ranged"),
                }
            }
            Ok(_) => {
                tracing::warn!(
                    path = %descriptor.path,
                    "Search-LSM V3 text base does not match its binding; falling back"
                );
                return Ok(None);
            }
            Err(error) if optional_accelerator_fallback(&error) => return Ok(None),
            Err(error) => return Err(error),
        };
        return Ok(Some(OpenedTextSegment {
            segment: segment.clone(),
            reader: OpenedTextReader::V3Base(reader),
        }));
    }
    if segment.format != SearchSegmentFormat::TextV4 {
        return Ok(None);
    }
    // An FT4 segment lives at a create-only path, so an opened reader stays
    // valid for as long as the object is referenced. Reuse it when it is
    // bound to this very generation and segment reference: no HEAD, no
    // footer read or decode, and its decoded dictionary blocks carry over.
    let cache = if mode.reader_cache {
        snapshot.cache.as_ref()
    } else {
        None
    };
    let cache_key = cache.map(|_| {
        format!(
            "{}/{}",
            snapshot.paths.namespace_prefix().as_ref(),
            descriptor.path
        )
    });
    if let (Some(cache), Some(key)) = (cache, cache_key.as_deref()) {
        match cache.get_text_v4_reader(key) {
            Some(reader)
                if reader.file_len() == descriptor.size_bytes
                    && reader.rebinds_to(state, segment) =>
            {
                crate::warm::note_text_reader_lookup(crate::warm::ReaderLookup::Hit);
                return Ok(Some(OpenedTextSegment {
                    segment: segment.clone(),
                    reader: OpenedTextReader::V4(reader),
                }));
            }
            Some(_) => crate::warm::note_text_reader_lookup(crate::warm::ReaderLookup::RebindMiss),
            None => crate::warm::note_text_reader_lookup(crate::warm::ReaderLookup::Miss),
        }
    }
    let Some(source) = pin_descriptor(snapshot, descriptor).await? else {
        return Ok(None);
    };
    let source: Arc<dyn SearchVersionRangeSource> = source;
    let reader = match crate::sst::text::v4::TextV4Reader::open(
        source,
        descriptor.size_bytes,
        state,
        segment,
    )
    .await
    {
        Ok(reader) => Arc::new(reader),
        Err(error) if optional_accelerator_fallback(&error) => {
            tracing::warn!(
                path = %descriptor.path,
                error = %error,
                "Search-LSM FT4 footer/lineage validation failed"
            );
            return Ok(None);
        }
        Err(error) => return Err(error),
    };
    if let (Some(cache), Some(key)) = (cache, cache_key) {
        cache.insert_text_v4_reader(key, reader.clone());
    }
    Ok(Some(OpenedTextSegment {
        segment: segment.clone(),
        reader: OpenedTextReader::V4(reader),
    }))
}

async fn probe_winners<'a>(
    readers_newest_first: impl IntoIterator<Item = &'a SearchVersionTableReader>,
    node_ids: &[[u8; 16]],
) -> Result<WinnerBatch> {
    use futures::{StreamExt, TryStreamExt};

    // Collected eagerly: a borrowing closure inside the opaque stream type
    // would carry a higher-ranked `FnOnce` obligation that rustc rejects once
    // this future crosses the executor's `Send` boundary (rust-lang/rust
    // #102211). A `Vec` of already-constructed futures has no closure in its
    // type at all.
    let probes = futures::stream::iter(
        readers_newest_first
            .into_iter()
            .map(|reader| reader.point_probe_many(node_ids))
            .collect::<Vec<_>>(),
    )
    .buffered(SEARCH_SEGMENT_FANOUT)
    .try_collect::<Vec<_>>()
    .await?;

    let mut records = vec![None; node_ids.len()];
    let mut conflict = false;
    // Ordered buffering preserved newest-first, so the merge is unchanged.
    for probed in probes {
        if probed.len() != node_ids.len() {
            return Err(Error::invariant(
                "Search-LSM winner probe returned the wrong record count",
            ));
        }
        for ((winner, candidate), expected_node_id) in records.iter_mut().zip(probed).zip(node_ids)
        {
            let Some(candidate) = candidate else {
                continue;
            };
            if candidate.node_id != *expected_node_id {
                return Err(Error::invariant(
                    "Search-LSM winner probe returned a record for the wrong NodeId",
                ));
            }
            conflict |= merge_winner_record(winner, candidate);
        }
    }
    Ok(WinnerBatch { records, conflict })
}

fn merge_winner_record(
    winner: &mut Option<SearchVersionRecord>,
    candidate: SearchVersionRecord,
) -> bool {
    match winner {
        None => {
            *winner = Some(candidate);
            false
        }
        Some(current) if candidate.lsn > current.lsn => {
            *winner = Some(candidate);
            false
        }
        Some(current) if candidate.lsn < current.lsn => false,
        Some(current) => {
            candidate.payload_fingerprint != current.payload_fingerprint
                || WinnerOperation::from(candidate.operation)
                    != WinnerOperation::from(current.operation)
        }
    }
}

fn versioned_candidate_wins(
    candidate_id: [u8; 16],
    candidate_lsn: u64,
    candidate_fingerprint: u64,
    winner: Option<SearchVersionRecord>,
) -> bool {
    winner.is_some_and(|winner| {
        winner.node_id == candidate_id
            && winner.lsn == candidate_lsn
            && winner.payload_fingerprint == candidate_fingerprint
            && matches!(winner.operation, SearchVersionOperation::Live { .. })
    })
}

#[cfg(feature = "vector-index")]
#[derive(Debug, Clone, Copy)]
enum VectorCandidateVersion {
    V5Base,
    Versioned { lsn: u64, fingerprint: u64 },
}

#[cfg(feature = "vector-index")]
#[derive(Debug, Clone, Copy)]
struct VectorCandidate {
    node_id: [u8; 16],
    score: f32,
    version: VectorCandidateVersion,
}

#[cfg(feature = "vector-index")]
#[derive(Debug)]
struct SegmentVectorCandidates {
    hits: Vec<VectorCandidate>,
    eligible_rows_seen: usize,
    /// `eligible_rows_seen` counts only the rows inside the pages actually
    /// probed. It is a segment-wide total — and therefore usable as an
    /// exhaustion proof — only when every page was probed. An approximate
    /// probe that happens to see few eligible rows and return all of them
    /// proves nothing about the rows it never looked at.
    probed_all_pages: bool,
}

#[cfg(feature = "vector-index")]
#[derive(Debug, Clone, Copy)]
struct RankedVectorHit {
    node_id: NodeId,
    score: f32,
    higher_is_better: bool,
}

#[cfg(feature = "vector-index")]
impl PartialEq for RankedVectorHit {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

#[cfg(feature = "vector-index")]
impl Eq for RankedVectorHit {}

#[cfg(feature = "vector-index")]
impl PartialOrd for RankedVectorHit {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

#[cfg(feature = "vector-index")]
impl Ord for RankedVectorHit {
    fn cmp(&self, other: &Self) -> Ordering {
        let score = if self.higher_is_better {
            // Lower similarity is the worse (heap-root) value.
            other.score.total_cmp(&self.score)
        } else {
            // Higher distance is the worse value.
            self.score.total_cmp(&other.score)
        };
        score.then_with(|| self.node_id.cmp(&other.node_id))
    }
}

#[cfg(feature = "vector-index")]
#[derive(Debug)]
struct BoundedVectorResults {
    limit: usize,
    higher_is_better: bool,
    heap: BinaryHeap<RankedVectorHit>,
    retained_ids: BTreeSet<NodeId>,
    evicted: bool,
}

#[cfg(feature = "vector-index")]
impl BoundedVectorResults {
    fn new(limit: usize, higher_is_better: bool) -> Self {
        Self {
            limit,
            higher_is_better,
            heap: BinaryHeap::with_capacity(limit.saturating_add(1)),
            retained_ids: BTreeSet::new(),
            evicted: false,
        }
    }

    fn push(&mut self, candidate: VectorCandidate) {
        if self.limit == 0 {
            return;
        }
        let node_id = NodeId(Uuid::from_bytes(candidate.node_id));
        if !self.retained_ids.insert(node_id) {
            return;
        }
        self.heap.push(RankedVectorHit {
            node_id,
            score: candidate.score,
            higher_is_better: self.higher_is_better,
        });
        if self.heap.len() > self.limit {
            let removed = self.heap.pop().expect("overfull vector result heap");
            self.retained_ids.remove(&removed.node_id);
            self.evicted = true;
        }
    }

    fn finish(self) -> Vec<(NodeId, f32)> {
        let mut hits = self
            .heap
            .into_iter()
            .map(|hit| (hit.node_id, hit.score))
            .collect::<Vec<_>>();
        if self.higher_is_better {
            hits.sort_by(|left, right| {
                right
                    .1
                    .total_cmp(&left.1)
                    .then_with(|| left.0.cmp(&right.0))
            });
        } else {
            hits.sort_by(|left, right| {
                left.1
                    .total_cmp(&right.1)
                    .then_with(|| left.0.cmp(&right.0))
            });
        }
        hits
    }
}

#[cfg(feature = "vector-index")]
fn vector_candidate_cap() -> usize {
    crate::search_workspace::shared_search_workspace()
        .capacity_bytes()
        .checked_div(COORDINATOR_VECTOR_CANDIDATE_BYTES)
        .unwrap_or(0)
        .max(1)
}

#[cfg(any(feature = "text-index", feature = "vector-index"))]
fn canonical_search_filter_groups(
    groups: &[(String, Vec<Value>)],
) -> Option<Vec<(String, Vec<SearchFilterValue>)>> {
    let mut canonical = Vec::with_capacity(groups.len());
    for (property, alternatives) in groups {
        let mut values = alternatives
            .iter()
            .map(SearchFilterValue::from_value)
            .collect::<Option<Vec<_>>>()?;
        values.sort();
        values.dedup();
        canonical.push((property.clone(), values));
    }
    Some(canonical)
}

#[cfg(feature = "vector-index")]
#[allow(clippy::too_many_arguments)]
async fn search_vector_segment(
    segment: &OpenedVectorSegment,
    query: &[f32],
    limit: usize,
    ef: usize,
    value_groups: &[(String, Vec<Value>)],
    canonical_groups: &[(String, Vec<SearchFilterValue>)],
    members: Option<&VectorMemberFilter<'_>>,
    exhaustive: bool,
) -> Result<SegmentVectorCandidates> {
    match segment {
        OpenedVectorSegment::V5Base { reader, .. } if members.is_some() && !exhaustive => {
            let members = members.expect("guarded above");
            // An ordinary probe that offers only admitted rows; it widens to
            // every page while the admitted rows it saw are fewer than a
            // re-rank pool. The caller checked every base has RaBitQ codes.
            let pages = reader.page_count();
            let result = reader
                .search_members_probed(
                    query,
                    limit,
                    super::vector_v5_search_options(reader, limit, ef),
                    value_groups,
                    members,
                )
                .await?
                .ok_or_else(|| {
                    Error::invariant("Search-LSM V5 base cannot restrict a search to members")
                })?;
            if result.applied_filter_groups != value_groups.len() {
                return Err(Error::invariant(
                    "Search-LSM V5 base did not apply every native filter",
                ));
            }
            crate::vector_telemetry::record_member_probe(result.probed_pages >= pages);
            Ok(SegmentVectorCandidates {
                hits: result
                    .hits
                    .into_iter()
                    .map(|(node_id, score)| VectorCandidate {
                        node_id,
                        score,
                        version: VectorCandidateVersion::V5Base,
                    })
                    .collect(),
                eligible_rows_seen: result.eligible_rows_seen,
                probed_all_pages: result.probed_pages >= pages,
            })
        }
        OpenedVectorSegment::V5Base { reader, .. } if members.is_some() => {
            let members = members.expect("guarded above");
            // Every page is scored, so the probe is exhaustive by
            // construction. The caller checked every base has RaBitQ codes.
            let result = reader
                .search_members_grouped(
                    query,
                    limit,
                    super::vector_v5_search_options(reader, limit, ef).rerank_factor,
                    value_groups,
                    members,
                )
                .await?
                .ok_or_else(|| {
                    Error::invariant("Search-LSM V5 base cannot restrict a search to members")
                })?;
            if result.applied_filter_groups != value_groups.len() {
                return Err(Error::invariant(
                    "Search-LSM V5 base did not apply every native filter",
                ));
            }
            Ok(SegmentVectorCandidates {
                hits: result
                    .hits
                    .into_iter()
                    .map(|(node_id, score)| VectorCandidate {
                        node_id,
                        score,
                        version: VectorCandidateVersion::V5Base,
                    })
                    .collect(),
                eligible_rows_seen: result.eligible_rows_seen,
                probed_all_pages: true,
            })
        }
        OpenedVectorSegment::V6 { reader, .. } if members.is_some() => {
            let result = reader
                .search_exact_where(query, limit, canonical_groups, members)
                .await?;
            if result.scanned_pages != reader.page_count() {
                return Err(Error::invariant(
                    "Search-LSM VG6 member search did not exhaust its pages",
                ));
            }
            Ok(SegmentVectorCandidates {
                hits: result
                    .hits
                    .into_iter()
                    .map(|hit| VectorCandidate {
                        node_id: hit.node_id,
                        score: hit.score,
                        version: VectorCandidateVersion::Versioned {
                            lsn: hit.lsn,
                            fingerprint: hit.payload_fingerprint,
                        },
                    })
                    .collect(),
                eligible_rows_seen: result.eligible_rows_seen,
                probed_all_pages: true,
            })
        }
        OpenedVectorSegment::V5Base { reader, .. } => {
            // A clustered V5 base is an IVF index: probing every page turns it
            // back into a full scan of the corpus it exists to avoid. `ef` is
            // the public accuracy dial on both routes, so both derive their
            // probe budget from the same policy and cannot drift apart.
            // Not `max(1)`: a base with no pages was trivially probed in full,
            // and treating it as unprobed would keep the widening loop asking
            // for pages that do not exist.
            let pages = reader.page_count();
            let result = reader
                .search_filter_groups(
                    query,
                    limit,
                    super::vector_v5_search_options(reader, limit, ef),
                    value_groups,
                )
                .await?;
            if result.applied_filter_groups != value_groups.len() {
                return Err(Error::invariant(
                    "Search-LSM V5 base did not apply every native filter",
                ));
            }
            Ok(SegmentVectorCandidates {
                hits: result
                    .hits
                    .into_iter()
                    .map(|(node_id, score)| VectorCandidate {
                        node_id,
                        score,
                        version: VectorCandidateVersion::V5Base,
                    })
                    .collect(),
                eligible_rows_seen: result.eligible_rows_seen,
                probed_all_pages: result.probed_pages >= pages,
            })
        }
        OpenedVectorSegment::V6 { reader, .. } => {
            // Resident int8 codes bound every row's score, so only the
            // pages that can hold the exact top-`limit` are read in f32.
            let result = match reader.search_coded(query, limit, canonical_groups).await? {
                Some(result) => result,
                None => reader.search_exact(query, limit, canonical_groups).await?,
            };
            if result.applied_filter_groups != canonical_groups.len()
                || result.scanned_pages != reader.page_count()
            {
                return Err(Error::invariant(
                    "Search-LSM VG6 did not exhaust pages/apply every native filter",
                ));
            }
            Ok(SegmentVectorCandidates {
                hits: result
                    .hits
                    .into_iter()
                    .map(|hit| VectorCandidate {
                        node_id: hit.node_id,
                        score: hit.score,
                        version: VectorCandidateVersion::Versioned {
                            lsn: hit.lsn,
                            fingerprint: hit.payload_fingerprint,
                        },
                    })
                    .collect(),
                eligible_rows_seen: result.eligible_rows_seen,
                // The invariant above already refused anything less.
                probed_all_pages: true,
            })
        }
    }
}

#[cfg(feature = "vector-index")]
async fn reconcile_vector_candidates(
    generation: &OpenedVectorGeneration,
    candidates: &[VectorCandidate],
) -> Result<Option<Vec<VectorCandidate>>> {
    use futures::StreamExt as _;

    let mut accepted = Vec::with_capacity(candidates.len());
    let readers: Vec<&SearchVersionTableReader> = generation
        .segments
        .iter()
        .rev()
        .filter_map(OpenedVectorSegment::version_reader)
        .collect();
    // Chunks are independent version-table probes: a few in flight turn a
    // large `k`'s serial chain of round trips into a short one. Ordered, so
    // the accepted candidates and any conflict verdict are those of the
    // serial loop. Built as a Vec of futures first (see `probe_winners`).
    let probes = candidates
        .chunks(WINNER_PROBE_BATCH)
        .map(|chunk| {
            let readers = readers.clone();
            async move {
                crate::cancel::check()?;
                let node_ids = chunk
                    .iter()
                    .map(|candidate| candidate.node_id)
                    .collect::<Vec<_>>();
                probe_winners(readers, &node_ids)
                    .await
                    .map(|winners| (chunk, winners))
            }
        })
        .collect::<Vec<_>>();
    let mut probes = futures::stream::iter(probes).buffered(reconcile_fanout());
    while let Some(probed) = probes.next().await {
        let (chunk, winners) = probed?;
        if winners.conflict {
            tracing::warn!(
                index = %generation.state.index_name,
                generation = %generation.state.generation_id,
                "Search-LSM equal-LSN vector winner conflict; falling back"
            );
            return Ok(None);
        }
        for (candidate, winner) in chunk.iter().copied().zip(winners.records) {
            let keep = match candidate.version {
                VectorCandidateVersion::V5Base => winner.is_none(),
                VectorCandidateVersion::Versioned { lsn, fingerprint } => {
                    versioned_candidate_wins(candidate.node_id, lsn, fingerprint, winner)
                }
            };
            if keep {
                accepted.push(candidate);
            }
        }
    }
    Ok(Some(accepted))
}

/// Whether every segment of `generation` applies every one of `groups`
/// natively: each value has a native filter form and each property is a
/// complete filter property of every segment. The same rule
/// [`vector_search_where`] answers `Unsupported` by, decided from metadata.
#[cfg(feature = "vector-index")]
fn vector_generation_supports_groups(
    generation: &OpenedVectorGeneration,
    groups: &[(String, Vec<Value>)],
) -> bool {
    canonical_search_filter_groups(groups).is_some()
        && groups.iter().all(|(property, _)| {
            generation
                .segments
                .iter()
                .all(|segment| segment.supports_filter_property(property))
        })
}

/// [`vector_generation_supports_groups`] for the active generation of
/// `index_name`, opening it the way a search would (segment readers are
/// cached, so a warm process reads nothing).
#[cfg(feature = "vector-index")]
pub(super) async fn vector_filter_groups_native(
    snapshot: &Snapshot<'_>,
    index_name: &str,
    groups: &[(String, Vec<Value>)],
) -> Result<ActiveSearch<bool>> {
    Ok(match open_vector_generation(snapshot, index_name).await? {
        ActiveSearch::NotActive => ActiveSearch::NotActive,
        ActiveSearch::Unavailable => ActiveSearch::Unavailable,
        ActiveSearch::Ready(generation) => {
            ActiveSearch::Ready(vector_generation_supports_groups(&generation, groups))
        }
    })
}

#[cfg(feature = "vector-index")]
pub(super) async fn vector_search(
    snapshot: &Snapshot<'_>,
    index_name: &str,
    query: &[f32],
    k: usize,
    ef: usize,
    groups: &[(String, Vec<Value>)],
) -> Result<ActiveSearch<CoordinatedVectorFilterResult>> {
    vector_search_where(snapshot, index_name, query, k, ef, groups, None, true).await
}

/// [`vector_search`], optionally restricted to the rows whose NodeId
/// `members` admits. With `exhaustive`, a restricted search scores every
/// row of every segment (a V5 base from its RaBitQ codes, re-ranked
/// exactly; a VG6 delta exactly) and reconciles versions like any other,
/// so an `Applied` result with an exact eligible count is the exact top-`k`
/// of the admitted rows. Without it, a V5 base is probed like an
/// unfiltered search that offers only admitted rows
/// ([`crate::sst::vector::v5::VectorV5Reader::search_members_probed`]);
/// VG6 deltas are still scored exactly, and the eligible count is exact
/// only when the probe ended on every page. A generation with a base that
/// has no RaBitQ codes is `Unavailable` for either. `exhaustive` means
/// nothing without `members`.
#[cfg(feature = "vector-index")]
#[allow(clippy::too_many_arguments)]
pub(super) async fn vector_search_where(
    snapshot: &Snapshot<'_>,
    index_name: &str,
    query: &[f32],
    k: usize,
    ef: usize,
    groups: &[(String, Vec<Value>)],
    members: Option<&VectorMemberFilter<'_>>,
    exhaustive: bool,
) -> Result<ActiveSearch<CoordinatedVectorFilterResult>> {
    // 3.8: the segments searched at once share one statement's read-ahead
    // share (see `StatementSearchShare`).
    // Boxed: the search's state machine is large, and a hybrid leg polls it
    // on a thread with a bounded stack.
    crate::search_workspace::with_statement_search_share(Box::pin(vector_search_where_in_share(
        snapshot, index_name, query, k, ef, groups, members, exhaustive,
    )))
    .await
}

#[cfg(feature = "vector-index")]
#[allow(clippy::too_many_arguments)]
async fn vector_search_where_in_share(
    snapshot: &Snapshot<'_>,
    index_name: &str,
    query: &[f32],
    k: usize,
    ef: usize,
    groups: &[(String, Vec<Value>)],
    members: Option<&VectorMemberFilter<'_>>,
    exhaustive: bool,
) -> Result<ActiveSearch<CoordinatedVectorFilterResult>> {
    let generation = match open_vector_generation(snapshot, index_name).await? {
        ActiveSearch::NotActive => return Ok(ActiveSearch::NotActive),
        ActiveSearch::Unavailable => return Ok(ActiveSearch::Unavailable),
        ActiveSearch::Ready(generation) => generation,
    };
    if members.is_some()
        && (generation.segments.iter().any(|segment| {
            matches!(segment, OpenedVectorSegment::V5Base { reader, .. } if !reader.has_rabitq())
        }) || (generation.metric == VectorMetric::Cosine
            && query.iter().all(|value| *value == 0.0)))
    {
        return Ok(ActiveSearch::Unavailable);
    }
    let Some(canonical_groups) = canonical_search_filter_groups(groups) else {
        return Ok(ActiveSearch::Ready(
            CoordinatedVectorFilterResult::Unsupported,
        ));
    };
    if !vector_generation_supports_groups(&generation, groups) {
        return Ok(ActiveSearch::Ready(
            CoordinatedVectorFilterResult::Unsupported,
        ));
    }
    let higher_is_better = generation.metric != VectorMetric::Euclidean;
    let target = k.min(usize::try_from(generation.point_count).unwrap_or(usize::MAX));
    if target == 0 {
        return Ok(ActiveSearch::Ready(CoordinatedVectorFilterResult::Applied(
            CoordinatedVectorResult {
                hits: Vec::new(),
                point_count: generation.point_count,
                eligible_count: 0,
            },
        )));
    }
    let candidate_cap = vector_candidate_cap();
    if target > candidate_cap {
        tracing::debug!(
            index = index_name,
            target,
            candidate_cap,
            "Search-LSM vector target exceeds bounded coordinator capacity"
        );
        return Ok(ActiveSearch::Unavailable);
    }

    let local_live = generation
        .segments
        .iter()
        .map(|segment| usize::try_from(segment.local_live_count()).unwrap_or(usize::MAX))
        .collect::<Vec<_>>();
    let mut limits = local_live
        .iter()
        .map(|live| target.min(*live))
        .collect::<Vec<_>>();
    // Per-segment accuracy budget. A short segment may be short because the
    // approximate probe has not looked at enough pages yet, so widening only
    // the candidate limit would re-run the identical scan and never converge.
    let mut probe_ef = vec![ef.max(1); generation.segments.len()];
    let (ranked, every_segment_exhausted) = loop {
        let mut ranked = BoundedVectorResults::new(target, higher_is_better);
        let mut statuses = Vec::with_capacity(generation.segments.len());
        // Search every segment concurrently (the base V5 probe and each VG6
        // exhaustive scan are independent range-read pipelines); collect the
        // futures into a Vec BEFORE `stream::iter` so no borrowing closure
        // rides inside the opaque stream type (rust-lang/rust#102211).
        // Reconciliation and ranking below stay sequential in segment order,
        // so results are byte-identical to the serial loop.
        let mut round_futures = Vec::with_capacity(generation.segments.len());
        for (segment_index, segment) in generation.segments.iter().enumerate() {
            let limit = limits[segment_index];
            if limit == 0 {
                continue;
            }
            let canonical_groups = &canonical_groups;
            let segment_ef = probe_ef[segment_index];
            round_futures.push(async move {
                (
                    segment_index,
                    search_vector_segment(
                        segment,
                        query,
                        limit,
                        segment_ef,
                        groups,
                        canonical_groups,
                        members,
                        exhaustive,
                    )
                    .await,
                )
            });
        }
        use futures::StreamExt as _;
        let round_results: Vec<(usize, Result<SegmentVectorCandidates>)> =
            futures::stream::iter(round_futures)
                .buffered(SEARCH_SEGMENT_FANOUT)
                .collect()
                .await;
        let mut searched_by_index: Vec<Option<SegmentVectorCandidates>> =
            (0..generation.segments.len()).map(|_| None).collect();
        for (segment_index, result) in round_results {
            let segment = &generation.segments[segment_index];
            match result {
                Ok(searched) => searched_by_index[segment_index] = Some(searched),
                Err(error) if optional_accelerator_fallback(&error) => {
                    tracing::warn!(
                        index = index_name,
                        segment = %segment.segment().sst_id,
                        error = %error,
                        "Search-LSM vector segment query failed; falling back atomically"
                    );
                    return Ok(ActiveSearch::Unavailable);
                }
                Err(error) => return Err(error),
            }
        }
        for (segment_index, segment) in generation.segments.iter().enumerate() {
            let limit = limits[segment_index];
            if limit == 0 {
                statuses.push((0usize, true, true));
                continue;
            }
            let searched = searched_by_index[segment_index]
                .take()
                .ok_or_else(|| Error::invariant("vector segment round lost a result"))?;
            let accepted = match reconcile_vector_candidates(&generation, &searched.hits).await {
                Ok(Some(accepted)) => accepted,
                Ok(None) => return Ok(ActiveSearch::Unavailable),
                Err(error) if optional_accelerator_fallback(&error) => {
                    tracing::warn!(
                        index = index_name,
                        segment = %segment.segment().sst_id,
                        error = %error,
                        "Search-LSM vector winner page is corrupt"
                    );
                    return Ok(ActiveSearch::Unavailable);
                }
                Err(error) => return Err(error),
            };
            // Only a probe that covered every page can prove the segment holds
            // nothing further; otherwise a short approximate result would be
            // reported as an exact eligible count.
            let segment_exhausted = searched.probed_all_pages
                && searched.eligible_rows_seen <= limit
                && searched.hits.len() == searched.eligible_rows_seen;
            let accepted_len = accepted.len();
            for candidate in accepted {
                ranked.push(candidate);
            }
            statuses.push((accepted_len, segment_exhausted, searched.probed_all_pages));
        }

        let every_segment_exhausted = statuses.iter().all(|(_, exhausted, _)| *exhausted);
        let each_segment_covered = statuses
            .iter()
            .all(|(accepted, exhausted, _)| *accepted >= target || *exhausted);
        if every_segment_exhausted || (ranked.heap.len() >= target && each_segment_covered) {
            break (ranked, every_segment_exhausted);
        }

        let globally_short = ranked.heap.len() < target;
        let mut changed = false;
        for (segment_index, (accepted, exhausted, probe_saturated)) in
            statuses.into_iter().enumerate()
        {
            if exhausted || (!globally_short && accepted >= target) {
                continue;
            }
            let limit = limits[segment_index];
            let limit_saturated = limit >= candidate_cap || limit >= local_live[segment_index];
            if limit_saturated && probe_saturated {
                tracing::debug!(
                    index = index_name,
                    segment = %generation.segments[segment_index].segment().sst_id,
                    limit,
                    candidate_cap,
                    "Search-LSM vector stale/duplicate candidates exceeded widening budget"
                );
                return Ok(ActiveSearch::Unavailable);
            }
            if !limit_saturated {
                let missing = target.saturating_sub(accepted).max(1);
                let next = limit
                    .saturating_mul(2)
                    .max(limit.saturating_add(missing))
                    .min(local_live[segment_index])
                    .min(candidate_cap);
                if next > limit {
                    limits[segment_index] = next;
                    changed = true;
                }
            }
            if !probe_saturated {
                // Widening `ef` widens the derived page budget; once it reaches
                // every page the segment reports exhaustion and the loop ends.
                let probe = probe_ef[segment_index];
                let next = probe.saturating_mul(4).max(probe.saturating_add(1));
                if next > probe {
                    probe_ef[segment_index] = next;
                    changed = true;
                }
            }
        }
        if !changed {
            return Ok(ActiveSearch::Unavailable);
        }
    };
    let exact_eligible_count = every_segment_exhausted && !ranked.evicted;
    let hits = ranked.finish();
    let eligible_count = if exact_eligible_count {
        hits.len()
    } else {
        usize::MAX
    };
    tracing::debug!(
        index = index_name,
        generation = %generation.state.generation_id,
        segments = generation.segments.len(),
        point_count = generation.point_count,
        returned = hits.len(),
        exact_eligible_count,
        "Search-LSM vector query reconciled"
    );
    Ok(ActiveSearch::Ready(CoordinatedVectorFilterResult::Applied(
        CoordinatedVectorResult {
            hits,
            point_count: generation.point_count,
            eligible_count,
        },
    )))
}

#[cfg(feature = "text-index")]
#[derive(Debug, Clone, Copy)]
struct TextCandidate {
    node_id: [u8; 16],
    version: TextCandidateVersion,
    score: f64,
}

#[cfg(feature = "text-index")]
#[derive(Debug, Clone, Copy)]
enum TextCandidateVersion {
    /// A document of a V3 base: current unless a delta records the node.
    V3Base,
    Versioned {
        lsn: u64,
        fingerprint: u64,
    },
}

#[cfg(feature = "text-index")]
#[derive(Debug, Clone, Copy)]
struct RankedTextHit {
    node_id: NodeId,
    score: f64,
}

#[cfg(feature = "text-index")]
impl PartialEq for RankedTextHit {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

#[cfg(feature = "text-index")]
impl Eq for RankedTextHit {}

#[cfg(feature = "text-index")]
impl PartialOrd for RankedTextHit {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

#[cfg(feature = "text-index")]
impl Ord for RankedTextHit {
    fn cmp(&self, other: &Self) -> Ordering {
        // Worst retained score, then largest NodeId, is the heap root.
        other
            .score
            .total_cmp(&self.score)
            .then_with(|| self.node_id.cmp(&other.node_id))
    }
}

#[cfg(feature = "text-index")]
#[derive(Debug)]
struct BoundedTextResults {
    limit: usize,
    heap: BinaryHeap<RankedTextHit>,
    retained_ids: BTreeSet<NodeId>,
    evicted: bool,
}

#[cfg(feature = "text-index")]
impl BoundedTextResults {
    fn new(limit: usize) -> Self {
        Self {
            limit,
            heap: BinaryHeap::with_capacity(limit.saturating_add(1)),
            retained_ids: BTreeSet::new(),
            evicted: false,
        }
    }

    fn push(&mut self, candidate: TextCandidate) {
        if self.limit == 0 {
            return;
        }
        let node_id = NodeId(Uuid::from_bytes(candidate.node_id));
        if !self.retained_ids.insert(node_id) {
            return;
        }
        self.heap.push(RankedTextHit {
            node_id,
            score: candidate.score,
        });
        if self.heap.len() > self.limit {
            let removed = self.heap.pop().expect("overfull text result heap");
            self.retained_ids.remove(&removed.node_id);
            self.evicted = true;
        }
    }

    fn finish(self) -> Vec<(NodeId, f64)> {
        let mut hits = self
            .heap
            .into_iter()
            .map(|hit| (hit.node_id, hit.score))
            .collect::<Vec<_>>();
        hits.sort_by(|left, right| {
            right
                .1
                .total_cmp(&left.1)
                .then_with(|| left.0.cmp(&right.0))
        });
        hits
    }
}

#[cfg(feature = "text-index")]
fn apply_term_df(role: SearchSegmentRole, current: u64, contribution: i64) -> Option<u64> {
    match role {
        SearchSegmentRole::Base => u64::try_from(contribution).ok(),
        SearchSegmentRole::Delta if contribution >= 0 => current.checked_add(contribution as u64),
        SearchSegmentRole::Delta => current.checked_sub(contribution.unsigned_abs()),
    }
}

/// The query with each prefix expanded over the index's vocabulary, plus
/// how each prefix was expanded (what a merge with unflushed documents needs
/// to expand it over them too).
#[cfg(feature = "text-index")]
async fn index_expanded_text_query(
    generation: &OpenedTextGeneration,
    query: &crate::text::TextQuery,
) -> Result<Option<(crate::text::TextQuery, Vec<IndexPrefixExpansion>)>> {
    // 3.8: a query over either limit fails before any posting is read; 3.7
    // answered the workspace cap with `None`, which sent it to the exact
    // flat scan of the whole label, a far costlier route.
    crate::text::check_text_query_cost(query)?;
    let term_cap = crate::search_workspace::shared_search_workspace()
        .capacity_bytes()
        .checked_div(COORDINATOR_TEXT_TERM_BYTES)
        .unwrap_or(0);
    let within_workspace = |terms: usize| -> Result<()> {
        if terms > term_cap {
            return Err(Error::SearchQueryTooExpensive {
                index_kind: "full-text",
                measure: "terms",
                value: u64::try_from(terms).unwrap_or(u64::MAX),
                limit: u64::try_from(term_cap).unwrap_or(u64::MAX),
                setting: "NAMIDB_SEARCH_WORKSPACE_MAX_BYTES",
                detail: format!(
                    "the statistics of {terms} terms do not fit the search workspace \
                     ({COORDINATOR_TEXT_TERM_BYTES} bytes per term)"
                ),
            });
        }
        Ok(())
    };
    // The term limit (`NAMIDB_SEARCH_TEXT_MAX_TERMS`) counts the typed
    // query, prefixes once each, and the caller checked it before any
    // posting was read; the expansions (at most 64 per prefix) are bounded
    // here by the workspace only, as on the exact scan (review rS34-1).
    let mut expanded = query.clone();
    expanded.prefixes.clear();
    let mut prefix_expansions = Vec::with_capacity(query.prefixes.len());
    let mut terms = query
        .base_terms()
        .into_iter()
        .map(str::to_owned)
        .collect::<BTreeSet<_>>();
    within_workspace(terms.len())?;
    for prefix in &query.prefixes {
        use futures::{StreamExt, TryStreamExt};

        let mut prefix_terms = BTreeSet::new();
        let per_segment = futures::stream::iter(
            generation
                .segments
                .iter()
                .map(|segment| {
                    segment.expand_prefix_terms(prefix, crate::text::PREFIX_EXPANSION_LIMIT)
                })
                .collect::<Vec<_>>(),
        )
        .buffered(SEARCH_SEGMENT_FANOUT)
        .try_collect::<Vec<_>>()
        .await?;

        let mut every_segment_exhausted = true;
        for values in per_segment {
            every_segment_exhausted &= values.len() < crate::text::PREFIX_EXPANSION_LIMIT;
            for value in values {
                prefix_terms.insert(value);
                // The union of every segment's candidates, before the first
                // 64 are selected: only its memory is bounded here.
                within_workspace(prefix_terms.len())?;
            }
        }
        if prefix_terms.len() < crate::text::PREFIX_EXPANSION_LIMIT && !every_segment_exhausted {
            // Per-segment expansion is intentionally capped at 64. When lists
            // overlap heavily, fewer than 64 distinct terms do not prove that
            // later terms are absent; exact flat expansion must finish it.
            return Ok(None);
        }
        let complete =
            every_segment_exhausted && prefix_terms.len() <= crate::text::PREFIX_EXPANSION_LIMIT;
        let selected = prefix_terms
            .into_iter()
            .take(crate::text::PREFIX_EXPANSION_LIMIT)
            .collect::<Vec<_>>();
        // Up to 64 expanded terms, each itself a per-segment fan-out. Serially
        // that was the single longest dependent chain in the whole query.
        let expanded_df = futures::stream::iter(
            selected
                .iter()
                .map(|term| reconciled_text_df(generation, term))
                .collect::<Vec<_>>(),
        )
        .buffered(SEARCH_SEGMENT_FANOUT)
        .try_collect::<Vec<_>>()
        .await?;

        prefix_expansions.push(IndexPrefixExpansion {
            prefix: prefix.clone(),
            selected: selected.clone(),
            complete,
        });
        for (term, df) in selected.into_iter().zip(expanded_df) {
            let Some(df) = df else {
                return Ok(None);
            };
            if df == 0 {
                // A lexically early term present only in stale/suppressed
                // versions must not consume one of the current-vocabulary
                // prefix slots. FT4 has no continuation token yet, so fall
                // back rather than silently under-fill the expansion.
                return Ok(None);
            }
            terms.insert(term);
            within_workspace(terms.len())?;
        }
    }
    expanded.terms = terms.into_iter().collect();
    Ok(Some((expanded, prefix_expansions)))
}

#[cfg(feature = "text-index")]
async fn reconciled_text_df(generation: &OpenedTextGeneration, term: &str) -> Result<Option<u64>> {
    use futures::{StreamExt, TryStreamExt};

    // Eager Vec for the same #102211 reason as `probe_winners`.
    let contributions = futures::stream::iter(
        generation
            .segments
            .iter()
            .map(|segment| segment.term_df(term))
            .collect::<Vec<_>>(),
    )
    .buffered(SEARCH_SEGMENT_FANOUT)
    .try_collect::<Vec<_>>()
    .await?;

    let mut frequency = 0u64;
    // Signed contributions must still be applied base-then-delta, in order.
    for (segment, contribution) in generation.segments.iter().zip(contributions) {
        let Some(next) = apply_term_df(segment.segment.role, frequency, contribution) else {
            return Ok(None);
        };
        frequency = next;
    }
    if frequency > generation.document_count {
        return Ok(None);
    }
    Ok(Some(frequency))
}

#[cfg(feature = "text-index")]
async fn global_text_stats(
    generation: &OpenedTextGeneration,
    query: &crate::text::TextQuery,
) -> Result<Option<crate::sst::text::v4::TextV4GlobalStats>> {
    let terms = query
        .base_terms()
        .into_iter()
        .map(str::to_owned)
        .collect::<Vec<_>>();
    use futures::{StreamExt, TryStreamExt};

    // Term x segment is a fully independent grid; only the per-term fold is
    // ordered. Resolving it serially is what made a five-term cold query pay
    // dozens of dependent round trips before scoring a single document.
    let frequencies = futures::stream::iter(
        terms
            .iter()
            .map(|term| reconciled_text_df(generation, term))
            .collect::<Vec<_>>(),
    )
    .buffered(SEARCH_SEGMENT_FANOUT)
    .try_collect::<Vec<_>>()
    .await?;

    let mut document_frequency = BTreeMap::new();
    for (term, frequency) in terms.into_iter().zip(frequencies) {
        let Some(frequency) = frequency else {
            return Ok(None);
        };
        document_frequency.insert(term, frequency);
    }
    Ok(Some(crate::sst::text::v4::TextV4GlobalStats {
        document_count: generation.document_count,
        total_document_len: generation.total_document_len,
        document_frequency,
    }))
}

#[cfg(feature = "text-index")]
async fn reconcile_text_candidates(
    generation: &OpenedTextGeneration,
    candidates: &[TextCandidate],
) -> Result<Option<Vec<TextCandidate>>> {
    let mut accepted = Vec::with_capacity(candidates.len());
    for chunk in candidates.chunks(WINNER_PROBE_BATCH) {
        crate::cancel::check()?;
        let node_ids = chunk
            .iter()
            .map(|candidate| candidate.node_id)
            .collect::<Vec<_>>();
        let winners = probe_winners(
            generation
                .segments
                .iter()
                .rev()
                .filter_map(OpenedTextSegment::version_reader),
            &node_ids,
        )
        .await?;
        if winners.conflict {
            tracing::warn!(
                index = %generation.state.index_name,
                generation = %generation.state.generation_id,
                "Search-LSM equal-LSN text winner conflict; falling back"
            );
            return Ok(None);
        }
        for (candidate, winner) in chunk.iter().copied().zip(winners.records) {
            let keep = match candidate.version {
                // Every delta is newer than the base: any record of the node
                // (an update or a delete) supersedes the base's document.
                TextCandidateVersion::V3Base => winner.is_none(),
                TextCandidateVersion::Versioned { lsn, fingerprint } => {
                    versioned_candidate_wins(candidate.node_id, lsn, fingerprint, winner)
                }
            };
            if keep {
                accepted.push(candidate);
            }
        }
    }
    Ok(Some(accepted))
}

/// One unflushed document of an indexed label, as a full-text read scores
/// it: from its memtable (or transaction overlay) values.
#[cfg(feature = "text-index")]
#[derive(Debug, Clone)]
pub(crate) struct FreshTextDoc {
    pub(crate) id: NodeId,
    /// The string values of the indexed properties, in the index's property
    /// order (the order the flat scan and the index concatenate them in).
    pub(crate) fields: Vec<String>,
    /// The values of the properties the read's native filter groups name.
    pub(crate) filters: BTreeMap<String, Value>,
}

/// The unflushed rows a full-text read must reconcile with the index.
#[cfg(feature = "text-index")]
#[derive(Debug, Default, Clone)]
pub(crate) struct TextFreshness {
    pub(crate) label: String,
    /// The indexed properties, canonical (sorted, deduplicated).
    pub(crate) properties: Vec<String>,
    /// Every unflushed id whose persisted version the index may hold but must
    /// not serve: deletes, relabels, and rewritten documents.
    pub(crate) shadowed: Vec<[u8; 16]>,
    /// The unflushed documents that carry the label and at least one string
    /// value of an indexed property.
    pub(crate) current: Vec<FreshTextDoc>,
    /// Shadowed ids that still carry the label (rewritten documents).
    pub(crate) rewritten: usize,
    /// 3.8: past [`crate::search_freshness::fresh_text_max_docs`] unflushed
    /// documents, `current` is empty and the documents are here instead,
    /// tokenized once per committed memtable and shared by every read of it.
    pub(crate) shared: Option<Arc<SharedFreshText>>,
}

#[cfg(feature = "text-index")]
impl TextFreshness {
    /// Some unflushed row may differ from what the index holds.
    pub(crate) fn is_dirty(&self) -> bool {
        !self.shadowed.is_empty() || !self.current.is_empty() || self.shared.is_some()
    }

    /// Whether unflushed documents of the label are merged into the answer.
    fn has_current(&self) -> bool {
        !self.current.is_empty()
            || self
                .shared
                .as_ref()
                .is_some_and(|shared| !shared.docs.is_empty())
    }
}

/// The unflushed documents a full-text index's reads merge, collected from
/// one committed memtable at one manifest version (3.8).
#[cfg(feature = "text-index")]
#[derive(Debug)]
pub(crate) struct SharedFreshTextEntry {
    /// The memtable it was collected from: a read of another one (a cell
    /// that outlived its memtable) must not use it.
    pub(crate) memtable: crate::memtable::MemtableSnapshot,
    pub(crate) label: String,
    pub(crate) analyzer: crate::text::TextAnalyzer,
    pub(crate) fresh: TextFreshness,
}

/// 3.8: the unflushed documents of one full-text index in one committed
/// memtable, tokenized once and shared by every read pinned to that
/// memtable, so a bulk load that leaves more of them than one read merges
/// (`NAMIDB_SEARCH_FRESH_TEXT_MAX_DOCS`) no longer sends every search to the
/// exact `O(corpus)` scan until the early flush lands. A read then costs the
/// postings of its terms among them, not their text. Each document's tokens
/// are kept as term numbers in order, so a phrase is checked on the
/// documents that carry its rarest word, and the terms are kept sorted, so a
/// prefix expands over them as the exact scan expands it over the corpus.
#[cfg(feature = "text-index")]
#[derive(Debug)]
pub(crate) struct SharedFreshText {
    /// Each document's id and length in tokens, by ordinal.
    docs: Vec<(NodeId, u64)>,
    total_len: u64,
    /// Per term, sorted: its number and the ordinals of the documents that
    /// carry it, ascending, with its frequency in each.
    postings: BTreeMap<String, SharedFreshTerm>,
    /// Every document's tokens as term numbers, in token order, document
    /// after document; `token_starts[ordinal]..token_starts[ordinal + 1]`.
    tokens: Vec<u32>,
    token_starts: Vec<usize>,
    /// The shadowed ids the index holds live, resolved once per manifest
    /// version (the text generation they were probed against).
    shadowed_docs: std::sync::Mutex<Option<(u64, ShadowedTextDocs)>>,
}

#[cfg(feature = "text-index")]
#[derive(Debug)]
struct SharedFreshTerm {
    number: u32,
    docs: Vec<(u32, u32)>,
}

#[cfg(feature = "text-index")]
impl SharedFreshText {
    /// Tokenize `documents` (id and indexed string values, in the index's
    /// property order) exactly as the per-read merge does.
    pub(crate) fn build(
        analyzer: crate::text::TextAnalyzer,
        documents: impl IntoIterator<Item = (NodeId, Vec<String>)>,
    ) -> Result<Self> {
        let mut docs = Vec::new();
        let mut total_len = 0u64;
        let mut numbers: std::collections::HashMap<String, u32> = std::collections::HashMap::new();
        let mut lists: Vec<Vec<(u32, u32)>> = Vec::new();
        let mut counts: std::collections::HashMap<u32, u32> = std::collections::HashMap::new();
        let mut tokens = Vec::new();
        let mut token_starts = vec![0usize];
        for (id, fields) in documents {
            crate::cancel::check()?;
            let ordinal = u32::try_from(docs.len()).map_err(|_| {
                Error::Invariant("more unflushed full-text documents than a merge addresses".into())
            })?;
            let mut len = 0u64;
            for field in &fields {
                let emitted = crate::text::try_visit_tokens_with(analyzer, field, |token| {
                    let number = match numbers.get(token) {
                        Some(number) => *number,
                        None => {
                            let number = u32::try_from(lists.len()).map_err(|_| {
                                Error::Invariant(
                                    "more unflushed full-text terms than a merge addresses".into(),
                                )
                            })?;
                            numbers.insert(token.to_owned(), number);
                            lists.push(Vec::new());
                            number
                        }
                    };
                    tokens.push(number);
                    let count = counts.entry(number).or_insert(0);
                    *count = count.saturating_add(1);
                    Ok::<(), Error>(())
                })?;
                len = len.saturating_add(emitted as u64);
            }
            for (number, tf) in counts.drain() {
                lists[number as usize].push((ordinal, tf));
            }
            token_starts.push(tokens.len());
            total_len = total_len.saturating_add(len);
            docs.push((id, len));
        }
        let postings = numbers
            .into_iter()
            .map(|(term, number)| {
                let docs = std::mem::take(&mut lists[number as usize]);
                (term, SharedFreshTerm { number, docs })
            })
            .collect();
        Ok(Self {
            docs,
            total_len,
            postings,
            tokens,
            token_starts,
            shadowed_docs: std::sync::Mutex::new(None),
        })
    }

    pub(crate) fn len(&self) -> usize {
        self.docs.len()
    }

    /// Approximate resident bytes (logged with the build).
    pub(crate) fn resident_bytes(&self) -> usize {
        let postings = self
            .postings
            .iter()
            .map(|(term, list)| term.capacity() + 64 + list.docs.capacity() * 8)
            .sum::<usize>();
        postings
            + self.docs.capacity() * std::mem::size_of::<(NodeId, u64)>()
            + self.tokens.capacity() * 4
            + self.token_starts.capacity() * std::mem::size_of::<usize>()
    }

    /// The terms of these documents that start with `prefix`, sorted (the
    /// vocabulary the exact scan expands a prefix over).
    fn prefix_terms<'a>(&'a self, prefix: &'a str) -> impl Iterator<Item = &'a str> + 'a {
        self.postings
            .range::<str, _>((
                std::ops::Bound::Included(prefix),
                std::ops::Bound::Unbounded,
            ))
            .take_while(move |(term, _)| term.starts_with(prefix))
            .map(|(term, _)| term.as_str())
    }

    /// The ordinals, ascending, of the documents that contain every phrase
    /// at adjacent token positions ([`crate::text::contains_phrase`] on
    /// their tokens); `None` when no phrase restricts them. Only the
    /// documents carrying each phrase's rarest word are looked at.
    fn phrase_ordinals(&self, phrases: &[Vec<String>]) -> Option<Vec<u32>> {
        let mut allowed: Option<Vec<u32>> = None;
        for phrase in phrases.iter().filter(|phrase| !phrase.is_empty()) {
            let mut numbers = Vec::with_capacity(phrase.len());
            let mut rarest: Option<&SharedFreshTerm> = None;
            for token in phrase {
                let Some(term) = self.postings.get(token) else {
                    return Some(Vec::new());
                };
                numbers.push(term.number);
                if rarest.is_none_or(|rarest| term.docs.len() < rarest.docs.len()) {
                    rarest = Some(term);
                }
            }
            let Some(rarest) = rarest else {
                continue;
            };
            let matching = rarest
                .docs
                .iter()
                .map(|(ordinal, _)| *ordinal)
                .filter(|ordinal| {
                    allowed
                        .as_ref()
                        .is_none_or(|allowed| allowed.binary_search(ordinal).is_ok())
                })
                .filter(|ordinal| {
                    let ordinal = *ordinal as usize;
                    self.tokens[self.token_starts[ordinal]..self.token_starts[ordinal + 1]]
                        .windows(numbers.len())
                        .any(|window| window == numbers.as_slice())
                })
                .collect::<Vec<_>>();
            allowed = Some(matching);
        }
        allowed
    }

    fn cached_shadowed(&self, manifest_version: u64) -> Option<ShadowedTextDocs> {
        let cached = self.shadowed_docs.lock().ok()?;
        cached
            .as_ref()
            .filter(|(version, _)| *version == manifest_version)
            .map(|(_, docs)| docs.clone())
    }

    fn cache_shadowed(&self, manifest_version: u64, docs: &ShadowedTextDocs) {
        if let Ok(mut cached) = self.shadowed_docs.lock() {
            *cached = Some((manifest_version, docs.clone()));
        }
    }
}

/// The shadowed ids the index holds live, with the indexed text of the
/// persisted version it holds for each.
#[cfg(feature = "text-index")]
#[derive(Debug, Clone)]
struct ShadowedTextDocs {
    live: Vec<[u8; 16]>,
    persisted: Vec<Vec<String>>,
}

/// Which of `node_ids` the generation holds live.
#[cfg(feature = "text-index")]
async fn live_text_ids(
    generation: &OpenedTextGeneration,
    node_ids: &[[u8; 16]],
) -> Result<Option<Vec<[u8; 16]>>> {
    let v3_base = generation
        .segments
        .first()
        .and_then(|segment| match &segment.reader {
            OpenedTextReader::V3Base(reader) => Some(reader),
            OpenedTextReader::V4(_) => None,
        });
    let mut live = Vec::new();
    for chunk in node_ids.chunks(WINNER_PROBE_BATCH) {
        crate::cancel::check()?;
        let winners = probe_winners(
            generation
                .segments
                .iter()
                .rev()
                .filter_map(OpenedTextSegment::version_reader),
            chunk,
        )
        .await?;
        if winners.conflict {
            return Ok(None);
        }
        let mut unversioned = Vec::new();
        for (node_id, record) in chunk.iter().zip(winners.records) {
            match record {
                Some(record) if matches!(record.operation, SearchVersionOperation::Live { .. }) => {
                    live.push(*node_id);
                }
                Some(_) => {}
                None => unversioned.push(*node_id),
            }
        }
        // No delta mentions these ids: a V3 base still holds them live if
        // it contains them at all.
        if let Some(base) = v3_base {
            if base.contains_any_doc(&unversioned).await? {
                for node_id in unversioned {
                    if base.contains_any_doc(&[node_id]).await? {
                        live.push(node_id);
                    }
                }
            }
        }
    }
    Ok(Some(live))
}

/// Resolve which shadowed ids the index serves and the version it holds of
/// each; `None` when the read must take the exact scan instead.
#[cfg(feature = "text-index")]
async fn shadowed_text_docs(
    snapshot: &Snapshot<'_>,
    generation: &OpenedTextGeneration,
    index_name: &str,
    fresh: &TextFreshness,
) -> Result<Option<ShadowedTextDocs>> {
    if fresh.shadowed.is_empty() {
        return Ok(Some(ShadowedTextDocs {
            live: Vec::new(),
            persisted: Vec::new(),
        }));
    }
    // 3.8: the shadowed ids of a shared analysis are the same for every read
    // of its memtable; resolve them once per text generation.
    let manifest_version = snapshot.manifest().manifest.version;
    if let Some(shared) = &fresh.shared {
        if let Some(docs) = shared.cached_shadowed(manifest_version) {
            return Ok(Some(docs));
        }
    }
    let resolved = resolve_shadowed_text_docs(snapshot, generation, index_name, fresh).await?;
    if let (Some(shared), Some(docs)) = (&fresh.shared, &resolved) {
        shared.cache_shadowed(manifest_version, docs);
    }
    Ok(resolved)
}

#[cfg(feature = "text-index")]
async fn resolve_shadowed_text_docs(
    snapshot: &Snapshot<'_>,
    generation: &OpenedTextGeneration,
    index_name: &str,
    fresh: &TextFreshness,
) -> Result<Option<ShadowedTextDocs>> {
    let Some(live) = live_text_ids(generation, &fresh.shadowed).await? else {
        return Ok(None);
    };
    let fresh_documents = live.len().saturating_add(fresh.current.len());
    if fresh_documents > crate::search_freshness::fresh_text_max_docs() {
        snapshot.note_fresh_text_overflow(index_name, fresh_documents);
        return Ok(None);
    }
    if live.is_empty() {
        return Ok(Some(ShadowedTextDocs {
            live,
            persisted: Vec::new(),
        }));
    }
    let ids = live
        .iter()
        .map(|id| NodeId(Uuid::from_bytes(*id)))
        .collect::<Vec<_>>();
    let persisted = snapshot
        .persisted_text_fields(&fresh.label, &fresh.properties, &ids)
        .await?;
    let mut fields = Vec::with_capacity(persisted.len());
    for document in persisted {
        // The index covers exactly the persisted corpus: a document it holds
        // live without a persisted searchable version means the two diverge.
        let Some(document) = document else {
            tracing::warn!(
                index = index_name,
                "full-text index holds a document the persisted corpus does not; exact scan"
            );
            return Ok(None);
        };
        fields.push(document);
    }
    Ok(Some(ShadowedTextDocs {
        live,
        persisted: fields,
    }))
}

/// One fresh or shadowed document, tokenized the way the flat scan does.
#[cfg(feature = "text-index")]
struct FreshTextAnalysis {
    len: u64,
    /// Term frequency of each scored term, aligned with the scored terms.
    tf: Vec<u32>,
    /// 3.8: the frequency of every token that carries one of the query's
    /// prefixes (candidates of its expansion).
    prefixed: BTreeMap<String, u32>,
    phrases_match: bool,
}

/// Tokenize `fields`, counting the `scored` terms and every token that
/// carries one of `prefixes`.
#[cfg(feature = "text-index")]
fn analyse_fresh_text(
    analyzer: crate::text::TextAnalyzer,
    fields: &[String],
    scored: &[&str],
    phrases: &[Vec<String>],
    prefixes: &[String],
) -> FreshTextAnalysis {
    let mut tf = vec![0u32; scored.len()];
    let mut tokens = Vec::new();
    let mut prefixed: BTreeMap<String, u32> = BTreeMap::new();
    let mut len = 0u64;
    for field in fields {
        let emitted = match crate::text::try_visit_tokens_with(analyzer, field, |token| {
            if let Ok(position) = scored.binary_search(&token) {
                tf[position] = tf[position].saturating_add(1);
            }
            if prefixes
                .iter()
                .any(|prefix| token.starts_with(prefix.as_str()))
            {
                match prefixed.get_mut(token) {
                    Some(count) => *count = count.saturating_add(1),
                    None => {
                        prefixed.insert(token.to_owned(), 1);
                    }
                }
            }
            if !phrases.is_empty() {
                tokens.push(token.to_owned());
            }
            Ok::<(), std::convert::Infallible>(())
        }) {
            Ok(emitted) => emitted,
            Err(never) => match never {},
        };
        len = len.saturating_add(emitted as u64);
    }
    let phrases_match = phrases
        .iter()
        .all(|phrase| crate::text::contains_phrase(&tokens, phrase));
    FreshTextAnalysis {
        len,
        tf,
        prefixed,
        phrases_match,
    }
}

/// How the index expanded one of the query's prefixes: the lexicographically
/// first terms of its vocabulary that carry it (at most
/// [`crate::text::PREFIX_EXPANSION_LIMIT`], each with a live document), and
/// whether those are all of them.
#[cfg(feature = "text-index")]
#[derive(Debug, Clone)]
pub(crate) struct IndexPrefixExpansion {
    prefix: String,
    selected: Vec<String>,
    complete: bool,
}

/// The index's corpus statistics with the shadowed versions removed and the
/// fresh documents added, plus the analysis of each fresh document. `None`
/// when the merge cannot reproduce the flat scan exactly.
#[cfg(feature = "text-index")]
struct FreshTextMerge {
    /// The query as the exact scan expands it over the snapshot's corpus,
    /// the unflushed documents included (3.8; before, a prefix that an
    /// unflushed document carries took the exact scan).
    expanded: crate::text::TextQuery,
    global: crate::sst::text::v4::TextV4GlobalStats,
    scored: Vec<String>,
    current: Vec<Option<FreshTextAnalysis>>,
}

#[cfg(feature = "text-index")]
impl FreshTextMerge {
    /// `expanded` and `global` are the query as the index alone expands it
    /// and that index's statistics of its terms; `prefixes` says how each of
    /// the query's prefixes was expanded there.
    fn new(
        query: &crate::text::TextQuery,
        expanded: &crate::text::TextQuery,
        global: &crate::sst::text::v4::TextV4GlobalStats,
        prefixes: &[IndexPrefixExpansion],
        shadowed: &ShadowedTextDocs,
        fresh: &TextFreshness,
    ) -> Option<Self> {
        let index_scored = expanded
            .base_terms()
            .into_iter()
            .map(str::to_owned)
            .collect::<Vec<_>>();
        let index_refs = index_scored.iter().map(String::as_str).collect::<Vec<_>>();
        let analyse = |fields: &[String]| {
            analyse_fresh_text(
                query.analyzer,
                fields,
                &index_refs,
                &expanded.phrases,
                &query.prefixes,
            )
        };
        let shadowed_docs = shadowed
            .persisted
            .iter()
            .map(|fields| analyse(fields))
            .collect::<Vec<_>>();
        let current_docs = fresh
            .current
            .iter()
            .map(|document| analyse(&document.fields))
            .collect::<Vec<_>>();
        // Each prefix expands over the snapshot's live vocabulary: the
        // index's terms that keep a document once the shadowed versions are
        // gone, plus the unflushed documents' terms.
        let expanded = if query.prefixes.is_empty() {
            expanded.clone()
        } else {
            let mut terms = query
                .base_terms()
                .into_iter()
                .map(str::to_owned)
                .collect::<BTreeSet<_>>();
            for prefix in &query.prefixes {
                let index = prefixes.iter().find(|index| index.prefix == *prefix)?;
                let fresh_has = |term: &str| {
                    current_docs
                        .iter()
                        .any(|analysis| analysis.prefixed.contains_key(term))
                        || fresh
                            .shared
                            .as_ref()
                            .is_some_and(|shared| shared.postings.contains_key(term))
                };
                let mut candidates = BTreeSet::new();
                for term in &index.selected {
                    let position = index_scored.binary_search(term).ok()?;
                    let df = global.document_frequency.get(term).copied()?;
                    let gone = shadowed_docs
                        .iter()
                        .filter(|analysis| analysis.tf[position] > 0)
                        .count() as u64;
                    if df.checked_sub(gone)? > 0 || fresh_has(term) {
                        candidates.insert(term.clone());
                    }
                }
                // Every index term up to the last one selected is known;
                // past it, only a complete expansion knows there are none.
                let cut = (!index.complete)
                    .then(|| index.selected.last().cloned())
                    .flatten();
                let within = |term: &str| cut.as_deref().is_none_or(|cut| term <= cut);
                let mut fresh_terms = BTreeSet::new();
                for analysis in &current_docs {
                    fresh_terms.extend(
                        analysis
                            .prefixed
                            .range::<str, _>((
                                std::ops::Bound::Included(prefix.as_str()),
                                std::ops::Bound::Unbounded,
                            ))
                            .take_while(|(term, _)| term.starts_with(prefix.as_str()))
                            .map(|(term, _)| term.as_str())
                            .filter(|term| within(term))
                            .take(crate::text::PREFIX_EXPANSION_LIMIT),
                    );
                }
                if let Some(shared) = &fresh.shared {
                    fresh_terms.extend(
                        shared
                            .prefix_terms(prefix)
                            .filter(|term| within(term))
                            .take(crate::text::PREFIX_EXPANSION_LIMIT),
                    );
                }
                candidates.extend(
                    fresh_terms
                        .into_iter()
                        .take(crate::text::PREFIX_EXPANSION_LIMIT)
                        .map(str::to_owned),
                );
                if !index.complete && candidates.len() < crate::text::PREFIX_EXPANSION_LIMIT {
                    // Removing shadowed versions emptied some selected term:
                    // the index terms after the last one selected are unknown.
                    return None;
                }
                terms.extend(
                    candidates
                        .into_iter()
                        .take(crate::text::PREFIX_EXPANSION_LIMIT),
                );
            }
            crate::text::TextQuery {
                analyzer: expanded.analyzer,
                terms: terms.into_iter().collect(),
                phrases: expanded.phrases.clone(),
                prefixes: Vec::new(),
            }
        };
        let scored = expanded
            .base_terms()
            .into_iter()
            .map(str::to_owned)
            .collect::<Vec<_>>();
        // A scored term's frequency in an analysed document: counted when
        // the index scored it too, else (a prefix term only unflushed
        // documents carry) among the document's prefixed tokens.
        let tf_of = |analysis: &FreshTextAnalysis, term: &str| -> u32 {
            match index_scored.binary_search_by(|probe| probe.as_str().cmp(term)) {
                Ok(position) => analysis.tf[position],
                Err(_) => analysis.prefixed.get(term).copied().unwrap_or(0),
            }
        };
        let mut document_count = global.document_count;
        let mut total_document_len = global.total_document_len;
        let mut document_frequency = scored
            .iter()
            .map(|term| match global.document_frequency.get(term) {
                Some(df) => Some(*df),
                // Only a prefix term past the index's vocabulary (it holds
                // every term up to its last selected one) is missing.
                None if index_scored.binary_search(term).is_err() => Some(0),
                None => None,
            })
            .collect::<Option<Vec<u64>>>()?;
        for analysis in &shadowed_docs {
            document_count = document_count.checked_sub(1)?;
            total_document_len = total_document_len.checked_sub(analysis.len)?;
            for (df, term) in document_frequency.iter_mut().zip(&scored) {
                if tf_of(analysis, term) > 0 {
                    *df = df.checked_sub(1)?;
                }
            }
        }
        if let Some(shared) = &fresh.shared {
            document_count = document_count.checked_add(u64::try_from(shared.docs.len()).ok()?)?;
            total_document_len = total_document_len.checked_add(shared.total_len)?;
            for (df, term) in document_frequency.iter_mut().zip(&scored) {
                if let Some(list) = shared.postings.get(term) {
                    *df = df.checked_add(u64::try_from(list.docs.len()).ok()?)?;
                }
            }
        }
        let mut current = Vec::with_capacity(current_docs.len());
        for analysis in current_docs {
            // 3.6.1: a document above `NAMIDB_BM25_MAX_DOCUMENT_BYTES` is
            // analysed too. The flush indexes it whole (the ceiling bounds
            // only the exact scan's per-document workspace), so the merge
            // answers as the index will; handing it to the exact scan made
            // every search of the label fail until the next flush. The
            // document is already in memory and is tokenized once, keeping
            // only the scored terms' counts (and tokens only for phrases).
            document_count = document_count.checked_add(1)?;
            total_document_len = total_document_len.checked_add(analysis.len)?;
            let tf = scored
                .iter()
                .map(|term| tf_of(&analysis, term))
                .collect::<Vec<_>>();
            for (df, tf) in document_frequency.iter_mut().zip(&tf) {
                if *tf > 0 {
                    *df = df.checked_add(1)?;
                }
            }
            current.push(Some(FreshTextAnalysis {
                len: analysis.len,
                tf,
                prefixed: BTreeMap::new(),
                phrases_match: analysis.phrases_match,
            }));
        }
        Some(Self {
            global: crate::sst::text::v4::TextV4GlobalStats {
                document_count,
                total_document_len,
                document_frequency: scored.iter().cloned().zip(document_frequency).collect(),
            },
            expanded,
            scored,
            current,
        })
    }

    /// BM25 of every fresh document that passes the phrases and `groups`,
    /// with the corrected statistics and the flat scan's term order.
    fn score_current(
        &self,
        fresh: &TextFreshness,
        groups: &[(String, Vec<SearchFilterValue>)],
    ) -> Vec<(NodeId, f64)> {
        let n_docs = usize::try_from(self.global.document_count).unwrap_or(usize::MAX);
        let avg_len = crate::text::avg_len(self.global.total_document_len, n_docs);
        let idfs = self
            .scored
            .iter()
            .map(|term| {
                let df = self
                    .global
                    .document_frequency
                    .get(term)
                    .copied()
                    .unwrap_or(0);
                crate::text::bm25_term_idf(term, n_docs, usize::try_from(df).unwrap_or(usize::MAX))
            })
            .collect::<Vec<_>>();
        let mut hits = Vec::new();
        if let Some(shared) = &fresh.shared {
            // Built only for reads without native filter groups.
            debug_assert!(groups.is_empty());
            if !groups.is_empty() {
                return hits;
            }
            // A phrase gates candidacy (3.8: checked on the shared tokens).
            let allowed = shared.phrase_ordinals(&self.expanded.phrases);
            // Per document, the terms add up in the scored order, as below.
            let mut scores = vec![0.0f64; shared.docs.len()];
            let mut touched = Vec::new();
            for (idf, term) in idfs.iter().zip(&self.scored) {
                let Some(list) = shared.postings.get(term) else {
                    continue;
                };
                for &(ordinal, tf) in &list.docs {
                    if allowed
                        .as_ref()
                        .is_some_and(|allowed| allowed.binary_search(&ordinal).is_err())
                    {
                        continue;
                    }
                    let ordinal = ordinal as usize;
                    let len = shared.docs[ordinal].1 as usize;
                    if scores[ordinal] == 0.0 {
                        touched.push(ordinal);
                    }
                    scores[ordinal] += crate::text::bm25_term_score(*idf, tf, len, avg_len);
                }
            }
            touched.sort_unstable();
            touched.dedup();
            for ordinal in touched {
                let score = scores[ordinal];
                if score > 0.0 && score.is_finite() {
                    hits.push((shared.docs[ordinal].0, score));
                }
            }
        }
        for (document, analysis) in fresh.current.iter().zip(&self.current) {
            let Some(analysis) = analysis else {
                continue;
            };
            if !analysis.phrases_match || !fresh_doc_matches_groups(document, groups) {
                continue;
            }
            let mut score = 0.0f64;
            for (idf, tf) in idfs.iter().zip(&analysis.tf) {
                score += crate::text::bm25_term_score(*idf, *tf, analysis.len as usize, avg_len);
            }
            if score > 0.0 && score.is_finite() {
                hits.push((document.id, score));
            }
        }
        hits
    }
}

/// Native filter groups evaluated on a fresh document's own values: OR
/// within a property, AND across properties, the index's value identity.
#[cfg(feature = "text-index")]
fn fresh_doc_matches_groups(
    document: &FreshTextDoc,
    groups: &[(String, Vec<SearchFilterValue>)],
) -> bool {
    groups.iter().all(|(property, values)| {
        document
            .filters
            .get(property)
            .and_then(SearchFilterValue::from_value)
            .is_some_and(|value| values.binary_search(&value).is_ok())
    })
}

/// The query as the active generation expands it plus its corpus-wide BM25
/// statistics, without scoring any document: the statistics of the corpus
/// the flat scan would see, the unflushed documents in `fresh` included.
/// Same availability contract as [`text_search`].
#[cfg(feature = "text-index")]
pub(super) async fn text_query_stats(
    snapshot: &Snapshot<'_>,
    index_name: &str,
    query: &crate::text::TextQuery,
    fresh: &TextFreshness,
) -> Result<
    ActiveSearch<(
        crate::text::TextQuery,
        crate::sst::text::v4::TextV4GlobalStats,
    )>,
> {
    let generation = match open_text_generation_with(snapshot, index_name, fresh.is_dirty()).await?
    {
        ActiveSearch::NotActive => return Ok(ActiveSearch::NotActive),
        ActiveSearch::Unavailable => return Ok(ActiveSearch::Unavailable),
        ActiveSearch::Ready(generation) => generation,
    };
    let Some(shadowed) = shadowed_text_docs(snapshot, &generation, index_name, fresh).await? else {
        return Ok(ActiveSearch::Unavailable);
    };
    let Some((expanded, prefixes)) = index_expanded_text_query(&generation, query).await? else {
        return Ok(ActiveSearch::Unavailable);
    };
    let Some(global) = global_text_stats(&generation, &expanded).await? else {
        return Ok(ActiveSearch::Unavailable);
    };
    if shadowed.live.is_empty() && !fresh.has_current() {
        return Ok(ActiveSearch::Ready((expanded, global)));
    }
    match FreshTextMerge::new(query, &expanded, &global, &prefixes, &shadowed, fresh) {
        Some(merge) => Ok(ActiveSearch::Ready((merge.expanded, merge.global))),
        None => Ok(ActiveSearch::Unavailable),
    }
}

/// BM25 top-`k` of the active generation, exact against the flat scan of the
/// corpus the snapshot sees. Unflushed documents of the label (`fresh`) are
/// merged in: the index's versions of the ids they shadow are dropped, the
/// corpus statistics are corrected for both, and each fresh document is
/// scored from its own values (its native filter values included). Past
/// [`crate::search_freshness::fresh_text_max_docs`] such documents (unless
/// a shared analysis of the memtable holds them), or when the shadowed
/// documents leave a prefix with fewer live terms than the index selected
/// for it, the read is `Unavailable` and the caller takes the exact scan.
/// Phrases and prefixes are answered from the fresh documents as well (3.8):
/// a prefix expands over the live vocabulary, flushed and unflushed.
#[cfg(feature = "text-index")]
pub(super) async fn text_search(
    snapshot: &Snapshot<'_>,
    index_name: &str,
    query: &crate::text::TextQuery,
    k: Option<usize>,
    groups: &[(String, Vec<Value>)],
    fresh: &TextFreshness,
) -> Result<ActiveSearch<Vec<(NodeId, f64)>>> {
    text_search_with(snapshot, index_name, query, k, groups, fresh, None).await
}

/// [`text_search`] of the top `k` among `members` only (3.6 c-v2): sorted,
/// distinct NodeIds of every node the caller's filter admits, unflushed
/// writes included. Each FT4 segment's postings are restricted to its
/// documents of `members` (an ordinal mask from its version table), so the
/// result is the exact filtered top-k under the unfiltered corpus
/// statistics, with no widening. Unavailable on a generation that still
/// has an FT3 base (it has no version table to map members with).
#[cfg(feature = "text-index")]
pub(super) async fn text_search_members(
    snapshot: &Snapshot<'_>,
    index_name: &str,
    query: &crate::text::TextQuery,
    k: usize,
    members: &[[u8; 16]],
    fresh: &TextFreshness,
) -> Result<ActiveSearch<Vec<(NodeId, f64)>>> {
    text_search_with(
        snapshot,
        index_name,
        query,
        Some(k),
        &[],
        fresh,
        Some(members),
    )
    .await
}

/// Per-segment member masks of one [`text_search_members`] call, aligned
/// with the generation's segments (`None` for an empty segment).
#[cfg(feature = "text-index")]
struct SegmentMemberMasks {
    masks: Vec<Option<crate::sst::text::v4::TextV4MemberMask>>,
    /// The masks' resident bytes, charged to the query's memory hook for as
    /// long as the search holds them (PCSB-6).
    _charge: crate::cancel::TransientCharge,
}

#[cfg(feature = "text-index")]
impl SegmentMemberMasks {
    fn get(&self, segment: usize) -> Option<&crate::sst::text::v4::TextV4MemberMask> {
        self.masks.get(segment).and_then(Option::as_ref)
    }
}

/// Build every non-empty segment's member mask; `None` when a segment
/// cannot map members (an FT3 base), its version table disagrees with its
/// document table, or members x non-empty segments exceeds
/// [`crate::search_tiers::text_member_mask_max_probes`]. The masks are
/// charged to the query's memory hook as they are built and while they are
/// held; a refusal stops the search with the memory error.
#[cfg(feature = "text-index")]
async fn segment_member_masks(
    generation: &OpenedTextGeneration,
    members: &[[u8; 16]],
) -> Result<Option<SegmentMemberMasks>> {
    let segments_with_documents = generation
        .segments
        .iter()
        .filter(|segment| segment.local_document_count() > 0)
        .count();
    let max_probes = crate::search_tiers::text_member_mask_max_probes();
    if max_probes > 0 && members.len().saturating_mul(segments_with_documents) > max_probes {
        return Ok(None);
    }
    let mut charge = crate::cancel::TransientCharge::new(0)?;
    let mut masks = Vec::with_capacity(generation.segments.len());
    for segment in &generation.segments {
        if segment.local_document_count() == 0 {
            masks.push(None);
            continue;
        }
        let Some(reader) = segment.v4() else {
            return Ok(None);
        };
        match reader.member_mask(members).await {
            Ok(mask) => {
                charge.grow(mask.resident_bytes())?;
                masks.push(Some(mask));
            }
            Err(error) if optional_accelerator_fallback(&error) => return Ok(None),
            Err(error) => return Err(error),
        }
    }
    Ok(Some(SegmentMemberMasks {
        masks,
        _charge: charge,
    }))
}

#[cfg(feature = "text-index")]
#[allow(clippy::too_many_arguments)]
async fn text_search_with(
    snapshot: &Snapshot<'_>,
    index_name: &str,
    query: &crate::text::TextQuery,
    k: Option<usize>,
    groups: &[(String, Vec<Value>)],
    fresh: &TextFreshness,
    members: Option<&[[u8; 16]]>,
) -> Result<ActiveSearch<Vec<(NodeId, f64)>>> {
    // 3.8: the segments searched at once share one statement's read-ahead
    // share (see `StatementSearchShare`).
    // Boxed: the search's state machine is large, and a hybrid leg polls it
    // on a thread with a bounded stack.
    crate::search_workspace::with_statement_search_share(Box::pin(text_search_in_share(
        snapshot, index_name, query, k, groups, fresh, members,
    )))
    .await
}

#[cfg(feature = "text-index")]
#[allow(clippy::too_many_arguments)]
async fn text_search_in_share(
    snapshot: &Snapshot<'_>,
    index_name: &str,
    query: &crate::text::TextQuery,
    k: Option<usize>,
    groups: &[(String, Vec<Value>)],
    fresh: &TextFreshness,
    members: Option<&[[u8; 16]]>,
) -> Result<ActiveSearch<Vec<(NodeId, f64)>>> {
    // 3.8 W1: one `namidb::search_timing` event per stage (op_timing).
    use crate::op_timing::SearchStage;
    let mut stage = SearchStage::start("open_generation");
    let generation = match open_text_generation_with(snapshot, index_name, fresh.is_dirty()).await?
    {
        ActiveSearch::NotActive => return Ok(ActiveSearch::NotActive),
        ActiveSearch::Unavailable => return Ok(ActiveSearch::Unavailable),
        ActiveSearch::Ready(generation) => generation,
    };
    stage.set_detail(generation.segments.len() as u64);
    drop(stage);
    // A member search needs a version table in every segment that holds
    // documents, and a bounded result.
    if members.is_some()
        && (k.is_none()
            || generation
                .segments
                .iter()
                .any(|segment| segment.local_document_count() > 0 && segment.v4().is_none()))
    {
        return Ok(ActiveSearch::Unavailable);
    }
    // Resolving the shadowed ids (version probes, then their persisted
    // text) and expanding the query with its corpus statistics (dictionary
    // reads) are independent: overlap them. Each outcome is still examined
    // in the serial order below, so the result and the error that surfaces
    // are the serial ones; only work the serial order would skip may run.
    let overlap = !fresh.shadowed.is_empty()
        && !query.is_empty()
        && k != Some(0)
        && crate::cold_path::text_segment_search_concurrent();
    let stage = SearchStage::start(if overlap {
        "shadowed_and_df_stats"
    } else {
        "shadowed"
    });
    let (shadowed, mut early_stats) = if overlap {
        let stats = async {
            let expanded = index_expanded_text_query(&generation, query).await;
            let global = match &expanded {
                Ok(Some((expanded, _))) if !expanded.is_empty() => {
                    Some(global_text_stats(&generation, expanded).await)
                }
                _ => None,
            };
            (expanded, global)
        };
        let (shadowed, stats) = futures::join!(
            shadowed_text_docs(snapshot, &generation, index_name, fresh),
            stats
        );
        (shadowed, Some(stats))
    } else {
        (
            shadowed_text_docs(snapshot, &generation, index_name, fresh).await,
            None,
        )
    };
    drop(stage);
    let shadowed = match shadowed {
        Ok(Some(shadowed)) => shadowed,
        Ok(None) => return Ok(ActiveSearch::Unavailable),
        Err(error) if optional_accelerator_fallback(&error) => {
            return Ok(ActiveSearch::Unavailable);
        }
        Err(error) => return Err(error),
    };
    let Some(canonical_groups) = canonical_search_filter_groups(groups) else {
        return Ok(ActiveSearch::Unavailable);
    };
    if groups.iter().any(|(property, _)| {
        generation
            .segments
            .iter()
            .any(|segment| !segment.supports_filter_property(property))
    }) {
        return Ok(ActiveSearch::Unavailable);
    }
    let merging = !shadowed.live.is_empty() || fresh.has_current();
    if query.is_empty() || k == Some(0) || (!merging && generation.document_count == 0) {
        return Ok(ActiveSearch::Ready(Vec::new()));
    }
    let stage = SearchStage::start("expand");
    let (expanded, early_global) = match early_stats.take() {
        Some((expanded, global)) => (expanded, global),
        None => (index_expanded_text_query(&generation, query).await, None),
    };
    drop(stage);
    let (expanded, prefixes) = match expanded {
        Ok(Some(expanded)) => expanded,
        Ok(None) => return Ok(ActiveSearch::Unavailable),
        Err(error) if optional_accelerator_fallback(&error) => {
            return Ok(ActiveSearch::Unavailable);
        }
        Err(error) => return Err(error),
    };
    if expanded.is_empty() && !merging {
        // Only prefixes the index does not expand: no indexed document
        // matches (3.8: an unflushed one may, and the merge expands them).
        return Ok(ActiveSearch::Ready(Vec::new()));
    }
    let mut stage = SearchStage::start("df_stats");
    stage.set_detail(expanded.base_terms().len() as u64);
    let global = match early_global {
        Some(global) => global,
        None => global_text_stats(&generation, &expanded).await,
    };
    drop(stage);
    let global = match global {
        Ok(Some(stats)) => stats,
        Ok(None) => return Ok(ActiveSearch::Unavailable),
        Err(error) if optional_accelerator_fallback(&error) => {
            return Ok(ActiveSearch::Unavailable);
        }
        Err(error) => return Err(error),
    };
    let _members_stage = members.map(|_| SearchStage::start("member_masks"));
    let member_masks = match members {
        Some(members) => match segment_member_masks(&generation, members).await? {
            Some(masks) => Some(masks),
            None => return Ok(ActiveSearch::Unavailable),
        },
        None => None,
    };
    drop(_members_stage);
    if !merging {
        unbounded_union_within_cap(&expanded, &global, k, &canonical_groups)?;
        let _stage = SearchStage::start("score");
        return search_text_generation_with(
            &generation,
            index_name,
            &expanded,
            &global,
            k,
            &canonical_groups,
            member_masks.as_ref(),
        )
        .await;
    }
    let Some(merge) = FreshTextMerge::new(query, &expanded, &global, &prefixes, &shadowed, fresh)
    else {
        tracing::debug!(
            index = index_name,
            "shadowed documents empty part of a prefix expansion; exact scan"
        );
        return Ok(ActiveSearch::Unavailable);
    };
    // The query as the exact scan expands it, unflushed documents included.
    let expanded = &merge.expanded;
    if expanded.is_empty() {
        return Ok(ActiveSearch::Ready(Vec::new()));
    }
    // The merged statistics count the snapshot's live corpus exactly, the
    // unflushed documents included.
    unbounded_union_within_cap(expanded, &merge.global, k, &canonical_groups)?;
    // Every shadowed document the index holds may rank inside the top-k it
    // returns; fetch past them so dropping them leaves k exact hits.
    let fetch = k.map(|k| k.saturating_add(shadowed.live.len()));
    let score_stage = SearchStage::start("score");
    let mut hits = if generation.document_count == 0 {
        Vec::new()
    } else {
        match search_text_generation_with(
            &generation,
            index_name,
            expanded,
            &merge.global,
            fetch,
            &canonical_groups,
            member_masks.as_ref(),
        )
        .await?
        {
            ActiveSearch::Ready(hits) => hits,
            other => return Ok(other),
        }
    };
    drop(score_stage);
    let shadowed_ids = fresh.shadowed.iter().copied().collect::<BTreeSet<_>>();
    hits.retain(|(id, _)| !shadowed_ids.contains(id.0.as_bytes()));
    let current = merge.score_current(fresh, &canonical_groups);
    match members {
        // Unflushed documents of a member search: only members rank.
        Some(members) => hits.extend(
            current
                .into_iter()
                .filter(|(id, _)| members.binary_search(id.0.as_bytes()).is_ok()),
        ),
        None => hits.extend(current),
    }
    hits.sort_by(|left, right| {
        right
            .1
            .total_cmp(&left.1)
            .then_with(|| left.0.cmp(&right.0))
    });
    match k {
        Some(k) => hits.truncate(k),
        None => {
            let result_cap = crate::search_workspace::search_max_text_result_hits();
            if hits.len() > result_cap {
                return Err(Error::SearchResultLimitExceeded {
                    index_kind: "full-text",
                    estimated_bytes: hits.len().saturating_mul(
                        crate::search_workspace::MATERIALISED_TEXT_RESULT_BYTES_PER_HIT,
                    ),
                    limit_bytes: crate::search_workspace::search_max_result_bytes(),
                });
            }
        }
    }
    crate::route_telemetry::record_text_fresh_merged();
    tracing::debug!(
        index = index_name,
        shadowed = shadowed.live.len(),
        fresh = fresh.current.len() + fresh.shared.as_ref().map_or(0, |shared| shared.len()),
        returned = hits.len(),
        "Search-LSM text query merged unflushed documents"
    );
    Ok(ActiveSearch::Ready(hits))
}

/// Refuse an unbounded search whose result provably exceeds the
/// materialised-result cap, before any posting is decoded.
///
/// BM25 IDF is positive for every term (`ln(1 + (N - df + 0.5)/(df + 0.5))`
/// with `df <= N`), so every posting scores above zero and the match set of a
/// query without phrases and without native filter groups is the union of
/// its terms' postings: at least `max(df)` documents. `global` holds the
/// snapshot's exact live document frequencies, so `max(df) > cap` means the
/// search would return the same 413 after ranking the whole union.
/// Phrases and filter groups only shrink the match set and are never
/// refused here; the scorer's [`crate::sst::text::v4::TextResultBound`]
/// catches those as soon as the cap is crossed.
#[cfg(feature = "text-index")]
fn unbounded_union_within_cap(
    expanded: &crate::text::TextQuery,
    global: &crate::sst::text::v4::TextV4GlobalStats,
    k: Option<usize>,
    canonical_groups: &[(String, Vec<SearchFilterValue>)],
) -> Result<()> {
    if k.is_some()
        || !expanded.phrases.is_empty()
        || !canonical_groups.is_empty()
        || !crate::search_query_telemetry::early_result_limit_enabled()
    {
        return Ok(());
    }
    let result_cap = crate::search_workspace::search_max_text_result_hits();
    let max_df = expanded
        .base_terms()
        .into_iter()
        .filter_map(|term| global.document_frequency.get(term).copied())
        .max()
        .unwrap_or(0);
    let max_df = usize::try_from(max_df).unwrap_or(usize::MAX);
    if max_df <= result_cap {
        return Ok(());
    }
    crate::search_query_telemetry::record_early_limit(
        crate::search_query_telemetry::EarlyLimitRoute::IndexDocumentFrequency,
    );
    Err(Error::SearchResultLimitExceeded {
        index_kind: "full-text",
        estimated_bytes: crate::search_workspace::estimated_text_result_bytes(max_df),
        limit_bytes: crate::search_workspace::search_max_result_bytes(),
    })
}

/// One scoring round of one segment in [`search_text_generation`]: its local
/// top-`segment_limit` under `global` statistics, then the reconciliation of
/// those candidates against the whole generation. Returns how many
/// candidates the segment produced and the ones that survive, or `None` when
/// the generation cannot serve the query (the caller takes the exact path).
#[cfg(feature = "text-index")]
#[allow(clippy::too_many_arguments)]
async fn text_segment_round(
    generation: &OpenedTextGeneration,
    segment: &OpenedTextSegment,
    index_name: &str,
    expanded: &crate::text::TextQuery,
    global: &crate::sst::text::v4::TextV4GlobalStats,
    segment_limit: usize,
    canonical_groups: &[(String, Vec<SearchFilterValue>)],
    member_mask: Option<&crate::sst::text::v4::TextV4MemberMask>,
    member_search: bool,
) -> Result<Option<(usize, Vec<TextCandidate>)>> {
    // A member search whose segment has no mask cannot restrict it.
    if member_search && member_mask.is_none() {
        return Ok(None);
    }
    let segment_stage = crate::op_timing::SearchStage::start("segment_search");
    let searched = match &segment.reader {
        // Block-max / MaxScore over this segment's own blocks: the
        // same local top-`segment_limit` as the exhaustive scorer,
        // without reading the posting blocks that cannot reach it.
        OpenedTextReader::V4(reader) => reader
            .search_query_segment_block_max_members(
                expanded,
                global,
                segment_limit,
                canonical_groups,
                member_mask,
            )
            .await
            .map(|result| {
                if result.applied_filter_groups != canonical_groups.len()
                    && !(result.hits.is_empty() && result.applied_filter_groups == 0)
                {
                    return None;
                }
                Some(
                    result
                        .hits
                        .into_iter()
                        .map(|hit| TextCandidate {
                            node_id: hit.node_id,
                            version: TextCandidateVersion::Versioned {
                                lsn: hit.lsn,
                                fingerprint: hit.payload_fingerprint,
                            },
                            score: hit.score,
                        })
                        .collect::<Vec<_>>(),
                )
            }),
        // Filter groups never reach a V3 base: it advertises no
        // filter property, so a filtered query was refused above.
        OpenedTextReader::V3Base(reader) if canonical_groups.is_empty() => reader
            .search_query_global(expanded, global, segment_limit)
            .await
            .map(|hits| {
                Some(
                    hits.into_iter()
                        .map(|(node_id, score)| TextCandidate {
                            node_id,
                            version: TextCandidateVersion::V3Base,
                            score,
                        })
                        .collect::<Vec<_>>(),
                )
            }),
        OpenedTextReader::V3Base(_) => Ok(None),
    };
    let candidates = match searched {
        Ok(Some(candidates)) => candidates,
        Ok(None) => return Ok(None),
        Err(error) if optional_accelerator_fallback(&error) => {
            tracing::warn!(
                index = index_name,
                segment = %segment.segment.sst_id,
                error = %error,
                "Search-LSM text segment query failed; falling back atomically"
            );
            return Ok(None);
        }
        Err(error) => return Err(error),
    };
    drop(segment_stage);
    let mut reconcile_stage = crate::op_timing::SearchStage::start("reconcile");
    reconcile_stage.set_detail(candidates.len() as u64);
    match reconcile_text_candidates(generation, &candidates).await {
        Ok(Some(accepted)) => Ok(Some((candidates.len(), accepted))),
        Ok(None) => Ok(None),
        Err(error) if optional_accelerator_fallback(&error) => Ok(None),
        Err(error) => Err(error),
    }
}

/// The ranked search of the generation itself under `global` statistics.
#[cfg(all(test, feature = "text-index"))]
async fn search_text_generation(
    generation: &OpenedTextGeneration,
    index_name: &str,
    expanded: &crate::text::TextQuery,
    global: &crate::sst::text::v4::TextV4GlobalStats,
    k: Option<usize>,
    canonical_groups: &[(String, Vec<SearchFilterValue>)],
) -> Result<ActiveSearch<Vec<(NodeId, f64)>>> {
    search_text_generation_with(
        generation,
        index_name,
        expanded,
        global,
        k,
        canonical_groups,
        None,
    )
    .await
}

/// The ranked search of the generation itself under `global` statistics,
/// each segment restricted to its member mask when `member_masks` is given
/// (3.6 c-v2).
#[cfg(feature = "text-index")]
async fn search_text_generation_with(
    generation: &OpenedTextGeneration,
    index_name: &str,
    expanded: &crate::text::TextQuery,
    global: &crate::sst::text::v4::TextV4GlobalStats,
    k: Option<usize>,
    canonical_groups: &[(String, Vec<SearchFilterValue>)],
    member_masks: Option<&SegmentMemberMasks>,
) -> Result<ActiveSearch<Vec<(NodeId, f64)>>> {
    let member_search = member_masks.is_some();
    let result_cap = crate::search_workspace::search_max_text_result_hits();
    let segment_limit_cap = result_cap.saturating_add(1);
    let retained = match k {
        Some(limit) => limit.min(usize::try_from(generation.document_count).unwrap_or(usize::MAX)),
        None => segment_limit_cap,
    };
    if retained == 0 {
        return Ok(ActiveSearch::Ready(Vec::new()));
    }
    if retained > segment_limit_cap {
        tracing::debug!(
            index = index_name,
            retained,
            segment_limit_cap,
            "Search-LSM FT4 coordinator result exceeds its bounded materialisation cap"
        );
        return Ok(ActiveSearch::Unavailable);
    }
    if let Some((base, base_reader)) = generation
        .authoritative_single_base(&[])
        .and_then(|base| base.v4().map(|reader| (base, reader)))
    {
        // An unbounded search on the authoritative base: the base's hits are
        // the answer, so the scorer may stop at the first hit past the cap.
        let bound = if k.is_none() && crate::search_query_telemetry::early_result_limit_enabled() {
            crate::sst::text::v4::TextResultBound::AllUpTo(result_cap)
        } else {
            crate::sst::text::v4::TextResultBound::TopK(retained)
        };
        // The single base is segment 0 of the generation.
        let member_mask = member_masks.and_then(|masks| masks.get(0));
        if member_search && member_mask.is_none() {
            return Ok(ActiveSearch::Unavailable);
        }
        let result = match base_reader
            .search_query_base_block_max_members(
                expanded,
                global,
                bound,
                canonical_groups,
                member_mask,
            )
            .await
        {
            Ok(result) => result,
            Err(error) if optional_accelerator_fallback(&error) => {
                tracing::warn!(
                    index = index_name,
                    segment = %base.segment.sst_id,
                    error = %error,
                    "authoritative FT4 base fast path failed; falling back atomically"
                );
                return Ok(ActiveSearch::Unavailable);
            }
            Err(error) => return Err(error),
        };
        if result.applied_filter_groups != canonical_groups.len()
            && !(result.hits.is_empty() && result.applied_filter_groups == 0)
        {
            return Ok(ActiveSearch::Unavailable);
        }
        if k.is_none() && result.hits.len() > result_cap {
            return Err(Error::SearchResultLimitExceeded {
                index_kind: "full-text",
                estimated_bytes: result.hits.len().saturating_mul(
                    crate::search_workspace::MATERIALISED_TEXT_RESULT_BYTES_PER_HIT,
                ),
                limit_bytes: crate::search_workspace::search_max_result_bytes(),
            });
        }
        let postings_decoded = result.postings_decoded;
        let posting_blocks_fetched = result.posting_blocks_fetched;
        let posting_blocks_skipped = result.posting_blocks_skipped;
        let block_max_pruning = result.block_max_pruning;
        let block_max_fallback = result.block_max_fallback.unwrap_or("none");
        let hits = result
            .hits
            .into_iter()
            .map(|hit| (NodeId(Uuid::from_bytes(hit.node_id)), hit.score))
            .collect::<Vec<_>>();
        tracing::debug!(
            index = index_name,
            generation = %generation.state.generation_id,
            documents = generation.document_count,
            returned = hits.len(),
            postings_decoded,
            posting_blocks_fetched,
            posting_blocks_skipped,
            block_max_pruning,
            block_max_fallback,
            "Search-LSM text query used authoritative single-base fast path"
        );
        return Ok(ActiveSearch::Ready(hits));
    }
    let mut ranked = BoundedTextResults::new(retained);
    // Every segment's first scoring round (search, then reconciliation) is
    // independent of the others and of the heap: issue them together, then
    // consume them in segment order, so the pushes, the refills and the
    // first outcome that ends the search are the serial loop's. Unbounded
    // or large searches keep the serial loop (bounded candidates held).
    let first_round_limit = retained.saturating_mul(TEXT_SEGMENT_OVERFETCH);
    let concurrent = generation.segments.len() > 1
        && first_round_limit <= crate::cold_path::TEXT_CONCURRENT_ROUND_MAX_CANDIDATES
        && crate::cold_path::text_segment_search_concurrent();
    if generation.segments.len() > 1 {
        crate::cold_path::note_text_segment_search(concurrent);
    }
    let mut first_rounds = if concurrent {
        use futures::StreamExt as _;
        // Collected eagerly: see `probe_winners` for why no closure may sit
        // in the stream type.
        let rounds = generation
            .segments
            .iter()
            .enumerate()
            .filter(|(_, segment)| segment.local_document_count() > 0)
            .map(|(position, segment)| {
                let local_documents =
                    usize::try_from(segment.local_document_count()).unwrap_or(usize::MAX);
                let segment_limit = first_round_limit
                    .min(local_documents.min(segment_limit_cap).max(1))
                    .max(1);
                text_segment_round(
                    generation,
                    segment,
                    index_name,
                    expanded,
                    global,
                    segment_limit,
                    canonical_groups,
                    member_masks.and_then(|masks| masks.get(position)),
                    member_search,
                )
            })
            .collect::<Vec<_>>();
        // Driven to completion before the ordered walk below: a refill that
        // walk awaits never leaves half-polled rounds holding store permits.
        // At most one bounded first round per segment is held.
        let rounds: Vec<_> = futures::stream::iter(rounds)
            .buffered(SEARCH_SEGMENT_FANOUT)
            .collect()
            .await;
        Some(rounds.into_iter())
    } else {
        None
    };
    for (position, segment) in generation.segments.iter().enumerate() {
        let local_documents = usize::try_from(segment.local_document_count()).unwrap_or(usize::MAX);
        if local_documents == 0 {
            continue;
        }
        let member_mask = member_masks.and_then(|masks| masks.get(position));
        let mut prefetched = match first_rounds.as_mut() {
            Some(rounds) => Some(rounds.next().ok_or_else(|| {
                Error::invariant("Search-LSM text first round missing for a segment")
            })?),
            None => None,
        };
        // Asking every segment for its complete match set made a `LIMIT 10`
        // query materialise hundreds of thousands of hits per segment. Scores
        // come from reconciled global statistics, so they are comparable across
        // segments: once `retained` of a segment's highest-scoring rows survive
        // reconciliation, everything it did not return scores no higher and
        // cannot enter the global top-k. Ties at the boundary resolve
        // arbitrarily, as they already do inside the heap.
        let segment_ceiling = local_documents.min(segment_limit_cap).max(1);
        let mut segment_limit = retained
            .saturating_mul(TEXT_SEGMENT_OVERFETCH)
            .min(segment_ceiling)
            .max(1);
        loop {
            let round = match prefetched.take() {
                Some(round) => round,
                None => {
                    text_segment_round(
                        generation,
                        segment,
                        index_name,
                        expanded,
                        global,
                        segment_limit,
                        canonical_groups,
                        member_mask,
                        member_search,
                    )
                    .await
                }
            };
            let Some((candidates_len, accepted)) = round? else {
                return Ok(ActiveSearch::Unavailable);
            };
            let matching_exhausted =
                local_documents <= segment_limit || candidates_len < segment_limit;
            let accepted_len = accepted.len();
            // Re-pushing a superset is safe: the heap deduplicates by node id.
            for candidate in accepted {
                ranked.push(candidate);
            }
            if accepted_len >= retained || matching_exhausted {
                break;
            }
            if segment_limit >= segment_ceiling {
                tracing::debug!(
                    index = index_name,
                    segment = %segment.segment.sst_id,
                    segment_limit,
                    "Search-LSM FT4 reconciliation exceeds its bounded result cap"
                );
                return Ok(ActiveSearch::Unavailable);
            }
            segment_limit = segment_limit.saturating_mul(4).min(segment_ceiling);
        }
    }
    if k.is_none() && (ranked.evicted || ranked.heap.len() > result_cap) {
        return Err(Error::SearchResultLimitExceeded {
            index_kind: "full-text",
            estimated_bytes: ranked
                .heap
                .len()
                .max(result_cap.saturating_add(1))
                .saturating_mul(crate::search_workspace::MATERIALISED_TEXT_RESULT_BYTES_PER_HIT),
            limit_bytes: crate::search_workspace::search_max_result_bytes(),
        });
    }
    let hits = ranked.finish();
    tracing::debug!(
        index = index_name,
        generation = %generation.state.generation_id,
        segments = generation.segments.len(),
        documents = generation.document_count,
        returned = hits.len(),
        "Search-LSM text query reconciled"
    );
    Ok(ActiveSearch::Ready(hits))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(any(feature = "text-index", feature = "vector-index"))]
    use object_store::memory::InMemory;
    #[cfg(any(feature = "text-index", feature = "vector-index"))]
    use object_store::{ObjectStore, ObjectStoreExt};

    /// A new id for each object a fixture writes. Decoded segments are
    /// cached process-wide by their immutable SST id, as in production where
    /// every id is new; fixed ids shared by fixtures of different content
    /// (or a fixture whose segment a test deletes) would let one test read
    /// another test's cached segment when they run in one process.
    #[cfg(any(feature = "text-index", feature = "vector-index"))]
    fn fixture_object_id() -> Uuid {
        Uuid::now_v7()
    }

    #[cfg(feature = "vector-index")]
    struct VectorFixture {
        loaded: crate::manifest::LoadedManifest,
        store: Arc<dyn ObjectStore>,
        paths: crate::paths::NamespacePaths,
        barrier_path: String,
        first_segment_path: String,
        first_segment_len: usize,
    }

    #[cfg(feature = "vector-index")]
    fn vector_payload(vector: [f32; 2], vigente: bool) -> crate::sst::vector::v6::VectorV6Payload {
        crate::sst::vector::v6::VectorV6Payload {
            vector: vector.into(),
            filters: BTreeMap::from([("vigente".into(), SearchFilterValue::Bool(vigente))]),
        }
    }

    #[cfg(feature = "vector-index")]
    fn search_descriptor(
        segment: &SearchSegmentRef,
        path: String,
        size_bytes: u64,
        index: &crate::manifest::VectorIndexDescriptor,
    ) -> SstDescriptor {
        SstDescriptor {
            id: segment.sst_id,
            kind: crate::manifest::SstKind::VectorGraph,
            scope: index.name.clone(),
            level: crate::manifest::SstLevel(0),
            path,
            size_bytes,
            row_count: segment.live_payload_count,
            created_at: chrono::Utc::now(),
            min_key: [0; 16],
            max_key: [0xFF; 16],
            min_lsn: segment.min_lsn,
            max_lsn: segment.max_lsn,
            schema_version_min: 0,
            schema_version_max: 0,
            property_stats: Vec::new(),
            kind_specific: crate::manifest::KindSpecificStats::VectorGraph {
                dim: index.dim,
                metric: "cosine".into(),
                point_count: segment.live_payload_count,
                r: index.r,
                l_build: index.l_build,
                alpha: index.alpha,
                entry_medoid: 0,
            },
            bloom: None,
            unique_property_indices: Vec::new(),
            equality_property_indices: Vec::new(),
            composite_equality_indices: Vec::new(),
            label_index: None,
            node_locator: None,
            per_label_property_stats: Vec::new(),
            property_keys: None,
        }
    }

    #[cfg(any(feature = "text-index", feature = "vector-index"))]
    async fn put_relative(
        store: &Arc<dyn ObjectStore>,
        paths: &crate::paths::NamespacePaths,
        relative: &str,
        body: bytes::Bytes,
    ) {
        let absolute = format!("{}/{}", paths.namespace_prefix().as_ref(), relative);
        store.put(&Path::from(absolute), body.into()).await.unwrap();
    }

    #[cfg(feature = "vector-index")]
    #[tokio::test]
    async fn prefetch_stats_every_active_segment_and_barrier_once() {
        let fixture = vector_fixture().await;
        let memtable = crate::memtable::Memtable::new();
        let view = memtable.snapshot_view();
        let segment = Path::from(format!(
            "{}/{}",
            fixture.paths.namespace_prefix().as_ref(),
            fixture.first_segment_path
        ));
        let barrier = Path::from(format!(
            "{}/{}",
            fixture.paths.namespace_prefix().as_ref(),
            fixture.barrier_path
        ));
        let snapshot = Snapshot::new(fixture.loaded, &view, fixture.store.clone(), fixture.paths);
        let before = snapshot
            .try_vector_search("law_vec", &[1.0, 0.0], 2, 64)
            .await
            .unwrap();
        crate::range_cache::forget_create_only_heads_with_prefix(
            snapshot.paths.namespace_prefix().as_ref(),
        );
        assert!(!crate::range_cache::create_only_head_cached(
            &fixture.store,
            &segment
        ));

        let summary = snapshot.prefetch_read_metadata().await.unwrap();
        assert_eq!(summary.vector_indexes, 1);
        assert_eq!(summary.text_indexes, 0);
        assert!(crate::range_cache::create_only_head_cached(
            &fixture.store,
            &segment
        ));
        assert!(crate::range_cache::create_only_head_cached(
            &fixture.store,
            &barrier
        ));
        // Prefetching changes no answer.
        let after = snapshot
            .try_vector_search("law_vec", &[1.0, 0.0], 2, 64)
            .await
            .unwrap();
        assert_eq!(format!("{before:?}"), format!("{after:?}"));
    }

    #[cfg(feature = "vector-index")]
    async fn vector_fixture() -> VectorFixture {
        vector_fixture_with_conflict(false).await
    }

    #[cfg(feature = "vector-index")]
    async fn vector_fixture_with_conflict(equal_lsn_conflict: bool) -> VectorFixture {
        use crate::manifest::{
            LoadedManifest, Manifest, ManifestPointer, VectorIndexDescriptor, VectorQuantization,
        };
        use crate::search_lsm::{
            encode_search_barrier, search_barrier_descriptor, vector_catalog_signature,
            SearchEventRange, SearchLsmStatus,
        };
        use crate::sst::vector::v6::{
            build_delta_v6, VectorV6BuildContext, VectorV6BuildOptions, VectorV6Mutation,
        };

        let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let paths = crate::paths::NamespacePaths::new(
            "tests",
            namidb_core::NamespaceId::new("search-lsm-vector-read").unwrap(),
        );
        let index = VectorIndexDescriptor {
            name: "law_vec".into(),
            label: "Articulo".into(),
            property: "embedding".into(),
            dim: 2,
            metric: VectorMetric::Cosine,
            r: 8,
            l_build: 16,
            alpha: 1.2,
            quantization: VectorQuantization::None,
        };
        let writer_id = Uuid::from_u128(700);
        let mut manifest = Manifest::empty(crate::fence::Epoch::ZERO, writer_id);
        manifest.vector_indexes.push(index.clone());
        let mut state = SearchLsmState {
            index_name: index.name.clone(),
            kind: SearchLsmKind::Vector,
            catalog_signature: vector_catalog_signature(&manifest, &index),
            generation_id: Uuid::from_u128(701),
            status: SearchLsmStatus::Building,
            ..SearchLsmState::default()
        };
        let id = |value| *Uuid::from_u128(value).as_bytes();
        let a0 = vector_payload([1.0, 0.0], true);
        let b0 = vector_payload([0.95, 0.05], false);
        let c0 = vector_payload([0.0, 1.0], true);
        let a1 = vector_payload([-1.0, 0.0], true);
        let d0 = vector_payload([0.8, 0.2], true);
        let c1 = vector_payload([0.0, 1.0], false);
        let e0 = vector_payload([0.7, 0.3], true);
        let mutation_sets = vec![
            vec![
                VectorV6Mutation {
                    node_id: id(1),
                    lsn: 1,
                    before: None,
                    after: Some(a0.clone()),
                },
                VectorV6Mutation {
                    node_id: id(2),
                    lsn: 2,
                    before: None,
                    after: Some(b0.clone()),
                },
                VectorV6Mutation {
                    node_id: id(3),
                    lsn: 3,
                    before: None,
                    after: Some(c0.clone()),
                },
            ],
            vec![
                VectorV6Mutation {
                    node_id: id(1),
                    lsn: if equal_lsn_conflict { 1 } else { 4 },
                    before: Some(a0),
                    after: Some(a1),
                },
                VectorV6Mutation {
                    node_id: id(2),
                    lsn: 5,
                    before: Some(b0),
                    after: None,
                },
                VectorV6Mutation {
                    node_id: id(4),
                    lsn: 6,
                    before: None,
                    after: Some(d0),
                },
            ],
            vec![
                VectorV6Mutation {
                    node_id: id(3),
                    lsn: 7,
                    before: Some(c0),
                    after: Some(c1),
                },
                VectorV6Mutation {
                    node_id: id(5),
                    lsn: 8,
                    before: None,
                    after: Some(e0),
                },
            ],
        ];

        let mut segments = Vec::new();
        let mut descriptors = Vec::new();
        let mut first_segment_path = String::new();
        let mut first_segment_len = 0usize;
        for (ordinal, mutations) in mutation_sets.into_iter().enumerate() {
            let sst_id = fixture_object_id();
            let artifact = build_delta_v6(
                &state,
                &index,
                VectorV6BuildContext {
                    sst_id,
                    event_ranges: vec![SearchEventRange::new(ordinal as u64, ordinal as u64 + 1)],
                    complete_filter_properties: vec!["vigente".into()],
                },
                mutations,
                VectorV6BuildOptions {
                    rows_per_page: 2,
                    compression_level: 1,
                },
            )
            .unwrap()
            .unwrap();
            let relative = format!("sst/L0/{sst_id}.vg");
            if ordinal == 0 {
                first_segment_path = relative.clone();
                first_segment_len = artifact.body.len();
            }
            put_relative(&store, &paths, &relative, artifact.body.clone()).await;
            descriptors.push(search_descriptor(
                &artifact.output.segment,
                relative,
                artifact.body.len() as u64,
                &index,
            ));
            segments.push(artifact.output.segment);
        }
        let barrier_id = fixture_object_id();
        state.status = SearchLsmStatus::Active;
        state.next_event_seq = segments.len() as u64;
        state.segments = segments;
        state.compat_barrier_sst_id = Some(barrier_id);
        let barrier = encode_search_barrier(&state).unwrap();
        let barrier_path = format!("sst/L0/{barrier_id}.slb");
        put_relative(&store, &paths, &barrier_path, barrier.clone()).await;
        descriptors.push(search_barrier_descriptor(
            &state,
            barrier_id,
            crate::manifest::SstLevel(0),
            barrier_path.clone(),
            barrier.len() as u64,
        ));
        manifest.ssts = descriptors;
        manifest.search_lsm.push(state);
        let pointer = ManifestPointer {
            version: manifest.version,
            epoch: manifest.epoch,
            manifest_path: "manifest/v0.json".into(),
        };
        VectorFixture {
            loaded: LoadedManifest::new(pointer, None, None, manifest),
            store,
            paths,
            barrier_path,
            first_segment_path,
            first_segment_len,
        }
    }

    #[cfg(feature = "text-index")]
    struct TextFixture {
        loaded: crate::manifest::LoadedManifest,
        store: Arc<dyn ObjectStore>,
        paths: crate::paths::NamespacePaths,
    }

    #[cfg(feature = "text-index")]
    fn text_payload(text: &str, vigente: bool) -> crate::sst::text::v4::TextV4Payload {
        crate::sst::text::v4::TextV4Payload {
            text: text.into(),
            filters: BTreeMap::from([("vigente".into(), SearchFilterValue::Bool(vigente))]),
        }
    }

    #[cfg(feature = "text-index")]
    fn text_search_descriptor(
        segment: &SearchSegmentRef,
        path: String,
        size_bytes: u64,
        index_name: &str,
    ) -> SstDescriptor {
        SstDescriptor {
            id: segment.sst_id,
            kind: crate::manifest::SstKind::TextIndex,
            scope: index_name.into(),
            level: crate::manifest::SstLevel(0),
            path,
            size_bytes,
            row_count: segment.live_payload_count,
            created_at: chrono::Utc::now(),
            min_key: [0; 16],
            max_key: [0xFF; 16],
            min_lsn: segment.min_lsn,
            max_lsn: segment.max_lsn,
            schema_version_min: 0,
            schema_version_max: 0,
            property_stats: Vec::new(),
            kind_specific: crate::manifest::KindSpecificStats::TextIndex {
                doc_count: segment.live_payload_count,
                term_count: 0,
                total_len: 0,
            },
            bloom: None,
            unique_property_indices: Vec::new(),
            equality_property_indices: Vec::new(),
            composite_equality_indices: Vec::new(),
            label_index: None,
            node_locator: None,
            per_label_property_stats: Vec::new(),
            property_keys: None,
        }
    }

    #[cfg(feature = "text-index")]
    async fn text_fixture() -> TextFixture {
        use crate::manifest::{LoadedManifest, Manifest, ManifestPointer, TextIndexDescriptor};
        use crate::search_lsm::{
            encode_search_barrier, search_barrier_descriptor, text_lsm_catalog_signature,
            SearchEventRange, SearchLsmStatus,
        };
        use crate::sst::text::v4::{
            build_delta_v4, TextV4BuildContext, TextV4BuildOptions, TextV4Mutation,
        };

        let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let paths = crate::paths::NamespacePaths::new(
            "tests",
            namidb_core::NamespaceId::new("search-lsm-text-read").unwrap(),
        );
        let index =
            TextIndexDescriptor::new("law_text".into(), "Articulo".into(), vec!["texto".into()]);
        let writer_id = Uuid::from_u128(800);
        let mut manifest = Manifest::empty(crate::fence::Epoch::ZERO, writer_id);
        manifest.text_indexes.push(index.clone());
        let mut state = SearchLsmState {
            index_name: index.name.clone(),
            kind: SearchLsmKind::Text,
            catalog_signature: text_lsm_catalog_signature(&manifest, &index),
            generation_id: Uuid::from_u128(801),
            status: SearchLsmStatus::Building,
            ..SearchLsmState::default()
        };
        let id = |value| *Uuid::from_u128(value).as_bytes();
        let a0 = text_payload("aardvark alpha obsolete", true);
        let b0 = text_payload("alpha beta", true);
        let c0 = text_payload("gamma", false);
        let a1 = text_payload("omega", true);
        let d0 = text_payload("alpha delta", true);
        let c1 = text_payload("gamma", true);
        let e0 = text_payload("alpha epsilon", false);
        let mutation_sets = vec![
            vec![
                TextV4Mutation {
                    node_id: id(1),
                    lsn: 1,
                    before: None,
                    after: Some(a0.clone()),
                },
                TextV4Mutation {
                    node_id: id(2),
                    lsn: 2,
                    before: None,
                    after: Some(b0.clone()),
                },
                TextV4Mutation {
                    node_id: id(3),
                    lsn: 3,
                    before: None,
                    after: Some(c0.clone()),
                },
            ],
            vec![
                TextV4Mutation {
                    node_id: id(1),
                    lsn: 4,
                    before: Some(a0),
                    after: Some(a1),
                },
                TextV4Mutation {
                    node_id: id(2),
                    lsn: 5,
                    before: Some(b0),
                    after: None,
                },
                TextV4Mutation {
                    node_id: id(4),
                    lsn: 6,
                    before: None,
                    after: Some(d0),
                },
            ],
            vec![
                TextV4Mutation {
                    node_id: id(3),
                    lsn: 7,
                    before: Some(c0),
                    after: Some(c1),
                },
                TextV4Mutation {
                    node_id: id(5),
                    lsn: 8,
                    before: None,
                    after: Some(e0),
                },
            ],
        ];
        let mut segments = Vec::new();
        let mut descriptors = Vec::new();
        for (ordinal, mutations) in mutation_sets.into_iter().enumerate() {
            let sst_id = fixture_object_id();
            let artifact = build_delta_v4(
                &state,
                TextV4BuildContext {
                    analyzer: crate::text::TextAnalyzer::default(),
                    sst_id,
                    event_ranges: vec![SearchEventRange::new(ordinal as u64, ordinal as u64 + 1)],
                    complete_filter_properties: vec!["vigente".into()],
                },
                mutations,
                TextV4BuildOptions {
                    postings_per_block: 2,
                    terms_per_dictionary_block: 2,
                    compression_level: 1,
                },
            )
            .unwrap()
            .unwrap();
            let relative = format!("sst/L0/{sst_id}.ft");
            put_relative(&store, &paths, &relative, artifact.body.clone()).await;
            descriptors.push(text_search_descriptor(
                &artifact.output.segment,
                relative,
                artifact.body.len() as u64,
                &index.name,
            ));
            segments.push(artifact.output.segment);
        }
        let barrier_id = fixture_object_id();
        state.status = SearchLsmStatus::Active;
        state.next_event_seq = segments.len() as u64;
        state.segments = segments;
        state.compat_barrier_sst_id = Some(barrier_id);
        let barrier = encode_search_barrier(&state).unwrap();
        let barrier_path = format!("sst/L0/{barrier_id}.slb");
        put_relative(&store, &paths, &barrier_path, barrier.clone()).await;
        descriptors.push(search_barrier_descriptor(
            &state,
            barrier_id,
            crate::manifest::SstLevel(0),
            barrier_path,
            barrier.len() as u64,
        ));
        manifest.ssts = descriptors;
        manifest.search_lsm.push(state);
        let pointer = ManifestPointer {
            version: manifest.version,
            epoch: manifest.epoch,
            manifest_path: "manifest/v0.json".into(),
        };
        TextFixture {
            loaded: LoadedManifest::new(pointer, None, None, manifest),
            store,
            paths,
        }
    }

    #[cfg(feature = "text-index")]
    async fn authoritative_text_base_fixture() -> TextFixture {
        use crate::manifest::{LoadedManifest, Manifest, ManifestPointer, TextIndexDescriptor};
        use crate::search_lsm::{
            encode_search_barrier, search_barrier_descriptor, text_lsm_catalog_signature,
            SearchEventRange, SearchLsmStatus,
        };
        use crate::sst::text::v4::{
            build_base_v4, TextV4BuildContext, TextV4BuildOptions, TextV4Mutation,
        };

        let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let paths = crate::paths::NamespacePaths::new(
            "tests",
            namidb_core::NamespaceId::new("search-lsm-text-base-read").unwrap(),
        );
        let index =
            TextIndexDescriptor::new("law_text".into(), "Articulo".into(), vec!["texto".into()]);
        let writer_id = Uuid::from_u128(900);
        let mut manifest = Manifest::empty(crate::fence::Epoch::ZERO, writer_id);
        manifest.text_indexes.push(index.clone());
        let mut state = SearchLsmState {
            index_name: index.name.clone(),
            kind: SearchLsmKind::Text,
            catalog_signature: text_lsm_catalog_signature(&manifest, &index),
            generation_id: Uuid::from_u128(901),
            status: SearchLsmStatus::Building,
            base_frontier: Some(1),
            next_event_seq: 1,
            ..SearchLsmState::default()
        };
        let documents = (1..=32u128)
            .map(|value| TextV4Mutation {
                node_id: *Uuid::from_u128(value).as_bytes(),
                lsn: value as u64,
                before: None,
                after: Some(text_payload(
                    if value == 1 {
                        "rare rare rare common"
                    } else {
                        "common tail"
                    },
                    value % 2 == 1,
                )),
            })
            .collect::<Vec<_>>();
        let sst_id = fixture_object_id();
        let artifact = build_base_v4(
            &state,
            TextV4BuildContext {
                analyzer: crate::text::TextAnalyzer::default(),
                sst_id,
                event_ranges: vec![SearchEventRange::new(0, 1)],
                complete_filter_properties: vec!["vigente".into()],
            },
            documents,
            TextV4BuildOptions {
                postings_per_block: 2,
                terms_per_dictionary_block: 2,
                compression_level: 1,
            },
        )
        .unwrap()
        .unwrap();
        let relative = format!("sst/L0/{sst_id}.ft");
        put_relative(&store, &paths, &relative, artifact.body.clone()).await;
        let mut descriptors = vec![text_search_descriptor(
            &artifact.output.segment,
            relative,
            artifact.body.len() as u64,
            &index.name,
        )];
        state.status = SearchLsmStatus::Active;
        state.segments = vec![artifact.output.segment];
        let barrier_id = fixture_object_id();
        state.compat_barrier_sst_id = Some(barrier_id);
        let barrier = encode_search_barrier(&state).unwrap();
        let barrier_path = format!("sst/L0/{barrier_id}.slb");
        put_relative(&store, &paths, &barrier_path, barrier.clone()).await;
        descriptors.push(search_barrier_descriptor(
            &state,
            barrier_id,
            crate::manifest::SstLevel(0),
            barrier_path,
            barrier.len() as u64,
        ));
        manifest.ssts = descriptors;
        manifest.search_lsm.push(state);
        let pointer = ManifestPointer {
            version: manifest.version,
            epoch: manifest.epoch,
            manifest_path: "manifest/v0.json".into(),
        };
        TextFixture {
            loaded: LoadedManifest::new(pointer, None, None, manifest),
            store,
            paths,
        }
    }

    /// The corpus of [`authoritative_text_base_fixture`] held by the
    /// generation's first delta (events `[0, 1)`), followed by
    /// `proven_empty_tail` flushes that changed no indexed text.
    #[cfg(feature = "text-index")]
    async fn singleton_text_delta_fixture(proven_empty_tail: u64) -> TextFixture {
        use crate::manifest::{LoadedManifest, Manifest, ManifestPointer, TextIndexDescriptor};
        use crate::search_lsm::{
            encode_search_barrier, search_barrier_descriptor, text_lsm_catalog_signature,
            SearchEventRange, SearchLsmStatus,
        };
        use crate::sst::text::v4::{
            build_delta_v4, TextV4BuildContext, TextV4BuildOptions, TextV4Mutation,
        };

        let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let paths = crate::paths::NamespacePaths::new(
            "tests",
            namidb_core::NamespaceId::new("search-lsm-text-singleton-delta").unwrap(),
        );
        let index =
            TextIndexDescriptor::new("law_text".into(), "Articulo".into(), vec!["texto".into()]);
        let mut manifest = Manifest::empty(crate::fence::Epoch::ZERO, Uuid::from_u128(950));
        manifest.text_indexes.push(index.clone());
        let mut state = SearchLsmState {
            index_name: index.name.clone(),
            kind: SearchLsmKind::Text,
            catalog_signature: text_lsm_catalog_signature(&manifest, &index),
            generation_id: Uuid::from_u128(951),
            status: SearchLsmStatus::Building,
            ..SearchLsmState::default()
        };
        let documents = (1..=32u128)
            .map(|value| TextV4Mutation {
                node_id: *Uuid::from_u128(value).as_bytes(),
                lsn: value as u64,
                before: None,
                after: Some(text_payload(
                    if value == 1 {
                        "rare rare rare common"
                    } else if value % 5 == 0 {
                        "common common tail tail tail"
                    } else {
                        "common tail"
                    },
                    value % 2 == 1,
                )),
            })
            .collect::<Vec<_>>();
        let sst_id = fixture_object_id();
        let artifact = build_delta_v4(
            &state,
            TextV4BuildContext {
                analyzer: crate::text::TextAnalyzer::default(),
                sst_id,
                event_ranges: vec![SearchEventRange::new(0, 1)],
                complete_filter_properties: vec!["vigente".into()],
            },
            documents,
            TextV4BuildOptions {
                postings_per_block: 2,
                terms_per_dictionary_block: 2,
                compression_level: 1,
            },
        )
        .unwrap()
        .unwrap();
        let relative = format!("sst/L0/{sst_id}.ft");
        put_relative(&store, &paths, &relative, artifact.body.clone()).await;
        let mut descriptors = vec![text_search_descriptor(
            &artifact.output.segment,
            relative,
            artifact.body.len() as u64,
            &index.name,
        )];
        state.status = SearchLsmStatus::Active;
        state.segments = vec![artifact.output.segment];
        state.proven_empty_event_ranges = (1..=proven_empty_tail)
            .map(|event| SearchEventRange::new(event, event + 1))
            .collect();
        state.next_event_seq = 1 + proven_empty_tail;
        let barrier_id = fixture_object_id();
        state.compat_barrier_sst_id = Some(barrier_id);
        let barrier = encode_search_barrier(&state).unwrap();
        let barrier_path = format!("sst/L0/{barrier_id}.slb");
        put_relative(&store, &paths, &barrier_path, barrier.clone()).await;
        descriptors.push(search_barrier_descriptor(
            &state,
            barrier_id,
            crate::manifest::SstLevel(0),
            barrier_path,
            barrier.len() as u64,
        ));
        manifest.ssts = descriptors;
        manifest.search_lsm.push(state);
        let pointer = ManifestPointer {
            version: manifest.version,
            epoch: manifest.epoch,
            manifest_path: "manifest/v0.json".into(),
        };
        TextFixture {
            loaded: LoadedManifest::new(pointer, None, None, manifest),
            store,
            paths,
        }
    }

    #[cfg(feature = "text-index")]
    #[tokio::test]
    async fn complete_singleton_delta_serves_block_max_with_exhaustive_parity() {
        for proven_empty_tail in [0, 3] {
            let fixture = singleton_text_delta_fixture(proven_empty_tail).await;
            let memtable = crate::memtable::Memtable::new();
            let view = memtable.snapshot_view();
            let snapshot = Snapshot::new(fixture.loaded, &view, fixture.store, fixture.paths);
            let mut generation = match open_text_generation(&snapshot, "law_text").await.unwrap() {
                ActiveSearch::Ready(generation) => generation,
                other => panic!("expected an active generation, found {other:?}"),
            };
            assert!(
                generation.authoritative_single_base(&[]).is_some(),
                "a first delta covering every unproven event is the whole corpus \
                 (proven-empty tail {proven_empty_tail})"
            );
            assert!(generation
                .authoritative_single_base(&[*Uuid::from_u128(500).as_bytes()])
                .is_none());
            for query in ["rare common", "common tail", "tail"] {
                let parsed = crate::text::parse_query(query);
                let global = global_text_stats(&generation, &parsed)
                    .await
                    .unwrap()
                    .unwrap();
                let reader = generation.segments[0].v4().expect("an FT4 segment");
                for k in [1, 3, 32] {
                    let fast = reader
                        .search_query_base_block_max_exact(&parsed, &global, k, &[])
                        .await
                        .unwrap();
                    assert!(fast.block_max_pruning, "{query} k={k}");
                    assert_eq!(fast.block_max_fallback, None, "{query} k={k}");
                    let exhaustive = reader
                        .search_query_exact(&parsed, &global, k, &[])
                        .await
                        .unwrap();
                    let key = |hits: &[crate::sst::text::v4::TextV4Hit]| {
                        hits.iter()
                            .map(|hit| (hit.node_id, hit.score.to_bits()))
                            .collect::<Vec<_>>()
                    };
                    assert_eq!(key(&fast.hits), key(&exhaustive.hits), "{query} k={k}");
                    let served = snapshot
                        .text_search("law_text", "Articulo", &parsed, Some(k))
                        .await
                        .unwrap()
                        .unwrap();
                    assert_eq!(
                        served
                            .iter()
                            .map(|(id, score)| (*id.0.as_bytes(), score.to_bits()))
                            .collect::<Vec<_>>(),
                        key(&exhaustive.hits),
                        "{query} k={k}"
                    );
                }
            }
            // An unproven event (a gap in coverage) is not a complete corpus.
            generation.state.next_event_seq += 1;
            assert!(generation.authoritative_single_base(&[]).is_none());
        }
    }

    #[cfg(feature = "text-index")]
    #[test]
    fn event_coverage_requires_a_contiguous_exact_cover() {
        use crate::search_lsm::SearchEventRange as R;
        assert!(events_fully_covered(R::new(0, 4), &[], 4));
        assert!(events_fully_covered(
            R::new(0, 4),
            &[R::new(5, 6), R::new(4, 5)],
            6
        ));
        assert!(
            !events_fully_covered(R::new(0, 4), &[R::new(5, 6)], 6),
            "gap"
        );
        assert!(
            !events_fully_covered(R::new(0, 4), &[R::new(3, 6)], 6),
            "overlap"
        );
        assert!(
            !events_fully_covered(R::new(0, 4), &[R::new(4, 5)], 6),
            "short"
        );
        assert!(
            !events_fully_covered(R::new(1, 4), &[], 4),
            "not from event 0"
        );
        assert!(
            !events_fully_covered(R::new(0, 4), &[], 3),
            "past the frontier"
        );
    }

    #[test]
    fn checked_statistics_reject_wrong_modes_and_underflow() {
        assert_eq!(
            apply_stat(SearchSegmentRole::Base, 99, SearchStatValue::Absolute(7)),
            Some(7)
        );
        assert_eq!(
            apply_stat(SearchSegmentRole::Delta, 7, SearchStatValue::Delta(-3)),
            Some(4)
        );
        assert_eq!(
            apply_stat(SearchSegmentRole::Delta, 2, SearchStatValue::Delta(-3)),
            None
        );
        assert_eq!(
            apply_stat(SearchSegmentRole::Delta, 2, SearchStatValue::Absolute(3)),
            None
        );
    }

    #[test]
    fn exact_candidate_match_requires_live_winner() {
        let id = *Uuid::from_u128(1).as_bytes();
        assert!(versioned_candidate_wins(
            id,
            7,
            9,
            Some(SearchVersionRecord::live(id, 7, 9, 0))
        ));
        assert!(!versioned_candidate_wins(
            id,
            7,
            9,
            Some(SearchVersionRecord::suppress(id, 7, 9))
        ));
        assert!(!versioned_candidate_wins(
            id,
            7,
            9,
            Some(SearchVersionRecord::live(id, 8, 9, 0))
        ));
    }

    #[test]
    fn winner_oracle_prefers_lsn_and_rejects_semantic_ties() {
        let id = *Uuid::from_u128(1).as_bytes();
        let mut winner = None;
        assert!(!merge_winner_record(
            &mut winner,
            SearchVersionRecord::live(id, 4, 11, 0)
        ));
        assert!(!merge_winner_record(
            &mut winner,
            SearchVersionRecord::suppress(id, 9, 17)
        ));
        assert!(matches!(
            winner,
            Some(SearchVersionRecord {
                lsn: 9,
                operation: SearchVersionOperation::Suppress,
                ..
            })
        ));
        // The segment-local payload ordinal is deliberately irrelevant when
        // the canonical payload fingerprint and operation agree.
        let mut same = Some(SearchVersionRecord::live(id, 12, 21, 3));
        assert!(!merge_winner_record(
            &mut same,
            SearchVersionRecord::live(id, 12, 21, 99)
        ));
        assert!(merge_winner_record(
            &mut same,
            SearchVersionRecord::suppress(id, 12, 21)
        ));
        assert!(merge_winner_record(
            &mut same,
            SearchVersionRecord::live(id, 12, 22, 3)
        ));
    }

    #[cfg(feature = "vector-index")]
    #[tokio::test]
    async fn three_vg6_segments_reconcile_update_delete_filter_and_k_above_live() {
        let fixture = vector_fixture().await;
        let memtable = crate::memtable::Memtable::new();
        let view = memtable.snapshot_view();
        let snapshot = Snapshot::new(fixture.loaded, &view, fixture.store, fixture.paths);
        let (hits, point_count) = snapshot
            .try_vector_search_with_point_count("law_vec", &[1.0, 0.0], 10, 64)
            .await
            .unwrap()
            .expect("valid active VG6 generation");
        assert_eq!(point_count, 4);
        assert_eq!(
            hits.iter().map(|(id, _)| id.0).collect::<Vec<_>>(),
            [4u128, 5, 3, 1]
                .into_iter()
                .map(Uuid::from_u128)
                .collect::<Vec<_>>(),
            "stale high-score A and deleted B must not survive the winner oracle"
        );
        assert!(hits.windows(2).all(|pair| pair[0].1 >= pair[1].1));

        let filtered = snapshot
            .try_vector_search_filter_groups(
                "law_vec",
                &[1.0, 0.0],
                10,
                64,
                &[("vigente".into(), vec![Value::Bool(true)])],
            )
            .await
            .unwrap()
            .expect("valid filtered generation");
        let super::super::VectorFilterSearch::Applied {
            hits,
            point_count,
            eligible_count,
        } = filtered
        else {
            panic!("complete native filter must be applied");
        };
        assert_eq!(point_count, 4);
        assert_eq!(eligible_count, 3);
        assert_eq!(
            hits.iter().map(|(id, _)| id.0).collect::<Vec<_>>(),
            [4u128, 5, 1]
                .into_iter()
                .map(Uuid::from_u128)
                .collect::<Vec<_>>()
        );
    }

    /// Native applicability is decided per segment from metadata: a group
    /// every segment materialises is native, an unknown property or a
    /// value without a native form (null) is not; scores of a Search-LSM
    /// generation are exact.
    #[cfg(feature = "vector-index")]
    #[tokio::test]
    async fn vector_filter_groups_native_reports_per_segment() {
        let fixture = vector_fixture().await;
        let memtable = crate::memtable::Memtable::new();
        let view = memtable.snapshot_view();
        let snapshot = Snapshot::new(fixture.loaded, &view, fixture.store, fixture.paths);
        let native = |groups: Vec<(String, Vec<Value>)>| {
            let snapshot = &snapshot;
            async move {
                snapshot
                    .vector_filter_groups_native("law_vec", &groups)
                    .await
                    .unwrap()
            }
        };
        assert_eq!(native(vec![]).await, Some(true));
        assert_eq!(
            native(vec![("vigente".into(), vec![Value::Bool(true)])]).await,
            Some(true)
        );
        assert_eq!(
            native(vec![("missing".into(), vec![Value::Bool(true)])]).await,
            Some(false)
        );
        assert_eq!(
            native(vec![("vigente".into(), vec![Value::Null])]).await,
            Some(false)
        );
        assert_eq!(
            snapshot
                .vector_filter_groups_native("no_such_index", &[("vigente".into(), vec![])])
                .await
                .unwrap(),
            None
        );
        assert!(snapshot.vector_scores_exact("law_vec").await.unwrap());
        assert!(!snapshot.vector_scores_exact("no_such_index").await.unwrap());
    }

    /// A member-restricted search returns only admitted rows, reconciles
    /// versions like every route, applies native groups with the members,
    /// and proves completeness when every admitted row was considered.
    #[cfg(feature = "vector-index")]
    #[tokio::test]
    async fn member_restricted_search_reconciles_and_applies_groups() {
        let fixture = vector_fixture().await;
        let memtable = crate::memtable::Memtable::new();
        let view = memtable.snapshot_view();
        let snapshot = Snapshot::new(fixture.loaded, &view, fixture.store, fixture.paths);
        // Live rows: 1 (moved to -x), 3 (flag off), 4, 5; 2 was deleted.
        let admit = |id: &NodeId| [1u128, 2, 3, 4].contains(&id.0.as_u128());
        for exhaustive in [false, true] {
            let Some(super::super::VectorFilterSearch::Applied {
                hits,
                eligible_count,
                ..
            }) = snapshot
                .try_vector_search_where(
                    "law_vec",
                    &[1.0, 0.0],
                    10,
                    64,
                    &[],
                    Some(&admit),
                    exhaustive,
                )
                .await
                .unwrap()
            else {
                panic!("member search applies");
            };
            assert_eq!(
                hits.iter()
                    .map(|(id, _)| id.0.as_u128())
                    .collect::<Vec<_>>(),
                [4, 3, 1],
                "deleted 2 and stale versions never surface"
            );
            assert_eq!(eligible_count, 3);
            let Some(super::super::VectorFilterSearch::Applied { hits, .. }) = snapshot
                .try_vector_search_where(
                    "law_vec",
                    &[1.0, 0.0],
                    10,
                    64,
                    &[("vigente".into(), vec![Value::Bool(true)])],
                    Some(&admit),
                    exhaustive,
                )
                .await
                .unwrap()
            else {
                panic!("native groups apply with members");
            };
            assert_eq!(
                hits.iter()
                    .map(|(id, _)| id.0.as_u128())
                    .collect::<Vec<_>>(),
                [4, 1]
            );
            assert!(matches!(
                snapshot
                    .try_vector_search_where(
                        "law_vec",
                        &[1.0, 0.0],
                        10,
                        64,
                        &[("missing".into(), vec![Value::Bool(true)])],
                        Some(&admit),
                        exhaustive,
                    )
                    .await
                    .unwrap(),
                Some(super::super::VectorFilterSearch::Unsupported)
            ));
        }
        // Without members it is the filter-group search.
        let Some(super::super::VectorFilterSearch::Applied { hits, .. }) = snapshot
            .try_vector_search_where("law_vec", &[1.0, 0.0], 10, 64, &[], None, false)
            .await
            .unwrap()
        else {
            panic!("plain search applies");
        };
        assert_eq!(hits.len(), 4);
    }

    #[cfg(feature = "vector-index")]
    #[tokio::test]
    async fn equal_lsn_payload_conflict_falls_back_atomically() {
        let fixture = vector_fixture_with_conflict(true).await;
        let memtable = crate::memtable::Memtable::new();
        let view = memtable.snapshot_view();
        let snapshot = Snapshot::new(fixture.loaded, &view, fixture.store, fixture.paths);

        assert!(snapshot
            .try_vector_search("law_vec", &[1.0, 0.0], 10, 64)
            .await
            .unwrap()
            .is_none());
    }

    #[cfg(feature = "vector-index")]
    #[tokio::test]
    async fn missing_barrier_missing_segment_and_corruption_fall_back_atomically() {
        let missing = vector_fixture().await;
        let barrier_absolute = format!(
            "{}/{}",
            missing.paths.namespace_prefix().as_ref(),
            missing.barrier_path
        );
        missing
            .store
            .delete(&Path::from(barrier_absolute))
            .await
            .unwrap();
        let memtable = crate::memtable::Memtable::new();
        let view = memtable.snapshot_view();
        let snapshot = Snapshot::new(missing.loaded, &view, missing.store, missing.paths);
        assert!(snapshot
            .try_vector_search("law_vec", &[1.0, 0.0], 2, 64)
            .await
            .unwrap()
            .is_none());

        let missing_segment = vector_fixture().await;
        let segment_absolute = format!(
            "{}/{}",
            missing_segment.paths.namespace_prefix().as_ref(),
            missing_segment.first_segment_path
        );
        missing_segment
            .store
            .delete(&Path::from(segment_absolute))
            .await
            .unwrap();
        let memtable = crate::memtable::Memtable::new();
        let view = memtable.snapshot_view();
        let snapshot = Snapshot::new(
            missing_segment.loaded,
            &view,
            missing_segment.store,
            missing_segment.paths,
        );
        assert!(snapshot
            .try_vector_search("law_vec", &[1.0, 0.0], 2, 64)
            .await
            .unwrap()
            .is_none());

        let corrupt = vector_fixture().await;
        let segment_absolute = format!(
            "{}/{}",
            corrupt.paths.namespace_prefix().as_ref(),
            corrupt.first_segment_path
        );
        corrupt
            .store
            .put(
                &Path::from(segment_absolute),
                bytes::Bytes::from(vec![0u8; corrupt.first_segment_len]).into(),
            )
            .await
            .unwrap();
        let memtable = crate::memtable::Memtable::new();
        let view = memtable.snapshot_view();
        let snapshot = Snapshot::new(corrupt.loaded, &view, corrupt.store, corrupt.paths);
        assert!(snapshot
            .try_vector_search("law_vec", &[1.0, 0.0], 2, 64)
            .await
            .unwrap()
            .is_none());
    }

    /// Plan item 4 (25 TB readiness): the bounded over-fetch loop must widen
    /// when reconciliation supersedes an entire first batch. An update-heavy
    /// corpus routinely produces segments whose top-scoring candidates are
    /// all stale; returning a silent short page instead of refilling is the
    /// regression this pins.
    #[cfg(feature = "text-index")]
    #[tokio::test]
    async fn refill_loop_widens_past_a_fully_superseded_first_batch() {
        use crate::manifest::{LoadedManifest, Manifest, ManifestPointer, TextIndexDescriptor};
        use crate::search_lsm::{
            encode_search_barrier, search_barrier_descriptor, text_lsm_catalog_signature,
            SearchEventRange, SearchLsmStatus,
        };
        use crate::sst::text::v4::{
            build_delta_v4, TextV4BuildContext, TextV4BuildOptions, TextV4Mutation,
        };

        let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let paths = crate::paths::NamespacePaths::new(
            "tests",
            namidb_core::NamespaceId::new("search-lsm-text-refill").unwrap(),
        );
        let index =
            TextIndexDescriptor::new("law_text".into(), "Articulo".into(), vec!["texto".into()]);
        let writer_id = Uuid::from_u128(950);
        let mut manifest = Manifest::empty(crate::fence::Epoch::ZERO, writer_id);
        manifest.text_indexes.push(index.clone());
        let mut state = SearchLsmState {
            index_name: index.name.clone(),
            kind: SearchLsmKind::Text,
            catalog_signature: text_lsm_catalog_signature(&manifest, &index),
            generation_id: Uuid::from_u128(951),
            status: SearchLsmStatus::Building,
            ..SearchLsmState::default()
        };
        let id = |value| *Uuid::from_u128(value).as_bytes();

        // Twelve `alpha` docs. The four shortest score highest under BM25
        // length normalisation — exactly the over-fetch batch for k=1 — and
        // every one of them is deleted by the second segment.
        let mut first = Vec::new();
        let mut doomed = Vec::new();
        for ordinal in 0..12u128 {
            let text = if ordinal < 4 {
                "alpha".to_string()
            } else if ordinal == 4 {
                "alpha uno".to_string()
            } else {
                format!("alpha filler{ordinal} more words")
            };
            let payload = text_payload(&text, true);
            first.push(TextV4Mutation {
                node_id: id(ordinal + 1),
                lsn: ordinal as u64 + 1,
                before: None,
                after: Some(payload.clone()),
            });
            if ordinal < 4 {
                doomed.push((ordinal, payload));
            }
        }
        let second = doomed
            .into_iter()
            .map(|(ordinal, payload)| TextV4Mutation {
                node_id: id(ordinal + 1),
                lsn: 20 + ordinal as u64,
                before: Some(payload),
                after: None,
            })
            .collect::<Vec<_>>();

        let mut segments = Vec::new();
        let mut descriptors = Vec::new();
        for (ordinal, mutations) in [first, second].into_iter().enumerate() {
            let sst_id = fixture_object_id();
            let artifact = build_delta_v4(
                &state,
                TextV4BuildContext {
                    analyzer: crate::text::TextAnalyzer::default(),
                    sst_id,
                    event_ranges: vec![SearchEventRange::new(ordinal as u64, ordinal as u64 + 1)],
                    complete_filter_properties: vec!["vigente".into()],
                },
                mutations,
                TextV4BuildOptions {
                    postings_per_block: 2,
                    terms_per_dictionary_block: 2,
                    compression_level: 1,
                },
            )
            .unwrap()
            .unwrap();
            let relative = format!("sst/L0/{sst_id}.ft");
            put_relative(&store, &paths, &relative, artifact.body.clone()).await;
            descriptors.push(text_search_descriptor(
                &artifact.output.segment,
                relative,
                artifact.body.len() as u64,
                &index.name,
            ));
            segments.push(artifact.output.segment);
        }
        let barrier_id = fixture_object_id();
        state.status = SearchLsmStatus::Active;
        state.next_event_seq = segments.len() as u64;
        state.segments = segments;
        state.compat_barrier_sst_id = Some(barrier_id);
        let barrier = encode_search_barrier(&state).unwrap();
        let barrier_path = format!("sst/L0/{barrier_id}.slb");
        put_relative(&store, &paths, &barrier_path, barrier.clone()).await;
        descriptors.push(search_barrier_descriptor(
            &state,
            barrier_id,
            crate::manifest::SstLevel(0),
            barrier_path,
            barrier.len() as u64,
        ));
        manifest.ssts = descriptors;
        manifest.search_lsm.push(state);
        let pointer = ManifestPointer {
            version: manifest.version,
            epoch: manifest.epoch,
            manifest_path: "manifest/v0.json".into(),
        };
        let loaded = LoadedManifest::new(pointer, None, None, manifest);

        let memtable = crate::memtable::Memtable::new();
        let view = memtable.snapshot_view();
        let snapshot = Snapshot::new(loaded, &view, store, paths);
        let hits = snapshot
            .text_search(
                "law_text",
                "Articulo",
                &crate::text::parse_query("alpha"),
                Some(1),
            )
            .await
            .unwrap()
            .expect("the generation must serve, not fall back");
        assert_eq!(
            hits.len(),
            1,
            "a fully superseded first batch must refill, not return short"
        );
        assert_eq!(
            hits[0].0 .0,
            Uuid::from_u128(5),
            "the top surviving document must win after the refill"
        );
    }

    /// 3.6 c-v2: a member search equals the unfiltered ranking restricted
    /// to the members (same ids, order and scores), on a generation of three
    /// FT4 deltas (superseded, deleted and moved documents) and on an
    /// authoritative single base, for every member subset of six ids.
    #[cfg(feature = "text-index")]
    #[tokio::test]
    async fn member_search_equals_the_ranking_restricted_to_its_members() {
        for (name, fixture) in [
            ("deltas", text_fixture().await),
            ("base", authoritative_text_base_fixture().await),
        ] {
            let memtable = crate::memtable::Memtable::new();
            let view = memtable.snapshot_view();
            let snapshot = Snapshot::new(fixture.loaded, &view, fixture.store, fixture.paths);
            for text in ["alpha", "gamma", "alp*", "omega alpha", "beta"] {
                let query = crate::text::parse_query(text);
                let all = snapshot
                    .text_search("law_text", "Articulo", &query, Some(100))
                    .await
                    .unwrap()
                    .expect("the fixture serves");
                for subset in 0u32..64 {
                    let members: Vec<NodeId> = (1u128..=6)
                        .filter(|value| subset & (1 << (value - 1)) != 0)
                        .map(|value| NodeId(Uuid::from_u128(value)))
                        .collect();
                    let expected: Vec<(NodeId, f64)> = all
                        .iter()
                        .filter(|(id, _)| members.contains(id))
                        .copied()
                        .collect();
                    for k in [1usize, 2, 10] {
                        let got = snapshot
                            .text_search_members("law_text", "Articulo", &query, k, &members)
                            .await
                            .unwrap()
                            .expect("the fixture serves a member search");
                        let want = &expected[..expected.len().min(k)];
                        assert_eq!(
                            got.iter()
                                .map(|(id, score)| (*id, score.to_bits()))
                                .collect::<Vec<_>>(),
                            want.iter()
                                .map(|(id, score)| (*id, score.to_bits()))
                                .collect::<Vec<_>>(),
                            "{name} {text:?} members {subset:#08b} k {k}"
                        );
                    }
                }
            }
        }
    }

    /// PCSB-6: a member search charges its masks to the query's memory hook
    /// while it holds them (all released when it ends), and a generation
    /// whose members x segments exceeds the cap declines the route.
    #[cfg(feature = "text-index")]
    #[tokio::test]
    async fn member_masks_are_charged_and_capped() {
        use std::sync::atomic::{AtomicUsize, Ordering as AtomicOrdering};

        #[derive(Default)]
        struct Counting {
            held: AtomicUsize,
            peak: AtomicUsize,
        }
        impl crate::cancel::MemoryHook for Counting {
            fn retain(&self, bytes: usize) -> bool {
                let now = self.held.fetch_add(bytes, AtomicOrdering::SeqCst) + bytes;
                self.peak.fetch_max(now, AtomicOrdering::SeqCst);
                true
            }
            fn probe(&self) -> bool {
                true
            }
            fn release(&self, bytes: usize) {
                self.held.fetch_sub(bytes, AtomicOrdering::SeqCst);
            }
        }

        let fixture = text_fixture().await;
        let memtable = crate::memtable::Memtable::new();
        let view = memtable.snapshot_view();
        let snapshot = Snapshot::new(fixture.loaded, &view, fixture.store, fixture.paths);
        let query = crate::text::parse_query("alpha");
        let members: Vec<NodeId> = (1u128..=6)
            .map(|value| NodeId(Uuid::from_u128(value)))
            .collect();
        let hook = Arc::new(Counting::default());
        let dyn_hook: Arc<dyn crate::cancel::MemoryHook> = hook.clone();
        let served = crate::cancel::with_memory_hook(
            Some(dyn_hook),
            snapshot.text_search_members("law_text", "Articulo", &query, 10, &members),
        )
        .await
        .unwrap();
        assert!(served.is_some(), "the fixture serves a member search");
        assert!(
            hook.peak.load(AtomicOrdering::SeqCst) > 0,
            "the masks were charged"
        );
        assert_eq!(
            hook.held.load(AtomicOrdering::SeqCst),
            0,
            "and released at the end"
        );

        // Six members over at least one segment: more probes than one.
        crate::search_tiers::set_text_member_mask_max_probes_for_tests(Some(1));
        let declined = snapshot
            .text_search_members("law_text", "Articulo", &query, 10, &members)
            .await;
        crate::search_tiers::set_text_member_mask_max_probes_for_tests(Some(0));
        let uncapped = snapshot
            .text_search_members("law_text", "Articulo", &query, 10, &members)
            .await;
        crate::search_tiers::set_text_member_mask_max_probes_for_tests(None);
        assert_eq!(
            declined.unwrap(),
            None,
            "over the cap: the caller keeps widening"
        );
        assert_eq!(uncapped.unwrap(), served);
    }

    #[cfg(feature = "text-index")]
    #[tokio::test]
    async fn three_ft4_segments_use_global_stats_winners_prefix_and_native_filter() {
        let fixture = text_fixture().await;
        let memtable = crate::memtable::Memtable::new();
        let view = memtable.snapshot_view();
        let snapshot = Snapshot::new(fixture.loaded, &view, fixture.store, fixture.paths);
        let query = crate::text::parse_query("alpha");
        let hits = snapshot
            .text_search("law_text", "Articulo", &query, Some(10))
            .await
            .unwrap()
            .expect("valid active FT4 generation");
        assert_eq!(
            hits.iter().map(|(id, _)| id.0).collect::<Vec<_>>(),
            [4u128, 5]
                .into_iter()
                .map(Uuid::from_u128)
                .collect::<Vec<_>>(),
            "stale alpha versions and the deleted document must be suppressed"
        );
        let expected = crate::text::bm25_term_score(crate::text::bm25_idf(4, 2), 1, 2, 1.5);
        assert!(
            hits.iter()
                .all(|(_, score)| score.to_bits() == expected.to_bits()),
            "all FT4 segments must score with reconciled global statistics"
        );

        let prefix = snapshot
            .text_search(
                "law_text",
                "Articulo",
                &crate::text::parse_query("alp*"),
                Some(10),
            )
            .await
            .unwrap()
            .unwrap();
        assert_eq!(prefix, hits);

        assert!(
            snapshot
                .text_search(
                    "law_text",
                    "Articulo",
                    &crate::text::parse_query("aard*"),
                    Some(10),
                )
                .await
                .unwrap()
                .is_none(),
            "a stale-only lexicographic prefix term must select the exact fallback"
        );

        let filtered = snapshot
            .text_search_filter_groups(
                "law_text",
                "Articulo",
                &query,
                Some(10),
                &[("vigente".into(), vec![Value::Bool(true)])],
            )
            .await
            .unwrap()
            .expect("complete FT4 filter");
        assert_eq!(filtered.len(), 1);
        assert_eq!(filtered[0].0, NodeId(Uuid::from_u128(4)));
        assert_eq!(filtered[0].1.to_bits(), expected.to_bits());
    }

    #[cfg(feature = "text-index")]
    #[tokio::test]
    async fn authoritative_single_ft4_base_uses_exact_fast_path_only_when_clean() {
        let fixture = authoritative_text_base_fixture().await;
        let memtable = crate::memtable::Memtable::new();
        let view = memtable.snapshot_view();
        let snapshot = Snapshot::new(fixture.loaded, &view, fixture.store, fixture.paths);
        let mut generation = match open_text_generation(&snapshot, "law_text").await.unwrap() {
            ActiveSearch::Ready(generation) => generation,
            other => panic!("expected active authoritative base, found {other:?}"),
        };
        assert!(generation.authoritative_single_base(&[]).is_some());
        assert!(
            generation
                .authoritative_single_base(&[*Uuid::from_u128(500).as_bytes()])
                .is_none(),
            "any dirty NodeId disables the fast path even when absent from the base"
        );
        generation.state.next_event_seq += 1;
        assert!(
            generation.authoritative_single_base(&[]).is_none(),
            "frontier drift must disable the fast path"
        );
        drop(generation);

        let hits = snapshot
            .text_search(
                "law_text",
                "Articulo",
                &crate::text::parse_query("rare common"),
                Some(1),
            )
            .await
            .unwrap()
            .expect("authoritative base query must remain on the native path");
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].0, NodeId(Uuid::from_u128(1)));

        let filtered = snapshot
            .text_search_filter_groups(
                "law_text",
                "Articulo",
                &crate::text::parse_query("common"),
                Some(3),
                &[("vigente".into(), vec![Value::Bool(true)])],
            )
            .await
            .unwrap()
            .expect("authoritative base filter must remain native");
        assert_eq!(filtered.len(), 3);
        assert!(filtered.iter().all(|(node, _)| node.0.as_u128() % 2 == 1));

        let all = snapshot
            .text_search(
                "law_text",
                "Articulo",
                &crate::text::parse_query("common"),
                None,
            )
            .await
            .unwrap()
            .expect("unbounded authoritative-base query must remain native");
        assert_eq!(all.len(), 32, "k=None must use the cap+1 exact path");
    }

    #[cfg(feature = "vector-index")]
    #[test]
    fn bounded_vector_heap_dedupes_and_respects_metric_orientation() {
        let candidate = |id, score| VectorCandidate {
            node_id: *Uuid::from_u128(id).as_bytes(),
            score,
            version: VectorCandidateVersion::V5Base,
        };
        let mut cosine = BoundedVectorResults::new(2, true);
        cosine.push(candidate(3, 0.5));
        cosine.push(candidate(1, 0.9));
        cosine.push(candidate(2, 0.7));
        cosine.push(candidate(1, 0.9));
        let cosine = cosine.finish();
        assert_eq!(
            cosine,
            vec![
                (NodeId(Uuid::from_u128(1)), 0.9),
                (NodeId(Uuid::from_u128(2)), 0.7)
            ]
        );

        let mut euclidean = BoundedVectorResults::new(2, false);
        euclidean.push(candidate(3, 3.0));
        euclidean.push(candidate(1, 1.0));
        euclidean.push(candidate(2, 2.0));
        assert_eq!(
            euclidean.finish(),
            vec![
                (NodeId(Uuid::from_u128(1)), 1.0),
                (NodeId(Uuid::from_u128(2)), 2.0)
            ]
        );
    }
}

/// Full-text generation open: segment fan-out overlapped with the barrier,
/// and the cross-statement FT4 reader cache, each against the 3.5.4 serial
/// open.
#[cfg(all(test, feature = "text-index"))]
mod text_open_tests {
    use super::*;

    use std::fmt;
    use std::sync::atomic::{AtomicUsize, Ordering as AtomicOrdering};
    use std::time::Duration;

    use futures::stream::BoxStream;
    use object_store::memory::InMemory;
    use object_store::{
        CopyOptions, GetOptions, GetResult, ListResult, MultipartUpload, ObjectMeta, ObjectStore,
        ObjectStoreExt, PutMultipartOptions, PutOptions, PutPayload, PutResult,
    };

    use crate::manifest::{LoadedManifest, Manifest, ManifestPointer, TextIndexDescriptor};
    use crate::search_lsm::{
        encode_search_barrier, search_barrier_descriptor, text_lsm_catalog_signature,
        SearchEventRange, SearchLsmStatus,
    };
    use crate::sst::text::v4::{
        build_delta_v4, TextV4BuildContext, TextV4BuildOptions, TextV4Mutation, TextV4Payload,
    };

    const INDEX: &str = "doc_text";
    const FANOUT: TextOpenMode = TextOpenMode {
        fanout: true,
        reader_cache: false,
    };
    const CACHED: TextOpenMode = TextOpenMode {
        fanout: true,
        reader_cache: true,
    };

    /// An in-memory store whose every GET and HEAD takes `latency`, and
    /// that records how many requests are in flight at most.
    #[derive(Debug)]
    struct SlowStore {
        inner: InMemory,
        latency: Duration,
        gets: AtomicUsize,
        in_flight: AtomicUsize,
        max_in_flight: AtomicUsize,
    }

    impl SlowStore {
        fn new(latency: Duration) -> Arc<Self> {
            Arc::new(Self {
                inner: InMemory::new(),
                latency,
                gets: AtomicUsize::new(0),
                in_flight: AtomicUsize::new(0),
                max_in_flight: AtomicUsize::new(0),
            })
        }

        fn reset(&self) {
            self.gets.store(0, AtomicOrdering::SeqCst);
            self.max_in_flight.store(0, AtomicOrdering::SeqCst);
        }
    }

    impl fmt::Display for SlowStore {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            write!(f, "SlowStore")
        }
    }

    #[async_trait::async_trait]
    impl ObjectStore for SlowStore {
        async fn put_opts(
            &self,
            location: &Path,
            payload: PutPayload,
            opts: PutOptions,
        ) -> object_store::Result<PutResult> {
            self.inner.put_opts(location, payload, opts).await
        }

        async fn put_multipart_opts(
            &self,
            location: &Path,
            opts: PutMultipartOptions,
        ) -> object_store::Result<Box<dyn MultipartUpload>> {
            self.inner.put_multipart_opts(location, opts).await
        }

        async fn get_opts(
            &self,
            location: &Path,
            options: GetOptions,
        ) -> object_store::Result<GetResult> {
            self.gets.fetch_add(1, AtomicOrdering::SeqCst);
            let now = self.in_flight.fetch_add(1, AtomicOrdering::SeqCst) + 1;
            self.max_in_flight.fetch_max(now, AtomicOrdering::SeqCst);
            tokio::time::sleep(self.latency).await;
            let result = self.inner.get_opts(location, options).await;
            self.in_flight.fetch_sub(1, AtomicOrdering::SeqCst);
            result
        }

        fn delete_stream(
            &self,
            locations: BoxStream<'static, object_store::Result<Path>>,
        ) -> BoxStream<'static, object_store::Result<Path>> {
            self.inner.delete_stream(locations)
        }

        fn list(
            &self,
            prefix: Option<&Path>,
        ) -> BoxStream<'static, object_store::Result<ObjectMeta>> {
            self.inner.list(prefix)
        }

        async fn list_with_delimiter(
            &self,
            prefix: Option<&Path>,
        ) -> object_store::Result<ListResult> {
            self.inner.list_with_delimiter(prefix).await
        }

        async fn copy_opts(
            &self,
            from: &Path,
            to: &Path,
            options: CopyOptions,
        ) -> object_store::Result<()> {
            self.inner.copy_opts(from, to, options).await
        }
    }

    struct Fixture {
        loaded: LoadedManifest,
        store: Arc<dyn ObjectStore>,
        paths: crate::paths::NamespacePaths,
        barrier_path: String,
        segment_paths: Vec<String>,
    }

    fn payload(text: &str, flag: bool) -> TextV4Payload {
        TextV4Payload {
            text: text.into(),
            filters: BTreeMap::from([("flag".into(), SearchFilterValue::Bool(flag))]),
        }
    }

    fn descriptor(segment: &SearchSegmentRef, path: String, size_bytes: u64) -> SstDescriptor {
        SstDescriptor {
            id: segment.sst_id,
            kind: crate::manifest::SstKind::TextIndex,
            scope: INDEX.into(),
            level: crate::manifest::SstLevel(0),
            path,
            size_bytes,
            row_count: segment.live_payload_count,
            created_at: chrono::Utc::now(),
            min_key: [0; 16],
            max_key: [0xFF; 16],
            min_lsn: segment.min_lsn,
            max_lsn: segment.max_lsn,
            schema_version_min: 0,
            schema_version_max: 0,
            property_stats: Vec::new(),
            kind_specific: crate::manifest::KindSpecificStats::TextIndex {
                doc_count: segment.live_payload_count,
                term_count: 0,
                total_len: 0,
            },
            bloom: None,
            unique_property_indices: Vec::new(),
            equality_property_indices: Vec::new(),
            composite_equality_indices: Vec::new(),
            label_index: None,
            node_locator: None,
            per_label_property_stats: Vec::new(),
            property_keys: None,
        }
    }

    /// A generation of `segments` FT4 deltas: each inserts three documents
    /// and rewrites the first document of the segment before it, so later
    /// segments supersede earlier rows.
    async fn build_fixture(
        store: Arc<dyn ObjectStore>,
        namespace: &str,
        segments: usize,
    ) -> Fixture {
        let paths = crate::paths::NamespacePaths::new(
            "tests",
            namidb_core::NamespaceId::new(namespace).unwrap(),
        );
        let index = TextIndexDescriptor::new(INDEX.into(), "Doc".into(), vec!["body".into()]);
        let mut manifest = Manifest::empty(crate::fence::Epoch::ZERO, Uuid::from_u128(7_000));
        manifest.text_indexes.push(index.clone());
        let mut state = SearchLsmState {
            index_name: index.name.clone(),
            kind: SearchLsmKind::Text,
            catalog_signature: text_lsm_catalog_signature(&manifest, &index),
            generation_id: Uuid::from_u128(7_001),
            status: SearchLsmStatus::Building,
            ..SearchLsmState::default()
        };
        let id = |value: u64| *Uuid::from_u128(u128::from(value)).as_bytes();
        let mut current: BTreeMap<u64, TextV4Payload> = BTreeMap::new();
        let mut lsn = 0u64;
        let mut refs = Vec::new();
        let mut descriptors = Vec::new();
        let mut segment_paths = Vec::new();
        for ordinal in 0..segments as u64 {
            let mut mutations = Vec::new();
            for slot in 0..3u64 {
                let doc = ordinal * 3 + slot + 1;
                lsn += 1;
                let after = payload(
                    &format!("alpha item{doc} group{} common{}", ordinal % 2, slot),
                    doc % 2 == 0,
                );
                current.insert(doc, after.clone());
                mutations.push(TextV4Mutation {
                    node_id: id(doc),
                    lsn,
                    before: None,
                    after: Some(after),
                });
            }
            if ordinal > 0 {
                let doc = (ordinal - 1) * 3 + 1;
                lsn += 1;
                let after = payload(&format!("omega rewritten{ordinal} common0"), true);
                let before = current.insert(doc, after.clone());
                mutations.push(TextV4Mutation {
                    node_id: id(doc),
                    lsn,
                    before,
                    after: Some(after),
                });
            }
            let sst_id = Uuid::from_u128(7_100 + u128::from(ordinal));
            let artifact = build_delta_v4(
                &state,
                TextV4BuildContext {
                    analyzer: crate::text::TextAnalyzer::default(),
                    sst_id,
                    event_ranges: vec![SearchEventRange::new(ordinal, ordinal + 1)],
                    complete_filter_properties: vec!["flag".into()],
                },
                mutations,
                TextV4BuildOptions {
                    postings_per_block: 2,
                    terms_per_dictionary_block: 2,
                    compression_level: 1,
                },
            )
            .unwrap()
            .unwrap();
            let relative = format!("sst/L0/{sst_id}.ft");
            let absolute = format!("{}/{}", paths.namespace_prefix().as_ref(), relative);
            store
                .put(&Path::from(absolute), artifact.body.clone().into())
                .await
                .unwrap();
            descriptors.push(descriptor(
                &artifact.output.segment,
                relative.clone(),
                artifact.body.len() as u64,
            ));
            segment_paths.push(relative);
            refs.push(artifact.output.segment);
        }
        let barrier_id = Uuid::from_u128(7_999);
        state.status = SearchLsmStatus::Active;
        state.next_event_seq = refs.len() as u64;
        state.segments = refs;
        state.compat_barrier_sst_id = Some(barrier_id);
        let barrier = encode_search_barrier(&state).unwrap();
        let barrier_path = format!("sst/L0/{barrier_id}.slb");
        let absolute = format!("{}/{}", paths.namespace_prefix().as_ref(), barrier_path);
        store
            .put(&Path::from(absolute), barrier.clone().into())
            .await
            .unwrap();
        descriptors.push(search_barrier_descriptor(
            &state,
            barrier_id,
            crate::manifest::SstLevel(0),
            barrier_path.clone(),
            barrier.len() as u64,
        ));
        manifest.ssts = descriptors;
        manifest.search_lsm.push(state);
        let pointer = ManifestPointer {
            version: manifest.version,
            epoch: manifest.epoch,
            manifest_path: "manifest/v0.json".into(),
        };
        Fixture {
            loaded: LoadedManifest::new(pointer, None, None, manifest),
            store,
            paths,
            barrier_path,
            segment_paths,
        }
    }

    fn forget_heads(fixture: &Fixture) {
        crate::range_cache::forget_create_only_heads_with_prefix(
            fixture.paths.namespace_prefix().as_ref(),
        );
    }

    const QUERIES: [&str; 6] = [
        "alpha",
        "omega common0",
        "item4 item7 alpha",
        "group1",
        "common2 group0",
        "absent",
    ];

    /// Every query's hits on `snapshot` with `mode` pinned for the task.
    async fn answers(
        snapshot: &Snapshot<'_>,
        mode: TextOpenMode,
        capacity: Option<usize>,
    ) -> Vec<Option<Vec<(NodeId, f64)>>> {
        let mut out = Vec::new();
        for text in QUERIES {
            let query = crate::text::parse_query(text);
            for k in [Some(1), Some(4), None] {
                let hits = TEST_TEXT_OPEN
                    .scope(
                        (mode, capacity),
                        snapshot.text_search(INDEX, "Doc", &query, k),
                    )
                    .await
                    .unwrap();
                out.push(hits);
            }
        }
        out
    }

    async fn open_mode(
        snapshot: &Snapshot<'_>,
        mode: TextOpenMode,
    ) -> ActiveSearch<OpenedTextGeneration> {
        open_text_generation_mode(snapshot, INDEX, false, mode)
            .await
            .unwrap()
    }

    #[tokio::test]
    async fn fanout_open_overlaps_segments_and_matches_the_serial_open() {
        const SEGMENTS: usize = 6;
        let latency = Duration::from_millis(40);
        // Separate stores: nothing either open reads is cached for the
        // other.
        let mut elapsed = Vec::new();
        let mut results = Vec::new();
        for (round, mode) in [TextOpenMode::LEGACY, FANOUT].into_iter().enumerate() {
            let store = SlowStore::new(latency);
            let fixture =
                build_fixture(store.clone(), &format!("p-fanout-{round}"), SEGMENTS).await;
            forget_heads(&fixture);
            let memtable = crate::memtable::Memtable::new();
            let view = memtable.snapshot_view();
            let snapshot = Snapshot::new(fixture.loaded, &view, fixture.store, fixture.paths);
            store.reset();
            let started = std::time::Instant::now();
            let ActiveSearch::Ready(generation) = open_mode(&snapshot, mode).await else {
                panic!("generation must open in {mode:?}");
            };
            elapsed.push(started.elapsed());
            assert_eq!(generation.segments.len(), SEGMENTS);
            let max_in_flight = store.max_in_flight.load(AtomicOrdering::SeqCst);
            if mode.fanout {
                assert!(max_in_flight > SEGMENTS, "{max_in_flight} in flight");
            } else {
                assert_eq!(max_in_flight, 1, "the 3.5.4 open is serial");
            }
            results.push(answers(&snapshot, mode, None).await);
        }
        assert_eq!(results[0], results[1], "fan-out changes no answer");
        assert!(results[0]
            .iter()
            .any(|hits| hits.as_ref().is_some_and(|h| !h.is_empty())));
        // Serial: barrier, then about three dependent reads per segment.
        // Fan-out: the same few rounds once for the whole generation.
        let rounds = |duration: Duration| duration.as_secs_f64() / latency.as_secs_f64();
        let (serial, fanout) = (rounds(elapsed[0]), rounds(elapsed[1]));
        eprintln!("text generation open rounds: serial {serial:.1}, fan-out {fanout:.1}");
        assert!(serial >= 2.0 * SEGMENTS as f64, "serial {serial:.1} rounds");
        assert!(fanout <= 6.0, "fan-out {fanout:.1} rounds");
    }

    #[tokio::test]
    async fn barrier_failure_discards_opened_segments() {
        for mode in [TextOpenMode::LEGACY, FANOUT, CACHED] {
            // Missing barrier.
            let fixture = build_fixture(Arc::new(InMemory::new()), "p-barrier-missing", 3).await;
            let absolute = format!(
                "{}/{}",
                fixture.paths.namespace_prefix().as_ref(),
                fixture.barrier_path
            );
            fixture.store.delete(&Path::from(absolute)).await.unwrap();
            forget_heads(&fixture);
            let memtable = crate::memtable::Memtable::new();
            let view = memtable.snapshot_view();
            let snapshot = Snapshot::new(fixture.loaded, &view, fixture.store, fixture.paths)
                .with_cache(crate::cache::SstCache::new(1 << 24));
            assert!(
                matches!(open_mode(&snapshot, mode).await, ActiveSearch::Unavailable),
                "{mode:?}"
            );

            // Corrupt barrier and a corrupt segment: still a fallback, never
            // the segment's error.
            let fixture = build_fixture(Arc::new(InMemory::new()), "p-barrier-corrupt", 3).await;
            for relative in [&fixture.barrier_path, &fixture.segment_paths[1]] {
                let absolute =
                    format!("{}/{}", fixture.paths.namespace_prefix().as_ref(), relative);
                let path = Path::from(absolute);
                let len = fixture.store.head(&path).await.unwrap().size as usize;
                fixture
                    .store
                    .put(&path, bytes::Bytes::from(vec![0u8; len]).into())
                    .await
                    .unwrap();
            }
            forget_heads(&fixture);
            let memtable = crate::memtable::Memtable::new();
            let view = memtable.snapshot_view();
            let snapshot = Snapshot::new(fixture.loaded, &view, fixture.store, fixture.paths);
            assert!(
                matches!(open_mode(&snapshot, mode).await, ActiveSearch::Unavailable),
                "{mode:?}"
            );

            // A missing segment behind a valid barrier.
            let fixture = build_fixture(Arc::new(InMemory::new()), "p-segment-missing", 4).await;
            let absolute = format!(
                "{}/{}",
                fixture.paths.namespace_prefix().as_ref(),
                fixture.segment_paths[2]
            );
            fixture.store.delete(&Path::from(absolute)).await.unwrap();
            forget_heads(&fixture);
            let memtable = crate::memtable::Memtable::new();
            let view = memtable.snapshot_view();
            let snapshot = Snapshot::new(fixture.loaded, &view, fixture.store, fixture.paths);
            assert!(
                matches!(open_mode(&snapshot, mode).await, ActiveSearch::Unavailable),
                "{mode:?}"
            );
        }
    }

    #[tokio::test]
    async fn workspace_overflow_is_still_unavailable() {
        let fixture = build_fixture(Arc::new(InMemory::new()), "p-workspace", 5).await;
        let memtable = crate::memtable::Memtable::new();
        let view = memtable.snapshot_view();
        let snapshot = Snapshot::new(fixture.loaded, &view, fixture.store, fixture.paths);
        for mode in [TextOpenMode::LEGACY, FANOUT, CACHED] {
            let opened = TEST_TEXT_OPEN
                .scope((mode, Some(1)), open_mode(&snapshot, mode))
                .await;
            assert!(matches!(opened, ActiveSearch::Unavailable), "{mode:?}");
            // With room it opens.
            let opened = TEST_TEXT_OPEN
                .scope((mode, Some(usize::MAX)), open_mode(&snapshot, mode))
                .await;
            assert!(matches!(opened, ActiveSearch::Ready(_)), "{mode:?}");
        }
        // Answers under a workspace too small for the generation are the
        // exact fallback in every mode, and the same.
        let legacy = answers(&snapshot, TextOpenMode::LEGACY, Some(1)).await;
        let fanout = answers(&snapshot, FANOUT, Some(1)).await;
        assert_eq!(legacy, fanout);
    }

    #[tokio::test]
    async fn reader_cache_hits_on_the_next_statement_and_rebinds_exactly() {
        let fixture = build_fixture(Arc::new(InMemory::new()), "p-reader-cache", 4).await;
        let cache = crate::cache::SstCache::new(1 << 24);
        let memtable = crate::memtable::Memtable::new();
        let view = memtable.snapshot_view();
        let manifest = fixture.loaded.clone();
        let snapshot = Snapshot::new(
            fixture.loaded,
            &view,
            fixture.store.clone(),
            fixture.paths.clone(),
        )
        .with_cache(cache.clone());
        let readers = |generation: &OpenedTextGeneration| {
            generation
                .segments
                .iter()
                .map(|segment| match &segment.reader {
                    OpenedTextReader::V4(reader) => reader.clone(),
                    OpenedTextReader::V3Base(_) => panic!("FT4 fixture"),
                })
                .collect::<Vec<_>>()
        };
        let ActiveSearch::Ready(first) = open_mode(&snapshot, CACHED).await else {
            panic!("first open");
        };
        let before = crate::warm::stats();
        let ActiveSearch::Ready(second) = open_mode(&snapshot, CACHED).await else {
            panic!("second open");
        };
        let after = crate::warm::stats();
        for (a, b) in readers(&first).iter().zip(readers(&second)) {
            assert!(Arc::ptr_eq(a, &b), "the second statement reuses the reader");
        }
        assert!(after.text_reader_hits >= before.text_reader_hits + 4);
        // Without the cache every open makes new readers.
        let ActiveSearch::Ready(uncached) = open_mode(&snapshot, FANOUT).await else {
            panic!("uncached open");
        };
        for (a, b) in readers(&first).iter().zip(readers(&uncached)) {
            assert!(!Arc::ptr_eq(a, &b));
        }
        // Same answers with and without the cache, and against 3.5.4.
        let cached = answers(&snapshot, CACHED, None).await;
        assert_eq!(cached, answers(&snapshot, CACHED, None).await);
        assert_eq!(cached, answers(&snapshot, TextOpenMode::LEGACY, None).await);

        // The same objects under another generation's lineage: a reader
        // cached for the old one must not serve it. A fresh open rejects the
        // footer binding, and the cached path must answer the same.
        let mut rebound = manifest
            .manifest
            .search_lsm
            .iter()
            .find(|state| state.index_name == INDEX)
            .unwrap()
            .clone();
        rebound.generation_id = Uuid::from_u128(7_002);
        let before = crate::warm::stats();
        for (position, segment) in rebound.segments.iter().enumerate() {
            let cached = open_text_segment(&snapshot, &rebound, position, segment, CACHED)
                .await
                .unwrap();
            let legacy =
                open_text_segment(&snapshot, &rebound, position, segment, TextOpenMode::LEGACY)
                    .await
                    .unwrap();
            assert!(legacy.is_none(), "a fresh open rejects the other lineage");
            assert!(cached.is_none(), "so does the cached path");
        }
        let after = crate::warm::stats();
        assert!(
            after.text_reader_rebind_misses >= before.text_reader_rebind_misses + 4,
            "{before:?} {after:?}"
        );
        // A changed segment reference (same object, same generation) is a
        // rebind miss too.
        let mut changed = manifest
            .manifest
            .search_lsm
            .iter()
            .find(|state| state.index_name == INDEX)
            .unwrap()
            .clone();
        changed.segments[1].equal_lsn_conflict_count += 1;
        let segment = changed.segments[1].clone();
        assert!(open_text_segment(&snapshot, &changed, 1, &segment, CACHED)
            .await
            .unwrap()
            .is_none());
        // The original binding still hits afterwards.
        let ActiveSearch::Ready(again) = open_mode(&snapshot, CACHED).await else {
            panic!("reopen");
        };
        assert_eq!(again.segments.len(), 4);
    }

    #[tokio::test]
    async fn bulk_warm_up_waits_for_statements_and_stays_cancellable() {
        let _serial = crate::warm::TEST_SERIAL.lock().await;
        let fixture = build_fixture(Arc::new(InMemory::new()), "p-warm-gate", 3).await;
        let memtable = crate::memtable::Memtable::new();
        let view = memtable.snapshot_view();
        let snapshot = Snapshot::new(fixture.loaded, &view, fixture.store, fixture.paths);
        // The text tier is only warmed into a range cache.
        let _ = open_mode(&snapshot, FANOUT).await;
        if crate::range_cache::shared_range_cache_snapshot().is_none() {
            eprintln!("no shared range cache in this environment; nothing to gate");
            return;
        }
        crate::warm::set_yield_enabled_for_tests(Some(true));
        // The open-time warm-up yields only with `NAMIDB_WARM_OPEN_YIELD=1`
        // (3.6 r3).
        crate::warm::set_open_warm_yields_for_tests(Some(true));
        let defer = Duration::from_millis(150);
        crate::warm::set_max_defer_for_tests(Some(defer));
        let held = crate::warm::TestStatement::enter();
        let summary = snapshot.prefetch_read_metadata().await.unwrap();
        assert_eq!(summary.text_indexes, 1);
        assert!(summary.text_meta_bytes > 0, "{summary:?}");
        assert!(summary.deferred_spans >= 1, "{summary:?}");
        assert!(summary.deferred >= defer, "{summary:?}");
        assert!(summary.total_elapsed >= defer);
        drop(held);

        // Without a statement nothing waits.
        let summary = snapshot.prefetch_read_metadata().await.unwrap();
        assert!(summary.deferred < defer, "{summary:?}");

        // A long wait is still dropped with the warm-up.
        crate::warm::set_max_defer_for_tests(Some(Duration::from_secs(30)));
        let _held = crate::warm::TestStatement::enter();
        let started = std::time::Instant::now();
        let outcome = tokio::time::timeout(
            Duration::from_millis(200),
            snapshot.prefetch_read_metadata(),
        )
        .await;
        assert!(outcome.is_err(), "the warm-up waits for the statement");
        assert!(started.elapsed() < Duration::from_secs(5));
        crate::warm::set_yield_enabled_for_tests(None);
        crate::warm::set_open_warm_yields_for_tests(None);
        crate::warm::set_max_defer_for_tests(None);
    }

    /// 3.6 r3 (ab2-01): by default the bulk warm-up does not wait for
    /// running statements (3.5.5): a statement held for the whole warm-up
    /// defers no span, and the tiers are loaded at once.
    #[tokio::test]
    async fn bulk_warm_up_does_not_wait_for_statements_by_default() {
        let _serial = crate::warm::TEST_SERIAL.lock().await;
        let fixture = build_fixture(Arc::new(InMemory::new()), "p-warm-default", 3).await;
        let memtable = crate::memtable::Memtable::new();
        let view = memtable.snapshot_view();
        let snapshot = Snapshot::new(fixture.loaded, &view, fixture.store, fixture.paths);
        let _ = open_mode(&snapshot, FANOUT).await;
        if crate::range_cache::shared_range_cache_snapshot().is_none() {
            eprintln!("no shared range cache in this environment; nothing to gate");
            return;
        }
        // Statements are yielded to (the published-state warm-up's
        // default), but the open-time warm-up does not by default.
        crate::warm::set_yield_enabled_for_tests(Some(true));
        crate::warm::set_open_warm_yields_for_tests(None);
        // A deferral would wait this long per span.
        crate::warm::set_max_defer_for_tests(Some(Duration::from_secs(30)));
        let _held = crate::warm::TestStatement::enter();
        let before = crate::warm::stats();
        let summary =
            tokio::time::timeout(Duration::from_secs(10), snapshot.prefetch_read_metadata())
                .await
                .expect("the default warm-up runs through a held statement")
                .unwrap();
        let after = crate::warm::stats();
        assert_eq!(summary.text_indexes, 1);
        assert!(summary.text_meta_bytes > 0, "{summary:?}");
        assert_eq!(summary.deferred_spans, 0, "{summary:?}");
        assert_eq!(after.spans_deferred, before.spans_deferred);
        assert_eq!(after.spans_immediate, before.spans_immediate);
        crate::warm::set_yield_enabled_for_tests(None);
        crate::warm::set_max_defer_for_tests(None);
    }

    // 3.6 fcold: the segments of a generation are scored concurrently,
    // with the serial loop's answers.
    #[tokio::test]
    async fn concurrent_segment_scoring_matches_serial_and_overlaps_reads() {
        let _serial = crate::cold_path::TEST_SERIAL.lock().await;
        const SEGMENTS: usize = 8;
        let latency = Duration::from_millis(30);
        let mut costs = Vec::new();
        let mut results = Vec::new();
        let before = crate::cold_path::stats();
        for (round, concurrent) in [false, true].into_iter().enumerate() {
            crate::cold_path::set_text_segment_search_concurrent_for_tests(Some(concurrent));
            let store = SlowStore::new(latency);
            let fixture =
                build_fixture(store.clone(), &format!("fcold-score-{round}"), SEGMENTS).await;
            forget_heads(&fixture);
            let memtable = crate::memtable::Memtable::new();
            let view = memtable.snapshot_view();
            let snapshot = Snapshot::new(fixture.loaded, &view, fixture.store, fixture.paths);
            let ActiveSearch::Ready(generation) = open_mode(&snapshot, FANOUT).await else {
                panic!("generation must open");
            };
            // Statistics first (shared by both modes), then only scoring is
            // measured: a top-10 over every segment.
            let query = crate::text::parse_query("alpha common0");
            let (expanded, _) = index_expanded_text_query(&generation, &query)
                .await
                .unwrap()
                .unwrap();
            let global = global_text_stats(&generation, &expanded)
                .await
                .unwrap()
                .unwrap();
            store.reset();
            let started = std::time::Instant::now();
            let hits =
                search_text_generation(&generation, INDEX, &expanded, &global, Some(10), &[])
                    .await
                    .unwrap();
            let elapsed = started.elapsed();
            let ActiveSearch::Ready(hits) = hits else {
                panic!("the generation serves the search");
            };
            assert!(!hits.is_empty());
            costs.push((
                elapsed.as_secs_f64() / latency.as_secs_f64(),
                store.gets.load(AtomicOrdering::SeqCst),
                store.max_in_flight.load(AtomicOrdering::SeqCst),
            ));
            // Every query and k through the public path, both modes.
            let mut all = vec![Some(hits)];
            all.extend(answers(&snapshot, FANOUT, None).await);
            for text in QUERIES {
                let query = crate::text::parse_query(text);
                for k in [Some(2), Some(10), Some(1_000)] {
                    all.push(
                        TEST_TEXT_OPEN
                            .scope(
                                (FANOUT, None),
                                snapshot.text_search(INDEX, "Doc", &query, k),
                            )
                            .await
                            .unwrap(),
                    );
                }
            }
            results.push(all);
        }
        crate::cold_path::set_text_segment_search_concurrent_for_tests(None);
        let after = crate::cold_path::stats();
        assert_eq!(
            results[0], results[1],
            "concurrent scoring changes no answer"
        );
        let ((serial_rounds, serial_gets, serial_peak), (rounds, gets, peak)) =
            (costs[0], costs[1]);
        eprintln!(
            "text scoring: serial {serial_rounds:.1} rounds {serial_gets} GETs peak {serial_peak}; \
             concurrent {rounds:.1} rounds {gets} GETs peak {peak}"
        );
        assert!(gets <= serial_gets, "no extra requests");
        assert!(peak > serial_peak, "segments overlap");
        assert!(
            rounds * 2.0 <= serial_rounds,
            "serial {serial_rounds:.1} rounds, concurrent {rounds:.1}"
        );
        assert!(after.text_search_concurrent > before.text_search_concurrent);
        assert!(after.text_search_serial > before.text_search_serial);
    }

    // 3.6 fcold: a published-state pass warms only the segments the
    // previous snapshot did not have, and leaves their readers cached.
    #[tokio::test]
    async fn published_warm_opens_only_new_segments() {
        let fixture = build_fixture(Arc::new(InMemory::new()), "fcold-published", 4).await;
        let cache = crate::cache::SstCache::new(1 << 24);
        let memtable = crate::memtable::Memtable::new();
        let view = memtable.snapshot_view();
        let newest = fixture
            .loaded
            .manifest
            .search_lsm
            .iter()
            .find(|state| state.index_name == INDEX)
            .unwrap()
            .segments
            .last()
            .unwrap()
            .sst_id;
        let all = crate::read::warm_published::manifest_sst_ids(&fixture.loaded.manifest);
        let mut known = all.clone();
        known.remove(&newest);
        let snapshot = Snapshot::new(
            fixture.loaded,
            &view,
            fixture.store.clone(),
            fixture.paths.clone(),
        )
        .with_cache(cache.clone());
        // Nothing new: nothing read.
        let nothing = snapshot.prefetch_published_metadata(&all).await.unwrap();
        assert!(nothing.is_empty(), "{nothing:?}");
        let summary = snapshot.prefetch_published_metadata(&known).await.unwrap();
        assert_eq!(summary.text_segments, 1, "{summary:?}");
        assert_eq!((summary.node_ssts, summary.edge_ssts), (0, 0));
        if crate::range_cache::shared_range_cache_snapshot().is_some() {
            assert!(summary.bulk_bytes > 0, "{summary:?}");
        }
        // The next statement finds every reader cached, the new one included.
        let before = crate::warm::stats();
        let ActiveSearch::Ready(generation) = open_mode(&snapshot, CACHED).await else {
            panic!("open");
        };
        let after = crate::warm::stats();
        assert_eq!(generation.segments.len(), 4);
        assert!(after.text_reader_hits >= before.text_reader_hits + 4);
    }
}
