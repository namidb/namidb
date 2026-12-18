//! Incremental object-native full-text segment (`NAMIFT04`).
//!
//! FT4 retains V3's sparse range-readable dictionary, compressed postings and
//! positions, then adds the common `NAMISV01` winner table, exact signed corpus
//! statistics, complete native-filter bitmaps, and lineage bound to one
//! Search-LSM generation. The same wire can represent either an authoritative
//! base (absolute statistics, no suppressions) or a signed delta. Deltas retain
//! the exhaustive global-stat scorer needed for winner reconciliation; a
//! single authoritative base can additionally use exact Block-Max pruning over
//! the already-authenticated posting metadata.

use std::cmp::Ordering;
use std::collections::{BTreeMap, BinaryHeap, VecDeque};
use std::io::{Cursor, Seek, Write};
use std::ops::Range;
use std::sync::Arc;

use bincode::Options;
use bytes::Bytes;
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use uuid::Uuid;
use xxhash_rust::xxh3::{xxh3_64, Xxh3};

use crate::error::{Error, Result};
#[cfg(test)]
use crate::search_lsm::SearchSegmentFormat;
use crate::search_lsm::{
    SearchEventRange, SearchLsmKind, SearchLsmState, SearchSegmentPayload, SearchSegmentRef,
    SearchSegmentRole, SearchSegmentStats, SearchStatValue,
};
use crate::search_workspace::{estimated_text_result_bytes, shared_search_workspace};
use crate::sst::search_delta::{
    search_suppress_fingerprint, SearchFilterValue, SearchSegmentWireBinding,
    SearchVersionOperation, SearchVersionRangeSource, SearchVersionRecord,
    SearchVersionTableReader, SearchVersionTableRef, SearchVersionTableWriter,
};
use crate::text::{
    avg_len, bm25_term_score, tokenize_with, TextAnalyzer, TextQuery, PREFIX_EXPANSION_LIMIT,
};

#[path = "v4_block_cache.rs"]
mod block_cache;
#[path = "v4_external.rs"]
mod external;
#[path = "v4_merge.rs"]
mod merge;
#[path = "v4_postings.rs"]
mod postings;

use postings::{PostingAt, PostingBlock, PostingBlockBuilder, MODELED_POSTING_BYTES};

pub use block_cache::{
    clear_text_block_cache, evict_idle_text_blocks, set_text_block_cache_for_tests,
    shed_text_block_cache, text_block_cache_budget_bytes, text_block_cache_bytes,
    text_block_cache_counts, text_block_cache_env_enabled, trim_text_block_cache,
    TEXT_BLOCK_CACHE_ENV,
};
pub use external::{
    ReconciledTextDeltaStats, TextV4ExternalArtifact, TextV4ExternalBuildConfig,
    TextV4ExternalBuildMetrics, TextV4ExternalBuilder,
};
pub use merge::{merge_text_v4_segments, TextV4MergeOutput};
// 3.6 t2: checkpoint/resume of node-corpus base builds.
pub(crate) use external::{RunUpload, TextV4BaseCounters};

pub const MAGIC_V4: &[u8; 8] = b"NAMIFT04";
const TRAILER_MAGIC: &[u8; 8] = b"NFT4END!";
const TRAILER_LEN: usize = 8 + 8 + 4;
const FORMAT_VERSION: u16 = 4;
const FOOTER_VERSION: u16 = 1;
const DOC_RECORD_LEN: u64 = 16 + 8 + 8 + 4 + 4;
const POSTING_HEADER_LEN: usize = 4;
const POSTING_PREFIX_LEN: usize = 8 + 4 + 4;
const MAX_FOOTER_BYTES: u64 = 128 * 1024 * 1024;
const MAX_COMPRESSED_BLOCK_BYTES: u64 = 256 * 1024 * 1024;
const MAX_RAW_BLOCK_BYTES: u64 = 512 * 1024 * 1024;
const MAX_DOC_BATCH: usize = 512;
/// Records per doc-table read unit (40 KiB): one cached block each.
const DOC_TABLE_CHUNK_RECORDS: u64 = 1024;
const MAX_FILTER_RANGE_BATCH: usize = 64;
const CONTENT_DOMAIN: &[u8] = b"NamiDB/TextV4Content/v1";
const PAYLOAD_FINGERPRINT_DOMAIN: &[u8] = b"NamiDB/TextV4Payload/v1";
const POSTINGS_REGION_DOMAIN: &[u8] = b"NamiDB/TextV4PostingsRegion/v1";

/// One complete live document after-image.
#[derive(Debug, Clone, PartialEq)]
pub struct TextV4Payload {
    pub text: String,
    /// Values for properties advertised as complete by the segment. Missing
    /// means an authoritative empty posting for that row.
    pub filters: BTreeMap<String, SearchFilterValue>,
}

/// One exactly classified before/after text-index mutation.
#[derive(Debug, Clone, PartialEq)]
pub struct TextV4Mutation {
    pub node_id: [u8; 16],
    pub lsn: u64,
    pub before: Option<TextV4Payload>,
    pub after: Option<TextV4Payload>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TextV4BuildContext {
    /// Analyzer of the generation this segment belongs to (see
    /// [`crate::manifest::TextIndexDescriptor::effective_analyzer`]).
    pub analyzer: TextAnalyzer,
    pub sst_id: Uuid,
    pub event_ranges: Vec<SearchEventRange>,
    pub complete_filter_properties: Vec<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TextV4BuildOptions {
    pub postings_per_block: usize,
    pub terms_per_dictionary_block: usize,
    pub compression_level: i32,
}

impl Default for TextV4BuildOptions {
    fn default() -> Self {
        Self {
            postings_per_block: 256,
            terms_per_dictionary_block: 128,
            compression_level: 3,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TextV4BuildOutput {
    pub segment: SearchSegmentRef,
    pub object_len: u64,
    pub dictionary_block_count: u32,
    pub version_table: SearchVersionTableRef,
}

#[derive(Debug, Clone)]
pub struct TextV4Artifact {
    pub body: Bytes,
    pub output: TextV4BuildOutput,
}

/// Snapshot-wide BM25 statistics supplied by the multi-segment coordinator.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TextV4GlobalStats {
    pub document_count: u64,
    pub total_document_len: u64,
    pub document_frequency: BTreeMap<String, u64>,
}

/// One authenticated signed document-frequency contribution from an FT4
/// dictionary block.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TextV4TermDelta {
    pub term: String,
    pub delta_df: i64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct TextV4Hit {
    pub node_id: [u8; 16],
    pub lsn: u64,
    pub payload_fingerprint: u64,
    pub score: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct TextV4SearchResult {
    pub hits: Vec<TextV4Hit>,
    pub applied_filter_groups: usize,
    pub postings_decoded: usize,
    /// Posting bodies fetched and decoded by this query. Dictionary, filter,
    /// and document-table ranges are intentionally accounted separately by
    /// the caller's range source.
    pub posting_blocks_fetched: usize,
    /// Authenticated posting blocks rejected from metadata without fetching
    /// their bodies.
    pub posting_blocks_skipped: usize,
    /// True only when conservative Block-Max pruning was active.
    pub block_max_pruning: bool,
    /// Stable diagnostic for an exact exhaustive fallback selected before any
    /// Block-Max pruning. Corruption remains an error rather than a fallback.
    pub block_max_fallback: Option<&'static str>,
    /// Conservative high-water mark of decoded postings, native-filter state,
    /// and the top-k heap retained simultaneously by this reader.
    pub peak_live_bytes: usize,
}

/// How many hits an FT4 scorer may return.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TextResultBound {
    /// The best `k` hits.
    TopK(usize),
    /// Every hit, for an unbounded search on an authoritative segment: the
    /// scorer fails with [`Error::SearchResultLimitExceeded`] as soon as it
    /// has retained one hit more than `cap`, instead of ranking the whole
    /// union first. Every retained hit is a distinct live document that
    /// passed the native filters and phrases, so the count is exact.
    AllUpTo(usize),
}

impl TextResultBound {
    /// The heap size the scorer keeps.
    fn retained(self) -> usize {
        match self {
            TextResultBound::TopK(k) => k,
            TextResultBound::AllUpTo(cap) => cap.saturating_add(1),
        }
    }

    fn fail_above(self) -> Option<usize> {
        match self {
            TextResultBound::TopK(_) => None,
            TextResultBound::AllUpTo(cap) => Some(cap),
        }
    }
}

/// The typed result-limit error of an unbounded search that retained `hits`.
fn unbounded_result_limit(hits: usize) -> Error {
    crate::search_query_telemetry::record_early_limit(
        crate::search_query_telemetry::EarlyLimitRoute::IndexScorer,
    );
    Error::SearchResultLimitExceeded {
        index_kind: "full-text",
        estimated_bytes: estimated_text_result_bytes(hits),
        limit_bytes: crate::search_workspace::search_max_result_bytes(),
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
struct BlockRef {
    offset: u64,
    len: u32,
    raw_len: u32,
    compressed_crc32: u32,
    raw_xxh3: u64,
}

impl BlockRef {
    fn range(&self) -> Result<Range<u64>> {
        let end = self
            .offset
            .checked_add(u64::from(self.len))
            .ok_or_else(|| Error::invariant("text v4 block range overflows"))?;
        Ok(self.offset..end)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
struct DocTableRef {
    offset: u64,
    len: u64,
    row_count: u64,
    content_xxh3: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
struct RegionRef {
    offset: u64,
    len: u64,
    block_count: u64,
    metadata_xxh3: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
struct PostingBlockRef {
    first_doc: u64,
    last_doc: u64,
    posting_count: u32,
    max_tf: u32,
    min_doc_len: u32,
    wire: BlockRef,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
struct TermEntry {
    term: String,
    delta_df: i64,
    live_doc_freq: u64,
    blocks: Vec<PostingBlockRef>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
struct DictionaryBlockRef {
    first_term: String,
    last_term: String,
    term_count: u32,
    wire: BlockRef,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
struct FilterBlockRef {
    property: String,
    row_count: u64,
    values: Vec<FilterValueRef>,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
enum FilterPostingEncoding {
    /// Strictly increasing document ordinals encoded as unsigned delta
    /// varints. The first delta is relative to zero.
    SparseDeltaVarint,
    /// One little-endian bit per live document ordinal.
    DenseBitmap,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
struct FilterValueRef {
    value: SearchFilterValue,
    cardinality: u64,
    encoding: FilterPostingEncoding,
    wire: BlockRef,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct Footer {
    footer_version: u16,
    binding: SearchSegmentWireBinding,
    delta_docs: i64,
    delta_total_len: i64,
    doc_table: DocTableRef,
    postings_region: RegionRef,
    dictionary: Vec<DictionaryBlockRef>,
    filters: Vec<FilterBlockRef>,
}

#[derive(Debug, Serialize)]
struct ContentDigestMaterial<'a> {
    domain: &'a [u8],
    format_version: u16,
    version_table: &'a SearchVersionTableRef,
    delta_docs: i64,
    delta_total_len: i64,
    doc_table: &'a DocTableRef,
    postings_region: &'a RegionRef,
    dictionary: &'a [DictionaryBlockRef],
    filters: &'a [FilterBlockRef],
}

#[derive(Debug, Clone, Serialize, PartialEq, Eq)]
pub(crate) struct PreparedPayload {
    tokens: Vec<String>,
    filters: BTreeMap<String, SearchFilterValue>,
}

#[cfg(test)]
#[derive(Debug)]
struct EffectiveMutation {
    node_id: [u8; 16],
    lsn: u64,
    before: Option<PreparedPayload>,
    after: Option<PreparedPayload>,
    payload_fingerprint: u64,
}

#[derive(Debug, Clone)]
struct Posting {
    doc: u64,
    doc_len: u32,
    /// Token positions; their count is the term frequency. Searches read
    /// decoded blocks as [`PostingBlock`] columns; this row form is the
    /// build, merge and scrub side's.
    positions: Vec<u32>,
}

#[derive(Debug, Clone, Copy)]
struct DocRecord {
    node_id: [u8; 16],
    lsn: u64,
    payload_fingerprint: u64,
    doc_len: u32,
}

/// Members probed per version-table batch while building a
/// [`TextV4MemberMask`].
const MEMBER_MASK_PROBE_BATCH: usize = 65_536;

/// The documents of one FT4 segment that belong to a caller's member set
/// (see [`TextV4Reader::member_mask`]): sparse ordinals or a bitmap,
/// whichever is smaller.
#[derive(Debug, Clone)]
pub struct TextV4MemberMask {
    mask: QueryMask,
    row_count: u64,
    members_found: usize,
}

impl TextV4MemberMask {
    /// Members this segment holds live.
    pub fn members_found(&self) -> usize {
        self.members_found
    }

    /// Bytes the mask keeps resident.
    pub fn resident_bytes(&self) -> usize {
        self.mask.resident_bytes()
    }
}

#[derive(Debug, Clone)]
enum QueryMask {
    Sparse(Vec<u64>),
    Dense(Vec<u8>),
}

impl QueryMask {
    fn empty() -> Self {
        Self::Sparse(Vec::new())
    }

    fn contains(&self, ordinal: u64) -> bool {
        match self {
            Self::Sparse(ordinals) => ordinals.binary_search(&ordinal).is_ok(),
            Self::Dense(bitmap) => usize::try_from(ordinal / 8)
                .ok()
                .and_then(|byte| bitmap.get(byte))
                .is_some_and(|byte| byte & (1u8 << (ordinal % 8)) != 0),
        }
    }

    fn resident_bytes(&self) -> usize {
        match self {
            Self::Sparse(ordinals) => ordinals
                .capacity()
                .saturating_mul(std::mem::size_of::<u64>()),
            Self::Dense(bitmap) => bitmap.capacity(),
        }
    }

    fn intersect(self, other: Self, row_count: u64) -> Result<Self> {
        match (self, other) {
            (Self::Sparse(left), Self::Sparse(right)) => {
                let mut intersection = Vec::with_capacity(left.len().min(right.len()));
                let (mut left_index, mut right_index) = (0usize, 0usize);
                while let (Some(left), Some(right)) = (left.get(left_index), right.get(right_index))
                {
                    match left.cmp(right) {
                        Ordering::Less => left_index += 1,
                        Ordering::Greater => right_index += 1,
                        Ordering::Equal => {
                            intersection.push(*left);
                            left_index += 1;
                            right_index += 1;
                        }
                    }
                }
                Ok(Self::Sparse(intersection))
            }
            (Self::Dense(dense), Self::Sparse(mut sparse))
            | (Self::Sparse(mut sparse), Self::Dense(dense)) => {
                sparse.retain(|ordinal| dense_filter_contains(&dense, *ordinal));
                Ok(Self::Sparse(sparse))
            }
            (Self::Dense(mut left), Self::Dense(right)) => {
                if left.len() != right.len() {
                    return Err(Error::invariant(
                        "text v4 dense query filter lengths diverged",
                    ));
                }
                for (target, source) in left.iter_mut().zip(right) {
                    *target &= source;
                }
                QueryMask::maybe_sparsify_dense(left, row_count)
            }
        }
    }

    /// Pick the smaller exact representation without turning a genuinely
    /// sparse result into a corpus-sized bitmap. `ordinals` must already be
    /// strictly increasing.
    fn from_sorted_sparse(ordinals: Vec<u64>, row_count: u64) -> Result<Self> {
        let dense_len = dense_mask_bytes(row_count)?;
        if ordinals.len().saturating_mul(std::mem::size_of::<u64>()) < dense_len {
            return Ok(Self::Sparse(ordinals));
        }
        let mut dense = vec![0u8; dense_len];
        for ordinal in ordinals {
            set_dense_filter_bit_bytes(&mut dense, ordinal, row_count)?;
        }
        Ok(Self::Dense(dense))
    }

    fn maybe_sparsify_dense(dense: Vec<u8>, row_count: u64) -> Result<Self> {
        let cardinality = dense
            .iter()
            .map(|byte| byte.count_ones() as usize)
            .sum::<usize>();
        if cardinality.saturating_mul(std::mem::size_of::<u64>()) >= dense.len() {
            return Ok(Self::Dense(dense));
        }
        let mut sparse = Vec::with_capacity(cardinality);
        for (byte_index, byte) in dense.iter().copied().enumerate() {
            let mut remaining = byte;
            while remaining != 0 {
                let bit = remaining.trailing_zeros() as usize;
                let ordinal = byte_index
                    .checked_mul(8)
                    .and_then(|base| base.checked_add(bit))
                    .and_then(|ordinal| u64::try_from(ordinal).ok())
                    .ok_or_else(|| Error::invariant("text v4 sparse mask ordinal overflows"))?;
                if ordinal >= row_count {
                    return Err(Error::invariant(
                        "text v4 dense query filter has bits past row count",
                    ));
                }
                sparse.push(ordinal);
                remaining &= remaining - 1;
            }
        }
        Ok(Self::Sparse(sparse))
    }
}

/// OR accumulator for one native-filter value group.
///
/// Repeatedly merging sorted vectors makes a 10k-value `IN` predicate
/// quadratic. Appending sparse ordinals and sorting once is linearithmic and
/// retains at most the final sparse representation. As soon as that
/// representation would be no smaller than a bitmap, the accumulator switches
/// exactly once to dense and all later postings are folded in place.
#[derive(Debug)]
struct QueryMaskUnionBuilder {
    row_count: u64,
    mask: QueryMask,
}

impl QueryMaskUnionBuilder {
    fn new(row_count: u64) -> Self {
        Self {
            row_count,
            mask: QueryMask::empty(),
        }
    }

    fn resident_bytes(&self) -> usize {
        self.mask.resident_bytes()
    }

    /// Absorb one exact value posting and return a conservative peak for the
    /// two input representations plus any newly allocated output.
    fn absorb(&mut self, incoming: QueryMask) -> Result<usize> {
        let left_bytes = self.mask.resident_bytes();
        let right_bytes = incoming.resident_bytes();
        let dense_len = dense_mask_bytes(self.row_count)?;
        let previous = std::mem::replace(&mut self.mask, QueryMask::empty());
        let (next, output_bytes) = match (previous, incoming) {
            (QueryMask::Sparse(mut left), QueryMask::Sparse(mut right)) => {
                let projected = left.len().saturating_add(right.len());
                if projected.saturating_mul(std::mem::size_of::<u64>()) >= dense_len {
                    let mut dense = vec![0u8; dense_len];
                    for ordinal in left.into_iter().chain(right) {
                        set_dense_filter_bit_bytes(&mut dense, ordinal, self.row_count)?;
                    }
                    (QueryMask::Dense(dense), dense_len)
                } else {
                    left.append(&mut right);
                    let bytes = left.capacity().saturating_mul(std::mem::size_of::<u64>());
                    (QueryMask::Sparse(left), bytes)
                }
            }
            (QueryMask::Dense(mut dense), QueryMask::Sparse(sparse)) => {
                for ordinal in sparse {
                    set_dense_filter_bit_bytes(&mut dense, ordinal, self.row_count)?;
                }
                let bytes = dense.capacity();
                (QueryMask::Dense(dense), bytes)
            }
            (QueryMask::Sparse(sparse), QueryMask::Dense(mut dense)) => {
                for ordinal in sparse {
                    set_dense_filter_bit_bytes(&mut dense, ordinal, self.row_count)?;
                }
                let bytes = dense.capacity();
                (QueryMask::Dense(dense), bytes)
            }
            (QueryMask::Dense(mut left), QueryMask::Dense(right)) => {
                if left.len() != right.len() {
                    return Err(Error::invariant(
                        "text v4 dense query filter lengths diverged",
                    ));
                }
                for (target, source) in left.iter_mut().zip(right) {
                    *target |= source;
                }
                let bytes = left.capacity();
                (QueryMask::Dense(left), bytes)
            }
        };
        self.mask = next;
        Ok(left_bytes
            .saturating_add(right_bytes)
            .saturating_add(output_bytes))
    }

    fn finish(self) -> Result<(QueryMask, usize)> {
        match self.mask {
            QueryMask::Sparse(mut ordinals) => {
                ordinals.sort_unstable();
                ordinals.dedup();
                let sparse_bytes = ordinals
                    .capacity()
                    .saturating_mul(std::mem::size_of::<u64>());
                if ordinals.len().saturating_mul(std::mem::size_of::<u64>())
                    < dense_mask_bytes(self.row_count)?
                {
                    return Ok((QueryMask::Sparse(ordinals), sparse_bytes));
                }
                let dense = QueryMask::from_sorted_sparse(ordinals, self.row_count)?;
                let peak = sparse_bytes.saturating_add(dense.resident_bytes());
                Ok((dense, peak))
            }
            QueryMask::Dense(dense) => {
                let bytes = dense.capacity();
                Ok((QueryMask::Dense(dense), bytes))
            }
        }
    }
}

#[derive(Debug)]
struct PostingCursor {
    term: String,
    idf: f64,
    blocks: Vec<PostingBlockRef>,
    block_upper_bounds: Vec<f64>,
    next_block: usize,
    /// The decoded current block, possibly shared with the decoded-block
    /// cache (3.8: columns, see [`PostingBlock`]).
    postings: Arc<PostingBlock>,
    /// Whether a phrase constraint of the query reads this term's positions.
    /// Other terms decode only their term frequencies: allocating a position
    /// list per posting dominated scoring of long documents.
    keep_positions: bool,
    /// Compressed successor blocks `(block index, bytes)` read ahead with an
    /// earlier block, in block order. See [`posting_readahead_bytes`].
    prefetched: VecDeque<(usize, Bytes)>,
    /// Bytes held in `prefetched`.
    prefetched_bytes: usize,
    /// Contiguous posting bytes this cursor reads per store round trip.
    readahead_bytes: u64,
    next_posting: usize,
    /// When metadata skips a window ending inside the next block, discard
    /// decoded postings through this ordinal after the block is authenticated.
    skip_through: Option<u64>,
}

impl PostingCursor {
    /// The read-ahead bytes of `block`, dropping any earlier (skipped) ones.
    fn take_prefetched(&mut self, block: usize) -> Option<Bytes> {
        while let Some((index, _)) = self.prefetched.front() {
            if *index > block {
                return None;
            }
            let (index, bytes) = self.prefetched.pop_front()?;
            self.prefetched_bytes = self.prefetched_bytes.saturating_sub(bytes.len());
            if index == block {
                return Some(bytes);
            }
        }
        None
    }

    fn push_prefetched(&mut self, block: usize, bytes: Bytes) {
        self.prefetched_bytes = self.prefetched_bytes.saturating_add(bytes.len());
        self.prefetched.push_back((block, bytes));
    }

    /// Queue `blocks` (ascending, all before the queued ones) in front.
    fn prepend_prefetched(&mut self, blocks: Vec<(usize, Bytes)>) {
        for (block, bytes) in blocks.into_iter().rev() {
            self.prefetched_bytes = self.prefetched_bytes.saturating_add(bytes.len());
            self.prefetched.push_front((block, bytes));
        }
    }

    fn clear_prefetched(&mut self) {
        self.prefetched = VecDeque::new();
        self.prefetched_bytes = 0;
    }

    /// Release the current block (no allocation: the empty block is shared).
    fn clear_postings(&mut self) {
        self.postings = empty_postings();
    }

    fn set_postings(&mut self, postings: Arc<PostingBlock>) {
        self.postings = postings;
    }

    #[inline]
    fn current(&self) -> Option<PostingAt> {
        self.postings.get(self.next_posting)
    }

    fn current_block_index(&self) -> Option<usize> {
        if self.current().is_some() {
            self.next_block.checked_sub(1)
        } else {
            self.blocks.get(self.next_block).map(|_| self.next_block)
        }
    }

    fn current_block(&self) -> Option<&PostingBlockRef> {
        self.current_block_index()
            .and_then(|index| self.blocks.get(index))
    }

    fn current_block_upper_bound(&self) -> Option<f64> {
        self.current_block_index()
            .and_then(|index| self.block_upper_bounds.get(index))
            .copied()
    }

    /// Exact current posting when decoded; otherwise a conservative lower
    /// bound for the first posting after a metadata-only skip.
    fn potential_doc(&self) -> Option<u64> {
        if let Some(posting) = self.current() {
            return Some(posting.doc);
        }
        let block = self.blocks.get(self.next_block)?;
        match self.skip_through {
            Some(target) if target >= block.first_doc => target.checked_add(1),
            _ => Some(block.first_doc),
        }
    }

    fn advance_loaded_through(&mut self, target: u64) {
        if self.current().is_none() {
            return;
        }
        self.next_posting = self.postings.seek_past(self.next_posting, target);
        if self.next_posting == self.postings.len() {
            self.clear_postings();
            self.next_posting = 0;
        }
    }

    fn skip_unloaded_through(
        &mut self,
        target: u64,
        posting_blocks_skipped: &mut usize,
    ) -> Result<()> {
        if self.current().is_some() {
            return Ok(());
        }
        while self
            .blocks
            .get(self.next_block)
            .is_some_and(|block| block.last_doc <= target)
        {
            self.next_block += 1;
            *posting_blocks_skipped = posting_blocks_skipped
                .checked_add(1)
                .ok_or_else(|| Error::invariant("text v4 skipped block count overflows"))?;
        }
        self.skip_through = self
            .blocks
            .get(self.next_block)
            .filter(|block| block.first_doc <= target)
            .map(|_| target);
        Ok(())
    }

    fn resident_bytes(&self) -> usize {
        self.term
            .capacity()
            .saturating_add(
                self.blocks
                    .capacity()
                    .saturating_mul(std::mem::size_of::<PostingBlockRef>()),
            )
            .saturating_add(
                self.block_upper_bounds
                    .capacity()
                    .saturating_mul(std::mem::size_of::<f64>()),
            )
            .saturating_add(self.postings.heap_bytes())
            .saturating_add(
                self.prefetched
                    .capacity()
                    .saturating_mul(std::mem::size_of::<(usize, Bytes)>())
                    .saturating_add(self.prefetched_bytes),
            )
    }
}

fn next_up_nonnegative(value: f64) -> Option<f64> {
    if !value.is_finite() || value < 0.0 {
        return None;
    }
    if value == 0.0 {
        return Some(f64::from_bits(1));
    }
    let next = f64::from_bits(value.to_bits().checked_add(1)?);
    next.is_finite().then_some(next)
}

fn conservative_block_upper_bound(
    idf: f64,
    block: &PostingBlockRef,
    corpus_avg_len: f64,
) -> Option<f64> {
    if !idf.is_finite()
        || idf < 0.0
        || !corpus_avg_len.is_finite()
        || corpus_avg_len <= 0.0
        || block.max_tf == 0
        || block.min_doc_len == 0
    {
        return None;
    }
    next_up_nonnegative(bm25_term_score(
        idf,
        block.max_tf,
        block.min_doc_len as usize,
        corpus_avg_len,
    ))
}

fn conservative_upper_bound_sum<'a>(values: impl IntoIterator<Item = &'a f64>) -> Option<f64> {
    let mut total = 0.0;
    for value in values {
        if !value.is_finite() || *value < 0.0 {
            return None;
        }
        total = next_up_nonnegative(total + *value)?;
    }
    Some(total)
}

/// One head in the exact document-at-a-time postings merge. Ordering is
/// reversed so Rust's max-heap exposes the smallest `(doc, cursor)` pair.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct CursorHead {
    doc: u64,
    cursor: usize,
}

impl PartialOrd for CursorHead {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for CursorHead {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .doc
            .cmp(&self.doc)
            .then_with(|| other.cursor.cmp(&self.cursor))
    }
}

/// Metadata-only/range-readable FT4 reader.
pub struct TextV4Reader {
    source: Arc<dyn SearchVersionRangeSource>,
    file_len: u64,
    footer_offset: u64,
    footer: Footer,
    version_reader: SearchVersionTableReader,
    /// Decoded dictionary blocks keyed by wire offset. One term is commonly
    /// resolved twice per query (delta-df reconciliation, then postings), and
    /// prefix expansion revisits blocks — without this each visit re-fetched
    /// and re-decoded the same block. Bounded; cleared when full.
    dictionary_blocks: std::sync::Mutex<std::collections::HashMap<u64, Arc<Vec<TermEntry>>>>,
    /// This object's identity in the process-wide decoded-block cache
    /// (`v4_block_cache.rs`): segment id, the content digest the footer was
    /// validated against, and the object length.
    block_object: block_cache::BlockObject,
}

impl std::fmt::Debug for TextV4Reader {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("TextV4Reader")
            .field("file_len", &self.file_len)
            .field("footer_offset", &self.footer_offset)
            .field("documents", &self.footer.doc_table.row_count)
            .field("dictionary_blocks", &self.footer.dictionary.len())
            .field("filters", &self.footer.filters.len())
            .field("segment", &self.footer.binding.segment.sst_id)
            .finish()
    }
}

/// Canonical fingerprint over analyzed tokens and complete filter values.
pub fn text_v4_payload_fingerprint(payload: &TextV4Payload, analyzer: TextAnalyzer) -> Result<u64> {
    let prepared = prepare_payload(payload, analyzer)?;
    prepared_payload_fingerprint(&prepared)
}

/// A payload tokenized once, with its fingerprint, for callers that need the
/// fingerprint and then hand the same mutation to a
/// [`TextV4ExternalBuilder`] (see [`TextV4ExternalBuilder::push_prepared`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct TextV4PreparedPayload {
    pub(crate) prepared: PreparedPayload,
    pub(crate) fingerprint: u64,
    pub(crate) raw_text_len: usize,
}

impl TextV4PreparedPayload {
    pub(crate) fn new(payload: &TextV4Payload, analyzer: TextAnalyzer) -> Result<Self> {
        let prepared = prepare_payload(payload, analyzer)?;
        let fingerprint = prepared_payload_fingerprint(&prepared)?;
        Ok(Self {
            prepared,
            fingerprint,
            raw_text_len: payload.text.len(),
        })
    }

    /// Token count, the document length BM25 uses.
    pub(crate) fn token_count(&self) -> usize {
        self.prepared.tokens.len()
    }
}

/// In-memory convenience builder. Production flushes should use
/// [`write_delta_v4`] with a file-backed spool.
pub fn build_delta_v4(
    state: &SearchLsmState,
    context: TextV4BuildContext,
    mutations: Vec<TextV4Mutation>,
    options: TextV4BuildOptions,
) -> Result<Option<TextV4Artifact>> {
    let cursor = Cursor::new(Vec::new());
    let Some((cursor, output)) = write_delta_v4(cursor, state, context, mutations, options)? else {
        return Ok(None);
    };
    Ok(Some(TextV4Artifact {
        body: Bytes::from(cursor.into_inner()),
        output,
    }))
}

/// In-memory convenience builder for one authoritative FT4 base.
///
/// Every mutation must be a live after-image (`before = None`,
/// `after = Some(_)`). Production compaction should prefer
/// [`TextV4ExternalBuilder::new_base`] and stream NodeId-sorted winners.
pub fn build_base_v4(
    state: &SearchLsmState,
    context: TextV4BuildContext,
    documents: Vec<TextV4Mutation>,
    options: TextV4BuildOptions,
) -> Result<Option<TextV4Artifact>> {
    let cursor = Cursor::new(Vec::new());
    let Some((cursor, output)) = write_base_v4(cursor, state, context, documents, options)? else {
        return Ok(None);
    };
    Ok(Some(TextV4Artifact {
        body: Bytes::from(cursor.into_inner()),
        output,
    }))
}

/// Bounded convenience wrapper over [`TextV4ExternalBuilder`].
///
/// The caller-owned `Vec` is capped before building. Production flush paths
/// should push one sorted mutation at a time into the external builder and
/// avoid materializing that input vector entirely.
pub fn write_delta_v4<W: Write + Seek>(
    mut writer: W,
    state: &SearchLsmState,
    context: TextV4BuildContext,
    mut mutations: Vec<TextV4Mutation>,
    options: TextV4BuildOptions,
) -> Result<Option<(W, TextV4BuildOutput)>> {
    if writer.stream_position()? != 0 {
        return Err(Error::invariant(
            "text v4 object writer must start at offset zero",
        ));
    }
    let config = TextV4ExternalBuildConfig {
        wire: options,
        ..TextV4ExternalBuildConfig::default()
    };
    let input_bytes = estimated_mutation_input_bytes(&mutations)?;
    if input_bytes > config.memory_budget_bytes {
        return Err(Error::precondition(format!(
            "text v4 convenience input requires {input_bytes} bytes, above its {}-byte cap; \
             use TextV4ExternalBuilder::push",
            config.memory_budget_bytes
        )));
    }
    mutations.sort_by_key(|mutation| mutation.node_id);
    let mut builder = TextV4ExternalBuilder::with_config(state, context, config)?;
    for mutation in mutations {
        builder.push(mutation)?;
    }
    copy_external_artifact(writer, builder)
}

/// Bounded convenience wrapper for an authoritative FT4 base.
///
/// The input contract is the same as [`build_base_v4`]. Production compaction
/// should stream directly into [`TextV4ExternalBuilder::with_config_base`].
pub fn write_base_v4<W: Write + Seek>(
    writer: W,
    state: &SearchLsmState,
    context: TextV4BuildContext,
    mut documents: Vec<TextV4Mutation>,
    options: TextV4BuildOptions,
) -> Result<Option<(W, TextV4BuildOutput)>> {
    let config = TextV4ExternalBuildConfig {
        wire: options,
        ..TextV4ExternalBuildConfig::default()
    };
    let input_bytes = estimated_mutation_input_bytes(&documents)?;
    if input_bytes > config.memory_budget_bytes {
        return Err(Error::precondition(format!(
            "text v4 convenience input requires {input_bytes} bytes, above its {}-byte cap; \
             use TextV4ExternalBuilder::push",
            config.memory_budget_bytes
        )));
    }
    documents.sort_by_key(|mutation| mutation.node_id);
    let mut builder = TextV4ExternalBuilder::with_config_base(state, context, config)?;
    for document in documents {
        builder.push(document)?;
    }
    copy_external_artifact(writer, builder)
}

fn copy_external_artifact<W: Write + Seek>(
    mut writer: W,
    builder: TextV4ExternalBuilder,
) -> Result<Option<(W, TextV4BuildOutput)>> {
    if writer.stream_position()? != 0 {
        return Err(Error::invariant(
            "text v4 object writer must start at offset zero",
        ));
    }
    let Some(mut artifact) = builder.finish()? else {
        return Ok(None);
    };
    artifact.file.rewind()?;
    let copied = std::io::copy(&mut artifact.file, &mut writer)?;
    if copied != artifact.len || writer.stream_position()? != artifact.len {
        return Err(Error::invariant(
            "text v4 external artifact copy length changed",
        ));
    }
    Ok(Some((writer, artifact.output)))
}

fn estimated_mutation_input_bytes(mutations: &[TextV4Mutation]) -> Result<usize> {
    mutations.iter().try_fold(
        mutations
            .len()
            .saturating_mul(std::mem::size_of::<TextV4Mutation>()),
        |total, mutation| {
            [mutation.before.as_ref(), mutation.after.as_ref()]
                .into_iter()
                .flatten()
                .try_fold(total, |total, payload| {
                    let filters =
                        payload
                            .filters
                            .iter()
                            .try_fold(0usize, |bytes, (property, value)| {
                                bytes
                                    .checked_add(property.capacity())
                                    .and_then(|bytes| {
                                        bytes.checked_add(std::mem::size_of::<SearchFilterValue>())
                                    })
                                    .and_then(|bytes| {
                                        bytes.checked_add(match value {
                                            SearchFilterValue::String(value) => value.capacity(),
                                            SearchFilterValue::Bytes(value) => value.capacity(),
                                            _ => 0,
                                        })
                                    })
                                    .ok_or_else(|| {
                                        Error::precondition(
                                            "text v4 convenience input accounting overflows",
                                        )
                                    })
                            })?;
                    total
                        .checked_add(payload.text.capacity())
                        .and_then(|bytes| bytes.checked_add(filters))
                        .ok_or_else(|| {
                            Error::precondition("text v4 convenience input accounting overflows")
                        })
                })
        },
    )
}

#[cfg(test)]
fn write_delta_v4_in_memory<W: Write + Seek>(
    mut writer: W,
    state: &SearchLsmState,
    mut context: TextV4BuildContext,
    mut mutations: Vec<TextV4Mutation>,
    options: TextV4BuildOptions,
) -> Result<Option<(W, TextV4BuildOutput)>> {
    validate_build_configuration(&mut writer, state, &mut context, options)?;
    mutations.sort_by_key(|mutation| mutation.node_id);
    if mutations
        .windows(2)
        .any(|pair| pair[0].node_id == pair[1].node_id)
    {
        return Err(Error::invariant(
            "text v4 delta contains duplicate NodeIds; reconcile before building",
        ));
    }

    let mut effective = Vec::with_capacity(mutations.len());
    for mutation in mutations {
        if mutation.lsn == 0 {
            return Err(Error::invariant("text v4 mutation uses reserved LSN zero"));
        }
        let analyzer = context.analyzer;
        let before = mutation
            .before
            .as_ref()
            .map(|payload| prepare_payload(payload, analyzer))
            .transpose()?;
        let after = mutation
            .after
            .as_ref()
            .map(|payload| prepare_payload(payload, analyzer))
            .transpose()?;
        if before.as_ref().is_some_and(|payload| {
            payload.filters.keys().any(|property| {
                context
                    .complete_filter_properties
                    .binary_search(property)
                    .is_err()
            })
        }) || after.as_ref().is_some_and(|payload| {
            payload.filters.keys().any(|property| {
                context
                    .complete_filter_properties
                    .binary_search(property)
                    .is_err()
            })
        }) {
            return Err(Error::invariant(
                "text v4 payload contains an unadvertised native-filter property",
            ));
        }
        if before == after {
            continue;
        }
        let payload_fingerprint = match &after {
            Some(after) => prepared_payload_fingerprint(after)?,
            None => search_suppress_fingerprint(),
        };
        effective.push(EffectiveMutation {
            node_id: mutation.node_id,
            lsn: mutation.lsn,
            before,
            after,
            payload_fingerprint,
        });
    }
    if effective.is_empty() {
        return Ok(None);
    }

    writer.write_all(MAGIC_V4)?;
    let mut version_writer = SearchVersionTableWriter::new(writer)?;
    let mut live_ordinal = 0u64;
    for mutation in &effective {
        let record = if mutation.after.is_some() {
            let record = SearchVersionRecord::live(
                mutation.node_id,
                mutation.lsn,
                mutation.payload_fingerprint,
                live_ordinal,
            );
            live_ordinal = live_ordinal
                .checked_add(1)
                .ok_or_else(|| Error::invariant("text v4 live ordinal overflows"))?;
            record
        } else {
            SearchVersionRecord::suppress(
                mutation.node_id,
                mutation.lsn,
                mutation.payload_fingerprint,
            )
        };
        version_writer.push(record)?;
    }
    let (mut writer, version_table) = version_writer.finish()?;

    let (doc_table, prepared_postings) =
        write_doc_table_and_collect_postings(&mut writer, &effective, live_ordinal)?;
    let postings_start = writer.stream_position()?;
    let mut term_entries = Vec::with_capacity(prepared_postings.len());
    let mut postings_metadata_hasher = Xxh3::new();
    postings_metadata_hasher.update(POSTINGS_REGION_DOMAIN);
    let mut posting_block_count = 0u64;
    for (term, term_data) in prepared_postings {
        let mut blocks = Vec::new();
        for chunk in term_data.postings.chunks(options.postings_per_block) {
            let raw = encode_posting_block(chunk)?;
            let wire = write_compressed_block(
                &mut writer,
                &raw,
                options.compression_level,
                "posting block",
            )?;
            let reference = PostingBlockRef {
                first_doc: chunk.first().map(|posting| posting.doc).unwrap_or(0),
                last_doc: chunk.last().map(|posting| posting.doc).unwrap_or(0),
                posting_count: u32::try_from(chunk.len())
                    .map_err(|_| Error::invariant("text v4 posting block exceeds u32"))?,
                max_tf: chunk
                    .iter()
                    .map(|posting| posting.positions.len() as u32)
                    .max()
                    .unwrap_or(0),
                min_doc_len: chunk
                    .iter()
                    .map(|posting| posting.doc_len)
                    .min()
                    .unwrap_or(0),
                wire,
            };
            postings_metadata_hasher.update(&serialize_bounded(
                &reference,
                MAX_RAW_BLOCK_BYTES,
                "posting metadata digest",
            )?);
            posting_block_count = posting_block_count
                .checked_add(1)
                .ok_or_else(|| Error::invariant("text v4 posting block count overflows"))?;
            blocks.push(reference);
        }
        term_entries.push(TermEntry {
            term,
            delta_df: term_data.delta_df,
            live_doc_freq: term_data.postings.len() as u64,
            blocks,
        });
    }
    let postings_end = writer.stream_position()?;
    let postings_region = RegionRef {
        offset: postings_start,
        len: postings_end
            .checked_sub(postings_start)
            .ok_or_else(|| Error::invariant("text v4 postings region underflows"))?,
        block_count: posting_block_count,
        metadata_xxh3: non_zero_digest(postings_metadata_hasher),
    };

    let mut dictionary = Vec::new();
    for terms in term_entries.chunks(options.terms_per_dictionary_block) {
        let raw = serialize_bounded(terms, MAX_RAW_BLOCK_BYTES, "dictionary block")?;
        dictionary.push(DictionaryBlockRef {
            first_term: terms
                .first()
                .map(|entry| entry.term.clone())
                .ok_or_else(|| Error::invariant("text v4 dictionary chunk is empty"))?,
            last_term: terms
                .last()
                .map(|entry| entry.term.clone())
                .ok_or_else(|| Error::invariant("text v4 dictionary chunk is empty"))?,
            term_count: u32::try_from(terms.len())
                .map_err(|_| Error::invariant("text v4 dictionary block exceeds u32"))?,
            wire: write_compressed_block(
                &mut writer,
                &raw,
                options.compression_level,
                "dictionary block",
            )?,
        });
    }

    let mut filters = Vec::with_capacity(context.complete_filter_properties.len());
    for property in &context.complete_filter_properties {
        let postings = build_filter_postings(property, live_ordinal, &effective)?;
        let mut values = Vec::with_capacity(postings.len());
        for (value, bitmap) in postings {
            let (encoding, raw, cardinality) = filter_posting_wire(&bitmap, live_ordinal)?;
            values.push(FilterValueRef {
                value,
                cardinality,
                encoding,
                wire: write_compressed_block(
                    &mut writer,
                    &raw,
                    options.compression_level,
                    "filter posting block",
                )?,
            });
        }
        filters.push(FilterBlockRef {
            property: property.clone(),
            row_count: live_ordinal,
            values,
        });
    }

    let delta_docs = effective.iter().try_fold(0i64, |total, mutation| {
        let after = if mutation.after.is_some() { 1i64 } else { 0 };
        let before = if mutation.before.is_some() { 1i64 } else { 0 };
        let delta = after - before;
        total
            .checked_add(delta)
            .ok_or_else(|| Error::invariant("text v4 document delta overflows"))
    })?;
    let delta_total_len = effective.iter().try_fold(0i64, |total, mutation| {
        let before = mutation
            .before
            .as_ref()
            .map(|payload| payload.tokens.len())
            .unwrap_or(0);
        let after = mutation
            .after
            .as_ref()
            .map(|payload| payload.tokens.len())
            .unwrap_or(0);
        let before = i64::try_from(before)
            .map_err(|_| Error::invariant("text v4 before length exceeds i64"))?;
        let after = i64::try_from(after)
            .map_err(|_| Error::invariant("text v4 after length exceeds i64"))?;
        total
            .checked_add(after - before)
            .ok_or_else(|| Error::invariant("text v4 total-length delta overflows"))
    })?;
    let content_xxh3 = content_digest(
        &version_table,
        delta_docs,
        delta_total_len,
        &doc_table,
        &postings_region,
        &dictionary,
        &filters,
    )?;
    let min_lsn = effective
        .iter()
        .map(|mutation| mutation.lsn)
        .min()
        .ok_or_else(|| Error::invariant("text v4 effective delta unexpectedly empty"))?;
    let max_lsn = effective
        .iter()
        .map(|mutation| mutation.lsn)
        .max()
        .ok_or_else(|| Error::invariant("text v4 effective delta unexpectedly empty"))?;
    let segment = SearchSegmentRef {
        sst_id: context.sst_id,
        role: SearchSegmentRole::Delta,
        format: SearchSegmentFormat::TextV4,
        payload: SearchSegmentPayload::Complete,
        event_ranges: context.event_ranges,
        min_lsn,
        max_lsn,
        mutation_count: effective.len() as u64,
        live_payload_count: live_ordinal,
        suppress_count: effective.len() as u64 - live_ordinal,
        content_xxh3,
        complete_filter_properties: context.complete_filter_properties,
        stats: SearchSegmentStats::Text {
            doc_count: SearchStatValue::Delta(delta_docs),
            total_len: SearchStatValue::Delta(delta_total_len),
            term_df_violation_count: 0,
        },
        equal_lsn_conflict_count: 0,
    };
    let binding = SearchSegmentWireBinding::new(state, &segment, version_table.clone())?;
    let footer = Footer {
        footer_version: FOOTER_VERSION,
        binding,
        delta_docs,
        delta_total_len,
        doc_table,
        postings_region,
        dictionary,
        filters,
    };
    let footer_bytes = serialize_bounded(&footer, MAX_FOOTER_BYTES, "text v4 footer")?;
    let footer_offset = writer.stream_position()?;
    writer.write_all(&footer_bytes)?;
    writer.write_all(TRAILER_MAGIC)?;
    writer.write_all(&(footer_bytes.len() as u64).to_le_bytes())?;
    writer.write_all(&crc32fast::hash(&footer_bytes).to_le_bytes())?;
    let object_len = writer.stream_position()?;
    if object_len
        != footer_offset
            .checked_add(footer_bytes.len() as u64)
            .and_then(|offset| offset.checked_add(TRAILER_LEN as u64))
            .ok_or_else(|| Error::invariant("text v4 object length overflows"))?
    {
        return Err(Error::invariant(
            "text v4 final writer position is inconsistent",
        ));
    }
    Ok(Some((
        writer,
        TextV4BuildOutput {
            segment,
            object_len,
            dictionary_block_count: u32::try_from(footer.dictionary.len())
                .map_err(|_| Error::invariant("text v4 dictionary block count exceeds u32"))?,
            version_table,
        },
    )))
}

#[cfg(test)]
#[derive(Debug, Default)]
struct TermBuildData {
    delta_df: i64,
    postings: Vec<Posting>,
}

#[cfg(test)]
fn write_doc_table_and_collect_postings<W: Write + Seek>(
    writer: &mut W,
    effective: &[EffectiveMutation],
    live_count: u64,
) -> Result<(DocTableRef, BTreeMap<String, TermBuildData>)> {
    let offset = writer.stream_position()?;
    let mut hasher = Xxh3::new();
    let mut terms = BTreeMap::<String, TermBuildData>::new();
    let mut ordinal = 0u64;
    for mutation in effective {
        if let Some(before) = &mutation.before {
            let mut unique_terms = before.tokens.iter().collect::<Vec<_>>();
            unique_terms.sort_unstable();
            unique_terms.dedup();
            for term in unique_terms {
                let entry = terms.entry(term.clone()).or_default();
                entry.delta_df = entry
                    .delta_df
                    .checked_sub(1)
                    .ok_or_else(|| Error::invariant("text v4 term delta_df underflows"))?;
            }
        }
        let Some(after) = &mutation.after else {
            continue;
        };
        let doc_len = u32::try_from(after.tokens.len())
            .map_err(|_| Error::invariant("text v4 document token count exceeds u32"))?;
        let record = DocRecord {
            node_id: mutation.node_id,
            lsn: mutation.lsn,
            payload_fingerprint: mutation.payload_fingerprint,
            doc_len,
        };
        let encoded = encode_doc_record(record);
        writer.write_all(&encoded)?;
        hasher.update(&encoded);

        let mut positions = BTreeMap::<String, Vec<u32>>::new();
        for (position, term) in after.tokens.iter().enumerate() {
            positions.entry(term.clone()).or_default().push(
                u32::try_from(position)
                    .map_err(|_| Error::invariant("text v4 token position exceeds u32"))?,
            );
        }
        for (term, positions) in positions {
            let entry = terms.entry(term).or_default();
            entry.delta_df = entry
                .delta_df
                .checked_add(1)
                .ok_or_else(|| Error::invariant("text v4 term delta_df overflows"))?;
            u32::try_from(positions.len())
                .map_err(|_| Error::invariant("text v4 term frequency exceeds u32"))?;
            entry.postings.push(Posting {
                doc: ordinal,
                doc_len,
                positions,
            });
        }
        ordinal = ordinal
            .checked_add(1)
            .ok_or_else(|| Error::invariant("text v4 document ordinal overflows"))?;
    }
    if ordinal != live_count {
        return Err(Error::invariant(
            "text v4 document table/version ordinals diverged",
        ));
    }
    terms.retain(|_, entry| entry.delta_df != 0 || !entry.postings.is_empty());
    let len = live_count
        .checked_mul(DOC_RECORD_LEN)
        .ok_or_else(|| Error::invariant("text v4 document table length overflows"))?;
    if writer.stream_position()? != offset + len {
        return Err(Error::invariant(
            "text v4 document table writer position is inconsistent",
        ));
    }
    Ok((
        DocTableRef {
            offset,
            len,
            row_count: live_count,
            content_xxh3: non_zero_digest(hasher),
        },
        terms,
    ))
}

impl TextV4Reader {
    pub async fn open(
        source: Arc<dyn SearchVersionRangeSource>,
        file_len: u64,
        state: &SearchLsmState,
        segment: &SearchSegmentRef,
    ) -> Result<Self> {
        let minimum = (MAGIC_V4.len() + TRAILER_LEN) as u64;
        if file_len < minimum {
            return Err(Error::invariant("text v4 body is too short"));
        }
        let trailer_start = file_len - TRAILER_LEN as u64;
        let probes = source
            .read_ranges(&[0..MAGIC_V4.len() as u64, trailer_start..file_len])
            .await?;
        if probes.len() != 2 || probes[0].as_ref() != MAGIC_V4 || probes[1].len() != TRAILER_LEN {
            return Err(Error::invariant(
                "text v4 magic/trailer range probes are malformed",
            ));
        }
        let (footer_len, footer_crc) = decode_trailer(&probes[1])?;
        if footer_len == 0 || footer_len > MAX_FOOTER_BYTES {
            return Err(Error::invariant("text v4 footer length is invalid"));
        }
        let footer_offset = trailer_start
            .checked_sub(footer_len)
            .ok_or_else(|| Error::invariant("text v4 footer starts before object"))?;
        let footer_bytes = source.read_range(footer_offset..trailer_start).await?;
        require_len(
            &footer_bytes,
            usize::try_from(footer_len)
                .map_err(|_| Error::invariant("text v4 footer does not fit usize"))?,
            "footer",
        )?;
        if crc32fast::hash(&footer_bytes) != footer_crc {
            return Err(Error::invariant("text v4 footer checksum mismatch"));
        }
        let footer: Footer =
            deserialize_bounded(&footer_bytes, MAX_FOOTER_BYTES, "text v4 footer")?;
        validate_footer(&footer, footer_offset, state, segment)?;
        let version_reader =
            SearchVersionTableReader::open(source.clone(), footer.binding.version_table.clone())
                .await?;
        let block_object =
            block_cache::BlockObject::new(segment.sst_id, segment.content_xxh3, file_len);
        Ok(Self {
            source,
            file_len,
            footer_offset,
            footer,
            version_reader,
            dictionary_blocks: std::sync::Mutex::new(std::collections::HashMap::new()),
            block_object,
        })
    }

    pub fn segment(&self) -> &SearchSegmentRef {
        &self.footer.binding.segment
    }

    /// Object length this reader was opened over.
    pub fn file_len(&self) -> u64 {
        self.file_len
    }

    /// Whether this already-open reader is exactly what [`Self::open`] would
    /// return for `state` and `segment` now: its footer's lineage binding
    /// (generation, index, whole segment reference and version-table
    /// statistics) validates against them. Everything else `open` checks
    /// (content digest, statistics, layout) depends only on the footer and
    /// the segment reference, which the binding pins to the one it was
    /// opened for, so a cached reader that rebinds needs no re-validation.
    pub fn rebinds_to(&self, state: &SearchLsmState, segment: &SearchSegmentRef) -> bool {
        self.footer.footer_version == FOOTER_VERSION
            && state.kind == SearchLsmKind::Text
            && self.footer.binding.validate(state, segment).is_ok()
    }

    /// The decoded-block cache's handle on this object (`None` when off).
    fn block_cache(&self) -> Option<block_cache::ObjectBlocks> {
        block_cache::ObjectBlocks::for_object(self.block_object)
    }

    /// The cached decoded postings of `reference` (with positions when
    /// `keep_positions`), when the cache holds that exact block and it
    /// agrees with its directory entry.
    fn cached_postings(
        &self,
        blocks: Option<&block_cache::ObjectBlocks>,
        reference: &PostingBlockRef,
        keep_positions: bool,
    ) -> Option<Arc<PostingBlock>> {
        let postings = blocks?.postings(
            reference.wire.offset,
            reference.wire.raw_xxh3,
            keep_positions,
        )?;
        (postings.len() == reference.posting_count as usize
            && postings.first_doc() == Some(reference.first_doc)
            && postings.last_doc() == Some(reference.last_doc))
        .then_some(postings)
    }

    /// Authenticate, decompress and decode one posting block, keeping it in
    /// the decoded-block cache (3.8: with its positions too, when a phrase
    /// read them).
    fn decode_postings(
        &self,
        blocks: Option<&block_cache::ObjectBlocks>,
        compressed: &[u8],
        reference: &PostingBlockRef,
        keep_positions: bool,
    ) -> Result<(Arc<PostingBlock>, usize)> {
        let raw = decode_block(compressed, &reference.wire, "posting block")?;
        let decoded = Arc::new(decode_posting_columns(&raw, reference, keep_positions)?);
        if let Some(blocks) = blocks {
            blocks.keep_postings(reference.wire.offset, reference.wire.raw_xxh3, &decoded);
        }
        Ok((decoded, raw.capacity()))
    }

    /// Bytes a process-wide reader cache charges for this reader: the
    /// resident metadata plus its decoded-dictionary block cache at its
    /// bound (at most [`MAX_CACHED_DICTIONARY_BLOCKS`] blocks, each charged
    /// at twice its raw size for the decoded form).
    pub fn cache_weight_bytes(&self) -> usize {
        let largest_raw = self
            .footer
            .dictionary
            .iter()
            .map(|block| block.wire.raw_len as usize)
            .max()
            .unwrap_or(0);
        self.resident_metadata_bytes().saturating_add(
            largest_raw
                .saturating_mul(2)
                .saturating_mul(MAX_CACHED_DICTIONARY_BLOCKS),
        )
    }

    pub fn version_reader(&self) -> &SearchVersionTableReader {
        &self.version_reader
    }

    pub fn delta_docs(&self) -> i64 {
        self.footer.delta_docs
    }

    pub fn delta_total_len(&self) -> i64 {
        self.footer.delta_total_len
    }

    pub fn live_document_count(&self) -> u64 {
        self.footer.doc_table.row_count
    }

    /// Number of independently authenticated sparse dictionary blocks.
    ///
    /// Callers can k-way merge block-at-a-time term statistics across FT4
    /// runs without retaining a generation-wide vocabulary.
    pub fn term_delta_block_count(&self) -> usize {
        self.footer.dictionary.len()
    }

    /// Decode one independently checksummed dictionary block as signed term
    /// statistics.
    ///
    /// Opening the reader has already authenticated and bound the footer to
    /// the manifest segment. This call additionally authenticates,
    /// decompresses and structurally validates only the selected dictionary
    /// block. The returned allocation is therefore bounded by one FT4 block,
    /// never by the complete vocabulary.
    pub async fn read_term_delta_block(&self, block: usize) -> Result<Vec<TextV4TermDelta>> {
        let reference = self.footer.dictionary.get(block).ok_or_else(|| {
            Error::precondition(format!(
                "text v4 dictionary block {block} leaves the {}-block directory",
                self.footer.dictionary.len()
            ))
        })?;
        self.read_dictionary_block(reference).await.map(|entries| {
            entries
                .iter()
                .map(|entry| TextV4TermDelta {
                    term: entry.term.clone(),
                    delta_df: entry.delta_df,
                })
                .collect()
        })
    }

    pub fn supports_filter_property(&self, property: &str) -> bool {
        self.footer
            .filters
            .binary_search_by(|candidate| candidate.property.as_str().cmp(property))
            .is_ok()
    }

    pub fn resident_metadata_bytes(&self) -> usize {
        std::mem::size_of::<Self>()
            .saturating_add(
                self.footer
                    .dictionary
                    .iter()
                    .map(|block| {
                        std::mem::size_of::<DictionaryBlockRef>()
                            + block.first_term.capacity()
                            + block.last_term.capacity()
                    })
                    .sum::<usize>(),
            )
            .saturating_add(
                self.footer
                    .filters
                    .iter()
                    .map(|filter| {
                        std::mem::size_of::<FilterBlockRef>()
                            + filter.property.capacity()
                            + filter
                                .values
                                .iter()
                                .map(|value| {
                                    std::mem::size_of::<FilterValueRef>()
                                        + filter_value_resident_bytes(&value.value)
                                })
                                .sum::<usize>()
                    })
                    .sum::<usize>(),
            )
            .saturating_add(self.version_reader.resident_metadata_bytes())
    }

    /// Exact role-relative document-frequency contribution for one term.
    ///
    /// The value is an absolute, non-negative frequency for a base segment and
    /// a signed contribution for a delta segment. The historical method name
    /// remains for source compatibility.
    pub async fn term_delta_df(&self, term: &str) -> Result<i64> {
        Ok(self
            .lookup_term(term)
            .await?
            .map(|entry| entry.delta_df)
            .unwrap_or(0))
    }

    /// Expand one prefix from this segment's sparse dictionary, retaining at
    /// most `limit` lexicographically smallest terms.
    ///
    /// Multi-segment coordinators call this on every FT4 segment, merge those
    /// already-bounded sorted lists, and apply the query-wide prefix cap. The
    /// explicit limit prevents a caller from turning dictionary planning into
    /// a vocabulary scan.
    pub async fn expand_prefix_terms(&self, prefix: &str, limit: usize) -> Result<Vec<String>> {
        if limit > PREFIX_EXPANSION_LIMIT {
            return Err(Error::precondition(format!(
                "text v4 prefix expansion limit {limit} exceeds {PREFIX_EXPANSION_LIMIT}"
            )));
        }
        if limit == 0 {
            return Ok(Vec::new());
        }
        let mut terms = self.expand_prefix(prefix).await?;
        terms.truncate(limit);
        Ok(terms)
    }

    /// Exhaustive FT4 scoring with caller-supplied snapshot-wide BM25 stats.
    ///
    /// All live postings in this delta are consumed, so there is no unsafe
    /// segment-local IDF or unproven early termination.
    pub async fn search_query_exact(
        &self,
        query: &TextQuery,
        global: &TextV4GlobalStats,
        k: usize,
        groups: &[(String, Vec<SearchFilterValue>)],
    ) -> Result<TextV4SearchResult> {
        self.search_query_exact_bounded(query, global, TextResultBound::TopK(k), groups)
            .await
    }

    /// [`Self::search_query_exact`] under an explicit [`TextResultBound`].
    pub async fn search_query_exact_bounded(
        &self,
        query: &TextQuery,
        global: &TextV4GlobalStats,
        bound: TextResultBound,
        groups: &[(String, Vec<SearchFilterValue>)],
    ) -> Result<TextV4SearchResult> {
        self.search_query_exact_masked(query, global, bound, groups, None)
            .await
    }

    /// [`Self::search_query_exact_bounded`] restricted to the documents of
    /// `members` (3.6 c-v2), when given.
    async fn search_query_exact_masked(
        &self,
        query: &TextQuery,
        global: &TextV4GlobalStats,
        bound: TextResultBound,
        groups: &[(String, Vec<SearchFilterValue>)],
        members: Option<&TextV4MemberMask>,
    ) -> Result<TextV4SearchResult> {
        let k = bound.retained();
        let fail_above = bound.fail_above();
        if k == 0 || query.is_empty() || self.footer.doc_table.row_count == 0 {
            return Ok(TextV4SearchResult {
                hits: Vec::new(),
                applied_filter_groups: 0,
                postings_decoded: 0,
                posting_blocks_fetched: 0,
                posting_blocks_skipped: 0,
                block_max_pruning: false,
                block_max_fallback: None,
                peak_live_bytes: 0,
            });
        }
        validate_global_stats(global)?;
        let mut scored_terms = query
            .base_terms()
            .into_iter()
            .map(str::to_owned)
            .collect::<Vec<_>>();
        for prefix in &query.prefixes {
            scored_terms.extend(self.expand_prefix(prefix).await?);
        }
        scored_terms.sort();
        scored_terms.dedup();
        let entries = self.lookup_terms(&scored_terms).await?;
        if query
            .phrases
            .iter()
            .flatten()
            .any(|term| !entries.contains_key(term))
            || entries.is_empty()
        {
            return Ok(TextV4SearchResult {
                hits: Vec::new(),
                applied_filter_groups: 0,
                postings_decoded: 0,
                posting_blocks_fetched: 0,
                posting_blocks_skipped: 0,
                block_max_pruning: false,
                block_max_fallback: None,
                peak_live_bytes: 0,
            });
        }

        let retained_k = k.min(
            usize::try_from(self.footer.doc_table.row_count)
                .map_err(|_| Error::invariant("text v4 row count does not fit usize"))?,
        );
        let windows = equal_readahead_windows(&entries);
        let workspace_bytes = estimate_exact_search_workspace(
            &entries,
            &windows,
            groups,
            &self.footer.filters,
            retained_k,
        )?;
        let _workspace = shared_search_workspace()
            .reserve("text v4 exact search", workspace_bytes)
            .await?;
        let (allowed, applied_filter_groups, filter_peak_bytes) =
            self.load_filter_mask(groups).await?;
        let allowed = self.restrict_to_members(allowed, members)?;
        let n_docs = usize::try_from(global.document_count)
            .map_err(|_| Error::invariant("global BM25 document count does not fit usize"))?;
        let corpus_avg_len = avg_len(global.total_document_len, n_docs);
        let mut idfs = BTreeMap::new();
        for term in &scored_terms {
            let df = *global.document_frequency.get(term).ok_or_else(|| {
                Error::invariant(format!("global BM25 statistics omit query term {term:?}"))
            })?;
            if df > global.document_count {
                return Err(Error::invariant(format!(
                    "global BM25 df for {term:?} exceeds document count"
                )));
            }
            idfs.insert(
                term.clone(),
                crate::text::bm25_term_idf(
                    term,
                    n_docs,
                    usize::try_from(df)
                        .map_err(|_| Error::invariant("global BM25 df does not fit usize"))?,
                ),
            );
        }

        let mut cursors = entries
            .into_iter()
            .zip(windows)
            .map(|((term, entry), readahead_bytes)| {
                let idf = *idfs
                    .get(&term)
                    .ok_or_else(|| Error::invariant("text v4 IDF cache lost a term"))?;
                let keep_positions = query.phrases.iter().flatten().any(|word| *word == term);
                Ok(PostingCursor {
                    term,
                    idf,
                    blocks: entry.blocks,
                    block_upper_bounds: Vec::new(),
                    next_block: 0,
                    postings: empty_postings(),
                    keep_positions,
                    prefetched: VecDeque::new(),
                    prefetched_bytes: 0,
                    readahead_bytes,
                    next_posting: 0,
                    skip_through: None,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        drop(idfs);
        drop(scored_terms);
        let mut postings_decoded = 0usize;
        let mut posting_blocks_fetched = 0usize;
        let mask_bytes = allowed.as_ref().map(QueryMask::resident_bytes).unwrap_or(0);
        let mut peak_live_bytes = filter_peak_bytes.max(mask_bytes);
        let initial_cursors = (0..cursors.len()).collect::<Vec<_>>();
        let transient = self
            .load_next_cursor_blocks(
                &mut cursors,
                &initial_cursors,
                Refill::Off,
                &mut postings_decoded,
                &mut posting_blocks_fetched,
            )
            .await?;
        peak_live_bytes = peak_live_bytes.max(
            cursor_live_bytes(&cursors)
                .saturating_add(mask_bytes)
                .saturating_add(
                    initial_cursors
                        .capacity()
                        .saturating_mul(std::mem::size_of::<usize>()),
                )
                .saturating_add(transient),
        );
        drop(initial_cursors);

        // Exact OR across scored terms. One heap head per cursor replaces the
        // O(terms) minimum scan at every candidate; phrase terms impose their
        // exact positional AND below. We deliberately do not apply block-max
        // skipping because FT4 has no cross-term upper bound proof yet.
        let mut merge_heap = BinaryHeap::with_capacity(cursors.len());
        for (cursor, state) in cursors.iter().enumerate() {
            if let Some(posting) = state.current() {
                merge_heap.push(CursorHead {
                    doc: posting.doc,
                    cursor,
                });
            }
        }
        let mut matched_cursors = Vec::with_capacity(cursors.len());
        let mut top_k = BinaryHeap::with_capacity(retained_k.saturating_add(1));
        let mut documents_evaluated = 0usize;
        peak_live_bytes = peak_live_bytes.max(exact_query_live_bytes(
            &cursors,
            allowed.as_ref(),
            &merge_heap,
            &matched_cursors,
            &top_k,
        ));

        while let Some(head) = merge_heap.pop() {
            documents_evaluated = documents_evaluated.saturating_add(1);
            if documents_evaluated & (crate::cancel::CHECK_STRIDE - 1) == 0 {
                crate::cancel::check()?;
                // Hand the thread back now and then: a hybrid search polls its
                // other leg in the same task, and its reads would otherwise
                // wait out this whole scoring loop.
                if documents_evaluated & (SCORING_YIELD_STRIDE - 1) == 0 {
                    tokio::task::yield_now().await;
                }
            }
            let doc = head.doc;
            matched_cursors.clear();
            matched_cursors.push(head.cursor);
            while merge_heap.peek().is_some_and(|head| head.doc == doc) {
                matched_cursors.push(
                    merge_heap
                        .pop()
                        .expect("peeked exact text merge head")
                        .cursor,
                );
            }
            debug_assert!(
                matched_cursors.windows(2).all(|pair| pair[0] < pair[1]),
                "equal-doc cursor heads must retain lexical term order"
            );
            if allowed.as_ref().is_some_and(|mask| !mask.contains(doc))
                || !phrases_match_cursors(doc, &query.phrases, &cursors)
            {
                // Every cursor positioned at this candidate must advance even
                // when a native filter or phrase rejects it.
            } else {
                let mut score = 0.0f64;
                for &cursor_index in &matched_cursors {
                    let cursor = &cursors[cursor_index];
                    let posting = cursor
                        .current()
                        .expect("merge heap head must name a current posting");
                    debug_assert_eq!(posting.doc, doc);
                    score += bm25_term_score(
                        cursor.idf,
                        posting.tf,
                        posting.doc_len as usize,
                        corpus_avg_len,
                    );
                }
                if score > 0.0 && score.is_finite() {
                    top_k.push(RankedOrdinal { doc, score });
                    if top_k.len() > retained_k {
                        top_k.pop();
                    }
                    if fail_above.is_some_and(|cap| top_k.len() > cap) {
                        return Err(unbounded_result_limit(top_k.len()));
                    }
                };
            }

            let mut next_blocks = Vec::new();
            for &cursor_index in &matched_cursors {
                let next_doc = {
                    let cursor = &mut cursors[cursor_index];
                    cursor.next_posting += 1;
                    if cursor.next_posting == cursor.postings.len() {
                        next_blocks.push(cursor_index);
                        None
                    } else {
                        cursor.current().map(|posting| posting.doc)
                    }
                };
                if let Some(doc) = next_doc {
                    merge_heap.push(CursorHead {
                        doc,
                        cursor: cursor_index,
                    });
                }
            }
            let transient = self
                .load_next_cursor_blocks(
                    &mut cursors,
                    &next_blocks,
                    Refill::Off,
                    &mut postings_decoded,
                    &mut posting_blocks_fetched,
                )
                .await?;
            for &cursor_index in &next_blocks {
                if let Some(posting) = cursors[cursor_index].current() {
                    merge_heap.push(CursorHead {
                        doc: posting.doc,
                        cursor: cursor_index,
                    });
                }
            }
            peak_live_bytes = peak_live_bytes.max(
                exact_query_live_bytes(
                    &cursors,
                    allowed.as_ref(),
                    &merge_heap,
                    &matched_cursors,
                    &top_k,
                )
                .saturating_add(
                    next_blocks
                        .capacity()
                        .saturating_mul(std::mem::size_of::<usize>()),
                )
                .saturating_add(transient),
            );
        }
        drop(cursors);
        drop(allowed);
        drop(merge_heap);
        drop(matched_cursors);

        let mut ranked = top_k.into_iter().collect::<Vec<_>>();
        ranked.sort_by(|left, right| {
            right
                .score
                .total_cmp(&left.score)
                .then_with(|| left.doc.cmp(&right.doc))
        });
        peak_live_bytes = peak_live_bytes.max(estimated_text_result_bytes(ranked.len()));
        let records = self
            .read_doc_records(&ranked.iter().map(|value| value.doc).collect::<Vec<_>>())
            .await?;
        let hits = ranked
            .into_iter()
            .zip(records)
            .map(|(ranked, record)| TextV4Hit {
                node_id: record.node_id,
                lsn: record.lsn,
                payload_fingerprint: record.payload_fingerprint,
                score: ranked.score,
            })
            .collect();
        if peak_live_bytes > workspace_bytes {
            workspace_model_exceeded("exact", peak_live_bytes, workspace_bytes)?;
        }
        Ok(TextV4SearchResult {
            hits,
            applied_filter_groups,
            postings_decoded,
            posting_blocks_fetched,
            posting_blocks_skipped: 0,
            block_max_pruning: false,
            block_max_fallback: None,
            peak_live_bytes,
        })
    }

    /// Exact top-k scorer for one authoritative FT4 base.
    ///
    /// Posting-block metadata provides conservative BM25 upper bounds. A
    /// block is skipped only when the upward-rounded sum is strictly below
    /// the current worst retained score; equality is never pruned because a
    /// lower document ordinal can win the deterministic tie-break. Any
    /// numerically unsafe bound selects the exhaustive scorer before pruning.
    pub async fn search_query_base_block_max_exact(
        &self,
        query: &TextQuery,
        global: &TextV4GlobalStats,
        k: usize,
        groups: &[(String, Vec<SearchFilterValue>)],
    ) -> Result<TextV4SearchResult> {
        self.search_query_base_block_max_bounded(query, global, TextResultBound::TopK(k), groups)
            .await
    }

    /// [`Self::search_query_base_block_max_exact`] under an explicit
    /// [`TextResultBound`]. With [`TextResultBound::AllUpTo`] nothing can be
    /// pruned before the cap is exceeded, so the scorer runs the plain
    /// block-at-a-time merge and fails on the first hit past the cap.
    pub async fn search_query_base_block_max_bounded(
        &self,
        query: &TextQuery,
        global: &TextV4GlobalStats,
        bound: TextResultBound,
        groups: &[(String, Vec<SearchFilterValue>)],
    ) -> Result<TextV4SearchResult> {
        self.search_query_base_block_max_members(query, global, bound, groups, None)
            .await
    }

    /// [`Self::search_query_base_block_max_bounded`] restricted to the
    /// documents of `members` (3.6 c-v2): the exact top-k among them, with
    /// the same scores, from the same postings.
    pub async fn search_query_base_block_max_members(
        &self,
        query: &TextQuery,
        global: &TextV4GlobalStats,
        bound: TextResultBound,
        groups: &[(String, Vec<SearchFilterValue>)],
        members: Option<&TextV4MemberMask>,
    ) -> Result<TextV4SearchResult> {
        if !self.is_authoritative_base_for(global) {
            return self
                .search_query_exact_with_block_max_fallback(
                    query,
                    global,
                    bound,
                    groups,
                    members,
                    "non_authoritative_base",
                )
                .await;
        }
        self.search_query_segment_block_max_bounded(query, global, bound, groups, members)
            .await
    }

    /// Exact local top-k of any FT4 segment (base or delta) under the
    /// generation's reconciled `global` statistics, pruned by block-max /
    /// MaxScore like [`Self::search_query_base_block_max_exact`].
    ///
    /// The bounds need only the global IDF and average length plus this
    /// segment's own block metadata, and a delta's postings cover only its
    /// live payloads (suppressions carry none), so the result equals
    /// [`Self::search_query_exact`] on the same arguments; reconciling
    /// several segments' results stays the caller's job, exactly as for the
    /// exhaustive scorer.
    pub async fn search_query_segment_block_max_exact(
        &self,
        query: &TextQuery,
        global: &TextV4GlobalStats,
        k: usize,
        groups: &[(String, Vec<SearchFilterValue>)],
    ) -> Result<TextV4SearchResult> {
        self.search_query_segment_block_max_bounded(
            query,
            global,
            TextResultBound::TopK(k),
            groups,
            None,
        )
        .await
    }

    /// [`Self::search_query_segment_block_max_exact`] restricted to the
    /// documents of `members` (3.6 c-v2).
    pub async fn search_query_segment_block_max_members(
        &self,
        query: &TextQuery,
        global: &TextV4GlobalStats,
        k: usize,
        groups: &[(String, Vec<SearchFilterValue>)],
        members: Option<&TextV4MemberMask>,
    ) -> Result<TextV4SearchResult> {
        self.search_query_segment_block_max_bounded(
            query,
            global,
            TextResultBound::TopK(k),
            groups,
            members,
        )
        .await
    }

    /// [`Self::search_query_segment_block_max_exact`] under an explicit
    /// [`TextResultBound`]. `AllUpTo` is only exact on a segment whose hits
    /// are the final answer (an authoritative single base): a segment of a
    /// larger generation still needs reconciliation.
    async fn search_query_segment_block_max_bounded(
        &self,
        query: &TextQuery,
        global: &TextV4GlobalStats,
        bound: TextResultBound,
        groups: &[(String, Vec<SearchFilterValue>)],
        members: Option<&TextV4MemberMask>,
    ) -> Result<TextV4SearchResult> {
        let k = bound.retained();
        let fail_above = bound.fail_above();
        if k == 0 || query.is_empty() || self.footer.doc_table.row_count == 0 {
            return Ok(TextV4SearchResult {
                hits: Vec::new(),
                applied_filter_groups: 0,
                postings_decoded: 0,
                posting_blocks_fetched: 0,
                posting_blocks_skipped: 0,
                block_max_pruning: true,
                block_max_fallback: None,
                peak_live_bytes: 0,
            });
        }
        validate_global_stats(global)?;
        let mut scored_terms = query
            .base_terms()
            .into_iter()
            .map(str::to_owned)
            .collect::<Vec<_>>();
        for prefix in &query.prefixes {
            scored_terms.extend(self.expand_prefix(prefix).await?);
        }
        scored_terms.sort();
        scored_terms.dedup();
        let entries = self.lookup_terms(&scored_terms).await?;
        if query
            .phrases
            .iter()
            .flatten()
            .any(|term| !entries.contains_key(term))
            || entries.is_empty()
        {
            return Ok(TextV4SearchResult {
                hits: Vec::new(),
                applied_filter_groups: 0,
                postings_decoded: 0,
                posting_blocks_fetched: 0,
                posting_blocks_skipped: 0,
                block_max_pruning: true,
                block_max_fallback: None,
                peak_live_bytes: 0,
            });
        }

        let retained_k = k.min(
            usize::try_from(self.footer.doc_table.row_count)
                .map_err(|_| Error::invariant("text v4 row count does not fit usize"))?,
        );
        let windows = posting_readahead_windows(&entries);
        let workspace_bytes = estimate_exact_search_workspace(
            &entries,
            &windows,
            groups,
            &self.footer.filters,
            retained_k,
        )?;
        let n_docs = usize::try_from(global.document_count)
            .map_err(|_| Error::invariant("global BM25 document count does not fit usize"))?;
        let corpus_avg_len = avg_len(global.total_document_len, n_docs);
        let mut idfs = BTreeMap::new();
        for term in &scored_terms {
            let df = *global.document_frequency.get(term).ok_or_else(|| {
                Error::invariant(format!("global BM25 statistics omit query term {term:?}"))
            })?;
            if df > global.document_count {
                return Err(Error::invariant(format!(
                    "global BM25 df for {term:?} exceeds document count"
                )));
            }
            idfs.insert(
                term.clone(),
                crate::text::bm25_term_idf(
                    term,
                    n_docs,
                    usize::try_from(df)
                        .map_err(|_| Error::invariant("global BM25 df does not fit usize"))?,
                ),
            );
        }

        let mut unsafe_bounds = false;
        let mut cursors = entries
            .into_iter()
            .zip(windows)
            .map(|((term, entry), readahead_bytes)| {
                let idf = *idfs
                    .get(&term)
                    .ok_or_else(|| Error::invariant("text v4 IDF cache lost a term"))?;
                let block_upper_bounds = entry
                    .blocks
                    .iter()
                    .map(|block| {
                        let bound = conservative_block_upper_bound(idf, block, corpus_avg_len);
                        unsafe_bounds |= bound.is_none();
                        bound.unwrap_or(0.0)
                    })
                    .collect::<Vec<_>>();
                unsafe_bounds |= block_upper_bounds.is_empty();
                let keep_positions = query.phrases.iter().flatten().any(|word| *word == term);
                Ok(PostingCursor {
                    term,
                    idf,
                    blocks: entry.blocks,
                    block_upper_bounds,
                    next_block: 0,
                    postings: empty_postings(),
                    keep_positions,
                    prefetched: VecDeque::new(),
                    prefetched_bytes: 0,
                    readahead_bytes,
                    next_posting: 0,
                    skip_through: None,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let maximum_query_bound =
            conservative_upper_bound_sum(cursors.iter().filter_map(|cursor| {
                cursor
                    .block_upper_bounds
                    .iter()
                    .max_by(|left, right| left.total_cmp(right))
            }));
        unsafe_bounds |= maximum_query_bound.is_none();
        drop(idfs);
        drop(scored_terms);
        if unsafe_bounds {
            return self
                .search_query_exact_with_block_max_fallback(
                    query,
                    global,
                    bound,
                    groups,
                    members,
                    "unsafe_block_bound",
                )
                .await;
        }

        // MaxScore needs no positions. An unbounded scan can prune nothing
        // before it fails, so MaxScore's bookkeeping would only cost.
        let use_maxscore = query.phrases.is_empty()
            && fail_above.is_none()
            && cursors.len() > 1
            && cursors.len() <= maxscore_max_terms()
            && maxscore_enabled();
        let workspace_capacity = shared_search_workspace().capacity_bytes();
        let maxscore_budget = MaxScoreBudget::new(cursors.len(), workspace_capacity);
        // The window scorer walks every list of a multi-term query to its
        // end (block-max pruning rarely skips with many terms): refuse what
        // it cannot finish, before reading anything.
        let walk_bytes = cursors
            .iter()
            .map(|cursor| posting_list_bytes(&cursor.blocks))
            .fold(0u64, u64::saturating_add);
        if !use_maxscore && cursors.len() > 1 {
            #[cfg(test)]
            let walk_limit = test_knobs::get()
                .walk_limit
                .or_else(crate::text::search_text_max_walk_bytes);
            #[cfg(not(test))]
            let walk_limit = crate::text::search_text_max_walk_bytes();
            if let Some(limit) = walk_limit {
                if walk_bytes > limit {
                    return Err(Error::SearchQueryTooExpensive {
                        index_kind: "full-text",
                        measure: "posting_bytes",
                        value: walk_bytes,
                        limit,
                        setting: crate::text::SEARCH_TEXT_MAX_WALK_BYTES_ENV,
                        detail: format!(
                            "{} terms whose {walk_bytes} posting bytes in one index segment \
                             must all be read{}",
                            cursors.len(),
                            if query.phrases.is_empty() {
                                ""
                            } else {
                                " (a phrase query)"
                            }
                        ),
                    });
                }
            }
        }
        // 3.8: MaxScore scores its essential terms window by window (see
        // `run_maxscore_windows`); `NAMIDB_TEXT_BULK_SCORER=0` keeps 3.7's
        // document-at-a-time merge.
        let bulk = use_maxscore && bulk_scorer_enabled();
        // 3.8: what the search cannot do without is reserved fairly (it
        // waits for it up to the deadline); its read-ahead (the MaxScore
        // fetch rounds beyond their smallest size and the first posting
        // round) only from workspace that is free now. A trimmed grant
        // makes the rounds smaller, never the results different.
        let smallest_budget = maxscore_budget.smallest();
        let (required_bytes, fetch_readahead) = if use_maxscore {
            let smallest = maxscore_workspace_bytes(&cursors, smallest_budget);
            (
                workspace_bytes
                    .saturating_add(smallest)
                    .saturating_add(if bulk { bulk_window_bytes(&cursors) } else { 0 }),
                maxscore_workspace_bytes(&cursors, maxscore_budget).saturating_sub(smallest),
            )
        } else {
            (workspace_bytes, 0)
        };
        // The window scorer walks every list of a multi-term query: when the
        // whole query fits its prefetch budget, all of it comes in the first
        // round. A single term keeps the lazy reads, which its block-max
        // pruning skips well.
        let whole_query_budget = if use_maxscore || cursors.len() < 2 {
            0
        } else {
            query_prefetch_bytes(workspace_capacity)
        };
        let head_budget = first_round_bytes(workspace_capacity, cursors.len());
        let first_round = plan_first_posting_round(&cursors, whole_query_budget, head_budget)?;
        let wanted_readahead = fetch_readahead.saturating_add(first_round.bytes);
        let (_workspace, held_bytes) = shared_search_workspace()
            .reserve_with_readahead(
                "text v4 base block-max search",
                required_bytes,
                required_bytes.saturating_add(wanted_readahead),
            )
            .await?;
        let granted_readahead = held_bytes.saturating_sub(required_bytes);
        #[cfg(test)]
        let granted_readahead = test_knobs::get()
            .readahead_grant
            .map_or(granted_readahead, |cap| granted_readahead.min(cap));
        let (maxscore_budget, first_round) = if granted_readahead >= wanted_readahead {
            (maxscore_budget, first_round)
        } else {
            // Split what was granted in proportion to what each part asked.
            let fetch_granted = usize::try_from(
                u128::try_from(granted_readahead).unwrap_or(u128::MAX)
                    * u128::try_from(fetch_readahead).unwrap_or(u128::MAX)
                    / u128::try_from(wanted_readahead.max(1)).unwrap_or(u128::MAX),
            )
            .unwrap_or(usize::MAX)
            .min(fetch_readahead);
            let first_granted =
                u64::try_from(granted_readahead.saturating_sub(fetch_granted)).unwrap_or(u64::MAX);
            (
                smallest_budget.with_fetch_round_bytes(
                    smallest_budget
                        .fetch_round_bytes
                        .saturating_add(fetch_granted)
                        .min(maxscore_budget.fetch_round_bytes),
                ),
                plan_first_posting_round(
                    &cursors,
                    whole_query_budget.min(first_granted),
                    head_budget.min(first_granted),
                )?,
            )
        };
        // The modeled peak is checked against what the search planned
        // within (at most what it holds).
        let workspace_bytes = required_bytes.saturating_add(granted_readahead);
        self.read_first_posting_round(&mut cursors, first_round)
            .await?;
        let (allowed, applied_filter_groups, filter_peak_bytes) =
            self.load_filter_mask(groups).await?;
        let allowed = self.restrict_to_members(allowed, members)?;
        let mask_bytes = allowed.as_ref().map(QueryMask::resident_bytes).unwrap_or(0);
        let mut peak_live_bytes = filter_peak_bytes.max(mask_bytes);
        let mut postings_decoded = 0usize;
        let mut posting_blocks_fetched = 0usize;
        let mut posting_blocks_skipped = 0usize;
        let mut merge_heap = BinaryHeap::with_capacity(cursors.len());
        let mut matched_cursors = Vec::with_capacity(cursors.len());
        let mut top_k = BinaryHeap::with_capacity(retained_k.saturating_add(1));
        let mut documents_evaluated = 0usize;
        let mut pruning_dirty = true;

        if bulk {
            let maxscore_peak = self
                .run_maxscore_windows(
                    &mut cursors,
                    allowed.as_ref(),
                    retained_k,
                    corpus_avg_len,
                    maxscore_budget,
                    &mut top_k,
                    &mut postings_decoded,
                    &mut posting_blocks_fetched,
                    &mut posting_blocks_skipped,
                )
                .await?;
            peak_live_bytes = peak_live_bytes.max(maxscore_peak.saturating_add(mask_bytes));
        } else if use_maxscore {
            let maxscore_peak = self
                .run_maxscore(
                    &mut cursors,
                    allowed.as_ref(),
                    retained_k,
                    corpus_avg_len,
                    maxscore_budget,
                    &mut top_k,
                    &mut postings_decoded,
                    &mut posting_blocks_fetched,
                    &mut posting_blocks_skipped,
                )
                .await?;
            peak_live_bytes = peak_live_bytes.max(maxscore_peak.saturating_add(mask_bytes));
        } else {
            let mut frontier = UnloadedFrontier::default();
            // Loads left before a store round may top up the other cursors
            // again: blocks the planner skips are dropped unread, so read-ahead
            // beyond the due cursors pauses while pruning is skipping.
            let mut refill_hold = 0usize;
            // The cursors' modeled bytes as of the last load. Between loads
            // they only shrink (cursors drop blocks), so this bounds them
            // without a pass over every cursor per scored document.
            let mut cursor_bytes = cursor_live_bytes(&cursors);
            let mut postings_scored = 0u64;
            // A document scores only when it holds every phrase term, so the
            // walk jumps past documents that lack one: the cursors that read
            // positions are the phrase terms.
            let phrase_cursors = cursors
                .iter()
                .enumerate()
                .filter(|(_, cursor)| cursor.keep_positions)
                .map(|(index, _)| index)
                .collect::<Vec<_>>();
            #[cfg(test)]
            let phrase_cursors = if test_knobs::get().phrase_skip_off {
                Vec::new()
            } else {
                phrase_cursors
            };
            loop {
                if !phrase_cursors.is_empty() {
                    let skipped_before = posting_blocks_skipped;
                    match skip_to_phrase_candidates(
                        &mut cursors,
                        &phrase_cursors,
                        &mut posting_blocks_skipped,
                    )? {
                        PhraseSkip::Exhausted => break,
                        PhraseSkip::Skipped => {
                            rebuild_cursor_heap(&cursors, &mut merge_heap);
                            frontier.invalidate();
                            if posting_blocks_skipped > skipped_before {
                                refill_hold = WINDOW_REFILL_HOLD_LOADS;
                            }
                            pruning_dirty = true;
                            continue;
                        }
                        PhraseSkip::Stay => {}
                    }
                }
                if top_k.len() == retained_k && pruning_dirty {
                    if try_prune_block_window(&mut cursors, &top_k, &mut posting_blocks_skipped)? {
                        rebuild_cursor_heap(&cursors, &mut merge_heap);
                        frontier.invalidate();
                        refill_hold = WINDOW_REFILL_HOLD_LOADS;
                        pruning_dirty = true;
                        continue;
                    }
                    pruning_dirty = false;
                }

                let (transient, loaded_blocks) = self
                    .load_block_max_heads(
                        &mut cursors,
                        None,
                        &mut merge_heap,
                        &mut frontier,
                        refill_hold == 0,
                        &mut postings_decoded,
                        &mut posting_blocks_fetched,
                    )
                    .await?;
                if loaded_blocks {
                    refill_hold = refill_hold.saturating_sub(1);
                    cursor_bytes = cursor_live_bytes(&cursors);
                    pruning_dirty = true;
                    peak_live_bytes = peak_live_bytes.max(
                        exact_query_live_bytes(
                            &cursors,
                            allowed.as_ref(),
                            &merge_heap,
                            &matched_cursors,
                            &top_k,
                        )
                        .saturating_add(transient),
                    );
                    if top_k.len() == retained_k {
                        continue;
                    }
                }
                let Some(head) = merge_heap.pop() else {
                    break;
                };
                documents_evaluated = documents_evaluated.saturating_add(1);
                if documents_evaluated & (crate::cancel::CHECK_STRIDE - 1) == 0 {
                    crate::cancel::check()?;
                    // Hand the thread back now and then: a hybrid search polls its
                    // other leg in the same task, and its reads would otherwise
                    // wait out this whole scoring loop.
                    if documents_evaluated & (SCORING_YIELD_STRIDE - 1) == 0 {
                        tokio::task::yield_now().await;
                    }
                }
                let doc = head.doc;
                matched_cursors.clear();
                matched_cursors.push(head.cursor);
                while merge_heap.peek().is_some_and(|head| head.doc == doc) {
                    matched_cursors.push(
                        merge_heap
                            .pop()
                            .expect("peeked block-max text merge head")
                            .cursor,
                    );
                }
                debug_assert!(
                    matched_cursors.windows(2).all(|pair| pair[0] < pair[1]),
                    "equal-doc block-max cursor heads must retain lexical term order"
                );
                postings_scored += matched_cursors.len() as u64;
                let previous_threshold = top_k.peek().map(|ranked| ranked.score.to_bits());
                if allowed.as_ref().is_some_and(|mask| !mask.contains(doc))
                    || !phrases_match_cursors(doc, &query.phrases, &cursors)
                {
                    // Native filters and phrases can only remove candidates, so
                    // the unfiltered block upper bound remains conservative.
                } else {
                    let mut score = 0.0f64;
                    for &cursor_index in &matched_cursors {
                        let cursor = &cursors[cursor_index];
                        let posting = cursor
                            .current()
                            .expect("block-max heap head must name a current posting");
                        debug_assert_eq!(posting.doc, doc);
                        score += bm25_term_score(
                            cursor.idf,
                            posting.tf,
                            posting.doc_len as usize,
                            corpus_avg_len,
                        );
                    }
                    if score > 0.0 && score.is_finite() {
                        top_k.push(RankedOrdinal { doc, score });
                        if top_k.len() > retained_k {
                            top_k.pop();
                        }
                        if fail_above.is_some_and(|cap| top_k.len() > cap) {
                            return Err(unbounded_result_limit(top_k.len()));
                        }
                    }
                }

                let mut crossed_block_boundary = false;
                for &cursor_index in &matched_cursors {
                    let cursor = &mut cursors[cursor_index];
                    cursor.next_posting += 1;
                    if cursor.next_posting == cursor.postings.len() {
                        cursor.clear_postings();
                        cursor.next_posting = 0;
                        crossed_block_boundary = true;
                        frontier.unloaded(cursor.potential_doc());
                    } else if let Some(posting) = cursor.current() {
                        merge_heap.push(CursorHead {
                            doc: posting.doc,
                            cursor: cursor_index,
                        });
                    }
                }
                let threshold_changed =
                    previous_threshold != top_k.peek().map(|ranked| ranked.score.to_bits());
                pruning_dirty |= crossed_block_boundary || threshold_changed;
                peak_live_bytes = peak_live_bytes.max(query_live_bytes(
                    cursor_bytes,
                    allowed.as_ref(),
                    &merge_heap,
                    &matched_cursors,
                    &top_k,
                ));
            }
            note_postings_scored(postings_scored);
        }
        drop(cursors);
        drop(allowed);
        drop(merge_heap);
        drop(matched_cursors);

        let mut ranked = top_k.into_iter().collect::<Vec<_>>();
        ranked.sort_by(|left, right| {
            right
                .score
                .total_cmp(&left.score)
                .then_with(|| left.doc.cmp(&right.doc))
        });
        peak_live_bytes = peak_live_bytes.max(estimated_text_result_bytes(ranked.len()));
        let records = self
            .read_doc_records(&ranked.iter().map(|value| value.doc).collect::<Vec<_>>())
            .await?;
        let hits = ranked
            .into_iter()
            .zip(records)
            .map(|(ranked, record)| TextV4Hit {
                node_id: record.node_id,
                lsn: record.lsn,
                payload_fingerprint: record.payload_fingerprint,
                score: ranked.score,
            })
            .collect();
        if peak_live_bytes > workspace_bytes {
            workspace_model_exceeded("block-max", peak_live_bytes, workspace_bytes)?;
        }
        Ok(TextV4SearchResult {
            hits,
            applied_filter_groups,
            postings_decoded,
            posting_blocks_fetched,
            posting_blocks_skipped,
            block_max_pruning: true,
            block_max_fallback: None,
            peak_live_bytes,
        })
    }

    /// Whether this segment alone holds the corpus `global` describes: the
    /// base, or the generation's first delta (relative to the empty corpus at
    /// event 0, so its relative statistics are absolute). The Search-LSM
    /// coordinator proves that no other segment or unproven event exists
    /// before it selects this path.
    fn is_authoritative_base_for(&self, global: &TextV4GlobalStats) -> bool {
        let segment = self.segment();
        let (documents, total_len) = match (segment.role, segment.stats) {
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
            ) if segment
                .event_ranges
                .first()
                .is_some_and(|range| range.start == 0) =>
            {
                match (u64::try_from(documents), u64::try_from(total_len)) {
                    (Ok(documents), Ok(total_len)) => (documents, total_len),
                    _ => return false,
                }
            }
            _ => return false,
        };
        segment.suppress_count == 0
            && segment.mutation_count == segment.live_payload_count
            && segment.live_payload_count == documents
            && documents == global.document_count
            && documents == self.footer.doc_table.row_count
            && total_len == global.total_document_len
            && u64::try_from(self.footer.delta_docs).ok() == Some(documents)
            && u64::try_from(self.footer.delta_total_len).ok() == Some(total_len)
    }

    async fn search_query_exact_with_block_max_fallback(
        &self,
        query: &TextQuery,
        global: &TextV4GlobalStats,
        bound: TextResultBound,
        groups: &[(String, Vec<SearchFilterValue>)],
        members: Option<&TextV4MemberMask>,
        reason: &'static str,
    ) -> Result<TextV4SearchResult> {
        let mut result = self
            .search_query_exact_masked(query, global, bound, groups, members)
            .await?;
        result.block_max_fallback = Some(reason);
        Ok(result)
    }

    /// Exact top-k by MaxScore over the block-max metadata.
    ///
    /// Terms are ordered by their largest block upper bound. Once the top-k
    /// threshold exceeds the summed bounds of the lowest-bound terms, those
    /// terms become non-essential: their posting lists are no longer walked,
    /// because a document that only they match cannot enter the top k. A
    /// document an essential term matches is scored from the non-essential
    /// lists only if its essential score plus the bounds of the non-essential
    /// blocks covering it can still beat the threshold, and those blocks are
    /// fetched for a batch of such documents in one store round. On text
    /// where most query terms are common, the common terms' long posting
    /// lists are mostly never read.
    ///
    /// Scores are summed in lexical term order, exactly like the other
    /// scorers, so results and scores are identical to theirs.
    #[allow(clippy::too_many_arguments)]
    async fn run_maxscore(
        &self,
        cursors: &mut [PostingCursor],
        allowed: Option<&QueryMask>,
        retained_k: usize,
        corpus_avg_len: f64,
        budget: MaxScoreBudget,
        top_k: &mut BinaryHeap<RankedOrdinal>,
        postings_decoded: &mut usize,
        posting_blocks_fetched: &mut usize,
        posting_blocks_skipped: &mut usize,
    ) -> Result<usize> {
        let terms = cursors.len();
        let term_bounds = cursors
            .iter()
            .map(|cursor| {
                cursor
                    .block_upper_bounds
                    .iter()
                    .copied()
                    .fold(0.0f64, f64::max)
            })
            .collect::<Vec<_>>();
        let mut order = (0..terms).collect::<Vec<_>>();
        order.sort_by(|left, right| {
            term_bounds[*left]
                .total_cmp(&term_bounds[*right])
                .then_with(|| left.cmp(right))
        });
        let mut essential = vec![true; terms];
        // The partition generation each term left the essential set in
        // (`u32::MAX` while it is essential). A candidate queued in
        // generation `g` knows exactly the terms that were essential then:
        // those whose entry is above `g` (3.8: replaces a 64-bit mask, which
        // limited MaxScore to 64 terms).
        let mut non_essential_since = vec![u32::MAX; terms];
        let mut generation = 0u32;
        let mut non_essential = 0usize;
        let mut queue_hints = vec![0usize; terms];
        let mut state = MaxScoreState {
            fetch_hints: vec![0usize; terms],
            cache: BTreeMap::new(),
            cache_bytes: 0,
            peak_bytes: 0,
            blocks_fetched: 0,
        };
        let mut merge_heap = BinaryHeap::with_capacity(terms);
        let mut pending: Vec<MaxScoreCandidate> = Vec::new();
        let mut fetch_limit = MAXSCORE_FETCH_BLOCKS;
        let mut matched = Vec::with_capacity(terms);
        // The current document's known term frequencies; copied into a
        // pending candidate only when it is queued.
        let mut scratch_tfs: Vec<(usize, u32)> = Vec::with_capacity(terms);
        // The known term frequencies of every queued candidate, back to back.
        let mut pending_tfs: Vec<(usize, u32)> = Vec::new();
        let mut documents_evaluated = 0usize;
        let mut frontier = UnloadedFrontier::default();
        let mut partition_dirty = true;
        let mut peak_bytes = 0usize;
        // The modeled live bytes grow only when blocks load, the pending
        // queue reallocates or the batch cache changes; between those the
        // maximum cannot move, so it is evaluated only then.
        let mut modeled_inputs: Option<(usize, usize, usize)> = None;
        let mut postings_scored = 0u64;

        loop {
            if partition_dirty && top_k.len() == retained_k {
                partition_dirty = false;
                let theta = top_k.peek().map(|ranked| ranked.score).unwrap_or(0.0);
                let mut moved = false;
                let next_generation = generation
                    .checked_add(1)
                    .filter(|next| *next < u32::MAX)
                    .ok_or_else(|| Error::invariant("text v4 MaxScore generation overflows"))?;
                while non_essential < terms {
                    let bound = conservative_upper_bound_sum(
                        order[..=non_essential]
                            .iter()
                            .map(|term| &term_bounds[*term]),
                    )
                    .ok_or_else(|| Error::invariant("text v4 MaxScore bound became non-finite"))?;
                    if maxscore_margin(bound) >= theta {
                        break;
                    }
                    let term = order[non_essential];
                    essential[term] = false;
                    non_essential_since[term] = next_generation;
                    non_essential += 1;
                    moved = true;
                    // Lookups read non-essential blocks through the batch
                    // cache; the walking state is released.
                    let cursor = &mut cursors[term];
                    cursor.clear_postings();
                    cursor.next_posting = 0;
                    cursor.skip_through = None;
                    cursor.clear_prefetched();
                }
                if non_essential == terms {
                    break;
                }
                if moved {
                    generation = next_generation;
                    frontier.invalidate();
                    merge_heap.clear();
                    for (index, cursor) in cursors.iter().enumerate() {
                        if essential[index] {
                            if let Some(posting) = cursor.current() {
                                merge_heap.push(CursorHead {
                                    doc: posting.doc,
                                    cursor: index,
                                });
                            }
                        }
                    }
                }
            }

            let (transient, loaded) = self
                .load_block_max_heads(
                    cursors,
                    Some(&essential),
                    &mut merge_heap,
                    &mut frontier,
                    true,
                    postings_decoded,
                    posting_blocks_fetched,
                )
                .await?;
            let inputs = (
                pending.capacity(),
                pending_tfs.capacity(),
                state.cache_bytes,
            );
            if loaded || modeled_inputs != Some(inputs) {
                modeled_inputs = Some(inputs);
                peak_bytes = peak_bytes.max(
                    cursor_live_bytes(cursors)
                        .saturating_add(transient)
                        .saturating_add(state.cache_bytes)
                        .saturating_add(maxscore_pending_bytes(&pending, &pending_tfs)),
                );
            }
            let Some(head) = merge_heap.pop() else {
                break;
            };
            documents_evaluated = documents_evaluated.saturating_add(1);
            if documents_evaluated & (crate::cancel::CHECK_STRIDE - 1) == 0 {
                crate::cancel::check()?;
                // Hand the thread back now and then: a hybrid search polls its
                // other leg in the same task, and its reads would otherwise
                // wait out this whole scoring loop.
                if documents_evaluated & (SCORING_YIELD_STRIDE - 1) == 0 {
                    tokio::task::yield_now().await;
                }
            }
            let doc = head.doc;
            matched.clear();
            matched.push(head.cursor);
            while merge_heap.peek().is_some_and(|head| head.doc == doc) {
                matched.push(merge_heap.pop().expect("peeked MaxScore head").cursor);
            }
            matched.sort_unstable();
            postings_scored += matched.len() as u64;
            let doc_len = cursors[matched[0]]
                .current()
                .ok_or_else(|| Error::invariant("text v4 MaxScore head lost its posting"))?
                .doc_len;
            scratch_tfs.clear();
            for &index in &matched {
                let posting = cursors[index]
                    .current()
                    .ok_or_else(|| Error::invariant("text v4 MaxScore head lost its posting"))?;
                if posting.doc_len != doc_len {
                    return Err(Error::invariant(
                        "text v4 postings disagree on a document length",
                    ));
                }
                scratch_tfs.push((index, posting.tf));
            }
            for &index in &matched {
                let cursor = &mut cursors[index];
                cursor.next_posting += 1;
                if cursor.next_posting == cursor.postings.len() {
                    cursor.clear_postings();
                    cursor.next_posting = 0;
                    frontier.unloaded(cursor.potential_doc());
                } else if let Some(posting) = cursor.current() {
                    merge_heap.push(CursorHead {
                        doc: posting.doc,
                        cursor: index,
                    });
                }
            }
            if allowed.is_some_and(|mask| !mask.contains(doc)) {
                continue;
            }
            if non_essential == 0 {
                let previous = top_k.peek().map(|ranked| ranked.score.to_bits());
                push_ranked(
                    top_k,
                    retained_k,
                    doc,
                    score_tfs(&scratch_tfs, cursors, doc_len, corpus_avg_len),
                );
                partition_dirty |= previous != top_k.peek().map(|ranked| ranked.score.to_bits());
                continue;
            }
            let theta = top_k.peek().map(|ranked| ranked.score).unwrap_or(0.0);
            let bound = maxscore_upper_bound(
                doc,
                partial_bound_tfs(&scratch_tfs, cursors, doc_len, corpus_avg_len)?,
                cursors,
                &essential,
                &mut queue_hints,
            )?;
            if top_k.len() == retained_k && maxscore_margin(bound) < theta {
                continue;
            }
            let tfs_start = pending_tfs.len();
            pending.push(MaxScoreCandidate {
                doc,
                doc_len,
                generation,
                tfs: tfs_start..tfs_start + scratch_tfs.len(),
                upper_bound: bound,
            });
            // The frequency list grows in explicit steps up to its cap, so
            // its capacity (what the workspace model charges) never passes
            // `budget.pending_tfs`; the queue is scored before a candidate
            // could overflow it.
            let needed = pending_tfs.len().saturating_add(scratch_tfs.len());
            if pending_tfs.capacity() < needed {
                let grown = pending_tfs
                    .capacity()
                    .saturating_mul(2)
                    .max(needed)
                    .max(MAXSCORE_PENDING_TFS_MIN)
                    .min(budget.pending_tfs.max(needed));
                pending_tfs.reserve_exact(grown - pending_tfs.len());
            }
            pending_tfs.extend_from_slice(&scratch_tfs);
            if pending.len() >= fetch_limit * MAXSCORE_PENDING_PER_FETCH_BLOCK
                || pending_tfs.len().saturating_add(terms) > budget.pending_tfs
            {
                let frontier = essential_frontier(cursors, &essential);
                let previous = top_k.peek().map(|ranked| ranked.score.to_bits());
                self.score_maxscore_batch(
                    cursors,
                    &essential,
                    &non_essential_since,
                    &mut pending,
                    &mut pending_tfs,
                    &mut state,
                    frontier,
                    fetch_limit,
                    budget.fetch_round_bytes,
                    retained_k,
                    corpus_avg_len,
                    top_k,
                    postings_decoded,
                )
                .await?;
                fetch_limit = fetch_limit.saturating_mul(2).min(MAXSCORE_FETCH_BLOCKS_MAX);
                partition_dirty |= previous != top_k.peek().map(|ranked| ranked.score.to_bits());
            }
        }
        self.score_maxscore_batch(
            cursors,
            &essential,
            &non_essential_since,
            &mut pending,
            &mut pending_tfs,
            &mut state,
            None,
            fetch_limit,
            budget.fetch_round_bytes,
            retained_k,
            corpus_avg_len,
            top_k,
            postings_decoded,
        )
        .await?;
        note_postings_scored(postings_scored);
        *posting_blocks_fetched = posting_blocks_fetched
            .checked_add(state.blocks_fetched)
            .ok_or_else(|| Error::invariant("text v4 fetched block count overflows"))?;
        let total_blocks = cursors
            .iter()
            .map(|cursor| cursor.blocks.len())
            .sum::<usize>();
        *posting_blocks_skipped = posting_blocks_skipped
            .saturating_add(total_blocks.saturating_sub(*posting_blocks_fetched));
        Ok(peak_bytes.max(state.peak_bytes))
    }

    /// [`Self::run_maxscore`] with the essential terms scored window by
    /// window instead of document by document (3.8, Lucene's
    /// `MaxScoreBulkScorer` shape).
    ///
    /// A window starts at the smallest document an essential cursor can
    /// produce and ends after at most [`BULK_WINDOW_ORDINALS`] ordinals, cut
    /// at the end of the block each participating essential cursor stands
    /// in, so every essential term meets the window with one block. When the
    /// top k is full and the window's bound (the participating essential
    /// blocks plus the non-essential blocks that overlap it) cannot reach
    /// the threshold, the essential cursors skip the window without reading
    /// it: block-max pruning on the essential lists, which the
    /// document-at-a-time loop did not do. Otherwise every essential cursor
    /// due in the window loads its block (one store round for all of them),
    /// its postings in the window are bucketed by document with a counting
    /// sort (no heap operation per posting), and each document then takes
    /// exactly the path it took in [`Self::run_maxscore`]: ranked at once
    /// when no term is non-essential, else bounded and queued for the batch
    /// that completes it from the non-essential lists. A document whose
    /// known score plus the window's non-essential bound cannot reach the
    /// threshold is dropped without a per-term bound.
    ///
    /// Documents are visited in increasing order and scored from the same
    /// term frequencies in lexical term order, so results and scores are
    /// identical to the document-at-a-time loop's. The partition between
    /// essential and non-essential terms is revised between windows only.
    #[allow(clippy::too_many_arguments)]
    async fn run_maxscore_windows(
        &self,
        cursors: &mut [PostingCursor],
        allowed: Option<&QueryMask>,
        retained_k: usize,
        corpus_avg_len: f64,
        budget: MaxScoreBudget,
        top_k: &mut BinaryHeap<RankedOrdinal>,
        postings_decoded: &mut usize,
        posting_blocks_fetched: &mut usize,
        posting_blocks_skipped: &mut usize,
    ) -> Result<usize> {
        let terms = cursors.len();
        if terms > usize::from(u16::MAX) {
            return Err(Error::invariant(
                "text v4 bulk scorer term index exceeds u16",
            ));
        }
        let term_bounds = cursors
            .iter()
            .map(|cursor| {
                cursor
                    .block_upper_bounds
                    .iter()
                    .copied()
                    .fold(0.0f64, f64::max)
            })
            .collect::<Vec<_>>();
        let mut order = (0..terms).collect::<Vec<_>>();
        order.sort_by(|left, right| {
            term_bounds[*left]
                .total_cmp(&term_bounds[*right])
                .then_with(|| left.cmp(right))
        });
        let mut essential = vec![true; terms];
        let mut non_essential_since = vec![u32::MAX; terms];
        let mut generation = 0u32;
        let mut non_essential = 0usize;
        let mut queue_hints = vec![0usize; terms];
        // Per non-essential term, the first block that may still overlap a
        // window (windows only move forward).
        let mut window_hints = vec![0usize; terms];
        let mut state = MaxScoreState {
            fetch_hints: vec![0usize; terms],
            cache: BTreeMap::new(),
            cache_bytes: 0,
            peak_bytes: 0,
            blocks_fetched: 0,
        };
        let mut pending: Vec<MaxScoreCandidate> = Vec::new();
        let mut fetch_limit = MAXSCORE_FETCH_BLOCKS;
        let mut scratch_tfs: Vec<(usize, u32)> = Vec::with_capacity(terms);
        let mut pending_tfs: Vec<(usize, u32)> = Vec::new();
        let mut window = BulkWindow::new(cursors);
        let mut due = Vec::with_capacity(terms);
        let mut documents_evaluated = 0usize;
        let mut windows_seen = 0usize;
        let mut windows_skipped = 0u64;
        let mut postings_scored = 0u64;
        let mut ignored_skips = 0usize;
        let mut partition_dirty = true;
        let mut peak_bytes = 0usize;

        loop {
            if partition_dirty && top_k.len() == retained_k {
                partition_dirty = false;
                let theta = top_k.peek().map(|ranked| ranked.score).unwrap_or(0.0);
                let mut moved = false;
                let next_generation = generation
                    .checked_add(1)
                    .filter(|next| *next < u32::MAX)
                    .ok_or_else(|| Error::invariant("text v4 MaxScore generation overflows"))?;
                while non_essential < terms {
                    let bound = conservative_upper_bound_sum(
                        order[..=non_essential]
                            .iter()
                            .map(|term| &term_bounds[*term]),
                    )
                    .ok_or_else(|| Error::invariant("text v4 MaxScore bound became non-finite"))?;
                    if maxscore_margin(bound) >= theta {
                        break;
                    }
                    let term = order[non_essential];
                    essential[term] = false;
                    non_essential_since[term] = next_generation;
                    non_essential += 1;
                    moved = true;
                    let cursor = &mut cursors[term];
                    cursor.clear_postings();
                    cursor.next_posting = 0;
                    cursor.skip_through = None;
                    cursor.clear_prefetched();
                }
                if non_essential == terms {
                    break;
                }
                if moved {
                    generation = next_generation;
                }
            }

            windows_seen = windows_seen.wrapping_add(1);
            if windows_seen & 63 == 0 {
                crate::cancel::check()?;
            }
            let Some(base) = essential_frontier(cursors, &essential) else {
                break;
            };
            // The window: at most BULK_WINDOW_ORDINALS ordinals, cut at the
            // end of the block of every essential cursor that meets it.
            let mut last = base.saturating_add(BULK_WINDOW_ORDINALS - 1);
            for (index, cursor) in cursors.iter().enumerate() {
                if !essential[index] {
                    continue;
                }
                if let (Some(doc), Some(block)) = (cursor.potential_doc(), cursor.current_block()) {
                    if doc <= last {
                        last = last.min(block.last_doc);
                    }
                }
            }
            if last < base {
                return Err(Error::invariant(
                    "text v4 bulk scorer window boundaries are inconsistent",
                ));
            }
            // The non-essential terms' bound over the window: the largest
            // bound of their blocks that overlap it.
            let mut non_essential_bound = 0.0f64;
            if non_essential > 0 {
                for (index, cursor) in cursors.iter().enumerate() {
                    if essential[index] {
                        continue;
                    }
                    let hint = &mut window_hints[index];
                    while cursor
                        .blocks
                        .get(*hint)
                        .is_some_and(|block| block.last_doc < base)
                    {
                        *hint += 1;
                    }
                    let mut largest = None::<f64>;
                    for (block, upper) in cursor.blocks[*hint..]
                        .iter()
                        .zip(&cursor.block_upper_bounds[*hint..])
                    {
                        if block.first_doc > last {
                            break;
                        }
                        largest = Some(largest.map_or(*upper, |known| known.max(*upper)));
                    }
                    if let Some(largest) = largest {
                        non_essential_bound = next_up_nonnegative(non_essential_bound + largest)
                            .ok_or_else(|| {
                                Error::invariant("text v4 MaxScore bound became non-finite")
                            })?;
                    }
                }
            }
            let full = top_k.len() == retained_k;
            if full {
                let theta = top_k.peek().map(|ranked| ranked.score).unwrap_or(0.0);
                let mut window_bound = non_essential_bound;
                for (index, cursor) in cursors.iter().enumerate() {
                    if essential[index] && cursor.potential_doc().is_some_and(|doc| doc <= last) {
                        let upper = cursor.current_block_upper_bound().ok_or_else(|| {
                            Error::invariant("text v4 bulk scorer cursor lost its block bound")
                        })?;
                        window_bound =
                            next_up_nonnegative(window_bound + upper).ok_or_else(|| {
                                Error::invariant("text v4 MaxScore bound became non-finite")
                            })?;
                    }
                }
                if maxscore_margin(window_bound) < theta {
                    for (index, cursor) in cursors.iter_mut().enumerate() {
                        if essential[index] && cursor.potential_doc().is_some_and(|doc| doc <= last)
                        {
                            cursor.advance_loaded_through(last);
                            // The skipped total is derived at the end from
                            // the blocks fetched.
                            cursor.skip_unloaded_through(last, &mut ignored_skips)?;
                        }
                    }
                    windows_skipped += 1;
                    continue;
                }
            }

            // Load every essential cursor due in the window: one round.
            due.clear();
            for (index, cursor) in cursors.iter().enumerate() {
                if essential[index]
                    && cursor.current().is_none()
                    && cursor.potential_doc().is_some_and(|doc| doc <= last)
                {
                    due.push(index);
                }
            }
            let mut transient = 0usize;
            if !due.is_empty() {
                transient = self
                    .load_next_cursor_blocks(
                        cursors,
                        &due,
                        Refill::Others(Some(&essential)),
                        postings_decoded,
                        posting_blocks_fetched,
                    )
                    .await?
                    .saturating_add(due.capacity().saturating_mul(std::mem::size_of::<usize>()));
            }
            // Bucket the window's postings by document, terms in order.
            window.clear(base, last);
            for (index, cursor) in cursors.iter_mut().enumerate() {
                if !essential[index] || cursor.current().is_none() {
                    continue;
                }
                let start = cursor.next_posting;
                let end = cursor.postings.seek_past(start, last);
                window.push_postings(index as u16, &cursor.postings, start..end)?;
                cursor.next_posting = end;
                if end == cursor.postings.len() {
                    cursor.clear_postings();
                    cursor.next_posting = 0;
                    if cursor.potential_doc().is_some_and(|doc| doc <= last) {
                        return Err(Error::invariant(
                            "text v4 bulk scorer window passed a block end",
                        ));
                    }
                }
            }
            postings_scored += window.len() as u64;
            window.sort();
            peak_bytes = peak_bytes.max(
                cursor_live_bytes(cursors)
                    .saturating_add(transient)
                    .saturating_add(state.cache_bytes)
                    .saturating_add(maxscore_pending_bytes(&pending, &pending_tfs))
                    .saturating_add(window.resident_bytes()),
            );

            let mut slot = 0usize;
            while let Some((doc, run)) = window.next_document(&mut slot) {
                documents_evaluated = documents_evaluated.saturating_add(1);
                if documents_evaluated & (crate::cancel::CHECK_STRIDE - 1) == 0 {
                    crate::cancel::check()?;
                    if documents_evaluated & (SCORING_YIELD_STRIDE - 1) == 0 {
                        tokio::task::yield_now().await;
                    }
                }
                if allowed.is_some_and(|mask| !mask.contains(doc)) {
                    continue;
                }
                let doc_len = run[0].doc_len;
                scratch_tfs.clear();
                for entry in run {
                    if entry.doc_len != doc_len {
                        return Err(Error::invariant(
                            "text v4 postings disagree on a document length",
                        ));
                    }
                    scratch_tfs.push((usize::from(entry.term), entry.tf));
                }
                if non_essential == 0 {
                    let previous = top_k.peek().map(|ranked| ranked.score.to_bits());
                    push_ranked(
                        top_k,
                        retained_k,
                        doc,
                        score_tfs(&scratch_tfs, cursors, doc_len, corpus_avg_len),
                    );
                    partition_dirty |=
                        previous != top_k.peek().map(|ranked| ranked.score.to_bits());
                    continue;
                }
                let theta = top_k.peek().map(|ranked| ranked.score).unwrap_or(0.0);
                let full = top_k.len() == retained_k;
                let partial = partial_bound_tfs(&scratch_tfs, cursors, doc_len, corpus_avg_len)?;
                if full {
                    let quick =
                        next_up_nonnegative(partial + non_essential_bound).ok_or_else(|| {
                            Error::invariant("text v4 MaxScore bound became non-finite")
                        })?;
                    if maxscore_margin(quick) < theta {
                        continue;
                    }
                }
                let bound =
                    maxscore_upper_bound(doc, partial, cursors, &essential, &mut queue_hints)?;
                if full && maxscore_margin(bound) < theta {
                    continue;
                }
                let tfs_start = pending_tfs.len();
                pending.push(MaxScoreCandidate {
                    doc,
                    doc_len,
                    generation,
                    tfs: tfs_start..tfs_start + scratch_tfs.len(),
                    upper_bound: bound,
                });
                let needed = pending_tfs.len().saturating_add(scratch_tfs.len());
                if pending_tfs.capacity() < needed {
                    let grown = pending_tfs
                        .capacity()
                        .saturating_mul(2)
                        .max(needed)
                        .max(MAXSCORE_PENDING_TFS_MIN)
                        .min(budget.pending_tfs.max(needed));
                    pending_tfs.reserve_exact(grown - pending_tfs.len());
                }
                pending_tfs.extend_from_slice(&scratch_tfs);
                if pending.len() >= fetch_limit * MAXSCORE_PENDING_PER_FETCH_BLOCK
                    || pending_tfs.len().saturating_add(terms) > budget.pending_tfs
                {
                    peak_bytes = peak_bytes.max(
                        cursor_live_bytes(cursors)
                            .saturating_add(state.cache_bytes)
                            .saturating_add(maxscore_pending_bytes(&pending, &pending_tfs))
                            .saturating_add(window.resident_bytes()),
                    );
                    let previous = top_k.peek().map(|ranked| ranked.score.to_bits());
                    // The rest of this window's documents come next.
                    self.score_maxscore_batch(
                        cursors,
                        &essential,
                        &non_essential_since,
                        &mut pending,
                        &mut pending_tfs,
                        &mut state,
                        doc.checked_add(1),
                        fetch_limit,
                        budget.fetch_round_bytes,
                        retained_k,
                        corpus_avg_len,
                        top_k,
                        postings_decoded,
                    )
                    .await?;
                    fetch_limit = fetch_limit.saturating_mul(2).min(MAXSCORE_FETCH_BLOCKS_MAX);
                    partition_dirty |=
                        previous != top_k.peek().map(|ranked| ranked.score.to_bits());
                }
            }
            peak_bytes = peak_bytes.max(
                cursor_live_bytes(cursors)
                    .saturating_add(state.cache_bytes)
                    .saturating_add(maxscore_pending_bytes(&pending, &pending_tfs))
                    .saturating_add(window.resident_bytes()),
            );
        }
        self.score_maxscore_batch(
            cursors,
            &essential,
            &non_essential_since,
            &mut pending,
            &mut pending_tfs,
            &mut state,
            None,
            fetch_limit,
            budget.fetch_round_bytes,
            retained_k,
            corpus_avg_len,
            top_k,
            postings_decoded,
        )
        .await?;
        note_bulk_scoring(postings_scored, windows_seen as u64, windows_skipped);
        *posting_blocks_fetched = posting_blocks_fetched
            .checked_add(state.blocks_fetched)
            .ok_or_else(|| Error::invariant("text v4 fetched block count overflows"))?;
        let total_blocks = cursors
            .iter()
            .map(|cursor| cursor.blocks.len())
            .sum::<usize>();
        *posting_blocks_skipped = posting_blocks_skipped
            .saturating_add(total_blocks.saturating_sub(*posting_blocks_fetched));
        Ok(peak_bytes.max(state.peak_bytes))
    }

    /// Complete and rank `pending` (in document order): fetch the
    /// non-essential blocks the survivors need, at most `fetch_limit` per
    /// store round, then score each survivor in lexical term order.
    #[allow(clippy::too_many_arguments)]
    async fn score_maxscore_batch(
        &self,
        cursors: &[PostingCursor],
        essential: &[bool],
        non_essential_since: &[u32],
        pending: &mut Vec<MaxScoreCandidate>,
        pending_tfs: &mut Vec<(usize, u32)>,
        state: &mut MaxScoreState,
        frontier: Option<u64>,
        fetch_limit: usize,
        fetch_round_bytes: usize,
        retained_k: usize,
        corpus_avg_len: f64,
        top_k: &mut BinaryHeap<RankedOrdinal>,
        postings_decoded: &mut usize,
    ) -> Result<()> {
        let mut start = 0usize;
        while start < pending.len() {
            crate::cancel::check()?;
            // Survivors of this round and the blocks they need.
            let theta = top_k.peek().map(|ranked| ranked.score).unwrap_or(0.0);
            let full = top_k.len() == retained_k;
            let mut needed: Vec<(usize, usize)> = Vec::new();
            // Candidates come in document order, so the blocks one term
            // needs never go back: the last one needed per term is the set.
            let mut last_needed: Vec<Option<usize>> = vec![None; cursors.len()];
            let mut needed_bytes = 0usize;
            let mut end = start;
            let mut hints = state.fetch_hints.clone();
            let mut wanted = Vec::new();
            // Per term, the last block looked up and whether this round's
            // batch cache holds it (the cache does not change while planning).
            let mut held: Vec<Option<(usize, bool)>> = vec![None; cursors.len()];
            while end < pending.len() {
                let candidate = &pending[end];
                // The bound the candidate was queued with: the same known
                // terms and the same covering blocks of the same terms.
                let bound = candidate.upper_bound;
                if full && maxscore_margin(bound) < theta {
                    end += 1;
                    continue;
                }
                wanted.clear();
                for (term, cursor) in cursors.iter().enumerate() {
                    if essential[term] || candidate.knows(term, non_essential_since) {
                        continue;
                    }
                    if let Some(block) =
                        block_covering(&cursor.blocks, &mut hints[term], candidate.doc)
                    {
                        let present = match held[term] {
                            Some((known, present)) if known == block => present,
                            _ => {
                                let present = state.cache.contains_key(&(term, block));
                                held[term] = Some((block, present));
                                present
                            }
                        };
                        if !present {
                            wanted.push((term, block));
                        }
                    }
                }
                let (fresh, fresh_bytes) = wanted
                    .iter()
                    .filter(|(term, block)| last_needed[*term] != Some(*block))
                    .fold((0usize, 0usize), |(count, bytes), (term, block)| {
                        (
                            count + 1,
                            bytes.saturating_add(maxscore_fetched_bytes(
                                &cursors[*term].blocks[*block],
                            )),
                        )
                    });
                if !needed.is_empty()
                    && (needed.len() + fresh > fetch_limit
                        || needed_bytes.saturating_add(fresh_bytes) > fetch_round_bytes)
                {
                    break;
                }
                needed_bytes = needed_bytes.saturating_add(fresh_bytes);
                for &(term, block) in &wanted {
                    if last_needed[term] != Some(block) {
                        last_needed[term] = Some(block);
                        needed.push((term, block));
                    }
                }
                end += 1;
            }
            self.fetch_maxscore_blocks(cursors, &needed, state, postings_decoded)
                .await?;
            let mut fetched_tfs: Vec<(usize, u32)> = Vec::with_capacity(cursors.len());
            // Per term, the block the last candidate read and the position
            // after the postings before it: candidates come in document
            // order, so each block is walked forward once.
            let mut current: Vec<Option<WalkedBlock>> = vec![None; cursors.len()];
            for candidate in &pending[start..end] {
                let theta = top_k.peek().map(|ranked| ranked.score).unwrap_or(0.0);
                let bound = candidate.upper_bound;
                // Blocks are fetched only for candidates that could still
                // enter when the round was planned; the threshold only rises.
                if top_k.len() == retained_k && maxscore_margin(bound) < theta {
                    continue;
                }
                fetched_tfs.clear();
                let mut missing = false;
                for (term, cursor) in cursors.iter().enumerate() {
                    if essential[term] || candidate.knows(term, non_essential_since) {
                        continue;
                    }
                    let Some(block) =
                        block_covering(&cursor.blocks, &mut state.fetch_hints[term], candidate.doc)
                    else {
                        continue;
                    };
                    let slot = &mut current[term];
                    if slot.as_ref().map(|(known, _, _)| *known) != Some(block) {
                        *slot = state
                            .cache
                            .get(&(term, block))
                            .map(|postings| (block, postings.clone(), 0));
                    }
                    let Some((_, postings, position)) = slot.as_mut() else {
                        missing = true;
                        continue;
                    };
                    *position = postings.seek(*position, candidate.doc);
                    if let Some(posting) = postings
                        .get(*position)
                        .filter(|posting| posting.doc == candidate.doc)
                    {
                        if posting.doc_len != candidate.doc_len {
                            return Err(Error::invariant(
                                "text v4 postings disagree on a document length",
                            ));
                        }
                        fetched_tfs.push((term, posting.tf));
                    }
                }
                if missing {
                    return Err(Error::invariant(
                        "text v4 MaxScore candidate lost a non-essential block",
                    ));
                }
                push_ranked(
                    top_k,
                    retained_k,
                    candidate.doc,
                    score_merged_tfs(
                        candidate.tfs(pending_tfs),
                        &fetched_tfs,
                        cursors,
                        candidate.doc_len,
                        corpus_avg_len,
                    ),
                );
            }
            // Later candidates have larger ordinals: blocks that end before
            // the next one are done.
            let next_doc = pending.get(end).map(|candidate| candidate.doc).or(frontier);
            state.evict_before(next_doc);
            start = end;
        }
        pending.clear();
        pending_tfs.clear();
        Ok(())
    }

    async fn fetch_maxscore_blocks(
        &self,
        cursors: &[PostingCursor],
        needed: &[(usize, usize)],
        state: &mut MaxScoreState,
        postings_decoded: &mut usize,
    ) -> Result<()> {
        if needed.is_empty() {
            return Ok(());
        }
        // Blocks the decoded-block cache holds are taken from it; only the
        // rest are read and decoded.
        let blocks = self.block_cache();
        let mut misses = Vec::with_capacity(needed.len());
        for &(term, block) in needed {
            let reference = &cursors[term].blocks[block];
            match self.cached_postings(blocks.as_ref(), reference, false) {
                Some(decoded) => {
                    state.cache_bytes = state.cache_bytes.saturating_add(decoded.heap_bytes());
                    state.cache.insert((term, block), decoded);
                    state.blocks_fetched = state.blocks_fetched.saturating_add(1);
                }
                None => misses.push((term, block)),
            }
        }
        state.peak_bytes = state.peak_bytes.max(state.cache_bytes);
        let needed = misses.as_slice();
        if needed.is_empty() {
            return Ok(());
        }
        let ranges = needed
            .iter()
            .map(|(term, block)| cursors[*term].blocks[*block].wire.range())
            .collect::<Result<Vec<_>>>()?;
        // 3.8: a dependent round of the statement, timed.
        crate::op_timing::note_search_round();
        let fetching = std::time::Instant::now();
        let fetched = self.source.read_blocks_coalesced(&ranges).await?;
        tracing::debug!(
            target: "namidb::search_timing",
            kind = "maxscore_batch",
            blocks = ranges.len(),
            fetch_ms = format_args!("{:.2}", fetching.elapsed().as_secs_f64() * 1e3),
            "text posting round"
        );
        if fetched.len() != ranges.len() {
            return Err(Error::invariant(
                "text v4 source returned wrong posting block count",
            ));
        }
        let compressed_bytes = fetched.iter().map(Bytes::len).sum::<usize>();
        let mut largest_raw = 0usize;
        for ((term, block), compressed) in needed.iter().zip(fetched) {
            let reference = &cursors[*term].blocks[*block];
            let (decoded, raw_bytes) =
                self.decode_postings(blocks.as_ref(), &compressed, reference, false)?;
            largest_raw = largest_raw.max(raw_bytes);
            *postings_decoded = postings_decoded
                .checked_add(decoded.len())
                .ok_or_else(|| Error::invariant("text v4 decoded posting count overflows"))?;
            state.cache_bytes = state.cache_bytes.saturating_add(decoded.heap_bytes());
            state.cache.insert((*term, *block), decoded);
            state.blocks_fetched = state.blocks_fetched.saturating_add(1);
        }
        state.peak_bytes = state.peak_bytes.max(
            state
                .cache_bytes
                .saturating_add(compressed_bytes)
                .saturating_add(largest_raw)
                .saturating_add(
                    ranges
                        .capacity()
                        .saturating_mul(std::mem::size_of::<Range<u64>>()),
                ),
        );
        Ok(())
    }

    /// Read the planned first round (see [`plan_first_posting_round`]) in
    /// one coalesced call and queue each block on its cursor, where the
    /// lazy cursor loads find it instead of a round trip each.
    async fn read_first_posting_round(
        &self,
        cursors: &mut [PostingCursor],
        plan: FirstPostingRound,
    ) -> Result<()> {
        // Blocks the decoded-block cache holds need no read: the cursor
        // takes them from the cache when it reaches them (and counts that
        // lookup; this presence check counts none).
        let mut plan = plan;
        if let Some(blocks) = self.block_cache() {
            plan.blocks.retain(|(cursor, block)| {
                let cursor = &cursors[*cursor];
                let reference = &cursor.blocks[*block];
                !blocks.holds_postings(
                    reference.wire.offset,
                    reference.wire.raw_xxh3,
                    cursor.keep_positions,
                )
            });
        }
        if plan.blocks.is_empty() {
            return Ok(());
        }
        let ranges = plan
            .blocks
            .iter()
            .map(|(cursor, block)| cursors[*cursor].blocks[*block].wire.range())
            .collect::<Result<Vec<_>>>()?;
        crate::cancel::check()?;
        crate::op_timing::note_search_round();
        let fetching = std::time::Instant::now();
        let fetched = self.source.read_blocks_coalesced(&ranges).await?;
        if fetched.len() != ranges.len() {
            return Err(Error::invariant(
                "text v4 source returned wrong first-round block count",
            ));
        }
        tracing::debug!(
            target: "namidb::search_timing",
            kind = "first_round",
            blocks = ranges.len(),
            bytes = plan.bytes,
            fetch_ms = format_args!("{:.2}", fetching.elapsed().as_secs_f64() * 1e3),
            "text posting round"
        );
        for ((cursor, block), bytes) in plan.blocks.into_iter().zip(fetched) {
            cursors[cursor].push_prefetched(block, bytes);
        }
        Ok(())
    }

    /// Load the next block of every active cursor whose next posting could
    /// come before the loaded heads, in as few store rounds as possible.
    ///
    /// `frontier` is a lower bound on the next document of the active
    /// cursors that hold no decoded block (see [`UnloadedFrontier`]): while
    /// it lies past the smallest loaded head nothing is due, and the call
    /// returns without looking at any cursor (3.7 scanned every cursor
    /// twice per scored document). `refill` lets a round that goes to the
    /// store also top up the read-ahead of the other active cursors.
    #[allow(clippy::too_many_arguments)]
    async fn load_block_max_heads(
        &self,
        cursors: &mut [PostingCursor],
        active: Option<&[bool]>,
        merge_heap: &mut BinaryHeap<CursorHead>,
        frontier: &mut UnloadedFrontier,
        refill: bool,
        postings_decoded: &mut usize,
        posting_blocks_fetched: &mut usize,
    ) -> Result<(usize, bool)> {
        let mut transient_peak = 0usize;
        let mut loaded_any = false;
        let mut due = Vec::new();
        loop {
            let loaded_min = merge_heap.peek().map(|head| head.doc);
            match frontier.lower_bound() {
                Some(None) => break,
                Some(Some(unloaded)) if loaded_min.is_some_and(|loaded| loaded < unloaded) => break,
                _ => {}
            }
            // One pass: the smallest next document of the unloaded active
            // cursors, and the cursors due at it (in index order).
            due.clear();
            let mut unloaded_min: Option<u64> = None;
            for (index, cursor) in cursors.iter().enumerate() {
                if active.is_some_and(|active| !active[index]) || cursor.current().is_some() {
                    continue;
                }
                let Some(doc) = cursor.potential_doc() else {
                    continue;
                };
                match unloaded_min {
                    Some(min) if doc > min => {}
                    Some(min) if doc == min => due.push(index),
                    _ => {
                        unloaded_min = Some(doc);
                        due.clear();
                        due.push(index);
                    }
                }
            }
            frontier.set(unloaded_min);
            let Some(unloaded_min) = unloaded_min else {
                break;
            };
            if loaded_min.is_some_and(|loaded| loaded < unloaded_min) {
                break;
            }
            if due.is_empty() {
                return Err(Error::invariant(
                    "text v4 block-max planner lost its next posting block",
                ));
            }
            let due_bytes = due.capacity().saturating_mul(std::mem::size_of::<usize>());
            #[cfg(test)]
            let refill = refill && !test_knobs::get().refill_off;
            let scope = if refill {
                Refill::Others(active)
            } else {
                Refill::Off
            };
            transient_peak = transient_peak.max(
                self.load_next_cursor_blocks(
                    cursors,
                    &due,
                    scope,
                    postings_decoded,
                    posting_blocks_fetched,
                )
                .await?
                .saturating_add(due_bytes),
            );
            // The due cursors hold blocks now; the next unloaded minimum is
            // found by the next pass.
            frontier.invalidate();
            for &cursor_index in &due {
                let posting = cursors[cursor_index].current().ok_or_else(|| {
                    Error::invariant("text v4 block-max loaded an empty posting block")
                })?;
                merge_heap.push(CursorHead {
                    doc: posting.doc,
                    cursor: cursor_index,
                });
            }
            loaded_any = true;
        }
        Ok((transient_peak, loaded_any))
    }

    /// Bounded integrity scrub of every version, doc, dictionary, posting and
    /// filter block, including live-ordinal identity parity.
    pub async fn verify_all(&self) -> Result<()> {
        self.version_reader.verify_all().await?;
        let mut doc_hasher = Xxh3::new();
        let mut previous_node: Option<[u8; 16]> = None;
        let mut live_total_len = 0u64;
        for first in (0..self.footer.doc_table.row_count).step_by(MAX_DOC_BATCH) {
            let end = (first + MAX_DOC_BATCH as u64).min(self.footer.doc_table.row_count);
            let ordinals = (first..end).collect::<Vec<_>>();
            let ranges = ordinals
                .iter()
                .map(|ordinal| self.doc_record_range(*ordinal))
                .collect::<Result<Vec<_>>>()?;
            let bodies = self.source.read_ranges(&ranges).await?;
            if bodies.len() != ordinals.len() {
                return Err(Error::invariant(
                    "text v4 source returned wrong document scrub count",
                ));
            }
            let mut ids = Vec::with_capacity(bodies.len());
            let mut records = Vec::with_capacity(bodies.len());
            for body in bodies {
                require_len(&body, DOC_RECORD_LEN as usize, "document record")?;
                doc_hasher.update(&body);
                let record = decode_doc_record(&body)?;
                if previous_node.is_some_and(|node| node >= record.node_id) {
                    return Err(Error::invariant(
                        "text v4 document table is not NodeId-sorted",
                    ));
                }
                previous_node = Some(record.node_id);
                live_total_len = live_total_len
                    .checked_add(u64::from(record.doc_len))
                    .ok_or_else(|| Error::invariant("text v4 live total length overflows"))?;
                ids.push(record.node_id);
                records.push(record);
            }
            let versions = self.version_reader.point_probe_many(&ids).await?;
            for ((ordinal, record), version) in ordinals.iter().zip(records).zip(versions) {
                let Some(version) = version else {
                    return Err(Error::invariant(
                        "text v4 live document has no version-table record",
                    ));
                };
                if version.node_id != record.node_id
                    || version.lsn != record.lsn
                    || version.payload_fingerprint != record.payload_fingerprint
                    || !matches!(
                        version.operation,
                        SearchVersionOperation::Live { payload_ordinal }
                            if payload_ordinal == *ordinal
                    )
                {
                    return Err(Error::invariant(
                        "text v4 live document disagrees with version table",
                    ));
                }
            }
        }
        if non_zero_digest(doc_hasher) != self.footer.doc_table.content_xxh3 {
            return Err(Error::invariant("text v4 document table checksum mismatch"));
        }
        if self.footer.binding.segment.role == SearchSegmentRole::Base
            && u64::try_from(self.footer.delta_total_len).ok() != Some(live_total_len)
        {
            return Err(Error::invariant(
                "text v4 base total length disagrees with document table",
            ));
        }

        let mut previous_term: Option<String> = None;
        let mut metadata_hasher = Xxh3::new();
        metadata_hasher.update(POSTINGS_REGION_DOMAIN);
        let mut block_count = 0u64;
        for dictionary in &self.footer.dictionary {
            let entries = self.read_dictionary_block(dictionary).await?;
            for entry in entries.iter() {
                if previous_term
                    .as_ref()
                    .is_some_and(|term| term >= &entry.term)
                {
                    return Err(Error::invariant("text v4 terms are not globally sorted"));
                }
                let decoded = self.verify_term_postings(entry).await?;
                if decoded != entry.live_doc_freq {
                    return Err(Error::invariant(
                        "text v4 term live df disagrees with postings",
                    ));
                }
                for block in &entry.blocks {
                    metadata_hasher.update(&serialize_bounded(
                        block,
                        MAX_RAW_BLOCK_BYTES,
                        "posting metadata digest",
                    )?);
                    block_count += 1;
                }
                previous_term = Some(entry.term.clone());
            }
        }
        if block_count != self.footer.postings_region.block_count
            || non_zero_digest(metadata_hasher) != self.footer.postings_region.metadata_xxh3
        {
            return Err(Error::invariant(
                "text v4 postings region metadata checksum mismatch",
            ));
        }
        for filter in &self.footer.filters {
            validate_filter_directory(filter, self.footer.doc_table.row_count)?;
            for value in &filter.values {
                let compressed = self.source.read_range(value.wire.range()?).await?;
                let raw = decode_block(&compressed, &value.wire, "filter posting block")?;
                decode_filter_query_mask(raw, value, filter.row_count)?;
            }
        }
        Ok(())
    }

    /// Dictionary entries of `terms` (absent terms omitted). Each term's
    /// dictionary block is an independent ranged read, so they are resolved
    /// concurrently: one at a time, a cold multi-term query paid one store
    /// round trip per term before it could fetch a single posting.
    async fn lookup_terms(&self, terms: &[String]) -> Result<BTreeMap<String, TermEntry>> {
        use futures::{StreamExt, TryStreamExt};
        const DICTIONARY_LOOKUP_FANOUT: usize = 16;
        let found = futures::stream::iter(
            terms
                .iter()
                .map(|term| async move { Ok::<_, Error>((term, self.lookup_term(term).await?)) })
                .collect::<Vec<_>>(),
        )
        .buffered(DICTIONARY_LOOKUP_FANOUT)
        .try_collect::<Vec<_>>()
        .await?;
        Ok(found
            .into_iter()
            .filter_map(|(term, entry)| entry.map(|entry| (term.clone(), entry)))
            .collect())
    }

    async fn lookup_term(&self, term: &str) -> Result<Option<TermEntry>> {
        let mut low = 0usize;
        let mut high = self.footer.dictionary.len();
        while low < high {
            let middle = low + (high - low) / 2;
            if self.footer.dictionary[middle].last_term.as_str() < term {
                low = middle + 1;
            } else {
                high = middle;
            }
        }
        let Some(reference) = self.footer.dictionary.get(low) else {
            return Ok(None);
        };
        if term < reference.first_term.as_str() || term > reference.last_term.as_str() {
            return Ok(None);
        }
        let entries = self.read_dictionary_block(reference).await?;
        let Ok(index) = entries.binary_search_by(|entry| entry.term.as_str().cmp(term)) else {
            return Ok(None);
        };
        Ok(entries.get(index).cloned())
    }

    async fn expand_prefix(&self, prefix: &str) -> Result<Vec<String>> {
        if crate::warm::text_prefix_expand_batched() {
            self.expand_prefix_batched(prefix).await
        } else {
            self.expand_prefix_serial(prefix).await
        }
    }

    /// [`Self::expand_prefix_serial`] reading the candidate dictionary blocks
    /// with one coalesced read per round instead of one read per block. The
    /// first candidate is the first block whose last term is not below
    /// `prefix` (binary search on the footer directory); a round takes
    /// blocks from there until their terms cover the expansion limit or a
    /// block cannot hold the prefix, so it reads about what the serial walk
    /// would, in one round trip. Same terms, same order.
    async fn expand_prefix_batched(&self, prefix: &str) -> Result<Vec<String>> {
        crate::warm::note_text_prefix_expand(true);
        if prefix.is_empty() {
            return Ok(Vec::new());
        }
        let dictionary = &self.footer.dictionary;
        let mut index =
            dictionary.partition_point(|reference| reference.last_term.as_str() < prefix);
        let mut expanded = Vec::new();
        while index < dictionary.len() {
            // Every block after the first candidate starts at or above
            // `prefix`; it can hold the prefix only if it starts with it.
            if !expanded.is_empty() && !dictionary[index].first_term.starts_with(prefix) {
                break;
            }
            let mut round = vec![index];
            let mut terms = dictionary[index].term_count as usize;
            while terms < PREFIX_EXPANSION_LIMIT.saturating_add(1)
                && round.len() < PREFIX_BATCH_MAX_BLOCKS
            {
                let candidate = index + round.len();
                if candidate >= dictionary.len()
                    || !dictionary[candidate].first_term.starts_with(prefix)
                {
                    break;
                }
                terms = terms.saturating_add(dictionary[candidate].term_count as usize);
                round.push(candidate);
            }
            let blocks = self
                .read_dictionary_blocks(&round.iter().map(|i| &dictionary[*i]).collect::<Vec<_>>())
                .await?;
            for entries in blocks {
                for entry in entries.iter() {
                    if entry.term.starts_with(prefix) {
                        expanded.push(entry.term.clone());
                        if expanded.len() == PREFIX_EXPANSION_LIMIT {
                            return Ok(expanded);
                        }
                    } else if entry.term.as_str() > prefix {
                        return Ok(expanded);
                    }
                }
            }
            index += round.len();
        }
        Ok(expanded)
    }

    /// The 3.5.4 prefix walk: one dictionary block per read.
    async fn expand_prefix_serial(&self, prefix: &str) -> Result<Vec<String>> {
        crate::warm::note_text_prefix_expand(false);
        if prefix.is_empty() {
            return Ok(Vec::new());
        }
        let mut expanded = Vec::new();
        for reference in &self.footer.dictionary {
            if reference.last_term.as_str() < prefix {
                continue;
            }
            if !reference.first_term.starts_with(prefix)
                && reference.first_term.as_str() > prefix
                && expanded.is_empty()
            {
                // It can still overlap when the prefix sorts before
                // first_term (e.g. "ab" and "aba"). Decode this block once.
            } else if !expanded.is_empty() && !reference.first_term.starts_with(prefix) {
                break;
            }
            for entry in self.read_dictionary_block(reference).await?.iter() {
                if entry.term.starts_with(prefix) {
                    expanded.push(entry.term.clone());
                    if expanded.len() == PREFIX_EXPANSION_LIMIT {
                        return Ok(expanded);
                    }
                } else if entry.term.as_str() > prefix {
                    // Terms with one prefix form one contiguous lexical
                    // interval. Once the first term above that interval is
                    // observed, no later dictionary block can match. The old
                    // `expanded.is_empty()` guard scanned the entire
                    // vocabulary for an absent low-sorting prefix.
                    return Ok(expanded);
                }
            }
        }
        Ok(expanded)
    }

    fn decode_dictionary_block(
        &self,
        compressed: &[u8],
        reference: &DictionaryBlockRef,
    ) -> Result<Vec<TermEntry>> {
        let raw = decode_block(compressed, &reference.wire, "dictionary block")?;
        let entries: Vec<TermEntry> =
            deserialize_bounded(&raw, MAX_RAW_BLOCK_BYTES, "text v4 dictionary block")?;
        validate_dictionary_block(
            &entries,
            reference,
            &self.footer.postings_region,
            self.footer.binding.segment.role,
        )?;
        Ok(entries)
    }

    async fn read_dictionary_block(
        &self,
        reference: &DictionaryBlockRef,
    ) -> Result<Arc<Vec<TermEntry>>> {
        let key = reference.wire.range()?.start;
        if let Some(cached) = self
            .dictionary_blocks
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&key)
        {
            return Ok(cached.clone());
        }
        let blocks = self.block_cache();
        let entries = match blocks
            .as_ref()
            .and_then(|blocks| blocks.dictionary(key, reference.wire.raw_xxh3))
        {
            Some(entries) => entries,
            None => {
                // Read as one exact block: a warmed segment (see
                // `prefetch_read_metadata`) answers from the range cache.
                let compressed = self
                    .source
                    .read_blocks_coalesced(&[reference.wire.range()?])
                    .await?
                    .pop()
                    .ok_or_else(|| {
                        Error::invariant("text v4 source returned no dictionary block")
                    })?;
                let entries = Arc::new(self.decode_dictionary_block(&compressed, reference)?);
                if let Some(blocks) = &blocks {
                    blocks.keep_dictionary(key, reference.wire.raw_xxh3, &entries);
                }
                entries
            }
        };
        let mut cache = self
            .dictionary_blocks
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if cache.len() >= MAX_CACHED_DICTIONARY_BLOCKS {
            cache.clear();
        }
        cache.insert(key, entries.clone());
        Ok(entries)
    }

    /// [`Self::read_dictionary_block`] for several blocks: cached ones from
    /// the reader's block cache, the rest with one coalesced read. Same
    /// order as `references`.
    async fn read_dictionary_blocks(
        &self,
        references: &[&DictionaryBlockRef],
    ) -> Result<Vec<Arc<Vec<TermEntry>>>> {
        let mut out: Vec<Option<Arc<Vec<TermEntry>>>> = {
            let cache = self
                .dictionary_blocks
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            references
                .iter()
                .map(|reference| {
                    reference
                        .wire
                        .range()
                        .map(|range| cache.get(&range.start).cloned())
                })
                .collect::<Result<Vec<_>>>()?
        };
        let blocks = self.block_cache();
        if let Some(blocks) = &blocks {
            for (slot, reference) in out.iter_mut().zip(references) {
                if slot.is_none() {
                    *slot = blocks.dictionary(reference.wire.offset, reference.wire.raw_xxh3);
                }
            }
        }
        let missing = out
            .iter()
            .zip(references)
            .filter(|(cached, _)| cached.is_none())
            .map(|(_, reference)| reference.wire.range())
            .collect::<Result<Vec<_>>>()?;
        if !missing.is_empty() {
            let bodies = self.source.read_blocks_coalesced(&missing).await?;
            if bodies.len() != missing.len() {
                return Err(Error::invariant(
                    "text v4 source returned wrong dictionary block count",
                ));
            }
            let mut bodies = bodies.into_iter();
            for (slot, reference) in out.iter_mut().zip(references) {
                if slot.is_some() {
                    continue;
                }
                let body = bodies
                    .next()
                    .ok_or_else(|| Error::invariant("text v4 dictionary block missing"))?;
                let entries = Arc::new(self.decode_dictionary_block(&body, reference)?);
                if let Some(blocks) = &blocks {
                    blocks.keep_dictionary(
                        reference.wire.offset,
                        reference.wire.raw_xxh3,
                        &entries,
                    );
                }
                let mut cache = self
                    .dictionary_blocks
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                if cache.len() >= MAX_CACHED_DICTIONARY_BLOCKS {
                    cache.clear();
                }
                cache.insert(reference.wire.range()?.start, entries.clone());
                *slot = Some(entries);
            }
        }
        out.into_iter()
            .map(|entries| {
                entries.ok_or_else(|| Error::invariant("text v4 dictionary block missing"))
            })
            .collect()
    }

    async fn verify_term_postings(&self, entry: &TermEntry) -> Result<u64> {
        let mut decoded = 0u64;
        let mut previous_doc = None;
        for reference in &entry.blocks {
            let compressed = self.source.read_range(reference.wire.range()?).await?;
            let raw = decode_block(&compressed, &reference.wire, "posting block")?;
            let postings = decode_posting_block(&raw, reference, true)?;
            if previous_doc.is_some_and(|previous| previous >= postings[0].doc) {
                return Err(Error::invariant(
                    "text v4 postings are not sorted across blocks",
                ));
            }
            previous_doc = postings.last().map(|posting| posting.doc);
            decoded = decoded
                .checked_add(postings.len() as u64)
                .ok_or_else(|| Error::invariant("text v4 posting count overflows"))?;
        }
        if decoded != entry.live_doc_freq {
            return Err(Error::invariant(
                "text v4 term posting count is inconsistent",
            ));
        }
        Ok(decoded)
    }

    async fn load_next_cursor_blocks(
        &self,
        cursors: &mut [PostingCursor],
        cursor_indices: &[usize],
        refill: Refill<'_>,
        postings_decoded: &mut usize,
        posting_blocks_fetched: &mut usize,
    ) -> Result<usize> {
        if cursor_indices.is_empty() {
            return Ok(0);
        }

        let mut jobs = Vec::<(usize, PostingBlockRef)>::with_capacity(cursor_indices.len());
        let mut compressed_blocks = Vec::<Option<Bytes>>::with_capacity(cursor_indices.len());
        // Blocks the decoded-block cache already holds: neither read nor
        // decoded again.
        let blocks = self.block_cache();
        let mut cached = Vec::<Option<Arc<PostingBlock>>>::with_capacity(cursor_indices.len());
        // `(job, block, byte range)` of every block in the read-ahead window
        // of each cursor whose next block was not read ahead. Requested block
        // by block so blocks already in the range cache are served from it;
        // the misses are still coalesced into a few large reads, all in one
        // store round.
        let mut reads = Vec::<(usize, usize, Range<u64>)>::new();
        // Jobs whose window read fills a gap in front of their queue.
        let mut gap_fills = Vec::<usize>::new();
        let mut previous = None;
        for &cursor_index in cursor_indices {
            if previous.is_some_and(|previous| previous >= cursor_index) {
                return Err(Error::invariant(
                    "text v4 posting cursor batch is not strictly increasing",
                ));
            }
            previous = Some(cursor_index);
            let cursor = cursors.get_mut(cursor_index).ok_or_else(|| {
                Error::invariant("text v4 posting cursor index leaves query plan")
            })?;
            // Release the previous block before fetching/decompressing the
            // next; `Vec::clear` would retain it beside compressed + raw +
            // decoded successors at every boundary.
            cursor.clear_postings();
            cursor.next_posting = 0;
            let block = cursor.next_block;
            let Some(reference) = cursor.blocks.get(block).cloned() else {
                cursor.clear_prefetched();
                continue;
            };
            cursor.next_block += 1;
            // Read-ahead blocks the block-max planner skipped are dropped.
            let mut prefetched = cursor.take_prefetched(block);
            let hit = self.cached_postings(blocks.as_ref(), &reference, cursor.keep_positions);
            if hit.is_some() {
                prefetched = None;
            } else if prefetched.is_none() {
                // 3.8: a block can be missing from a queue that holds later
                // ones (the first round skipped it while the decoded-block
                // cache held it, and the cache dropped it since). The window
                // read then stops at the first block still queued and goes in
                // front of it: a cursor never queues more than one window.
                // Appending a whole window behind the queue (3.8.0-rc) left
                // the block missing again at each such gap, and every gap
                // queued another window the search had not reserved.
                let queued_from = cursor.prefetched.front().map(|(index, _)| *index);
                #[cfg(test)]
                let queued_from = queued_from.filter(|_| !test_knobs::get().reread_queued);
                if queued_from.is_some() {
                    gap_fills.push(jobs.len());
                }
                let start = reference.wire.offset;
                let mut end = reference.wire.range()?.end;
                reads.push((jobs.len(), block, reference.wire.range()?));
                let mut last = block;
                while let Some(next) = cursor.blocks.get(last + 1) {
                    let next_range = next.wire.range()?;
                    if next_range.start != end
                        || next_range.end - start > cursor.readahead_bytes
                        || last - block + 1 >= MAX_READAHEAD_BLOCKS
                        || queued_from.is_some_and(|queued| last + 1 >= queued)
                    {
                        break;
                    }
                    end = next_range.end;
                    last += 1;
                    reads.push((jobs.len(), last, next_range));
                }
            }
            jobs.push((cursor_index, reference));
            compressed_blocks.push(prefetched);
            cached.push(hit);
        }
        if jobs.is_empty() {
            return Ok(0);
        }
        *posting_blocks_fetched = posting_blocks_fetched
            .checked_add(jobs.len())
            .ok_or_else(|| Error::invariant("text v4 fetched block count overflows"))?;

        // A round that goes to the store anyway also tops up the read-ahead
        // of the other active cursors that are below half their window
        // (3.8): otherwise each cursor paid one dependent round trip of its
        // own each time it ran past its window.
        let refills = match refill {
            Refill::Others(active) if !reads.is_empty() => {
                self.plan_cursor_refills(cursors, cursor_indices, active, blocks.as_ref())?
            }
            _ => Vec::new(),
        };
        let ranges = reads
            .iter()
            .map(|(_, _, range)| range.clone())
            .chain(refills.iter().map(|(_, _, range)| range.clone()))
            .collect::<Vec<_>>();
        let fetched = if ranges.is_empty() {
            Vec::new()
        } else {
            crate::cancel::check()?;
            crate::op_timing::note_search_round();
            tracing::debug!(
                target: "namidb::search_timing",
                kind = "cursor_window",
                reads = reads.len(),
                refills = refills.len(),
                bytes = ranges.iter().map(|range| range.end - range.start).sum::<u64>(),
                "text posting round"
            );
            self.source.read_blocks_coalesced(&ranges).await?
        };
        if fetched.len() != ranges.len() {
            return Err(Error::invariant(
                "text v4 source returned wrong posting block count",
            ));
        }
        let mut fetched = fetched;
        let refilled = fetched.split_off(reads.len());
        for ((cursor, block, range), bytes) in refills.into_iter().zip(refilled) {
            if bytes.len() as u64 != range.end - range.start {
                return Err(Error::invariant(
                    "text v4 source returned a short posting block",
                ));
            }
            cursors[cursor].push_prefetched(block, bytes);
        }
        let mut gap_blocks = Vec::<(usize, Vec<(usize, Bytes)>)>::new();
        for ((job, block, range), bytes) in reads.into_iter().zip(fetched) {
            if bytes.len() as u64 != range.end - range.start {
                return Err(Error::invariant(
                    "text v4 source returned a short posting block",
                ));
            }
            if compressed_blocks[job].is_none() {
                compressed_blocks[job] = Some(bytes);
            } else if gap_fills.binary_search(&job).is_ok() {
                match gap_blocks.last_mut() {
                    Some((known, blocks)) if *known == job => blocks.push((block, bytes)),
                    _ => gap_blocks.push((job, vec![(block, bytes)])),
                }
            } else {
                cursors[jobs[job].0].push_prefetched(block, bytes);
            }
        }
        for (job, blocks) in gap_blocks {
            cursors[jobs[job].0].prepend_prefetched(blocks);
        }
        let compressed_blocks = compressed_blocks
            .into_iter()
            .zip(&cached)
            .map(|(bytes, hit)| match (bytes, hit) {
                (_, Some(_)) => Ok(Bytes::new()),
                (Some(bytes), None) => Ok(bytes),
                (None, None) => Err(Error::invariant("text v4 posting block was not read")),
            })
            .collect::<Result<Vec<_>>>()?;
        let retained_batch_bytes = jobs
            .capacity()
            .saturating_mul(std::mem::size_of::<(usize, PostingBlockRef)>())
            .saturating_add(
                ranges
                    .capacity()
                    .saturating_mul(std::mem::size_of::<Range<u64>>()),
            )
            .saturating_add(
                compressed_blocks
                    .capacity()
                    .saturating_mul(std::mem::size_of::<Bytes>()),
            )
            // A read-ahead buffer is held by its slices: the current blocks
            // here, the rest in their cursors' queues (counted there).
            .saturating_add(compressed_blocks.iter().map(Bytes::len).sum::<usize>());
        let mut largest_raw_bytes = 0usize;
        for (((cursor_index, reference), compressed), hit) in
            jobs.into_iter().zip(compressed_blocks).zip(cached)
        {
            let decoded = match hit {
                Some(decoded) => decoded,
                None => {
                    let (decoded, raw_bytes) = self.decode_postings(
                        blocks.as_ref(),
                        &compressed,
                        &reference,
                        cursors[cursor_index].keep_positions,
                    )?;
                    largest_raw_bytes = largest_raw_bytes.max(raw_bytes);
                    *postings_decoded =
                        postings_decoded.checked_add(decoded.len()).ok_or_else(|| {
                            Error::invariant("text v4 decoded posting count overflows")
                        })?;
                    decoded
                }
            };
            cursors[cursor_index].set_postings(decoded);
            if let Some(target) = cursors[cursor_index].skip_through.take() {
                cursors[cursor_index].next_posting =
                    cursors[cursor_index].postings.seek_past(0, target);
                if cursors[cursor_index].next_posting == cursors[cursor_index].postings.len() {
                    return Err(Error::invariant(
                        "text v4 block-max seek target disagrees with posting metadata",
                    ));
                }
            }
        }
        Ok(retained_batch_bytes.saturating_add(largest_raw_bytes))
    }

    /// The read-ahead top-ups of one store round: `(cursor, block, byte
    /// range)` for every active cursor outside `due` whose read-ahead holds
    /// less than half its window, from its first block not yet read ahead,
    /// contiguous, up to its window. A cursor whose next block the
    /// decoded-block cache holds is left alone (a warm index needs no read).
    fn plan_cursor_refills(
        &self,
        cursors: &[PostingCursor],
        due: &[usize],
        active: Option<&[bool]>,
        blocks: Option<&block_cache::ObjectBlocks>,
    ) -> Result<Vec<(usize, usize, Range<u64>)>> {
        let mut refills = Vec::new();
        let mut due = due.iter().copied().peekable();
        for (index, cursor) in cursors.iter().enumerate() {
            while due.next_if(|due| *due < index).is_some() {}
            if due.next_if_eq(&index).is_some() || active.is_some_and(|active| !active[index]) {
                continue;
            }
            let window = cursor.readahead_bytes;
            let held = cursor.prefetched_bytes as u64;
            if held.saturating_mul(2) >= window {
                continue;
            }
            let first = cursor
                .prefetched
                .back()
                .map(|(block, _)| block + 1)
                .unwrap_or(0)
                .max(cursor.next_block);
            let Some(reference) = cursor.blocks.get(first) else {
                continue;
            };
            if blocks.is_some_and(|blocks| {
                blocks.holds_postings(
                    reference.wire.offset,
                    reference.wire.raw_xxh3,
                    cursor.keep_positions,
                )
            }) {
                continue;
            }
            let room = window - held;
            let start = reference.wire.offset;
            let mut end = start;
            for (block, reference) in cursor.blocks.iter().enumerate().skip(first) {
                let range = reference.wire.range()?;
                // The queue stays within the blocks a window may hold (its
                // bookkeeping is modeled for that many).
                if range.start != end
                    || range.end - start > room
                    || cursor.prefetched.len() + (block - first) >= MAX_READAHEAD_BLOCKS
                {
                    break;
                }
                end = range.end;
                refills.push((index, block, range));
            }
        }
        Ok(refills)
    }

    async fn load_filter_mask(
        &self,
        groups: &[(String, Vec<SearchFilterValue>)],
    ) -> Result<(Option<QueryMask>, usize, usize)> {
        let row_count = self.footer.doc_table.row_count;
        let mut combined: Option<QueryMask> = None;
        let mut applied = 0usize;
        let mut peak_live_bytes = 0usize;
        for (property, alternatives) in groups {
            let Ok(index) = self
                .footer
                .filters
                .binary_search_by(|candidate| candidate.property.as_str().cmp(property))
            else {
                continue;
            };
            let reference = &self.footer.filters[index];
            validate_filter_directory(reference, row_count)?;
            let selected = selected_filter_value_indices(reference, alternatives);
            let selected_bytes = selected
                .capacity()
                .saturating_mul(std::mem::size_of::<usize>());
            let mut group = QueryMaskUnionBuilder::new(row_count);
            for batch in selected.chunks(MAX_FILTER_RANGE_BATCH) {
                crate::cancel::check()?;
                let ranges = batch
                    .iter()
                    .map(|value_index| reference.values[*value_index].wire.range())
                    .collect::<Result<Vec<_>>>()?;
                let compressed_blocks = self.source.read_ranges(&ranges).await?;
                if compressed_blocks.len() != batch.len() {
                    return Err(Error::invariant(
                        "text v4 source returned wrong filter posting block count",
                    ));
                }
                let retained_batch_bytes = ranges
                    .capacity()
                    .saturating_mul(std::mem::size_of::<Range<u64>>())
                    .saturating_add(
                        compressed_blocks
                            .capacity()
                            .saturating_mul(std::mem::size_of::<Bytes>()),
                    )
                    .saturating_add(compressed_blocks.iter().map(Bytes::len).sum::<usize>());
                for (&value_index, compressed) in batch.iter().zip(compressed_blocks) {
                    let value = &reference.values[value_index];
                    let raw = decode_block(&compressed, &value.wire, "filter posting block")?;
                    let raw_bytes = raw.capacity();
                    let posting = decode_filter_query_mask(raw, value, row_count)?;
                    let posting_bytes = posting.resident_bytes();
                    let combined_bytes = combined
                        .as_ref()
                        .map(QueryMask::resident_bytes)
                        .unwrap_or(0);
                    peak_live_bytes = peak_live_bytes.max(
                        combined_bytes
                            .saturating_add(selected_bytes)
                            .saturating_add(group.resident_bytes())
                            .saturating_add(retained_batch_bytes)
                            .saturating_add(raw_bytes)
                            .saturating_add(posting_bytes),
                    );
                    let union_peak = group.absorb(posting)?;
                    peak_live_bytes = peak_live_bytes.max(
                        combined_bytes
                            .saturating_add(selected_bytes)
                            .saturating_add(retained_batch_bytes)
                            .saturating_add(union_peak),
                    );
                }
            }
            let (group, finish_peak) = group.finish()?;
            let combined_bytes = combined
                .as_ref()
                .map(QueryMask::resident_bytes)
                .unwrap_or(0);
            peak_live_bytes = peak_live_bytes.max(
                combined_bytes
                    .saturating_add(selected_bytes)
                    .saturating_add(finish_peak),
            );
            combined = Some(match combined {
                Some(mask) => {
                    peak_live_bytes = peak_live_bytes.max(
                        selected_bytes.saturating_add(query_mask_intersection_peak(&mask, &group)),
                    );
                    mask.intersect(group, row_count)?
                }
                None => group,
            });
            peak_live_bytes = peak_live_bytes.max(
                combined
                    .as_ref()
                    .map(QueryMask::resident_bytes)
                    .unwrap_or(0),
            );
            applied += 1;
        }
        Ok((combined, applied, peak_live_bytes))
    }

    /// The documents of this segment among `members` (sorted ascending,
    /// distinct NodeIds), as an ordinal mask a scorer ANDs with its filter
    /// mask (3.6 c-v2). Resolved through the version table: a member this
    /// segment holds live maps to its payload ordinal, which is its
    /// document ordinal; suppressed and absent members map to nothing.
    /// Ordinals must rise with the members (the document table is
    /// NodeId-sorted), so a version table that disagrees with the document
    /// table is an invariant error (the caller falls back), never a wrong
    /// mask.
    pub async fn member_mask(&self, members: &[[u8; 16]]) -> Result<TextV4MemberMask> {
        let row_count = self.footer.doc_table.row_count;
        if members.windows(2).any(|pair| pair[0] >= pair[1]) {
            return Err(Error::invariant(
                "text v4 member mask needs sorted distinct members",
            ));
        }
        let mut ordinals: Vec<u64> = Vec::new();
        for chunk in members.chunks(MEMBER_MASK_PROBE_BATCH) {
            crate::cancel::check()?;
            let versions = self.version_reader.point_probe_many(chunk).await?;
            if versions.len() != chunk.len() {
                return Err(Error::invariant(
                    "text v4 member probe returned the wrong record count",
                ));
            }
            for (member, version) in chunk.iter().zip(versions) {
                let Some(version) = version else {
                    continue;
                };
                if version.node_id != *member {
                    return Err(Error::invariant(
                        "text v4 member probe returned another node's version",
                    ));
                }
                let SearchVersionOperation::Live { payload_ordinal } = version.operation else {
                    continue;
                };
                if payload_ordinal >= row_count
                    || ordinals.last().is_some_and(|last| *last >= payload_ordinal)
                {
                    return Err(Error::invariant(
                        "text v4 member ordinals disagree with the document table",
                    ));
                }
                ordinals.push(payload_ordinal);
            }
        }
        let members_found = ordinals.len();
        Ok(TextV4MemberMask {
            mask: QueryMask::from_sorted_sparse(ordinals, row_count)?,
            row_count,
            members_found,
        })
    }

    /// `allowed` (the filter-group mask, `None` = every document) ANDed
    /// with `members`, when given.
    fn restrict_to_members(
        &self,
        allowed: Option<QueryMask>,
        members: Option<&TextV4MemberMask>,
    ) -> Result<Option<QueryMask>> {
        let Some(members) = members else {
            return Ok(allowed);
        };
        let row_count = self.footer.doc_table.row_count;
        if members.row_count != row_count {
            return Err(Error::invariant(
                "text v4 member mask belongs to another segment",
            ));
        }
        let restricted = match allowed {
            None => members.mask.clone(),
            Some(allowed) => allowed.intersect(members.mask.clone(), row_count)?,
        };
        Ok(Some(restricted))
    }

    async fn read_doc_records(&self, ordinals: &[u64]) -> Result<Vec<DocRecord>> {
        let mut records = Vec::with_capacity(ordinals.len());
        for chunk in ordinals.chunks(MAX_DOC_BATCH) {
            for ordinal in chunk {
                // Bounds-checks every ordinal before any read.
                self.doc_record_range(*ordinal)?;
            }
            // The table is read in fixed aligned chunks (cached whole), so
            // the records of one query share a few reads and a warmed table
            // answers from the range cache.
            let mut chunk_ids = chunk
                .iter()
                .map(|ordinal| ordinal / DOC_TABLE_CHUNK_RECORDS)
                .collect::<Vec<_>>();
            chunk_ids.sort_unstable();
            chunk_ids.dedup();
            let ranges = chunk_ids
                .iter()
                .map(|chunk_id| self.doc_table_chunk_range(*chunk_id))
                .collect::<Result<Vec<_>>>()?;
            let bodies = self.source.read_blocks_coalesced(&ranges).await?;
            if bodies.len() != ranges.len() {
                return Err(Error::invariant(
                    "text v4 source returned wrong document table chunk count",
                ));
            }
            for ordinal in chunk {
                let index = chunk_ids
                    .binary_search(&(ordinal / DOC_TABLE_CHUNK_RECORDS))
                    .map_err(|_| Error::invariant("text v4 document chunk lost"))?;
                let body = &bodies[index];
                let start = usize::try_from(
                    (ordinal % DOC_TABLE_CHUNK_RECORDS).saturating_mul(DOC_RECORD_LEN),
                )
                .map_err(|_| Error::invariant("text v4 document offset overflows"))?;
                let end = start + DOC_RECORD_LEN as usize;
                if body.len() < end {
                    return Err(Error::invariant("text v4 document table chunk is short"));
                }
                records.push(decode_doc_record(&body[start..end])?);
            }
        }
        Ok(records)
    }

    /// Object range of doc-table chunk `chunk_id` (the last one is short).
    fn doc_table_chunk_range(&self, chunk_id: u64) -> Result<Range<u64>> {
        let rows = self.footer.doc_table.row_count;
        let first = chunk_id
            .checked_mul(DOC_TABLE_CHUNK_RECORDS)
            .filter(|first| *first < rows)
            .ok_or_else(|| Error::invariant("text v4 document chunk leaves table"))?;
        let last = first.saturating_add(DOC_TABLE_CHUNK_RECORDS).min(rows);
        let start = self
            .footer
            .doc_table
            .offset
            .checked_add(first * DOC_RECORD_LEN)
            .ok_or_else(|| Error::invariant("text v4 document offset overflows"))?;
        Ok(start..start + (last - first) * DOC_RECORD_LEN)
    }

    /// Read-path metadata of this segment that every query touches, warmed
    /// into the shared range cache: see [`Self::prefetch_read_metadata_partial`]
    /// (the default) and [`Self::prefetch_read_metadata_all_or_nothing`]
    /// (`NAMIDB_TEXT_PREFETCH=legacy`). Returns the bytes warmed.
    pub async fn prefetch_read_metadata(&self, budget: u64) -> Result<u64> {
        if crate::warm::text_prefetch_partial() {
            Ok(self.prefetch_read_metadata_partial(budget).await?.total())
        } else {
            self.prefetch_read_metadata_all_or_nothing(budget).await
        }
    }

    /// The term dictionary, then the version table, then the document
    /// table, each warmed when it fits what is left of `budget` (a large
    /// base whose document table does not fit still gets the dictionary
    /// every query and the posting-head walk need). Each is read as exact
    /// blocks coalesced into a few large reads; dictionary blocks and
    /// version pages are checksum-validated before they count.
    pub async fn prefetch_read_metadata_partial(
        &self,
        budget: u64,
    ) -> Result<TextV4MetadataPrefetch> {
        let span_bytes = |ranges: &[Range<u64>]| {
            ranges
                .iter()
                .map(|range| range.end - range.start)
                .sum::<u64>()
        };
        let dictionary = self
            .footer
            .dictionary
            .iter()
            .map(|reference| reference.wire.range())
            .collect::<Result<Vec<_>>>()?;
        let mut report = TextV4MetadataPrefetch::default();
        let mut remaining = budget;
        let dictionary_bytes = span_bytes(&dictionary);
        if dictionary_bytes <= remaining {
            if dictionary_bytes > 0 {
                let bodies = self.source.read_blocks_warm(&dictionary).await?;
                for (reference, body) in self.footer.dictionary.iter().zip(&bodies) {
                    decode_block(body, &reference.wire, "dictionary block")?;
                }
            }
            report.dictionary_bytes = dictionary_bytes;
            report.dictionary_resident = true;
            remaining -= dictionary_bytes;
        } else {
            report.skipped = true;
        }
        let pages = self.version_reader.page_ranges()?;
        let version_bytes = span_bytes(&pages);
        if version_bytes <= remaining {
            if version_bytes > 0 {
                crate::cancel::check()?;
                let bodies = self.source.read_blocks_warm(&pages).await?;
                self.version_reader.validate_pages(&bodies)?;
            }
            report.version_bytes = version_bytes;
            remaining -= version_bytes;
        } else {
            report.skipped = true;
        }
        let rows = self.footer.doc_table.row_count;
        let doc_chunks = (0..rows.div_ceil(DOC_TABLE_CHUNK_RECORDS))
            .map(|chunk_id| self.doc_table_chunk_range(chunk_id))
            .collect::<Result<Vec<_>>>()?;
        let doc_table_bytes = span_bytes(&doc_chunks);
        if doc_table_bytes <= remaining {
            if doc_table_bytes > 0 {
                crate::cancel::check()?;
                self.source.read_blocks_warm(&doc_chunks).await?;
            }
            report.doc_table_bytes = doc_table_bytes;
        } else {
            report.skipped = true;
        }
        crate::warm::note_text_metadata(
            report.dictionary_bytes,
            report.version_bytes,
            report.doc_table_bytes,
            report.skipped,
        );
        Ok(report)
    }

    /// The 3.5.4 warm-up: the dictionary, the document table and the
    /// version table together, or nothing (0) when they would exceed
    /// `budget`.
    pub async fn prefetch_read_metadata_all_or_nothing(&self, budget: u64) -> Result<u64> {
        let dictionary = self
            .footer
            .dictionary
            .iter()
            .map(|reference| reference.wire.range())
            .collect::<Result<Vec<_>>>()?;
        let rows = self.footer.doc_table.row_count;
        let doc_chunks = (0..rows.div_ceil(DOC_TABLE_CHUNK_RECORDS))
            .map(|chunk_id| self.doc_table_chunk_range(chunk_id))
            .collect::<Result<Vec<_>>>()?;
        let pages = self.version_reader.page_ranges()?;
        let total = dictionary
            .iter()
            .chain(&doc_chunks)
            .chain(&pages)
            .map(|range| range.end - range.start)
            .sum::<u64>();
        if total == 0 || total > budget {
            return Ok(0);
        }
        let bodies = self.source.read_blocks_warm(&dictionary).await?;
        for (reference, body) in self.footer.dictionary.iter().zip(&bodies) {
            decode_block(body, &reference.wire, "dictionary block")?;
        }
        drop(bodies);
        self.source.read_blocks_warm(&doc_chunks).await?;
        let bodies = self.source.read_blocks_warm(&pages).await?;
        self.version_reader.validate_pages(&bodies)?;
        Ok(total)
    }

    /// Warm the head of each term's posting list into the range cache: its
    /// first block, and the blocks after it within [`HEAD_WINDOW_BYTES`].
    /// Terms go in descending document frequency (ties: dictionary order)
    /// until `budget` is spent: long lists are the ones a new query reads in
    /// several dependent rounds, while a rare term's single block is read in
    /// the query's first round anyway. Blocks are checksum-validated.
    /// Returns the bytes warmed.
    ///
    /// The dictionary is read in chunks of at most
    /// [`HEAD_DICTIONARY_CHUNK_BYTES`] (one coalesced read each, cache hits
    /// once [`Self::prefetch_read_metadata_partial`] warmed it), and only the
    /// best candidates that fit `budget` are kept while it is walked (at most
    /// [`MAX_HEAD_CANDIDATES`]), so memory is bounded by the budget, not the
    /// vocabulary. The selection equals [`Self::prefetch_posting_heads_legacy`]'s
    /// whenever the candidate cap is not reached; with it, a shorter prefix
    /// of the same order.
    pub async fn prefetch_posting_heads(&self, budget: u64) -> Result<u64> {
        self.posting_heads_walk(budget, HEAD_DICTIONARY_CHUNK_BYTES)
            .await
            .map(|(warmed, _)| warmed)
    }

    /// [`Self::prefetch_posting_heads`] with dictionary chunks of
    /// `chunk_bytes`; also returns the dictionary reads it issued.
    async fn posting_heads_walk(&self, budget: u64, chunk_bytes: u64) -> Result<(u64, u64)> {
        if budget == 0 || self.footer.dictionary.is_empty() {
            return Ok((0, 0));
        }
        let ranges = self
            .footer
            .dictionary
            .iter()
            .map(|reference| reference.wire.range())
            .collect::<Result<Vec<_>>>()?;
        let mut selector = HeadSelector::new(budget, MAX_HEAD_CANDIDATES);
        let mut dictionary_reads = 0u64;
        for group in crate::warm::span_groups(&ranges, chunk_bytes) {
            crate::cancel::check()?;
            let bodies = self.source.read_blocks_warm(&ranges[group.clone()]).await?;
            dictionary_reads += 1;
            if bodies.len() != group.len() {
                return Err(Error::invariant(
                    "text v4 source returned wrong dictionary block count",
                ));
            }
            for (dictionary_index, body) in group.zip(&bodies) {
                let entries =
                    self.decode_dictionary_block(body, &self.footer.dictionary[dictionary_index])?;
                let dictionary_index = u32::try_from(dictionary_index)
                    .map_err(|_| Error::invariant("text v4 dictionary index overflows"))?;
                for (entry_index, entry) in entries.iter().enumerate() {
                    let bytes = posting_head(&entry.blocks)?
                        .map(|range| range.end - range.start)
                        .unwrap_or(0);
                    if bytes == 0 || entry.live_doc_freq == 0 {
                        continue;
                    }
                    selector.offer(HeadCandidate {
                        doc_freq: entry.live_doc_freq,
                        bytes,
                        dictionary: dictionary_index,
                        entry: u32::try_from(entry_index)
                            .map_err(|_| Error::invariant("text v4 dictionary entry overflows"))?,
                    });
                }
                tokio::task::consume_budget().await;
            }
        }
        let selected = selector.into_selected();
        // The selected entries' head blocks, block by block in dictionary
        // order: re-read only the dictionary blocks that hold a selected
        // entry, again chunked (cache hits when the dictionary is resident).
        let mut blocks_with_selection = selected
            .iter()
            .map(|(dictionary_index, _)| *dictionary_index as usize)
            .collect::<Vec<_>>();
        blocks_with_selection.dedup();
        let selected_ranges = blocks_with_selection
            .iter()
            .map(|index| ranges[*index].clone())
            .collect::<Vec<_>>();
        let mut warmed = 0u64;
        let mut batch = Vec::<(Range<u64>, u32)>::new();
        let mut batch_bytes = 0u64;
        let mut next = 0usize;
        for group in crate::warm::span_groups(&selected_ranges, chunk_bytes) {
            crate::cancel::check()?;
            let bodies = self
                .source
                .read_blocks_warm(&selected_ranges[group.clone()])
                .await?;
            dictionary_reads += 1;
            if bodies.len() != group.len() {
                return Err(Error::invariant(
                    "text v4 source returned wrong dictionary block count",
                ));
            }
            for (position, body) in group.zip(&bodies) {
                let dictionary_index = blocks_with_selection[position];
                let entries =
                    self.decode_dictionary_block(body, &self.footer.dictionary[dictionary_index])?;
                while next < selected.len() && selected[next].0 as usize == dictionary_index {
                    let entry = entries.get(selected[next].1 as usize).ok_or_else(|| {
                        Error::invariant("text v4 selected head leaves its dictionary block")
                    })?;
                    next += 1;
                    let Some(head) = posting_head(&entry.blocks)? else {
                        continue;
                    };
                    for block in &entry.blocks {
                        let range = block.wire.range()?;
                        if range.start < head.start || range.end > head.end {
                            break;
                        }
                        batch_bytes += range.end - range.start;
                        batch.push((range, block.wire.compressed_crc32));
                    }
                    if batch_bytes >= HEAD_PREFETCH_BATCH_BYTES {
                        warmed += self.read_posting_head_batch(&mut batch).await?;
                        batch_bytes = 0;
                    }
                }
                tokio::task::consume_budget().await;
            }
        }
        warmed += self.read_posting_head_batch(&mut batch).await?;
        crate::warm::note_text_head_dictionary_reads(dictionary_reads);
        Ok((warmed, dictionary_reads))
    }

    /// The 3.5.4 posting-head warm-up: every dictionary block read on its
    /// own (one request per block when the dictionary is not cached), and
    /// every candidate kept until the end.
    pub async fn prefetch_posting_heads_legacy(&self, budget: u64) -> Result<u64> {
        if budget == 0 || self.footer.dictionary.is_empty() {
            return Ok(0);
        }
        // `(document frequency, head bytes, dictionary block, entry)`.
        let mut candidates = Vec::<(u64, u64, u32, u32)>::new();
        for (dictionary_index, reference) in self.footer.dictionary.iter().enumerate() {
            crate::cancel::check()?;
            let entries = self.read_dictionary_entries(reference).await?;
            for (entry_index, entry) in entries.iter().enumerate() {
                let bytes = posting_head(&entry.blocks)?
                    .map(|range| range.end - range.start)
                    .unwrap_or(0);
                if bytes == 0 || entry.live_doc_freq == 0 {
                    continue;
                }
                candidates.push((
                    entry.live_doc_freq,
                    bytes,
                    u32::try_from(dictionary_index)
                        .map_err(|_| Error::invariant("text v4 dictionary index overflows"))?,
                    u32::try_from(entry_index)
                        .map_err(|_| Error::invariant("text v4 dictionary entry overflows"))?,
                ));
            }
        }
        let selected = legacy_head_selection(candidates, budget);
        let mut warmed = 0u64;
        let mut batch = Vec::<(Range<u64>, u32)>::new();
        let mut batch_bytes = 0u64;
        let mut index = 0;
        while index < selected.len() {
            let dictionary_index = selected[index].0;
            let entries = self
                .read_dictionary_entries(&self.footer.dictionary[dictionary_index as usize])
                .await?;
            while index < selected.len() && selected[index].0 == dictionary_index {
                let entry = &entries[selected[index].1 as usize];
                let Some(head) = posting_head(&entry.blocks)? else {
                    index += 1;
                    continue;
                };
                for block in &entry.blocks {
                    let range = block.wire.range()?;
                    if range.start < head.start || range.end > head.end {
                        break;
                    }
                    batch_bytes += range.end - range.start;
                    batch.push((range, block.wire.compressed_crc32));
                }
                index += 1;
                if batch_bytes >= HEAD_PREFETCH_BATCH_BYTES {
                    warmed += self.read_posting_head_batch(&mut batch).await?;
                    batch_bytes = 0;
                }
            }
        }
        warmed += self.read_posting_head_batch(&mut batch).await?;
        Ok(warmed)
    }

    async fn read_dictionary_entries(
        &self,
        reference: &DictionaryBlockRef,
    ) -> Result<Vec<TermEntry>> {
        let compressed = self
            .source
            .read_blocks_coalesced(&[reference.wire.range()?])
            .await?
            .pop()
            .ok_or_else(|| Error::invariant("text v4 source returned no dictionary block"))?;
        self.decode_dictionary_block(&compressed, reference)
    }

    async fn read_posting_head_batch(&self, batch: &mut Vec<(Range<u64>, u32)>) -> Result<u64> {
        if batch.is_empty() {
            return Ok(0);
        }
        crate::cancel::check()?;
        let ranges = batch
            .iter()
            .map(|(range, _)| range.clone())
            .collect::<Vec<_>>();
        let bodies = self.source.read_blocks_warm(&ranges).await?;
        if bodies.len() != ranges.len() {
            return Err(Error::invariant(
                "text v4 source returned wrong posting head count",
            ));
        }
        let mut bytes = 0u64;
        for ((range, crc), body) in batch.iter().zip(&bodies) {
            if body.len() as u64 != range.end - range.start || crc32fast::hash(body) != *crc {
                return Err(Error::invariant("text v4 posting block checksum mismatch"));
            }
            bytes += range.end - range.start;
        }
        batch.clear();
        Ok(bytes)
    }

    fn doc_record_range(&self, ordinal: u64) -> Result<Range<u64>> {
        if ordinal >= self.footer.doc_table.row_count {
            return Err(Error::invariant("text v4 document ordinal leaves table"));
        }
        let start = self
            .footer
            .doc_table
            .offset
            .checked_add(
                ordinal
                    .checked_mul(DOC_RECORD_LEN)
                    .ok_or_else(|| Error::invariant("text v4 document offset overflows"))?,
            )
            .ok_or_else(|| Error::invariant("text v4 document offset overflows"))?;
        Ok(start..start + DOC_RECORD_LEN)
    }
}

#[derive(Debug)]
struct RankedOrdinal {
    doc: u64,
    score: f64,
}

impl PartialEq for RankedOrdinal {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

impl Eq for RankedOrdinal {}

impl PartialOrd for RankedOrdinal {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Heap root is the worst retained score, then the largest NodeId ordinal.
impl Ord for RankedOrdinal {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .score
            .total_cmp(&self.score)
            .then_with(|| self.doc.cmp(&other.doc))
    }
}

/// Per-thread overrides for this module's tests (a `#[tokio::test]` runs its
/// future on the test's own thread, so tests do not see each other's).
#[cfg(test)]
mod test_knobs {
    use std::cell::Cell;

    #[derive(Debug, Clone, Copy, Default)]
    pub(super) struct Knobs {
        pub(super) maxscore_max_terms: Option<usize>,
        pub(super) query_prefetch_bytes: Option<u64>,
        pub(super) refill_off: bool,
        pub(super) window_bytes: Option<u64>,
        pub(super) first_round_off: bool,
        pub(super) walk_limit: Option<u64>,
        pub(super) bulk_scorer: Option<bool>,
        /// Caps the read-ahead a block-max search is granted (3.8).
        pub(super) readahead_grant: Option<usize>,
        /// The 3.8.0-rc cursor load: a block missing from the read-ahead
        /// queue re-reads a whole window behind the blocks still queued.
        pub(super) reread_queued: bool,
        /// 3.8.0: the window scorer walks every candidate of a phrase query
        /// (no skip to the next document holding every phrase term).
        pub(super) phrase_skip_off: bool,
    }

    thread_local! {
        static KNOBS: Cell<Knobs> = const {
            Cell::new(Knobs {
                maxscore_max_terms: None,
                query_prefetch_bytes: None,
                refill_off: false,
                window_bytes: None,
                first_round_off: false,
                walk_limit: None,
                bulk_scorer: None,
                readahead_grant: None,
                reread_queued: false,
                phrase_skip_off: false,
            })
        };
    }

    pub(super) fn get() -> Knobs {
        KNOBS.with(Cell::get)
    }

    pub(super) fn set(knobs: Knobs) {
        KNOBS.with(|cell| cell.set(knobs));
    }
}

/// Whether a store round of [`TextV4Reader::load_next_cursor_blocks`] also
/// tops up the read-ahead of the cursors it does not load.
#[derive(Clone, Copy)]
enum Refill<'a> {
    Off,
    /// The other cursors that are active (all of them for `None`).
    Others(Option<&'a [bool]>),
}

/// A lower bound on the next document of the active cursors that hold no
/// decoded block, kept across scored documents so the block-max loop looks
/// at its cursors only when one of them may be due.
///
/// Invalid until a full pass sets it. Afterwards it stays a lower bound as
/// long as every cursor that drops its block reports its next document
/// ([`Self::unloaded`]); anything else that moves cursors or changes the
/// active set (pruning, a MaxScore partition) invalidates it.
#[derive(Debug, Default)]
struct UnloadedFrontier {
    /// `None`: unknown. `Some(None)`: no unloaded active cursor.
    known: Option<Option<u64>>,
}

impl UnloadedFrontier {
    fn lower_bound(&self) -> Option<Option<u64>> {
        self.known
    }

    fn set(&mut self, min: Option<u64>) {
        self.known = Some(min);
    }

    fn invalidate(&mut self) {
        self.known = None;
    }

    /// A cursor dropped its block; `next` is its next document (`None`
    /// when its list is done).
    fn unloaded(&mut self, next: Option<u64>) {
        if let (Some(known), Some(next)) = (self.known.as_mut(), next) {
            *known = Some(known.map_or(next, |min| min.min(next)));
        }
    }
}

fn rebuild_cursor_heap(cursors: &[PostingCursor], heap: &mut BinaryHeap<CursorHead>) {
    heap.clear();
    for (cursor, state) in cursors.iter().enumerate() {
        if let Some(posting) = state.current() {
            heap.push(CursorHead {
                doc: posting.doc,
                cursor,
            });
        }
    }
}

/// What [`skip_to_phrase_candidates`] did.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PhraseSkip {
    /// A phrase term's list is done: no later document can match.
    Exhausted,
    /// Every cursor moved past documents that lack a phrase term.
    Skipped,
    /// The next document may hold every phrase term.
    Stay,
}

/// Move every cursor past the documents that cannot match the query's
/// phrases. A phrase matches only in a document that holds each of its
/// terms, and each phrase cursor's next document is at least its
/// [`PostingCursor::potential_doc`], so no document below the largest of
/// those can match: such a document is never scored (the phrase check
/// rejects it), and skipping it changes neither the hits nor their scores.
/// Blocks that lie wholly below it are dropped unread (their positions are
/// never decoded).
fn skip_to_phrase_candidates(
    cursors: &mut [PostingCursor],
    phrase_cursors: &[usize],
    posting_blocks_skipped: &mut usize,
) -> Result<PhraseSkip> {
    let mut target = 0u64;
    for &index in phrase_cursors {
        let Some(doc) = cursors[index].potential_doc() else {
            return Ok(PhraseSkip::Exhausted);
        };
        target = target.max(doc);
    }
    let Some(window_start) = cursors
        .iter()
        .filter_map(PostingCursor::potential_doc)
        .min()
    else {
        return Ok(PhraseSkip::Exhausted);
    };
    if window_start >= target {
        return Ok(PhraseSkip::Stay);
    }
    // `target > window_start >= 0`, so `target - 1` cannot underflow.
    let through = target - 1;
    for cursor in cursors.iter_mut() {
        cursor.advance_loaded_through(through);
        cursor.skip_unloaded_through(through, posting_blocks_skipped)?;
    }
    Ok(PhraseSkip::Skipped)
}

fn try_prune_block_window(
    cursors: &mut [PostingCursor],
    top_k: &BinaryHeap<RankedOrdinal>,
    posting_blocks_skipped: &mut usize,
) -> Result<bool> {
    let Some(threshold) = top_k.peek().map(|ranked| ranked.score) else {
        return Ok(false);
    };
    if !threshold.is_finite() || threshold <= 0.0 {
        return Ok(false);
    }
    let Some(window_start) = cursors
        .iter()
        .filter_map(PostingCursor::potential_doc)
        .min()
    else {
        return Ok(false);
    };
    let window_end = cursors
        .iter()
        .filter_map(PostingCursor::current_block)
        .map(|block| block.last_doc)
        .min()
        .ok_or_else(|| Error::invariant("text v4 block-max window has no posting block"))?;
    if window_start > window_end {
        return Err(Error::invariant(
            "text v4 block-max window boundaries are inconsistent",
        ));
    }
    let mut upper_bound = 0.0f64;
    for cursor in cursors.iter() {
        if cursor.potential_doc().is_some_and(|doc| doc <= window_end) {
            let bound = cursor.current_block_upper_bound().ok_or_else(|| {
                Error::invariant("text v4 block-max cursor lost an authenticated upper bound")
            })?;
            upper_bound = next_up_nonnegative(upper_bound + bound).ok_or_else(|| {
                Error::invariant("text v4 block-max upper-bound sum became non-finite")
            })?;
        }
    }
    // Strictness is part of correctness: at equality, an unseen lower
    // document ordinal can displace the current worst retained hit.
    if upper_bound >= threshold {
        return Ok(false);
    }
    for cursor in cursors {
        cursor.advance_loaded_through(window_end);
        cursor.skip_unloaded_through(window_end, posting_blocks_skipped)?;
    }
    Ok(true)
}

fn validate_build_configuration<W: Seek>(
    writer: &mut W,
    state: &SearchLsmState,
    context: &mut TextV4BuildContext,
    options: TextV4BuildOptions,
) -> Result<()> {
    if writer.stream_position()? != 0 {
        return Err(Error::invariant(
            "text v4 object writer must start at offset zero",
        ));
    }
    if state.kind != SearchLsmKind::Text
        || state.generation_id.is_nil()
        || state.index_name.is_empty()
        || context.sst_id.is_nil()
    {
        return Err(Error::invariant(
            "text v4 build context disagrees with text generation",
        ));
    }
    if options.postings_per_block == 0 || options.terms_per_dictionary_block == 0 {
        return Err(Error::invariant(
            "text v4 block cardinalities must be positive",
        ));
    }
    validate_event_ranges(&context.event_ranges)?;
    context.complete_filter_properties.sort();
    context.complete_filter_properties.dedup();
    if context
        .complete_filter_properties
        .iter()
        .any(|property| property.is_empty())
    {
        return Err(Error::invariant(
            "text v4 complete filter property is empty",
        ));
    }
    Ok(())
}

fn validate_event_ranges(ranges: &[SearchEventRange]) -> Result<()> {
    if ranges.is_empty()
        || ranges.iter().any(|range| !range.is_valid())
        || ranges.windows(2).any(|pair| pair[0].end > pair[1].start)
    {
        return Err(Error::invariant(
            "search delta event ranges are empty, invalid, or overlapping",
        ));
    }
    Ok(())
}

fn prepare_payload(payload: &TextV4Payload, analyzer: TextAnalyzer) -> Result<PreparedPayload> {
    if payload.filters.keys().any(|property| property.is_empty()) {
        return Err(Error::invariant("native-filter property name is empty"));
    }
    Ok(PreparedPayload {
        tokens: tokenize_with(analyzer, &payload.text),
        filters: payload.filters.clone(),
    })
}

fn prepared_payload_fingerprint(payload: &PreparedPayload) -> Result<u64> {
    let encoded = serialize_bounded(payload, MAX_RAW_BLOCK_BYTES, "text payload fingerprint")?;
    let mut material = Vec::with_capacity(PAYLOAD_FINGERPRINT_DOMAIN.len() + encoded.len());
    material.extend_from_slice(PAYLOAD_FINGERPRINT_DOMAIN);
    material.extend_from_slice(&encoded);
    Ok(non_zero_xxh3(&material))
}

#[cfg(test)]
fn build_filter_postings(
    property: &str,
    row_count: u64,
    effective: &[EffectiveMutation],
) -> Result<BTreeMap<SearchFilterValue, Vec<u64>>> {
    let words = bitmap_words(row_count)?;
    let mut postings = BTreeMap::<SearchFilterValue, Vec<u64>>::new();
    let mut ordinal = 0u64;
    for mutation in effective {
        let Some(after) = &mutation.after else {
            continue;
        };
        if let Some(value) = after.filters.get(property) {
            let bitmap = postings
                .entry(value.clone())
                .or_insert_with(|| vec![0; words]);
            set_bitmap(bitmap, ordinal)?;
        }
        ordinal += 1;
    }
    if ordinal != row_count {
        return Err(Error::invariant(
            "text v4 filter ordinal accounting diverged",
        ));
    }
    Ok(postings)
}

fn validate_filter_directory(reference: &FilterBlockRef, row_count: u64) -> Result<()> {
    let words = bitmap_words(row_count)?;
    if reference.property.is_empty()
        || reference.row_count != row_count
        || reference
            .values
            .windows(2)
            .any(|pair| pair[0].value >= pair[1].value)
    {
        return Err(Error::invariant("text v4 filter directory is inconsistent"));
    }
    let dense_len = words
        .checked_mul(std::mem::size_of::<u64>())
        .ok_or_else(|| Error::invariant("text v4 filter bitmap length overflows"))?;
    for value in &reference.values {
        if value.cardinality == 0 || value.cardinality > row_count {
            return Err(Error::invariant(
                "text v4 filter cardinality is inconsistent",
            ));
        }
        match value.encoding {
            FilterPostingEncoding::SparseDeltaVarint => {
                if value.wire.raw_len == 0
                    || u64::from(value.wire.raw_len) > value.cardinality.saturating_mul(10)
                {
                    return Err(Error::invariant(
                        "text v4 sparse filter posting length is inconsistent",
                    ));
                }
            }
            FilterPostingEncoding::DenseBitmap => {
                if usize::try_from(value.wire.raw_len).ok() != Some(dense_len) {
                    return Err(Error::invariant(
                        "text v4 dense filter posting length is inconsistent",
                    ));
                }
            }
        }
        validate_block_limits(&value.wire)?;
    }
    Ok(())
}

fn decode_filter_query_mask(
    raw: Vec<u8>,
    reference: &FilterValueRef,
    row_count: u64,
) -> Result<QueryMask> {
    match reference.encoding {
        FilterPostingEncoding::SparseDeltaVarint => {
            let capacity = usize::try_from(reference.cardinality)
                .map_err(|_| Error::invariant("text v4 filter cardinality exceeds usize"))?;
            let mut ordinals = Vec::with_capacity(capacity);
            let mut cursor = 0usize;
            let mut previous = 0u64;
            for index in 0..reference.cardinality {
                let delta = decode_u64_varint(&raw, &mut cursor)?;
                if index > 0 && delta == 0 {
                    return Err(Error::invariant(
                        "text v4 sparse filter ordinals are not increasing",
                    ));
                }
                let ordinal = previous
                    .checked_add(delta)
                    .ok_or_else(|| Error::invariant("text v4 filter ordinal overflows"))?;
                if ordinal >= row_count {
                    return Err(Error::invariant(
                        "text v4 sparse filter ordinal leaves document table",
                    ));
                }
                ordinals.push(ordinal);
                previous = ordinal;
            }
            if cursor != raw.len() {
                return Err(Error::invariant(
                    "text v4 sparse filter posting has trailing bytes",
                ));
            }
            Ok(QueryMask::Sparse(ordinals))
        }
        FilterPostingEncoding::DenseBitmap => {
            let expected = bitmap_words(row_count)?
                .checked_mul(std::mem::size_of::<u64>())
                .ok_or_else(|| Error::invariant("text v4 filter bitmap length overflows"))?;
            if raw.len() != expected {
                return Err(Error::invariant(
                    "text v4 dense filter bitmap length is inconsistent",
                ));
            }
            let count = raw
                .iter()
                .map(|byte| u64::from(byte.count_ones()))
                .sum::<u64>();
            let remainder = row_count % 64;
            let last_word = raw
                .as_chunks::<8>()
                .0
                .last()
                .map(|bytes| u64::from_le_bytes(*bytes))
                .unwrap_or(0);
            if remainder != 0 && last_word & (!0u64 << remainder) != 0
                || count != reference.cardinality
            {
                return Err(Error::invariant(
                    "text v4 dense filter bitmap/cardinality is inconsistent",
                ));
            }
            Ok(QueryMask::Dense(raw))
        }
    }
}

fn dense_mask_bytes(row_count: u64) -> Result<usize> {
    bitmap_words(row_count)?
        .checked_mul(std::mem::size_of::<u64>())
        .ok_or_else(|| Error::invariant("text v4 query bitmap length overflows"))
}

/// Resolve caller alternatives to sorted, distinct footer indices without
/// cloning filter values or building a tree node per alternative. Memory is
/// proportional to the already-present request, never to the filter corpus.
fn selected_filter_value_indices(
    reference: &FilterBlockRef,
    alternatives: &[SearchFilterValue],
) -> Vec<usize> {
    let mut selected = Vec::with_capacity(alternatives.len().min(reference.values.len()));
    for value in alternatives {
        if let Ok(index) = reference
            .values
            .binary_search_by(|candidate| candidate.value.cmp(value))
        {
            selected.push(index);
        }
    }
    selected.sort_unstable();
    selected.dedup();
    selected
}

/// Conservative allocation high-water for exact AND of two query masks.
fn query_mask_intersection_peak(left: &QueryMask, right: &QueryMask) -> usize {
    let left_bytes = left.resident_bytes();
    let right_bytes = right.resident_bytes();
    let output_bytes = match (left, right) {
        (QueryMask::Sparse(left), QueryMask::Sparse(right)) => left
            .len()
            .min(right.len())
            .saturating_mul(std::mem::size_of::<u64>()),
        (QueryMask::Dense(_), QueryMask::Sparse(_))
        | (QueryMask::Sparse(_), QueryMask::Dense(_)) => 0,
        // Dense∩dense is in-place, but adaptive sparsification may allocate a
        // second representation before the dense input is released.
        (QueryMask::Dense(left), QueryMask::Dense(_)) => left.capacity(),
    };
    left_bytes
        .saturating_add(right_bytes)
        .saturating_add(output_bytes)
}

fn set_dense_filter_bit_bytes(bitmap: &mut [u8], ordinal: u64, row_count: u64) -> Result<()> {
    if ordinal >= row_count {
        return Err(Error::invariant(
            "text v4 query filter ordinal leaves document table",
        ));
    }
    let byte = usize::try_from(ordinal / 8)
        .map_err(|_| Error::invariant("text v4 query filter ordinal exceeds usize"))?;
    let target = bitmap
        .get_mut(byte)
        .ok_or_else(|| Error::invariant("text v4 query filter ordinal leaves bitmap"))?;
    *target |= 1u8 << (ordinal % 8);
    Ok(())
}

fn dense_filter_contains(bitmap: &[u8], ordinal: u64) -> bool {
    usize::try_from(ordinal / 8)
        .ok()
        .and_then(|byte| bitmap.get(byte))
        .is_some_and(|byte| byte & (1u8 << (ordinal % 8)) != 0)
}

#[cfg(test)]
fn filter_posting_wire(
    bitmap: &[u64],
    row_count: u64,
) -> Result<(FilterPostingEncoding, Vec<u8>, u64)> {
    if bitmap.len() != bitmap_words(row_count)? || has_bits_past(bitmap, row_count) {
        return Err(Error::invariant(
            "text v4 filter bitmap input is inconsistent",
        ));
    }
    let cardinality = bitmap
        .iter()
        .map(|word| u64::from(word.count_ones()))
        .sum::<u64>();
    if cardinality == 0 {
        return Err(Error::invariant("text v4 empty filter posting"));
    }
    let mut sparse = Vec::new();
    let mut previous = 0u64;
    let mut seen = 0u64;
    for ordinal in 0..row_count {
        if bitmap_contains(bitmap, ordinal) {
            let delta = if seen == 0 {
                ordinal
            } else {
                ordinal - previous
            };
            encode_u64_varint(delta, &mut sparse);
            previous = ordinal;
            seen += 1;
        }
    }
    let dense_len = bitmap
        .len()
        .checked_mul(std::mem::size_of::<u64>())
        .ok_or_else(|| Error::invariant("text v4 dense bitmap length overflows"))?;
    if sparse.len() < dense_len {
        Ok((
            FilterPostingEncoding::SparseDeltaVarint,
            sparse,
            cardinality,
        ))
    } else {
        let mut dense = Vec::with_capacity(dense_len);
        for word in bitmap {
            dense.extend_from_slice(&word.to_le_bytes());
        }
        Ok((FilterPostingEncoding::DenseBitmap, dense, cardinality))
    }
}

fn encode_u64_varint(mut value: u64, output: &mut Vec<u8>) {
    while value >= 0x80 {
        output.push((value as u8 & 0x7f) | 0x80);
        value >>= 7;
    }
    output.push(value as u8);
}

fn decode_u64_varint(bytes: &[u8], cursor: &mut usize) -> Result<u64> {
    let mut value = 0u64;
    for shift in (0..=63).step_by(7) {
        let byte = *bytes
            .get(*cursor)
            .ok_or_else(|| Error::invariant("text v4 sparse varint is truncated"))?;
        *cursor += 1;
        let payload = u64::from(byte & 0x7f);
        if shift == 63 && payload > 1 {
            return Err(Error::invariant("text v4 sparse varint overflows"));
        }
        value |= payload << shift;
        if byte & 0x80 == 0 {
            if shift > 0 && payload == 0 {
                return Err(Error::invariant("text v4 sparse varint is not canonical"));
            }
            return Ok(value);
        }
    }
    Err(Error::invariant("text v4 sparse varint is too long"))
}

fn filter_value_resident_bytes(value: &SearchFilterValue) -> usize {
    match value {
        SearchFilterValue::String(value) => value.capacity(),
        SearchFilterValue::Bytes(value) => value.capacity(),
        SearchFilterValue::Bool(_)
        | SearchFilterValue::I64(_)
        | SearchFilterValue::F64Bits(_)
        | SearchFilterValue::Date(_)
        | SearchFilterValue::DateTime(_) => 0,
    }
}

fn bitmap_words(row_count: u64) -> Result<usize> {
    usize::try_from(row_count.div_ceil(64))
        .map_err(|_| Error::invariant("native-filter bitmap does not fit usize"))
}

#[cfg(test)]
fn set_bitmap(bitmap: &mut [u64], ordinal: u64) -> Result<()> {
    let word = usize::try_from(ordinal / 64)
        .map_err(|_| Error::invariant("native-filter ordinal does not fit usize"))?;
    let target = bitmap
        .get_mut(word)
        .ok_or_else(|| Error::invariant("native-filter ordinal leaves bitmap"))?;
    *target |= 1u64 << (ordinal % 64);
    Ok(())
}

#[cfg(test)]
fn bitmap_contains(bitmap: &[u64], ordinal: u64) -> bool {
    usize::try_from(ordinal / 64)
        .ok()
        .and_then(|word| bitmap.get(word))
        .is_some_and(|word| word & (1u64 << (ordinal % 64)) != 0)
}

#[cfg(test)]
fn has_bits_past(bitmap: &[u64], row_count: u64) -> bool {
    let remainder = row_count % 64;
    remainder != 0
        && bitmap
            .last()
            .is_some_and(|word| word & (!0u64 << remainder) != 0)
}

fn encode_doc_record(record: DocRecord) -> [u8; DOC_RECORD_LEN as usize] {
    let mut out = [0u8; DOC_RECORD_LEN as usize];
    out[..16].copy_from_slice(&record.node_id);
    out[16..24].copy_from_slice(&record.lsn.to_le_bytes());
    out[24..32].copy_from_slice(&record.payload_fingerprint.to_le_bytes());
    out[32..36].copy_from_slice(&record.doc_len.to_le_bytes());
    out
}

fn decode_doc_record(bytes: &[u8]) -> Result<DocRecord> {
    if bytes.len() != DOC_RECORD_LEN as usize || bytes[36..40].iter().any(|byte| *byte != 0) {
        return Err(Error::invariant("text v4 document record is malformed"));
    }
    let record = DocRecord {
        node_id: bytes[..16].try_into().expect("fixed text v4 NodeId"),
        lsn: read_u64(bytes, 16)?,
        payload_fingerprint: read_u64(bytes, 24)?,
        doc_len: read_u32(bytes, 32)?,
    };
    if record.lsn == 0 {
        return Err(Error::invariant("text v4 document record uses LSN zero"));
    }
    Ok(record)
}

fn encode_posting_block(postings: &[Posting]) -> Result<Vec<u8>> {
    if postings.is_empty()
        || postings.windows(2).any(|pair| pair[0].doc >= pair[1].doc)
        || postings.iter().any(|posting| {
            posting.positions.is_empty()
                || posting.positions.len() > posting.doc_len as usize
                || posting.positions.windows(2).any(|pair| pair[0] >= pair[1])
                || posting
                    .positions
                    .last()
                    .is_some_and(|position| *position >= posting.doc_len)
        })
    {
        return Err(Error::invariant(
            "text v4 posting block input is inconsistent",
        ));
    }
    let positions = postings.iter().try_fold(0usize, |total, posting| {
        total
            .checked_add(posting.positions.len())
            .ok_or_else(|| Error::invariant("text v4 posting positions overflow"))
    })?;
    let capacity = POSTING_HEADER_LEN
        .checked_add(
            postings
                .len()
                .checked_mul(POSTING_PREFIX_LEN)
                .ok_or_else(|| Error::invariant("text v4 posting block size overflows"))?,
        )
        .and_then(|value| value.checked_add(positions.checked_mul(4)?))
        .ok_or_else(|| Error::invariant("text v4 posting block size overflows"))?;
    if capacity as u64 > MAX_RAW_BLOCK_BYTES {
        return Err(Error::invariant("text v4 posting block exceeds raw limit"));
    }
    let mut raw = Vec::with_capacity(capacity);
    raw.extend_from_slice(
        &u32::try_from(postings.len())
            .map_err(|_| Error::invariant("text v4 posting count exceeds u32"))?
            .to_le_bytes(),
    );
    for posting in postings {
        raw.extend_from_slice(&posting.doc.to_le_bytes());
        raw.extend_from_slice(&posting.doc_len.to_le_bytes());
        raw.extend_from_slice(
            &u32::try_from(posting.positions.len())
                .map_err(|_| Error::invariant("text v4 term frequency exceeds u32"))?
                .to_le_bytes(),
        );
        for position in &posting.positions {
            raw.extend_from_slice(&position.to_le_bytes());
        }
    }
    Ok(raw)
}

/// The shared empty posting block a cursor holds between blocks.
fn empty_postings() -> Arc<PostingBlock> {
    static EMPTY: std::sync::OnceLock<Arc<PostingBlock>> = std::sync::OnceLock::new();
    EMPTY
        .get_or_init(|| Arc::new(PostingBlock::empty()))
        .clone()
}

/// Decode one posting block into columns (3.8, see [`PostingBlock`]).
/// Positions are always validated; they are kept only when
/// `keep_positions` (a phrase reads them), otherwise each posting carries
/// just its term frequency.
fn decode_posting_columns(
    raw: &[u8],
    reference: &PostingBlockRef,
    keep_positions: bool,
) -> Result<PostingBlock> {
    if raw.len() < POSTING_HEADER_LEN || read_u32(raw, 0)? != reference.posting_count {
        return Err(Error::invariant(
            "text v4 posting block header is inconsistent",
        ));
    }
    let disagrees = || Error::invariant("text v4 posting block disagrees with directory");
    let count = reference.posting_count as usize;
    // Every position takes four bytes after the posting prefixes, so this
    // bounds (and for a valid block equals) the positions the block holds.
    let position_capacity = if keep_positions {
        raw.len()
            .saturating_sub(POSTING_HEADER_LEN)
            .saturating_sub(count.saturating_mul(POSTING_PREFIX_LEN))
            / 4
    } else {
        0
    };
    let mut builder = PostingBlockBuilder::new(
        count,
        reference.first_doc,
        reference.last_doc,
        reference.max_tf,
        keep_positions,
        position_capacity,
    );
    let mut cursor = POSTING_HEADER_LEN;
    let mut first_doc: Option<u64> = None;
    let mut previous_doc: Option<u64> = None;
    let mut max_tf: Option<u32> = None;
    let mut min_doc_len: Option<u32> = None;
    for _ in 0..reference.posting_count {
        let prefix_end = cursor
            .checked_add(POSTING_PREFIX_LEN)
            .ok_or_else(|| Error::invariant("text v4 posting cursor overflows"))?;
        if prefix_end > raw.len() {
            return Err(Error::invariant("text v4 posting prefix is truncated"));
        }
        let doc = read_u64(raw, cursor)?;
        let doc_len = read_u32(raw, cursor + 8)?;
        let tf = read_u32(raw, cursor + 12)?;
        cursor = prefix_end;
        if tf == 0 || tf > doc_len {
            return Err(Error::invariant(
                "text v4 posting tf/document length is invalid",
            ));
        }
        let positions_end = cursor
            .checked_add(tf as usize * 4)
            .ok_or_else(|| Error::invariant("text v4 posting positions overflow"))?;
        if positions_end > raw.len() {
            return Err(Error::invariant("text v4 posting positions are truncated"));
        }
        let mut previous: Option<u32> = None;
        while cursor < positions_end {
            let position = read_u32(raw, cursor)?;
            if previous.is_some_and(|previous| previous >= position) || position >= doc_len {
                return Err(Error::invariant(
                    "text v4 posting positions are inconsistent",
                ));
            }
            previous = Some(position);
            if keep_positions {
                builder.push_position(position);
            }
            cursor += 4;
        }
        if previous_doc.is_some_and(|previous| previous >= doc) {
            return Err(disagrees());
        }
        builder.push(doc, doc_len, tf).map_err(|_| disagrees())?;
        first_doc.get_or_insert(doc);
        previous_doc = Some(doc);
        max_tf = Some(max_tf.map_or(tf, |max| max.max(tf)));
        min_doc_len = Some(min_doc_len.map_or(doc_len, |min| min.min(doc_len)));
    }
    if cursor != raw.len()
        || first_doc != Some(reference.first_doc)
        || previous_doc != Some(reference.last_doc)
        || max_tf != Some(reference.max_tf)
        || min_doc_len != Some(reference.min_doc_len)
    {
        return Err(disagrees());
    }
    debug_assert_eq!(builder.keeps_positions(), keep_positions);
    Ok(builder.finish())
}

/// [`decode_posting_columns`] as rows (merges and integrity scrubs, which
/// re-encode or walk positions posting by posting).
fn decode_posting_block(
    raw: &[u8],
    reference: &PostingBlockRef,
    keep_positions: bool,
) -> Result<Vec<Posting>> {
    let block = decode_posting_columns(raw, reference, keep_positions)?;
    Ok((0..block.len())
        .map(|index| Posting {
            doc: block.doc(index),
            doc_len: block.doc_len(index),
            positions: block.positions(index).to_vec(),
        })
        .collect())
}

fn validate_dictionary_block(
    entries: &[TermEntry],
    reference: &DictionaryBlockRef,
    postings_region: &RegionRef,
    role: SearchSegmentRole,
) -> Result<()> {
    if entries.len() != reference.term_count as usize
        || entries.is_empty()
        || entries.first().map(|entry| entry.term.as_str()) != Some(reference.first_term.as_str())
        || entries.last().map(|entry| entry.term.as_str()) != Some(reference.last_term.as_str())
        || entries.windows(2).any(|pair| pair[0].term >= pair[1].term)
    {
        return Err(Error::invariant(
            "text v4 dictionary block disagrees with sparse directory",
        ));
    }
    let postings_end = postings_region
        .offset
        .checked_add(postings_region.len)
        .ok_or_else(|| Error::invariant("text v4 postings region overflows"))?;
    for entry in entries {
        if entry.term.is_empty()
            || (entry.delta_df == 0 && entry.live_doc_freq == 0)
            || (role == SearchSegmentRole::Base
                && u64::try_from(entry.delta_df).ok() != Some(entry.live_doc_freq))
            || entry
                .blocks
                .iter()
                .map(|block| u64::from(block.posting_count))
                .sum::<u64>()
                != entry.live_doc_freq
        {
            return Err(Error::invariant(
                "text v4 term entry statistics are inconsistent",
            ));
        }
        let mut previous_doc: Option<u64> = None;
        let mut previous_end = None;
        for block in &entry.blocks {
            let range = block.wire.range()?;
            if block.posting_count == 0
                || block.max_tf == 0
                || block.min_doc_len == 0
                || block.first_doc > block.last_doc
                || previous_doc.is_some_and(|doc| doc >= block.first_doc)
                || range.start < postings_region.offset
                || range.end > postings_end
                || previous_end.is_some_and(|end| end != range.start)
            {
                return Err(Error::invariant(
                    "text v4 posting directory is inconsistent",
                ));
            }
            validate_block_limits(&block.wire)?;
            previous_doc = Some(block.last_doc);
            previous_end = Some(range.end);
        }
        if entry.live_doc_freq == 0 && !entry.blocks.is_empty()
            || entry.live_doc_freq > 0 && entry.blocks.is_empty()
        {
            return Err(Error::invariant(
                "text v4 term live df/block presence is inconsistent",
            ));
        }
    }
    Ok(())
}

fn cursor_live_bytes(cursors: &[PostingCursor]) -> usize {
    cursors
        .len()
        .saturating_mul(std::mem::size_of::<PostingCursor>())
        .saturating_add(
            cursors
                .iter()
                .map(PostingCursor::resident_bytes)
                .sum::<usize>(),
        )
}

fn exact_query_live_bytes(
    cursors: &[PostingCursor],
    allowed: Option<&QueryMask>,
    merge_heap: &BinaryHeap<CursorHead>,
    matched_cursors: &[usize],
    top_k: &BinaryHeap<RankedOrdinal>,
) -> usize {
    query_live_bytes(
        cursor_live_bytes(cursors),
        allowed,
        merge_heap,
        matched_cursors,
        top_k,
    )
}

/// [`exact_query_live_bytes`] with the cursors' bytes given.
fn query_live_bytes(
    cursor_bytes: usize,
    allowed: Option<&QueryMask>,
    merge_heap: &BinaryHeap<CursorHead>,
    matched_cursors: &[usize],
    top_k: &BinaryHeap<RankedOrdinal>,
) -> usize {
    cursor_bytes
        .saturating_add(allowed.map(QueryMask::resident_bytes).unwrap_or(0))
        .saturating_add(
            merge_heap
                .capacity()
                .saturating_mul(std::mem::size_of::<CursorHead>()),
        )
        .saturating_add(
            matched_cursors
                .len()
                .saturating_mul(std::mem::size_of::<usize>()),
        )
        .saturating_add(
            top_k
                .capacity()
                .saturating_mul(std::mem::size_of::<RankedOrdinal>()),
        )
}

/// The positions of `term` in `doc` when its cursor stands on `doc`.
fn current_cursor_positions<'a>(
    cursors: &'a [PostingCursor],
    term: &str,
    doc: u64,
) -> Option<&'a [u32]> {
    let index = cursors
        .binary_search_by(|cursor| cursor.term.as_str().cmp(term))
        .ok()?;
    let cursor = &cursors[index];
    cursor
        .current()
        .filter(|posting| posting.doc == doc)
        .map(|_| cursor.postings.positions(cursor.next_posting))
}

fn phrases_match_cursors(doc: u64, phrases: &[Vec<String>], cursors: &[PostingCursor]) -> bool {
    phrases.iter().all(|phrase| {
        let Some((first, rest)) = phrase.split_first() else {
            // The parser never emits these, but preserve the ranged reader's
            // fail-closed behaviour for a manually constructed query.
            return false;
        };
        let Some(first_positions) = current_cursor_positions(cursors, first, doc) else {
            return false;
        };
        first_positions.iter().any(|start| {
            rest.iter().enumerate().all(|(offset, term)| {
                let expected = u32::try_from(offset)
                    .ok()
                    .and_then(|offset| start.checked_add(offset))
                    .and_then(|position| position.checked_add(1));
                expected.is_some_and(|expected| {
                    current_cursor_positions(cursors, term, doc)
                        .is_some_and(|positions| positions.binary_search(&expected).is_ok())
                })
            })
        })
    })
}

/// Contiguous posting bytes one cursor reads per store round trip at most.
/// Postings are consumed in document order across every query term, so
/// without read-ahead each term paid one dependent round trip per cache page
/// of its posting list.
const POSTING_READAHEAD_MAX_BYTES: u64 = 1 << 20;
/// Read-ahead budget shared by all cursors of one query.
const POSTING_READAHEAD_TOTAL_BYTES: u64 = 8 << 20;
/// Smallest read-ahead window of a block-max cursor (see
/// [`posting_readahead_windows`]).
const POSTING_READAHEAD_MIN_BYTES: u64 = 16 << 10;
/// Blocks one read-ahead covers at most (bounds the per-cursor queue).
const MAX_READAHEAD_BLOCKS: usize = 1024;
/// Cursor loads after a pruning skip before the window scorer's store
/// rounds top up the other cursors' read-ahead again.
const WINDOW_REFILL_HOLD_LOADS: usize = 4;

/// A term whose whole posting list is at most this many bytes is read in
/// the first round.
const FIRST_ROUND_WHOLE_LIST_BYTES: u64 = 1 << 20;
/// Bytes the planned first round reads at most across all terms; a query
/// with more terms than 3.7 took on a search workspace under 512 MiB reads
/// less (see [`first_round_bytes`]).
const FIRST_ROUND_MAX_BYTES: u64 = 16 << 20;
/// The first round's share of the search workspace (1/32).
const FIRST_ROUND_WORKSPACE_DIVISOR: usize = 32;
/// Terms up to which a round keeps its full 3.7 size on any workspace: 3.7
/// took MaxScore queries of up to 64 terms with these round sizes.
const FULL_ROUND_TERMS: usize = 64;

/// A per-round byte budget of `max` bytes on a search workspace of
/// `workspace_capacity` bytes, for a query of `terms` terms: `max` up to
/// [`FULL_ROUND_TERMS`] terms or when `workspace_capacity / divisor` holds
/// it; beyond that it shrinks in proportion to the term count, never below
/// `workspace_capacity / divisor` nor 1 MiB (3.8: a 256-term search on a
/// 2-CPU plan's 256 MiB workspace stays under a quarter of it, while queries
/// 3.7 already served keep its round count: smaller rounds cost one more
/// dependent store round trip each).
fn term_scaled_round_bytes(
    max: usize,
    workspace_capacity: usize,
    divisor: usize,
    terms: usize,
) -> usize {
    let share = workspace_capacity / divisor;
    let by_terms = max
        .saturating_mul(FULL_ROUND_TERMS)
        .checked_div(terms.max(FULL_ROUND_TERMS))
        .unwrap_or(max);
    max.min(share.max(by_terms)).max(1 << 20)
}

/// The first round's byte budget for a query of `terms` terms on a search
/// workspace of `workspace_capacity` bytes (see [`term_scaled_round_bytes`]).
fn first_round_bytes(workspace_capacity: usize, terms: usize) -> u64 {
    u64::try_from(term_scaled_round_bytes(
        usize::try_from(FIRST_ROUND_MAX_BYTES).unwrap_or(usize::MAX),
        workspace_capacity,
        FIRST_ROUND_WORKSPACE_DIVISOR,
        terms,
    ))
    .unwrap_or(FIRST_ROUND_MAX_BYTES)
}
/// Blocks of one list a whole-query first round queues at most (a longer
/// list is read through its window: the queue's bookkeeping is modeled per
/// window, see `estimate_exact_search_workspace`).
const MAX_WHOLE_QUERY_BLOCKS: usize = MAX_READAHEAD_BLOCKS;

/// The posting blocks a query reads before scoring: `(cursor, block)` in
/// cursor-then-block order.
struct FirstPostingRound {
    blocks: Vec<(usize, usize)>,
    bytes: usize,
}

/// `NAMIDB_TEXT_QUERY_PREFETCH_BYTES`: the most posting bytes a search
/// scored by the window scorer reads in its first round when that covers
/// every list of the query (`0` turns it off). Default: 64 MiB, at most an
/// eighth of the search workspace.
pub const TEXT_QUERY_PREFETCH_BYTES_ENV: &str = "NAMIDB_TEXT_QUERY_PREFETCH_BYTES";
/// Default ceiling of [`TEXT_QUERY_PREFETCH_BYTES_ENV`].
const TEXT_QUERY_PREFETCH_BYTES_DEFAULT: u64 = 64 << 20;

/// The window scorer's whole-query first-round budget for a search
/// workspace of `workspace_capacity` bytes.
fn query_prefetch_bytes(workspace_capacity: usize) -> u64 {
    #[cfg(test)]
    if let Some(bytes) = test_knobs::get().query_prefetch_bytes {
        return bytes;
    }
    let share = u64::try_from(workspace_capacity / 8).unwrap_or(u64::MAX);
    match std::env::var(TEXT_QUERY_PREFETCH_BYTES_ENV) {
        Ok(value) => match value.trim().replace('_', "").parse::<u64>() {
            Ok(bytes) => bytes.min(share),
            Err(_) => TEXT_QUERY_PREFETCH_BYTES_DEFAULT.min(share),
        },
        Err(_) => TEXT_QUERY_PREFETCH_BYTES_DEFAULT.min(share),
    }
}

/// Plan the first posting round. When every list of the query together is
/// at most `whole_query_budget` bytes, all of them (3.8: the window scorer,
/// which reads them all anyway). Otherwise every term's whole list when it
/// is at most [`FIRST_ROUND_WHOLE_LIST_BYTES`], else its first read-ahead
/// window, smallest lists first within `head_budget` bytes. Scoring
/// loads cursors lazily in document order, one store round trip per cursor
/// window; reading every term's head up front makes that one round.
/// `NAMIDB_TEXT_FIRST_ROUND=0` disables it.
fn plan_first_posting_round(
    cursors: &[PostingCursor],
    whole_query_budget: u64,
    head_budget: u64,
) -> Result<FirstPostingRound> {
    let mut plan = FirstPostingRound {
        blocks: Vec::new(),
        bytes: 0,
    };
    if matches!(
        std::env::var("NAMIDB_TEXT_FIRST_ROUND")
            .map(|value| value.trim().to_ascii_lowercase())
            .as_deref(),
        Ok("0" | "false" | "off" | "no")
    ) {
        return Ok(plan);
    }
    #[cfg(test)]
    if test_knobs::get().first_round_off {
        return Ok(plan);
    }
    let list_bytes = |cursor: &PostingCursor| posting_list_bytes(&cursor.blocks);
    let whole_query = cursors
        .iter()
        .map(list_bytes)
        .fold(0u64, u64::saturating_add);
    if whole_query <= whole_query_budget
        && cursors
            .iter()
            .all(|cursor| cursor.blocks.len() <= MAX_WHOLE_QUERY_BLOCKS)
    {
        plan.blocks = cursors
            .iter()
            .enumerate()
            .flat_map(|(index, cursor)| (0..cursor.blocks.len()).map(move |block| (index, block)))
            .collect();
        plan.bytes = usize::try_from(whole_query).unwrap_or(usize::MAX);
        return Ok(plan);
    }
    let mut order = (0..cursors.len()).collect::<Vec<_>>();
    order.sort_by_key(|index| list_bytes(&cursors[*index]));
    let mut total = 0u64;
    let mut chosen: Vec<(usize, usize)> = Vec::new();
    for index in order {
        let cursor = &cursors[index];
        let whole = list_bytes(cursor);
        let mut take = 0usize;
        let mut bytes = 0u64;
        if whole <= FIRST_ROUND_WHOLE_LIST_BYTES {
            take = cursor.blocks.len();
            bytes = whole;
        } else {
            for block in &cursor.blocks {
                let len = u64::from(block.wire.len);
                if take > 0
                    && (bytes + len > cursor.readahead_bytes || take >= MAX_READAHEAD_BLOCKS)
                {
                    break;
                }
                take += 1;
                bytes += len;
            }
        }
        if take == 0 || total + bytes > head_budget {
            continue;
        }
        total += bytes;
        chosen.extend((0..take).map(|block| (index, block)));
    }
    chosen.sort_unstable();
    plan.blocks = chosen;
    plan.bytes = usize::try_from(total).unwrap_or(usize::MAX);
    Ok(plan)
}

/// Decoded dictionary blocks one reader keeps (cleared when full).
const MAX_CACHED_DICTIONARY_BLOCKS: usize = 16;
/// Dictionary bytes one read of the posting-head walk covers.
pub(crate) const HEAD_DICTIONARY_CHUNK_BYTES: u64 = 8 * 1024 * 1024;
/// Posting-head candidates the walk keeps at most (24 bytes each).
pub(crate) const MAX_HEAD_CANDIDATES: usize = 1 << 18;
/// Dictionary blocks one round of prefix expansion reads at most.
const PREFIX_BATCH_MAX_BLOCKS: usize = 64;

/// What [`TextV4Reader::prefetch_read_metadata_partial`] warmed.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct TextV4MetadataPrefetch {
    pub dictionary_bytes: u64,
    pub version_bytes: u64,
    pub doc_table_bytes: u64,
    /// The whole dictionary is in the range cache (warmed now, or empty).
    pub dictionary_resident: bool,
    /// Some component did not fit the budget.
    pub skipped: bool,
}

impl TextV4MetadataPrefetch {
    pub fn total(&self) -> u64 {
        self.dictionary_bytes
            .saturating_add(self.version_bytes)
            .saturating_add(self.doc_table_bytes)
    }
}

/// One posting-head candidate of the warm-up walk.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct HeadCandidate {
    doc_freq: u64,
    bytes: u64,
    dictionary: u32,
    entry: u32,
}

impl HeadCandidate {
    /// Larger is worse: lower document frequency, then later in the
    /// dictionary (the 3.5.4 sort order, reversed).
    fn rank(&self) -> (std::cmp::Reverse<u64>, u32, u32) {
        (
            std::cmp::Reverse(self.doc_freq),
            self.dictionary,
            self.entry,
        )
    }
}

impl PartialOrd for HeadCandidate {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for HeadCandidate {
    fn cmp(&self, other: &Self) -> Ordering {
        self.rank().cmp(&other.rank())
    }
}

/// Streaming form of the 3.5.4 head selection ([`legacy_head_selection`]):
/// the longest prefix, in rank order, of the candidates whose head bytes
/// fit the budget. A max-heap of the kept candidates (worst on top) drops
/// the worst while the kept bytes exceed the budget (or the count exceeds
/// the cap); the best dropped candidate becomes the cutoff, and a later
/// candidate ranked below the cutoff is refused outright, because the
/// sorted prefix would have stopped at the cutoff before reaching it.
#[derive(Debug)]
struct HeadSelector {
    kept: BinaryHeap<HeadCandidate>,
    kept_bytes: u64,
    budget: u64,
    cap: usize,
    cutoff: Option<HeadCandidate>,
}

impl HeadSelector {
    fn new(budget: u64, cap: usize) -> Self {
        Self {
            kept: BinaryHeap::new(),
            kept_bytes: 0,
            budget,
            cap: cap.max(1),
            cutoff: None,
        }
    }

    fn offer(&mut self, candidate: HeadCandidate) {
        if self.cutoff.is_some_and(|cutoff| candidate > cutoff) {
            return;
        }
        self.kept_bytes = self.kept_bytes.saturating_add(candidate.bytes);
        self.kept.push(candidate);
        while self.kept_bytes > self.budget || self.kept.len() > self.cap {
            let Some(worst) = self.kept.pop() else {
                break;
            };
            self.kept_bytes -= worst.bytes;
            self.cutoff = Some(match self.cutoff {
                Some(cutoff) => cutoff.min(worst),
                None => worst,
            });
        }
    }

    /// Kept candidates as `(dictionary block, entry)`, in dictionary order.
    fn into_selected(self) -> Vec<(u32, u32)> {
        let mut selected = self
            .kept
            .into_iter()
            .map(|candidate| (candidate.dictionary, candidate.entry))
            .collect::<Vec<_>>();
        selected.sort_unstable();
        selected
    }
}

/// The 3.5.4 head selection over `(document frequency, head bytes,
/// dictionary block, entry)`: sort by frequency descending then dictionary
/// order, take the longest prefix that fits `budget`, return it in
/// dictionary order.
fn legacy_head_selection(
    mut candidates: Vec<(u64, u64, u32, u32)>,
    budget: u64,
) -> Vec<(u32, u32)> {
    candidates.sort_unstable_by(|a, b| b.0.cmp(&a.0).then((a.2, a.3).cmp(&(b.2, b.3))));
    let mut selected = Vec::<(u32, u32)>::new();
    let mut total = 0u64;
    for (_, bytes, dictionary_index, entry_index) in candidates {
        if total + bytes > budget {
            break;
        }
        total += bytes;
        selected.push((dictionary_index, entry_index));
    }
    selected.sort_unstable();
    selected
}

/// Bytes of a posting list's head warmed at open (at least its first block).
const HEAD_WINDOW_BYTES: u64 = 256 << 10;
/// Posting-head bytes read per coalesced batch while warming.
const HEAD_PREFETCH_BATCH_BYTES: u64 = 64 << 20;

/// The contiguous head of a posting list: its first block and the blocks
/// right after it within [`HEAD_WINDOW_BYTES`].
fn posting_head(blocks: &[PostingBlockRef]) -> Result<Option<Range<u64>>> {
    let Some(first) = blocks.first() else {
        return Ok(None);
    };
    let mut head = first.wire.range()?;
    for block in &blocks[1..] {
        let range = block.wire.range()?;
        if range.start != head.end || range.end - head.start > HEAD_WINDOW_BYTES {
            break;
        }
        head.end = range.end;
    }
    Ok(Some(head))
}

/// Documents a scoring loop evaluates between yields to the executor.
const SCORING_YIELD_STRIDE: usize = 4096;

/// Query terms the MaxScore scorer handles at most by default (3.7: 64,
/// the width of its term bitmask). Above it a segment is scored by the
/// block-max window scorer. `NAMIDB_TEXT_MAXSCORE_MAX_TERMS` changes it.
const MAXSCORE_MAX_TERMS_DEFAULT: usize = 256;
/// Largest accepted `NAMIDB_TEXT_MAXSCORE_MAX_TERMS`.
const MAXSCORE_MAX_TERMS_CEILING: usize = 4096;
/// `NAMIDB_TEXT_MAXSCORE_MAX_TERMS`: MaxScore's term limit (2..=4096).
pub const MAXSCORE_MAX_TERMS_ENV: &str = "NAMIDB_TEXT_MAXSCORE_MAX_TERMS";
/// Frequencies (16 bytes each) the pending MaxScore candidates hold at
/// most: 8 MiB. A candidate holds one per essential term that matched it, so
/// the candidate count (16,384) nearly always binds first, as in 3.7; a
/// query whose candidates match many terms each scores its queue early
/// instead of growing it with the term count.
const MAXSCORE_PENDING_TFS_MAX: usize = 1 << 19;
/// First allocation of the pending frequency list.
const MAXSCORE_PENDING_TFS_MIN: usize = 1024;
/// Non-essential posting blocks fetched in the first store round. Later
/// rounds double it, up to [`MAXSCORE_FETCH_BLOCKS_MAX`]: the first round
/// sets the threshold, after which fewer, larger rounds cost fewer dependent
/// round trips for little extra transfer.
const MAXSCORE_FETCH_BLOCKS: usize = 1024;
/// Most non-essential blocks fetched per store round.
const MAXSCORE_FETCH_BLOCKS_MAX: usize = 8192;
/// Bytes one round's fetched blocks may hold (compressed, then decoded
/// without positions) at most; a round closes early when it would exceed it.
/// A query with more than 64 terms on a search workspace smaller than
/// 512 MiB uses smaller rounds (see [`term_scaled_round_bytes`]).
const MAXSCORE_FETCH_ROUND_BYTES: usize = 32 << 20;
/// The fetch-round share of the search workspace (1/16).
const MAXSCORE_FETCH_ROUND_WORKSPACE_DIVISOR: usize = 16;
/// The fetch round a MaxScore search runs when the search workspace has no
/// read-ahead to spare (3.8): the smallest round 3.8 sizes otherwise.
const MAXSCORE_SMALLEST_FETCH_ROUND_BYTES: usize = 1 << 20;
/// Candidates waiting for non-essential blocks before a fetch round, per
/// block of the round's fetch limit.
const MAXSCORE_PENDING_PER_FETCH_BLOCK: usize = 2;
/// `NAMIDB_TEXT_MAXSCORE=0` keeps the block-max window scorer instead.
const MAXSCORE_ENV: &str = "NAMIDB_TEXT_MAXSCORE";

/// MaxScore's term limit: `NAMIDB_TEXT_MAXSCORE_MAX_TERMS` (2..=4096),
/// default 256. Read per query (a cheap environment lookup next to a
/// search), so tests and operators can change it at run time.
pub fn maxscore_max_terms() -> usize {
    #[cfg(test)]
    if let Some(terms) = test_knobs::get().maxscore_max_terms {
        return terms;
    }
    match std::env::var(MAXSCORE_MAX_TERMS_ENV) {
        Ok(value) => match value.trim().parse::<usize>() {
            Ok(terms) => terms.clamp(2, MAXSCORE_MAX_TERMS_CEILING),
            Err(_) => MAXSCORE_MAX_TERMS_DEFAULT,
        },
        Err(_) => MAXSCORE_MAX_TERMS_DEFAULT,
    }
}

/// The per-query memory bounds of a MaxScore search, from the query's term
/// count and the search workspace's capacity.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct MaxScoreBudget {
    /// Bytes one fetch round's blocks may hold.
    fetch_round_bytes: usize,
    /// Frequencies the pending candidates may hold.
    pending_tfs: usize,
}

impl MaxScoreBudget {
    /// The same budget with the smallest fetch round a search runs when the
    /// workspace has no read-ahead to spare (3.8).
    fn smallest(self) -> Self {
        self.with_fetch_round_bytes(
            self.fetch_round_bytes
                .min(MAXSCORE_SMALLEST_FETCH_ROUND_BYTES),
        )
    }

    fn with_fetch_round_bytes(self, fetch_round_bytes: usize) -> Self {
        Self {
            fetch_round_bytes,
            ..self
        }
    }

    fn new(terms: usize, workspace_capacity: usize) -> Self {
        let candidates = MAXSCORE_FETCH_BLOCKS_MAX * MAXSCORE_PENDING_PER_FETCH_BLOCK;
        Self {
            fetch_round_bytes: term_scaled_round_bytes(
                MAXSCORE_FETCH_ROUND_BYTES,
                workspace_capacity,
                MAXSCORE_FETCH_ROUND_WORKSPACE_DIVISOR,
                terms,
            ),
            pending_tfs: candidates
                .saturating_mul(terms.max(1))
                .min(MAXSCORE_PENDING_TFS_MAX)
                .max(terms.max(1)),
        }
    }
}

fn maxscore_enabled() -> bool {
    !matches!(
        std::env::var(MAXSCORE_ENV)
            .map(|value| value.trim().to_ascii_lowercase())
            .as_deref(),
        Ok("0" | "false" | "off" | "no")
    )
}

/// An upper bound widened by a relative margin, so a bound summed in another
/// order than the exact score can never fall below it through rounding.
fn maxscore_margin(bound: f64) -> f64 {
    bound * (1.0 + 1e-9) + f64::MIN_POSITIVE
}

/// The block of `blocks` whose ordinal range covers `doc`, advancing `hint`
/// (callers ask in increasing document order). `None` when `doc` falls
/// between blocks or past the list: the term does not occur in it.
fn block_covering(blocks: &[PostingBlockRef], hint: &mut usize, doc: u64) -> Option<usize> {
    while blocks.get(*hint).is_some_and(|block| block.last_doc < doc) {
        *hint += 1;
    }
    blocks
        .get(*hint)
        .filter(|block| block.first_doc <= doc)
        .map(|_| *hint)
}

/// Smallest document an essential cursor can still produce.
fn essential_frontier(cursors: &[PostingCursor], essential: &[bool]) -> Option<u64> {
    cursors
        .iter()
        .enumerate()
        .filter(|(index, _)| essential[*index])
        .filter_map(|(_, cursor)| cursor.potential_doc())
        .min()
}

fn push_ranked(top_k: &mut BinaryHeap<RankedOrdinal>, retained_k: usize, doc: u64, score: f64) {
    if score > 0.0 && score.is_finite() {
        top_k.push(RankedOrdinal { doc, score });
        if top_k.len() > retained_k {
            top_k.pop();
        }
    }
}

/// Ordinals one window of the bulk MaxScore scorer spans at most (3.8; see
/// [`TextV4Reader::run_maxscore_windows`]).
const BULK_WINDOW_ORDINALS: u64 = 4096;
/// `0` / `off` / `false` / `no` keeps 3.7's document-at-a-time MaxScore.
pub const TEXT_BULK_SCORER_ENV: &str = "NAMIDB_TEXT_BULK_SCORER";

fn bulk_scorer_enabled() -> bool {
    #[cfg(test)]
    if let Some(on) = test_knobs::get().bulk_scorer {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(
            std::env::var(TEXT_BULK_SCORER_ENV)
                .map(|value| value.trim().to_ascii_lowercase())
                .as_deref(),
            Ok("0" | "false" | "off" | "no")
        )
    })
}

static POSTINGS_SCORED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static BULK_WINDOWS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static BULK_WINDOWS_SKIPPED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// A finished search whose modeled peak passed what it reserved. Its hits
/// are exact; only the workspace model was short. Builds with debug
/// assertions (the test suites) fail it, so a model gap is caught there.
/// 3.8: a release build keeps the hits and logs the gap. Failing the search
/// sent it to the exact scan of the whole label, which costs far more than
/// the gap (a corpus-sized read per search: right after a bulk load of
/// 825,000 long documents, 23 such searches in a minute at 64 connections
/// ended in 503 `memory_pressure`, read-slot `overloaded` and timeouts).
fn workspace_model_exceeded(search: &str, peak_bytes: usize, reserved_bytes: usize) -> Result<()> {
    if cfg!(debug_assertions) {
        return Err(Error::invariant(format!(
            "text v4 {search} search used {peak_bytes} modeled bytes above its \
             {reserved_bytes}-byte reservation"
        )));
    }
    tracing::warn!(
        search,
        peak_bytes,
        reserved_bytes,
        "text v4 search modeled more bytes than it reserved; its exact hits are kept"
    );
    Ok(())
}

fn note_postings_scored(postings: u64) {
    POSTINGS_SCORED.fetch_add(postings, std::sync::atomic::Ordering::Relaxed);
}

fn note_bulk_scoring(postings: u64, windows: u64, skipped: u64) {
    use std::sync::atomic::Ordering::Relaxed;
    POSTINGS_SCORED.fetch_add(postings, Relaxed);
    BULK_WINDOWS.fetch_add(windows, Relaxed);
    BULK_WINDOWS_SKIPPED.fetch_add(skipped, Relaxed);
}

/// Process-wide scoring counters of the block-max scorers (3.8): postings
/// the scorers walked (essential and window-scorer cursors; MaxScore's
/// non-essential lookups are not walks), bulk MaxScore windows, and the
/// windows skipped by their block bounds without reading them.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct TextScoringCounts {
    pub postings_scored: u64,
    pub bulk_windows: u64,
    pub bulk_windows_skipped: u64,
}

pub fn text_scoring_counts() -> TextScoringCounts {
    use std::sync::atomic::Ordering::Relaxed;
    TextScoringCounts {
        postings_scored: POSTINGS_SCORED.load(Relaxed),
        bulk_windows: BULK_WINDOWS.load(Relaxed),
        bulk_windows_skipped: BULK_WINDOWS_SKIPPED.load(Relaxed),
    }
}

/// One essential posting inside a bulk window: its document as an offset
/// from the window's base, its term index and the values its score needs.
#[derive(Debug, Clone, Copy, Default)]
struct WindowEntry {
    slot: u16,
    term: u16,
    tf: u32,
    doc_len: u32,
}

/// The postings the essential cursors produce inside one bulk window,
/// bucketed by document (terms in increasing order within a document).
struct BulkWindow {
    base: u64,
    span: usize,
    /// In push order: term by term, documents increasing within a term.
    entries: Vec<WindowEntry>,
    /// By document, then term.
    sorted: Vec<WindowEntry>,
    /// Counting-sort offsets, one per window ordinal plus one.
    starts: Vec<u32>,
    /// Entries a window can hold: allocated once, never grown.
    capacity: usize,
}

/// Entries one bulk window can hold for `cursors`: each essential cursor
/// meets a window with one block (the window is cut at its end), so at
/// most that block's postings, and never more than the window's ordinals.
fn bulk_window_entries(cursors: &[PostingCursor]) -> usize {
    cursors
        .iter()
        .map(|cursor| {
            cursor
                .blocks
                .iter()
                .map(|block| block.posting_count as usize)
                .max()
                .unwrap_or(0)
                .min(BULK_WINDOW_ORDINALS as usize)
        })
        .fold(0usize, usize::saturating_add)
}

/// Workspace the bulk scorer's window adds to a MaxScore search.
fn bulk_window_bytes(cursors: &[PostingCursor]) -> usize {
    bulk_window_entries(cursors)
        .saturating_mul(2 * std::mem::size_of::<WindowEntry>())
        .saturating_add((BULK_WINDOW_ORDINALS as usize + 1) * std::mem::size_of::<u32>())
        .saturating_add(std::mem::size_of::<BulkWindow>())
}

impl BulkWindow {
    fn new(cursors: &[PostingCursor]) -> Self {
        let capacity = bulk_window_entries(cursors);
        Self {
            base: 0,
            span: 0,
            entries: Vec::with_capacity(capacity),
            sorted: Vec::with_capacity(capacity),
            starts: Vec::with_capacity(BULK_WINDOW_ORDINALS as usize + 1),
            capacity,
        }
    }

    fn clear(&mut self, base: u64, last: u64) {
        self.base = base;
        self.span = usize::try_from(last - base + 1).unwrap_or(usize::MAX);
        self.entries.clear();
        self.sorted.clear();
    }

    fn len(&self) -> usize {
        self.entries.len()
    }

    /// Append `term`'s postings `range` of `block` (all inside the window).
    fn push_postings(
        &mut self,
        term: u16,
        block: &PostingBlock,
        range: Range<usize>,
    ) -> Result<()> {
        if self.entries.len().saturating_add(range.len()) > self.capacity {
            return Err(Error::invariant(
                "text v4 bulk scorer window holds more postings than modeled",
            ));
        }
        for index in range {
            let slot = block
                .doc(index)
                .checked_sub(self.base)
                .and_then(|slot| u16::try_from(slot).ok())
                .filter(|slot| usize::from(*slot) < self.span)
                .ok_or_else(|| Error::invariant("text v4 bulk scorer posting leaves its window"))?;
            self.entries.push(WindowEntry {
                slot,
                term,
                tf: block.tf(index),
                doc_len: block.doc_len(index),
            });
        }
        Ok(())
    }

    /// Order the entries by document, then term: a counting sort when the
    /// window is dense, a comparison sort of the few entries otherwise.
    fn sort(&mut self) {
        if self.entries.len().saturating_mul(4) < self.span {
            self.sorted.extend_from_slice(&self.entries);
            self.sorted
                .sort_unstable_by_key(|entry| (entry.slot, entry.term));
            return;
        }
        self.starts.clear();
        self.starts.resize(self.span + 1, 0);
        for entry in &self.entries {
            self.starts[usize::from(entry.slot) + 1] += 1;
        }
        for slot in 1..self.starts.len() {
            self.starts[slot] += self.starts[slot - 1];
        }
        self.sorted
            .resize(self.entries.len(), WindowEntry::default());
        // Stable: entries were pushed term by term, so each document's run
        // keeps its terms in increasing order.
        for entry in &self.entries {
            let at = &mut self.starts[usize::from(entry.slot)];
            self.sorted[*at as usize] = *entry;
            *at += 1;
        }
    }

    /// The next document of the sorted window at or after `*position`, with
    /// its entries; advances `*position` past them.
    fn next_document(&self, position: &mut usize) -> Option<(u64, &[WindowEntry])> {
        let start = *position;
        let first = self.sorted.get(start)?;
        let mut end = start + 1;
        while self
            .sorted
            .get(end)
            .is_some_and(|entry| entry.slot == first.slot)
        {
            end += 1;
        }
        *position = end;
        Some((self.base + u64::from(first.slot), &self.sorted[start..end]))
    }

    fn resident_bytes(&self) -> usize {
        self.entries
            .capacity()
            .saturating_add(self.sorted.capacity())
            .saturating_mul(std::mem::size_of::<WindowEntry>())
            .saturating_add(
                self.starts
                    .capacity()
                    .saturating_mul(std::mem::size_of::<u32>()),
            )
            .saturating_add(std::mem::size_of::<BulkWindow>())
    }
}

/// A document matched by an essential term, with the term frequencies known
/// so far (`(term index, tf)` in increasing term order).
struct MaxScoreCandidate {
    doc: u64,
    doc_len: u32,
    /// The partition generation it was queued in: the terms whose
    /// occurrence in `doc` is known are the essential terms of that
    /// generation (see [`MaxScoreCandidate::knows`]).
    generation: u32,
    /// Its known term frequencies: this range of the pending queue's
    /// frequency list.
    tfs: Range<usize>,
    /// The upper bound it was queued with ([`maxscore_upper_bound`]): its
    /// known contributions plus the covering block bounds of the terms not
    /// known for it. Those terms stay non-essential, so it never changes.
    upper_bound: f64,
}

/// Exact score of `tfs` (in term order), summed like the other scorers.
fn score_tfs(tfs: &[(usize, u32)], cursors: &[PostingCursor], doc_len: u32, avg: f64) -> f64 {
    let mut score = 0.0f64;
    for (term, tf) in tfs {
        score += bm25_term_score(cursors[*term].idf, *tf, doc_len as usize, avg);
    }
    score
}

/// [`score_tfs`] of the union of two disjoint lists each in term order,
/// summed in term order (the order sorting their concatenation gives).
fn score_merged_tfs(
    left: &[(usize, u32)],
    right: &[(usize, u32)],
    cursors: &[PostingCursor],
    doc_len: u32,
    avg: f64,
) -> f64 {
    let (mut i, mut j) = (0usize, 0usize);
    let mut score = 0.0f64;
    while i < left.len() || j < right.len() {
        let (term, tf) = if j == right.len() || (i < left.len() && left[i].0 < right[j].0) {
            i += 1;
            left[i - 1]
        } else {
            j += 1;
            right[j - 1]
        };
        score += bm25_term_score(cursors[term].idf, tf, doc_len as usize, avg);
    }
    score
}

/// Conservative upper bound of the contributions of `tfs`.
fn partial_bound_tfs(
    tfs: &[(usize, u32)],
    cursors: &[PostingCursor],
    doc_len: u32,
    avg: f64,
) -> Result<f64> {
    let mut bound = 0.0f64;
    for (term, tf) in tfs {
        let value = bm25_term_score(cursors[*term].idf, *tf, doc_len as usize, avg);
        bound = next_up_nonnegative(bound + value.max(0.0))
            .ok_or_else(|| Error::invariant("text v4 MaxScore bound became non-finite"))?;
    }
    Ok(bound)
}

/// `partial` plus the block bounds of every non-essential term whose block
/// covers `doc`. A document is queued with the essential terms of the
/// moment known, so the terms not known for it are the non-essential ones.
fn maxscore_upper_bound(
    doc: u64,
    partial: f64,
    cursors: &[PostingCursor],
    essential: &[bool],
    hints: &mut [usize],
) -> Result<f64> {
    let mut bound = partial;
    for (term, cursor) in cursors.iter().enumerate() {
        if essential[term] {
            continue;
        }
        if let Some(block) = block_covering(&cursor.blocks, &mut hints[term], doc) {
            bound = next_up_nonnegative(bound + cursor.block_upper_bounds[block])
                .ok_or_else(|| Error::invariant("text v4 MaxScore bound became non-finite"))?;
        }
    }
    Ok(bound)
}

impl MaxScoreCandidate {
    /// Whether `term`'s occurrence in the document is known: the term was
    /// essential in the generation the candidate was queued in.
    fn knows(&self, term: usize, non_essential_since: &[u32]) -> bool {
        non_essential_since[term] > self.generation
    }

    fn tfs<'a>(&self, pending_tfs: &'a [(usize, u32)]) -> &'a [(usize, u32)] {
        &pending_tfs[self.tfs.clone()]
    }
}

/// A non-essential block MaxScore is completing candidates from: its index,
/// its postings and the position after the postings already passed.
type WalkedBlock = (usize, Arc<PostingBlock>, usize);

/// Decoded non-essential blocks, keyed by `(term, block)`.
struct MaxScoreState {
    fetch_hints: Vec<usize>,
    cache: BTreeMap<(usize, usize), Arc<PostingBlock>>,
    cache_bytes: usize,
    peak_bytes: usize,
    blocks_fetched: usize,
}

impl MaxScoreState {
    /// Drop cached blocks that end before `doc` (all of them for `None`).
    fn evict_before(&mut self, doc: Option<u64>) {
        let before = std::mem::take(&mut self.cache);
        let mut kept = BTreeMap::new();
        let mut bytes = 0usize;
        for ((term, block), postings) in before {
            let keep = match (doc, postings.last_doc()) {
                (Some(doc), Some(last)) => last >= doc,
                _ => false,
            };
            if keep {
                bytes = bytes.saturating_add(postings.heap_bytes());
                kept.insert((term, block), postings);
            }
        }
        self.cache = kept;
        self.cache_bytes = bytes;
    }
}

/// The pending queue's bytes: its candidates and its frequency list.
fn maxscore_pending_bytes(
    pending: &Vec<MaxScoreCandidate>,
    pending_tfs: &Vec<(usize, u32)>,
) -> usize {
    pending
        .capacity()
        .saturating_mul(std::mem::size_of::<MaxScoreCandidate>())
        .saturating_add(
            pending_tfs
                .capacity()
                .saturating_mul(std::mem::size_of::<(usize, u32)>()),
        )
}

/// Workspace MaxScore adds to the block-max reservation: a fetch round of
/// the largest blocks (compressed, raw and decoded), one retained block per
/// term, and the pending candidates.
/// Bytes one posting block of the query can occupy while it is decoded:
/// compressed, raw and decoded, for its largest block.
fn maxscore_block_bytes(cursors: &[PostingCursor]) -> usize {
    cursors
        .iter()
        .flat_map(|cursor| cursor.blocks.iter())
        .map(|block| {
            (block.wire.len as usize)
                .saturating_add(block.wire.raw_len as usize)
                .saturating_add(
                    (block.posting_count as usize).saturating_mul(MODELED_POSTING_BYTES),
                )
        })
        .max()
        .unwrap_or(0)
}

/// Bytes a fetched non-essential block holds for the rest of its round:
/// compressed, then decoded without positions. Its raw form lives only
/// while it is decoded, one block at a time.
fn maxscore_fetched_bytes(block: &PostingBlockRef) -> usize {
    (block.wire.len as usize)
        .saturating_add((block.posting_count as usize).saturating_mul(MODELED_POSTING_BYTES))
}

fn maxscore_workspace_bytes(cursors: &[PostingCursor], budget: MaxScoreBudget) -> usize {
    let cap = MAXSCORE_FETCH_BLOCKS_MAX;
    let largest_fetched = cursors
        .iter()
        .flat_map(|cursor| cursor.blocks.iter())
        .map(maxscore_fetched_bytes)
        .max()
        .unwrap_or(0);
    // The essential cursors' current blocks and the one being decoded, plus
    // a full round of fetched blocks: at most the round byte bound, which a
    // round's first candidate may pass.
    maxscore_block_bytes(cursors)
        .saturating_mul(cursors.len().saturating_add(1))
        .saturating_add(
            // A round's first candidate may pass the byte bound by its own
            // blocks: one per term at most (3.7 charged 64 terms' worth to
            // every query, whatever its term count).
            largest_fetched
                .saturating_mul(cap)
                .min(
                    budget
                        .fetch_round_bytes
                        .saturating_add(largest_fetched.saturating_mul(cursors.len())),
                )
                // 3.8: the batch cache holds distinct blocks, so never more
                // than the query's lists hold in all (a small corpus or a
                // rare term set reserves what it can use, not 32 MiB).
                .min(
                    cursors
                        .iter()
                        .flat_map(|cursor| cursor.blocks.iter())
                        .map(maxscore_fetched_bytes)
                        .fold(0usize, usize::saturating_add),
                ),
        )
        .saturating_add(
            cap.saturating_mul(MAXSCORE_PENDING_PER_FETCH_BLOCK)
                .next_power_of_two()
                .saturating_mul(2)
                .saturating_mul(std::mem::size_of::<MaxScoreCandidate>()),
        )
        // The frequency list never grows past its cap (one candidate's
        // worth beyond it at most, see `run_maxscore`).
        .saturating_add(
            budget
                .pending_tfs
                .saturating_add(cursors.len())
                .saturating_mul(std::mem::size_of::<(usize, u32)>()),
        )
        .saturating_add(
            cap.saturating_mul(std::mem::size_of::<Range<u64>>() + std::mem::size_of::<Bytes>()),
        )
}

fn posting_readahead_bytes(cursors: usize) -> u64 {
    (POSTING_READAHEAD_TOTAL_BYTES / cursors.max(1) as u64).min(POSTING_READAHEAD_MAX_BYTES)
}

/// The exhaustive scorer's windows: [`posting_readahead_bytes`] each.
fn equal_readahead_windows(entries: &BTreeMap<String, TermEntry>) -> Vec<u64> {
    vec![posting_readahead_bytes(entries.len()); entries.len()]
}

/// Compressed bytes of a term's whole posting list.
fn posting_list_bytes(blocks: &[PostingBlockRef]) -> u64 {
    blocks
        .iter()
        .map(|block| u64::from(block.wire.len))
        .fold(0u64, u64::saturating_add)
}

/// The block-max scorers' read-ahead windows, in `entries` order (3.8):
/// [`POSTING_READAHEAD_TOTAL_BYTES`] shared in proportion to each list's
/// bytes, each between [`POSTING_READAHEAD_MIN_BYTES`] and
/// [`POSTING_READAHEAD_MAX_BYTES`] and never past its own list. Cursors
/// consume their lists in document order, so a long list runs through its
/// window as often as a short one runs through a proportionally smaller
/// one; 3.7 gave every term `8 MiB / terms`, which made the long lists of
/// common words refill many times more often than the rest.
fn posting_readahead_windows(entries: &BTreeMap<String, TermEntry>) -> Vec<u64> {
    let lists = entries
        .values()
        .map(|entry| posting_list_bytes(&entry.blocks))
        .collect::<Vec<_>>();
    #[cfg(test)]
    if let Some(window) = test_knobs::get().window_bytes {
        return lists.iter().map(|list| window.min(*list).max(1)).collect();
    }
    let total = lists.iter().copied().fold(0u64, u64::saturating_add);
    lists
        .iter()
        .map(|&list| {
            let share = if total == 0 {
                0
            } else {
                u64::try_from(
                    u128::from(POSTING_READAHEAD_TOTAL_BYTES) * u128::from(list)
                        / u128::from(total),
                )
                .unwrap_or(u64::MAX)
            };
            share
                .clamp(POSTING_READAHEAD_MIN_BYTES, POSTING_READAHEAD_MAX_BYTES)
                .min(list.max(1))
        })
        .collect()
}

fn estimate_exact_search_workspace(
    entries: &BTreeMap<String, TermEntry>,
    windows: &[u64],
    groups: &[(String, Vec<SearchFilterValue>)],
    filters: &[FilterBlockRef],
    k: usize,
) -> Result<usize> {
    if windows.len() != entries.len() {
        return Err(Error::invariant(
            "text v4 read-ahead windows do not match the query terms",
        ));
    }
    // A cursor holds at most one read-ahead window beyond its current block,
    // queued as at most `MAX_READAHEAD_BLOCKS` entries and never more than
    // its list has blocks (3.8: 3.7 charged every term a 1,024-entry queue).
    let posting_bytes = entries
        .values()
        .zip(windows)
        .fold(0usize, |total, (entry, window)| {
            let readahead_queue = entry
                .blocks
                .len()
                // A growing queue allocates four entries at least.
                .clamp(4, MAX_READAHEAD_BLOCKS)
                .next_power_of_two()
                .saturating_mul(std::mem::size_of::<(usize, Bytes)>());
            let readahead = usize::try_from(*window)
                .unwrap_or(usize::MAX)
                .saturating_add(readahead_queue);
            let largest = entry
                .blocks
                .iter()
                .map(|block| {
                    (block.wire.len as usize)
                        // The raw block and its decoded position vectors can
                        // coexist while the cursor installs the successor.
                        .saturating_add((block.wire.raw_len as usize).saturating_mul(2))
                        .saturating_add(
                            (block.posting_count as usize).saturating_mul(MODELED_POSTING_BYTES),
                        )
                })
                .max()
                .unwrap_or(0);
            total
                .saturating_add(largest)
                .saturating_add(readahead)
                .saturating_add(std::mem::size_of::<PostingCursor>())
                .saturating_add(std::mem::size_of::<usize>())
                .saturating_add(std::mem::size_of::<(usize, PostingBlockRef)>())
                .saturating_add(std::mem::size_of::<Range<u64>>())
                .saturating_add(std::mem::size_of::<Bytes>())
                .saturating_add(
                    entry
                        .blocks
                        .capacity()
                        .saturating_mul(std::mem::size_of::<PostingBlockRef>()),
                )
                .saturating_add(
                    entry
                        .blocks
                        .capacity()
                        .saturating_mul(std::mem::size_of::<f64>()),
                )
                .saturating_add(entry.term.capacity())
        });
    let mut combined_bytes = 0usize;
    let mut filter_peak = 0usize;
    for (property, alternatives) in groups {
        let Ok(index) =
            filters.binary_search_by(|candidate| candidate.property.as_str().cmp(property))
        else {
            continue;
        };
        let reference = &filters[index];
        let dense_bytes = dense_mask_bytes(reference.row_count)?;
        let selected_indices = selected_filter_value_indices(reference, alternatives);
        let selected_index_bytes = selected_indices
            .capacity()
            .saturating_mul(std::mem::size_of::<usize>());
        let compressed_batch_peak = selected_indices
            .chunks(MAX_FILTER_RANGE_BATCH)
            .map(|batch| {
                batch.iter().fold(
                    batch.len().saturating_mul(
                        std::mem::size_of::<Range<u64>>()
                            .saturating_add(std::mem::size_of::<Bytes>()),
                    ),
                    |total, index| total.saturating_add(reference.values[*index].wire.len as usize),
                )
            })
            .max()
            .unwrap_or(0);
        let mut selected_value_peak = 0usize;
        let mut sparse_bytes = 0usize;
        let mut dense = false;
        for &index in &selected_indices {
            let selected = &reference.values[index];
            let decoded_bytes = match selected.encoding {
                FilterPostingEncoding::SparseDeltaVarint => usize::try_from(selected.cardinality)
                    .unwrap_or(usize::MAX)
                    .saturating_mul(std::mem::size_of::<u64>()),
                FilterPostingEncoding::DenseBitmap => dense_bytes,
            };
            selected_value_peak = selected_value_peak
                .max((selected.wire.raw_len as usize).saturating_add(decoded_bytes));
            match selected.encoding {
                FilterPostingEncoding::SparseDeltaVarint => {
                    sparse_bytes = sparse_bytes.saturating_add(decoded_bytes);
                }
                FilterPostingEncoding::DenseBitmap => dense = true,
            }
        }
        let group_bytes = if dense || sparse_bytes >= dense_bytes {
            dense_bytes
        } else {
            sparse_bytes
        };
        filter_peak = filter_peak.max(
            combined_bytes
                .saturating_add(selected_index_bytes)
                // Sparse append/dense conversion and group intersection can
                // briefly coexist with both inputs and one output.
                .saturating_add(group_bytes.saturating_mul(3))
                .saturating_add(compressed_batch_peak)
                .saturating_add(selected_value_peak),
        );
        combined_bytes = if combined_bytes == 0 {
            group_bytes
        } else {
            combined_bytes.min(group_bytes)
        };
    }
    let heap_bytes = k
        .saturating_add(1)
        .saturating_mul(std::mem::size_of::<RankedOrdinal>());
    let merge_bytes = entries.len().saturating_mul(
        std::mem::size_of::<CursorHead>()
            // Matched-cursor and successor-block index batches coexist at
            // posting block boundaries.
            .saturating_add(std::mem::size_of::<usize>().saturating_mul(2)),
    );
    Ok(posting_bytes
        .saturating_add(filter_peak)
        .saturating_add(heap_bytes)
        .saturating_add(merge_bytes)
        .saturating_add(estimated_text_result_bytes(k))
        .saturating_add(64 * 1024))
}

fn validate_global_stats(global: &TextV4GlobalStats) -> Result<()> {
    if global.document_count == 0
        || global
            .document_frequency
            .values()
            .any(|df| *df > global.document_count)
    {
        return Err(Error::invariant("global BM25 statistics are inconsistent"));
    }
    Ok(())
}

fn write_compressed_block<W: Write + Seek>(
    writer: &mut W,
    raw: &[u8],
    compression_level: i32,
    what: &str,
) -> Result<BlockRef> {
    if raw.is_empty() || raw.len() as u64 > MAX_RAW_BLOCK_BYTES {
        return Err(Error::invariant(format!(
            "text v4 {what} raw length is invalid"
        )));
    }
    let compressed = compress_block(raw, compression_level)
        .map_err(|error| Error::invariant(format!("text v4 {what} compression failed: {error}")))?;
    if compressed.is_empty() || compressed.len() as u64 > MAX_COMPRESSED_BLOCK_BYTES {
        return Err(Error::invariant(format!(
            "text v4 {what} compressed length is invalid"
        )));
    }
    let offset = writer.stream_position()?;
    writer.write_all(&compressed)?;
    Ok(BlockRef {
        offset,
        len: u32::try_from(compressed.len())
            .map_err(|_| Error::invariant("text v4 compressed block exceeds u32"))?,
        raw_len: u32::try_from(raw.len())
            .map_err(|_| Error::invariant("text v4 raw block exceeds u32"))?,
        compressed_crc32: crc32fast::hash(&compressed),
        raw_xxh3: non_zero_xxh3(raw),
    })
}

thread_local! {
    /// 3.8: one zstd compression context per thread and level, reset
    /// between blocks. A build writes a block per term (hundreds of
    /// thousands); 3.7 created and freed a context for each.
    static BLOCK_COMPRESSOR: std::cell::RefCell<Option<(i32, zstd::zstd_safe::CCtx<'static>)>> =
        const { std::cell::RefCell::new(None) };
}

/// `zstd::stream::encode_all(raw, level)` (a streaming frame without a
/// content size, as 3.7 wrote) on a reused context: the same bytes.
fn compress_block(raw: &[u8], level: i32) -> std::io::Result<Vec<u8>> {
    BLOCK_COMPRESSOR.with(|cell| {
        let Ok(mut slot) = cell.try_borrow_mut() else {
            return zstd::stream::encode_all(Cursor::new(raw), level);
        };
        if slot.as_ref().is_none_or(|(cached, _)| *cached != level) {
            let mut context = zstd::zstd_safe::CCtx::create();
            context
                .set_parameter(zstd::zstd_safe::CParameter::CompressionLevel(level))
                .map_err(|code| std::io::Error::other(zstd::zstd_safe::get_error_name(code)))?;
            *slot = Some((level, context));
        }
        let (_, context) = slot.as_mut().expect("context set above");
        context
            .reset(zstd::zstd_safe::ResetDirective::SessionOnly)
            .map_err(|code| std::io::Error::other(zstd::zstd_safe::get_error_name(code)))?;
        let mut encoder = zstd::stream::write::Encoder::with_context(Vec::new(), context);
        let written =
            std::io::copy(&mut Cursor::new(raw), &mut encoder).and_then(|_| encoder.finish());
        if written.is_err() {
            // Leave no half-used session behind.
            *slot = None;
        }
        written
    })
}

#[cfg(test)]
mod block_compressor_tests {
    use super::*;

    /// The reused context writes exactly what a fresh `encode_all` wrote,
    /// for any size (across the 8 KiB copy chunks and the 128 KiB zstd
    /// blocks), any content, after any earlier block and level.
    #[test]
    fn the_reused_context_writes_the_encode_all_bytes() {
        let mut state = 0x2545_F491_4F6C_DD1Du64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let sizes = [
            1usize, 7, 64, 255, 1_000, 4_096, 8_191, 8_192, 8_193, 70_000, 131_071, 131_072,
            131_073, 400_000, 1_100_000,
        ];
        for round in 0..3 {
            for &size in &sizes {
                for level in [1, 3, 9] {
                    // Compressible (small alphabet) and incompressible bytes.
                    let raw = (0..size)
                        .map(|index| {
                            if round == 1 {
                                next() as u8
                            } else {
                                (index as u64 % 13 + next() % 3) as u8
                            }
                        })
                        .collect::<Vec<_>>();
                    let expected = zstd::stream::encode_all(Cursor::new(&raw[..]), level).unwrap();
                    let actual = compress_block(&raw, level).unwrap();
                    assert!(
                        actual == expected,
                        "size {size} level {level} round {round}: bytes differ"
                    );
                }
            }
        }
    }
}

thread_local! {
    static BLOCK_DECOMPRESSOR: std::cell::RefCell<Option<zstd::bulk::Decompressor<'static>>> =
        const { std::cell::RefCell::new(None) };
}

fn decode_block(compressed: &[u8], reference: &BlockRef, what: &str) -> Result<Vec<u8>> {
    require_len(compressed, reference.len as usize, what)?;
    if crc32fast::hash(compressed) != reference.compressed_crc32 {
        return Err(Error::invariant(format!(
            "text v4 {what} compressed checksum mismatch"
        )));
    }
    validate_block_limits(reference)?;
    // One-shot decompression into a buffer of exactly the declared raw length
    // (a frame that decodes to more fails as too small for its destination),
    // with one decompression context reused per thread. A streaming decoder
    // per block allocated and released its context and window for every
    // posting block, which dominated full-text scoring.
    let mut raw = Vec::with_capacity(reference.raw_len as usize);
    BLOCK_DECOMPRESSOR
        .with(|slot| -> std::io::Result<usize> {
            let mut slot = slot.borrow_mut();
            let decompressor = match slot.as_mut() {
                Some(decompressor) => decompressor,
                None => slot.insert(zstd::bulk::Decompressor::new()?),
            };
            decompressor.decompress_to_buffer(compressed, &mut raw)
        })
        .map_err(|error| Error::invariant(format!("text v4 {what} decode failed: {error}")))?;
    require_len(&raw, reference.raw_len as usize, what)?;
    if non_zero_xxh3(&raw) != reference.raw_xxh3 {
        return Err(Error::invariant(format!(
            "text v4 {what} raw checksum mismatch"
        )));
    }
    Ok(raw)
}

fn validate_block_limits(reference: &BlockRef) -> Result<()> {
    if reference.len == 0
        || u64::from(reference.len) > MAX_COMPRESSED_BLOCK_BYTES
        || reference.raw_len == 0
        || u64::from(reference.raw_len) > MAX_RAW_BLOCK_BYTES
        || reference.raw_xxh3 == 0
    {
        return Err(Error::invariant(
            "text v4 block reference exceeds wire limits",
        ));
    }
    Ok(())
}

fn validate_footer(
    footer: &Footer,
    footer_offset: u64,
    state: &SearchLsmState,
    segment: &SearchSegmentRef,
) -> Result<()> {
    if footer.footer_version != FOOTER_VERSION || state.kind != SearchLsmKind::Text {
        return Err(Error::invariant(
            "text v4 footer version/generation kind is unsupported",
        ));
    }
    footer.binding.validate(state, segment)?;
    if footer.binding.version_table.offset != MAGIC_V4.len() as u64 {
        return Err(Error::invariant(
            "text v4 version table does not immediately follow magic",
        ));
    }
    let expected_digest = content_digest(
        &footer.binding.version_table,
        footer.delta_docs,
        footer.delta_total_len,
        &footer.doc_table,
        &footer.postings_region,
        &footer.dictionary,
        &footer.filters,
    )?;
    let expected_stats =
        text_segment_stats(segment.role, footer.delta_docs, footer.delta_total_len)?;
    if expected_digest != segment.content_xxh3
        || footer.doc_table.row_count != segment.live_payload_count
        || segment.complete_filter_properties
            != footer
                .filters
                .iter()
                .map(|filter| filter.property.clone())
                .collect::<Vec<_>>()
        || segment.stats != expected_stats
        || (segment.role == SearchSegmentRole::Base
            && (segment.suppress_count != 0
                || segment.mutation_count != segment.live_payload_count
                || u64::try_from(footer.delta_docs).ok() != Some(footer.doc_table.row_count)))
    {
        return Err(Error::invariant(
            "text v4 footer disagrees with segment statistics/content",
        ));
    }
    validate_layout(footer, footer_offset)
}

pub(super) fn text_segment_stats(
    role: SearchSegmentRole,
    documents: i64,
    total_len: i64,
) -> Result<SearchSegmentStats> {
    let (doc_count, total_len) = match role {
        SearchSegmentRole::Base => (
            SearchStatValue::Absolute(u64::try_from(documents).map_err(|_| {
                Error::invariant("text v4 base document count is negative or exceeds u64")
            })?),
            SearchStatValue::Absolute(u64::try_from(total_len).map_err(|_| {
                Error::invariant("text v4 base total length is negative or exceeds u64")
            })?),
        ),
        SearchSegmentRole::Delta => (
            SearchStatValue::Delta(documents),
            SearchStatValue::Delta(total_len),
        ),
    };
    Ok(SearchSegmentStats::Text {
        doc_count,
        total_len,
        term_df_violation_count: 0,
    })
}

fn validate_layout(footer: &Footer, footer_offset: u64) -> Result<()> {
    let version_end = footer
        .binding
        .version_table
        .offset
        .checked_add(footer.binding.version_table.len)
        .ok_or_else(|| Error::invariant("text v4 version range overflows"))?;
    let expected_doc_len = footer
        .doc_table
        .row_count
        .checked_mul(DOC_RECORD_LEN)
        .ok_or_else(|| Error::invariant("text v4 document table length overflows"))?;
    if footer.doc_table.offset != version_end
        || footer.doc_table.len != expected_doc_len
        || footer.doc_table.content_xxh3 == 0
    {
        return Err(Error::invariant(
            "text v4 document table reference is inconsistent",
        ));
    }
    let doc_end = footer
        .doc_table
        .offset
        .checked_add(footer.doc_table.len)
        .ok_or_else(|| Error::invariant("text v4 document table range overflows"))?;
    if footer.postings_region.offset != doc_end || footer.postings_region.metadata_xxh3 == 0 {
        return Err(Error::invariant(
            "text v4 postings region reference is inconsistent",
        ));
    }
    let mut previous_end = footer
        .postings_region
        .offset
        .checked_add(footer.postings_region.len)
        .ok_or_else(|| Error::invariant("text v4 postings region overflows"))?;
    if previous_end > footer_offset {
        return Err(Error::invariant("text v4 postings region overlaps footer"));
    }
    let mut previous_term: Option<&str> = None;
    for dictionary in &footer.dictionary {
        if dictionary.term_count == 0
            || dictionary.first_term.is_empty()
            || dictionary.first_term > dictionary.last_term
            || previous_term.is_some_and(|term| term >= dictionary.first_term.as_str())
        {
            return Err(Error::invariant(
                "text v4 sparse dictionary is not strictly ordered",
            ));
        }
        let range = dictionary.wire.range()?;
        validate_block_limits(&dictionary.wire)?;
        if range.start != previous_end || range.end > footer_offset {
            return Err(Error::invariant(
                "text v4 dictionary block ranges are not contiguous",
            ));
        }
        previous_end = range.end;
        previous_term = Some(&dictionary.last_term);
    }
    let mut previous_property: Option<&str> = None;
    for filter in &footer.filters {
        if filter.property.is_empty()
            || previous_property.is_some_and(|property| property >= filter.property.as_str())
        {
            return Err(Error::invariant(
                "text v4 filter directory is not strictly ordered",
            ));
        }
        validate_filter_directory(filter, footer.doc_table.row_count)?;
        for value in &filter.values {
            let range = value.wire.range()?;
            if range.start != previous_end || range.end > footer_offset {
                return Err(Error::invariant(
                    "text v4 filter posting block ranges are not contiguous",
                ));
            }
            previous_end = range.end;
        }
        previous_property = Some(&filter.property);
    }
    if previous_end != footer_offset {
        return Err(Error::invariant(
            "text v4 payload blocks do not end at footer",
        ));
    }
    Ok(())
}

fn content_digest(
    version_table: &SearchVersionTableRef,
    delta_docs: i64,
    delta_total_len: i64,
    doc_table: &DocTableRef,
    postings_region: &RegionRef,
    dictionary: &[DictionaryBlockRef],
    filters: &[FilterBlockRef],
) -> Result<u64> {
    let material = ContentDigestMaterial {
        domain: CONTENT_DOMAIN,
        format_version: FORMAT_VERSION,
        version_table,
        delta_docs,
        delta_total_len,
        doc_table,
        postings_region,
        dictionary,
        filters,
    };
    let encoded = serialize_bounded(&material, MAX_FOOTER_BYTES, "text v4 content digest")?;
    Ok(non_zero_xxh3(&encoded))
}

fn decode_trailer(bytes: &[u8]) -> Result<(u64, u32)> {
    if bytes.len() != TRAILER_LEN || &bytes[..8] != TRAILER_MAGIC {
        return Err(Error::invariant("text v4 trailer magic/length mismatch"));
    }
    Ok((read_u64(bytes, 8)?, read_u32(bytes, 16)?))
}

fn serialize_bounded<T: Serialize + ?Sized>(value: &T, limit: u64, what: &str) -> Result<Vec<u8>> {
    let encoded = bincode_options(limit)
        .serialize(value)
        .map_err(|error| Error::invariant(format!("{what} encode failed: {error}")))?;
    if encoded.is_empty() || encoded.len() as u64 > limit {
        return Err(Error::invariant(format!("{what} exceeds its wire limit")));
    }
    Ok(encoded)
}

fn deserialize_bounded<T: DeserializeOwned>(bytes: &[u8], limit: u64, what: &str) -> Result<T> {
    if bytes.is_empty() || bytes.len() as u64 > limit {
        return Err(Error::invariant(format!("{what} length is invalid")));
    }
    bincode_options(limit)
        .deserialize(bytes)
        .map_err(|error| Error::invariant(format!("{what} decode failed: {error}")))
}

fn bincode_options(limit: u64) -> impl Options {
    bincode::DefaultOptions::new()
        .with_fixint_encoding()
        .reject_trailing_bytes()
        .with_limit(limit)
}

fn require_len(bytes: &[u8], expected: usize, what: &str) -> Result<()> {
    if bytes.len() != expected {
        return Err(Error::invariant(format!(
            "text v4 {what} range returned {} bytes, expected {expected}",
            bytes.len()
        )));
    }
    Ok(())
}

fn read_u32(bytes: &[u8], offset: usize) -> Result<u32> {
    let end = offset
        .checked_add(4)
        .ok_or_else(|| Error::invariant("text v4 u32 offset overflows"))?;
    let value = bytes
        .get(offset..end)
        .ok_or_else(|| Error::invariant("text v4 u32 is out of bounds"))?;
    Ok(u32::from_le_bytes(
        value.try_into().expect("checked text v4 u32"),
    ))
}

fn read_u64(bytes: &[u8], offset: usize) -> Result<u64> {
    let end = offset
        .checked_add(8)
        .ok_or_else(|| Error::invariant("text v4 u64 offset overflows"))?;
    let value = bytes
        .get(offset..end)
        .ok_or_else(|| Error::invariant("text v4 u64 is out of bounds"))?;
    Ok(u64::from_le_bytes(
        value.try_into().expect("checked text v4 u64"),
    ))
}

fn non_zero_xxh3(bytes: &[u8]) -> u64 {
    xxh3_64(bytes).max(1)
}

fn non_zero_digest(hasher: Xxh3) -> u64 {
    hasher.digest().max(1)
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;
    use std::sync::Mutex;

    use async_trait::async_trait;

    use super::*;
    use crate::search_lsm::{SearchLsmStatus, SearchSegmentPayload};
    use crate::text::parse_query;

    #[derive(Debug)]
    struct MemorySource {
        body: Bytes,
        ranges: Mutex<Vec<Range<u64>>>,
    }

    #[async_trait]
    impl SearchVersionRangeSource for MemorySource {
        async fn read_range(&self, range: Range<u64>) -> Result<Bytes> {
            self.ranges.lock().unwrap().push(range.clone());
            let start = usize::try_from(range.start)
                .map_err(|_| Error::invariant("test range start does not fit usize"))?;
            let end = usize::try_from(range.end)
                .map_err(|_| Error::invariant("test range end does not fit usize"))?;
            self.body
                .get(start..end)
                .map(Bytes::copy_from_slice)
                .ok_or_else(|| Error::invariant("test range leaves text v4 body"))
        }
    }

    fn node(value: u64) -> [u8; 16] {
        let mut id = [0u8; 16];
        id[8..].copy_from_slice(&value.to_be_bytes());
        id
    }

    fn state() -> SearchLsmState {
        SearchLsmState {
            index_name: "law_fts".into(),
            kind: SearchLsmKind::Text,
            catalog_signature: "text-catalog-v1".into(),
            generation_id: Uuid::from_u128(11),
            status: SearchLsmStatus::Building,
            ..SearchLsmState::default()
        }
    }

    fn context() -> TextV4BuildContext {
        TextV4BuildContext {
            analyzer: TextAnalyzer::default(),
            sst_id: Uuid::from_u128(12),
            event_ranges: vec![SearchEventRange::new(20, 24)],
            complete_filter_properties: vec!["ambito".into(), "vigente".into()],
        }
    }

    fn payload(text: &str, vigente: bool, ambito: &str) -> TextV4Payload {
        TextV4Payload {
            text: text.into(),
            filters: BTreeMap::from([
                ("vigente".into(), SearchFilterValue::Bool(vigente)),
                ("ambito".into(), SearchFilterValue::String(ambito.into())),
            ]),
        }
    }

    fn base_state() -> SearchLsmState {
        SearchLsmState {
            base_frontier: Some(1),
            next_event_seq: 1,
            ..state()
        }
    }

    fn base_context(sst_id: u128) -> TextV4BuildContext {
        TextV4BuildContext {
            analyzer: TextAnalyzer::default(),
            sst_id: Uuid::from_u128(sst_id),
            event_ranges: vec![SearchEventRange::new(0, 1)],
            complete_filter_properties: vec!["ambito".into(), "vigente".into()],
        }
    }

    async fn base_global_stats(reader: &TextV4Reader, query: &TextQuery) -> TextV4GlobalStats {
        let mut terms = query
            .base_terms()
            .into_iter()
            .map(str::to_owned)
            .collect::<BTreeSet<_>>();
        for prefix in &query.prefixes {
            terms.extend(reader.expand_prefix(prefix).await.unwrap());
        }
        let document_frequency = {
            let mut values = BTreeMap::new();
            for term in terms {
                values.insert(
                    term.clone(),
                    u64::try_from(reader.term_delta_df(&term).await.unwrap()).unwrap(),
                );
            }
            values
        };
        let SearchSegmentStats::Text {
            doc_count: SearchStatValue::Absolute(document_count),
            total_len: SearchStatValue::Absolute(total_document_len),
            term_df_violation_count: 0,
        } = reader.segment().stats
        else {
            panic!("test reader must be an authoritative base");
        };
        TextV4GlobalStats {
            document_count,
            total_document_len,
            document_frequency,
        }
    }

    fn assert_search_parity(exhaustive: &TextV4SearchResult, block_max: &TextV4SearchResult) {
        assert_eq!(
            exhaustive.applied_filter_groups,
            block_max.applied_filter_groups
        );
        assert_eq!(exhaustive.hits.len(), block_max.hits.len());
        for (expected, actual) in exhaustive.hits.iter().zip(&block_max.hits) {
            assert_eq!(expected.node_id, actual.node_id);
            assert_eq!(expected.lsn, actual.lsn);
            assert_eq!(expected.payload_fingerprint, actual.payload_fingerprint);
            assert_eq!(expected.score.to_bits(), actual.score.to_bits());
        }
    }

    fn mutations() -> Vec<TextV4Mutation> {
        vec![
            TextV4Mutation {
                node_id: node(3),
                lsn: 23,
                before: Some(payload("contrato temporal derogado", false, "laboral")),
                after: None,
            },
            TextV4Mutation {
                node_id: node(1),
                lsn: 21,
                before: None,
                after: Some(payload("contrato laboral vigente salario", true, "laboral")),
            },
            TextV4Mutation {
                node_id: node(2),
                lsn: 22,
                before: Some(payload("norma civil antigua", false, "civil")),
                after: Some(payload("norma laboral vigente contrato", true, "laboral")),
            },
            TextV4Mutation {
                node_id: node(4),
                lsn: 24,
                before: Some(payload("sin cambio", true, "civil")),
                after: Some(payload("SIN   CAMBIO", true, "civil")),
            },
        ]
    }

    #[tokio::test]
    async fn deterministic_round_trip_signed_stats_filters_tombstone_and_phrase_search() {
        let options = TextV4BuildOptions {
            postings_per_block: 1,
            terms_per_dictionary_block: 2,
            compression_level: 1,
        };
        let first = build_delta_v4(&state(), context(), mutations(), options)
            .unwrap()
            .unwrap();
        let second = build_delta_v4(&state(), context(), mutations(), options)
            .unwrap()
            .unwrap();
        assert_eq!(first.body, second.body);
        assert_eq!(first.output, second.output);
        let legacy_cursor = Cursor::new(Vec::new());
        let (legacy_cursor, legacy_output) =
            write_delta_v4_in_memory(legacy_cursor, &state(), context(), mutations(), options)
                .unwrap()
                .unwrap();
        assert_eq!(first.body.as_ref(), legacy_cursor.into_inner());
        assert_eq!(first.output, legacy_output);
        assert_eq!(first.output.segment.mutation_count, 3);
        assert_eq!(first.output.segment.live_payload_count, 2);
        assert_eq!(first.output.segment.suppress_count, 1);
        assert_eq!(
            first.output.segment.stats,
            SearchSegmentStats::Text {
                doc_count: SearchStatValue::Delta(0),
                total_len: SearchStatValue::Delta(2),
                term_df_violation_count: 0,
            }
        );

        let source = Arc::new(MemorySource {
            body: first.body.clone(),
            ranges: Mutex::new(Vec::new()),
        });
        let reader = TextV4Reader::open(
            source.clone(),
            first.body.len() as u64,
            &state(),
            &first.output.segment,
        )
        .await
        .unwrap();
        assert_eq!(reader.term_delta_df("contrato").await.unwrap(), 1);
        assert_eq!(reader.term_delta_df("vigente").await.unwrap(), 2);
        assert_eq!(reader.term_delta_df("derogado").await.unwrap(), -1);
        // Dictionary block cache: re-resolving terms from an already-decoded
        // block must not issue new range reads (a term is commonly resolved
        // twice per query: delta-df reconciliation, then postings).
        let reads_after_first_pass = source.ranges.lock().unwrap().len();
        assert_eq!(reader.term_delta_df("contrato").await.unwrap(), 1);
        assert_eq!(reader.term_delta_df("vigente").await.unwrap(), 2);
        assert_eq!(
            source.ranges.lock().unwrap().len(),
            reads_after_first_pass,
            "cached dictionary blocks must serve repeat term lookups"
        );
        let mut term_deltas = Vec::new();
        for block in 0..reader.term_delta_block_count() {
            let page = reader.read_term_delta_block(block).await.unwrap();
            assert!(
                page.len() <= options.terms_per_dictionary_block,
                "one read must remain bounded by one dictionary block"
            );
            term_deltas.extend(page);
        }
        assert!(term_deltas
            .windows(2)
            .all(|pair| pair[0].term < pair[1].term));
        assert!(term_deltas
            .iter()
            .any(|entry| entry.term == "derogado" && entry.delta_df == -1));
        assert!(reader
            .read_term_delta_block(reader.term_delta_block_count())
            .await
            .is_err());

        let query = parse_query("\"contrato laboral\" vigente");
        let result = reader
            .search_query_exact(
                &query,
                &TextV4GlobalStats {
                    document_count: 100,
                    total_document_len: 1_000,
                    document_frequency: BTreeMap::from([
                        ("contrato".into(), 10),
                        ("laboral".into(), 20),
                        ("vigente".into(), 5),
                    ]),
                },
                10,
                &[
                    ("vigente".into(), vec![SearchFilterValue::Bool(true)]),
                    (
                        "ambito".into(),
                        vec![SearchFilterValue::String("laboral".into())],
                    ),
                ],
            )
            .await
            .unwrap();
        assert_eq!(result.applied_filter_groups, 2);
        assert_eq!(result.hits.len(), 1);
        assert_eq!(result.hits[0].node_id, node(1));
        let guarded = reader
            .search_query_base_block_max_exact(
                &query,
                &TextV4GlobalStats {
                    document_count: 100,
                    total_document_len: 1_000,
                    document_frequency: BTreeMap::from([
                        ("contrato".into(), 10),
                        ("laboral".into(), 20),
                        ("vigente".into(), 5),
                    ]),
                },
                10,
                &[
                    ("vigente".into(), vec![SearchFilterValue::Bool(true)]),
                    (
                        "ambito".into(),
                        vec![SearchFilterValue::String("laboral".into())],
                    ),
                ],
            )
            .await
            .unwrap();
        assert_search_parity(&result, &guarded);
        assert_eq!(guarded.block_max_fallback, Some("non_authoritative_base"));
        let tombstone = reader
            .version_reader()
            .point_probe(node(3))
            .await
            .unwrap()
            .unwrap();
        assert!(matches!(
            tombstone.operation,
            SearchVersionOperation::Suppress
        ));
        reader.verify_all().await.unwrap();
    }

    #[tokio::test]
    async fn authoritative_base_round_trip_uses_absolute_stats_and_exact_search() {
        let documents = vec![
            TextV4Mutation {
                node_id: node(2),
                lsn: 42,
                before: None,
                after: Some(payload("norma civil vigente", true, "civil")),
            },
            TextV4Mutation {
                node_id: node(1),
                lsn: 41,
                before: None,
                after: Some(payload("contrato laboral vigente salario", true, "laboral")),
            },
        ];
        let artifact = build_base_v4(
            &state(),
            context(),
            documents,
            TextV4BuildOptions {
                postings_per_block: 1,
                terms_per_dictionary_block: 2,
                compression_level: 1,
            },
        )
        .unwrap()
        .unwrap();
        assert_eq!(artifact.output.segment.role, SearchSegmentRole::Base);
        assert_eq!(artifact.output.segment.mutation_count, 2);
        assert_eq!(artifact.output.segment.live_payload_count, 2);
        assert_eq!(artifact.output.segment.suppress_count, 0);
        assert_eq!(
            artifact.output.segment.stats,
            SearchSegmentStats::Text {
                doc_count: SearchStatValue::Absolute(2),
                total_len: SearchStatValue::Absolute(7),
                term_df_violation_count: 0,
            }
        );

        let reader = TextV4Reader::open(
            Arc::new(MemorySource {
                body: artifact.body.clone(),
                ranges: Mutex::new(Vec::new()),
            }),
            artifact.body.len() as u64,
            &state(),
            &artifact.output.segment,
        )
        .await
        .unwrap();
        assert_eq!(reader.delta_docs(), 2);
        assert_eq!(reader.delta_total_len(), 7);
        assert_eq!(reader.term_delta_df("vigente").await.unwrap(), 2);
        assert_eq!(reader.term_delta_df("contrato").await.unwrap(), 1);
        let result = reader
            .search_query_exact(
                &parse_query("contrato vigente"),
                &TextV4GlobalStats {
                    document_count: 2,
                    total_document_len: 7,
                    document_frequency: BTreeMap::from([
                        ("contrato".into(), 1),
                        ("vigente".into(), 2),
                    ]),
                },
                10,
                &[(
                    "ambito".into(),
                    vec![SearchFilterValue::String("laboral".into())],
                )],
            )
            .await
            .unwrap();
        assert_eq!(result.hits.len(), 1);
        assert_eq!(result.hits[0].node_id, node(1));
        reader.verify_all().await.unwrap();

        let before_image = TextV4Mutation {
            node_id: node(1),
            lsn: 1,
            before: Some(payload("viejo", false, "civil")),
            after: Some(payload("nuevo", true, "laboral")),
        };
        assert!(build_base_v4(
            &state(),
            context(),
            vec![before_image],
            TextV4BuildOptions::default(),
        )
        .is_err());
        let suppression = TextV4Mutation {
            node_id: node(1),
            lsn: 1,
            before: None,
            after: None,
        };
        assert!(build_base_v4(
            &state(),
            context(),
            vec![suppression],
            TextV4BuildOptions::default(),
        )
        .is_err());
    }

    #[tokio::test]
    async fn authoritative_base_block_max_matches_exhaustive_for_all_query_shapes() {
        let documents = (1..=64)
            .map(|value| {
                let text = match value {
                    // max_tf=4 belongs to this long document.
                    1 => "rare rare rare rare common phrase alpha alphanumeric extra words",
                    // min_doc_len=1 belongs to a different document in the
                    // same rare posting block.
                    2 => "rare",
                    3 => "phrase alpha common tie",
                    64 => "alpine common tail tie",
                    _ => "common tail tie",
                };
                TextV4Mutation {
                    node_id: node(value),
                    lsn: value,
                    before: None,
                    after: Some(payload(
                        text,
                        value % 2 == 0,
                        if value % 3 == 0 { "civil" } else { "laboral" },
                    )),
                }
            })
            .collect::<Vec<_>>();
        let artifact = build_base_v4(
            &base_state(),
            base_context(0xB10C),
            documents,
            TextV4BuildOptions {
                postings_per_block: 4,
                terms_per_dictionary_block: 3,
                compression_level: 1,
            },
        )
        .unwrap()
        .unwrap();
        let reader = TextV4Reader::open(
            Arc::new(MemorySource {
                body: artifact.body.clone(),
                ranges: Mutex::new(Vec::new()),
            }),
            artifact.body.len() as u64,
            &base_state(),
            &artifact.output.segment,
        )
        .await
        .unwrap();

        let rare = reader.lookup_term("rare").await.unwrap().unwrap();
        assert_eq!(rare.blocks[0].max_tf, 4);
        assert_eq!(rare.blocks[0].min_doc_len, 1);
        let filters = vec![("vigente".into(), vec![SearchFilterValue::Bool(true)])];
        let cases = vec![
            ("ordinary", parse_query("rare common"), 1, Vec::new()),
            ("phrase", parse_query("\"phrase alpha\""), 5, Vec::new()),
            ("prefix", parse_query("alp*"), 5, Vec::new()),
            ("filter", parse_query("common"), 5, filters),
            ("ties", parse_query("tie"), 3, Vec::new()),
            ("k_above_matches", parse_query("rare"), 10, Vec::new()),
        ];
        let mut skipped = 0usize;
        for (name, query, k, groups) in cases {
            let global = base_global_stats(&reader, &query).await;
            let exhaustive = reader
                .search_query_exact(&query, &global, k, &groups)
                .await
                .unwrap();
            let block_max = reader
                .search_query_base_block_max_exact(&query, &global, k, &groups)
                .await
                .unwrap();
            assert_search_parity(&exhaustive, &block_max);
            assert!(block_max.block_max_pruning);
            assert_eq!(block_max.block_max_fallback, None);
            assert!(block_max.posting_blocks_fetched <= exhaustive.posting_blocks_fetched);
            if name == "ordinary" {
                assert!(block_max.posting_blocks_skipped > 0);
                assert!(block_max.posting_blocks_fetched < exhaustive.posting_blocks_fetched);
            }
            if name == "ties" {
                assert_eq!(
                    block_max.posting_blocks_skipped, 0,
                    "an upper bound equal to the kth score must not be pruned"
                );
            }
            skipped = skipped.saturating_add(block_max.posting_blocks_skipped);
        }
        assert!(
            skipped > 0,
            "the high-score prefix must prune low-score common tail blocks"
        );
    }

    /// Zipf-like text: a few words occur in nearly every document, most are
    /// rare. MaxScore stops walking the common words once the threshold
    /// passes their bounds, and must still return exactly the exhaustive
    /// scorer's hits and scores, with or without a filter and at every k.
    #[tokio::test]
    async fn maxscore_matches_exhaustive_on_zipf_text_and_skips_common_terms() {
        fn mix(mut x: u64) -> u64 {
            x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
            x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            x ^ (x >> 31)
        }
        // Word w_i with probability ~ 1/(i+1) over 400 words.
        let weights = (0..400).map(|i| 1.0 / (i as f64 + 1.0)).collect::<Vec<_>>();
        let total = weights.iter().sum::<f64>();
        let pick = |seed: u64| {
            let mut target = (mix(seed) % 1_000_000) as f64 / 1_000_000.0 * total;
            for (index, weight) in weights.iter().enumerate() {
                if target < *weight {
                    return index;
                }
                target -= weight;
            }
            weights.len() - 1
        };
        let documents = (1..=2_000u64)
            .map(|doc| {
                let len = 20 + mix(doc) % 40;
                let text = (0..len)
                    .map(|position| format!("w{}", pick(doc * 1_000 + position)))
                    .collect::<Vec<_>>()
                    .join(" ");
                TextV4Mutation {
                    node_id: node(doc),
                    lsn: doc,
                    before: None,
                    after: Some(payload(
                        &text,
                        doc % 3 != 0,
                        if doc % 5 == 0 { "civil" } else { "laboral" },
                    )),
                }
            })
            .collect::<Vec<_>>();
        let artifact = build_base_v4(
            &base_state(),
            base_context(0x3A5C),
            documents,
            TextV4BuildOptions {
                postings_per_block: 16,
                terms_per_dictionary_block: 8,
                compression_level: 1,
            },
        )
        .unwrap()
        .unwrap();
        let reader = TextV4Reader::open(
            Arc::new(MemorySource {
                body: artifact.body.clone(),
                ranges: Mutex::new(Vec::new()),
            }),
            artifact.body.len() as u64,
            &base_state(),
            &artifact.output.segment,
        )
        .await
        .unwrap();
        let mut skipped = 0usize;
        let mut fetched = (0usize, 0usize);
        for case in 0..60u64 {
            let terms = 2 + (mix(case ^ 0xABCD) % 10) as usize;
            let text = (0..terms)
                .map(|position| format!("w{}", pick(case * 7_919 + position as u64 + 17)))
                .collect::<Vec<_>>()
                .join(" ");
            let query = parse_query(&text);
            let global = base_global_stats(&reader, &query).await;
            let groups = if case % 4 == 3 {
                vec![("vigente".into(), vec![SearchFilterValue::Bool(true)])]
            } else {
                Vec::new()
            };
            for k in [1usize, 5, 20, 100] {
                let exhaustive = reader
                    .search_query_exact(&query, &global, k, &groups)
                    .await
                    .unwrap();
                let maxscore = reader
                    .search_query_base_block_max_exact(&query, &global, k, &groups)
                    .await
                    .unwrap();
                assert_search_parity(&exhaustive, &maxscore);
                assert_eq!(maxscore.block_max_fallback, None, "{text} k={k}");
                skipped = skipped.saturating_add(maxscore.posting_blocks_skipped);
                fetched.0 = fetched.0.saturating_add(exhaustive.posting_blocks_fetched);
                fetched.1 = fetched.1.saturating_add(maxscore.posting_blocks_fetched);
            }
        }
        assert!(skipped > 0, "common terms must leave posting blocks unread");

        // The open-time warm-up covers the dictionary, the doc table and the
        // version table, validates them, and respects its budget.
        assert_eq!(reader.prefetch_read_metadata(0).await.unwrap(), 0);
        let warmed = reader.prefetch_read_metadata(u64::MAX).await.unwrap();
        assert!(warmed >= 2_000 * DOC_RECORD_LEN, "{warmed}");
        // All or nothing in 3.5.4; the partial warm-up keeps what fits.
        assert_eq!(
            reader
                .prefetch_read_metadata_all_or_nothing(warmed - 1)
                .await
                .unwrap(),
            0
        );
        let partial = reader
            .prefetch_read_metadata_partial(warmed - 1)
            .await
            .unwrap();
        assert!(
            partial.total() > 0 && partial.total() < warmed,
            "{partial:?}"
        );
        // Posting heads: nothing without a budget, every head with an
        // unbounded one, and never more than the budget.
        assert_eq!(reader.prefetch_posting_heads(0).await.unwrap(), 0);
        let heads = reader.prefetch_posting_heads(u64::MAX).await.unwrap();
        assert!(heads > 0);
        let partial = reader.prefetch_posting_heads(heads / 2).await.unwrap();
        assert!(partial > 0 && partial <= heads / 2, "{partial} of {heads}");

        // The same segment under statistics it is not authoritative for (a
        // delta of a larger generation): the segment scorer still equals the
        // exhaustive one.
        for case in 0..20u64 {
            let text = (0..4)
                .map(|position| format!("w{}", pick(case * 104_729 + position + 5)))
                .collect::<Vec<_>>()
                .join(" ");
            let query = parse_query(&text);
            let mut global = base_global_stats(&reader, &query).await;
            global.document_count += 5_000;
            global.total_document_len += 5_000 * 40;
            for df in global.document_frequency.values_mut() {
                *df += 7;
            }
            for k in [1usize, 10, 50] {
                let exhaustive = reader
                    .search_query_exact(&query, &global, k, &[])
                    .await
                    .unwrap();
                let segment = reader
                    .search_query_segment_block_max_exact(&query, &global, k, &[])
                    .await
                    .unwrap();
                assert_search_parity(&exhaustive, &segment);
                assert_eq!(segment.block_max_fallback, None, "{text} k={k}");
            }
        }
        // A 2k-document corpus with k up to 100 leaves little to prune; the
        // point here is exactness. Block savings at scale are measured on
        // the benchmark corpus.
        assert!(
            fetched.1 < fetched.0,
            "MaxScore must read fewer blocks than the exhaustive scorer: {fetched:?}"
        );
    }

    /// 3.8: the column decoder returns the values the 3.7 row decoder did
    /// (ordinals, document lengths, term frequencies and, when kept,
    /// positions) on random blocks, including blocks spanning more than
    /// `u32::MAX` ordinals and term frequencies past `u16::MAX`, and a
    /// directory entry that disagrees with the block still fails closed.
    #[test]
    fn posting_columns_match_the_rows_on_random_blocks() {
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = move |bound: u64| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state % bound.max(1)
        };
        for round in 0..240u64 {
            let count = 1 + next(300) as usize;
            let mut doc = next(1 << 40);
            let mut postings = Vec::with_capacity(count);
            for index in 0..count {
                let doc_len = 1 + next(200) as u32;
                let mut tf = 1 + next(u64::from(doc_len)) as u32;
                let mut doc_len = doc_len;
                if round % 11 == 0 && index == count / 2 {
                    tf = 70_000;
                    doc_len = 70_001;
                }
                let step = doc_len / tf;
                postings.push(Posting {
                    doc,
                    doc_len,
                    positions: (0..tf).map(|position| position * step).collect(),
                });
                let gap = if round % 7 == 0 && index == count / 3 {
                    u64::from(u32::MAX) + 1 + next(1 << 20)
                } else {
                    1 + next(1_000)
                };
                doc += gap;
            }
            let raw = encode_posting_block(&postings).expect("encode");
            let reference = PostingBlockRef {
                first_doc: postings[0].doc,
                last_doc: postings[count - 1].doc,
                posting_count: count as u32,
                max_tf: postings
                    .iter()
                    .map(|posting| posting.positions.len() as u32)
                    .max()
                    .unwrap(),
                min_doc_len: postings
                    .iter()
                    .map(|posting| posting.doc_len)
                    .min()
                    .unwrap(),
                wire: BlockRef {
                    offset: 0,
                    len: 0,
                    raw_len: 0,
                    compressed_crc32: 0,
                    raw_xxh3: 0,
                },
            };
            let rows = decode_posting_block(&raw, &reference, true).expect("rows");
            assert_eq!(rows.len(), count);
            for (decoded, expected) in rows.iter().zip(&postings) {
                assert_eq!(decoded.doc, expected.doc);
                assert_eq!(decoded.doc_len, expected.doc_len);
                assert_eq!(decoded.positions, expected.positions);
            }
            for keep in [false, true] {
                let columns = decode_posting_columns(&raw, &reference, keep).expect("columns");
                assert_eq!(columns.len(), count);
                assert_eq!(columns.has_positions(), keep);
                for (index, expected) in postings.iter().enumerate() {
                    assert_eq!(
                        columns.get(index),
                        Some(PostingAt {
                            doc: expected.doc,
                            doc_len: expected.doc_len,
                            tf: expected.positions.len() as u32,
                        })
                    );
                    let positions: &[u32] = if keep { &expected.positions } else { &[] };
                    assert_eq!(columns.positions(index), positions);
                }
                if !keep {
                    let wide_docs = reference.last_doc - reference.first_doc > u64::from(u32::MAX);
                    let wide_tfs = reference.max_tf > u32::from(u16::MAX);
                    let per_posting =
                        if wide_docs { 8 } else { 4 } + if wide_tfs { 4 } else { 2 } + 4;
                    assert_eq!(columns.heap_bytes(), per_posting * count, "round {round}");
                }
            }
            let mut wrong = Vec::new();
            let mut bad = reference.clone();
            bad.max_tf += 1;
            wrong.push(bad);
            let mut bad = reference.clone();
            bad.min_doc_len += 1;
            wrong.push(bad);
            let mut bad = reference.clone();
            bad.last_doc += 1;
            wrong.push(bad);
            let mut bad = reference.clone();
            bad.first_doc += 1;
            wrong.push(bad);
            if reference.first_doc > 0 {
                let mut bad = reference.clone();
                bad.first_doc -= 1;
                wrong.push(bad);
            }
            for bad in &wrong {
                for keep in [false, true] {
                    assert!(
                        decode_posting_columns(&raw, bad, keep).is_err(),
                        "round {round}: {bad:?}"
                    );
                }
            }
        }
    }

    /// MaxScore's merged scoring sums the known and the fetched term
    /// frequencies in term order, exactly as sorting their concatenation
    /// and summing did (bit for bit). The MaxScore-against-exhaustive tests
    /// above check the whole scorer bit for bit.
    #[test]
    fn maxscore_merged_scores_equal_the_sorted_concatenation() {
        let cursors = (0..12u32)
            .map(|term| PostingCursor {
                term: format!("t{term}"),
                idf: 0.1 + f64::from(term).sqrt() * 1.37,
                blocks: Vec::new(),
                block_upper_bounds: Vec::new(),
                next_block: 0,
                postings: empty_postings(),
                keep_positions: false,
                prefetched: VecDeque::new(),
                prefetched_bytes: 0,
                readahead_bytes: 0,
                next_posting: 0,
                skip_through: None,
            })
            .collect::<Vec<_>>();
        for case in 0..2_000u64 {
            let mut left = Vec::new();
            let mut right = Vec::new();
            for term in 0..12usize {
                let pick = (case.wrapping_mul(2_654_435_761) >> (term * 2)) & 3;
                let tf = 1 + ((case >> term) % 7) as u32;
                match pick {
                    1 => left.push((term, tf)),
                    2 => right.push((term, tf)),
                    _ => {}
                }
            }
            let doc_len = 5 + (case % 90) as u32;
            let mut sorted = left.iter().chain(&right).copied().collect::<Vec<_>>();
            sorted.sort_unstable_by_key(|(term, _)| *term);
            assert_eq!(
                score_merged_tfs(&left, &right, &cursors, doc_len, 41.5).to_bits(),
                score_tfs(&sorted, &cursors, doc_len, 41.5).to_bits()
            );
        }
    }

    /// The decoded-block cache (`v4_block_cache.rs`): a repeated search is
    /// answered with the same hits and scores bit for bit, reads no posting
    /// or dictionary byte and decodes no posting; a small budget is never
    /// exceeded; with the cache off every search decodes again.
    #[tokio::test]
    async fn decoded_block_cache_answers_repeat_searches_identically_within_budget() {
        // Asserts exact values of process-global state that other tests of this
        // binary change: runs alone in a process of its own.
        if !crate::test_process::run_in_own_process(
            module_path!(),
            "decoded_block_cache_answers_repeat_searches_identically_within_budget",
        ) {
            return;
        }
        fn mix(mut x: u64) -> u64 {
            x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
            x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            x ^ (x >> 31)
        }
        let word = |seed: u64| format!("w{}", (mix(seed) % 300) * (mix(seed ^ 7) % 300) / 300);
        let documents = (1..=3_000u64)
            .map(|doc| {
                let len = 10 + mix(doc) % 50;
                let text = (0..len)
                    .map(|position| word(doc * 1_000 + position))
                    .collect::<Vec<_>>()
                    .join(" ");
                TextV4Mutation {
                    node_id: node(doc),
                    lsn: doc,
                    before: None,
                    after: Some(payload(&text, doc % 2 == 0, "civil")),
                }
            })
            .collect::<Vec<_>>();
        let artifact = build_base_v4(
            &base_state(),
            base_context(0xB10C),
            documents,
            TextV4BuildOptions {
                postings_per_block: 32,
                terms_per_dictionary_block: 8,
                compression_level: 1,
            },
        )
        .unwrap()
        .unwrap();
        let source = Arc::new(MemorySource {
            body: artifact.body.clone(),
            ranges: Mutex::new(Vec::new()),
        });
        let reader = TextV4Reader::open(
            source.clone(),
            artifact.body.len() as u64,
            &base_state(),
            &artifact.output.segment,
        )
        .await
        .unwrap();
        let postings_start = reader.footer.postings_region.offset;
        let postings_end = postings_start + reader.footer.postings_region.len;
        let dictionary = reader
            .footer
            .dictionary
            .iter()
            .map(|block| block.wire.range().unwrap())
            .collect::<Vec<_>>();
        let block_reads = |ranges: &[Range<u64>]| {
            ranges
                .iter()
                .filter(|range| {
                    (range.start >= postings_start && range.end <= postings_end)
                        || dictionary.contains(range)
                })
                .count()
        };
        let queries = (0..40u64)
            .map(|case| {
                let terms = 2 + (mix(case ^ 0xF00D) % 8) as usize;
                (0..terms)
                    .map(|position| word(case * 7_919 + position as u64 + 3))
                    .collect::<Vec<_>>()
                    .join(" ")
            })
            .collect::<Vec<_>>();
        let same = |left: &TextV4SearchResult, right: &TextV4SearchResult| {
            left.hits
                .iter()
                .map(|hit| (hit.node_id, hit.score.to_bits()))
                .eq(right
                    .hits
                    .iter()
                    .map(|hit| (hit.node_id, hit.score.to_bits())))
        };

        // Off: the reference answers, every search decodes.
        set_text_block_cache_for_tests(Some(0));
        clear_text_block_cache();
        let mut reference = Vec::new();
        for text in &queries {
            let query = parse_query(text);
            let global = base_global_stats(&reader, &query).await;
            let result = reader
                .search_query_base_block_max_exact(&query, &global, 10, &[])
                .await
                .unwrap();
            let again = reader
                .search_query_base_block_max_exact(&query, &global, 10, &[])
                .await
                .unwrap();
            assert!(same(&result, &again));
            assert_eq!(result.postings_decoded, again.postings_decoded, "{text}");
            reference.push((query, global, result));
        }
        assert_eq!(text_block_cache_bytes(), 0);

        // On, with room for everything: the first pass fills the cache, the
        // second reads and decodes nothing of postings or dictionary.
        set_text_block_cache_for_tests(Some(64 << 20));
        for pass in 0..2 {
            source.ranges.lock().unwrap().clear();
            for (query, global, expected) in &reference {
                let result = reader
                    .search_query_base_block_max_exact(query, global, 10, &[])
                    .await
                    .unwrap();
                assert!(same(expected, &result), "pass {pass}");
                let exhaustive = reader
                    .search_query_exact(query, global, 10, &[])
                    .await
                    .unwrap();
                assert_search_parity(&exhaustive, &result);
                if pass == 1 {
                    assert_eq!(result.postings_decoded, 0);
                    assert_eq!(exhaustive.postings_decoded, 0);
                }
            }
            let reads = block_reads(&source.ranges.lock().unwrap());
            if pass == 1 {
                assert_eq!(reads, 0, "a warm repeat read posting or dictionary bytes");
            } else {
                assert!(reads > 0);
            }
        }
        assert!(text_block_cache_bytes() > 0);
        let (hits, _) = text_block_cache_counts();
        assert!(hits > 0);

        // A budget far below the working set: answers unchanged, bytes held
        // never above it.
        clear_text_block_cache();
        assert_eq!(text_block_cache_bytes(), 0);
        let budget = 64 * 1024;
        set_text_block_cache_for_tests(Some(budget));
        for _ in 0..2 {
            for (query, global, expected) in &reference {
                let result = reader
                    .search_query_base_block_max_exact(query, global, 10, &[])
                    .await
                    .unwrap();
                assert!(same(expected, &result));
                assert!(text_block_cache_bytes() <= budget);
            }
        }
        clear_text_block_cache();
        set_text_block_cache_for_tests(None);
    }

    #[tokio::test]
    async fn block_max_fallback_is_exact_and_corrupt_bound_metadata_fails_closed() {
        let documents = vec![
            TextV4Mutation {
                node_id: node(1),
                lsn: 1,
                before: None,
                after: Some(payload("rare rare common", true, "laboral")),
            },
            TextV4Mutation {
                node_id: node(2),
                lsn: 2,
                before: None,
                after: Some(payload("common", false, "civil")),
            },
        ];
        let artifact = build_base_v4(
            &base_state(),
            base_context(0xFA11),
            documents,
            TextV4BuildOptions {
                postings_per_block: 1,
                terms_per_dictionary_block: 2,
                compression_level: 1,
            },
        )
        .unwrap()
        .unwrap();
        let reader = TextV4Reader::open(
            Arc::new(MemorySource {
                body: artifact.body.clone(),
                ranges: Mutex::new(Vec::new()),
            }),
            artifact.body.len() as u64,
            &base_state(),
            &artifact.output.segment,
        )
        .await
        .unwrap();
        let query = parse_query("rare common");
        let global = base_global_stats(&reader, &query).await;
        let mut mismatched = global.clone();
        mismatched.document_count += 1;
        let exhaustive = reader
            .search_query_exact(&query, &mismatched, 2, &[])
            .await
            .unwrap();
        let fallback = reader
            .search_query_base_block_max_exact(&query, &mismatched, 2, &[])
            .await
            .unwrap();
        assert_search_parity(&exhaustive, &fallback);
        assert!(!fallback.block_max_pruning);
        assert_eq!(fallback.block_max_fallback, Some("non_authoritative_base"));

        let reference = reader.footer.dictionary[0].wire.clone();
        let mut corrupt = artifact.body.to_vec();
        corrupt[reference.offset as usize] ^= 0x40;
        // The same object identity: blocks the healthy reader decoded would
        // answer for it (they were validated from this object's bytes).
        // This checks the decode of corrupt bytes, so nothing is cached.
        clear_text_block_cache();
        let corrupt_reader = TextV4Reader::open(
            Arc::new(MemorySource {
                body: Bytes::from(corrupt),
                ranges: Mutex::new(Vec::new()),
            }),
            artifact.body.len() as u64,
            &base_state(),
            &artifact.output.segment,
        )
        .await
        .unwrap();
        assert!(
            corrupt_reader.read_term_delta_block(0).await.is_err(),
            "dictionary pagination must fail closed on authenticated block corruption"
        );
        assert!(
            corrupt_reader
                .search_query_base_block_max_exact(&query, &global, 2, &[])
                .await
                .is_err(),
            "authenticated dictionary/bound corruption must fail closed"
        );

        let invalid = PostingBlockRef {
            first_doc: 0,
            last_doc: 0,
            posting_count: 1,
            max_tf: 1,
            min_doc_len: 1,
            wire: BlockRef {
                offset: 0,
                len: 1,
                raw_len: 1,
                compressed_crc32: 1,
                raw_xxh3: 1,
            },
        };
        assert!(conservative_block_upper_bound(f64::NAN, &invalid, 1.0).is_none());
        assert!(next_up_nonnegative(f64::MAX).is_none());
    }

    #[test]
    fn canonical_analysis_elides_noops_and_adversarial_inputs_fail_closed() {
        let no_op = TextV4Mutation {
            node_id: node(1),
            lsn: 1,
            before: Some(payload("NORMA   LABORAL", true, "laboral")),
            after: Some(payload("norma laboral", true, "laboral")),
        };
        assert!(build_delta_v4(
            &state(),
            context(),
            vec![no_op],
            TextV4BuildOptions::default(),
        )
        .unwrap()
        .is_none());

        let mut duplicate = mutations();
        duplicate.push(duplicate[0].clone());
        assert!(build_delta_v4(
            &state(),
            context(),
            duplicate,
            TextV4BuildOptions::default(),
        )
        .is_err());
        assert!(build_delta_v4(
            &state(),
            context(),
            mutations(),
            TextV4BuildOptions {
                postings_per_block: 0,
                ..TextV4BuildOptions::default()
            },
        )
        .is_err());
    }

    #[tokio::test]
    async fn corruption_and_manifest_drift_are_rejected() {
        let artifact = build_delta_v4(
            &state(),
            context(),
            mutations(),
            TextV4BuildOptions::default(),
        )
        .unwrap()
        .unwrap();
        let mut drift = artifact.output.segment.clone();
        drift.payload = SearchSegmentPayload::ShadowOnly;
        assert!(TextV4Reader::open(
            Arc::new(MemorySource {
                body: artifact.body.clone(),
                ranges: Mutex::new(Vec::new()),
            }),
            artifact.body.len() as u64,
            &state(),
            &drift,
        )
        .await
        .is_err());

        let posting_offset = {
            let reader = TextV4Reader::open(
                Arc::new(MemorySource {
                    body: artifact.body.clone(),
                    ranges: Mutex::new(Vec::new()),
                }),
                artifact.body.len() as u64,
                &state(),
                &artifact.output.segment,
            )
            .await
            .unwrap();
            reader.footer.postings_region.offset as usize
        };
        let mut corrupt = artifact.body.to_vec();
        corrupt[posting_offset] ^= 0x40;
        let reader = TextV4Reader::open(
            Arc::new(MemorySource {
                body: Bytes::from(corrupt),
                ranges: Mutex::new(Vec::new()),
            }),
            artifact.body.len() as u64,
            &state(),
            &artifact.output.segment,
        )
        .await
        .unwrap();
        assert!(reader.verify_all().await.is_err());
    }

    #[tokio::test]
    async fn hundred_thousand_candidate_phrase_search_keeps_one_block_per_term() {
        let document_count = 100_000u64;
        let stream_context = TextV4BuildContext {
            analyzer: TextAnalyzer::default(),
            sst_id: Uuid::from_u128(13),
            event_ranges: vec![SearchEventRange::new(1, document_count + 1)],
            complete_filter_properties: Vec::new(),
        };
        let mutations = (1..=document_count)
            .map(|value| TextV4Mutation {
                node_id: node(value),
                lsn: value,
                before: None,
                after: Some(TextV4Payload {
                    text: if value % 2 == 0 {
                        "comun legal".into()
                    } else {
                        "legal comun".into()
                    },
                    filters: BTreeMap::new(),
                }),
            })
            .collect();
        let artifact = build_delta_v4(
            &state(),
            stream_context,
            mutations,
            TextV4BuildOptions {
                postings_per_block: 64,
                terms_per_dictionary_block: 8,
                compression_level: 1,
            },
        )
        .unwrap()
        .unwrap();
        let reader = TextV4Reader::open(
            Arc::new(MemorySource {
                body: artifact.body.clone(),
                ranges: Mutex::new(Vec::new()),
            }),
            artifact.body.len() as u64,
            &state(),
            &artifact.output.segment,
        )
        .await
        .unwrap();
        let result = reader
            .search_query_exact(
                &parse_query("\"comun legal\""),
                &TextV4GlobalStats {
                    document_count,
                    total_document_len: document_count * 2,
                    document_frequency: BTreeMap::from([
                        ("comun".into(), document_count),
                        ("legal".into(), document_count),
                    ]),
                },
                10,
                &[],
            )
            .await
            .unwrap();
        assert_eq!(result.postings_decoded, document_count as usize * 2);
        assert_eq!(result.hits.len(), 10);
        let idf = crate::text::bm25_idf(document_count as usize, document_count as usize);
        let expected_score = bm25_term_score(idf, 1, 2, 2.0) + bm25_term_score(idf, 1, 2, 2.0);
        assert!(
            result
                .hits
                .iter()
                .all(|hit| hit.score.to_bits() == expected_score.to_bits()),
            "streaming phrase scorer must remain bit-exact"
        );
        assert_eq!(
            result
                .hits
                .iter()
                .map(|hit| hit.node_id)
                .collect::<Vec<_>>(),
            (1..=10)
                .map(|ordinal| node(ordinal * 2))
                .collect::<Vec<_>>(),
            "equal-score top-k must retain the lowest document ordinals"
        );
        assert!(
            result.peak_live_bytes < 1024 * 1024,
            "common-phrase query retained {} bytes",
            result.peak_live_bytes
        );
    }

    #[test]
    fn adaptive_query_mask_unions_ten_thousand_values_without_corpus_bitmap() {
        const VALUES: u64 = 10_000;
        const DOCS_PER_VALUE: u64 = 10;
        const CANDIDATES: usize = (VALUES * DOCS_PER_VALUE) as usize;
        // A sparse 100k-candidate result is ~0.8 MiB; a corpus bitmap would be
        // ~12 MiB. The accumulator must stay proportional to candidates and
        // sort only once after ingesting all 10k value postings.
        const ROW_COUNT: u64 = 100_000_000;

        let mut builder = QueryMaskUnionBuilder::new(ROW_COUNT);
        let mut peak = 0usize;
        for value in 0..VALUES {
            let ordinals = (0..DOCS_PER_VALUE)
                .map(|slot| slot * VALUES + value)
                .collect::<Vec<_>>();
            peak = peak.max(builder.absorb(QueryMask::Sparse(ordinals)).unwrap());
        }
        let (mask, finish_peak) = builder.finish().unwrap();
        peak = peak.max(finish_peak);
        let QueryMask::Sparse(ordinals) = mask else {
            panic!("100k sparse candidates must not expand to a corpus bitmap");
        };
        assert_eq!(ordinals.len(), CANDIDATES);
        assert!(ordinals.windows(2).all(|pair| pair[0] < pair[1]));
        assert_eq!(ordinals.first(), Some(&0));
        assert_eq!(ordinals.last(), Some(&((VALUES * DOCS_PER_VALUE) - 1)));
        assert!(
            peak < 4 * 1024 * 1024,
            "10k-value sparse union used {peak} modeled bytes"
        );

        // The same candidate set over a genuinely small corpus should choose
        // the smaller dense form, proving the representation is adaptive
        // rather than hard-wired to sparse.
        let mut dense_builder = QueryMaskUnionBuilder::new(CANDIDATES as u64);
        for start in (0..CANDIDATES as u64).step_by(10) {
            dense_builder
                .absorb(QueryMask::Sparse(
                    (start..(start + 10).min(CANDIDATES as u64)).collect(),
                ))
                .unwrap();
        }
        let (dense, _) = dense_builder.finish().unwrap();
        assert!(
            matches!(dense, QueryMask::Dense(_)),
            "dense mask must win only when it is the smaller exact form"
        );
    }

    /// Open-time warm-up (partial metadata, chunked bounded head walk) and
    /// batched prefix expansion, each against its 3.5.4 form.
    mod warm_up {
        use super::*;

        /// Records every call a reader makes, one entry per call.
        /// One recorded source call: its kind and the ranges it asked for.
        type Call = (&'static str, Vec<Range<u64>>);

        #[derive(Debug)]
        struct RecordingSource {
            body: Bytes,
            calls: Mutex<Vec<Call>>,
        }

        impl RecordingSource {
            fn new(body: Bytes) -> Arc<Self> {
                Arc::new(Self {
                    body,
                    calls: Mutex::new(Vec::new()),
                })
            }

            fn slice(&self, range: &Range<u64>) -> Result<Bytes> {
                self.body
                    .get(range.start as usize..range.end as usize)
                    .map(Bytes::copy_from_slice)
                    .ok_or_else(|| Error::invariant("test range leaves text v4 body"))
            }

            fn record(&self, kind: &'static str, ranges: &[Range<u64>]) -> Result<Vec<Bytes>> {
                self.calls.lock().unwrap().push((kind, ranges.to_vec()));
                ranges.iter().map(|range| self.slice(range)).collect()
            }

            fn take(&self) -> Vec<(&'static str, Vec<Range<u64>>)> {
                std::mem::take(&mut *self.calls.lock().unwrap())
            }
        }

        #[async_trait]
        impl SearchVersionRangeSource for RecordingSource {
            async fn read_range(&self, range: Range<u64>) -> Result<Bytes> {
                Ok(self.record("range", &[range])?.remove(0))
            }

            async fn read_ranges(&self, ranges: &[Range<u64>]) -> Result<Vec<Bytes>> {
                self.record("ranges", ranges)
            }

            async fn read_blocks_coalesced(&self, ranges: &[Range<u64>]) -> Result<Vec<Bytes>> {
                self.record("coalesced", ranges)
            }

            async fn read_blocks_warm(&self, ranges: &[Range<u64>]) -> Result<Vec<Bytes>> {
                self.record("warm", ranges)
            }
        }

        fn mix(mut x: u64) -> u64 {
            x ^= x >> 33;
            x = x.wrapping_mul(0xff51_afd7_ed55_8ccd);
            x ^= x >> 33;
            x = x.wrapping_mul(0xc4ce_b9fe_1a85_ec53);
            x ^ (x >> 33)
        }

        /// A base whose vocabulary of `t<n>` terms (Zipf-like frequencies)
        /// spans many small dictionary blocks.
        async fn wide_vocabulary(
            documents: u64,
            terms_per_block: usize,
        ) -> (Arc<RecordingSource>, TextV4Reader, TextV4Artifact) {
            let mutations = (1..=documents)
                .map(|doc| {
                    let words = (0..12)
                        .map(|position| {
                            let draw = mix(doc * 131 + position) % 10_000;
                            // Small numbers are frequent, large ones rare.
                            format!("t{}", (draw * draw) / 40_000)
                        })
                        .collect::<Vec<_>>()
                        .join(" ");
                    TextV4Mutation {
                        node_id: node(doc),
                        lsn: doc,
                        before: None,
                        after: Some(payload(&words, doc % 2 == 0, "a")),
                    }
                })
                .collect::<Vec<_>>();
            let artifact = build_base_v4(
                &base_state(),
                base_context(0x5EED),
                mutations,
                TextV4BuildOptions {
                    postings_per_block: 4,
                    terms_per_dictionary_block: terms_per_block,
                    compression_level: 1,
                },
            )
            .unwrap()
            .unwrap();
            let source = RecordingSource::new(artifact.body.clone());
            let reader = TextV4Reader::open(
                source.clone(),
                artifact.body.len() as u64,
                &base_state(),
                &artifact.output.segment,
            )
            .await
            .unwrap();
            source.take();
            (source, reader, artifact)
        }

        fn dictionary_ranges(reader: &TextV4Reader) -> Vec<Range<u64>> {
            reader
                .footer
                .dictionary
                .iter()
                .map(|block| block.wire.range().unwrap())
                .collect()
        }

        fn posting_ranges(
            calls: &[(&'static str, Vec<Range<u64>>)],
            reader: &TextV4Reader,
        ) -> std::collections::BTreeSet<(u64, u64)> {
            let region = reader.footer.postings_region.offset
                ..reader.footer.postings_region.offset + reader.footer.postings_region.len;
            calls
                .iter()
                .flat_map(|(_, ranges)| ranges.iter().cloned())
                .filter(|range| range.start >= region.start && range.end <= region.end)
                .map(|range| (range.start, range.end))
                .collect()
        }

        fn dictionary_calls(
            calls: &[(&'static str, Vec<Range<u64>>)],
            reader: &TextV4Reader,
        ) -> usize {
            let dictionary = dictionary_ranges(reader)
                .into_iter()
                .map(|range| (range.start, range.end))
                .collect::<std::collections::BTreeSet<_>>();
            calls
                .iter()
                .filter(|(_, ranges)| {
                    ranges
                        .iter()
                        .any(|range| dictionary.contains(&(range.start, range.end)))
                })
                .count()
        }

        #[test]
        fn head_selector_matches_the_legacy_selection() {
            for case in 0..200u64 {
                let count = (mix(case) % 300) as usize;
                let candidates = (0..count)
                    .map(|index| {
                        let seed = mix(case * 10_007 + index as u64);
                        (
                            1 + seed % 7,
                            1 + (seed >> 8) % 50,
                            (index / 5) as u32,
                            (index % 5) as u32,
                        )
                    })
                    .collect::<Vec<_>>();
                let total = candidates.iter().map(|c| c.1).sum::<u64>();
                for budget in [
                    0,
                    1,
                    17,
                    total / 3,
                    total / 2,
                    total.saturating_sub(1),
                    total,
                    total * 2,
                ] {
                    let legacy = legacy_head_selection(candidates.clone(), budget);
                    // The walk sees candidates in dictionary order.
                    let mut selector = HeadSelector::new(budget, usize::MAX);
                    for &(doc_freq, bytes, dictionary, entry) in &candidates {
                        selector.offer(HeadCandidate {
                            doc_freq,
                            bytes,
                            dictionary,
                            entry,
                        });
                    }
                    assert_eq!(
                        selector.into_selected(),
                        legacy,
                        "case {case} budget {budget}"
                    );
                    // A candidate cap keeps a prefix of the same rank order.
                    let mut ranked = candidates.clone();
                    ranked.sort_unstable_by(|a, b| b.0.cmp(&a.0).then((a.2, a.3).cmp(&(b.2, b.3))));
                    let cap = 1 + (mix(case ^ budget) % 20) as usize;
                    let mut capped = HeadSelector::new(budget, cap);
                    for &(doc_freq, bytes, dictionary, entry) in &candidates {
                        capped.offer(HeadCandidate {
                            doc_freq,
                            bytes,
                            dictionary,
                            entry,
                        });
                        assert!(capped.kept.len() <= cap);
                    }
                    let capped = capped.into_selected();
                    let mut prefix = ranked
                        .iter()
                        .take(capped.len())
                        .map(|c| (c.2, c.3))
                        .collect::<Vec<_>>();
                    prefix.sort_unstable();
                    assert_eq!(capped, prefix, "case {case} budget {budget} cap {cap}");
                    assert!(capped.len() <= legacy.len());
                }
            }
        }

        #[tokio::test]
        async fn chunked_head_walk_warms_the_same_heads_in_few_dictionary_reads() {
            let (source, reader, _) = wide_vocabulary(1_500, 2).await;
            let blocks = reader.footer.dictionary.len();
            assert!(blocks > 200, "{blocks} dictionary blocks");
            for budget in [0u64, 1, 4_096, 64 << 10, u64::MAX / 4] {
                let legacy = reader.prefetch_posting_heads_legacy(budget).await.unwrap();
                let legacy_calls = source.take();
                let chunked = reader.prefetch_posting_heads(budget).await.unwrap();
                let chunked_calls = source.take();
                assert_eq!(legacy, chunked, "budget {budget}");
                assert_eq!(
                    posting_ranges(&legacy_calls, &reader),
                    posting_ranges(&chunked_calls, &reader),
                    "budget {budget}: same heads"
                );
                if budget == 0 {
                    assert!(chunked_calls.is_empty());
                    continue;
                }
                // The whole dictionary is well under one 8 MiB chunk: one
                // read for the walk and one for the selected blocks.
                let legacy_reads = dictionary_calls(&legacy_calls, &reader);
                let chunked_reads = dictionary_calls(&chunked_calls, &reader);
                assert!(legacy_reads >= blocks, "{legacy_reads} legacy reads");
                assert!(chunked_reads <= 2, "{chunked_reads} chunked reads");
            }
        }

        #[tokio::test]
        async fn chunked_head_walk_reads_about_one_chunk_per_read() {
            let (source, reader, _) = wide_vocabulary(600, 2).await;
            let ranges = dictionary_ranges(&reader);
            let bytes = ranges.iter().map(|r| r.end - r.start).sum::<u64>();
            let full = reader.prefetch_posting_heads(u64::MAX / 4).await.unwrap();
            source.take();
            for parts in [1u64, 4, 16] {
                let chunk = bytes.div_ceil(parts);
                let (warmed, reads) = reader
                    .posting_heads_walk(u64::MAX / 4, chunk)
                    .await
                    .unwrap();
                let calls = source.take();
                assert_eq!(warmed, full, "chunking changes nothing warmed");
                // The walk, then the selected blocks: each about one read
                // per chunk (a block straddling a boundary starts the next).
                assert!(
                    reads <= 2 * (2 * parts + 1),
                    "{reads} reads for {parts} parts"
                );
                assert_eq!(reads as usize, dictionary_calls(&calls, &reader));
                let dictionary = ranges
                    .iter()
                    .map(|r| (r.start, r.end))
                    .collect::<std::collections::BTreeSet<_>>();
                for (_, call) in calls
                    .iter()
                    .filter(|(_, call)| call.iter().any(|r| dictionary.contains(&(r.start, r.end))))
                {
                    let low = call.iter().map(|r| r.start).min().unwrap_or(0);
                    let high = call.iter().map(|r| r.end).max().unwrap_or(0);
                    assert!(call.len() == 1 || high - low <= chunk, "one span per read");
                }
            }
        }

        #[tokio::test]
        async fn partial_metadata_warms_the_dictionary_first() {
            let (source, reader, _) = wide_vocabulary(1_200, 4).await;
            let full = reader
                .prefetch_read_metadata_partial(u64::MAX)
                .await
                .unwrap();
            source.take();
            assert!(
                full.dictionary_bytes > 0 && full.version_bytes > 0 && full.doc_table_bytes > 0
            );
            assert!(full.dictionary_resident && !full.skipped);
            assert_eq!(
                full.total(),
                reader
                    .prefetch_read_metadata_all_or_nothing(u64::MAX)
                    .await
                    .unwrap()
            );
            source.take();
            // A budget below the whole metadata: the 3.5.4 warm-up reads
            // nothing; the partial one still warms the dictionary.
            let below = full.total() - 1;
            assert_eq!(
                reader
                    .prefetch_read_metadata_all_or_nothing(below)
                    .await
                    .unwrap(),
                0
            );
            assert!(source.take().is_empty());
            let dictionary_only = reader
                .prefetch_read_metadata_partial(full.dictionary_bytes)
                .await
                .unwrap();
            assert_eq!(dictionary_only.dictionary_bytes, full.dictionary_bytes);
            assert!(dictionary_only.dictionary_resident && dictionary_only.skipped);
            assert_eq!(
                dictionary_only.version_bytes + dictionary_only.doc_table_bytes,
                0
            );
            let calls = source.take();
            assert_eq!(calls.len(), 1, "one coalesced dictionary read");
            // Dictionary and versions, not the document table.
            let two = reader
                .prefetch_read_metadata_partial(full.dictionary_bytes + full.version_bytes)
                .await
                .unwrap();
            assert_eq!(
                (two.dictionary_bytes, two.version_bytes, two.doc_table_bytes),
                (full.dictionary_bytes, full.version_bytes, 0)
            );
            source.take();
            // Too small for the dictionary: what fits after it still warms,
            // and the dictionary is reported as not resident.
            let small = reader
                .prefetch_read_metadata_partial(full.dictionary_bytes - 1)
                .await
                .unwrap();
            assert!(!small.dictionary_resident && small.skipped);
            assert_eq!(small.dictionary_bytes, 0);
            assert!(small.total() < full.dictionary_bytes);
            assert!(small.total() >= full.version_bytes.min(full.dictionary_bytes - 1));
            source.take();
            // Nothing at all.
            let none = reader.prefetch_read_metadata_partial(0).await.unwrap();
            assert_eq!(none.total(), 0);
            assert!(source.take().is_empty());
        }

        #[tokio::test]
        async fn batched_prefix_expansion_matches_the_serial_walk() {
            let (source, _, artifact) = wide_vocabulary(1_500, 3).await;
            let open = || async {
                TextV4Reader::open(
                    source.clone(),
                    artifact.body.len() as u64,
                    &base_state(),
                    &artifact.output.segment,
                )
                .await
                .unwrap()
            };
            let mut prefixes = vec![
                "t".to_string(),
                "a".to_string(),
                "z".to_string(),
                "t9999999".to_string(),
                "".to_string(),
                "s".to_string(),
                "tz".to_string(),
            ];
            for n in 0..120u64 {
                prefixes.push(format!("t{n}"));
            }
            let (mut serial_reads, mut batched_reads) = (0usize, 0usize);
            for prefix in &prefixes {
                let serial_reader = open().await;
                source.take();
                let serial = serial_reader.expand_prefix_serial(prefix).await.unwrap();
                serial_reads += source.take().len();
                let batched_reader = open().await;
                source.take();
                let batched = batched_reader.expand_prefix_batched(prefix).await.unwrap();
                batched_reads += source.take().len();
                assert_eq!(serial, batched, "prefix {prefix:?}");
                assert!(serial.len() <= PREFIX_EXPANSION_LIMIT);
                assert!(serial.iter().all(|term| term.starts_with(prefix.as_str())));
            }
            assert!(
                batched_reads * 2 <= serial_reads,
                "batched {batched_reads} reads vs serial {serial_reads}"
            );
        }
    }

    /// 3.8 many-term searches: MaxScore past 64 terms, the window scorer's
    /// store rounds, the cost bound and the deadline.
    mod many_terms {
        use super::*;

        /// Counts the posting rounds a reader makes: coalesced reads that
        /// ask for at least one posting block of `postings`.
        #[derive(Debug)]
        struct RoundSource {
            body: Bytes,
            postings: Mutex<BTreeSet<u64>>,
            rounds: Mutex<usize>,
            posting_bytes: Mutex<u64>,
            delay: Option<std::time::Duration>,
        }

        impl RoundSource {
            fn new(body: Bytes, delay: Option<std::time::Duration>) -> Arc<Self> {
                Arc::new(Self {
                    body,
                    postings: Mutex::new(BTreeSet::new()),
                    rounds: Mutex::new(0),
                    posting_bytes: Mutex::new(0),
                    delay,
                })
            }

            fn slice(&self, range: &Range<u64>) -> Result<Bytes> {
                self.body
                    .get(range.start as usize..range.end as usize)
                    .map(Bytes::copy_from_slice)
                    .ok_or_else(|| Error::invariant("test range leaves text v4 body"))
            }

            /// `(posting rounds, posting bytes)` since the last call.
            fn take(&self) -> (usize, u64) {
                (
                    std::mem::take(&mut *self.rounds.lock().unwrap()),
                    std::mem::take(&mut *self.posting_bytes.lock().unwrap()),
                )
            }
        }

        #[async_trait]
        impl SearchVersionRangeSource for RoundSource {
            async fn read_range(&self, range: Range<u64>) -> Result<Bytes> {
                self.slice(&range)
            }

            async fn read_ranges(&self, ranges: &[Range<u64>]) -> Result<Vec<Bytes>> {
                ranges.iter().map(|range| self.slice(range)).collect()
            }

            async fn read_blocks_coalesced(&self, ranges: &[Range<u64>]) -> Result<Vec<Bytes>> {
                let posting = {
                    let postings = self.postings.lock().unwrap();
                    ranges
                        .iter()
                        .filter(|range| postings.contains(&range.start))
                        .map(|range| range.end - range.start)
                        .collect::<Vec<_>>()
                };
                if !posting.is_empty() {
                    *self.rounds.lock().unwrap() += 1;
                    *self.posting_bytes.lock().unwrap() += posting.iter().sum::<u64>();
                    if let Some(delay) = self.delay {
                        tokio::time::sleep(delay).await;
                    }
                }
                ranges.iter().map(|range| self.slice(range)).collect()
            }

            async fn read_blocks_warm(&self, ranges: &[Range<u64>]) -> Result<Vec<Bytes>> {
                self.read_ranges(ranges).await
            }
        }

        fn mix(mut x: u64) -> u64 {
            x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
            x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            x ^ (x >> 31)
        }

        const COMMON: usize = 40;
        const VOCABULARY: usize = 900;

        /// About half of every document is drawn from 40 common words
        /// (`c<i>`, in almost every document), the rest Zipf-like over 900
        /// content words (`w<i>`): the shape of the app's legal text.
        fn corpus(documents: u64) -> Vec<TextV4Mutation> {
            let weights = (0..VOCABULARY)
                .map(|i| 1.0 / (i as f64 + 1.0).powf(1.05))
                .collect::<Vec<_>>();
            let total = weights.iter().sum::<f64>();
            let content = |seed: u64| {
                let mut target = (mix(seed) % 1_000_000) as f64 / 1_000_000.0 * total;
                for (index, weight) in weights.iter().enumerate() {
                    if target < *weight {
                        return index;
                    }
                    target -= weight;
                }
                VOCABULARY - 1
            };
            (1..=documents)
                .map(|doc| {
                    let len = 30 + mix(doc) % 50;
                    let text = (0..len)
                        .map(|position| {
                            let seed = doc * 1_000 + position;
                            if mix(seed ^ 0x55) % 100 < 45 {
                                format!("c{}", mix(seed ^ 0x77) % COMMON as u64)
                            } else {
                                format!("w{}", content(seed))
                            }
                        })
                        .collect::<Vec<_>>()
                        .join(" ");
                    TextV4Mutation {
                        node_id: node(doc),
                        lsn: doc,
                        before: None,
                        after: Some(payload(&text, doc % 3 != 0, "laboral")),
                    }
                })
                .collect()
        }

        async fn reader(
            documents: u64,
            delay: Option<std::time::Duration>,
        ) -> (Arc<RoundSource>, TextV4Reader) {
            let artifact = build_base_v4(
                &base_state(),
                base_context(0x38_5A),
                corpus(documents),
                TextV4BuildOptions {
                    postings_per_block: 32,
                    terms_per_dictionary_block: 16,
                    compression_level: 1,
                },
            )
            .unwrap()
            .unwrap();
            let source = RoundSource::new(artifact.body.clone(), delay);
            let reader = TextV4Reader::open(
                source.clone(),
                artifact.body.len() as u64,
                &base_state(),
                &artifact.output.segment,
            )
            .await
            .unwrap();
            (source, reader)
        }

        /// `terms` distinct words: every common word, then content words.
        fn query_text(terms: usize, seed: u64) -> String {
            let mut words = (0..COMMON.min(terms))
                .map(|i| format!("c{i}"))
                .collect::<Vec<_>>();
            let mut content = BTreeSet::new();
            let mut draw = seed;
            while words.len() + content.len() < terms {
                draw = mix(draw);
                content.insert((draw % VOCABULARY as u64) as usize);
            }
            words.extend(content.into_iter().map(|i| format!("w{i}")));
            words.join(" ")
        }

        /// Register every posting block of `query`'s terms with the source.
        async fn track_postings(source: &RoundSource, reader: &TextV4Reader, query: &TextQuery) {
            let terms = query
                .base_terms()
                .into_iter()
                .map(str::to_owned)
                .collect::<Vec<_>>();
            let entries = reader.lookup_terms(&terms).await.unwrap();
            let mut postings = source.postings.lock().unwrap();
            for entry in entries.values() {
                for block in &entry.blocks {
                    postings.insert(block.wire.offset);
                }
            }
        }

        /// Round counts depend on the process-wide decoded-block cache
        /// (a cached block is not read): such a test runs in its own
        /// process with the cache off. `false`: this is the parent, done.
        fn alone_without_block_cache(test: &str) -> bool {
            if !crate::test_process::run_in_own_process(module_path!(), test) {
                return false;
            }
            set_text_block_cache_for_tests(Some(0));
            true
        }

        fn with_knobs<T>(knobs: test_knobs::Knobs, run: impl FnOnce() -> T) -> T {
            let before = test_knobs::get();
            test_knobs::set(knobs);
            let out = run();
            test_knobs::set(before);
            out
        }

        async fn block_max(
            reader: &TextV4Reader,
            query: &TextQuery,
            global: &TextV4GlobalStats,
            k: usize,
            knobs: test_knobs::Knobs,
        ) -> Result<TextV4SearchResult> {
            let before = test_knobs::get();
            test_knobs::set(knobs);
            let out = reader
                .search_query_base_block_max_exact(query, global, k, &[])
                .await;
            test_knobs::set(before);
            out
        }

        async fn block_max_filtered(
            reader: &TextV4Reader,
            query: &TextQuery,
            global: &TextV4GlobalStats,
            k: usize,
            groups: &[(String, Vec<SearchFilterValue>)],
            knobs: test_knobs::Knobs,
        ) -> Result<TextV4SearchResult> {
            let before = test_knobs::get();
            test_knobs::set(knobs);
            let out = reader
                .search_query_base_block_max_exact(query, global, k, groups)
                .await;
            test_knobs::set(before);
            out
        }

        /// A query of `common` common words and content words drawn by
        /// rank (rare and frequent ones).
        fn mixed_query(terms: usize, common: usize, seed: u64) -> String {
            let mut words = BTreeSet::new();
            let mut draw = seed;
            while words.len() < common.min(terms) {
                draw = mix(draw);
                words.insert(format!("c{}", draw % COMMON as u64));
            }
            while words.len() < terms {
                draw = mix(draw);
                // Square the draw towards the frequent ranks now and then.
                let rank = if draw.is_multiple_of(3) {
                    (draw >> 8) % 40
                } else {
                    (draw >> 8) % VOCABULARY as u64
                };
                words.insert(format!("w{rank}"));
            }
            words.into_iter().collect::<Vec<_>>().join(" ")
        }

        /// Long documents over a few common words: long posting lists in
        /// many short blocks.
        fn heavy_corpus(documents: u64) -> Vec<TextV4Mutation> {
            (1..=documents)
                .map(|doc| {
                    let len = 1_500 + mix(doc) % 1_000;
                    let text = (0..len)
                        .map(|position| {
                            let seed = doc * 10_000 + position;
                            if mix(seed ^ 0x55) % 100 < 60 {
                                format!("c{}", mix(seed ^ 0x77) % 4)
                            } else {
                                format!("w{}", mix(seed ^ 0x99) % 200)
                            }
                        })
                        .collect::<Vec<_>>()
                        .join(" ");
                    TextV4Mutation {
                        node_id: node(doc),
                        lsn: doc,
                        before: None,
                        after: Some(payload(&text, doc % 3 != 0, "laboral")),
                    }
                })
                .collect()
        }

        /// Every scorer, k and read-ahead grant over `reader`, in a fixed
        /// order (each search leaves the decoded-block cache as the next one
        /// finds it): the hits of each search, or the error it failed with.
        async fn model_sequence(
            reader: &TextV4Reader,
            reread_queued: bool,
        ) -> Vec<(String, std::result::Result<Vec<(u64, u64)>, String>)> {
            let mut out = Vec::new();
            for text in ["c0", "c1 c2", "c0 c3 w5", "c2 w7 w9 c1", "\"c0 c1\""] {
                let query = parse_query(text);
                let global = base_global_stats(reader, &query).await;
                for bulk in [Some(true), Some(false)] {
                    for k in [1usize, 1_000, 10, 1, 1_000] {
                        for grant in [None, Some(0usize), Some(64 << 10)] {
                            let knobs = test_knobs::Knobs {
                                bulk_scorer: bulk,
                                readahead_grant: grant,
                                reread_queued,
                                ..Default::default()
                            };
                            let result = block_max(reader, &query, &global, k, knobs)
                                .await
                                .map(|result| {
                                    result
                                        .hits
                                        .iter()
                                        .map(|hit| (hit.lsn, hit.score.to_bits()))
                                        .collect()
                                })
                                .map_err(|error| error.to_string());
                            out.push((
                                format!("{text:?} bulk={bulk:?} k={k} grant={grant:?}"),
                                result,
                            ));
                        }
                    }
                }
            }
            out
        }

        /// 3.8: a block-max search never models more working memory than it
        /// reserved, also when the decoded-block cache drops a block its
        /// first posting round skipped (the cache held it then) before the
        /// cursor reaches it. The 3.8.0-rc load re-read a whole read-ahead
        /// window behind the blocks still queued at every such gap, so the
        /// cursor held a window per gap: this is how a 1-3 word search over
        /// a cache under churn modeled 19.6 MB against 2.4 MB reserved (in
        /// builds without debug assertions it only logged it). Here the
        /// cache holds about one short block per shard: the 3.8.0-rc load
        /// (`reread_queued`) passes its reservation, the load now does not,
        /// and both return the same hits and score bits.
        #[tokio::test]
        async fn cache_gaps_in_the_read_ahead_stay_within_the_reservation() {
            if !crate::test_process::run_in_own_process(
                module_path!(),
                "cache_gaps_in_the_read_ahead_stay_within_the_reservation",
            ) {
                return;
            }
            let artifact = build_base_v4(
                &base_state(),
                base_context(0x38_5C),
                heavy_corpus(1_200),
                TextV4BuildOptions {
                    postings_per_block: 32,
                    ..TextV4BuildOptions::default()
                },
            )
            .unwrap()
            .unwrap();
            let source = RoundSource::new(artifact.body.clone(), None);
            let reader = TextV4Reader::open(
                source.clone(),
                artifact.body.len() as u64,
                &base_state(),
                &artifact.output.segment,
            )
            .await
            .unwrap();
            type Run = (String, std::result::Result<Vec<(u64, u64)>, String>);
            let exceeded = |runs: &[Run]| {
                runs.iter()
                    .filter_map(|(case, result)| match result {
                        Err(error) if error.contains("above its") => {
                            Some(format!("{case}: {error}"))
                        }
                        Err(error) => panic!("{case}: {error}"),
                        Ok(_) => None,
                    })
                    .collect::<Vec<_>>()
            };
            // Without the cache: no gaps, the reference answers.
            set_text_block_cache_for_tests(Some(0));
            let reference = model_sequence(&reader, false).await;
            assert!(
                exceeded(&reference).is_empty(),
                "{:?}",
                exceeded(&reference)
            );

            set_text_block_cache_for_tests(Some(24 << 10));
            let fixed = model_sequence(&reader, false).await;
            let fixed_exceeded = exceeded(&fixed);
            clear_text_block_cache();
            let before = model_sequence(&reader, true).await;
            let before_exceeded = exceeded(&before);
            set_text_block_cache_for_tests(None);
            println!(
                "searches {}, over the reservation: 3.8.0-rc load {}, now {}",
                fixed.len(),
                before_exceeded.len(),
                fixed_exceeded.len()
            );
            for line in before_exceeded.iter().take(5) {
                println!("3.8.0-rc load: {line}");
            }
            assert!(fixed_exceeded.is_empty(), "{fixed_exceeded:#?}");
            assert!(
                !before_exceeded.is_empty(),
                "the 3.8.0-rc load no longer passes its reservation here: the test lost its case"
            );
            for ((case, reference), (_, fixed)) in reference.iter().zip(&fixed) {
                assert_eq!(
                    fixed.as_ref().unwrap(),
                    reference.as_ref().unwrap(),
                    "{case}"
                );
            }
        }

        /// 3.8 bulk MaxScore: the window scorer returns the hits and scores
        /// of 3.7's document-at-a-time MaxScore and of the exhaustive
        /// scorer bit for bit, for 2 to 121 terms, k from 1 to 100, with and
        /// without a native filter; it skips windows by their block bounds,
        /// walks no more essential postings than the 3.7 loop, and stays
        /// within its reservation (the search fails if it does not).
        #[tokio::test]
        async fn bulk_maxscore_matches_the_document_at_a_time_loop() {
            if !alone_without_block_cache("bulk_maxscore_matches_the_document_at_a_time_loop") {
                return;
            }
            let (_source, reader) = reader(4_000, None).await;
            let before = text_scoring_counts();
            let mut walked = (0u64, 0u64);
            let mut fetched = (0usize, 0usize);
            for case in 0..42u64 {
                let terms = [2usize, 3, 5, 8, 12, 30, 121][case as usize % 7];
                let common = [0usize, 1, 2][case as usize % 3];
                let text = mixed_query(terms, common, case * 7_919 + 3);
                let query = parse_query(&text);
                let global = base_global_stats(&reader, &query).await;
                let groups = if case % 4 == 1 {
                    vec![("vigente".into(), vec![SearchFilterValue::Bool(true)])]
                } else {
                    Vec::new()
                };
                for k in [1usize, 10, 40, 100] {
                    let exhaustive = reader
                        .search_query_exact(&query, &global, k, &groups)
                        .await
                        .unwrap();
                    let on = test_knobs::Knobs {
                        bulk_scorer: Some(true),
                        ..Default::default()
                    };
                    let off = test_knobs::Knobs {
                        bulk_scorer: Some(false),
                        ..Default::default()
                    };
                    let start = text_scoring_counts().postings_scored;
                    let bulk = block_max_filtered(&reader, &query, &global, k, &groups, on)
                        .await
                        .unwrap();
                    let middle = text_scoring_counts().postings_scored;
                    let document = block_max_filtered(&reader, &query, &global, k, &groups, off)
                        .await
                        .unwrap();
                    let end = text_scoring_counts().postings_scored;
                    assert_search_parity(&exhaustive, &bulk);
                    assert_search_parity(&document, &bulk);
                    assert_eq!(bulk.block_max_fallback, None, "{text} k={k}");
                    walked.0 += middle - start;
                    walked.1 += end - middle;
                    fetched.0 += bulk.posting_blocks_fetched;
                    fetched.1 += document.posting_blocks_fetched;
                }
            }
            let after = text_scoring_counts();
            println!(
                "bulk walked {} postings in {} windows ({} skipped), fetched {} blocks; \
                 3.7 loop walked {}, fetched {}",
                walked.0,
                after.bulk_windows - before.bulk_windows,
                after.bulk_windows_skipped - before.bulk_windows_skipped,
                fetched.0,
                walked.1,
                fetched.1
            );
            assert!(
                after.bulk_windows_skipped > before.bulk_windows_skipped,
                "block bounds must skip some windows"
            );
            assert!(walked.0 < walked.1, "{walked:?}");
            assert!(fetched.0 <= fetched.1, "{fetched:?}");
        }

        /// Per `k` and per query, the blocks the window scorer
        /// fetches (the decoded-block cache off, so each is a decode) against
        /// the 3.7 document-at-a-time loop. A window loads its essential
        /// blocks up front, so a term that leaves the essential set while the
        /// threshold rises inside the window may have one block more loaded
        /// than the 3.7 loop, which loads lazily; skipped windows load none.
        /// Per `k`, the window scorer fetches no more blocks than the loop
        /// in all, and per query at most an eighth more plus two per term.
        #[tokio::test]
        async fn bulk_fetches_at_most_a_bounded_few_more_blocks_than_the_loop_per_k() {
            if !alone_without_block_cache(
                "bulk_fetches_at_most_a_bounded_few_more_blocks_than_the_loop_per_k",
            ) {
                return;
            }
            let (_source, reader) = reader(4_000, None).await;
            for k in [1usize, 10, 40, 100] {
                let (mut sum_bulk, mut sum_loop, mut more, mut fewer) = (0usize, 0usize, 0, 0);
                let mut worst = (0usize, 0usize, 0usize);
                // Largest share of extra blocks over the loop's, in percent.
                let mut worst_ratio = (0usize, 0usize, 0usize);
                for case in 0..210u64 {
                    let terms = [2usize, 3, 5, 8, 12, 30, 121][case as usize % 7];
                    let common = [0usize, 1, 2][case as usize % 3];
                    let text = mixed_query(terms, common, case * 7_919 + 3);
                    let query = parse_query(&text);
                    let global = base_global_stats(&reader, &query).await;
                    let on = test_knobs::Knobs {
                        bulk_scorer: Some(true),
                        ..Default::default()
                    };
                    let off = test_knobs::Knobs {
                        bulk_scorer: Some(false),
                        ..Default::default()
                    };
                    let bulk = block_max_filtered(&reader, &query, &global, k, &[], on)
                        .await
                        .unwrap();
                    let document = block_max_filtered(&reader, &query, &global, k, &[], off)
                        .await
                        .unwrap();
                    assert_search_parity(&document, &bulk);
                    let (b, d) = (bulk.posting_blocks_fetched, document.posting_blocks_fetched);
                    sum_bulk += b;
                    sum_loop += d;
                    if b > d {
                        more += 1;
                        if b - d > worst.0 {
                            worst = (b - d, d, terms);
                        }
                        if worst_ratio.2 == 0 || (b - d) * 100 / d.max(1) > worst_ratio.0 {
                            worst_ratio = ((b - d) * 100 / d.max(1), d, b);
                        }
                        // Per query: at most an eighth more than the 3.7
                        // loop, plus two blocks per term (a term that
                        // leaves the essential set inside a window may
                        // have had its block loaded with the window).
                        assert!(
                            b <= d + d / 8 + 2 * terms,
                            "k={k} {terms} terms: bulk fetched {b} blocks, the loop {d}"
                        );
                    } else if b < d {
                        fewer += 1;
                    }
                }
                println!(
                    "k={k}: bulk fetched {sum_bulk} blocks, the 3.7 loop {sum_loop}; bulk more in \
                     {more} of 210 queries, fewer in {fewer}; worst +{} over {} ({} terms), \
                     largest share +{}% ({} over {})",
                    worst.0, worst.1, worst.2, worst_ratio.0, worst_ratio.2, worst_ratio.1
                );
                // In all, the window scorer never fetches more than the loop.
                assert!(sum_bulk <= sum_loop, "k={k}: {sum_bulk} > {sum_loop}");
            }
        }

        /// 3.8: a search granted less read-ahead than it asked for (the
        /// workspace had none to spare) runs smaller MaxScore fetch rounds
        /// and a smaller first posting round, and returns the same hits and
        /// scores bit for bit, within what it was granted (the search fails
        /// if its modeled peak passes that), for MaxScore, the bulk window
        /// scorer and the block-max window scorer.
        #[tokio::test]
        async fn trimmed_readahead_changes_rounds_never_results() {
            if !alone_without_block_cache("trimmed_readahead_changes_rounds_never_results") {
                return;
            }
            let (_source, reader) = reader(4_000, None).await;
            let mut fetched = (0usize, 0usize);
            for case in 0..21u64 {
                let terms = [2usize, 3, 5, 8, 12, 30, 121][case as usize % 7];
                let text = mixed_query(terms, case as usize % 3, case * 6_151 + 11);
                let query = parse_query(&text);
                let global = base_global_stats(&reader, &query).await;
                for scorer in [
                    test_knobs::Knobs {
                        bulk_scorer: Some(true),
                        ..Default::default()
                    },
                    test_knobs::Knobs {
                        bulk_scorer: Some(false),
                        ..Default::default()
                    },
                    // More terms than MaxScore takes: the window scorer.
                    test_knobs::Knobs {
                        maxscore_max_terms: Some(2),
                        ..Default::default()
                    },
                ] {
                    for k in [1usize, 10, 100] {
                        let full = block_max(&reader, &query, &global, k, scorer)
                            .await
                            .unwrap();
                        for grant in [0usize, 64 << 10, 1 << 20] {
                            let trimmed = block_max(
                                &reader,
                                &query,
                                &global,
                                k,
                                test_knobs::Knobs {
                                    readahead_grant: Some(grant),
                                    ..scorer
                                },
                            )
                            .await
                            .unwrap();
                            assert_search_parity(&full, &trimmed);
                            assert_eq!(trimmed.block_max_fallback, None, "{text} k={k}");
                            fetched.0 += full.posting_blocks_fetched;
                            fetched.1 += trimmed.posting_blocks_fetched;
                        }
                    }
                }
            }
            println!(
                "posting blocks fetched: full read-ahead {}, trimmed {}",
                fetched.0, fetched.1
            );
        }

        /// The window's bucketing: a dense window takes the counting sort,
        /// a sparse one the comparison sort, and both give each document's
        /// entries in increasing term order.
        #[test]
        fn bulk_windows_bucket_documents_with_terms_in_order() {
            let block = |docs: &[u64]| {
                let mut builder = PostingBlockBuilder::new(
                    docs.len(),
                    docs[0],
                    *docs.last().unwrap(),
                    3,
                    false,
                    0,
                );
                for (index, doc) in docs.iter().enumerate() {
                    builder.push(*doc, 50, 1 + (index as u32 % 3)).unwrap();
                }
                builder.finish()
            };
            for (base, last, lists) in [
                // Dense: 3 lists over 8 ordinals.
                (
                    100u64,
                    107u64,
                    vec![
                        vec![100u64, 101, 103, 107],
                        vec![101, 102, 107],
                        vec![100, 107],
                    ],
                ),
                // Sparse: 3 postings over 4,096 ordinals.
                (0, 4_095, vec![vec![4_095], vec![17], vec![17, 4_095]]),
            ] {
                let blocks = lists.iter().map(|docs| block(docs)).collect::<Vec<_>>();
                let mut window = BulkWindow {
                    base: 0,
                    span: 0,
                    entries: Vec::with_capacity(16),
                    sorted: Vec::with_capacity(16),
                    starts: Vec::new(),
                    capacity: 16,
                };
                window.clear(base, last);
                for (term, block) in blocks.iter().enumerate() {
                    window
                        .push_postings(term as u16, block, 0..block.len())
                        .unwrap();
                }
                window.sort();
                let mut expected = BTreeMap::<u64, Vec<(u16, u32)>>::new();
                for (term, block) in blocks.iter().enumerate() {
                    for index in 0..block.len() {
                        expected
                            .entry(block.doc(index))
                            .or_default()
                            .push((term as u16, block.tf(index)));
                    }
                }
                let mut position = 0;
                let mut seen = BTreeMap::new();
                while let Some((doc, run)) = window.next_document(&mut position) {
                    let terms = run
                        .iter()
                        .map(|entry| (entry.term, entry.tf))
                        .collect::<Vec<_>>();
                    assert!(seen.insert(doc, terms).is_none(), "{doc} twice");
                }
                assert_eq!(seen, expected);
                // A posting outside the window, or past the capacity, fails.
                window.clear(base, last);
                let outside = block(&[last + 1]);
                assert!(window.push_postings(0, &outside, 0..1).is_err());
            }
            let mut full = BulkWindow {
                base: 0,
                span: 0,
                entries: Vec::new(),
                sorted: Vec::new(),
                starts: Vec::new(),
                capacity: 1,
            };
            full.clear(0, 10);
            let two = block(&[1, 2]);
            assert!(full.push_postings(0, &two, 0..2).is_err());
        }

        /// MaxScore past 64 terms gives the exhaustive scorer's hits and
        /// scores bit for bit (65, 121 and 256 terms, 40 common words), on
        /// an authoritative base and on a segment of a larger generation,
        /// and reads fewer posting rounds than the window scorer.
        #[tokio::test]
        async fn maxscore_past_64_terms_matches_exhaustive() {
            if !alone_without_block_cache("maxscore_past_64_terms_matches_exhaustive") {
                return;
            }
            let (source, reader) = reader(4_000, None).await;
            let mut skipped = 0usize;
            let mut fetched = (0usize, 0usize);
            for (case, terms) in [65usize, 121, 256].into_iter().enumerate() {
                let text = query_text(terms, case as u64 + 1);
                let query = parse_query(&text);
                assert_eq!(query.base_terms().len(), terms);
                track_postings(&source, &reader, &query).await;
                let global = base_global_stats(&reader, &query).await;
                for k in [1usize, 10, 40] {
                    let exhaustive = reader
                        .search_query_exact(&query, &global, k, &[])
                        .await
                        .unwrap();
                    source.take();
                    let geometry = test_knobs::Knobs {
                        window_bytes: Some(2 << 10),
                        first_round_off: true,
                        ..Default::default()
                    };
                    let maxscore = block_max(&reader, &query, &global, k, geometry)
                        .await
                        .unwrap();
                    let (maxscore_rounds, _) = source.take();
                    assert_search_parity(&exhaustive, &maxscore);
                    assert_eq!(maxscore.block_max_fallback, None);
                    skipped += maxscore.posting_blocks_skipped;
                    fetched.0 += exhaustive.posting_blocks_fetched;
                    fetched.1 += maxscore.posting_blocks_fetched;
                    let default = block_max(&reader, &query, &global, k, Default::default())
                        .await
                        .unwrap();
                    assert_search_parity(&exhaustive, &default);
                    source.take();
                    // The 3.7 route for this query: the window scorer with
                    // one window per due cursor and round. Both scorers read
                    // through 2 KiB windows with no first round here, the
                    // geometry of lists far longer than their windows.
                    let legacy = test_knobs::Knobs {
                        maxscore_max_terms: Some(64),
                        query_prefetch_bytes: Some(0),
                        refill_off: true,
                        ..geometry
                    };
                    let window = block_max(&reader, &query, &global, k, legacy)
                        .await
                        .unwrap();
                    let (window_rounds, _) = source.take();
                    assert_search_parity(&exhaustive, &window);
                    assert!(
                        maxscore_rounds < window_rounds,
                        "{terms} terms k={k}: MaxScore {maxscore_rounds} rounds, window \
                         {window_rounds}"
                    );
                }
                // A segment of a larger generation (non-authoritative
                // statistics) takes the same scorer.
                let mut wider = global.clone();
                wider.document_count += 3_000;
                wider.total_document_len += 3_000 * 50;
                for df in wider.document_frequency.values_mut() {
                    *df += 11;
                }
                let exhaustive = reader
                    .search_query_exact(&query, &wider, 10, &[])
                    .await
                    .unwrap();
                let segment = reader
                    .search_query_segment_block_max_exact(&query, &wider, 10, &[])
                    .await
                    .unwrap();
                assert_search_parity(&exhaustive, &segment);
            }
            // On a 4,000-document corpus whose 40 common words each bound a
            // good share of a top score, few terms become non-essential and
            // MaxScore reads about as many blocks as the exhaustive scorer
            // (block savings at scale are measured on the benchmark corpus);
            // what it saves here is dependent store rounds (asserted above).
            println!(
                "MaxScore fetched {} blocks, exhaustive {} (skipped {skipped})",
                fetched.1, fetched.0
            );
        }

        /// The window scorer (a phrase query, more terms than MaxScore
        /// takes, or MaxScore off) tops up every cursor's read-ahead in the
        /// round a due cursor goes to the store: far fewer dependent rounds,
        /// the same answers. With the whole query under the prefetch
        /// budget, one round reads every list.
        #[tokio::test]
        async fn window_scorer_refills_all_cursors_in_one_round() {
            if !alone_without_block_cache("window_scorer_refills_all_cursors_in_one_round") {
                return;
            }
            let (source, reader) = reader(4_000, None).await;
            let text = query_text(121, 7);
            let query = parse_query(&text);
            track_postings(&source, &reader, &query).await;
            let global = base_global_stats(&reader, &query).await;
            let window = test_knobs::Knobs {
                maxscore_max_terms: Some(64),
                query_prefetch_bytes: Some(0),
                first_round_off: true,
                window_bytes: Some(2 << 10),
                ..Default::default()
            };
            let exhaustive = reader
                .search_query_exact(&query, &global, 40, &[])
                .await
                .unwrap();
            source.take();
            let legacy = block_max(
                &reader,
                &query,
                &global,
                40,
                test_knobs::Knobs {
                    refill_off: true,
                    ..window
                },
            )
            .await
            .unwrap();
            let (legacy_rounds, legacy_bytes) = source.take();
            let refilled = block_max(&reader, &query, &global, 40, window)
                .await
                .unwrap();
            let (rounds, bytes) = source.take();
            assert_search_parity(&exhaustive, &legacy);
            assert_search_parity(&exhaustive, &refilled);
            assert!(
                rounds * 4 <= legacy_rounds,
                "refilled {rounds} rounds ({bytes} B) vs one cursor per round \
                 {legacy_rounds} ({legacy_bytes} B)"
            );
            // Read-ahead past what is scored is bounded by one window per
            // cursor.
            assert!(
                bytes <= legacy_bytes + 121 * (2 << 10),
                "{bytes} vs {legacy_bytes}"
            );

            let whole = block_max(
                &reader,
                &query,
                &global,
                40,
                test_knobs::Knobs {
                    maxscore_max_terms: Some(64),
                    ..Default::default()
                },
            )
            .await
            .unwrap();
            assert_search_parity(&exhaustive, &whole);
            assert_eq!(source.take().0, 1, "the whole query fits one round");

            // A phrase keeps the window scorer whatever the term count.
            let phrase = parse_query(&format!("\"c0 c1\" {}", query_text(30, 3)));
            track_postings(&source, &reader, &phrase).await;
            let global = base_global_stats(&reader, &phrase).await;
            let exhaustive = reader
                .search_query_exact(&phrase, &global, 10, &[])
                .await
                .unwrap();
            let refilled = block_max(&reader, &phrase, &global, 10, window)
                .await
                .unwrap();
            assert_search_parity(&exhaustive, &refilled);
        }

        /// A phrase query's window scorer jumps to the next document that
        /// holds every phrase term: the same hits and score bits as the
        /// exhaustive merge and as the walk over every candidate, and a
        /// common term next to a rare one decodes a small part of the
        /// common term's postings.
        #[tokio::test]
        async fn phrase_skip_keeps_answers_and_decodes_less() {
            if !alone_without_block_cache("phrase_skip_keeps_answers_and_decodes_less") {
                return;
            }
            let (source, reader) = reader(4_000, None).await;
            // A rare content word (a handful of documents).
            let mut rare = None;
            for i in (0..VOCABULARY).rev() {
                let df = reader.term_delta_df(&format!("w{i}")).await.unwrap();
                if (2..=12).contains(&df) {
                    rare = Some(format!("w{i}"));
                    break;
                }
            }
            let rare = rare.expect("a rare content word");
            let texts = [
                "\"c1 c2\"".to_string(),
                "\"c1 c2 c3\"".to_string(),
                "\"w0 c1\"".to_string(),
                "\"w1 w0\"".to_string(),
                format!("\"c3 {rare}\""),
                format!("\"{rare} c3\""),
                format!("\"c0 c1\" w5 {rare}"),
                "\"c0 c1\" \"w0 c2\" w9".to_string(),
                format!("c4 \"{rare}\""),
            ];
            for text in &texts {
                let query = parse_query(text);
                track_postings(&source, &reader, &query).await;
                let global = base_global_stats(&reader, &query).await;
                for k in [1usize, 10, 40] {
                    let exhaustive = reader
                        .search_query_exact(&query, &global, k, &[])
                        .await
                        .unwrap();
                    let walked = block_max(
                        &reader,
                        &query,
                        &global,
                        k,
                        test_knobs::Knobs {
                            phrase_skip_off: true,
                            ..Default::default()
                        },
                    )
                    .await
                    .unwrap();
                    let skipped = block_max(&reader, &query, &global, k, Default::default())
                        .await
                        .unwrap();
                    assert_search_parity(&exhaustive, &walked);
                    assert_search_parity(&exhaustive, &skipped);
                    assert!(
                        skipped.postings_decoded <= walked.postings_decoded,
                        "{text} k={k}: {} > {}",
                        skipped.postings_decoded,
                        walked.postings_decoded
                    );
                }
            }
            let query = parse_query(&format!("\"c3 {rare}\""));
            let global = base_global_stats(&reader, &query).await;
            let walked = block_max(
                &reader,
                &query,
                &global,
                10,
                test_knobs::Knobs {
                    phrase_skip_off: true,
                    ..Default::default()
                },
            )
            .await
            .unwrap();
            let skipped = block_max(&reader, &query, &global, 10, Default::default())
                .await
                .unwrap();
            assert!(
                skipped.postings_decoded * 3 <= walked.postings_decoded,
                "the common term's blocks without the rare one are skipped: \
                 {} decoded vs {} walking every candidate",
                skipped.postings_decoded,
                walked.postings_decoded
            );
            assert!(skipped.posting_blocks_skipped > walked.posting_blocks_skipped);
        }

        /// A phrase term's blocks decoded with their positions are kept in
        /// the decoded-block cache (3.8): a repeated phrase search reads no
        /// posting block from the store and answers the same, bit for bit.
        #[tokio::test]
        async fn phrase_blocks_are_served_from_the_decoded_block_cache() {
            if !crate::test_process::run_in_own_process(
                module_path!(),
                "phrase_blocks_are_served_from_the_decoded_block_cache",
            ) {
                return;
            }
            set_text_block_cache_for_tests(Some(64 << 20));
            let (source, reader) = reader(4_000, None).await;
            for text in ["\"c1 c2\"", "\"w0 c1\" w7", "\"c3 c4 c5\""] {
                let query = parse_query(text);
                track_postings(&source, &reader, &query).await;
                let global = base_global_stats(&reader, &query).await;
                let exhaustive = reader
                    .search_query_exact(&query, &global, 10, &[])
                    .await
                    .unwrap();
                // The exhaustive merge decoded (and kept) the same blocks.
                clear_text_block_cache();
                source.take();
                let first = block_max(&reader, &query, &global, 10, Default::default())
                    .await
                    .unwrap();
                let (first_rounds, first_bytes) = source.take();
                let second = block_max(&reader, &query, &global, 10, Default::default())
                    .await
                    .unwrap();
                let (second_rounds, second_bytes) = source.take();
                assert_search_parity(&exhaustive, &first);
                assert_search_parity(&exhaustive, &second);
                assert!(
                    first_rounds > 0 && first_bytes > 0,
                    "{text}: the first search reads its blocks"
                );
                // Blocks read ahead and then skipped were never decoded, so
                // the repeat reads those again; every block it scores comes
                // from the cache.
                assert!(
                    second_bytes * 4 <= first_bytes,
                    "{text}: the repeat read {second_bytes} posting bytes in \
                     {second_rounds} rounds, the first {first_bytes} in {first_rounds}"
                );
            }
            clear_text_block_cache();
            set_text_block_cache_for_tests(None);
        }

        /// The read-ahead windows share 8 MiB in proportion to each list's
        /// bytes, within their floor and ceiling and never past the list.
        #[test]
        fn readahead_windows_follow_list_bytes() {
            fn entry(term: &str, blocks: usize, len: u32) -> (String, TermEntry) {
                let blocks = (0..blocks)
                    .map(|i| PostingBlockRef {
                        first_doc: i as u64 * 10,
                        last_doc: i as u64 * 10 + 9,
                        posting_count: 10,
                        max_tf: 1,
                        min_doc_len: 1,
                        wire: BlockRef {
                            offset: i as u64 * u64::from(len),
                            len,
                            raw_len: len * 2,
                            compressed_crc32: 0,
                            raw_xxh3: 0,
                        },
                    })
                    .collect();
                (
                    term.to_string(),
                    TermEntry {
                        term: term.to_string(),
                        delta_df: 0,
                        live_doc_freq: 0,
                        blocks,
                    },
                )
            }
            let entries = BTreeMap::from([
                entry("big", 4_000, 4_000), // 16 MB
                entry("mid", 1_000, 4_000), // 4 MB
                entry("small", 2, 1_000),   // 2 KB
                entry("tiny", 1, 100),      // 100 B
            ]);
            let windows = posting_readahead_windows(&entries);
            // BTreeMap order: big, mid, small, tiny.
            assert_eq!(windows[0], POSTING_READAHEAD_MAX_BYTES);
            assert!(windows[1] > 1 << 20 >> 1 && windows[1] <= POSTING_READAHEAD_MAX_BYTES);
            assert_eq!(windows[2], 2_000);
            assert_eq!(windows[3], 100);
            assert!(windows.iter().sum::<u64>() <= POSTING_READAHEAD_TOTAL_BYTES);
        }

        /// The reservation of a 256-term MaxScore search on a 256 MiB
        /// search workspace (a 2-CPU plan) stays under a quarter of it, and
        /// a 2-term search is not charged for 64 terms (3.7 charged every
        /// query as if it had 64).
        #[test]
        fn maxscore_reservation_stays_within_a_quarter_of_a_small_pool() {
            fn cursor(term: usize, blocks: usize) -> PostingCursor {
                PostingCursor {
                    term: format!("t{term:03}"),
                    idf: 1.0,
                    blocks: (0..blocks)
                        .map(|i| PostingBlockRef {
                            first_doc: i as u64 * 256,
                            last_doc: i as u64 * 256 + 255,
                            posting_count: 256,
                            max_tf: 4,
                            min_doc_len: 10,
                            wire: BlockRef {
                                offset: (term * blocks + i) as u64 * 1_200,
                                len: 1_200,
                                raw_len: 2_600,
                                compressed_crc32: 0,
                                raw_xxh3: 0,
                            },
                        })
                        .collect(),
                    block_upper_bounds: vec![1.0; blocks],
                    next_block: 0,
                    postings: empty_postings(),
                    keep_positions: false,
                    prefetched: VecDeque::new(),
                    prefetched_bytes: 0,
                    readahead_bytes: 0,
                    next_posting: 0,
                    skip_through: None,
                }
            }
            let pool = 256usize << 20;
            let entry_of = |cursor: &PostingCursor| TermEntry {
                term: cursor.term.clone(),
                delta_df: 0,
                live_doc_freq: 0,
                blocks: cursor.blocks.clone(),
            };
            // `terms` terms, the first 40 common (`common_blocks` blocks of
            // 256 postings each), the rest rare: (3.8 reservation, 3.7's).
            let reservation = |terms: usize, common_blocks: usize| {
                let mut cursors = (0..terms)
                    .map(|term| cursor(term, if term < 40 { common_blocks } else { 20 }))
                    .collect::<Vec<_>>();
                let entries = cursors
                    .iter()
                    .map(|cursor| (cursor.term.clone(), entry_of(cursor)))
                    .collect::<BTreeMap<_, _>>();
                let windows = posting_readahead_windows(&entries);
                for (cursor, window) in cursors.iter_mut().zip(&windows) {
                    cursor.readahead_bytes = *window;
                }
                let budget = MaxScoreBudget::new(terms, pool);
                let now = estimate_exact_search_workspace(&entries, &windows, &[], &[], 40)
                    .unwrap()
                    .saturating_add(maxscore_workspace_bytes(&cursors, budget))
                    .saturating_add(
                        plan_first_posting_round(&cursors, 0, first_round_bytes(pool, terms))
                            .unwrap()
                            .bytes,
                    );
                // 3.7: equal windows, a 1,024-entry queue per term, 64 terms'
                // worth of round overshoot and 32,768 candidates with room
                // for every term's frequency.
                let equal = equal_readahead_windows(&entries);
                for (cursor, window) in cursors.iter_mut().zip(&equal) {
                    cursor.readahead_bytes = *window;
                }
                let queue = |blocks: usize| {
                    blocks.clamp(4, MAX_READAHEAD_BLOCKS).next_power_of_two()
                        * std::mem::size_of::<(usize, Bytes)>()
                };
                let largest = cursors
                    .iter()
                    .flat_map(|cursor| cursor.blocks.iter())
                    .map(maxscore_fetched_bytes)
                    .max()
                    .unwrap();
                let legacy = estimate_exact_search_workspace(&entries, &equal, &[], &[], 40)
                    .unwrap()
                    + entries
                        .values()
                        .map(|entry| queue(MAX_READAHEAD_BLOCKS) - queue(entry.blocks.len()))
                        .sum::<usize>()
                    + maxscore_block_bytes(&cursors) * (terms + 1)
                    + (largest * MAXSCORE_FETCH_BLOCKS_MAX)
                        .min(MAXSCORE_FETCH_ROUND_BYTES + largest * 64)
                    + 32_768 * (48 + terms * 16)
                    + MAXSCORE_FETCH_BLOCKS_MAX
                        * (std::mem::size_of::<Range<u64>>() + std::mem::size_of::<Bytes>())
                    + plan_first_posting_round(&cursors, 0, FIRST_ROUND_MAX_BYTES)
                        .unwrap()
                        .bytes;
                (now, legacy)
            };
            // The app's corpus (about 420,000 legal passages: 1,640 blocks
            // per common word): 256 terms within a quarter of the 2-CPU pool.
            let (at_256, _) = reservation(256, 1_640);
            assert!(at_256 <= pool / 4, "256 terms reserve {at_256} bytes");
            let (at_2, legacy_2) = reservation(2, 1_640);
            assert!(at_2 < legacy_2, "2 terms: {at_2} vs 3.7 {legacy_2}");
            let (at_64, legacy_64) = reservation(64, 1_640);
            // Up to 64 terms the rounds keep 3.7's sizes (and its round
            // count), so the reservation may pass a quarter of the pool as
            // 3.7's did; it stays below 3.7's.
            assert!(at_64 < legacy_64, "64 terms: {at_64} vs {legacy_64}");
            // Ten times larger (2M documents): the term directory itself
            // grows, yet 256 terms reserve less than 3.7 did for 64.
            let (big_256, _) = reservation(256, 7_800);
            let (_, big_legacy_64) = reservation(64, 7_800);
            assert!(
                big_256 < big_legacy_64,
                "{big_256} vs 3.7 at 64 terms {big_legacy_64}"
            );
            println!(
                "reservation bytes: 2 terms {at_2} (3.7 {legacy_2}), 64 terms {at_64} (3.7 \
                 {legacy_64}), 256 terms {at_256}; 2M documents: 256 terms {big_256}, 3.7 at \
                 64 terms {big_legacy_64}"
            );
        }

        /// Round budgets keep 3.7's sizes up to 64 terms on any workspace
        /// and shrink with the term count beyond, never below the
        /// workspace share nor 1 MiB.
        #[test]
        fn round_budgets_keep_3_7_sizes_up_to_64_terms() {
            let small = 256usize << 20;
            let large = 1usize << 30;
            for terms in [1, 2, 30, 64] {
                assert_eq!(
                    MaxScoreBudget::new(terms, small).fetch_round_bytes,
                    MAXSCORE_FETCH_ROUND_BYTES
                );
                assert_eq!(first_round_bytes(small, terms), FIRST_ROUND_MAX_BYTES);
            }
            // 128 terms: half of 32 MiB is the 256 MiB workspace's share.
            assert_eq!(MaxScoreBudget::new(128, small).fetch_round_bytes, 16 << 20);
            assert_eq!(MaxScoreBudget::new(256, small).fetch_round_bytes, 16 << 20);
            assert_eq!(first_round_bytes(small, 256), 8 << 20);
            // 96 terms: two thirds of the full round, above the share.
            assert_eq!(
                MaxScoreBudget::new(96, small).fetch_round_bytes,
                (32usize << 20) * 64 / 96
            );
            // A large workspace holds the full rounds whatever the terms.
            assert_eq!(
                MaxScoreBudget::new(4096, large).fetch_round_bytes,
                MAXSCORE_FETCH_ROUND_BYTES
            );
            assert_eq!(first_round_bytes(large, 4096), FIRST_ROUND_MAX_BYTES);
            // Tiny workspaces keep 1 MiB rounds.
            assert_eq!(
                MaxScoreBudget::new(4096, 1 << 20).fetch_round_bytes,
                1 << 20
            );
            assert_eq!(first_round_bytes(1 << 20, 4096), 1 << 20);
        }

        /// More posting bytes than the window scorer may walk fails with the
        /// typed error before any posting is read; MaxScore is not bounded.
        #[tokio::test]
        async fn walk_limit_refuses_window_searches_before_reading() {
            if !alone_without_block_cache("walk_limit_refuses_window_searches_before_reading") {
                return;
            }
            let (source, reader) = reader(1_000, None).await;
            let text = query_text(121, 9);
            let query = parse_query(&text);
            track_postings(&source, &reader, &query).await;
            let global = base_global_stats(&reader, &query).await;
            let walk = reader
                .lookup_terms(
                    &query
                        .base_terms()
                        .into_iter()
                        .map(str::to_owned)
                        .collect::<Vec<_>>(),
                )
                .await
                .unwrap()
                .values()
                .map(|entry| posting_list_bytes(&entry.blocks))
                .sum::<u64>();
            assert!(walk > 0);
            // The limit is off by default (3.7 walked every list): unset,
            // the window scorer answers.
            assert_eq!(crate::text::SEARCH_TEXT_MAX_WALK_BYTES_DEFAULT, 0);
            source.take();
            let window = test_knobs::Knobs {
                maxscore_max_terms: Some(64),
                ..Default::default()
            };
            block_max(&reader, &query, &global, 10, window)
                .await
                .unwrap();
            assert!(source.take().0 > 0);
            // A limit below the query's bytes refuses it, unread.
            let limited = test_knobs::Knobs {
                walk_limit: Some(walk - 1),
                ..window
            };
            let error = block_max(&reader, &query, &global, 10, limited)
                .await
                .unwrap_err();
            assert!(
                matches!(
                    error,
                    Error::SearchQueryTooExpensive {
                        measure: "posting_bytes",
                        value,
                        limit,
                        ..
                    } if value == walk && limit == walk - 1
                ),
                "{error:?}"
            );
            assert_eq!(source.take(), (0, 0), "nothing read before the refusal");
            // MaxScore under the same limit answers.
            block_max(
                &reader,
                &query,
                &global,
                10,
                test_knobs::Knobs {
                    walk_limit: Some(walk - 1),
                    ..Default::default()
                },
            )
            .await
            .unwrap();
        }

        /// A search on a slow store stops at its deadline: the scorer checks
        /// it before each store round and every 1,024 documents.
        #[tokio::test]
        async fn window_search_stops_at_the_deadline() {
            if !alone_without_block_cache("window_search_stops_at_the_deadline") {
                return;
            }
            let (source, reader) = reader(4_000, Some(std::time::Duration::from_millis(5))).await;
            let text = query_text(121, 5);
            let query = parse_query(&text);
            track_postings(&source, &reader, &query).await;
            let global = base_global_stats(&reader, &query).await;
            let slow = test_knobs::Knobs {
                maxscore_max_terms: Some(64),
                query_prefetch_bytes: Some(0),
                refill_off: true,
                first_round_off: true,
                window_bytes: Some(1 << 10),
                walk_limit: None,
                bulk_scorer: None,
                readahead_grant: None,
                reread_queued: false,
                phrase_skip_off: false,
            };
            // Unbounded it takes many 5 ms rounds.
            source.take();
            let unbounded = std::time::Instant::now();
            block_max(&reader, &query, &global, 10, slow).await.unwrap();
            let full = unbounded.elapsed();
            let (rounds, _) = source.take();
            assert!(rounds >= 60, "{rounds} rounds");
            let started = std::time::Instant::now();
            let deadline = started + std::time::Duration::from_millis(60);
            let result = crate::cancel::with_deadline(
                Some(deadline),
                block_max(&reader, &query, &global, 10, slow),
            )
            .await;
            let elapsed = started.elapsed();
            assert!(matches!(result, Err(Error::Timeout)), "{result:?}");
            // Within 200 ms of the deadline, or, on a machine so loaded that
            // the unbounded search itself took longer, before half of it.
            assert!(
                elapsed < std::time::Duration::from_millis(60 + 200).max(full / 2),
                "stopped after {elapsed:?} (unbounded {full:?})"
            );
            // Counted, whatever the clock: each round waits at least 5 ms,
            // so at most a dozen fit before a 60 ms deadline; a scorer that
            // did not check it would run all of them.
            let (after, _) = source.take();
            assert!(
                after * 2 <= rounds,
                "{after} of {rounds} rounds before the deadline"
            );
        }

        #[test]
        fn with_knobs_restores_the_previous_knobs() {
            let knobs = test_knobs::Knobs {
                refill_off: true,
                ..Default::default()
            };
            with_knobs(knobs, || assert!(test_knobs::get().refill_off));
            assert!(!test_knobs::get().refill_off);
        }
    }
}
