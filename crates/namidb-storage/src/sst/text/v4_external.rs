//! Bounded-memory external builder for `NAMIFT04` deltas.
//!
//! The caller streams NodeId-sorted before/after images. Token occurrences and
//! signed df events are spilled into checksummed external-sort runs. A bounded
//! fan-in k-way merge streams the runs into the assembler one term at a time,
//! so neither the corpus postings nor all term entries coexist in RAM, and
//! each spilled byte is normally written once. Complete native filters travel through the same
//! external sort and are emitted as independently range-readable adaptive
//! postings: delta-varint ordinals while sparse, bitmaps only when dense.

use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::io::{BufReader, BufWriter, Cursor, Read, Seek, SeekFrom, Write};
use std::mem::size_of;
use std::path::{Path, PathBuf};

use bincode::Options;
use xxhash_rust::xxh3::Xxh3;

use super::{
    bincode_options, bitmap_words, content_digest, decode_u64_varint, encode_doc_record,
    encode_posting_block, encode_u64_varint, filter_value_resident_bytes, non_zero_digest,
    prepare_payload, prepared_payload_fingerprint, search_suppress_fingerprint, serialize_bounded,
    text_segment_stats, validate_build_configuration, write_compressed_block, DictionaryBlockRef,
    DocRecord, DocTableRef, FilterBlockRef, FilterPostingEncoding, FilterValueRef, Footer, Posting,
    PostingBlockRef, RegionRef, SearchFilterValue, SearchLsmState, SearchSegmentPayload,
    SearchSegmentRef, SearchSegmentRole, SearchVersionOperation, SearchVersionRecord,
    SearchVersionTableWriter, TermEntry, TextV4BuildContext, TextV4BuildOptions, TextV4BuildOutput,
    TextV4Mutation, TextV4Payload, FOOTER_VERSION, MAGIC_V4, MAX_FOOTER_BYTES, MAX_RAW_BLOCK_BYTES,
    POSTINGS_REGION_DOMAIN, TRAILER_LEN, TRAILER_MAGIC,
};
use crate::error::{Error, Result};
use crate::search_lsm::SearchSegmentFormat;
use crate::sst::search_delta::SearchSegmentWireBinding;
use crate::sst::text::run_merge::{
    take_smallest, KWayMerge, MergeBudget, MergeMessages, MergeRecord, RemoteRun, SortedRunSource,
};

const DEFAULT_MEMORY_BUDGET_BYTES: usize = 64 * 1024 * 1024;
const MIN_MEMORY_BUDGET_BYTES: usize = 256 * 1024;
const DEFAULT_MAX_FILTER_DISTINCT: usize = 4_096;
const IO_BUFFER_BYTES: usize = 16 * 1024;
const RUN_MAGIC: &[u8; 8] = b"NFT4RUN1";
const RUN_HEADER_LEN: u64 = 8 + 8 + 8 + 4;
const TERM_SPOOL_HEADER_LEN: u64 = 4 + 4;
const RECORD_FIXED_BYTES: usize = 1 + 8 + 4 + 4 + 1;
/// Records up to this size (almost every term) are encoded on the stack.
const RECORD_SCRATCH_BYTES: usize = 128;
const FILTER_KEY_PREFIX: &str = "\0filter:";
const INDEX_BUILD_MEMORY_ENV: &str = "NAMIDB_INDEX_BUILD_MEMORY_BYTES";
const INDEX_BUILD_SPOOL_DIR_ENV: &str = "NAMIDB_INDEX_BUILD_SPOOL_DIR";
const COMPACTION_SPOOL_DIR_ENV: &str = "NAMIDB_COMPACTION_SPOOL_DIR";

/// Explicit memory/scratch controls for a production FT4 delta build.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TextV4ExternalBuildConfig {
    pub memory_budget_bytes: usize,
    pub spool_directory: Option<PathBuf>,
    pub max_filter_distinct_per_property: usize,
    pub wire: TextV4BuildOptions,
}

impl Default for TextV4ExternalBuildConfig {
    fn default() -> Self {
        Self {
            memory_budget_bytes: DEFAULT_MEMORY_BUDGET_BYTES,
            spool_directory: None,
            max_filter_distinct_per_property: DEFAULT_MAX_FILTER_DISTINCT,
            wire: TextV4BuildOptions::default(),
        }
    }
}

impl TextV4ExternalBuildConfig {
    pub fn from_env(wire: TextV4BuildOptions) -> Result<Self> {
        let memory_budget_bytes = match std::env::var(INDEX_BUILD_MEMORY_ENV) {
            Ok(value) => value.parse::<usize>().map_err(|error| {
                Error::precondition(format!(
                    "{INDEX_BUILD_MEMORY_ENV} must be an exact byte count: {error}"
                ))
            })?,
            Err(std::env::VarError::NotPresent) => DEFAULT_MEMORY_BUDGET_BYTES,
            Err(std::env::VarError::NotUnicode(_)) => {
                return Err(Error::precondition(format!(
                    "{INDEX_BUILD_MEMORY_ENV} is not valid UTF-8"
                )));
            }
        };
        let spool_directory = std::env::var_os(INDEX_BUILD_SPOOL_DIR_ENV)
            .filter(|value| !value.is_empty())
            .or_else(|| {
                std::env::var_os(COMPACTION_SPOOL_DIR_ENV).filter(|value| !value.is_empty())
            })
            .map(PathBuf::from)
            .or_else(crate::sst::paged_index::default_spool_dir);
        let config = Self {
            memory_budget_bytes,
            spool_directory,
            wire,
            ..Self::default()
        };
        config.validate()?;
        Ok(config)
    }

    fn validate(&self) -> Result<()> {
        if self.memory_budget_bytes < MIN_MEMORY_BUDGET_BYTES {
            return Err(Error::precondition(format!(
                "text v4 external memory budget {} is below minimum {MIN_MEMORY_BUDGET_BYTES}",
                self.memory_budget_bytes
            )));
        }
        if self.max_filter_distinct_per_property == 0
            || self.wire.postings_per_block == 0
            || self.wire.terms_per_dictionary_block == 0
        {
            return Err(Error::precondition(
                "text v4 external cardinality limits must be positive",
            ));
        }
        if let Some(directory) = self.spool_directory.as_deref() {
            validate_spool_directory(directory)?;
        }
        Ok(())
    }

    fn sort_budget(&self) -> usize {
        self.memory_budget_bytes / 2
    }

    fn block_budget(&self) -> usize {
        (self.memory_budget_bytes / 8).max(4 * 1024)
    }

    fn directory_budget(&self) -> usize {
        self.memory_budget_bytes / 8
    }

    /// Read buffers of the run merges. Merges run with the sort buffer
    /// drained, and the final one alongside the assembler's block and
    /// directory workspace (at most five eighths of the budget), so a quarter
    /// keeps both within the budget.
    fn merge_budget(&self) -> MergeBudget {
        MergeBudget::new(self.memory_budget_bytes / 4)
    }
}

/// Conservative logical allocation/I/O counters from one completed build.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct TextV4ExternalBuildMetrics {
    pub memory_budget_bytes: usize,
    pub max_sort_buffer_bytes: usize,
    pub max_filter_bytes: usize,
    pub max_posting_block_bytes: usize,
    pub max_dictionary_block_bytes: usize,
    pub max_directory_bytes: usize,
    pub peak_logical_memory_bytes: usize,
    pub initial_run_count: u64,
    /// Bytes of the sorted runs spilled from the sort buffer, before merging.
    pub initial_run_bytes: u64,
    /// Merge passes that wrote an intermediate run (the final merge streams
    /// into the artifact and is not counted).
    pub run_merge_count: u64,
    /// Every byte written to scratch files: runs, merge rewrites, and the
    /// dictionary and filter staging spools.
    pub spool_bytes_written: u64,
    pub filter_spool_bytes: u64,
    pub filter_value_count: u64,
    /// Native-filter properties this segment does not advertise because
    /// their values exceeded the distinct-value cap or directory budget.
    pub omitted_filter_properties: u64,
    /// Documents whose conservative tokenization estimate exceeded the
    /// per-record workspace; they are indexed anyway (see `preflight_text`).
    pub oversized_records: u64,
}

/// Authenticated coarse statistics for a reconciled FT4 DeltaRun.
///
/// These are sums over the source runs being replaced. They deliberately do
/// not describe the final after-images streamed to the builder: one final
/// winner can summarize several source events whose net corpus effect differs
/// from a fresh insertion.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ReconciledTextDeltaStats {
    pub doc_count_delta: i64,
    pub total_len_delta: i64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ExternalBuildMode {
    Derived,
    Reconciled(ReconciledTextDeltaStats),
}

impl TextV4ExternalBuildMetrics {
    fn observe_push(&mut self, sort_bytes: usize) {
        self.max_sort_buffer_bytes = self.max_sort_buffer_bytes.max(sort_bytes);
        self.peak_logical_memory_bytes = self.peak_logical_memory_bytes.max(sort_bytes);
    }

    fn observe_finish(&mut self, workspace_bytes: usize) {
        self.peak_logical_memory_bytes = self.peak_logical_memory_bytes.max(workspace_bytes);
    }
}

/// File-backed, unlinked FT4 artifact ready for multipart/object upload.
#[derive(Debug)]
pub struct TextV4ExternalArtifact {
    pub file: File,
    pub len: u64,
    pub output: TextV4BuildOutput,
    pub metrics: TextV4ExternalBuildMetrics,
}

/// State of a node-corpus base builder that its document stream determines
/// (see [`TextV4ExternalBuilder::resume_base`]).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct TextV4BaseCounters {
    pub(crate) live_count: u64,
    pub(crate) min_lsn: u64,
    pub(crate) max_lsn: u64,
    pub(crate) total_len: u64,
    pub(crate) last_node_id: Option<[u8; 16]>,
}

/// One run a checkpoint uploads ([`TextV4ExternalBuilder::runs_to_upload`]).
#[derive(Debug)]
pub(crate) struct RunUpload {
    pub(crate) index: usize,
    pub(crate) file: File,
    pub(crate) len: u64,
    pub(crate) payload_xxh3: u64,
}

/// Incremental external-sort FT4 builder.
pub struct TextV4ExternalBuilder {
    state: SearchLsmState,
    role: SearchSegmentRole,
    mode: ExternalBuildMode,
    context: TextV4BuildContext,
    config: TextV4ExternalBuildConfig,
    spool: SpoolFactory,
    version_writer: Option<SearchVersionTableWriter<File>>,
    documents: File,
    document_hasher: Xxh3,
    /// The sort buffer: records not yet spilled, grouped by term.
    buffer: TermBuffer,
    sort_buffer_bytes: usize,
    /// Spilled runs awaiting the final merge.
    runs: Vec<RunFile>,
    last_node_id: Option<[u8; 16]>,
    effective_count: u64,
    live_count: u64,
    suppress_count: u64,
    min_lsn: u64,
    max_lsn: u64,
    delta_docs: i64,
    delta_total_len: i64,
    final_total_len: u64,
    last_term_delta: Option<String>,
    metrics: TextV4ExternalBuildMetrics,
    poisoned: bool,
    /// Postings arrive already merged and sorted (a k-way merge of existing
    /// FT4 segments): no tokenization and no external sort runs.
    presorted: bool,
}

impl std::fmt::Debug for TextV4ExternalBuilder {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("TextV4ExternalBuilder")
            .field("index_name", &self.state.index_name)
            .field("role", &self.role)
            .field("mode", &self.mode)
            .field("effective_count", &self.effective_count)
            .field("live_count", &self.live_count)
            .field("suppress_count", &self.suppress_count)
            .field("sort_buffer_bytes", &self.sort_buffer_bytes)
            .field("pending_runs", &self.runs.len())
            .field("metrics", &self.metrics)
            .field("poisoned", &self.poisoned)
            .finish()
    }
}

/// Identity of the mutation `push_prepared_body` appends.
#[derive(Clone, Copy)]
struct MutationIds {
    node_id: [u8; 16],
    lsn: u64,
}

impl TextV4ExternalBuilder {
    /// Create a signed delta builder.
    pub fn new(state: &SearchLsmState, context: TextV4BuildContext) -> Result<Self> {
        Self::with_config(
            state,
            context,
            TextV4ExternalBuildConfig::from_env(TextV4BuildOptions::default())?,
        )
    }

    pub fn with_config(
        state: &SearchLsmState,
        context: TextV4BuildContext,
        config: TextV4ExternalBuildConfig,
    ) -> Result<Self> {
        Self::with_config_for_role(
            state,
            context,
            config,
            SearchSegmentRole::Delta,
            ExternalBuildMode::Derived,
        )
    }

    /// Create a DeltaRun builder whose signed corpus statistics are the
    /// authenticated sums of the source runs being replaced.
    ///
    /// Final winner records and payloads must be supplied with
    /// [`Self::push_reconciled`], while exact signed per-term sums are supplied
    /// with [`Self::push_term_delta`]. Neither statistic is inferred from the
    /// final after-images.
    pub fn with_config_reconciled(
        state: &SearchLsmState,
        context: TextV4BuildContext,
        config: TextV4ExternalBuildConfig,
        stats: ReconciledTextDeltaStats,
    ) -> Result<Self> {
        Self::with_config_for_role(
            state,
            context,
            config,
            SearchSegmentRole::Delta,
            ExternalBuildMode::Reconciled(stats),
        )
    }

    /// Create an authoritative base builder for physical Search-LSM
    /// compaction. Inputs must be live after-images with no `before` payload.
    pub fn new_base(state: &SearchLsmState, context: TextV4BuildContext) -> Result<Self> {
        Self::with_config_base(
            state,
            context,
            TextV4ExternalBuildConfig::from_env(TextV4BuildOptions::default())?,
        )
    }

    /// Create an authoritative base builder with explicit memory/scratch
    /// controls.
    pub fn with_config_base(
        state: &SearchLsmState,
        context: TextV4BuildContext,
        config: TextV4ExternalBuildConfig,
    ) -> Result<Self> {
        Self::with_config_for_role(
            state,
            context,
            config,
            SearchSegmentRole::Base,
            ExternalBuildMode::Derived,
        )
    }

    fn with_config_for_role(
        state: &SearchLsmState,
        mut context: TextV4BuildContext,
        config: TextV4ExternalBuildConfig,
        role: SearchSegmentRole,
        mode: ExternalBuildMode,
    ) -> Result<Self> {
        config.validate()?;
        if role == SearchSegmentRole::Base && matches!(mode, ExternalBuildMode::Reconciled(_)) {
            return Err(Error::precondition(
                "text v4 reconciled statistics are valid only for DeltaRun output",
            ));
        }
        let mut validation_cursor = Cursor::new(Vec::new());
        validate_build_configuration(&mut validation_cursor, state, &mut context, config.wire)?;
        let spool = SpoolFactory::new(config.spool_directory.clone());
        let version_file = spool.create()?;
        let version_writer = SearchVersionTableWriter::new(version_file)?;
        let documents = spool.create()?;
        Ok(Self {
            state: state.clone(),
            role,
            mode,
            context,
            metrics: TextV4ExternalBuildMetrics {
                memory_budget_bytes: config.memory_budget_bytes,
                ..Default::default()
            },
            config,
            spool,
            version_writer: Some(version_writer),
            documents,
            document_hasher: Xxh3::new(),
            buffer: TermBuffer::default(),
            sort_buffer_bytes: 0,
            runs: Vec::new(),
            last_node_id: None,
            effective_count: 0,
            live_count: 0,
            suppress_count: 0,
            min_lsn: u64::MAX,
            max_lsn: 0,
            delta_docs: match mode {
                ExternalBuildMode::Derived => 0,
                ExternalBuildMode::Reconciled(stats) => stats.doc_count_delta,
            },
            delta_total_len: match mode {
                ExternalBuildMode::Derived => 0,
                ExternalBuildMode::Reconciled(stats) => stats.total_len_delta,
            },
            final_total_len: 0,
            last_term_delta: None,
            poisoned: false,
            presorted: false,
        })
    }

    /// Builder for a segment whose documents and postings are streamed already
    /// merged and sorted from existing FT4 segments (see `v4_merge.rs`).
    ///
    /// A delta (`stats` given) carries the authenticated signed sums of its
    /// sources and takes explicit per-term statistics; a base (`stats` none)
    /// derives its absolute statistics from the merged live documents and
    /// postings.
    pub(super) fn with_config_presorted(
        state: &SearchLsmState,
        context: TextV4BuildContext,
        config: TextV4ExternalBuildConfig,
        stats: Option<ReconciledTextDeltaStats>,
    ) -> Result<Self> {
        let (role, mode) = match stats {
            Some(stats) => (
                SearchSegmentRole::Delta,
                ExternalBuildMode::Reconciled(stats),
            ),
            None => (SearchSegmentRole::Base, ExternalBuildMode::Derived),
        };
        let mut builder = Self::with_config_for_role(state, context, config, role, mode)?;
        builder.presorted = true;
        Ok(builder)
    }

    /// Append one merged winner to a presorted build. A live winner carries its
    /// document length and receives the next output ordinal, which is
    /// returned; a suppression (deltas only) carries none.
    pub(super) fn push_merged_winner(
        &mut self,
        source: SearchVersionRecord,
        doc_len: Option<u32>,
    ) -> Result<Option<u64>> {
        if self.poisoned {
            return Err(Error::precondition(
                "text v4 external builder is poisoned by an earlier push failure",
            ));
        }
        let result = self.push_merged_winner_inner(source, doc_len);
        if result.is_err() {
            self.poisoned = true;
        }
        result
    }

    fn push_merged_winner_inner(
        &mut self,
        source: SearchVersionRecord,
        doc_len: Option<u32>,
    ) -> Result<Option<u64>> {
        if !self.presorted {
            return Err(Error::precondition(
                "push_merged_winner requires a presorted text v4 builder",
            ));
        }
        if source.lsn == 0 {
            return Err(Error::precondition(
                "text v4 merged version uses reserved LSN zero",
            ));
        }
        if self
            .last_node_id
            .is_some_and(|previous| source.node_id <= previous)
        {
            return Err(Error::precondition(
                "text v4 merged builder requires strictly ascending NodeIds",
            ));
        }
        let (output_record, ordinal) = match (source.operation, doc_len) {
            (SearchVersionOperation::Live { payload_ordinal }, Some(_))
                if payload_ordinal != u64::MAX =>
            {
                let ordinal = self.live_count;
                (
                    SearchVersionRecord::live(
                        source.node_id,
                        source.lsn,
                        source.payload_fingerprint,
                        ordinal,
                    ),
                    Some(ordinal),
                )
            }
            (SearchVersionOperation::Suppress, None)
                if self.role == SearchSegmentRole::Delta
                    && source.payload_fingerprint == search_suppress_fingerprint() =>
            {
                (
                    SearchVersionRecord::suppress(
                        source.node_id,
                        source.lsn,
                        source.payload_fingerprint,
                    ),
                    None,
                )
            }
            _ => {
                return Err(Error::precondition(
                    "text v4 merged winner has an inconsistent operation, document length or role",
                ));
            }
        };
        self.last_node_id = Some(source.node_id);
        self.version_writer
            .as_mut()
            .ok_or_else(|| Error::invariant("text v4 version writer is absent"))?
            .push(output_record)?;
        if let Some(doc_len) = doc_len {
            // A live document can have no tokens (empty or punctuation-only
            // text): a fresh build records it with length zero and no
            // postings, and so does the merge.
            let encoded = encode_doc_record(DocRecord {
                node_id: source.node_id,
                lsn: source.lsn,
                payload_fingerprint: source.payload_fingerprint,
                doc_len,
            });
            self.documents.write_all(&encoded)?;
            self.document_hasher.update(&encoded);
            self.live_count = self
                .live_count
                .checked_add(1)
                .ok_or_else(|| Error::invariant("text v4 live count overflows"))?;
            self.final_total_len = self
                .final_total_len
                .checked_add(u64::from(doc_len))
                .ok_or_else(|| Error::invariant("text v4 final document length overflows"))?;
            if matches!(self.mode, ExternalBuildMode::Derived) {
                self.delta_docs = self
                    .delta_docs
                    .checked_add(1)
                    .ok_or_else(|| Error::invariant("text v4 document count overflows"))?;
                self.delta_total_len = self
                    .delta_total_len
                    .checked_add(i64::from(doc_len))
                    .ok_or_else(|| Error::invariant("text v4 total length overflows"))?;
            }
        } else {
            self.suppress_count = self
                .suppress_count
                .checked_add(1)
                .ok_or_else(|| Error::invariant("text v4 suppress count overflows"))?;
        }
        self.effective_count = self
            .effective_count
            .checked_add(1)
            .ok_or_else(|| Error::invariant("text v4 mutation count overflows"))?;
        self.min_lsn = self.min_lsn.min(source.lsn);
        self.max_lsn = self.max_lsn.max(source.lsn);
        Ok(ordinal)
    }

    pub fn metrics(&self) -> TextV4ExternalBuildMetrics {
        self.metrics
    }

    /// Only an authoritative base fed by [`Self::push`] (the node-corpus
    /// build) checkpoints: its document stream alone determines its state.
    fn ensure_resumable(&self) -> Result<()> {
        if self.poisoned {
            return Err(Error::precondition(
                "a poisoned text v4 builder cannot checkpoint",
            ));
        }
        if self.role != SearchSegmentRole::Base
            || !matches!(self.mode, ExternalBuildMode::Derived)
            || self.presorted
        {
            return Err(Error::precondition(
                "only a node-corpus text v4 base build checkpoints",
            ));
        }
        Ok(())
    }

    /// Spill the sort buffer to a run and flush the document stream, so that
    /// everything pushed so far is in spool files ([`Self::runs_to_upload`],
    /// [`Self::copy_documents`]). The external sort's output is the same
    /// whichever run boundaries it had, so the artifact does not change.
    pub(crate) fn checkpoint_spill(&mut self) -> Result<()> {
        self.ensure_resumable()?;
        let spilled = self.flush_records();
        if spilled.is_err() {
            self.poisoned = true;
        }
        spilled?;
        self.documents.flush()?;
        Ok(())
    }

    /// Bytes of runs (and of the sort buffer) not yet held by the object
    /// store: what a checkpoint would upload.
    pub(crate) fn pending_run_bytes(&self) -> u64 {
        self.runs
            .iter()
            .filter(|run| run.remote.is_none())
            .map(|run| run.len)
            .sum::<u64>()
            .saturating_add(self.sort_buffer_bytes as u64)
    }

    /// Runs without a durable copy, each with a duplicate handle to upload
    /// from (the upload reads it from its start).
    pub(crate) fn runs_to_upload(&self) -> Result<Vec<RunUpload>> {
        self.runs
            .iter()
            .enumerate()
            .filter(|(_, run)| run.remote.is_none())
            .map(|(index, run)| {
                let file = run
                    .file
                    .as_ref()
                    .ok_or_else(|| Error::invariant("text v4 run has no source"))?
                    .try_clone()?;
                Ok(RunUpload {
                    index,
                    file,
                    len: run.len,
                    payload_xxh3: run.payload_xxh3,
                })
            })
            .collect()
    }

    /// Record that run `index` was uploaded as `remote`. Without
    /// `keep_local` its spool file is released and later merges read it with
    /// ranged GETs, so the local spool holds only what is not checkpointed.
    pub(crate) fn adopt_remote(
        &mut self,
        index: usize,
        remote: RemoteRun,
        payload_xxh3: u64,
        keep_local: bool,
    ) -> Result<()> {
        let run = self
            .runs
            .get_mut(index)
            .ok_or_else(|| Error::invariant("text v4 checkpoint names an unknown run"))?;
        if run.len != remote.len || run.payload_xxh3 != payload_xxh3 {
            return Err(Error::invariant(
                "text v4 uploaded run disagrees with its spool file",
            ));
        }
        run.remote = Some(remote);
        if !keep_local {
            run.file = None;
        }
        Ok(())
    }

    /// Every pending run's durable chunk `(remote, payload xxh3)`, or `None`
    /// while one has no durable copy yet.
    pub(crate) fn durable_runs(&self) -> Option<Vec<(&RemoteRun, u64)>> {
        self.runs
            .iter()
            .map(|run| run.remote.as_ref().map(|remote| (remote, run.payload_xxh3)))
            .collect()
    }

    /// Length of the document stream (`live documents x record length`).
    pub(crate) fn documents_len(&self) -> u64 {
        self.live_count.saturating_mul(super::DOC_RECORD_LEN)
    }

    /// Copy the document stream from byte `from` to its end into a fresh
    /// spool file, rewound; returns it with its length and xxh3.
    pub(crate) fn copy_documents(&mut self, from: u64) -> Result<(File, u64, u64)> {
        let end = self.documents_len();
        if from > end || !from.is_multiple_of(super::DOC_RECORD_LEN) {
            return Err(Error::invariant(
                "text v4 checkpoint document offset is outside the stream",
            ));
        }
        self.documents.flush()?;
        let mut output = self.spool.create()?;
        let mut digest = Xxh3::new();
        self.documents.seek(SeekFrom::Start(from))?;
        let mut remaining = end - from;
        let mut buffer = vec![0u8; IO_BUFFER_BYTES];
        while remaining > 0 {
            let take = usize::try_from(remaining.min(buffer.len() as u64))
                .expect("bounded by the buffer length");
            self.documents.read_exact(&mut buffer[..take])?;
            digest.update(&buffer[..take]);
            output.write_all(&buffer[..take])?;
            remaining -= take as u64;
        }
        // Appends continue at the end of the stream.
        self.documents.seek(SeekFrom::End(0))?;
        output.flush()?;
        output.rewind()?;
        Ok((output, end - from, digest.digest()))
    }

    /// The counters a resume must reproduce from the document stream.
    pub(crate) fn base_counters(&self) -> TextV4BaseCounters {
        TextV4BaseCounters {
            live_count: self.live_count,
            min_lsn: self.min_lsn,
            max_lsn: self.max_lsn,
            total_len: u64::try_from(self.delta_total_len).unwrap_or(0),
            last_node_id: self.last_node_id,
        }
    }

    /// Rebuild a node-corpus base builder from a checkpoint: its durable runs
    /// and its document stream (`documents_len` bytes of `documents`). The
    /// version table, document digest and counters are replayed from the
    /// stream (a few hundred milliseconds per million documents) and must
    /// equal `expected`; the runs are read back remotely by the merges.
    /// Pushing the rest of the corpus and finishing then produces the same
    /// artifact as an uninterrupted build with the same `context` and
    /// `config`.
    pub(crate) fn resume_base(
        state: &SearchLsmState,
        context: TextV4BuildContext,
        config: TextV4ExternalBuildConfig,
        runs: Vec<(RemoteRun, u64)>,
        documents: &mut dyn Read,
        documents_len: u64,
        expected: TextV4BaseCounters,
    ) -> Result<Self> {
        let mut builder = Self::with_config_base(state, context, config)?;
        if !documents_len.is_multiple_of(super::DOC_RECORD_LEN) {
            return Err(Error::precondition(
                "text v4 checkpoint document stream is not whole records",
            ));
        }
        let mut record = [0u8; super::DOC_RECORD_LEN as usize];
        let mut reader = BufReader::with_capacity(IO_BUFFER_BYTES, documents);
        let mut writer = BufWriter::with_capacity(IO_BUFFER_BYTES, builder.documents.try_clone()?);
        for _ in 0..documents_len / super::DOC_RECORD_LEN {
            reader.read_exact(&mut record).map_err(|error| {
                Error::precondition(format!(
                    "text v4 checkpoint document stream is short: {error}"
                ))
            })?;
            let doc = super::decode_doc_record(&record).map_err(|_| {
                Error::precondition("text v4 checkpoint document record is malformed")
            })?;
            if builder
                .last_node_id
                .is_some_and(|previous| doc.node_id <= previous)
            {
                return Err(Error::precondition(
                    "text v4 checkpoint documents are not strictly ascending",
                ));
            }
            builder
                .version_writer
                .as_mut()
                .ok_or_else(|| Error::invariant("text v4 version writer is absent"))?
                .push(SearchVersionRecord::live(
                    doc.node_id,
                    doc.lsn,
                    doc.payload_fingerprint,
                    builder.live_count,
                ))?;
            writer.write_all(&record)?;
            builder.document_hasher.update(&record);
            builder.last_node_id = Some(doc.node_id);
            builder.live_count += 1;
            builder.effective_count += 1;
            builder.delta_docs = builder
                .delta_docs
                .checked_add(1)
                .ok_or_else(|| Error::invariant("text v4 document count overflows"))?;
            builder.delta_total_len = builder
                .delta_total_len
                .checked_add(i64::from(doc.doc_len))
                .ok_or_else(|| Error::invariant("text v4 total length overflows"))?;
            builder.min_lsn = builder.min_lsn.min(doc.lsn);
            builder.max_lsn = builder.max_lsn.max(doc.lsn);
        }
        let mut probe = [0u8; 1];
        if reader.read(&mut probe)? != 0 {
            return Err(Error::precondition(
                "text v4 checkpoint document stream is longer than recorded",
            ));
        }
        writer.flush()?;
        drop(writer);
        builder.documents.seek(SeekFrom::End(0))?;
        if builder.base_counters() != expected {
            return Err(Error::precondition(format!(
                "text v4 checkpoint counters disagree with its document stream: \
                 replayed {:?}, recorded {expected:?}",
                builder.base_counters()
            )));
        }
        builder.runs = runs
            .into_iter()
            .map(|(remote, payload_xxh3)| RunFile {
                file: None,
                len: remote.len,
                remote: Some(remote),
                payload_xxh3,
            })
            .collect();
        Ok(builder)
    }

    pub fn push(&mut self, mutation: TextV4Mutation) -> Result<()> {
        if self.poisoned {
            return Err(Error::precondition(
                "text v4 external builder is poisoned by an earlier push failure",
            ));
        }
        let result = self.push_inner(mutation);
        if result.is_err() {
            self.poisoned = true;
        }
        result
    }

    /// Append one final reconciled winner to a DeltaRun.
    ///
    /// The source payload ordinal is segment-local and is replaced with this
    /// output's ordinal. NodeId, LSN, logical operation and authenticated
    /// payload fingerprint are preserved exactly.
    pub fn push_reconciled(
        &mut self,
        record: SearchVersionRecord,
        after: Option<TextV4Payload>,
    ) -> Result<()> {
        if self.poisoned {
            return Err(Error::precondition(
                "text v4 external builder is poisoned by an earlier push failure",
            ));
        }
        let result = self.push_reconciled_inner(record, after);
        if result.is_err() {
            self.poisoned = true;
        }
        result
    }

    /// Append one exact authenticated per-term sum to a DeltaRun.
    ///
    /// Terms must be supplied once in strict lexical order. Records share the
    /// existing bounded external sorter with postings, so calls may be
    /// interleaved with [`Self::push_reconciled`] without retaining the
    /// vocabulary in memory.
    pub fn push_term_delta(&mut self, term: String, delta_df: i64) -> Result<()> {
        if self.poisoned {
            return Err(Error::precondition(
                "text v4 external builder is poisoned by an earlier push failure",
            ));
        }
        let result = self.push_term_delta_inner(term, delta_df);
        if result.is_err() {
            self.poisoned = true;
        }
        result
    }

    fn push_inner(&mut self, mutation: TextV4Mutation) -> Result<()> {
        if self.presorted {
            return Err(Error::precondition(
                "a presorted text v4 builder accepts only merged winners and postings",
            ));
        }
        if !matches!(self.mode, ExternalBuildMode::Derived) {
            return Err(Error::precondition(
                "text v4 reconciled DeltaRun requires push_reconciled",
            ));
        }
        if mutation.lsn == 0 {
            return Err(Error::precondition(
                "text v4 external mutation uses reserved LSN zero",
            ));
        }
        if self
            .last_node_id
            .is_some_and(|previous| mutation.node_id <= previous)
        {
            return Err(Error::precondition(
                "text v4 external builder requires strictly ascending NodeIds",
            ));
        }
        if self.role == SearchSegmentRole::Base
            && (mutation.before.is_some() || mutation.after.is_none())
        {
            return Err(Error::precondition(
                "text v4 base requires before=None and one live after-image",
            ));
        }
        self.last_node_id = Some(mutation.node_id);
        self.preflight_text(&mutation)?;
        let analyzer = self.context.analyzer;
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
        self.push_prepared_body(mutation.node_id, mutation.lsn, before, after)
    }

    /// [`Self::push`] for payloads the caller already tokenized (each one
    /// exactly once): identical semantics, without tokenizing again.
    pub(crate) fn push_prepared(
        &mut self,
        node_id: [u8; 16],
        lsn: u64,
        before: Option<super::TextV4PreparedPayload>,
        after: Option<super::TextV4PreparedPayload>,
    ) -> Result<()> {
        if self.poisoned {
            return Err(Error::precondition(
                "text v4 external builder is poisoned by an earlier push failure",
            ));
        }
        let result = self.push_prepared_inner(node_id, lsn, before, after);
        if result.is_err() {
            self.poisoned = true;
        }
        result
    }

    fn push_prepared_inner(
        &mut self,
        node_id: [u8; 16],
        lsn: u64,
        before: Option<super::TextV4PreparedPayload>,
        after: Option<super::TextV4PreparedPayload>,
    ) -> Result<()> {
        if !matches!(self.mode, ExternalBuildMode::Derived) {
            return Err(Error::precondition(
                "text v4 reconciled DeltaRun requires push_reconciled",
            ));
        }
        if lsn == 0 {
            return Err(Error::precondition(
                "text v4 external mutation uses reserved LSN zero",
            ));
        }
        if self
            .last_node_id
            .is_some_and(|previous| node_id <= previous)
        {
            return Err(Error::precondition(
                "text v4 external builder requires strictly ascending NodeIds",
            ));
        }
        if self.role == SearchSegmentRole::Base && (before.is_some() || after.is_none()) {
            return Err(Error::precondition(
                "text v4 base requires before=None and one live after-image",
            ));
        }
        self.last_node_id = Some(node_id);
        let raw = before
            .as_ref()
            .map(|payload| payload.raw_text_len)
            .unwrap_or(0)
            .checked_add(
                after
                    .as_ref()
                    .map(|payload| payload.raw_text_len)
                    .unwrap_or(0),
            )
            .ok_or_else(|| Error::precondition("text v4 mutation text length overflows"))?;
        self.observe_record_text(node_id, raw);
        self.push_prepared_body(
            node_id,
            lsn,
            before.map(|payload| payload.prepared),
            after.map(|payload| payload.prepared),
        )
    }

    fn push_prepared_body(
        &mut self,
        node_id: [u8; 16],
        lsn: u64,
        before: Option<super::PreparedPayload>,
        after: Option<super::PreparedPayload>,
    ) -> Result<()> {
        let mutation = MutationIds { node_id, lsn };
        self.validate_filter_keys(before.as_ref())?;
        self.validate_filter_keys(after.as_ref())?;
        if before == after {
            return Ok(());
        }

        let payload_fingerprint = match &after {
            Some(payload) => prepared_payload_fingerprint(payload)?,
            None => search_suppress_fingerprint(),
        };
        let ordinal = self.live_count;
        let record = match &after {
            Some(_) => SearchVersionRecord::live(
                mutation.node_id,
                mutation.lsn,
                payload_fingerprint,
                ordinal,
            ),
            None => {
                SearchVersionRecord::suppress(mutation.node_id, mutation.lsn, payload_fingerprint)
            }
        };
        self.version_writer
            .as_mut()
            .ok_or_else(|| Error::invariant("text v4 version writer is absent"))?
            .push(record)?;

        let event = self.effective_count;
        if let Some(before) = &before {
            let unique = unique_terms(&before.tokens);
            for term in unique {
                self.push_term_kind(term, TermRecordKind::Df { event, delta: -1 })?;
            }
        }
        if let Some(after) = &after {
            let doc_len = u32::try_from(after.tokens.len())
                .map_err(|_| Error::precondition("text v4 document length exceeds u32"))?;
            let doc_record = DocRecord {
                node_id: mutation.node_id,
                lsn: mutation.lsn,
                payload_fingerprint,
                doc_len,
            };
            let encoded = encode_doc_record(doc_record);
            self.documents.write_all(&encoded)?;
            self.document_hasher.update(&encoded);
            let unique = unique_terms(&after.tokens);
            for term in unique {
                self.push_term_kind(term, TermRecordKind::Df { event, delta: 1 })?;
            }
            for (position, term) in after.tokens.iter().enumerate() {
                self.push_term_kind(
                    term,
                    TermRecordKind::Occurrence {
                        doc: ordinal,
                        position: u32::try_from(position).map_err(|_| {
                            Error::precondition("text v4 token position exceeds u32")
                        })?,
                        doc_len,
                    },
                )?;
            }
            self.push_filters(ordinal, &after.filters)?;
            self.live_count = self
                .live_count
                .checked_add(1)
                .ok_or_else(|| Error::invariant("text v4 live count overflows"))?;
        } else {
            self.suppress_count = self
                .suppress_count
                .checked_add(1)
                .ok_or_else(|| Error::invariant("text v4 suppress count overflows"))?;
        }

        let before_len = before
            .as_ref()
            .map(|payload| payload.tokens.len())
            .unwrap_or(0);
        let after_len = after
            .as_ref()
            .map(|payload| payload.tokens.len())
            .unwrap_or(0);
        self.delta_docs = self
            .delta_docs
            .checked_add(if after.is_some() { 1 } else { 0 })
            .and_then(|value| value.checked_sub(if before.is_some() { 1 } else { 0 }))
            .ok_or_else(|| Error::invariant("text v4 signed document count overflows"))?;
        self.delta_total_len = self
            .delta_total_len
            .checked_add(
                i64::try_from(after_len)
                    .map_err(|_| Error::invariant("text v4 after length exceeds i64"))?,
            )
            .and_then(|value| {
                i64::try_from(before_len)
                    .ok()
                    .and_then(|before| value.checked_sub(before))
            })
            .ok_or_else(|| Error::invariant("text v4 signed total length overflows"))?;
        self.effective_count = self
            .effective_count
            .checked_add(1)
            .ok_or_else(|| Error::invariant("text v4 mutation count overflows"))?;
        self.min_lsn = self.min_lsn.min(mutation.lsn);
        self.max_lsn = self.max_lsn.max(mutation.lsn);
        self.observe_memory()?;
        Ok(())
    }

    fn push_reconciled_inner(
        &mut self,
        source: SearchVersionRecord,
        after: Option<TextV4Payload>,
    ) -> Result<()> {
        if self.presorted {
            return Err(Error::precondition(
                "a presorted text v4 builder accepts only merged winners and postings",
            ));
        }
        if !matches!(self.mode, ExternalBuildMode::Reconciled(_)) {
            return Err(Error::precondition(
                "push_reconciled requires a reconciled text v4 DeltaRun builder",
            ));
        }
        if source.lsn == 0 {
            return Err(Error::precondition(
                "text v4 reconciled version uses reserved LSN zero",
            ));
        }
        if self
            .last_node_id
            .is_some_and(|previous| source.node_id <= previous)
        {
            return Err(Error::precondition(
                "text v4 reconciled builder requires strictly ascending NodeIds",
            ));
        }
        self.observe_record_text(
            source.node_id,
            after
                .as_ref()
                .map(|payload| payload.text.len())
                .unwrap_or(0),
        );
        let analyzer = self.context.analyzer;
        let after = after
            .as_ref()
            .map(|payload| prepare_payload(payload, analyzer))
            .transpose()?;
        self.validate_filter_keys(after.as_ref())?;
        let output_record = match (source.operation, after.as_ref()) {
            (SearchVersionOperation::Live { payload_ordinal }, Some(payload)) => {
                if payload_ordinal == u64::MAX {
                    return Err(Error::precondition(
                        "text v4 reconciled live record uses the suppress ordinal",
                    ));
                }
                let fingerprint = prepared_payload_fingerprint(payload)?;
                if fingerprint != source.payload_fingerprint {
                    return Err(Error::precondition(
                        "text v4 reconciled live payload fingerprint disagrees with its winner",
                    ));
                }
                SearchVersionRecord::live(
                    source.node_id,
                    source.lsn,
                    source.payload_fingerprint,
                    self.live_count,
                )
            }
            (SearchVersionOperation::Suppress, None) => {
                if source.payload_fingerprint != search_suppress_fingerprint() {
                    return Err(Error::precondition(
                        "text v4 reconciled suppress fingerprint is not canonical",
                    ));
                }
                SearchVersionRecord::suppress(
                    source.node_id,
                    source.lsn,
                    source.payload_fingerprint,
                )
            }
            (SearchVersionOperation::Live { .. }, None) => {
                return Err(Error::precondition(
                    "text v4 reconciled live winner has no payload",
                ));
            }
            (SearchVersionOperation::Suppress, Some(_)) => {
                return Err(Error::precondition(
                    "text v4 reconciled suppress winner carries a live payload",
                ));
            }
        };

        self.last_node_id = Some(source.node_id);
        self.version_writer
            .as_mut()
            .ok_or_else(|| Error::invariant("text v4 version writer is absent"))?
            .push(output_record)?;
        let ordinal = self.live_count;
        if let Some(after) = &after {
            let doc_len = u32::try_from(after.tokens.len())
                .map_err(|_| Error::precondition("text v4 document length exceeds u32"))?;
            let doc_record = DocRecord {
                node_id: source.node_id,
                lsn: source.lsn,
                payload_fingerprint: source.payload_fingerprint,
                doc_len,
            };
            let encoded = encode_doc_record(doc_record);
            self.documents.write_all(&encoded)?;
            self.document_hasher.update(&encoded);
            for (position, term) in after.tokens.iter().enumerate() {
                self.push_term_kind(
                    term,
                    TermRecordKind::Occurrence {
                        doc: ordinal,
                        position: u32::try_from(position).map_err(|_| {
                            Error::precondition("text v4 token position exceeds u32")
                        })?,
                        doc_len,
                    },
                )?;
            }
            self.push_filters(ordinal, &after.filters)?;
            self.live_count = self
                .live_count
                .checked_add(1)
                .ok_or_else(|| Error::invariant("text v4 live count overflows"))?;
            self.final_total_len = self
                .final_total_len
                .checked_add(u64::from(doc_len))
                .ok_or_else(|| Error::invariant("text v4 final document length overflows"))?;
        } else {
            self.suppress_count = self
                .suppress_count
                .checked_add(1)
                .ok_or_else(|| Error::invariant("text v4 suppress count overflows"))?;
        }
        self.effective_count = self
            .effective_count
            .checked_add(1)
            .ok_or_else(|| Error::invariant("text v4 mutation count overflows"))?;
        self.min_lsn = self.min_lsn.min(source.lsn);
        self.max_lsn = self.max_lsn.max(source.lsn);
        self.observe_memory()
    }

    fn push_term_delta_inner(&mut self, term: String, delta_df: i64) -> Result<()> {
        if self.presorted {
            return Err(Error::precondition(
                "a presorted text v4 builder accepts only merged winners and postings",
            ));
        }
        if !matches!(self.mode, ExternalBuildMode::Reconciled(_)) {
            return Err(Error::precondition(
                "push_term_delta requires a reconciled text v4 DeltaRun builder",
            ));
        }
        if term.is_empty() || term.starts_with(FILTER_KEY_PREFIX) {
            return Err(Error::precondition(
                "text v4 reconciled term statistic has an invalid term",
            ));
        }
        if self
            .last_term_delta
            .as_ref()
            .is_some_and(|previous| previous >= &term)
        {
            return Err(Error::precondition(
                "text v4 reconciled term statistics must be strictly increasing",
            ));
        }
        self.push_record(TermRecord::explicit_df(term.clone(), delta_df))?;
        self.last_term_delta = Some(term);
        self.observe_memory()
    }

    fn preflight_text(&mut self, mutation: &TextV4Mutation) -> Result<()> {
        let raw = mutation
            .before
            .as_ref()
            .map(|payload| payload.text.len())
            .unwrap_or(0)
            .checked_add(
                mutation
                    .after
                    .as_ref()
                    .map(|payload| payload.text.len())
                    .unwrap_or(0),
            )
            .ok_or_else(|| Error::precondition("text v4 mutation text length overflows"))?;
        self.observe_record_text(mutation.node_id, raw);
        Ok(())
    }

    /// Account one document's tokenization workspace.
    ///
    /// Shared tokenization can allocate one String header per emitted token;
    /// 64x input bytes is a conservative estimate for Latin/CJK expansion.
    /// The sort buffer stays bounded whatever the document size (it spills),
    /// so the only unbounded part is this transient, which is proportional to
    /// a document the write path has already accepted and holds in memory.
    /// Refusing it here would fail every later flush of the namespace (the
    /// document never leaves the memtable), so an oversized document is
    /// indexed and reported instead of rejected.
    fn observe_record_text(&mut self, node_id: [u8; 16], text_bytes: usize) {
        let estimate = text_bytes.saturating_mul(64);
        if estimate <= self.config.sort_budget() {
            return;
        }
        self.metrics.oversized_records = self.metrics.oversized_records.saturating_add(1);
        if self.metrics.oversized_records == 1 {
            tracing::warn!(
                index = %self.state.index_name,
                node_id = %uuid::Uuid::from_bytes(node_id),
                text_bytes,
                estimated_workspace_bytes = estimate,
                per_record_workspace_bytes = self.config.sort_budget(),
                "text index document exceeds the per-record workspace; indexing it with a \
                 transient proportional to the document"
            );
        }
    }

    fn validate_filter_keys(&self, payload: Option<&super::PreparedPayload>) -> Result<()> {
        if payload.is_some_and(|payload| {
            payload.filters.keys().any(|property| {
                self.context
                    .complete_filter_properties
                    .binary_search(property)
                    .is_err()
            })
        }) {
            return Err(Error::precondition(
                "text v4 payload contains an unadvertised native-filter property",
            ));
        }
        Ok(())
    }

    fn push_record(&mut self, record: TermRecord) -> Result<()> {
        self.push_term_kind(&record.term, record.kind)
    }

    /// Add one record to the sort buffer, spilling it first when the record
    /// would take it past the sort budget. 3.8 W3: the buffer stores each
    /// distinct term once with its records' bodies (an in-memory inversion)
    /// instead of one `TermRecord` with its own `String` per term
    /// occurrence; a spill writes exactly the records, in exactly the order,
    /// that sorting them one by one did.
    fn push_term_kind(&mut self, term: &str, kind: TermRecordKind) -> Result<()> {
        crate::background::pace();
        let record_bytes = size_of::<TermRecord>()
            .checked_add(term.len())
            .ok_or_else(|| Error::invariant("text v4 record accounting overflows"))?;
        if record_bytes > self.config.block_budget() {
            return Err(Error::precondition(format!(
                "one text v4 sort record requires {record_bytes} bytes, above the per-record budget"
            )));
        }
        if self.buffer.projected_bytes(term) > self.config.sort_budget() {
            self.flush_records()?;
        }
        self.buffer.push(term, kind);
        self.sort_buffer_bytes = self.buffer.bytes();
        self.observe_memory()
    }

    fn push_filters(
        &mut self,
        ordinal: u64,
        values: &BTreeMap<String, SearchFilterValue>,
    ) -> Result<()> {
        for (property, value) in values {
            self.push_record(TermRecord::filter(
                filter_sort_key(property, value)?,
                ordinal,
            ))?;
        }
        self.observe_memory()
    }

    fn observe_memory(&mut self) -> Result<()> {
        self.metrics.observe_push(self.sort_buffer_bytes);
        self.metrics.peak_logical_memory_bytes = self.metrics.peak_logical_memory_bytes.max(
            self.sort_buffer_bytes.saturating_add(
                self.last_term_delta
                    .as_ref()
                    .map(|term| term.capacity())
                    .unwrap_or(0),
            ),
        );
        if self.metrics.peak_logical_memory_bytes > self.config.memory_budget_bytes {
            return Err(Error::invariant(
                "text v4 external logical memory exceeded configured budget",
            ));
        }
        Ok(())
    }

    fn flush_records(&mut self) -> Result<()> {
        if self.buffer.is_empty() {
            return Ok(());
        }
        let buffer = std::mem::take(&mut self.buffer);
        self.sort_buffer_bytes = 0;
        let mut writer = RunWriter::new(&self.spool)?;
        buffer.write_sorted(&mut writer)?;
        let run = writer.finish()?;
        self.metrics.initial_run_count = self.metrics.initial_run_count.saturating_add(1);
        self.metrics.initial_run_bytes = self.metrics.initial_run_bytes.saturating_add(run.len);
        self.metrics.spool_bytes_written = self.metrics.spool_bytes_written.saturating_add(run.len);
        self.push_run(run)
    }

    /// Queue a spilled run for the final merge. Only when the pending runs
    /// reach a multiple of the fan-in are the smallest folded right away, which
    /// bounds the spool files held open while ingesting.
    fn push_run(&mut self, run: RunFile) -> Result<()> {
        self.runs.push(run);
        if self.runs.len() >= self.config.merge_budget().max_pending_runs() {
            self.merge_smallest_runs()?;
        }
        Ok(())
    }

    /// Fold the smallest runs into intermediate runs until the rest fit one
    /// final merge. Runs within the fan-in are left untouched.
    fn reduce_runs(&mut self) -> Result<()> {
        while self.merge_smallest_runs()? {}
        Ok(())
    }

    /// One intermediate merge pass, when the pending runs exceed the fan-in.
    fn merge_smallest_runs(&mut self) -> Result<bool> {
        let budget = self.config.merge_budget();
        let Some(group) = budget.next_group(self.runs.len()) else {
            return Ok(false);
        };
        let runs = take_smallest(&mut self.runs, group, |run| run.len);
        self.metrics
            .observe_finish(merge_reader_bytes(budget, runs.len()).saturating_add(IO_BUFFER_BYTES));
        let mut merge = open_run_merge(runs, self.config.block_budget(), budget)?;
        let mut output = RunWriter::new(&self.spool)?;
        while let Some(record) = merge.next()? {
            output.push(record)?;
        }
        drop(merge);
        let run = output.finish()?;
        self.metrics.run_merge_count = self.metrics.run_merge_count.saturating_add(1);
        self.metrics.spool_bytes_written = self.metrics.spool_bytes_written.saturating_add(run.len);
        self.runs.push(run);
        Ok(true)
    }

    /// Open the final merge over every pending run, with its reader bytes.
    fn open_final_merge(&mut self) -> Result<Option<(KWayMerge<RunReader>, usize)>> {
        self.reduce_runs()?;
        if self.runs.is_empty() {
            return Ok(None);
        }
        let budget = self.config.merge_budget();
        let runs = std::mem::take(&mut self.runs);
        let reader_bytes = merge_reader_bytes(budget, runs.len());
        let merge = open_run_merge(runs, self.config.block_budget(), budget)?;
        Ok(Some((merge, reader_bytes)))
    }

    fn validate_reconciled_stats(&self) -> Result<()> {
        let ExternalBuildMode::Reconciled(stats) = self.mode else {
            return Ok(());
        };
        let doc_delta = i128::from(stats.doc_count_delta);
        let minimum_doc_delta = -i128::from(self.suppress_count);
        let maximum_doc_delta = i128::from(self.live_count);
        if doc_delta < minimum_doc_delta || doc_delta > maximum_doc_delta {
            return Err(Error::precondition(format!(
                "text v4 reconciled document delta {} leaves feasible [{minimum_doc_delta}, \
                 {maximum_doc_delta}] bounds for {} live and {} suppress winners",
                stats.doc_count_delta, self.live_count, self.suppress_count
            )));
        }
        if i128::from(stats.total_len_delta) > i128::from(self.final_total_len) {
            return Err(Error::precondition(format!(
                "text v4 reconciled total-length delta {} exceeds final live length {}",
                stats.total_len_delta, self.final_total_len
            )));
        }
        Ok(())
    }
}

impl TextV4ExternalBuilder {
    pub fn finish(self) -> Result<Option<TextV4ExternalArtifact>> {
        if self.presorted {
            return Err(Error::precondition(
                "a presorted text v4 builder must finish with finish_presorted",
            ));
        }
        self.finish_inner(None)
    }

    /// Finish a presorted build: `feed` streams the merged native-filter
    /// postings, then every term with its postings, in sort order.
    pub(super) fn finish_presorted(
        self,
        feed: &mut MergeFeed<'_>,
    ) -> Result<Option<TextV4ExternalArtifact>> {
        if !self.presorted {
            return Err(Error::precondition(
                "finish_presorted requires a presorted text v4 builder",
            ));
        }
        self.finish_inner(Some(feed))
    }

    fn finish_inner(
        mut self,
        feed: Option<&mut MergeFeed<'_>>,
    ) -> Result<Option<TextV4ExternalArtifact>> {
        if self.poisoned {
            return Err(Error::precondition(
                "cannot finish a poisoned text v4 external builder",
            ));
        }
        if self.effective_count == 0 {
            return Ok(None);
        }
        self.validate_reconciled_stats()?;
        self.flush_records()?;
        let mut final_merge = self.open_final_merge()?;
        let final_merge_bytes = final_merge.as_ref().map_or(0, |(_, bytes)| *bytes);

        let version_writer = self
            .version_writer
            .take()
            .ok_or_else(|| Error::invariant("text v4 version writer is absent"))?;
        let (mut version_file, mut version_table) = version_writer.finish()?;
        version_file.rewind()?;

        let mut output = self.spool.create()?;
        output.write_all(MAGIC_V4)?;
        let copied = std::io::copy(&mut version_file, &mut output)?;
        if copied != version_table.len {
            return Err(Error::invariant(
                "text v4 external version spool length changed",
            ));
        }
        version_table.offset = MAGIC_V4.len() as u64;

        self.documents.flush()?;
        let document_len = self
            .live_count
            .checked_mul(super::DOC_RECORD_LEN)
            .ok_or_else(|| Error::invariant("text v4 document table length overflows"))?;
        if self.documents.metadata()?.len() != document_len {
            return Err(Error::invariant(
                "text v4 external document spool length changed",
            ));
        }
        self.documents.rewind()?;
        let doc_offset = output.stream_position()?;
        let copied = std::io::copy(&mut self.documents, &mut output)?;
        if copied != document_len {
            return Err(Error::invariant(
                "text v4 external document copy length changed",
            ));
        }
        let doc_table = DocTableRef {
            offset: doc_offset,
            len: document_len,
            row_count: self.live_count,
            content_xxh3: non_zero_digest(self.document_hasher),
        };

        let postings_start = output.stream_position()?;
        let term_spool = self.spool.create()?;
        let filter_spool = self.spool.create()?;
        let mut assembler = ExternalAssembler::new(
            &mut output,
            term_spool,
            filter_spool,
            self.live_count,
            self.effective_count,
            matches!(self.mode, ExternalBuildMode::Reconciled(_)),
            self.config.wire,
            self.config.block_budget(),
            self.config.directory_budget(),
            self.config.max_filter_distinct_per_property,
        )?;
        assembler.df_from_postings =
            self.presorted && matches!(self.mode, ExternalBuildMode::Derived);
        if let Some((merge, _)) = final_merge.as_mut() {
            assembler.consume(merge)?;
        }
        drop(final_merge);
        if let Some(feed) = feed {
            feed(&mut MergeSink {
                assembler: &mut assembler,
            })?;
            assembler.finish_filter()?;
            assembler.finish_term()?;
        }
        let assembly = assembler.finish()?;
        self.metrics.max_posting_block_bytes = assembly.max_posting_block_bytes;
        self.metrics.spool_bytes_written = self
            .metrics
            .spool_bytes_written
            .saturating_add(assembly.term_spool_bytes);
        self.metrics.filter_spool_bytes = assembly.filter_spool_bytes;
        self.metrics.filter_value_count = assembly.filter_entries.len() as u64;
        self.metrics.max_filter_bytes = assembly.max_filter_bytes;
        self.metrics.max_directory_bytes = assembly.filter_directory_bytes;
        self.metrics.observe_finish(
            assembly
                .max_filter_bytes
                .saturating_add(assembly.filter_directory_bytes),
        );
        self.metrics.spool_bytes_written = self
            .metrics
            .spool_bytes_written
            .saturating_add(assembly.filter_spool_bytes);
        self.metrics.observe_finish(
            assembly
                .filter_directory_bytes
                .saturating_add(assembly.max_posting_block_bytes.saturating_mul(3))
                .saturating_add(self.config.block_budget())
                .saturating_add(final_merge_bytes),
        );
        let postings_end = output.stream_position()?;
        if postings_start != assembly.postings_start || postings_end != assembly.postings_end {
            return Err(Error::invariant(
                "text v4 external postings region position drifted",
            ));
        }
        let postings_region = RegionRef {
            offset: postings_start,
            len: postings_end
                .checked_sub(postings_start)
                .ok_or_else(|| Error::invariant("text v4 postings region underflows"))?,
            block_count: assembly.posting_block_count,
            metadata_xxh3: assembly.postings_metadata_xxh3,
        };

        let (dictionary, max_dictionary_block_bytes, dictionary_directory_bytes) =
            emit_dictionary_blocks(
                &mut output,
                assembly.term_spool,
                assembly.term_count,
                self.config.wire,
                self.config.block_budget(),
                self.config.directory_budget(),
            )?;
        self.metrics.max_dictionary_block_bytes = max_dictionary_block_bytes;
        self.metrics.max_directory_bytes = self.metrics.max_directory_bytes.max(
            assembly
                .filter_directory_bytes
                .saturating_add(dictionary_directory_bytes),
        );
        self.metrics.observe_finish(
            assembly
                .filter_directory_bytes
                .saturating_add(dictionary_directory_bytes)
                .saturating_add(max_dictionary_block_bytes.saturating_mul(3)),
        );

        let emitted_filter_properties = self
            .context
            .complete_filter_properties
            .iter()
            .filter(|property| !assembly.omitted_filter_properties.contains(*property))
            .cloned()
            .collect::<Vec<_>>();
        self.metrics.omitted_filter_properties = assembly.omitted_filter_properties.len() as u64;
        let (filters, max_filter_emit_bytes, filter_output_directory_bytes) = emit_filter_blocks(
            &mut output,
            assembly.filter_spool,
            assembly.filter_entries,
            &emitted_filter_properties,
            self.live_count,
            &self.config,
        )?;
        self.metrics.max_filter_bytes = self.metrics.max_filter_bytes.max(max_filter_emit_bytes);
        self.metrics.max_directory_bytes = self
            .metrics
            .max_directory_bytes
            .max(dictionary_directory_bytes.saturating_add(filter_output_directory_bytes));
        self.metrics.observe_finish(
            assembly
                .filter_directory_bytes
                .saturating_add(dictionary_directory_bytes)
                .saturating_add(filter_output_directory_bytes)
                .saturating_add(max_filter_emit_bytes.saturating_mul(3)),
        );
        let content_xxh3 = content_digest(
            &version_table,
            self.delta_docs,
            self.delta_total_len,
            &doc_table,
            &postings_region,
            &dictionary,
            &filters,
        )?;
        let stats = text_segment_stats(self.role, self.delta_docs, self.delta_total_len)?;
        let segment = SearchSegmentRef {
            sst_id: self.context.sst_id,
            role: self.role,
            format: SearchSegmentFormat::TextV4,
            payload: SearchSegmentPayload::Complete,
            event_ranges: self.context.event_ranges,
            min_lsn: self.min_lsn,
            max_lsn: self.max_lsn,
            mutation_count: self.effective_count,
            live_payload_count: self.live_count,
            suppress_count: self.suppress_count,
            content_xxh3,
            complete_filter_properties: emitted_filter_properties,
            stats,
            equal_lsn_conflict_count: 0,
        };
        let binding = SearchSegmentWireBinding::new(&self.state, &segment, version_table.clone())?;
        let footer = Footer {
            footer_version: FOOTER_VERSION,
            binding,
            delta_docs: self.delta_docs,
            delta_total_len: self.delta_total_len,
            doc_table,
            postings_region,
            dictionary,
            filters,
        };
        let footer_wire_len = bincode_options(MAX_FOOTER_BYTES)
            .serialized_size(&footer)
            .map_err(|error| Error::precondition(format!("text v4 footer size failed: {error}")))?;
        if footer_wire_len > self.config.block_budget() as u64 {
            return Err(Error::precondition(format!(
                "text v4 footer requires {footer_wire_len} bytes, above the configured footer workspace"
            )));
        }
        let footer_bytes = serialize_bounded(&footer, MAX_FOOTER_BYTES, "text v4 footer")?;
        self.metrics.observe_finish(
            self.metrics
                .max_directory_bytes
                .saturating_add(footer_bytes.len()),
        );
        let footer_offset = output.stream_position()?;
        output.write_all(&footer_bytes)?;
        output.write_all(TRAILER_MAGIC)?;
        output.write_all(&(footer_bytes.len() as u64).to_le_bytes())?;
        output.write_all(&crc32fast::hash(&footer_bytes).to_le_bytes())?;
        output.flush()?;
        output.sync_data()?;
        let len = output.stream_position()?;
        if len
            != footer_offset
                .checked_add(footer_bytes.len() as u64)
                .and_then(|offset| offset.checked_add(TRAILER_LEN as u64))
                .ok_or_else(|| Error::invariant("text v4 external object length overflows"))?
            || output.metadata()?.len() != len
        {
            return Err(Error::invariant("text v4 external artifact length changed"));
        }
        if self.metrics.peak_logical_memory_bytes > self.config.memory_budget_bytes {
            return Err(Error::invariant(
                "text v4 external peak accounting exceeds configured budget",
            ));
        }
        output.rewind()?;
        let dictionary_block_count = u32::try_from(footer.dictionary.len())
            .map_err(|_| Error::invariant("text v4 dictionary block count exceeds u32"))?;
        Ok(Some(TextV4ExternalArtifact {
            file: output,
            len,
            output: TextV4BuildOutput {
                segment,
                object_len: len,
                dictionary_block_count,
                version_table,
            },
            metrics: self.metrics,
        }))
    }
}

fn filter_sort_key(property: &str, value: &SearchFilterValue) -> Result<String> {
    let encoded = serialize_bounded(
        &(property, value),
        MAX_RAW_BLOCK_BYTES,
        "text v4 filter sort key",
    )?;
    let capacity = FILTER_KEY_PREFIX
        .len()
        .checked_add(
            encoded
                .len()
                .checked_mul(2)
                .ok_or_else(|| Error::precondition("text v4 filter sort key length overflows"))?,
        )
        .ok_or_else(|| Error::precondition("text v4 filter sort key length overflows"))?;
    let mut key = String::with_capacity(capacity);
    key.push_str(FILTER_KEY_PREFIX);
    const HEX: &[u8; 16] = b"0123456789abcdef";
    for byte in encoded {
        key.push(HEX[(byte >> 4) as usize] as char);
        key.push(HEX[(byte & 0x0f) as usize] as char);
    }
    Ok(key)
}

fn decode_filter_sort_key(key: &str) -> Result<(String, SearchFilterValue)> {
    let hex = key
        .strip_prefix(FILTER_KEY_PREFIX)
        .ok_or_else(|| Error::invariant("text v4 filter sort key prefix is invalid"))?;
    if hex.len() % 2 != 0 {
        return Err(Error::invariant(
            "text v4 filter sort key has odd hexadecimal length",
        ));
    }
    let mut encoded = Vec::with_capacity(hex.len() / 2);
    for pair in hex.as_bytes().as_chunks::<2>().0 {
        let high = decode_hex_nibble(pair[0])?;
        let low = decode_hex_nibble(pair[1])?;
        encoded.push(high << 4 | low);
    }
    let decoded: (String, SearchFilterValue) =
        super::deserialize_bounded(&encoded, MAX_RAW_BLOCK_BYTES, "text v4 filter sort key")?;
    if decoded.0.is_empty() || filter_sort_key(&decoded.0, &decoded.1)? != key {
        return Err(Error::invariant("text v4 filter sort key is not canonical"));
    }
    Ok(decoded)
}

fn decode_hex_nibble(byte: u8) -> Result<u8> {
    match byte {
        b'0'..=b'9' => Ok(byte - b'0'),
        b'a'..=b'f' => Ok(byte - b'a' + 10),
        _ => Err(Error::invariant(
            "text v4 filter sort key is not lowercase hexadecimal",
        )),
    }
}

#[derive(Debug, Clone, Eq, PartialEq)]
enum TermRecordKind {
    Filter {
        ordinal: u64,
    },
    Df {
        event: u64,
        delta: i8,
    },
    ExplicitDf {
        delta: i64,
    },
    Occurrence {
        doc: u64,
        position: u32,
        doc_len: u32,
    },
}

/// The distinct terms of one document (their order does not matter: the
/// sort buffer orders every record at a spill).
fn unique_terms(tokens: &[String]) -> Vec<&str> {
    let mut terms = tokens.iter().map(String::as_str).collect::<Vec<_>>();
    terms.sort_unstable();
    terms.dedup();
    terms
}

/// Hasher of [`TermBuffer::terms`]: xxh3 of the term with a seed drawn per
/// buffer, so documents cannot be written to collide.
#[derive(Clone, Copy)]
struct TermHashBuilder(u64);

impl Default for TermHashBuilder {
    fn default() -> Self {
        use std::hash::{BuildHasher, Hasher};
        let mut seed = std::collections::hash_map::RandomState::new().build_hasher();
        seed.write_u64(0x5445_524d_4255_4646);
        Self(seed.finish())
    }
}

impl std::hash::BuildHasher for TermHashBuilder {
    type Hasher = TermHasher;

    fn build_hasher(&self) -> TermHasher {
        TermHasher(self.0)
    }
}

struct TermHasher(u64);

impl std::hash::Hasher for TermHasher {
    fn finish(&self) -> u64 {
        self.0
    }

    fn write(&mut self, bytes: &[u8]) {
        self.0 = xxhash_rust::xxh3::xxh3_64_with_seed(bytes, self.0);
    }

    fn write_u8(&mut self, byte: u8) {
        self.0 = (self.0 ^ u64::from(byte)).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    }
}

/// The external sort's in-memory buffer (3.8 W3): every distinct term once,
/// with the bodies of its records in arrival order.
#[derive(Default)]
struct TermBuffer {
    terms: std::collections::HashMap<String, u32, TermHashBuilder>,
    kinds: Vec<Vec<TermRecordKind>>,
    /// Capacity of the term strings.
    term_bytes: usize,
    /// Capacity of the per-term record vectors, in records.
    kind_slots: usize,
}

/// Accounted bytes of one entry of [`TermBuffer::terms`]: its key and value
/// plus hash-table control and load-factor slack.
const TERM_ENTRY_BYTES: usize = size_of::<String>() + size_of::<u32>() + 8;

impl TermBuffer {
    fn is_empty(&self) -> bool {
        self.kinds.is_empty()
    }

    /// Logical bytes the buffer holds now (capacities, not lengths).
    fn bytes(&self) -> usize {
        self.terms
            .capacity()
            .saturating_mul(TERM_ENTRY_BYTES)
            .saturating_add(self.term_bytes)
            .saturating_add(
                self.kinds
                    .capacity()
                    .saturating_mul(size_of::<Vec<TermRecordKind>>()),
            )
            .saturating_add(self.kind_slots.saturating_mul(size_of::<TermRecordKind>()))
    }

    /// [`Self::bytes`] after a push of `term`, counting the growth it may
    /// cause (both tables of a rehash, the doubled record vector).
    fn projected_bytes(&self, term: &str) -> usize {
        let growth = match self.terms.get(term) {
            Some(&slot) => {
                let kinds = &self.kinds[slot as usize];
                if kinds.len() == kinds.capacity() {
                    kinds.capacity().max(1) * size_of::<TermRecordKind>()
                } else {
                    0
                }
            }
            None => {
                let mut growth = term
                    .len()
                    .saturating_add(size_of::<TermRecordKind>())
                    .saturating_add(size_of::<Vec<TermRecordKind>>());
                if self.terms.len() == self.terms.capacity() {
                    growth = growth.saturating_add(
                        self.terms
                            .capacity()
                            .max(16)
                            .saturating_mul(4)
                            .saturating_mul(TERM_ENTRY_BYTES),
                    );
                }
                if self.kinds.len() == self.kinds.capacity() {
                    growth = growth.saturating_add(
                        self.kinds
                            .capacity()
                            .max(16)
                            .saturating_mul(2)
                            .saturating_mul(size_of::<Vec<TermRecordKind>>()),
                    );
                }
                growth
            }
        };
        self.bytes().saturating_add(growth)
    }

    fn push(&mut self, term: &str, kind: TermRecordKind) {
        if let Some(&slot) = self.terms.get(term) {
            let kinds = &mut self.kinds[slot as usize];
            let before = kinds.capacity();
            kinds.push(kind);
            self.kind_slots = self.kind_slots + kinds.capacity() - before;
            return;
        }
        let slot = u32::try_from(self.kinds.len()).expect("a sort buffer holds < 2^32 terms");
        let owned = term.to_owned();
        self.term_bytes = self.term_bytes.saturating_add(owned.capacity());
        self.terms.insert(owned, slot);
        let kinds = vec![kind];
        self.kind_slots = self.kind_slots.saturating_add(kinds.capacity());
        self.kinds.push(kinds);
    }

    /// Write every record to `writer` in [`TermRecord`] order, failing on a
    /// repeated record as the one-by-one sort did.
    fn write_sorted(self, writer: &mut RunWriter) -> Result<()> {
        let Self {
            terms, mut kinds, ..
        } = self;
        let mut order = terms.into_iter().collect::<Vec<_>>();
        order.sort_unstable_by(|left, right| left.0.cmp(&right.0));
        for (term, slot) in order {
            let kinds = std::mem::take(&mut kinds[slot as usize]);
            let mut kinds = kinds;
            sort_record_kinds(&mut kinds);
            if kinds.windows(2).any(|pair| pair[0] == pair[1]) {
                return Err(Error::invariant(
                    "text v4 external sort contains duplicate records",
                ));
            }
            for kind in &kinds {
                writer.push_parts(&term, kind)?;
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Eq, PartialEq)]
struct TermRecord {
    term: String,
    kind: TermRecordKind,
}

impl TermRecord {
    fn filter(term: String, ordinal: u64) -> Self {
        Self {
            term,
            kind: TermRecordKind::Filter { ordinal },
        }
    }

    fn explicit_df(term: String, delta: i64) -> Self {
        Self {
            term,
            kind: TermRecordKind::ExplicitDf { delta },
        }
    }

    #[cfg(test)]
    fn occurrence(term: String, doc: u64, position: u32, doc_len: u32) -> Self {
        Self {
            term,
            kind: TermRecordKind::Occurrence {
                doc,
                position,
                doc_len,
            },
        }
    }
}

impl MergeRecord for TermRecord {
    fn same_key(&self, other: &Self) -> bool {
        self == other
    }
}

impl Ord for TermRecord {
    fn cmp(&self, other: &Self) -> Ordering {
        self.term
            .cmp(&other.term)
            .then_with(|| cmp_record_kind(&self.kind, &other.kind))
    }
}

/// Rank of a record's kind in [`cmp_record_kind`]: records of a lower rank
/// sort first whatever their fields.
fn record_kind_rank(kind: &TermRecordKind) -> usize {
    match kind {
        TermRecordKind::Filter { .. } => 0,
        TermRecordKind::Df { .. } => 1,
        TermRecordKind::ExplicitDf { .. } => 2,
        TermRecordKind::Occurrence { .. } => 3,
    }
}

/// Sort one term's records into [`cmp_record_kind`] order. A document's
/// df event and its occurrences arrive interleaved, each kind in order (by
/// event, by document and position), so a stable split by kind usually
/// leaves nothing to sort.
fn sort_record_kinds(kinds: &mut Vec<TermRecordKind>) {
    let ordered = |slice: &[TermRecordKind]| {
        slice.is_sorted_by(|left, right| cmp_record_kind(left, right).is_le())
    };
    if ordered(kinds) {
        return;
    }
    let mut split: [Vec<TermRecordKind>; 4] = Default::default();
    for kind in kinds.drain(..) {
        split[record_kind_rank(&kind)].push(kind);
    }
    for mut part in split {
        if !ordered(&part) {
            part.sort_unstable_by(cmp_record_kind);
        }
        kinds.append(&mut part);
    }
}

/// The order of two records of one term.
fn cmp_record_kind(left: &TermRecordKind, right: &TermRecordKind) -> Ordering {
    match (left, right) {
        (
            TermRecordKind::Filter {
                ordinal: left_ordinal,
            },
            TermRecordKind::Filter {
                ordinal: right_ordinal,
            },
        ) => left_ordinal.cmp(right_ordinal),
        (TermRecordKind::Filter { .. }, _) => Ordering::Less,
        (_, TermRecordKind::Filter { .. }) => Ordering::Greater,
        (
            TermRecordKind::Df {
                event: left_event,
                delta: left_delta,
            },
            TermRecordKind::Df {
                event: right_event,
                delta: right_delta,
            },
        ) => left_event
            .cmp(right_event)
            .then_with(|| left_delta.cmp(right_delta)),
        (
            TermRecordKind::ExplicitDf { delta: left },
            TermRecordKind::ExplicitDf { delta: right },
        ) => left.cmp(right),
        (TermRecordKind::Df { .. }, TermRecordKind::ExplicitDf { .. }) => Ordering::Less,
        (TermRecordKind::ExplicitDf { .. }, TermRecordKind::Df { .. }) => Ordering::Greater,
        (
            TermRecordKind::Df { .. } | TermRecordKind::ExplicitDf { .. },
            TermRecordKind::Occurrence { .. },
        ) => Ordering::Less,
        (
            TermRecordKind::Occurrence { .. },
            TermRecordKind::Df { .. } | TermRecordKind::ExplicitDf { .. },
        ) => Ordering::Greater,
        (
            TermRecordKind::Occurrence {
                doc: left_doc,
                position: left_position,
                doc_len: left_len,
            },
            TermRecordKind::Occurrence {
                doc: right_doc,
                position: right_position,
                doc_len: right_len,
            },
        ) => left_doc
            .cmp(right_doc)
            .then_with(|| left_position.cmp(right_position))
            .then_with(|| left_len.cmp(right_len)),
    }
}

impl PartialOrd for TermRecord {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

#[derive(Debug, Clone)]
struct SpoolFactory {
    directory: Option<PathBuf>,
}

impl SpoolFactory {
    fn new(directory: Option<PathBuf>) -> Self {
        Self { directory }
    }

    fn create(&self) -> Result<File> {
        let directory = self
            .directory
            .clone()
            .or_else(crate::sst::paged_index::default_spool_dir);
        if let Some(directory) = directory {
            return tempfile::tempfile_in(directory).map_err(Error::from);
        }
        #[cfg(unix)]
        {
            if let Ok(file) = tempfile::tempfile_in("/var/tmp") {
                return Ok(file);
            }
        }
        tempfile::tempfile().map_err(Error::from)
    }
}

fn validate_spool_directory(directory: &Path) -> Result<()> {
    let metadata = std::fs::metadata(directory).map_err(|error| {
        Error::precondition(format!(
            "text v4 spool directory {} is inaccessible: {error}",
            directory.display()
        ))
    })?;
    if !metadata.is_dir() {
        return Err(Error::precondition(format!(
            "text v4 spool path {} is not a directory",
            directory.display()
        )));
    }
    Ok(())
}

/// One sorted run: a local spool file, a durable checkpoint chunk, or both
/// (a checkpointed run whose local copy is kept).
#[derive(Debug)]
struct RunFile {
    file: Option<File>,
    remote: Option<RemoteRun>,
    len: u64,
    /// xxh3 of the run's payload (the bytes after the header), the identity
    /// a checkpoint records and a remote read verifies.
    payload_xxh3: u64,
}

struct RunWriter {
    writer: BufWriter<File>,
    count: u64,
    payload_len: u64,
    payload_crc: crc32fast::Hasher,
    payload_xxh3: Xxh3,
}

impl RunWriter {
    fn new(spool: &SpoolFactory) -> Result<Self> {
        let mut file = spool.create()?;
        file.write_all(&[0; RUN_HEADER_LEN as usize])?;
        Ok(Self {
            writer: BufWriter::with_capacity(IO_BUFFER_BYTES, file),
            count: 0,
            payload_len: 0,
            payload_crc: crc32fast::Hasher::new(),
            payload_xxh3: Xxh3::new(),
        })
    }

    fn push(&mut self, record: &TermRecord) -> Result<()> {
        self.push_parts(&record.term, &record.kind)
    }

    fn push_parts(&mut self, term: &str, kind: &TermRecordKind) -> Result<()> {
        crate::background::pace();
        let term_len = u32::try_from(term.len())
            .map_err(|_| Error::precondition("text v4 run term exceeds u32"))?;
        // 3.8 W3: one record is one write and one checksum update over the
        // same bytes (3.7 made six of each per term occurrence); the run
        // bytes are unchanged.
        let (tag, primary, secondary, tertiary, signed): (u8, u64, u32, u32, u8) = match *kind {
            TermRecordKind::Filter { ordinal } => (3, ordinal, 0, 0, 0),
            TermRecordKind::Df { event, delta } => (1, event, 0, 0, delta.to_le_bytes()[0]),
            TermRecordKind::ExplicitDf { delta } => {
                (4, u64::from_le_bytes(delta.to_le_bytes()), 0, 0, 0)
            }
            TermRecordKind::Occurrence {
                doc,
                position,
                doc_len,
            } => (2, doc, position, doc_len, 0),
        };
        let mut fixed = [0u8; RECORD_FIXED_BYTES];
        fixed[0] = tag;
        fixed[1..9].copy_from_slice(&primary.to_le_bytes());
        fixed[9..13].copy_from_slice(&secondary.to_le_bytes());
        fixed[13..17].copy_from_slice(&tertiary.to_le_bytes());
        fixed[17] = signed;
        let total = 4 + term.len() + RECORD_FIXED_BYTES;
        if total <= RECORD_SCRATCH_BYTES {
            let mut scratch = [0u8; RECORD_SCRATCH_BYTES];
            scratch[..4].copy_from_slice(&term_len.to_le_bytes());
            scratch[4..4 + term.len()].copy_from_slice(term.as_bytes());
            scratch[4 + term.len()..total].copy_from_slice(&fixed);
            self.write_payload(&scratch[..total])?;
        } else {
            self.write_payload(&term_len.to_le_bytes())?;
            self.write_payload(term.as_bytes())?;
            self.write_payload(&fixed)?;
        }
        self.count = self
            .count
            .checked_add(1)
            .ok_or_else(|| Error::invariant("text v4 run count overflows"))?;
        Ok(())
    }

    fn write_payload(&mut self, bytes: &[u8]) -> Result<()> {
        self.writer.write_all(bytes)?;
        self.payload_crc.update(bytes);
        self.payload_xxh3.update(bytes);
        self.payload_len = self
            .payload_len
            .checked_add(bytes.len() as u64)
            .ok_or_else(|| Error::invariant("text v4 run length overflows"))?;
        Ok(())
    }

    fn finish(mut self) -> Result<RunFile> {
        self.writer.flush()?;
        let mut file = self
            .writer
            .into_inner()
            .map_err(|error| Error::Io(error.into_error()))?;
        let crc = self.payload_crc.finalize();
        file.rewind()?;
        file.write_all(RUN_MAGIC)?;
        file.write_all(&self.count.to_le_bytes())?;
        file.write_all(&self.payload_len.to_le_bytes())?;
        file.write_all(&crc.to_le_bytes())?;
        let len = RUN_HEADER_LEN
            .checked_add(self.payload_len)
            .ok_or_else(|| Error::invariant("text v4 run total length overflows"))?;
        if file.metadata()?.len() != len {
            return Err(Error::invariant("text v4 run file length mismatch"));
        }
        file.rewind()?;
        Ok(RunFile {
            file: Some(file),
            remote: None,
            len,
            payload_xxh3: self.payload_xxh3.digest(),
        })
    }
}

struct RunReader {
    reader: BufReader<Box<dyn Read + Send>>,
    expected_count: u64,
    expected_payload_len: u64,
    expected_crc: u32,
    read_count: u64,
    read_payload_len: u64,
    payload_crc: crc32fast::Hasher,
    /// A remote run also verifies the payload digest its checkpoint recorded.
    payload_xxh3: Option<(Xxh3, u64)>,
    record_budget: usize,
    verified: bool,
}

impl RunReader {
    fn open(run: RunFile, record_budget: usize, buffer_bytes: usize) -> Result<Self> {
        let RunFile {
            file,
            remote,
            len,
            payload_xxh3,
        } = run;
        let (mut source, digest, capacity): (Box<dyn Read + Send>, _, _) = match (file, remote) {
            (Some(mut file), _) => {
                file.rewind()?;
                if file.metadata()?.len() != len {
                    return Err(Error::invariant("text v4 run header length mismatch"));
                }
                (Box::new(file), None, buffer_bytes)
            }
            (None, Some(remote)) => {
                if remote.len != len {
                    return Err(Error::invariant(
                        "text v4 remote run length disagrees with its checkpoint",
                    ));
                }
                // The remote reader holds the read-ahead (two half windows);
                // the buffer in front of it only batches small reads.
                (
                    Box::new(remote.reader(buffer_bytes / 2)),
                    Some((Xxh3::new(), payload_xxh3)),
                    IO_BUFFER_BYTES.min(buffer_bytes),
                )
            }
            (None, None) => return Err(Error::invariant("text v4 run has no source")),
        };
        let mut magic = [0u8; 8];
        source.read_exact(&mut magic)?;
        if &magic != RUN_MAGIC {
            return Err(Error::invariant("text v4 run magic mismatch"));
        }
        let expected_count = read_u64_io(&mut source)?;
        let expected_payload_len = read_u64_io(&mut source)?;
        let expected_crc = read_u32_io(&mut source)?;
        let expected_len = RUN_HEADER_LEN
            .checked_add(expected_payload_len)
            .ok_or_else(|| Error::invariant("text v4 run length overflows"))?;
        if expected_len != len {
            return Err(Error::invariant("text v4 run header length mismatch"));
        }
        Ok(Self {
            reader: BufReader::with_capacity(capacity, source),
            expected_count,
            expected_payload_len,
            expected_crc,
            read_count: 0,
            read_payload_len: 0,
            payload_crc: crc32fast::Hasher::new(),
            payload_xxh3: digest,
            record_budget,
            verified: false,
        })
    }

    fn next(&mut self) -> Result<Option<TermRecord>> {
        crate::background::pace();
        if self.read_count == self.expected_count {
            self.verify_end()?;
            return Ok(None);
        }
        let term_len = self.read_payload_u32()? as usize;
        if term_len
            .saturating_add(size_of::<TermRecord>())
            .saturating_add(RECORD_FIXED_BYTES)
            > self.record_budget
        {
            return Err(Error::invariant(
                "text v4 run record exceeds configured build budget",
            ));
        }
        if term_len as u64
            > self
                .remaining_payload()
                .saturating_sub(RECORD_FIXED_BYTES as u64)
        {
            return Err(Error::invariant(
                "text v4 run term exceeds remaining payload",
            ));
        }
        let mut term = vec![0; term_len];
        self.read_payload_exact(&mut term)?;
        let term = String::from_utf8(term)
            .map_err(|_| Error::invariant("text v4 run term is not UTF-8"))?;
        // 3.8 W3: the fixed part of a record in one read and one checksum
        // update (3.7: five of each).
        let mut fixed = [0u8; RECORD_FIXED_BYTES];
        self.read_payload_exact(&mut fixed)?;
        let tag = fixed[0];
        let primary = u64::from_le_bytes(fixed[1..9].try_into().expect("8 bytes"));
        let secondary = u32::from_le_bytes(fixed[9..13].try_into().expect("4 bytes"));
        let tertiary = u32::from_le_bytes(fixed[13..17].try_into().expect("4 bytes"));
        let signed = fixed[17] as i8;
        let kind = match tag {
            3 if secondary == 0 && tertiary == 0 && signed == 0 => {
                TermRecordKind::Filter { ordinal: primary }
            }
            1 if secondary == 0 && tertiary == 0 && matches!(signed, -1 | 1) => {
                TermRecordKind::Df {
                    event: primary,
                    delta: signed,
                }
            }
            4 if secondary == 0 && tertiary == 0 && signed == 0 => TermRecordKind::ExplicitDf {
                delta: i64::from_le_bytes(primary.to_le_bytes()),
            },
            2 if signed == 0 && secondary < tertiary => TermRecordKind::Occurrence {
                doc: primary,
                position: secondary,
                doc_len: tertiary,
            },
            _ => return Err(Error::invariant("text v4 run record tag/body is invalid")),
        };
        self.read_count += 1;
        Ok(Some(TermRecord { term, kind }))
    }

    fn read_payload_u32(&mut self) -> Result<u32> {
        let mut bytes = [0; 4];
        self.read_payload_exact(&mut bytes)?;
        Ok(u32::from_le_bytes(bytes))
    }

    fn read_payload_exact(&mut self, bytes: &mut [u8]) -> Result<()> {
        if bytes.len() as u64 > self.remaining_payload() {
            return Err(Error::invariant("text v4 run record is truncated"));
        }
        self.reader.read_exact(bytes)?;
        self.payload_crc.update(bytes);
        if let Some((digest, _)) = self.payload_xxh3.as_mut() {
            digest.update(bytes);
        }
        self.read_payload_len += bytes.len() as u64;
        Ok(())
    }

    fn remaining_payload(&self) -> u64 {
        self.expected_payload_len - self.read_payload_len
    }

    fn verify_end(&mut self) -> Result<()> {
        if self.verified {
            return Ok(());
        }
        if self.read_payload_len != self.expected_payload_len {
            return Err(Error::invariant("text v4 run has trailing payload"));
        }
        let actual = std::mem::replace(&mut self.payload_crc, crc32fast::Hasher::new()).finalize();
        if actual != self.expected_crc {
            return Err(Error::invariant("text v4 run checksum mismatch"));
        }
        if let Some((digest, expected)) = self.payload_xxh3.take() {
            if digest.digest() != expected {
                return Err(Error::invariant(
                    "text v4 remote run digest disagrees with its checkpoint",
                ));
            }
        }
        self.verified = true;
        Ok(())
    }
}

impl SortedRunSource for RunReader {
    type Record = TermRecord;

    fn next_record(&mut self) -> Result<Option<TermRecord>> {
        self.next()
    }

    fn verified(&self) -> bool {
        self.verified
    }
}

static RUN_MERGE_MESSAGES: MergeMessages = MergeMessages {
    duplicate: "duplicate text v4 record encountered while merging",
    non_increasing: "text v4 run merge produced non-increasing records",
    unverified: "text v4 run merge ended before verifying every run",
};

/// Read-buffer bytes of a merge over `readers` runs.
fn merge_reader_bytes(budget: MergeBudget, readers: usize) -> usize {
    budget.reader_buffer_bytes(readers).saturating_mul(readers)
}

/// A k-way merge over `runs`; the caller keeps `runs.len()` within the
/// budget's fan-in.
fn open_run_merge(
    runs: Vec<RunFile>,
    record_budget: usize,
    budget: MergeBudget,
) -> Result<KWayMerge<RunReader>> {
    let buffer_bytes = budget.reader_buffer_bytes(runs.len());
    let readers = runs
        .into_iter()
        .map(|run| RunReader::open(run, record_budget, buffer_bytes))
        .collect::<Result<Vec<_>>>()?;
    KWayMerge::new(readers, &RUN_MERGE_MESSAGES)
}

/// The callback a presorted merge drives a [`MergeSink`] with.
pub(super) type MergeFeed<'f> = dyn for<'s, 'a> FnMut(&mut MergeSink<'s, 'a>) -> Result<()> + 'f;

/// Write side of a presorted build (see
/// [`TextV4ExternalBuilder::finish_presorted`]). Native-filter postings come
/// first, in sort-key order, then terms in lexical order.
pub(super) struct MergeSink<'s, 'a> {
    assembler: &'s mut ExternalAssembler<'a>,
}

impl MergeSink<'_, '_> {
    /// Sort key of one native-filter value; filter postings must be supplied
    /// in ascending key order, each key's ordinals strictly increasing.
    pub(super) fn filter_key(property: &str, value: &SearchFilterValue) -> Result<String> {
        filter_sort_key(property, value)
    }

    pub(super) fn filter(&mut self, key: &str, ordinal: u64) -> Result<()> {
        self.assembler.accept_filter(key, ordinal)
    }

    pub(super) fn term(&mut self, term: &str, explicit_df: Option<i64>) -> Result<()> {
        self.assembler.begin_term(term, explicit_df)
    }

    pub(super) fn posting(&mut self, doc: u64, doc_len: u32, positions: &[u32]) -> Result<()> {
        self.assembler.accept_posting(doc, doc_len, positions)
    }
}

struct ExternalAssembler<'a> {
    output: &'a mut File,
    term_spool: BufWriter<File>,
    term_spool_bytes: u64,
    term_count: u64,
    filter_spool: BufWriter<File>,
    filter_spool_bytes: u64,
    filter_entries: Vec<FilterSpoolEntry>,
    filter_directory_bytes: usize,
    max_filter_distinct_per_property: usize,
    directory_budget: usize,
    filter_property: Option<FilterPropertyProgress>,
    omitted_filter_properties: BTreeSet<String>,
    row_count: u64,
    mutation_count: u64,
    reconciled: bool,
    wire: TextV4BuildOptions,
    block_budget: usize,
    postings_start: u64,
    current_filter_key: Option<String>,
    current_filter_property: Option<String>,
    current_filter_value: Option<SearchFilterValue>,
    current_filter: Option<FilterAccumulator>,
    saw_term_records: bool,
    current_term: Option<String>,
    delta_df: i64,
    saw_explicit_df: bool,
    current_doc: Option<u64>,
    current_doc_len: u32,
    current_positions: Vec<u32>,
    posting_block: Vec<Posting>,
    posting_block_bytes: usize,
    term_blocks: Vec<PostingBlockRef>,
    term_block_bytes: usize,
    posting_block_count: u64,
    metadata_hasher: Xxh3,
    max_posting_block_bytes: usize,
    max_filter_bytes: usize,
    /// A presorted base: each term's absolute df is its live posting count.
    df_from_postings: bool,
}

struct ExternalAssembly {
    term_spool: File,
    term_spool_bytes: u64,
    term_count: u64,
    postings_start: u64,
    postings_end: u64,
    posting_block_count: u64,
    postings_metadata_xxh3: u64,
    max_posting_block_bytes: usize,
    filter_spool: File,
    filter_spool_bytes: u64,
    filter_entries: Vec<FilterSpoolEntry>,
    filter_directory_bytes: usize,
    max_filter_bytes: usize,
    omitted_filter_properties: BTreeSet<String>,
}

/// Directory progress of the native-filter property currently being
/// assembled. Filter sort keys group every value of one property together, so
/// one property can be withdrawn from the segment as a unit.
struct FilterPropertyProgress {
    property: String,
    first_entry: usize,
    directory_bytes_before: usize,
    distinct: usize,
}

#[derive(Debug)]
struct FilterSpoolEntry {
    property: String,
    value: SearchFilterValue,
    cardinality: u64,
    encoding: FilterPostingEncoding,
    offset: u64,
    len: u32,
    crc32: u32,
}

#[derive(Debug)]
struct FilterAccumulator {
    encoding: FilterPostingEncoding,
    raw: Vec<u8>,
    cardinality: u64,
    last_ordinal: Option<u64>,
}

impl FilterAccumulator {
    fn new() -> Self {
        Self {
            encoding: FilterPostingEncoding::SparseDeltaVarint,
            raw: Vec::new(),
            cardinality: 0,
            last_ordinal: None,
        }
    }

    fn push(&mut self, ordinal: u64, row_count: u64, block_budget: usize) -> Result<usize> {
        if ordinal >= row_count
            || self
                .last_ordinal
                .is_some_and(|previous| previous >= ordinal)
        {
            return Err(Error::invariant(
                "text v4 filter ordinals are not strictly increasing",
            ));
        }
        let mut peak = self.raw.capacity();
        match self.encoding {
            FilterPostingEncoding::SparseDeltaVarint => {
                let delta = self
                    .last_ordinal
                    .map_or(ordinal, |previous| ordinal - previous);
                let mut encoded_delta = Vec::with_capacity(10);
                encode_u64_varint(delta, &mut encoded_delta);
                let projected = self
                    .raw
                    .len()
                    .checked_add(encoded_delta.len())
                    .ok_or_else(|| Error::precondition("text v4 sparse filter size overflows"))?;
                let dense_len = bitmap_words(row_count)?
                    .checked_mul(size_of::<u64>())
                    .ok_or_else(|| Error::precondition("text v4 filter bitmap size overflows"))?;
                if projected >= dense_len || projected > block_budget {
                    if dense_len == 0 || dense_len > block_budget {
                        return Err(Error::precondition(format!(
                            "one text v4 filter posting exceeds the {block_budget}-byte block workspace"
                        )));
                    }
                    let mut dense = vec![0u8; dense_len];
                    let mut cursor = 0usize;
                    let mut previous = 0u64;
                    for index in 0..self.cardinality {
                        let delta = decode_u64_varint(&self.raw, &mut cursor)?;
                        let decoded = previous
                            .checked_add(delta)
                            .ok_or_else(|| Error::invariant("text v4 filter ordinal overflows"))?;
                        if index > 0 && delta == 0 {
                            return Err(Error::invariant(
                                "text v4 sparse filter ordinals are duplicated",
                            ));
                        }
                        set_dense_filter_bit(&mut dense, decoded, row_count)?;
                        previous = decoded;
                    }
                    if cursor != self.raw.len() {
                        return Err(Error::invariant(
                            "text v4 sparse filter accumulator has trailing bytes",
                        ));
                    }
                    set_dense_filter_bit(&mut dense, ordinal, row_count)?;
                    peak = peak.saturating_add(dense.capacity());
                    self.raw = dense;
                    self.encoding = FilterPostingEncoding::DenseBitmap;
                } else {
                    self.raw.extend_from_slice(&encoded_delta);
                    peak = peak.max(self.raw.capacity());
                }
            }
            FilterPostingEncoding::DenseBitmap => {
                set_dense_filter_bit(&mut self.raw, ordinal, row_count)?;
            }
        }
        self.cardinality = self
            .cardinality
            .checked_add(1)
            .ok_or_else(|| Error::invariant("text v4 filter cardinality overflows"))?;
        self.last_ordinal = Some(ordinal);
        Ok(peak.max(self.raw.capacity()))
    }
}

fn set_dense_filter_bit(bitmap: &mut [u8], ordinal: u64, row_count: u64) -> Result<()> {
    if ordinal >= row_count {
        return Err(Error::invariant(
            "text v4 filter ordinal leaves document table",
        ));
    }
    let byte = usize::try_from(ordinal / 8)
        .map_err(|_| Error::invariant("text v4 filter ordinal exceeds usize"))?;
    let target = bitmap
        .get_mut(byte)
        .ok_or_else(|| Error::invariant("text v4 filter ordinal leaves bitmap"))?;
    *target |= 1u8 << (ordinal % 8);
    Ok(())
}

impl<'a> ExternalAssembler<'a> {
    #[allow(clippy::too_many_arguments)]
    fn new(
        output: &'a mut File,
        term_spool: File,
        filter_spool: File,
        row_count: u64,
        mutation_count: u64,
        reconciled: bool,
        wire: TextV4BuildOptions,
        block_budget: usize,
        directory_budget: usize,
        max_filter_distinct_per_property: usize,
    ) -> Result<Self> {
        let postings_start = output.stream_position()?;
        let mut metadata_hasher = Xxh3::new();
        metadata_hasher.update(POSTINGS_REGION_DOMAIN);
        Ok(Self {
            output,
            term_spool: BufWriter::with_capacity(IO_BUFFER_BYTES, term_spool),
            term_spool_bytes: 0,
            term_count: 0,
            filter_spool: BufWriter::with_capacity(IO_BUFFER_BYTES, filter_spool),
            filter_spool_bytes: 0,
            filter_entries: Vec::new(),
            filter_directory_bytes: 0,
            max_filter_distinct_per_property,
            directory_budget,
            filter_property: None,
            omitted_filter_properties: BTreeSet::new(),
            row_count,
            mutation_count,
            reconciled,
            wire,
            block_budget,
            postings_start,
            current_filter_key: None,
            current_filter_property: None,
            current_filter_value: None,
            current_filter: None,
            saw_term_records: false,
            current_term: None,
            delta_df: 0,
            saw_explicit_df: false,
            current_doc: None,
            current_doc_len: 0,
            current_positions: Vec::new(),
            posting_block: Vec::new(),
            posting_block_bytes: 0,
            term_blocks: Vec::new(),
            term_block_bytes: 0,
            posting_block_count: 0,
            metadata_hasher,
            max_posting_block_bytes: 0,
            max_filter_bytes: 0,
            df_from_postings: false,
        })
    }

    /// Consume the final merge. It yields strictly increasing records and
    /// fails on a repeated key, so no copy of the previous record is kept.
    fn consume(&mut self, merge: &mut KWayMerge<RunReader>) -> Result<()> {
        while let Some(record) = merge.next()? {
            self.accept(record)?;
        }
        self.finish_filter()?;
        self.finish_term()
    }

    fn accept_filter(&mut self, key: &str, ordinal: u64) -> Result<()> {
        if self.saw_term_records || !key.starts_with(FILTER_KEY_PREFIX) {
            return Err(Error::invariant(
                "text v4 filter record appears outside the filter keyspace",
            ));
        }
        if self
            .current_filter_key
            .as_ref()
            .is_some_and(|current| current != key)
        {
            self.finish_filter()?;
        }
        if self.current_filter_key.is_none() {
            let (property, value) = decode_filter_sort_key(key)?;
            self.current_filter_key = Some(key.to_owned());
            self.current_filter_property = Some(property);
            self.current_filter_value = Some(value);
            self.current_filter = Some(FilterAccumulator::new());
        }
        let peak = self
            .current_filter
            .as_mut()
            .ok_or_else(|| Error::invariant("text v4 filter accumulator is absent"))?
            .push(ordinal, self.row_count, self.block_budget)?;
        self.max_filter_bytes = self.max_filter_bytes.max(peak);
        Ok(())
    }

    /// Start `term` in a presorted stream. Terms must be strictly increasing;
    /// a reconciled delta supplies the term's authenticated signed df.
    fn begin_term(&mut self, term: &str, explicit_df: Option<i64>) -> Result<()> {
        if term.is_empty() || term.starts_with(FILTER_KEY_PREFIX) {
            return Err(Error::invariant(
                "text v4 merged term is empty or collides with the filter keyspace",
            ));
        }
        self.finish_filter()?;
        self.saw_term_records = true;
        if let Some(current) = &self.current_term {
            if current.as_str() >= term {
                return Err(Error::invariant(
                    "text v4 merged terms are not strictly increasing",
                ));
            }
            self.finish_term()?;
        }
        self.current_term = Some(term.to_owned());
        match (self.reconciled, explicit_df) {
            (true, Some(delta)) => {
                self.delta_df = delta;
                self.saw_explicit_df = true;
            }
            (false, None) => {}
            _ => {
                return Err(Error::invariant(
                    "text v4 merged term statistics disagree with the build mode",
                ));
            }
        }
        Ok(())
    }

    /// Append one whole posting of the current term. Documents must be
    /// strictly increasing within the term.
    fn accept_posting(&mut self, doc: u64, doc_len: u32, positions: &[u32]) -> Result<()> {
        if self.current_term.is_none() {
            return Err(Error::invariant("text v4 merged posting has no term"));
        }
        let previous = self
            .current_doc
            .or_else(|| self.posting_block.last().map(|posting| posting.doc));
        if previous.is_some_and(|previous| previous >= doc) {
            return Err(Error::invariant(
                "text v4 merged postings are not strictly increasing",
            ));
        }
        self.finish_posting()?;
        if positions.is_empty()
            || positions.windows(2).any(|pair| pair[0] >= pair[1])
            || positions.last().is_some_and(|last| *last >= doc_len)
        {
            return Err(Error::invariant(
                "text v4 merged posting positions are inconsistent",
            ));
        }
        let projected = positions
            .len()
            .saturating_mul(size_of::<u32>())
            .saturating_add(size_of::<Posting>());
        if projected > self.block_budget {
            return Err(Error::precondition(format!(
                "one text v4 posting exceeds the {}-byte block workspace",
                self.block_budget
            )));
        }
        self.current_doc = Some(doc);
        self.current_doc_len = doc_len;
        self.current_positions.clear();
        self.current_positions.extend_from_slice(positions);
        Ok(())
    }

    fn accept(&mut self, record: &TermRecord) -> Result<()> {
        if let TermRecordKind::Filter { ordinal } = record.kind {
            return self.accept_filter(&record.term, ordinal);
        }
        if record.term.starts_with(FILTER_KEY_PREFIX) {
            return Err(Error::invariant(
                "text v4 term collides with the reserved filter keyspace",
            ));
        }
        self.finish_filter()?;
        self.saw_term_records = true;
        if self
            .current_term
            .as_ref()
            .is_some_and(|term| term != &record.term)
        {
            self.finish_term()?;
        }
        if self.current_term.is_none() {
            self.current_term = Some(record.term.clone());
        }
        match record.kind {
            TermRecordKind::Filter { .. } => unreachable!("filter handled above"),
            TermRecordKind::Df { delta, .. } => {
                if self.reconciled {
                    return Err(Error::invariant(
                        "text v4 reconciled run contains derived df events",
                    ));
                }
                if self.current_doc.is_some() {
                    return Err(Error::invariant(
                        "text v4 df event appeared after term occurrences",
                    ));
                }
                self.delta_df = self
                    .delta_df
                    .checked_add(i64::from(delta))
                    .ok_or_else(|| Error::invariant("text v4 delta_df overflows"))?;
            }
            TermRecordKind::ExplicitDf { delta } => {
                if !self.reconciled {
                    return Err(Error::invariant(
                        "text v4 derived run contains explicit reconciled df",
                    ));
                }
                if self.current_doc.is_some() || self.saw_explicit_df {
                    return Err(Error::invariant(
                        "text v4 reconciled term has duplicate or late explicit df",
                    ));
                }
                self.delta_df = delta;
                self.saw_explicit_df = true;
            }
            TermRecordKind::Occurrence {
                doc,
                position,
                doc_len,
            } => self.accept_occurrence(doc, position, doc_len)?,
        }
        Ok(())
    }

    fn finish_filter(&mut self) -> Result<()> {
        let Some(accumulator) = self.current_filter.take() else {
            if self.current_filter_key.is_some()
                || self.current_filter_property.is_some()
                || self.current_filter_value.is_some()
            {
                return Err(Error::invariant(
                    "text v4 filter assembler state is incomplete",
                ));
            }
            return Ok(());
        };
        let property = self
            .current_filter_property
            .take()
            .ok_or_else(|| Error::invariant("text v4 filter property is absent"))?;
        let value = self
            .current_filter_value
            .take()
            .ok_or_else(|| Error::invariant("text v4 filter value is absent"))?;
        self.current_filter_key = None;
        if accumulator.cardinality == 0 || accumulator.raw.is_empty() {
            return Err(Error::invariant("text v4 filter posting is empty"));
        }
        if accumulator.raw.len() > self.block_budget {
            return Err(Error::precondition(
                "one text v4 filter posting exceeds its block workspace",
            ));
        }
        if self.omitted_filter_properties.contains(&property) {
            return Ok(());
        }
        if self
            .filter_property
            .as_ref()
            .is_none_or(|progress| progress.property != property)
        {
            self.filter_property = Some(FilterPropertyProgress {
                property: property.clone(),
                first_entry: self.filter_entries.len(),
                directory_bytes_before: self.filter_directory_bytes,
                distinct: 0,
            });
            self.filter_directory_bytes = self
                .filter_directory_bytes
                .saturating_add(size_of::<FilterBlockRef>())
                .saturating_add(property.capacity());
        }
        let progress = self
            .filter_property
            .as_mut()
            .ok_or_else(|| Error::invariant("text v4 filter property progress is absent"))?;
        progress.distinct = progress.distinct.saturating_add(1);
        let distinct = progress.distinct;
        let entry_bytes = size_of::<FilterSpoolEntry>()
            .saturating_add(property.capacity())
            .saturating_add(filter_value_resident_bytes(&value));
        let projected_directory = self.filter_directory_bytes.saturating_add(entry_bytes);
        if distinct > self.max_filter_distinct_per_property
            || projected_directory > self.directory_budget
        {
            self.omit_current_filter_property(distinct)?;
            return Ok(());
        }
        let offset = self.filter_spool_bytes;
        self.filter_spool.write_all(&accumulator.raw)?;
        self.filter_spool_bytes = self
            .filter_spool_bytes
            .checked_add(accumulator.raw.len() as u64)
            .ok_or_else(|| Error::invariant("text v4 filter spool length overflows"))?;
        let entry = FilterSpoolEntry {
            property,
            value,
            cardinality: accumulator.cardinality,
            encoding: accumulator.encoding,
            offset,
            len: u32::try_from(accumulator.raw.len())
                .map_err(|_| Error::precondition("text v4 filter posting exceeds u32"))?,
            crc32: crc32fast::hash(&accumulator.raw),
        };
        self.filter_directory_bytes = projected_directory;
        self.filter_entries.push(entry);
        Ok(())
    }

    /// Withdraw the property being assembled from this segment.
    ///
    /// A native filter is an optional accelerator: a segment that does not
    /// advertise a property makes filtered searches on it take the exact
    /// fallback path, while a failed build would leave the flush (and with it
    /// every later write) stuck. So a property whose distinct values exceed
    /// the explicit cap, or whose directory would leave the resident budget,
    /// is omitted as a whole — never truncated — and the segment advertises
    /// only the properties it carries completely.
    fn omit_current_filter_property(&mut self, distinct: usize) -> Result<()> {
        let progress = self
            .filter_property
            .take()
            .ok_or_else(|| Error::invariant("text v4 filter property progress is absent"))?;
        if progress.first_entry > self.filter_entries.len() {
            return Err(Error::invariant(
                "text v4 filter property progress outruns its directory",
            ));
        }
        self.filter_entries.truncate(progress.first_entry);
        self.filter_directory_bytes = progress.directory_bytes_before;
        tracing::warn!(
            property = %progress.property,
            distinct_values_seen = distinct,
            distinct_cap = self.max_filter_distinct_per_property,
            directory_budget = self.directory_budget,
            "text index segment omits a native filter whose values exceed its distinct-value \
             cap or directory budget; filtered searches on it use the exact fallback path"
        );
        self.omitted_filter_properties.insert(progress.property);
        Ok(())
    }

    fn accept_occurrence(&mut self, doc: u64, position: u32, doc_len: u32) -> Result<()> {
        if self.current_doc.is_some_and(|current| current != doc) {
            self.finish_posting()?;
        }
        match self.current_doc {
            None => {
                self.current_doc = Some(doc);
                self.current_doc_len = doc_len;
            }
            Some(current) if current == doc && self.current_doc_len == doc_len => {}
            Some(_) => {
                return Err(Error::invariant(
                    "text v4 occurrence document metadata is inconsistent",
                ));
            }
        }
        if self
            .current_positions
            .last()
            .is_some_and(|previous| *previous >= position)
        {
            return Err(Error::invariant(
                "text v4 occurrence positions are not increasing",
            ));
        }
        let projected = self
            .current_positions
            .len()
            .saturating_add(1)
            .saturating_mul(size_of::<u32>())
            .saturating_add(size_of::<Posting>());
        if projected > self.block_budget {
            return Err(Error::precondition(format!(
                "one text v4 posting exceeds the {}-byte block workspace",
                self.block_budget
            )));
        }
        self.current_positions.push(position);
        Ok(())
    }

    fn finish_posting(&mut self) -> Result<()> {
        let Some(doc) = self.current_doc.take() else {
            return Ok(());
        };
        if self.current_positions.is_empty() {
            return Err(Error::invariant("text v4 posting has no positions"));
        }
        let posting_bytes = size_of::<Posting>()
            .saturating_add(self.current_positions.capacity() * size_of::<u32>());
        if !self.posting_block.is_empty()
            && (self.posting_block.len() == self.wire.postings_per_block
                || self.posting_block_bytes.saturating_add(posting_bytes) > self.block_budget)
        {
            self.flush_posting_block()?;
        }
        let tf = u32::try_from(self.current_positions.len())
            .map_err(|_| Error::invariant("text v4 term frequency exceeds u32"))?;
        self.posting_block.push(Posting {
            doc,
            doc_len: self.current_doc_len,
            tf,
            positions: std::mem::take(&mut self.current_positions),
        });
        self.posting_block_bytes = self.posting_block_bytes.saturating_add(posting_bytes);
        Ok(())
    }

    fn flush_posting_block(&mut self) -> Result<()> {
        if self.posting_block.is_empty() {
            return Ok(());
        }
        let raw = encode_posting_block(&self.posting_block)?;
        if raw.len() > self.block_budget {
            return Err(Error::precondition(
                "text v4 encoded posting block exceeds its workspace budget",
            ));
        }
        self.max_posting_block_bytes = self.max_posting_block_bytes.max(raw.len());
        let wire = write_compressed_block(
            self.output,
            &raw,
            self.wire.compression_level,
            "posting block",
        )?;
        let reference = PostingBlockRef {
            first_doc: self
                .posting_block
                .first()
                .map(|posting| posting.doc)
                .unwrap_or(0),
            last_doc: self
                .posting_block
                .last()
                .map(|posting| posting.doc)
                .unwrap_or(0),
            posting_count: u32::try_from(self.posting_block.len())
                .map_err(|_| Error::invariant("text v4 posting block count exceeds u32"))?,
            max_tf: self
                .posting_block
                .iter()
                .map(|posting| posting.positions.len() as u32)
                .max()
                .unwrap_or(0),
            min_doc_len: self
                .posting_block
                .iter()
                .map(|posting| posting.doc_len)
                .min()
                .unwrap_or(0),
            wire,
        };
        self.metadata_hasher.update(&serialize_bounded(
            &reference,
            MAX_RAW_BLOCK_BYTES,
            "posting metadata digest",
        )?);
        self.term_block_bytes = self
            .term_block_bytes
            .saturating_add(size_of::<PostingBlockRef>());
        if self.term_block_bytes > self.block_budget {
            return Err(Error::precondition(
                "one text v4 term has too many posting-block references",
            ));
        }
        self.term_blocks.push(reference);
        self.posting_block_count = self.posting_block_count.saturating_add(1);
        self.posting_block.clear();
        self.posting_block_bytes = 0;
        Ok(())
    }

    fn finish_term(&mut self) -> Result<()> {
        let Some(term) = self.current_term.take() else {
            return Ok(());
        };
        self.finish_posting()?;
        self.flush_posting_block()?;
        let live_doc_freq = self
            .term_blocks
            .iter()
            .try_fold(0_u64, |total, block| {
                total.checked_add(u64::from(block.posting_count))
            })
            .ok_or_else(|| Error::invariant("text v4 term live df overflows"))?;
        if self.reconciled {
            if !self.saw_explicit_df {
                return Err(Error::precondition(format!(
                    "text v4 reconciled postings for term {term:?} have no authenticated df"
                )));
            }
            let live_doc_freq = i128::from(live_doc_freq);
            let minimum = live_doc_freq - i128::from(self.mutation_count);
            let delta_df = i128::from(self.delta_df);
            if delta_df < minimum || delta_df > live_doc_freq {
                return Err(Error::precondition(format!(
                    "text v4 reconciled df {} for term {term:?} leaves feasible \
                     [{minimum}, {live_doc_freq}] bounds",
                    self.delta_df
                )));
            }
        }
        if self.df_from_postings {
            self.delta_df = i64::try_from(live_doc_freq)
                .map_err(|_| Error::invariant("text v4 term live df exceeds i64"))?;
        }
        if self.delta_df == 0 && live_doc_freq == 0 {
            self.reset_term();
            return Ok(());
        }
        let entry = TermEntry {
            term,
            delta_df: self.delta_df,
            live_doc_freq,
            blocks: std::mem::take(&mut self.term_blocks),
        };
        let encoded = serialize_bounded(&entry, MAX_RAW_BLOCK_BYTES, "text v4 term spool entry")?;
        if encoded.len() > self.block_budget {
            return Err(Error::precondition(
                "one text v4 term directory entry exceeds its workspace budget",
            ));
        }
        self.term_spool
            .write_all(&(encoded.len() as u32).to_le_bytes())?;
        self.term_spool
            .write_all(&crc32fast::hash(&encoded).to_le_bytes())?;
        self.term_spool.write_all(&encoded)?;
        self.term_spool_bytes = self
            .term_spool_bytes
            .checked_add(TERM_SPOOL_HEADER_LEN + encoded.len() as u64)
            .ok_or_else(|| Error::invariant("text v4 term spool length overflows"))?;
        self.term_count = self
            .term_count
            .checked_add(1)
            .ok_or_else(|| Error::invariant("text v4 term count overflows"))?;
        self.reset_term();
        Ok(())
    }

    fn reset_term(&mut self) {
        self.delta_df = 0;
        self.saw_explicit_df = false;
        self.current_doc = None;
        self.current_doc_len = 0;
        self.current_positions.clear();
        self.posting_block.clear();
        self.posting_block_bytes = 0;
        self.term_blocks.clear();
        self.term_block_bytes = 0;
    }

    fn finish(mut self) -> Result<ExternalAssembly> {
        if self.current_filter_key.is_some()
            || self.current_filter_property.is_some()
            || self.current_filter_value.is_some()
            || self.current_filter.is_some()
            || self.current_term.is_some()
            || self.saw_explicit_df
            || self.current_doc.is_some()
            || !self.current_positions.is_empty()
            || !self.posting_block.is_empty()
            || !self.term_blocks.is_empty()
        {
            return Err(Error::invariant(
                "text v4 assembler retained unfinished state",
            ));
        }
        self.term_spool.flush()?;
        let mut term_spool = self
            .term_spool
            .into_inner()
            .map_err(|error| Error::Io(error.into_error()))?;
        if term_spool.metadata()?.len() != self.term_spool_bytes {
            return Err(Error::invariant("text v4 term spool length changed"));
        }
        term_spool.rewind()?;
        self.filter_spool.flush()?;
        let mut filter_spool = self
            .filter_spool
            .into_inner()
            .map_err(|error| Error::Io(error.into_error()))?;
        if filter_spool.metadata()?.len() != self.filter_spool_bytes {
            return Err(Error::invariant("text v4 filter spool length changed"));
        }
        filter_spool.rewind()?;
        self.filter_entries.sort_by(|left, right| {
            left.property
                .cmp(&right.property)
                .then_with(|| left.value.cmp(&right.value))
        });
        if self
            .filter_entries
            .windows(2)
            .any(|pair| pair[0].property == pair[1].property && pair[0].value == pair[1].value)
        {
            return Err(Error::invariant(
                "text v4 filter spool contains duplicate property/value postings",
            ));
        }
        let postings_end = self.output.stream_position()?;
        Ok(ExternalAssembly {
            term_spool,
            term_spool_bytes: self.term_spool_bytes,
            term_count: self.term_count,
            postings_start: self.postings_start,
            postings_end,
            posting_block_count: self.posting_block_count,
            postings_metadata_xxh3: non_zero_digest(self.metadata_hasher),
            max_posting_block_bytes: self.max_posting_block_bytes,
            filter_spool,
            filter_spool_bytes: self.filter_spool_bytes,
            filter_entries: self.filter_entries,
            filter_directory_bytes: self.filter_directory_bytes,
            max_filter_bytes: self.max_filter_bytes,
            omitted_filter_properties: self.omitted_filter_properties,
        })
    }
}

fn emit_dictionary_blocks(
    output: &mut File,
    mut term_spool: File,
    term_count: u64,
    wire: TextV4BuildOptions,
    block_budget: usize,
    directory_budget: usize,
) -> Result<(Vec<DictionaryBlockRef>, usize, usize)> {
    term_spool.rewind()?;
    let spool_len = term_spool.metadata()?.len();
    let mut consumed = 0u64;
    let mut remaining = term_count;
    let mut directory = Vec::new();
    let mut directory_bytes = 0usize;
    let mut max_block_bytes = 0usize;
    let mut previous_term: Option<String> = None;
    while remaining > 0 {
        let mut entries = Vec::<TermEntry>::new();
        let mut logical_bytes = 8usize;
        while remaining > 0 && entries.len() < wire.terms_per_dictionary_block {
            let record_start = term_spool.stream_position()?;
            let len = read_u32_io(&mut term_spool)? as usize;
            let expected_crc = read_u32_io(&mut term_spool)?;
            if len == 0 || len > block_budget {
                return Err(Error::invariant(
                    "text v4 term spool record length is invalid",
                ));
            }
            if !entries.is_empty()
                && logical_bytes
                    .saturating_add(len)
                    .saturating_add(size_of::<TermEntry>())
                    > block_budget
            {
                term_spool.seek(SeekFrom::Start(record_start))?;
                break;
            }
            let mut encoded = vec![0; len];
            term_spool.read_exact(&mut encoded)?;
            if crc32fast::hash(&encoded) != expected_crc {
                return Err(Error::invariant("text v4 term spool checksum mismatch"));
            }
            let entry: TermEntry =
                super::deserialize_bounded(&encoded, MAX_RAW_BLOCK_BYTES, "term spool entry")?;
            if previous_term
                .as_ref()
                .is_some_and(|previous| previous >= &entry.term)
            {
                return Err(Error::invariant(
                    "text v4 term spool is not strictly sorted",
                ));
            }
            previous_term = Some(entry.term.clone());
            logical_bytes = logical_bytes
                .saturating_add(len)
                .saturating_add(size_of::<TermEntry>());
            entries.push(entry);
            remaining -= 1;
            consumed = term_spool.stream_position()?;
        }
        if entries.is_empty() {
            return Err(Error::precondition(
                "one text v4 dictionary entry cannot fit the configured block workspace",
            ));
        }
        let raw = serialize_bounded(&entries, MAX_RAW_BLOCK_BYTES, "dictionary block")?;
        if raw.len() > block_budget {
            return Err(Error::precondition(
                "text v4 dictionary block exceeds configured workspace",
            ));
        }
        max_block_bytes = max_block_bytes.max(raw.len());
        let reference = DictionaryBlockRef {
            first_term: entries
                .first()
                .map(|entry| entry.term.clone())
                .ok_or_else(|| Error::invariant("text v4 dictionary block is empty"))?,
            last_term: entries
                .last()
                .map(|entry| entry.term.clone())
                .ok_or_else(|| Error::invariant("text v4 dictionary block is empty"))?,
            term_count: u32::try_from(entries.len())
                .map_err(|_| Error::invariant("text v4 dictionary term count exceeds u32"))?,
            wire: write_compressed_block(output, &raw, wire.compression_level, "dictionary block")?,
        };
        directory_bytes = directory_bytes
            .saturating_add(size_of::<DictionaryBlockRef>())
            .saturating_add(reference.first_term.capacity())
            .saturating_add(reference.last_term.capacity());
        if directory_bytes > directory_budget {
            return Err(Error::precondition(
                "text v4 sparse dictionary metadata exceeds configured resident budget",
            ));
        }
        directory.push(reference);
    }
    if consumed != spool_len || term_spool.stream_position()? != spool_len {
        return Err(Error::invariant("text v4 term spool has trailing bytes"));
    }
    Ok((directory, max_block_bytes, directory_bytes))
}

fn emit_filter_blocks(
    output: &mut File,
    mut spool: File,
    entries: Vec<FilterSpoolEntry>,
    complete_filter_properties: &[String],
    row_count: u64,
    config: &TextV4ExternalBuildConfig,
) -> Result<(Vec<FilterBlockRef>, usize, usize)> {
    let spool_len = spool.metadata()?.len();
    let mut entries = entries.into_iter().peekable();
    let mut references = Vec::with_capacity(complete_filter_properties.len());
    let mut max_raw_bytes = 0usize;
    let mut directory_bytes = 0usize;
    for property in complete_filter_properties {
        let mut values = Vec::new();
        while entries
            .peek()
            .is_some_and(|entry| entry.property.as_str() == property)
        {
            let entry = entries
                .next()
                .ok_or_else(|| Error::invariant("text v4 filter entry disappeared"))?;
            let end = entry
                .offset
                .checked_add(u64::from(entry.len))
                .ok_or_else(|| Error::invariant("text v4 filter spool range overflows"))?;
            if entry.len == 0
                || usize::try_from(entry.len).unwrap_or(usize::MAX) > config.block_budget()
                || end > spool_len
            {
                return Err(Error::invariant(
                    "text v4 filter spool reference is invalid",
                ));
            }
            spool.seek(SeekFrom::Start(entry.offset))?;
            let mut raw = vec![0u8; entry.len as usize];
            spool.read_exact(&mut raw)?;
            if crc32fast::hash(&raw) != entry.crc32 {
                return Err(Error::invariant("text v4 filter spool checksum mismatch"));
            }
            validate_filter_spool_posting(&raw, entry.encoding, entry.cardinality, row_count)?;
            max_raw_bytes = max_raw_bytes.max(raw.len());
            let reference = FilterValueRef {
                value: entry.value,
                cardinality: entry.cardinality,
                encoding: entry.encoding,
                wire: write_compressed_block(
                    output,
                    &raw,
                    config.wire.compression_level,
                    "filter posting block",
                )?,
            };
            directory_bytes = directory_bytes
                .saturating_add(size_of::<FilterValueRef>())
                .saturating_add(filter_value_resident_bytes(&reference.value));
            if directory_bytes > config.directory_budget() {
                return Err(Error::precondition(
                    "text v4 filter output directory exceeds configured resident budget",
                ));
            }
            values.push(reference);
        }
        directory_bytes = directory_bytes
            .saturating_add(size_of::<FilterBlockRef>())
            .saturating_add(property.capacity());
        if directory_bytes > config.directory_budget() {
            return Err(Error::precondition(
                "text v4 filter output directory exceeds configured resident budget",
            ));
        }
        references.push(FilterBlockRef {
            property: property.clone(),
            row_count,
            values,
        });
    }
    if let Some(entry) = entries.next() {
        return Err(Error::invariant(format!(
            "text v4 filter spool contains unadvertised property {}",
            entry.property
        )));
    }
    Ok((references, max_raw_bytes, directory_bytes))
}

fn validate_filter_spool_posting(
    raw: &[u8],
    encoding: FilterPostingEncoding,
    cardinality: u64,
    row_count: u64,
) -> Result<()> {
    if cardinality == 0 || cardinality > row_count || raw.is_empty() {
        return Err(Error::invariant(
            "text v4 filter spool cardinality is invalid",
        ));
    }
    match encoding {
        FilterPostingEncoding::SparseDeltaVarint => {
            let mut cursor = 0usize;
            let mut previous = 0u64;
            for index in 0..cardinality {
                let delta = decode_u64_varint(raw, &mut cursor)?;
                if index > 0 && delta == 0 {
                    return Err(Error::invariant(
                        "text v4 filter spool ordinals are duplicated",
                    ));
                }
                let ordinal = previous
                    .checked_add(delta)
                    .ok_or_else(|| Error::invariant("text v4 filter spool ordinal overflows"))?;
                if ordinal >= row_count {
                    return Err(Error::invariant(
                        "text v4 filter spool ordinal leaves document table",
                    ));
                }
                previous = ordinal;
            }
            if cursor != raw.len() {
                return Err(Error::invariant(
                    "text v4 sparse filter spool has trailing bytes",
                ));
            }
        }
        FilterPostingEncoding::DenseBitmap => {
            let expected = bitmap_words(row_count)?
                .checked_mul(size_of::<u64>())
                .ok_or_else(|| Error::invariant("text v4 dense filter size overflows"))?;
            if raw.len() != expected {
                return Err(Error::invariant(
                    "text v4 dense filter spool length is invalid",
                ));
            }
            let mut count = 0u64;
            let mut last_word = 0u64;
            for bytes in raw.as_chunks::<8>().0 {
                last_word = u64::from_le_bytes(*bytes);
                count += u64::from(last_word.count_ones());
            }
            let remainder = row_count % 64;
            if remainder != 0 && last_word & (!0u64 << remainder) != 0 {
                return Err(Error::invariant(
                    "text v4 dense filter has bits beyond document table",
                ));
            }
            if count != cardinality {
                return Err(Error::invariant(
                    "text v4 dense filter/cardinality mismatch",
                ));
            }
        }
    }
    Ok(())
}

fn read_u32_io(reader: &mut impl Read) -> Result<u32> {
    let mut bytes = [0; 4];
    reader.read_exact(&mut bytes)?;
    Ok(u32::from_le_bytes(bytes))
}

fn read_u64_io(reader: &mut impl Read) -> Result<u64> {
    let mut bytes = [0; 8];
    reader.read_exact(&mut bytes)?;
    Ok(u64::from_le_bytes(bytes))
}

#[cfg(test)]
mod tests {
    use std::ops::Range;
    use std::sync::{Arc, Mutex};

    use super::*;
    use crate::search_lsm::{SearchEventRange, SearchLsmKind, SearchLsmStatus};
    use crate::sst::search_delta::SearchVersionRangeSource;
    use crate::sst::text::run_merge::MERGE_FAN_IN;
    use async_trait::async_trait;
    use bytes::Bytes;
    use uuid::Uuid;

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
        let mut id = [0; 16];
        id[8..].copy_from_slice(&value.to_be_bytes());
        id
    }

    fn state() -> SearchLsmState {
        SearchLsmState {
            index_name: "external_fts".into(),
            kind: SearchLsmKind::Text,
            catalog_signature: "external-catalog".into(),
            generation_id: Uuid::from_u128(501),
            status: SearchLsmStatus::Building,
            ..SearchLsmState::default()
        }
    }

    fn context() -> TextV4BuildContext {
        TextV4BuildContext {
            analyzer: crate::text::TextAnalyzer::default(),
            sst_id: Uuid::from_u128(502),
            event_ranges: vec![SearchEventRange::new(1, 10_000)],
            complete_filter_properties: vec!["vigente".into()],
        }
    }

    fn payload(text: String, vigente: bool) -> super::super::TextV4Payload {
        super::super::TextV4Payload {
            text,
            filters: BTreeMap::from([("vigente".into(), SearchFilterValue::Bool(vigente))]),
        }
    }

    fn checked_sum(values: &[i64]) -> i64 {
        values
            .iter()
            .try_fold(0_i64, |sum, value| sum.checked_add(*value))
            .expect("test statistic sum")
    }

    fn live_record(
        node_id: [u8; 16],
        lsn: u64,
        source_ordinal: u64,
        payload: &TextV4Payload,
    ) -> SearchVersionRecord {
        SearchVersionRecord::live(
            node_id,
            lsn,
            super::super::text_v4_payload_fingerprint(
                payload,
                crate::text::TextAnalyzer::default(),
            )
            .unwrap(),
            source_ordinal,
        )
    }

    async fn open_artifact(mut artifact: TextV4ExternalArtifact) -> super::super::TextV4Reader {
        let mut body = Vec::new();
        artifact.file.read_to_end(&mut body).unwrap();
        let segment = artifact.output.segment;
        super::super::TextV4Reader::open(
            Arc::new(MemorySource {
                body: Bytes::from(body),
                ranges: Mutex::new(Vec::new()),
            }),
            artifact.len,
            &state(),
            &segment,
        )
        .await
        .unwrap()
    }

    #[test]
    fn tiny_budget_forces_external_runs_and_peak_stays_bounded() {
        let directory = tempfile::tempdir().unwrap();
        let config = TextV4ExternalBuildConfig {
            memory_budget_bytes: MIN_MEMORY_BUDGET_BYTES,
            spool_directory: Some(directory.path().into()),
            max_filter_distinct_per_property: 8,
            wire: TextV4BuildOptions {
                postings_per_block: 8,
                terms_per_dictionary_block: 4,
                compression_level: 1,
            },
        };
        let mut builder =
            TextV4ExternalBuilder::with_config(&state(), context(), config.clone()).unwrap();
        for value in 1..=800u64 {
            builder
                .push(TextV4Mutation {
                    node_id: node(value),
                    lsn: value,
                    before: None,
                    after: Some(payload(
                        format!(
                            "contrato laboral articulo termino_{value} repetido repetido vigente"
                        ),
                        value % 2 == 0,
                    )),
                })
                .unwrap();
        }
        let artifact = builder.finish().unwrap().unwrap();
        assert!(artifact.metrics.initial_run_count > 1);
        assert!(
            artifact.metrics.peak_logical_memory_bytes <= config.memory_budget_bytes,
            "{:?}",
            artifact.metrics
        );
        assert!(artifact.metrics.spool_bytes_written > 0);
        assert_eq!(artifact.metrics.filter_value_count, 2);
        assert_eq!(artifact.output.segment.live_payload_count, 800);
    }

    #[test]
    fn external_output_is_deterministic_and_oversized_single_record_is_indexed() {
        fn build() -> (Vec<u8>, TextV4ExternalBuildMetrics) {
            let directory = tempfile::tempdir().unwrap();
            let config = TextV4ExternalBuildConfig {
                memory_budget_bytes: MIN_MEMORY_BUDGET_BYTES,
                spool_directory: Some(directory.path().into()),
                max_filter_distinct_per_property: 8,
                wire: TextV4BuildOptions::default(),
            };
            let mut builder =
                TextV4ExternalBuilder::with_config(&state(), context(), config).unwrap();
            for value in 1..=32u64 {
                builder
                    .push(TextV4Mutation {
                        node_id: node(value),
                        lsn: value,
                        before: None,
                        after: Some(payload(format!("norma laboral numero {value}"), true)),
                    })
                    .unwrap();
            }
            let mut artifact = builder.finish().unwrap().unwrap();
            let mut body = Vec::new();
            artifact.file.read_to_end(&mut body).unwrap();
            (body, artifact.metrics)
        }
        let (first, first_metrics) = build();
        let (second, second_metrics) = build();
        assert_eq!(first, second);
        assert_eq!(first_metrics, second_metrics);

        let directory = tempfile::tempdir().unwrap();
        let config = TextV4ExternalBuildConfig {
            memory_budget_bytes: MIN_MEMORY_BUDGET_BYTES,
            spool_directory: Some(directory.path().into()),
            ..TextV4ExternalBuildConfig::default()
        };
        let mut builder =
            TextV4ExternalBuilder::with_config(&state(), context(), config.clone()).unwrap();
        // ~100 KiB of text: its 64x tokenization estimate is far above the
        // 128 KiB per-record workspace of this budget. The write path accepted
        // it, so refusing it would fail every later flush of the namespace;
        // it must be indexed, reported, and leave the sort buffer bounded.
        let huge = (0..8_000)
            .map(|word| format!("termino{} ", word % 4_000))
            .collect::<String>();
        assert!(huge.len() * 64 > config.memory_budget_bytes / 2);
        builder
            .push(TextV4Mutation {
                node_id: node(1),
                lsn: 1,
                before: None,
                after: Some(payload(huge.clone(), true)),
            })
            .unwrap();
        // A rewrite carries before + after images through the same path.
        builder
            .push(TextV4Mutation {
                node_id: node(2),
                lsn: 2,
                before: Some(payload(huge.clone(), true)),
                after: Some(payload(format!("{huge} final"), false)),
            })
            .unwrap();
        let artifact = builder.finish().unwrap().unwrap();
        assert_eq!(artifact.metrics.oversized_records, 2);
        assert_eq!(artifact.output.segment.live_payload_count, 2);
        assert!(
            artifact.metrics.peak_logical_memory_bytes <= config.memory_budget_bytes,
            "{:?}",
            artifact.metrics
        );
    }

    #[tokio::test]
    async fn reconciled_delta_preserves_authenticated_sums_and_stats_only_terms() {
        let directory = tempfile::tempdir().unwrap();
        let config = TextV4ExternalBuildConfig {
            memory_budget_bytes: MIN_MEMORY_BUDGET_BYTES,
            spool_directory: Some(directory.path().into()),
            max_filter_distinct_per_property: 8,
            wire: TextV4BuildOptions {
                postings_per_block: 1,
                terms_per_dictionary_block: 2,
                compression_level: 1,
            },
        };
        let stats = ReconciledTextDeltaStats {
            doc_count_delta: checked_sum(&[1, -1]),
            total_len_delta: checked_sum(&[2, -5]),
        };
        let mut builder =
            TextV4ExternalBuilder::with_config_reconciled(&state(), context(), config, stats)
                .unwrap();
        let live = payload("alpha gamma".into(), true);
        let winner = live_record(node(1), 101, 9_999, &live);
        builder.push_reconciled(winner, Some(live)).unwrap();
        builder
            .push_term_delta("alpha".into(), checked_sum(&[1, -1]))
            .unwrap();
        builder
            .push_reconciled(
                SearchVersionRecord::suppress(node(2), 202, search_suppress_fingerprint()),
                None,
            )
            .unwrap();
        builder
            .push_term_delta("desaparecido".into(), checked_sum(&[-1]))
            .unwrap();
        builder
            .push_term_delta("gamma".into(), checked_sum(&[1, 1, -1]))
            .unwrap();
        builder.push_term_delta("zero".into(), 0).unwrap();

        let artifact = builder.finish().unwrap().unwrap();
        assert_eq!(artifact.output.segment.mutation_count, 2);
        assert_eq!(artifact.output.segment.live_payload_count, 1);
        assert_eq!(artifact.output.segment.suppress_count, 1);
        assert_eq!(artifact.output.segment.min_lsn, 101);
        assert_eq!(artifact.output.segment.max_lsn, 202);
        assert_eq!(
            artifact.output.segment.stats,
            crate::search_lsm::SearchSegmentStats::Text {
                doc_count: crate::search_lsm::SearchStatValue::Delta(0),
                total_len: crate::search_lsm::SearchStatValue::Delta(-3),
                term_df_violation_count: 0,
            }
        );

        let reader = open_artifact(artifact).await;
        assert_eq!(reader.delta_docs(), 0);
        assert_eq!(reader.delta_total_len(), -3);
        let mut deltas = Vec::new();
        for block in 0..reader.term_delta_block_count() {
            deltas.extend(reader.read_term_delta_block(block).await.unwrap());
        }
        assert_eq!(
            deltas,
            vec![
                super::super::TextV4TermDelta {
                    term: "alpha".into(),
                    delta_df: 0,
                },
                super::super::TextV4TermDelta {
                    term: "desaparecido".into(),
                    delta_df: -1,
                },
                super::super::TextV4TermDelta {
                    term: "gamma".into(),
                    delta_df: 1,
                },
            ],
            "zero-without-postings is omitted but negative stats-only terms survive"
        );
        let live_version = reader
            .version_reader()
            .point_probe(node(1))
            .await
            .unwrap()
            .unwrap();
        assert_eq!(live_version.lsn, 101);
        assert_eq!(live_version.payload_fingerprint, winner.payload_fingerprint);
        assert!(matches!(
            live_version.operation,
            SearchVersionOperation::Live { payload_ordinal: 0 }
        ));
        assert!(matches!(
            reader
                .version_reader()
                .point_probe(node(2))
                .await
                .unwrap()
                .unwrap()
                .operation,
            SearchVersionOperation::Suppress
        ));
        reader.verify_all().await.unwrap();
    }

    #[test]
    fn reconciled_delta_rejects_missing_impossible_and_mismatched_statistics() {
        fn config(directory: &tempfile::TempDir) -> TextV4ExternalBuildConfig {
            TextV4ExternalBuildConfig {
                memory_budget_bytes: MIN_MEMORY_BUDGET_BYTES,
                spool_directory: Some(directory.path().into()),
                max_filter_distinct_per_property: 8,
                wire: TextV4BuildOptions::default(),
            }
        }

        let directory = tempfile::tempdir().unwrap();
        let mut missing = TextV4ExternalBuilder::with_config_reconciled(
            &state(),
            context(),
            config(&directory),
            ReconciledTextDeltaStats {
                doc_count_delta: 1,
                total_len_delta: 1,
            },
        )
        .unwrap();
        let alpha = payload("alpha".into(), true);
        missing
            .push_reconciled(live_record(node(1), 1, 17, &alpha), Some(alpha))
            .unwrap();
        assert!(missing
            .finish()
            .unwrap_err()
            .to_string()
            .contains("no authenticated df"));

        for impossible in [i64::MIN, i64::MAX] {
            let directory = tempfile::tempdir().unwrap();
            let mut builder = TextV4ExternalBuilder::with_config_reconciled(
                &state(),
                context(),
                config(&directory),
                ReconciledTextDeltaStats {
                    doc_count_delta: 1,
                    total_len_delta: 1,
                },
            )
            .unwrap();
            let alpha = payload("alpha".into(), true);
            builder
                .push_reconciled(live_record(node(1), 1, 0, &alpha), Some(alpha))
                .unwrap();
            builder.push_term_delta("alpha".into(), impossible).unwrap();
            assert!(builder
                .finish()
                .unwrap_err()
                .to_string()
                .contains("leaves feasible"));
        }

        let directory = tempfile::tempdir().unwrap();
        let mut coarse = TextV4ExternalBuilder::with_config_reconciled(
            &state(),
            context(),
            config(&directory),
            ReconciledTextDeltaStats {
                doc_count_delta: 1,
                total_len_delta: 0,
            },
        )
        .unwrap();
        coarse
            .push_reconciled(
                SearchVersionRecord::suppress(node(1), 1, search_suppress_fingerprint()),
                None,
            )
            .unwrap();
        assert!(coarse
            .finish()
            .unwrap_err()
            .to_string()
            .contains("document delta"));

        let directory = tempfile::tempdir().unwrap();
        let mut fingerprint = TextV4ExternalBuilder::with_config_reconciled(
            &state(),
            context(),
            config(&directory),
            ReconciledTextDeltaStats {
                doc_count_delta: 1,
                total_len_delta: 1,
            },
        )
        .unwrap();
        let alpha = payload("alpha".into(), true);
        let mut winner = live_record(node(1), 1, 0, &alpha);
        winner.payload_fingerprint ^= 1;
        assert!(fingerprint
            .push_reconciled(winner, Some(alpha))
            .unwrap_err()
            .to_string()
            .contains("fingerprint"));
    }

    #[tokio::test]
    async fn reconciled_delta_external_sort_and_dictionary_reads_stay_bounded() {
        const DOCUMENTS: u64 = 800;
        let directory = tempfile::tempdir().unwrap();
        let config = TextV4ExternalBuildConfig {
            memory_budget_bytes: MIN_MEMORY_BUDGET_BYTES,
            spool_directory: Some(directory.path().into()),
            max_filter_distinct_per_property: 8,
            wire: TextV4BuildOptions {
                postings_per_block: 8,
                terms_per_dictionary_block: 16,
                compression_level: 1,
            },
        };
        let mut builder = TextV4ExternalBuilder::with_config_reconciled(
            &state(),
            context(),
            config.clone(),
            ReconciledTextDeltaStats {
                doc_count_delta: DOCUMENTS as i64,
                total_len_delta: DOCUMENTS as i64,
            },
        )
        .unwrap();
        for value in 1..=DOCUMENTS {
            let document = payload(format!("term{value:05}"), value % 2 == 0);
            let winner = live_record(node(value), value, value + 50_000, &document);
            builder.push_reconciled(winner, Some(document)).unwrap();
        }
        for value in 1..=DOCUMENTS {
            builder
                .push_term_delta(format!("term{value:05}"), 1)
                .unwrap();
        }
        let artifact = builder.finish().unwrap().unwrap();
        assert!(artifact.metrics.initial_run_count > 1);
        assert!(artifact.metrics.peak_logical_memory_bytes <= config.memory_budget_bytes);
        let reader = open_artifact(artifact).await;
        let mut seen = 0usize;
        for block in 0..reader.term_delta_block_count() {
            let page = reader.read_term_delta_block(block).await.unwrap();
            assert!(page.len() <= config.wire.terms_per_dictionary_block);
            seen += page.len();
        }
        assert_eq!(seen, DOCUMENTS as usize);
    }

    #[test]
    fn ten_thousand_unique_filter_values_are_sparse_linear_and_never_omitted() {
        let directory = tempfile::tempdir().unwrap();
        let mut high_cardinality_context = context();
        high_cardinality_context.complete_filter_properties = vec!["codigo".into()];
        let config = TextV4ExternalBuildConfig {
            memory_budget_bytes: 16 * 1024 * 1024,
            spool_directory: Some(directory.path().into()),
            max_filter_distinct_per_property: 10_000,
            wire: TextV4BuildOptions {
                postings_per_block: 64,
                terms_per_dictionary_block: 32,
                compression_level: 1,
            },
        };
        let mut builder =
            TextV4ExternalBuilder::with_config(&state(), high_cardinality_context, config.clone())
                .unwrap();
        for value in 0..10_000u64 {
            builder
                .push(TextV4Mutation {
                    node_id: node(value + 1),
                    lsn: value + 1,
                    before: None,
                    after: Some(super::super::TextV4Payload {
                        text: String::new(),
                        filters: BTreeMap::from([(
                            "codigo".into(),
                            SearchFilterValue::String(format!("codigo-{value:05}")),
                        )]),
                    }),
                })
                .unwrap();
        }
        let artifact = builder.finish().unwrap().unwrap();
        assert_eq!(artifact.metrics.filter_value_count, 10_000);
        assert_eq!(
            artifact.output.segment.complete_filter_properties,
            vec!["codigo".to_owned()]
        );
        assert!(
            artifact.metrics.filter_spool_bytes < 40_000,
            "{:?}",
            artifact.metrics
        );
        assert!(
            artifact.len < 16 * 1024 * 1024,
            "high-cardinality wire grew non-linearly: {} bytes",
            artifact.len
        );
        assert!(artifact.metrics.peak_logical_memory_bytes <= config.memory_budget_bytes);
    }

    #[test]
    fn explicit_filter_cardinality_cap_omits_the_property_instead_of_failing() {
        let directory = tempfile::tempdir().unwrap();
        let mut capped_context = context();
        capped_context.complete_filter_properties = vec!["codigo".into()];
        let config = TextV4ExternalBuildConfig {
            memory_budget_bytes: MIN_MEMORY_BUDGET_BYTES,
            spool_directory: Some(directory.path().into()),
            max_filter_distinct_per_property: 4,
            ..TextV4ExternalBuildConfig::default()
        };
        let mut builder =
            TextV4ExternalBuilder::with_config(&state(), capped_context, config).unwrap();
        for value in 0..5u64 {
            builder
                .push(TextV4Mutation {
                    node_id: node(value + 1),
                    lsn: value + 1,
                    before: None,
                    after: Some(super::super::TextV4Payload {
                        text: String::new(),
                        filters: BTreeMap::from([(
                            "codigo".into(),
                            SearchFilterValue::String(value.to_string()),
                        )]),
                    }),
                })
                .unwrap();
        }
        let artifact = builder.finish().unwrap().unwrap();
        // The over-cap property is withdrawn whole: the segment no longer
        // advertises it (so filtered searches take the exact fallback) and
        // carries none of its postings — never a truncated, "complete"-looking
        // subset.
        assert!(artifact
            .output
            .segment
            .complete_filter_properties
            .is_empty());
        assert_eq!(artifact.metrics.omitted_filter_properties, 1);
        assert_eq!(artifact.metrics.filter_value_count, 0);
        assert_eq!(artifact.output.segment.live_payload_count, 5);
        let mut body = Vec::new();
        let mut file = artifact.file;
        file.read_to_end(&mut body).unwrap();
        assert_eq!(body.len() as u64, artifact.len);
    }

    #[test]
    fn filter_directory_over_budget_omits_the_property_instead_of_failing() {
        let directory = tempfile::tempdir().unwrap();
        let mut wide_context = context();
        wide_context.complete_filter_properties = vec!["codigo".into(), "vigente".into()];
        let config = TextV4ExternalBuildConfig {
            memory_budget_bytes: MIN_MEMORY_BUDGET_BYTES,
            spool_directory: Some(directory.path().into()),
            // The cap alone would admit every value: the 32 KiB resident
            // directory budget is what runs out.
            max_filter_distinct_per_property: 100_000,
            ..TextV4ExternalBuildConfig::default()
        };
        let mut builder =
            TextV4ExternalBuilder::with_config(&state(), wide_context, config).unwrap();
        for value in 0..2_000u64 {
            builder
                .push(TextV4Mutation {
                    node_id: node(value + 1),
                    lsn: value + 1,
                    before: None,
                    after: Some(super::super::TextV4Payload {
                        text: format!("norma {value}"),
                        filters: BTreeMap::from([
                            (
                                "codigo".into(),
                                SearchFilterValue::String(format!("codigo-{value:06}")),
                            ),
                            ("vigente".into(), SearchFilterValue::Bool(value % 2 == 0)),
                        ]),
                    }),
                })
                .unwrap();
        }
        let artifact = builder.finish().unwrap().unwrap();
        assert_eq!(
            artifact.output.segment.complete_filter_properties,
            vec!["vigente".to_owned()]
        );
        assert_eq!(artifact.metrics.omitted_filter_properties, 1);
        assert_eq!(artifact.metrics.filter_value_count, 2);
    }

    /// The production shape behind a stuck flush: an explicitly indexed,
    /// non-unique identifier (thousands of distinct values per flush) next to
    /// a low-cardinality status, both native filters of one text index.
    #[tokio::test]
    async fn high_cardinality_filter_is_omitted_while_low_cardinality_filter_stays_exact() {
        let directory = tempfile::tempdir().unwrap();
        let mut mixed_context = context();
        mixed_context.complete_filter_properties = vec!["estado".into(), "id".into()];
        let config = TextV4ExternalBuildConfig {
            memory_budget_bytes: 2 * 1024 * 1024,
            spool_directory: Some(directory.path().into()),
            ..TextV4ExternalBuildConfig::default()
        };
        const DOCUMENTS: u64 = 5_000;
        let mut builder =
            TextV4ExternalBuilder::with_config(&state(), mixed_context, config.clone()).unwrap();
        for value in 0..DOCUMENTS {
            builder
                .push(TextV4Mutation {
                    node_id: node(value + 1),
                    lsn: value + 1,
                    before: None,
                    after: Some(super::super::TextV4Payload {
                        text: format!("articulo numero {value} de la norma"),
                        filters: BTreeMap::from([
                            (
                                "estado".into(),
                                SearchFilterValue::String(
                                    if value % 3 == 0 {
                                        "derogado"
                                    } else {
                                        "vigente"
                                    }
                                    .into(),
                                ),
                            ),
                            (
                                "id".into(),
                                SearchFilterValue::String(format!("art-{value:06}")),
                            ),
                        ]),
                    }),
                })
                .unwrap();
        }
        let artifact = builder.finish().unwrap().unwrap();
        assert_eq!(
            artifact.output.segment.complete_filter_properties,
            vec!["estado".to_owned()]
        );
        assert_eq!(artifact.metrics.omitted_filter_properties, 1);
        assert_eq!(artifact.metrics.filter_value_count, 2);
        assert_eq!(artifact.output.segment.live_payload_count, DOCUMENTS);
        assert!(artifact.metrics.peak_logical_memory_bytes <= config.memory_budget_bytes);

        // The object opens against its own segment reference, and the kept
        // filter remains exact.
        let reader = open_artifact(artifact).await;
        assert!(reader.supports_filter_property("estado"));
        assert!(!reader.supports_filter_property("id"));
    }

    fn generic_corpus_config(budget: usize, directory: &Path) -> TextV4ExternalBuildConfig {
        TextV4ExternalBuildConfig {
            memory_budget_bytes: budget,
            spool_directory: Some(directory.into()),
            max_filter_distinct_per_property: 8,
            wire: TextV4BuildOptions {
                postings_per_block: 8,
                terms_per_dictionary_block: 4,
                compression_level: 1,
            },
        }
    }

    /// Build a synthetic corpus of `documents` rows over a small vocabulary
    /// and return the artifact bytes with the build metrics.
    fn build_generic_corpus(
        budget: usize,
        documents: u64,
    ) -> (Vec<u8>, TextV4ExternalBuildMetrics) {
        const VOCABULARY: u64 = 400;
        let directory = tempfile::tempdir().unwrap();
        let context = TextV4BuildContext {
            analyzer: crate::text::TextAnalyzer::default(),
            sst_id: Uuid::from_u128(502),
            event_ranges: vec![SearchEventRange::new(1, documents)],
            complete_filter_properties: vec!["flag".into()],
        };
        let mut builder = TextV4ExternalBuilder::with_config(
            &state(),
            context,
            generic_corpus_config(budget, directory.path()),
        )
        .unwrap();
        for value in 1..=documents {
            let text = (0..8u64)
                .map(|slot| format!("w{}", (value * 7 + slot * 13) % VOCABULARY))
                .collect::<Vec<_>>()
                .join(" ");
            builder
                .push(TextV4Mutation {
                    node_id: node(value),
                    lsn: value,
                    before: None,
                    after: Some(super::super::TextV4Payload {
                        text,
                        filters: BTreeMap::from([(
                            "flag".into(),
                            SearchFilterValue::Bool(value % 3 == 0),
                        )]),
                    }),
                })
                .unwrap();
        }
        let mut artifact = builder.finish().unwrap().unwrap();
        let mut body = Vec::new();
        artifact.file.read_to_end(&mut body).unwrap();
        assert_eq!(body.len() as u64, artifact.len);
        (body, artifact.metrics)
    }

    /// 3.8 W3 measurement, not a check: time an FT4 base build over a real
    /// corpus (`NAMIDB_W3_CORPUS`: JSON lines with a `text` field, first
    /// `NAMIDB_W3_DOCS` of them) by phase, with the production build options
    /// and memory budget. Prints the artifact's xxh3 so two builds can be
    /// compared byte for byte.
    #[test]
    #[ignore = "measurement; needs NAMIDB_W3_CORPUS"]
    fn w3_corpus_build_timing() {
        use std::io::BufRead;
        use std::time::Instant;
        let path = std::env::var("NAMIDB_W3_CORPUS").expect("NAMIDB_W3_CORPUS");
        let limit = std::env::var("NAMIDB_W3_DOCS")
            .ok()
            .and_then(|value| value.parse::<usize>().ok())
            .unwrap_or(200_000);
        let texts = std::io::BufReader::new(File::open(path).unwrap())
            .lines()
            .take(limit)
            .map(|line| {
                let value: serde_json::Value = serde_json::from_str(&line.unwrap()).unwrap();
                value["text"].as_str().unwrap().to_owned()
            })
            .collect::<Vec<_>>();
        let directory = tempfile::tempdir_in(
            std::env::var("NAMIDB_W3_SPOOL").unwrap_or_else(|_| "/tmp".into()),
        )
        .unwrap();
        let analyzer = crate::text::TextAnalyzer::default();
        let context = TextV4BuildContext {
            analyzer,
            sst_id: Uuid::from_u128(502),
            event_ranges: vec![SearchEventRange::new(1, texts.len() as u64)],
            complete_filter_properties: Vec::new(),
        };
        let config = TextV4ExternalBuildConfig {
            spool_directory: Some(directory.path().into()),
            ..TextV4ExternalBuildConfig::default()
        };
        let started = Instant::now();
        let prepared = texts
            .iter()
            .map(|text| {
                super::super::TextV4PreparedPayload::new(
                    &super::super::TextV4Payload {
                        text: text.clone(),
                        filters: BTreeMap::new(),
                    },
                    analyzer,
                )
                .unwrap()
            })
            .collect::<Vec<_>>();
        let tokenize = started.elapsed();
        let tokens = prepared.iter().map(|p| p.token_count()).sum::<usize>();
        let started = Instant::now();
        let mut builder = TextV4ExternalBuilder::with_config(&state(), context, config).unwrap();
        for (index, payload) in prepared.into_iter().enumerate() {
            builder
                .push_prepared(
                    node(index as u64 + 1),
                    index as u64 + 1,
                    None,
                    Some(payload),
                )
                .unwrap();
        }
        let push = started.elapsed();
        let started = Instant::now();
        let mut artifact = builder.finish().unwrap().unwrap();
        let finish = started.elapsed();
        let mut body = Vec::new();
        artifact.file.read_to_end(&mut body).unwrap();
        eprintln!(
            "W3 corpus build: docs={} tokens={tokens} tokenize_ms={} push_ms={} finish_ms={} \
             bytes={} xxh3={:016x} metrics={:?}",
            texts.len(),
            tokenize.as_millis(),
            push.as_millis(),
            finish.as_millis(),
            body.len(),
            xxhash_rust::xxh3::xxh3_64(&body),
            artifact.metrics
        );
    }

    /// 3.8 W3: a spill of the term-grouped buffer writes the same run bytes
    /// as sorting the records one by one (3.7), whatever order the records
    /// of a term arrived in and whatever their kinds.
    #[test]
    fn the_term_grouped_spill_writes_the_one_by_one_sorted_run() {
        fn run_bytes(write: impl FnOnce(&mut RunWriter)) -> Vec<u8> {
            let directory = tempfile::tempdir().unwrap();
            let spool = SpoolFactory::new(Some(directory.path().into()));
            let mut writer = RunWriter::new(&spool).unwrap();
            write(&mut writer);
            let run = writer.finish().unwrap();
            let mut body = Vec::new();
            run.file.unwrap().read_to_end(&mut body).unwrap();
            body
        }
        let mut state = 0x9E37_79B9_7F4A_7C15u64;
        let mut next = move |bound: u64| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state % bound
        };
        let mut records = Vec::new();
        let mut seen = BTreeSet::new();
        for doc in 0..400u64 {
            let doc_len = 1 + next(12) as u32;
            for position in 0..doc_len {
                let term = format!("t{}", next(60));
                records.push(TermRecord::occurrence(term, doc, position, doc_len));
            }
            for _ in 0..next(3) {
                let term = format!("t{}", next(60));
                let delta = if next(2) == 0 { -1 } else { 1 };
                let record = TermRecord {
                    term,
                    kind: TermRecordKind::Df {
                        event: next(50),
                        delta,
                    },
                };
                if seen.insert((record.term.clone(), format!("{:?}", record.kind))) {
                    records.push(record);
                }
            }
            if next(4) == 0 {
                records.push(TermRecord::filter(
                    format!("{FILTER_KEY_PREFIX}{}", next(5)),
                    doc,
                ));
            }
        }
        // Out of arrival order too: the grouped buffer must sort, not trust.
        let mut shuffled = records.clone();
        for index in (1..shuffled.len()).rev() {
            shuffled.swap(index, next(index as u64 + 1) as usize);
        }
        let mut sorted = records.clone();
        sorted.sort_unstable();
        let expected = run_bytes(|writer| {
            for record in &sorted {
                writer.push(record).unwrap();
            }
        });
        for input in [records, shuffled] {
            let mut buffer = TermBuffer::default();
            for record in &input {
                assert!(buffer.projected_bytes(&record.term) >= buffer.bytes());
                buffer.push(&record.term, record.kind.clone());
            }
            let actual = run_bytes(|writer| buffer.write_sorted(writer).unwrap());
            assert!(
                actual == expected,
                "the grouped spill changed the run bytes"
            );
        }

        // A repeated record still fails the spill.
        let mut buffer = TermBuffer::default();
        let kind = TermRecordKind::Filter { ordinal: 1 };
        buffer.push("k", kind.clone());
        buffer.push("k", kind);
        let directory = tempfile::tempdir().unwrap();
        let spool = SpoolFactory::new(Some(directory.path().into()));
        let mut writer = RunWriter::new(&spool).unwrap();
        assert!(buffer.write_sorted(&mut writer).is_err());
    }

    #[test]
    fn many_tiny_runs_merge_to_the_single_run_artifact() {
        // 3.8 W3: the term-grouped sort buffer holds about 1.3x the records
        // of this corpus per run that 3.7's did, so it takes more documents
        // to spill past the fan-in.
        const DOCUMENTS: u64 = 16_000;
        let (expected, single) = build_generic_corpus(256 * 1024 * 1024, DOCUMENTS);
        assert_eq!(single.initial_run_count, 1, "{single:?}");
        assert_eq!(single.run_merge_count, 0, "{single:?}");

        let (actual, metrics) = build_generic_corpus(MIN_MEMORY_BUDGET_BYTES, DOCUMENTS);
        assert!(
            metrics.initial_run_count > MERGE_FAN_IN as u64,
            "the corpus must spill more runs than the merge fan-in: {metrics:?}"
        );
        assert!(metrics.run_merge_count > 0, "{metrics:?}");
        assert!(
            metrics.peak_logical_memory_bytes <= MIN_MEMORY_BUDGET_BYTES,
            "{metrics:?}"
        );
        assert!(actual == expected, "multi-pass merge changed the artifact");
    }

    #[test]
    fn runs_within_fan_in_are_written_once() {
        // Regression: the binary-counter run levels rewrote every spilled byte
        // once per level, so a build that spilled 18 runs wrote ~5x its data
        // to scratch. Runs within the fan-in are now read once by the final
        // merge, which streams into the artifact: scratch stays ~1x the data.
        const DOCUMENTS: u64 = 10_000;
        // 1 MiB leaves the merge readers enough memory for the full fan-in.
        const BUDGET: usize = 1024 * 1024;
        let (expected, reference) = build_generic_corpus(256 * 1024 * 1024, DOCUMENTS);
        assert_eq!(reference.initial_run_count, 1, "{reference:?}");
        let (actual, metrics) = build_generic_corpus(BUDGET, DOCUMENTS);
        eprintln!(
            "initial_runs={} run_merges={} scratch_bytes={} single_run_scratch_bytes={}",
            metrics.initial_run_count,
            metrics.run_merge_count,
            metrics.spool_bytes_written,
            reference.spool_bytes_written
        );
        assert!(metrics.initial_run_count > 8, "{metrics:?}");
        assert!(
            metrics.initial_run_count <= MERGE_FAN_IN as u64,
            "{metrics:?}"
        );
        assert_eq!(metrics.run_merge_count, 0, "{metrics:?}");
        // The single-run build writes every record once plus the dictionary
        // and filter staging spools; many runs add only per-run framing.
        assert!(
            metrics.spool_bytes_written * 4 <= reference.spool_bytes_written * 5,
            "scratch {} exceeds 1.25x the single-run build's {} bytes",
            metrics.spool_bytes_written,
            reference.spool_bytes_written
        );
        assert!(metrics.peak_logical_memory_bytes <= BUDGET, "{metrics:?}");
        assert!(actual == expected, "the k-way merge changed the artifact");
    }
}

/// Checkpoint and resume of node-corpus base builds (3.6, see
/// `crate::search_build`): a resumed build is byte-identical to an
/// uninterrupted one.
#[cfg(test)]
mod checkpoint_tests {
    use std::sync::Arc;

    use object_store::{ObjectStore, ObjectStoreExt, PutPayload};
    use proptest::prelude::*;
    use uuid::Uuid;

    use super::*;
    use crate::search_lsm::{SearchEventRange, SearchLsmKind, SearchLsmStatus};

    const VOCABULARY: u64 = 300;

    fn node(value: u64) -> [u8; 16] {
        let mut id = [0; 16];
        id[8..].copy_from_slice(&value.to_be_bytes());
        id
    }

    fn state() -> SearchLsmState {
        SearchLsmState {
            index_name: "doc_body".into(),
            kind: SearchLsmKind::Text,
            catalog_signature: "doc-catalog".into(),
            generation_id: Uuid::from_u128(901),
            status: SearchLsmStatus::Active,
            ..SearchLsmState::default()
        }
    }

    fn context(documents: u64) -> TextV4BuildContext {
        TextV4BuildContext {
            analyzer: crate::text::TextAnalyzer::default(),
            sst_id: Uuid::from_u128(902),
            event_ranges: vec![SearchEventRange::new(0, documents + 1)],
            complete_filter_properties: vec!["active".into()],
        }
    }

    fn config(budget: usize, directory: &Path) -> TextV4ExternalBuildConfig {
        TextV4ExternalBuildConfig {
            memory_budget_bytes: budget,
            spool_directory: Some(directory.into()),
            max_filter_distinct_per_property: 8,
            wire: TextV4BuildOptions {
                postings_per_block: 8,
                terms_per_dictionary_block: 4,
                compression_level: 1,
            },
        }
    }

    fn mutation(value: u64) -> TextV4Mutation {
        let words = 3 + value % 9;
        let text = (0..words)
            .map(|slot| format!("w{}", (value * 7 + slot * 13) % VOCABULARY))
            .collect::<Vec<_>>()
            .join(" ");
        TextV4Mutation {
            node_id: node(value * 3 + 1),
            lsn: value + 10,
            before: None,
            after: Some(super::super::TextV4Payload {
                text,
                filters: BTreeMap::from([(
                    "active".into(),
                    SearchFilterValue::Bool(value.is_multiple_of(4)),
                )]),
            }),
        }
    }

    struct Durable {
        runtime: tokio::runtime::Runtime,
        store: Arc<dyn ObjectStore>,
        docs: Vec<u8>,
        uploads: u64,
    }

    impl Durable {
        fn new() -> Self {
            Self {
                runtime: tokio::runtime::Builder::new_multi_thread()
                    .worker_threads(2)
                    .enable_all()
                    .build()
                    .unwrap(),
                store: Arc::new(object_store::memory::InMemory::new()),
                docs: Vec::new(),
                uploads: 0,
            }
        }

        /// What a checkpoint does to the builder: spill, upload every local
        /// run (dropping its spool file), append the new documents.
        fn checkpoint(&mut self, builder: &mut TextV4ExternalBuilder) -> Vec<(RemoteRun, u64)> {
            builder.checkpoint_spill().unwrap();
            for upload in builder.runs_to_upload().unwrap() {
                let RunUpload {
                    index,
                    mut file,
                    len,
                    payload_xxh3,
                } = upload;
                file.rewind().unwrap();
                let mut body = Vec::new();
                file.read_to_end(&mut body).unwrap();
                assert_eq!(body.len() as u64, len);
                self.uploads += 1;
                let path = object_store::path::Path::from(format!("b/{}.run", self.uploads));
                self.runtime
                    .block_on(self.store.put(&path, PutPayload::from(body)))
                    .unwrap();
                let remote = RemoteRun {
                    store: self.store.clone(),
                    path,
                    len,
                    handle: self.runtime.handle().clone(),
                };
                builder
                    .adopt_remote(index, remote, payload_xxh3, false)
                    .unwrap();
            }
            let (mut documents, len, digest) =
                builder.copy_documents(self.docs.len() as u64).unwrap();
            let mut tail = Vec::new();
            documents.read_to_end(&mut tail).unwrap();
            assert_eq!(tail.len() as u64, len);
            assert_eq!(xxhash_rust::xxh3::xxh3_64(&tail), digest);
            self.docs.extend_from_slice(&tail);
            builder
                .durable_runs()
                .expect("every run is durable after a checkpoint")
                .into_iter()
                .map(|(remote, digest)| (remote.clone(), digest))
                .collect()
        }
    }

    fn finish_bytes(builder: TextV4ExternalBuilder) -> (Vec<u8>, TextV4BuildOutput) {
        let mut artifact = builder.finish().unwrap().unwrap();
        let mut body = Vec::new();
        artifact.file.read_to_end(&mut body).unwrap();
        (body, artifact.output)
    }

    fn uninterrupted(documents: u64, budget: usize) -> (Vec<u8>, TextV4BuildOutput) {
        let directory = tempfile::tempdir().unwrap();
        let mut builder = TextV4ExternalBuilder::with_config_base(
            &state(),
            context(documents),
            config(budget, directory.path()),
        )
        .unwrap();
        for value in 1..=documents {
            builder.push(mutation(value)).unwrap();
        }
        finish_bytes(builder)
    }

    /// The same corpus, stopped and resumed after each document count in
    /// `stops`, plus checkpoints without a stop at `checkpoints`.
    fn resumed(
        documents: u64,
        budget: usize,
        stops: &[u64],
        checkpoints: &[u64],
    ) -> (Vec<u8>, TextV4BuildOutput, Durable) {
        let directory = tempfile::tempdir().unwrap();
        let mut durable = Durable::new();
        let mut builder = TextV4ExternalBuilder::with_config_base(
            &state(),
            context(documents),
            config(budget, directory.path()),
        )
        .unwrap();
        for value in 1..=documents {
            builder.push(mutation(value)).unwrap();
            if checkpoints.contains(&value) {
                durable.checkpoint(&mut builder);
            }
            if stops.contains(&value) {
                let runs = durable.checkpoint(&mut builder);
                let counters = builder.base_counters();
                drop(builder);
                builder = TextV4ExternalBuilder::resume_base(
                    &state(),
                    context(documents),
                    config(budget, directory.path()),
                    runs,
                    &mut durable.docs.as_slice(),
                    durable.docs.len() as u64,
                    counters,
                )
                .unwrap();
            }
        }
        let (body, output) = finish_bytes(builder);
        (body, output, durable)
    }

    #[test]
    fn a_resumed_build_is_byte_identical_with_many_runs_and_folds() {
        const DOCUMENTS: u64 = 6_000;
        let (expected, expected_output) = uninterrupted(DOCUMENTS, MIN_MEMORY_BUDGET_BYTES);
        let (actual, output, durable) = resumed(
            DOCUMENTS,
            MIN_MEMORY_BUDGET_BYTES,
            &[1_000, 2_500, 5_999],
            &[300, 1_700, 4_000],
        );
        assert!(
            durable.uploads > MERGE_FAN_IN_FOR_TESTS,
            "the corpus must spill runs past the fan-in so remote runs fold: {}",
            durable.uploads
        );
        assert_eq!(output, expected_output);
        assert!(actual == expected, "resumed artifact differs");
    }

    const MERGE_FAN_IN_FOR_TESTS: u64 = 16;

    #[test]
    fn a_resume_at_the_end_of_the_scan_only_merges() {
        const DOCUMENTS: u64 = 1_200;
        let budget = 1024 * 1024;
        let (expected, _) = uninterrupted(DOCUMENTS, budget);
        let (actual, _, _) = resumed(DOCUMENTS, budget, &[DOCUMENTS], &[]);
        assert!(actual == expected);
        let (actual, _, _) = resumed(DOCUMENTS, budget, &[1], &[]);
        assert!(actual == expected);
    }

    proptest! {
        #![proptest_config(ProptestConfig { cases: 12, ..ProptestConfig::default() })]
        #[test]
        fn any_checkpoint_position_resumes_to_the_same_artifact(
            documents in 50u64..1_500,
            first in 0.0f64..1.0,
            second in 0.0f64..1.0,
            small_budget in any::<bool>(),
        ) {
            let budget = if small_budget { MIN_MEMORY_BUDGET_BYTES } else { 4 * 1024 * 1024 };
            let at = |fraction: f64| ((documents as f64 * fraction) as u64).clamp(1, documents);
            let (expected, expected_output) = uninterrupted(documents, budget);
            let (actual, output, _) = resumed(documents, budget, &[at(first)], &[at(second)]);
            prop_assert_eq!(output, expected_output);
            prop_assert!(actual == expected);
        }
    }

    #[test]
    fn resume_refuses_documents_that_disagree_with_the_checkpoint() {
        let directory = tempfile::tempdir().unwrap();
        let mut durable = Durable::new();
        let mut builder = TextV4ExternalBuilder::with_config_base(
            &state(),
            context(100),
            config(1024 * 1024, directory.path()),
        )
        .unwrap();
        for value in 1..=40 {
            builder.push(mutation(value)).unwrap();
        }
        let runs = durable.checkpoint(&mut builder);
        let counters = builder.base_counters();
        let resume = |docs: &[u8], counters: TextV4BaseCounters| {
            TextV4ExternalBuilder::resume_base(
                &state(),
                context(100),
                config(1024 * 1024, directory.path()),
                runs.clone(),
                &mut &docs[..],
                docs.len() as u64,
                counters,
            )
        };
        assert!(resume(&durable.docs, counters).is_ok());
        // Recorded counters that the stream does not reproduce.
        let mut wrong = counters;
        wrong.total_len += 1;
        assert!(matches!(
            resume(&durable.docs, wrong),
            Err(Error::Precondition(_))
        ));
        // A truncated stream.
        let short = &durable.docs[..durable.docs.len() - 40];
        assert!(resume(short, counters).is_err());
        // A partial record.
        let partial = &durable.docs[..durable.docs.len() - 3];
        assert!(resume(partial, counters).is_err());
        // Documents out of order.
        let mut swapped = durable.docs.clone();
        let record = super::super::DOC_RECORD_LEN as usize;
        let (first, rest) = swapped.split_at_mut(record);
        first.swap_with_slice(&mut rest[..record]);
        assert!(resume(&swapped, counters).is_err());
    }

    #[test]
    fn a_corrupt_or_missing_remote_run_fails_the_merge() {
        let directory = tempfile::tempdir().unwrap();
        let mut durable = Durable::new();
        let mut builder = TextV4ExternalBuilder::with_config_base(
            &state(),
            context(400),
            config(MIN_MEMORY_BUDGET_BYTES, directory.path()),
        )
        .unwrap();
        for value in 1..=400 {
            builder.push(mutation(value)).unwrap();
        }
        let runs = durable.checkpoint(&mut builder);
        let counters = builder.base_counters();
        drop(builder);
        let (path, len) = (runs[0].0.path.clone(), runs[0].0.len);
        let mut body = durable
            .runtime
            .block_on(async { durable.store.get(&path).await.unwrap().bytes().await })
            .unwrap()
            .to_vec();
        // Flip one payload byte: crc and digest both catch it at the run end.
        let at = usize::try_from(len - 2).unwrap();
        body[at] ^= 0x01;
        durable
            .runtime
            .block_on(durable.store.put(&path, PutPayload::from(body)))
            .unwrap();
        let resumed = TextV4ExternalBuilder::resume_base(
            &state(),
            context(400),
            config(MIN_MEMORY_BUDGET_BYTES, directory.path()),
            runs.clone(),
            &mut durable.docs.as_slice(),
            durable.docs.len() as u64,
            counters,
        )
        .unwrap();
        assert!(
            resumed.finish().is_err(),
            "a corrupt run must fail the build"
        );

        durable
            .runtime
            .block_on(durable.store.delete(&path))
            .unwrap();
        let resumed = TextV4ExternalBuilder::resume_base(
            &state(),
            context(400),
            config(MIN_MEMORY_BUDGET_BYTES, directory.path()),
            runs,
            &mut durable.docs.as_slice(),
            durable.docs.len() as u64,
            counters,
        )
        .unwrap();
        let error = resumed.finish().unwrap_err();
        assert!(
            crate::search_build::resume_failure_is_permanent(&error),
            "a missing chunk is permanent for the job: {error:?}"
        );
    }

    #[test]
    fn a_remote_run_reads_the_same_records_as_its_local_file() {
        let directory = tempfile::tempdir().unwrap();
        let spool = SpoolFactory::new(Some(directory.path().into()));
        let mut records = (0..5_000u64)
            .map(|value| {
                TermRecord::occurrence(
                    format!("t{}", value % 97),
                    value / 97,
                    (value % 7) as u32,
                    8,
                )
            })
            .collect::<Vec<_>>();
        records.sort_unstable();
        records.dedup_by(|a, b| a.same_key(b));
        let mut writer = RunWriter::new(&spool).unwrap();
        for record in &records {
            writer.push(record).unwrap();
        }
        let mut run = writer.finish().unwrap();
        let mut body = Vec::new();
        run.file.as_mut().unwrap().read_to_end(&mut body).unwrap();
        let durable = Durable::new();
        let path = object_store::path::Path::from("b/x.run");
        durable
            .runtime
            .block_on(durable.store.put(&path, PutPayload::from(body)))
            .unwrap();
        let remote = RunFile {
            file: None,
            remote: Some(RemoteRun {
                store: durable.store.clone(),
                path,
                len: run.len,
                handle: durable.runtime.handle().clone(),
            }),
            len: run.len,
            payload_xxh3: run.payload_xxh3,
        };
        let read_all = |run: RunFile, buffer: usize| {
            let mut reader = RunReader::open(run, 1 << 20, buffer).unwrap();
            let mut out = Vec::new();
            while let Some(record) = reader.next().unwrap() {
                out.push(record);
            }
            assert!(reader.verified);
            out
        };
        let local = read_all(run, 4096);
        assert_eq!(local, records);
        assert_eq!(read_all(remote, 8192), records);
    }
}
