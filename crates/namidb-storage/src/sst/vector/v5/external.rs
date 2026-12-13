//! Bounded-memory external builder for [`super::VectorV5Reader`].
//!
//! Compaction already produces authoritative winners in `NodeId` order. This
//! collector makes that ordering part of its contract: [`push`](VectorV5ExternalCollector::push)
//! rejects duplicates and out-of-order IDs, eliminating a corpus-sized sort.
//! Rows are checksummed into a scratch spool. `finish` recursively scans and
//! partitions that spool, retaining only `O(dim)`, a bounded quantile sample,
//! and one output page in memory.

use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet, BinaryHeap};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use bincode::Options;
use crc32fast::Hasher;
use namidb_core::quantize::quantize_i8;
use namidb_core::Value;
use tempfile::NamedTempFile;
use xxhash_rust::xxh3::xxh3_64;

use super::{
    encode_vector_filter_value, metric_name, validate_build_options, BlockRef, CentroidNode,
    Footer, NavPage, PageRef, RawFrameEncoder, VectorGraphBuildStats, VectorIndexDescriptor,
    VectorMetric, VectorV5BuildOptions, FORMAT_VERSION, MAGIC_V5, MAX_COMPRESSED_BLOCK_BYTES,
    MAX_FOOTER_BYTES, MAX_RAW_BLOCK_BYTES, TRAILER_MAGIC,
};
use crate::error::Error;

const SPOOL_MAGIC: &[u8; 8] = b"NV5SPL01";
const SPOOL_HEADER_LEN: u64 = 12;
const DEFAULT_MEMORY_BYTES: usize = 256 * 1024 * 1024;
const DEFAULT_SAMPLE_ROWS: usize = 16_384;
const MIN_MEMORY_BYTES: usize = 64 * 1024;
const MAX_EXTERNAL_BRANCH_FACTOR: usize = 64;
const MAX_FILTER_COMPONENT_BYTES: usize = 16 * 1024 * 1024;
const MAX_FILTERS_PER_ROW: usize = 65_536;
const MAX_PARTITION_DEPTH: usize = 64;

/// Explicit scratch and memory controls for an external vector build.
///
/// Production callers normally use [`Self::from_env`]. Tests should pass an
/// explicit configuration and never mutate process-global environment.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VectorV5ExternalBuildConfig {
    pub scratch_dir: PathBuf,
    pub memory_budget_bytes: usize,
    pub quantile_sample_rows: usize,
}

impl Default for VectorV5ExternalBuildConfig {
    fn default() -> Self {
        Self {
            scratch_dir: crate::sst::paged_index::default_spool_dir()
                .unwrap_or_else(std::env::temp_dir),
            memory_budget_bytes: DEFAULT_MEMORY_BYTES,
            quantile_sample_rows: DEFAULT_SAMPLE_ROWS,
        }
    }
}

impl VectorV5ExternalBuildConfig {
    /// Read `NAMIDB_INDEX_BUILD_SPOOL_DIR` (index-specific override),
    /// `NAMIDB_COMPACTION_SPOOL_DIR` (legacy/requested alias), then the engine
    /// wide spool dir the default already resolved, plus
    /// `NAMIDB_INDEX_BUILD_MEMORY_BYTES`.
    pub fn from_env() -> Result<Self, Error> {
        let mut config = Self::default();
        if let Some(path) = std::env::var_os("NAMIDB_INDEX_BUILD_SPOOL_DIR")
            .or_else(|| std::env::var_os("NAMIDB_COMPACTION_SPOOL_DIR"))
        {
            config.scratch_dir = PathBuf::from(path);
        }
        if let Ok(raw) = std::env::var("NAMIDB_INDEX_BUILD_MEMORY_BYTES") {
            config.memory_budget_bytes = raw.parse::<usize>().map_err(|error| {
                Error::invariant(format!(
                    "NAMIDB_INDEX_BUILD_MEMORY_BYTES must be an integer: {error}"
                ))
            })?;
        }
        config.validate()?;
        Ok(config)
    }

    fn validate(&self) -> Result<(), Error> {
        if self.memory_budget_bytes < MIN_MEMORY_BYTES {
            return Err(Error::invariant(format!(
                "vector v5 external memory budget {} is below the minimum {MIN_MEMORY_BYTES}",
                self.memory_budget_bytes
            )));
        }
        if self.quantile_sample_rows < 2 {
            return Err(Error::invariant(
                "vector v5 external quantile_sample_rows must be at least 2",
            ));
        }
        std::fs::create_dir_all(&self.scratch_dir).map_err(|error| {
            Error::invariant(format!(
                "cannot create vector v5 spool directory {}: {error}",
                self.scratch_dir.display()
            ))
        })?;
        if !self.scratch_dir.is_dir() {
            return Err(Error::invariant(format!(
                "vector v5 spool path {} is not a directory",
                self.scratch_dir.display()
            )));
        }
        Ok(())
    }
}

/// Logical resource counters from a completed external build.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct VectorV5ExternalBuildMetrics {
    pub input_rows: u64,
    pub indexed_rows: u64,
    pub page_count: u64,
    pub partition_count: u64,
    pub max_partition_depth: usize,
    pub peak_sample_rows: usize,
    /// Conservative accounting of builder-owned live allocations. It excludes
    /// the caller-owned vector passed to `push` and OS page cache.
    pub peak_logical_memory_bytes: usize,
    /// Peak transient scan/sample/page workspace, excluding the final compact
    /// footer metadata. This value is independent of corpus cardinality.
    pub peak_working_memory_bytes: usize,
    /// Final centroid tree + page directory retained by the reader.
    pub resident_metadata_bytes: usize,
    pub scratch_bytes_written: u64,
    pub artifact_bytes_written: u64,
    pub effective_target_rows_per_page: usize,
    /// Bytes of the RaBitQ section (page blocks, directory and locator).
    pub rabitq_section_bytes: u64,
    /// 3.8 W5: threads that built subtrees (1 = the serial build). The
    /// working-memory peaks above are per thread; the thread count is
    /// chosen so that threads x the per-thread bound stays within the
    /// budget.
    pub build_threads: usize,
}

impl VectorV5ExternalBuildMetrics {
    fn observe_working(&mut self, bytes: usize) {
        self.peak_working_memory_bytes = self.peak_working_memory_bytes.max(bytes);
        self.peak_logical_memory_bytes = self
            .peak_logical_memory_bytes
            .max(self.resident_metadata_bytes.saturating_add(bytes));
    }
}

/// Seekable, unlinked temporary artifact ready for upload to object storage.
#[derive(Debug)]
pub struct VectorV5ExternalArtifact {
    pub file: File,
    pub len: u64,
    pub stats: VectorGraphBuildStats,
    pub metrics: VectorV5ExternalBuildMetrics,
}

impl VectorV5ExternalArtifact {
    /// Rewind before handing the file to a streaming uploader.
    pub fn rewind(&mut self) -> Result<(), Error> {
        self.file.seek(SeekFrom::Start(0))?;
        Ok(())
    }
}

/// Winner-stream collector. IDs must be strictly increasing.
pub struct VectorV5ExternalCollector {
    config: VectorV5ExternalBuildConfig,
    spool: NamedTempFile,
    dim: Option<usize>,
    input_rows: u64,
    last_id: Option<[u8; 16]>,
    filter_properties: BTreeSet<String>,
    filter_property_bytes: usize,
    max_record_wire_bytes: usize,
    peak_logical_memory_bytes: usize,
    scratch_bytes_written: u64,
    /// 3.8 W5: threads for `finish` set by the caller (tests, benchmarks);
    /// `None` reads `NAMIDB_VECTOR_BUILD_THREADS` and takes only free
    /// build slots.
    build_threads: Option<usize>,
    /// 3.8 W5: the first NodeId and the all-zero rows in the spool. With no
    /// all-zero row (or a metric that keeps them) the spool is the root
    /// partition as it is, instead of a copy.
    first_id: Option<[u8; 16]>,
    zero_rows: u64,
}

impl std::fmt::Debug for VectorV5ExternalCollector {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("VectorV5ExternalCollector")
            .field("scratch_dir", &self.config.scratch_dir)
            .field("memory_budget_bytes", &self.config.memory_budget_bytes)
            .field("dim", &self.dim)
            .field("input_rows", &self.input_rows)
            .finish_non_exhaustive()
    }
}

impl VectorV5ExternalCollector {
    /// Create an authoritative clustered V5 base builder.
    ///
    /// V5 has no delta wire mode: every completed artifact is an absolute
    /// snapshot of the NodeId-sorted winners streamed through [`Self::push`].
    /// This explicit constructor lets Search-LSM compaction and acceptance
    /// fixtures state that contract without routing a base through the VG6
    /// delta builder. It is otherwise identical to [`Self::new`] and preserves
    /// the same bounded-memory, scratch, metrics, and footer validation
    /// guarantees.
    pub fn new_base(config: VectorV5ExternalBuildConfig) -> Result<Self, Error> {
        Self::new(config)
    }

    pub fn new(config: VectorV5ExternalBuildConfig) -> Result<Self, Error> {
        config.validate()?;
        let spool = new_named_spool(&config.scratch_dir)?;
        Ok(Self {
            config,
            spool,
            dim: None,
            input_rows: 0,
            last_id: None,
            filter_properties: BTreeSet::new(),
            filter_property_bytes: 0,
            max_record_wire_bytes: 0,
            peak_logical_memory_bytes: 0,
            scratch_bytes_written: 0,
            build_threads: None,
            first_id: None,
            zero_rows: 0,
        })
    }

    /// 3.8 W5: build with exactly `threads` threads (at most what the
    /// memory budget funds), without taking build slots. The artifact is
    /// byte-identical for every thread count.
    pub fn set_build_threads(&mut self, threads: usize) {
        self.build_threads = Some(threads.max(1));
    }

    /// Append one authoritative winner.
    ///
    /// `filters` may contain String, Bool, or Null. Null creates no posting;
    /// other value types are rejected so a caller cannot silently believe a
    /// numeric predicate was materialised by the current typed-key format.
    pub fn push(
        &mut self,
        id: [u8; 16],
        vector: &[f32],
        filters: &BTreeMap<String, Value>,
    ) -> Result<(), Error> {
        if let Some(last) = self.last_id {
            if id <= last {
                return Err(Error::invariant(
                    "vector v5 external winner stream must be strictly NodeId ascending",
                ));
            }
        }
        if vector.is_empty() {
            return Err(Error::invariant(
                "vector v5 external rows cannot have dimension zero",
            ));
        }
        if vector.iter().any(|component| !component.is_finite()) {
            return Err(Error::invariant(
                "vector v5 external row contains a non-finite component",
            ));
        }
        match self.dim {
            None => {
                self.dim = Some(vector.len());
                write_spool_header(self.spool.as_file_mut(), vector.len())?;
                self.scratch_bytes_written =
                    self.scratch_bytes_written.saturating_add(SPOOL_HEADER_LEN);
            }
            Some(dim) if dim != vector.len() => {
                return Err(Error::invariant(format!(
                    "vector v5 external row dimension {} != first row dimension {dim}",
                    vector.len()
                )));
            }
            Some(_) => {}
        }

        let (encoded_filters, observed_properties) = encode_filters(filters)?;
        let payload = encode_record_payload(id, vector, &encoded_filters)?;
        let new_property_bytes = observed_properties
            .iter()
            .filter(|property| !self.filter_properties.contains(*property))
            .map(|property| {
                property
                    .len()
                    .saturating_add(std::mem::size_of::<String>() + 48)
            })
            .sum::<usize>();
        let projected_property_bytes = self
            .filter_property_bytes
            .saturating_add(new_property_bytes);
        let wire_bytes = payload
            .len()
            .checked_add(8)
            .ok_or_else(|| Error::invariant("vector v5 spool record size overflows"))?;
        if wire_bytes.saturating_add(projected_property_bytes) > self.config.memory_budget_bytes {
            return Err(Error::invariant(format!(
                "vector v5 spool row + filter schema requires {} bytes, above the configured \
                 memory budget {}",
                wire_bytes.saturating_add(projected_property_bytes),
                self.config.memory_budget_bytes
            )));
        }
        write_record_payload(self.spool.as_file_mut(), &payload)?;
        self.first_id.get_or_insert(id);
        if vector.iter().all(|component| *component == 0.0) {
            self.zero_rows += 1;
        }
        for property in observed_properties {
            self.filter_properties.insert(property);
        }
        self.filter_property_bytes = projected_property_bytes;
        self.max_record_wire_bytes = self.max_record_wire_bytes.max(wire_bytes);
        self.peak_logical_memory_bytes = self.peak_logical_memory_bytes.max(
            payload
                .capacity()
                .saturating_add(self.filter_property_bytes),
        );
        self.scratch_bytes_written = self.scratch_bytes_written.saturating_add(wire_bytes as u64);
        self.input_rows = self
            .input_rows
            .checked_add(1)
            .ok_or_else(|| Error::invariant("vector v5 external input count overflows"))?;
        self.last_id = Some(id);
        Ok(())
    }

    pub fn input_rows(&self) -> u64 {
        self.input_rows
    }

    /// Convert the spool into one range-readable V5 artifact.
    pub fn finish(
        mut self,
        desc: &VectorIndexDescriptor,
        options: VectorV5BuildOptions,
    ) -> Result<Option<VectorV5ExternalArtifact>, Error> {
        validate_build_options(desc, options)?;
        if options.branch_factor > MAX_EXTERNAL_BRANCH_FACTOR {
            return Err(Error::invariant(format!(
                "vector v5 external branch_factor {} exceeds the file-descriptor-safe maximum \
                 {MAX_EXTERNAL_BRANCH_FACTOR}",
                options.branch_factor
            )));
        }
        let Some(dim) = self.dim else {
            return Ok(None);
        };
        if dim != desc.dim as usize {
            return Err(Error::invariant(format!(
                "vector v5 external spool dimension {dim} != descriptor dimension {}",
                desc.dim
            )));
        }
        self.spool.as_file_mut().flush()?;

        let mut metrics = VectorV5ExternalBuildMetrics {
            input_rows: self.input_rows,
            peak_logical_memory_bytes: self.peak_logical_memory_bytes,
            peak_working_memory_bytes: self.peak_logical_memory_bytes,
            scratch_bytes_written: self.scratch_bytes_written,
            ..VectorV5ExternalBuildMetrics::default()
        };
        let keeps_every_row = desc.metric != VectorMetric::Cosine || self.zero_rows == 0;
        let prepared = match (keeps_every_row, self.first_id, self.last_id) {
            // 3.8 W5: the spool already is the root partition.
            (true, Some(first), Some(last)) => {
                validate_spool_header(self.spool.as_file_mut(), dim)?;
                let bytes = self.spool.as_file_mut().seek(SeekFrom::End(0))?;
                let spool =
                    std::mem::replace(&mut self.spool, new_named_spool(&self.config.scratch_dir)?);
                Some((
                    Partition {
                        spool,
                        rows: self.input_rows,
                        bytes,
                        pending: Vec::new(),
                    },
                    first,
                    last,
                    self.max_record_wire_bytes,
                ))
            }
            _ => prepare_root_partition(
                &mut self.spool,
                &self.config.scratch_dir,
                dim,
                desc.metric,
                self.config.memory_budget_bytes,
                &mut metrics,
            )?,
        };
        let Some((root_partition, min_node_id, max_node_id, max_record_wire_bytes)) = prepared
        else {
            return Ok(None);
        };
        metrics.indexed_rows = root_partition.rows;

        let effective_target = effective_target_rows(
            options.target_rows_per_page,
            dim,
            max_record_wire_bytes.max(self.max_record_wire_bytes),
            self.config.memory_budget_bytes,
        )?;
        metrics.effective_target_rows_per_page = effective_target;
        let threads = resolve_build_threads(
            self.build_threads,
            dim,
            effective_target,
            max_record_wire_bytes.max(self.max_record_wire_bytes),
            self.config.memory_budget_bytes,
            root_partition.rows,
        );
        metrics.build_threads = threads.helpers() + 1;

        let mut artifact = tempfile::tempfile_in(&self.config.scratch_dir)?;
        artifact.write_all(MAGIC_V5)?;
        let rabitq = if super::rabitq::section_enabled() {
            Some(RabitqBuild {
                encoder: super::rabitq::Encoder::new(desc.metric, dim)?,
                section: super::rabitq::SectionBuilder::default(),
                spool: tempfile::tempfile_in(&self.config.scratch_dir)?,
                has_filters: !self.filter_properties.is_empty(),
            })
        } else {
            None
        };
        let mut context = ExternalBuildContext {
            config: &self.config,
            desc,
            options,
            effective_target,
            output: &mut artifact,
            nodes: Vec::new(),
            pages: Vec::new(),
            metadata_bytes: 0,
            metrics: &mut metrics,
            rabitq,
            threads,
        };
        let root = build_partition(root_partition, 0, &mut context)?;
        let nodes = std::mem::take(&mut context.nodes);
        let pages = std::mem::take(&mut context.pages);
        let rabitq = context.rabitq.take();
        drop(context);
        if let Some(mut rabitq) = rabitq {
            let section_offset = artifact.stream_position()?;
            rabitq.spool.flush()?;
            rabitq.spool.seek(SeekFrom::Start(0))?;
            let copied = std::io::copy(&mut rabitq.spool, &mut artifact)?;
            if copied != rabitq.section.blocks_len() {
                return Err(Error::invariant(
                    "vector v5 rabitq spool length changed while copying",
                ));
            }
            let tail = rabitq.section.finish(
                &mut artifact,
                section_offset,
                &rabitq.encoder,
                metric_name(desc.metric),
            )?;
            metrics.scratch_bytes_written = metrics.scratch_bytes_written.saturating_add(copied);
            metrics.rabitq_section_bytes = copied.saturating_add(tail);
        }
        let filter_metadata_bytes = self
            .filter_properties
            .iter()
            .map(|property| {
                property
                    .capacity()
                    .saturating_add(std::mem::size_of::<String>())
            })
            .sum::<usize>();
        metrics.resident_metadata_bytes = metrics
            .resident_metadata_bytes
            .saturating_add(filter_metadata_bytes);
        metrics.peak_logical_memory_bytes = metrics.peak_logical_memory_bytes.max(
            metrics
                .resident_metadata_bytes
                .saturating_add(metrics.peak_working_memory_bytes),
        );
        if metrics.peak_logical_memory_bytes > self.config.memory_budget_bytes {
            return Err(Error::invariant(format!(
                "vector v5 footer + working set requires {} logical bytes, above budget {}",
                metrics.peak_logical_memory_bytes, self.config.memory_budget_bytes
            )));
        }
        // k-means splits may fan out wider than `branch_factor`; readers
        // bound a node's children by the footer's value.
        let fan_out = nodes
            .iter()
            .map(|node| node.children.len())
            .max()
            .unwrap_or(0)
            .max(options.branch_factor);
        let footer = Footer {
            format_version: FORMAT_VERSION,
            dim: desc.dim,
            metric: metric_name(desc.metric).to_string(),
            point_count: metrics.indexed_rows,
            min_node_id,
            max_node_id,
            root,
            nodes,
            pages,
            filter_properties: self.filter_properties.into_iter().collect(),
            target_rows_per_page: u32::try_from(effective_target)
                .map_err(|_| Error::invariant("vector v5 effective page rows exceed u32"))?,
            branch_factor: u16::try_from(fan_out)
                .map_err(|_| Error::invariant("vector v5 branch factor exceeds u16"))?,
        };
        write_footer(&mut artifact, &footer)?;
        let len = artifact.stream_position()?;
        artifact.seek(SeekFrom::Start(0))?;
        metrics.page_count = footer.pages.len() as u64;
        metrics.artifact_bytes_written = len;

        let stats = VectorGraphBuildStats {
            dim: desc.dim,
            metric: metric_name(desc.metric).to_string(),
            point_count: metrics.indexed_rows,
            min_node_id,
            max_node_id,
            r: desc.r,
            l_build: desc.l_build,
            alpha: desc.alpha,
            entry_medoid: super::layout_tag(desc.metric, root),
        };
        Ok(Some(VectorV5ExternalArtifact {
            file: artifact,
            len,
            stats,
            metrics,
        }))
    }
}

/// Everything a collector's `finish` reads besides its spool bytes, at a
/// checkpoint of a durable build (3.6 c-t2b, [`crate::search_build`]).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct VectorV5SpoolState {
    pub dim: Option<usize>,
    pub input_rows: u64,
    pub last_id: Option<[u8; 16]>,
    /// Every filter property observed (Null-valued ones are not in the
    /// spool, so a resume cannot rederive this set).
    pub filter_properties: Vec<String>,
    pub max_record_wire_bytes: usize,
    pub peak_logical_memory_bytes: usize,
    /// Bytes of the spool: header plus every record.
    pub spool_len: u64,
}

impl VectorV5ExternalCollector {
    /// The collector's state for a checkpoint.
    pub fn spool_state(&self) -> VectorV5SpoolState {
        VectorV5SpoolState {
            dim: self.dim,
            input_rows: self.input_rows,
            last_id: self.last_id,
            filter_properties: self.filter_properties.iter().cloned().collect(),
            max_record_wire_bytes: self.max_record_wire_bytes,
            peak_logical_memory_bytes: self.peak_logical_memory_bytes,
            spool_len: self.scratch_bytes_written,
        }
    }

    /// Bytes appended to the spool so far (header included).
    pub fn spool_len(&self) -> u64 {
        self.scratch_bytes_written
    }

    /// Copy spool bytes `[from, spool_len)` into a fresh rewound scratch
    /// file, for upload as one durable chunk: `(file, len, xxh3)`. Reads
    /// through a second handle, so the collector's append position is
    /// untouched.
    pub fn copy_spool_tail(&self, from: u64) -> Result<(File, u64, u64), Error> {
        let len = self
            .scratch_bytes_written
            .checked_sub(from)
            .ok_or_else(|| Error::invariant("vector v5 spool checkpoint offset is past its end"))?;
        let mut reader = self.spool.reopen()?;
        reader.seek(SeekFrom::Start(from))?;
        let mut reader = reader.take(len);
        let mut out = tempfile::tempfile_in(&self.config.scratch_dir)?;
        let mut digest = xxhash_rust::xxh3::Xxh3::new();
        let mut buffer = vec![0u8; 256 * 1024];
        let mut copied = 0u64;
        loop {
            let read = reader.read(&mut buffer)?;
            if read == 0 {
                break;
            }
            digest.update(&buffer[..read]);
            out.write_all(&buffer[..read])?;
            copied += read as u64;
        }
        if copied != len {
            return Err(Error::invariant(
                "vector v5 spool is shorter than its recorded length",
            ));
        }
        out.flush()?;
        out.seek(SeekFrom::Start(0))?;
        Ok((out, len, digest.digest()))
    }

    /// A named scratch file in `config`'s spool directory for
    /// [`Self::resume`] to adopt.
    pub fn resume_spool(config: &VectorV5ExternalBuildConfig) -> Result<NamedTempFile, Error> {
        config.validate()?;
        new_named_spool(&config.scratch_dir)
    }

    /// Continue a collector from a spool restored from its checkpoint
    /// chunks. Every record is re-read (CRC, NodeId order, dimension) and the
    /// derivable counters must equal `expected`; the rest is restored from
    /// it. The result then behaves exactly like the collector that wrote
    /// the checkpoint, so `finish` emits the same bytes.
    pub fn resume(
        config: VectorV5ExternalBuildConfig,
        mut spool: NamedTempFile,
        expected: &VectorV5SpoolState,
    ) -> Result<Self, Error> {
        config.validate()?;
        let file = spool.as_file_mut();
        file.flush()?;
        let len = file.seek(SeekFrom::End(0))?;
        if len != expected.spool_len {
            return Err(Error::invariant(format!(
                "vector v5 restored spool has {len} bytes, its checkpoint {}",
                expected.spool_len
            )));
        }
        let mismatch = |what: &str| {
            Error::invariant(format!(
                "vector v5 restored spool disagrees with its checkpoint: {what}"
            ))
        };
        let mut observed_properties = BTreeSet::new();
        let mut input_rows = 0u64;
        let mut last_id: Option<[u8; 16]> = None;
        let mut max_wire = 0usize;
        let mut first_id = None;
        let mut zero_rows = 0u64;
        match expected.dim {
            None => {
                if len != 0 || expected.input_rows != 0 {
                    return Err(mismatch("rows without a dimension"));
                }
            }
            Some(dim) => {
                validate_spool_header(file, dim)?;
                while let Some(record) = read_record(file, dim, config.memory_budget_bytes)? {
                    if last_id.is_some_and(|last| record.id <= last) {
                        return Err(mismatch("NodeId order"));
                    }
                    last_id = Some(record.id);
                    first_id.get_or_insert(record.id);
                    if record.vector.iter().all(|value| *value == 0.0) {
                        zero_rows += 1;
                    }
                    max_wire = max_wire.max(record.wire_bytes());
                    for (property, _) in &record.filters {
                        observed_properties.insert(property.clone());
                    }
                    input_rows = input_rows.checked_add(1).ok_or_else(|| {
                        Error::invariant("vector v5 restored row count overflows")
                    })?;
                }
                if file.stream_position()? != len {
                    return Err(mismatch("trailing bytes"));
                }
            }
        }
        let filter_properties = expected
            .filter_properties
            .iter()
            .cloned()
            .collect::<BTreeSet<_>>();
        if input_rows != expected.input_rows
            || last_id != expected.last_id
            || max_wire != expected.max_record_wire_bytes
            || filter_properties.len() != expected.filter_properties.len()
            || !observed_properties.is_subset(&filter_properties)
        {
            return Err(mismatch("row counters"));
        }
        // Exactly what `push` accumulated: each property is charged once.
        let filter_property_bytes = filter_properties
            .iter()
            .map(|property| {
                property
                    .len()
                    .saturating_add(std::mem::size_of::<String>() + 48)
            })
            .sum::<usize>();
        file.seek(SeekFrom::End(0))?;
        Ok(Self {
            config,
            spool,
            dim: expected.dim,
            input_rows,
            last_id,
            filter_properties,
            filter_property_bytes,
            max_record_wire_bytes: max_wire,
            peak_logical_memory_bytes: expected.peak_logical_memory_bytes,
            scratch_bytes_written: len,
            build_threads: None,
            first_id,
            zero_rows,
        })
    }
}

fn new_named_spool(directory: &Path) -> Result<NamedTempFile, Error> {
    tempfile::Builder::new()
        .prefix("namivg05-spool-")
        .tempfile_in(directory)
        .map_err(Error::from)
}

/// Encoded `(property, token)` filter pairs plus the property names alone.
type EncodedFilters = (Vec<(String, String)>, Vec<String>);

fn encode_filters(filters: &BTreeMap<String, Value>) -> Result<EncodedFilters, Error> {
    if filters.len() > MAX_FILTERS_PER_ROW {
        return Err(Error::invariant("vector v5 row has too many filters"));
    }
    let mut encoded = Vec::with_capacity(filters.len());
    let mut properties = Vec::with_capacity(filters.len());
    for (property, value) in filters {
        if property.len() > MAX_FILTER_COMPONENT_BYTES {
            return Err(Error::invariant("vector v5 filter property is too large"));
        }
        match value {
            Value::Null => {
                properties.push(property.clone());
            }
            Value::Bool(_) | Value::Str(_) => {
                let key = encode_vector_filter_value(value)
                    .ok_or_else(|| Error::invariant("vector v5 filter encoding failed"))?
                    .into_owned();
                if key.len() > MAX_FILTER_COMPONENT_BYTES {
                    return Err(Error::invariant("vector v5 filter value is too large"));
                }
                properties.push(property.clone());
                encoded.push((property.clone(), key));
            }
            _ => {
                return Err(Error::invariant(format!(
                    "vector v5 native filter `{property}` must be String, Bool, or Null"
                )));
            }
        }
    }
    Ok((encoded, properties))
}

fn write_spool_header(file: &mut File, dim: usize) -> Result<(), Error> {
    file.write_all(SPOOL_MAGIC)?;
    file.write_all(
        &u32::try_from(dim)
            .map_err(|_| Error::invariant("vector v5 spool dimension exceeds u32"))?
            .to_le_bytes(),
    )?;
    Ok(())
}

fn validate_spool_header(file: &mut File, expected_dim: usize) -> Result<(), Error> {
    file.seek(SeekFrom::Start(0))?;
    let mut header = [0u8; SPOOL_HEADER_LEN as usize];
    file.read_exact(&mut header).map_err(|error| {
        Error::invariant(format!("vector v5 spool header is truncated: {error}"))
    })?;
    if &header[..8] != SPOOL_MAGIC {
        return Err(Error::invariant("vector v5 spool magic mismatch"));
    }
    let dim = u32::from_le_bytes(
        header[8..12]
            .try_into()
            .map_err(|_| Error::invariant("vector v5 spool dimension bytes are invalid"))?,
    ) as usize;
    if dim != expected_dim {
        return Err(Error::invariant(format!(
            "vector v5 spool dimension {dim} != expected {expected_dim}"
        )));
    }
    Ok(())
}

fn encode_record_payload(
    id: [u8; 16],
    vector: &[f32],
    filters: &[(String, String)],
) -> Result<Vec<u8>, Error> {
    let vector_bytes = vector
        .len()
        .checked_mul(4)
        .ok_or_else(|| Error::invariant("vector v5 spool vector size overflows"))?;
    let filter_bytes = filters
        .iter()
        .try_fold(0usize, |total, (property, value)| {
            total
                .checked_add(8)
                .and_then(|sum| sum.checked_add(property.len()))
                .and_then(|sum| sum.checked_add(value.len()))
                .ok_or_else(|| Error::invariant("vector v5 spool filter size overflows"))
        })?;
    let capacity = 16usize
        .checked_add(vector_bytes)
        .and_then(|sum| sum.checked_add(4))
        .and_then(|sum| sum.checked_add(filter_bytes))
        .ok_or_else(|| Error::invariant("vector v5 spool payload size overflows"))?;
    let mut payload = Vec::with_capacity(capacity);
    payload.extend_from_slice(&id);
    for component in vector {
        payload.extend_from_slice(&component.to_le_bytes());
    }
    payload.extend_from_slice(
        &u32::try_from(filters.len())
            .map_err(|_| Error::invariant("vector v5 spool filter count exceeds u32"))?
            .to_le_bytes(),
    );
    for (property, value) in filters {
        payload.extend_from_slice(
            &u32::try_from(property.len())
                .map_err(|_| Error::invariant("vector v5 filter property exceeds u32"))?
                .to_le_bytes(),
        );
        payload.extend_from_slice(property.as_bytes());
        payload.extend_from_slice(
            &u32::try_from(value.len())
                .map_err(|_| Error::invariant("vector v5 filter value exceeds u32"))?
                .to_le_bytes(),
        );
        payload.extend_from_slice(value.as_bytes());
    }
    Ok(payload)
}

fn write_record_payload<W: Write>(file: &mut W, payload: &[u8]) -> Result<(), Error> {
    write_framed(file, payload, crc32fast::hash(payload))
}

/// Frame `payload` whose CRC32 is `crc`.
fn write_framed<W: Write>(file: &mut W, payload: &[u8], crc: u32) -> Result<(), Error> {
    let len = u32::try_from(payload.len())
        .map_err(|_| Error::invariant("vector v5 spool row exceeds u32 bytes"))?;
    file.write_all(&len.to_le_bytes())?;
    file.write_all(payload)?;
    file.write_all(&crc.to_le_bytes())?;
    Ok(())
}

#[derive(Debug)]
struct SpoolRecord {
    id: [u8; 16],
    vector: Vec<f32>,
    filters: Vec<(String, String)>,
    payload: Vec<u8>,
    /// CRC32 of `payload`, as framed in the spool.
    crc: u32,
}

impl SpoolRecord {
    fn logical_bytes(&self) -> usize {
        self.payload
            .capacity()
            .saturating_add(self.vector.capacity().saturating_mul(4))
            .saturating_add(
                self.filters
                    .iter()
                    .map(|(property, value)| {
                        property
                            .capacity()
                            .saturating_add(value.capacity())
                            .saturating_add(std::mem::size_of::<(String, String)>())
                    })
                    .sum::<usize>(),
            )
    }

    fn wire_bytes(&self) -> usize {
        self.payload.len().saturating_add(8)
    }
}

/// One framed spool record: its payload, CRC-checked, not yet decoded.
struct SpoolFrame {
    payload: Vec<u8>,
    crc: u32,
}

impl SpoolFrame {
    fn id(&self) -> [u8; 16] {
        let mut id = [0u8; 16];
        // `read_frame` guarantees at least 16 + 4 * dim + 4 bytes.
        id.copy_from_slice(&self.payload[..16]);
        id
    }

    fn wire_bytes(&self) -> usize {
        self.payload.len().saturating_add(8)
    }
}

fn read_record<R: Read>(
    file: &mut R,
    dim: usize,
    memory_budget: usize,
) -> Result<Option<SpoolRecord>, Error> {
    match read_frame(file, dim, memory_budget)? {
        Some(frame) => decode_frame(frame, dim).map(Some),
        None => Ok(None),
    }
}

/// The 4-byte length prefix of the next record, `None` at a clean end. A
/// buffered reader may return it in pieces.
fn read_length_prefix<R: Read>(file: &mut R) -> Result<Option<[u8; 4]>, Error> {
    let mut len_bytes = [0u8; 4];
    let mut filled = 0usize;
    while filled < len_bytes.len() {
        match file.read(&mut len_bytes[filled..]) {
            Ok(0) => break,
            Ok(read) => filled += read,
            Err(error) if error.kind() == std::io::ErrorKind::Interrupted => {}
            Err(error) => return Err(Error::from(error)),
        }
    }
    match filled {
        0 => Ok(None),
        4 => Ok(Some(len_bytes)),
        read => Err(Error::invariant(format!(
            "vector v5 spool row length is truncated ({read}/4 bytes)"
        ))),
    }
}

/// The next record's payload, with its length bounds and CRC checked.
fn read_frame<R: Read>(
    file: &mut R,
    dim: usize,
    memory_budget: usize,
) -> Result<Option<SpoolFrame>, Error> {
    crate::background::pace();
    let Some(len_bytes) = read_length_prefix(file)? else {
        return Ok(None);
    };
    let payload_len = u32::from_le_bytes(len_bytes) as usize;
    let minimum = 16usize
        .checked_add(
            dim.checked_mul(4)
                .ok_or_else(|| Error::invariant("vector v5 spool dimension overflows"))?,
        )
        .and_then(|value| value.checked_add(4))
        .ok_or_else(|| Error::invariant("vector v5 spool minimum row size overflows"))?;
    if payload_len < minimum || payload_len.saturating_add(8) > memory_budget {
        return Err(Error::invariant(format!(
            "vector v5 spool row length {payload_len} is invalid for dim {dim}"
        )));
    }
    let mut payload = vec![0u8; payload_len];
    file.read_exact(&mut payload).map_err(|error| {
        Error::invariant(format!("vector v5 spool row payload is truncated: {error}"))
    })?;
    let mut crc_bytes = [0u8; 4];
    file.read_exact(&mut crc_bytes)
        .map_err(|error| Error::invariant(format!("vector v5 spool CRC is truncated: {error}")))?;
    let expected_crc = u32::from_le_bytes(crc_bytes);
    if crc32fast::hash(&payload) != expected_crc {
        return Err(Error::invariant("vector v5 spool row checksum mismatch"));
    }
    Ok(Some(SpoolFrame {
        payload,
        crc: expected_crc,
    }))
}

/// The vector of a frame's payload (after its 16-byte id), every component
/// finite.
fn decode_vector(payload: &[u8], dim: usize) -> Result<Vec<f32>, Error> {
    let bytes = payload
        .get(16..16 + dim * 4)
        .ok_or_else(|| Error::invariant("vector v5 spool vector component is truncated"))?;
    let mut vector = Vec::with_capacity(dim);
    for chunk in bytes.as_chunks::<4>().0 {
        let value = f32::from_le_bytes(*chunk);
        if !value.is_finite() {
            return Err(Error::invariant(
                "vector v5 spool contains a non-finite component",
            ));
        }
        vector.push(value);
    }
    Ok(vector)
}

/// Decode and validate a frame read by [`read_frame`].
fn decode_frame(frame: SpoolFrame, dim: usize) -> Result<SpoolRecord, Error> {
    let SpoolFrame { payload, crc } = frame;
    let (id, vector, filters) = decode_payload(&payload, dim)?;
    Ok(SpoolRecord {
        id,
        vector,
        filters,
        payload,
        crc,
    })
}

/// The NodeId, vector and filters of a record payload, validated.
type DecodedPayload = ([u8; 16], Vec<f32>, Vec<(String, String)>);

fn decode_payload(payload: &[u8], dim: usize) -> Result<DecodedPayload, Error> {
    let mut cursor = 0usize;
    let id: [u8; 16] = take_bytes(payload, &mut cursor, 16, "node id")?
        .try_into()
        .map_err(|_| Error::invariant("vector v5 spool node id is invalid"))?;
    let vector = decode_vector(payload, dim)?;
    cursor += dim * 4;
    let filter_count = read_u32(payload, &mut cursor, "filter count")? as usize;
    if filter_count > MAX_FILTERS_PER_ROW {
        return Err(Error::invariant("vector v5 spool filter count is invalid"));
    }
    let mut filters = Vec::with_capacity(filter_count);
    for _ in 0..filter_count {
        let property_len = read_u32(payload, &mut cursor, "filter property length")? as usize;
        if property_len > MAX_FILTER_COMPONENT_BYTES {
            return Err(Error::invariant(
                "vector v5 spool filter property is oversized",
            ));
        }
        let property = String::from_utf8(
            take_bytes(payload, &mut cursor, property_len, "filter property")?.to_vec(),
        )
        .map_err(|error| {
            Error::invariant(format!(
                "vector v5 spool filter property is not UTF-8: {error}"
            ))
        })?;
        let value_len = read_u32(payload, &mut cursor, "filter value length")? as usize;
        if value_len > MAX_FILTER_COMPONENT_BYTES {
            return Err(Error::invariant(
                "vector v5 spool filter value is oversized",
            ));
        }
        let value = String::from_utf8(
            take_bytes(payload, &mut cursor, value_len, "filter value")?.to_vec(),
        )
        .map_err(|error| {
            Error::invariant(format!(
                "vector v5 spool filter value is not UTF-8: {error}"
            ))
        })?;
        filters.push((property, value));
    }
    if cursor != payload.len() {
        return Err(Error::invariant("vector v5 spool row has trailing bytes"));
    }
    Ok((id, vector, filters))
}

fn take_bytes<'a>(
    payload: &'a [u8],
    cursor: &mut usize,
    len: usize,
    label: &str,
) -> Result<&'a [u8], Error> {
    let end = cursor
        .checked_add(len)
        .ok_or_else(|| Error::invariant(format!("vector v5 spool {label} offset overflows")))?;
    let bytes = payload
        .get(*cursor..end)
        .ok_or_else(|| Error::invariant(format!("vector v5 spool {label} is truncated")))?;
    *cursor = end;
    Ok(bytes)
}

fn read_u32(payload: &[u8], cursor: &mut usize, label: &str) -> Result<u32, Error> {
    Ok(u32::from_le_bytes(
        take_bytes(payload, cursor, 4, label)?
            .try_into()
            .map_err(|_| Error::invariant(format!("vector v5 spool {label} is invalid")))?,
    ))
}

/// 3.8 W5: appended records are gathered up to this many bytes before one
/// write, and passes read through a buffer of the same size (a record used
/// to cost three read or write calls).
const PARTITION_IO_BUFFER_BYTES: usize = 64 * 1024;

#[derive(Debug)]
struct Partition {
    spool: NamedTempFile,
    rows: u64,
    bytes: u64,
    /// Appended records not yet written to `spool`.
    pending: Vec<u8>,
}

impl Partition {
    fn create(directory: &Path, dim: usize) -> Result<Self, Error> {
        let mut spool = new_named_spool(directory)?;
        write_spool_header(spool.as_file_mut(), dim)?;
        Ok(Self {
            spool,
            rows: 0,
            bytes: SPOOL_HEADER_LEN,
            pending: Vec::new(),
        })
    }

    /// A buffered reader positioned at the first record.
    fn reader(&mut self, dim: usize) -> Result<std::io::BufReader<&mut File>, Error> {
        self.write_pending()?;
        validate_spool_header(self.spool.as_file_mut(), dim)?;
        Ok(std::io::BufReader::with_capacity(
            PARTITION_IO_BUFFER_BYTES,
            self.spool.as_file_mut(),
        ))
    }

    fn write_pending(&mut self) -> Result<(), Error> {
        if !self.pending.is_empty() {
            self.spool.as_file_mut().write_all(&self.pending)?;
            self.pending.clear();
        }
        Ok(())
    }

    fn append(&mut self, record: &SpoolRecord) -> Result<(), Error> {
        self.append_parts(&record.payload, record.crc)
    }

    fn append_frame(&mut self, frame: &SpoolFrame) -> Result<(), Error> {
        self.append_parts(&frame.payload, frame.crc)
    }

    fn append_parts(&mut self, payload: &[u8], crc: u32) -> Result<(), Error> {
        if self.pending.capacity() == 0 {
            self.pending.reserve(PARTITION_IO_BUFFER_BYTES);
        }
        write_framed(&mut self.pending, payload, crc)?;
        if self.pending.len() >= PARTITION_IO_BUFFER_BYTES {
            self.write_pending()?;
        }
        self.rows = self
            .rows
            .checked_add(1)
            .ok_or_else(|| Error::invariant("vector v5 partition row count overflows"))?;
        self.bytes = self
            .bytes
            .checked_add(payload.len() as u64 + 8)
            .ok_or_else(|| Error::invariant("vector v5 partition byte count overflows"))?;
        Ok(())
    }

    fn flush(&mut self) -> Result<(), Error> {
        self.write_pending()?;
        // Return the buffer: a parent holds up to a branch factor of
        // children at once.
        self.pending = Vec::new();
        self.spool.as_file_mut().flush()?;
        Ok(())
    }
}

/// `(root_partition, min_node_id, max_node_id, max_record_wire_bytes)` of the
/// spooled corpus, or `None` when the spool holds no rows.
type SpooledPartition = (Partition, [u8; 16], [u8; 16], usize);

fn prepare_root_partition(
    source: &mut NamedTempFile,
    scratch_dir: &Path,
    dim: usize,
    metric: VectorMetric,
    memory_budget: usize,
    metrics: &mut VectorV5ExternalBuildMetrics,
) -> Result<Option<SpooledPartition>, Error> {
    validate_spool_header(source.as_file_mut(), dim)?;
    let mut source =
        std::io::BufReader::with_capacity(PARTITION_IO_BUFFER_BYTES, source.as_file_mut());
    let mut root = Partition::create(scratch_dir, dim)?;
    metrics.scratch_bytes_written = metrics
        .scratch_bytes_written
        .saturating_add(SPOOL_HEADER_LEN);
    let mut min_id = None;
    let mut max_id = None;
    let mut max_wire = 0usize;
    while let Some(record) = read_record(&mut source, dim, memory_budget)? {
        metrics.observe_working(record.logical_bytes());
        if metric == VectorMetric::Cosine && record.vector.iter().all(|value| *value == 0.0) {
            continue;
        }
        min_id.get_or_insert(record.id);
        max_id = Some(record.id);
        max_wire = max_wire.max(record.wire_bytes());
        root.append(&record)?;
        metrics.scratch_bytes_written = metrics
            .scratch_bytes_written
            .saturating_add(record.wire_bytes() as u64);
    }
    root.flush()?;
    match (min_id, max_id) {
        (Some(min), Some(max)) => Ok(Some((root, min, max, max_wire))),
        _ => Ok(None),
    }
}

fn effective_target_rows(
    requested: usize,
    dim: usize,
    max_record_wire_bytes: usize,
    budget: usize,
) -> Result<usize, Error> {
    // During leaf emission we retain one decoded record plus IDs, int8 codes,
    // scales and conservative filter-map overhead for every row. Exact f32 is
    // streamed in a second pass and is never page-resident.
    let fixed = dim
        .checked_mul(16)
        .and_then(|value| value.checked_add(max_record_wire_bytes.saturating_mul(2)))
        .ok_or_else(|| Error::invariant("vector v5 external fixed memory estimate overflows"))?;
    if fixed >= budget {
        return Err(Error::invariant(format!(
            "vector v5 external dimension/row requires at least {} bytes, above budget {budget}",
            fixed.saturating_add(1)
        )));
    }
    let per_row = dim
        .checked_add(16 + 4 + 192)
        .and_then(|value| value.checked_add(max_record_wire_bytes))
        .ok_or_else(|| Error::invariant("vector v5 external per-row estimate overflows"))?;
    let rows = ((budget - fixed) / per_row).max(1).min(requested);
    Ok(rows)
}

struct ExternalBuildContext<'a> {
    config: &'a VectorV5ExternalBuildConfig,
    desc: &'a VectorIndexDescriptor,
    options: VectorV5BuildOptions,
    effective_target: usize,
    output: &'a mut File,
    nodes: Vec<CentroidNode>,
    pages: Vec<PageRef>,
    metadata_bytes: usize,
    metrics: &'a mut VectorV5ExternalBuildMetrics,
    rabitq: Option<RabitqBuild>,
    /// 3.8 W5: helper threads for the splits down to the first node with
    /// children, which hands them its subtrees (a build forks once; the
    /// subtrees build serially).
    threads: super::BuildThreads,
}

/// RaBitQ page blocks are spooled while pages are emitted and appended after
/// the last exact page (see [`super::rabitq`]).
struct RabitqBuild {
    encoder: super::rabitq::Encoder,
    section: super::rabitq::SectionBuilder,
    spool: File,
    has_filters: bool,
}

impl ExternalBuildContext<'_> {
    fn account_metadata(&mut self) -> Result<(), Error> {
        self.metrics.resident_metadata_bytes = self.metadata_bytes;
        self.metrics.peak_logical_memory_bytes = self.metrics.peak_logical_memory_bytes.max(
            self.metrics
                .resident_metadata_bytes
                .saturating_add(self.metrics.peak_working_memory_bytes),
        );
        if self.metrics.peak_logical_memory_bytes > self.config.memory_budget_bytes {
            return Err(Error::invariant(format!(
                "vector v5 external metadata + workspace requires {} bytes, above budget {}",
                self.metrics.peak_logical_memory_bytes, self.config.memory_budget_bytes
            )));
        }
        Ok(())
    }
}

#[derive(Debug)]
struct PartitionStats {
    centroid: Vec<f32>,
    split_axis: usize,
    max_variance: f64,
}

fn scan_partition(
    partition: &mut Partition,
    dim: usize,
    metric: VectorMetric,
    budget: usize,
    metrics: &mut VectorV5ExternalBuildMetrics,
) -> Result<PartitionStats, Error> {
    let mut reader = partition.reader(dim)?;
    let mut sums = vec![0.0f64; dim];
    let mut sums_sq = vec![0.0f64; dim];
    let accum_bytes = dim
        .checked_mul(16)
        .ok_or_else(|| Error::invariant("vector v5 variance accumulator size overflows"))?;
    if accum_bytes >= budget {
        return Err(Error::invariant(format!(
            "vector v5 variance accumulators require {accum_bytes} bytes, above budget {budget}"
        )));
    }
    let mut seen = 0u64;
    let mut add = |vector: &[f32]| -> Result<(), Error> {
        for (axis, value) in vector.iter().enumerate() {
            let value = *value as f64;
            sums[axis] += value;
            sums_sq[axis] += value * value;
        }
        seen = seen
            .checked_add(1)
            .ok_or_else(|| Error::invariant("vector v5 scan row count overflows"))?;
        Ok(())
    };
    while let Some(record) = read_record(&mut reader, dim, budget)? {
        add(&record.vector)?;
        metrics.observe_working(accum_bytes.saturating_add(record.logical_bytes()));
    }
    if seen != partition.rows || seen == 0 {
        return Err(Error::invariant(format!(
            "vector v5 partition row count mismatch: scanned {seen}, expected {}",
            partition.rows
        )));
    }
    let n = seen as f64;
    let mut split_axis = 0usize;
    let mut max_variance = f64::NEG_INFINITY;
    for axis in 0..dim {
        let variance = (sums_sq[axis] / n - (sums[axis] / n).powi(2)).max(0.0);
        if variance > max_variance {
            max_variance = variance;
            split_axis = axis;
        }
    }
    let mut centroid: Vec<f32> = sums.into_iter().map(|sum| (sum / n) as f32).collect();
    if metric == VectorMetric::Cosine {
        let norm = centroid
            .iter()
            .map(|value| value * value)
            .sum::<f32>()
            .sqrt();
        if norm > 0.0 {
            for value in &mut centroid {
                *value /= norm;
            }
        }
    }
    Ok(PartitionStats {
        centroid,
        split_axis,
        max_variance,
    })
}

fn build_partition(
    mut partition: Partition,
    depth: usize,
    context: &mut ExternalBuildContext<'_>,
) -> Result<u32, Error> {
    if depth > MAX_PARTITION_DEPTH {
        return Err(Error::invariant(
            "vector v5 external partition depth exceeded safety limit",
        ));
    }
    context.metrics.max_partition_depth = context.metrics.max_partition_depth.max(depth);
    context.metrics.partition_count = context
        .metrics
        .partition_count
        .checked_add(1)
        .ok_or_else(|| Error::invariant("vector v5 partition counter overflows"))?;
    let dim = context.desc.dim as usize;
    let stats = scan_partition(
        &mut partition,
        dim,
        context.desc.metric,
        context.config.memory_budget_bytes,
        context.metrics,
    )?;
    let (codes, scale) = quantize_i8(&stats.centroid);
    let node = u32::try_from(context.nodes.len())
        .map_err(|_| Error::invariant("vector v5 external tree exceeds u32 nodes"))?;
    let node_capacity_before = context.nodes.capacity();
    let code_bytes = codes.capacity();
    context.nodes.push(CentroidNode {
        codes,
        scale,
        children: Vec::new(),
        page: None,
    });
    context.metadata_bytes = context
        .metadata_bytes
        .saturating_add(code_bytes)
        .saturating_add(
            context
                .nodes
                .capacity()
                .saturating_sub(node_capacity_before)
                .saturating_mul(std::mem::size_of::<CentroidNode>()),
        );
    context.account_metadata()?;

    if partition.rows as usize <= context.effective_target {
        let page = write_leaf_page(&mut partition, node as usize, context)?;
        context.nodes[node as usize].page = Some(page);
        return Ok(node);
    }

    let requested_groups = context
        .options
        .branch_factor
        .min((partition.rows as usize).div_ceil(context.effective_target))
        .max(2);
    let children = partition_multiway(&mut partition, &stats, requested_groups, depth, context)?;
    if children.len() < 2 {
        return Err(Error::invariant(
            "vector v5 external partition failed to make progress",
        ));
    }
    let threads = std::mem::replace(&mut context.threads, super::BuildThreads::SERIAL);
    let child_nodes = match threads.helpers() {
        1.. => build_children_parallel(children, depth + 1, context, threads)?,
        0 => {
            let mut child_nodes = Vec::with_capacity(children.len());
            for child in children {
                child_nodes.push(build_partition(child, depth + 1, context)?);
            }
            child_nodes
        }
    };
    context.metadata_bytes = context
        .metadata_bytes
        .saturating_add(child_nodes.capacity().saturating_mul(4));
    context.nodes[node as usize].children = child_nodes;
    context.account_metadata()?;
    Ok(node)
}

// ── 3.8 W5: parallel subtree builds (ingest-stall fix 9) ────────────────
//
// The tree is built depth first: a node is numbered before its children,
// and every leaf appends its nav and exact blocks (and RaBitQ page blocks)
// in visit order. A child's subtree therefore occupies one contiguous run
// of node numbers, page numbers, artifact bytes and RaBitQ section bytes,
// and nothing in it depends on where that run starts except the absolute
// numbers and offsets it records. The first node with children hands its
// children to a few threads; each builds its subtree into scratch files of
// its own with numbering from zero, and the subtrees are appended in child
// order with their numbers and offsets moved by the run's start. Above
// the fork, the k-means steps of the large splits (training assignments,
// the nearest centroid of every row) run on the same threads, per row, and
// are put together in row order; sums stay serial. The artifact is
// byte-identical to the serial build's for every thread count.
//
// The serial path also does less I/O than 3.7: the collector's spool is the
// root partition when no row is dropped (3.7 copied it), partitions are
// written and read through 64 KiB buffers (3.7 made three system calls per
// record), and the hash-sampled passes decode only the rows that enter the
// sample. None of this changes a byte of the output.

/// `NAMIDB_VECTOR_BUILD_THREADS`: threads of one external vector base build
/// (default: the build slots, at most [`MAX_DEFAULT_BUILD_THREADS`]; `1`
/// builds serially), at most what the memory budget funds. Each stage that
/// runs on several threads takes only build slots that are free when it
/// starts, so a build beside other maintenance gets fewer helpers.
const BUILD_THREADS_ENV: &str = "NAMIDB_VECTOR_BUILD_THREADS";
const MAX_DEFAULT_BUILD_THREADS: usize = 8;

fn default_build_threads() -> usize {
    let fallback = || crate::background::build_threads().min(MAX_DEFAULT_BUILD_THREADS);
    match std::env::var(BUILD_THREADS_ENV) {
        Ok(raw) => match raw.trim().parse::<usize>() {
            Ok(threads) => threads.max(1),
            Err(_) => {
                tracing::warn!(
                    value = %raw,
                    "{BUILD_THREADS_ENV} is not a thread count; building with the default"
                );
                fallback()
            }
        },
        Err(_) => fallback(),
    }
}

/// Upper bound of one thread's working set: the k-means training sample
/// (held twice, plus centroids), one leaf's navigation and RaBitQ pages,
/// and the fixed per-record allowance of [`effective_target_rows`].
fn per_thread_working_bytes(
    dim: usize,
    effective_target: usize,
    max_record_wire_bytes: usize,
    budget: usize,
) -> usize {
    let row_bytes = dim.saturating_mul(std::mem::size_of::<f32>() * 2).max(1);
    let kmeans_rows = super::KMEANS_MAX_SAMPLE.min((budget / 8) / row_bytes);
    let kmeans = kmeans_rows
        .saturating_add(super::KMEANS_MAX_GROUPS)
        .saturating_mul(row_bytes);
    let leaf = effective_target.saturating_mul(
        dim.saturating_add(16 + 4 + 192)
            .saturating_add(max_record_wire_bytes)
            .saturating_add(dim.div_ceil(8) + 12 + 16),
    );
    let fixed = dim
        .saturating_mul(16)
        .saturating_add(max_record_wire_bytes.saturating_mul(2));
    // Append buffers of the children being filled, and one read buffer.
    let io = (super::KMEANS_MAX_GROUPS + 1).saturating_mul(PARTITION_IO_BUFFER_BYTES);
    kmeans
        .saturating_add(leaf)
        .saturating_add(fixed)
        .saturating_add(io)
        .max(1)
}

/// Helper threads (besides the caller's) of one build: what was asked
/// (`explicit`, or `NAMIDB_VECTOR_BUILD_THREADS` / the default), at most
/// what the memory budget funds at [`per_thread_working_bytes`] each.
fn resolve_build_threads(
    explicit: Option<usize>,
    dim: usize,
    effective_target: usize,
    max_record_wire_bytes: usize,
    budget: usize,
    rows: u64,
) -> super::BuildThreads {
    // A root that is a leaf, or splits into a couple of leaves, gains
    // nothing from threads.
    if rows <= (effective_target as u64).saturating_mul(2) {
        return super::BuildThreads::SERIAL;
    }
    let wanted = explicit.unwrap_or_else(default_build_threads).max(1);
    let per_thread = per_thread_working_bytes(dim, effective_target, max_record_wire_bytes, budget);
    let by_memory = (budget / per_thread).max(1);
    super::BuildThreads::new(wanted.min(by_memory) - 1, explicit.is_some())
}

/// What a subtree build shares with its parent build.
struct SubtreeParams<'a> {
    config: &'a VectorV5ExternalBuildConfig,
    desc: &'a VectorIndexDescriptor,
    options: VectorV5BuildOptions,
    effective_target: usize,
    rabitq: Option<(&'a super::rabitq::Encoder, bool)>,
}

/// One child's subtree, numbered from zero, in scratch files of its own.
struct Subtree {
    output: File,
    output_len: u64,
    nodes: Vec<CentroidNode>,
    pages: Vec<PageRef>,
    rabitq: Option<(File, super::rabitq::SectionBuilder)>,
    metrics: VectorV5ExternalBuildMetrics,
    metadata_bytes: usize,
}

/// Test fail point: subtree builds whose scratch directory is the one set
/// here fail (`false`) or panic (`true`).
#[cfg(test)]
static SUBTREE_FAIL: std::sync::Mutex<Option<(PathBuf, bool)>> = std::sync::Mutex::new(None);

fn build_subtree(
    partition: Partition,
    depth: usize,
    params: &SubtreeParams<'_>,
) -> Result<Subtree, Error> {
    #[cfg(test)]
    {
        let fail = SUBTREE_FAIL
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        if let Some((directory, panic)) = fail {
            if directory == params.config.scratch_dir {
                assert!(!panic, "injected subtree panic");
                return Err(Error::invariant("injected subtree failure"));
            }
        }
    }
    let mut output = tempfile::tempfile_in(&params.config.scratch_dir)?;
    let mut metrics = VectorV5ExternalBuildMetrics::default();
    let rabitq = match params.rabitq {
        Some((encoder, has_filters)) => Some(RabitqBuild {
            encoder: encoder.clone(),
            section: super::rabitq::SectionBuilder::default(),
            spool: tempfile::tempfile_in(&params.config.scratch_dir)?,
            has_filters,
        }),
        None => None,
    };
    let mut context = ExternalBuildContext {
        config: params.config,
        desc: params.desc,
        options: params.options,
        effective_target: params.effective_target,
        output: &mut output,
        nodes: Vec::new(),
        pages: Vec::new(),
        metadata_bytes: 0,
        metrics: &mut metrics,
        rabitq,
        threads: super::BuildThreads::SERIAL,
    };
    let root = build_partition(partition, depth, &mut context)?;
    if root != 0 {
        return Err(Error::invariant(
            "vector v5 subtree root is not its first node",
        ));
    }
    let nodes = std::mem::take(&mut context.nodes);
    let pages = std::mem::take(&mut context.pages);
    let rabitq = context.rabitq.take();
    let metadata_bytes = context.metadata_bytes;
    drop(context);
    let output_len = output.stream_position()?;
    Ok(Subtree {
        output,
        output_len,
        nodes,
        pages,
        rabitq: rabitq.map(|rabitq| (rabitq.spool, rabitq.section)),
        metrics,
        metadata_bytes,
    })
}

/// Append `subtree` to `context` where the serial build would have written
/// it; the subtree root's node number.
fn append_subtree(
    context: &mut ExternalBuildContext<'_>,
    mut subtree: Subtree,
) -> Result<u32, Error> {
    let node_base = u32::try_from(context.nodes.len())
        .map_err(|_| Error::invariant("vector v5 external tree exceeds u32 nodes"))?;
    let page_base = u32::try_from(context.pages.len())
        .map_err(|_| Error::invariant("vector v5 external page count exceeds u32"))?;
    let out_base = context.output.stream_position()?;
    subtree.output.flush()?;
    subtree.output.seek(SeekFrom::Start(0))?;
    let copied = std::io::copy(
        &mut (&mut subtree.output).take(subtree.output_len),
        context.output,
    )?;
    if copied != subtree.output_len {
        return Err(Error::invariant(
            "vector v5 subtree output length changed while appending",
        ));
    }
    drop(subtree.output);
    context.nodes.reserve(subtree.nodes.len());
    for mut node in subtree.nodes {
        for child in &mut node.children {
            *child = child
                .checked_add(node_base)
                .ok_or_else(|| Error::invariant("vector v5 external tree exceeds u32 nodes"))?;
        }
        if let Some(page) = node.page.as_mut() {
            *page = page
                .checked_add(page_base)
                .ok_or_else(|| Error::invariant("vector v5 external page count exceeds u32"))?;
        }
        context.nodes.push(node);
    }
    let shift = |block: &mut BlockRef| -> Result<(), Error> {
        block.offset = block
            .offset
            .checked_add(out_base)
            .ok_or_else(|| Error::invariant("vector v5 external offset overflows"))?;
        Ok(())
    };
    context.pages.reserve(subtree.pages.len());
    for mut page in subtree.pages {
        shift(&mut page.nav)?;
        shift(&mut page.exact)?;
        context.pages.push(page);
    }
    let mut rabitq_copied = 0u64;
    match (context.rabitq.as_mut(), subtree.rabitq) {
        (Some(rabitq), Some((mut spool, section))) => {
            spool.flush()?;
            spool.seek(SeekFrom::Start(0))?;
            let expected = section.blocks_len();
            rabitq_copied = std::io::copy(&mut (&mut spool).take(expected), &mut rabitq.spool)?;
            if rabitq_copied != expected {
                return Err(Error::invariant(
                    "vector v5 subtree rabitq spool length changed while appending",
                ));
            }
            rabitq.section.append_section(section)?;
        }
        (None, None) => {}
        _ => {
            return Err(Error::invariant(
                "vector v5 subtree and its parent disagree on the rabitq section",
            ))
        }
    }
    let metrics = &subtree.metrics;
    let parent = &mut *context.metrics;
    parent.partition_count = parent
        .partition_count
        .checked_add(metrics.partition_count)
        .ok_or_else(|| Error::invariant("vector v5 partition counter overflows"))?;
    parent.max_partition_depth = parent.max_partition_depth.max(metrics.max_partition_depth);
    parent.peak_sample_rows = parent.peak_sample_rows.max(metrics.peak_sample_rows);
    parent.peak_working_memory_bytes = parent
        .peak_working_memory_bytes
        .max(metrics.peak_working_memory_bytes);
    // The subtree's blocks went to its own scratch files first.
    parent.scratch_bytes_written = parent
        .scratch_bytes_written
        .saturating_add(metrics.scratch_bytes_written)
        .saturating_add(copied)
        .saturating_add(rabitq_copied);
    context.metadata_bytes = context
        .metadata_bytes
        .saturating_add(subtree.metadata_bytes);
    context.account_metadata()?;
    Ok(node_base)
}

/// Build `children` on the caller's thread plus the helpers `threads` gets and
/// append each subtree, in child order, as soon as it and every child
/// before it are done, so scratch holds few finished subtrees at a time.
fn build_children_parallel(
    children: Vec<Partition>,
    depth: usize,
    context: &mut ExternalBuildContext<'_>,
    threads: super::BuildThreads,
) -> Result<Vec<u32>, Error> {
    use std::sync::atomic::{AtomicBool, Ordering as AtomicOrdering};
    use std::sync::{Condvar, Mutex};

    let count = children.len();
    let encoder = context.rabitq.as_ref().map(|rabitq| rabitq.encoder.clone());
    let has_filters = context
        .rabitq
        .as_ref()
        .is_some_and(|rabitq| rabitq.has_filters);
    let params = SubtreeParams {
        config: context.config,
        desc: context.desc,
        options: context.options,
        effective_target: context.effective_target,
        rabitq: encoder.as_ref().map(|encoder| (encoder, has_filters)),
    };
    // Children are taken in order, so when child i is taken every child
    // before it has been taken and will publish a result.
    let jobs = Mutex::new(children.into_iter().enumerate());
    let results: Mutex<Vec<Option<Result<Subtree, Error>>>> =
        Mutex::new((0..count).map(|_| None).collect());
    let ready = Condvar::new();
    let abort = AtomicBool::new(false);

    // Take the next child, build it and publish the result; `false` when no
    // child is left or a build failed.
    let work_one = || -> bool {
        if abort.load(AtomicOrdering::Relaxed) {
            return false;
        }
        let job = jobs.lock().unwrap_or_else(|e| e.into_inner()).next();
        let Some((index, partition)) = job else {
            return false;
        };
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            build_subtree(partition, depth, &params)
        }))
        .unwrap_or_else(|_| Err(Error::invariant("vector v5 subtree build panicked")));
        if result.is_err() {
            abort.store(true, AtomicOrdering::Relaxed);
        }
        results.lock().unwrap_or_else(|e| e.into_inner())[index] = Some(result);
        ready.notify_all();
        true
    };

    let mut stage = threads.take(count.saturating_sub(1));
    let mut child_nodes = Vec::with_capacity(count);
    std::thread::scope(|scope| -> Result<(), Error> {
        for _ in 0..stage.count {
            let holds_slot = stage.hand_out_slot();
            let work_one = &work_one;
            let spawned = std::thread::Builder::new()
                .name("namidb-maint".into())
                .spawn_scoped(scope, move || {
                    crate::background::run_as_maintenance_helper(holds_slot, || while work_one() {})
                });
            if spawned.is_err() && holds_slot {
                // No thread: the others build its share.
                crate::background::release_build_slots(1);
            }
        }
        let outcome = (|| -> Result<(), Error> {
            for index in 0..count {
                let subtree = loop {
                    let taken = results.lock().unwrap_or_else(|e| e.into_inner())[index].take();
                    if let Some(result) = taken {
                        break result;
                    }
                    // Not done yet: build a child here, or wait for it.
                    if work_one() {
                        continue;
                    }
                    let mut guard = results.lock().unwrap_or_else(|e| e.into_inner());
                    while guard[index].is_none() {
                        guard = ready.wait(guard).unwrap_or_else(|e| e.into_inner());
                    }
                };
                child_nodes.push(append_subtree(context, subtree?)?);
            }
            Ok(())
        })();
        if outcome.is_err() {
            // Helpers stop after the child they are building.
            abort.store(true, AtomicOrdering::Relaxed);
        }
        outcome
    })?;
    Ok(child_nodes)
}

#[derive(Debug, Clone)]
struct SamplePoint {
    sample_hash: u64,
    value: f32,
    tie_hash: u64,
    id: [u8; 16],
}

impl PartialEq for SamplePoint {
    fn eq(&self, other: &Self) -> bool {
        self.sample_hash == other.sample_hash && self.id == other.id
    }
}

impl Eq for SamplePoint {}

impl PartialOrd for SamplePoint {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for SamplePoint {
    fn cmp(&self, other: &Self) -> Ordering {
        self.sample_hash
            .cmp(&other.sample_hash)
            .then_with(|| self.id.cmp(&other.id))
    }
}

fn partition_multiway(
    partition: &mut Partition,
    stats: &PartitionStats,
    requested_groups: usize,
    depth: usize,
    context: &mut ExternalBuildContext<'_>,
) -> Result<Vec<Partition>, Error> {
    let dim = context.desc.dim as usize;
    // For an all-equal partition, quantiles carry no information. The stream is
    // NodeId ordered, so exact rank ranges are a deterministic NodeId tie-break
    // and guarantee balanced progress.
    if stats.max_variance <= f64::EPSILON {
        return partition_by_rank(partition, requested_groups, dim, context);
    }
    if context.desc.metric != VectorMetric::Dot && super::kmeans_enabled() {
        if let Some(children) = partition_kmeans(partition, stats, depth, context)? {
            return Ok(children);
        }
    }

    let sample_capacity_by_budget = context
        .config
        .memory_budget_bytes
        .saturating_div(std::mem::size_of::<SamplePoint>().max(1) * 4)
        .max(2);
    let sample_limit = context
        .config
        .quantile_sample_rows
        .min(sample_capacity_by_budget)
        .min(partition.rows as usize)
        .max(2);
    // Split along the principal direction of a bounded hash sample (falling
    // back to the highest-variance axis): a single coordinate separates
    // natural clusters poorly in high dimensions, spreading neighbours over
    // many leaves. The sample costs at most `DIRECTION_SAMPLE_ROWS * dim`
    // floats.
    // Dot-product scores also grow with a row's norm, which the centred
    // principal direction ignores: dot-metric bases keep the axis split.
    let direction = if context.desc.metric == VectorMetric::Dot {
        None
    } else {
        split_direction(partition, stats.split_axis, depth, dim, context)?
    };
    let split_value = |vector: &[f32]| match &direction {
        Some(direction) => super::dot_f32(vector, direction),
        None => vector[stats.split_axis],
    };
    let mut heap = BinaryHeap::with_capacity(sample_limit);
    let mut reader = partition.reader(dim)?;
    while let Some(record) = read_record(&mut reader, dim, context.config.memory_budget_bytes)? {
        let point = SamplePoint {
            sample_hash: stable_hash(&record.id, stats.split_axis, depth, 0x51),
            value: split_value(&record.vector),
            tie_hash: stable_hash(&record.id, stats.split_axis, depth, 0xA7),
            id: record.id,
        };
        if heap.len() < sample_limit {
            heap.push(point);
        } else if heap.peek().is_some_and(|largest| point < *largest) {
            heap.pop();
            heap.push(point);
        }
        context.metrics.observe_working(
            heap.capacity()
                .saturating_mul(std::mem::size_of::<SamplePoint>())
                .saturating_add(record.logical_bytes()),
        );
    }
    context.metrics.peak_sample_rows = context.metrics.peak_sample_rows.max(heap.len());
    let mut sample = heap.into_vec();
    sample.sort_by(split_key_order);
    let groups = requested_groups.min(sample.len()).max(2);
    let mut cuts = Vec::with_capacity(groups - 1);
    for group in 1..groups {
        let index = group
            .checked_mul(sample.len())
            .ok_or_else(|| Error::invariant("vector v5 sample quantile index overflows"))?
            / groups;
        cuts.push(sample[index.min(sample.len() - 1)].clone());
    }

    let mut children =
        create_partitions(groups, &context.config.scratch_dir, dim, context.metrics)?;
    let mut reader = partition.reader(dim)?;
    while let Some(record) = read_record(&mut reader, dim, context.config.memory_budget_bytes)? {
        let key = SamplePoint {
            sample_hash: 0,
            value: split_value(&record.vector),
            tie_hash: stable_hash(&record.id, stats.split_axis, depth, 0xA7),
            id: record.id,
        };
        let child = cuts.partition_point(|cut| split_key_order(cut, &key) == Ordering::Less);
        children[child].append(&record)?;
        context.metrics.scratch_bytes_written = context
            .metrics
            .scratch_bytes_written
            .saturating_add(record.wire_bytes() as u64);
    }
    for child in &mut children {
        child.flush()?;
    }
    children.retain(|child| child.rows > 0);
    if children.len() < 2 || children.iter().any(|child| child.rows == partition.rows) {
        // A bounded sample can miss an extreme skew. Rank partitioning is the
        // deterministic progress fallback and remains sequential-I/O.
        return partition_by_rank(partition, requested_groups, dim, context);
    }
    Ok(children)
}

/// Split by nearest centroid of a k-means model trained on a bounded hash
/// sample of the partition (see [`super::kmeans_centroids`]). The sample is
/// at most `KMEANS_MAX_SAMPLE` rows and is shrunk to fit an eighth of the
/// memory budget; the assignment streams the spool once. `None` when the
/// sample cannot train a split or the split makes no progress, leaving the
/// partition to the direction split.
fn partition_kmeans(
    partition: &mut Partition,
    stats: &PartitionStats,
    depth: usize,
    context: &mut ExternalBuildContext<'_>,
) -> Result<Option<Vec<Partition>>, Error> {
    let dim = context.desc.dim as usize;
    let metric = context.desc.metric;
    let rows = partition.rows as usize;
    let groups = super::kmeans_group_count(rows, context.effective_target);
    // The sample is held twice (as read and as training rows).
    let row_bytes = dim.saturating_mul(std::mem::size_of::<f32>() * 2).max(1);
    // Leave the rest of the budget to the tree metadata and leaf emission.
    let by_budget = (context.config.memory_budget_bytes / 8) / row_bytes;
    let limit = super::kmeans_sample_rows(rows, groups).min(by_budget);
    if limit < groups.saturating_mul(2) {
        return Ok(None);
    }
    let sample = hash_sample(
        partition,
        dim,
        context.config.memory_budget_bytes,
        limit,
        |id| stable_hash(id, stats.split_axis, depth, 0x6B),
    )?;
    context.metrics.observe_working(
        sample
            .len()
            .saturating_add(groups)
            .saturating_mul(row_bytes),
    );
    let seed = sample
        .first()
        .map(|first| first.key.0 ^ depth as u64)
        .unwrap_or(depth as u64);
    let training = sample
        .iter()
        .map(|sample| sample.vector.as_slice())
        .collect::<Vec<_>>();
    let threads = context.threads;
    let (partition_rows, partition_bytes) = (partition.rows, partition.bytes);
    let Some(centroids) = super::kmeans_centroids(&training, groups, metric, seed, threads) else {
        return Ok(None);
    };
    drop(training);
    drop(sample);
    let norms: Vec<f32> = centroids.iter().map(|c| super::dot_lanes(c, c)).collect();
    let mut children = create_partitions(
        centroids.len(),
        &context.config.scratch_dir,
        dim,
        context.metrics,
    )?;
    let budget = context.config.memory_budget_bytes;
    let mut reader = partition.reader(dim)?;
    if threads.helpers() == 0 {
        while let Some(record) = read_record(&mut reader, dim, budget)? {
            let child = super::nearest_centroid(&record.vector, &centroids, &norms, metric);
            children[child].append(&record)?;
            context.metrics.scratch_bytes_written = context
                .metrics
                .scratch_bytes_written
                .saturating_add(record.wire_bytes() as u64);
        }
    } else {
        // 3.8 W5: a batch of frames at a time (at most an eighth of the
        // budget): decode and nearest centroid on several threads, appends
        // in row order.
        let row_bytes = (partition_bytes / partition_rows.max(1)).max(1) as usize;
        let batch_rows =
            ((budget / 8) / row_bytes.saturating_add(dim * 4)).clamp(1, ASSIGN_BATCH_ROWS);
        let mut batch: Vec<SpoolFrame> = Vec::with_capacity(batch_rows);
        loop {
            let frame = read_frame(&mut reader, dim, budget)?;
            let done = frame.is_none();
            batch.extend(frame);
            if batch.len() < batch_rows && !done {
                continue;
            }
            let nearest = threads.map_chunks(batch.len(), ASSIGN_MIN_CHUNK, |range| {
                batch[range]
                    .iter()
                    .map(|frame| {
                        let vector = decode_vector(&frame.payload, dim)?;
                        Ok(super::nearest_centroid(&vector, &centroids, &norms, metric))
                    })
                    .collect::<Result<Vec<usize>, Error>>()
            });
            context.metrics.observe_working(
                batch
                    .iter()
                    .map(|frame| frame.payload.capacity().saturating_add(dim * 4))
                    .sum::<usize>(),
            );
            let mut frames = batch.drain(..);
            for chunk in nearest {
                for child in chunk? {
                    let frame = frames
                        .next()
                        .ok_or_else(|| Error::invariant("vector v5 assignment lost a row"))?;
                    children[child].append_frame(&frame)?;
                    context.metrics.scratch_bytes_written = context
                        .metrics
                        .scratch_bytes_written
                        .saturating_add(frame.wire_bytes() as u64);
                }
            }
            drop(frames);
            if done {
                break;
            }
        }
    }

    for child in &mut children {
        child.flush()?;
    }
    children.retain(|child| child.rows > 0);
    if children.len() < 2 || children.iter().any(|child| child.rows == partition.rows) {
        return Ok(None);
    }
    Ok(Some(children))
}

/// 3.8 W5: rows per batch of a parallel k-means assignment, and rows per
/// thread chunk of it.
const ASSIGN_BATCH_ROWS: usize = 8192;
const ASSIGN_MIN_CHUNK: usize = 256;

/// Rows hashed into the split-direction sample.
const DIRECTION_SAMPLE_ROWS: usize = 256;

struct DirectionSample {
    key: (u64, [u8; 16]),
    vector: Vec<f32>,
}

impl PartialEq for DirectionSample {
    fn eq(&self, other: &Self) -> bool {
        self.key == other.key
    }
}

impl Eq for DirectionSample {}

impl PartialOrd for DirectionSample {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for DirectionSample {
    fn cmp(&self, other: &Self) -> Ordering {
        self.key.cmp(&other.key)
    }
}

fn split_direction(
    partition: &mut Partition,
    axis: usize,
    depth: usize,
    dim: usize,
    context: &mut ExternalBuildContext<'_>,
) -> Result<Option<Vec<f32>>, Error> {
    let limit = DIRECTION_SAMPLE_ROWS.min(partition.rows as usize);
    if limit < 2 {
        return Ok(None);
    }
    let sample = hash_sample(
        partition,
        dim,
        context.config.memory_budget_bytes,
        limit,
        |id| stable_hash(id, axis, depth, 0x3C),
    )?;
    context.metrics.observe_working(
        limit
            .saturating_mul(dim)
            .saturating_mul(std::mem::size_of::<f32>()),
    );
    let rows = sample
        .iter()
        .map(|sample| sample.vector.as_slice())
        .collect::<Vec<_>>();
    Ok(super::principal_direction(&rows, axis))
}

/// The rows of `partition` with the `limit` smallest `(hash(id), id)` keys,
/// in key order: a deterministic sample independent of spool order (a
/// max-heap on the key keeps the smallest). Only rows that enter the heap
/// are decoded; the partition's scan already validated every row.
fn hash_sample(
    partition: &mut Partition,
    dim: usize,
    budget: usize,
    limit: usize,
    hash: impl Fn(&[u8; 16]) -> u64,
) -> Result<Vec<DirectionSample>, Error> {
    let mut heap: BinaryHeap<DirectionSample> = BinaryHeap::with_capacity(limit + 1);
    let mut reader = partition.reader(dim)?;
    while let Some(frame) = read_frame(&mut reader, dim, budget)? {
        let id = frame.id();
        let key = (hash(&id), id);
        let enters = heap.len() < limit || heap.peek().is_some_and(|largest| key < largest.key);
        if !enters {
            continue;
        }
        let record = decode_frame(frame, dim)?;
        if heap.len() >= limit {
            heap.pop();
        }
        heap.push(DirectionSample {
            key,
            vector: record.vector,
        });
    }
    Ok(heap.into_sorted_vec())
}

fn split_key_order(left: &SamplePoint, right: &SamplePoint) -> Ordering {
    left.value
        .total_cmp(&right.value)
        .then_with(|| left.tie_hash.cmp(&right.tie_hash))
        .then_with(|| left.id.cmp(&right.id))
}

fn stable_hash(id: &[u8; 16], axis: usize, depth: usize, domain: u8) -> u64 {
    let mut bytes = [0u8; 16 + 8 + 8 + 1];
    bytes[..16].copy_from_slice(id);
    bytes[16..24].copy_from_slice(&(axis as u64).to_le_bytes());
    bytes[24..32].copy_from_slice(&(depth as u64).to_le_bytes());
    bytes[32] = domain;
    xxh3_64(&bytes)
}

fn create_partitions(
    count: usize,
    scratch_dir: &Path,
    dim: usize,
    metrics: &mut VectorV5ExternalBuildMetrics,
) -> Result<Vec<Partition>, Error> {
    let mut partitions = Vec::with_capacity(count);
    for _ in 0..count {
        partitions.push(Partition::create(scratch_dir, dim)?);
        metrics.scratch_bytes_written = metrics
            .scratch_bytes_written
            .saturating_add(SPOOL_HEADER_LEN);
    }
    Ok(partitions)
}

fn partition_by_rank(
    partition: &mut Partition,
    groups: usize,
    dim: usize,
    context: &mut ExternalBuildContext<'_>,
) -> Result<Vec<Partition>, Error> {
    let mut children =
        create_partitions(groups, &context.config.scratch_dir, dim, context.metrics)?;
    let rows = partition.rows;
    let mut reader = partition.reader(dim)?;
    let mut ordinal = 0u64;
    while let Some(record) = read_record(&mut reader, dim, context.config.memory_budget_bytes)? {
        let child = ((ordinal as u128 * groups as u128) / rows as u128) as usize;
        children[child.min(groups - 1)].append(&record)?;
        context.metrics.scratch_bytes_written = context
            .metrics
            .scratch_bytes_written
            .saturating_add(record.wire_bytes() as u64);
        ordinal += 1;
    }
    for child in &mut children {
        child.flush()?;
    }
    children.retain(|child| child.rows > 0);
    Ok(children)
}

fn write_leaf_page(
    partition: &mut Partition,
    node: usize,
    context: &mut ExternalBuildContext<'_>,
) -> Result<u32, Error> {
    let dim = context.desc.dim as usize;
    let rows = usize::try_from(partition.rows)
        .map_err(|_| Error::invariant("vector v5 leaf row count does not fit usize"))?;
    let code_capacity = rows
        .checked_mul(dim)
        .ok_or_else(|| Error::invariant("vector v5 leaf code capacity overflows"))?;
    let mut nav = NavPage {
        ids: Vec::with_capacity(rows),
        codes: Vec::with_capacity(code_capacity),
        scales: Vec::with_capacity(rows),
        filters: BTreeMap::new(),
    };
    let words = rows.div_ceil(64);
    let metric = context.desc.metric;
    let mut centroid = Vec::new();
    let mut center_scale = super::rabitq::CenterScale::default();
    if context.rabitq.is_some() {
        let leaf = &context.nodes[node];
        super::rabitq::leaf_center(&leaf.codes, leaf.scale, 1.0, &mut centroid);
    }
    let mut reader = partition.reader(dim)?;
    let mut ordinal = 0usize;
    while let Some(record) = read_record(&mut reader, dim, context.config.memory_budget_bytes)? {
        if context.rabitq.is_some() {
            center_scale.push(metric, &record.vector, &centroid);
        }
        nav.ids.push(record.id);
        let (codes, scale) = quantize_i8(&record.vector);
        if codes.len() != dim || !scale.is_finite() || scale < 0.0 {
            return Err(Error::invariant(
                "vector v5 external quantizer returned an invalid row",
            ));
        }
        nav.codes.extend(codes);
        nav.scales.push(scale);
        for (property, value) in &record.filters {
            let bitmap = nav
                .filters
                .entry(property.clone())
                .or_default()
                .entry(value.clone())
                .or_insert_with(|| vec![0u64; words]);
            bitmap[ordinal / 64] |= 1u64 << (ordinal % 64);
        }
        ordinal += 1;
        let nav_estimate = nav
            .ids
            .capacity()
            .saturating_mul(16)
            .saturating_add(nav.codes.capacity())
            .saturating_add(nav.scales.capacity().saturating_mul(4))
            .saturating_add(estimate_filter_map_bytes(&nav.filters))
            .saturating_add(record.logical_bytes());
        context.metrics.observe_working(nav_estimate);
        if nav_estimate > context.config.memory_budget_bytes {
            return Err(Error::invariant(format!(
                "vector v5 leaf requires {nav_estimate} logical bytes, above budget {}",
                context.config.memory_budget_bytes
            )));
        }
    }
    if ordinal != rows {
        return Err(Error::invariant(
            "vector v5 leaf row count changed while emitting nav page",
        ));
    }
    let nav_ref = write_nav_block(context.output, &nav)?;
    let rabitq_filters = match &context.rabitq {
        Some(rabitq) if rabitq.has_filters => Some(super::rabitq::serialize_filters(&nav.filters)?),
        _ => None,
    };
    // Drop page-local navigation allocations before the full-precision pass.
    drop(nav);
    let mut page_encoder = context.rabitq.as_ref().map(|rabitq| {
        let leaf = &context.nodes[node];
        super::rabitq::PageEncoder::new(
            &rabitq.encoder,
            &leaf.codes,
            leaf.scale,
            center_scale.finish(&centroid),
            rows,
        )
    });
    let memory_budget = context.config.memory_budget_bytes;
    let filter_bytes = rabitq_filters.as_ref().map_or(0, Vec::capacity);
    let exact_ref = {
        let rabitq = &mut context.rabitq;
        write_exact_block(
            context.output,
            partition,
            dim,
            memory_budget,
            context.metrics,
            |record, metrics| {
                if let (Some(encoder), Some(rabitq)) = (page_encoder.as_mut(), rabitq.as_mut()) {
                    encoder.push(&mut rabitq.encoder, &record.id, &record.vector)?;
                    let bytes = encoder
                        .logical_bytes()
                        .saturating_add(filter_bytes)
                        .saturating_add(record.logical_bytes());
                    metrics.observe_working(bytes);
                    if bytes > memory_budget {
                        return Err(Error::invariant(format!(
                            "vector v5 rabitq page requires {bytes} logical bytes, above budget \
                             {memory_budget}"
                        )));
                    }
                }
                Ok(())
            },
        )?
    };
    if let (Some(encoder), Some(rabitq)) = (page_encoder, context.rabitq.as_mut()) {
        let before = rabitq.section.metadata_bytes();
        rabitq
            .section
            .push_page(&mut rabitq.spool, &encoder.finish(rabitq_filters))?;
        context.metadata_bytes = context
            .metadata_bytes
            .saturating_add(rabitq.section.metadata_bytes().saturating_sub(before));
    }
    let page = u32::try_from(context.pages.len())
        .map_err(|_| Error::invariant("vector v5 external page count exceeds u32"))?;
    let page_capacity_before = context.pages.capacity();
    context.pages.push(PageRef {
        row_count: u32::try_from(rows)
            .map_err(|_| Error::invariant("vector v5 leaf rows exceed u32"))?,
        nav: nav_ref,
        exact: exact_ref,
    });
    context.metadata_bytes = context.metadata_bytes.saturating_add(
        context
            .pages
            .capacity()
            .saturating_sub(page_capacity_before)
            .saturating_mul(std::mem::size_of::<PageRef>()),
    );
    context.account_metadata()?;
    Ok(page)
}

fn estimate_filter_map_bytes(filters: &BTreeMap<String, BTreeMap<String, Vec<u64>>>) -> usize {
    filters
        .iter()
        .map(|(property, values)| {
            property
                .capacity()
                .saturating_add(std::mem::size_of::<String>() + 48)
                .saturating_add(
                    values
                        .iter()
                        .map(|(value, bitmap)| {
                            value
                                .capacity()
                                .saturating_add(bitmap.capacity().saturating_mul(8))
                                .saturating_add(std::mem::size_of::<String>() + 48)
                        })
                        .sum::<usize>(),
                )
        })
        .sum()
}

struct CrcCountingWriter<'a> {
    inner: &'a mut File,
    hasher: Hasher,
    written: u64,
}

impl<'a> CrcCountingWriter<'a> {
    fn new(inner: &'a mut File) -> Self {
        Self {
            inner,
            hasher: Hasher::new(),
            written: 0,
        }
    }

    fn finish(self) -> (u64, u32) {
        (self.written, self.hasher.finalize())
    }
}

impl Write for CrcCountingWriter<'_> {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        let written = self.inner.write(bytes)?;
        self.hasher.update(&bytes[..written]);
        self.written = self.written.saturating_add(written as u64);
        Ok(written)
    }

    fn flush(&mut self) -> std::io::Result<()> {
        self.inner.flush()
    }
}

fn write_nav_block(output: &mut File, nav: &NavPage) -> Result<BlockRef, Error> {
    let raw_len = bincode::DefaultOptions::new()
        .with_fixint_encoding()
        .serialized_size(nav)
        .map_err(|error| Error::invariant(format!("vector v5 nav size failed: {error}")))?;
    validate_block_lengths(raw_len, "navigation page")?;
    let offset = output.stream_position()?;
    let writer = CrcCountingWriter::new(output);
    // Navigation pages are int8 codes that barely compress: store them in a
    // raw-block frame, which any zstd decoder reads, and decode with a copy.
    let mut encoder =
        std::io::BufWriter::with_capacity(64 * 1024, RawFrameEncoder::new(writer, raw_len)?);
    bincode::DefaultOptions::new()
        .with_fixint_encoding()
        .serialize_into(&mut encoder, nav)
        .map_err(|error| Error::invariant(format!("vector v5 nav encode failed: {error}")))?;
    let writer = encoder
        .into_inner()
        .map_err(|error| Error::invariant(format!("vector v5 nav flush failed: {error}")))?
        .finish()?;
    let (wire_len, crc32) = writer.finish();
    make_block_ref(offset, wire_len, raw_len, crc32, "navigation page")
}

fn write_exact_block(
    output: &mut File,
    partition: &mut Partition,
    dim: usize,
    memory_budget: usize,
    metrics: &mut VectorV5ExternalBuildMetrics,
    mut on_record: impl FnMut(&SpoolRecord, &mut VectorV5ExternalBuildMetrics) -> Result<(), Error>,
) -> Result<BlockRef, Error> {
    let raw_len = partition
        .rows
        .checked_mul(dim as u64)
        .and_then(|value| value.checked_mul(4))
        .ok_or_else(|| Error::invariant("vector v5 exact block raw length overflows"))?;
    validate_block_lengths(raw_len, "exact page")?;
    let offset = output.stream_position()?;
    let writer = CrcCountingWriter::new(output);
    let mut encoder =
        std::io::BufWriter::with_capacity(64 * 1024, RawFrameEncoder::new(writer, raw_len)?);
    let mut reader = partition.reader(dim)?;
    let mut rows = 0u64;
    while let Some(record) = read_record(&mut reader, dim, memory_budget)? {
        for component in &record.vector {
            encoder.write_all(&component.to_le_bytes())?;
        }
        metrics.observe_working(record.logical_bytes());
        on_record(&record, metrics)?;
        rows += 1;
    }
    if rows != partition.rows {
        return Err(Error::invariant(
            "vector v5 leaf row count changed while emitting exact page",
        ));
    }
    let writer = encoder
        .into_inner()
        .map_err(|error| Error::invariant(format!("vector v5 exact page flush failed: {error}")))?
        .finish()?;
    let (wire_len, crc32) = writer.finish();
    make_block_ref(offset, wire_len, raw_len, crc32, "exact page")
}

fn validate_block_lengths(raw_len: u64, label: &str) -> Result<(), Error> {
    if raw_len == 0 || raw_len > MAX_RAW_BLOCK_BYTES {
        return Err(Error::invariant(format!(
            "vector v5 external {label} raw length {raw_len} is invalid"
        )));
    }
    Ok(())
}

fn make_block_ref(
    offset: u64,
    wire_len: u64,
    raw_len: u64,
    crc32: u32,
    label: &str,
) -> Result<BlockRef, Error> {
    if wire_len == 0 || wire_len > MAX_COMPRESSED_BLOCK_BYTES {
        return Err(Error::invariant(format!(
            "vector v5 external {label} compressed length {wire_len} is invalid"
        )));
    }
    Ok(BlockRef {
        offset,
        len: u32::try_from(wire_len)
            .map_err(|_| Error::invariant(format!("vector v5 {label} wire length exceeds u32")))?,
        raw_len: u32::try_from(raw_len)
            .map_err(|_| Error::invariant(format!("vector v5 {label} raw length exceeds u32")))?,
        crc32,
    })
}

fn write_footer(output: &mut File, footer: &Footer) -> Result<(), Error> {
    let footer_len = bincode::DefaultOptions::new()
        .with_fixint_encoding()
        .serialized_size(footer)
        .map_err(|error| Error::invariant(format!("vector v5 footer size failed: {error}")))?;
    if footer_len == 0 || footer_len > MAX_FOOTER_BYTES {
        return Err(Error::invariant(format!(
            "vector v5 external footer length {footer_len} is invalid"
        )));
    }
    let writer = CrcCountingWriter::new(output);
    let mut writer = writer;
    bincode::DefaultOptions::new()
        .with_fixint_encoding()
        .serialize_into(&mut writer, footer)
        .map_err(|error| Error::invariant(format!("vector v5 footer encode failed: {error}")))?;
    let (actual_len, crc32) = writer.finish();
    if actual_len != footer_len {
        return Err(Error::invariant(
            "vector v5 footer serialized length changed unexpectedly",
        ));
    }
    output.write_all(TRAILER_MAGIC)?;
    output.write_all(&footer_len.to_le_bytes())?;
    output.write_all(&crc32.to_le_bytes())?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::ops::Range;
    use std::sync::Arc;

    use async_trait::async_trait;
    use bytes::Bytes;
    use rand::{Rng, SeedableRng};
    use rand_chacha::ChaCha8Rng;

    use super::*;
    use crate::manifest::VectorQuantization;
    use crate::sst::vector::v5::{
        build_body_v5, VectorV5RangeSource, VectorV5Reader, VectorV5SearchOptions,
    };

    #[derive(Debug)]
    struct MemorySource(Bytes);

    #[async_trait]
    impl VectorV5RangeSource for MemorySource {
        async fn read_range(&self, range: Range<u64>) -> Result<Bytes, Error> {
            if range.start > range.end || range.end > self.0.len() as u64 {
                return Err(Error::invariant("test range is outside artifact"));
            }
            Ok(self.0.slice(range.start as usize..range.end as usize))
        }
    }

    fn descriptor(metric: VectorMetric, dim: u32) -> VectorIndexDescriptor {
        VectorIndexDescriptor {
            name: format!("external-{metric:?}"),
            label: "Doc".to_string(),
            property: "embedding".to_string(),
            dim,
            metric,
            r: 32,
            l_build: 64,
            alpha: 1.2,
            quantization: VectorQuantization::None,
        }
    }

    fn node_id(value: u32) -> [u8; 16] {
        let mut id = [0u8; 16];
        // Big-endian keeps the fixture's numeric order equal to the collector's
        // required bytewise NodeId order across 255 -> 256.
        id[..4].copy_from_slice(&value.to_be_bytes());
        id
    }

    fn normalize(vector: &mut [f32]) {
        let norm = vector.iter().map(|value| value * value).sum::<f32>().sqrt();
        if norm > 0.0 {
            for value in vector {
                *value /= norm;
            }
        }
    }

    fn rows(count: u32, dim: usize) -> Vec<([u8; 16], Vec<f32>)> {
        let mut rng = ChaCha8Rng::seed_from_u64(0xE571_0005);
        (0..count)
            .map(|ordinal| {
                let cluster = ordinal % 8;
                let mut vector = vec![0.0; dim];
                vector[cluster as usize % dim] = 1.0;
                for value in &mut vector {
                    *value += rng.gen_range(-0.03..0.03);
                }
                normalize(&mut vector);
                (node_id(ordinal), vector)
            })
            .collect()
    }

    fn config(directory: &Path, memory_budget_bytes: usize) -> VectorV5ExternalBuildConfig {
        VectorV5ExternalBuildConfig {
            scratch_dir: directory.to_path_buf(),
            memory_budget_bytes,
            quantile_sample_rows: 32,
        }
    }

    fn options(target: usize) -> VectorV5BuildOptions {
        VectorV5BuildOptions {
            target_rows_per_page: target,
            branch_factor: 4,
            compression_level: 1,
        }
    }

    fn build_external(
        directory: &Path,
        desc: &VectorIndexDescriptor,
        members: &[([u8; 16], Vec<f32>)],
        target: usize,
        memory: usize,
    ) -> VectorV5ExternalArtifact {
        let mut collector =
            VectorV5ExternalCollector::new(config(directory, memory)).expect("collector");
        for (id, vector) in members {
            collector.push(*id, vector, &BTreeMap::new()).expect("push");
        }
        collector
            .finish(desc, options(target))
            .expect("finish")
            .expect("artifact")
    }

    fn artifact_bytes(artifact: &mut VectorV5ExternalArtifact) -> Bytes {
        artifact.rewind().expect("rewind");
        let mut bytes = Vec::with_capacity(artifact.len as usize);
        artifact
            .file
            .read_to_end(&mut bytes)
            .expect("read artifact");
        assert_eq!(bytes.len() as u64, artifact.len);
        Bytes::from(bytes)
    }

    async fn open_artifact(artifact: &mut VectorV5ExternalArtifact) -> (Bytes, VectorV5Reader) {
        let bytes = artifact_bytes(artifact);
        let source = Arc::new(MemorySource(bytes.clone()));
        let reader = VectorV5Reader::open(source, bytes.len() as u64)
            .await
            .expect("open artifact");
        (bytes, reader)
    }

    #[tokio::test]
    async fn exact_all_page_results_match_in_memory_builder_for_all_metrics() {
        let members = rows(384, 16);
        let scratch = tempfile::tempdir().expect("scratch");
        for metric in [
            VectorMetric::Cosine,
            VectorMetric::Dot,
            VectorMetric::Euclidean,
        ] {
            let desc = descriptor(metric, 16);
            let mut external = build_external(scratch.path(), &desc, &members, 24, 256 * 1024);
            let (_, external_reader) = open_artifact(&mut external).await;
            let (memory_body, _) = build_body_v5(&desc, members.clone(), options(24))
                .expect("memory build")
                .expect("memory body");
            let memory_source = Arc::new(MemorySource(memory_body.clone()));
            let memory_reader = VectorV5Reader::open(memory_source, memory_body.len() as u64)
                .await
                .expect("memory open");
            let query = members[137].1.clone();
            let external_hits = external_reader
                .search(
                    &query,
                    20,
                    VectorV5SearchOptions {
                        nprobe: external_reader.page_count(),
                        max_nprobe: external_reader.page_count(),
                        rerank_factor: 32,
                        ..VectorV5SearchOptions::default()
                    },
                )
                .await
                .expect("external search");
            let memory_hits = memory_reader
                .search(
                    &query,
                    20,
                    VectorV5SearchOptions {
                        nprobe: memory_reader.page_count(),
                        max_nprobe: memory_reader.page_count(),
                        rerank_factor: 32,
                        ..VectorV5SearchOptions::default()
                    },
                )
                .await
                .expect("memory search");
            assert_eq!(external_hits, memory_hits, "{metric:?}");
            assert_eq!(external.stats.point_count, members.len() as u64);
        }
    }

    #[tokio::test]
    async fn singleton_base_roundtrips_all_metrics_with_filters_and_exact_metrics() {
        let scratch = tempfile::tempdir().expect("scratch");
        let node_id = node_id(7);
        let vector = vec![2.0, -1.0, 0.5];
        let filters = BTreeMap::from([
            ("active".to_string(), Value::Bool(true)),
            ("kind".to_string(), Value::Str("law".to_string())),
        ]);
        for metric in [
            VectorMetric::Cosine,
            VectorMetric::Dot,
            VectorMetric::Euclidean,
        ] {
            let desc = descriptor(metric, 3);
            let budget = MIN_MEMORY_BYTES;
            let mut collector = VectorV5ExternalCollector::new_base(config(scratch.path(), budget))
                .expect("base collector");
            collector
                .push(node_id, &vector, &filters)
                .expect("singleton row");
            let mut artifact = collector
                .finish(&desc, options(1))
                .expect("singleton finish")
                .expect("singleton artifact");

            assert_eq!(artifact.stats.point_count, 1, "{metric:?}");
            assert_eq!(artifact.stats.min_node_id, node_id, "{metric:?}");
            assert_eq!(artifact.stats.max_node_id, node_id, "{metric:?}");
            assert_eq!(
                artifact.stats.entry_medoid,
                super::super::layout_tag(metric, 0),
                "{metric:?}"
            );
            assert_eq!(artifact.metrics.input_rows, 1, "{metric:?}");
            assert_eq!(artifact.metrics.indexed_rows, 1, "{metric:?}");
            assert_eq!(artifact.metrics.page_count, 1, "{metric:?}");
            assert_eq!(artifact.metrics.partition_count, 1, "{metric:?}");
            assert_eq!(artifact.metrics.max_partition_depth, 0, "{metric:?}");
            assert!(
                artifact.metrics.peak_logical_memory_bytes <= budget,
                "{metric:?}: {:?}",
                artifact.metrics
            );

            let (_, reader) = open_artifact(&mut artifact).await;
            assert_eq!(reader.point_count(), 1, "{metric:?}");
            assert_eq!(reader.page_count(), 1, "{metric:?}");
            assert_eq!(reader.node_id_bounds(), (node_id, node_id), "{metric:?}");
            assert!(reader.supports_filter_property("active"), "{metric:?}");
            assert!(reader.supports_filter_property("kind"), "{metric:?}");
            let groups = [
                ("active".to_string(), vec![Value::Bool(true)]),
                ("kind".to_string(), vec![Value::Str("law".to_string())]),
            ];
            let options = VectorV5SearchOptions {
                nprobe: 1,
                max_nprobe: 1,
                rerank_factor: 8,
                ..VectorV5SearchOptions::default()
            };
            let filtered = reader
                .search_filter_groups(&vector, 4, options, &groups)
                .await
                .expect("singleton filtered search");
            assert_eq!(filtered.applied_filter_groups, 2, "{metric:?}");
            assert_eq!(filtered.probed_pages, 1, "{metric:?}");
            assert_eq!(filtered.eligible_rows_seen, 1, "{metric:?}");
            assert_eq!(filtered.hits.len(), 1, "{metric:?}");
            assert_eq!(filtered.hits[0].0, node_id, "{metric:?}");
            let expected_score = super::super::metric_score(metric, &vector, &vector).0 as f32;
            assert!(
                (filtered.hits[0].1 - expected_score).abs() < 1e-6,
                "{metric:?}: {:?}",
                filtered.hits
            );
            let exact = reader
                .search_exact_filter_groups(&vector, 4, &groups)
                .await
                .expect("singleton exact search");
            assert_eq!(exact, filtered, "{metric:?}");
        }
    }

    #[test]
    fn singleton_cosine_zero_is_empty_but_other_metrics_are_materialized() {
        let scratch = tempfile::tempdir().expect("scratch");
        for metric in [
            VectorMetric::Cosine,
            VectorMetric::Dot,
            VectorMetric::Euclidean,
        ] {
            let desc = descriptor(metric, 3);
            let mut collector =
                VectorV5ExternalCollector::new_base(config(scratch.path(), MIN_MEMORY_BYTES))
                    .expect("base collector");
            collector
                .push(node_id(1), &[0.0; 3], &BTreeMap::new())
                .expect("zero row");
            let artifact = collector.finish(&desc, options(1)).expect("finish");
            if metric == VectorMetric::Cosine {
                assert!(artifact.is_none(), "{metric:?}");
            } else {
                assert_eq!(
                    artifact.expect("zero singleton artifact").stats.point_count,
                    1,
                    "{metric:?}"
                );
            }
        }
    }

    #[tokio::test]
    async fn typed_filters_are_spooled_and_applied_page_locally_before_k() {
        let members = rows(256, 8);
        let scratch = tempfile::tempdir().expect("scratch");
        let desc = descriptor(VectorMetric::Cosine, 8);
        let mut collector =
            VectorV5ExternalCollector::new(config(scratch.path(), 128 * 1024)).expect("collector");
        for (ordinal, (id, vector)) in members.iter().enumerate() {
            let filters = BTreeMap::from([
                (
                    "color".to_string(),
                    Value::Str(if ordinal % 3 == 0 { "red" } else { "blue" }.to_string()),
                ),
                ("active".to_string(), Value::Bool(ordinal >= 128)),
            ]);
            collector.push(*id, vector, &filters).expect("push");
        }
        let mut artifact = collector
            .finish(&desc, options(16))
            .expect("finish")
            .expect("artifact");
        let (_, reader) = open_artifact(&mut artifact).await;
        assert!(reader.supports_filter_property("color"));
        assert!(reader.supports_filter_property("active"));
        let result = reader
            .search_filter_groups(
                &members[3].1,
                12,
                VectorV5SearchOptions {
                    nprobe: 1,
                    max_nprobe: reader.page_count(),
                    rerank_factor: 16,
                    ..VectorV5SearchOptions::default()
                },
                &[
                    ("color".to_string(), vec![Value::Str("red".to_string())]),
                    ("active".to_string(), vec![Value::Bool(true)]),
                ],
            )
            .await
            .expect("filtered search");
        assert_eq!(result.applied_filter_groups, 2);
        assert_eq!(result.hits.len(), 12);
        for (id, _) in result.hits {
            let ordinal = u32::from_be_bytes(id[..4].try_into().unwrap()) as usize;
            assert!(ordinal >= 128);
            assert_eq!(ordinal % 3, 0);
        }
    }

    #[test]
    fn artifact_is_deterministic_and_stream_contract_rejects_reordering() {
        let members = rows(192, 8);
        let scratch = tempfile::tempdir().expect("scratch");
        let desc = descriptor(VectorMetric::Dot, 8);
        let mut first = build_external(scratch.path(), &desc, &members, 7, 96 * 1024);
        let mut second = build_external(scratch.path(), &desc, &members, 7, 96 * 1024);
        assert_eq!(artifact_bytes(&mut first), artifact_bytes(&mut second));
        assert_eq!(
            std::fs::read_dir(scratch.path())
                .expect("successful scratch cleanup")
                .count(),
            0,
            "only anonymous artifact files may survive finish"
        );

        let mut collector =
            VectorV5ExternalCollector::new(config(scratch.path(), 96 * 1024)).expect("collector");
        collector
            .push(members[1].0, &members[1].1, &BTreeMap::new())
            .expect("first");
        assert!(collector
            .push(members[0].0, &members[0].1, &BTreeMap::new())
            .is_err());
    }

    #[test]
    fn explicit_base_constructor_emits_the_existing_bounded_v5_artifact() {
        let members = rows(192, 8);
        let scratch = tempfile::tempdir().expect("scratch");
        let desc = descriptor(VectorMetric::Cosine, 8);
        let build_config = config(scratch.path(), 128 * 1024);

        let mut explicit =
            VectorV5ExternalCollector::new_base(build_config.clone()).expect("base collector");
        let mut legacy =
            VectorV5ExternalCollector::new(build_config).expect("legacy collector alias");
        for (id, vector) in &members {
            explicit
                .push(*id, vector, &BTreeMap::new())
                .expect("explicit base row");
            legacy
                .push(*id, vector, &BTreeMap::new())
                .expect("legacy base row");
        }
        let mut explicit = explicit
            .finish(&desc, options(16))
            .expect("finish explicit base")
            .expect("explicit base artifact");
        let mut legacy = legacy
            .finish(&desc, options(16))
            .expect("finish legacy base")
            .expect("legacy base artifact");

        assert_eq!(artifact_bytes(&mut explicit), artifact_bytes(&mut legacy));
        assert_eq!(explicit.stats.dim, legacy.stats.dim);
        assert_eq!(explicit.stats.metric, legacy.stats.metric);
        assert_eq!(explicit.stats.point_count, legacy.stats.point_count);
        assert_eq!(explicit.stats.min_node_id, legacy.stats.min_node_id);
        assert_eq!(explicit.stats.max_node_id, legacy.stats.max_node_id);
        assert_eq!(explicit.stats.r, legacy.stats.r);
        assert_eq!(explicit.stats.l_build, legacy.stats.l_build);
        assert_eq!(explicit.stats.alpha, legacy.stats.alpha);
        assert_eq!(explicit.stats.entry_medoid, legacy.stats.entry_medoid);
        assert_eq!(explicit.metrics, legacy.metrics);
        assert_eq!(explicit.metrics.indexed_rows, members.len() as u64);
        assert!(explicit.metrics.peak_logical_memory_bytes <= 128 * 1024);
    }

    #[test]
    fn validates_rows_and_cosine_zero_filter_preserves_indexed_bounds() {
        let scratch = tempfile::tempdir().expect("scratch");
        let desc = descriptor(VectorMetric::Cosine, 4);
        let mut collector =
            VectorV5ExternalCollector::new(config(scratch.path(), MIN_MEMORY_BYTES))
                .expect("collector");
        collector
            .push(node_id(0), &[0.0; 4], &BTreeMap::new())
            .expect("zero is accepted into metric-agnostic spool");
        collector
            .push(node_id(1), &[1.0, 0.0, 0.0, 0.0], &BTreeMap::new())
            .expect("first indexed");
        assert!(collector
            .push(node_id(2), &[f32::NAN, 0.0, 0.0, 0.0], &BTreeMap::new())
            .is_err());
        assert!(collector
            .push(node_id(2), &[1.0, 0.0, 0.0], &BTreeMap::new())
            .is_err());
        collector
            .push(node_id(2), &[0.0, 1.0, 0.0, 0.0], &BTreeMap::new())
            .expect("second indexed");
        let artifact = collector
            .finish(&desc, options(2))
            .expect("finish")
            .expect("artifact");
        assert_eq!(artifact.stats.point_count, 2);
        assert_eq!(artifact.stats.min_node_id, node_id(1));
        assert_eq!(artifact.stats.max_node_id, node_id(2));
        assert_eq!(artifact.metrics.input_rows, 3);
        assert_eq!(artifact.metrics.indexed_rows, 2);
    }

    #[tokio::test]
    async fn tiny_pages_and_all_equal_axes_make_balanced_progress() {
        let members: Vec<_> = (0..97u32)
            .map(|ordinal| (node_id(ordinal), vec![1.0, 1.0, 1.0, 1.0]))
            .collect();
        let scratch = tempfile::tempdir().expect("scratch");
        let desc = descriptor(VectorMetric::Dot, 4);
        let mut artifact = build_external(scratch.path(), &desc, &members, 2, MIN_MEMORY_BYTES);
        assert!(artifact.metrics.partition_count > artifact.metrics.page_count);
        assert!(artifact.metrics.max_partition_depth < 16);
        let (_, reader) = open_artifact(&mut artifact).await;
        assert!(reader.page_count() >= members.len().div_ceil(2));
        let hits = reader
            .search(
                &[1.0; 4],
                5,
                VectorV5SearchOptions {
                    nprobe: reader.page_count(),
                    max_nprobe: reader.page_count(),
                    rerank_factor: 32,
                    ..VectorV5SearchOptions::default()
                },
            )
            .await
            .expect("search");
        assert_eq!(hits.len(), 5);
    }

    #[test]
    fn spool_corruption_is_detected_and_all_named_scratch_is_cleaned() {
        let scratch = tempfile::tempdir().expect("scratch");
        let desc = descriptor(VectorMetric::Cosine, 4);
        let members = rows(16, 4);
        let mut collector =
            VectorV5ExternalCollector::new(config(scratch.path(), MIN_MEMORY_BYTES))
                .expect("collector");
        for (id, vector) in &members {
            collector.push(*id, vector, &BTreeMap::new()).expect("push");
        }
        assert!(std::fs::read_dir(scratch.path())
            .expect("list")
            .next()
            .is_some());
        collector
            .spool
            .as_file_mut()
            .seek(SeekFrom::Start(SPOOL_HEADER_LEN + 4 + 3))
            .expect("seek");
        collector
            .spool
            .as_file_mut()
            .write_all(&[0xA5])
            .expect("corrupt");
        assert!(collector.finish(&desc, options(4)).is_err());
        assert_eq!(
            std::fs::read_dir(scratch.path())
                .expect("list after")
                .count(),
            0
        );
    }

    /// 3.8 W5: a subtree that fails or panics on a helper thread fails the
    /// build (no hang), and every scratch file is removed.
    #[test]
    fn parallel_subtree_failure_fails_the_build_and_cleans_scratch() {
        for panic in [false, true] {
            let scratch = tempfile::tempdir().expect("scratch");
            let desc = descriptor(VectorMetric::Cosine, 8);
            let members = rows(3_000, 8);
            let mut collector =
                VectorV5ExternalCollector::new(config(scratch.path(), 32 * 1024 * 1024))
                    .expect("collector");
            collector.set_build_threads(4);
            for (id, vector) in &members {
                collector.push(*id, vector, &BTreeMap::new()).expect("push");
            }
            *SUBTREE_FAIL.lock().unwrap() = Some((scratch.path().to_path_buf(), panic));
            let result = collector.finish(&desc, options(32));
            *SUBTREE_FAIL.lock().unwrap() = None;
            let error = result.expect_err("an injected subtree failure fails the build");
            let expected = if panic {
                "subtree build panicked"
            } else {
                "injected subtree failure"
            };
            assert!(error.to_string().contains(expected), "{error}");
            assert_eq!(
                std::fs::read_dir(scratch.path())
                    .expect("list after")
                    .count(),
                0
            );
        }
    }

    /// 3.8 W5: the same corpus gives the same bytes on 1 to 6 threads, with
    /// and without the RaBitQ section and with k-means splits off.
    #[test]
    fn thread_count_does_not_change_the_artifact() {
        let desc = descriptor(VectorMetric::Cosine, 8);
        let members = rows(2_500, 8);
        let build = |threads: usize| {
            let scratch = tempfile::tempdir().expect("scratch");
            let mut collector =
                VectorV5ExternalCollector::new(config(scratch.path(), 32 * 1024 * 1024))
                    .expect("collector");
            collector.set_build_threads(threads);
            for (id, vector) in &members {
                collector.push(*id, vector, &BTreeMap::new()).expect("push");
            }
            let mut artifact = collector
                .finish(&desc, options(24))
                .expect("finish")
                .expect("artifact");
            assert_eq!(artifact.metrics.build_threads, threads);
            artifact_bytes(&mut artifact)
        };
        for with_section in [true, false] {
            super::super::rabitq::SKIP_SECTION.with(|flag| flag.set(!with_section));
            let serial = build(1);
            for threads in 2..=6 {
                assert!(
                    build(threads) == serial,
                    "{threads} threads, section {with_section}"
                );
            }
            super::super::rabitq::SKIP_SECTION.with(|flag| flag.set(false));
        }
    }

    #[test]
    fn logical_peak_is_budget_bounded_and_independent_of_corpus_size() {
        let scratch = tempfile::tempdir().expect("scratch");
        let desc = descriptor(VectorMetric::Cosine, 16);
        let small_rows = rows(128, 16);
        let large_rows = rows(4_096, 16);
        // 4,096 rows at 8 rows/page deliberately create ~512 leaf descriptors;
        // 128 KiB is below that footer's measured 140 KiB requirement and must
        // be rejected. 384 KiB leaves room for the footer, the RaBitQ section
        // directory (56 B per page) and the fixed working set while still
        // being tiny relative to corpus payload.
        let budget = 384 * 1024;
        let small = build_external(scratch.path(), &desc, &small_rows, 8, budget);
        let large = build_external(scratch.path(), &desc, &large_rows, 8, budget);
        assert!(small.metrics.peak_logical_memory_bytes <= budget);
        assert!(large.metrics.peak_logical_memory_bytes <= budget);
        // The k-means direction sample is capped at budget / 8 (a budget
        // term, not a corpus term); everything else must not grow.
        assert!(
            large.metrics.peak_working_memory_bytes
                <= small
                    .metrics
                    .peak_working_memory_bytes
                    .saturating_mul(2)
                    .saturating_add(budget / 8)
                    .saturating_add(4096),
            "small={} large={}",
            small.metrics.peak_working_memory_bytes,
            large.metrics.peak_working_memory_bytes
        );
        assert!(large.metrics.resident_metadata_bytes > small.metrics.resident_metadata_bytes);
        assert!(large.metrics.partition_count > small.metrics.partition_count);
    }

    #[test]
    fn quantized_footer_navigation_tier_meets_ten_million_row_target() {
        let dim = 1_024usize;
        let rows = 10_000_000usize;
        let page_rows = 512usize;
        let leaves = rows.div_ceil(page_rows);
        let branch = 8usize;
        let nodes = leaves
            .checked_mul(branch)
            .expect("node estimate")
            .div_ceil(branch - 1);
        let estimated = nodes
            .checked_mul(dim + 4 + std::mem::size_of::<CentroidNode>() + 4)
            .expect("metadata estimate");
        assert!(
            estimated <= 32 * 1024 * 1024,
            "estimated centroid tier is {} MiB",
            estimated / (1024 * 1024)
        );
    }

    /// 3.6 c-t2b: a collector checkpointed after any prefix of its winner
    /// stream (its spool shipped as one or two slices) and resumed from those
    /// slices emits exactly the bytes of the collector that never stopped,
    /// including a filter property seen only as Null before the cut.
    #[test]
    fn resumed_collector_emits_the_uninterrupted_bytes_at_every_cut() {
        let members = rows(160, 8);
        let scratch = tempfile::tempdir().expect("scratch");
        let desc = descriptor(VectorMetric::Cosine, 8);
        let filters = |ordinal: usize| {
            let mut filters = BTreeMap::new();
            // Null for the first rows: only the collector's counters know
            // the property exists until a value shows up.
            filters.insert(
                "city".to_string(),
                if ordinal < 40 {
                    Value::Null
                } else {
                    Value::Str(["a", "b", "c"][ordinal % 3].to_string())
                },
            );
            filters
        };
        let build = |cut: Option<(usize, usize)>| -> Bytes {
            let mut collector =
                VectorV5ExternalCollector::new(config(scratch.path(), 96 * 1024)).expect("new");
            let mut start = 0;
            if let Some((first_slice, cut)) = cut {
                for (ordinal, (id, vector)) in members[..cut].iter().enumerate() {
                    collector
                        .push(*id, vector, &filters(ordinal))
                        .expect("push");
                    if ordinal + 1 == first_slice {
                        // An earlier checkpoint's slice boundary.
                        assert_eq!(collector.spool_state().input_rows, first_slice as u64);
                    }
                }
                // Two slices: [0, mid) and [mid, end), as two checkpoints
                // would upload them.
                let state = collector.spool_state();
                let mid = if first_slice == 0 {
                    0
                } else {
                    // Spool length after `first_slice` rows: header + rows.
                    let mut probe =
                        VectorV5ExternalCollector::new(config(scratch.path(), 96 * 1024))
                            .expect("probe");
                    for (ordinal, (id, vector)) in members[..first_slice].iter().enumerate() {
                        probe
                            .push(*id, vector, &filters(ordinal))
                            .expect("probe push");
                    }
                    probe.spool_len()
                };
                let (mut head, head_len, head_xxh3) = collector.copy_spool_tail(0).expect("head");
                let mut whole = Vec::new();
                head.read_to_end(&mut whole).expect("read head");
                assert_eq!(whole.len() as u64, head_len);
                assert_eq!(xxh3_64(&whole), head_xxh3);
                let (mut tail, tail_len, tail_xxh3) = collector.copy_spool_tail(mid).expect("tail");
                let mut tail_bytes = Vec::new();
                tail.read_to_end(&mut tail_bytes).expect("read tail");
                assert_eq!(tail_bytes.len() as u64, tail_len);
                assert_eq!(xxh3_64(&tail_bytes), tail_xxh3);
                assert_eq!(&whole[mid as usize..], &tail_bytes[..]);
                drop(collector);
                let build_config = config(scratch.path(), 96 * 1024);
                let mut spool =
                    VectorV5ExternalCollector::resume_spool(&build_config).expect("spool");
                spool
                    .as_file_mut()
                    .write_all(&whole[..mid as usize])
                    .expect("slice 1");
                spool.as_file_mut().write_all(&tail_bytes).expect("slice 2");
                collector =
                    VectorV5ExternalCollector::resume(build_config, spool, &state).expect("resume");
                assert_eq!(collector.spool_state(), state);
                start = cut;
            }
            for (offset, (id, vector)) in members[start..].iter().enumerate() {
                collector
                    .push(*id, vector, &filters(start + offset))
                    .expect("push rest");
            }
            let mut artifact = collector
                .finish(&desc, options(7))
                .expect("finish")
                .expect("artifact");
            artifact_bytes(&mut artifact)
        };
        let reference = build(None);
        for cut in [
            (0, 0),
            (0, 1),
            (0, 39),
            (20, 39),
            (40, 41),
            (50, 120),
            (100, 160),
        ] {
            assert_eq!(build(Some(cut)), reference, "cut {cut:?}");
        }

        // A damaged or short spool is refused.
        let mut collector =
            VectorV5ExternalCollector::new(config(scratch.path(), 96 * 1024)).expect("new");
        for (ordinal, (id, vector)) in members[..50].iter().enumerate() {
            collector
                .push(*id, vector, &filters(ordinal))
                .expect("push");
        }
        let state = collector.spool_state();
        let (mut file, _, _) = collector.copy_spool_tail(0).expect("copy");
        let mut bytes = Vec::new();
        file.read_to_end(&mut bytes).expect("read");
        let build_config = config(scratch.path(), 96 * 1024);
        let mut flipped = bytes.clone();
        let last = flipped.len() - 9;
        flipped[last] ^= 0x55;
        let mut spool = VectorV5ExternalCollector::resume_spool(&build_config).expect("spool");
        spool.as_file_mut().write_all(&flipped).expect("write");
        assert!(VectorV5ExternalCollector::resume(build_config.clone(), spool, &state).is_err());
        let mut spool = VectorV5ExternalCollector::resume_spool(&build_config).expect("spool");
        spool
            .as_file_mut()
            .write_all(&bytes[..bytes.len() - 4])
            .expect("write");
        assert!(VectorV5ExternalCollector::resume(build_config.clone(), spool, &state).is_err());
        let mut wrong = state.clone();
        wrong.input_rows += 1;
        let mut spool = VectorV5ExternalCollector::resume_spool(&build_config).expect("spool");
        spool.as_file_mut().write_all(&bytes).expect("write");
        assert!(VectorV5ExternalCollector::resume(build_config, spool, &wrong).is_err());
    }
}
