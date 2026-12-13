//! Durable, resumable search index base builds.
//!
//! A base built from the node corpus (a full-text re-analysis, a
//! `CREATE FULLTEXT INDEX` over existing nodes, a filter rebuild) can run for
//! most of an hour on a large namespace. Before this module every stop of the
//! process (an idle stop, a respec, a crash, a spool-cap recycle) threw that
//! work away and the next start began again from a fresh basis.
//!
//! A build now checkpoints. It resumes against the **same basis manifest**,
//! which a durable retention lease keeps alive across processes, so every
//! completed chunk stays valid and the final artifact is byte-identical to an
//! uninterrupted build from that basis (an external sort's output does not
//! depend on where its runs were cut).
//!
//! Objects (no manifest field, no SST/FT4 change):
//!
//! - `manifest/pins/build-<job>.json`: an ordinary [`crate::pin::PinLease`]
//!   with [`crate::pin::PinScope::Point`] at the basis version. Janitors keep
//!   exactly that version's closure while it is unexpired; older janitors read
//!   it as a floor, which keeps more.
//! - `build/<job>/<uuid>.run` and `build/<job>/<uuid>.docs`: immutable
//!   chunks, the builder's sorted runs (self-validating, plus an xxh3 of the
//!   payload recorded in the checkpoint) and the document stream appended
//!   since the previous checkpoint.
//! - `build/<job>/ckpt-<seq>.json`: a create-only family; the highest sequence
//!   is the job's state. Two writers resuming one job collide on the next
//!   sequence and the loser aborts ([`Error::Precondition`]), so two processes
//!   never both advance one job.
//!
//! `NAMIDB_SEARCH_BUILD_CHECKPOINT_SECS=0` disables all of it: builds behave
//! exactly as in 3.5.4.
//!
//! Vector bases (3.6 c-t2b) use the same jobs: [`BuildKind::VectorBase`]. The
//! V5 collector's state is its append-only spool, so a vector job's chunks
//! are `build/<job>/<uuid>.spool` slices of that spool (in
//! [`BuildCheckpoint::docs`]) plus the collector counters in
//! [`BuildCheckpoint::vector`]. A resume downloads the slices back into a
//! local spool and the final partitioning reads exactly the bytes an
//! uninterrupted build would have, so the artifact is byte-identical.
//! `NAMIDB_VECTOR_BUILD_CHECKPOINT=0` turns checkpoints off for vector bases
//! only.
//!
//! [`sweep_dead_jobs`] (run in the background after a namespace opens)
//! deletes the jobs and leases no build can ever resume: a checkpoint that no
//! longer applies to the current manifest (the index was installed by another
//! engine, dropped, re-created or re-signed), a lost basis, or a lease left
//! without any job.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use chrono::{DateTime, Utc};
use futures::TryStreamExt;
use object_store::path::Path;
use object_store::{ObjectStore, ObjectStoreExt, PutMode, PutOptions, PutPayload};
use serde::{Deserialize, Serialize};
use uuid::Uuid;

use crate::error::{Error, Result};
use crate::paths::NamespacePaths;
use crate::pin::{PinScope, RetentionPin};

/// Seconds between two checkpoints of a running base build. `0` disables
/// checkpoints (3.5.4 behaviour: a stopped build restarts from scratch).
pub const CHECKPOINT_SECS_ENV: &str = "NAMIDB_SEARCH_BUILD_CHECKPOINT_SECS";
/// Bytes of new sorted runs after which a checkpoint is due early.
pub const CHECKPOINT_BYTES_ENV: &str = "NAMIDB_SEARCH_BUILD_CHECKPOINT_BYTES";
/// Seconds a build's basis lease lives without renewal.
pub const CHECKPOINT_TTL_ENV: &str = "NAMIDB_SEARCH_BUILD_CHECKPOINT_TTL";
/// Resumes without scan progress after which a job is discarded and the
/// build starts fresh (crash-loop breaker).
pub const MAX_RESUMES_ENV: &str = "NAMIDB_SEARCH_BUILD_MAX_RESUMES";
/// `0` keeps the local copy of every checkpointed run (more local spool, no
/// ranged GETs during the final merge). Default: a checkpointed run is read
/// back from the object store and its local file is freed.
pub const REMOTE_RUNS_ENV: &str = "NAMIDB_SEARCH_BUILD_REMOTE_RUNS";
/// `0` keeps vector base builds un-checkpointed (3.6.0 behaviour) while
/// full-text builds still checkpoint.
pub const VECTOR_CHECKPOINT_ENV: &str = "NAMIDB_VECTOR_BUILD_CHECKPOINT";
/// Estimated bytes of member payload (the indexed label's rows) below which
/// a base build writes no checkpoint at all: no basis lease, no run or
/// document uploads, local runs only, as in 3.5.4 (3.8 W3). A stop during
/// such a build restarts it from scratch, which costs at most a few minutes.
/// `0` checkpoints every build (3.7 behaviour).
pub const CHECKPOINT_MIN_BYTES_ENV: &str = "NAMIDB_SEARCH_BUILD_CHECKPOINT_MIN_BYTES";
/// `0` disables the background sweep of dead build jobs after a namespace
/// opens (the periodic janitor still reclaims them after its `min_age`).
pub const OPEN_SWEEP_ENV: &str = "NAMIDB_SEARCH_BUILD_OPEN_SWEEP";
/// Delay between a namespace open and its dead-build sweep, in milliseconds.
pub const OPEN_SWEEP_DELAY_ENV: &str = "NAMIDB_SEARCH_BUILD_OPEN_SWEEP_DELAY_MS";
/// Most jobs one open sweep inspects (the rest wait for the next open or the
/// janitor).
pub const OPEN_SWEEP_MAX_JOBS_ENV: &str = "NAMIDB_SEARCH_BUILD_OPEN_SWEEP_MAX_JOBS";

const DEFAULT_CHECKPOINT_SECS: u64 = 180;
const DEFAULT_CHECKPOINT_BYTES: u64 = 256 * 1024 * 1024;
const DEFAULT_CHECKPOINT_TTL_SECS: u64 = 72 * 3600;
const DEFAULT_MAX_RESUMES: u32 = 5;
const DEFAULT_CHECKPOINT_MIN_BYTES: u64 = 2 * 1024 * 1024 * 1024;
/// Checkpoint body format this build writes and reads.
pub const CHECKPOINT_FORMAT: u32 = 1;

/// Checkpoint policy of the base builds of one process.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BuildCheckpointConfig {
    pub interval: Duration,
    pub bytes: u64,
    pub ttl: Duration,
    pub max_resumes: u32,
    pub remote_runs: bool,
    /// Builds whose estimated member payload is below this many bytes do
    /// not checkpoint ([`CHECKPOINT_MIN_BYTES_ENV`]; `0`: every build does).
    pub min_member_bytes: u64,
    /// Test hook: also due after this many node ids were observed since the
    /// previous checkpoint. Never read from the environment.
    pub every_ids: Option<u64>,
    /// Test hook: the build stops ([`Error::Cancelled`]) right after its
    /// n-th checkpoint, as if the process died there. Never read from the
    /// environment.
    pub stop_after: Option<u32>,
}

/// Per-namespace policy overrides (tests and benches): `Some` a policy,
/// `None` checkpoints off.
type Overrides = std::collections::HashMap<String, Option<BuildCheckpointConfig>>;

static OVERRIDES: std::sync::LazyLock<std::sync::Mutex<Overrides>> =
    std::sync::LazyLock::new(Default::default);

/// Test and bench hook: use `config` instead of the environment for the
/// builds of `namespace` (`None` removes the override).
#[doc(hidden)]
pub fn set_config_override(namespace: &str, config: Option<BuildCheckpointConfig>) {
    let mut overrides = OVERRIDES
        .lock()
        .unwrap_or_else(|poison| poison.into_inner());
    match config {
        Some(config) => {
            overrides.insert(namespace.to_owned(), Some(config));
        }
        None => {
            overrides.remove(namespace);
        }
    }
}

static VECTOR_OFF: std::sync::LazyLock<std::sync::Mutex<std::collections::HashSet<String>>> =
    std::sync::LazyLock::new(Default::default);

/// Test hook: vector base checkpoints off (`true`) or back to the
/// environment (`false`) for `namespace`, as with
/// `NAMIDB_VECTOR_BUILD_CHECKPOINT=0`.
#[doc(hidden)]
pub fn set_vector_disabled(namespace: &str, disabled: bool) {
    let mut off = VECTOR_OFF
        .lock()
        .unwrap_or_else(|poison| poison.into_inner());
    if disabled {
        off.insert(namespace.to_owned());
    } else {
        off.remove(namespace);
    }
}

/// Whether vector base builds of `paths` checkpoint (on top of
/// [`config_for`] being `Some`).
pub fn vector_checkpoints_enabled(paths: &NamespacePaths) -> bool {
    if VECTOR_OFF
        .lock()
        .unwrap_or_else(|poison| poison.into_inner())
        .contains(paths.namespace().as_str())
    {
        return false;
    }
    flag_enabled(|name| std::env::var(name), VECTOR_CHECKPOINT_ENV)
}

/// A boolean knob that defaults to on: `0`, `false`, `off` or `no` turn it
/// off.
pub fn flag_enabled(
    lookup: impl Fn(&str) -> std::result::Result<String, std::env::VarError>,
    name: &str,
) -> bool {
    !matches!(
        lookup(name)
            .map(|value| value.trim().to_ascii_lowercase())
            .as_deref(),
        Ok("0" | "false" | "off" | "no")
    )
}

/// Test hook: checkpoints off for the builds of `namespace`, as with
/// `NAMIDB_SEARCH_BUILD_CHECKPOINT_SECS=0` (cleared by
/// [`set_config_override`] with `None`).
#[doc(hidden)]
pub fn disable_for(namespace: &str) {
    OVERRIDES
        .lock()
        .unwrap_or_else(|poison| poison.into_inner())
        .insert(namespace.to_owned(), None);
}

/// The checkpoint policy of `paths`' builds: an override, else the
/// environment. `None` when checkpoints are off; an invalid setting turns
/// them off with a warning rather than failing every build.
pub fn config_for(paths: &NamespacePaths) -> Option<BuildCheckpointConfig> {
    if let Some(config) = OVERRIDES
        .lock()
        .unwrap_or_else(|poison| poison.into_inner())
        .get(paths.namespace().as_str())
    {
        return *config;
    }
    match BuildCheckpointConfig::from_env() {
        Ok(config) => config,
        Err(error) => {
            tracing::warn!(%error, "search build checkpoints disabled: invalid setting");
            None
        }
    }
}

impl BuildCheckpointConfig {
    /// The policy from the environment; `None` when checkpoints are off.
    pub fn from_env() -> Result<Option<Self>> {
        Self::from_lookup(|name| std::env::var(name))
    }

    /// The policy from `lookup` (the environment in production; a map in
    /// tests, which must not race on the process environment).
    pub fn from_lookup(
        lookup: impl Fn(&str) -> std::result::Result<String, std::env::VarError>,
    ) -> Result<Option<Self>> {
        let secs = env_u64(&lookup, CHECKPOINT_SECS_ENV, DEFAULT_CHECKPOINT_SECS)?;
        if secs == 0 {
            return Ok(None);
        }
        let bytes = env_u64(&lookup, CHECKPOINT_BYTES_ENV, DEFAULT_CHECKPOINT_BYTES)?.max(1);
        let ttl = env_u64(&lookup, CHECKPOINT_TTL_ENV, DEFAULT_CHECKPOINT_TTL_SECS)?.max(60);
        let max_resumes = u32::try_from(env_u64(
            &lookup,
            MAX_RESUMES_ENV,
            u64::from(DEFAULT_MAX_RESUMES),
        )?)
        .unwrap_or(u32::MAX)
        .max(1);
        let remote_runs = !matches!(
            lookup(REMOTE_RUNS_ENV)
                .map(|value| value.trim().to_ascii_lowercase())
                .as_deref(),
            Ok("0" | "false" | "off" | "no")
        );
        let min_member_bytes = env_u64(
            &lookup,
            CHECKPOINT_MIN_BYTES_ENV,
            DEFAULT_CHECKPOINT_MIN_BYTES,
        )?;
        Ok(Some(Self {
            interval: Duration::from_secs(secs),
            bytes,
            ttl: Duration::from_secs(ttl),
            max_resumes,
            remote_runs,
            min_member_bytes,
            every_ids: None,
            stop_after: None,
        }))
    }
}

fn env_u64(
    lookup: &impl Fn(&str) -> std::result::Result<String, std::env::VarError>,
    name: &str,
    default: u64,
) -> Result<u64> {
    match lookup(name) {
        Ok(value) if value.trim().is_empty() => Ok(default),
        Ok(value) => value
            .trim()
            .parse::<u64>()
            .map_err(|error| Error::precondition(format!("{name} must be an integer: {error}"))),
        Err(std::env::VarError::NotPresent) => Ok(default),
        Err(std::env::VarError::NotUnicode(_)) => {
            Err(Error::precondition(format!("{name} is not valid UTF-8")))
        }
    }
}

/// What a resumable build produces.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BuildKind {
    /// A full-text base re-tokenized with the folding analyzer
    /// (`CompactionBasis::prepare_text_reanalysis`).
    TextReanalysis,
    /// A routine full-text BasePrefix from the node corpus (a Building
    /// activation, a filter rebuild, a legacy base repair).
    TextBase,
    /// A vector (V5) BasePrefix from the node corpus (a Building activation,
    /// a filter rebuild, a legacy or shadow base). 3.6 c-t2b.
    VectorBase,
}

impl BuildKind {
    pub fn label(self) -> &'static str {
        match self {
            Self::TextReanalysis => "text_reanalysis",
            Self::TextBase => "text_base",
            Self::VectorBase => "vector_base",
        }
    }

    fn slot(self) -> usize {
        match self {
            Self::TextReanalysis => 0,
            Self::TextBase => 1,
            Self::VectorBase => 2,
        }
    }

    /// The kind of Search-LSM generation the build produces a base for.
    pub fn search_kind(self) -> crate::search_lsm::SearchLsmKind {
        match self {
            Self::TextReanalysis | Self::TextBase => crate::search_lsm::SearchLsmKind::Text,
            Self::VectorBase => crate::search_lsm::SearchLsmKind::Vector,
        }
    }

    pub const ALL: [BuildKind; 3] = [
        BuildKind::TextReanalysis,
        BuildKind::TextBase,
        BuildKind::VectorBase,
    ];
}

/// Deterministic job id: a restart derives the same id from the current
/// manifest and finds the job with one LIST. The basis version is not part of
/// it (a restart does not know it); the checkpoint records it.
pub fn job_id(kind: BuildKind, index: &str, generation_id: Uuid, source_signature: &str) -> String {
    let mut digest = xxhash_rust::xxh3::Xxh3::new();
    digest.update(b"NamiDB/SearchBuildJob/v1");
    digest.update(kind.label().as_bytes());
    digest.update(&(index.len() as u64).to_le_bytes());
    digest.update(index.as_bytes());
    digest.update(generation_id.as_bytes());
    digest.update(&(source_signature.len() as u64).to_le_bytes());
    digest.update(source_signature.as_bytes());
    format!("{:032x}", digest.digest128())
}

/// One immutable chunk object of a job (`build/<job>/<name>`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChunkRef {
    pub name: String,
    pub len: u64,
    /// xxh3 of the chunk's payload: for a run, its records after the header;
    /// for a document chunk, every byte.
    pub xxh3: u64,
}

/// Counters of a full-text base builder at a checkpoint (all derivable from
/// the document stream; a resume replays it and must reproduce them).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TextBuilderCounters {
    pub live_count: u64,
    pub min_lsn: u64,
    pub max_lsn: u64,
    pub total_len: u64,
    /// Hex NodeId of the last document, if any.
    pub last_node_id: Option<String>,
}

/// Counters of a V5 vector collector at a checkpoint
/// ([`crate::sst::vector::v5::external::VectorV5SpoolState`]): what `finish`
/// reads besides the spool bytes. A resume re-reads the spool and must
/// reproduce the derivable ones.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct VectorBuilderCounters {
    pub dim: Option<u32>,
    pub input_rows: u64,
    /// Hex NodeId of the last pushed row, if any.
    pub last_node_id: Option<String>,
    pub filter_properties: Vec<String>,
    pub max_record_wire_bytes: u64,
    pub peak_logical_memory_bytes: u64,
}

/// State of one resumable build (`build/<job>/ckpt-<seq>.json`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BuildCheckpoint {
    pub format: u32,
    pub job_id: String,
    pub kind: BuildKind,
    /// Sequence of this body in the job's create-only family.
    pub seq: u64,
    /// Fence epoch of the writer that wrote it.
    pub writer_epoch: u64,
    pub index: String,
    pub generation_id: Uuid,
    /// The generation's catalog signature in the manifests the job is valid
    /// for (the published one, before any re-signing).
    pub source_signature: String,
    /// Signature of the generation the build ran against (for a re-analysis,
    /// the re-signed derived manifest's).
    pub build_signature: String,
    /// `SearchLsmStatus` of the generation at the basis.
    pub status: crate::search_lsm::SearchLsmStatus,
    /// Manifest version the build reads (held by the lease).
    pub basis_version: u64,
    /// Segments of the generation at the basis that the new base replaces.
    pub basis_segment_ids: Vec<Uuid>,
    pub selected_event_ranges: Vec<[u64; 2]>,
    pub coverage_digest: u64,
    /// Identity of the output object (it is inside the artifact's bytes).
    pub sst_id: Uuid,
    /// Builder memory budget: it shapes block layout, so a resume reuses it.
    pub memory_budget_bytes: u64,
    /// Hex NodeId of the last node fully observed, `None` before the first.
    pub resume_after: Option<String>,
    /// Corpus rows (versions) consumed, for `SHOW INDEXES` progress.
    pub rows_scanned: u64,
    /// The corpus scan finished: a resume runs only the final merge.
    pub scan_complete: bool,
    pub live_rows: u64,
    pub live_total_len: u64,
    /// Winner digest of the rows observed before this checkpoint (chained:
    /// the build re-seeds its digest from it at every checkpoint).
    pub winner_digest_prefix: u64,
    pub builder: TextBuilderCounters,
    pub runs: Vec<ChunkRef>,
    /// The document stream chunks; for a vector build, the spool slices.
    pub docs: Vec<ChunkRef>,
    /// Bytes of `docs` (for a vector build, the spool length).
    pub docs_len: u64,
    /// Processes that resumed this job.
    pub attempts: u32,
    /// `rows_scanned` when the last resume started (crash-loop breaker).
    pub rows_at_last_attempt: u64,
    pub created_at: DateTime<Utc>,
    pub updated_at: DateTime<Utc>,
    /// The V5 collector's counters ([`BuildKind::VectorBase`] only).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vector: Option<VectorBuilderCounters>,
}

impl BuildCheckpoint {
    /// Chunk names this checkpoint keeps alive.
    pub fn chunk_names(&self) -> impl Iterator<Item = &str> {
        self.runs
            .iter()
            .chain(self.docs.iter())
            .map(|chunk| chunk.name.as_str())
    }

    /// Whether the job can still install into `manifest`: the generation it
    /// rebuilds is unchanged (id, published signature, status) and still
    /// starts with the segments the new base replaces, and (for a
    /// re-analysis) the index still waits for one (a legacy analyzer, or an
    /// `ALTER`'s pending one). A dropped, re-created, migrated or
    /// filter-re-signed index fails this.
    pub fn applies_to(&self, manifest: &crate::manifest::Manifest) -> bool {
        if self.kind == BuildKind::VectorBase {
            if !manifest
                .vector_indexes
                .iter()
                .any(|descriptor| descriptor.name == self.index)
            {
                return false;
            }
        } else {
            let Some(descriptor) = manifest
                .text_indexes
                .iter()
                .find(|descriptor| descriptor.name == self.index)
            else {
                return false;
            };
            if self.kind == BuildKind::TextReanalysis && !descriptor.needs_reanalysis() {
                return false;
            }
        }
        let search_kind = self.kind.search_kind();
        manifest.search_lsm.iter().any(|state| {
            state.kind == search_kind
                && state.index_name == self.index
                && state.generation_id == self.generation_id
                && state.catalog_signature == self.source_signature
                && state.status == self.status
                && state.segments.len() >= self.basis_segment_ids.len()
                && state
                    .segments
                    .iter()
                    .zip(&self.basis_segment_ids)
                    .all(|(segment, id)| segment.sst_id == *id)
        })
    }

    pub fn resume_after_id(&self) -> Result<Option<[u8; 16]>> {
        self.resume_after.as_deref().map(parse_node_hex).transpose()
    }
}

/// Hex form of a NodeId in checkpoint bodies.
pub fn node_hex(id: [u8; 16]) -> String {
    let mut out = String::with_capacity(32);
    for byte in id {
        out.push_str(&format!("{byte:02x}"));
    }
    out
}

pub fn parse_node_hex(text: &str) -> Result<[u8; 16]> {
    if text.len() != 32 {
        return Err(Error::invariant("build checkpoint node id is malformed"));
    }
    let mut out = [0u8; 16];
    for (slot, pair) in out.iter_mut().zip(text.as_bytes().chunks(2)) {
        let pair = std::str::from_utf8(pair)
            .map_err(|_| Error::invariant("build checkpoint node id is malformed"))?;
        *slot = u8::from_str_radix(pair, 16)
            .map_err(|_| Error::invariant("build checkpoint node id is malformed"))?;
    }
    Ok(out)
}

fn checkpoint_seq(name: &str) -> Option<u64> {
    name.strip_prefix("ckpt-")
        .and_then(|rest| rest.strip_suffix(".json"))
        .and_then(|hex| u64::from_str_radix(hex, 16).ok())
}

/// Every object of a job: `(file name, size, last_modified)`.
pub async fn list_job_objects(
    store: &dyn ObjectStore,
    paths: &NamespacePaths,
    job_id: &str,
) -> Result<Vec<object_store::ObjectMeta>> {
    store
        .list(Some(&paths.build_job_dir(job_id)))
        .try_collect::<Vec<_>>()
        .await
        .map_err(Error::ObjectStore)
}

/// The job's current checkpoint: the highest-sequence body that decodes and
/// names this job. `None` when the job has none.
pub async fn latest_checkpoint(
    store: &dyn ObjectStore,
    paths: &NamespacePaths,
    job_id: &str,
) -> Result<Option<BuildCheckpoint>> {
    let objects = list_job_objects(store, paths, job_id).await?;
    latest_checkpoint_in(store, &objects, job_id).await
}

pub(crate) async fn latest_checkpoint_in(
    store: &dyn ObjectStore,
    objects: &[object_store::ObjectMeta],
    job_id: &str,
) -> Result<Option<BuildCheckpoint>> {
    let mut bodies = objects
        .iter()
        .filter_map(|meta| {
            meta.location
                .filename()
                .and_then(checkpoint_seq)
                .map(|seq| (seq, meta.location.clone()))
        })
        .collect::<Vec<_>>();
    bodies.sort_by_key(|(seq, _)| std::cmp::Reverse(*seq));
    for (seq, location) in bodies {
        let body = match store.get(&location).await {
            Ok(result) => result.bytes().await.map_err(Error::ObjectStore)?,
            Err(object_store::Error::NotFound { .. }) => continue,
            Err(error) => return Err(Error::ObjectStore(error)),
        };
        match serde_json::from_slice::<BuildCheckpoint>(&body) {
            Ok(checkpoint)
                if checkpoint.format == CHECKPOINT_FORMAT
                    && checkpoint.job_id == job_id
                    && checkpoint.seq == seq =>
            {
                return Ok(Some(checkpoint));
            }
            _ => {
                tracing::warn!(path = %location, "ignoring an undecodable search build checkpoint");
            }
        }
    }
    Ok(None)
}

/// Write `checkpoint` as the next body of its job's family. A body already at
/// that sequence means another writer advanced the job: [`Error::Precondition`].
pub async fn put_checkpoint(
    store: &dyn ObjectStore,
    paths: &NamespacePaths,
    checkpoint: &BuildCheckpoint,
) -> Result<()> {
    let body = serde_json::to_vec(checkpoint)?;
    match store
        .put_opts(
            &paths.build_checkpoint(&checkpoint.job_id, checkpoint.seq),
            PutPayload::from(body),
            PutOptions::from(PutMode::Create),
        )
        .await
    {
        Ok(_) => Ok(()),
        Err(object_store::Error::AlreadyExists { .. }) => Err(Error::precondition(format!(
            "search build job {} checkpoint {} was written by another writer",
            checkpoint.job_id, checkpoint.seq
        ))),
        Err(error) => Err(Error::ObjectStore(error)),
    }
}

/// Delete every object of a job and its lease (best effort per object).
/// Returns the objects deleted.
pub async fn discard_job(
    store: &dyn ObjectStore,
    paths: &NamespacePaths,
    job_id: &str,
) -> Result<usize> {
    let objects = list_job_objects(store, paths, job_id).await?;
    let mut deleted = 0;
    // Checkpoints first: a job without a checkpoint is never resumed.
    let (checkpoints, chunks): (Vec<_>, Vec<_>) = objects
        .into_iter()
        .partition(|meta| meta.location.filename().and_then(checkpoint_seq).is_some());
    for meta in checkpoints.into_iter().chain(chunks) {
        match store.delete(&meta.location).await {
            Ok(()) => deleted += 1,
            Err(object_store::Error::NotFound { .. }) => {}
            Err(error) => return Err(Error::ObjectStore(error)),
        }
    }
    match store.delete(&paths.build_pin_object(job_id)).await {
        Ok(()) | Err(object_store::Error::NotFound { .. }) => {}
        Err(error) => return Err(Error::ObjectStore(error)),
    }
    Ok(deleted)
}

/// Job ids under `build/`.
pub async fn list_jobs(store: &dyn ObjectStore, paths: &NamespacePaths) -> Result<Vec<String>> {
    let listing = store
        .list_with_delimiter(Some(&paths.build_dir()))
        .await
        .map_err(Error::ObjectStore)?;
    Ok(listing
        .common_prefixes
        .iter()
        .filter_map(|prefix| prefix.filename().map(str::to_owned))
        .collect())
}

/// Whether a resumed build's failure comes from the job's own durable state
/// (a basis body or chunk is gone, a digest, record or invariant check
/// failed), so resuming again would fail again. Transient store errors, a
/// lost job race, cancellation and memory limits keep the job.
pub fn resume_failure_is_permanent(error: &Error) -> bool {
    match error {
        Error::Invariant(_) | Error::Corrupted { .. } => true,
        Error::ObjectStore(object_store::Error::NotFound { .. }) => true,
        Error::Io(io) => io
            .get_ref()
            .and_then(|inner| inner.downcast_ref::<object_store::Error>())
            .is_some_and(|inner| matches!(inner, object_store::Error::NotFound { .. })),
        _ => false,
    }
}

/// A job whose objects should be deleted once the build it serves is
/// installed (attached to the build's progress registration).
#[derive(Debug, Clone)]
pub struct DurableJob {
    pub(crate) store: Arc<dyn ObjectStore>,
    pub(crate) paths: NamespacePaths,
    pub(crate) job_id: String,
    pub(crate) kind: BuildKind,
}

impl DurableJob {
    pub fn job_id(&self) -> &str {
        &self.job_id
    }

    /// Delete the job (its objects and lease). Errors are logged.
    pub async fn discard(&self) {
        match discard_job(self.store.as_ref(), &self.paths, &self.job_id).await {
            Ok(objects) => tracing::debug!(
                job = %self.job_id,
                kind = self.kind.label(),
                objects,
                "search build job objects deleted"
            ),
            Err(error) => tracing::warn!(
                job = %self.job_id,
                kind = self.kind.label(),
                %error,
                "could not delete a finished search build job; the janitor reclaims it"
            ),
        }
    }

    /// [`Self::discard`] on a background task (never on a lock-holding path).
    pub fn discard_in_background(self) {
        match tokio::runtime::Handle::try_current() {
            Ok(handle) => {
                handle.spawn(async move { self.discard().await });
            }
            Err(_) => tracing::debug!(job = %self.job_id, "no runtime to delete a build job"),
        }
    }
}

/// Outcome counters (`namidb_search_build_*`).
#[derive(Debug, Default)]
struct KindCounters {
    checkpoints_written: AtomicU64,
    checkpoints_failed: AtomicU64,
    checkpoint_bytes: AtomicU64,
    resumed: AtomicU64,
    discarded: AtomicU64,
    crashloop: AtomicU64,
    completed: AtomicU64,
}

static COUNTERS: [KindCounters; 3] = [
    KindCounters {
        checkpoints_written: AtomicU64::new(0),
        checkpoints_failed: AtomicU64::new(0),
        checkpoint_bytes: AtomicU64::new(0),
        resumed: AtomicU64::new(0),
        discarded: AtomicU64::new(0),
        crashloop: AtomicU64::new(0),
        completed: AtomicU64::new(0),
    },
    KindCounters {
        checkpoints_written: AtomicU64::new(0),
        checkpoints_failed: AtomicU64::new(0),
        checkpoint_bytes: AtomicU64::new(0),
        resumed: AtomicU64::new(0),
        discarded: AtomicU64::new(0),
        crashloop: AtomicU64::new(0),
        completed: AtomicU64::new(0),
    },
    KindCounters {
        checkpoints_written: AtomicU64::new(0),
        checkpoints_failed: AtomicU64::new(0),
        checkpoint_bytes: AtomicU64::new(0),
        resumed: AtomicU64::new(0),
        discarded: AtomicU64::new(0),
        crashloop: AtomicU64::new(0),
        completed: AtomicU64::new(0),
    },
];

/// How a looked-up job ended up being used.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResumeOutcome {
    Resumed,
    /// Stale (index changed, basis gone, chunk missing, foreign epoch) or
    /// failed after a resume.
    Discarded,
    /// Discarded by the crash-loop breaker.
    CrashLoop,
}

pub(crate) fn record_resume(kind: BuildKind, outcome: ResumeOutcome) {
    let counters = &COUNTERS[kind.slot()];
    match outcome {
        ResumeOutcome::Resumed => &counters.resumed,
        ResumeOutcome::Discarded => &counters.discarded,
        ResumeOutcome::CrashLoop => &counters.crashloop,
    }
    .fetch_add(1, Ordering::Relaxed);
}

pub(crate) fn record_checkpoint(kind: BuildKind, ok: bool, bytes: u64) {
    let counters = &COUNTERS[kind.slot()];
    if ok {
        counters.checkpoints_written.fetch_add(1, Ordering::Relaxed);
        counters
            .checkpoint_bytes
            .fetch_add(bytes, Ordering::Relaxed);
    } else {
        counters.checkpoints_failed.fetch_add(1, Ordering::Relaxed);
    }
}

pub(crate) fn record_completed(kind: BuildKind) {
    COUNTERS[kind.slot()]
        .completed
        .fetch_add(1, Ordering::Relaxed);
}

/// Snapshot of the counters of one kind.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct BuildCounters {
    pub checkpoints_written: u64,
    pub checkpoints_failed: u64,
    pub checkpoint_bytes: u64,
    pub resumed: u64,
    pub discarded: u64,
    pub crashloop: u64,
    pub completed: u64,
}

/// Process-wide counters for `kind`.
pub fn counters(kind: BuildKind) -> BuildCounters {
    let counters = &COUNTERS[kind.slot()];
    BuildCounters {
        checkpoints_written: counters.checkpoints_written.load(Ordering::Relaxed),
        checkpoints_failed: counters.checkpoints_failed.load(Ordering::Relaxed),
        checkpoint_bytes: counters.checkpoint_bytes.load(Ordering::Relaxed),
        resumed: counters.resumed.load(Ordering::Relaxed),
        discarded: counters.discarded.load(Ordering::Relaxed),
        crashloop: counters.crashloop.load(Ordering::Relaxed),
        completed: counters.completed.load(Ordering::Relaxed),
    }
}

/// Where and how one build checkpoints: handed to the blocking build thread,
/// which drives the async object-store calls through `handle`.
pub(crate) struct CheckpointSession {
    pub(crate) store: Arc<dyn ObjectStore>,
    pub(crate) paths: NamespacePaths,
    pub(crate) handle: tokio::runtime::Handle,
    pub(crate) config: BuildCheckpointConfig,
    /// The job's last durable state, or the template of a fresh job (seq 0,
    /// not yet written).
    pub(crate) state: BuildCheckpoint,
    /// `true` once a checkpoint of this job exists in the store.
    pub(crate) durable: bool,
    /// Set when this build resumed a durable job.
    pub(crate) resumed: bool,
    lease: Option<RetentionPin>,
    last: Instant,
    ids_since: u64,
    commits: u32,
    pub(crate) progress: Option<Arc<crate::search_progress::BuildGuard>>,
}

impl std::fmt::Debug for CheckpointSession {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("CheckpointSession")
            .field("job_id", &self.state.job_id)
            .field("seq", &self.state.seq)
            .field("durable", &self.durable)
            .field("resumed", &self.resumed)
            .finish()
    }
}

impl CheckpointSession {
    pub(crate) fn new(
        store: Arc<dyn ObjectStore>,
        paths: NamespacePaths,
        handle: tokio::runtime::Handle,
        config: BuildCheckpointConfig,
        state: BuildCheckpoint,
        durable: bool,
    ) -> Self {
        Self {
            store,
            paths,
            handle,
            config,
            resumed: durable,
            state,
            durable,
            lease: None,
            last: Instant::now(),
            ids_since: 0,
            commits: 0,
            progress: None,
        }
    }

    pub(crate) fn kind(&self) -> BuildKind {
        self.state.kind
    }

    /// Run `future` to completion on the runtime from the blocking build
    /// thread, without holding a build slot.
    pub(crate) fn block_on<F: std::future::Future>(&self, future: F) -> F::Output {
        crate::background::idle(|| self.handle.block_on(future))
    }

    /// One more node id observed.
    pub(crate) fn observed_id(&mut self) {
        self.ids_since = self.ids_since.saturating_add(1);
    }

    /// Whether a checkpoint is due with `pending_bytes` of run bytes not yet
    /// checkpointed.
    pub(crate) fn due(&self, pending_bytes: u64) -> bool {
        self.last.elapsed() >= self.config.interval
            || pending_bytes >= self.config.bytes
            || self
                .config
                .every_ids
                .is_some_and(|every| self.ids_since >= every)
    }

    /// Write (or renew) the basis lease. Done before the first chunk upload,
    /// while this process still protects the basis in-process.
    pub(crate) fn ensure_lease(&mut self) -> Result<()> {
        if let Some(mut lease) = self.lease.take() {
            let renewed = self.block_on(lease.renew_if_due());
            self.lease = Some(lease);
            return renewed;
        }
        let pin = self.block_on(RetentionPin::acquire_at(
            self.store.clone(),
            self.paths.build_pin_object(&self.state.job_id),
            self.state.basis_version,
            PinScope::Point,
            self.config.ttl,
        ))?;
        self.lease = Some(pin);
        Ok(())
    }

    /// [`Self::ensure_lease`] from an async context (the open phase).
    pub(crate) async fn ensure_lease_async(&mut self) -> Result<()> {
        if let Some(lease) = self.lease.as_mut() {
            return lease.renew_if_due().await;
        }
        self.lease = Some(
            RetentionPin::acquire_at(
                self.store.clone(),
                self.paths.build_pin_object(&self.state.job_id),
                self.state.basis_version,
                PinScope::Point,
                self.config.ttl,
            )
            .await?,
        );
        Ok(())
    }

    /// Claim a resumed job: write its next checkpoint (attempts counted, this
    /// writer's epoch) before any work. A concurrent claimer collides on the
    /// sequence and one of the two gets [`Error::Precondition`].
    pub(crate) async fn claim(&mut self, writer_epoch: u64) -> Result<()> {
        let mut next = self.state.clone();
        next.seq = self.state.seq.saturating_add(1);
        next.writer_epoch = writer_epoch;
        next.attempts = next.attempts.saturating_add(1);
        next.rows_at_last_attempt = next.rows_scanned;
        next.updated_at = Utc::now();
        put_checkpoint(self.store.as_ref(), &self.paths, &next).await?;
        let previous = std::mem::replace(&mut self.state, next);
        if let Err(error) = self
            .store
            .delete(&self.paths.build_checkpoint(&previous.job_id, previous.seq))
            .await
        {
            tracing::debug!(%error, "superseded build checkpoint not deleted");
        }
        self.durable = true;
        self.resumed = true;
        self.last = Instant::now();
        Ok(())
    }

    /// Upload one file-backed chunk as `build/<job>/<uuid>.<extension>`.
    pub(crate) fn upload_file(
        &self,
        file: std::fs::File,
        len: u64,
        xxh3: u64,
        extension: &str,
    ) -> Result<ChunkRef> {
        let name = format!("{}.{extension}", Uuid::now_v7().simple());
        let path = self.paths.build_chunk(&self.state.job_id, &name);
        self.block_on(crate::spooled_object::put_spooled_object(
            self.store.clone(),
            &path,
            crate::spooled_object::SpooledObject::from_file(file, len),
        ))?;
        Ok(ChunkRef { name, len, xxh3 })
    }

    pub(crate) fn chunk_path(&self, name: &str) -> Path {
        self.paths.build_chunk(&self.state.job_id, name)
    }

    /// Make `next` the job's durable state (the next sequence of its family),
    /// then delete what the previous state kept and `next` does not.
    pub(crate) fn commit(&mut self, mut next: BuildCheckpoint) -> Result<()> {
        next.seq = if self.durable {
            self.state.seq.saturating_add(1)
        } else {
            self.state.seq.max(1)
        };
        next.updated_at = Utc::now();
        let bytes = next
            .runs
            .iter()
            .chain(next.docs.iter())
            .map(|chunk| chunk.len)
            .sum::<u64>();
        self.block_on(put_checkpoint(self.store.as_ref(), &self.paths, &next))?;
        let previous = std::mem::replace(&mut self.state, next);
        let was_durable = std::mem::replace(&mut self.durable, true);
        self.last = Instant::now();
        self.ids_since = 0;
        self.commits = self.commits.saturating_add(1);
        // Superseded objects: folded runs and the previous body. A crash
        // before these deletes leaves them to the janitor.
        let keep = self
            .state
            .chunk_names()
            .map(str::to_owned)
            .collect::<std::collections::HashSet<_>>();
        let mut stale = previous
            .chunk_names()
            .filter(|name| !keep.contains(*name))
            .map(|name| self.paths.build_chunk(&self.state.job_id, name))
            .collect::<Vec<_>>();
        if was_durable {
            stale.push(
                self.paths
                    .build_checkpoint(&self.state.job_id, previous.seq),
            );
        }
        let store = self.store.clone();
        self.block_on(async move {
            for path in stale {
                if let Err(error) = store.delete(&path).await {
                    if !matches!(error, object_store::Error::NotFound { .. }) {
                        tracing::debug!(%path, %error, "superseded build object not deleted");
                    }
                }
            }
        });
        if let Some(progress) = &self.progress {
            progress.attach_durable_job(DurableJob {
                store: self.store.clone(),
                paths: self.paths.clone(),
                job_id: self.state.job_id.clone(),
                kind: self.state.kind,
            });
        }
        record_checkpoint(self.state.kind, true, bytes);
        Ok(())
    }

    /// Test hook ([`BuildCheckpointConfig::stop_after`]): stop the build now.
    pub(crate) fn stop_requested(&self) -> bool {
        self.config
            .stop_after
            .is_some_and(|after| self.commits >= after)
    }

    /// The job this session writes, once it is durable.
    pub(crate) fn durable_job(&self) -> Option<DurableJob> {
        self.durable.then(|| DurableJob {
            store: self.store.clone(),
            paths: self.paths.clone(),
            job_id: self.state.job_id.clone(),
            kind: self.state.kind,
        })
    }
}

/// A lease or a checkpoint-less job is only judged dead once it is at least
/// this old (a build writes its lease, then uploads its first chunk, then
/// its first checkpoint).
const OPEN_SWEEP_UNCHECKPOINTED_GUARD_SECS: i64 = 3600;
const DEFAULT_OPEN_SWEEP_DELAY_MS: u64 = 5_000;
const DEFAULT_OPEN_SWEEP_MAX_JOBS: usize = 64;

/// Settings of the dead-build sweep a namespace open runs in the background.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OpenSweepConfig {
    pub delay: Duration,
    pub max_jobs: usize,
}

impl OpenSweepConfig {
    /// `None` when `NAMIDB_SEARCH_BUILD_OPEN_SWEEP=0`.
    pub fn from_env() -> Option<Self> {
        Self::from_lookup(|name| std::env::var(name))
    }

    pub fn from_lookup(
        lookup: impl Fn(&str) -> std::result::Result<String, std::env::VarError>,
    ) -> Option<Self> {
        if !flag_enabled(&lookup, OPEN_SWEEP_ENV) {
            return None;
        }
        let delay = env_u64(&lookup, OPEN_SWEEP_DELAY_ENV, DEFAULT_OPEN_SWEEP_DELAY_MS)
            .unwrap_or(DEFAULT_OPEN_SWEEP_DELAY_MS);
        let max_jobs = env_u64(
            &lookup,
            OPEN_SWEEP_MAX_JOBS_ENV,
            DEFAULT_OPEN_SWEEP_MAX_JOBS as u64,
        )
        .ok()
        .and_then(|value| usize::try_from(value).ok())
        .unwrap_or(DEFAULT_OPEN_SWEEP_MAX_JOBS)
        .max(1);
        Some(Self {
            delay: Duration::from_millis(delay),
            max_jobs,
        })
    }
}

/// What one [`sweep_dead_jobs`] did.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DeadJobSweep {
    /// Jobs under `build/` (all of them, inspected or not).
    pub jobs_listed: usize,
    /// Jobs inspected and kept (resumable, or not provably dead yet).
    pub jobs_kept: usize,
    /// Jobs deleted with their lease.
    pub jobs_reclaimed: usize,
    /// Objects deleted under `build/`.
    pub objects_deleted: usize,
    /// Leases deleted (of reclaimed jobs, or left without any job).
    pub leases_deleted: usize,
    /// More jobs than `max_jobs`: the rest wait for the next sweep.
    pub truncated: bool,
}

static OPEN_SWEEP_RUNS: [AtomicU64; 4] = [
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
];
static OPEN_SWEEP_OBJECTS: AtomicU64 = AtomicU64::new(0);
static OPEN_SWEEP_JOBS: AtomicU64 = AtomicU64::new(0);
static OPEN_SWEEP_LEASES: AtomicU64 = AtomicU64::new(0);

/// Outcome of one open sweep, for `namidb_search_build_open_sweeps_total`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OpenSweepOutcome {
    /// Nothing under `build/` and no build lease.
    Clean,
    /// Leftovers found; nothing was provably dead.
    Kept,
    /// At least one dead job or lease was deleted.
    Reclaimed,
    /// A store error or the deadline stopped it (retried on the next open).
    Failed,
}

impl OpenSweepOutcome {
    pub const ALL: [OpenSweepOutcome; 4] = [
        OpenSweepOutcome::Clean,
        OpenSweepOutcome::Kept,
        OpenSweepOutcome::Reclaimed,
        OpenSweepOutcome::Failed,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::Clean => "clean",
            Self::Kept => "kept",
            Self::Reclaimed => "reclaimed",
            Self::Failed => "failed",
        }
    }

    fn slot(self) -> usize {
        match self {
            Self::Clean => 0,
            Self::Kept => 1,
            Self::Reclaimed => 2,
            Self::Failed => 3,
        }
    }

    /// The outcome a finished sweep reports.
    pub fn of(sweep: &DeadJobSweep) -> Self {
        if sweep.jobs_reclaimed > 0 || sweep.leases_deleted > 0 || sweep.objects_deleted > 0 {
            Self::Reclaimed
        } else if sweep.jobs_listed > 0 || sweep.jobs_kept > 0 {
            Self::Kept
        } else {
            Self::Clean
        }
    }
}

/// Count one open sweep (and what it deleted).
pub fn record_open_sweep(outcome: OpenSweepOutcome, sweep: Option<&DeadJobSweep>) {
    OPEN_SWEEP_RUNS[outcome.slot()].fetch_add(1, Ordering::Relaxed);
    if let Some(sweep) = sweep {
        OPEN_SWEEP_OBJECTS.fetch_add(sweep.objects_deleted as u64, Ordering::Relaxed);
        OPEN_SWEEP_JOBS.fetch_add(sweep.jobs_reclaimed as u64, Ordering::Relaxed);
        OPEN_SWEEP_LEASES.fetch_add(sweep.leases_deleted as u64, Ordering::Relaxed);
    }
}

/// Process-wide open sweep counters: runs by outcome, then
/// `(jobs, objects, leases)` reclaimed.
pub fn open_sweep_counters() -> ([(OpenSweepOutcome, u64); 4], (u64, u64, u64)) {
    (
        OpenSweepOutcome::ALL.map(|outcome| {
            (
                outcome,
                OPEN_SWEEP_RUNS[outcome.slot()].load(Ordering::Relaxed),
            )
        }),
        (
            OPEN_SWEEP_JOBS.load(Ordering::Relaxed),
            OPEN_SWEEP_OBJECTS.load(Ordering::Relaxed),
            OPEN_SWEEP_LEASES.load(Ordering::Relaxed),
        ),
    )
}

/// Delete the build jobs and leases of `manifest_store`'s namespace that no
/// build can ever resume, without waiting for the janitor's `min_age`
/// (gate F4: a job another engine finished, or one whose index was dropped,
/// kept its chunks forever and its lease pinned a basis for 72 h).
///
/// A job is dead when its latest checkpoint
/// - was taken at or below the current version and no longer
///   [applies](BuildCheckpoint::applies_to) to the current manifest (a
///   generation's identity, signature and status only move forward, so it can
///   never apply again), or
/// - names a basis version above the current one that does not exist (a
///   rewound history), or
/// - has no live lease (a resume refuses it).
///
/// A job without any checkpoint is dead when it has no live lease and all its
/// objects are older than an hour; a lease without any job object, once it
/// is an hour old. Everything else (a job that is still resumable, a build
/// running in another process) is kept. Reads one LIST of `build/` and one of
/// `manifest/pins/` when there is nothing to do; inspects at most `max_jobs`
/// jobs. Cancel-safe: every delete is independent.
pub async fn sweep_dead_jobs(
    manifest_store: &crate::manifest::ManifestStore,
    max_jobs: usize,
) -> Result<DeadJobSweep> {
    sweep_dead_jobs_at(manifest_store, max_jobs, Utc::now()).await
}

/// [`sweep_dead_jobs`] with ages and lease expiry judged at `now`: the
/// object store's time from a clock probe
/// ([`crate::clock_probe::probe_store_clock`]), so a host clock that runs
/// fast can neither age a fresh job past its guard nor void a running
/// build's lease.
pub async fn sweep_dead_jobs_at(
    manifest_store: &crate::manifest::ManifestStore,
    max_jobs: usize,
    now: DateTime<Utc>,
) -> Result<DeadJobSweep> {
    let store = manifest_store.store();
    let store = store.as_ref();
    let paths = manifest_store.paths();
    let mut sweep = DeadJobSweep::default();
    let mut jobs = list_jobs(store, paths).await?;
    jobs.sort();
    let mut leases: std::collections::BTreeMap<String, DateTime<Utc>> = Default::default();
    let mut pins = store.list(Some(&paths.pins_dir()));
    while let Some(meta) = pins.try_next().await.map_err(Error::ObjectStore)? {
        if let Some(job) = meta
            .location
            .filename()
            .and_then(|name| name.strip_prefix(crate::paths::BUILD_PIN_PREFIX))
            .and_then(|name| name.strip_suffix(".json"))
        {
            leases.insert(job.to_owned(), meta.last_modified);
        }
    }
    drop(pins);
    sweep.jobs_listed = jobs.len();
    if jobs.is_empty() && leases.is_empty() {
        return Ok(sweep);
    }
    let old = |modified: DateTime<Utc>| {
        (now - modified).num_seconds() >= OPEN_SWEEP_UNCHECKPOINTED_GUARD_SECS
    };
    // Loaded after the listing: a checkpoint read below was written before
    // this manifest was current or names a version above it.
    let current = manifest_store.load_current().await?;
    let current = &current.manifest;
    sweep.truncated = jobs.len() > max_jobs;
    for job in jobs.iter().take(max_jobs) {
        let objects = list_job_objects(store, paths, job).await?;
        if objects.is_empty() {
            continue;
        }
        let checkpoint = latest_checkpoint_in(store, &objects, job).await?;
        let lease_live = crate::pin::RetentionPin::read_live_lease_at(
            store,
            &paths.build_pin_object(job),
            now.timestamp(),
        )
        .await?
        .is_some();
        let dead = match &checkpoint {
            Some(checkpoint) if checkpoint.basis_version <= current.version => {
                !lease_live || !checkpoint.applies_to(current)
            }
            Some(checkpoint) => {
                // A basis above the current version: either a commit raced
                // this sweep (the version exists) or history was rewound.
                match manifest_store
                    .load_manifest_at(checkpoint.basis_version)
                    .await
                {
                    Ok(_) => false,
                    Err(Error::ManifestNotFound(_))
                    | Err(Error::ObjectStore(object_store::Error::NotFound { .. })) => true,
                    Err(error) => return Err(error),
                }
            }
            None => !lease_live && objects.iter().all(|meta| old(meta.last_modified)),
        };
        if !dead {
            sweep.jobs_kept += 1;
            continue;
        }
        let had_lease = leases.contains_key(job);
        sweep.objects_deleted += discard_job(store, paths, job).await?;
        sweep.jobs_reclaimed += 1;
        if had_lease {
            sweep.leases_deleted += 1;
        }
        tracing::info!(
            job = %job,
            kind = checkpoint.as_ref().map_or("unknown", |checkpoint| checkpoint.kind.label()),
            index = checkpoint.as_ref().map_or("", |checkpoint| checkpoint.index.as_str()),
            "deleted a search index build job no build can resume"
        );
    }
    let listed = jobs.iter().collect::<std::collections::HashSet<_>>();
    for (job, written) in &leases {
        if listed.contains(job) || !old(*written) {
            continue;
        }
        match store.delete(&paths.build_pin_object(job)).await {
            Ok(()) => sweep.leases_deleted += 1,
            Err(object_store::Error::NotFound { .. }) => {}
            Err(error) => return Err(Error::ObjectStore(error)),
        }
    }
    Ok(sweep)
}

#[cfg(test)]
mod tests {
    use object_store::memory::InMemory;

    use super::*;

    fn paths() -> NamespacePaths {
        NamespacePaths::new("t", namidb_core::NamespaceId::new("build-unit").unwrap())
    }

    pub(crate) fn sample(job: &str, seq: u64) -> BuildCheckpoint {
        BuildCheckpoint {
            format: CHECKPOINT_FORMAT,
            job_id: job.to_owned(),
            kind: BuildKind::TextBase,
            seq,
            writer_epoch: 1,
            index: "doc_body".into(),
            generation_id: Uuid::nil(),
            source_signature: "sig".into(),
            build_signature: "sig".into(),
            status: crate::search_lsm::SearchLsmStatus::Active,
            basis_version: 4,
            basis_segment_ids: vec![],
            selected_event_ranges: vec![[0, 3]],
            coverage_digest: 7,
            sst_id: Uuid::nil(),
            memory_budget_bytes: 1 << 20,
            resume_after: None,
            rows_scanned: 0,
            scan_complete: false,
            live_rows: 0,
            live_total_len: 0,
            winner_digest_prefix: 0,
            builder: TextBuilderCounters::default(),
            runs: vec![],
            docs: vec![],
            docs_len: 0,
            attempts: 0,
            rows_at_last_attempt: 0,
            created_at: Utc::now(),
            updated_at: Utc::now(),
            vector: None,
        }
    }

    #[test]
    fn job_ids_are_deterministic_and_separate_kinds_and_generations() {
        let a = job_id(BuildKind::TextBase, "i", Uuid::nil(), "s");
        assert_eq!(a, job_id(BuildKind::TextBase, "i", Uuid::nil(), "s"));
        assert_eq!(a.len(), 32);
        assert_ne!(a, job_id(BuildKind::TextReanalysis, "i", Uuid::nil(), "s"));
        assert_ne!(a, job_id(BuildKind::TextBase, "i", Uuid::max(), "s"));
        assert_ne!(a, job_id(BuildKind::TextBase, "i", Uuid::nil(), "s2"));
        // Length prefixes keep (index, signature) splits apart.
        assert_ne!(
            job_id(BuildKind::TextBase, "ab", Uuid::nil(), "c"),
            job_id(BuildKind::TextBase, "a", Uuid::nil(), "bc")
        );
    }

    #[test]
    fn the_policy_reads_its_settings_and_zero_turns_it_off() {
        let lookup = |pairs: &'static [(&'static str, &'static str)]| {
            move |name: &str| {
                pairs
                    .iter()
                    .find(|(key, _)| *key == name)
                    .map(|(_, value)| (*value).to_owned())
                    .ok_or(std::env::VarError::NotPresent)
            }
        };
        let defaults = BuildCheckpointConfig::from_lookup(lookup(&[]))
            .unwrap()
            .unwrap();
        assert_eq!(defaults.interval, Duration::from_secs(180));
        assert_eq!(defaults.bytes, 256 * 1024 * 1024);
        assert_eq!(defaults.ttl, Duration::from_secs(72 * 3600));
        assert_eq!(defaults.max_resumes, 5);
        assert!(defaults.remote_runs);
        assert_eq!((defaults.every_ids, defaults.stop_after), (None, None));
        // The escape hatch: 3.5.4 behaviour.
        assert!(
            BuildCheckpointConfig::from_lookup(lookup(&[(CHECKPOINT_SECS_ENV, "0")]))
                .unwrap()
                .is_none()
        );
        let set = BuildCheckpointConfig::from_lookup(lookup(&[
            (CHECKPOINT_SECS_ENV, " 30 "),
            (CHECKPOINT_BYTES_ENV, "0"),
            (CHECKPOINT_TTL_ENV, "5"),
            (MAX_RESUMES_ENV, "0"),
            (REMOTE_RUNS_ENV, "off"),
        ]))
        .unwrap()
        .unwrap();
        assert_eq!(set.interval, Duration::from_secs(30));
        assert_eq!(set.bytes, 1, "a zero byte trigger is clamped");
        assert_eq!(
            set.ttl,
            Duration::from_secs(60),
            "the lease TTL has a floor"
        );
        assert_eq!(set.max_resumes, 1);
        assert!(!set.remote_runs);
        assert!(
            BuildCheckpointConfig::from_lookup(lookup(&[(CHECKPOINT_SECS_ENV, "soon")])).is_err()
        );
    }

    #[test]
    fn vector_and_open_sweep_knobs_parse() {
        let lookup = |pairs: &'static [(&'static str, &'static str)]| {
            move |name: &str| {
                pairs
                    .iter()
                    .find(|(key, _)| *key == name)
                    .map(|(_, value)| (*value).to_owned())
                    .ok_or(std::env::VarError::NotPresent)
            }
        };
        assert!(flag_enabled(lookup(&[]), VECTOR_CHECKPOINT_ENV));
        assert!(!flag_enabled(
            lookup(&[(VECTOR_CHECKPOINT_ENV, " Off ")]),
            VECTOR_CHECKPOINT_ENV
        ));
        let defaults = OpenSweepConfig::from_lookup(lookup(&[])).unwrap();
        assert_eq!(defaults.delay, Duration::from_millis(5_000));
        assert_eq!(defaults.max_jobs, 64);
        assert!(OpenSweepConfig::from_lookup(lookup(&[(OPEN_SWEEP_ENV, "0")])).is_none());
        let set = OpenSweepConfig::from_lookup(lookup(&[
            (OPEN_SWEEP_DELAY_ENV, "0"),
            (OPEN_SWEEP_MAX_JOBS_ENV, "0"),
        ]))
        .unwrap();
        assert_eq!((set.delay, set.max_jobs), (Duration::ZERO, 1));
        assert_eq!(BuildKind::VectorBase.label(), "vector_base");
        assert_eq!(
            BuildKind::VectorBase.search_kind(),
            crate::search_lsm::SearchLsmKind::Vector
        );
        // A text checkpoint body without the vector field still decodes.
        let mut wire = serde_json::to_value(sample("j", 1)).unwrap();
        assert!(wire.get("vector").is_none());
        wire.as_object_mut().unwrap().remove("vector");
        let back: BuildCheckpoint = serde_json::from_value(wire).unwrap();
        assert_eq!(back.vector, None);
    }

    #[test]
    fn node_ids_round_trip_through_hex() {
        let id = [0xab; 16];
        assert_eq!(parse_node_hex(&node_hex(id)).unwrap(), id);
        assert!(parse_node_hex("zz").is_err());
    }

    #[tokio::test]
    async fn the_checkpoint_family_is_create_only_and_the_latest_wins() {
        let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let paths = paths();
        assert!(latest_checkpoint(store.as_ref(), &paths, "j")
            .await
            .unwrap()
            .is_none());
        put_checkpoint(store.as_ref(), &paths, &sample("j", 1))
            .await
            .unwrap();
        let mut second = sample("j", 2);
        second.rows_scanned = 9;
        put_checkpoint(store.as_ref(), &paths, &second)
            .await
            .unwrap();
        let latest = latest_checkpoint(store.as_ref(), &paths, "j")
            .await
            .unwrap()
            .unwrap();
        assert_eq!((latest.seq, latest.rows_scanned), (2, 9));
        // The loser of a race on the next sequence is refused.
        let error = put_checkpoint(store.as_ref(), &paths, &sample("j", 2))
            .await
            .unwrap_err();
        assert!(matches!(error, Error::Precondition(_)), "{error:?}");
        // An undecodable newer body is skipped.
        store
            .put(
                &paths.build_checkpoint("j", 3),
                PutPayload::from("{".as_bytes()),
            )
            .await
            .unwrap();
        let latest = latest_checkpoint(store.as_ref(), &paths, "j")
            .await
            .unwrap()
            .unwrap();
        assert_eq!(latest.seq, 2);
        assert_eq!(list_jobs(store.as_ref(), &paths).await.unwrap(), vec!["j"]);
        store
            .put(
                &paths.build_pin_object("j"),
                PutPayload::from("{}".as_bytes()),
            )
            .await
            .unwrap();
        assert_eq!(discard_job(store.as_ref(), &paths, "j").await.unwrap(), 3);
        assert!(list_jobs(store.as_ref(), &paths).await.unwrap().is_empty());
        assert!(store.head(&paths.build_pin_object("j")).await.is_err());
    }

    #[test]
    fn checkpoint_bodies_round_trip() {
        let mut body = sample("j", 5);
        body.resume_after = Some(node_hex([3; 16]));
        body.runs.push(ChunkRef {
            name: "a.run".into(),
            len: 10,
            xxh3: 11,
        });
        let wire = serde_json::to_vec(&body).unwrap();
        let back: BuildCheckpoint = serde_json::from_slice(&wire).unwrap();
        assert_eq!(back, body);
        assert_eq!(back.resume_after_id().unwrap(), Some([3; 16]));
        assert_eq!(back.chunk_names().collect::<Vec<_>>(), vec!["a.run"]);
    }
}
