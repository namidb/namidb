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

const DEFAULT_CHECKPOINT_SECS: u64 = 180;
const DEFAULT_CHECKPOINT_BYTES: u64 = 256 * 1024 * 1024;
const DEFAULT_CHECKPOINT_TTL_SECS: u64 = 72 * 3600;
const DEFAULT_MAX_RESUMES: u32 = 5;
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
        Ok(Some(Self {
            interval: Duration::from_secs(secs),
            bytes,
            ttl: Duration::from_secs(ttl),
            max_resumes,
            remote_runs,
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
}

impl BuildKind {
    pub fn label(self) -> &'static str {
        match self {
            Self::TextReanalysis => "text_reanalysis",
            Self::TextBase => "text_base",
        }
    }

    fn slot(self) -> usize {
        match self {
            Self::TextReanalysis => 0,
            Self::TextBase => 1,
        }
    }

    pub const ALL: [BuildKind; 2] = [BuildKind::TextReanalysis, BuildKind::TextBase];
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
    pub docs: Vec<ChunkRef>,
    pub docs_len: u64,
    /// Processes that resumed this job.
    pub attempts: u32,
    /// `rows_scanned` when the last resume started (crash-loop breaker).
    pub rows_at_last_attempt: u64,
    pub created_at: DateTime<Utc>,
    pub updated_at: DateTime<Utc>,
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
    /// re-analysis) the index still uses the pre-folding analyzer. A dropped,
    /// re-created, migrated or filter-re-signed index fails this.
    pub fn applies_to(&self, manifest: &crate::manifest::Manifest) -> bool {
        let Some(descriptor) = manifest
            .text_indexes
            .iter()
            .find(|descriptor| descriptor.name == self.index)
        else {
            return false;
        };
        if self.kind == BuildKind::TextReanalysis && !descriptor.is_legacy_analyzer() {
            return false;
        }
        manifest.search_lsm.iter().any(|state| {
            state.kind == crate::search_lsm::SearchLsmKind::Text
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

static COUNTERS: [KindCounters; 2] = [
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
