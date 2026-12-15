//! The commit path of [`WriterSession`], split so a group commit can make a
//! batch durable OFF the writer lock (3.6 fw1, field items P1/P5).
//!
//! A commit has three phases:
//!
//! 1. **prepare** (under the writer, CPU only): encode the staged WAL
//!    segment once, build the next manifest, and capture the inputs of the
//!    cache deltas (node counts, full-text changes, memtable claimants).
//! 2. **durable I/O** ([`CommitPlan::run`], owns everything it needs, never
//!    touches the session): WAL PUT and manifest body PUT concurrently, then
//!    the pointer CAS (fencing) with the owed advisory. The cache-delta
//!    lookup of the rows' previous versions runs concurrently with those
//!    PUTs instead of before them.
//! 3. **install** (under the writer): apply the committed prefix to the
//!    memtable, advance the manifest and the durable watermark, publish.
//!
//! [`WriterSession::commit_batch`] runs the three phases back to back, as
//! before. The group committer instead calls [`WriterSession::seal_commit`]:
//! it prepares, spawns the I/O, and returns at once with a [`CommitWait`].
//! The writer is free again: later statements keep staging (they see the
//! sealed rows through the read-your-own-writes overlay, because sealed rows
//! stay staged until they install). When the I/O is done the committer takes
//! the writer and calls [`WriterSession::settle_in_flight`], which installs
//! the sealed prefix and leaves the rows staged after the seal pending; the
//! next `seal_commit` makes all of them durable with one more WAL PUT.
//!
//! Invariants:
//! - At most one sealed batch is in flight. It is always a prefix of the
//!   staged batch (`pending` records / payloads), never split by a request.
//! - No other manifest change is made while a batch is in flight: every
//!   manifest-mutating method settles it first ([`WriterSession::settle_in_flight`]).
//! - A failed in-flight commit drops EVERY staged row (shared fate): rows
//!   staged after the seal may have read the sealed rows. `dropped_batches`
//!   advances, so a group waiter learns its rows were not applied.
//! - Readers never see sealed rows before they are durable: the published
//!   memtable only changes at install.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;

use super::*;
use crate::op_timing::{timed_commit_io, CommitIoPart};
use crate::property_index::{MemtableClaimantDelta, NodeCountChanges, NodeCountState};

/// Commits made durable off the writer lock by [`WriterSession::seal_commit`].
static PIPELINED_COMMITS: AtomicU64 = AtomicU64::new(0);
/// Records that were staged while an earlier batch's durable I/O was in
/// flight and became durable with the next sealed batch.
static RECORDS_STAGED_DURING_IO: AtomicU64 = AtomicU64::new(0);
/// In-flight commits that failed and dropped every staged row.
static PIPELINE_FAILURES: AtomicU64 = AtomicU64::new(0);
/// Unique-key probes answered by a point seed instead of a label scan.
static UNIQUE_POINT_SEEDS: AtomicU64 = AtomicU64::new(0);

/// `NAMIDB_GROUP_COMMIT_PIPELINE` (default on): the group committer makes a
/// batch durable with the writer lock released, so statements keep staging
/// during the WAL/manifest round trips. `0` keeps 3.5.5's commit under the
/// writer lock.
pub fn group_commit_pipeline_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| !crate::background::env_flag_off("NAMIDB_GROUP_COMMIT_PIPELINE"))
}

/// `NAMIDB_UNIQUE_PROBE_POINT_SEED` (default on): a unique-constraint check
/// on a single String key the writer's unique index cannot answer yet reads
/// the key's sidecar postings (one probe pass over the SSTs) instead of
/// scanning the whole label. `0` keeps 3.5.5's label scan.
pub fn unique_point_seed_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| !crate::background::env_flag_off("NAMIDB_UNIQUE_PROBE_POINT_SEED"))
}

/// Per staged batch, how many single-key point seeds a unique check may take
/// before it falls back to one label scan (a complete map answers every
/// later key for free). Bounds a large per-row batch that has no batched
/// seed to `MAX_POINT_SEEDS_PER_BATCH` probe passes plus one scan.
pub(super) const MAX_POINT_SEEDS_PER_BATCH: u32 = 64;

/// Point seeds walk the staged overlay once each; above this many staged
/// distinct keys a label scan is the cheaper population.
pub(super) const MAX_STAGED_KEYS_FOR_POINT_SEED: usize = 512;

pub fn pipelined_commits() -> u64 {
    PIPELINED_COMMITS.load(Ordering::Relaxed)
}

pub fn records_staged_during_commit_io() -> u64 {
    RECORDS_STAGED_DURING_IO.load(Ordering::Relaxed)
}

pub fn pipeline_failures() -> u64 {
    PIPELINE_FAILURES.load(Ordering::Relaxed)
}

pub fn unique_point_seeds() -> u64 {
    UNIQUE_POINT_SEEDS.load(Ordering::Relaxed)
}

/// 3.6 c-write (CP-6): `NAMIDB_STAGED_DURING_COMMIT_MAX_BYTES` (default
/// 256 MiB): the most a writer stages (WAL record plus row, bytes) behind a
/// sealed commit whose durable I/O is still in flight. A statement that
/// would pass it fails with the retryable [`Error::StagingBacklog`] instead
/// of growing the staged batch for as long as the I/O stalls. `0` = no
/// bound (3.6.0-rc1).
pub fn staging_during_commit_cap_bytes() -> usize {
    let forced = STAGING_CAP_OVERRIDE.load(Ordering::Relaxed);
    if forced != usize::MAX {
        return forced;
    }
    static CAP: OnceLock<usize> = OnceLock::new();
    *CAP.get_or_init(|| {
        std::env::var("NAMIDB_STAGED_DURING_COMMIT_MAX_BYTES")
            .ok()
            .and_then(|raw| raw.trim().parse::<usize>().ok())
            .unwrap_or(256 << 20)
    })
}

static STAGING_CAP_OVERRIDE: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(usize::MAX);

/// Tests: force [`staging_during_commit_cap_bytes`] (`None` = the knob).
#[doc(hidden)]
pub fn set_staging_during_commit_cap_for_tests(cap: Option<usize>) {
    STAGING_CAP_OVERRIDE.store(cap.unwrap_or(usize::MAX), Ordering::Relaxed);
}

/// Statements refused by [`staging_during_commit_cap_bytes`].
static STAGING_BACKLOG_REFUSALS: AtomicU64 = AtomicU64::new(0);

pub fn staging_backlog_refusals() -> u64 {
    STAGING_BACKLOG_REFUSALS.load(Ordering::Relaxed)
}

/// 3.6 c-write (CP-6): `NAMIDB_STAGED_DURING_COMMIT_TOTAL_MAX_BYTES`
/// (default 1 GiB; `0` = no process-wide bound): what every writer of the
/// process together stages behind commits in flight.
pub fn staging_during_commit_total_cap_bytes() -> usize {
    let forced = STAGING_TOTAL_CAP_OVERRIDE.load(Ordering::Relaxed);
    if forced != usize::MAX {
        return forced;
    }
    static CAP: OnceLock<usize> = OnceLock::new();
    *CAP.get_or_init(|| {
        std::env::var("NAMIDB_STAGED_DURING_COMMIT_TOTAL_MAX_BYTES")
            .ok()
            .and_then(|raw| raw.trim().parse::<usize>().ok())
            .unwrap_or(1 << 30)
    })
}

/// Bytes every writer of the process stages behind a commit in flight (the
/// memory the commit pipeline holds beyond the sealed batches).
static STAGED_BEHIND_TOTAL: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

pub fn staged_during_commit_bytes() -> usize {
    STAGED_BEHIND_TOTAL.load(Ordering::Relaxed)
}

static STAGING_TOTAL_CAP_OVERRIDE: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(usize::MAX);

/// Tests: force [`staging_during_commit_total_cap_bytes`] (`None` = the
/// knob).
#[doc(hidden)]
pub fn set_staging_during_commit_total_cap_for_tests(cap: Option<usize>) {
    STAGING_TOTAL_CAP_OVERRIDE.store(cap.unwrap_or(usize::MAX), Ordering::Relaxed);
}

/// 3.6 cf-writes: writers holding a non-zero [`StagedBehind`] (the fair
/// share of [`staging_during_commit_total_cap_bytes`] divides by it).
static STAGERS_BEHIND: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// 3.6 cf-writes (WP-1): `NAMIDB_STAGED_DURING_COMMIT_REQUEST_EXEMPT`
/// (default on): once a statement (a staged request) is admitted behind an
/// in-flight commit, or nothing is staged ahead of it, its own rows are not
/// refused by the staging caps: the in-flight commit cannot settle while
/// the statement holds the writer, so refusing it midway refused it on every
/// retry. The caps still refuse a statement that starts behind a backlog.
/// `0` counts the statement's own rows (3.6 pre-fix).
fn request_exempt() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        !crate::background::env_flag_off("NAMIDB_STAGED_DURING_COMMIT_REQUEST_EXEMPT")
    })
}

/// 3.6 cf-writes (WP-2): `NAMIDB_STAGED_DURING_COMMIT_ROLLBACK_RELEASE`
/// (default on): a rolled-back statement's bytes leave the staging counters
/// with its rows. `0` keeps them counted until the next seal (3.6 pre-fix).
fn rollback_releases() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        !crate::background::env_flag_off("NAMIDB_STAGED_DURING_COMMIT_ROLLBACK_RELEASE")
    })
}

/// 3.6 cf-writes (WP-2): `NAMIDB_STAGED_DURING_COMMIT_FAIR_SHARE` (default
/// on): the process-wide cap refuses only a writer whose own staged bytes
/// are over its share of it (the cap divided by the writers staging behind
/// a commit), so a writer that staged little is never refused for others'
/// backlog. `0` refuses any writer once the process total is over the cap
/// (3.6 pre-fix).
fn process_fair_share() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| !crate::background::env_flag_off("NAMIDB_STAGED_DURING_COMMIT_FAIR_SHARE"))
}

/// Statements admitted past the staging caps by [`request_exempt`].
static STAGING_REQUEST_EXEMPTIONS: AtomicU64 = AtomicU64::new(0);

/// 3.6 cf-writes: staged requests that took what is staged behind an
/// in-flight commit past `NAMIDB_STAGED_DURING_COMMIT_MAX_BYTES` because
/// they were already admitted (or had nothing ahead of them).
pub fn staging_request_exemptions() -> u64 {
    STAGING_REQUEST_EXEMPTIONS.load(Ordering::Relaxed)
}

/// One writer's share of [`STAGED_BEHIND_TOTAL`].
#[derive(Debug, Default)]
struct StagedBehind(usize);

impl StagedBehind {
    fn add(&mut self, bytes: usize) {
        if bytes == 0 {
            return;
        }
        if self.0 == 0 {
            STAGERS_BEHIND.fetch_add(1, Ordering::Relaxed);
        }
        self.0 = self.0.saturating_add(bytes);
        STAGED_BEHIND_TOTAL.fetch_add(bytes, Ordering::Relaxed);
    }

    fn reset(&mut self) {
        self.release_to(0);
    }

    /// Lower this writer's share to `keep` bytes (no-op when at or below).
    fn release_to(&mut self, keep: usize) {
        if self.0 <= keep {
            return;
        }
        STAGED_BEHIND_TOTAL.fetch_sub(self.0 - keep, Ordering::Relaxed);
        self.0 = keep;
        if keep == 0 {
            STAGERS_BEHIND.fetch_sub(1, Ordering::Relaxed);
        }
    }
}

impl Drop for StagedBehind {
    fn drop(&mut self) {
        self.reset();
    }
}

/// Session-side pipeline state (a field of [`WriterSession`]).
#[derive(Debug, Default)]
pub(super) struct PipelineState {
    in_flight: Option<InFlight>,
    /// 3.6 c-write (CP-6): bytes staged since the in-flight batch was
    /// sealed.
    staged_since_seal: StagedBehind,
    /// 3.6 cf-writes: `staged_since_seal` when the open staged request
    /// began (`None` outside a request): the bytes ahead of it.
    request_base: Option<usize>,
    /// Point seeds taken by unique checks since the staged batch began.
    point_seeds: std::sync::atomic::AtomicU32,
    /// Recent drops as `(dropped_batches after the drop, floor)`: the drop
    /// removed only staged rows with an LSN above `floor`. With a sealed
    /// batch in flight a discard drops the rows staged after the seal only,
    /// so "the drop count changed" no longer means "my rows are gone".
    drop_floors: std::collections::VecDeque<DropRecord>,
}

impl PipelineState {
    /// Nothing is staged behind a commit in flight any more (a seal, a
    /// settle or a drop): an open request has nothing ahead of it.
    fn reset_staged_behind(&mut self) {
        self.staged_since_seal.reset();
        if let Some(base) = self.request_base.as_mut() {
            *base = 0;
        }
    }
}

/// One recorded drop of staged rows (see [`PipelineState::drop_floors`]).
#[derive(Debug, Clone)]
pub(super) struct DropRecord {
    /// `dropped_batches` after the drop.
    count: u64,
    /// The drop removed only staged rows with an LSN above `floor`.
    floor: u64,
    /// Set when the drop followed a failed in-flight commit (rv-commit
    /// CP-1): the rows in `(floor, sealed_last_lsn]` were in that commit,
    /// whose outcome may be unknown (a lost pointer-CAS response, a
    /// panicked I/O task). Their waiters must get the commit's error, never
    /// "rolled back, safe to retry".
    failure: Option<Arc<CommitFailure>>,
}

#[derive(Debug)]
pub(super) struct CommitFailure {
    sealed_last_lsn: u64,
    /// `Some(m)` when the error was `Error::Precondition(m)`: rebuilt as the
    /// same variant.
    precondition: Option<String>,
    /// `Some((version, detail))` when the outcome was unknown (3.6 S1): the
    /// waiters get the same indeterminate error, never "rolled back".
    unknown: Option<(u64, String)>,
    display: String,
}

impl CommitFailure {
    fn of(sealed_last_lsn: u64, error: &Error) -> Self {
        Self {
            sealed_last_lsn,
            precondition: match error {
                Error::Precondition(message) => Some(message.clone()),
                _ => None,
            },
            unknown: match error {
                Error::CommitOutcomeUnknown { version, detail } => Some((*version, detail.clone())),
                _ => None,
            },
            display: error.to_string(),
        }
    }

    fn error(&self) -> Error {
        if let Some((version, detail)) = &self.unknown {
            return Error::CommitOutcomeUnknown {
                version: *version,
                detail: detail.clone(),
            };
        }
        match &self.precondition {
            Some(message) => Error::Precondition(message.clone()),
            None => Error::precondition(format!(
                "the group commit this write joined failed: {}",
                self.display
            )),
        }
    }
}

/// `NAMIDB_DROP_KEEPS_COMMIT_ERROR` (default on; `0` = 3.6 pre-fix: a
/// failed in-flight commit settled by a DDL, a maintenance install or a
/// reopen is reported to its group waiters as "rolled back").
fn drop_keeps_commit_error() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !crate::background::env_flag_off("NAMIDB_DROP_KEEPS_COMMIT_ERROR"))
}

/// How many recent drops [`WriterSession::rows_dropped_since`] can tell
/// apart; an older registration is answered conservatively (dropped).
const DROP_FLOORS_KEPT: usize = 256;

struct InFlight {
    /// The sealed prefix: `pending.records[..records]` and
    /// `pending_payloads[..payloads]`.
    records: usize,
    payloads: usize,
    last_lsn: u64,
    /// `pending_node_mutations` of the sealed prefix alone.
    node_mutations: bool,
    handle: tokio::task::JoinHandle<DurableCommit>,
}

impl std::fmt::Debug for InFlight {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("InFlight")
            .field("records", &self.records)
            .field("payloads", &self.payloads)
            .field("last_lsn", &self.last_lsn)
            .finish()
    }
}

/// Returned by [`WriterSession::seal_commit`]: resolves when the sealed
/// batch's durable I/O has finished (successfully or not). It does not need
/// the writer; the holder then takes the writer and calls
/// [`WriterSession::settle_in_flight`] to install the outcome.
#[derive(Debug)]
pub struct CommitWait {
    done: tokio::sync::watch::Receiver<bool>,
    last_lsn: u64,
}

impl CommitWait {
    /// Wait for the sealed batch's I/O to finish. Cancel-safe: dropping the
    /// wait does not affect the commit.
    pub async fn io_done(mut self) {
        while !*self.done.borrow() {
            if self.done.changed().await.is_err() {
                // The I/O task ended (or panicked) without signalling;
                // `settle_in_flight` reports which.
                return;
            }
        }
    }

    /// Highest LSN the sealed batch makes durable.
    pub fn last_lsn(&self) -> u64 {
        self.last_lsn
    }
}

/// What a failed commit attempt asks the session to do with its staged rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum OnFailure {
    /// Inline `commit_batch`: keep the batch; the caller decides (3.5.5).
    KeepPending,
    /// A sealed group batch: shared fate, drop every staged row.
    DropAll,
}

/// Inputs of the cache deltas a node commit carries, captured at prepare.
struct DeltaInputs {
    /// Staged node ids, in staged-memtable order.
    ids: Vec<NodeId>,
    /// Node-count tracking: tracked properties and the new state per id.
    counts: Option<(BTreeSet<String>, Vec<Option<NodeCountState>>)>,
    /// Full-text change detection: specs and the staged record per id.
    text: Option<(
        Vec<crate::property_index::TextChangedSpec>,
        Vec<Option<NodeWriteRecord>>,
    )>,
    /// Memtable claimant delta minus its text changes (CPU only), or `None`
    /// when no accelerator needs it, or `Some(Err)` to invalidate.
    claimant: Option<Result<MemtableClaimantDelta>>,
    /// Committed state the rows' previous versions are read from.
    committed: Option<CommittedView>,
    label_dict: LabelDictionary,
}

struct CommittedView {
    current: LoadedManifest,
    memtable: Arc<MemtableSnapshot>,
    store: Arc<dyn ObjectStore>,
    paths: NamespacePaths,
    sst_cache: Option<SstCache>,
}

/// The durable half of a commit: owns every input, never touches the session.
pub(super) struct CommitPlan {
    io: DurableIo,
    deltas: DeltaInputs,
    records: usize,
    payloads: usize,
    last_lsn: u64,
    committed_node_mutations: bool,
}

struct DurableIo {
    manifest_store: ManifestStore,
    wal_store: WalStore,
    fence: WriterFence,
    base: LoadedManifest,
    label_dict: LabelDictionary,
    /// 3.6 fedge: edge types the batch wrote parallel rows for; the next
    /// manifest flags them (and raises the format stamp) in the same commit.
    parallel_types: BTreeSet<String>,
    seq: u64,
    last_lsn: u64,
    segment: Bytes,
    xxh3: u64,
    poisoned: bool,
}

/// Outcome of [`CommitPlan::run`].
pub(super) struct DurableCommit {
    outcome: Result<(u64, LoadedManifest)>,
    poisoned: bool,
    records: usize,
    payloads: usize,
    last_lsn: u64,
    committed_node_mutations: bool,
    node_count_changes: Option<NodeCountChanges>,
    claimant_delta: Option<MemtableClaimantDelta>,
    started: std::time::Instant,
}

/// The next manifest version: `base + 1` with one fresh WAL descriptor at
/// `seq` whose content hash is `xxh3` (shared by the inline and the
/// orphan-retry paths, and by `WriterSession::build_next`).
#[allow(clippy::too_many_arguments)]
pub(super) fn next_manifest(
    base: &LoadedManifest,
    writer_id: Uuid,
    label_dict: &LabelDictionary,
    parallel_types: &BTreeSet<String>,
    wal_store: &WalStore,
    seq: u64,
    last_lsn: u64,
    xxh3: u64,
) -> Manifest {
    let segment_path = wal_store.paths().wal_segment(seq);
    let mut next = base.manifest.next_version(writer_id);
    // Persist any label names interned since the last commit.
    next.label_dict = label_dict.clone();
    // Parallel relationship rows in this batch: flag their types and raise
    // the format stamp in the same commit (see parallel_edges).
    for edge_type in parallel_types {
        next.mark_parallel_edges(edge_type);
    }
    // 3.6 c-edges: the type cannot return to plain before this segment is
    // flushed.
    crate::parallel_meta::note_commit(&mut next, parallel_types, seq);
    next.wal_segments.push(WalSegmentDescriptor {
        seq,
        path: segment_path.as_ref().to_string(),
        last_lsn,
        // Content hash of the exact bytes `append_encoded` PUTs, so a
        // stalled-commit repair can prove the durable slot holds THIS
        // commit's segment before adopting it (see the descriptor docs).
        xxh3: Some(xxh3),
    });
    next
}

impl DurableIo {
    fn next(&self, seq: u64) -> Manifest {
        next_manifest(
            &self.base,
            self.fence.writer_id,
            &self.label_dict,
            &self.parallel_types,
            &self.wal_store,
            seq,
            self.last_lsn,
            self.xxh3,
        )
    }

    /// WAL PUT || manifest body PUT, then the pointer CAS (+ owed advisory).
    /// Same protocol, retries and failure resolution as 3.5.5's
    /// `commit_batch`.
    async fn run(&mut self) -> Result<(u64, LoadedManifest)> {
        let base_seq = self.seq;
        // The WAL segment path is fully determined by `seq`, so the next
        // manifest body is built before the WAL PUT lands and the two writes
        // are pipelined: `max(WAL, manifest body) + pointer CAS`. If the WAL
        // append fails, the body PUT is harmless: the pointer never moves,
        // the next manifest commit overwrites the reference, and the janitor
        // sweeps the orphan.
        let next = self.next(base_seq);
        // 3.8 W10: with `NAMIDB_COMMIT_ACK=body` the commit is acknowledged
        // once the WAL segment and the body landed; the pointer the previous
        // such commit still owes is settled in this same round.
        let body_ack = crate::commit_ack::body_ack_enabled();
        if let Some(error) = self.manifest_store.owed_pointer_failure() {
            // A previous commit's pointer never landed: commit nothing on
            // top of it (the reopen's claim publishes it).
            self.poisoned = true;
            return Err(error);
        }
        let owed = async {
            if body_ack {
                self.manifest_store.settle_owed_pointer().await
            } else {
                Ok(())
            }
        };
        // 3.8 W1: each request of the two round trips is timed
        // (`namidb_commit_io_seconds`).
        let (wal_result, body_result, owed_result) = tokio::join!(
            timed_commit_io(
                CommitIoPart::WalPut,
                self.wal_store
                    .append_encoded(base_seq, self.segment.clone()),
            ),
            timed_commit_io(
                CommitIoPart::BodyPut,
                self.manifest_store.put_body(&self.fence, &self.base, &next),
            ),
            owed,
        );
        if let Err(error) = owed_result {
            // This commit's own WAL segment and body may have landed on top
            // of the unpublished one: the claim's repair would publish both,
            // so its outcome is unknown.
            self.poisoned = true;
            return Err(error);
        }
        // Inspect `wal_result` by value WITHOUT `?` so an orphan-WAL
        // `Precondition` routes to the retry instead of propagating.
        match wal_result {
            Ok(_) => {
                let pointer = match body_result {
                    Ok(pointer) => pointer,
                    // 3.6 S1: the WAL landed and the body create's answer was
                    // lost: if the body landed too, a peer's stall repair
                    // publishes this commit. Not a failure to retry.
                    Err(Error::ObjectStore(error))
                        if crate::manifest::commit_outcome_check_enabled() =>
                    {
                        return Err(self.unknown_outcome(
                            next.version,
                            format!(
                                "the WAL segment landed but the manifest body PUT failed ({error})"
                            ),
                        ))
                    }
                    Err(error) => return Err(error),
                };
                if body_ack {
                    // 3.8 W10: the body owns the version and the WAL segment
                    // matches it, so the commit is durable now (a claim's
                    // stall repair publishes exactly this pointer). The
                    // pointer is created off the acknowledgement path.
                    if let Err(error) = self.manifest_store.owe_pointer(&pointer) {
                        return Err(self.unknown_outcome(
                            next.version,
                            format!("the owed pointer could not be scheduled ({error})"),
                        ));
                    }
                    crate::commit_ack::note_body_ack();
                    return Ok((base_seq, LoadedManifest::new(pointer, None, None, next)));
                }
                let version = next.version;
                let probe = PointerCasProbe::for_manifest(&next);
                // Two round trips, not three: the advisory for this version is
                // published with the next commit or flush. The previous
                // commit's advisory, if still owed, rides with this pointer
                // create (sent only now that this commit's Create-only body
                // landed, which proves no writer committed past the owed
                // version).
                let owed_advisory = self.manifest_store.publish_pending_advisory_unchecked();
                let (cas_result, advisory_result) = tokio::join!(
                    timed_commit_io(
                        CommitIoPart::PointerCas,
                        self.manifest_store.cas_pointer_deferring_advisory(
                            &self.fence,
                            &self.base,
                            next,
                            pointer
                        ),
                    ),
                    owed_advisory,
                );
                if let Err(error) = advisory_result {
                    tracing::warn!(
                        error = %error,
                        "advisory current.json PUT failed; it stays owed to the next commit"
                    );
                }
                let new_current = match cas_result {
                    Ok(current) => current,
                    Err(err @ (Error::Fenced { .. } | Error::ManifestCommitCas { .. })) => {
                        return Err(self.lost_after_first_round(version, err).await)
                    }
                    // The pointer exists and could not be read back.
                    Err(err @ Error::CommitOutcomeUnknown { .. }) => {
                        self.poisoned = true;
                        return Err(err);
                    }
                    Err(cas_err) => {
                        self.resolve_failed_pointer_cas(probe, base_seq, cas_err)
                            .await?
                    }
                };
                Ok((base_seq, new_current))
            }
            Err(Error::Precondition(_)) => {
                // Orphan segment already occupies `base_seq`. Re-pick a seq
                // strictly above every segment now visible (same rule as
                // `open`) and retry ONCE, body-first so the common "base+1
                // already taken" case fails fast as `ManifestCommitCas`
                // without minting a new WAL orphan.
                let _ = body_result;
                crate::cancel::check()?;
                // 3.7: `base_seq` is occupied, so only the segments above it
                // can raise the answer; list from there (a start-after LIST)
                // instead of the whole retained family.
                // `NAMIDB_WAL_TAIL_SEEK=off` lists the family as 3.6 did.
                let listed = if self.wal_store.tail_seek_applies() {
                    self.wal_store.list_segments_after(Some(base_seq)).await?
                } else {
                    self.wal_store.list_segments().await?
                };
                let fresh = listed
                    .last()
                    .map(|r| r.seq.saturating_add(1))
                    .unwrap_or(base_seq.saturating_add(1));
                let next = self.next(fresh);
                match self.commit_body_first(next, fresh).await {
                    Ok(new_current) => Ok((fresh, new_current)),
                    Err(err) => {
                        // Terminal: poison the session so a contract-violating
                        // re-entry mints no new orphan.
                        self.poisoned = true;
                        Err(err)
                    }
                }
            }
            // 3.6 S1: a WAL PUT whose answer was lost next to a body that
            // landed (or whose answer was lost too) may still be adopted by
            // a peer's stall repair: indeterminate.
            Err(Error::ObjectStore(error))
                if crate::manifest::commit_outcome_check_enabled()
                    && matches!(body_result, Ok(_) | Err(Error::ObjectStore(_))) =>
            {
                Err(self.unknown_outcome(
                    next.version,
                    format!(
                        "the WAL segment PUT failed ({error}) after the manifest body was sent"
                    ),
                ))
            }
            Err(other) => Err(other),
        }
    }

    /// The commit's outcome cannot be known from here: poison the session
    /// (the reopen repairs or discards the interrupted commit) and report it
    /// as indeterminate.
    fn unknown_outcome(&mut self, version: u64, detail: String) -> Error {
        self.poisoned = true;
        Error::CommitOutcomeUnknown { version, detail }
    }

    /// A fence or CAS loss of the pointer create after this commit's WAL
    /// segment and manifest body both landed: definitive only when the store
    /// shows another commit owns the version, indeterminate otherwise (3.6
    /// S1). `NAMIDB_COMMIT_OUTCOME_CHECK=0` reports `err` as is (3.6.0).
    async fn lost_after_first_round(&mut self, version: u64, err: Error) -> Error {
        if !crate::manifest::commit_outcome_check_enabled() {
            return err;
        }
        match self
            .manifest_store
            .confirm_commit_lost(self.fence.writer_id, version, &err)
            .await
        {
            Ok(()) => err,
            Err(unknown) => {
                self.poisoned = true;
                unknown
            }
        }
    }

    /// Sequential commit used by the orphan-WAL retry: manifest body FIRST,
    /// then the WAL segment at `seq`, then the pointer CAS.
    async fn commit_body_first(&mut self, next: Manifest, seq: u64) -> Result<LoadedManifest> {
        let version = next.version;
        let pointer = match timed_commit_io(
            CommitIoPart::BodyPut,
            self.manifest_store.put_body(&self.fence, &self.base, &next),
        )
        .await
        {
            Ok(pointer) => pointer,
            // The body may have landed with its answer lost; without a WAL
            // segment no repair can adopt it, so this stays a plain failure.
            Err(error) => return Err(error),
        };
        match timed_commit_io(
            CommitIoPart::WalPut,
            self.wal_store.append_encoded(seq, self.segment.clone()),
        )
        .await
        {
            Ok(_) => {}
            // 3.6 S1: the body landed and the WAL answer was lost: a repair
            // adopts the commit if the segment landed too.
            Err(Error::ObjectStore(error)) if crate::manifest::commit_outcome_check_enabled() => {
                return Err(self.unknown_outcome(
                    version,
                    format!("the manifest body landed but the WAL segment PUT failed ({error})"),
                ))
            }
            Err(error) => return Err(error),
        }
        let probe = PointerCasProbe::for_manifest(&next);
        match timed_commit_io(
            CommitIoPart::PointerCas,
            self.manifest_store
                .cas_pointer(&self.fence, &self.base, next, pointer),
        )
        .await
        {
            Ok(current) => Ok(current),
            Err(err @ (Error::Fenced { .. } | Error::ManifestCommitCas { .. })) => {
                Err(self.lost_after_first_round(version, err).await)
            }
            Err(err @ Error::CommitOutcomeUnknown { .. }) => {
                self.poisoned = true;
                Err(err)
            }
            Err(cas_err) => self.resolve_failed_pointer_cas(probe, seq, cas_err).await,
        }
    }

    /// A pointer-CAS transport failure is INDETERMINATE: the create may have
    /// landed with only the response lost. Resolve before reporting (see
    /// 3.5.5's `WriterSession::resolve_failed_pointer_cas`, moved here
    /// unchanged): adopt the durable state when it is provably this commit's,
    /// neutralize the orphans when it is definitively absent, poison when the
    /// store keeps failing.
    async fn resolve_failed_pointer_cas(
        &mut self,
        probe: PointerCasProbe,
        wal_seq: u64,
        cas_err: Error,
    ) -> Result<LoadedManifest> {
        let reloaded = match self.manifest_store.load_current().await {
            Ok(m) => m,
            Err(read_err) => {
                self.poisoned = true;
                return Err(crate::manifest::commit_outcome_unknown(
                    probe.version,
                    format!(
                        "the manifest pointer CAS failed ({cas_err}) and the pointer could not \
                         be re-read ({read_err}); the session is poisoned and the write MAY \
                         become durable when the interrupted commit is repaired on reopen"
                    ),
                ));
            }
        };
        if reloaded.manifest.epoch > self.fence.epoch {
            self.poisoned = true;
            // 3.6 S1: a claim on top of this commit does not prove it lost:
            // the create may have landed (or a repair published it) first.
            let fenced = Error::Fenced {
                mine: self.fence.epoch.as_u64(),
                current: reloaded.manifest.epoch.as_u64(),
            };
            return Err(self.lost_after_first_round(probe.version, fenced).await);
        }
        let ours = reloaded.manifest.version == probe.version
            && reloaded.manifest.writer_id == self.fence.writer_id
            && probe.wal_xxh3.is_some()
            && reloaded
                .manifest
                .wal_segments
                .iter()
                .any(|segment| segment.seq == wal_seq && segment.xxh3 == probe.wal_xxh3);
        if ours {
            tracing::warn!(
                version = probe.version,
                "pointer CAS response lost but the commit landed; adopting it"
            );
            return Ok(reloaded);
        }
        if reloaded.manifest.version >= probe.version {
            let lost = Error::ManifestCommitCas {
                expected: probe.version.saturating_sub(1),
                found: reloaded.manifest.version,
            };
            // 3.6 S1: only definitive when the store shows another commit
            // owns the version.
            return Err(self.lost_after_first_round(probe.version, lost).await);
        }
        // Definitively absent. Neutralize the orphans (body first: deleting
        // it kills the repair's "body exists, pointer does not" signature
        // immediately; a WAL-only orphan is inert and janitor-swept).
        let body_path = self.manifest_store.paths().manifest_version(probe.version);
        let wal_path = self.wal_store.paths().wal_segment(wal_seq);
        for path in [&body_path, &wal_path] {
            use object_store::ObjectStoreExt as _;
            match self.manifest_store.store().delete(path).await {
                Ok(()) => {}
                Err(object_store::Error::NotFound { .. }) => {}
                Err(delete_err) => {
                    self.poisoned = true;
                    return Err(crate::manifest::commit_outcome_unknown(
                        probe.version,
                        format!(
                            "commit failed ({cas_err}) and orphan cleanup at {path} failed too \
                             ({delete_err}); the session is poisoned and the write MAY become \
                             durable when the interrupted commit is repaired on reopen"
                        ),
                    ));
                }
            }
        }
        Err(cas_err)
    }
}

impl DeltaInputs {
    /// Read the staged rows' previous versions (one batched id lookup over
    /// the committed snapshot, shared by the count and full-text deltas) and
    /// build the deltas. Accelerators only: a failure invalidates them.
    async fn resolve(self) -> (Option<NodeCountChanges>, Option<MemtableClaimantDelta>) {
        let DeltaInputs {
            ids,
            counts,
            text,
            claimant,
            committed,
            label_dict,
        } = self;
        let needs_old = counts.is_some() || text.is_some();
        let old: Result<Vec<Option<NodeView>>> = match (&committed, needs_old) {
            (Some(view), true) if !ids.is_empty() => {
                // Keep immutable SST bytes shared, but deliberately omit both
                // semantic cross-snapshot caches: this read is for the
                // generation ABOUT to commit (see 3.5.5's
                // `pending_node_count_changes`).
                let mut snapshot = Snapshot::new(
                    view.current.clone(),
                    &view.memtable,
                    view.store.clone(),
                    view.paths.clone(),
                );
                if let Some(cache) = &view.sst_cache {
                    snapshot = snapshot.with_cache(cache.clone());
                }
                snapshot.batch_lookup_nodes("", &ids).await
            }
            _ => Ok(vec![None; ids.len()]),
        };
        let old = match old {
            Ok(old) => Some(old),
            Err(error) => {
                tracing::warn!(
                    error = %error,
                    "could not read the previous versions for the commit's cache deltas; \
                     the caches will be invalidated"
                );
                None
            }
        };

        let node_count_changes = match (counts, &old) {
            (Some((tracked, new_states)), Some(old)) => {
                let changes = old
                    .iter()
                    .cloned()
                    .zip(new_states)
                    .map(|(view, new)| {
                        let old = view.map(|view| {
                            let NodeView {
                                labels, properties, ..
                            } = view;
                            NodeCountState::of((*labels).clone(), &tracked, |name| {
                                properties.get(name)
                            })
                        });
                        (old, new)
                    })
                    .collect();
                Some(NodeCountChanges { tracked, changes })
            }
            _ => None,
        };

        let claimant_delta = match claimant {
            None => None,
            Some(Err(error)) => {
                tracing::warn!(
                    error = %error,
                    "could not prepare memtable claimant delta; cache will be invalidated"
                );
                None
            }
            Some(Ok(mut delta)) => match (text, &old) {
                (None, _) => Some(delta),
                (Some(_), None) => None,
                (Some((specs, records)), Some(old)) => {
                    delta.text_changes = text_changes(&specs, &ids, &records, old, &label_dict);
                    Some(delta)
                }
            },
        };
        (node_count_changes, claimant_delta)
    }
}

/// The staged rows whose label membership or indexed text differs from the
/// version before this commit, for every tracked full-text index (3.5.5's
/// `pending_text_changes`, minus its own lookup).
fn text_changes(
    specs: &[crate::property_index::TextChangedSpec],
    ids: &[NodeId],
    records: &[Option<NodeWriteRecord>],
    old: &[Option<NodeView>],
    label_dict: &LabelDictionary,
) -> HashMap<String, (crate::property_index::TextChangedSpec, Vec<NodeId>)> {
    let mut out: HashMap<_, _> = specs
        .iter()
        .map(|spec| (spec.0.clone(), (spec.clone(), Vec::new())))
        .collect();
    for ((id, record), old) in ids.iter().zip(records).zip(old) {
        for ((_, label, properties), changed) in out.values_mut() {
            let new_carries = record
                .as_ref()
                .is_some_and(|record| crate::read::record_carries_label(record, label, label_dict));
            let old_carries = old.as_ref().is_some_and(|view| view.labels.contains(label));
            let differs = new_carries != old_carries
                || (new_carries
                    && properties.iter().any(|property| {
                        record
                            .as_ref()
                            .and_then(|record| record.properties.get(property))
                            != old.as_ref().and_then(|view| view.properties.get(property))
                    }));
            if differs {
                changed.push(*id);
            }
        }
    }
    out
}

impl CommitPlan {
    /// The durable I/O and the cache-delta lookup, concurrently.
    pub(super) async fn run(self) -> DurableCommit {
        let started = std::time::Instant::now();
        let CommitPlan {
            mut io,
            deltas,
            records,
            payloads,
            last_lsn,
            committed_node_mutations,
        } = self;
        let (outcome, (node_count_changes, claimant_delta)) = tokio::join!(
            Box::pin(crate::store_limit::commit_zone(io.run())),
            Box::pin(deltas.resolve())
        );
        DurableCommit {
            outcome,
            poisoned: io.poisoned,
            records,
            payloads,
            last_lsn,
            committed_node_mutations,
            node_count_changes,
            claimant_delta,
            started,
        }
    }
}

impl WriterSession {
    /// Phase 1 of a commit: capture everything the durable I/O and the cache
    /// deltas need, for the WHOLE staged batch. CPU only; changes nothing.
    /// The caller guarantees no batch is in flight.
    pub(super) fn prepare_commit(&self) -> Result<CommitPlan> {
        debug_assert!(self.fw1.in_flight.is_none());
        let seq = self.pending.seq;
        let last_lsn = self.pending.last_lsn();
        let records = self.pending.records.len();
        let payloads = self.pending_payloads.len();
        let committed_node_mutations = self.pending_has_node_mutations();
        let segment = self.pending.encode();
        let xxh3 = xxhash_rust::xxh3::xxh3_64(&segment);

        let mut deltas = DeltaInputs {
            ids: Vec::new(),
            counts: None,
            text: None,
            claimant: None,
            committed: None,
            label_dict: self.label_dict.clone(),
        };
        if committed_node_mutations {
            let generation = self.property_index_cache.generation();
            let tracked = self.property_index_cache.count_tracking_at(generation);
            let memtable_claimant_pairs = self.property_index_cache.memtable_claimant_pairs();
            let memtable_tail_specs = self.property_index_cache.memtable_vector_tail_specs();
            let memtable_text_specs = self.property_index_cache.memtable_text_changed_specs();

            let mut new_states = Vec::new();
            let mut text_records = Vec::new();
            let mut decode_failed = None;
            for (key, entry) in self.staged_memtable.iter_nodes() {
                let MemKey::Node { id } = key else {
                    continue;
                };
                deltas.ids.push(*id);
                let record = match &entry.op {
                    MemOp::Tombstone => None,
                    MemOp::Upsert(payload) => match NodeWriteRecord::decode(payload) {
                        Ok(record) => Some(record),
                        Err(error) => {
                            decode_failed = Some(error);
                            break;
                        }
                    },
                };
                if let Some(tracked) = &tracked {
                    let state = match &record {
                        None => None,
                        Some(record) => {
                            let mut resolved = BTreeSet::new();
                            for &raw in &record.labels {
                                match self.label_dict.name(namidb_core::LabelId::new(raw)) {
                                    Some(name) => {
                                        resolved.insert(name.to_string());
                                    }
                                    None => {
                                        decode_failed = Some(Error::invariant(format!(
                                            "staged node {id} references unknown label id {raw}"
                                        )));
                                        break;
                                    }
                                }
                            }
                            Some(NodeCountState::of(resolved, tracked, |name| {
                                record.properties.get(name)
                            }))
                        }
                    };
                    new_states.push(state);
                }
                if !memtable_text_specs.is_empty() {
                    text_records.push(record);
                }
                if decode_failed.is_some() {
                    break;
                }
            }
            if let Some(error) = decode_failed {
                // Cardinality caching is an optimisation: invalidate and
                // lazily reconcile instead of failing a valid durable write.
                tracing::warn!(
                    error = %error,
                    "could not prepare node-count delta; cache will be invalidated"
                );
                deltas.ids.clear();
            } else {
                deltas.counts = tracked.map(|tracked| (tracked, new_states));
                if !memtable_text_specs.is_empty() {
                    deltas.text = Some((memtable_text_specs.clone(), text_records));
                }
            }
            if !memtable_claimant_pairs.is_empty()
                || !memtable_tail_specs.is_empty()
                || !memtable_text_specs.is_empty()
            {
                deltas.claimant = Some(
                    self.pending_memtable_claimant_changes(&memtable_claimant_pairs)
                        .and_then(|mut delta| {
                            delta.tail_changes =
                                self.pending_vector_tail_changes(&memtable_tail_specs)?;
                            Ok(delta)
                        })
                        .and_then(|delta| {
                            if memtable_text_specs.is_empty() || deltas.text.is_some() {
                                Ok(delta)
                            } else {
                                // The staged text records could not be decoded.
                                Err(Error::invariant("staged text records unavailable"))
                            }
                        }),
                );
            }
            deltas.committed = Some(CommittedView {
                current: self.current.clone(),
                memtable: Arc::clone(&self.published_memtable),
                store: self.manifest_store.store().clone(),
                paths: self.manifest_store.paths().clone(),
                sst_cache: self.sst_cache.clone(),
            });
        }

        Ok(CommitPlan {
            io: DurableIo {
                manifest_store: self.manifest_store.clone(),
                wal_store: self.wal_store.clone(),
                fence: self.fence,
                base: self.current.clone(),
                label_dict: self.label_dict.clone(),
                // 3.6 cf-edges (PE-1/PE-6): the types whose final staged row
                // is parallel (flagged in the manifest already or not).
                parallel_types: self.commit_parallel_types(),
                seq,
                last_lsn,
                segment,
                xxh3,
                poisoned: false,
            },
            deltas,
            records,
            payloads,
            last_lsn,
            committed_node_mutations,
        })
    }

    /// Phase 3 of a commit: install a durable outcome. On success the
    /// committed prefix leaves the staged batch for the memtable and the rows
    /// staged after it (pipelined group commit only) stay pending.
    pub(super) async fn finish_commit(
        &mut self,
        durable: DurableCommit,
        on_failure: OnFailure,
    ) -> Result<CommitOutcome> {
        if durable.poisoned {
            self.poisoned = true;
        }
        let (committed_seq, new_current) = match durable.outcome {
            Ok(committed) => committed,
            Err(error) => {
                if on_failure == OnFailure::DropAll {
                    PIPELINE_FAILURES.fetch_add(1, Ordering::Relaxed);
                    let failure = drop_keeps_commit_error()
                        .then(|| Arc::new(CommitFailure::of(durable.last_lsn, &error)));
                    self.drop_all_staged(failure);
                }
                return Err(error);
            }
        };
        let last_lsn = durable.last_lsn;
        let records = durable.records;

        // Honest attribution for the next field report: a durability tail
        // that ran long (store throttling, retries, a stalled disk).
        let commit_elapsed = durable.started.elapsed();
        if commit_elapsed >= std::time::Duration::from_secs(10) {
            tracing::warn!(
                commit_ms = commit_elapsed.as_millis() as u64,
                seq = committed_seq,
                "write durability tail was slow (object-store latency or retries)"
            );
        }

        // Durability achieved. Drain the committed prefix into the memtable
        // in LSN order (staging appends in insertion order).
        let drained: Vec<_> = self.pending_payloads.drain(..durable.payloads).collect();
        for (key, lsn, op) in drained {
            self.memtable.apply(key, lsn, op);
        }
        self.pending.records.drain(..records);
        self.pending.seq = committed_seq.saturating_add(1);
        if self.pending_payloads.is_empty() {
            self.staged_memtable = Memtable::new();
            self.pending_node_mutations = false;
        } else {
            // Rows staged while the batch was in flight stay staged: the RYOW
            // overlay is a pure fold over the remaining payloads.
            let mut rebuilt = Memtable::new();
            let mut node_mutations = false;
            for (key, lsn, op) in &self.pending_payloads {
                node_mutations |= matches!(key, MemKey::Node { .. });
                rebuilt.apply(key.clone(), *lsn, op.clone());
            }
            self.staged_memtable = rebuilt;
            self.pending_node_mutations = node_mutations;
        }
        self.durable_lsn = self.durable_lsn.max(last_lsn);
        self.install_current(new_current);
        self.next_wal_seq = committed_seq.saturating_add(1);
        // 3.6 fedge: the committed manifest now flags the batch's parallel
        // edge types; rows staged after a seal keep theirs pending until
        // their own commit. 3.6 cf-edges (PE-1): even when the manifest
        // already flags the type, so that commit advances its `last_seq`.
        self.retype_after_commit();
        if self.pending_payloads.is_empty() {
            self.reset_request_parallel_bytes();
        }
        // 3.6 review: only the rows staged after the seal still count
        // against the batch's parallel-row byte cap.
        self.recount_parallel_staging(false);
        // A node commit makes every cached value→NodeId map stale. Clear it
        // before publishing the new memtable so no fresh reader can pair new
        // node state with an old negative-answer cache.
        if durable.committed_node_mutations {
            self.property_index_cache.advance_with_node_changes(
                durable.node_count_changes.as_ref(),
                durable.claimant_delta.as_ref(),
            );
        }
        // Publish the new memtable snapshot (RFC-021).
        self.refresh_published();
        if durable.committed_node_mutations {
            if let Some((labels, pairs)) = self.property_index_cache.take_count_seed_request() {
                if !crate::read::spawn_count_seed(
                    self.owned_snapshot(),
                    labels.clone(),
                    pairs.clone(),
                ) && self.property_index_cache.count_seed_running()
                    && crate::read::count_seed_rerequest_enabled()
                {
                    crate::read::note_count_seed_rerequest();
                    self.property_index_cache.request_count_seed(labels, pairs);
                }
            }
        }
        // The unique maps already describe the staged state; forget only the
        // committed rows' rollback journal.
        if self.pending.records.is_empty() {
            self.unique_index.commit_staged();
            self.fw1.point_seeds.store(0, Ordering::Relaxed);
        } else {
            self.unique_index.commit_sealed();
        }
        self.pending_types.commit_prefix(records);
        self.node_keys.commit_prefix(records);

        // Auto-snapshot tick. Best effort: a snapshot is a cache.
        self.commits_since_snapshot = self.commits_since_snapshot.saturating_add(1);
        if self.auto_snapshot_every > 0 && self.commits_since_snapshot >= self.auto_snapshot_every {
            match self.write_memtable_snapshot_inner().await {
                Ok(()) => {
                    self.commits_since_snapshot = 0;
                }
                Err(err) => {
                    tracing::warn!(
                        error = %err,
                        "memtable snapshot write failed; continuing without it"
                    );
                }
            }
        }

        debug!(
            wal_seq = committed_seq,
            last_lsn,
            manifest_version = self.current.manifest.version,
            "commit_batch sealed"
        );
        Ok(CommitOutcome::Committed {
            wal_seq: committed_seq,
            last_lsn,
            records,
            manifest_version: self.current.manifest.version,
        })
    }

    /// Drop every staged row (the in-flight prefix included) after a failed
    /// in-flight commit.
    fn drop_all_staged(&mut self, failure: Option<Arc<CommitFailure>>) {
        self.abandon_edge_rows();
        self.fw1.in_flight = None;
        self.fw1.reset_staged_behind();
        self.fw1.point_seeds.store(0, Ordering::Relaxed);
        if !self.pending.records.is_empty() || !self.pending_payloads.is_empty() {
            self.note_drop_with(self.durable_lsn, failure);
        }
        self.pending.records.clear();
        self.pending_payloads.clear();
        self.staged_memtable = Memtable::new();
        self.pending_node_mutations = false;
        self.pending_parallel_types.clear();
        self.pending_parallel_bytes = 0;
        self.reset_request_parallel_bytes();
        self.unique_index.rollback_all();
        self.pending_types.rollback_to(0);
        self.node_keys.rollback_to(0);
    }

    /// Start making the whole staged batch durable WITHOUT holding the
    /// session: prepare under `&mut self`, spawn the durable I/O, return.
    /// `Ok(None)` when nothing is staged. A batch already in flight is
    /// settled first. The session stays usable: later stagings become the
    /// next batch; every manifest-mutating method settles the in-flight
    /// batch before it runs.
    ///
    /// The caller must eventually take the session again and call
    /// [`Self::settle_in_flight`] (after [`CommitWait::io_done`], or at any
    /// time: it waits for the I/O itself).
    pub async fn seal_commit(&mut self) -> Result<Option<CommitWait>> {
        self.settle_in_flight().await?;
        if self.poisoned {
            return Err(Error::precondition(
                "writer session poisoned by a prior terminal commit failure; drop and reopen",
            ));
        }
        // 3.6 c-edges: rows a write-operator scope still holds are part of
        // the batch (c-int2: all of them, or the batch is dropped).
        self.settle_edge_rows_or_drop_batch()?;
        if self.pending.is_empty() {
            return Ok(None);
        }
        let plan = self.prepare_commit()?;
        let records = plan.records;
        let payloads = plan.payloads;
        let last_lsn = plan.last_lsn;
        self.unique_index.seal_staged();
        let (done_tx, done_rx) = tokio::sync::watch::channel(false);
        let handle = tokio::spawn(async move {
            let durable = plan.run().await;
            let _ = done_tx.send(true);
            durable
        });
        PIPELINED_COMMITS.fetch_add(1, Ordering::Relaxed);
        self.fw1.reset_staged_behind();
        // 3.6 cf-writes: a request never straddles a seal; a scope still
        // open here was abandoned and must not exempt later staging.
        self.fw1.request_base = None;
        self.fw1.in_flight = Some(InFlight {
            records,
            payloads,
            last_lsn,
            node_mutations: self.pending_node_mutations,
            handle,
        });
        Ok(Some(CommitWait {
            done: done_rx,
            last_lsn,
        }))
    }

    /// Install the in-flight batch's outcome, waiting for its I/O if needed.
    /// `Ok(None)` when nothing is in flight. On failure every staged row is
    /// dropped (shared fate) and the error returned; the caller recovers a
    /// fenced/poisoned session as after any commit error. Cancel-safe: if
    /// dropped while waiting, the batch stays in flight.
    pub async fn settle_in_flight(&mut self) -> Result<Option<CommitOutcome>> {
        let Some(in_flight) = self.fw1.in_flight.as_mut() else {
            return Ok(None);
        };
        let joined = (&mut in_flight.handle).await;
        let in_flight = self
            .fw1
            .in_flight
            .take()
            .expect("in-flight batch present while settling");
        // 3.6 c-write (CP-6): what was staged behind it is no longer behind
        // a commit in flight.
        self.fw1.reset_staged_behind();
        let durable = match joined {
            Ok(durable) => durable,
            Err(join_error) => DurableCommit {
                // The I/O task died (panic): whether the pointer CAS landed
                // is unknown. Poison so the host reopens, which repairs or
                // discards the interrupted commit by crash semantics.
                outcome: Err(crate::manifest::commit_outcome_unknown(
                    self.current.manifest.version.saturating_add(1),
                    format!(
                        "the commit task failed ({join_error}); the session is poisoned and \
                         the write MAY become durable when the interrupted commit is repaired \
                         on reopen"
                    ),
                )),
                poisoned: true,
                records: in_flight.records,
                payloads: in_flight.payloads,
                last_lsn: in_flight.last_lsn,
                committed_node_mutations: false,
                node_count_changes: None,
                claimant_delta: None,
                started: std::time::Instant::now(),
            },
        };
        let staged_after = self.pending.records.len().saturating_sub(in_flight.records);
        let outcome = self.finish_commit(durable, OnFailure::DropAll).await?;
        RECORDS_STAGED_DURING_IO.fetch_add(staged_after as u64, Ordering::Relaxed);
        Ok(Some(outcome))
    }

    /// Highest LSN of the batch whose durable commit is in flight, if any.
    pub fn in_flight_last_lsn(&self) -> Option<u64> {
        self.fw1
            .in_flight
            .as_ref()
            .map(|in_flight| in_flight.last_lsn)
    }

    /// [`Self::discard_batch`] while a batch is in flight: drop only the rows
    /// staged after the seal. Returns how many records were dropped.
    pub(super) fn discard_after_seal(&mut self) -> Option<usize> {
        self.fw1.in_flight.as_ref()?;
        self.abandon_edge_rows();
        let in_flight = self.fw1.in_flight.as_ref()?;
        let (records, payloads, node_mutations, floor) = (
            in_flight.records,
            in_flight.payloads,
            in_flight.node_mutations,
            in_flight.last_lsn,
        );
        let discarded = self.pending.records.len().saturating_sub(records);
        self.fw1.reset_staged_behind();
        if discarded > 0 {
            self.note_drop(floor);
        }
        self.pending.records.truncate(records);
        self.pending_payloads.truncate(payloads);
        let mut rebuilt = Memtable::new();
        for (key, lsn, op) in &self.pending_payloads {
            rebuilt.apply(key.clone(), *lsn, op.clone());
        }
        self.staged_memtable = rebuilt;
        self.pending_node_mutations = node_mutations;
        // Restores the layer staged after the seal; the sealed layer stays.
        self.unique_index.rollback_staged();
        self.pending_types.rollback_to(records);
        self.node_keys.rollback_to(records);
        // 3.6 review: types only the dropped rows wrote parallel rows for
        // must not reach the next commit (the sealed prefix keeps its own).
        self.recount_parallel_staging(true);
        self.reset_request_parallel_bytes();
        Some(discarded)
    }

    /// A unique check found no answer for a single String key in the
    /// writer's unique index. Seed that key from the committed sidecars
    /// (one probe pass) instead of the caller's label scan, when allowed.
    /// Returns `true` when the key was seeded.
    pub(super) async fn try_point_seed_unique(
        &self,
        label: &str,
        property: &str,
        value: &str,
    ) -> Result<bool> {
        if !unique_point_seed_enabled() || label.is_empty() {
            return Ok(false);
        }
        if self.pending_has_node_mutations()
            && self.staged_memtable.len() > MAX_STAGED_KEYS_FOR_POINT_SEED
        {
            return Ok(false);
        }
        // Without a String sidecar on every relevant SST the batched lookup
        // would itself scan the label; let the caller's scan populate the
        // complete map once instead.
        if !self.snapshot().has_string_sidecar_coverage(label, property) {
            return Ok(false);
        }
        let seeds = self.point_seeds_taken();
        if seeds >= MAX_POINT_SEEDS_PER_BATCH {
            return Ok(false);
        }
        self.note_point_seed();
        crate::deferred_counters::add(&UNIQUE_POINT_SEEDS, 1); // 3.6 c-write: FMW-7
                                                               // Boxed: keeps the layout of every caller's future (each unique check
                                                               // of a write plan) shallow.
        let single = [value.to_string()];
        Ok(
            Box::pin(self.seed_unique_string_candidates(label, property, &single))
                .await?
                .is_some(),
        )
    }

    /// Seed a batch of single-String unique keys before a statement checks
    /// them one row at a time (3.6 fw1: `UNWIND ... CREATE` with a unique
    /// key). Only keys the writer's unique index cannot answer yet are
    /// probed, in one pass over the SSTs; the per-row checks then answer
    /// from the index. Returns how many keys were seeded. A no-op when the
    /// knob is off or the label lacks sidecar coverage (the first per-row
    /// check then populates the complete map with one label scan, as before).
    pub async fn prime_unique_string_keys(
        &self,
        label: &str,
        property: &str,
        values: &[String],
    ) -> Result<usize> {
        if !unique_point_seed_enabled() || label.is_empty() || values.is_empty() {
            return Ok(0);
        }
        let names = vec![property.to_string()];
        let unknown: Vec<String> = values
            .iter()
            .filter(|value| {
                crate::unique_index::encode_probe_key(&[&Value::Str((*value).clone())])
                    .is_some_and(|key| self.unique_index.probe(label, &names, &key, None).is_none())
            })
            .cloned()
            .collect();
        if unknown.is_empty() || !self.snapshot().has_string_sidecar_coverage(label, property) {
            return Ok(0);
        }
        crate::deferred_counters::add(&UNIQUE_POINT_SEEDS, 1); // 3.6 c-write: FMW-7
        Box::pin(self.seed_unique_string_candidates(label, property, &unknown)).await?;
        Ok(unknown.len())
    }

    /// 3.6 c-write (CP-6): admit `bytes` more staging. Unbounded when no
    /// batch is in flight (the commit then holds the writer, as before);
    /// behind an in-flight batch, bounded by
    /// [`staging_during_commit_cap_bytes`].
    pub(super) fn admit_staging_during_commit(&mut self, bytes: usize) -> Result<()> {
        if self.fw1.in_flight.is_none() {
            return Ok(());
        }
        let staged = self.fw1.staged_since_seal.0;
        // 3.6 cf-writes (WP-1): a request is checked once, at its first row
        // behind the seal; nothing ahead of it means nothing to wait for.
        if let Some(base) = self.fw1.request_base.filter(|_| request_exempt()) {
            if staged > base || base == 0 {
                let cap = staging_during_commit_cap_bytes();
                if cap > 0 && staged <= cap && staged.saturating_add(bytes) > cap {
                    // This request is the one that takes the batch past it.
                    crate::deferred_counters::add(&STAGING_REQUEST_EXEMPTIONS, 1);
                }
                self.fw1.staged_since_seal.add(bytes);
                return Ok(());
            }
        }
        let cap = staging_during_commit_cap_bytes();
        let over_session = cap > 0 && staged.saturating_add(bytes) > cap;
        let total_cap = staging_during_commit_total_cap_bytes();
        let over_process = total_cap > 0
            && staged_during_commit_bytes().saturating_add(bytes) > total_cap
            && (!process_fair_share() || {
                // 3.6 cf-writes (WP-2): only a writer over its fair share.
                let stagers = STAGERS_BEHIND
                    .load(Ordering::Relaxed)
                    .saturating_add(usize::from(staged == 0))
                    .max(1);
                staged.saturating_add(bytes) > total_cap / stagers
            });
        if over_session || over_process {
            STAGING_BACKLOG_REFUSALS.fetch_add(1, Ordering::Relaxed);
            return Err(Error::StagingBacklog {
                staged_bytes: if over_session {
                    staged
                } else {
                    staged_during_commit_bytes()
                },
                cap_bytes: if over_session { cap } else { total_cap },
            });
        }
        self.fw1.staged_since_seal.add(bytes);
        Ok(())
    }

    /// 3.6 cf-writes: a staged request begins (see
    /// [`Self::admit_staging_during_commit`]).
    pub(super) fn note_staged_request_begin(&mut self) {
        self.fw1.request_base = Some(self.fw1.staged_since_seal.0);
    }

    /// 3.6 cf-writes: the staged request ended; `rolled_back` releases the
    /// bytes it staged behind the in-flight commit (WP-2).
    pub(super) fn note_staged_request_end(&mut self, rolled_back: bool) {
        if let Some(base) = self.fw1.request_base.take() {
            if rolled_back && rollback_releases() {
                self.fw1.staged_since_seal.release_to(base);
            }
        }
    }

    /// The sealed prefix `(records, payloads)` while a batch is in flight.
    pub(super) fn sealed_prefix(&self) -> Option<(usize, usize)> {
        self.fw1
            .in_flight
            .as_ref()
            .map(|in_flight| (in_flight.records, in_flight.payloads))
    }

    pub(super) fn reset_point_seeds(&self) {
        self.fw1.point_seeds.store(0, Ordering::Relaxed);
    }

    /// Count one drop of the staged rows with an LSN above `floor`.
    pub(super) fn note_drop(&mut self, floor: u64) {
        self.note_drop_with(floor, None);
    }

    fn note_drop_with(&mut self, floor: u64, failure: Option<Arc<CommitFailure>>) {
        // 3.6 fmw: staged rows a concurrent-write fork may have read are gone.
        self.concurrent_log.bump_epoch();
        self.dropped_batches = self.dropped_batches.saturating_add(1);
        let drops = &mut self.fw1.drop_floors;
        if drops.len() == DROP_FLOORS_KEPT {
            drops.pop_front();
        }
        drops.push_back(DropRecord {
            count: self.dropped_batches,
            floor,
            failure,
        });
    }

    /// Carry the drop history across a reopen (which replaces the session).
    pub(super) fn take_drop_floors(&mut self) -> std::collections::VecDeque<DropRecord> {
        std::mem::take(&mut self.fw1.drop_floors)
    }

    pub(super) fn restore_drop_floors(&mut self, drops: std::collections::VecDeque<DropRecord>) {
        self.fw1.drop_floors = drops;
    }

    /// The error of the failed in-flight commit that dropped the record
    /// staged at `lsn` (registered while [`Self::dropped_batches`] was
    /// `registered`), when it was part of that commit. Whoever installed
    /// the failure (the committer, a DDL, a maintenance install or a
    /// reopen), the record's group waiter must get this error rather than
    /// "rolled back": the outcome may be unknown and the rows may already
    /// be durable. `None` when the record was not dropped, or was dropped
    /// by a discard or by a failed commit it did not belong to.
    pub fn dropped_by_failed_commit(&self, registered: u64, lsn: u64) -> Option<Error> {
        if registered == self.dropped_batches {
            return None;
        }
        self.fw1
            .drop_floors
            .iter()
            .filter(|drop| drop.count > registered && lsn > drop.floor)
            .find_map(|drop| {
                drop.failure
                    .as_ref()
                    .filter(|failure| lsn <= failure.sealed_last_lsn)
                    .map(|failure| failure.error())
            })
    }

    /// Was the record staged at `lsn`, while [`Self::dropped_batches`] was
    /// `registered`, dropped since? `false` means it is either durable
    /// (`lsn <= durable_lsn`) or still staged. Exact for the last
    /// `DROP_FLOORS_KEPT` drops, conservative (`true`) beyond.
    pub fn rows_dropped_since(&self, registered: u64, lsn: u64) -> bool {
        if registered == self.dropped_batches {
            return false;
        }
        let drops = &self.fw1.drop_floors;
        match drops.front() {
            Some(oldest) if oldest.count <= registered.saturating_add(1) => drops
                .iter()
                .any(|drop| drop.count > registered && lsn > drop.floor),
            _ => true,
        }
    }

    pub(super) fn point_seeds_taken(&self) -> u32 {
        self.fw1.point_seeds.load(Ordering::Relaxed)
    }

    pub(super) fn note_point_seed(&self) {
        self.fw1.point_seeds.fetch_add(1, Ordering::Relaxed);
    }
}
