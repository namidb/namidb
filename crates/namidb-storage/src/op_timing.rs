//! 3.8 W1: where the time of a write, a commit, an object-store request, a
//! compaction bucket and a full-text search goes.
//!
//! Before 3.8 these splits were inferred from cycle counts (a commit was
//! "about 68 ms", a statement's execution share was the remainder). This
//! module measures them:
//!
//! * [`LatencyHistogram`]: a lock-free latency histogram, rendered in the
//!   Prometheus text format by the server. The process-wide ones live here
//!   ([`commit_io`], [`store_request`], [`write_phase`],
//!   [`compaction_bucket`], [`search_build_start_delay`]).
//! * [`StatementTrace`]: what one statement spent per write phase and how
//!   many full-text posting rounds it made. The server registers one per
//!   statement under the statement's cancel flag ([`register_statement`]);
//!   code anywhere below finds it through the cancel flag in scope (which
//!   every statement scope already carries across threads), so no new task
//!   local has to be propagated. Without a registered statement every
//!   record call is a task-local miss.
//! * Equality-confirmation counters ([`equality_confirmations`]): how many
//!   index candidates a labelled equality lookup had to read back, and why
//!   the ones it did not keep were dropped (another label, or another
//!   value).
//! * [`SearchStage`]: a `namidb::search_timing` debug event per full-text
//!   query stage, with its wall time and the object-store reads made while
//!   it ran (process-wide deltas: exact on an idle engine, a bound under
//!   concurrency).

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

/// Upper bounds (seconds) of every histogram here: a sub-millisecond local
/// request through the multi-minute tail of a stalled store.
pub const LATENCY_BOUNDS_S: [f64; 17] = [
    0.0005, 0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0,
    60.0, 120.0,
];

const SLOTS: usize = LATENCY_BOUNDS_S.len() + 1;

/// A latency histogram: per-bucket counts (made cumulative when rendered),
/// the sum and the count. One observation is three relaxed atomic adds.
#[derive(Debug)]
pub struct LatencyHistogram {
    counts: [AtomicU64; SLOTS],
    sum_nanos: AtomicU64,
    count: AtomicU64,
}

impl Default for LatencyHistogram {
    fn default() -> Self {
        Self::new()
    }
}

impl LatencyHistogram {
    pub const fn new() -> Self {
        Self {
            counts: [const { AtomicU64::new(0) }; SLOTS],
            sum_nanos: AtomicU64::new(0),
            count: AtomicU64::new(0),
        }
    }

    pub fn observe(&self, elapsed: Duration) {
        let secs = elapsed.as_secs_f64();
        let slot = LATENCY_BOUNDS_S
            .iter()
            .position(|&bound| secs <= bound)
            .unwrap_or(LATENCY_BOUNDS_S.len());
        self.counts[slot].fetch_add(1, Ordering::Relaxed);
        self.sum_nanos.fetch_add(
            u64::try_from(elapsed.as_nanos()).unwrap_or(u64::MAX),
            Ordering::Relaxed,
        );
        self.count.fetch_add(1, Ordering::Relaxed);
    }

    /// Observations so far.
    pub fn count(&self) -> u64 {
        self.count.load(Ordering::Relaxed)
    }

    /// Sum of the observations.
    pub fn sum(&self) -> Duration {
        Duration::from_nanos(self.sum_nanos.load(Ordering::Relaxed))
    }

    /// Render the `_bucket`/`_sum`/`_count` lines for one label set
    /// (`labels` without braces). Anchored on one read of the count, so a
    /// racing observation can never make a bucket exceed `+Inf == _count`.
    pub fn render_into(&self, out: &mut String, name: &str, labels: &str) {
        use std::fmt::Write as _;
        let total = self.count.load(Ordering::Relaxed);
        let mut cumulative = 0u64;
        for (slot, bound) in LATENCY_BOUNDS_S.iter().enumerate() {
            cumulative += self.counts[slot].load(Ordering::Relaxed);
            let _ = writeln!(
                out,
                "{name}_bucket{{{labels},le=\"{bound:?}\"}} {}",
                cumulative.min(total)
            );
        }
        let _ = writeln!(out, "{name}_bucket{{{labels},le=\"+Inf\"}} {total}");
        let _ = writeln!(
            out,
            "{name}_sum{{{labels}}} {}",
            self.sum_nanos.load(Ordering::Relaxed) as f64 / 1e9
        );
        let _ = writeln!(out, "{name}_count{{{labels}}} {total}");
    }
}

// ─── Commit I/O ──────────────────────────────────────────────────────────

/// One request of a commit's durable round trips.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CommitIoPart {
    /// The WAL segment PUT (create-only).
    WalPut = 0,
    /// The manifest body PUT (create-only), in parallel with the WAL PUT.
    BodyPut = 1,
    /// The pointer CAS (plus an owed advisory, sent alongside), after both.
    PointerCas = 2,
}

impl CommitIoPart {
    pub const ALL: [Self; 3] = [Self::WalPut, Self::BodyPut, Self::PointerCas];

    pub fn as_str(self) -> &'static str {
        match self {
            Self::WalPut => "wal_put",
            Self::BodyPut => "body_put",
            Self::PointerCas => "pointer_cas",
        }
    }
}

static COMMIT_IO: [LatencyHistogram; 3] = [const { LatencyHistogram::new() }; 3];

/// The histogram of `part` (`namidb_commit_io_seconds`).
pub fn commit_io(part: CommitIoPart) -> &'static LatencyHistogram {
    &COMMIT_IO[part as usize]
}

/// Await `fut` and record its wall time as `part` of a commit.
pub async fn timed_commit_io<F: std::future::Future>(part: CommitIoPart, fut: F) -> F::Output {
    let started = Instant::now();
    let output = fut.await;
    commit_io(part).observe(started.elapsed());
    output
}

// ─── Object-store requests ───────────────────────────────────────────────

/// Size class of an object-store request, for
/// `namidb_store_request_seconds{class,size}`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RequestSize {
    /// At most 64 KiB (pages, blocks, small manifests, WAL segments).
    Small = 0,
    /// At most 1 MiB.
    Medium = 1,
    /// More than 1 MiB.
    Large = 2,
    /// Not known when the request is sent: a whole-object GET, a HEAD, a
    /// copy, a delete.
    Unsized = 3,
}

impl RequestSize {
    pub const ALL: [Self; 4] = [Self::Small, Self::Medium, Self::Large, Self::Unsized];

    pub fn of(bytes: u64) -> Self {
        if bytes <= 64 * 1024 {
            Self::Small
        } else if bytes <= 1024 * 1024 {
            Self::Medium
        } else {
            Self::Large
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Small => "small",
            Self::Medium => "medium",
            Self::Large => "large",
            Self::Unsized => "unsized",
        }
    }
}

/// `[read, write][size]`.
static STORE_REQUEST: [[LatencyHistogram; 4]; 2] =
    [const { [const { LatencyHistogram::new() }; 4] }; 2];

/// The histogram of remote object-store requests of `class` (`0` read,
/// `1` write, as [`crate::store_limit::StoreClass`]) and `size`.
pub fn store_request(read: bool, size: RequestSize) -> &'static LatencyHistogram {
    &STORE_REQUEST[usize::from(!read)][size as usize]
}

/// Reads observed by [`store_request`] so far, and their bytes when the
/// size was known (for [`SearchStage`] deltas).
static STORE_READS: AtomicU64 = AtomicU64::new(0);
static STORE_READ_BYTES: AtomicU64 = AtomicU64::new(0);

/// Count one remote read of `bytes` (0 when unknown) as it starts.
pub(crate) fn note_store_read(bytes: u64) {
    STORE_READS.fetch_add(1, Ordering::Relaxed);
    STORE_READ_BYTES.fetch_add(bytes, Ordering::Relaxed);
}

/// Remote reads started so far and their known bytes.
pub fn store_reads() -> (u64, u64) {
    (
        STORE_READS.load(Ordering::Relaxed),
        STORE_READ_BYTES.load(Ordering::Relaxed),
    )
}

/// Times one request; records it when dropped (for a GET, once its body was
/// read or dropped: that is how long the request kept its connection).
#[derive(Debug)]
pub(crate) struct RequestTimer {
    histogram: &'static LatencyHistogram,
    started: Instant,
}

impl RequestTimer {
    pub(crate) fn start(read: bool, size: RequestSize) -> Self {
        Self {
            histogram: store_request(read, size),
            started: Instant::now(),
        }
    }
}

impl Drop for RequestTimer {
    fn drop(&mut self) {
        self.histogram.observe(self.started.elapsed());
    }
}

// ─── Write phases ────────────────────────────────────────────────────────

/// Protocol label of the write-phase histograms.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TraceProtocol {
    Http = 0,
    Bolt = 1,
}

impl TraceProtocol {
    pub const ALL: [Self; 2] = [Self::Http, Self::Bolt];

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Http => "http",
            Self::Bolt => "bolt",
        }
    }
}

/// Where a write statement's time goes. The phases are measured where they
/// run, so they are not all disjoint: `resolve` is part of `execute` or
/// `stage` (whichever ran the plan).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WritePhase {
    /// Key and endpoint resolution: the batched index lookups a write's
    /// MATCH / MERGE makes before it stages anything.
    Resolve = 0,
    /// The plan run on a fork of the writer, without holding it (an
    /// optimistic statement; summed over its retries).
    Execute = 1,
    /// Holding the writer: re-validating a fork's write set and staging it.
    ForkApply = 2,
    /// Holding the writer: running the plan on the writer itself and staging
    /// its rows (a statement that did not run on a fork, or whose fork
    /// conflicted late). Excludes the commit.
    Stage = 3,
    /// Waiting for durability: the group's commit acknowledgement, or the
    /// statement's own commit when group commit is off.
    CommitWait = 4,
}

impl WritePhase {
    pub const ALL: [Self; 5] = [
        Self::Resolve,
        Self::Execute,
        Self::ForkApply,
        Self::Stage,
        Self::CommitWait,
    ];

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Resolve => "resolve",
            Self::Execute => "execute",
            Self::ForkApply => "fork_apply",
            Self::Stage => "stage",
            Self::CommitWait => "commit_wait",
        }
    }
}

/// `[protocol][phase]`.
static WRITE_PHASE: [[LatencyHistogram; 5]; 2] =
    [const { [const { LatencyHistogram::new() }; 5] }; 2];

/// The histogram of `phase` for `protocol` (`namidb_write_phase_seconds`).
pub fn write_phase(protocol: TraceProtocol, phase: WritePhase) -> &'static LatencyHistogram {
    &WRITE_PHASE[protocol as usize][phase as usize]
}

/// What one statement spent per write phase, and its full-text rounds.
#[derive(Debug, Default)]
pub struct StatementTrace {
    phase_nanos: [AtomicU64; 5],
    /// Bit `phase` set once the phase was recorded at least once.
    phases_seen: AtomicU64,
    search_rounds: AtomicU64,
    /// 3.8 W6: why the statement's deadline passed, when it passed while the
    /// statement waited rather than worked (first note wins).
    stop: OnceLock<StopNote>,
}

/// 3.8 W6: what a statement was waiting for when its deadline passed. The
/// server turns a timeout with one of these into a retryable refusal
/// (`overloaded` or `warming`) instead of the 504 of a statement that ran
/// out of time doing its own work.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StopNote {
    pub kind: StopKind,
    /// The queue or shared build waited on (`"search_workspace"`,
    /// `"count_seed"`).
    pub what: &'static str,
    /// How long the statement had waited there.
    pub waited: Duration,
}

/// See [`StopNote`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StopKind {
    /// The deadline passed in a queue for a shared resource that other
    /// statements held (the search workspace).
    QueueDeadline,
    /// The deadline passed while waiting on a shared warm-up build that was
    /// really running (a label count seed).
    Warming,
}

impl StatementTrace {
    /// 3.8 W6: the note left by the wait the deadline passed in, if any.
    pub fn stop(&self) -> Option<StopNote> {
        self.stop.get().copied()
    }

    pub fn add_phase(&self, phase: WritePhase, elapsed: Duration) {
        self.phase_nanos[phase as usize].fetch_add(
            u64::try_from(elapsed.as_nanos()).unwrap_or(u64::MAX),
            Ordering::Relaxed,
        );
        self.phases_seen
            .fetch_or(1 << (phase as u64), Ordering::Relaxed);
    }

    /// The time recorded for `phase`, `None` when it never ran.
    pub fn phase(&self, phase: WritePhase) -> Option<Duration> {
        (self.phases_seen.load(Ordering::Relaxed) & (1 << (phase as u64)) != 0)
            .then(|| Duration::from_nanos(self.phase_nanos[phase as usize].load(Ordering::Relaxed)))
    }

    /// Whether any write phase was recorded.
    pub fn has_write_phases(&self) -> bool {
        self.phases_seen.load(Ordering::Relaxed) != 0
    }

    /// Full-text posting rounds (dependent object-store round trips of the
    /// scorer) the statement made.
    pub fn search_rounds(&self) -> u64 {
        self.search_rounds.load(Ordering::Relaxed)
    }

    /// Record every phase that ran in the process-wide histograms.
    pub fn observe_write_phases(&self, protocol: TraceProtocol) {
        for phase in WritePhase::ALL {
            if let Some(elapsed) = self.phase(phase) {
                write_phase(protocol, phase).observe(elapsed);
            }
        }
    }

    /// `phase=ms` pairs of the phases that ran, for a log line.
    pub fn phase_summary(&self) -> String {
        use std::fmt::Write as _;
        let mut out = String::new();
        for phase in WritePhase::ALL {
            if let Some(elapsed) = self.phase(phase) {
                if !out.is_empty() {
                    out.push(' ');
                }
                let _ = write!(
                    out,
                    "{}={:.1}ms",
                    phase.as_str(),
                    elapsed.as_secs_f64() * 1e3
                );
            }
        }
        out
    }
}

fn statements() -> &'static Mutex<HashMap<usize, Arc<StatementTrace>>> {
    static MAP: OnceLock<Mutex<HashMap<usize, Arc<StatementTrace>>>> = OnceLock::new();
    MAP.get_or_init(Default::default)
}

/// A statement's registration: its [`StatementTrace`] is found through
/// `flag` until this is dropped.
#[derive(Debug)]
pub struct TraceGuard {
    key: usize,
    trace: Arc<StatementTrace>,
    /// Keeps the flag (and so the key, its address) alive while registered.
    _flag: Arc<std::sync::atomic::AtomicBool>,
}

impl TraceGuard {
    pub fn trace(&self) -> &StatementTrace {
        &self.trace
    }

    /// The trace, to read after the registration ends.
    pub fn shared(&self) -> Arc<StatementTrace> {
        Arc::clone(&self.trace)
    }
}

impl Drop for TraceGuard {
    fn drop(&mut self) {
        let mut map = statements()
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        if map
            .get(&self.key)
            .is_some_and(|trace| Arc::ptr_eq(trace, &self.trace))
        {
            map.remove(&self.key);
        }
    }
}

/// Register a trace for the statement whose cancel flag is `flag`. Every
/// record call made under that flag (on any thread the statement's scope
/// reaches) lands in it.
pub fn register_statement(flag: &Arc<std::sync::atomic::AtomicBool>) -> TraceGuard {
    let key = Arc::as_ptr(flag) as usize;
    let trace = Arc::new(StatementTrace::default());
    statements()
        .lock()
        .unwrap_or_else(|poison| poison.into_inner())
        .insert(key, Arc::clone(&trace));
    TraceGuard {
        key,
        trace,
        _flag: Arc::clone(flag),
    }
}

/// The trace of the statement in scope, if one is registered.
pub fn current_trace() -> Option<Arc<StatementTrace>> {
    let key = crate::cancel::current_cancel_flag_key()?;
    statements()
        .lock()
        .unwrap_or_else(|poison| poison.into_inner())
        .get(&key)
        .cloned()
}

/// 3.8 W6: record why the deadline of the statement in scope passed (see
/// [`StopNote`]). No-op without a registered statement; the first note wins.
pub fn note_stop(kind: StopKind, what: &'static str, waited: Duration) {
    if let Some(trace) = current_trace() {
        let _ = trace.stop.set(StopNote { kind, what, waited });
    }
}

/// 3.8 W6: `result` unchanged, after noting `what` when it is the
/// deadline's [`crate::Error::Timeout`] (see [`note_stop`]).
pub fn note_if_timeout<T>(
    result: crate::error::Result<T>,
    kind: StopKind,
    what: &'static str,
    since: Instant,
) -> crate::error::Result<T> {
    if matches!(result, Err(crate::error::Error::Timeout)) {
        note_stop(kind, what, since.elapsed());
    }
    result
}

/// Add `elapsed` to `phase` of the statement in scope (no-op without one).
pub fn add_phase(phase: WritePhase, elapsed: Duration) {
    if let Some(trace) = current_trace() {
        trace.add_phase(phase, elapsed);
    }
}

/// Await `fut` and add its wall time to `phase` of the statement in scope.
pub async fn timed_phase<F: std::future::Future>(phase: WritePhase, fut: F) -> F::Output {
    let started = Instant::now();
    let output = fut.await;
    add_phase(phase, started.elapsed());
    output
}

/// Adds its lifetime to `phase` of the statement in scope when dropped.
#[derive(Debug)]
pub struct PhaseTimer {
    phase: WritePhase,
    started: Instant,
}

impl PhaseTimer {
    pub fn start(phase: WritePhase) -> Self {
        Self {
            phase,
            started: Instant::now(),
        }
    }
}

impl Drop for PhaseTimer {
    fn drop(&mut self) {
        add_phase(self.phase, self.started.elapsed());
    }
}

/// Count one full-text posting round of the statement in scope.
pub fn note_search_round() {
    if let Some(trace) = current_trace() {
        trace.search_rounds.fetch_add(1, Ordering::Relaxed);
    }
}

// ─── Per-object read caps ────────────────────────────────────────────────

static OBJECT_CAP_WAITS: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];
static OBJECT_CAP_WAIT_NANOS: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];

/// One read that waited for a per-object permit of a pinned range source:
/// the page-range/span cap (`small == false`,
/// `NAMIDB_STORE_OBJECT_RANGE_READS`) or the small-read cap (128,
/// `NAMIDB_STORE_OBJECT_SMALL_READS`).
pub(crate) fn note_object_cap_wait(small: bool, waited: Duration) {
    let slot = usize::from(small);
    OBJECT_CAP_WAITS[slot].fetch_add(1, Ordering::Relaxed);
    OBJECT_CAP_WAIT_NANOS[slot].fetch_add(
        u64::try_from(waited.as_nanos()).unwrap_or(u64::MAX),
        Ordering::Relaxed,
    );
}

/// Reads that waited for a per-object permit, and the seconds they waited,
/// for the range cap and the small-read cap.
pub fn object_cap_waits(small: bool) -> (u64, f64) {
    let slot = usize::from(small);
    (
        OBJECT_CAP_WAITS[slot].load(Ordering::Relaxed),
        OBJECT_CAP_WAIT_NANOS[slot].load(Ordering::Relaxed) as f64 / 1e9,
    )
}

// ─── Equality confirmations ──────────────────────────────────────────────

static EQ_CANDIDATES: AtomicU64 = AtomicU64::new(0);
static EQ_CONFIRMED: AtomicU64 = AtomicU64::new(0);
static EQ_OTHER_LABEL: AtomicU64 = AtomicU64::new(0);
static EQ_OTHER_VALUE: AtomicU64 = AtomicU64::new(0);
static EQ_LABEL_FILTERED: AtomicU64 = AtomicU64::new(0);

/// Counters of the candidates labelled equality lookups confirmed by reading
/// the record back.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct EqualityConfirmations {
    /// Candidates read back.
    pub candidates: u64,
    /// Kept: the label, the value and any filter matched.
    pub confirmed: u64,
    /// Dropped: no live node of the lookup's label (another label holds the
    /// value; the property's sidecar is shared by every label), or deleted.
    pub other_label: u64,
    /// Dropped: the node has the label, but another value (a lossy index
    /// key) or a filter refused it.
    pub other_value: u64,
    /// 3.8 W2: dropped BEFORE any record read, because the label sidecars of
    /// the SSTs that posted them show no node of the lookup's label (not
    /// counted in `candidates`).
    pub label_filtered: u64,
}

/// 3.8 W2: record candidates the label prefilter dropped.
pub(crate) fn note_equality_label_filtered(dropped: usize) {
    EQ_LABEL_FILTERED.fetch_add(dropped as u64, Ordering::Relaxed);
}

/// Record one confirmation batch.
pub(crate) fn note_equality_confirmations(candidates: usize, confirmed: usize, other_label: usize) {
    let candidates = candidates as u64;
    let confirmed = confirmed as u64;
    let other_label = other_label as u64;
    EQ_CANDIDATES.fetch_add(candidates, Ordering::Relaxed);
    EQ_CONFIRMED.fetch_add(confirmed, Ordering::Relaxed);
    EQ_OTHER_LABEL.fetch_add(other_label, Ordering::Relaxed);
    EQ_OTHER_VALUE.fetch_add(
        candidates.saturating_sub(confirmed.saturating_add(other_label)),
        Ordering::Relaxed,
    );
}

pub fn equality_confirmations() -> EqualityConfirmations {
    EqualityConfirmations {
        candidates: EQ_CANDIDATES.load(Ordering::Relaxed),
        confirmed: EQ_CONFIRMED.load(Ordering::Relaxed),
        other_label: EQ_OTHER_LABEL.load(Ordering::Relaxed),
        other_value: EQ_OTHER_VALUE.load(Ordering::Relaxed),
        label_filtered: EQ_LABEL_FILTERED.load(Ordering::Relaxed),
    }
}

// ─── Compaction buckets ──────────────────────────────────────────────────

/// Bucket kind of a compaction merge.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BucketKind {
    Nodes = 0,
    EdgesFwd = 1,
    EdgesInv = 2,
}

impl BucketKind {
    pub const ALL: [Self; 3] = [Self::Nodes, Self::EdgesFwd, Self::EdgesInv];

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Nodes => "nodes",
            Self::EdgesFwd => "edges_fwd",
            Self::EdgesInv => "edges_inv",
        }
    }
}

/// Step of a bucket merge.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BucketStep {
    /// Fetching (and spooling) every input body.
    Get = 0,
    /// The k-way merge and encode, on the blocking pool.
    Merge = 1,
    /// Rebuilding search indexes from the merged rows (Nodes only).
    Search = 2,
    /// Uploading the output and its sidecars.
    Put = 3,
}

impl BucketStep {
    pub const ALL: [Self; 4] = [Self::Get, Self::Merge, Self::Search, Self::Put];

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Get => "get",
            Self::Merge => "merge",
            Self::Search => "search",
            Self::Put => "put",
        }
    }
}

/// `[kind][step]`.
static COMPACTION_BUCKET: [[LatencyHistogram; 4]; 3] =
    [const { [const { LatencyHistogram::new() }; 4] }; 3];

/// The histogram of `step` of `kind` bucket merges
/// (`namidb_compaction_bucket_seconds`).
pub fn compaction_bucket(kind: BucketKind, step: BucketStep) -> &'static LatencyHistogram {
    &COMPACTION_BUCKET[kind as usize][step as usize]
}

/// Times one bucket merge's steps; logs one INFO line with the split when
/// [`Self::finish`] is called (`compaction bucket merged`).
#[derive(Debug)]
pub(crate) struct BucketTimer {
    kind: BucketKind,
    scope: String,
    inputs: usize,
    input_bytes: u64,
    target_level: u32,
    tiered: bool,
    started: Instant,
    steps: [Duration; 4],
}

impl BucketTimer {
    pub(crate) fn new(
        kind: BucketKind,
        scope: &str,
        inputs: &[&crate::manifest::SstDescriptor],
        target_level: u32,
    ) -> Self {
        Self {
            kind,
            scope: scope.to_string(),
            inputs: inputs.len(),
            input_bytes: inputs.iter().map(|desc| desc.size_bytes).sum(),
            target_level,
            // A capped run of L0 inputs merged back into L0.
            tiered: target_level == 0,
            started: Instant::now(),
            steps: [Duration::ZERO; 4],
        }
    }

    /// Add `elapsed` to `step`.
    pub(crate) fn add(&mut self, step: BucketStep, elapsed: Duration) {
        self.steps[step as usize] += elapsed;
    }

    /// Record the steps and log the bucket's line. `output_bytes` is what it
    /// wrote (0 for an all-tombstone merge).
    pub(crate) fn finish(self, output_bytes: u64) {
        for step in BucketStep::ALL {
            let elapsed = self.steps[step as usize];
            if !elapsed.is_zero() || step != BucketStep::Search {
                compaction_bucket(self.kind, step).observe(elapsed);
            }
        }
        let ms = |d: Duration| u64::try_from(d.as_millis()).unwrap_or(u64::MAX);
        tracing::info!(
            kind = self.kind.as_str(),
            scope = %self.scope,
            mode = if self.tiered { "tiered" } else { "leveled" },
            target_level = self.target_level,
            inputs = self.inputs,
            input_bytes = self.input_bytes,
            output_bytes,
            get_ms = ms(self.steps[BucketStep::Get as usize]),
            merge_ms = ms(self.steps[BucketStep::Merge as usize]),
            search_ms = ms(self.steps[BucketStep::Search as usize]),
            put_ms = ms(self.steps[BucketStep::Put as usize]),
            total_ms = ms(self.started.elapsed()),
            "compaction bucket merged"
        );
    }
}

// ─── Search index builds ─────────────────────────────────────────────────

static SEARCH_BUILD_START_DELAY: LatencyHistogram = LatencyHistogram::new();

/// Time from a `CREATE FULLTEXT INDEX` / `CREATE VECTOR INDEX` to the start
/// of its first base build in this process
/// (`namidb_search_build_start_delay_seconds`).
pub fn search_build_start_delay() -> &'static LatencyHistogram {
    &SEARCH_BUILD_START_DELAY
}

// ─── Full-text query stages ──────────────────────────────────────────────

/// Whether `namidb::search_timing` debug events are on.
pub fn search_timing_enabled() -> bool {
    tracing::enabled!(target: "namidb::search_timing", tracing::Level::DEBUG)
}

/// One stage of a full-text query. Dropping it emits a `namidb::search_timing`
/// debug event `search stage` with the stage's wall time and the remote
/// reads (and their known bytes) the process started meanwhile. Costs
/// nothing when the target is off.
#[derive(Debug)]
pub struct SearchStage {
    active: Option<(&'static str, Instant, (u64, u64))>,
    detail: u64,
}

impl SearchStage {
    pub fn start(stage: &'static str) -> Self {
        Self {
            active: search_timing_enabled().then(|| (stage, Instant::now(), store_reads())),
            detail: 0,
        }
    }

    /// A stage-specific count logged with the event (segments, terms,
    /// candidates).
    pub fn set_detail(&mut self, detail: u64) {
        self.detail = detail;
    }
}

impl Drop for SearchStage {
    fn drop(&mut self) {
        if let Some((stage, started, (reads, bytes))) = self.active.take() {
            let (reads_now, bytes_now) = store_reads();
            tracing::debug!(
                target: "namidb::search_timing",
                stage,
                elapsed_ms = format_args!("{:.2}", started.elapsed().as_secs_f64() * 1e3),
                store_reads = reads_now.saturating_sub(reads),
                store_read_bytes = bytes_now.saturating_sub(bytes),
                detail = self.detail,
                "search stage"
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicBool;

    #[test]
    fn histogram_renders_cumulative_buckets_with_sum_and_count() {
        let histogram = LatencyHistogram::new();
        histogram.observe(Duration::from_micros(300));
        histogram.observe(Duration::from_millis(30));
        histogram.observe(Duration::from_secs(500));
        let mut out = String::new();
        histogram.render_into(&mut out, "x", "part=\"a\"");
        assert!(out.contains("x_bucket{part=\"a\",le=\"0.0005\"} 1\n"));
        assert!(out.contains("x_bucket{part=\"a\",le=\"0.025\"} 1\n"));
        assert!(out.contains("x_bucket{part=\"a\",le=\"0.05\"} 2\n"));
        assert!(out.contains("x_bucket{part=\"a\",le=\"120.0\"} 2\n"));
        assert!(out.contains("x_bucket{part=\"a\",le=\"+Inf\"} 3\n"));
        assert!(out.contains("x_count{part=\"a\"} 3\n"));
        assert_eq!(histogram.count(), 3);
        assert!(histogram.sum() >= Duration::from_secs(500));
    }

    #[test]
    fn request_sizes_split_at_64k_and_1m() {
        assert_eq!(RequestSize::of(0), RequestSize::Small);
        assert_eq!(RequestSize::of(64 * 1024), RequestSize::Small);
        assert_eq!(RequestSize::of(64 * 1024 + 1), RequestSize::Medium);
        assert_eq!(RequestSize::of(1024 * 1024), RequestSize::Medium);
        assert_eq!(RequestSize::of(1024 * 1024 + 1), RequestSize::Large);
    }

    #[tokio::test]
    async fn a_statement_trace_is_found_through_its_cancel_flag() {
        let flag = Arc::new(AtomicBool::new(false));
        let guard = register_statement(&flag);
        // Outside the flag's scope nothing is recorded.
        add_phase(WritePhase::Execute, Duration::from_millis(5));
        assert!(!guard.trace().has_write_phases());
        crate::cancel::with_cancel_flag(Arc::clone(&flag), async {
            add_phase(WritePhase::Execute, Duration::from_millis(5));
            add_phase(WritePhase::Execute, Duration::from_millis(7));
            timed_phase(WritePhase::CommitWait, async {}).await;
            note_search_round();
            note_search_round();
        })
        .await;
        // A blocking thread that re-scopes the same flag reaches it too.
        let moved = Arc::clone(&flag);
        let handle = tokio::runtime::Handle::current();
        tokio::task::spawn_blocking(move || {
            handle.block_on(crate::cancel::with_cancel_flag(moved, async {
                add_phase(WritePhase::Stage, Duration::from_millis(3));
            }))
        })
        .await
        .unwrap();
        let trace = guard.trace();
        assert_eq!(
            trace.phase(WritePhase::Execute),
            Some(Duration::from_millis(12))
        );
        assert!(trace.phase(WritePhase::CommitWait).is_some());
        assert_eq!(
            trace.phase(WritePhase::Stage),
            Some(Duration::from_millis(3))
        );
        assert_eq!(trace.phase(WritePhase::ForkApply), None);
        assert_eq!(trace.search_rounds(), 2);
        assert!(trace.phase_summary().contains("execute=12.0ms"));
        let before = write_phase(TraceProtocol::Bolt, WritePhase::Execute).count();
        trace.observe_write_phases(TraceProtocol::Bolt);
        assert!(write_phase(TraceProtocol::Bolt, WritePhase::Execute).count() > before);
        drop(guard);
        // Unregistered: a later statement reusing nothing finds no trace.
        crate::cancel::with_cancel_flag(flag, async {
            assert!(current_trace().is_none());
        })
        .await;
    }

    #[test]
    fn equality_confirmations_split_the_dropped_candidates() {
        let before = equality_confirmations();
        note_equality_confirmations(10, 4, 5);
        // Process-wide counters: other tests may add to them meanwhile.
        let after = equality_confirmations();
        assert!(after.candidates - before.candidates >= 10);
        assert!(after.confirmed - before.confirmed >= 4);
        assert!(after.other_label - before.other_label >= 5);
        assert!(after.other_value - before.other_value >= 1);
    }
}
