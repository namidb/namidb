//! Process-level query metrics and the slow-query log.
//!
//! A hand-rolled registry of lock-free atomic counters and fixed-bucket
//! histograms, rendered on demand in the Prometheus text exposition format
//! at `GET /v0/metrics`. There is no metrics-crate dependency: the surface we
//! need (a bounded set of counters, gauges, and latency histograms) is small
//! enough that hand-rolling keeps the hot path allocation-free and the
//! dependency tree honest, matching the style of [`namidb_core::profile`].
//!
//! Both serving paths feed the same registry. HTTP queries are recorded by the
//! `cypher` handler and Bolt queries by the `ServerBackend`, each calling
//! [`Metrics::observe_query`] exactly once per query with the protocol, the
//! read/write kind, whether it succeeded, and the wall-clock it took. When a
//! query crosses the configured slow-query threshold the same call emits a
//! structured `warn!` line. Query parameters are never logged, since they
//! routinely carry sensitive values. Note the statement text itself is, so a
//! value inlined as a literal in the Cypher source (rather than passed as a
//! parameter) does land in the log, the same as every SQL slow-query log.

use std::sync::atomic::{AtomicI64, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use tracing::warn;

/// Which serving path a query arrived on. Used as the `protocol` label.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Protocol {
    Http,
    Bolt,
}

impl Protocol {
    fn as_str(self) -> &'static str {
        match self {
            Protocol::Http => "http",
            Protocol::Bolt => "bolt",
        }
    }
}

/// Read vs write, decided by `plan.contains_write()`. `None` is used for a
/// query that failed before planning (a parse or plan error), where the kind
/// is genuinely unknown; such a query still counts toward the error total but
/// is not placed in a latency histogram.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QueryKind {
    Read,
    Write,
}

impl QueryKind {
    fn as_str(self) -> &'static str {
        match self {
            QueryKind::Read => "read",
            QueryKind::Write => "write",
        }
    }
}

/// Why a task is waiting for the namespace's single-writer mutex. The finite
/// set keeps the Prometheus label cardinality bounded while separating
/// foreground queueing from background maintenance.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(usize)]
pub enum WriterLockKind {
    Http = 0,
    Bolt = 1,
    BoltTransaction = 2,
    Flush = 3,
    CompactionBasis = 4,
    CompactionInstall = 5,
}

impl WriterLockKind {
    const ALL: [Self; 6] = [
        Self::Http,
        Self::Bolt,
        Self::BoltTransaction,
        Self::Flush,
        Self::CompactionBasis,
        Self::CompactionInstall,
    ];

    fn as_str(self) -> &'static str {
        match self {
            Self::Http => "http",
            Self::Bolt => "bolt",
            Self::BoltTransaction => "bolt_transaction",
            Self::Flush => "flush",
            Self::CompactionBasis => "compaction_basis",
            Self::CompactionInstall => "compaction_install",
        }
    }
}

/// What scheduled a compaction attempt.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(usize)]
pub enum CompactionTrigger {
    Periodic = 0,
    Reactive = 1,
    /// Requested by a successful property DDL so a new index materializes
    /// on already-flushed SSTs immediately instead of waiting for the next
    /// periodic tick (item 38 of the 25 TB readiness plan).
    Ddl = 2,
    /// Requested by an operator through `POST /v0/admin/compact`, which
    /// drains L0 and blocks until it is done — the "catch up before you
    /// serve" step after a bulk load, where waiting for periodic ticks left
    /// L0 hundreds of files deep and made the NEXT load an order of
    /// magnitude slower.
    Admin = 3,
}

impl CompactionTrigger {
    const ALL: [Self; 4] = [Self::Periodic, Self::Reactive, Self::Ddl, Self::Admin];

    fn as_str(self) -> &'static str {
        match self {
            Self::Periodic => "periodic",
            Self::Reactive => "reactive",
            Self::Ddl => "ddl",
            Self::Admin => "admin",
        }
    }
}

/// Individually timed compaction phases. `Prepare` is the expensive off-lock
/// merge/upload work. `InstallWait` is queueing to reacquire the writer, and
/// `InstallHold` is the manifest-validation/CAS critical section plus any
/// failure recovery that must run while retaining the writer guard.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(usize)]
pub enum CompactionPhase {
    Prepare = 0,
    InstallWait = 1,
    InstallHold = 2,
}

impl CompactionPhase {
    const ALL: [Self; 3] = [Self::Prepare, Self::InstallWait, Self::InstallHold];

    fn as_str(self) -> &'static str {
        match self {
            Self::Prepare => "prepare",
            Self::InstallWait => "install_wait",
            Self::InstallHold => "install_hold",
        }
    }
}

/// Terminal classification of one compaction attempt.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(usize)]
pub enum CompactionStatus {
    Applied = 0,
    Noop = 1,
    Stale = 2,
    Coalesced = 3,
    PrepareError = 4,
    InstallError = 5,
    Cancelled = 6,
    /// Put off by the maintenance memory gate: the process was at its
    /// memory ceiling when the pass would start, or stayed there while it
    /// ran, so it gave its memory back and is retried later.
    Deferred = 7,
}

impl CompactionStatus {
    const ALL: [Self; 8] = [
        Self::Applied,
        Self::Noop,
        Self::Stale,
        Self::Coalesced,
        Self::PrepareError,
        Self::InstallError,
        Self::Cancelled,
        Self::Deferred,
    ];

    fn as_str(self) -> &'static str {
        match self {
            Self::Applied => "applied",
            Self::Noop => "noop",
            Self::Stale => "stale",
            Self::Coalesced => "coalesced",
            Self::PrepareError => "prepare_error",
            Self::InstallError => "install_error",
            Self::Cancelled => "cancelled",
            Self::Deferred => "deferred",
        }
    }
}

/// Upper bounds (seconds) for the latency histogram buckets. A query is placed
/// in the first bucket whose bound is `>= elapsed`; anything slower lands in an
/// implicit `+Inf` overflow bucket. The range spans a sub-millisecond point
/// read through the multi-minute tail seen when object-store compaction is
/// backlogged, so 30–222s incidents do not all collapse into `+Inf`.
const BUCKET_BOUNDS_S: [f64; 14] = [
    0.0005, 0.001, 0.005, 0.01, 0.05, 0.1, 0.5, 1.0, 5.0, 10.0, 30.0, 60.0, 120.0, 300.0,
];

/// A cumulative-renderable latency histogram: a per-bucket count, the running
/// sum, and the observation count. Counts are stored per bucket (not yet
/// cumulative) and accumulated at render time, so a single observation is one
/// atomic increment rather than one per bucket.
#[derive(Debug)]
struct Histogram {
    /// `BUCKET_BOUNDS_S.len()` bounded buckets plus one `+Inf` overflow slot.
    counts: [AtomicU64; BUCKET_BOUNDS_S.len() + 1],
    sum_micros: AtomicU64,
    count: AtomicU64,
}

impl Histogram {
    fn new() -> Self {
        Self {
            counts: std::array::from_fn(|_| AtomicU64::new(0)),
            sum_micros: AtomicU64::new(0),
            count: AtomicU64::new(0),
        }
    }

    fn observe(&self, elapsed: Duration) {
        let secs = elapsed.as_secs_f64();
        let mut idx = BUCKET_BOUNDS_S.len(); // default to the +Inf overflow bucket
        for (i, &bound) in BUCKET_BOUNDS_S.iter().enumerate() {
            if secs <= bound {
                idx = i;
                break;
            }
        }
        self.counts[idx].fetch_add(1, Ordering::Relaxed);
        self.sum_micros
            .fetch_add(elapsed.as_micros() as u64, Ordering::Relaxed);
        self.count.fetch_add(1, Ordering::Relaxed);
    }

    /// Render the `_bucket`/`_sum`/`_count` lines for one label set. `labels`
    /// is the inner label list without braces, e.g. `protocol="http",kind="read"`.
    ///
    /// The fields are independent atomics read without a lock, so a scrape that
    /// races a live `observe` would otherwise risk `+Inf < _count`, which the
    /// Prometheus exposition format forbids. We anchor on a single `count`
    /// read: every bounded bucket's cumulative value is clamped to it and the
    /// `+Inf` bucket is set equal to it, so the output always satisfies
    /// `bucket[i] <= bucket[i+1] <= +Inf == _count`. The worst a race can do is
    /// momentarily under-report a bounded bucket, which the next scrape heals.
    fn render_into(&self, out: &mut String, name: &str, labels: &str) {
        use std::fmt::Write as _;
        let total = self.count.load(Ordering::Relaxed);
        let mut cumulative: u64 = 0;
        for (i, &bound) in BUCKET_BOUNDS_S.iter().enumerate() {
            cumulative += self.counts[i].load(Ordering::Relaxed);
            // `{bound:?}` keeps the canonical float form (`1.0`, `10.0`), which
            // is the `le` label every Prometheus client library emits; plain
            // Display would drop the decimal (`1`, `10`).
            let _ = writeln!(
                out,
                "{name}_bucket{{{labels},le=\"{bound:?}\"}} {}",
                cumulative.min(total)
            );
        }
        let _ = writeln!(out, "{name}_bucket{{{labels},le=\"+Inf\"}} {total}");
        let sum_s = self.sum_micros.load(Ordering::Relaxed) as f64 / 1_000_000.0;
        let _ = writeln!(out, "{name}_sum{{{labels}}} {sum_s}");
        let _ = writeln!(out, "{name}_count{{{labels}}} {total}");
    }
}

/// Per-protocol counters and latency histograms.
#[derive(Debug)]
struct ProtoMetrics {
    ok: AtomicU64,
    err: AtomicU64,
    read: Histogram,
    write: Histogram,
}

impl ProtoMetrics {
    fn new() -> Self {
        Self {
            ok: AtomicU64::new(0),
            err: AtomicU64::new(0),
            read: Histogram::new(),
            write: Histogram::new(),
        }
    }
}

#[derive(Debug)]
struct WriterLockMetrics {
    wait: Histogram,
    timeouts: AtomicU64,
    /// 3.8 W1: how long the writer was held once acquired.
    hold: Histogram,
}

impl WriterLockMetrics {
    fn new() -> Self {
        Self {
            wait: Histogram::new(),
            timeouts: AtomicU64::new(0),
            hold: Histogram::new(),
        }
    }
}

#[derive(Debug)]
struct CompactionMetrics {
    phases: [Histogram; CompactionPhase::ALL.len()],
    statuses: [AtomicU64; CompactionStatus::ALL.len()],
    /// Most recently observed maximum L0 bucket depth at attempt start/end.
    /// These are intentionally process/trigger scoped: no namespace label,
    /// and therefore no user-controlled cardinality.
    l0_before: AtomicU64,
    l0_after: AtomicU64,
    removed_ssts: AtomicU64,
    written_ssts: AtomicU64,
}

impl CompactionMetrics {
    fn new() -> Self {
        Self {
            phases: std::array::from_fn(|_| Histogram::new()),
            statuses: std::array::from_fn(|_| AtomicU64::new(0)),
            l0_before: AtomicU64::new(0),
            l0_after: AtomicU64::new(0),
            removed_ssts: AtomicU64::new(0),
            written_ssts: AtomicU64::new(0),
        }
    }
}

/// The process-wide query metrics registry. One per server, shared across all
/// connections via the `Arc` held on `AppState`.
#[derive(Debug)]
pub struct Metrics {
    started: Instant,
    version: &'static str,
    /// Queries at or above this wall-clock are logged at `warn!`. `ZERO`
    /// disables the slow-query log (the counters and histograms stay on).
    slow_threshold: Duration,
    in_flight: AtomicI64,
    slow_queries: AtomicU64,
    http: ProtoMetrics,
    bolt: ProtoMetrics,
    writer_locks: [WriterLockMetrics; WriterLockKind::ALL.len()],
    compactions: [CompactionMetrics; CompactionTrigger::ALL.len()],
    queries: Arc<QueryRegistry>,
    /// Latest object-store accounting per namespace, measured by its orphan
    /// sweep. Rendered summed over namespaces, so no namespace label (and no
    /// user-controlled cardinality) reaches the exposition.
    store_bytes: std::sync::Mutex<std::collections::HashMap<String, StoreBytes>>,
    /// The engine's deletion guards (clock probe, pin re-check, admin sweep
    /// before the writer claim).
    sweep_guards: SweepGuardMetrics,
}

/// Why a maintenance cycle skipped its window refresh and sweep.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SweepSkip {
    /// The host clock and the object store disagree beyond the allowed skew.
    ClockSkew,
    /// The clock probe's PUT or HEAD failed.
    ProbeFailed,
}

impl SweepSkip {
    const ALL: [Self; 2] = [Self::ClockSkew, Self::ProbeFailed];

    fn as_str(self) -> &'static str {
        match self {
            Self::ClockSkew => "skew",
            Self::ProbeFailed => "probe_failed",
        }
    }
}

#[derive(Debug, Default)]
struct SweepGuardMetrics {
    skipped: [AtomicU64; 2],
    /// Last measured store-minus-local skew, in seconds.
    last_skew_secs: AtomicI64,
    pin_aborts: AtomicU64,
    unclaimed_admin_sweeps: AtomicU64,
    /// Thin restore points (`JanitorReport::thin_*`), summed over passes.
    thin_marked: AtomicU64,
    thin_deleted: AtomicU64,
    thin_bytes_deleted: AtomicU64,
    thin_skipped_live: AtomicU64,
    /// 3.8 W11: periodic sweeps by how they entered (`[idle, between_passes]`).
    periodic_entries: [AtomicU64; 3],
    /// 3.8 W11: time periodic sweeps waited for their guard, in microseconds.
    periodic_wait_us: AtomicU64,
    /// 3.8 W11: when the latest periodic sweep started (Unix seconds).
    periodic_last_unix: AtomicU64,
}

/// One namespace's object-store footprint as its last sweep listed it.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct StoreBytes {
    sst: u64,
    wal: u64,
    manifest: u64,
    live: u64,
}

impl Metrics {
    /// Build a registry. `version` labels `namidb_build_info`; `slow_threshold`
    /// of `ZERO` turns the slow-query log off.
    pub fn new(version: &'static str, slow_threshold: Duration) -> Arc<Self> {
        Arc::new(Self {
            started: Instant::now(),
            version,
            slow_threshold,
            in_flight: AtomicI64::new(0),
            slow_queries: AtomicU64::new(0),
            http: ProtoMetrics::new(),
            bolt: ProtoMetrics::new(),
            writer_locks: std::array::from_fn(|_| WriterLockMetrics::new()),
            compactions: std::array::from_fn(|_| CompactionMetrics::new()),
            queries: Arc::new(QueryRegistry::default()),
            store_bytes: Default::default(),
            sweep_guards: SweepGuardMetrics::default(),
        })
    }

    /// Count one maintenance cycle (or admin sweep) that refreshed nothing
    /// and deleted nothing because of the clock probe.
    pub fn count_sweep_skip(&self, reason: SweepSkip) {
        self.sweep_guards.skipped[reason as usize].fetch_add(1, Ordering::Relaxed);
    }

    /// Record the latest clock probe's store-minus-local skew.
    pub fn observe_clock_skew(&self, skew_secs: i64) {
        self.sweep_guards
            .last_skew_secs
            .store(skew_secs, Ordering::Relaxed);
    }

    /// Count one sweep pass stopped by a retention lease that landed while it
    /// deleted.
    pub fn count_sweep_pin_abort(&self) {
        self.sweep_guards.pin_aborts.fetch_add(1, Ordering::Relaxed);
    }

    /// Add one deleting sweep pass's thinning counts.
    pub fn observe_thin(&self, report: &namidb_storage::JanitorReport) {
        let g = &self.sweep_guards;
        g.thin_marked
            .fetch_add(report.thin_marked as u64, Ordering::Relaxed);
        g.thin_deleted
            .fetch_add(report.thin_deleted as u64, Ordering::Relaxed);
        g.thin_bytes_deleted
            .fetch_add(report.thin_bytes_deleted, Ordering::Relaxed);
        g.thin_skipped_live
            .fetch_add(report.thin_skipped_live as u64, Ordering::Relaxed);
    }

    /// Count one admin sweep refused because this engine did not hold the
    /// namespace's writer claim.
    pub fn count_admin_sweep_unclaimed(&self) {
        self.sweep_guards
            .unclaimed_admin_sweeps
            .fetch_add(1, Ordering::Relaxed);
    }

    /// 3.8 W11: count one periodic sweep that got its guard after `waited`,
    /// with the compaction scheduler idle or between two passes of a burst
    /// that had not drained within `NAMIDB_SWEEP_IDLE_WAIT`.
    pub fn observe_periodic_sweep_entry(
        &self,
        between_passes: bool,
        beside_steps: bool,
        waited: Duration,
    ) {
        let g = &self.sweep_guards;
        let entry = if beside_steps {
            2
        } else {
            usize::from(between_passes)
        };
        g.periodic_entries[entry].fetch_add(1, Ordering::Relaxed);
        g.periodic_wait_us.fetch_add(
            u64::try_from(waited.as_micros()).unwrap_or(u64::MAX),
            Ordering::Relaxed,
        );
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_secs());
        g.periodic_last_unix.store(now, Ordering::Relaxed);
    }

    /// Cycles skipped for `reason` so far (tests and the admin surface).
    pub fn sweep_skips(&self, reason: SweepSkip) -> u64 {
        self.sweep_guards.skipped[reason as usize].load(Ordering::Relaxed)
    }

    /// The in-flight query registry (list + cancel admin surface).
    pub fn queries(&self) -> &Arc<QueryRegistry> {
        &self.queries
    }

    fn proto(&self, protocol: Protocol) -> &ProtoMetrics {
        match protocol {
            Protocol::Http => &self.http,
            Protocol::Bolt => &self.bolt,
        }
    }

    /// Increment the in-flight gauge and return a guard that decrements it on
    /// drop, so the count is correct even if the query errors or panics.
    pub fn track_in_flight(self: &Arc<Self>) -> InFlightGuard {
        self.in_flight.fetch_add(1, Ordering::Relaxed);
        InFlightGuard(Arc::clone(self))
    }

    /// Record one completed query. Called exactly once per query from each
    /// serving path. `kind` is `None` for a query that failed before planning.
    /// Emits the slow-query `warn!` when enabled and `elapsed` crosses the
    /// threshold; `query` is the source text, logged truncated and without
    /// parameters.
    pub fn observe_query(
        &self,
        protocol: Protocol,
        kind: Option<QueryKind>,
        ok: bool,
        elapsed: Duration,
        query: &str,
    ) {
        self.observe_query_traced(protocol, kind, ok, elapsed, query, None);
    }

    /// [`Self::observe_query`] with the statement's trace (3.8 W1): a write
    /// records its phases (`namidb_write_phase_seconds`, and its staging
    /// under the writer in `namidb_writer_lock_hold_seconds`), logs them at
    /// DEBUG (`namidb::write_timing`), and the slow-query line carries them
    /// and the statement's full-text posting rounds.
    pub fn observe_query_traced(
        &self,
        protocol: Protocol,
        kind: Option<QueryKind>,
        ok: bool,
        elapsed: Duration,
        query: &str,
        trace: Option<&namidb_storage::op_timing::StatementTrace>,
    ) {
        use namidb_storage::op_timing::{TraceProtocol, WritePhase};
        let mut phases = String::new();
        let mut search_rounds = 0;
        if let Some(trace) = trace {
            search_rounds = trace.search_rounds();
            if kind == Some(QueryKind::Write) && trace.has_write_phases() {
                let (trace_protocol, hold_kind) = match protocol {
                    Protocol::Http => (TraceProtocol::Http, WriterLockKind::Http),
                    Protocol::Bolt => (TraceProtocol::Bolt, WriterLockKind::Bolt),
                };
                trace.observe_write_phases(trace_protocol);
                let held = trace.phase(WritePhase::ForkApply).unwrap_or_default()
                    + trace.phase(WritePhase::Stage).unwrap_or_default();
                if trace.phase(WritePhase::ForkApply).is_some()
                    || trace.phase(WritePhase::Stage).is_some()
                {
                    self.observe_writer_hold(hold_kind, held);
                }
                phases = trace.phase_summary();
                tracing::debug!(
                    target: "namidb::write_timing",
                    protocol = protocol.as_str(),
                    status = if ok { "ok" } else { "error" },
                    elapsed_ms = elapsed.as_millis() as u64,
                    phases = %phases,
                    "write statement phases"
                );
            }
        }
        let p = self.proto(protocol);
        if ok {
            p.ok.fetch_add(1, Ordering::Relaxed);
        } else {
            p.err.fetch_add(1, Ordering::Relaxed);
        }
        match kind {
            Some(QueryKind::Read) => p.read.observe(elapsed),
            Some(QueryKind::Write) => p.write.observe(elapsed),
            None => {}
        }

        if !self.slow_threshold.is_zero() && elapsed >= self.slow_threshold {
            self.slow_queries.fetch_add(1, Ordering::Relaxed);
            warn!(
                protocol = protocol.as_str(),
                kind = kind.map(QueryKind::as_str).unwrap_or("unknown"),
                status = if ok { "ok" } else { "error" },
                elapsed_ms = elapsed.as_millis() as u64,
                phases = %phases,
                search_rounds,
                query = %sanitize_query(query),
                "slow query",
            );
        }
    }

    /// Record one attempt to acquire the namespace writer mutex. Call this
    /// immediately after acquisition or timeout, before doing work under the
    /// guard. The histogram contains both successful and timed-out waits;
    /// `namidb_writer_lock_timeouts_total` separates the latter.
    pub fn observe_writer_lock(&self, kind: WriterLockKind, wait: Duration, acquired: bool) {
        let metrics = &self.writer_locks[kind as usize];
        metrics.wait.observe(wait);
        if !acquired {
            metrics.timeouts.fetch_add(1, Ordering::Relaxed);
        }
    }

    /// 3.8 W1: record how long the writer was held by `kind` once acquired
    /// (`namidb_writer_lock_hold_seconds`).
    pub fn observe_writer_hold(&self, kind: WriterLockKind, held: Duration) {
        self.writer_locks[kind as usize].hold.observe(held);
    }

    /// 3.8 W1: a timer of one writer hold by `kind`, recorded when dropped
    /// (drop it where the writer guard is dropped).
    pub fn writer_hold(&self, kind: WriterLockKind) -> WriterHold<'_> {
        WriterHold {
            metrics: self,
            kind,
            started: Instant::now(),
        }
    }

    /// Record one compaction phase duration. Keeping prepare, install queueing,
    /// and install critical-section time separate makes it possible to tell
    /// object-store/merge debt from actual writer-lock contention.
    pub fn observe_compaction_phase(
        &self,
        trigger: CompactionTrigger,
        phase: CompactionPhase,
        elapsed: Duration,
    ) {
        self.compactions[trigger as usize].phases[phase as usize].observe(elapsed);
    }

    /// Record the terminal result and L0/SST deltas of one compaction attempt.
    /// `l0_before`/`l0_after` are the maximum L0 bucket depths sampled at the
    /// basis/install boundaries. In multi-tenant mode the gauge is the latest
    /// observation for each trigger, avoiding a namespace label with
    /// user-controlled cardinality.
    #[allow(clippy::too_many_arguments)]
    pub fn observe_compaction_result(
        &self,
        trigger: CompactionTrigger,
        status: CompactionStatus,
        l0_before: usize,
        l0_after: usize,
        removed: usize,
        written: usize,
    ) {
        let metrics = &self.compactions[trigger as usize];
        metrics.statuses[status as usize].fetch_add(1, Ordering::Relaxed);
        // A coalesced trigger never captured a basis of its own. Do not let
        // its placeholder zeros overwrite the last real backlog boundary.
        if !matches!(
            status,
            CompactionStatus::Coalesced | CompactionStatus::Cancelled
        ) {
            metrics.l0_before.store(l0_before as u64, Ordering::Relaxed);
            metrics.l0_after.store(l0_after as u64, Ordering::Relaxed);
        }
        metrics
            .removed_ssts
            .fetch_add(removed as u64, Ordering::Relaxed);
        metrics
            .written_ssts
            .fetch_add(written as u64, Ordering::Relaxed);
    }

    /// Record the object-store footprint one namespace's sweep just listed
    /// (`namidb_store_bytes`, `namidb_store_live_bytes`).
    pub fn observe_store_bytes(&self, namespace: &str, report: &namidb_storage::JanitorReport) {
        let observed = StoreBytes {
            sst: report.store_sst_bytes,
            wal: report.store_wal_bytes,
            manifest: report.store_manifest_bytes,
            live: report.live_bytes(),
        };
        self.store_bytes
            .lock()
            .expect("store accounting poisoned")
            .insert(namespace.to_string(), observed);
    }

    fn store_bytes_total(&self) -> StoreBytes {
        self.store_bytes
            .lock()
            .expect("store accounting poisoned")
            .values()
            .fold(StoreBytes::default(), |sum, ns| StoreBytes {
                sst: sum.sst.saturating_add(ns.sst),
                wal: sum.wal.saturating_add(ns.wal),
                manifest: sum.manifest.saturating_add(ns.manifest),
                live: sum.live.saturating_add(ns.live),
            })
    }

    /// Render the whole registry in the Prometheus text exposition format
    /// (`text/plain; version=0.0.4`).
    pub fn render(&self) -> String {
        self.render_with_tiers(&namidb_storage::cache_tiers())
    }

    /// [`Self::render`] with the cache tiers already read, so
    /// [`Self::render_with_memory`] splits resident memory with the same
    /// numbers the tier gauges show.
    fn render_with_tiers(&self, tiers: &[namidb_storage::CacheTierStats]) -> String {
        use std::fmt::Write as _;
        let mut out = String::with_capacity(16_384);

        let _ = writeln!(out, "# HELP namidb_build_info Build information.");
        let _ = writeln!(out, "# TYPE namidb_build_info gauge");
        let _ = writeln!(out, "namidb_build_info{{version=\"{}\"}} 1", self.version);

        let _ = writeln!(
            out,
            "# HELP namidb_uptime_seconds Seconds since the server started."
        );
        let _ = writeln!(out, "# TYPE namidb_uptime_seconds gauge");
        let _ = writeln!(
            out,
            "namidb_uptime_seconds {}",
            self.started.elapsed().as_secs_f64()
        );

        let _ = writeln!(
            out,
            "# HELP namidb_queries_in_flight Cypher queries currently executing."
        );
        let _ = writeln!(out, "# TYPE namidb_queries_in_flight gauge");
        let _ = writeln!(
            out,
            "namidb_queries_in_flight {}",
            self.in_flight.load(Ordering::Relaxed)
        );

        let _ = writeln!(
            out,
            "# HELP namidb_cache_max_bytes Configured aggregate byte ceiling for process-wide storage caches."
        );
        let _ = writeln!(out, "# TYPE namidb_cache_max_bytes gauge");
        let _ = writeln!(
            out,
            "namidb_cache_max_bytes {}",
            namidb_storage::cache_max_bytes()
        );
        let _ = writeln!(
            out,
            "# HELP namidb_cache_capacity_bytes Aggregate capacity assigned to enabled storage-cache tiers."
        );
        let _ = writeln!(out, "# TYPE namidb_cache_capacity_bytes gauge");
        let _ = writeln!(
            out,
            "namidb_cache_capacity_bytes {}",
            namidb_storage::shared_cache_capacity_bytes()
        );
        let _ = writeln!(
            out,
            "# HELP namidb_cache_resident_bytes Cache-accounted bytes currently resident across storage tiers."
        );
        let _ = writeln!(out, "# TYPE namidb_cache_resident_bytes gauge");
        let _ = writeln!(
            out,
            "namidb_cache_resident_bytes {}",
            namidb_storage::shared_cache_usage_bytes()
        );
        // 3.7: the same, tier by tier.
        render_cache_tiers(&mut out, tiers);
        #[cfg(any(feature = "vector-index", feature = "text-index"))]
        {
            let _ = writeln!(
                out,
                "# HELP namidb_search_index_cache_capacity_bytes Assigned byte ceiling for the shared decoded vector/full-text index pool."
            );
            let _ = writeln!(out, "# TYPE namidb_search_index_cache_capacity_bytes gauge");
            let _ = writeln!(
                out,
                "namidb_search_index_cache_capacity_bytes {}",
                namidb_storage::shared_cache_capacities().search_index_capacity_bytes()
            );
            let _ = writeln!(
                out,
                "# HELP namidb_search_index_cache_admission_rejections_total Valid search indexes rejected because their estimated decoded footprint exceeds the configured pool."
            );
            let _ = writeln!(
                out,
                "# TYPE namidb_search_index_cache_admission_rejections_total counter"
            );
            let cache = namidb_storage::shared_sst_cache();
            #[cfg(feature = "vector-index")]
            {
                let count = cache.as_ref().map_or(
                    0,
                    namidb_storage::SstCache::vector_index_capacity_rejections,
                );
                let _ = writeln!(
                    out,
                    "namidb_search_index_cache_admission_rejections_total{{kind=\"vector\"}} {count}"
                );
            }
            #[cfg(feature = "text-index")]
            {
                let count = cache
                    .as_ref()
                    .map_or(0, namidb_storage::SstCache::text_index_capacity_rejections);
                let _ = writeln!(
                    out,
                    "namidb_search_index_cache_admission_rejections_total{{kind=\"text\"}} {count}"
                );
            }
        }
        #[cfg(feature = "vector-index")]
        {
            let _ = writeln!(
                out,
                "# HELP namidb_vector_filter_bitmap_searches_total Vector searches that applied at least one embedded .vg metadata posting."
            );
            let _ = writeln!(
                out,
                "# TYPE namidb_vector_filter_bitmap_searches_total counter"
            );
            let _ = writeln!(
                out,
                "namidb_vector_filter_bitmap_searches_total {}",
                namidb_storage::vector_filter_bitmap_searches()
            );
        }

        let auto = crate::auto_index::counters();
        let _ = writeln!(
            out,
            "# HELP namidb_auto_index_total Automatic property index decisions, by outcome."
        );
        let _ = writeln!(out, "# TYPE namidb_auto_index_total counter");
        for (outcome, value) in [
            ("created", &auto.created),
            ("online", &auto.online),
            ("skipped_search_rebuild", &auto.skipped_search_rebuild),
            ("skipped_cap", &auto.skipped_cap),
            ("skipped_other", &auto.skipped_other),
            ("failed", &auto.failed),
        ] {
            let _ = writeln!(
                out,
                "namidb_auto_index_total{{outcome=\"{outcome}\"}} {}",
                value.load(Ordering::Relaxed)
            );
        }

        let _ = writeln!(
            out,
            "# HELP namidb_queries_total Cypher queries executed, by protocol and status."
        );
        let _ = writeln!(out, "# TYPE namidb_queries_total counter");
        for (proto, pm) in [("http", &self.http), ("bolt", &self.bolt)] {
            let _ = writeln!(
                out,
                "namidb_queries_total{{protocol=\"{proto}\",status=\"ok\"}} {}",
                pm.ok.load(Ordering::Relaxed)
            );
            let _ = writeln!(
                out,
                "namidb_queries_total{{protocol=\"{proto}\",status=\"error\"}} {}",
                pm.err.load(Ordering::Relaxed)
            );
        }

        let _ = writeln!(
            out,
            "# HELP namidb_slow_queries_total Queries that crossed the slow-query threshold."
        );
        let _ = writeln!(out, "# TYPE namidb_slow_queries_total counter");
        let _ = writeln!(
            out,
            "namidb_slow_queries_total {}",
            self.slow_queries.load(Ordering::Relaxed)
        );

        let _ = writeln!(
            out,
            "# HELP namidb_query_duration_seconds Query execution wall-clock, by protocol and kind."
        );
        let _ = writeln!(out, "# TYPE namidb_query_duration_seconds histogram");
        for (proto, pm) in [("http", &self.http), ("bolt", &self.bolt)] {
            pm.read.render_into(
                &mut out,
                "namidb_query_duration_seconds",
                &format!("protocol=\"{proto}\",kind=\"read\""),
            );
            pm.write.render_into(
                &mut out,
                "namidb_query_duration_seconds",
                &format!("protocol=\"{proto}\",kind=\"write\""),
            );
        }

        let _ = writeln!(
            out,
            "# HELP namidb_writer_lock_wait_seconds Time spent waiting for the namespace writer mutex."
        );
        let _ = writeln!(out, "# TYPE namidb_writer_lock_wait_seconds histogram");
        for kind in WriterLockKind::ALL {
            self.writer_locks[kind as usize].wait.render_into(
                &mut out,
                "namidb_writer_lock_wait_seconds",
                &format!("purpose=\"{}\"", kind.as_str()),
            );
        }

        let _ = writeln!(
            out,
            "# HELP namidb_writer_lock_hold_seconds Time the namespace writer mutex was held once \
             acquired: by a write statement, its staging under the writer (fork_apply + stage); \
             by a flush, its locked sections; by a compaction, its basis capture and its install."
        );
        let _ = writeln!(out, "# TYPE namidb_writer_lock_hold_seconds histogram");
        for kind in WriterLockKind::ALL {
            self.writer_locks[kind as usize].hold.render_into(
                &mut out,
                "namidb_writer_lock_hold_seconds",
                &format!("purpose=\"{}\"", kind.as_str()),
            );
        }

        let _ = writeln!(
            out,
            "# HELP namidb_writer_lock_timeouts_total Writer-mutex acquisitions that hit their configured bound."
        );
        let _ = writeln!(out, "# TYPE namidb_writer_lock_timeouts_total counter");
        for kind in WriterLockKind::ALL {
            let _ = writeln!(
                out,
                "namidb_writer_lock_timeouts_total{{purpose=\"{}\"}} {}",
                kind.as_str(),
                self.writer_locks[kind as usize]
                    .timeouts
                    .load(Ordering::Relaxed)
            );
        }

        let _ = writeln!(
            out,
            "# HELP namidb_compaction_phase_duration_seconds Compaction wall-clock split into off-lock prepare, install wait, and install hold."
        );
        let _ = writeln!(
            out,
            "# TYPE namidb_compaction_phase_duration_seconds histogram"
        );
        for trigger in CompactionTrigger::ALL {
            for phase in CompactionPhase::ALL {
                self.compactions[trigger as usize].phases[phase as usize].render_into(
                    &mut out,
                    "namidb_compaction_phase_duration_seconds",
                    &format!(
                        "trigger=\"{}\",phase=\"{}\"",
                        trigger.as_str(),
                        phase.as_str()
                    ),
                );
            }
        }

        let _ = writeln!(
            out,
            "# HELP namidb_compactions_total Compaction attempts by trigger and terminal status."
        );
        let _ = writeln!(out, "# TYPE namidb_compactions_total counter");
        for trigger in CompactionTrigger::ALL {
            for status in CompactionStatus::ALL {
                let _ = writeln!(
                    out,
                    "namidb_compactions_total{{trigger=\"{}\",status=\"{}\"}} {}",
                    trigger.as_str(),
                    status.as_str(),
                    self.compactions[trigger as usize].statuses[status as usize]
                        .load(Ordering::Relaxed)
                );
            }
        }

        let _ = writeln!(
            out,
            "# HELP namidb_compaction_l0_backlog_ssts Most recently observed maximum L0 bucket depth at a compaction boundary."
        );
        let _ = writeln!(out, "# TYPE namidb_compaction_l0_backlog_ssts gauge");
        for trigger in CompactionTrigger::ALL {
            let metrics = &self.compactions[trigger as usize];
            let _ = writeln!(
                out,
                "namidb_compaction_l0_backlog_ssts{{trigger=\"{}\",stage=\"before\"}} {}",
                trigger.as_str(),
                metrics.l0_before.load(Ordering::Relaxed)
            );
            let _ = writeln!(
                out,
                "namidb_compaction_l0_backlog_ssts{{trigger=\"{}\",stage=\"after\"}} {}",
                trigger.as_str(),
                metrics.l0_after.load(Ordering::Relaxed)
            );
        }

        let _ = writeln!(
            out,
            "# HELP namidb_compaction_ssts_total SST descriptors removed or written by compaction."
        );
        let _ = writeln!(out, "# TYPE namidb_compaction_ssts_total counter");
        for trigger in CompactionTrigger::ALL {
            let metrics = &self.compactions[trigger as usize];
            let _ = writeln!(
                out,
                "namidb_compaction_ssts_total{{trigger=\"{}\",action=\"removed\"}} {}",
                trigger.as_str(),
                metrics.removed_ssts.load(Ordering::Relaxed)
            );
            let _ = writeln!(
                out,
                "namidb_compaction_ssts_total{{trigger=\"{}\",action=\"written\"}} {}",
                trigger.as_str(),
                metrics.written_ssts.load(Ordering::Relaxed)
            );
        }

        let store = self.store_bytes_total();
        let _ = writeln!(
            out,
            "# HELP namidb_store_bytes Object-store bytes by kind, summed over the latest orphan sweep of each namespace this process swept."
        );
        let _ = writeln!(out, "# TYPE namidb_store_bytes gauge");
        for (kind, bytes) in [
            ("sst", store.sst),
            ("wal", store.wal),
            ("manifest", store.manifest),
        ] {
            let _ = writeln!(out, "namidb_store_bytes{{kind=\"{kind}\"}} {bytes}");
        }
        let _ = writeln!(
            out,
            "# HELP namidb_store_live_bytes SST and WAL bytes referenced by a retained manifest version at the latest sweep."
        );
        let _ = writeln!(out, "# TYPE namidb_store_live_bytes gauge");
        let _ = writeln!(out, "namidb_store_live_bytes {}", store.live);

        let guards = &self.sweep_guards;
        let _ = writeln!(
            out,
            "# HELP namidb_sweep_skipped_clock_skew_total Maintenance cycles and admin sweeps that refreshed no restore point window and deleted nothing because the host clock disagreed with the object store, or the clock probe failed."
        );
        let _ = writeln!(out, "# TYPE namidb_sweep_skipped_clock_skew_total counter");
        for reason in SweepSkip::ALL {
            let _ = writeln!(
                out,
                "namidb_sweep_skipped_clock_skew_total{{reason=\"{}\"}} {}",
                reason.as_str(),
                guards.skipped[reason as usize].load(Ordering::Relaxed)
            );
        }
        let _ = writeln!(
            out,
            "# HELP namidb_sweep_clock_skew_seconds Object-store time minus host time at the latest clock probe."
        );
        let _ = writeln!(out, "# TYPE namidb_sweep_clock_skew_seconds gauge");
        let _ = writeln!(
            out,
            "namidb_sweep_clock_skew_seconds {}",
            guards.last_skew_secs.load(Ordering::Relaxed)
        );
        let _ = writeln!(
            out,
            "# HELP namidb_sweep_aborted_by_pin_total Sweep passes stopped because a retention lease landed while they deleted."
        );
        let _ = writeln!(out, "# TYPE namidb_sweep_aborted_by_pin_total counter");
        let _ = writeln!(
            out,
            "namidb_sweep_aborted_by_pin_total {}",
            guards.pin_aborts.load(Ordering::Relaxed)
        );
        let _ = writeln!(
            out,
            "# HELP namidb_admin_sweep_writer_not_claimed_total Admin sweeps refused because this engine did not hold the namespace's writer claim."
        );
        let _ = writeln!(
            out,
            "# TYPE namidb_admin_sweep_writer_not_claimed_total counter"
        );
        let _ = writeln!(
            out,
            "namidb_admin_sweep_writer_not_claimed_total {}",
            guards.unclaimed_admin_sweeps.load(Ordering::Relaxed)
        );
        for (name, help, value) in [
            (
                "namidb_sweep_thin_marked",
                "Optional accelerators of restore points marked for thinning.",
                &guards.thin_marked,
            ),
            (
                "namidb_sweep_thin_deleted",
                "Optional accelerators of restore points deleted by thinning.",
                &guards.thin_deleted,
            ),
            (
                "namidb_sweep_thin_bytes_deleted",
                "Bytes of the optional accelerators deleted by thinning.",
                &guards.thin_bytes_deleted,
            ),
            (
                "namidb_sweep_thin_skipped_live",
                "Marked accelerators kept because they were live again when due.",
                &guards.thin_skipped_live,
            ),
        ] {
            let _ = writeln!(out, "# HELP {name}_total {help}");
            let _ = writeln!(out, "# TYPE {name}_total counter");
            let _ = writeln!(out, "{name}_total {}", value.load(Ordering::Relaxed));
        }
        let _ = writeln!(
            out,
            "# HELP namidb_sweep_periodic_total Periodic orphan sweeps by how they started: with the compaction scheduler idle, between two compaction steps of a burst that did not drain within NAMIDB_SWEEP_IDLE_WAIT, or beside the steps in flight when the gate did not come between two steps in time."
        );
        let _ = writeln!(out, "# TYPE namidb_sweep_periodic_total counter");
        for (entry, i) in [("idle", 0), ("between_passes", 1), ("beside_steps", 2)] {
            let _ = writeln!(
                out,
                "namidb_sweep_periodic_total{{entry=\"{entry}\"}} {}",
                guards.periodic_entries[i].load(Ordering::Relaxed)
            );
        }
        let _ = writeln!(
            out,
            "# HELP namidb_sweep_periodic_wait_seconds_total Time periodic sweeps waited for the compaction scheduler before they started."
        );
        let _ = writeln!(
            out,
            "# TYPE namidb_sweep_periodic_wait_seconds_total counter"
        );
        let _ = writeln!(
            out,
            "namidb_sweep_periodic_wait_seconds_total {:.6}",
            guards.periodic_wait_us.load(Ordering::Relaxed) as f64 / 1e6
        );
        let _ = writeln!(
            out,
            "# HELP namidb_sweep_periodic_last_start_seconds Unix time the latest periodic orphan sweep started (0 = none yet)."
        );
        let _ = writeln!(out, "# TYPE namidb_sweep_periodic_last_start_seconds gauge");
        let _ = writeln!(
            out,
            "namidb_sweep_periodic_last_start_seconds {}",
            guards.periodic_last_unix.load(Ordering::Relaxed)
        );

        out
    }

    /// Render query/storage metrics plus the process resident-memory governor.
    pub fn render_with_memory(&self, memory: &crate::memory::MemoryGovernor) -> String {
        use std::fmt::Write as _;
        let tiers = namidb_storage::cache_tiers();
        let mut out = self.render_with_tiers(&tiers);
        let _ = writeln!(
            out,
            "# HELP namidb_memory_max_bytes Configured process RSS/working-set admission ceiling; zero disables it."
        );
        let _ = writeln!(out, "# TYPE namidb_memory_max_bytes gauge");
        let _ = writeln!(out, "namidb_memory_max_bytes {}", memory.max_bytes());
        let _ = writeln!(
            out,
            "# HELP namidb_memory_resident_bytes Most recently sampled process RSS/working-set bytes."
        );
        let _ = writeln!(out, "# TYPE namidb_memory_resident_bytes gauge");
        let _ = writeln!(
            out,
            "namidb_memory_resident_bytes {}",
            memory.resident_bytes()
        );
        render_memory_parts(&mut out, memory.resident_bytes(), &tiers);
        let _ = writeln!(
            out,
            "# HELP namidb_memory_reclaims_total Shared-cache pressure-relief passes triggered near the process memory ceiling."
        );
        let _ = writeln!(out, "# TYPE namidb_memory_reclaims_total counter");
        let _ = writeln!(
            out,
            "namidb_memory_reclaims_total {}",
            memory.reclaim_events()
        );
        let _ = writeln!(
            out,
            "# HELP namidb_memory_rejected_queries_total New Cypher queries rejected at the process memory ceiling."
        );
        let _ = writeln!(out, "# TYPE namidb_memory_rejected_queries_total counter");
        let _ = writeln!(
            out,
            "namidb_memory_rejected_queries_total {}",
            memory.rejected_queries()
        );
        // Per-query working-memory budget and the pool every in-flight query
        // reserves from (#203). Estimated bytes, not a resident measurement.
        let _ = writeln!(
            out,
            "# HELP namidb_query_memory_limit_bytes Per-query working-memory budget; zero disables it."
        );
        let _ = writeln!(out, "# TYPE namidb_query_memory_limit_bytes gauge");
        let _ = writeln!(
            out,
            "namidb_query_memory_limit_bytes {}",
            memory.query_memory_max_bytes()
        );
        let pool = memory.query_memory_pool();
        let _ = writeln!(
            out,
            "# HELP namidb_query_memory_pool_bytes Shared query working-memory pool: capacity, currently reserved, and peak reserved."
        );
        let _ = writeln!(out, "# TYPE namidb_query_memory_pool_bytes gauge");
        for (kind, value) in [
            ("capacity", pool.map_or(0, |p| p.capacity_bytes())),
            ("reserved", pool.map_or(0, |p| p.reserved_bytes())),
            ("peak", pool.map_or(0, |p| p.peak_reserved_bytes())),
        ] {
            let _ = writeln!(
                out,
                "namidb_query_memory_pool_bytes{{kind=\"{kind}\"}} {value}"
            );
        }
        let _ = writeln!(
            out,
            "# HELP namidb_query_memory_stops_total Running queries stopped for working memory: the shared pool was full, or the process reached its ceiling."
        );
        let _ = writeln!(out, "# TYPE namidb_query_memory_stops_total counter");
        let _ = writeln!(
            out,
            "namidb_query_memory_stops_total{{reason=\"pool\"}} {}",
            pool.map_or(0, |p| p.rejections())
        );
        let _ = writeln!(
            out,
            "namidb_query_memory_stops_total{{reason=\"process\"}} {}",
            memory.query_memory_process_stops()
        );
        render_w9_memory_guard(&mut out, memory);

        // Reading metrics must not be the operation that initializes an NVMe
        // cache or locks its directory. The storage snapshot is deliberately
        // synchronous and returns `None` until a real range read has sampled
        // configuration.
        let range_cache = namidb_storage::range_cache::shared_range_cache_snapshot();
        let enabled = u8::from(range_cache.is_some());
        let range_cache = range_cache.unwrap_or_default();
        let _ = writeln!(
            out,
            "# HELP namidb_range_cache_enabled Whether the immutable object-range cache has been initialized and enabled."
        );
        let _ = writeln!(out, "# TYPE namidb_range_cache_enabled gauge");
        let _ = writeln!(out, "namidb_range_cache_enabled {enabled}");
        let _ = writeln!(
            out,
            "# HELP namidb_range_cache_bytes Range-cache byte gauges by tier and kind."
        );
        let _ = writeln!(out, "# TYPE namidb_range_cache_bytes gauge");
        let _ = writeln!(
            out,
            "namidb_range_cache_bytes{{tier=\"ram\",kind=\"budget\"}} {}",
            range_cache.ram_budget_bytes
        );
        let _ = writeln!(
            out,
            "namidb_range_cache_bytes{{tier=\"ram\",kind=\"capacity\"}} {}",
            range_cache.memory_capacity_bytes
        );
        let _ = writeln!(
            out,
            "namidb_range_cache_bytes{{tier=\"ram\",kind=\"usage\"}} {}",
            range_cache.memory_usage_bytes
        );
        let _ = writeln!(
            out,
            "namidb_range_cache_bytes{{tier=\"ram\",kind=\"write_buffers\"}} {}",
            range_cache.write_buffer_reservation_bytes
        );
        let _ = writeln!(
            out,
            "namidb_range_cache_bytes{{tier=\"ram\",kind=\"persistent_index_estimate\"}} {}",
            range_cache.disk_index_estimate_bytes
        );
        // 3.8: the index reservation follows what the device holds; this is
        // the most it can reach (a device full of its smallest entries).
        let _ = writeln!(
            out,
            "namidb_range_cache_bytes{{tier=\"ram\",kind=\"persistent_index_full_estimate\"}} {}",
            range_cache.disk_index_full_estimate_bytes
        );
        let accounted = range_cache
            .memory_capacity_bytes
            .saturating_add(range_cache.write_buffer_reservation_bytes)
            .saturating_add(range_cache.disk_index_estimate_bytes);
        let _ = writeln!(
            out,
            "namidb_range_cache_bytes{{tier=\"ram\",kind=\"accounted_total\"}} {accounted}"
        );
        let _ = writeln!(
            out,
            "namidb_range_cache_bytes{{tier=\"nvme\",kind=\"capacity\"}} {}",
            range_cache.disk_capacity_bytes
        );
        let _ = writeln!(
            out,
            "# HELP namidb_range_cache_nvme_index_entries Entries the NVMe tier's in-memory index \
             held at its last refresh."
        );
        let _ = writeln!(out, "# TYPE namidb_range_cache_nvme_index_entries gauge");
        let _ = writeln!(
            out,
            "namidb_range_cache_nvme_index_entries {}",
            range_cache.disk_index_entries
        );
        let _ = writeln!(
            out,
            "# HELP namidb_range_cache_lookups_total Immutable range-cache lookup outcomes."
        );
        let _ = writeln!(out, "# TYPE namidb_range_cache_lookups_total counter");
        let _ = writeln!(
            out,
            "namidb_range_cache_lookups_total{{outcome=\"memory_hit\"}} {}",
            range_cache.stats.memory_hits
        );
        let _ = writeln!(
            out,
            "namidb_range_cache_lookups_total{{outcome=\"disk_hit\"}} {}",
            range_cache.stats.disk_hits
        );
        let _ = writeln!(
            out,
            "namidb_range_cache_lookups_total{{outcome=\"miss\"}} {}",
            range_cache.stats.misses
        );
        let _ = writeln!(
            out,
            "# HELP namidb_range_cache_remote_fetches_total Object-store fetches issued after range-cache misses."
        );
        let _ = writeln!(
            out,
            "# TYPE namidb_range_cache_remote_fetches_total counter"
        );
        let _ = writeln!(
            out,
            "namidb_range_cache_remote_fetches_total {}",
            range_cache.stats.outer_fetches
        );
        let _ = writeln!(
            out,
            "# HELP namidb_range_cache_events_total Range-cache insert, rejection, and corruption events."
        );
        let _ = writeln!(out, "# TYPE namidb_range_cache_events_total counter");
        let _ = writeln!(
            out,
            "namidb_range_cache_events_total{{event=\"insert\"}} {}",
            range_cache.stats.inserts
        );
        let _ = writeln!(
            out,
            "namidb_range_cache_events_total{{event=\"admission_rejection\"}} {}",
            range_cache.stats.admission_rejections
        );
        let _ = writeln!(
            out,
            "namidb_range_cache_events_total{{event=\"corrupt_entry\"}} {}",
            range_cache.stats.corrupt_entries
        );
        let _ = writeln!(
            out,
            "# HELP namidb_range_cache_nvme_io_bytes_total Bytes read from or written to the persistent NVMe tier."
        );
        let _ = writeln!(out, "# TYPE namidb_range_cache_nvme_io_bytes_total counter");
        let _ = writeln!(
            out,
            "namidb_range_cache_nvme_io_bytes_total{{operation=\"read\"}} {}",
            range_cache.disk_read_bytes
        );
        let _ = writeln!(
            out,
            "namidb_range_cache_nvme_io_bytes_total{{operation=\"write\"}} {}",
            range_cache.disk_write_bytes
        );

        // As with the immutable range cache, a scrape must not initialise the
        // process-wide semaphore or freeze its environment-derived capacity.
        let search_workspace = namidb_storage::search_workspace::search_workspace_metrics();
        let search_workspace_enabled = u8::from(search_workspace.is_some());
        let (
            workspace_capacity,
            workspace_reserved,
            workspace_peak,
            workspace_successful,
            workspace_contended,
            workspace_rejected,
        ) = search_workspace
            .map(|metrics| {
                (
                    metrics.capacity_bytes,
                    metrics.reserved_bytes,
                    metrics.peak_reserved_bytes,
                    metrics.successful_reservations,
                    metrics.contended_reservations,
                    metrics.rejected_reservations,
                )
            })
            .unwrap_or_default();
        let indexes = namidb_storage::search_progress::index_state_counts();
        let _ = writeln!(
            out,
            "# HELP namidb_search_indexes Vector and full-text indexes of the open namespaces by \
             state. A building index answers searches with a scan until its generation activates."
        );
        let _ = writeln!(out, "# TYPE namidb_search_indexes gauge");
        for (kind, state, value) in [
            ("vector", "online", indexes.vector_online),
            ("vector", "building", indexes.vector_building),
            ("text", "online", indexes.text_online),
            ("text", "building", indexes.text_building),
        ] {
            let _ = writeln!(
                out,
                "namidb_search_indexes{{kind=\"{kind}\",state=\"{state}\"}} {value}"
            );
        }
        let _ = writeln!(
            out,
            "# HELP namidb_search_index_builds_in_flight Search index base builds running now."
        );
        let _ = writeln!(out, "# TYPE namidb_search_index_builds_in_flight gauge");
        let _ = writeln!(
            out,
            "namidb_search_index_builds_in_flight {}",
            namidb_storage::search_progress::builds_in_flight()
        );
        let _ = writeln!(
            out,
            "# HELP namidb_search_index_build_percent Progress of each search index base build \
             running now, by the index names it builds."
        );
        let _ = writeln!(out, "# TYPE namidb_search_index_build_percent gauge");
        for build in namidb_storage::search_progress::builds_in_flight_detail() {
            let indexes = build.indexes.join(",").replace(['\\', '"', '\n'], "_");
            let _ = writeln!(
                out,
                "namidb_search_index_build_percent{{indexes=\"{indexes}\"}} {}",
                build.percent
            );
        }
        let routes = namidb_storage::route_telemetry::snapshot();
        let _ = writeln!(
            out,
            "# HELP namidb_search_route_total Search index outcomes by kind and route. \
             A flatlined native counter beside a climbing fallback counter means \
             the index route silently died and every query pays the O(corpus) scan."
        );
        let _ = writeln!(out, "# TYPE namidb_search_route_total counter");
        let _ = writeln!(
            out,
            "namidb_search_route_total{{kind=\"text\",route=\"native\"}} {}",
            routes.text_native
        );
        let _ = writeln!(
            out,
            "namidb_search_route_total{{kind=\"text\",route=\"fallback\"}} {}",
            routes.text_fallback
        );
        let _ = writeln!(
            out,
            "namidb_search_route_total{{kind=\"vector\",route=\"native\"}} {}",
            routes.vector_native
        );
        let _ = writeln!(
            out,
            "namidb_search_route_total{{kind=\"vector\",route=\"fallback\"}} {}",
            routes.vector_fallback
        );
        let _ = writeln!(
            out,
            "# HELP namidb_search_text_fresh_total Full-text reads with unflushed documents \
             of the indexed label: merged into the index answer, or past \
             NAMIDB_SEARCH_FRESH_TEXT_MAX_DOCS and served by the exact scan (each overflow \
             also requests an early flush)."
        );
        let _ = writeln!(out, "# TYPE namidb_search_text_fresh_total counter");
        let _ = writeln!(
            out,
            "namidb_search_text_fresh_total{{outcome=\"merged\"}} {}",
            routes.text_fresh_merged
        );
        let _ = writeln!(
            out,
            "namidb_search_text_fresh_total{{outcome=\"overflow\"}} {}",
            routes.text_fresh_overflow
        );
        let _ = writeln!(
            out,
            "# HELP namidb_search_text_fresh_analyses_total Shared analyses of a committed \
             memtable's unflushed full-text documents: built from the whole memtable, or \
             carried from the previous memtable's over the documents its commits changed."
        );
        let _ = writeln!(
            out,
            "# TYPE namidb_search_text_fresh_analyses_total counter"
        );
        let _ = writeln!(
            out,
            "namidb_search_text_fresh_analyses_total{{kind=\"full\"}} {}",
            routes.text_fresh_analysis_full
        );
        let _ = writeln!(
            out,
            "namidb_search_text_fresh_analyses_total{{kind=\"carried\"}} {}",
            routes.text_fresh_analysis_carried
        );
        let _ = writeln!(
            out,
            "# HELP namidb_search_text_fresh_analysis_bytes Memory the shared analyses of \
             unflushed full-text documents hold (bounded by \
             NAMIDB_SEARCH_FRESH_TEXT_SHARED_MAX_BYTES)."
        );
        let _ = writeln!(out, "# TYPE namidb_search_text_fresh_analysis_bytes gauge");
        let _ = writeln!(
            out,
            "namidb_search_text_fresh_analysis_bytes {}",
            namidb_storage::search_freshness::fresh_text_shared_bytes()
        );
        let (reused, carried, patched, recomputed) = namidb_query::filter_membership_paths();
        let _ = writeln!(
            out,
            "# HELP namidb_filter_membership_total Flushed-corpus membership sets of a \
             search filter, by how they were served: reused as cached, carried across a \
             compaction, patched with the rows of newer flushes, or recomputed from the \
             filter's columns."
        );
        let _ = writeln!(out, "# TYPE namidb_filter_membership_total counter");
        for (path, value) in [
            ("reused", reused),
            ("carried", carried),
            ("patched", patched),
            ("recomputed", recomputed),
        ] {
            let _ = writeln!(
                out,
                "namidb_filter_membership_total{{path=\"{path}\"}} {value}"
            );
        }
        let carries = namidb_query::filter_membership_carries();
        let _ = writeln!(
            out,
            "# HELP namidb_filter_membership_carry_total Carries of a kept filter membership set \
             to a newer flushed corpus that read new rows, run in the background: started, \
             failed (retried after a back-off), cancelled (a newer corpus replaced it, or the \
             namespace closed), and statements that answered without the kept set while its \
             carry was in flight, backing off, over the concurrency cap or refused at the \
             memory ceiling (carry_deferred)."
        );
        let _ = writeln!(out, "# TYPE namidb_filter_membership_carry_total counter");
        for (outcome, value) in [
            ("started", carries.started),
            ("failed", carries.failed),
            ("cancelled", carries.cancelled),
            ("carry_deferred", carries.deferred),
        ] {
            let _ = writeln!(
                out,
                "namidb_filter_membership_carry_total{{outcome=\"{outcome}\"}} {value}"
            );
        }
        // 3.8 (S8): filter sets skipped because the vector index decides
        // the filter, and the background builds that replace the
        // statement-side column reads.
        let (skipped_native, skipped_late) =
            namidb_query::exec::vector_routes::membership_skipped_totals();
        let _ = writeln!(
            out,
            "# HELP namidb_filter_membership_skipped_total Filtered vector searches (and hybrid \
             dense legs) that did not build the filter's member set because the vector index \
             decides the filter natively (native), and those whose under-filled round built it \
             afterwards (native_late)."
        );
        let _ = writeln!(out, "# TYPE namidb_filter_membership_skipped_total counter");
        for (reason, value) in [("native", skipped_native), ("native_late", skipped_late)] {
            let _ = writeln!(
                out,
                "namidb_filter_membership_skipped_total{{reason=\"{reason}\"}} {value}"
            );
        }
        let builds = namidb_query::filter_membership_builds();
        let _ = writeln!(
            out,
            "# HELP namidb_filter_membership_builds_total Background builds of a filter's member \
             set over the flushed corpus, shared by every statement that needs it: started, \
             joined by a statement, completed, failed (waiters read the set themselves, the \
             next build backs off), cancelled (namespace closed), refused (back-off or memory \
             ceiling: the statement read the set itself), and waits that ended at the \
             statement's deadline while the build went on (wait_timed_out)."
        );
        let _ = writeln!(out, "# TYPE namidb_filter_membership_builds_total counter");
        for (outcome, value) in [
            ("started", builds.started),
            ("joined", builds.joined),
            ("completed", builds.completed),
            ("failed", builds.failed),
            ("cancelled", builds.cancelled),
            ("refused", builds.refused),
            ("wait_timed_out", builds.waits_timed_out),
        ] {
            let _ = writeln!(
                out,
                "namidb_filter_membership_builds_total{{outcome=\"{outcome}\"}} {value}"
            );
        }
        let _ = writeln!(
            out,
            "# HELP namidb_filter_membership_partition_total Partitions of a String/Bool filter \
             property (one column pass answering every value): built, abandoned over their \
             caps (NAMIDB_FILTER_PARTITION_MAX_VALUES, NAMIDB_FILTER_CACHE_MAX_BYTES), and \
             filter sets served from one."
        );
        let _ = writeln!(
            out,
            "# TYPE namidb_filter_membership_partition_total counter"
        );
        for (outcome, value) in [
            ("built", builds.partitions_built),
            ("abandoned", builds.partitions_abandoned),
            ("served", builds.partition_sets_served),
        ] {
            let _ = writeln!(
                out,
                "namidb_filter_membership_partition_total{{outcome=\"{outcome}\"}} {value}"
            );
        }
        let _ = writeln!(
            out,
            "# HELP namidb_filter_membership_warm_total Open-time partition builds of \
             vector-index filter properties: built, skipped (label over \
             NAMIDB_WARM_FILTER_SETS_MAX_ROWS or partition over its caps), failed."
        );
        let _ = writeln!(out, "# TYPE namidb_filter_membership_warm_total counter");
        for (outcome, value) in [
            ("built", builds.warm_built),
            ("skipped", builds.warm_skipped),
            ("failed", builds.warm_failed),
        ] {
            let _ = writeln!(
                out,
                "namidb_filter_membership_warm_total{{outcome=\"{outcome}\"}} {value}"
            );
        }
        let _ = writeln!(
            out,
            "# HELP namidb_filter_membership_builds Background filter-set builds now: queued for \
             a read slot (NAMIDB_FILTER_MEMBERSHIP_BUILDS_MAX), reading, and open-time \
             partition builds not finished (warm_pending)."
        );
        let _ = writeln!(out, "# TYPE namidb_filter_membership_builds gauge");
        for (state, value) in [
            ("queued", builds.queued_now),
            ("reading", builds.reading_now),
            ("warm_pending", builds.warm_pending_now),
        ] {
            let _ = writeln!(
                out,
                "namidb_filter_membership_builds{{state=\"{state}\"}} {value}"
            );
        }
        let (seek_served, seek_declined) = namidb_query::filter_membership_seeks();
        let seek_cached = namidb_query::filter_membership_seek_cache_hits();
        let seek_declined_budget = namidb_query::filter_membership_seek_budget_declines();
        let (speculative_used, speculative_dropped) =
            namidb_query::filter_membership_seek_speculation();
        let _ = writeln!(
            out,
            "# HELP namidb_filter_membership_seek_total Search filter membership sets with an \
             equality or IN conjunct, by whether a property index resolved them (served) or the \
             filter's columns were read instead (declined: no index, or a posting over the cap; \
             declined_budget: a posting over the label-relative budget), and statements a set \
             built that way answered without a new seek (cached). On a label small enough for the \
             label-relative budget to bind, the column read starts next to the seek: \
             speculative_used counts the declines it answered, speculative_dropped the reads \
             dropped because the seek served."
        );
        let _ = writeln!(out, "# TYPE namidb_filter_membership_seek_total counter");
        for (outcome, value) in [
            ("served", seek_served),
            ("declined", seek_declined),
            ("declined_budget", seek_declined_budget),
            ("cached", seek_cached),
            ("speculative_used", speculative_used),
            ("speculative_dropped", speculative_dropped),
        ] {
            let _ = writeln!(
                out,
                "namidb_filter_membership_seek_total{{outcome=\"{outcome}\"}} {value}"
            );
        }
        render_memory_bound_counters(&mut out);
        render_fedge_counters(&mut out);
        render_c_edges_counters(&mut out); // 3.6 c-edges
        render_c_int2_counters(&mut out); // 3.6 c-int2
        render_cf_edges_counters(&mut out); // 3.6 cf-edges
        render_cf_writes_counters(&mut out); // 3.6 cf-writes
        render_flush_build_counters(&mut out); // 3.7 S2
        let probes = namidb_storage::equality_sidecar_probe_stats();
        let _ = writeln!(
            out,
            "# HELP namidb_equality_sidecar_probe_total Equality-index sidecar probes issued \
             (probed), and capped lookups declined from posting lengths this process already knew \
             (memo_declined)."
        );
        let _ = writeln!(out, "# TYPE namidb_equality_sidecar_probe_total counter");
        for (outcome, value) in [
            ("probed", probes.probes),
            ("memo_declined", probes.memo_declines),
        ] {
            let _ = writeln!(
                out,
                "namidb_equality_sidecar_probe_total{{outcome=\"{outcome}\"}} {value}"
            );
        }
        let _ = writeln!(
            out,
            "# HELP namidb_vector_member_scan_total Filtered vector searches whose first \
             widening round under-filled and that then ranked exactly the filter's members \
             from the index's codes."
        );
        let _ = writeln!(out, "# TYPE namidb_vector_member_scan_total counter");
        let _ = writeln!(
            out,
            "namidb_vector_member_scan_total {}",
            namidb_query::vector_member_scans()
        );
        let _ = writeln!(
            out,
            "# HELP namidb_property_lookup_route_total Graph property lookups by physical route. \
             A climbing fallback counter beside a flat native one means an indexed property is \
             silently paying O(label) scan prices (pre-sidecar SSTs in scope, unreadable sidecar, \
             or oversized posting)."
        );
        let _ = writeln!(out, "# TYPE namidb_property_lookup_route_total counter");
        let _ = writeln!(
            out,
            "namidb_property_lookup_route_total{{route=\"native\"}} {}",
            routes.property_native
        );
        let _ = writeln!(
            out,
            "namidb_property_lookup_route_total{{route=\"fallback\"}} {}",
            routes.property_fallback
        );
        let _ = writeln!(
            out,
            "# HELP namidb_tuple_lookup_route_total Composite (multi-property) equality lookups \
             by physical route; same reading as namidb_property_lookup_route_total."
        );
        let _ = writeln!(out, "# TYPE namidb_tuple_lookup_route_total counter");
        let _ = writeln!(
            out,
            "namidb_tuple_lookup_route_total{{route=\"native\"}} {}",
            routes.tuple_native
        );
        let _ = writeln!(
            out,
            "namidb_tuple_lookup_route_total{{route=\"fallback\"}} {}",
            routes.tuple_fallback
        );
        let _ = writeln!(
            out,
            "# HELP namidb_search_workspace_enabled Whether the process-wide object-native search workspace has been initialized."
        );
        let _ = writeln!(out, "# TYPE namidb_search_workspace_enabled gauge");
        let _ = writeln!(
            out,
            "namidb_search_workspace_enabled {search_workspace_enabled}"
        );
        let _ = writeln!(
            out,
            "# HELP namidb_search_workspace_bytes Search-workspace byte gauges by kind."
        );
        let _ = writeln!(out, "# TYPE namidb_search_workspace_bytes gauge");
        let _ = writeln!(
            out,
            "namidb_search_workspace_bytes{{kind=\"capacity\"}} {workspace_capacity}"
        );
        let _ = writeln!(
            out,
            "namidb_search_workspace_bytes{{kind=\"reserved\"}} {workspace_reserved}"
        );
        let _ = writeln!(
            out,
            "namidb_search_workspace_bytes{{kind=\"peak_reserved\"}} {workspace_peak}"
        );
        let _ = writeln!(
            out,
            "# HELP namidb_search_workspace_reservations_total Search-workspace reservation outcomes."
        );
        let _ = writeln!(
            out,
            "# TYPE namidb_search_workspace_reservations_total counter"
        );
        let _ = writeln!(
            out,
            "namidb_search_workspace_reservations_total{{outcome=\"successful\"}} {workspace_successful}"
        );
        let _ = writeln!(
            out,
            "namidb_search_workspace_reservations_total{{outcome=\"contended\"}} {workspace_contended}"
        );
        let _ = writeln!(
            out,
            "namidb_search_workspace_reservations_total{{outcome=\"rejected\"}} {workspace_rejected}"
        );
        // 3.8 S5
        render_search_workspace_readahead(&mut out, search_workspace.as_ref());
        // 3.8 S10
        render_statement_costs(&mut out);
        // 3.6 w0
        render_load(&mut out);
        // 3.6 l
        render_load_aware_reads(&mut out);
        // 3.6 o
        render_namespace_open(&mut out);
        // 3.6 p
        render_warm(&mut out);
        // 3.6 t1
        render_search_query(&mut out);
        // 3.6 r
        render_row_routes(&mut out);
        // 3.6 g
        render_graph_routes(&mut out);
        // 3.6 v1
        render_vector_core(&mut out);
        // 3.6 t2
        render_search_build(&mut out);
        // 3.6 s
        render_storage_tier(&mut out);
        // 3.6 fcy
        render_fcy(&mut out);
        // 3.6 fddl
        render_fddl(&mut out);
        // 3.6 ftxt
        render_ftxt(&mut out);
        // 3.6 fpl
        render_plan_routes(&mut out);
        // 3.8 Q1
        render_correlated_reuse(&mut out);
        render_rel_read(&mut out);
        render_traversal_shapes(&mut out);
        render_ic_routes(&mut out);
        render_late_bind(&mut out);
        // 3.8 Q9
        crate::statement_overhead::render(&mut out);
        // 3.6 ftrav
        render_traversal_work(&mut out);
        render_label_members(&mut out);
        // 3.6 fcold
        render_cold_path(&mut out);
        // 3.6 v2
        render_vector_filter_routes(&mut out);
        // 3.6 p2
        render_follower_and_version_tokens(&mut out);
        // 3.6 fw1
        render_commit_path(&mut out);
        // 3.8 W1
        render_w1_timing(&mut out);
        // 3.6 fw2
        render_statement_lifecycle(&mut out);
        // 3.6 fd
        render_delete_batch(&mut out);
        // 3.6 fmw
        render_concurrent_writes(&mut out);
        // 3.6 c-text
        render_text_prefix_and_gaps(&mut out);
        // 3.6 c-bolt
        render_bolt_timeouts(&mut out);
        // 3.6 c-plan
        render_plan_limits(&mut out);
        // 3.6 c-cold
        render_c_cold(&mut out);
        // 3.6 c-v2
        render_search_tiers_c_v2(&mut out);
        // 3.6 c-t2b
        render_build_open_sweep(&mut out);
        // 3.6 c-call
        render_procedure_writes(&mut out);
        // 3.6 c-replica
        crate::replica::render_metrics(&mut out);
        crate::replica_answer::render_metrics(&mut out);
        // 3.6 c-write
        render_c_write(&mut out);
        out
    }
}

/// Resumable index build counters from [`namidb_storage::search_build`].
pub(crate) fn render_search_build(out: &mut String) {
    use namidb_storage::search_build::{counters, BuildKind};
    use std::fmt::Write as _;
    let _ = writeln!(
        out,
        "# HELP namidb_search_build_checkpoints_total Durable checkpoints of node-corpus index \
         builds, by outcome (failed: skipped, the build went on)."
    );
    let _ = writeln!(out, "# TYPE namidb_search_build_checkpoints_total counter");
    for kind in BuildKind::ALL {
        let c = counters(kind);
        let _ = writeln!(
            out,
            "namidb_search_build_checkpoints_total{{kind=\"{}\",outcome=\"written\"}} {}",
            kind.label(),
            c.checkpoints_written
        );
        let _ = writeln!(
            out,
            "namidb_search_build_checkpoints_total{{kind=\"{}\",outcome=\"failed\"}} {}",
            kind.label(),
            c.checkpoints_failed
        );
    }
    let _ = writeln!(
        out,
        "# HELP namidb_search_build_checkpoint_bytes Bytes named by the checkpoints written."
    );
    let _ = writeln!(out, "# TYPE namidb_search_build_checkpoint_bytes counter");
    for kind in BuildKind::ALL {
        let _ = writeln!(
            out,
            "namidb_search_build_checkpoint_bytes{{kind=\"{}\"}} {}",
            kind.label(),
            counters(kind).checkpoint_bytes
        );
    }
    let _ = writeln!(
        out,
        "# HELP namidb_search_build_resumes_total Checkpointed index builds found at start, by \
         outcome."
    );
    let _ = writeln!(out, "# TYPE namidb_search_build_resumes_total counter");
    for kind in BuildKind::ALL {
        let c = counters(kind);
        for (outcome, value) in [
            ("resumed", c.resumed),
            ("discarded", c.discarded),
            ("crashloop", c.crashloop),
        ] {
            let _ = writeln!(
                out,
                "namidb_search_build_resumes_total{{kind=\"{}\",outcome=\"{outcome}\"}} {value}",
                kind.label()
            );
        }
    }
    let _ = writeln!(
        out,
        "# HELP namidb_search_build_jobs_completed_total Checkpointed index builds installed."
    );
    let _ = writeln!(
        out,
        "# TYPE namidb_search_build_jobs_completed_total counter"
    );
    for kind in BuildKind::ALL {
        let _ = writeln!(
            out,
            "namidb_search_build_jobs_completed_total{{kind=\"{}\"}} {}",
            kind.label(),
            counters(kind).completed
        );
    }
}

// 3.8 S5
/// Render a storage [`namidb_storage::search_workspace::SecondsHistogramSnapshot`]
/// like [`Histogram::render_into`] (cumulative buckets clamped to the count).
fn render_seconds_snapshot(
    out: &mut String,
    name: &str,
    labels: &str,
    snapshot: &namidb_storage::search_workspace::SecondsHistogramSnapshot,
) {
    use std::fmt::Write as _;
    let separator = if labels.is_empty() { "" } else { "," };
    let total = snapshot.count;
    let mut cumulative = 0u64;
    for (slot, bound) in namidb_storage::search_workspace::SECONDS_BUCKET_BOUNDS_S
        .iter()
        .enumerate()
    {
        cumulative = cumulative.saturating_add(snapshot.counts[slot]);
        let _ = writeln!(
            out,
            "{name}_bucket{{{labels}{separator}le=\"{bound:?}\"}} {}",
            cumulative.min(total)
        );
    }
    let _ = writeln!(
        out,
        "{name}_bucket{{{labels}{separator}le=\"+Inf\"}} {total}"
    );
    let sum = snapshot.sum_micros as f64 / 1_000_000.0;
    if labels.is_empty() {
        let _ = writeln!(out, "{name}_sum {sum}");
        let _ = writeln!(out, "{name}_count {total}");
    } else {
        let _ = writeln!(out, "{name}_sum{{{labels}}} {sum}");
        let _ = writeln!(out, "{name}_count{{{labels}}} {total}");
    }
}

/// Optional read-ahead of search-workspace reservations (taken only from
/// free workspace since 3.8) and the time reservations waited.
/// 3.8 S10: CPU and waits per read statement, and waits for a pinned
/// object's per-object read gates.
fn render_statement_costs(out: &mut String) {
    use std::fmt::Write as _;
    let _ = writeln!(
        out,
        "# HELP namidb_read_statement_cpu_seconds CPU time of each read statement run on a \
         thread of its own (work it hands to other tasks is not included)."
    );
    let _ = writeln!(out, "# TYPE namidb_read_statement_cpu_seconds histogram");
    render_seconds_snapshot(
        out,
        "namidb_read_statement_cpu_seconds",
        "",
        &namidb_storage::statement_waits::statement_cpu_seconds(),
    );
    let _ = writeln!(
        out,
        "# HELP namidb_read_statement_wait_seconds Time each read statement waited for search \
         workspace, store read permits and per-object read gates (every statement is observed, \
         zero when it did not wait)."
    );
    let _ = writeln!(out, "# TYPE namidb_read_statement_wait_seconds histogram");
    for (kind, snapshot) in namidb_storage::statement_waits::statement_wait_seconds() {
        render_seconds_snapshot(
            out,
            "namidb_read_statement_wait_seconds",
            &format!("kind=\"{kind}\""),
            &snapshot,
        );
    }
    let _ = writeln!(
        out,
        "# HELP namidb_range_object_gate_wait_seconds Waits for a pinned object's per-object \
         read gate (16 ranged, 128 small reads in flight per object); immediate grants are not \
         observed."
    );
    let _ = writeln!(
        out,
        "# TYPE namidb_range_object_gate_wait_seconds histogram"
    );
    for (gate, snapshot) in namidb_storage::statement_waits::object_gate_wait_seconds() {
        render_seconds_snapshot(
            out,
            "namidb_range_object_gate_wait_seconds",
            &format!("gate=\"{gate}\""),
            &snapshot,
        );
    }
}

fn render_search_workspace_readahead(
    out: &mut String,
    metrics: Option<&namidb_storage::search_workspace::SearchWorkspaceMetrics>,
) {
    use std::fmt::Write as _;
    let default = namidb_storage::search_workspace::SecondsHistogramSnapshot::default();
    let (trimmed, wanted, granted, wait) = metrics.map_or((0, 0, 0, &default), |metrics| {
        (
            metrics.readahead_trimmed_reservations,
            metrics.readahead_wanted_bytes,
            metrics.readahead_granted_bytes,
            &metrics.wait,
        )
    });
    let _ = writeln!(
        out,
        "# HELP namidb_search_workspace_readahead_trimmed_total Search-workspace reservations \
         whose optional read-ahead got less than it asked for (the search ran smaller batches \
         instead of waiting)."
    );
    let _ = writeln!(
        out,
        "# TYPE namidb_search_workspace_readahead_trimmed_total counter"
    );
    let _ = writeln!(
        out,
        "namidb_search_workspace_readahead_trimmed_total {trimmed}"
    );
    let _ = writeln!(
        out,
        "# HELP namidb_search_workspace_readahead_bytes_total Optional read-ahead bytes \
         search-workspace reservations asked for and were granted."
    );
    let _ = writeln!(
        out,
        "# TYPE namidb_search_workspace_readahead_bytes_total counter"
    );
    let _ = writeln!(
        out,
        "namidb_search_workspace_readahead_bytes_total{{kind=\"wanted\"}} {wanted}"
    );
    let _ = writeln!(
        out,
        "namidb_search_workspace_readahead_bytes_total{{kind=\"granted\"}} {granted}"
    );
    let _ = writeln!(
        out,
        "# HELP namidb_search_workspace_wait_seconds Time search-workspace reservations waited \
         for the bytes they cannot do without (reservations granted at once are not counted)."
    );
    let _ = writeln!(out, "# TYPE namidb_search_workspace_wait_seconds histogram");
    render_seconds_snapshot(out, "namidb_search_workspace_wait_seconds", "", wait);
}

// 3.6 v1
/// Vector search core counters from [`namidb_storage::vector_telemetry`] and
/// search-workspace reservations a deadline or cancel ended.
fn render_vector_core(out: &mut String) {
    use std::fmt::Write as _;
    let core = namidb_storage::vector_telemetry::counters();
    let interrupted = namidb_storage::search_workspace::search_workspace_metrics()
        .map(|metrics| metrics.interrupted_reservations)
        .unwrap_or_default();
    let _ = writeln!(
        out,
        "# HELP namidb_search_workspace_interrupted_total Search-workspace reservations a \
         query's deadline or cancel ended while it waited."
    );
    let _ = writeln!(
        out,
        "# TYPE namidb_search_workspace_interrupted_total counter"
    );
    let _ = writeln!(
        out,
        "namidb_search_workspace_interrupted_total {interrupted}"
    );
    #[allow(clippy::type_complexity)]
    let counters: [(&str, &str, &[(&str, u64)]); 5] = [
        (
            "namidb_vector_member_probes_total",
            "Member-restricted vector probes by how they ended.",
            &[
                ("outcome=\"partial\"", core.member_probe_partial),
                ("outcome=\"exhaustive\"", core.member_probe_exhaustive),
            ],
        ),
        (
            "namidb_vector_rerank_total",
            "Exact vector re-rank work: searches, dependent I/O waves, rows, budget cuts.",
            &[
                ("kind=\"searches\"", core.rerank_searches),
                ("kind=\"waves\"", core.rerank_waves),
                ("kind=\"rows\"", core.rerank_rows),
                ("kind=\"budget_cuts\"", core.rerank_budget_cuts),
            ],
        ),
        (
            "namidb_vector_fine_coalesced_total",
            "Coalesced fine-page reads: reads, fetch runs, pages needed, pages already cached.",
            &[
                ("kind=\"reads\"", core.fine_coalesced_reads),
                ("kind=\"runs\"", core.fine_coalesced_runs),
                ("kind=\"pages\"", core.fine_coalesced_pages),
                ("kind=\"hit_pages\"", core.fine_coalesced_hit_pages),
            ],
        ),
        (
            "namidb_vector_probe_total",
            "Clustered-base vector probes and the rows they scored.",
            &[
                ("kind=\"searches\"", core.probe_searches),
                ("kind=\"rows\"", core.probed_rows),
            ],
        ),
        (
            "namidb_vector_probe_adaptive_extensions_total",
            "Vector probes adaptive termination extended past their minimum.",
            &[("", core.adaptive_extensions)],
        ),
    ];
    for (name, help, series) in counters {
        let _ = writeln!(out, "# HELP {name} {help}");
        let _ = writeln!(out, "# TYPE {name} counter");
        for (labels, value) in series {
            if labels.is_empty() {
                let _ = writeln!(out, "{name} {value}");
            } else {
                let _ = writeln!(out, "{name}{{{labels}}} {value}");
            }
        }
    }
}

// 3.6 r
/// Route counters from [`namidb_storage::row_route`]: how ordered-prefix
/// candidates were proven and how result rows were built, plus the
/// executor's row-moving paths.
fn render_row_routes(out: &mut String) {
    use namidb_storage::row_route::{ordered, row, OrderedPrefixRoute, RowRoute};
    use std::fmt::Write as _;
    let _ = writeln!(
        out,
        "# HELP namidb_ordered_prefix_route_total Ordered String-property prefix work by route: \
         candidates proven light / hydrated, declines by cost, backstop mismatches, result rows \
         built from postings or hydrated for the window (NAMIDB_ORDERED_PREFIX)."
    );
    let _ = writeln!(out, "# TYPE namidb_ordered_prefix_route_total counter");
    for route in OrderedPrefixRoute::ALL {
        let _ = writeln!(
            out,
            "namidb_ordered_prefix_route_total{{route=\"{}\"}} {}",
            route.as_str(),
            ordered(route)
        );
    }
    let _ = writeln!(
        out,
        "# HELP namidb_row_route_total Executor operators that moved or pruned rows instead of \
         copying them (NAMIDB_ROW_PIPELINE)."
    );
    let _ = writeln!(out, "# TYPE namidb_row_route_total counter");
    for route in RowRoute::ALL {
        let _ = writeln!(
            out,
            "namidb_row_route_total{{route=\"{}\"}} {}",
            route.as_str(),
            row(route)
        );
    }
}

/// Open-time warm-up and full-text open counters from
/// [`namidb_storage::warm`].
fn render_warm(out: &mut String) {
    use std::fmt::Write as _;
    let warm = namidb_storage::warm::stats();
    let _ = writeln!(
        out,
        "# HELP namidb_warm_spans_total Bulk warm-up spans after a namespace opens, by whether \
         they went at once (immediate), waited for running statements (deferred) or stopped \
         waiting at the per-span limit (expired, also counted as deferred)."
    );
    let _ = writeln!(out, "# TYPE namidb_warm_spans_total counter");
    for (outcome, value) in [
        ("immediate", warm.spans_immediate),
        ("deferred", warm.spans_deferred),
        ("expired", warm.spans_expired),
    ] {
        let _ = writeln!(
            out,
            "namidb_warm_spans_total{{outcome=\"{outcome}\"}} {value}"
        );
    }
    let _ = writeln!(
        out,
        "# HELP namidb_warm_deferred_seconds_total Time bulk warm-up spans waited for statements."
    );
    let _ = writeln!(out, "# TYPE namidb_warm_deferred_seconds_total counter");
    let _ = writeln!(
        out,
        "namidb_warm_deferred_seconds_total {}",
        warm.deferred_micros as f64 / 1_000_000.0
    );
    let _ = writeln!(
        out,
        "# HELP namidb_text_generation_open_total Full-text index generations opened, by \
         segment open mode (fanout: concurrent with the barrier check; serial: 3.5.4)."
    );
    let _ = writeln!(out, "# TYPE namidb_text_generation_open_total counter");
    for (mode, value) in [
        ("fanout", warm.text_open_fanout),
        ("serial", warm.text_open_serial),
    ] {
        let _ = writeln!(
            out,
            "namidb_text_generation_open_total{{mode=\"{mode}\"}} {value}"
        );
    }
    let _ = writeln!(
        out,
        "# HELP namidb_text_reader_cache_total Full-text segment reader cache lookups: hit, miss, \
         or rebind_miss (a reader cached for another generation or segment reference)."
    );
    let _ = writeln!(out, "# TYPE namidb_text_reader_cache_total counter");
    for (outcome, value) in [
        ("hit", warm.text_reader_hits),
        ("miss", warm.text_reader_misses),
        ("rebind_miss", warm.text_reader_rebind_misses),
    ] {
        let _ = writeln!(
            out,
            "namidb_text_reader_cache_total{{outcome=\"{outcome}\"}} {value}"
        );
    }
    let _ = writeln!(
        out,
        "# HELP namidb_text_prefetch_bytes_total Full-text metadata warmed after open, by component."
    );
    let _ = writeln!(out, "# TYPE namidb_text_prefetch_bytes_total counter");
    for (component, value) in [
        ("dictionary", warm.text_meta_dictionary_bytes),
        ("version_table", warm.text_meta_version_bytes),
        ("doc_table", warm.text_meta_doc_table_bytes),
    ] {
        let _ = writeln!(
            out,
            "namidb_text_prefetch_bytes_total{{component=\"{component}\"}} {value}"
        );
    }
    let _ = writeln!(
        out,
        "# HELP namidb_text_prefetch_partial_total Full-text segments whose open-time warm-up left \
         a component out for its budget."
    );
    let _ = writeln!(out, "# TYPE namidb_text_prefetch_partial_total counter");
    let _ = writeln!(
        out,
        "namidb_text_prefetch_partial_total {}",
        warm.text_meta_partial
    );
    let _ = writeln!(
        out,
        "# HELP namidb_text_head_walk_total Posting-head warm-up walks, by outcome (walked, or \
         skipped because the segment's dictionary was not resident)."
    );
    let _ = writeln!(out, "# TYPE namidb_text_head_walk_total counter");
    for (outcome, value) in [
        ("walked", warm.text_head_walks),
        ("skipped", warm.text_head_walks_skipped),
    ] {
        let _ = writeln!(
            out,
            "namidb_text_head_walk_total{{outcome=\"{outcome}\"}} {value}"
        );
    }
    let _ = writeln!(
        out,
        "# HELP namidb_text_head_walk_dictionary_reads_total Dictionary reads the posting-head \
         walks issued (one per chunk of up to 8 MiB)."
    );
    let _ = writeln!(
        out,
        "# TYPE namidb_text_head_walk_dictionary_reads_total counter"
    );
    let _ = writeln!(
        out,
        "namidb_text_head_walk_dictionary_reads_total {}",
        warm.text_head_dictionary_reads
    );
    // The scorer counters exist only with the persistent full-text index.
    #[cfg(feature = "text-index")]
    {
        let scoring = namidb_storage::sst::text::v4::text_scoring_counts();
        let _ = writeln!(
            out,
            "# HELP namidb_text_postings_scored_total Postings the full-text block-max scorers walked \
             (MaxScore essential terms and the window scorer)."
        );
        let _ = writeln!(out, "# TYPE namidb_text_postings_scored_total counter");
        let _ = writeln!(
            out,
            "namidb_text_postings_scored_total {}",
            scoring.postings_scored
        );
        let _ = writeln!(
            out,
            "# HELP namidb_text_bulk_windows_total Bulk MaxScore windows, by outcome (scored, or \
             skipped by their block bounds without reading them)."
        );
        let _ = writeln!(out, "# TYPE namidb_text_bulk_windows_total counter");
        for (outcome, value) in [
            (
                "scored",
                scoring
                    .bulk_windows
                    .saturating_sub(scoring.bulk_windows_skipped),
            ),
            ("skipped", scoring.bulk_windows_skipped),
        ] {
            let _ = writeln!(
                out,
                "namidb_text_bulk_windows_total{{outcome=\"{outcome}\"}} {value}"
            );
        }
    }
    let _ = writeln!(
        out,
        "# HELP namidb_text_prefix_expand_total Full-text prefix expansions per segment, by mode \
         (batched: one coalesced dictionary read per round; serial: 3.5.4)."
    );
    let _ = writeln!(out, "# TYPE namidb_text_prefix_expand_total counter");
    for (mode, value) in [
        ("batched", warm.text_prefix_batched),
        ("serial", warm.text_prefix_serial),
    ] {
        let _ = writeln!(
            out,
            "namidb_text_prefix_expand_total{{mode=\"{mode}\"}} {value}"
        );
    }
    let _ = writeln!(
        out,
        "# HELP namidb_persisted_node_cache_snapshots_total Flushed-corpus-only snapshots (kept \
         filter memberships, full-text freshness merges) attached to the shared node cache \
         under their own key domain."
    );
    let _ = writeln!(
        out,
        "# TYPE namidb_persisted_node_cache_snapshots_total counter"
    );
    let _ = writeln!(
        out,
        "namidb_persisted_node_cache_snapshots_total {}",
        namidb_storage::node_cache::persisted_snapshots_attached()
    );
}

/// Load-aware read decisions (speculation and probe fan-out).
fn render_load_aware_reads(out: &mut String) {
    use std::fmt::Write as _;
    let skips = namidb_query::filter_membership_speculation_skips();
    let _ = writeln!(
        out,
        "# HELP namidb_filter_membership_speculation_skipped_total Speculative column reads not \
         started next to an index seek on a label small enough for one: the process was loaded \
         (load), NAMIDB_FILTER_MEMBERSHIP_SPECULATION=off (off), or posting lengths the process \
         already knew showed the seek would serve (known_serves) or decline (known_declines)."
    );
    let _ = writeln!(
        out,
        "# TYPE namidb_filter_membership_speculation_skipped_total counter"
    );
    for (reason, value) in [
        ("load", skips.load),
        ("off", skips.off),
        ("known_serves", skips.known_serves),
        ("known_declines", skips.known_declines),
    ] {
        let _ = writeln!(
            out,
            "namidb_filter_membership_speculation_skipped_total{{reason=\"{reason}\"}} {value}"
        );
    }
    let _ = writeln!(
        out,
        "# HELP namidb_filter_membership_seek_conjuncts_skipped_total Equality/IN conjuncts a \
         filter membership seek skipped without probing, because posting lengths the process \
         already knew put them over the budget or their index could not answer."
    );
    let _ = writeln!(
        out,
        "# TYPE namidb_filter_membership_seek_conjuncts_skipped_total counter"
    );
    let _ = writeln!(
        out,
        "namidb_filter_membership_seek_conjuncts_skipped_total {}",
        skips.seek_conjuncts_skipped
    );
    let _ = writeln!(
        out,
        "# HELP namidb_filter_membership_speculative_dropped_seconds_total Wall time speculative \
         column reads ran before the index seek next to them served and they were dropped."
    );
    let _ = writeln!(
        out,
        "# TYPE namidb_filter_membership_speculative_dropped_seconds_total counter"
    );
    let _ = writeln!(
        out,
        "namidb_filter_membership_speculative_dropped_seconds_total {}",
        namidb_query::filter_membership_speculative_dropped_seconds()
    );
    let _ = writeln!(
        out,
        "# HELP namidb_cooperative_yields_total Times a read gave its thread back after running \
         longer than NAMIDB_COOPERATIVE_SLICE_US without waiting, so a read racing it on the same \
         thread could proceed."
    );
    let _ = writeln!(out, "# TYPE namidb_cooperative_yields_total counter");
    let _ = writeln!(
        out,
        "namidb_cooperative_yields_total {}",
        namidb_storage::cancel::cooperative_yields()
    );
    let probes = namidb_storage::equality_sidecar_probe_stats();
    let _ = writeln!(
        out,
        "# HELP namidb_equality_sidecar_probe_early_declined_total Capped equality-index lookups \
         declined as soon as the postings probed so far exceeded the cap, with the remaining \
         probes dropped or never started."
    );
    let _ = writeln!(
        out,
        "# TYPE namidb_equality_sidecar_probe_early_declined_total counter"
    );
    let _ = writeln!(
        out,
        "namidb_equality_sidecar_probe_early_declined_total {}",
        probes.early_declines
    );
    let _ = writeln!(
        out,
        "# HELP namidb_equality_sidecar_probe_fanout_reduced_total Equality-index lookups that \
         kept fewer sidecar probes in flight than NAMIDB_EQUALITY_SIDECAR_PROBE_CONCURRENCY \
         because the process was loaded."
    );
    let _ = writeln!(
        out,
        "# TYPE namidb_equality_sidecar_probe_fanout_reduced_total counter"
    );
    let _ = writeln!(
        out,
        "namidb_equality_sidecar_probe_fanout_reduced_total {}",
        probes.fanout_reduced
    );
    let _ = writeln!(
        out,
        "# HELP namidb_equality_multi_value_lookups_total Capped IN lookups that probed each \
         equality-index file once for all their values."
    );
    let _ = writeln!(
        out,
        "# TYPE namidb_equality_multi_value_lookups_total counter"
    );
    let _ = writeln!(
        out,
        "namidb_equality_multi_value_lookups_total {}",
        probes.multi_value_lookups
    );
}

// 3.6 fcy
/// `CALL { … } IN TRANSACTIONS` and multi-statement request counters.
fn render_fcy(out: &mut String) {
    use std::fmt::Write as _;
    let (statements, batches, rows, failed) = crate::in_transactions::counters();
    let _ = writeln!(
        out,
        "# HELP namidb_in_transactions_statements_total Statements run as CALL {{ … }} IN \
         TRANSACTIONS (batch by batch)."
    );
    let _ = writeln!(
        out,
        "# TYPE namidb_in_transactions_statements_total counter"
    );
    let _ = writeln!(out, "namidb_in_transactions_statements_total {statements}");
    let _ = writeln!(
        out,
        "# HELP namidb_in_transactions_batches_total Batches those statements committed, each \
         its own transaction."
    );
    let _ = writeln!(out, "# TYPE namidb_in_transactions_batches_total counter");
    let _ = writeln!(out, "namidb_in_transactions_batches_total {batches}");
    let _ = writeln!(
        out,
        "# HELP namidb_in_transactions_rows_total Outer rows those committed batches covered."
    );
    let _ = writeln!(out, "# TYPE namidb_in_transactions_rows_total counter");
    let _ = writeln!(out, "namidb_in_transactions_rows_total {rows}");
    let _ = writeln!(
        out,
        "# HELP namidb_in_transactions_stopped_total IN TRANSACTIONS statements that stopped \
         before their last batch (a failed batch, a cancel or the request time limit)."
    );
    let _ = writeln!(out, "# TYPE namidb_in_transactions_stopped_total counter");
    let _ = writeln!(out, "namidb_in_transactions_stopped_total {failed}");
    let (requests, statements, failed) = crate::multi_statement::counters();
    let _ = writeln!(
        out,
        "# HELP namidb_http_multi_statement_requests_total HTTP requests that sent a \
         `statements` list."
    );
    let _ = writeln!(
        out,
        "# TYPE namidb_http_multi_statement_requests_total counter"
    );
    let _ = writeln!(out, "namidb_http_multi_statement_requests_total {requests}");
    let _ = writeln!(
        out,
        "# HELP namidb_http_multi_statement_statements_total Statements those requests ran."
    );
    let _ = writeln!(
        out,
        "# TYPE namidb_http_multi_statement_statements_total counter"
    );
    let _ = writeln!(
        out,
        "namidb_http_multi_statement_statements_total {statements}"
    );
    let _ = writeln!(
        out,
        "# HELP namidb_http_multi_statement_stopped_total Statement lists that stopped at a \
         failing statement (or the request limits) before their end."
    );
    let _ = writeln!(
        out,
        "# TYPE namidb_http_multi_statement_stopped_total counter"
    );
    let _ = writeln!(out, "namidb_http_multi_statement_stopped_total {failed}");
}

// 3.6 ftxt
/// Full-text language analyzers and `algo.nodeSimilarity`.
fn render_ftxt(out: &mut String) {
    use std::fmt::Write as _;
    let _ = writeln!(
        out,
        "# HELP namidb_text_language_analyzer_queries_total Full-text queries parsed with a \
         language (stemming) analyzer."
    );
    let _ = writeln!(
        out,
        "# TYPE namidb_text_language_analyzer_queries_total counter"
    );
    let _ = writeln!(
        out,
        "namidb_text_language_analyzer_queries_total {}",
        namidb_storage::text::language_analyzer_queries()
    );
    // 3.8 Q4: background full-text re-analyses (legacy migration and ALTER).
    #[cfg(feature = "text-index")]
    {
        let _ = writeln!(
            out,
            "# HELP namidb_text_reanalysis_total Full-text index re-analyses (a legacy index \
             migrating to the folded analyzer, or an ALTER FULLTEXT INDEX) started, installed, \
             failed, and failures after which this process stopped trying the index."
        );
        let _ = writeln!(out, "# TYPE namidb_text_reanalysis_total counter");
        for (outcome, count) in crate::maintenance::text_reanalysis_counters() {
            let _ = writeln!(
                out,
                "namidb_text_reanalysis_total{{outcome=\"{outcome}\"}} {count}"
            );
        }
    }
    let (calls, memory_stops) = namidb_query::exec::walker::node_similarity::counters();
    let _ = writeln!(
        out,
        "# HELP namidb_algo_node_similarity_total algo.nodeSimilarity calls, and those stopped \
         by a memory limit."
    );
    let _ = writeln!(out, "# TYPE namidb_algo_node_similarity_total counter");
    let _ = writeln!(
        out,
        "namidb_algo_node_similarity_total{{outcome=\"called\"}} {calls}"
    );
    let _ = writeln!(
        out,
        "namidb_algo_node_similarity_total{{outcome=\"memory_limit\"}} {memory_stops}"
    );
}

/// Load-signal gauges from [`namidb_storage::load`].
fn render_load(out: &mut String) {
    use std::fmt::Write as _;
    let load = namidb_storage::load::snapshot();
    let _ = writeln!(
        out,
        "# HELP namidb_reads_admitted Reads holding a read admission (executing)."
    );
    let _ = writeln!(out, "# TYPE namidb_reads_admitted gauge");
    let _ = writeln!(out, "namidb_reads_admitted {}", load.admitted_reads);
    let _ = writeln!(
        out,
        "# HELP namidb_reads_queued Reads waiting for admission (a concurrency slot, the scan \
         gate or memory headroom)."
    );
    let _ = writeln!(out, "# TYPE namidb_reads_queued gauge");
    let _ = writeln!(out, "namidb_reads_queued {}", load.queued_reads);
    let _ = writeln!(
        out,
        "# HELP namidb_cpu_busy_ratio Smoothed process CPU use as a fraction of the CPUs it may \
         use; absent while unknown."
    );
    let _ = writeln!(out, "# TYPE namidb_cpu_busy_ratio gauge");
    if let Some(ratio) = load.cpu_busy_ratio {
        let _ = writeln!(out, "namidb_cpu_busy_ratio {ratio}");
    }
    let _ = writeln!(
        out,
        "# HELP namidb_load_pressure Load level a newly admitted read sees (1 for the current \
         level); always idle with NAMIDB_LOAD_AWARE=0."
    );
    let _ = writeln!(out, "# TYPE namidb_load_pressure gauge");
    for level in namidb_storage::load::Pressure::ALL {
        let _ = writeln!(
            out,
            "namidb_load_pressure{{level=\"{}\"}} {}",
            level.as_str(),
            u8::from(load.pressure == level)
        );
    }
    let _ = writeln!(
        out,
        "# HELP namidb_load_aware_enabled Whether load-aware read decisions are on \
         (NAMIDB_LOAD_AWARE)."
    );
    let _ = writeln!(out, "# TYPE namidb_load_aware_enabled gauge");
    let _ = writeln!(out, "namidb_load_aware_enabled {}", u8::from(load.enabled));
    render_w7_admission(out);
}

/// 3.8 W7: the admission gate's size, queues, refusals, wait time and the
/// reads that outlived their client or their deadline.
fn render_w7_admission(out: &mut String) {
    use std::fmt::Write as _;
    let (base, extra, owed, max, long) = crate::admission::slot_state();
    let _ = writeln!(
        out,
        "# HELP namidb_read_slots Read slots: base (configured or 2 x CPUs), extra (added by \
         the adaptive controller), owed (being taken back), max (what it may grow to), \
         long_class (permits long statements may hold)."
    );
    let _ = writeln!(out, "# TYPE namidb_read_slots gauge");
    for (kind, value) in [
        ("base", base),
        ("extra", extra),
        ("owed", owed),
        ("max", max),
        ("long_class", long),
    ] {
        let _ = writeln!(out, "namidb_read_slots{{kind=\"{kind}\"}} {value}");
    }
    let (grows, shrinks) = crate::admission::slot_adjustments();
    let _ = writeln!(
        out,
        "# HELP namidb_read_slot_adjustments_total Steps the adaptive read-slot controller took."
    );
    let _ = writeln!(out, "# TYPE namidb_read_slot_adjustments_total counter");
    let _ = writeln!(
        out,
        "namidb_read_slot_adjustments_total{{direction=\"grow\"}} {grows}"
    );
    let _ = writeln!(
        out,
        "namidb_read_slot_adjustments_total{{direction=\"shrink\"}} {shrinks}"
    );
    let (slots, long_q, scan_q, lane_q) = crate::admission::queue_depths();
    let _ = writeln!(
        out,
        "# HELP namidb_read_queue_depth Reads waiting, by gate: read_slots, long (the long-read \
         class), scan, lane (point/short lanes and namespace gates)."
    );
    let _ = writeln!(out, "# TYPE namidb_read_queue_depth gauge");
    for (gate, value) in [
        ("read_slots", slots),
        ("long", long_q),
        ("scan", scan_q),
        ("lane", lane_q),
    ] {
        let _ = writeln!(out, "namidb_read_queue_depth{{gate=\"{gate}\"}} {value}");
    }
    let (samples, rate) = crate::admission::drain_view();
    let _ = writeln!(
        out,
        "# HELP namidb_read_drain_per_second Reads per second the read gate drained while \
         saturated, over the last 10 s (absent while unknown); samples is the completions it \
         is computed from."
    );
    let _ = writeln!(out, "# TYPE namidb_read_drain_per_second gauge");
    if let Some(rate) = rate {
        let _ = writeln!(out, "namidb_read_drain_per_second {rate:.1}");
    }
    let _ = writeln!(out, "# TYPE namidb_read_drain_samples gauge");
    let _ = writeln!(out, "namidb_read_drain_samples {samples}");
    let _ = writeln!(
        out,
        "# HELP namidb_read_admission_refusals_total Reads refused at admission, by gate and \
         reason (window: waited the whole window; expected_wait / queue_full: refused before \
         waiting; live_memory: live memory stayed at its bound)."
    );
    let _ = writeln!(out, "# TYPE namidb_read_admission_refusals_total counter");
    for (gate, reason, count) in crate::admission::refusals() {
        let _ = writeln!(
            out,
            "namidb_read_admission_refusals_total{{gate=\"{gate}\",reason=\"{reason}\"}} {count}"
        );
    }
    let (buckets, sum) = crate::admission::wait_histogram();
    let _ = writeln!(
        out,
        "# HELP namidb_read_admission_wait_seconds Time admitted reads waited for admission."
    );
    let _ = writeln!(out, "# TYPE namidb_read_admission_wait_seconds histogram");
    let mut cumulative = 0u64;
    for (i, bound) in crate::admission::WAIT_BUCKETS.iter().enumerate() {
        cumulative += buckets[i];
        let _ = writeln!(
            out,
            "namidb_read_admission_wait_seconds_bucket{{le=\"{bound}\"}} {cumulative}"
        );
    }
    cumulative += buckets[crate::admission::WAIT_BUCKETS.len()];
    let _ = writeln!(
        out,
        "namidb_read_admission_wait_seconds_bucket{{le=\"+Inf\"}} {cumulative}"
    );
    let _ = writeln!(out, "namidb_read_admission_wait_seconds_sum {sum}");
    let _ = writeln!(out, "namidb_read_admission_wait_seconds_count {cumulative}");
    let _ = writeln!(
        out,
        "# HELP namidb_reads_abandoned_total Reads whose client went away (or whose request \
         timed out) while they were queued for admission or running."
    );
    let _ = writeln!(out, "# TYPE namidb_reads_abandoned_total counter");
    let _ = writeln!(
        out,
        "namidb_reads_abandoned_total{{stage=\"queued\"}} {}",
        crate::admission::abandoned_queued()
    );
    let _ = writeln!(
        out,
        "namidb_reads_abandoned_total{{stage=\"running\"}} {}",
        crate::isolate::abandoned_running_total()
    );
    let _ = writeln!(
        out,
        "# HELP namidb_reads_abandoned_running Reads still running whose client is gone."
    );
    let _ = writeln!(out, "# TYPE namidb_reads_abandoned_running gauge");
    let _ = writeln!(
        out,
        "namidb_reads_abandoned_running {}",
        crate::isolate::abandoned_running_now()
    );
    let _ = writeln!(
        out,
        "# HELP namidb_reads_overrun_total Reads found still running at twice their time limit \
         (logged once each)."
    );
    let _ = writeln!(out, "# TYPE namidb_reads_overrun_total counter");
    let _ = writeln!(
        out,
        "namidb_reads_overrun_total {}",
        crate::isolate::overruns_total()
    );
    let _ = writeln!(
        out,
        "# HELP namidb_reads_isolated Reads running on blocking threads now."
    );
    let _ = writeln!(out, "# TYPE namidb_reads_isolated gauge");
    let _ = writeln!(
        out,
        "namidb_reads_isolated {}",
        crate::isolate::running_isolated_reads()
    );
    let (live, limit, over) = crate::admission::live_memory();
    let _ = writeln!(
        out,
        "# HELP namidb_read_live_memory_bytes Resident memory outside the caches (live), the \
         bound at which new reads wait, and whether it is reached (sampled every second)."
    );
    let _ = writeln!(out, "# TYPE namidb_read_live_memory_bytes gauge");
    let _ = writeln!(out, "namidb_read_live_memory_bytes{{kind=\"live\"}} {live}");
    let _ = writeln!(
        out,
        "namidb_read_live_memory_bytes{{kind=\"limit\"}} {limit}"
    );
    let _ = writeln!(out, "# TYPE namidb_read_live_memory_over gauge");
    let _ = writeln!(out, "namidb_read_live_memory_over {}", u8::from(over));
    let _ = writeln!(out, "# TYPE namidb_read_live_memory_waits_total counter");
    let _ = writeln!(
        out,
        "namidb_read_live_memory_waits_total {}",
        crate::admission::live_memory_waits()
    );
}

// 3.6 o: namespace open phases, pointer resolve routes and writer claims.

/// One phase of a namespace open (see `namidb_storage::ingest::OpenReport`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NamespaceOpenPhase {
    /// Until the current manifest pointer was known.
    Resolve,
    /// Manifest body read.
    Body,
    /// Manifest body decode.
    Parse,
    /// Memtable snapshot read and WAL replay.
    Recover,
    /// Writer claim (format check, claim commit).
    Claim,
    /// WAL directory LIST after the claim.
    WalList,
    /// Open start until the namespace serves reads.
    Ready,
    /// Open start until the writer claim landed.
    Total,
}

impl NamespaceOpenPhase {
    pub const ALL: [NamespaceOpenPhase; 8] = [
        NamespaceOpenPhase::Resolve,
        NamespaceOpenPhase::Body,
        NamespaceOpenPhase::Parse,
        NamespaceOpenPhase::Recover,
        NamespaceOpenPhase::Claim,
        NamespaceOpenPhase::WalList,
        NamespaceOpenPhase::Ready,
        NamespaceOpenPhase::Total,
    ];

    pub fn as_str(self) -> &'static str {
        match self {
            NamespaceOpenPhase::Resolve => "resolve",
            NamespaceOpenPhase::Body => "body",
            NamespaceOpenPhase::Parse => "parse",
            NamespaceOpenPhase::Recover => "recover",
            NamespaceOpenPhase::Claim => "claim",
            NamespaceOpenPhase::WalList => "wal_list",
            NamespaceOpenPhase::Ready => "ready",
            NamespaceOpenPhase::Total => "total",
        }
    }
}

/// How a writer claim ran.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NamespaceClaimOutcome {
    /// Claimed inside the open, before the namespace served anything.
    Inline,
    /// Claimed in the background after the namespace started serving reads.
    Deferred,
    /// A background claim that failed; the namespace incarnation was retired.
    Failed,
    /// A background claim skipped because the namespace was evicted first.
    Skipped,
}

impl NamespaceClaimOutcome {
    pub const ALL: [NamespaceClaimOutcome; 4] = [
        NamespaceClaimOutcome::Inline,
        NamespaceClaimOutcome::Deferred,
        NamespaceClaimOutcome::Failed,
        NamespaceClaimOutcome::Skipped,
    ];

    pub fn as_str(self) -> &'static str {
        match self {
            NamespaceClaimOutcome::Inline => "inline",
            NamespaceClaimOutcome::Deferred => "deferred",
            NamespaceClaimOutcome::Failed => "failed",
            NamespaceClaimOutcome::Skipped => "skipped",
        }
    }
}

struct NamespaceOpenMetrics {
    phases: [Histogram; NamespaceOpenPhase::ALL.len()],
    claims: [AtomicU64; NamespaceClaimOutcome::ALL.len()],
}

static NAMESPACE_OPEN: std::sync::LazyLock<NamespaceOpenMetrics> =
    std::sync::LazyLock::new(|| NamespaceOpenMetrics {
        phases: std::array::from_fn(|_| Histogram::new()),
        claims: std::array::from_fn(|_| AtomicU64::new(0)),
    });

/// Record one namespace open phase (process-wide).
pub fn observe_namespace_open(phase: NamespaceOpenPhase, elapsed: Duration) {
    NAMESPACE_OPEN.phases[phase as usize].observe(elapsed);
}

/// Count one writer claim by outcome (process-wide).
pub fn count_namespace_claim(outcome: NamespaceClaimOutcome) {
    NAMESPACE_OPEN.claims[outcome as usize].fetch_add(1, Ordering::Relaxed);
}

/// Count of claims with `outcome` so far (tests and diagnostics).
pub fn namespace_claims(outcome: NamespaceClaimOutcome) -> u64 {
    NAMESPACE_OPEN.claims[outcome as usize].load(Ordering::Relaxed)
}

fn render_namespace_open(out: &mut String) {
    use std::fmt::Write as _;
    let _ = writeln!(
        out,
        "# HELP namidb_namespace_open_seconds Namespace open wall-clock by phase (ready: until \
         reads are served; total: until the writer claim landed)."
    );
    let _ = writeln!(out, "# TYPE namidb_namespace_open_seconds histogram");
    for phase in NamespaceOpenPhase::ALL {
        NAMESPACE_OPEN.phases[phase as usize].render_into(
            out,
            "namidb_namespace_open_seconds",
            &format!("phase=\"{}\"", phase.as_str()),
        );
    }
    let _ = writeln!(
        out,
        "# HELP namidb_manifest_pointer_resolves_total Manifest loads by how the current pointer \
         was found (a fallback also counts as list)."
    );
    let _ = writeln!(out, "# TYPE namidb_manifest_pointer_resolves_total counter");
    for (route, count) in namidb_storage::manifest::pointer_resolve_counts() {
        let _ = writeln!(
            out,
            "namidb_manifest_pointer_resolves_total{{route=\"{}\"}} {count}",
            route.as_str()
        );
    }
    let _ = writeln!(
        out,
        "# HELP namidb_namespace_claims_total Writer claims of opened namespaces by outcome."
    );
    let _ = writeln!(out, "# TYPE namidb_namespace_claims_total counter");
    for outcome in NamespaceClaimOutcome::ALL {
        let _ = writeln!(
            out,
            "namidb_namespace_claims_total{{outcome=\"{}\"}} {}",
            outcome.as_str(),
            NAMESPACE_OPEN.claims[outcome as usize].load(Ordering::Relaxed)
        );
    }
}

/// Record every phase of a finished open (see
/// `namidb_storage::ingest::OpenReport`). Phases an open did not run (no
/// claim on a bootstrap, no recovery replayed inline) are recorded only when
/// they took time, so their histograms count real work.
pub fn observe_open_report(report: &namidb_storage::ingest::OpenReport) {
    let phases = [
        (NamespaceOpenPhase::Resolve, report.resolve),
        (NamespaceOpenPhase::Body, report.body),
        (NamespaceOpenPhase::Parse, report.parse),
        (NamespaceOpenPhase::Recover, report.recover),
        (NamespaceOpenPhase::Claim, report.claim),
        (NamespaceOpenPhase::WalList, report.wal_list),
    ];
    for (phase, elapsed) in phases {
        if !elapsed.is_zero() {
            observe_namespace_open(phase, elapsed);
        }
    }
}

/// Range-cache device tier and object-store gauges from
/// [`namidb_storage::range_cache`]. Like the other range-cache families, a
/// scrape never initializes the cache.
fn render_storage_tier(out: &mut String) {
    use std::fmt::Write as _;
    let device = namidb_storage::range_cache::shared_range_cache_snapshot()
        .unwrap_or_default()
        .device;
    let _ = writeln!(
        out,
        "# HELP namidb_range_cache_nvme_eligible_bytes_total Bytes handed to the NVMe tier for \
         writing (read-through misses and inserts of device-sized entries); compare with \
         namidb_range_cache_nvme_io_bytes_total{{operation=\"write\"}}."
    );
    let _ = writeln!(
        out,
        "# TYPE namidb_range_cache_nvme_eligible_bytes_total counter"
    );
    let _ = writeln!(
        out,
        "namidb_range_cache_nvme_eligible_bytes_total {}",
        device.disk_eligible_bytes
    );
    let _ = writeln!(
        out,
        "# HELP namidb_range_cache_memory_first_hits_total RAM hits of device-sized entries \
         served without re-enqueueing them for the NVMe tier."
    );
    let _ = writeln!(
        out,
        "# TYPE namidb_range_cache_memory_first_hits_total counter"
    );
    let _ = writeln!(
        out,
        "namidb_range_cache_memory_first_hits_total {}",
        device.memory_first_hits
    );
    let _ = writeln!(
        out,
        "# HELP namidb_range_cache_nvme_disk_only_inserts_total Entries written to the NVMe tier \
         without a RAM copy (warm-up spans)."
    );
    let _ = writeln!(
        out,
        "# TYPE namidb_range_cache_nvme_disk_only_inserts_total counter"
    );
    let _ = writeln!(
        out,
        "namidb_range_cache_nvme_disk_only_inserts_total {}",
        device.disk_only_inserts
    );
    let _ = writeln!(
        out,
        "# HELP namidb_range_cache_nvme_small_read_spans_total Small reads (below the NVMe tier's \
         smallest entry) backed by a device span: served from the device (hit) or by one GET of \
         the span (fetch); NAMIDB_NVME_CACHE_SMALL_READ_SPANS."
    );
    let _ = writeln!(
        out,
        "# TYPE namidb_range_cache_nvme_small_read_spans_total counter"
    );
    let _ = writeln!(
        out,
        "namidb_range_cache_nvme_small_read_spans_total{{outcome=\"hit\"}} {}",
        device.small_read_span_hits
    );
    let _ = writeln!(
        out,
        "namidb_range_cache_nvme_small_read_spans_total{{outcome=\"fetch\"}} {}",
        device.small_read_span_fetches
    );
    let _ = writeln!(
        out,
        "# HELP namidb_range_cache_extent_lookups_total Device extents looked up for small reads \
         that missed RAM (posting blocks, vector re-rank pages, index pages, exact records): found \
         on the device (hit) or not (miss); NAMIDB_NVME_CACHE_SMALL_ENTRY_EXTENTS."
    );
    let _ = writeln!(
        out,
        "# TYPE namidb_range_cache_extent_lookups_total counter"
    );
    let _ = writeln!(
        out,
        "namidb_range_cache_extent_lookups_total{{outcome=\"hit\"}} {}",
        device.extent_hits
    );
    let _ = writeln!(
        out,
        "namidb_range_cache_extent_lookups_total{{outcome=\"miss\"}} {}",
        device.extent_misses
    );
    let _ = writeln!(
        out,
        "# HELP namidb_range_cache_nvme_direct_io Whether the NVMe tier's device bypasses the page \
         cache (NAMIDB_NVME_CACHE_DIRECT_IO); 0 without a device."
    );
    let _ = writeln!(out, "# TYPE namidb_range_cache_nvme_direct_io gauge");
    let _ = writeln!(
        out,
        "namidb_range_cache_nvme_direct_io {}",
        u8::from(device.direct_io)
    );
    let _ = writeln!(
        out,
        "# HELP namidb_range_cache_nvme_degraded Whether the range cache could not open as \
         configured (an unusable NVMe directory or an invalid configuration) and serves from \
         RAM only."
    );
    let _ = writeln!(out, "# TYPE namidb_range_cache_nvme_degraded gauge");
    let _ = writeln!(
        out,
        "namidb_range_cache_nvme_degraded {}",
        u8::from(namidb_storage::range_cache::shared_range_cache_degraded())
    );
    use namidb_storage::range_cache::{object_store_read_totals, ObjectReadKind};
    let reads = [
        ("body", object_store_read_totals(ObjectReadKind::Body)),
        ("range", object_store_read_totals(ObjectReadKind::Range)),
    ];
    let _ = writeln!(
        out,
        "# HELP namidb_object_store_read_bytes_total Object-store read payload bytes: whole SST \
         bodies (RAM SST cache only) and pinned ranges (range cache misses)."
    );
    let _ = writeln!(out, "# TYPE namidb_object_store_read_bytes_total counter");
    for (path, (_, bytes)) in reads {
        let _ = writeln!(
            out,
            "namidb_object_store_read_bytes_total{{path=\"{path}\"}} {bytes}"
        );
    }
    let _ = writeln!(
        out,
        "# HELP namidb_object_store_reads_total Object-store reads by what they fetched."
    );
    let _ = writeln!(out, "# TYPE namidb_object_store_reads_total counter");
    for (path, (requests, _)) in reads {
        let _ = writeln!(
            out,
            "namidb_object_store_reads_total{{path=\"{path}\"}} {requests}"
        );
    }
    let (page_cache_reads, io_thread_reads) = namidb_storage::local::ranged_read_counts();
    let _ = writeln!(
        out,
        "# HELP namidb_local_file_reads_total Ranged reads of a local-file store by where they ran: \
         answered from the page cache on the reading thread, or sent to the I/O threads (Linux)."
    );
    let _ = writeln!(out, "# TYPE namidb_local_file_reads_total counter");
    let _ = writeln!(
        out,
        "namidb_local_file_reads_total{{path=\"page_cache\"}} {page_cache_reads}"
    );
    let _ = writeln!(
        out,
        "namidb_local_file_reads_total{{path=\"io_thread\"}} {io_thread_reads}"
    );
    use namidb_storage::store_limit::{store_class_stats, StoreClass};
    let classes = StoreClass::ALL.map(|class| (class.as_str(), store_class_stats(class)));
    type Family = (
        &'static str,
        &'static str,
        &'static str,
        fn(&namidb_storage::store_limit::StoreClassStats) -> String,
    );
    let families: [Family; 7] = [
        (
            "namidb_store_limit",
            "gauge",
            "Cap on concurrent object-store requests by class (0: unbounded).",
            |s| s.limit.to_string(),
        ),
        (
            "namidb_store_inflight",
            "gauge",
            "Object-store requests holding a slot (a GET until its body is read).",
            |s| s.inflight.to_string(),
        ),
        (
            "namidb_store_requests_total",
            "counter",
            "Object-store requests through the limiter by class.",
            |s| s.requests.to_string(),
        ),
        (
            "namidb_store_bypassed_total",
            "counter",
            "Small single-shot object-store puts (commits, manifests) that skipped the slots.",
            |s| s.bypassed.to_string(),
        ),
        (
            "namidb_store_waits_total",
            "counter",
            "Object-store requests that waited for a slot.",
            |s| s.waits.to_string(),
        ),
        (
            "namidb_store_wait_seconds_total",
            "counter",
            "Time object-store requests spent waiting for a slot.",
            |s| format!("{:.6}", s.wait_nanos as f64 / 1e9),
        ),
        (
            "namidb_store_wait_interrupted_total",
            "counter",
            "Waits for a slot ended by the statement's deadline or cancel.",
            |s| s.interrupted.to_string(),
        ),
    ];
    for (name, kind, help, value) in families {
        let _ = writeln!(out, "# HELP {name} {help}");
        let _ = writeln!(out, "# TYPE {name} {kind}");
        for (class, stats) in &classes {
            let _ = writeln!(out, "{name}{{class=\"{class}\"}} {}", value(stats));
        }
    }
}

/// RAII guard returned by [`Metrics::track_in_flight`]; decrements the
/// in-flight gauge on drop.
/// One in-flight query visible to operators: registered when a statement
/// enters a serving path, deregistered by RAII when it finishes (guard drop
/// is airtight through panic and early return). The cancel flag is the
/// operator's handle into the executor's cooperative probe sites.
struct QueryEntry {
    protocol: Protocol,
    namespace: String,
    /// The start of the statement text, as sent; sanitized when listed
    /// (3.8: not on every statement's way in).
    statement: Box<str>,
    /// The text went on past `statement`.
    cut: bool,
    started: Instant,
    cancel: Arc<std::sync::atomic::AtomicBool>,
    /// 3.8 W7: the handler is gone but the read still runs.
    abandoned: bool,
}

impl QueryEntry {
    /// The statement as `GET /v0/admin/queries` shows it.
    fn listed_statement(&self) -> String {
        let mut shown = sanitize_query(&self.statement);
        if self.cut && !shown.ends_with("...") {
            shown.push_str("...");
        }
        shown
    }
}

/// Shards of the in-flight query registry (3.8): every statement registers
/// and deregisters itself, so one map behind one lock was a point every
/// concurrent statement met twice.
const QUERY_REGISTRY_SHARDS: usize = 16;

/// Statement bytes an entry keeps: enough for the [`sanitize_query`] limit
/// after whitespace collapses (in all but pathological texts).
const REGISTERED_STATEMENT_BYTES: usize = 4 * 300;

/// The first `max` bytes of `text`, cut at a character boundary.
fn text_prefix(text: &str, max: usize) -> &str {
    if text.len() <= max {
        return text;
    }
    let mut end = max;
    while !text.is_char_boundary(end) {
        end -= 1;
    }
    &text[..end]
}

/// A listed in-flight query, as served by `GET /v0/admin/queries`.
#[derive(Debug, Clone, serde::Serialize)]
pub struct QueryInfo {
    pub id: u64,
    pub protocol: &'static str,
    pub namespace: String,
    pub statement: String,
    pub elapsed_ms: u64,
    /// 3.8 W7: its client or handler is gone and the read has not stopped
    /// yet (it has no cooperative check where it is).
    pub abandoned: bool,
}

/// Registry of in-flight queries (field report 3, item 56). Lives on
/// [`Metrics`] because every serving path already holds it; statement text
/// is operator-visible, so the routes exposing this sit behind auth and the
/// write-role gate.
#[derive(Default)]
pub struct QueryRegistry {
    next_id: AtomicU64,
    shards: [std::sync::Mutex<std::collections::HashMap<u64, QueryEntry>>; QUERY_REGISTRY_SHARDS],
}

impl std::fmt::Debug for QueryRegistry {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("QueryRegistry").finish_non_exhaustive()
    }
}

impl QueryRegistry {
    fn shard(
        &self,
        id: u64,
    ) -> std::sync::MutexGuard<'_, std::collections::HashMap<u64, QueryEntry>> {
        self.shards[(id % QUERY_REGISTRY_SHARDS as u64) as usize]
            .lock()
            .expect("query registry lock")
    }

    /// Register one query; the returned guard deregisters on Drop and
    /// carries the cancel flag to scope over the execution.
    pub fn register(
        self: &Arc<Self>,
        protocol: Protocol,
        namespace: &str,
        statement: &str,
    ) -> RegisteredQuery {
        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        let cancel = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let entry = QueryEntry {
            protocol,
            namespace: namespace.to_string(),
            statement: text_prefix(statement, REGISTERED_STATEMENT_BYTES).into(),
            cut: statement.len() > REGISTERED_STATEMENT_BYTES,
            started: Instant::now(),
            cancel: Arc::clone(&cancel),
            abandoned: false,
        };
        self.shard(id).insert(id, entry);
        RegisteredQuery {
            keeper: Arc::new(EntryKeeper {
                registry: Arc::clone(self),
                id,
            }),
            trace: namidb_storage::op_timing::register_statement(&cancel),
            cancel,
            foreground: Arc::new(namidb_storage::background::Foreground::new()),
        }
    }

    /// How many statements were registered so far (the memory guard's idle
    /// purge treats a change between two of its ticks as activity).
    pub fn started_total(&self) -> u64 {
        self.next_id.load(Ordering::Relaxed)
    }

    /// 3.8 W9: how many statements are registered now (the memory guard
    /// purges idle threads only when this is zero).
    pub fn running_count(&self) -> usize {
        self.shards
            .iter()
            .map(|shard| {
                shard
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .len()
            })
            .sum()
    }

    /// Snapshot of in-flight queries, longest-running first. `None` lists
    /// every namespace (the single-tenant admin surface); `Some(ns)` scopes
    /// the view to one tenant so a namespace-scoped token can never read
    /// another tenant's statements.
    pub fn list(&self, namespace: Option<&str>) -> Vec<QueryInfo> {
        let mut out: Vec<QueryInfo> = Vec::new();
        for shard in &self.shards {
            let entries = shard.lock().expect("query registry lock");
            out.extend(
                entries
                    .iter()
                    .filter(|(_, e)| namespace.is_none_or(|ns| e.namespace == ns))
                    .map(|(id, e)| QueryInfo {
                        id: *id,
                        protocol: match e.protocol {
                            Protocol::Http => "http",
                            Protocol::Bolt => "bolt",
                        },
                        namespace: e.namespace.clone(),
                        statement: e.listed_statement(),
                        elapsed_ms: e.started.elapsed().as_millis() as u64,
                        abandoned: e.abandoned,
                    }),
            );
        }
        out.sort_by_key(|q| std::cmp::Reverse(q.elapsed_ms));
        out
    }

    /// Flip a query's cancel flag. `false` = unknown id (already finished
    /// or never existed) — cancel is NOT retroactive and cannot cross into
    /// another query by construction: the flag lives on the entry's own Arc
    /// and the entry leaves the map when the query completes.
    pub fn cancel(&self, id: u64, namespace: Option<&str>) -> bool {
        let entries = self.shard(id);
        match entries
            .get(&id)
            .filter(|e| namespace.is_none_or(|ns| e.namespace == ns))
        {
            Some(entry) => {
                entry
                    .cancel
                    .store(true, std::sync::atomic::Ordering::Relaxed);
                true
            }
            None => false,
        }
    }
}

/// RAII registration: deregisters on Drop; exposes the cancel flag for the
/// execution scope.
pub struct RegisteredQuery {
    /// 3.8 W7: the entry lives as long as this and every isolated read that
    /// took a share of it ([`RegisteredQuery::scope`]).
    keeper: Arc<EntryKeeper>,
    cancel: Arc<std::sync::atomic::AtomicBool>,
    /// 3.8 W1: the statement's write phases and search rounds, recorded
    /// under its cancel flag.
    trace: namidb_storage::op_timing::TraceGuard,
    /// Background builds yield while a statement runs. Shared with the
    /// tasks spawned on the statement's behalf (a shielded write section),
    /// which keep it counted while they run, and cancelled while the
    /// statement waits on write admission (`Parked`).
    foreground: Arc<namidb_storage::background::Foreground>,
}

impl RegisteredQuery {
    pub fn cancel_flag(&self) -> Arc<std::sync::atomic::AtomicBool> {
        Arc::clone(&self.cancel)
    }

    /// 3.8 W1: the statement's trace, readable after the registration ends.
    pub fn trace(&self) -> Arc<namidb_storage::op_timing::StatementTrace> {
        self.trace.shared()
    }
}

impl RegisteredQuery {
    /// 3.8 W7: run `fut` with this registration as the current one, so an
    /// isolated read it starts keeps the entry listed until it has stopped.
    ///
    /// The statement's foreground count is in scope too
    /// ([`namidb_storage::background::with_statement`]): a write-admission
    /// wait of this statement cancels its count and nobody else's.
    pub async fn scope<F: std::future::Future>(&self, fut: F) -> F::Output {
        CURRENT_ENTRY
            .scope(
                Arc::clone(&self.keeper),
                namidb_storage::background::with_statement(Arc::clone(&self.foreground), fut),
            )
            .await
    }
}

impl Drop for RegisteredQuery {
    fn drop(&mut self) {
        // An isolated read still holds a share: the statement stays listed,
        // marked abandoned, until that read ends.
        if Arc::strong_count(&self.keeper) > 1 {
            if let Some(entry) = self
                .keeper
                .registry
                .shard(self.keeper.id)
                .get_mut(&self.keeper.id)
            {
                entry.abandoned = true;
            }
        }
    }
}

/// 3.8 W7: removes a query's registry entry when the last share is
/// dropped (the handler's, then any isolated read's).
pub struct EntryKeeper {
    registry: Arc<QueryRegistry>,
    id: u64,
}

impl EntryKeeper {
    /// The listed statement text.
    pub fn statement(&self) -> Option<String> {
        self.registry
            .shard(self.id)
            .get(&self.id)
            .map(QueryEntry::listed_statement)
    }
}

impl Drop for EntryKeeper {
    fn drop(&mut self) {
        self.registry.shard(self.id).remove(&self.id);
    }
}

tokio::task_local! {
    static CURRENT_ENTRY: Arc<EntryKeeper>;
}

/// 3.8 W7: a share of the current request's registry entry, if any.
pub fn current_entry_keeper() -> Option<Arc<EntryKeeper>> {
    CURRENT_ENTRY.try_with(Arc::clone).ok()
}

/// 3.8 W1: see [`Metrics::writer_hold`].
pub struct WriterHold<'m> {
    metrics: &'m Metrics,
    kind: WriterLockKind,
    started: Instant,
}

impl Drop for WriterHold<'_> {
    fn drop(&mut self) {
        self.metrics
            .observe_writer_hold(self.kind, self.started.elapsed());
    }
}

pub struct InFlightGuard(Arc<Metrics>);

impl Drop for InFlightGuard {
    fn drop(&mut self) {
        self.0.in_flight.fetch_sub(1, Ordering::Relaxed);
    }
}

/// Collapse whitespace and cap a query string so the slow-query log stays one
/// readable line. Parameters are never included; only the statement text is.
fn sanitize_query(query: &str) -> String {
    const MAX: usize = 300;
    let collapsed = query.split_whitespace().collect::<Vec<_>>().join(" ");
    if collapsed.len() <= MAX {
        return collapsed;
    }
    let mut end = MAX;
    while !collapsed.is_char_boundary(end) {
        end -= 1;
    }
    format!("{}...", &collapsed[..end])
}

// 3.6 t1
/// Text/vector query-path counters from
/// [`namidb_storage::search_query_telemetry`].
fn render_search_query(out: &mut String) {
    use namidb_storage::search_query_telemetry::{
        self as t, EarlyLimitRoute, HydrateMode, UnboundedFilterRoute,
    };
    use std::fmt::Write as _;
    let snap = t::snapshot();
    let _ = writeln!(
        out,
        "# HELP namidb_search_early_result_limit_total Unbounded searches refused before \
         ranking finished because the result provably exceeds the result cap, by proof."
    );
    let _ = writeln!(out, "# TYPE namidb_search_early_result_limit_total counter");
    for route in EarlyLimitRoute::ALL {
        let _ = writeln!(
            out,
            "namidb_search_early_result_limit_total{{route=\"{}\"}} {}",
            route.as_str(),
            snap.early_limit(route)
        );
    }
    let _ = writeln!(
        out,
        "# HELP namidb_search_limit_hint_total search.bm25 calls whose ranking a LIMIT bounded."
    );
    let _ = writeln!(out, "# TYPE namidb_search_limit_hint_total counter");
    let _ = writeln!(
        out,
        "namidb_search_limit_hint_total {}",
        snap.limit_hint_applied
    );
    let _ = writeln!(
        out,
        "# HELP namidb_search_hydrate_total Search procedure node bindings by hydration mode."
    );
    let _ = writeln!(out, "# TYPE namidb_search_hydrate_total counter");
    for mode in HydrateMode::ALL {
        let _ = writeln!(
            out,
            "namidb_search_hydrate_total{{mode=\"{}\"}} {}",
            mode.as_str(),
            snap.hydrate_calls(mode)
        );
    }
    let _ = writeln!(
        out,
        "# HELP namidb_search_hydrate_rows_total Ranked hits bound by search procedures, by \
         hydration mode."
    );
    let _ = writeln!(out, "# TYPE namidb_search_hydrate_rows_total counter");
    for mode in HydrateMode::ALL {
        let _ = writeln!(
            out,
            "namidb_search_hydrate_rows_total{{mode=\"{}\"}} {}",
            mode.as_str(),
            snap.hydrate_rows(mode)
        );
    }
    let _ = writeln!(
        out,
        "# HELP namidb_search_unbounded_filter_total Unbounded filtered search.bm25 calls, by \
         route."
    );
    let _ = writeln!(out, "# TYPE namidb_search_unbounded_filter_total counter");
    for route in UnboundedFilterRoute::ALL {
        let _ = writeln!(
            out,
            "namidb_search_unbounded_filter_total{{route=\"{}\"}} {}",
            route.as_str(),
            snap.unbounded_filter(route)
        );
    }
}

#[cfg(test)]
mod search_query_tests {
    #[test]
    fn search_query_counters_are_exported() {
        let mut out = String::new();
        super::render_search_query(&mut out);
        for line in [
            "namidb_search_early_result_limit_total{route=\"index_df\"} ",
            "namidb_search_early_result_limit_total{route=\"scan_overflow\"} ",
            "namidb_search_limit_hint_total ",
            "namidb_search_hydrate_total{mode=\"column\"} ",
            "namidb_search_hydrate_rows_total{mode=\"point\"} ",
            "namidb_search_unbounded_filter_total{route=\"membership\"} ",
            "namidb_search_unbounded_filter_total{route=\"scan\"} ",
        ] {
            assert!(out.contains(line), "{line} missing from\n{out}");
        }
    }
}

/// 3.7: capacity, residency and counters of every registered cache tier
/// ([`namidb_storage::cache_tiers`]), and the projected-read tier by part.
fn render_cache_tiers(out: &mut String, tiers: &[namidb_storage::CacheTierStats]) {
    use std::fmt::Write as _;
    let _ = writeln!(
        out,
        "# HELP namidb_cache_tier_capacity_bytes Byte ceiling each cache tier enforces \
         (budget=\"cache_max\": part of NAMIDB_CACHE_MAX_BYTES; budget=\"own\": a budget of its own)."
    );
    let _ = writeln!(out, "# TYPE namidb_cache_tier_capacity_bytes gauge");
    for tier in tiers {
        let _ = writeln!(
            out,
            "namidb_cache_tier_capacity_bytes{{tier=\"{}\",budget=\"{}\"}} {}",
            tier.name,
            tier.budget.as_str(),
            tier.capacity_bytes
        );
    }
    let _ = writeln!(
        out,
        "# HELP namidb_cache_tier_resident_bytes Bytes each cache tier holds now, as charged \
         against its ceiling. The budget=\"cache_max\" tiers add up to namidb_cache_resident_bytes."
    );
    let _ = writeln!(out, "# TYPE namidb_cache_tier_resident_bytes gauge");
    for tier in tiers {
        let _ = writeln!(
            out,
            "namidb_cache_tier_resident_bytes{{tier=\"{}\",budget=\"{}\"}} {}",
            tier.name,
            tier.budget.as_str(),
            tier.resident_bytes
        );
    }
    let _ = writeln!(
        out,
        "# HELP namidb_cache_tier_lookups_total Cache tier lookups answered (hit) or not (miss), \
         for the tiers that count both."
    );
    let _ = writeln!(out, "# TYPE namidb_cache_tier_lookups_total counter");
    for tier in tiers {
        if let (Some(hits), Some(misses)) = (tier.hits, tier.misses) {
            let _ = writeln!(
                out,
                "namidb_cache_tier_lookups_total{{tier=\"{}\",result=\"hit\"}} {hits}",
                tier.name
            );
            let _ = writeln!(
                out,
                "namidb_cache_tier_lookups_total{{tier=\"{}\",result=\"miss\"}} {misses}",
                tier.name
            );
        }
    }
    let _ = writeln!(
        out,
        "# HELP namidb_cache_tier_evictions_total Entries a cache tier evicted to stay within its \
         ceiling, for the tiers that count them."
    );
    let _ = writeln!(out, "# TYPE namidb_cache_tier_evictions_total counter");
    for tier in tiers {
        if let Some(evictions) = tier.evictions {
            let _ = writeln!(
                out,
                "namidb_cache_tier_evictions_total{{tier=\"{}\"}} {evictions}",
                tier.name
            );
        }
    }
    let _ = writeln!(
        out,
        "# HELP namidb_cache_tier_oversize_rejections_total Entries a cache tier refused because \
         one entry is larger than the tier admits, for the tiers that count them."
    );
    let _ = writeln!(
        out,
        "# TYPE namidb_cache_tier_oversize_rejections_total counter"
    );
    for tier in tiers {
        if let Some(rejections) = tier.oversize_rejections {
            let _ = writeln!(
                out,
                "namidb_cache_tier_oversize_rejections_total{{tier=\"{}\"}} {rejections}",
                tier.name
            );
        }
    }
    // 3.8: the working floors of the proportional tiers, and which enabled
    // tier an explicit budget left below its floor.
    let floors = namidb_storage::shared_cache_capacities().tier_floors();
    let _ = writeln!(
        out,
        "# HELP namidb_cache_tier_floor_bytes Working floor of a cache tier: the proportional \
         split never assigns it less."
    );
    let _ = writeln!(out, "# TYPE namidb_cache_tier_floor_bytes gauge");
    for floor in &floors {
        let _ = writeln!(
            out,
            "namidb_cache_tier_floor_bytes{{tier=\"{}\"}} {}",
            floor.tier, floor.floor_bytes
        );
    }
    let _ = writeln!(
        out,
        "# HELP namidb_cache_tier_below_floor 1 when an explicit budget leaves an enabled cache \
         tier below its working floor."
    );
    let _ = writeln!(out, "# TYPE namidb_cache_tier_below_floor gauge");
    for floor in &floors {
        let _ = writeln!(
            out,
            "namidb_cache_tier_below_floor{{tier=\"{}\"}} {}",
            floor.tier,
            u8::from(floor.is_below())
        );
    }
    let _ = writeln!(
        out,
        "# HELP namidb_cache_tier_part_resident_bytes The projected-read tier's resident bytes by \
         part; the parts add up to the tier."
    );
    let _ = writeln!(out, "# TYPE namidb_cache_tier_part_resident_bytes gauge");
    for (part, bytes) in namidb_storage::read::PROJECTED_READ_CACHE_PARTS
        .iter()
        .zip(namidb_storage::read::projected_read_cache_parts())
    {
        let _ = writeln!(
            out,
            "namidb_cache_tier_part_resident_bytes{{tier=\"projected_reads\",part=\"{part}\"}} {bytes}"
        );
    }
    // 3.8 (Q10): how many views the shared node-view tier keeps, so its
    // resident bytes can be read per entry.
    let _ = writeln!(
        out,
        "# HELP namidb_node_view_cache_entries Node views (and cached absences) the shared \
         node-view cache keeps now."
    );
    let _ = writeln!(out, "# TYPE namidb_node_view_cache_entries gauge");
    let _ = writeln!(
        out,
        "namidb_node_view_cache_entries {}",
        namidb_storage::shared_node_cache().map_or(0, |cache| cache.entries())
    );
    render_cache_governor(out);
}

/// 3.8: the elastic cache budget (`namidb_storage::cache_governor`).
fn render_cache_governor(out: &mut String) {
    use namidb_storage::cache_governor::{cache_governor_stats, target_bytes, ElasticTier};
    use std::fmt::Write as _;
    let _ = writeln!(
        out,
        "# HELP namidb_cache_tier_target_bytes Byte target the elastic cache budget set for a \
         tier it governs (absent while it governs none: the planned share applies)."
    );
    let _ = writeln!(out, "# TYPE namidb_cache_tier_target_bytes gauge");
    for tier in ElasticTier::ALL {
        if let Some(target) = target_bytes(tier) {
            let _ = writeln!(
                out,
                "namidb_cache_tier_target_bytes{{tier=\"{}\"}} {target}",
                tier.name()
            );
        }
    }
    let stats = cache_governor_stats();
    let counters: [(&str, &str, u64); 8] = [
        (
            "namidb_cache_governor_moves_total",
            "Rebalancing ticks that moved bytes to a hungry cache tier.",
            stats.moves,
        ),
        (
            "namidb_cache_governor_moved_bytes_total",
            "Bytes the elastic cache budget moved to hungry cache tiers.",
            stats.moved_bytes,
        ),
        (
            "namidb_cache_governor_idle_decays_total",
            "Idle periods that lowered the RAM range tier's target.",
            stats.decays,
        ),
        (
            "namidb_cache_governor_idle_evicted_entries_total",
            "Cache entries evicted because no statement used them for NAMIDB_CACHE_IDLE_SECS.",
            stats.idle_entries,
        ),
        (
            "namidb_cache_governor_idle_evicted_bytes_total",
            "Bytes of cache entries evicted as idle.",
            stats.idle_bytes,
        ),
        (
            "namidb_node_cache_dead_generation_entries_total",
            "Node views of superseded node-data generations dropped by the dead-generation sweep.",
            stats.dead_entries,
        ),
        (
            "namidb_node_cache_dead_generation_bytes_total",
            "Bytes of node views of superseded generations dropped.",
            stats.dead_bytes,
        ),
        (
            "namidb_cache_governor_shed_bytes_total",
            "Bytes partial memory reclaims released from the elastic cache tiers.",
            stats.shed_bytes,
        ),
    ];
    for (name, help, value) in counters {
        let _ = writeln!(out, "# HELP {name} {help}");
        let _ = writeln!(out, "# TYPE {name} counter");
        let _ = writeln!(out, "{name} {value}");
    }
}

/// 3.8 W9: the memory guard's measures, refusals by basis and the
/// process-wide allocator purges.
fn render_w9_memory_guard(out: &mut String, memory: &crate::memory::MemoryGovernor) {
    use std::fmt::Write as _;
    let rss = memory.resident_bytes();
    let in_use = memory.guard_bytes();
    let basis = memory.basis();
    let _ = writeln!(
        out,
        "# HELP namidb_memory_guard_basis What the memory guard compares with \
         NAMIDB_MEMORY_MAX_BYTES (1 on the basis in use): in_use (live heap plus shared and \
         startup resident memory, resident set as backstop) or rss."
    );
    let _ = writeln!(out, "# TYPE namidb_memory_guard_basis gauge");
    for b in [
        crate::memory::GuardBasis::InUse,
        crate::memory::GuardBasis::Rss,
    ] {
        let _ = writeln!(
            out,
            "namidb_memory_guard_basis{{basis=\"{}\"}} {}",
            b.as_str(),
            u8::from(b == basis)
        );
    }
    let _ = writeln!(
        out,
        "# HELP namidb_memory_in_use_bytes Memory in use at the last sample (the resident set \
         on the rss basis)."
    );
    let _ = writeln!(out, "# TYPE namidb_memory_in_use_bytes gauge");
    let _ = writeln!(out, "namidb_memory_in_use_bytes {in_use}");
    let _ = writeln!(
        out,
        "# HELP namidb_memory_allocator_retained_bytes Resident minus in-use bytes at the last \
         sample: free memory the allocator keeps, plus memory outside the counted heap that \
         appeared after startup (zero on the rss basis)."
    );
    let _ = writeln!(out, "# TYPE namidb_memory_allocator_retained_bytes gauge");
    let retained = match basis {
        crate::memory::GuardBasis::InUse => rss.saturating_sub(in_use),
        crate::memory::GuardBasis::Rss => 0,
    };
    let _ = writeln!(out, "namidb_memory_allocator_retained_bytes {retained}");
    if let Some(live) = crate::alloc_count::live_heap_bytes() {
        let _ = writeln!(
            out,
            "# HELP namidb_memory_live_heap_bytes Bytes allocated and not freed, counted by the \
             server's allocator (up to 16 KiB per thread not yet flushed)."
        );
        let _ = writeln!(out, "# TYPE namidb_memory_live_heap_bytes gauge");
        let _ = writeln!(out, "namidb_memory_live_heap_bytes {live}");
        let _ = writeln!(
            out,
            "# HELP namidb_memory_in_use_baseline_bytes Resident memory outside the counted heap \
             at startup, part of namidb_memory_in_use_bytes."
        );
        let _ = writeln!(out, "# TYPE namidb_memory_in_use_baseline_bytes gauge");
        let _ = writeln!(
            out,
            "namidb_memory_in_use_baseline_bytes {}",
            crate::memory::in_use_baseline_bytes()
        );
    }
    let _ = writeln!(
        out,
        "# HELP namidb_memory_guard_refusals_total Statements the memory guard refused at \
         admission (stage=admission) or stopped while running (stage=running), by the limit \
         reached: in_use (memory in use at the ceiling), rss (resident set at the ceiling, rss \
         basis), rss_backstop (resident set at 105% of the ceiling, in_use basis)."
    );
    let _ = writeln!(out, "# TYPE namidb_memory_guard_refusals_total counter");
    for (stage, counts) in [
        ("admission", memory.refusals_by_basis()),
        ("running", memory.stops_by_basis()),
    ] {
        for (b, n) in counts {
            let _ = writeln!(
                out,
                "namidb_memory_guard_refusals_total{{stage=\"{stage}\",basis=\"{}\"}} {n}",
                b.as_str()
            );
        }
    }
    let _ = writeln!(
        out,
        "# HELP namidb_memory_purges_total Process-wide allocator purges (every runtime thread \
         hands its free pages back), by trigger."
    );
    let _ = writeln!(out, "# TYPE namidb_memory_purges_total counter");
    for (trigger, n) in crate::memory::purges_by_trigger() {
        let _ = writeln!(
            out,
            "namidb_memory_purges_total{{trigger=\"{}\"}} {n}",
            trigger.as_str()
        );
    }
    let (collects, sweeps) = crate::memory::purge_thread_work();
    let _ = writeln!(
        out,
        "# HELP namidb_memory_purge_thread_collects_total Runtime threads that collected their \
         free pages because of a purge."
    );
    let _ = writeln!(
        out,
        "# TYPE namidb_memory_purge_thread_collects_total counter"
    );
    let _ = writeln!(out, "namidb_memory_purge_thread_collects_total {collects}");
    let _ = writeln!(
        out,
        "# HELP namidb_memory_purge_sweep_tasks_total Tasks started to reach idle blocking \
         threads during idle purges."
    );
    let _ = writeln!(out, "# TYPE namidb_memory_purge_sweep_tasks_total counter");
    let _ = writeln!(out, "namidb_memory_purge_sweep_tasks_total {sweeps}");
    render_planning_memory(out, memory);
}

/// 3.8: the memory kept by the statement caches and taken by planning,
/// and the guard's admissions over the ceiling while idle.
fn render_planning_memory(out: &mut String, memory: &crate::memory::MemoryGovernor) {
    use std::fmt::Write as _;
    let gauges = [
        (
            "namidb_statement_cache_bytes",
            "Bytes the parse and plan caches of every namespace keep (measured as each entry \
             is built), bounded by NAMIDB_STATEMENT_CACHE_MAX_BYTES.",
            crate::statement_cache::cached_bytes() as u64,
        ),
        (
            "namidb_statement_cache_budget_bytes",
            "The statement caches' budget: a sixteenth of NAMIDB_MEMORY_MAX_BYTES between 4 \
             and 64 MiB, or NAMIDB_STATEMENT_CACHE_MAX_BYTES.",
            crate::statement_cache::budget_bytes() as u64,
        ),
        (
            "namidb_planning_reserved_bytes",
            "Estimated planning memory of the statements being planned now.",
            memory.planning_bytes().1 as u64,
        ),
        (
            "namidb_planning_capacity_bytes",
            "What statements being planned may take at once (zero: no limit).",
            memory.planning_bytes().0 as u64,
        ),
    ];
    for (name, help, value) in gauges {
        let _ = writeln!(out, "# HELP {name} {help}");
        let _ = writeln!(out, "# TYPE {name} gauge");
        let _ = writeln!(out, "{name} {value}");
    }
    let [busy, too_large] = memory.planning_refusals();
    let counters = [
        (
            "namidb_statement_cache_not_kept_total",
            "Parses and plans not kept because they were too large for the budget.",
            crate::statement_cache::entries_not_kept(),
        ),
        (
            "namidb_statement_cache_clears_total",
            "Times the memory guard's reclaim emptied the statement caches.",
            crate::statement_cache::clears(),
        ),
        (
            "namidb_plan_analyses_forgotten_total",
            "Times the analyses kept with cached plans were forgotten (the plans given up \
             since the last time reached the statement cache budget, or a reclaim).",
            crate::statement_cache::analyses_forgotten(),
        ),
        (
            "namidb_memory_idle_admissions_total",
            "Statements admitted over the memory ceiling, one at a time, because no statement \
             was running after a reclaim.",
            memory.idle_grants(),
        ),
    ];
    for (name, help, value) in counters {
        let _ = writeln!(out, "# HELP {name} {help}");
        let _ = writeln!(out, "# TYPE {name} counter");
        let _ = writeln!(out, "{name} {value}");
    }
    let _ = writeln!(
        out,
        "# HELP namidb_planning_refusals_total Statements the planning admission refused: \
         busy (retryable 503, no room within the admission window) or too_large (413)."
    );
    let _ = writeln!(out, "# TYPE namidb_planning_refusals_total counter");
    let _ = writeln!(
        out,
        "namidb_planning_refusals_total{{reason=\"busy\"}} {busy}"
    );
    let _ = writeln!(
        out,
        "namidb_planning_refusals_total{{reason=\"too_large\"}} {too_large}"
    );
}

/// 3.7: the sampled resident memory split into what the cache tiers charge
/// and the rest (memtables, query working memory, open readers, the
/// allocator's free pages and everything else).
fn render_memory_parts(
    out: &mut String,
    resident_bytes: usize,
    tiers: &[namidb_storage::CacheTierStats],
) {
    use std::fmt::Write as _;
    let caches = tiers
        .iter()
        .fold(0usize, |sum, tier| sum.saturating_add(tier.resident_bytes));
    let _ = writeln!(
        out,
        "# HELP namidb_memory_resident_parts_bytes namidb_memory_resident_bytes split into the bytes \
         every cache tier charges (part=\"caches\", the sum of namidb_cache_tier_resident_bytes) and \
         the rest (part=\"other\"). Cache bytes are the tiers' own accounting, not pages counted \
         by the kernel."
    );
    let _ = writeln!(out, "# TYPE namidb_memory_resident_parts_bytes gauge");
    let _ = writeln!(
        out,
        "namidb_memory_resident_parts_bytes{{part=\"caches\"}} {caches}"
    );
    let _ = writeln!(
        out,
        "namidb_memory_resident_parts_bytes{{part=\"other\"}} {}",
        resident_bytes.saturating_sub(caches)
    );
}

#[cfg(test)]
mod cache_tier_tests {
    /// Value of the sample line `name{labels}` (or `name` alone) in `text`.
    fn sample(text: &str, series: &str) -> u64 {
        text.lines()
            .find_map(|line| line.strip_prefix(series)?.strip_prefix(' '))
            .unwrap_or_else(|| panic!("{series} missing"))
            .parse()
            .unwrap()
    }

    #[test]
    fn every_tier_is_rendered_with_its_own_numbers() {
        let tiers = namidb_storage::cache_tiers();
        assert!(tiers.len() >= 20, "{} tiers", tiers.len());
        let mut out = String::new();
        super::render_cache_tiers(&mut out, &tiers);
        for tier in &tiers {
            let labels = format!("tier=\"{}\",budget=\"{}\"", tier.name, tier.budget.as_str());
            assert_eq!(
                sample(
                    &out,
                    &format!("namidb_cache_tier_capacity_bytes{{{labels}}}")
                ),
                tier.capacity_bytes as u64
            );
            assert_eq!(
                sample(
                    &out,
                    &format!("namidb_cache_tier_resident_bytes{{{labels}}}")
                ),
                tier.resident_bytes as u64
            );
            let hit = format!(
                "namidb_cache_tier_lookups_total{{tier=\"{}\",result=\"hit\"}}",
                tier.name
            );
            match (tier.hits, tier.misses) {
                (Some(hits), Some(misses)) => {
                    assert_eq!(sample(&out, &hit), hits);
                    assert_eq!(
                        sample(
                            &out,
                            &format!(
                                "namidb_cache_tier_lookups_total{{tier=\"{}\",result=\"miss\"}}",
                                tier.name
                            )
                        ),
                        misses
                    );
                }
                _ => assert!(!out.contains(&hit), "{hit}"),
            }
            if let Some(evictions) = tier.evictions {
                assert_eq!(
                    sample(
                        &out,
                        &format!(
                            "namidb_cache_tier_evictions_total{{tier=\"{}\"}}",
                            tier.name
                        )
                    ),
                    evictions
                );
            }
            // 3.8 (S6): entries refused for being larger than the tier.
            let oversize = format!(
                "namidb_cache_tier_oversize_rejections_total{{tier=\"{}\"}}",
                tier.name
            );
            match tier.oversize_rejections {
                Some(rejections) => assert_eq!(sample(&out, &oversize), rejections),
                None => assert!(!out.contains(&oversize), "{oversize}"),
            }
        }
        // 3.8 (S6): every tier with a working floor reports it, and whether
        // an explicit budget left it below.
        let floors = namidb_storage::shared_cache_capacities().tier_floors();
        assert!(
            floors.iter().any(|f| f.tier == "bloom_filters"),
            "{floors:?}"
        );
        for floor in &floors {
            assert_eq!(
                sample(
                    &out,
                    &format!("namidb_cache_tier_floor_bytes{{tier=\"{}\"}}", floor.tier)
                ),
                floor.floor_bytes as u64
            );
            assert_eq!(
                sample(
                    &out,
                    &format!("namidb_cache_tier_below_floor{{tier=\"{}\"}}", floor.tier)
                ),
                u64::from(floor.is_below())
            );
        }
        for tier in [
            "node_views",
            "adjacency",
            "projected_reads",
            "range_pages",
            "edge_property_pages",
        ] {
            assert!(
                tiers.iter().any(|t| t.name == tier),
                "{tier} not registered"
            );
        }
        for part in namidb_storage::read::PROJECTED_READ_CACHE_PARTS {
            assert!(out.contains(&format!(
                "namidb_cache_tier_part_resident_bytes{{tier=\"projected_reads\",part=\"{part}\"}} "
            )));
        }
    }

    #[test]
    fn resident_memory_is_split_into_caches_and_the_rest() {
        let mut tiers = namidb_storage::cache_tiers();
        for (i, tier) in tiers.iter_mut().enumerate() {
            tier.resident_bytes = 1000 * (i + 1);
        }
        let caches: usize = tiers.iter().map(|t| t.resident_bytes).sum();
        let mut out = String::new();
        super::render_memory_parts(&mut out, caches + 12_345, &tiers);
        assert_eq!(
            sample(&out, "namidb_memory_resident_parts_bytes{part=\"caches\"}"),
            caches as u64
        );
        assert_eq!(
            sample(&out, "namidb_memory_resident_parts_bytes{part=\"other\"}"),
            12_345
        );
        // Cache accounting above the sampled resident memory leaves 0 for the
        // rest, never a wrapped number.
        let mut out = String::new();
        super::render_memory_parts(&mut out, caches / 2, &tiers);
        assert_eq!(
            sample(&out, "namidb_memory_resident_parts_bytes{part=\"other\"}"),
            0
        );
    }

    #[test]
    fn the_scrape_carries_the_tiers_and_the_memory_split() {
        let metrics = super::Metrics::new("0.0.0-test", std::time::Duration::ZERO);
        let memory = crate::memory::MemoryGovernor::new(0);
        let text = metrics.render_with_memory(&memory);
        assert!(text.contains(
            "namidb_cache_tier_resident_bytes{tier=\"node_views\",budget=\"cache_max\"} "
        ));
        assert!(text.contains("\nnamidb_node_view_cache_entries "));
        let caches = sample(&text, "namidb_memory_resident_parts_bytes{part=\"caches\"}");
        let rendered: u64 = text
            .lines()
            .filter(|line| line.starts_with("namidb_cache_tier_resident_bytes{"))
            .map(|line| line.rsplit(' ').next().unwrap().parse::<u64>().unwrap())
            .sum();
        // The split uses the very numbers the tier gauges show.
        assert_eq!(caches, rendered);
        let resident = sample(&text, "namidb_memory_resident_bytes");
        assert_eq!(
            sample(&text, "namidb_memory_resident_parts_bytes{part=\"other\"}"),
            resident.saturating_sub(caches)
        );
    }
}

// 3.6 g
/// Graph-expansion and EXISTS route counters from
/// [`namidb_query::exec::graph_routes`] and the storage existence proofs.
fn render_graph_routes(out: &mut String) {
    use std::fmt::Write as _;
    let g = namidb_query::exec::graph_routes::counters();
    let (wide, point_ids) = namidb_storage::read::existence_proof_counters();
    let _ = writeln!(
        out,
        "# HELP namidb_graph_route_total Graph-expansion and EXISTS executor routes taken \
         (cap_exit: a LIMIT stopped a variable-length expansion inside its seed; \
         multihop_stub_level: a variable-length level proved its endpoints by id; \
         expand_subwindow: a single-hop window cut into endpoint sub-windows; \
         varlen_level_window: a variable-length window run level by level; \
         semi_apply_capped: correlated EXISTS rows probed with a first-match stop; \
         semi_join_semi_build: a decorrelated EXISTS build side in semi mode; \
         decorrelation_kept: an optimizer pass kept an anchored or small EXISTS correlated)."
    );
    let _ = writeln!(out, "# TYPE namidb_graph_route_total counter");
    for (route, value) in [
        ("cap_exit", g.cap_exits),
        ("multihop_stub_level", g.multihop_stub_levels),
        ("expand_subwindow", g.expand_subwindows),
        ("varlen_level_window", g.varlen_level_windows),
        ("varlen_level_read", g.varlen_level_reads),
        ("semi_apply_capped", g.semi_apply_capped_rows),
        ("semi_join_semi_build", g.semi_join_semi_builds),
        ("decorrelation_kept", g.decorrelation_kept),
    ] {
        let _ = writeln!(out, "namidb_graph_route_total{{route=\"{route}\"}} {value}");
    }
    let _ = writeln!(
        out,
        "# HELP namidb_expand_hydrated_nodes_total Expansion endpoints read as whole nodes \
         (not proven by id from the label sidecars)."
    );
    let _ = writeln!(out, "# TYPE namidb_expand_hydrated_nodes_total counter");
    let _ = writeln!(
        out,
        "namidb_expand_hydrated_nodes_total {}",
        g.expand_hydrated_ids
    );
    let _ = writeln!(
        out,
        "# HELP namidb_projected_bindings_total Expand targets and lookups bound with only \
         the properties the statement reads, and the properties left out."
    );
    let _ = writeln!(out, "# TYPE namidb_projected_bindings_total counter");
    let _ = writeln!(
        out,
        "namidb_projected_bindings_total {}",
        g.projected_bindings
    );
    let _ = writeln!(
        out,
        "# TYPE namidb_projected_dropped_properties_total counter"
    );
    let _ = writeln!(
        out,
        "namidb_projected_dropped_properties_total {}",
        g.projected_dropped_properties
    );
    let _ = writeln!(
        out,
        "# HELP namidb_key_column_loads_total Node key columns (property-page format 2) \
         loaded into the projected-read cache."
    );
    let _ = writeln!(out, "# TYPE namidb_key_column_loads_total counter");
    let _ = writeln!(
        out,
        "namidb_key_column_loads_total {}",
        namidb_storage::read::key_column_loads()
    );
    // 3.7: the projected-read cache's budget is reserved inside
    // NAMIDB_CACHE_MAX_BYTES (see namidb_cache_tier_*{tier="projected_reads"}).
    let _ = writeln!(
        out,
        "# HELP namidb_projected_read_cache_bytes Bytes held by the projected node-read cache \
         (structural indexes, decoded property pages and key columns; budget \
         NAMIDB_PROJECTED_READ_CACHE_MIB, reserved inside NAMIDB_CACHE_MAX_BYTES)."
    );
    let _ = writeln!(out, "# TYPE namidb_projected_read_cache_bytes gauge");
    let _ = writeln!(
        out,
        "namidb_projected_read_cache_bytes {}",
        namidb_storage::read::projected_read_cache_bytes()
    );
    let (projected_served, projected_fallbacks) = namidb_storage::read::projected_read_counts();
    let _ = writeln!(
        out,
        "# HELP namidb_projected_read_chunks_total Projected node-read chunks by route: answered \
         from the projected structures, read whole because a structure was unusable, or read \
         whole while an SST's structural index was not yet worth building."
    );
    let _ = writeln!(out, "# TYPE namidb_projected_read_chunks_total counter");
    for (route, value) in [
        ("projected", projected_served),
        ("fallback", projected_fallbacks),
        ("rented", namidb_storage::read::projected_read_rented()),
    ] {
        let _ = writeln!(
            out,
            "namidb_projected_read_chunks_total{{route=\"{route}\"}} {value}"
        );
    }
    // 3.7: decoded relationship property pages, also outside
    // NAMIDB_CACHE_MAX_BYTES.
    let _ = writeln!(
        out,
        "# HELP namidb_edge_property_page_cache_bytes Bytes held by the decoded relationship \
         property-page cache (budget NAMIDB_EDGE_PROPERTY_PAGE_CACHE_MAX_BYTES, in addition to \
         NAMIDB_CACHE_MAX_BYTES)."
    );
    let _ = writeln!(out, "# TYPE namidb_edge_property_page_cache_bytes gauge");
    let _ = writeln!(
        out,
        "namidb_edge_property_page_cache_bytes {}",
        namidb_storage::edge_property_pages::edge_property_page_cache_usage_bytes()
    );
    let (page_hits, page_misses) =
        namidb_storage::edge_property_pages::edge_property_page_cache_counters();
    let _ = writeln!(
        out,
        "# HELP namidb_edge_property_page_reads_total Relationship property-page reads: answered \
         from the decoded-page cache (hit), decoded into it (miss), or answered by another \
         reader's decode of the same page (wait)."
    );
    let _ = writeln!(out, "# TYPE namidb_edge_property_page_reads_total counter");
    for (result, value) in [
        ("hit", page_hits),
        ("miss", page_misses),
        (
            "wait",
            namidb_storage::edge_property_pages::edge_property_page_cache_waits(),
        ),
    ] {
        let _ = writeln!(
            out,
            "namidb_edge_property_page_reads_total{{result=\"{result}\"}} {value}"
        );
    }
    let _ = writeln!(
        out,
        "# HELP namidb_existence_proof_total Node existence proofs over more than 8 labels \
         (wide) and ids settled by point read past the label budget (point_id)."
    );
    let _ = writeln!(out, "# TYPE namidb_existence_proof_total counter");
    let _ = writeln!(out, "namidb_existence_proof_total{{kind=\"wide\"}} {wide}");
    let _ = writeln!(
        out,
        "namidb_existence_proof_total{{kind=\"point_id\"}} {point_ids}"
    );
}

// 3.6 fedge
fn render_fedge_counters(out: &mut String) {
    use std::fmt::Write as _;
    let (first, parallel, reroutes) = namidb_storage::parallel_edges::stats();
    let _ = writeln!(
        out,
        "# HELP namidb_relationship_create_total Relationships created as the first of their \
         (type, src, dst) pair (first) or next to an existing one (parallel)."
    );
    let _ = writeln!(out, "# TYPE namidb_relationship_create_total counter");
    for (kind, value) in [("first", first), ("parallel", parallel)] {
        let _ = writeln!(
            out,
            "namidb_relationship_create_total{{kind=\"{kind}\"}} {value}"
        );
    }
    let _ = writeln!(
        out,
        "# HELP namidb_parallel_edge_reroute_total Topology-only reads of a type holding \
         parallel relationships served from the edge rows instead."
    );
    let _ = writeln!(out, "# TYPE namidb_parallel_edge_reroute_total counter");
    let _ = writeln!(out, "namidb_parallel_edge_reroute_total {reroutes}");
    let (served, declined, built) = namidb_storage::rel_index::stats();
    let _ = writeln!(
        out,
        "# HELP namidb_relationship_index_total Relationship-index lookups served (served) or \
         declined to the scan (declined), and sidecars built (sidecar_built)."
    );
    let _ = writeln!(out, "# TYPE namidb_relationship_index_total counter");
    for (event, value) in [
        ("served", served),
        ("declined", declined),
        ("sidecar_built", built),
    ] {
        let _ = writeln!(
            out,
            "namidb_relationship_index_total{{event=\"{event}\"}} {value}"
        );
    }
}

// 3.6 c-edges
fn render_c_edges_counters(out: &mut String) {
    use std::fmt::Write as _;
    let rows = namidb_storage::edge_row_global_stats();
    let _ = writeln!(
        out,
        "# HELP namidb_relationship_row_total Relationship-row work of write operators: \
         committed snapshots taken (snapshot), batched probes (probe_batch), pairs probed \
         (probed_pair), rows hydrated (hydrated_row), single-pair committed reads \
         (point_read), writes answered by the operator cache (cache_hit) or the staged \
         batch (staged_hit), and rows staged (row_staged)."
    );
    let _ = writeln!(out, "# TYPE namidb_relationship_row_total counter");
    for (event, value) in [
        ("snapshot", rows.snapshots),
        ("probe_batch", rows.probe_batches),
        ("probed_pair", rows.probed_pairs),
        ("hydrated_row", rows.hydrated_rows),
        ("point_read", rows.point_reads),
        ("cache_hit", rows.cache_hits),
        ("staged_hit", rows.staged_hits),
        ("row_staged", rows.rows_staged),
    ] {
        let _ = writeln!(
            out,
            "namidb_relationship_row_total{{event=\"{event}\"}} {value}"
        );
    }
    let meta = namidb_storage::parallel_meta::stats();
    let _ = writeln!(
        out,
        "# HELP namidb_parallel_edge_meta_total Parallel-relationship multiplicity metadata: \
         sidecars written (sidecar_written), topology reads answered from it (answer) or \
         sent to the edge rows (fallback), pairs resolved (pair_resolved), types returned \
         to plain (unflagged) or adopted after the backfill (adopted), and interrupted \
         commits adopted that raised the format (format_orphan_adopted)."
    );
    let _ = writeln!(out, "# TYPE namidb_parallel_edge_meta_total counter");
    for (event, value) in [
        ("sidecar_written", meta.sidecars_written),
        ("answer", meta.meta_answers),
        ("fallback", meta.meta_fallbacks),
        ("pair_resolved", meta.pairs_resolved),
        ("unflagged", meta.types_unflagged),
        ("adopted", meta.types_adopted),
        ("format_orphan_adopted", meta.feature_orphans_adopted),
    ] {
        let _ = writeln!(
            out,
            "namidb_parallel_edge_meta_total{{event=\"{event}\"}} {value}"
        );
    }
}

/// Counters of the bounded-memory maintenance and write paths (3.5.5).
fn render_memory_bound_counters(out: &mut String) {
    use std::fmt::Write as _;
    let (pauses, throttles, deferrals) = namidb_storage::background::memory_gate_stats();
    let _ = writeln!(
        out,
        "# HELP namidb_maintenance_memory_gate_total Maintenance slices throttled over the \
         memory reclaim threshold (throttle), stops at the memory ceiling (pause), and passes \
         given up there (deferral)."
    );
    let _ = writeln!(out, "# TYPE namidb_maintenance_memory_gate_total counter");
    for (event, value) in [
        ("throttle", throttles),
        ("pause", pauses),
        ("deferral", deferrals),
    ] {
        let _ = writeln!(
            out,
            "namidb_maintenance_memory_gate_total{{event=\"{event}\"}} {value}"
        );
    }
    // 3.8 W4 (ingest-stall fix 5).
    let (configured_duty, raised_duty) = namidb_storage::background::duty_stats();
    let _ = writeln!(
        out,
        "# HELP namidb_maintenance_duty_pauses_total Pauses of maintenance threads while a \
         statement ran, at the configured duty cycle (configured) or at one raised by the CPU \
         the statements left idle (raised)."
    );
    let _ = writeln!(out, "# TYPE namidb_maintenance_duty_pauses_total counter");
    for (duty, value) in [("configured", configured_duty), ("raised", raised_duty)] {
        let _ = writeln!(
            out,
            "namidb_maintenance_duty_pauses_total{{duty=\"{duty}\"}} {value}"
        );
    }
    let _ = writeln!(
        out,
        "# HELP namidb_parked_statements Statements waiting for the writer or for memtable or \
         L0 room now; maintenance does not yield to them."
    );
    let _ = writeln!(out, "# TYPE namidb_parked_statements gauge");
    let _ = writeln!(
        out,
        "namidb_parked_statements {}",
        namidb_storage::background::parked_statements()
    );
    let (tiered, released) = namidb_storage::compact::compaction_bound_stats();
    let _ = writeln!(
        out,
        "# HELP namidb_compaction_bounded_total Merges of a capped run of L0 SSTs written back \
         to L0 (tiered_l0_merge), merges of the oldest L0 run into the levels because L0 held \
         a tiered output (tiered_l0_drain, opt-in), merges of L0s with only the level SSTs \
         whose key ranges overlap theirs (key_range_merge, opt-in), merge inputs released as \
         soon as they were consumed (input_released), and node row groups closed by their \
         byte bound (row_group_byte_bound)."
    );
    let _ = writeln!(out, "# TYPE namidb_compaction_bounded_total counter");
    for (event, value) in [
        ("tiered_l0_merge", tiered),
        (
            "tiered_l0_drain",
            namidb_storage::compact::tiered_l0_drains(),
        ),
        (
            "key_range_merge",
            namidb_storage::compact::key_range_merges(),
        ),
        ("input_released", released),
        (
            "row_group_byte_bound",
            namidb_storage::sst::nodes::byte_bounded_row_groups(),
        ),
    ] {
        let _ = writeln!(
            out,
            "namidb_compaction_bounded_total{{event=\"{event}\"}} {value}"
        );
    }
    let _ = writeln!(
        out,
        "# HELP namidb_compaction_max_l0_inputs L0 SSTs one merge may take now (0 = no cap); \
         lowered while merges are deferred at the memory ceiling."
    );
    let _ = writeln!(out, "# TYPE namidb_compaction_max_l0_inputs gauge");
    let _ = writeln!(
        out,
        "namidb_compaction_max_l0_inputs {}",
        namidb_storage::compact::max_l0_inputs()
    );
    let _ = writeln!(
        out,
        "# HELP namidb_relief_flush_skipped_total Relief flushes a namespace did not run \
         because its own compaction was preparing."
    );
    let _ = writeln!(out, "# TYPE namidb_relief_flush_skipped_total counter");
    let _ = writeln!(
        out,
        "namidb_relief_flush_skipped_total {}",
        crate::memory::relief_flushes_skipped()
    );
    let (waited, refused) = crate::write_hard_stall_stats();
    let _ = writeln!(
        out,
        "# HELP namidb_write_hard_stall_total Data writes that waited for compaction to bring \
         L0 under its hard bound and then ran (waited), or were refused with a retryable 503 \
         (refused)."
    );
    let _ = writeln!(out, "# TYPE namidb_write_hard_stall_total counter");
    for (outcome, value) in [("waited", waited), ("refused", refused)] {
        let _ = writeln!(
            out,
            "namidb_write_hard_stall_total{{outcome=\"{outcome}\"}} {value}"
        );
    }
    let _ = writeln!(
        out,
        "# HELP namidb_write_wait_abandoned_total HTTP data writes whose client left while they \
         waited for the writer (or for memtable / L0 room); they never ran."
    );
    let _ = writeln!(out, "# TYPE namidb_write_wait_abandoned_total counter");
    let _ = writeln!(
        out,
        "namidb_write_wait_abandoned_total {}",
        crate::write_waits_abandoned()
    );
    let _ = writeln!(
        out,
        "# HELP namidb_batch_lookup_probe_waves_total Waves of exact-record probes batch node \
         lookups ran, each folded before the next."
    );
    let _ = writeln!(out, "# TYPE namidb_batch_lookup_probe_waves_total counter");
    let _ = writeln!(
        out,
        "namidb_batch_lookup_probe_waves_total {}",
        namidb_storage::read::batch_lookup_probe_waves()
    );
    let _ = writeln!(
        out,
        "# HELP namidb_count_seed_rerequests_total Label count seed requests a commit kept for \
         a later commit because another seed was still running."
    );
    let _ = writeln!(out, "# TYPE namidb_count_seed_rerequests_total counter");
    let _ = writeln!(
        out,
        "namidb_count_seed_rerequests_total {}",
        namidb_storage::read::count_seed_rerequests()
    );
    let _ = writeln!(
        out,
        "# HELP namidb_write_lookup_memory_stops_total Write statements stopped because the \
         nodes their lookups added to the rows exceeded the statement's memory budget."
    );
    let _ = writeln!(out, "# TYPE namidb_write_lookup_memory_stops_total counter");
    let _ = writeln!(
        out,
        "namidb_write_lookup_memory_stops_total {}",
        namidb_query::exec::write_lookup_meter_stops()
    );
    let (seeded, scanned) = namidb_storage::read::count_seed_wait_stats();
    let _ = writeln!(
        out,
        "# HELP namidb_label_count_route_total Uncached label counts answered by the label's \
         background seed (seed) or by a scan of the label (label_scan)."
    );
    let _ = writeln!(out, "# TYPE namidb_label_count_route_total counter");
    for (route, value) in [("seed", seeded), ("label_scan", scanned)] {
        let _ = writeln!(
            out,
            "namidb_label_count_route_total{{route=\"{route}\"}} {value}"
        );
    }
    let _ = writeln!(
        out,
        "# HELP namidb_prefetch_pressure_stops_total Open-time metadata prefetches stopped \
         because the process was over its memory reclaim threshold."
    );
    let _ = writeln!(out, "# TYPE namidb_prefetch_pressure_stops_total counter");
    let _ = writeln!(
        out,
        "namidb_prefetch_pressure_stops_total {}",
        namidb_storage::read::prefetch_pressure_stops()
    );
}

// 3.6 fcold: cold-path routes (concurrent full-text segment scoring and
// sidecar probes), the published-state warm-up and the object-store
// keep-alive.
fn render_cold_path(out: &mut String) {
    use std::fmt::Write as _;
    let cold = namidb_storage::cold_path::stats();
    let _ = writeln!(
        out,
        "# HELP namidb_text_segment_search_total Multi-segment full-text searches by how their \
         segments were scored: concurrent (first round together) or serial."
    );
    let _ = writeln!(out, "# TYPE namidb_text_segment_search_total counter");
    for (mode, value) in [
        ("concurrent", cold.text_search_concurrent),
        ("serial", cold.text_search_serial),
    ] {
        let _ = writeln!(
            out,
            "namidb_text_segment_search_total{{mode=\"{mode}\"}} {value}"
        );
    }
    let _ = writeln!(
        out,
        "# HELP namidb_lookup_sidecar_probes_total Property lookups over several node SSTs by how \
         their sidecars were probed: concurrent or serial."
    );
    let _ = writeln!(out, "# TYPE namidb_lookup_sidecar_probes_total counter");
    for (mode, value) in [
        ("concurrent", cold.lookup_probes_concurrent),
        ("serial", cold.lookup_probes_serial),
    ] {
        let _ = writeln!(
            out,
            "namidb_lookup_sidecar_probes_total{{mode=\"{mode}\"}} {value}"
        );
    }
    let _ = writeln!(
        out,
        "# HELP namidb_published_warm_passes_total Warm-up passes over what a flush or compaction \
         published (outcome warmed or failed)."
    );
    let _ = writeln!(out, "# TYPE namidb_published_warm_passes_total counter");
    let _ = writeln!(
        out,
        "namidb_published_warm_passes_total{{outcome=\"warmed\"}} {}",
        cold.published_passes
    );
    let _ = writeln!(
        out,
        "namidb_published_warm_passes_total{{outcome=\"failed\"}} {}",
        cold.published_failed
    );
    let _ = writeln!(
        out,
        "# HELP namidb_published_warm_objects_total Objects the published-state warm-up read, by kind."
    );
    let _ = writeln!(out, "# TYPE namidb_published_warm_objects_total counter");
    for (kind, value) in [
        ("node_sst", cold.published_node_ssts),
        ("edge_sst", cold.published_edge_ssts),
        ("text_segment", cold.published_text_segments),
        ("vector_base", cold.published_vector_bases),
    ] {
        let _ = writeln!(
            out,
            "namidb_published_warm_objects_total{{kind=\"{kind}\"}} {value}"
        );
    }
    let _ = writeln!(
        out,
        "# HELP namidb_published_warm_bytes_total Bulk bytes (full-text metadata and heads, vector \
         codes) the published-state warm-up loaded."
    );
    let _ = writeln!(out, "# TYPE namidb_published_warm_bytes_total counter");
    let _ = writeln!(
        out,
        "namidb_published_warm_bytes_total {}",
        cold.published_bytes
    );
    let keepalive = namidb_storage::store_keepalive::stats();
    let _ = writeln!(
        out,
        "# HELP namidb_store_keepalive_pings_total Object-store keep-alive pings: ok (any answer, \
         404 included), failed, or skipped_idle (ticks with no statement in the active window)."
    );
    let _ = writeln!(out, "# TYPE namidb_store_keepalive_pings_total counter");
    for (outcome, value) in [
        ("ok", keepalive.pings_ok),
        ("failed", keepalive.pings_failed),
        ("skipped_idle", keepalive.ticks_skipped_idle),
    ] {
        let _ = writeln!(
            out,
            "namidb_store_keepalive_pings_total{{outcome=\"{outcome}\"}} {value}"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 3.8 (Q9): the sharded registry lists, scopes, cancels and forgets
    /// entries exactly as the single map did, and shows the statement
    /// sanitized when listed.
    #[test]
    fn the_sharded_query_registry_lists_cancels_and_forgets() {
        let registry = Arc::new(QueryRegistry::default());
        let held: Vec<RegisteredQuery> = (0..40)
            .map(|i| {
                registry.register(
                    Protocol::Http,
                    if i % 2 == 0 { "a" } else { "b" },
                    &format!("MATCH (n)\n\n   WHERE n.k = {i}\tRETURN n"),
                )
            })
            .collect();
        let all = registry.list(None);
        assert_eq!(all.len(), 40);
        assert_eq!(registry.list(Some("a")).len(), 20);
        assert!(all
            .iter()
            .any(|q| q.statement == "MATCH (n) WHERE n.k = 7 RETURN n"));
        // A cancel reaches the flag of that id only, and only in its namespace.
        let target = held[7].keeper.id;
        assert!(!registry.cancel(target, Some("a")));
        assert!(registry.cancel(target, Some("b")));
        for (i, query) in held.iter().enumerate() {
            assert_eq!(
                query
                    .cancel_flag()
                    .load(std::sync::atomic::Ordering::Relaxed),
                i == 7
            );
        }
        drop(held);
        assert!(registry.list(None).is_empty());
        assert!(!registry.cancel(target, None));

        // A long statement keeps only its start, and is still shown cut.
        let long = format!("RETURN {}", "x ".repeat(10_000));
        let _guard = registry.register(Protocol::Bolt, "a", &long);
        let shown = &registry.list(None)[0].statement;
        assert_eq!(*shown, sanitize_query(&long));
        let spaced = format!("RETURN 1{}AS x", " ".repeat(5_000));
        let _spaced = registry.register(Protocol::Http, "c", &spaced);
        let shown = &registry.list(Some("c"))[0].statement;
        assert_eq!(shown, "RETURN 1...");
    }

    #[test]
    fn histogram_buckets_are_cumulative_with_sum_and_count() {
        let h = Histogram::new();
        h.observe(Duration::from_micros(200)); // <= 0.0005
        h.observe(Duration::from_millis(2)); // <= 0.005
        h.observe(Duration::from_secs(20)); // overflow (+Inf only)

        let mut out = String::new();
        h.render_into(&mut out, "q", "protocol=\"http\",kind=\"read\"");

        // Smallest bucket holds the 200us observation.
        assert!(out.contains("q_bucket{protocol=\"http\",kind=\"read\",le=\"0.0005\"} 1"));
        // The 2ms observation makes le=0.005 cumulative count 2.
        assert!(out.contains("q_bucket{protocol=\"http\",kind=\"read\",le=\"0.005\"} 2"));
        // The 20s observation only shows up in +Inf: 3 total.
        assert!(out.contains("q_bucket{protocol=\"http\",kind=\"read\",le=\"10.0\"} 2"));
        assert!(out.contains("q_bucket{protocol=\"http\",kind=\"read\",le=\"+Inf\"} 3"));
        assert!(out.contains("q_count{protocol=\"http\",kind=\"read\"} 3"));
    }

    #[test]
    fn observe_query_splits_counters_by_status_and_kind() {
        let m = Metrics::new("0.0.0-test", Duration::ZERO);
        m.observe_query(
            Protocol::Http,
            Some(QueryKind::Read),
            true,
            Duration::from_millis(1),
            "MATCH (n) RETURN n",
        );
        m.observe_query(
            Protocol::Http,
            Some(QueryKind::Write),
            true,
            Duration::from_millis(2),
            "CREATE (n)",
        );
        m.observe_query(
            Protocol::Bolt,
            None,
            false,
            Duration::from_millis(1),
            "NOT CYPHER",
        );

        let text = m.render();
        assert!(text.contains("namidb_queries_total{protocol=\"http\",status=\"ok\"} 2"));
        assert!(text.contains("namidb_queries_total{protocol=\"bolt\",status=\"error\"} 1"));
        // The parse failure (kind None) never enters a histogram.
        assert!(
            text.contains("namidb_query_duration_seconds_count{protocol=\"http\",kind=\"read\"} 1")
        );
        assert!(text
            .contains("namidb_query_duration_seconds_count{protocol=\"http\",kind=\"write\"} 1"));
        assert!(
            text.contains("namidb_query_duration_seconds_count{protocol=\"bolt\",kind=\"read\"} 0")
        );
        // Slow log disabled (threshold ZERO): never counts a slow query.
        assert!(text.contains("namidb_slow_queries_total 0"));
        assert!(text.contains("namidb_build_info{version=\"0.0.0-test\"} 1"));
        assert!(text.contains("namidb_cache_max_bytes "));
        assert!(text.contains("namidb_cache_capacity_bytes "));
        assert!(text.contains("namidb_cache_resident_bytes "));
        #[cfg(any(feature = "vector-index", feature = "text-index"))]
        {
            assert!(text.contains("namidb_search_index_cache_capacity_bytes "));
            assert!(text.contains("namidb_search_index_cache_admission_rejections_total"));
        }
        #[cfg(feature = "vector-index")]
        assert!(text.contains("namidb_vector_filter_bitmap_searches_total "));

        let memory = crate::memory::MemoryGovernor::new(123_456);
        let with_memory = m.render_with_memory(&memory);
        assert!(with_memory.contains("namidb_memory_max_bytes 123456"));
        assert!(with_memory.contains("namidb_memory_resident_bytes "));
        assert!(with_memory.contains("namidb_memory_reclaims_total 0"));
        assert!(with_memory.contains("namidb_memory_rejected_queries_total 0"));
        // auto: half of the ceiling per query on every plan (xDefaults-1),
        // three quarters shared.
        assert!(with_memory.contains("namidb_query_memory_limit_bytes 61728"));
        // 3.8 W9: the guard's measures and counters.
        assert!(with_memory.contains("namidb_memory_guard_basis{basis=\"rss\"} 1"));
        assert!(with_memory.contains("namidb_memory_in_use_bytes "));
        assert!(with_memory.contains("namidb_memory_allocator_retained_bytes 0"));
        assert!(with_memory.contains(
            "namidb_memory_guard_refusals_total{stage=\"admission\",basis=\"rss_backstop\"} 0"
        ));
        assert!(with_memory.contains("namidb_memory_purges_total{trigger=\"idle\"} "));
        assert!(with_memory.contains("namidb_query_memory_pool_bytes{kind=\"capacity\"} 92592"));
        assert!(with_memory.contains("namidb_query_memory_stops_total{reason=\"pool\"} 0"));
        assert!(with_memory.contains("namidb_query_memory_stops_total{reason=\"process\"} 0"));
        assert!(with_memory.contains("namidb_range_cache_enabled "));
        assert!(with_memory.contains("namidb_edge_property_page_cache_bytes "));
        assert!(with_memory.contains("namidb_edge_property_page_reads_total{result=\"wait\"} "));
        assert!(with_memory.contains("namidb_range_cache_bytes{tier=\"ram\",kind=\"usage\"} "));
        assert!(with_memory.contains("namidb_range_cache_lookups_total{outcome=\"memory_hit\"} "));
        assert!(with_memory.contains("namidb_range_cache_remote_fetches_total "));
        assert!(with_memory.contains("namidb_range_cache_nvme_io_bytes_total{operation=\"read\"} "));
        assert!(with_memory
            .contains("namidb_range_cache_nvme_small_read_spans_total{outcome=\"hit\"} "));
        assert!(with_memory
            .contains("namidb_range_cache_nvme_small_read_spans_total{outcome=\"fetch\"} "));
        assert!(with_memory.contains("namidb_range_cache_extent_lookups_total{outcome=\"hit\"} "));
        assert!(with_memory.contains("namidb_range_cache_extent_lookups_total{outcome=\"miss\"} "));
        assert!(with_memory.contains("namidb_search_workspace_enabled "));
        assert!(with_memory.contains("namidb_search_workspace_bytes{kind=\"reserved\"} "));
        assert!(with_memory
            .contains("namidb_search_workspace_reservations_total{outcome=\"rejected\"} "));
    }

    // 3.8 S10
    #[test]
    fn statement_costs_are_exported() {
        let mut out = String::new();
        render_statement_costs(&mut out);
        for series in [
            "# TYPE namidb_read_statement_cpu_seconds histogram",
            "namidb_read_statement_cpu_seconds_bucket{le=\"+Inf\"} ",
            "namidb_read_statement_cpu_seconds_count ",
            "namidb_read_statement_wait_seconds_bucket{kind=\"workspace\",le=\"0.0005\"} ",
            "namidb_read_statement_wait_seconds_count{kind=\"store_permit\"} ",
            "namidb_read_statement_wait_seconds_count{kind=\"object_range_gate\"} ",
            "namidb_read_statement_wait_seconds_count{kind=\"object_small_gate\"} ",
            "namidb_range_object_gate_wait_seconds_bucket{gate=\"range\",le=\"+Inf\"} ",
            "namidb_range_object_gate_wait_seconds_sum{gate=\"small\"} ",
        ] {
            assert!(out.contains(series), "missing {series}:\n{out}");
        }
    }

    // 3.8 S5
    #[test]
    fn search_workspace_readahead_and_hybrid_parts_are_exported() {
        let mut out = String::new();
        render_search_workspace_readahead(&mut out, None);
        for series in [
            "namidb_search_workspace_readahead_trimmed_total 0",
            "namidb_search_workspace_readahead_bytes_total{kind=\"wanted\"} 0",
            "namidb_search_workspace_readahead_bytes_total{kind=\"granted\"} 0",
            "namidb_search_workspace_wait_seconds_bucket{le=\"0.0005\"} 0",
            "namidb_search_workspace_wait_seconds_bucket{le=\"+Inf\"} 0",
            "namidb_search_workspace_wait_seconds_count 0",
        ] {
            assert!(out.contains(series), "missing {series}:\n{out}");
        }
        let mut snapshot = namidb_storage::search_workspace::SecondsHistogramSnapshot::default();
        snapshot.counts[2] = 2;
        snapshot.counts[namidb_storage::search_workspace::SECONDS_BUCKET_BOUNDS_S.len()] = 1;
        snapshot.count = 3;
        snapshot.sum_micros = 2_500_000;
        let mut out = String::new();
        render_seconds_snapshot(&mut out, "h", "part=\"total\"", &snapshot);
        assert!(
            out.contains("h_bucket{part=\"total\",le=\"0.001\"} 0\n"),
            "{out}"
        );
        assert!(
            out.contains("h_bucket{part=\"total\",le=\"0.005\"} 2\n"),
            "{out}"
        );
        assert!(
            out.contains("h_bucket{part=\"total\",le=\"300.0\"} 2\n"),
            "{out}"
        );
        assert!(
            out.contains("h_bucket{part=\"total\",le=\"+Inf\"} 3\n"),
            "{out}"
        );
        assert!(out.contains("h_sum{part=\"total\"} 2.5\n"), "{out}");
        assert!(out.contains("h_count{part=\"total\"} 3\n"), "{out}");
        let mut out = String::new();
        render_search_tiers_c_v2(&mut out);
        for part in ["dense", "sparse", "hydrate", "total"] {
            let series = format!("namidb_search_hybrid_seconds_count{{part=\"{part}\"}} ");
            assert!(out.contains(&series), "missing {series}");
        }
    }

    // 3.6 v1
    #[test]
    fn vector_core_counters_are_exported() {
        let mut out = String::new();
        render_vector_core(&mut out);
        for series in [
            "namidb_search_workspace_interrupted_total ",
            "namidb_vector_member_probes_total{outcome=\"partial\"} ",
            "namidb_vector_rerank_total{kind=\"budget_cuts\"} ",
            "namidb_vector_fine_coalesced_total{kind=\"runs\"} ",
            "namidb_vector_probe_total{kind=\"rows\"} ",
            "namidb_vector_probe_adaptive_extensions_total ",
        ] {
            assert!(out.contains(series), "{series} missing");
        }
    }

    #[test]
    fn slow_threshold_counts_queries_at_or_above_it() {
        let m = Metrics::new("0.0.0-test", Duration::from_millis(10));
        m.observe_query(
            Protocol::Http,
            Some(QueryKind::Read),
            true,
            Duration::from_millis(1),
            "fast",
        );
        m.observe_query(
            Protocol::Http,
            Some(QueryKind::Read),
            true,
            Duration::from_millis(50),
            "slow",
        );
        assert!(m.render().contains("namidb_slow_queries_total 1"));
    }

    #[test]
    fn in_flight_guard_increments_then_decrements() {
        let m = Metrics::new("0.0.0-test", Duration::ZERO);
        {
            let _g1 = m.track_in_flight();
            let _g2 = m.track_in_flight();
            assert!(m.render().contains("namidb_queries_in_flight 2"));
        }
        assert!(m.render().contains("namidb_queries_in_flight 0"));
    }

    #[test]
    fn writer_lock_metrics_separate_waits_and_timeouts() {
        let m = Metrics::new("0.0.0-test", Duration::ZERO);
        m.observe_writer_lock(WriterLockKind::Http, Duration::from_millis(2), true);
        m.observe_writer_lock(WriterLockKind::Http, Duration::from_secs(45), false);
        m.observe_writer_lock(
            WriterLockKind::CompactionInstall,
            Duration::from_millis(3),
            true,
        );

        let text = m.render();
        assert!(text.contains("namidb_writer_lock_wait_seconds_count{purpose=\"http\"} 2"));
        assert!(
            text.contains("namidb_writer_lock_wait_seconds_bucket{purpose=\"http\",le=\"60.0\"} 2")
        );
        assert!(text
            .contains("namidb_writer_lock_wait_seconds_count{purpose=\"compaction_install\"} 1"));
        assert!(text.contains("namidb_writer_lock_timeouts_total{purpose=\"http\"} 1"));
        assert!(
            text.contains("namidb_writer_lock_timeouts_total{purpose=\"compaction_install\"} 0")
        );
    }

    #[test]
    fn compaction_metrics_render_phase_result_and_backlog_deltas() {
        let m = Metrics::new("0.0.0-test", Duration::ZERO);
        m.observe_compaction_phase(
            CompactionTrigger::Reactive,
            CompactionPhase::Prepare,
            Duration::from_secs(90),
        );
        m.observe_compaction_phase(
            CompactionTrigger::Reactive,
            CompactionPhase::InstallWait,
            Duration::from_millis(8),
        );
        m.observe_compaction_phase(
            CompactionTrigger::Reactive,
            CompactionPhase::InstallHold,
            Duration::from_millis(4),
        );
        m.observe_compaction_result(
            CompactionTrigger::Reactive,
            CompactionStatus::Applied,
            24,
            3,
            21,
            2,
        );
        m.observe_compaction_result(
            CompactionTrigger::Periodic,
            CompactionStatus::Stale,
            8,
            9,
            0,
            0,
        );
        m.observe_compaction_result(
            CompactionTrigger::Periodic,
            CompactionStatus::Coalesced,
            9,
            9,
            0,
            0,
        );

        let text = m.render();
        assert!(text.contains(
            "namidb_compaction_phase_duration_seconds_count{trigger=\"reactive\",phase=\"prepare\"} 1"
        ));
        assert!(text.contains(
            "namidb_compaction_phase_duration_seconds_bucket{trigger=\"reactive\",phase=\"prepare\",le=\"120.0\"} 1"
        ));
        assert!(text.contains(
            "namidb_compaction_phase_duration_seconds_count{trigger=\"reactive\",phase=\"install_wait\"} 1"
        ));
        assert!(text.contains(
            "namidb_compaction_phase_duration_seconds_count{trigger=\"reactive\",phase=\"install_hold\"} 1"
        ));
        assert!(
            text.contains("namidb_compactions_total{trigger=\"reactive\",status=\"applied\"} 1")
        );
        assert!(text.contains("namidb_compactions_total{trigger=\"periodic\",status=\"stale\"} 1"));
        assert!(
            text.contains("namidb_compactions_total{trigger=\"periodic\",status=\"coalesced\"} 1")
        );
        assert!(text.contains(
            "namidb_compaction_l0_backlog_ssts{trigger=\"reactive\",stage=\"before\"} 24"
        ));
        assert!(text
            .contains("namidb_compaction_l0_backlog_ssts{trigger=\"reactive\",stage=\"after\"} 3"));
        assert!(text
            .contains("namidb_compaction_ssts_total{trigger=\"reactive\",action=\"removed\"} 21"));
        assert!(text
            .contains("namidb_compaction_ssts_total{trigger=\"reactive\",action=\"written\"} 2"));
    }

    /// 3.8 W11: the warm-up states of the open namespaces, without a
    /// namespace label.
    #[test]
    fn the_warm_up_state_of_the_open_namespaces_is_rendered() {
        use namidb_storage::warm_status::{self, WarmStatus};
        let off = WarmStatus::off();
        let warming = WarmStatus::started(Duration::from_secs(60));
        warming.begin(warm_status::PHASE_METADATA);
        let warm = WarmStatus::started(Duration::from_secs(60));
        for phase in [
            warm_status::PHASE_METADATA,
            warm_status::PHASE_VECTOR_CODES,
            warm_status::PHASE_TEXT_METADATA,
            warm_status::PHASE_COUNT_SEEDS,
            warm_status::PHASE_FILTER_SETS,
        ] {
            warm.begin(phase);
            warm.finish(phase, 0, 0);
        }
        warm.begin(warm_status::PHASE_SIDECAR_LEAVES);
        let mut text = String::new();
        render_warm_state(&mut text, &[off.report(), warming.report(), warm.report()]);
        for line in [
            "namidb_warm_namespaces{state=\"off\"} 1",
            "namidb_warm_namespaces{state=\"warming\"} 1",
            "namidb_warm_namespaces{state=\"warm\"} 1",
            "namidb_warm_namespaces{state=\"failed\"} 0",
            "namidb_warm_namespaces{state=\"timed_out\"} 0",
            "namidb_warm_ready_namespaces 2",
            "namidb_warm_background_namespaces 1",
        ] {
            assert!(text.contains(line), "{line} missing in\n{text}");
        }
        assert!(text.contains("namidb_warm_ready_seconds_max "), "{text}");
        assert!(text.contains("namidb_warm_warming_seconds_max "), "{text}");
        assert!(!text.contains("namespace="), "no namespace label: {text}");
    }

    #[test]
    fn the_commit_acknowledgement_mode_and_its_counters_are_rendered() {
        let mut text = String::new();
        render_w10_commit_ack(&mut text);
        // Server tests never set NAMIDB_COMMIT_ACK: the 3.7 commit is active.
        assert!(
            text.contains("namidb_commit_ack_mode{mode=\"pointer\"} 1"),
            "{text}"
        );
        assert!(
            text.contains("namidb_commit_ack_mode{mode=\"body\"} 0"),
            "{text}"
        );
        for series in [
            "namidb_commit_body_acks_total ",
            "namidb_commit_owed_pointer_retries_total ",
            "namidb_commit_owed_pointer_waits_total ",
            "namidb_commit_owed_pointers_total{outcome=\"published\"} ",
            "namidb_commit_owed_pointers_total{outcome=\"published_by_peer\"} ",
            "namidb_commit_owed_pointers_total{outcome=\"failed\"} ",
            "namidb_commit_owed_pointer_wait_seconds_total ",
        ] {
            assert!(text.contains(series), "{series} missing: {text}");
        }
    }

    #[test]
    fn sanitize_collapses_whitespace_and_truncates() {
        assert_eq!(
            sanitize_query("MATCH (n)\n  RETURN   n"),
            "MATCH (n) RETURN n"
        );
        let long = "X".repeat(400);
        let s = sanitize_query(&long);
        assert!(s.ends_with("..."));
        assert!(s.len() <= 303);
    }
}

// 3.6 fddl
/// `DROP CONSTRAINT` outcomes, schema-listing decisions (`db.labels()` /
/// `db.relationshipTypes()` live-count filter) and the routes a MERGE without
/// a unique key takes.
fn render_fddl(out: &mut String) {
    use std::fmt::Write as _;
    let (dropped, noop, failed) = crate::drop_constraint::drop_constraint_stats();
    let _ = writeln!(
        out,
        "# HELP namidb_drop_constraint_total DROP CONSTRAINT statements by outcome (noop: IF \
         EXISTS on a missing constraint)."
    );
    let _ = writeln!(out, "# TYPE namidb_drop_constraint_total counter");
    for (outcome, value) in [("dropped", dropped), ("noop", noop), ("failed", failed)] {
        let _ = writeln!(
            out,
            "namidb_drop_constraint_total{{outcome=\"{outcome}\"}} {value}"
        );
    }
    let (hidden, unknown, defined_empty) = namidb_storage::read::schema_listing_stats();
    let _ = writeln!(
        out,
        "# HELP namidb_schema_listing_names_total Names a schema listing hid as empty, kept \
         because their live count was unknown, or kept empty for a constraint/index."
    );
    let _ = writeln!(out, "# TYPE namidb_schema_listing_names_total counter");
    for (decision, value) in [
        ("hidden_empty", hidden),
        ("kept_unknown", unknown),
        ("kept_defined_empty", defined_empty),
    ] {
        let _ = writeln!(
            out,
            "namidb_schema_listing_names_total{{decision=\"{decision}\"}} {value}"
        );
    }
    let routes = namidb_query::merge_lookup_stats();
    let _ = writeln!(
        out,
        "# HELP namidb_merge_unkeyed_lookups_total Node MERGE lookups without a covering unique \
         key, by route (index: property index; pushdown_scan: key-column scan with pushed \
         equality; projected_scan: key-column scan; full_scan: whole-label scan)."
    );
    let _ = writeln!(out, "# TYPE namidb_merge_unkeyed_lookups_total counter");
    for (route, value) in [
        ("index", routes.index),
        ("pushdown_scan", routes.pushdown_scan),
        ("projected_scan", routes.projected_scan),
        ("full_scan", routes.full_scan),
    ] {
        let _ = writeln!(
            out,
            "namidb_merge_unkeyed_lookups_total{{route=\"{route}\"}} {value}"
        );
    }
}

// 3.6 fpl
/// Planner route counters from [`namidb_query::exec::plan_routes`].
fn render_plan_routes(out: &mut String) {
    use std::fmt::Write as _;
    let c = namidb_query::exec::plan_routes::counters();
    let _ = writeln!(
        out,
        "# HELP namidb_plan_route_total 3.6 planner and executor routes taken \
         (anchor_reselected: a pattern planned from its most selective node; \
         correlated_lookup / correlated_in_lookup: a node looked up per bound row by an \
         indexed property; procedure_apply_rows / procedure_apply_calls: input rows of a \
         CALL after other clauses and the procedure invocations they needed; \
         aggregate_input_released: streamed aggregates that released their input rows; \
         correlated_scan_shared: correlated lookups the index could not serve that read the \
         label once for all their rows; correlated_batched: correlated lookups of non-String \
         values resolved through the index in batches)."
    );
    let _ = writeln!(out, "# TYPE namidb_plan_route_total counter");
    for (route, value) in [
        ("anchor_reselected", c.anchor_reselected),
        ("correlated_lookup", c.correlated_lookup),
        ("correlated_in_lookup", c.correlated_in_lookup),
        ("procedure_apply_rows", c.procedure_apply_rows),
        ("procedure_apply_calls", c.procedure_apply_calls),
        ("aggregate_input_released", c.aggregate_input_released),
        ("correlated_scan_shared", c.correlated_scan_shared),
        ("correlated_batched", c.correlated_batched),
    ] {
        let _ = writeln!(out, "namidb_plan_route_total{{route=\"{route}\"}} {value}");
    }
}

// 3.8 Q1
/// Which batch route answered correlated subqueries and OPTIONAL MATCH
/// (the 3.7 hash join, id-chain walks and statement memo), and how many
/// correlated `Apply` rows ran their subplan or reused an earlier answer.
/// 3.8 (`exec::rel_prefilter`): relationship predicates decided on the
/// adjacency read, and Expands that read their relationships projected.
fn render_rel_read(out: &mut String) {
    use std::fmt::Write as _;
    let (kept, dropped) = namidb_query::exec::rel_prefilter::rel_prefilter_counters();
    let _ = writeln!(
        out,
        "# HELP namidb_rel_prefilter_edges_total Relationships whose Filters were decided as \
         they were read, before their far node was resolved (3.8): kept / dropped."
    );
    let _ = writeln!(out, "# TYPE namidb_rel_prefilter_edges_total counter");
    for (outcome, value) in [("kept", kept), ("dropped", dropped)] {
        let _ = writeln!(
            out,
            "namidb_rel_prefilter_edges_total{{outcome=\"{outcome}\"}} {value}"
        );
    }
    let _ = writeln!(
        out,
        "# HELP namidb_rel_projection_expands_total Expands that read their relationships \
         with only the properties the statement reads (3.8)."
    );
    let _ = writeln!(out, "# TYPE namidb_rel_projection_expands_total counter");
    let _ = writeln!(
        out,
        "namidb_rel_projection_expands_total {}",
        namidb_query::exec::rel_prefilter::rel_projection_expands()
    );
}

fn render_traversal_shapes(out: &mut String) {
    use std::fmt::Write as _;
    let _ = writeln!(
        out,
        "# HELP namidb_endpoint_distinct_total Statements whose DISTINCT over a variable-length \
         hop walked each endpoint once per seed instead of every path (3.8): bfs = the 3.7 \
         endpoint BFS; bfs_filtered = with the Filters between as its emission check; \
         chain_bfs / chain_exact2 = row-local operators between, over the BFS or the \
         exact-length-two walk."
    );
    let _ = writeln!(out, "# TYPE namidb_endpoint_distinct_total counter");
    for (route, value) in namidb_query::exec::traversal_shapes::route_counters() {
        let _ = writeln!(
            out,
            "namidb_endpoint_distinct_total{{route=\"{}\"}} {value}",
            route.label()
        );
    }
    let _ = writeln!(
        out,
        "# HELP namidb_pushdown_computed_copies_total Tolerant copies of filters on computed \
         aliases the optimizer pushed below their projection (3.8; planning, a cached plan \
         counts once)."
    );
    let _ = writeln!(out, "# TYPE namidb_pushdown_computed_copies_total counter");
    let _ = writeln!(
        out,
        "namidb_pushdown_computed_copies_total {}",
        namidb_query::optimize::pushdown::tolerant_copies_planned()
    );
}

/// 3.8 Q7 routes: batched list comprehensions and the late proof of the
/// OPTIONAL chain walk.
fn render_ic_routes(out: &mut String) {
    use std::fmt::Write as _;
    let (rows, windows, fallback) = namidb_query::exec::batched_list::counters();
    let _ = writeln!(
        out,
        "# HELP namidb_batched_list_total Graph-reading list comprehensions answered a window \
         of rows at a time (3.8): rows = outer rows answered; windows = batched runs; \
         fallback = windows handed back to the per-row loop after a failed batched run."
    );
    let _ = writeln!(out, "# TYPE namidb_batched_list_total counter");
    for (event, value) in [("rows", rows), ("windows", windows), ("fallback", fallback)] {
        let _ = writeln!(
            out,
            "namidb_batched_list_total{{event=\"{event}\"}} {value}"
        );
    }
    let _ = writeln!(
        out,
        "# HELP namidb_id_chain_late_proof_total Id-only chain walks (a window of OPTIONAL MATCH \
         rows with a list test on the last node, or a batch of [NOT] EXISTS rows ending on a \
         bound node) that kept only the paths whose last node can match and proved only their \
         nodes (3.8)."
    );
    let _ = writeln!(out, "# TYPE namidb_id_chain_late_proof_total counter");
    let _ = writeln!(
        out,
        "namidb_id_chain_late_proof_total {}",
        namidb_query::exec::id_chain::late_proof_counter()
    );
}

fn render_late_bind(out: &mut String) {
    use std::fmt::Write as _;
    let c = namidb_query::exec::late_bind::late_bind_counts();
    let _ = writeln!(
        out,
        "# HELP namidb_late_bind_total Expand targets bound below a grouping or a top-k with \
         only what is read there and hydrated where they are read (3.8): hydrations = \
         (alias, operator) hydrations run; nodes = distinct nodes they read; rows = rows they \
         rewrote; pruned = rows a top-k left out by its leading keys before hydrating; \
         fallbacks = top-ks that went back to their plain routes (input past the row cap or \
         the memory budget)."
    );
    let _ = writeln!(out, "# TYPE namidb_late_bind_total counter");
    for (event, value) in [
        ("hydrations", c.hydrations),
        ("nodes", c.nodes),
        ("rows", c.rows),
        ("pruned", c.pruned),
        ("fallbacks", c.fallbacks),
    ] {
        let _ = writeln!(out, "namidb_late_bind_total{{event=\"{event}\"}} {value}");
    }
}

fn render_correlated_reuse(out: &mut String) {
    use std::fmt::Write as _;
    let (rows, build, probe) = namidb_query::exec::apply_join::counters();
    let _ = writeln!(
        out,
        "# HELP namidb_apply_join_total Correlated Apply hash join (3.7): rows = input rows          answered through the join; build_evaluations = WHERE predicates evaluated once per          chain row on the build side; probe_evaluations = WHERE predicates evaluated per          probed (input row, chain row) pair."
    );
    let _ = writeln!(out, "# TYPE namidb_apply_join_total counter");
    for (event, value) in [
        ("rows", rows),
        ("build_evaluations", build),
        ("probe_evaluations", probe),
    ] {
        let _ = writeln!(out, "namidb_apply_join_total{{event=\"{event}\"}} {value}");
    }
    let (hits, stores, end_sets, end_skips, batched) =
        namidb_query::exec::subquery_memo::counters();
    let _ = writeln!(
        out,
        "# HELP namidb_subquery_memo_total Statement-scoped reuse (3.7): hits / stores =          correlated subquery answers reused / kept; end_sets / end_skips = bound-end          partner sets read / pair probes answered from them; batched_rows = outer rows          answered by a batched [NOT] EXISTS run."
    );
    let _ = writeln!(out, "# TYPE namidb_subquery_memo_total counter");
    for (event, value) in [
        ("hits", hits),
        ("stores", stores),
        ("end_sets", end_sets),
        ("end_skips", end_skips),
        ("batched_rows", batched),
    ] {
        let _ = writeln!(
            out,
            "namidb_subquery_memo_total{{event=\"{event}\"}} {value}"
        );
    }
    let (walked, reused, semi, optional, tail, declined) = namidb_query::exec::id_chain::counters();
    let _ = writeln!(
        out,
        "# HELP namidb_id_chain_total Id-only chain walks (3.7): walked / reused = start          nodes walked / walks reused from the statement memo; semi_rows, optional_rows,          tail_rows = outer rows answered by the [NOT] EXISTS, OPTIONAL MATCH and streamed          tail routes; declined = chains the id route declined."
    );
    let _ = writeln!(out, "# TYPE namidb_id_chain_total counter");
    for (event, value) in [
        ("walked", walked),
        ("reused", reused),
        ("semi_rows", semi),
        ("optional_rows", optional),
        ("tail_rows", tail),
        ("declined", declined),
    ] {
        let _ = writeln!(out, "namidb_id_chain_total{{event=\"{event}\"}} {value}");
    }
    let runs = namidb_query::exec::subquery_memo::apply_run_counters();
    let _ = writeln!(
        out,
        "# HELP namidb_apply_subplan_runs_total Input rows of correlated Apply subplans          (CALL subqueries, COUNT/COLLECT, hoisted pattern comprehensions, OPTIONAL MATCH)          answered by the per-row loops: outcome run = the row ran the subplan, reused = it          took the answer of an earlier row with equal imported values (3.8)."
    );
    let _ = writeln!(out, "# TYPE namidb_apply_subplan_runs_total counter");
    for (path, outcome, value) in [
        ("concurrent", "run", runs[0]),
        ("concurrent", "reused", runs[1]),
        ("serial", "run", runs[2]),
        ("serial", "reused", runs[3]),
    ] {
        let _ = writeln!(
            out,
            "namidb_apply_subplan_runs_total{{path=\"{path}\",outcome=\"{outcome}\"}} {value}"
        );
    }
}

// 3.6 ftrav
/// Traversal-work route counters from [`namidb_query::exec::traversal_work`].
fn render_traversal_work(out: &mut String) {
    use std::fmt::Write as _;
    let t = namidb_query::exec::traversal_work::counters();
    let _ = writeln!(
        out,
        "# HELP namidb_traversal_route_total Traversal-work routes taken \
         (capped_window: a seed window of a LIMIT-capped hop read ahead as one batch; \
         page_late: a paged expansion that hydrated only its page; \
         page_key_scan: endpoint sort keys of such a page read by a column-only label scan)."
    );
    let _ = writeln!(out, "# TYPE namidb_traversal_route_total counter");
    for (route, value) in [
        ("capped_window", t.capped_batched_windows),
        ("page_late", t.page_late),
        ("page_key_scan", t.page_key_scans),
    ] {
        let _ = writeln!(
            out,
            "namidb_traversal_route_total{{route=\"{route}\"}} {value}"
        );
    }
    let _ = writeln!(
        out,
        "# HELP namidb_page_endpoint_rows_total Rows of late-materialised pages by what their \
         endpoint cost (skipped: discarded by SKIP or the sort without being hydrated; \
         hydrated: page endpoints hydrated; key_read: endpoints read for endpoint sort keys)."
    );
    let _ = writeln!(out, "# TYPE namidb_page_endpoint_rows_total counter");
    for (kind, value) in [
        ("skipped", t.page_skipped_unhydrated),
        ("hydrated", t.page_hydrated),
        ("key_read", t.page_key_reads),
    ] {
        let _ = writeln!(
            out,
            "namidb_page_endpoint_rows_total{{kind=\"{kind}\"}} {value}"
        );
    }
}

/// In-memory label membership and small-label scans (3.7).
fn render_label_members(out: &mut String) {
    use std::fmt::Write as _;
    let stats = namidb_storage::label_members::label_member_stats();
    let _ = writeln!(
        out,
        "# HELP namidb_label_member_probes_total Label-membership probes (one node SST, one \
         label, a batch of ids) answered from in-memory label arrays instead of the paged \
         label sidecar."
    );
    let _ = writeln!(out, "# TYPE namidb_label_member_probes_total counter");
    let _ = writeln!(out, "namidb_label_member_probes_total {}", stats.hits);
    let _ = writeln!(
        out,
        "# HELP namidb_label_member_ids_total Ids those probes answered."
    );
    let _ = writeln!(out, "# TYPE namidb_label_member_ids_total counter");
    let _ = writeln!(out, "namidb_label_member_ids_total {}", stats.ids_answered);
    let _ = writeln!(
        out,
        "# HELP namidb_label_member_loads_total In-memory label arrays loaded \
         (mode: inline, or background for a large label; failed: a load check failed and \
         the paged sidecar kept serving)."
    );
    let _ = writeln!(out, "# TYPE namidb_label_member_loads_total counter");
    for (mode, value) in [
        ("inline", stats.loads.saturating_sub(stats.background_loads)),
        ("background", stats.background_loads),
        ("failed", stats.load_failures),
    ] {
        let _ = writeln!(
            out,
            "namidb_label_member_loads_total{{mode=\"{mode}\"}} {value}"
        );
    }
    let _ = writeln!(
        out,
        "# HELP namidb_label_member_evictions_total Label arrays evicted to stay in budget."
    );
    let _ = writeln!(out, "# TYPE namidb_label_member_evictions_total counter");
    let _ = writeln!(
        out,
        "namidb_label_member_evictions_total {}",
        stats.evictions
    );
    let _ = writeln!(
        out,
        "# HELP namidb_label_member_resident_bytes Bytes of label arrays held in memory."
    );
    let _ = writeln!(out, "# TYPE namidb_label_member_resident_bytes gauge");
    let _ = writeln!(
        out,
        "namidb_label_member_resident_bytes {}",
        stats.resident_bytes
    );
    let _ = writeln!(
        out,
        "# HELP namidb_label_scan_postings_total Projected scans of a small label answered \
         by reading its rows by id instead of a structural pass over every node SST."
    );
    let _ = writeln!(out, "# TYPE namidb_label_scan_postings_total counter");
    let _ = writeln!(
        out,
        "namidb_label_scan_postings_total {}",
        namidb_storage::read::label_scan_postings_served()
    );
}

// 3.6 v2
/// Filtered vector / hybrid executor routes and filtered text fallbacks from
/// [`namidb_query::exec::vector_routes`].
fn render_vector_filter_routes(out: &mut String) {
    use namidb_query::exec::vector_routes::{counters, Route, TextFallback};
    use std::fmt::Write as _;
    let c = counters();
    let _ = writeln!(
        out,
        "# HELP namidb_vector_filter_route_total Filtered vector searches (and filtered hybrid \
         dense legs) by the route that answered them."
    );
    let _ = writeln!(out, "# TYPE namidb_vector_filter_route_total counter");
    for route in Route::ALL {
        let _ = writeln!(
            out,
            "namidb_vector_filter_route_total{{route=\"{}\"}} {}",
            route.as_str(),
            c.route(route)
        );
    }
    let _ = writeln!(
        out,
        "# HELP namidb_vector_filter_rounds_total Index probes made by filtered vector searches \
         (rounds / statements is the mean rounds per statement)."
    );
    let _ = writeln!(out, "# TYPE namidb_vector_filter_rounds_total counter");
    let _ = writeln!(
        out,
        "namidb_vector_filter_rounds_total{{kind=\"statements\"}} {}",
        c.filtered_statements
    );
    let _ = writeln!(
        out,
        "namidb_vector_filter_rounds_total{{kind=\"rounds\"}} {}",
        c.filtered_rounds
    );
    let _ = writeln!(
        out,
        "# HELP namidb_vector_hydrate_total Node lookups made to hydrate or re-score vector \
         index hits (calls and ids), and int8 re-scores skipped because scores were exact."
    );
    let _ = writeln!(out, "# TYPE namidb_vector_hydrate_total counter");
    for (kind, value) in [
        ("calls", c.hydrate_calls),
        ("ids", c.hydrate_ids),
        ("rescore_skipped", c.rescore_skipped),
    ] {
        let _ = writeln!(
            out,
            "namidb_vector_hydrate_total{{kind=\"{kind}\"}} {value}"
        );
    }
    let _ = writeln!(
        out,
        "# HELP namidb_text_filter_fallback_total Filtered text rankings (search.bm25 with a \
         filter, hybrid sparse legs) that fell back to the exact scan of the label, by reason \
         (member_scored: the candidate cap was reached and the filter's members were scored \
         exactly instead of scanning the label)."
    );
    let _ = writeln!(out, "# TYPE namidb_text_filter_fallback_total counter");
    for reason in TextFallback::ALL {
        let _ = writeln!(
            out,
            "namidb_text_filter_fallback_total{{reason=\"{}\"}} {}",
            reason.as_str(),
            c.text_fallback(reason)
        );
    }
}

// 3.6 p2
/// LIST-free head checks, read-only follower refreshes and version tokens.
fn render_follower_and_version_tokens(out: &mut String) {
    use std::fmt::Write as _;
    let (calls, heads) = namidb_storage::newer_pointer_counts();
    let _ = writeln!(
        out,
        "# HELP namidb_head_check_total LIST-free manifest head checks (newer_pointer calls) \
         and the HEAD requests they and pointer identity checks sent."
    );
    let _ = writeln!(out, "# TYPE namidb_head_check_total counter");
    let _ = writeln!(out, "namidb_head_check_total{{kind=\"call\"}} {calls}");
    let _ = writeln!(out, "namidb_head_check_total{{kind=\"head\"}} {heads}");
    let f = namidb_storage::follower_counters();
    let _ = writeln!(
        out,
        "# HELP namidb_follower_refresh_total Read-only follower / reader refreshes by route \
         (unchanged, same_wal: newer version with the same WAL tail, incremental: only the WAL \
         difference applied, full: WAL tail replayed from scratch)."
    );
    let _ = writeln!(out, "# TYPE namidb_follower_refresh_total counter");
    for (route, value) in namidb_storage::RefreshRoute::ALL.iter().zip(f.routes) {
        let _ = writeln!(
            out,
            "namidb_follower_refresh_total{{route=\"{}\"}} {value}",
            route.as_str()
        );
    }
    let _ = writeln!(
        out,
        "# HELP namidb_follower_work_total Work done by read-only follower refreshes."
    );
    let _ = writeln!(out, "# TYPE namidb_follower_work_total counter");
    for (kind, value) in [
        ("records_applied", f.records_applied),
        ("segments_fetched", f.segments_fetched),
        ("entries_released", f.entries_released),
        ("anomaly_full_replay", f.anomalies),
        ("identity_reset", f.identity_resets),
        ("lease_write", f.lease_writes),
        ("lease_failure", f.lease_failures),
    ] {
        let _ = writeln!(out, "namidb_follower_work_total{{kind=\"{kind}\"}} {value}");
    }
    let _ = writeln!(
        out,
        "# HELP namidb_version_token_total Version tokens: X-NamiDB-Version headers sent, \
         X-NamiDB-Min-Version headers received (ahead: above the served version), Bolt \
         bookmarks received and auto-commit write bookmarks emitted."
    );
    let _ = writeln!(out, "# TYPE namidb_version_token_total counter");
    for (kind, value) in crate::version_token::counters() {
        let _ = writeln!(out, "namidb_version_token_total{{kind=\"{kind}\"}} {value}");
    }
}

// 3.6 fw1
/// Commit pipeline, unique point seeds and concurrent sidecar probes.
/// 3.8 W1: commit I/O, object-store request, write-phase, compaction-bucket
/// and search-build latency histograms, and the equality confirmations.
fn render_w1_timing(out: &mut String) {
    use namidb_storage::op_timing as t;
    use std::fmt::Write as _;
    let _ = writeln!(
        out,
        "# HELP namidb_commit_io_seconds Each object-store request of a commit's durable round \
         trips: the WAL segment PUT and the manifest body PUT (in parallel), then the pointer CAS."
    );
    let _ = writeln!(out, "# TYPE namidb_commit_io_seconds histogram");
    for part in t::CommitIoPart::ALL {
        t::commit_io(part).render_into(
            out,
            "namidb_commit_io_seconds",
            &format!("part=\"{}\"", part.as_str()),
        );
    }
    let _ = writeln!(
        out,
        "# HELP namidb_store_request_seconds Remote object-store requests, from the request \
         (after any limiter wait) to the end of its body. size: small <= 64 KiB, medium <= 1 MiB, \
         large, unsized (whole-object GETs, HEADs, copies, deletes, multipart completion)."
    );
    let _ = writeln!(out, "# TYPE namidb_store_request_seconds histogram");
    for (read, class) in [(true, "read"), (false, "write")] {
        for size in t::RequestSize::ALL {
            t::store_request(read, size).render_into(
                out,
                "namidb_store_request_seconds",
                &format!("class=\"{class}\",size=\"{}\"", size.as_str()),
            );
        }
    }
    let _ = writeln!(
        out,
        "# HELP namidb_write_phase_seconds Where write statements spend their time: resolve (batched \
         key and endpoint lookups, part of execute or stage), execute (the plan on a fork, without \
         the writer), fork_apply and stage (under the writer), commit_wait (durability)."
    );
    let _ = writeln!(out, "# TYPE namidb_write_phase_seconds histogram");
    for protocol in t::TraceProtocol::ALL {
        for phase in t::WritePhase::ALL {
            t::write_phase(protocol, phase).render_into(
                out,
                "namidb_write_phase_seconds",
                &format!(
                    "protocol=\"{}\",phase=\"{}\"",
                    protocol.as_str(),
                    phase.as_str()
                ),
            );
        }
    }
    let _ = writeln!(
        out,
        "# HELP namidb_compaction_bucket_seconds One compaction bucket merge, by step: input GETs, \
         the merge, the search rebuild from merged rows (Nodes), output PUTs."
    );
    let _ = writeln!(out, "# TYPE namidb_compaction_bucket_seconds histogram");
    for kind in t::BucketKind::ALL {
        for step in t::BucketStep::ALL {
            t::compaction_bucket(kind, step).render_into(
                out,
                "namidb_compaction_bucket_seconds",
                &format!("kind=\"{}\",step=\"{}\"", kind.as_str(), step.as_str()),
            );
        }
    }
    let _ = writeln!(
        out,
        "# HELP namidb_search_build_start_delay_seconds From CREATE FULLTEXT / VECTOR INDEX to \
         the start of its first base build in this process."
    );
    let _ = writeln!(
        out,
        "# TYPE namidb_search_build_start_delay_seconds histogram"
    );
    t::search_build_start_delay().render_into(
        out,
        "namidb_search_build_start_delay_seconds",
        "scope=\"process\"",
    );
    let _ = writeln!(
        out,
        "# HELP namidb_store_object_cap_waits_total Reads that waited for a per-object permit \
         of a pinned SST source: cap=range (NAMIDB_STORE_OBJECT_RANGE_READS page ranges and \
         coalesced spans) or cap=small (128 small reads)."
    );
    let _ = writeln!(out, "# TYPE namidb_store_object_cap_waits_total counter");
    for (cap, small) in [("range", false), ("small", true)] {
        let _ = writeln!(
            out,
            "namidb_store_object_cap_waits_total{{cap=\"{cap}\"}} {}",
            t::object_cap_waits(small).0
        );
    }
    let _ = writeln!(
        out,
        "# HELP namidb_store_object_cap_wait_seconds_total Time reads waited for a per-object permit."
    );
    let _ = writeln!(
        out,
        "# TYPE namidb_store_object_cap_wait_seconds_total counter"
    );
    for (cap, small) in [("range", false), ("small", true)] {
        let _ = writeln!(
            out,
            "namidb_store_object_cap_wait_seconds_total{{cap=\"{cap}\"}} {:.6}",
            t::object_cap_waits(small).1
        );
    }
    let eq = t::equality_confirmations();
    let _ = writeln!(
        out,
        "# HELP namidb_equality_confirmations_total Candidates labelled equality lookups read \
         back to confirm: confirmed, other_label (no live node of the label: the value belongs \
         to another label), other_value (another value or a filter), label_filtered (dropped by the \
         label sidecars before any record read; not counted in candidates)."
    );
    let _ = writeln!(out, "# TYPE namidb_equality_confirmations_total counter");
    for (outcome, value) in [
        ("candidates", eq.candidates),
        ("confirmed", eq.confirmed),
        ("other_label", eq.other_label),
        ("other_value", eq.other_value),
        ("label_filtered", eq.label_filtered),
    ] {
        let _ = writeln!(
            out,
            "namidb_equality_confirmations_total{{outcome=\"{outcome}\"}} {value}"
        );
    }
    let prefilter = namidb_storage::equality_label_prefilter_stats();
    let _ = writeln!(
        out,
        "# HELP namidb_equality_label_prefilter_total How the label prefilter of equality \
         candidates answered per SST: resident (label ids in memory), paged (label sidecar pages \
         read), skipped (not resident and too few candidates to read pages for)."
    );
    let _ = writeln!(out, "# TYPE namidb_equality_label_prefilter_total counter");
    for (answer, value) in [
        ("resident", prefilter.resident),
        ("paged", prefilter.paged),
        ("skipped", prefilter.skipped),
    ] {
        let _ = writeln!(
            out,
            "namidb_equality_label_prefilter_total{{answer=\"{answer}\"}} {value}"
        );
    }
    let (memo_hits, memo_kept) = namidb_storage::snapshot_bloom_memo_stats();
    let _ = writeln!(
        out,
        "# HELP namidb_snapshot_bloom_memo_total Bloom side-cars a statement's snapshot kept \
         itself because the shared cache would not (kept: an input of a compaction installed \
         after the snapshot was taken, or no cache), and lookups that memo answered (hit)."
    );
    let _ = writeln!(out, "# TYPE namidb_snapshot_bloom_memo_total counter");
    let _ = writeln!(
        out,
        "namidb_snapshot_bloom_memo_total{{outcome=\"hit\"}} {memo_hits}"
    );
    let _ = writeln!(
        out,
        "namidb_snapshot_bloom_memo_total{{outcome=\"kept\"}} {memo_kept}"
    );
}

fn render_commit_path(out: &mut String) {
    use std::fmt::Write as _;
    let counters: [(&str, &str, u64); 6] = [
        (
            "namidb_group_commit_pipelined_total",
            "Group commits made durable with the writer lock released.",
            namidb_storage::pipelined_commits(),
        ),
        (
            "namidb_group_commit_staged_during_io_records_total",
            "Records staged while an earlier group commit's I/O was in flight.",
            namidb_storage::records_staged_during_commit_io(),
        ),
        (
            "namidb_group_commit_pipeline_failures_total",
            "In-flight group commits that failed and dropped every staged row.",
            namidb_storage::pipeline_failures(),
        ),
        (
            "namidb_unique_point_seeds_total",
            "Unique-key checks seeded by sidecar point probes instead of a label scan.",
            namidb_storage::unique_point_seeds(),
        ),
        (
            "namidb_sidecar_probes_total",
            "Property-sidecar probes issued by point lookups (one per SST).",
            namidb_storage::sidecar_fanout::probes(),
        ),
        (
            "namidb_sidecar_concurrent_lookups_total",
            "Property lookups that probed several SST sidecars concurrently.",
            namidb_storage::sidecar_fanout::concurrent_lookups(),
        ),
    ];
    for (name, help, value) in counters {
        let _ = writeln!(out, "# HELP {name} {help}");
        let _ = writeln!(out, "# TYPE {name} counter");
        let _ = writeln!(out, "{name} {value}");
    }
    render_w10_commit_ack(out);
}

/// Warm-up states of `/v0/health`'s `warm` object, in exposition order.
const WARM_STATES: [&str; 5] = ["off", "warming", "warm", "failed", "timed_out"];

/// 3.8 W11 (W8's missing metric): the open-time warm-up of the open
/// namespaces (one in single-tenant mode). No namespace label, so no
/// user-controlled cardinality: namespaces counted by `warm` state, how
/// many answer `?ready=warm` with 200, and the longest time to readiness and
/// longest running warm-up among them.
pub(crate) fn render_warm_state(
    out: &mut String,
    reports: &[namidb_storage::warm_status::WarmReport],
) {
    use std::fmt::Write as _;
    let _ = writeln!(
        out,
        "# HELP namidb_warm_namespaces Open namespaces by warm-up state (the `warm.state` of /v0/health)."
    );
    let _ = writeln!(out, "# TYPE namidb_warm_namespaces gauge");
    for state in WARM_STATES {
        let n = reports.iter().filter(|r| r.state == state).count();
        let _ = writeln!(out, "namidb_warm_namespaces{{state=\"{state}\"}} {n}");
    }
    let ready = reports.iter().filter(|r| r.ready).count();
    let _ = writeln!(
        out,
        "# HELP namidb_warm_ready_namespaces Open namespaces whose /v0/health?ready=warm answers 200."
    );
    let _ = writeln!(out, "# TYPE namidb_warm_ready_namespaces gauge");
    let _ = writeln!(out, "namidb_warm_ready_namespaces {ready}");
    let ready_max = reports.iter().filter_map(|r| r.ready_ms).max().unwrap_or(0);
    let _ = writeln!(
        out,
        "# HELP namidb_warm_ready_seconds_max Longest time from open to readiness among the open namespaces that are ready."
    );
    let _ = writeln!(out, "# TYPE namidb_warm_ready_seconds_max gauge");
    let _ = writeln!(
        out,
        "namidb_warm_ready_seconds_max {:.3}",
        ready_max as f64 / 1e3
    );
    let warming_max = reports
        .iter()
        .filter(|r| !r.ready)
        .map(|r| r.elapsed_ms)
        .max()
        .unwrap_or(0);
    let _ = writeln!(
        out,
        "# HELP namidb_warm_warming_seconds_max Longest time an open namespace that is not ready yet has been warming."
    );
    let _ = writeln!(out, "# TYPE namidb_warm_warming_seconds_max gauge");
    let _ = writeln!(
        out,
        "namidb_warm_warming_seconds_max {:.3}",
        warming_max as f64 / 1e3
    );
    let background = reports.iter().filter(|r| r.background == "running").count();
    let _ = writeln!(
        out,
        "# HELP namidb_warm_background_namespaces Open namespaces with a background warm-up phase still running."
    );
    let _ = writeln!(out, "# TYPE namidb_warm_background_namespaces gauge");
    let _ = writeln!(out, "namidb_warm_background_namespaces {background}");
}

/// 3.8 W10: the body-acknowledged commit (`NAMIDB_COMMIT_ACK=body`).
fn render_w10_commit_ack(out: &mut String) {
    use std::fmt::Write as _;
    let ack = namidb_storage::commit_ack::commit_ack();
    let stats = namidb_storage::commit_ack::stats();
    let _ = writeln!(
        out,
        "# HELP namidb_commit_ack_mode Where write commits are acknowledged (1 on the active mode): \
         pointer = after the pointer create (two round trips), body = after the WAL segment and \
         manifest body (one round trip)."
    );
    let _ = writeln!(out, "# TYPE namidb_commit_ack_mode gauge");
    for mode in [
        namidb_storage::commit_ack::CommitAck::Pointer,
        namidb_storage::commit_ack::CommitAck::Body,
    ] {
        let _ = writeln!(
            out,
            "namidb_commit_ack_mode{{mode=\"{}\"}} {}",
            mode.as_str(),
            u8::from(mode == ack)
        );
    }
    let counters: [(&str, &str, u64); 3] = [
        (
            "namidb_commit_body_acks_total",
            "Write commits acknowledged after the WAL segment and manifest body alone.",
            stats.body_acks,
        ),
        (
            "namidb_commit_owed_pointer_retries_total",
            "Owed pointer creates retried after a store error.",
            stats.owed_retries,
        ),
        (
            "namidb_commit_owed_pointer_waits_total",
            "Commits, flushes or claims that found a pointer still owed and waited for it.",
            stats.owed_waits,
        ),
    ];
    for (name, help, value) in counters {
        let _ = writeln!(out, "# HELP {name} {help}");
        let _ = writeln!(out, "# TYPE {name} counter");
        let _ = writeln!(out, "{name} {value}");
    }
    let _ = writeln!(
        out,
        "# HELP namidb_commit_owed_pointers_total Owed pointers of body-acknowledged commits, by \
         outcome: published by this process, found published with the same bytes (a peer's repair \
         or a lost answer), or given up on (the session was poisoned; the next claim publishes it)."
    );
    let _ = writeln!(out, "# TYPE namidb_commit_owed_pointers_total counter");
    for (outcome, value) in [
        ("published", stats.owed_published),
        ("published_by_peer", stats.owed_published_by_peer),
        ("failed", stats.owed_failures),
    ] {
        let _ = writeln!(
            out,
            "namidb_commit_owed_pointers_total{{outcome=\"{outcome}\"}} {value}"
        );
    }
    let _ = writeln!(
        out,
        "# HELP namidb_commit_owed_pointer_wait_seconds_total Time spent waiting for owed pointers."
    );
    let _ = writeln!(
        out,
        "# TYPE namidb_commit_owed_pointer_wait_seconds_total counter"
    );
    let _ = writeln!(
        out,
        "namidb_commit_owed_pointer_wait_seconds_total {}",
        stats.owed_wait_seconds
    );
}

// 3.6 fd
/// Counters of the batched DELETE / DETACH DELETE route.
fn render_delete_batch(out: &mut String) {
    use std::fmt::Write as _;
    let delete = namidb_query::exec::delete_batch_stats();
    let incident = namidb_storage::read::incident_batch_stats();
    let _ = writeln!(
        out,
        "# HELP namidb_delete_batch_total DELETE operators run by the batched route, and the \
         nodes and relationships they deleted."
    );
    let _ = writeln!(out, "# TYPE namidb_delete_batch_total counter");
    for (kind, value) in [
        ("operators", delete.operators),
        ("nodes", delete.nodes),
        ("relationships", delete.edges),
    ] {
        let _ = writeln!(out, "namidb_delete_batch_total{{kind=\"{kind}\"}} {value}");
    }
    let _ = writeln!(
        out,
        "# HELP namidb_delete_incident_lookups_total Batched incident-edge discovery: calls, \
         keys covered, SSTs answered by one scan, and per-key SST lookups."
    );
    let _ = writeln!(out, "# TYPE namidb_delete_incident_lookups_total counter");
    for (kind, value) in [
        ("calls", incident.calls),
        ("keys", incident.keys),
        ("sst_scans", incident.sst_scans),
        ("sst_point_lookups", incident.sst_point_lookups),
    ] {
        let _ = writeln!(
            out,
            "namidb_delete_incident_lookups_total{{kind=\"{kind}\"}} {value}"
        );
    }
}

// 3.6 fmw
/// Concurrent auto-commit write statements (`crate::concurrent_write`).
fn render_concurrent_writes(out: &mut String) {
    use std::fmt::Write as _;
    let writes = crate::concurrent_write::metrics();
    let storage = namidb_storage::concurrent::stats();
    let _ = writeln!(
        out,
        "# HELP namidb_concurrent_writes_total Write statements executed against a fork and \
         applied by the writer (optimistic), and re-runs after a conflict."
    );
    let _ = writeln!(out, "# TYPE namidb_concurrent_writes_total counter");
    for (kind, value) in [
        ("optimistic", writes.optimistic),
        ("retries", writes.retries),
        ("forks", storage.forks),
        ("applied_ops", storage.applied_ops),
    ] {
        let _ = writeln!(
            out,
            "namidb_concurrent_writes_total{{kind=\"{kind}\"}} {value}"
        );
    }
    let _ = writeln!(
        out,
        "# HELP namidb_concurrent_write_conflicts_total Concurrent write statements whose reads \
         were written after their fork, by cause (late: found at the apply itself)."
    );
    let _ = writeln!(
        out,
        "# TYPE namidb_concurrent_write_conflicts_total counter"
    );
    for (cause, value) in writes
        .conflicts
        .iter()
        .copied()
        .chain([("late", writes.late_conflicts)])
    {
        let _ = writeln!(
            out,
            "namidb_concurrent_write_conflicts_total{{cause=\"{cause}\"}} {value}"
        );
    }
    let _ = writeln!(
        out,
        "# HELP namidb_concurrent_write_fallbacks_total Write statements run holding the writer \
         (3.5.5 path), by reason."
    );
    let _ = writeln!(
        out,
        "# TYPE namidb_concurrent_write_fallbacks_total counter"
    );
    for (reason, value) in &writes.fallbacks {
        let _ = writeln!(
            out,
            "namidb_concurrent_write_fallbacks_total{{reason=\"{reason}\"}} {value}"
        );
    }
    let _ = writeln!(
        out,
        "# HELP namidb_concurrent_writes_in_flight Write statements executing against a fork."
    );
    let _ = writeln!(out, "# TYPE namidb_concurrent_writes_in_flight gauge");
    let _ = writeln!(
        out,
        "namidb_concurrent_writes_in_flight {}",
        writes.in_flight
    );
    let _ = writeln!(
        out,
        "# HELP namidb_concurrent_write_log_evictions_total Footprint-log chunks evicted at its \
         key cap (their forks conflict)."
    );
    let _ = writeln!(
        out,
        "# TYPE namidb_concurrent_write_log_evictions_total counter"
    );
    let _ = writeln!(
        out,
        "namidb_concurrent_write_log_evictions_total {}",
        storage.log_evictions
    );
    let _ = writeln!(
        out,
        "# HELP namidb_group_commit_batches_total Group commits that acknowledged requests, the \
         requests they acknowledged, and the largest group."
    );
    let _ = writeln!(out, "# TYPE namidb_group_commit_batches_total counter");
    let _ = writeln!(
        out,
        "namidb_group_commit_batches_total {}",
        writes.group_batches
    );
    let _ = writeln!(
        out,
        "# TYPE namidb_group_commit_batch_members_total counter"
    );
    let _ = writeln!(
        out,
        "namidb_group_commit_batch_members_total {}",
        writes.group_batch_members
    );
    let _ = writeln!(out, "# TYPE namidb_group_commit_batch_max gauge");
    let _ = writeln!(
        out,
        "namidb_group_commit_batch_max {}",
        writes.group_batch_max
    );
}

// 3.6 fw2: statement lifecycle and admission counters
// ([`crate::statement`]).
fn render_statement_lifecycle(out: &mut String) {
    use std::fmt::Write as _;
    let counters: [(&str, &str, u64); 9] = [
        (
            "namidb_writes_cancelled_on_disconnect_total",
            "HTTP writes cancelled because their client left before they finished; none of \
             their work was committed.",
            crate::statement::writes_cancelled_on_disconnect(),
        ),
        (
            "namidb_writes_off_runtime_total",
            "Write statements whose apply ran on a blocking-pool thread instead of a runtime \
             worker.",
            crate::statement::writes_off_runtime(),
        ),
        (
            "namidb_group_commits_inline_total",
            "Group commits run by the writer-lock holder because the group window had passed \
             while the committer waited for the lock.",
            crate::statement::group_commits_inline(),
        ),
        (
            "namidb_trivial_reads_bypassed_total",
            "Storage-free reads (RETURN 1, RETURN $x) admitted without a read slot.",
            crate::statement::trivial_reads_bypassed(),
        ),
        (
            "namidb_point_reads_on_lane_total",
            "Bounded point reads admitted on the point-read lane because every read slot was \
             taken (NAMIDB_POINT_READ_SLOTS).",
            crate::statement::point_reads_on_lane(),
        ),
        (
            "namidb_short_reads_on_lane_total",
            "Anchored reads that recently ran short, admitted on the short-read lane because every \
             read slot was taken (NAMIDB_SHORT_READ_SLOTS, NAMIDB_SHORT_READ_MS).",
            crate::short_reads::short_reads_on_lane(),
        ),
        (
            "namidb_http_inline_reads_total",
            "HTTP reads whose recent runs were very short, run on the connection's runtime worker \
             instead of a thread of their own (NAMIDB_HTTP_INLINE_READ_US).",
            crate::inline_reads::inline_reads(),
        ),
        (
            "namidb_http_trivial_inline_reads_total",
            "HTTP trivial reads (storage-free, bounded expressions, small parameters) run on the \
             connection's runtime worker from their first run (3.8; also counted in \
             namidb_http_inline_reads_total).",
            crate::inline_reads::trivial_inline_reads(),
        ),
        (
            "namidb_packed_vector_params_total",
            "Packed ($f32_b64) vector parameters decoded from HTTP requests.",
            crate::statement::packed_vector_params(),
        ),
    ];
    for (name, help, value) in counters {
        let _ = writeln!(out, "# HELP {name} {help}");
        let _ = writeln!(out, "# TYPE {name} counter");
        let _ = writeln!(out, "{name} {value}");
    }
    // 3.6 r3-write (FIELD2-4): group-commit gathering.
    let (gathers, complete, wait_us, windows_skipped) = crate::group_gather::gather_stats();
    for (name, help, value) in [
        (
            "namidb_group_commit_gathers_total",
            "Pipelined group commits that waited for the writers they had just acknowledged \
             before sealing the next batch.",
            gathers,
        ),
        (
            "namidb_group_commit_gathers_complete_total",
            "Gathers that saw every acknowledged writer come back within their bound.",
            complete,
        ),
        (
            "namidb_group_commit_gather_wait_microseconds_total",
            "Time spent gathering, off the writer.",
            wait_us,
        ),
        (
            "namidb_group_commit_windows_skipped_total",
            "Group windows not waited because no statement was on its way to the group.",
            windows_skipped,
        ),
    ] {
        let _ = writeln!(out, "# HELP {name} {help}");
        let _ = writeln!(out, "# TYPE {name} counter");
        let _ = writeln!(out, "{name} {value}");
    }
}

// 3.6 c-text
/// Prefix completion under language analyzers and stop-word position gaps.
fn render_text_prefix_and_gaps(out: &mut String) {
    use std::fmt::Write as _;
    let (completion_terms, gap_phrases) = namidb_storage::text::c_text_counters();
    let _ = writeln!(
        out,
        "# HELP namidb_text_prefix_completion_terms_total Stems a trailing-* prefix admitted \
         beyond its own stem under a language analyzer."
    );
    let _ = writeln!(
        out,
        "# TYPE namidb_text_prefix_completion_terms_total counter"
    );
    let _ = writeln!(
        out,
        "namidb_text_prefix_completion_terms_total {completion_terms}"
    );
    let _ = writeln!(
        out,
        "# HELP namidb_text_stopword_gap_phrases_total Quoted phrases that kept a position gap \
         for a dropped stop word."
    );
    let _ = writeln!(out, "# TYPE namidb_text_stopword_gap_phrases_total counter");
    let _ = writeln!(out, "namidb_text_stopword_gap_phrases_total {gap_phrases}");
}

// 3.6 c-bolt: Bolt per-request timeouts and explicit-transaction statements
// ([`crate::bolt_timeout`]).
fn render_bolt_timeouts(out: &mut String) {
    use std::fmt::Write as _;
    let counters: [(&str, &str, u64); 4] = [
        (
            "namidb_bolt_tx_timeout_requests_total",
            "Bolt RUN/BEGIN requests whose tx_timeout set the statement's or the transaction's \
             timeout.",
            crate::bolt_timeout::timeout_requests(),
        ),
        (
            "namidb_bolt_tx_timeout_clamped_total",
            "Bolt tx_timeout requests above what the server allows, capped at its limit.",
            crate::bolt_timeout::timeout_clamped(),
        ),
        (
            "namidb_bolt_tx_expired_at_commit_total",
            "Bolt COMMITs refused because the transaction's tx_timeout had run out; nothing was \
             committed.",
            crate::bolt_timeout::tx_expired_at_commit(),
        ),
        (
            "namidb_bolt_tx_statements_off_runtime_total",
            "Bolt explicit-transaction statements that ran on a blocking-pool thread.",
            crate::bolt_timeout::tx_statements_off_runtime(),
        ),
    ];
    for (name, help, value) in counters {
        let _ = writeln!(out, "# HELP {name} {help}");
        let _ = writeln!(out, "# TYPE {name} counter");
        let _ = writeln!(out, "{name} {value}");
    }
}

// 3.6 c-plan
/// Work- and memory-bounding routes from [`namidb_query::exec::plan_limits`].
fn render_plan_limits(out: &mut String) {
    use std::fmt::Write as _;
    let c = namidb_query::exec::plan_limits::counters();
    let _ = writeln!(
        out,
        "# HELP namidb_plan_limit_route_total 3.6 routes that bound work before doing it \
         (subquery_limit_pushed: plans whose LIMIT moved below one-row subqueries; \
         expand_aggregate_streamed: aggregates that folded their Expand input as it was \
         produced; early_row_cap_refused: reads refused before running because their result \
         provably exceeded the row cap; expand_scan_targets: expands that resolved their \
         endpoints from one projected scan of the target label; \
         expand_scan_targets_abandoned: such scans skipped or dropped as too large; \
         in_param_sets_built / in_param_set_probes: long IN $list filters answered from a \
         per-statement hash set)."
    );
    let _ = writeln!(out, "# TYPE namidb_plan_limit_route_total counter");
    for (route, value) in [
        ("subquery_limit_pushed", c.subquery_limit_pushed),
        ("expand_aggregate_streamed", c.expand_aggregate_streamed),
        ("early_row_cap_refused", c.early_row_cap_refused),
        ("expand_scan_targets", c.expand_scan_targets),
        (
            "expand_scan_targets_abandoned",
            c.expand_scan_targets_abandoned,
        ),
        ("in_param_sets_built", c.in_param_sets_built),
        ("in_param_set_probes", c.in_param_set_probes),
    ] {
        let _ = writeln!(
            out,
            "namidb_plan_limit_route_total{{route=\"{route}\"}} {value}"
        );
    }
}

// 3.6 c-cold
static SINGLE_TENANT_WARM: [AtomicU64; 3] =
    [AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0)];

/// Count one single-tenant warm-up event (`started`, `warmed`, `failed`).
pub(crate) fn count_single_tenant_warm(outcome: &str) {
    let slot = match outcome {
        "started" => 0,
        "warmed" => 1,
        _ => 2,
    };
    SINGLE_TENANT_WARM[slot].fetch_add(1, Ordering::Relaxed);
}

/// Cold-path leftovers: the single-tenant warm-up, the statement-only read
/// lane and trim-first memory reclaims.
fn render_c_cold(out: &mut String) {
    use std::fmt::Write as _;
    let _ = writeln!(
        out,
        "# HELP namidb_single_tenant_warm_total Single-tenant open-time read-metadata warm-ups, by outcome."
    );
    let _ = writeln!(out, "# TYPE namidb_single_tenant_warm_total counter");
    for (outcome, slot) in [("started", 0), ("warmed", 1), ("failed", 2)] {
        let _ = writeln!(
            out,
            "namidb_single_tenant_warm_total{{outcome=\"{outcome}\"}} {}",
            SINGLE_TENANT_WARM[slot].load(Ordering::Relaxed)
        );
    }
    let _ = writeln!(
        out,
        "# HELP namidb_store_foreground_lane_reads_total Statement reads that took a statement-only \
         object-store permit because every shared read permit was held."
    );
    let _ = writeln!(
        out,
        "# TYPE namidb_store_foreground_lane_reads_total counter"
    );
    let _ = writeln!(
        out,
        "namidb_store_foreground_lane_reads_total {}",
        namidb_storage::store_limit::foreground_lane_reads()
    );
    // 3.7 o-replica
    let _ = writeln!(
        out,
        "# HELP namidb_store_follower_lane_reads_total Read replica follower reads (head checks, \
         version applies, leases) that took a follower-only object-store permit because every \
         shared read permit was held."
    );
    let _ = writeln!(out, "# TYPE namidb_store_follower_lane_reads_total counter");
    let _ = writeln!(
        out,
        "namidb_store_follower_lane_reads_total {}",
        namidb_storage::store_limit::follower_lane_reads()
    );
    let sidecars = namidb_storage::read::warm_sidecars::stats();
    let _ = writeln!(
        out,
        "# HELP namidb_sidecar_warm_trees_total Paged node sidecars (property, label, record \
         trees) the warm-ups read, by tier (navigation: header and internal levels; leaves)."
    );
    let _ = writeln!(out, "# TYPE namidb_sidecar_warm_trees_total counter");
    let _ = writeln!(
        out,
        "namidb_sidecar_warm_trees_total{{tier=\"navigation\"}} {}",
        sidecars.trees
    );
    let _ = writeln!(
        out,
        "namidb_sidecar_warm_trees_total{{tier=\"leaves\"}} {}",
        sidecars.leaf_trees
    );
    let _ = writeln!(
        out,
        "# HELP namidb_sidecar_warm_bytes_total Bytes the paged sidecar warm-up loaded, by tier."
    );
    let _ = writeln!(out, "# TYPE namidb_sidecar_warm_bytes_total counter");
    let _ = writeln!(
        out,
        "namidb_sidecar_warm_bytes_total{{tier=\"navigation\"}} {}",
        sidecars.navigation_bytes
    );
    let _ = writeln!(
        out,
        "namidb_sidecar_warm_bytes_total{{tier=\"leaves\"}} {}",
        sidecars.leaf_bytes
    );
    let _ = writeln!(
        out,
        "# HELP namidb_sidecar_warm_postings_total Short equality postings the warm-up loaded."
    );
    let _ = writeln!(out, "# TYPE namidb_sidecar_warm_postings_total counter");
    let _ = writeln!(
        out,
        "namidb_sidecar_warm_postings_total {}",
        sidecars.postings
    );
    let (trim_only, cleared) = crate::memory::reclaim_outcomes();
    let _ = writeln!(
        out,
        "# HELP namidb_memory_reclaim_passes_total Resident-memory reclaims, by what they did \
         (trim_only kept the read caches; shed evicted part of the elastic cache tiers)."
    );
    let _ = writeln!(out, "# TYPE namidb_memory_reclaim_passes_total counter");
    let _ = writeln!(
        out,
        "namidb_memory_reclaim_passes_total{{outcome=\"trim_only\"}} {trim_only}"
    );
    let _ = writeln!(
        out,
        "namidb_memory_reclaim_passes_total{{outcome=\"cleared\"}} {cleared}"
    );
    let _ = writeln!(
        out,
        "namidb_memory_reclaim_passes_total{{outcome=\"shed\"}} {}",
        crate::memory::reclaim_sheds()
    );
    let _ = writeln!(
        out,
        "# HELP namidb_allocator_prompt_return 1 while the allocator returns freed memory at once \
         (resident memory at 80% of NAMIDB_MEMORY_MAX_BYTES or more, until below 75%)."
    );
    let _ = writeln!(out, "# TYPE namidb_allocator_prompt_return gauge");
    let _ = writeln!(
        out,
        "namidb_allocator_prompt_return {}",
        u8::from(crate::memory::allocator_pressure_mode())
    );
    let _ = writeln!(
        out,
        "# HELP namidb_allocator_thread_returns_total Statements that handed their blocking \
         thread's free memory back when they ended, in prompt-return mode."
    );
    let _ = writeln!(out, "# TYPE namidb_allocator_thread_returns_total counter");
    let _ = writeln!(
        out,
        "namidb_allocator_thread_returns_total {}",
        crate::memory::allocator_thread_returns()
    );
}

// 3.6 c-v2
/// Parallel hybrid legs, member-scan code priming, re-rank read coalescing
/// and the full-text member mask.
fn render_search_tiers_c_v2(out: &mut String) {
    use std::fmt::Write as _;
    let legs = namidb_query::exec::parallel_legs::counters();
    let tiers = namidb_storage::search_tiers::counters();
    let _ = writeln!(
        out,
        "# HELP namidb_hybrid_legs_total Two-leg search.hybrid statements by how their legs ran \
         (parallel: the sparse leg on a second thread; spawn_failed: chosen but run inline)."
    );
    let _ = writeln!(out, "# TYPE namidb_hybrid_legs_total counter");
    for (mode, value) in [
        ("parallel", legs.parallel),
        ("sequential", legs.sequential),
        ("spawn_failed", legs.spawn_failed),
    ] {
        let _ = writeln!(out, "namidb_hybrid_legs_total{{mode=\"{mode}\"}} {value}");
    }
    // 3.8 S5
    let _ = writeln!(
        out,
        "# HELP namidb_search_hybrid_seconds Wall time of search.hybrid by part (dense and \
         sparse: from the start until that leg finished; hydrate: loading the fused results; \
         total: the whole procedure)."
    );
    let _ = writeln!(out, "# TYPE namidb_search_hybrid_seconds histogram");
    for (part, snapshot) in namidb_query::exec::parallel_legs::hybrid_part_seconds() {
        render_seconds_snapshot(
            out,
            "namidb_search_hybrid_seconds",
            &format!("part=\"{part}\""),
            &snapshot,
        );
    }
    let _ = writeln!(
        out,
        "# HELP namidb_vector_member_prime_total Member-search rounds by whether they primed \
         their code-tier blocks into the range cache first."
    );
    let _ = writeln!(out, "# TYPE namidb_vector_member_prime_total counter");
    for (outcome, value) in [
        ("primed", tiers.member_prime_rounds),
        ("over_budget", tiers.member_prime_over_budget),
    ] {
        let _ = writeln!(
            out,
            "namidb_vector_member_prime_total{{outcome=\"{outcome}\"}} {value}"
        );
    }
    let _ = writeln!(
        out,
        "# HELP namidb_vector_member_prime_bytes_total Code-tier bytes primed by member searches \
         (cache hits included)."
    );
    let _ = writeln!(out, "# TYPE namidb_vector_member_prime_bytes_total counter");
    let _ = writeln!(
        out,
        "namidb_vector_member_prime_bytes_total {}",
        tiers.member_prime_bytes
    );
    let _ = writeln!(
        out,
        "# HELP namidb_vector_rerank_coalesced_total Exact re-ranks that saved a dependent read \
         round (single_wave: every candidate in one read; unsplit: no wave smaller than a step)."
    );
    let _ = writeln!(out, "# TYPE namidb_vector_rerank_coalesced_total counter");
    for (kind, value) in [
        ("single_wave", tiers.rerank_single_wave),
        ("unsplit", tiers.rerank_unsplit),
    ] {
        let _ = writeln!(
            out,
            "namidb_vector_rerank_coalesced_total{{kind=\"{kind}\"}} {value}"
        );
    }
    let _ = writeln!(
        out,
        "# HELP namidb_text_member_mask_total Filtered full-text rankings restricted to the \
         filter's members inside the postings, by outcome."
    );
    let _ = writeln!(out, "# TYPE namidb_text_member_mask_total counter");
    for (outcome, value) in [
        ("served", tiers.text_member_mask_served),
        ("declined", tiers.text_member_mask_declined),
    ] {
        let _ = writeln!(
            out,
            "namidb_text_member_mask_total{{outcome=\"{outcome}\"}} {value}"
        );
    }
    let _ = writeln!(
        out,
        "# HELP namidb_text_member_mask_members_total Members the served member-mask rankings \
         were restricted to."
    );
    let _ = writeln!(out, "# TYPE namidb_text_member_mask_members_total counter");
    let _ = writeln!(
        out,
        "namidb_text_member_mask_members_total {}",
        tiers.text_member_mask_members
    );
}

// 3.6 c-t2b: the dead-build sweep a namespace open runs in the background
// (`namidb_storage::search_build::sweep_dead_jobs`).
pub(crate) fn render_build_open_sweep(out: &mut String) {
    use std::fmt::Write as _;
    let (runs, (jobs, objects, leases)) = namidb_storage::search_build::open_sweep_counters();
    let _ = writeln!(
        out,
        "# HELP namidb_search_build_open_sweeps_total Dead index build sweeps after a namespace \
         open, by outcome (clean: nothing under build/)."
    );
    let _ = writeln!(out, "# TYPE namidb_search_build_open_sweeps_total counter");
    for (outcome, value) in runs {
        let _ = writeln!(
            out,
            "namidb_search_build_open_sweeps_total{{outcome=\"{}\"}} {value}",
            outcome.label()
        );
    }
    for (name, help, value) in [
        (
            "namidb_search_build_open_sweep_jobs_total",
            "Dead index build jobs deleted by open sweeps.",
            jobs,
        ),
        (
            "namidb_search_build_open_sweep_objects_total",
            "build/ objects deleted by open sweeps.",
            objects,
        ),
        (
            "namidb_search_build_open_sweep_leases_total",
            "Build leases deleted by open sweeps.",
            leases,
        ),
    ] {
        let _ = writeln!(out, "# HELP {name} {help}");
        let _ = writeln!(out, "# TYPE {name} counter");
        let _ = writeln!(out, "{name} {value}");
    }
}

// 3.6 c-call
/// Procedures inside write statements, from
/// [`namidb_query::exec::procedure_writes`].
fn render_procedure_writes(out: &mut String) {
    use std::fmt::Write as _;
    let c = namidb_query::exec::procedure_writes::counters();
    let _ = writeln!(
        out,
        "# HELP namidb_procedure_write_total Procedures inside write statements \
         (after_write: a CALL that read the statement's own staged writes; fork_reads: a \
         procedure whose label or graph scan a concurrent-write statement recorded as a read; \
         fork_whole_graph: of those, recorded as a read of every node)."
    );
    let _ = writeln!(out, "# TYPE namidb_procedure_write_total counter");
    for (kind, value) in [
        ("after_write", c.after_write),
        ("fork_reads", c.fork_reads),
        ("fork_whole_graph", c.fork_whole_graph),
    ] {
        let _ = writeln!(
            out,
            "namidb_procedure_write_total{{kind=\"{kind}\"}} {value}"
        );
    }
}

// 3.6 c-write: concurrent-write memory and retake bounds, the staging
// backlog bound, any-type unique point seeds, the level-0 NDV fold, the
// min-version wait on a pending claim, oversized-body drains and compact
// JSON parameters.
fn render_c_write(out: &mut String) {
    use std::fmt::Write as _;
    let writes = crate::concurrent_write::metrics();
    let memory = namidb_storage::concurrent::memory_stats();
    let (seeded, declined) = namidb_storage::unique_point_seed_any_type_stats();
    let (claim_waits, claim_wait_timeouts) = crate::claim_wait::stats();
    let (tracking_maps, large_label_seeds) = namidb_storage::unique_staged_tracking_stats();
    let (room_waits, room_admitted) = crate::concurrent_write::room_wait_counts();
    let counters: [(&str, &str, u64); 23] = [
        (
            "namidb_concurrent_write_attempts_total",
            "Write statement attempts executed against a fork.",
            writes.attempts,
        ),
        (
            "namidb_concurrent_write_relocks_total",
            "Writer retakes after a fork attempt (at most one per attempt).",
            writes.relocks,
        ),
        (
            "namidb_concurrent_write_room_waits_total",
            "Statements that found no memory room for a fork and waited for it (3.7, \
             NAMIDB_CONCURRENT_WRITES_ROOM_WAIT).",
            room_waits,
        ),
        (
            "namidb_concurrent_write_room_waits_admitted_total",
            "Room waits that ended with room for the fork.",
            room_admitted,
        ),
        (
            "namidb_concurrent_write_relock_deadline_total",
            "Writer retakes that outlasted the optimistic share of the deadline and took the \
             ordinary lock wait instead.",
            writes.relock_deadline,
        ),
        (
            "namidb_concurrent_write_budget_stops_total",
            "Forks stopped because their staged rows or read set did not fit the statement's \
             memory budget or the process read-set cap.",
            memory.budget_stops,
        ),
        (
            "namidb_concurrent_write_scan_memo_notes_total",
            "Labels noted as needing an index population scan in a fork.",
            memory.scan_memo_notes,
        ),
        (
            "namidb_concurrent_write_scan_memo_expiries_total",
            "Population-scan memo entries that expired, so forks are tried on the label again.",
            memory.scan_memo_expiries,
        ),
        (
            "namidb_concurrent_write_scan_memo_probes_total",
            "Probe forks an expired population-scan memo entry let through, one at a time per \
             label.",
            memory.scan_memo_probes,
        ),
        (
            "namidb_staging_backlog_refusals_total",
            "Write statements refused (retryable) because too much was staged behind a commit \
             in flight.",
            namidb_storage::staging_backlog_refusals(),
        ),
        (
            "namidb_unique_point_seed_any_type_keys_total",
            "Unique keys other than a single String seeded from the equality sidecars.",
            seeded,
        ),
        (
            "namidb_unique_point_seed_any_type_declines_total",
            "Any-type unique point seeds the sidecars could not answer (label scan instead).",
            declined,
        ),
        (
            "namidb_unique_population_scans_total",
            "Label scans that loaded a unique map whole because no point seed could answer the \
             check.",
            namidb_storage::unique_population_scans(),
        ),
        (
            "namidb_unique_deferred_resets_total",
            "Memory-pressure resets of a unique index that waited for a unique check in flight.",
            namidb_storage::unique_deferred_resets(),
        ),
        (
            "namidb_unique_complete_maps_kept_total",
            "Complete unique maps a memory-pressure pass kept instead of dropping.",
            namidb_storage::unique_complete_maps_kept(),
        ),
        (
            "namidb_claimant_maps_kept_under_pressure_total",
            "Memory-pressure passes that kept the write-lookup maps of the buffered rows.",
            namidb_storage::property_index::claimants_kept_under_pressure(),
        ),
        (
            "namidb_unique_tracking_maps_total",
            "Unique maps created that record the keys of the staged rows.",
            tracking_maps,
        ),
        (
            "namidb_unique_large_label_seeds_total",
            "Unique point seeds taken past the per-batch seed limit because the label is too \
             large to scan.",
            large_label_seeds,
        ),
        (
            "namidb_manifest_ndv_sketches_folded_total",
            "Level-0 NDV sketches folded into a newer level-0 descriptor's sketch.",
            namidb_storage::ndv_fold::folded_sketches(),
        ),
        (
            "namidb_min_version_claim_waits_total",
            "Requests whose minimum version waited for the namespace's pending writer claim.",
            claim_waits,
        ),
        (
            "namidb_min_version_claim_wait_timeouts_total",
            "Minimum-version waits on a pending claim that reached their bound.",
            claim_wait_timeouts,
        ),
        (
            "namidb_http_oversize_body_drained_total",
            "Oversized HTTP request bodies read and discarded so the 413 reaches the client.",
            crate::http_oversize::drained(),
        ),
        (
            "namidb_http_compact_params_total",
            "HTTP requests whose parameters were parsed without a JSON value tree.",
            crate::json_params::compact_requests(),
        ),
    ];
    for (name, help, value) in counters {
        let _ = writeln!(out, "# HELP {name} {help}");
        let _ = writeln!(out, "# TYPE {name} counter");
        let _ = writeln!(out, "{name} {value}");
    }
    let (claimant_stops, claimant_charged) = namidb_storage::property_index::claimant_build_stats();
    let counters: [(&str, &str, u64); 2] = [
        (
            "namidb_claimant_build_stops_total",
            "Memtable claimant-map builds stopped mid-way by the statement's memory budget, \
             the process ceiling, a deadline or a cancel.",
            claimant_stops,
        ),
        (
            "namidb_claimant_build_charged_bytes_total",
            "Bytes memtable claimant-map builds charged to their statements' memory budgets.",
            claimant_charged,
        ),
    ];
    for (name, help, value) in counters {
        let _ = writeln!(out, "# HELP {name} {help}");
        let _ = writeln!(out, "# TYPE {name} counter");
        let _ = writeln!(out, "{name} {value}");
    }
    let (fork_reserved, fork_next) = crate::concurrent_write::fork_ledger_bytes();
    let gauges: [(&str, &str, u64); 7] = [
        (
            "namidb_flush_rows_in_flight_bytes",
            "Bytes of memtable rows a flush took out of the live memtable that are still held \
             (by a flush under the writer lock, or by concurrent-write forks that started \
             before the flush installed), process-wide.",
            namidb_storage::flush_rows_in_flight_bytes() as u64,
        ),
        (
            "namidb_concurrent_write_fork_reserved_bytes",
            "Bytes the concurrent-write forks in flight reserved at admission, process-wide.",
            fork_reserved as u64,
        ),
        (
            "namidb_concurrent_write_fork_expected_bytes",
            "Bytes the next concurrent-write fork reserves: the working set recent forks reached.",
            fork_next as u64,
        ),
        (
            "namidb_concurrent_write_log_keys",
            "Keys every concurrent-write footprint log of the process retains.",
            memory.log_keys as u64,
        ),
        (
            "namidb_concurrent_write_read_keys",
            "Keys every live concurrent-write fork read set holds.",
            memory.read_keys as u64,
        ),
        (
            "namidb_staging_during_commit_max_bytes",
            "Most bytes a writer stages behind a commit in flight (0 = unbounded).",
            namidb_storage::staging_during_commit_cap_bytes() as u64,
        ),
        (
            "namidb_staged_during_commit_bytes",
            "Bytes every writer stages behind a commit whose durable I/O is in flight.",
            namidb_storage::staged_during_commit_bytes() as u64,
        ),
    ];
    for (name, help, value) in gauges {
        let _ = writeln!(out, "# HELP {name} {help}");
        let _ = writeln!(out, "# TYPE {name} gauge");
        let _ = writeln!(out, "{name} {value}");
    }
}

// 3.6 c-int2
fn render_c_int2_counters(out: &mut String) {
    use std::fmt::Write as _;
    let (dropped_batches, abandoned) = namidb_storage::edge_row_settle_stats();
    let _ = writeln!(
        out,
        "# HELP namidb_relationship_row_settle_total Relationship rows a write operator had \
         not staged: batches dropped because staging them at a seal or commit failed \
         (dropped_batch), and unfinished statements whose rows were dropped before the next \
         statement (abandoned_statement)."
    );
    let _ = writeln!(out, "# TYPE namidb_relationship_row_settle_total counter");
    for (event, value) in [
        ("dropped_batch", dropped_batches),
        ("abandoned_statement", abandoned),
    ] {
        let _ = writeln!(
            out,
            "namidb_relationship_row_settle_total{{event=\"{event}\"}} {value}"
        );
    }
    let _ = writeln!(
        out,
        "# HELP namidb_compaction_input_ndv_fold_tolerated_total Compaction Nodes inputs \
         installed although a flush folded their NDV sketches into a newer level-0 holder \
         during the prepare."
    );
    let _ = writeln!(
        out,
        "# TYPE namidb_compaction_input_ndv_fold_tolerated_total counter"
    );
    let _ = writeln!(
        out,
        "namidb_compaction_input_ndv_fold_tolerated_total {}",
        namidb_storage::ndv_fold::fold_tolerated_inputs()
    );
}

// 3.6 cf-edges
/// Parallel-relationship guards added by the 3.6 cf-edges fixes.
fn render_cf_edges_counters(out: &mut String) {
    use std::fmt::Write as _;
    let (batch_refusals, kept_after_seal) = namidb_storage::parallel_staging_stats();
    let (preload_stops, scope_settles) = namidb_storage::edge_row_byte_bound_stats();
    let meta = namidb_storage::parallel_meta::stats();
    let _ = writeln!(
        out,
        "# HELP namidb_parallel_edges_guard_total Parallel-relationship guards: requests \
         refused by the batch-wide rewritten-bytes guard (batch_guard_refusal), types kept \
         pending after a commit for rows staged behind it (kept_after_seal), preloads that \
         stopped at the scope byte bound (preload_byte_stop), scope settles it forced \
         (scope_byte_settle), maintenance claims dropped with the metadata knob off \
         (meta_claim_dropped), and single-node reads sent to the property path because the \
         sidecars were too large to fetch for one read (narrow_fallback)."
    );
    let _ = writeln!(out, "# TYPE namidb_parallel_edges_guard_total counter");
    for (event, value) in [
        ("batch_guard_refusal", batch_refusals),
        ("kept_after_seal", kept_after_seal),
        ("preload_byte_stop", preload_stops),
        ("scope_byte_settle", scope_settles),
        ("meta_claim_dropped", meta.claims_dropped),
        ("narrow_fallback", meta.narrow_fallbacks),
    ] {
        let _ = writeln!(
            out,
            "namidb_parallel_edges_guard_total{{event=\"{event}\"}} {value}"
        );
    }
}

// 3.7 S2
fn render_flush_build_counters(out: &mut String) {
    use std::fmt::Write as _;
    let stats = namidb_storage::flush_pool::flush_build_stats();
    let secs = |micros: u64| micros as f64 / 1_000_000.0;
    for (name, kind, help, value) in [
        (
            "namidb_flush_builds_total",
            "counter",
            "Flushes whose SSTs and sidecars were built and uploaded.",
            stats.builds as f64,
        ),
        (
            "namidb_flush_build_rows_total",
            "counter",
            "Memtable rows those flushes covered.",
            stats.rows as f64,
        ),
        (
            "namidb_flush_build_seconds_total",
            "counter",
            "Time flushes spent encoding SSTs and sidecars (the pooled phase).",
            secs(stats.build_micros),
        ),
        (
            "namidb_flush_search_seconds_total",
            "counter",
            "Time flushes spent building search deltas.",
            secs(stats.search_micros),
        ),
        (
            "namidb_flush_upload_seconds_total",
            "counter",
            "Time flushes spent uploading their objects.",
            secs(stats.upload_micros),
        ),
        (
            "namidb_flush_build_max_seconds",
            "gauge",
            "The longest single flush SST/sidecar build phase since start.",
            secs(stats.max_build_micros),
        ),
        (
            "namidb_flush_build_threads",
            "gauge",
            "Threads one flush build may use (NAMIDB_FLUSH_BUILD_THREADS).",
            namidb_storage::flush_pool::flush_build_threads() as f64,
        ),
        (
            "namidb_flush_build_peak_threads",
            "gauge",
            "Most threads one flush build has had running at once since start.",
            namidb_storage::flush_pool::flush_build_peak_threads() as f64,
        ),
    ] {
        let _ = writeln!(out, "# HELP {name} {help}");
        let _ = writeln!(out, "# TYPE {name} {kind}");
        let _ = writeln!(out, "{name} {value}");
    }
}

// 3.6 cf-writes
fn render_cf_writes_counters(out: &mut String) {
    use std::fmt::Write as _;
    for (name, help, value) in [
        (
            "namidb_staging_request_exemptions_total",
            "Statements that staged past the staging-during-commit caps because they were \
             admitted behind the in-flight commit before (or had nothing staged ahead of them).",
            namidb_storage::staging_request_exemptions(),
        ),
        (
            "namidb_background_flush_parallel_seq_tolerated_total",
            "Off-lock flush installs kept although commits moved a parallel relationship \
             type's last WAL segment while the flush was built.",
            namidb_storage::flush_parallel_seq_tolerated(),
        ),
    ] {
        let _ = writeln!(out, "# HELP {name} {help}");
        let _ = writeln!(out, "# TYPE {name} counter");
        let _ = writeln!(out, "{name} {value}");
    }
}
