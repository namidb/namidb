//! 3.8 W6: the engine's refusal contract.
//!
//! Every error the engine answers carries a machine `code`, and the code
//! decides whether retrying the same request can help (`retryable`). A
//! retryable refusal says when to come back: `Retry-After` (seconds) on
//! HTTP plus `retry_after_ms` in the body, and `retry after N ms` at the end
//! of the Bolt message. A refusal that is not retryable never carries
//! either, so a client or proxy that retries on `Retry-After` does not
//! replay a request that fails the same way every time.
//!
//! * [`CONTRACT`] is the one table of codes: HTTP status, retryability, the
//!   Neo4j-shaped class Bolt reports, the GQLSTATUS family and the default
//!   `Retry-After`. `docs/error-contract.md` is written from it, and a test
//!   checks the two agree.
//! * [`Refusal`] builds one answer from a code: message, top-level fields,
//!   a `details` object (gate, reason, queued_ms, executed_ms, timeout_ms,
//!   queue_depth, drain_per_s, eta_ms, ...) and an optional `Retry-After`
//!   estimate. [`Refusal::into_response`] and [`Refusal::into_bolt`] render
//!   it for each protocol.
//! * [`exec_refusal`] classifies an executor error, using what the server
//!   knows about the statement ([`ExecContext`]): when it was admitted, and
//!   whether its deadline passed while it waited for a shared resource
//!   (a [`namidb_storage::op_timing::StopNote`]) rather than while it ran.
//! * [`normalize`] is a response layer over every HTTP route: it adds
//!   `retryable` (and a code for an uncoded 5xx) to error bodies built
//!   elsewhere, synthesizes the body of the request-timeout 408, and makes
//!   the `Retry-After` header present exactly when the body says
//!   `retryable: true`.
//! * The read queue's drain rate ([`drain_per_s`]) sizes the `Retry-After`
//!   of an `overloaded` refusal: the time the reads queued now need to
//!   drain at the rate reads have been finishing, within 1-30 s plus up to
//!   20% jitter so refused clients do not come back in one wave.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;
use std::time::{Duration, Instant};

use axum::http::{header, HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use namidb_bolt::BackendError;
use namidb_query::exec::ExecError;
use namidb_storage::op_timing::{StopKind, StopNote};

/// Neo4j-shaped classes used below.
const TRANSIENT: &str = "Neo.TransientError.General.DatabaseUnavailable";
const TIMED_OUT: &str = "Neo.ClientError.Transaction.TransactionTimedOut";
const RESOURCE_LIMIT: &str = "Neo.ClientError.Statement.ResourceLimitExceeded";
const UNKNOWN: &str = "Neo.DatabaseError.General.UnknownError";
const TERMINATED: &str = "Neo.TransientError.Transaction.Terminated";

/// One machine code of the contract.
#[derive(Debug)]
pub(crate) struct CodeContract {
    pub code: &'static str,
    /// HTTP status (see [`Self::status`]).
    pub http_status: u16,
    /// Whether the same request can succeed later. Exactly the codes with
    /// `retryable` carry `Retry-After`.
    pub retryable: bool,
    /// The Neo4j-shaped class: the HTTP body's `neo4j_code` and the Bolt
    /// FAILURE code. Only retryable codes use a `TransientError` class
    /// (drivers retry those on their own), except `cancelled`, which keeps
    /// Neo4j's `Transaction.Terminated` convention.
    pub neo4j_code: &'static str,
    /// GQLSTATUS family (HTTP body `gql_status`).
    pub gql_status: &'static str,
    /// `Retry-After` when the refusing site has no estimate of its own.
    pub default_retry_after: Duration,
    /// Whether the Bolt message starts with `[code] ` (refusals; statement
    /// errors such as a syntax error keep their plain message).
    pub bolt_tag: bool,
    /// One line for the documentation table (`docs/error-contract.md`,
    /// checked by a test).
    #[cfg_attr(not(test), allow(dead_code))]
    pub meaning: &'static str,
}

#[allow(clippy::too_many_arguments)]
const fn row(
    code: &'static str,
    status: u16,
    retryable: bool,
    neo4j_code: &'static str,
    gql_status: &'static str,
    retry_after_ms: u64,
    bolt_tag: bool,
    meaning: &'static str,
) -> CodeContract {
    CodeContract {
        code,
        http_status: status,
        retryable,
        neo4j_code,
        gql_status,
        default_retry_after: Duration::from_millis(retry_after_ms),
        bolt_tag,
        meaning,
    }
}

impl CodeContract {
    pub(crate) fn status(&self) -> StatusCode {
        StatusCode::from_u16(self.http_status).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR)
    }
}

/// The contract table. Codes are stable strings; new ones are additive.
pub(crate) const CONTRACT: &[CodeContract] = &[
    // ── load and waiting ────────────────────────────────────────────────
    row("overloaded", 503, true, TRANSIENT, "53000", 2_000, true,
        "No read slot (or scan permit) within the admission window, refused at once because the queue's drain rate says none would free up in time or the queue is at its bound, or the deadline passed while the statement queued for a shared resource (details.reason: window, expected_wait, queue_full or deadline_in_queue; details.gate; HTTP gate http when the request cap is full). Retry-After from the queue's drain rate, 1-30 s plus up to 20% jitter."),
    row("memory_pressure", 503, true, TRANSIENT, "53000", 2_000, true,
        "The process memory ceiling or the shared query working-memory pool is full, at admission or while running, or live memory outside the caches stayed at its read bound for the whole admission window (details.reason: live_memory), or the statement could not be admitted to planning within its window (details.reason: planning). Retry-After: the average statement time plus the next reclaim, 1-30 s."),
    row("warming", 503, true, TRANSIENT, "53000", 5_000, true,
        "The deadline passed while the statement waited on a shared warm-up build that is really running (details.what, eta_ms), or /v0/health?ready=warm was asked while the namespace's open-time warm-up still holds readiness (details.what namespace_warm_up, waiting_for, elapsed_ms, max_wait_ms; body.warm). Retry-After: for a statement at least as long as the build has already run, 1-60 s; for the probe 0.1-5 s, never past NAMIDB_READY_MAX_WAIT."),
    row("index_building", 503, true, TRANSIENT, "53000", 5_000, true,
        "A vector search whose index is still building ran out of time on the exact scan it fell back to."),
    row("timeout", 504, false, TIMED_OUT, "57014", 0, true,
        "The statement ran out of its time limit while executing (details: queued_ms, executed_ms, timeout_ms). Retrying the same statement times out again."),
    row("request_timeout", 408, false, TIMED_OUT, "57014", 0, true,
        "The HTTP request ceiling (NAMIDB_HTTP_REQUEST_TIMEOUT) passed before the handler answered. A write may still have been applied."),
    // ── deterministic budgets ───────────────────────────────────────────
    row("query_too_expensive", 422, false, RESOURCE_LIMIT, "54000", 0, true,
        "The statement's cost, known before execution, exceeds a configured bound (details.estimate, limit, setting). Change the statement."),
    row("query_memory_limit", 413, false, RESOURCE_LIMIT, "54000", 0, true,
        "The statement's own working-memory budget was exceeded."),
    row("row_cap", 413, false, RESOURCE_LIMIT, "54000", 0, true,
        "An operator materialised more rows than the configured row cap."),
    row("search_workspace_capacity", 413, false, RESOURCE_LIMIT, "54000", 0, true,
        "One search needs more than the whole search workspace pool (NAMIDB_SEARCH_WORKSPACE_MAX_BYTES)."),
    row("search_result_limit", 413, false, RESOURCE_LIMIT, "54000", 0, true,
        "A search's result would exceed its byte limit."),
    row("search_document_limit", 413, false, RESOURCE_LIMIT, "54000", 0, true,
        "A document is larger than the exact full-text fallback accepts."),
    row("search_index_cache_capacity", 500, false, UNKNOWN, "50N42", 0, true,
        "A search index is larger than the cache configured to hold it: a configuration problem, not load."),
    // ── writes ──────────────────────────────────────────────────────────
    row("writer_busy", 503, true, TRANSIENT, "53000", 2_000, true,
        "The write lock was not acquired within the writer lock bound; nothing was applied (applied: false)."),
    row("writer_unavailable", 503, true, TRANSIENT, "53000", 2_000, true,
        "This engine does not hold the namespace's writer claim; nothing was applied (applied: false). A fenced or reopening writer answers storage_error."),
    row("write_stall_l0", 503, true, TRANSIENT, "53000", 2_000, true,
        "Writes are paused while compaction catches up with the L0 bound. Retry-After from the running compaction pass."),
    row("write_rolled_back", 503, true, TRANSIENT, "53000", 1_000, true,
        "A grouped write whose staged rows were dropped before any commit; nothing was applied."),
    row("write_backlog", 503, true, TRANSIENT, "53000", 1_000, true,
        "A write staged behind a commit whose I/O is slow; nothing was applied."),
    row("commit_outcome_unknown", 500, false, UNKNOWN, "50N42", 0, true,
        "The store left the commit's outcome ambiguous: the write may be durable (committed: \"unknown\"). Never retried automatically."),
    row("storage_degraded", 507, false, UNKNOWN, "50N42", 0, true,
        "Local persistence (spool disk) is full or unwritable: writes are refused until an operator fixes it; reads keep serving."),
    row("constraint", 409, false, "Neo.ClientError.Schema.ConstraintValidationFailed", "23000", 0, false,
        "A schema constraint (for example a unique property) was violated."),
    row("relationship_limit", 409, false, RESOURCE_LIMIT, "54000", 0, false,
        "A pair of nodes already holds NAMIDB_PARALLEL_EDGES_MAX_PER_PAIR relationships of the type."),
    // ── namespaces, replicas, storage ───────────────────────────────────
    row("namespace_unavailable", 503, true, TRANSIENT, "53000", 2_000, true,
        "The namespace could not be opened right now, or was evicted while the request waited for it."),
    row("namespace_not_found", 404, false, "Neo.ClientError.Database.DatabaseNotFound", "22000", 0, false,
        "The namespace does not exist."),
    row("unsupported_storage_format", 409, false, UNKNOWN, "50N42", 0, true,
        "The namespace is in a storage format this build cannot open."),
    row("not_primary", 421, false, "Neo.ClientError.Cluster.NotALeader", "08000", 0, false,
        "A write sent to a read replica: send it to the primary."),
    row("replica_behind", 503, true, TRANSIENT, "53000", 1_000, true,
        "The replica is below the requested minimum version: retry, or read from the primary."),
    row("replica_stale", 503, true, TRANSIENT, "53000", 2_000, true,
        "The replica could not confirm the latest version recently: retry, or read from the primary."),
    row("storage_error", 500, true, TRANSIENT, "53000", 1_000, true,
        "An object-store or file-system request failed, or the writer lost its manifest race: transient."),
    row("internal_error", 500, false, UNKNOWN, "50N42", 0, true,
        "A failure retrying will not fix (corruption, an invariant, a format the build cannot read)."),
    row("unavailable", 503, true, TRANSIENT, "53000", 2_000, true,
        "Any other temporary refusal (an operator route already busy, for example)."),
    row("rate_limited", 429, true, TRANSIENT, "53000", 1_000, true,
        "A request rate or concurrency limit in front of the engine."),
    // ── statement errors ────────────────────────────────────────────────
    row("cancelled", 409, false, TERMINATED, "57014", 0, false,
        "An administrator cancelled the statement (Bolt keeps Neo4j's Transaction.Terminated class)."),
    row("parse_error", 400, false, "Neo.ClientError.Statement.SyntaxError", "42001", 0, false,
        "The statement does not parse."),
    row("plan_error", 400, false, "Neo.ClientError.Statement.SemanticError", "42000", 0, false,
        "The statement parses but cannot be planned."),
    row("unsupported", 400, false, "Neo.ClientError.Statement.NotSupported", "0A000", 0, false,
        "A feature the engine does not implement."),
    row("eval_error", 400, false, "Neo.ClientError.Statement.ArgumentError", "22000", 0, false,
        "A runtime evaluation error (type mismatch, missing parameter, division by zero)."),
];

/// The contract of `code`, `None` for a code outside the table.
pub(crate) fn lookup(code: &str) -> Option<&'static CodeContract> {
    CONTRACT.iter().find(|row| row.code == code)
}

fn contract(code: &'static str) -> &'static CodeContract {
    lookup(code).unwrap_or_else(|| {
        debug_assert!(false, "refusal code {code} is not in the contract table");
        lookup("internal_error").expect("internal_error is in the table")
    })
}

/// The code an uncoded error body of `status` is given by [`normalize`].
fn fallback_code(status: StatusCode) -> Option<&'static str> {
    match status.as_u16() {
        408 => Some("request_timeout"),
        429 => Some("rate_limited"),
        500 => Some("internal_error"),
        503 => Some("unavailable"),
        504 => Some("timeout"),
        507 => Some("storage_degraded"),
        _ => None,
    }
}

// ── the drain-rate estimate ─────────────────────────────────────────────

/// Reads that released their admission since start.
static DRAINED: AtomicU64 = AtomicU64::new(0);

/// Held by an admitted read; counts it as drained when dropped.
#[derive(Debug)]
pub(crate) struct DrainTick(());

impl DrainTick {
    pub(crate) fn new() -> Self {
        Self(())
    }
}

impl DrainTick {
    /// The admission was given back unused (rW67-4): not a drained read.
    pub(crate) fn disarm(self) {
        std::mem::forget(self);
    }
}

impl Drop for DrainTick {
    fn drop(&mut self) {
        DRAINED.fetch_add(1, Ordering::Relaxed);
        // 3.8 W7: the saturated-drain meter behind the early refusals.
        crate::admission::note_drained();
    }
}

struct DrainSampler {
    at: Instant,
    drained: u64,
    /// Exponentially weighted reads per second (time constant
    /// [`DRAIN_TAU`]); `None` until a first interval was measured.
    rate: Option<f64>,
}

static SAMPLER: Mutex<Option<DrainSampler>> = Mutex::new(None);

/// Shortest interval a rate sample spans.
const DRAIN_MIN_INTERVAL: Duration = Duration::from_millis(250);
/// Time constant of the drain-rate average.
const DRAIN_TAU: Duration = Duration::from_secs(2);

/// Update the drain-rate estimate. Called whenever a read has to queue and
/// whenever a refusal is built, so the estimate covers the moments that
/// matter; never blocks (a contended sampler skips the update).
pub(crate) fn sample_drain() {
    sample_drain_at(Instant::now(), DRAINED.load(Ordering::Relaxed));
}

fn sample_drain_at(now: Instant, drained: u64) {
    let Ok(mut sampler) = SAMPLER.try_lock() else {
        return;
    };
    match sampler.as_mut() {
        None => {
            *sampler = Some(DrainSampler {
                at: now,
                drained,
                rate: None,
            })
        }
        Some(state) => {
            let dt = now.saturating_duration_since(state.at);
            if dt < DRAIN_MIN_INTERVAL {
                return;
            }
            let instant = drained.saturating_sub(state.drained) as f64 / dt.as_secs_f64();
            // An interval much longer than the time constant (an idle
            // stretch) replaces the average instead of diluting it.
            let alpha = 1.0 - (-dt.as_secs_f64() / DRAIN_TAU.as_secs_f64()).exp();
            state.rate = Some(match state.rate {
                Some(previous) => alpha * instant + (1.0 - alpha) * previous,
                None => instant,
            });
            state.at = now;
            state.drained = drained;
        }
    }
}

/// Reads per second leaving the admission queue recently, `None` before a
/// first measurement.
pub(crate) fn drain_per_s() -> Option<f64> {
    sample_drain();
    SAMPLER
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .as_ref()
        .and_then(|state| state.rate)
}

/// Up to 20% extra, from the clock's low bits: enough to spread a wave of
/// refused clients without a random-number dependency.
fn jitter(base: Duration) -> Duration {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.subsec_nanos())
        .unwrap_or(0);
    let fraction = f64::from(nanos % 1_000) / 1_000.0 * 0.2;
    base.mul_f64(1.0 + fraction)
}

/// The queue state behind an `overloaded` Retry-After.
#[derive(Debug, Clone, Copy)]
pub(crate) struct QueueEstimate {
    pub depth: usize,
    pub drain_per_s: Option<f64>,
    /// Time for the queue to drain at that rate.
    pub eta: Option<Duration>,
    pub retry_after: Duration,
}

/// Retry-After bounds of an `overloaded` refusal.
const OVERLOAD_RETRY_MIN: Duration = Duration::from_secs(1);
const OVERLOAD_RETRY_MAX: Duration = Duration::from_secs(30);

/// Estimate the queue's drain time now.
pub(crate) fn queue_estimate() -> QueueEstimate {
    queue_estimate_from(namidb_storage::load::queued_reads(), drain_per_s())
}

fn queue_estimate_from(depth: usize, drain_per_s: Option<f64>) -> QueueEstimate {
    let eta = match drain_per_s {
        Some(rate) if rate > 0.0 => Some(Duration::from_secs_f64(depth as f64 / rate)),
        // Reads queued and none finished over the averaging window: the
        // slots are held by long statements.
        Some(_) if depth > 0 => Some(OVERLOAD_RETRY_MAX),
        Some(_) => Some(Duration::ZERO),
        None => None,
    };
    let base = match eta {
        Some(eta) => eta.clamp(OVERLOAD_RETRY_MIN, OVERLOAD_RETRY_MAX),
        None => contract("overloaded").default_retry_after,
    };
    QueueEstimate {
        depth,
        drain_per_s,
        eta,
        retry_after: jitter(base),
    }
}

/// Retry-After of a `memory_pressure` refusal: the average time a read
/// holds its slot now (Little's law: admitted reads over the drain rate),
/// which is when running statements give memory back, plus the 500 ms
/// reclaim watchdog; 1-30 s.
pub(crate) fn memory_retry_after() -> Duration {
    let admitted = namidb_storage::load::admitted_reads() as f64;
    let base = match drain_per_s() {
        Some(rate) if rate > 0.0 => {
            Duration::from_secs_f64(admitted / rate) + Duration::from_millis(500)
        }
        _ => contract("memory_pressure").default_retry_after,
    };
    jitter(base.clamp(Duration::from_secs(1), Duration::from_secs(30)))
}

// ── one refusal ─────────────────────────────────────────────────────────

/// Marker on a response built by [`Refusal::into_response`]: [`normalize`]
/// leaves it alone.
#[derive(Clone, Copy, Debug)]
struct Normalized;

/// One answer of the contract (see the module docs).
#[derive(Debug)]
pub(crate) struct Refusal {
    contract: &'static CodeContract,
    message: String,
    retry_after: Option<Duration>,
    fields: serde_json::Map<String, serde_json::Value>,
    details: serde_json::Map<String, serde_json::Value>,
}

impl Refusal {
    pub(crate) fn new(code: &'static str, message: impl Into<String>) -> Self {
        Self {
            contract: contract(code),
            message: message.into(),
            retry_after: None,
            fields: serde_json::Map::new(),
            details: serde_json::Map::new(),
        }
    }

    pub(crate) fn code(&self) -> &'static str {
        self.contract.code
    }

    #[cfg(test)]
    pub(crate) fn status(&self) -> StatusCode {
        self.contract.status()
    }

    #[cfg(test)]
    pub(crate) fn retryable(&self) -> bool {
        self.contract.retryable
    }

    /// `prefix: message`.
    pub(crate) fn prefixed(mut self, prefix: &str) -> Self {
        self.message = format!("{prefix}: {}", self.message);
        self
    }

    /// A top-level body field (`committed`, `applied`, `l0_files`, ...).
    pub(crate) fn field(mut self, key: &str, value: impl Into<serde_json::Value>) -> Self {
        self.fields.insert(key.to_string(), value.into());
        self
    }

    /// A field of the body's `details` object.
    pub(crate) fn detail(mut self, key: &str, value: impl Into<serde_json::Value>) -> Self {
        self.details.insert(key.to_string(), value.into());
        self
    }

    /// The site's own Retry-After estimate (ignored unless retryable).
    pub(crate) fn retry_after(mut self, after: Duration) -> Self {
        self.retry_after = Some(after);
        self
    }

    /// The queue state of an `overloaded` refusal, and its Retry-After.
    pub(crate) fn with_queue(self, estimate: QueueEstimate) -> Self {
        let mut refusal = self
            .detail("queue_depth", estimate.depth)
            .retry_after(estimate.retry_after);
        if let Some(rate) = estimate.drain_per_s {
            refusal = refusal.detail("drain_per_s", (rate * 10.0).round() / 10.0);
        }
        if let Some(eta) = estimate.eta {
            refusal = refusal.detail("eta_ms", duration_ms(eta));
        }
        refusal
    }

    /// The Retry-After this refusal carries, `None` when not retryable.
    pub(crate) fn effective_retry_after(&self) -> Option<Duration> {
        self.contract.retryable.then(|| {
            self.retry_after
                .unwrap_or(self.contract.default_retry_after)
                .max(Duration::from_millis(1))
        })
    }

    /// The JSON body.
    pub(crate) fn body(&self) -> serde_json::Value {
        let mut body = serde_json::Map::new();
        body.insert("error".into(), self.message.clone().into());
        body.insert("code".into(), self.contract.code.into());
        body.insert("neo4j_code".into(), self.contract.neo4j_code.into());
        body.insert("gql_status".into(), self.contract.gql_status.into());
        body.insert("retryable".into(), self.contract.retryable.into());
        if let Some(after) = self.effective_retry_after() {
            body.insert("retry_after_ms".into(), duration_ms(after).into());
        }
        for (key, value) in &self.fields {
            body.insert(key.clone(), value.clone());
        }
        if !self.details.is_empty() {
            body.insert("details".into(), self.details.clone().into());
        }
        serde_json::Value::Object(body)
    }

    pub(crate) fn into_response(self) -> Response {
        let mut response = (self.contract.status(), axum::Json(self.body())).into_response();
        if let Some(after) = self.effective_retry_after() {
            response
                .headers_mut()
                .insert(header::RETRY_AFTER, retry_after_header(after));
        }
        response.extensions_mut().insert(Normalized);
        response
    }

    /// The Bolt FAILURE: the class from the table, the message tagged with
    /// `[code] ` for refusals and ending with `retry after N ms` when
    /// retryable.
    pub(crate) fn into_bolt(self) -> BackendError {
        let mut message = if self.contract.bolt_tag {
            format!("[{}] {}", self.contract.code, self.message)
        } else {
            self.message.clone()
        };
        if let Some(after) = self.effective_retry_after() {
            message.push_str(&format!("; retry after {} ms", duration_ms(after)));
        }
        bolt_error(self.contract.neo4j_code, message)
    }
}

/// The Bolt error variant whose FAILURE code is `neo4j_code`.
fn bolt_error(neo4j_code: &str, message: String) -> BackendError {
    match neo4j_code {
        TRANSIENT => BackendError::Storage(message),
        TIMED_OUT => BackendError::Timeout(message),
        RESOURCE_LIMIT => BackendError::ResourceLimit(message),
        TERMINATED => BackendError::Cancelled(message),
        "Neo.ClientError.Cluster.NotALeader" => BackendError::NotALeader(message),
        "Neo.ClientError.Schema.ConstraintValidationFailed" => BackendError::Constraint(message),
        "Neo.ClientError.Statement.SyntaxError" => BackendError::Syntax(message),
        "Neo.ClientError.Statement.SemanticError" => BackendError::Semantic(message),
        "Neo.ClientError.Statement.NotSupported" => BackendError::Unsupported(message),
        "Neo.ClientError.Statement.ArgumentError" => BackendError::Eval(message),
        _ => BackendError::Other(message),
    }
}

fn duration_ms(d: Duration) -> u64 {
    u64::try_from(d.as_millis()).unwrap_or(u64::MAX)
}

/// `Retry-After` in whole seconds, rounded up, at least 1.
fn retry_after_header(after: Duration) -> HeaderValue {
    let secs = after.as_millis().div_ceil(1000).max(1);
    HeaderValue::from(u64::try_from(secs).unwrap_or(u64::MAX))
}

// ── executor errors ─────────────────────────────────────────────────────

/// What the server knows about a failed statement beyond its error.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct ExecContext {
    /// Admission and execution times of a read (504 details).
    pub timing: Option<ReadTiming>,
    /// Why the deadline passed, when it passed in a wait.
    pub stop: Option<StopNote>,
}

impl ExecContext {
    /// The stop note of the statement in scope (its registered trace).
    pub(crate) fn current() -> Self {
        Self {
            timing: None,
            stop: namidb_storage::op_timing::current_trace().and_then(|trace| trace.stop()),
        }
    }

    pub(crate) fn with_timing(mut self, timing: ReadTiming) -> Self {
        self.timing = Some(timing);
        self
    }
}

/// How a read's time limit was spent.
#[derive(Debug, Clone, Copy)]
pub(crate) struct ReadTiming {
    /// From arrival to admission.
    pub queued: Duration,
    /// From admission to the failure.
    pub executed: Duration,
    /// The statement's time limit.
    pub timeout: Duration,
}

impl ReadTiming {
    /// Timing of a read that arrived at `arrived`, was admitted at
    /// `admitted` and failed now.
    pub(crate) fn since(arrived: Instant, admitted: Instant, timeout: Duration) -> Self {
        Self {
            queued: admitted.saturating_duration_since(arrived),
            executed: admitted.elapsed(),
            timeout,
        }
    }
}

fn is_timeout(e: &ExecError) -> bool {
    matches!(
        e,
        ExecError::Timeout | ExecError::Storage(namidb_storage::Error::Timeout)
    )
}

/// Storage errors a retry can outlast: the store or the file system failed
/// a request, or the writer lost a race it recovers from by reopening.
fn storage_is_transient(e: &namidb_storage::Error) -> bool {
    use namidb_storage::Error as E;
    matches!(
        e,
        E::ObjectStore(_)
            | E::Io(_)
            | E::ManifestCommitCas { .. }
            | E::PointerResolveStale
            | E::Fenced { .. }
            | E::ManifestNotFound(_)
            | E::StagingBacklog { .. }
            // A poisoned writer reports itself as a precondition; the
            // retry lands on the reopened session.
            | E::Precondition(_)
    )
}

/// Classify an executor error (see [`ExecContext`]). The message is the
/// error's own text; callers add their prefix.
pub(crate) fn exec_refusal(e: &ExecError, ctx: &ExecContext) -> Refusal {
    use namidb_storage::Error as E;
    if is_timeout(e) {
        return timeout_refusal(e, ctx);
    }
    let message = e.to_string();
    match e {
        ExecError::IndexBuilding(_) => Refusal::new("index_building", message),
        ExecError::Cancelled | ExecError::Storage(E::Cancelled) => {
            Refusal::new("cancelled", message)
        }
        ExecError::RowCap(cap) => Refusal::new("row_cap", message).detail("limit", *cap),
        e if crate::is_commit_outcome_unknown(e) => {
            Refusal::new(crate::COMMIT_OUTCOME_UNKNOWN_CODE, message).field("committed", "unknown")
        }
        ExecError::Runtime(m) if m == crate::GROUP_ROWS_DROPPED => {
            Refusal::new("write_rolled_back", m.clone()).field("applied", false)
        }
        ExecError::MemoryLimit(exceeded) if exceeded.is_transient() => {
            Refusal::new("memory_pressure", message)
                .detail("reason", "query_pool")
                .retry_after(memory_retry_after())
        }
        ExecError::MemoryLimit(_) => Refusal::new("query_memory_limit", message),
        ExecError::Constraint(_) => Refusal::new("constraint", message),
        ExecError::Storage(E::CacheCapacity {
            required_bytes,
            capacity_bytes,
            ..
        }) => Refusal::new("search_index_cache_capacity", message)
            .detail("required_bytes", *required_bytes)
            .detail("capacity_bytes", *capacity_bytes),
        ExecError::Storage(E::StagingBacklog { .. }) => {
            Refusal::new("write_backlog", message).field("applied", false)
        }
        ExecError::Storage(E::QueryWorkspaceExceeded {
            required_bytes,
            capacity_bytes,
            ..
        }) => Refusal::new("search_workspace_capacity", message)
            .detail("required_bytes", *required_bytes)
            .detail("capacity_bytes", *capacity_bytes)
            .detail("setting", "NAMIDB_SEARCH_WORKSPACE_MAX_BYTES"),
        ExecError::Storage(E::SearchQueryTooExpensive {
            measure,
            value,
            limit,
            setting,
            ..
        }) => Refusal::new("query_too_expensive", message)
            .detail(
                "estimate",
                serde_json::json!({ "measure": measure, "value": value }),
            )
            .detail("limit", *limit)
            .detail("setting", *setting)
            .detail(
                "hint",
                "shorten the query or remove common words (an index created with \
                 stopwords:true drops them)",
            ),
        ExecError::Storage(E::SearchResultLimitExceeded { .. }) => {
            Refusal::new("search_result_limit", message)
        }
        ExecError::Storage(E::SearchDocumentLimitExceeded { .. }) => {
            Refusal::new("search_document_limit", message)
        }
        ExecError::Storage(E::RelationshipLimit { .. }) => {
            Refusal::new("relationship_limit", message)
        }
        // A property value nested past what the storage keeps: the
        // statement's own argument, refused before anything was staged.
        ExecError::Storage(E::ValueTooDeep { limit, .. }) => {
            Refusal::new("eval_error", message).detail("limit", *limit)
        }
        // A node write past the property names the storage keeps: refused
        // before anything was staged.
        ExecError::Storage(E::PropertyKeyLimit { limit, setting, .. }) => {
            Refusal::new("eval_error", message)
                .detail("limit", *limit)
                .detail("setting", *setting)
        }
        other if other.is_unsupported() => Refusal::new("unsupported", message),
        ExecError::Eval(_) => Refusal::new("eval_error", message),
        ExecError::Storage(storage) if storage_is_transient(storage) => {
            Refusal::new("storage_error", message)
        }
        _ => Refusal::new("internal_error", message),
    }
}

/// A deadline: `overloaded` when it passed in a queue, `warming` when it
/// passed on a running shared build, else the 504 of a statement that ran
/// out of time.
fn timeout_refusal(e: &ExecError, ctx: &ExecContext) -> Refusal {
    let mut refusal = match ctx.stop {
        Some(StopNote {
            kind: StopKind::QueueDeadline,
            what,
            waited,
        }) => Refusal::new(
            "overloaded",
            format!(
                "the statement's time limit passed while it waited {} ms for {what} held by \
                 other statements; retry",
                duration_ms(waited)
            ),
        )
        .detail("reason", "deadline_in_queue")
        .detail("gate", what)
        .detail("waited_ms", duration_ms(waited))
        .with_queue(queue_estimate()),
        Some(StopNote {
            kind: StopKind::Warming,
            what,
            waited,
        }) => {
            // The build has run at least as long as this statement waited
            // on it: coming back sooner than that only adds load.
            let eta = waited.clamp(Duration::from_secs(1), Duration::from_secs(60));
            Refusal::new(
                "warming",
                format!(
                    "the statement's time limit passed while it waited {} ms for a shared \
                     warm-up build ({what}) that is still running; retry",
                    duration_ms(waited)
                ),
            )
            .detail("what", what)
            .detail("waited_ms", duration_ms(waited))
            .detail("eta_ms", duration_ms(eta))
            .retry_after(jitter(eta))
        }
        None => Refusal::new("timeout", e.to_string()),
    };
    if let Some(timing) = ctx.timing {
        refusal = refusal
            .detail("queued_ms", duration_ms(timing.queued))
            .detail("executed_ms", duration_ms(timing.executed))
            .detail("timeout_ms", duration_ms(timing.timeout));
    }
    refusal
}

// ── the HTTP response layer ─────────────────────────────────────────────

/// Largest error body [`normalize`] rewrites. A larger one (or one that is
/// not JSON, or whose stream breaks) passes through byte for byte: the layer
/// may take its `Retry-After` away but never adds one, because it cannot
/// read what the body says about retrying (rW67-1: a statement list that
/// stopped after committed writes carries their results and says
/// `retryable: false`; dropping that body and advising a retry made a
/// client apply the writes twice).
const NORMALIZE_MAX_BODY: usize = 256 * 1024;

/// Response layer for every HTTP route (see the module docs).
pub(crate) async fn normalize(
    req: axum::extract::Request,
    next: axum::middleware::Next,
) -> Response {
    let response = next.run(req).await;
    normalize_response(response).await
}

/// Mark `response` as already following the contract: [`normalize`] leaves
/// it alone. For answers whose producer completed the body itself with
/// [`normalize_decided`].
pub(crate) fn mark_normalized(response: &mut Response) {
    response.extensions_mut().insert(Normalized);
}

/// Complete the top-level object of an error answer the way [`normalize`]
/// would (code, `neo4j_code`/`gql_status`, `retryable`, `retry_after_ms`
/// and the matching header), without reading the rest of the body. An
/// explicit `retryable` in `object` wins. Used by answers that append large
/// results after the object (statement lists), so the layer never has to
/// buffer them.
pub(crate) fn normalize_decided(
    object: &mut serde_json::Map<String, serde_json::Value>,
    headers: &mut axum::http::HeaderMap,
    status: StatusCode,
) {
    if status.as_u16() >= 400 {
        normalize_body(object, headers, status);
    }
}

pub(crate) async fn normalize_response(response: Response) -> Response {
    use futures::StreamExt;

    let status = response.status();
    if status.as_u16() < 400 || response.extensions().get::<Normalized>().is_some() {
        return response;
    }
    let is_json = response
        .headers()
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .is_some_and(|v| v.starts_with("application/json"));
    let (mut parts, body) = response.into_parts();
    let mut stream = body.into_data_stream();
    let mut chunks: Vec<axum::body::Bytes> = Vec::new();
    let mut total = 0usize;
    let pass_through = loop {
        match stream.next().await {
            None => break None,
            Some(Ok(chunk)) => {
                total = total.saturating_add(chunk.len());
                chunks.push(chunk);
                if total > NORMALIZE_MAX_BODY {
                    // Too large to rewrite: send what was read, then the rest.
                    break Some(Ok(()));
                }
            }
            // A broken stream: send what was read, then the error.
            Some(Err(e)) => break Some(Err(e)),
        }
    };
    if let Some(rest) = pass_through {
        keep_retry_after_only_if_set(&mut parts.headers, status);
        let head = futures::stream::iter(chunks.into_iter().map(Ok::<_, axum::Error>));
        let body = match rest {
            Ok(()) => axum::body::Body::from_stream(head.chain(stream)),
            Err(e) => axum::body::Body::from_stream(head.chain(futures::stream::once(
                std::future::ready(Err::<axum::body::Bytes, _>(e)),
            ))),
        };
        return Response::from_parts(parts, body);
    }
    let bytes: axum::body::Bytes = match chunks.len() {
        0 => axum::body::Bytes::new(),
        1 => chunks.pop().unwrap_or_default(),
        _ => chunks.concat().into(),
    };
    let parsed: Option<serde_json::Map<String, serde_json::Value>> = if bytes.is_empty() {
        fallback_code(status).map(|code| {
            let mut body = serde_json::Map::new();
            body.insert("error".into(), empty_body_message(status).into());
            body.insert("code".into(), code.into());
            body
        })
    } else if is_json {
        serde_json::from_slice(&bytes).ok()
    } else {
        None
    };
    let Some(mut body) = parsed else {
        keep_retry_after_only_if_set(&mut parts.headers, status);
        return Response::from_parts(parts, axum::body::Body::from(bytes));
    };
    normalize_body(&mut body, &mut parts.headers, status);
    let encoded = serde_json::to_vec(&body).unwrap_or_else(|_| bytes.to_vec());
    parts.headers.insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("application/json"),
    );
    parts.headers.remove(header::CONTENT_LENGTH);
    Response::from_parts(parts, axum::body::Body::from(encoded))
}

fn empty_body_message(status: StatusCode) -> &'static str {
    match status.as_u16() {
        408 => {
            "the request did not complete within the HTTP request time limit \
             (NAMIDB_HTTP_REQUEST_TIMEOUT); a write may still have been applied"
        }
        _ => status.canonical_reason().unwrap_or("error"),
    }
}

/// Add `code` (uncoded 5xx), `neo4j_code`/`gql_status` (when absent),
/// `retryable` and `retry_after_ms`, and make the header match.
fn normalize_body(
    body: &mut serde_json::Map<String, serde_json::Value>,
    headers: &mut axum::http::HeaderMap,
    status: StatusCode,
) {
    let code = match body.get("code").and_then(|c| c.as_str()) {
        Some(code) => lookup(code),
        None => fallback_code(status).and_then(|code| {
            body.insert("code".into(), code.into());
            lookup(code)
        }),
    };
    let retryable = match (body.get("retryable").and_then(|v| v.as_bool()), code) {
        // The site said so (a statement list or a batched CALL that stopped
        // after earlier statements ran: retrying would run those again).
        (Some(explicit), _) => explicit,
        (None, Some(row)) => row.retryable,
        // An uncoded 4xx (bad request, forbidden, not found, ...): the same
        // request fails the same way.
        (None, None) => false,
    };
    if let Some(row) = code {
        body.entry("neo4j_code")
            .or_insert_with(|| row.neo4j_code.into());
        body.entry("gql_status")
            .or_insert_with(|| row.gql_status.into());
    }
    body.insert("retryable".into(), retryable.into());
    if retryable {
        let after = body
            .get("retry_after_ms")
            .and_then(|v| v.as_u64())
            .map(Duration::from_millis)
            .or_else(|| header_retry_after(headers))
            .or_else(|| code.map(|row| row.default_retry_after))
            .unwrap_or(Duration::from_secs(1))
            .max(Duration::from_millis(1));
        body.insert("retry_after_ms".into(), duration_ms(after).into());
        headers.insert(header::RETRY_AFTER, retry_after_header(after));
    } else {
        body.remove("retry_after_ms");
        headers.remove(header::RETRY_AFTER);
    }
}

fn header_retry_after(headers: &axum::http::HeaderMap) -> Option<Duration> {
    headers
        .get(header::RETRY_AFTER)
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.trim().parse::<u64>().ok())
        .map(Duration::from_secs)
}

/// The header rule for a body that cannot be read (too large, not JSON or
/// a broken stream): a `Retry-After` the producer set stays only when the
/// status maps to a retryable fallback code; the layer never adds one,
/// because the unread body may say the request is not safe to repeat.
fn keep_retry_after_only_if_set(headers: &mut axum::http::HeaderMap, status: StatusCode) {
    let retryable_status = fallback_code(status)
        .and_then(lookup)
        .is_some_and(|row| row.retryable);
    if !retryable_status {
        headers.remove(header::RETRY_AFTER);
    }
}

#[cfg(test)]
#[path = "refusal_tests.rs"]
mod tests;
