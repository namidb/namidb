//! Statement lifecycle and admission (3.6).
//!
//! The pieces every foreground statement path shares, kept out of the
//! handlers so the HTTP (single- and multi-tenant) and Bolt paths stay
//! parallel:
//!
//! * **Write execution off the runtime.** A write statement's apply is
//!   CPU-bound for long stretches (matching, merging, building records) and
//!   used to run inline on a runtime worker. With as many busy writers as
//!   workers (two on a two-CPU container) nothing else was polled: a
//!   `RETURN 1` waited seconds for a worker. [`run_write_off_runtime`] runs
//!   the apply on a blocking-pool thread instead, which the operating system
//!   schedules preemptively. At most one statement per namespace executes at
//!   a time (the writer lock), so the threads it uses are bounded by the open
//!   namespaces.
//! * **A write whose client left stops.** The HTTP write section runs on a
//!   task of its own so a commit in flight always reaches a definite outcome.
//!   That shield also kept a statement whose client had gone (disconnect, a
//!   proxy timeout, the request ceiling) running — holding the single writer
//!   — until it finished or hit its own deadline. [`DisconnectCancel`]
//!   raises the statement's cancel flag when the handler is dropped; the
//!   apply stops at its next cooperative check and the commit tail aborts
//!   only at its determinate boundaries, exactly as an operator cancel does.
//! * **Per-request timeouts.** `timeout_ms` in the request body lowers the
//!   statement's timeout, or raises it up to `NAMIDB_WRITE_TIMEOUT_MAX` /
//!   `NAMIDB_QUERY_TIMEOUT_MAX` when the operator allows it.
//! * **Progress on a stopped write.** A write that runs out of time says how
//!   far it got (and that none of it was committed), so a client can split
//!   the batch by measure.
//! * **Group commit without queueing behind statements.** The group
//!   committer waits for the writer lock in the same FIFO line as
//!   statements, so with several clients a grouped write's acknowledgement
//!   waited for every statement queued ahead of the committer.
//!   [`commit_group_if_due`] lets the statement that holds the lock commit
//!   the waiting group (once the group window has passed) before it lets go.
//! * **Trivial reads skip the read queue.** A plan that touches no storage
//!   (`RETURN 1`, `RETURN $x`, `RETURN date()`) is admitted on a small gate
//!   of its own instead of queueing behind heavy reads for a slot.
//! * **Packed vector parameters.** `{"$f32_b64": "<base64>"}` carries a
//!   float vector as base64 little-endian `f32` (5.4 KiB per 1024
//!   dimensions instead of ~20 KiB of JSON numbers) and decodes straight
//!   into a vector value.

use std::future::Future;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;

use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::Json;

use namidb_query::{LogicalPlan, WriteProgress};
use namidb_storage::{SnapshotCell, WriterSession};

use crate::recovery::WriterHealth;
use crate::GroupCommit;

fn knob_on(name: &str) -> bool {
    !namidb_storage::background::env_flag_off(name)
}

fn cached_knob(cell: &'static std::sync::OnceLock<bool>, name: &str) -> bool {
    *cell.get_or_init(|| knob_on(name))
}

/// `NAMIDB_WRITE_OFF_RUNTIME` (default on): run a write statement's apply on
/// a blocking-pool thread. `0` runs it inline on a runtime worker (3.5.5).
pub(crate) fn write_off_runtime() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    cached_knob(&ON, "NAMIDB_WRITE_OFF_RUNTIME")
}

/// `NAMIDB_WRITE_CANCEL_ON_DISCONNECT` (default on): an HTTP write whose
/// client is gone before it finished is cancelled. `0` lets it run to its
/// end and commit unseen (3.5.5).
pub(crate) fn cancel_on_disconnect() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    cached_knob(&ON, "NAMIDB_WRITE_CANCEL_ON_DISCONNECT")
}

/// `NAMIDB_GROUP_COMMIT_INLINE` (default on): the writer-lock holder commits
/// a group whose oldest waiter waited past [`group_commit_inline_after`]
/// (and the window). `0` leaves every group commit to the
/// committer task (3.5.5).
pub(crate) fn group_commit_inline() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    cached_knob(&ON, "NAMIDB_GROUP_COMMIT_INLINE")
}

/// Default of [`group_commit_inline_after`].
const DEFAULT_GROUP_COMMIT_INLINE_AFTER: Duration = Duration::from_millis(250);

/// How long the oldest group waiter must have waited before the lock holder
/// commits its group inline (`NAMIDB_GROUP_COMMIT_INLINE_AFTER_MS`, default
/// 250, never below the group window; `0` is the window alone, as in
/// 3.6.0-rc1). Committing as soon as the window passed kept groups at one or
/// two statements under many small writers and cut their throughput below
/// 3.5.5; past this age the committer is really stuck behind long
/// statements, which is the case the inline commit is for.
pub(crate) fn group_commit_inline_after() -> Duration {
    static AFTER: std::sync::OnceLock<Duration> = std::sync::OnceLock::new();
    *AFTER.get_or_init(|| {
        std::env::var("NAMIDB_GROUP_COMMIT_INLINE_AFTER_MS")
            .ok()
            .and_then(|raw| raw.trim().parse::<u64>().ok())
            .map(Duration::from_millis)
            .unwrap_or(DEFAULT_GROUP_COMMIT_INLINE_AFTER)
    })
}

/// Whether a group whose oldest waiter is `age` old is due for an inline
/// commit under a group window of `window`.
fn inline_commit_due(age: Duration, window: Duration) -> bool {
    inline_commit_due_after(age, window, group_commit_inline_after())
}

fn inline_commit_due_after(age: Duration, window: Duration, after: Duration) -> bool {
    age >= window.max(after)
}

/// `NAMIDB_TRIVIAL_READ_BYPASS` (default on): storage-free reads skip the
/// read queues. `0` queues them like any read (3.5.5).
pub(crate) fn trivial_read_bypass() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    cached_knob(&ON, "NAMIDB_TRIVIAL_READ_BYPASS")
}

/// `NAMIDB_HTTP_PACKED_VECTORS` (default on): `{"$f32_b64": "..."}` in HTTP
/// parameters decodes to a vector. `0` keeps it an ordinary map (3.5.5).
pub(crate) fn packed_vectors() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    cached_knob(&ON, "NAMIDB_HTTP_PACKED_VECTORS")
}

/// `NAMIDB_BOLT_CANCEL_GRACE_MS` (default 1000): after a Bolt client's
/// EOF/RESET raises a running auto-commit write's cancel flag, how long its
/// apply may take to stop at a cooperative check before its staging is
/// dropped (an object-store read in flight is not such a check). `0` drops
/// it at once, as 3.5.5 did.
pub(crate) fn bolt_cancel_grace() -> Duration {
    static VALUE: std::sync::OnceLock<Duration> = std::sync::OnceLock::new();
    *VALUE.get_or_init(|| {
        let ms = std::env::var("NAMIDB_BOLT_CANCEL_GRACE_MS")
            .ok()
            .and_then(|raw| raw.trim().parse::<u64>().ok())
            .unwrap_or(1000);
        Duration::from_millis(ms)
    })
}

// ─── Counters (exported through metrics.rs) ──────────────────────────────

static WRITES_CANCELLED_ON_DISCONNECT: AtomicU64 = AtomicU64::new(0);
static GROUP_COMMITS_INLINE: AtomicU64 = AtomicU64::new(0);
static TRIVIAL_READS_BYPASSED: AtomicU64 = AtomicU64::new(0);
static POINT_READS_ON_LANE: AtomicU64 = AtomicU64::new(0);
static WRITES_OFF_RUNTIME: AtomicU64 = AtomicU64::new(0);
static PACKED_VECTOR_PARAMS: AtomicU64 = AtomicU64::new(0);
static RUNNING_OFF_RUNTIME_WRITES: AtomicUsize = AtomicUsize::new(0);

/// HTTP writes cancelled because their client left before they finished.
pub fn writes_cancelled_on_disconnect() -> u64 {
    WRITES_CANCELLED_ON_DISCONNECT.load(Ordering::Relaxed)
}

/// Group commits run by the writer-lock holder instead of the committer.
pub fn group_commits_inline() -> u64 {
    GROUP_COMMITS_INLINE.load(Ordering::Relaxed)
}

/// Storage-free reads admitted without a read slot.
pub fn trivial_reads_bypassed() -> u64 {
    TRIVIAL_READS_BYPASSED.load(Ordering::Relaxed)
}

/// Point reads admitted on the point-read lane because every read slot
/// was taken.
pub fn point_reads_on_lane() -> u64 {
    POINT_READS_ON_LANE.load(Ordering::Relaxed)
}

/// Write statements whose apply ran on a blocking-pool thread.
pub fn writes_off_runtime() -> u64 {
    WRITES_OFF_RUNTIME.load(Ordering::Relaxed)
}

/// Packed (`$f32_b64`) vector parameters decoded.
pub fn packed_vector_params() -> u64 {
    PACKED_VECTOR_PARAMS.load(Ordering::Relaxed)
}

/// Write applies executing on a blocking-pool thread right now (tests).
#[doc(hidden)]
pub fn running_off_runtime_writes() -> usize {
    RUNNING_OFF_RUNTIME_WRITES.load(Ordering::Acquire)
}

// ─── Write execution off the runtime ─────────────────────────────────────

struct RunningWrite;

impl RunningWrite {
    fn enter() -> Self {
        RUNNING_OFF_RUNTIME_WRITES.fetch_add(1, Ordering::AcqRel);
        RunningWrite
    }
}

impl Drop for RunningWrite {
    fn drop(&mut self) {
        RUNNING_OFF_RUNTIME_WRITES.fetch_sub(1, Ordering::AcqRel);
    }
}

/// Run a write statement's apply (`fut`, which owns its writer guard, plan
/// and parameters) on a blocking-pool thread under the cancel flag in scope,
/// and return its output. Dropping the returned future does NOT stop the
/// apply: it runs on until it ends (the caller raises the cancel flag to
/// make that prompt), and the writer guard it owns is released then. The
/// memory budget and deadline must be scoped inside `fut` (task-locals do
/// not cross threads). Inline on a current-thread runtime or with
/// `NAMIDB_WRITE_OFF_RUNTIME=0`.
pub(crate) async fn run_write_off_runtime<T, F>(fut: F) -> T
where
    F: Future<Output = T> + Send + 'static,
    T: Send + 'static,
{
    let handle = match tokio::runtime::Handle::try_current() {
        Ok(handle)
            if write_off_runtime()
                && handle.runtime_flavor() == tokio::runtime::RuntimeFlavor::MultiThread =>
        {
            handle
        }
        _ => return fut.await,
    };
    WRITES_OFF_RUNTIME.fetch_add(1, Ordering::Relaxed);
    let flag = namidb_storage::cancel::current_cancel_flag();
    let running = RunningWrite::enter();
    let worker = tokio::task::spawn_blocking(move || {
        let _running = running;
        let output = match flag {
            Some(flag) => handle.block_on(namidb_storage::cancel::with_cancel_flag(flag, fut)),
            None => handle.block_on(fut),
        };
        // 3.7: near the ceiling, hand what this write freed back now.
        crate::memory::after_blocking_statement();
        output
    });
    match worker.await {
        Ok(output) => output,
        Err(error) => match error.try_into_panic() {
            Ok(panic) => std::panic::resume_unwind(panic),
            // 3.6 review (SRV-9): only a runtime shutting down cancels a
            // blocking task (its handle is never aborted). Panicking here
            // aborts the process (panic=abort) and skips the rest of
            // shutdown; park instead, and the runtime drops this task as
            // it shuts down. The crash-safe protocol needs nothing more.
            Err(error) => {
                tracing::warn!(%error, "write statement thread cancelled by runtime shutdown");
                std::future::pending().await
            }
        },
    }
}

/// Run `fut` with a fresh, never-raised cancel flag in scope, so work a
/// statement does on behalf of others (committing a group, recovering the
/// session) is not aborted by that statement's own cancel or disconnect.
pub(crate) async fn unscoped<F: Future>(fut: F) -> F::Output {
    namidb_storage::cancel::with_cancel_flag(Arc::new(AtomicBool::new(false)), fut).await
}

// ─── Cancel on disconnect ────────────────────────────────────────────────

/// Raises a statement's cancel flag when the handler awaiting the statement
/// is dropped (client gone, request ceiling) before [`Self::disarm`].
pub(crate) struct DisconnectCancel {
    flag: Option<Arc<AtomicBool>>,
}

impl DisconnectCancel {
    /// Arm on `flag` (a no-op guard with `NAMIDB_WRITE_CANCEL_ON_DISCONNECT=0`).
    pub(crate) fn arm(flag: &Arc<AtomicBool>) -> Self {
        Self {
            flag: cancel_on_disconnect().then(|| Arc::clone(flag)),
        }
    }

    /// The statement's result reached the handler: nothing to cancel.
    pub(crate) fn disarm(mut self) {
        self.flag = None;
    }
}

impl Drop for DisconnectCancel {
    fn drop(&mut self) {
        if let Some(flag) = self.flag.take() {
            if !flag.swap(true, Ordering::AcqRel) {
                WRITES_CANCELLED_ON_DISCONNECT.fetch_add(1, Ordering::Relaxed);
            }
        }
    }
}

// ─── Per-request timeouts ────────────────────────────────────────────────

fn duration_env(name: &str) -> Duration {
    std::env::var(name)
        .ok()
        .and_then(|raw| humantime::parse_duration(raw.trim()).ok())
        .unwrap_or(Duration::ZERO)
}

/// `NAMIDB_WRITE_TIMEOUT_MAX`: the largest write timeout a request may ask
/// for with `timeout_ms`. Unset or `0`: requests may only lower it.
pub(crate) fn write_timeout_max() -> Duration {
    static MAX: std::sync::OnceLock<Duration> = std::sync::OnceLock::new();
    *MAX.get_or_init(|| duration_env("NAMIDB_WRITE_TIMEOUT_MAX"))
}

/// `NAMIDB_QUERY_TIMEOUT_MAX`: the read twin of [`write_timeout_max`].
pub(crate) fn query_timeout_max() -> Duration {
    static MAX: std::sync::OnceLock<Duration> = std::sync::OnceLock::new();
    *MAX.get_or_init(|| duration_env("NAMIDB_QUERY_TIMEOUT_MAX"))
}

/// The timeout a statement runs under: the configured one, or what the
/// request asked for (`requested_ms`, `0`/absent = the configured one),
/// never above `max(configured, ceiling)`. A configured `0` (no timeout)
/// lets a request set one, capped by `ceiling` when that is set.
pub(crate) fn effective_timeout(
    requested_ms: Option<u64>,
    configured: Duration,
    ceiling: Duration,
) -> Duration {
    let Some(requested) = requested_ms.filter(|ms| *ms > 0).map(Duration::from_millis) else {
        return configured;
    };
    if configured.is_zero() && ceiling.is_zero() {
        return requested;
    }
    let limit = if configured.is_zero() {
        ceiling
    } else {
        configured.max(ceiling)
    };
    requested.min(limit)
}

/// A deadline `timeout` from now, `None` when the timeout is disabled.
pub(crate) fn deadline_after(timeout: Duration) -> Option<std::time::Instant> {
    (timeout > Duration::ZERO).then(|| std::time::Instant::now() + timeout)
}

// ─── A stopped write says how far it got ─────────────────────────────────

/// The failure response of a write statement. A timeout or cancel carries
/// the statement's progress and says nothing of it was committed; every
/// other failure is the ordinary executor failure.
pub(crate) fn write_failure_response(
    e: &namidb_query::exec::ExecError,
    progress: Option<WriteProgress>,
    timeout: Duration,
    elapsed: Duration,
) -> Response {
    use namidb_query::exec::ExecError;
    let timed_out = matches!(
        e,
        ExecError::Timeout | ExecError::Storage(namidb_storage::Error::Timeout)
    );
    let cancelled = matches!(
        e,
        ExecError::Cancelled | ExecError::Storage(namidb_storage::Error::Cancelled)
    );
    let Some(progress) = progress.filter(|_| timed_out || cancelled) else {
        return crate::exec_failure_response("write execution failed", e);
    };
    let (status, code) = if timed_out {
        (StatusCode::GATEWAY_TIMEOUT, "timeout")
    } else {
        (StatusCode::CONFLICT, "cancelled")
    };
    let (neo4j_code, gql_status) = crate::exec_error_taxonomy(e);
    let counts = format!(
        "{} nodes created, {} relationships created, {} properties set, {} nodes deleted, \
         {} relationships deleted, {} labels set",
        progress.nodes_created,
        progress.edges_created,
        progress.properties_set,
        progress.nodes_deleted,
        progress.edges_deleted,
        progress.labels_set,
    );
    let advice = if timed_out {
        let max = write_timeout_max();
        let raise = if max > timeout {
            format!(
                ", or send a larger `timeout_ms` (this server allows up to {} ms)",
                max.as_millis()
            )
        } else {
            String::new()
        };
        format!(
            " after {} ms (limit {} ms); split the statement so each part stays under the \
             limit{raise}",
            elapsed.as_millis(),
            timeout.as_millis()
        )
    } else {
        String::new()
    };
    let error = format!(
        "write execution failed: {e}{advice}. Nothing was committed; before it stopped the \
         statement had reached {counts}"
    );
    (
        status,
        Json(serde_json::json!({
            "error": error,
            "code": code,
            "neo4j_code": neo4j_code,
            "gql_status": gql_status,
            "committed": false,
            "timeout_ms": timeout.as_millis() as u64,
            "elapsed_ms": elapsed.as_millis() as u64,
            "progress": {
                "nodes_created": progress.nodes_created,
                "edges_created": progress.edges_created,
                "properties_set": progress.properties_set,
                "nodes_deleted": progress.nodes_deleted,
                "edges_deleted": progress.edges_deleted,
                "labels_set": progress.labels_set,
            },
        })),
    )
        .into_response()
}

// ─── Group commit by the lock holder ─────────────────────────────────────

/// Commit the staged group under `writer` (the caller holds the lock) when
/// its oldest waiter has waited at least the group window: the committer
/// would otherwise take its turn behind every statement already queued for
/// the lock. A no-op with nothing waiting, inside the window, or with
/// `NAMIDB_GROUP_COMMIT_INLINE=0`. Runs outside the calling statement's
/// cancel scope: the rows are other requests' too. A failed commit has
/// already answered every waiter with its error and recovered the session.
pub(crate) async fn commit_group_if_due(
    group: &GroupCommit,
    writer: &mut WriterSession,
    snapshot: &SnapshotCell,
    writer_health: &WriterHealth,
    namespace: &str,
) {
    if !group_commit_inline() {
        return;
    }
    // rv-commit CP-5: a sealed batch in flight belongs to the pipelined
    // committer, which seals everything staged meanwhile as soon as it
    // installs. Waiting for its I/O here, under the writer lock, would
    // serialize stagers behind the commit again and spend this statement's
    // write timeout on other requests' commits.
    if group_commit_inline_skips_in_flight() && writer.in_flight_last_lsn().is_some() {
        return;
    }
    // 3.6 review (SRV-7): waiters of the batch whose commit I/O is already
    // in flight are being committed; counting them made every statement
    // that took the lock during that I/O wait for it and commit inline
    // under the lock, undoing the fw1 pipeline on slow stores.
    match group.oldest_waiter_age_after(writer.in_flight_last_lsn()) {
        Some(age) if inline_commit_due(age, group.window) => {}
        _ => return,
    }
    GROUP_COMMITS_INLINE.fetch_add(1, Ordering::Relaxed);
    let _ = unscoped(crate::commit_group_locked(
        group,
        writer,
        snapshot,
        writer_health,
        namespace,
    ))
    .await;
}

/// `NAMIDB_GROUP_COMMIT_INLINE_SKIP_IN_FLIGHT` (default on; `0` = the
/// inline group commit also waits for a pipelined batch in flight).
fn group_commit_inline_skips_in_flight() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    cached_knob(&ON, "NAMIDB_GROUP_COMMIT_INLINE_SKIP_IN_FLIGHT")
}

// ─── Trivial reads ───────────────────────────────────────────────────────

/// True when `plan` reads nothing from storage: constant projections and
/// filters over the single empty row (`RETURN 1`, `RETURN $x`,
/// `RETURN date()`, `WITH 1 AS a RETURN a + 1`). Expressions are evaluated
/// without storage; `UNWIND` is excluded so the row count stays one.
///
/// 3.6 review (SRV-3): "no storage" is not "cheap". A loop over a list
/// (`reduce`, a list comprehension or quantifier, a pattern comprehension,
/// a subquery), `range()` / `replace()` (output far larger than the input)
/// or a large expression can run CPU-bound for the whole query timeout, so
/// such a plan is not trivial and queues like any read. So is a plan with
/// more than [`TRIVIAL_MAX_STAGES`] operators or
/// [`TRIVIAL_MAX_EXPRESSION_NODES`] expression nodes. Admission asks
/// [`trivial_class`], which also says whether the plan may run inline.
#[cfg(test)]
pub(crate) fn plan_is_trivial(plan: &LogicalPlan) -> bool {
    trivial_class(plan).is_some()
}

/// What admission knows of a trivial plan ([`plan_is_trivial`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct TrivialClass {
    /// rQ911-1: what the plan's expressions cost follows the size of its
    /// parameters, whatever they hold: no `=~` and only
    /// [`SIZE_COST_FUNCTIONS`] calls. Only such a plan may earn inline
    /// runs ([`crate::inline_reads::try_inline_trivial`]), which are
    /// learned per statement and parameter size class.
    pub(crate) cost_follows_size: bool,
}

/// [`TrivialClass`] of `plan`, `None` when it is not trivial.
pub(crate) fn trivial_class(plan: &LogicalPlan) -> Option<TrivialClass> {
    let mut stages = 0usize;
    if !plan_is_storage_free(plan, &mut stages) || stages > TRIVIAL_MAX_STAGES {
        return None;
    }
    // The plan is a handful of operators: walking its serialized form is
    // cheap and sees every expression, whatever operator holds it.
    let tree = serde_json::to_value(plan).ok()?;
    let mut nodes = 0usize;
    if !expressions_bounded(&tree, &mut nodes) {
        return None;
    }
    Some(TrivialClass {
        cost_follows_size: cost_follows_size(&tree),
    })
}

/// Operators (above the leaf) a trivial plan may have.
const TRIVIAL_MAX_STAGES: usize = 4;
/// Expression nodes a trivial plan may hold in total.
const TRIVIAL_MAX_EXPRESSION_NODES: usize = 64;

fn plan_is_storage_free(plan: &LogicalPlan, stages: &mut usize) -> bool {
    match plan {
        LogicalPlan::Empty | LogicalPlan::Argument { .. } => true,
        LogicalPlan::Project { .. }
        | LogicalPlan::Filter { .. }
        | LogicalPlan::Distinct { .. }
        | LogicalPlan::TopN { .. }
        | LogicalPlan::Aggregate { .. }
        | LogicalPlan::Union { .. } => {
            *stages += 1;
            plan.children()
                .into_iter()
                .all(|child| plan_is_storage_free(child, stages))
        }
        _ => false,
    }
}

/// Expression kinds that loop over a list or run a subplan.
const UNBOUNDED_EXPRESSION_KINDS: &[&str] = &[
    "ListComprehension",
    "PatternComprehension",
    "Quantifier",
    "Reduce",
    "Subquery",
    "ExistsSubquery",
    "Exists",
];

/// Functions whose output can be far larger than their arguments.
const AMPLIFYING_FUNCTIONS: &[&str] = &["range", "replace"];

/// Functions whose work follows the size of their arguments, whatever they
/// hold (rQ911-1): a trivial plan may run inline only when every function
/// it calls is on this list ([`TrivialClass::cost_follows_size`]). It is an
/// allow-list, so a function added later stays off the inline path until
/// it is audited. Left off on purpose: `split` (one piece or one per
/// character of the same string depending on the delimiter: 60 KB, about
/// 40 times the work), `bm25` (as many terms as the text has words),
/// `normalize` (some characters expand up to 18 times); `range` and
/// `replace` keep a plan out of the trivial class altogether, and
/// `valueType`, whose type union checks each element against every distinct
/// type seen so far (elements x distinct types: a 64 KiB list of pairwise
/// different types cost 2.2 times a list of one type). `btrim` with a
/// character set is on it: past a short scan it looks characters up in a
/// set built once, so its work follows `|s| + |chars|` (it scanned the set
/// for every character of the string: 30 KB of each, 175 ms). Like these, `=~`
/// (whose pattern is compiled on every evaluation: `'a'` in microseconds,
/// `'\w{100}'`, as short, in hundreds of milliseconds) never runs inline.
const SIZE_COST_FUNCTIONS: &[&str] = &[
    // values and lists
    "id",
    "elementid",
    "labels",
    "type",
    "keys",
    "properties",
    "nodes",
    "relationships",
    "size",
    "length",
    "head",
    "last",
    "tail",
    "coalesce",
    "isempty",
    "tostringlist",
    "tointegerlist",
    "tofloatlist",
    "tobooleanlist",
    // strings
    "tolower",
    "lower",
    "toupper",
    "upper",
    "char_length",
    "character_length",
    "btrim",
    "trim",
    "ltrim",
    "rtrim",
    "reverse",
    "left",
    "right",
    "substring",
    // conversions
    "tostring",
    "tointeger",
    "tofloat",
    "toboolean",
    // numbers
    "abs",
    "floor",
    "ceil",
    "round",
    "sqrt",
    "sign",
    "isnan",
    "exp",
    "log",
    "log10",
    "log2",
    "cbrt",
    "sin",
    "cos",
    "tan",
    "asin",
    "acos",
    "atan",
    "atan2",
    "cot",
    "haversin",
    "degrees",
    "radians",
    "e",
    "pi",
    "rand",
    // vectors
    "vector",
    "cosine_similarity",
    "dot_product",
    "euclidean_distance",
    // time and space
    "timestamp",
    "datetime",
    "localdatetime",
    "date",
    "time",
    "localtime",
    "duration",
    "point",
    "distance",
];

/// Walk a serialized plan: false at a regular-expression match or a call
/// of a function not on [`SIZE_COST_FUNCTIONS`].
fn cost_follows_size(value: &serde_json::Value) -> bool {
    match value {
        serde_json::Value::Object(map) => map.iter().all(|(key, child)| {
            if key == "Binary" && child.get("op").and_then(|op| op.as_str()) == Some("RegexMatch") {
                return false;
            }
            if key == "FunctionCall"
                && function_name(child).is_none_or(|name| {
                    !SIZE_COST_FUNCTIONS
                        .iter()
                        .any(|f| f.eq_ignore_ascii_case(name))
                })
            {
                return false;
            }
            cost_follows_size(child)
        }),
        serde_json::Value::Array(items) => items.iter().all(cost_follows_size),
        _ => true,
    }
}

/// Walk a serialized plan: false at a loop, an amplifying (or qualified,
/// so unknown here) function call, or past the expression-node limit.
fn expressions_bounded(value: &serde_json::Value, nodes: &mut usize) -> bool {
    match value {
        serde_json::Value::Object(map) => {
            for (key, child) in map {
                if UNBOUNDED_EXPRESSION_KINDS.contains(&key.as_str()) {
                    return false;
                }
                if key == "FunctionCall" && !function_call_bounded(child) {
                    return false;
                }
                if key == "kind" {
                    *nodes += 1;
                    if *nodes > TRIVIAL_MAX_EXPRESSION_NODES {
                        return false;
                    }
                }
                if !expressions_bounded(child, nodes) {
                    return false;
                }
            }
            true
        }
        serde_json::Value::Array(items) => {
            items.iter().all(|item| expressions_bounded(item, nodes))
        }
        _ => true,
    }
}

fn function_call_bounded(call: &serde_json::Value) -> bool {
    let Some(name) = function_name(call) else {
        return false;
    };
    !AMPLIFYING_FUNCTIONS
        .iter()
        .any(|f| f.eq_ignore_ascii_case(name))
}

/// The name of a serialized function call with a single-segment name
/// (`None` for a qualified one, unknown here).
fn function_name(call: &serde_json::Value) -> Option<&str> {
    let segments = call
        .get("name")
        .and_then(|name| name.get("segments"))
        .and_then(|segments| segments.as_array())?;
    let [only] = segments.as_slice() else {
        return None;
    };
    only.get("name").and_then(|name| name.as_str())
}

/// Concurrent trivial reads admitted without a read slot
/// (`NAMIDB_TRIVIAL_READ_SLOTS`, default `max(8, 4 x CPUs)`; 3.6 review:
/// was 64). A trivial read that finds it full takes the ordinary read
/// queue.
fn trivial_gate() -> &'static tokio::sync::Semaphore {
    static GATE: std::sync::OnceLock<tokio::sync::Semaphore> = std::sync::OnceLock::new();
    GATE.get_or_init(|| {
        let default = std::thread::available_parallelism()
            .map(|n| n.get().saturating_mul(4))
            .unwrap_or(8)
            .max(8);
        let permits = std::env::var("NAMIDB_TRIVIAL_READ_SLOTS")
            .ok()
            .and_then(|raw| raw.trim().parse::<usize>().ok())
            .unwrap_or(default);
        tokio::sync::Semaphore::new(permits)
    })
}

/// A permit for `plan` on the trivial-read gate, when it is trivial, the
/// bypass is on and a permit is free right now.
pub(crate) fn try_trivial_admission(
    plan: &LogicalPlan,
) -> Option<(tokio::sync::SemaphorePermit<'static>, TrivialClass)> {
    if !trivial_read_bypass() {
        return None;
    }
    let class = trivial_class(plan)?;
    let permit = trivial_gate().try_acquire().ok()?;
    TRIVIAL_READS_BYPASSED.fetch_add(1, Ordering::Relaxed);
    Some((permit, class))
}

// ─── Bounded point reads ─────────────────────────────────────────────────

/// Single-hop expansions a point read may chain.
const POINT_MAX_EXPANDS: usize = 3;
/// Operators (other than lookups and expansions) a point read may have.
const POINT_MAX_STAGES: usize = 8;

/// True when `plan` is a bounded point read: every leaf is a lookup by node
/// id or by an indexed property (no label scan), at most
/// [`POINT_MAX_EXPANDS`] single-hop expansions (no variable-length or
/// shortest path), and above them only row-wise operators (filter,
/// projection, top-N, distinct, aggregation), with expressions bounded as
/// for a trivial read (no loop over a list, no subquery). Such a read costs
/// about the neighbourhood of a few nodes, so it may take the point-read
/// lane ([`point_read_lane`]) instead of queueing behind long reads.
pub(crate) fn plan_is_point_read(plan: &LogicalPlan) -> bool {
    let (mut expands, mut stages, mut lookups) = (0usize, 0usize, 0usize);
    if !point_shape(plan, &mut expands, &mut stages, &mut lookups)
        || lookups == 0
        || expands > POINT_MAX_EXPANDS
        || stages > POINT_MAX_STAGES
    {
        return false;
    }
    match serde_json::to_value(plan) {
        Ok(tree) => {
            let mut nodes = 0usize;
            point_expressions_bounded(&tree, &mut nodes)
        }
        Err(_) => false,
    }
}

/// Expression nodes a point read may hold in total.
const POINT_MAX_EXPRESSION_NODES: usize = 256;

fn point_expressions_bounded(value: &serde_json::Value, nodes: &mut usize) -> bool {
    match value {
        serde_json::Value::Object(map) => {
            for (key, child) in map {
                if UNBOUNDED_EXPRESSION_KINDS.contains(&key.as_str()) {
                    return false;
                }
                if key == "FunctionCall" && !function_call_bounded(child) {
                    return false;
                }
                if key == "kind" {
                    *nodes += 1;
                    if *nodes > POINT_MAX_EXPRESSION_NODES {
                        return false;
                    }
                }
                if !point_expressions_bounded(child, nodes) {
                    return false;
                }
            }
            true
        }
        serde_json::Value::Array(items) => items
            .iter()
            .all(|item| point_expressions_bounded(item, nodes)),
        _ => true,
    }
}

fn point_shape(
    plan: &LogicalPlan,
    expands: &mut usize,
    stages: &mut usize,
    lookups: &mut usize,
) -> bool {
    match plan {
        LogicalPlan::Empty | LogicalPlan::Argument { .. } => true,
        LogicalPlan::NodeById { input, .. }
        | LogicalPlan::NodeByPropertyValue { input, .. }
        | LogicalPlan::NodeByPropertyTuple { input, .. } => {
            *lookups += 1;
            point_shape(input, expands, stages, lookups)
        }
        LogicalPlan::Expand {
            input,
            length: None,
            shortest: namidb_query::plan::ShortestMode::None,
            ..
        } => {
            *expands += 1;
            point_shape(input, expands, stages, lookups)
        }
        LogicalPlan::Project { .. }
        | LogicalPlan::Filter { .. }
        | LogicalPlan::Distinct { .. }
        | LogicalPlan::TopN { .. }
        | LogicalPlan::Aggregate { .. } => {
            *stages += 1;
            plan.children()
                .into_iter()
                .all(|child| point_shape(child, expands, stages, lookups))
        }
        _ => false,
    }
}

/// Concurrent point reads admitted on the point-read lane
/// (`NAMIDB_POINT_READ_SLOTS`, default one per CPU, at least four; `0`
/// turns the lane off). The lane is used only while every ordinary read
/// slot is taken: a point read then runs on a lane slot instead of waiting
/// in the read queue behind long reads, so short lookups keep their
/// latency when the server is saturated by heavy ones. The lane is
/// bounded, so it adds at most that many reads to the read slots.
pub(crate) fn point_read_lane(plan: &LogicalPlan) -> Option<&'static tokio::sync::Semaphore> {
    let gate = point_read_gate()?;
    plan_is_point_read(plan).then_some(gate)
}

fn point_read_gate() -> Option<&'static tokio::sync::Semaphore> {
    static GATE: std::sync::OnceLock<Option<tokio::sync::Semaphore>> = std::sync::OnceLock::new();
    GATE.get_or_init(|| {
        let default = crate::available_cpus().max(4);
        let permits = std::env::var("NAMIDB_POINT_READ_SLOTS")
            .ok()
            .and_then(|raw| raw.trim().parse::<usize>().ok())
            .unwrap_or(default);
        (permits > 0).then(|| tokio::sync::Semaphore::new(permits))
    })
    .as_ref()
}

/// Count one read admitted on the point-read lane.
pub(crate) fn count_point_read_on_lane() {
    POINT_READS_ON_LANE.fetch_add(1, Ordering::Relaxed);
}

// ─── Packed vector parameters ────────────────────────────────────────────

/// The one key of a packed vector parameter object.
pub(crate) const PACKED_F32_KEY: &str = "$f32_b64";

/// Decode a packed vector parameter: base64 (standard alphabet, padding
/// optional) of little-endian IEEE-754 `f32` values.
pub(crate) fn decode_packed_f32(encoded: &str) -> Result<Vec<f32>, String> {
    use base64::Engine as _;
    let trimmed = encoded.trim();
    let bytes = base64::engine::general_purpose::STANDARD
        .decode(trimmed)
        .or_else(|_| base64::engine::general_purpose::STANDARD_NO_PAD.decode(trimmed))
        .map_err(|e| format!("`{PACKED_F32_KEY}` is not valid base64: {e}"))?;
    if bytes.len() % 4 != 0 {
        return Err(format!(
            "`{PACKED_F32_KEY}` decodes to {} bytes, not a whole number of 4-byte f32 values",
            bytes.len()
        ));
    }
    let values: Vec<f32> = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect();
    PACKED_VECTOR_PARAMS.fetch_add(1, Ordering::Relaxed);
    Ok(values)
}

/// The packed vector an HTTP parameter object stands for, if it is one: an
/// object whose only key is [`PACKED_F32_KEY`] with a string value.
pub(crate) fn packed_vector_param(
    object: &serde_json::Map<String, serde_json::Value>,
) -> Option<Result<Vec<f32>, String>> {
    if !packed_vectors() || object.len() != 1 {
        return None;
    }
    match object.get(PACKED_F32_KEY)? {
        serde_json::Value::String(encoded) => Some(decode_packed_f32(encoded)),
        _ => Some(Err(format!(
            "`{PACKED_F32_KEY}` must be a base64 string of little-endian f32 values"
        ))),
    }
}

/// Start `state`'s group committer (tests; `run` starts it at boot).
#[doc(hidden)]
pub fn spawn_group_committer(state: &crate::AppState) {
    state.spawn_group_committer();
}

#[cfg(test)]
mod trivial_tests {
    use super::{plan_is_trivial, trivial_class, TrivialClass};

    fn trivial(query: &str) -> bool {
        let parsed = namidb_query::parse(query).unwrap();
        let plan = namidb_query::plan(&parsed, &namidb_query::StatsCatalog::empty()).unwrap();
        plan_is_trivial(&plan)
    }

    #[test]
    fn cheap_storage_free_reads_are_trivial() {
        for query in [
            "RETURN 1",
            "RETURN 1 AS one",
            "RETURN $x AS x",
            "RETURN date() AS d",
            "WITH 1 AS a RETURN a + 1 AS b",
            "RETURN toUpper('a') AS s, size($list) AS n",
            "RETURN CASE WHEN $x > 1 THEN 'a' ELSE 'b' END AS c",
        ] {
            assert!(trivial(query), "{query} should be trivial");
        }
    }

    /// SRV-3: loops, amplifying functions and large expressions take the
    /// read queue.
    #[test]
    fn costly_storage_free_reads_are_not_trivial() {
        let big = vec!["$x"; 100].join(" + ");
        let big = format!("RETURN {big} AS v");
        for query in [
            "RETURN reduce(s = 0, x IN range(1, 900000) | s + x) AS v",
            "RETURN [x IN $list | x * 2] AS v",
            "RETURN size(range(1, 100000000)) AS v",
            "RETURN any(x IN $list WHERE x > 1) AS v",
            "RETURN replace($s, 'a', $t) AS v",
            "MATCH (n) RETURN n",
            "UNWIND range(1, 10) AS x RETURN x",
            big.as_str(),
        ] {
            assert!(!trivial(query), "{query} must not be trivial");
        }
    }

    fn class(query: &str) -> Option<TrivialClass> {
        let parsed = namidb_query::parse(query).unwrap();
        let plan = namidb_query::plan(&parsed, &namidb_query::StatsCatalog::empty()).unwrap();
        trivial_class(&plan)
    }

    /// rQ911-1 (second pass): a trivial plan whose cost depends on what its
    /// parameters hold, not only on their size, stays trivial (admitted
    /// without a read slot, as in 3.7) but is marked so it never runs
    /// inline; the others may.
    #[test]
    fn content_dependent_trivial_reads_are_marked() {
        for query in [
            "RETURN 1",
            "RETURN $x AS x",
            "RETURN toUpper($s) AS s, size($list) AS n, $s CONTAINS $t AS c",
            "RETURN substring($s, 1, 3) AS s, $x IN $list AS i, $a + $b AS v",
            "RETURN date() AS d, 'a =~ b' AS s, 'split' AS t",
            "RETURN size(btrim($s, $c)) AS n, trim($s) AS t, round($x) AS r",
        ] {
            assert_eq!(
                class(query),
                Some(TrivialClass {
                    cost_follows_size: true
                }),
                "{query}"
            );
        }
        for query in [
            "RETURN $s =~ $p AS m",
            "RETURN $s =~ 'a.*' AS m",
            "RETURN 'abc' =~ $p AS m",
            "RETURN size(split($s, $d)) AS n",
            "RETURN SPLIT($s, ',') AS parts",
            "RETURN bm25($doc, $q) AS score",
            "RETURN normalize($s, NFKD) AS s",
            "WITH $s AS s RETURN CASE WHEN s =~ $p THEN 1 ELSE 0 END AS m",
            // not on the audited list (an unknown name is never assumed cheap)
            "RETURN notAuditedFunction($s) AS v",
        ] {
            assert_eq!(
                class(query),
                Some(TrivialClass {
                    cost_follows_size: false
                }),
                "{query}"
            );
        }
    }
}

#[cfg(test)]
mod point_read_tests {
    use super::plan_is_point_read;

    fn point(query: &str) -> bool {
        let parsed = namidb_query::parse(query).unwrap();
        let plan = namidb_query::plan(&parsed, &namidb_query::StatsCatalog::empty()).unwrap();
        plan_is_point_read(&plan)
    }

    /// Lookups by id with a few single hops and row-wise operators above.
    #[test]
    fn id_anchored_short_reads_are_point_reads() {
        for query in [
            "MATCH (n) WHERE id(n) = $id RETURN n.name AS name",
            "MATCH (n) WHERE id(n) = $id MATCH (n)-[:KNOWS]->(f) RETURN f.name AS name",
            "MATCH (n) WHERE id(n) = $id MATCH (n)-[:KNOWS]-(f)-[:LIKES]->(m) \
             RETURN m.id AS id, count(*) AS c ORDER BY c DESC LIMIT 10",
            "MATCH (n) WHERE id(n) = $id MATCH (n)<-[:HAS_CREATOR]-(m) \
             RETURN DISTINCT m.id AS id",
        ] {
            assert!(point(query), "{query} should be a point read");
        }
    }

    /// Scans, variable-length and shortest paths, long chains, subqueries,
    /// loops over lists, storage-free statements and writes queue as before.
    #[test]
    fn unbounded_reads_are_not_point_reads() {
        for query in [
            "MATCH (n) RETURN n",
            "MATCH (n:Person) RETURN count(n) AS c",
            "MATCH (n) WHERE id(n) = $id MATCH (n)-[:KNOWS*1..2]-(f) RETURN f.name AS name",
            "MATCH (a), (b) WHERE id(a) = $a AND id(b) = $b \
             MATCH p = shortestPath((a)-[:KNOWS*..5]-(b)) RETURN length(p) AS l",
            "MATCH (n) WHERE id(n) = $id MATCH (n)-[:A]->(b)-[:B]->(c)-[:C]->(d)-[:D]->(e) \
             RETURN e.id AS id",
            "MATCH (n) WHERE id(n) = $id RETURN [(n)-[:KNOWS]->(f) | f.name] AS names",
            "MATCH (n) WHERE id(n) = $id RETURN [x IN range(1, 1000000) | x] AS v",
            "MATCH (n) WHERE id(n) = $id CALL { WITH n MATCH (n)-[:KNOWS]->(f) RETURN f } \
             RETURN f.name AS name",
            "UNWIND $ids AS i MATCH (n) WHERE id(n) = i RETURN n.name AS name",
            "RETURN 1",
            "MATCH (n) WHERE id(n) = $id SET n.x = 1",
        ] {
            assert!(!point(query), "{query} must not be a point read");
        }
    }
}

#[cfg(test)]
mod inline_commit_tests {
    use super::inline_commit_due_after;
    use std::time::Duration;

    /// The lock holder commits a group inline only once its oldest waiter
    /// waited past both the window and the inline threshold; a zero
    /// threshold is the window alone (3.6.0-rc1).
    #[test]
    fn inline_commit_waits_for_the_threshold() {
        let ms = Duration::from_millis;
        assert!(!inline_commit_due_after(ms(6), ms(5), ms(250)));
        assert!(!inline_commit_due_after(ms(249), ms(5), ms(250)));
        assert!(inline_commit_due_after(ms(250), ms(5), ms(250)));
        assert!(inline_commit_due_after(ms(6), ms(5), ms(0)));
        assert!(!inline_commit_due_after(ms(4), ms(5), ms(0)));
        // A window above the threshold still governs.
        assert!(!inline_commit_due_after(ms(280), ms(300), ms(250)));
        assert!(inline_commit_due_after(ms(300), ms(300), ms(250)));
    }
}
