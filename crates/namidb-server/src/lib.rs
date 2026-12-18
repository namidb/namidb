//! HTTP server exposing a NamiDB namespace.
//!
//! The crate is split between a thin [`main`] CLI parser and this
//! library so integration tests can exercise the routes directly.
//!
//! See [`build_router`] for the full route surface and [`run`] for
//! the end-to-end boot procedure.

pub mod auth;
pub mod authz;
mod auto_index;
pub mod bolt;
// 3.6 c-bolt
pub mod bolt_timeout;
// 3.6 c-t2b
mod build_sweep;
// 3.6 fcy: CALL { } IN TRANSACTIONS and multi-statement requests.
mod in_transactions;
// 3.7: short HTTP reads on the runtime worker.
mod inline_reads;
// 3.6 fddl
mod drop_constraint;
// 3.6 fmw: concurrent auto-commit write statements.
mod concurrent_write;
// 3.6: the pipelined committer gathers returning writers.
pub mod group_gather;
// 3.6: min-version waits on a pending claim, oversized-body drains,
// compact JSON parameters.
mod claim_wait;
mod http_oversize;
mod introspect;
mod isolate;
mod json_params;
mod multi_statement;
#[doc(hidden)]
pub use isolate::running_isolated_reads;
pub use maintenance::{configure_sweep_guards, SweepGuards};
#[doc(hidden)]
pub use read_body::set_read_body_on_query_thread_for_tests;
pub(crate) mod admission; // 3.8
#[doc(hidden)]
pub use admission::set_live_over_for_tests;
pub mod alloc_count; // 3.8
mod maintenance;
pub mod memory;
pub mod metrics;
pub mod panic_log;
mod plan_cost; // 3.8
pub mod prepare_rollback; // 3.8
mod read_body; // 3.6 gate r4 (T03.B)
pub mod recovery;
pub(crate) mod refusal; // 3.8
pub mod registry;
pub mod replica; // 3.6 c-replica
mod replica_answer; // 3.6
#[cfg(test)]
mod replica_answer_tests; // 3.6
#[cfg(test)]
mod replica_tests; // 3.6 c-replica
#[cfg(test)]
mod rv_commit_tests;
#[cfg(test)]
mod s1_outcome_tests; // 3.6
pub mod shared;
#[doc(hidden)]
pub mod short_reads;
mod single_tenant_warm;
pub mod statement_cache;
mod statement_overhead;
#[cfg(test)]
pub(crate) mod test_process;
// 3.6 fw2: statement lifecycle and admission (write off the runtime, cancel
// on disconnect, per-request timeouts, inline group commit, trivial reads,
// packed vector parameters).
#[doc(hidden)]
pub mod statement;
pub mod tls;
// 3.6 p2
mod version_token;
// OIDC/JWT bearer-token validation (RFC-015 Wave A). Optional: only compiled
// with the `jwt` Cargo feature, which adds reqwest + jsonwebtoken.
#[cfg(feature = "jwt")]
pub mod jwt;
// External policy decision point (RFC-015 Wave B). Optional: only compiled with
// the `pdp` Cargo feature (adds reqwest). An OPA-backed `AuthzHook`.
#[cfg(feature = "pdp")]
pub mod pdp;

use std::sync::Arc;
use std::time::Duration;

use axum::body::HttpBody as _;
use axum::extract::{DefaultBodyLimit, Extension, Path, State};
use axum::http::{HeaderValue, StatusCode};
use axum::middleware::{self, Next};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde::{Deserialize, Serialize};
use tokio::net::TcpListener;
use tokio::sync::Mutex;
use tracing::{error, info, warn};

#[cfg(test)]
use namidb_query::execute_write_staged_with_deadline;
use namidb_query::{execute_with_limits, Params, RuntimeValue, StatsCatalog, WriteOutcome};
#[cfg(test)]
use namidb_query::{parse as cypher_parse, plan as build_plan};
use namidb_storage::{Manifest, ManifestStore, SnapshotCell, SweepOptions, WriterSession};

use crate::auth::{AuthConfig, Principal};
use crate::maintenance::{request_compaction, CompactionScheduler};
use crate::metrics::{CompactionTrigger, Metrics, Protocol, QueryKind, WriterLockKind};
use crate::recovery::WriterHealth;
use crate::registry::{NamespaceRegistry, NamespaceState};
use crate::shared::SharedAppState;

/// Default limit for the JSON body accepted by `/v0/cypher`
/// (`--http-max-body-bytes` / `NAMIDB_HTTP_MAX_BODY_BYTES`).
///
/// 16 MiB holds a batch of several hundred 1024-dimension embeddings, which
/// is what a vector bulk load sends; the old 2 MiB fit about 100. The same
/// value drives both the body-limit layer and the pre-decode memory
/// reservation, so the two can never become contradictory bounds, and every
/// request still reserves its projected working set (16x its wire size)
/// before its JSON is decoded.
pub const DEFAULT_HTTP_CYPHER_BODY_LIMIT_BYTES: usize = 16 * 1024 * 1024;
/// Conservative serde_json + RuntimeValue + execution amplification charged
/// before the JSON extractor allocates. This mirrors Bolt's measured 16x
/// decode working-set rail.
const HTTP_MEMORY_BYTES_PER_WIRE_BYTE: usize = 16;
const HTTP_MEMORY_BASE_BYTES: usize = 64 * 1024;

fn estimated_http_request_memory_bytes(wire_bytes: usize) -> usize {
    HTTP_MEMORY_BASE_BYTES
        .saturating_add(wire_bytes.saturating_mul(HTTP_MEMORY_BYTES_PER_WIRE_BYTE))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum HttpBodyAdmissionError {
    InvalidContentLength,
    TooLarge { observed: u64 },
}

/// Conservative wire-size bound available before Axum materialises JSON.
///
/// A valid Content-Length is exact. Without it, a body implementation may
/// still expose an exact/upper size hint (ordinary small test/client bodies
/// do); genuinely chunked/unknown bodies reserve the same real two-MiB limit
/// the extractor enforces instead of being rejected merely for lacking the
/// header.
fn http_cypher_wire_bytes(
    request: &axum::extract::Request,
    limit: usize,
) -> Result<usize, HttpBodyAdmissionError> {
    let content_length = request
        .headers()
        .get(axum::http::header::CONTENT_LENGTH)
        .map(|value| {
            value
                .to_str()
                .ok()
                .and_then(|raw| raw.parse::<u64>().ok())
                .ok_or(HttpBodyAdmissionError::InvalidContentLength)
        })
        .transpose()?;
    let observed = content_length
        .or_else(|| request.body().size_hint().upper())
        .unwrap_or(limit as u64);
    if observed > limit as u64 {
        return Err(HttpBodyAdmissionError::TooLarge { observed });
    }
    usize::try_from(observed).map_err(|_| HttpBodyAdmissionError::TooLarge { observed })
}

/// Process-wide configuration assembled from CLI flags or env vars.
#[derive(Debug, Clone)]
pub struct Config {
    pub store_uri: String,
    pub listen: std::net::SocketAddr,
    /// Bearer token granting read-write access. Production callers should
    /// set a long random secret. For read-only tokens or several tokens, use
    /// `auth_tokens_file`. When no auth source is configured at all, the
    /// server refuses to boot unless `no_auth` is set.
    pub auth_token: Option<String>,
    /// Path to a JSON file of tokens, each with a `read-only` or
    /// `read-write` role. Takes precedence over `auth_token` when set. `None`
    /// falls back to `auth_token`.
    pub auth_tokens_file: Option<std::path::PathBuf>,
    /// How often to re-read `auth_tokens_file` and hot-swap the token set
    /// (content-compare; malformed files keep the current set). Zero
    /// disables the reload task.
    pub auth_tokens_reload_interval: Duration,
    /// Explicit opt-in to run without any authentication (every request is
    /// anonymous read-write). Without this, a boot with no auth source
    /// configured fails instead of silently serving open — an unset
    /// `NAMIDB_AUTH_TOKEN` in production should be a crash, not a log line.
    pub no_auth: bool,
    /// RFC-034 group commit coalescing window. Zero (the default) keeps
    /// inline per-request commits — identical behaviour to every release
    /// before it. A small window (1-5 ms) lets concurrently arriving writes
    /// share one WAL append + manifest CAS, lifting the interactive write
    /// floor (~1/commit-RTT) to roughly `group size / commit-RTT`, at the
    /// cost of up to `window` extra latency for a lone write. Single-tenant
    /// only for now.
    pub group_commit_window: Duration,
    /// Destination-URI allowlist prefix for `POST /v0/admin/backup`
    /// (single-tenant only). `None` disables the endpoint: accepting a
    /// client-supplied destination without an operator-configured allowlist
    /// would let any read-write token exfiltrate the namespace anywhere the
    /// server's ambient cloud credentials can write.
    pub backup_target_uri: Option<String>,
    /// OIDC/JWT validation config. `None` = JWT auth disabled (static tokens
    /// or open mode). Only present under the `jwt` feature.
    #[cfg(feature = "jwt")]
    pub jwt: Option<crate::jwt::JwtConfig>,
    /// External policy-decision-point URL (OPA-style). `None` = no PDP
    /// (allow-all NoOp). Only present under the `pdp` feature.
    #[cfg(feature = "pdp")]
    pub pdp_url: Option<String>,
    pub flush_interval: Duration,
    /// Interval for the background maintenance task (L0->L1 compaction +
    /// orphan sweep). `Duration::ZERO` disables it.
    pub compaction_interval: Duration,
    /// Minimum age before the orphan sweep may delete an unreachable immutable
    /// object. Live readers are protected independently by the exact retention
    /// horizon; this age guards the upload-before-manifest/pointer-CAS window.
    pub sweep_min_age: Duration,
    /// Age guard for an object the sweep proves was installed once: it is
    /// referenced by a manifest version the sweep retires (a compaction input
    /// merged away, a replaced search segment, a flushed WAL segment) and by
    /// no retained version. It cannot be an in-flight upload, so it does not
    /// wait out `sweep_min_age`; this short grace covers readers in other
    /// processes that hold no retention pin. Capped at `sweep_min_age`.
    pub sweep_superseded_min_age: Duration,
    /// When `true` (the default) the orphan sweep deletes unreachable
    /// immutable bodies, WALs, manifests, and pointers; the retention horizon
    /// (RFC-027) makes that safe by construction. Set `false` for a dry-run
    /// that only logs what it would free.
    pub sweep_delete: bool,
    /// How long every manifest version stays restorable for a point-in-time
    /// backup (`as_of` on `POST /v0/admin/backup`, listed by `GET
    /// /v0/admin/restore-points`). The maintenance loop keeps the namespace's
    /// restore point window lease ([`namidb_storage::restore_point`]) before
    /// each sweep, so the sweep keeps that much history and everything it
    /// references. `Duration::ZERO` (the default) turns it off and releases a
    /// lease left from an earlier run. Requires `compaction_interval > 0`.
    pub restore_point_retention: Duration,
    /// Bolt listener address. `None` keeps the protocol off (HTTP only).
    pub bolt_listen: Option<std::net::SocketAddr>,
    /// Maximum body size for one authenticated Bolt message. The
    /// unauthenticated handshake/LOGON path always keeps its strict 64 KiB
    /// ceiling. Must be non-zero.
    pub bolt_max_message_bytes: usize,
    /// Idle timeout for an open Bolt explicit transaction. While a
    /// transaction is open the writer lock is held, so an idle client would
    /// pin it; after this long without a message the transaction is rolled
    /// back and failed. `Duration::ZERO` disables the timeout.
    pub bolt_tx_timeout: Duration,
    /// Wall-clock deadline for a single read query (HTTP and Bolt, including
    /// in-transaction reads). A runaway scan or expansion is aborted with a
    /// timeout error rather than pinning a worker. `Duration::ZERO` disables
    /// it.
    pub query_timeout: Duration,
    /// Wall-clock deadline for a single write query: an HTTP / Bolt
    /// auto-commit statement, or each statement of a Bolt explicit
    /// transaction. A runaway MERGE/DELETE is aborted cooperatively rather
    /// than pinning the single writer, and its pending batch is discarded so
    /// nothing partial is committed. `Duration::ZERO` disables it; the CLI
    /// defaults it to 60s, independent of `query_timeout`.
    pub write_timeout: Duration,
    /// Maximum rows a single read-query operator may materialise. A query
    /// whose operator output would exceed this aborts with a row-cap error
    /// instead of risking an out-of-memory blow-up (e.g. a cross product).
    /// `0` disables it.
    pub query_row_cap: usize,
    /// L0-count high-water mark per bucket that triggers a compaction as
    /// soon as a flush crosses it, instead of waiting for the periodic
    /// compaction tick (RFC-027 P5). Keeps read amplification bounded under
    /// sustained writes. `0` disables the reactive trigger.
    pub compaction_l0_trigger: usize,
    /// L0-count per bucket above which writes are softly stalled by
    /// `write_stall_delay` (RFC-027 P5), so the writer cannot outrun
    /// compaction without bound. `0` disables the stall.
    pub write_stall_l0: usize,
    /// Delay applied to a write when L0 is above `write_stall_l0`.
    pub write_stall_delay: Duration,
    /// Memtable byte size at which a committed write triggers a flush
    /// immediately (instead of waiting for `flush_interval`). Bounds the
    /// un-flushed working set by bytes, not just wall clock — a burst loader
    /// at hundreds of MB/s can otherwise accept gigabytes between ticks and
    /// OOM when the flush's CPU phase (~2-3x amplification) runs. `0`
    /// disables the trigger.
    pub memtable_flush_bytes: usize,
    /// Memtable byte size above which writes are softly stalled
    /// (backpressure) until the flush catches up. `0` disables the stall.
    pub memtable_stall_bytes: usize,
    /// Bound on how long a foreground auto-commit write (HTTP `/v0/cypher`,
    /// Bolt auto-commit) or a Bolt `BEGIN` may wait to acquire the writer
    /// mutex before failing fast with 503 / a transient Bolt error — so
    /// request queues stay bounded behind a stuck or long-held writer.
    /// Infrequent DDL and admin flush keep the unbounded wait; background
    /// flush/compaction/recovery always wait as long as it takes.
    /// `Duration::ZERO` disables the bound.
    pub writer_lock_timeout: Duration,
    /// Largest JSON body `/v0/cypher` accepts, in bytes (HTTP 413 above
    /// it). Must be non-zero.
    pub http_max_body_bytes: usize,
    /// Ceiling on a whole HTTP request (body read + handler). `None` derives
    /// a default that can never truncate the configured query/write budgets;
    /// `ZERO` disables the layer. An explicit value BELOW `query_timeout` or
    /// `write_timeout` silently converts those 504/timeout outcomes into a
    /// 408 at this ceiling, so boot warns about it.
    pub http_request_timeout: Option<Duration>,
    /// PEM certificate-chain file enabling TLS on the HTTP and Bolt
    /// listeners. Must be set together with `tls_key`; when both are `None`
    /// the server serves plaintext.
    pub tls_cert: Option<std::path::PathBuf>,
    /// PEM private-key file paired with `tls_cert`.
    pub tls_key: Option<std::path::PathBuf>,
    /// Wall-clock at or above which a query is logged at `warn!` as a slow
    /// query (the statement text, never its parameters). The Prometheus
    /// counters and latency histograms at `/v0/metrics` are always on
    /// regardless of this. `Duration::ZERO` disables the slow-query log.
    pub slow_query_threshold: Duration,
    /// Multi-tenant mode: when `true`, the server accepts a namespace via
    /// path parameter (`/:namespace/v0/...`) or header (`X-NamiDB-Namespace`)
    /// and routes to a per-namespace `WriterSession`. When `false`, the server
    /// serves a single namespace (backward-compatible mode).
    pub multi_tenant: bool,
    /// Default namespace for backward compatibility. When `multi_tenant` is
    /// `false`, this namespace is opened at boot and all requests go to it.
    /// When `multi_tenant` is `true`, this is the fallback when no namespace
    /// is specified.
    pub default_namespace: String,
    /// Maximum number of concurrent namespaces in multi-tenant mode. When
    /// the cap is reached, idle namespaces are evicted oldest-first.
    /// `0` means unlimited (use with caution).
    pub max_namespaces: usize,
    /// Idle eviction timeout for namespaces in multi-tenant mode. A namespace
    /// unused for this long is eligible for eviction when at capacity.
    pub namespace_idle_timeout: Duration,
    /// What a fenced writer does: reopen and take the epoch back (`Steal`,
    /// the default) or stay degraded and leave the namespace to the peer
    /// that claimed it (`Yield`). Applies to every namespace this process
    /// serves.
    pub fence_policy: recovery::FencePolicy,
}

/// `(manifest_version, catalog)` memoised behind a mutex and shared across
/// cloned [`AppState`]s. `None` until the first read query builds it.
type CatalogCache = Arc<std::sync::Mutex<Option<(u64, Arc<StatsCatalog>)>>>;

/// Shared application state — one `WriterSession` (single-writer
/// invariant) plus the auth token reference and a [`SnapshotCell`]
/// readers consume to serve reads in parallel without taking the
/// writer mutex. See RFC-021.
#[derive(Clone)]
pub struct AppState {
    pub writer: Arc<Mutex<WriterSession>>,
    pub snapshot: Arc<SnapshotCell>,
    /// Single-flight background compaction scheduler. It admits at most one
    /// worker plus one basis-fresh follow-up without creating a FIFO task per
    /// flush trigger.
    pub(crate) compaction_scheduler: Arc<CompactionScheduler>,
    /// Memoised optimizer stats, keyed by manifest version. Building the
    /// catalog is `O(ssts)`; without this every read query rebuilt it from
    /// scratch. Shared across cloned `AppState`s (the router clones it per
    /// request) via the inner `Arc`, so all handlers hit one cache.
    catalog_cache: CatalogCache,
    /// Parsed statements and their plans (3.7), per namespace like
    /// `catalog_cache`.
    statement_cache: Arc<statement_cache::StatementCache>,
    /// Accepted bearer tokens and their roles. Empty = open (no auth). Shared
    /// with the Bolt serving path so a read-only token cannot write over
    /// either protocol.
    auth: Arc<AuthConfig>,
    namespace: String,
    /// Per-read-query wall-clock budget. `Duration::ZERO` disables it.
    /// Defaults to disabled; the server sets it from [`Config`] at boot.
    query_timeout: Duration,
    /// Per-write-query wall-clock budget. `Duration::ZERO` disables it.
    /// Defaults to disabled; the server sets it from [`Config`] at boot.
    write_timeout: Duration,
    /// Per-read-query operator row cap. `0` disables it. Defaults to
    /// disabled; the server sets it from [`Config`] at boot.
    query_row_cap: usize,
    /// Soft write-stall threshold and delay (RFC-027 P5). When the worst
    /// bucket's L0 count reaches `write_stall_l0` (and it is non-zero), a
    /// committed write waits `write_stall_delay` before returning, applying
    /// backpressure so the writer cannot outrun compaction. Defaults to
    /// disabled; the server sets them from [`Config`] at boot.
    write_stall_l0: usize,
    write_stall_delay: Duration,
    /// Byte thresholds for memtable-driven flushing: at
    /// `memtable_flush_bytes` a committed write nudges the flush task
    /// (`flush_notify`) instead of waiting out the timer; at
    /// `memtable_stall_bytes` the write is additionally stalled, so a burst
    /// loader cannot grow the memtable to OOM between ticks (the flush's CPU
    /// phase amplifies RAM ~2-3x, so wall-clock alone is not a bound). `0`
    /// disables each. The server sets them from [`Config`] at boot.
    memtable_flush_bytes: usize,
    memtable_stall_bytes: usize,
    /// L0 SSTs per bucket at which a data write waits for compaction (see
    /// [`effective_write_hard_stall_l0`]). `0` disables it: the default for a
    /// bare state, which runs no maintenance task to drain L0; the server
    /// resolves it from [`Config`] at boot.
    write_hard_stall_l0: usize,
    /// Process-wide RSS/working-set admission shared by HTTP, Bolt, and every
    /// namespace. Unlike the storage cache budget, this observes total
    /// resident memory.
    pub(crate) memory: Arc<memory::MemoryGovernor>,
    /// Foreground writer-lock acquisition bound (see `Config`). `ZERO`
    /// disables it.
    writer_lock_timeout: Duration,
    /// Largest `/v0/cypher` JSON body (see `Config::http_max_body_bytes`).
    http_body_limit: usize,
    /// Wakes the periodic flush task early when the byte threshold is
    /// crossed by a committed write.
    pub flush_notify: Arc<tokio::sync::Notify>,
    /// Last observed memtable size, published by the write/flush paths so
    /// `/v0/health` can report it without touching the writer lock.
    pub memtable_bytes_gauge: Arc<std::sync::atomic::AtomicUsize>,
    /// Process-wide query metrics, shared across every connection on both
    /// serving paths. Rendered at `/v0/metrics` and the home of the
    /// slow-query log. Defaults to a registry with the slow-query log
    /// disabled; the server sets the threshold from [`Config`] at boot.
    pub metrics: Arc<Metrics>,
    /// Pre-execution authorization hook (RFC-015 Wave B). Defaults to
    /// [`authz::NoOpAuthz`] (allow-all), so the gate is behavior-preserving
    /// until a real policy is configured.
    authz: Arc<dyn authz::AuthzHook>,
    /// Writer status for the readiness probe: degraded from a terminal
    /// commit/flush failure (fenced / lost CAS / poisoned) until the
    /// automatic reopen ([`recovery`]) succeeds. Read lock-free by
    /// `/v0/health`.
    pub writer_health: Arc<WriterHealth>,
    /// RFC-034 group commit coordinator. `None` = inline per-request
    /// commits (the default, and always the case for multi-tenant
    /// namespace views for now).
    pub(crate) group_commit: Option<Arc<GroupCommit>>,
    /// Source handles + operator-configured destination allowlist for the
    /// admin backup endpoint. `None` = the endpoint is disabled — a
    /// client-supplied destination URI would otherwise let any read-write
    /// token exfiltrate the namespace anywhere the server's ambient cloud
    /// credentials can write.
    pub(crate) backup: Option<Arc<BackupHandles>>,
    /// Per-namespace read concurrency cap ([`namespace_query_gate`]).
    /// `None` = off, the default.
    pub(crate) query_gate: Option<Arc<tokio::sync::Semaphore>>,
    /// The namespace's committed manifest history, read without the writer
    /// lock by `GET /v0/admin/restore-points` and to resolve a backup's
    /// `as_of`.
    pub(crate) history: ManifestStore,
    /// Sweep settings for `POST /v0/admin/sweep` (the periodic sweep reads
    /// the same values from [`Config`]).
    pub(crate) sweep: Arc<maintenance::SweepSettings>,
    /// 3.6: the registry incarnation a multi-tenant view
    /// ([`Self::for_namespace`]) was built from; `None` single-tenant. The
    /// view's foreground writer locks refuse it once it is retired (or
    /// gone), as the multi-tenant HTTP path does, so a long Bolt statement
    /// cannot write, commit or recover through an evicted incarnation and
    /// fence its successor. Weak: a view must not keep an evicted state
    /// alive.
    pub(crate) incarnation: Option<std::sync::Weak<crate::registry::NamespaceState>>,
    /// 3.6 c-replica: `Some` when this state serves a read replica's
    /// follower (`--role replica`): reads come from its cell and every
    /// write is refused.
    pub(crate) replica: Option<Arc<replica::ReplicaLink>>,
    /// 3.8: the open-time warm-up of this namespace, reported by
    /// `/v0/health` (`warm`) and awaited by `/v0/health?ready=warm`.
    pub(crate) warm: Arc<namidb_storage::warm_status::WarmStatus>,
}

/// See [`AppState::backup`].
pub(crate) struct BackupHandles {
    store: Arc<dyn object_store::ObjectStore>,
    paths: namidb_storage::NamespacePaths,
    /// Destination URIs must equal this prefix or extend it at a `/` or
    /// `?` boundary.
    target_prefix: String,
    /// Single-flight: one snapshot copy at a time; waiters are bounded by
    /// [`ADMIN_FLUSH_WAIT`] and rejected 503 (slot economy, item 40).
    permit: tokio::sync::Semaphore,
}

impl AppState {
    pub fn new(writer: WriterSession, auth_token: Option<String>, namespace: String) -> Self {
        let snapshot = Arc::new(SnapshotCell::new(writer.owned_snapshot()));
        // 3.8: what the open found among the replayed rows, for `/v0/health`.
        let writer_health = WriterHealth::new();
        writer_health.set_stored_values(writer.stored_value_report().map(|r| r.to_string()));
        let history = writer.manifest_store().clone();
        // A single non-empty token is read-write; `None` or an empty string is
        // open (an empty secret would otherwise be a bypass — `Bearer ` would
        // match it). The server overrides this with the resolved multi-token
        // config via `with_auth` at boot.
        let auth = match auth_token {
            Some(secret) if !secret.is_empty() => AuthConfig::single_read_write(secret),
            _ => AuthConfig::open(),
        };
        Self {
            writer: Arc::new(Mutex::new(writer)),
            snapshot,
            compaction_scheduler: Arc::new(CompactionScheduler::new()),
            catalog_cache: Arc::new(std::sync::Mutex::new(None)),
            statement_cache: Arc::default(),
            auth: Arc::new(auth),
            namespace,
            query_timeout: Duration::ZERO,
            write_timeout: Duration::ZERO,
            query_row_cap: 0,
            write_stall_l0: 0,
            write_stall_delay: Duration::ZERO,
            memtable_flush_bytes: 0,
            memtable_stall_bytes: 0,
            write_hard_stall_l0: 0,
            memory: Arc::new(memory::MemoryGovernor::new(
                memory::DEFAULT_MEMORY_MAX_BYTES,
            )),
            writer_lock_timeout: Duration::ZERO,
            http_body_limit: DEFAULT_HTTP_CYPHER_BODY_LIMIT_BYTES,
            flush_notify: Arc::new(tokio::sync::Notify::new()),
            memtable_bytes_gauge: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
            metrics: Metrics::new(env!("CARGO_PKG_VERSION"), Duration::ZERO),
            authz: Arc::new(authz::NoOpAuthz),
            writer_health,
            group_commit: None,
            backup: None,
            // One namespace: the process-wide gate already caps it.
            query_gate: None,
            history,
            sweep: Arc::new(maintenance::SweepSettings::default()),
            incarnation: None,
            replica: None,
            // No warm-up runs unless the server starts one (`run`).
            warm: namidb_storage::warm_status::WarmStatus::off(),
        }
    }

    /// 3.8: start this namespace's open-time warm-up (read metadata,
    /// vector codes, full-text metadata, label count seeds, then the
    /// published-state follow loop) and report it in `/v0/health`; with
    /// `NAMIDB_PREFETCH=0` or `NAMIDB_SINGLE_TENANT_WARM=0` nothing runs and
    /// the state is `off`. Needs a Tokio runtime. `run` calls it.
    pub fn with_warm_up(self) -> Self {
        let warm = single_tenant_warm::status_for_open();
        self.with_warm_status(warm)
    }

    /// [`Self::with_warm_up`] with an explicit readiness bound, for tests
    /// (`enabled = false` is the `off` state).
    #[doc(hidden)]
    pub fn with_warm_up_for_tests(self, enabled: bool, max_wait: Duration) -> Self {
        let warm = if enabled {
            namidb_storage::warm_status::WarmStatus::started(max_wait)
        } else {
            namidb_storage::warm_status::WarmStatus::off()
        };
        self.with_warm_status(warm)
    }

    fn with_warm_status(mut self, warm: Arc<namidb_storage::warm_status::WarmStatus>) -> Self {
        self.warm = warm;
        single_tenant_warm::spawn(
            Arc::clone(&self.snapshot),
            self.namespace.clone(),
            Arc::clone(&self.warm),
        );
        self
    }

    /// Enable RFC-034 group commit with the given coalescing window
    /// (builder style). A zero window leaves inline commits in place. The
    /// caller must also spawn [`group_committer_loop`] on the finished
    /// state — without it, grouped writes would wait forever.
    pub fn with_group_commit(mut self, window: Duration) -> Self {
        if !window.is_zero() {
            self.group_commit = Some(Arc::new(GroupCommit::new(window)));
        }
        self
    }

    /// Spawn this state's [`group_committer_loop`] (no-op when group commit
    /// is disabled). The cancel sender lives inside the task, so the loop
    /// runs until process exit — single-tenant lifetime.
    pub(crate) fn spawn_group_committer(&self) {
        let Some(group) = self.group_commit.clone() else {
            return;
        };
        let handles = CommitterHandles {
            writer: self.writer.clone(),
            snapshot: self.snapshot.clone(),
            writer_health: self.writer_health.clone(),
            namespace: self.namespace.clone(),
            group,
            memtable_bytes_gauge: Some(self.memtable_bytes_gauge.clone()),
        };
        let (cancel_tx, cancel_rx) = tokio::sync::watch::channel(false);
        tokio::spawn(async move {
            let _keep_alive = cancel_tx;
            group_committer_loop(handles, cancel_rx).await;
        });
    }

    /// Assemble a single-namespace view over a multi-tenant namespace: the
    /// per-namespace handles come from the registry's
    /// [`crate::registry::NamespaceState`], the process-wide config from
    /// [`SharedAppState`]. Cheap (Arc clones); built per Bolt statement so
    /// eviction/reopen always resolves to the current incarnation.
    pub(crate) fn for_namespace(
        shared: &SharedAppState,
        ns: &Arc<crate::registry::NamespaceState>,
    ) -> Self {
        Self {
            history: ns.history.clone(),
            writer: ns.writer.clone(),
            snapshot: ns.snapshot.clone(),
            compaction_scheduler: ns.compaction_scheduler.clone(),
            catalog_cache: ns.catalog_cache.clone(),
            statement_cache: ns.statement_cache.clone(),
            auth: shared.auth.clone(),
            namespace: ns.namespace.clone(),
            query_timeout: shared.query_timeout,
            write_timeout: shared.write_timeout,
            query_row_cap: shared.query_row_cap,
            write_stall_l0: shared.write_stall_l0,
            write_stall_delay: shared.write_stall_delay,
            memtable_flush_bytes: shared.memtable_flush_bytes,
            memtable_stall_bytes: shared.memtable_stall_bytes,
            write_hard_stall_l0: shared.write_hard_stall_l0,
            memory: shared.memory.clone(),
            writer_lock_timeout: shared.writer_lock_timeout,
            http_body_limit: shared.http_body_limit,
            flush_notify: ns.flush_notify.clone(),
            // Per-view gauge: the multi-tenant health path reports memtable
            // bytes from the writer itself, so the gauge is only a
            // single-tenant convenience.
            memtable_bytes_gauge: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
            metrics: shared.metrics.clone(),
            authz: shared.authz.clone(),
            writer_health: ns.writer_health.clone(),
            // The registry owns the per-namespace coordinator (and its
            // committer task, cancelled on eviction); views share it so the
            // Bolt multi-tenant path groups too.
            group_commit: ns.group_commit.clone(),
            backup: None,
            query_gate: ns.query_gate.clone(),
            sweep: Arc::new(shared.registry.sweep_settings()),
            incarnation: Some(Arc::downgrade(ns)),
            replica: ns.replica.clone(),
            warm: ns.warm.clone(),
        }
    }

    /// Whether this view's registry incarnation was evicted (always `false`
    /// single-tenant). Meaningful after the writer is held: eviction marks
    /// the incarnation retired before it waits for the writer mutex.
    pub(crate) fn incarnation_retired(&self) -> bool {
        self.incarnation
            .as_ref()
            .is_some_and(|ns| ns.upgrade().is_none_or(|ns| ns.is_retired()))
    }

    /// Sweep settings used by `POST /v0/admin/sweep` (builder style).
    pub(crate) fn with_sweep_settings(mut self, sweep: maintenance::SweepSettings) -> Self {
        self.sweep = Arc::new(sweep);
        self
    }

    /// Enable the admin backup endpoint (builder style): the namespace's
    /// object-store handles plus the destination-URI allowlist prefix.
    pub fn with_backup(
        mut self,
        store: Arc<dyn object_store::ObjectStore>,
        paths: namidb_storage::NamespacePaths,
        target_prefix: String,
    ) -> Self {
        self.backup = Some(Arc::new(BackupHandles {
            store,
            paths,
            target_prefix,
            permit: tokio::sync::Semaphore::new(1),
        }));
        self
    }

    /// Attach a pre-execution authorization hook (builder style). Defaults to
    /// allow-all ([`authz::NoOpAuthz`]).
    pub fn with_authz(mut self, authz: Arc<dyn authz::AuthzHook>) -> Self {
        self.authz = authz;
        self
    }

    /// Set the slow-query threshold (builder style). `Duration::ZERO` leaves
    /// the slow-query log off. Replaces the metrics registry, so call this at
    /// boot before any query is served.
    pub fn with_slow_query_threshold(mut self, threshold: Duration) -> Self {
        self.metrics = Metrics::new(env!("CARGO_PKG_VERSION"), threshold);
        self
    }

    /// Set the soft write-stall threshold and delay (builder style). A
    /// threshold of `0` leaves writes unstalled.
    pub fn with_write_stall(mut self, l0_threshold: usize, delay: Duration) -> Self {
        self.write_stall_l0 = l0_threshold;
        self.write_stall_delay = delay;
        self
    }

    /// Set the memtable byte thresholds (builder style): `flush_bytes` nudges
    /// the flush task early, `stall_bytes` applies write backpressure. `0`
    /// disables each.
    pub fn with_memtable_thresholds(mut self, flush_bytes: usize, stall_bytes: usize) -> Self {
        self.memtable_flush_bytes = flush_bytes;
        self.memtable_stall_bytes = stall_bytes;
        self
    }

    /// Set the L0 hard write bound (builder style): at `l0` SSTs in one
    /// bucket a data write waits for compaction to drain L0, and answers the
    /// retryable writer-busy error when that does not happen within the
    /// writer-lock bound. `0` disables it. Only set it where a maintenance
    /// task drains L0 below `l0` on its own (see
    /// [`effective_write_hard_stall_l0`]).
    pub fn with_write_hard_stall_l0(mut self, l0: usize) -> Self {
        self.write_hard_stall_l0 = l0;
        self
    }

    /// Attach the process-wide total-memory admission governor.
    pub fn with_memory_governor(mut self, memory: Arc<memory::MemoryGovernor>) -> Self {
        self.memory = memory;
        self
    }

    /// Set what a fenced writer does (builder style). Call it before
    /// [`AppState::spawn_group_committer`]: it replaces the writer health
    /// handle that the committer clones.
    pub fn with_fence_policy(mut self, policy: recovery::FencePolicy) -> Self {
        let stored_values = self.writer_health.stored_values();
        self.writer_health = WriterHealth::with_fence_policy(policy);
        self.writer_health.set_stored_values(stored_values);
        self
    }

    /// Set the foreground writer-lock acquisition bound (builder style).
    /// `Duration::ZERO` disables it.
    pub fn with_writer_lock_timeout(mut self, timeout: Duration) -> Self {
        self.writer_lock_timeout = timeout;
        self
    }

    /// Set the largest `/v0/cypher` JSON body accepted (builder style).
    /// Call it before [`build_router`], which reads it.
    pub fn with_http_body_limit(mut self, bytes: usize) -> Self {
        self.http_body_limit = bytes.max(1);
        self
    }

    /// If a write should be stalled given the worst bucket's current L0
    /// count and the live memtable size, the delay to apply; otherwise
    /// `None`. The caller samples both while holding the writer lock, then
    /// sleeps after releasing it.
    pub(crate) fn write_stall_for(&self, max_l0: usize, memtable_bytes: usize) -> Option<Duration> {
        if self.write_stall_l0 > 0
            && max_l0 >= self.write_stall_l0
            && self.write_stall_delay > Duration::ZERO
        {
            return Some(self.write_stall_delay);
        }
        if self.memtable_stall_bytes > 0 && memtable_bytes >= self.memtable_stall_bytes {
            // The byte backstop must bite even when the L0 stall is not
            // configured; fall back to a small fixed delay.
            return Some(if self.write_stall_delay > Duration::ZERO {
                self.write_stall_delay
            } else {
                Duration::from_millis(20)
            });
        }
        None
    }

    /// Post-commit bookkeeping, sampled while the writer lock is still held:
    /// publish the memtable gauge, nudge the flush task when the byte
    /// threshold is crossed, and return the backpressure delay (if any) to
    /// apply AFTER the lock is released.
    pub(crate) fn after_commit_backpressure(&self, writer: &WriterSession) -> Option<Duration> {
        let bytes = writer.memtable_bytes();
        self.memtable_bytes_gauge
            .store(bytes, std::sync::atomic::Ordering::Relaxed);
        if flush_due(bytes, self.memtable_flush_bytes, self.memtable_stall_bytes) {
            self.flush_notify.notify_one();
        }
        self.write_stall_for(writer.max_l0_bucket_len(), bytes)
    }

    /// Acquire the writer mutex within the configured foreground bound.
    /// `None` = timed out; the caller answers 503 (HTTP) or a transient
    /// Bolt failure. Background tasks (flush/compaction/recovery) do NOT
    /// use this — they may wait as long as it takes.
    pub(crate) async fn lock_writer_bounded(
        &self,
        kind: WriterLockKind,
    ) -> Option<tokio::sync::MutexGuard<'_, WriterSession>> {
        let started = std::time::Instant::now();
        let guard = lock_writer_bounded(&self.writer, self.writer_lock_timeout).await;
        self.metrics
            .observe_writer_lock(kind, started.elapsed(), guard.is_some());
        guard.filter(|_| !self.incarnation_retired())
    }

    /// [`Self::lock_writer_bounded`] for a data write: also waits while the
    /// memtable or L0 is at its hard bound (see [`lock_writer_with_room`]).
    /// Schema DDL keeps the plain bounded lock, so an operator can still drop
    /// an index while writes are held back.
    // 3.6 fw2: the Bolt auto-commit path takes the owned guard now.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) async fn lock_writer_for_write(
        &self,
        kind: WriterLockKind,
    ) -> Option<tokio::sync::MutexGuard<'_, WriterSession>> {
        let started = std::time::Instant::now();
        let guard = lock_writer_with_room(
            &self.writer,
            self.writer_lock_timeout,
            memtable_hard_bytes(self.memtable_stall_bytes),
            self.write_hard_stall_l0,
            &self.flush_notify,
        )
        .await;
        self.metrics
            .observe_writer_lock(kind, started.elapsed(), guard.is_some());
        // A retired incarnation is closed to writes: `None` answers
        // like a busy writer, which the client retries on the successor.
        guard.filter(|_| !self.incarnation_retired())
    }

    /// [`Self::lock_writer_for_write`] returning an owned guard: for an
    /// explicit Bolt transaction, which holds the writer across client round
    /// trips, and for an HTTP write that waits for room in its handler.
    pub(crate) async fn lock_writer_owned_for_write(
        &self,
        kind: WriterLockKind,
    ) -> Option<tokio::sync::OwnedMutexGuard<WriterSession>> {
        let started = std::time::Instant::now();
        let guard = lock_writer_owned_with_room(
            &self.writer,
            self.writer_lock_timeout,
            memtable_hard_bytes(self.memtable_stall_bytes),
            self.write_hard_stall_l0,
            &self.flush_notify,
        )
        .await;
        self.metrics
            .observe_writer_lock(kind, started.elapsed(), guard.is_some());
        // A retired incarnation is closed to writes: `None` answers
        // like a busy writer, which the client retries on the successor.
        guard.filter(|_| !self.incarnation_retired())
    }

    /// Set the per-read-query timeout (builder style). `Duration::ZERO`
    /// leaves reads unbounded.
    pub fn with_query_timeout(mut self, timeout: Duration) -> Self {
        self.query_timeout = timeout;
        self
    }

    /// Set the per-write-query timeout (builder style). `Duration::ZERO`
    /// leaves writes unbounded.
    pub fn with_write_timeout(mut self, timeout: Duration) -> Self {
        self.write_timeout = timeout;
        self
    }

    /// Replace the auth configuration (builder style). The server calls this
    /// at boot with the resolved token set (single token, tokens file, or
    /// open). Shared by clone with the Bolt serving path.
    pub fn with_auth(mut self, auth: Arc<AuthConfig>) -> Self {
        self.auth = auth;
        self
    }

    /// The accepted tokens, shared with the Bolt listener.
    pub(crate) fn auth(&self) -> Arc<AuthConfig> {
        self.auth.clone()
    }

    /// Set the per-read-query operator row cap (builder style). `0` leaves
    /// reads uncapped.
    pub fn with_query_row_cap(mut self, row_cap: usize) -> Self {
        self.query_row_cap = row_cap;
        self
    }

    /// Deadline for a read query starting now, or `None` when the timeout
    /// is disabled. Computed per query so each read gets the full budget.
    /// This namespace's handles for automatic index builds.
    pub(crate) fn auto_index_target(&self) -> auto_index::Target {
        auto_index::Target {
            namespace: self.namespace.clone(),
            writer: Arc::clone(&self.writer),
            snapshot: Arc::clone(&self.snapshot),
            compaction_scheduler: Arc::clone(&self.compaction_scheduler),
            writer_health: Arc::clone(&self.writer_health),
            metrics: Arc::clone(&self.metrics),
        }
    }

    pub(crate) fn query_deadline(&self) -> Option<std::time::Instant> {
        (self.query_timeout > Duration::ZERO)
            .then(|| std::time::Instant::now() + self.query_timeout)
    }

    /// Deadline for a write query starting now, or `None` when the timeout
    /// is disabled. Computed per statement so each write gets the full budget.
    pub(crate) fn write_deadline(&self) -> Option<std::time::Instant> {
        (self.write_timeout > Duration::ZERO)
            .then(|| std::time::Instant::now() + self.write_timeout)
    }

    /// Operator row cap for a read query, or `None` when disabled.
    pub(crate) fn query_row_cap(&self) -> Option<usize> {
        (self.query_row_cap > 0).then_some(self.query_row_cap)
    }

    /// Optimizer [`StatsCatalog`] for `manifest`, built once per manifest
    /// version and reused across queries until the next write bumps the
    /// version. Every commit advances `manifest.version`, so a version
    /// match is sufficient for validity — a stale catalog is never served.
    pub(crate) fn catalog_for(&self, manifest: &Manifest) -> Arc<StatsCatalog> {
        let version = manifest.version;
        let mut slot = self.catalog_cache.lock().expect("catalog cache poisoned");
        if let Some((cached_version, catalog)) = slot.as_ref() {
            if *cached_version == version {
                return Arc::clone(catalog);
            }
        }
        let catalog = Arc::new(StatsCatalog::from_manifest(manifest));
        *slot = Some((version, Arc::clone(&catalog)));
        catalog
    }
}

/// Assemble the `axum` router with every public route + auth
/// middleware. `/v0/livez`, `/v0/health`, `/v0/version` and `/v0/metrics` are
/// intentionally excluded from the auth check (a healthcheck probe or a
/// Prometheus scraper carries no token).
/// 3.8: once the open's walk over the rows replayed from the WAL ends (it
/// runs on a thread of its own so the server listens without waiting for
/// it, see [`WriterSession::settle_replay_scan`]), merge it and report the
/// stored values it found in `/v0/health` (`stored_values`). Until then the
/// field is absent; the first write or flush merges the walk too (waiting
/// for it), so no write is checked against a partial name count. Polls the
/// walk every 10 ms without holding the writer while it runs; returns at
/// once when there is no walk, outside a Tokio runtime, or once the
/// namespace closes.
pub(crate) fn spawn_replay_scan_report(
    writer: std::sync::Weak<Mutex<WriterSession>>,
    health: Arc<WriterHealth>,
) {
    let Ok(runtime) = tokio::runtime::Handle::try_current() else {
        return;
    };
    drop(runtime.spawn(async move {
        loop {
            let Some(writer) = writer.upgrade() else {
                return;
            };
            {
                let mut w = writer.lock().await;
                if !w.replay_scan_pending() {
                    // Merged already (a write or a flush came first), or
                    // there was no walk.
                    if health.stored_values().is_none() {
                        health.set_stored_values(w.stored_value_report().map(|r| r.to_string()));
                    }
                    return;
                }
                if w.replay_scan_finished() {
                    w.settle_replay_scan();
                    health.set_stored_values(w.stored_value_report().map(|r| r.to_string()));
                    return;
                }
            }
            drop(writer);
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    }));
}

pub fn build_router(state: AppState) -> Router {
    // The governor names the statements holding memory when it refuses an
    // admission; this is the one place where the state is final.
    state
        .memory
        .attach_query_registry(Arc::clone(state.metrics.queries()));
    // Likewise the writer health handle `/v0/health` reads.
    spawn_replay_scan_report(
        Arc::downgrade(&state.writer),
        Arc::clone(&state.writer_health),
    );
    let public = Router::new()
        .route("/v0/livez", get(livez))
        .route("/v0/health", get(health))
        .route("/v0/version", get(version))
        .route("/v0/metrics", get(metrics_handler));

    // Cypher is the only private HTTP work that creates a query working set.
    // Admission reserves conservative Content-Length/body-limit amplification
    // before its JSON extractor and retains it through the complete response.
    //
    // 3.8: every layer and the handler extract their state per request,
    // so each gets a state that is cheap to clone (one reference count)
    // rather than a copy of the whole `AppState`.
    let admitted = Router::new()
        .route("/v0/cypher", post(cypher))
        .layer(DefaultBodyLimit::max(state.http_body_limit))
        .layer(middleware::from_fn_with_state(
            HttpAdmissionState::of(&state),
            require_memory_admission,
        ))
        .layer(middleware::from_fn_with_state(
            Arc::clone(&state.auth),
            require_auth,
        ))
        .with_state(Arc::new(state.clone()));
    // Flush is an authenticated pressure-relief operation: rejecting it at
    // the same gate as new Cypher work can leave a large memtable with no
    // operator escape hatch. It is excluded from the request timeout; the
    // handler has its own process-wide single-flight gate, while the storage
    // flush restores its frozen memtable on cancellation. Compaction is
    // excluded for the same reason and one more: draining a post-bulk-load L0
    // legitimately runs for minutes, so the outer 120s ceiling would cut every
    // call that was worth making. Their own waiting cap
    // ([`admin_limit_router`]) bounds clients waiting for that gate.
    let maintenance = Router::new()
        .route("/v0/admin/flush", post(admin_flush))
        .route("/v0/admin/compact", post(admin_compact))
        .route("/v0/admin/sweep", post(admin_sweep))
        .route("/v0/admin/backup", post(admin_backup))
        .route("/v0/admin/restore-points", get(admin_restore_points))
        .route("/v0/admin/queries", get(admin_queries))
        .route("/v0/admin/queries/:id/cancel", post(admin_cancel_query))
        // 3.6 c-replica: a replica refuses every admin route that writes.
        .layer(middleware::from_fn_with_state(
            state.clone(),
            replica::refuse_admin_single,
        ))
        .layer(middleware::from_fn_with_state(
            Arc::clone(&state.auth),
            require_auth,
        ));
    // 3.6 c-replica: the published version, long-polled by replicas and
    // routers (both roles). Outside the request cap and timeout: waiting
    // long-polls are bounded by their own cap (`replica::head_on_cell`).
    let replication = Router::new()
        .route("/v0/replication/head", get(replica::head_single))
        .layer(middleware::from_fn_with_state(
            Arc::clone(&state.auth),
            require_auth,
        ))
        .with_state(state.clone());

    // 3.8: the probes and metrics sit outside the request cap, so they
    // answer while it is full (a full cap refuses).
    // So do the operator routes, behind a waiting cap of
    // their own, so listing and cancelling statements and the relief flush
    // stay reachable while Cypher fills the request cap.
    let probes = timeout_router(public).with_state(state.clone());
    normalize_router(
        limit_router(
            Router::new()
                .merge(timeout_router(admitted))
                .with_state(state.clone()),
        )
        .merge(admin_limit_router(maintenance.with_state(state)))
        .merge(probes)
        .merge(replication),
    )
}

/// Default request-processing deadline and global in-flight cap for the HTTP
/// listener. The timeout bounds how long a single request (body read + handler)
/// may run so a slow/stuck client cannot pin a task indefinitely; the
/// concurrency limit caps total in-flight requests so slow connections cannot
/// accumulate without bound and starve the server. Overridable via env.
static HTTP_REQUEST_TIMEOUT: std::sync::OnceLock<Duration> = std::sync::OnceLock::new();

/// Headroom the derived default leaves above the largest query budget, so a
/// statement that legitimately runs to its own deadline reports ITS outcome
/// (504 timeout / 200) instead of being cut by this outer ceiling (408).
const HTTP_TIMEOUT_HEADROOM: Duration = Duration::from_secs(30);

/// Baseline ceiling when nothing else is configured.
const DEFAULT_HTTP_REQUEST_TIMEOUT: Duration = Duration::from_secs(120);

/// Resolve the HTTP request ceiling ONCE at boot, from the explicit setting
/// when given, else derived so it never truncates the configured query and
/// write budgets. Two overlapping deadlines returning different status codes
/// (504 from ours, 408 from the outer layer) was a real field-report
/// confusion: `--query-timeout 300s` still failed at 120s with a 408.
pub(crate) fn resolve_http_request_timeout(config: &Config) -> Duration {
    let explicit = config.http_request_timeout.or_else(|| {
        std::env::var("NAMIDB_HTTP_REQUEST_TIMEOUT")
            .ok()
            .and_then(|s| humantime::parse_duration(&s).ok())
    });
    let resolved = match explicit {
        Some(explicit) => {
            // 3.6: the per-request maxima too, or a request
            // that raised its timeout is cut with a 408 (and its write
            // cancelled) before its own 504.
            for (name, budget) in [
                ("--query-timeout", config.query_timeout),
                ("--write-timeout", config.write_timeout),
                ("NAMIDB_QUERY_TIMEOUT_MAX", statement::query_timeout_max()),
                ("NAMIDB_WRITE_TIMEOUT_MAX", statement::write_timeout_max()),
            ] {
                if !explicit.is_zero() && budget > Duration::ZERO && explicit <= budget {
                    warn!(
                        http_request_timeout = ?explicit,
                        budget_flag = name,
                        budget = ?budget,
                        "the HTTP request ceiling is at or below a query budget; \
                         statements will be cut with 408 before their own timeout \
                         reports 504 — raise --http-request-timeout"
                    );
                }
            }
            explicit
        }
        None => {
            // 3.6 fw2: a request may raise its timeout up to these maxima.
            // 3.6 fmw: a write may spend an optimistic share of its timeout
            // on forks before its pessimistic run gets the full timeout.
            let write = config.write_timeout.max(statement::write_timeout_max());
            let write = write.saturating_add(concurrent_write::optimistic_ceiling(write));
            let largest = config
                .query_timeout
                .max(write)
                .max(statement::query_timeout_max());
            if largest.is_zero() {
                // Budgets disabled: keep the historical ceiling rather than
                // deriving an unbounded one.
                DEFAULT_HTTP_REQUEST_TIMEOUT
            } else {
                DEFAULT_HTTP_REQUEST_TIMEOUT.max(largest.saturating_add(HTTP_TIMEOUT_HEADROOM))
            }
        }
    };
    let _ = HTTP_REQUEST_TIMEOUT.set(resolved);
    resolved
}

fn http_request_timeout() -> Duration {
    if let Some(resolved) = HTTP_REQUEST_TIMEOUT.get() {
        return *resolved;
    }
    // Router built outside `serve` (tests, embedded harnesses): keep the
    // historical env-or-default behaviour.
    std::env::var("NAMIDB_HTTP_REQUEST_TIMEOUT")
        .ok()
        .and_then(|s| humantime::parse_duration(&s).ok())
        .unwrap_or(DEFAULT_HTTP_REQUEST_TIMEOUT)
}

/// 3.8: default of `NAMIDB_HTTP_LISTEN_BACKLOG`.
pub const DEFAULT_LISTEN_BACKLOG: u32 = 4096;

/// 3.8: the accept backlog of the HTTP and Bolt listeners
/// (`NAMIDB_HTTP_LISTEN_BACKLOG`; the kernel caps it at
/// `net.core.somaxconn`). tokio's default of 1024 overflowed when thousands
/// of clients connected at once, and the SYN retransmits that follow (1, 3,
/// 7, 15 s) are waiting the engine cannot see or bound.
pub(crate) fn listen_backlog() -> u32 {
    std::env::var("NAMIDB_HTTP_LISTEN_BACKLOG")
        .ok()
        .and_then(|raw| raw.trim().parse::<u32>().ok())
        .filter(|n| *n > 0)
        .unwrap_or(DEFAULT_LISTEN_BACKLOG)
}

/// 3.8: bind a listener with [`listen_backlog`] (and `SO_REUSEADDR`, as
/// `TcpListener::bind` sets it).
pub(crate) fn bind_listener(addr: std::net::SocketAddr) -> std::io::Result<TcpListener> {
    let socket = if addr.is_ipv4() {
        tokio::net::TcpSocket::new_v4()?
    } else {
        tokio::net::TcpSocket::new_v6()?
    };
    #[cfg(unix)]
    socket.set_reuseaddr(true)?;
    socket.bind(addr)?;
    socket.listen(listen_backlog())
}

fn http_max_concurrency() -> usize {
    std::env::var("NAMIDB_HTTP_MAX_CONCURRENCY")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .filter(|&n| n > 0)
        .unwrap_or(1024)
}

/// Apply the shared HTTP request timeout to ordinary request routes.
///
/// Operator maintenance routes are merged outside this layer: a flush can
/// legitimately outlive the request deadline. The storage-layer restore guard
/// makes client cancellation safe after the memtable has frozen.
fn timeout_router<S>(router: Router<S>) -> Router<S>
where
    S: Clone + Send + Sync + 'static,
{
    let timeout = http_request_timeout();
    if timeout.is_zero() {
        // Explicitly disabled: the per-query and per-write deadlines remain
        // the only bounds, and they report their own status codes.
        return router;
    }
    router.layer(tower_http::timeout::TimeoutLayer::with_status_code(
        axum::http::StatusCode::REQUEST_TIMEOUT,
        timeout,
    ))
}

/// 3.8: every HTTP error answer follows the refusal contract
/// ([`refusal::normalize`]): a `retryable` field, a code on every 5xx, a
/// JSON body on the request-timeout 408, and `Retry-After` exactly when
/// retryable. Outermost, so it also sees the 408 of [`timeout_router`].
fn normalize_router(router: Router) -> Router {
    router.layer(middleware::from_fn(refusal::normalize))
}

/// Keep one process-wide in-flight cap on the Cypher route.
///
/// By default a request over the cap waits for a permit, as in 3.7.
/// 3.8, opt-in with `NAMIDB_HTTP_SHED=1`: a request over the cap waits for
/// a permit at most the read admission window
/// (`NAMIDB_QUERY_ADMISSION_WAIT_MS`; `0` refuses at once) and is then
/// refused (503 `overloaded`, `details.gate: "http"`, `reason:
/// "queue_full"`), instead of waiting with no bound in front of the request
/// timeout. An immediate refusal turned away bursts over the cap that 3.7
/// queued and served within seconds. The probes, metrics and operator
/// routes are outside it ([`admin_limit_router`]).
fn limit_router(router: Router) -> Router {
    let cap = http_max_concurrency();
    if !http_shed() {
        return router.layer(tower::limit::GlobalConcurrencyLimitLayer::new(cap));
    }
    let permits = Arc::new(tokio::sync::Semaphore::new(cap));
    router.layer(middleware::from_fn(
        move |request: axum::extract::Request, next: middleware::Next| {
            let permits = Arc::clone(&permits);
            async move {
                let permit = match Arc::clone(&permits).try_acquire_owned() {
                    Ok(permit) => Some(permit),
                    Err(_) => {
                        let wait = http_cap_wait();
                        if wait.is_zero() {
                            None
                        } else {
                            tokio::time::timeout(wait, permits.acquire_owned())
                                .await
                                .ok()
                                .and_then(Result::ok)
                        }
                    }
                };
                match permit {
                    Some(permit) => {
                        let response = next.run(request).await;
                        drop(permit);
                        response
                    }
                    None => {
                        admission::count_refusal("http", "queue_full");
                        refusal::Refusal::new(
                            "overloaded",
                            format!(
                                "too many HTTP requests in flight ({cap}; \
                                 NAMIDB_HTTP_MAX_CONCURRENCY) — retry after Retry-After"
                            ),
                        )
                        .detail("reason", "queue_full")
                        .detail("gate", "http")
                        .with_queue(refusal::queue_estimate())
                        .into_response()
                    }
                }
            }
        },
    ))
}

/// How long a request over the HTTP cap waits for a permit: the read
/// admission window, never more than the HTTP request ceiling.
fn http_cap_wait() -> Duration {
    let wait = read_admission_wait();
    let ceiling = http_request_timeout();
    if ceiling.is_zero() {
        wait
    } else {
        wait.min(ceiling)
    }
}

/// Default of `NAMIDB_HTTP_ADMIN_MAX_CONCURRENCY`.
pub const DEFAULT_HTTP_ADMIN_MAX_CONCURRENCY: usize = 64;

fn http_admin_max_concurrency() -> usize {
    std::env::var("NAMIDB_HTTP_ADMIN_MAX_CONCURRENCY")
        .ok()
        .and_then(|s| s.trim().parse::<usize>().ok())
        .filter(|&n| n > 0)
        .unwrap_or(DEFAULT_HTTP_ADMIN_MAX_CONCURRENCY)
}

/// The operator routes (flush, compact, sweep, backup, restore points,
/// restore, the statement list and cancel): outside the Cypher cap, so they
/// answer while Cypher fills it, behind a waiting cap of their
/// own (`NAMIDB_HTTP_ADMIN_MAX_CONCURRENCY`, default 64). It bounds the
/// clients queuing behind the flush and compaction single-flight gates;
/// excess requests wait, in order, as all requests did in 3.7. Not under
/// the request timeout (a flush or compaction may run for minutes).
fn admin_limit_router(router: Router) -> Router {
    router.layer(tower::limit::GlobalConcurrencyLimitLayer::new(
        http_admin_max_concurrency(),
    ))
}

/// `NAMIDB_HTTP_SHED=1`: requests over the HTTP cap are refused once they
/// have waited the admission window. Default off: they wait (3.7).
fn http_shed() -> bool {
    matches!(
        std::env::var("NAMIDB_HTTP_SHED")
            .map(|raw| raw.trim().to_ascii_lowercase())
            .as_deref(),
        Ok("1" | "true" | "on" | "yes")
    )
}

/// Build the multi-tenant router with namespace extraction.
///
/// Routes are `/:namespace/v0/...` for all v0 endpoints. The namespace is
/// extracted from the path and used to look up (or create) a per-namespace
/// `WriterSession` via the registry.
///
/// Public endpoints (no auth required):
/// - `/:namespace/v0/livez` - liveness probe
/// - `/:namespace/v0/health` - readiness probe with namespace info
/// - `/v0/version` - process version (no namespace prefix)
/// - `/v0/metrics` - Prometheus metrics (no namespace prefix)
///
/// Private endpoints (auth required):
/// - `/:namespace/v0/cypher` - execute Cypher queries
/// - `/:namespace/v0/admin/flush` - manual flush
/// - `/:namespace/v0/admin/compact` - drain L0 and block until done
/// - `/:namespace/v0/admin/sweep` - run the orphan sweep now
/// - `/:namespace/v0/admin/backup` - copy a snapshot to an allowlisted URI
/// - `/:namespace/v0/admin/restore-points` - list the restore point window
/// - `/:namespace/v0/admin/restore` - copy an allowlisted backup into a new
///   namespace
pub fn build_multi_tenant_router(shared: SharedAppState) -> Router {
    shared
        .memory
        .attach_query_registry(Arc::clone(shared.metrics.queries()));
    let public = Router::new()
        .route("/v0/version", get(version_multi))
        .route("/v0/metrics", get(metrics_handler_multi));

    // Multi-tenant namespace-scoped routes: /:namespace/v0/...
    // Also register unprefixed /v0/... routes that resolve the namespace from
    // the X-NamiDB-Namespace header (or the configured default), so clients
    // can target a namespace without a path prefix.
    let namespace_public = Router::new()
        .route("/:namespace/v0/livez", get(livez_multi))
        .route("/:namespace/v0/health", get(health_multi))
        .route("/v0/livez", get(livez_multi))
        .route("/v0/health", get(health_multi_unprefixed));

    let namespace_admitted = Router::new()
        .route("/:namespace/v0/cypher", post(cypher_multi))
        .route("/v0/cypher", post(cypher_multi_unprefixed))
        .layer(DefaultBodyLimit::max(shared.http_body_limit))
        .layer(middleware::from_fn_with_state(
            shared.clone(),
            require_memory_admission_multi,
        ))
        .layer(middleware::from_fn_with_state(
            shared.clone(),
            require_auth_multi,
        ));
    let namespace_maintenance = Router::new()
        .route("/:namespace/v0/admin/flush", post(admin_flush_multi))
        .route("/v0/admin/flush", post(admin_flush_multi_unprefixed))
        .route("/:namespace/v0/admin/compact", post(admin_compact_multi))
        .route("/v0/admin/compact", post(admin_compact_multi_unprefixed))
        .route("/:namespace/v0/admin/sweep", post(admin_sweep_multi))
        .route("/v0/admin/sweep", post(admin_sweep_multi_unprefixed))
        .route("/:namespace/v0/admin/backup", post(admin_backup_multi))
        .route("/v0/admin/backup", post(admin_backup_multi_unprefixed))
        .route(
            "/:namespace/v0/admin/restore-points",
            get(admin_restore_points_multi),
        )
        .route(
            "/v0/admin/restore-points",
            get(admin_restore_points_multi_unprefixed),
        )
        .route("/:namespace/v0/admin/restore", post(admin_restore_multi))
        .route("/v0/admin/restore", post(admin_restore_multi_unprefixed))
        .route("/:namespace/v0/admin/queries", get(admin_queries_multi))
        .route(
            "/:namespace/v0/admin/queries/:id/cancel",
            post(admin_cancel_query_multi),
        )
        .route("/v0/admin/queries", get(admin_queries_multi_unprefixed))
        .route(
            "/v0/admin/queries/:id/cancel",
            post(admin_cancel_query_multi_unprefixed),
        )
        // 3.6 c-replica: a replica refuses every admin route that writes.
        .layer(middleware::from_fn_with_state(
            shared.clone(),
            replica::refuse_admin_multi,
        ))
        .layer(middleware::from_fn_with_state(
            shared.clone(),
            require_auth_multi,
        ));
    // 3.6 c-replica: the published version, long-polled by replicas and
    // routers (both roles). Outside the request cap and timeout: waiting
    // long-polls are bounded by their own cap (`replica::head_on_cell`).
    let namespace_replication = Router::new()
        .route("/:namespace/v0/replication/head", get(replica::head_multi))
        .route("/v0/replication/head", get(replica::head_multi_unprefixed))
        .layer(middleware::from_fn_with_state(
            shared.clone(),
            require_auth_multi,
        ))
        .with_state(shared.clone());

    // 3.8: probes and metrics outside the request cap (see build_router),
    // and the operator routes behind their own waiting cap.
    let probes = timeout_router(Router::new().merge(public).merge(namespace_public))
        .with_state(shared.clone());
    normalize_router(
        limit_router(
            Router::new()
                .merge(timeout_router(namespace_admitted))
                .with_state(shared.clone()),
        )
        .merge(admin_limit_router(namespace_maintenance.with_state(shared)))
        .merge(probes)
        .merge(namespace_replication),
    )
}

/// Resolve the namespace for an unprefixed request: the `X-NamiDB-Namespace`
/// header if present and non-empty, else the configured default namespace.
fn namespace_from_header(shared: &SharedAppState, headers: &axum::http::HeaderMap) -> String {
    headers
        .get("x-namidb-namespace")
        .and_then(|v| v.to_str().ok())
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .unwrap_or_else(|| shared.default_namespace.clone())
}

/// Resolve the namespace a multi-tenant request targets, for the auth
/// middleware's per-namespace scoping check.
///
/// **Correctness is load-bearing:** this MUST resolve the exact same namespace
/// the handler will serve, or a scoped token could be authorized for namespace
/// A while the request runs against namespace B (a cross-tenant bypass). To
/// guarantee that, we read the `:namespace` path parameter axum/matchit already
/// captured for the prefixed `/:namespace/v0/...` routes — the same value the
/// handler's `Path<String>` extractor deserializes — instead of re-parsing the
/// URI (which disagreed with matchit for paths like `/v0/v0/...`). Only when no
/// `:namespace` param was captured (a true unprefixed `/v0/...` route) do we
/// fall back to the `X-NamiDB-Namespace` header / default.
fn resolve_request_namespace(
    shared: &SharedAppState,
    params: &axum::extract::RawPathParams,
    headers: &axum::http::HeaderMap,
) -> String {
    for (key, value) in params.iter() {
        if key == "namespace" {
            return value.to_string();
        }
    }
    namespace_from_header(shared, headers)
}

/// Boot the server: parse URI, open a `WriterSession`, optionally
/// spawn a periodic flush task, and serve until the process receives
/// SIGINT.
pub async fn run(config: Config) -> anyhow::Result<()> {
    let memory_max_bytes = match std::env::var("NAMIDB_MEMORY_MAX_BYTES") {
        Ok(raw) => memory::resolve_memory_max_bytes(&raw).map_err(anyhow::Error::msg)?,
        Err(std::env::VarError::NotPresent) => memory::DEFAULT_MEMORY_MAX_BYTES,
        Err(error) => {
            return Err(anyhow::anyhow!(
                "NAMIDB_MEMORY_MAX_BYTES is not valid UTF-8: {error}"
            ))
        }
    };
    run_with_memory_max_bytes(config, memory_max_bytes).await
}

/// Boot the server with an explicit process-wide RSS/working-set ceiling.
///
/// [`run`] retains the 2.0 `Config` shape and reads
/// `NAMIDB_MEMORY_MAX_BYTES` for embedded callers. The per-query
/// working-memory budget is read from `NAMIDB_QUERY_MEMORY_MAX_BYTES`
/// (default `auto`); use [`run_with_memory_limits`] to pass it explicitly.
pub async fn run_with_memory_max_bytes(
    config: Config,
    memory_max_bytes: usize,
) -> anyhow::Result<()> {
    let raw = match std::env::var("NAMIDB_QUERY_MEMORY_MAX_BYTES") {
        Ok(raw) => raw,
        Err(std::env::VarError::NotPresent) => "auto".to_string(),
        Err(error) => {
            return Err(anyhow::anyhow!(
                "NAMIDB_QUERY_MEMORY_MAX_BYTES is not valid UTF-8: {error}"
            ))
        }
    };
    let query_memory_max_bytes = memory::resolve_query_memory_max_bytes(&raw, memory_max_bytes)
        .map_err(anyhow::Error::msg)?;
    run_with_memory_limits(config, memory_max_bytes, query_memory_max_bytes).await
}

/// Consecutive superseded off-lock flushes after which the flush loop may
/// flush under the writer lock, so a stream of DDL can never starve flushes.
///
/// A flush under the lock builds and uploads the whole memtable while every
/// write waits: with a large memtable and a busy store that is minutes, past
/// the write timeout. A superseded flush is therefore retried off-lock, and
/// even past this count the locked flush runs only once writes are held back
/// anyway (the memtable is at its hard bound, see [`flush_under_lock`]). A
/// DDL and an index activation landing during two consecutive off-lock
/// builds used to flip the next flush under the lock with the memtable far
/// from full, stalling every write for ~90 s.
pub(crate) const SUPERSEDED_FLUSHES_BEFORE_LOCKED: u32 = 2;

/// Consecutive superseded off-lock flushes after which the flush loop
/// flushes under the writer lock whatever the memtable size: the progress
/// guarantee when no hard bound is configured or the bound is never reached.
pub(crate) const SUPERSEDED_FLUSHES_FORCE_LOCKED: u32 = 8;

/// Whether the flush loop should flush under the writer lock now, after
/// `superseded` consecutive superseded off-lock flushes, with the memtable at
/// `memtable_bytes` and writes held back from `hard_bytes` (`0` = no bound).
pub(crate) fn flush_under_lock(superseded: u32, memtable_bytes: usize, hard_bytes: usize) -> bool {
    superseded >= SUPERSEDED_FLUSHES_FORCE_LOCKED
        || (superseded >= SUPERSEDED_FLUSHES_BEFORE_LOCKED
            && hard_bytes > 0
            && memtable_bytes >= hard_bytes)
}

/// Fraction of the process memory limit the memtable may reach before a
/// committed write triggers a flush (1/16) or is stalled (1/8).
const MEMTABLE_FLUSH_DIVISOR: usize = 16;
const MEMTABLE_STALL_DIVISOR: usize = 8;

/// The memtable flush and stall thresholds a process with `memory_max_bytes`
/// of memory (`0` = no limit) can hold.
///
/// Each configured threshold is capped at its fraction of the limit; `0`
/// (disabled) stays disabled. The defaults (64 MiB / 256 MiB) suit a host
/// with several GiB. In a 1 GiB container a 256 MiB memtable, plus the copy
/// an off-lock flush keeps while it uploads, plus a compaction and in-flight
/// requests, is more than the process has, and a sustained load is killed
/// before the stall ever throttles it.
pub fn memtable_thresholds_within(
    flush_bytes: usize,
    stall_bytes: usize,
    memory_max_bytes: usize,
) -> (usize, usize) {
    if memory_max_bytes == 0 {
        return (flush_bytes, stall_bytes);
    }
    let cap = |bytes: usize, divisor: usize| {
        if bytes == 0 {
            0
        } else {
            bytes.min((memory_max_bytes / divisor).max(1))
        }
    };
    (
        cap(flush_bytes, MEMTABLE_FLUSH_DIVISOR),
        cap(stall_bytes, MEMTABLE_STALL_DIVISOR),
    )
}

/// The `/v0/cypher` body limit before 3.4: what a request without a
/// `Content-Length` reserved before (32 MiB of projected working set), and
/// the floor [`http_body_limit_within`] never lowers a limit below.
const LEGACY_HTTP_CYPHER_BODY_LIMIT_BYTES: usize = 2 * 1024 * 1024;
/// Fraction of the process memory limit one maximum-size `/v0/cypher`
/// request may reserve before its body is read (1/4).
const HTTP_BODY_RESERVATION_DIVISOR: usize = 4;

/// The `/v0/cypher` body limit a process with `memory_max_bytes` of memory
/// (`0` = no limit) can admit.
///
/// Admission reserves `16 x` the body size before decoding, and a request
/// without a `Content-Length` (a chunked upload) reserves `16 x` the LIMIT,
/// whatever it actually sends. At the 16 MiB default that is 256 MiB per
/// such request: in a 256 MiB container every one of them would be refused
/// with 503, and in 1 GiB only two or three could run at once. The limit is
/// therefore capped so one maximum-size request reserves at most a quarter of
/// the memory limit, and never below the 2 MiB limit earlier releases had.
pub fn http_body_limit_within(limit: usize, memory_max_bytes: usize) -> usize {
    if memory_max_bytes == 0 {
        return limit;
    }
    let fitting = (memory_max_bytes / HTTP_BODY_RESERVATION_DIVISOR)
        .saturating_sub(HTTP_MEMORY_BASE_BYTES)
        / HTTP_MEMORY_BYTES_PER_WIRE_BYTE;
    limit.min(fitting.max(LEGACY_HTTP_CYPHER_BODY_LIMIT_BYTES))
}

/// Boot the server with an explicit process ceiling and per-query
/// working-memory budget (issue #203; `0` disables the budget). The
/// standalone binary uses this entry point for its CLI/env-parsed values.
pub async fn run_with_memory_limits(
    mut config: Config,
    memory_max_bytes: usize,
    query_memory_max_bytes: usize,
) -> anyhow::Result<()> {
    namidb_storage::validate_cache_configuration().map_err(anyhow::Error::msg)?;
    // 3.8.0: the range cache's default eviction follows the kind of store
    // (S3-FIFO in front of an object store), so record it before the cache
    // opens.
    namidb_storage::range_cache::note_primary_store_uri(&config.store_uri);
    // 3.8: planning memory counts against the per-query budget too (it
    // grows linearly with the relationship steps of the statement's
    // patterns, charged per step).
    namidb_query::set_plan_memory_limit(query_memory_max_bytes);
    // 3.8: a malformed NAMIDB_SEARCH_LSM_* value
    // stops the boot here, naming the variable, instead of failing every
    // compaction pass (3.7 stopped the Nodes/edge merges with it, and so
    // every write once L0 was full). An unknown name is only warned about.
    for name in namidb_storage::validate_search_lsm_env()
        .map_err(|error| anyhow::anyhow!("invalid search index compaction setting: {error}"))?
    {
        warn!(env = %name, "unknown NAMIDB_SEARCH_LSM_* variable ignored (a typo?)");
    }
    // 3.8: the commit acknowledgement point (one or two round trips).
    namidb_storage::commit_ack::validate_commit_ack_env().map_err(anyhow::Error::msg)?;
    if namidb_storage::commit_ack::body_ack_enabled() {
        warn!(
            commit_ack = "body",
            storage_format = namidb_storage::format::BODY_ACK_COMMIT_FORMAT,
            "write commits are acknowledged after the WAL segment and manifest body (one round \
             trip; opt-in). Namespaces this server writes are stamped storage format 5: NamiDB \
             3.7 refuses them until a 3.8 server with NAMIDB_COMMIT_ACK=pointer opened them once"
        );
    }
    let (flush_bytes, stall_bytes) = memtable_thresholds_within(
        config.memtable_flush_bytes,
        config.memtable_stall_bytes,
        memory_max_bytes,
    );
    if (flush_bytes, stall_bytes) != (config.memtable_flush_bytes, config.memtable_stall_bytes) {
        info!(
            memory_max_bytes,
            memtable_flush_bytes = flush_bytes,
            memtable_stall_bytes = stall_bytes,
            "memtable thresholds lowered to fit the process memory limit"
        );
        config.memtable_flush_bytes = flush_bytes;
        config.memtable_stall_bytes = stall_bytes;
    }
    if config.bolt_max_message_bytes == 0 {
        anyhow::bail!("NAMIDB_BOLT_MAX_MESSAGE_BYTES must be greater than zero");
    }
    if config.http_max_body_bytes == 0 {
        anyhow::bail!("NAMIDB_HTTP_MAX_BODY_BYTES must be greater than zero");
    }
    let http_max_body_bytes = http_body_limit_within(config.http_max_body_bytes, memory_max_bytes);
    if http_max_body_bytes != config.http_max_body_bytes {
        info!(
            memory_max_bytes,
            http_max_body_bytes, "HTTP body limit lowered to fit the process memory limit"
        );
        config.http_max_body_bytes = http_max_body_bytes;
    }
    // 3.7: size the flush build pool for this process's CPUs and memory.
    let (flush_build_threads, flush_threads_explicit) =
        namidb_storage::flush_pool::configure_flush_build_threads(memory_max_bytes);
    info!(
        flush_build_threads,
        explicit = flush_threads_explicit,
        soft_flush_trigger_bytes = memtable_flush_trigger(
            config.memtable_flush_bytes,
            config.memtable_stall_bytes,
            soft_flush_enabled(),
        ),
        "flush build pool"
    );
    // The restore point window is kept by the maintenance loop, before each
    // sweep. Without the loop nothing would keep it, and restore points
    // would silently never exist.
    if !config.restore_point_retention.is_zero() && config.compaction_interval.is_zero() {
        anyhow::bail!(
            "NAMIDB_RESTORE_POINT_RETENTION needs the background maintenance loop: \
             set NAMIDB_COMPACTION_INTERVAL above zero, or the retention to 0"
        );
    }
    // Resolve the outer HTTP ceiling before any router is built, so it can be
    // derived from (and never silently truncate) the query/write budgets.
    let http_timeout = resolve_http_request_timeout(&config);
    info!(
        http_request_timeout = ?http_timeout,
        query_timeout = ?config.query_timeout,
        write_timeout = ?config.write_timeout,
        "resolved request deadlines"
    );
    // Resolve the auth configuration: a tokens file (with roles) wins, else a
    // single read-write `--auth-token`, else open.
    let auth = match (&config.auth_tokens_file, &config.auth_token) {
        (Some(path), _) => AuthConfig::load_file(path)?,
        // Refuse an empty `--auth-token`: it logs as "auth enabled" but a
        // `Bearer ` request would match the empty secret.
        (None, Some(secret)) if secret.is_empty() => {
            anyhow::bail!(
                "--auth-token is empty; set a real secret, or pass --no-auth \
                 to run without auth on purpose"
            )
        }
        (None, Some(secret)) => AuthConfig::single_read_write(secret.clone()),
        (None, None) => AuthConfig::open(),
    };
    // OIDC/JWT: build the validator (fail-fast on an unreachable JWKS) and
    // attach it. A bearer token is then first interpreted as a JWT.
    #[cfg(feature = "jwt")]
    let (auth, jwt_validator) = match config.jwt.as_ref() {
        Some(jwt_cfg) => {
            let v = Arc::new(crate::jwt::JwtValidator::new(jwt_cfg.clone()).await?);
            (auth.with_jwt(Arc::clone(&v)), Some(v))
        }
        None => (auth, None),
    };
    let auth = Arc::new(auth);
    // Hot-reload the static token set so onboarding/rotating a tenant's
    // token no longer requires restarting everyone's namespaces (third
    // field report, item 58).
    if let Some(path) = &config.auth_tokens_file {
        auth.spawn_file_reload(path.clone(), config.auth_tokens_reload_interval);
        if !config.auth_tokens_reload_interval.is_zero() {
            info!(
                interval = ?config.auth_tokens_reload_interval,
                "auth tokens file hot-reload enabled"
            );
        }
    }
    // Refresh the JWKS hourly so keys can rotate without a restart.
    #[cfg(feature = "jwt")]
    if let Some(v) = &jwt_validator {
        v.spawn_refresh(Duration::from_secs(3600));
        info!("JWT auth enabled (JWKS refreshes hourly)");
    }
    if auth.is_open() {
        // Secure by default: an open server must be an explicit decision,
        // never the silent consequence of a missing env var. This check sits
        // AFTER the JWT attach on purpose — under the `jwt` feature a JWKS
        // URL alone is a valid auth configuration.
        if !config.no_auth {
            anyhow::bail!(
                "no auth configured: set --auth-token / NAMIDB_AUTH_TOKEN or \
                 --auth-tokens-file, or pass --no-auth / NAMIDB_NO_AUTH=1 to \
                 run without auth on purpose"
            );
        }
        warn!(
            "⚠️  namidb-server is running WITHOUT auth (--no-auth). Anyone \
             who can reach {} can issue arbitrary Cypher queries. Set \
             --auth-token (or env NAMIDB_AUTH_TOKEN), or --auth-tokens-file \
             for per-token roles, before exposing this port beyond localhost.",
            config.listen
        );
    } else {
        info!(tokens = auth.len(), "auth enabled");
    }

    // Resolve the authorization hook (RFC-015 Wave B). With the `pdp` feature
    // and a configured endpoint, every query/DDL is checked against an external
    // OPA-style policy (fail-closed); otherwise the allow-all NoOp keeps
    // behavior identical. Built once and shared across both serving paths.
    let authz: Arc<dyn authz::AuthzHook> = {
        #[cfg(feature = "pdp")]
        {
            match &config.pdp_url {
                Some(url) => {
                    info!(endpoint = %url, "external policy decision point (PDP) enabled");
                    Arc::new(crate::pdp::OpaAuthz::new(url.clone())?)
                }
                None => Arc::new(authz::NoOpAuthz),
            }
        }
        #[cfg(not(feature = "pdp"))]
        {
            Arc::new(authz::NoOpAuthz)
        }
    };
    memory::set_process_ceiling(memory_max_bytes);
    let memory = Arc::new(
        memory::MemoryGovernor::new(memory_max_bytes)
            .with_query_memory_max_bytes(query_memory_max_bytes)
            .with_admission_wait(admission_window(config.query_timeout)),
    );
    if memory.query_memory_max_bytes() > 0 {
        // `auto` is 50% of the process ceiling (at every ceiling;
        // 25% of the available memory without a ceiling); log the ceiling
        // too so the ratio is visible.
        info!(
            query_memory_max_bytes = memory.query_memory_max_bytes(),
            query_memory_pool_bytes = memory.query_memory_pool().map_or(0, |p| p.capacity_bytes()),
            memory_max_bytes,
            "per-query working-memory budget enabled"
        );
        if query_memory_max_bytes > memory.query_memory_max_bytes() {
            warn!(
                requested = query_memory_max_bytes,
                effective = memory.query_memory_max_bytes(),
                "NAMIDB_QUERY_MEMORY_MAX_BYTES exceeds the shared query-memory pool \
                 (75% of NAMIDB_MEMORY_MAX_BYTES); clamped to the pool"
            );
        }
    }
    if memory_max_bytes > 0 {
        info!(
            memory_max_bytes,
            reclaim_at_bytes = memory.reclaim_bytes(),
            watchdog_interval_ms = 500,
            guard_basis = memory.basis().as_str(),
            in_use_baseline_bytes = memory::in_use_available()
                .then(memory::in_use_baseline_bytes)
                .unwrap_or(0),
            small_plan = memory::small_plan(memory_max_bytes),
            "process memory admission and watchdog enabled"
        );
        if memory::guard_basis() == memory::GuardBasis::InUse && !memory::in_use_available() {
            info!(
                "memory guard compares the resident set: this process does not count its \
                 live heap (the namidb-server binary does)"
            );
        }
        let cache_max = namidb_storage::cache_max_bytes();
        if cache_max >= memory_max_bytes {
            warn!(
                cache_max_bytes = cache_max,
                memory_max_bytes,
                "cache ceiling leaves no headroom under the total-memory ceiling; \
                 lower NAMIDB_CACHE_MAX_BYTES"
            );
        }
    } else if let Some(limit) = memory::finite_cgroup_memory_limit_bytes() {
        // The container has a hard memory ceiling but the admission rail is
        // off, so the kernel OOM killer — not a 503 — is what happens at that
        // limit. Say so at boot, while an operator is still watching.
        warn!(
            cgroup_memory_limit_bytes = limit,
            "memory governor disabled under a finite cgroup memory limit; set \
             NAMIDB_MEMORY_MAX_BYTES=auto to reject queries at 90% of the \
             limit instead of risking an OOM kill"
        );
    }

    // One shutdown signal is shared by HTTP, optional Bolt, and the resident
    // memory watchdog in both single- and multi-tenant modes. Starting the
    // watchdog before namespace recovery lets it reclaim reconstructible
    // state even when opening a large writer moves RSS without any request.
    let (shutdown_tx, shutdown_rx) = tokio::sync::watch::channel(false);
    {
        // Attribute the shutdown in one greppable WARN with the memory gauges
        // alongside: a SIGTERM from an operator otherwise looks identical to
        // a supervisor killing a pressured pod (fourth field report, item 61).
        let memory = Arc::clone(&memory);
        tokio::spawn(async move {
            let cause = wait_for_shutdown_signal().await;
            warn!(
                signal = cause.as_str(),
                resident_bytes = memory.sample().unwrap_or_else(|| memory.resident_bytes()),
                memory_max_bytes = memory.max_bytes(),
                rejected_queries = memory.rejected_queries(),
                "shutdown signal received, draining…"
            );
            let _ = shutdown_tx.send(true);
        });
    }
    if memory_max_bytes > 0 {
        // Dropping a Tokio JoinHandle deliberately detaches the task; the
        // shared shutdown receiver still terminates it cleanly.
        drop(Arc::clone(&memory).spawn_watchdog(shutdown_rx.clone()));
    }
    // Process CPU sampling for load-aware reads (`NAMIDB_LOAD_AWARE=0` starts
    // nothing). Detached like the watchdog; shutdown stops it.
    drop(namidb_storage::load::spawn_cpu_sampler(shutdown_rx.clone()));
    // 3.8: adaptive read slots and the live-memory bound of admission.
    drop(admission::spawn_controller(
        memory_max_bytes,
        shutdown_rx.clone(),
    ));
    // 3.8: reads still running long after their deadline are logged.
    drop(isolate::spawn_overrun_watchdog(shutdown_rx.clone()));
    // 3.8: the elastic cache budget (lending between cache tiers, idle
    // ageing, superseded node-view generations). One thread per process.
    namidb_storage::cache_governor::start();

    // Multi-tenant mode: create a registry and build the multi-tenant router.
    // The registry lazily creates WriterSessions per namespace on first access.
    if config.multi_tenant {
        // `?ns=` is not required here: namespaces come from requests and the
        // fallback from `--default-namespace`. Accept-and-ignore a present
        // one (existing command lines keep booting) but say so, because an
        // operator writing `?ns=main` believes they named the default tenant.
        let store = namidb_storage::parse_store(&config.store_uri)
            .map_err(|e| anyhow::anyhow!("invalid --store: {e}"))?;
        if let Some(query) = config.store_uri.split_once('?').map(|(_, q)| q) {
            if query
                .split('&')
                .filter_map(|pair| pair.split('=').next())
                .any(|key| key == "ns" || key == "namespace")
            {
                tracing::warn!(
                    default_namespace = %config.default_namespace,
                    "--store `?ns=` is ignored in multi-tenant mode; the \
                     fallback namespace comes from --default-namespace"
                );
            }
        }
        // 3.6 c-replica: a replica follows its namespaces from a store that
        // refuses every write but its retention leases.
        let replica_settings = replica::boot_settings();
        let store = match &replica_settings {
            Some(settings) => {
                info!(settings = ?settings, "serving as a read replica");
                replica::replica_store(store)
            }
            None => store,
        };
        // 3.8: the L0 depth at which compaction puts the merges first.
        maintenance::configure_write_pressure_l0(
            config.write_stall_l0,
            effective_write_hard_stall_l0(
                configured_write_hard_stall_l0(),
                config.flush_interval,
                config.compaction_l0_trigger,
            ),
        );
        let metrics = Metrics::new(env!("CARGO_PKG_VERSION"), config.slow_query_threshold);
        let maintenance = registry::MaintenanceConfig {
            flush_interval: config.flush_interval,
            compaction_interval: config.compaction_interval,
            sweep_min_age: config.sweep_min_age,
            sweep_superseded_min_age: config.sweep_superseded_min_age,
            sweep_delete: config.sweep_delete,
            restore_point_retention: config.restore_point_retention,
            compaction_l0_trigger: config.compaction_l0_trigger,
            group_commit_window: config.group_commit_window,
            fence_policy: config.fence_policy,
            max_concurrent_queries_per_namespace: max_concurrent_queries_per_namespace(),
        };
        let registry = NamespaceRegistry::new(
            store,
            String::new(), // flat layout (no root prefix)
            config.max_namespaces,
            config.namespace_idle_timeout,
            metrics.clone(),
            maintenance,
        );
        let registry = match replica_settings {
            Some(settings) => registry.with_replica(Arc::new(settings)),
            None => registry,
        };
        let registry = Arc::new(registry);
        let shared = SharedAppState::new_with_memory(
            registry,
            auth,
            metrics,
            config.query_timeout,
            config.write_timeout,
            config.query_row_cap,
            config.write_stall_l0,
            config.write_stall_delay,
            config.memtable_flush_bytes,
            config.memtable_stall_bytes,
            memory.clone(),
            config.writer_lock_timeout,
            config.default_namespace.clone(),
        )
        .with_authz(authz.clone())
        .with_backup_target(config.backup_target_uri.clone())
        .with_http_body_limit(config.http_max_body_bytes);
        if shared.backup_target_prefix.is_some() {
            info!("multi-tenant admin backup endpoint enabled");
        }
        let app = build_multi_tenant_router(shared.clone());

        // Open the shared object-range cache now rather than on the first
        // query: with a persistent tier, its recovery then overlaps the
        // first namespace open instead of delaying the first answer.
        tokio::spawn(async {
            if let Err(error) = namidb_storage::range_cache::shared_range_cache().await {
                tracing::warn!(%error, "object-range cache did not open at start");
            }
        });

        // Open the namespaces named by `NAMIDB_PREOPEN_NAMESPACES` now, in
        // the background, so their writer claim, recovery and metadata
        // prefetch overlap the server becoming ready instead of the first
        // request. A request that arrives first simply joins the open.
        preopen_namespaces(&shared.registry);

        // TLS on the serving path.
        let tls_config: Option<Arc<rustls::ServerConfig>> =
            match (&config.tls_cert, &config.tls_key) {
                (Some(cert), Some(key)) => Some(tls::load_server_config(cert, key)?),
                (None, None) => None,
                _ => anyhow::bail!("set both --tls-cert and --tls-key to enable TLS, or neither"),
            };

        // Multi-tenant Bolt (since 2.3.0): statements route to the namespace
        // named by the Bolt `db` field (driver `session(database=...)`).
        // Before this, the flag combination silently never opened the Bolt
        // port and 2.2.x refused it at boot.
        let bolt_task = config.bolt_listen.map(|bolt_addr| {
            let bolt_shared = shared.clone();
            let bolt_auth = shared.auth.clone();
            let tx_timeout = config.bolt_tx_timeout;
            let bolt_shutdown = shutdown_rx.clone();
            let bolt_tls = tls_config.clone().map(tls::acceptor);
            let bolt_max_message_bytes = config.bolt_max_message_bytes;
            tokio::spawn(async move {
                if let Err(e) = bolt::serve_multi(
                    bolt_shared,
                    bolt_addr,
                    bolt_auth,
                    tx_timeout,
                    bolt_max_message_bytes,
                    bolt_shutdown,
                    bolt_tls,
                )
                .await
                {
                    error!(error = %e, "multi-tenant bolt listener exited");
                }
            })
        });

        info!(multi_tenant = true, "starting multi-tenant server");
        // 3.6: leases go first, the drains after.
        replica_answer::release_leases_on_shutdown(shutdown_rx.clone());
        let bolt_drain_rx = shutdown_rx.clone();
        let served = serve_http(app, config, tls_config, shutdown_rx).await;
        await_bolt_drain(bolt_task, &bolt_drain_rx).await;
        return served;
    }

    let (store, paths) = namidb_storage::parse_uri(&config.store_uri)
        .map_err(|e| anyhow::anyhow!("invalid --store: {e}"))?;
    let namespace = paths.namespace().as_str().to_string();
    info!(
        namespace = %namespace,
        store = %config.store_uri,
        "opening namespace"
    );
    // A `ManifestStore` for the background orphan sweep, which loads the
    // committed manifest itself without the writer lock. Built from the
    // same `(store, paths)` before `open` consumes them.
    let maint_manifest_store = ManifestStore::new(store.clone(), paths.clone());
    let backup_handles = config
        .backup_target_uri
        .clone()
        .map(|prefix| (store.clone(), paths.clone(), prefix));
    // 3.6 c-replica: a replica follows the namespace (never claims or
    // creates it) from a store that refuses every write but its lease.
    let replica_link = match replica::boot_settings() {
        Some(settings) => {
            info!(settings = ?settings, "serving as a read replica");
            let store = replica::replica_store(store.clone());
            Some((
                replica::open_link(store.clone(), paths.clone(), Arc::new(settings)).await?,
                store,
            ))
        }
        None => None,
    };
    // 3.6 c-t2b: dead resumable-build jobs, swept in the background (on the
    // primary only: a replica's store refuses the sweep's deletes).
    let build_sweep_store = ManifestStore::new(store.clone(), paths.clone());
    let writer = match &replica_link {
        Some((link, store)) => replica::detached_writer(store.clone(), paths, link)?,
        None => WriterSession::open(store, paths).await?,
    };
    let replica_link = replica_link.map(|(link, _)| link);

    // 3.8: the L0 depth at which compaction puts the merges first.
    maintenance::configure_write_pressure_l0(
        config.write_stall_l0,
        effective_write_hard_stall_l0(
            configured_write_hard_stall_l0(),
            config.flush_interval,
            config.compaction_l0_trigger,
        ),
    );
    let state = AppState::new(writer, None, namespace)
        .with_auth(auth)
        .with_authz(authz.clone())
        .with_query_timeout(config.query_timeout)
        .with_write_timeout(config.write_timeout)
        .with_query_row_cap(config.query_row_cap)
        .with_write_stall(config.write_stall_l0, config.write_stall_delay)
        .with_memtable_thresholds(config.memtable_flush_bytes, config.memtable_stall_bytes)
        .with_write_hard_stall_l0(resolve_write_hard_stall_l0(
            config.flush_interval,
            config.compaction_l0_trigger,
        ))
        .with_memory_governor(memory)
        .with_writer_lock_timeout(config.writer_lock_timeout)
        .with_http_body_limit(config.http_max_body_bytes)
        .with_slow_query_threshold(config.slow_query_threshold)
        .with_fence_policy(config.fence_policy)
        .with_sweep_settings(maintenance::SweepSettings {
            min_age: config.sweep_min_age,
            superseded_min_age: config.sweep_superseded_min_age,
            delete: config.sweep_delete,
            restore_point_retention: config.restore_point_retention,
            interval: config.compaction_interval,
            ..maintenance::SweepSettings::default()
        })
        .with_group_commit(config.group_commit_window);
    let state = match &replica_link {
        Some(link) => replica::into_replica_state(state, Arc::clone(link)),
        None => {
            build_sweep::spawn_open_sweep(
                build_sweep_store,
                state.namespace.clone(),
                None,
                build_sweep::OpenSweepGate {
                    writer: Arc::downgrade(&state.writer),
                    settings: *state.sweep,
                    metrics: Arc::clone(&state.metrics),
                },
            );
            state
        }
    };
    if state.group_commit.is_some() {
        info!(
            window_ms = config.group_commit_window.as_millis() as u64,
            "group commit enabled"
        );
        state.spawn_group_committer();
    }
    // 3.6 c-replica: no backups from a replica.
    let backup_handles = backup_handles.filter(|_| replica_link.is_none());
    let state = match backup_handles {
        Some((backup_store, backup_paths, prefix)) => {
            info!(prefix = %prefix, "admin backup endpoint enabled");
            state.with_backup(backup_store, backup_paths, prefix)
        }
        None => state,
    };
    // 3.6 c-cold: warm the namespace's read metadata and follow what each
    // flush or compaction publishes, as the multi-tenant registry does.
    // 3.8: `/v0/health` reports its phases; `?ready=warm` waits for it.
    let state = state.with_warm_up();

    // Periodic flush task — keeps the WAL bounded and L0 SSTs current.
    // 3.6 c-replica: a replica runs no maintenance; it follows instead.
    if let Some(link) = &replica_link {
        drop(replica::spawn_follow_loop(
            Arc::clone(link),
            shutdown_rx.clone(),
        ));
    }
    if replica_link.is_none() && config.flush_interval > Duration::ZERO {
        let state_for_flush = state.clone();
        let interval = config.flush_interval;
        // Reactive compaction trigger (RFC-027 P5): when a flush leaves a
        // bucket with >= this many L0 SSTs, start an off-lock pass immediately
        // rather than waiting for the periodic tick, so read amplification
        // does not spike between ticks.
        let l0_trigger = config.compaction_l0_trigger;
        tokio::spawn(async move {
            let mut tick = tokio::time::interval(interval);
            tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
            tick.tick().await; // first tick fires immediately; skip.
                               // After a local-persistence flush failure (spool disk full),
                               // an immediate retry re-runs the same doomed O(corpus) build
                               // under the writer lock. Hold retries back so the mutex stays
                               // available and the degraded state can be observed; the next
                               // attempt after the window self-heals once the disk clears.
            let mut retry_after: Option<std::time::Instant> = None;
            let mut flush_superseded = 0u32;
            'tick: loop {
                // Flush on the timer OR when a committed write crossed the
                // memtable byte threshold (`after_commit_backpressure`
                // notifies), so a burst loader's working set is bounded by
                // bytes, not just wall clock.
                tokio::select! {
                    _ = tick.tick() => {}
                    _ = state_for_flush.flush_notify.notified() => {}
                    // Over the memory ceiling after reclaim: the memtable is
                    // the reconstructible memory left to give back.
                    _ = memory::pressure_flush_requested() => {
                        if !memory::relief_flush_allowed_for(
                            &state_for_flush.compaction_scheduler,
                        ) {
                            continue;
                        }
                    }
                    // A full-text read found more unflushed documents than
                    // it merges (`namidb_storage::search_freshness`).
                    _ = namidb_storage::search_freshness::flush_requested() => {
                        if !namidb_storage::search_freshness::take_flush_request(
                            &state_for_flush.namespace,
                        ) {
                            continue;
                        }
                    }
                }
                // Any flush satisfies a pending early-flush request.
                namidb_storage::search_freshness::take_flush_request(&state_for_flush.namespace);
                if retry_after.is_some_and(|at| std::time::Instant::now() < at) {
                    continue;
                }
                // Flush under the writer lock, then only enqueue a trigger
                // when the L0 high-water mark trips. The scheduler captures
                // a fresh basis inside its sole worker, so a queued follow-up
                // neither retains a stale manifest nor allocates another task.
                let mut segment_cap = false;
                let should_compact = 'flush: {
                    // One off-lock flush build at a time (a search index
                    // DDL's flush waits for this one).
                    let _flush_slot = state_for_flush
                        .compaction_scheduler
                        .flush_build_slot()
                        .await;
                    let lock_started = std::time::Instant::now();
                    let mut w = state_for_flush.writer.lock().await;
                    state_for_flush.metrics.observe_writer_lock(
                        WriterLockKind::Flush,
                        lock_started.elapsed(),
                        true,
                    );
                    // 3.8: each locked section of the flush.
                    let mut hold = Some(state_for_flush.metrics.writer_hold(WriterLockKind::Flush));
                    // `flush` commits a staged group batch first; settle it
                    // through the group so its waiters are ACKed now. On a
                    // failed group commit every waiter has its error and the
                    // session has recovered; flush on the next tick.
                    if let Some(group) = &state_for_flush.group_commit {
                        if commit_group_locked(
                            group,
                            &mut w,
                            &state_for_flush.snapshot,
                            &state_for_flush.writer_health,
                            &state_for_flush.namespace,
                        )
                        .await
                        .is_err()
                        {
                            continue 'tick;
                        }
                    }
                    // The SST build and upload run with the writer lock
                    // released (`WriterSession::begin_background_flush`):
                    // writes keep committing while a large memtable is
                    // encoded and uploaded, instead of queueing behind it.
                    // After repeated superseded attempts, and only once the
                    // memtable holds writes back anyway, the next one flushes
                    // under the lock, so DDL can never starve flushes.
                    let flushed = if flush_under_lock(
                        flush_superseded,
                        w.memtable_bytes(),
                        memtable_hard_bytes(state_for_flush.memtable_stall_bytes),
                    ) {
                        flush_superseded = 0;
                        let schema = w.snapshot().manifest().manifest.schema.clone();
                        w.try_flush(schema).await.map(|_| None)
                    } else {
                        match w.begin_background_flush().await {
                            Ok(None) => Ok(None),
                            Ok(Some(ticket)) => {
                                drop(hold.take());
                                drop(w);
                                // Writes keep committing while it builds;
                                // the memtable's hard bound (not the writer
                                // lock) holds them back if it fills up.
                                match ticket.build().await {
                                    Ok(built) => {
                                        let lock_started = std::time::Instant::now();
                                        w = state_for_flush.writer.lock().await;
                                        state_for_flush.metrics.observe_writer_lock(
                                            WriterLockKind::Flush,
                                            lock_started.elapsed(),
                                            true,
                                        );
                                        let _ = hold.insert(
                                            state_for_flush
                                                .metrics
                                                .writer_hold(WriterLockKind::Flush),
                                        );
                                        // Writes grouped while the flush was
                                        // built are answered through the group
                                        // before the install commits them.
                                        if let Some(group) = &state_for_flush.group_commit {
                                            if commit_group_locked(
                                                group,
                                                &mut w,
                                                &state_for_flush.snapshot,
                                                &state_for_flush.writer_health,
                                                &state_for_flush.namespace,
                                            )
                                            .await
                                            .is_err()
                                            {
                                                continue 'tick;
                                            }
                                        }
                                        w.install_background_flush(built).await.map(Some)
                                    }
                                    Err(e) => {
                                        // Nothing changed: the rows are still in
                                        // the memtable and its WAL segments.
                                        if e.is_search_segment_cap() {
                                            // Expected under sustained writes: retried shortly, once a
                                            // delta consolidation frees a slot.
                                            warn!(error = %e, "flush waits for a search segment compaction");
                                        } else {
                                            error!(error = %e, "periodic flush build failed");
                                            state_for_flush.writer_health.note_flush_failed(&e);
                                        }
                                        if e.is_local_persistence() {
                                            state_for_flush
                                                .writer_health
                                                .mark_persistence_degraded(
                                                    persistence_degraded_reason(&e),
                                                );
                                            retry_after = Some(
                                                std::time::Instant::now()
                                                    + FLUSH_FAILURE_RETRY_BACKOFF,
                                            );
                                        }
                                        // A search index at its delta-segment
                                        // cap fails every flush until a
                                        // compaction consolidates it: ask for
                                        // one now (a no-op when none is due).
                                        segment_cap |= e.is_search_segment_cap();
                                        break 'flush true;
                                    }
                                }
                            }
                            Err(e) => Err(e),
                        }
                    };
                    match flushed {
                        Ok(installed) => {
                            if matches!(
                                installed,
                                Some(namidb_storage::BackgroundFlushInstall::Superseded)
                            ) {
                                // DDL committed meanwhile; the rows stay in
                                // the memtable for the next pass, which runs
                                // at once.
                                flush_superseded += 1;
                                tracing::info!(
                                    consecutive = flush_superseded,
                                    "periodic flush superseded; retrying"
                                );
                                state_for_flush.flush_notify.notify_one();
                            } else {
                                flush_superseded = 0;
                            }
                            retry_after = None;
                            state_for_flush.writer_health.clear_persistence_degraded();
                            if !matches!(
                                installed,
                                Some(namidb_storage::BackgroundFlushInstall::Superseded)
                            ) {
                                state_for_flush.writer_health.note_flush_succeeded();
                            }
                            // A deferred claim (the first write or flush)
                            // completes the open's report.
                            if state_for_flush.writer_health.stored_values().is_none() {
                                state_for_flush.writer_health.set_stored_values(
                                    w.stored_value_report().map(|r| r.to_string()),
                                );
                            }
                            state_for_flush.snapshot.store(w.owned_snapshot());
                            state_for_flush
                                .memtable_bytes_gauge
                                .store(w.memtable_bytes(), std::sync::atomic::Ordering::Relaxed);
                            (l0_trigger > 0 && w.max_l0_bucket_len() >= l0_trigger)
                                || w.search_compaction_due()
                        }
                        Err(e) => {
                            if e.is_search_segment_cap() {
                                // Expected under sustained writes: retried shortly, once a
                                // delta consolidation frees a slot.
                                warn!(error = %e, "flush waits for a search segment compaction");
                            } else {
                                error!(error = %e, "periodic flush failed");
                                state_for_flush.writer_health.note_flush_failed(&e);
                            }
                            if e.is_local_persistence() {
                                state_for_flush
                                    .writer_health
                                    .mark_persistence_degraded(persistence_degraded_reason(&e));
                                retry_after =
                                    Some(std::time::Instant::now() + FLUSH_FAILURE_RETRY_BACKOFF);
                            }
                            // A fenced/poisoned writer would fail every later
                            // flush AND every write; reopen under the held lock.
                            recovery::recover_writer_if_needed(
                                &mut w,
                                &state_for_flush.snapshot,
                                &state_for_flush.writer_health,
                                &state_for_flush.namespace,
                                &e,
                            )
                            .await;
                            // A search index at its segment cap refuses every
                            // flush until a compaction merges its deltas:
                            // request it now, not at the next periodic tick.
                            segment_cap |= e.is_search_segment_cap();
                            w.search_compaction_due() || segment_cap
                        }
                    }
                };
                if !should_compact {
                    continue;
                }
                // Dropping the handle detaches the sole worker in
                // single-tenant mode. The scheduler owns its admission state
                // and bounds a trigger storm to one worker + one follow-up.
                let _ = request_compaction(
                    &state_for_flush.compaction_scheduler,
                    CompactionTrigger::Reactive,
                    &state_for_flush.writer,
                    &state_for_flush.snapshot,
                    &state_for_flush.writer_health,
                    &state_for_flush.namespace,
                    &state_for_flush.metrics,
                    None,
                );
                if segment_cap {
                    // The refused flush changed nothing and succeeds as soon
                    // as the delta pass installs: retry soon (at once if the
                    // scheduler goes idle first), not a flush interval later.
                    let _ = tokio::time::timeout(
                        SEGMENT_CAP_RETRY_WAIT,
                        state_for_flush.compaction_scheduler.wait_idle(),
                    )
                    .await;
                    state_for_flush.flush_notify.notify_one();
                }
            }
        });
    }

    // Periodic background maintenance: compact L0 SSTs to L1 (bounds read
    // amplification), then sweep orphaned SST bodies left behind by
    // compaction. Compaction commits through the ONE writer lock — never a
    // second `WriterSession`, which would bump the epoch and fence the
    // foreground writer — but only the manifest CAS holds it: the expensive
    // prepare (downloads, merge, index rebuilds, uploads) runs off-lock
    // from a basis snapshotted under it. The sweep takes no lock (it
    // reads the committed manifest itself); the retention horizon (RFC-027)
    // is what keeps it from deleting a body a slow reader's pinned snapshot
    // still references, so it is safe to enable by default.
    if replica_link.is_none() && config.compaction_interval > Duration::ZERO {
        let state_for_maint = state.clone();
        let interval = config.compaction_interval;
        let sweep = *state.sweep;
        tokio::spawn(async move {
            // Open (or release, when retention is off) the restore point
            // window now rather than one interval from now. Every window
            // refresh holds the sweep guard, so it never races an admin
            // sweep's refresh of the same lease.
            {
                let _sweep_guard = state_for_maint.compaction_scheduler.sweep_guard().await;
                maintenance::open_restore_point_window(
                    &maint_manifest_store,
                    &sweep,
                    &state_for_maint.namespace,
                    &state_for_maint.metrics,
                )
                .await;
            }
            let mut tick = tokio::time::interval(interval);
            tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
            tick.tick().await; // first tick fires immediately; skip.
                               // Work already due at open (a base rebuild a restart interrupted,
                               // a re-analysis) resumes now, not one interval from now.
            if interval > maintenance::RESUME_PASS_DELAY {
                tokio::time::sleep(maintenance::RESUME_PASS_DELAY).await;
                if maintenance::resume_pass_due(&state_for_maint.snapshot) {
                    info!(
                        namespace = %state_for_maint.namespace,
                        "maintenance work is due at open; running the first pass now"
                    );
                    let _ = request_compaction(
                        &state_for_maint.compaction_scheduler,
                        CompactionTrigger::Periodic,
                        &state_for_maint.writer,
                        &state_for_maint.snapshot,
                        &state_for_maint.writer_health,
                        &state_for_maint.namespace,
                        &state_for_maint.metrics,
                        None,
                    );
                    #[cfg(feature = "text-index")]
                    let _ = maintenance::maybe_start_text_reanalysis(
                        &state_for_maint.compaction_scheduler,
                        &state_for_maint.writer,
                        &state_for_maint.snapshot,
                        &state_for_maint.writer_health,
                        &state_for_maint.namespace,
                        None,
                    );
                }
            }
            // G6: ticks counted from open; the sweep runs on the first and
            // then every `--sweep-every-ticks`.
            let mut tick_index: u64 = 0;
            // A sweep between passes that stopped at its budget resumes on
            // the next tick.
            let mut resume_sweep = false;
            loop {
                tick.tick().await;
                tick_index += 1;
                // Enqueue into the same single-flight scheduler used by
                // reactive flush triggers. It captures its basis only when
                // each admitted pass actually begins.
                let _ = request_compaction(
                    &state_for_maint.compaction_scheduler,
                    CompactionTrigger::Periodic,
                    &state_for_maint.writer,
                    &state_for_maint.snapshot,
                    &state_for_maint.writer_health,
                    &state_for_maint.namespace,
                    &state_for_maint.metrics,
                    None,
                );
                // A pre-folding full-text index is rebuilt in a task of its
                // own, beside the compaction worker.
                #[cfg(feature = "text-index")]
                let _ = maintenance::maybe_start_text_reanalysis(
                    &state_for_maint.compaction_scheduler,
                    &state_for_maint.writer,
                    &state_for_maint.snapshot,
                    &state_for_maint.writer_health,
                    &state_for_maint.namespace,
                    None,
                );
                let sweep_due = sweep.sweep_due(tick_index) || std::mem::take(&mut resume_sweep);
                // The scheduler's fair write guard keeps every compaction
                // pass out while the sweep lists and deletes: a pass holds
                // the read side from its basis to its install, so none is
                // between an upload and its install. A sweep first waits a
                // bounded time for the burst to drain, then for the gate
                // between two steps (3.8: 3.7 waited for idle without a
                // bound, and under sustained ingest the sweep never ran), and
                // runs beside the steps in flight when the gate does not come
                // in time, keeping what they read and write. A tick that only
                // refreshes the window takes the sweep slot, so the refresh
                // never races an admin sweep's.
                let (_sweep_guard, between_passes) = if sweep_due {
                    let entry = state_for_maint
                        .compaction_scheduler
                        .periodic_sweep_guard(maintenance::sweep_idle_wait())
                        .await;
                    entry.observe(&state_for_maint.namespace, &state_for_maint.metrics);
                    (entry.guard, entry.between_passes)
                } else {
                    // A window refresh: the sweep slot only; it deletes
                    // nothing, so compaction steps go on.
                    (
                        state_for_maint
                            .compaction_scheduler
                            .window_refresh_guard()
                            .await,
                        false,
                    )
                };
                // Orphan sweep — no writer lock. The `max_level` arg is only a
                // floor now: sweep_orphans scans up to the deepest level any
                // retained manifest occupies, so L2+ compaction outputs are
                // reclaimed too. The retention horizon (RFC-027) is the oldest
                // manifest version any live reader is pinned to; the sweep keeps
                // every object referenced from the horizon to current, so it can
                // never delete a body a reader still needs.
                // Read-side fence probe (RFC-027): drop readiness if a peer
                // writer's epoch has fenced this node, so a zombie replica
                // stops serving stale reads behind a green health check.
                recovery::probe_read_fence(
                    &maint_manifest_store,
                    &state_for_maint.snapshot,
                    &state_for_maint.writer_health,
                    &state_for_maint.namespace,
                )
                .await;
                // Probe the store's clock, then advance the restore point
                // window before the sweep reads the pins, so the sweep keeps
                // exactly the configured history (G2). Between sweeps the
                // window is still refreshed every tick, so it cannot lapse.
                let horizon = state_for_maint.snapshot.retention_horizon();
                let options = sweep_due.then(|| {
                    maintenance::busy_sweep_options(
                        state_for_maint
                            .compaction_scheduler
                            .sweep_options(sweep.options(horizon)),
                        between_passes,
                        maintenance::sweep_busy_budget(),
                    )
                });
                let cycle = maintenance::guarded_cycle(
                    &maint_manifest_store,
                    &sweep,
                    options,
                    _sweep_guard.beside_steps(),
                    &state_for_maint.namespace,
                    &state_for_maint.metrics,
                )
                .await;
                resume_sweep = maintenance::sweep_stopped_by_budget(&cycle);
                if let maintenance::GuardedCycle::Swept(Err(e)) = cycle {
                    error!(error = %e, "orphan sweep failed");
                }
            }
        });
    }

    // Optional Bolt listener (binds an extra TCP port for native
    // Neo4j drivers — see RFC-022). When not configured we stay
    // HTTP-only.
    // TLS on the serving path: when `--tls-cert` / `--tls-key` are set, both
    // the HTTP server and the Bolt listener speak TLS from one shared config;
    // otherwise the server stays plaintext.
    let tls_config: Option<Arc<rustls::ServerConfig>> = match (&config.tls_cert, &config.tls_key) {
        (Some(cert), Some(key)) => Some(tls::load_server_config(cert, key)?),
        (None, None) => None,
        _ => anyhow::bail!("set both --tls-cert and --tls-key to enable TLS, or neither"),
    };

    let bolt_task = config.bolt_listen.map(|bolt_addr| {
        let bolt_state = state.clone();
        let bolt_auth = state.auth();
        let tx_timeout = config.bolt_tx_timeout;
        let bolt_shutdown = shutdown_rx.clone();
        let bolt_tls = tls_config.clone().map(tls::acceptor);
        let bolt_max_message_bytes = config.bolt_max_message_bytes;
        tokio::spawn(async move {
            if let Err(e) = bolt::serve(
                bolt_state,
                bolt_addr,
                bolt_auth,
                tx_timeout,
                bolt_max_message_bytes,
                bolt_shutdown,
                bolt_tls,
            )
            .await
            {
                error!(error = %e, "bolt listener exited");
            }
        })
    });

    let settle_state = state.clone();
    let app = build_router(state);
    // 3.6: leases go first, the drains after.
    replica_answer::release_leases_on_shutdown(shutdown_rx.clone());
    let bolt_drain_rx = shutdown_rx.clone();
    let served = serve_http(app, config, tls_config, shutdown_rx).await;
    // 3.6 c-replica: let the primary's sweep move on at once.
    // 3.6: an idle long-lived Bolt session holds the drain for
    // its whole bound (25 s), and a supervisor's 30 s grace then killed the
    // process before the lease was deleted, pinning the primary's floor for
    // the lease TTL. Release it once the drain has run for
    // `NAMIDB_REPLICA_RELEASE_AFTER_SECS` (default 10; `0` waits for the
    // drain, as 3.6.0-rc2 did).
    match &replica_link {
        Some(link) => {
            let drain = await_bolt_drain(bolt_task, &bolt_drain_rx);
            tokio::pin!(drain);
            match replica_release_after() {
                Some(after) => {
                    tokio::select! {
                        () = &mut drain => link.release().await,
                        () = tokio::time::sleep(after) => {
                            link.release().await;
                            drain.await;
                        }
                    }
                }
                None => {
                    drain.await;
                    link.release().await;
                }
            }
        }
        None => {
            await_bolt_drain(bolt_task, &bolt_drain_rx).await;
            // No request can commit any more; let the last commit
            // settle, as multi-tenant eviction does (a replica has no writer).
            settle_writer_on_shutdown(&settle_state, SHUTDOWN_SETTLE_BOUND).await;
        }
    }
    served
}

/// How long a single-tenant shutdown waits for the writer's last
/// commit to settle, well inside the runtime's own shutdown grace (5 s) and a
/// supervisor's (30 s). An owed pointer create retries for longer than this
/// (eight attempts, back-off up to 2 s), so the wait has to be bounded.
pub const SHUTDOWN_SETTLE_BOUND: Duration = Duration::from_secs(3);

/// Settle the writer of a single-tenant server once the HTTP and
/// Bolt drains are over, as the multi-tenant registry's eviction does before
/// a namespace leaves: answer the group batch's durable waiters, let a sealed
/// batch still in flight reach its outcome, and wait for the pointer a
/// body-acknowledged commit (`NAMIDB_COMMIT_ACK=body`) still owes. Without
/// it the runtime's shutdown dropped that pointer create, so replicas,
/// backups and read-only opens missed the last acknowledged commit until a
/// writer claimed the namespace again (nothing was lost: that claim
/// publishes it). Bounded by `bound`; returns whether everything settled.
#[doc(hidden)]
pub async fn settle_writer_on_shutdown(state: &AppState, bound: Duration) -> bool {
    let settle = async {
        let mut writer = state.writer.lock().await;
        if let Some(group) = &state.group_commit {
            if state.snapshot.manifest_version() != writer.manifest_version() {
                state.snapshot.store(writer.owned_snapshot());
            }
            group.settle(&writer);
        }
        if writer.in_flight_last_lsn().is_some() {
            let installed = writer.settle_in_flight().await;
            if let Some(group) = &state.group_commit {
                match installed {
                    Ok(_) => {
                        state.snapshot.store(writer.owned_snapshot());
                        group.settle(&writer);
                    }
                    Err(e) => group.wake_all_err(SharedCommitError(Arc::new(
                        namidb_query::exec::ExecError::Storage(e),
                    ))),
                }
            }
        }
        if writer.manifest_store().has_owed_pointer() {
            if let Err(error) = writer.settle_owed_pointer().await {
                warn!(
                    namespace = %state.namespace,
                    %error,
                    "owed manifest pointer at shutdown did not land; the next claim publishes it"
                );
                return false;
            }
        }
        true
    };
    match tokio::time::timeout(bound, settle).await {
        Ok(settled) => settled,
        Err(_) => {
            warn!(
                namespace = %state.namespace,
                bound_ms = bound.as_millis() as u64,
                "the writer did not settle within the shutdown bound; the next claim publishes \
                 any owed manifest pointer"
            );
            false
        }
    }
}

/// How long shutdown waits for the Bolt drain before it releases a
/// replica's lease anyway (`NAMIDB_REPLICA_RELEASE_AFTER_SECS`, default 10;
/// `0`: after the drain).
fn replica_release_after() -> Option<Duration> {
    let secs = std::env::var("NAMIDB_REPLICA_RELEASE_AFTER_SECS")
        .ok()
        .and_then(|raw| raw.trim().parse::<u64>().ok())
        .unwrap_or(10);
    (secs > 0).then(|| Duration::from_secs(secs))
}

/// Serve an HTTP router with TLS and graceful shutdown.
///
/// Only a drain that a real signal started keeps exit code 0. `wait_for` on
/// the shutdown watch also resolves when the sender is dropped without ever
/// signalling — the signal task died — and that used to be indistinguishable
/// from a clean SIGTERM: the server stopped, `main` returned `Ok(())`, and
/// the process exited 0 with nothing in the log to explain the death.
async fn serve_http(
    app: Router,
    config: Config,
    tls_config: Option<Arc<rustls::ServerConfig>>,
    shutdown_rx: tokio::sync::watch::Receiver<bool>,
) -> anyhow::Result<()> {
    serve_http_with_grace(app, config, tls_config, shutdown_rx, HTTP_DRAIN_GRACE).await
}

/// How long the HTTP drain waits for requests still running after a
/// shutdown signal, over TLS or not.
const HTTP_DRAIN_GRACE: Duration = Duration::from_secs(10);

async fn serve_http_with_grace(
    app: Router,
    config: Config,
    tls_config: Option<Arc<rustls::ServerConfig>>,
    shutdown_rx: tokio::sync::watch::Receiver<bool>,
    drain_grace: Duration,
) -> anyhow::Result<()> {
    let mut http_shutdown = shutdown_rx;
    let signalled = Arc::new(std::sync::atomic::AtomicBool::new(false));

    match tls_config {
        Some(server_config) => {
            let handle = axum_server::Handle::new();
            let drain = handle.clone();
            let drain_signalled = Arc::clone(&signalled);
            tokio::spawn(async move {
                if http_shutdown.wait_for(|stop| *stop).await.is_ok() {
                    drain_signalled.store(true, std::sync::atomic::Ordering::Release);
                }
                info!("shutdown signalled, draining HTTPS requests…");
                drain.graceful_shutdown(Some(drain_grace));
            });
            let rustls = axum_server::tls_rustls::RustlsConfig::from_config(server_config);
            info!(addr = %config.listen, "namidb-server listening (TLS)");
            axum_server::from_tcp_rustls(bind_listener(config.listen)?.into_std()?, rustls)
                .handle(handle)
                .serve(app.into_make_service())
                .await?;
        }
        None => {
            let listener = bind_listener(config.listen)?;
            info!(addr = %config.listen, "namidb-server listening");
            let drain_signalled = Arc::clone(&signalled);
            let mut drain_deadline = http_shutdown.clone();
            let serve = axum::serve(listener, app).with_graceful_shutdown(async move {
                if http_shutdown.wait_for(|stop| *stop).await.is_ok() {
                    drain_signalled.store(true, std::sync::atomic::Ordering::Release);
                }
                info!("shutdown signalled, draining HTTP requests…");
            });
            // The graceful drain alone waits for every open request, and an
            // admin compaction, backup or long read can run for minutes: a
            // SIGTERM then ended only with the supervisor's SIGKILL. Bound it
            // as the TLS listener always has; what is still running is left to
            // the runtime shutdown in `main`.
            tokio::select! {
                served = std::future::IntoFuture::into_future(serve) => served?,
                () = async move {
                    if drain_deadline.wait_for(|stop| *stop).await.is_err() {
                        std::future::pending::<()>().await;
                    }
                    tokio::time::sleep(drain_grace).await;
                } => {
                    warn!(
                        grace_secs = drain_grace.as_secs_f64(),
                        "HTTP requests still running after the drain grace; stopping without them"
                    );
                }
            }
        }
    }
    if !signalled.load(std::sync::atomic::Ordering::Acquire) {
        error!("shutdown channel closed without a signal — treating as failure");
        anyhow::bail!("HTTP server stopped without a shutdown signal");
    }
    Ok(())
}

/// After HTTP stops, hold the boot path open until the Bolt listener has run
/// its bounded session drain (see `bolt::serve_tenancy`): sessions run on
/// detached tasks, and returning from [`run`] while they are mid-transaction
/// abandons them at process exit. The extra 5s over Bolt's 25s barrier covers
/// listener teardown itself. A serve error with nothing signalled means the
/// listener was never told to stop — waiting on it would only delay the
/// failure exit.
async fn await_bolt_drain(
    task: Option<tokio::task::JoinHandle<()>>,
    shutdown: &tokio::sync::watch::Receiver<bool>,
) {
    let Some(task) = task else { return };
    if !*shutdown.borrow() && shutdown.has_changed().is_ok() {
        return;
    }
    match tokio::time::timeout(Duration::from_secs(30), task).await {
        Ok(Ok(())) => {}
        Ok(Err(error)) => error!(%error, "bolt listener task failed during shutdown"),
        Err(_) => warn!("bolt listener did not stop within 30s of HTTP shutdown; exiting anyway"),
    }
}

/// Why the process is shutting down. Exit code 0 is only reachable through a
/// graceful drain, and a drain is only legitimate after one of these signals;
/// naming the cause keeps a "who stopped the server" investigation greppable.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ShutdownCause {
    Sigint,
    Sigterm,
}

impl ShutdownCause {
    fn as_str(self) -> &'static str {
        match self {
            ShutdownCause::Sigint => "SIGINT",
            ShutdownCause::Sigterm => "SIGTERM",
        }
    }
}

/// Resolve when the process is asked to stop: Ctrl-C (SIGINT) on every
/// platform, plus SIGTERM on Unix — what `docker stop`, systemd and
/// Kubernetes send. Without the SIGTERM arm the server ignored the orderly
/// stop signal and was hard-killed once the grace period elapsed.
///
/// A failed handler registration must never read as a received signal: that
/// would turn an environment quirk at boot into a silent exit-0 shutdown.
/// Each arm logs its failure once and pends, leaving the other source armed.
async fn wait_for_shutdown_signal() -> ShutdownCause {
    let ctrl_c = async {
        if let Err(error) = tokio::signal::ctrl_c().await {
            error!(%error, "SIGINT handler unavailable; Ctrl-C will not be observed");
            std::future::pending::<()>().await;
        }
    };
    #[cfg(unix)]
    let terminate = async {
        match tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()) {
            Ok(mut sig) => {
                sig.recv().await;
            }
            Err(error) => {
                error!(%error, "SIGTERM handler unavailable; SIGTERM will not be observed");
                std::future::pending::<()>().await;
            }
        }
    };
    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();
    tokio::select! {
        _ = ctrl_c => ShutdownCause::Sigint,
        _ = terminate => ShutdownCause::Sigterm,
    }
}

// ── auth ──────────────────────────────────────────────────────────────

/// Reject new private HTTP work before Axum materialises its JSON body.
///
/// This middleware is layered inside authentication, so invalid credentials
/// are still rejected without disclosing process-pressure telemetry.
async fn admit_http_cypher_request(
    memory: &Arc<memory::MemoryGovernor>,
    limit: usize,
    query_timeout: Duration,
    req: axum::extract::Request,
    next: Next,
) -> Response {
    // The request's one admission deadline: this headroom wait, the read
    // slot and the execution headroom below all share it, and the read
    // timeout counts from here.
    let admission = RequestAdmission::starting_now(admission_window(query_timeout));
    let wire_bytes = match http_cypher_wire_bytes(&req, limit) {
        Ok(bytes) => bytes,
        Err(HttpBodyAdmissionError::InvalidContentLength) => {
            return (
                StatusCode::BAD_REQUEST,
                Json(ErrorBody {
                    error: "invalid Content-Length for /v0/cypher".into(),
                }),
            )
                .into_response();
        }
        Err(HttpBodyAdmissionError::TooLarge { observed }) => {
            let response = (
                StatusCode::PAYLOAD_TOO_LARGE,
                Json(ErrorBody {
                    error: format!(
                        "Cypher JSON body is {observed} bytes; maximum is \
                         {limit} bytes (NAMIDB_HTTP_MAX_BODY_BYTES); split the batch"
                    ),
                }),
            )
                .into_response();
            // 3.6: read the body away first so the client
            // gets the 413 instead of a broken pipe.
            return http_oversize::respond_after_drain(req, response).await;
        }
    };
    let started = std::time::Instant::now();
    let projected = estimated_http_request_memory_bytes(wire_bytes);
    let mut reservation = match memory
        .reserve_query_headroom_before_body(projected, wire_bytes, admission.deadline)
        .await
    {
        Ok(reservation) => reservation,
        Err(pressure) => return memory_pressure_observation(started, pressure).response,
    };
    let mut req = req;
    // 3.8: over the ceiling with nothing running, one statement at a time is
    // admitted on the idle grant. Read the body before taking it, so that a
    // client slow to send its body does not hold every other statement off
    // (while the readiness probe, seeing nothing running, says ready). The
    // body bytes count against the read-ahead of all requests as they
    // arrive, and the read ends at the admission deadline: a client that
    // stalls loses its place and holds nothing.
    if let Some(mut preread) = reservation.take_idle_preread() {
        drop(reservation);
        let (parts, body) = req.into_parts();
        // A body the read-ahead allowance covers only in part (a chunked
        // one, or one declared larger than the whole allowance) is read up
        // to the allowance; a longer one is refused for memory, as every
        // statement over the ceiling was before idle admission.
        let read_limit = preread.max_bytes().min(wire_bytes);
        let bytes = match read_body_within(body, read_limit, &mut preread, admission.deadline).await
        {
            Ok(bytes) => bytes,
            Err(BodyReadError::Late { observed }) => {
                drop(preread);
                let pressure = memory.refuse_unread_body(observed);
                let mut response = memory_pressure_observation(started, pressure).response;
                response.headers_mut().insert(
                    axum::http::header::CONNECTION,
                    axum::http::HeaderValue::from_static("close"),
                );
                return response;
            }
            Err(BodyReadError::TooLarge { observed }) if read_limit < wire_bytes => {
                let pressure = memory.refuse_unread_body(observed);
                let mut response = memory_pressure_observation(started, pressure).response;
                response.headers_mut().insert(
                    axum::http::header::CONNECTION,
                    axum::http::HeaderValue::from_static("close"),
                );
                return response;
            }
            Err(BodyReadError::TooLarge { observed }) => {
                let mut response = (
                    StatusCode::PAYLOAD_TOO_LARGE,
                    Json(ErrorBody {
                        error: format!(
                            "Cypher JSON body is over {observed} bytes; maximum is \
                             {limit} bytes (NAMIDB_HTTP_MAX_BODY_BYTES); split the batch"
                        ),
                    }),
                )
                    .into_response();
                response.headers_mut().insert(
                    axum::http::header::CONNECTION,
                    axum::http::HeaderValue::from_static("close"),
                );
                return response;
            }
            Err(BodyReadError::Failed) => {
                return (
                    StatusCode::BAD_REQUEST,
                    Json(ErrorBody {
                        error: "could not read the /v0/cypher request body".into(),
                    }),
                )
                    .into_response();
            }
        };
        req = axum::extract::Request::from_parts(parts, axum::body::Body::from(bytes));
        reservation = match memory
            .reserve_query_headroom_until(projected, Some(admission.deadline))
            .await
        {
            Ok(reservation) => reservation,
            Err(pressure) => return memory_pressure_observation(started, pressure).response,
        };
        drop(preread);
    }
    let mut admission = admission;
    admission.idle_grant = reservation.holds_idle_grant();

    let response = admission.scope(next.run(req)).await;
    // Keep projected JSON/query amplification charged through extraction,
    // planning, execution, response construction, and every early error.
    drop(reservation);
    response
}

/// Why [`read_body_within`] did not return a body.
#[derive(Debug)]
enum BodyReadError {
    /// More than the allowed bytes arrived (at least `observed`).
    TooLarge { observed: usize },
    /// The body (`observed` bytes of it so far) had not arrived by the
    /// deadline, or the read-ahead of all requests had no room for it.
    Late { observed: usize },
    /// The body ended in an error (the client went away).
    Failed,
}

/// How often a body read waits for room in the read-ahead of all requests.
const PREREAD_ROOM_POLL: Duration = Duration::from_millis(10);

/// 3.8: read a request body of at most `max_bytes` into memory by
/// `deadline` (the HTTP admission reads it before taking the idle grant).
/// Every frame is counted in `preread` as it arrives; a frame that does not
/// fit the read-ahead of all requests waits for room until the deadline.
async fn read_body_within(
    mut body: axum::body::Body,
    max_bytes: usize,
    preread: &mut memory::IdlePreread,
    deadline: tokio::time::Instant,
) -> Result<axum::body::Bytes, BodyReadError> {
    use axum::body::HttpBody;
    let mut buf: Vec<u8> = Vec::new();
    let mut charged = false;
    loop {
        let next = std::future::poll_fn(|cx| std::pin::Pin::new(&mut body).poll_frame(cx));
        let Ok(frame) = tokio::time::timeout_at(deadline, next).await else {
            return Err(BodyReadError::Late {
                observed: buf.len(),
            });
        };
        match frame {
            None => return Ok(axum::body::Bytes::from(buf)),
            Some(Err(_)) => return Err(BodyReadError::Failed),
            Some(Ok(frame)) => {
                if let Some(data) = frame.data_ref() {
                    let observed = buf.len().saturating_add(data.len());
                    if observed > max_bytes {
                        return Err(BodyReadError::TooLarge { observed });
                    }
                    // The whole read limit is taken at the first byte, all
                    // or nothing: a read that has started can always finish
                    // (or end at its deadline), and reads waiting for room
                    // hold nothing, so bodies that each fit never hold the
                    // read-ahead between them half read.
                    while !charged && !preread.try_charge(max_bytes) {
                        let now = tokio::time::Instant::now();
                        if now >= deadline {
                            return Err(BodyReadError::Late {
                                observed: buf.len(),
                            });
                        }
                        tokio::time::sleep_until(deadline.min(now + PREREAD_ROOM_POLL)).await;
                    }
                    charged = true;
                    buf.extend_from_slice(data);
                }
            }
        }
    }
}

/// What [`require_memory_admission`] reads, cloned per request (3.8: one
/// reference count instead of a whole [`AppState`]).
#[derive(Clone)]
struct HttpAdmissionState {
    memory: Arc<memory::MemoryGovernor>,
    http_body_limit: usize,
    query_timeout: Duration,
}

impl HttpAdmissionState {
    fn of(state: &AppState) -> Self {
        Self {
            memory: Arc::clone(&state.memory),
            http_body_limit: state.http_body_limit,
            query_timeout: state.query_timeout,
        }
    }
}

async fn require_memory_admission(
    State(state): State<HttpAdmissionState>,
    req: axum::extract::Request,
    next: Next,
) -> Response {
    admit_http_cypher_request(
        &state.memory,
        state.http_body_limit,
        state.query_timeout,
        req,
        next,
    )
    .await
}

/// Multi-tenant twin of [`require_memory_admission`]. It runs before namespace
/// lookup, preventing a cold tenant from allocating a recovered writer after
/// the process has reached its ceiling.
async fn require_memory_admission_multi(
    State(shared): State<SharedAppState>,
    req: axum::extract::Request,
    next: Next,
) -> Response {
    admit_http_cypher_request(
        &shared.memory,
        shared.http_body_limit,
        shared.query_timeout,
        req,
        next,
    )
    .await
}

async fn require_auth_multi(
    State(shared): State<SharedAppState>,
    params: axum::extract::RawPathParams,
    mut req: axum::extract::Request,
    next: Next,
) -> Response {
    // Open mode: serve every request as an anonymous read-write principal.
    if shared.auth.is_open() {
        req.extensions_mut().insert(Principal::anonymous_rw());
        return next.run(req).await;
    }
    let presented = req
        .headers()
        .get(axum::http::header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
        .and_then(strip_bearer);
    // Resolve the target namespace HERE (before auth) so a token scoped to
    // other namespaces is rejected even though it is a valid token overall.
    // Uses axum's captured :namespace param so it can't disagree with the
    // handler (the /v0/v0/... bypass class).
    let namespace = resolve_request_namespace(&shared, &params, req.headers());
    match presented.and_then(|token| shared.auth.principal_for_in(token, &namespace)) {
        Some(principal) => {
            req.extensions_mut().insert(principal);
            next.run(req).await
        }
        None => (
            StatusCode::UNAUTHORIZED,
            [(
                axum::http::header::WWW_AUTHENTICATE,
                HeaderValue::from_static("Bearer realm=\"namidb\""),
            )],
            Json(ErrorBody {
                error: "missing or invalid bearer token, or token not scoped to this namespace"
                    .into(),
            }),
        )
            .into_response(),
    }
}

async fn require_auth(
    State(auth): State<Arc<AuthConfig>>,
    mut req: axum::extract::Request,
    next: Next,
) -> Response {
    // Open mode: serve every request as an anonymous read-write principal.
    if auth.is_open() {
        req.extensions_mut().insert(Principal::anonymous_rw());
        return next.run(req).await;
    }
    let presented = req
        .headers()
        .get(axum::http::header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
        .and_then(strip_bearer);
    match presented.and_then(|token| auth.principal_for(token)) {
        Some(principal) => {
            // Carry the resolved principal to the handler (write gate + authz hook).
            req.extensions_mut().insert(principal);
            next.run(req).await
        }
        None => (
            StatusCode::UNAUTHORIZED,
            [(
                axum::http::header::WWW_AUTHENTICATE,
                HeaderValue::from_static("Bearer realm=\"namidb\""),
            )],
            Json(ErrorBody {
                error: "missing or invalid bearer token".into(),
            }),
        )
            .into_response(),
    }
}

/// The token from an `Authorization: Bearer <token>` header value. The scheme
/// is matched case-insensitively (RFC 7235 §2.1), matching the Bolt path.
fn strip_bearer(header: &str) -> Option<&str> {
    let (scheme, token) = header.split_once(' ')?;
    scheme.eq_ignore_ascii_case("bearer").then_some(token)
}

// ── routes ────────────────────────────────────────────────────────────

#[derive(Serialize)]
struct ErrorBody {
    error: String,
}

/// Response for a namespace the registry could not open: a 503, except for a
/// namespace in a storage format this build cannot open, which is a 409 with
/// `code: "unsupported_storage_format"` because retrying will not help.
fn namespace_open_error(e: crate::registry::RegistryError) -> Response {
    if matches!(
        e,
        crate::registry::RegistryError::UnsupportedFormat(_)
            | crate::registry::RegistryError::NotFound(_)
    ) {
        return e.into_response();
    }
    // 3.8: a machine code, retryable (the open is attempted again).
    refusal::Refusal::new("namespace_unavailable", e.to_string())
        .detail("reason", "open_failed")
        .into_response()
}

/// Classify an executor error for the HTTP response: the status code and the
/// machine-readable `code` ([`refusal::exec_refusal`] without statement
/// context; 3.8 keeps this shape for the callers and tests that only need
/// the two). A deliberately-unsupported feature is a 400 with
/// `code: "unsupported"` (not a 500), so clients can tell "not implemented"
/// from a genuine server bug.
#[cfg(test)]
fn exec_error_classification(
    e: &namidb_query::exec::ExecError,
) -> (StatusCode, Option<&'static str>) {
    let refusal = refusal::exec_refusal(e, &refusal::ExecContext::default());
    (refusal.status(), Some(refusal.code()))
}

/// Wire-stable error taxonomy for HTTP bodies, mirroring the Bolt FAILURE
/// codes: a dotted Neo4j-shaped class (retry semantics live in the second
/// segment — `TransientError` is safe to retry, `ClientError` is not) and a
/// GQLSTATUS/SQLSTATE-class status per error family (42001 syntax, 42000
/// semantic, 0A000 not supported, 22000 evaluation, 23000 constraint,
/// 57014 timeout, 54000 result-limit, 53000 insufficient resources, 50N42
/// unclassified). Bolt <= 5.4 cannot carry GQLSTATUS on the wire — GQL-aware
/// drivers polyfill every FAILURE with 50N42 — so the HTTP body is where a
/// client reads the per-family status today. 3.8: read from the code's
/// row of [`refusal::CONTRACT`].
fn exec_error_taxonomy(e: &namidb_query::exec::ExecError) -> (&'static str, &'static str) {
    let refusal = refusal::exec_refusal(e, &refusal::ExecContext::default());
    let row = refusal::lookup(refusal.code()).expect("exec refusals use table codes");
    (row.neo4j_code, row.gql_status)
}

/// 400 response for a statement rejected before execution (parse or plan),
/// carrying the same machine-readable taxonomy fields as executor failures.
fn statement_rejected_response(
    error: String,
    code: &'static str,
    neo4j_code: &'static str,
    gql_status: &'static str,
) -> Response {
    (
        StatusCode::BAD_REQUEST,
        Json(serde_json::json!({
            "error": error,
            "code": code,
            "neo4j_code": neo4j_code,
            "gql_status": gql_status,
        })),
    )
        .into_response()
}

fn parse_error_response(error: String) -> Response {
    statement_rejected_response(
        error,
        "parse_error",
        "Neo.ClientError.Statement.SyntaxError",
        "42001",
    )
}

/// 3.8: the response of a statement that was not planned: the planner's
/// error, or the planning admission's refusal.
fn plan_failure_response(failure: statement_cache::PlanFailure) -> Response {
    match failure {
        statement_cache::PlanFailure::Lower(e) => plan_error_response(&e),
        statement_cache::PlanFailure::Refused(refusal) => refusal.into_response(),
    }
}

fn plan_error_response(e: &namidb_query::LowerError) -> Response {
    if e.kind == namidb_query::LowerErrorKind::PlanMemoryLimit {
        // The plan alone is past the query memory budget: the documented
        // 413 of a statement over its budget (deterministic).
        return refusal::Refusal::new("query_memory_limit", format!("plan error: {e}"))
            .into_response();
    }
    let (code, neo4j_code, gql_status) = match e.kind {
        namidb_query::LowerErrorKind::UnsupportedFeature => (
            "unsupported",
            "Neo.ClientError.Statement.NotSupported",
            "0A000",
        ),
        _ => (
            "plan_error",
            "Neo.ClientError.Statement.SemanticError",
            "42000",
        ),
    };
    statement_rejected_response(format!("plan error: {e}"), code, neo4j_code, gql_status)
}

/// Build an HTTP error response from an executor failure, classifying it so a
/// deliberately-unsupported feature surfaces as 400/`unsupported` instead of
/// a bare 500. The `code` field is emitted only when classified, so existing
/// clients that deserialize the body loosely see no change on plain 500s.
/// Process-wide admission gate for full-scan queries.
///
/// A `NodeScan` materializes its whole label (and, through the LWW
/// reconciliation fallback, potentially the whole store) into memory, and
/// nothing else bounds how many of those run at once — the global HTTP
/// concurrency cap (1024) counts a point lookup and a 10M-row scan the
/// same. In field testing, parallel 1M-row scans collapsed aggregate
/// throughput to ~2 rps at 8 GB RSS: each scan's working set ballooned
/// past the memory governor's wire-byte-sized reservation and their
/// combined cache traffic evicted every point-lookup working set. This
/// gate bounds worst-case scan memory to `permits x largest-label` and
/// keeps the box responsive for indexed traffic. Waiters queue fairly
/// INSIDE the request-timeout layer, so a queued scan times out cleanly.
///
/// `NAMIDB_MAX_CONCURRENT_SCANS` overrides the default of 4; `0` disables
/// the gate.
///
/// Since 3.7 only a scan that can hold a large working set takes a permit
/// ([`scan_needs_permit`]): a scan of a label the statistics catalog counts
/// below `NAMIDB_SCAN_GATE_MIN_ROWS` nodes passes free.
fn scan_gate() -> Option<&'static tokio::sync::Semaphore> {
    static GATE: std::sync::OnceLock<Option<tokio::sync::Semaphore>> = std::sync::OnceLock::new();
    GATE.get_or_init(|| {
        let permits = std::env::var(SCAN_GATE_ENV)
            .ok()
            .and_then(|raw| raw.parse::<usize>().ok())
            .unwrap_or(4);
        (permits > 0).then(|| tokio::sync::Semaphore::new(permits))
    })
    .as_ref()
}

/// True when the plan contains a full `NodeScan` anywhere (subplans
/// included) — the operator class the scan gate meters. Index lookups
/// (`NodeByPropertyValue`, `NodeById`) and pure expand chains pass free.
pub(crate) fn plan_contains_node_scan(plan: &namidb_query::LogicalPlan) -> bool {
    matches!(plan, namidb_query::LogicalPlan::NodeScan { .. })
        || plan.children().into_iter().any(plan_contains_node_scan)
}

/// Env knob: the smallest scan, in nodes of the scanned label, that takes a
/// permit of the scan gate ([`scan_gate`]).
const SCAN_GATE_MIN_ROWS_ENV: &str = "NAMIDB_SCAN_GATE_MIN_ROWS";

/// Default of [`SCAN_GATE_MIN_ROWS_ENV`]. The gate exists for scans of
/// about a million rows (several of them at once collapsed a server); a
/// label a tenth of that size holds tens of MiB at most, which the read
/// admission gate and the memory governor already bound, while metering it
/// queued small lookups (a few thousand tags or countries) behind each
/// other for no protection at all.
const DEFAULT_SCAN_GATE_MIN_ROWS: u64 = 100_000;

/// [`SCAN_GATE_MIN_ROWS_ENV`], read once. `0` meters every scan, as before
/// 3.7.
fn scan_gate_min_rows() -> u64 {
    static MIN: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MIN.get_or_init(|| {
        std::env::var(SCAN_GATE_MIN_ROWS_ENV)
            .ok()
            .and_then(|raw| raw.trim().parse::<u64>().ok())
            .unwrap_or(DEFAULT_SCAN_GATE_MIN_ROWS)
    })
}

/// The node count of the largest label the plan scans (subplans included),
/// from the statistics catalog: `Some(0)` when the plan has no `NodeScan`,
/// `None` when a scanned label is unknown to the catalog (no flushed node
/// of that label yet, or no catalog at all), which the caller must treat as
/// large. A scan without a label counts every node.
///
/// The catalog counts flushed nodes only. What it misses is the unflushed
/// memtable, which `NAMIDB_MEMTABLE_FLUSH_BYTES` and the write stall bound
/// on their own.
pub(crate) fn largest_scanned_label(
    plan: &namidb_query::LogicalPlan,
    catalog: Option<&StatsCatalog>,
) -> Option<u64> {
    let own = match plan {
        namidb_query::LogicalPlan::NodeScan { label, .. } => {
            let catalog = catalog?;
            match label {
                Some(label) => catalog.label(label)?.node_count,
                None if catalog.label_names().next().is_none() => return None,
                None => catalog.total_nodes(),
            }
        }
        _ => 0,
    };
    plan.children().into_iter().try_fold(own, |largest, child| {
        Some(largest.max(largest_scanned_label(child, catalog)?))
    })
}

/// Whether a read with this plan takes a scan permit: it scans a label of
/// at least `min_rows` nodes, or a label the catalog cannot size. With
/// `min_rows == 0` every plan holding a `NodeScan` does.
pub(crate) fn scan_needs_permit(
    plan: &namidb_query::LogicalPlan,
    catalog: Option<&StatsCatalog>,
    min_rows: u64,
) -> bool {
    if !plan_contains_node_scan(plan) {
        return false;
    }
    if min_rows == 0 {
        return true;
    }
    largest_scanned_label(plan, catalog).is_none_or(|rows| rows >= min_rows)
}

/// Process-wide bound on CONCURRENT READ EXECUTION (fourth field report,
/// item 64): nine parallel large aggregations exhausted a container that
/// handled them fine serialized, and nothing bounded them — the memory
/// governor defaults off, the scan gate meters only plans containing a
/// `NodeScan` (lookup+expand aggregations pass free), and the row cap
/// bounds rows, not concurrency. Every read acquires a permit here (the
/// scan gate stays nested inside for its own O(label) reasons); waiting
/// longer than the bounded window returns the retryable 503 so clients
/// get server-side admission instead of each implementing a queue.
///
/// `NAMIDB_MAX_CONCURRENT_QUERIES` overrides the default of
/// [`default_max_concurrent_queries`]; `0` disables the gate.
///
/// 3.8: this is the gate's base size; the admission controller
/// ([`admission::spawn_controller`]) adds slots above it while reads queue
/// with the CPUs idle and takes them back.
pub(crate) fn read_gate_semaphore() -> Option<&'static tokio::sync::Semaphore> {
    static GATE: std::sync::OnceLock<Option<tokio::sync::Semaphore>> = std::sync::OnceLock::new();
    GATE.get_or_init(|| {
        let (permits, _) = read_gate_base();
        (permits > 0).then(|| tokio::sync::Semaphore::new(permits))
    })
    .as_ref()
}

/// 3.8: the read gate's base size and whether the operator set it
/// (`NAMIDB_MAX_CONCURRENT_QUERIES`).
pub(crate) fn read_gate_base() -> (usize, bool) {
    match std::env::var("NAMIDB_MAX_CONCURRENT_QUERIES")
        .ok()
        .and_then(|raw| raw.trim().parse::<usize>().ok())
    {
        Some(permits) => (permits, true),
        None => (default_max_concurrent_queries(available_cpus()), false),
    }
}

/// Env knob for the per-namespace read cap in `--multi-tenant` mode, so one
/// busy tenant cannot take every permit of the process-wide gate above.
/// Default `0` (off). Read into [`registry::MaintenanceConfig`]; each
/// namespace gets its own semaphore when it opens.
const PER_NAMESPACE_QUERIES_ENV: &str = "NAMIDB_MAX_CONCURRENT_QUERIES_PER_NAMESPACE";

/// Namespaces a multi-tenant server opens at start
/// (`NAMIDB_PREOPEN_NAMESPACES`, comma-separated; empty by default).
fn preopen_namespace_list() -> Vec<String> {
    std::env::var("NAMIDB_PREOPEN_NAMESPACES")
        .unwrap_or_default()
        .split(',')
        .map(str::trim)
        .filter(|name| !name.is_empty())
        .map(str::to_string)
        .collect()
}

/// Open [`preopen_namespace_list`] in the background, never more than the
/// registry holds. An open that fails is logged and
/// left to the first request, which retries it.
fn preopen_namespaces(registry: &Arc<NamespaceRegistry>) {
    let mut names = preopen_namespace_list();
    if names.is_empty() {
        return;
    }
    let capacity = registry.max_namespaces();
    if capacity > 0 && names.len() > capacity {
        names.truncate(capacity);
    }
    // One task per name: the list is bounded by the registry's capacity,
    // and each open only makes requests for that same namespace wait.
    for name in names {
        let registry = Arc::clone(registry);
        tokio::spawn(async move {
            let started = std::time::Instant::now();
            match registry.open_existing(&name).await {
                Ok(None) => tracing::info!(
                    namespace = %name,
                    "pre-open skipped a namespace that does not exist"
                ),
                Ok(Some(_)) => tracing::info!(
                    namespace = %name,
                    elapsed_ms = started.elapsed().as_millis() as u64,
                    "pre-opened namespace"
                ),
                Err(error) => tracing::warn!(
                    namespace = %name,
                    %error,
                    "namespace pre-open failed; the first request opens it"
                ),
            }
        });
    }
}

fn max_concurrent_queries_per_namespace() -> usize {
    std::env::var(PER_NAMESPACE_QUERIES_ENV)
        .ok()
        .and_then(|raw| raw.parse::<usize>().ok())
        .unwrap_or(0)
}

/// CPUs this process may use: the cgroup CPU quota when one is set (std
/// reads `cpu.max`), else the online cores. Sizes the async runtime and the
/// default read concurrency.
pub fn available_cpus() -> usize {
    std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
}

/// Default number of reads that execute at once: two per CPU, at least four.
///
/// A read is not pure CPU: it waits on range reads (object store, disk
/// cache) between bursts of decoding and scoring, so one read per CPU left
/// the CPUs idle half the time. Two per CPU keeps them busy while bounding
/// how many working sets are alive at once; everything beyond waits in the
/// fair admission queue ([`read_admission_wait`]) instead of being refused.
pub fn default_max_concurrent_queries(cpus: usize) -> usize {
    cpus.saturating_mul(2).max(4)
}

/// 3.8: the blocking-thread ceiling of the server runtime. Every
/// isolated read holds a blocking thread for its whole run, so tokio's
/// default of 512 could be the real admission limit (and queue reads where
/// nothing counts them) once adaptive slots and the lanes add up: at least
/// twice the most reads that can run at once, plus room for store and
/// file I/O.
pub fn max_blocking_threads() -> usize {
    let settings = admission::settings();
    let slots = settings.max_slots.max(settings.base_slots);
    let lanes = available_cpus().max(4).saturating_mul(2);
    slots
        .saturating_add(lanes)
        .saturating_mul(2)
        .saturating_add(128)
        .max(512)
}

/// Default for [`read_admission_wait`]: long enough for a queue of a few
/// dozen statements to drain on a small server, short enough that a client
/// hears back well inside the HTTP request ceiling.
///
/// 30 s, as in 3.7.0 (3.8.0 candidates used 10 s together with the early
/// refusal of [`admission`], and refused reads that 3.7.0 waited for and
/// answered; both stay available as settings).
pub const DEFAULT_QUERY_ADMISSION_WAIT: Duration = Duration::from_secs(30);

/// How long a statement may queue for admission (a concurrency slot and
/// memory headroom) before the retryable 503 with `Retry-After`
/// (`NAMIDB_QUERY_ADMISSION_WAIT_MS`, default
/// [`DEFAULT_QUERY_ADMISSION_WAIT`]). Bounded chiefly for Bolt, which has no
/// outer request-timeout layer.
pub fn read_admission_wait() -> Duration {
    std::env::var("NAMIDB_QUERY_ADMISSION_WAIT_MS")
        .ok()
        .and_then(|raw| raw.parse::<u64>().ok())
        .map(Duration::from_millis)
        .unwrap_or(DEFAULT_QUERY_ADMISSION_WAIT)
}

/// The admission window a statement actually gets: [`read_admission_wait`],
/// but never more than half the read timeout (`query_timeout`), so a
/// statement admitted at the very end of its window still has half its
/// budget to run. Queue time counts against the read timeout (see
/// [`RequestAdmission`]), so a client or proxy that bounds a request by the
/// read timeout hears back from the engine, with a 503 and `Retry-After`
/// when the queue did not drain in time, before its own deadline expires.
pub fn admission_window(query_timeout: Duration) -> Duration {
    let wait = read_admission_wait();
    if query_timeout.is_zero() {
        wait
    } else {
        wait.min(query_timeout / 2)
    }
}

/// When a statement arrived and when its admission wait ends.
///
/// Set once per request, by the HTTP memory-admission middleware (before
/// the body is read) or at the start of a Bolt auto-commit RUN, and shared
/// by every wait that follows (request memory headroom, the concurrency
/// slot, memory headroom for execution), so the whole queueing phase is
/// bounded by one deadline rather than one window per stage. The read
/// timeout is measured from `arrived` too: time spent queueing is part of
/// the statement's budget.
#[doc(hidden)]
#[derive(Clone, Copy, Debug)]
pub struct RequestAdmission {
    /// When the statement arrived.
    pub arrived: std::time::Instant,
    /// When its admission wait ends.
    pub deadline: tokio::time::Instant,
    /// 3.8: the request was admitted over the memory ceiling because no
    /// statement was running ([`memory::MemoryHeadroomReservation::holds_idle_grant`]):
    /// the later memory checks of the same request let it through.
    pub idle_grant: bool,
}

impl RequestAdmission {
    /// A statement arriving now with `window` to be admitted.
    pub fn starting_now(window: Duration) -> Self {
        Self {
            arrived: std::time::Instant::now(),
            deadline: tokio::time::Instant::now() + window,
            idle_grant: false,
        }
    }

    /// 3.8: whether the request this task is serving holds the idle grant.
    pub fn current_holds_idle_grant() -> bool {
        REQUEST_ADMISSION
            .try_with(|admission| admission.idle_grant)
            .unwrap_or(false)
    }

    /// The read deadline for this statement under `query_timeout`, counted
    /// from its arrival; `None` when reads are unbounded.
    pub fn query_deadline(&self, query_timeout: Duration) -> Option<std::time::Instant> {
        (query_timeout > Duration::ZERO).then(|| self.arrived + query_timeout)
    }

    /// Run `fut` with this admission as the current request's.
    pub async fn scope<F: std::future::Future>(self, fut: F) -> F::Output {
        REQUEST_ADMISSION.scope(self, fut).await
    }

    /// The admission of the request this task is serving, or a fresh one
    /// starting now (a caller outside any request scope, a test).
    pub fn current_or_now(window: Duration) -> Self {
        REQUEST_ADMISSION
            .try_with(|admission| *admission)
            .unwrap_or_else(|_| Self::starting_now(window))
    }
}

tokio::task_local! {
    static REQUEST_ADMISSION: RequestAdmission;
}

/// `Retry-After` (seconds) of an overload refusal with no better estimate.
/// 3.8: the admission queue's refusal sizes it from the queue's drain
/// rate ([`refusal::queue_estimate`]) and memory pressure from the average
/// statement time; this stays the default before a first measurement and
/// for the L0 write stall without a timed compaction pass.
pub const OVERLOAD_RETRY_AFTER_SECS: u64 = 2;

/// Guards a read holds for its whole execution: the admission permit and,
/// when the plan scans, the nested scan permit.
#[doc(hidden)]
pub struct ReadAdmission {
    /// Counts this read in [`namidb_storage::load`] while it executes.
    /// Declared first, so it is dropped first: the count falls before any
    /// permit is released, and a read woken by the freed slot never sees
    /// this one still counted.
    _load: namidb_storage::load::AdmittedRead,
    /// 3.6 fw2: a storage-free read's permit on the trivial-read gate, held
    /// instead of the read slots ([`statement::try_trivial_admission`]),
    /// with what admission learned of its plan.
    _trivial: Option<(
        tokio::sync::SemaphorePermit<'static>,
        statement::TrivialClass,
    )>,
    _namespace: Option<tokio::sync::OwnedSemaphorePermit>,
    _admission: Option<tokio::sync::SemaphorePermit<'static>>,
    _scan: Option<tokio::sync::SemaphorePermit<'static>>,
    /// 3.8: a long statement's permit of the long-read class.
    _long: Option<tokio::sync::SemaphorePermit<'static>>,
    /// A short-read-lane candidate's learning ticket: records how long the
    /// read held its slot when the admission is dropped. Declared after the
    /// permits so it is dropped after them; it only measures.
    _short: Option<short_reads::Ticket>,
    /// 3.8: records how long the statement held its admission (the
    /// long-read class learns from it).
    _hold: Option<admission::HoldTicket>,
    /// 3.8: counts the read as drained from the queue when it ends (the
    /// `overloaded` Retry-After is sized from that rate).
    _drain: Option<refusal::DrainTick>,
}

impl ReadAdmission {
    /// 3.8: whether this read was admitted as a storage-free trivial
    /// read ([`statement::try_trivial_admission`]).
    pub(crate) fn is_trivial(&self) -> bool {
        self._trivial.is_some()
    }

    /// Whether this trivial read may run inline once it earned it:
    /// what it costs follows the size of its parameters, not what they
    /// hold ([`statement::TrivialClass::cost_follows_size`]).
    pub(crate) fn trivial_cost_follows_size(&self) -> bool {
        self._trivial
            .as_ref()
            .is_some_and(|(_, class)| class.cost_follows_size)
    }

    /// Whether this read holds a permit of the scan gate.
    #[doc(hidden)]
    pub fn holds_scan_permit(&self) -> bool {
        self._scan.is_some()
    }

    /// Give every permit back without having run: the learning
    /// tickets (hold time, short-read streak, drain rate) record nothing.
    fn give_back(mut self) {
        if let Some(hold) = self._hold.take() {
            hold.disarm();
        }
        if let Some(drain) = self._drain.take() {
            drain.disarm();
        }
        if let Some(short) = self._short.take() {
            short.returned_unused();
        }
    }
}

/// A slot wait at least this long makes the read check memory
/// again once it has the slot (a shorter one keeps the check it passed a
/// moment before, so the common path takes no second sample).
const RECHECK_MEMORY_AFTER: Duration = Duration::from_millis(1);

/// Admit one read: bounded wait on the namespace's own gate (when one is
/// configured) and then the process-wide concurrency gate, then the scan
/// gate when the plan needs it. `Err` = the admission window elapsed; it
/// carries the knob of the gate that was full, for the retryable
/// too-many-queries rejection ([`admission_exhausted_message`]).
#[doc(hidden)]
pub async fn acquire_read_admission(
    plan: &namidb_query::LogicalPlan,
    namespace_gate: Option<&Arc<tokio::sync::Semaphore>>,
) -> Result<ReadAdmission, &'static str> {
    acquire_read_admission_until(
        plan,
        namespace_gate,
        tokio::time::Instant::now() + read_admission_wait(),
    )
    .await
}

/// [`acquire_read_admission`] with an explicit admission deadline.
#[doc(hidden)]
pub async fn acquire_read_admission_until(
    plan: &namidb_query::LogicalPlan,
    namespace_gate: Option<&Arc<tokio::sync::Semaphore>>,
    deadline: tokio::time::Instant,
) -> Result<ReadAdmission, &'static str> {
    acquire_read_admission_with_memory(plan, namespace_gate, None, deadline)
        .await
        .map_err(AdmissionRefused::knob)
}

/// Why a read left the admission queue without a slot.
#[doc(hidden)]
#[derive(Debug)]
pub enum AdmissionRefused {
    /// No concurrency slot within the window; carries the knob of the full gate.
    Queue(&'static str),
    /// A slot, but no memory headroom within the window.
    Memory(memory::MemoryPressure),
}

impl AdmissionRefused {
    /// The knob of the gate that turned the read away.
    #[doc(hidden)]
    pub fn knob(self) -> &'static str {
        match self {
            AdmissionRefused::Queue(gate) => gate,
            AdmissionRefused::Memory(_) => "NAMIDB_MEMORY_MAX_BYTES",
        }
    }
}

/// [`acquire_read_admission_until`] that also waits (3.8: before it
/// takes a slot) for memory headroom ([`memory::MemoryGovernor::await_query_headroom`]): the
/// process below its ceiling and room in the query working-memory pool.
/// Both waits share `deadline` (the request's [`RequestAdmission`]), and a
/// statement refused for memory gives its slot back on the way out.
#[doc(hidden)]
pub async fn acquire_read_admission_with_memory(
    plan: &namidb_query::LogicalPlan,
    namespace_gate: Option<&Arc<tokio::sync::Semaphore>>,
    memory: Option<&Arc<memory::MemoryGovernor>>,
    deadline: tokio::time::Instant,
) -> Result<ReadAdmission, AdmissionRefused> {
    acquire_read_admission_for_statement(plan, None, namespace_gate, memory, deadline, None).await
}

/// [`acquire_read_admission_with_memory`] for a statement whose text is
/// known: `statement_key` ([`short_reads::statement_key`]) lets an anchored
/// read that has run short recently take the short-read lane
/// ([`short_reads`]) while every read slot is taken. `catalog` is the
/// statistics catalog the plan was optimized against: with it, a scan of a
/// small label takes no scan permit ([`scan_needs_permit`]); without it,
/// every scan does.
#[doc(hidden)]
pub async fn acquire_read_admission_for_statement(
    plan: &namidb_query::LogicalPlan,
    statement_key: Option<u64>,
    namespace_gate: Option<&Arc<tokio::sync::Semaphore>>,
    memory: Option<&Arc<memory::MemoryGovernor>>,
    deadline: tokio::time::Instant,
    catalog: Option<&StatsCatalog>,
) -> Result<ReadAdmission, AdmissionRefused> {
    // 3.8: memory first, so a read waiting for memory headroom does not
    // hold a read slot another read could use meanwhile.
    // The slot wait can last the whole window, so once the slot is
    // taken memory is checked again (without waiting); a read that fails it
    // gives every permit back and waits for memory again, slot-less, within
    // the same deadline.
    let mut live_waited = false;
    loop {
        if let Some(memory) = memory {
            memory
                .await_query_headroom(deadline)
                .await
                .map_err(AdmissionRefused::Memory)?;
        }
        let live_over = !admission::live_memory_lets_admitted_read_run();
        admission::await_live_memory(deadline, live_waited)
            .await
            .map_err(|()| AdmissionRefused::Queue(LIVE_MEMORY_KNOB))?;
        live_waited |= live_over;
        let slot_wait = std::time::Instant::now();
        let admission = acquire_read_slots(plan, statement_key, namespace_gate, deadline, catalog)
            .await
            .map_err(AdmissionRefused::Queue)?;
        let waited = slot_wait.elapsed() >= RECHECK_MEMORY_AFTER;
        let memory_refused = memory.filter(|_| waited).and_then(|memory| {
            memory
                .headroom_after_slot_wait()
                .err()
                .map(|pressure| (memory, pressure))
        });
        let live_refused = !admission::live_memory_lets_admitted_read_run()
            // 3.8: without load shedding a read whose window is spent is
            // not refused for live memory alone (3.7 had no such bound).
            && (admission::sheds_load() || tokio::time::Instant::now() < deadline);
        if memory_refused.is_none() && !live_refused {
            return Ok(admission);
        }
        admission.give_back();
        if tokio::time::Instant::now() >= deadline {
            return Err(match memory_refused {
                Some((memory, pressure)) => {
                    AdmissionRefused::Memory(memory.refuse_after_recheck(pressure))
                }
                None => AdmissionRefused::Queue(LIVE_MEMORY_KNOB),
            });
        }
        live_waited |= live_refused;
    }
}

/// 3.8: admit one read of a statement whose time limit is `timeout`.
/// The admission deadline is the request's (sized from the server's limit,
/// as in 3.7); with read load shedding on it is never later than half that
/// limit after arrival (the request's window was sized from the server's
/// limit before the body, and with it a smaller `timeout_ms`, was read), so
/// an admitted read always has time to run. With read load shedding on, a
/// read whose wait left it less than [`MIN_EXECUTION_LEFT`] is refused as
/// `overloaded` (`reason: deadline_in_queue`) instead of running into a 504
/// (by default it runs with what is left, as in 3.7); one whose
/// own limit was shorter than that before any wait runs and times out as
/// before. Returns when it was admitted.
#[allow(clippy::too_many_arguments)]
pub(crate) async fn admit_read(
    plan: &namidb_query::LogicalPlan,
    statement_key: Option<u64>,
    namespace_gate: Option<&Arc<tokio::sync::Semaphore>>,
    memory: Option<&Arc<memory::MemoryGovernor>>,
    request: &RequestAdmission,
    timeout: Duration,
    catalog: Option<&StatsCatalog>,
) -> Result<(ReadAdmission, std::time::Instant), AdmissionRefused> {
    let deadline = read_admission_deadline(request, timeout);
    let query_deadline = request.query_deadline(timeout);
    // A statement whose own limit leaves less than MIN_EXECUTION_LEFT before
    // any wait (a tiny `timeout_ms`) runs into its own 504 as before: only
    // time lost in the queue makes it `overloaded`.
    let enough_before_wait = query_deadline.is_some_and(|deadline| {
        deadline.saturating_duration_since(std::time::Instant::now()) >= MIN_EXECUTION_LEFT
    });
    let admission = acquire_read_admission_for_statement(
        plan,
        statement_key,
        namespace_gate,
        memory,
        deadline,
        catalog,
    )
    .await?;
    let admitted_at = std::time::Instant::now();
    // Read load shedding only: by default the read runs with what is left,
    // as in 3.7 (a fast read may still answer; one that cannot gets its 504).
    if let Some(query_deadline) = query_deadline.filter(|_| admission::sheds_load()) {
        if enough_before_wait
            && query_deadline.saturating_duration_since(admitted_at) < MIN_EXECUTION_LEFT
        {
            return Err(AdmissionRefused::Queue(DEADLINE_IN_QUEUE));
        }
    }
    Ok((admission, admitted_at))
}

/// See [`admit_read`]. The halving by the statement's own limit is part of
/// read load shedding ([`admission::sheds_load`]): by default the window is
/// the request's, sized from the server's limit as in 3.7, so a request
/// with a small `timeout_ms` that waits past half of it for a slot still
/// runs and answers when it can (3.7.0 answered it; the halving refused it).
pub(crate) fn read_admission_deadline(
    request: &RequestAdmission,
    timeout: Duration,
) -> tokio::time::Instant {
    if timeout.is_zero() || !admission::sheds_load() {
        return request.deadline;
    }
    let half = tokio::time::Instant::from_std(request.arrived) + timeout / 2;
    request.deadline.min(half)
}

async fn acquire_read_slots(
    plan: &namidb_query::LogicalPlan,
    statement_key: Option<u64>,
    namespace_gate: Option<&Arc<tokio::sync::Semaphore>>,
    deadline: tokio::time::Instant,
    catalog: Option<&StatsCatalog>,
) -> Result<ReadAdmission, &'static str> {
    // A storage-free read never waits for a slot behind heavy reads.
    if let Some(trivial) = statement::try_trivial_admission(plan) {
        return Ok(ReadAdmission {
            _trivial: Some(trivial),
            _namespace: None,
            _admission: None,
            _scan: None,
            _long: None,
            _load: namidb_storage::load::AdmittedRead::enter(),
            _short: None,
            _hold: None,
            _drain: None,
        });
    }
    let waited_from = std::time::Instant::now();
    // Whether the plan may take the point-read lane is asked only when the
    // answer matters (a refusal or a long-class permit at stake, or every
    // read slot taken), as 3.7 did: the check walks the plan's serialized
    // form, about 10 microseconds per read, which an uncontended short read
    // must not pay.
    let mut point_lane_memo = None;
    let mut short = short_reads::Ticket::for_plan(plan, statement_key);
    // 3.8: a read that will have to queue for a slot (no lane to take
    // instead) is refused now when it cannot be admitted in time, or the
    // queue is at its bound, instead of after waiting out the window.
    let short_lane_eligible = short_reads::short_read_gate().is_some()
        && short.as_ref().is_some_and(short_reads::Ticket::eligible);
    if !short_lane_eligible {
        if let Some(early) = admission::early_refusal(deadline)
            .filter(|_| point_lane_of(&mut point_lane_memo, plan).is_none())
        {
            return Err(match early {
                admission::EarlyRefusal::ExpectedWait => EXPECTED_WAIT_KNOB,
                admission::EarlyRefusal::QueueFull | admission::EarlyRefusal::ColdQueueFull => {
                    QUEUE_FULL_KNOB
                }
            });
        }
    }
    // 3.8: the scan permit first. Taken after the read slot (3.7), a scan
    // waiting behind the scan gate's few permits held a read slot that
    // other reads could have used for its whole wait.
    // The wait has no bound of its own unless load shedding is on, as in
    // 3.7 (the read's time limit and the HTTP request ceiling bound it);
    // with shedding on it ends with a refusal at the admission deadline.
    // 3.7 took its read slot before this wait, so by default the time spent
    // waiting for the scan permit does not shorten the window of the gates
    // that follow.
    let shed = admission::sheds_load();
    let scan_wait_from = tokio::time::Instant::now();
    let scan = acquire_scan_permit_until(plan, catalog, shed.then_some(deadline))
        .await
        .map_err(|()| SCAN_GATE_ENV)?;
    let deadline = if shed {
        deadline
    } else {
        deadline + scan_wait_from.elapsed()
    };
    // 3.8: a statement that recently held its slot long takes a permit of
    // the long-read class first, so long statements leave a reserve of read
    // slots to the short ones.
    let long = match (admission::long_gate(), statement_key) {
        (Some(gate), Some(key))
            if admission::is_long(key) && point_lane_of(&mut point_lane_memo, plan).is_none() =>
        {
            let sem = gate.semaphore();
            match sem.try_acquire() {
                Ok(permit) => Some(permit),
                Err(_) => {
                    let _queued = queued_read();
                    let waiting = admission::Waiting::enter(admission::Queue::Long);
                    match tokio::time::timeout_at(deadline, sem.acquire()).await {
                        Ok(permit) => {
                            waiting.done();
                            Some(permit.expect("long-read gate is never closed"))
                        }
                        // Without load shedding a read that waited out its
                        // window for the long-read class goes on to the read
                        // slots without it (3.7 had no such class).
                        Err(_) if !shed => {
                            waiting.done();
                            None
                        }
                        Err(_) => {
                            waiting.done();
                            return Err(LONG_SLOTS_KNOB);
                        }
                    }
                }
            }
        }
        _ => None,
    };
    let mut on_short_lane = false;
    // A read counts as queued (`namidb_storage::load`) only while it
    // actually waits: a gate with a free permit hands it over at once.
    let namespace = match namespace_gate {
        None => None,
        Some(gate) => match gate.clone().try_acquire_owned() {
            Ok(permit) => Some(permit),
            Err(_) => {
                let _queued = queued_read();
                let waiting = admission::Waiting::enter(admission::Queue::Lane);
                match tokio::time::timeout_at(deadline, gate.clone().acquire_owned()).await {
                    Ok(permit) => {
                        waiting.done();
                        Some(permit.expect("namespace query gate is never closed"))
                    }
                    Err(_) => {
                        waiting.done();
                        return Err(PER_NAMESPACE_QUERIES_ENV);
                    }
                }
            }
        },
    };
    let admission = match read_gate_semaphore() {
        None => None,
        Some(gate) => match gate.try_acquire() {
            Ok(permit) => Some(permit),
            // Every read slot is taken: a bounded point read takes a slot
            // of the point-read lane instead, now or as soon as either a
            // read slot or a lane slot frees up.
            Err(_) => match point_lane_of(&mut point_lane_memo, plan) {
                Some(lane) => match lane.try_acquire() {
                    Ok(permit) => {
                        statement::count_point_read_on_lane();
                        Some(permit)
                    }
                    Err(_) => {
                        let _queued = queued_read();
                        let waiting = admission::Waiting::enter(admission::Queue::Lane);
                        let either = async {
                            tokio::select! {
                                permit = gate.acquire() => permit,
                                permit = lane.acquire() => {
                                    statement::count_point_read_on_lane();
                                    permit
                                }
                            }
                        };
                        let outcome = tokio::time::timeout_at(deadline, either).await;
                        waiting.done();
                        match outcome {
                            Ok(permit) => {
                                Some(permit.expect("read admission gates are never closed"))
                            }
                            Err(_) => return Err("NAMIDB_MAX_CONCURRENT_QUERIES"),
                        }
                    }
                },
                // Not a point read: an anchored read that has run short
                // recently takes a slot of the short-read lane instead.
                None => match short_reads::short_read_gate()
                    .filter(|_| short.as_ref().is_some_and(short_reads::Ticket::eligible))
                {
                    Some(lane) => match lane.try_acquire() {
                        Ok(permit) => {
                            on_short_lane = true;
                            Some(permit)
                        }
                        Err(_) => {
                            let _queued = queued_read();
                            let waiting = admission::Waiting::enter(admission::Queue::Lane);
                            let either = async {
                                tokio::select! {
                                    permit = gate.acquire() => (permit, false),
                                    permit = lane.acquire() => (permit, true),
                                }
                            };
                            let outcome = tokio::time::timeout_at(deadline, either).await;
                            waiting.done();
                            match outcome {
                                Ok((permit, lane)) => {
                                    on_short_lane = lane;
                                    Some(permit.expect("read admission gates are never closed"))
                                }
                                Err(_) => return Err("NAMIDB_MAX_CONCURRENT_QUERIES"),
                            }
                        }
                    },
                    None => {
                        let _queued = queued_read();
                        let waiting = admission::Waiting::enter(admission::Queue::ReadSlots);
                        let outcome = tokio::time::timeout_at(deadline, gate.acquire()).await;
                        waiting.done();
                        match outcome {
                            Ok(permit) => {
                                Some(permit.expect("read admission gate is never closed"))
                            }
                            Err(_) => return Err("NAMIDB_MAX_CONCURRENT_QUERIES"),
                        }
                    }
                },
            },
        },
    };
    if let Some(short) = short.as_mut() {
        short.admitted(on_short_lane);
    }
    admission::observe_wait(waited_from.elapsed());
    Ok(ReadAdmission {
        _trivial: None,
        _namespace: namespace,
        _admission: admission,
        _scan: scan,
        _long: long,
        _load: namidb_storage::load::AdmittedRead::enter(),
        _short: short,
        _hold: statement_key.map(admission::HoldTicket::new),
        _drain: Some(refusal::DrainTick::new()),
    })
}

/// [`statement::point_read_lane`] of `plan`, asked at most once per read.
fn point_lane_of(
    memo: &mut Option<Option<&'static tokio::sync::Semaphore>>,
    plan: &namidb_query::LogicalPlan,
) -> Option<&'static tokio::sync::Semaphore> {
    *memo.get_or_insert_with(|| statement::point_read_lane(plan))
}

/// A read starts waiting for admission: counted as queued, and the moment
/// the drain-rate estimate behind an `overloaded` Retry-After is refreshed.
fn queued_read() -> namidb_storage::load::QueuedRead {
    refusal::sample_drain();
    namidb_storage::load::QueuedRead::enter()
}

/// Message for a read turned away by the gate whose knob is `gate`.
pub(crate) fn admission_exhausted_message(gate: &str) -> String {
    format!(
        "too many concurrent queries; no slot freed up within the read \
         admission window — retry (raise {gate} to widen the gate, or \
         NAMIDB_QUERY_ADMISSION_WAIT_MS to wait longer; the window is never \
         more than half the read timeout)"
    )
}

/// The HTTP refusal for a read that left the admission queue empty-handed.
pub(crate) fn admission_refused_observation(
    started: std::time::Instant,
    refusal: AdmissionRefused,
) -> ObservedQuery {
    match refusal {
        AdmissionRefused::Queue(gate) => admission_exhausted_observation(started, gate),
        AdmissionRefused::Memory(pressure) => memory_pressure_observation(started, pressure),
    }
}

/// Retryable 503 for a read that could not be admitted within the window.
pub(crate) fn admission_exhausted_observation(
    started: std::time::Instant,
    gate: &str,
) -> ObservedQuery {
    ObservedQuery {
        kind: Some(QueryKind::Read),
        ok: false,
        elapsed: started.elapsed(),
        response: admission_exhausted_refusal(gate).into_response(),
    }
}

/// 3.8: the gate a knob of [`AdmissionRefused::Queue`] names, for the
/// refusal's `details.gate`.
fn admission_gate_name(knob: &str) -> &'static str {
    match knob {
        PER_NAMESPACE_QUERIES_ENV => "namespace",
        SCAN_GATE_ENV => "scan",
        LONG_SLOTS_KNOB => "long",
        LIVE_MEMORY_KNOB => "memory",
        _ => "read_slots",
    }
}

/// 3.8: pseudo-knobs of the early refusals and the live-memory bound
/// ([`admission`]).
pub(crate) const EXPECTED_WAIT_KNOB: &str = "expected_wait";
pub(crate) const QUEUE_FULL_KNOB: &str = "queue_full";
pub(crate) const LIVE_MEMORY_KNOB: &str = "live_memory";
/// 3.8: the knob of the long-read class.
pub(crate) const LONG_SLOTS_KNOB: &str = admission::LONG_SLOTS_ENV;

/// 3.8: the `overloaded` refusal of a read that left the admission queue
/// without a slot, with its queue time and a `Retry-After` from the queue's
/// drain rate (both protocols).
/// 3.8: also the early refusals (`details.reason` `expected_wait` or
/// `queue_full`, answered before any wait) and the live-memory bound
/// (`memory_pressure`, reason `live_memory`).
pub(crate) fn admission_exhausted_refusal(gate: &str) -> refusal::Refusal {
    let queued = RequestAdmission::current_or_now(Duration::ZERO)
        .arrived
        .elapsed();
    let queued_ms = u64::try_from(queued.as_millis()).unwrap_or(u64::MAX);
    let gate_name = admission_gate_name(gate);
    if gate == LIVE_MEMORY_KNOB {
        admission::count_refusal("memory", "live_memory");
        let (live, limit, _) = admission::live_memory();
        return refusal::Refusal::new(
            "memory_pressure",
            format!(
                "process memory pressure: {live} bytes of live memory (resident outside the \
                 caches) reached the read bound of {limit} bytes \
                 ({}); no running read finished within the admission window — retry",
                admission::LIVE_MEMORY_PERCENT_ENV
            ),
        )
        .detail("reason", "live_memory")
        .detail("live_bytes", live as u64)
        .detail("limit_bytes", limit as u64)
        .detail("queued_ms", queued_ms)
        .retry_after(refusal::memory_retry_after());
    }
    let (reason, message) = match gate {
        DEADLINE_IN_QUEUE => (
            "deadline_in_queue",
            "the statement's time limit was nearly spent when a read slot freed up; retry"
                .to_string(),
        ),
        EXPECTED_WAIT_KNOB => (
            "expected_wait",
            "too many concurrent queries: at the rate reads are finishing, no read slot \
             would free up for this statement within its admission window — retry after \
             Retry-After"
                .to_string(),
        ),
        QUEUE_FULL_KNOB => (
            "queue_full",
            format!(
                "too many concurrent queries: the read queue is full (raise {} or \
                 NAMIDB_MAX_CONCURRENT_QUERIES) — retry after Retry-After",
                admission::QUEUE_MAX_ENV
            ),
        ),
        _ => ("window", admission_exhausted_message(gate)),
    };
    admission::count_refusal(gate_name, reason);
    refusal::Refusal::new("overloaded", message)
        .detail("reason", reason)
        .detail("gate", gate_name)
        .detail("queued_ms", queued_ms)
        .with_queue(refusal::queue_estimate())
}

/// 3.8: the pseudo-knob of a read admitted with less than
/// [`MIN_EXECUTION_LEFT`] of its time limit left: with read load shedding
/// on, refused as `overloaded` (`reason: deadline_in_queue`), never run into
/// a 504.
pub(crate) const DEADLINE_IN_QUEUE: &str = "deadline_in_queue";

/// 3.8: the least time a read must have left when it is admitted.
pub(crate) const MIN_EXECUTION_LEFT: Duration = Duration::from_millis(20);

/// 3.8: the env knob of the scan gate.
pub(crate) const SCAN_GATE_ENV: &str = "NAMIDB_MAX_CONCURRENT_SCANS";

/// Acquire a scan permit when the plan needs one ([`scan_needs_permit`]).
/// Holding the returned guard for the duration of execution is the whole
/// contract.
/// 3.8: the wait ends at `deadline` when one is given; `Err` when it
/// passed first.
pub(crate) async fn acquire_scan_permit_until(
    plan: &namidb_query::LogicalPlan,
    catalog: Option<&StatsCatalog>,
    deadline: Option<tokio::time::Instant>,
) -> Result<Option<tokio::sync::SemaphorePermit<'static>>, ()> {
    let Some(gate) = scan_gate() else {
        return Ok(None);
    };
    if !scan_needs_permit(plan, catalog, scan_gate_min_rows()) {
        return Ok(None);
    }
    // The semaphore is never closed, so acquire cannot fail.
    match gate.try_acquire() {
        Ok(permit) => Ok(Some(permit)),
        Err(_) => {
            let _queued = queued_read();
            let waiting = admission::Waiting::enter(admission::Queue::Scan);
            let outcome = match deadline {
                None => Ok(gate.acquire().await.ok()),
                Some(deadline) => match tokio::time::timeout_at(deadline, gate.acquire()).await {
                    Ok(permit) => Ok(permit.ok()),
                    Err(_) => Err(()),
                },
            };
            waiting.done();
            outcome
        }
    }
}

/// Serve `EXPLAIN [RAW] [VERBOSE] <query>`: render the plan instead of
/// executing. The AST has always promised this ("the executor honours it by
/// returning the plan tree"), but the server previously ignored the prefix
/// and silently EXECUTED the query — an `EXPLAIN CREATE ...` wrote data.
/// Non-RAW forms render the plan the optimizer actually produced against
/// the real manifest catalog, so index rewrites like `NodeByPropertyValue`
/// are visible (the CLI's offline explain has an empty catalog and can
/// never show them). A `# route:` footer then states the PHYSICAL access
/// path for every index lookup in the plan: posting-sidecar coverage
/// decides index-vs-scan at run time, and until item 39 that decision was
/// observable only through `elapsed_ms`.
fn explain_observation(
    parsed: &namidb_query::Query,
    plan: &namidb_query::LogicalPlan,
    owned: &namidb_storage::OwnedSnapshot,
    catalog: &StatsCatalog,
    started: std::time::Instant,
) -> ObservedQuery {
    let rows = explain_plan_lines(parsed, plan, owned, catalog)
        .into_iter()
        .map(|line| {
            let mut row = serde_json::Map::new();
            row.insert("plan".into(), serde_json::Value::String(line));
            row
        })
        .collect();
    ObservedQuery {
        kind: Some(QueryKind::Read),
        ok: true,
        elapsed: started.elapsed(),
        response: Json(CypherResponse {
            columns: vec!["plan".into()],
            rows,
            write_outcome: None,
        })
        .into_response(),
    }
}

/// The rendered EXPLAIN lines (plan tree + `# route:` footer), shared by
/// the HTTP and Bolt surfaces. The rendering itself lives in
/// `namidb_query::explain_plan_lines` so the CLI's `run` and the embedded
/// Python client emit the identical output.
pub(crate) fn explain_plan_lines(
    parsed: &namidb_query::Query,
    plan: &namidb_query::LogicalPlan,
    owned: &namidb_storage::OwnedSnapshot,
    catalog: &StatsCatalog,
) -> Vec<String> {
    let snapshot = owned.borrow();
    namidb_query::explain_plan_lines(parsed, plan, &snapshot, catalog)
}

fn exec_failure_response(prefix: &str, e: &namidb_query::exec::ExecError) -> Response {
    exec_failure_response_in(prefix, e, refusal::ExecContext::current())
}

/// [`exec_failure_response`] with what the server knows of the statement
/// (3.8): a read's admission timing for the 504's details, and whether its
/// deadline passed while it waited (then a retryable `overloaded` or
/// `warming`, not a 504).
fn exec_failure_response_in(
    prefix: &str,
    e: &namidb_query::exec::ExecError,
    ctx: refusal::ExecContext,
) -> Response {
    refusal::exec_refusal(e, &ctx)
        .prefixed(prefix)
        .into_response()
}

/// Bounded writer-mutex acquisition for foreground request paths. A zero
/// `timeout` disables the bound. `None` = timed out.
pub(crate) async fn lock_writer_bounded(
    writer: &tokio::sync::Mutex<WriterSession>,
    timeout: Duration,
) -> Option<tokio::sync::MutexGuard<'_, WriterSession>> {
    if timeout.is_zero() {
        return Some(writer.lock().await);
    }
    tokio::time::timeout(timeout, writer.lock()).await.ok()
}

/// Factor of the memtable stall threshold at which a write stops being
/// merely delayed and waits for a flush to make room (2: a quarter of the
/// process memory limit, since the stall threshold is an eighth).
const MEMTABLE_HARD_FACTOR: usize = 2;

/// The memtable size past which foreground writes wait for a flush
/// (`0` = no bound).
pub(crate) fn memtable_hard_bytes(stall_bytes: usize) -> usize {
    stall_bytes.saturating_mul(MEMTABLE_HARD_FACTOR)
}

/// `NAMIDB_MEMTABLE_SOFT_FLUSH`: `0`/`false`/`off`/`no` restores the 3.6
/// trigger (only `--memtable-flush-bytes` starts an early flush).
pub(crate) const MEMTABLE_SOFT_FLUSH_ENV: &str = "NAMIDB_MEMTABLE_SOFT_FLUSH";

fn soft_flush_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        !matches!(
            std::env::var(MEMTABLE_SOFT_FLUSH_ENV)
                .ok()
                .map(|v| v.trim().to_ascii_lowercase())
                .as_deref(),
            Some("0" | "false" | "off" | "no")
        )
    })
}

/// The memtable size at which a committed write starts a flush (`0` =
/// never): `--memtable-flush-bytes`, and (3.7 at the latest half of the
/// hard bound, so a flush is under way well before writes have to wait for
/// one, also when the byte trigger is off or set above the stall threshold.
pub(crate) fn memtable_flush_trigger(flush_bytes: usize, stall_bytes: usize, soft: bool) -> usize {
    let soft_bytes = if soft {
        memtable_hard_bytes(stall_bytes) / 2
    } else {
        0
    };
    match (flush_bytes, soft_bytes) {
        (0, soft) => soft,
        (bytes, 0) => bytes,
        (bytes, soft) => bytes.min(soft),
    }
}

/// Whether a memtable of `bytes` should wake the flush task now.
pub(crate) fn flush_due(bytes: usize, flush_bytes: usize, stall_bytes: usize) -> bool {
    let trigger = memtable_flush_trigger(flush_bytes, stall_bytes, soft_flush_enabled());
    trigger > 0 && bytes >= trigger
}

/// How often a write held back by a full memtable re-checks it.
const MEMTABLE_ROOM_POLL: Duration = Duration::from_millis(50);

/// [`lock_writer_bounded`] for a data write: the writer is returned only
/// while the memtable is below `hard_bytes` and every bucket holds fewer than
/// `hard_l0` L0 SSTs.
///
/// Past the stall threshold a write is only delayed, which bounds nothing
/// when flushes cannot install (a search index at its segment ceiling, a
/// failing store): a sustained loader then grew the memtable, and with it
/// the process's anonymous memory, without limit until the memory ceiling
/// rejected every query. Now the write releases the writer, wakes the flush
/// and waits, and fails like any writer-lock timeout (a retryable 503 /
/// transient Bolt failure) when no flush makes room within `timeout`. The
/// L0 bound works the same way, with compaction (requested by the woken
/// flush loop) making the room. `0` disables either bound; a zero `timeout`
/// waits as long as it takes, as the lock itself does.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) async fn lock_writer_with_room<'w>(
    writer: &'w tokio::sync::Mutex<WriterSession>,
    timeout: Duration,
    hard_bytes: usize,
    hard_l0: usize,
    flush_notify: &tokio::sync::Notify,
) -> Option<tokio::sync::MutexGuard<'w, WriterSession>> {
    acquire_writer_with_room(
        |remaining| lock_writer_bounded(writer, remaining),
        timeout,
        hard_bytes,
        hard_l0,
        flush_notify,
    )
    .await
}

/// [`lock_writer_with_room`] returning an owned guard, for a holder that
/// outlives the borrow: an explicit Bolt transaction, or an HTTP write
/// that waits for room in its handler (where a client that leaves stops
/// the wait) and then hands the writer to its drop-shielded section.
pub(crate) async fn lock_writer_owned_with_room(
    writer: &Arc<tokio::sync::Mutex<WriterSession>>,
    timeout: Duration,
    hard_bytes: usize,
    hard_l0: usize,
    flush_notify: &tokio::sync::Notify,
) -> Option<tokio::sync::OwnedMutexGuard<WriterSession>> {
    acquire_writer_with_room(
        |remaining| {
            let writer = Arc::clone(writer);
            async move {
                if remaining.is_zero() {
                    Some(writer.lock_owned().await)
                } else {
                    tokio::time::timeout(remaining, writer.lock_owned())
                        .await
                        .ok()
                }
            }
        },
        timeout,
        hard_bytes,
        hard_l0,
        flush_notify,
    )
    .await
}

/// The wait shared by [`lock_writer_with_room`] and
/// [`lock_writer_owned_with_room`]: `acquire(remaining)` takes the writer
/// within `remaining` (`ZERO` = unbounded).
async fn acquire_writer_with_room<G, F, Fut>(
    mut acquire: F,
    timeout: Duration,
    hard_bytes: usize,
    hard_l0: usize,
    flush_notify: &tokio::sync::Notify,
) -> Option<G>
where
    G: std::ops::Deref<Target = WriterSession>,
    F: FnMut(Duration) -> Fut,
    Fut: std::future::Future<Output = Option<G>>,
{
    let started = std::time::Instant::now();
    let mut warned = false;
    let mut l0_waited = false;
    // 3.8: a statement waiting here uses no CPU and
    // waits for maintenance (a flush or a compaction pass), so it does not
    // hold maintenance at the foreground duty cycle.
    let _parked = namidb_storage::background::Parked::new();
    // 3.8: when this write last woke the flush loop
    // over L0 debt.
    let mut l0_notified: Option<std::time::Instant> = None;
    loop {
        let remaining = if timeout.is_zero() {
            Duration::ZERO
        } else {
            match timeout.checked_sub(started.elapsed()) {
                Some(remaining) if !remaining.is_zero() => remaining,
                _ => {
                    if l0_waited {
                        WRITE_HARD_STALL_REFUSED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    }
                    return None;
                }
            }
        };
        let guard = match acquire(remaining).await {
            Some(guard) => guard,
            None => {
                if l0_waited {
                    WRITE_HARD_STALL_REFUSED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                }
                return None;
            }
        };
        let bytes = guard.memtable_bytes();
        let l0 = if hard_l0 > 0 {
            guard.max_l0_bucket_len()
        } else {
            0
        };
        let memtable_full = hard_bytes > 0 && bytes >= hard_bytes;
        let l0_full = hard_l0 > 0 && l0 >= hard_l0;
        if !memtable_full && !l0_full {
            if l0_waited {
                WRITE_HARD_STALL_WAITED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
            return Some(guard);
        }
        drop(guard);
        // A flush pass also re-checks the L0 high-water mark and asks the
        // compaction worker for a pass: waking it is how a write held back by
        // L0 debt gets compaction going even when no other write flushes.
        // Over L0 debt alone, once, then every `L0_STALL_RENOTIFY`: the worker
        // is already running its pass, and a wake every poll only turned into
        // coalesced compaction requests (68,543 in one three-node load test).
        if memtable_full || l0_notified.is_none_or(|at| at.elapsed() >= L0_STALL_RENOTIFY) {
            flush_notify.notify_one();
            if l0_full {
                l0_notified = Some(std::time::Instant::now());
            }
        }
        if l0_full && !l0_waited {
            l0_waited = true;
            tracing::warn!(
                l0,
                hard_l0,
                "write waits for compaction: L0 is at its hard bound"
            );
        }
        if memtable_full && !warned {
            warned = true;
            tracing::warn!(
                memtable_bytes = bytes,
                hard_bytes,
                "write waits for a flush: the memtable is at its hard bound"
            );
        }
        tokio::time::sleep(if l0_full {
            WRITE_HARD_STALL_POLL
        } else {
            MEMTABLE_ROOM_POLL
        })
        .await;
    }
}

/// How often a write held back by L0 debt re-checks it.
const WRITE_HARD_STALL_POLL: Duration = Duration::from_millis(250);

/// How often a write held back by L0 debt wakes the flush loop again after
/// its first wake (3.8).
const L0_STALL_RENOTIFY: Duration = Duration::from_secs(5);

/// Default L0 SSTs per bucket at which data writes stop being admitted
/// (`NAMIDB_WRITE_HARD_STALL_L0`).
pub const DEFAULT_WRITE_HARD_STALL_L0: usize = 64;

static WRITE_HARD_STALL_WAITED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static WRITE_HARD_STALL_REFUSED: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

/// `(writes admitted after waiting for L0 debt, writes refused by it)`.
pub fn write_hard_stall_stats() -> (u64, u64) {
    (
        WRITE_HARD_STALL_WAITED.load(std::sync::atomic::Ordering::Relaxed),
        WRITE_HARD_STALL_REFUSED.load(std::sync::atomic::Ordering::Relaxed),
    )
}

/// L0 SSTs in one bucket at which a data write waits, without the writer,
/// for compaction to drain L0 below it, and answers the retryable 503 of a
/// writer-lock timeout when that does not happen within the lock bound, as
/// configured (`NAMIDB_WRITE_HARD_STALL_L0`, default
/// [`DEFAULT_WRITE_HARD_STALL_L0`]; `0` disables it, the 3.5.4 behaviour).
/// The soft stall only delays a committed write, which a serial client
/// barely notices, so L0 could grow without bound while every read and merge
/// paid for each extra SST. What a server applies is
/// [`effective_write_hard_stall_l0`] of this.
pub(crate) fn configured_write_hard_stall_l0() -> usize {
    static HARD: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *HARD.get_or_init(|| {
        std::env::var("NAMIDB_WRITE_HARD_STALL_L0")
            .ok()
            .and_then(|value| value.trim().parse::<usize>().ok())
            .unwrap_or(DEFAULT_WRITE_HARD_STALL_L0)
    })
}

/// The L0 hard bound a server applies, from the configured bound and the
/// resolved maintenance settings (CLI flag, env or an embedder's
/// [`Config`] alike): `configured` while a reactive compaction pass fires
/// at or below it, otherwise `0` (off, as in 3.5.4).
///
/// A held write drains nothing itself: it wakes the namespace's flush loop,
/// which requests a pass only when `l0_trigger > 0` and the worst bucket has
/// reached `l0_trigger` (and runs only when `flush_interval > 0`). With no
/// such trigger at or below the bound, L0 could leave the bound only on a
/// periodic tick (minutes away, or never with `compaction_interval = 0`), and
/// every data write would be refused until then.
pub fn effective_write_hard_stall_l0(
    configured: usize,
    flush_interval: Duration,
    l0_trigger: usize,
) -> usize {
    let reactive_drains = !flush_interval.is_zero() && l0_trigger > 0 && l0_trigger <= configured;
    if reactive_drains {
        configured
    } else {
        0
    }
}

/// [`effective_write_hard_stall_l0`] of the configured bound, with a
/// startup line when the configured bound is switched off.
pub(crate) fn resolve_write_hard_stall_l0(flush_interval: Duration, l0_trigger: usize) -> usize {
    let configured = configured_write_hard_stall_l0();
    let effective = effective_write_hard_stall_l0(configured, flush_interval, l0_trigger);
    if configured > 0 && effective == 0 {
        tracing::info!(
            configured,
            l0_trigger,
            flush_interval_ms = flush_interval.as_millis() as u64,
            "L0 hard write stall off: no reactive compaction fires at or below it"
        );
    }
    effective
}

/// Outcome of awaiting a group-commit ACK under the write deadline.
pub(crate) enum GroupAck {
    Committed,
    Shared(SharedCommitError),
    CoordinatorExited,
    /// The deadline elapsed while the group's commit was still in flight.
    /// The committer is untouched — the write MAY still become durable —
    /// so the waiter stops lying about latency and says so.
    Indeterminate,
}

pub(crate) const GROUP_ACK_INDETERMINATE: &str = "group commit still in flight past the write \
     timeout; outcome unknown — the write may yet become durable, verify before retrying";

/// 3.6: the HTTP `code` of a write whose outcome is unknown.
pub(crate) const COMMIT_OUTCOME_UNKNOWN_CODE: &str = "commit_outcome_unknown";

/// Whether `e` reports a write whose outcome is unknown (3.6: a commit
/// the store left ambiguous ([`namidb_storage::Error::CommitOutcomeUnknown`])
/// or a group ACK that timed out with the commit in flight
/// ([`GROUP_ACK_INDETERMINATE`]). Never a retryable class.
pub(crate) fn is_commit_outcome_unknown(e: &namidb_query::exec::ExecError) -> bool {
    match e {
        namidb_query::exec::ExecError::Storage(error) => error.is_commit_outcome_unknown(),
        // `NAMIDB_COMMIT_OUTCOME_CHECK=0`: the 3.6.0 class for the timeout.
        namidb_query::exec::ExecError::Runtime(message) => {
            message == GROUP_ACK_INDETERMINATE
                && namidb_storage::manifest::commit_outcome_check_enabled()
        }
        _ => false,
    }
}

/// Await a group-commit ACK, bounded by the write deadline when one is
/// configured. Never cancels the committer: one slow disk must not turn
/// into shared-fate false failures for the whole group.
pub(crate) async fn bounded_group_ack(
    ack: tokio::sync::oneshot::Receiver<Result<(), SharedCommitError>>,
    deadline: Option<std::time::Instant>,
) -> GroupAck {
    // 3.8: waiting for the group's commit is the `commit_wait` phase.
    let _commit_wait = namidb_storage::op_timing::PhaseTimer::start(
        namidb_storage::op_timing::WritePhase::CommitWait,
    );
    let wait = async move {
        match ack.await {
            Ok(Ok(())) => GroupAck::Committed,
            Ok(Err(shared)) => GroupAck::Shared(shared),
            Err(_) => GroupAck::CoordinatorExited,
        }
    };
    match deadline {
        None => wait.await,
        Some(at) => match tokio::time::timeout_at(tokio::time::Instant::from_std(at), wait).await {
            Ok(acked) => acked,
            Err(_) => GroupAck::Indeterminate,
        },
    }
}

/// Group commit (RFC-034): one committer per namespace amortizes the
/// two object-store round-trips of `commit_batch` across concurrently
/// arriving writes. Requests stage under the writer lock inside a request
/// scope (`begin_staged_request`), register a waiter keyed by their last
/// staged LSN — still under the lock, so the committer cannot slip between
/// staging and registration — and are ACKed only after the group's single
/// commit is durable AND the snapshot republished (RFC-021/026 preserved).
/// A `window` of zero disables the whole path: writes take today's inline
/// stage+commit, which is the shipped default.
///
/// The committer is not the only writer-lock holder that can end the staged
/// batch: `WriterSession::flush` commits it first, a Bolt explicit
/// transaction would seal or discard it with its own rows, and a recovery
/// reopen drops it. Those holders call [`commit_group_locked`] before they
/// touch the batch, and every pass of the committer settles waiters against
/// the writer's durable watermark ([`GroupCommit::settle`]), so no waiter is
/// left to time out on a batch that is already gone.
pub(crate) struct GroupCommit {
    pub(crate) window: Duration,
    notify: tokio::sync::Notify,
    waiters: std::sync::Mutex<Vec<GroupWaiter>>,
    /// 3.6: arrivals and acknowledgements the
    /// pipelined committer gathers on ([`group_gather`]).
    pub(crate) gather: Arc<group_gather::GatherState>,
}

/// One registered write: the last LSN it staged, the writer's
/// [`WriterSession::dropped_batches`] count when it registered, and where to
/// send its ACK.
struct GroupWaiter {
    lsn: u64,
    dropped_batches: u64,
    tx: tokio::sync::oneshot::Sender<Result<(), SharedCommitError>>,
    /// When it registered (3.6 fw2: [`statement::commit_group_if_due`]).
    registered: std::time::Instant,
}

/// The error a grouped write gets when its staged rows were dropped before
/// any commit made them durable.
pub(crate) const GROUP_ROWS_DROPPED: &str = "the write was rolled back before it became \
     durable (the writer dropped its staged batch); it was not applied and can be retried";

/// The one commit error a whole group shares (shared fate: a merged WAL
/// segment cannot be partially durable).
#[derive(Clone, Debug)]
pub(crate) struct SharedCommitError(pub(crate) Arc<namidb_query::exec::ExecError>);

/// A write's failure on either commit path: its own statement error, or the
/// shared error of the group whose commit it joined.
pub(crate) enum WriteFailure {
    Own(namidb_query::exec::ExecError),
    Shared(SharedCommitError),
}

impl WriteFailure {
    pub(crate) fn as_exec(&self) -> &namidb_query::exec::ExecError {
        match self {
            WriteFailure::Own(e) => e,
            WriteFailure::Shared(shared) => shared.0.as_ref(),
        }
    }
}

impl GroupCommit {
    pub(crate) fn new(window: Duration) -> Self {
        Self {
            window,
            notify: tokio::sync::Notify::new(),
            waiters: std::sync::Mutex::new(Vec::new()),
            gather: Arc::default(),
        }
    }

    /// 3.6: a write statement took the writer; it departs (drop)
    /// when it registers with the group or fails.
    pub(crate) fn arrive(&self) -> group_gather::Arrival {
        self.gather.arrive()
    }

    /// Register a waiter for everything `writer` has staged so far. MUST be
    /// called while still holding the writer lock (see the struct docs).
    ///
    /// With nothing staged the ACK resolves at once: the request changed
    /// nothing (a `MERGE` that matched, an empty `UNWIND`, a `DELETE` that
    /// matched nothing) and every row it read is already committed, so
    /// there is no commit to wait for. Such a waiter used to be keyed at
    /// LSN 0 and never woken, because the committer runs no commit for an
    /// empty batch; the write then failed at the write deadline.
    pub(crate) fn register(
        &self,
        writer: &WriterSession,
    ) -> tokio::sync::oneshot::Receiver<Result<(), SharedCommitError>> {
        let (tx, rx) = tokio::sync::oneshot::channel();
        match writer.staged_last_lsn() {
            None => {
                let _ = tx.send(Ok(()));
            }
            Some(lsn) => self
                .waiters
                .lock()
                .expect("group commit waiters lock poisoned")
                .push(GroupWaiter {
                    lsn,
                    dropped_batches: writer.dropped_batches(),
                    tx,
                    registered: std::time::Instant::now(),
                }),
        }
        rx
    }

    /// How long the longest-waiting registered write has waited, `None`
    /// when nothing waits.
    ///
    /// Only the waiters whose rows are staged after `in_flight_last_lsn`
    /// (the batch whose commit I/O is in flight, if any) count: the ones a
    /// commit started now would make durable.
    pub(crate) fn oldest_waiter_age_after(
        &self,
        in_flight_last_lsn: Option<u64>,
    ) -> Option<Duration> {
        self.waiters
            .lock()
            .expect("group commit waiters lock poisoned")
            .iter()
            .filter(|waiter| in_flight_last_lsn.is_none_or(|lsn| waiter.lsn > lsn))
            .map(|waiter| waiter.registered.elapsed())
            .max()
    }

    pub(crate) fn notify_committer(&self) {
        self.notify.notify_one();
    }

    /// Answer every waiter whose rows are no longer staged, judged under the
    /// writer lock the caller holds. Unchanged `dropped_batches` and an LSN
    /// at or below the durable watermark mean a commit made the rows
    /// durable, whoever ran it. A changed `dropped_batches` means staged rows
    /// were dropped since the waiter registered; every path that commits the
    /// batch settles first, so a waiter still registered then lost its rows
    /// and gets [`GROUP_ROWS_DROPPED`]. Waiters whose rows are still staged
    /// keep waiting for the commit.
    fn settle(&self, writer: &WriterSession) {
        let durable = writer.durable_lsn();
        let mut waiters = self
            .waiters
            .lock()
            .expect("group commit waiters lock poisoned");
        let mut lost: Option<SharedCommitError> = None;
        let mut failed: Option<SharedCommitError> = None;
        let mut keep = Vec::new();
        let mut acked = 0u64;
        for waiter in waiters.drain(..) {
            // 3.6 fw1: a drop only removes rows above its floor (a discard
            // with a batch in flight keeps the sealed rows).
            if writer.rows_dropped_since(waiter.dropped_batches, waiter.lsn) {
                // Rows of a failed in-flight commit that some
                // other path (a DDL, a maintenance install, a reopen) settled
                // get that commit's error, as the committer would have sent:
                // its outcome may be unknown, so "rolled back" would be a lie.
                if let Some(error) =
                    writer.dropped_by_failed_commit(waiter.dropped_batches, waiter.lsn)
                {
                    let shared = failed
                        .get_or_insert_with(|| {
                            SharedCommitError(Arc::new(namidb_query::exec::ExecError::Storage(
                                error,
                            )))
                        })
                        .clone();
                    let _ = waiter.tx.send(Err(shared));
                    continue;
                }
                let error = lost
                    .get_or_insert_with(|| {
                        SharedCommitError(Arc::new(namidb_query::exec::ExecError::Runtime(
                            GROUP_ROWS_DROPPED.into(),
                        )))
                    })
                    .clone();
                let _ = waiter.tx.send(Err(error));
            } else if waiter.lsn <= durable {
                let _ = waiter.tx.send(Ok(()));
                acked += 1;
            } else {
                keep.push(waiter);
            }
        }
        *waiters = keep;
        // 3.6 fmw: group-commit batch size.
        concurrent_write::note_group_batch(acked);
        self.gather.note_acked(acked);
    }

    fn wake_all_err(&self, error: SharedCommitError) {
        let mut waiters = self
            .waiters
            .lock()
            .expect("group commit waiters lock poisoned");
        for waiter in waiters.drain(..) {
            let _ = waiter.tx.send(Err(error.clone()));
        }
    }
}

/// Commit the staged group batch under the caller's writer guard and settle
/// every waiter registered for it. The committer runs this on each pass, and
/// so must any other writer-lock holder before it ends the staged batch
/// itself: `WriterSession::flush` commits it implicitly and a Bolt explicit
/// transaction would seal or discard it with its own rows, neither of which
/// knows about the waiters. Before this existed, a periodic flush that took
/// the lock inside the group window made the rows durable and left their
/// waiters to answer "outcome unknown" at the write deadline.
///
/// `Err` carries the shared commit error when the group's commit failed: the
/// batch was discarded, a fenced or poisoned session recovered in place, and
/// every waiter got that error.
pub(crate) async fn commit_group_locked(
    group: &GroupCommit,
    writer: &mut WriterSession,
    snapshot: &SnapshotCell,
    writer_health: &WriterHealth,
    namespace: &str,
) -> Result<(), SharedCommitError> {
    // Waiters whose rows a reopen or a discard dropped, or that some path
    // committed without settling, are answered before anything else. A
    // path that installed the in-flight batch (a DDL or maintenance install
    // that then changed nothing) may not have republished: republish first,
    // so an acknowledged write is visible to the next read (RFC-021,
    // ), as `seal_group_locked` does.
    if snapshot.manifest_version() != writer.manifest_version() {
        snapshot.store(writer.owned_snapshot());
    }
    group.settle(writer);
    // 3.6 fw1: a batch the committer sealed is installed (and its waiters
    // answered) before this holder touches the staged batch.
    install_in_flight_locked(group, writer, snapshot, writer_health, namespace).await?;
    if writer.pending_len() == 0 {
        return Ok(());
    }
    match writer.commit_batch().await {
        Ok(_) => {
            writer_health.clear_persistence_degraded();
            // ACK ordering (RFC-021): republish BEFORE waking, so a
            // waiter's next read sees its committed rows.
            snapshot.store(writer.owned_snapshot());
            group.settle(writer);
            Ok(())
        }
        Err(e) => {
            // Shared fate: the merged batch failed as a unit. Discard it
            // (nothing is durable until the pointer CAS), recover a
            // fenced/poisoned session in place, and hand every waiter the
            // same error.
            writer.discard_batch();
            let error = namidb_query::exec::ExecError::Storage(e);
            recovery::recover_after_write_error(writer, snapshot, writer_health, namespace, &error)
                .await;
            let shared = SharedCommitError(Arc::new(error));
            group.wake_all_err(shared.clone());
            Err(shared)
        }
    }
}

/// Install the batch the committer sealed, if any (3.6 fw1 pipeline): its
/// outcome is applied, the snapshot republished BEFORE its waiters are
/// woken (RFC-021). On failure every staged row was dropped (shared fate):
/// a fenced/poisoned session recovers in place and every waiter gets the
/// error.
pub(crate) async fn install_in_flight_locked(
    group: &GroupCommit,
    writer: &mut WriterSession,
    snapshot: &SnapshotCell,
    writer_health: &WriterHealth,
    namespace: &str,
) -> Result<(), SharedCommitError> {
    match writer.settle_in_flight().await {
        Ok(None) => Ok(()),
        Ok(Some(_)) => {
            writer_health.clear_persistence_degraded();
            snapshot.store(writer.owned_snapshot());
            group.settle(writer);
            Ok(())
        }
        Err(e) => {
            let error = namidb_query::exec::ExecError::Storage(e);
            recovery::recover_after_write_error(writer, snapshot, writer_health, namespace, &error)
                .await;
            let shared = SharedCommitError(Arc::new(error));
            group.wake_all_err(shared.clone());
            Err(shared)
        }
    }
}

/// The install half of [`seal_group_locked`] (3.6): republish if
/// another holder installed, answer settled waiters, install the batch in
/// flight. `Err` when that install failed (its waiters were answered).
async fn install_group_locked(
    handles: &CommitterHandles,
    writer: &mut WriterSession,
) -> Result<(), SharedCommitError> {
    let group = &handles.group;
    if handles.snapshot.manifest_version() != writer.manifest_version() {
        handles.snapshot.store(writer.owned_snapshot());
    }
    group.settle(writer);
    install_in_flight_locked(
        group,
        writer,
        &handles.snapshot,
        &handles.writer_health,
        &handles.namespace,
    )
    .await
}

/// One pipelined committer pass under the writer (3.6 fw1): install the
/// batch in flight, then seal everything staged since as the next batch and
/// start its durable I/O. Returns the wait for that I/O, or `None` when
/// nothing is staged (or the pass failed and answered its waiters).
async fn seal_group_locked(
    handles: &CommitterHandles,
    writer: &mut WriterSession,
) -> Option<namidb_storage::CommitWait> {
    let group = &handles.group;
    // Another writer-lock holder (a flush, a DDL) may have installed the
    // previous batch itself; republish before answering its waiters, so an
    // acknowledged write is always visible to the next read (RFC-021).
    if handles.snapshot.manifest_version() != writer.manifest_version() {
        handles.snapshot.store(writer.owned_snapshot());
    }
    group.settle(writer);
    install_in_flight_locked(
        group,
        writer,
        &handles.snapshot,
        &handles.writer_health,
        &handles.namespace,
    )
    .await
    .ok()?;
    match writer.seal_commit().await {
        Ok(wait) => wait,
        Err(e) => {
            // Nothing was sent (a poisoned session or a failed prepare): the
            // same answer as a failed inline group commit.
            writer.discard_batch();
            let error = namidb_query::exec::ExecError::Storage(e);
            recovery::recover_after_write_error(
                writer,
                &handles.snapshot,
                &handles.writer_health,
                &handles.namespace,
                &error,
            )
            .await;
            group.wake_all_err(SharedCommitError(Arc::new(error)));
            None
        }
    }
}

/// Everything the committer needs, decoupled from [`AppState`] so the
/// multi-tenant registry can run one per [`crate::registry::NamespaceState`].
pub(crate) struct CommitterHandles {
    pub(crate) writer: Arc<Mutex<WriterSession>>,
    pub(crate) snapshot: Arc<SnapshotCell>,
    pub(crate) writer_health: Arc<WriterHealth>,
    pub(crate) namespace: String,
    pub(crate) group: Arc<GroupCommit>,
    /// Single-tenant only; the multi-tenant health path reads the writer.
    pub(crate) memtable_bytes_gauge: Option<Arc<std::sync::atomic::AtomicUsize>>,
}

/// The per-namespace committer task. Exits when `cancel` fires (namespace
/// eviction) or its sender drops (process shutdown); any still-registered
/// waiters are failed rather than left hanging.
pub(crate) async fn group_committer_loop(
    handles: CommitterHandles,
    mut cancel: tokio::sync::watch::Receiver<bool>,
) {
    loop {
        tokio::select! {
            _ = handles.group.notify.notified() => {}
            changed = cancel.changed() => {
                if changed.is_err() || *cancel.borrow() {
                    break;
                }
                continue;
            }
        }
        // Coalesce: writes arriving inside the window join this group. The
        // sleep happens OFF the writer lock, so stagers keep making
        // progress while the group accumulates. 3.6: adaptive, it
        // waits only while some statement is on its way to the group.
        let adaptive = group_gather::adaptive();
        if !handles.group.window.is_zero() {
            if adaptive {
                handles.group.gather.window(handles.group.window).await;
            } else {
                tokio::time::sleep(handles.group.window).await;
            }
        }
        if namidb_storage::group_commit_pipeline_enabled() {
            // 3.6 fw1: the durable I/O runs with the writer released, so
            // statements keep staging; whatever they stage meanwhile is
            // sealed as the next batch right after this one installs. The
            // pass is not cancelled midway: eviction waits for it.
            loop {
                let mut writer = handles.writer.lock().await;
                // 3.6: install the batch in flight
                // first, then let the writers it acknowledged come back
                // (bounded, off the writer) before the next seal.
                if adaptive && writer.in_flight_last_lsn().is_some() {
                    let gather = &handles.group.gather;
                    let acked_before = gather.acked();
                    if install_group_locked(&handles, &mut writer).await.is_err() {
                        drop(writer);
                        break;
                    }
                    let acked = gather.acked().saturating_sub(acked_before);
                    let mark = gather.mark();
                    if acked > 0 {
                        drop(writer);
                        gather.gather(mark, acked).await;
                        writer = handles.writer.lock().await;
                    }
                }
                let sealed = seal_group_locked(&handles, &mut writer).await;
                if let Some(gauge) = &handles.memtable_bytes_gauge {
                    gauge.store(
                        writer.memtable_bytes(),
                        std::sync::atomic::Ordering::Relaxed,
                    );
                }
                drop(writer);
                match sealed {
                    Some(wait) => {
                        let io_started = std::time::Instant::now();
                        wait.io_done().await;
                        handles.group.gather.note_io(io_started.elapsed());
                    }
                    None => break,
                }
            }
            continue;
        }
        let mut writer = handles.writer.lock().await;
        let committed = commit_group_locked(
            &handles.group,
            &mut writer,
            &handles.snapshot,
            &handles.writer_health,
            &handles.namespace,
        )
        .await;
        if committed.is_ok() {
            if let Some(gauge) = &handles.memtable_bytes_gauge {
                gauge.store(
                    writer.memtable_bytes(),
                    std::sync::atomic::Ordering::Relaxed,
                );
            }
        }
    }
    // Eviction/shutdown: fail any straggler instead of hanging it.
    handles.group.wake_all_err(SharedCommitError(Arc::new(
        namidb_query::exec::ExecError::Runtime(
            "group commit coordinator stopped (namespace evicted or shutting down)".into(),
        ),
    )));
}

/// How long the periodic flush loop waits after a local-persistence flush
/// failure before retrying. Immediate retries re-run the same doomed
/// O(corpus) build against the same full disk while holding the writer
/// mutex; this window keeps the mutex available and gives the operator a
/// stable degraded state instead of a grinding loop.
pub(crate) const FLUSH_FAILURE_RETRY_BACKOFF: Duration = Duration::from_secs(30);

/// How long a flush refused at the search segment ceiling waits before it is
/// retried. The refusal is decided before any segment is built, so a retry is
/// cheap; the flush loop must not wait for a long compaction pass to finish,
/// because nothing is flushed meanwhile and writes stall once the memtable
/// fills. The scheduler runs the delta consolidation that frees the slot at
/// the start of its next pass.
pub(crate) const SEGMENT_CAP_RETRY_WAIT: Duration = Duration::from_secs(5);

/// The reason recorded in `WriterHealth` when a flush fails on local
/// persistence. Written for the operator who reads `/v0/health`.
pub(crate) fn persistence_degraded_reason(e: &namidb_storage::Error) -> String {
    format!(
        "flush failed on local persistence (spool disk full or unwritable?): {e}; \
         writes are rejected with 507 and reads keep serving the last committed \
         state; the flush retries automatically and recovery clears this"
    )
}

/// The uniform 507 body for writes rejected while the namespace is
/// persistence-degraded. 507 (Insufficient Storage) so clients and load
/// balancers can tell "stop sending writes, the disk is the problem" apart
/// from the transient 503 "writer is busy; retry".
fn persistence_degraded_response(reason: &str) -> Response {
    // 3.8: `storage_degraded`, not retryable: the same write fails until
    // an operator frees the disk.
    refusal::Refusal::new("storage_degraded", format!("namespace degraded: {reason}"))
        .field("applied", false)
        .into_response()
}

/// Typed rejection for write intake while the namespace's local persistence
/// is degraded (spool disk full/unwritable — the flush cannot drain the
/// memtable). Checked BEFORE queueing on the writer mutex so a doomed flush
/// cycle cannot convert every write into an opaque lock-timeout 503, and so
/// rejected writes never pin a concurrency slot waiting on the mutex.
/// Reads are never gated on this.
fn write_intake_rejection(health: &recovery::WriterHealth) -> Option<Response> {
    // 3.6 c-replica: a replica has no writer.
    if health.is_read_replica() {
        return Some(replica::Refusal::NotPrimary.into_response());
    }
    health
        .persistence_degraded_reason()
        .map(|reason| persistence_degraded_response(&reason))
}

/// The uniform 503 body for a foreground writer-lock timeout.
fn writer_busy_response() -> Response {
    writer_busy_refusal().into_response()
}

/// 3.8: the `writer_busy` refusal (both protocols): nothing was applied.
pub(crate) fn writer_busy_refusal() -> refusal::Refusal {
    refusal::Refusal::new(
        "writer_busy",
        "writer is busy: could not acquire the write lock within the configured bound; retry",
    )
    .field("applied", false)
}

/// The refusal of a data write that did not get the writer with memtable and
/// L0 room within its bound (3.8): when the
/// namespace's deepest L0 bucket is at the hard bound now, a 503 that says so
/// (`code: "write_stall_l0"`), with a `Retry-After` from the running
/// compaction pass's expected time to room; otherwise the writer-busy 503.
pub(crate) fn write_refusal_response(
    snapshot: &SnapshotCell,
    hard_l0: usize,
    scheduler: &CompactionScheduler,
) -> Response {
    if hard_l0 > 0 {
        let l0 = maintenance::max_l0_bucket_len(&snapshot.load().manifest().manifest);
        if l0 >= hard_l0 {
            return l0_stall_response(l0, hard_l0, scheduler.l0_stall_retry_after_secs());
        }
    }
    writer_busy_response()
}

/// The 503 of a data write held back by L0 debt (see
/// [`write_refusal_response`]).
fn l0_stall_response(l0: usize, hard_l0: usize, retry_after_secs: u64) -> Response {
    refusal::Refusal::new(
        "write_stall_l0",
        format!(
            "writes are paused while compaction catches up: an L0 bucket holds {l0} \
             files (hard bound {hard_l0}); retry after {retry_after_secs} s"
        ),
    )
    .field("l0_files", l0)
    .field("l0_hard_bound", hard_l0)
    .field("applied", false)
    .retry_after(Duration::from_secs(retry_after_secs))
    .into_response()
}

/// The uniform 503 body returned when a multi-tenant request waited on a
/// namespace incarnation that was retired by eviction. Clients may safely
/// retry: the registry will route the next attempt to the live incarnation.
fn namespace_retired_response() -> Response {
    refusal::Refusal::new(
        "namespace_unavailable",
        "namespace was evicted while waiting for its writer; retry",
    )
    .detail("reason", "evicted")
    .field("applied", false)
    .into_response()
}

#[derive(Serialize)]
struct HealthResponse {
    status: &'static str,
    namespace: String,
    manifest_version: u64,
    epoch: u64,
    /// `"ok"` or `"degraded"`. Degraded means the writer session is
    /// fenced/poisoned and the automatic reopen has not yet succeeded:
    /// reads still work (the published snapshot serves them) but every
    /// write fails, so the probe as a whole reports 503 / not-ready.
    writer: &'static str,
    /// The commit/flush failure keeping the writer degraded, when it is.
    #[serde(skip_serializing_if = "Option::is_none")]
    writer_error: Option<String>,
    /// Last observed live-memtable size in bytes (the un-flushed working
    /// set), published lock-free by the write/flush paths. `None` on the
    /// multi-tenant probe, which has no single gauge.
    #[serde(skip_serializing_if = "Option::is_none")]
    memtable_bytes: Option<usize>,
    /// Process RSS/working-set telemetry. `memory_pressure` becomes true only
    /// when a configured non-zero ceiling has actually been reached.
    memory_resident_bytes: usize,
    memory_max_bytes: usize,
    memory_pressure: bool,
    /// Search index base builds running in this process: activations of
    /// `BUILDING` vector/full-text indexes, background migrations of legacy
    /// full-text bases and other base rebuilds. Empty when none runs. An
    /// orchestrator that stops idle engines should wait while it is not
    /// empty: a stopped full-text base build continues from its last durable
    /// checkpoint on the next open (`NAMIDB_SEARCH_BUILD_CHECKPOINT_SECS`), but
    /// loses the work since that checkpoint, and other builds start over.
    search_builds_in_flight: Vec<SearchBuildHealth>,
    /// The namespace's storage format stamp (3.7; `null` for a manifest
    /// written before stamps existed).
    namespace_storage_format: Option<StorageFormatStamp>,
    /// 3.8: the open-time warm-up (state, phases, bytes, time to ready).
    /// `/v0/health?ready=warm` answers 503 `warming` until it is ready.
    warm: namidb_storage::warm_status::WarmReport,
    /// 3.8: present while the namespace's flushes fail: how many in a row,
    /// since when, and the last error. Absent once a flush lands. The rows
    /// stay readable and durable in the WAL meanwhile; this does not change
    /// `status`.
    #[serde(skip_serializing_if = "Option::is_none")]
    flush: Option<recovery::FlushFailure>,
    /// 3.8: what the namespace's open found among the rows replayed from
    /// its WAL that the current write checks refuse (values an earlier
    /// release acknowledged): which rows and why. They are kept and flushed.
    #[serde(skip_serializing_if = "Option::is_none")]
    stored_values: Option<String>,
}

/// 3.8: `GET /v0/health` query. `?ready=warm` also waits for the
/// namespace's warm-up (503 `warming` until then, bounded by
/// `NAMIDB_READY_MAX_WAIT`); without it the probe answers as before.
#[derive(Debug, Default, Deserialize)]
pub(crate) struct HealthQuery {
    ready: Option<String>,
}

impl HealthQuery {
    pub(crate) fn wants_warm(&self) -> bool {
        self.ready
            .as_deref()
            .is_some_and(|ready| ready.trim().eq_ignore_ascii_case("warm"))
    }
}

/// 3.8: the 503 `warming` of `?ready=warm` while the warm-up holds
/// readiness, `None` once it does not (or when not asked).
pub(crate) fn warming_refusal(
    namespace: &str,
    warm: &namidb_storage::warm_status::WarmStatus,
    wants_warm: bool,
) -> Option<Response> {
    if !wants_warm {
        return None;
    }
    let verdict = warm.readiness();
    if verdict.ready {
        return None;
    }
    let report = warm.report();
    let running: Vec<&str> = report
        .phases
        .iter()
        .filter(|phase| {
            phase.before_ready
                && matches!(
                    phase.state,
                    namidb_storage::warm_status::PhaseState::Pending
                        | namidb_storage::warm_status::PhaseState::Running
                )
        })
        .map(|phase| phase.name)
        .collect();
    let message = format!(
        "namespace `{namespace}` is warming up ({} ms so far; waiting for: {}); retry",
        report.elapsed_ms,
        if running.is_empty() {
            "shared builds".to_string()
        } else {
            running.join(", ")
        }
    );
    let warm_json = serde_json::to_value(&report).unwrap_or(serde_json::Value::Null);
    Some(
        refusal::Refusal::new("warming", message)
            .detail("what", "namespace_warm_up")
            .detail("waiting_for", running)
            .detail("elapsed_ms", report.elapsed_ms)
            .detail("max_wait_ms", report.max_wait_ms)
            .field("status", "warming")
            .field("namespace", namespace)
            .field("warm", warm_json)
            .retry_after(verdict.retry_after)
            .into_response(),
    )
}

/// One entry of [`HealthResponse::search_builds_in_flight`].
#[derive(Serialize)]
struct SearchBuildHealth {
    /// Index names the build serves.
    indexes: Vec<String>,
    /// Percent complete, 0..100.
    percent: f64,
    elapsed_ms: u64,
}

fn search_builds_in_flight() -> Vec<SearchBuildHealth> {
    namidb_storage::search_progress::builds_in_flight_detail()
        .into_iter()
        .map(|build| SearchBuildHealth {
            indexes: build.indexes,
            percent: build.percent,
            elapsed_ms: build.elapsed_ms,
        })
        .collect()
}

/// Build the health payload + status code from the published snapshot and
/// the writer health. Shared by the single- and multi-tenant probes. A
/// degraded writer is a readiness failure (503): the server can still
/// serve reads, but an orchestrator must not treat it as fully healthy
/// while every write is failing.
fn health_response(
    namespace: String,
    manifest: &Manifest,
    writer_health: &WriterHealth,
    memtable_bytes: Option<usize>,
    memory: &memory::MemoryGovernor,
    warm: &namidb_storage::warm_status::WarmStatus,
    wants_warm: bool,
) -> Response {
    let writer_error = writer_health.degraded_reason();
    let writer_degraded = writer_error.is_some();
    // 3.8: not while nothing is running (the guard reclaims and admits).
    let memory_pressure = memory.refusing_for_memory();
    let degraded = writer_degraded || memory_pressure;
    // 3.8: a degraded namespace answers its own 503 first.
    if !degraded {
        if let Some(warming) = warming_refusal(&namespace, warm, wants_warm) {
            return warming;
        }
    }
    let body = HealthResponse {
        status: if degraded { "degraded" } else { "ok" },
        namespace,
        manifest_version: manifest.version,
        epoch: manifest.epoch.as_u64(),
        writer: if writer_degraded { "degraded" } else { "ok" },
        writer_error,
        memtable_bytes,
        memory_resident_bytes: memory.resident_bytes(),
        memory_max_bytes: memory.max_bytes(),
        memory_pressure,
        search_builds_in_flight: search_builds_in_flight(),
        namespace_storage_format: StorageFormatStamp::of(manifest),
        warm: warm.report(),
        flush: writer_health.flush_failure(),
        stored_values: writer_health.stored_values(),
    };
    let code = if degraded {
        StatusCode::SERVICE_UNAVAILABLE
    } else {
        StatusCode::OK
    };
    (code, Json(body)).into_response()
}

/// Liveness: the process is up and its async runtime is responsive. Takes no
/// lock and reads no namespace state, so a long write or compaction (which
/// holds the writer lock) can never make it hang — a container liveness probe
/// stays green while the engine is busy. This is the endpoint a Docker
/// HEALTHCHECK or a Kubernetes livenessProbe should target.
async fn livez() -> impl IntoResponse {
    Json(serde_json::json!({ "status": "ok" }))
}

/// Readiness: report the latest published snapshot's manifest version and
/// epoch WITHOUT taking the writer lock. The snapshot is republished after
/// every commit, so it reflects committed state; a long write or compaction
/// holding the writer lock does not stall the probe. The writer status
/// ([`WriterHealth`]) rides along: a fenced/poisoned writer whose automatic
/// reopen has not yet landed turns the probe 503 so writes are not routed
/// to a server that can only fail them.
async fn health(
    State(state): State<AppState>,
    query: Option<axum::extract::Query<HealthQuery>>,
) -> impl IntoResponse {
    let wants_warm = query.is_some_and(|query| query.wants_warm());
    // 3.6 c-replica: readiness of a replica is its bounded staleness.
    if let Some(link) = &state.replica {
        return replica::health_response(link, &state.memory, &state.warm, wants_warm).await;
    }
    let _ = state.memory.sample();
    let owned = state.snapshot.load();
    let m = &owned.manifest().manifest;
    health_response(
        state.namespace.clone(),
        m,
        &state.writer_health,
        Some(
            state
                .memtable_bytes_gauge
                .load(std::sync::atomic::Ordering::Relaxed),
        ),
        &state.memory,
        &state.warm,
        wants_warm,
    )
}

#[derive(Serialize)]
struct VersionResponse {
    version: &'static str,
    build_target: &'static str,
    /// The storage format stamp of the namespace this server serves, from
    /// its latest published manifest (3.7). Absent on the multi-tenant
    /// server, which serves many (each namespace's `/v0/health` carries its
    /// own), and `null` for a manifest written before stamps existed (3.3.1
    /// and older).
    #[serde(skip_serializing_if = "Option::is_none")]
    namespace_storage_format: Option<Option<StorageFormatStamp>>,
    /// The newest storage format this build reads and writes (3.7). A
    /// namespace whose stamp needs a newer reader is refused with 409.
    build_newest_storage_format: u32,
    /// The format a node SST this process writes now raises a namespace to
    /// (3.7): the key-column format (4) with `NAMIDB_NODE_KEY_COLUMNS` on,
    /// the base format (2) with it off.
    build_writes_storage_format: u32,
    /// The stamp this build gives a namespace that uses no feature format
    /// (3.7; the 3.6 `storage_format` field under a name that says so).
    build_base_storage_format: u32,
    /// Deprecated alias of `build_base_storage_format`, kept for older
    /// clients: a build constant, not the namespace's format.
    storage_format: u32,
    /// Deprecated alias of `build_newest_storage_format`.
    newest_storage_format: u32,
    /// 3.8: where this process acknowledges write commits
    /// (`NAMIDB_COMMIT_ACK`): `pointer` (two round trips) or `body` (one;
    /// namespaces it writes are stamped storage format 5).
    build_commit_ack: &'static str,
}

/// A namespace's storage format stamp (`namidb_storage::StorageFormat`), as
/// `/v0/version` and `/v0/health` report it.
#[derive(Serialize)]
pub(crate) struct StorageFormatStamp {
    /// Format the writer of the latest manifest wrote with.
    version: u32,
    /// Oldest format a reader must support to read the namespace.
    min_reader_version: u32,
    /// Oldest format a writer must support to commit on top of it.
    min_writer_version: u32,
    /// Release that committed the latest manifest.
    written_by: String,
}

impl StorageFormatStamp {
    pub(crate) fn of(manifest: &Manifest) -> Option<Self> {
        manifest.storage_format.as_ref().map(|stamp| Self {
            version: stamp.version,
            min_reader_version: stamp.min_reader_version,
            min_writer_version: stamp.min_writer_version,
            written_by: stamp.written_by.clone(),
        })
    }
}

fn version_response(namespace: Option<&Manifest>) -> VersionResponse {
    let base = namidb_storage::STORAGE_FORMAT_VERSION;
    let newest = namidb_storage::format::NEWEST_STORAGE_FORMAT_VERSION;
    VersionResponse {
        version: env!("CARGO_PKG_VERSION"),
        build_target: env!("CARGO_PKG_NAME"),
        namespace_storage_format: namespace.map(StorageFormatStamp::of),
        build_newest_storage_format: newest,
        build_writes_storage_format: namidb_storage::format::node_sst_write_format(),
        build_base_storage_format: base,
        storage_format: base,
        newest_storage_format: newest,
        build_commit_ack: namidb_storage::commit_ack::commit_ack().as_str(),
    }
}

async fn version(State(state): State<AppState>) -> impl IntoResponse {
    let owned = state.snapshot.load();
    Json(version_response(Some(&owned.manifest().manifest)))
}

/// `/v0/version` of the multi-tenant server: the build's formats only.
async fn version_multi() -> impl IntoResponse {
    Json(version_response(None))
}

/// Prometheus scrape endpoint. Renders the process query metrics in the text
/// exposition format. Unauthenticated, like the health probes, so a scraper
/// needs no bearer token.
async fn metrics_handler(State(state): State<AppState>) -> impl IntoResponse {
    let _ = state.memory.sample();
    let mut text = state.metrics.render_with_memory(&state.memory);
    metrics::render_warm_state(&mut text, &[state.warm.report()]);
    (
        [(
            axum::http::header::CONTENT_TYPE,
            HeaderValue::from_static("text/plain; version=0.0.4; charset=utf-8"),
        )],
        text,
    )
}

/// One statement of a `/v0/cypher` request (built by
/// [`multi_statement::CypherEnvelope::split`]).
struct CypherRequest {
    query: String,
    /// Shared, not copied: every statement of a list that uses the
    /// top-level `params` points at the same parsed tree (3.6: a
    /// deep copy per statement let one small request ask for statements x
    /// params bytes at once).
    /// 3.6: number arrays parsed flat ([`json_params`]).
    params: Arc<json_params::ParamMap>,
    /// Per-request statement timeout in milliseconds (3.6): lowers the
    /// server's read/write timeout, or raises it up to
    /// `NAMIDB_QUERY_TIMEOUT_MAX` / `NAMIDB_WRITE_TIMEOUT_MAX`. Absent or `0`
    /// = the server's.
    timeout_ms: Option<u64>,
    /// 3.8: `"stats": true` on a single read statement adds the
    /// [`STATEMENT_STATS_HEADER`] response header.
    stats: bool,
}

/// Response header with a read statement's CPU time and waits, in
/// microseconds (`cpu_us=..; workspace_wait_us=..; store_wait_us=..;
/// object_gate_wait_us=..`), when the request asked with `"stats": true`.
pub const STATEMENT_STATS_HEADER: &str = "namidb-statement-stats";

#[derive(Serialize)]
struct CypherResponse {
    columns: Vec<String>,
    rows: Vec<serde_json::Map<String, serde_json::Value>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    write_outcome: Option<WriteSummary>,
}

#[derive(Serialize)]
struct WriteSummary {
    nodes_created: u64,
    edges_created: u64,
    nodes_deleted: u64,
    edges_deleted: u64,
    properties_set: u64,
}

impl From<&WriteOutcome> for WriteSummary {
    fn from(o: &WriteOutcome) -> Self {
        Self {
            nodes_created: o.nodes_created,
            edges_created: o.edges_created,
            nodes_deleted: o.nodes_deleted,
            edges_deleted: o.edges_deleted,
            properties_set: o.properties_set,
        }
    }
}

/// One executed query, classified for metrics: read vs write (`None` if it
/// failed before planning), whether it succeeded, the wall-clock it took
/// (measured up to the end of execution, excluding any write-stall sleep), and
/// the HTTP response to return.
struct ObservedQuery {
    kind: Option<QueryKind>,
    ok: bool,
    elapsed: Duration,
    response: Response,
}

fn memory_pressure_observation(
    started: std::time::Instant,
    pressure: memory::MemoryPressure,
) -> ObservedQuery {
    ObservedQuery {
        kind: None,
        ok: false,
        elapsed: started.elapsed(),
        // Same machine-readable fields as a running query stopped by the
        // memory budget's pressure scopes (#203), so clients handle both
        // with one rule.
        response: memory_pressure_refusal(pressure).into_response(),
    }
}

/// 3.8: below this much projected headroom, "split the request" is no
/// advice (the request is not what is large).
const SPLIT_ADVICE_MIN_HEADROOM: u64 = 1024 * 1024;

/// The `memory_pressure` refusal of a statement refused at admission (both
/// protocols), with a `Retry-After` from the average statement time.
pub(crate) fn memory_pressure_refusal(pressure: memory::MemoryPressure) -> refusal::Refusal {
    let projected = pressure
        .resident_bytes
        .saturating_add(pressure.requested_headroom_bytes);
    let error = if pressure.requested_headroom_bytes == 0 {
        // 3.8: say which measure reached its limit.
        match pressure.basis {
            memory::PressureBasis::InUse => format!(
                "process memory pressure: memory in use {} bytes (resident {}) reached \
                 configured maximum {} bytes; reconstructible caches were reclaimed, retry \
                 after memory falls",
                pressure.resident_bytes, pressure.rss_bytes, pressure.max_bytes
            ),
            memory::PressureBasis::RssBackstop => format!(
                "process memory pressure: resident {} bytes stayed at or above {}% of \
                 configured maximum {} bytes after the allocator returned its free memory; \
                 retry after memory falls",
                pressure.rss_bytes,
                memory::BACKSTOP_PERCENT,
                pressure.max_bytes
            ),
            memory::PressureBasis::Rss => format!(
                "process memory pressure: resident {} bytes reached configured maximum {} \
                 bytes; reconstructible caches were reclaimed, retry after memory falls",
                pressure.resident_bytes, pressure.max_bytes
            ),
        }
    } else {
        let advice = if (pressure.requested_headroom_bytes as u64) >= SPLIT_ADVICE_MIN_HEADROOM {
            "split the request or retry after memory falls"
        } else {
            "retry after memory falls"
        };
        format!(
            "process memory pressure: resident {} bytes plus {} bytes of projected request \
             headroom would reach {} bytes, at or above configured maximum {} bytes; {advice}",
            pressure.resident_bytes,
            pressure.requested_headroom_bytes,
            projected,
            pressure.max_bytes
        )
    };
    refusal::Refusal::new("memory_pressure", error)
        .detail("reason", "process_ceiling")
        .detail("basis", pressure.basis.as_str())
        .detail("rss_bytes", pressure.rss_bytes as u64)
        .detail("resident_bytes", pressure.resident_bytes as u64)
        .detail("max_bytes", pressure.max_bytes as u64)
        .detail(
            "requested_headroom_bytes",
            pressure.requested_headroom_bytes as u64,
        )
        .retry_after(refusal::memory_retry_after())
}

fn namespace_retired_observation(started: std::time::Instant) -> ObservedQuery {
    ObservedQuery {
        kind: Some(QueryKind::Write),
        ok: false,
        elapsed: started.elapsed(),
        response: namespace_retired_response(),
    }
}

// ───────────────────── CREATE VECTOR INDEX (DDL) ──────────────────────
//
// `CREATE VECTOR INDEX` is schema DDL — neither a read nor a row write — so
// the server intercepts it after parsing and before planning (it never
// becomes a `LogicalPlan`). The whole path is feature-gated: with
// `vector-index` off the intercept is compiled out and the DDL reaches the
// lowerer, which rejects it (HTTP 400 / Bolt NotSupported). On, it calls
// `WriterSession::register_vector_index` (a metadata-only manifest commit)
// and republishes the snapshot so the next query plans against the new
// catalog. The compaction build hook materializes the `.vg` graph lazily.

#[cfg(feature = "vector-index")]
fn vector_index_descriptor_from(
    cvi: &namidb_query::parser::ast::CreateVectorIndexClause,
) -> namidb_storage::manifest::VectorIndexDescriptor {
    use namidb_query::parser::ast::{VectorMetric as M, VectorQuantization as Q};
    let metric = match cvi.metric {
        M::Cosine => namidb_storage::manifest::VectorMetric::Cosine,
        M::Dot => namidb_storage::manifest::VectorMetric::Dot,
        M::Euclidean => namidb_storage::manifest::VectorMetric::Euclidean,
    };
    let quantization = match cvi.quantization {
        Q::None => namidb_storage::manifest::VectorQuantization::None,
        Q::Int8 => namidb_storage::manifest::VectorQuantization::Int8,
    };
    // Vamana build defaults mirror `namidb_ann::BuildParams::default()`
    // (R=64, L_build=128, α=1.2); the user's `WITH {…}` overrides win.
    namidb_storage::manifest::VectorIndexDescriptor {
        name: cvi.name.name.clone(),
        label: cvi.label.name.clone(),
        property: cvi.property.name.clone(),
        dim: cvi.dim,
        metric,
        r: cvi.r.unwrap_or(64),
        l_build: cvi.l_build.unwrap_or(128),
        alpha: cvi.alpha.unwrap_or(1.2),
        quantization,
    }
}

/// `NAMIDB_INDEX_DDL_FLUSH_FIRST` (default on): a `CREATE FULLTEXT INDEX` /
/// `CREATE VECTOR INDEX` that creates an index flushes the memtable before it
/// commits (3.8).
#[cfg(any(feature = "vector-index", feature = "text-index"))]
const INDEX_DDL_FLUSH_FIRST_ENV: &str = "NAMIDB_INDEX_DDL_FLUSH_FIRST";
/// `NAMIDB_INDEX_DDL_FLUSH_MAX_BYTES` (default 128 MiB): a memtable larger
/// than this is not flushed by the DDL; the periodic flush takes it as in
/// 3.7. The flush runs without the writer,
/// so the bound no longer limits how long writes wait: it bounds how long
/// the DDL statement itself takes, well below the memtable stall bound.
#[cfg(any(feature = "vector-index", feature = "text-index"))]
const INDEX_DDL_FLUSH_MAX_BYTES_ENV: &str = "NAMIDB_INDEX_DDL_FLUSH_MAX_BYTES";
#[cfg(any(feature = "vector-index", feature = "text-index"))]
const DEFAULT_INDEX_DDL_FLUSH_MAX_BYTES: usize = 128 * 1024 * 1024;

/// What the flush before a search index DDL did, for the log line of the DDL.
#[cfg(any(feature = "vector-index", feature = "text-index"))]
#[derive(Debug, Default, Clone, Copy)]
struct SearchDdlFlush {
    flushed_bytes: usize,
    flush_ms: u64,
    skipped_bytes: usize,
}

/// A flush built for a search index DDL that creates an index (3.8),
/// ready to install under the DDL's own writer lock. See
/// [`begin_flush_before_search_index_ddl`].
#[cfg(any(feature = "vector-index", feature = "text-index"))]
#[derive(Debug, Default)]
pub(crate) struct SearchDdlPreflush {
    built: Option<namidb_storage::BuiltBackgroundFlush>,
    bytes: usize,
    skipped_bytes: usize,
    started: Option<std::time::Instant>,
    /// The namespace's flush build slot, held until the install.
    _slot: Option<tokio::sync::OwnedMutexGuard<()>>,
}

/// The flush build slot ([`CompactionScheduler::flush_build_slot`]) for a
/// search index DDL, taken before its writer lock: it waits for a periodic
/// flush in flight to install, so the two never build the same memtable
/// . Taken only when the published snapshot says the DDL
/// creates an index and the flush is on, so an `IF NOT EXISTS` no-op never
/// waits for a flush. Without the slot the DDL does not flush.
#[cfg(any(feature = "vector-index", feature = "text-index"))]
pub(crate) async fn search_ddl_flush_slot(
    scheduler: &CompactionScheduler,
    may_create: bool,
) -> Option<tokio::sync::OwnedMutexGuard<()>> {
    if !may_create || !env_flag_on(INDEX_DDL_FLUSH_FIRST_ENV) {
        return None;
    }
    Some(scheduler.flush_build_slot().await)
}

/// Before a search index DDL that creates an index commits (3.8): flush
/// the memtable so that every existing row is in a Nodes SST. The index's
/// Building generation then starts at once over a complete corpus and the
/// base build covers every row; in 3.7 the first flush after the DDL built
/// a full-text or vector delta of every unflushed row (about a minute for
/// 200,000 passages), which the base then replaced. Best effort: a failed,
/// superseded or skipped flush leaves the 3.7 behaviour.
///
/// The flush runs WITHOUT the writer:
/// it takes the caller's guard only to cut the off-lock flush
/// ([`WriterSession::begin_background_flush`]), drops it, and builds the
/// SSTs and the search deltas of the indexes that already exist with no lock
/// held, the way the periodic flush does. Writes keep committing meanwhile.
/// The caller installs the result under the DDL's own lock
/// ([`install_flush_before_search_index_ddl`]); rows written after the cut
/// stay in the memtable and reach the new index through its next flush, as
/// in 3.7. The caller holds the namespace's flush build slot
/// ([`search_ddl_flush_slot`]), so no periodic flush builds the same rows
/// beside it; a flush under the writer lock that commits meanwhile (an
/// admin flush) supersedes it through the flush lineage, and the DDL goes on.
#[cfg(any(feature = "vector-index", feature = "text-index"))]
pub(crate) async fn begin_flush_before_search_index_ddl(
    mut guard: tokio::sync::MutexGuard<'_, WriterSession>,
    creates: bool,
    slot: Option<tokio::sync::OwnedMutexGuard<()>>,
) -> SearchDdlPreflush {
    let mut outcome = SearchDdlPreflush::default();
    let bytes = guard.memtable_bytes();
    if !creates || bytes == 0 || slot.is_none() || !env_flag_on(INDEX_DDL_FLUSH_FIRST_ENV) {
        return outcome;
    }
    outcome._slot = slot;
    let max = std::env::var(INDEX_DDL_FLUSH_MAX_BYTES_ENV)
        .ok()
        .and_then(|value| value.trim().parse::<usize>().ok())
        .unwrap_or(DEFAULT_INDEX_DDL_FLUSH_MAX_BYTES);
    if bytes > max {
        outcome.skipped_bytes = bytes;
        return outcome;
    }
    let started = std::time::Instant::now();
    let ticket = match guard.begin_background_flush().await {
        Ok(Some(ticket)) => ticket,
        Ok(None) => return outcome,
        Err(error) => {
            tracing::warn!(%error, "flush before the search index DDL failed; the DDL goes on");
            return outcome;
        }
    };
    drop(guard);
    match ticket.build().await {
        Ok(built) => {
            outcome.built = Some(built);
            outcome.bytes = bytes;
            outcome.started = Some(started);
        }
        Err(error) => {
            // Nothing changed: the rows are still in the memtable and WAL.
            tracing::warn!(%error, "flush before the search index DDL failed; the DDL goes on");
        }
    }
    outcome
}

/// Install, under the DDL's writer lock, the flush
/// [`begin_flush_before_search_index_ddl`] built. A superseded flush (a
/// compaction, a periodic flush or other DDL committed meanwhile) changes
/// nothing; its uploads are left for the sweep. A failure that leaves the
/// session fenced or poisoned is returned, so the DDL answers it and the
/// caller recovers the writer; any other failure is logged and the DDL goes
/// on, as before.
#[cfg(any(feature = "vector-index", feature = "text-index"))]
async fn install_flush_before_search_index_ddl(
    writer: &mut WriterSession,
    preflush: SearchDdlPreflush,
) -> Result<SearchDdlFlush, namidb_storage::Error> {
    let mut outcome = SearchDdlFlush {
        skipped_bytes: preflush.skipped_bytes,
        ..SearchDdlFlush::default()
    };
    let Some(built) = preflush.built else {
        return Ok(outcome);
    };
    match writer.install_background_flush(built).await {
        Ok(namidb_storage::BackgroundFlushInstall::Installed(_)) => {
            outcome.flushed_bytes = preflush.bytes;
            outcome.flush_ms = preflush
                .started
                .map(|started| u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX))
                .unwrap_or_default();
        }
        Ok(namidb_storage::BackgroundFlushInstall::Superseded) => {
            tracing::info!("flush before the search index DDL was superseded; the DDL goes on");
        }
        Err(error) => {
            if error.requires_writer_reopen() || writer.is_poisoned() {
                return Err(error);
            }
            tracing::warn!(%error, "flush before the search index DDL failed; the DDL goes on");
        }
    }
    Ok(outcome)
}

/// Whether `CREATE VECTOR INDEX` `cvi` would create an index (not an
/// `IF NOT EXISTS` no-op or a duplicate).
#[cfg(feature = "vector-index")]
fn vector_index_ddl_creates(
    manifest: &namidb_storage::manifest::Manifest,
    cvi: &namidb_query::parser::ast::CreateVectorIndexClause,
) -> bool {
    let desc = vector_index_descriptor_from(cvi);
    !manifest.vector_indexes.iter().any(|existing| {
        existing.name == desc.name || existing.matches(&desc.label, &desc.property, desc.metric)
    })
}

/// Whether `CREATE FULLTEXT INDEX` `cfi` would create an index.
#[cfg(feature = "text-index")]
fn text_index_ddl_creates(
    manifest: &namidb_storage::manifest::Manifest,
    cfi: &namidb_query::parser::ast::CreateFulltextIndexClause,
) -> bool {
    let desc = text_index_descriptor_from(cfi);
    !manifest.text_indexes.iter().any(|existing| {
        existing.name == desc.name || existing.matches(&desc.label, &desc.properties)
    })
}

/// After a search index DDL committed (3.8): start the Building
/// generation of every index created over existing nodes now, instead of at
/// the next flush tick, when the memtable is empty (no flush would start it
/// otherwise). Best effort, like [`begin_flush_before_search_index_ddl`].
#[cfg(any(feature = "vector-index", feature = "text-index"))]
async fn start_search_generations_after_ddl(writer: &mut WriterSession) {
    if writer.memtable_bytes() != 0 {
        return;
    }
    if let Err(error) = writer.start_idle_search_generations().await {
        tracing::warn!(%error, "starting the new search index generation failed; the next flush starts it");
    }
}

#[cfg(any(feature = "vector-index", feature = "text-index"))]
/// `0`, `false`, `off` or `no` turn a default-on flag off.
fn env_flag_on(name: &str) -> bool {
    !matches!(
        std::env::var(name)
            .map(|value| value.trim().to_ascii_lowercase())
            .as_deref(),
        Ok("0" | "false" | "off" | "no")
    )
}

/// Build the descriptor, commit it via the writer (metadata-only), and
/// republish the snapshot so subsequent reads see the new index. Shared by
/// the HTTP and Bolt DDL paths.
#[cfg(feature = "vector-index")]
async fn apply_create_vector_index(
    writer: &mut WriterSession,
    snapshot: &SnapshotCell,
    cvi: &namidb_query::parser::ast::CreateVectorIndexClause,
    preflush: SearchDdlPreflush,
) -> Result<u64, namidb_storage::Error> {
    let desc = vector_index_descriptor_from(cvi);
    let creates = vector_index_ddl_creates(&writer.snapshot().manifest().manifest, cvi);
    let flush = install_flush_before_search_index_ddl(writer, preflush).await?;
    let version = writer
        .register_vector_index(desc, cvi.if_not_exists)
        .await?;
    if creates {
        start_search_generations_after_ddl(writer).await;
        log_search_ddl(&cvi.name.name, flush);
    }
    // Refresh the published snapshot (catalog_for rebuilds on version bump).
    snapshot.store(writer.owned_snapshot());
    Ok(version)
}

#[cfg(any(feature = "vector-index", feature = "text-index"))]
fn log_search_ddl(index: &str, flush: SearchDdlFlush) {
    tracing::info!(
        index,
        flushed_bytes = flush.flushed_bytes,
        flush_ms = flush.flush_ms,
        unflushed_bytes_left = flush.skipped_bytes,
        "search index created; its base build is scheduled now"
    );
}

/// HTTP shape for a `CREATE VECTOR INDEX`: classify (write), gate on role,
/// run the DDL, return an empty `CypherResponse` on success. Shared by the
/// single- and multi-tenant paths, which pass their own writer/snapshot.
#[cfg(feature = "vector-index")]
// The DDL params are all distinct (session, publish cell, health, authz,
// clause, principal, clock); bundling them would not aid readability.
#[allow(clippy::too_many_arguments)]
async fn run_create_vector_index(
    writer: &Arc<tokio::sync::Mutex<WriterSession>>,
    snapshot: &Arc<SnapshotCell>,
    writer_health: &Arc<WriterHealth>,
    namespace: &str,
    namespace_state: Option<&NamespaceState>,
    authz: &Arc<dyn authz::AuthzHook>,
    compaction_scheduler: &Arc<CompactionScheduler>,
    metrics: &Arc<metrics::Metrics>,
    cvi: &namidb_query::parser::ast::CreateVectorIndexClause,
    principal: &Principal,
    started: std::time::Instant,
) -> ObservedQuery {
    // DDL mutates durable schema state, so a read-only token may not run it.
    if !principal.allows_write() {
        return ObservedQuery {
            kind: Some(QueryKind::Write),
            ok: false,
            elapsed: started.elapsed(),
            response: (
                StatusCode::FORBIDDEN,
                Json(ErrorBody {
                    error: "this token is read-only; schema commands are forbidden".into(),
                }),
            )
                .into_response(),
        };
    }
    // Authorization hook: DDL is the most-privileged op, so it must consult the
    // policy too (it is intercepted pre-plan, so via check_schema). NoOp allows.
    let op = authz::SchemaOp::CreateVectorIndex {
        name: &cvi.name.name,
        label: &cvi.label.name,
        property: &cvi.property.name,
    };
    if let Err(denied) = authz.check_schema(principal, namespace, op).await {
        return ObservedQuery {
            kind: None,
            ok: false,
            elapsed: started.elapsed(),
            response: (
                StatusCode::FORBIDDEN,
                Json(ErrorBody {
                    error: denied.to_string(),
                }),
            )
                .into_response(),
        };
    }
    if let Some(rejection) = write_intake_rejection(writer_health) {
        return ObservedQuery {
            kind: None,
            ok: false,
            elapsed: started.elapsed(),
            response: rejection,
        };
    }
    // The flush before the DDL runs without the writer,
    // one off-lock flush build of the namespace at a time.
    let may_create = vector_index_ddl_creates(&snapshot.load().arc().manifest().manifest, cvi);
    let slot = search_ddl_flush_slot(compaction_scheduler, may_create).await;
    let w = writer.lock().await;
    if namespace_state.is_some_and(|ns| ns.is_retired()) {
        drop(w);
        return namespace_retired_observation(started);
    }
    let creates = vector_index_ddl_creates(&w.snapshot().manifest().manifest, cvi);
    let preflush = begin_flush_before_search_index_ddl(w, creates, slot).await;
    let mut w = writer.lock().await;
    if namespace_state.is_some_and(|ns| ns.is_retired()) {
        drop(w);
        return namespace_retired_observation(started);
    }
    let result = apply_create_vector_index(&mut w, snapshot, cvi, preflush).await;
    if let Err(e) = &result {
        // A fenced/poisoned session would fail every later write; reopen it
        // in place under the lock we already hold (no-op for user errors
        // like a duplicate index name).
        if !namespace_state.is_some_and(NamespaceState::is_retired) {
            recovery::recover_writer_if_needed(&mut w, snapshot, writer_health, namespace, e).await;
        }
    }
    drop(w);
    if result.is_ok() {
        // 3.8: the new index's base build is scheduled now, not at the
        // next maintenance tick or flush.
        maintenance::schedule_new_search_index_build(
            compaction_scheduler,
            writer,
            snapshot,
            writer_health,
            namespace,
            metrics,
            namespace_state,
        );
    }
    let elapsed = started.elapsed();
    match result {
        Ok(_) => ObservedQuery {
            kind: Some(QueryKind::Write),
            ok: true,
            elapsed,
            response: Json(CypherResponse {
                columns: vec![],
                rows: vec![],
                write_outcome: None,
            })
            .into_response(),
        },
        Err(e) => {
            // A duplicate name/target is a user error (400); a fence or lost
            // CAS is a server-side condition (503).
            let status = match &e {
                namidb_storage::Error::Precondition(_) | namidb_storage::Error::Invariant(_) => {
                    StatusCode::BAD_REQUEST
                }
                _ => StatusCode::SERVICE_UNAVAILABLE,
            };
            ObservedQuery {
                kind: Some(QueryKind::Write),
                ok: false,
                elapsed,
                response: (
                    status,
                    Json(ErrorBody {
                        error: e.to_string(),
                    }),
                )
                    .into_response(),
            }
        }
    }
}

#[cfg(feature = "text-index")]
fn text_index_descriptor_from(
    cfi: &namidb_query::parser::ast::CreateFulltextIndexClause,
) -> namidb_storage::manifest::TextIndexDescriptor {
    namidb_storage::manifest::TextIndexDescriptor::with_analyzer(
        cfi.name.name.clone(),
        cfi.label.name.clone(),
        cfi.properties.iter().map(|p| p.name.clone()).collect(),
        cfi.analyzer.unwrap_or_default(),
    )
}

/// Register a full-text index (metadata-only) and republish the snapshot.
/// Shared by the HTTP and Bolt DDL paths. The compaction build hook materializes
/// the `.ft` body lazily.
#[cfg(feature = "text-index")]
async fn apply_create_fulltext_index(
    writer: &mut WriterSession,
    snapshot: &SnapshotCell,
    cfi: &namidb_query::parser::ast::CreateFulltextIndexClause,
    preflush: SearchDdlPreflush,
) -> Result<u64, namidb_storage::Error> {
    let desc = text_index_descriptor_from(cfi);
    let creates = text_index_ddl_creates(&writer.snapshot().manifest().manifest, cfi);
    let flush = install_flush_before_search_index_ddl(writer, preflush).await?;
    let version = writer.register_text_index(desc, cfi.if_not_exists).await?;
    if creates {
        start_search_generations_after_ddl(writer).await;
        log_search_ddl(&cfi.name.name, flush);
    }
    snapshot.store(writer.owned_snapshot());
    Ok(version)
}

/// HTTP shape for a `CREATE FULLTEXT INDEX`: gate on role + authz, run the DDL,
/// return an empty `CypherResponse` on success. Mirrors `run_create_vector_index`.
#[cfg(feature = "text-index")]
// The DDL params are all distinct (session, publish cell, health, authz,
// clause, principal, clock); bundling them would not aid readability.
#[allow(clippy::too_many_arguments)]
async fn run_create_fulltext_index(
    writer: &Arc<tokio::sync::Mutex<WriterSession>>,
    snapshot: &Arc<SnapshotCell>,
    writer_health: &Arc<WriterHealth>,
    namespace: &str,
    namespace_state: Option<&NamespaceState>,
    authz: &Arc<dyn authz::AuthzHook>,
    compaction_scheduler: &Arc<CompactionScheduler>,
    metrics: &Arc<metrics::Metrics>,
    cfi: &namidb_query::parser::ast::CreateFulltextIndexClause,
    principal: &Principal,
    started: std::time::Instant,
) -> ObservedQuery {
    if !principal.allows_write() {
        return ObservedQuery {
            kind: Some(QueryKind::Write),
            ok: false,
            elapsed: started.elapsed(),
            response: (
                StatusCode::FORBIDDEN,
                Json(ErrorBody {
                    error: "this token is read-only; schema commands are forbidden".into(),
                }),
            )
                .into_response(),
        };
    }
    let props: Vec<String> = cfi.properties.iter().map(|p| p.name.clone()).collect();
    let op = authz::SchemaOp::CreateFulltextIndex {
        name: &cfi.name.name,
        label: &cfi.label.name,
        properties: &props,
    };
    if let Err(denied) = authz.check_schema(principal, namespace, op).await {
        return ObservedQuery {
            kind: None,
            ok: false,
            elapsed: started.elapsed(),
            response: (
                StatusCode::FORBIDDEN,
                Json(ErrorBody {
                    error: denied.to_string(),
                }),
            )
                .into_response(),
        };
    }
    if let Some(rejection) = write_intake_rejection(writer_health) {
        return ObservedQuery {
            kind: None,
            ok: false,
            elapsed: started.elapsed(),
            response: rejection,
        };
    }
    // The flush before the DDL runs without the writer,
    // one off-lock flush build of the namespace at a time.
    let may_create = text_index_ddl_creates(&snapshot.load().arc().manifest().manifest, cfi);
    let slot = search_ddl_flush_slot(compaction_scheduler, may_create).await;
    let w = writer.lock().await;
    if namespace_state.is_some_and(|ns| ns.is_retired()) {
        drop(w);
        return namespace_retired_observation(started);
    }
    let creates = text_index_ddl_creates(&w.snapshot().manifest().manifest, cfi);
    let preflush = begin_flush_before_search_index_ddl(w, creates, slot).await;
    let mut w = writer.lock().await;
    if namespace_state.is_some_and(|ns| ns.is_retired()) {
        drop(w);
        return namespace_retired_observation(started);
    }
    let result = apply_create_fulltext_index(&mut w, snapshot, cfi, preflush).await;
    if let Err(e) = &result {
        // A fenced/poisoned session would fail every later write; reopen it
        // in place under the lock we already hold (no-op for user errors
        // like a duplicate index name).
        if !namespace_state.is_some_and(NamespaceState::is_retired) {
            recovery::recover_writer_if_needed(&mut w, snapshot, writer_health, namespace, e).await;
        }
    }
    drop(w);
    if result.is_ok() {
        // 3.8: the new index's base build is scheduled now, not at the
        // next maintenance tick or flush.
        maintenance::schedule_new_search_index_build(
            compaction_scheduler,
            writer,
            snapshot,
            writer_health,
            namespace,
            metrics,
            namespace_state,
        );
    }
    let elapsed = started.elapsed();
    match result {
        Ok(_) => ObservedQuery {
            kind: Some(QueryKind::Write),
            ok: true,
            elapsed,
            response: Json(CypherResponse {
                columns: vec![],
                rows: vec![],
                write_outcome: None,
            })
            .into_response(),
        },
        Err(e) => {
            let status = match &e {
                namidb_storage::Error::Precondition(_) | namidb_storage::Error::Invariant(_) => {
                    StatusCode::BAD_REQUEST
                }
                _ => StatusCode::SERVICE_UNAVAILABLE,
            };
            ObservedQuery {
                kind: Some(QueryKind::Write),
                ok: false,
                elapsed,
                response: (
                    status,
                    Json(ErrorBody {
                        error: e.to_string(),
                    }),
                )
                    .into_response(),
            }
        }
    }
}

/// Drop a vector index (metadata-only: descriptor + `.vg` SST refs in one
/// commit) and republish the snapshot. Shared by the HTTP and Bolt DDL paths.
#[cfg(feature = "vector-index")]
async fn apply_drop_vector_index(
    writer: &mut WriterSession,
    snapshot: &SnapshotCell,
    dvi: &namidb_query::parser::ast::DropVectorIndexClause,
) -> Result<u64, namidb_storage::Error> {
    let version = writer
        .drop_vector_index(&dvi.name.name, dvi.if_exists)
        .await?;
    snapshot.store(writer.owned_snapshot());
    Ok(version)
}

/// HTTP shape for a `DROP VECTOR INDEX`: gate on role + authz, run the DDL,
/// return an empty `CypherResponse` on success. Mirrors
/// `run_create_vector_index` (same authz treatment as CREATE).
#[cfg(feature = "vector-index")]
// The DDL params are all distinct (session, publish cell, health, authz,
// clause, principal, clock); bundling them would not aid readability.
#[allow(clippy::too_many_arguments)]
async fn run_drop_vector_index(
    writer: &Arc<tokio::sync::Mutex<WriterSession>>,
    snapshot: &Arc<SnapshotCell>,
    writer_health: &Arc<WriterHealth>,
    namespace: &str,
    namespace_state: Option<&NamespaceState>,
    authz: &Arc<dyn authz::AuthzHook>,
    dvi: &namidb_query::parser::ast::DropVectorIndexClause,
    principal: &Principal,
    started: std::time::Instant,
) -> ObservedQuery {
    if !principal.allows_write() {
        return ObservedQuery {
            kind: Some(QueryKind::Write),
            ok: false,
            elapsed: started.elapsed(),
            response: (
                StatusCode::FORBIDDEN,
                Json(ErrorBody {
                    error: "this token is read-only; schema commands are forbidden".into(),
                }),
            )
                .into_response(),
        };
    }
    let op = authz::SchemaOp::DropVectorIndex {
        name: &dvi.name.name,
    };
    if let Err(denied) = authz.check_schema(principal, namespace, op).await {
        return ObservedQuery {
            kind: None,
            ok: false,
            elapsed: started.elapsed(),
            response: (
                StatusCode::FORBIDDEN,
                Json(ErrorBody {
                    error: denied.to_string(),
                }),
            )
                .into_response(),
        };
    }
    if let Some(rejection) = write_intake_rejection(writer_health) {
        return ObservedQuery {
            kind: None,
            ok: false,
            elapsed: started.elapsed(),
            response: rejection,
        };
    }
    let mut w = writer.lock().await;
    if namespace_state.is_some_and(NamespaceState::is_retired) {
        drop(w);
        return namespace_retired_observation(started);
    }
    let result = apply_drop_vector_index(&mut w, snapshot, dvi).await;
    if let Err(e) = &result {
        // A fenced/poisoned session would fail every later write; reopen it
        // in place under the lock we already hold (no-op for user errors
        // like a duplicate index name).
        if !namespace_state.is_some_and(NamespaceState::is_retired) {
            recovery::recover_writer_if_needed(&mut w, snapshot, writer_health, namespace, e).await;
        }
    }
    drop(w);
    let elapsed = started.elapsed();
    match result {
        Ok(_) => ObservedQuery {
            kind: Some(QueryKind::Write),
            ok: true,
            elapsed,
            response: Json(CypherResponse {
                columns: vec![],
                rows: vec![],
                write_outcome: None,
            })
            .into_response(),
        },
        Err(e) => {
            // A missing index (without IF EXISTS) is a user error (400); a
            // fence or lost CAS is a server-side condition (503).
            let status = match &e {
                namidb_storage::Error::Precondition(_) | namidb_storage::Error::Invariant(_) => {
                    StatusCode::BAD_REQUEST
                }
                _ => StatusCode::SERVICE_UNAVAILABLE,
            };
            ObservedQuery {
                kind: Some(QueryKind::Write),
                ok: false,
                elapsed,
                response: (
                    status,
                    Json(ErrorBody {
                        error: e.to_string(),
                    }),
                )
                    .into_response(),
            }
        }
    }
}

/// Drop a full-text index (metadata-only: descriptor + `.ft` SST refs in one
/// commit) and republish the snapshot. Shared by the HTTP and Bolt DDL paths.
#[cfg(feature = "text-index")]
async fn apply_drop_fulltext_index(
    writer: &mut WriterSession,
    snapshot: &SnapshotCell,
    dfi: &namidb_query::parser::ast::DropFulltextIndexClause,
) -> Result<u64, namidb_storage::Error> {
    // `DROP INDEX name` also names relationship-property indexes.
    if let Some(version) = writer.drop_relationship_index(&dfi.name.name).await? {
        snapshot.store(writer.owned_snapshot());
        return Ok(version);
    }
    let version = writer
        .drop_text_index(&dfi.name.name, dfi.if_exists)
        .await?;
    snapshot.store(writer.owned_snapshot());
    Ok(version)
}

/// HTTP shape for a `DROP INDEX` / `DROP FULLTEXT INDEX`: gate on role +
/// authz, run the DDL, return an empty `CypherResponse` on success. Mirrors
/// `run_drop_vector_index`.
#[cfg(feature = "text-index")]
// The DDL params are all distinct (session, publish cell, health, authz,
// clause, principal, clock); bundling them would not aid readability.
#[allow(clippy::too_many_arguments)]
async fn run_drop_fulltext_index(
    writer: &Arc<tokio::sync::Mutex<WriterSession>>,
    snapshot: &Arc<SnapshotCell>,
    writer_health: &Arc<WriterHealth>,
    namespace: &str,
    namespace_state: Option<&NamespaceState>,
    authz: &Arc<dyn authz::AuthzHook>,
    dfi: &namidb_query::parser::ast::DropFulltextIndexClause,
    principal: &Principal,
    started: std::time::Instant,
) -> ObservedQuery {
    if !principal.allows_write() {
        return ObservedQuery {
            kind: Some(QueryKind::Write),
            ok: false,
            elapsed: started.elapsed(),
            response: (
                StatusCode::FORBIDDEN,
                Json(ErrorBody {
                    error: "this token is read-only; schema commands are forbidden".into(),
                }),
            )
                .into_response(),
        };
    }
    let op = authz::SchemaOp::DropFulltextIndex {
        name: &dfi.name.name,
    };
    if let Err(denied) = authz.check_schema(principal, namespace, op).await {
        return ObservedQuery {
            kind: None,
            ok: false,
            elapsed: started.elapsed(),
            response: (
                StatusCode::FORBIDDEN,
                Json(ErrorBody {
                    error: denied.to_string(),
                }),
            )
                .into_response(),
        };
    }
    if let Some(rejection) = write_intake_rejection(writer_health) {
        return ObservedQuery {
            kind: None,
            ok: false,
            elapsed: started.elapsed(),
            response: rejection,
        };
    }
    let mut w = writer.lock().await;
    if namespace_state.is_some_and(NamespaceState::is_retired) {
        drop(w);
        return namespace_retired_observation(started);
    }
    let result = apply_drop_fulltext_index(&mut w, snapshot, dfi).await;
    if let Err(e) = &result {
        // A fenced/poisoned session would fail every later write; reopen it
        // in place under the lock we already hold (no-op for user errors
        // like a duplicate index name).
        if !namespace_state.is_some_and(NamespaceState::is_retired) {
            recovery::recover_writer_if_needed(&mut w, snapshot, writer_health, namespace, e).await;
        }
    }
    drop(w);
    let elapsed = started.elapsed();
    match result {
        Ok(_) => ObservedQuery {
            kind: Some(QueryKind::Write),
            ok: true,
            elapsed,
            response: Json(CypherResponse {
                columns: vec![],
                rows: vec![],
                write_outcome: None,
            })
            .into_response(),
        },
        Err(e) => {
            let status = match &e {
                namidb_storage::Error::Precondition(_) | namidb_storage::Error::Invariant(_) => {
                    StatusCode::BAD_REQUEST
                }
                _ => StatusCode::SERVICE_UNAVAILABLE,
            };
            ObservedQuery {
                kind: Some(QueryKind::Write),
                ok: false,
                elapsed,
                response: (
                    status,
                    Json(ErrorBody {
                        error: e.to_string(),
                    }),
                )
                    .into_response(),
            }
        }
    }
}

/// `SHOW INDEXES` rows with this process's re-analysis state overlaid on the
/// `analyzerState` of full-text indexes (`MIGRATING`, `MIGRATION_FAILED`,
/// `MIGRATION_OFF`; see `namidb_query::show_indexes_rows_with`).
pub(crate) fn show_indexes_rows_live(
    manifest: &namidb_storage::manifest::Manifest,
    scheduler: &CompactionScheduler,
    namespace: &str,
) -> Vec<namidb_query::Row> {
    #[cfg(feature = "text-index")]
    {
        namidb_query::show_indexes_rows_with(manifest, &|name| {
            manifest
                .text_indexes
                .iter()
                .find(|descriptor| descriptor.name == name)
                .and_then(|descriptor| {
                    maintenance::text_reanalysis_state(scheduler, namespace, descriptor)
                })
        })
    }
    #[cfg(not(feature = "text-index"))]
    {
        let _ = (scheduler, namespace);
        namidb_query::show_indexes_rows(manifest)
    }
}

/// Run an `ALTER FULLTEXT INDEX` (3.8) and republish the snapshot. Shared by
/// the HTTP and Bolt DDL paths. Resolves the options against the analyzer the
/// index serves with now ([`AlterFulltextIndexClause::resolve`]), refuses a
/// change while `NAMIDB_TEXT_REANALYSIS=0` keeps the rebuild from running,
/// and clears this process's failure count for the index so the new rebuild
/// is tried at once.
///
/// [`AlterFulltextIndexClause::resolve`]: namidb_query::parser::ast::AlterFulltextIndexClause::resolve
#[cfg(feature = "text-index")]
async fn apply_alter_fulltext_index(
    writer: &mut WriterSession,
    snapshot: &SnapshotCell,
    namespace: &str,
    afi: &namidb_query::parser::ast::AlterFulltextIndexClause,
) -> Result<(u64, namidb_storage::TextAnalyzerChange), namidb_storage::Error> {
    let name = afi.name.name.as_str();
    let Some(current) = writer
        .current_manifest()
        .text_indexes
        .iter()
        .find(|descriptor| descriptor.name == name)
        .map(|descriptor| descriptor.effective_analyzer())
    else {
        return Err(namidb_storage::Error::precondition(format!(
            "no text index named `{name}` exists"
        )));
    };
    let target = afi
        .resolve(current)
        .map_err(namidb_storage::Error::precondition)?;
    if target != current && !maintenance::text_reanalysis_enabled() {
        return Err(namidb_storage::Error::precondition(format!(
            "full-text re-analysis is disabled on this server ({}=0), and switching index \
             `{name}` from '{}' to '{}' needs it; enable it, or DROP and CREATE the index",
            maintenance::TEXT_REANALYSIS_ENV,
            current.as_str(),
            target.as_str()
        )));
    }
    let (version, change) = writer.alter_text_index_analyzer(name, target).await?;
    if change != namidb_storage::TextAnalyzerChange::Unchanged {
        snapshot.store(writer.owned_snapshot());
    }
    maintenance::reset_text_reanalysis_failures(namespace, name);
    tracing::info!(
        namespace,
        index = name,
        analyzer = target.as_str(),
        stopwords = target.stopwords(),
        change = change.as_str(),
        version,
        "ALTER FULLTEXT INDEX"
    );
    Ok((version, change))
}

/// HTTP shape for an `ALTER FULLTEXT INDEX` (3.8): gate on role + authz, run
/// the DDL, return an empty `CypherResponse` on success, and start the
/// background re-analysis it asked for. Mirrors `run_drop_fulltext_index`.
#[cfg(feature = "text-index")]
// The DDL params are all distinct (session, publish cell, health, authz,
// clause, principal, clock); bundling them would not aid readability.
#[allow(clippy::too_many_arguments)]
async fn run_alter_fulltext_index(
    writer: &Arc<tokio::sync::Mutex<WriterSession>>,
    snapshot: &Arc<SnapshotCell>,
    writer_health: &Arc<WriterHealth>,
    namespace: &str,
    namespace_state: Option<&NamespaceState>,
    authz: &Arc<dyn authz::AuthzHook>,
    compaction_scheduler: &Arc<CompactionScheduler>,
    afi: &namidb_query::parser::ast::AlterFulltextIndexClause,
    principal: &Principal,
    started: std::time::Instant,
) -> ObservedQuery {
    if !principal.allows_write() {
        return ObservedQuery {
            kind: Some(QueryKind::Write),
            ok: false,
            elapsed: started.elapsed(),
            response: (
                StatusCode::FORBIDDEN,
                Json(ErrorBody {
                    error: "this token is read-only; schema commands are forbidden".into(),
                }),
            )
                .into_response(),
        };
    }
    let op = authz::SchemaOp::AlterFulltextIndex {
        name: &afi.name.name,
        analyzer: afi.analyzer.map_or("", |analyzer| analyzer.as_str()),
    };
    if let Err(denied) = authz.check_schema(principal, namespace, op).await {
        return ObservedQuery {
            kind: None,
            ok: false,
            elapsed: started.elapsed(),
            response: (
                StatusCode::FORBIDDEN,
                Json(ErrorBody {
                    error: denied.to_string(),
                }),
            )
                .into_response(),
        };
    }
    if let Some(rejection) = write_intake_rejection(writer_health) {
        return ObservedQuery {
            kind: None,
            ok: false,
            elapsed: started.elapsed(),
            response: rejection,
        };
    }
    let mut w = writer.lock().await;
    if namespace_state.is_some_and(NamespaceState::is_retired) {
        drop(w);
        return namespace_retired_observation(started);
    }
    let result = apply_alter_fulltext_index(&mut w, snapshot, namespace, afi).await;
    if let Err(e) = &result {
        // A fenced/poisoned session would fail every later write; reopen it
        // in place under the lock we already hold (no-op for user errors
        // like a duplicate index name).
        if !namespace_state.is_some_and(NamespaceState::is_retired) {
            recovery::recover_writer_if_needed(&mut w, snapshot, writer_health, namespace, e).await;
        }
    }
    drop(w);
    if let Ok((_, namidb_storage::TextAnalyzerChange::Pending)) = &result {
        // Start the rebuild now rather than at the next maintenance tick.
        let _ = maintenance::maybe_start_text_reanalysis(
            compaction_scheduler,
            writer,
            snapshot,
            writer_health,
            namespace,
            None,
        );
    }
    let elapsed = started.elapsed();
    match result {
        Ok(_) => ObservedQuery {
            kind: Some(QueryKind::Write),
            ok: true,
            elapsed,
            response: Json(CypherResponse {
                columns: vec![],
                rows: vec![],
                write_outcome: None,
            })
            .into_response(),
        },
        Err(e) => {
            let status = match &e {
                namidb_storage::Error::Precondition(_) | namidb_storage::Error::Invariant(_) => {
                    StatusCode::BAD_REQUEST
                }
                _ => StatusCode::SERVICE_UNAVAILABLE,
            };
            ObservedQuery {
                kind: Some(QueryKind::Write),
                ok: false,
                elapsed,
                response: (
                    status,
                    Json(ErrorBody {
                        error: e.to_string(),
                    }),
                )
                    .into_response(),
            }
        }
    }
}

/// Apply a `CREATE CONSTRAINT … IS UNIQUE` (single- or multi-property) and
/// republish the snapshot. A metadata-only schema commit in the writer.
async fn apply_create_constraint(
    writer: &mut WriterSession,
    snapshot: &SnapshotCell,
    name: Option<&str>,
    label: &str,
    properties: &[String],
    if_not_exists: bool,
) -> Result<u64, namidb_storage::Error> {
    let version = writer
        .create_unique_constraint_named(name, label, properties, if_not_exists)
        .await?;
    snapshot.store(writer.owned_snapshot());
    Ok(version)
}

/// Apply a `CREATE INDEX … ON …` (single-property equality index) and republish
/// the snapshot. A metadata-only schema commit in the writer.
async fn apply_create_index(
    writer: &mut WriterSession,
    snapshot: &SnapshotCell,
    name: Option<&str>,
    label: &str,
    property: &str,
    if_not_exists: bool,
) -> Result<u64, namidb_storage::Error> {
    let version = writer
        .create_property_index_named(name, label, property, if_not_exists)
        .await?;
    snapshot.store(writer.owned_snapshot());
    Ok(version)
}

/// Apply a composite `CREATE INDEX ... ON (n.a, n.b, ...)` (length >= 2)
/// and republish the snapshot. Records a named `IndexDef` in the schema;
/// the DDL-triggered compaction then materializes the tuple posting
/// sidecars on existing SSTs.
async fn apply_create_composite_index(
    writer: &mut WriterSession,
    snapshot: &SnapshotCell,
    name: Option<&str>,
    label: &str,
    properties: &[String],
    if_not_exists: bool,
) -> Result<u64, namidb_storage::Error> {
    let version = writer
        .create_composite_index_named(name, label, properties, if_not_exists)
        .await?;
    snapshot.store(writer.owned_snapshot());
    Ok(version)
}

/// Apply `CREATE INDEX ... FOR ()-[r:T]-() ON (r.p)` and republish the
/// snapshot. The DDL-triggered compaction then builds the sidecars on the
/// type's existing forward SSTs.
async fn apply_create_relationship_index(
    writer: &mut WriterSession,
    snapshot: &SnapshotCell,
    name: Option<&str>,
    edge_type: &str,
    property: &str,
    if_not_exists: bool,
) -> Result<u64, namidb_storage::Error> {
    let version = writer
        .create_relationship_index_named(name, edge_type, property, if_not_exists)
        .await?;
    snapshot.store(writer.owned_snapshot());
    Ok(version)
}

/// A schema DDL statement's writer section, as [`ddl_writer_section`] runs
/// it: the apply step on the locked session and its publish cell.
type DdlApply<T> = Box<
    dyn for<'a> FnOnce(
            &'a mut WriterSession,
            &'a SnapshotCell,
        ) -> std::pin::Pin<
            Box<dyn std::future::Future<Output = Result<T, namidb_storage::Error>> + Send + 'a>,
        > + Send,
>;

/// How a schema DDL's writer section ended.
enum DdlSection<T> {
    /// The namespace was evicted before the statement took the writer lock.
    Retired,
    Done(Result<T, namidb_storage::Error>),
}

fn ddl_statement_name(unique: bool) -> &'static str {
    if unique {
        "CREATE CONSTRAINT"
    } else {
        "CREATE INDEX"
    }
}

/// Take the writer lock and run `apply`; on an error, reopen a fenced or
/// poisoned session in place under the same lock (a no-op for user errors
/// such as a duplicate name).
async fn ddl_writer_section<T>(
    writer: &Arc<Mutex<WriterSession>>,
    snapshot: &Arc<SnapshotCell>,
    writer_health: &Arc<WriterHealth>,
    namespace: &str,
    namespace_state: Option<&Arc<NamespaceState>>,
    apply: DdlApply<T>,
) -> DdlSection<T> {
    let retired = || namespace_state.is_some_and(|state| state.is_retired());
    let mut w = writer.lock().await;
    if retired() {
        return DdlSection::Retired;
    }
    let result = apply(&mut w, snapshot).await;
    if let Err(e) = &result {
        if !retired() {
            recovery::recover_writer_if_needed(&mut w, snapshot, writer_health, namespace, e).await;
        }
    }
    DdlSection::Done(result)
}

/// `CREATE INDEX` on one property: the type of an undeclared property is
/// inferred on the published snapshot before the writer lock is taken, so
/// writes keep flowing during the lookup; the commit re-validates it against
/// the manifest it builds on and the lookup is retried once when the
/// property's definition changed in between. A second change falls back to
/// the lookup under the lock (a one-row projected scan either way).
async fn create_index_off_lock<S, Fut>(
    snapshot: &Arc<SnapshotCell>,
    name: Option<&str>,
    label: &str,
    property: &str,
    if_not_exists: bool,
    section: S,
) -> DdlSection<namidb_storage::HintedDdlOutcome>
where
    S: Fn(DdlApply<namidb_storage::HintedDdlOutcome>) -> Fut,
    Fut: std::future::Future<Output = DdlSection<namidb_storage::HintedDdlOutcome>>,
{
    use namidb_storage::{HintedDdlOutcome, PropertyTypeHint};
    for _attempt in 0..2 {
        let hint = {
            let pinned = snapshot.load();
            match PropertyTypeHint::infer(&pinned, label, property).await {
                Ok(hint) => hint,
                Err(error) => return DdlSection::Done(Err(error)),
            }
        };
        let (name, label, property) = (
            name.map(str::to_string),
            label.to_string(),
            property.to_string(),
        );
        let end = section(Box::new(move |w, s| {
            Box::pin(async move {
                let outcome = w
                    .create_property_index_hinted(
                        name.as_deref(),
                        &label,
                        &property,
                        if_not_exists,
                        &hint,
                    )
                    .await?;
                if matches!(outcome, HintedDdlOutcome::Committed(_)) {
                    s.store(w.owned_snapshot());
                }
                Ok(outcome)
            })
        }))
        .await;
        match end {
            DdlSection::Retired => return DdlSection::Retired,
            DdlSection::Done(Err(error)) => return DdlSection::Done(Err(error)),
            DdlSection::Done(Ok(HintedDdlOutcome::Committed(version))) => {
                return DdlSection::Done(Ok(HintedDdlOutcome::Committed(version)))
            }
            DdlSection::Done(Ok(HintedDdlOutcome::BasisChanged)) => {}
        }
    }
    let (name, label, property) = (
        name.map(str::to_string),
        label.to_string(),
        property.to_string(),
    );
    section(Box::new(move |w, s| {
        Box::pin(async move {
            apply_create_index(w, s, name.as_deref(), &label, &property, if_not_exists)
                .await
                .map(HintedDdlOutcome::Committed)
        })
    }))
    .await
}

/// Run a schema DDL on a task of its own and wait for its outcome.
///
/// A DDL holds the writer lock for its whole run and commits one manifest.
/// Run inline, the HTTP request ceiling (408) or a disconnecting client
/// dropped it wherever it was: before the commit the statement was lost with
/// only "request timeout" to show for it, after the commit's CAS the session
/// was left behind its own manifest. On its own task the statement always
/// reaches its outcome; dropping the request only stops the wait. An outcome
/// nobody is left to read is logged, and `SHOW INDEXES` / `SHOW CONSTRAINTS`
/// show a committed one.
async fn shielded_schema_ddl<T, Fut>(
    namespace: &str,
    statement: &'static str,
    body: Fut,
) -> DdlSection<T>
where
    T: Send + 'static,
    Fut: std::future::Future<Output = DdlSection<T>> + Send + 'static,
{
    let (sender, receiver) = tokio::sync::oneshot::channel();
    let namespace = namespace.to_string();
    let started = std::time::Instant::now();
    tokio::spawn(async move {
        let end = body.await;
        if let Err(end) = sender.send(end) {
            let elapsed_ms = started.elapsed().as_millis() as u64;
            match end {
                DdlSection::Done(Ok(_)) => info!(
                    namespace = %namespace,
                    statement,
                    elapsed_ms,
                    "schema DDL committed after its request was dropped (HTTP request \
                     ceiling or client disconnect); SHOW INDEXES / SHOW CONSTRAINTS show it"
                ),
                DdlSection::Done(Err(error)) => warn!(
                    namespace = %namespace,
                    statement,
                    elapsed_ms,
                    %error,
                    "schema DDL failed after its request was dropped (HTTP request ceiling \
                     or client disconnect)"
                ),
                DdlSection::Retired => {}
            }
        }
    });
    receiver.await.unwrap_or_else(|_| {
        DdlSection::Done(Err(namidb_storage::Error::invariant(
            "schema DDL task ended without an outcome",
        )))
    })
}

/// HTTP shape for `CREATE CONSTRAINT`/`CREATE INDEX`: gate on role + authz, run
/// the schema DDL, return an empty `CypherResponse`. Mirrors the vector/fulltext
/// DDL handlers. These are always-on (no Cargo feature).
#[allow(clippy::too_many_arguments)]
async fn run_create_property_ddl(
    writer: &Arc<tokio::sync::Mutex<WriterSession>>,
    snapshot: &Arc<SnapshotCell>,
    writer_health: &Arc<WriterHealth>,
    namespace: &str,
    namespace_state: Option<&Arc<NamespaceState>>,
    authz: &Arc<dyn authz::AuthzHook>,
    compaction_scheduler: &Arc<CompactionScheduler>,
    metrics: &Arc<metrics::Metrics>,
    name: Option<&str>,
    label: &str,
    properties: &[String],
    unique: bool,
    relationship: bool,
    if_not_exists: bool,
    principal: &Principal,
    started: std::time::Instant,
) -> ObservedQuery {
    if !principal.allows_write() {
        return ObservedQuery {
            kind: Some(QueryKind::Write),
            ok: false,
            elapsed: started.elapsed(),
            response: (
                StatusCode::FORBIDDEN,
                Json(ErrorBody {
                    error: "this token is read-only; schema commands are forbidden".into(),
                }),
            )
                .into_response(),
        };
    }
    let op = if unique {
        authz::SchemaOp::CreateConstraint { label, properties }
    } else {
        // A composite index reports its first member to the policy hook;
        // the SchemaOp shape predates composites and widening it is a
        // policy-API change to take deliberately.
        authz::SchemaOp::CreateIndex {
            label,
            property: &properties[0],
        }
    };
    if let Err(denied) = authz.check_schema(principal, namespace, op).await {
        return ObservedQuery {
            kind: None,
            ok: false,
            elapsed: started.elapsed(),
            response: (
                StatusCode::FORBIDDEN,
                Json(ErrorBody {
                    error: denied.to_string(),
                }),
            )
                .into_response(),
        };
    }
    if let Some(rejection) = write_intake_rejection(writer_health) {
        return ObservedQuery {
            kind: None,
            ok: false,
            elapsed: started.elapsed(),
            response: rejection,
        };
    }
    // Off the writer lock, the statement's own task: see `shielded_schema_ddl`.
    let body = {
        let (writer, snapshot, writer_health) = (
            Arc::clone(writer),
            Arc::clone(snapshot),
            Arc::clone(writer_health),
        );
        let (compaction_scheduler, metrics) =
            (Arc::clone(compaction_scheduler), Arc::clone(metrics));
        let namespace = namespace.to_string();
        let namespace_state = namespace_state.cloned();
        let name = name.map(str::to_string);
        let label = label.to_string();
        let properties = properties.to_vec();
        async move {
            use namidb_storage::HintedDdlOutcome;
            let section = |apply| {
                ddl_writer_section(
                    &writer,
                    &snapshot,
                    &writer_health,
                    &namespace,
                    namespace_state.as_ref(),
                    apply,
                )
            };
            let end = if relationship {
                let (name, label, property) = (name.clone(), label.clone(), properties[0].clone());
                section(Box::new(move |w, s| {
                    Box::pin(async move {
                        apply_create_relationship_index(
                            w,
                            s,
                            name.as_deref(),
                            &label,
                            &property,
                            if_not_exists,
                        )
                        .await
                        .map(HintedDdlOutcome::Committed)
                    })
                }))
                .await
            } else if unique {
                let (name, label, properties) = (name.clone(), label.clone(), properties.clone());
                section(Box::new(move |w, s| {
                    Box::pin(async move {
                        apply_create_constraint(
                            w,
                            s,
                            name.as_deref(),
                            &label,
                            &properties,
                            if_not_exists,
                        )
                        .await
                        .map(HintedDdlOutcome::Committed)
                    })
                }))
                .await
            } else if properties.len() > 1 {
                let (name, label, properties) = (name.clone(), label.clone(), properties.clone());
                section(Box::new(move |w, s| {
                    Box::pin(async move {
                        apply_create_composite_index(
                            w,
                            s,
                            name.as_deref(),
                            &label,
                            &properties,
                            if_not_exists,
                        )
                        .await
                        .map(HintedDdlOutcome::Committed)
                    })
                }))
                .await
            } else {
                create_index_off_lock(
                    &snapshot,
                    name.as_deref(),
                    &label,
                    &properties[0],
                    if_not_exists,
                    &section,
                )
                .await
            };
            let end = match end {
                DdlSection::Retired => DdlSection::Retired,
                DdlSection::Done(result) => {
                    DdlSection::Done(result.and_then(|outcome| match outcome {
                        HintedDdlOutcome::Committed(version) => Ok(version),
                        HintedDdlOutcome::BasisChanged => Err(namidb_storage::Error::invariant(
                            "an index DDL ended on a changed type-hint basis",
                        )),
                    }))
                }
            };
            if matches!(end, DdlSection::Done(Ok(_))) {
                // The schema commit alone makes `needs_compaction()` true for
                // every node SST whose descriptors lack the posting sidecar the
                // new index requires. Without this request, materialization
                // waits for the next periodic tick — or never happens when
                // periodic compaction is disabled — leaving the "index" at
                // full-scan speed on already-loaded data. An
                // IF NOT EXISTS no-op re-request is harmless: the pass gates on
                // metadata and answers Noop. The worker belongs to the
                // incarnation the DDL ran on.
                let _ = maintenance::request_owned_compaction(
                    &compaction_scheduler,
                    CompactionTrigger::Ddl,
                    &writer,
                    &snapshot,
                    &writer_health,
                    &namespace,
                    &metrics,
                    namespace_state.as_deref(),
                );
            }
            end
        }
    };
    let result = match shielded_schema_ddl(namespace, ddl_statement_name(unique), body).await {
        DdlSection::Retired => return namespace_retired_observation(started),
        DdlSection::Done(result) => result,
    };
    let elapsed = started.elapsed();
    match result {
        Ok(_) => ObservedQuery {
            kind: Some(QueryKind::Write),
            ok: true,
            elapsed,
            response: Json(CypherResponse {
                columns: vec![],
                rows: vec![],
                write_outcome: None,
            })
            .into_response(),
        },
        Err(e) => {
            // A pre-existing duplicate (constraint) is a user error (400); a
            // fence/lost CAS is a server condition (503).
            let status = match &e {
                namidb_storage::Error::Precondition(_) | namidb_storage::Error::Invariant(_) => {
                    StatusCode::BAD_REQUEST
                }
                _ => StatusCode::SERVICE_UNAVAILABLE,
            };
            ObservedQuery {
                kind: Some(QueryKind::Write),
                ok: false,
                elapsed,
                response: (
                    status,
                    Json(ErrorBody {
                        error: e.to_string(),
                    }),
                )
                    .into_response(),
            }
        }
    }
}

async fn cypher(
    State(state): State<Arc<AppState>>,
    Extension(principal): Extension<Principal>,
    headers: axum::http::HeaderMap,
    Json(envelope): Json<multi_statement::CypherEnvelope>,
) -> Response {
    let requests = envelope.split();
    // 3.6: what a replica read was admitted against.
    let mut ticket = None;
    // 3.6 p2: a primary is at its own head; the token is only counted.
    // 3.6 c-replica: a replica waits for it (bounded) and checks staleness.
    if let Some(link) = &state.replica {
        // 3.6 cf-replica (REP-8): a request that writes is refused before
        // it waits for a version or refreshes (nothing in it runs).
        if let Ok(reqs) = &requests {
            let writes = match reqs {
                multi_statement::Requests::One(r) => replica::refuses_statement_early(&r.query),
                multi_statement::Requests::Many(rs) => rs
                    .iter()
                    .any(|r| replica::refuses_statement_early(&r.query)),
            };
            if writes {
                return replica::stamp(
                    replica::Refusal::NotPrimary.into_response(),
                    state.replica.as_ref(),
                );
            }
        }
        if let Err(refusal) = link.admit_http(&headers).await {
            return refusal.into_response();
        }
        ticket = Some(link.ticket());
    } else {
        // 3.6: unless its writer claim is still pending.
        version_token::await_min_version(&headers, &state.snapshot).await;
    }
    let ticket = ticket.as_ref();
    // 3.6 fcy: one `query`, or a `statements` list run in order.
    match requests {
        Ok(multi_statement::Requests::One(req)) => {
            cypher_one(&state, &principal, req, ticket).await
        }
        Ok(multi_statement::Requests::Many(reqs)) => {
            multi_statement::run(reqs, |req| cypher_one(&state, &principal, req, ticket)).await
        }
        Err(response) => response,
    }
}

async fn cypher_one(
    state: &AppState,
    principal: &Principal,
    req: CypherRequest,
    ticket: Option<&replica_answer::ReadTicket>,
) -> Response {
    // The guard drops at the end of the handler, so the in-flight gauge is
    // correct even on an early error return. The registration guard does the
    // same for the operator-visible query list, and its cancel flag scopes
    // the whole run so /v0/admin/queries/:id/cancel aborts it cooperatively.
    let _in_flight = state.metrics.track_in_flight();
    let registered = state
        .metrics
        .queries()
        .register(Protocol::Http, &state.namespace, &req.query);
    // 3.7 o-replica: the snapshot a replica read moves to once it has its
    // read slot.
    let repin = replica_answer::RepinSlot::default();
    // 3.8: boxed, so the extra task-local scope does not grow the
    // caller's frame by a whole statement future (see bolt.rs, 3.6 c-int2).
    let obs = registered
        .scope(Box::pin(namidb_storage::cancel::with_cancel_flag(
            registered.cancel_flag(),
            repin.scope(run_cypher(state, &req, principal)),
        )))
        .await;
    let trace = registered.trace();
    drop(registered);
    state.metrics.observe_query_traced(
        Protocol::Http,
        obs.kind,
        obs.ok,
        obs.elapsed,
        &req.query,
        Some(&trace),
    );
    let ticket = ticket.map(|admitted| repin.ticket(admitted));
    // Read after the statement finished: at or above the version a write
    // committed or a read served.
    replica::stamp_read(
        version_token::stamp_version(obs.response, state.snapshot.manifest_version()),
        state.replica.as_ref(),
        ticket.as_ref(),
    )
}

/// Spawn a shielded write section ([`run_write_section`],
/// [`run_write_section_multi`]) for the current statement.
///
/// The section carries the statement's foreground count
/// ([`namidb_storage::background::carry_statement`]): when it waits for the
/// writer or for room (a `Parked` wait) it cancels its own statement's count,
/// and it keeps that count alive while it runs. Without it, a section whose
/// handler was dropped (client disconnect, request timeout) went on waiting
/// as `Parked` with no `Foreground` behind it and cancelled the count of
/// another, running statement, so maintenance ran unthrottled beside that
/// statement.
pub(crate) fn spawn_write_section<F>(section: F) -> tokio::task::JoinHandle<F::Output>
where
    F: std::future::Future + Send + 'static,
    F::Output: Send + 'static,
{
    tokio::spawn(namidb_storage::background::carry_statement(section))
}

/// Outcome of the shielded write section.
#[allow(clippy::large_enum_variant)] // one per statement, moved once
enum WriteSection {
    /// The bounded writer-lock wait timed out.
    Busy,
    Done {
        result: Result<namidb_query::exec::WriteOutcome, WriteFailure>,
        stall: Option<Duration>,
        /// The statement's working-memory budget (#203), already charged
        /// for the response's copies of the returned rows. The caller holds
        /// it until the response body is built.
        budget: Option<Arc<namidb_query::QueryMemoryBudget>>,
        /// How far a failed statement got before it stopped (3.6 fw2).
        progress: Option<namidb_query::WriteProgress>,
    },
}

/// The single-tenant HTTP write section — lock, stage, commit, recover —
/// factored out so [`run_cypher`] can run it on a SHIELDED task: hyper
/// drops the handler future on client disconnect and the request
/// TimeoutLayer drops it at its deadline, and a drop mid-durability would
/// cancel a commit in flight (the hazard deferred from item 59). On its own
/// task the section always reaches a definite outcome and releases the
/// writer cleanly; the abandoned handler simply never reads the result.
///
/// `writer` is the writer the handler already waited for (see
/// [`http_write_wait_in_handler`]); `None` waits for it here.
#[allow(clippy::result_large_err)] // cold failure path; the progress rides with the error
async fn run_write_section(
    state: AppState,
    plan: namidb_query::LogicalPlan,
    params: Params,
    writer: Option<tokio::sync::OwnedMutexGuard<WriterSession>>,
    write_timeout: Duration,
) -> WriteSection {
    let writer = match writer {
        Some(writer) => Some(writer),
        None => {
            state
                .lock_writer_owned_for_write(WriterLockKind::Http)
                .await
        }
    };
    let Some(writer) = writer else {
        return WriteSection::Busy;
    };
    // 3.6: on its way to the group until it registers or fails.
    let arrival = state.group_commit.as_ref().map(|group| group.arrive());
    // 3.6 fmw: an eligible statement first executes against a fork of the
    // writer, without holding it; the writer is held again below either way.
    let (prephase, plan, params) = concurrent_write::prepare(
        writer,
        plan,
        params,
        statement::deadline_after(write_timeout),
        &state.snapshot,
        || state.memory.query_budget(),
        || state.lock_writer_owned_for_write(WriterLockKind::Http),
    )
    .await;
    let (mut writer, prepared, budget, run_deadline) = match prephase {
        concurrent_write::Prephase::Locked {
            writer,
            prepared,
            budget,
            deadline,
        } => (writer, prepared, budget, deadline),
        concurrent_write::Prephase::Busy => return WriteSection::Busy,
        concurrent_write::Prephase::Failed {
            error,
            progress,
            budget,
        } => {
            return WriteSection::Done {
                result: Err(WriteFailure::Own(error)),
                stall: None,
                budget,
                progress: Some(progress),
            };
        }
    };
    // The statement's timeout counts from when it first held the writer
    // (3.6: one deadline for every attempt; `prepare`
    // hands back what is left of it).
    let deadline = run_deadline;
    let (result, stall, progress) = if let Some(group) = state.group_commit.clone() {
        // A group whose window has passed is committed now rather than after
        // this statement (3.6 fw2: the committer queues behind statements).
        let inline_started = std::time::Instant::now();
        statement::commit_group_if_due(
            &group,
            &mut writer,
            &state.snapshot,
            &state.writer_health,
            &state.namespace,
        )
        .await;
        // Other requests' inline group commit is not charged
        // to this statement's write timeout.
        let deadline = concurrent_write::after_inline_commit(
            deadline,
            inline_started.elapsed(),
            write_timeout,
        );
        // RFC-034 group commit: stage inside a request scope and let the
        // namespace committer make the whole group durable with ONE
        // commit. The waiter registers while still holding the lock so
        // the committer cannot slip between staging and registration;
        // the ACK arrives only after the merged commit is durable and
        // the snapshot republished (RFC-021 preserved).
        let mark = writer.begin_staged_request();
        // The apply runs off the runtime workers (3.6 fw2) and hands the
        // writer back. The response's copies of the returned rows are
        // charged before the request joins the group: an over-budget
        // response rolls back like any failed statement instead of
        // following a durable write (#203).
        let (returned, staged) = statement::run_write_off_runtime({
            let budget = budget.clone();
            async move {
                let staged = namidb_query::with_query_memory(
                    budget.clone(),
                    namidb_query::exec::concurrent::stage_write_prepared(
                        prepared,
                        &plan,
                        &mut writer,
                        &params,
                        deadline,
                    ),
                )
                .await
                .and_then(|outcome| {
                    match charge_json_rows(budget.as_deref(), &outcome.rows) {
                        Ok(()) => Ok(outcome),
                        Err(e) => Err((e, namidb_query::WriteProgress::of(&outcome))),
                    }
                });
                (writer, staged)
            }
        })
        .await;
        writer = returned;
        match staged {
            Ok(outcome) => {
                writer.commit_staged_request();
                let ack = group.register(&writer);
                drop(arrival);
                let stall = state.after_commit_backpressure(&writer);
                statement::commit_group_if_due(
                    &group,
                    &mut writer,
                    &state.snapshot,
                    &state.writer_health,
                    &state.namespace,
                )
                .await;
                drop(writer);
                group.notify_committer();
                let result =
                    match bounded_group_ack(ack, statement::deadline_after(write_timeout)).await {
                        GroupAck::Committed => Ok(outcome),
                        GroupAck::Shared(shared) => Err(WriteFailure::Shared(shared)),
                        GroupAck::CoordinatorExited => {
                            Err(WriteFailure::Own(namidb_query::exec::ExecError::Runtime(
                                "group commit coordinator exited".into(),
                            )))
                        }
                        GroupAck::Indeterminate => Err(WriteFailure::Own(
                            namidb_query::exec::ExecError::Runtime(GROUP_ACK_INDETERMINATE.into()),
                        )),
                    };
                (result, stall, None)
            }
            Err((e, progress)) => {
                // Roll back ONLY this request; earlier group members'
                // staged rows survive for their commit.
                writer.rollback_staged_request(mark);
                statement::unscoped(recovery::recover_after_write_error(
                    &mut writer,
                    &state.snapshot,
                    &state.writer_health,
                    &state.namespace,
                    &e,
                ))
                .await;
                statement::commit_group_if_due(
                    &group,
                    &mut writer,
                    &state.snapshot,
                    &state.writer_health,
                    &state.namespace,
                )
                .await;
                drop(writer);
                (Err(WriteFailure::Own(e)), None, Some(progress))
            }
        }
    } else {
        // Charged before the commit, as on the grouped path above; the
        // apply and its commit run off the runtime workers (3.6 fw2).
        let (returned, result) = statement::run_write_off_runtime({
            let budget = budget.clone();
            async move {
                let result = namidb_query::with_query_memory(
                    budget.clone(),
                    namidb_query::exec::execute_write_checked_prepared(
                        prepared,
                        &plan,
                        &mut writer,
                        &params,
                        deadline,
                        |outcome| charge_json_rows(budget.as_deref(), &outcome.rows),
                    ),
                )
                .await;
                (writer, result)
            }
        })
        .await;
        writer = returned;
        // Sample the soft write-stall decision while still holding the lock
        // (RFC-027 P5), then release it and sleep — backpressure applies to
        // this request, not to the writer mutex other connections need.
        let stall = match &result {
            Ok(_) => {
                // Refresh the published snapshot so subsequent reads see the
                // just-committed records (RFC-021).
                state.snapshot.store(writer.owned_snapshot());
                state.after_commit_backpressure(&writer)
            }
            Err((e, _)) => {
                // A fenced/poisoned session would fail every later write;
                // reopen it in place under the lock we already hold.
                statement::unscoped(recovery::recover_after_write_error(
                    &mut writer,
                    &state.snapshot,
                    &state.writer_health,
                    &state.namespace,
                    e,
                ))
                .await;
                None
            }
        };
        drop(writer);
        match result {
            Ok(outcome) => (Ok(outcome), stall, None),
            Err((e, progress)) => (Err(WriteFailure::Own(e)), stall, Some(progress)),
        }
    };
    WriteSection::Done {
        result,
        stall,
        budget,
        progress,
    }
}

/// Run one HTTP Cypher request and classify it for metrics. Mirrors the Bolt
/// `ServerBackend::run` path; the two do not share a chokepoint, so the
/// parse/plan/execute logic is intentionally parallel.
async fn run_cypher(state: &AppState, req: &CypherRequest, principal: &Principal) -> ObservedQuery {
    let started = std::time::Instant::now();
    // 3.8: the read's phases, from the request's arrival (a
    // later statement of a list, from the end of the one before it).
    let mut clock = statement_overhead::Clock::since(statement_overhead::intake_from(
        RequestAdmission::current_or_now(admission_window(state.query_timeout)).arrived,
    ));
    clock.lap(statement_overhead::Phase::Intake);
    let parsed = match state.statement_cache.parse(&req.query) {
        Ok(p) => p,
        Err(errs) => {
            let first = &errs[0];
            return ObservedQuery {
                kind: None,
                ok: false,
                elapsed: started.elapsed(),
                response: parse_error_response(format!(
                    "parse error: {} at {}",
                    first.message, first.span
                )),
            };
        }
    };
    clock.lap(statement_overhead::Phase::Parse);

    let params = match req.params.to_runtime() {
        Ok(p) => p,
        Err(e) => {
            return ObservedQuery {
                kind: None,
                ok: false,
                elapsed: started.elapsed(),
                response: (StatusCode::BAD_REQUEST, Json(ErrorBody { error: e })).into_response(),
            };
        }
    };
    clock.lap(statement_overhead::Phase::Params);

    // 3.6 c-replica: a read replica refuses schema DDL and batched write
    // transactions before anything runs.
    if state.replica.is_some() && replica::refuses_before_plan(&parsed) {
        return ObservedQuery {
            kind: Some(QueryKind::Write),
            ok: false,
            elapsed: started.elapsed(),
            response: replica::Refusal::NotPrimary.into_response(),
        };
    }

    // `CREATE VECTOR INDEX` is schema DDL: intercept before planning.
    #[cfg(feature = "vector-index")]
    if let Some(cvi) = parsed.as_create_vector_index() {
        return Box::pin(run_create_vector_index(
            &state.writer,
            &state.snapshot,
            &state.writer_health,
            &state.namespace,
            None,
            &state.authz,
            &state.compaction_scheduler,
            &state.metrics,
            cvi,
            principal,
            started,
        ))
        .await;
    }

    // `CREATE FULLTEXT INDEX` is schema DDL: intercept before planning.
    #[cfg(feature = "text-index")]
    if let Some(cfi) = parsed.as_create_fulltext_index() {
        return Box::pin(run_create_fulltext_index(
            &state.writer,
            &state.snapshot,
            &state.writer_health,
            &state.namespace,
            None,
            &state.authz,
            &state.compaction_scheduler,
            &state.metrics,
            cfi,
            principal,
            started,
        ))
        .await;
    }

    // `DROP VECTOR INDEX` is schema DDL: intercept before planning.
    #[cfg(feature = "vector-index")]
    if let Some(dvi) = parsed.as_drop_vector_index() {
        return Box::pin(run_drop_vector_index(
            &state.writer,
            &state.snapshot,
            &state.writer_health,
            &state.namespace,
            None,
            &state.authz,
            dvi,
            principal,
            started,
        ))
        .await;
    }

    // `DROP INDEX` / `DROP FULLTEXT INDEX` is schema DDL: intercept pre-plan.
    #[cfg(feature = "text-index")]
    if let Some(dfi) = parsed.as_drop_fulltext_index() {
        return Box::pin(run_drop_fulltext_index(
            &state.writer,
            &state.snapshot,
            &state.writer_health,
            &state.namespace,
            None,
            &state.authz,
            dfi,
            principal,
            started,
        ))
        .await;
    }

    // 3.8: `ALTER FULLTEXT INDEX` is schema DDL: intercept pre-plan.
    #[cfg(feature = "text-index")]
    if let Some(afi) = parsed.as_alter_fulltext_index() {
        return Box::pin(run_alter_fulltext_index(
            &state.writer,
            &state.snapshot,
            &state.writer_health,
            &state.namespace,
            None,
            &state.authz,
            &state.compaction_scheduler,
            afi,
            principal,
            started,
        ))
        .await;
    }

    // `CREATE CONSTRAINT` / `CREATE INDEX` are schema DDL: intercept pre-plan.
    if let Some(c) = parsed.as_create_constraint() {
        let properties: Vec<String> = c.properties.iter().map(|p| p.name.clone()).collect();
        return Box::pin(run_create_property_ddl(
            &state.writer,
            &state.snapshot,
            &state.writer_health,
            &state.namespace,
            None,
            &state.authz,
            &state.compaction_scheduler,
            &state.metrics,
            c.name.as_ref().map(|n| n.name.as_str()),
            &c.label.name,
            &properties,
            true,
            false,
            c.if_not_exists,
            principal,
            started,
        ))
        .await;
    }
    // 3.6 fddl: `DROP CONSTRAINT` is schema DDL: intercept pre-plan.
    if let Some(c) = parsed.as_drop_constraint() {
        return Box::pin(drop_constraint::run_drop_constraint(
            &state.writer,
            &state.snapshot,
            &state.writer_health,
            &state.namespace,
            None,
            &state.authz,
            c,
            principal,
            started,
        ))
        .await;
    }
    if let Some(c) = parsed.as_create_index() {
        let properties: Vec<String> = c.properties.iter().map(|p| p.name.clone()).collect();
        return Box::pin(run_create_property_ddl(
            &state.writer,
            &state.snapshot,
            &state.writer_health,
            &state.namespace,
            None,
            &state.authz,
            &state.compaction_scheduler,
            &state.metrics,
            c.name.as_ref().map(|n| n.name.as_str()),
            &c.label.name,
            &properties,
            false,
            c.relationship,
            c.if_not_exists,
            principal,
            started,
        ))
        .await;
    }

    // `SHOW CONSTRAINTS` / `SHOW INDEXES` are schema introspection: answer them
    // from the published manifest without planning or a writer lock.
    if let Some(c) = parsed.as_show_schema() {
        let owned = state.snapshot.load();
        let manifest = &owned.manifest().manifest;
        let rows = match c.kind {
            namidb_query::parser::ast::ShowKind::Constraints => {
                namidb_query::show_constraints_rows(&manifest.schema)
            }
            namidb_query::parser::ast::ShowKind::Indexes => {
                show_indexes_rows_live(manifest, &state.compaction_scheduler, &state.namespace)
            }
        };
        let json_rows = row_values(&rows);
        let columns = match c.kind {
            namidb_query::parser::ast::ShowKind::Constraints => namidb_query::show_schema_columns(),
            namidb_query::parser::ast::ShowKind::Indexes => namidb_query::show_indexes_columns(),
        };
        return ObservedQuery {
            kind: Some(QueryKind::Read),
            ok: true,
            elapsed: started.elapsed(),
            response: Json(CypherResponse {
                columns,
                rows: json_rows,
                write_outcome: None,
            })
            .into_response(),
        };
    }

    // 3.6 fcy: `CALL { … } IN TRANSACTIONS` runs batch by batch, each batch
    // its own write statement.
    if let Some(prepared) = in_transactions::prepare(&parsed, &params) {
        return Box::pin(in_transactions::run_http(
            state, prepared, &params, principal, started,
        ))
        .await;
    }

    // Plan against the latest published snapshot — no writer lock yet.
    let owned = state.snapshot.load();
    let catalog = state.catalog_for(&owned.manifest().manifest);
    let plan = match state
        .statement_cache
        .plan_admitted(
            &req.query,
            &parsed,
            owned.manifest().manifest.version,
            &catalog,
            &state.memory,
        )
        .await
    {
        Ok(p) => p,
        Err(e) => {
            return ObservedQuery {
                kind: None,
                ok: false,
                elapsed: started.elapsed(),
                response: plan_failure_response(e),
            };
        }
    };

    // Pre-execution authorization hook (RFC-015 Wave B): a policy may deny the
    // request based on the principal + plan, before the writer lock or any
    // execution. NoOp by default (allow-all), so this is behavior-preserving.
    if let Err(denied) = state.authz.check(principal, &state.namespace, &plan).await {
        return ObservedQuery {
            kind: None,
            ok: false,
            elapsed: started.elapsed(),
            response: (
                StatusCode::FORBIDDEN,
                Json(ErrorBody {
                    error: denied.to_string(),
                }),
            )
                .into_response(),
        };
    }
    clock.lap(statement_overhead::Phase::Plan);

    if parsed.explain {
        return explain_observation(&parsed, &plan, &owned, &catalog, started);
    }

    if plan.contains_write() {
        // 3.6 c-replica: a read replica has no writer.
        if state.replica.is_some() {
            return ObservedQuery {
                kind: Some(QueryKind::Write),
                ok: false,
                elapsed: started.elapsed(),
                response: replica::Refusal::NotPrimary.into_response(),
            };
        }
        // A read-only token may not write. Reject before taking the writer
        // lock so a forbidden write costs nothing.
        if !principal.allows_write() {
            return ObservedQuery {
                kind: Some(QueryKind::Write),
                ok: false,
                elapsed: started.elapsed(),
                response: (
                    StatusCode::FORBIDDEN,
                    Json(ErrorBody {
                        error: "this token is read-only; write queries are forbidden".into(),
                    }),
                )
                    .into_response(),
            };
        }
        if let Some(rejection) = write_intake_rejection(&state.writer_health) {
            return ObservedQuery {
                kind: Some(QueryKind::Write),
                ok: false,
                elapsed: started.elapsed(),
                response: rejection,
            };
        }
        // The wait for the writer (and for memtable / L0 room) runs here,
        // where a client that leaves ends it: nothing is staged yet.
        let writer = if http_write_wait_in_handler() {
            let wait = HandlerWriteWait::start();
            let writer = state
                .lock_writer_owned_for_write(WriterLockKind::Http)
                .await;
            wait.finish();
            let Some(writer) = writer else {
                return ObservedQuery {
                    kind: Some(QueryKind::Write),
                    ok: false,
                    elapsed: started.elapsed(),
                    response: write_refusal_response(
                        &state.snapshot,
                        state.write_hard_stall_l0,
                        &state.compaction_scheduler,
                    ),
                };
            };
            Some(writer)
        } else {
            None
        };
        // Shielded from handler drop (client disconnect / TimeoutLayer): the
        // commit reaches a definite outcome even if nobody is left to read
        // it. The operator-cancel flag is re-scoped onto the task because
        // task-locals do not cross tokio::spawn.
        //
        // 3.6 fw2: the shield keeps a commit in flight safe, but a client
        // that is gone no longer keeps the statement (and the writer)
        // running: dropping this handler raises the statement's cancel flag,
        // and it stops at its next cooperative check.
        let cancel_flag = namidb_storage::cancel::current_cancel_flag().unwrap_or_default();
        let write_timeout = statement::effective_timeout(
            req.timeout_ms,
            state.write_timeout,
            statement::write_timeout_max(),
        );
        let disconnect = statement::DisconnectCancel::arm(&cancel_flag);
        let section = {
            let state = state.clone();
            let plan = (*plan).clone();
            spawn_write_section(namidb_storage::cancel::with_cancel_flag(
                cancel_flag,
                run_write_section(state, plan, params, writer, write_timeout),
            ))
        };
        // `_budget` keeps the write's working-memory charge (rows and their
        // response copies) until the response body below is built (#203).
        let section = section.await;
        disconnect.disarm();
        let (result, stall, _budget, progress) = match section {
            Ok(WriteSection::Done {
                result,
                stall,
                budget,
                progress,
            }) => (result, stall, budget, progress),
            Ok(WriteSection::Busy) => {
                return ObservedQuery {
                    kind: Some(QueryKind::Write),
                    ok: false,
                    elapsed: started.elapsed(),
                    response: write_refusal_response(
                        &state.snapshot,
                        state.write_hard_stall_l0,
                        &state.compaction_scheduler,
                    ),
                };
            }
            Err(join_error) => (
                Err(WriteFailure::Own(namidb_query::exec::ExecError::Runtime(
                    format!("write section task failed: {join_error}"),
                ))),
                None,
                None,
                None,
            ),
        };
        // Stop the clock before the backpressure sleep: the stall is
        // intentional throttling, not query cost, so it must not inflate the
        // latency histogram or trip the slow-query log.
        let elapsed = started.elapsed();
        if let Some(delay) = stall {
            tokio::time::sleep(delay).await;
        }
        match result {
            Ok(outcome) => {
                let summary = WriteSummary::from(&outcome);
                let (columns, rows) = rows_to_json(&plan, &outcome.rows);
                ObservedQuery {
                    kind: Some(QueryKind::Write),
                    ok: true,
                    elapsed,
                    response: Json(CypherResponse {
                        columns,
                        rows,
                        write_outcome: Some(summary),
                    })
                    .into_response(),
                }
            }
            Err(failure) => ObservedQuery {
                kind: Some(QueryKind::Write),
                ok: false,
                elapsed,
                response: statement::write_failure_response(
                    failure.as_exec(),
                    progress,
                    write_timeout,
                    elapsed,
                ),
            },
        }
    } else {
        // Read path: no writer lock. Borrow a short-lived `Snapshot`
        // from the owned one; the `OwnedSnapshot` Arc keeps the
        // underlying memtable alive for the duration of the query.
        // Shared with the isolated thread: a client that goes away releases
        // its share at once, but the permits stay held until the query has
        // actually stopped, so disconnect churn cannot run more reads than
        // the admission gates allow.
        let request = RequestAdmission::current_or_now(admission_window(state.query_timeout));
        let statement_key = short_reads::statement_key(&req.query);
        let read_timeout = statement::effective_timeout(
            req.timeout_ms,
            state.query_timeout,
            statement::query_timeout_max(),
        );
        let (admission, admitted_at) = match admit_read(
            &plan,
            Some(statement_key),
            state.query_gate.as_ref(),
            Some(&state.memory),
            &request,
            read_timeout,
            Some(&catalog),
        )
        .await
        {
            Ok(admitted) => admitted,
            Err(refusal) => return admission_refused_observation(started, refusal),
        };
        let admission = Arc::new(admission);
        // 3.7 o-replica: a replica read that waited for its slot moves to
        // the snapshot published now (`replica_answer::newer_snapshot`).
        let (owned, plan) = match replica_answer::newer_snapshot(
            state.replica.as_ref(),
            &state.snapshot,
            owned.manifest().manifest.version,
        ) {
            Some(newer) => {
                let manifest = &newer.snapshot().manifest().manifest;
                let catalog = state.catalog_for(manifest);
                match state
                    .statement_cache
                    .plan_admitted(
                        &req.query,
                        &parsed,
                        manifest.version,
                        &catalog,
                        &state.memory,
                    )
                    .await
                {
                    // The plan it runs is the one the authorization hook
                    // judged: a re-planned read is checked again, and keeps
                    // its first plan if the hook does not allow it.
                    Ok(replanned)
                        if !replanned.contains_write()
                            && state
                                .authz
                                .check(principal, &state.namespace, &replanned)
                                .await
                                .is_ok() =>
                    {
                        // The planned snapshot is let go at once.
                        drop(owned);
                        (newer.commit(), replanned)
                    }
                    _ => (owned, plan),
                }
            }
            None => (owned, plan),
        };
        clock.lap(statement_overhead::Phase::Admit);
        // Working-memory budget (#203): held until the response body is
        // built below, which charges its own copies of the result.
        let budget = state.memory.query_budget();
        // On a thread of its own: a client that disconnects (or the request
        // timeout) drops this future, which cancels the query.
        let hints = namidb_query::AutoIndexHints::new();
        // 3.7 (`inline_reads`): a statement whose recent runs were very
        // short runs on this worker; every other read on its own thread.
        // 3.8: so does a trivial read (storage-free, bounded
        // expressions) with small parameters, once a run of it was short
        // (measured, like an anchored read).
        // A trivial read is learned per statement and parameter size class,
        // and one whose cost depends on what its parameters hold (`=~`,
        // `split`, ...) never runs inline.
        let trivial = admission.is_trivial();
        let (inline, inline_key) = if trivial {
            let key = inline_reads::trivial_key(statement_key, &params);
            let slot = admission
                .trivial_cost_follows_size()
                .then(|| inline_reads::try_inline_trivial(key))
                .flatten();
            (slot, key.key)
        } else {
            (
                inline_reads::try_inline(&plan, statement_key),
                statement_key,
            )
        };
        let read = {
            let plan = Arc::clone(&plan);
            let budget = budget.clone();
            // Counted from arrival: queueing is part of the read budget.
            let deadline = request.query_deadline(read_timeout);
            let row_cap = state.query_row_cap();
            let admission = Arc::clone(&admission);
            let hints = hints.clone();
            let body_on_thread = read_body::on_query_thread();
            async move {
                let _admission = admission;
                let mut laps = statement_overhead::ThreadLaps::enter();
                let timing = inline_reads::Timing::start(&plan, inline_key, trivial);
                let rows = {
                    let snap = owned.borrow();
                    // 3.8: boxed, so the request's own future stays
                    // small (it is built, moved and boxed on every request).
                    Box::pin(namidb_query::with_auto_index_hints(
                        hints,
                        namidb_query::with_query_memory(
                            budget.clone(),
                            execute_with_limits(&plan, &snap, &params, deadline, row_cap),
                        ),
                    ))
                    .await
                };
                laps.executed();
                let rows = rows.and_then(|rows| charge_json_response(budget.as_deref(), rows));
                let elapsed = started.elapsed();
                // 3.6 gate r4 (T03.B): the body is built here, on the
                // query's thread (`read_body`).
                let output =
                    rows.and_then(|rows| read_body::ReadOutput::build(&plan, rows, body_on_thread));
                if let Some(timing) = timing {
                    timing.finish();
                }
                laps.leave();
                (elapsed, output, laps)
            }
        };
        clock.skip();
        let spawned = std::time::Instant::now();
        let (result, cost) = match inline {
            Some(_slot) => isolate::run_read_inline_measured(read).await,
            None => {
                isolate::run_read_isolated_measured(request.query_deadline(read_timeout), read)
                    .await
            }
        };
        let (elapsed, result, laps) = result;
        laps.note(&mut clock, spawned);
        auto_index::offer(&state.auto_index_target(), hints.take());
        match result {
            Ok(output) => {
                let mut response = output.into_response(&plan);
                // 3.8: `"stats": true` asks for the statement's CPU and
                // waits in a response header.
                if req.stats {
                    if let Ok(value) = HeaderValue::from_str(&cost.header_value()) {
                        response.headers_mut().insert(STATEMENT_STATS_HEADER, value);
                    }
                }
                clock.lap(statement_overhead::Phase::Body);
                clock.commit();
                ObservedQuery {
                    kind: Some(QueryKind::Read),
                    ok: true,
                    elapsed,
                    response,
                }
            }
            Err(e) => ObservedQuery {
                kind: Some(QueryKind::Read),
                ok: false,
                elapsed,
                response: exec_failure_response_in(
                    "read execution failed",
                    &e,
                    refusal::ExecContext::current().with_timing(refusal::ReadTiming::since(
                        request.arrived,
                        admitted_at,
                        read_timeout,
                    )),
                ),
            },
        }
    }
}

#[derive(Serialize)]
struct FlushResponse {
    ssts_written: usize,
    bloom_sidecars_written: usize,
    manifest_version: u64,
}

/// `GET /v0/admin/queries` — the in-flight query list. Role-gated
/// like the other admin routes, and NEVER on the unauthenticated /v0/metrics:
/// entries carry statement text.
async fn admin_queries(
    State(state): State<AppState>,
    Extension(principal): Extension<Principal>,
) -> Response {
    if !principal.allows_write() {
        return (
            StatusCode::FORBIDDEN,
            Json(ErrorBody {
                error: "this token is read-only; the query list is forbidden".into(),
            }),
        )
            .into_response();
    }
    Json(serde_json::json!({ "queries": state.metrics.queries().list(None) })).into_response()
}

/// `POST /v0/admin/queries/:id/cancel` — flip one in-flight query's cancel
/// flag. The query aborts at its next cooperative probe with "query
/// cancelled by administrator" and its writer/session recovers through the
/// same discard path an error takes. 404 = already finished or never
/// existed (cancel is never retroactive).
async fn admin_cancel_query(
    State(state): State<AppState>,
    Extension(principal): Extension<Principal>,
    axum::extract::Path(id): axum::extract::Path<u64>,
) -> Response {
    if !principal.allows_write() {
        return (
            StatusCode::FORBIDDEN,
            Json(ErrorBody {
                error: "this token is read-only; query cancel is forbidden".into(),
            }),
        )
            .into_response();
    }
    if state.metrics.queries().cancel(id, None) {
        Json(serde_json::json!({ "cancelled": id })).into_response()
    } else {
        (
            StatusCode::NOT_FOUND,
            Json(ErrorBody {
                error: format!("no in-flight query with id {id}"),
            }),
        )
            .into_response()
    }
}

/// Multi-tenant twins: the view and the cancel are scoped to the request's
/// namespace, so a tenant-scoped token can neither read nor kill another
/// tenant's queries.
async fn admin_queries_multi(
    State(shared): State<SharedAppState>,
    Extension(principal): Extension<Principal>,
    axum::extract::Path(namespace): axum::extract::Path<String>,
) -> Response {
    if !principal.allows_write() {
        return (
            StatusCode::FORBIDDEN,
            Json(ErrorBody {
                error: "this token is read-only; the query list is forbidden".into(),
            }),
        )
            .into_response();
    }
    Json(serde_json::json!({
        "queries": shared.metrics.queries().list(Some(namespace.as_str()))
    }))
    .into_response()
}

/// Header/default-namespace twins, matching every other admin route (an
/// operator polling `/v0/admin/queries` on a multi-tenant server got a 404
/// before these existed — third field report follow-up).
async fn admin_queries_multi_unprefixed(
    State(shared): State<SharedAppState>,
    Extension(principal): Extension<Principal>,
    headers: axum::http::HeaderMap,
) -> Response {
    let namespace = namespace_from_header(&shared, &headers);
    admin_queries_multi(
        State(shared),
        Extension(principal),
        axum::extract::Path(namespace),
    )
    .await
}

async fn admin_cancel_query_multi_unprefixed(
    State(shared): State<SharedAppState>,
    Extension(principal): Extension<Principal>,
    headers: axum::http::HeaderMap,
    axum::extract::Path(id): axum::extract::Path<u64>,
) -> Response {
    let namespace = namespace_from_header(&shared, &headers);
    admin_cancel_query_multi(
        State(shared),
        Extension(principal),
        axum::extract::Path((namespace, id)),
    )
    .await
}

async fn admin_cancel_query_multi(
    State(shared): State<SharedAppState>,
    Extension(principal): Extension<Principal>,
    axum::extract::Path((namespace, id)): axum::extract::Path<(String, u64)>,
) -> Response {
    if !principal.allows_write() {
        return (
            StatusCode::FORBIDDEN,
            Json(ErrorBody {
                error: "this token is read-only; query cancel is forbidden".into(),
            }),
        )
            .into_response();
    }
    if shared
        .metrics
        .queries()
        .cancel(id, Some(namespace.as_str()))
    {
        Json(serde_json::json!({ "cancelled": id })).into_response()
    } else {
        (
            StatusCode::NOT_FOUND,
            Json(ErrorBody {
                error: format!("no in-flight query with id {id} in this namespace"),
            }),
        )
            .into_response()
    }
}

/// `POST /v0/admin/compact` — drain L0 and block until it is done.
///
/// The periodic scheduler is deliberately incremental (one bucket per
/// tick), which is right for steady state and wrong right after a bulk
/// load: L0 sat hundreds of files deep and the NEXT load ran an order of
/// magnitude slower (449.9s vs 45.8s for the same writes) with no way to
/// ask the server to catch up. Excluded from the request timeout like the
/// admin flush, and single-flighted through the same permit so two
/// operators cannot prepare the same merges twice.
async fn admin_compact(
    State(state): State<AppState>,
    Extension(principal): Extension<Principal>,
) -> Response {
    if !principal.allows_write() {
        return (
            StatusCode::FORBIDDEN,
            Json(ErrorBody {
                error: "this token is read-only; admin compact is forbidden".into(),
            }),
        )
            .into_response();
    }
    // Its OWN gate: a drain legitimately runs for minutes, and sharing the
    // flush gate would hold the memory-pressure escape hatch shut for all of
    // it. Bound to a named permit so it lives for the whole drain — `_` would
    // drop it immediately and defeat the single-flight entirely.
    let Ok(_compact_permit) =
        tokio::time::timeout(ADMIN_FLUSH_WAIT, state.memory.admin_compact_permit()).await
    else {
        return admin_compact_busy_response();
    };
    match maintenance::drain_compaction(
        &state.compaction_scheduler,
        &state.writer,
        &state.snapshot,
        &state.writer_health,
        &state.namespace,
        &state.metrics,
        None,
    )
    .await
    {
        Ok(summary) => Json(summary).into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(ErrorBody {
                error: format!("compaction failed: {e}"),
            }),
        )
            .into_response(),
    }
}

fn admin_compact_busy_response() -> Response {
    (
        StatusCode::SERVICE_UNAVAILABLE,
        Json(ErrorBody {
            error: "another flush or compaction is already running; retry shortly".into(),
        }),
    )
        .into_response()
}

/// Multi-tenant twins, including the header/default-namespace form every
/// other admin route accepts.
async fn admin_compact_multi(
    State(shared): State<SharedAppState>,
    Extension(principal): Extension<Principal>,
    axum::extract::Path(namespace): axum::extract::Path<String>,
) -> Response {
    dispatch_admin_compact_multi(&shared, &namespace, &principal).await
}

async fn admin_compact_multi_unprefixed(
    State(shared): State<SharedAppState>,
    Extension(principal): Extension<Principal>,
    headers: axum::http::HeaderMap,
) -> Response {
    let namespace = namespace_from_header(&shared, &headers);
    dispatch_admin_compact_multi(&shared, &namespace, &principal).await
}

async fn dispatch_admin_compact_multi(
    shared: &SharedAppState,
    namespace: &str,
    principal: &Principal,
) -> Response {
    if !principal.allows_write() {
        return (
            StatusCode::FORBIDDEN,
            Json(ErrorBody {
                error: "this token is read-only; admin compact is forbidden".into(),
            }),
        )
            .into_response();
    }
    let Ok(_compact_permit) =
        tokio::time::timeout(ADMIN_FLUSH_WAIT, shared.memory.admin_compact_permit()).await
    else {
        return admin_compact_busy_response();
    };
    // This route bypasses query admission, so refresh the gauge and refuse to
    // recover a COLD namespace while over the ceiling: unlike a flush, a drain
    // releases nothing, so opening a cold writer here would only add memory
    // while the process is already refusing work.
    let _ = shared.memory.sample();
    let ns_state = if shared.memory.over_limit() {
        match shared.registry.get_if_open(namespace).await {
            Some(ns) => ns,
            None => {
                return (
                    StatusCode::SERVICE_UNAVAILABLE,
                    Json(ErrorBody {
                        error: format!(
                            "process memory pressure: namespace '{namespace}' is not open; \
                             refusing to recover a cold writer for admin compact"
                        ),
                    }),
                )
                    .into_response();
            }
        }
    } else {
        match shared.registry.get_or_open(namespace).await {
            Ok(ns) => ns,
            Err(e) => return namespace_open_error(e),
        }
    };
    // A namespace retired while we waited for the permit must not be revived
    // by this drain: the replacement writer owns the manifest now, and
    // compacting through the retired handle would install over it.
    if ns_state.is_retired() {
        return namespace_retired_response();
    }
    match maintenance::drain_compaction(
        &ns_state.compaction_scheduler,
        &ns_state.writer,
        &ns_state.snapshot,
        &ns_state.writer_health,
        &ns_state.namespace,
        &shared.metrics,
        None,
    )
    .await
    {
        Ok(summary) => Json(summary).into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(ErrorBody {
                error: format!("compaction failed: {e}"),
            }),
        )
            .into_response(),
    }
}

/// Body of `POST /v0/admin/sweep`; every field is optional and an empty body
/// means all defaults.
#[derive(Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
struct AdminSweepRequest {
    /// Build the live set from every manifest version in the restore point
    /// window, so orphans written inside the window are reclaimed too.
    #[serde(default)]
    exact_window: bool,
    /// Age guard for objects no manifest version ever referenced. Defaults to
    /// the server's `--sweep-min-age`; floored at
    /// [`ADMIN_SWEEP_MIN_AGE_FLOOR`].
    #[serde(default)]
    min_age_secs: Option<u64>,
    /// Report only. Defaults to the opposite of the server's
    /// `--sweep-delete`.
    #[serde(default)]
    dry_run: Option<bool>,
    /// Restore point thinning (`--sweep-thin-accelerators`) for this sweep.
    /// `true` on a dry run reports what thinning would mark and delete even
    /// when the server's flag is off (with the default grace and cap); a
    /// deleting sweep may ask for it only when the flag is on. `false` turns
    /// it off for this sweep. Absent: the server's setting.
    #[serde(default)]
    thin_accelerators: Option<bool>,
}

/// Smallest `min_age` an admin sweep runs with, whatever the request asks
/// for: an object younger than this may be an upload whose manifest CAS has
/// not landed yet.
const ADMIN_SWEEP_MIN_AGE_FLOOR: Duration = Duration::from_secs(600);

impl AdminSweepRequest {
    fn parse(body: &[u8]) -> Result<Self, Box<Response>> {
        if body.iter().all(u8::is_ascii_whitespace) {
            return Ok(Self::default());
        }
        serde_json::from_slice(body).map_err(|e| {
            (
                StatusCode::BAD_REQUEST,
                Json(ErrorBody {
                    error: format!("invalid sweep request: {e}"),
                }),
            )
                .into_response()
                .into()
        })
    }

    fn options(&self, settings: maintenance::SweepSettings, horizon: u64) -> SweepOptions {
        let min_age = self
            .min_age_secs
            .map(Duration::from_secs)
            .unwrap_or(settings.min_age)
            .max(ADMIN_SWEEP_MIN_AGE_FLOOR);
        let delete = self.delete(&settings);
        let thin = match self.thin_accelerators {
            Some(false) => None,
            Some(true) if !delete => settings
                .guards
                .thin
                .or(Some(namidb_storage::ThinOptions::default())),
            _ => settings.guards.thin,
        };
        SweepOptions {
            exact_window: self.exact_window,
            min_age,
            superseded_min_age: settings.superseded_min_age.min(min_age),
            delete,
            thin,
            ..settings.options(horizon)
        }
    }

    fn delete(&self, settings: &maintenance::SweepSettings) -> bool {
        self.dry_run.map_or(settings.delete, |dry_run| !dry_run)
    }

    /// A deleting sweep cannot turn thinning on: only the server's flag can.
    #[allow(clippy::result_large_err)] // the Err is the finished HTTP response
    fn check_thin(&self, settings: &maintenance::SweepSettings) -> Result<(), Response> {
        if self.thin_accelerators == Some(true)
            && self.delete(settings)
            && settings.guards.thin.is_none()
        {
            return Err((
                StatusCode::BAD_REQUEST,
                Json(ErrorBody {
                    error: "restore point thinning is off on this server \
                            (--sweep-thin-accelerators); only a dry run may ask for it"
                        .into(),
                }),
            )
                .into_response());
        }
        Ok(())
    }
}

/// How long an admin sweep waits for this engine's writer claim (G1) before
/// it answers `503 writer_not_claimed`.
const ADMIN_SWEEP_CLAIM_WAIT: Duration = Duration::from_secs(60);

/// The handles one admin sweep runs against.
struct AdminSweepTarget<'a> {
    scheduler: &'a CompactionScheduler,
    history: &'a ManifestStore,
    snapshot: &'a SnapshotCell,
    writer: &'a Mutex<WriterSession>,
    /// The incarnation was evicted (or its deferred claim gave up).
    retired: &'a (dyn Fn() -> bool + Send + Sync),
    namespace: &'a str,
    metrics: &'a Metrics,
}

/// G1: wait (bounded) until this engine holds the namespace's writer claim.
/// Nothing may be deleted before it: a previous writer this process has not
/// fenced yet may still be committing, and an interrupted commit at the next
/// version has not been judged (adopted or dropped) yet. A deferred claim
/// holds the writer mutex until it finishes, so acquiring the mutex waits
/// for it; a claim that gave up leaves the session unclaimed (and the
/// incarnation retired).
#[allow(clippy::result_large_err)] // the Err is the finished HTTP response
async fn await_writer_claim(target: &AdminSweepTarget<'_>) -> Result<(), Response> {
    let claimed = match tokio::time::timeout(ADMIN_SWEEP_CLAIM_WAIT, target.writer.lock()).await {
        Ok(writer) => writer.is_claimed(),
        Err(_) => false,
    };
    if claimed && !(target.retired)() {
        return Ok(());
    }
    target.metrics.count_admin_sweep_unclaimed();
    warn!(
        namespace = %target.namespace,
        "admin sweep refused: this engine does not hold the writer claim"
    );
    // 3.8: `code: "writer_unavailable"`; the `error` text stays the
    // 3.7 marker operators match on.
    Err(
        refusal::Refusal::new("writer_unavailable", "writer_not_claimed")
            .detail("reason", "not_claimed")
            .field("applied", false)
            .into_response(),
    )
}

/// Run one sweep for a namespace on behalf of `POST /v0/admin/sweep`: wait
/// for this engine's writer claim (G1), take the scheduler's sweep guard (so
/// no compaction prepare is between upload and install while the sweep
/// classifies and deletes), probe the store's clock and refresh the restore
/// point window at the store's time (G2), then sweep.
async fn admin_sweep_run(
    target: AdminSweepTarget<'_>,
    settings: maintenance::SweepSettings,
    request: &AdminSweepRequest,
) -> Response {
    if let Err(response) = request.check_thin(&settings) {
        return response;
    }
    if let Err(response) = await_writer_claim(&target).await {
        return response;
    }
    let _sweep_guard = target.scheduler.sweep_guard().await;
    let options = target
        .scheduler
        .sweep_options(request.options(settings, target.snapshot.retention_horizon()));
    match maintenance::guarded_cycle(
        target.history,
        &settings,
        Some(options),
        _sweep_guard.beside_steps(),
        target.namespace,
        target.metrics,
    )
    .await
    {
        maintenance::GuardedCycle::Swept(Ok(report)) => Json(report).into_response(),
        maintenance::GuardedCycle::Swept(Err(e)) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(ErrorBody {
                error: format!("sweep failed: {e}"),
            }),
        )
            .into_response(),
        maintenance::GuardedCycle::Refused(refusal) => {
            (StatusCode::SERVICE_UNAVAILABLE, Json(refusal.body())).into_response()
        }
        maintenance::GuardedCycle::Idle | maintenance::GuardedCycle::Refreshed => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(ErrorBody {
                error: "sweep did not run".into(),
            }),
        )
            .into_response(),
    }
}

fn admin_sweep_forbidden() -> Response {
    (
        StatusCode::FORBIDDEN,
        Json(ErrorBody {
            error: "this token is read-only; admin sweep is forbidden".into(),
        }),
    )
        .into_response()
}

/// `POST /v0/admin/sweep` — run the orphan sweep now and return its report.
///
/// Optional JSON body `{ "exact_window": bool, "min_age_secs": u64,
/// "dry_run": bool, "thin_accelerators": bool }`. `exact_window` reclaims garbage inside the restore
/// point window (one manifest read per version in it). Outside the request
/// timeout like the other maintenance routes: the sweep waits for an
/// in-flight compaction pass to install first.
async fn admin_sweep(
    State(state): State<AppState>,
    Extension(principal): Extension<Principal>,
    body: axum::body::Bytes,
) -> Response {
    if !principal.allows_write() {
        return admin_sweep_forbidden();
    }
    let request = match AdminSweepRequest::parse(&body) {
        Ok(request) => request,
        Err(response) => return *response,
    };
    let retired = || state.incarnation_retired();
    admin_sweep_run(
        AdminSweepTarget {
            scheduler: &state.compaction_scheduler,
            history: &state.history,
            snapshot: &state.snapshot,
            writer: &state.writer,
            retired: &retired,
            namespace: &state.namespace,
            metrics: &state.metrics,
        },
        *state.sweep,
        &request,
    )
    .await
}

async fn admin_sweep_multi(
    State(shared): State<SharedAppState>,
    Extension(principal): Extension<Principal>,
    axum::extract::Path(namespace): axum::extract::Path<String>,
    body: axum::body::Bytes,
) -> Response {
    dispatch_admin_sweep_multi(&shared, &namespace, &principal, &body).await
}

async fn admin_sweep_multi_unprefixed(
    State(shared): State<SharedAppState>,
    Extension(principal): Extension<Principal>,
    headers: axum::http::HeaderMap,
    body: axum::body::Bytes,
) -> Response {
    let namespace = namespace_from_header(&shared, &headers);
    dispatch_admin_sweep_multi(&shared, &namespace, &principal, &body).await
}

async fn dispatch_admin_sweep_multi(
    shared: &SharedAppState,
    namespace: &str,
    principal: &Principal,
    body: &[u8],
) -> Response {
    if !principal.allows_write() {
        return admin_sweep_forbidden();
    }
    let request = match AdminSweepRequest::parse(body) {
        Ok(request) => request,
        Err(response) => return *response,
    };
    // The sweep needs the namespace's in-process reader horizon and its
    // compaction scheduler, so it runs on the open namespace. Like the admin
    // compact, refuse to recover a cold writer under memory pressure.
    let _ = shared.memory.sample();
    let ns_state = if shared.memory.over_limit() {
        match shared.registry.get_if_open(namespace).await {
            Some(ns) => ns,
            None => {
                return (
                    StatusCode::SERVICE_UNAVAILABLE,
                    Json(ErrorBody {
                        error: format!(
                            "process memory pressure: namespace '{namespace}' is not open; \
                             refusing to recover a cold writer for admin sweep"
                        ),
                    }),
                )
                    .into_response();
            }
        }
    } else {
        match shared.registry.get_or_open(namespace).await {
            Ok(ns) => ns,
            Err(e) => return namespace_open_error(e),
        }
    };
    if ns_state.is_retired() {
        return namespace_retired_response();
    }
    let retired = || ns_state.is_retired();
    admin_sweep_run(
        AdminSweepTarget {
            scheduler: &ns_state.compaction_scheduler,
            history: &ns_state.history,
            snapshot: &ns_state.snapshot,
            writer: &ns_state.writer,
            retired: &retired,
            namespace: &ns_state.namespace,
            metrics: &shared.metrics,
        },
        shared.registry.sweep_settings(),
        &request,
    )
    .await
}

async fn admin_flush(
    State(state): State<AppState>,
    Extension(principal): Extension<Principal>,
) -> Response {
    // Admin flush is an operator maintenance action (no Cypher, no plan), so it
    // is intentionally gated by role only — not by the AuthzHook, which decides
    // on a `LogicalPlan`. A flush touches no user data the way a query does;
    // restricting who may operate the server is the deployment's concern (mTLS /
    // network ACL on the admin route), consistent with how `/v0/admin/*` is
    // treated. A read-only token may not trigger it.
    if !principal.allows_write() {
        return (
            StatusCode::FORBIDDEN,
            Json(ErrorBody {
                error: "this token is read-only; admin flush is forbidden".into(),
            }),
        )
            .into_response();
    }

    // The storage flush owns an RAII restore guard from `memtable.freeze()`
    // until manifest success. A disconnected client therefore cancels this
    // future safely and, unlike a detached task, cannot leave an unbounded
    // queue of hidden flush waiters behind the process-wide semaphore.
    run_admin_flush(state).await
}

/// Bound for the admin-flush waits (the process-wide flush permit and the
/// writer mutex). This route is excluded from the request timeout, so an
/// unbounded wait pins one global HTTP concurrency slot per queued client —
/// enough stuck clients exhaust the cap and starve reads process-wide (the
/// disk-full field outage, item 40). A 503 keeps the slot economy honest.
const ADMIN_FLUSH_WAIT: Duration = Duration::from_secs(30);

fn admin_flush_busy_response() -> Response {
    (
        StatusCode::SERVICE_UNAVAILABLE,
        Json(ErrorBody {
            error: "another flush is already running; retry shortly".into(),
        }),
    )
        .into_response()
}

#[derive(serde::Deserialize)]
struct BackupRequest {
    /// Destination namespace URI. Must sit inside the operator-configured
    /// `--backup-target-uri` prefix.
    to: String,
    /// Source manifest version to pin; `None` = current committed. Not
    /// checked against the restore point window; prefer `as_of`.
    #[serde(default)]
    version: Option<u64>,
    /// Copy the namespace as it was at a restore point: an RFC 3339 instant
    /// (the newest version committed at or before it) or a manifest version
    /// (a JSON integer). Must fall inside the restore point window
    /// (`GET /v0/admin/restore-points`). Exclusive with `version`.
    #[serde(default)]
    as_of: Option<AsOfParam>,
    /// Overwrite an existing destination pointer.
    #[serde(default)]
    force: bool,
    /// Re-read and checksum every copied object.
    #[serde(default)]
    verify: bool,
}

/// 403 for a backup `to` or restore `from` outside the `--backup-target-uri`
/// allowlist, or `None` when it is inside. The comparison is
/// [`namidb_storage::check_uri_within_prefix`]: same scheme and bucket, a
/// segment-wise path prefix with no `.`/`..`/empty segments after it, and
/// every store option (`endpoint`, `region`, …) fixed by the prefix, so
/// `s3://backups/namidb` admits `s3://backups/namidb/b1?ns=b1` but neither
/// `s3://backups/namidb-evil` nor `s3://backups/namidb/../x` nor
/// `…?ns=b1&endpoint=…`.
fn outside_allowlist_response(uri: &str, prefix: &str, role: &str) -> Option<Response> {
    let reason = namidb_storage::check_uri_within_prefix(uri, prefix).err()?;
    Some(
        (
            StatusCode::FORBIDDEN,
            Json(ErrorBody {
                error: format!(
                    "{role} is outside the --backup-target-uri allowlist (`{prefix}`): {reason}"
                ),
            }),
        )
            .into_response(),
    )
}

/// `POST /v0/admin/backup` — copy a point-in-time snapshot of this
/// namespace to an allowlisted destination. Live-safe by design: the copy
/// pins a manifest version with a durable retention lease the janitor
/// honours (see `namidb_storage::backup`), so no writer pause is needed and
/// the writer lock is never taken. Single-tenant only.
async fn admin_backup(
    State(state): State<AppState>,
    Extension(principal): Extension<Principal>,
    Json(req): Json<BackupRequest>,
) -> Response {
    // Same role gate as admin flush: an operator action, not a query.
    if !principal.allows_write() {
        return (
            StatusCode::FORBIDDEN,
            Json(ErrorBody {
                error: "this token is read-only; admin backup is forbidden".into(),
            }),
        )
            .into_response();
    }
    let Some(backup) = state.backup.clone() else {
        return (
            StatusCode::FORBIDDEN,
            Json(ErrorBody {
                error: "admin backup is disabled: set --backup-target-uri / \
                        NAMIDB_BACKUP_TARGET_URI to allowlist destinations"
                    .into(),
            }),
        )
            .into_response();
    };
    // The allowlist is the security boundary: the server's ambient cloud
    // credentials write wherever this URI says, so only operator-blessed
    // prefixes are acceptable.
    if let Some(refused) = outside_allowlist_response(&req.to, &backup.target_prefix, "destination")
    {
        return refused;
    }
    // Single-flight with a bounded wait: this route sits outside the request
    // timeout, so unbounded waiters would pin global concurrency slots
    // (the read slot economy).
    let Ok(Ok(_permit)) = tokio::time::timeout(ADMIN_FLUSH_WAIT, backup.permit.acquire()).await
    else {
        return backup_busy_response();
    };
    run_backup_copy(backup.store.clone(), backup.paths.clone(), &req).await
}

fn backup_busy_response() -> Response {
    (
        StatusCode::SERVICE_UNAVAILABLE,
        Json(ErrorBody {
            error: "another backup is already running; retry shortly".into(),
        }),
    )
        .into_response()
}

/// Multi-tenant twin of [`backup_busy_response`]: there, backups and
/// restores share one process-wide permit.
fn snapshot_copy_busy_response() -> Response {
    (
        StatusCode::SERVICE_UNAVAILABLE,
        Json(ErrorBody {
            error: "another backup or restore is already running; retry shortly".into(),
        }),
    )
        .into_response()
}

/// A backup's `as_of`: a JSON integer is a manifest version, a string an
/// RFC 3339 instant.
#[derive(serde::Deserialize, Debug, Clone)]
#[serde(untagged)]
enum AsOfParam {
    Version(u64),
    Time(String),
}

/// A JSON error body with a machine-readable `code` and extra fields.
fn coded_error(
    status: StatusCode,
    code: &str,
    error: String,
    extra: serde_json::Value,
) -> Response {
    let mut body = serde_json::json!({ "error": error, "code": code });
    if let (Some(body), Some(extra)) = (body.as_object_mut(), extra.as_object()) {
        body.extend(extra.clone());
    }
    (status, Json(body)).into_response()
}

/// The source version a backup pins: `version` as given, or `as_of`
/// resolved against the namespace's restore point window. `Err` is the
/// response to send instead of copying.
async fn backup_source_version(
    src_store: &Arc<dyn object_store::ObjectStore>,
    src_paths: &namidb_storage::NamespacePaths,
    req: &BackupRequest,
) -> std::result::Result<Option<u64>, Box<Response>> {
    let as_of = match (&req.as_of, req.version) {
        (None, version) => return Ok(version),
        (Some(_), Some(_)) => {
            return Err(Box::new(coded_error(
                StatusCode::BAD_REQUEST,
                "invalid_as_of",
                "pass either `version` or `as_of`, not both".into(),
                serde_json::Value::Null,
            )))
        }
        (Some(AsOfParam::Version(v)), None) => namidb_storage::AsOf::Version(*v),
        (Some(AsOfParam::Time(raw)), None) => match chrono::DateTime::parse_from_rfc3339(raw) {
            Ok(t) => namidb_storage::AsOf::Time(t.with_timezone(&chrono::Utc)),
            Err(e) => {
                return Err(Box::new(coded_error(
                    StatusCode::BAD_REQUEST,
                    "invalid_as_of",
                    format!(
                        "`as_of` must be an RFC 3339 timestamp (e.g. \
                             2026-11-03T10:00:00Z) or a manifest version: {e}"
                    ),
                    serde_json::Value::Null,
                )))
            }
        },
    };
    let history = ManifestStore::new(src_store.clone(), src_paths.clone());
    match namidb_storage::resolve_restore_point(&history, as_of).await {
        Ok(namidb_storage::RestorePointResolution::Found(point)) => Ok(Some(point.version)),
        Ok(namidb_storage::RestorePointResolution::OutOfWindow(window)) => {
            Err(Box::new(coded_error(
                StatusCode::NOT_FOUND,
                "restore_point_unavailable",
                format!(
                    "`as_of` is outside the restore point window (versions {} to {}, \
                 committed {} to {})",
                    window.earliest.version,
                    window.latest.version,
                    window.earliest.created_at.to_rfc3339(),
                    window.latest.created_at.to_rfc3339()
                ),
                serde_json::json!({ "earliest": window.earliest, "latest": window.latest }),
            )))
        }
        Ok(namidb_storage::RestorePointResolution::InFuture { now }) => Err(Box::new(coded_error(
            StatusCode::BAD_REQUEST,
            "as_of_in_future",
            format!(
                "`as_of` is later than the server's clock ({})",
                now.to_rfc3339()
            ),
            serde_json::Value::Null,
        ))),
        Err(e) => Err(Box::new(history_error_response(e, "backup"))),
    }
}

/// Map a failure to read a namespace's manifest history: 404 when the
/// namespace has no manifest at all, else the snapshot-copy mapping.
fn history_error_response(e: namidb_storage::Error, op: &str) -> Response {
    match e {
        namidb_storage::Error::ObjectStore(object_store::Error::NotFound { .. })
        | namidb_storage::Error::ManifestNotFound(_) => coded_error(
            StatusCode::NOT_FOUND,
            "namespace_not_found",
            format!("{op} failed: the namespace has no committed manifest: {e}"),
            serde_json::Value::Null,
        ),
        e => snapshot_copy_response(Err(e), op),
    }
}

/// The copy itself plus its error mapping, shared by the single-tenant and
/// multi-tenant handlers. Gating (role, allowlist, single-flight) is the
/// caller's job.
async fn run_backup_copy(
    src_store: Arc<dyn object_store::ObjectStore>,
    src_paths: namidb_storage::NamespacePaths,
    req: &BackupRequest,
) -> Response {
    let version = match backup_source_version(&src_store, &src_paths, req).await {
        Ok(version) => version,
        Err(response) => return *response,
    };
    let (dst_store, dst_paths) = match namidb_storage::parse_uri(&req.to) {
        Ok(parsed) => parsed,
        Err(e) => {
            return (
                StatusCode::BAD_REQUEST,
                Json(ErrorBody {
                    error: format!("invalid backup destination: {e}"),
                }),
            )
                .into_response();
        }
    };
    // A forced backup is a retry into the backup's own destination: keep the
    // objects an earlier attempt already finished instead of copying the
    // whole snapshot again.
    let copied = namidb_storage::copy_namespace_snapshot_resumable(
        src_store, src_paths, dst_store, dst_paths, version, req.force, req.verify, req.force,
    )
    .await;
    snapshot_copy_response(copied, "backup")
}

/// Map a [`namidb_storage::copy_namespace_snapshot`] outcome to the admin
/// backup/restore response. `op` names the operation in the 500 message.
fn snapshot_copy_response(
    copied: namidb_storage::Result<namidb_storage::SnapshotCopyReport>,
    op: &str,
) -> Response {
    match copied {
        Ok(report) => Json(serde_json::json!({
            "source_version": report.source_version,
            "source_created_at": report.source_created_at,
            "objects_copied": report.objects_copied,
            "bytes_copied": report.bytes_copied,
        }))
        .into_response(),
        // Destination already has a pointer / version reclaimed mid-copy /
        // verify mismatch: the caller's request cannot succeed as posed.
        Err(namidb_storage::Error::Precondition(msg)) => {
            (StatusCode::CONFLICT, Json(ErrorBody { error: msg })).into_response()
        }
        Err(e) if e.is_local_persistence() => {
            persistence_degraded_response(&persistence_degraded_reason(&e))
        }
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(ErrorBody {
                error: format!("{op} failed: {e}"),
            }),
        )
            .into_response(),
    }
}

/// `/:namespace/v0/admin/backup` — the multi-tenant twin of
/// [`admin_backup`]: same allowlist boundary, a PROCESS-WIDE single-flight
/// (one multi-GB copy at a time across all namespaces), and per-namespace
/// source paths resolved WITHOUT opening the namespace (the copy reads
/// committed state only, so cold namespaces stay cold). Namespace-scoped
/// tokens are enforced by `require_auth_multi` before this runs.
async fn admin_backup_multi(
    Path(namespace): Path<String>,
    State(shared): State<SharedAppState>,
    Extension(principal): Extension<Principal>,
    Json(req): Json<BackupRequest>,
) -> Response {
    dispatch_admin_backup_multi(&shared, &namespace, &principal, req).await
}

async fn admin_backup_multi_unprefixed(
    State(shared): State<SharedAppState>,
    Extension(principal): Extension<Principal>,
    headers: axum::http::HeaderMap,
    Json(req): Json<BackupRequest>,
) -> Response {
    let namespace = namespace_from_header(&shared, &headers);
    dispatch_admin_backup_multi(&shared, &namespace, &principal, req).await
}

async fn dispatch_admin_backup_multi(
    shared: &SharedAppState,
    namespace: &str,
    principal: &Principal,
    req: BackupRequest,
) -> Response {
    if !principal.allows_write() {
        return (
            StatusCode::FORBIDDEN,
            Json(ErrorBody {
                error: "this token is read-only; admin backup is forbidden".into(),
            }),
        )
            .into_response();
    }
    let Some(prefix) = shared.backup_target_prefix.as_deref() else {
        return (
            StatusCode::FORBIDDEN,
            Json(ErrorBody {
                error: "admin backup is disabled: set --backup-target-uri / \
                        NAMIDB_BACKUP_TARGET_URI to allowlist destinations"
                    .into(),
            }),
        )
            .into_response();
    };
    if let Some(refused) = outside_allowlist_response(&req.to, prefix, "destination") {
        return refused;
    }
    let (src_store, src_paths) = match shared.registry.backup_source(namespace) {
        Ok(source) => source,
        Err(e) => {
            return (
                StatusCode::BAD_REQUEST,
                Json(ErrorBody {
                    error: format!("namespace `{namespace}`: {e}"),
                }),
            )
                .into_response();
        }
    };
    let Ok(Ok(_permit)) =
        tokio::time::timeout(ADMIN_FLUSH_WAIT, shared.backup_permit.acquire()).await
    else {
        return snapshot_copy_busy_response();
    };
    run_backup_copy(src_store, src_paths, &req).await
}

/// Query string of `GET /v0/admin/restore-points`.
#[derive(serde::Deserialize)]
struct RestorePointsQuery {
    /// Page size, `1..=1000`; default 100.
    #[serde(default)]
    limit: Option<usize>,
    /// Only versions strictly below this one (the previous page's
    /// `next_before`).
    #[serde(default)]
    before: Option<u64>,
}

const DEFAULT_RESTORE_POINT_PAGE: usize = 100;

/// `GET /v0/admin/restore-points` — the namespace's restore point window and
/// one page of its points, newest first. Read-write tokens only, like every
/// admin route. Reads committed state; never takes the writer lock.
async fn admin_restore_points(
    State(state): State<AppState>,
    Extension(principal): Extension<Principal>,
    axum::extract::Query(query): axum::extract::Query<RestorePointsQuery>,
) -> Response {
    if !principal.allows_write() {
        return restore_points_forbidden();
    }
    restore_points_response(&state.history, &query).await
}

fn restore_points_forbidden() -> Response {
    (
        StatusCode::FORBIDDEN,
        Json(ErrorBody {
            error: "this token is read-only; admin restore points are forbidden".into(),
        }),
    )
        .into_response()
}

async fn restore_points_response(history: &ManifestStore, query: &RestorePointsQuery) -> Response {
    let limit = query.limit.unwrap_or(DEFAULT_RESTORE_POINT_PAGE);
    if limit == 0 || limit > namidb_storage::MAX_RESTORE_POINT_PAGE {
        return coded_error(
            StatusCode::BAD_REQUEST,
            "invalid_limit",
            format!(
                "`limit` must be between 1 and {}",
                namidb_storage::MAX_RESTORE_POINT_PAGE
            ),
            serde_json::Value::Null,
        );
    }
    match namidb_storage::list_restore_points(history, query.before, limit).await {
        Ok(page) => {
            let lease = page.window.lease;
            Json(serde_json::json!({
                "enabled": lease.is_some(),
                "retention_secs": lease.map(|l| l.retention.as_secs()),
                "lease_expires_at": lease.map(|l| l.expires_at),
                "earliest": page.window.earliest,
                "latest": page.window.latest,
                "points": page.points,
                "next_before": page.next_before,
            }))
            .into_response()
        }
        Err(e) => history_error_response(e, "listing restore points"),
    }
}

/// Multi-tenant twin of [`admin_restore_points`]. Reads the namespace's
/// committed history without opening it, like backup.
async fn admin_restore_points_multi(
    Path(namespace): Path<String>,
    State(shared): State<SharedAppState>,
    Extension(principal): Extension<Principal>,
    axum::extract::Query(query): axum::extract::Query<RestorePointsQuery>,
) -> Response {
    dispatch_admin_restore_points_multi(&shared, &namespace, &principal, &query).await
}

async fn admin_restore_points_multi_unprefixed(
    State(shared): State<SharedAppState>,
    Extension(principal): Extension<Principal>,
    headers: axum::http::HeaderMap,
    axum::extract::Query(query): axum::extract::Query<RestorePointsQuery>,
) -> Response {
    let namespace = namespace_from_header(&shared, &headers);
    dispatch_admin_restore_points_multi(&shared, &namespace, &principal, &query).await
}

async fn dispatch_admin_restore_points_multi(
    shared: &SharedAppState,
    namespace: &str,
    principal: &Principal,
    query: &RestorePointsQuery,
) -> Response {
    if !principal.allows_write() {
        return restore_points_forbidden();
    }
    let (store, paths) = match shared.registry.backup_source(namespace) {
        Ok(source) => source,
        Err(e) => {
            return (
                StatusCode::BAD_REQUEST,
                Json(ErrorBody {
                    error: format!("namespace `{namespace}`: {e}"),
                }),
            )
                .into_response();
        }
    };
    restore_points_response(&ManifestStore::new(store, paths), query).await
}

#[derive(serde::Deserialize)]
struct RestoreRequest {
    /// Source namespace URI (a backup). Must sit inside the operator-configured
    /// `--backup-target-uri` prefix.
    from: String,
    /// Source manifest version to restore; `None` = current committed.
    #[serde(default)]
    version: Option<u64>,
    /// Re-read and checksum every copied object.
    #[serde(default)]
    verify: bool,
}

/// `/:namespace/v0/admin/restore` — copy a backup into this namespace, which
/// must not exist yet. Multi-tenant only: a multi-tenant server keeps
/// namespaces at the store root, which an `s3://` URI cannot address, so the
/// offline `namidb restore` cannot reach them there.
///
/// There is no fencing against a live writer, so the target must be fresh:
/// the registry refuses (409) while the namespace is open or opening and
/// keeps it from opening until the copy ends, and a target that already has
/// a manifest pointer is refused (409). The source must sit inside the same
/// `--backup-target-uri` allowlist as backup destinations, and restores
/// share the backup single-flight (one copy at a time per process).
///
/// Retrying is safe as long as nothing opened the target in between (if
/// the process dies before `v0` lands and a request then opens the target,
/// bootstrap makes it an empty namespace and a retry gets 409; route no
/// traffic to a namespace until its restore succeeds). A target without a
/// pointer was never opened
/// (bootstrap writes `p0`), so whatever an interrupted copy left there is
/// deleted before copying; a copy that fails (including a `verify`
/// mismatch, after the pointer landed) deletes what it wrote before the
/// reservation is released. The copy runs on its own task, so a client that
/// goes away does not cut it short.
async fn admin_restore_multi(
    Path(namespace): Path<String>,
    State(shared): State<SharedAppState>,
    Extension(principal): Extension<Principal>,
    Json(req): Json<RestoreRequest>,
) -> Response {
    dispatch_admin_restore_multi(&shared, &namespace, &principal, req).await
}

async fn admin_restore_multi_unprefixed(
    State(shared): State<SharedAppState>,
    Extension(principal): Extension<Principal>,
    headers: axum::http::HeaderMap,
    Json(req): Json<RestoreRequest>,
) -> Response {
    let namespace = namespace_from_header(&shared, &headers);
    dispatch_admin_restore_multi(&shared, &namespace, &principal, req).await
}

async fn dispatch_admin_restore_multi(
    shared: &SharedAppState,
    namespace: &str,
    principal: &Principal,
    req: RestoreRequest,
) -> Response {
    if !principal.allows_write() {
        return (
            StatusCode::FORBIDDEN,
            Json(ErrorBody {
                error: "this token is read-only; admin restore is forbidden".into(),
            }),
        )
            .into_response();
    }
    let Some(prefix) = shared.backup_target_prefix.as_deref() else {
        return (
            StatusCode::FORBIDDEN,
            Json(ErrorBody {
                error: "admin restore is disabled: set --backup-target-uri / \
                        NAMIDB_BACKUP_TARGET_URI to allowlist backup locations"
                    .into(),
            }),
        )
            .into_response();
    };
    // Same boundary as backup destinations: the server's ambient credentials
    // read wherever this URI says, so only operator-blessed prefixes may be
    // copied into a namespace. The prefix is process-wide, not per tenant.
    if let Some(refused) = outside_allowlist_response(&req.from, prefix, "source") {
        return refused;
    }
    let (src_store, src_paths) = match namidb_storage::parse_uri(&req.from) {
        Ok(parsed) => parsed,
        Err(e) => {
            return (
                StatusCode::BAD_REQUEST,
                Json(ErrorBody {
                    error: format!("invalid restore source: {e}"),
                }),
            )
                .into_response();
        }
    };
    // Reserve the target before waiting for the permit, so nothing opens
    // (and bootstraps) it in between; it is fresh, so blocking it is free.
    let target = match shared.registry.begin_restore(namespace).await {
        Ok(guard) => guard,
        Err(registry::RestoreRefusal::InvalidNamespace(msg)) => {
            return (
                StatusCode::BAD_REQUEST,
                Json(ErrorBody {
                    error: format!("namespace `{namespace}`: invalid namespace: {msg}"),
                }),
            )
                .into_response();
        }
        Err(registry::RestoreRefusal::InUse(msg)) => {
            return (StatusCode::CONFLICT, Json(ErrorBody { error: msg })).into_response();
        }
    };
    let Ok(Ok(permit)) = tokio::time::timeout(
        ADMIN_FLUSH_WAIT,
        Arc::clone(&shared.backup_permit).acquire_owned(),
    )
    .await
    else {
        return snapshot_copy_busy_response();
    };
    // The task owns the reservation and the permit. Hyper drops this
    // handler's future when the client (or a proxy timing out) goes away;
    // the copy must still run to its end, so it releases its source lease,
    // finishes or aborts its multipart uploads, and clears a failed target
    // before anything may open the namespace.
    let namespace = namespace.to_string();
    let copy = tokio::spawn(async move {
        let _permit = permit;
        run_restore_copy(target, src_store, src_paths, &req, &namespace).await
    });
    match copy.await {
        Ok(response) => response,
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(ErrorBody {
                error: format!("restore failed: the copy task ended abnormally: {e}"),
            }),
        )
            .into_response(),
    }
}

/// The restore body, run on its own task while `target` reserves the
/// namespace (see [`dispatch_admin_restore_multi`]).
async fn run_restore_copy(
    target: registry::RestoreGuard,
    src_store: Arc<dyn object_store::ObjectStore>,
    src_paths: namidb_storage::NamespacePaths,
    req: &RestoreRequest,
    namespace: &str,
) -> Response {
    // An existing namespace is refused here rather than by the copy, whose
    // message offers a `force` this endpoint does not have. The probe must
    // succeed: the cleanup below relies on its "no pointer".
    match namidb_storage::has_manifest_pointer(&target.store, &target.paths).await {
        Ok(false) => {}
        Ok(true) => {
            return (
                StatusCode::CONFLICT,
                Json(ErrorBody {
                    error: format!(
                        "namespace `{namespace}` already exists (it has a manifest pointer); \
                         restore only targets a namespace that does not exist yet"
                    ),
                }),
            )
                .into_response();
        }
        Err(e) => return snapshot_copy_response(Err(e), "restore"),
    }
    // 404 only for a source that does not exist: no pointer, or not the
    // requested version. Probed before anything is written, so a NotFound
    // later in the copy (a backup missing an SST, a destination-side
    // NotFound) is a failed restore (500, like backup), not a wrong `from`.
    let src_manifests = ManifestStore::new(src_store.clone(), src_paths.clone());
    let probed = match req.version {
        Some(version) => src_manifests.load_manifest_at(version).await.map(|_| ()),
        None => src_manifests.load_current().await.map(|_| ()),
    };
    match probed {
        Ok(()) => {}
        Err(e @ namidb_storage::Error::ObjectStore(object_store::Error::NotFound { .. })) => {
            return (
                StatusCode::NOT_FOUND,
                Json(ErrorBody {
                    error: format!("restore source not found: {e}"),
                }),
            )
                .into_response();
        }
        Err(e) => return snapshot_copy_response(Err(e), "restore"),
    }
    // No pointer means nothing ever opened the target (bootstrap writes `p0`
    // with its `v0`), so any object under it is an interrupted copy's. Left
    // there, its `v0.json` would collide with this copy's.
    match namidb_storage::delete_namespace_objects(&target.store, &target.paths).await {
        Ok(0) => {}
        Ok(objects) => info!(
            namespace = %namespace,
            objects,
            "admin restore cleared an interrupted restore's leftovers"
        ),
        Err(e) => return snapshot_copy_response(Err(e), "restore"),
    }
    let copied = namidb_storage::copy_namespace_snapshot(
        src_store,
        src_paths,
        target.store.clone(),
        target.paths.clone(),
        req.version,
        // Never overwrite: a pointer at the target means it already exists.
        false,
        req.verify,
    )
    .await;
    let response = match copied {
        Ok(report) => {
            info!(
                namespace = %namespace,
                source_version = report.source_version,
                objects = report.objects_copied,
                "admin restore completed"
            );
            snapshot_copy_response(Ok(report), "restore")
        }
        // The copy found a pointer that appeared after the probe above: some
        // other process (a second server on this store, the offline CLI)
        // created the namespace. It is not ours to clear.
        // (`copy_namespace_snapshot` refuses such a destination before writing
        // anything, with this message.)
        Err(e @ namidb_storage::Error::Precondition(_))
            if e.to_string().contains("already has a manifest pointer") =>
        {
            snapshot_copy_response(Err(e), "restore")
        }
        // Clear what the copy wrote: a `verify` mismatch fails after the
        // pointer landed, and the target must not open (or refuse a retry
        // as existing) once the reservation drops.
        Err(e) => {
            match namidb_storage::delete_namespace_objects(&target.store, &target.paths).await {
                Ok(_) => snapshot_copy_response(
                    Err(match e {
                        namidb_storage::Error::Precondition(msg) => {
                            namidb_storage::Error::Precondition(format!(
                                "{msg}; the target was cleared and the restore can be retried"
                            ))
                        }
                        other => other,
                    }),
                    "restore",
                ),
                Err(cleanup) => {
                    error!(
                        namespace = %namespace,
                        error = %cleanup,
                        "admin restore could not clear a failed restore's target"
                    );
                    (
                        StatusCode::INTERNAL_SERVER_ERROR,
                        Json(ErrorBody {
                            error: format!(
                            "restore failed: {e}; clearing the target also failed ({cleanup}), \
                             so delete its objects before retrying"
                        ),
                        }),
                    )
                        .into_response()
                }
            }
        }
    };
    // The read caches are process-wide and keyed by object path. Eviction
    // already prunes a namespace's entries; pruning again before the guard
    // lets the restored namespace open keeps it from ever being served
    // entries cached under the same paths by an earlier incarnation.
    namidb_storage::prune_shared_caches(&target.paths);
    drop(target);
    response
}

/// The admin flush's answer when committing the staged group batch ahead of
/// it failed (every grouped writer already got that error).
fn group_commit_failed_flush_response(shared: &SharedCommitError) -> Response {
    (
        StatusCode::INTERNAL_SERVER_ERROR,
        Json(ErrorBody {
            error: format!(
                "flush failed: committing the staged writes ahead of it failed: {}",
                shared.0
            ),
        }),
    )
        .into_response()
}

async fn run_admin_flush(state: AppState) -> Response {
    let Ok(flush_permit) =
        tokio::time::timeout(ADMIN_FLUSH_WAIT, state.memory.admin_flush_permit()).await
    else {
        return admin_flush_busy_response();
    };
    let bound = if state.writer_lock_timeout.is_zero() {
        ADMIN_FLUSH_WAIT
    } else {
        state.writer_lock_timeout
    };
    let Some(mut w) = lock_writer_bounded(&state.writer, bound).await else {
        return writer_busy_response();
    };
    // 3.8: the admin flush's hold of the writer.
    let hold = state.metrics.writer_hold(WriterLockKind::Flush);
    // Settle a staged group batch before `flush` commits it (see
    // `commit_group_locked`).
    if let Some(group) = &state.group_commit {
        if let Err(shared) = commit_group_locked(
            group,
            &mut w,
            &state.snapshot,
            &state.writer_health,
            &state.namespace,
        )
        .await
        {
            return group_commit_failed_flush_response(&shared);
        }
    }
    let schema = w.snapshot().manifest().manifest.schema.clone();
    match w.flush(schema).await {
        Ok(outcome) => {
            state.writer_health.clear_persistence_degraded();
            state.writer_health.note_flush_succeeded();
            if state.writer_health.stored_values().is_none() {
                state
                    .writer_health
                    .set_stored_values(w.stored_value_report().map(|r| r.to_string()));
            }
            state.snapshot.store(w.owned_snapshot());
            state
                .memtable_bytes_gauge
                .store(w.memtable_bytes(), std::sync::atomic::Ordering::Relaxed);
            let response = FlushResponse {
                ssts_written: outcome.ssts_written,
                bloom_sidecars_written: outcome.bloom_sidecars_written,
                manifest_version: outcome.committed.manifest.version,
            };
            // A flush releases the memtable and its transient Arrow/Parquet
            // allocations, but glibc can retain their now-free arenas in the
            // process RSS indefinitely. Drop the writer lock before asking the
            // allocator to return wholly free pages, and keep that potentially
            // expensive operation off the async serving workers.
            drop(hold);
            drop(w);
            if flush_needs_allocator_trim(outcome.ssts_written) {
                trim_allocator_after_flush(Arc::clone(&state.memory), flush_permit).await;
            }
            Json(response).into_response()
        }
        Err(e) => {
            if !e.is_search_segment_cap() {
                state.writer_health.note_flush_failed(&e);
            }
            recovery::recover_writer_if_needed(
                &mut w,
                &state.snapshot,
                &state.writer_health,
                &state.namespace,
                &e,
            )
            .await;
            if e.is_local_persistence() {
                let reason = persistence_degraded_reason(&e);
                state
                    .writer_health
                    .mark_persistence_degraded(reason.clone());
                return persistence_degraded_response(&reason);
            }
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(ErrorBody {
                    error: format!("flush failed: {e}"),
                }),
            )
                .into_response()
        }
    }
}

fn flush_needs_allocator_trim(ssts_written: usize) -> bool {
    ssts_written != 0
}

async fn trim_allocator_after_flush(
    memory: Arc<memory::MemoryGovernor>,
    flush_permit: tokio::sync::OwnedSemaphorePermit,
) {
    // Move the process-wide flush permit into the blocking closure. If the
    // client disconnects while this JoinHandle is awaited, Tokio detaches the
    // already-running blocking job; ownership here keeps a second flush/trim
    // from overlapping it until malloc_trim has really completed.
    let trim = tokio::task::spawn_blocking(move || {
        let _flush_permit = flush_permit;
        memory::trim_allocator();
        let _ = memory.sample();
    });
    if let Err(error) = trim.await {
        tracing::warn!(%error, "post-flush allocator trim task failed");
    }
}

// ── multi-tenant handlers ─────────────────────────────────────────────

/// Liveness probe in multi-tenant mode. Same as single-tenant: no lock,
/// no namespace state.
async fn livez_multi() -> impl IntoResponse {
    Json(serde_json::json!({ "status": "ok" }))
}

/// Readiness probe in multi-tenant mode. Returns the namespace's manifest
/// version and epoch.
async fn health_multi(
    Path(namespace): Path<String>,
    State(shared): State<SharedAppState>,
    query: Option<axum::extract::Query<HealthQuery>>,
) -> Response {
    let wants_warm = query.is_some_and(|query| query.wants_warm());
    dispatch_health_multi(&shared, namespace, wants_warm).await
}

/// Unprefixed readiness probe: resolve the namespace from the
/// `X-NamiDB-Namespace` header (or default).
async fn health_multi_unprefixed(
    State(shared): State<SharedAppState>,
    headers: axum::http::HeaderMap,
    query: Option<axum::extract::Query<HealthQuery>>,
) -> Response {
    let wants_warm = query.is_some_and(|query| query.wants_warm());
    dispatch_health_multi(
        &shared,
        namespace_from_header(&shared, &headers),
        wants_warm,
    )
    .await
}

async fn dispatch_health_multi(
    shared: &SharedAppState,
    namespace: String,
    wants_warm: bool,
) -> Response {
    let _ = shared.memory.sample();
    // 3.8: an open namespace answers while nothing is running (the guard
    // reclaims and then admits); opening one waits for memory.
    if shared.memory.refusing_for_memory()
        || (shared.memory.over_limit() && shared.registry.get_if_open(&namespace).await.is_none())
    {
        return (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(ErrorBody {
                error: format!(
                    "process memory pressure: resident {} bytes reached configured maximum {} \
                     bytes; namespace health work is paused until memory falls",
                    shared.memory.resident_bytes(),
                    shared.memory.max_bytes()
                ),
            }),
        )
            .into_response();
    }
    match shared.registry.get_or_open(&namespace).await {
        Ok(ns_state) => {
            // 3.6 c-replica: readiness of a replica is its bounded staleness.
            if let Some(link) = &ns_state.replica {
                return replica::health_response(link, &shared.memory, &ns_state.warm, wants_warm)
                    .await;
            }
            // Opening/recovery can itself move RSS over the limit. Refresh the
            // gauge so readiness reports that immediately.
            let _ = shared.memory.sample();
            let owned = ns_state.snapshot.load();
            let m = &owned.manifest().manifest;
            health_response(
                namespace,
                m,
                &ns_state.writer_health,
                None,
                &shared.memory,
                &ns_state.warm,
                wants_warm,
            )
        }
        Err(e) => namespace_open_error(e),
    }
}

/// Execute a Cypher query in multi-tenant mode.
async fn cypher_multi(
    Path(namespace): Path<String>,
    State(shared): State<SharedAppState>,
    Extension(principal): Extension<Principal>,
    headers: axum::http::HeaderMap,
    Json(envelope): Json<multi_statement::CypherEnvelope>,
) -> Response {
    dispatch_envelope_multi(&shared, &namespace, &principal, &headers, envelope).await
}

/// 3.6 fcy: one `query`, or a `statements` list run in order.
async fn dispatch_envelope_multi(
    shared: &SharedAppState,
    namespace: &str,
    principal: &Principal,
    headers: &axum::http::HeaderMap,
    envelope: multi_statement::CypherEnvelope,
) -> Response {
    match envelope.split() {
        Ok(multi_statement::Requests::One(req)) => {
            dispatch_cypher_multi(shared, namespace, principal, headers, req).await
        }
        Ok(multi_statement::Requests::Many(reqs)) => {
            multi_statement::run(reqs, |req| {
                dispatch_cypher_multi(shared, namespace, principal, headers, req)
            })
            .await
        }
        Err(response) => response,
    }
}

/// Unprefixed entry point: resolve the namespace from the
/// `X-NamiDB-Namespace` header (or the default), then run the query. Used by
/// the `/v0/cypher` route in multi-tenant mode so clients can target a
/// namespace without a path prefix.
async fn cypher_multi_unprefixed(
    State(shared): State<SharedAppState>,
    Extension(principal): Extension<Principal>,
    headers: axum::http::HeaderMap,
    Json(envelope): Json<multi_statement::CypherEnvelope>,
) -> Response {
    let namespace = namespace_from_header(&shared, &headers);
    dispatch_envelope_multi(&shared, &namespace, &principal, &headers, envelope).await
}

/// Shared body of the multi-tenant cypher handler: open the namespace, run,
/// observe metrics.
async fn dispatch_cypher_multi(
    shared: &SharedAppState,
    namespace: &str,
    principal: &Principal,
    headers: &axum::http::HeaderMap,
    req: CypherRequest,
) -> Response {
    let _in_flight = shared.metrics.track_in_flight();

    // 3.8: a request admitted over the ceiling because nothing was running
    // serves an open namespace; it does not recover a cold one.
    if RequestAdmission::current_holds_idle_grant()
        && shared.registry.get_if_open(namespace).await.is_none()
    {
        return memory_pressure_refusal(shared.memory.refuse_cold_open()).into_response();
    }
    // Get or create the namespace state.
    let ns_state = match shared.registry.get_or_open(namespace).await {
        Ok(ns) => ns,
        Err(e) => return namespace_open_error(e),
    };
    // 3.6 p2: a primary is at its own head; the token is only counted.
    // 3.6 c-replica: a replica waits for it (bounded) and checks staleness.
    if let Some(link) = &ns_state.replica {
        // 3.6 cf-replica (REP-8): a write is refused before it waits.
        if replica::refuses_statement_early(&req.query) {
            return replica::stamp(
                replica::Refusal::NotPrimary.into_response(),
                ns_state.replica.as_ref(),
            );
        }
        if let Err(refusal) = link.admit_http(headers).await {
            return refusal.into_response();
        }
    } else {
        // 3.6: unless its writer claim is still pending.
        version_token::await_min_version(headers, &ns_state.snapshot).await;
    }
    // 3.6: what a replica read was admitted against.
    let ticket = ns_state.replica.as_ref().map(|link| link.ticket());

    let registered = shared
        .metrics
        .queries()
        .register(Protocol::Http, namespace, &req.query);
    // 3.7 o-replica: the snapshot a replica read moves to once it has its
    // read slot.
    let repin = replica_answer::RepinSlot::default();
    // 3.8: boxed, so the extra task-local scope does not grow the
    // caller's frame by a whole statement future (see bolt.rs, 3.6 c-int2).
    let obs = registered
        .scope(Box::pin(namidb_storage::cancel::with_cancel_flag(
            registered.cancel_flag(),
            repin.scope(run_cypher_multi(&ns_state, shared, &req, principal)),
        )))
        .await;
    let trace = registered.trace();
    drop(registered);
    shared.metrics.observe_query_traced(
        Protocol::Http,
        obs.kind,
        obs.ok,
        obs.elapsed,
        &req.query,
        Some(&trace),
    );
    let ticket = ticket.map(|admitted| repin.ticket(&admitted));
    replica::stamp_read(
        version_token::stamp_version(obs.response, ns_state.snapshot.manifest_version()),
        ns_state.replica.as_ref(),
        ticket.as_ref(),
    )
}

/// Multi-tenant twin of [`WriteSection`].
#[allow(clippy::large_enum_variant)] // one per statement, moved once
enum WriteSectionMulti {
    Busy,
    Retired,
    Done {
        result: Result<namidb_query::exec::WriteOutcome, WriteFailure>,
        stall: Option<Duration>,
        /// See [`WriteSection::Done`].
        budget: Option<Arc<namidb_query::QueryMemoryBudget>>,
        /// See [`WriteSection::Done`].
        progress: Option<namidb_query::WriteProgress>,
    },
}

/// A multi-tenant data write's wait for its namespace writer, with memtable
/// and L0 room (see [`lock_writer_with_room`]).
async fn lock_namespace_writer_for_write(
    ns_state: &Arc<NamespaceState>,
    shared: &SharedAppState,
) -> Option<tokio::sync::OwnedMutexGuard<WriterSession>> {
    let lock_started = std::time::Instant::now();
    let writer = lock_writer_owned_with_room(
        &ns_state.writer,
        shared.writer_lock_timeout,
        memtable_hard_bytes(shared.memtable_stall_bytes),
        shared.write_hard_stall_l0,
        &ns_state.flush_notify,
    )
    .await;
    shared.metrics.observe_writer_lock(
        WriterLockKind::Http,
        lock_started.elapsed(),
        writer.is_some(),
    );
    writer
}

/// Whether an HTTP data write waits for its writer, and for memtable and L0
/// room, in its handler (`NAMIDB_HTTP_WRITE_WAIT_IN_HANDLER`, default on).
/// A client that leaves then ends the wait, and its write never runs; only
/// the work after the writer is held runs drop-shielded. With `0` the wait
/// runs inside the shielded section, as in 3.5.4: an abandoned write kept
/// its parsed batch and ran once room appeared, after its client had
/// already sent it again.
pub(crate) fn http_write_wait_in_handler() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        !namidb_storage::background::env_flag_off("NAMIDB_HTTP_WRITE_WAIT_IN_HANDLER")
    })
}

static WRITE_WAITS_ABANDONED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// HTTP data writes whose client left while they waited for the writer
/// (metrics).
pub fn write_waits_abandoned() -> u64 {
    WRITE_WAITS_ABANDONED.load(std::sync::atomic::Ordering::Relaxed)
}

/// Counts a handler-side writer wait in [`WRITE_WAITS_ABANDONED`] when the
/// handler is dropped before the wait ends.
struct HandlerWriteWait {
    finished: bool,
}

impl HandlerWriteWait {
    fn start() -> Self {
        Self { finished: false }
    }

    fn finish(mut self) {
        self.finished = true;
    }
}

impl Drop for HandlerWriteWait {
    fn drop(&mut self) {
        if !self.finished {
            WRITE_WAITS_ABANDONED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
    }
}

/// Multi-tenant twin of [`run_write_section`] — same drop-shield rationale.
/// `writer` is the writer the handler already waited for; `None` waits here.
#[allow(clippy::result_large_err)] // cold failure path; the progress rides with the error
async fn run_write_section_multi(
    ns_state: Arc<NamespaceState>,
    shared: SharedAppState,
    plan: namidb_query::LogicalPlan,
    params: Params,
    writer: Option<tokio::sync::OwnedMutexGuard<WriterSession>>,
    write_timeout: Duration,
) -> WriteSectionMulti {
    let writer = match writer {
        Some(writer) => Some(writer),
        None => lock_namespace_writer_for_write(&ns_state, &shared).await,
    };
    let Some(writer) = writer else {
        return WriteSectionMulti::Busy;
    };
    // Eviction marks the incarnation retired before it waits for this
    // mutex. Revalidate only after acquisition: an Arc cloned before
    // eviction may have spent arbitrary time in the mutex's FIFO queue.
    if ns_state.is_retired() {
        drop(writer);
        return WriteSectionMulti::Retired;
    }
    // 3.6: on its way to the group until it registers or fails.
    let arrival = ns_state.group_commit.as_ref().map(|group| group.arrive());
    // 3.6 fmw: an eligible statement first executes against a fork of the
    // writer, without holding it (see the single-tenant section). A retaken
    // writer is revalidated like the first one.
    let (prephase, plan, params) = concurrent_write::prepare(
        writer,
        plan,
        params,
        statement::deadline_after(write_timeout),
        &ns_state.snapshot,
        || shared.memory.query_budget(),
        || async {
            let writer = lock_namespace_writer_for_write(&ns_state, &shared).await?;
            (!ns_state.is_retired()).then_some(writer)
        },
    )
    .await;
    let (mut writer, prepared, budget, run_deadline) = match prephase {
        concurrent_write::Prephase::Locked {
            writer,
            prepared,
            budget,
            deadline,
        } => (writer, prepared, budget, deadline),
        concurrent_write::Prephase::Busy => {
            return if ns_state.is_retired() {
                WriteSectionMulti::Retired
            } else {
                WriteSectionMulti::Busy
            };
        }
        concurrent_write::Prephase::Failed {
            error,
            progress,
            budget,
        } => {
            return WriteSectionMulti::Done {
                result: Err(WriteFailure::Own(error)),
                stall: None,
                budget,
                progress: Some(progress),
            };
        }
    };
    // The statement's timeout counts from when it first held the writer
    // (3.6: one deadline for every attempt).
    let deadline = run_deadline;
    let (result, stall, progress) = if let Some(group) = ns_state.group_commit.clone() {
        // A group whose window has passed is committed now rather than after
        // this statement (3.6 fw2: the committer queues behind statements).
        let inline_started = std::time::Instant::now();
        statement::commit_group_if_due(
            &group,
            &mut writer,
            &ns_state.snapshot,
            &ns_state.writer_health,
            &ns_state.namespace,
        )
        .await;
        // Other requests' inline group commit is not charged
        // to this statement's write timeout.
        let deadline = concurrent_write::after_inline_commit(
            deadline,
            inline_started.elapsed(),
            write_timeout,
        );
        // RFC-034 grouped write, multi-tenant flavour: stage inside a
        // request scope, register under the lock, and let this
        // namespace's committer (spawned by the registry, cancelled on
        // eviction) make the group durable with one commit.
        let mark = writer.begin_staged_request();
        // Response copies charged before joining the group (see the
        // single-tenant section, #203); the apply runs off the runtime
        // workers and hands the writer back (3.6 fw2).
        let (returned, staged) = statement::run_write_off_runtime({
            let budget = budget.clone();
            async move {
                let staged = namidb_query::with_query_memory(
                    budget.clone(),
                    namidb_query::exec::concurrent::stage_write_prepared(
                        prepared,
                        &plan,
                        &mut writer,
                        &params,
                        deadline,
                    ),
                )
                .await
                .and_then(|outcome| {
                    match charge_json_rows(budget.as_deref(), &outcome.rows) {
                        Ok(()) => Ok(outcome),
                        Err(e) => Err((e, namidb_query::WriteProgress::of(&outcome))),
                    }
                });
                (writer, staged)
            }
        })
        .await;
        writer = returned;
        match staged {
            Ok(outcome) => {
                writer.commit_staged_request();
                let ack = group.register(&writer);
                drop(arrival);
                let bytes = writer.memtable_bytes();
                if flush_due(
                    bytes,
                    shared.memtable_flush_bytes,
                    shared.memtable_stall_bytes,
                ) {
                    ns_state.flush_notify.notify_one();
                }
                let stall = shared.write_stall_for(writer.max_l0_bucket_len(), bytes);
                statement::commit_group_if_due(
                    &group,
                    &mut writer,
                    &ns_state.snapshot,
                    &ns_state.writer_health,
                    &ns_state.namespace,
                )
                .await;
                drop(writer);
                group.notify_committer();
                let result =
                    match bounded_group_ack(ack, statement::deadline_after(write_timeout)).await {
                        GroupAck::Committed => Ok(outcome),
                        GroupAck::Shared(shared_err) => Err(WriteFailure::Shared(shared_err)),
                        GroupAck::CoordinatorExited => {
                            Err(WriteFailure::Own(namidb_query::exec::ExecError::Runtime(
                                "group commit coordinator exited".into(),
                            )))
                        }
                        GroupAck::Indeterminate => Err(WriteFailure::Own(
                            namidb_query::exec::ExecError::Runtime(GROUP_ACK_INDETERMINATE.into()),
                        )),
                    };
                (result, stall, None)
            }
            Err((e, progress)) => {
                // Roll back ONLY this request; earlier group members'
                // staged rows survive. Never recover a retired
                // incarnation (see the inline arm).
                writer.rollback_staged_request(mark);
                if !ns_state.is_retired() {
                    statement::unscoped(recovery::recover_after_write_error(
                        &mut writer,
                        &ns_state.snapshot,
                        &ns_state.writer_health,
                        &ns_state.namespace,
                        &e,
                    ))
                    .await;
                    statement::commit_group_if_due(
                        &group,
                        &mut writer,
                        &ns_state.snapshot,
                        &ns_state.writer_health,
                        &ns_state.namespace,
                    )
                    .await;
                }
                drop(writer);
                (Err(WriteFailure::Own(e)), None, Some(progress))
            }
        }
    } else {
        let (returned, result) = statement::run_write_off_runtime({
            let budget = budget.clone();
            async move {
                let result = namidb_query::with_query_memory(
                    budget.clone(),
                    namidb_query::exec::execute_write_checked_prepared(
                        prepared,
                        &plan,
                        &mut writer,
                        &params,
                        deadline,
                        |outcome| charge_json_rows(budget.as_deref(), &outcome.rows),
                    ),
                )
                .await;
                (writer, result)
            }
        })
        .await;
        writer = returned;
        let stall = match &result {
            Ok(_) => {
                ns_state.snapshot.store(writer.owned_snapshot());
                let bytes = writer.memtable_bytes();
                if flush_due(
                    bytes,
                    shared.memtable_flush_bytes,
                    shared.memtable_stall_bytes,
                ) {
                    ns_state.flush_notify.notify_one();
                }
                shared.write_stall_for(writer.max_l0_bucket_len(), bytes)
            }
            Err((e, _)) => {
                // Reopen a fenced/poisoned namespace writer in place, under
                // the lock we already hold (mirrors the single-tenant path).
                // Never recover a retired incarnation: doing so after
                // eviction could claim a newer epoch and fence its successor.
                if !ns_state.is_retired() {
                    statement::unscoped(recovery::recover_after_write_error(
                        &mut writer,
                        &ns_state.snapshot,
                        &ns_state.writer_health,
                        &ns_state.namespace,
                        e,
                    ))
                    .await;
                }
                None
            }
        };
        drop(writer);
        match result {
            Ok(outcome) => (Ok(outcome), stall, None),
            Err((e, progress)) => (Err(WriteFailure::Own(e)), stall, Some(progress)),
        }
    };
    WriteSectionMulti::Done {
        result,
        stall,
        budget,
        progress,
    }
}

/// Run one HTTP Cypher request in multi-tenant mode.
async fn run_cypher_multi(
    ns_state: &Arc<NamespaceState>,
    shared: &SharedAppState,
    req: &CypherRequest,
    principal: &Principal,
) -> ObservedQuery {
    let started = std::time::Instant::now();

    let parsed = match ns_state.statement_cache.parse(&req.query) {
        Ok(p) => p,
        Err(errs) => {
            let first = &errs[0];
            return ObservedQuery {
                kind: None,
                ok: false,
                elapsed: started.elapsed(),
                response: parse_error_response(format!(
                    "parse error: {} at {}",
                    first.message, first.span
                )),
            };
        }
    };

    let params = match req.params.to_runtime() {
        Ok(p) => p,
        Err(e) => {
            return ObservedQuery {
                kind: None,
                ok: false,
                elapsed: started.elapsed(),
                response: (StatusCode::BAD_REQUEST, Json(ErrorBody { error: e })).into_response(),
            };
        }
    };

    // 3.6 c-replica: a read replica refuses schema DDL and batched write
    // transactions before anything runs.
    if ns_state.replica.is_some() && replica::refuses_before_plan(&parsed) {
        return ObservedQuery {
            kind: Some(QueryKind::Write),
            ok: false,
            elapsed: started.elapsed(),
            response: replica::Refusal::NotPrimary.into_response(),
        };
    }

    // `CREATE VECTOR INDEX` is schema DDL: intercept before planning.
    #[cfg(feature = "vector-index")]
    if let Some(cvi) = parsed.as_create_vector_index() {
        return Box::pin(run_create_vector_index(
            &ns_state.writer,
            &ns_state.snapshot,
            &ns_state.writer_health,
            &ns_state.namespace,
            Some(ns_state),
            &shared.authz,
            &ns_state.compaction_scheduler,
            &shared.metrics,
            cvi,
            principal,
            started,
        ))
        .await;
    }

    // `CREATE FULLTEXT INDEX` is schema DDL: intercept before planning.
    #[cfg(feature = "text-index")]
    if let Some(cfi) = parsed.as_create_fulltext_index() {
        return Box::pin(run_create_fulltext_index(
            &ns_state.writer,
            &ns_state.snapshot,
            &ns_state.writer_health,
            &ns_state.namespace,
            Some(ns_state),
            &shared.authz,
            &ns_state.compaction_scheduler,
            &shared.metrics,
            cfi,
            principal,
            started,
        ))
        .await;
    }

    // `DROP VECTOR INDEX` is schema DDL: intercept before planning.
    #[cfg(feature = "vector-index")]
    if let Some(dvi) = parsed.as_drop_vector_index() {
        return Box::pin(run_drop_vector_index(
            &ns_state.writer,
            &ns_state.snapshot,
            &ns_state.writer_health,
            &ns_state.namespace,
            Some(ns_state),
            &shared.authz,
            dvi,
            principal,
            started,
        ))
        .await;
    }

    // `DROP INDEX` / `DROP FULLTEXT INDEX` is schema DDL: intercept pre-plan.
    #[cfg(feature = "text-index")]
    if let Some(dfi) = parsed.as_drop_fulltext_index() {
        return Box::pin(run_drop_fulltext_index(
            &ns_state.writer,
            &ns_state.snapshot,
            &ns_state.writer_health,
            &ns_state.namespace,
            Some(ns_state),
            &shared.authz,
            dfi,
            principal,
            started,
        ))
        .await;
    }

    // 3.8: `ALTER FULLTEXT INDEX` is schema DDL: intercept pre-plan.
    #[cfg(feature = "text-index")]
    if let Some(afi) = parsed.as_alter_fulltext_index() {
        return Box::pin(run_alter_fulltext_index(
            &ns_state.writer,
            &ns_state.snapshot,
            &ns_state.writer_health,
            &ns_state.namespace,
            Some(ns_state),
            &shared.authz,
            &ns_state.compaction_scheduler,
            afi,
            principal,
            started,
        ))
        .await;
    }

    // `CREATE CONSTRAINT` / `CREATE INDEX` are schema DDL: intercept pre-plan.
    if let Some(c) = parsed.as_create_constraint() {
        let properties: Vec<String> = c.properties.iter().map(|p| p.name.clone()).collect();
        return Box::pin(run_create_property_ddl(
            &ns_state.writer,
            &ns_state.snapshot,
            &ns_state.writer_health,
            &ns_state.namespace,
            Some(ns_state),
            &shared.authz,
            &ns_state.compaction_scheduler,
            &shared.metrics,
            c.name.as_ref().map(|n| n.name.as_str()),
            &c.label.name,
            &properties,
            true,
            false,
            c.if_not_exists,
            principal,
            started,
        ))
        .await;
    }
    // 3.6 fddl: `DROP CONSTRAINT` is schema DDL: intercept pre-plan.
    if let Some(c) = parsed.as_drop_constraint() {
        return Box::pin(drop_constraint::run_drop_constraint(
            &ns_state.writer,
            &ns_state.snapshot,
            &ns_state.writer_health,
            &ns_state.namespace,
            Some(ns_state),
            &shared.authz,
            c,
            principal,
            started,
        ))
        .await;
    }
    if let Some(c) = parsed.as_create_index() {
        let properties: Vec<String> = c.properties.iter().map(|p| p.name.clone()).collect();
        return Box::pin(run_create_property_ddl(
            &ns_state.writer,
            &ns_state.snapshot,
            &ns_state.writer_health,
            &ns_state.namespace,
            Some(ns_state),
            &shared.authz,
            &ns_state.compaction_scheduler,
            &shared.metrics,
            c.name.as_ref().map(|n| n.name.as_str()),
            &c.label.name,
            &properties,
            false,
            c.relationship,
            c.if_not_exists,
            principal,
            started,
        ))
        .await;
    }

    // `SHOW CONSTRAINTS` / `SHOW INDEXES`: schema introspection from the
    // published manifest (a read; no writer lock).
    if let Some(c) = parsed.as_show_schema() {
        let owned = ns_state.snapshot.load();
        let manifest = &owned.manifest().manifest;
        let rows = match c.kind {
            namidb_query::parser::ast::ShowKind::Constraints => {
                namidb_query::show_constraints_rows(&manifest.schema)
            }
            namidb_query::parser::ast::ShowKind::Indexes => show_indexes_rows_live(
                manifest,
                &ns_state.compaction_scheduler,
                &ns_state.namespace,
            ),
        };
        let json_rows = row_values(&rows);
        return ObservedQuery {
            kind: Some(QueryKind::Read),
            ok: true,
            elapsed: started.elapsed(),
            response: Json(CypherResponse {
                columns: match c.kind {
                    namidb_query::parser::ast::ShowKind::Constraints => {
                        namidb_query::show_schema_columns()
                    }
                    namidb_query::parser::ast::ShowKind::Indexes => {
                        namidb_query::show_indexes_columns()
                    }
                },
                rows: json_rows,
                write_outcome: None,
            })
            .into_response(),
        };
    }

    // 3.6 fcy: `CALL { … } IN TRANSACTIONS` runs batch by batch.
    if let Some(prepared) = in_transactions::prepare(&parsed, &params) {
        let host = in_transactions::MultiHost {
            ns: ns_state,
            shared,
            started,
        };
        return Box::pin(in_transactions::run_http(
            &host, prepared, &params, principal, started,
        ))
        .await;
    }

    // Plan against the latest published snapshot. The optimizer catalog is
    // memoised per manifest version on the namespace state (building it is
    // O(ssts)), so a read-heavy namespace does not rebuild it every query.
    let owned = ns_state.snapshot.load();
    let catalog = ns_state.catalog_for(&owned.manifest().manifest);
    let plan = match ns_state
        .statement_cache
        .plan_admitted(
            &req.query,
            &parsed,
            owned.manifest().manifest.version,
            &catalog,
            &shared.memory,
        )
        .await
    {
        Ok(p) => p,
        Err(e) => {
            return ObservedQuery {
                kind: None,
                ok: false,
                elapsed: started.elapsed(),
                response: plan_failure_response(e),
            };
        }
    };

    // Pre-execution authorization hook (RFC-015 Wave B); NoOp by default.
    if let Err(denied) = shared
        .authz
        .check(principal, &ns_state.namespace, &plan)
        .await
    {
        return ObservedQuery {
            kind: None,
            ok: false,
            elapsed: started.elapsed(),
            response: (
                StatusCode::FORBIDDEN,
                Json(ErrorBody {
                    error: denied.to_string(),
                }),
            )
                .into_response(),
        };
    }

    if parsed.explain {
        return explain_observation(&parsed, &plan, &owned, &catalog, started);
    }

    if plan.contains_write() {
        // 3.6 c-replica: a read replica has no writer.
        if ns_state.replica.is_some() {
            return ObservedQuery {
                kind: Some(QueryKind::Write),
                ok: false,
                elapsed: started.elapsed(),
                response: replica::Refusal::NotPrimary.into_response(),
            };
        }
        // A read-only token may not write.
        if !principal.allows_write() {
            return ObservedQuery {
                kind: Some(QueryKind::Write),
                ok: false,
                elapsed: started.elapsed(),
                response: (
                    StatusCode::FORBIDDEN,
                    Json(ErrorBody {
                        error: "this token is read-only; write queries are forbidden".into(),
                    }),
                )
                    .into_response(),
            };
        }
        if let Some(rejection) = write_intake_rejection(&ns_state.writer_health) {
            return ObservedQuery {
                kind: Some(QueryKind::Write),
                ok: false,
                elapsed: started.elapsed(),
                response: rejection,
            };
        }
        // The wait for the writer runs here, as on the single-tenant path.
        let writer = if http_write_wait_in_handler() {
            let wait = HandlerWriteWait::start();
            let writer = lock_namespace_writer_for_write(ns_state, shared).await;
            wait.finish();
            let Some(writer) = writer else {
                return ObservedQuery {
                    kind: Some(QueryKind::Write),
                    ok: false,
                    elapsed: started.elapsed(),
                    response: write_refusal_response(
                        &ns_state.snapshot,
                        shared.write_hard_stall_l0,
                        &ns_state.compaction_scheduler,
                    ),
                };
            };
            Some(writer)
        } else {
            None
        };
        // Shielded from handler drop, mirroring the single-tenant path; a
        // client that is gone cancels the statement (3.6 fw2).
        let cancel_flag = namidb_storage::cancel::current_cancel_flag().unwrap_or_default();
        let write_timeout = statement::effective_timeout(
            req.timeout_ms,
            shared.write_timeout,
            statement::write_timeout_max(),
        );
        let disconnect = statement::DisconnectCancel::arm(&cancel_flag);
        let section = {
            let ns_state = Arc::clone(ns_state);
            let shared = shared.clone();
            let plan = (*plan).clone();
            spawn_write_section(namidb_storage::cancel::with_cancel_flag(
                cancel_flag,
                run_write_section_multi(ns_state, shared, plan, params, writer, write_timeout),
            ))
        };
        // `_budget` keeps the write's working-memory charge (rows and their
        // response copies) until the response body below is built (#203).
        let section = section.await;
        disconnect.disarm();
        let (result, stall, _budget, progress) = match section {
            Ok(WriteSectionMulti::Done {
                result,
                stall,
                budget,
                progress,
            }) => (result, stall, budget, progress),
            Ok(WriteSectionMulti::Busy) => {
                return ObservedQuery {
                    kind: Some(QueryKind::Write),
                    ok: false,
                    elapsed: started.elapsed(),
                    response: write_refusal_response(
                        &ns_state.snapshot,
                        shared.write_hard_stall_l0,
                        &ns_state.compaction_scheduler,
                    ),
                };
            }
            Ok(WriteSectionMulti::Retired) => return namespace_retired_observation(started),
            Err(join_error) => (
                Err(WriteFailure::Own(namidb_query::exec::ExecError::Runtime(
                    format!("write section task failed: {join_error}"),
                ))),
                None,
                None,
                None,
            ),
        };
        let elapsed = started.elapsed();
        if let Some(delay) = stall {
            tokio::time::sleep(delay).await;
        }
        match result {
            Ok(outcome) => {
                let summary = WriteSummary::from(&outcome);
                let (columns, rows) = rows_to_json(&plan, &outcome.rows);
                ObservedQuery {
                    kind: Some(QueryKind::Write),
                    ok: true,
                    elapsed,
                    response: Json(CypherResponse {
                        columns,
                        rows,
                        write_outcome: Some(summary),
                    })
                    .into_response(),
                }
            }
            Err(failure) => ObservedQuery {
                kind: Some(QueryKind::Write),
                ok: false,
                elapsed,
                response: statement::write_failure_response(
                    failure.as_exec(),
                    progress,
                    write_timeout,
                    elapsed,
                ),
            },
        }
    } else {
        // Read path.
        // Shared with the isolated thread: a client that goes away releases
        // its share at once, but the permits stay held until the query has
        // actually stopped, so disconnect churn cannot run more reads than
        // the admission gates allow.
        let request = RequestAdmission::current_or_now(admission_window(shared.query_timeout));
        let read_timeout = statement::effective_timeout(
            req.timeout_ms,
            shared.query_timeout,
            statement::query_timeout_max(),
        );
        let (admission, admitted_at) = match admit_read(
            &plan,
            Some(short_reads::statement_key(&req.query)),
            ns_state.query_gate.as_ref(),
            Some(&shared.memory),
            &request,
            read_timeout,
            Some(&catalog),
        )
        .await
        {
            Ok(admitted) => admitted,
            Err(refusal) => return admission_refused_observation(started, refusal),
        };
        let admission = Arc::new(admission);
        // 3.7 o-replica: a replica read that waited for its slot moves to
        // the snapshot published now (`replica_answer::newer_snapshot`).
        let (owned, plan) = match replica_answer::newer_snapshot(
            ns_state.replica.as_ref(),
            &ns_state.snapshot,
            owned.manifest().manifest.version,
        ) {
            Some(newer) => {
                let manifest = &newer.snapshot().manifest().manifest;
                let catalog = ns_state.catalog_for(manifest);
                match ns_state
                    .statement_cache
                    .plan_admitted(
                        &req.query,
                        &parsed,
                        manifest.version,
                        &catalog,
                        &shared.memory,
                    )
                    .await
                {
                    // A re-planned read is authorized again (see
                    // `run_cypher`).
                    Ok(replanned)
                        if !replanned.contains_write()
                            && shared
                                .authz
                                .check(principal, &ns_state.namespace, &replanned)
                                .await
                                .is_ok() =>
                    {
                        // The planned snapshot is let go at once.
                        drop(owned);
                        (newer.commit(), replanned)
                    }
                    _ => (owned, plan),
                }
            }
            None => (owned, plan),
        };
        // Working-memory budget (#203): held until the response body is
        // built below, which charges its own copies of the result.
        let budget = shared.memory.query_budget();
        // On a thread of its own: a client that disconnects (or the request
        // timeout) drops this future, which cancels the query.
        let hints = namidb_query::AutoIndexHints::new();
        let result = isolate::run_read_isolated_until(request.query_deadline(read_timeout), {
            let plan = Arc::clone(&plan);
            let budget = budget.clone();
            // Counted from arrival: queueing is part of the read budget.
            let deadline = request.query_deadline(read_timeout);
            let row_cap = shared.query_row_cap();
            let admission = Arc::clone(&admission);
            let hints = hints.clone();
            let body_on_thread = read_body::on_query_thread();
            async move {
                let _admission = admission;
                let rows = {
                    let snap = owned.borrow();
                    // 3.8: boxed, as on the single-tenant path.
                    Box::pin(namidb_query::with_auto_index_hints(
                        hints,
                        namidb_query::with_query_memory(
                            budget.clone(),
                            execute_with_limits(&plan, &snap, &params, deadline, row_cap),
                        ),
                    ))
                    .await
                }
                .and_then(|rows| charge_json_response(budget.as_deref(), rows));
                let elapsed = started.elapsed();
                // 3.6 gate r4 (T03.B): the body is built here, on the
                // query's thread (`read_body`).
                let output =
                    rows.and_then(|rows| read_body::ReadOutput::build(&plan, rows, body_on_thread));
                (elapsed, output)
            }
        })
        .await;
        auto_index::offer(
            &auto_index::Target {
                namespace: ns_state.namespace.clone(),
                writer: Arc::clone(&ns_state.writer),
                snapshot: Arc::clone(&ns_state.snapshot),
                compaction_scheduler: Arc::clone(&ns_state.compaction_scheduler),
                writer_health: Arc::clone(&ns_state.writer_health),
                metrics: Arc::clone(&shared.metrics),
            },
            hints.take(),
        );
        let (elapsed, result) = result;
        match result {
            Ok(output) => ObservedQuery {
                kind: Some(QueryKind::Read),
                ok: true,
                elapsed,
                response: output.into_response(&plan),
            },
            Err(e) => ObservedQuery {
                kind: Some(QueryKind::Read),
                ok: false,
                elapsed,
                response: exec_failure_response_in(
                    "read execution failed",
                    &e,
                    refusal::ExecContext::current().with_timing(refusal::ReadTiming::since(
                        request.arrived,
                        admitted_at,
                        read_timeout,
                    )),
                ),
            },
        }
    }
}

/// Admin flush in multi-tenant mode.
async fn admin_flush_multi(
    Path(namespace): Path<String>,
    State(shared): State<SharedAppState>,
    Extension(principal): Extension<Principal>,
) -> Response {
    dispatch_admin_flush_multi(&shared, &namespace, &principal).await
}

/// Unprefixed admin flush: resolve namespace from header/default.
async fn admin_flush_multi_unprefixed(
    State(shared): State<SharedAppState>,
    Extension(principal): Extension<Principal>,
    headers: axum::http::HeaderMap,
) -> Response {
    let namespace = namespace_from_header(&shared, &headers);
    dispatch_admin_flush_multi(&shared, &namespace, &principal).await
}

async fn dispatch_admin_flush_multi(
    shared: &SharedAppState,
    namespace: &str,
    principal: &Principal,
) -> Response {
    if !principal.allows_write() {
        return (
            StatusCode::FORBIDDEN,
            Json(ErrorBody {
                error: "this token is read-only; admin flush is forbidden".into(),
            }),
        )
            .into_response();
    }

    run_admin_flush_multi(shared.clone(), namespace.to_string()).await
}

async fn run_admin_flush_multi(shared: SharedAppState, namespace: String) -> Response {
    let Ok(flush_permit) =
        tokio::time::timeout(ADMIN_FLUSH_WAIT, shared.memory.admin_flush_permit()).await
    else {
        return admin_flush_busy_response();
    };
    // Refresh the gauge because this route intentionally bypasses query
    // admission. At the hard limit, only an already-open namespace can own a
    // memtable worth flushing; recovering a cold one would allocate memory
    // while providing no relief.
    let _ = shared.memory.sample();
    let ns_state = if shared.memory.over_limit() {
        match shared.registry.get_if_open(&namespace).await {
            Some(ns) => ns,
            None => {
                return (
                    StatusCode::SERVICE_UNAVAILABLE,
                    Json(ErrorBody {
                        error: format!(
                            "process memory pressure: namespace '{namespace}' is not open; \
                             refusing to recover a cold writer for admin flush"
                        ),
                    }),
                )
                    .into_response();
            }
        }
    } else {
        match shared.registry.get_or_open(&namespace).await {
            Ok(ns) => ns,
            Err(e) => return namespace_open_error(e),
        }
    };
    let bound = if shared.writer_lock_timeout.is_zero() {
        ADMIN_FLUSH_WAIT
    } else {
        shared.writer_lock_timeout
    };
    let Some(mut w) = lock_writer_bounded(&ns_state.writer, bound).await else {
        return writer_busy_response();
    };
    // Same post-lock incarnation check as normal writes and schema DDL.
    if ns_state.is_retired() {
        drop(w);
        return namespace_retired_response();
    }
    // 3.8: the admin flush's hold of the writer.
    let hold = shared.metrics.writer_hold(WriterLockKind::Flush);
    // Settle a staged group batch before `flush` commits it (see
    // `commit_group_locked`).
    if let Some(group) = &ns_state.group_commit {
        if let Err(shared) = commit_group_locked(
            group,
            &mut w,
            &ns_state.snapshot,
            &ns_state.writer_health,
            &ns_state.namespace,
        )
        .await
        {
            return group_commit_failed_flush_response(&shared);
        }
    }
    let schema = w.snapshot().manifest().manifest.schema.clone();
    match w.flush(schema).await {
        Ok(outcome) => {
            ns_state.writer_health.clear_persistence_degraded();
            ns_state.writer_health.note_flush_succeeded();
            ns_state.snapshot.store(w.owned_snapshot());
            let response = FlushResponse {
                ssts_written: outcome.ssts_written,
                bloom_sidecars_written: outcome.bloom_sidecars_written,
                manifest_version: outcome.committed.manifest.version,
            };
            drop(hold);
            drop(w);
            if flush_needs_allocator_trim(outcome.ssts_written) {
                trim_allocator_after_flush(Arc::clone(&shared.memory), flush_permit).await;
            }
            Json(response).into_response()
        }
        Err(e) => {
            if !e.is_search_segment_cap() {
                ns_state.writer_health.note_flush_failed(&e);
            }
            if !ns_state.is_retired() {
                recovery::recover_writer_if_needed(
                    &mut w,
                    &ns_state.snapshot,
                    &ns_state.writer_health,
                    &ns_state.namespace,
                    &e,
                )
                .await;
            }
            if e.is_local_persistence() {
                let reason = persistence_degraded_reason(&e);
                ns_state
                    .writer_health
                    .mark_persistence_degraded(reason.clone());
                return persistence_degraded_response(&reason);
            }
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(ErrorBody {
                    error: format!("flush failed: {e}"),
                }),
            )
                .into_response()
        }
    }
}

/// Prometheus metrics handler in multi-tenant mode.
async fn metrics_handler_multi(State(shared): State<SharedAppState>) -> impl IntoResponse {
    let _ = shared.memory.sample();
    let mut text = shared.metrics.render_with_memory(&shared.memory);
    metrics::render_warm_state(&mut text, &shared.registry.warm_reports().await);
    (
        [(
            axum::http::header::CONTENT_TYPE,
            HeaderValue::from_static("text/plain; version=0.0.4; charset=utf-8"),
        )],
        text,
    )
}

// ── value <-> json conversions ────────────────────────────────────────

fn params_from_json(m: &serde_json::Map<String, serde_json::Value>) -> Result<Params, String> {
    let mut params = Params::new();
    for (k, v) in m {
        let rv = json_to_runtime(v)?;
        params.insert(k.clone(), rv);
    }
    Ok(params)
}

fn json_to_runtime(v: &serde_json::Value) -> Result<RuntimeValue, String> {
    use serde_json::Value::*;
    Ok(match v {
        Null => RuntimeValue::Null,
        Bool(b) => RuntimeValue::Bool(*b),
        Number(n) => {
            if let Some(i) = n.as_i64() {
                RuntimeValue::Integer(i)
            } else if n.is_u64() {
                // A u64 beyond i64::MAX would silently degrade to a lossy
                // float; Cypher integers are 64-bit signed, so reject it.
                return Err(format!("integer param {n} exceeds the 64-bit signed range"));
            } else if let Some(f) = n.as_f64() {
                RuntimeValue::Float(f)
            } else {
                return Err(format!("unsupported numeric param: {n}"));
            }
        }
        String(s) => RuntimeValue::String(s.clone()),
        Array(a) => {
            let mut out = Vec::with_capacity(a.len());
            for item in a {
                out.push(json_to_runtime(item)?);
            }
            RuntimeValue::List(out)
        }
        Object(o) => {
            // 3.6 fw2: `{"$f32_b64": "<base64 little-endian f32>"}` is a
            // packed vector parameter.
            if let Some(packed) = statement::packed_vector_param(o) {
                return packed.map(RuntimeValue::Vector);
            }
            let mut out = std::collections::BTreeMap::new();
            for (k, val) in o {
                out.insert(k.clone(), json_to_runtime(val)?);
            }
            RuntimeValue::Map(out)
        }
    })
}

/// Charge the HTTP body's copies of a read result to the query's
/// working-memory budget before building them (#203). The body copies the
/// rows twice before they leave the process — into a `serde_json` tree of
/// the same shape, then into the serialised text — so a result that only
/// just fit the executor's budget could otherwise triple past it here.
fn charge_json_response(
    budget: Option<&namidb_query::QueryMemoryBudget>,
    rows: Vec<namidb_query::Row>,
) -> Result<Vec<namidb_query::Row>, namidb_query::exec::ExecError> {
    charge_json_rows(budget, &rows)?;
    Ok(rows)
}

/// [`charge_json_response`] by reference, for the write sections, which
/// charge the response before they commit and keep the rows in the
/// [`WriteOutcome`].
fn charge_json_rows(
    budget: Option<&namidb_query::QueryMemoryBudget>,
    rows: &Vec<namidb_query::Row>,
) -> Result<(), namidb_query::exec::ExecError> {
    if let Some(budget) = budget {
        // 3.8: per holder, whatever the executor charged once: the
        // JSON tree copies a shared node for every row that holds it.
        use namidb_query::exec::memory::{
            estimate_row_vec_bytes_per_holder, estimate_rows_text_bytes,
        };
        let bytes =
            estimate_row_vec_bytes_per_holder(rows).saturating_add(estimate_rows_text_bytes(rows));
        budget
            .charge(bytes)
            .map_err(namidb_query::exec::ExecError::MemoryLimit)?;
    }
    Ok(())
}

fn rows_to_json(
    plan: &namidb_query::LogicalPlan,
    rows: &[namidb_query::Row],
) -> (Vec<String>, Vec<serde_json::Map<String, serde_json::Value>>) {
    (namidb_query::result_columns(plan, rows), row_values(rows))
}

/// Row bodies without a column list, for the `SHOW` surfaces that name their
/// own canonical columns and never lower to a plan.
fn row_values(rows: &[namidb_query::Row]) -> Vec<serde_json::Map<String, serde_json::Value>> {
    rows.iter()
        .map(|r| {
            r.bindings
                .iter()
                .map(|(k, v)| (k.to_string(), runtime_to_json(v)))
                .collect::<serde_json::Map<_, _>>()
        })
        .collect()
}

/// A float as JSON: a number, or for NaN and the infinities the string
/// [`namidb_query::exec::value::json_non_finite`] names (null under
/// `NAMIDB_JSON_NONFINITE_NULL=1`).
fn json_float(f: f64) -> serde_json::Value {
    match serde_json::Number::from_f64(f) {
        Some(n) => serde_json::Value::Number(n),
        None => namidb_query::exec::value::json_non_finite(f)
            .map_or(serde_json::Value::Null, |s| {
                serde_json::Value::String(s.into())
            }),
    }
}

fn runtime_to_json(v: &RuntimeValue) -> serde_json::Value {
    use serde_json::Value as J;
    match v {
        RuntimeValue::Null => J::Null,
        RuntimeValue::Bool(b) => J::Bool(*b),
        RuntimeValue::Integer(n) => J::Number((*n).into()),
        RuntimeValue::Float(f) => json_float(*f),
        RuntimeValue::String(s) => J::String(s.clone()),
        RuntimeValue::Bytes(b) => {
            use base64::Engine as _;
            J::String(base64::engine::general_purpose::STANDARD.encode(b))
        }
        RuntimeValue::Vector(v) => J::Array(v.iter().map(|x| json_float(*x as f64)).collect()),
        // Dequantize int8 to floats so HTTP clients see a float vector.
        RuntimeValue::Vector8 { codes, scale } => J::Array(
            codes
                .iter()
                .map(|&c| json_float(c as f64 * *scale as f64))
                .collect(),
        ),
        RuntimeValue::List(items) => J::Array(items.iter().map(runtime_to_json).collect()),
        RuntimeValue::Map(m) => J::Object(
            m.iter()
                .map(|(k, v)| (k.clone(), runtime_to_json(v)))
                .collect(),
        ),
        // ISO-8601 (`2026-11-25`); `NAMIDB_JSON_TEMPORAL_LEGACY=1` restores
        // the 3.5.5 day count.
        RuntimeValue::Date(d) if namidb_query::exec::temporal::json_temporal_legacy() => {
            J::String(d.to_string())
        }
        RuntimeValue::Date(_) | RuntimeValue::Duration(_) | RuntimeValue::Time { .. } => {
            J::String(namidb_query::exec::temporal::render_iso(v).unwrap_or_default())
        }
        RuntimeValue::Point(p) => J::Object(
            p.to_map()
                .iter()
                .map(|(k, v)| (k.clone(), runtime_to_json(v)))
                .collect(),
        ),
        RuntimeValue::DateTime(micros) => {
            chrono::DateTime::<chrono::Utc>::from_timestamp_micros(*micros)
                .map(|dt| J::String(dt.to_rfc3339()))
                .unwrap_or(J::Null)
        }
        RuntimeValue::Node(n) => {
            let mut o = serde_json::Map::new();
            o.insert("_kind".into(), J::String("node".into()));
            o.insert("id".into(), J::String(n.id.to_string()));
            // `label` = representative (first) for back-compat; `labels` = set.
            o.insert(
                "label".into(),
                J::String(n.labels.iter().next().cloned().unwrap_or_default()),
            );
            o.insert(
                "labels".into(),
                J::Array(n.labels.iter().map(|l| J::String(l.clone())).collect()),
            );
            let props: serde_json::Map<String, J> = n
                .properties
                .iter()
                .map(|(k, v)| (k.to_owned(), runtime_to_json(v)))
                .collect();
            o.insert("properties".into(), J::Object(props));
            J::Object(o)
        }
        RuntimeValue::Rel(r) => {
            let mut o = serde_json::Map::new();
            o.insert("_kind".into(), J::String("rel".into()));
            o.insert("edge_type".into(), J::String(r.edge_type.clone()));
            o.insert("src".into(), J::String(r.src.to_string()));
            o.insert("dst".into(), J::String(r.dst.to_string()));
            // A parallel relationship (several of one type between the same
            // nodes) needs its own identity on the wire; the first of a pair
            // renders exactly as before.
            if r.ordinal != 0 {
                o.insert("element_id".into(), J::String(r.element_id()));
            }
            let props: serde_json::Map<String, J> = r
                .properties
                .iter()
                .map(|(k, v)| (k.clone(), runtime_to_json(v)))
                .collect();
            o.insert("properties".into(), J::Object(props));
            J::Object(o)
        }
        RuntimeValue::Path(items) => J::Array(items.iter().map(runtime_to_json).collect()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::body::{to_bytes, Body};
    use axum::http::{Request, StatusCode};
    use tower::ServiceExt;

    // 3.7: NaN and the infinities are strings, not null, in JSON rows.
    #[test]
    fn non_finite_floats_render_as_strings_in_json() {
        use serde_json::json;
        assert_eq!(
            runtime_to_json(&RuntimeValue::Float(f64::NAN)),
            json!("NaN")
        );
        assert_eq!(
            runtime_to_json(&RuntimeValue::Float(f64::INFINITY)),
            json!("Infinity")
        );
        assert_eq!(
            runtime_to_json(&RuntimeValue::Float(f64::NEG_INFINITY)),
            json!("-Infinity")
        );
        assert_eq!(runtime_to_json(&RuntimeValue::Float(1.5)), json!(1.5));
        assert_eq!(
            runtime_to_json(&RuntimeValue::List(vec![
                RuntimeValue::Float(f64::NAN),
                RuntimeValue::Map(
                    [("x".to_string(), RuntimeValue::Float(f64::NEG_INFINITY))].into()
                ),
            ])),
            json!(["NaN", {"x": "-Infinity"}])
        );
        assert_eq!(
            runtime_to_json(&RuntimeValue::Vector(vec![1.0, f32::INFINITY])),
            json!([1.0, "Infinity"])
        );
    }

    // 3.6 ffn (B2): temporal values reach HTTP JSON as ISO-8601.
    #[test]
    fn temporal_values_render_as_iso_json() {
        use namidb_query::exec::{CypherDuration, CypherPoint};
        assert_eq!(
            runtime_to_json(&RuntimeValue::Date(20_782)),
            serde_json::json!("2026-11-25")
        );
        assert_eq!(
            runtime_to_json(&RuntimeValue::Duration(Box::new(CypherDuration {
                months: 0,
                days: 1,
                seconds: 7_200,
                nanos: 0,
            }))),
            serde_json::json!("P1DT2H")
        );
        assert_eq!(
            runtime_to_json(&RuntimeValue::Time {
                nanos: 36_000_000_000_000,
                offset: Some(0),
            }),
            serde_json::json!("10:00:00Z")
        );
        assert_eq!(
            runtime_to_json(&RuntimeValue::Point(Box::new(CypherPoint {
                srid: 7203,
                x: 1.0,
                y: 2.0,
                z: None,
            }))),
            serde_json::json!({"crs": "cartesian", "srid": 7203, "x": 1.0, "y": 2.0})
        );
    }

    async fn fixture(auth_token: Option<&str>) -> Router {
        let (store, paths) = namidb_storage::parse_uri("memory://test").unwrap();
        let writer = WriterSession::open(store, paths).await.unwrap();
        let state = AppState::new(writer, auth_token.map(|s| s.to_string()), "test".into());
        build_router(state)
    }

    async fn post_json(app: &Router, uri: &str, body: serde_json::Value) -> (StatusCode, String) {
        let bytes = serde_json::to_vec(&body).unwrap();
        let response = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri(uri)
                    .header("content-type", "application/json")
                    .header(axum::http::header::CONTENT_LENGTH, bytes.len().to_string())
                    .body(Body::from(bytes))
                    .unwrap(),
            )
            .await
            .unwrap();
        let status = response.status();
        let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
        (status, String::from_utf8_lossy(&body).into_owned())
    }

    /// 3.7: a repeated statement reuses its plan, sees every commit, and is
    /// planned again once a commit changes the statistics (here: an index).
    #[tokio::test]
    async fn a_repeated_statement_is_replanned_after_a_commit() {
        let app = fixture(None).await;
        let q = "MATCH (n:CacheP) WHERE n.k = $k RETURN n.k AS k";
        let explain = format!("EXPLAIN {q}");
        let run = |k: i64| serde_json::json!({"query": q, "params": {"k": k}});
        let (s, _) = post_json(
            &app,
            "/v0/cypher",
            serde_json::json!({"query": "CREATE (:CacheP {k: 1})"}),
        )
        .await;
        assert_eq!(s, StatusCode::OK);
        let (_, before) =
            post_json(&app, "/v0/cypher", serde_json::json!({"query": explain})).await;
        assert!(!before.contains("NodeByPropertyValue"), "{before}");
        let (_, a) = post_json(&app, "/v0/cypher", run(1)).await;
        let hits = statement_cache::statement_plan_hits();
        let (_, b) = post_json(&app, "/v0/cypher", run(1)).await;
        assert_eq!(a, b);
        assert!(a.contains("\"k\":1"), "{a}");
        assert!(
            statement_cache::statement_plan_hits() > hits,
            "the second run reused the plan"
        );
        // A commit: the same text sees the new row.
        let (s, _) = post_json(
            &app,
            "/v0/cypher",
            serde_json::json!({"query": "CREATE (:CacheP {k: 2})"}),
        )
        .await;
        assert_eq!(s, StatusCode::OK);
        let (_, c) = post_json(&app, "/v0/cypher", run(2)).await;
        assert!(c.contains("\"k\":2"), "{c}");
        // An index: the same text is planned against the new statistics.
        let (s, body) = post_json(
            &app,
            "/v0/cypher",
            serde_json::json!({"query": "CREATE INDEX cachep_k FOR (n:CacheP) ON (n.k)"}),
        )
        .await;
        assert_eq!(s, StatusCode::OK, "{body}");
        let (_, after) = post_json(&app, "/v0/cypher", serde_json::json!({"query": explain})).await;
        assert!(after.contains("NodeByPropertyValue"), "{after}");
        let (_, d) = post_json(&app, "/v0/cypher", run(2)).await;
        assert_eq!(c, d);
    }

    async fn get_json(app: &Router, uri: &str) -> (StatusCode, String) {
        let response = app
            .clone()
            .oneshot(Request::builder().uri(uri).body(Body::empty()).unwrap())
            .await
            .unwrap();
        let status = response.status();
        let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
        (status, String::from_utf8_lossy(&body).into_owned())
    }

    /// 3.4.2 flushed under the writer lock after two consecutive superseded
    /// off-lock flushes whatever the memtable size. An index activation and a
    /// DDL landing during two builds were enough: the locked flush then built
    /// the whole memtable while every write waited (a 102 s write, three 30 s
    /// timeouts, in the live-workload bench). The fallback now runs only once
    /// writes are held back by the memtable's hard bound anyway, or after
    /// eight consecutive supersedes as the progress guarantee.
    #[test]
    fn a_superseded_flush_takes_the_writer_lock_only_when_writes_wait_anyway() {
        const GIB: usize = 1 << 30;
        // The 3.4.2 trigger: two supersedes, a memtable far from full.
        assert!(!flush_under_lock(2, 64 << 20, GIB));
        assert!(!flush_under_lock(
            SUPERSEDED_FLUSHES_FORCE_LOCKED - 1,
            64 << 20,
            GIB
        ));
        // Writes are already held back: a locked flush costs them nothing.
        assert!(flush_under_lock(2, GIB, GIB));
        assert!(!flush_under_lock(1, GIB, GIB));
        // The progress guarantee, bounded or not.
        assert!(flush_under_lock(SUPERSEDED_FLUSHES_FORCE_LOCKED, 0, GIB));
        assert!(!flush_under_lock(
            SUPERSEDED_FLUSHES_FORCE_LOCKED - 1,
            GIB,
            0
        ));
        assert!(flush_under_lock(SUPERSEDED_FLUSHES_FORCE_LOCKED, GIB, 0));
    }

    #[test]
    fn shutdown_cause_maps_each_signal_to_its_greppable_name() {
        assert_eq!(ShutdownCause::Sigint.as_str(), "SIGINT");
        assert_eq!(ShutdownCause::Sigterm.as_str(), "SIGTERM");
    }

    fn shutdown_test_config(ns: &str) -> Config {
        Config {
            store_uri: format!("memory://{ns}"),
            listen: "127.0.0.1:0".parse().unwrap(),
            http_max_body_bytes: crate::DEFAULT_HTTP_CYPHER_BODY_LIMIT_BYTES,
            http_request_timeout: None,
            auth_token: None,
            auth_tokens_file: None,
            auth_tokens_reload_interval: Duration::ZERO,
            no_auth: true,
            backup_target_uri: None,
            group_commit_window: Duration::ZERO,
            #[cfg(feature = "jwt")]
            jwt: None,
            #[cfg(feature = "pdp")]
            pdp_url: None,
            flush_interval: Duration::ZERO,
            compaction_interval: Duration::ZERO,
            sweep_min_age: Duration::ZERO,
            sweep_superseded_min_age: Duration::ZERO,
            sweep_delete: false,
            restore_point_retention: Duration::ZERO,
            bolt_listen: None,
            bolt_max_message_bytes: 64 << 20,
            bolt_tx_timeout: Duration::ZERO,
            query_timeout: Duration::from_secs(30),
            write_timeout: Duration::from_secs(30),
            query_row_cap: 0,
            compaction_l0_trigger: 0,
            write_stall_l0: 0,
            write_stall_delay: Duration::ZERO,
            memtable_flush_bytes: 0,
            memtable_stall_bytes: 0,
            writer_lock_timeout: Duration::from_secs(5),
            tls_cert: None,
            tls_key: None,
            slow_query_threshold: Duration::ZERO,
            multi_tenant: false,
            default_namespace: ns.to_string(),
            max_namespaces: 100,
            namespace_idle_timeout: Duration::from_secs(3600),
            fence_policy: Default::default(),
        }
    }

    /// The shutdown watch closing without ever signalling means the signal
    /// task died. The server still stops — but exit code 0 would misreport
    /// that as a clean drain, so `serve_http` must surface it as an error.
    #[tokio::test]
    async fn serve_http_fails_when_the_shutdown_channel_closes_without_a_signal() {
        let (shutdown_tx, shutdown_rx) = tokio::sync::watch::channel(false);
        drop(shutdown_tx);
        let err = serve_http(
            Router::new(),
            shutdown_test_config("serve-http-closed-channel"),
            None,
            shutdown_rx,
        )
        .await
        .expect_err("a channel closure is not a graceful shutdown");
        assert!(
            err.to_string().contains("without a shutdown signal"),
            "unexpected error: {err}"
        );
    }

    #[tokio::test]
    async fn serve_http_keeps_the_clean_exit_path_for_a_signalled_drain() {
        let (shutdown_tx, shutdown_rx) = tokio::sync::watch::channel(false);
        shutdown_tx.send(true).unwrap();
        serve_http(
            Router::new(),
            shutdown_test_config("serve-http-signalled"),
            None,
            shutdown_rx,
        )
        .await
        .expect("a signal-driven drain must keep exit code 0");
    }

    /// A request that never finishes must not hold the plain-HTTP drain
    /// open: after the grace the server stops anyway, with exit code 0.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn serve_http_bounds_the_drain_of_a_request_that_never_finishes() {
        use tokio::io::AsyncWriteExt as _;
        let port = std::net::TcpListener::bind("127.0.0.1:0")
            .unwrap()
            .local_addr()
            .unwrap()
            .port();
        let mut config = shutdown_test_config("serve-http-drain-grace");
        config.listen = format!("127.0.0.1:{port}").parse().unwrap();
        let app = Router::new().route("/hang", get(std::future::pending::<&'static str>));
        let (shutdown_tx, shutdown_rx) = tokio::sync::watch::channel(false);
        let server = tokio::spawn(serve_http_with_grace(
            app,
            config,
            None,
            shutdown_rx,
            Duration::from_millis(300),
        ));
        let mut stream = None;
        for _ in 0..250 {
            match tokio::net::TcpStream::connect(("127.0.0.1", port)).await {
                Ok(s) => {
                    stream = Some(s);
                    break;
                }
                Err(_) => tokio::time::sleep(Duration::from_millis(20)).await,
            }
        }
        let mut stream = stream.expect("the server never listened");
        stream
            .write_all(b"GET /hang HTTP/1.1\r\nhost: test\r\n\r\n")
            .await
            .unwrap();
        tokio::time::sleep(Duration::from_millis(200)).await;
        shutdown_tx.send(true).unwrap();
        tokio::time::timeout(Duration::from_secs(10), server)
            .await
            .expect("the drain must give up after its grace")
            .unwrap()
            .expect("a signal-driven drain must keep exit code 0");
        drop(stream);
    }

    /// Item 56 end-to-end: a runaway write is listed with its statement and
    /// growing elapsed, POST cancel aborts it with the cancelled error, the
    /// writer is immediately usable, no partial rows leak, and the registry
    /// drains to empty.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn admin_can_list_and_cancel_a_runaway_write() {
        let app = fixture(None).await;

        let runaway = "UNWIND range(1, 4000000) AS i CREATE (:Runaway {v: i})";
        let app_for_write = app.clone();
        let write = tokio::spawn(async move {
            post_json(
                &app_for_write,
                "/v0/cypher",
                serde_json::json!({ "query": runaway }),
            )
            .await
        });

        // Poll until the write shows up in the list.
        let deadline = std::time::Instant::now() + Duration::from_secs(10);
        let id = loop {
            let (status, body) = get_json(&app, "/v0/admin/queries").await;
            assert_eq!(status, StatusCode::OK, "{body}");
            let parsed: serde_json::Value = serde_json::from_str(&body).unwrap();
            let queries = parsed["queries"].as_array().unwrap();
            if let Some(entry) = queries
                .iter()
                .find(|q| q["statement"].as_str().unwrap().contains("Runaway"))
            {
                assert_eq!(entry["protocol"], "http");
                break entry["id"].as_u64().unwrap();
            }
            assert!(
                std::time::Instant::now() < deadline,
                "runaway write never appeared in the list"
            );
            tokio::time::sleep(Duration::from_millis(5)).await;
        };

        let (status, body) = post_json(
            &app,
            &format!("/v0/admin/queries/{id}/cancel"),
            serde_json::json!({}),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{body}");

        let (status, body) = write.await.unwrap();
        assert_eq!(status, StatusCode::CONFLICT, "cancelled write: {body}");
        assert!(
            body.contains("cancelled") && body.contains("Terminated"),
            "cancel must be named with its taxonomy: {body}"
        );

        // No partial rows: the staged batch was discarded, not committed.
        let (status, body) = post_json(
            &app,
            "/v0/cypher",
            serde_json::json!({ "query": "MATCH (r:Runaway) RETURN count(r) AS n" }),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{body}");
        assert!(body.contains("\"n\":0"), "no partial rows may leak: {body}");

        // The writer is immediately usable and the registry drains.
        let (status, body) = post_json(
            &app,
            "/v0/cypher",
            serde_json::json!({ "query": "CREATE (:After {ok: true})" }),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{body}");
        let (_, body) = get_json(&app, "/v0/admin/queries").await;
        let parsed: serde_json::Value = serde_json::from_str(&body).unwrap();
        assert!(
            parsed["queries"].as_array().unwrap().is_empty(),
            "registry must drain: {body}"
        );

        // Cancelling a finished id is a 404, never a cross-query kill.
        let (status, _) = post_json(
            &app,
            &format!("/v0/admin/queries/{id}/cancel"),
            serde_json::json!({}),
        )
        .await;
        assert_eq!(status, StatusCode::NOT_FOUND);
    }

    /// Multi-tenant scoping: a namespace's admin surface neither lists nor
    /// cancels another tenant's queries.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn multi_tenant_query_admin_is_namespace_scoped() {
        let app = multi_tenant_app("default").await;

        let runaway = "UNWIND range(1, 4000000) AS i CREATE (:Runaway {v: i})";
        let app_for_write = app.clone();
        let write = tokio::spawn(async move {
            post_json(
                &app_for_write,
                "/acme/v0/cypher",
                serde_json::json!({ "query": runaway }),
            )
            .await
        });

        let deadline = std::time::Instant::now() + Duration::from_secs(10);
        let id = loop {
            let (_, body) = get_json(&app, "/acme/v0/admin/queries").await;
            let parsed: serde_json::Value = serde_json::from_str(&body).unwrap();
            if let Some(entry) = parsed["queries"]
                .as_array()
                .unwrap()
                .iter()
                .find(|q| q["statement"].as_str().unwrap().contains("Runaway"))
            {
                assert_eq!(entry["namespace"], "acme");
                break entry["id"].as_u64().unwrap();
            }
            assert!(
                std::time::Instant::now() < deadline,
                "write never listed in its namespace"
            );
            tokio::time::sleep(Duration::from_millis(5)).await;
        };

        // The unprefixed (header/default-ns) admin route exists too — an
        // operator polling /v0/admin/queries on a multi-tenant server got a
        // 404 before the twins were added.
        let response = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/v0/admin/queries")
                    .header("x-namidb-namespace", "acme")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(
            response.status(),
            StatusCode::OK,
            "unprefixed multi-tenant query admin must route"
        );

        // Another namespace sees nothing and cannot cancel it.
        let (_, body) = get_json(&app, "/beta/v0/admin/queries").await;
        let parsed: serde_json::Value = serde_json::from_str(&body).unwrap();
        assert!(parsed["queries"].as_array().unwrap().is_empty(), "{body}");
        let (status, _) = post_json(
            &app,
            &format!("/beta/v0/admin/queries/{id}/cancel"),
            serde_json::json!({}),
        )
        .await;
        assert_eq!(
            status,
            StatusCode::NOT_FOUND,
            "cross-namespace cancel must 404"
        );

        // The owning namespace can.
        let (status, _) = post_json(
            &app,
            &format!("/acme/v0/admin/queries/{id}/cancel"),
            serde_json::json!({}),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        let (status, body) = write.await.unwrap();
        assert_eq!(status, StatusCode::CONFLICT, "{body}");
    }

    /// A long READ cancels through the same probes (the scan/expand loops).
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn admin_can_cancel_a_runaway_read() {
        let app = fixture(None).await;
        let runaway =
            "UNWIND range(1, 4000) AS a UNWIND range(1, 4000) AS b RETURN count(a * b) AS n";
        let app_for_read = app.clone();
        let read = tokio::spawn(async move {
            post_json(
                &app_for_read,
                "/v0/cypher",
                serde_json::json!({ "query": runaway }),
            )
            .await
        });
        let deadline = std::time::Instant::now() + Duration::from_secs(10);
        let id = loop {
            let (_, body) = get_json(&app, "/v0/admin/queries").await;
            let parsed: serde_json::Value = serde_json::from_str(&body).unwrap();
            if let Some(entry) = parsed["queries"]
                .as_array()
                .unwrap()
                .iter()
                .find(|q| q["statement"].as_str().unwrap().contains("UNWIND"))
            {
                break entry["id"].as_u64().unwrap();
            }
            assert!(
                std::time::Instant::now() < deadline,
                "read never appeared in the list"
            );
            tokio::time::sleep(Duration::from_millis(5)).await;
        };
        let (status, _) = post_json(
            &app,
            &format!("/v0/admin/queries/{id}/cancel"),
            serde_json::json!({}),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        let (status, body) = read.await.unwrap();
        assert_eq!(status, StatusCode::CONFLICT, "{body}");
        assert!(body.contains("cancelled"), "{body}");
    }

    /// A cartesian product does no storage reads, so it used to reach no
    /// cooperative probe between its operator boundaries: `MATCH (a:N),
    /// (b:N)` over 3,000 nodes ran > 40 s past `--query-timeout 1s` and
    /// ignored an admin cancel. Both must now stop it mid-product.
    async fn seed_cartesian(app: &Router) {
        let (status, body) = post_json(
            app,
            "/v0/cypher",
            serde_json::json!({ "query": "UNWIND range(1, 3000) AS i CREATE (:N {i: i})" }),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{body}");
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn admin_can_cancel_a_runaway_cartesian_product() {
        let app = fixture(None).await;
        seed_cartesian(&app).await;
        let runaway = "MATCH (a:N), (b:N) RETURN count(*) AS cartesian";
        let app_for_read = app.clone();
        let read = tokio::spawn(async move {
            post_json(
                &app_for_read,
                "/v0/cypher",
                serde_json::json!({ "query": runaway }),
            )
            .await
        });
        let deadline = std::time::Instant::now() + Duration::from_secs(10);
        let id = loop {
            let (_, body) = get_json(&app, "/v0/admin/queries").await;
            let parsed: serde_json::Value = serde_json::from_str(&body).unwrap();
            if let Some(entry) = parsed["queries"]
                .as_array()
                .unwrap()
                .iter()
                .find(|q| q["statement"].as_str().unwrap().contains("cartesian"))
            {
                break entry["id"].as_u64().unwrap();
            }
            assert!(
                std::time::Instant::now() < deadline,
                "read never appeared in the list"
            );
            tokio::time::sleep(Duration::from_millis(5)).await;
        };
        let (status, _) = post_json(
            &app,
            &format!("/v0/admin/queries/{id}/cancel"),
            serde_json::json!({}),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        let cancelled_at = std::time::Instant::now();
        let (status, body) = read.await.unwrap();
        assert_eq!(status, StatusCode::CONFLICT, "{body}");
        assert!(body.contains("cancelled"), "{body}");
        assert!(
            cancelled_at.elapsed() < Duration::from_millis(1_500),
            "the product kept running {:?} after the cancel",
            cancelled_at.elapsed()
        );
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn query_timeout_stops_a_cartesian_product() {
        let (store, paths) = namidb_storage::parse_uri("memory://test").unwrap();
        let writer = WriterSession::open(store, paths).await.unwrap();
        let state =
            AppState::new(writer, None, "test".into()).with_query_timeout(Duration::from_secs(1));
        let app = build_router(state);
        seed_cartesian(&app).await;
        let start = std::time::Instant::now();
        let (status, body) = post_json(
            &app,
            "/v0/cypher",
            serde_json::json!({ "query": "MATCH (a:N), (b:N) RETURN count(*) AS n" }),
        )
        .await;
        let elapsed = start.elapsed();
        assert_eq!(status, StatusCode::GATEWAY_TIMEOUT, "{body}");
        assert!(
            elapsed < Duration::from_millis(2_500),
            "a 1 s timeout took {elapsed:?} to stop the product"
        );
    }

    /// The query list carries statement text: read-only tokens get 403 on
    /// both routes, and the unauthenticated /v0/metrics never exposes it.
    #[tokio::test]
    async fn query_admin_requires_the_write_role() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("tokens.json");
        std::fs::write(
            &path,
            r#"{ "tokens": [{ "name": "ro", "token": "ro-key", "role": "read-only" }] }"#,
        )
        .unwrap();
        let auth = Arc::new(AuthConfig::load_file(&path).unwrap());
        let app = multi_tenant_app_auth(auth, "default").await;
        for (method, uri) in [
            ("GET", "/acme/v0/admin/queries"),
            ("POST", "/acme/v0/admin/queries/1/cancel"),
        ] {
            let response = app
                .clone()
                .oneshot(
                    Request::builder()
                        .method(method)
                        .uri(uri)
                        .header("authorization", "Bearer ro-key")
                        .body(Body::empty())
                        .unwrap(),
                )
                .await
                .unwrap();
            assert_eq!(
                response.status(),
                StatusCode::FORBIDDEN,
                "{method} {uri} must be write-role gated"
            );
        }
    }

    /// Item 59's deferred hazard, now closed: hyper dropping the handler
    /// future (client disconnect, request TimeoutLayer) must NOT cancel a
    /// write mid-durability. The section runs on a shielded task, so the
    /// commit reaches its definite outcome and the writer is released
    /// cleanly even when nobody is left to read the response.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn dropped_write_handler_still_reaches_a_definite_outcome() {
        let app = fixture(None).await;
        let write = post_json(
            &app,
            "/v0/cypher",
            serde_json::json!({ "query": "UNWIND range(1, 200000) AS i CREATE (:D {v: i})" }),
        );
        // Drop the request future mid-write — exactly what the TimeoutLayer
        // or a vanished client does.
        let _ = tokio::time::timeout(Duration::from_millis(30), write).await;

        // 3.6 fw2: dropping the handler raises the statement's cancel flag,
        // so a write still executing stops (nothing it staged survives) while
        // one already committing finishes. Either way the outcome is
        // definite — all rows or none, never a partial batch — and the
        // writer is released: the next write succeeds.
        let (status, body) = post_json(
            &app,
            "/v0/cypher",
            serde_json::json!({ "query": "CREATE (:After {ok: true})" }),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{body}");
        let deadline = std::time::Instant::now() + Duration::from_secs(30);
        let mut zero_since = None;
        loop {
            let (status, body) = post_json(
                &app,
                "/v0/cypher",
                serde_json::json!({ "query": "MATCH (d:D) RETURN count(d) AS n" }),
            )
            .await;
            assert_eq!(status, StatusCode::OK, "{body}");
            if body.contains("\"n\":200000") {
                break;
            }
            assert!(
                body.contains("\"n\":0"),
                "no partial state may ever be visible: {body}"
            );
            let since = *zero_since.get_or_insert_with(std::time::Instant::now);
            if since.elapsed() > Duration::from_secs(3) {
                break;
            }
            assert!(
                std::time::Instant::now() < deadline,
                "abandoned write never reached an outcome: {body}"
            );
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        let (status, body) = post_json(
            &app,
            "/v0/cypher",
            serde_json::json!({ "query": "MATCH (a:After) RETURN count(a) AS n" }),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{body}");
        assert!(body.contains("\"n\":1"), "{body}");
    }

    /// A schema DDL whose request is dropped (the HTTP request ceiling's
    /// 408, a vanished client) still commits: it runs on a task of its own,
    /// and SHOW INDEXES shows the index once the writer lock frees up. Before,
    /// the dropped request took the statement with it, and only "request
    /// timeout" told the client anything.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn dropped_index_ddl_still_commits() {
        let (store, paths) = namidb_storage::parse_uri("memory://test").unwrap();
        let writer = WriterSession::open(store, paths).await.unwrap();
        let state = AppState::new(writer, None, "test".into());
        let app = build_router(state.clone());
        let (status, body) = post_json(
            &app,
            "/v0/cypher",
            serde_json::json!({ "query": "UNWIND range(1, 50) AS i CREATE (:Doc {slug: 's' + toString(i), n: i})" }),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{body}");

        // Hold the writer lock so the DDL cannot finish inside the request,
        // then drop the request the way the TimeoutLayer does.
        let held = state.writer.lock().await;
        let ddl = post_json(
            &app,
            "/v0/cypher",
            serde_json::json!({ "query": "CREATE INDEX FOR (d:Doc) ON (d.slug)" }),
        );
        assert!(
            tokio::time::timeout(Duration::from_millis(200), ddl)
                .await
                .is_err(),
            "the DDL must still be waiting for the writer lock"
        );
        drop(held);

        let deadline = std::time::Instant::now() + Duration::from_secs(30);
        loop {
            let (status, body) = post_json(
                &app,
                "/v0/cypher",
                serde_json::json!({ "query": "SHOW INDEXES" }),
            )
            .await;
            assert_eq!(status, StatusCode::OK, "{body}");
            let rows: serde_json::Value = serde_json::from_str(&body).unwrap();
            let committed = rows["rows"]
                .as_array()
                .unwrap()
                .iter()
                .any(|row| row["labelsOrTypes"][0] == "Doc" && row["properties"][0] == "slug");
            if committed {
                break;
            }
            assert!(
                std::time::Instant::now() < deadline,
                "the dropped DDL never committed: {body}"
            );
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        // The type was inferred off the lock from a live value, and the writer is free.
        let manifest = state.snapshot.load().manifest().manifest.clone();
        let slug = manifest
            .schema
            .label("Doc")
            .and_then(|label| label.properties.iter().find(|p| p.name == "slug"))
            .cloned()
            .expect("slug declared");
        assert!(slug.indexed && !slug.type_pending, "{slug:?}");
        assert_eq!(slug.data_type, namidb_core::DataType::Utf8);
        let (status, body) = post_json(
            &app,
            "/v0/cypher",
            serde_json::json!({ "query": "CREATE (:Doc {slug: 'after'})" }),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{body}");
    }

    /// Sixth field report: two deadlines used to overlap silently — a
    /// `--query-timeout 300s` still died at 120s with a 408 from the outer
    /// HTTP layer instead of its own 504. The derived default must always
    /// clear the configured budgets, and an explicit value is honoured
    /// (with a boot warning when it would truncate them).
    #[test]
    fn http_request_timeout_never_silently_truncates_query_budgets() {
        let base = |query: Duration, write: Duration, explicit: Option<Duration>| {
            let mut config = shutdown_test_config("http-timeout");
            config.query_timeout = query;
            config.write_timeout = write;
            config.http_request_timeout = explicit;
            config
        };
        // Derived: comfortably above the largest budget.
        let derived = resolve_http_request_timeout(&base(
            Duration::from_secs(300),
            Duration::from_secs(60),
            None,
        ));
        assert!(
            derived > Duration::from_secs(300),
            "a 300s query budget must not be cut by the outer layer, got {derived:?}"
        );
        // Small budgets keep the historical 120s floor.
        assert_eq!(
            resolve_http_request_timeout(&base(
                Duration::from_secs(30),
                Duration::from_secs(60),
                None
            )),
            Duration::from_secs(120)
        );
        // Disabled budgets keep the floor too (not an unbounded ceiling).
        assert_eq!(
            resolve_http_request_timeout(&base(Duration::ZERO, Duration::ZERO, None)),
            Duration::from_secs(120)
        );
        // Explicit wins, including the disable sentinel.
        assert_eq!(
            resolve_http_request_timeout(&base(
                Duration::from_secs(30),
                Duration::from_secs(60),
                Some(Duration::from_secs(5))
            )),
            Duration::from_secs(5)
        );
        assert!(resolve_http_request_timeout(&base(
            Duration::from_secs(30),
            Duration::from_secs(60),
            Some(Duration::ZERO)
        ))
        .is_zero());
    }

    /// Item 59: the group-commit waiter is bounded by the write deadline —
    /// a stalled committer yields the honest indeterminate outcome instead
    /// of an unbounded wait, and the committer itself is never cancelled
    /// (the sender stays alive; a later resolution is still deliverable).
    #[tokio::test(start_paused = true)]
    async fn group_ack_times_out_indeterminate_without_touching_the_committer() {
        let (tx, rx) = tokio::sync::oneshot::channel::<Result<(), SharedCommitError>>();
        let deadline = std::time::Instant::now() + Duration::from_millis(50);
        let waiter = tokio::spawn(bounded_group_ack(rx, Some(deadline)));
        tokio::time::advance(Duration::from_millis(100)).await;
        assert!(matches!(waiter.await.unwrap(), GroupAck::Indeterminate));
        // The committer side is untouched: a late resolution simply finds
        // the waiter gone (send returns the value back), never a panic or a
        // poisoned coordinator.
        let _ = tx.send(Ok(()));

        // A resolved ack inside the deadline maps through unchanged.
        let (tx, rx) = tokio::sync::oneshot::channel::<Result<(), SharedCommitError>>();
        tx.send(Ok(())).unwrap();
        assert!(matches!(
            bounded_group_ack(rx, Some(std::time::Instant::now() + Duration::from_secs(5))).await,
            GroupAck::Committed
        ));
        // No deadline configured = today's unbounded wait, resolved acks only.
        let (tx, rx) = tokio::sync::oneshot::channel::<Result<(), SharedCommitError>>();
        drop(tx);
        assert!(matches!(
            bounded_group_ack(rx, None).await,
            GroupAck::CoordinatorExited
        ));
    }

    /// Plan item 28: the HTTP JSON parameter route had no unit tests and no
    /// HTTP test posted a non-empty params map.
    #[test]
    fn json_params_convert_nested_shapes_and_reject_out_of_range_integers() {
        let map = serde_json::json!({
            "nested": {"list": [1, 2.5, "x", null, true]},
            "imax": i64::MAX,
            "imin": i64::MIN,
            "tenth": 0.1,
        });
        let params = params_from_json(map.as_object().unwrap()).unwrap();
        match params.get("nested") {
            Some(RuntimeValue::Map(m)) => match m.get("list") {
                Some(RuntimeValue::List(items)) => {
                    assert_eq!(items.len(), 5);
                    assert!(matches!(items[0], RuntimeValue::Integer(1)));
                    assert!(matches!(items[1], RuntimeValue::Float(f) if f == 2.5));
                    assert!(matches!(&items[2], RuntimeValue::String(s) if s == "x"));
                    assert!(matches!(items[3], RuntimeValue::Null));
                    assert!(matches!(items[4], RuntimeValue::Bool(true)));
                }
                other => panic!("nested list must survive: {other:?}"),
            },
            other => panic!("nested map must survive: {other:?}"),
        }
        assert!(matches!(params.get("imax"), Some(RuntimeValue::Integer(i)) if *i == i64::MAX));
        assert!(matches!(params.get("imin"), Some(RuntimeValue::Integer(i)) if *i == i64::MIN));
        assert!(
            matches!(params.get("tenth"), Some(RuntimeValue::Float(f)) if *f == 0.1),
            "0.1 must round-trip bit-exact through serde_json"
        );

        let oversized = serde_json::json!({"big": u64::MAX});
        let error = params_from_json(oversized.as_object().unwrap()).unwrap_err();
        assert!(
            error.contains("64-bit signed range"),
            "a u64 beyond i64::MAX must be rejected, not degraded to a float: {error}"
        );
    }

    #[tokio::test]
    async fn http_cypher_executes_with_a_non_empty_params_map() {
        let app = fixture(None).await;
        let body = serde_json::to_vec(&serde_json::json!({
            "query": "RETURN $flag AS flag, $nums AS nums, $meta AS meta, $tenth AS tenth",
            "params": {
                "flag": true,
                "nums": [1, 2, 3],
                "meta": {"tenant": "acme"},
                "tenth": 0.1,
            }
        }))
        .unwrap();
        let response = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v0/cypher")
                    .header("content-type", "application/json")
                    .header(axum::http::header::CONTENT_LENGTH, body.len().to_string())
                    .body(Body::from(body))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let bytes = to_bytes(response.into_body(), usize::MAX).await.unwrap();
        let parsed: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        let row = &parsed["rows"][0];
        assert_eq!(row["flag"], serde_json::json!(true));
        assert_eq!(row["nums"], serde_json::json!([1, 2, 3]));
        assert_eq!(row["meta"], serde_json::json!({"tenant": "acme"}));
        assert_eq!(row["tenth"], serde_json::json!(0.1), "float round-trip");
    }

    #[tokio::test]
    async fn http_cypher_rejects_an_out_of_range_integer_param_with_400() {
        let app = fixture(None).await;
        let body = format!(
            "{{\"query\": \"RETURN $big AS big\", \"params\": {{\"big\": {}}}}}",
            u64::MAX
        );
        let response = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v0/cypher")
                    .header("content-type", "application/json")
                    .header(axum::http::header::CONTENT_LENGTH, body.len().to_string())
                    .body(Body::from(body))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    }

    /// Unaudited dimension (25tb-readiness): the in-process concurrent write
    /// contract. Simultaneous HTTP write transactions serialize on the
    /// writer mutex — both must succeed, their effects must both commit, and
    /// a subsequent read sees every write exactly once.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn concurrent_http_writes_serialize_and_both_commit() {
        let app = fixture(None).await;
        let post = |app: Router, body: serde_json::Value| async move {
            let body = serde_json::to_vec(&body).unwrap();
            app.oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v0/cypher")
                    .header("content-type", "application/json")
                    .header(axum::http::header::CONTENT_LENGTH, body.len().to_string())
                    .body(Body::from(body))
                    .unwrap(),
            )
            .await
            .unwrap()
        };
        let mut writers = Vec::new();
        for ordinal in 0..8 {
            let app = app.clone();
            writers.push(tokio::spawn(async move {
                let response = post(
                    app,
                    serde_json::json!({
                        "query": format!("CREATE (:Audit {{slot: {ordinal}}})")
                    }),
                )
                .await;
                response.status()
            }));
        }
        for writer in writers {
            assert_eq!(
                writer.await.unwrap(),
                StatusCode::OK,
                "every concurrent write must serialize and succeed"
            );
        }
        let response = post(
            app,
            serde_json::json!({"query": "MATCH (a:Audit) RETURN count(*) AS c"}),
        )
        .await;
        assert_eq!(response.status(), StatusCode::OK);
        let bytes = to_bytes(response.into_body(), usize::MAX).await.unwrap();
        let parsed: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(
            parsed["rows"][0]["c"],
            serde_json::json!(8),
            "all eight serialized writes must be visible exactly once"
        );
    }

    /// Plan item 32 (the in-process half): the memory ceiling exercised
    /// against the REAL resident-set sample, not a synthetic gauge. A
    /// ceiling below the process's actual RSS must reject queries with 503
    /// and count them; a sane ceiling must serve. The cgroup `auto` mode in
    /// a real container stays with the pre-load runbook.
    #[tokio::test]
    async fn real_rss_ceiling_rejects_queries_and_recovers() {
        let (store, paths) = namidb_storage::parse_uri("memory://rss-ceiling").unwrap();
        let writer = WriterSession::open(store, paths).await.unwrap();
        // 1 MiB of resident set: under the process's, but over what one
        // small request asks for (a request larger than the whole ceiling
        // is refused even when nothing runs).
        let tiny = Arc::new(
            memory::MemoryGovernor::new(1 << 20).with_guard_basis(memory::GuardBasis::Rss),
        );
        if tiny.sample().is_none() {
            // Platform without a resident-set source: nothing real to test.
            return;
        }
        assert!(
            tiny.over_limit(),
            "a 1 MiB ceiling must sit below any real process RSS"
        );
        let state = AppState::new(writer, None, "rss-ceiling".into())
            .with_memory_governor(Arc::clone(&tiny));
        // 3.8: with nothing running the guard admits one statement at a
        // time over the ceiling (below); with a statement running it
        // refuses.
        let running = state.metrics.queries().register(
            metrics::Protocol::Http,
            "rss-ceiling",
            "MATCH (n) RETURN n",
        );
        let app = build_router(state);
        let body = serde_json::to_vec(&serde_json::json!({"query": "RETURN 1 AS v"})).unwrap();
        let response = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v0/cypher")
                    .header("content-type", "application/json")
                    .header(axum::http::header::CONTENT_LENGTH, body.len().to_string())
                    .body(Body::from(body.clone()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(
            response.status(),
            StatusCode::SERVICE_UNAVAILABLE,
            "a real over-ceiling RSS must reject queries"
        );
        let refused = to_bytes(response.into_body(), usize::MAX).await.unwrap();
        let refused: serde_json::Value = serde_json::from_slice(&refused).unwrap();
        assert_eq!(refused["code"], "memory_pressure");
        assert_eq!(refused["gql_status"], "53000");
        assert!(refused["error"]
            .as_str()
            .unwrap()
            .starts_with("process memory pressure"));
        assert!(tiny.rejected_queries() > 0, "the rejection must be counted");

        // 3.8: nothing running any more: admitted after the reclaim.
        drop(running);
        let response = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v0/cypher")
                    .header("content-type", "application/json")
                    .header(axum::http::header::CONTENT_LENGTH, body.len().to_string())
                    .body(Body::from(body.clone()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(
            response.status(),
            StatusCode::OK,
            "an idle engine over its ceiling admits one statement at a time"
        );
        assert!(tiny.idle_grants() > 0);

        // Recovery: the same server shape under a sane ceiling serves.
        let (store, paths) = namidb_storage::parse_uri("memory://rss-ceiling-ok").unwrap();
        let writer = WriterSession::open(store, paths).await.unwrap();
        let sane = Arc::new(memory::MemoryGovernor::new(usize::MAX));
        sane.sample();
        let state = AppState::new(writer, None, "rss-ceiling-ok".into()).with_memory_governor(sane);
        let app = build_router(state);
        let response = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v0/cypher")
                    .header("content-type", "application/json")
                    .header(axum::http::header::CONTENT_LENGTH, body.len().to_string())
                    .body(Body::from(body))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK, "a sane ceiling serves");
    }

    /// A shielded write section that waits
    /// for the writer takes a `Parked` guard, which cancels one foreground
    /// statement. Its handler holds the statement's `Foreground`; once the
    /// handler is gone (client disconnect, request timeout) the section goes
    /// on waiting, and it must not cancel the count of another statement
    /// that runs meanwhile. (The counters are process-global: other tests
    /// can only add to the foreground side, never make this assertion
    /// fail.)
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_write_section_waiting_after_its_handler_left_cancels_no_running_statement() {
        let (store, paths) = namidb_storage::parse_uri("memory://section-parked").unwrap();
        let writer = WriterSession::open(store, paths).await.unwrap();
        let state = AppState::new(writer, None, "section-parked".into())
            .with_writer_lock_timeout(Duration::from_secs(20));
        // Another statement holds the writer, so the section parks.
        let held = state.writer.lock().await;
        let parked_before = namidb_storage::background::parked_statements();
        let query = "CREATE (:Parked {k: 1})";
        let plan = namidb_query::lower(&namidb_query::parse(query).unwrap()).unwrap();
        let handler = {
            let state = state.clone();
            tokio::spawn(async move {
                let registered = state.metrics.queries().register(
                    metrics::Protocol::Http,
                    &state.namespace,
                    query,
                );
                registered
                    .scope(async {
                        // As `run_cypher` spawns the section.
                        let section = spawn_write_section(run_write_section(
                            state.clone(),
                            plan,
                            namidb_query::Params::new(),
                            None,
                            Duration::from_secs(20),
                        ));
                        section.await
                    })
                    .await
            })
        };
        let deadline = std::time::Instant::now() + Duration::from_secs(10);
        while namidb_storage::background::parked_statements() <= parked_before {
            assert!(
                std::time::Instant::now() < deadline,
                "the write section never parked on write admission"
            );
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        // The handler goes away; its section waits on.
        handler.abort();
        match handler.await {
            Err(error) => assert!(error.is_cancelled(), "{error}"),
            Ok(_) => panic!("the handler ended before it was dropped"),
        }
        // A read statement runs now.
        let statement = namidb_storage::background::Foreground::new();
        assert!(
            namidb_storage::background::foreground_active(),
            "a write section parked after its handler left cancelled a running statement: \
             maintenance would run unthrottled beside it"
        );
        drop(statement);
        drop(held);
        // The section reaches its outcome (the write commits).
        let deadline = std::time::Instant::now() + Duration::from_secs(10);
        loop {
            let owned = state.snapshot.load();
            let rows = namidb_query::execute(
                &namidb_query::lower(
                    &namidb_query::parse("MATCH (p:Parked) RETURN p.k AS k").unwrap(),
                )
                .unwrap(),
                &owned.borrow(),
                &namidb_query::Params::new(),
            )
            .await
            .unwrap();
            if rows.len() == 1 {
                break;
            }
            assert!(
                std::time::Instant::now() < deadline,
                "the abandoned section never committed"
            );
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    }

    async fn post_cypher_json(app: &Router, query: &str) -> (StatusCode, serde_json::Value) {
        let response = post_cypher(app, None, query).await;
        let status = response.status();
        let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
        (status, serde_json::from_slice(&body).unwrap())
    }

    /// #203: the reproduction from the issue (a 600k-row UNWIND that
    /// OOM-killed a 384 MiB container) fails with a typed 413 under a
    /// 64 MiB per-query budget, and the server keeps answering.
    #[tokio::test]
    async fn query_memory_budget_turns_the_oom_repro_into_a_413() {
        let (store, paths) = namidb_storage::parse_uri("memory://query-memory").unwrap();
        let writer = WriterSession::open(store, paths).await.unwrap();
        let governor =
            Arc::new(memory::MemoryGovernor::new(0).with_query_memory_max_bytes(64 << 20));
        assert_eq!(governor.query_memory_max_bytes(), 64 << 20);
        assert!(
            governor.query_memory_pool().is_none(),
            "no ceiling, no pool"
        );
        let state = AppState::new(writer, None, "query-memory".into())
            .with_query_row_cap(1_000_000)
            .with_memory_governor(governor);
        let app = build_router(state);

        let (status, json) = post_cypher_json(
            &app,
            "UNWIND range(1, 600000) AS i RETURN i, toString(i) AS s",
        )
        .await;
        assert_eq!(status, StatusCode::PAYLOAD_TOO_LARGE, "{json}");
        assert_eq!(json["code"], "query_memory_limit");
        assert_eq!(
            json["neo4j_code"],
            "Neo.ClientError.Statement.ResourceLimitExceeded"
        );
        assert_eq!(json["gql_status"], "54000");
        assert!(json["error"]
            .as_str()
            .unwrap()
            .contains("NAMIDB_QUERY_MEMORY_MAX_BYTES"));

        // Writes run under the same budget and abort before commit.
        let (status, json) = post_cypher_json(
            &app,
            "UNWIND range(1, 600000) AS i CREATE (:N {i: i}) RETURN i, toString(i) AS s",
        )
        .await;
        assert_eq!(status, StatusCode::PAYLOAD_TOO_LARGE, "{json}");
        let (status, json) = post_cypher_json(&app, "MATCH (n:N) RETURN count(n) AS c").await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(json["rows"][0]["c"], 0, "nothing partial was committed");

        let (status, json) = post_cypher_json(
            &app,
            "UNWIND range(1, 1000) AS i RETURN i, toString(i) AS s",
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{json}");
        assert_eq!(json["rows"].as_array().unwrap().len(), 1000);
    }

    /// A query that fits its own budget but finds the shared pool held by
    /// other queries gets the retryable memory-pressure 503.
    #[tokio::test]
    async fn full_query_memory_pool_is_a_retryable_503() {
        let (store, paths) = namidb_storage::parse_uri("memory://query-memory-pool").unwrap();
        let writer = WriterSession::open(store, paths).await.unwrap();
        // A ceiling far above any test RSS, so admission and the RSS probe
        // stay out of the way and only the pool decides.
        let governor = Arc::new(memory::MemoryGovernor::new(64 << 30));
        assert_eq!(governor.query_memory_max_bytes(), 32 << 30);
        let pool = Arc::clone(governor.query_memory_pool().unwrap());
        assert_eq!(pool.capacity_bytes(), 48 << 30);
        let holder = namidb_query::QueryMemoryBudget::new(usize::MAX).with_pool(Arc::clone(&pool));
        holder.charge(pool.capacity_bytes() - (1 << 20)).unwrap();
        let state = AppState::new(writer, None, "query-memory-pool".into())
            .with_memory_governor(Arc::clone(&governor));
        let app = build_router(state);

        let (status, json) = post_cypher_json(
            &app,
            "UNWIND range(1, 20000) AS i RETURN i, toString(i) AS s",
        )
        .await;
        assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE, "{json}");
        assert_eq!(json["code"], "memory_pressure");
        assert_eq!(
            json["neo4j_code"],
            "Neo.TransientError.General.DatabaseUnavailable"
        );
        assert_eq!(json["gql_status"], "53000");

        drop(holder);
        let (status, _) = post_cypher_json(
            &app,
            "UNWIND range(1, 20000) AS i RETURN i, toString(i) AS s",
        )
        .await;
        assert_eq!(
            status,
            StatusCode::OK,
            "the retry succeeds once the pool frees"
        );
        assert_eq!(
            pool.reserved_bytes(),
            0,
            "a finished query returns its reservation"
        );
        assert!(pool.rejections() >= 1);
    }

    /// #203 review: a write's HTTP response copies its returned rows like a
    /// read's, and is charged to the same budget *before* the commit. A write
    /// whose execution fits but whose response does not is refused with the
    /// deterministic 413 and leaves nothing committed, on the inline and on
    /// the group-commit path.
    ///
    /// The statement chains 16 `WITH` clauses; like every statement it runs
    /// on a 16 MiB stack, as on the server's runtime threads (`main.rs`),
    /// not on the test harness's 2 MiB thread, which a debug build of the
    /// featured write path no longer fits into at that depth.
    #[test]
    fn write_response_copies_are_charged_before_commit() {
        std::thread::Builder::new()
            .stack_size(16 * 1024 * 1024)
            .spawn(|| {
                tokio::runtime::Builder::new_current_thread()
                    .enable_all()
                    .build()
                    .unwrap()
                    .block_on(write_response_copies_are_charged_before_commit_body())
            })
            .unwrap()
            .join()
            .expect("the test thread panicked");
    }

    async fn write_response_copies_are_charged_before_commit_body() {
        // Four 1 MiB columns: the executor's working set is a few MiB, the
        // JSON copies (the rows again plus their escaped text) add ~12 MiB.
        let doubling = " WITH s + s AS s".repeat(16);
        let write = format!(
            "WITH 'xxxxxxxxxxxxxxxx' AS s{doubling} CREATE (:Wide) \
             RETURN s AS a, s AS b, s AS c, s AS d"
        );
        let limit = 10 << 20;

        // The statement alone fits the budget: only the response cannot.
        {
            let (store, paths) = namidb_storage::parse_uri("memory://write-response-dry").unwrap();
            let mut writer = WriterSession::open(store, paths).await.unwrap();
            let plan =
                build_plan(&cypher_parse(&write).unwrap(), &StatsCatalog::default()).unwrap();
            let budget = Arc::new(namidb_query::QueryMemoryBudget::new(limit));
            let outcome = namidb_query::with_query_memory(
                Some(Arc::clone(&budget)),
                execute_write_staged_with_deadline(&plan, &mut writer, &Params::new(), None),
            )
            .await
            .expect("the write's execution fits its budget");
            assert_eq!(outcome.rows.len(), 1);
            assert!(charge_json_rows(Some(&budget), &outcome.rows).is_err());
            writer.discard_batch();
        }

        for group_commit in [false, true] {
            let (store, paths) = namidb_storage::parse_uri("memory://write-response").unwrap();
            let writer = WriterSession::open(store, paths).await.unwrap();
            let governor =
                Arc::new(memory::MemoryGovernor::new(0).with_query_memory_max_bytes(limit));
            let mut state =
                AppState::new(writer, None, "write-response".into()).with_memory_governor(governor);
            if group_commit {
                state = state.with_group_commit(Duration::from_millis(1));
                state.spawn_group_committer();
            }
            let app = build_router(state);

            let (status, json) = post_cypher_json(&app, &write).await;
            // Not `{json}`: a wrongly accepted write echoes 4 MiB of rows.
            assert_eq!(
                status,
                StatusCode::PAYLOAD_TOO_LARGE,
                "group_commit={group_commit}: {}",
                json["error"]
            );
            assert_eq!(json["code"], "query_memory_limit");
            let (status, json) =
                post_cypher_json(&app, "MATCH (n:Wide) RETURN count(n) AS c").await;
            assert_eq!(status, StatusCode::OK, "{json}");
            assert_eq!(
                json["rows"][0]["c"], 0,
                "group_commit={group_commit}: the refused write must not commit"
            );

            // A write whose response fits still commits and answers.
            let (status, json) =
                post_cypher_json(&app, "CREATE (n:Wide {i: 1}) RETURN n.i AS i").await;
            assert_eq!(status, StatusCode::OK, "{json}");
            assert_eq!(json["rows"][0]["i"], 1);
            let (_, json) = post_cypher_json(&app, "MATCH (n:Wide) RETURN count(n) AS c").await;
            assert_eq!(json["rows"][0]["c"], 1);
        }
    }

    /// The JSON body copies the result twice; that is charged to the same
    /// budget, so a result that only just fit the executor cannot triple
    /// past the budget while the response is built.
    #[test]
    fn json_response_copies_are_charged() {
        use namidb_query::exec::memory::estimate_row_vec_bytes;
        let rows: Vec<namidb_query::Row> = (0..1000)
            .map(|i| {
                namidb_query::Row::new()
                    .with("i", RuntimeValue::Integer(i))
                    .with("s", RuntimeValue::String(i.to_string()))
            })
            .collect();
        let result = estimate_row_vec_bytes(&rows);
        // The executor leaves the root result charged.
        let tight = namidb_query::QueryMemoryBudget::new(result + result / 2);
        tight.charge(result).unwrap();
        let err = charge_json_response(Some(&tight), rows.clone()).unwrap_err();
        assert!(matches!(
            err,
            namidb_query::exec::ExecError::MemoryLimit(e)
                if e.scope == namidb_query::QueryMemoryScope::Query
        ));
        let ample = namidb_query::QueryMemoryBudget::new(4 * result);
        ample.charge(result).unwrap();
        assert_eq!(
            charge_json_response(Some(&ample), rows.clone())
                .unwrap()
                .len(),
            1000
        );
        assert_eq!(charge_json_response(None, rows).unwrap().len(), 1000);
    }

    /// 3.8: the executor charges a node value shared by many rows
    /// once, but the JSON body copies it for every row, so the response
    /// charge still counts it per holder.
    #[tokio::test]
    async fn json_response_charges_a_shared_node_per_holder() {
        use namidb_query::exec::memory::{
            estimate_row_vec_bytes, estimate_row_vec_bytes_per_holder,
        };
        let budget = std::sync::Arc::new(namidb_query::QueryMemoryBudget::new(usize::MAX));
        namidb_query::with_query_memory(Some(std::sync::Arc::clone(&budget)), async {
            let node = std::sync::Arc::new(namidb_query::exec::NodeValue::new(
                namidb_core::id::NodeId::new(),
                ["Big".to_string()]
                    .into_iter()
                    .collect::<std::collections::BTreeSet<_>>()
                    .into(),
                [("s".to_string(), RuntimeValue::String("x".repeat(1 << 20)))]
                    .into_iter()
                    .collect(),
            ));
            let rows: Vec<namidb_query::Row> = (0..100)
                .map(|i| {
                    namidb_query::Row::new()
                        .with("h", RuntimeValue::Node(std::sync::Arc::clone(&node)))
                        .with("i", RuntimeValue::Integer(i))
                })
                .collect();
            let executor = estimate_row_vec_bytes(&rows);
            assert!(executor < 1 << 20, "the rows hold references: {executor}");
            assert!(budget.node_bytes() > 1 << 20, "the node is charged once");
            let per_holder = estimate_row_vec_bytes_per_holder(&rows);
            assert!(per_holder > 100 << 20, "{per_holder}");
            let response = namidb_query::QueryMemoryBudget::new(50 << 20);
            let err = charge_json_response(Some(&response), rows).unwrap_err();
            assert!(matches!(err, namidb_query::exec::ExecError::MemoryLimit(_)));
        })
        .await;
    }

    #[tokio::test]
    async fn memory_limit_responses_expose_taxonomy_fields() {
        use namidb_query::{QueryMemoryExceeded, QueryMemoryScope};
        for (scope, status, code, neo4j_code, gql) in [
            (
                QueryMemoryScope::Query,
                StatusCode::PAYLOAD_TOO_LARGE,
                "query_memory_limit",
                "Neo.ClientError.Statement.ResourceLimitExceeded",
                "54000",
            ),
            (
                QueryMemoryScope::Shared,
                StatusCode::SERVICE_UNAVAILABLE,
                "memory_pressure",
                "Neo.TransientError.General.DatabaseUnavailable",
                "53000",
            ),
            (
                QueryMemoryScope::Process,
                StatusCode::SERVICE_UNAVAILABLE,
                "memory_pressure",
                "Neo.TransientError.General.DatabaseUnavailable",
                "53000",
            ),
        ] {
            let error = namidb_query::exec::ExecError::MemoryLimit(QueryMemoryExceeded {
                scope,
                required_bytes: 2,
                limit_bytes: 1,
                operator: None,
                rows: None,
            });
            let response = exec_failure_response("read execution failed", &error);
            assert_eq!(response.status(), status, "{scope:?}");
            let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
            let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
            assert_eq!(json["code"], code);
            assert_eq!(json["neo4j_code"], neo4j_code);
            assert_eq!(json["gql_status"], gql);
        }
    }

    #[test]
    fn query_memory_setting_resolves_against_the_ceiling() {
        use memory::resolve_query_memory_max_bytes as resolve;
        use memory::resolve_query_memory_max_bytes_with as resolve_with;
        assert_eq!(
            resolve_with("auto", 0, Some(1000)),
            Ok(250),
            "no ceiling: a quarter of the available memory"
        );
        assert_eq!(
            resolve_with("auto", 0, None),
            Ok(0),
            "no ceiling and unknown memory: off"
        );
        assert_eq!(resolve_with("0", 0, Some(1000)), Ok(0));
        // Half of a ceiling above the 3.8 small-plan range ...
        let big = 1000usize << 30;
        assert_eq!(resolve_with("auto", big, Some(1 << 50)), Ok(big / 2));
        assert_eq!(resolve("auto", big), Ok(big / 2));
        assert_eq!(resolve(" AUTO ", big), Ok(big / 2));
        assert_eq!(resolve("", big), Ok(big / 2));
        // ... and of a small engine's (under 8 GiB) too (a
        // quarter on 3.8 before the fix, half on 3.7.0).
        assert_eq!(resolve("auto", 1000), Ok(500));
        assert_eq!(resolve("0", 1000), Ok(0));
        assert_eq!(resolve("4096", 0), Ok(4096));
        assert!(resolve("64MiB", 0)
            .unwrap_err()
            .contains("NAMIDB_QUERY_MEMORY_MAX_BYTES"));

        let clamped = memory::MemoryGovernor::new(1000).with_query_memory_max_bytes(900);
        assert_eq!(clamped.query_memory_max_bytes(), 750, "clamped to the pool");
        let off = memory::MemoryGovernor::new(1000).with_query_memory_max_bytes(0);
        assert_eq!(off.query_memory_max_bytes(), 0);
        assert!(off.query_memory_pool().is_none());
        assert!(Arc::new(off).query_budget().is_none());
        assert!(Arc::new(memory::MemoryGovernor::new(0))
            .query_budget()
            .is_none());
    }

    /// Plan item 34: the serving route must be observable at the server
    /// surface, or total loss of native serving passes every parity check.
    #[tokio::test]
    async fn metrics_expose_the_search_route_counters() {
        let app = fixture(None).await;
        let response = app
            .oneshot(
                Request::builder()
                    .method("GET")
                    .uri("/v0/metrics")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let bytes = to_bytes(response.into_body(), usize::MAX).await.unwrap();
        let text = String::from_utf8(bytes.to_vec()).unwrap();
        for series in [
            "namidb_search_route_total{kind=\"text\",route=\"native\"}",
            "namidb_search_route_total{kind=\"text\",route=\"fallback\"}",
            "namidb_search_route_total{kind=\"vector\",route=\"native\"}",
            "namidb_search_route_total{kind=\"vector\",route=\"fallback\"}",
            "namidb_search_indexes{kind=\"vector\",state=\"online\"}",
            "namidb_search_indexes{kind=\"vector\",state=\"building\"}",
            "namidb_search_indexes{kind=\"text\",state=\"online\"}",
            "namidb_search_indexes{kind=\"text\",state=\"building\"}",
            "namidb_search_index_builds_in_flight ",
        ] {
            assert!(
                text.contains(series),
                "/metrics must export `{series}`; got:\n{text}"
            );
        }
    }

    #[test]
    fn allocator_trim_is_reserved_for_flushes_that_wrote_an_sst() {
        assert!(!flush_needs_allocator_trim(0));
        assert!(flush_needs_allocator_trim(1));
        assert!(flush_needs_allocator_trim(2));
    }

    #[test]
    fn http_headroom_uses_exact_lengths_and_real_limit_for_unknown_streams() {
        let exact = Request::builder()
            .uri("/v0/cypher")
            .header(axum::http::header::CONTENT_LENGTH, "123")
            .body(Body::empty())
            .unwrap();
        assert_eq!(
            http_cypher_wire_bytes(&exact, DEFAULT_HTTP_CYPHER_BODY_LIMIT_BYTES),
            Ok(123)
        );

        let hinted = Request::builder()
            .uri("/v0/cypher")
            .body(Body::from("small"))
            .unwrap();
        assert_eq!(
            http_cypher_wire_bytes(&hinted, DEFAULT_HTTP_CYPHER_BODY_LIMIT_BYTES),
            Ok(5)
        );

        let unknown = Request::builder()
            .uri("/v0/cypher")
            .body(Body::from_stream(futures::stream::once(async {
                Ok::<_, std::convert::Infallible>(bytes::Bytes::from_static(b"{}"))
            })))
            .unwrap();
        assert_eq!(
            http_cypher_wire_bytes(&unknown, DEFAULT_HTTP_CYPHER_BODY_LIMIT_BYTES),
            Ok(DEFAULT_HTTP_CYPHER_BODY_LIMIT_BYTES),
            "chunked/unknown bodies reserve the exact extractor ceiling instead of bypassing it"
        );

        let oversized = Request::builder()
            .uri("/v0/cypher")
            .header(
                axum::http::header::CONTENT_LENGTH,
                (DEFAULT_HTTP_CYPHER_BODY_LIMIT_BYTES + 1).to_string(),
            )
            .body(Body::empty())
            .unwrap();
        assert_eq!(
            http_cypher_wire_bytes(&oversized, DEFAULT_HTTP_CYPHER_BODY_LIMIT_BYTES),
            Err(HttpBodyAdmissionError::TooLarge {
                observed: DEFAULT_HTTP_CYPHER_BODY_LIMIT_BYTES as u64 + 1
            })
        );

        let malformed = Request::builder()
            .uri("/v0/cypher")
            .header(axum::http::header::CONTENT_LENGTH, "not-a-number")
            .body(Body::empty())
            .unwrap();
        assert_eq!(
            http_cypher_wire_bytes(&malformed, DEFAULT_HTTP_CYPHER_BODY_LIMIT_BYTES),
            Err(HttpBodyAdmissionError::InvalidContentLength)
        );
        assert_eq!(
            estimated_http_request_memory_bytes(10),
            HTTP_MEMORY_BASE_BYTES + 10 * HTTP_MEMORY_BYTES_PER_WIRE_BYTE
        );
        assert_eq!(
            estimated_http_request_memory_bytes(usize::MAX),
            usize::MAX,
            "projection must saturate instead of wrapping below the memory rail"
        );
    }

    #[tokio::test]
    async fn http_headroom_guard_lives_through_handler_and_is_released() {
        let (store, paths) = namidb_storage::parse_uri("memory://http-headroom-raii").unwrap();
        let writer = WriterSession::open(store, paths).await.unwrap();
        let governor = Arc::new(memory::MemoryGovernor::new(usize::MAX));
        let state = AppState::new(writer, None, "http-headroom-raii".into())
            .with_memory_governor(Arc::clone(&governor));
        let app = build_router(state);
        let body = serde_json::to_vec(&serde_json::json!({
            "query": "RETURN 1 AS value"
        }))
        .unwrap();
        let response = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v0/cypher")
                    .header("content-type", "application/json")
                    .header(axum::http::header::CONTENT_LENGTH, body.len().to_string())
                    .body(Body::from(body))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(
            governor.reserved_headroom_bytes(),
            0,
            "the middleware's RAII reservation must release after the full response is built"
        );
    }

    #[tokio::test]
    async fn http_oversized_content_length_is_413_before_json_decode() {
        let app = fixture(None).await;
        let response = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v0/cypher")
                    .header("content-type", "application/json")
                    .header(
                        axum::http::header::CONTENT_LENGTH,
                        (DEFAULT_HTTP_CYPHER_BODY_LIMIT_BYTES + 1).to_string(),
                    )
                    .body(Body::from("{}"))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::PAYLOAD_TOO_LARGE);
    }

    #[test]
    fn http_body_limit_fits_the_memory_limit() {
        const MIB: usize = 1024 * 1024;
        let default = DEFAULT_HTTP_CYPHER_BODY_LIMIT_BYTES;
        // No limit, or a large one: the configured value stands.
        assert_eq!(http_body_limit_within(default, 0), default);
        assert_eq!(http_body_limit_within(default, 8192 * MIB), default);
        // A 1 GiB container (90% ceiling): one maximum-size request reserves
        // at most a quarter of it.
        let max = 1024 * MIB * 9 / 10;
        let limit = http_body_limit_within(default, max);
        assert!(limit < default && limit > 8 * MIB, "{limit}");
        assert!(estimated_http_request_memory_bytes(limit) <= max / 4);
        // Never below the limit earlier releases had, and never raised.
        assert_eq!(
            http_body_limit_within(default, 64 * MIB),
            LEGACY_HTTP_CYPHER_BODY_LIMIT_BYTES
        );
        assert_eq!(http_body_limit_within(MIB, 8192 * MIB), MIB);
    }

    /// A small chunked request (no `Content-Length`) reserves 16x the body
    /// limit. Under a modest memory limit the raw 16 MiB default refuses every
    /// one of them; the limit derived from the memory limit admits them.
    #[tokio::test]
    async fn chunked_requests_are_admitted_under_a_modest_memory_limit() {
        // The ceiling is the process's resident memory plus a margin: other
        // tests of this binary move it while they run.
        if !crate::test_process::run_in_own_process(
            module_path!(),
            "chunked_requests_are_admitted_under_a_modest_memory_limit",
        ) {
            return;
        }
        async fn chunked_status(limit: usize, governor: Arc<memory::MemoryGovernor>) -> StatusCode {
            let (store, paths) = namidb_storage::parse_uri("memory://chunked-admission").unwrap();
            let writer = WriterSession::open(store, paths).await.unwrap();
            let state = AppState::new(writer, None, "chunked-admission".into())
                .with_memory_governor(governor)
                .with_http_body_limit(limit);
            build_router(state)
                .oneshot(
                    Request::builder()
                        .method("POST")
                        .uri("/v0/cypher")
                        .header("content-type", "application/json")
                        .body(Body::from_stream(futures::stream::once(async {
                            Ok::<_, std::convert::Infallible>(bytes::Bytes::from_static(
                                br#"{"query":"RETURN 1 AS n"}"#,
                            ))
                        })))
                        .unwrap(),
                )
                .await
                .unwrap()
                .status()
        }
        let Some(resident) = memory::MemoryGovernor::new(0).sample() else {
            return; // no RSS source on this platform: admission is a no-op
        };
        // Room for well over the 2 MiB-era reservation, not for 256 MiB.
        let max = resident + 192 * 1024 * 1024;
        let governor = || Arc::new(memory::MemoryGovernor::new(max));
        assert_eq!(
            chunked_status(DEFAULT_HTTP_CYPHER_BODY_LIMIT_BYTES, governor()).await,
            StatusCode::SERVICE_UNAVAILABLE,
            "the raw default reserves 256 MiB for any chunked request"
        );
        assert_eq!(
            chunked_status(
                http_body_limit_within(DEFAULT_HTTP_CYPHER_BODY_LIMIT_BYTES, max),
                governor()
            )
            .await,
            StatusCode::OK
        );
    }

    #[test]
    fn memtable_thresholds_fit_the_memory_limit() {
        const MIB: usize = 1024 * 1024;
        // No limit, or a large one: the configured values stand.
        assert_eq!(
            memtable_thresholds_within(64 * MIB, 256 * MIB, 0),
            (64 * MIB, 256 * MIB)
        );
        assert_eq!(
            memtable_thresholds_within(64 * MIB, 256 * MIB, 8192 * MIB),
            (64 * MIB, 256 * MIB)
        );
        // A 1 GiB container (90% ceiling): flush at 1/16, stall at 1/8.
        let max = 1024 * MIB * 9 / 10;
        assert_eq!(
            memtable_thresholds_within(64 * MIB, 256 * MIB, max),
            ((64 * MIB).min(max / 16), max / 8)
        );
        // Disabled stays disabled.
        assert_eq!(memtable_thresholds_within(0, 0, max), (0, 0));
    }

    /// 3.7: a flush starts at the latest at half of the hard bound.
    #[test]
    fn memtable_flush_trigger_is_at_most_half_the_hard_bound() {
        const MIB: usize = 1024 * 1024;
        // Defaults: the byte trigger is already earlier than half the bound.
        assert_eq!(memtable_flush_trigger(64 * MIB, 256 * MIB, true), 64 * MIB);
        // Trigger off or set above the stall threshold: half the hard bound.
        assert_eq!(memtable_flush_trigger(0, 256 * MIB, true), 256 * MIB);
        assert_eq!(
            memtable_flush_trigger(1024 * MIB, 256 * MIB, true),
            256 * MIB
        );
        // No hard bound: only the byte trigger.
        assert_eq!(memtable_flush_trigger(64 * MIB, 0, true), 64 * MIB);
        assert_eq!(memtable_flush_trigger(0, 0, true), 0);
        // The switch off restores 3.6.
        assert_eq!(memtable_flush_trigger(0, 256 * MIB, false), 0);
        assert_eq!(
            memtable_flush_trigger(1024 * MIB, 256 * MIB, false),
            1024 * MIB
        );
    }

    /// 150 rows of 1024-dimension embeddings: about 3 MiB of JSON.
    fn embedding_batch_body() -> serde_json::Value {
        let rows: Vec<serde_json::Value> = (0..150)
            .map(|i| {
                let embedding: Vec<f64> = (0..1024)
                    .map(|d| ((i * 1024 + d) as f64 * 0.000_123_456_7).sin())
                    .collect();
                serde_json::json!({ "id": format!("v{i}"), "embedding": embedding })
            })
            .collect();
        serde_json::json!({
            "query": "UNWIND $rows AS r CREATE (:Emb {id: r.id, embedding: r.embedding})",
            "params": { "rows": rows },
        })
    }

    #[tokio::test]
    async fn http_accepts_a_150_embedding_batch_by_default() {
        let body = embedding_batch_body();
        assert!(serde_json::to_vec(&body).unwrap().len() > 2 * 1024 * 1024);
        let app = fixture(None).await;
        let (status, text) = post_json(&app, "/v0/cypher", body).await;
        assert_eq!(status, StatusCode::OK, "{text}");
        let (status, text) = post_json(
            &app,
            "/v0/cypher",
            serde_json::json!({ "query": "MATCH (e:Emb) RETURN count(e) AS n" }),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{text}");
        assert!(text.contains("150"), "{text}");
    }

    #[tokio::test]
    async fn http_body_limit_is_configurable() {
        let (store, paths) = namidb_storage::parse_uri("memory://body-limit").unwrap();
        let writer = WriterSession::open(store, paths).await.unwrap();
        let state =
            AppState::new(writer, None, "body-limit".into()).with_http_body_limit(1024 * 1024);
        let app = build_router(state);
        let (status, text) = post_json(&app, "/v0/cypher", embedding_batch_body()).await;
        assert_eq!(status, StatusCode::PAYLOAD_TOO_LARGE, "{text}");
        assert!(text.contains("NAMIDB_HTTP_MAX_BODY_BYTES"), "{text}");
    }

    /// A deadline that fired inside a storage read is a 504 timeout with the
    /// timeout taxonomy, never a 500 with a transient (auto-retried) code.
    #[test]
    fn a_storage_deadline_is_an_http_504_timeout() {
        for error in [
            namidb_query::exec::ExecError::Timeout,
            namidb_query::exec::ExecError::Storage(namidb_storage::Error::Timeout),
        ] {
            assert_eq!(
                exec_error_classification(&error),
                (StatusCode::GATEWAY_TIMEOUT, Some("timeout")),
                "{error:?}"
            );
            assert_eq!(
                exec_error_taxonomy(&error),
                ("Neo.ClientError.Transaction.TransactionTimedOut", "57014"),
                "{error:?}"
            );
        }
    }

    /// 3.8: a configuration problem, not load: 500, not retryable (3.7:
    /// a retryable 503).
    #[test]
    fn search_index_capacity_is_a_non_retryable_http_500() {
        let error = namidb_query::exec::ExecError::Storage(namidb_storage::Error::CacheCapacity {
            index_kind: "vector",
            path: "tenants/test/sst/search.vg".into(),
            required_bytes: 8_000,
            capacity_bytes: 4_000,
        });
        assert_eq!(
            exec_error_classification(&error),
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                Some("search_index_cache_capacity")
            )
        );
    }

    /// 3.8: one search needs more than the whole pool: 413, not
    /// retryable (3.7: a retryable 503).
    #[test]
    fn search_workspace_capacity_is_a_non_retryable_http_413() {
        let error =
            namidb_query::exec::ExecError::Storage(namidb_storage::Error::QueryWorkspaceExceeded {
                operation: "exact full-text fallback",
                required_bytes: 512 * 1024 * 1024,
                capacity_bytes: 256 * 1024 * 1024,
            });
        assert_eq!(
            exec_error_classification(&error),
            (
                StatusCode::PAYLOAD_TOO_LARGE,
                Some("search_workspace_capacity")
            )
        );
    }

    #[test]
    fn search_result_and_document_limits_are_http_413() {
        let result = namidb_query::exec::ExecError::Storage(
            namidb_storage::Error::SearchResultLimitExceeded {
                index_kind: "full-text",
                estimated_bytes: 80 * 1024 * 1024,
                limit_bytes: 64 * 1024 * 1024,
            },
        );
        assert_eq!(
            exec_error_classification(&result),
            (StatusCode::PAYLOAD_TOO_LARGE, Some("search_result_limit"))
        );

        let document = namidb_query::exec::ExecError::Storage(
            namidb_storage::Error::SearchDocumentLimitExceeded {
                operation: "exact full-text fallback",
                document_bytes: 2 * 1024 * 1024,
                limit_bytes: 1024 * 1024,
            },
        );
        assert_eq!(
            exec_error_classification(&document),
            (StatusCode::PAYLOAD_TOO_LARGE, Some("search_document_limit"))
        );
    }

    #[tokio::test]
    async fn search_limit_response_exposes_stable_machine_code() {
        let error = namidb_query::exec::ExecError::Storage(
            namidb_storage::Error::SearchDocumentLimitExceeded {
                operation: "exact full-text fallback",
                document_bytes: 2 * 1024 * 1024,
                limit_bytes: 1024 * 1024,
            },
        );
        let response = exec_failure_response("query failed", &error);
        assert_eq!(response.status(), StatusCode::PAYLOAD_TOO_LARGE);
        let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
        let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(json["code"], "search_document_limit");
        assert!(json["error"]
            .as_str()
            .is_some_and(|message| message.contains("NAMIDB_BM25_MAX_DOCUMENT_BYTES")));
    }

    /// 3.6.1: a pair already at `NAMIDB_PARALLEL_EDGES_MAX_PER_PAIR` (4096
    /// by default) answered an unclassified 500 with a transient taxonomy,
    /// so drivers retried a statement that can only fail again. It is now a
    /// 409 `relationship_limit` client error; nothing of the statement is
    /// applied and the writer keeps serving.
    #[tokio::test]
    async fn a_relationship_limit_is_a_409_with_its_own_code() {
        let app = fixture(None).await;
        let cypher = |query: &str| serde_json::json!({ "query": query });
        let (status, text) = post_json(
            &app,
            "/v0/cypher",
            cypher("CREATE (:A {k: 1}), (:B {k: 1})"),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{text}");
        let (status, text) = post_json(
            &app,
            "/v0/cypher",
            cypher("MATCH (a:A), (b:B) UNWIND range(1, 4097) AS i CREATE (a)-[:R]->(b)"),
        )
        .await;
        assert_eq!(status, StatusCode::CONFLICT, "{text}");
        let json: serde_json::Value = serde_json::from_str(&text).unwrap();
        assert_eq!(json["code"], "relationship_limit", "{text}");
        assert_eq!(
            json["neo4j_code"], "Neo.ClientError.Statement.ResourceLimitExceeded",
            "{text}"
        );
        assert!(
            json["error"]
                .as_str()
                .is_some_and(|m| m.contains("NAMIDB_PARALLEL_EDGES_MAX_PER_PAIR")),
            "{text}"
        );
        let (status, text) = post_json(
            &app,
            "/v0/cypher",
            cypher("MATCH (:A)-[r:R]->(:B) RETURN count(r) AS n"),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{text}");
        let json: serde_json::Value = serde_json::from_str(&text).unwrap();
        assert_eq!(
            json["rows"][0]["n"], 0,
            "nothing of the statement applied: {text}"
        );
        let (status, text) = post_json(
            &app,
            "/v0/cypher",
            cypher("MATCH (a:A), (b:B) CREATE (a)-[:R]->(b)"),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "the writer keeps serving: {text}");

        let error =
            namidb_query::exec::ExecError::Storage(namidb_storage::Error::RelationshipLimit {
                cap: 4096,
                rel_type: "R".into(),
            });
        assert!(matches!(
            crate::bolt::map_exec_err_ref(&error),
            namidb_bolt::BackendError::ResourceLimit(_)
        ));
    }

    /// NDB-03: resource exhaustion carries its own taxonomy — a client must
    /// be able to tell "too expensive" from "malformed" without string
    /// matching, on both the `code` and the Neo4j/GQL-shaped fields.
    /// Deleting a connected node without DETACH is the CALLER's statement
    /// being wrong, so it must classify as a client error.
    ///
    /// It was raised as `ExecError::Runtime`, which falls to the unclassified
    /// arm: HTTP 500 + `Neo.DatabaseError`. Drivers and retry middleware read
    /// that as a transient server fault and retry a permanently-failing
    /// statement, and it counts against server error budgets. Neo4j returns
    /// `Neo.ClientError.Schema.ConstraintValidationFailed` for exactly this
    /// case, which is what `ExecError::Constraint` already maps to.
    #[tokio::test]
    async fn delete_with_relationships_is_a_client_error_not_a_server_fault() {
        let response = exec_failure_response(
            "write execution failed",
            &namidb_query::exec::ExecError::Constraint(
                "cannot DELETE a node that still has relationships (found REL); \
                 use DETACH DELETE to remove the node and its relationships"
                    .into(),
            ),
        );
        assert_eq!(
            response.status(),
            StatusCode::CONFLICT,
            "a caller mistake must not be reported as 5xx"
        );
        let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
        let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(json["code"], "constraint");
        assert_eq!(
            json["neo4j_code"],
            "Neo.ClientError.Schema.ConstraintValidationFailed"
        );
        assert_eq!(json["gql_status"], "23000");
        // The remedy must survive into the wire message.
        assert!(
            json["error"].as_str().unwrap().contains("DETACH DELETE"),
            "the error must still name the fix: {}",
            json["error"]
        );
    }

    #[tokio::test]
    async fn timeout_response_exposes_taxonomy_fields() {
        let response = exec_failure_response(
            "read execution failed",
            &namidb_query::exec::ExecError::Timeout,
        );
        assert_eq!(response.status(), StatusCode::GATEWAY_TIMEOUT);
        let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
        let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(json["code"], "timeout");
        assert_eq!(
            json["neo4j_code"],
            "Neo.ClientError.Transaction.TransactionTimedOut"
        );
        assert_eq!(json["gql_status"], "57014");

        let response = exec_failure_response(
            "read execution failed",
            &namidb_query::exec::ExecError::RowCap(1_000_000),
        );
        assert_eq!(response.status(), StatusCode::PAYLOAD_TOO_LARGE);
        let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
        let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(json["code"], "row_cap");
        assert_eq!(
            json["neo4j_code"],
            "Neo.ClientError.Statement.ResourceLimitExceeded"
        );
        assert_eq!(json["gql_status"], "54000");
    }

    /// NDB-03: a runtime evaluation error is the caller's program being
    /// wrong — a 400 with the argument-error taxonomy, not a bare 500.
    #[tokio::test]
    async fn division_by_zero_is_a_client_error_with_taxonomy() {
        let app = fixture(None).await;
        let response = post_cypher(&app, None, "RETURN 1/0 AS x").await;
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
        let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(json["code"], "eval_error");
        assert_eq!(
            json["neo4j_code"],
            "Neo.ClientError.Statement.ArgumentError"
        );
        assert_eq!(json["gql_status"], "22000");
    }

    /// NDB-03: parse errors carry the syntax taxonomy in the HTTP body.
    #[tokio::test]
    async fn parse_error_carries_syntax_taxonomy() {
        let app = fixture(None).await;
        let response = post_cypher(&app, None, "MATCH (").await;
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
        let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(json["code"], "parse_error");
        assert_eq!(json["neo4j_code"], "Neo.ClientError.Statement.SyntaxError");
        assert_eq!(json["gql_status"], "42001");
    }

    /// The `columns` array is the positional contract: clients zip it with
    /// row data, Bolt drivers index records by it, and Arrow/pandas carry it
    /// into a dataframe. It used to be read off a row's `BTreeMap`, so it came
    /// back sorted by name — `RETURN 3 AS c, 1 AS a, 2 AS b` reported
    /// `[a, b, c]` and every positional reader silently took the wrong column.
    #[tokio::test]
    async fn result_columns_follow_the_return_clause() {
        let app = fixture(None).await;

        for (query, expected) in [
            ("RETURN 3 AS c, 1 AS a, 2 AS b", vec!["c", "a", "b"]),
            ("RETURN 1 AS zeta, 2 AS alpha", vec!["zeta", "alpha"]),
            // Unaliased expressions take their generated names, still in
            // clause order.
            ("RETURN 2, 1", vec!["2", "1"]),
        ] {
            let resp = post_cypher(&app, None, query).await;
            assert_eq!(resp.status(), StatusCode::OK, "query: {query}");
            let body = body_json(resp).await;
            let columns: Vec<String> = body["columns"]
                .as_array()
                .expect("columns array")
                .iter()
                .map(|c| c.as_str().unwrap().to_string())
                .collect();
            assert_eq!(columns, expected, "column order for: {query}");
        }
    }

    /// Ordering and limiting sit above the projection, so the clause order has
    /// to survive them — this is the shape a reporting query actually takes.
    #[tokio::test]
    async fn result_columns_survive_order_by_and_limit() {
        let app = fixture(None).await;
        let resp = post_cypher(
            &app,
            None,
            "UNWIND [3, 1, 2] AS n RETURN n AS zulu, n * 2 AS alpha ORDER BY zulu DESC LIMIT 2",
        )
        .await;
        assert_eq!(resp.status(), StatusCode::OK);
        let body = body_json(resp).await;
        let columns: Vec<String> = body["columns"]
            .as_array()
            .unwrap()
            .iter()
            .map(|c| c.as_str().unwrap().to_string())
            .collect();
        assert_eq!(columns, vec!["zulu".to_string(), "alpha".to_string()]);
        // And the ordering itself still applies.
        let first = &body["rows"][0];
        assert_eq!(first["zulu"], 3);
        assert_eq!(first["alpha"], 6);
    }

    /// Router for namespace `ns` whose auth is loaded from `tokens_json` (the
    /// real `--auth-tokens-file` path), exercising per-token roles.
    async fn fixture_with_tokens(ns: &str, tokens_json: &str) -> Router {
        let path = std::env::temp_dir().join(format!("namidb-test-tokens-{ns}.json"));
        std::fs::write(&path, tokens_json).unwrap();
        let auth = crate::auth::AuthConfig::load_file(&path).unwrap();
        std::fs::remove_file(&path).ok();
        let (store, paths) = namidb_storage::parse_uri(&format!("memory://{ns}")).unwrap();
        let writer = WriterSession::open(store, paths).await.unwrap();
        let state = AppState::new(writer, None, ns.into()).with_auth(Arc::new(auth));
        build_router(state)
    }

    /// POST a Cypher query with an optional bearer token; return the response.
    async fn post_cypher(app: &Router, token: Option<&str>, query: &str) -> Response {
        let mut builder = Request::builder()
            .method("POST")
            .uri("/v0/cypher")
            .header("content-type", "application/json");
        if let Some(t) = token {
            builder = builder.header("authorization", format!("Bearer {t}"));
        }
        app.clone()
            .oneshot(
                builder
                    .body(Body::from(
                        serde_json::to_vec(&serde_json::json!({ "query": query })).unwrap(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap()
    }

    // A hook that denies every request — proves the dispatcher honours a deny
    // decision, including for READS (which the allows_write gate cannot block).
    struct DenyAllAuthz;
    #[async_trait::async_trait]
    impl crate::authz::AuthzHook for DenyAllAuthz {
        async fn check(
            &self,
            _p: &Principal,
            _namespace: &str,
            _plan: &namidb_query::LogicalPlan,
        ) -> Result<(), crate::authz::Denied> {
            Err(crate::authz::Denied::new("denied by test policy"))
        }
    }

    #[tokio::test]
    async fn authz_hook_can_deny_reads() {
        // Open mode (no token) + a deny-all hook: a plain read is rejected 403,
        // proving the hook runs and can deny what the role gate would allow.
        let (store, paths) = namidb_storage::parse_uri("memory://authz-deny").unwrap();
        let writer = WriterSession::open(store, paths).await.unwrap();
        let state = AppState::new(writer, None, "test".into()).with_authz(Arc::new(DenyAllAuthz));
        let app = build_router(state);

        let resp = post_cypher(&app, None, "MATCH (n) RETURN n").await;
        assert_eq!(resp.status(), StatusCode::FORBIDDEN);
        let body: serde_json::Value =
            serde_json::from_slice(&to_bytes(resp.into_body(), 4096).await.unwrap()).unwrap();
        assert!(body["error"]
            .as_str()
            .unwrap()
            .contains("denied by test policy"));
    }

    #[tokio::test]
    async fn default_authz_is_allow_all() {
        // The default NoOpAuthz must not change behavior: a read still succeeds.
        let app = fixture(None).await;
        let resp = post_cypher(&app, None, "MATCH (n) RETURN n").await;
        assert_eq!(resp.status(), StatusCode::OK);
    }

    #[tokio::test]
    async fn memory_admission_rejects_before_json_but_keeps_admin_flush_available() {
        let (store, paths) = namidb_storage::parse_uri("memory://memory-pre-extractor").unwrap();
        let mut writer = WriterSession::open(store, paths).await.unwrap();
        writer
            .upsert_node(
                "Pressure",
                namidb_core::id::NodeId::new(),
                &namidb_storage::NodeWriteRecord {
                    properties: std::collections::BTreeMap::new(),
                    schema_version: 1,
                    ..Default::default()
                },
            )
            .unwrap();
        writer.commit_batch().await.unwrap();
        assert!(writer.memtable_bytes() > 0);
        let before_version = writer.manifest_version();
        // One byte is deliberately below the resident set of this test
        // process, making the real sampler deterministic without a mock-only
        // admission path.
        let governor = Arc::new(memory::MemoryGovernor::new(1));
        let state = AppState::new(writer, None, "memory-test".into())
            .with_memory_governor(Arc::clone(&governor));
        let app = build_router(state.clone());
        // 3.8: a statement running, so the guard refuses (with nothing
        // running it would admit one statement at a time).
        let _running = state.metrics.queries().register(
            metrics::Protocol::Http,
            "memory-test",
            "MATCH (n) RETURN n",
        );

        // Malformed JSON would be a 400 if the handler's Json extractor ran.
        let malformed = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v0/cypher")
                    .header("content-type", "application/json")
                    .body(Body::from("{"))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(malformed.status(), StatusCode::SERVICE_UNAVAILABLE);

        // Admin flush is the authenticated escape hatch: it bypasses new-work
        // admission and drains the already-committed memtable.
        let flush = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v0/admin/flush")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(flush.status(), StatusCode::OK);
        assert!(state.snapshot.manifest_version() > before_version);
        assert_eq!(
            state
                .memtable_bytes_gauge
                .load(std::sync::atomic::Ordering::Relaxed),
            0
        );
        assert_eq!(
            governor.rejected_queries(),
            1,
            "watchdog/admin maintenance must not be counted as rejected queries"
        );
    }

    /// Idle admission (3.8): a request whose body has not arrived must not
    /// keep the idle grant from every other request. The engine is over its
    /// ceiling with nothing running; one client sends its headers and holds
    /// its body; a `RETURN 1` from another client is still admitted. Before
    /// the fix the first request took the grant before its body was read and
    /// held it until the body came: `RETURN 1` got 503 while `/v0/health`
    /// answered 200.
    #[tokio::test]
    async fn a_request_waiting_for_its_body_does_not_hold_the_idle_grant() {
        let (store, paths) = namidb_storage::parse_uri("memory://idle-grant-slow-body").unwrap();
        let writer = WriterSession::open(store, paths).await.unwrap();
        // The memory sampled is twice the ceiling: the engine is over its
        // ceiling for the whole test, with nothing running.
        fn over() -> Option<usize> {
            Some(2 << 30)
        }
        let governor = Arc::new(
            memory::MemoryGovernor::new(1 << 30)
                .with_resident_sampler(over)
                .without_running_probe(),
        );
        let state = AppState::new(writer, None, "idle-grant-slow-body".into())
            .with_memory_governor(Arc::clone(&governor));
        let app = build_router(state.clone());
        let slow = tokio::spawn({
            let app = app.clone();
            async move {
                app.oneshot(
                    Request::builder()
                        .method("POST")
                        .uri("/v0/cypher")
                        .header("content-type", "application/json")
                        .header("content-length", "40")
                        .body(Body::from_stream(futures::stream::pending::<
                            Result<bytes::Bytes, std::io::Error>,
                        >()))
                        .unwrap(),
                )
                .await
            }
        });
        // Let the slow request pass its admission and start on its body.
        tokio::time::sleep(std::time::Duration::from_millis(200)).await;
        assert!(!slow.is_finished(), "the slow request waits for its body");
        let _ = governor.sample();
        assert!(governor.over_limit(), "the engine is over its ceiling");
        let quick = post_cypher(&app, None, "RETURN 1 AS one").await;
        let quick_status = quick.status();
        let quick_body = to_bytes(quick.into_body(), 4096).await.unwrap();
        let health = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/v0/health")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        let health_status = health.status();
        let still_waiting = !slow.is_finished();
        let slow_answer = if still_waiting {
            slow.abort();
            String::new()
        } else {
            match slow.await {
                Ok(Ok(response)) => {
                    let status = response.status();
                    let body = to_bytes(response.into_body(), 4096)
                        .await
                        .unwrap_or_default();
                    format!("{status} {}", String::from_utf8_lossy(&body))
                }
                other => format!("{other:?}"),
            }
        };
        assert_eq!(
            quick_status,
            StatusCode::OK,
            "a request still reading its body kept the idle grant: {}",
            String::from_utf8_lossy(&quick_body)
        );
        assert_eq!(
            governor.idle_grants(),
            1,
            "only the statement that ran took the grant"
        );
        assert_eq!(health_status, StatusCode::OK, "nothing is running");
        assert!(
            still_waiting,
            "the slow request was answered before its body came: {slow_answer}"
        );
    }

    /// Why the admission tests above turn the running probe off: with a
    /// sampler that keeps the process over its ceiling, a statement admitted
    /// by the idle grant is stopped by the running probe once it runs past
    /// the probe's 10 ms interval. A quick `RETURN 1` kept that long by a
    /// loaded host failed that way (1 in 61 suite runs); here a statement
    /// that always runs longer shows it deterministically, and that
    /// `without_running_probe` leaves only admission to the sampler.
    #[tokio::test]
    async fn the_running_probe_stops_an_idle_grant_statement_unless_turned_off() {
        fn over() -> Option<usize> {
            Some(2 << 30)
        }
        const LONG: &str = "UNWIND range(1, 3000000) AS x RETURN count(x) AS c";
        for probe in [true, false] {
            let label = format!("idle-running-probe-{probe}");
            let (store, paths) = namidb_storage::parse_uri(&format!("memory://{label}")).unwrap();
            let writer = WriterSession::open(store, paths).await.unwrap();
            let mut governor = memory::MemoryGovernor::new(1 << 30).with_resident_sampler(over);
            if !probe {
                governor = governor.without_running_probe();
            }
            let governor = Arc::new(governor);
            let state = AppState::new(writer, None, label)
                .with_memory_governor(Arc::clone(&governor))
                .with_query_timeout(std::time::Duration::from_secs(60));
            let app = build_router(state);
            let response = post_cypher(&app, None, LONG).await;
            let status = response.status();
            let body = to_bytes(response.into_body(), 1 << 20).await.unwrap();
            let body = String::from_utf8_lossy(&body);
            assert_eq!(
                governor.idle_grants(),
                1,
                "admitted by the idle grant: {body}"
            );
            if probe {
                assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE, "{body}");
                assert!(body.contains("while the query was running"), "{body}");
            } else {
                assert_eq!(status, StatusCode::OK, "{body}");
                assert!(body.contains("3000000"), "{body}");
            }
        }
    }

    /// The slow-body case of the idle grant with bodies the read-ahead
    /// allowance does not cover: `slow_requests` requests (with
    /// `content_length`, or chunked when `None`) send nothing of their body,
    /// then a quick `RETURN 1` and the health probe are asked.
    async fn idle_grant_with_slow_requests(
        label: &str,
        slow_requests: usize,
        content_length: Option<&str>,
    ) -> (StatusCode, String, StatusCode, u64) {
        let (store, paths) = namidb_storage::parse_uri(&format!("memory://{label}")).unwrap();
        let writer = WriterSession::open(store, paths).await.unwrap();
        fn over() -> Option<usize> {
            Some(2 << 30)
        }
        // Over the ceiling at every sample: what is tested is admission (the
        // quick statement takes the idle grant while the slow requests
        // wait for their bodies). Without the running probe, an admitted
        // statement that a loaded host keeps past the probe's 10 ms
        // interval is not stopped by the same fixed sample (it failed once
        // in 61 suite runs that way: 503 'while the query was running').
        let governor = Arc::new(
            memory::MemoryGovernor::new(1 << 30)
                .with_resident_sampler(over)
                .without_running_probe(),
        );
        let state =
            AppState::new(writer, None, label.into()).with_memory_governor(Arc::clone(&governor));
        let app = build_router(state.clone());
        let mut slow = Vec::new();
        for _ in 0..slow_requests {
            let app = app.clone();
            let content_length = content_length.map(str::to_owned);
            slow.push(tokio::spawn(async move {
                let mut builder = Request::builder()
                    .method("POST")
                    .uri("/v0/cypher")
                    .header("content-type", "application/json");
                if let Some(length) = content_length {
                    builder = builder.header("content-length", length);
                }
                app.oneshot(
                    builder
                        .body(Body::from_stream(futures::stream::pending::<
                            Result<bytes::Bytes, std::io::Error>,
                        >()))
                        .unwrap(),
                )
                .await
            }));
            let gap = if slow_requests > 8 { 2 } else { 100 };
            tokio::time::sleep(std::time::Duration::from_millis(gap)).await;
        }
        tokio::time::sleep(std::time::Duration::from_millis(200)).await;
        let quick = post_cypher(&app, None, "RETURN 1 AS one").await;
        let quick_status = quick.status();
        let quick_body = to_bytes(quick.into_body(), 4096).await.unwrap();
        let health = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/v0/health")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        for task in slow {
            task.abort();
        }
        (
            quick_status,
            String::from_utf8_lossy(&quick_body).into_owned(),
            health.status(),
            governor.idle_grants(),
        )
    }

    /// A chunked request (no Content-Length) is sized at the body limit
    /// (16 MiB by default), over the 4 MiB read-ahead allowance: it must not
    /// take the idle grant before its body, or one slow chunked client
    /// would hold every other statement off while health says 200.
    #[tokio::test]
    async fn a_slow_chunked_request_does_not_hold_the_idle_grant() {
        let (status, body, health, grants) =
            idle_grant_with_slow_requests("idle-slow-chunked", 1, None).await;
        assert_eq!(
            (status, health),
            (StatusCode::OK, StatusCode::OK),
            "RETURN 1 refused while health said {health} (grants {grants}): {body}"
        );
    }

    /// The read-ahead allowance is shared (4 MiB in all): two slow clients
    /// of 2,000,000 bytes each spend most of it; the third must wait for
    /// room instead of taking the idle grant before its body.
    #[tokio::test]
    async fn three_slow_requests_do_not_hold_the_idle_grant() {
        let (status, body, health, grants) =
            idle_grant_with_slow_requests("idle-slow-three", 3, Some("2000000")).await;
        assert_eq!(
            (status, health),
            (StatusCode::OK, StatusCode::OK),
            "RETURN 1 refused while health said {health} (grants {grants}): {body}"
        );
    }

    /// Control: two slow clients fit the allowance; RETURN 1 is answered.
    #[tokio::test]
    async fn two_slow_requests_do_not_hold_the_idle_grant() {
        let (status, body, health, grants) =
            idle_grant_with_slow_requests("idle-slow-two", 2, Some("2000000")).await;
        assert_eq!(
            (status, health),
            (StatusCode::OK, StatusCode::OK),
            "RETURN 1 refused while health said {health} (grants {grants}): {body}"
        );
    }

    /// Four slow clients declaring 1 MiB each declare the whole 4 MiB
    /// read-ahead; it counts bytes as they arrive, so a short statement
    /// is still answered (it waited out its admission and was refused 503
    /// while health said 200 when the declared size was counted).
    #[tokio::test]
    async fn four_slow_requests_declaring_a_mebibyte_do_not_hold_the_idle_grant() {
        let (status, body, health, grants) =
            idle_grant_with_slow_requests("idle-slow-four-mib", 4, Some("1048576")).await;
        assert_eq!(
            (status, health),
            (StatusCode::OK, StatusCode::OK),
            "RETURN 1 refused while health said {health} (grants {grants}): {body}"
        );
    }

    /// Five slow chunked clients (each may read 1 MiB ahead) do not hold a
    /// short statement off.
    #[tokio::test]
    async fn five_slow_chunked_requests_do_not_hold_the_idle_grant() {
        let (status, body, health, grants) =
            idle_grant_with_slow_requests("idle-slow-five-chunked", 5, None).await;
        assert_eq!(
            (status, health),
            (StatusCode::OK, StatusCode::OK),
            "RETURN 1 refused while health said {health} (grants {grants}): {body}"
        );
    }

    /// Five slow clients declaring bodies larger than the whole read-ahead
    /// (8 MiB each) do not hold a short statement off.
    #[tokio::test]
    async fn five_slow_large_requests_do_not_hold_the_idle_grant() {
        let (status, body, health, grants) =
            idle_grant_with_slow_requests("idle-slow-five-large", 5, Some("8388608")).await;
        assert_eq!(
            (status, health),
            (StatusCode::OK, StatusCode::OK),
            "RETURN 1 refused while health said {health} (grants {grants}): {body}"
        );
    }

    /// Two hundred slow clients with small bodies (32 KiB declared each,
    /// 6.25 MiB together; 128 of them declare the whole read-ahead) do not
    /// hold a short statement off.
    #[tokio::test]
    async fn many_slow_small_requests_do_not_hold_the_idle_grant() {
        let (status, body, health, grants) =
            idle_grant_with_slow_requests("idle-slow-many-small", 200, Some("32768")).await;
        assert_eq!(
            (status, health),
            (StatusCode::OK, StatusCode::OK),
            "RETURN 1 refused while health said {health} (grants {grants}): {body}"
        );
    }

    /// Clients that send part of their body and stall hold at most the
    /// 4 MiB read-ahead together, and only until their admission deadline:
    /// each is then refused (503, connection closed) and its bytes are
    /// given back, so a statement that arrives meanwhile is answered.
    #[tokio::test]
    async fn stalled_bodies_lose_their_read_ahead_at_the_admission_deadline() {
        use futures::StreamExt;
        let label = "idle-stalled-bodies";
        let (store, paths) = namidb_storage::parse_uri(&format!("memory://{label}")).unwrap();
        let writer = WriterSession::open(store, paths).await.unwrap();
        fn over() -> Option<usize> {
            Some(2 << 30)
        }
        let governor = Arc::new(
            memory::MemoryGovernor::new(1 << 30)
                .with_resident_sampler(over)
                .without_running_probe(),
        );
        // An admission window of 500 ms (half the read timeout).
        let state = AppState::new(writer, None, label.into())
            .with_memory_governor(Arc::clone(&governor))
            .with_query_timeout(std::time::Duration::from_secs(1));
        let app = build_router(state.clone());
        let mut stalled = Vec::new();
        for _ in 0..5 {
            let app = app.clone();
            stalled.push(tokio::spawn(async move {
                let sent: Vec<Result<bytes::Bytes, std::io::Error>> =
                    vec![Ok(bytes::Bytes::from(vec![b' '; 1 << 20]))];
                let body = futures::stream::iter(sent).chain(futures::stream::pending());
                app.oneshot(
                    Request::builder()
                        .method("POST")
                        .uri("/v0/cypher")
                        .header("content-type", "application/json")
                        .header("content-length", "2097152")
                        .body(Body::from_stream(body))
                        .unwrap(),
                )
                .await
            }));
        }
        tokio::time::sleep(std::time::Duration::from_millis(100)).await;
        let held = governor.idle_preread_bytes();
        assert!(
            held <= memory::IDLE_PREREAD_MAX_BYTES,
            "read-ahead held {held} bytes"
        );
        // Arrives while the read-ahead is full; answered once the stalled
        // requests' deadlines pass.
        let quick = post_cypher(&app, None, "RETURN 1 AS one").await;
        let quick_status = quick.status();
        let quick_body = to_bytes(quick.into_body(), 4096).await.unwrap();
        assert_eq!(
            quick_status,
            StatusCode::OK,
            "{}",
            String::from_utf8_lossy(&quick_body)
        );
        for task in stalled {
            let response = tokio::time::timeout(std::time::Duration::from_secs(30), task)
                .await
                .expect("a stalled body is answered at its deadline")
                .unwrap()
                .unwrap();
            assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
            assert_eq!(
                response
                    .headers()
                    .get(axum::http::header::CONNECTION)
                    .map(|v| v.as_bytes().to_vec()),
                Some(b"close".to_vec())
            );
            let text = to_bytes(response.into_body(), 1 << 20).await.unwrap();
            assert!(String::from_utf8_lossy(&text).contains("memory_pressure"));
        }
        assert_eq!(governor.idle_preread_bytes(), 0, "every byte given back");
        assert_eq!(governor.idle_grants(), 1, "only RETURN 1 took the grant");
    }

    /// Several clients that send whole bodies at once, each inside the
    /// read-ahead but together over it, must all be answered: one whose
    /// body has arrived takes the grant and gives its bytes back, so the
    /// others get room. Counting bytes as they arrive must not let
    /// half-read bodies hold the whole read-ahead between them until every
    /// one of them is refused at its deadline.
    #[tokio::test]
    async fn concurrent_whole_bodies_over_the_read_ahead_are_all_answered() {
        use futures::StreamExt;
        let label = "idle-concurrent-whole-bodies";
        let (store, paths) = namidb_storage::parse_uri(&format!("memory://{label}")).unwrap();
        let writer = WriterSession::open(store, paths).await.unwrap();
        fn over() -> Option<usize> {
            Some(2 << 30)
        }
        // The default admission wait (10 s); the request's own window is 2 s.
        let governor = Arc::new(
            memory::MemoryGovernor::new(1 << 30)
                .with_resident_sampler(over)
                .without_running_probe()
                .with_admission_wait(std::time::Duration::from_secs(10)),
        );
        let state = AppState::new(writer, None, label.into())
            .with_memory_governor(Arc::clone(&governor))
            .with_query_timeout(std::time::Duration::from_secs(4));
        let app = build_router(state.clone());
        const BODY: usize = 1_000_000;
        let json = serde_json::json!({ "query": "RETURN 1 AS one" }).to_string();
        let mut whole = vec![b' '; BODY - json.len()];
        whole.extend_from_slice(json.as_bytes());
        let mut tasks = Vec::new();
        for _ in 0..6 {
            let app = app.clone();
            let chunks: Vec<bytes::Bytes> = whole
                .chunks(64 << 10)
                .map(bytes::Bytes::copy_from_slice)
                .collect();
            tasks.push(tokio::spawn(async move {
                // Each chunk arrives after the others had a turn, as frames
                // of concurrent connections do.
                let body = futures::stream::iter(chunks).then(|chunk| async move {
                    tokio::task::yield_now().await;
                    Ok::<_, std::io::Error>(chunk)
                });
                app.oneshot(
                    Request::builder()
                        .method("POST")
                        .uri("/v0/cypher")
                        .header("content-type", "application/json")
                        .header("content-length", BODY.to_string())
                        .body(Body::from_stream(body))
                        .unwrap(),
                )
                .await
            }));
        }
        let mut statuses = Vec::new();
        for task in tasks {
            let response = tokio::time::timeout(std::time::Duration::from_secs(30), task)
                .await
                .expect("answered")
                .unwrap()
                .unwrap();
            let status = response.status();
            let text = to_bytes(response.into_body(), 1 << 20).await.unwrap();
            statuses.push((status, String::from_utf8_lossy(&text).into_owned()));
        }
        assert!(
            statuses.iter().all(|(status, _)| *status == StatusCode::OK),
            "whole bodies refused (grants {}): {statuses:#?}",
            governor.idle_grants()
        );
    }

    /// Idle admission (3.8) with a body that does arrive: read first, then
    /// admitted on the grant, and answered.
    #[tokio::test]
    async fn an_idle_engine_over_its_ceiling_reads_the_body_then_admits() {
        let (store, paths) = namidb_storage::parse_uri("memory://idle-grant-body-read").unwrap();
        let writer = WriterSession::open(store, paths).await.unwrap();
        fn over() -> Option<usize> {
            Some(2 << 30)
        }
        let governor = Arc::new(
            memory::MemoryGovernor::new(1 << 30)
                .with_resident_sampler(over)
                .without_running_probe(),
        );
        let state = AppState::new(writer, None, "idle-grant-body-read".into())
            .with_memory_governor(Arc::clone(&governor));
        let app = build_router(state.clone());
        let body = serde_json::json!({ "query": "RETURN 41 + 1 AS answer" }).to_string();
        let chunks: Vec<Result<bytes::Bytes, std::io::Error>> = body
            .as_bytes()
            .chunks(5)
            .map(|chunk| Ok(bytes::Bytes::copy_from_slice(chunk)))
            .collect();
        let response = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v0/cypher")
                    .header("content-type", "application/json")
                    .body(Body::from_stream(futures::stream::iter(chunks)))
                    .unwrap(),
            )
            .await
            .unwrap();
        let status = response.status();
        let text = to_bytes(response.into_body(), 4096).await.unwrap();
        assert_eq!(status, StatusCode::OK, "{}", String::from_utf8_lossy(&text));
        assert!(String::from_utf8_lossy(&text).contains("42"));
        assert_eq!(governor.idle_grants(), 1);
    }

    /// Idle admission with a chunked body longer than the read-ahead a
    /// request of unknown size may take ([`memory::IDLE_PREREAD_UNSIZED_BYTES`]):
    /// refused for memory, as before idle admission, without the grant.
    #[tokio::test]
    async fn an_idle_engine_over_its_ceiling_refuses_a_long_chunked_body() {
        let (store, paths) = namidb_storage::parse_uri("memory://idle-grant-long-chunked").unwrap();
        let writer = WriterSession::open(store, paths).await.unwrap();
        fn over() -> Option<usize> {
            Some(2 << 30)
        }
        let governor = Arc::new(
            memory::MemoryGovernor::new(1 << 30)
                .with_resident_sampler(over)
                .without_running_probe(),
        );
        let state = AppState::new(writer, None, "idle-grant-long-chunked".into())
            .with_memory_governor(Arc::clone(&governor));
        let app = build_router(state.clone());
        let padding = " ".repeat(memory::IDLE_PREREAD_UNSIZED_BYTES);
        let body = format!("{{\"query\": \"RETURN 1 AS one\"{padding}}}");
        let chunks: Vec<Result<bytes::Bytes, std::io::Error>> = body
            .as_bytes()
            .chunks(64 << 10)
            .map(|chunk| Ok(bytes::Bytes::copy_from_slice(chunk)))
            .collect();
        let response = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v0/cypher")
                    .header("content-type", "application/json")
                    .body(Body::from_stream(futures::stream::iter(chunks)))
                    .unwrap(),
            )
            .await
            .unwrap();
        let status = response.status();
        let text = to_bytes(response.into_body(), 1 << 20).await.unwrap();
        assert_eq!(
            status,
            StatusCode::SERVICE_UNAVAILABLE,
            "{}",
            String::from_utf8_lossy(&text)
        );
        assert!(String::from_utf8_lossy(&text).contains("memory_pressure"));
        assert_eq!(governor.idle_grants(), 0, "no grant before the body");
        // A short request is still admitted on the grant afterwards.
        let quick = post_cypher(&app, None, "RETURN 1 AS one").await;
        assert_eq!(quick.status(), StatusCode::OK);
    }

    const ROLE_TOKENS: &str = r#"{ "tokens": [
        { "name": "writer", "token": "wkey", "role": "read-write" },
        { "name": "reader", "token": "rkey", "role": "read-only" }
    ] }"#;

    #[tokio::test]
    async fn read_only_token_reads_but_cannot_write() {
        let app = fixture_with_tokens("authz-ro", ROLE_TOKENS).await;

        // A read with the read-only token is allowed.
        let read = post_cypher(&app, Some("rkey"), "MATCH (n) RETURN n").await;
        assert_eq!(read.status(), StatusCode::OK);

        // A write with the read-only token is forbidden (not unauthorized).
        let write = post_cypher(&app, Some("rkey"), "CREATE (:Person {name: 'x'})").await;
        assert_eq!(write.status(), StatusCode::FORBIDDEN);

        // Nothing was written.
        let after = post_cypher(&app, Some("rkey"), "MATCH (p:Person) RETURN p").await;
        let body: serde_json::Value =
            serde_json::from_slice(&to_bytes(after.into_body(), 4096).await.unwrap()).unwrap();
        assert_eq!(body["rows"].as_array().unwrap().len(), 0);
    }

    #[tokio::test]
    async fn read_write_token_can_write() {
        let app = fixture_with_tokens("authz-rw", ROLE_TOKENS).await;
        let write = post_cypher(&app, Some("wkey"), "CREATE (:Person {name: 'x'}) RETURN 1").await;
        assert_eq!(write.status(), StatusCode::OK);
    }

    /// `CREATE VECTOR INDEX` end-to-end over HTTP: registers a descriptor,
    /// rejects a duplicate with 400, and is forbidden for a read-only token.
    #[cfg(feature = "vector-index")]
    #[tokio::test]
    async fn create_vector_index_registers_and_reports_duplicate() {
        let app = fixture(None).await;

        let q = "CREATE VECTOR INDEX doc_emb ON :Doc(emb) METRIC cosine DIMENSION 16";
        let r = post_cypher(&app, None, q).await;
        assert_eq!(r.status(), StatusCode::OK, "first create should succeed");
        let body: serde_json::Value =
            serde_json::from_slice(&to_bytes(r.into_body(), 4096).await.unwrap()).unwrap();
        assert!(body["rows"].as_array().unwrap().is_empty());

        // Same name (or same target) again is a duplicate → 400.
        let dup = post_cypher(&app, None, q).await;
        assert_eq!(dup.status(), StatusCode::BAD_REQUEST);

        // …but the same target with IF NOT EXISTS is an idempotent no-op → 200.
        let ine = post_cypher(
            &app,
            None,
            "CREATE VECTOR INDEX doc_emb IF NOT EXISTS ON :Doc(emb) METRIC cosine DIMENSION 16",
        )
        .await;
        assert_eq!(
            ine.status(),
            StatusCode::OK,
            "IF NOT EXISTS over a duplicate must succeed as a no-op"
        );

        // A read-only token may not run schema DDL.
        let app_ro = fixture_with_tokens("vecidx-ro", ROLE_TOKENS).await;
        let ro = post_cypher(&app_ro, Some("rkey"), q).await;
        assert_eq!(ro.status(), StatusCode::FORBIDDEN);
    }

    /// `CREATE FULLTEXT INDEX` end-to-end over HTTP: registers, rejects a
    /// duplicate with 400, and is forbidden for a read-only token.
    #[cfg(feature = "text-index")]
    #[tokio::test]
    async fn create_fulltext_index_registers_and_reports_duplicate() {
        let app = fixture(None).await;

        let q = "CREATE FULLTEXT INDEX note_ft ON :Note(body, title)";
        let r = post_cypher(&app, None, q).await;
        assert_eq!(r.status(), StatusCode::OK, "first create should succeed");
        let body: serde_json::Value =
            serde_json::from_slice(&to_bytes(r.into_body(), 4096).await.unwrap()).unwrap();
        assert!(body["rows"].as_array().unwrap().is_empty());

        // Same name (or same target) again is a duplicate → 400.
        let dup = post_cypher(&app, None, q).await;
        assert_eq!(dup.status(), StatusCode::BAD_REQUEST);

        // …but the same target with IF NOT EXISTS is an idempotent no-op → 200.
        let ine = post_cypher(
            &app,
            None,
            "CREATE FULLTEXT INDEX note_ft IF NOT EXISTS ON :Note(body, title)",
        )
        .await;
        assert_eq!(
            ine.status(),
            StatusCode::OK,
            "IF NOT EXISTS over a duplicate must succeed as a no-op"
        );

        // A read-only token may not run schema DDL.
        let app_ro = fixture_with_tokens("ftidx-ro", ROLE_TOKENS).await;
        let ro = post_cypher(&app_ro, Some("rkey"), q).await;
        assert_eq!(ro.status(), StatusCode::FORBIDDEN);
    }

    /// `DROP VECTOR INDEX` end-to-end over HTTP: unregisters the descriptor
    /// (so the slot can be re-created), reports a missing index with 400 unless
    /// `IF EXISTS`, and is forbidden for a read-only token — the same authz
    /// treatment as CREATE.
    #[cfg(feature = "vector-index")]
    #[tokio::test]
    async fn drop_vector_index_unregisters_and_reports_missing() {
        let app = fixture(None).await;

        let create = "CREATE VECTOR INDEX doc_emb ON :Doc(emb) METRIC cosine DIMENSION 16";
        assert_eq!(
            post_cypher(&app, None, create).await.status(),
            StatusCode::OK
        );

        // Drop succeeds with an empty response…
        let r = post_cypher(&app, None, "DROP VECTOR INDEX doc_emb").await;
        assert_eq!(r.status(), StatusCode::OK);
        let body: serde_json::Value =
            serde_json::from_slice(&to_bytes(r.into_body(), 4096).await.unwrap()).unwrap();
        assert!(body["rows"].as_array().unwrap().is_empty());

        // …and the slot is free: the same CREATE is no longer a duplicate.
        let recreate = post_cypher(&app, None, create).await;
        assert_eq!(
            recreate.status(),
            StatusCode::OK,
            "re-creating over the dropped slot must succeed"
        );

        // A missing index is a 400 without IF EXISTS, a no-op 200 with it.
        let missing = post_cypher(&app, None, "DROP VECTOR INDEX nope").await;
        assert_eq!(missing.status(), StatusCode::BAD_REQUEST);
        let ine = post_cypher(&app, None, "DROP VECTOR INDEX nope IF EXISTS").await;
        assert_eq!(ine.status(), StatusCode::OK);

        // A read-only token may not run schema DDL.
        let app_ro = fixture_with_tokens("dropvec-ro", ROLE_TOKENS).await;
        let ro = post_cypher(&app_ro, Some("rkey"), "DROP VECTOR INDEX doc_emb IF EXISTS").await;
        assert_eq!(ro.status(), StatusCode::FORBIDDEN);
    }

    /// `DROP INDEX` (fulltext) end-to-end over HTTP: unregisters the
    /// descriptor, accepts the `DROP FULLTEXT INDEX` alias, reports a missing
    /// index with 400 unless `IF EXISTS`, and is forbidden for a read-only
    /// token.
    #[cfg(feature = "text-index")]
    #[tokio::test]
    async fn drop_index_unregisters_fulltext_and_reports_missing() {
        let app = fixture(None).await;

        let create = "CREATE FULLTEXT INDEX note_ft ON :Note(body, title)";
        assert_eq!(
            post_cypher(&app, None, create).await.status(),
            StatusCode::OK
        );

        // Drop, then re-create over the freed (label, properties) slot.
        let r = post_cypher(&app, None, "DROP INDEX note_ft").await;
        assert_eq!(r.status(), StatusCode::OK);
        let recreate = post_cypher(&app, None, create).await;
        assert_eq!(
            recreate.status(),
            StatusCode::OK,
            "re-creating over the dropped slot must succeed"
        );

        // The `DROP FULLTEXT INDEX` alias drops it too.
        let alias = post_cypher(&app, None, "DROP FULLTEXT INDEX note_ft").await;
        assert_eq!(alias.status(), StatusCode::OK);

        // A missing index is a 400 without IF EXISTS, a no-op 200 with it.
        let missing = post_cypher(&app, None, "DROP INDEX note_ft").await;
        assert_eq!(missing.status(), StatusCode::BAD_REQUEST);
        let ine = post_cypher(&app, None, "DROP INDEX note_ft IF EXISTS").await;
        assert_eq!(ine.status(), StatusCode::OK);

        // A read-only token may not run schema DDL.
        let app_ro = fixture_with_tokens("dropft-ro", ROLE_TOKENS).await;
        let ro = post_cypher(&app_ro, Some("rkey"), "DROP INDEX note_ft IF EXISTS").await;
        assert_eq!(ro.status(), StatusCode::FORBIDDEN);
    }

    /// The wrong-dimension unbrick scenario end-to-end over HTTP: a dim-1536
    /// index rejects a 768-dim write (400), `DROP VECTOR INDEX` removes it,
    /// and the identical write then succeeds.
    #[cfg(feature = "vector-index")]
    #[tokio::test]
    async fn drop_vector_index_unbricks_wrong_dim_writes_over_http() {
        let app = fixture(None).await;

        let create = "CREATE VECTOR INDEX doc_emb ON :Doc(embedding) METRIC cosine DIMENSION 1536";
        assert_eq!(
            post_cypher(&app, None, create).await.status(),
            StatusCode::OK
        );

        // A 768-dim embedding violates the (misconfigured) declared dimension.
        let vec768 = format!(
            "CREATE (:Doc {{embedding: vector([{}])}})",
            vec!["0.5"; 768].join(", ")
        );
        let rejected = post_cypher(&app, None, &vec768).await;
        assert_eq!(
            rejected.status(),
            StatusCode::CONFLICT,
            "wrong-dim write must be rejected (dimension constraint) while the index exists"
        );

        // Drop the misconfigured index: the identical write now succeeds.
        let dropped = post_cypher(&app, None, "DROP VECTOR INDEX doc_emb").await;
        assert_eq!(dropped.status(), StatusCode::OK);
        let accepted = post_cypher(&app, None, &vec768).await;
        assert_eq!(
            accepted.status(),
            StatusCode::OK,
            "the write must succeed once the index is dropped"
        );
    }

    #[tokio::test]
    async fn create_constraint_enforces_uniqueness_end_to_end() {
        let app = fixture(None).await;

        // Declare a uniqueness constraint (Neo4j 5 syntax).
        let r = post_cypher(
            &app,
            None,
            "CREATE CONSTRAINT FOR (n:User) REQUIRE n.email IS UNIQUE",
        )
        .await;
        assert_eq!(r.status(), StatusCode::OK, "constraint should be created");

        // First insert is fine.
        let r1 = post_cypher(&app, None, "CREATE (:User {email: 'a@x.com'})").await;
        assert_eq!(r1.status(), StatusCode::OK);

        // A duplicate value is now rejected by the engine (the whole point):
        // 409 Conflict from the unique-constraint violation.
        let r2 = post_cypher(&app, None, "CREATE (:User {email: 'a@x.com'})").await;
        assert_eq!(
            r2.status(),
            StatusCode::CONFLICT,
            "duplicate must violate the unique constraint"
        );

        // A different value still inserts.
        let r3 = post_cypher(&app, None, "CREATE (:User {email: 'b@x.com'})").await;
        assert_eq!(r3.status(), StatusCode::OK);
    }

    #[tokio::test]
    async fn create_constraint_rejects_existing_duplicates_and_read_only_token() {
        let app = fixture(None).await;
        // Seed a duplicate, then the constraint must be refused (400).
        post_cypher(&app, None, "CREATE (:Tag {slug: 'x'})").await;
        post_cypher(&app, None, "CREATE (:Tag {slug: 'x'})").await;
        let dup = post_cypher(
            &app,
            None,
            "CREATE CONSTRAINT FOR (n:Tag) REQUIRE n.slug IS UNIQUE",
        )
        .await;
        assert_eq!(dup.status(), StatusCode::BAD_REQUEST);

        // A read-only token may not run schema DDL.
        let app_ro = fixture_with_tokens("constraint-ro", ROLE_TOKENS).await;
        let ro = post_cypher(
            &app_ro,
            Some("rkey"),
            "CREATE INDEX FOR (n:Doc) ON (n.title)",
        )
        .await;
        assert_eq!(ro.status(), StatusCode::FORBIDDEN);
    }

    #[tokio::test]
    async fn create_constraint_legacy_assert_syntax_with_name() {
        let app = fixture(None).await;
        // Neo4j 4 form + a constraint name.
        let r = post_cypher(
            &app,
            None,
            "CREATE CONSTRAINT acct_num ON (n:Acct) ASSERT n.num IS UNIQUE",
        )
        .await;
        assert_eq!(r.status(), StatusCode::OK);
    }

    #[tokio::test]
    async fn create_index_legacy_syntax_parses_and_applies() {
        let app = fixture(None).await;
        // Neo4j 4 form: `ON :Label(prop)`.
        let r = post_cypher(&app, None, "CREATE INDEX FOR (n:Doc) ON (n.slug)").await;
        assert_eq!(r.status(), StatusCode::OK);
        let r2 = post_cypher(&app, None, "CREATE INDEX ON :Doc(author)").await;
        assert_eq!(r2.status(), StatusCode::OK);
    }

    #[tokio::test]
    async fn composite_constraint_enforces_uniqueness_end_to_end() {
        let app = fixture(None).await;
        let r = post_cypher(
            &app,
            None,
            "CREATE CONSTRAINT FOR (n:Cfg) REQUIRE (n.tenant, n.name) IS UNIQUE",
        )
        .await;
        assert_eq!(r.status(), StatusCode::OK, "composite constraint created");

        let r1 = post_cypher(&app, None, "CREATE (:Cfg {tenant: 't1', name: 'a'})").await;
        assert_eq!(r1.status(), StatusCode::OK);
        // Same tenant, different name → distinct tuple → allowed.
        let r2 = post_cypher(&app, None, "CREATE (:Cfg {tenant: 't1', name: 'b'})").await;
        assert_eq!(r2.status(), StatusCode::OK);
        // Exact duplicate tuple → 409 Conflict.
        let r3 = post_cypher(&app, None, "CREATE (:Cfg {tenant: 't1', name: 'a'})").await;
        assert_eq!(
            r3.status(),
            StatusCode::CONFLICT,
            "duplicate composite tuple must conflict"
        );
    }

    #[tokio::test]
    async fn constraint_if_not_exists_is_idempotent() {
        let app = fixture(None).await;
        let a = post_cypher(
            &app,
            None,
            "CREATE CONSTRAINT c1 IF NOT EXISTS FOR (n:User) REQUIRE n.email IS UNIQUE",
        )
        .await;
        assert_eq!(a.status(), StatusCode::OK);
        // Re-running the exact same DDL with IF NOT EXISTS is a no-op success.
        let b = post_cypher(
            &app,
            None,
            "CREATE CONSTRAINT c1 IF NOT EXISTS FOR (n:User) REQUIRE n.email IS UNIQUE",
        )
        .await;
        assert_eq!(b.status(), StatusCode::OK, "IF NOT EXISTS re-run succeeds");
        // Without IF NOT EXISTS, re-declaring the same constraint is a 400.
        let c = post_cypher(
            &app,
            None,
            "CREATE CONSTRAINT FOR (n:User) REQUIRE n.email IS UNIQUE",
        )
        .await;
        assert_eq!(c.status(), StatusCode::BAD_REQUEST);
    }

    #[tokio::test]
    async fn show_constraints_lists_declared_constraints() {
        let app = fixture(None).await;
        post_cypher(
            &app,
            None,
            "CREATE CONSTRAINT FOR (n:User) REQUIRE n.email IS UNIQUE",
        )
        .await;
        post_cypher(
            &app,
            None,
            "CREATE CONSTRAINT cfg_uq FOR (n:Cfg) REQUIRE (n.tenant, n.name) IS UNIQUE",
        )
        .await;

        let r = post_cypher(&app, None, "SHOW CONSTRAINTS").await;
        assert_eq!(r.status(), StatusCode::OK);
        let body: serde_json::Value =
            serde_json::from_slice(&to_bytes(r.into_body(), 65536).await.unwrap()).unwrap();
        let cols: Vec<&str> = body["columns"]
            .as_array()
            .unwrap()
            .iter()
            .map(|c| c.as_str().unwrap())
            .collect();
        assert!(cols.contains(&"name") && cols.contains(&"properties"));
        let rows = body["rows"].as_array().unwrap();
        assert_eq!(rows.len(), 2, "both constraints listed");
        let cfg = rows
            .iter()
            .find(|row| row["name"] == "cfg_uq")
            .expect("cfg_uq present");
        let props: Vec<&str> = cfg["properties"]
            .as_array()
            .unwrap()
            .iter()
            .map(|p| p.as_str().unwrap())
            .collect();
        assert_eq!(props, ["tenant", "name"]);
        assert_eq!(cfg["type"], "UNIQUENESS");
        assert_eq!(cfg["entityType"], "NODE");
        assert_eq!(cfg["labelsOrTypes"][0], "Cfg");
    }

    #[tokio::test]
    async fn show_indexes_lists_declared_indexes() {
        let app = fixture(None).await;
        post_cypher(&app, None, "CREATE INDEX FOR (n:Doc) ON (n.slug)").await;
        let r = post_cypher(&app, None, "SHOW INDEXES").await;
        assert_eq!(r.status(), StatusCode::OK);
        let body: serde_json::Value =
            serde_json::from_slice(&to_bytes(r.into_body(), 65536).await.unwrap()).unwrap();
        let rows = body["rows"].as_array().unwrap();
        let doc = rows
            .iter()
            .find(|row| row["labelsOrTypes"][0] == "Doc")
            .expect("Doc index present");
        let props: Vec<&str> = doc["properties"]
            .as_array()
            .unwrap()
            .iter()
            .map(|p| p.as_str().unwrap())
            .collect();
        assert_eq!(props, ["slug"]);
        let cols: Vec<&str> = body["columns"]
            .as_array()
            .unwrap()
            .iter()
            .map(|c| c.as_str().unwrap())
            .collect();
        assert_eq!(
            cols[5..8],
            ["state", "populationPercent", "migrationPercent"],
            "{cols:?}"
        );
        // 3.8 appends the analyzer columns after them.
        assert!(
            cols.ends_with(&["analyzer", "analyzerState", "options"]),
            "{cols:?}"
        );
        assert_eq!(doc["state"], "ONLINE");
        assert_eq!(doc["populationPercent"], 100.0);
        assert!(doc["migrationPercent"].is_null());
        assert!(doc["analyzer"].is_null());
        assert!(doc["analyzerState"].is_null());
        assert_eq!(doc["options"]["indexProvider"], "range-1.0");
    }

    #[cfg(feature = "text-index")]
    #[tokio::test]
    async fn create_fulltext_index_consults_authz_check_schema() {
        let (store, paths) = namidb_storage::parse_uri("memory://ftidx-authz").unwrap();
        let writer = WriterSession::open(store, paths).await.unwrap();
        let state =
            AppState::new(writer, None, "test".into()).with_authz(Arc::new(DenySchemaAuthz));
        let app = build_router(state);

        let q = "CREATE FULLTEXT INDEX note_ft ON :Note(body)";
        let resp = post_cypher(&app, None, q).await;
        assert_eq!(resp.status(), StatusCode::FORBIDDEN);
    }

    // A hook that allows queries but denies schema (DDL) operations. Only the
    // DDL authz tests construct it, so gate it the same way or the default build
    // flags it as dead code.
    #[cfg(any(feature = "vector-index", feature = "text-index"))]
    struct DenySchemaAuthz;
    #[cfg(any(feature = "vector-index", feature = "text-index"))]
    #[async_trait::async_trait]
    impl crate::authz::AuthzHook for DenySchemaAuthz {
        async fn check(
            &self,
            _p: &Principal,
            _namespace: &str,
            _plan: &namidb_query::LogicalPlan,
        ) -> Result<(), crate::authz::Denied> {
            Ok(())
        }
        async fn check_schema(
            &self,
            _p: &Principal,
            _namespace: &str,
            _op: crate::authz::SchemaOp<'_>,
        ) -> Result<(), crate::authz::Denied> {
            Err(crate::authz::Denied::new("schema changes denied by policy"))
        }
    }

    #[cfg(feature = "vector-index")]
    #[tokio::test]
    async fn create_vector_index_consults_authz_check_schema() {
        // Open mode (read-write principal) but a hook that denies schema ops:
        // the DDL must be 403'd by the hook, proving DDL is not a policy bypass.
        let (store, paths) = namidb_storage::parse_uri("memory://vecidx-authz").unwrap();
        let writer = WriterSession::open(store, paths).await.unwrap();
        let state =
            AppState::new(writer, None, "test".into()).with_authz(Arc::new(DenySchemaAuthz));
        let app = build_router(state);

        let q = "CREATE VECTOR INDEX doc_emb ON :Doc(emb) METRIC cosine DIMENSION 16";
        let resp = post_cypher(&app, None, q).await;
        assert_eq!(resp.status(), StatusCode::FORBIDDEN);
        let body: serde_json::Value =
            serde_json::from_slice(&to_bytes(resp.into_body(), 4096).await.unwrap()).unwrap();
        assert!(body["error"]
            .as_str()
            .unwrap()
            .contains("schema changes denied"));
    }

    #[tokio::test]
    async fn bearer_scheme_is_case_insensitive() {
        // RFC 7235 §2.1: the scheme is case-insensitive, and the Bolt path
        // already lowercases it. A lowercase `bearer` must be accepted.
        let app = fixture_with_tokens("authz-case", ROLE_TOKENS).await;
        let resp = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v0/cypher")
                    .header("content-type", "application/json")
                    .header("authorization", "bearer wkey")
                    .body(Body::from(
                        serde_json::to_vec(&serde_json::json!({ "query": "MATCH (n) RETURN n" }))
                            .unwrap(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
    }

    #[tokio::test]
    async fn empty_single_token_is_treated_as_open_not_a_bypass() {
        // An empty `--auth-token` must not become a token a `Bearer ` request
        // matches. `AppState::new` falls back to open mode (the boot path in
        // `run` rejects it outright); either way there is no empty-secret token.
        let (store, paths) = namidb_storage::parse_uri("memory://authz-empty").unwrap();
        let writer = WriterSession::open(store, paths).await.unwrap();
        let app = build_router(AppState::new(writer, Some(String::new()), "t".into()));
        // No token at all is served (open mode), and a `Bearer ` (empty) is not
        // a privileged match — both reach the handler as read-write.
        assert_eq!(
            post_cypher(&app, None, "MATCH (n) RETURN n").await.status(),
            StatusCode::OK
        );
    }

    #[tokio::test]
    async fn unknown_token_is_unauthorized() {
        let app = fixture_with_tokens("authz-bad", ROLE_TOKENS).await;
        let resp = post_cypher(&app, Some("nope"), "MATCH (n) RETURN n").await;
        assert_eq!(resp.status(), StatusCode::UNAUTHORIZED);
    }

    #[tokio::test]
    async fn admin_flush_stays_authenticated_and_forbids_read_only_tokens() {
        let app = fixture_with_tokens("authz-flush", ROLE_TOKENS).await;
        let unauthenticated = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v0/admin/flush")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(unauthenticated.status(), StatusCode::UNAUTHORIZED);

        let flush = |token: &'static str| {
            let app = app.clone();
            async move {
                app.oneshot(
                    Request::builder()
                        .method("POST")
                        .uri("/v0/admin/flush")
                        .header("authorization", format!("Bearer {token}"))
                        .body(Body::empty())
                        .unwrap(),
                )
                .await
                .unwrap()
            }
        };
        assert_eq!(flush("rkey").await.status(), StatusCode::FORBIDDEN);
        assert_eq!(flush("wkey").await.status(), StatusCode::OK);
    }

    #[tokio::test]
    async fn admin_compact_stays_authenticated_and_forbids_read_only_tokens() {
        let app = fixture_with_tokens("authz-compact", ROLE_TOKENS).await;
        let unauthenticated = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v0/admin/compact")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(unauthenticated.status(), StatusCode::UNAUTHORIZED);

        let compact = |token: &'static str| {
            let app = app.clone();
            async move {
                app.oneshot(
                    Request::builder()
                        .method("POST")
                        .uri("/v0/admin/compact")
                        .header("authorization", format!("Bearer {token}"))
                        .body(Body::empty())
                        .unwrap(),
                )
                .await
                .unwrap()
            }
        };
        assert_eq!(compact("rkey").await.status(), StatusCode::FORBIDDEN);
        assert_eq!(compact("wkey").await.status(), StatusCode::OK);
    }

    /// The endpoint that finding #5 asked for: after a bulk load leaves L0
    /// hundreds of files deep, one blocking call brings it back to zero. The
    /// reported 10x write regression (449.9s at L0=439 vs 45.8s clean) had no
    /// operator remedy before this — only waiting for periodic ticks.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn admin_compact_drains_l0_and_returns_the_summary() {
        let (store, paths) = namidb_storage::parse_uri("memory://http-compact-drain").unwrap();
        let writer = WriterSession::open(store, paths).await.unwrap();
        let state = AppState::new(writer, None, "http-compact-drain".into());
        for i in 0..4 {
            let mut writer = state.writer.lock().await;
            writer
                .upsert_node(
                    "Bulk",
                    namidb_core::id::NodeId::new(),
                    &namidb_storage::NodeWriteRecord {
                        properties: std::collections::BTreeMap::from([(
                            "i".to_string(),
                            namidb_core::value::Value::I64(i),
                        )]),
                        schema_version: 1,
                        ..Default::default()
                    },
                )
                .unwrap();
            writer.commit_batch().await.unwrap();
            writer
                .flush(namidb_core::schema::Schema::empty())
                .await
                .unwrap();
            state.snapshot.store(writer.owned_snapshot());
        }
        assert_eq!(state.writer.lock().await.max_l0_bucket_len(), 4);

        let app = build_router(state.clone());
        let resp = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v0/admin/compact")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let body = body_json(resp).await;
        assert_eq!(body["l0_before"], 4);
        assert_eq!(body["l0_after"], 0);
        assert_eq!(body["truncated"], false);
        assert!(body["passes"].as_u64().unwrap() >= 1);
        assert!(body["source_ssts_removed"].as_u64().unwrap() >= 4);
        assert_eq!(
            state.writer.lock().await.max_l0_bucket_len(),
            0,
            "the call must block until the drain it reports has actually landed"
        );
    }

    #[tokio::test]
    async fn admin_sweep_stays_authenticated_and_forbids_read_only_tokens() {
        let app = fixture_with_tokens("authz-sweep", ROLE_TOKENS).await;
        let sweep = |token: Option<&'static str>| {
            let app = app.clone();
            async move {
                let mut request = Request::builder().method("POST").uri("/v0/admin/sweep");
                if let Some(token) = token {
                    request = request.header("authorization", format!("Bearer {token}"));
                }
                app.oneshot(request.body(Body::empty()).unwrap())
                    .await
                    .unwrap()
            }
        };
        assert_eq!(sweep(None).await.status(), StatusCode::UNAUTHORIZED);
        assert_eq!(sweep(Some("rkey")).await.status(), StatusCode::FORBIDDEN);
        assert_eq!(sweep(Some("wkey")).await.status(), StatusCode::OK);
    }

    /// `POST /v0/admin/sweep` runs the sweep with the requested options and
    /// returns its report: an exact-window sweep that reports the store
    /// accounting, floors `min_age` at 600 s (a just-written orphan
    /// survives), and rejects a malformed body.
    #[tokio::test]
    async fn admin_sweep_runs_the_sweep_and_returns_its_report() {
        use object_store::ObjectStoreExt;
        let (store, paths) = namidb_storage::parse_uri("memory://http-admin-sweep").unwrap();
        let writer = WriterSession::open(store.clone(), paths.clone())
            .await
            .unwrap();
        let state = AppState::new(writer, None, "http-admin-sweep".into()).with_sweep_settings(
            maintenance::SweepSettings {
                min_age: Duration::ZERO,
                superseded_min_age: Duration::ZERO,
                delete: true,
                ..maintenance::SweepSettings::default()
            },
        );
        {
            let mut writer = state.writer.lock().await;
            writer
                .upsert_node(
                    "Doc",
                    namidb_core::id::NodeId::new(),
                    &namidb_storage::NodeWriteRecord {
                        properties: std::collections::BTreeMap::from([(
                            "i".to_string(),
                            namidb_core::value::Value::I64(1),
                        )]),
                        schema_version: 1,
                        ..Default::default()
                    },
                )
                .unwrap();
            writer.commit_batch().await.unwrap();
            writer
                .flush(namidb_core::schema::Schema::empty())
                .await
                .unwrap();
            state.snapshot.store(writer.owned_snapshot());
        }
        let orphan = paths.sst_object(0, "planted-orphan.parquet");
        store
            .put(&orphan, object_store::PutPayload::from_static(b"orphan"))
            .await
            .unwrap();

        let app = build_router(state.clone());
        let resp = post_admin_json(
            &app,
            "/v0/admin/sweep",
            "unused",
            serde_json::json!({ "exact_window": true, "min_age_secs": 0 }),
        )
        .await;
        assert_eq!(resp.status(), StatusCode::OK);
        let body = body_json(resp).await;
        assert_eq!(body["exact_window"], true);
        assert_eq!(body["aborted_by_pin"], false);
        assert!(body["store_sst_bytes"].as_u64().unwrap() > 0, "{body}");
        assert!(body["live_sst_bytes"].as_u64().unwrap() > 0, "{body}");
        assert_eq!(body["orphans_found"], 0, "min_age is floored: {body}");
        assert!(body["skipped_too_young"].as_u64().unwrap() >= 1, "{body}");
        assert!(store.head(&orphan).await.is_ok());
        assert!(state
            .metrics
            .render()
            .contains("namidb_store_bytes{kind=\"sst\"}"));
        assert!(!state
            .metrics
            .render()
            .contains("namidb_store_live_bytes 0\n"));

        let bad = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v0/admin/sweep")
                    .body(Body::from("{\"exact_window\": \"yes\"}"))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(bad.status(), StatusCode::BAD_REQUEST);
    }

    /// A single-tenant state over a seeded memory namespace for the
    /// deletion-guard tests: `claimed` false leaves the writer's claim
    /// pending (a deferred-claim open), and `settings` are the sweep's.
    async fn guard_state(
        name: &str,
        claimed: bool,
        settings: maintenance::SweepSettings,
    ) -> (
        AppState,
        Arc<dyn object_store::ObjectStore>,
        namidb_storage::NamespacePaths,
    ) {
        let (store, paths) = namidb_storage::parse_uri(&format!("memory://{name}")).unwrap();
        {
            let mut seed = WriterSession::open(store.clone(), paths.clone())
                .await
                .unwrap();
            seed.upsert_node(
                "Doc",
                namidb_core::id::NodeId::new(),
                &namidb_storage::NodeWriteRecord {
                    properties: std::collections::BTreeMap::from([(
                        "i".to_string(),
                        namidb_core::value::Value::I64(1),
                    )]),
                    schema_version: 1,
                    ..Default::default()
                },
            )
            .unwrap();
            seed.commit_batch().await.unwrap();
        }
        let writer = if claimed {
            WriterSession::open(store.clone(), paths.clone())
                .await
                .unwrap()
        } else {
            WriterSession::open_prepared(
                store.clone(),
                paths.clone(),
                namidb_storage::SessionCaches::shared(),
                namidb_storage::format::FormatUpgrade::Allow,
                namidb_storage::ingest::OpenBootstrap::Never,
            )
            .await
            .unwrap()
            .unwrap()
        };
        assert_eq!(writer.is_claimed(), claimed);
        let state = AppState::new(writer, None, name.into()).with_sweep_settings(settings);
        (state, store, paths)
    }

    fn guard_settings() -> maintenance::SweepSettings {
        maintenance::SweepSettings {
            min_age: Duration::ZERO,
            superseded_min_age: Duration::ZERO,
            delete: true,
            restore_point_retention: Duration::from_secs(86_400),
            interval: Duration::from_secs(300),
            guards: maintenance::SweepGuards::default(),
            clock: maintenance::LocalClock::default(),
        }
    }

    /// `thin_accelerators` on an admin sweep. With the server's flag off
    /// a dry run may ask for the thinning report (and writes no mark), a
    /// deleting sweep may not (400, nothing runs); with the flag on the
    /// deleting sweep marks.
    #[tokio::test(start_paused = true)]
    async fn admin_sweep_thin_accelerators_needs_the_flag_to_delete() {
        use futures::StreamExt;
        use object_store::ObjectStoreExt;
        let (state, store, paths) = guard_state("guard-thin", true, guard_settings()).await;
        let app = build_router(state.clone());
        let marks = |store: Arc<dyn object_store::ObjectStore>,
                     paths: namidb_storage::NamespacePaths| async move {
            store.list(Some(&paths.gc_marks_dir())).count().await
        };
        let resp = post_admin_json(
            &app,
            "/v0/admin/sweep",
            "unused",
            serde_json::json!({ "thin_accelerators": true }),
        )
        .await;
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
        assert!(
            store.head(&paths.clock_probe()).await.is_err(),
            "nothing ran"
        );
        let resp = post_admin_json(
            &app,
            "/v0/admin/sweep",
            "unused",
            serde_json::json!({ "thin_accelerators": true, "dry_run": true }),
        )
        .await;
        assert_eq!(resp.status(), StatusCode::OK);
        let report = body_json(resp).await;
        assert!(report["thin_candidates"].is_u64(), "{report}");
        assert_eq!(report["thin_deleted"], 0, "{report}");
        assert_eq!(marks(store.clone(), paths.clone()).await, 0);

        let on = maintenance::SweepSettings {
            guards: maintenance::SweepGuards {
                thin: Some(namidb_storage::ThinOptions::default()),
                ..maintenance::SweepGuards::default()
            },
            ..guard_settings()
        };
        let state = state.with_sweep_settings(on);
        let app = build_router(state);
        let resp = post_admin_json(
            &app,
            "/v0/admin/sweep",
            "unused",
            serde_json::json!({ "thin_accelerators": true }),
        )
        .await;
        assert_eq!(resp.status(), StatusCode::OK);
        let report = body_json(resp).await;
        assert_eq!(report["thin_deleted"], 0, "{report}");
        assert_eq!(
            report["thin_marked"].as_u64().unwrap_or(0) > 0,
            marks(store, paths).await > 0,
            "{report}"
        );
    }

    /// G1: an admin sweep on an engine that does not hold the namespace's
    /// writer claim answers 503 `writer_not_claimed` and touches nothing (no
    /// probe, no window, no deletion); one that waited for a claim still in
    /// flight runs once the claim lands; and with the claim it refreshes the
    /// restore point window before sweeping.
    #[tokio::test(start_paused = true)]
    async fn admin_sweep_needs_the_writer_claim_and_refreshes_the_window_first() {
        use object_store::ObjectStoreExt;
        let (state, store, paths) = guard_state("guard-unclaimed", false, guard_settings()).await;
        let orphan = paths.sst_object(0, "planted-orphan.parquet");
        store
            .put(&orphan, object_store::PutPayload::from_static(b"orphan"))
            .await
            .unwrap();
        let app = build_router(state.clone());
        let resp = post_admin_json(&app, "/v0/admin/sweep", "unused", serde_json::json!({})).await;
        assert_eq!(resp.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(body_json(resp).await["error"], "writer_not_claimed");
        assert!(store.head(&paths.clock_probe()).await.is_err(), "no probe");
        assert!(
            store
                .head(&paths.pin_object(namidb_storage::restore_point::RESTORE_POINT_LEASE_ID))
                .await
                .is_err(),
            "no window refresh"
        );
        assert!(store.head(&orphan).await.is_ok());
        assert!(state
            .metrics
            .render()
            .contains("namidb_admin_sweep_writer_not_claimed_total 1"));

        // A claim in flight (the deferred claim holds the writer mutex): the
        // sweep waits for it, then runs.
        let held = Arc::clone(&state.writer).lock_owned().await;
        let waiting = tokio::spawn({
            let app = app.clone();
            async move {
                post_admin_json(&app, "/v0/admin/sweep", "unused", serde_json::json!({})).await
            }
        });
        tokio::time::sleep(Duration::from_secs(5)).await;
        assert!(!waiting.is_finished(), "the sweep must wait for the claim");
        let mut held = held;
        held.complete_claim().await.unwrap();
        drop(held);
        let resp = waiting.await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let report = body_json(resp).await;
        assert_eq!(report["clock_skew_secs"], 0, "{report}");
        assert!(report["classes"].as_array().is_some_and(|c| !c.is_empty()));
        // The window lease was written before the sweep ran.
        assert!(store
            .head(&paths.pin_object(namidb_storage::restore_point::RESTORE_POINT_LEASE_ID))
            .await
            .is_ok());
        assert_eq!(report["pins_honoured"], 1, "{report}");

        // A claim that never lands within the bound: 503, not a wait forever.
        let _stuck = Arc::clone(&state.writer).lock_owned().await;
        let resp = post_admin_json(&app, "/v0/admin/sweep", "unused", serde_json::json!({})).await;
        assert_eq!(resp.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(body_json(resp).await["error"], "writer_not_claimed");
    }

    /// G2 on the admin sweep: a host clock 2 days fast or 10 minutes slow
    /// answers 503 `clock_skew` and refreshes and deletes nothing. The same
    /// request with the clocks in step opens the window and sweeps, so the
    /// refusals are the guard. (A failing probe: the registry tests.)
    #[tokio::test]
    async fn admin_sweep_refuses_on_clock_skew_and_on_a_failed_probe() {
        use object_store::ObjectStoreExt;
        fn fast() -> chrono::DateTime<chrono::Utc> {
            chrono::Utc::now() + chrono::Duration::days(2)
        }
        fn slow() -> chrono::DateTime<chrono::Utc> {
            chrono::Utc::now() - chrono::Duration::minutes(10)
        }
        for (name, clock, refused) in [
            ("guard-fast", Some(fast as fn() -> _), Some("clock_skew")),
            ("guard-slow", Some(slow as fn() -> _), Some("clock_skew")),
            ("guard-synced", None, None),
        ] {
            let settings = maintenance::SweepSettings {
                clock: clock.map_or_else(Default::default, maintenance::LocalClock),
                ..guard_settings()
            };
            let (state, store, paths) = guard_state(name, true, settings).await;
            let orphan = paths.sst_object(0, "planted-orphan.parquet");
            store
                .put(&orphan, object_store::PutPayload::from_static(b"orphan"))
                .await
                .unwrap();
            let app = build_router(state.clone());
            let resp = post_admin_json(
                &app,
                "/v0/admin/sweep",
                "unused",
                serde_json::json!({ "min_age_secs": 0 }),
            )
            .await;
            let lease = paths.pin_object(namidb_storage::restore_point::RESTORE_POINT_LEASE_ID);
            match refused {
                Some(code) => {
                    assert_eq!(resp.status(), StatusCode::SERVICE_UNAVAILABLE, "{name}");
                    assert_eq!(body_json(resp).await["error"], code, "{name}");
                    assert!(store.head(&orphan).await.is_ok(), "{name}: deleted");
                    assert!(store.head(&lease).await.is_err(), "{name}: refreshed");
                }
                None => {
                    assert_eq!(resp.status(), StatusCode::OK, "{name}");
                    assert!(store.head(&lease).await.is_ok(), "{name}");
                }
            }
        }
    }
    /// POST a JSON body to an admin path with a bearer token.
    async fn post_admin_json(
        app: &Router,
        path: &str,
        token: &str,
        body: serde_json::Value,
    ) -> Response {
        app.clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri(path)
                    .header("authorization", format!("Bearer {token}"))
                    .header("content-type", "application/json")
                    .body(Body::from(serde_json::to_vec(&body).unwrap()))
                    .unwrap(),
            )
            .await
            .unwrap()
    }

    async fn body_json(response: Response) -> serde_json::Value {
        let bytes = to_bytes(response.into_body(), usize::MAX).await.unwrap();
        serde_json::from_slice(&bytes).unwrap()
    }

    /// NDB-12: without an operator allowlist the endpoint refuses — a
    /// client-supplied destination would exfiltrate the namespace with the
    /// server's ambient credentials.
    #[tokio::test]
    async fn admin_backup_disabled_without_allowlist() {
        let app = fixture(Some("tok")).await;
        let response = post_admin_json(
            &app,
            "/v0/admin/backup",
            "tok",
            serde_json::json!({ "to": "memory://anywhere" }),
        )
        .await;
        assert_eq!(response.status(), StatusCode::FORBIDDEN);
        let json = body_json(response).await;
        assert!(
            json["error"].as_str().unwrap().contains("disabled"),
            "{json}"
        );
    }

    #[tokio::test]
    async fn admin_backup_enforces_allowlist_roles_and_round_trips() {
        let scratch =
            std::env::temp_dir().join(format!("namidb-backup-test-{}", std::process::id()));
        std::fs::create_dir_all(&scratch).unwrap();
        let prefix = format!("file://{}", scratch.display());

        let (store, paths) = namidb_storage::parse_uri("memory://backup-endpoint").unwrap();
        let writer = WriterSession::open(store.clone(), paths.clone())
            .await
            .unwrap();
        let state = AppState::new(writer, Some("tok".into()), "backup-endpoint".into())
            .with_backup(store, paths, prefix.clone());
        let app = build_router(state);

        // Seed one committed node so the copy carries real data.
        let created = post_cypher(&app, Some("tok"), "CREATE (:B {k: 'v'})").await;
        assert_eq!(created.status(), StatusCode::OK);

        // Outside the allowlist: same string prefix but not at a boundary.
        let evil = format!("{prefix}-evil?ns=x");
        let response = post_admin_json(
            &app,
            "/v0/admin/backup",
            "tok",
            serde_json::json!({ "to": evil }),
        )
        .await;
        assert_eq!(response.status(), StatusCode::FORBIDDEN);
        let json = body_json(response).await;
        assert!(
            json["error"].as_str().unwrap().contains("allowlist"),
            "{json}"
        );

        // Inside the allowlist: live round-trip, then the destination opens
        // as a self-contained namespace with the data.
        let dest = format!("{prefix}/b1?ns=b1");
        let response = post_admin_json(
            &app,
            "/v0/admin/backup",
            "tok",
            serde_json::json!({ "to": dest }),
        )
        .await;
        assert_eq!(response.status(), StatusCode::OK);
        let json = body_json(response).await;
        assert!(json["objects_copied"].as_u64().unwrap() > 0, "{json}");
        assert!(json["bytes_copied"].as_u64().unwrap() > 0, "{json}");

        let (dst_store, dst_paths) = namidb_storage::parse_uri(&dest).unwrap();
        let restored = WriterSession::open(dst_store, dst_paths).await.unwrap();
        let snap = restored.snapshot();
        let plan =
            namidb_query::lower(&namidb_query::parse("MATCH (b:B) RETURN b.k AS k").unwrap())
                .unwrap();
        let rows = namidb_query::execute(&plan, &snap, &namidb_query::Params::new())
            .await
            .unwrap();
        assert_eq!(rows.len(), 1, "backup must carry the committed node");

        // Re-running without force: destination already has a pointer → 409.
        let response = post_admin_json(
            &app,
            "/v0/admin/backup",
            "tok",
            serde_json::json!({ "to": dest }),
        )
        .await;
        assert_eq!(response.status(), StatusCode::CONFLICT);
        // With force: succeeds again.
        let response = post_admin_json(
            &app,
            "/v0/admin/backup",
            "tok",
            serde_json::json!({ "to": dest, "force": true, "verify": true }),
        )
        .await;
        assert_eq!(response.status(), StatusCode::OK);

        std::fs::remove_dir_all(&scratch).ok();
    }

    /// GET a JSON admin path with a bearer token.
    async fn get_admin_json(app: &Router, path: &str, token: &str) -> Response {
        app.clone()
            .oneshot(
                Request::builder()
                    .uri(path)
                    .header("authorization", format!("Bearer {token}"))
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap()
    }

    /// The `k` values of every `:B` node in the namespace at `uri`, sorted.
    async fn b_keys(uri: &str) -> Vec<String> {
        let (store, paths) = namidb_storage::parse_uri(uri).unwrap();
        let restored = WriterSession::open(store, paths).await.unwrap();
        let snap = restored.snapshot();
        let plan =
            namidb_query::lower(&namidb_query::parse("MATCH (b:B) RETURN b.k AS k").unwrap())
                .unwrap();
        let rows = namidb_query::execute(&plan, &snap, &namidb_query::Params::new())
            .await
            .unwrap();
        let mut keys: Vec<String> = rows
            .iter()
            .map(|row| match row.bindings.get("k") {
                Some(namidb_query::RuntimeValue::String(s)) => s.clone(),
                other => panic!("unexpected k: {other:?}"),
            })
            .collect();
        keys.sort();
        keys
    }

    /// The point-in-time contract the control plane relies on: list the
    /// window, back up `as_of` an instant after writes, deletes, flushes,
    /// compaction and a sweep happened, and get exactly the rows of that
    /// instant; and the error codes for every request that cannot succeed.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn admin_restore_points_list_the_window_and_backup_as_of_restores_it_exactly() {
        let scratch = std::env::temp_dir().join(format!(
            "namidb-pitr-test-{}-{}",
            std::process::id(),
            uuid::Uuid::new_v4()
        ));
        std::fs::create_dir_all(&scratch).unwrap();
        let prefix = format!("file://{}", scratch.display());
        let path = std::env::temp_dir().join(format!(
            "namidb-test-tokens-pitr-{}.json",
            uuid::Uuid::new_v4()
        ));
        std::fs::write(&path, ROLE_TOKENS).unwrap();
        let auth = crate::auth::AuthConfig::load_file(&path).unwrap();
        std::fs::remove_file(&path).ok();

        let (store, paths) = namidb_storage::parse_uri("memory://pitr-endpoint").unwrap();
        let history = ManifestStore::new(store.clone(), paths.clone());
        let writer = WriterSession::open(store.clone(), paths.clone())
            .await
            .unwrap();
        let state = AppState::new(writer, None, "pitr-endpoint".into())
            .with_auth(Arc::new(auth))
            .with_backup(store.clone(), paths.clone(), prefix.clone());
        let app = build_router(state.clone());

        // Retention off: the window is the current version alone.
        let response = get_admin_json(&app, "/v0/admin/restore-points", "wkey").await;
        assert_eq!(response.status(), StatusCode::OK);
        let json = body_json(response).await;
        assert_eq!(json["enabled"], false, "{json}");
        assert_eq!(json["retention_secs"], serde_json::Value::Null);
        assert_eq!(json["earliest"], json["latest"]);
        assert_eq!(json["points"].as_array().unwrap().len(), 1);

        // What the maintenance loop does before each sweep.
        namidb_storage::refresh_restore_point_lease(
            &history,
            Duration::from_secs(3600),
            Duration::from_secs(3600),
        )
        .await
        .unwrap();

        for k in ["a", "b"] {
            let r = post_cypher(&app, Some("wkey"), &format!("CREATE (:B {{k: '{k}'}})")).await;
            assert_eq!(r.status(), StatusCode::OK);
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
        let instant = chrono::Utc::now();
        tokio::time::sleep(Duration::from_millis(20)).await;
        // Everything after the instant: a delete, a new row, flushes, a
        // compaction that supersedes the SSTs holding `a`, and a sweep.
        let r = post_cypher(&app, Some("wkey"), "MATCH (b:B {k: 'a'}) DELETE b").await;
        assert_eq!(r.status(), StatusCode::OK);
        {
            let mut w = state.writer.lock().await;
            let schema = w.snapshot().manifest().manifest.schema.clone();
            w.flush(schema.clone()).await.unwrap();
        }
        let r = post_cypher(&app, Some("wkey"), "CREATE (:B {k: 'c'})").await;
        assert_eq!(r.status(), StatusCode::OK);
        {
            let mut w = state.writer.lock().await;
            let schema = w.snapshot().manifest().manifest.schema.clone();
            w.flush(schema.clone()).await.unwrap();
            w.compact_l0(&schema).await.unwrap();
            state.snapshot.store(w.owned_snapshot());
        }
        namidb_storage::sweep_orphans(&history, u64::MAX, Duration::ZERO, 4, true)
            .await
            .unwrap();

        // The window now spans every version since the lease was taken.
        let response = get_admin_json(&app, "/v0/admin/restore-points?limit=2", "wkey").await;
        assert_eq!(response.status(), StatusCode::OK);
        let json = body_json(response).await;
        assert_eq!(json["enabled"], true, "{json}");
        assert_eq!(json["retention_secs"], 3600);
        assert!(json["lease_expires_at"].is_string(), "{json}");
        let earliest = json["earliest"]["version"].as_u64().unwrap();
        let latest = json["latest"]["version"].as_u64().unwrap();
        assert!(latest > earliest + 4, "{json}");
        let points = json["points"].as_array().unwrap();
        assert_eq!(points.len(), 2);
        assert_eq!(points[0]["version"].as_u64(), Some(latest));
        assert_eq!(points[1]["version"].as_u64(), Some(latest - 1));
        assert!(points[0]["created_at"].is_string());
        assert_eq!(json["next_before"].as_u64(), Some(latest - 1));
        let next = get_admin_json(
            &app,
            &format!("/v0/admin/restore-points?limit=1000&before={}", latest - 1),
            "wkey",
        )
        .await;
        let next = body_json(next).await;
        assert_eq!(
            next["points"].as_array().unwrap().len() as u64,
            latest - 1 - earliest
        );
        assert_eq!(next["next_before"], serde_json::Value::Null);

        // Backup as of the instant: `a` and `b`, not the later delete or `c`.
        let dest = format!("{prefix}/pitr?ns=pitr");
        let response = post_admin_json(
            &app,
            "/v0/admin/backup",
            "wkey",
            serde_json::json!({ "to": dest, "as_of": instant.to_rfc3339(), "verify": true }),
        )
        .await;
        assert_eq!(response.status(), StatusCode::OK);
        let json = body_json(response).await;
        let source_version = json["source_version"].as_u64().unwrap();
        assert!(source_version < latest, "{json}");
        let created: chrono::DateTime<chrono::Utc> =
            json["source_created_at"].as_str().unwrap().parse().unwrap();
        assert!(created <= instant, "{json}");
        assert_eq!(b_keys(&dest).await, ["a", "b"]);

        // as_of a version, as a JSON integer: the same snapshot.
        let dest_v = format!("{prefix}/pitr-v?ns=pitr-v");
        let response = post_admin_json(
            &app,
            "/v0/admin/backup",
            "wkey",
            serde_json::json!({ "to": dest_v, "as_of": source_version }),
        )
        .await;
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(b_keys(&dest_v).await, ["a", "b"]);

        // Now: the current state.
        let dest_now = format!("{prefix}/pitr-now?ns=pitr-now");
        let response = post_admin_json(
            &app,
            "/v0/admin/backup",
            "wkey",
            serde_json::json!({ "to": dest_now, "as_of": chrono::Utc::now().to_rfc3339() }),
        )
        .await;
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(
            body_json(response).await["source_version"].as_u64(),
            Some(latest)
        );
        assert_eq!(b_keys(&dest_now).await, ["b", "c"]);

        // Requests that cannot succeed, each with its code.
        let unused = format!("{prefix}/never?ns=never");
        for (body, status, code) in [
            (
                serde_json::json!({ "to": unused, "as_of": "2000-01-01T00:00:00Z" }),
                StatusCode::NOT_FOUND,
                "restore_point_unavailable",
            ),
            (
                serde_json::json!({ "to": unused, "as_of": latest + 10 }),
                StatusCode::NOT_FOUND,
                "restore_point_unavailable",
            ),
            (
                serde_json::json!({ "to": unused, "as_of": "2999-01-01T00:00:00Z" }),
                StatusCode::BAD_REQUEST,
                "as_of_in_future",
            ),
            (
                serde_json::json!({ "to": unused, "as_of": "yesterday" }),
                StatusCode::BAD_REQUEST,
                "invalid_as_of",
            ),
            (
                serde_json::json!({ "to": unused, "as_of": source_version, "version": source_version }),
                StatusCode::BAD_REQUEST,
                "invalid_as_of",
            ),
        ] {
            let response = post_admin_json(&app, "/v0/admin/backup", "wkey", body.clone()).await;
            assert_eq!(response.status(), status, "{body}");
            let json = body_json(response).await;
            assert_eq!(json["code"], code, "{json}");
            if code == "restore_point_unavailable" {
                assert_eq!(
                    json["earliest"]["version"].as_u64(),
                    Some(earliest),
                    "{json}"
                );
                assert_eq!(json["latest"]["version"].as_u64(), Some(latest), "{json}");
            }
        }
        // None of them wrote anything.
        let (never_store, never_paths) = namidb_storage::parse_uri(&unused).unwrap();
        assert!(
            !namidb_storage::has_manifest_pointer(&never_store, &never_paths)
                .await
                .unwrap()
        );

        // Admin-only, and the page size is bounded.
        let response = get_admin_json(&app, "/v0/admin/restore-points", "rkey").await;
        assert_eq!(response.status(), StatusCode::FORBIDDEN);
        let response = get_admin_json(&app, "/v0/admin/restore-points?limit=0", "wkey").await;
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        assert_eq!(body_json(response).await["code"], "invalid_limit");
        let response = get_admin_json(&app, "/v0/admin/restore-points?limit=1001", "wkey").await;
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);

        std::fs::remove_dir_all(&scratch).ok();
    }

    /// Poll until a grouped write has staged rows and released the writer.
    async fn wait_until_staged(state: &AppState) {
        let started = std::time::Instant::now();
        loop {
            if state.writer.lock().await.pending_len() > 0 {
                return;
            }
            assert!(
                started.elapsed() < Duration::from_secs(5),
                "the write never staged"
            );
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    }

    /// Keep the committer's group window open, as a statement on its way to
    /// the group does (3.6): the adaptive window
    /// (`NAMIDB_GROUP_COMMIT_ADAPTIVE`, default on) is only waited out while
    /// some statement is arriving, so a lone test write would otherwise
    /// commit at once and the race under test (a flush, a discard, a BEGIN
    /// landing inside the window) would never happen. Drop it to end the
    /// window.
    pub(crate) fn hold_group_window(state: &AppState) -> group_gather::Arrival {
        state
            .group_commit
            .as_ref()
            .expect("group commit is on")
            .arrive()
    }

    async fn count_label(app: &Router, token: Option<&str>, label: &str) -> serde_json::Value {
        let response = post_cypher(
            app,
            token,
            &format!("MATCH (n:{label}) RETURN count(n) AS c"),
        )
        .await;
        assert_eq!(response.status(), StatusCode::OK);
        body_json(response).await["rows"][0]["c"].clone()
    }

    /// A grouped write that stages no mutation (a repeated MERGE, an empty
    /// UNWIND, a DELETE or SET matching nothing) has nothing to make durable.
    /// It must ACK at once. It used to register at LSN 0, the committer ran
    /// no commit for the empty batch, and the write answered 500 "group
    /// commit still in flight past the write timeout" at the deadline.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn grouped_noop_writes_ack_without_waiting_for_the_deadline() {
        let (store, paths) = namidb_storage::parse_uri("memory://group-noop").unwrap();
        let writer = WriterSession::open(store, paths).await.unwrap();
        let state = AppState::new(writer, Some("tok".into()), "group-noop".into())
            .with_group_commit(Duration::from_millis(5))
            .with_write_timeout(Duration::from_secs(10));
        state.spawn_group_committer();
        let app = build_router(state);

        for query in [
            "MERGE (n:X {i: 1})",
            // Matches the committed node and stages nothing.
            "MERGE (n:X {i: 1})",
            "UNWIND [] AS x CREATE (:X)",
            "MATCH (n:Nope) DELETE n",
            "MATCH (n:X {i: 2}) SET n.j = 1",
        ] {
            let response = tokio::time::timeout(
                Duration::from_secs(3),
                post_cypher(&app, Some("tok"), query),
            )
            .await
            .unwrap_or_else(|_| panic!("{query}: no ACK within 3 s (write deadline 10 s)"));
            let status = response.status();
            let json = body_json(response).await;
            assert_eq!(status, StatusCode::OK, "{query}: {json}");
        }
        assert_eq!(count_label(&app, Some("tok"), "X").await, 1);
    }

    /// A flush that commits the staged batch behind the committer's back
    /// (here called directly on the writer, as any lock holder could) must
    /// not strand the waiter: the committer's next pass finds the batch
    /// empty and ACKs every waiter the durable watermark covers.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn grouped_write_acks_when_a_flush_commits_its_rows_first() {
        let (store, paths) = namidb_storage::parse_uri("memory://group-flush").unwrap();
        let writer = WriterSession::open(store, paths).await.unwrap();
        // A wide window keeps the committer asleep while the flush runs.
        let state = AppState::new(writer, Some("tok".into()), "group-flush".into())
            .with_group_commit(Duration::from_millis(300))
            .with_write_timeout(Duration::from_secs(10));
        state.spawn_group_committer();
        let app = build_router(state.clone());
        let window = hold_group_window(&state);

        let write = {
            let app = app.clone();
            tokio::spawn(async move { post_cypher(&app, Some("tok"), "CREATE (:Fl {i: 1})").await })
        };
        wait_until_staged(&state).await;
        {
            let mut w = state.writer.lock().await;
            let schema = w.snapshot().manifest().manifest.schema.clone();
            w.flush(schema).await.unwrap();
            state.snapshot.store(w.owned_snapshot());
        }
        let response = tokio::time::timeout(Duration::from_secs(3), write)
            .await
            .expect("write not ACKed within 3 s after a flush committed its rows")
            .unwrap();
        let status = response.status();
        let json = body_json(response).await;
        assert_eq!(status, StatusCode::OK, "{json}");
        drop(window);
        assert_eq!(count_label(&app, Some("tok"), "Fl").await, 1);
    }

    /// `POST /v0/admin/flush` taking the writer inside the group window must
    /// commit and ACK the staged group first, not leave it to the deadline.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn admin_flush_acks_the_grouped_writes_it_commits() {
        let (store, paths) = namidb_storage::parse_uri("memory://group-admin-flush").unwrap();
        let writer = WriterSession::open(store, paths).await.unwrap();
        // The window is far longer than the asserted ACK bound, so only the
        // flush itself can answer the write in time.
        let state = AppState::new(writer, None, "group-admin-flush".into())
            .with_group_commit(Duration::from_secs(3))
            .with_write_timeout(Duration::from_secs(10));
        state.spawn_group_committer();
        let app = build_router(state.clone());
        // The window stays open until the ACK is checked.
        let window = hold_group_window(&state);

        let started = std::time::Instant::now();
        let write = {
            let app = app.clone();
            tokio::spawn(async move { post_cypher(&app, None, "CREATE (:Af)").await })
        };
        wait_until_staged(&state).await;
        let flush = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v0/admin/flush")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(flush.status(), StatusCode::OK);
        let response = tokio::time::timeout(Duration::from_secs(2), write)
            .await
            .expect("the flush committed the write; its ACK must not wait for the window")
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        assert!(started.elapsed() < Duration::from_secs(2));
        drop(window);
        assert_eq!(count_label(&app, None, "Af").await, 1);
    }

    /// Rows dropped before any commit made them durable (a discarded batch
    /// or a reopened session) must fail their write promptly, and a later
    /// commit at a higher LSN must never report them as committed. Before,
    /// such a waiter stayed registered at its LSN and the next group commit
    /// answered it 200 for rows that were never stored.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn grouped_write_whose_rows_are_dropped_fails_and_is_never_acked_ok() {
        for reopen in [false, true] {
            let uri = format!("memory://group-dropped-{reopen}");
            let (store, paths) = namidb_storage::parse_uri(&uri).unwrap();
            let writer = WriterSession::open(store, paths).await.unwrap();
            let state = AppState::new(writer, Some("tok".into()), "group-dropped".into())
                .with_group_commit(Duration::from_millis(300))
                .with_write_timeout(Duration::from_secs(10));
            state.spawn_group_committer();
            let app = build_router(state.clone());
            let window = hold_group_window(&state);

            let lost = {
                let app = app.clone();
                tokio::spawn(
                    async move { post_cypher(&app, Some("tok"), "CREATE (:Dx {i: 1})").await },
                )
            };
            wait_until_staged(&state).await;
            {
                let mut w = state.writer.lock().await;
                if reopen {
                    w.reopen().await.unwrap();
                } else {
                    assert_eq!(w.discard_batch(), 1);
                }
            }
            // A later write commits at a higher LSN than the dropped rows.
            let kept = post_cypher(&app, Some("tok"), "CREATE (:Dx {i: 2})").await;
            assert_eq!(kept.status(), StatusCode::OK, "reopen={reopen}");

            let response = tokio::time::timeout(Duration::from_secs(3), lost)
                .await
                .expect("a dropped write must fail promptly, not at the write deadline")
                .unwrap();
            let status = response.status();
            let json = body_json(response).await;
            assert_ne!(
                status,
                StatusCode::OK,
                "reopen={reopen}: dropped rows were ACKed: {json}"
            );
            assert!(
                json["error"]
                    .as_str()
                    .unwrap_or_default()
                    .contains("rolled back"),
                "reopen={reopen}: {json}"
            );
            // Not applied, so retry-safe: a 503 with a TransientError class.
            assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE, "reopen={reopen}");
            assert_eq!(json["code"], "write_rolled_back", "reopen={reopen}");
            assert_eq!(
                json["neo4j_code"], "Neo.TransientError.General.DatabaseUnavailable",
                "reopen={reopen}"
            );
            drop(window);
            assert_eq!(
                count_label(&app, Some("tok"), "Dx").await,
                1,
                "reopen={reopen}"
            );
        }
    }

    /// A periodic flush that takes the writer between a grouped write's
    /// staging and the committer must ACK that write, not leave it waiting.
    /// `flush` commits the staged batch itself; before the fix the committer
    /// then found an empty batch and the write answered "group commit still
    /// in flight past the write timeout" at the deadline although its row
    /// was durable. A group window far longer than the flush interval makes
    /// the flush win that race every time, and the ACK bound below the
    /// window shows the flush itself answers the write.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn periodic_flush_acks_a_grouped_write_it_commits() {
        let (store, _) = namidb_storage::parse_uri("memory://mt-group-flush").unwrap();
        let metrics = Metrics::new(env!("CARGO_PKG_VERSION"), Duration::ZERO);
        let registry = Arc::new(registry::NamespaceRegistry::new(
            store,
            String::new(),
            0,
            Duration::from_secs(3600),
            metrics.clone(),
            registry::MaintenanceConfig {
                group_commit_window: Duration::from_secs(3),
                flush_interval: Duration::from_millis(25),
                ..Default::default()
            },
        ));
        let write_timeout = Duration::from_secs(10);
        let shared = SharedAppState::new_with_memory(
            registry.clone(),
            Arc::new(AuthConfig::open()),
            metrics,
            Duration::ZERO,
            write_timeout,
            0,
            0,
            Duration::ZERO,
            0,
            0,
            Arc::new(memory::MemoryGovernor::new(0)),
            Duration::ZERO,
            "acme".to_string(),
        );
        let app = build_multi_tenant_router(shared);
        let post = |app: Router, query: &'static str| async move {
            app.oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/acme/v0/cypher")
                    .header("content-type", "application/json")
                    .body(Body::from(
                        serde_json::to_vec(&serde_json::json!({ "query": query })).unwrap(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap()
        };

        for _ in 0..3 {
            let started = std::time::Instant::now();
            let response = post(app.clone(), "CREATE (:F)").await;
            let elapsed = started.elapsed();
            let status = response.status();
            let json = body_json(response).await;
            assert_eq!(status, StatusCode::OK, "{json}");
            assert!(
                elapsed < Duration::from_secs(2),
                "the flush committed the write; its ACK must not wait for the group \
                 window or the deadline (took {elapsed:?})"
            );
        }
        let read = post(app.clone(), "MATCH (f:F) RETURN count(f) AS c").await;
        assert_eq!(body_json(read).await["rows"][0]["c"], 3);
    }

    /// RFC-034 group commit: N concurrent writes coalesce into fewer
    /// manifest commits (each `commit_batch` bumps the manifest version by
    /// exactly one — counting versions counts commits, no store
    /// instrumentation needed), every write ACKs only after durability, and
    /// an immediately following read sees all of them (RFC-021 RYOW).
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn grouped_writes_coalesce_commits_and_stay_readable() {
        let (store, paths) = namidb_storage::parse_uri("memory://group-commit").unwrap();
        let writer = WriterSession::open(store, paths).await.unwrap();
        let state = AppState::new(writer, Some("tok".into()), "group-commit".into())
            .with_group_commit(Duration::from_millis(5));
        state.spawn_group_committer();
        let app = build_router(state.clone());

        let v0 = state.snapshot.load().manifest().manifest.version;
        let mut handles = Vec::new();
        for i in 0..8 {
            let app = app.clone();
            handles.push(tokio::spawn(async move {
                post_cypher(&app, Some("tok"), &format!("CREATE (:G {{i: {i}}})")).await
            }));
        }
        for handle in handles {
            let response = handle.await.unwrap();
            assert_eq!(response.status(), StatusCode::OK);
        }
        // RYOW across the group: a read AFTER the last ACK sees every row.
        let response = post_cypher(&app, Some("tok"), "MATCH (g:G) RETURN count(g) AS c").await;
        assert_eq!(response.status(), StatusCode::OK);
        let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
        let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(json["rows"][0]["c"], 8, "{json}");
        // Coalescing: strictly fewer commits than writes.
        let v1 = state.snapshot.load().manifest().manifest.version;
        assert!(v1 > v0);
        assert!(
            v1 - v0 < 8,
            "8 writes must share commits under a 5 ms window, got {} commits",
            v1 - v0
        );
    }

    /// RFC-034 isolation (RFC-026): concurrent MERGEs on the same value in
    /// one group must yield exactly one node — the second stager's read
    /// sub-plan sees the first's staged rows through the overlay.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn grouped_concurrent_merges_yield_one_node() {
        let (store, paths) = namidb_storage::parse_uri("memory://group-merge").unwrap();
        let writer = WriterSession::open(store, paths).await.unwrap();
        let state = AppState::new(writer, Some("tok".into()), "group-merge".into())
            .with_group_commit(Duration::from_millis(5));
        state.spawn_group_committer();
        let app = build_router(state);

        let merge = |app: Router| async move {
            post_cypher(&app, Some("tok"), "MERGE (u:U {email: 'x@x'})").await
        };
        let (a, b) = tokio::join!(merge(app.clone()), merge(app.clone()));
        assert_eq!(a.status(), StatusCode::OK);
        assert_eq!(b.status(), StatusCode::OK);
        let response = post_cypher(&app, Some("tok"), "MATCH (u:U) RETURN count(u) AS c").await;
        let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
        let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(json["rows"][0]["c"], 1, "{json}");
    }

    /// A statement failure under group commit rolls back alone: the failed
    /// request's rows vanish, concurrent successful writes commit.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn grouped_statement_failure_rolls_back_alone() {
        let (store, paths) = namidb_storage::parse_uri("memory://group-fail").unwrap();
        let writer = WriterSession::open(store, paths).await.unwrap();
        let state = AppState::new(writer, Some("tok".into()), "group-fail".into())
            .with_group_commit(Duration::from_millis(5));
        state.spawn_group_committer();
        let app = build_router(state);

        let good = post_cypher(&app, Some("tok"), "CREATE (:F {ok: 1})");
        // Stages a node, then fails evaluating 1/0 — the whole statement
        // must roll back without touching the concurrent good write.
        let bad = post_cypher(
            &app,
            Some("tok"),
            "CREATE (:F {ok: 0}) WITH 1/0 AS x RETURN x",
        );
        let (good, bad) = tokio::join!(good, bad);
        assert_eq!(good.status(), StatusCode::OK);
        assert_eq!(bad.status(), StatusCode::BAD_REQUEST);
        let response = post_cypher(&app, Some("tok"), "MATCH (f:F) RETURN f.ok AS ok").await;
        let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
        let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(
            json["rows"],
            serde_json::json!([{ "ok": 1 }]),
            "only the good write may be durable: {json}"
        );
    }

    /// RFC-034 shared fate: when the group's pointer CAS fails, every
    /// waiter receives the SAME error, none of the group's rows are
    /// durable, and the writer keeps serving once the store heals.
    #[derive(Debug)]
    struct FailingCasStore {
        inner: Arc<dyn object_store::ObjectStore>,
        fail_cas: std::sync::atomic::AtomicBool,
    }

    impl std::fmt::Display for FailingCasStore {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            write!(f, "FailingCasStore({})", self.inner)
        }
    }

    #[async_trait::async_trait]
    impl object_store::ObjectStore for FailingCasStore {
        async fn put_opts(
            &self,
            location: &object_store::path::Path,
            payload: object_store::PutPayload,
            opts: object_store::PutOptions,
        ) -> object_store::Result<object_store::PutResult> {
            if self.fail_cas.load(std::sync::atomic::Ordering::SeqCst)
                && location.as_ref().contains("pointer/")
            {
                return Err(object_store::Error::Generic {
                    store: "FailingCasStore",
                    source: "injected pointer CAS failure".into(),
                });
            }
            self.inner.put_opts(location, payload, opts).await
        }

        async fn put_multipart_opts(
            &self,
            location: &object_store::path::Path,
            opts: object_store::PutMultipartOptions,
        ) -> object_store::Result<Box<dyn object_store::MultipartUpload>> {
            self.inner.put_multipart_opts(location, opts).await
        }

        async fn get_opts(
            &self,
            location: &object_store::path::Path,
            options: object_store::GetOptions,
        ) -> object_store::Result<object_store::GetResult> {
            self.inner.get_opts(location, options).await
        }

        fn list(
            &self,
            prefix: Option<&object_store::path::Path>,
        ) -> futures::stream::BoxStream<'static, object_store::Result<object_store::ObjectMeta>>
        {
            self.inner.list(prefix)
        }

        async fn list_with_delimiter(
            &self,
            prefix: Option<&object_store::path::Path>,
        ) -> object_store::Result<object_store::ListResult> {
            self.inner.list_with_delimiter(prefix).await
        }

        async fn copy_opts(
            &self,
            from: &object_store::path::Path,
            to: &object_store::path::Path,
            options: object_store::CopyOptions,
        ) -> object_store::Result<()> {
            self.inner.copy_opts(from, to, options).await
        }

        fn delete_stream(
            &self,
            locations: futures::stream::BoxStream<
                'static,
                object_store::Result<object_store::path::Path>,
            >,
        ) -> futures::stream::BoxStream<'static, object_store::Result<object_store::path::Path>>
        {
            self.inner.delete_stream(locations)
        }
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn grouped_cas_failure_shares_fate_and_recovers() {
        let failing = Arc::new(FailingCasStore {
            inner: Arc::new(object_store::memory::InMemory::new()),
            fail_cas: std::sync::atomic::AtomicBool::new(false),
        });
        let paths = namidb_storage::NamespacePaths::new(
            "tenants",
            namidb_core::id::NamespaceId::new("group-cas").unwrap(),
        );
        let writer =
            WriterSession::open(failing.clone() as Arc<dyn object_store::ObjectStore>, paths)
                .await
                .unwrap();
        let state = AppState::new(writer, Some("tok".into()), "group-cas".into())
            .with_group_commit(Duration::from_millis(5));
        state.spawn_group_committer();
        let app = build_router(state);

        // Sanity: a grouped write commits while the store is healthy.
        let ok = post_cypher(&app, Some("tok"), "CREATE (:S {phase: 'before'})").await;
        let status = ok.status();
        if status != StatusCode::OK {
            panic!("sanity write failed: {status} {:?}", body_json(ok).await);
        }

        // Fail the pointer CAS: the whole group must fail together.
        failing
            .fail_cas
            .store(true, std::sync::atomic::Ordering::SeqCst);
        let w1 = post_cypher(&app, Some("tok"), "CREATE (:S {phase: 'doomed1'})");
        let w2 = post_cypher(&app, Some("tok"), "CREATE (:S {phase: 'doomed2'})");
        let (r1, r2) = tokio::join!(w1, w2);
        assert!(!r1.status().is_success(), "shared fate: {:?}", r1.status());
        assert!(!r2.status().is_success(), "shared fate: {:?}", r2.status());
        let b1 = body_json(r1).await;
        let b2 = body_json(r2).await;
        assert_eq!(b1, b2, "every waiter must receive the SAME group error");
        assert!(
            b1["error"]
                .as_str()
                .unwrap()
                .contains("injected pointer CAS failure"),
            "{b1}"
        );

        // Nothing from the failed group is durable or visible.
        let read = post_cypher(
            &app,
            Some("tok"),
            "MATCH (s:S) RETURN s.phase AS phase ORDER BY phase",
        )
        .await;
        let json = body_json(read).await;
        assert_eq!(
            json["rows"],
            serde_json::json!([{ "phase": "before" }]),
            "{json}"
        );

        // Heal the store: the namespace must SELF-heal — no restart. The
        // committer's recovery (reopen attempts, degraded health) may still
        // be settling right after the heal, so assert convergence within a
        // bounded window rather than first-write success.
        failing
            .fail_cas
            .store(false, std::sync::atomic::Ordering::SeqCst);
        let mut healed = false;
        for _ in 0..50 {
            let ok = post_cypher(&app, Some("tok"), "CREATE (:S {phase: 'after'})").await;
            if ok.status() == StatusCode::OK {
                healed = true;
                break;
            }
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
        assert!(healed, "writes must recover after the store heals");
        let read = post_cypher(
            &app,
            Some("tok"),
            "MATCH (s:S) RETURN s.phase AS phase ORDER BY phase",
        )
        .await;
        let json = body_json(read).await;
        assert_eq!(
            json["rows"],
            serde_json::json!([{ "phase": "after" }, { "phase": "before" }]),
            "the doomed group must stay gone after recovery: {json}"
        );
    }

    /// A read-only token may not trigger a backup (same gate as flush).
    #[tokio::test]
    async fn admin_backup_forbids_read_only_tokens() {
        let scratch = std::env::temp_dir().join(format!("namidb-backup-ro-{}", std::process::id()));
        std::fs::create_dir_all(&scratch).unwrap();
        let prefix = format!("file://{}", scratch.display());

        let tokens_path = std::env::temp_dir().join(format!(
            "namidb-backup-ro-tokens-{}.json",
            std::process::id()
        ));
        std::fs::write(&tokens_path, ROLE_TOKENS).unwrap();
        let auth = crate::auth::AuthConfig::load_file(&tokens_path).unwrap();
        std::fs::remove_file(&tokens_path).ok();

        let (store, paths) = namidb_storage::parse_uri("memory://backup-ro").unwrap();
        let writer = WriterSession::open(store.clone(), paths.clone())
            .await
            .unwrap();
        let state = AppState::new(writer, None, "backup-ro".into())
            .with_auth(Arc::new(auth))
            .with_backup(store, paths, prefix);
        let app = build_router(state);

        let response = post_admin_json(
            &app,
            "/v0/admin/backup",
            "rkey",
            serde_json::json!({ "to": "memory://x" }),
        )
        .await;
        assert_eq!(response.status(), StatusCode::FORBIDDEN);
        let json = body_json(response).await;
        assert!(
            json["error"].as_str().unwrap().contains("read-only"),
            "{json}"
        );
        std::fs::remove_dir_all(&scratch).ok();
    }

    #[tokio::test]
    async fn catalog_cache_reuses_until_version_changes() {
        let (store, paths) = namidb_storage::parse_uri("memory://test-catalog-cache").unwrap();
        let writer = WriterSession::open(store, paths).await.unwrap();
        let state = AppState::new(writer, None, "test".into());

        let m0 = state.snapshot.load().manifest().manifest.clone();
        let c1 = state.catalog_for(&m0);
        let c2 = state.catalog_for(&m0);
        assert!(
            Arc::ptr_eq(&c1, &c2),
            "same manifest version must reuse the cached catalog"
        );

        // A higher version forces a rebuild (a distinct Arc), then caches it.
        let mut m1 = (*m0).clone();
        m1.version += 1;
        let c3 = state.catalog_for(&m1);
        assert!(
            !Arc::ptr_eq(&c1, &c3),
            "a new manifest version must rebuild the catalog"
        );
        let c4 = state.catalog_for(&m1);
        assert!(Arc::ptr_eq(&c3, &c4));
    }

    #[tokio::test]
    async fn write_stall_for_respects_threshold() {
        // RFC-027 P5 backpressure decision. Disabled by default.
        let (store, paths) = namidb_storage::parse_uri("memory://test-stall-off").unwrap();
        let off = AppState::new(
            WriterSession::open(store, paths).await.unwrap(),
            None,
            "t".into(),
        );
        assert!(
            off.write_stall_for(1_000, usize::MAX).is_none(),
            "disabled: never stalls"
        );

        // Enabled: stall only at or above the threshold.
        let (store2, paths2) = namidb_storage::parse_uri("memory://test-stall-on").unwrap();
        let on = AppState::new(
            WriterSession::open(store2, paths2).await.unwrap(),
            None,
            "t".into(),
        )
        .with_write_stall(8, Duration::from_millis(50));
        assert_eq!(on.write_stall_for(7, 0), None, "below threshold");
        assert_eq!(
            on.write_stall_for(8, 0),
            Some(Duration::from_millis(50)),
            "at threshold"
        );
        assert_eq!(
            on.write_stall_for(99, 0),
            Some(Duration::from_millis(50)),
            "above threshold"
        );

        // Byte backstop: stalls at/above the memtable threshold even when the
        // L0 stall never trips, with the fixed fallback delay when no
        // write_stall_delay is configured.
        let (store3, paths3) = namidb_storage::parse_uri("memory://test-stall-bytes").unwrap();
        let bytes_only = AppState::new(
            WriterSession::open(store3, paths3).await.unwrap(),
            None,
            "t".into(),
        )
        .with_memtable_thresholds(0, 1024);
        assert_eq!(bytes_only.write_stall_for(0, 1023), None, "below bytes");
        assert_eq!(
            bytes_only.write_stall_for(0, 1024),
            Some(Duration::from_millis(20)),
            "byte backstop with default delay"
        );
    }

    /// Production wedge on 3.4.1: a flush that could not install (a search
    /// index at its segment ceiling) left an embedding backfill growing the
    /// memtable past the stall threshold, where writes were only delayed,
    /// until the anonymous heap held the process at its memory ceiling and
    /// every query was rejected. Past twice the stall threshold a write now
    /// waits for a flush and fails as a writer-busy timeout instead.
    #[tokio::test]
    async fn a_full_memtable_holds_writes_until_a_flush_makes_room() {
        let (store, paths) = namidb_storage::parse_uri("memory://test-memtable-hard").unwrap();
        let state = AppState::new(
            WriterSession::open(store, paths).await.unwrap(),
            None,
            "t".into(),
        )
        .with_memtable_thresholds(0, 256)
        .with_writer_lock_timeout(Duration::from_millis(200));
        let hard = memtable_hard_bytes(state.memtable_stall_bytes);
        assert_eq!(hard, 512);
        {
            let mut w = state
                .lock_writer_for_write(WriterLockKind::Http)
                .await
                .expect("an empty memtable admits the write");
            let mut properties = std::collections::BTreeMap::new();
            properties.insert(
                "embedding".to_string(),
                namidb_core::value::Value::Vec(vec![0.5; 256]),
            );
            while w.memtable_bytes() < hard {
                w.upsert_node(
                    "P",
                    namidb_core::id::NodeId::new(),
                    &namidb_storage::NodeWriteRecord {
                        properties: properties.clone(),
                        schema_version: 1,
                        ..Default::default()
                    },
                )
                .unwrap();
                w.commit_batch().await.unwrap();
            }
            // Publish the gauge as the write path does after a commit.
            let _ = state.after_commit_backpressure(&w);
        }
        // No flush task runs here, so nothing makes room: the write times out
        // (a retryable writer-busy answer) and leaves the flush nudged.
        let started = std::time::Instant::now();
        assert!(state
            .lock_writer_for_write(WriterLockKind::Http)
            .await
            .is_none());
        assert!(started.elapsed() >= Duration::from_millis(200));
        // An explicit transaction's BEGIN waits for room like a write; schema
        // DDL is not held back, so an index can still be dropped.
        assert!(state
            .lock_writer_owned_for_write(WriterLockKind::BoltTransaction)
            .await
            .is_none());
        assert!(state
            .lock_writer_bounded(WriterLockKind::Http)
            .await
            .is_some());
        tokio::time::timeout(Duration::from_secs(1), state.flush_notify.notified())
            .await
            .expect("a held-back write must wake the flush");
        // The flush lock itself is not bounded by the memtable.
        {
            let mut w = state.writer.lock().await;
            let schema = w.snapshot().manifest().manifest.schema.clone();
            w.flush(schema).await.unwrap();
            assert!(w.memtable_bytes() < hard);
            let _ = state.after_commit_backpressure(&w);
        }
        assert!(state
            .lock_writer_for_write(WriterLockKind::Http)
            .await
            .is_some());
        assert!(state
            .lock_writer_owned_for_write(WriterLockKind::BoltTransaction)
            .await
            .is_some());
    }

    /// A serial writer only noticed the soft L0 stall as a short delay, so
    /// L0 grew without bound while compaction could not keep up. At the hard
    /// L0 bound a data write waits, without the writer, for compaction to
    /// drain L0, answers the retryable writer-busy timeout when it does not,
    /// and runs once a merge brings L0 back under the bound.
    #[tokio::test]
    async fn an_l0_backlog_at_the_hard_bound_holds_writes_until_compaction_drains_it() {
        let (store, paths) = namidb_storage::parse_uri("memory://test-l0-hard").unwrap();
        let state = AppState::new(
            WriterSession::open(store, paths).await.unwrap(),
            None,
            "t".into(),
        );
        const HARD_L0: usize = 3;
        {
            let mut w = state.writer.lock().await;
            for i in 0..HARD_L0 {
                let mut properties = std::collections::BTreeMap::new();
                properties.insert("n".to_string(), namidb_core::value::Value::I64(i as i64));
                w.upsert_node(
                    "P",
                    namidb_core::id::NodeId::new(),
                    &namidb_storage::NodeWriteRecord {
                        properties,
                        schema_version: 1,
                        ..Default::default()
                    },
                )
                .unwrap();
                w.commit_batch().await.unwrap();
                let schema = w.snapshot().manifest().manifest.schema.clone();
                w.flush(schema).await.unwrap();
            }
            assert_eq!(w.max_l0_bucket_len(), HARD_L0);
        }
        let (waited_before, refused_before) = write_hard_stall_stats();
        let started = std::time::Instant::now();
        let refused = lock_writer_with_room(
            &state.writer,
            Duration::from_millis(300),
            0,
            HARD_L0,
            &state.flush_notify,
        )
        .await;
        assert!(refused.is_none(), "a write at the hard L0 bound is refused");
        assert!(started.elapsed() >= Duration::from_millis(300));
        assert!(write_hard_stall_stats().1 > refused_before);
        tokio::time::timeout(Duration::from_secs(1), state.flush_notify.notified())
            .await
            .expect("a held-back write must wake the flush loop, which requests compaction");
        // DDL and maintenance are not held back.
        assert!(state
            .lock_writer_bounded(WriterLockKind::Http)
            .await
            .is_some());

        // A merge that lands while the write waits lets it through.
        let writer = Arc::clone(&state.writer);
        let compactor = tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(200)).await;
            let mut w = writer.lock().await;
            let schema = w.snapshot().manifest().manifest.schema.clone();
            w.compact_l0(&schema).await.unwrap();
        });
        let admitted = lock_writer_with_room(
            &state.writer,
            Duration::from_secs(10),
            0,
            HARD_L0,
            &state.flush_notify,
        )
        .await;
        assert!(admitted.is_some(), "the write runs once L0 is drained");
        assert!(admitted.unwrap().max_l0_bucket_len() < HARD_L0);
        compactor.await.unwrap();
        assert!(write_hard_stall_stats().0 > waited_before);

        // A bound of zero is the 3.5.4 behaviour: no L0 wait at all.
        assert!(lock_writer_with_room(
            &state.writer,
            Duration::from_millis(50),
            0,
            0,
            &state.flush_notify
        )
        .await
        .is_some());
    }

    /// Flush `files` one-node L0 SSTs (label `P`) under the writer lock.
    async fn flush_l0_files(writer: &tokio::sync::Mutex<WriterSession>, files: usize) {
        let mut w = writer.lock().await;
        for i in 0..files {
            let mut properties = std::collections::BTreeMap::new();
            properties.insert("n".to_string(), namidb_core::value::Value::I64(i as i64));
            w.upsert_node(
                "P",
                namidb_core::id::NodeId::new(),
                &namidb_storage::NodeWriteRecord {
                    properties,
                    schema_version: 1,
                    ..Default::default()
                },
            )
            .unwrap();
            w.commit_batch().await.unwrap();
            let schema = w.snapshot().manifest().manifest.schema.clone();
            w.flush(schema).await.unwrap();
        }
    }

    /// The hard L0 bound is armed only where a reactive pass fires at or
    /// below it, from the resolved settings, and a bare state has it off.
    #[tokio::test]
    async fn the_l0_hard_bound_is_resolved_from_the_compaction_settings() {
        let tick = Duration::from_secs(1);
        assert_eq!(effective_write_hard_stall_l0(64, tick, 8), 64);
        assert_eq!(effective_write_hard_stall_l0(64, tick, 64), 64);
        assert_eq!(
            effective_write_hard_stall_l0(64, tick, 65),
            0,
            "trigger above"
        );
        assert_eq!(
            effective_write_hard_stall_l0(64, tick, 0),
            0,
            "reactive off"
        );
        assert_eq!(
            effective_write_hard_stall_l0(64, Duration::ZERO, 8),
            0,
            "no flush loop"
        );
        assert_eq!(
            effective_write_hard_stall_l0(0, tick, 8),
            0,
            "configured off"
        );

        let (store, paths) = namidb_storage::parse_uri("memory://test-l0-hard-bare").unwrap();
        let state = AppState::new(
            WriterSession::open(store, paths).await.unwrap(),
            None,
            "t".into(),
        )
        .with_writer_lock_timeout(Duration::from_millis(200));
        assert_eq!(state.write_hard_stall_l0, 0);
        flush_l0_files(&state.writer, 3).await;
        assert!(state
            .lock_writer_for_write(WriterLockKind::Http)
            .await
            .is_some());
        let state = state.with_write_hard_stall_l0(3);
        assert!(state
            .lock_writer_for_write(WriterLockKind::Http)
            .await
            .is_none());
    }

    /// An HTTP write held at the L0 bound waits in its handler: when the
    /// client leaves (a disconnect, a request timeout) the wait ends with
    /// it, and the write does not run later, after its client has already
    /// sent it again, once compaction drains L0.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn an_http_write_whose_client_left_at_the_l0_bound_never_runs() {
        const HARD_L0: usize = 3;
        let (store, paths) = namidb_storage::parse_uri("memory://test-l0-hard-abandoned").unwrap();
        let state = AppState::new(
            WriterSession::open(store, paths).await.unwrap(),
            None,
            "t".into(),
        )
        .with_write_hard_stall_l0(HARD_L0)
        .with_writer_lock_timeout(Duration::from_secs(20));
        flush_l0_files(&state.writer, HARD_L0).await;
        let app = build_router(state.clone());
        let abandoned_before = write_waits_abandoned();
        let held = tokio::time::timeout(
            Duration::from_millis(500),
            post_json(
                &app,
                "/v0/cypher",
                serde_json::json!({ "query": "CREATE (:Gone {k: 1}) RETURN 1 AS ok" }),
            ),
        )
        .await;
        assert!(held.is_err(), "the write is held at the bound");
        assert!(write_waits_abandoned() > abandoned_before);
        {
            let mut w = state.writer.lock().await;
            let schema = w.snapshot().manifest().manifest.schema.clone();
            w.compact_l0(&schema).await.unwrap();
            assert!(w.max_l0_bucket_len() < HARD_L0);
        }
        // Several polls of a waiter that would still be there.
        tokio::time::sleep(Duration::from_millis(1500)).await;
        let (status, body) = post_json(
            &app,
            "/v0/cypher",
            serde_json::json!({ "query": "MATCH (n:Gone) RETURN count(n) AS c" }),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{body}");
        assert!(body.contains("\"c\":0"), "the abandoned write ran: {body}");
    }

    /// 3.8: a write refused at the L0 hard bound
    /// says so (`code: "write_stall_l0"`) with a `Retry-After` from the
    /// running pass, and a held write wakes the flush loop once, not every
    /// poll.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_write_refused_at_the_l0_bound_says_so_and_wakes_the_flush_loop_once() {
        const HARD_L0: usize = 3;
        let (store, paths) = namidb_storage::parse_uri("memory://test-l0-stall-refusal").unwrap();
        let state = AppState::new(
            WriterSession::open(store, paths).await.unwrap(),
            None,
            "t".into(),
        )
        .with_write_hard_stall_l0(HARD_L0)
        .with_writer_lock_timeout(Duration::from_millis(1500));
        flush_l0_files(&state.writer, HARD_L0).await;
        {
            let w = state.writer.lock().await;
            state.snapshot.store(w.owned_snapshot());
        }

        // Count the flush-loop wakes of one held write.
        let wakes = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let counter = {
            let state = state.clone();
            let wakes = Arc::clone(&wakes);
            tokio::spawn(async move {
                loop {
                    state.flush_notify.notified().await;
                    wakes.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                }
            })
        };
        tokio::task::yield_now().await;
        let refused = lock_writer_with_room(
            &state.writer,
            Duration::from_millis(1500),
            0,
            HARD_L0,
            &state.flush_notify,
        )
        .await;
        assert!(refused.is_none());
        tokio::time::sleep(Duration::from_millis(50)).await;
        counter.abort();
        assert_eq!(
            wakes.load(std::sync::atomic::Ordering::SeqCst),
            1,
            "about six polls, one wake"
        );

        // The refusal names the stall, with the overload default before any
        // pass was measured...
        let response =
            write_refusal_response(&state.snapshot, HARD_L0, &state.compaction_scheduler);
        assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(
            response.headers()[axum::http::header::RETRY_AFTER],
            OVERLOAD_RETRY_AFTER_SECS.to_string().as_str()
        );
        let body = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .unwrap();
        let body: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(body["code"], "write_stall_l0");
        assert_eq!(body["l0_files"], HARD_L0);
        // ...and the writer-busy 503 below the bound.
        let response =
            write_refusal_response(&state.snapshot, HARD_L0 + 1, &state.compaction_scheduler);
        let body = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .unwrap();
        assert!(String::from_utf8_lossy(&body).contains("writer is busy"));

        // Through HTTP.
        let app = build_router(state.clone());
        let (status, body) = post_json(
            &app,
            "/v0/cypher",
            serde_json::json!({ "query": "CREATE (:Held {k: 1}) RETURN 1 AS ok" }),
        )
        .await;
        assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE, "{body}");
        assert!(body.contains("write_stall_l0"), "{body}");
    }

    #[tokio::test]
    async fn byte_threshold_nudges_flush_and_publishes_gauge() {
        // A committed write at/above `memtable_flush_bytes` must leave a
        // stored permit on `flush_notify` (so the flush task's next
        // `notified()` resolves immediately instead of waiting out the
        // interval) and publish the lock-free gauge health reads.
        let (store, paths) = namidb_storage::parse_uri("memory://test-bytes-flush").unwrap();
        let state = AppState::new(
            WriterSession::open(store, paths).await.unwrap(),
            None,
            "t".into(),
        )
        .with_memtable_thresholds(1, 0);
        {
            let mut w = state.writer.lock().await;
            w.upsert_node(
                "P",
                namidb_core::id::NodeId::new(),
                &namidb_storage::NodeWriteRecord {
                    properties: std::collections::BTreeMap::new(),
                    schema_version: 1,
                    ..Default::default()
                },
            )
            .unwrap();
            w.commit_batch().await.unwrap();
            let stall = state.after_commit_backpressure(&w);
            assert!(stall.is_none(), "no stall threshold configured");
        }
        tokio::time::timeout(Duration::from_secs(1), state.flush_notify.notified())
            .await
            .expect("the byte trigger must have nudged the flush task");
        assert!(
            state
                .memtable_bytes_gauge
                .load(std::sync::atomic::Ordering::Relaxed)
                > 0,
            "gauge must reflect the committed bytes"
        );
    }

    #[tokio::test]
    async fn bounded_writer_lock_returns_503_when_held() {
        // A write queued behind a held writer lock must fail fast with 503
        // once the configured bound elapses — request queues stay bounded
        // behind a stuck or long-held writer.
        let (store, paths) = namidb_storage::parse_uri("memory://test-lock-timeout").unwrap();
        let writer = WriterSession::open(store, paths).await.unwrap();
        let state = AppState::new(writer, None, "test".into())
            .with_writer_lock_timeout(Duration::from_millis(50));
        let app = build_router(state.clone());

        // Hold the lock as a stand-in for a stuck/long transaction.
        let guard = state.writer.lock().await;
        let resp = post_cypher(&app, None, "CREATE (:P {n: 1}) RETURN 1").await;
        assert_eq!(resp.status(), StatusCode::SERVICE_UNAVAILABLE);
        drop(guard);

        // Released: the same write succeeds.
        let resp = post_cypher(&app, None, "CREATE (:P {n: 1}) RETURN 1").await;
        assert_eq!(resp.status(), StatusCode::OK);
    }

    #[tokio::test]
    async fn health_returns_ok() {
        let app = fixture(None).await;
        let resp = app
            .oneshot(
                Request::builder()
                    .uri("/v0/health")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let body = to_bytes(resp.into_body(), 1024).await.unwrap();
        let v: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(v["status"], "ok");
        assert_eq!(v["namespace"], "test");
        assert_eq!(v["writer"], "ok");
    }

    /// GET /v0/health; return `(status, body)`.
    async fn get_health(app: &Router) -> (StatusCode, serde_json::Value) {
        let resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/v0/health")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        let status = resp.status();
        let body = serde_json::from_slice(&to_bytes(resp.into_body(), 4096).await.unwrap())
            .unwrap_or(serde_json::Value::Null);
        (status, body)
    }

    /// Regression for the fenced-writer dead end: a second `WriterSession`
    /// against the same store fences the server's writer; the failing write
    /// must trigger the automatic reopen so the NEXT write succeeds — no
    /// restart, no operator intervention.
    #[tokio::test]
    async fn write_path_recovers_after_writer_is_fenced() {
        let (store, paths) = namidb_storage::parse_uri("memory://fence-recover").unwrap();
        let writer = WriterSession::open(store.clone(), paths.clone())
            .await
            .unwrap();
        let state = AppState::new(writer, None, "fence-recover".into());
        let app = build_router(state);

        // Seed a committed record that must survive the recovery.
        let seed = post_cypher(&app, None, "CREATE (:Person {name: 'Alice'}) RETURN 1").await;
        assert_eq!(seed.status(), StatusCode::OK);

        // An interloper claims the namespace, fencing the server's writer.
        let interloper = WriterSession::open(store, paths).await.unwrap();
        drop(interloper);

        // The next write hits the fence and fails…
        let fenced = post_cypher(&app, None, "CREATE (:Person {name: 'Bob'}) RETURN 1").await;
        assert_eq!(fenced.status(), StatusCode::INTERNAL_SERVER_ERROR);

        // …but the failure ran the reopen, so a subsequent write succeeds.
        let recovered = post_cypher(&app, None, "CREATE (:Person {name: 'Cara'}) RETURN 1").await;
        assert_eq!(
            recovered.status(),
            StatusCode::OK,
            "the write path must recover automatically after a fence"
        );

        // Committed data survived; the fenced (never-ACKed) write did not
        // resurrect through the reopen's WAL replay.
        let read = post_cypher(&app, None, "MATCH (p:Person) RETURN p.name AS name").await;
        let body: serde_json::Value =
            serde_json::from_slice(&to_bytes(read.into_body(), 65536).await.unwrap()).unwrap();
        let names: Vec<&str> = body["rows"]
            .as_array()
            .unwrap()
            .iter()
            .map(|r| r["name"].as_str().unwrap())
            .collect();
        assert!(names.contains(&"Alice"), "committed row lost: {names:?}");
        assert!(names.contains(&"Cara"), "post-recovery row lost: {names:?}");
        assert!(
            !names.contains(&"Bob"),
            "never-ACKed row must not resurrect: {names:?}"
        );

        // Readiness is green again after the recovery.
        let (status, health) = get_health(&app).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(health["writer"], "ok");
    }

    /// A namespace at its own read cap is rejected after the admission
    /// window with a message naming the per-namespace knob, while another
    /// namespace on the same registry is still admitted.
    #[tokio::test(start_paused = true)]
    async fn namespace_query_gate_caps_one_namespace_only() {
        let (store, _) = namidb_storage::parse_uri("memory://mt-query-gate").unwrap();
        let metrics = Metrics::new(env!("CARGO_PKG_VERSION"), Duration::ZERO);
        let registry = Arc::new(registry::NamespaceRegistry::new(
            store,
            String::new(),
            0,
            Duration::from_secs(3600),
            metrics.clone(),
            registry::MaintenanceConfig {
                max_concurrent_queries_per_namespace: 1,
                ..Default::default()
            },
        ));
        let shared = SharedAppState::new_with_memory(
            registry.clone(),
            Arc::new(AuthConfig::open()),
            metrics,
            Duration::ZERO,
            Duration::ZERO,
            0,
            0,
            Duration::ZERO,
            0,
            0,
            Arc::new(memory::MemoryGovernor::new(0)),
            Duration::ZERO,
            "busy".to_string(),
        );
        let app = build_multi_tenant_router(shared);
        let read = |uri: &'static str| {
            let app = app.clone();
            async move {
                let resp = app
                    .oneshot(
                        Request::builder()
                            .method("POST")
                            .uri(uri)
                            .header("content-type", "application/json")
                            .body(Body::from(
                                // Touches storage: a storage-free read
                                // skips the gate (3.6 fw2).
                                r#"{"query":"MATCH (q:Q) RETURN count(q) AS one"}"#,
                            ))
                            .unwrap(),
                    )
                    .await
                    .unwrap();
                let status = resp.status();
                let body = axum::body::to_bytes(resp.into_body(), usize::MAX)
                    .await
                    .unwrap();
                (status, String::from_utf8_lossy(&body).into_owned())
            }
        };

        let busy = registry.get_or_open("busy").await.unwrap();
        let _held = busy
            .query_gate
            .clone()
            .expect("the registry must build the namespace gate")
            .acquire_owned()
            .await
            .unwrap();
        let (status, body) = read("/busy/v0/cypher").await;
        assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE, "{body}");
        assert!(body.contains(PER_NAMESPACE_QUERIES_ENV), "{body}");
        let (status, body) = read("/quiet/v0/cypher").await;
        assert_eq!(status, StatusCode::OK, "{body}");
    }

    /// `--fence-policy=yield`: once another writer claims the namespace the
    /// server stops writing and reports degraded instead of reopening, so
    /// the new owner is not fenced back.
    #[tokio::test]
    async fn write_path_yields_when_fence_policy_is_yield() {
        let (store, paths) = namidb_storage::parse_uri("memory://fence-yield").unwrap();
        let writer = WriterSession::open(store.clone(), paths.clone())
            .await
            .unwrap();
        let state = AppState::new(writer, None, "fence-yield".into())
            .with_fence_policy(recovery::FencePolicy::Yield);
        let app = build_router(state);
        let seed = post_cypher(&app, None, "CREATE (:Person {name: 'Alice'}) RETURN 1").await;
        assert_eq!(seed.status(), StatusCode::OK);

        let ms = ManifestStore::new(store.clone(), paths.clone());
        let _owner = WriterSession::open(store, paths).await.unwrap();
        let owner_epoch = ms.load_current().await.unwrap().manifest.epoch;

        for name in ["Bob", "Cara"] {
            let resp = post_cypher(
                &app,
                None,
                &format!("CREATE (:Person {{name: '{name}'}}) RETURN 1"),
            )
            .await;
            assert_ne!(
                resp.status(),
                StatusCode::OK,
                "a yielded writer must not commit"
            );
        }
        assert_eq!(
            ms.load_current().await.unwrap().manifest.epoch,
            owner_epoch,
            "the yielded writer must not fence the new owner"
        );
        let (status, health) = get_health(&app).await;
        assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(health["writer"], "degraded");
    }

    /// `ObjectStore` wrapper that, while enabled, fails any PUT of a manifest
    /// body that does not already exist. An existing body still surfaces the
    /// real `AlreadyExists` (the fence signal), while every `claim_writer`
    /// (i.e. every reopen attempt) fails cleanly without leaving an orphan
    /// body — so the writer stays broken until the fault is lifted.
    #[derive(Debug)]
    struct BrokenClaimStore {
        inner: Arc<dyn object_store::ObjectStore>,
        fail_new_manifest_bodies: std::sync::atomic::AtomicBool,
    }

    impl BrokenClaimStore {
        fn new(inner: Arc<dyn object_store::ObjectStore>) -> Self {
            Self {
                inner,
                fail_new_manifest_bodies: std::sync::atomic::AtomicBool::new(false),
            }
        }
        fn set_broken(&self, broken: bool) {
            self.fail_new_manifest_bodies
                .store(broken, std::sync::atomic::Ordering::SeqCst);
        }
    }

    impl std::fmt::Display for BrokenClaimStore {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            write!(f, "BrokenClaimStore({})", self.inner)
        }
    }

    #[async_trait::async_trait]
    impl object_store::ObjectStore for BrokenClaimStore {
        async fn put_opts(
            &self,
            location: &object_store::path::Path,
            payload: object_store::PutPayload,
            opts: object_store::PutOptions,
        ) -> object_store::Result<object_store::PutResult> {
            use object_store::ObjectStoreExt as _;
            if self
                .fail_new_manifest_bodies
                .load(std::sync::atomic::Ordering::SeqCst)
                && location.as_ref().contains("manifest/v")
                && matches!(
                    self.inner.head(location).await,
                    Err(object_store::Error::NotFound { .. })
                )
            {
                return Err(object_store::Error::Generic {
                    store: "BrokenClaimStore",
                    source: "injected manifest body put failure".into(),
                });
            }
            self.inner.put_opts(location, payload, opts).await
        }

        async fn put_multipart_opts(
            &self,
            location: &object_store::path::Path,
            opts: object_store::PutMultipartOptions,
        ) -> object_store::Result<Box<dyn object_store::MultipartUpload>> {
            self.inner.put_multipart_opts(location, opts).await
        }

        async fn get_opts(
            &self,
            location: &object_store::path::Path,
            options: object_store::GetOptions,
        ) -> object_store::Result<object_store::GetResult> {
            self.inner.get_opts(location, options).await
        }

        fn list(
            &self,
            prefix: Option<&object_store::path::Path>,
        ) -> futures::stream::BoxStream<'static, object_store::Result<object_store::ObjectMeta>>
        {
            self.inner.list(prefix)
        }

        async fn list_with_delimiter(
            &self,
            prefix: Option<&object_store::path::Path>,
        ) -> object_store::Result<object_store::ListResult> {
            self.inner.list_with_delimiter(prefix).await
        }

        async fn copy_opts(
            &self,
            from: &object_store::path::Path,
            to: &object_store::path::Path,
            options: object_store::CopyOptions,
        ) -> object_store::Result<()> {
            self.inner.copy_opts(from, to, options).await
        }

        fn delete_stream(
            &self,
            locations: futures::stream::BoxStream<
                'static,
                object_store::Result<object_store::path::Path>,
            >,
        ) -> futures::stream::BoxStream<'static, object_store::Result<object_store::path::Path>>
        {
            self.inner.delete_stream(locations)
        }
    }

    /// While the writer is fenced AND the reopen cannot succeed, `/v0/health`
    /// must report 503 with `writer: "degraded"`; once the reopen lands it
    /// must report 200 / `writer: "ok"` again.
    #[tokio::test]
    async fn health_reports_degraded_writer_until_reopen_succeeds() {
        let broken = Arc::new(BrokenClaimStore::new(Arc::new(
            object_store::memory::InMemory::new(),
        )));
        let store: Arc<dyn object_store::ObjectStore> = broken.clone();
        let paths = namidb_storage::NamespacePaths::new(
            "",
            namidb_core::NamespaceId::new("health-degraded").unwrap(),
        );

        let writer = WriterSession::open(store.clone(), paths.clone())
            .await
            .unwrap();
        let state = AppState::new(writer, None, "health-degraded".into());
        let app = build_router(state);

        let (status, health) = get_health(&app).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(health["writer"], "ok");

        // Fence the server's writer, then break the claim path so the
        // automatic reopen cannot succeed.
        let interloper = WriterSession::open(store, paths).await.unwrap();
        drop(interloper);
        broken.set_broken(true);

        // The write fails on the fence and every reopen attempt fails too.
        let failed = post_cypher(&app, None, "CREATE (:T {k: 1})").await;
        assert_eq!(failed.status(), StatusCode::INTERNAL_SERVER_ERROR);

        let (status, health) = get_health(&app).await;
        assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE, "{health}");
        assert_eq!(health["status"], "degraded");
        assert_eq!(health["writer"], "degraded");
        assert!(
            health["writer_error"].as_str().unwrap().contains("fenced"),
            "the degraded reason must carry the failure: {health}"
        );

        // Reads still work while the writer is degraded (published snapshot).
        let read = post_cypher(&app, None, "MATCH (n) RETURN n").await;
        assert_eq!(read.status(), StatusCode::OK);

        // Lift the fault: the next failed write triggers a successful reopen…
        broken.set_broken(false);
        let retried = post_cypher(&app, None, "CREATE (:T {k: 2})").await;
        assert_eq!(retried.status(), StatusCode::INTERNAL_SERVER_ERROR);

        // …after which writes succeed and readiness is green again.
        let recovered = post_cypher(&app, None, "CREATE (:T {k: 3}) RETURN 1").await;
        assert_eq!(recovered.status(), StatusCode::OK);
        let (status, health) = get_health(&app).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(health["writer"], "ok");
        assert!(health.get("writer_error").is_none() || health["writer_error"].is_null());
    }

    #[tokio::test]
    async fn livez_and_health_do_not_block_on_the_writer_lock() {
        // A long write or compaction holds the writer lock; the liveness and
        // readiness probes must still answer promptly, or an orchestrator
        // kills a busy-but-healthy server. livez takes no lock; health reads
        // the published snapshot, not the writer.
        let (store, paths) = namidb_storage::parse_uri("memory://livez").unwrap();
        let writer = WriterSession::open(store, paths).await.unwrap();
        let state = AppState::new(writer, None, "test".into());
        let app = build_router(state.clone());

        // Hold the writer lock for the duration of both probes.
        let _guard = state.writer.lock().await;

        for uri in ["/v0/livez", "/v0/health"] {
            let resp = tokio::time::timeout(
                std::time::Duration::from_secs(2),
                app.clone()
                    .oneshot(Request::builder().uri(uri).body(Body::empty()).unwrap()),
            )
            .await
            .unwrap_or_else(|_| panic!("{uri} blocked on the writer lock"))
            .unwrap();
            assert_eq!(resp.status(), StatusCode::OK, "{uri}");
        }
    }

    #[tokio::test]
    async fn version_is_public() {
        let app = fixture(Some("secret")).await;
        let resp = app
            .oneshot(
                Request::builder()
                    .uri("/v0/version")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let body = axum::body::to_bytes(resp.into_body(), usize::MAX)
            .await
            .unwrap();
        let body: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(
            body["storage_format"],
            namidb_storage::STORAGE_FORMAT_VERSION
        );
    }

    async fn get_value(app: &Router, uri: &str) -> serde_json::Value {
        let response = app
            .clone()
            .oneshot(Request::builder().uri(uri).body(Body::empty()).unwrap())
            .await
            .unwrap();
        let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
        serde_json::from_slice(&body).unwrap()
    }

    /// 3.7: `/v0/version` says the namespace's own stamp next to the build's
    /// formats, and `/v0/health` carries the stamp too. Before, the only
    /// field was the build's base format (2), which read like the namespace's
    /// format even once the namespace was stamped 4.
    #[tokio::test]
    async fn version_reports_the_namespace_stamp_and_the_build_formats() {
        let app = fixture(None).await;
        let newest = namidb_storage::format::NEWEST_STORAGE_FORMAT_VERSION;
        let base = namidb_storage::STORAGE_FORMAT_VERSION;
        let writes = namidb_storage::format::node_sst_write_format();

        let fresh = get_value(&app, "/v0/version").await;
        assert_eq!(fresh["build_newest_storage_format"], newest);
        assert_eq!(fresh["build_base_storage_format"], base);
        assert_eq!(fresh["build_writes_storage_format"], writes);
        // 3.8: the commit acknowledgement point (tests never set it).
        assert_eq!(fresh["build_commit_ack"], "pointer");
        // The 3.6 names keep their values.
        assert_eq!(fresh["storage_format"], base);
        assert_eq!(fresh["newest_storage_format"], newest);
        let stamp = &fresh["namespace_storage_format"];
        assert_eq!(stamp["version"], base, "{fresh}");
        assert_eq!(stamp["min_reader_version"], base, "{fresh}");

        let (status, _) = post_json(
            &app,
            "/v0/cypher",
            serde_json::json!({"query": "UNWIND range(1, 50) AS i CREATE (:P {id: i, name: 'n' + toString(i)})"}),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        let (status, _) = post_json(&app, "/v0/admin/flush", serde_json::json!({})).await;
        assert_eq!(status, StatusCode::OK);

        let after = get_value(&app, "/v0/version").await;
        let stamp = &after["namespace_storage_format"];
        // A node SST written now raises the namespace to what the build writes.
        assert_eq!(stamp["version"], writes, "{after}");
        assert_eq!(stamp["min_reader_version"], writes, "{after}");
        assert!(stamp["written_by"].as_str().unwrap().starts_with("namidb "));
        // The build constants did not move.
        assert_eq!(after["storage_format"], base);
        assert_eq!(after["build_newest_storage_format"], newest);

        let health = get_value(&app, "/v0/health").await;
        assert_eq!(health["namespace_storage_format"], *stamp, "{health}");
    }

    #[tokio::test]
    async fn cypher_without_auth_is_rejected() {
        let app = fixture(Some("secret")).await;
        let resp = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v0/cypher")
                    .header("content-type", "application/json")
                    .body(Body::from(
                        serde_json::to_vec(&serde_json::json!({"query": "MATCH (n) RETURN n"}))
                            .unwrap(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::UNAUTHORIZED);
    }

    #[tokio::test]
    async fn cypher_with_auth_roundtrips_create_and_match() {
        let app = fixture(Some("secret")).await;

        // CREATE under auth.
        let create = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v0/cypher")
                    .header("content-type", "application/json")
                    .header("authorization", "Bearer secret")
                    .body(Body::from(
                        serde_json::to_vec(&serde_json::json!({
                            "query": "CREATE (a:Person {name: 'Alice', age: 30}) RETURN a.name AS name"
                        }))
                        .unwrap(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(create.status(), StatusCode::OK);
        let create_body: serde_json::Value =
            serde_json::from_slice(&to_bytes(create.into_body(), 4096).await.unwrap()).unwrap();
        assert_eq!(create_body["write_outcome"]["nodes_created"], 1);

        // MATCH against the just-written node.
        let read = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v0/cypher")
                    .header("content-type", "application/json")
                    .header("authorization", "Bearer secret")
                    .body(Body::from(
                        serde_json::to_vec(&serde_json::json!({
                            "query": "MATCH (p:Person) RETURN p.name AS name, p.age AS age"
                        }))
                        .unwrap(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(read.status(), StatusCode::OK);
        let read_body: serde_json::Value =
            serde_json::from_slice(&to_bytes(read.into_body(), 4096).await.unwrap()).unwrap();
        let rows = read_body["rows"].as_array().unwrap();
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0]["name"], "Alice");
        assert_eq!(rows[0]["age"], 30);
    }

    #[tokio::test]
    async fn metrics_endpoint_is_public_and_renders_prometheus() {
        // Even with auth set, the scrape carries no bearer token and must
        // still be served, like the health probes.
        let app = fixture(Some("secret")).await;
        let resp = app
            .oneshot(
                Request::builder()
                    .uri("/v0/metrics")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let ct = resp
            .headers()
            .get(axum::http::header::CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .unwrap_or_default()
            .to_string();
        assert!(ct.starts_with("text/plain"), "content-type was {ct}");
        let body = to_bytes(resp.into_body(), 1024 * 1024).await.unwrap();
        let text = String::from_utf8(body.to_vec()).unwrap();
        assert!(text.contains("namidb_build_info{version="));
        assert!(text.contains("namidb_queries_total{protocol=\"http\",status=\"ok\"}"));
        assert!(text.contains("namidb_query_duration_seconds_bucket"));
    }

    #[tokio::test]
    async fn cypher_request_increments_query_metrics() {
        let app = fixture(None).await;

        // One successful read query.
        let read = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v0/cypher")
                    .header("content-type", "application/json")
                    .body(Body::from(
                        serde_json::to_vec(&serde_json::json!({"query": "MATCH (n) RETURN n"}))
                            .unwrap(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(read.status(), StatusCode::OK);

        // The shared metrics registry (Arc on the cloned state) reflects it.
        let scrape = app
            .oneshot(
                Request::builder()
                    .uri("/v0/metrics")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        let body = to_bytes(scrape.into_body(), 1024 * 1024).await.unwrap();
        let text = String::from_utf8(body.to_vec()).unwrap();
        assert!(
            text.contains("namidb_queries_total{protocol=\"http\",status=\"ok\"} 1"),
            "metrics did not count the read query:\n{text}"
        );
        assert!(
            text.contains("namidb_query_duration_seconds_count{protocol=\"http\",kind=\"read\"} 1"),
            "read histogram did not record the query:\n{text}"
        );
    }

    #[tokio::test]
    async fn parse_error_is_400() {
        let app = fixture(None).await;
        let resp = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v0/cypher")
                    .header("content-type", "application/json")
                    .body(Body::from(
                        serde_json::to_vec(&serde_json::json!({"query": "NOT VALID CYPHER"}))
                            .unwrap(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
    }

    #[tokio::test]
    async fn unsupported_function_is_typed_400_not_500() {
        // An unknown function is a deliberately-unsupported feature, not an
        // internal bug — it must surface as 400 with code:"unsupported", not
        // a bare 500 (typed "not supported" errors).
        let app = fixture(None).await;
        let resp = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v0/cypher")
                    .header("content-type", "application/json")
                    .body(Body::from(
                        serde_json::to_vec(&serde_json::json!({
                            "query": "RETURN bogus_function(1) AS x"
                        }))
                        .unwrap(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
        let body = to_bytes(resp.into_body(), 4096).await.unwrap();
        let v: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(v["code"], "unsupported", "body was: {v}");
    }

    /// Build a multi-tenant router over a fresh memory store with the given
    /// default namespace, open auth, and maintenance disabled.
    async fn multi_tenant_app(default_ns: &str) -> Router {
        let (store, _) = namidb_storage::parse_uri("memory://multi-tenant-test").unwrap();
        let metrics = Metrics::new(env!("CARGO_PKG_VERSION"), Duration::ZERO);
        let registry = Arc::new(registry::NamespaceRegistry::new(
            store,
            String::new(),
            0,
            Duration::from_secs(3600),
            metrics.clone(),
            registry::MaintenanceConfig::default(),
        ));
        let shared = SharedAppState::new_with_memory(
            registry,
            Arc::new(AuthConfig::open()),
            metrics,
            Duration::ZERO,
            Duration::ZERO,
            0,
            0,
            Duration::ZERO,
            0,
            0,
            Arc::new(memory::MemoryGovernor::new(0)),
            Duration::ZERO,
            default_ns.to_string(),
        );
        build_multi_tenant_router(shared)
    }

    /// FR3 finding 3, half two: a multi-tenant store URI needs no `?ns=`
    /// (its value was always discarded), and requests without a namespace
    /// land on `--default-namespace` — the flag, not the URI.
    #[tokio::test]
    async fn multi_tenant_store_uri_needs_no_ns_and_default_comes_from_the_flag() {
        let dir = tempfile::tempdir().unwrap();
        let bare = format!("file://{}", dir.path().display());
        let store = namidb_storage::parse_store(&bare).unwrap();
        let metrics = Metrics::new(env!("CARGO_PKG_VERSION"), Duration::ZERO);
        let registry = Arc::new(registry::NamespaceRegistry::new(
            store,
            String::new(),
            0,
            Duration::from_secs(3600),
            metrics.clone(),
            registry::MaintenanceConfig::default(),
        ));
        let shared = SharedAppState::new_with_memory(
            registry,
            Arc::new(AuthConfig::open()),
            metrics,
            Duration::ZERO,
            Duration::ZERO,
            0,
            0,
            Duration::ZERO,
            0,
            0,
            Arc::new(memory::MemoryGovernor::new(0)),
            Duration::ZERO,
            "coop-central".to_string(),
        );
        let app = build_multi_tenant_router(shared);
        // No path prefix, no header: the fallback namespace serves.
        let status = mt_cypher(&app, "/v0/cypher", None, "RETURN 1 AS one").await;
        assert_eq!(status, StatusCode::OK);
        // The write lands under the flag-named namespace on disk.
        let status = mt_cypher(&app, "/v0/cypher", None, "CREATE (:T {a: 1})").await;
        assert_eq!(status, StatusCode::OK);
        let listed = std::fs::read_dir(dir.path())
            .unwrap()
            .map(|e| e.unwrap().file_name().into_string().unwrap())
            .collect::<Vec<_>>();
        assert!(
            listed.iter().any(|name| name.contains("coop-central")),
            "default namespace must come from the flag, got {listed:?}"
        );
    }

    /// A namespace a newer release wrote answers 409 with a stable code on
    /// every multi-tenant route, while the other namespaces keep serving.
    #[tokio::test]
    async fn multi_tenant_namespace_in_a_newer_storage_format_is_a_409() {
        use namidb_storage::{NamespacePaths, StorageFormat, WriterFence};
        let dir = tempfile::tempdir().unwrap();
        let store =
            namidb_storage::parse_store(&format!("file://{}", dir.path().display())).unwrap();
        let paths = NamespacePaths::new("", namidb_core::NamespaceId::new("future").unwrap());
        drop(
            WriterSession::open(store.clone(), paths.clone())
                .await
                .unwrap(),
        );
        let manifests = ManifestStore::new(store.clone(), paths);
        let base = manifests.load_current().await.unwrap();
        let mut next = base.manifest.next_version(uuid::Uuid::now_v7());
        next.storage_format = Some(StorageFormat {
            version: 9,
            min_reader_version: 9,
            min_writer_version: 9,
            written_by: "namidb 9.0.0".into(),
        });
        manifests
            .commit(&WriterFence::new(base.manifest.epoch), &base, next)
            .await
            .unwrap();

        let metrics = Metrics::new(env!("CARGO_PKG_VERSION"), Duration::ZERO);
        let registry = Arc::new(registry::NamespaceRegistry::new(
            store,
            String::new(),
            0,
            Duration::from_secs(3600),
            metrics.clone(),
            registry::MaintenanceConfig::default(),
        ));
        let shared = SharedAppState::new_with_memory(
            registry,
            Arc::new(AuthConfig::open()),
            metrics,
            Duration::ZERO,
            Duration::ZERO,
            0,
            0,
            Duration::ZERO,
            0,
            0,
            Arc::new(memory::MemoryGovernor::new(0)),
            Duration::ZERO,
            "default".to_string(),
        );
        let app = build_multi_tenant_router(shared);
        for (method, uri, body) in [
            (
                "POST",
                "/future/v0/cypher",
                r#"{"query": "RETURN 1 AS one"}"#,
            ),
            ("GET", "/future/v0/health", ""),
            ("POST", "/future/v0/admin/flush", ""),
        ] {
            let resp = app
                .clone()
                .oneshot(
                    Request::builder()
                        .method(method)
                        .uri(uri)
                        .header("content-type", "application/json")
                        .body(Body::from(body))
                        .unwrap(),
                )
                .await
                .unwrap();
            assert_eq!(resp.status(), StatusCode::CONFLICT, "{method} {uri}");
            let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX)
                .await
                .unwrap();
            let v: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
            assert_eq!(
                v["code"], "unsupported_storage_format",
                "{method} {uri}: {v}"
            );
            assert!(
                v["error"].as_str().unwrap().contains("namidb 9.0.0"),
                "{method} {uri}: {v}"
            );
        }
        let status = mt_cypher(&app, "/present/v0/cypher", None, "CREATE (:T {a: 1})").await;
        assert_eq!(status, StatusCode::OK);
    }

    async fn mt_cypher(
        app: &Router,
        uri: &str,
        header_ns: Option<&str>,
        query: &str,
    ) -> StatusCode {
        let mut b = Request::builder()
            .method("POST")
            .uri(uri)
            .header("content-type", "application/json");
        if let Some(ns) = header_ns {
            b = b.header("x-namidb-namespace", ns);
        }
        app.clone()
            .oneshot(
                b.body(Body::from(
                    serde_json::to_vec(&serde_json::json!({ "query": query })).unwrap(),
                ))
                .unwrap(),
            )
            .await
            .unwrap()
            .status()
    }

    /// Item 54 follow-up: the multi-tenant backup endpoint enforces the
    /// same allowlist boundary, resolves per-namespace source paths, and
    /// the destination reopens as a self-contained namespace.
    #[tokio::test]
    async fn multi_tenant_admin_backup_round_trips_with_allowlist() {
        let scratch = std::env::temp_dir().join(format!("namidb-mt-backup-{}", std::process::id()));
        std::fs::create_dir_all(&scratch).unwrap();
        let prefix = format!("file://{}", scratch.display());

        let (store, _) = namidb_storage::parse_uri("memory://mt-backup").unwrap();
        let metrics = Metrics::new(env!("CARGO_PKG_VERSION"), Duration::ZERO);
        let registry = Arc::new(registry::NamespaceRegistry::new(
            store,
            String::new(),
            0,
            Duration::from_secs(3600),
            metrics.clone(),
            registry::MaintenanceConfig::default(),
        ));
        let shared = SharedAppState::new_with_memory(
            registry,
            Arc::new(AuthConfig::open()),
            metrics,
            Duration::ZERO,
            Duration::ZERO,
            0,
            0,
            Duration::ZERO,
            0,
            0,
            Arc::new(memory::MemoryGovernor::new(0)),
            Duration::ZERO,
            "acme".to_string(),
        )
        .with_backup_target(Some(prefix.clone()));
        let app = build_multi_tenant_router(shared);

        // Seed a committed node in `acme`.
        let seeded = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/acme/v0/cypher")
                    .header("content-type", "application/json")
                    .body(Body::from(
                        serde_json::to_vec(
                            &serde_json::json!({ "query": "CREATE (:B {k: 'mt'})" }),
                        )
                        .unwrap(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(seeded.status(), StatusCode::OK);

        // Outside the allowlist boundary: 403.
        let evil = post_admin_json(
            &app,
            "/acme/v0/admin/backup",
            "ignored-open-mode",
            serde_json::json!({ "to": format!("{prefix}-evil?ns=x") }),
        )
        .await;
        assert_eq!(evil.status(), StatusCode::FORBIDDEN);

        // Inside: live round-trip; the destination reopens with the data.
        let dest = format!("{prefix}/mt-b1?ns=mtb1");
        let response = post_admin_json(
            &app,
            "/acme/v0/admin/backup",
            "ignored-open-mode",
            serde_json::json!({ "to": dest }),
        )
        .await;
        assert_eq!(response.status(), StatusCode::OK);
        let json = body_json(response).await;
        assert!(json["objects_copied"].as_u64().unwrap() > 0, "{json}");

        let (dst_store, dst_paths) = namidb_storage::parse_uri(&dest).unwrap();
        let restored = WriterSession::open(dst_store, dst_paths).await.unwrap();
        let snap = restored.snapshot();
        let plan =
            namidb_query::lower(&namidb_query::parse("MATCH (b:B) RETURN b.k AS k").unwrap())
                .unwrap();
        let rows = namidb_query::execute(&plan, &snap, &namidb_query::Params::new())
            .await
            .unwrap();
        assert_eq!(rows.len(), 1, "backup must carry acme's committed node");

        // An invalid namespace name is a client error, not a panic.
        let bad = post_admin_json(
            &app,
            "/bad%2Fname/v0/admin/backup",
            "ignored-open-mode",
            serde_json::json!({ "to": format!("{prefix}/x?ns=x") }),
        )
        .await;
        assert_eq!(bad.status(), StatusCode::BAD_REQUEST);

        std::fs::remove_dir_all(&scratch).ok();
    }

    /// RFC-034 multi-tenant: the registry spawns one committer per
    /// namespace; grouped writes coalesce per namespace (manifest-version
    /// counting), RYOW holds, and a sibling namespace is untouched.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn multi_tenant_grouped_writes_coalesce_per_namespace() {
        let (store, _) = namidb_storage::parse_uri("memory://mt-group").unwrap();
        let metrics = Metrics::new(env!("CARGO_PKG_VERSION"), Duration::ZERO);
        let registry = Arc::new(registry::NamespaceRegistry::new(
            store,
            String::new(),
            0,
            Duration::from_secs(3600),
            metrics.clone(),
            registry::MaintenanceConfig {
                group_commit_window: Duration::from_millis(5),
                ..Default::default()
            },
        ));
        let shared = SharedAppState::new_with_memory(
            registry.clone(),
            Arc::new(AuthConfig::open()),
            metrics,
            Duration::ZERO,
            Duration::ZERO,
            0,
            0,
            Duration::ZERO,
            0,
            0,
            Arc::new(memory::MemoryGovernor::new(0)),
            Duration::ZERO,
            "acme".to_string(),
        );
        let app = build_multi_tenant_router(shared);

        let post_json = |app: Router, uri: &'static str, query: String| async move {
            app.oneshot(
                Request::builder()
                    .method("POST")
                    .uri(uri)
                    .header("content-type", "application/json")
                    .body(Body::from(
                        serde_json::to_vec(&serde_json::json!({ "query": query })).unwrap(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap()
        };

        let mut handles = Vec::new();
        for i in 0..8 {
            let app = app.clone();
            handles.push(tokio::spawn(post_json(
                app,
                "/acme/v0/cypher",
                format!("CREATE (:G {{i: {i}}})"),
            )));
        }
        for handle in handles {
            assert_eq!(handle.await.unwrap().status(), StatusCode::OK);
        }
        // RYOW after the last ACK.
        let read = post_json(
            app.clone(),
            "/acme/v0/cypher",
            "MATCH (g:G) RETURN count(g) AS c".to_string(),
        )
        .await;
        assert_eq!(read.status(), StatusCode::OK);
        let json = body_json(read).await;
        assert_eq!(json["rows"][0]["c"], 8, "{json}");
        // The sibling namespace has its own committer and its own data.
        let read = post_json(
            app.clone(),
            "/globex/v0/cypher",
            "MATCH (g:G) RETURN count(g) AS c".to_string(),
        )
        .await;
        let json = body_json(read).await;
        assert_eq!(json["rows"][0]["c"], 0, "{json}");
        // Coalescing per namespace: fewer manifest commits than writes.
        let acme = registry.get_if_open("acme").await.expect("acme open");
        let version = acme.snapshot.load().manifest().manifest.version;
        assert!(version > 0);
        assert!(
            (version as usize) < 8,
            "8 writes must share commits under a 5 ms window, got {version}"
        );
    }

    #[tokio::test]
    async fn multi_tenant_path_prefix_header_and_default_all_route() {
        let app = multi_tenant_app("default").await;
        // 1. Explicit path prefix.
        let q = "CREATE (:Person {name: 'x'}) RETURN 1";
        assert_eq!(
            mt_cypher(&app, "/acme/v0/cypher", None, q).await,
            StatusCode::OK
        );
        // 2. X-NamiDB-Namespace header on an unprefixed path.
        assert_eq!(
            mt_cypher(&app, "/v0/cypher", Some("beta"), q).await,
            StatusCode::OK
        );
        // 3. No prefix, no header → default namespace.
        assert_eq!(mt_cypher(&app, "/v0/cypher", None, q).await, StatusCode::OK);
        // The default namespace is genuinely distinct: a note written to
        // `acme` is NOT visible via the default namespace.
        let app = multi_tenant_app("default").await;
        let _ = mt_cypher(
            &app,
            "/acme/v0/cypher",
            None,
            "CREATE (:Person {name: 'only-acme'})",
        )
        .await;
        let read = mt_cypher(&app, "/v0/cypher", None, "MATCH (p:Person) RETURN count(p)").await;
        assert_eq!(
            read,
            StatusCode::OK,
            "default namespace is isolated from acme"
        );
    }

    #[tokio::test]
    async fn memory_admission_does_not_open_a_cold_namespace() {
        let (store, _) = namidb_storage::parse_uri("memory://mt-memory-cold").unwrap();
        let metrics = Metrics::new(env!("CARGO_PKG_VERSION"), Duration::ZERO);
        let registry = Arc::new(registry::NamespaceRegistry::new(
            store,
            String::new(),
            0,
            Duration::from_secs(3600),
            metrics.clone(),
            registry::MaintenanceConfig::default(),
        ));
        // Under the process's resident set, over what one small request asks
        // for (3.8: such a request alone is refused even when nothing runs).
        let governor = Arc::new(
            memory::MemoryGovernor::new(1 << 20).with_guard_basis(memory::GuardBasis::Rss),
        );
        let shared = SharedAppState::new_with_memory(
            Arc::clone(&registry),
            Arc::new(AuthConfig::open()),
            metrics,
            Duration::ZERO,
            Duration::ZERO,
            0,
            0,
            Duration::ZERO,
            0,
            0,
            Arc::clone(&governor),
            Duration::ZERO,
            "default".to_string(),
        );
        let running = shared.metrics.queries().register(
            metrics::Protocol::Http,
            "busy",
            "MATCH (n) RETURN n",
        );
        let app = build_multi_tenant_router(shared);

        let resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/cold/v0/cypher")
                    .header("content-type", "application/json")
                    // Also proves admission precedes the namespace handler's
                    // JSON extraction.
                    .body(Body::from("{"))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert!(
            registry.is_empty().await,
            "memory-rejected work must not recover/open a cold namespace"
        );
        assert_eq!(governor.rejected_queries(), 1);

        // 3.8: with nothing running the guard admits one statement at a
        // time over the ceiling, but such a statement does not recover a
        // cold namespace either.
        drop(running);
        let body = serde_json::to_vec(&serde_json::json!({"query": "RETURN 1 AS v"})).unwrap();
        let resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/cold/v0/cypher")
                    .header("content-type", "application/json")
                    .header(axum::http::header::CONTENT_LENGTH, body.len().to_string())
                    .body(Body::from(body))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert!(governor.idle_grants() > 0);
        assert!(
            registry.is_empty().await,
            "an idle admission must not recover/open a cold namespace"
        );
        assert_eq!(governor.rejected_queries(), 2);

        let flush = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/cold/v0/admin/flush")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(flush.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert!(
            registry.is_empty().await,
            "pressure-relief flush must not recover a namespace with no live memtable"
        );
        assert_eq!(
            governor.rejected_queries(),
            2,
            "admin maintenance is not a rejected query"
        );
    }

    #[tokio::test]
    async fn admin_flush_remains_available_for_an_open_namespace_under_pressure() {
        let (store, _) = namidb_storage::parse_uri("memory://mt-memory-open-flush").unwrap();
        let metrics = Metrics::new(env!("CARGO_PKG_VERSION"), Duration::ZERO);
        let registry = Arc::new(registry::NamespaceRegistry::new(
            store,
            String::new(),
            0,
            Duration::from_secs(3600),
            metrics.clone(),
            registry::MaintenanceConfig::default(),
        ));
        let ns = registry.get_or_open("active").await.unwrap();
        {
            let mut writer = ns.writer.lock().await;
            writer
                .upsert_node(
                    "Pressure",
                    namidb_core::id::NodeId::new(),
                    &namidb_storage::NodeWriteRecord {
                        properties: std::collections::BTreeMap::new(),
                        schema_version: 1,
                        ..Default::default()
                    },
                )
                .unwrap();
            writer.commit_batch().await.unwrap();
        }
        let before_version = ns.snapshot.load().manifest_version();
        let governor = Arc::new(memory::MemoryGovernor::new(1));
        let shared = SharedAppState::new_with_memory(
            Arc::clone(&registry),
            Arc::new(AuthConfig::open()),
            metrics,
            Duration::ZERO,
            Duration::ZERO,
            0,
            0,
            Duration::ZERO,
            0,
            0,
            Arc::clone(&governor),
            Duration::ZERO,
            "default".to_string(),
        );
        let app = build_multi_tenant_router(shared);

        let flush = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/active/v0/admin/flush")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(flush.status(), StatusCode::OK);
        assert!(ns.snapshot.load().manifest_version() > before_version);
        assert_eq!(registry.len().await, 1);
        assert_eq!(governor.rejected_queries(), 0);
    }

    /// A request may clone a namespace state, finish planning, and queue on
    /// its writer before eviction retires that incarnation. It must
    /// revalidate only after the mutex becomes available and leave storage
    /// untouched instead of reviving/fencing the old WriterSession.
    #[tokio::test]
    async fn multi_tenant_write_queued_on_retired_incarnation_is_rejected() {
        let (store, _) = namidb_storage::parse_uri("memory://mt-retired-writer").unwrap();
        let metrics = Metrics::new(env!("CARGO_PKG_VERSION"), Duration::ZERO);
        let registry = Arc::new(registry::NamespaceRegistry::new(
            store,
            String::new(),
            0,
            Duration::from_secs(3600),
            metrics.clone(),
            registry::MaintenanceConfig::default(),
        ));
        let shared = SharedAppState::new_with_memory(
            Arc::clone(&registry),
            Arc::new(AuthConfig::open()),
            metrics,
            Duration::ZERO,
            Duration::ZERO,
            0,
            0,
            Duration::ZERO,
            0,
            0,
            Arc::new(memory::MemoryGovernor::new(0)),
            Duration::ZERO,
            "default".to_string(),
        );
        let state = registry.get_or_open("acme").await.expect("open acme");
        let before_version = state.snapshot.load().manifest().manifest.version;

        let active_writer = state.writer.lock().await;
        let request = CypherRequest {
            query: "CREATE (:Person {name: 'must-not-commit'})".to_string(),
            params: Arc::new(json_params::ParamMap::default()),
            timeout_ms: None,
            stats: false,
        };
        let principal = Principal::anonymous_rw();
        let queued = run_cypher_multi(&state, &shared, &request, &principal);
        tokio::pin!(queued);

        // Poll through parsing/planning into the held writer mutex. Timing
        // out a borrowed pinned future leaves it alive and queued.
        assert!(
            tokio::time::timeout(Duration::from_millis(20), &mut queued)
                .await
                .is_err(),
            "write unexpectedly completed while the writer mutex was held"
        );
        state.mark_retired();
        drop(active_writer);

        let observed = queued.await;
        assert_eq!(observed.response.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(
            state.snapshot.load().manifest().manifest.version,
            before_version,
            "a request queued on a retired incarnation mutated storage"
        );
    }

    /// The multi-tenant registry holds its own per-namespace writers; a
    /// fenced one must recover through the same reopen orchestration as the
    /// single-tenant path, and the namespace health probe must reflect it.
    #[tokio::test]
    async fn multi_tenant_write_path_recovers_after_fencing() {
        let (store, _) = namidb_storage::parse_uri("memory://mt-fence").unwrap();
        let metrics = Metrics::new(env!("CARGO_PKG_VERSION"), Duration::ZERO);
        let registry = Arc::new(registry::NamespaceRegistry::new(
            store.clone(),
            String::new(),
            0,
            Duration::from_secs(3600),
            metrics.clone(),
            registry::MaintenanceConfig::default(),
        ));
        let shared = SharedAppState::new_with_memory(
            registry,
            Arc::new(AuthConfig::open()),
            metrics,
            Duration::ZERO,
            Duration::ZERO,
            0,
            0,
            Duration::ZERO,
            0,
            0,
            Arc::new(memory::MemoryGovernor::new(0)),
            Duration::ZERO,
            "default".to_string(),
        );
        let app = build_multi_tenant_router(shared);

        let q1 = "CREATE (:P {n: 1}) RETURN 1";
        assert_eq!(
            mt_cypher(&app, "/acme/v0/cypher", None, q1).await,
            StatusCode::OK
        );

        // Fence the registry-held writer for `acme` (flat layout: root "").
        let paths =
            namidb_storage::NamespacePaths::new("", namidb_core::NamespaceId::new("acme").unwrap());
        let interloper = WriterSession::open(store, paths).await.unwrap();
        drop(interloper);

        // The fenced write fails once, triggers the reopen, then writes flow.
        assert_eq!(
            mt_cypher(&app, "/acme/v0/cypher", None, "CREATE (:P {n: 2}) RETURN 1").await,
            StatusCode::INTERNAL_SERVER_ERROR
        );
        assert_eq!(
            mt_cypher(&app, "/acme/v0/cypher", None, "CREATE (:P {n: 3}) RETURN 1").await,
            StatusCode::OK,
            "the multi-tenant write path must recover automatically"
        );

        // The namespace readiness probe is green again.
        let resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/acme/v0/health")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let health: serde_json::Value =
            serde_json::from_slice(&to_bytes(resp.into_body(), 4096).await.unwrap()).unwrap();
        assert_eq!(health["writer"], "ok");
    }

    /// 3.8: a multi-tenant namespace's probe reports its warm-up, and
    /// `?ready=warm` answers 200 once the warm-up is done (503 `warming`
    /// before that, never another status).
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn multi_tenant_health_reports_the_warm_up() {
        let app = multi_tenant_app_auth(Arc::new(AuthConfig::open()), "default").await;
        assert_eq!(
            mt_cypher(&app, "/w8mt/v0/cypher", None, "CREATE (:P {n: 1}) RETURN 1").await,
            StatusCode::OK
        );
        let started = std::time::Instant::now();
        let health = loop {
            let resp = app
                .clone()
                .oneshot(
                    Request::builder()
                        .uri("/w8mt/v0/health?ready=warm")
                        .body(Body::empty())
                        .unwrap(),
                )
                .await
                .unwrap();
            let status = resp.status();
            let body: serde_json::Value =
                serde_json::from_slice(&to_bytes(resp.into_body(), 65536).await.unwrap()).unwrap();
            match status {
                StatusCode::OK => break body,
                StatusCode::SERVICE_UNAVAILABLE => assert_eq!(body["code"], "warming", "{body}"),
                other => panic!("unexpected {other}: {body}"),
            }
            assert!(started.elapsed() < Duration::from_secs(30), "{body}");
            tokio::time::sleep(Duration::from_millis(20)).await;
        };
        assert_eq!(health["warm"]["ready"], true, "{health}");
        assert_eq!(health["warm"]["state"], "warm", "{health}");
        // 3.8: the open-time filter partitions are a phase
        // `?ready=warm` waits for (`filter_sets`, skipped here: no vector
        // index).
        let phases = health["warm"]["phases"].as_array().unwrap();
        assert_eq!(phases.len(), 6, "{health}");
        assert!(
            phases
                .iter()
                .any(|phase| phase["name"] == "filter_sets" && phase["before_ready"] == true),
            "{health}"
        );
        // The unprefixed probe resolves the namespace from the header.
        let resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/v0/health?ready=warm")
                    .header("x-namidb-namespace", "w8mt")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
    }

    async fn multi_tenant_app_auth(auth: Arc<AuthConfig>, default_ns: &str) -> Router {
        let (store, _) = namidb_storage::parse_uri("memory://multi-tenant-scoped").unwrap();
        let metrics = Metrics::new(env!("CARGO_PKG_VERSION"), Duration::ZERO);
        let registry = Arc::new(registry::NamespaceRegistry::new(
            store,
            String::new(),
            0,
            Duration::from_secs(3600),
            metrics.clone(),
            registry::MaintenanceConfig::default(),
        ));
        let shared = SharedAppState::new_with_memory(
            registry,
            auth,
            metrics,
            Duration::ZERO,
            Duration::ZERO,
            0,
            0,
            Duration::ZERO,
            0,
            0,
            Arc::new(memory::MemoryGovernor::new(0)),
            Duration::ZERO,
            default_ns.to_string(),
        );
        build_multi_tenant_router(shared)
    }

    /// Item 58 end-to-end over the real middleware: onboarding a tenant is
    /// an atomic file rewrite + one poll interval — 401 before, 200 after —
    /// and revocation flows the other way, with namespace scoping intact.
    #[tokio::test]
    async fn tokens_file_hot_reload_onboards_and_revokes_without_restart() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("tokens.json");
        std::fs::write(
            &path,
            r#"{ "tokens": [{ "name": "acme", "token": "acme-key", "role": "read-write", "namespaces": ["acme"] }] }"#,
        )
        .unwrap();
        let auth = Arc::new(AuthConfig::load_file(&path).unwrap());
        auth.spawn_file_reload(path.clone(), Duration::from_millis(25));
        let app = multi_tenant_app_auth(Arc::clone(&auth), "acme").await;

        assert_eq!(
            mt_cypher_token(&app, "/acme/v0/cypher", None, "acme-key", "RETURN 1 AS one").await,
            StatusCode::OK
        );
        // The cooperative not yet onboarded: 401.
        assert_eq!(
            mt_cypher_token(&app, "/coop/v0/cypher", None, "coop-key", "RETURN 1 AS one").await,
            StatusCode::UNAUTHORIZED
        );

        // Onboard via atomic rewrite (temp + rename, as the docs instruct).
        let tmp = dir.path().join("tokens.json.tmp");
        std::fs::write(
            &tmp,
            r#"{ "tokens": [
                { "name": "acme", "token": "acme-key", "role": "read-write", "namespaces": ["acme"] },
                { "name": "coop", "token": "coop-key", "role": "read-write", "namespaces": ["coop"] }
            ] }"#,
        )
        .unwrap();
        std::fs::rename(&tmp, &path).unwrap();
        let deadline = std::time::Instant::now() + Duration::from_secs(5);
        loop {
            let status =
                mt_cypher_token(&app, "/coop/v0/cypher", None, "coop-key", "RETURN 1 AS one").await;
            if status == StatusCode::OK {
                break;
            }
            assert!(
                std::time::Instant::now() < deadline,
                "onboarded token never took effect, last status {status}"
            );
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        // Scoping still enforced for the new token: outside its namespace
        // the token resolves no principal at all (401, matching the
        // pre-reload middleware semantics pinned in the scoped-token tests).
        assert_eq!(
            mt_cypher_token(&app, "/acme/v0/cypher", None, "coop-key", "RETURN 1 AS one").await,
            StatusCode::UNAUTHORIZED
        );

        // Revocation: rewrite without acme; next requests 401.
        let tmp = dir.path().join("tokens.json.tmp");
        std::fs::write(
            &tmp,
            r#"{ "tokens": [{ "name": "coop", "token": "coop-key", "role": "read-write", "namespaces": ["coop"] }] }"#,
        )
        .unwrap();
        std::fs::rename(&tmp, &path).unwrap();
        let deadline = std::time::Instant::now() + Duration::from_secs(5);
        loop {
            let status =
                mt_cypher_token(&app, "/acme/v0/cypher", None, "acme-key", "RETURN 1 AS one").await;
            if status == StatusCode::UNAUTHORIZED {
                break;
            }
            assert!(
                std::time::Instant::now() < deadline,
                "revocation never took effect, last status {status}"
            );
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    }

    async fn mt_cypher_token(
        app: &Router,
        uri: &str,
        header_ns: Option<&str>,
        token: &str,
        query: &str,
    ) -> StatusCode {
        let mut b = Request::builder()
            .method("POST")
            .uri(uri)
            .header("content-type", "application/json")
            .header("authorization", format!("Bearer {token}"));
        if let Some(ns) = header_ns {
            b = b.header("x-namidb-namespace", ns);
        }
        app.clone()
            .oneshot(
                b.body(Body::from(
                    serde_json::to_vec(&serde_json::json!({ "query": query })).unwrap(),
                ))
                .unwrap(),
            )
            .await
            .unwrap()
            .status()
    }

    /// Per-namespace token scoping (RFC-015 Wave B): a token scoped to one
    /// namespace is rejected (401) on every other namespace, on BOTH the
    /// prefixed path and the header-routed unprefixed path. Closes the
    /// cross-namespace reach gap.
    #[tokio::test]
    async fn scoped_token_cannot_reach_other_namespaces() {
        let json = r#"{ "tokens": [
            { "name": "acme", "token": "acme-key", "role": "read-write", "namespaces": ["acme"] },
            { "name": "beta", "token": "beta-key", "role": "read-write", "namespaces": ["beta"] }
        ] }"#;
        let path = std::env::temp_dir().join("namidb-test-scoped-tokens.json");
        std::fs::write(&path, json).unwrap();
        let auth = Arc::new(AuthConfig::load_file(&path).unwrap());
        std::fs::remove_file(&path).ok();
        let app = multi_tenant_app_auth(auth, "default").await;
        let q = "RETURN 1";

        // acme-key reaches acme (prefixed path) ...
        assert_eq!(
            mt_cypher_token(&app, "/acme/v0/cypher", None, "acme-key", q).await,
            StatusCode::OK
        );
        // ... but is rejected on beta (prefixed).
        assert_eq!(
            mt_cypher_token(&app, "/beta/v0/cypher", None, "acme-key", q).await,
            StatusCode::UNAUTHORIZED
        );
        // ... and rejected via the unprefixed path + header routing to beta.
        assert_eq!(
            mt_cypher_token(&app, "/v0/cypher", Some("beta"), "acme-key", q).await,
            StatusCode::UNAUTHORIZED
        );
        // beta-key reaches beta but not acme.
        assert_eq!(
            mt_cypher_token(&app, "/beta/v0/cypher", None, "beta-key", q).await,
            StatusCode::OK
        );
        assert_eq!(
            mt_cypher_token(&app, "/acme/v0/cypher", None, "beta-key", q).await,
            StatusCode::UNAUTHORIZED
        );
        // Either token is rejected on the default namespace (neither is scoped to it).
        assert_eq!(
            mt_cypher_token(&app, "/v0/cypher", None, "acme-key", q).await,
            StatusCode::UNAUTHORIZED
        );
    }

    /// Regression for the `/v0/v0/...` scoping bypass: a path whose namespace
    /// segment is literally `v0` routes to the PREFIXED handler (Path = "v0"),
    /// so the auth middleware must gate namespace `v0` — NOT fall back to the
    /// header. An acme-scoped token sending `/v0/v0/cypher` with header
    /// `acme` must be REJECTED (it is not scoped to `v0`). Before the fix the
    /// middleware hand-parsed the path, saw the `/v0/` prefix, and authorized
    /// against the header's `acme` while the handler served `v0` — a bypass.
    #[tokio::test]
    async fn v0_namespace_cannot_be_reached_by_path_shadowing() {
        let json = r#"{ "tokens": [
            { "name": "acme", "token": "acme-key", "role": "read-write", "namespaces": ["acme"] },
            { "name": "v0", "token": "v0-key", "role": "read-write", "namespaces": ["v0"] }
        ] }"#;
        let path = std::env::temp_dir().join("namidb-test-v0-shadow.json");
        std::fs::write(&path, json).unwrap();
        let auth = Arc::new(AuthConfig::load_file(&path).unwrap());
        std::fs::remove_file(&path).ok();
        let app = multi_tenant_app_auth(auth, "default").await;
        let q = "RETURN 1";

        // acme-key targeting the `v0` tenant via /v0/v0/... + header=acme: the
        // gate must check namespace `v0` (the routed param), not `acme`.
        assert_eq!(
            mt_cypher_token(&app, "/v0/v0/cypher", Some("acme"), "acme-key", q).await,
            StatusCode::UNAUTHORIZED,
            "acme-scoped token must not reach the v0 tenant via path shadowing"
        );
        // The correctly-scoped v0-key DOES reach it through the same path.
        assert_eq!(
            mt_cypher_token(&app, "/v0/v0/cypher", None, "v0-key", q).await,
            StatusCode::OK,
            "v0-scoped token reaches the v0 tenant"
        );
    }

    /// 3.6 p2: every successful `/v0/cypher` answer carries the version it
    /// reflects; writes move it forward, reads never move it back, and a
    /// `X-NamiDB-Min-Version` (even a malformed one) is accepted on a primary.
    #[tokio::test]
    async fn cypher_answers_carry_a_monotone_version_header() {
        let app = fixture(None).await;
        async fn post(app: &Router, query: &str, min: Option<&str>) -> (StatusCode, Option<u64>) {
            let bytes = serde_json::to_vec(&serde_json::json!({ "query": query })).unwrap();
            let mut request = Request::builder()
                .method("POST")
                .uri("/v0/cypher")
                .header("content-type", "application/json")
                .header(axum::http::header::CONTENT_LENGTH, bytes.len().to_string());
            if let Some(min) = min {
                request = request.header("x-namidb-min-version", min);
            }
            let response = app
                .clone()
                .oneshot(request.body(Body::from(bytes)).unwrap())
                .await
                .unwrap();
            let version = response
                .headers()
                .get("x-namidb-version")
                .map(|v| v.to_str().unwrap().parse::<u64>().unwrap());
            (response.status(), version)
        }
        let (status, w1) = post(&app, "CREATE (:A {v: 1})", None).await;
        assert_eq!(status, StatusCode::OK);
        let w1 = w1.expect("a write answer carries its version");
        let (status, r1) = post(&app, "MATCH (a:A) RETURN a.v AS v", Some(&w1.to_string())).await;
        assert_eq!(status, StatusCode::OK);
        assert!(r1.unwrap() >= w1, "a read after a write never goes back");
        let (status, w2) = post(&app, "CREATE (:A {v: 2})", Some("not-a-version")).await;
        assert_eq!(status, StatusCode::OK);
        assert!(w2.unwrap() > w1, "every committed write moves the version");
        let (status, none) = post(&app, "MATCH (a:A RETURN a", None).await;
        assert_ne!(status, StatusCode::OK);
        assert!(none.is_none(), "errors carry no version");
    }

    /// 3.6: the inline group commit judges only waiters
    /// whose rows are not in the batch already being committed.
    #[test]
    fn group_waiter_age_skips_the_in_flight_batch() {
        let group = GroupCommit::new(Duration::from_millis(1));
        let now = std::time::Instant::now();
        for lsn in [3u64, 5] {
            let (tx, _rx) = tokio::sync::oneshot::channel();
            group.waiters.lock().unwrap().push(GroupWaiter {
                lsn,
                dropped_batches: 0,
                tx,
                // The earlier LSN registered earlier: 7 s and 5 s ago.
                registered: now
                    .checked_sub(Duration::from_secs(10 - lsn))
                    .unwrap_or(now),
            });
        }
        let all = group.oldest_waiter_age_after(None).unwrap();
        let after_three = group.oldest_waiter_age_after(Some(3)).unwrap();
        assert!(all > after_three, "{all:?} vs {after_three:?}");
        assert!(after_three < Duration::from_secs(6), "{after_three:?}");
        assert!(group.oldest_waiter_age_after(Some(5)).is_none());
    }
}
