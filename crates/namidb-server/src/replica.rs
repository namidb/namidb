//! 3.6 c-replica: `namidb-server --role replica` (env `NAMIDB_ROLE`).
//!
//! A read replica serves reads of namespaces another process (the primary)
//! writes, from the same object store:
//!
//! * Each namespace is opened as a [`Follower`]: never claimed, never
//!   created, refreshed incrementally. Reads are served from the follower's
//!   published snapshot through the ordinary read paths (HTTP and Bolt).
//! * Nothing is written to the namespace. Every request that would write is
//!   refused before it plans or locks anything ([`Refusal::NotPrimary`]:
//!   HTTP 421 `not_primary`, Bolt `Neo.ClientError.Cluster.NotALeader`), the
//!   writer handle the plumbing expects is a detached session that refuses
//!   every mutation ([`namidb_storage::WriterSession::detached`]), no
//!   maintenance task runs, the snapshot cell takes the follower's snapshots
//!   only, and the object store itself refuses every write but the
//!   follower's retention lease ([`namidb_storage::replica_store::ReplicaStore`]).
//! * The follow loop moves the follower to the primary's head: with
//!   `NAMIDB_REPLICA_PRIMARY_URL` it long-polls the primary's
//!   `GET /v0/replication/head` (a commit is seen about one round trip after
//!   it is published, and nothing is polled while nothing changes); without
//!   it, or while the primary does not answer, it HEADs the next manifest
//!   pointer every `NAMIDB_REPLICA_POLL_INTERVAL` (a namespace without reads
//!   for 30 s every `NAMIDB_REPLICA_IDLE_POLL_INTERVAL`).
//! * Bounded staleness: every answer carries `X-NamiDB-Replica-Lag-Ms` (how
//!   long ago the head was last confirmed) and `X-NamiDB-Version`; a read
//!   that finds the head unconfirmed for longer than
//!   `NAMIDB_REPLICA_MAX_STALENESS` refreshes first and, when the store stays
//!   unreachable, is refused ([`Refusal::Stale`], 503 `replica_stale`).
//! * Read-your-writes: a request carrying `X-NamiDB-Min-Version: N` (or Bolt
//!   bookmarks) waits up to `NAMIDB_REPLICA_MIN_VERSION_WAIT` for version N
//!   and is otherwise refused ([`Refusal::Behind`], 503 `replica_behind`,
//!   Bolt `Neo.TransientError.Transaction.BookmarkTimeout`).
//!
//! The default role is `primary`; nothing in this module runs then except
//! the `GET /v0/replication/head` route, which only reads the published
//! version.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, Weak};
use std::time::Duration;

use axum::extract::{Path, Query, State};
use axum::http::{HeaderMap, HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::Json;
use object_store::ObjectStore;
use serde::Deserialize;
use tracing::{debug, info, warn};

use namidb_bolt::BackendError;
use namidb_query::parser::ast::Query as CypherQuery;
use namidb_storage::follower::{Follower, FollowerOptions};
use namidb_storage::{NamespacePaths, SnapshotCell, WriterSession};

use crate::shared::SharedAppState;
use crate::AppState;

/// Response header naming the role of the server that answered.
pub const ROLE_HEADER: &str = "x-namidb-role";
/// Response header with the replica's staleness: milliseconds since the
/// namespace head was last confirmed.
pub const LAG_HEADER: &str = "x-namidb-replica-lag-ms";

/// What a server process is.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Role {
    /// Claims and writes its namespaces (every release before 3.6).
    #[default]
    Primary,
    /// Follows namespaces a primary writes and serves their reads.
    Replica,
}

impl std::str::FromStr for Role {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "" | "primary" => Ok(Role::Primary),
            "replica" => Ok(Role::Replica),
            other => Err(format!(
                "unknown role `{other}`: expected `primary` or `replica`"
            )),
        }
    }
}

impl Role {
    pub fn as_str(self) -> &'static str {
        match self {
            Role::Primary => "primary",
            Role::Replica => "replica",
        }
    }
}

/// How a replica follows its namespaces. [`ReplicaSettings::from_env`]
/// reads the `NAMIDB_REPLICA_*` knobs.
#[derive(Clone)]
pub struct ReplicaSettings {
    /// Head poll interval of a namespace read in the last 30 s.
    pub poll_interval: Duration,
    /// Head poll interval of a namespace nobody read for 30 s.
    pub idle_poll_interval: Duration,
    /// Longest time since the head was last confirmed that a read is served
    /// without refreshing first; past it a read refreshes, and is refused
    /// when the refresh cannot confirm the head.
    pub max_staleness: Duration,
    /// Longest a request waits for the version it asked for
    /// (`X-NamiDB-Min-Version`, Bolt bookmarks) or for a stale head.
    pub min_version_wait: Duration,
    /// Base URL of the primary (`http(s)://host:port`) for head long-polls;
    /// `None` polls the object store only.
    pub primary_url: Option<String>,
    /// Bearer token for the primary's head route (a read-only token is
    /// enough). Never logged.
    pub primary_token: Option<String>,
    /// How long one head long-poll waits at the primary.
    pub head_wait: Duration,
    /// Serve a write-mode Bolt BEGIN as a read transaction instead of
    /// refusing it (`NAMIDB_REPLICA_WRITE_BEGIN=read`).
    pub write_begin_as_read: bool,
    // 3.6 cf-replica (REP-4)
    /// The primary's Bolt address (`host:port`) that a Bolt ROUTE answer
    /// names as the WRITE server (`NAMIDB_REPLICA_PRIMARY_BOLT_ADDRESS`);
    /// `None` announces no writer.
    pub primary_bolt_address: Option<String>,
}

impl std::fmt::Debug for ReplicaSettings {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ReplicaSettings")
            .field("poll_interval", &self.poll_interval)
            .field("idle_poll_interval", &self.idle_poll_interval)
            .field("max_staleness", &self.max_staleness)
            .field("min_version_wait", &self.min_version_wait)
            .field("primary_url", &self.primary_url.is_some())
            .field("primary_token", &self.primary_token.is_some())
            .field("head_wait", &self.head_wait)
            .field("write_begin_as_read", &self.write_begin_as_read)
            .field("primary_bolt_address", &self.primary_bolt_address)
            .finish()
    }
}

impl Default for ReplicaSettings {
    fn default() -> Self {
        Self {
            poll_interval: Duration::from_millis(500),
            idle_poll_interval: Duration::from_secs(4),
            max_staleness: Duration::from_secs(5),
            min_version_wait: Duration::from_secs(2),
            primary_url: None,
            primary_token: None,
            head_wait: Duration::from_secs(25),
            write_begin_as_read: false,
            primary_bolt_address: None,
        }
    }
}

fn env_duration(name: &str) -> Option<Duration> {
    let raw = std::env::var(name).ok()?;
    match humantime::parse_duration(raw.trim()) {
        Ok(d) => Some(d),
        Err(e) => {
            warn!(knob = name, error = %e, "ignoring an unparsable duration");
            None
        }
    }
}

impl ReplicaSettings {
    pub fn from_env() -> Self {
        let d = Self::default();
        let non_empty = |name: &str| {
            std::env::var(name)
                .ok()
                .map(|v| v.trim().to_string())
                .filter(|v| !v.is_empty())
        };
        Self {
            poll_interval: env_duration("NAMIDB_REPLICA_POLL_INTERVAL")
                .filter(|d| !d.is_zero())
                .unwrap_or(d.poll_interval),
            idle_poll_interval: env_duration("NAMIDB_REPLICA_IDLE_POLL_INTERVAL")
                .filter(|d| !d.is_zero())
                .unwrap_or(d.idle_poll_interval),
            max_staleness: env_duration("NAMIDB_REPLICA_MAX_STALENESS")
                .filter(|d| !d.is_zero())
                .unwrap_or(d.max_staleness),
            min_version_wait: env_duration("NAMIDB_REPLICA_MIN_VERSION_WAIT")
                .unwrap_or(d.min_version_wait),
            primary_url: non_empty("NAMIDB_REPLICA_PRIMARY_URL")
                .map(|u| u.trim_end_matches('/').to_string()),
            primary_token: non_empty("NAMIDB_REPLICA_PRIMARY_TOKEN"),
            head_wait: env_duration("NAMIDB_REPLICA_HEAD_WAIT")
                .filter(|d| !d.is_zero())
                .map(|d| d.min(MAX_HEAD_WAIT))
                .unwrap_or(d.head_wait),
            write_begin_as_read: std::env::var("NAMIDB_REPLICA_WRITE_BEGIN")
                .is_ok_and(|v| v.trim().eq_ignore_ascii_case("read")),
            primary_bolt_address: non_empty("NAMIDB_REPLICA_PRIMARY_BOLT_ADDRESS"),
        }
    }

    // 3.6 cf-replica (REP-3)
    /// How long one head long-poll waits at the primary: `head_wait`, capped
    /// at half the staleness bound so that an idle primary's answer comes
    /// back in time for the store check that keeps the bound
    /// (`NAMIDB_REPLICA_HEAD_WAIT_CAP=0`: `head_wait` as is).
    pub(crate) fn long_poll_wait(&self) -> Duration {
        if env_off("NAMIDB_REPLICA_HEAD_WAIT_CAP") {
            return self.head_wait;
        }
        self.head_wait
            .min(self.max_staleness / 2)
            .max(MIN_LONG_POLL_WAIT)
    }

    /// The longest a read (or readiness) waits for a staleness refresh:
    /// the version wait, but never under [`STALE_REFRESH_FLOOR`] (a zero
    /// `NAMIDB_REPLICA_MIN_VERSION_WAIT` must not cancel every refresh).
    pub(crate) fn stale_refresh_budget(&self) -> Duration {
        self.min_version_wait.max(STALE_REFRESH_FLOOR)
    }
}

fn env_off(name: &str) -> bool {
    std::env::var(name).is_ok_and(|v| matches!(v.trim(), "0" | "false" | "off"))
}

/// Shortest head long-poll wait the staleness cap leaves.
const MIN_LONG_POLL_WAIT: Duration = Duration::from_millis(100);
/// Shortest budget of a staleness refresh.
const STALE_REFRESH_FLOOR: Duration = Duration::from_secs(1);

// 3.6 cf-replica (REP-8)
/// `NAMIDB_REPLICA_REFUSE_WRITES_EARLY=0`: a replica refuses a write only
/// after the version wait and the staleness check (the 3.6 c-replica order).
pub(crate) fn refuse_writes_early() -> bool {
    !env_off("NAMIDB_REPLICA_REFUSE_WRITES_EARLY")
}

// 3.6 cf-replica (REP-4)
/// `NAMIDB_REPLICA_ROUTE_SELF_WRITER=1`: a replica's Bolt ROUTE names
/// itself as the WRITE server (the 3.6 c-replica answer).
pub(crate) fn route_writers(settings: &ReplicaSettings) -> Option<Vec<String>> {
    if std::env::var("NAMIDB_REPLICA_ROUTE_SELF_WRITER")
        .is_ok_and(|v| matches!(v.trim(), "1" | "true" | "on"))
    {
        return None;
    }
    Some(settings.primary_bolt_address.iter().cloned().collect())
}

static BOOT: OnceLock<Option<ReplicaSettings>> = OnceLock::new();

/// Set this process's role before [`crate::run`] (the binary calls it from
/// its `--role` flag). Without a call, `NAMIDB_ROLE` decides.
pub fn configure(role: Role, settings: ReplicaSettings) {
    // 3.8: a replica process hosts follower namespaces only, so its
    // followers' private node-view caches take the node-view tier's place
    // inside the cache maximum (`namidb_storage::set_replica_process`). Set
    // here, by the binary at boot, before storage opens; in-process tests
    // that run a primary next to followers never call this.
    namidb_storage::set_replica_process(role == Role::Replica);
    let _ = BOOT.set((role == Role::Replica).then_some(settings));
}

/// The replica settings when this process boots as a replica.
pub(crate) fn boot_settings() -> Option<ReplicaSettings> {
    BOOT.get_or_init(|| {
        let role = std::env::var("NAMIDB_ROLE")
            .ok()
            .map(|r| r.parse::<Role>())
            .transpose()
            .unwrap_or_else(|e| {
                warn!(error = %e, "NAMIDB_ROLE ignored; serving as primary");
                None
            })
            .unwrap_or_default();
        (role == Role::Replica).then(ReplicaSettings::from_env)
    })
    .clone()
}

// ---------------------------------------------------------------------------
// Counters.

#[derive(Default)]
struct Counters {
    served: AtomicU64,
    waited: AtomicU64,
    refused_not_primary: AtomicU64,
    refused_behind: AtomicU64,
    refused_stale: AtomicU64,
    long_polls: AtomicU64,
    long_poll_errors: AtomicU64,
    head_polls: AtomicU64,
    refresh_errors: AtomicU64,
    head_route_changed: AtomicU64,
    head_route_timeout: AtomicU64,
    head_route_closed: AtomicU64,
    head_route_busy: AtomicU64,
    // 3.6 cf-replica (REP-2)
    long_poll_misses: AtomicU64,
}

static COUNTERS: Counters = Counters {
    served: AtomicU64::new(0),
    waited: AtomicU64::new(0),
    refused_not_primary: AtomicU64::new(0),
    refused_behind: AtomicU64::new(0),
    refused_stale: AtomicU64::new(0),
    long_polls: AtomicU64::new(0),
    long_poll_errors: AtomicU64::new(0),
    head_polls: AtomicU64::new(0),
    refresh_errors: AtomicU64::new(0),
    head_route_changed: AtomicU64::new(0),
    head_route_timeout: AtomicU64::new(0),
    head_route_closed: AtomicU64::new(0),
    head_route_busy: AtomicU64::new(0),
    long_poll_misses: AtomicU64::new(0),
};

/// Every live link, for the metrics page (pruned as links drop).
static LINKS: Mutex<Vec<Weak<ReplicaLink>>> = Mutex::new(Vec::new());

// 3.6 gate r3 (F4)
/// Every live link (shutdown releases their leases).
pub(crate) fn live_links() -> Vec<Arc<ReplicaLink>> {
    let mut links = LINKS.lock().unwrap_or_else(|e| e.into_inner());
    links.retain(|l| l.strong_count() > 0);
    links.iter().filter_map(Weak::upgrade).collect()
}

// ---------------------------------------------------------------------------
// Refusals.

/// Why a replica did not serve a request. Nothing ran in any case, so each
/// is safe to retry (on the primary, or here later).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Refusal {
    /// The request writes.
    NotPrimary,
    /// The requested version is not visible here yet.
    Behind { version: u64, wanted: u64 },
    /// The namespace head could not be confirmed recently enough.
    Stale { lag_ms: u64 },
}

const NOT_PRIMARY_MESSAGE: &str =
    "this server is a read replica and does not accept writes; send writes to the primary";

// 3.6 gate r3 (F6)
/// The Bolt refusal names the remedy: a driver connected with `bolt://`
/// straight to a replica retries `NotALeader` inside managed transactions
/// until its retry window ends.
const BOLT_NOT_PRIMARY_MESSAGE: &str =
    "this server is a read replica and does not accept writes; send writes to the primary \
     endpoint (a driver connected with bolt:// to a replica retries this error in managed \
     transactions until its retry time runs out; use a neo4j:// routing URI or a driver \
     connected to the primary)";

impl Refusal {
    fn count(&self) {
        let counter = match self {
            Refusal::NotPrimary => &COUNTERS.refused_not_primary,
            Refusal::Behind { .. } => &COUNTERS.refused_behind,
            Refusal::Stale { .. } => &COUNTERS.refused_stale,
        };
        counter.fetch_add(1, Ordering::Relaxed);
    }

    /// The HTTP answer: 421 `not_primary`, 503 `replica_behind` or 503
    /// `replica_stale`, each with `X-NamiDB-Role: replica`.
    pub(crate) fn into_response(self) -> Response {
        self.count();
        // 3.8 W6: built from the refusal contract (retryable, Retry-After
        // only on the two retryable codes: 1 s behind, 2 s stale).
        let mut response = match self {
            Refusal::NotPrimary => {
                crate::refusal::Refusal::new("not_primary", NOT_PRIMARY_MESSAGE).into_response()
            }
            Refusal::Behind { version, wanted } => {
                let mut response = crate::refusal::Refusal::new(
                    "replica_behind",
                    format!(
                        "this read replica is at version {version}, below the requested \
                         minimum {wanted}; retry, or read from the primary"
                    ),
                )
                .field("version", version)
                .field("min_version", wanted)
                .into_response();
                response.headers_mut().insert(
                    crate::version_token::VERSION_HEADER,
                    HeaderValue::from(version),
                );
                response
            }
            Refusal::Stale { lag_ms } => crate::refusal::Refusal::new(
                "replica_stale",
                format!(
                    "this read replica could not confirm the latest version for \
                     {lag_ms} ms; retry, or read from the primary"
                ),
            )
            .field("lag_ms", lag_ms)
            .into_response(),
        };
        response
            .headers_mut()
            .insert(ROLE_HEADER, HeaderValue::from_static("replica"));
        response
    }

    /// The Bolt answer.
    pub(crate) fn into_bolt(self) -> BackendError {
        self.count();
        match self {
            Refusal::NotPrimary => BackendError::NotALeader(BOLT_NOT_PRIMARY_MESSAGE.into()),
            Refusal::Behind { version, wanted } => BackendError::BookmarkTimeout(format!(
                "this read replica is at version {version}, below the bookmarked version \
                 {wanted}; retry, or read from the primary"
            )),
            Refusal::Stale { lag_ms } => BackendError::Storage(format!(
                "this read replica could not confirm the latest version for {lag_ms} ms; retry, \
                 or read from the primary"
            )),
        }
    }
}

/// Whether a replica refuses `parsed` before planning it: schema DDL and
/// `CALL { … } IN TRANSACTIONS` write (or run as batched write transactions);
/// every other statement is planned and refused when its plan writes.
pub(crate) fn refuses_before_plan(parsed: &CypherQuery) -> bool {
    parsed.as_create_vector_index().is_some()
        || parsed.as_create_fulltext_index().is_some()
        || parsed.as_drop_vector_index().is_some()
        || parsed.as_drop_fulltext_index().is_some()
        || parsed.as_alter_fulltext_index().is_some()
        || parsed.as_create_constraint().is_some()
        || parsed.as_drop_constraint().is_some()
        || parsed.as_create_index().is_some()
        || parsed.has_call_in_transactions()
}

// 3.6 cf-replica (REP-8)
/// Whether `parsed` writes by its clauses alone (CREATE, MERGE, SET, REMOVE,
/// DELETE at any nesting, schema DDL, `IN TRANSACTIONS`), so a replica can
/// refuse it before it waits for a version or refreshes. `EXPLAIN` runs
/// nothing and is never refused here. Anything this misses is still
/// refused once its plan shows a write.
pub(crate) fn writes_syntactically(parsed: &CypherQuery) -> bool {
    use namidb_query::parser::ast::{Clause, Query, SingleQuery};
    fn clauses_write(clauses: &[Clause]) -> bool {
        clauses.iter().any(|c| match c {
            Clause::Create(_)
            | Clause::Merge(_)
            | Clause::Set(_)
            | Clause::Remove(_)
            | Clause::Delete(_) => true,
            Clause::Foreach(f) => clauses_write(&f.body),
            Clause::CallSubquery(cs) => query_writes(&cs.query),
            _ => false,
        })
    }
    fn single_writes(q: &SingleQuery) -> bool {
        clauses_write(&q.clauses)
    }
    fn query_writes(q: &Query) -> bool {
        single_writes(&q.head) || q.tail.iter().any(|p| single_writes(&p.query))
    }
    !parsed.explain && (refuses_before_plan(parsed) || query_writes(parsed))
}

/// Whether a replica refuses the statement `cypher` before admitting it
/// (see [`writes_syntactically`]); a statement that does not parse is left
/// to the normal path, which reports the error.
pub(crate) fn refuses_statement_early(cypher: &str) -> bool {
    refuse_writes_early()
        && namidb_query::parse(cypher)
            .ok()
            .is_some_and(|parsed| writes_syntactically(&parsed))
}

// ---------------------------------------------------------------------------
// The per-namespace link.

/// One followed namespace of a replica.
pub struct ReplicaLink {
    pub(crate) follower: Arc<Follower>,
    pub(crate) settings: Arc<ReplicaSettings>,
    namespace: String,
    /// Unix ms of the last read served (drives the idle poll interval).
    last_read_ms: AtomicU64,
    http: Option<reqwest::Client>,
    // 3.6 gate r3 (v3-F2)
    /// Whether the replica's store answers (`None`: not watched).
    pub(crate) liveness: Option<Arc<namidb_storage::replica_liveness::StoreLiveness>>,
}

impl std::fmt::Debug for ReplicaLink {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ReplicaLink")
            .field("namespace", &self.namespace)
            .field("version", &self.follower.manifest_version())
            .finish()
    }
}

fn now_ms() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

/// Upper bound of one head long-poll (well under any HTTP request ceiling).
const MAX_HEAD_WAIT: Duration = Duration::from_secs(30);
/// A namespace without reads for this long polls at the idle interval.
const IDLE_AFTER: Duration = Duration::from_secs(30);
/// After a failed long-poll, poll the store for this long before trying the
/// primary again.
const LONG_POLL_BACKOFF: Duration = Duration::from_secs(5);
/// Lease upkeep cadence of the follow loop.
const MAINTAIN_EVERY: Duration = Duration::from_secs(60);
/// After this many consecutive announced-but-unseen versions, the follow
/// loop polls the store for [`LONG_POLL_BACKOFF`] (at least the idle poll
/// interval) before it asks the primary again.
const MISS_FALLBACK_AFTER: u32 = 3;

/// Open `namespace` for following. `store` must already be the replica's
/// read-only store. A namespace that does not exist is `NotFound` (never
/// created).
pub(crate) async fn open_link(
    store: Arc<dyn ObjectStore>,
    paths: NamespacePaths,
    settings: Arc<ReplicaSettings>,
) -> namidb_storage::Result<Arc<ReplicaLink>> {
    let namespace = paths.namespace().as_str().to_string();
    let liveness = crate::replica_answer::liveness_of(&store);
    let options = FollowerOptions {
        cache: namidb_storage::shared_sst_cache(),
        ..FollowerOptions::default()
    };
    let follower = Arc::new(Follower::open(store, paths, options).await?);
    let http = settings.primary_url.as_ref().and_then(|_| {
        reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(5))
            .timeout(settings.head_wait + Duration::from_secs(10))
            .build()
            .map_err(|e| warn!(error = %e, "head long-poll client unavailable; polling the store"))
            .ok()
    });
    let link = Arc::new(ReplicaLink {
        follower,
        settings,
        namespace,
        last_read_ms: AtomicU64::new(now_ms()),
        http,
        liveness,
    });
    {
        let mut links = LINKS.lock().unwrap_or_else(|e| e.into_inner());
        links.retain(|l| l.strong_count() > 0);
        links.push(Arc::downgrade(&link));
    }
    info!(
        namespace = %link.namespace,
        version = link.follower.manifest_version(),
        "following namespace as a read replica"
    );
    Ok(link)
}

/// The writer handle a replica's state carries: detached, holding no claim,
/// refusing every mutation.
pub(crate) fn detached_writer(
    store: Arc<dyn ObjectStore>,
    paths: NamespacePaths,
    link: &ReplicaLink,
) -> namidb_storage::Result<WriterSession> {
    let manifest = link.follower.snapshot().manifest().clone();
    WriterSession::detached(store, paths, manifest)
}

/// Turn a single-tenant state built around a detached writer into a
/// replica's: reads from the follower's cell, writes refused, no group
/// commit, no backup.
pub(crate) fn into_replica_state(mut state: AppState, link: Arc<ReplicaLink>) -> AppState {
    state.snapshot = link.follower.snapshot_cell();
    state.writer_health.mark_read_replica();
    state.group_commit = None;
    state.backup = None;
    state.replica = Some(link);
    state
}

impl ReplicaLink {
    pub(crate) fn lag_ms(&self) -> u64 {
        u64::try_from(self.follower.head_age().as_millis()).unwrap_or(u64::MAX)
    }

    fn note_read(&self) {
        self.last_read_ms.store(now_ms(), Ordering::Relaxed);
    }

    fn idle(&self) -> bool {
        now_ms().saturating_sub(self.last_read_ms.load(Ordering::Relaxed))
            >= IDLE_AFTER.as_millis() as u64
    }

    /// Admit a read: wait for `min_version` when the client asked for one,
    /// refresh first when the head is older than the staleness bound (or
    /// the lease may have lapsed), and refuse when either cannot be met
    /// within the wait budget.
    pub(crate) async fn admit(&self, min_version: Option<u64>) -> Result<(), Refusal> {
        self.note_read();
        let budget = self.settings.min_version_wait;
        if let Some(wanted) = min_version {
            if self.follower.manifest_version() < wanted {
                COUNTERS.waited.fetch_add(1, Ordering::Relaxed);
                let reached = self
                    .follower
                    .await_version(wanted, budget)
                    .await
                    .unwrap_or_else(|e| {
                        COUNTERS.refresh_errors.fetch_add(1, Ordering::Relaxed);
                        debug!(error = %e, "replica refresh failed during a version wait");
                        false
                    });
                if !reached {
                    return Err(Refusal::Behind {
                        version: self.follower.manifest_version(),
                        wanted,
                    });
                }
            }
        }
        if self.follower.head_age() > self.settings.max_staleness || self.follower.needs_refresh() {
            // 3.6 cf-replica (REP-3): single-flight (a refresh that confirmed
            // the head while this one queued answers it), and a budget a zero
            // version wait cannot cancel.
            let since = now_ms();
            let refresh = self.follower.refresh_unless_confirmed_since(since);
            // 3.6 gate r3 (v3-F2): a store declared unreachable gets one
            // short look (enough for one that has just come back), not the
            // whole budget.
            let budget = crate::replica_answer::stale_refresh_budget(self);
            match tokio::time::timeout(budget, refresh).await {
                Ok(Ok(_)) => {}
                Ok(Err(e)) => {
                    COUNTERS.refresh_errors.fetch_add(1, Ordering::Relaxed);
                    debug!(error = %e, "replica refresh before a stale read failed");
                }
                Err(_) => {}
            }
            if self.follower.head_age() > self.settings.max_staleness {
                return Err(Refusal::Stale {
                    lag_ms: self.lag_ms(),
                });
            }
        }
        COUNTERS.served.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    /// HTTP admission from the request headers (`X-NamiDB-Min-Version`; a
    /// malformed value is ignored, as on a primary).
    pub(crate) async fn admit_http(&self, headers: &HeaderMap) -> Result<(), Refusal> {
        let wanted = crate::version_token::min_version_from_headers(headers)
            .ok()
            .flatten();
        self.admit(wanted).await
    }

    /// Bolt admission for the bookmarks a client sent.
    pub(crate) async fn admit_bookmarks(
        &self,
        bookmarks: &[namidb_bolt::Bookmark],
    ) -> Result<(), Refusal> {
        let wanted = namidb_bolt::Bookmark::min_version_for(bookmarks, &self.namespace);
        self.admit(wanted).await
    }

    /// Delete the follower's lease for good (eviction, shutdown): requests
    /// still holding this link are served from the published snapshot
    /// until it is stale, and never write a lease again.
    pub(crate) async fn release(&self) {
        // 3.6 cf-replica (REP-6): close, not just release.
        if let Err(e) = self.follower.close().await {
            debug!(error = %e, namespace = %self.namespace, "replica lease release failed");
        }
    }

    /// Ask the primary for a version above `after`, waiting at most
    /// `head_wait`. `Ok(None)`: the primary has the namespace closed or
    /// nothing changed.
    async fn long_poll(&self, after: u64) -> Result<Option<u64>, String> {
        let (Some(http), Some(base)) = (&self.http, &self.settings.primary_url) else {
            return Err("no primary configured".into());
        };
        COUNTERS.long_polls.fetch_add(1, Ordering::Relaxed);
        let url = format!(
            "{base}/v0/replication/head?after={after}&wait_ms={}",
            self.settings.long_poll_wait().as_millis()
        );
        let mut request = http.get(url).header("x-namidb-namespace", &self.namespace);
        if let Some(token) = &self.settings.primary_token {
            request = request.bearer_auth(token);
        }
        let response = request.send().await.map_err(|e| e.to_string())?;
        if !response.status().is_success() {
            return Err(format!("primary answered {}", response.status()));
        }
        let body: HeadBody = response.json().await.map_err(|e| e.to_string())?;
        if body
            .namespace
            .as_deref()
            .is_some_and(|ns| ns != self.namespace)
        {
            return Err("primary answered for another namespace".into());
        }
        Ok(body.version)
    }
}

#[derive(Debug, Deserialize)]
struct HeadBody {
    version: Option<u64>,
    #[serde(default)]
    namespace: Option<String>,
}

/// Follow `link`'s namespace until `cancel` turns true (eviction or
/// shutdown). Holds the link only, never the namespace state.
pub(crate) fn spawn_follow_loop(
    link: Arc<ReplicaLink>,
    mut cancel: tokio::sync::watch::Receiver<bool>,
) -> tokio::task::JoinHandle<()> {
    tokio::spawn(async move {
        let mut long_poll_after: Option<tokio::time::Instant> = None;
        let mut last_maintain = tokio::time::Instant::now();
        let mut failing = false;
        // 3.6 cf-replica (REP-2): consecutive "changed" answers of the
        // primary whose refresh found nothing newer in the store.
        let mut misses: u32 = 0;
        loop {
            if *cancel.borrow() {
                break;
            }
            let version = link.follower.manifest_version();
            let long_poll_ready = link.http.is_some()
                && long_poll_after.is_none_or(|at| tokio::time::Instant::now() >= at);
            let mut announced = false;
            // Wait for a reason to look at the head.
            let refresh_now = if long_poll_ready {
                let asked = tokio::time::Instant::now();
                let outcome = tokio::select! {
                    biased;
                    _ = cancel.changed() => break,
                    outcome = link.long_poll(version) => outcome,
                };
                let unchanged = match outcome {
                    Ok(Some(v)) if v > version => {
                        announced = true;
                        None
                    }
                    Ok(Some(v)) if v == version => {
                        // Nothing new at the primary. The store stays the
                        // authority for staleness: one pointer check once
                        // half the bound has passed (a primary's view is a
                        // hint, never a confirmation).
                        Some(link.follower.head_age() >= link.settings.max_staleness / 2)
                    }
                    Ok(_) => {
                        // Closed at the primary, or behind us (a restarted
                        // primary): poll the store for the idle wait.
                        long_poll_after =
                            Some(tokio::time::Instant::now() + link.settings.idle_poll_interval);
                        Some(true)
                    }
                    Err(e) => {
                        COUNTERS.long_poll_errors.fetch_add(1, Ordering::Relaxed);
                        debug!(error = %e, namespace = %link.namespace, "head long-poll failed");
                        long_poll_after = Some(tokio::time::Instant::now() + LONG_POLL_BACKOFF);
                        Some(true)
                    }
                };
                match unchanged {
                    None => true,
                    Some(check_store) => {
                        // A primary that answers at once (its waiter cap is
                        // full, or a proxy cuts the wait) must not turn this
                        // loop into a busy one.
                        // 3.6 cf-replica (REP-3): a store check that is due
                        // runs first (the staleness bound depends on it);
                        // the next answer is spaced, as that check resets
                        // the head's age.
                        let spacing = if check_store {
                            Duration::ZERO
                        } else {
                            link.settings.poll_interval.saturating_sub(asked.elapsed())
                        };
                        if !spacing.is_zero() {
                            tokio::select! {
                                biased;
                                _ = cancel.changed() => break,
                                _ = tokio::time::sleep(spacing) => {}
                            }
                        }
                        check_store
                    }
                }
            } else {
                let interval = if link.idle() {
                    link.settings.idle_poll_interval
                } else {
                    link.settings.poll_interval
                };
                tokio::select! {
                    biased;
                    _ = cancel.changed() => break,
                    _ = tokio::time::sleep(interval) => {}
                }
                true
            };
            if refresh_now {
                COUNTERS.head_polls.fetch_add(1, Ordering::Relaxed);
                let refreshed = tokio::select! {
                    biased;
                    _ = cancel.changed() => break,
                    r = link.follower.refresh() => r,
                };
                match refreshed {
                    Ok(outcome) => {
                        if failing {
                            info!(namespace = %link.namespace, version = outcome.version, "replica refresh recovered");
                        }
                        failing = false;
                        // 3.6 cf-replica (REP-2): the primary announced a
                        // version the store does not show (another store or
                        // root, or not visible yet). Space the next ask, back
                        // off on repeats and poll the store for a while
                        // instead, rather than spin on an answer that comes
                        // back at once.
                        if announced && link.follower.manifest_version() <= version {
                            misses = misses.saturating_add(1);
                            COUNTERS.long_poll_misses.fetch_add(1, Ordering::Relaxed);
                            if misses == 1 || misses.is_multiple_of(MISS_FALLBACK_AFTER) {
                                debug!(
                                    namespace = %link.namespace,
                                    version,
                                    misses,
                                    "the primary announced a version the store does not show"
                                );
                            }
                            if misses >= MISS_FALLBACK_AFTER {
                                long_poll_after = Some(
                                    tokio::time::Instant::now()
                                        + LONG_POLL_BACKOFF.max(link.settings.idle_poll_interval),
                                );
                            }
                            let spacing = link
                                .settings
                                .poll_interval
                                .saturating_mul(1u32 << (misses - 1).min(4))
                                .min(LONG_POLL_BACKOFF);
                            tokio::select! {
                                biased;
                                _ = cancel.changed() => break,
                                _ = tokio::time::sleep(spacing) => {}
                            }
                        } else if announced {
                            misses = 0;
                        }
                    }
                    Err(e) => {
                        COUNTERS.refresh_errors.fetch_add(1, Ordering::Relaxed);
                        if !failing {
                            warn!(error = %e, namespace = %link.namespace, "replica refresh failed; serving the last version");
                        }
                        failing = true;
                        // Do not spin on a failing store.
                        tokio::select! {
                            biased;
                            _ = cancel.changed() => break,
                            _ = tokio::time::sleep(link.settings.poll_interval) => {}
                        }
                    }
                }
            }
            if last_maintain.elapsed() >= MAINTAIN_EVERY {
                last_maintain = tokio::time::Instant::now();
                tokio::select! {
                    biased;
                    _ = cancel.changed() => break,
                    () = link.follower.maintain() => {}
                }
            }
        }
        debug!(namespace = %link.namespace, "replica follow loop stopped");
    })
}

// ---------------------------------------------------------------------------
// HTTP surface.

/// Stamp the replica headers (role, lag) on an answer.
pub(crate) fn stamp(mut response: Response, link: Option<&Arc<ReplicaLink>>) -> Response {
    if let Some(link) = link {
        let headers = response.headers_mut();
        headers.insert(ROLE_HEADER, HeaderValue::from_static("replica"));
        headers.insert(LAG_HEADER, HeaderValue::from(link.lag_ms()));
    }
    response
}

/// 3.6 gatefix2 (F2): [`stamp`] for a read's answer. A read admitted fresh
/// whose run outlasted the staleness bound while the head could not be
/// confirmed (a store outage hung it) is answered 503 `replica_stale`
/// instead of 200 past the bound. `NAMIDB_REPLICA_STALE_AT_RESPONSE=0`
/// keeps the 200 (3.6.0-rc2).
pub(crate) fn stamp_read(
    response: Response,
    link: Option<&Arc<ReplicaLink>>,
    ticket: Option<&crate::replica_answer::ReadTicket>,
) -> Response {
    // 3.6 gate r3 (v3-F2): bound by the age of the read's own snapshot.
    if let (Some(link), Some(ticket)) = (link, ticket) {
        if crate::replica_answer::snapshot_age_enabled() {
            return crate::replica_answer::answer_http(response, link, ticket);
        }
    }
    if let Some(link) = link {
        if response.status().is_success()
            && stale_at_response_enabled()
            && link.follower.head_age() > link.settings.max_staleness
        {
            let refusal = Refusal::Stale {
                lag_ms: link.lag_ms(),
            };
            return stamp(refusal.into_response(), Some(link));
        }
    }
    stamp(response, link)
}

pub(crate) fn stale_at_response_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        !std::env::var("NAMIDB_REPLICA_STALE_AT_RESPONSE")
            .is_ok_and(|raw| matches!(raw.trim(), "0" | "false" | "off" | "no"))
    })
}

/// Readiness of a replica namespace: 200 while the head was confirmed within
/// the staleness bound (refreshing first when it was not), 503 otherwise.
pub(crate) async fn health_response(
    link: &Arc<ReplicaLink>,
    memory: &crate::memory::MemoryGovernor,
    warm: &namidb_storage::warm_status::WarmStatus,
    wants_warm: bool,
) -> Response {
    let _ = memory.sample();
    // 3.6 cf-replica (REP-3): single-flight, with a non-zero budget.
    let since = now_ms();
    let fresh = match tokio::time::timeout(link.settings.stale_refresh_budget(), async {
        if link.follower.head_age() > link.settings.max_staleness {
            let _ = link.follower.refresh_unless_confirmed_since(since).await;
        }
    })
    .await
    {
        Ok(()) | Err(_) => link.follower.head_age() <= link.settings.max_staleness,
    };
    // 3.8: not while nothing is running (the guard reclaims and admits).
    let memory_pressure = memory.refusing_for_memory();
    let ready = fresh && !memory_pressure;
    // 3.8 W8: a replica that has not warmed up yet answers `warming` to
    // `?ready=warm` (a stale or memory-pressed one answers its own 503).
    if ready {
        if let Some(warming) = crate::warming_refusal(&link.namespace, warm, wants_warm) {
            return stamp(warming, Some(link));
        }
    }
    // 3.7: the stamp of the version this replica serves.
    let storage_format =
        crate::StorageFormatStamp::of(&link.follower.snapshot().manifest().manifest);
    let body = serde_json::json!({
        "status": if ready { "ok" } else { "degraded" },
        "role": "replica",
        "namespace": link.namespace,
        "manifest_version": link.follower.manifest_version(),
        "lag_ms": link.lag_ms(),
        "max_staleness_ms": link.settings.max_staleness.as_millis() as u64,
        "stale": !fresh,
        "memory_resident_bytes": memory.resident_bytes(),
        "memory_max_bytes": memory.max_bytes(),
        "memory_pressure": memory_pressure,
        "namespace_storage_format": storage_format,
        "warm": warm.report(),
    });
    let code = if ready {
        StatusCode::OK
    } else {
        StatusCode::SERVICE_UNAVAILABLE
    };
    stamp((code, Json(body)).into_response(), Some(link))
}

/// `GET /v0/replication/head` query.
#[derive(Debug, Default, Deserialize)]
pub(crate) struct HeadQuery {
    /// Answer once the published version is above this one.
    after: Option<u64>,
    /// Longest wait, in ms (capped at 30 s).
    wait_ms: Option<u64>,
}

/// Wait on `cell` until its version passes `query.after` (or the wait ends)
/// and answer `{"version", "namespace", "role"}`.
/// Bound on concurrently waiting head long-polls per process
/// (`NAMIDB_REPLICATION_HEAD_MAX_WAITERS`, default 512; `0` answers every
/// long-poll at once). The route is mounted outside the process-wide
/// request cap, so waiting replicas never crowd out queries; a long-poll
/// over this bound answers the current version immediately.
fn head_waiters() -> &'static tokio::sync::Semaphore {
    static WAITERS: OnceLock<tokio::sync::Semaphore> = OnceLock::new();
    WAITERS.get_or_init(|| {
        let n = std::env::var("NAMIDB_REPLICATION_HEAD_MAX_WAITERS")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(512);
        tokio::sync::Semaphore::new(n)
    })
}

/// `NAMIDB_REPLICATION_HEAD=0` removes `GET /v0/replication/head` (404, as
/// before 3.6); replicas then poll the store only.
fn head_route_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        !std::env::var("NAMIDB_REPLICATION_HEAD")
            .is_ok_and(|v| matches!(v.trim(), "0" | "false" | "off"))
    })
}

async fn head_on_cell(
    cell: Arc<SnapshotCell>,
    namespace: &str,
    role: Role,
    lag_ms: Option<u64>,
    query: HeadQuery,
) -> Response {
    let permit = head_waiters().try_acquire().ok();
    let wait = if permit.is_some() {
        Duration::from_millis(query.wait_ms.unwrap_or(0)).min(MAX_HEAD_WAIT)
    } else {
        COUNTERS.head_route_busy.fetch_add(1, Ordering::Relaxed);
        Duration::ZERO
    };
    let mut rx = cell.subscribe_versions();
    drop(cell);
    let mut version = *rx.borrow_and_update();
    if let Some(after) = query.after {
        if version <= after && !wait.is_zero() {
            let deadline = tokio::time::Instant::now() + wait;
            loop {
                match tokio::time::timeout_at(deadline, rx.changed()).await {
                    Ok(Ok(())) => {
                        version = *rx.borrow_and_update();
                        if version > after {
                            COUNTERS.head_route_changed.fetch_add(1, Ordering::Relaxed);
                            break;
                        }
                    }
                    Ok(Err(_)) => {
                        COUNTERS.head_route_closed.fetch_add(1, Ordering::Relaxed);
                        break;
                    }
                    Err(_) => {
                        COUNTERS.head_route_timeout.fetch_add(1, Ordering::Relaxed);
                        break;
                    }
                }
            }
        }
    }
    let mut body = serde_json::json!({
        "version": version,
        "namespace": namespace,
        "role": role.as_str(),
    });
    if let Some(lag_ms) = lag_ms {
        body["lag_ms"] = serde_json::json!(lag_ms);
    }
    drop(permit);
    Json(body).into_response()
}

/// `GET /v0/replication/head` (single-tenant, both roles).
pub(crate) async fn head_single(
    State(state): State<AppState>,
    Query(query): Query<HeadQuery>,
) -> Response {
    if !head_route_enabled() {
        return StatusCode::NOT_FOUND.into_response();
    }
    let (role, lag) = match &state.replica {
        Some(link) => (Role::Replica, Some(link.lag_ms())),
        None => (Role::Primary, None),
    };
    let response = head_on_cell(
        Arc::clone(&state.snapshot),
        &state.namespace,
        role,
        lag,
        query,
    )
    .await;
    stamp(response, state.replica.as_ref())
}

/// `GET /:namespace/v0/replication/head` (multi-tenant, both roles). A
/// namespace this process has not opened answers `{"version": null}` at
/// once: it is not opened (and on a primary, not claimed) just to answer.
pub(crate) async fn head_multi(
    Path(namespace): Path<String>,
    State(shared): State<SharedAppState>,
    Query(query): Query<HeadQuery>,
) -> Response {
    head_multi_for(&shared, namespace, query).await
}

/// `GET /v0/replication/head` (multi-tenant; namespace from the
/// `X-NamiDB-Namespace` header or the default).
pub(crate) async fn head_multi_unprefixed(
    State(shared): State<SharedAppState>,
    headers: HeaderMap,
    Query(query): Query<HeadQuery>,
) -> Response {
    let namespace = crate::namespace_from_header(&shared, &headers);
    head_multi_for(&shared, namespace, query).await
}

async fn head_multi_for(shared: &SharedAppState, namespace: String, query: HeadQuery) -> Response {
    if !head_route_enabled() {
        return StatusCode::NOT_FOUND.into_response();
    }
    let role = if shared.registry.replica_settings().is_some() {
        Role::Replica
    } else {
        Role::Primary
    };
    let Some(ns) = shared.registry.get_if_open(&namespace).await else {
        COUNTERS.head_route_closed.fetch_add(1, Ordering::Relaxed);
        return Json(serde_json::json!({
            "version": null,
            "namespace": namespace,
            "role": role.as_str(),
        }))
        .into_response();
    };
    let cell = Arc::clone(&ns.snapshot);
    let link = ns.replica.clone();
    drop(ns);
    let lag = link.as_ref().map(|l| l.lag_ms());
    let response = head_on_cell(cell, &namespace, role, lag, query).await;
    stamp(response, link.as_ref())
}

/// Admin routes a replica still serves: the query list, cancelling a query
/// and listing restore points (reads). Everything else writes.
fn admin_allowed_on_replica(method: &axum::http::Method, path: &str) -> bool {
    let path = path.trim_end_matches('/');
    (method == axum::http::Method::GET
        && (path.ends_with("/admin/queries") || path.ends_with("/admin/restore-points")))
        || (method == axum::http::Method::POST
            && path.contains("/admin/queries/")
            && path.ends_with("/cancel"))
}

/// Middleware on the single-tenant admin routes: a replica answers 421 to
/// every admin route that writes.
pub(crate) async fn refuse_admin_single(
    State(state): State<AppState>,
    request: axum::extract::Request,
    next: axum::middleware::Next,
) -> Response {
    if state.replica.is_some() && !admin_allowed_on_replica(request.method(), request.uri().path())
    {
        return Refusal::NotPrimary.into_response();
    }
    next.run(request).await
}

/// Middleware on the multi-tenant admin routes.
pub(crate) async fn refuse_admin_multi(
    State(shared): State<SharedAppState>,
    request: axum::extract::Request,
    next: axum::middleware::Next,
) -> Response {
    if shared.registry.replica_settings().is_some()
        && !admin_allowed_on_replica(request.method(), request.uri().path())
    {
        return Refusal::NotPrimary.into_response();
    }
    next.run(request).await
}

/// Wrap a store for a replica.
/// 3.6 gate r3 (v3-F2): its reads are watched
/// ([`namidb_storage::replica_liveness`]).
pub(crate) fn replica_store(store: Arc<dyn ObjectStore>) -> Arc<dyn ObjectStore> {
    crate::replica_answer::watched_replica_store(store, crate::replica_answer::store_silence())
}

// ---------------------------------------------------------------------------
// Metrics (rendered from `metrics.rs`).

pub(crate) fn render_metrics(out: &mut String) {
    use std::fmt::Write as _;
    let links: Vec<Arc<ReplicaLink>> = {
        let mut links = LINKS.lock().unwrap_or_else(|e| e.into_inner());
        links.retain(|l| l.strong_count() > 0);
        links.iter().filter_map(Weak::upgrade).collect()
    };
    let max_lag = links.iter().map(|l| l.lag_ms()).max().unwrap_or(0);
    let c = &COUNTERS;
    let _ = writeln!(
        out,
        "# HELP namidb_replica_namespaces Namespaces this process follows as a read replica."
    );
    let _ = writeln!(out, "# TYPE namidb_replica_namespaces gauge");
    let _ = writeln!(out, "namidb_replica_namespaces {}", links.len());
    let _ = writeln!(
        out,
        "# HELP namidb_replica_lag_seconds Largest time since a followed namespace's head was \
         last confirmed (bounded staleness)."
    );
    let _ = writeln!(out, "# TYPE namidb_replica_lag_seconds gauge");
    let _ = writeln!(
        out,
        "namidb_replica_lag_seconds {:.3}",
        max_lag as f64 / 1000.0
    );
    let _ = writeln!(
        out,
        "# HELP namidb_replica_requests_total Requests a read replica admitted or refused."
    );
    let _ = writeln!(out, "# TYPE namidb_replica_requests_total counter");
    for (outcome, value) in [
        ("served", &c.served),
        ("waited_for_version", &c.waited),
        ("not_primary", &c.refused_not_primary),
        ("replica_behind", &c.refused_behind),
        ("replica_stale", &c.refused_stale),
    ] {
        let _ = writeln!(
            out,
            "namidb_replica_requests_total{{outcome=\"{outcome}\"}} {}",
            value.load(Ordering::Relaxed)
        );
    }
    let _ = writeln!(
        out,
        "# HELP namidb_replica_follow_total Work of the replica follow loops."
    );
    let _ = writeln!(out, "# TYPE namidb_replica_follow_total counter");
    for (kind, value) in [
        ("long_poll", &c.long_polls),
        ("long_poll_error", &c.long_poll_errors),
        ("head_check", &c.head_polls),
        ("refresh_error", &c.refresh_errors),
        // 3.6 cf-replica
        ("long_poll_miss", &c.long_poll_misses),
    ] {
        let _ = writeln!(
            out,
            "namidb_replica_follow_total{{kind=\"{kind}\"}} {}",
            value.load(Ordering::Relaxed)
        );
    }
    let _ = writeln!(
        out,
        "# HELP namidb_replica_writes_refused_total Writes refused below the request paths: \
         object-store mutations (store) and snapshot publishes into a follower's cell (cell). \
         Expected to stay 0."
    );
    let _ = writeln!(out, "# TYPE namidb_replica_writes_refused_total counter");
    let _ = writeln!(
        out,
        "namidb_replica_writes_refused_total{{layer=\"store\"}} {}",
        namidb_storage::replica_store::refused_writes()
    );
    let _ = writeln!(
        out,
        "namidb_replica_writes_refused_total{{layer=\"cell\"}} {}",
        namidb_storage::read::follower_cell_stores_refused()
    );
    let f = namidb_storage::follower_counters();
    let _ = writeln!(
        out,
        "# HELP namidb_follower_cache_total Advanced follower versions that carried their read \
         caches (no node data changed) or got fresh ones."
    );
    let _ = writeln!(out, "# TYPE namidb_follower_cache_total counter");
    let _ = writeln!(
        out,
        "namidb_follower_cache_total{{kind=\"carried\"}} {}",
        f.cache_carries
    );
    let _ = writeln!(
        out,
        "namidb_follower_cache_total{{kind=\"rebuilt\"}} {}",
        f.cache_rebuilds
    );
    // 3.6 cf-replica
    let _ = writeln!(
        out,
        "namidb_follower_cache_total{{kind=\"shed\"}} {}",
        f.cache_sheds
    );
    let _ = writeln!(
        out,
        "# HELP namidb_follower_checks_total Follower head work avoided or added: staleness \
         refreshes answered by another caller's confirmation (coalesced) and pointer checks \
         of a version another writer produced (lineage)."
    );
    let _ = writeln!(out, "# TYPE namidb_follower_checks_total counter");
    let _ = writeln!(
        out,
        "namidb_follower_checks_total{{kind=\"coalesced\"}} {}",
        f.refreshes_coalesced
    );
    let _ = writeln!(
        out,
        "namidb_follower_checks_total{{kind=\"lineage\"}} {}",
        f.lineage_checks
    );
    let _ = writeln!(
        out,
        "# HELP namidb_replication_head_total Answers of GET /v0/replication/head long-polls."
    );
    let _ = writeln!(out, "# TYPE namidb_replication_head_total counter");
    for (outcome, value) in [
        ("changed", &c.head_route_changed),
        ("timeout", &c.head_route_timeout),
        ("closed", &c.head_route_closed),
        ("busy", &c.head_route_busy),
    ] {
        let _ = writeln!(
            out,
            "namidb_replication_head_total{{outcome=\"{outcome}\"}} {}",
            value.load(Ordering::Relaxed)
        );
    }
}
