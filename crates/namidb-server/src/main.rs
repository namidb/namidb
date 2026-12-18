//! Entry point for the `namidb-server` binary.
//!
//! Parses CLI flags + env vars, calls [`namidb_server::run`].

use std::time::Duration;

use clap::Parser;

fn parse_positive_usize(value: &str) -> Result<usize, String> {
    let parsed = value
        .parse::<usize>()
        .map_err(|error| format!("expected a positive byte count: {error}"))?;
    if parsed == 0 {
        return Err("expected a positive byte count, got zero".to_string());
    }
    Ok(parsed)
}

#[derive(Parser, Debug)]
#[command(
    name = "namidb-server",
    version,
    about = "HTTP server exposing a NamiDB namespace over REST"
)]
struct Cli {
    /// Storage URI. Examples:
    ///   file:///var/lib/namidb?ns=prod
    ///   s3://my-bucket/data?ns=prod&region=us-east-1
    ///   gs://my-bucket?ns=prod
    ///   az://acct/container?ns=prod
    ///   memory://demo
    #[arg(long, env = "NAMIDB_STORE")]
    store: String,

    /// Address to bind. Defaults to `0.0.0.0:8080`.
    #[arg(long, env = "NAMIDB_LISTEN", default_value = "0.0.0.0:8080")]
    listen: std::net::SocketAddr,

    /// Bearer token required for `/v0/cypher` and `/v0/admin/*`. Grants
    /// read-write access. When unset (and no `--auth-tokens-file` or JWT
    /// config), the server refuses to start unless `--no-auth` is passed.
    #[arg(long, env = "NAMIDB_AUTH_TOKEN")]
    auth_token: Option<String>,

    /// Explicitly run WITHOUT authentication: every request gets anonymous
    /// read-write access. Required to boot when no auth source is configured;
    /// never combine with a port exposed beyond localhost.
    /// Accepts `1/0/true/false/yes/no/on/off` (bare `--no-auth` means true).
    #[arg(
        long,
        env = "NAMIDB_NO_AUTH",
        default_value_t = false,
        num_args = 0..=1,
        require_equals = true,
        default_missing_value = "true",
        action = clap::ArgAction::Set,
        value_parser = clap::builder::BoolishValueParser::new()
    )]
    no_auth: bool,

    /// Group-commit coalescing window (RFC-034): concurrently arriving
    /// writes share one WAL append + manifest CAS, lifting the interactive
    /// write floor at the cost of up to this much extra latency per lone
    /// write. `0s` (the default) keeps inline per-request commits.
    /// Recommended starting point on real object storage: `2ms`-`5ms`.
    #[arg(
        long,
        env = "NAMIDB_GROUP_COMMIT_WINDOW",
        default_value = "0s",
        value_parser = humantime::parse_duration,
    )]
    group_commit_window: Duration,

    /// Enable `POST /v0/admin/backup` (and, with `--multi-tenant`, admin
    /// restore) and restrict where they copy: a backup's `to` and a restore's
    /// `from` must use this scheme and bucket, sit at or below this path (no
    /// `.`, `..` or empty segments), and add no query parameter but `ns`.
    /// The prefix carries the store options, which requests must repeat
    /// exactly, e.g.
    /// `s3://backups-bucket/namidb?endpoint=http://minio:9000&allow_http=true`.
    /// Unset = the endpoints are disabled.
    #[arg(long, env = "NAMIDB_BACKUP_TARGET_URI")]
    backup_target_uri: Option<String>,

    /// Path to a JSON file of tokens, each with a `read-only` or `read-write`
    /// role, e.g. `{ "tokens": [{ "name": "ci", "token": "…", "role":
    /// "read-write" }, { "token": "…", "role": "read-only" }] }`. Takes
    /// precedence over `--auth-token`; lets you hand out read-only tokens and
    /// keep secrets out of the process arguments.
    #[arg(long, env = "NAMIDB_AUTH_TOKENS_FILE")]
    auth_tokens_file: Option<std::path::PathBuf>,

    /// How often to re-read `--auth-tokens-file` and hot-swap the token set
    /// without a restart (write the file atomically: temp + rename). A
    /// malformed or emptied file keeps the current set serving. `0s`
    /// disables the reload task.
    #[arg(
        long,
        env = "NAMIDB_AUTH_TOKENS_RELOAD_INTERVAL",
        default_value = "10s",
        value_parser = humantime::parse_duration,
    )]
    auth_tokens_reload_interval: Duration,

    // ── OIDC/JWT auth (only compiled with the `jwt` feature) ──────────
    /// JWKS URL to fetch signing keys for bearer-token JWT validation.
    /// Setting `--jwt-jwks-url` enables JWT auth: a bearer token is first
    /// validated as a JWT (sig + exp + iss + aud), then its group claim is
    /// mapped to a role. Requires the `jwt` build feature.
    #[cfg(feature = "jwt")]
    #[arg(long, env = "NAMIDB_JWT_JWKS_URL")]
    jwt_jwks_url: Option<String>,
    /// Expected JWT `iss` claim. [env: NAMIDB_JWT_ISSUER=]
    #[cfg(feature = "jwt")]
    #[arg(long, env = "NAMIDB_JWT_ISSUER")]
    jwt_issuer: Option<String>,
    /// Expected JWT `aud` claim. [env: NAMIDB_JWT_AUDIENCE=]
    #[cfg(feature = "jwt")]
    #[arg(long, env = "NAMIDB_JWT_AUDIENCE")]
    jwt_audience: Option<String>,
    /// JWT claim holding the user's groups (default `groups`).
    #[cfg(feature = "jwt")]
    #[arg(long, env = "NAMIDB_JWT_GROUPS_CLAIM", default_value = "groups")]
    jwt_groups_claim: String,
    /// Group that grants read-write access.
    #[cfg(feature = "jwt")]
    #[arg(long, env = "NAMIDB_JWT_WRITE_GROUP")]
    jwt_write_group: Option<String>,
    /// Group that grants read-only access (write group wins if both match).
    #[cfg(feature = "jwt")]
    #[arg(long, env = "NAMIDB_JWT_READ_GROUP")]
    jwt_read_group: Option<String>,
    /// JWT claim listing the namespaces a token may reach (multi-tenant
    /// scoping). Unset = tokens reach every namespace.
    #[cfg(feature = "jwt")]
    #[arg(long, env = "NAMIDB_JWT_NAMESPACES_CLAIM")]
    jwt_namespaces_claim: Option<String>,

    /// External policy-decision-point URL (OPA-style data API), e.g.
    /// `http://opa:8181/v1/data/namidb/allow`. When set, every query and DDL
    /// is checked against the policy (fail-closed). Requires the `pdp` build
    /// feature; unset = no external policy.
    #[cfg(feature = "pdp")]
    #[arg(long, env = "NAMIDB_PDP_URL")]
    pdp_url: Option<String>,

    /// Interval at which the memtable is flushed to L0 SSTs in the
    /// background. Set to `0s` to disable periodic flush (callers
    /// must POST /v0/admin/flush manually).
    #[arg(
        long,
        env = "NAMIDB_FLUSH_INTERVAL",
        default_value = "30s",
        value_parser = humantime::parse_duration,
    )]
    flush_interval: Duration,

    /// Interval at which the background maintenance task compacts L0 SSTs
    /// (collapsing each bucket to a single L1 SST to keep read
    /// amplification bounded) and then sweeps orphaned SST bodies. Set to
    /// `0s` to disable maintenance entirely.
    #[arg(
        long,
        env = "NAMIDB_COMPACTION_INTERVAL",
        default_value = "300s",
        value_parser = humantime::parse_duration,
    )]
    compaction_interval: Duration,

    /// Minimum age an unreachable SST/manifest/pointer/WAL object must reach
    /// before the sweep may delete it. Live readers are protected separately
    /// by the exact retention horizon; this age is the secondary guard for an
    /// uploaded body whose manifest/pointer CAS has not landed yet.
    #[arg(
        long,
        env = "NAMIDB_SWEEP_MIN_AGE",
        default_value = "24h",
        value_parser = humantime::parse_duration,
    )]
    sweep_min_age: Duration,

    /// Age guard for an object referenced by a manifest version the sweep
    /// retires and by no retained one (a compaction input merged away, a
    /// replaced search segment, a flushed WAL segment), and for the retired
    /// manifest versions themselves. Such an object was installed once, so
    /// it is not an upload waiting for its CAS and does not need
    /// `--sweep-min-age`; capped at that value.
    #[arg(
        long,
        env = "NAMIDB_SWEEP_SUPERSEDED_MIN_AGE",
        default_value = "1h",
        value_parser = humantime::parse_duration,
    )]
    sweep_superseded_min_age: Duration,

    /// Delete unreachable immutable bodies, WALs, manifests, and pointers
    /// during the sweep. On by default: the retention horizon (RFC-027) makes
    /// deletion safe by construction (an object referenced by no manifest
    /// version from the horizon to current is unreachable by any reader).
    /// Set to `false` for a dry-run that only logs what it would free.
    #[arg(
        long,
        env = "NAMIDB_SWEEP_DELETE",
        default_value_t = true,
        action = clap::ArgAction::Set,
        value_parser = clap::builder::BoolishValueParser::new()
    )]
    sweep_delete: bool,

    /// Largest difference between this host's clock and the object store's
    /// clock at which maintenance still refreshes the restore point window
    /// and deletes. Each maintenance cycle and each admin sweep overwrites
    /// and HEADs `<namespace>/gc/clock-probe` first; when the clocks differ
    /// by more, or the probe fails, the cycle refreshes nothing and deletes
    /// nothing (admin sweep: 503 `clock_skew` / `clock_probe_failed`), and
    /// otherwise every cutoff is computed from the earlier of the store's
    /// time and this host's time. `0s` turns
    /// the probe off.
    #[arg(
        long,
        env = "NAMIDB_SWEEP_MAX_CLOCK_SKEW",
        default_value = "300s",
        value_parser = humantime::parse_duration,
    )]
    sweep_max_clock_skew: Duration,

    /// Sweep on the first maintenance tick after a namespace opens and then
    /// every this many ticks (`--compaction-interval` each). The restore
    /// point window lease is still refreshed every tick. `1` sweeps every
    /// tick; a larger value cuts the sweep's LIST requests by that factor
    /// and delays reclaim by at most that many intervals.
    #[arg(
        long,
        env = "NAMIDB_SWEEP_EVERY_TICKS",
        default_value_t = 1,
        value_parser = clap::value_parser!(u32).range(1..)
    )]
    sweep_every_ticks: u32,

    /// Re-check the retention pin leases every this many deletions of a
    /// sweep pass and stop the pass when a backup, clone or point-in-time
    /// copy took a lease below its horizon meanwhile. `0` keeps only the
    /// re-check before the first deletion.
    #[arg(long, env = "NAMIDB_SWEEP_PIN_RECHECK_EVERY", default_value_t = 1000)]
    sweep_pin_recheck_every: usize,

    /// Thin restore points: inside the restore point window, delete the
    /// optional range accelerators (`.nloc2`, `.nloc`, `.npp`, `.epidx`, and
    /// a paged `.pidx` whose `.bin` sits beside it) of SSTs no live reader,
    /// lease or index build uses. Each is first marked under
    /// `<namespace>/gc/marks/` and deleted by a later sweep once the mark is
    /// `--sweep-thin-grace` old and it is still eligible. Restores and clones
    /// of those points stay exact and read them from the SST bodies (slower
    /// until a compaction rewrites them). Off by default.
    #[arg(
        long,
        env = "NAMIDB_SWEEP_THIN_ACCELERATORS",
        default_value_t = false,
        action = clap::ArgAction::Set,
        value_parser = clap::builder::BoolishValueParser::new()
    )]
    sweep_thin_accelerators: bool,

    /// How long a thinning mark waits before its accelerators are deleted
    /// (floored at 15 minutes).
    #[arg(
        long,
        env = "NAMIDB_SWEEP_THIN_GRACE",
        default_value = "1h",
        value_parser = humantime::parse_duration,
    )]
    sweep_thin_grace: Duration,

    /// Most accelerators one sweep pass deletes by thinning; the rest wait
    /// for the next pass.
    #[arg(
        long,
        env = "NAMIDB_SWEEP_MAX_THIN_DELETES",
        default_value_t = 50_000,
        value_parser = clap::value_parser!(u64).range(1..)
    )]
    sweep_max_thin_deletes: u64,

    /// How long every committed version of the namespace stays restorable
    /// for a point-in-time backup (`as_of` on `POST /v0/admin/backup`, listed
    /// by `GET /v0/admin/restore-points`), e.g. `24h` or `7d`. The sweep keeps
    /// that much history and everything it references, so storage grows by
    /// what the namespace writes in that window. `0` (the default) turns it
    /// off. Needs `--compaction-interval` above zero.
    #[arg(
        long,
        env = "NAMIDB_RESTORE_POINT_RETENTION",
        default_value = "0s",
        value_parser = humantime::parse_duration,
    )]
    restore_point_retention: Duration,

    /// Address for the Bolt protocol listener (Neo4j driver
    /// compatibility). When omitted the protocol is off and the
    /// server is HTTP-only. The canonical Bolt port is 7687.
    #[arg(long, env = "NAMIDB_BOLT_LISTEN")]
    bolt_listen: Option<std::net::SocketAddr>,

    /// Maximum body size in bytes for one authenticated Bolt message.
    /// Vector parameters use nine wire bytes per float, so the 64 MiB default
    /// admits batches such as 2,000 1024-dimensional embeddings. The
    /// unauthenticated path remains capped at 64 KiB regardless of this value.
    #[arg(
        long,
        env = "NAMIDB_BOLT_MAX_MESSAGE_BYTES",
        default_value_t = namidb_bolt::message::DEFAULT_POST_AUTH_MESSAGE_BYTES,
        value_parser = parse_positive_usize
    )]
    bolt_max_message_bytes: usize,

    /// Idle timeout for an open Bolt explicit transaction. The writer lock
    /// is held for the life of a transaction, so an idle client would pin
    /// it; after this long without a message the transaction is rolled back
    /// and failed. Set to `0s` to allow transactions to stay open forever.
    #[arg(
        long,
        env = "NAMIDB_BOLT_TX_TIMEOUT",
        default_value = "30s",
        value_parser = humantime::parse_duration,
    )]
    bolt_tx_timeout: Duration,

    /// Wall-clock budget for a single read query (HTTP and Bolt, including
    /// in-transaction reads). A runaway scan or expansion is aborted with a
    /// timeout error instead of pinning a worker. Set to `0s` to allow read
    /// queries to run unbounded.
    #[arg(
        long,
        env = "NAMIDB_QUERY_TIMEOUT",
        default_value = "30s",
        value_parser = humantime::parse_duration,
    )]
    query_timeout: Duration,

    /// Wall-clock budget for a single write query: an HTTP / Bolt auto-commit
    /// statement, or each statement of a Bolt explicit transaction. A runaway
    /// MERGE/DELETE is aborted instead of pinning the single writer, and its
    /// pending batch is discarded so nothing partial commits. Writes get a
    /// larger default than `--query-timeout` because a legitimate bulk-load
    /// statement outlives any sane read; set to `0s` to allow writes to run
    /// unbounded (recommended for one-off bulk loads, or chunk the writes).
    #[arg(
        long,
        env = "NAMIDB_WRITE_TIMEOUT",
        default_value = "60s",
        value_parser = humantime::parse_duration,
    )]
    write_timeout: Duration,

    /// Maximum rows a single read-query operator may materialise. A query
    /// whose operator output would exceed this aborts with a row-cap error
    /// instead of risking an out-of-memory blow-up. Defaults to 1,000,000 — a
    /// backstop against a runaway cross-product or full scan OOMing the whole
    /// process (results are buffered, not streamed), high enough that ordinary
    /// queries never hit it. Raise it for genuinely large result sets, or set
    /// `0` to allow read queries to materialise without limit.
    #[arg(long, env = "NAMIDB_QUERY_ROW_CAP", default_value_t = 1_000_000)]
    query_row_cap: usize,

    /// L0-count high-water mark per bucket that triggers a compaction as
    /// soon as a flush crosses it, instead of waiting for the periodic
    /// compaction tick. Bounds read amplification under sustained writes.
    /// Set to `0` to disable the reactive trigger.
    #[arg(long, env = "NAMIDB_COMPACTION_L0_TRIGGER", default_value_t = 8)]
    compaction_l0_trigger: usize,

    /// L0-count per bucket above which a committed write is softly stalled by
    /// `--write-stall-delay`, so the writer cannot outrun compaction without
    /// bound (which would let L0 grow and inflate read amplification). Defaults
    /// to `24` — three times the reactive-compaction trigger, so it is
    /// invisible under normal load and only bites under sustained write
    /// overload. Set to `0` to disable the stall entirely.
    #[arg(long, env = "NAMIDB_WRITE_STALL_L0", default_value_t = 24)]
    write_stall_l0: usize,

    /// Delay applied to a committed write while L0 is above
    /// `--write-stall-l0`. Ignored when the stall is disabled.
    #[arg(
        long,
        env = "NAMIDB_WRITE_STALL_DELAY",
        default_value = "50ms",
        value_parser = humantime::parse_duration,
    )]
    write_stall_delay: Duration,

    /// Memtable byte size at which a committed write triggers a flush
    /// immediately instead of waiting for `--flush-interval`, bounding the
    /// un-flushed working set by bytes under burst ingest. Capped at 1/16
    /// of `NAMIDB_MEMORY_MAX_BYTES` when that is set. `0` disables.
    #[arg(
        long,
        env = "NAMIDB_MEMTABLE_FLUSH_BYTES",
        default_value_t = 64 * 1024 * 1024
    )]
    memtable_flush_bytes: usize,

    /// Memtable byte size above which committed writes are softly stalled
    /// (backpressure) until the flush catches up — the OOM backstop for
    /// loaders that outrun the flush. Capped at 1/8 of
    /// `NAMIDB_MEMORY_MAX_BYTES` when that is set. `0` disables.
    #[arg(
        long,
        env = "NAMIDB_MEMTABLE_STALL_BYTES",
        default_value_t = 256 * 1024 * 1024
    )]
    memtable_stall_bytes: usize,

    /// Process resident-memory/working-set ceiling in exact bytes. `auto`
    /// selects 90% of a finite container/cgroup memory limit. At 90% of the
    /// resulting ceiling NamiDB clears reconstructible caches; at the ceiling
    /// new Cypher work receives a retryable 503/Bolt transient error until RSS
    /// falls below the limit. This complements (and is broader than)
    /// NAMIDB_CACHE_MAX_BYTES. `0` disables total-memory admission.
    #[arg(long, env = "NAMIDB_MEMORY_MAX_BYTES", default_value = "0")]
    memory_max_bytes: String,

    /// Working-memory budget of one query, in exact bytes: the rows its
    /// operators materialise plus sort, grouping, `collect()` and DISTINCT
    /// state, estimated conservatively as they grow. A query that needs more
    /// stops with a 413 `query_memory_limit` (Bolt
    /// `Neo.ClientError.Statement.ResourceLimitExceeded`) instead of growing
    /// until the kernel kills the process. `auto` (the default) is 50% of
    /// `--memory-max-bytes`, or 25% of the memory available to the process
    /// (physical memory, or a smaller cgroup limit) when that is `0`. With a
    /// memory ceiling,
    /// all running queries together also share a pool of 75% of it, and a
    /// running query is stopped with a retryable 503 `memory_pressure` when
    /// the pool is full or the process reaches the ceiling. `0` disables the
    /// budget.
    #[arg(long, env = "NAMIDB_QUERY_MEMORY_MAX_BYTES", default_value = "auto")]
    query_memory_max_bytes: String,

    /// Bound on how long a foreground request (write, DDL, admin flush, Bolt
    /// BEGIN) may wait for the writer lock before failing fast with 503, so
    /// request queues stay bounded behind a stuck or long-held writer.
    /// `0s` disables the bound.
    #[arg(
        long,
        env = "NAMIDB_WRITER_LOCK_TIMEOUT",
        default_value = "30s",
        value_parser = humantime::parse_duration,
    )]
    writer_lock_timeout: Duration,

    /// Largest JSON body `/v0/cypher` accepts, in bytes; larger requests get
    /// HTTP 413. Each request reserves about 16x its size of working memory
    /// before decoding (16x this limit without a `Content-Length`), so the
    /// process memory limit still bounds what many large requests can take
    /// together. Capped so one maximum-size request reserves at most 1/4 of
    /// `NAMIDB_MEMORY_MAX_BYTES` when that is set (never below 2 MiB).
    #[arg(
        long,
        env = "NAMIDB_HTTP_MAX_BODY_BYTES",
        default_value_t = namidb_server::DEFAULT_HTTP_CYPHER_BODY_LIMIT_BYTES
    )]
    http_max_body_bytes: usize,

    /// Ceiling on a whole HTTP request (body read + handler), returning 408.
    /// Unset derives a value that can never truncate `--query-timeout` /
    /// `--write-timeout` (their own deadlines report 504 instead); `0s`
    /// disables this outer layer entirely. Setting it AT OR BELOW either
    /// budget is accepted but warns at boot: statements would be cut here
    /// with 408 before their own timeout could report 504.
    #[arg(
        long,
        env = "NAMIDB_HTTP_REQUEST_TIMEOUT",
        value_parser = humantime::parse_duration,
    )]
    http_request_timeout: Option<Duration>,

    /// PEM certificate-chain file. Set together with `--tls-key` to serve the
    /// HTTP and Bolt listeners over TLS; omit both to serve plaintext.
    #[arg(long, env = "NAMIDB_TLS_CERT")]
    tls_cert: Option<std::path::PathBuf>,

    /// PEM private-key file paired with `--tls-cert`.
    #[arg(long, env = "NAMIDB_TLS_KEY")]
    tls_key: Option<std::path::PathBuf>,

    /// Wall-clock at or above which a query is logged at WARN as a slow query
    /// (the statement text, never its parameters). The Prometheus counters and
    /// latency histograms at `/v0/metrics` are always on regardless of this.
    /// Set to `0s` to turn the slow-query log off.
    #[arg(
        long,
        env = "NAMIDB_SLOW_QUERY_THRESHOLD",
        default_value = "1s",
        value_parser = humantime::parse_duration,
    )]
    slow_query_threshold: Duration,

    /// Multi-tenant mode: when `true`, the server accepts a namespace via path
    /// parameter (`/:namespace/v0/...`) or header (`X-NamiDB-Namespace`) and
    /// routes to a per-namespace WriterSession.
    /// Accepts `1/0/true/false/yes/no/on/off` (bare `--multi-tenant` means
    /// true).
    #[arg(
        long,
        env = "NAMIDB_MULTI_TENANT",
        default_value_t = false,
        num_args = 0..=1,
        require_equals = true,
        default_missing_value = "true",
        action = clap::ArgAction::Set,
        value_parser = clap::builder::BoolishValueParser::new()
    )]
    multi_tenant: bool,

    /// Run the rollback preparation instead of the server, then exit: after
    /// a 3.8 server ran with `NAMIDB_COMMIT_ACK=body`, claim every namespace
    /// of `--store` stamped storage format 5 (exactly 5/5/5, on the current
    /// manifest or on a body above the current pointer) with a pointer-mode
    /// writer, which lowers the stamp so 3.7 can open it again, and print one
    /// line per namespace. With `--multi-tenant` it walks every
    /// namespace of the store, opened by a request or not; otherwise the
    /// URI's `ns`. Stop every server on the store first. Exit code 0 when
    /// every namespace can be opened by 3.7, 2 when one cannot, 3 when no
    /// namespace was found (wrong store URI or `ns`, empty store; see
    /// docs/commit-ack.md).
    #[arg(long, default_value_t = false)]
    prepare_rollback: bool,

    /// Default namespace for backward compatibility. When `multi_tenant` is
    /// `false`, this namespace is opened at boot and all requests go to it.
    /// When `multi_tenant` is `true`, this is the fallback when no namespace
    /// is specified.
    #[arg(long, env = "NAMIDB_DEFAULT_NAMESPACE", default_value = "default")]
    default_namespace: String,

    /// Maximum number of concurrent namespaces in multi-tenant mode. When
    /// the cap is reached, idle namespaces are evicted oldest-first.
    /// `0` means unlimited (use with caution).
    #[arg(long, env = "NAMIDB_MAX_NAMESPACES", default_value_t = 100)]
    max_namespaces: usize,

    /// Idle eviction timeout for namespaces in multi-tenant mode. A namespace
    /// unused for this long is eligible for eviction when at capacity.
    #[arg(
        long,
        env = "NAMIDB_NAMESPACE_IDLE_TIMEOUT",
        default_value = "1h",
        value_parser = humantime::parse_duration,
    )]
    namespace_idle_timeout: Duration,

    /// What a writer does when another process claims its namespace.
    /// `steal` (the default) reopens and takes the namespace back, which is
    /// right for a single server. `yield` leaves the namespace to the new
    /// owner and reports the writer degraded (readiness 503); use it when a
    /// control plane decides which node owns each namespace, so a rolling
    /// deploy or a failover does not turn into two nodes fencing each other.
    #[arg(long, env = "NAMIDB_FENCE_POLICY", default_value = "steal")]
    fence_policy: namidb_server::recovery::FencePolicy,

    /// 3.6: `primary` (the default) claims and writes its namespaces.
    /// `replica` follows namespaces a primary writes on the same store and
    /// serves their reads over HTTP and Bolt: it never claims, creates or
    /// writes a namespace (writes answer 421 `not_primary` / Bolt
    /// `NotALeader`) and runs no flush, compaction or sweep.
    #[arg(long, env = "NAMIDB_ROLE", default_value = "primary")]
    role: namidb_server::replica::Role,

    /// Replica: head poll interval of a namespace being read
    /// (`NAMIDB_REPLICA_POLL_INTERVAL`, default 500ms).
    #[arg(long, value_parser = humantime::parse_duration)]
    replica_poll_interval: Option<Duration>,

    /// Replica: longest time since the head was confirmed that a read is
    /// served without refreshing first; past it, and when the refresh fails,
    /// reads answer 503 `replica_stale` (`NAMIDB_REPLICA_MAX_STALENESS`,
    /// default 5s).
    #[arg(long, value_parser = humantime::parse_duration)]
    replica_max_staleness: Option<Duration>,

    /// Replica: longest wait for an `X-NamiDB-Min-Version` or bookmarked
    /// version before 503 `replica_behind` (`NAMIDB_REPLICA_MIN_VERSION_WAIT`,
    /// default 2s).
    #[arg(long, value_parser = humantime::parse_duration)]
    replica_min_version_wait: Option<Duration>,

    /// Replica: base URL of the primary whose `GET /v0/replication/head` is
    /// long-polled instead of polling the store
    /// (`NAMIDB_REPLICA_PRIMARY_URL`; token in `NAMIDB_REPLICA_PRIMARY_TOKEN`).
    #[arg(long)]
    replica_primary_url: Option<String>,
}

/// mimalloc as the process allocator.
///
/// Under concurrent reads glibc's allocator was the bottleneck: the official
/// image caps it at two arenas (`MALLOC_ARENA_MAX=2`) to bound fragmentation,
/// so every query thread fought over two arena locks, and the trim threshold
/// it sets also pins glibc's mmap threshold at 128 KiB, turning every larger
/// page or posting buffer into an mmap/munmap pair plus page faults under the
/// process-wide mm lock. Together with the blocking-pool hops of local reads
/// this kept a 2-CPU server at about one query at a time. mimalloc keeps
/// per-thread heaps (no shared arena lock on the hot path) and returns freed
/// pages to the OS on a short delay. Kernel time does not vanish: what
/// remains is mostly copying range-cache misses out of the page cache.
///
/// 3.8: wrapped in a counter of live bytes ([`namidb_server::alloc_count`]),
/// which the memory guard compares with `NAMIDB_MEMORY_MAX_BYTES` instead of
/// the resident set (`NAMIDB_MEMORY_GUARD_BASIS`).
#[global_allocator]
static GLOBAL: namidb_server::alloc_count::CountingAlloc<mimalloc::MiMalloc> =
    namidb_server::alloc_count::CountingAlloc::new(mimalloc::MiMalloc);

/// Memory-governor reclaim hook for mimalloc: return free memory now
/// instead of after the purge delay. `mi_collect` runs on the calling
/// (blocking-pool) thread, so it reclaims that thread's heap, abandoned
/// pages of exited threads and free arena memory; other threads' free pages
/// still go back on mimalloc's own purge delay.
fn mimalloc_reclaim() {
    // SAFETY: `mi_collect` has no preconditions; `force = true` purges what
    // the calling thread can reach.
    unsafe { libmimalloc_sys::mi_collect(true) }
}

/// mimalloc's `purge_delay` option (index 15 in mimalloc 2 and 3; the sys
/// crate names no constant for it).
const MI_OPTION_PURGE_DELAY: libmimalloc_sys::mi_option_t = 15;

/// How long freed memory stays committed before mimalloc returns it to the
/// operating system, unless `MIMALLOC_PURGE_DELAY` says otherwise.
///
/// mimalloc's own default is one second. A read that runs for longer than
/// that (a multi-hop aggregate over a few million relationships) frees its
/// intermediate buffers early, sees them purged, and touches fresh pages
/// again a moment later: each such page is a kernel page fault plus a
/// zeroed page. In profiles of second-long reads that was 7 to 10 percent
/// of the read's time. Ten seconds keeps a statement's working memory
/// committed between its own phases and between back-to-back statements;
/// the memory governor's reclaim (`NAMIDB_MEMORY_MAX_BYTES`) still purges
/// at once when the process nears its ceiling.
const DEFAULT_PURGE_DELAY_MS: std::os::raw::c_long = 10_000;

/// The purge delay in effect outside prompt-return mode (what
/// [`tune_allocator`] or `MIMALLOC_PURGE_DELAY` set).
static NORMAL_PURGE_DELAY_MS: std::sync::atomic::AtomicIsize =
    std::sync::atomic::AtomicIsize::new(DEFAULT_PURGE_DELAY_MS as isize);

/// 3.7 memory governor hook (`NAMIDB_ALLOCATOR_PRESSURE_RETURN`): near the
/// ceiling, purge freed memory at once; otherwise back to the normal delay.
/// 3.8.0: on a 2-8 GiB ceiling also turn transparent huge pages off for the
/// process (see [`THP_FOLLOWS_PROMPT`]).
fn mimalloc_pressure(prompt: bool) {
    let delay = if prompt {
        0
    } else {
        NORMAL_PURGE_DELAY_MS.load(std::sync::atomic::Ordering::Relaxed) as std::os::raw::c_long
    };
    // SAFETY: `mi_option_set` only stores the option's value; mimalloc reads
    // it at its next purge decision.
    unsafe { libmimalloc_sys::mi_option_set(MI_OPTION_PURGE_DELAY, delay) }
    transparent_huge_pages_follow(prompt);
}

/// Turn transparent huge pages off (`prompt`) or back to the kernel's
/// setting when they follow the prompt-return mode.
fn transparent_huge_pages_follow(prompt: bool) {
    if THP_FOLLOWS_PROMPT.load(std::sync::atomic::Ordering::Relaxed) {
        set_transparent_huge_pages_disabled(prompt);
    }
}

/// Whether transparent huge pages follow the allocator's prompt-return
/// mode ([`namidb_server::memory::transparent_huge_pages_follow_prompt`]):
/// off while it is on, the kernel's setting otherwise.
static THP_FOLLOWS_PROMPT: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// Set or clear `PR_SET_THP_DISABLE` for this process; whether it took.
fn set_transparent_huge_pages_disabled(disabled: bool) -> bool {
    #[cfg(target_os = "linux")]
    {
        // SAFETY: PR_SET_THP_DISABLE only sets or clears a flag on this
        // process's memory map; it takes no pointers.
        let rc = unsafe {
            libc::prctl(
                libc::PR_SET_THP_DISABLE,
                std::os::raw::c_ulong::from(disabled),
                0,
                0,
                0,
            )
        };
        if rc == 0 {
            return true;
        }
        tracing::warn!(
            disabled,
            error = %std::io::Error::last_os_error(),
            "could not change transparent huge pages for this process"
        );
    }
    #[cfg(not(target_os = "linux"))]
    let _ = disabled;
    false
}

/// Apply [`DEFAULT_PURGE_DELAY_MS`] unless the operator set
/// `MIMALLOC_PURGE_DELAY` (mimalloc reads that itself; `1000` restores the
/// allocator's own default). The same on every plan, as in 3.7.0: a small
/// plan (a ceiling under 8 GiB) returns freed memory at once only while
/// much of its ceiling is in use or resident
/// ([`namidb_server::memory::PROMPT_IN_USE_ENV`], the prompt-return mode
/// set by [`mimalloc_pressure`]). The 3.8 release candidates purged at
/// once at a ceiling of 1 GiB or less and after 1 s under 8 GiB whatever
/// was in use, and reads that reuse their working memory paid page faults
/// for it on every statement.
fn tune_allocator() {
    if std::env::var_os("MIMALLOC_PURGE_DELAY").is_some() {
        // SAFETY: `mi_option_get` only reads the option (mimalloc parses the
        // environment variable on first read).
        let delay = unsafe { libmimalloc_sys::mi_option_get(MI_OPTION_PURGE_DELAY) };
        NORMAL_PURGE_DELAY_MS.store(delay as isize, std::sync::atomic::Ordering::Relaxed);
        return;
    }
    let delay = DEFAULT_PURGE_DELAY_MS;
    NORMAL_PURGE_DELAY_MS.store(delay as isize, std::sync::atomic::Ordering::Relaxed);
    // SAFETY: `mi_option_set` only stores the option's value; it is read on
    // the next purge decision.
    unsafe {
        libmimalloc_sys::mi_option_set(MI_OPTION_PURGE_DELAY, delay);
    }
}

/// Turn transparent huge pages off for this process on a ceiling under
/// 2 GiB ([`namidb_server::memory::transparent_huge_pages_off`]), or let
/// them follow the allocator's prompt-return mode on a 2-8 GiB ceiling
/// ([`namidb_server::memory::transparent_huge_pages_follow_prompt`]); an
/// operator's `MIMALLOC_ALLOW_THP` decides instead (mimalloc reads it
/// itself, and `0` does the same as turning them off). The kernel applies
/// the flag to every mapping of the process from here on, including the
/// allocator's arenas reserved before `main`. Returns whether they are now
/// off.
fn limit_transparent_huge_pages(memory_max_bytes: usize) -> bool {
    let allow_thp_set = std::env::var_os("MIMALLOC_ALLOW_THP").is_some();
    if namidb_server::memory::transparent_huge_pages_follow_prompt(memory_max_bytes, allow_thp_set)
    {
        THP_FOLLOWS_PROMPT.store(true, std::sync::atomic::Ordering::Relaxed);
        tracing::info!(
            memory_max_bytes,
            "transparent huge pages off while freed memory goes back at once \
             (MIMALLOC_ALLOW_THP=1 keeps them)"
        );
        return false;
    }
    if !namidb_server::memory::transparent_huge_pages_off(memory_max_bytes, allow_thp_set) {
        return false;
    }
    if set_transparent_huge_pages_disabled(true) {
        tracing::info!(
            memory_max_bytes,
            "transparent huge pages off for this process (a ceiling under 2 GiB; \
             MIMALLOC_ALLOW_THP=1 keeps them)"
        );
        return true;
    }
    false
}

/// Raise the soft open-file limit to the hard limit, as the hard limit
/// allows without privileges. Container runtimes commonly start processes
/// with a soft limit of 1024, which the on-disk range cache alone (one open
/// file per block) can exhaust, starving connections and object reads of
/// descriptors. `NAMIDB_RAISE_NOFILE=0` keeps the inherited soft limit.
fn raise_open_file_limit() {
    if matches!(
        std::env::var("NAMIDB_RAISE_NOFILE")
            .ok()
            .as_deref()
            .map(str::trim),
        Some("0" | "false" | "off")
    ) {
        return;
    }
    #[cfg(unix)]
    {
        let mut limit = libc::rlimit {
            rlim_cur: 0,
            rlim_max: 0,
        };
        // SAFETY: getrlimit/setrlimit only read and write the struct passed.
        unsafe {
            if libc::getrlimit(libc::RLIMIT_NOFILE, &mut limit) != 0
                || limit.rlim_cur >= limit.rlim_max
            {
                return;
            }
            let soft = limit.rlim_cur;
            limit.rlim_cur = limit.rlim_max;
            if libc::setrlimit(libc::RLIMIT_NOFILE, &limit) == 0 {
                tracing::info!(
                    soft_before = soft,
                    soft = limit.rlim_cur,
                    "raised the open-file limit to its hard limit"
                );
            }
        }
    }
}

fn main() -> anyhow::Result<()> {
    // 3.8: this binary's global allocator counts live bytes; the guard
    // may use them unless told to compare the resident set.
    namidb_server::alloc_count::mark_installed();
    let guard_basis = namidb_server::memory::parse_guard_basis(
        std::env::var(namidb_server::memory::GUARD_BASIS_ENV)
            .ok()
            .as_deref(),
    )
    .map_err(anyhow::Error::msg)?;
    if guard_basis == namidb_server::memory::GuardBasis::Rss {
        namidb_server::alloc_count::disable();
    }
    namidb_server::memory::set_allocator_reclaim(mimalloc_reclaim);
    namidb_server::memory::set_allocator_pressure_hook(mimalloc_pressure);
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
        )
        .init();
    // Before anything can panic: with `panic = "abort"` a panic on any thread
    // ends the process, and this records why (see `NAMIDB_PANIC_LOG`).
    namidb_server::panic_log::install_from_env();
    raise_open_file_limit();
    // 3.7: each cached plan is analysed once, not per execution
    // (`NAMIDB_ROUTING_CACHE=0` analyses every execution).
    // 3.8: through the statement cache, which forgets the analyses of the
    // plans it gave up.
    namidb_server::statement_cache::enable_routing_cache_from_env();

    let cli = Cli::parse();
    if cli.prepare_rollback {
        // A one-shot step, not a server.
        let code = tokio::runtime::Builder::new_multi_thread()
            .enable_all()
            .build()?
            .block_on(namidb_server::prepare_rollback::run_cli(
                &cli.store,
                cli.multi_tenant,
            ))?;
        std::process::exit(code);
    }
    namidb_server::configure_sweep_guards(namidb_server::SweepGuards {
        max_clock_skew: cli.sweep_max_clock_skew,
        every_ticks: cli.sweep_every_ticks,
        pin_recheck_every: cli.sweep_pin_recheck_every,
        thin: cli.sweep_thin_accelerators.then(|| {
            if cli.sweep_thin_grace < namidb_storage::MIN_THIN_GRACE {
                tracing::warn!(
                    requested_secs = cli.sweep_thin_grace.as_secs(),
                    floor_secs = namidb_storage::MIN_THIN_GRACE.as_secs(),
                    "--sweep-thin-grace below its floor; using the floor"
                );
            }
            namidb_storage::ThinOptions {
                grace: cli.sweep_thin_grace.max(namidb_storage::MIN_THIN_GRACE),
                max_deletes: usize::try_from(cli.sweep_max_thin_deletes).unwrap_or(usize::MAX),
            }
        }),
    });
    // 3.6 c-replica
    {
        let mut settings = namidb_server::replica::ReplicaSettings::from_env();
        if let Some(d) = cli.replica_poll_interval.filter(|d| !d.is_zero()) {
            settings.poll_interval = d;
        }
        if let Some(d) = cli.replica_max_staleness.filter(|d| !d.is_zero()) {
            settings.max_staleness = d;
        }
        if let Some(d) = cli.replica_min_version_wait {
            settings.min_version_wait = d;
        }
        if let Some(url) = cli.replica_primary_url.as_deref().map(str::trim) {
            if !url.is_empty() {
                settings.primary_url = Some(url.trim_end_matches('/').to_string());
            }
        }
        namidb_server::replica::configure(cli.role, settings);
    }
    let config = namidb_server::Config {
        store_uri: cli.store,
        listen: cli.listen,
        auth_token: cli.auth_token,
        auth_tokens_file: cli.auth_tokens_file,
        auth_tokens_reload_interval: cli.auth_tokens_reload_interval,
        no_auth: cli.no_auth,
        group_commit_window: cli.group_commit_window,
        backup_target_uri: cli.backup_target_uri,
        #[cfg(feature = "jwt")]
        jwt: cli
            .jwt_jwks_url
            .map(|jwks_url| namidb_server::jwt::JwtConfig {
                jwks_url,
                issuer: cli.jwt_issuer,
                audience: cli.jwt_audience,
                groups_claim: cli.jwt_groups_claim,
                write_group: cli.jwt_write_group,
                read_group: cli.jwt_read_group,
                namespaces_claim: cli.jwt_namespaces_claim,
            }),
        #[cfg(feature = "pdp")]
        pdp_url: cli.pdp_url,
        flush_interval: cli.flush_interval,
        compaction_interval: cli.compaction_interval,
        sweep_min_age: cli.sweep_min_age,
        sweep_superseded_min_age: cli.sweep_superseded_min_age,
        sweep_delete: cli.sweep_delete,
        restore_point_retention: cli.restore_point_retention,
        bolt_listen: cli.bolt_listen,
        bolt_max_message_bytes: cli.bolt_max_message_bytes,
        bolt_tx_timeout: cli.bolt_tx_timeout,
        query_timeout: cli.query_timeout,
        write_timeout: cli.write_timeout,
        query_row_cap: cli.query_row_cap,
        compaction_l0_trigger: cli.compaction_l0_trigger,
        write_stall_l0: cli.write_stall_l0,
        write_stall_delay: cli.write_stall_delay,
        memtable_flush_bytes: cli.memtable_flush_bytes,
        memtable_stall_bytes: cli.memtable_stall_bytes,
        writer_lock_timeout: cli.writer_lock_timeout,
        http_max_body_bytes: cli.http_max_body_bytes,
        http_request_timeout: cli.http_request_timeout,
        tls_cert: cli.tls_cert,
        tls_key: cli.tls_key,
        slow_query_threshold: cli.slow_query_threshold,
        multi_tenant: cli.multi_tenant,
        default_namespace: cli.default_namespace,
        max_namespaces: cli.max_namespaces,
        namespace_idle_timeout: cli.namespace_idle_timeout,
        fence_policy: cli.fence_policy,
    };

    let memory_max_bytes = namidb_server::memory::resolve_memory_max_bytes(&cli.memory_max_bytes)
        .map_err(anyhow::Error::msg)?;
    tune_allocator();
    limit_transparent_huge_pages(memory_max_bytes);
    // 3.7: an unset NAMIDB_CACHE_MAX_BYTES is derived from the ceiling.
    namidb_storage::set_memory_ceiling_bytes(memory_max_bytes);
    let query_memory_max_bytes = namidb_server::memory::resolve_query_memory_max_bytes(
        &cli.query_memory_max_bytes,
        memory_max_bytes,
    )
    .map_err(anyhow::Error::msg)?;
    let workers = namidb_server::available_cpus();
    namidb_server::memory::set_runtime_workers(workers);
    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        // Statements are parsed on the runtime workers and reads execute on
        // its blocking threads. Planning, evaluating and dropping a long
        // left-deep expression (`1 + 1 + ...`, a generated `OR` list)
        // recurses once per operand, and tokio's 2 MiB default stack
        // overflowed — aborting the whole server — at about a thousand.
        // 3.8: a long chain of clauses recurses once per plan level, up to
        // the parser's statement depth limit; 16 MiB overflowed below it.
        .thread_stack_size(namidb_query::STATEMENT_THREAD_STACK_BYTES)
        // One async worker per CPU this process may actually use (std reads
        // the cgroup CPU quota, so a `--cpus 2` container gets two, not the
        // host's core count).
        .worker_threads(workers)
        // Reads run on blocking-pool threads and the local store reads files
        // there too. The default ten-second keep-alive let a bursty workload
        // tear threads down and respawn them, and tokio spawns a thread while
        // holding the pool's queue lock; keep idle threads around longer.
        // 3.8: 10 s on a small plan, where an idle thread's heap is a
        // large share of the ceiling.
        .thread_keep_alive(namidb_server::memory::runtime_thread_keep_alive(
            memory_max_bytes,
        ))
        // 3.8: runtime threads collect their free pages once per
        // process-wide purge (workers when they park), and flush their
        // live-byte count and give their heap back when they stop.
        .on_thread_start(namidb_server::memory::on_runtime_thread_start)
        .on_thread_stop(|| {
            namidb_server::alloc_count::flush_thread();
            namidb_server::memory::on_runtime_thread_stop();
        })
        .on_thread_park(namidb_server::memory::on_runtime_thread_park)
        // 3.8: reads hold a blocking thread each; size the pool above
        // the most reads admission can run at once.
        .max_blocking_threads(namidb_server::max_blocking_threads())
        .build()?;
    // 3.8: what is resident outside the counted heap once the runtime's
    // threads exist (stacks, static data) is part of the memory in use.
    namidb_server::memory::init_in_use_baseline();
    let served = rt.block_on(namidb_server::run_with_memory_limits(
        config,
        memory_max_bytes,
        query_memory_max_bytes,
    ));
    // The drains have run by now. Dropping the runtime instead waits without
    // bound for its threads, and up to 3.8.0 one could never finish: a read
    // still running when shutdown started asked the object-range cache for a
    // miss, the cache spawned the fetch while it held that shard's lock, the
    // closed runtime dropped the new task on the spot, and the drop took the
    // same lock. The process then left only when the supervisor's grace ran
    // out and SIGKILL came. The vendored cache (crates/vendor/foyer-memory)
    // now releases the lock before it spawns; the bound stays for any other
    // task that does not end. Work still running is abandoned exactly as a
    // crash would leave it, which recovery already handles.
    let stopping = std::time::Instant::now();
    rt.shutdown_timeout(RUNTIME_SHUTDOWN_GRACE);
    if stopping.elapsed() >= RUNTIME_SHUTDOWN_GRACE {
        tracing::warn!(
            grace_secs = RUNTIME_SHUTDOWN_GRACE.as_secs(),
            "runtime tasks still running after the shutdown grace; exiting without them"
        );
    }
    served
}

/// How long `main` waits, after the server's own drains, for the runtime's
/// remaining tasks and blocking threads before it exits anyway.
const RUNTIME_SHUTDOWN_GRACE: Duration = Duration::from_secs(5);

#[cfg(test)]
mod tests {
    use super::*;
    use clap::CommandFactory;
    use clap::Parser;

    /// Both tests parse the environment, so they serialize on one lock —
    /// clap reads the NAMIDB_* vars on every try_parse_from.
    static ENV_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    /// Option 15 is mimalloc's purge delay (its own default is one second),
    /// and the server raises it unless `MIMALLOC_PURGE_DELAY` is set.
    #[test]
    fn the_allocator_keeps_freed_memory_committed_longer() {
        if std::env::var_os("MIMALLOC_PURGE_DELAY").is_some() {
            return;
        }
        // SAFETY: reading an option has no preconditions.
        let before = unsafe { libmimalloc_sys::mi_option_get(MI_OPTION_PURGE_DELAY) };
        assert!(
            before == 1000 || before == DEFAULT_PURGE_DELAY_MS,
            "option 15 is not the purge delay: {before}"
        );
        tune_allocator();
        // SAFETY: as above.
        let after = unsafe { libmimalloc_sys::mi_option_get(MI_OPTION_PURGE_DELAY) };
        assert_eq!(after, DEFAULT_PURGE_DELAY_MS);
        // A small plan keeps the same delay (3.7.0's); it purges at once
        // only in prompt-return mode (below).
        // 3.7: near the ceiling the delay is zero, then back to normal.
        mimalloc_pressure(true);
        // SAFETY: as above.
        let prompt = unsafe { libmimalloc_sys::mi_option_get(MI_OPTION_PURGE_DELAY) };
        assert_eq!(prompt, 0);
        mimalloc_pressure(false);
        // SAFETY: as above.
        let normal = unsafe { libmimalloc_sys::mi_option_get(MI_OPTION_PURGE_DELAY) };
        assert_eq!(normal, DEFAULT_PURGE_DELAY_MS);
    }

    /// A small plan keeps 3.7.0's purge delay: a read on a 921 MiB engine
    /// that reuses its working memory took 2.1x 3.7.0's time when the
    /// allocator returned freed memory at once whatever was in use. Freed
    /// memory goes back at once only in prompt-return mode.
    #[test]
    fn a_small_plan_keeps_the_purge_delay_of_3_7_0() {
        let _env = ENV_LOCK.lock().unwrap_or_else(|poison| poison.into_inner());
        if std::env::var_os("MIMALLOC_PURGE_DELAY").is_some() {
            return;
        }
        // Whatever the ceiling (a 921 MiB engine here): the ceiling only
        // decides when prompt-return mode starts.
        tune_allocator();
        // SAFETY: reading an option has no preconditions.
        let delay = unsafe { libmimalloc_sys::mi_option_get(MI_OPTION_PURGE_DELAY) };
        assert_eq!(delay, DEFAULT_PURGE_DELAY_MS);
    }

    /// A ceiling under 2 GiB turns transparent huge pages off for the
    /// process at the start; a 2-8 GiB ceiling (a 4 GiB container's 3.2 GiB)
    /// keeps the kernel's setting and turns them off only while the
    /// allocator returns freed memory at once; no ceiling leaves the
    /// kernel's setting alone. Before, every ceiling under 8 GiB turned
    /// them off at the start, and a flush with 40,000 property names at
    /// 3.2 GiB was 4-9% slower than 3.7.0.
    #[test]
    fn transparent_huge_pages_follow_the_ceiling_and_the_prompt_mode() {
        if std::env::var_os("MIMALLOC_ALLOW_THP").is_some()
            || !namidb_server::memory::small_plan(1 << 30)
        {
            return;
        }
        assert!(!limit_transparent_huge_pages(0), "no ceiling: unchanged");
        #[cfg(target_os = "linux")]
        {
            // SAFETY: PR_GET_THP_DISABLE takes no pointers.
            let flag = || unsafe { libc::prctl(libc::PR_GET_THP_DISABLE, 0, 0, 0, 0) };
            assert!(set_transparent_huge_pages_disabled(false));
            assert!(!limit_transparent_huge_pages(3_435_973_836));
            assert_eq!(flag(), 0, "a 3.2 GiB ceiling starts with them");
            assert!(THP_FOLLOWS_PROMPT.load(std::sync::atomic::Ordering::Relaxed));
            transparent_huge_pages_follow(true);
            assert_eq!(flag(), 1, "off in prompt-return mode");
            transparent_huge_pages_follow(false);
            assert_eq!(flag(), 0, "back when it ends");
            THP_FOLLOWS_PROMPT.store(false, std::sync::atomic::Ordering::Relaxed);
            assert!(limit_transparent_huge_pages(858_993_459));
            assert_eq!(flag(), 1, "a 1 GiB engine starts without them");
            transparent_huge_pages_follow(false);
            assert_eq!(flag(), 1, "and keeps them off");
        }
    }

    /// The three boolean flags accept `1/0/yes/no/on/off` on the CLI and —
    /// the field-report case — through their env vars, while garbage stays
    /// an error (NAMIDB_NO_AUTH must never coerce junk to true).
    #[test]
    fn boolean_flags_accept_boolish_values() {
        let _guard = ENV_LOCK.lock().unwrap();
        Cli::command().debug_assert();
        let base = ["namidb-server", "--store", "memory://t"];
        let parse = |extra: &[&str]| {
            let mut argv: Vec<&str> = base.to_vec();
            argv.extend_from_slice(extra);
            Cli::try_parse_from(argv)
        };

        // Bare switches keep meaning true.
        assert!(parse(&["--no-auth"]).unwrap().no_auth);
        assert!(parse(&["--multi-tenant"]).unwrap().multi_tenant);
        // `=value` forms, previously rejected outright.
        for (value, expected) in [
            ("1", true),
            ("0", false),
            ("true", true),
            ("false", false),
            ("yes", true),
            ("no", false),
            ("TRUE", true),
            ("off", false),
        ] {
            let cli = parse(&[&format!("--multi-tenant={value}")]).unwrap();
            assert_eq!(cli.multi_tenant, expected, "--multi-tenant={value}");
        }
        assert!(parse(&["--multi-tenant=maybe"]).is_err());
        assert!(
            parse(&["--no-auth=garbage"]).is_err(),
            "junk must never disable auth"
        );
        // Space-separated values were never accepted for the switches and
        // must stay rejected so a following token cannot be swallowed.
        assert!(parse(&["--multi-tenant", "true"]).is_err());
        // --sweep-delete keeps its required value, both spellings.
        assert!(!parse(&["--sweep-delete", "0"]).unwrap().sweep_delete);
        assert!(!parse(&["--sweep-delete=no"]).unwrap().sweep_delete);
        assert!(parse(&["--sweep-delete", "false"])
            .map(|c| !c.sweep_delete)
            .unwrap());
        assert!(parse(&["--sweep-delete", "sometimes"]).is_err());
    }

    /// The env-var forms the field report used (`NAMIDB_MULTI_TENANT=1`).
    /// Serialized: env is process-global.
    #[test]
    fn boolean_envs_accept_boolish_values() {
        let _guard = ENV_LOCK.lock().unwrap();
        let base = ["namidb-server", "--store", "memory://t"];
        for (value, expected) in [("1", true), ("0", false), ("yes", true), ("off", false)] {
            std::env::set_var("NAMIDB_MULTI_TENANT", value);
            let cli = Cli::try_parse_from(base).unwrap();
            assert_eq!(cli.multi_tenant, expected, "NAMIDB_MULTI_TENANT={value}");
        }
        std::env::set_var("NAMIDB_MULTI_TENANT", "garbage");
        assert!(Cli::try_parse_from(base).is_err());
        std::env::remove_var("NAMIDB_MULTI_TENANT");

        std::env::set_var("NAMIDB_NO_AUTH", "1");
        assert!(Cli::try_parse_from(base).unwrap().no_auth);
        std::env::set_var("NAMIDB_NO_AUTH", "junk");
        assert!(
            Cli::try_parse_from(base).is_err(),
            "junk must never disable auth"
        );
        std::env::remove_var("NAMIDB_NO_AUTH");

        std::env::set_var("NAMIDB_SWEEP_DELETE", "0");
        assert!(!Cli::try_parse_from(base).unwrap().sweep_delete);
        std::env::remove_var("NAMIDB_SWEEP_DELETE");

        assert_eq!(
            Cli::try_parse_from(base).unwrap().sweep_superseded_min_age,
            Duration::from_secs(3600)
        );
        std::env::set_var("NAMIDB_SWEEP_SUPERSEDED_MIN_AGE", "15m");
        assert_eq!(
            Cli::try_parse_from(base).unwrap().sweep_superseded_min_age,
            Duration::from_secs(900)
        );
        std::env::remove_var("NAMIDB_SWEEP_SUPERSEDED_MIN_AGE");
    }

    /// `--write-timeout` carries its own 60s default (fourth field report,
    /// item 67b): it no longer inherits `--query-timeout`, so a bulk-load
    /// write is not silently held to the 30s read budget. Serialized: clap
    /// reads NAMIDB_WRITE_TIMEOUT on every try_parse_from.
    #[test]
    fn write_timeout_default_is_independent_of_query_timeout() {
        let _guard = ENV_LOCK.lock().unwrap();
        let base = ["namidb-server", "--store", "memory://t"];
        let parse = |extra: &[&str]| {
            let mut argv: Vec<&str> = base.to_vec();
            argv.extend_from_slice(extra);
            Cli::try_parse_from(argv).unwrap()
        };

        let cli = parse(&[]);
        assert_eq!(cli.query_timeout, Duration::from_secs(30));
        assert_eq!(cli.write_timeout, Duration::from_secs(60));
        // Raising the read budget no longer drags the write budget along.
        let cli = parse(&["--query-timeout", "90s"]);
        assert_eq!(cli.write_timeout, Duration::from_secs(60));
        // An explicit flag overrides, and `0s` still means unbounded.
        let cli = parse(&["--write-timeout", "5m"]);
        assert_eq!(cli.write_timeout, Duration::from_secs(300));
        assert_eq!(
            parse(&["--write-timeout", "0s"]).write_timeout,
            Duration::ZERO
        );
        // The env-var form overrides the default too.
        std::env::set_var("NAMIDB_WRITE_TIMEOUT", "2m");
        assert_eq!(parse(&[]).write_timeout, Duration::from_secs(120));
        std::env::remove_var("NAMIDB_WRITE_TIMEOUT");
    }

    /// Restore point retention is off unless asked for, and takes the
    /// humantime forms an operator would write, from the flag or the env.
    #[test]
    fn restore_point_retention_defaults_off_and_parses_durations() {
        let _guard = ENV_LOCK.lock().unwrap();
        let base = ["namidb-server", "--store", "memory://t"];
        let parse = |extra: &[&str]| {
            let mut argv: Vec<&str> = base.to_vec();
            argv.extend_from_slice(extra);
            Cli::try_parse_from(argv)
        };
        assert_eq!(parse(&[]).unwrap().restore_point_retention, Duration::ZERO);
        assert_eq!(
            parse(&["--restore-point-retention", "7d"])
                .unwrap()
                .restore_point_retention,
            Duration::from_secs(7 * 24 * 3600)
        );
        assert!(parse(&["--restore-point-retention", "a week"]).is_err());
        std::env::set_var("NAMIDB_RESTORE_POINT_RETENTION", "24h");
        assert_eq!(
            parse(&[]).unwrap().restore_point_retention,
            Duration::from_secs(24 * 3600)
        );
        std::env::remove_var("NAMIDB_RESTORE_POINT_RETENTION");
    }
}
