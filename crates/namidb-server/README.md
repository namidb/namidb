# namidb-server

An HTTP server that exposes a NamiDB namespace over a small REST API.
It's the same engine as the embedded library; all this binary adds is
the HTTP boundary, bearer-token auth, and a periodic flush loop.

## Install

From source (workspace root). Note the feature flags: vector and
full-text search are compile-time features that the official binaries,
image, and wheels all enable, but a bare `cargo install` does NOT — a
from-source build without them rejects `CREATE VECTOR INDEX` /
`CREATE FULLTEXT INDEX` with HTTP 400:

```bash
cargo install --path crates/namidb-server --features vector-index,text-index
```

Container image (official, multi-arch amd64/arm64, from
[Docker Hub](https://hub.docker.com/r/namidb/namidb-server)):

```bash
docker pull namidb/namidb-server:3
```

The image runs as non-root (uid 65532) and pre-creates `/var/lib/namidb`
(the canonical `file://` store path), so a fresh **named volume** mounted
there inherits the right ownership and just works. A **bind mount** — or a
named volume created root-owned by an image older than 2.2.0 — needs a
one-time `chown -R 65532:65532 <dir>` on the host first.

Or build it yourself from the repo root:

```bash
docker build -t namidb/namidb-server:3 -f crates/namidb-server/Dockerfile .
```

## Run

```bash
namidb-server \
  --store "s3://my-bucket/data?ns=prod&region=us-east-1" \
  --listen 0.0.0.0:8080 \
  --auth-token "$NAMIDB_AUTH_TOKEN" \
  --flush-interval 30s
```

Every flag can also be set as an env var (`NAMIDB_STORE`,
`NAMIDB_LISTEN`, `NAMIDB_AUTH_TOKEN`, `NAMIDB_FLUSH_INTERVAL`). The
`--store` URI follows the same scheme grammar as the Python client and
the CLI, see [`namidb-storage/src/uri.rs`](../namidb-storage/src/uri.rs).

For shared machines, `--memory-max-bytes` /
`NAMIDB_MEMORY_MAX_BYTES` sets an exact-byte RSS/working-set admission
ceiling (`0` disables it). At 90% the server clears shared caches and weakly
registered, reconstructible writer property/constraint maps. A process-wide
500 ms watchdog performs the same single-flight reclamation even when no
request arrives; at the ceiling new Cypher work returns HTTP 503 or Bolt
`Neo.TransientError.General.DatabaseUnavailable` until memory falls. Pair it
with Docker `--memory` or another cgroup/OS limit for hard containment.

Admission alone cannot stop a query that is already running, so the same
ceiling also drives a per-query working-memory budget,
`--query-memory-max-bytes` / `NAMIDB_QUERY_MEMORY_MAX_BYTES` (default `auto`:
50% of `NAMIDB_MEMORY_MAX_BYTES`, so 45% of a container's limit when the
ceiling is `auto`, and 25% of the memory available to the process only when
the ceiling is `0`; an exact byte count also works without a ceiling; `0`
disables it). The executor charges each
query's materialised rows and operator state (sort keys, grouping state,
`collect()` lists, DISTINCT fingerprints, cross products, `range()` lists)
with conservative estimates as they grow, on the flat and the factorised
(`NAMIDB_FACTORIZE=1`) executor, plus the HTTP response body's copies of the
result. A write's response is charged before its commit, so a write whose
response would not fit is rolled back. A Bolt result stays buffered in the
session until the client pulls it, and keeps its budget (and its share of the
pool) until the last row is pulled or the stream is discarded, reset or
closed: a client that leaves a large result unpulled holds that memory. All
running queries also reserve from one pool of 75% of the ceiling (a query
running alone always gets its full budget), and a growing query re-samples
RSS every 16 MiB of growth. A query
that needs more than its own budget fails with HTTP 413 `query_memory_limit`
(Bolt `Neo.ClientError.Statement.ResourceLimitExceeded`): it will fail again
unchanged, so page it, narrow it or aggregate it. A query stopped because the
shared pool is full or the process reached its ceiling fails with HTTP 503
`memory_pressure` (Bolt `Neo.TransientError.General.DatabaseUnavailable`) and
can be retried; admission refusals now carry the same `code`. The row cap
(`NAMIDB_QUERY_ROW_CAP`) still applies on its own. `/v0/metrics` exports
`namidb_query_memory_limit_bytes`, `namidb_query_memory_pool_bytes{kind}` and
`namidb_query_memory_stops_total{reason}`. Authenticated `POST /v0/admin/flush` bypasses Cypher
admission and is serialized process-wide so an operator can drain a live
memtable. It is excluded from the ordinary request timeout and its storage
work survives a disconnected client; the global request cap still bounds
waiting callers. Under hard pressure
multi-tenant mode refuses to open a cold namespace merely to flush it.

Flush and compaction spool node Parquet outputs, corpus-sized exact-node values
and remote compaction inputs to `NAMIDB_SPOOL_DIR` instead of retaining them in
RSS. The bare binary defaults to disk-backed `/var/tmp` on Unix (the native
temp directory elsewhere); the official image uses
`/var/tmp/namidb-spool`. During full-backlog node compaction, provision
`sum(inputs) + parquet_output + exact_record_output` — roughly 3× the
compacted live node bytes (about 12–15 GiB for one million 1024d nodes), plus
headroom for superseded versions. Spools are synced before mmap/upload, and
flush builds remain process-wide single-flight after caller cancellation.
Avoid a RAM-backed `/tmp`/`tmpfs`.

Large `.vg` and `.ft` bodies use one shared decoded-index eviction pool.
`NAMIDB_SEARCH_INDEX_CACHE_MAX_BYTES` optionally reserves exact bytes for that
pool inside `NAMIDB_CACHE_MAX_BYTES`; the remaining cache tiers are fitted into
the remainder. If a valid index's conservative decoded estimate cannot fit,
HTTP returns retryable 503 with `code: "search_index_cache_capacity"` and Bolt
returns `Neo.TransientError.General.DatabaseUnavailable`, rather than silently
running an O(corpus) flat scan. The error reports required and assigned bytes.
Missing/stale/corrupt index generations still use the exact correctness
fallback.

Current forward edge SSTs also build an exact relationship sidecar for
bound-endpoint `MERGE`. `NAMIDB_EDGE_POINT_MAX_ENTRY_BYTES` and
`NAMIDB_EDGE_POINT_MAX_SST_BYTES` are optional hard ceilings on its
per-record and per-SST footprint; both default to `0` (unlimited). A positive
limit is enforced explicitly: crossing it fails the flush/compaction instead
of silently omitting the sidecar. A missing or corrupt sidecar on read falls
back to the authoritative CSR path.

Filtered vector indexes keep String/Bool ordinal postings for the label's
indexed, non-unique String/Bool properties inside each `.vg`, bounded by a
fixed 4096 distinct values per property (not configurable). The posting build
spills to the index spool under `NAMIDB_INDEX_BUILD_MEMORY_BYTES`. A legacy or
posting-less query may lazily use at most
`NAMIDB_VECTOR_FILTER_ID_CANDIDATE_CAP` complete sidecar IDs (default 8192,
`0` disables) before retaining the exact scan fallback.

Filtered `search.hybrid` widens its authoritative BM25 prefix up to
`NAMIDB_HYBRID_TEXT_FILTER_CANDIDATE_CAP` (default 65536) and applies the
predicate before sparse top-k. Reaching the cap switches to the exact flat
scorer, so the cap bounds indexed hydration without reducing recall.

Manifest/pointer versions are append-only per durable commit and are retained
temporarily for pinned readers and crash-safe CAS. The maintenance janitor
reclaims versions below the live-reader horizon after
`NAMIDB_SWEEP_MIN_AGE` (24 h by default) only while
`NAMIDB_COMPACTION_INTERVAL` is non-zero and `NAMIDB_SWEEP_DELETE=true`
(otherwise maintenance is disabled or the sweep is dry-run). Thus
object-count growth observed during the first hours of a bulk load is bounded
history under the default maintenance settings.

Objects the sweep can prove were installed once wait only
`--sweep-superseded-min-age` / `NAMIDB_SWEEP_SUPERSEDED_MIN_AGE` (default
`1h`, capped at `NAMIDB_SWEEP_MIN_AGE`). These are compaction inputs merged
away, replaced search segments, flushed WAL segments, and the retired
manifest versions that referenced them. Before the sweep retires a manifest
version below the horizon, it reads that version. Every object the version
references and no retained version references is deleted once the version
has been superseded for that long, and before the manifest version itself
is deleted. `NAMIDB_SWEEP_MIN_AGE` still guards objects that no manifest
version ever referenced, since one of those may be an upload whose commit
has not landed yet. A compaction pass that loses its install deletes its
own uploads right away. Each sweep publishes `namidb_store_bytes{kind}` and
`namidb_store_live_bytes` on `/v0/metrics`. `POST /v0/admin/sweep` runs a
sweep on demand.

Deletion guards, all on by default (details under "Deletion guards" in
`docs/architecture/restore-points.md`). `POST /v0/admin/sweep` waits up to
60 s for this engine's writer claim and otherwise answers
`503 writer_not_claimed`. Each maintenance cycle and admin sweep first reads
the object store's clock (an overwrite and HEAD of `<namespace>/gc/clock-probe`);
beyond `--sweep-max-clock-skew` / `NAMIDB_SWEEP_MAX_CLOCK_SKEW` (default
`300s`, `0s` off), or on a probe failure, it refreshes no restore point window
and deletes nothing (`namidb_sweep_skipped_clock_skew_total`; admin sweep
`503 clock_skew` / `clock_probe_failed`). A pass re-checks retention leases
every `--sweep-pin-recheck-every` / `NAMIDB_SWEEP_PIN_RECHECK_EVERY` deletions
(default `1000`). `--sweep-every-ticks` / `NAMIDB_SWEEP_EVERY_TICKS` (default
`1`) runs the periodic sweep on the first tick and then every N ticks, cutting
its LIST requests by N; the restore point window is still refreshed every
tick.

`--sweep-thin-accelerators` / `NAMIDB_SWEEP_THIN_ACCELERATORS` (default off)
thins restore points: the sweep reclaims the range accelerators (node
locators, property pages, edge point indexes, and paged property indexes
whose `.bin` body is kept) of SSTs kept only for the restore point window,
in a mark-then-delete pass with `--sweep-thin-grace` /
`NAMIDB_SWEEP_THIN_GRACE` (default `1h`, at least `15m`) between marking and
deleting and at most `--sweep-max-thin-deletes` /
`NAMIDB_SWEEP_MAX_THIN_DELETES` (default `50000`) deletions per pass.
Point-in-time copies of a thinned version answer the same, slower until
compacted. The admin sweep takes `"thin_accelerators"` (see "Thin restore
points" in `docs/architecture/restore-points.md`).

Manifest bodies (one per commit, kept for the restore point window) are
slimmer since 3.7, with no format change: adjacent proven-empty search event
ranges are merged (`NAMIDB_MANIFEST_MERGE_EMPTY_RANGES`, default on, `0`
writes them as 3.6 did), and the per-SST minimum and maximum of text and
binary properties keep a 64-byte prefix that is still a valid bound
(`NAMIDB_MANIFEST_STAT_STRING_CAP`, default `64` bytes, `0` keeps whole
values). Reading is the same either way, and 3.6.0 reads both.

`--restore-point-retention` / `NAMIDB_RESTORE_POINT_RETENTION` (default `0`,
off; e.g. `24h`, `7d`) keeps that history on purpose: every committed version
of the last `retention` stays restorable, so `POST /v0/admin/backup` with
`as_of` can copy the namespace exactly as it was at any instant in the window
(see [restore points](#get-v0adminrestore-points)). The maintenance loop
advances the window before each sweep, so it needs
`NAMIDB_COMPACTION_INTERVAL` above zero (the server refuses to boot
otherwise). The window starts empty when retention is first turned on and
fills up from there. Storage grows by what the namespace writes during the
window plus `NAMIDB_SWEEP_MIN_AGE`: one manifest body and one WAL segment per
commit, every flush output, and every SST that a later compaction
superseded — roughly `retention × ingest rate × compaction write
amplification`, plus `commits × manifest size`, on top of the live data. The
sweep's and a cold open's LISTs of `manifest/` and `wal/` grow with the
number of commits kept. Each sweep logs `restore_window_retained` /
`restore_window_bytes`, the objects kept only for the window. The periodic
sweep keeps window history by write time, so it also keeps orphans written
inside the window (failed uploads, abandoned compaction outputs). `POST
/v0/admin/sweep` with `"exact_window": true` reclaims them by reading every
version in the window. Setting the
retention back to `0` releases the window when the maintenance loop next
starts (multi-tenant: when each namespace next opens); a server that stops
refreshing it (stopped, or the namespace evicted) leaves a lease that expires
on its own once its points have aged out. See
[`docs/architecture/restore-points.md`](../../docs/architecture/restore-points.md).

If you don't configure any auth source, the server **refuses to start**
(since 2.2.0). Pass `--no-auth` / `NAMIDB_NO_AUTH=1` to explicitly boot in
unauthenticated mode for local development — it prints a loud warning, and
every request gets anonymous read-write access. Don't expose that port to
the public internet.

## Security & auth

A bearer token is **required by default** — configure one of the schemes
below, or opt out explicitly with `--no-auth`. All of them resolve a bearer
token to a role (read-only vs read-write) through one path, so HTTP and Bolt
resolve the same role. Namespace *scoping* is enforced on both protocols:
HTTP checks the routed namespace in its auth middleware, and multi-tenant
Bolt (since 2.3.0) re-resolves the token against the namespace each
statement routes to.

| Scheme | Flags | Notes |
|---|---|---|
| **Static token** | `--auth-token` (or `NAMIDB_AUTH_TOKEN`) | Single read-write token. |
| **Static token file** | `--auth-tokens-file` | Per-token roles **and** per-namespace scoping; hand out read-only tokens or tokens scoped to a namespace set. Takes precedence over `--auth-token`. |
| **OIDC / JWT** | `--jwt-jwks-url` (enables), `--jwt-issuer`, `--jwt-audience`, `--jwt-groups-claim` (default `groups`), `--jwt-write-group`, `--jwt-read-group`, `--jwt-namespaces-claim` | Verifies bearer tokens against a JWKS URL (RS/ES* sig, `exp`, optional `iss`/`aud`), maps a group claim → role and a claim → namespace scope. Requires building with `--features jwt`. Fail-closed: a validation failure is a 401; an unreachable JWKS at boot aborts startup. |
| **External policy (PDP)** | `--pdp-url` | POSTs `{subject, role, groups, action, …}` (or a schema op) to an OPA-style endpoint and denies unless it allows. **Fail-closed** on any error. Requires `--features pdp`. Can deny even reads, and gates DDL via `check_schema`. |

TLS: pass `--tls-cert` and `--tls-key` (PEM) to serve HTTPS (and Bolt over TLS);
omit them for plaintext (terminate TLS at a proxy/mesh instead). The Bolt
listener shares the same token and TLS config as HTTP.

The official container's liveness probe follows `NAMIDB_LISTEN` and switches
to HTTPS when `NAMIDB_TLS_CERT` or `NAMIDB_TLS_KEY` is set. Its loopback-only
HTTPS request deliberately skips certificate verification because deployment
certificates commonly omit loopback addresses. When overriding listen or TLS
with container command-line flags, mirror the same values in those environment
variables so the probe sees the effective endpoint, or explicitly replace the
image healthcheck in your orchestrator.

`jwt` and `pdp` are optional Cargo features (default off → the build is
byte-identical to static-token-only). Build the server with, e.g.,
`cargo build -p namidb-server --features jwt,pdp` to enable them.

## Endpoints (v0)

| Method | Path | Auth | Description |
|---|---|---|---|
| `GET`  | `/v0/livez`        | public  | Lock-free liveness (process is up) |
| `GET`  | `/v0/health`       | public  | Readiness + manifest version + epoch + writer status (503 while the writer is degraded) |
| `GET`  | `/v0/version`      | public  | Server build version, the namespace's storage format stamp and the formats the build reads and writes (see `docs/architecture/storage-format.md`) |
| `GET`  | `/v0/metrics`      | public  | Prometheus metrics (text exposition) |
| `POST` | `/v0/cypher`       | bearer  | Run a Cypher query (read or write) |
| `POST` | `/v0/admin/flush`  | bearer  | Force a memtable -> L0 SST flush; remains available and globally serialized under RSS pressure |
| `POST` | `/v0/admin/compact` | bearer | Drain L0 completely and block until done; outside the request timeout, single-flighted on its own permit. Run it after a bulk load |
| `POST` | `/v0/admin/sweep` | bearer (read-write) | Run the orphan sweep now and return its report; `exact_window` also reclaims garbage inside the restore point window (multi-tenant: `/:namespace/v0/admin/sweep`). See [below](#post-v0adminsweep) |
| `POST` | `/v0/admin/backup` | bearer (read-write) | Copy a point-in-time snapshot of the namespace to an allowlisted destination (disabled unless `--backup-target-uri` is set; multi-tenant: `/:namespace/v0/admin/backup`) |
| `GET` | `/v0/admin/restore-points` | bearer (read-write) | The restore point window and a page of its points, newest first (multi-tenant: `/:namespace/v0/admin/restore-points`) |
| `POST` | `/:namespace/v0/admin/restore` | bearer (read-write) | `--multi-tenant` only: copy an allowlisted backup into a namespace that does not exist yet (disabled unless `--backup-target-uri` is set; unprefixed `/v0/admin/restore` resolves the namespace like the other routes) |

### `POST /v0/admin/backup`

Live-safe by design: the copy pins a manifest version with a durable
retention lease the janitor honours, so no writer pause is needed and the
writer lock is never taken. The result is a self-contained, openable
namespace at the destination — point-in-time at the pinned version
(committed-but-unflushed WAL included; writes after the pin excluded).

```json
{ "to": "s3://backups-bucket/namidb/nightly?ns=prod", "force": false, "verify": true }
```

Optional fields: `as_of` (copy the namespace as it was at a restore point:
an RFC 3339 instant such as `"2026-11-03T09:30:00Z"`, resolved to the newest
version committed at or before it, or a manifest version as a JSON integer;
see [restore points](#get-v0adminrestore-points)), `version` (pin a manifest
version without checking the window; exclusive with `as_of`), `force`
(overwrite an existing destination pointer), `verify` (re-read and checksum
every copied object). Returns `{"source_version", "source_created_at",
"objects_copied", "bytes_copied"}`: the version copied and the instant it
was committed.

```json
{ "to": "s3://backups-bucket/namidb/pitr-0930?ns=prod", "as_of": "2026-11-03T09:30:00Z", "verify": true }
```

**The destination allowlist is the security boundary.** The server's
ambient cloud credentials write wherever `to` points, so the endpoint is
disabled (403) until the operator sets `--backup-target-uri` /
`NAMIDB_BACKUP_TARGET_URI`. The prefix carries the store options as well as
the location, e.g.
`s3://backups-bucket/namidb?endpoint=http://minio:9000&region=us-east-1&allow_http=true`.
`to` is compared with it component by component: the same scheme and
bucket (or host / account); a path at or below the prefix's path whose
extra segments are neither empty nor `.` / `..` (percent-encoded forms
included); and the same query parameters with the same values, in any
order, plus only `ns` (or `namespace`). A request can therefore never pick
its own `endpoint`, `region`, `allow_http` or `service_account`, and must
repeat the prefix's. On `file://`, the path must also resolve (symlinks
included) inside the prefix's directory. So with the prefix above,
`s3://backups-bucket/namidb/acme?ns=acme&region=us-east-1&endpoint=http://minio:9000&allow_http=true`
is accepted, and `s3://backups-bucket/namidb/../live?…`,
`s3://backups-bucket/namidb-evil/…` or `…&endpoint=http://10.0.0.5:9000`
are refused (403). One backup runs at a time — process-wide in
multi-tenant mode, where `/:namespace/v0/admin/backup` resolves the
namespace's committed state without opening it (cold namespaces stay
cold) and namespace-scoped tokens are enforced by the auth middleware —
with waiters getting a 503 after 30 s. A single-tenant server has no
restore endpoint: its one namespace is always open, the serving process
*is* the writer, and a restore needs an offline destination. Use
`namidb restore` with the server stopped.

Status codes: 403 for a read-only token, for a disabled endpoint, or for
`to` outside the allowlist; 400 for an invalid `to` (or, multi-tenant, an
invalid namespace name), for `code: "invalid_as_of"` (an `as_of` that is
neither an RFC 3339 instant nor a version, or one sent with `version`) and
for `code: "as_of_in_future"`; 404 `code: "restore_point_unavailable"` when
`as_of` falls outside the window (the body carries the window's `earliest`
and `latest` points), and `code: "namespace_not_found"` when the namespace
has no manifest; 409 when the destination already has a pointer
and `force` is unset, when the pinned version was reclaimed mid-copy, or
when `verify` finds a mismatch; 503 when another backup or restore holds
the permit for more than 30 s; 507/500 for other failures.

### `GET /v0/admin/restore-points`

Lists the namespace's restore point window: the versions a backup's `as_of`
can resolve to. Each committed version (a write, flush, compaction or DDL)
is a restore point. Read-write tokens only; reads committed state without
the writer lock (multi-tenant: `/:namespace/v0/admin/restore-points`, which
does not open the namespace, or the unprefixed route with
`X-NamiDB-Namespace`).

Query parameters: `limit` (page size, 1–1000, default 100) and `before`
(only versions strictly below it: pass the previous page's `next_before`).

```json
{
  "enabled": true,
  "retention_secs": 604800,
  "lease_expires_at": "2026-11-10T10:20:00Z",
  "earliest": { "version": 1182, "created_at": "2026-10-27T10:05:12.123456Z" },
  "latest":   { "version": 1931, "created_at": "2026-11-03T10:04:58.654321Z" },
  "points": [
    { "version": 1931, "created_at": "2026-11-03T10:04:58.654321Z" },
    { "version": 1930, "created_at": "2026-11-03T10:04:41.002113Z" }
  ],
  "next_before": 1930
}
```

`earliest` is the window's floor, the state at the start of the window: any
instant from `earliest.created_at` to now resolves to a restore point.
`latest` is the current version. With retention off (`enabled: false`,
`retention_secs` and `lease_expires_at` null) the window is just the current
version. `next_before` is null on the last page. Each listed point costs one
manifest read, so prefer `earliest`/`latest` when only the bounds matter.

Status codes: 403 for a read-only token; 400 for an invalid `limit`
(`code: "invalid_limit"`) or, multi-tenant, an invalid namespace name; 404
`code: "namespace_not_found"` when the namespace has no manifest.

### `POST /:namespace/v0/admin/restore` (multi-tenant)

Copies a backup into `:namespace`, which must not exist yet. A
multi-tenant server keeps every namespace at the root of its store,
which no `s3://` URI can address (`parse_uri` falls back to the
`tenants/` prefix), so `namidb restore` cannot write where the server
reads. This endpoint writes the copy through the server's own store.

```json
{ "from": "s3://backups-bucket/namidb/nightly?ns=prod", "verify": true }
```

Optional fields: `version` (restore an older manifest version of the
backup; a backup made by `admin/backup` holds version `0` only) and
`verify`. Returns `{"source_version", "objects_copied",
"bytes_copied"}`. The unprefixed `/v0/admin/restore` targets the
`X-NamiDB-Namespace` header or `--default-namespace`, and
namespace-scoped tokens are enforced like on every other route.

**Fresh namespaces only, no fencing.** The restore refuses with 409 when
the target is open on this server, is still being opened or evicted, is
already being restored, or has a manifest pointer in the store. There is
no `force`. While the copy runs, every request that would open the
target is refused as temporarily unavailable (HTTP 503, a Bolt failure),
so nothing can bootstrap an empty namespace under the copy. The copy runs
on its own task: a client or proxy that disconnects does not cut it short,
and the target stays reserved until it ends. Restoring over an existing
namespace means deleting its objects first, out of band, with no server
holding it open.

**A failed restore can simply be retried.** The pointer is written last,
and a namespace without a pointer was never opened (opening writes one),
so before copying the restore deletes whatever an interrupted attempt
left under the target. A copy that fails, including a `verify` mismatch
found after the pointer was written, deletes what it wrote before the
target is released.

`from` must sit inside the same `--backup-target-uri` allowlist as backup
destinations (same scheme, bucket, path rules and store options; see
above), and restores share the backup single-flight (one copy per process
at a time).

Status codes: 403 for a read-only token, for a disabled endpoint, or for
`from` outside the allowlist; 400 for an invalid `from` or namespace
name; 404 when `from` holds no backup (no manifest pointer, or not the
requested `version`), checked before anything is written; 409 as above,
and also when the source version was reclaimed mid-copy or `verify` finds
a mismatch; 503 when another backup or restore holds the permit for more
than 30 s; 507/500 for other failures, including an object the backup's
manifest names but the backup lacks. On a single-tenant server the route
does not exist (404).

### `POST /v0/admin/sweep`

Runs the orphan sweep for the namespace now, waiting for an in-flight
compaction pass to install first (it takes the same guard as the periodic
sweep), and returns the sweep's report as JSON. Outside the request
timeout, like the other maintenance routes. Multi-tenant:
`/:namespace/v0/admin/sweep`, or the unprefixed route with the
`X-NamiDB-Namespace` header.

```json
{ "exact_window": true, "min_age_secs": 3600, "dry_run": false }
```

Every field is optional, and an empty body means all defaults.

- `exact_window` (default `false`): build the live set from every manifest
  version in the restore point window instead of keeping every object
  written since the window opened. This reclaims orphans written inside the
  window, such as failed uploads and abandoned compaction outputs, while
  every point in the window stays restorable. It costs one manifest read
  per version in the window. If a version inside the window is missing, the
  sweep cannot prove the window's closure and keeps window history by write
  time for that run (the report's `exact_window` is then `false`).
- `min_age_secs` (default `--sweep-min-age`): the age guard for objects no
  manifest version ever referenced. It is always at least 600 s.
- `dry_run` (default: the opposite of `--sweep-delete`): report what would
  be reclaimed without deleting anything.

The report counts what was reclaimed: `orphans_found` and `bytes_freed`
for SST objects, of which `superseded_reclaimed` and
`superseded_bytes_freed` came through the superseded fast path (see
`NAMIDB_SWEEP_SUPERSEDED_MIN_AGE` above). It also counts manifest
snapshots, pointers, WAL segments, and objects kept for the restore point
window. The store totals the sweep listed are reported as
`store_sst_bytes`, `store_wal_bytes`, `store_manifest_bytes`,
`live_sst_bytes` and `live_wal_bytes`. `aborted_by_pin: true` means a
backup pinned an older version mid-sweep, so nothing was deleted; retry.

Status codes: 403 for a read-only token; 400 for a malformed body; 503
under memory pressure when a multi-tenant namespace is not open; 500 when
the sweep fails.

### `POST /v0/cypher`

Request:

```json
{
  "query": "MATCH (p:Person) WHERE p.age >= $min RETURN p.name AS name",
  "params": {"min": 18}
}
```

Response (read):

```json
{
  "columns": ["name"],
  "rows": [{"name": "Alice"}, {"name": "Bob"}]
}
```

Response (write):

```json
{
  "columns": ["a"],
  "rows": [{"a": {"_kind": "node", "id": "...", "label": "Person", "properties": {}}}],
  "write_outcome": {
    "nodes_created": 1,
    "edges_created": 0,
    "nodes_deleted": 0,
    "edges_deleted": 0,
    "properties_set": 0
  }
}
```

A `curl` round-trip:

```bash
TOKEN=$(openssl rand -hex 32)

namidb-server --store memory://demo --listen 127.0.0.1:8080 --auth-token "$TOKEN" &

curl -s http://127.0.0.1:8080/v0/health | jq .

curl -s -X POST http://127.0.0.1:8080/v0/cypher \
  -H "Authorization: Bearer $TOKEN" \
  -H 'Content-Type: application/json' \
  -d '{"query": "CREATE (a:Person {name: \"Alice\", age: 30}) RETURN a.name AS name"}' \
  | jq .

curl -s -X POST http://127.0.0.1:8080/v0/cypher \
  -H "Authorization: Bearer $TOKEN" \
  -H 'Content-Type: application/json' \
  -d '{"query": "MATCH (p:Person) RETURN p.name AS name, p.age AS age"}' \
  | jq .
```

### Error taxonomy

Failed statements return a JSON body with machine-readable fields (since
2.2.0) so a client can decide "fix the query" vs "back off" vs "retry"
without string-matching the message:

```json
{
  "error": "read execution failed: query exceeded the configured timeout",
  "code": "timeout",
  "neo4j_code": "Neo.ClientError.Transaction.TransactionTimedOut",
  "gql_status": "57014"
}
```

| Condition | HTTP | `code` | `neo4j_code` | `gql_status` |
|---|---|---|---|---|
| Syntax error | 400 | `parse_error` | `Neo.ClientError.Statement.SyntaxError` | `42001` |
| Semantic/plan error | 400 | `plan_error` | `Neo.ClientError.Statement.SemanticError` | `42000` |
| Feature not supported | 400 | `unsupported` | `Neo.ClientError.Statement.NotSupported` | `0A000` |
| Runtime evaluation error (division by zero, missing `$param`, type mismatch) | 400 | `eval_error` | `Neo.ClientError.Statement.ArgumentError` | `22000` |
| Unique-constraint violation | 409 | `constraint` | `Neo.ClientError.Schema.ConstraintValidationFailed` | `23000` |
| Relationship limit (`NAMIDB_PARALLEL_EDGES_MAX_PER_PAIR` relationships of the type already link the pair; nothing applied) | 409 | `relationship_limit` | `Neo.ClientError.Statement.ResourceLimitExceeded` | `54000` |
| Query timeout | 504 | `timeout` | `Neo.ClientError.Transaction.TransactionTimedOut` | `57014` |
| Row cap / search result caps / per-query working-memory budget | 413 | `row_cap`, `search_result_limit`, `search_document_limit`, `query_memory_limit` | `Neo.ClientError.Statement.ResourceLimitExceeded` | `54000` |
| Transient resource pressure | 503 | `search_index_cache_capacity`, `search_workspace_capacity`, `memory_pressure` | `Neo.TransientError.General.DatabaseUnavailable` | `53000` |
| Grouped write rolled back before it became durable (the writer dropped its staged batch; not applied) | 503 | `write_rolled_back` | `Neo.TransientError.General.DatabaseUnavailable` | `53000` |
| Write whose outcome is unknown (it may already be durable; the body also carries `"committed": "unknown"`): verify before retrying | 500 | `commit_outcome_unknown` | `Neo.DatabaseError.General.UnknownError` | `50N42` |
| Unclassified server fault | 500 | — | `Neo.DatabaseError.General.UnknownError` | `50N42` |

The same classes drive the Bolt `FAILURE` code, so official Neo4j drivers —
which auto-retry `Neo.TransientError.*` and nothing else — retry exactly the
transient conditions. Deterministic budgets (timeout, row cap, per-query
working memory) are
`ClientError` **on purpose**: a re-run exceeds the same budget again, so
auto-retrying them is a retry livelock. Bolt ≤ 5.4 has no GQLSTATUS on the
wire (GQL-aware drivers show the `50N42` polyfill for every failure); the
`gql_status` field in the HTTP body is the per-family status.

## Type mapping (JSON and Cypher)

| Cypher `RuntimeValue` | JSON |
|---|---|
| `Null`                | `null` |
| `Bool`                | `true` / `false` |
| `Integer`             | number (i64) |
| `Float`               | number (f64); `NaN`, `Infinity` and `-Infinity` as the strings `"NaN"`, `"Infinity"`, `"-Infinity"` (JSON numbers cannot hold them; `NAMIDB_JSON_NONFINITE_NULL=1` makes them `null`) |
| `String`              | string |
| `Bytes`               | base64 string |
| `Vector(f32)`         | array of numbers |
| `List`                | array |
| `Map`                 | object |
| `Date`                | ISO-8601 date string |
| `DateTime` (UTC, microseconds) | RFC-3339 timestamp string |
| `Node`                | `{"_kind": "node", "id", "label", "properties"}` |
| `Rel`                 | `{"_kind": "rel", "edge_type", "src", "dst", "properties"}` |
| `Path`                | array of alternating node/rel objects |

## Group commit (RFC-034)

`--group-commit-window` / `NAMIDB_GROUP_COMMIT_WINDOW` (default `0s` =
disabled) coalesces concurrently arriving auto-commit writes into one WAL
append + one manifest CAS: requests stage under the writer lock, register a
waiter, and are ACKed only after the group's single commit is durable and
the snapshot republished — read-your-own-writes is preserved, and a
statement failure rolls back alone. With the window at zero every write
commits inline, exactly as before. On real object storage (5-15 ms per
commit round-trip same-region) a `2ms`-`5ms` window lifts the interactive
write floor from ~1/commit-RTT to roughly group-size/commit-RTT; grouped
writes share fate on a commit failure (one merged WAL segment cannot be
partially durable). Single-tenant only for now.

## Concurrency model

`namidb-server` opens one `WriterSession` per process and serialises
every request behind a tokio `Mutex`. That's the single-writer-per-
namespace invariant from RFC-001, lifted up to the request layer: at
most one Cypher statement is in flight against the namespace at a time.
Read latency stays predictable, and throughput is bounded by the slowest
mutator. Concurrent read fan-out without holding the writer mutex is
RFC-021 work.

If you need horizontal read scale today, point several `namidb-server`
processes at the same `--store` URI. Each one serves reads off the same
manifest version, and only one is allowed to commit writes (the rest get
fenced via epoch CAS).

## Periodic flush

`--flush-interval` (default `30s`) controls how often the background
task turns the memtable into L0 SSTs. Set it to `0s` to disable the loop
and call `POST /v0/admin/flush` from cron or a sidecar instead. Manual flush is
also the authenticated pressure-relief escape hatch when new Cypher admission
is closed; its SST build still needs transient headroom.

A committed write also starts a flush once the memtable reaches
`--memtable-flush-bytes` / `NAMIDB_MEMTABLE_FLUSH_BYTES` (default 64 MiB) and,
since 3.7, at the latest at half of the memtable hard bound (twice
`NAMIDB_MEMTABLE_STALL_BYTES`), also when the byte trigger is `0` or set
higher (`NAMIDB_MEMTABLE_SOFT_FLUSH=0` restores the 3.6 trigger).

Since 3.7 a flush builds its node SST (body chunks and each sidecar) and each
edge type (both directions) in parallel on a bounded pool, with the writer
lock released as before. `NAMIDB_FLUSH_BUILD_THREADS` sets the pool size; the
default is half the CPUs the process may use (the container's CPU quota), at
least 1 and at most 8, and at most one per 512 MiB of
`NAMIDB_MEMORY_MAX_BYTES` when that is set, so containers with fewer than 4
CPUs or less than 1 GiB keep building serially and the other half of the
CPUs keeps serving writes during a flush.
`NAMIDB_FLUSH_BUILD_THREADS=1` runs the 3.6 serial build. The objects are the
ones the serial build writes. The pool size is logged at boot
(`flush build pool`) and exported with the flush timings
(`namidb_flush_builds_total`, `namidb_flush_build_seconds_total`,
`namidb_flush_search_seconds_total`, `namidb_flush_upload_seconds_total`,
`namidb_flush_build_max_seconds`, `namidb_flush_build_threads`,
`namidb_flush_build_peak_threads`); a build phase over 2 s logs
`slow flush build`.

## Metrics and the slow-query log

`GET /v0/metrics` renders the process query metrics in the Prometheus
text exposition format. It is unauthenticated, like `/v0/livez` and
`/v0/health`, so a scraper needs no bearer token. When TLS is on it is
served over HTTPS on the same listener.

```bash
curl -s http://127.0.0.1:8080/v0/metrics
```

| Metric | Type | Labels | What it is |
|---|---|---|---|
| `namidb_queries_total`          | counter   | `protocol`, `status` | Queries executed, by `http`/`bolt` and `ok`/`error` |
| `namidb_query_duration_seconds` | histogram | `protocol`, `kind`   | Execution wall-clock, by `http`/`bolt` and `read`/`write` |
| `namidb_queries_in_flight`      | gauge     |                      | Queries currently executing |
| `namidb_cache_max_bytes`        | gauge     |                      | Configured aggregate cache ceiling |
| `namidb_memory_max_bytes`       | gauge     |                      | Configured process RSS/working-set admission ceiling |
| `namidb_memory_resident_bytes`  | gauge     |                      | Most recently sampled process RSS/working set |
| `namidb_memory_reclaims_total`  | counter   |                      | Cache pressure-relief passes |
| `namidb_memory_rejected_queries_total` | counter |                | Queries rejected at the memory ceiling |
| `namidb_cache_capacity_bytes`   | gauge     |                      | Capacity assigned to enabled cache tiers |
| `namidb_cache_resident_bytes`   | gauge     |                      | Cache-accounted bytes currently resident |
| `namidb_cache_tier_capacity_bytes` | gauge  | `tier`, `budget`     | Byte ceiling each cache tier enforces (3.7) |
| `namidb_cache_tier_resident_bytes` | gauge  | `tier`, `budget`     | Bytes each cache tier holds, as charged against its ceiling (3.7) |
| `namidb_cache_tier_lookups_total` | counter | `tier`, `result`     | Lookups a tier answered (`hit`) or not (`miss`), for the tiers that count both (3.7) |
| `namidb_cache_tier_evictions_total` | counter | `tier`             | Entries a tier evicted to stay within its ceiling, for the tiers that count them (3.7) |
| `namidb_cache_tier_part_resident_bytes` | gauge | `tier`, `part`   | The `projected_reads` tier by part (3.7) |
| `namidb_memory_resident_parts_bytes` | gauge | `part`              | `namidb_memory_resident_bytes` split into `caches` and `other` (3.7) |
| `namidb_search_index_cache_capacity_bytes` | gauge |              | Capacity assigned to the shared decoded `.vg`/`.ft` pool |
| `namidb_search_index_cache_admission_rejections_total` | counter | `kind` | Valid vector/text indexes rejected by the configured pool |
| `namidb_vector_filter_bitmap_searches_total` | counter |             | Vector queries that applied embedded `.vg` metadata postings (vector-enabled builds) |
| `namidb_slow_queries_total`     | counter   |                      | Queries that crossed the slow-query threshold |
| `namidb_build_info`             | gauge     | `version`            | Always `1`; carries the build version |
| `namidb_uptime_seconds`         | gauge     |                      | Seconds since the server started |

**Cache tiers (3.7).** `budget="cache_max"` marks a tier whose budget is
carved out of `NAMIDB_CACHE_MAX_BYTES`; the resident bytes of those tiers add
up to `namidb_cache_resident_bytes` and their capacities to
`namidb_cache_capacity_bytes`. `budget="own"` marks a tier with a budget of
its own, in addition to the maximum. Every number is the tier's own
accounting: capacity is the ceiling it enforces, resident bytes are the
weights it charges against that ceiling (estimates of the heap it holds, not
pages counted by the kernel).

| `tier` | `budget` | What it holds | Counters |
|---|---|---|---|
| `sst_bodies` | `cache_max` | Raw SST bodies | lookups |
| `node_row_groups` | `cache_max` | Decoded node row groups | lookups |
| `property_sidecars` | `cache_max` | Decoded property sidecars (unique, equality and other index sidecars) | lookups |
| `sst_metadata` | `cache_max` | Parsed Parquet metadata (footer and page index) | lookups |
| `edge_streams` | `cache_max` | Decoded relationship property streams | lookups |
| `edge_readers` | `cache_max` | Opened edge SST readers | lookups |
| `bloom_filters` | `cache_max` | Bloom filters | lookups |
| `search_indexes` | `cache_max` | Decoded vector and full-text indexes (search builds only) | |
| `cache_path_registry` | `cache_max` | Paths and admission metadata of the tiers above | |
| `range_pages` | `cache_max` | Object ranges in RAM (a miss is an NVMe hit or a fetch) | lookups |
| `index_pages` | `cache_max` | Decoded paged-index pages (hits and misses are probes) | lookups |
| `node_views` | `cache_max` | Decoded node views | lookups, evictions |
| `adjacency` | `cache_max` | In-memory adjacency (CSR) | lookups, evictions |
| `label_members` | `cache_max` | In-memory label membership arrays | evictions |
| `projected_reads` | `cache_max` | Structural indexes, node directory, page spans, decoded property pages and key columns (a miss is an entry built from an SST) | lookups, evictions |
| `text_blocks` | `cache_max` | Decoded full-text posting and dictionary blocks, an eighth of the range-page share taken out of it (text builds only; a miss is a block decoded) | lookups |
| `replica_node_views` | `own` | A replica's private node views (same budget as `node_views`) | |
| `edge_property_pages` | `own` | Decoded relationship property pages (a miss is a page decoded) | lookups |
| `paged_edge_readers` | `own` | Opened paged edge readers shared by snapshots | |
| `posting_lengths` | `own` | Equality posting lengths | |
| `catalog_names` | `own` | Property-page catalog names | |
| `fresh_objects` | `own` | Bodies of objects this process just wrote | |
| `parallel_relationship_meta` | `own` | Parsed parallel-relationship sidecars | |
| `vector_codes` | `own` | Resident vector codes (vector builds only) | |
| `vector_delta_rows` | `own` | Decoded rows of fresh vector deltas kept next to their codes (`NAMIDB_VECTOR_DELTA_EXACT_CACHE_BYTES`; vector builds only) | |

`namidb_memory_resident_parts_bytes{part="caches"}` is the sum of every
tier's resident bytes, read once per scrape with the tier gauges;
`part="other"` is the sampled resident memory minus that (never below 0):
memtables, query working memory, open readers, the per-namespace
property-index and unique-key maps, the statement cache and the allocator's
pages.

Duration is measured per query and stops at the end of execution, so the
optional write-stall backpressure sleep is not counted as query latency.
Bolt schema-introspection probes (the `CALL` / `SHOW` calls GUIs issue)
are not counted as queries.

The **slow-query log** is separate from the metrics and controlled by
`--slow-query-threshold` (env `NAMIDB_SLOW_QUERY_THRESHOLD`, default
`1s`, set `0s` to disable). Any query at or above that wall-clock is
logged at `WARN`:

```
WARN slow query protocol="http" kind="read" status="ok" elapsed_ms=1840 query="MATCH (a:Person)-[:KNOWS*2]-(b) RETURN count(b)"
```

The statement text is logged truncated; parameters are never logged,
since they can carry sensitive values. The statement text itself is, so
a value inlined as a literal in the Cypher source (rather than passed as
a `$param`) does land in the log, the same as any SQL slow-query log.
Parameterise sensitive values to keep them out of it.

## Bolt protocol

Pass `--bolt-listen 0.0.0.0:7687` (or `NAMIDB_BOLT_LISTEN`) to expose
a Bolt 4.4 / 5.0 / 5.4 / 5.7 listener alongside the HTTP API (on 5.7
sessions every `FAILURE` also carries the GQLSTATUS fields). Both protocols
share the same `WriterSession`, the same auth token, and the same
single-writer-per-namespace invariant.

In single-tenant mode the listener serves the `?ns=` of `--store`. Under
`--multi-tenant` (since 2.3.0), statements route to the namespace named by
the Bolt `db` field — `session(database="acme")` in the official drivers —
falling back to `--default-namespace` when unset. An explicit transaction
is pinned to the database named at BEGIN, and a namespace-scoped token is
rejected (`Neo.ClientError.Security.Forbidden`) outside its scope, exactly
like the HTTP middleware.

Authenticated Bolt messages are capped at 64 MiB by default. Override the
exact-byte ceiling with `--bolt-max-message-bytes` or
`NAMIDB_BOLT_MAX_MESSAGE_BYTES`; the unauthenticated handshake and LOGON path
always remains capped at 64 KiB. An oversized authenticated request receives a
`Neo.ClientError.Request.Invalid` diagnostic and its connection closes cleanly,
so clients should split very large parameter sets into batches.

Authenticated data frames also share one process-wide working-set admission
budget before allocation and PackStream decode. It defaults to half of
`NAMIDB_MEMORY_MAX_BYTES` when that RSS governor is enabled, otherwise
`1073807360` bytes (~1 GiB), and can be set explicitly with
`NAMIDB_BOLT_MEMORY_BUDGET_BYTES`. An incomplete frame holds
`64 KiB + 2 × wire body bytes`; after its terminator, a data frame atomically
upgrades the same fail-fast lease to `64 KiB + 16 × wire body bytes` through
decode, parameter conversion, execution and any RUN prefetch. The server also
atomically reserves measured RSS headroom, including concurrent reservations,
before decode and retains that RAII guard through request handling; normal
admission repeats at execution time. `NAMIDB_BOLT_PARTIAL_MESSAGE_TIMEOUT`
(default `120s`, `0s` disables) bounds a frame from its first byte; completely
idle authenticated connections hold no message permit. Small PULL, DISCARD,
COMMIT, ROLLBACK, RESET, GOODBYE and LOGOFF frames remain available under
pressure.

```bash
namidb-server \
  --store memory://demo \
  --listen 0.0.0.0:8080 \
  --bolt-listen 0.0.0.0:7687 \
  --auth-token "$NAMIDB_AUTH_TOKEN"
```

```python
from neo4j import GraphDatabase
driver = GraphDatabase.driver("bolt://localhost:7687",
                              auth=("namidb", "$NAMIDB_AUTH_TOKEN"))
with driver.session() as s:
    s.run("CREATE (:Person {name: 'Alice'})")
    for r in s.run("MATCH (p:Person) RETURN p.name AS name"):
        print(r["name"])
```

See [RFC-022](../../docs/rfc/022-bolt-protocol.md) for the wire-level
design.

## Roadmap

- `/v0/cypher/stream`: NDJSON streaming for large read result sets.
- `/v0/cypher/arrow`: an Arrow IPC body for zero-copy DataFrame
  ingestion.
- Cache hit-rate gauges on `/v0/metrics` (adjacency, node, SST caches).

See the project [`README`](../../README.md) and [`docs/rfc/`](../../docs/rfc/)
for engine internals.

## License

[Business Source License 1.1](../../LICENSE), © NamiDB, Inc.
