# Readiness and warm-up (3.8)

`/v0/livez` says the process is up. `/v0/health` says the namespace is open
and can take writes (writer not degraded, memory under its ceiling; on a
replica, its head confirmed within the staleness bound). Neither says the
engine answers at normal latency: right after a start or a wake the first
statements pay, one round trip at a time, what the open-time warm-up has not
read yet. On an object store that is tens of milliseconds per request.

Since 3.8 the health body reports that warm-up, and
`/v0/health?ready=warm` (also `/<namespace>/v0/health?ready=warm` on a
multi-tenant server) waits for it:

| probe | answers 200 when |
|---|---|
| `/v0/livez` | the process runs |
| `/v0/health` | the namespace is open and healthy (unchanged) |
| `/v0/health?ready=warm` | as `/v0/health`, and the warm-up no longer holds readiness |

Until then `?ready=warm` answers 503 with code `warming` (retryable,
`Retry-After`, `details.what: "namespace_warm_up"`, `details.waiting_for`,
and the full `warm` object). A degraded namespace answers its own 503 first.
An orchestrator, load balancer or proxy in front of the engine should route traffic
to a node only once `?ready=warm` is 200; liveness probes stay on
`/v0/livez`.

## Flush failures and stored values (3.8)

Two more fields of the `/v0/health` body describe the namespace's durable
state. Neither changes `status` or the answer code: the rows they name stay
readable, and durable in the WAL.

- `flush`, present while the namespace's flushes fail (periodic or
  `/v0/admin/flush`) and absent once one lands:
  `{"consecutive_failures": 3, "failing_since_unix_ms": 1765756800000,
  "error": "..."}`. A flush waiting for a search segment compaction is not
  counted. Until a flush lands the WAL and the memtable keep growing, so
  alert on it.
- `stored_values`, present when the namespace's open found rows replayed
  from its WAL that the current write checks would refuse (values an
  earlier release acknowledged): node values the property pages cannot
  store (nested past 32 levels, a Map key past 1,024 bytes, more than
  1,000,000 elements or 64 MiB), relationship rows nested past 127 JSON
  levels, more distinct node property names than the catalog holds. It
  names up to 8 rows of each kind and why; the same text is logged as a
  warning. Since 3.8.0 the open counts those rows on a thread of its own
  after the server starts listening, so the field appears once that walk
  ends (about 0.25 s of one CPU for 2,000,000 replayed nodes); the first
  write or flush waits for the walk, so no write is checked before every
  stored row is counted. Such rows are kept at any depth an earlier release
  acknowledged, read back as written, flush and compact (a relationship
  row too), and updates of their other properties or labels are accepted;
  the flush writes the node SST that holds them without property pages
  (its reads use the SST body), and rewriting the values or deleting the
  nodes brings the pages back at the next merge.

## The `warm` object

```json
"warm": {
  "state": "warm",
  "ready": true,
  "started_at_ms": 1797100371317,
  "elapsed_ms": 3776,
  "ready_ms": 3736,
  "max_wait_ms": 60000,
  "background": "running",
  "phases": [
    {"name": "metadata",       "state": "done",    "before_ready": true,  "elapsed_ms": 956,  "bytes": 0,        "items": 7},
    {"name": "vector_codes",   "state": "done",    "before_ready": true,  "elapsed_ms": 509,  "bytes": 24800000, "items": 1},
    {"name": "text_metadata",  "state": "done",    "before_ready": true,  "elapsed_ms": 2270, "bytes": 87826895, "items": 1},
    {"name": "count_seeds",    "state": "done",    "before_ready": true,  "elapsed_ms": 2349, "bytes": 0,        "items": 1},
    {"name": "filter_sets",    "state": "skipped", "before_ready": true,  "elapsed_ms": 0,    "bytes": 0,        "items": 0, "reason": "no vector-index filter property to partition (or NAMIDB_WARM_FILTER_SETS=0)"},
    {"name": "sidecar_leaves", "state": "running", "before_ready": false, "elapsed_ms": 39,   "bytes": 0,        "items": 0}
  ]
}
```

`state` is one of:

- `off`: no warm-up runs (`NAMIDB_PREFETCH=0`, or `NAMIDB_SINGLE_TENANT_WARM=0`
  on a single-tenant server). Ready at once.
- `warming`: a phase that decides readiness is pending or running.
- `warm`: every such phase is done or skipped.
- `failed`: a phase stopped on an error (a store error, memory pressure).
  Ready anyway: the statements read what the warm-up could not.
- `timed_out`: still warming when `NAMIDB_READY_MAX_WAIT` (60 s) passed since
  the open. Ready anyway.

A phase is `pending`, `running`, `done`, `skipped` or `failed`, with a
`reason` when it was skipped, failed or stopped at a budget. `shared_builds`
lists builds statements may wait on that are running now (a label count
seed started by a statement, for example). Once a namespace is ready it
stays ready: a build that starts later is listed, but `?ready=warm` keeps
answering 200.

## The phases

Phases that decide readiness:

1. `metadata`: node SST footers and node-record index pages, edge SST
   readers and bloom filters, every vector and full-text index's segment
   readers (up to 256 node and 256 edge SSTs).
2. `vector_codes`: the RaBitQ code and id blocks of the opened vector bases,
   within half of the range cache's RAM budget.
3. `text_metadata`: each full-text segment's dictionary, document and
   version tables and posting-list heads, within a quarter of that budget.
4. `count_seeds`: the exact count of each label the manifest cannot count
   (overlapping node SSTs), smallest label first, one background seed at a
   time, run beside the phases above. Bounded: labels over
   `NAMIDB_WARM_COUNT_SEED_MAX_ROWS` (50,000,000) or
   `NAMIDB_WARM_COUNT_SEED_MAX_BYTES` (8 GiB of SST bytes) are left to the
   statements that count them; after `NAMIDB_WARM_COUNT_SEED_MAX_WAIT` (20 s)
   the phase stops holding readiness, a seed running then finishes in the
   background and labels not started are left to statements; a label whose
   seed failed three times is left to statements; under memory pressure the
   phase stops. A statement that counts a label before its seed has finished
   counts it itself, as before (with `NAMIDB_COUNT_WAIT_FOR_SEED=1` it waits
   for the seed, and a deadline that passes there is a 503 `warming`, not a
   504). A read replica has no background seeds (its counts belong to one
   manifest version): there the phase runs, once, the reconciliation the
   first counting statement would run, installing every label's count, when
   the namespace holds at most `NAMIDB_WARM_COUNT_RECONCILE_MAX_ROWS`
   (5,000,000) node rows. It runs under a memory account of its own
   (`NAMIDB_WARM_COUNT_RECONCILE_MAX_BYTES`, a sixteenth of
   `NAMIDB_MEMORY_MAX_BYTES` by default) and stops, installing nothing,
   past it or under memory pressure.
5. `filter_sets` (3.8): after the phases above, the filter membership
   partition of every native filter property of every vector index (one
   column pass per property keeps the ids of every value, so the first
   filtered vector searches after a start find their member set instead of
   waiting on its build). Labels over `NAMIDB_WARM_FILTER_SETS_MAX_ROWS`
   (2,000,000) are skipped; `NAMIDB_WARM_FILTER_SETS=0` skips the phase.
   After `NAMIDB_WARM_FILTER_SETS_MAX_WAIT` (20 s) it stops holding
   readiness and the partitions go on building in the background. The
   reason gives how many were built, skipped and failed. A namespace that
   closes during the phase records it as skipped.

The background phase `sidecar_leaves` (paged sidecar navigation and leaves)
does not hold readiness: no statement waits on it the way searches wait on
codes and text metadata.

The byte budgets are the warm-up's existing shares of the range cache; the
time budget is `NAMIDB_READY_MAX_WAIT`. The warm-up does not yield to
statements (that was tried in 3.6 and made the warm-up four times longer).

Other code can register a shared build with
`namidb_storage::warm_status::begin_shared_build(prefix, what, before_ready)`.
A build registered with `before_ready = true` while the namespace is still
warming holds readiness until it ends, within the same bound.

The label count seeds (`count_seed`) and the filter-membership builds of
filtered vector searches (`filter_sets`, 3.8) are registered this way,
both with `before_ready = false`: they are listed while they run, and a
statement whose deadline passes while it waits on one is refused as a
retryable 503 `warming` instead of a 504. These shared builds do not hold
readiness themselves: the open-time partitions hold it through the
`filter_sets` phase above, and a build a statement starts later (a new
filter value, a new flushed corpus) is only listed, because readiness, once
reached, is not taken back.

## Metrics

`/v0/metrics` reports the warm-up of the open namespaces (one in
single-tenant mode), with no namespace label:

- `namidb_warm_namespaces{state="off"|"warming"|"warm"|"failed"|"timed_out"}`:
  open namespaces by the `warm.state` of `/v0/health`;
- `namidb_warm_ready_namespaces`: those whose `?ready=warm` answers 200;
- `namidb_warm_ready_seconds_max`: the longest time from open to readiness
  among the ready ones;
- `namidb_warm_warming_seconds_max`: the longest a namespace that is not
  ready yet has been warming;
- `namidb_warm_background_namespaces`: those whose background
  `sidecar_leaves` phase still runs.

## Settings

| Env var | Default | What it does |
|---|---|---|
| `NAMIDB_READY_MAX_WAIT` | `60s` | The longest the warm-up holds `?ready=warm` (`60s`, `1500ms`, `2m` or seconds). |
| `NAMIDB_WARM_COUNT_SEED_MAX_ROWS` | `50000000` | Largest label (rows, an upper bound) seeded at open; `0` turns the phase off. |
| `NAMIDB_WARM_COUNT_SEED_MAX_BYTES` | `8589934592` | Largest label (SST bytes attributable to it) seeded at open. |
| `NAMIDB_WARM_COUNT_SEED_MAX_WAIT` | `20s` | The longest the count seeds hold readiness. |
| `NAMIDB_WARM_COUNT_RECONCILE_MAX_ROWS` | `5000000` | Replica only: the most node rows for which the warm-up reconciles the label counts. |
| `NAMIDB_WARM_COUNT_RECONCILE_MAX_BYTES` | ceiling / 16 (512 MiB without a ceiling) | Replica only: the most bytes of node rows the reconciliation keeps; past them, or under memory pressure, it stops and the counts are left to statements. |
| `NAMIDB_WARM_FILTER_SETS_MAX_WAIT` | `20s` | The longest the open-time filter-set partitions hold readiness; `0` never holds it. |
| `NAMIDB_PREFETCH` | on | `0` turns the open-time warm-up off (state `off`). |

## Measured (3.8)

A 200,000-passage namespace (NQ text, Cohere 768-d embeddings, a full-text
and a vector index; 169 nodes rewritten after the load so the node SSTs
overlap and the manifest cannot count `:Passage`) on an S3-compatible store
with 25 ms or 60 ms added to every response, the engine on 4 cores with an
8 GiB memory ceiling and a 2 GiB cache. Each run restarts the engine and
probes from the process start; "new" is the median of seven statements of
the same kind the engine had not run, once warm.

| | before, routed at `/v0/health` 200 | 3.8, routed at `?ready=warm` 200 |
|---|---|---|
| 25 ms, primary: time to the gate | 0.31 s | 3.94 s |
| first vector search (new on the warm engine) | 276 ms (112 ms) | 136 ms (112 ms) |
| first 12-term BM25, two statements (new) | 544 and 2,632 ms (803 ms) | 348 and 861 ms (428 ms) |
| first `count(:Passage)` | 621 ms | 0.5 ms |
| 25 ms, read replica: time to the gate | 0.21 s | 3.90 s |
| first vector search (new) | 251 ms (86 ms) | 139 ms (113 ms) |
| first 12-term BM25, two statements (new) | 642 and 3,134 ms (716 ms) | 273 and 286 ms (329 ms) |
| first `count(:Passage)` | 279 ms | 0.6 ms |
| 60 ms, primary: time to the gate | 0.61 s | 8.77 s |
| first vector search (new) | 630 ms (252 ms) | 313 ms (310 ms) |
| first 12-term BM25, two statements (new) | 1,478 and 7,927 ms (1,782 ms) | 527 and 2,797 ms (1,346 ms) |
| first `count(:Passage)` | 460 ms | 0.5 ms |

No statement timed out in any run. A filtered vector search still pays its
filter-membership set on first use (1.3 to 3.5 s here; 16 concurrent ones
right after the gate had a p50 of 1.1 to 1.6 s at 25 ms against about 0.1 s
for a new one on the warm engine); that build belongs to the filtered-vector
cold-start work, which can register it as a shared build so that readiness
waits for it.
