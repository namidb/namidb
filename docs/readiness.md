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
An orchestrator, load balancer or the hosted data plane should route traffic
to a node only once `?ready=warm` is 200; liveness probes stay on
`/v0/livez`.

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
   (5,000,000) node rows.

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

## Settings

| Env var | Default | What it does |
|---|---|---|
| `NAMIDB_READY_MAX_WAIT` | `60s` | The longest the warm-up holds `?ready=warm` (`60s`, `1500ms`, `2m` or seconds). |
| `NAMIDB_WARM_COUNT_SEED_MAX_ROWS` | `50000000` | Largest label (rows, an upper bound) seeded at open; `0` turns the phase off. |
| `NAMIDB_WARM_COUNT_SEED_MAX_BYTES` | `8589934592` | Largest label (SST bytes attributable to it) seeded at open. |
| `NAMIDB_WARM_COUNT_SEED_MAX_WAIT` | `20s` | The longest the count seeds hold readiness. |
| `NAMIDB_WARM_COUNT_RECONCILE_MAX_ROWS` | `5000000` | Replica only: the most node rows for which the warm-up reconciles the label counts. |
| `NAMIDB_PREFETCH` | on | `0` turns the open-time warm-up off (state `off`). |

## Measured (3.8 W8)

A 200,000-passage namespace (NQ text, Cohere 768-d embeddings, a full-text
and a vector index) on an S3-compatible store with 25 ms added to every
response, the engine on 4 cores with an 8 GiB memory ceiling and a 2 GiB
cache, restarted and probed from the process start:

| | 3.8 before W8, routed at `/v0/health` 200 | 3.8, routed at `?ready=warm` 200 |
|---|---|---|
| time to the gate | 0.37 s | 4.14 s |
| first vector search / a new one on the warm engine | 253 ms / 116 ms (2.2 x) | 139 ms / 115 ms (1.2 x) |
| first 12-term BM25 / a new one on the warm engine | 655 ms / 567 ms | 347 ms / 862 ms |
| first `count(:Passage)` with overlapping node SSTs | 621 ms (the seed, inside the statement) | 0.6 ms (seeded before ready) |

A filtered vector search still pays its filter-membership set on first use
(about 1.5 s here, 6 x a new one on the warm engine); that build belongs to
the filtered-vector cold-start work, which registers it as a shared build.
