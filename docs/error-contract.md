# Error contract (3.8)

Every error the engine answers carries a machine `code`, and the code decides
whether sending the same request again can succeed (`retryable`). This page is
the contract for HTTP and Bolt. The table is generated from
`crates/namidb-server/src/refusal.rs` (`CONTRACT`), and a unit test checks that
the two agree.

## Rules

- **`Retry-After` if and only if retryable.** A retryable answer carries the
  `Retry-After` header (whole seconds, rounded up) and `retry_after_ms` in the
  body. An answer that is not retryable carries neither, so a client or proxy
  that retries on `Retry-After` never replays a request that fails the same way
  every time.
- **HTTP body.** Every JSON error body has `error` (text), `code`, `neo4j_code`,
  `gql_status` and `retryable`, plus `retry_after_ms` when retryable. Refusals
  add a `details` object with what applies: `gate`, `reason`, `queued_ms`,
  `executed_ms`, `timeout_ms`, `waited_ms`, `queue_depth`, `drain_per_s`,
  `eta_ms`, `what`, `estimate`, `limit`, `setting`. Writes refused before
  anything ran say `applied: false`; a commit whose outcome is unknown says
  `committed: "unknown"`.
- **Bolt.** The FAILURE code is the `neo4j_code` column. A refusal's message
  starts with `[code] ` and, when retryable, ends with `; retry after N ms`.
  Only retryable codes use a `TransientError` class (official drivers retry
  those on their own). `cancelled` keeps Neo4j's `Transaction.Terminated`
  convention.
- **Statement lists and batched writes.** When a statement list
  (`statements: [...]`) or a `CALL { ... } IN TRANSACTIONS` stops after earlier
  statements or batches were applied, the answer says `retryable: false`
  whatever the failing statement's own code: sending it again would apply them
  twice.
- Codes are stable strings. New codes are additive.

## Codes

| code | HTTP | retryable | Bolt / `neo4j_code` | GQLSTATUS | Retry-After | meaning |
|---|---|---|---|---|---|---|
| `overloaded` | 503 | yes | `Neo.TransientError.General.DatabaseUnavailable` | 53000 | 2 s default | No read slot (or scan permit) within the admission window, refused at once because the queue's drain rate says none would free up in time or the queue is at its bound, or the deadline passed while the statement queued for a shared resource (details.reason: window, expected_wait, queue_full or deadline_in_queue; details.gate; HTTP gate http when the request cap is full). Retry-After from the queue's drain rate, 1-30 s plus up to 20% jitter. |
| `memory_pressure` | 503 | yes | `Neo.TransientError.General.DatabaseUnavailable` | 53000 | 2 s default | The process memory ceiling or the shared query working-memory pool is full, at admission or while running, or live memory outside the caches stayed at its read bound for the whole admission window (details.reason: live_memory), or the statement could not be admitted to planning within its window (details.reason: planning). Retry-After: the average statement time plus the next reclaim, 1-30 s. |
| `warming` | 503 | yes | `Neo.TransientError.General.DatabaseUnavailable` | 53000 | 5 s default | The deadline passed while the statement waited on a shared warm-up build that is really running (details.what, eta_ms), or /v0/health?ready=warm was asked while the namespace's open-time warm-up still holds readiness (details.what namespace_warm_up, waiting_for, elapsed_ms, max_wait_ms; body.warm). Retry-After: for a statement at least as long as the build has already run, 1-60 s; for the probe 0.1-5 s, never past NAMIDB_READY_MAX_WAIT. |
| `index_building` | 503 | yes | `Neo.TransientError.General.DatabaseUnavailable` | 53000 | 5 s default | A vector search whose index is still building ran out of time on the exact scan it fell back to. |
| `timeout` | 504 | no | `Neo.ClientError.Transaction.TransactionTimedOut` | 57014 | never | The statement ran out of its time limit while executing (details: queued_ms, executed_ms, timeout_ms). Retrying the same statement times out again. |
| `request_timeout` | 408 | no | `Neo.ClientError.Transaction.TransactionTimedOut` | 57014 | never | The HTTP request ceiling (NAMIDB_HTTP_REQUEST_TIMEOUT) passed before the handler answered. A write may still have been applied. |
| `query_too_expensive` | 422 | no | `Neo.ClientError.Statement.ResourceLimitExceeded` | 54000 | never | The statement's cost, known before execution, exceeds a configured bound (details.estimate, limit, setting). Change the statement. |
| `query_memory_limit` | 413 | no | `Neo.ClientError.Statement.ResourceLimitExceeded` | 54000 | never | The statement's own working-memory budget was exceeded. |
| `row_cap` | 413 | no | `Neo.ClientError.Statement.ResourceLimitExceeded` | 54000 | never | An operator materialised more rows than the configured row cap. |
| `search_workspace_capacity` | 413 | no | `Neo.ClientError.Statement.ResourceLimitExceeded` | 54000 | never | One search needs more than the whole search workspace pool (NAMIDB_SEARCH_WORKSPACE_MAX_BYTES). |
| `search_result_limit` | 413 | no | `Neo.ClientError.Statement.ResourceLimitExceeded` | 54000 | never | A search's result would exceed its byte limit. |
| `search_document_limit` | 413 | no | `Neo.ClientError.Statement.ResourceLimitExceeded` | 54000 | never | A document is larger than the exact full-text fallback accepts. |
| `search_index_cache_capacity` | 500 | no | `Neo.DatabaseError.General.UnknownError` | 50N42 | never | A search index is larger than the cache configured to hold it: a configuration problem, not load. |
| `writer_busy` | 503 | yes | `Neo.TransientError.General.DatabaseUnavailable` | 53000 | 2 s default | The write lock was not acquired within the writer lock bound; nothing was applied (applied: false). |
| `writer_unavailable` | 503 | yes | `Neo.TransientError.General.DatabaseUnavailable` | 53000 | 2 s default | This engine does not hold the namespace's writer claim; nothing was applied (applied: false). A fenced or reopening writer answers storage_error. |
| `write_stall_l0` | 503 | yes | `Neo.TransientError.General.DatabaseUnavailable` | 53000 | 2 s default | Writes are paused while compaction catches up with the L0 bound. Retry-After from the running compaction pass. |
| `write_rolled_back` | 503 | yes | `Neo.TransientError.General.DatabaseUnavailable` | 53000 | 1 s default | A grouped write whose staged rows were dropped before any commit; nothing was applied. |
| `write_backlog` | 503 | yes | `Neo.TransientError.General.DatabaseUnavailable` | 53000 | 1 s default | A write staged behind a commit whose I/O is slow; nothing was applied. |
| `commit_outcome_unknown` | 500 | no | `Neo.DatabaseError.General.UnknownError` | 50N42 | never | The store left the commit's outcome ambiguous: the write may be durable (committed: "unknown"). Never retried automatically. |
| `storage_degraded` | 507 | no | `Neo.DatabaseError.General.UnknownError` | 50N42 | never | Local persistence (spool disk) is full or unwritable: writes are refused until an operator fixes it; reads keep serving. |
| `constraint` | 409 | no | `Neo.ClientError.Schema.ConstraintValidationFailed` | 23000 | never | A schema constraint (for example a unique property) was violated. |
| `relationship_limit` | 409 | no | `Neo.ClientError.Statement.ResourceLimitExceeded` | 54000 | never | A pair of nodes already holds NAMIDB_PARALLEL_EDGES_MAX_PER_PAIR relationships of the type. |
| `namespace_unavailable` | 503 | yes | `Neo.TransientError.General.DatabaseUnavailable` | 53000 | 2 s default | The namespace could not be opened right now, or was evicted while the request waited for it. |
| `namespace_not_found` | 404 | no | `Neo.ClientError.Database.DatabaseNotFound` | 22000 | never | The namespace does not exist. |
| `unsupported_storage_format` | 409 | no | `Neo.DatabaseError.General.UnknownError` | 50N42 | never | The namespace is in a storage format this build cannot open. |
| `not_primary` | 421 | no | `Neo.ClientError.Cluster.NotALeader` | 08000 | never | A write sent to a read replica: send it to the primary. |
| `replica_behind` | 503 | yes | `Neo.TransientError.General.DatabaseUnavailable` | 53000 | 1 s default | The replica is below the requested minimum version: retry, or read from the primary. |
| `replica_stale` | 503 | yes | `Neo.TransientError.General.DatabaseUnavailable` | 53000 | 2 s default | The replica could not confirm the latest version recently: retry, or read from the primary. |
| `storage_error` | 500 | yes | `Neo.TransientError.General.DatabaseUnavailable` | 53000 | 1 s default | An object-store or file-system request failed, or the writer lost its manifest race: transient. |
| `internal_error` | 500 | no | `Neo.DatabaseError.General.UnknownError` | 50N42 | never | A failure retrying will not fix (corruption, an invariant, a format the build cannot read). |
| `unavailable` | 503 | yes | `Neo.TransientError.General.DatabaseUnavailable` | 53000 | 2 s default | Any other temporary refusal (an operator route already busy, for example). |
| `rate_limited` | 429 | yes | `Neo.TransientError.General.DatabaseUnavailable` | 53000 | 1 s default | A request rate or concurrency limit in front of the engine. |
| `cancelled` | 409 | no | `Neo.TransientError.Transaction.Terminated` | 57014 | never | An administrator cancelled the statement (Bolt keeps Neo4j's Transaction.Terminated class). |
| `parse_error` | 400 | no | `Neo.ClientError.Statement.SyntaxError` | 42001 | never | The statement does not parse. |
| `plan_error` | 400 | no | `Neo.ClientError.Statement.SemanticError` | 42000 | never | The statement parses but cannot be planned. |
| `unsupported` | 400 | no | `Neo.ClientError.Statement.NotSupported` | 0A000 | never | A feature the engine does not implement. |
| `eval_error` | 400 | no | `Neo.ClientError.Statement.ArgumentError` | 22000 | never | A runtime evaluation error (type mismatch, missing parameter, division by zero). |

An HTTP error answer built outside these paths still follows the rules: a 5xx
body without a code gets the fallback code of its status (`internal_error` for
500, `unavailable` for 503, `timeout` for 504, `storage_degraded` for 507), and
the request-timeout 408 gets a JSON body with `code: "request_timeout"`.

With `NAMIDB_COMMIT_ACK=body` (3.8), the write after an owed manifest pointer
that could not be created answers `commit_outcome_unknown`. Writes acknowledged
earlier stay durable: the writer reopens, and its claim publishes the pointer
(see [`commit-ack.md`](./commit-ack.md)).

## When a deadline is a 504 and when it is a 503

A statement's time limit (`--query-timeout`, or a smaller `timeout_ms` in the
request) counts from its arrival. What the engine answers when it passes
depends on where the statement was:

| where the time went | answer |
|---|---|
| Waiting for a read slot past the admission window (`NAMIDB_QUERY_ADMISSION_WAIT_MS`, 30 s as in 3.7, at most half the server's time limit; with `NAMIDB_ADMISSION_EARLY_REFUSE=1` also at most half the statement's own limit, a smaller `timeout_ms` included) | 503 `overloaded`, `details.reason: "window"`, `details.gate: "read_slots"` or `"namespace"` |
| Waiting for a permit of the long-read class past the window (3.8, opt-in: `NAMIDB_ADMISSION_EARLY_REFUSE=1`; by default the read goes on to the read slots without one, as 3.7 had no such class) | 503 `overloaded`, `details.reason: "window"`, `details.gate: "long"` |
| About to queue for a read slot when, at the rate reads have been leaving the full gate, its turn would come more than 1.2 x after its window ends (3.8, opt-in: `NAMIDB_ADMISSION_EARLY_REFUSE=1`) | 503 `overloaded` at once, `details.reason: "expected_wait"`, `details.gate: "read_slots"` |
| About to queue when the queue holds `NAMIDB_READ_QUEUE_MAX` reads, or, while the drain meter has no rate (after a start, or after 10 s in which the gate was not saturated), `NAMIDB_READ_QUEUE_COLD_MAX` reads (3.8; both off by default) | 503 `overloaded` at once, `details.reason: "queue_full"` |
| An HTTP request over `NAMIDB_HTTP_MAX_CONCURRENCY` requests in flight that gets no permit within `NAMIDB_QUERY_ADMISSION_WAIT_MS` (3.8, opt-in: `NAMIDB_HTTP_SHED=1`; by default it waits without a bound, as in 3.7). The operator routes are outside this cap | 503 `overloaded`, `details.reason: "queue_full"`, `details.gate: "http"` |
| Live memory (resident outside the caches) at its read bound for the whole window while other reads run (3.8, opt-in: `NAMIDB_ADMISSION_EARLY_REFUSE=1`; by default the read is admitted at the end of its window, as 3.7 had no such bound; the memory ceiling's own headroom check still applies) | 503 `memory_pressure`, `details.reason: "live_memory"` |
| Waiting to be planned past the window: statements being planned hold the memory planning may take, or the memory in use leaves no room for its planning (3.8) | 503 `memory_pressure`, `details.reason: "planning"`, `details.planning_needed_bytes`, `planning_held_bytes`, `planning_capacity_bytes` |
| Waiting for a scan permit (`NAMIDB_MAX_CONCURRENT_SCANS`) past the same window (3.8, opt-in: `NAMIDB_ADMISSION_EARLY_REFUSE=1`). By default, as in 3.7, this wait has no bound of its own: the statement's time limit and the HTTP request ceiling (a 408) bound it, and the time spent in it does not shorten the window of the gates that follow | 503 `overloaded`, `details.reason: "window"`, `details.gate: "scan"` |
| Admitted with less than 20 ms of its limit left after waiting in the queue (3.8, opt-in: `NAMIDB_ADMISSION_EARLY_REFUSE=1`; by default the read runs with what is left, as in 3.7, and answers or gets its 504; a limit shorter than 20 ms to begin with always runs) | 503 `overloaded`, `details.reason: "deadline_in_queue"` |
| Waiting for search workspace that other statements hold | 503 `overloaded`, `details.reason: "deadline_in_queue"`, `details.gate: "search_workspace"`, `details.waited_ms` |
| Waiting on a shared warm-up build that is running (a label count seed) | 503 `warming`, `details.what`, `details.eta_ms`; Retry-After is at least as long as the build has already run |
| Executing | 504 `timeout` with `details.queued_ms`, `executed_ms` and `timeout_ms`; not retryable |

By default the admission window is computed from the server's time limit,
as in 3.7: a request with a small `timeout_ms` may wait past half of it (or
past its deadline) for a slot, and is then admitted and answers or gets its
504. With `NAMIDB_ADMISSION_EARLY_REFUSE=1` the window is computed from the
statement's own time limit, so such a request is never admitted after half
its limit.

## Read admission (3.8)

A read takes, in this order: memory headroom (when `NAMIDB_MEMORY_MAX_BYTES`
is set) and the live-memory bound, a scan permit (a scan of a large label),
a permit of the long-read class (a statement that recently held its slot
longer than `NAMIDB_LONG_READ_MS`, 100 ms), and a read slot (or a slot of the
point-read or short-read lane). Before 3.8 the scan permit and memory came
after the read slot, so a read waiting for them held a slot other reads
could use. Every wait ends at the same admission deadline, except, by
default, the scan permit's: as in 3.7 it has no bound of its own, and the
deadline of the gates after it moves by the time it took. With
`NAMIDB_ADMISSION_EARLY_REFUSE=1` (read load shedding) the scan permit, the
long-read class and the live-memory bound refuse at the deadline; by
default a read that waited out its window for a long-read permit or for
live memory is admitted as 3.7 would have admitted it.

- **Early refusal (opt-in).** A read that would queue for a read slot is refused at
  once (`expected_wait`) when its place in the queue divided by the rate at
  which reads have left the gate while it was full (measured over the last
  10 s, from at least 20 such completions in at least 2 seconds) is more than 1.2 times the time
  left in its window. A queue that drains fast serves everyone; a queue that
  cannot drain in time answers in milliseconds instead of after the window.
  `NAMIDB_ADMISSION_EARLY_REFUSE=1` turns it on; it is off by default (with
  it on by default, 3.8.0 candidates refused reads that 3.7.0 waited for and
  answered). `NAMIDB_READ_QUEUE_MAX`
  (default 0, none) is a hard bound; `NAMIDB_READ_QUEUE_COLD_MAX` (default
  0, none) bounds the queue while the drain meter has no rate: after a
  start, and after any 10 s in which the gate was not saturated.
- **Adaptive read slots.** Unless `NAMIDB_MAX_CONCURRENT_QUERIES` is set
  (`NAMIDB_ADAPTIVE_READ_SLOTS=1` forces it on, `0` off), every second the
  server adds an eighth more slots while reads queue and its CPUs are below
  60% busy (reads waiting on the object store), keeps them only while the
  drain rate rises with them, and gives them back when the CPUs pass 85%,
  after 10 s without a queue, or at once when live memory reaches its bound.
  It never goes below two slots per CPU (at least 4) or above
  `NAMIDB_ADAPTIVE_READ_SLOTS_MAX` (default 8 x that, at least 32).
- **Long-read class (opt-in).** Long statements hold at most `NAMIDB_LONG_READ_SLOTS`
  slots (default 0, no class, as in 3.7; with `NAMIDB_ADMISSION_EARLY_REFUSE=1`
  one per CPU, half the read slots, plus the adaptive extra; off
  when `NAMIDB_MAX_CONCURRENT_QUERIES` is set), so short statements keep a
  reserve of slots under a heavy mix. A long statement that waited out its
  window for a permit goes on to the read slots without one (refused with
  `NAMIDB_ADMISSION_EARLY_REFUSE=1`).
- **Live memory.** When resident memory outside the caches reaches
  `NAMIDB_READ_LIVE_MEMORY_PERCENT` (80) of the memory the process may use
  (`NAMIDB_MEMORY_MAX_BYTES`, else the container limit or physical memory),
  new reads wait while at least one read runs, until it falls below 90% of
  that bound or their window ends (then they are admitted; with
  `NAMIDB_ADMISSION_EARLY_REFUSE=1` refused).

Metrics: `namidb_read_slots{kind}`, `namidb_read_slot_adjustments_total`,
`namidb_read_queue_depth{gate}`, `namidb_read_drain_per_second`,
`namidb_read_admission_refusals_total{gate,reason}`,
`namidb_read_admission_wait_seconds`, `namidb_reads_abandoned_total{stage}`
(queued or running when the client left), `namidb_reads_abandoned_running`,
`namidb_reads_overrun_total` (reads still running at twice their time limit,
each also logged once at WARN with its statement), `namidb_reads_isolated`
and `namidb_read_live_memory_bytes{kind}`. A read whose client left stays in
`/v0/admin/queries`, marked `abandoned: true`, until it has really stopped.

## How `Retry-After` is chosen

- `overloaded`: the time the reads queued now need to drain at the rate reads
  have been finishing (an average over about two seconds), between 1 and
  30 seconds, plus up to 20% jitter so refused clients do not return in one
  wave. Before a first measurement: 2 s.
- `memory_pressure`: the average time an admitted read holds its slot now
  (admitted reads over the drain rate) plus the 500 ms reclaim interval,
  between 1 and 30 seconds, plus jitter.
- `warming`: at least as long as the build has already run, 1 to 60 seconds.
  For `/v0/health?ready=warm` (3.8): a quarter of the warm-up's time so far,
  0.5 to 5 seconds, never past `NAMIDB_READY_MAX_WAIT`.
- `write_stall_l0`: from the running compaction pass (1 to 60 seconds).
- Every other retryable code: the default in the table.

## Changes in 3.8

- `search_workspace_capacity` was a retryable 503; it is now 413, not
  retryable (one search needs more than the whole pool).
- `search_index_cache_capacity` was a retryable 503; it is now 500, not
  retryable, Bolt `DatabaseError` (a configuration problem).
- `query_too_expensive` (422) is new: a full-text search whose cost, known
  before any posting is read, exceeds `NAMIDB_SEARCH_TEXT_MAX_TERMS` or
  `NAMIDB_SEARCH_TEXT_MAX_WALK_BYTES` (both opt-in, off by default).
- A deadline that passed in a queue or on a warm-up build is a retryable 503
  (`overloaded` or `warming`), not a 504.
- With `NAMIDB_ADMISSION_EARLY_REFUSE=1` the scan permit's wait is bounded
  by the admission window (`gate: scan`); by default it is not, as in 3.7.
- `/v0/health?ready=warm` answers 503 `warming` while the open-time warm-up
  holds readiness; see `docs/readiness.md`.
- Opt-in load shedding: with `NAMIDB_ADMISSION_EARLY_REFUSE=1` admission
  refuses early (`expected_wait`), and with `NAMIDB_HTTP_SHED=1` a request
  over the HTTP request cap waits at most the admission window and is then
  refused (`queue_full`, `gate: http`). By default both wait as in 3.7, and
  the default admission window stays 30 s. The same
  `NAMIDB_ADMISSION_EARLY_REFUSE=1` also bounds the scan permit's wait
  (`gate: scan`) and lets the long-read class (`gate: long`) and the
  live-memory bound (`memory_pressure`, `live_memory`) refuse at the end of
  the window; by default none of the three refuses; see "Read admission
  (3.8)".
- `Retry-After` of `overloaded` and `memory_pressure` is computed from the
  queue instead of a constant 2 s.
- A `memory_pressure` refusal at the process ceiling (`details.reason:
  "process_ceiling"`) adds `details.basis`: `in_use` (the memory in use
  reached the ceiling), `rss_backstop` (the resident set stayed at 105% of
  it after a purge) or `rss` (`NAMIDB_MEMORY_GUARD_BASIS=rss`), and
  `details.rss_bytes`. `details.resident_bytes` is the measure compared. See
  `docs/memory-guard.md`.
- New codes on answers that had none: `writer_busy`, `writer_unavailable`,
  `namespace_unavailable`, `storage_degraded` (the persistence-degraded 507),
  `storage_error`, `internal_error`, `unavailable`, `request_timeout`.
- Bolt: a write refused while local persistence is degraded, corruption, an
  invariant violation and an index larger than its cache are no longer
  `TransientError` (drivers retried them on their own).
- `replica_behind` advises 1 s instead of 2 s.
