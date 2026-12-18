# Changelog

All notable changes to NamiDB will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and the released CLI/server binaries, HTTP/Bolt and Cypher surfaces, PyPI
package, official container images, and durable on-disk formats follow
[Semantic Versioning](https://semver.org/spec/v2.0.0.html). Breaking changes to
those released surfaces bump the major version and are called out in the
**Breaking** section and release notes.

The Rust workspace crates are not published to crates.io. Their low-level
`pub` implementation types are not yet a stable package API; a future
crates.io release will establish and document that API explicitly.

## [Unreleased]

## [3.8.0] - 2026-12-18

3.8.0 is a minor release. It closes the findings of a three-node load test
of 3.7.0 and a set of search defects. Writes say where
their time goes, and sustained ingest no longer stalls: a new full-text or
vector index starts building at once and its first base is built faster,
the L0 merge keeps going under write pressure, vector base builds run on
several threads, the periodic orphan sweep also runs during a long load,
and the relationship endpoints of a batch are resolved with fewer object
reads. Every refusal now answers in one error contract (code, retryable,
`Retry-After` only when retrying helps), read admission can refuse early
instead of queueing past its deadline (opt-in), the memory guard compares
the memory in use instead of the resident set, `/v0/health?ready=warm`
reports when a namespace answers at normal latency, and a one-round-trip
commit is available as an opt-in. Search is faster: RaBitQ probes scan
pages with byte lookup tables, full-text MaxScore scores whole windows over
decoded posting columns and serves queries of up to 256 terms, a search no
longer waits for its read-ahead, filtered vector searches build their
member sets once in the background, and the cache tiers lend unused room to
a tier that is full and missing. Cypher gains `OPTIONAL CALL`, `CALL (*)`
and subqueries in more positions; correlated subqueries, relationship
predicates, `DISTINCT` endpoints, list comprehensions, top-k and grouping
reads do less work; node views take a third less memory; and the fixed
cost of a short HTTP statement is lower. Several answers that were wrong in
3.7.0 are fixed (see **Fixed**).

Every changed default and released surface is listed under **Breaking and
behaviour changes**, with the switch that restores 3.7 where there is one.
They change status codes and error classes of the HTTP and Bolt surfaces,
which the semver rule above would make a major release; 3.8.0 keeps the
minor number, as 3.6.0 did: a client that reads `code` and retries on
`retryable` needs no change, and the storage stays readable by 3.7.0 (see
**Upgrade and rollback**).

### Breaking and behaviour changes

These are the changes a 3.7.0 client or operator can observe without
changing anything on its side. Each one names its switch, if it has one;
the entries under Added, Changed and Fixed have the detail.

**Error answers (HTTP and Bolt; `docs/error-contract.md`)**

- Every JSON error body carries `retryable` (and `retry_after_ms` when it is
  retryable); refusals carry a `details` object. `Retry-After` is sent if
  and only if the answer is retryable. Codes are added to answers that had
  none: `writer_busy`, `writer_unavailable` (the text `writer_not_claimed`
  is kept), `namespace_unavailable`, `storage_degraded` (507),
  `storage_error`, `internal_error`, `unavailable` (any other uncoded 503),
  `request_timeout` (408, now with a JSON body) and `timeout` (an uncoded
  504). A statement list or `CALL ... IN TRANSACTIONS` that stops after
  something ran answers `retryable: false` without `Retry-After`, and its
  failure body carries `code`, `neo4j_code`, `gql_status` and `retryable`
  at the top level. The error layer never drops or truncates a body. No
  switch.
- Status changes: `search_workspace_capacity` 503 -> 413 (not retryable);
  `search_index_cache_capacity` 503 -> 500 (not retryable); a deadline
  passed while waiting for search workspace 504 -> 503 `overloaded`
  (`deadline_in_queue`, gate `search_workspace`); a deadline passed on a
  running count seed 504 -> 503 `warming`; with
  `NAMIDB_ADMISSION_EARLY_REFUSE=1`, a read whose queue wait left less than
  20 ms 504 -> 503 `overloaded` (by default it runs with what is left, as
  in 3.7). New
  `query_too_expensive` (422, GQL 54000, Bolt `ResourceLimitExceeded`).
  `replica_behind` advises 1 s (was 2 s); `overloaded` and
  `memory_pressure` advise a wait computed from the queue's drain rate
  (1-30 s). No switch.
- Bolt: refusal messages start with `[code] `, retryable ones end with
  `; retry after N ms`; storage degraded, corruption, invariant failures and
  `search_index_cache_capacity` are no longer `TransientError`;
  `search_workspace_capacity` is `ResourceLimitExceeded`; a deadline in a
  queue is `TransientError` `[overloaded]` instead of
  `TransactionTimedOut`. No switch.

**Admission and memory**

- Load shedding is opt-in; by default reads and HTTP requests wait as in
  3.7 (a 30 s admission window, `NAMIDB_QUERY_ADMISSION_WAIT_MS`). With
  `NAMIDB_ADMISSION_EARLY_REFUSE=1` a read is refused at once with 503
  `overloaded` (`expected_wait`, gate `read_slots`) when the queue's
  measured drain rate says it cannot be admitted within its window (3.8.0
  release candidates had this on and a 10 s window by default, and refused
  queued reads that 3.7.0 waited for and answered); `NAMIDB_READ_QUEUE_MAX` is an optional hard bound (0, none, by
  default) and `NAMIDB_READ_QUEUE_COLD_MAX` defaults to 0 (no bound before
  the first drain sample). The same switch bounds the scan permit's wait
  by the admission window (503 `overloaded`, gate `scan`) and lets the
  long-read class (gate `long`) and the live-memory bound
  (`memory_pressure`, `live_memory`) refuse at the end of the window; by
  default a read waits for its scan permit as in 3.7 (bounded by its time
  limit and the HTTP request ceiling), and a read that waited out its
  window for a long-read permit or for live memory is admitted (3.8.0
  release candidates refused all three by default). The same switch also
  caps the admission window at half the statement's own limit (a smaller
  `timeout_ms`); by default the window is sized from the server's limit,
  as in 3.7 (release candidates applied the cut by default and refused
  small-`timeout_ms` reads that 3.7.0 admitted and answered).
- Read slots are adaptive when `NAMIDB_MAX_CONCURRENT_QUERIES` is unset
  (they grow while reads queue with CPUs idle, up to
  `NAMIDB_ADAPTIVE_READ_SLOTS_MAX`); a set value stays fixed, as in 3.7.
  Long statements can get their own slot class (`NAMIDB_LONG_READ_SLOTS`;
  off by default, as in 3.7, and when slots are set; one per CPU with
  `NAMIDB_ADMISSION_EARLY_REFUSE=1`). The scan permit is taken before the
  read slot.
- When resident memory outside the caches reaches
  `NAMIDB_READ_LIVE_MEMORY_PERCENT` (80) of what the process may use (`0`
  turns it off), new reads wait (at most their admission window) while
  other reads run; with `NAMIDB_ADMISSION_EARLY_REFUSE=1` they are then
  refused with 503 `memory_pressure` (`reason: live_memory`). A read that
  waited for its slot checks memory again before it runs.
- With `NAMIDB_HTTP_SHED=1` a request over `NAMIDB_HTTP_MAX_CONCURRENCY`
  (1024) waits at most the admission window, then gets 503 `overloaded`
  (gate `http`, `queue_full`); by default it waits without a bound, as in
  3.7. The
  health, readiness, version and metrics probes are outside that cap, and
  `/v0/admin/*` has its own cap, `NAMIDB_HTTP_ADMIN_MAX_CONCURRENCY` (64).
- The memory guard compares `NAMIDB_MEMORY_MAX_BYTES` with the memory in
  use (live heap plus shared pages plus the start-up baseline), with RSS as
  a backstop at 105 % (`NAMIDB_MEMORY_GUARD_BASIS=rss` restores the 3.7
  comparison; any other value refuses to start). At the ceiling only the
  largest running query budget is stopped first. The automatic per-query
  budget stays 50 % of the ceiling, as in 3.7.
- Under an 8 GiB ceiling (`NAMIDB_MEMORY_SMALL_PLAN=0` turns this off): the
  allocator keeps freed memory for its usual 10 s, as in 3.7.0, but returns
  it at once while 30 % of the ceiling or more is in use
  (`NAMIDB_ALLOCATOR_PROMPT_IN_USE_PERCENT`; it also does so from 80 % of
  the ceiling resident, at every ceiling, as in 3.7.0; see **Fixed**), caches
  are reclaimed at 85 % (was
  90 %), idle runtime threads leave after 10 s (was 60 s;
  `NAMIDB_RUNTIME_THREAD_KEEP_ALIVE_MS`), a statement's
  guaranteed share of the query pool is smaller, and transparent huge pages
  are off for the process (`MIMALLOC_ALLOW_THP=1` keeps them; see
  **Fixed**). At every ceiling a
  concurrent write's fork reserves at most 1/16 of the ceiling, and, while
  the allocator returns memory at once, the watchdog also returns retained
  memory (`NAMIDB_MEMORY_PURGE_RETAINED_PERCENT`);
  under an 8 GiB ceiling it also does so once per idle period, after 2 s
  with no statement running or started (`NAMIDB_MEMORY_PURGE_IDLE_MS`). At
  8 GiB and above, and with `NAMIDB_MEMORY_SMALL_PLAN=0`, the idle purge is
  off by default, as 3.7 never purged when idle: after a purge the next
  statement takes fresh pages from the kernel on every thread.
- Statements hold each node once in their memory budget
  (`NAMIDB_NODE_CHARGE=holder` restores 3.7's per-holder charge), so fewer
  413 `query_memory_limit` and 503 `memory_pressure` refusals.
- Planning counts against the per-query memory budget
  (`NAMIDB_QUERY_MEMORY_MAX_BYTES`), at 16 KiB per relationship step of
  the statement's patterns (planning memory is now linear in the steps,
  see **Fixed**). A statement that would need more is refused with 413
  `query_memory_limit` (Bolt `ResourceLimitExceeded`) before it is
  planned. The bound is never below 320 MiB (20,480 steps), ten times the
  2,048 steps the parser accepts, so on a 512 MiB, 1 GiB or 2 GiB engine
  (and on any budget) no statement that parses is refused by it: the
  2,048-step parse limit is the limit. With the budget at `0` there is no
  bound.
- With a memory ceiling, statements being planned at once share at most
  the query pool, or the planner's floor when that is larger, never more
  than 80% of `NAMIDB_MEMORY_MAX_BYTES`: a statement waits in line for its
  planning within its admission window and is then refused with a retryable
  503 `memory_pressure` (`details.reason: "planning"`), or with 413
  `query_memory_limit` at once when its planning alone is past that limit.
  Planning is estimated as the planner charges it, 16 KiB per relationship
  step, so a statement the parser accepts (2,048 steps at most, 32 MiB) is
  never past that limit on a ceiling of 40 MiB or more, and long
  statements plan side by side: on a 410 MiB ceiling ten 2,048-step
  statements at once, on a 1.6 GB ceiling four 1,500-step ones with room
  to spare. A statement waits only when more than that are planned at
  once, or when the memory in use leaves no room for its planning.
- The parse and plan caches share one budget (`NAMIDB_STATEMENT_CACHE_MAX_BYTES`,
  a sixteenth of the ceiling between 4 and 64 MiB, 64 MiB without one): a
  statement whose parse or plan is larger than a quarter of it is planned
  again each time it is sent instead of being reused. With planning
  linear this takes more than one long pattern: on a release build with
  the 4 MiB minimum, `MATCH` chains of 100 to 2,048 steps were all kept
  (a 1,000-step one took about 0.8 MB).
- Over the memory ceiling with no statement running, the guard admits one
  statement at a time after its reclaim, and the readiness probe reports
  memory pressure only while a statement is running (both refused for as
  long as the memory stayed high before). An HTTP request is admitted this
  way only once its body has arrived. Bodies read this way share 4 MiB: a
  body takes its whole read limit (its declared size, at most 4 MiB) when
  its first byte arrives, so a client that has sent nothing holds
  nothing, and a body still unread at the end of the request's admission
  wait is refused with 503 `memory_pressure` and gives its room back. A
  client that has started its body and then stalls can hold its share of
  the 4 MiB, and keep other over-ceiling HTTP statements waiting, for at
  most that admission wait. A chunked body or one declared over 4 MiB that
  is longer than 1 MiB is refused the same way, as before.

**Cypher and schema**

- A write that would store a node property value nested more than 32
  levels of lists or maps deep is refused with 400 `eval_error` before
  anything is staged, whether the value is a literal, a parameter or
  computed (`reduce`, a comprehension, `collect`, `SET`, `MERGE`). 3.7.0
  acknowledged such a node write and then failed every flush (33 levels
  and more) and, from about 62 levels, every read of the namespace, also
  after a restart. No switch: the node property pages of 3.7.0 and 3.8.0
  hold at most 32 levels. Relationship values keep every depth 3.7.0
  stored: up to 62 levels (58 for a second or later relationship of one
  type between the same two nodes). Only a deeper relationship value is
  refused, with the same 400; 3.7.0 acknowledged those and then failed
  every read and flush of the namespace (its decoder stops at 128 JSON
  levels, which is exactly where the two limits come from). Checked against
  `namidb/namidb-server:3.7.0` in local Docker: relationship values of 33,
  60, 61 and 62 levels (58 for a second relationship) wrote, read,
  flushed, compacted and read back after a restart; at 63 levels (59)
  every read and flush failed. A record that 3.7.0 wrote past these
  depths is readable, updatable, deletable and flushed again (see
  **Fixed**). How deep 3.7.0 itself went (`namidb/namidb-server:3.7.0`,
  one value built with `reduce` per fresh 2-core container on a build
  machine): it acknowledged a list nested 44,765 levels and a map nested
  41,194 levels, on a node and on a relationship alike, and aborted the
  whole process (stack overflow) on its own write of a list 44,843 levels
  or a map 41,289 levels deep; such a write was never acknowledged and
  left nothing in the WAL. The values it acknowledged at 64 levels and
  more, it could not read back or flush itself.
- A node write that would give a namespace more distinct node property
  names than its property pages hold (65,536,
  `NAMIDB_NODE_PROPERTY_MAX_PROPERTIES`, or 16 MiB of names,
  `NAMIDB_NODE_PROPERTY_MAX_CATALOG_BYTES`), or a property name that is
  empty or longer than 1,024 bytes, is refused with 400 `eval_error`
  naming the limit, before anything is staged: `CREATE`, `SET`, `SET +=`,
  `MERGE`, `UNWIND` batches and Parquet loads, over HTTP and Bolt. 3.7.0
  acknowledged such a write and then failed every flush and compaction of
  the namespace. The names are counted as nodes are written (one lookup
  per property, nothing read from the store). A name no node holds any
  more is freed at the next flush when only unflushed writes held it, or
  at the next compaction when it was already flushed, without a restart
  (the refusal says so; near the limit each flush and compaction recounts
  the names the stored rows hold). A namespace that 3.7.0 already took
  past the limit opens, reads, says so in `/v0/health` (`stored_values`)
  and flushes (see **Fixed**); new names are refused there until the
  extra properties (or the nodes holding them) are removed and a
  compaction has run.
- A node write holding a property value the property pages cannot store
  is refused with 400 `eval_error` naming the limit and its setting,
  before anything is staged: a Map key longer than 1,024 bytes
  (`NAMIDB_NODE_PROPERTY_MAX_NAME_BYTES`), a value of more than 1,000,000
  elements (`NAMIDB_NODE_PROPERTY_MAX_VALUE_ELEMENTS`), or a value whose
  encoded form exceeds 64 MiB (`NAMIDB_NODE_PROPERTY_MAX_VALUE_BYTES`).
  3.7.0 acknowledged such a write (a map parameter or literal with a
  1,025-byte key, `range(1, 1000001)`, a list of 900,000 80-character
  strings), then failed every flush of the namespace. The check is the
  measure the flush runs, stopped at the first limit crossed. A store
  3.7.0 left in that state opens, reads and flushes on 3.8.0 (see
  **Fixed**).
- A list or map literal that would nest more than 32,768 levels (built
  level by level at run time, such as `reduce(acc = [], i IN range(1, n) |
  [acc])`) is refused with 400 `eval_error`. 3.7.0 aborted the whole
  process on such values from 16,384 levels over Bolt and 32,768 over
  HTTP, so no answer 3.7.0 gave is refused.
- Sibling `COUNT { … }` and `COLLECT { … }` subqueries of one expression
  count their bodies once against the statement depth limit (each body is
  a branch of the plan), so 1,350 sibling `COLLECT` bodies, which 3.7.0
  answered, parse again (an earlier 3.8 build refused them from 1,024).

- `CREATE FULLTEXT INDEX` / `CREATE VECTOR INDEX` first flushes the
  memtable (up to `NAMIDB_INDEX_DDL_FLUSH_MAX_BYTES`, 128 MiB, without
  holding the writer), so it takes seconds instead of milliseconds and the
  base build starts at once (`NAMIDB_INDEX_DDL_FLUSH_FIRST=0` restores the
  3.7 behaviour).
- `SHOW INDEXES` has three more columns after `migrationPercent`:
  `analyzer`, `analyzerState`, `options` (HTTP, Bolt, CLI, Python). No
  switch.
- A `CALL` subquery may not `RETURN` a column named like an outer variable:
  refused with `DoubleBinding` (3.7.0 silently replaced the outer value).
- Writing `CALL` subqueries follow openCypher: a unit subquery (no
  `RETURN`) keeps each outer row once and exposes none of its variables, a
  body that imports nothing runs once per incoming row (3.7.0: once per
  statement), and a `CREATE` / `MERGE` / `FOREACH` after a writing `CALL`
  runs (3.7.0 answered success and wrote nothing). A correlated writing
  body that reads first, or `RETURN`s, runs instead of failing. No switch.
- `DISTINCT` over an undirected variable-length hop of three or more hops
  returns the seed when it lies on a closed trail, and a seed reached back
  through a parallel relationship (3.7.0 omitted it). No switch.
- `ORDER BY` a projected expression after an aggregation now works; a
  function named `__keep_on_error` is refused. No switch (3.7.0 answered
  the first with an error; the name is reserved).
- New 400 refusals around the new syntax (`OPTIONAL CALL` without `YIELD`
  or with a writing body, a `CALL` with hoisted arguments but no `YIELD`,
  a `CREATE` / `MERGE` value that reads a variable the same clause
  introduces) and reworded parse and evaluation errors. No switch: a client
  that matches error text should match `code` instead.
- A node a late-bound plan proved but cannot read inside its snapshot
  fails the statement (`late binding: node ... was proven but cannot be
  read`) instead of returning a stub (`NAMIDB_LATE_BIND=0` restores the
  3.7 route).
- A statement deeper than 4,096 plan levels, or whose patterns have more
  than 2,048 relationship steps, gets 400 `parse_error` (Bolt
  `Neo.ClientError.Statement.SyntaxError`, code E012, "statement is too
  deep") before it is planned. Levels are clauses, `WHERE`, `ORDER BY`,
  `SKIP`, `LIMIT`, aggregating projections, `UNION` parts, subquery
  expressions, pattern parts, relationship steps after a pattern's first,
  labels after a node's first and property-map entries after the first of
  a matched node or relationship; the patterns a `CREATE` or `MERGE`
  writes do not count. 3.7.0 answered no statement above about 2,700
  levels or 2,048 steps: past about 1,350 chained clauses it aborted the
  whole process (see **Fixed**). No switch.

**Search**

- Full-text: two new opt-in limits, both off by default (`0`), so every
  search 3.7.0 answered is still answered: with
  `NAMIDB_SEARCH_TEXT_MAX_TERMS` set, a search above that many distinct
  terms, and with `NAMIDB_SEARCH_TEXT_MAX_WALK_BYTES` set, one that would
  walk more than that many bytes of one segment's postings, fails before
  any posting is read with 422 `query_too_expensive`. (The 3.8.0 release
  candidates set them to 1024 terms and 1 GiB and refused searches 3.7.0
  answered, for example one of 1,100 distinct terms.) A query whose term
  statistics do not fit the search workspace runs the exact flat scan of
  the whole label, as in 3.7.
  MaxScore takes up to `NAMIDB_TEXT_MAXSCORE_MAX_TERMS` (256; 3.7: 64)
  terms. Hits and scores are unchanged.
- Vector, with RaBitQ codes: by default the probe width and the first exact
  re-rank wave are 3.7's for every `k`. The faster, less accurate setting
  of earlier 3.8 builds is opt-in: `NAMIDB_VECTOR_PROBE_FLOOR_ROWS=fast
  NAMIDB_VECTOR_RERANK_FIRST=half` (on the Cohere 200k x 768 set through the
  server, over one index, recall@10 at `k = 10` 0.970 against 0.983 for
  the default and 3.7.0, for 9-23 % more queries per second). Over
  an index 3.7.0 built, the default returns 3.7.0's answers (the same rows
  in the same order, 1,000 queries at each `k` from 1 to 100). Over its own
  index 3.8.0 can answer differently, because 3.8 rebuilds the base at
  other row counts while rows arrive: over seven loads of that set by each
  version, mean recall@k of 3.8.0 was within 0.0016 of 3.7.0's at every
  `k`, while single loads of either version varied by up to 0.009 at
  `k = 1`. An `ef` below 64 probes 3.7's floor, as `ef` 64 does (3.7
  behaviour); narrowing the probe in proportion to `ef` is the opt-in
  `NAMIDB_VECTOR_EF_NARROWS_PROBE=1` (with it, over the index 3.7.0 built,
  recall@10 at `k = 10` was 0.885 at `ef` 16 and 0.950 at `ef` 32,
  against 0.984). `NAMIDB_VECTOR_FASTSCAN=0` restores the 3.7 probe scan; it
  returned the same answers as FastScan (1,000 queries at each `k`).
- Vector, under sustained writes: a rebuild of a vector base is due at
  25 % of the base (`NAMIDB_SEARCH_LSM_VECTOR_BASE_GROWTH_PERCENT=0`
  restores 3.7's 32,768-row rule), within a flat-tail cap derived from what
  the resident tail caches hold at the index's dimension: 32,768 rows (3.7's
  bound) at 768 and 1,024 dimensions with the default caches, 64,198 at 384
  and 131,072 at 128 and below. `NAMIDB_SEARCH_LSM_VECTOR_BASE_MAX_DELTA_ROWS`
  sets the cap directly; a tail larger than the caches is re-scored from
  pages on every query (at 768 dimensions about 0.3 s per query at 65,536
  rows and 0.75 s at 131,072, against 23 ms at 32,768), so raise
  `NAMIDB_VECTOR_CODE_CACHE_BYTES` and `NAMIDB_VECTOR_DELTA_EXACT_CACHE_BYTES`
  with it (raising them also raises the derived cap). The derived cap is
  set per index while the two caches are shared by every vector index of
  the engine, so it assumes one busy vector index per engine: two busy
  384-dimension indexes can together outgrow the caches (still faster than
  3.7.0 in every pair measured). See **Sustained ingest keeps the L0 merge
  going** under **Changed**.
- Vector, on a small engine: the RAM tier of the range cache picks its
  eviction policy by the kind of store and its size when it opens
  (`NAMIDB_RANGE_CACHE_EVICTION=auto`, the default). In front of an object
  store (`s3://`, `gs://`, `az://`) it is S3-FIFO at every size; in front
  of a local store (`file://`, `memory://`) S3-FIFO from 256 MiB and LRU
  (3.7's policy) below. With S3-FIFO at every size, a 1 GiB engine
  (`NAMIDB_MEMORY_MAX_BYTES` 858,993,459, `NAMIDB_CACHE_MAX_BYTES`
  256 MiB, a RAM tier of about 39-54 MiB) answered `k = 100` vector
  searches at 16 and 64 connections with up to 7-16 % fewer queries per
  second than 3.7.0 and left a third of its cores idle. In a tier that
  small most lookups miss, each miss inserts a page that evicts another
  under its shard's write lock, and S3-FIFO's eviction can walk past many
  pages read since its last pass before it drops one. Under this load the
  server threads waited mostly on those shard locks: about 2,300 context
  switches a statement with S3-FIFO, about 1,450 with LRU. With LRU at
  that size (Cohere 200k x 768 over the index 3.7.0 built, server on 12
  cores, 20 s per point, two interleaved runs a side), `k = 100` at 64
  connections answered 465.4-474.5 q/s against 392.0-400.0 for 3.7.0
  (349.5-349.8 with S3-FIFO), at 16 connections 512.8-516.7 against
  402.9-403.8 (390.0-395.6), at one connection 98.7-105.8 against 66.8-69.8
  (105.7-111.1), and `k = 10` at 64 connections 2,314.6-2,346.0 against
  1,568.0-1,575.8 (1,942.5-1,962.1). The answers are the same (ids and
  order of 1,000 queries at `k` = 1, 10, 32 and 100, with `ef: 64` and
  without `ef`), and memory peaks stay at 0.86-1.0 GB, no errors. LRU
  was also the faster below 256 MiB on larger engines (one run each,
  `k = 100` at 16 / 64 connections): a 2 GiB engine (512 MiB cache
  maximum, a 78 MiB tier) 713.3 / 716.1 q/s against 596.8 / 562.2 with
  S3-FIFO and 499.8 / 497.1 for 3.7.0, a 4 GiB engine (1 GiB, 155 MiB)
  1,057.9 / 1,008.5 against 978.7 / 926.2 and 597.1 / 599.9 (`k = 10` at
  64 connections there: 4,881.6 against 5,008.5 with S3-FIFO and 1,844.1
  for 3.7.0). A tier of 256 MiB or more keeps S3-FIFO, which is faster
  there: with a 2 GiB cache maximum (an 8 GiB engine, a 311 MiB tier)
  `k = 100` answered 2,156.8 / 2,263.5 q/s at 16 / 64 connections
  against 2,059.8 / 2,138.9 with LRU and 770.3 / 790.3 for 3.7.0.
  `NAMIDB_RANGE_CACHE_EVICTION=s3fifo` or `lru` sets one policy for every
  size. The trade at a small tier depends on the store: behind an object
  store with 20 ms latency (Cohere 40k, a 1 GiB engine on 3 cores, two
  interleaved runs) S3-FIFO answered `k = 100` 5-12 % faster than LRU at
  1, 4 and 16 connections and issued 11-18 % fewer object-store reads per
  statement (hit ratio 0.87 against 0.84 at one connection); both answered
  far faster than 3.7.0. That is why `auto` keeps S3-FIFO in front of an
  object store, where every miss is a request with the store's latency,
  and picks LRU only for a small tier in front of a local store, where a
  miss is cheap and the shard lock is what limits (the server records the
  kind of store from `--store` before the cache opens; an embedding, from
  the first database it opens; a store of unknown kind is treated as
  local). 64 connections behind latency were not measured. With a local
  store and an NVMe tier, `auto` chooses from the RAM tier
  as it is when the cache opens, before the persistent index reservation
  (`used`) gives room back, so a large device can leave a tier under
  256 MiB at open and LRU for good; set the policy there. At the 1 GiB size 3.8 reports about 1.9 times 3.7's
  `namidb_object_store_reads_total{path="range"}` per statement only
  because it also counts the coalesced fine-page runs of a re-rank (about
  280 a statement here), which 3.7 left out (see the metrics item below);
  counted the same way, 3.8 issues fewer.
- A search no longer waits for its read-ahead
  (`NAMIDB_SEARCH_READAHEAD_WAIT=1` restores the wait); a query whose full
  read-ahead exceeds the pool now runs trimmed instead of failing.
- Filtered vector searches answer from member sets built once in the
  background (`NAMIDB_FILTER_MEMBERSHIP_BACKGROUND=0`,
  `NAMIDB_VECTOR_NATIVE_SKIP_MEMBERSHIP=0` restore 3.7).

**Readiness, caches and operations**

- Every `/v0/health` body has a `warm` object, and `?ready=warm` answers
  503 `warming` until the namespace's warm-up is done (the plain probe is
  unchanged). The open-time warm-up also seeds label counts
  (`NAMIDB_WARM_COUNT_SEED_MAX_ROWS=0` turns it off) and builds vector
  filter partitions (`NAMIDB_WARM_FILTER_SETS=0`): new background reads at
  open, each bounded.
- The cache tiers inside `NAMIDB_CACHE_MAX_BYTES` lend unused room
  (`NAMIDB_CACHE_ELASTIC=off` restores the fixed 3.7 shares), unused cache
  entries age out after `NAMIDB_CACHE_IDLE_SECS` (900; `0` off), and the
  memory guard sheds part of the caches before it clears them all
  (`NAMIDB_CACHE_RECLAIM_SHED=0`). In a replica process the followers'
  node views share one node-view share inside the maximum (3.7 gave each
  follower a share of its own outside it; no switch). The range-page
  request is the larger of 1.5 GiB and a quarter of the maximum, evicted
  over 64 shards with S3-FIFO, except a tier under 256 MiB in front of a
  local store, which keeps LRU (`NAMIDB_RANGE_CACHE_EVICTION=lru`,
  `NAMIDB_RANGE_CACHE_SHARDS=8` restore 3.7 at every size).
- Metrics whose meaning changed: `namidb_range_cache_lookups_total{outcome="disk_hit"}`
  includes small reads served from a device span;
  `namidb_range_cache_remote_fetches_total` counts one per object-store
  read (each span GET of a small read across extents);
  `namidb_object_store_reads_total{path="range"}` includes coalesced
  fine-page runs; candidates the label sidecars drop are counted as
  `namidb_equality_confirmations_total{outcome="label_filtered"}`, no longer
  `other_label`; `namidb_store_request_seconds{class="write"}` excludes the
  write limiter's wait; node views weigh about half of what 3.7 reported
  (`node_views` tier, `NodeView::estimated_bytes`); the capacities of the
  `range_pages`, `text_blocks`, `node_views` and `adjacency` tiers move at
  runtime; a replica's `replica_node_views` tier is `budget="cache_max"`.
  Many metrics are new (see Added).
- Start-up refuses a malformed `NAMIDB_SEARCH_LSM_*` value (3.7 failed every
  compaction pass instead), an invalid `NAMIDB_COMMIT_ACK` and an invalid
  `NAMIDB_MEMORY_GUARD_BASIS`.
- Very short storage-free statements run on the connection's worker once
  they have shown they are short (`NAMIDB_HTTP_INLINE_READ_US=0` turns
  inline reads off).
- A single-tenant graceful shutdown waits up to 3 s for the writer to
  settle. No switch.
- The NVMe tier stores small reads as extents: the warm spans a 3.7 device
  holds age out (one re-fetch after the upgrade;
  `NAMIDB_NVME_CACHE_SMALL_ENTRY_EXTENTS=off` keeps the 3.7 spans).

**Storage**

- `/v0/version` reports `build_newest_storage_format` 5 and a
  `build_commit_ack` field. Only `NAMIDB_COMMIT_ACK=body` (opt-in) writes
  storage format 5, which 3.7.0 refuses; with the default `pointer`,
  nothing 3.8.0 writes needs a format newer than 3.7.0's.
- Opt-in key-range merges may leave several disjoint node or relationship
  SSTs in one level; 3.7.0 reads them and merges them back.
- A pending `ALTER FULLTEXT INDEX` analyzer change is a new optional
  manifest field; 3.7.0 ignores it and drops it when it rewrites the
  manifest, which only cancels the pending change.

### Upgrade and rollback

- **Back up every database before the upgrade**, as for every release.
- **Upgrade.** 3.8.0 opens a 3.7.0 database (storage format 4 or earlier)
  as it is: no conversion, no migration step. It keeps the storage format
  the database has.
- **Rollback to 3.7.0 (default `pointer` commit acknowledgement).** Stop
  every 3.8.0 process and start the 3.7.0 image on the same store. 3.7.0
  opens, reads and writes what 3.8.0 wrote, and 3.8.0 reads it again
  afterwards (checked by the release smoke test in both directions).
  Settings 3.7.0 does not know are ignored by it.
- **Rollback after `NAMIDB_COMMIT_ACK=body`.** Stop every server, then run
  `namidb-server --store <uri> [--multi-tenant] --prepare-rollback` with the
  servers' own `--store` (and `--multi-tenant` exactly when they used it)
  in `pointer` mode. It exits 0 only when 3.7.0 can open every namespace
  (2: a namespace still needs format 5 or failed; 3: no namespace found;
  1: an error before any namespace was checked). See
  `docs/commit-ack.md`.

### Added

- **Statement cache and planning memory in `/v0/metrics`.**
  `namidb_statement_cache_bytes` and `namidb_statement_cache_budget_bytes`
  (the parse and plan caches of every namespace and their budget,
  `NAMIDB_STATEMENT_CACHE_MAX_BYTES`), `namidb_statement_cache_not_kept_total`,
  `namidb_statement_cache_clears_total`, `namidb_plan_analyses_forgotten_total`,
  `namidb_planning_reserved_bytes`,
  `namidb_planning_capacity_bytes`,
  `namidb_planning_refusals_total{reason="busy|too_large"}` and
  `namidb_memory_idle_admissions_total`. See `docs/memory-guard.md`.
- **Where a write's time goes.** `/v0/metrics` gains
  `namidb_write_phase_seconds{protocol,phase}` (phases `resolve`: endpoint
  and unique-key lookups, `execute`: the plan on a fork, `fork_apply`:
  applying a fork's write set to the writer, `stage`: running the plan on the
  writer, `commit_wait`: waiting for the statement's durable commit),
  `namidb_commit_io_seconds{part=wal_put|body_put|pointer_cas}`,
  `namidb_writer_lock_hold_seconds{purpose}` (statements, flushes, the
  compaction basis and install), `namidb_compaction_bucket_seconds{kind,step}`,
  `namidb_store_request_seconds{class,size}` (every object-store request,
  GETs until their body is read, by `small` <= 64 KiB, `medium` <= 1 MiB,
  `large`, `unsized`), `namidb_search_build_start_delay_seconds` (from a
  `CREATE FULLTEXT/VECTOR INDEX` to the start of its first base build) and
  `namidb_equality_confirmations_total{outcome=candidates|confirmed|other_label|other_value}`.
  Phases nest: `resolve` is part of `execute` or `stage`. The slow-query
  warning carries the statement's phases and its count of dependent search
  rounds; `RUST_LOG=namidb::write_timing=debug` logs every write statement's
  phases.
- **Search stage timings.** `RUST_LOG=namidb::search_timing=debug` logs one
  `search stage` event per BM25 stage (`open_generation`, `shadowed`,
  `expand`, `df_stats`, `member_masks`, `segment_search`, `reconcile`,
  `score`, `hydrate`) with its elapsed time, object-store reads and bytes, and
  the `first_round` / `maxscore_batch` posting rounds now carry `fetch_ms`.
- **Compaction and index-build logs.** Every merged compaction bucket logs one
  INFO line (`compaction bucket merged`: kind, scope, tiered or leveled,
  inputs, input and output bytes, GET / merge / search rebuild / PUT ms), and
  a full-text or vector base build logs each phase (gate wait, scan, finish,
  upload and install) with fetch and checkpoint time and the wait since the
  index's DDL.
- **Readiness that means "normal latency".** `/v0/health` (single- and
  multi-tenant, primaries and replicas) carries a `warm` object: the
  open-time warm-up's state (`off`, `warming`, `warm`, `failed`,
  `timed_out`), each phase with its state, time, bytes and items, the time
  to ready, and the shared builds running. `/v0/health?ready=warm` (and
  `/<namespace>/v0/health?ready=warm`) answers 503 `warming` with
  `Retry-After` until the read metadata, the vector codes and full-text
  metadata (within their range-cache budgets, as before), the label count
  seeds and the filter-set partitions of the vector-index filter properties
  (`filter_sets`, at most `NAMIDB_WARM_FILTER_SETS_MAX_WAIT`, 20 s) are done,
  at most `NAMIDB_READY_MAX_WAIT` (60 s) after the open; a
  failed phase does not hold it. The plain `/v0/health` answers as before.
  Labels whose count the manifest cannot answer are now seeded during the
  warm-up, smallest first, bounded by `NAMIDB_WARM_COUNT_SEED_MAX_ROWS`
  (50,000,000), `NAMIDB_WARM_COUNT_SEED_MAX_BYTES` (8 GiB) and
  `NAMIDB_WARM_COUNT_SEED_MAX_WAIT` (20 s); a read replica, which has no
  background seeds, reconciles its counts once instead
  (`NAMIDB_WARM_COUNT_RECONCILE_MAX_ROWS`, 5,000,000 node rows), under a
  memory account of its own (`NAMIDB_WARM_COUNT_RECONCILE_MAX_BYTES`, a
  sixteenth of the memory ceiling; it stops, installing nothing, past it or
  under memory pressure). Measured on
  a 200,000-passage namespace over a store with 25 ms latency: ready=warm
  after 3.9 s (plain health 0.3 s); the first vector search after it took
  136 ms against 112 ms for a new one on the warm engine (276 ms when routed
  at plain health), and the first label count over overlapping node SSTs
  0.5 ms (621 ms; 0.6 ms against 279 ms on a replica). See
  `docs/readiness.md`.

- **Memory guard metrics.** `namidb_memory_guard_basis{basis}`,
  `namidb_memory_in_use_bytes`, `namidb_memory_allocator_retained_bytes`
  (RSS minus in use), `namidb_memory_live_heap_bytes`,
  `namidb_memory_in_use_baseline_bytes`,
  `namidb_memory_guard_refusals_total{stage=admission|running,basis=in_use|rss|rss_backstop}`,
  `namidb_memory_purges_total{trigger=reclaim|probe|idle|retained}`,
  `namidb_memory_purge_thread_collects_total` and
  `namidb_memory_purge_sweep_tasks_total`. New settings:
  `NAMIDB_MEMORY_GUARD_BASIS`, `NAMIDB_MEMORY_SMALL_PLAN`,
  `NAMIDB_MEMORY_PURGE_IDLE_MS`, `NAMIDB_MEMORY_PURGE_RETAINED_PERCENT`,
  `NAMIDB_ALLOCATOR_PROMPT_IN_USE_PERCENT`,
  `NAMIDB_RUNTIME_THREAD_KEEP_ALIVE_MS`. See `docs/memory-guard.md`.

- **One-round-trip commit, opt-in.** `NAMIDB_COMMIT_ACK=body`
  acknowledges a write once its WAL segment and manifest body have landed,
  which is one object-store round trip instead of two. The manifest pointer
  is created right after, and the next commit's first round waits for it
  alongside its own PUTs. The body create decides who owns the version, so a
  writer that dies between the acknowledgement and its pointer loses nothing:
  the next claim's stall repair publishes exactly that pointer. At most one
  pointer is owed, and every pointer create settles it first, so the pointer
  family stays contiguous. An owed pointer is retried (8 attempts, 50 ms
  doubling to 2 s) and never resolved by deleting the body. If it cannot
  land, the session is poisoned, the next write answers
  `commit_outcome_unknown`, and the reopen publishes the pointer.
  - Multi-tenant eviction and a single-tenant shutdown (after the HTTP and
    Bolt drains, for at most 3 s) wait for the owed pointer, so other
    processes see the last acknowledged commit without waiting for the next
    claim.
  - The default stays `pointer`, the 3.7 commit. Any other value stops the
    start-up.
  - `/v0/version` has a new field, `build_commit_ack`.
  - New metrics: `namidb_commit_ack_mode{mode}`,
    `namidb_commit_body_acks_total`,
    `namidb_commit_owed_pointers_total{outcome=published|published_by_peer|failed}`,
    `namidb_commit_owed_pointer_retries_total`,
    `namidb_commit_owed_pointer_waits_total` and
    `namidb_commit_owed_pointer_wait_seconds_total`.

  Measured against an S3-compatible store with 30 ms added latency (50-60 ms
  per request), group commit at 5 ms, 30 s closed loops, two rounds each.
  Throughput before this change (the `pointer` commit), then with `body`:

  | load | before | `body` |
  |---|---|---|
  | one connection, CREATE | 9.5 st/s (p50 105 ms) | 16.1 st/s (p50 61 ms) |
  | MERGE update, one connection | 4.3 st/s (p50 238 ms) | 5.4 st/s (p50 182 ms) |
  | CREATE, 16 connections | 152 st/s | 256 st/s |
  | CREATE, 64 connections | 578 st/s | 960 st/s |
  | 500-node UNWIND, 4 connections | 29.6 st/s | 43.3 st/s |

  The commit wait fell from about 106 ms to about 62 ms. The MERGE update's
  p50 is mostly its read: the 3.8 target of under 100 ms is not reached with
  a store 30 ms away. With the store 10 ms away it was 79 ms against 104 ms,
  but that is a single round, because the second round was disturbed by other
  load on the host.

  A kill -9 test killed the engine 45 times during 8-connection writes in
  `body` mode, then reopened it, in `body` mode and in `pointer` mode. Not
  one of 24,224 acknowledged writes was lost, and no unwritten row appeared.
  Not yet run: a long soak or a real cloud object store. See
  `docs/commit-ack.md`.
- **Warm-up state on `/v0/metrics`.**
  `namidb_warm_namespaces{state}`, `namidb_warm_ready_namespaces`,
  `namidb_warm_ready_seconds_max`, `namidb_warm_warming_seconds_max` and
  `namidb_warm_background_namespaces` report the open namespaces' warm-up
  with no namespace label. See `docs/readiness.md`.

- **`OPTIONAL CALL`.** `OPTIONAL CALL proc(...) YIELD ...` and
  `OPTIONAL CALL { ... }` / `OPTIONAL CALL (x) { ... }` / `OPTIONAL CALL (*)
  { ... }` (Neo4j 5.24): an input row the call answers with no row is kept
  once with the call's columns NULL, so it no longer has to be emulated
  with `OPTIONAL MATCH` or `UNION`. The `YIELD ... WHERE` of an optional
  procedure call is part of the optional call (a row whose records it all
  rejects is kept with NULLs, as with `OPTIONAL MATCH ... WHERE`). Rows with
  equal procedure arguments share one invocation, and constant arguments
  run the procedure once per statement. A body that aggregates answers 0,
  not NULL, as in Neo4j. Refused with 400: an optional body that writes, an
  optional body without `RETURN`, `OPTIONAL CALL { } IN TRANSACTIONS`, an
  `OPTIONAL CALL` without `YIELD`. The parse error for `OPTIONAL` followed
  by anything else now reads "expected `MATCH` or `CALL` after `OPTIONAL`".
- **`CALL (*) { ... }`.** The Neo4j 5 scope clause that makes the whole
  outer scope visible to the subquery (3.7 answered 400). Only the outer
  variables the body names are imported, so a large list in scope that the
  body never reads is not copied for every row, and internal names never
  leak in. A `RETURN` column named like an outer variable is refused, as in
  Neo4j. Works with `IN TRANSACTIONS` too.
- **Pattern comprehensions and `COUNT` / `COLLECT` / `EXISTS` subqueries in
  the remaining clause positions:** procedure arguments
  (`CALL search.bm25({query: head([(d)-[:T]->(x) | x.title])}) YIELD ...`),
  `CREATE` and `MERGE` property maps, `MERGE ... ON CREATE / ON MATCH SET`,
  inline `MATCH` property maps (`MATCH (a {n: size([(l)-->(x) | x])})`) and
  `FOREACH` lists. These answered 400 "pattern comprehensions are only
  supported as top-level projection items" before. In `CREATE` and `MERGE`
  the value is computed before the clause writes and may read only
  variables bound before it (a value that reads one the clause introduces
  is refused with a message that says so). The one position left (a
  `reduce()` body, a `FOREACH` body, a `DELETE` target) is named in the
  error. See `docs/architecture/correlated-subqueries.md`.
- Metrics for the correlated-subquery routes (they were not exported):
  `namidb_apply_join_total{event="rows"|"build_evaluations"|"probe_evaluations"}`,
  `namidb_subquery_memo_total{event="hits"|"stores"|"end_sets"|"end_skips"|"batched_rows"}`,
  `namidb_id_chain_total{event="walked"|"reused"|"semi_rows"|"optional_rows"|"tail_rows"|"declined"}`
  and `namidb_apply_subplan_runs_total{path="concurrent"|"serial",outcome="run"|"reused"}`.
  See `docs/architecture/correlated-subqueries.md`.
- **`SHOW INDEXES` reports each full-text index's analyzer.** Three
  columns are appended after `migrationPercent` (positional clients keep
  working): `analyzer` (`exact`, `folded`, `spanish` or `english` for a
  `FULLTEXT` index, null otherwise), `analyzerState` (`CHOSEN`; `LEGACY` for
  an index created before 3.5.2 with no analyzer chosen, which serves
  `exact` until the background migration to `folded`; `PENDING` while an
  `ALTER` waits for its rebuild; and, on the server that runs the
  migration, `MIGRATING`, `MIGRATION_FAILED` after five failed attempts, or
  `MIGRATION_OFF` under `NAMIDB_TEXT_REANALYSIS=0`), and `options` in
  Neo4j's shape (`{indexProvider, indexConfig}` with
  `fulltext.analyzer` / `fulltext.stopwords` / `fulltext.stopword_gaps`,
  `vector.dimensions` / `vector.similarity_function`, or `{}` for a range
  index). Neo4j lists `options` only under `YIELD *`; here it is a default
  column. Before, an index created before 3.5.2 could not be told from one
  created with `analyzer: 'exact'`, and a migration that had stopped was
  invisible.
- **`ALTER FULLTEXT INDEX <name> SET OPTIONS {analyzer: ..., stopwords: ...}`**
  changes a full-text index's analyzer without dropping it. The
  options take the keys and spellings of `CREATE FULLTEXT INDEX` (including
  `indexConfig: {`fulltext.analyzer`: ...}`); a key left out keeps its
  current value. An index that serves natively keeps serving with its old
  analyzer while a background rebuild (the legacy migration's machinery,
  one at a time per process, under the index-build memory budget) builds it
  with the new one, and switches in one commit together with a catch-up of
  the writes made meanwhile: there is no window of flat-scan answers, unlike
  `DROP` + `CREATE`. An index that does not serve natively yet switches at
  once and its build starts over. Asking for the analyzer it already uses
  changes nothing, or cancels a pending change; `analyzer: 'exact'` on a
  pre-3.5.2 index records the choice and stops its migration (metadata
  only). The requested analyzer is stored in the manifest as the new
  optional `pending_analyzer` field of the full-text descriptor, so a
  restart resumes the rebuild (from its durable checkpoint when it wrote
  one). Releases before 3.8 ignore the field and drop it when they rewrite
  the manifest, which only cancels the pending change; no storage format
  change. A language analyzer raises the namespace's storage format when
  the index starts using it (at the switch), never while it is pending.
  Refused with 400: an unknown index (the `DROP INDEX` error), an unknown
  option or analyzer, `stopwords` without a language analyzer, and a
  change of analyzer while `NAMIDB_TEXT_REANALYSIS=0` keeps the rebuild
  from running. Also over Bolt and in the embedded Python client (which
  rebuilds before the call returns). New metric
  `namidb_text_reanalysis_total{outcome="started"|"done"|"failed"|"gave_up"}`
  covers both the legacy migration and ALTER rebuilds.
- Metrics `namidb_rel_prefilter_edges_total{outcome="kept"|"dropped"}`
  (relationships decided on the adjacency read) and
  `namidb_rel_projection_expands_total` (expansions that read their
  relationships projected).
- Metrics `namidb_endpoint_distinct_total{route="bfs"|"bfs_filtered"|"chain_bfs"|"chain_exact2"}`
  (statements whose `DISTINCT` over a variable-length hop walked each
  endpoint once) and `namidb_pushdown_computed_copies_total` (tolerant
  copies of filters on computed aliases planned).
- Metrics `namidb_batched_list_total{event="rows"|"windows"|"fallback"}`
  (rows answered by the batched list comprehension, its batched runs,
  windows handed back to the row-by-row loop) and
  `namidb_id_chain_late_proof_total` (id-only chain walks with the late
  proof).
- Metric `namidb_late_bind_total{event="hydrations"|"nodes"|"rows"|"pruned"|"fallbacks"}`
  (late-binding hydrations run, distinct nodes they read, rows they
  rewrote, rows a top-k left out before hydrating, top-ks that went back to
  their 3.7 routes).

- Metric `namidb_statement_overhead_seconds{phase="intake"|"parse"|"params"|"plan"|"admit"|"hop"|"exec"|"body"}`:
  a histogram (5 us to 1 s buckets) of where every HTTP read's time
  goes, from its arrival to its response bytes: the body read and JSON
  decoding, parsing, parameter conversion, planning (with the catalog, the
  caches and the authorization hook), the read admission (waits included),
  the move to its own thread and back (0 when it runs on the connection's
  worker), the executor, and the response.
  `NAMIDB_STATEMENT_OVERHEAD_METRICS=0` stops recording (recording measured
  within noise of off). Counter `namidb_http_trivial_inline_reads_total`:
  storage-free statements that ran on the connection's worker (also
  counted in `namidb_http_inline_reads_total`).
- `namidb-bench http-load --scenario fixed-cost`: `RETURN 1`, the same
  with a `--dim`-float list parameter, and a point read of a `Doc` by id
  (`--setup` loads `--count` of them), `--queries` times each at
  `--concurrency` connections; prints statements/s, p50 and p99 and, from a
  3.8 server, the mean of each `namidb_statement_overhead_seconds` phase.

- Gauge `namidb_node_view_cache_entries`: node views and cached
  absences the shared node-view cache keeps, so
  `namidb_cache_tier_resident_bytes{tier="node_views"}` can be read per
  entry.

### Changed

- **A malformed `NAMIDB_SEARCH_LSM_*` value stops the start-up, naming the
  variable**. In 3.7 the value failed every compaction
  pass instead, so the Nodes and edge merges stopped too, L0 grew and writes
  eventually stalled for good. An unknown `NAMIDB_SEARCH_LSM_*` name is
  warned about. If a value still fails to parse at run time, a full
  compaction pass now merges the node and edge buckets and skips only the
  search consolidations (logged as an error).
- **Per-object read cap is a setting.** `NAMIDB_STORE_OBJECT_RANGE_READS`
  (default 16, as before) bounds the concurrent page-range and coalesced
  span GETs of one SST object, `NAMIDB_STORE_OBJECT_SMALL_READS` (default
  128, as before) its block reads (point-index probes, record confirms), and
  `namidb_store_object_cap_waits_total{cap}`
  / `namidb_store_object_cap_wait_seconds_total{cap}` count the reads that
  waited for it. The read limiter defaults are unchanged: on 2 CPUs with a
  30 ms store, a cold 121-term BM25 query never waited for one of the 64
  read permits, sixteen at once did not get faster with 256 permits or with
  64 per object (64 per object was slower), and the time went to about 240
  dependent posting rounds instead.
- Object-store requests are now always routed through the limiter's wrapper,
  also when every limit is off, so they are timed; with the limits off it
  admits every request at once, as before.
- **Relationship endpoint lookups read less.** An equality lookup of
  one label (a write statement's `MATCH (a:Person {id: row.s})`, `MERGE`,
  correlated `MATCH`) no longer confirms the nodes of other labels that hold
  the same value by reading their records once that label's ids are in
  memory: the per-SST label sidecars drop them first
  (`NAMIDB_EQUALITY_LABEL_PREFILTER=0` turns this off). A lookup never waits
  for a label sidecar read to do so: an SST whose label ids are not in memory
  yet keeps its candidates and has the label loaded in the background, so
  the next lookups are filtered without any read. A lookup with a single
  candidate skips the filter and confirms that record, as 3.7 did: for the
  usual point lookup (the candidate carries the label) the filter could
  only cost time, about 3,000 instructions per lookup, 1% of a one-key
  read (counted on IS1 and IS4 of LDBC SF1).
  `NAMIDB_EQUALITY_LABEL_PREFILTER_PAGED=1` reads the sidecar before the
  confirm instead. Measured with a
  10 ms delay per GET on a cold store (a 400-pair
  batch over 40,000 nodes per label, RAM page cache on), reading it first
  cost 55 GETs / 22 dependent round trips against 15 / 15 without the
  prefilter, both when no candidate had another label and when every key
  had an other-label twin; the background load costs no round trip of the
  lookup (15 rounds either way) and the next batch is filtered from memory.
  The remaining candidates are confirmed in one batched read instead of 256
  at a time, one batch after the other (`NAMIDB_EQUALITY_CONFIRM_BATCH=256`
  gives the 3.7 behaviour). Without a RAM page cache
  (`NAMIDB_RAM_PAGE_CACHE_MAX_BYTES=0`) a dense batch of records is now
  read as coalesced block requests instead of one GET per record: the
  400-pair batch of 2,000 nodes per label took 776 GETs / 58 rounds in one
  batch and 70 / 22 in 256-id batches, and now takes 11 / 11 and 53 / 21. A
  lookup of 64 nodes or fewer probes the record
  locators of up to 32 SSTs at once instead of 8
  (`NAMIDB_BATCH_LOOKUP_SMALL_FAN_OUT`); the two endpoint `MATCH`es of
  `UNWIND $rows AS r MATCH (a:L {k: r.s}) MATCH (b:L {k: r.d}) CREATE ...`
  resolve both key lists in one batched lookup, String keys (UUID strings)
  as well as numeric ones (`NAMIDB_SIBLING_LOOKUP_MERGE=0` turns this off;
  a 400-pair batch on unique String keys went from 98 GETs / 40 rounds to
  66 / 31 with a 10 ms delay per GET); and a correlated batch
  lookup no longer reads the nodes it matched a second time
  (`NAMIDB_CORRELATED_SINGLE_HYDRATION=0` turns this off). Answers are
  unchanged. `/v0/metrics` gains the `label_filtered` outcome of
  `namidb_equality_confirmations_total` and
  `namidb_equality_label_prefilter_total{answer=resident|paged|skipped}`, and
  `RUST_LOG=namidb::store_get=trace` logs every object-store GET. Measured
  locally against an S3-compatible store with 30 ms added latency, 500-row
  relationship batches at 16 connections went from 1,750-2,008 to
  2,742-2,875 rows/s; at 4 connections, where that store's throughput was the
  limit, they did not change (about 900-1,100 rows/s before and after); a
  single `MERGE` update kept its p50 (274 ms before, 266 ms after).
  Against 3.7.0 with 100,000 Person and 300,000 Event nodes (an S3-compatible store 30 ms
  away, 500-row Person relationship batches, 3.8 defaults): with the RAM
  page cache, 16 statements right after a start took 14.1 s against 25.9 s
  (median of 5; every Person key also held by an Event) and 10.6 s against
  17.2 s (no shared keys), with 27% and 51% of the GETs, and 16
  connections went from 4,983 to 7,900 rows/s; with
  `NAMIDB_RAM_PAGE_CACHE_MAX_BYTES=0`, 4 connections went from 258 to
  1,667 rows/s and 16 connections from 1,267 to 7,042.
- **A new full-text or vector index starts building at once.**
  `CREATE FULLTEXT INDEX` / `CREATE VECTOR INDEX` first flushes the rows
  still in the memtable (up to `NAMIDB_INDEX_DDL_FLUSH_MAX_BYTES`, default
  128 MiB; `NAMIDB_INDEX_DDL_FLUSH_FIRST=0` turns this off), so the index's
  Building generation starts with the DDL instead of at the next flush, and
  its first base covers every row without a delta build. The flush builds
  and uploads its SSTs without holding the writer, as the background flush
  does, so writes go on while it runs; only its install and the catalog
  change hold the writer. One such flush build runs per namespace at a
  time: a DDL that finds the periodic flush building waits for it to
  install and then flushes what is left, instead of building the same rows
  a second time. A flush that another flush overtook is skipped and the
  index is created anyway. The DDL then
  requests compaction; when the compaction worker is busy (a Nodes merge
  after a bulk load can take minutes) the first base is built in a lane of
  its own beside it (`NAMIDB_SEARCH_FIRST_BUILD_LANE=0` turns the lane
  off). Only the first base of a Building generation goes to the lane; the
  two never build the same base. A lane base whose index a running Nodes
  merge saw as building installs after that merge, so the merge is not
  thrown away, and without write pressure a Nodes merge waits for a first
  base being built instead of starting beside it (a merge prepared before
  the DDL is still abandoned at its
  install and redone, as before when a DDL changed the catalog). The lane
  and the compaction worker it starts belong to the namespace: eviction
  stops them, and an evicted namespace's writer is never reopened. The DDL
  statement now takes as long as that flush.
- **Faster full-text base builds.** The base scan decides from the raw
  labels whether a row belongs to the index before decoding it, decodes a
  member without re-encoding its properties, tokenizes each member once
  instead of three times, and fetches up to
  `NAMIDB_SEARCH_BASE_FETCH_CONCURRENCY` (default 8, at most 1 GiB in
  flight) Nodes SST bodies at once instead of one after the other. The
  external FT4 builder keeps each distinct term once in its sort buffer
  instead of one string per term occurrence, and writes each spilled record
  with one write. A base build whose label holds less than
  `NAMIDB_SEARCH_BUILD_CHECKPOINT_MIN_BYTES` (default 2 GiB, estimated from
  the label's share of each Nodes SST; `0` checkpoints every build as in
  3.7) writes no durable checkpoints: it is cheaper to redo than to upload.
  The FT4 output is byte for byte the 3.7 output, and answers are
  unchanged. Measured against an S3-compatible store with 30 ms added
  latency, the engine pinned to 4 CPUs of a host that
  ran other work at the same time, after loading 200,000 vectors of another label and 200,000 NQ passages, three runs of
  each binary taken alternately: `CREATE FULLTEXT INDEX` to ONLINE took
  117 s median on 3.7.0 (95-142 s) and 44 s with this code (42-47 s). From
  the moment the DDL was sent, the index status first showed build progress
  after 45 s on 3.7.0 (35-97 s; its build starts at the next flush) and
  after 28 s with this code (22-31 s). The DDL statement took 0.2 s on
  3.7.0 and 2.8 s with this code (1.7-5.3 s, most of it the flush, built
  without holding the writer); the build started 0.2-0.3 s after the DDL
  returned, then scanned for 29-34 s and finished in 7-9 s. Answers were
  the same on both (nDCG@10 0.5718 over 1,000 queries). Earlier single runs
  of intermediate builds on 4 CPUs of a shared host measured 101-128 s
  against 208 s for 3.7.0. The 30 s goal for 200,000 passages is not
  reached: the single-threaded FT4 scan is most of what is left.
- **Sustained ingest keeps the L0 merge going.** Under a sustained
  load the compaction pass now does the work that frees writes first:
  - When a bucket is at the soft write stall (`NAMIDB_WRITE_STALL_L0`, or
    half `NAMIDB_WRITE_HARD_STALL_L0` without one), the pass runs the Nodes
    and edge merges before the search base builds (the first base of an
    index a user just created still goes first), and plans no opportunistic
    vector base rebuild (row bound, idle rule, layout or RaBitQ upgrade); a
    stall no longer makes an index look idle.
    `NAMIDB_COMPACTION_WRITE_PRESSURE_FIRST=0` keeps the 3.7 order.
  - A vector base rebuild is due at the larger of 32,768 delta rows and
    `NAMIDB_SEARCH_LSM_VECTOR_BASE_GROWTH_PERCENT` (default 25, `0` = the 3.7
    rule) of the base, within the flat-tail cap below; with the default
    caches that cap is 32,768 rows at 768 and 1,024 dimensions, so there a
    base is still rebuilt every 32,768 rows, as in 3.7.
    The flat tail is bounded by `NAMIDB_SEARCH_LSM_VECTOR_BASE_MAX_DELTA_ROWS`,
    which plans a rebuild even under write pressure. Every query scans the
    flat tail exactly, from the resident codes and decoded rows
    (`NAMIDB_VECTOR_CODE_CACHE_BYTES`, 64 MiB, and
    `NAMIDB_VECTOR_DELTA_EXACT_CACHE_BYTES`, 128 MiB, both unchanged since
    3.7) while they hold it, and from pages past them. So when the setting is
    unset the cap is derived per index from those two budgets at its
    dimension: 75 % of the rows they hold, never below 3.7's 32,768 and never
    above 131,072. With the default budgets that is 32,768 rows at 768 and
    1,024 dimensions (3.7's rule), 64,198 at 384 and 131,072 at 128 and
    below; raising the budgets raises it. A fixed cap of 131,072 (3.8.0
    before this was fixed) let a busy 768-dimension tail outgrow the caches.
    Measured over a 200,000 x 768 base, engine on 8 cores, file store,
    k = 10: with rebuilds held off, p50 was 2.3 ms with no tail, 23 ms at
    32,768 tail rows, 31 ms at 43,000, 301 ms at 65,536 and 749 ms at
    131,072 (3.7.0: 6.2, 28 and 36 ms at 0, 32,768 and 43,000). During
    15 minutes of 100 vector writes a second, one connection querying all
    the while (the 3.7.0 run on other cores at the same time), p50 / p99
    per query were 15.4 / 37.0 ms, against 20.2 / 151.8 ms on 3.7.0 and
    11.4 / 227.5 ms with the fixed cap. At 500 writes a second for 10
    minutes: 25.9 / 164 ms, against 29.2 / 1,265 ms on 3.7.0 and 30.9 /
    555 ms with the fixed cap; weighted by how long each query took (what
    a query arriving at a random moment meets) the p50 was 41 ms, against
    633 ms on 3.7.0. At 1,024 dimensions and 100 writes a second: 5.1 /
    43.7 ms against 10.6 / 332 ms on 3.7.0. At 128 dimensions, where the
    cap is 131,072: 3.9 / 6.1 ms at 500 writes a second against 6.9 /
    11.8 ms on 3.7.0, and 2.9 / 4.5 ms at 100 against 4.7 / 8.6 ms. Under a
    1 GiB memory limit (128 dimensions, 300 writes a second, 100,000-row
    base, so a rebuild was due every 32,768 rows and the tail never grew
    past 3.7's bound): 4.0 / 8.5 ms with at most 787 MB resident, against
    8.1 / 14.0 ms and 920 MB on 3.7.0. With transparent huge pages left
    on, the same 1 GiB engine (256 MiB cache) did not survive a larger
    vector load, on this build or on 3.7.0 (a 50,000 x 768 base taking 100
    rows a second, or a 600,000 x 128 base taking 300); the 768-dimension
    case now survives, see **A 1 GiB engine was killed by a small vector
    write load** under **Fixed**, and so does the 128-dimension case
    (600 s at 300 rows a second, not killed, no refusals).
    With a large base at 128 dimensions a tail near the 131,072-row cap
    costs a static query more than 3.7.0's largest tail did (600,000-row
    base, `k = 10`: p50 / p99 4.55-4.77 / 5.50-5.87 ms at 125,000 tail rows,
    against 4.08-4.09 / 5.01-5.02 ms on 3.7.0 at its largest tail of 30,000
    rows); averaged over a rebuild cycle, and in every sustained-write run,
    3.8.0 is faster. Set `NAMIDB_SEARCH_LSM_VECTOR_BASE_MAX_DELTA_ROWS=65536`
    for a lower worst case.
    Above cap x 4 base rows a rebuild comes every cap rows, so total rebuild
    work over a long load grows with the square of its size: computed from
    the rule (rows each rebuild processes), a load of 1 M 768-dimension
    vectors rebuilds 15.2 M rows in 30 rebuilds, as in 3.7 (at 128
    dimensions, cap 131,072: 4.4 M in 13). Measured, one base build of
    1,000,000 x 768 vectors took 41 s with the engine on 8 cores (3.7.0:
    231 s), so past a million such vectors a load that keeps writing spends
    about 41 s rebuilding for every 32,768 rows. The load measured below
    rebuilt its base twice with either cap, so the cap did not change its
    time: rerun later on 4 dedicated engine cores, it took 301 s with the
    derived cap, 304 s with the fixed 131,072 and 875 s on 3.7.0 (24, 20
    and 96 refused statements).
    A cap proportional to the base would make rebuild work linear without a
    format change, but the tail, and every query's cost, would grow with the
    base; making total rebuild work linear with a bounded query cost needs a
    clustered tier for the tail, a storage format change 3.8 does not make.
  - New, off by default: with `NAMIDB_COMPACTION_TIERED_DRAIN=1`, a bucket
    over `NAMIDB_COMPACTION_MAX_L0_INPUTS` that still holds an earlier
    tiered output (an L0 of at least half the cap times the median L0, in
    bytes or LSN span) merges its oldest run into the levels instead of
    tiering another run back into L0, so at most one tiered output stays in
    L0. Such a merge never rebuilds a search index from its winners, and is
    counted as `tiered_l0_drain` in `namidb_compaction_bounded_total`. It
    is off because each drain cascades into the deepest level once the
    flushes outgrow the shallow level budgets, rewriting the base for a few
    L0s: in the local benchmark below one run with it was as fast as
    without (590 s against 603 s) and one was slower (876 s).
  - The node and edge buckets of one pass merge concurrently, up to
    `NAMIDB_COMPACTION_BUCKET_CONCURRENCY` (default the build slots, at
    most 4; a slot goes to the next bucket as soon as any merge ends, so a
    long first bucket does not hold the others back), and each fetches its
    inputs up to
    `NAMIDB_COMPACTION_FETCH_CONCURRENCY` (default 8) at once instead of one
    after the other.
  - A statement waiting for the writer or for memtable or L0 room no longer
    holds maintenance at the foreground duty (such a wait never cancels the
    count of another, running statement: a Bolt `BEGIN`, or a write whose
    client has already left, neither counts nor cancels while it waits),
    and while statements run the
    duty in force is the higher of the configured one and the CPU they leave
    idle less 10% (`NAMIDB_INDEX_BUILD_DUTY_ADAPTIVE=0` keeps the fixed
    duty). New metrics: `namidb_maintenance_duty_pauses_total{duty}` and
    `namidb_parked_statements`.
  - A held write wakes the flush loop once and then every 5 s, instead of
    every 250 ms.
  - An HTTP write refused because L0 is still at the hard bound now answers
    `503` with `"code": "write_stall_l0"`, `l0_files` and `l0_hard_bound`,
    and a `Retry-After` of what the running compaction pass still needs
    (judged by the last pass that merged, 1-60 s) instead of the generic
    writer-busy body with 2 s. Bolt refusals are unchanged.
  Measured locally against an S3-compatible store with 30 ms added latency,
  the engine on 4 CPUs of a shared, busy host, loading 300,000 768-d
  vectors (the vector index created first), each with two relationships, at
  500 rows per statement on 4 connections, with low L0 bounds so the 3.7
  stall shows within one load (L0 trigger 3, soft stall 5, hard stall 8, 4
  L0 inputs per merge): the load took 1,292 s and 1,175 s on 3.7 (132 and
  118 refused statements, the slowest 591 s and 493 s) and 565-603 s over
  three runs with these defaults (36-44 refused, the slowest 169-220 s).
  The vector base was rebuilt once or twice per load (twice on 3.7), and
  with the buckets merging concurrently the Nodes and edge step took
  0.77-0.88 of its summed bucket time (the Nodes bucket is most of it). With every new switch
  off the load took 732 s (48 refused): the parked statements, the single
  flush-loop wake and the longer `Retry-After` are not switchable.
- **Vector base builds run on several threads.** The external V5 base
  builder hands the subtrees below the first split of its centroid tree to
  helper threads. Each builds into scratch files of its own, and the subtrees
  are appended in order with their node, page and block offsets moved. Above
  that split, the k-means steps of the large splits run per row on the same
  threads. The artifact is byte for byte the serial (and 3.7.0) artifact for
  any thread count. Threads: `NAMIDB_VECTOR_BUILD_THREADS` (default the build
  slots, at most 8; `1` builds serially). A build gets no more threads than
  `NAMIDB_INDEX_BUILD_MEMORY_BYTES` funds at its per-thread working-set bound,
  and each parallel stage takes only build slots that are free when it
  starts. The serial path also does less I/O. The collector's spool becomes
  the root partition when no row is dropped (3.7 copied it). Partitions are
  written and read through 64 KiB buffers (3.7 made three system calls per
  record). The hash-sampled passes decode only the rows that enter the
  sample. Measured on 200,000 real 768-d Cohere embeddings, 8 CPUs of a
  shared, busy host, three interleaved rounds: the build (`finish`) took
  44-51 s on the 3.7.0 code. The new code took 24-25 s on one thread, 16-24 s
  on two and 11.8-13.6 s on four, with the same artifact bytes in every run.
- **Key-range merges for node and relationship buckets (opt-in).** With
  `NAMIDB_COMPACTION_KEY_RANGE_PARTITIONS=1` a merge takes its L0s and only
  the level SSTs whose key ranges overlap theirs, and writes one SST beside
  the others at the bucket's deepest level. Neighbours coalesce up to
  `NAMIDB_COMPACTION_PARTITION_BYTES` (default 256 MiB). The plan is used
  only where it rewrites fewer level bytes than the leveled-lite plan; on a
  tie the leveled-lite plan wins, so random keys are planned as before. Above
  the L0 cap it is used only where it rewrites no more than the L0 run holds.
  Node ids are UUIDv7, so under ingest new keys land past the stored ones and
  a merge no longer rewrites them. Levels may now hold several SSTs with
  disjoint key ranges. 3.7.0 already reads such levels, and its planner
  merges them back into one SST per level, so the storage format version is
  unchanged. Such a merge never rebuilds a search index from its winners
  unless it took every SST of the bucket. New event `key_range_merge` in
  `namidb_compaction_bounded_total`. Off by default until a longer soak.
  Why: with the compaction changes above, the merge work of each pass still
  grew with the data. Setup: an S3-compatible store with 30 ms added latency,
  4 engine CPUs, 16 MiB memtable, L0 trigger 3, stall 5/8, L0 cap 4, level
  budgets scaled to 2 MiB and ratio 4, :Doc with an 8-d vector index, and a
  :REF and a :SIM node per doc. With the defaults, the Nodes merge of each
  pass read 6.2, 9.7, 16.9, 24.0 and then 31.2 MB, growing with the data:
  each pass tiered the L0 run back into L0, together with the earlier tiered
  output. With `NAMIDB_COMPACTION_TIERED_DRAIN=1`, each drain cascaded into
  a fresh base holding the whole bucket, at 18.6, 33.1 and 44.3 MB. With
  key-range merges (64 MiB partitions) the passes read 6.2, 12.1, 7.6, 8.3,
  8.5, 39.9 (L0 bytes only) and 6.6 MB, with no trend. Edge merges read 98 MB
  where the default run read 136 MB, though that run stored 15% fewer docs.
  The same 2.85 GB store bound stopped the default run at 736,500 docs and
  the key-range run at 865,000. Wall time to 700,000 docs did not change on
  this shared host (326 s default, 325 s key-range); the runs are too
  short to show the divergence.

- **One error contract for every refusal.** Every error answer carries
  a machine `code` and `retryable`; the `Retry-After` header (and
  `retry_after_ms` in the body) is sent exactly when `retryable` is true, so
  a client or proxy that retries on `Retry-After` never replays a request
  that fails the same way again. Refusals add a `details` object (`gate`,
  `reason`, `queued_ms`, `executed_ms`, `timeout_ms`, `waited_ms`,
  `queue_depth`, `drain_per_s`, `eta_ms`, ...). On Bolt a refusal's message
  starts with `[code] ` and a retryable one ends with `; retry after N ms`;
  only retryable codes use a `TransientError` class. The table of codes is
  in `docs/error-contract.md`. Status changes, listed because clients that
  match on status see them: `search_workspace_capacity` 503 -> 413 (not
  retryable); `search_index_cache_capacity` 503 -> 500 (not retryable, Bolt
  `DatabaseError`); a deadline that passed while the statement waited for
  search workspace other statements held is a retryable 503 `overloaded`
  (`reason: deadline_in_queue`, `gate: search_workspace`) instead of a 504;
  a deadline that passed while a label count waited on a running count seed
  is a retryable 503 `warming` (with `eta_ms`) instead of a 504. A 504
  `timeout` now says how the time was spent (`queued_ms`, `executed_ms`,
  `timeout_ms`). New `query_too_expensive` (422, gql 54000, Bolt
  `ResourceLimitExceeded`) for a full-text search refused by an opt-in cost
  bound before any read. Codes on answers that had none: `writer_busy`
  (`applied: false`), `writer_unavailable`, `namespace_unavailable`,
  `storage_degraded` (the persistence-degraded 507; Bolt no longer
  `TransientError`), `storage_error` (retryable store or file-system
  failures) and `internal_error` (corruption, invariants: Bolt
  `DatabaseError`, no longer `TransientError`); any other uncoded 503 is
  `unavailable`, and the request-timeout 408 has a JSON body with
  `code: "request_timeout"`. A statement list or a `CALL { ... } IN
  TRANSACTIONS` that stops after earlier statements or batches were applied
  says `retryable: false`. `replica_behind` advises 1 s instead of 2 s.
- **Waits bounded by the statement's deadline.** With
  `NAMIDB_ADMISSION_EARLY_REFUSE=1` the scan permit
  (`NAMIDB_MAX_CONCURRENT_SCANS`) is waited for only until the admission
  window ends, then refused with 503 `overloaded` (`gate: scan`). By
  default it is waited for as in 3.7, with no bound but the statement's
  time limit and the HTTP request ceiling, and the time spent waiting for
  it does not shorten the window of the read slot that follows (3.8.0
  release candidates refused it at the end of the window by default, where
  3.7.0 waited and answered). By default the admission window is sized from
  the server's time limit, as in 3.7; with `NAMIDB_ADMISSION_EARLY_REFUSE=1`
  it is also never longer than half the statement's own limit (a request's
  smaller `timeout_ms` included). Release candidates applied that cut by
  default and refused a read with `timeout_ms` 10,000 that queued for a
  read slot for 5 s with 503 `overloaded` (`gate: read_slots`), where 3.7.0
  admitted it and answered after 6.9 s. With
  `NAMIDB_ADMISSION_EARLY_REFUSE=1` a
  read whose queue wait left it less than 20 ms is refused as `overloaded`
  (`reason: deadline_in_queue`) instead of running into a 504 (a statement
  whose own limit is shorter than that still gets its 504); by default it
  runs with what is left, as in 3.7.
- **`Retry-After` from the queue.** An `overloaded` refusal advises the
  time the queued reads need to drain at the rate reads have been finishing
  (about a 2 s average), 1-30 s plus up to 20% jitter (2 s before a first
  measurement). `memory_pressure` advises the average statement time plus
  the reclaim interval, 1-30 s; it says "split the request" only when the
  request's projected headroom is at least 1 MiB.
- **Read admission that can degrade gracefully (opt-in).** With
  `NAMIDB_ADMISSION_EARLY_REFUSE=1`, a read that would queue
  for a read slot is refused at once with 503 `overloaded`
  (`reason: expected_wait`) when, at the rate reads have been leaving the
  full gate over the last 10 s (from at least 20 such completions in at least
  2 seconds), its turn
  would come more than 1.2 x after its admission window ends; a queue that
  drains fast still serves everyone. `NAMIDB_READ_QUEUE_MAX` (default 0,
  none) is an optional hard bound, and `NAMIDB_READ_QUEUE_COLD_MAX` (default
  0, none) bounds the queue while the meter has no rate: after a start and
  after any 10 s in which the gate was not saturated; both answer
  `reason: queue_full`. With no rate and no cold bound the window decides,
  as in 3.7 (a 16 x slots default refused 75-85% of a burst from idle that
  3.7.0 served).
  The early refusals are opt-in (`NAMIDB_ADMISSION_EARLY_REFUSE=1`); the
  default admission window (`NAMIDB_QUERY_ADMISSION_WAIT_MS`) stays 30 s,
  at most half the time limit, as in 3.7 (with the refusals on and a 10 s
  window by default, release candidates refused a read queued behind a
  15 s statement after 10 s, which 3.7.0 answered after 13.7 s).
- **Adaptive read slots.** Unless `NAMIDB_MAX_CONCURRENT_QUERIES` is
  set, the read gate grows by an eighth every second while reads queue and
  the CPUs are under 60% busy (reads waiting on object-store I/O held all
  two-per-CPU slots with the CPUs idle), keeps a step only while it raises
  the drain rate, and shrinks when the CPUs pass 85%, after 10 s without a
  queue, or at once when live memory reaches its bound. It stays between two
  slots per CPU and `NAMIDB_ADAPTIVE_READ_SLOTS_MAX` (8 x that, at least 32);
  `NAMIDB_ADAPTIVE_READ_SLOTS=0|1` forces it off or on.
- **A reserve of read slots for short statements (opt-in).** A statement
  whose recent executions held their slot longer than `NAMIDB_LONG_READ_MS`
  (100 ms) takes a permit of the long-read class first:
  `NAMIDB_LONG_READ_SLOTS` (default 0, no class, as in 3.7; with
  `NAMIDB_ADMISSION_EARLY_REFUSE=1` one per CPU, half the slots, plus the
  adaptive extra; off when `NAMIDB_MAX_CONCURRENT_QUERIES` is set). One that
  waited out its admission window for a permit goes on to the read slots
  without one (with `NAMIDB_ADMISSION_EARLY_REFUSE=1` it is refused,
  gate `long`). On by default in the release candidates, the class made a
  long statement wait behind its permits for its whole window where 3.7.0
  found a free read slot and answered at once.
- **Admission order.** Memory headroom and the scan permit are now taken
  before the read slot, so a read waiting for them no longer holds a slot.
- **A bound on the live memory of admitted reads.** When resident
  memory outside the caches reaches `NAMIDB_READ_LIVE_MEMORY_PERCENT` (80) of
  the memory the process may use (`NAMIDB_MEMORY_MAX_BYTES`, else the
  container limit or physical memory), new reads wait while at least one
  read runs, at most their admission window, and are then admitted (with
  `NAMIDB_ADMISSION_EARLY_REFUSE=1` refused with `memory_pressure`,
  `reason: live_memory`).
- **The HTTP request cap can wait a bounded time, then refuse (opt-in).**
  With `NAMIDB_HTTP_SHED=1` a request over `NAMIDB_HTTP_MAX_CONCURRENCY`
  (1024) waits for a permit at most the admission window
  (`NAMIDB_QUERY_ADMISSION_WAIT_MS`; `0` refuses at once) and then gets
  503 `overloaded` (`gate: http`, `reason: queue_full`). By default it
  waits without a bound in front of the request timeout, as in 3.7.
  `/v0/livez`, `/v0/health`, `/v0/version` and `/v0/metrics` are outside the
  cap and answer while it is full, and so are the operator routes
  (`/v0/admin/flush`, `compact`, `sweep`, `backup`, `restore-points`,
  `restore`, `queries` and `queries/:id/cancel`), which have a waiting cap of
  their own (`NAMIDB_HTTP_ADMIN_MAX_CONCURRENCY`, 64). The HTTP and Bolt listeners accept with a
  backlog of `NAMIDB_HTTP_LISTEN_BACKLOG` (4096; tokio's default was 1024),
  and the runtime's blocking-thread ceiling is sized above the most reads
  admission can run at once (at least tokio's 512).
- **Reads that outlive their client.** `namidb_reads_abandoned_total{stage=queued|running}`
  counts reads whose client left while they queued or ran; a running one
  stays in `/v0/admin/queries` with `abandoned: true` until it has really
  stopped (`namidb_reads_abandoned_running`). A watchdog logs once, at WARN
  with the statement, every read still running at twice its time limit and
  counts it in `namidb_reads_overrun_total`. New admission metrics:
  `namidb_read_slots{kind}`, `namidb_read_slot_adjustments_total`,
  `namidb_read_queue_depth{gate}`, `namidb_read_drain_per_second`,
  `namidb_read_admission_refusals_total{gate,reason}`,
  `namidb_read_admission_wait_seconds`, `namidb_reads_isolated`,
  `namidb_read_live_memory_bytes{kind}`.
- **The memory ceiling guards the memory in use, not the resident
  set.** `NAMIDB_MEMORY_MAX_BYTES` is compared with live heap bytes (a
  counting wrapper around the allocator) plus shared resident pages plus
  the start-up baseline. Memory the allocator keeps after it was freed no
  longer refuses or stops statements: RSS at the ceiling makes every
  runtime thread return its free pages (a purge) and is sampled again; RSS
  at 105% of the ceiling is a backstop that refuses and, as on the old
  basis, clears the caches. At the ceiling only the running statement
  holding the most working memory is stopped (any growing one after 1 s).
  `NAMIDB_MEMORY_GUARD_BASIS=rss` restores the 3.7 guard. The 503 body adds
  `details.basis` (`in_use`, `rss`, `rss_backstop`) and
  `details.rss_bytes`; `details.reason` stays `process_ceiling`. The read
  admission live bound (above) compares the same measure. Measured (2 CPUs,
  50,000 NQ passages, 60 sequential BM25 k=40): at a 64 MiB ceiling 60 of
  60 answered (6 of 60 before; the rest were `memory_pressure`); at 128,
  256 and 512 MiB all answered on both. At 20,000,000 bytes, under the
  process's own footprint, every BM25 is still refused, and RETURN 1 is now
  refused too (0 of 20, was 18 of 20): the idle RSS (21.3-21.9 MB) stays
  above the 21 MB backstop. On a 4.8 GiB ceiling with 2 CPUs (a 6 GiB
  container) and 4 hybrid k=40 + 1 chained OPTIONAL MATCH clients over 200,000
  passages with embeddings, neither build refused anything (0
  `memory_pressure` before and after, so that report did not reproduce
  here); peak RSS 1,375 MiB against 1,888 MiB, 1,212 against 1,792 MiB at
  the end; hybrid 47.1/s against 47.7/s (37.6/s against 39.3/s with 8 + 2
  clients; single runs). Counting costs nothing
  measurable: vector search k=10 at 64 connections on 16 cores ran
  2,516/s counting, 2,491/s with the wrapper only forwarding and 2,487/s
  before this change (3 rounds each, spread about 2%; measured with an
  earlier out-of-line wrapper that skipped the count with
  `NAMIDB_MEMORY_GUARD_BASIS=rss`; the released wrapper counts with `rss`
  too, since checking the switch at every allocation would cost more than
  the count, and nothing reads it).
- **Small engines.** Under an 8 GiB ceiling (`NAMIDB_MEMORY_SMALL_PLAN=0`
  turns it off): freed memory goes back at once from 30 % of the ceiling
  in use (`NAMIDB_ALLOCATOR_PROMPT_IN_USE_PERCENT`, until under 25 %; the
  purge delay otherwise stays 10 s, see **Fixed**), a statement's
  guaranteed share of the query pool is min(budget/8, pool/16, 64 MiB),
  caches are reclaimed at 85% (was 90%) and idle runtime threads leave
  after 10 s (was 60 s; `NAMIDB_RUNTIME_THREAD_KEEP_ALIVE_MS`). At every
  ceiling a concurrent write's fork reserves
  at most 1/16 of the ceiling for its projected growth.
- **Retained memory is returned.** The watchdog purges when RSS minus
  in use is above 10% of the ceiling (at most every 5 s) while the
  allocator returns memory at once (from 80 % of the ceiling resident, or
  on a small engine from 30 % in use; before the final 3.8.0 change it
  purged at any level, which made reads far from the ceiling fault their
  memory in again and, on a 9 GiB engine whose retained memory sat in
  huge pages, purged every 5 s for nothing while idle) and, under an
  8 GiB ceiling, once per idle period after 2 s with no statement running
  or started. After a 20 s burst of 8
  hybrid k=40 clients on a 6 GiB container, RSS fell from 943 to 860 MiB in
  1 s and to 730 MiB in 30 s (before this change: 1,078, then 937 MiB after 30 s).
  What stays (about 300 MiB over 420 MiB in use) did not go with more
  purges; most likely pages that still hold a live block, which mimalloc
  cannot return (not verified). The design's "retained memory gone within
  5 s" was not reached.
- **Storage format 5.** While `NAMIDB_COMMIT_ACK=body` is on, every
  manifest is stamped format 5, so 3.7 refuses a namespace whose newest
  commits may still lack their pointer. A 3.8 writer started in `pointer`
  mode relaxes an exact 5/5/5 stamp back to what the contents need, at its
  claim (`NAMIDB_STORAGE_FORMAT_RELAX=0` keeps it). A server claims a
  namespace only when it opens it (a `--multi-tenant` server when a request
  does, after the first reads), and a body-mode server stopped mid-claim can
  leave a format-5 body above the pointer, so rolling back to 3.7 from `body`
  mode takes the new one-shot step `namidb-server --store <uri>
  [--multi-tenant] --prepare-rollback` (pointer mode, every server stopped):
  it claims every namespace whose current manifest or a body above its
  pointer is stamped exactly 5/5/5, opened by a request or not, prints one
  line per namespace and exits 0 only when 3.7 can open them all (2 when
  one still needs format 5 or failed, 3 when it found no namespace: a
  wrong store URI or `ns=`, or an empty store). See
  `docs/commit-ack.md`.
  - `NEWEST_STORAGE_FORMAT_VERSION` is now 5, so `/v0/version`
    `build_newest_storage_format` reports 5. With the setting off, nothing 3.8
    writes needs format 5.
  - The janitor keeps the WAL segments and objects of manifest bodies above
    the current pointer, whatever their age.
  - Multi-tenant eviction settles an owed pointer before it lets the
    namespace go.
- **The periodic orphan sweep also runs under sustained ingest.**
  Before, it waited for the compaction scheduler to go idle with no limit.
  During a long load the scheduler never goes idle, so the sweep never ran
  and superseded objects (merged-away SSTs, flushed WAL segments, retired
  manifest versions) piled up in the store. The restore point window
  refresh and the read-fence probe of the same loop stopped with it. Now
  the sweep waits at most
  `NAMIDB_SWEEP_IDLE_WAIT` (default `30s`) for idle. After that it takes the
  maintenance guard between two passes: it does not queue on the guard
  (a queued sweep would hold back the first base of a new index), it
  waits for the compaction steps in flight to install, and the compaction
  worker starts no further step while it waits; an admin drain or the
  first-build lane lets it in after its current pass (the sweep then runs
  under the budget below, also when the compaction worker is idle). A pass
  of the compaction worker is a chain of steps (search delta runs, base
  builds, the Nodes and edge merges), each with its own basis and install;
  under sustained ingest one pass can run for many minutes, and a sweep
  that waited for the whole pass did not run for the last 10 minutes of a
  21-minute load. Every step, drain pass and first-build pass holds the
  guard from its basis to its install, so none is between an upload and
  its install while the sweep deletes. In a 21-minute load of 8 writers
  with a replica, the engine on 3 CPUs (the build before this change and
  this one at the same time on separate CPUs, twice, the CPUs swapped
  between the runs), the longest stretch of the load without a sweep went
  from 12.0 and 4.7 minutes to 7.6 and 3.7 minutes, the sweeps freed 1.7
  and 1.5 GB during the load instead of 1.0 and 0.7 GB, and the store held
  9.0 and 5.7 GB at the end of the load instead of 10.7 and 6.8 GB; the
  rows written differed by 1.1 % and 0.1 %. A single step can still run
  for minutes (the 7.6 minutes above were one Nodes merge under that write
  load, and a sweep waited 4.4 minutes behind one merge in a later run), so
  the sweep no longer waits for it: when the gate has not come within 5 s
  (counted inside `NAMIDB_SWEEP_IDLE_WAIT`), the sweep runs beside the
  steps in flight without the gate. It then normally starts within
  `NAMIDB_SWEEP_IDLE_WAIT` (30 s by default) of being due, whatever step
  runs, and the worker's next step does not wait for it; a process starved
  of CPU starts it later (in a replica soak during machine-wide stalls,
  waits of 37-69 s were seen, and the build before waited up to 157 s in
  the same stall). Beside
  steps, nothing a running or about-to-commit step reads or writes is
  deleted: every step is registered from before it takes its basis to
  after it installed or discarded its uploads; the sweep keeps everything
  the basis manifest of each step in flight references (and that manifest
  body), and a basis whose body is missing stops the sweep before it
  deletes anything; it keeps every unreferenced SST object younger than
  the oldest step in flight plus 15 minutes (a margin for clock skew, as
  for a full-text re-analysis), so an upload not yet installed stays
  whatever `--sweep-min-age` says. A step's age is the larger of its age
  on the monotonic clock and on the wall clock the sweep judges object
  ages by, so a forward wall-clock step (or a suspend) on a local-disk
  store, which makes uploads look older, makes the step look older too
  (the same for a full-text re-analysis); before, with a
  `--sweep-min-age` set below the jump plus 15 minutes, such a jump could
  expose an upload of a running step. It leaves `build/` and restore
  point thinning to a sweep that holds the gate. A true orphan older than
  that is still removed. Tests hold a long merge before it reads its
  inputs (with its inputs merged away by another compaction meanwhile),
  while it writes its outputs, between its upload and its manifest commit
  and between the body and the pointer of that commit, run a sweep there,
  and then let it finish or kill it and reopen the store: every object a
  manifest or the step references is still there, the true orphan and the
  dead step's uploads are gone, and every row reads back.
  `NAMIDB_SWEEP_BESIDE_STEPS=0` restores the wait for the gate without a
  bound. The restore point window refresh between sweeps no longer waits
  for the gate at all (it deletes nothing); it and every sweep take a
  separate per-namespace sweep slot instead, so two of them never run at
  once. The
  search delta runs beside a long step go on while a sweep waits (a sweep
  cannot get in before the long step ends anyway), so the indexes' delta
  segments do not pile up toward their ceiling meanwhile. A sweep taken
  between passes, or beside steps, runs for at most
  `NAMIDB_SWEEP_BUSY_BUDGET` (default `5s`) and the next tick resumes it:
  it deletes up to 16 objects at once (never past a pin re-check) and
  starts no retired-manifest load past the middle of the budget. Listing
  the store is not cut short, so with very many objects such a sweep can
  run past the budget, as can a sweep in a process starved of CPU (one
  sweep beside steps took 450 s during a machine-wide stall in a replica
  soak; every other one took under 8 s). The sweep's log line says
  whether it ran beside steps (`beside_steps`) and how long it took
  (`elapsed_ms`).
  The retention horizon, the age guards and the restore point window are
  unchanged. New metrics: `namidb_sweep_periodic_total{entry="idle"|"between_passes"|"beside_steps"}`,
  `namidb_sweep_periodic_wait_seconds_total` and
  `namidb_sweep_periodic_last_start_seconds`.
  Measured with a small-L0 ingest setup (1.5 M documents
  with 64-dim vectors, the engine pinned to 4 CPUs, store 30 ms away,
  `NAMIDB_COMPACTION_INTERVAL=30s`) and
  `NAMIDB_SWEEP_SUPERSEDED_MIN_AGE=60s` (the default is `1h`), one run
  each. With the sweep unbounded (the first version of this change) each
  sweep between passes kept the next pass waiting 10-33 s; the load took
  745 s with 44 L0 refusals and a p99 of 9.2 s, and the store held
  4,606 MB after a 240 s idle. With the budget the sweeps held it
  1.5-5.1 s; the load took 589 s with 20 refusals and a p99 of 1.2 s, and
  the store held 8,832 MB after the idle. The budget trades space
  reclaimed during the load for ingest speed; what is left waits for later
  sweeps. With the default `1h` the same load freed nothing during the load
  or the idle (so all the 60 s runs freed was superseded objects past that
  age) and the store held 14,829 MB after it. A load longer than an hour
  frees what was superseded more than an hour earlier; that was not
  measured. With the default 300 s interval the
  sweep runs at most once per 5 minutes.
  A read replica (`--role replica`) now moves its retention lease up to
  the oldest version one of its reads still uses within 10 s (one small
  write per 10 s while new versions arrive, none while idle). The lease
  only moved when it was renewed, once per half its 15-minute TTL, so
  during a load the sweep could free nothing the replica had already left
  behind. In a 21-minute load of 8 writers (an 8-dimensional vector index
  and a full-text index, the settings above; mean of the store sizes
  sampled every 30 s while it held 6 to 7 M documents) the
  store held 24.6 GB with a replica before this change and 12.9 GB with one
  after it, against 14.8 to 20.9 GB in three runs without a replica
  (3.7.0: 17.9 GB with a replica, 17.6 GB without). A version a replica
  read still uses is never freed.
- **A statement fetches each bloom of a compacted-away SST once.**
  Installing a compaction prunes its inputs from the shared SST cache and
  stops the cache admitting them again. A statement whose snapshot was
  taken before the install still reads those inputs, and it fetched the
  same bloom side-car again for every key it looked up. With 64
  connections of 500-row relationship batches and a store 30 ms away, a
  compaction during a 60 s run made 2,000-92,000 bloom GETs and a p99 of
  up to 117 s before this change (3.7.0 did not compact during that run). The snapshot now keeps such blooms itself (at most
  4 MiB and 128 blooms, dropped with the snapshot). In the same run, bloom
  GETs fell from 75,327 to 114 and the batches went from 11.9 to 14.1 per
  second (p99 74.9 s to 18.6 s). New metric:
  `namidb_snapshot_bloom_memo_total{outcome="hit"|"kept"}`.

- Vector search: `NAMIDB_VECTOR_RERANK_FIRST=half|bound` (opt-in)
  re-ranks a smaller first exact wave for `k <= 128` (`half`: `4k` rows for
  `k >= 32`; `bound`: `max(2k, k + 16)`; both plus every candidate whose
  code bound reaches the `k`-th best estimate) instead of 3.7's `8k`. They
  re-rank fewer rows (`bound` at `k = 100` on a 200k x 768 set: 425 instead
  of 799) but give up the rows of the wider wave whose probabilistic code
  bound failed (0.1-0.5% recall@k measured), so the default stays 3.7's.
  (An earlier 3.8 build made `half` the default after measuring it on real
  embeddings; the release verification measured it less accurate than
  3.7.0 and it is opt-in again; see below.)
- Vector search: `NAMIDB_VECTOR_MEMBER_SCAN_EXACT=1` (opt-in) makes the
  member scan of a filtered search (the pass over the index's codes that
  answers a filter whose members an ANN probe keeps missing) return the
  exact top-`k` of the filter's members. By default, as in 3.7, it
  re-ranks the rows whose code estimate, widened by twice its statistical
  error bound, can still reach the `k`-th best, and that bound now and
  then misses a true top-`k` member (see **Known limits**). With the
  setting the bound is the code's worst-case error, and every row inside
  it is re-ranked with no cap on their count. Measured on synthetic sets
  (300,000 rows, 200 queries, one machine, default and exact runs
  alternated): 2-10 times as many rows read and scored exactly at 16-64
  dimensions and 1.8-5.1 times the member scan's warm latency (5.1 times
  at 32 dimensions, 1.5-2.3 times cold); at 384 dimensions 3.9 times the
  rows and 2.8 times the latency, most members being re-ranked. The
  uncapped candidate list (one entry per admitted row) is not charged to
  the search workspace's plan, so for a large tight member cluster it can
  grow past the search's planned share. The default stays 3.7's.
- Vector search: `NAMIDB_VECTOR_EF_NARROWS_PROBE=1` (opt-in) lets an `ef`
  below the default 64 narrow the probe in proportion (`ef: 16` probes a
  quarter of the 128-leaf floor), as the procedure documentation always
  allowed. By default the floor applies to every `ef` up to 512, as in
  3.7, so `ef` 16 or 32 probes and answers what `ef` 64 does; `ef` 64 and
  above probe exactly what 3.7 probed. Measured over the index 3.7.0 built
  (Cohere 200k x 768, 1,000 queries), recall@k at `k` = 1 / 10 / 31 / 50 /
  100: 3.7.0 at `ef` 16, 32 and 64 alike 0.9900 / 0.9842 / 0.9775 / 0.9739
  / 0.9655; with the narrowing, `ef` 16 0.9300 / 0.8852 / 0.9321 / 0.9603
  / 0.9655 and `ef` 32 0.9760 / 0.9504 / 0.9345 / 0.9603 / 0.9655 (at
  `ef` 16 half of the `k = 10` answers differ from 3.7.0's). An earlier
  3.8 build narrowed by default. (An opt-in floor in rows for an index with
  RaBitQ codes and a search of fewer than 32 neighbours,
  `NAMIDB_VECTOR_PROBE_FLOOR_ROWS=fast`, probes fewer rows at `ef` 64; see
  below. By default, and for a search of 32 or more neighbours, an
  int8-only index and `NAMIDB_VECTOR_MIN_NPROBE`, the width is 3.7's.)
- Vector search: `NAMIDB_VECTOR_PROBE_FLOOR_ROWS` sets the probe floor
  in rows instead of leaf pages (unset keeps the 128-page floor), the setting
  to calibrate a narrower floor on a real corpus. (Its calibration is the
  opt-in `fast`, see below.)
- Vector search: the RaBitQ probe rotates the query once per search
  (`P(q - c) = Pq - Pc`) and scans each probed page from 4-bit lookup tables
  quantized to bytes, 32 rows per shuffle (NEON on aarch64; AVX2 on x86-64
  when the CPU has it, chosen at run time; a portable loop otherwise). A row
  is skipped only when its quantized estimate, with the table's computed
  error bound added, cannot reach the threshold; every other row is scored
  from the exact table, so the candidates, their bounds and the answers are
  those of the exact table (no bound widening). `NAMIDB_VECTOR_FASTSCAN=0`
  restores the 3.7 scan.
- Vector search: probed pages are kept decoded (codes transposed,
  factors, rotated centre; checksummed once) in a new cache tier
  `vector_scan_pages`, `NAMIDB_VECTOR_SCAN_CACHE_BYTES` (default a sixteenth
  of `NAMIDB_CACHE_MAX_BYTES`, in addition to it; about 120 bytes per 768-d
  row), evicted by a clock across readers and emptied by the memory guard. A
  page the tier cannot hold is scanned the 3.7 way.
- Vector search: a re-ranked row is scored in one pass (exact score and
  estimator quality from the same sums, the same bits as before) and its
  check against its code sums in four lanes without a division per
  coordinate; those loops and the page preparation use NEON or AVX2 and
  return the portable loop's bits.
- Measured on two 200k x 768 sets (single thread, aarch64, warm cache,
  300 queries, same bases and truth, interleaved runs): warm p50 at `k = 10`
  9.8 ms to 3.5 ms and 10.5 ms to 4.7 ms, at `k = 100` 20.2 ms to 9.8 ms
  and 25.6 ms to 15.3 ms; recall@k and re-ranked rows unchanged (0.9353,
  0.9143, 0.8926, 0.8720); cold queries unchanged (they are bound by store
  round trips). The scan stage (probe scoring with page preparation) went
  from 7.8-9.0 ms to 2.3-3.4 ms per query.
- Full-text search: MaxScore now takes queries of up to
  `NAMIDB_TEXT_MAXSCORE_MAX_TERMS` distinct terms (default 256, range
  2-4096; 3.7: a fixed 64). A 65-term query no longer falls to the block-max
  window scorer, which walked the whole posting list of every common word one
  store round trip at a time. Hits and scores are unchanged, bit for bit.
  Queries of up to 64 terms keep 3.7's round sizes; beyond 64 terms on a
  search workspace under 512 MiB the rounds shrink with the term count, so a
  256-term query reserves under a quarter of a 256 MiB workspace.
- Full-text search: the window scorer (phrase queries, queries over the
  MaxScore limit, `NAMIDB_TEXT_MAXSCORE=0`) sizes each cursor's read-ahead
  in proportion to its list's bytes (3.7: 8 MiB / terms each), a store round
  that one cursor needs also tops up every other cursor below half its window
  (paused while pruning skips blocks), and when all of a query's lists fit
  `NAMIDB_TEXT_QUERY_PREFETCH_BYTES` (64 MiB, at most an eighth of the search
  workspace) they are read in the first round. It no longer scans every
  cursor twice per scored document to find the next due block.
- Full-text search: a phrase query's window scorer jumps to the next
  document that holds every phrase term. It walked the union of every
  query term's postings and checked the phrase at each document, so a
  phrase of a common word and a rarer one decoded, positions included,
  every block of the common word. A document can match only at or after
  the largest next document of the phrase terms' cursors, so every cursor
  now moves there and drops the blocks wholly before it unread. Hits and
  score bits are unchanged (tests compare with the exhaustive merge and
  with the walk over every candidate). With the decoded-block change below,
  measured paired on one 800,000-passage index written by 3.7.0 (every
  server on the same 5 CPUs, one statement at a time, 2 passes of 100
  two-word phrases, same toolchain): the median phrase read took 0.25 of
  the time of the build before and 0.26 of 3.7.0's (two copies of the
  same build: 0.99, p10-p90 0.94-1.01), with identical answers; plain and
  prefix reads stayed inside the copies' spread.
- Full-text search: the decoded-block cache also keeps a phrase term's
  posting blocks decoded with their positions (3.7 cached only the blocks
  without positions, so every phrase read decompressed and parsed its
  phrase terms' blocks again). The two forms are separate entries under
  the same budget, checksum check and accounting; a read finds only the
  form it asked for. `NAMIDB_TEXT_BLOCK_CACHE=0` turns both off.
- Full-text search over unflushed documents: the phrase check compares a
  document's token window only where its first token matches (one slice
  comparison per window was about a tenth of a phrase read's CPU during a
  load).
- Sizing estimates of a label (how a search loads its hits, how a filter
  is resolved) read the number of unflushed node rows from a count the
  memtable keeps up to date with every write, flush and restore, instead
  of walking every unflushed node row on each read; the number is the
  same.
- Full-text search: new storage error `SearchQueryTooExpensive`
  (deterministic; change the query, do not retry), raised before any posting
  is read only when an operator opts in: when a query has more distinct
  analysed terms than `NAMIDB_SEARCH_TEXT_MAX_TERMS` (default `0`, no limit;
  phrase words count, and each prefix `foo*` counts once, not its up to 64
  expansions, so a statement answers or fails the same way with or without
  the full-text index), or when a multi-term window-scorer search would walk
  more than `NAMIDB_SEARCH_TEXT_MAX_WALK_BYTES` (default `0`, no limit) of
  one segment's postings. A query whose term statistics do not fit the
  search workspace goes to the exact flat scan of the whole label, as in
  3.7 (the release candidates refused it). It answers 422
  `query_too_expensive` over HTTP (Bolt `ResourceLimitExceeded`; see the
  error contract above). Every
  posting store round now checks the statement deadline and cancel flag
  first.
- Full-text search: the decoded-block cache takes read locks for
  lookups, counts hits and misses per shard, marks an entry referenced only
  when the clock cleared it, and the first-round planner checks presence
  without counting a lookup: 1,195 lookups per NQ query instead of 2,020.
- Measured on 200,000 synthetic passages (45 % function words) behind a
  store with 20 ms added latency, engine on 2 CPUs, k = 40, cold engine,
  median of 3 interleaved runs (before / after this change): 64 terms 2.9 s
  / 2.4 s (same 8 store rounds); 65 terms 5.6 s / 2.8 s; 90 terms 8.6 s /
  3.7 s; 121 terms 16.0 s / 6.5 s (307 dependent window rounds / 20 MaxScore
  batches and 1); 200 terms 26.8 s / 9.1 s; 300 terms 40.8 s / 9.2 s (1,063
  window rounds / 11); 1,100 terms more than 120 s / refused in 42 ms with no
  store read. `NAMIDB_TEXT_MAXSCORE=0` at 121 terms: 12.8-15.2 s / 5.2-5.6 s
  (307 window rounds / 12). On BEIR NQ (200,000 passages, 1,000 queries,
  k = 100) the top-10 hits and scores of every query are identical and
  nDCG@10 stays 0.5718.
- Full-text search: a decoded posting block (what search cursors hold
  and the `text_blocks` cache keeps) is stored as columns: `u32` ordinal
  offsets from the block's first ordinal (`u64` when a block spans more than
  `u32::MAX` ordinals), `u16` term frequencies (`u32` when the block's largest
  does not fit), `u32` document lengths, and positions only for the terms a
  phrase reads. 10 bytes per posting instead of 40, so the `text_blocks` tier
  holds about four times as many blocks in the same budget; the search
  workspace models 16 bytes per decoded posting instead of 40. Scores are
  computed from the same values and are identical bit for bit; nothing on
  disk changes.
- Full-text search: MaxScore scores its essential terms window by window
  (up to 4,096 ordinals, cut at the end of every participating essential
  block) instead of document by document through a heap. A window whose block
  bounds (essential blocks plus the overlapping non-essential blocks) cannot
  reach the top-k threshold is skipped without reading it: block-max pruning
  on the essential lists, which 3.7 did not do. Hits and scores are identical
  to the 3.7 loop's, which `NAMIDB_TEXT_BULK_SCORER=0` restores. New metrics
  `namidb_text_postings_scored_total` and `namidb_text_bulk_windows_total
  {outcome="scored"|"skipped"}`.
- Measured on BEIR NQ (200,000 passages, 1,000 queries), engine on 2 CPUs
  with a 768 MiB cache (a 19 MiB `text_blocks` tier), warm, k = 10, median of
  3 interleaved runs on a loaded shared host (before / after this change):
  engine CPU per query 37.7 / 20.5 ms at one connection and 39.6 / 19.4 ms at
  16; 22.8 / 36.1 q/s at one connection and 45.7 / 88.5 q/s at 16;
  `text_blocks` hit ratio 24.5 % / 74.4 % (k = 100 run). Nearly all of the
  gain is the compact columns; there the window scorer alone (against
  `NAMIDB_TEXT_BULK_SCORER=0`) changed CPU per query within noise at k = 10
  and saved 5-10 % at k = 100 (3 of 3 pairs), because most of a search's CPU
  is completing candidates from non-essential blocks, not merging essential
  lists. Re-measured on the final build (same set, engine on 2
  CPUs of a shared host, 3 interleaved pairs, each run 2,000 queries
  at one connection and 2,000 at 16). At k = 10 with the same fixed 18 MiB
  tier (`NAMIDB_CACHE_ELASTIC=off`), the window scorer decodes about 5 % more
  posting blocks (1.97-1.98 M against 1.88-1.89 M tier misses per run) and
  walks 11 % fewer postings, and its CPU per query is about the same: 9.8-9.9
  ms against 9.8-10.0 ms at one connection (one bulk run at 12.6 ms) and
  10.3-10.4 ms against 10.5-10.7 ms at 16. With the elastic budget, which grew
  the tier to 79-83 MiB, it used 2.7-2.9 ms against 3.2-3.5 ms at k = 10 and
  3.5-4.0 ms against 4.6-5.0 ms at k = 100, at either connection count. A
  window loads its essential blocks up front, so a term that leaves the
  essential set inside a window may have one block loaded that the 3.7 loop
  would not have read. In the test corpus a query fetched at most 11 % more
  blocks than the loop, and every `k` fetched fewer in total. Behind a store
  with 20 ms added latency, 200 cold queries took a median 31.0 / 23.6 s.
  nDCG@10 stays 0.5718 and every query's top-10 hits and scores are identical.
- Search workspace: a search no longer waits for its read-ahead. The
  bytes it cannot do without (one page of each kind, the posting cursors'
  current blocks and windows, a 1 MiB MaxScore fetch round, heaps, filters)
  are still reserved through the fair queue, up to the statement's deadline;
  vector batches and re-rank waves beyond one page, VG6 scan waves beyond one
  page, MaxScore fetch rounds beyond 1 MiB and the first posting round are
  taken only from workspace that is free at that moment, never from the
  pool's last planning share, and the segments of one index search
  (`search.vector`, `search.bm25`, each leg of `search.hybrid`) hold at most
  one planning share of read-ahead together. A trimmed grant runs smaller
  batches; results are identical. `NAMIDB_SEARCH_READAHEAD_WAIT=1` restores
  3.7's waiting. The MaxScore fetch-round reservation is also capped by what
  the query's posting lists hold in all (a short-list query reserved up to
  32 MiB it could never fill).
- New metrics: `namidb_search_workspace_readahead_trimmed_total`,
  `namidb_search_workspace_readahead_bytes_total{kind="wanted"|"granted"}`,
  the histogram `namidb_search_workspace_wait_seconds` (waits for required
  bytes), and the histogram `namidb_search_hybrid_seconds{part="dense"|
  "sparse"|"hydrate"|"total"}`.
- Measured: 200,000 NQ passages with 768-d Cohere embeddings, engine on
  2 CPUs (256 MiB workspace, 768 MiB cache), store behind 20 ms added
  latency, 60 s of 8 closed-loop `search.hybrid` (k = 40) next to one
  closed-loop 60-term `search.bm25`, two interleaved runs each on a loaded
  shared host (before / after this change): contended reservations 35-39 %
  / 0 %, hybrid 5.2-6.0 / 6.9 statements/s, hybrid p50 1.33-1.49 / 1.02-1.07
  s, 60-term BM25 p50 2.25-2.46 / 1.52-1.78 s; one hybrid alone reserved
  110 / 93 MiB at its peak. With `NAMIDB_SEARCH_READAHEAD_WAIT=1` the same
  run still had 11 % contended reservations (7 s of waiting) at about the
  same throughput: on 2 CPUs the CPUs, not the pool, bound once the
  reservations fit. Every hybrid, vector and BM25 result was identical.
  At the big-set size (825,000 synthetic documents with 768-d
  vectors and about 900-word bodies, engine on 12 CPUs, a 2 GiB workspace, a
  local file store, 60 s runs), a 70/30 BM25/hybrid mix at 64 connections had
  0 contended of 114,932 reservations and no waits, trimmed read-ahead 8,041
  times (89 % of the wanted bytes granted), peaked at 99.6 % of the workspace
  and kept the engine 99 % busy (313 BM25 and 132 hybrid statements/s); BM25
  alone at 64 connections had 0 contended of 247,271 at 94 % busy. Charging a
  cached block once per statement and resident scan pages without a
  reservation were therefore not needed there. A run started right after the
  bulk load is not counted: 31,500 unflushed documents sent every full-text
  read to the exact scan until the early flush finished, and its statements
  failed with memory pressure meanwhile. With the shared analysis of
  unflushed documents (see **Fixed**), two runs of that scenario (31,500
  extra documents, a restart, then the mix at 64 connections for 60 s)
  had 5 errors in 22,836 statements and 55 in 20,231 (memory pressure,
  overloaded read slots and client timeouts, most in the last 10 s; those
  runs also had 25 and 23 searches that outgrew their memory model and fell
  back to the exact scan, see **Fixed**, and the run with no extra
  documents had neither), against 627 answers and repeated memory-pressure
  refusals on 3.7.0.
- Range cache: with an NVMe tier, the RAM reserved for Foyer's
  persistent index now follows what the index holds (128 bytes per entry or
  the measured tables, plus a quarter, plus 64 MiB, never more than the
  full-device bound) and the RAM page tier is resized as the device fills.
  3.7 always reserved the bound for a device full of its smallest entries,
  which took 6.7 GB of a 15.4 GB assignment for a 3.4 TB device holding
  28 GB. Measured with a sparse 512 GiB device, 4 GiB cache maximum and a
  1.5 GiB range request: RAM page capacity 0.47 GiB instead of 0.30 GiB
  (index reservation 64 MiB instead of 270 MiB).
  `NAMIDB_NVME_CACHE_INDEX_RESERVATION=full` restores 3.7. A device whose full bound and buffers would
  take more than half of the range assignment is lowered at start (3.7 only
  when they did not fit at all), with a warning naming the settings.
  New gauges: `namidb_range_cache_bytes{tier="ram",
  kind="persistent_index_full_estimate"}` and
  `namidb_range_cache_nvme_index_entries`; `kind="persistent_index_estimate"`
  is now the reservation in effect.
- Range cache: the default range-page request is the larger of 1.5 GiB
  and a quarter of `NAMIDB_CACHE_MAX_BYTES` (3.7: 1.5 GiB whatever the
  maximum). At a 16 GiB maximum with a sparse 512 GiB device the range
  assignment is 3.25 GiB instead of 1.22 GiB and the RAM page capacity
  3.16 GiB instead of 0.19 GiB. An explicit
  `NAMIDB_RAM_PAGE_CACHE_MAX_BYTES` is kept.
- Range cache: counters. A read too small for the device that is
  served from the device-sized span around it is now a `disk_hit` (3.7
  counted it as a miss and an object-store fetch, so
  `namidb_range_cache_lookups_total{outcome="disk_hit"}` read 0 on graph
  workloads while the device answered half the misses);
  `namidb_range_cache_remote_fetches_total` counts one per object-store read
  (reads that join a span or coalesced run another read is fetching are
  misses, not fetches); a coalesced read no longer counts its lookup twice.
  On a graph read run behind 20 ms store latency (second pass, 256 MiB
  cache maximum, 4 GiB device), 3.7 reported 15,213 remote fetches and
  10,092 disk hits for 206 object-store range reads; 3.8 reports 177 remote
  fetches for 177 reads and 24,923 disk hits.
- Range cache: the RAM tier evicts with S3-FIFO over up to 64 shards,
  except a tier under 256 MiB in front of a local store, which keeps LRU
  (3.7: LRU over 8 at every size; see **Breaking and behaviour changes**
  for why). A hit takes the shard's read lock instead of its write
  lock, and a small probation queue keeps pages read once from pushing out
  pages read again. Graph point reads with the working set resident (2 GiB
  cache maximum, 16 cores, 64 connections): 65,000-66,000 statements/s at
  0.223-0.226 ms CPU per statement against 64,000-64,700 at 0.233-0.235 ms
  for 3.7, p99 of a person's friends 3.5 ms instead of 4.4 ms; the same
  build with LRU over 8 shards gave 64,200 at 0.235 ms. In the other warm
  phases the gain is within run-to-run variation (two runs a side). With a
  RAM tier much smaller than the working set (256 MiB maximum, every
  statement waiting on the store) 3.8 was slower than 3.7 in every phase of
  both runs, by 0.3-4.5 % statements/s (e.g. 498.6-501.6 against
  507.0-510.8, and 483.0-493.3 against 495.5-500.3), with 0.5-6 % more
  object-store reads per statement. The cause is the cache-budget floors
  below, which shrink the range tier from 41.9 to 38.8 MiB at that maximum,
  not the eviction policy: at that size LRU over 8 shards was 0-4.7 %
  behind S3-FIFO over 64 per phase (one LRU run against the first S3-FIFO
  run; 2.3-4.3 % against the second). In front of an object store, as in
  this run, the default keeps S3-FIFO at every tier size (see **Breaking
  and behaviour changes**); with `NAMIDB_RANGE_CACHE_EVICTION=lru` this
  graph read gave 480.5 / 474.3 statements/s in the second and third warm
  phases over 8 shards and 485.3 / 474.9 over 64, against 498.6 / 483.0
  with S3-FIFO and 507.0-510.8 / 495.5-500.3 for 3.7 (one LRU run each). On the
  same graph set over a local store at that maximum (a 1 GiB engine; three
  passes of 12,000 statements at 16 connections; two runs of each build)
  LRU kept S3-FIFO's hit ratio and store reads: in the repeated pass
  0.716-0.719 of the lookups hit and 4.04 range reads went to the store
  per statement, against 0.721-0.722 and 4.02-4.04 with S3-FIFO and
  0.654-0.655 and 5.19 for 3.7.0. That run was bound by its client (about
  6,500-6,950 statements/s for every build), so it compares reads, not
  time. `NAMIDB_RANGE_CACHE_EVICTION=lru` and
  `NAMIDB_RANGE_CACHE_SHARDS=8` restore 3.7.
- Cache budget: when the tier requests do not fit
  `NAMIDB_CACHE_MAX_BYTES`, the proportional split now keeps each tier at a
  working floor (or its own smaller request): SST bodies and edge readers
  `min(128 MiB, max/16)`, SST metadata and bloom filters `min(64 MiB,
  max/32)`, the path registry `min(32 MiB, max/64)`, decoded search indexes
  `min(256 MiB, max/8)`; the rest is shared by the other tiers. An explicit
  budget below its floor is kept, with a warning (a floor never overrides
  an operator's value). At small maxima the floors come out of the other
  tiers: at a 256 MiB maximum the range pages get 38.8 MiB instead of
  41.9 MiB, which cost 0.3-4.5 % statements/s (0.5-6 % more object-store
  reads per statement) on an I/O-bound graph read at that maximum (range
  cache entry above). New metrics:
  `namidb_cache_tier_floor_bytes{tier}`, `namidb_cache_tier_below_floor{tier}`
  and `namidb_cache_tier_oversize_rejections_total{tier}` (entries a tier
  refused because one entry was larger than the tier), the last also as
  `oversize_rejections` in the cache-tier stats.
- NVMe tier: reads smaller than a device entry (posting blocks of
  about 5 KB, 16 KiB vector re-rank pages, index pages, node records) are
  backed by aligned device extents. Each object is cut into extents of
  `NAMIDB_NVME_CACHE_EXTENT_BYTES` (default 64 KiB, the last one also takes
  the tail); a small read that misses RAM is served from its extent(s) on
  the device, read without admitting the extent to the RAM tier, and a
  store read of small entries is widened to extent boundaries (at most one
  extent on each side) and writes the extents of the entries it fetched to
  the device only. 3.7 used the device only for exact small reads, through
  spans widened around each read (a read across a 64 KiB boundary got a
  128 KiB span holding the same bytes again) that were read through the RAM
  tier and evicted right after; coalesced posting-block reads and coalesced
  fine-page re-rank reads never used the device, so after every RAM
  eviction and every restart they went back to the object store. Measured
  with 200,000 NQ passages and their Cohere embeddings, the store behind
  20 ms, a 4 GiB device and a 59 MB RAM range assignment (16 cores, 16
  connections, two runs each, warm pass / pass after a restart): BM25
  169-191 / 174-195 statements/s became 849-855 / 753-856 (object-store
  GETs per statement 4.0-4.5 to 0), vector k=10 127-131 / 128-130 became
  325-327 / 318-320 (GETs per statement 39 to 0; p50 116 ms to 48 ms, CPU
  per statement 7.0-7.2 ms to 4.0 ms), hybrid k=40 34-35 / 33-36 became
  66-71 / 66-68 (GETs 141 to 0). The cost is device bandwidth: a 16 KiB
  page served from the device reads its 64 KiB extent (the vector run read
  about 1 GB/s from the device). `NAMIDB_NVME_CACHE_SMALL_ENTRY_EXTENTS=off`
  restores 3.7. New counter `namidb_range_cache_extent_lookups_total{outcome}`.
  Warm-up spans are now written as extents too, so the warm-up spans a 3.7
  device holds are not read again after the upgrade (one re-fetch). A
  RAM-only cache is unchanged (in the same cell without a device, BM25
  varied from 190 to 640 statements/s between runs of either build; vector
  and hybrid were within 5 %).
- NVMe tier: a restart no longer loses device entries. Foyer's block
  engine took an entry's sequence number before handing it to its flusher,
  so two threads could deliver entries out of sequence order, and recovery,
  which stops reading a block at the first lower sequence, dropped every
  entry after that point in the block. Eight threads writing 192 entries
  lost 18 to 110 of them in each of 40 restarts; with the vendored
  foyer-storage now taking the sequence and submitting under one lock per
  flusher, none in 80. The 3.7 test of small reads after a restart, which
  failed about one run in ten, passed 100 of 100 runs alone and 240 of 240
  with twelve at once. Two caches in one process also no longer share a
  small read's store fetch: the cache that led it wrote the bytes to its own
  device only, so the other went back to the store after an eviction or a
  restart (in 3.7.0 too; it took caches over stores holding the same paths
  and versions, as the tests of one process do).
- Counters: ranged GETs of coalesced fine-page runs (vector re-rank)
  are now counted in `namidb_object_store_reads_total{path="range"}` (3.7
  left them out: the vector run above showed 0 GETs per statement against
  39 real ones), and a coalesced posting-block read counts a block's lookup
  once and a span's GET as one store fetch.
- Filtered vector search: the first filtered search for each filter
  value after a restart no longer reads the filter's column over the whole
  label. In 3.7 a filter's exact member set was built from that column the
  first time a value was seen on a process, inside the statement and its
  deadline. Concurrent statements read the same column side by side, and a
  statement that timed out threw its half-built set away; on the labels of
  a three-node load test of 3.7.0 this read outlasted the 30 s statement
  timeout. Three changes:
  - A filter the vector index decides natively (every conjunct a String/Bool
    equality or `IN` on a property the index keeps postings for,
    `groups_native == Some(true)`) is answered without the set, which only
    re-checked native hits. Hydrated rows are still checked against the
    filter. If a native round under-fills and the member scan is needed, the
    set is built then. More than `NAMIDB_VECTOR_NATIVE_DELTA_HYDRATE_MAX`
    (default 4096) unflushed rows keep the set.
    `NAMIDB_VECTOR_NATIVE_SKIP_MEMBERSHIP=0` (or
    `NAMIDB_VECTOR_FILTER_LEGACY=1`) restores 3.7.
  - Any other set over the flushed corpus is built once per process on a
    background task, single-flight per node-data lineage, filter and
    watermark. At most `NAMIDB_FILTER_MEMBERSHIP_BUILDS_MAX` (default 2)
    builds read at once, each with its own memory account and a deadline of
    `NAMIDB_FILTER_MEMBERSHIP_BUILD_TIMEOUT` (default 300 s). Statements wait
    for the build only until their own deadline. A statement that times out
    leaves the build running, so the next statement is answered from it.
    Closing the namespace cancels the builds. The property-index seek still
    runs first. Where it declines, a single String/Bool equality or `IN`
    filter reads its column once as a partition of the property, which holds
    every value's members (`NAMIDB_FILTER_PARTITION_MAX_VALUES`, default
    1024, within `NAMIDB_FILTER_CACHE_MAX_BYTES`), so a 64-value tenant column
    costs one read instead of 64. A kept set whose carry runs past the carry
    wait is answered by whichever finishes first, the carry or a build of the
    new corpus. In 3.7 the statement read the column itself. Builds wait
    in a bounded queue (`NAMIDB_FILTER_MEMBERSHIP_QUEUE_MAX`, 64, and
    `NAMIDB_FILTER_MEMBERSHIP_QUEUE_MAX_PER_NAMESPACE`, 16) and start in
    arrival order, their deadline counting from the queue; past the bound
    a statement reads its filter set itself, as in 3.7, and a build is
    cancelled when every statement waiting for it has gone.
    `NAMIDB_FILTER_MEMBERSHIP_BACKGROUND=0` restores 3.7.
  - At open, after the existing warm-up and in the background, the
    partition of every vector index's native filter properties is built
    (`NAMIDB_WARM_FILTER_SETS`, labels up to
    `NAMIDB_WARM_FILTER_SETS_MAX_ROWS`, default 2,000,000).

  Answers are unchanged: the tests compare every route with the exact member
  scan, flushed, with unflushed writes and after compaction, for
  `search.vector` and the hybrid dense leg.

  Measured against a store with 20 ms added latency, using
  450k `:Doc` nodes with 768-d embeddings and a 64-value skewed `tenant`
  property that the vector index filters natively. The smallest tenant is
  about 1 % of the label, so every seek declines. The engine ran on 16 cores
  with a 2 GiB cache and a 30 s statement timeout.

  | Measure | 3.7 | 3.8 default | 3.8, skip off |
  |---|---|---|---|
  | First 90 s after a start (16 connections, 30 % filtered): filtered p99 / max | 1411 / 2982 ms | 618 / 729 ms | 625 / 749 ms |
  | Same run: column reads | 80 | 0 | 0 (warm partition) |
  | Same run: engine CPU | 152 s | 77 s | 76 s |
  | First sighting of each of the 64 tenants, after a restart and 30 s of unfiltered warm-up: p50 / max | 1083 / 1958 ms | 134 / 206 ms | 132 / 206 ms |

  Without the open-time warm-up, 15 of the first 16 statements joined one
  partition build, and the 64 values cost one read (max 2.7 s once, then
  p99 723 ms). With every 3.8 switch off, the same binary measured like
  3.7. `NAMIDB_PROJECTION_SCAN_FANOUT=32` did not shorten the 3.7 column
  read (first-sighting p50 1081 ms). New series:
  `namidb_filter_membership_skipped_total{reason}`,
  `namidb_filter_membership_builds_total{outcome}`,
  `namidb_filter_membership_partition_total{outcome}`,
  `namidb_filter_membership_warm_total{outcome}` and the gauge
  `namidb_filter_membership_builds{state}`.
- Elastic cache budget: the cache tiers inside
  `NAMIDB_CACHE_MAX_BYTES` now lend unused room to a tier that is full and
  missing. In 3.7 each tier kept a fixed share: in the 3-node load test's
  text cell, 17 GiB of the 24 GiB cache maximum sat idle,
  most of it in the empty node-view and CSR shares, while the range tier was
  full. A governor thread moves at most 2 % of the maximum per second
  (`NAMIDB_CACHE_REBALANCE_MS`) between the RAM range pages, decoded
  full-text blocks, node views and CSR adjacency. Only free room is lent, never below a quarter of a tier's
  planned share, and a lender keeps the room its entries would fill to
  85 % at their peak of the last 30 s (below the 90 % that makes a tier
  full; the window spans several dead-generation sweeps, so a tier whose
  superseded node views are dropped every 5 s is not lent out on each dip
  and taken back on each regrowth, evicting range pages every few ticks).
  A lender whose entries grow to fill what it kept and that misses, or
  that refuses a CSR that fits its planned share, takes its share back
  before any other tier borrows (whatever the borrower's misses), and only
  what brings its fill back to 85 %, at most a step, so nothing it takes
  back is lent again on the next tick. Lending alone never makes a lender
  full, so it is not hungry again until its entries grow, and the targets
  settle instead of oscillating. A CSR refused while its tier was lent out is built again once
  the room is back, and the tier is not lent below it again. The sum never exceeds the
  plan. The SST, search-index, index-page, label-member and projected-read
  tiers keep their fixed shares. `NAMIDB_CACHE_ELASTIC=off` restores the
  fixed 3.7 tier shares, not the 3.7 replica node-view sizing (below).
  Also new:
  - Idle ageing (`NAMIDB_CACHE_IDLE_SECS`, default 900, `0` off): node views,
    decoded text blocks and CSRs unused for the period are evicted while the
    tier holds more than a quarter of its share. The range RAM tier's target
    drops by a tenth of its share per idle period, to that quarter, while it
    misses at most one lookup in a thousand.
  - Node views of superseded node-data generations are dropped by a sweep
    every `NAMIDB_NODE_CACHE_DEAD_SWEEP_SECS` (default 5, `0` off). Every node
    commit moves later snapshots to a new generation, so their views are read
    again, and 3.7 kept the old ones until capacity eviction.
  - Under memory pressure the watchdog first sheds part of these tiers (least
    valuable first, at most half of each) and clears every cache only if that
    is not enough (`NAMIDB_CACHE_RECLAIM_SHED=0` restores 3.7).
  - A replica process no longer creates the process-wide node-view cache. Its
    followers' private caches divide the node-view share inside the maximum
    (`replica_node_views` now reports `budget="cache_max"`). In 3.7 each
    follower took a share on top of the maximum. No switch restores that
    per-follower sizing (`NAMIDB_CACHE_ELASTIC=off` does not); only the 3.7.0
    image does. A replica process always runs the governor thread, and a
    follower sizes the private caches again right after it replaces its own
    (a cache shed, an identity reset), so a replaced or closed follower's
    part goes back to the others at once or within a tick once nothing holds
    it.
  - `NAMIDB_SEARCH_HYDRATE_PROJECTED=1` (opt-in) makes id-only search
    (`RETURN node.id`) try the projected property route before whole
    records. It stays off: on the set below the route declined every top-k
    chunk, and the attempt cost 2-7 % of engine CPU.

  Measured against a store with 20 ms added latency: 200k NQ
  passages paired with 768-d Cohere embeddings, FULLTEXT and VECTOR indexes, a
  1 GiB cache with a RAM-only range tier, the engine on 16 cores, 16
  connections, 40 s per kind after a warm pass. Before is the build
  before this change.

  | Measure | before | 3.8 | 3.8, `NAMIDB_CACHE_ELASTIC=off` |
  |---|---|---|---|
  | BM25: statements/s, p99, GETs per statement | 1678, 74.5 ms, 0.101 | 4184, 20.5 ms, 0.019 | 1555, 78.3 ms, 0.110 |
  | Vector: statements/s, p99, GETs per statement | 183, 175 ms, 27.4 | 403, 85.9 ms, 10.6 | 166, 191 ms, 27.5 |
  | Hybrid: statements/s, p99, GETs per statement | 46.0, 804 ms, 106.5 | 71.1, 418 ms, 71.3 | 43.7, 823 ms, 107.1 |
  | Tier targets after the run: range pages / text blocks / node views / adjacency | 163 / 25 / 268 / 58 MB (fixed) | 329 / 87 / 84 / 15 MB | 163 / 25 / 268 / 58 MB |

  The governor moved 231 MB in the warm pass, mostly from the node-view and
  CSR shares, which this workload barely used, to the range and text tiers.
  Store reads per statement fell by 81 % for BM25 and by 61 % for vector
  search. With the switch off the binary measured within 10 % of before
  (single runs).

  Superseded generations: 20,000 `:Item` nodes, one 50-node `SET` and then
  3 s of 8-thread reads of the whole label, 40 rounds. Before, the node-view
  tier filled to its 268 MB share by round 8 and stayed full. With the 5 s
  sweep it held 64-128 MB, and RSS peaked at 807 MB instead of 1144 MB (796
  instead of 976 MB at the end). Reads were 274 statements/s over rounds
  11-40, against 270 before. With a 30 s sweep the tier borrowed from the
  idle range and text tiers, grew to 394 MB and stayed full, which is why
  the default is 5 s. Idle ageing with `NAMIDB_CACHE_IDLE_SECS=60`,
  after the warm pass and 150 s idle: decoded text blocks went from 82 to
  6 MB, node views from 82 to 67 MB and the range target from 329 to 313 MB.
  RSS fell by 191 MB, against 178 MB before with nothing evicted, so most of
  the RSS drop is the allocator's, not the eviction's. New series:
  `namidb_cache_tier_target_bytes{tier}`,
  `namidb_cache_governor_moves_total`,
  `namidb_cache_governor_moved_bytes_total`,
  `namidb_cache_governor_idle_decays_total`,
  `namidb_cache_governor_idle_evicted_entries_total`,
  `namidb_cache_governor_idle_evicted_bytes_total`,
  `namidb_node_cache_dead_generation_entries_total`,
  `namidb_node_cache_dead_generation_bytes_total`,
  `namidb_cache_governor_shed_bytes_total` and
  `namidb_memory_reclaim_passes_total{outcome="shed"}`.

- Vector search: an opt-in probe of a vector index with RaBitQ codes,
  `NAMIDB_VECTOR_PROBE_FLOOR_ROWS=fast`, for a search of fewer than 32
  neighbours: a floor in rows, calibrated on the real Cohere 200k x 768 set
  (1,000 queries, exact top-100) against recall@10 at `k = 10`: at least
  28,000 rows of the nearest leaves at `ef = 64`, scaled with `ef` both
  ways, never wider than 3.7's 128-leaf floor. A search of 32 or more
  neighbours keeps 3.7's 128-leaf width: at 28,000 rows recall@k fell to
  0.960 at `k = 32`, 0.953 at `k = 50` and 0.949 at `k = 64` (with 3.7's
  width: 0.977, 0.973, 0.971). A filtered search asks the index for an
  over-fetch of its `k` (8x on its first round), so most filtered searches
  keep 3.7's width. The row floor was not calibrated on a larger,
  production-shaped set. An earlier 3.8 build made it the default, together with the `half`
  first exact re-rank wave (`4k` plus every candidate whose bound reaches
  the `k`-th estimate, for `k >= 32`; 3.7's `8k` below). The release
  verification measured that default less accurate than 3.7.0, so 3.8.0
  ships 3.7's probe floor and first wave as the default and the faster
  setting stays available as `NAMIDB_VECTOR_PROBE_FLOOR_ROWS=fast
  NAMIDB_VECTOR_RERANK_FIRST=half` (see the measurement below). Single
  thread (`rabitq-eval`, warm p50 on one core of a test machine), 3.7's
  probe and wave against `fast` with `half`, recall@k and time: `k = 10`
  0.984 / 1.08 ms against 0.971 / 0.87-0.88 ms, `k = 20` 0.981 / 1.36 ms
  against 0.964 / 1.13-1.17 ms, `k = 50` 0.975 / 2.20 ms against 0.973 /
  1.61-1.63 ms, `k = 100` (recall@100) 0.967 / 3.44 ms against 0.965 /
  2.35-2.39 ms. An `ef` below 64 narrows this probe only with
  `NAMIDB_VECTOR_EF_NARROWS_PROBE=1`. An int8-only base and `NAMIDB_VECTOR_MIN_NPROBE` keep the
  page floor.
- Vector search defaults (release verification): through the server on
  the Cohere 200k x 768 set (1,000 queries, exact top-100, `ef` 64),
  recall@k at each `k` (the answers over one index are deterministic: two
  runs of a setting gave the same rows):

  | Search | 1 | 5 | 10 | 20 | 31 | 32 | 50 | 100 |
  | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
  | Over the index 3.7.0 built: | | | | | | | | |
  | 3.7.0 image | 0.9890 | 0.9866 | 0.9828 | 0.9810 | 0.9790 | 0.9788 | 0.9752 | 0.9682 |
  | 3.8.0 default (3.7 probe and wave) | 0.9890 | 0.9866 | 0.9828 | 0.9810 | 0.9790 | 0.9788 | 0.9752 | 0.9682 |
  | an earlier 3.8 build's default, now `fast` + `half` | 0.9800 | 0.9744 | 0.9697 | 0.9640 | 0.9597 | 0.9771 | 0.9736 | 0.9667 |
  | `fast` with the 3.7 wave | 0.9800 | 0.9744 | 0.9697 | 0.9640 | 0.9597 | 0.9788 | 0.9752 | 0.9682 |
  | `half` with the 3.7 probe | 0.9890 | 0.9866 | 0.9828 | 0.9810 | 0.9790 | 0.9771 | 0.9736 | 0.9667 |
  | a floor of 38,000 rows, 3.7 wave | 0.9880 | 0.9852 | 0.9812 | 0.9786 | 0.9763 | 0.9761 | 0.9725 | 0.9648 |
  | a floor of 36,000 rows, 3.7 wave | 0.9870 | 0.9832 | 0.9793 | 0.9762 | 0.9737 | 0.9736 | 0.9694 | 0.9609 |
  | Each over its own index (mean of seven loads): | | | | | | | | |
  | 3.7.0 image | 0.9883 | 0.9856 | 0.9834 | 0.9800 | 0.9780 | 0.9779 | 0.9746 | 0.9671 |
  | 3.8.0 default | 0.9899 | 0.9865 | 0.9841 | 0.9805 | 0.9781 | 0.9779 | 0.9742 | 0.9664 |

  Over 3.7.0's index the 3.8.0 default returned exactly 3.7.0's rows in
  3.7.0's order for every query at every `k`, and 3.7.0 over 3.8.0's index
  exactly 3.8.0's, so what still differs between the two versions over
  their own indexes is the index each builds, not the search (a single
  load of either version varied by up to 0.009 at `k = 1` and 0.0035 at
  `k = 100`). The Neo4j HNSW index measured recall@10 0.9552 at `k = 10`
  and recall@100 0.9415 at `k = 100` on this set in a three-node load
  test of 3.7.0. Every row floor tried lost more than 0.002 at some `k`
  under 32, so no row floor is the default. `NAMIDB_VECTOR_FASTSCAN=0`
  returned exactly FastScan's rows at every `k` (1,000 of 1,000 queries,
  with the `fast` probe and with the page floor). On small stores (the first
  20,000 and 40,000 Cohere rows, and 40,000 and 300,000 of the
  8-dimension rows of the data-safety test, 300 queries each) the default
  answers as 3.7.0 does: every answer exact while the rows are still in
  the flat tail, and over a built base the same rows as 3.7.0 over the
  same index. The `half` wave did not: over the first 20,000 Cohere
  rows, which the page floor probes whole, it returned the exact top 32
  for 91 % of queries against 99.7 %, and on the 40,000-row 8-dimension
  store it missed neighbours at `k >= 32` that 3.7.0 returns. Queries per
  second at 1 / 16 / 64 connections and CPU per statement (a test machine,
  engine pinned to 12 cores, load generator on 4 others, local store,
  20 s per point after a 10 s warm-up, two runs each unless noted; the
  3.8 rows over the index 3.7.0 built):

  | Build and setting | `k = 10` q/s | CPU ms | `k = 100` q/s | CPU ms |
  | --- | ---: | ---: | ---: | ---: |
  | 3.7.0 image (four runs, own index) | 187-198 / 2,097-2,196 / 2,146-2,246 | 5.05-5.41 | 91-94 / 1,024-1,064 / 1,030-1,086 | 10.6-11.4 |
  | an earlier 3.8 build's default (three runs over its own index, one over 3.7.0's) | 699-734 / 7,309-7,787 / 7,710-8,152 | 1.34-1.43 | 267-275 / 2,534-2,740 / 2,801-2,913 | 3.63-3.89 |
  | 3.8.0, `fast` + `half` | 713-746 / 7,562-7,856 / 7,884-8,496 | 1.30-1.40 | 264-280 / 2,680-2,791 / 2,891-2,990 | 3.56-3.85 |
  | 3.8.0 default | 639-643 / 6,431-6,900 / 6,935-7,230 | 1.53-1.61 | 215-224 / 2,121-2,165 / 2,261-2,316 | 4.45-4.92 |

  The 3.8.0 default answers 2.9-3.4x the queries of 3.7.0 at `k = 10` and
  2.0-2.5x at `k = 100`, with the same answers over the same index; the
  opt-in answers 9-23 % more than the default at `k = 10` and 18-32 % more
  at `k = 100`.

- Vector search: the leaf centroids every probe ranks are scored from a
  table built at open with each leaf's code norm stored, so a cosine ranking
  computes one dot product per leaf instead of a dot product and a norm (same
  scores and order as before): 134 to 106 us per query on Cohere 200k.
- Statement costs: a read statement's CPU time (its own thread) and
  its waits for search workspace, object-store read permits and a pinned
  object's per-object read gates (16 ranged, 128 small reads in flight) are
  measured per statement. `"stats": true` on a single read statement returns
  them in a `namidb-statement-stats` response header (`cpu_us`,
  `workspace_wait_us`, `store_wait_us`, `object_gate_wait_us`); every read
  statement is observed in `namidb_read_statement_cpu_seconds` and
  `namidb_read_statement_wait_seconds{kind}`, and gate waits in
  `namidb_range_object_gate_wait_seconds{gate}`. The waits follow the
  statement into the range-cache fetch it started and into the hybrid's
  second-thread leg.
- Measured end to end through the server: 200k Cohere 768-d vectors
  and 200k NQ passages, engine on 16 arm64 cores with the settings of a
  three-node load test of 3.7.0, object store behind 20 ms, load generator on 8 other
  cores, 30 s per point after a 60 s warm-up, the same data loaded by each
  build. Queries per second at 1 / 16 / 64 connections (two runs each, one
  for the last row; `search.vector` `k = 10` `ef` 64, `search.text`
  `k = 10`):

  | Build | Vector q/s | Vector CPU ms / statement | Text q/s | Text CPU ms / statement |
  | --- | ---: | ---: | ---: | ---: |
  | 3.7.0 image | 189-200 / 2,832-2,924 / 2,936-3,041 | 5.0-5.3 | 349-367 / 3,850-3,948 / 4,858-4,886 | 2.7-3.2 |
  | an earlier 3.8 build, before the leaf table and row floor | 593-643 / 7,946-7,966 / 9,241-9,347 | 1.5-1.7 | 485-487 / 5,379-5,393 / 6,631-6,800 | 2.1-2.2 |
  | an earlier 3.8 build with the row floor and `half` (now the opt-in `fast` + `half`) | 737-773 / 9,568-9,574 / 10,872-10,946 | 1.28-1.35 | 490-494 / 5,297-5,495 / 6,801-6,810 | 2.0-2.2 |
  | the same with the 3.7 probe and wave (the 3.8.0 default) | 659 / 8,256 / 9,371 | 1.50-1.58 | 442 / 5,159 / 6,635 | 2.2-2.3 |

  NQ nDCG@10 0.5718 and recall@100 0.8847 through the server for the 3.7.0
  image and for 3.8 with either probe (1,000 queries, `k = 100`). The
  statement-cost accounting showed no measurable cost (two 3.8 builds that
  differ only by it and the leaf table). The search workspace was never contended at 64
  connections (`namidb_search_workspace_reservations_total{outcome="contended"}`
  0 in every run).

- **Correlated subqueries and `OPTIONAL MATCH` do repeated work once.**
  - The hash join that answers a whole-pattern `OPTIONAL MATCH` evaluates
    the leading `WHERE` predicates that read only the pattern's own
    variables (and parameters) once per matched row on its build side,
    instead of once per (input row x matched row) pair. Two chained
    `OPTIONAL MATCH` over the same 700 neighbours with a filtered second
    one (`... OPTIONAL MATCH (l)-[:T]->(b) WHERE b.num <= 2`) no longer
    evaluates the filter 490,000 times. A predicate that errors on a
    matched row still raises the error of the row-by-row path.
  - Correlated `CALL (x) { ... }` subqueries, `COUNT { }`, `COLLECT { }`,
    pattern comprehensions moved out of expressions and whole-pattern
    `OPTIONAL MATCH` subplans that run concurrently
    (`NAMIDB_APPLY_CONCURRENCY` > 1, the default) now run once per distinct
    value of the variables they import and reuse that answer for the other
    rows, as the one-at-a-time loop already did through the statement memo
    (`NAMIDB_SUBQUERY_MEMO=0` turns the reuse off). Rows are returned in
    the same order, and a row past a `LIMIT` never raises an error.
  - A whole-pattern `OPTIONAL MATCH` imports only the outer variables its
    pattern and `WHERE` name, so rows that differ only in a variable the
    pattern never reads share one answer.
  - The hash join and the id-only chain walk of `OPTIONAL MATCH` also run
    under a `LIMIT` (they stop at the limit, like the row-by-row path).

- **Node values are charged once to the per-query memory budget.**
  A node value shared by many rows (an expansion's input node, the same
  node in every row after an `UNWIND`, a `collect()` list or a cross
  product) was charged in full to every row that held it, so statements
  far below the real memory they used were refused with 413
  `query_memory_limit` or 503 `memory_pressure`. Now each node is charged
  once, when the statement first sizes it, and credited when its last
  holder drops it; the holders count only their reference. The cross
  product's up-front check also counts one binding map per output row
  instead of a whole left row plus a whole right row. Measured on a local
  build with a 1 GiB per-query budget: `MATCH (a:E),(b:E) RETURN count(*)`
  over 200 nodes with 1,024-float lists went from 413 (2.7 GB estimated)
  to an answer with a 44 MB estimated peak; 10,000 rows holding one node
  with a 1 MiB property (sorted or collected) from 413 to 3-9 MB; the
  900 x 1,100 node cross product from 413 (2.6 GB) to an answer (734 MB
  estimated, 268 MB resident growth). The HTTP response still charges
  every row's copy of a node, since the JSON body copies it, and the
  statement memo, the columnar aggregate's endpoint memo and
  `NodeSimilarity`'s byte cap keep their per-holder sizes.
  `NAMIDB_NODE_CHARGE=holder` restores the 3.7 rule. Charging and
  crediting a node no longer touches anything shared: a node carries an
  8-byte ticket of its statement's ledger instead of a reference-counted
  pointer to it, and its charge and credit are added to a per-thread
  delta that reaches the ledger's shared counter only every 64 KiB either
  way (`NODE_LEDGER_FLUSH_BYTES`), when the thread moves to another
  statement, and when it exits. Before, every node made four atomic
  updates of one shared cache line (the pointer's reference count up and
  down, the charge, the credit): an earlier 3.8 build made node-heavy reads
  slower than 3.7.0 (on one LDBC SF1 store, paired with 3.7.0 on the same
  cores, IC6 6% and IC12 7% slower), and with the per-node updates made
  relaxed IC12 was still 2.2-2.9% slower on every store layout and IC6
  1.1% in the last paired rounds, while `NAMIDB_NODE_CHARGE=holder` was
  2% faster than 3.7.0 on IC12. A test counts the shared updates: 100,000
  nodes built, sized and dropped under a budget now make at most two per
  64 KiB of node heap (charges and credits) instead of 200,000. The
  ledger a statement checks is exact for the thread that checks it and
  misses less than 64 KiB per other thread that charged it (a statement
  runs on its worker and the threads of its parallel legs, which flush
  when they end); refusals still trip within one check step
  (`METER_FLUSH_BYTES`, 256 KiB) plus that. The first sizing of a node
  (every node built) brings its charge up to its size with a plain load
  and store instead of a compare-and-swap, which cost about 5 ns per
  node: in a
  release microbenchmark (50,000 nodes built, sized and dropped per round,
  one core of the build host, three runs, the second of two alternations
  in each) the default rule went from 6.6-8.0 ns per node over `holder`
  (about 1.2-1.4%) to -0.4 to 2.7 ns. Two threads sizing the same new
  shared node at the same moment may both charge it: the statement's
  ledger is then over-counted by that node until the statement ends, and
  still below the per-holder rule. A node sized again after an in-place
  change keeps the compare-and-swap, so threads sizing it at once credit
  a shrink once (a test shrinks a shared node and sizes it from 8
  threads, 300 rounds). A ledger slot is identified
  by a 24-bit generation that moves on with every statement that uses
  the slot, so a late credit of an ended statement is dropped; a slot
  whose generation would wrap (after 16,777,216 statements on it, under
  five hours at 1,000 statements a second one at a time) is retired
  instead of reused, so such a credit can never land on a later
  statement (a test drives 2^24 + 2 statements through one slot).

- **`size()` of a pattern comprehension or of `COLLECT { }` counts the
  matches instead of building the list.** `size([(l)-[:T]->(a) | a.num])`
  and `size(COLLECT { ... RETURN e })` are planned as `COUNT { ... }` over the
  same body (`e` is still evaluated for every match, so its errors stay).
  Measured on a local build, file store: `RETURN l.name, size([(l)-[:HAS]->(a)
  | a.num])` over 700 rows sharing one `l` with 700 neighbours went from
  146 ms to 8 ms.

- **Relationship predicates are decided as each relationship is read, and
  relationships are read with only the properties the statement uses.**
  The `WHERE` predicates right after a single-hop, non-`OPTIONAL`
  relationship pattern that read only the relationship's properties
  (`MATCH (friend)<-[m:HAS_MEMBER]-(forum) WHERE m.joinDate > $minDate`) are
  evaluated on each relationship before its far node is looked up, so the
  nodes of relationships the filter refuses are no longer read, bound and
  dropped. The filter stays in the plan; a predicate that raises an error
  keeps the row, so the error is raised as before. A relationship variable
  read only as `r.key` is read with only those keys (declared property
  streams it does not use are not fetched); any use of the whole
  relationship (`RETURN r`, `properties(r)`, `keys(r)`, `r{.*}`, `type(r)`,
  `startNode(r)`, `WITH r`, a write) reads it whole. Applies to the row
  expansion, the streamed pipeline and both expand aggregates. Measured on a
  local build with an LDBC SF1 subset (persons, forums, posts, `KNOWS`,
  `HAS_MEMBER` and others; first 6 official parameters, median): LDBC
  Interactive 5 from 5.9 s to 1.4 s warm on a file store (expansion
  endpoints read as whole nodes from 14.4 M to 0.8 M), and from 20.2 s to
  7.0 s cold on an S3-compatible store with 10 ms added per request (store
  reads from about 6,600 to 300); Interactive 11 from 78 ms to 71 ms warm and
  unchanged cold; Interactive 7 and Short 3 unchanged. Answers are identical.
  `NAMIDB_REL_PREFILTER=0` and `NAMIDB_REL_PROJECTION=0` restore 3.7. See
  `docs/architecture/relationship-reads.md`.

- **`DISTINCT` over a variable-length hop walks each endpoint once in more
  shapes.** The endpoint walk of 2.2 (one visit per endpoint and seed
  instead of every path) now also serves (a) `WHERE` predicates between the
  hop and the `DISTINCT` that read only the endpoint, the seed row,
  parameters and literals (LDBC Interactive 5 and 11:
  `WHERE NOT person = friend`), decided once per (seed, endpoint) before
  the cross-seed deduplication; and (b) row-local, deterministic operators
  between them (single hops, `[NOT] EXISTS`, projections, filters) with
  `DISTINCT` keys that read the seed or what those operators bind (LDBC
  Interactive 10): the operators above get one row per (seed, endpoint) in
  the order the path enumeration first reaches it, so the answer and its
  order are the same. An exact length of two (`*2..2`) enumerates trails
  by relationship identity and binds only the distinct endpoints. An
  undirected range past two hops takes the new routes only when a filter
  drops the seed as its own endpoint (see
  `docs/architecture/traversal-shapes.md`). `NAMIDB_ENDPOINT_BFS_FILTERS=0`
  and `NAMIDB_ENDPOINT_DISTINCT_CHAIN=0` restore 3.7.
- **A `WHERE` on an alias a `WITH` computes is also tried below the
  projection.** `WITH friend, datetime({epochMillis: friend.birthday})
  AS birthday WHERE birthday.month = $month ...` gets a copy with the
  definition substituted, pushed down like any filter (EXPLAIN:
  `(prefilter)`); the copy keeps a row on which it raises and the original
  filter stays above, so answers and errors are unchanged. Only
  deterministic definitions, and no copy right above an `UNWIND` that binds
  what it reads when the `WITH` computes nothing but what the filter reads
  (there it would only evaluate the filter twice per row; when the `WITH`
  computes other values too, the copy spares computing them on the rows it
  drops, and is kept).
  `NAMIDB_PUSHDOWN_COMPUTED=0` restores 3.7.
- **`DISTINCT` and the streamed grouping key rows by bytes.** One
  reused buffer per operator with the raw 128-bit node id, the 8 bytes of an
  integer, one byte for a boolean, and the old string form only for other
  values, hashed with xxh3; same equality, same group order.
  `NAMIDB_ID_FINGERPRINTS=0` restores 3.7.
- Measured for the three entries above on a local build with the LDBC SF1
  subset (file store, warm, first 20 official parameters, base = the build
  before them, medians over alternated server runs; the host was shared with
  other work, load 17-23 on 16 cores, so differences under about 15% are
  noise): Interactive 10's friend stage (`*2..2`, city, anti-join,
  birthday filter, `DISTINCT`) from 76 ms to 46 ms, its bare
  `*2..2` + `DISTINCT` from 29 ms to 24 ms; Interactive 10, 5 and 11 whole,
  and their `*1..2` + filter + `DISTINCT` stage, within noise (Interactive
  10's time is above the `DISTINCT`). Answers identical on all 200
  statement x parameter pairs.
- **A list comprehension whose predicate reads the graph runs batched.**
  `size([p IN posts WHERE (p)-[:HAS_TAG]->()<-[:HAS_INTEREST]-(person)])`
  (LDBC Interactive 10) is hoisted as a subquery holding an `UNWIND`, which
  ran one row at a time, each with its own `[NOT] EXISTS` batch. Now up to
  1,024 rows (16,384 elements) are unwound together, the predicate runs once
  over all their elements, and each row's survivors are aggregated in
  order. A window whose batched run fails is answered row by row again, so
  errors are unchanged. `NAMIDB_BATCHED_LIST_PATTERNS=0` restores 3.7.
- **Collected lists read only by identity are not hydrated.** An
  expansion target gathered by `collect()` whose lists are read only by
  `size()`, `IS NULL`, `IN`, `=`, as the source of a further hop or through
  a comprehension that reads its elements the same way (Interactive 10's
  `collect(post) AS posts`) binds as the id-only stub, labels still proved,
  instead of reading every property of every element. Any other read keeps
  it hydrated. `NAMIDB_ID_LISTS=0` restores 3.7.
- **Late proof in the id-only chain walk.** `OPTIONAL MATCH
  (friend)<-[:HAS_CREATOR]-(post)<-[:CONTAINER_OF]-(forum) WHERE friend IN
  friends` (Interactive 5) proved the label of every post of every forum
  while walking. With an `IN` test on the last node, the walk now keeps only
  the paths ending on a listed node and proves only their nodes once the
  last hop is read; same paths, same order. A correlated `[NOT] EXISTS`
  ending on a bound node walks the same way. `NAMIDB_ID_CHAIN_LATE_PROOF=0`
  restores 3.7. A meet-in-the-middle walk (reading the last hop backwards
  from the listed nodes) was tried and measured 1.4x slower on the heaviest
  parameter, so it is not in.
- Measured for the three entries above. Interactive 5 (full LDBC SF1, file store, warm, the first 20 official parameters x
  3 passes x 3 rounds, servers alternated one at a time, pinned to 12
  cores): from 480 ms to 440 ms p50 (per parameter 8% faster at the
  median, from 1% slower to 16% faster, faster on 18 of 20), and its
  `OPTIONAL MATCH ... WHERE friend IN friends` stage from 458 ms to 418 ms
  (9% at the median, 18 of 20). With the three switches off, 488 ms and
  483 ms: per parameter within 1% of the base at the median (-1% to +4% on
  ic5, -2% to +6% on the stage). On the 3.8 release branch the switches
  give the same 9% (462 against 489 ms). Answers identical. Interactive 10
  (an earlier run on the LDBC SF1 subset with posts, load 16-30 on
  16 cores, where differences under about 20% are noise): from 704 ms to
  310 ms, and per statement posts hydrated from 29,052 to 2,800. On an S3
  store with 10 ms added per request (first 3 parameters, a fresh server
  per run): Interactive 10's first run from 7.6-8.9 s to 5.7-5.8 s with
  object reads from about 1,700 to about 870, Interactive 5's from 21.3 s
  to 16.8 s (reads 5,090 to 2,254) on the second parameter, and on the
  third from a 30 s timeout to 25.4 s; warm runs on that store, Interactive
  10 from 361 ms to 322 ms (within noise) and Interactive 5's `OPTIONAL
  MATCH` stage from 2,215 ms to 1,785 ms.
- **Nodes read below a grouping or a top-k only by identity or a few
  properties are hydrated where the statement reads them.** An
  expansion bound its target with every property the whole statement reads,
  on every row. Now a target that, below a grouping (as its key or inside a
  `FirstBy` fold) or a `LIMIT`ed `ORDER BY`, is compared, counted, grouped,
  deduplicated, expanded from or read through a few properties is bound
  there with only those properties (an id-only stub when none, labels still
  proved) and hydrated, in one batched read of the distinct nodes, in the
  rows that operator hands up; when the `ORDER BY` itself reads the node,
  in the rows it ranks, after leaving out those behind the window by its
  leading keys when the keys after them cannot raise (`ORDER BY postCount
  DESC, forum.id`). The value then held is the one the plain path binds, so
  answers, order and errors are unchanged. LDBC Interactive 7's liker and
  message, 11's friend and company, 5's forum, 4's tag and 10's city and
  friend are bound late. A top-k whose materialised input would pass 64
  times its window (at least 16,384 rows), the row cap or the memory budget
  goes back to its 3.7 routes, on the budget as it stood before. Not with
  `NAMIDB_FACTORIZE=1`, nor in writing statements, UNION, procedures or
  vector search. EXPLAIN adds a `# late binding:` line per alias.
  `NAMIDB_LATE_BIND=0` restores 3.7. See
  `docs/architecture/late-binding.md`.
- Measured for the entry above on the LDBC SF1 subset with posts and
  comments (3.18 M nodes, 9.03 M relationships), release builds, server
  pinned to 30 cores of a shared host, first 10
  official parameters; base = the build before this change. Warm, local
  file store (3 rounds x 3 passes, median): Interactive 2 from 144 ms to
  106 ms, 7 from 31.1 to 25.2 ms, 10 from 124 to 120 ms, 11 from 23.6 to
  17.5 ms; 1, 4, 5, 6, 12 and 14 unchanged (within 2%), and with
  `NAMIDB_LATE_BIND=0` every statement within noise of the base. Nodes
  hydrated over the measured passes of those ten statements: 2.77 M to
  1.72 M. Answers identical
  for all 210 statement x parameter pairs of Interactive 1-14 and Short
  1-7. Against an S3-compatible store with 20 ms added per request (first 5
  parameters, a fresh server per run): the first run of each statement,
  Interactive 5 from 86.8 s to 64.8 s in all, 7 from 15.8 to 13.7 s, 11
  from 1.19 to 0.81 s, 2, 4 and 10 within 5%; repeated runs (median),
  Interactive 7 from 136 to 76 ms, 10 from 531 to 270 ms, 11 from 18.6 to
  14.1 ms, 5 from 1,243 to 1,304 ms (the late read of the twenty ranked
  forums is one more dependent store request), 2 and 4 within 5%.

- **The fixed cost of an HTTP statement is lower.**
  - A storage-free statement (`RETURN 1`, `RETURN $p`, the admission's
    trivial class) runs on the connection's runtime worker, instead of
    hopping to a thread of its own and back, when its parameters are at
    most 64 KiB and a run of the same statement text, with parameters of
    the same size (rounded up to a power of two), finished within the
    inline budget (`NAMIDB_HTTP_INLINE_READ_US`, 1 ms); after a run over
    the budget it needs four fast runs in a row again. Its parameters do
    not bound its cost (`split($s, '')` turns one string into thousands of
    values), so it is measured like an anchored read; running it inline
    from its first run let one client stall half the runtime workers for
    hundreds of milliseconds per read, and so would a fast run with a
    one-byte `$s` followed by one with a 60 KB `$s`. A statement whose
    cost depends on what its parameters hold, not only on their size
    (`=~`, which compiles its pattern on every evaluation: `'a'` in
    microseconds, `'\w{100}'` in about 600 ms; `split`, `bm25`,
    `normalize`), never runs inline: a fast run with cheap content would
    otherwise earn inline runs for costly content of the same size. Only
    functions audited as following the size of their arguments may run
    inline (an allow-list: a function added later stays off the inline path
    until it is audited; `valueType` is not on it, since its cost grows with
    the number of distinct types in a list), and `btrim($s, $chars)` scans
    `$chars` as 3.7 did for the first characters it trims and switches to a
    set (a bitmap for ASCII) once that scan would cost more, so its work
    follows `|s| + |chars|` (3.7 scanned `$chars` for every character: 30
    KB of each took 175 ms) while a short call costs no more than in 3.7
    (over 1,000,000 rows with a 17- or 40-byte set: 0.75-0.80 times 3.7.0's
    time, see **CPU-bound statements at least as fast as 3.7.0** under
    **Fixed**). It uses the same
    bounded inline
    slots as the 3.7 inline reads (at most half the workers at once), and
    `NAMIDB_HTTP_INLINE_READ_US=0` still runs every read on its own thread.
    Anchored reads keep the 3.7 rule (four fast runs in a row first).
  - The read path no longer copies the whole server state three times per
    request (the memory admission and auth middlewares now take only what
    they read; the handler shares one copy), the futures of the HTTP
    handler are 10 KB instead of 137 KB (the executor and the rare schema
    and `IN TRANSACTIONS` branches are boxed), and the in-flight query
    registry behind `/v0/admin/queries` is split in 16 shards and keeps a
    1,200-byte prefix of the statement, sanitized when it is listed rather
    than on every request. A statement longer than that is listed cut, with
    `...`.
  - Measured on a shared host, server pinned to 24 cores, load
    generator to 8 (closed loop, 3 rounds, median of rounds), 200,000
    1,024-dim vectors on the local file store; base = the build before this
    change: `RETURN 1` from 183,853 to 411,578 statements/s at 64
    connections (p99 0.96 to 0.42 ms, server CPU 124 to 51 us per
    statement), from 133,269 to 242,158 at 16, from 11,970 to 19,804 at 1
    (p50 82 to 50 us); a point read by an indexed key from 192,191 to
    292,933 at 64 connections (CPU 117 to 72 us per statement), 141,899 to
    193,388 at 16 and 12,202 to 14,328 at 1; a vector search (5 ms of
    execution) unchanged. With `NAMIDB_HTTP_INLINE_READ_US=0` (no inline
    reads at all) `RETURN 1` still went from about 181,000 to 281,000
    statements/s at 64 connections. Answers are byte for byte the same.

- **Node views take a third less memory, and the node-view cache weighs
  them by what they really hold.** A decoded node view's properties
  were an `Arc<BTreeMap<String, Value>>`: an owned `String` per key and a
  B-tree leaf with room for eleven entries however few the node has, for
  every node the node-view cache keeps. They are now one reference-counted
  vector of entries sorted by key and trimmed to its length, with keys from
  the process-wide property-name interner the query's node values already
  used (moved to `namidb-core`; a key is two words, so an entry is 48
  bytes), built straight from the SST and property-page columns; a query
  value made from a view copies the key pointers instead of interning
  again. The cache weighed every entry with a 96-byte allowance per
  property and per label (labels are interned and cost nothing per view)
  plus a flat 256 bytes, about 1.8 times what it held; it now weighs the
  layout it keeps (the map slot with the hash table's slack, the queue and
  ghost share, the key's scope, the property vector and the values' own
  heap) and keeps each entry's sizes in 32 bits. New gauge
  `namidb_node_view_cache_entries`. Answers are unchanged. Measured on a
  shared host (server pinned to 30 cores, the local file
  store), all 3.18 M LDBC SNB SF1 nodes with their full properties
  (3,208,873 views, every one read by id twice per pass, base = the build
  before this change): resident memory with every view cached from 5.37 to
  4.10 GB; the views' own heap (resident memory with the cache on minus with
  it off) from 1,016 to 643 bytes per view; their charge on the tier from
  1,846 to 895 bytes per view (5.92 to 2.87 GB), so a 1 GiB node-view tier
  holds 1.15 M views instead of about 0.58 M; passes answered from the
  cache within run-to-run noise (median 35.4 s before, 36.3 s after), and
  passes that decode every node (cache off) 2-8% faster (medians of 2-4
  runs; other work on the host made single runs vary by up to 10%).
- **Lower per-row cost in relationship expansion.** The expansion's
  visited, emitted, per-level and neighbour-memo sets use the executor's
  node-id hasher instead of SipHash; the binding names a hop sets on every
  row are interned once per hop instead of once per edge; the cooperative
  memory check reads a coarse monotonic clock on every
  call and the precise clock on every 64th, instead of the precise clock on
  every call (a first version read no clock between those 64 calls,
  so a statement with few checks was never probed); aggregation group keys
  write node and relationship ids without `format!` (same text, so group
  order is unchanged); the edge decode limit
  (`NAMIDB_EDGE_DECODE_MAX_BYTES`) is read once per process instead of once
  per decoded block. Answers are unchanged. Measured warm on LDBC SNB SF1
  (3.18 M nodes, 17.26 M relationships, the local file store, server pinned
  to 30 cores of a shared host), 20 official parameter rows
  per query, 3 rounds of 3 passes alternating the two builds, p50 ms before
  and after: ic3 396.8 to 388.5, ic5 420.0 to 409.5, ic6 390.1 to 374.5,
  ic7 15.8 to 14.7, ic9 404.1 to 389.1, ic11 15.4 to 13.7, ic14 47.5 to
  44.0; every answer of IS1-IS7 and IC1-IC14 equals 3.7.0's.
- **Interactive 4 5% faster.** On the columnar grouping route, the
  set of endpoints a hop proved lack the target label (on Interactive 4 the
  `Comment`s that `HAS_CREATOR` also reaches) uses the node-id hasher, and
  the `DISTINCT` key set uses xxh3, both instead of SipHash
  (`NAMIDB_EXPAND_ID_HASH=0` still selects SipHash for the first). Measured
  on the full LDBC SF1 (20 official parameters, 3 passes x 4 rounds
  alternating the two builds, 12 cores): ic4 7.88 to 7.56 ms p50, faster on
  20 of 20 parameters (5% at the median); ic5, ic7 and ic11 within 0.5%.
  Answers unchanged. Interactive 4 remains about level with Neo4j at the
  median and up to 1.27x its time on the heaviest parameters; the reason is
  written down in `docs/architecture/relationship-reads.md`, with ic7 and
  ic11.
- **CPU-bound statements at least as fast as 3.7.0.** The memory guard's
  count of live heap bytes now costs a thread-local add, a compare and a
  store inside the allocator entry each allocation and free already calls
  (it was an extra call per allocation, which made statements that allocate per row 9-22% slower than
  3.7.0 in earlier 3.8 builds). The evaluator also allocates less per row:
  a function call no longer builds its lowercased name on the heap, string
  `+` allocates its result once, `UNWIND` and projections bind by the
  interned name instead of a copy of it per row, a global aggregate
  (`RETURN count(*)`, `sum(...)`) no longer looks up its group per row,
  and a filter on a computed alias gets no tolerant copy right above an
  `UNWIND` (see **Changed**, `WHERE` on an alias a `WITH` computes).
  Measured on 1,000,000-row `UNWIND range(...)` statements (both versions
  built with the same compiler, 4 pinned cores, median of 7, two
  interleaved rounds), time as a share of 3.7.0's: string building
  (`'ab' + toString(i) + 'ba'`, then `size`) 0.75, `btrim` with and
  without a character set 0.75-0.80, arithmetic with a `WHERE` on a
  computed alias 0.91, `CASE` 0.94, list building and `size` 0.87,
  grouping 0.62, `ORDER BY ... LIMIT` 0.88, a property read over 300,000
  nodes 0.93-0.98.
- **A bulk `CREATE` costs about what it cost in 3.7.0 again.** Earlier 3.8
  builds made a large single-statement `CREATE` 6-9 % slower than 3.7.0
  (`UNWIND range(1, 300000) AS i CREATE (:P {v: i, s: 'x' + toString(i)})`
  on a fresh store). The cost was spread over several per-row additions,
  now removed while what they were for stays: the memory guard's
  allocation counter kept a stack frame on every allocation (small blocks
  are now counted before the allocator is called; see
  `docs/memory-guard.md`, "Cost"); the property-name budget looked up every
  name of every staged row four times (a row with the previous row's names
  now costs one comparison); the value check before staging allocated a
  walk for every string property; an ordinary `CREATE` pattern hashed every
  node it created into a per-row set (a short list again below 64 parts);
  staging a node copied its whole record to set its labels (it is now
  encoded from the borrowed record, same bytes); and a staged record was
  decoded through a generic wrapper that serde_json inlined less well than
  its own `from_slice`. Measured as user-space instructions and CPU cycles
  of the server process (`perf stat`) during each statement, both versions
  built with the same compiler, server on 4 pinned cores, fresh store, 8
  paired rounds with a second 3.7.0 copy: the 300,000-row string `CREATE`
  ran 0.8 % more instructions and 0.7 % more cycles than 3.7.0 (per-round
  cycle ratio 0.994-1.018; the second 3.7.0 copy 0.992-1.009; the earlier
  3.8.0 build +8.3 %), a second such statement into the same store +0.6 %
  and +0.8 % (copy 0.999-1.009; earlier build +8.1 %), and the integer-only
  `CREATE` +2.8 % and +3.2 % (earlier build +8.8 %), and 200,000 nodes
  created under a property index in batches of 10,000 +3.5 % and +2.9 %
  (earlier build +8.9 % and +8.7 %; see **Known limits**).
  A scan `SET` over the 300,000 nodes (`MATCH (n:P) SET n.w = n.v + 1`)
  went from +13.8 % to +8.1 % instructions (+9.6 % to +5.4 % cycles, 4
  rounds); a bulk `SET` of 20,000 wide nodes ran the same instructions as
  the earlier build (+6.8 % against 3.7.0) and 1.4 % more cycles than it
  (+4.4 % against +3.0 %, 4 rounds; see **Known limits**); 100,000
  relationships created between indexed nodes were unchanged (+6.1 %
  instructions for both builds). On the build before the decode change an
  LDBC SF1 load took 1,227 s against the earlier build's 1,231 s (one load
  each, side by side). Wall-clock rounds of that run
  were too noisy to resolve differences of this size (two 3.7.0
  copies differed by up to 15 % within a round), so no time ratio is
  claimed from them. In later, quieter runs, with the final build (six paired rounds
  per shape, a second 3.7.0 copy as the control, median time ratio to
  3.7.0): the string `CREATE` 1.008 (control 1.001), the integer-only
  `CREATE` 1.005 (control 1.004; +2.3 % instructions, +2.1 % cycles),
  relationship creation 0.994 and the wide-node load 0.991, all within the
  control's spread; the indexed `CREATE` 1.049 (control 1.016; +4.0 %
  instructions, +8.1 % cycles), the scan `SET` 1.044 (control 0.999) and
  the bulk `SET` of wide nodes 1.022 (control 1.000, with fewer cycles than
  3.7.0) remain above it (see **Known limits**).
- **Streamed chain reads check for volatile functions without formatting
  the expression.** A read that streams an id-only chain (multi-hop and
  shortest-path reads; in a nested read once per outer row) first asks
  whether an expression of the stages above the chain may call a function
  whose value changes between calls (`rand()`, `timestamp()`, `date()`,
  `datetime()` and the like). The answer came from the expression's debug
  text, built, lowercased and searched every time: about 2 % of the CPU of
  LDBC Interactive 14 (3.7.0 did the same). The expression is now walked
  directly, with the same answer (tested against the text search on every
  expression of a set of statements and on 20,000 generated strings). With
  it, and with the memory guard's allocation count now one unsigned
  compare per allocation and per free (see `docs/memory-guard.md`,
  "Cost"), Interactive 14 took 0.2-0.4 % less time than 3.7.0 in three
  paired rounds (two copies of each build and of a 3.7.0 build of the same
  compiler, 20 official parameters, 10 passes, rotated order, 6 shared
  cores; the 3.7.0 copies 0.0-0.4 % apart), where the build before took
  1.3-2.0 % longer, beyond that spread in every round.

### Fixed

- **A clean shutdown during an index build logged an error (3.8.0 release
  candidates).** Stopping a server while it created an index (an automatic
  one after filtered reads, for example) could log `ERROR background
  compaction failed ... Error joining spawned task: task N was cancelled`:
  the stopping runtime cancelled the store task the index's compaction pass
  waited for. Nothing was lost (the pass never installed, and the next
  start redoes it); such a pass is now logged at INFO as cancelled by the
  shutdown. Any other compaction failure is still an ERROR.

- **A thread could deadlock on itself when a runtime shut down during a
  cache miss (also in 3.7.0).** The in-memory cache under the object-range
  cache held its lock while it spawned the fetch of a miss; on a runtime
  that is shutting down the spawn drops the fetch at once, and the fetch's
  drop takes the same lock. The thread then never ended, and every other
  user of that cache shard blocked behind it. The server already bounds its
  runtime shutdown (5 s after the 10 s HTTP drain), so a process still
  exited; the hang showed in test runs, which wait for their runtimes. The
  cache (foyer-memory 0.22.6, now vendored with a one-line fix like
  foyer-storage) releases the lock before it spawns: the miss ends with an
  error instead. On a test machine, ten SIGTERMs each of the build before
  this fix and of 3.8.0, with 24 graph reads in flight, all exited after
  the HTTP drain (6.7-8.9 s and 6.9-8.6 s), none needing the runtime bound.

- **An engine could keep refusing every statement after planning long
  patterns (3.8.0 release candidate).** The statement cache kept every plan
  it built, bounded only by entries and text: the plan of one 1,500-step
  `MATCH` (7.5 KB of text) holds about 200 MB, so an engine with a 1.6 GB
  ceiling that answered eight such distinct statements kept 1.6 GB of plans
  that nothing reused, and refused every statement (`RETURN 1` included)
  and its readiness probe with 503 `memory_pressure` for as long as it
  idled; only a restart ended it. The parse and plan caches of all
  namespaces now share one budget, measured as each entry is built (a
  sixteenth of `NAMIDB_MEMORY_MAX_BYTES`, between 4 and 64 MiB; 64 MiB
  without a ceiling; `NAMIDB_STATEMENT_CACHE_MAX_BYTES`): an entry over a
  quarter of it is served but not kept, the analysis kept with a cached
  plan (about as large as the plan, and kept until 512 plans had been
  cached) is forgotten once the plans given up add up to the budget, and
  the memory guard's reclaim empties the caches. And the guard no longer
  leaves an idle engine refusing everything: over the ceiling with nothing
  running it reclaims, then admits one statement at a time, and the
  readiness probe reports memory pressure only while something is running.
  An HTTP request takes that one admission only once its body has arrived,
  so a client slow to send its body does not hold every other statement
  off (with the probe saying ready meanwhile). The bodies read ahead this
  way share 4 MiB; a body takes its whole read limit, all or nothing, when
  its first byte arrives (a client that has sent nothing holds nothing,
  and bodies that each fit never hold the 4 MiB between them half read),
  and the read ends with the request's admission wait: a client that has
  not sent its whole body by then is refused (503 `memory_pressure`,
  connection closed) and gives its room back, so a client that starts and
  stalls holds its share for at most that wait. A chunked body, or one declared larger than 4 MiB, may read 1 MiB
  and is refused for memory if longer, as 3.7.0 refused every statement
  over its ceiling. Tests: four slow clients declaring 1 MiB each, five slow
  chunked clients, five declaring 8 MiB and two hundred declaring 32 KiB
  each left `RETURN 1` answered (each spent the shared allowance and had
  it refused before), stalled bodies are refused at their deadline, and
  six concurrent bodies of 1 MB sent in 64 KiB frames are all answered
  (counting bytes frame by frame had left all six refused).
  Idle admission relies on the
  per-query budget to stop a statement that grows: with
  `NAMIDB_QUERY_MEMORY_MAX_BYTES=0` there is none, and an engine over its
  ceiling refuses as 3.7.0 did.
  Measured on a development machine with a 2 GiB engine: after two rounds
  of four such statements the release candidate held 2.05 GB and refused
  `RETURN 1` for the 40 s it was watched; 3.8.0 holds 14 MB in use and
  answers at once. The idle rule was checked on its own by keeping the
  memory over the ceiling with nothing running: `RETURN 1` and the
  readiness probe answered at every 5 s poll.
- **Concurrent long plans could get a small engine OOM-killed (also in
  3.7.0).** Every statement could take the planner's floor (320 MiB) for
  its planning at the same time, so on an engine with a 410 MiB ceiling in
  a 512 MiB container two 1,300-step `MATCH`es right after two 1,000-step
  ones got the process killed. Planning is now admitted before it starts,
  from an estimate read from the parse (16 KiB per relationship step, what
  the planner charges): statements being planned at once share at
  most the query pool, or the planner's floor when that is larger, never
  more than 80% of the ceiling, and a planning starts only when the memory
  in use plus its estimate stays under the ceiling. A statement waits in
  line within its admission window, then gets a retryable 503
  `memory_pressure` (`details.reason: "planning"`); one whose planning alone
  is past that limit gets 413 `query_memory_limit`. Measured on a
  development machine: the release candidate was killed in 2 of 2 runs,
  3.8.0 in 0 of 10 (peak 322 MB), and a single 1,000-, 1,300- or 1,440-step
  `MATCH` is answered (the release candidate was killed by the 1,440-step
  one after the other two). On that machine, slower than a production
  engine, the second 1,300-step statement, planned after the first, ran
  past the 10 s statement timeout and got 504. These runs were made while
  planning memory still grew with the square of the steps and the estimate
  was about 320 bytes per pair of relationships; since planning is linear
  (see **Long patterns could get a small engine OOM-killed**) such
  statements take a few MB each and are admitted together.
- **Statements that are expensive to plan stalled the health probes (also
  in 3.7.0).** Planning moved off the request workers only for statements
  of 8 KiB or more, so four distinct 1,500-step `MATCH`es (7.5 KB each)
  planned at once on a 1-CPU engine left `/v0/livez` unanswered past a
  10 s probe timeout and `/<db>/v0/health` for 3.5 s (measured on a
  development machine). Planning now also moves off the workers by its
  cost, read from the parse (about 128 relationship steps in one clause,
  or 512 steps or 256 clauses in all), whatever the text size: on the same
  machine the worst `/v0/livez` over six runs was 0.17 s and the worst
  health probe 0.17 s. `/v0/livez` takes no lock and reads no namespace,
  so it only waits for a free runtime worker; the first health probe of a
  namespace opens it, which on a 1-CPU engine took up to 0.35 s in one of
  six runs on a test machine (0.01 s once the namespace is open).
- **A value an earlier release acknowledged no longer blocks every flush of
  its namespace (also in 3.7.0).** A node property value nested more than
  32 levels, a Map key longer than 1,024 bytes, a value of more than
  1,000,000 elements or more than 64 MiB, or a namespace past 65,536
  distinct node property names, once acknowledged by 3.7.0, kept every
  flush of its namespace failing (on 3.7.0 and on 3.8.0 before this fix)
  and the WAL growing. The node property pages cannot store those, so the
  flush now writes that node SST without them and marks it in the manifest
  (`property_pages_refused`, which 3.7.0 ignores): the SST body and the
  exact records keep every value, and they read back identically after the
  flush, a restart and a compaction. New writes of such values are still
  refused at statement time.

  Any depth 3.7.0 acknowledged (up to 44,765 levels, see **Cypher and
  schema**) is kept, on nodes and on relationships. A stored record nested
  past serde_json's default recursion limit (128 JSON levels, a value about
  62 levels deep) is decoded with its values cut at 32 levels: the lists
  and maps below are kept as their exact stored JSON text, which is skipped
  without recursion and written back byte for byte by the flush, the
  compaction and an update. No storage path builds or walks a deeper tree,
  so no thread's stack size decides whether a stored row opens, flushes or
  compacts (before this, 3.8 builds aborted the process in the compaction
  of a node value about 10,000 levels deep and in the open from about
  15,000 levels, and every flush failed while a relationship row nested
  past 127 JSON levels was in the memtable; 3.7.0 itself failed every read
  and flush of such rows). A read returns the value as it was written: the
  stored text is expanded on a thread of its own and the statement threads
  (64 MiB of stack) walk the tree; a value nested past 65,536 levels,
  deeper than any release acknowledged, reads as null with a warning in
  the log. An expression built around such a value (`[n.v]`, for example)
  answers 400 past the evaluator's 32,768-level cap; returning the value
  itself does not. The embedded Python client converts a value up to 2,000 levels
  deep into Python objects and raises `ValueError` for a deeper one (that
  conversion runs on the caller's thread, whose stack the library does not
  size); the server reads it back. Updating another property or a label of a node or relationship
  holding such a value (`SET n.x`, `SET n += {..}`, `SET n:Label`,
  `REMOVE`, `MERGE ... ON MATCH SET`) is accepted again, as 3.7.0 accepted
  it (3.8 builds before this refused it with 400): the value rides along
  unchanged, and only values the statement writes are checked. Checked by
  tests that nest values to 100,000 levels on runtime threads with the
  default 2 MiB stack (open, read, flush, update, compaction, restart,
  delete, for a node and a relationship) and over HTTP at 100 and 3,000
  levels; and on a build machine with stores the `namidb/namidb-server:3.7.0`
  image wrote and was then killed (`kill -9`) with the value still in its
  WAL: a node list 100, 10,000, 20,000 and 44,000 levels deep, a node map
  41,000 levels deep, a relationship list 64, 10,000 and 44,000 levels deep
  and parallel relationships 60 and 10,000 levels deep. This build opened
  each store, read the value back equal to what was written, flushed,
  accepted the updates of other properties and labels (five on the node,
  two on the relationship; a further relationship between the same two
  nodes holding a value 59 to 62 levels deep was refused with 400 before
  this fix), refused a new
  40-level value with 400, flushed, compacted, was killed again right after
  an acknowledged update, reopened with every row, and deleted the rows; no
  process aborted (before this fix the same runs aborted the compaction at
  10,000 levels and the open at 20,000, failed the relationship flushes and
  refused the updates). 3.7.0 opened each store this build had written,
  flushed new writes and answered the deep rows' reads, and a compaction
  that merged them, with the same 500 it answered before the upgrade; this
  build then opened that
  copy again, read, flushed and compacted it. Values past the other page
  limits, as 3.7.0 wrote them (a list of 50,000,000 elements, a 1 GiB
  string, a Map key of 10,000,000 bytes), read back byte for byte equal to
  3.7.0's answer after the open, a flush, an update of another property, a
  compaction, a restart, a rollback to 3.7.0 and back, and were deleted.
  Before this fix that update answered 400: an HTTP or Bolt auto-commit
  statement stages its rows through a concurrent-write fork, and the writer
  checked the values again when it took them over, where the fork had
  already checked the ones the statement wrote.
  When a namespace opens, the rows replayed from its WAL that the current
  checks refuse are logged (a warning naming up to 8 nodes or
  relationships and the reason) and reported in `/v0/health` as
  `stored_values`; while a namespace's flushes fail, `/v0/health` also
  reports `flush` (failures in a row, since when, the last error) until a
  flush lands. Checked in local Docker: a store `namidb/namidb-server:3.7.0`
  wrote with one node of each class (a value 40 levels deep, a 1,025-byte
  Map key, `range(1, 1000001)`, 900,000 80-character strings) failed every
  flush on 3.7.0 and on the 3.8.0 release candidate; this build opened it,
  reported the four nodes, flushed, flushed again and compacted, and every
  value read back equal to what 3.7.0 returned, also after a restart. A
  value 100 levels deep (which 3.7.0 itself could no longer read) did the
  same. `namidb migrate` counts a node SST written without property pages
  for this reason as being in the current layout (rewriting it would leave
  the pages out again) and lists such SSTs separately, so it finishes;
  before, every run rewrote the SST and reported it as left to rewrite.
- **Long patterns could get a small engine OOM-killed (also in 3.7.0).**
  Planning a pattern of 2,048 relationship steps took about 620 MB and was
  not counted by the query memory budget, so a 1 GiB, 2-core engine was
  killed on the second run; `EXISTS` with 2,048 one-step parts was killed
  after about eight or nine runs. Relationship uniqueness (the
  relationships of one `MATCH` never repeat) was held as one check per
  pair of relationships: each hop listed every earlier one, and every copy
  of the plan copied the lists. Each hop now points into one shared chain
  of the relationships its clause bound so far, so a plan grows by a
  constant per step; the relationships each hop compares with, and so
  every answer, are unchanged (checked against the pairwise form on
  random patterns and graphs). `EXPLAIN` and `PROFILE` output is
  unchanged (it never listed these relationships); only the plan's
  internal debug form, as printed in logs and test failures, now
  abbreviates a hop's list past 32 names to its count. Three analyses
  that walked the whole pattern once per step are linear too (path-count
  detection, the late
  node binding analysis, which now leaves plans of more than 512 chained
  operators alone, and the liveness analysis that lets a row drop the
  bindings nothing above it reads, now bounded per plan at 4,096 names plus
  4 per operator: hops past that bound keep every binding below them, with
  the same answers; a statement of a few hops trims as 3.7.0 did however
  many names it reads; a hop reading 260 of 300 or 600 carried names ran
  4-5% faster than on 3.7.0 and within 1.1% of 3.8.0 before this bound,
  paired on a test machine). Peak live heap to plan a `MATCH` of 500 / 1,000 /
  1,500 / 2,000 / 4,000 steps on an empty store went from 10 / 40 / 92 /
  157 / 626 MB to 1.0 / 2.0 / 3.1 / 4.0 / 6.5 MB, and to run it from 21 /
  82 / 187 / 333 / 1,344 MB to 0.7 / 1.0 / 1.4 / 1.7 / 3.0 MB (test build,
  `tests/plan_memory_linear.rs`; 4,000 steps past the parser's limit,
  built for the measurement). Statements the parser accepts are no
  longer refused for planning memory (3.8.0 before this fix refused one
  `MATCH` of 1,833 steps or more on a 1 GiB engine). The
  per-plan analysis cache also kept a copy of every plan it analysed (up
  to 512), so a long statement that the statement cache does not keep
  added a whole plan copy per run: a 1,376-step `MATCH` sent with that
  cache off was killed on its fifth run on 1 GiB (on 3.7.0 a 1,024-step
  one on its eighth). Plans over 1 MiB are no longer copied into it (a plan
  the statement cache keeps, which comes back at the same address, keeps
  its analysis without a copy, so a repeated long statement is analysed
  once: a 1,300-step `MATCH` sent six times takes 0.00 s per repeat, as on
  3.7.0, against 0.15 s in a build that analysed it every time), and a
  long parse or plan gives its memory back when it ends: 8 runs each of a
  1,376-step and a 1,800-step `MATCH` with that cache off now stay under
  370 MB and 525 MB resident on 1 GiB, and the largest pattern the budget
  then admitted there (1,832 steps) ran 6 times under 515 MB (these runs
  were measured before uniqueness became linear).

- **One `CREATE` with tens of thousands of parts took minutes, and long
  statements could starve the health probe (also in 3.7.0).** Each
  anonymous node of a pattern searched for its internal name from the
  first one again, so the time grew with the square of the parts: on a
  2-core engine a `CREATE` of 8,192 / 16,384 / 32,768 nodes took 3.3 /
  13.6 / 57 s and 65,536 nodes (a 1.4 MB statement) gave no answer within
  150 s, past the write timeout, on 3.7.0 as on 3.8.0 before this fix; now
  0.09 / 0.25 / 0.49 / 0.88 s. The same `CREATE` with one relationship per
  part (2.1 MB at 65,536) took 3.35 / 13.8 / 58.9 / 246 s on 3.7.0 at
  8,192 / 16,384 / 32,768 / 65,536 parts and 0.14 / 0.32 / 0.71 / 1.39 s
  (6.1 s at 131,072) in the 3.8 build before this fix; from 32,768 parts it still grew
  faster than linear, because each part's name was inserted into the
  row's sorted bindings one at a time, shifting every name after it. A
  pattern of 64 parts or more now binds its new nodes and relationships
  in one sorted merge (before any part that reads one of them, and at the
  end): a test counts the binding entries moved and finds the same work
  per part at 8,192, 32,768 and 131,072 relationship parts (at most two
  moves per part). This build: 0.14 / 0.24 / 0.50 / 0.98 / 2.05 s at 8,192 to
  131,072 relationship parts (median of 3 rounds, one 2-core 3 GiB container
  per binary on a build machine, fresh store, the same toolchain for every
  binary; an identical copy of the binary, run as a control, came within
  11 %). Such a `CREATE` now
  honours the statement's timeout and cancellation between its parts:
  with a 2 s write timeout a 65,536-relationship `CREATE` stopped after
  2.3 s with nothing written (before, 9 s; parse and plan are not under the
  timeout). Statements of 8 KiB or
  more are now parsed and planned with the worker's other tasks handed to
  the rest of the pool, and a parse or plan that took long gives its
  memory back when it ends: two 16,384-part `CREATE`s at once left
  `/v0/livez` unanswered on a 2-core engine for 13.6 s on 3.7.0 and 17.7 s
  on 3.8.0 before this fix, and four 2,048-step `MATCH`es at once for
  9.7 s; now `/v0/livez` answers throughout (longest gap 0.3 s).

- **Merged-away vector delta segments held the flat-tail caches for two
  minutes (also in 3.7.0).** The resident codes and decoded rows of a vector
  delta left the caches only after 120 s without a query, so under
  sustained writes the segments each tail merge replaced kept the room its
  output needed, and every query re-scored that output from pages: at a
  200,000 x 768 base with 100 writes a second, k = 10 latency sat at about
  110 ms for minutes at a time with a tail of about 20,000 rows, on 3.7.0
  as on 3.8.0. A session that installs a manifest without a vector segment
  now drops its codes and rows at once, and a query still reading the older
  manifest does not install them again for those two minutes (it gets the
  same hits by the exact scan). Same 15-minute run with the fix, 3.7.0
  alongside on other cores: no 30-second stretch had a median above 28 ms,
  and 3.1 s went to queries over 100 ms (3.7.0: 152 ms and 474 s).
- **The endpoint walk of `DISTINCT` over an undirected variable-length hop
  missed the seed reached back through a second relationship.** With
  two relationships between `a` and `b`, `MATCH (a)-[:R*1..2]-(f) RETURN
  DISTINCT f` dropped `a` (or returned it late, for another seed): the walk
  back along the first relationship, refused by the trail rule, had taken
  the seed's slot in the level. The slot is now taken after the trail
  check.
- **The endpoint walk under a pushed `LIMIT` could return fewer distinct
  rows than asked for.** It counted an endpoint once per seed that
  reached it; emission is now deduplicated across seeds when the
  `DISTINCT` reads only the endpoint.
- **The same walk missed the seed on a longer cycle (also in 3.7.0).**
  Undirected, a range of three hops or more (`MATCH (a)-[:R*1..3]-(f)
  RETURN DISTINCT f` on a triangle) did not return `a` itself. The walk now
  looks for a closed trail through the seed of at most `max` relationships
  when it has not emitted it.
- **`OPTIONAL CALL` could set an outer variable to `null`.** A `CALL`
  subquery (correlated or not, optional or not) may no longer `RETURN` a
  column named like a variable of the outer scope (the imported one, an
  alias reusing an outer name, or one `RETURN *` would add): the statement
  is refused (`DoubleBinding`), as Neo4j refuses it. 3.7.0 accepted the
  non-optional form and silently replaced the outer value (`WITH 1 AS x
  CALL (l) { ... RETURN 2 AS x }` gave `x = 2`); rename the column.
  `RETURN *` leaves out the names it imported. New columns are padded with
  `null` as before.
- **A correlated writing `CALL` subquery that reads before it writes, or
  `RETURN`s, failed with "not allowed in a FOREACH body" (also in 3.7.0).**
  Its body now runs once per outer row through the write executor, seeded
  with that row, and reads the statement's earlier writes; `IN
  TRANSACTIONS` included. A body of updating clauses only takes the FOREACH
  route as before. A body without `RETURN` (a unit subquery) keeps each
  outer row exactly once and unchanged, whether it yields no row, one or
  many, and none of its variables reach the outer row; a body with
  `RETURN` adds one row per returned row, with the returned columns only.
  An updating-only body now sees only the variables it imports.
- **A `CREATE` or `MERGE` right after a writing `CALL` subquery was
  silently not run (also in 3.7.0).** `UNWIND [1, 2, 3] AS x CALL (x) {
  CREATE (:IT {x: x}) } CREATE (:After {x: x})` answered success and
  created no `:After` node: the body's anonymous node leaked into the outer
  row under the internal name the trailing `CREATE` also used, which then
  took it as already bound. Fixed by the unit-subquery rule above, also when
  the `CALL` is the first clause and its body only updates (`CALL { CREATE
  (:IT) } CREATE (:After)` wrote no `:After`: such a body was planned as
  the bare body, whose bindings stayed on the row); `FOREACH`, `SET`,
  `REMOVE` and `DELETE` after the call are covered by the same tests.
- **A writing `CALL` subquery that imports nothing ran once for the whole
  statement (also in 3.7.0).** `UNWIND [1, 2, 3] AS x CALL { CREATE (:A) }`
  created one node; a `CALL` subquery runs for each incoming row, so it now
  creates three (a read-only one still runs once and is reused).
- **`ORDER BY` a projected expression after an aggregation failed with
  "binding not bound" (also in 3.7.0).** `RETURN b.id, count(r) ORDER BY
  b.id` (also with an alias on the item, and `RETURN DISTINCT ... ORDER BY
  ... LIMIT`) orders by that column, as in Cypher.
- **User Cypher could call the optimizer's tolerant wrapper
  `__keep_on_error`**, which swallows errors. The parser refuses the name.
- **The process-memory probe ran only every 64th cooperative check, so a
  statement with few checks was never probed.** It is due by time again,
  read from a coarse monotonic clock on every check (a precise read every
  64th).
- **A late-bound top-k's fallback after a memory stop stopped too, and the
  batched list route's serial fallback likewise:** the budget's refusal is
  sticky. Both start from the budget as it stood before the try. The
  late top-k may also materialise only 64 times its window (at least 16,384
  rows) before it takes the 3.7 routes, except over a grouping or
  `DISTINCT`, which every route holds whole (Interactive 5). A top-k that
  falls back pays for the abandoned try, and the try can grow past the row
  bound up to the memory budget: on a two-hop top-k (`LIMIT 3`) over about
  30,000 rows, 22.8 MB peak and 55 ms against 3.9 MB and 32-36 ms with late
  binding off; over about 100,000 rows, 34.5 MB and 157 ms against 13.1 MB
  and 129 ms (test build). Nothing falls back on the LDBC SF1 Interactive
  complex reads. See `docs/architecture/late-binding.md`.
- **One deep statement aborted the server process (also in 3.7.0).** About
  1,350 or more chained clauses (`WITH`, `UNWIND`, `MATCH`, `CALL`, `UNION`
  parts), nested `CALL { ... }` or `FOREACH` blocks, relationship steps or
  label alternatives, a matched node's or relationship's property map of
  about 1,400 entries, or about 6,500 chained property or
  index accesses (`m.a.a...`, `l[0][0]...`), overflowed the statement's
  stack in the planner, `EXPLAIN`, execution or the plan's drop, and the
  overflow aborted the process with every other request in it. The parser now
  refuses such statements before planning (see **Breaking and behaviour
  changes**; four chained accesses count as one level of the existing
  2,048-level expression bound), and statements run on 64 MiB stacks
  instead of 16 MiB. Every shape 3.7.0 answered still answers. Planning a
  long `MATCH` pattern was also quadratic in its steps (4,000 steps took
  18 s and 2.4 GB), hence the 2,048-step cap; it is linear now (see the
  entry on long patterns), and the cap stays where 3.7.0 stopped. A write
  statement of nested
  `FOREACH` blocks (or nested writing `CALL` subqueries) also took time
  doubling with each level before it ran (24 levels 0.7 s, 32 levels more
  than a minute); it is now linear.
- **Full-text reads right after a bulk load failed until the early flush
  (also in 3.7.0).** With more than `NAMIDB_SEARCH_FRESH_TEXT_MAX_DOCS`
  (5,000) unflushed documents of an indexed label, every `search.bm25` (and
  the BM25 leg of `search.hybrid`) decoded the whole memtable and then ran
  the exact scan of the whole label until the early flush folded the
  documents in; at 64 connections those scans failed with 503 `overloaded`
  or memory pressure. The reads of a committed memtable now share one
  analysis of its unflushed documents, built once by the first read that
  needs it (at most two analyses of a whole memtable are built at a time; a
  read that needs one waits for a slot instead of taking the exact scan),
  and the index serves them merged in, with the same hits
  and scores as the exact scan. A top-`k` read scores only the unflushed
  documents that can still rank in its top `k`: the rarest query terms
  first, then the common ones added only to the documents already found,
  dropping those that can no longer reach the `k`-th score (during a load
  a read used to score every unflushed document carrying any query word,
  hundreds of thousands, and sort them all: about a third of the engine's
  CPU in the during-load run below). `NAMIDB_SEARCH_FRESH_TEXT_PRUNE=0`
  scores every one of them, as earlier 3.8 builds did. Quoted phrases and `prefix*` queries are
  served the same way: the shared analysis keeps each document's words in
  order, so a phrase is checked on the documents that carry its rarest
  word, and a prefix expands over the flushed and unflushed words exactly
  as the exact scan expands it. Below the bound too, a prefix that an
  unflushed document carries no longer sends the read to the exact scan.
  The analysis is carried from commit to commit: the first read after a
  commit builds the new memtable's analysis from the previous one, masking
  the earlier versions of the documents the commits changed and appending
  their new versions as one more part (parts of similar size are merged up
  to 16,384 documents, so there are few and no carry re-merges more than
  about 32,000 of them).
  A read whose memtable has no analysis to carry on its own chain (after a
  background flush, which starts a new one for the rows written while it
  ran, or after a commit that did not compute its text changes) carries
  the newest analysis the writer built for the index over the rows the two
  memtables differ in, forgetting the rows the flush moved into the index
  (that analysis keeps the memtable it was built over alive, so the rows a
  background flush released count against the analyses' memory bound below
  while it is held; with no room for them it is not held); only the
  memtable after a synchronous flush, an index change or a memory-pressure
  pass starts from scratch. See the during-load figures
  below and **Known limits** for what remains. The index's
  versions of the documents the commits rewrote or deleted are looked up
  once per analysis, not by every read (before, such a document counted
  twice against the bound, and past it every read took the exact scan
  until the next flush). The analyses are held in memory together up to
  `NAMIDB_SEARCH_FRESH_TEXT_SHARED_MAX_BYTES` (an eighth of
  `NAMIDB_MEMORY_MAX_BYTES`, or 1 GiB without it); one that would pass it
  is not built, and its reads take the exact scan past the bound as 3.7.0
  did, without decoding the memtable again, until the analyses hold less
  than they held when it was refused (then the next read tries again). `/metrics` counts the analyses by kind
  (`namidb_search_text_fresh_analyses_total{kind="full"|"carried"}`) and
  shows the bytes they hold (`namidb_search_text_fresh_analysis_bytes`). A
  read with native filter groups and a read inside a transaction still
  take the exact scan past the bound; see **Known limits**. The figures
  below were measured before the analysis was carried. Measured with
  800,000 indexed NQ passages plus 40,000
  unflushed ones, 12 CPUs and 64 connections for 120 s, straight after the
  load: 0 errors and 128,937 answers (the first in the first second), where
  the same build before the change had 135 errors and 70,173 answers (12 in
  the first 40 s) and 3.7.0 62 errors and 7,434 answers; right after a
  restart (the documents replayed from the WAL) 0 errors and 129,461
  answers, against 111 errors and 76,761 answers, and 3.7.0's 62 errors and
  7,300 answers. Phrases and prefixes on the same data (8 engine CPUs, 64
  connections for 90 s straight after the load): quoted two-word phrases
  0 errors and 28,307 answers, the first in the first second (before: 274
  errors and 5,406 answers, the first after 21 s; 3.7.0: 84 errors and
  4,153 answers), prefixes 0 errors and 89,907 answers (before: 276 and
  9,392; 3.7.0: 48 and 6,736). Keeping the word order makes the shared
  analysis larger: about 54 MB for those 40,000 passages (35 MB without
  it), built in about 0.5 s. A 1 GiB engine (200,000 passages plus 20,000
  unflushed) answered phrases and prefixes at 64 connections with 0 errors
  at a peak resident memory of 577 MB and 616 MB. During a bulk load
  (800,000 indexed passages plus 40,000 unflushed, then 600,000 more loaded
  in batches of 1,000 while 64 connections query for 300 s; 5 engine CPUs,
  the loader and the client on 3 more) no read takes the exact scan and one
  analysis of a whole memtable is built per run, every other one carried
  across the load's commits and background flushes: plain, phrase and
  prefix queries answered 36,749, 31,797 and 83,525 reads with no errors,
  the slowest in 3.4, 2.8 and 3.1 s (a repeat of the plain run: 47,209
  reads, no errors, slowest 4.0 s). The build
  before this change had, on the same machine and cores, 264, 417 and 412
  errors (503 `overloaded`) on plain, phrase and prefix queries with reads
  stalled for up to 74, 107 and 98 s, and 3.7.0 answered 1,491 plain
  queries with 414 errors and reads of up to 113 s. Paired against that
  build on a quiet store with 40,000 or 3,500 unflushed documents (each
  statement to both servers back to back, a second copy of the new build
  as control, 200 statements per mode), the median per-statement ratio of
  that build's latency to the new one's stayed inside the control's
  spread for plain, phrase and prefix queries (40,000: 1.000, 1.003 and
  1.000, control 0.999, 0.998 and 0.998; 3,500: 1.001, 1.002 and 0.998,
  control 0.998, 0.998 and 0.999), with identical answers. 3.7.0 took 18-20
  s per query on the 40,000 store, and on the 3,500 store its median plain
  and phrase queries took 1.35 and 1.61 times as long and its prefix
  queries 18 s. Scoring only the unflushed documents that can reach the
  top `k` was paired the same way against the build before it (stores
  written by 3.7.0, 200 statements per mode, identical answers): on the
  40,000 store the earlier build's median plain and prefix queries took
  1.150 and 1.116 times as long (control 0.996 and 0.992) and phrase
  queries 0.990 (control 0.996, its 10th-90th percentile 0.946-1.035); on
  the 3,500 store all three stayed inside the control's spread (1.008,
  0.988 and 1.006, control 0.996, 0.999 and 1.001).
- **A full-text search that outgrew its memory model fell back to the
  exact scan (also in 3.7.0).** When a search of a full-text index segment
  finished having used more working memory than it had reserved, the read
  was retried as the exact scan of the whole label, which reads every
  document. In the two runs of the 825,000-document scenario below that had
  failures, 25 and 23 searches fell back this way during the run, next
  to the 503 `memory_pressure`, read-slot `overloaded` and client timeouts;
  the run without failures had no such fallback. The search's answer is
  exact either way, so it is now kept and the gap is logged (`text v4
  search modeled more bytes than it reserved`); builds with debug
  assertions still fail it. In two runs of that scenario after this
  change no request failed (23,749 and 24,745 answers), no search fell
  back to the exact scan, and peak resident memory was 13.8 GB and 13.2
  GB. The gap itself (reproduced with a small decoded-block cache) came
  from the read-ahead of a search's posting lists: its first round skips
  the blocks the decoded-block cache holds, and when the cache dropped
  such a block (other searches filling it) before the search reached it,
  the search read a whole read-ahead window again and queued it behind the
  blocks it still held, so the same block was missing again further on and
  each such gap queued one more window it had not reserved (logged up to
  19.6 MB against 2.4 MB reserved). The read now fills only the gap, in
  front of the queued blocks, so a list holds at most the one window its
  search reserved; hits and scores are unchanged.
- **A 1 GiB engine was killed by a small vector write load (3.7.0 stalled
  or was killed too).** Where the kernel's transparent huge page mode is
  `always`, the allocator's heap was backed by 2 MiB pages, and memory it
  gave back stayed resident: resident memory stayed far above the memory
  in use and no purge brought it down. In a container limited to 1 GiB
  (`NAMIDB_MEMORY_MAX_BYTES` 858,993,459, `NAMIDB_CACHE_MAX_BYTES` 256
  MiB, engine on 7 CPUs), a 50,000 x 768 vector base taking 100 rows a
  second held 826-1,002 MiB resident with 9-121 MiB in use (up to 928 MiB
  of it in huge pages): the guard refused every statement after the first
  30 seconds, 3,800 rows were written in ten minutes, and the cgroup
  killed the process. Under an 8 GiB ceiling the server now turns
  transparent huge pages off for its own process (`MIMALLOC_ALLOW_THP=1`
  or `NAMIDB_MEMORY_SMALL_PLAN=0` keeps the kernel's setting); without a
  ceiling nothing changes. The same run with the change was not killed in
  15 minutes: 90,100 rows written (100 a second), 42,052 queries answered
  (p50 / p99 16.4 / 42.3 ms), at most 858 MiB resident. 3.7.0 stalled in
  that run: 2,141 queries answered (one waited 867
  s), 50,900 rows written (42 a second), 323 queries refused. At the same
  ceiling and cache without a cgroup (6 CPUs, Cohere 200,000 x 768, `ef`
  64, one run each), vector search answered 7-9 % more queries a second at
  `k = 10` and 36-50 % more at `k = 100` with huge pages off, and loading
  the 200,000 rows took 42-50 s against 39-47 s with them on (3.7.0: 29-41
  s, its index ready 50-75 s after the load against 20-40 s; one run of
  each 3.8 build took 126-144 s).
- **A 1 GiB engine under a sustained vector load still reached its
  backstop.** With huge pages off, resident memory under the same load
  (768 dimensions, 100 rows a second, on 2 CPUs) climbed to 841 MiB in 60
  minutes against the 860 MiB backstop, and 2 queries got a retryable 503.
  What held it: the memory in use (caches, the vector tail tiers and the
  work of each base build) plus 180-290 MiB the allocator kept, about half
  of it memory freed by the writes and not yet returned during the purge
  delay. Freed memory now goes back to the operating system at once while
  30 % of the ceiling or more is in use on a ceiling under 8 GiB
  (`NAMIDB_ALLOCATOR_PROMPT_IN_USE_PERCENT`, until the memory in use is
  under 25 %; the allocator's prompt-return mode, which 3.7.0 already
  entered from 80 % of the ceiling resident). Under that load 26-75 % of
  the ceiling is in use, so the engine stays in that mode. Same load, 60
  minutes, on the final 3.8.0 code: 360,100 rows written, none refused, no
  errors, resident memory at most 737 MiB (10-minute medians 454-610 MiB,
  no growth); in seven runs of this code the peak was 737-790 MiB with
  nothing refused (see **Known limits**). The release candidates got
  there with a fixed purge delay of
  0 at a ceiling of 1 GiB or less (four runs: 757-776 MiB, one of them
  8 MiB over 75 % of the container) and of 1 s up to 8 GiB (the same build
  with 1 s at 1 GiB reached 864 MiB and refused 24 queries and 1 write in
  one run, 796 MiB and 3 refused queries in another), and that made reads
  on small engines slower than 3.7.0 (next entry). On a 2 GiB container
  (ceiling 1.6 GiB) the same load holds 20-27 % of the ceiling in use: the
  allocator keeps freed memory for 10 s as 3.7.0 did, and resident memory
  peaked at 1,297 MiB (63 % of the container, 79 % of the ceiling, where
  the 80 % rule takes over) against 1,071 MiB with the candidates' 1 s
  delay; 360,100 rows written, nothing refused, no errors (one run each).
  A lower `NAMIDB_ALLOCATOR_PROMPT_IN_USE_PERCENT` makes a 2 GiB engine
  under such a load return memory sooner (not measured).
- **Small engines read slower than 3.7.0 (3.8.0 release candidates only).**
  Under an 8 GiB ceiling the candidates returned freed memory after 1 s
  (at once at a ceiling of 1 GiB or less) whatever was in use, and the
  watchdog purged retained memory at any level. A read that reuses its
  working memory faulted it in again every time: a read that gathers 400
  values of 4 KB over an unindexed filter (one server per core, a medium
  read every 5 s among point reads every 50 ms, 300 s, 59 reads per
  server) took 2.1x as long as on 3.7.0 at 921 MiB (median 146-165 ms
  against 65-82 ms; about 71,000 page faults per read against 8,000-16,000)
  and 30-45 % longer at 1.6 to 6.4 GiB. Freed memory now goes back at
  once only in prompt-return mode (see the entry above) and the busy
  retained purge runs only there. Measured with the same read, every
  engine on its own core of one machine at the same time, two copies of
  3.7.0 built by the same toolchain as the control (they differed by up to
  7 %), 59 reads per engine per run: the read now takes 2-13 % longer than
  3.7.0 on average at 921 MiB (seven runs: mean 79.6-87.2 ms against
  71.8-81.2 ms), 2-8 % at 1.6 GiB (five runs), and is level at 512 MiB
  (-4 % to +5 %, three runs) and 6.4 GiB (-2 % and +1 % in two runs, +12 %
  in a third); its p90 is within 1 % of 3.7.0's or below in every run (see **Known
  limits** for what is left). Vector search on a 200,000 x 768 store (16
  connections, 2 CPUs per engine, three rounds of 30 s per `k`, the
  second 3.7.0 copy within 7 %) is now faster than 3.7.0 in the tail as
  well: in a 1 GiB container `k` = 100 took 15-21 % less time at the
  median and 10-17 % less at p99 (three runs; the candidate's p99 was
  20-31 % above 3.7.0's in earlier runs), 28-30 % and 21-25 % less in a
  2 GiB container (two runs), 44 % and 33-35 % less in an 8 GiB one (one
  run); `k` = 10 24-27 %, 57-60 % and 62 % less at the median. The busy retained purge
  also no longer fires every 5 s on an idle large engine whose retained
  memory sits in huge pages and cannot be returned (118 purges in 600 s
  idle on a 9 GiB engine before).

- **Opening a namespace with a large unflushed WAL took about twice as long
  as on 3.7.0 (3.8.0 release candidates only).** To count the property
  names of the rows replayed from the WAL, and to check their values
  against the limits, the open decoded every replayed node whose
  properties are stored in the binary form (any node with a list of
  numbers, a vector or bytes) into a full property map. It now walks the
  stored bytes: it reads each name and skips each value while checking its
  depth, size and nested key lengths, so the same names are counted and
  the same values reported, without building the values. A test counts the
  decodes of 200 replayed binary nodes (200 before, 0 now). Measured on a
  test machine (2,000,000 nodes with a list each, written by 3.7.0 and
  killed before a flush; the time from start to a healthy `/v0/health`,
  median of four paired rounds on the same cores, with a second copy of
  each build as control): 3.7.0 1.93 s (its copy 1.93 s), the build
  before this fix 3.83 s, a later release candidate 2.02 s (its copy
  2.02 s), which still spent 0.25-0.27 s between the writer opening and
  listening on that walk (0-6 ms on 3.7.0). Two more changes since: the
  walk runs on a thread of its own once the open has returned, so the
  server listens without waiting for it (the first write or flush waits
  for what is left of it, so no write is ever checked against a partial
  name count, and `/v0/health` reports `stored_values` once it ends;
  `NAMIDB_OPEN_SCAN_INLINE=1` walks before listening, as the release
  candidates did); and the replay reads each row's payload in one piece.
  The payload went through the decoder one byte at a time, the replay's
  hottest loop, and that loop ran about 0.5 s longer for 2,000,000 rows
  whenever the process's stack happened to start at an unlucky offset,
  which is random per start, on 3.7.0 as on 3.8.0 (the 0.5 s steps in
  every earlier measurement of this open). The bytes written are
  unchanged, so 3.7.0 reads this build's WAL segments and memtable
  snapshots and this build reads 3.7.0's; a test compares them with the
  old encoding and checks that a payload is read in one call. Measured
  on a test machine with the store above (each build its own copy, one
  server at a time on the same 4 cores, order rotating, a second copy of
  3.7.0 and of this build as controls): process start to listening
  1.01-1.04 s in all sixteen rounds of two runs of this build and its
  copy, against 1.39-1.92 s for 3.7.0 and its copy; start to a healthy
  `/v0/health` 1.03-1.07 s against 1.41-1.94 s. Every open counted
  2,000,000 nodes. A write sent the moment the server listens waits for
  the walk (0.23-0.24 s of its 0.26 s in two such runs); writes killed
  with `kill -9` right after they were acknowledged were all there,
  once, when 3.7.0 and this build reopened the store.

- **Bulk updates, updates by an unindexed match and reads of wide list
  values were 8-13 % slower than 3.7.0 (3.8.0 release candidates
  only).** Two costs were found with a profiler. The byte readers of the
  node property decoder had stopped being inlined, so every value read
  made several extra calls; they are inline again. And the HTTP response's
  size estimate, which counts a node once for every row that returns it
  (see the node ledger above), walked every value of every row again,
  where 3.7.0 reused the size each row had already remembered. A row now
  also remembers whether its estimate met a node charged once to the
  statement's ledger; a row that met none has the same size either way,
  so the response reuses it, and only rows that hold such a node (or may,
  after a binding was added) are walked. A test checks that remembered
  rows without such a node are not walked again, and that rows holding
  one, their copies and a row a node was bound into still count the node
  for every row. Measured on a test machine (20,000 nodes of 20
  properties, one of them a list of 1,000 integers and one a map; two
  runs on separate cores, three rounds each, binaries rotated, a second
  3.7.0 copy as control, within 1.1 % of 3.7.0 at the median), against
  3.7.0: `MATCH (n:B) RETURN n.l, n.m` 1.2-2.4 % faster (the build before
  these fixes, in the second run: 9.6 % slower), 20 updates matched by an
  unindexed property 7.5 % faster in both runs (before: 10.1 % slower),
  and `MATCH (n:B) SET n.g = ...` 2.4-3.0 % slower (before: 13.4 %
  slower); a second set of three paired runs put it 0-1.2 % from 3.7.0,
  within or at the edge of a second 3.7.0 copy's spread (see **Known
  limits**). Relationship and node writes (200,000
  nodes, 400,000 relationships, three rounds) with the decoder fix were
  level with the build before it.

### Known limits

Found in the release verification and not fixed in 3.8.0; each one also
affects 3.7.0 unless it says otherwise.

- **A read that reuses much working memory is still slower on a small
  engine than on 3.7.0 (3.8.0 only).** The read of 400 values of 4 KB
  described under **Fixed** takes 2-13 % longer on average than on 3.7.0
  at 921 MiB (seven runs) and 2-8 % at 1.6 GiB (five runs), with 20-110 %
  more page faults per read, and its median up to 28 % longer in a single
  run at any ceiling from 512 MiB to 6.4 GiB, while its p90 stays within
  1 % of 3.7.0's or below (the release candidates: 2.1x). Part of it is
  that small engines let idle runtime threads go after 10 s (3.7.0: 60 s),
  so a read load keeps starting threads that fault their heaps in again:
  with `NAMIDB_RUNTIME_THREAD_KEEP_ALIVE_MS=60000` the read was level
  with 3.7.0 in two of three runs at 921 MiB (mean 75.6-77.5 ms against
  71.8-76.5 ms; in the third 81.8-82.7 ms against 74.2-77.8 ms) and in
  both runs at 1.6 GiB. But a 1 GiB engine under the sustained 768-dimensional
  write load with 60000 reached 780 MiB resident after 24 minutes and
  refused one statement (one run, stopped there), where 10 s holds it at
  737 MiB with none refused, so 10 s stays the default; an engine that
  mostly reads and stays far from its ceiling can set 60000. The rest is
  not found. Point reads in the same runs took 0.26-0.27 ms at the median
  against 3.7.0's 0.23-0.24 ms, the same with the release candidates and
  with `NAMIDB_MEMORY_SMALL_PLAN=0`; not found either.
  All of this holds while less than 30 % of the ceiling is in use. An
  engine that holds more, for example a small engine whose cache has
  filled (one with a cache budget of about 31 % of the ceiling), stays in
  prompt-return mode and reads as the release candidates did: with a
  512 MiB container (ceiling 410 MiB, cache 128 MiB) warmed by 50,000
  values of 4 KB, the same read took 157-166 ms on average against
  3.7.0's 85-104 ms (1.6-1.9x, two runs), and 2.0x at 921 MiB with the
  mode forced on. With `NAMIDB_ALLOCATOR_PROMPT_IN_USE_PERCENT=40` that
  read was level with 3.7.0 (85 ms), but the 1 GiB engine under the
  sustained write load then reached 783 MiB resident and refused a
  statement after 24 minutes, so 30 % stays the default. Entering the
  mode only when resident memory is also near the ceiling may avoid both;
  it is not in 3.8.0.

- **Flushes and compactions with very many property names are slower on
  a small engine than on 3.7.0 (3.8.0 only).** With 40,000 distinct node
  property names in the namespace and a 4 GiB ceiling, a flush of 1,000
  nodes took 4-13 % longer than on 3.7.0 and a compaction 3-9 % longer
  (paired rounds of the final build by three independent runs; two 3.7.0
  copies were within 1-5 % of each other). Part of the cause is that
  small engines (ceilings under 8 GiB) turn transparent huge pages off for
  the process (see **Changed**): with `NAMIDB_MEMORY_SMALL_PLAN=0` the
  same flush took 1-4 % longer than on 3.7.0, and with
  `MIMALLOC_ALLOW_THP=1` alone it was level in some rounds and not in
  others. With no memory ceiling set the flush was level. Huge pages stay
  off on small engines by default because they raised the resident peak
  of a 1 GiB engine under a sustained vector load.

- **Late in a long vector write load, searches on a 1 GiB engine are
  slower than on 3.7.0 (3.8.0 only).** In a 60-minute load of
  768-dimension vectors at 100 rows a second into a 1 GiB container with
  one connection searching in a loop, the searches of the last 20 minutes
  (each one also covering about 290,000 rows not yet in a vector base)
  took 13-27 % longer than on 3.7.0 in two paired runs. Over the whole
  hour 3.8.0 answered more searches (about 61,000 against 41,000, mean 59
  ms against 88 ms) and refused none, where 3.7.0 refused 16-36.

- **A store is larger right after a bulk load (3.8.0 only).** After the
  same load of 3.2 million nodes and 17 million relationships, a flush
  and a clean stop, the store directory was 17-23 % larger than 3.7.0's
  (two rounds; the counts were identical and the load itself was about
  12 % faster). The size after later compactions and the orphan sweep was
  not measured.

- **Allocation-heavy work pays a little for the memory guard's
  allocation counter (3.8.0 only).** The `in_use` basis of the memory
  guard (see **Added**) counts every allocation and free in a per-thread
  counter. In one two-round run on a test machine (the 20,000-node
  workload of the update entry in **Fixed**), a build with the counter
  removed was about 2 % faster on `MATCH (n:B) SET n.g = ...` and on the
  wide list read, and about 5 % on the updates matched by an unindexed
  property, than the same build with it. Against 3.7.0 the bulk update
  measured 0-3 % slower across five paired runs (within or at the edge of
  a second 3.7.0 copy's spread in three of them).
  Those figures predate the change that counts small blocks before the
  allocator is called (see **Changed**, bulk `CREATE`): that change removed
  about half of the counter's instructions on a bulk `CREATE` and has not
  been measured on this workload.

- **A bulk `CREATE` of nodes with one integer property, or under a property
  index, runs about 3 % more CPU than on 3.7.0 (3.8.0 only).** After the
  fixes listed under **Changed**, the integer-only `CREATE` of 300,000
  nodes ran 2.8 % more user-space instructions and 3.2 % more CPU cycles
  than 3.7.0 (per-round cycle ratio 1.024-1.041; a second 3.7.0 copy
  0.987-1.008), and 200,000 indexed nodes created in batches of 10,000
  3.5 % and 2.9 % more (cycle ratio 1.022-1.034; copy 0.993-1.005); the
  string `CREATE` is level. What is left is spread thin over the write path
  (no function accounts for more than about 2 % of the statement's
  instructions in a profile diff); not traced further in 3.8.0.

- **A scan `SET` or a bulk `SET` runs about 4-5 % more CPU than on 3.7.0
  (3.8.0 only).** On the release build, with the stores on a memory file
  system (six paired rounds per shape, a second 3.7.0 copy as the
  control), the scan `SET` below took 6.1 % longer than 3.7.0 (rounds
  2.9-7.5 %; the control 0.8 % faster to 1.6 % slower) with 12 % more
  instructions, the bulk `SET` of wide nodes 3.5 % longer with 1.6 %
  fewer cycles (the extra time is spent waiting, not traced), and 200,000
  indexed nodes created in batches 4.8 % longer (the control 1.4 % faster
  to 3.8 % slower); the integer-only and string `CREATE`, relationship creation and
  the wide-node load were within the control. Earlier measurements: `MATCH (n:P) SET n.w = n.v + 1` over 300,000 nodes ran
  8.1 % more user-space instructions and 5.4 % more cycles than 3.7.0 (4
  paired rounds; the earlier 3.8.0 build +13.8 % and +9.6 %), and
  `MATCH (n:B) SET n.g = $v` over 20,000 nodes of 20 properties 6.8 % more
  instructions and 4.4 % more cycles (the earlier 3.8.0 build 7.0 % and
  3.0 %: the same instructions, 1.4 % more cycles, in 4 rounds and in 6
  rounds of the build before the decode change). Not traced further in
  3.8.0.

- **A 1 GiB engine under a sustained vector load can pass 75 % of its
  container.** With freed memory returned at once (see **Fixed**),
  768 dimensions at 100 rows a second for 60 minutes (ceiling 819 MiB)
  peaked at 737-790 MiB resident in seven runs of the final code, above
  768 MiB in three of them, 23-28 minutes in, when a leveled compaction of
  about 530 MB of node data runs during vector base builds (757-776 MiB in
  four runs of a release candidate). Nothing was refused and no process
  was killed; a rule that returned memory sooner stopped 2-7 running
  queries at the 860 MiB backstop in the same test, so it is not in 3.8.0.
  The peaks are memory in use: about
  315 MiB of caches and vector tail tiers, each base build's work, and
  120-150 MiB of partly used allocator pages that cannot be returned.
  Only 60-minute runs on 2 CPUs were measured. A 600,000 x 128 base
  taking 300 rows a second, which killed 3.7.0 and the 3.8 build without
  the huge-page change, ran 600 s with it: not killed, 67,166 queries
  answered (p50 / p99 8.89 / 17.14 ms), 180,100 rows written (300 a
  second), no refusals, at most 764 MiB of anonymous memory, and every row
  in the store before and after a restart. Give such loads 2 GiB for
  headroom.
- **Full-text reads with native filter groups or inside a transaction,
  past 5,000 unflushed documents,** take the exact scan of the label (see
  **Fixed**): the shared analysis of the unflushed documents does not
  carry their filter values or a transaction's staged rows. The early
  flush ends it; `NAMIDB_SEARCH_FRESH_TEXT_MAX_DOCS` sets the bound.
- **Full-text reads during a large bulk load cost more until the flush
  catches up.** They no longer fail or take the exact scan (see **Fixed**),
  and a top-`k` read scores only the unflushed documents that can still
  reach its top `k`, but the reads still compete for CPU with the load and
  with the background flush that folds the documents into the index.
  Measured during a 600,000-passage load (1,000-row batches) into an
  index of 800,000 passages with 40,000 more unflushed, 64 connections
  querying for 300 s, the loader and the client on CPUs of their own. With
  8 engine CPUs, three runs each of plain, phrase and prefix reads had no
  failed request and no read over 2 s (slowest 1.2, 1.6 and 1.3 s); the
  3.8 build before the change, in one run each, had 38 prefix reads over
  2 s (slowest 2.9 s) and served 26-42 % fewer plain and prefix reads.
  With 5 engine CPUs, 10, 29 and 5 of 61,439, 32,550 and 85,223 plain,
  phrase and prefix reads took longer than 2 s (slowest 2.3, 2.6 and 2.1
  s), against 473 of 56,787 plain reads (slowest 4.6 s) before the
  change; phrase reads on 5 CPUs at 64 connections took over 2 s also
  after every unflushed document had been flushed, so those are the
  index's own phrase cost at that load, not the unflushed documents. An
  independent repeat on 5 CPUs had 9, 68 and 3 reads over 2 s. The largest
  cost left in a plain read there was a count of every unflushed node row,
  made to choose how hits are loaded although below 4,096 hits the count
  cannot change the choice; it is no longer made then, and the count is now
  kept by the memtable instead of walked. With that change (one run each,
  not paired) plain reads had none over 2 s (77,362 reads, slowest 1.94 s)
  and phrase reads 67 (slowest 2.3 s). Phrase reads were then made cheaper
  (the window scorer's jump to documents holding every phrase term, phrase
  blocks kept decoded with their positions, the cheaper unflushed phrase
  check; see **Changed**). Same 5-CPU layout, same harness, same machine,
  sequential runs: the build before served 34,469 phrase reads with 82 over
  2 s (slowest 2.2 s) spread over the whole 300 s; with the changes three
  runs served 130,896, 132,033 and 123,730 phrase reads with 24, 7 and 0
  over 2 s (slowest 2.9, 2.4 and 0.8 s; p99 0.38-0.39 s). Every remaining
  slow read fell in the first 30 s, while the load commits (one of them
  waited on a 2.2 s carry of the unflushed-document analysis just after a
  flush); after that no phrase read took 1 s. The load itself took 37, 34
  and 62 s in those runs; the run with no slow read had the slowest load.
  Plain and prefix runs of the same build had 4, 0 and 0 and 0, 0 and 0
  reads over 2 s (slowest 2.07 and 1.79 s), and the build before had 2
  plain reads over 2 s (slowest 2.05 s) on the same cores, all in the load's
  first 30 s. An independent check of the release build on 5 engine CPUs
  had 8 of 71,726 plain reads over 2 s in one run of three (slowest
  2.12 s, all in the first 30 s; the build before: 0, 3 and 21, slowest
  3.09 s). So on 5 engine CPUs a read can still wait over 2 s while a
  600,000-row load commits; earlier runs with 8 engine CPUs had none.
- **The first reads after opening a store with a large WAL can finish
  later than on 3.7.0 (3.8.0 only).** 3.8.0 answers health sooner after
  opening such a store, and its warm-up label counts then run beside the
  first statements: four concurrent full-scan reads sent right after
  health answered finished 0.4-1.5 s later than on 3.7.0 (start to last
  answer 6.9-8.2 s against 5.9-6.6 s, paired rounds). With
  `NAMIDB_WARM_COUNT_SEED_MAX_ROWS=0` the same reads finished in
  5.8-5.9 s, below every 3.7.0 round. On one CPU the first acknowledged
  write came 130-160 ms after 3.7.0's fastest one, inside the spread of
  two 3.7.0 copies.
- **A row of a long pattern compares each relationship with every earlier
  one.** Planning a pattern is linear in its steps (see **Fixed**), but
  when a hop runs it still checks the relationship it binds against each
  relationship the clause bound before it, so the work per complete row
  grows with the square of the steps (memory stays linear). It matters
  only for patterns of hundreds of steps that match many rows; written
  patterns are far below that. A pattern still has at most 2,048
  relationship steps (parse limit).
- **A periodic orphan sweep beside a long compaction step keeps more.**
  The sweep no longer waits for a long step (before it waited 4.4 and 7.6
  minutes behind one Nodes merge in soaks with 8 writers); it runs beside
  it within `NAMIDB_SWEEP_IDLE_WAIT`. Beside a step it keeps the objects
  of the step's basis manifest until the step ends, and every unreferenced
  SST object younger than the step plus 15 minutes, so with a
  `--sweep-min-age` below that, orphans of failed uploads wait longer; it
  leaves `build/` and restore point thinning to a sweep that gets the
  gate. It also costs a little write throughput under sustained ingest.
  Measured in a replica soak: a 21-minute load of 8 writers with a
  replica reading every 5 s, the engine on 3 CPUs,
  `NAMIDB_COMPACTION_INTERVAL=30s` and
  `NAMIDB_SWEEP_SUPERSEDED_MIN_AGE=60s`, two runs at the same time on
  separate CPUs, the CPU sets swapped between rounds. With sweeps beside
  steps on (the default) against the same build with
  `NAMIDB_SWEEP_BESIDE_STEPS=0`, in five rounds: every sweep started
  within 30 s of being due (off: waits of up to 4.4 minutes), the store at
  the end of the load held 3.9-7.4 GB instead of 11.5-15.4 GB (32-59 % of
  it), and the rows written were 0.5 % fewer on average (+0.04 % to
  -0.91 %, fewer in four of five rounds), while two runs of the same
  setting differed by 0.06 % and 0.26 %; in one round the sweeps ran for
  69 s in all during the load, against 26 s with them off. Paired rounds
  against 3.7.0 read 0.4 % to 1.2 % fewer rows (four rounds, 0.7 % on
  average; two copies of one build differed by 0.0-0.3 %), with a store
  of 4.8 and 10.1 GB instead of 14.8 and 21.3 GB in the two rounds whose
  stores were measured. These runs used the aggressive settings above.
  At the default settings the cost is within run-to-run noise, and so is
  the saving: a store of 15.3 million rows, 4 writers and the engine
  sharing one CPU, 20-minute rounds of two runs at once on separate CPUs,
  the CPUs swapped between rounds. With sweeps beside steps on, the rows
  written were -0.8 % and +3.2 % against `NAMIDB_SWEEP_BESIDE_STEPS=0`
  and -0.7 % and -0.8 % against sweeps held off for the whole load (as
  3.7.0, which never sweeps under ingest), while two runs of the same
  build differed by 4.3 %; the stores at the end differed by under 1 %.
  At these settings each sweep beside a step (three per round) stopped at
  its 5 s budget after loading the 23-27 manifest versions it keeps live
  and reclaimed almost nothing, while with the setting off the one sweep
  that got in between two passes, after waiting about 3 minutes,
  reclaimed 402-741 superseded manifests and their WAL segments: on a
  large store under sustained ingest, a sweep beside a step does not get
  through the superseded manifests, and one that gets the gate does.
  Every acknowledged row was counted in all ten runs. In the replica
  soak, during machine-wide stalls sweeps started up to 69 s late, and
  nothing was lost in any run: every acknowledged row read back on the
  primary, on the replica, after a restart, and from 3.7.0 opening the
  store. With the aggressive settings, `NAMIDB_SWEEP_BESIDE_STEPS=0` gives
  the throughput back and keeps the larger store.
- **Filtered vector search, member scan.** A filtered search whose members
  are spread over the corpus can miss a true top-`k` member: 21 of 57,600
  searches over 1,800 index builds at 16 dimensions (the widening route was
  exact every time). A bound that cannot fail cost 1.8-5.1 times the
  member scan's warm latency at 16-64 dimensions (2.8 times at 384) and
  its candidate list is held outside the search workspace's plan, so it is
  not the default:
  `NAMIDB_VECTOR_MEMBER_SCAN_EXACT=1` turns it on (see **Added**).
- **Short reads, and Interactive 6, 8, 13 and 14, are up to a few percent
  slower than on 3.7.0.** Measured on one LDBC SF1 store loaded by 3.7.0,
  every server on its own copy that it compacts when it opens (as an
  upgrade does), the final 3.8.0 build paired with two copies of a 3.7.0
  build of the same toolchain on the same cores (20 official parameters,
  warm; short reads 150 passes per round, complex reads 7; rounds in
  rotated orders, with other work running on the same machine). Of the short
  reads (under half a millisecond), IS1, IS3, IS4, IS5 and IS7 took about
  2% longer on average over four rounds (-0.6% to +3.2% per round,
  usually more than the two 3.7.0 copies differed, 0.5-3.5%), IS2 1.6%
  less and IS6 the same; with less other work the same comparison stayed
  within the 3.7.0 copies' spread (IS3 +0.8-1.3% on average), and each
  server alone used about 15% less CPU per short read than 3.7.0 and
  answered faster. Of the complex reads, in two rounds, IC6 took 0.2% and
  1.7% longer, IC8 1.5% and 0.6%, IC13 (under half a millisecond) 1.7%
  and 6.0%, and IC14 1.7% and 0.1%, each beyond the 3.7.0 copies'
  spread in one of the two rounds; IC1 and IC2 were level (-1.1% to
  +0.3%), and IC3, IC4, IC5, IC7, IC9, IC10, IC11 and IC12 were 4% to 3.4
  times faster. In further paired rounds on the store as an upgrade
  leaves it, IC6 took 1.1% to 2.3% longer than 3.7.0 in four rounds of
  four, beyond the 3.7.0 copies' spread (0.0-1.2%) each time, with
  `NAMIDB_NODE_CHARGE=holder` about half a point faster than the default,
  so most of it is outside the node ledger; IC14 took 0.4% to 1.9% longer
  and IC12 run on its own was level (-0.2% to +0.8%). In the rounds of
  the release build itself, on the same store as an upgrade leaves it
  (four short rounds and two complex, test builds running on other cores
  of the host), the short reads averaged -2.0% to +1.4% against 3.7.0:
  IS3 took 1.4% longer (beyond the 3.7.0 copies' spread in two rounds of
  four), IS1 0.6% (beyond it in one), IS4, IS5 and IS7 were level and IS2
  and IS6 2.0% faster; IC14 took 0.8% and 0.9% longer, IC13 3.0% longer
  in one round and 1.1% less in the other, IC6 2.0% and 1.0% less, IC8
  was level, IC1 and IC2 0.4% and 2.5% faster on average, and IC3, IC4,
  IC5, IC7, IC9, IC10, IC11 and IC12 5% to 68% faster.
  A last set of paired rounds of the release code (two copies of each
  build, 14 cores of the host shared by the servers, two more for the
  client, per-pass intervals) found the following. Short reads: with four
  servers sharing the cores, IS1 took 0.7% to 2.8% longer, IS3 1.4% to
  4.0%, IS4 0.0% to 2.0%, IS5 1.1% to 2.9%, IS6 -0.5% to +1.0% and IS7
  0.6% to 1.9%, while IS2 took 0.2% to 1.2% less (three rounds of 600
  passes; beyond the 3.7.0 copies' spread for IS1, IS3, IS5 and IS6 in two
  of them, IS4 in one). An independent check with each server on cores of
  its own found the same: IS1, IS3 and IS5 1.2% to 3.1% longer (IS3 2.4%
  to 2.9% on average per copy). Rounds with an
  unbalanced mix of builds on shared cores (seven servers, five of one
  build) showed 3.8.0 faster or slower depending on which build had run
  the request before, so they are not counted. A profile of IS1 and IS3 (each build alone)
  shows about 10 microseconds more of the server's own work on every short
  read (spread over a dozen 3.8 additions of 0.3 to 1.3 microseconds each:
  the label prefilter of equality lookups, the per-statement metrics, the
  read admission's lanes, the error-contract and memory-admission layers
  of the HTTP stack) and correspondingly less kernel time. In four rounds of IC6 and IC14 only (IC13
  too in three; 10-12 passes), IC6 took 1.4% to 1.8% longer than 3.7.0
  (beyond the 3.7.0 copies' spread in two) and 0.1% less to 0.8% longer
  with `NAMIDB_NODE_CHARGE=holder` (inside that spread in three), so in
  such rounds the node ledger costs IC6 about one point; 3.7's range-cache
  eviction (`NAMIDB_RANGE_CACHE_EVICTION=lru`) did not change it. Run
  alone, IC6 executed about 3.6% more instructions than 3.7.0 (about 2.5%
  with `holder`), with the same cache misses; the ledger's own work per
  node (its charge, its credit) is under 0.3% of IC6's CPU in a profile.
  In two rounds of all fourteen complex reads in turn (as the release
  build's rounds above ran them) IC6 was 1.8% and 1.6% faster than 3.7.0
  (2.5% with `holder`), so which of the two is faster on IC6 depends on
  what the server ran before it. `holder` is no remedy for the default: in
  a round of short reads it made IS1, IS3, IS4, IS5 and IS7 1.2% to 2.7%
  slower than 3.7.0 while the default build was 1.0% faster to 0.8%
  slower. IC14 took 0.2% to 1.9% longer in those six rounds (beyond the
  3.7.0 copies' spread in four), with `holder` -0.2% to +1.4%, while using
  no more CPU per read than 3.7.0 (seven rounds of the independent check:
  1.5% on average, 1.1% to 1.9%). IC13 (under half a millisecond) took
  longer in 10 of 11 rounds, about 2% on average (-2.3% to +8.0%; the
  3.7.0 copies differed by 1.0-7.8%). A round
  on a heavily loaded host (the 3.7.0 copies 2.3% apart on IC6) had IC6
  1.9%, IC14 2.4% and IC13 5-8% longer. Two final rounds of the release
  build (two copies of each, 150 short and 7 complex passes) had IS3 1.6%
  and 2.9% longer, IS1 and IS4 0.6-1.5%, IC14 1.3% and 0.8%, IC13 3.7%
  and 0.8% (inside the 3.7.0 copies' spread), IC6 1.6% and 3.4% faster.
  (The CPU per request these rounds reported came from a script that
  credited each server's CPU to another build; see the counts below.)
  IC14's remainder was the memory guard's allocation count (a build
  without it was level with 3.7.0); with the cheaper count IC14 is level
  with 3.7.0 (three paired rounds: -0.2 % to +0.1 %). IC13 stays about
  2 % longer (+0.4 % to +2.9 % in five paired rounds of 10 passes, beyond
  the 3.7.0 copies' spread in two of them). A store that
  3.7.0 left with an L0 backlog is
  compacted at open by 3.7.0 and by 3.8.0 alike, into the same SSTs (byte
  for byte but for file ids and timestamps); a server that opens a store
  an earlier process compacted (an upgrade of a store 3.7.0 already
  compacted, or a restart; 3.7.0 and 3.8.0 alike) served IC1 up to 8%
  slower than one that compacted the store itself in one round of four
  and level in the others; the cause is not established. 3.8.0 on a store
  3.7.0 compacted was level with 3.7.0 on IC1 (-0.4% and 0.0%).
  Counted per read (instructions of the request threads, `perf stat` per
  thread, each build alone on the store as an upgrade leaves it, its
  background work after the warm-up finished first; release builds of the
  same toolchain), 3.8.0 executes fewer instructions than 3.7.0 on every
  short read: 1.04 M against 1.25 M over IS1-IS7 in turn, 871 k against
  879 k on IS3, 259 k against 271 k on IS1 and IS4, and 256 k with the
  single-candidate change of the label prefilter (see **Changed**). With
  that change, in three paired rounds of IS1-IS7 (400 passes; two copies
  each of 3.7.0, of the build without the change and of the build with
  it, orders rotated) the build with it was beyond the 3.7.0 copies'
  spread on no short read, the build without it on six kinds in one round
  and two in another. In three rounds of two copies of 3.7.0 and two of
  the build with it, it was beyond that spread on IS1 (+0.9%) and IS3
  (+1.4%) in one round (the 3.7.0 copies 0.2% and 0.5% apart), faster
  than 3.7.0 on every short read in another, and inside the spread in the
  third, where IS3 still took 3.4% longer on average (the copies 2.5%
  apart). In those rounds IC14 took 1.4% to 1.7% longer than 3.7.0
  (beyond the spread in two rounds of three) and executed about 2% more
  instructions; a build without the allocation count behind the memory
  guard's measure of memory in use was level with 3.7.0 on IC14 in the
  same rounds, so the count's work on every allocation and free was what
  IC14, which allocates and frees an expression temporary per row, paid
  for. The cheaper count of the release build (one thread-local add, an
  unsigned compare and a store per allocation and per free) makes IC14
  level with 3.7.0 (see above); IC13 stays about 2% longer.
- **A node SST holding a value an earlier release acknowledged has no
  property pages.** Such an SST (see **Fixed**) answers its property reads
  from the SST body, as 3.6 did, until its rows are rewritten to values the
  pages can store and it is merged again. 3.7.0 opens and reads a store
  3.8.0 flushed this way, reads the values and flushes new writes; its
  compaction of that SST fails as every 3.7.0 flush of those rows did, until
  the rows are rewritten or deleted (checked in local Docker). A node value
  nested past about 62 levels stays unreadable for 3.7.0, as it was before
  the upgrade.

## [3.7.0] - 2026-12-08

3.7.0 is a minor release. Flushes build their SSTs in parallel and take
seconds instead of minutes, so sustained batch ingest no longer runs into the
memtable bound and the engine holds less memory; restore points can be thinned
(opt-in); manifest bodies are smaller; and opening an idle namespace no longer
lists the write-ahead log its restore points keep, which took over ten seconds
on large ones. Cypher answers that differed from
openCypher (comparison chains, value semantics, pattern forms in expressions,
unbounded `shortestPath`) are fixed, and graph reads do less work: in-memory
adjacency is on by default and smaller, top-k and aggregates stream through
expansions, correlated subqueries reuse their answers within a statement,
chains toward a bound node walk from it, whole-pattern `OPTIONAL MATCH` runs
as a hash join, endpoints are read only for the properties a query uses,
relationships are read a frontier at a time, rows share their node values,
and the node-view cache survives scans and no longer serialises readers.
Short reads reuse the plan of a repeated statement and no longer queue
behind long reads, and only scans of large labels take a scan permit. Label
scans test their predicates before building nodes, projected reads find
rows through an in-memory id table, index probes and relationship property
pages are held decoded (the latter as typed columns), neighbour lists come
straight from the in-memory adjacency, shortest-path searches walk the
topology alone, and streamed expansions and rows copy and size less.
Node values keep their properties in one compact sorted vector with
interned keys, label sets are interned, aggregates over single hops and
correlated chains that need only identities run over node ids, a top-k
prunes its last hop's reads with its cut, single-pair shortest paths walk
partner ids, and very short HTTP reads run on the connection's worker.
Operations: every cache tier reports its capacity and residency,
`/v0/version` and `/v0/health` report the namespace's own storage format,
unique-key postings are read and warmed by the value page, small reads
come back from the NVMe tier after a restart, read replicas no longer refuse
current reads as stale under a read flood, full-text search keeps decoded
blocks and scores with less work, and vector search over fresh deltas
re-scores from resident rows. Concurrent writes no longer run a small
container out of memory: the write-lookup maps of buffered rows are built
once and caught up instead of copied per statement, unique checks on a large
label probe the on-disk index instead of loading the label, and concurrent
writes fork only within what the memory limit still allows.
**The node storage layout changes (storage format 4):**
node SSTs gain typed key columns for small properties, which projected reads
answer from. A database written by any earlier release opens, reads and
writes with no conversion step and gains key columns as it compacts (or at
once with `namidb migrate`); once it holds an SST with key columns, 3.6.x
refuses it cleanly until `namidb migrate` with `NAMIDB_NODE_KEY_COLUMNS=0`
rewrites them away. With `NAMIDB_NODE_KEY_COLUMNS=0` from the start, a
bucket written by 3.7.0 opens on 3.6.0 (and on 3.5.5 while it is in storage
format 2). See **Upgrade and rollback**.

### Upgrade and rollback

- **Back up every database before the upgrade.** Once 3.7.0 has written a
  node SST with key columns (the default), 3.6.x cannot open the database
  until `namidb migrate` with `NAMIDB_NODE_KEY_COLUMNS=0` rewrites them
  away, and a restore point or backup taken while the database is in
  storage format 4 can only be restored by 3.7.0. To keep the previous
  layout, start every 3.7.0 process with `NAMIDB_NODE_KEY_COLUMNS=0`.

- **Storage format 4: node key columns.** By default every node SST 3.7.0
  writes (flush, compaction, `namidb migrate`) carries key columns in its
  property-page object (property-page format 2), and the manifest commit
  that installs the first such SST stamps the namespace storage format 4
  (`version`, `min_reader_version` and `min_writer_version` 4). Nothing else
  changes: the manifest, WAL, pointer and every other SST and sidecar
  format are those of 3.6.x. With key columns on, every new node SST takes
  the new layout (even one with no property eligible for a column), and
  with `NAMIDB_NODE_KEY_COLUMNS=0` it is written in the 3.6 layout.
  - **Upgrading** needs no step. Databases written by 3.6.x, 3.5.x and
    earlier releases open, read and write as before; SSTs with and without
    key columns coexist in one database (flush, compaction, backup,
    restore, replicas and the sweep handle both), and each SST gains key
    columns when a compaction rewrites it. `namidb migrate --store <uri>`
    (or `client.migrate()` in Python) rewrites every remaining node SST now,
    one manifest commit per SST, each read back and compared row by row
    first; `--dry-run` (and `client.storage_format()`) reports how many SSTs
    carry key columns and how many would be rewritten. Take a backup first
    if you may roll back without rewriting.
  - **3.6.x refuses a format-4 database** before reading or writing
    anything, as it refuses any newer format: a 3.6.1 server started on one
    exits with `namespace was written in storage format 4 by namidb 3.7.0
    and needs format 4 to read; this build of NamiDB supports up to format
    3`, a namespace it opens on request answers `409` with
    `"code": "unsupported_storage_format"`, Rust returns
    `Error::NewerStorageFormat` and Python raises
    `namidb.StorageFormatError`. The bucket is not touched.
  - **Rolling back to 3.6.x**: stop the 3.7.0 writers, run
    `NAMIDB_NODE_KEY_COLUMNS=0 namidb migrate --store <uri>` with the 3.7.0
    CLI, which rewrites every SST that has key columns without them; the
    commit that leaves none lowers the stamp to what the rest needs
    (format 2, or 3 when a 3.6 feature is in use; `NAMIDB_STORAGE_FORMAT_RELAX=0`
    keeps the raise), and 3.6.x opens the database again with the same
    answers. Relationship-index sidecars left by a dropped index keep it
    at format 3 (3.6.x opens it, 3.5.x does not). Set
    `NAMIDB_NODE_KEY_COLUMNS=0` on every 3.7.0 process that may still
    write to the database before you run the command: a flush or
    compaction with key columns on writes them again and raises the format
    back to 4. A restore point (or a backup) from before the first SST with
    key columns stays readable by 3.6.x as it is; one taken while the
    database was in format 4 needs 3.7.0 to restore (3.6.x refuses it). A
    3.6.1 sweep leaves those older restore points intact. Running 3.7.0 with
    `NAMIDB_NODE_KEY_COLUMNS=0` from the start never raises the format.
  - **Upgrade every process before the first SST with key columns.**
    Replicas, other writers, the CLI and the Python package that open the
    same bucket must run 3.7.0 before a 3.7.0 writer with key columns on
    flushes or compacts. A 3.6.x replica cannot load the format-4 manifest:
    it keeps answering from its last version until its staleness bound,
    then fails. To upgrade a fleet gradually, start the 3.7.0 writer with
    `NAMIDB_NODE_KEY_COLUMNS=0` and turn key columns on once nothing older
    reads the bucket.
- **Everything else keeps the 3.6 formats.** Without key columns, 3.7.0
  writes the manifest, WAL, SST and pointer formats of 3.6.x. A database in
  storage format 2 still rolls back to 3.5.5, and one in format 3 to 3.6.0
  or 3.6.1. A parallel flush writes
  the objects a serial flush writes; merged proven-empty search ranges and
  capped string bounds are values 3.6.0 already reads; thinning marks live
  under `<namespace>/gc/marks/`, which older releases neither list nor
  delete. With key columns off, 3.6.0 opens, recovers and claims every
  state this release can leave, including one interrupted in the middle of
  a flush.
- **Rolling back to 3.6.x** (after the key columns are rewritten away, see
  above) loses only what 3.7.0 adds: projected reads and key columns are
  gone, flushes build serially again and start only at
  `NAMIDB_MEMTABLE_FLUSH_BYTES`, manifest bodies grow again as 3.6 writes them,
  a cold open of a flushed namespace lists its retained WAL again, and
  thinning stops (marks already
  written are ignored; accelerators already thinned stay absent from old
  restore points, whose copies answer the same and log one
  `edge point accelerator unavailable` warning per missing edge point index
  read until compacted).
- **New settings and their defaults.** All are read at start unless noted.

  | Setting | Default | Effect |
  |---|---|---|
  | `NAMIDB_FLUSH_BUILD_THREADS` | half the CPUs (container quota), 1 to 8, at most one per 512 MiB of `NAMIDB_MEMORY_MAX_BYTES` | Threads one flush build may use; `1` runs the 3.6 serial build (at most 16). |
  | `NAMIDB_MEMTABLE_SOFT_FLUSH` | on | A write starts a flush at the latest at half of the memtable hard bound; `0` restores the 3.6 trigger. |
  | `NAMIDB_SWEEP_THIN_ACCELERATORS` (`--sweep-thin-accelerators`) | off | Thin restore points (see **Added**); needs `NAMIDB_RESTORE_POINT_RETENTION` above zero. |
  | `NAMIDB_SWEEP_THIN_GRACE` (`--sweep-thin-grace`) | `1h` (at least `15m`) | Store time between marking and deleting a thinning candidate. |
  | `NAMIDB_SWEEP_MAX_THIN_DELETES` (`--sweep-max-thin-deletes`) | `50000` | Thinning deletions per pass (also the mark chunk size). |
  | `NAMIDB_MANIFEST_MERGE_EMPTY_RANGES` | on (read on every use) | Merge adjacent proven-empty search ranges; `0` writes the lists as 3.6 did. |
  | `NAMIDB_MANIFEST_STAT_STRING_CAP` | `64` bytes | Prefix kept for per-SST text and binary min/max; `0` keeps whole values. |
  | `NAMIDB_JSON_NONFINITE_NULL` | off | `1` returns `NaN` and the infinities as `null` in HTTP JSON again. |
  | `NAMIDB_MAP_ORDER_LEGACY` | off | `1` restores the 3.6 map comparison and ordering. |
  | `NAMIDB_AGGREGATE_HELD_ROW_CAP` | on | `0` counts the rows a streamed single-hop aggregate reads against the row cap, as 3.6 did. |
  | `NAMIDB_NODE_KEY_COLUMNS` | on | New node SSTs carry key columns (storage format 4); `0` writes the 3.6 property-page layout, and `namidb migrate` run with it rewrites key columns away. |
  | `NAMIDB_KEY_COLUMN_READS` | on | Projected reads answer from key columns; `0` reads the property pages instead (the columns are still written). |
  | `NAMIDB_STORAGE_FORMAT_RELAX` | on | A commit that leaves no SST with key columns lowers the format stamp to what the rest needs; `0` keeps the raise. |
  | `NAMIDB_ADJACENCY` | on (was off) | In-memory CSR adjacency; `0` restores the paged path everywhere. |
  | `NAMIDB_ADJACENCY_COMPACT` | on | Compact CSR entries; `0` keeps the previous layout. |
  | `NAMIDB_EDGE_BATCH` | on | A hop reads the relationships of all its input nodes together; `0` reads node by node. |
  | `NAMIDB_NODE_CACHE_EVICTION` | S3-FIFO | `fifo` restores first-in, first-out eviction of the node-view cache. |
  | `NAMIDB_NODE_CACHE_SHARDS` | one per 4 MiB, at most 64 | Shards of the node-view cache. |
  | `NAMIDB_PROJECTED_NODE_READS` | on | Projected endpoint reads; `0` reads endpoints whole. |
  | `NAMIDB_PROJECTED_READ_CACHE_MIB` | an eighth of `NAMIDB_CACHE_MAX_BYTES`, at most 1 GiB, inside it | Cache of the projected-read structures and key columns; `0` turns the cache and the route off. |
  | `NAMIDB_LOCAL_PAGE_CACHE_READS` | on (Linux) | Page-cache hits of `file://` range reads on the calling thread; `0` sends every read to the I/O threads. |
  | `NAMIDB_STREAM_PIPE` | on | Top-k and aggregates stream through expansions; `0` restores the materialising path. |
  | `NAMIDB_COLUMNAR_AGGREGATE` | on | Aggregates over a chain of single hops run over node ids; `0` restores the row path. |
  | `NAMIDB_ID_PIPELINES` | on | Streamed expansions lend their rows to the consumer and copy only what is kept; `0` restores the copy per relationship. |
  | `NAMIDB_SUBQUERY_MEMO` / `NAMIDB_SUBQUERY_MEMO_BYTES` | on / 64 MiB | Correlated subqueries reuse their answers within a statement; `0` turns it off. |
  | `NAMIDB_EXPAND_INTO_SET`, `NAMIDB_SEMI_APPLY_BATCH` | on | Bound-end sets and batched `[NOT] EXISTS`; `0` restores the per-row paths. |
  | `NAMIDB_ID_CHAINS` | on | Correlated chains whose answer needs only identities (`[NOT] EXISTS` toward a bound node, identity-only `OPTIONAL MATCH`, comprehensions of constants) are walked by id; `0` restores the row paths. |
  | `NAMIDB_ANCHOR_SELECTIVITY` / `NAMIDB_ANCHOR_SCAN_PREDICATES` | on / on | Chains toward a bound node walk from it (also with a filtered first node); `0` keeps the written plan. |
  | `NAMIDB_APPLY_HASH_JOIN` | on | Whole-pattern `OPTIONAL MATCH` and correlated chains as a hash join; `0` runs them per row. |
  | `NAMIDB_CARRY_LIVENESS` | on | Hops and subqueries drop variables no later clause reads; `0` keeps every variable. |
  | `NAMIDB_ALL_SHORTEST_BIDIRECTIONAL` | on | `allShortestPaths` for one pair meets in the middle; `0` keeps the path-state search. |
  | `NAMIDB_ENDPOINT_VALUE_HOIST` | on | `startNode(r).key` in a `WHERE` hoists the value; `0` hoists the node. |
  | `NAMIDB_SHARED_HEAP_MEMO` | on | A memory estimate sizes each shared node once; `0` sizes every holder. |
  | `NAMIDB_WAL_TAIL_SEEK` | `auto` | A claim over a manifest that references no WAL segment finds the highest one with one-page probes; `auto` on every store but Azure, local file and HTTP stores and S3 Express directory buckets, `on` on every store, `off` restores the 3.6 claim (older manifest versions, then the whole `wal/` family). |
  | `NAMIDB_POINTER_RESOLVE_LOOKAHEAD` | on | The first load of an open reads the pointer after the advisory and probes the one after it; `0` restores the 3.6 forward walk. |
  | `NAMIDB_STATEMENT_CACHE` | on | Parse and plan reuse per namespace; `off` plans every request. |
  | `NAMIDB_MEMORY_SAMPLE_REUSE_MS` | `2` | Age of a resident-set sample a read admission may reuse; `0` samples every time. |
  | `NAMIDB_POINT_READ_SLOTS` | one per CPU, at least 4 | Point-read lane; `0` turns it off. |
  | `NAMIDB_PROJECTED_BACKGROUND_INDEX` | on | Small projected reads start an SST's structural index in the background and read records whole meanwhile; `0` builds it inline. |
  | `NAMIDB_PROJECTED_VAR_LENGTH` | on | Variable-length levels without a path binding read their endpoints through the projected route; `0` reads them whole. |
  | `NAMIDB_ENDPOINT_PREFILTER` | on | Endpoint filters and a streamed top-k's cut run on the decoded property pages; `0` turns both off. |
  | `NAMIDB_KEY_COLUMN_RANGES` | on | A key-column block whose minimum and maximum a pushed endpoint filter refuses skips the filter; `0` evaluates every row. |
  | `NAMIDB_NODE_DIRECTORY` | on | Projected reads find rows through an in-memory id table per node SST and decide pushed endpoint filters on typed values; `0` uses binary search and evaluates every filter as an expression. |
  | `NAMIDB_SHARED_LABEL_SETS` | on | Decoded nodes share label sets; `0` gives every node its own. |
  | `NAMIDB_INTERN_LABEL_SETS` | on | Label sets interned process-wide (at most 4,096 sets, 1 MiB); `0` keeps them reference-counted. |
  | `NAMIDB_NODE_CACHE_GROUPED_PROBES` | on | A batch node-cache probe locks and counts each shard once; `0` probes key by key. |
  | `NAMIDB_NODE_CACHE_L1_PROMOTE` | off | `1` also copies a view found in the shared node cache into the statement's own cache, as before 3.7. |
  | `NAMIDB_COARSE_DEADLINE_CLOCK` | on | Deadline probes read the coarse clock first; `0` reads the precise clock on every probe. |
  | `NAMIDB_SHARED_ENDPOINT_VALUES` | on | A projected single hop shares one row value per endpoint; `0` builds one per row. |
  | `NAMIDB_EXPAND_ID_HASH` | on | An expansion's endpoint maps hash node ids with a folded multiply; `0` uses SipHash. |
  | `NAMIDB_LABEL_MEMBERS` | on | Label proofs from in-memory label arrays (an eighth of the adjacency tier); `0` reads the sidecar pages. |
  | `NAMIDB_LABEL_SCAN_POSTINGS` | on | Projected scans of a small label read its rows by id; `0` keeps the structural pass. |
  | `NAMIDB_SCAN_PREDICATE_FIRST` | on | A filter hands the label scan below it its comparisons with parameters, and the scan tests them before building nodes; `0` builds every node and filters. |
  | `NAMIDB_INDEX_PAGE_CACHE` | on, a sixteenth of the range-page tier, inside it | Decoded index pages answer point probes; `0` reads every probe through the range reads. |
  | `NAMIDB_INDEX_VALUE_PAGES` | on | Short index postings are read and warmed by the 4 KiB value page; `0` reads and warms each posting as its own block. |
  | `NAMIDB_TEXT_BLOCK_CACHE` | on, an eighth of the range-page tier, inside it | Full-text searches reuse decoded posting and dictionary blocks; `0` decodes every block on every read. |
  | `NAMIDB_VECTOR_DELTA_EXACT_CACHE_BYTES` | 128 MiB, in addition to `NAMIDB_CACHE_MAX_BYTES` | Decoded rows of vector delta segments kept next to their codes, so a search re-scores its candidates without reading pages; `0` reads the pages. |
  | `NAMIDB_VECTOR_MIN_NPROBE` | unset (128 pages with RaBitQ codes, 64 without) | The fewest clustered-base leaf pages a vector search probes; below the default `ef` sets the width and recall drops. |
  | `NAMIDB_EDGE_PROPERTY_PAGE_CACHE_MAX_BYTES` | 1/16 of `NAMIDB_CACHE_MAX_BYTES`, at most 256 MiB, in addition to it | Decoded relationship property pages kept in memory; `0` turns it off. |
  | `NAMIDB_EDGE_PROPERTY_TYPED_PAGES` | on | Decoded relationship property pages held as typed columns; `0` keeps parsed values and maps. |
  | `NAMIDB_HUB_BATCH` | on | Hub windows read their seeds' partner lists in bounded batches; `0` reads them one at a time. |
  | `NAMIDB_EDGE_EXISTS_CSR` | on | Relationship existence probes answered from the resident adjacency; `0` reads the edge point index. |
  | `NAMIDB_CSR_FAST_PARTNERS` | on | Partner lists of nodes with no buffered writes come straight from the resident adjacency, incoming memtable probes use the destination index, and adjacency lookups use the key table; `0` reconciles every list as before. |
  | `NAMIDB_METER_CARRY` | on | Operator boundaries charge their meter's tally instead of estimating rows again; `0` estimates every row again. |
  | `NAMIDB_ROW_HEAP_MEMO` | on | Rows and node values remember their memory estimate; `0` sizes them from scratch at every operator boundary. |
  | `NAMIDB_PROPERTY_KEY_INTERNING` | on | Node property keys are names from a bounded process-wide interner; `0` keeps every key as its own string (the sorted property vector stays). |
  | `NAMIDB_FIRST_BY_AGGREGATE` | on | `ORDER BY` then `head(collect())` per group folds without the sort; `0` keeps the sort. |
  | `NAMIDB_LENGTH_ONLY_PATHS` | on | A path read only through `length()` or `IS NULL` walks the adjacency; `0` reads it whole. |
  | `NAMIDB_SHORTEST_TOPOLOGY` | on | Shortest-path searches read partner ids and then only the returned relationships whole; `0` reads properties during the search. |
  | `NAMIDB_ID_BFS` | on | `shortestPath` for one pair reads partner ids and builds only the returned path's relationships; `0` reads relationship values at every level. |
  | `NAMIDB_ROUTING_CACHE` | on | A cached plan's analysis is reused across executions; `0` analyses every execution. |
  | `NAMIDB_SHORT_READ_MS` / `NAMIDB_SHORT_READ_SLOTS` | `50` / one per CPU, at least 4 | Short-read lane for anchored reads that recently ran within the budget; slots `0` turns it off. |
  | `NAMIDB_HTTP_INLINE_READ_US` | `1000` | An anchored HTTP read whose last four runs each took at most this many microseconds runs on the connection's runtime worker (at most half the workers at once); `0` runs every read on its own thread. |
  | `NAMIDB_PAGED_PROBE_BATCHES` | `8` | Batches of a label-check tree level read at once; `1` reads them one after another. |
  | `NAMIDB_SHORTEST_EXACT_LOWER_BOUND` | on | `0` restores the 3.6 search for `shortestPath` and `allShortestPaths` with a lower bound of 2 or more (one walk per node and length, not always the shortest). |
  | `NAMIDB_LATE_EXPAND_TOPN` | on | A streamed top-k feeds its last hop in growing chunks so its cut prunes the later endpoint reads; `0` sends every row through at once. |
  | `NAMIDB_TOPN_BELOW_EXPAND` | on | A top-k whose keys are bound before a trailing hop ranks the hop's input first; `0` expands every input row. |
  | `NAMIDB_SCAN_GATE_MIN_ROWS` | `100000` | Smallest scanned label, in nodes, that takes a permit of the scan gate; `0` meters every scan. |
  | `NAMIDB_NVME_CACHE_SMALL_READ_SPANS` | on | A small read that misses in RAM is served from, or fetched as, the 64 KiB device span around it; `0` fetches exactly the small range, as 3.6 did. |
  | `NAMIDB_REPLICA_PIN_AFTER_ADMISSION` | on | A replica read moves to the snapshot published when it gets its read slot; `0` keeps the one it planned against on arrival (3.6). |
  | `NAMIDB_STORE_FOLLOWER_READS` | `4` | Object-store read permits only a read replica's follower takes once every shared read permit is held; `0`: none (3.6). |
  | `NAMIDB_CONCURRENT_WRITES_SCAN_PROBE_MS` | `1000` | When the population-scan memo of a label expires, one statement probes a fork while the others stay on the writer, until the probe answers or this many milliseconds pass; `0` lets every queued statement fork at once (3.6). |
  | `NAMIDB_CONCURRENT_WRITES_FORK_PRESSURE_GATE` | on | A statement runs on the writer instead of a concurrent-write fork while resident memory is at or above 90% of `NAMIDB_MEMORY_MAX_BYTES`; `0` restores the 3.6 check (query memory pool only). |
  | `NAMIDB_CONCURRENT_WRITES_FORK_LEDGER` | on | A concurrent-write fork starts only if the process stays below that threshold with every fork in flight's reservation plus its own (the working set recent forks reached, at least 1 MiB); `0` leaves the forks in flight out of the check. |
  | `NAMIDB_CONCURRENT_WRITES_FORK_MEMTABLE_SHARE` | off | `1`: a concurrent-write fork starts only if the process also stays below that threshold with the buffered rows' bytes for each fork in flight and for the new one (an earlier 3.7.0 candidate's default). |
  | `NAMIDB_CONCURRENT_WRITES_FORK_FLUSH_ROWS` | on | The buffered rows of the share above include the rows a flush took out of the live memtable that are still held; `0` counts the live memtable alone. |
  | `NAMIDB_CLAIMANT_BUILD_CHARGE` | on | A write-lookup map build charges what it adds to the statement's memory budget as it goes and can be stopped mid-way by it; `0` builds unmetered (3.6). |
  | `MIMALLOC_PURGE_DELAY` | `10000` ms (mimalloc's own default is `1000`) | How long freed memory stays committed before the allocator returns it to the operating system. |
  | `NAMIDB_CLAIMANT_INLINE` | on | A property value held by one buffered node is stored inline in the write-lookup map; `0` gives every value its own set. |
  | `NAMIDB_CLAIMANT_BUILD_SINGLE_FLIGHT` | on | One build of the write-lookup map per committed state, shared by the statements that need it; `0` builds one per statement. |
  | `NAMIDB_CLAIMANT_CATCH_UP` | on | The write-lookup map is built from the previous one plus the changed rows; `0` builds it from every buffered row. |
  | `NAMIDB_UNIQUE_STAGED_TRACKING` | on | The unique map records the keys of staged rows, so a unique check needs no pass over them and no staged-size limit; `0` restores the pass and the 512-row limit. |
  | `NAMIDB_UNIQUE_SCAN_MAX_ROWS` | `65536` | Above this many nodes (an upper bound from the manifest), a unique check never loads its label while the disk index can answer it; `0` removes the limit (3.6). |
  | `NAMIDB_UNIQUE_SCAN_PROJECTION` | on | A unique check that must scan its label reads only the key properties; `0` reads every property. |
  | `NAMIDB_UNIQUE_KEEP_COMPLETE_MAX_BYTES` | an eighth of `NAMIDB_CACHE_MAX_BYTES` | A memory-pressure pass keeps complete unique maps (loaded by a label scan) up to this many bytes in all, so the next check does not scan the label again; `0` drops them, as 3.6 did. |
  | `NAMIDB_CLAIMANT_CATCH_UP_FROM_NEWER` | on | A concurrent write taken before the last commits starts its write-lookup map from the newer one; `0` builds it from every buffered row. |
  | `NAMIDB_CLAIMANT_KEEP_UNDER_PRESSURE_MAX_BYTES` | an eighth of `NAMIDB_CACHE_MAX_BYTES` | A memory-pressure pass keeps the write-lookup maps of the buffered rows up to this many bytes; `0` drops them, as before. |
  | `NAMIDB_ALLOCATOR_PRESSURE_RETURN` | on | From 80% of `NAMIDB_MEMORY_MAX_BYTES` until resident memory is back under 75%, freed memory goes back to the operating system at once and a statement ending on a blocking thread returns that thread's free pages; `0` keeps the normal purge delay (3.6). Needs a memory ceiling. |
  | `NAMIDB_CONCURRENT_WRITES_ROOM_WAIT` | `500` ms | A write that finds no memory room for a concurrent-write fork releases the writer and waits for room once, at most this long and never past its deadline, before it forks or runs on the writer; `0` goes straight to the writer (3.6). |
  | `NAMIDB_CACHE_MAX_BYTES_FROM_CEILING` | on | An unset `NAMIDB_CACHE_MAX_BYTES` is 1 GiB or a quarter of the resolved `NAMIDB_MEMORY_MAX_BYTES`, whichever is smaller; `0` keeps 1 GiB whatever the ceiling (3.6). An explicit `NAMIDB_CACHE_MAX_BYTES` is always kept. |

  `POST /v0/admin/sweep` takes `"thin_accelerators"`; a deleting sweep that
  asks for it on an engine with thinning off answers `400`. Restore point
  headers are always read with one 4 KiB ranged read (no setting).

### Added

- **Parallel flush.** A flush used to encode the node SST, each of its
  sidecars and every edge type one after the other on one thread, and under
  batch ingest that thread was the bound: the memtable reached its hard bound
  and writes waited for the flush for tens of seconds or were refused. The
  node SST's body (its record batches, chunk by chunk), each of its sidecars
  (unique, equality, composite, label index, exact locator, property pages,
  statistics) and both directions of every edge type now build on a bounded
  pool, with the writer lock released as before. The flush writes the
  objects the serial build writes: a differential over random memtables
  (multi-label nodes, unique, equality and composite indexes, vectors,
  full-text bodies, binary and list properties, tombstones, declared and
  ad-hoc edge properties, a relationship index, parallel relationships)
  found every object of every new SST byte-identical. `NAMIDB_FLUSH_BUILD_THREADS`
  sets the pool size; the default is half the CPUs the process may use (its
  container CPU quota), at least 1 and at most 8, and at most one per 512 MiB
  of `NAMIDB_MEMORY_MAX_BYTES` when that is set, so containers with fewer than
  4 CPUs or less than 1 GiB keep the serial build and half the CPUs keep
  serving writes while a flush builds. `NAMIDB_FLUSH_BUILD_THREADS=1` runs the 3.6 serial
  build. New metrics: `namidb_flush_builds_total`,
  `namidb_flush_build_rows_total`, `namidb_flush_build_seconds_total`,
  `namidb_flush_search_seconds_total`, `namidb_flush_upload_seconds_total`,
  `namidb_flush_build_max_seconds`, `namidb_flush_build_threads`,
  `namidb_flush_build_peak_threads`; the pool size is logged at boot
  (`flush build pool`) and a build phase over 2 s logs `slow flush build`.
  Measured on a shared 16-CPU host (engine container 8 CPUs, 12 GiB;
  in-memory object store behind 1 ms and 30 ms of added latency; 500-row
  batches; each image run twice in A-B-C-C-B-A order; host CPU pressure 10
  to 70 % and recorded with every run):
  - 300 s of node batches at 64 connections (1 ms): 3.6.1 accepted 19,800
    to 19,900 rows/s, refused 258 to 318 batches (`writer is busy`) and
    acknowledged nothing for 152 to 169 s while its memtable sat at the hard
    bound behind flushes of 110 to 180 s; 3.7.0 accepted 27,300 to 40,400
    rows/s with no refusal, 0 to 6 s without an acknowledgement, flushes of
    5.5 to 9 s on average (longest 15 s) and 20 to 37 % less peak memory.
  - One-minute workloads (nodes and relationships, 16 and 64 connections,
    1 ms and 30 ms): a 3.7.0 flush took 6 s at the median and 20 s at the
    longest (80 flushes; 3.6.0 and 3.6.1: 52 s and 223 s over 28), 3.7.0
    refused no batch (3.6.0 refused 64 node batches in one run at 64
    connections), it had at most 12 s without an acknowledgement in a
    minute (relationships at 64 connections and 30 ms; 3.6.x: 15 s) and its
    peak memory was
    21 to 60 % lower (1.2 to 3.6 GiB against 1.5 to 6.9 GiB). It accepted
    fewer rows per second in those windows (nodes 0 to 37 %, relationships
    26 to 65 % fewer), because the
    earlier releases did not finish a flush inside them: their new
    relationships were still in memory, while 3.7.0 had flushed them and
    every further relationship read the flushed pages from the store (about
    28,000 store reads per minute against 35 at 30 ms). That work is
    deferred, not saved: with relationship batches alone, where 3.6.1's
    flushes also complete, both releases made the same store reads and
    accepted the same rate (1 ms: 17,000 and 17,400 rows/s at 16
    connections, 8,300 and 8,700 at 64; 30 ms: 9,500 and 8,500 at 16, 2,300
    and 3,400 at 64 with a wide spread between runs).
  - The default pool is half the CPUs because the build competes with the
    writes landing meanwhile: on 8 GiB / 2 CPUs a 2-thread pool accepted
    34,100 node rows/s against 43,200 with the serial build and 44,200 on
    3.6.1 (a later repeat under twice the host load ranked them the other
    way, 28,700 and 19,200), and on 8 CPUs 4 threads flushed as fast as 8.
  - Extra memory is bounded by the pool: at most `threads - 1` node chunks
    (8 MiB of payload each, `NAMIDB_COMPACTION_MERGE_CHUNK_BYTES`) decoded at
    once beyond the serial build, and each edge type's two directions built
    together instead of one after the other, from the rows the serial build
    already holds. In 512 MiB / 0.5 CPU, 2 GiB / 1 CPU and 8 GiB / 2 CPU
    containers the default pool is one thread, and peak memory stayed at or
    below 3.6.1's (512 MiB: both at the ceiling, where 3.6.1 stopped
    answering in one run and 3.7.0 refused 2 batches with
    `memory_pressure`; 2 GiB: 1.75 against 1.81 GiB; 8 GiB: 1.50 against
    1.77 GiB).
  - Killing the engine with `SIGKILL` during flushes under batch ingest (9
    times, 4 of them while a build provably had scratch files open) lost no
    acknowledged write; 3.6.0 then opened, recovered, wrote and flushed each
    database with no error.

- **Thin restore points (opt-in, off by default).** With
  `NAMIDB_SWEEP_THIN_ACCELERATORS=1` the sweep reclaims the range
  accelerators of SSTs that only the restore point window keeps: node
  locators (`.nloc2`, `.nloc`), node property pages (`.npp`), edge point
  indexes (`.epidx`) and paged property indexes (`.idx_*` / `.eqidx_*`
  `.pidx`) whose `.bin` body is listed beside them. Label indexes,
  composite and relationship property indexes, a `.pidx` without its
  `.bin`, every object a manifest names in a mandatory role and every object
  of the current version or of a leased one (backup, clone, point-in-time
  copy, index build, follower floor) are never touched. It is a
  mark-then-delete pass: a pass records its candidates under
  `<namespace>/gc/marks/`, and a later pass, once the mark is older than
  `NAMIDB_SWEEP_THIN_GRACE` (default `1h`, at least `15m`), re-checks every
  path against the current manifests and leases and deletes at most
  `NAMIDB_SWEEP_MAX_THIN_DELETES` (default `50000`) of them, stopping when a
  retention lease lands meanwhile. A point-in-time copy of a thinned version
  answers every query exactly like one of the unthinned version, more
  slowly until it is compacted. `POST /v0/admin/sweep` takes
  `"thin_accelerators"` (`false` skips thinning for one pass; `true` with
  `"dry_run": true` reports the candidates on an engine with the flag off),
  the report gains `thin_*` counters and an `sst_accelerator` / `thinned`
  class row, and the metrics gain `namidb_sweep_thin_marked_total`,
  `namidb_sweep_thin_deleted_total`, `namidb_sweep_thin_bytes_deleted_total`
  and `namidb_sweep_thin_skipped_live_total`. On a synthetic namespace
  with 30 rounds of updates, flushes and compactions (374 MB in the
  bucket), thinning reclaimed 251 objects and 159 MB (42 %); copying and
  restoring a thinned point moved 52 % fewer bytes and took a third less
  time, and the first queries on the restored copy ran about 9 % slower
  until it was compacted. Thinning itself changes no storage format: a
  thinned bucket without key columns opens, reads, compacts, sweeps and
  backs up on 3.6.0 (and on 3.5.5 while it is in storage format 2) with the
  same answers; their copies of a
  thinned point log one `edge point accelerator unavailable` warning per
  missing edge point index read until they are compacted. Marks under
  `gc/marks/` are invisible to them.

- **Typed key columns in node SSTs (storage format 4).** A read that keeps
  one or two small properties of many nodes (the endpoints of a hop that a
  filter, an order or a projection reads: message dates and lengths, ids,
  names) used to walk the node's property pages and decode one canonical
  value per cell. Each node SST's property-page object (`.npp`) now also
  holds, for every property whose non-null values in that SST are all
  booleans, integers, floats, dates, datetimes or strings of at most 64
  bytes, a typed column keyed by the row's position: zstd blocks of 65,536
  rows with a presence bitmap (an explicit `null` is kept apart from a
  missing key), a non-null bitmap, the values, and per block a CRC32 and the
  minimum and maximum. The projected endpoint reads answer such a property
  from its column (one ranged read and one decode per column and SST, kept
  in the projected-read cache under its byte budget) and every other
  property from the pages as before. The columns are copies of cells the
  same immutable object holds, so the memtable and newer SSTs shadow them
  exactly as they shadow the pages: versions are reconciled (memtable
  first, then the newest SST, deletions included) before any column is
  read. Every field is validated when the object opens and when a column
  loads; a column that fails is logged and the pages answer. Property pages
  hold the same bytes as before, so SSTs grow only by the columns: the
  property-page objects of the two benchmark stores below grew by 12-13 %,
  the referenced SST files by 0.7 %, and rewriting a node SST of 3.2 million
  rows took 4 % more CPU with key columns than without (91 against 87 s).
  On a shared, heavily loaded 96-CPU host (engine pinned to 32 CPUs, client
  to 8, 8 GiB node cache, file store; LDBC SNB interactive reads, not an
  audited benchmark result; median latency of 3 to 5 parameters at 1
  connection, then 16 connections for 90-120 s; two runs each), against the
  same build and the build before key columns on the store without them: at
  scale factor 1 IC9 took 2.48-3.05 s against 3.17-3.23 s, and the
  16-connection mix ran 10.1-11.0 against 10.1 statements per second; at
  scale factor 0.1 the 16-connection mix ran 86.5-92.2 against 77.1-79.1
  statements per second, and single queries were within the run to run
  spread. Every answer was identical with and without key columns, and on a
  store without key columns no query ran slower than on the build before
  them beyond that spread.
  `NAMIDB_NODE_KEY_COLUMNS=0` writes the 3.6 layout and
  `NAMIDB_KEY_COLUMN_READS=0` reads the pages;
  `namidb_key_column_loads_total` counts the columns loaded,
  `namidb_projected_read_cache_bytes` reports what the projected-read cache
  holds (a share inside `NAMIDB_CACHE_MAX_BYTES`, see below), and
  `namidb_projected_read_chunks_total{route=projected|fallback|rented}`
  counts how projected reads were answered;
  `namidb migrate` rewrites a
  database into (or, with key columns off, out of) the new layout; see
  **Upgrade and rollback** and `docs/architecture/storage-format.md`.
  Tested by a randomized differential over stores mixing SSTs with and
  without key columns (properties that change type, explicit nulls, long
  strings, deletions, unflushed writes, compactions, restarts, rewrites in
  both directions), 65 `SIGKILL` cycles under concurrent writers with
  flushes and compactions every few seconds (no acknowledged write lost, no
  projected read differing from the whole-node read), a store written by
  3.6.1 written to, rewritten into key columns and read back equal, then
  refused by the 3.6.1 image with nothing changed, rewritten back and read
  equal by 3.6.1, and backup, restore and a replica of a mixed store.
- **Relationship properties from decoded pages kept in memory.** A hop that
  returns, filters or sorts on a relationship property (a membership's join
  date, a like's date, a job's start year) decoded the edge file's property
  page again for every partner list it read (checksum, zstd, one string per
  row, then a JSON parse per value), several microseconds per relationship
  even with every byte cached. Each page is now decoded and parsed once and
  kept, typed, in a process-wide cache shared by per-node and batched reads.
  Its budget is `NAMIDB_EDGE_PROPERTY_PAGE_CACHE_MAX_BYTES` (an exact byte
  count; by default 1/16 of `NAMIDB_CACHE_MAX_BYTES`, at most 256 MiB, in
  addition to it like the shared edge-reader cache), the memory guard's
  reclaim releases it, and `0` turns it off. Legacy property streams and any
  page that does not decode are read as before. Nothing written changes.
- **Relationship property pages held as typed columns.** The decoded pages
  above held a parsed value per row, and the overflow stream (properties not
  declared in the schema, which is where most relationship properties live)
  a whole property map per row: several hundred bytes per relationship. On a
  large graph the pages a workload reads did not fit the budget, so they were
  evicted and parsed again, and each eviction freed its maps under the cache
  lock. A page is still parsed exactly as before and is then held as one
  column per property: a presence bitmap, a null bitmap when a row holds an
  explicit null, and the values of one kind (integer, float, boolean, date,
  datetime, or strings in one buffer); a property whose rows mix kinds or
  hold lists, maps, bytes or vectors keeps its parsed values, and an overflow
  page with more than 64 property names, or much sparser than its maps, keeps
  its maps. A relationship's date costs about 9 bytes instead of about 300.
  Reading a row rebuilds exactly the value the parse produced. Entries are
  weighed by their heap bytes and evicted ones are freed outside the lock; a
  page that misses is decoded once while concurrent readers of it wait for
  that decode; exact `(type, src, dst)` lookups that return properties read
  the same pages instead of decoding the row's page again. `/v0/metrics`
  reports `namidb_edge_property_page_cache_bytes` and
  `namidb_edge_property_page_reads_total{result="hit"|"miss"|"wait"}`.
  On a graph of about 3 million nodes and 17 million relationships, the
  relationship property pages a set of interactive reads touched took about
  20 MB typed, and a read that sorts the likes of a person's messages by date
  went from about 113 to about 72 ms at one connection (four cores); other
  reads were unchanged or a little faster.
  `NAMIDB_EDGE_PROPERTY_TYPED_PAGES=0` keeps the parsed pages. Nothing
  written changes.

- **Hub windows read in batches.** A hop over many seeds whose relationship
  type holds a hub (a partner list above 1,024 in some file) read the window
  ahead one seed at a time, four in flight, each seed paying its own index,
  offset and property-page reads. When the files' degree bound lets a batch's
  worst case fit the window's edge budget (262,144 relationships), the seeds
  are now read in batches of that many (at most 256), with the same memo and
  window budgets; with a larger bound they are read one at a time as before.
  `NAMIDB_HUB_BATCH=0` turns it off.

- **Relationship existence from the in-memory adjacency.** A pattern test
  between two bound nodes that reads no relationship property (`NOT
  (a)-[:KNOWS]-(b)`, a hop into a bound end) probed the edge files' point
  index for every pair. When the type's in-memory adjacency is resident it now
  answers from it and the unflushed writes, with the same newest-write-wins
  rule. `NAMIDB_EDGE_EXISTS_CSR=0` turns it off.

- **Aggregates over a chain of hops run over node ids.** An aggregate fed by
  a chain of single hops (`MATCH (a)<-[:R]-(b)-[:S]->(c) WHERE ...
  [WITH DISTINCT ...] [WITH <expressions>] RETURN <keys>, <aggregates>`)
  built a row per expanded relationship (a copy of the seed row plus the
  endpoint's node value, its property map included) and then filtered,
  projected and deduplicated it before folding it. It now runs over ids:
  each hop reads its partner ids in batches from the adjacency; endpoints
  are read a wave at a time by the hop's own batched endpoint read (label
  proof, projected properties with the newest version winning and the
  hop's filters pushed into the read, or an id-only stub), or from one
  projected scan of the label once the hop has read a large share of it,
  and each node value is kept in a bounded per-hop memo for the paths that
  reach the same endpoint again; a filter that reads only the endpoint,
  parameters and values bound before the chain is decided once per
  endpoint; `DISTINCT` over nodes keys on their ids; and one reused row per
  seed is bound only to what a later stage reads before the rows reach the
  same streamed aggregate as before.
  A relationship property a hop's filter reads is read with the
  relationships, as the Expand reads it, and an `OPTIONAL MATCH` as the last
  hop pads a source without a match. Rows, their order (`collect()`
  included), errors, the row cap (it counts the groups held) and the
  deadline are those of the row path; a differential over random graphs
  with unflushed updates, a property changing type between files, explicit
  nulls, label changes and deletes compares the two. Variable-length,
  undirected or multi-type hops, types with parallel relationships, a
  relationship variable read past its own hop and graph reads inside an
  expression keep the row path, and so does everything with
  `NAMIDB_STREAM_PIPE=0`. A chain whose rows leave as constants (a pattern
  comprehension or `COUNT { }` of constants over two or more hops) is left
  to the correlated id-chain route below, which counts its paths per end
  node. `NAMIDB_COLUMNAR_AGGREGATE=0` restores the row path.

- **Cache residency by tier.** `/v0/metrics` used to give one total
  (`namidb_cache_resident_bytes`), and the tier capacities appeared only once,
  in the start-up log line `resolved process-wide cache capacities`, so memory
  could not be attributed to a tier. Every process-wide cache with byte
  accounting now has `namidb_cache_tier_capacity_bytes{tier,budget}` and
  `namidb_cache_tier_resident_bytes{tier,budget}`. `budget="cache_max"` marks
  the tiers carved out of `NAMIDB_CACHE_MAX_BYTES`, and their resident bytes
  add up to `namidb_cache_resident_bytes`. `budget="own"` marks a tier with a
  budget of its own.
  - Tiers inside the maximum: `sst_bodies`, `node_row_groups`,
    `property_sidecars`, `sst_metadata`, `edge_streams`, `edge_readers`,
    `bloom_filters`, `search_indexes` (search builds), `cache_path_registry`,
    `range_pages` (RAM), `index_pages`, `node_views`, `adjacency`,
    `label_members`, `projected_reads` and `text_blocks` (decoded full-text
    blocks, text builds).
  - Tiers with their own budget: `replica_node_views` (a replica's private
    node views), `edge_property_pages`, `paged_edge_readers`,
    `posting_lengths`, `catalog_names`, `fresh_objects`,
    `parallel_relationship_meta`, `vector_codes` and `vector_delta_rows`
    (decoded rows of fresh vector deltas; both vector builds).
  - `namidb_cache_tier_lookups_total{tier,result="hit"|"miss"}` and
    `namidb_cache_tier_evictions_total{tier}` cover the tiers that count them.
    Hit and miss counters of the SST tiers, node views and adjacency were
    kept before but never exported. The projected-read cache now counts hits,
    misses (entries built from an SST) and evictions.
  - `namidb_cache_tier_part_resident_bytes{tier="projected_reads",part}`
    splits that tier into `structural_indexes`, `node_directory`,
    `page_spans`, `property_pages` and `key_columns`. The parts add up to the
    tier.
  - `namidb_memory_resident_parts_bytes{part="caches"|"other"}` splits the
    sampled resident memory into what the tiers charge and the rest
    (memtables, query working memory, open readers, allocator pages). The
    cache part is the tiers' own accounting, not a kernel page count.
  - Every number is read from the tier's own accounting and nothing about a
    tier's behaviour or budget changes. A test compares each tier with its
    own object and checks that the tiers inside the maximum add up to the
    aggregate the memory guard uses. A new tier is one line in
    `namidb_storage::cache_tiers::TIERS`.
  - Not covered, because they keep no byte accounting: the per-namespace
    property-index and unique-key maps and the statement cache.

### Changed

- **Concurrent reads share fewer cache lines.** At 16 connections a
  two-hop aggregate spent a fifth of the server's CPU in atomic
  reference-count updates and a tenth waiting on one process-wide lock,
  because every node read touched memory that every thread shares:
  - The profiler's direct calls on the node lookup path (one per
    node-cache hit) took its process-wide mutex even with profiling off.
    They now return after one cached flag check unless
    `NAMIDB_PROFILE_DUMP=1`.
  - Node label sets are interned process-wide: a node's label set is a
    one-pointer handle to a set in an append-only table (at most 4,096
    sets and 1 MiB, never freed), so copying a node view, a cache hit or
    a query value no longer updates a reference count shared by every
    node with those labels. A new set past the table's bound falls back to
    the reference-counted form. Equality, ordering and output are
    unchanged. `NAMIDB_INTERN_LABEL_SETS=0` keeps every set
    reference-counted.
  - A node-cache entry keeps the view's size and its query-memory
    estimate, computed once when the view first enters a cache; a hit
    hands both back, so neither the cache's budget nor the query's memory
    account weighs a cached view again (the numbers are the same). A
    batch probe takes each cache shard's lock and counters once for all
    of its keys (`NAMIDB_NODE_CACHE_GROUPED_PROBES=0` probes key by key),
    and a view found in the shared cache is no longer also copied into
    the statement's own cache (`NAMIDB_NODE_CACHE_L1_PROMOTE=1` copies it,
    as before).
  - A deadline probe reads the coarse monotonic clock first (8 ns against
    35 ns for the precise clock on an arm64 host) and the precise clock only
    within the last two clock ticks before the deadline, so a statement
    timeout fires exactly when it did. `NAMIDB_COARSE_DEADLINE_CLOCK=0`
    reads the precise clock on every probe.

  The memory limit, row cap, deadlines and admission are unchanged, and the
  caches stay inside their budgets. Answers are byte-identical to the
  previous build on the interactive benchmark set at both scales.
  Measured on the social-network dataset of the interactive set with the
  previous build and this one up side by side on the same 16 CPUs of a
  shared, heavily loaded host, alternated round by round (median of the
  per-round ratios, so the spread is wide): at 16 connections the two-hop
  forum aggregate took about 20 percent less time at scale factors 0.1 and
  1, the friends-of-friends tag and company reads 8 to 15 percent less, and
  the 16-connection mix completed about 10 to 20 percent more statements
  per second at both scale factors.
  One-connection latencies were unchanged or a few percent lower.

- **Small reads come back from the NVMe tier after a restart or an
  eviction.** The NVMe tier stores only entries of at least
  `NAMIDB_NVME_CACHE_MIN_ENTRY_BYTES` (64 KiB), so the exact small reads
  of the read path (a node record from a node locator, a 4 KiB label-index
  page, an equality-index leaf) lived in the RAM tier alone. After a
  restart, or once a small container's RAM tier evicted them, each one was
  an object-store GET again: on an S3-compatible store a restarted server
  sent about 1,850 GETs for the first run of 80 interactive reads (16
  query kinds, 5 parameter sets each, scale factor 0.1), against 2 for the
  same reads warm. A small read that misses in RAM now reads the
  device-sized span around it (the read widened to 64 KiB boundaries, at
  most two of them) from the device, or fetches that span once, shared by
  every small read of it in flight, writes it to the device only, and
  copies the small read out of it (a copy, so RAM holds only what it
  accounts). Measured in a container of 3 CPUs and 4 GiB on an
  S3-compatible store: the first run after a restart sent 48 to 230 GETs
  instead of about 1,850 to 1,930, the reads right after a bulk load sent
  5,965 instead of 19,111, and the timed mixes that followed 37 instead of
  477; answers are unchanged. Warm statements were already served from RAM
  and are not changed; the latencies measured on a shared machine did not
  move beyond its noise. Any failure on the span path falls back
  to the exact read. Nothing changes without an NVMe tier.
  `NAMIDB_NVME_CACHE_SMALL_READ_SPANS=0` restores the exact small GETs;
  `namidb_range_cache_nvme_small_read_spans_total{outcome="hit"|"fetch"}`
  counts small reads served from a device span and the spans fetched for
  them.
- **The scan gate only meters large scans.** `NAMIDB_MAX_CONCURRENT_SCANS`
  (default 4) gave a permit to every read whose plan held a label scan,
  whatever the label's size, so a few concurrent scans of a few thousand
  tags or countries queued behind each other: at 16 connections such
  statements waited up to 30 times their own run time, while the gate
  exists for scans of about a million rows. A read now takes a permit only
  when the largest label its plan scans (subplans included) has at least
  `NAMIDB_SCAN_GATE_MIN_ROWS` nodes (default 100,000) in the statistics
  catalog, or when the catalog cannot size it (a label with no flushed
  node yet, a scan without a catalog). `NAMIDB_SCAN_GATE_MIN_ROWS=0` meters
  every scan as 3.6 did; `NAMIDB_MAX_CONCURRENT_SCANS=0` still turns the
  gate off. The read admission gate, the memory governor, the row cap and
  the deadlines are unchanged.
- **Freed memory stays committed for ten seconds.** The server's allocator
  (mimalloc) returned freed memory to the operating system after one
  second, so a read running longer than that (a multi-hop aggregate over
  millions of relationships) gave back its early buffers and faulted fresh,
  zeroed pages in again moments later: 7 to 10 percent of such a read went
  to kernel page faults. The server now sets mimalloc's purge delay to ten
  seconds; at scale factor 1 of the interactive benchmark set that cut the
  page faults per statement about tenfold (for one aggregate from about
  70,000 to 3,000 to 13,000). The memory governor's reclaim still returns
  free memory at once when the process nears `NAMIDB_MEMORY_MAX_BYTES`.
  `MIMALLOC_PURGE_DELAY` overrides the delay (`1000` restores mimalloc's
  default). Read threads already stayed warm (a 60-second keep-alive): the
  thread count was flat under 16 connections, so they are unchanged.
- **Flushes start earlier.** A committed write starts a flush once the
  memtable reaches `NAMIDB_MEMTABLE_FLUSH_BYTES` (default 64 MiB, unchanged)
  and now at the latest at half of the memtable hard bound (twice
  `NAMIDB_MEMTABLE_STALL_BYTES`), also when the byte trigger is `0` or set
  above that. With the defaults the byte trigger is already the earlier one.
  `NAMIDB_MEMTABLE_SOFT_FLUSH=0` restores the 3.6 trigger.
- **Flush scratch files are buffered.** The external sorts behind the node
  property pages and the paged secondary indexes wrote and read their
  scratch runs one record at a time, a few system calls per property cell,
  and fsynced every run; the property-page spools wrote each value
  separately. They now go through small buffers (64 KiB per run being
  written, 8 KiB per run being merged, 16 KiB per spool), and
  the anonymous scratch runs are no longer fsynced (they are unlinked files
  that only the building process reads back, and a crash discards them
  either way). The objects a flush or compaction writes are unchanged.
- **Slimmer manifest bodies, same format.** Every commit writes a whole
  manifest body, and the restore point window keeps one per commit, so what a
  body carries without need is paid many times over. Two fields no longer
  grow without bound:
  - The proven-empty event ranges of a search index (one per flush that left
    the index unchanged, never merged while the index had no delta segment)
    are merged whenever a flush, a flush rebase or a compaction changes the
    index's state; the compatibility barrier written in the same commit binds
    the merged list. The ranges are a set of events, so no answer changes.
    The rebase checks of a background flush and of a prepared compaction now
    compare these ranges as events instead of as list prefixes, so a flush
    that merged its event into the range a compaction captured no longer
    abandons the compaction. `NAMIDB_MANIFEST_MERGE_EMPTY_RANGES=0` writes
    the lists exactly as 3.6 did.
  - The per-SST minimum and maximum of a text or binary property keep a
    64-byte prefix (cut on a character boundary) instead of the whole value:
    the prefix as the minimum, and the prefix followed by U+10FFFF (for
    binary, the prefix with its last byte incremented) as the maximum, both
    still valid bounds. No planner decision reads string bounds; plans,
    estimates and answers are unchanged. `NAMIDB_MANIFEST_STAT_STRING_CAP`
    sets the cap (default `64` bytes, `0` keeps whole values).

  On a namespace with six full-text and vector indexes and 600 flushes that
  left them unchanged, the current body went from 145,313 bytes (3.6.0,
  3,705 ranges) to 58,229 bytes (64 ranges), a ratio of 0.40, as the offline
  estimate predicted; the first flush of 3.7 on the 3.6.0 namespace brought
  its body to 57,500 bytes. Commits and flushes make the same requests in
  the same rounds. This changes no storage format: 3.6.0 reads, searches,
  writes, compacts and copies point-in-time restores of namespaces written by
  this release without key columns, and 3.5.5 reads, searches, writes and compacts them while
  they are in storage format 2, with identical answers; an older writer
  appends to merged lists, and this release reads bodies written by both.
- **Restore point headers read 4 KiB.** Listing restore points, resolving a
  point in time and refreshing the restore point window read a manifest's
  version and commit time with one ranged read of the body's first 4 KiB
  instead of the whole body, falling back to the whole body when the header
  is not there or the store refuses the range.
- **Warm graph expansions do less per endpoint.** A hop with a target label
  (`-[:R]->(m:Message)`) now decides the endpoints whose views the node
  caches already hold from those views' labels, and sends only the others to
  the label sidecar and the batched lookup. A snapshot's small per-query node
  cache keeps its first entries instead of evicting one per endpoint once a
  large hop has filled it, node records are decompressed with a reused zstd
  context per thread, and a cached range read hashes its key once instead of
  twice. Answers are unchanged; with one connection and warm caches, a 2-hop
  expansion to some 100,000 messages with a date filter and a top-20 sort
  took 18 to 24% less time, and a 1-hop expansion to a few thousand messages
  40 to 50% less.
- **Top-k and aggregates stream through expansions.** `MATCH ... WHERE ...
  RETURN ... ORDER BY ... LIMIT k` and `... WITH x, <expr> AS y RETURN x,
  sum(y)` over one or more hops used to materialise every row of the
  expansion before the filter, the sort and the aggregate ran, so an
  expansion of more rows than the row cap (`NAMIDB_QUERY_ROW_CAP`, 1,000,000
  by default) was refused with HTTP 413 even when the answer had twenty rows.
  The chain of `Filter`, `Project` and single-hop `Expand` operators under a
  `TopN` or a streamed aggregate now runs as a pipeline: the outermost hop
  hands each row through the operators above it to a heap bounded by
  `SKIP + LIMIT` or to the running aggregate, and a hop below it runs over
  its input in chunks, so at most one chunk of the expansion is held at a
  time. Under a top-k whose filters and sort keys read the endpoint only
  through its properties, the endpoint is bound with just those properties
  while the heap is built and only the rows that survive are bound in full
  (long text included). The rows, their order (ties included, broken by the
  position the materialising path gives them) and the aggregate groups are
  those of the materialising path; streamed rows are not counted against
  the row cap, while the rows the heap keeps are (with the query memory
  budget), so a result or a `SKIP` window larger than the cap is still
  refused.
  `NAMIDB_STREAM_PIPE=0` restores the materialising path. The fused
  single-hop aggregate keeps its rule of counting the rows its hop produces.
  A 2-hop expansion to more than a million messages with a date filter and a
  top-20 sort, and a 2-hop expansion to messages counted per friend and
  country, which were refused, now answer; with one connection and warm
  caches, a 2-hop expansion to some 100,000 messages with a top-20 sort took
  about 11% less time and a 1-hop expansion to a few thousand messages 18%
  less. Most of what remains of such a query is decoding each endpoint's
  whole record to read its sort key: a node-view cache large enough for the
  working set (`NAMIDB_NODE_CACHE_BUDGET_MIB`) removes most of it when warm.
- **Streamed expansions build rows only for what they keep.** The last hop
  of a streamed top-k or aggregate (and of the fused single-hop aggregate)
  copied its input row once per relationship, bound the relationship and the
  endpoint into the copy and handed it over by value, even though the heap
  kept a handful of those rows and the fold one value per group. The hop now
  binds each relationship of an input row into one working row in place and
  lends it: a fold copies only the values a group keeps, a top-k copies a row
  only when it enters the heap, Filters right after an inner hop of a
  pipeline are evaluated before the row is copied (only survivors are), and a
  single hop moves an input row into its last result instead of copying it
  again. A single hop whose rows are collected binds one shared value per
  endpoint instead of one per row (at most 65,536 per hop, counted against
  the query memory budget), endpoint membership uses the hop's integer-keyed
  hash, a seed whose whole relationship list the seed window resolved skips
  the per-row coverage check, and a fused aggregate over a chain the streamed
  pipeline runs leaves it to that pipeline. Rows, their order, groups,
  `OPTIONAL MATCH` nulls, parallel relationships and the row cap, deadline
  and memory checks are unchanged; `NAMIDB_ID_PIPELINES=0` restores the
  copy per relationship. With one connection and warm caches, server CPU
  time per query fell 6 to 14% on IC3, IC5, IC6, IC9, IC10, IC12 and IC14
  at LDBC SNB scale factor 0.1 (3 to 9% fewer instructions) and 2 to 9%
  fewer instructions at scale factor 1 (IC6 about 28% less CPU time); the
  short reads are unchanged. Most of what remains of these queries is
  outside the hop: reading endpoint records, joins over the expanded rows
  and per-row memory accounting.
- **A streamed single-hop aggregate counts what it holds against the row
  cap.** `MATCH (a)-[:R]->(b) RETURN a.k, count(*)` (any aggregate with a
  streamed fold, over one hop and its filters) folds each expanded row as the
  hop produces it and holds only its groups, yet it was refused with the row
  cap (`NAMIDB_QUERY_ROW_CAP`, default 1,000,000) once more rows than the cap
  had streamed through it. The cap now counts the groups the fold holds and
  the rows it returns; the per-query memory limit still bounds the fold.
  Such a statement now answers; one that holds more groups than the cap is
  still refused. On a social-network dataset of 3.2 million messages,
  `MATCH (p:Person)<-[:HAS_CREATOR]-(m:Message) RETURN p.id, count(m),
  max(m.length)` was refused after 20 to 24 s on 4 cores; it now answers
  (the same rows as another graph database) in 111 s with a 3.5 GB peak, so
  it needs a query timeout above the 30 s default.
  `NAMIDB_AGGREGATE_HELD_ROW_CAP=0` counts the streamed rows as 3.6 did.

- **Projected endpoint reads.** When an expansion's endpoints are bound with
  only some of their properties (a filter and sort keys under a top-k, the
  properties a statement returns or aggregates), each endpoint used to be
  read whole: its record decompressed, every property decoded and the view
  cached, to keep two values. Such reads (`Snapshot::batch_lookup_nodes_projected`)
  now come from two in-memory structures built from what a node SST already
  stores, so nothing on disk changes: the SST's structural columns (ids,
  versions, tombstones, labels), decoded once into a sorted index, and the
  SST's node-property pages, decoded one page of one property at a time and
  then answering every endpoint that page covers. Versions are reconciled
  across the memtable and every SST exactly as the whole read does, the
  views carry every label, and an SST without property pages, too large for
  the budget, or whose pages fail validation, is read whole as before; so
  are small reads that would decode more pages than records. Applies to
  single-hop endpoints whose binding is projected (not to path bindings,
  variable-length hops or back-references), the paged single hop's keys and
  page, and the survivors of a streamed top-k. The structures share one
  process-wide cache, `NAMIDB_PROJECTED_READ_CACHE_MIB` (a share inside
  `NAMIDB_CACHE_MAX_BYTES`, see below; `0` turns the cache and the route
  off), which the memory guard's reclaim releases with
  the other shared caches. `NAMIDB_PROJECTED_NODE_READS=0` restores the
  whole reads. An SST's index is built only once reads have asked it for a
  sixteenth of its rows, so a few small reads on a cold reader never pay for
  it, and a single hop the route would read whole takes its own label-proof
  path instead. On a social graph of 0.33 million nodes (one connection,
  median of five parameter sets) the five traversals that read most
  endpoints went from 1.29 s, 2.70 s, 685 ms, 40 ms and 27 ms to 343 ms,
  653 ms, 495 ms, 36 ms and 18 ms, and the server's memory from about
  4.5 GiB to 1.1 GiB; on 3.2 million nodes the same traversals went from
  23.0 s, 19.2 s, 5.09 s, 577 ms and 314 ms to 3.43 s, 5.83 s, 4.47 s,
  232 ms and 65 ms, and 16 connections over the whole mix from 0.57
  statements/s with 13 timeouts to 4.52 with none.
- **Endpoint filters run on the decoded property pages, and the projected
  route reaches variable-length hops.** A filter right after an expansion
  that reads only the endpoint's own properties and parameters
  (`MATCH (a)<-[:R]-(m) WHERE $lo <= m.date < $hi`) used to be evaluated on
  rows: every endpoint was read, given a view, a node value and a row, and
  most of them were then dropped. The filter is now also evaluated by the
  projected read itself, on the decoded pages of the properties it reads,
  and only the endpoints it passes get a view; the pages of the other kept
  properties are read only where some endpoint passed. The Filter stays in
  the plan and runs again on what passes, so only whole predicates of the
  leading Filters are pushed, they may read nothing of the row but
  `alias.key` values, parameters and literals, no subquery, pattern or
  argument-less or non-deterministic function, and a predicate that raises
  an error keeps the endpoint (the Filter raises it as before). It applies
  to streamed expansions (inner hops and the last hop of a streamed top-k or
  aggregate) and to the fused single-hop aggregate, never to an OPTIONAL hop.
  A streamed top-k whose sort keys read only the endpoint's properties also
  hands the read its running cut: once the heap is full, an endpoint whose
  keys do not sort strictly before the heap's worst row is dropped on the
  pages too. `NAMIDB_ENDPOINT_PREFILTER=0` turns both off. Where a filtered
  property is read from a key column, a block of 65,536 rows whose stored
  minimum and maximum the pushed predicate refuses as a whole is refused
  without evaluating it, row by row only for the values that lie in that
  range (rows without the property, with a null or a NaN are still
  evaluated); only predicates that cannot raise an error (comparisons and
  null tests of the endpoint's keys, literals and parameters, joined by
  `AND`) refuse a range, and `NAMIDB_KEY_COLUMN_RANGES=0` evaluates every
  row. The levels of a
  variable-length expansion without a path binding now read their endpoints
  through the projected route too (every existing endpoint is returned,
  whatever its labels, and no filter is pushed there);
  `NAMIDB_PROJECTED_VAR_LENGTH=0` reads them whole as before. On a
  generated social graph (LDBC SNB interactive reads, not an audited
  benchmark result; scale factors 0.1 and 1, one connection, old and new binaries alternated on the same cores) the
  medians of IC3 went from 461 ms to 194 ms and from 4.47 s to 2.01 s, and
  of IC9 from 364 ms to 321 ms and from 3.35 s to 2.11 s, with the same
  answers; IC5 and IC6 stayed within noise. With 16 connections on a shared
  machine the whole mix went from 12.9 to 23.6 statements/s and from 3.6 to
  4.4.
- **Projected reads find rows through an in-memory node directory and
  filter on typed values.** Reading one or two properties of many endpoints
  (a date range over the messages of a set of people) spent most of its time
  finding each id's row: a binary search over every id of the SST, which
  misses the processor cache at nearly every step on a large SST, then a
  hash map per batch to reconcile versions across SSTs, a sort, and a whole
  expression evaluation on a scratch row per candidate. Each SST's
  structural index now also holds an id hash table (four bytes per slot,
  built in memory from the ids it already decoded, weighed in the
  projected-read cache and released with it); a batch looks its ids up in
  two passes so the cache misses overlap, reconciles versions by input
  position (memtable and staged writes first, then the newest stored
  version, exactly as before), sorts rows only when a property is read from
  its pages, and reads each key column once per row. A pushed endpoint
  filter made only of comparisons, `IN` and `IS [NOT] NULL` tests of the
  endpoint's properties against literals and parameters (and a top-k cut
  over plain properties) is compiled once and decided on the stored typed
  value with the same comparison functions the executor uses, before any
  value or view is built; anything else, or a comparison that would raise
  an error, is decided by the expression as before. Nothing written
  changes. The table takes 32 MiB for an SST of 3.2 million nodes.
  `NAMIDB_NODE_DIRECTORY=0` restores the previous read. On a generated
  social graph (LDBC SNB interactive reads, one connection, old and new
  binaries alternated request by request on the same four cores, key-column
  stores), the medians of IC3 went from 153 ms to 103 ms at scale factor
  0.1 and from 1.42 s to 0.79 s at scale factor 1, of IC9 from 259 ms to
  197 ms and from 1.55 s to 0.89 s, and of IC2 from 34 ms to 25 ms at scale
  factor 1, with byte-identical answers; the other reads stayed within
  noise. With 16 connections on those four cores the mix went from 61-63
  to 66-69 statements/s at scale factor 0.1 and from 4.9-7.0 to 7.5-8.0 at
  scale factor 1, without errors.
- **Small reads no longer wait for a structural index.** An SST's
  structural index for the projected reads is built once the reads that
  needed it asked for a sixteenth of its rows in total. When many small
  reads (point reads, anchored hops) reached that together, the one that
  completed it waited for a structural scan of the whole SST inside an
  ordinary short statement. It now reads its records whole and the index is
  built in the background; a read that alone asks for a sixteenth of the
  rows still builds it inline. A cold point read after a start costs the
  same object-store requests with the projected reads on as off (2 requests
  in 2 waves in the test that counts them).
  `NAMIDB_PROJECTED_BACKGROUND_INDEX=0` builds inline as before.
- **The projected-read cache is inside `NAMIDB_CACHE_MAX_BYTES`.** Its
  budget was a quarter of the maximum (at most 1 GiB) in addition to it. It
  is now reserved inside the maximum before the other tiers are fitted, an
  eighth of it by default (at most 1 GiB; `NAMIDB_PROJECTED_READ_CACHE_MIB`
  sets it, clamped to the maximum, `0` turns it and the projected route
  off), it is counted in the shared cache usage, and the memory guard's
  reclaim still releases it.
- **In-memory adjacency is on by default.** The CSR adjacency cache
  (`NAMIDB_ADJACENCY`) was opt-in because it was keyed by the manifest
  version: every commit, a WAL group commit included, made it rebuild the
  whole relationship type. It is now keyed by the immutable edge SSTs of the
  type and direction, so a commit that does not flush or compact that type
  keeps it, and memtable relationships and deletions are overlaid at read
  time as before. A missing CSR is built in the background once a type is
  expanded repeatedly (after a flush, by merging the resident CSR with the new
  SSTs only), and the paged SST path answers meanwhile. Only expansions that
  do not read relationship properties use it. Its share of
  `NAMIDB_CACHE_MAX_BYTES` is the larger of 512 MiB and a quarter of that
  maximum (or `NAMIDB_ADJACENCY_BUDGET_MIB`), fitted with the other tiers; a
  type whose CSR does not fit stays on the paged path. `NAMIDB_ADJACENCY=0`
  restores the paged path everywhere. Answers are unchanged: a differential
  over random histories of relationship writes, deletes, flushes and
  compactions matched the paged path and a model at every step, and an
  interactive read workload on a generated social graph returned
  byte-identical answers. On that workload (one connection, 8 CPUs, warm
  caches, alternated with the previous build) expansions over a few
  relationship types took 0.26 to 0.6 times as long (for example a 3-hop
  tag-hierarchy expansion from every tag 943 to 332 ms, a forum and post
  join over friends 1803 to 662 ms, a weighted path search 2247 to 933 ms),
  others were unchanged, and 16-connection throughput rose about 30%. On a
  graph ten times larger (about 17 million relationships,
  8 GiB cache) the same expansions took 0.13 to 0.6 times as long from the
  first pass on, and the short reads were unchanged. One background build
  runs at a time, so a fresh process does not decode several relationship
  types at once.
- **Label proofs from memory, and small labels scanned by their own rows.**
  Proving that expansion endpoints carry the target label (or exist at all)
  walked each node SST's paged label sidecar for every batch of endpoints:
  header and footer validation, then root-to-leaf paths whose pages came
  through the range cache and were checksummed each time. On interactive
  reads that was a third of a weighted path search and a sixth of a
  friend-of-friend tag count. Each label of each node SST is now decoded once
  into a sorted id array held in memory, and a proof is a binary search.
  Nothing on disk changes: an array is a pure function of its immutable
  sidecar, loaded with the paged path's checks and the manifest's exact
  per-label count (any failure keeps the paged path), so a commit that does
  not replace the SST keeps it, and the memtable and newer SSTs are resolved
  first exactly as before. A label of at most 16,384 ids in an SST is loaded
  by the read that needs it, a larger one in the background while the paged
  path answers. The arrays get an eighth of the graph-topology (adjacency)
  share of `NAMIDB_CACHE_MAX_BYTES`, taken out of the adjacency cache's
  ceiling so the total is unchanged, and the memory guard's reclaim releases
  them. `NAMIDB_LABEL_MEMBERS=0` keeps every proof on the sidecar pages (and
  so does `NAMIDB_ADJACENCY=0`). Separately, a projected scan of a label
  (`MATCH (c:Country) RETURN c.name`, `MATCH (t:Tag {name: $x})`) read the
  structural columns of every row of every node SST to find the label's
  rows: about 27 ms for a 111-node label among 0.33 million nodes. When the
  compacted label's postings are at most a sixteenth of its SSTs' rows, its
  ids now come from the postings and its rows are read by id with only the
  projected and filtered properties; predicates are evaluated on those rows,
  and rows come back in the same order. The same holds for a limited scan and
  for a label of at most 16,384 ids visited by a streamed top-k. Any posting
  whose row is missing or lacks the label sends the scan back to the
  structural pass. `NAMIDB_LABEL_SCAN_POSTINGS=0` keeps the structural pass.
  Answers are unchanged (a differential of both routes against the paged
  sidecar and the whole node read over random graphs with relabels, deletes,
  overlapping SSTs and unflushed writes, and byte-identical answers on an
  interactive read workload). On a generated social graph of 0.33 million
  nodes (one connection, 4 CPUs, alternated with the previous build) a
  weighted path search went from 199 to 134 ms, a tag-class reply count from
  225 to 172 ms, a friend-of-friend tag count from 342 to 272 ms and a
  birthday-window recommendation from 61 to 54 ms; on 3.2 million nodes from
  1.95 to 1.16 s, 613 to 329 ms, 3.42 to 2.47 s and 494 to 382 ms. Projected
  scans of small labels (countries, tag classes, a city top-3, organisations
  by name) went from 27 to 42 ms to 0.6 to 11 ms on the smaller graph and from
  230 to 260 ms to 0.4 to 10 ms on the larger one, where a tag by name and
  persons by first name went from 267 and 247 ms to 53 and 12 ms. New metrics:
  `namidb_label_member_probes_total`, `namidb_label_member_ids_total`,
  `namidb_label_member_loads_total{mode}`, `namidb_label_member_evictions_total`,
  `namidb_label_member_resident_bytes`, `namidb_label_scan_postings_total`.
- **Expansions read many nodes' relationships in one batched edge read.**
  Where no in-memory adjacency serves a type (a type whose CSR does not fit
  its budget, expansions that read relationship properties, and the first
  queries of a process before the background build lands), each node's
  relationships were a separate paged lookup that read and checksummed its
  own key-index window, offsets, partner block, LSNs and tombstone bits, and
  decoded its own property pages. The frontier of a variable-length or
  shortest-path expansion and the read-ahead of an expansion's first hop now
  ask for up to 256 nodes at once: the keys each edge SST admits are resolved
  level by level, every checksum page read and verified once per level for
  the batch, and every property page decoded once. Answers and their order
  are unchanged (per-key differentials over random histories and over SSTs
  with properties, updates and deletions, and byte-identical answers on an
  interactive read workload). With the paged route forced
  (`NAMIDB_ADJACENCY=0`, one connection, 8 CPUs, warm caches, alternated
  with the previous build) expansion-heavy reads took 0.26 to 0.82 times as
  long (for example a forum and post join over friends 1096 to 394 ms, a
  weighted path search 1712 to 644 ms, forum memberships of friends of friends
  filtered on the join date 2234 to 1108 ms); with the default route, where property
  reads and the paged path still serve, 0.49 to 0.93 times as long (for
  example friends' workplaces filtered on the relationship's start year 40
  to 20 ms), and the rest unchanged. On a graph ten times larger (about 17
  million relationships, 8 GiB cache) the default route took 0.33 to 0.95
  times as long for those reads (friends' recent messages 268 to 89 ms) and
  the paged route 0.35 to 0.69 times (a weighted path search 16.4 to 6.5 s).
  `NAMIDB_EDGE_BATCH=0` reads node by node.
- **Smaller in-memory adjacency.** A CSR edge took 25 bytes per direction. A
  partner is now a 32-bit index into the type's distinct partners when that
  is smaller (otherwise the full id), and the deletion bit is folded into the
  LSN, kept as a 32-bit offset when the LSN span allows (with exact 64-bit and
  separate-column fallbacks). On a generated social graph of 17 million
  relationships, the CSRs of every type and direction went from 1.09 GB to
  0.65 GB (31.6 to 18.7 bytes per relationship and direction, keys
  included), so about 1.7 times as many relationships fit the default
  budget. Building a CSR no longer holds a decoded and sorted copy of every
  row: the sorted edge SSTs are merged one key at a time, with the same
  last-LSN rule. `NAMIDB_ADJACENCY_COMPACT=0` keeps the previous layout.
- **Neighbour lists straight from the in-memory adjacency.** A read of a
  resident CSR rebuilt every node's partner list through a per-partner map:
  a map entry, a version check and a relationship value per row, a scan of
  the memtable for the node (for an incoming read, of every buffered
  relationship of the type), then a sort. A CSR already holds one row per
  partner in partner order (its build keeps each partner's newest version),
  so when nothing of that node and type is buffered in the memtable or the
  writer's staged changes, the list is now the slice's live rows as stored:
  the same relationships, versions and order. The memtable also indexes its
  relationships by destination, so that check, and the reconcile of a node
  that has buffered writes, no longer walk the whole type for an incoming
  read (the index costs about 80 bytes per buffered relationship, outside the
  flush trigger's size estimate, which is unchanged). A CSR finds a node
  through a bucket table of its keys (2 to 4 bytes per key, counted in the
  adjacency budget) before the binary search. Batched reads can also return
  bare partner ids, without relationship values. With the setting on and off
  on the same build, alternated on four pinned cores at scale factor 0.1,
  friends' tags 207 to 172 ms, a weighted path search 108 to 93 ms, friends
  in two countries 148 to 126 ms, recent replies 9.1 to 8.2 ms and friends'
  recent messages 8.7 to 7.9 ms at one connection, and 16 connections ran
  67.5-68.3 against 72.0-74.9 statements per second; at scale factor 1,
  friends' tags 1891 to 1678 ms, friends in two countries 1541 to 1391 ms
  and friends of friends' recent messages 1665 to 1496 ms (two runs each
  took 0.87 to 0.91 times as long); short anchored reads took 0.91 to 1.02
  times as long (200 alternated samples each, within noise).
  `NAMIDB_CSR_FAST_PARTNERS=0` reconciles every node, walks the type and
  binary-searches all keys, as before. Nothing written changes.
- **Correlated pattern checks and subqueries reuse their work within a
  statement.** A read statement now keeps, per correlated `[NOT] EXISTS`,
  pattern comprehension and `CALL { WITH … }` subquery, the answer for each
  distinct value of the variables it imports, and reuses it for every row
  that repeats them. A pattern check against one bound node (`(p)-[:T]->()<-
  [:I]-(person)` per post) reads that node's relationships once into a set
  after 32 checks against it, and pairs the set lacks are answered without a
  storage read; a `[NOT] EXISTS` over a short chain of single hops ending at
  a bound node runs for up to 1024 outer rows at once instead of once per
  row. A list comprehension with a pattern in its body
  (`[p IN posts WHERE (p)-[:T]->()]`) no longer copies the whole list onto
  every element. Answers are unchanged: a differential against the per-row
  paths and against a reference graph database over random graphs with
  parallel relationships and self-loops found no difference. Nothing is
  reused across statements or inside write statements; the memo holds at
  most 64 MiB (`NAMIDB_SUBQUERY_MEMO_BYTES`) and a quarter of the query's
  remaining memory budget. `NAMIDB_SUBQUERY_MEMO=0`,
  `NAMIDB_EXPAND_INTO_SET=0` and `NAMIDB_SEMI_APPLY_BATCH=0` restore the
  per-row paths. With one connection and warm caches, a friend
  recommendation that counts each friend-of-friend's posts sharing a tag with
  the person's interests took 75 to 80% less time, and a path weighting that
  runs two 3-hop pattern comprehensions per relationship of every shortest
  path 20 to 25% less.
- **Correlated chains whose answer needs only identities are walked by
  id.** Three kinds of correlated subplan used to build a row, with a node
  value, for every relationship they followed, only for the consumer to
  keep a count or a yes/no: a `[NOT] EXISTS` (or pattern predicate) over a
  chain of single hops that ends on a node the outer row binds; an
  `OPTIONAL MATCH` chain whose `WHERE` only tests `x IN <list>` on the
  chain's nodes and whose new variables are read later only as `count(x)`
  or `id(x)`; and a pattern comprehension or `COUNT { }` over a chain of two
  or more hops whose projection reads nothing the chain binds
  (`[(a)<-[:R]-(:C)-[:S]->(:M)-[:R]->(b) WHERE b.k = $v | 1.0]`). These now
  walk the chain on node ids (the in-memory adjacency's id-only partner
  reads, labels and existence proven in batches), test `IN` against an id
  set built once per outer row, and evaluate a comprehension's `WHERE` once
  per distinct end node (bound as the hop binds it) instead of once per
  path. Within a read statement each start node's walk is kept per chain
  shape, inside the subquery memo's budget, so a node that many rows reach
  (both ends of every relationship of every path, say) is walked once.
  Answers and their order are unchanged: a chain whose two hops could
  follow the same relationship, a walk over 4 million paths, and any other
  shape keep the row paths, and a differential over random graphs with
  unflushed and deleted nodes and relationships, label changes,
  self-loops, null lists, duplicates and non-node values in lists matched
  them exactly. `NAMIDB_ID_CHAINS=0` restores the row paths. Nothing written
  changes. Server CPU time per statement, measured against the previous
  build on two graph sizes: a path weighting that runs pattern
  comprehensions of constants per relationship of every shortest path took
  80 to 90% less (latency down by the same ratio, alone and with 16
  connections); a forum ranking that counts each forum's posts by people of
  a friends-of-friends list, about half less on the larger graph (on the
  smaller one the aggregation ahead of it dominates); a recommendation
  query with a `NOT EXISTS` toward the person 20 to 45% less. Queries
  without such a chain run as before.
- **shortestPath from one start node to many targets.** The search that
  serves every target of one start node now reads the nodes of the paths it
  returns in one batch instead of one storage read after the other, and on
  the last level of a bounded search (`*1..3`), when fewer targets remain
  than nodes on the frontier, reads the remaining targets' relationships
  with the pattern reversed instead of every frontier node's. The paths
  returned are the same. A search from one person to every person of a
  given first name within 3 hops, with one connection and warm caches, took
  860 ms on a graph of 330,000 nodes and now takes about 20 ms, and 7.4 s on
  a graph ten times larger and now about 100 ms.
- **Chains toward a bound node walk from it.** A pattern written from a new
  labelled node toward a node an earlier clause bound
  (`MATCH (a:Person {id: $x}) WITH a MATCH (m:Comment)-[:HAS_CREATOR]->(q)-[:KNOWS]-(a)`)
  crossed every bound row with a scan of the first node's label and walked
  every scanned node. The single-hop case already started at the bound node;
  a chain of two or more hops now does too, and so does a chain that ends on
  an element of a list the earlier clause collected
  (`WITH collect(f) AS fs MATCH (m:Post)-[:HAS_CREATOR]->(z) WHERE z IN fs`):
  it walks back from each distinct node of the list. Each is taken when
  statistics price the walk from the bound end no higher than the scan.
  Answers are unchanged (checked against the left-to-right plan on a flushed
  store with an unflushed delta, and against another graph database on a
  social-network dataset of some 300,000 nodes). On that dataset, with one
  connection, three chains toward a bound person went from 0.4 s, 4.3 s and
  7.0 s to 2.4, 34 and 11 ms, and two chains ending on a collected list of a
  person's friends from 150 and 580 ms to 3 ms; the same over friends and
  friends of friends, refused before by the per-query memory limit, now
  answers. `NAMIDB_ANCHOR_SELECTIVITY=0` keeps the written order.
- **Chains toward a bound node with a filtered first node.** The two rules
  above kept the written plan when the chain's first node had a filter that
  pushdown folds into its scan (`(p:Person {gender: 'female'})-...`,
  `WHERE p.age < 30`). The folded filter is now turned back into the exact
  expression it came from and applied on top of the walk from the bound end,
  and the cost check starts the walk from the scan on the rows that filter
  keeps. Answers are unchanged (checked against the written plan and the
  naive plan over generated graphs). On the dataset above, a two-hop chain
  from persons of one gender toward a bound person went from 85 to 2.6 ms,
  one from the comments of one browser from 630 to 5 ms, and one from the
  long posts of a collected list of friends from 340 to 4 ms.
  `NAMIDB_ANCHOR_SCAN_PREDICATES=0` keeps the written plan for such chains.
- **The node-view cache keeps what is reused, gets a real share of the
  cache maximum, and no longer serialises readers.** The cache of decoded
  node records shared across queries evicted first in, first out, so a read
  that touched more endpoints than fit missed on every one of them and
  pushed out the records other reads kept reusing. It now evicts with
  S3-FIFO: a new record waits in a probation queue holding a tenth of the
  cache, only a record hit again moves to the main queue, the main queue
  gives a record one more pass per hit (up to three), and a record evicted
  from probation too early is admitted straight to the main queue when it
  is read again. `NAMIDB_NODE_CACHE_EVICTION=fifo` restores the old order.
  A probe no longer hashes and compares the namespace and label strings,
  nor allocates the label: the pair is hashed once per query and label,
  and a hit still compares the strings exactly, so namespaces stay
  isolated whatever the hash. The one lock over the whole cache is now up
  to 64 independently locked shards (one per 4 MiB), and a hit takes only
  a read lock (`NAMIDB_NODE_CACHE_SHARDS` overrides the count). The default
  size was the larger problem: the cache's 256 MiB request was fitted
  proportionally beside the other tiers' requests and got about 65 MiB of
  the 1 GiB default `NAMIDB_CACHE_MAX_BYTES`, and never more than 256 MiB
  at any maximum. Unless `NAMIDB_NODE_CACHE_BUDGET_MIB` is set (which
  restores the 3.6 split), a quarter of the maximum is now reserved for it
  before the other tiers are fitted into the rest; the total stays within
  the maximum. Answers are unchanged: byte-identical to the previous build
  on every recorded query of the measurements below, and identical in a
  randomized differential against it and another graph database (2,000
  generated reads and a write phase), run once with the default cache and
  once with a 4 MiB node-view cache split into four shards. Measured on a
  social-network dataset of some 300,000 nodes on a shared, heavily loaded
  host (8 CPUs for the engine; ranges are separate runs): with the 1 GiB
  default, a two-hop expansion to some 100,000 messages sorted for the top
  20 went from 1.45-1.6 s to 0.93-1.28 s with one connection and from
  4.7-5.9 s to 1.5-3.0 s with 16, a one-hop expansion to recent messages
  from 41-48 to 20-24 ms, and 16 connections running the whole mixed read
  set from 12-14 to 15-28 statements per second (21 with the new cache at
  the old 65 MiB size, about 26 at the new size with first-in-first-out
  eviction). With `NAMIDB_CACHE_MAX_BYTES` at 8 GiB the same
  two-hop read went from 1.0 s to 0.36 s (2.3 s to 0.44 s with 16
  connections), a two-hop read filtered by two countries from 1.24 to
  0.79 s, and the mixed set from 21 to 42 statements per second. On a
  dataset ten times larger, 16 connections went from 0.33 to 0.86
  statements per second at 1 GiB (6 timeouts instead of 14) and from 1.2 to
  2.3-2.5 at 8 GiB (no timeouts instead of 2); at 8 GiB with one connection
  the two-hop read went from 19.5 to 13.9 s in the quieter of two runs, but
  a weighted shortest path between two people took 4.8 s before and 5.7 to
  6.6 s after, and a reply count over friends 0.90 s before and 1.06 to
  1.18 s after.
- **Node values are shared from storage to the row instead of copied.** A
  decoded node's label set and property map are now reference-counted
  (`LabelSet`, `NodeProperties` in the storage crate): a node-view cache hit,
  a batched lookup answered from the cache and every copy of a view copy two
  pointers instead of the whole map under the shard's read lock, rows of
  one SST with the same labels share one label set, and turning a view into
  a query value moves its values when nothing else holds them and clones
  only the kept properties when a cache does. A single hop whose consumer
  keeps only some of the endpoint's properties now builds each endpoint's
  row value once, by moving the projected values, and every row that
  reaches the endpoint binds that shared value; the endpoint maps of an
  expansion hash node ids with a seeded folded multiply instead of SipHash;
  and an expansion builds a relationship's row value only when the pattern
  binds the relationship or a path. Answers are unchanged: byte-identical
  to the previous build on every recorded query below, and identical in the
  randomized three-way differential (2,000 generated reads and a write
  phase, label-change sequences and edge probes) and in a randomized
  differential of the projected endpoint queries with each setting.
  `NAMIDB_SHARED_ENDPOINT_VALUES=0` keeps the per-row values,
  `NAMIDB_EXPAND_ID_HASH=0` SipHash and `NAMIDB_SHARED_LABEL_SETS=0` one
  label set per decoded node. Measured on the social-network dataset above
  with one connection, the server pinned to 4 CPUs of a shared, loaded host,
  each statement alternated between the previous build and this one: at
  some 300,000 nodes the two-hop read filtered by two countries went from
  412 to 341 ms, the two-hop expansion to messages sorted for the top 20
  from 650 to 576 ms, a tag co-occurrence read from 772 to 688 ms, the
  forums joined by friends of friends from 732 to 576 ms and a friend
  recommendation from 124 to 102 ms; at ten times the
  size the same reads went from 6.1 to 4.7 s, 3.3 to 2.8 s, 4.0 to 3.4 s,
  3.6 to 2.9 s and 769 to 642 ms. The slower weighted shortest path and
  reply count noted in the previous entry do not reproduce in this release:
  neither read uses the node-view cache any more (their time is in label
  proofs and range reads), and with each of `NAMIDB_NODE_CACHE_EVICTION=fifo`,
  `NAMIDB_NODE_CACHE_BUDGET_MIB=256` and `NAMIDB_NODE_CACHE_SHARDS=1` both
  stay within 1% of the default at the larger size.
- **Whole-pattern OPTIONAL MATCH runs as a hash join.** An `OPTIONAL MATCH`
  over a chain of hops that has to match as a whole (several hops, a
  `WHERE`, `WHERE x IN <collected list>` included), and a correlated
  subquery over such a chain, ran its pattern once per input row: many
  small walks, each reading its relationships alone and copying every
  variable it imported onto each row it walked. The input rows are now
  answered a window at a time: the chain runs once over the window's
  distinct values of the variables it reads, and each row probes the result
  by hash, with the pattern's `WHERE` as the join condition; a row that
  matches nothing keeps its one row of NULLs (a group with no match still
  counts 0). A node the `WHERE` compares only by identity (`x IN list`,
  `x = y`) and nothing later reads is not loaded. Rows, their order and
  errors are the per-row path's: a differential over random graphs with
  parallel relationships, self-loops, nulls and duplicates in the lists, part
  flushed and part in memory, found no difference, and a window whose chain
  fails falls back to the per-row runs. Memory is metered as before.
  `NAMIDB_APPLY_HASH_JOIN=0` restores the per-row runs. On a social-network
  dataset of some 300,000 nodes, with one connection, counting each forum's
  posts by the friends and friends of friends who joined it took 10 to 30%
  less time, and its median at 16 connections went from 2.4 to 1.0 s.
- **Walks no longer copy what nothing reads.** A hop copied every variable
  of its input row onto each row it produced, so a list collected earlier
  and no longer needed was copied once per walked row. The liveness pass
  that already trims `UNWIND` rows now also passes through hops and
  correlated subqueries: a hop drops from its input rows, and a subquery
  from its output rows, every variable no later clause reads. It stays
  conservative: under `DISTINCT`, joins, `UNION` without `ALL`, write
  clauses, `RETURN *` and any operator it does not model, nothing is
  dropped. Answers are
  unchanged (the same differential, and every existing suite).
  `NAMIDB_CARRY_LIVENESS=0` keeps every variable. On the same dataset, a
  walk from posts to a list of a person's friends and friends of friends
  (481 people) went from 8.6 s to 165 ms, the time of the same walk written
  without the list, and with one more hop from 72 s to 0.48 s.
- **allShortestPaths between two nodes meets in the middle.** The search
  kept one state per partial path, copying each path's nodes and
  relationships at every level and reading the adjacency of every state's
  last node, repeats included, up to the level that reaches the target. For
  one pair it now expands whole levels from both ends over nodes, stops at
  the first level where they meet (which fixes the shortest length), and
  enumerates the shortest paths from the relationships that lead there, in
  the order the old search returned them. The paths and their order are
  unchanged (compared row for row with the old search over generated graphs
  with parallel paths, self-loops and deleted nodes). On a social-network
  dataset of some 300,000 nodes a pair three hops apart went from about
  110 ms to about 5 ms. `NAMIDB_ALL_SHORTEST_BIDIRECTIONAL=0` keeps the old
  search.
- **Shortest-path searches read only the topology.** A `shortestPath` or
  `allShortestPaths` whose path or relationships are read as values
  (`RETURN p`, `relationships(p)`, `r.weight`) read every relationship the
  search reached with its properties, at every level, although only the
  relationships on the returned paths are ever shown. Every shortest-path
  search between bound nodes (one pair meeting in the middle,
  `allShortestPaths` for one pair, many targets of one source, lower bounds
  of two or more) now reads partner ids alone, through the in-memory
  adjacency where it is resident, and then reads the full values of just
  the returned paths' relationships, in one batched lookup per relationship
  type. The same paths are chosen among those of equal length and the rows
  are unchanged: compared with the old reads, and with a brute-force search,
  on generated graphs with two relationship types, parallel relationships,
  self-loops, deletions, compactions and unflushed writes. The
  meet-in-the-middle searches also key their per-node maps with the
  expansion id hasher, and the one-pair search keeps one compact entry per
  reached node (depth, parent, and the relationship's type, orientation and
  parallel ordinal) instead of a depth map plus a parent map holding a whole
  relationship value, rebuilding only the returned path's relationships. A
  path read through `IS NULL` as well as `length()` also counts as read
  through its length only (see below). On a social-network dataset of some
  three million nodes, the length of the shortest path between two people
  went from about 2.1 to about 1.1 ms (four cores, one connection), and
  from about 0.9 to about 0.5 ms on a tenth of it.
  `NAMIDB_SHORTEST_TOPOLOGY=0` reads properties during the search and keeps
  whole relationship values per reached node again.
- **A shortest path between two nodes walks partner ids.** The
  meet-in-the-middle `shortestPath` search for one pair read each level as
  relationship values: one value per adjacency entry, with its type name
  copied into it, built and dropped for every relationship of every frontier
  node, although the search only follows partners and keeps, per reached
  node, the node it came from. It now reads each level as partner ids
  (straight from the in-memory adjacency where it is resident), keeps per
  reached node its depth, predecessor, relationship type and orientation,
  and builds relationship values only for the returned path. The partner
  lists, their order, the side expanded at each round and the meeting rule
  are those of the value search, so the same path is returned among those
  of equal length; compared path for path with the value search, and with a
  breadth-first search, on generated graphs with two relationship types,
  self-loops, deleted relationships and nodes, levels wider than one batched
  read, flushed and compacted files and unflushed writes, through the
  adjacency and through the edge files. A pattern type holding parallel
  relationships keeps the value search (the path must keep the
  relationship's parallel ordinal), and so does `NAMIDB_EDGE_BATCH=0`.
  The working-memory check and the deadline are unchanged. On the
  social-network dataset above (eight cores, one connection), the shortest
  path between two people took about 0.53 instead of 0.6 ms, with a sixth
  less server CPU per statement, and about 0.6 instead of 0.8 ms on the
  dataset ten times larger (with the inline HTTP reads below, about 0.4 ms
  on both). `NAMIDB_ID_BFS=0` keeps the value search.
- **Endpoint values in a WHERE are read once.** A `WHERE` comparing
  `startNode(r).id` or `endNode(r).id` of a relationship bound earlier
  looked each call up separately and carried the whole node on every row of
  the pattern under it; an OR of endpoint comparisons
  (`(a.id = startNode(r).id AND b.id = endNode(r).id) OR (...)`) made eight
  lookups and eight node copies per row. The property value is now hoisted
  instead of the node, and the same call on the same variable is looked up
  once per `WHERE`: two lookups, and a number per row. With the shortest
  path change above, a path weighting that runs two such pattern
  comprehensions per relationship of every shortest path between two people
  went from 580 to 310 ms with one connection and from 830 to 400 ms with
  16 (on the dataset above, eight cores), and from 5.4 to 3.3 s with one
  connection on a dataset ten times larger. `NAMIDB_ENDPOINT_VALUE_HOIST=0`
  hoists every call as a node, as before.
- **Rows share their node values.** Every row an expansion produces is a
  copy of its input row, and that copy duplicated each node the row held,
  label set and property map included; every filter or projection that
  dropped a row then freed those copies one by one. Node values are now
  shared by the rows that hold them and copied only when a write changes one
  (what each row sees after a `SET` or `REMOVE` is unchanged). The
  working-memory estimate still charges every holder the whole node, so
  every memory decision is unchanged; it now sizes each shared node once per
  estimate instead of once per holder (`NAMIDB_SHARED_HEAP_MEMO=0` sizes
  every holder from scratch). Answers are unchanged (checked against the
  previous build and another graph database on randomized queries and
  writes, and on a social-network dataset of some 300,000 nodes). On that
  dataset, with one connection and warm caches, the multi-hop reads that
  carry several nodes per row take 10 to 45% less time (for example friend
  recommendations 131 to 75 ms, friends of friends seen in two countries 819
  to 575 ms), on a graph ten times larger 6 to 37% less (friend
  recommendations 1.07 to 0.68 s), the short reads are unchanged, and 16
  connections running the whole read set complete about 12% more statements
  per second.
- **Less fixed work per statement.** A short read (a node by its key, its
  neighbours, a message and its author) spent about a third of the server's
  CPU on work that did not depend on the data:
  - A repeated statement is no longer parsed, lowered and optimized again,
    over HTTP or Bolt. Each namespace keeps the parse of a statement text
    and its plan against the namespace's current optimizer statistics; the
    plan depends only on the text and those statistics, never on parameter
    values. Every commit gives the namespace new statistics, and the first
    statement planned against them drops the plans built against the old
    ones, so a plan is never reused across a change of statistics, indexes
    or constraints. Bounded to 1024 statements of up to 16 KiB, and to
    2 MiB of statement text, per namespace and cache (the parse cache and
    the plan cache), so distinct large statements cannot hold memory no
    budget sees. `NAMIDB_STATEMENT_CACHE=off` plans every request as before.
  - The memory admission of a read sampled the resident set from procfs on
    every statement. It now reuses a sample at most 2 ms old while the
    process is below the reclaim threshold (or has no memory ceiling); near
    the threshold every admission samples afresh, and a running query's own
    memory probe always does. `NAMIDB_MEMORY_SAMPLE_REUSE_MS` sets the window
    (`0` samples on every admission).
  - Without a memory ceiling (the default), every read admission queued a
    reclaim pass that has nothing to do without a ceiling on the blocking
    pool, and the admissions that found one queued waited for it. They no
    longer do; with a ceiling nothing changes.
  - Twelve storage read functions (node lookups by key and by id, edge
    lookups, label scans) opened an INFO tracing span on every call, which
    the default log filter then created and dropped. They are DEBUG spans
    now; `RUST_LOG=namidb_storage=debug` shows them as before.

  On a social-network dataset of some 300,000 nodes, with the server on 8
  cores, the seven short reads went from 0.3 to 0.9 ms to 0.2 to 0.6 ms
  (median) with one connection over HTTP and from 0.4 to 0.9 ms to 0.3 to
  0.8 ms over Bolt, and their mix over HTTP from about 13,100 to 19,600
  statements per second at 16 connections (median latency 0.7 to 1.6 ms
  before, 0.5 to 1.2 ms after) and from 14,400 to 19,800 at 64. Answers are
  unchanged.

- **Point reads no longer queue behind long reads.** When every read slot
  (`NAMIDB_MAX_CONCURRENT_QUERIES`, two per CPU) was taken by long reads, a
  lookup by id or key waited in the same queue as they did: at 64
  connections running a mix of long and short reads, the short reads'
  median rose from about 1 ms to over a second. A bounded point read
  (every start a lookup by id or by an indexed property, at most three
  single-hop expansions, then only filters, projections, top-k, `DISTINCT`
  and aggregates, with no list loops or subqueries) now takes a slot of a
  separate point-read lane while the read slots are full, so it runs
  alongside the long reads instead of after them. The lane has one slot per
  CPU (at least four; `NAMIDB_POINT_READ_SLOTS`, `0` turns it off) and is
  used only when the read slots are full; every other read queues exactly
  as before, and answers do not change. `namidb_point_reads_on_lane_total`
  counts the reads it admitted.
- **Short reads that are not point reads no longer queue behind long
  reads either.** A read that starts from a lookup but has no static cost
  bound (a variable-length walk such as `-[:REPLY_OF*0..]->`, a shortest
  path between two looked-up nodes, an `OPTIONAL MATCH` around one node)
  could not take the point-read lane, so at 64 connections mixing long and
  short reads it waited about two seconds for a read slot while executing
  in about a millisecond. The server now learns per statement text whether
  such a read runs short: after three consecutive executions each within
  `NAMIDB_SHORT_READ_MS` (default 50 ms, measured from admission, queue
  time excluded) a read whose every start is a lookup by id or by an
  indexed property (no scan, no `UNWIND`, no procedure, no write) takes a
  slot of a separate short-read lane while every read slot is taken. One
  execution over the budget takes the statement off the lane, and a lane
  run still going past the budget stops further lane admissions of that
  statement before it ends. The lane has one slot per CPU (at least four;
  `NAMIDB_SHORT_READ_SLOTS`, `0` turns it off), so however wrong a
  prediction is it adds at most that many reads to the read slots. Answers
  do not change; `namidb_short_reads_on_lane_total` counts the reads it
  admitted.
- **Very short HTTP reads run on the connection's worker.** Every HTTP
  read executes on a thread of its own, so that a CPU-bound query shares
  the CPUs instead of pinning a runtime worker. For a read of a few hundred
  microseconds the move cost about as much as the read: two thread
  wake-ups and context switches per request. The server now learns per
  statement text whether recent executions were very short: after four
  consecutive executions each within `NAMIDB_HTTP_INLINE_READ_US` (default
  1000 microseconds, from the start of execution to the end of the response
  body), a read whose every start is a lookup by id or by an indexed
  property runs on the worker that serves its connection. One execution
  over the budget, or an abandoned one past it, takes the statement back to
  its own thread, and at most half the runtime workers (at least one) run
  such a read at once, so a wrong prediction never holds every worker. The
  read keeps its deadline, row cap, memory budget, admission permits and
  cancel flag, and a client that goes away stops it at once. Answers and
  response bytes do not change (the bodies of every statement of an
  interactive social-network workload compared byte for byte, before and
  after a statement earns it); `namidb_http_inline_reads_total` counts
  them. On the social-network dataset (eight cores, one connection) a person,
  a message or a message's author by key took 0.15 to 0.3 ms instead of 0.2
  to 0.45 ms, with 0.05 to 0.1 ms less server CPU per request.
  `NAMIDB_HTTP_INLINE_READ_US=0` runs every read on its own thread.
- **Batched label checks read a tree level's pages concurrently.** A batch
  of label-membership checks (the label proof of an expansion's targets)
  read each level of the label tree in batches of 16 pages, one batch
  after another. On an object store each batch is a round trip, so a
  batch spanning a few hundred leaf pages paid a dozen or more dependent
  round trips (measured on an S3-compatible store with 20 ms per request:
  waves of exactly 16 page reads, about 28 ms apart). Up to eight batches
  of a level are now read at once (`NAMIDB_PAGED_PROBE_BATCHES`, `1` reads
  them one after another as before); the pages read, their cache entries
  and the answers are the same.
- **Local-file stores read cached pages on the calling thread.** Every
  range-cache miss on a `file://` store went to a separate I/O thread and
  back: two thread wake-ups per read. With every CPU busy each wake-up
  waited for a time slice, and at 16 concurrent statements those I/O
  threads spent more time waiting to run than the reads took (about 140 s
  of run-queue wait in a 92 s run). On Linux a ranged read whose file and
  pages are already in the page cache is now served where it is asked
  (`openat2` with `RESOLVE_CACHED`, `preadv2` with `RWF_NOWAIT`, neither of
  which waits for the disk); any read that would block, or a kernel, file
  system or seccomp filter without those calls, goes to the I/O threads as
  before. The bytes, metadata and ETags are the same either way.
  `namidb_local_file_reads_total{path}` counts both;
  `NAMIDB_LOCAL_PAGE_CACHE_READS=0` sends every read to the I/O threads.
- **Less bookkeeping per row.** The working-memory accounting estimated
  every row several times: the operator's growth meter sized each row as it
  pushed it, the operator boundary walked the finished rows again (every
  node's labels and properties included), and a variable-length expansion
  sized the rows of each window twice. On the multi-hop reads that carry
  several nodes per row that was 15 to 20% of the CPU. Now:
  - The expansions (single hop and level by level), the projections and the
    streamed aggregates hand the count their meter made to the operator
    boundary, which charges it instead of estimating the rows again; an
    expansion window keeps the count it made of each row as it built it;
    a projection that consumes its input sizes that input a stride at a
    time, so a node shared by many rows is sized once per stride.
  - A streamed pipeline projects each row in place, without a copy of the
    row, a one-row vector and a meter per row.
  - A streamed aggregate finds the group of each row without allocating
    its fingerprint and key values again; only a new group builds them.

  Every estimate, check and refusal is the same number at the same point:
  the query memory limit and the row cap refuse exactly what they refused
  (checked at one byte under and at the peak of each statement of a test
  set, with the accounting on and off), and debug builds assert at every
  boundary that the count handed over equals the estimate it replaces.
  Answers are unchanged (the previous build, this one and another graph
  database on 2,000 generated queries with writes, and the social-network
  read set at two sizes). On that read set, with one connection and the
  server on four cores, friend recommendations take 11 to 12% less time,
  the experts among friends of friends 9 to 14% less, friends' employers
  in a country 6 to 17% less and recent likes of a person's messages 10 to
  12% less, and single-hop aggregates over some 3 million messages 3 to 7%
  less; the other reads are unchanged, and 16 connections running the
  whole read set on the larger graph completed about 10% more statements
  per second. `NAMIDB_METER_CARRY=0` estimates every row again as before.
- **Rows are cheaper to copy and to account for.** A row's variables were a
  map from name to value: each copy of a row (every row an expansion
  produces is one) allocated the map's tree nodes and a copy of every
  variable name. They are now a small vector sorted by name, and names are
  shared (interned for the life of the process, up to 4 MiB of names, then
  reference-counted). Iteration order, equality and debug output are those
  of the map, so results and `DISTINCT` order are unchanged. The
  working-memory accounting also walked every row, and every property of
  every node in it, at each operator boundary. A node value now remembers
  its estimate once computed (a copy starts without one; the few places that
  change a node in place drop it), and a row keeps the estimate of its
  variables current as variables are added and removed (a copy of a row is
  charged what it owns, without spare capacity). The estimates still model
  the map, so every budget sees the same numbers as before, plus 8 bytes per
  row slot of a row vector and per node value (a row is 32 bytes instead of
  24, a node value carries its estimate); debug builds
  check every remembered size against a fresh walk. Answers are unchanged
  (byte-identical on the social-network read set at two sizes, and against
  the previous build and another graph database on 2,000 generated queries
  with writes). On that read set, with the server on four cores, the share
  of friend recommendations' time spent in the accounting fell from about
  24% to about 3%. On the larger graph with one connection, the tags that
  co-occur on friends' posts take 34% less time, new topics among friends'
  posts 21% less, friend recommendations 20% less and the experts among
  friends 14% less, and 16 connections completed about 38% more statements
  per second; on the smaller graph the multi-hop reads take 4 to 17% less
  time and 16 connections are unchanged. The row
  representation has no switch; `NAMIDB_ROW_HEAP_MEMO=0` sizes every row
  and node from scratch at every boundary, as before.
- **Node values keep their properties in one sorted vector with interned
  keys.** A node value bound into a row carried its properties as a map from
  name to value: one allocated string per property key plus the map's tree
  nodes, built for every node a statement reads and freed with the row,
  although the keys are the same few names for every node of a statement.
  On the social-network read set, building and dropping those maps took 11
  to 25% of the server's time in the reads that bind many nodes (the latest
  messages of friends and friends of friends, job referrals, recent
  likers). The
  properties are now one vector of entries sorted by name, built straight
  from the stored record with only the properties the statement reads, and
  each key is a name from a process-wide interner (at most 65,536 names of
  at most 256 bytes, 4 MiB in all; a name past those bounds keeps its own
  string), so a key costs no allocation. Iteration, equality, `keys()`,
  `properties()` and the key order of HTTP, Bolt, Python and MCP results are
  those of the map, and answers are unchanged (byte-identical on the
  social-network read set at two sizes and in the generated differentials
  against the previous build and another graph database). The working-memory
  accounting weighs the new layout (the entry vector by capacity, each value,
  and only the keys that own their string), so a node's estimate is smaller,
  as the node is. On the smaller graph, with this build and the previous
  one sharing four cores and requests interleaved between them, server CPU
  per statement fell by 17% for the latest messages of friends and friends
  of friends, 11 to 15% for the recent messages of friends, 4 to 6% for
  friend recommendations and job referrals and 2 to 3% for new groups and
  recent likers; 16 connections running the whole read mix on both at once
  completed 6 to 8% more statements per second, peak resident memory was
  11% lower, and the short reads stayed within 3% either way (they spend
  under 1% of their time on node values). On the larger graph the gains for
  new groups, friend recommendations and job referrals were of the same
  order, within the spread of a much noisier run. The representation has no
  switch; `NAMIDB_PROPERTY_KEY_INTERNING=0` keeps every key as its own
  string (same answers).
- **The first row of each group in a sort order is kept without the sort.**
  `WITH ... ORDER BY k WITH g, head(collect(x))` (the latest or earliest `x`
  of each group) sorted every input row and built a list of every `x` per
  group, only to keep its first element. The planner now folds the sort into
  the grouping: each group keeps the `x` of the row whose sort keys come
  first, and the rows stream through without being held or sorted. It applies
  when the sort has no SKIP or LIMIT, every collected list is read only
  through `head()` (or `[0]`), any other aggregate beside it is a
  `count`, and a `WHERE` between the sort and the grouping is only allowed
  when no sort key can fail (variables, literals, parameters and property
  reads): the sort evaluated its keys on the rows that `WHERE` drops too.
  Answers do
  not change: ties keep the earliest row, as the stable sort did, nulls are
  skipped as `collect()` skips them, and the sort keys (and any argument that
  can fail) are still evaluated for every row, so the same errors are raised.
  `EXPLAIN` shows the aggregate as `firstBy(x, [keys])`;
  `NAMIDB_FIRST_BY_AGGREGATE=0` keeps the sort.
- **A path read only through `length()` walks the adjacency.** A path
  binding (`p = (a)-[:R*1..3]-(b)`, `shortestPath(...)`) made every hop read
  its relationships with their properties, because the path value owns them
  and `RETURN p` shows them. When the statement reads the path only as
  `length(p)` (for example `min(length(p))` over shortest paths), the hops
  now read the topology alone, through the in-memory adjacency where it
  exists, like a hop without a path. A test of whether the path matched
  (`p IS NULL`, `p IS NOT NULL`, as in `CASE p IS NULL WHEN true THEN -1
  ELSE length(p) END`) counts as such a read too. The paths found, their
  lengths and the rows are the same. Any other use of the path (returning
  it, `nodes()`, `relationships()`, `size()`, collecting it) keeps the full
  read; `NAMIDB_LENGTH_ONLY_PATHS=0` turns this off.
- **A cached plan is analysed once.** Every execution analysed its plan
  again (which bindings are read, which properties each node needs, which
  bindings each operator carries), about 4% of the CPU of a short read. The
  server now keeps that analysis with the cached plan and reuses it while the
  plan is the same (same operators, equal contents).
  `NAMIDB_ROUTING_CACHE=0` analyses every execution, as before.
- **A label scan tests a parameter comparison before it builds a node.**
  `MATCH (p:Person) WHERE p.firstName = $name` built every node of the
  label, each with all its properties, and only then filtered: the plan can
  hand a scan comparisons with literals, but a parameter's value is known
  only when the statement runs. The filter now hands the scan directly below
  it its simple conjuncts on the scanned node's properties (`=`, `<`, `<=`,
  `>`, `>=`, `IN`, `IS [NOT] NULL` against a parameter or a literal; a
  parameter that is null, a date, a map or anything but a number, string,
  boolean or list of them is left to the filter), bound to their values. The
  scan reads only those properties first (key columns, with their block
  minimum and maximum, or the decoded property pages), and builds nodes only
  for the rows that pass; unflushed writes, deletes and relabels apply as
  before, and the filter still runs above the scan, which still counts as its
  own operator for the row cap, memory and profiles. A filtered scan of a
  label whose id array is in memory takes its ids from the array instead of
  the label sidecar pages. Handed comparisons are not recorded as candidates
  for automatic indexes. Answers are unchanged (a randomized differential of
  scans with and without the comparisons over stores mixing SSTs with and
  without key columns, type changes, nulls, NaN, absent properties,
  relabels, deletes, compaction and unflushed writes; a statement-level
  differential over every parameter type; byte-identical answers on an
  interactive read workload). On a generated social graph, with one
  connection on four cores, finding people by first name among friends up
  to three hops away takes about 3 ms instead of 7 to 8 ms at 0.33 million
  nodes and 12 ms instead of 32 ms at 3.2 million nodes, and 16 connections
  running it complete about 2.5 times as many statements.
  `NAMIDB_SCAN_PREDICATE_FIRST=0` restores the previous scan.
- **Index probes answer from decoded index pages.** A point probe of a
  paged index sidecar (unique keys and equality indexes) read its header
  and every page on the search path through the range cache, checked each
  page's checksum and parsed every entry into owned keys and values, only to
  search for one key. Pages, headers and
  small values a probe has checked are now kept decoded, per immutable
  object, in a cache sized at a sixteenth of the range-page tier and taken
  out of it; it counts in the shared cache usage and the memory guard's
  reclaim releases it. A warm probe then reads nothing, and a missing page
  is read and checked exactly as before. Answers, posting truncation and the
  probe statistics' entry counts are unchanged (a differential against the
  paged probe over several SSTs with deletes and over unique and equality
  sidecars). On a generated social graph of 0.33 million nodes, the short
  reads of a person or a message by id execute 25 to 45% fewer instructions
  per statement, and the reads that also walk a few relationships about 5%
  fewer. `NAMIDB_INDEX_PAGE_CACHE=0` reads every probe through the range
  reads again.
- **A streamed top-k prunes every chunk of its last hop.** A top-k over
  a chain of hops whose sort keys read the last hop's endpoint (`MATCH
  (a)-[:KNOWS]-(f)<-[:HAS_CREATOR]-(m) WHERE m.date < $d RETURN ... ORDER
  BY m.date DESC LIMIT 20`) hands the endpoint read a running cut: an
  endpoint whose keys cannot enter the full heap is refused on its typed
  cells, before a value is built. The hop resolved the endpoints of all its
  input rows before the first row reached the heap, so the cut was still
  empty while every endpoint was read and bound. The rows now enter that hop
  in chunks that double from 4 to 1,024 input rows: the heap fills on the
  first chunk, and every later chunk is read under the cut the earlier ones
  set. The rows and their order, ties included, are those of one call (each
  input row's rows are emitted together, in input order). On a generated
  social graph of 0.33 million nodes, with one connection, the recent
  messages of friends and friends of friends bind about 27,000 messages
  instead of 117,000 and take 55 to 65 ms instead of 155 to 180 ms (560 to
  580 ms instead of 700 to 800 ms at 3.2 million nodes), and those of
  direct friends 4.4 to 5 ms instead of 7.6 to 9 ms (16 to 20 ms instead of
  28 to 34 ms).
  `NAMIDB_LATE_EXPAND_TOPN=0` sends every input row through the hop at once.
- **A top-k ranks the rows before a trailing hop it does not sort by.**
  `MATCH ...(c:Comment)-[:HAS_CREATOR]->(p:Person) RETURN ... ORDER BY
  c.creationDate DESC, c.id LIMIT 20` expanded every comment to its creator
  and then kept 20 rows. When the sort keys read only bindings made before
  a trailing single hop (no path, no shortest path, no re-bound variable,
  nothing between the hop and the top-k) and cannot raise an error
  (variables, literals, parameters and property reads), the input rows are
  ranked first (a top-k of the input, itself served by the streamed and
  late-binding routes) and expanded in that order until `SKIP + LIMIT` rows
  exist: every row of an input row has that row's keys, and its rows come
  together and in the hop's order, so nothing later can sort before them.
  When the ranked rows expand into too few rows, the input is ranked once
  more, as deep as their yield suggests; past that, the statement runs as
  before. Answers and tie
  order are unchanged (a randomized differential with ties, nulls, NaN,
  mixed key types, SKIP, LIMIT 0, hops giving no, one or several rows,
  OPTIONAL hops, unflushed updates and deletes). `EXPLAIN` adds `# route:
  TopN below Expand → ranks the rows before the hop to <alias> first`. On a
  generated social graph of 0.33 million nodes, the most recent replies to
  a person's messages expand 20 replies instead of about 2,100 and take
  about 4.5 ms instead of 8.4 ms with one connection.
  `NAMIDB_TOPN_BELOW_EXPAND=0` expands every input row.
- **Unique-key lookups on a cold or small cache read their postings by the
  page.** A lookup through a unique or equality index reads the key's leaf,
  then its posting (16 bytes for a unique key) from the index's value
  region. Each posting was read and cached as a block of its own, so every
  first lookup of a key paid one more dependent object-store GET, and the
  leaf warm-up charged each posting about 270 bytes of its budget. 3.6.1 had
  the same reads, but its larger range-page share let the warm-up prime
  every posting; the 3.7 split of `NAMIDB_CACHE_MAX_BYTES` (node views,
  adjacency and projected reads have their own shares) leaves the range
  pages less (0.5 GiB of a 3 GiB maximum in the measured deployment, against
  1.7 GiB on 3.6.1), and the postings no longer fit. Point reads that keep
  meeting new keys were then slower than on 3.6.1: graph point and one-hop
  reads at 64 connections against an S3-compatible store in a 3-CPU, 8 GiB
  container ran 23 to 32% slower. Postings of up to 1 KiB that
  a point probe reads now come from the aligned 4 KiB value page that holds
  them, cached as one entry, which a few hundred neighbouring keys share;
  the leaf warm-up primes those same pages, charged once per page, so a
  unique index's postings cost it about 16 bytes per key instead of about
  270. Answers are unchanged; records, longer postings and wide batches read
  as before. In that deployment, after a restart, the reads now issue
  0.84 to 1.0 object-store GETs per statement, against 1.9 to 2.1 before
  and 1.1 to 1.25 on 3.6.1; the median of three alternated runs on a
  shared host went from 448 to 812 statements/s at 64 connections and from
  466 to 1,120 at 22 (3.6.1: 743 and 902).
  `NAMIDB_INDEX_VALUE_PAGES=0` reads and warms every posting as its own
  block again.
- **Full-text search keeps decoded posting and dictionary blocks.** A
  `search.bm25` statement (and the sparse leg of `search.hybrid`) read every
  posting block of its terms through the range cache, checked its checksum,
  decompressed it and parsed it posting by posting, and the dictionary
  blocks that locate the terms the same way, on every statement. The common
  words of a query have long lists that the scorer reads in full or nearly
  so, which made decompression and parsing most of a warm search's CPU
  time. Posting blocks (without positions) and dictionary blocks are now
  kept decoded per immutable index segment, in a cache sized at an eighth of
  the range-page tier and taken out of it; it counts in the shared cache
  usage and the memory guard's reclaim releases it. A hit must carry the
  raw checksum its block reference names. Rankings are unchanged (the same
  top-10 and top-100 ids and bit-identical scores on 200 queries). On a
  passage-retrieval corpus of 20,000 passages with a server on three cores,
  searches went from about 240 to about 640 statements per second at one
  connection and from about 640 to about 1,720 at 16.
  `NAMIDB_TEXT_BLOCK_CACHE=0` decodes every block on every read again.
- **Full-text scoring does less work per candidate.** The MaxScore scorer
  of `search.bm25` recomputed each queued document's upper bound twice more
  while completing it, looked each of its remaining terms up in an ordered
  map and binary-searched that term's block for it, cloned and re-sorted
  its term frequencies to score it, and checked each document's bound only
  after reading its remaining terms. A queued document now keeps the bound
  it was queued with (the same value: its remaining terms stay
  non-essential), a document the risen threshold rules out is skipped
  before any read, each remaining term's block is walked forward once for
  the documents of a round, frequencies live in one list per queue, and the
  score sums the same frequencies in the same term order, so rankings and
  scores are bit-identical. With the decoded-block cache, on the corpus
  above, searches use about 0.93 instead of 1.2 ms of CPU each at 16
  connections and about 2,200 instead of 1,300 complete per second there.
- **Vector search over a fresh delta re-scores from resident rows.** A
  vector index's newest rows sit in unclustered delta segments until they
  are folded into its clustered base (at 32Ki rows, or after a minute
  without writes). A query bounds each delta row from a resident int8 code
  and re-scores exactly only the rows that can reach the top-k, but it read
  them from their 256-row pages, and the few hundred such rows of a typical
  query fall on nearly every page: every query decompressed and decoded
  about the whole delta. A delta whose decoded rows fit a new process-wide
  budget (`NAMIDB_VECTOR_DELTA_EXACT_CACHE_BYTES`, default 128 MiB, outside
  `NAMIDB_CACHE_MAX_BYTES` like the codes' 64 MiB, emptied with them under
  memory pressure; rows in use are never evicted to admit others) now keeps
  them next to its codes, built by the first query's exact scan, and its
  candidates are re-scored from them with the same score and tie order,
  reading no page. Hits and scores are unchanged. On 20,000 freshly loaded
  768-dimension rows (3 CPUs), a `k = 10` search went from about 130 ms to
  about 17 ms; `NAMIDB_VECTOR_DELTA_EXACT_CACHE_BYTES=0` re-scores from the
  pages again.
- **A clustered vector base prepares each probed page in fewer passes.** A
  base codes its rows against their page's center, so a query rotates its
  residual and builds a 1-bit lookup table on every page it probes: about
  40% of a search's CPU at the 128-page probe floor. The table is now
  filled from fixed operands instead of a data-dependent index, the first
  two transform stages run together, and each rotation round's scale rides
  on the next round's signed gather. Every value is the same floating-point
  operation on the same operands, so the tables, the rotation and every
  answer are bitwise unchanged (tests compare them bit for bit with the
  previous code). On 20,000 768-dimension rows the server spends about
  18% less CPU per `k = 10` search (5.0 to 4.1 ms).
- **`NAMIDB_VECTOR_MIN_NPROBE` sets the clustered-base page floor.** Every
  probe reads at least 128 leaf pages (64 without RaBitQ codes), which sits
  above `ef / 4` for every `ef` up to 512: on a small or mid-sized base an
  ordinary search is close to exhaustive, and `ef` cannot lower its cost
  or its recall. The setting replaces the floor, so `ef` trades recall for
  work below it. Unset (the default) nothing changes. On 20,000
  768-dimension rows at `ef = 64`, a floor of 16 pages gives recall@10
  0.948 for 1.9 ms of CPU per search, 32 pages 0.989 for 2.4 ms, against
  0.9995 for 4.2 ms at the default floor.
### Fixed

Query correctness. A differential pass of about 400 queries against a
reference openCypher engine (expressions with nulls, mixed numeric types,
lists, maps and NaN; predicates on indexed and unindexed properties; pattern
predicates, subqueries, comprehensions and aggregates) found the wrong
answers below. All of them are also in 3.6.1. The remaining differences are
the order of `collect()` without `ORDER BY` (unspecified) and the items listed
under **Known differences**.

- **Chained comparisons.** `1 <= 2 < 3` returned null and `a < b < c` in a
  `WHERE` matched nothing (the interactive query IC4 of the LDBC benchmark
  compared a date this way). A chain of comparisons now means the
  conjunction of its neighbouring pairs, `a < b AND b < c`, for every mix of
  `=`, `<>`, `<`, `<=`, `>`, `>=`, with the usual null logic, wherever an
  expression may appear (`WHERE`, `RETURN`, `CASE`, comprehensions,
  quantifiers). Each operand is evaluated once: a middle operand that can
  differ between evaluations (`rand()`, the current time, a subquery or
  pattern expression) is bound once and compared on both sides. A chain over
  an indexed property is a range and takes the index route like the
  written-out conjunction.
- **Operator precedence.** `IN`, `IS [NOT] NULL`, `STARTS WITH`,
  `ENDS WITH`, `CONTAINS` and `=~` bind tighter than the comparisons
  (`1 = 1 IN [true]` is `1 = (1 IN [true])`, false); unary minus binds tighter
  than `^` (`-2^2` is `4.0`) and `^` is left-associative (`2^3^2` is `64.0`);
  unary `+` is accepted. `-9223372036854775808` is a valid integer literal.
- **A pattern predicate whose two ends are bound outside it**
  (`WHERE NOT (f)-[:KNOWS]-(person)`, as in IC10) failed with HTTP 500
  `Expand back-reference target ... is not a Node`: the correlated subplan
  carried only the first node. It now carries every outer variable the
  pattern or the `EXISTS { … WHERE … }` block reads; a variable read only in
  the block's `WHERE` used to be silently null there.
- **Arithmetic.** `%` is the truncated remainder (`-7 % 3` is `-1`).
  Integer overflow in `+`, `-`, `*`, unary minus, `/` and `abs()` is an
  error instead of a wrapped value. An integer `%` or `/` by zero is an error;
  `1 % 0` and `-9223372036854775808 % -1` used to abort the server process.
  A float divided by integer zero is `±Infinity` or `NaN` like float zero.
- **Equality and ordering.** Lists and maps compare element by element
  with null logic (`[1, null] = [1, null]` is null, `[1, 2] = [2, null]` is
  false); an integer and a float compare exactly (`9007199254740993 =
  9007199254740992.0` is false); `NaN` compared with a number is false;
  lists compare lexicographically with `<`, `min()` and `max()`. `ORDER BY`
  over mixed types follows the openCypher global order (maps, nodes,
  relationships, lists, paths, temporals, strings, booleans, numbers, null),
  with `NaN` above every other number.
- **Smaller value fixes.** `null IN []` is false; `single()` with a null
  element is null when it cannot decide; `range()` with a null bound and a
  list slice with a null bound are null; `round(x)` of a negative half
  rounds up (`round(-2.5)` is `-2.0`); `toInteger('4.7')` is `4`;
  `toString()` of a float always shows a fraction or an exponent (`1.0`,
  `1.0E20`, `NaN`, `Infinity`), as does a float concatenated to a string.
- **NaN and Infinity in HTTP results.** A float `NaN`, `Infinity` or
  `-Infinity` (`0.0/0`, `1.0/0`, `log(0)`, `sqrt(-1)`, `1e308 * 10`) came
  back as `null` in HTTP JSON responses, indistinguishable from a missing
  value. JSON numbers cannot hold them, so they are now the strings `"NaN"`,
  `"Infinity"` and `"-Infinity"` (the spelling the reference engine's HTTP
  API uses), wherever a float appears: columns, lists, maps, properties and
  vectors, on `/v0/cypher`, its streaming form and the MCP tools. Bolt
  returns the float, as before. A client that reads such a column as a
  float maps the three strings back; `NAMIDB_JSON_NONFINITE_NULL=1`
  restores the null.
- **Ordering comparison of maps.** `{a:1} < {a:2}` was null. Maps now
  compare as in the reference engine: the map with fewer keys first, then
  the sorted key lists, then the values in key order, the first pair that is
  not equal deciding (null when that pair is null or of incomparable types).
  `ORDER BY`, `min()` and `max()` order maps the same way; they compared key
  and value pair by pair, so `{a:1, b:1}` sorted before `{a:2}`. A `NaN`
  against a number inside a list or a map makes the comparison null
  (`[0.0/0] < [1]` was false); at the top level `0.0/0 < 1` stays false.
  `NAMIDB_MAP_ORDER_LEGACY=1` restores the 3.6 rules.
- **`normalize()` and `valueType()`.** `normalize(s)` and
  `normalize(s, NFD | NFKC | NFKD)` return the Unicode normal form (NFC by
  default; a non-string is an error). `valueType(x)` returns the type name
  the reference engine returns (`INTEGER NOT NULL`, `NULL`,
  `LIST<STRING | INTEGER> NOT NULL`, `LIST<NOTHING> NOT NULL`, ...), with the
  members of a list's element type ordered and merged the same way.
- **A write that unwinds a long list stops at its timeout.** The write path
  expanded every element of an `UNWIND` into a row before it checked the
  statement's deadline. On a host fast enough to build the list itself
  within the limit (`UNWIND range(1, 50000000) AS i CREATE (:Doc {i: i})`
  with a 1.5 s write timeout, over Bolt or HTTP) the statement ran on for 19
  to 92 s and grew to 27 GB before it answered the timeout. The expansion
  now checks the deadline as it goes and answers within the limit. A server
  test that failed on a 96-core build host found this.
- **New functions.** `startNode`, `endNode`, `lower`, `upper`,
  `char_length`, `character_length`, `isEmpty`, `btrim`, `toStringList`,
  `toIntegerList`, `toFloatList`, `toBooleanList`. `startNode(r)` and
  `endNode(r)` read the node from the graph (a relationship value holds its
  endpoints' ids); in a `MATCH ... WHERE` whose relationship is bound before
  the `MATCH` (IC14), the node is read once per input row.
- **Pattern forms that were refused.** `exists((a)-->(b))`, `EXISTS { … }`,
  pattern predicates and pattern comprehensions are accepted in any
  expression position: in `RETURN` and `WITH` items (`not((a)-[:KNOWS]-(b))
  AS isNew`, as in IC7), inside `CASE`, list comprehensions and quantifiers
  (`[p IN posts WHERE (p)-[:HAS_TAG]->()<-[:HAS_INTEREST]-(person)]`, as in
  IC10), and nested in one another (IC14). An aggregate inside a list or
  comprehension (`[x IN collect(n.v) WHERE x > 0]`, `{c: count(*)}`) is
  extracted like any other aggregate.
- **Pattern forms that start at a new node.** A pattern predicate,
  `exists()`, `EXISTS { MATCH … }` or pattern comprehension whose first node
  is new and which names a variable bound outside it further on
  (`exists((:A)-->(b))`, `[(m)-->(b) | m.id]`), or whose `WHERE` or
  projection reads one (`[(c)-->(x) WHERE x.k = b.k | x.id]`,
  `EXISTS { MATCH (m)-->() WHERE m.id = b.id }`), failed with an internal
  error (`Expand back-reference target ... is not a Node`, `binding ... not
  bound`). Such a subplan now starts from the outer row, crossed with the
  scan of its first node.
- **Comprehension items whose body reads the graph.** A pattern
  comprehension that is a whole `RETURN` or `WITH` item and whose `WHERE`
  or projection itself holds a pattern predicate, `EXISTS`, `COUNT { }`, a
  nested comprehension or `startNode()` / `endNode()` was refused (`not
  supported in this position`). It is now planned as the same comprehension
  nested in an expression already was.
- **shortestPath without an upper bound.** `shortestPath((a)-[*]-(b))`,
  `-[*1..]-` and `allShortestPaths((a)-[*0..]-(b))` (IC13, IC14) used to be
  refused. A lower bound of 0 or 1 now searches breadth-first until the
  target is reached or the reachable graph is exhausted, each node expanded
  once, under the query's deadline and memory limit (the bidirectional
  search now checks both); a lower bound of 2 or more keeps the 64-hop cap
  of open variable-length patterns. The endpoints may be declared inline
  (`shortestPath((a:Person {id: 1})-[*]-(b:Person {id: 2}))`) or be new
  variables: they are matched first, and the answer is one shortest path per
  pair of endpoints (an endpoint that was not bound before used to be
  refused).
- **shortestPath to several targets, and allShortestPaths.** With the path
  bound (`p = shortestPath(...)`), the breadth-first search from one start
  node to two or more targets, and every `allShortestPaths`, read the node
  record of every node it reached, one storage read at a time, to build
  trails it mostly discarded: IC1 (one person to the 20 persons of a first
  name, at most 3 hops) timed out at 30 s on a graph of 330,000 nodes, and
  IC14 with it. The search now keeps node ids and reads the nodes of the
  paths it returns only.
- **shortestPath to several targets over a deleted node.** The search from
  one start node to two or more targets could step through a node deleted
  without its relationships (left by older data or the embedded
  `tombstone_node` API), and return a path through it with a null node.
  Like the single-pair search, it now checks the nodes of the paths it
  returns and searches again without the deleted ones.
- **A pattern that starts at a new unlabelled node and reaches a bound
  one** (the `OPTIONAL MATCH
  (friend)<-[:HAS_CREATOR]-(post)<-[:CONTAINER_OF]-(forum)` of IC5, with
  `forum` bound) scanned every node of the graph for each outer row, and was
  refused with `query_memory_limit` on small graphs. The pattern now starts
  at the first bound node and walks back to the head with each hop
  inverted. The matches are the same; rows without `ORDER BY` can come in
  another order. A labelled head (left to the statistics-based choice of
  3.6, which covers one hop), a head with inline properties or a `WHERE`
  pin on its id, a named path, a shortest path and a variable-length hop on
  the inverted side keep the written order.
- **An `OR` of equalities anchors.** `WHERE (a.id = x AND b.id = y) OR
  (a.id = y AND b.id = x)` keeps only rows whose `a.id` is `x` or `y`, but no
  conjunct said so: the pattern was enumerated in full and filtered at the
  end (each weight comprehension of IC14 read every comment reply in the
  graph and did not finish in 30 s). For a property of a variable the
  `MATCH` introduces that every disjunct of a top-level `OR` pins with an
  equality, the `MATCH` now adds the implied `a.id IN [x, y]`, which an index
  lookup anchors on; on that comprehension it took 0.46 s. The `OR` stays and
  the rows are the same. The values must be literals, parameters, variables,
  property reads, `id()`, `elementId()`, `startNode()` or `endNode()`.

- **shortestPath and allShortestPaths with a lower bound of 2 or more.**
  The search for `-[*2..6]-` keeps a few walks per node and length (it needs
  walks longer than the shortest), and kept one: a relationship already on
  that walk could block it where another walk was free, and the search
  returned a longer path than the shortest, or none (85 of 7,328 searches on
  small generated graphs, adjacent endpoints among them). The search now
  proves that no dropped walk could have gone further than a kept one, and
  otherwise repeats itself keeping 8, then 64 walks per node and length,
  then every walk, under the query's deadline and memory limit. On graphs
  with cycles, parallel relationships, self-loops and adjacent or equal
  endpoints, every answer equals an exhaustive search's. `allShortestPaths`
  with such a bound finds each target's shortest length that way first and
  then enumerates the paths of that length only, so a target it cannot reach
  no longer runs into the query timeout when the pattern has no upper bound;
  a search also ends once a level reaches no new node and no target was
  reached. `NAMIDB_SHORTEST_EXACT_LOWER_BOUND=0` restores the 3.6 search.
- **A stored NaN matched comparisons folded into a scan.** `WHERE p.x =
  1.0`, `<= 1.0` and `>= 1.0` returned nodes whose `x` is NaN when the
  comparison ran inside the scan, and not when it ran as a filter (as in a
  chain walked from a bound node), so the answer depended on the plan.
  openCypher compares NaN with nothing; both plans now give that answer.
  Cypher stores a NaN result as null, so only values written through the
  storage API or Python were affected.
- **MERGE rows counted against the query's memory budget.** A `MERGE` that
  matches several existing patterns per input row multiplied its rows
  without counting them: `UNWIND range(1, 6000) AS i MERGE (n:N) RETURN
  count(*)` over 2,000 `N` nodes grew to 3.6 GB under a 256 MiB budget and
  stopped only at the write timeout. Its rows, and a writing `CALL`
  subquery's, are now counted as they accumulate, as `UNWIND`'s are. Every
  other write-path row generator (`UNWIND`, `FOREACH`, the write cross
  product, `SET`, `REMOVE` and `DELETE` over a large match) was checked to
  stop at the deadline and under the budget, and each has a test.
- **Read replicas refused current reads as `replica_stale` under a read
  flood.** A replica read planned against the snapshot published when it
  arrived and then waited for a read slot. While the primary kept
  committing, that snapshot aged during the wait, and once the wait passed
  `NAMIDB_REPLICA_MAX_STALENESS` (5 s) the answer-time check refused the
  read, although the replica had confirmed the head within the bound the
  whole time. The answers were truly that old, so the cause was the read
  queue, not the head check: during the flood `/v0/health` showed the head
  confirmed within 1.3 to 3.4 s, under the bound. In a mixed load (reads at
  4,096 connections to a 3-CPU replica, 100 writes per second to the
  primary), every read in four runs was refused, nearly all as
  `replica_stale` (4,962 to 6,007 a run) and none served.
  - A replica read now moves to the snapshot published when it gets its
    read slot, planned again against it, and is judged by that snapshot's
    age. This covers HTTP and Bolt auto-commit reads; an explicit
    transaction keeps the snapshot of its `BEGIN`. In the same load the
    reads were then served, 130 to 780 statements per second on a shared
    machine, with no `replica_stale`. The only refusals left were
    `overloaded` (0 to 421 a run). At 1,024 connections throughput was
    unchanged.
    `NAMIDB_REPLICA_PIN_AFTER_ADMISSION=0` restores the 3.6 behaviour. The
    new metric is `namidb_replica_reads_repinned_total`.
  - A replica read that the read admission turned away (no slot or no
    memory headroom within its window) still answers `replica_stale` when
    the head is past the bound, so a gateway falls back to the primary
    instead of retrying a replica that cannot vouch for its data; while the
    head is within the bound it answers `overloaded` or `memory_pressure`,
    as in 3.6.
  - A replica's follower (head checks, the reads that apply a new version,
    leases) takes one of `NAMIDB_STORE_FOLLOWER_READS` (4) follower-only
    object-store read permits when statement reads hold every shared one.
    Before, it queued behind them. In three alternated pairs at 4,096
    connections, with 8 read permits and small caches, the head's largest
    age fell from 1.9 to 7.2 s to 0.7 to 2.6 s, and its median from 0.9 to
    1.4 s to 0.2 to 0.4 s. In the run where it reached 7.2 s, the replica
    had refused 894 reads as `replica_stale`; with the lane, none. The new
    metric is `namidb_store_follower_lane_reads_total`.

  The staleness guarantee is unchanged: an answer whose snapshot is older
  than the bound is still refused, and so is a read that cannot confirm the
  head within its refresh budget.

- **`/v0/version` named a build constant as if it were the namespace's
  storage format.** Its `storage_format` field was always 2 (the format this
  build stamps a namespace that uses no feature format), so a namespace
  already stamped 4 by its first node SST with key columns still read as 2.
  The response now carries the namespace's own stamp as
  `namespace_storage_format` (`version`, `min_reader_version`,
  `min_writer_version` and `written_by` from its latest published manifest;
  omitted on the multi-tenant server). It also carries
  `build_newest_storage_format` (4, the newest format this build reads and
  writes), `build_writes_storage_format` (the format a node SST written now
  raises a namespace to: 4 with `NAMIDB_NODE_KEY_COLUMNS` on, 2 with it off)
  and `build_base_storage_format` (2). `storage_format` and
  `newest_storage_format` keep their values for older clients and are
  deprecated. `/v0/health` carries the namespace's stamp as
  `namespace_storage_format` too, on single-tenant and multi-tenant servers
  and on replicas (the stamp of the version the replica serves).
- **Equality lookups during writes kept about 1.6 KB per buffered node.**
  A statement that finds nodes by an indexed or unique property while rows
  are buffered (`MATCH (n:L {key: $k})`, `MERGE`, a `CREATE` checked against
  a unique constraint) builds a map from each value to the buffered nodes
  that hold it. A value held by one node, which is every value of a unique
  key, still got a 64-slot persistent set, about 1.6 KB, so the map over
  300,000 buffered nodes took about 500 MB. One node is now stored inline
  (16 bytes). `NAMIDB_CLAIMANT_INLINE=0` restores the set.
- **Concurrent writers each built their own copy of that map.**
  Statements that started on the same committed rows built it at the same
  moment, one copy each, so 16 connections writing batches held 16 copies.
  The map of a committed state is now built once; the other statements wait
  for it (each within its own deadline and cancel) and share it. `NAMIDB_CLAIMANT_BUILD_SINGLE_FLIGHT=0` restores one
  build per statement.
- **Under steady batched writes the map was rebuilt from every buffered
  row after each commit.** A commit that lands while the map is being built
  starts the next state without it, and with 16 connections writing
  batches that was every state: each one decoded every buffered row again,
  so throughput fell and memory rose as the buffer grew. A build now starts
  from the last map of the same label and property and applies only the
  rows that differ (the two states share every subtree no commit touched).
  The last map is kept per label and property and dropped at the next flush,
  and at a memory-pressure pass unless that pass keeps the maps (see below).
  `NAMIDB_CLAIMANT_CATCH_UP=0` restores the full build.
- **A herd of concurrent-write forks after the population-scan memo
  expired.** When a fork needs an index population scan over a label, the
  statements over that label go to the writer for a while (the memo,
  `NAMIDB_CONCURRENT_WRITES_SCAN_MEMO_SKIPS`, 64 statements), then a fork is
  tried again. Every statement queued at that moment forked at once: with
  64 Bolt sessions looping a one-row `CREATE` on a label with a unique key,
  right after 500-row `UNWIND` batches had filled the memtable, 64 forks
  started at the same moment, each doing lookup work that grows with the
  buffered rows, and the primary went from about 3 to 8 GB resident in two to fifteen seconds
  and was killed by its container limit (the same happened over HTTP, and
  to 16 batched writers; it is not specific to Bolt). Now an expired entry
  lets one probe fork through while the other statements keep going to the
  writer; the probe's answer settles the label (it forks again when the
  probe ran, and waits again when the probe still needed the scan), and
  without an answer one more probe may go after
  `NAMIDB_CONCURRENT_WRITES_SCAN_PROBE_MS` (default 1000). `0` restores the
  3.6 behaviour. `namidb_concurrent_write_scan_memo_probes_total` counts the
  probes.
- **Concurrent-write forks started at any memory level.** The check before
  a fork looked only at the query memory pool (64 MB reserved while the
  process was at 8 GB in the case above). A statement now runs on the
  writer, queued behind it, instead of forking while the process is at or
  above the reclaim threshold (90% of `NAMIDB_MEMORY_MAX_BYTES`); it is
  admitted and answered as before, and forks resume when memory comes back
  down. Counted in
  `namidb_concurrent_write_fallbacks_total{reason="memory"}`.
  `NAMIDB_CONCURRENT_WRITES_FORK_PRESSURE_GATE=0` restores the 3.6 check.
  An earlier 3.7.0 candidate also assumed that every fork in flight and the
  new one would each take the live memtable's bytes in lookups. With the
  lookup maps shared and charged (below) that guard held back 35 to 85% of
  64 one-row Bolt writers in the reproduction and avoided no kill, so it is
  now off by default (`NAMIDB_CONCURRENT_WRITES_FORK_MEMTABLE_SHARE=1`
  turns it on) and the fork ledger below takes its place.
- **Write-lookup map builds grew where no memory budget saw them.** The map
  from a property value to the buffered nodes that hold it (built for
  equality and unique-key lookups while rows are buffered) grows with the
  buffered rows, and its build was charged to nothing: the per-statement
  limit, the shared query pool and the process ceiling could not stop a
  build already under way, whichever statement (a concurrent-write fork or
  the writer) ran it. A build now charges each entry it adds to the
  statement's memory budget as it goes and runs the statement's cooperative
  checks every 1,024 rows, so the budget, the pool or the ceiling stops it
  mid-way: a fork then hands the statement to the writer, and a statement on
  the writer is refused with the retryable memory-pressure error instead of
  the process growing past its limit. The charge is released when the
  finished map goes to the shared cache. `namidb_claimant_build_stops_total`
  and `namidb_claimant_build_charged_bytes_total` count them.
  `NAMIDB_CLAIMANT_BUILD_CHARGE=0` builds unmetered (3.6).
- **Fork admission did not know what the forks already running would
  still take.** Every fork in flight now holds a reservation in a
  process-wide ledger from its start until it ends: the working set recent
  forks reached (their statement budgets' peak, which includes the staged
  rows, the read set, decoded rows and lookup-map builds they charge; at
  least 1 MiB). A fork starts only if resident memory plus every
  reservation in flight plus its own stays below the reclaim threshold;
  otherwise the statement runs on the writer. The estimate follows a larger
  peak at once and decays over about 16 smaller ones.
  `namidb_concurrent_write_fork_reserved_bytes` and
  `namidb_concurrent_write_fork_expected_bytes` show it, and
  `NAMIDB_CONCURRENT_WRITES_FORK_LEDGER=0` leaves the forks in flight out of
  the check.
- **Rows a flush released stayed resident under older forks, uncounted.**
  A fork reads the memtable as it was when the fork started. When a flush
  installs (or a flush under the writer lock ends), its rows leave the live
  memtable and `namidb_memtable_bytes`, but stay in memory until every fork
  that started before has finished. `namidb_flush_rows_in_flight_bytes` now
  counts them until then, together with the rows a flush under the writer
  lock holds while it runs (an off-lock flush is not counted between its
  cut and its install: its rows are still in the live memtable then). The
  memtable share above, when turned on, adds them to the live memtable;
  `NAMIDB_CONCURRENT_WRITES_FORK_FLUSH_ROWS=0` leaves them out.
- **A unique check on a large label loaded the whole label.** A `CREATE`,
  `MERGE` or `SET` of a unique key that the writer's unique index could not
  answer yet was seeded from the equality index on disk only while the writer
  had at most 512 staged rows and the batch had taken fewer than 64 such
  seeds; past either limit it read every node of the label into memory and
  kept one entry per node. With 16 connections writing batches into a label of
  four million nodes the staged rows were always past the limit, so the checks
  loaded the label again after each memory-pressure pass, and the process ran
  out of memory (concurrent writes refused that scan and waited for the
  writer). The unique map now records the key of every staged node of its
  label (one pass over the staged rows when it is created, then each staged
  write), so a seed checks only the stored candidates of the requested keys
  against their staged versions, one point read each, at any number of staged
  rows; and on a label that may hold more than `NAMIDB_UNIQUE_SCAN_MAX_ROWS`
  nodes (default 65,536, from the manifest) a check keeps seeding past the
  64-seed limit instead of loading the label. A label scan remains only for
  keys the disk index cannot answer (an SST written before numeric keys were
  indexed, a composite key without an index); it now reads only the key
  properties and keeps only their values, charged to the statement's memory
  budget while it runs, so a label too large for that budget stops the
  statement with a memory error instead of the process. A memory-pressure pass
  that clears the unique index while a check is seeding is now deferred until
  that check ends (a few point reads) instead of sending it to the label scan
  (the pass itself does not wait), and keeps
  the maps a label scan loaded, up to `NAMIDB_UNIQUE_KEEP_COMPLETE_MAX_BYTES`
  (an eighth of the cache limit by default), so the next check does not scan
  the label again. Uniqueness is as strict as before.
  `NAMIDB_UNIQUE_STAGED_TRACKING=0`, `NAMIDB_UNIQUE_SCAN_MAX_ROWS=0`,
  `NAMIDB_UNIQUE_SCAN_PROJECTION=0` and
  `NAMIDB_UNIQUE_KEEP_COMPLETE_MAX_BYTES=0` restore each part of the 3.6
  behaviour. New counters on `/v0/metrics`:
  `namidb_unique_population_scans_total`, `namidb_unique_tracking_maps_total`,
  `namidb_unique_large_label_seeds_total`,
  `namidb_unique_deferred_resets_total` and
  `namidb_unique_complete_maps_kept_total`.
- **Concurrent writes taken before the last commits rebuilt the write-lookup
  map in full.** A concurrent-write statement reads the buffered rows as they
  were when it started. When the map of buffered values its unique and
  equality checks use had already been built for a newer state, it could not
  start from that map and built its own from every buffered row, so statements
  starting together after a burst of commits could each decode every buffered
  row and hold their own copy of the map. It now starts from the newer map and
  applies the rows that differ between the two states backwards, which is
  exact in either direction. `NAMIDB_CLAIMANT_CATCH_UP_FROM_NEWER=0` builds
  such a map from every buffered row, as before.
- **A memory-pressure pass made every writing statement rebuild the
  write-lookup map.** The pass dropped the maps of buffered values that unique
  and equality checks read, although it changes no row, so every statement
  running at the time rebuilt one from every buffered row at once, an
  allocation burst at the moment memory was shortest. The pass now keeps them,
  and the last maps a build catches up from, while they total at most
  `NAMIDB_CLAIMANT_KEEP_UNDER_PRESSURE_MAX_BYTES` (an eighth of the cache limit
  by default); `0` drops them, as before. New
  counter `namidb_claimant_maps_kept_under_pressure_total` on `/v0/metrics`.
- **SIGTERM could leave the server running until SIGKILL.** A read still
  running when shutdown began could ask the object-range cache for a miss
  after the runtime had closed; the new fetch task was dropped while the
  cache held that shard's lock, and its drop waited on the same lock, so the
  process never exited (about one stop in ten when a client disconnected
  mid-query just before the signal). After the HTTP and Bolt drains the
  server now waits at most five seconds for the remaining tasks, logs a
  warning if it had to stop waiting, and exits; what was still running is
  abandoned as a crash would leave it. Also in 3.6.1.
- **SIGTERM waited for every open HTTP request.** Without TLS the HTTP
  drain had no bound, so a request still running at the signal (an admin
  compaction, backup or sweep, or a long read) kept the server up until it
  finished: more than 150 s in a test with an admin compaction in flight,
  where a supervisor's grace then ended it with SIGKILL. The drain now gives
  up after 10 s, as the TLS listener always has, logs a warning, and the
  server exits; an abandoned compaction or backup is left as a crash would
  leave it. Also in 3.6.1.
- **Batched concurrent writes in a small container.** After a burst of
  relationship writes (500-row statements matching both endpoints by key,
  16 connections) resident memory stayed about 1.3 GB above the caches in a
  2 GiB container, with an empty memtable and no statement running: the
  allocator kept what the statements had freed in the heaps of the many
  blocking threads they had run on, and the governor's reclaim collected only
  on its own thread. Resident memory sat past the reclaim threshold, so the
  node batches that followed went to the writer one at a time (14-22
  statements/s instead of about 60), statements were refused, and a third of
  the runs were killed by the kernel. Three changes:
  - From 80% of `NAMIDB_MEMORY_MAX_BYTES` until resident memory is back under
    75%, the allocator returns freed memory at once, and a statement that
    ends on a blocking thread (a concurrent-write fork, an isolated read)
    hands that thread's free pages back. New gauges
    `namidb_allocator_prompt_return` and
    `namidb_allocator_thread_returns_total`;
    `NAMIDB_ALLOCATOR_PRESSURE_RETURN=0` restores the 3.6 behaviour.
  - A write that finds no memory room for a fork releases the writer and
    waits for room once, at most `NAMIDB_CONCURRENT_WRITES_ROOM_WAIT`
    milliseconds (default 500, never past its deadline; a cancel answers at
    once), then forks or runs on the writer as before. Forks still start
    only when they fit. New counters
    `namidb_concurrent_write_room_waits_total` and
    `namidb_concurrent_write_room_waits_admitted_total`; `0` turns the wait
    off.
  - An unset `NAMIDB_CACHE_MAX_BYTES` is now 1 GiB or a quarter of the
    resolved `NAMIDB_MEMORY_MAX_BYTES`, whichever is smaller, so the caches
    and the statements' working memory (whose pool may reserve 75% of the
    ceiling) fit under the ceiling together. An explicit value is kept;
    `NAMIDB_CACHE_MAX_BYTES_FROM_CEILING=0` restores the fixed 1 GiB.

  Measured with the cache at 3/8 of the container and the ceiling at 90%:
  in a 2 GiB container no run was killed (0 of 6 without a
  unique key on the batched label, 0 of 6 with one; before: 2 of 6 and 0 of
  6), and the node batches after the relationship burst ran at a median 44
  statements/s without the key and 36 with it (before: 16 and 8, with
  refused and failed statements). At 3, 4 and 8 GiB no run was killed
  before or after, and the node batches after the burst were as fast or
  faster (medians 54/38 at 3 GiB, 81/65 at 4 GiB, 107/63 at 8 GiB). With
  no burst before them they run at about 120 statements/s at 2 and 3 GiB,
  before and after. A second, independent run of the same probe (eight
  probes at once on one host) killed no run of this build at 2, 3, 4 or
  8 GiB, with or without the unique key, including with the derived default
  cache maximum at 2 GiB; at 2 GiB, 40 relationship statements followed by
  600 node statements finished in 16 to 27 seconds. After a relationship
  burst the node batches that follow are slower than without one, at every
  container size, because the burst's flush and compaction work runs beside
  them. **2 GiB is the memory floor for this write load as measured**;
  smaller containers were not measured and are not supported for it.

- **A cold open no longer lists the retained WAL.** A writer claim picks its
  next WAL segment above every segment in the bucket. When the claimed
  manifest referenced none (a flushed namespace, the usual state of one that
  was idle) and neither did its six previous versions (each wake of an idle
  namespace adds a claim version, and maintenance commits add more), the
  claim listed the whole `wal/` family, which the restore point window keeps
  for days: one LIST page per thousand segments, over ten seconds on a
  namespace with a few hundred thousand of them, although nothing needed
  replay, and writes (and reads that wait for the claim) waited behind it.
  Segment keys are fixed-width hex, so key order is seq order: the claim
  now finds the highest segment with a few rounds of concurrent one-page
  LISTs that start after a seq (`start-after` on S3 and GCS), narrowing
  until one reaches the end of the listing. The cost grows with
  the logarithm of the seq instead of with the number of segments, and the
  answer is the one a full listing gives, so the next seq, recovery (which
  replays exactly the segments the manifest references, as before), orphan
  segments, retried creates and a fenced writer's collisions behave as
  before. A store that ignores the offset is detected and listed in full;
  Azure, local file and HTTP stores and S3 Express directory buckets, whose
  offset listing reads from the start, keep the full listing. A commit whose
  segment create collides with an orphan lists only above the collided seq.
  The open log gains
  `wal_list_route` (`floor`, `seek`, `seek_fallback`, `history`, `full`)
  and `wal_list_probes`. `NAMIDB_WAL_TAIL_SEEK=off` restores the 3.6 claim
  (older manifest versions, then the whole family).
- **A lagging advisory costs one round trip, not one per version.** The
  first load of an open reads the pointer after the advisory `current.json`
  instead of only probing it, and probes the one after it alongside; an
  advisory one version behind (a claim or flush whose advisory PUT was still
  owed when the process stopped) resolves in three round trips instead of
  five, and a longer lag probes sixteen pointers per round trip instead of
  one. An evicted namespace sends the advisory PUT it still owes.
  `NAMIDB_POINTER_RESOLVE_LOOKAHEAD=0` restores the 3.6 walk.

  Measured on a local S3-compatible store behind 25 ms of added latency per
  request, opening (deferred claim) a flushed namespace whose last eight
  versions are idle claims, with its advisory one version behind, three
  opens per size, before (both settings off, the 3.7.0 open path) and
  after, medians:

  | Retained segments | Open before | Open after | WAL listing before | WAL listing after | LIST requests before / after |
  |---|---|---|---|---|---|
  | 20,000 | 2.49 s | 0.53 s | 2.15 s | 0.28 s | 21 / 31 |
  | 100,000 | 10.05 s | 1.40 s | 9.72 s | 1.09 s | 101 / 63 |
  | 300,000 | 29.54 s | 0.78 s | 29.13 s | 0.54 s | 301 / 63 |

  Reads were served after 0.20 to 0.27 s before and 0.14 to 0.22 s after
  (the pointer resolve went from 135 to 171 ms to 72 to 135 ms); the claim
  is the same two PUTs. Every open replayed nothing and picked the seq a
  full listing picks.

### Known differences

- `toString()` of a list is not supported.
- `toStringList([null])` is `[null]`.
- An integer and a float compare exactly: `9007199254740993 =
  9007199254740992.0` is false. The reference engine answers true when both
  sides are literals (it folds them to floats first) and false through
  variables.
- `DISTINCT`, grouping keys and `count(DISTINCT …)` keep an integer apart
  from the equal float (`1` and `1.0`, also inside lists and maps), although
  `1 = 1.0` is true; the reference engine treats them as one value. `-0.0`
  and `0.0` are one value in both.
- `UNWIND` of a value that is neither a list nor null is an error; the
  reference engine unwinds it as a list of one. `x IN v` with a `v` that is
  not a list is null; the reference engine refuses such a parameter.
- Integer overflow is an error (`abs(-9223372036854775808)`,
  `-9223372036854775808 / -1`, the negation of the smallest integer, `+`,
  `-`, `*`); the reference engine returns the wrapped value.
- `valueType()` of a `localdatetime()` value is `ZONED DATETIME NOT NULL`
  (it is held as a UTC datetime), of a stored vector
  `LIST<FLOAT NOT NULL> NOT NULL` and of a byte array
  `LIST<INTEGER NOT NULL> NOT NULL`.
- The reference engine refuses a lower bound other than 0 or 1 in
  `shortestPath` and `allShortestPaths`; NamiDB answers with the shortest
  paths whose length is at least the bound (see **Fixed**).
- A `WHERE` on the path of a `shortestPath` (`WHERE all(r IN
  relationships(p) WHERE r.w > 2)`) filters the shortest path the search
  found: when that path fails the predicate there is no row. The reference
  engine instead searches for the shortest path that satisfies it.
- An unquoted identifier with non-ASCII letters (`n.ζeta`) does not parse;
  quote it with backticks. The reference engine accepts it. (Also in 3.6.)

## [3.6.1] - 2026-12-04

3.6.1 is a patch release. Writes hold the writer lock for less time, a write
whose outcome the object store left unknown is reported as unknown instead of
as a retryable failure, the orphan sweep gains guards against a wrong host
clock, a missing writer claim and copies that start mid-deletion, the NVMe
range cache survives a full or failing drive, and several bugs found during
the 3.6.0 rollout are fixed. There is no storage format change: a bucket
written by 3.6.1 opens on 3.6.0 (and on 3.5.5 when it is still in storage
format 2). See **Upgrade and rollback**.

### Changed

- **The writer shares the committed manifest instead of copying it.** A
  concurrent-write fork, a read snapshot, a commit's base and the install of
  a committed group now share one in-memory manifest (a reference count)
  rather than deep-copying it under the writer lock, so the time a commit
  holds the lock no longer grows with the number of SSTs and labels; the
  read-your-own-writes overlay copies it only when a label or a parallel
  relationship type was added since the last commit. The superseded
  manifest and snapshot are released on a background thread
  (`NAMIDB_DEFERRED_DROP=0` releases them inline as in 3.6.0). Nothing
  written to the object store changes: a bucket written by this version
  opens on 3.6.0 and 3.6.0 can claim and repair any state it leaves.
- **The concurrent-write bounds keep their 3.6.0 defaults.**
  `NAMIDB_CONCURRENT_WRITES_MAX` stays 64 and
  `NAMIDB_CONCURRENT_WRITES_MAX_TOTAL` 128. With the manifest no longer
  copied per fork, many-core hosts can take more:
  `NAMIDB_CONCURRENT_WRITES_SCALE_BY_CPU=2` opts into 32 per CPU within
  64..256 per namespace and 256 per process (128 of the 512 blocking threads
  stay free for reads and file I/O); `=1` keeps the 3.6 pre-fix scaling, and
  explicit values still win.

### Fixed

- **A write whose outcome is unknown is no longer reported as a retryable
  failure.** When the final create of a commit's pointer answered "already
  exists", the commit was always reported as lost, even when the pointer
  held this commit's own bytes (published by another engine's stall repair
  or by a retried request): the write was durable but the client was told
  to retry, and a retry duplicated it. The engine now reads the pointer
  back and reports such a commit as committed. The same holds for the log
  segment: a segment create that landed with its answer lost, retried into
  "already exists", was taken for another writer's segment; the commit
  then retried under a new segment number, lost to its own first manifest
  and answered a retryable conflict while the next claim published it. A
  slot holding this commit's exact bytes is now this commit's segment.
  When the commit's log segment and manifest already landed but the store
  cannot show whether another commit took the version (a fence, a lost
  race, an unreadable
  pointer, or a lost answer for the log segment or manifest next to a
  landed partner), the write is reported as of unknown outcome: HTTP 500
  with code `commit_outcome_unknown` and `"committed": "unknown"`, Bolt
  `Neo.DatabaseError.General.UnknownError` (never a transient error that
  drivers retry on their own), and the writer reopens before the next
  write. A loss the store proves (another engine's commit owns the version)
  is still reported as before. `NAMIDB_COMMIT_OUTCOME_CHECK=0` restores
  the 3.6.0 classification.

- **The orphan sweep and the restore point window are guarded against a
  wrong host clock, a missing writer claim and copies that start
  mid-deletion.** All guards only make deletion rarer and are on by default
  (see "Deletion guards" in `docs/architecture/restore-points.md`):
  - `POST /v0/admin/sweep` waits up to 60 s for this engine's writer claim
    (a deferred claim finishes after the open) and otherwise answers
    `503 {"error":"writer_not_claimed"}`; with the claim it refreshes the
    restore point window before it sweeps. Before, an admin sweep sent right
    after an open could run before the claim had judged an interrupted
    commit.
  - Each maintenance cycle and each admin sweep first overwrites and HEADs
    `<namespace>/gc/clock-probe` to read the object store's clock. When the
    host and the store differ by more than `NAMIDB_SWEEP_MAX_CLOCK_SKEW`
    (default `300s`, `0s` turns the probe off), or the probe fails, the cycle
    refreshes no window, deletes no expired lease and sweeps nothing (admin
    sweep: `503 clock_skew` / `clock_probe_failed`); otherwise the window
    floor, lease expiry and age guards are computed from the earlier of the
    store's time and the host's time, so no cutoff lands later than 3.6.0
    put it.
    Before, a host clock two days fast advanced the window floor (which never
    moves back) by two days and voided a running backup's lease.
    `namidb_sweep_skipped_clock_skew_total{reason}` and
    `namidb_sweep_clock_skew_seconds` report it.
  - A sweep pass re-checks the retention leases every
    `NAMIDB_SWEEP_PIN_RECHECK_EVERY` deletions (default `1000`; `0` keeps
    only the check before the first deletion) and stops when a backup, clone
    or point-in-time copy took a lease meanwhile
    (`namidb_sweep_aborted_by_pin_total`).
  - A writer claim adopts an interrupted commit only when every object its
    new SSTs reference (bloom, index side-cars, label index, locator, edge
    point index, not only the body and property pages) is still durable;
    otherwise the commit is dropped and the rows stay in the WAL of the
    previous version.
  - A backup or clone omits an optional accelerator that disappears between
    its HEAD and its read, as it already did for one that was absent, instead
    of failing; destination errors still fail the copy.
  - The sweep of dead search index build jobs that runs shortly after a
    namespace opens waits for the writer claim and for the same clock probe,
    and judges job ages and build leases at the same earlier time. Before, it ran
    before a deferred claim had finished and by the host clock, so a clock two
    days fast could delete a running build's chunks.
  - Every refresh of the restore point window (on open, on each maintenance
    tick, before an admin sweep) holds the namespace's sweep guard, so two
    refreshes never land out of order.

- **A relationship limit is a client error with its own code.** A `CREATE`
  that would add one more relationship to a pair already holding
  `NAMIDB_PARALLEL_EDGES_MAX_PER_PAIR` relationships of that type answered
  HTTP 500 without a `code`, with the transient taxonomy that drivers retry
  on their own, although the same statement can only fail again. It now
  answers `409` with `code: "relationship_limit"` and
  `Neo.ClientError.Statement.ResourceLimitExceeded` (Bolt: the same
  non-transient class). The message is unchanged, nothing of the statement
  is applied, and the writer keeps serving.
- **One large unflushed document no longer fails every full-text search of
  its label.** While a node whose indexed text exceeded
  `NAMIDB_BM25_MAX_DOCUMENT_BYTES` (default 1 MiB) was not yet flushed, the
  index's merge of unflushed documents gave up and handed the search to the
  exact scan, which refuses such a document, so every `search.bm25` and
  hybrid search on the label answered `413 search_document_limit` until the
  next flush. The merge now scores the document the way the index will
  after the flush (the index has always indexed such documents whole). The
  exact scan, used when no full-text index covers the search, still refuses
  them.
- **`nodes(p)` of a `shortestPath` between two bound nodes ends on the whole
  target node.** With both ends bound by an earlier `MATCH`, the single-pair
  search ended the path on the target's row value, which carried only the
  properties the statement read elsewhere, so the last node of `nodes(p)`
  came back with null properties. The target is now read whole with the
  path's other nodes, as the multi-target search already did.

- **`CALL db.propertyKeys()` keeps listing undeclared property keys after a
  flush.** The procedure answered from the declared schema, the typed-column
  statistics and the memtable, so a property without a declared type (a
  date, a datetime, a list or vector, a string stored next to a unique or
  indexed property) disappeared from the answer as soon as its rows were
  flushed, and schema browsers showed only the declared keys. Every node SST
  now records the property keys of its live rows in the manifest
  (`property_keys`, written at flush and compaction, at most 512 keys or
  16 KiB of names per SST), and the procedure answers from those sets: no
  object-store request on a warm or freshly opened engine. An SST written
  before this field (or over the cap) contributes the names of its per-label
  statistics, and when those cannot cover it (a list or vector property),
  its property page catalog is read once (a header, footer and catalog range
  per SST, a few SSTs at a time) and remembered for the life of the process.
  The Bolt `db.propertyKeys()` answer is now the same one, instead of a full
  scan of every label that only looked at its first rows, and a failed read
  is reported as a transient error instead of an empty list. A key whose last
  holder was deleted keeps being listed until compaction rewrites the SSTs
  that still hold it. Relationship property keys are still not listed
  (before or after a flush), as in 3.6.0. The manifest field is additive:
  3.6.0 and 3.5.5 read a manifest that has it and drop it when they rewrite
  the manifest, after which this release falls back to the catalogs;
  `NAMIDB_SST_PROPERTY_KEYS=0` stops recording it.

- **A full filesystem under the NVMe range cache no longer aborts the
  server.** Foyer creates the device's block files sparse, so when the
  filesystem filled up, device writes failed with `ENOSPC`, and Foyer 0.22.6
  then aborted the process on its next multi-block write (an assertion in its
  block manager after a failed batch). The device's disk space is now
  reserved (`fallocate`) when it opens; a device that does not fit is lowered
  to the space there is, and one with room for fewer than eight block files
  is served from RAM (`namidb_range_cache_nvme_degraded`). Existing block
  files keep their entries. A filesystem that cannot reserve space keeps
  sparse files and logs a warning. The device now takes its full size on
  disk from the start. `NAMIDB_NVME_CACHE_PREALLOCATE=0` restores sparse
  files.
- **A failing NVMe drive no longer aborts the server.** Reserving the space
  only covered a full filesystem: any other failed device write (`EIO` from
  a failing drive, a drive that went read-only, a quota) still reached the
  same Foyer flusher path, which panicked on a later write batch (the
  block-manager assertion, or an unwrap of the write buffer that a failed
  batch had not returned), and `panic = "abort"` ended the process. A drive
  that keeps reading but fails writes would have crash-looped the engine.
  Foyer's storage crate (0.22.6) is now vendored with one change to its
  flusher: a failed write only leaves the entries it carried unindexed
  (they miss and are read from the object store), and the device keeps
  running. Entries already on the device are still checked (magic, checksum,
  full key) before they are served. Covered by a test that fails device
  writes with `RLIMIT_FSIZE`; the unpatched crate panicked within a second.
- **The first reads after a start no longer wait for the NVMe cache to be
  recovered.** The device's recovery scan ran inside the first read that
  needed the shared range cache, so every query that arrived meanwhile waited
  for it (about 0.1 s per GB of device). The device now opens in the
  background: until it is recovered, reads go to the object store without
  caching, then they use the device (`NAMIDB_NVME_CACHE_DEFER_OPEN=0` waits as
  before). The scan reads 32 blob indexes at once instead of 4
  (`NAMIDB_NVME_CACHE_RECOVER_CONCURRENCY`).
- **A large NVMe device no longer runs out of file descriptors.** The device
  keeps one open file per 16 MiB block, so a 32 GiB device needed 2048 open
  files and a container with the common 1024 limit could not open it (it fell
  back to RAM). The server raises its soft open-file limit to the hard limit
  at start (`NAMIDB_RAISE_NOFILE=0` leaves it); a device whose block files
  would still take more than half of the limit is lowered to what fits; and
  devices above 128 GiB get larger blocks (doubling up to 1 GiB, so at most
  8192 block files: 512 MiB blocks for 4 TiB).
- **Block files the NVMe device no longer uses are removed.** A device whose
  capacity was lowered kept the block files past its new end on disk, and a
  change of block size left entries at offsets nothing looks at. The cache
  directory now records its block size (`.namidb-range-cache-geometry`); at
  open, block files past the device's end are deleted, and a directory laid
  out with another block size is emptied.
- Bit flips, garbage, truncated and deleted block files, under a running
  cache and across a restart, have regression tests: damaged entries are
  refetched from the object store, never served.

### Added

- `NAMIDB_NVME_CACHE_MIN_ENTRY_BYTES` (default 64 KiB, a multiple of 4 KiB):
  the smallest entry the NVMe tier stores. Smaller entries, such as 16 KiB
  vector-row pages, stay in RAM. Lowering it lets them reach the device, at
  128 bytes of reserved index RAM per minimum entry of device capacity.

- **`NAMIDB_SWEEP_EVERY_TICKS` (`--sweep-every-ticks`, default `1`).** The
  periodic sweep runs on the first maintenance tick after a namespace opens
  and then every N ticks, while the restore point window lease is still
  refreshed every tick. Every sweep LISTs the namespace's `manifest/`,
  `sst/`, `wal/`, `build/` and `manifest/pins/` prefixes in full, so N cuts
  those LIST requests by N, at the cost of reclaiming up to N intervals
  later.
- **The sweep report counts every object by family, action and reason.**
  `JanitorReport` (the admin sweep's JSON body) gains `classes` (rows of
  `family`, `action`, `reason`, `objects`, `bytes`, filled in dry runs too,
  so a `{"dry_run": true}` sweep can be compared with an offline
  classification of a bucket inventory), `clock_skew_secs` and
  `pin_rechecks`.

### On-disk compatibility

- A 3.6.0 cache directory of up to 128 GiB opens with the same layout and
  keeps its entries; this release adds a geometry marker and allocates the
  holes of its block files. A device above 128 GiB now uses larger blocks
  and fewer block files: its 3.6.0 directory (no marker) keeps the block
  files the new layout still opens, whose entries are served only if they
  pass Foyer's checksum and key checks (otherwise they are refetched), and the
  rest are deleted. 3.6.0 opens a directory written by this release and
  ignores the marker.

### Upgrade and rollback

- **No storage format change.** 3.6.1 writes the manifest, WAL, SST and
  pointer formats of 3.6.0. A database in storage format 2 still rolls back
  to 3.5.5, and one in format 3 to 3.6.0. The only additions are the
  manifest's `property_keys` per node SST, which 3.6.0 and 3.5.5 read and
  drop when they rewrite the manifest, the `<namespace>/gc/clock-probe`
  object, which older releases ignore (no sweep lists `gc/`), and the NVMe
  cache directory's geometry marker. 3.6.0 claims and repairs every
  interrupted commit this release can leave.
- **Rolling back to 3.6.0** loses only what 3.6.1 adds: unknown commit
  outcomes are reported as retryable failures again, the sweep runs without
  the clock, claim and lease re-check guards, and `db.propertyKeys()` falls
  back to the 3.6.0 answer once the manifest has been rewritten.
- **New settings and their defaults.** All are read at start.

  | Setting | Default | Effect |
  |---|---|---|
  | `NAMIDB_COMMIT_OUTCOME_CHECK` | on | Unknown commit outcomes are reported as `commit_outcome_unknown`; `0` restores the 3.6.0 classification. |
  | `NAMIDB_DEFERRED_DROP` | on | Superseded manifests and snapshots are released on a background thread; `0` releases them inline. |
  | `NAMIDB_CONCURRENT_WRITES_SCALE_BY_CPU` | unset (64 per namespace, 128 per process, as in 3.6.0) | New value `2` opts into 32 per CPU within 64..256 and 256 per process; `1` keeps the 3.6 pre-fix scaling. |
  | `NAMIDB_SWEEP_MAX_CLOCK_SKEW` (`--sweep-max-clock-skew`) | `300s` | Beyond this host/store clock difference, or on a failed probe, maintenance refreshes no window and deletes nothing; `0s` turns the probe off. |
  | `NAMIDB_SWEEP_PIN_RECHECK_EVERY` (`--sweep-pin-recheck-every`) | `1000` | Retention leases are re-checked every N deletions; `0` keeps only the check before the first deletion. |
  | `NAMIDB_SWEEP_EVERY_TICKS` (`--sweep-every-ticks`) | `1` | The sweep runs on the first maintenance tick and every Nth; the window is refreshed every tick. |
  | `NAMIDB_SST_PROPERTY_KEYS` | on | Node SSTs record their property keys in the manifest; `0` stops recording. |
  | `NAMIDB_NVME_CACHE_PREALLOCATE` | on | The NVMe device reserves its disk space at open; `0` keeps sparse files. |
  | `NAMIDB_NVME_CACHE_DEFER_OPEN` | on | The NVMe device opens in the background; `0` waits for its recovery. |
  | `NAMIDB_NVME_CACHE_RECOVER_CONCURRENCY` | `32` | Blob indexes read at once during device recovery (3.6.0: 4). |
  | `NAMIDB_NVME_CACHE_MIN_ENTRY_BYTES` | 64 KiB | Smallest entry stored on the NVMe device. |
  | `NAMIDB_RAISE_NOFILE` | on | The server raises its soft open-file limit to the hard limit at start; `0` leaves it. |

  The admin sweep can now answer `503` with `writer_not_claimed`,
  `clock_skew` or `clock_probe_failed`; a caller that runs it right after an
  open should retry.

## [3.6.0] - 2026-12-01

3.6.0 is a feature release. Write statements run concurrently, relationships
can be parallel, the Cypher surface gains subquery expressions, map
projection, `CALL ... IN TRANSACTIONS`, statement lists and the temporal,
duration, point and math functions, and a server can run as a read replica.
Most of the release is also work removed from the read and write paths: fewer
dependent object-store round trips, fewer rows materialised, and warm state
that survives restarts and flushes.

Almost every new behaviour that an existing client can observe has an
environment switch back to 3.5.5 (the exceptions, such as correctness fixes
and changed error texts, are named below); the switches are collected in the
table under **Upgrade and rollback**. A database keeps the 3.5.5 on-disk format until it first uses
parallel relationships, a relationship-property index or a language
full-text analyzer.

### Breaking and behaviour changes

These are the changes a 3.5.5 client or operator can observe without changing
anything on its side. Each one names its switch, if it has one.

- **A second `CREATE` between the same two nodes adds a relationship.** In
  3.5.5, `CREATE (a)-[:T]->(b)` on a pair that already had a `T`
  relationship replaced it (an upsert of its properties). It now adds a
  second, parallel relationship, as in Neo4j. A loader that re-runs the same
  `CREATE` now duplicates relationships, up to
  `NAMIDB_PARALLEL_EDGES_MAX_PER_PAIR` (default 4096) per type and pair, and
  then gets a `relationship limit reached` error.
  - Each relationship of a pair has its own identity. The first keeps the
    `id(r)` / `elementId(r)` it had before; later ones carry a `#<n>`
    ordinal suffix. Over HTTP such a relationship also has an `element_id`
    field; the first of a pair renders exactly as before.
  - `MERGE (a)-[:T {p: $v}]->(b)` on a pair whose relationship has other
    property values creates a parallel relationship (3.5.5 overwrote it).
    `MERGE (a)-[:T]->(b)` on a pair with N relationships returns N rows and
    runs `ON MATCH` N times.
  - `count`, expansion, variable-length paths (a relationship is used at most
    once per path; both relationships of a pair can each be used once),
    `DELETE r`, `SET r.p` and `DETACH DELETE` see every relationship.
  - The relationship property name `__namidb_parallel` is reserved.
  - The commit that creates a database's first parallel relationship raises
    its storage format to 3 (see **Upgrade and rollback**).
  - `NAMIDB_PARALLEL_EDGES=0` restores the 3.5.5 replace on new writes.
    Relationships that are already parallel are kept and read; a `CREATE`
    with the switch off on such a pair replaces only its first relationship.
- **An inline property map on a `MATCH` relationship filters.**
  `MATCH (a)-[r:T {p: 1}]->(b)` ignored the map in 3.5.5 (also under `SET`
  and `DELETE`, and a `count(r)` returned the whole type). It now filters,
  so results can shrink, also in `OPTIONAL MATCH`. The same map on a
  variable-length relationship is rejected with a message pointing to
  `WHERE`.
  `NAMIDB_MATCH_REL_PROPERTIES=0` restores the 3.5.5 behaviour.
- **HTTP renders temporal values as ISO-8601.** A `DATE` value is now
  `"2026-11-25"` instead of a day count (`"20782"`); MCP also renders
  `DATETIME` as an ISO-8601 string. New `TIME`, `LOCALTIME` and `DURATION`
  values render as ISO strings and points as `{crs, srid, x, y[, z]}` maps.
  Over Bolt, the standard Duration, Time, LocalTime and Point structures are
  now decoded as parameters (3.5.5 read them as plain maps) and returned as
  such. Temporal accessors such as `d.year` return values where 3.5.5 returned
  null, and temporal arithmetic that was a type error now evaluates.
  `NAMIDB_JSON_TEMPORAL_LEGACY=1` restores the 3.5.5 JSON rendering;
  `NAMIDB_CYPHER_VALUE_FUNCTIONS=0` turns the new functions, accessors,
  operators and Bolt structures off.
- **`/v0/cypher` accepts statement lists.** A body with `statements: [...]`
  runs several statements and answers `{"results": [...]}`, one entry per
  statement. The first failing statement stops the list; the answer carries
  its status and error, `failed_statement` (its 0-based index) and the
  `results` before it. A body with both `query` and `statements` is now a
  400 (3.5.5 ignored `statements`). `statement` and `parameters` are accepted
  as aliases of `query` and `params`, and `params: null` is accepted. The
  single-statement form is unchanged. `NAMIDB_HTTP_MULTI_STATEMENTS=0` turns
  lists off (the aliases stay).
- **An HTTP write whose client goes away is cancelled.** A write statement
  whose HTTP client disconnects, or that reaches the server's request
  ceiling, is now stopped at its next check and rolled back; nothing of it
  is committed. In 3.5.5 it ran on and committed unseen, so fire-and-forget
  clients and clients that half-close their socket lose such writes now.
  `NAMIDB_WRITE_CANCEL_ON_DISCONNECT=0` restores the 3.5.5 behaviour. Over
  Bolt, an auto-commit `RUN` interrupted by `RESET` or a disconnect is
  stopped the same way: its apply gets up to `NAMIDB_BOLT_CANCEL_GRACE_MS`
  (default 1000) to stop at a check before its staging is dropped, and the
  `RESET` answers after that (`0` drops it at once, as 3.5.5 did).
- **Per-request timeouts are honoured.** The `timeout_ms` field of a
  `/v0/cypher` body, ignored by 3.5.5, now lowers the statement's timeout
  (or raises it up to `NAMIDB_WRITE_TIMEOUT_MAX` / `NAMIDB_QUERY_TIMEOUT_MAX`
  when the operator sets them). A value that is not a non-negative integer
  makes the request fail with 422. Bolt `tx_timeout` on `RUN` and `BEGIN` is
  honoured the same way (`NAMIDB_BOLT_TX_TIMEOUT=0` ignores it).
- **Timeout, cancel and memory errors carry more.** A write that times out or
  is cancelled answers with `committed: false`, `timeout_ms`, `elapsed_ms`
  and a `progress` object (nodes and relationships created and deleted,
  properties and labels set); the Bolt `TransactionTimedOut` message carries
  the same counts. A statement stopped by its memory budget names the
  operator, the rows it had produced, the sizes and the
  `NAMIDB_QUERY_MEMORY_MAX_BYTES` knob. Status codes are unchanged; the
  message texts changed.
- **Version tokens.** Every successful `/v0/cypher` answer carries
  `X-NamiDB-Version: <N>`, the database version it reflects
  (`NAMIDB_HTTP_VERSION_HEADER=0` drops it). A Bolt auto-commit statement
  that writes now returns a `bookmark` in its closing summary
  (`NAMIDB_BOLT_AUTOCOMMIT_BOOKMARK=0`), and bookmarks name their database,
  `namidb:<database>:v<N>`; the 3.5.5 form `namidb:v<N>` is still accepted
  (`NAMIDB_BOLT_BOOKMARK_FORMAT=legacy` emits it).
- **Concurrent write statements.** Eligible auto-commit writes run without
  holding the database writer and are validated at commit (see **Write
  path**). Results stay serializable, but acknowledged writes are ordered by
  commit, not by arrival, a statement can be re-run after a conflict, and
  its worst-case latency grows by the optimistic attempts.
  `NAMIDB_CONCURRENT_WRITES=0` restores the 3.5.5 single writer.
- **Schema listings hide empty names.** `db.labels()`,
  `db.relationshipTypes()`, `db.schema.visualization()` and the GUI schema
  procedures no longer list a label or relationship type whose last element
  was deleted, unless a constraint or index still names it (flagged
  `empty: true` in the visualization). `NAMIDB_SCHEMA_LIST_LIVE_ONLY=0`
  restores the 3.5.5 listing.
- **Delete counters are exact and `DELETE a, r` works in any order.** A node
  or relationship reached by several rows, a self-loop, or a relationship
  that is both named and detached is counted once (3.5.5 over-counted).
  `MATCH (a)-[r]->(b) DELETE a, r` now succeeds; 3.5.5 accepted only
  `DELETE r, a`. Deleting a connected node without `DETACH` is still refused.
  `NAMIDB_DELETE_BATCH=0` restores the 3.5.5 per-row deletes.
- **Row order without `ORDER BY` can change.** Patterns now start at their
  most selective node, correlated lookups replace hash joins, and
  relationship-index seeks yield candidates in node-id order. Rows are the
  same; only their order without `ORDER BY` differs. Switches:
  `NAMIDB_ANCHOR_SELECTIVITY=0`, `NAMIDB_CORRELATED_LOOKUP=0`,
  `NAMIDB_REL_INDEX=0`.
- **`EXISTS` anchored on a label-agnostic property lookup is no longer always
  false.** 3.5.5 treated the lookup as a label. There is no switch: this is a
  correctness fix.
- **Subscripts on typed vectors.** `v[i]` on a vector value returns its
  element; 3.5.5 returned null. `NAMIDB_VECTOR_SUBSCRIPT=0` restores null.
- **Statements that used to fail can answer.** Many shapes that stopped with
  a 413 (memory or row cap) or a 504 in 3.5.5 now return results, and some
  that are provably over the row cap or the search result cap are refused at
  once instead of after reading up to the cap.
- **Vector results.** A filtered `search.vector` (and the dense leg of a
  filtered `search.hybrid`) whose filter admits at most
  `NAMIDB_VECTOR_FILTER_EXACT_CAP` nodes (default 1024) scores exactly those
  nodes, and a filter that admits nothing returns no rows without probing:
  such answers are exact where 3.5.5 could return fewer than `k` or an
  approximate set. Scores of an index declared int8 over a base that already
  returns exact scores are no longer re-scored from the nodes and can differ
  in their last bits. `NAMIDB_VECTOR_FILTER_LEGACY=1` turns every 3.6
  filtered-vector route off.
- **Background object-store traffic.** A running engine now also reads what
  each flush or compaction publishes (`NAMIDB_WARM_PUBLISHED=0`), sends a few
  `HEAD` requests of `.namidb-keepalive` every 20 s while statements have run
  in the last 15 minutes (`NAMIDB_STORE_KEEPALIVE_SECS=0`), and resumable
  index builds write progress under `build/<job>/` with a retention lease in
  `manifest/pins/` (`NAMIDB_SEARCH_BUILD_CHECKPOINT_SECS=0`).
- **Oversized HTTP bodies get a readable 413.** A `/v0/cypher` body over the
  limit is read and discarded (up to `NAMIDB_HTTP_OVERSIZE_DRAIN_BYTES`,
  default 64 MiB, and `NAMIDB_HTTP_OVERSIZE_DRAIN_MS`, default 10000) before
  the 413 is sent, so the client gets the error instead of a reset. `0`
  restores the immediate close.
- **`/v0/version`** also reports `newest_storage_format`.

### Highlights

- **Multiple writers per database.** Auto-commit writes (`UNWIND ... CREATE`
  batches, `CREATE`, keyed `MERGE`, `MATCH` by id or unique key followed by
  `SET` / `REMOVE` / `DELETE`, `FOREACH`, writing `CALL {}`) run concurrently
  on private forks of the writer and are validated and committed through group
  commit.
- **Parallel relationships and relationship-property indexes.**
- **New Cypher:** `COUNT { }` and `COLLECT { }` subquery expressions, map
  projection, `YIELD ... WHERE`, `CALL (a, b) { }`, `CALL { } IN
  TRANSACTIONS [OF n ROWS]`, `CALL` after `MATCH` / `WITH` / `UNWIND` and
  after writes, `DROP CONSTRAINT`, temporal, duration, point and math
  functions, and statement lists over HTTP.
- **Search:** Spanish and English full-text analyzers, `algo.nodeSimilarity`,
  filtered vector and full-text routes that read only what the filter admits,
  `LIMIT` pushed into `search.bm25`, and resumable full-text and vector index
  builds.
- **Read replicas** (`namidb-server --role replica`) with bounded staleness
  and read-your-writes through version tokens.
- **Cold start and warm state:** a namespace serves reads before its writer
  claim, the open resolves its manifest without a listing, and the warm-up
  covers what the first statements read and follows every flush and
  compaction.
- **Fewer round trips everywhere:** concurrent sidecar probes, batched
  traversals and deletes, coalesced vector reads, per-class object-store
  request caps with a reserved lane for statements.

### Write path

- **Fixed cost of a small write.** The property lookups a `MATCH` / `MERGE` on
  a key performs probe the node SSTs' unique and equality sidecars
  concurrently (`NAMIDB_SIDECAR_PROBE_FANOUT`, default 8, and
  `NAMIDB_LOOKUP_PROBE_FANOUT`, default 16; `1` probes one SST after
  another). A unique check the writer's unique index cannot answer yet reads
  the key's postings from the sidecars instead of scanning the label, for
  every key type: String, integer, float, boolean, date and composite keys
  (`NAMIDB_UNIQUE_PROBE_POINT_SEED=0` scans the label;
  `NAMIDB_UNIQUE_POINT_SEED_ANY_TYPE=0` keeps the seed to String keys).
  `UNWIND ... CREATE` / `MERGE` seed all of a batch's keys in one probe pass
  (`NAMIDB_WRITE_KEY_BATCH=0` seeds row by row). Strict key semantics are
  kept: `1` and `1.0` are distinct keys. The cache deltas a commit carries
  read the previous versions of the written nodes once, concurrently with the
  commit's writes.
- **The writer's own uploads are served from memory.** The body and metadata
  of each object this process just uploaded (an SST sidecar, a node locator)
  are kept in a FIFO of `NAMIDB_FRESH_OBJECT_CACHE_BYTES` (default 64 MiB, at
  most 16 MiB per object), so the first write after the writer's own flush or
  compaction does not read back what it has just written. Cleared on memory
  reclaim; an object the janitor deletes, or whose read fails, is dropped
  from it. `0` turns it off.
- **Group commit.** With `--group-commit-window`, a batch is made durable with
  the writer released: statements that arrive while a WAL or manifest write is
  in flight keep executing and are made durable together by the next write
  (`NAMIDB_GROUP_COMMIT_PIPELINE=0` commits under the writer lock). Each
  statement is still acknowledged only after its own rows are durable, in
  order; if a commit fails, every statement staged after it fails too and can
  be retried. The statement holding the writer commits a waiting group once
  the window has passed (`NAMIDB_GROUP_COMMIT_INLINE=0`). After installing a
  batch, the committer waits, without the writer, for the statements it just
  acknowledged to stage their next writes, for at most
  `NAMIDB_GROUP_COMMIT_GATHER_PCT` (50) percent of the last commit's I/O and
  `NAMIDB_GROUP_COMMIT_GATHER_MAX_MS` (50); a lone writer never waits
  (`NAMIDB_GROUP_COMMIT_ADAPTIVE=0` seals at once).
- **Concurrent write statements.** An eligible auto-commit statement (HTTP,
  Bolt `RUN` outside an explicit transaction, each batch of `CALL { } IN
  TRANSACTIONS`) runs on a private fork of the writer, then retakes it
  briefly to check that nothing it read was written in the meantime and to
  stage its writes. A conflicting statement is re-run
  (`NAMIDB_WRITE_CONFLICT_RETRIES`, default 2) and finally runs the 3.5.5
  way. Write skew is impossible.
  - Runs concurrently: `UNWIND ... CREATE`, `CREATE` of nodes and
    relationships, `MERGE` by a key or `_id` (also a relationship `MERGE`
    with a bound endpoint), `MATCH` by `id()` or unique key followed by
    `SET`, `REMOVE`, `DELETE`, `DETACH DELETE` or `CREATE`, `FOREACH`,
    writing `CALL {}` subqueries, projections, filters, aggregates,
    `DISTINCT`, `ORDER BY ... LIMIT` and `UNION` over those, and a search or
    algorithm `CALL` after a write (it reads every node of its label).
  - Keeps the writer for its whole run, as before: DDL, explicit Bolt
    transactions, label scans, relationship traversals, joins, `OPTIONAL
    MATCH` and other read subqueries, pattern predicates, key-less or
    multi-hop `MERGE`.
  - Bounds: `NAMIDB_CONCURRENT_WRITES_MAX` (forks per database, default 64;
    `NAMIDB_CONCURRENT_WRITES_SCALE_BY_CPU=1` sizes it at 32 per CPU within
    32 to 256), `NAMIDB_CONCURRENT_WRITES_MAX_TOTAL` (per process, default
    128), read sets and footprint logs of at most 1M keys per statement and
    database (`NAMIDB_CONCURRENT_WRITES_READ_KEYS`,
    `NAMIDB_CONCURRENT_WRITES_LOG_KEYS`) and 4M per process
    (`NAMIDB_CONCURRENT_WRITES_READ_KEYS_TOTAL`,
    `NAMIDB_CONCURRENT_WRITES_LOG_KEYS_TOTAL`, shared fairly).
    A fork's staged rows and read set are charged to the statement's memory
    budget, and a fork does not start when the shared query pool has no
    room. A write statement has one deadline, set when it first holds the
    writer, which every attempt shares (forks, a re-run after a conflict and
    the writer run; only the wait to retake the writer is added back), so a
    write over its limit is cut at its limit (`NAMIDB_WRITE_ONE_DEADLINE=0`
    gives the forks `NAMIDB_CONCURRENT_WRITES_DEADLINE_PCT`, 50, of it and the
    writer run a fresh timeout). A statement retakes the writer at most once
    per attempt.
  - While a sealed commit is in flight, a writer stages at most
    `NAMIDB_STAGED_DURING_COMMIT_MAX_BYTES` (256 MiB) behind it and the
    process `NAMIDB_STAGED_DURING_COMMIT_TOTAL_MAX_BYTES` (1 GiB, shared
    fairly between writers). A statement that starts behind a larger backlog
    answers a retryable 503 `write_backlog`; a statement that starts with
    nothing staged ahead of it is never refused. `0` = unbounded.
- **Writes off the runtime.** A write statement executes on a thread of its
  own instead of an async worker (HTTP and Bolt auto-commit, and statements
  of explicit Bolt transactions), so long writes no longer delay `RETURN 1`
  or health checks, and a Bolt `RESET` or disconnect stops a statement of an
  explicit transaction at its next check and frees the writer
  (`NAMIDB_WRITE_OFF_RUNTIME=0`, `NAMIDB_BOLT_TX_OFF_RUNTIME=0`). Reads that
  touch no storage use a small gate of their own
  (`NAMIDB_TRIVIAL_READ_SLOTS`, default 64; `NAMIDB_TRIVIAL_READ_BYPASS=0`).
- **Batched deletes.** `DELETE` and `DETACH DELETE` find the relationships of
  up to 1,024 nodes with one identity-only pass per relationship type and
  direction (`NAMIDB_DELETE_BATCH_NODES`, at most 16384;
  `NAMIDB_DELETE_SCAN_EDGES_PER_KEY`, default 512, decides when a small
  relationship file is scanned once), and a bare `DELETE n` reads no
  properties. Deleting many nodes no longer slows down with their number.
  `NAMIDB_DELETE_BATCH=0` restores the per-row deletes.
- **Timeouts.** `timeout_ms` (HTTP) and `tx_timeout` (Bolt) set a statement's
  limit; a Bolt `BEGIN` timeout below the server's statement timeout is a
  budget for the whole transaction, which is rolled back and releases the
  writer when it expires, even if the client is idle (the next request gets
  `TransactionTimedOut`). The derived HTTP request ceiling grows with
  `NAMIDB_WRITE_TIMEOUT_MAX` / `NAMIDB_QUERY_TIMEOUT_MAX`.
- **Requests.** HTTP parameters accept packed float vectors,
  `{"$f32_b64": "<base64 of little-endian f32>"}` (about 3.7 times smaller
  than a JSON array; `NAMIDB_HTTP_PACKED_VECTORS=0`), number arrays are
  parsed straight into flat vectors (`NAMIDB_HTTP_COMPACT_PARAMS=0`), and
  writes no longer copy their parameters before running.
- **Smaller manifests.** When a flush adds a level-0 node SST, the older
  level-0 NDV sketches are folded into its own, so a commit no longer
  rewrites one sketch per level-0 file (`NAMIDB_MANIFEST_NDV_FOLD=0`; see
  **Upgrade and rollback**). A compaction whose inputs only changed by that
  fold still installs (`NAMIDB_COMPACT_INPUT_NDV_FOLD_TOLERANT=0`).
- **Fixed:** a statement whose rows cannot all be staged drops its whole
  batch, so a retry never makes part of it durable; a failed statement no
  longer leaves its bytes counted against the staging caps; a commit's error
  is kept when its batch is dropped; background flushes are no longer
  superseded by commits that only record parallel-relationship WAL segments.

### Reads and planner

- **Patterns start at their most selective node.** A unique key, an id or a
  posting lookup anywhere in a pattern, or in a later pattern of a
  comma-separated `MATCH`, becomes the plan's leaf and the pattern expands
  back from it (`NAMIDB_ANCHOR_SELECTIVITY=0`).
- **Correlated lookups.** `MATCH (y:B) WHERE y.uid = x.prop` (also
  `y.uid IN x.list` and inline maps) looks `y` up through its unique or
  equality index per bound row, batched, instead of hashing all of `B`
  (`NAMIDB_CORRELATED_LOOKUP=0`); numeric and temporal keys read the key
  column once for all rows (`NAMIDB_CORRELATED_BATCH=0`).
- **Traversals.** Variable-length patterns expand a window of seeds one level
  at a time with one batched adjacency read per level
  (`NAMIDB_VARLEN_LEVEL=0`); intermediate hops prove their endpoints from the
  label sidecars instead of reading them (`NAMIDB_EXPAND_MULTIHOP_STUB=0`);
  `LIMIT` ends an expansion early (`NAMIDB_EXPAND_CAP_EXIT=0`); wide windows
  split into sub-windows (`NAMIDB_EXPAND_SUBWINDOWS=0`); targets carry only
  the properties the statement reads (`NAMIDB_EXPAND_PROJECTION=0`);
  multi-hop frontiers are read together and undirected hops read both
  directions at once, with up to `NAMIDB_TRAVERSAL_READ_CONCURRENCY` (64)
  adjacency reads in flight (`NAMIDB_TRAVERSAL_BATCH=0`); `SKIP` over
  relationships hydrates only the page (`NAMIDB_REL_PAGE_LATE=0`,
  `NAMIDB_REL_PAGE_KEY_SCAN_RATIO`); a large hop reads the needed columns
  of its target label once (`NAMIDB_EXPAND_SCAN_TARGETS=0`,
  `NAMIDB_EXPAND_SCAN_TARGETS_MAX_BYTES`, default 512 MiB).
  `NAMIDB_GRAPH_EXEC_LEGACY=1` turns all of these off at once.
- **`EXISTS`.** A whole-label existence check keeps one build row per node
  (`NAMIDB_SEMI_JOIN_SEMI_MODE=0`), and an anchored one stays a correlated
  probe that stops at the first match (`NAMIDB_DECORRELATE_COST_GATE=0`,
  `NAMIDB_SEMI_APPLY_CAPPED=0`).
- **Pagination.** `ORDER BY n.key SKIP s LIMIT l` over an indexed string key
  proves candidates from index metadata and loads only the page
  (`NAMIDB_ORDERED_PREFIX=legacy`); `WHERE n.key > $last ORDER BY n.key
  LIMIT l` enters the index at the bound (`NAMIDB_KEYSET_SEEK=legacy`); an
  `ORDER BY` over any expression keeps only the best `s + l` keys and loads
  the page (`NAMIDB_LATE_TOPN=legacy`).
- **Row pipeline.** Projections, `UNWIND`, `FOREACH`, list comprehensions,
  quantifiers and `reduce` move values instead of copying them, and
  aggregates over an `UNWIND`, a label scan or a single hop fold each row as
  it is produced (`NAMIDB_ROW_PIPELINE=legacy`,
  `NAMIDB_AGGREGATE_EXPAND_STREAM=0`, `NAMIDB_UNWIND_KEEP_LOOKUPS=0`). A
  fused label-scan aggregate charges the rows it decodes to the statement's
  budget, so it grows with one node file, not with the label. `collect()`
  is charged for what it really holds (`NAMIDB_AGGREGATE_ACCOUNTING=0`).
- **HTTP read bodies are streamed.** A read's JSON body is written row by row
  on the query's own thread instead of building a tree of the whole result
  first; a large result needs about half the peak memory and less CPU. The
  bytes are identical. A cancel while the body is written ends the request as
  a cancelled query. `NAMIDB_HTTP_READ_BODY=legacy` restores the 3.5.5 path.
- **Bound the work before doing it.** A `LIMIT` moves below one-row
  subqueries of a read (`NAMIDB_SUBQUERY_LIMIT_PUSHDOWN=0`; never below a
  subquery that writes); a read whose result provably exceeds the row cap is
  refused at once (`NAMIDB_EARLY_ROW_CAP=0`); `x IN $list` with at least 32
  elements probes a hash set (`NAMIDB_IN_PARAM_SETS=0`); a node `MERGE`
  without a unique constraint looks its key up instead of scanning the label
  (`NAMIDB_MERGE_UNKEYED_LOOKUP=0`).
- **Lookups.** Capped equality-index lookups decline as soon as their
  postings exceed the cap (`NAMIDB_EQUALITY_SIDECAR_EARLY_DECLINE=0`); `IN`
  search filters probe each index file once for all values
  (`NAMIDB_FILTER_MEMBERSHIP_SEEK_MULTI_VALUE=0`); remembered posting lengths
  decide before any read; speculative column reads next to a seek and the
  probe fan-out follow the server's load (`NAMIDB_LOAD_AWARE=0`,
  `NAMIDB_FILTER_MEMBERSHIP_SPECULATION=on|off`); long in-memory decodes
  yield every `NAMIDB_COOPERATIVE_SLICE_US` (2000 µs). Numeric unique keys
  inside a write transaction are probed instead of scanned
  (`NAMIDB_TX_NUMERIC_PROBE=0`), and point lookups are batched
  (`NAMIDB_POINT_LOOKUP_BATCHED=0`).
- **Load signal.** The server counts running and queued reads and samples its
  CPU use every 250 ms (cgroup-aware), exported as `namidb_reads_admitted`,
  `namidb_reads_queued`, `namidb_cpu_busy_ratio` and
  `namidb_load_pressure{level}` (`NAMIDB_LOAD_AWARE=0`).

### Cypher surface

- **Subquery expressions:** `COUNT { pattern [WHERE ...] }` and
  `COUNT { MATCH ... RETURN ... }`, and `COLLECT { MATCH ... RETURN x }`,
  usable in `WHERE`, `WITH`, `RETURN`, `ORDER BY`, `UNWIND` and `SET`.
- **Map projection:** `n { .name, .age }`, `n { .*, extra: expr }`,
  `n { .name, someVariable }` on nodes, relationships and maps.
- **`CALL proc(...) YIELD a, b WHERE <predicate>`** filters the yielded rows.
- **`CALL (a, b) { ... }`** variable-scope subqueries; `CALL () { ... }`
  imports nothing.
- **`CALL { ... } IN TRANSACTIONS [OF n ROWS]`** (auto-commit only) runs the
  subquery in batches of `n` driving rows (default 1000, at most
  `NAMIDB_IN_TRANSACTIONS_MAX_ROWS` = 1,000,000 outer rows), each batch its
  own transaction with its own time limit, releasing the writer between
  batches. The answer reports `transactions.committed_batches` /
  `committed_rows`; on a failure, earlier batches stay committed and the
  error names `failed_batch`. Refused inside an explicit Bolt transaction.
  `NAMIDB_IN_TRANSACTIONS=0` runs it as one transaction.
- **Statement lists over HTTP** (see **Breaking and behaviour changes**):
  each statement runs as its own unit, schema statements included;
  `NAMIDB_HTTP_MAX_STATEMENTS` (default 1000) and
  `NAMIDB_HTTP_MULTI_RESPONSE_MAX_BYTES` (default 64 MiB) bound a list; the
  answer carries the `X-NamiDB-Version` of its last successful statement and
  `timeout_ms` applies to the list or per statement.
- **`CALL` anywhere.** A procedure after `MATCH`, `WITH` or `UNWIND`, inside
  `CALL { }`, or after `CREATE` / `MERGE` / `SET` / `REMOVE` / `DELETE` runs
  once per input row (rows with equal arguments share one call) and sees the
  statement's own uncommitted writes. A `CALL` after other clauses must name
  its columns with `YIELD`; schema procedures after a write ask to run as
  their own statement. `NAMIDB_CALL_AFTER_CLAUSES=0` and
  `NAMIDB_CALL_AFTER_WRITE=0` restore the 3.5.5 "CALL must be the first
  clause" rule; `NAMIDB_CONCURRENT_PROCEDURES=0` keeps such statements on the
  single writer.
- **Temporal values:** map forms of `date()`, `datetime()` and
  `localdatetime()` (week, ordinal and quarter dates, `epochSeconds`,
  `timezone`), more ISO strings, `time()` / `localtime()`, `duration()` from
  ISO strings or maps, `duration.between` / `inMonths` / `inDays` /
  `inSeconds`, temporal arithmetic, component accessors (`.year`, `.week`,
  `.dayOfWeek`, `.epochMillis`, `.timezone`, ...), `date.truncate`,
  `datetime.truncate`, `datetime.fromepoch` and `datetime.fromepochmillis`.
  Durations and times written as properties are stored as ISO strings and
  points as maps; there is no format change.
- **Points:** cartesian and WGS-84 `point()`, `point.distance` (haversine
  metres for WGS-84), `point.withinBBox` and the coordinate accessors.
- **Math:** `exp`, `log`, `log10`, `log2`, `cbrt`, `e`, `pi`, the
  trigonometric functions, `haversin`, `degrees`, `radians`, `isNaN`, `rand`
  and `round(value, precision[, mode])`.
- `NAMIDB_CYPHER_VALUE_FUNCTIONS=0` turns the new value functions off.

### Schema

- **`DROP CONSTRAINT name [IF EXISTS]`** and the definition forms
  (`DROP CONSTRAINT ON (n:L) ASSERT n.p IS UNIQUE`, `FOR ... REQUIRE ...`,
  composite keys) remove a uniqueness constraint and its backing index in one
  metadata-only commit, over HTTP, Bolt, the CLI and the Python client. A new
  `drop_constraint` schema operation reaches authorization hooks.
- **`MERGE` without a constraint** looks its key up through a property index,
  or with one label scan of only the key columns, instead of reading every
  node with every property (`NAMIDB_MERGE_UNKEYED_LOOKUP=0`). Without a
  constraint every matching node is matched, as before; only a unique
  constraint prevents duplicates from other statements.
- **Parallel relationships** (see **Breaking and behaviour changes**). All
  relationships of a pair live in one row, so creating thousands on one pair
  in a statement writes that row once; a write operator checks which pairs
  already hold a relationship with one batched probe per chunk of rows
  (`NAMIDB_EDGE_ROW_BATCH=0`; `NAMIDB_EDGE_ROW_SCOPE_MAX_ROWS`, default
  65536, and `NAMIDB_EDGE_ROW_SCOPE_MAX_BYTES`, default 32 MiB, bound what it
  keeps decoded). Counts and traversals of types that hold parallel
  relationships read a small sidecar written next to each relationship SST
  instead of decoding properties (`NAMIDB_PARALLEL_EDGE_META=0`,
  `NAMIDB_PARALLEL_EDGE_META_CACHE_BYTES`, default 64 MiB, dropped on
  memory reclaim). A type returns to the plain layout once its last parallel
  relationship is deleted and compacted (`NAMIDB_PARALLEL_EDGES_UNFLAG=0`).
  Byte caps keep a pair's row and a batch bounded:
  `NAMIDB_PARALLEL_EDGES_MAX_ROW_BYTES` (4 MiB),
  `NAMIDB_PARALLEL_EDGES_MAX_STAGED_BYTES` (128 MiB per request) and
  `NAMIDB_PARALLEL_EDGES_MAX_BATCH_STAGED_BYTES` (twice that per batch).
- **Relationship-property indexes.** `CREATE INDEX [name] [IF NOT EXISTS] FOR
  ()-[r:T]-() ON (r.p)`, `DROP INDEX name` and `SHOW INDEXES` (entity type
  `RELATIONSHIP`, state `BUILDING` until older data is covered). The planner
  uses the index for `r.p = $v`, `-[r:T {p: $v}]->`, `r.p IN $list` and
  ranges, then binds both endpoints; flush and compaction maintain it and
  compaction backfills data written before it existed.
  `NAMIDB_REL_INDEX=0` plans without it, `NAMIDB_REL_INDEX_DDL=0` refuses
  the DDL, `NAMIDB_REL_INDEX_MAX_CANDIDATES` (200000) bounds a lookup.

### Search

- **Language analyzers.** `CREATE FULLTEXT INDEX ... OPTIONS {analyzer:
  'spanish'}` (or `'english'`; the Neo4j `indexConfig` spelling works too)
  stems singular and plural, gender and verb forms, still folding accents and
  case. A prefix `foo*` matches every word it starts under stemming
  (`NAMIDB_TEXT_PREFIX_STEM_COMPLETION=0`). `stopwords: true` removes stop
  words and keeps a position gap where one was removed, so quoted phrases
  stay exact (`NAMIDB_TEXT_STOPWORD_GAPS=0`). `analyzer: 'standard'` names
  the default analyzer. Existing indexes keep their analyzer.
  `NAMIDB_TEXT_LANGUAGE_ANALYZERS=0` refuses new language-analyzer indexes.
- **`algo.nodeSimilarity`**: Jaccard or overlap similarity over shared
  neighbours, with `topK`, `topN`, `similarityCutoff`, `degreeCutoff`,
  `upperDegreeCutoff`, `sourceLabel`, `neighborLabel` and a pairwise form,
  bounded by the query budget and `NAMIDB_ALGO_NODE_SIMILARITY_MAX_BYTES`
  (512 MiB), the deadline and cancel.
- **`search.bm25`.** `LIMIT` (with `SKIP` and `ORDER BY score DESC`) bounds
  the ranking (`NAMIDB_SEARCH_LIMIT_PUSHDOWN=0`); an unbounded search that
  provably exceeds `NAMIDB_SEARCH_MAX_RESULT_BYTES` fails fast with the same
  413 and a hint (`NAMIDB_SEARCH_EARLY_RESULT_LIMIT=0`); an unbounded search
  with a `filter` uses the index (`NAMIDB_SEARCH_UNBOUNDED_FILTER_INDEX=0`,
  `NAMIDB_SEARCH_UNBOUNDED_FILTER_MEMBERSHIP=0`); a filtered ranking that
  runs out of candidates scores the filter's members directly when they are
  at most a quarter of the label and `NAMIDB_TEXT_FILTER_MEMBER_SCORE_MAX_IDS`
  (65,536) (`NAMIDB_TEXT_FILTER_MEMBER_SCORE=0`). Segments of a generation
  open and score concurrently (`NAMIDB_TEXT_SEGMENT_OPEN=serial`,
  `NAMIDB_TEXT_SEGMENT_SEARCH=serial`), opened segment readers are kept
  across statements (`NAMIDB_TEXT_READER_CACHE=0`) and prefix expansion reads
  its dictionary blocks together (`NAMIDB_TEXT_PREFIX_EXPAND=serial`).
- **Search procedures bind only what the statement reads of `node`**
  (`NAMIDB_SEARCH_NODE_PROJECTION=0`); large hit sets bind from one column
  scan (`NAMIDB_SEARCH_HYDRATE_COLUMN_MIN`, `..._RATIO`).
- **Vector search.** Every stage of a clustered search honours the deadline
  and cancel, and a wait for search-workspace memory ends at the deadline
  (`NAMIDB_SEARCH_RESERVE_INTERRUPTIBLE=0`,
  `NAMIDB_RANGE_READ_INTERRUPTIBLE=0`). Large-`k` exact re-ranks run in
  bound-pruned waves (`NAMIDB_VECTOR_RERANK_WAVES=0`) and read a re-rank that
  fits its allowance in one round (`NAMIDB_VECTOR_RERANK_COALESCE=0`);
  nearby exact-row pages are fetched with one ranged read
  (`NAMIDB_VECTOR_FINE_COALESCE=0`); candidates of several segments are
  reconciled 4 at a time (`NAMIDB_VECTOR_RECONCILE_FANOUT=1`); hits are
  hydrated in chunks of 1024, two in flight
  (`NAMIDB_VECTOR_HYDRATE_PIPELINE=0`); an index declared int8 over a base
  that returns exact scores is not re-scored
  (`NAMIDB_VECTOR_SKIP_EXACT_RESCORE=0`).
- **Filtered vector and hybrid.** Very selective filters are scored exactly
  (`NAMIDB_VECTOR_FILTER_EXACT=0`, `NAMIDB_VECTOR_FILTER_EXACT_CAP`), the
  index metadata says up front whether it can apply the filter's equalities
  (`NAMIDB_VECTOR_FILTER_NATIVE_CHECK=0`), and the dense and sparse legs of
  `search.hybrid` run on two threads when the CPU is idle
  (`NAMIDB_HYBRID_PARALLEL_LEGS=0|1|auto`). `NAMIDB_VECTOR_FILTER_LEGACY=1`
  turns the filtered-vector routes off at once.
- **Opt-in in this release** (off by default, measured not to be a clear win
  on every shape): the probe row budget (`NAMIDB_VECTOR_PROBE_ROWS=1`), the
  re-rank row cap (`NAMIDB_VECTOR_RERANK_BUDGET=1`), adaptive probe
  termination (`NAMIDB_VECTOR_ADAPTIVE_PROBE=1`), a member-restricted probe
  as the first round or in place of the member scan
  (`NAMIDB_VECTOR_MEMBER_PROBE_FIRST=1`, `NAMIDB_VECTOR_MEMBER_PROBE_DEFERRED=1`),
  member-scan code priming (`NAMIDB_VECTOR_MEMBER_PRIME=1`), the full-text
  member mask (`NAMIDB_TEXT_FILTER_MEMBER_MASK=1`) and the unsplit re-rank
  pool (`NAMIDB_VECTOR_RERANK_UNSPLIT=1`).
- **Storage API:** `try_vector_search_where`, `vector_filter_groups_native`,
  `vector_scores_exact`; `VectorV5SearchOptions` gains `min_probe_rows`,
  `max_probe_rows` and `step_rows` (code that builds it with a literal must
  add `..Default::default()`).

### Cold start and warm state

- **Reads before the writer claim.** In multi-tenant mode a namespace serves
  reads as soon as its manifest is loaded and its WAL tail recovered, and
  claims the writer right after in the background; writes, flushes,
  compactions and DDL wait for the claim. A failed claim retires that
  incarnation (queued writes get a retryable 503) and the next request opens
  afresh. A request with a minimum version above the published one waits,
  bounded, for the claim (`NAMIDB_MIN_VERSION_CLAIM_WAIT_MS`, default
  10000). `NAMIDB_DEFERRED_CLAIM=0` claims inside the open again.
- **No listings on open.** The first manifest load resolves the pointer from
  the advisory `current.json` in two round trips (`NAMIDB_POINTER_RESOLVE=list`);
  the claim leaves the advisory PUT to the next commit or flush tick
  (`NAMIDB_CLAIM_ADVISORY=inline`); pre-open no longer lists `manifest/`; the
  fence probe uses a HEAD of the next pointer (`NAMIDB_FENCE_PROBE=list`);
  the WAL claim lists from the floor recorded by recent manifest versions
  instead of the whole retained `wal/` family
  (`NAMIDB_CLAIM_WAL_FLOOR_HISTORY`, default 6 versions; `0` lists it all);
  a lost pointer race and a claim after an orphaned commit resolve without
  listing the pointer history (`NAMIDB_CAS_LOSS_RESOLVE=list`,
  `NAMIDB_CLAIM_STALL_PROBE=0`, `NAMIDB_CLAIM_ADOPTED_BASE=0`,
  `NAMIDB_PREPARED_ORPHAN_PROBE=0`). One writer id is used per open, so the
  kept filter sets are not rebuilt after the first commit.
- **Warm-up.** After an open, a background task warms node and edge SST
  footers, search footers, vector codes, full-text dictionaries and tables
  and the paged node sidecars a lookup walks first
  (`NAMIDB_WARM_SIDECARS=0|navigation`), within the cache budgets: vector
  codes first, then full-text metadata, then sidecar leaves
  (`NAMIDB_WARM_TEXT_FIRST=1` puts full-text first). The open-time warm-up
  does not yield (`NAMIDB_WARM_OPEN_YIELD=1` makes it yield); later warm-ups
  wait before each bulk read while statements run, at most
  `NAMIDB_WARM_YIELD_MAX_DEFER_MS` (2000) per read (`NAMIDB_WARM_YIELD=0`).
  It then follows the published snapshot and warms
  only what each flush or compaction adds (`NAMIDB_WARM_PUBLISHED=0`), on
  single-tenant servers too (`NAMIDB_SINGLE_TENANT_WARM=0`). Full-text
  warm-up is partial and reads dictionaries in chunks
  (`NAMIDB_TEXT_PREFETCH=legacy`); flushed-corpus lookups use the shared node
  cache (`NAMIDB_PERSISTED_NODE_CACHE=0`).
- **Statements first.** Statements have a reserved lane of object-store read
  permits (`NAMIDB_STORE_FOREGROUND_READS`, a quarter of the read cap, 16 to
  256; `0` = one shared lane). Memory reclaim first returns the allocator's
  free pages and clears read caches only if that is not enough
  (`NAMIDB_RECLAIM_TRIM_FIRST=0`). Connections to the store are kept warm
  while statements run (`NAMIDB_STORE_KEEPALIVE_SECS`,
  `NAMIDB_STORE_KEEPALIVE_CONNECTIONS`, `NAMIDB_STORE_KEEPALIVE_ACTIVE_SECS`).
- **Object-store requests are capped per class** on remote stores: reads
  (`NAMIDB_STORE_MAX_INFLIGHT_READS`, 32 per CPU within 64 to 1024) and
  writes (`NAMIDB_STORE_MAX_INFLIGHT_WRITES`, 64) are independent, and
  single-shot puts up to `NAMIDB_STORE_SMALL_PUT_BYPASS_BYTES` (1 MiB) and
  commits skip the write slots (`NAMIDB_STORE_COMMIT_BYPASS=0`). Waiting
  honours the statement's deadline and cancel. `0` leaves a class
  unbounded. Client options merge with the provider's environment and idle
  connections close after `NAMIDB_STORE_POOL_IDLE_TIMEOUT` (60 s;
  `NAMIDB_STORE_CLIENT_POOL=v354`).
- **On-disk range cache.** Direct I/O by default
  (`NAMIDB_NVME_CACHE_DIRECT_IO=auto|on|off`); a RAM hit is not re-written
  to the device (`NAMIDB_NVME_CACHE_MEMORY_FIRST=0`); warm-up spans go to the
  device only (`NAMIDB_NVME_CACHE_SPAN_DISK_ONLY=0`); write buffers are sized
  from the budget and always page-aligned (`NAMIDB_NVME_CACHE_SIZING=v354`);
  a device tier that cannot open degrades to RAM only instead of failing
  reads (`NAMIDB_NVME_CACHE_DEGRADE=0`); cached blocks are probed
  concurrently (`NAMIDB_RANGE_CACHE_PROBE_CONCURRENCY`, 16); a read-through
  gives up when its statement is interrupted
  (`NAMIDB_RANGE_CACHE_INTERRUPTIBLE_READS=0`).

### Replicas

- **`namidb-server --role replica`** (`NAMIDB_ROLE=replica`), pointed at the
  primary's store and root, serves reads over HTTP and Bolt in single- and
  multi-tenant modes. It never claims, creates or writes a namespace; the
  only object it writes is its retention lease in `manifest/pins/`, released
  at SIGTERM before draining (`NAMIDB_REPLICA_RELEASE_FIRST=0`).
- **Writes are refused before anything runs:** HTTP `421` with
  `{"code": "not_primary"}` and `X-NamiDB-Role: replica`, Bolt
  `Neo.ClientError.Cluster.NotALeader`. Bolt `ROUTE` on a replica names the
  primary from `NAMIDB_REPLICA_PRIMARY_BOLT_ADDRESS`, or no writer.
- **Following.** A replica long-polls the primary's new route
  `GET /v0/replication/head?after=V&wait_ms=W` when
  `NAMIDB_REPLICA_PRIMARY_URL` is set (`NAMIDB_REPLICATION_HEAD=0` removes
  the route), and otherwise checks the store every
  `NAMIDB_REPLICA_POLL_INTERVAL` (500 ms). It applies only the new WAL
  segments of a clean extension and keeps its read caches across versions
  that change no node data (`NAMIDB_FOLLOWER_CACHE_CARRY=0`).
- **Bounded staleness.** Every answer carries `X-NamiDB-Version` and
  `X-NamiDB-Replica-Lag-Ms` (the age of that read's snapshot). A read whose
  snapshot would be older than `NAMIDB_REPLICA_MAX_STALENESS` (5 s) answers
  503 `replica_stale` with `Retry-After`; once the store stops answering, a
  replica's store reads fail fast (`NAMIDB_REPLICA_STORE_SILENCE`).
- **Read-your-writes.** `X-NamiDB-Min-Version: N` or a Bolt bookmark makes a
  read wait up to `NAMIDB_REPLICA_MIN_VERSION_WAIT` (2 s) for version N, then
  answer 503 `replica_behind` (Bolt `BookmarkTimeout`). A single primary
  accepts these tokens without waiting.
- `/v0/health` on a replica reports its role, version, lag and staleness,
  and answers 503 while it is stale.
- **Settings:** `--role`, `--replica-poll-interval`, `--replica-max-staleness`,
  `--replica-min-version-wait`, `--replica-primary-url` (token in
  `NAMIDB_REPLICA_PRIMARY_TOKEN`), `NAMIDB_REPLICA_IDLE_POLL_INTERVAL` (4 s
  for a namespace without reads for 30 s), `NAMIDB_REPLICA_HEAD_WAIT` (25 s,
  capped at half the staleness bound) and
  `NAMIDB_REPLICATION_HEAD_MAX_WAITERS` (512 long-polls per primary process).
- **Embedded and Python:** the storage `Follower` (a read-only, non-claiming
  view refreshed with HEAD requests only), `ReaderSession` opens without a
  listing, and Python `Client(read_only=True)` is backed by the follower.

### Operations

- **Resumable index builds.** Full-text and vector base builds over existing
  data save their progress to the store as they go and continue after a
  restart from the last checkpoint; the installed index is identical to one
  built without a stop. `NAMIDB_SEARCH_BUILD_CHECKPOINT_SECS` (180; `0` turns
  every checkpoint off), `NAMIDB_SEARCH_BUILD_CHECKPOINT_BYTES` (256 MiB),
  `NAMIDB_SEARCH_BUILD_CHECKPOINT_TTL` (72 h), `NAMIDB_SEARCH_BUILD_MAX_RESUMES`
  (5), `NAMIDB_VECTOR_BUILD_CHECKPOINT=0`, `NAMIDB_SEARCH_BUILD_REMOTE_RUNS=0`.
  A sweep shortly after an open deletes build jobs no build can resume
  (`NAMIDB_SEARCH_BUILD_OPEN_SWEEP=0`). The janitor report gains `build_*`
  fields. When several base builds are pending on a corpus over
  `NAMIDB_SEARCH_BUILD_SPLIT_MIN_ROWS` (10,000) rows, each pass builds one
  resumable base instead of sharing one scan that could not checkpoint
  (`NAMIDB_SEARCH_BUILD_ONE_BASE_PER_PASS=0`).
- **Claim.** See **Cold start and warm state**; per-step open timings are
  logged in "opened namespace writer" and exported as
  `namidb_namespace_open_seconds{phase}`.
- **Compaction.** Compaction keeps making progress while writes continue
  (NDV-fold tolerance), builds sidecars off the async runtime
  (`NAMIDB_COMPACTION_SIDECARS_OFF_RUNTIME=0`), maintains and backfills
  relationship indexes and parallel-relationship sidecars, and returns types
  to the plain layout.
- **Metrics.** Every route above has a counter on `/v0/metrics`; the families
  are named after the feature (`namidb_concurrent_write*`,
  `namidb_group_commit_*`, `namidb_parallel_edge_*`, `namidb_relationship_*`,
  `namidb_plan_route_total`, `namidb_graph_route_total`,
  `namidb_row_route_total`, `namidb_vector_*`, `namidb_text_*`,
  `namidb_search_build_*`, `namidb_store_*`, `namidb_replica_*`,
  `namidb_follower_*`, `namidb_warm_*`, `namidb_published_warm_*`, ...).
- **Embedders:** `namidb_bolt::Backend` gains `run_with_config` and
  `begin_tx_with_config` (with defaults), `TxConfig` is exported and
  `BackendError` gains `NotALeader` and `BookmarkTimeout`. `namidb-server`
  always depends on `reqwest` (already in the tree through `object_store`).

### Upgrade and rollback

- **No format change by default.** 3.6 keeps writing storage format 2, which
  3.5.5 reads and writes. A database moves to format 3 in the commit that
  first uses one of:
  - a parallel relationship (a second relationship of one type between the
    same two nodes);
  - a relationship-property index;
  - a full-text index with a language analyzer (`spanish` or `english`).

  From then on that database needs 3.6: 3.5.x refuses to open it with its
  `NewerStorageFormat` error instead of serving it wrongly, and does not
  touch it. Dropping the last language-analyzer index lowers the format
  again when nothing else needs format 3 (`NAMIDB_STORAGE_FORMAT_RELAX=0`
  keeps it); parallel relationships and relationship indexes keep it. To
  keep a database rollable to 3.5.5, set `NAMIDB_PARALLEL_EDGES=0`,
  `NAMIDB_REL_INDEX_DDL=0` and `NAMIDB_TEXT_LANGUAGE_ANALYZERS=0` before it
  is first written by 3.6; a rollback after either feature was used needs a
  restore point taken before.
- **Everything else rolls back to 3.5.5.** Build checkpoints under `build/`
  and their leases are ignored by 3.5.5 (its janitor honours the leases until
  they expire but does not delete `build/`); a deferred advisory pointer is a
  state 3.5.5 already resolves.
- **Planner statistics after a rollback.** The NDV fold leaves markers in
  level-0 descriptors; 3.5.5 then reports the whole `(label, property)`
  without an NDV estimate until compaction has rewritten them. Results are
  unaffected; plans can change. Before a planned rollback, set
  `NAMIDB_MANIFEST_NDV_FOLD=0` and let level 0 compact.
- **Escape hatches.** Each switch below restores the 3.5.5 behaviour of one
  change; all are read at start.

  | Area | Switch (value that restores 3.5.5) |
  |---|---|
  | Parallel relationships | `NAMIDB_PARALLEL_EDGES=0`, `NAMIDB_PARALLEL_EDGE_META=0`, `NAMIDB_PARALLEL_EDGES_UNFLAG=0`, `NAMIDB_EDGE_ROW_BATCH=0`, `NAMIDB_MATCH_REL_PROPERTIES=0` |
  | Relationship indexes | `NAMIDB_REL_INDEX=0`, `NAMIDB_REL_INDEX_DDL=0` |
  | Format | `NAMIDB_STORAGE_FORMAT_RELAX=0` (keep raises), `NAMIDB_TEXT_LANGUAGE_ANALYZERS=0` |
  | Concurrent writes | `NAMIDB_CONCURRENT_WRITES=0`, `NAMIDB_CONCURRENT_PROCEDURES=0`, `NAMIDB_CONCURRENT_WRITES_FORK_MEMORY=0`, `NAMIDB_CONCURRENT_WRITES_RELOCK_BOUNDED=0`, `NAMIDB_WRITE_ONE_DEADLINE=0`, `NAMIDB_DEFERRED_FORK_COUNTERS=0` |
  | Group commit | `NAMIDB_GROUP_COMMIT_PIPELINE=0`, `NAMIDB_GROUP_COMMIT_INLINE=0`, `NAMIDB_GROUP_COMMIT_ADAPTIVE=0` |
  | Staging caps | `NAMIDB_STAGED_DURING_COMMIT_MAX_BYTES=0`, `NAMIDB_STAGED_DURING_COMMIT_TOTAL_MAX_BYTES=0` |
  | Write lookups | `NAMIDB_SIDECAR_PROBE_FANOUT=1`, `NAMIDB_LOOKUP_PROBE_FANOUT=1`, `NAMIDB_UNIQUE_PROBE_POINT_SEED=0`, `NAMIDB_UNIQUE_POINT_SEED_ANY_TYPE=0`, `NAMIDB_WRITE_KEY_BATCH=0`, `NAMIDB_FRESH_OBJECT_CACHE_BYTES=0`, `NAMIDB_TX_NUMERIC_PROBE=0`, `NAMIDB_POINT_LOOKUP_BATCHED=0`, `NAMIDB_EQUALITY_SHARED_NUMERIC=0` |
  | Deletes and MERGE | `NAMIDB_DELETE_BATCH=0`, `NAMIDB_MERGE_UNKEYED_LOOKUP=0` |
  | Statement lifecycle | `NAMIDB_WRITE_CANCEL_ON_DISCONNECT=0`, `NAMIDB_BOLT_CANCEL_GRACE_MS=0`, `NAMIDB_WRITE_OFF_RUNTIME=0`, `NAMIDB_BOLT_TX_OFF_RUNTIME=0`, `NAMIDB_BOLT_TX_TIMEOUT=0`, `NAMIDB_TRIVIAL_READ_BYPASS=0` |
  | HTTP surface | `NAMIDB_HTTP_MULTI_STATEMENTS=0`, `NAMIDB_HTTP_PACKED_VECTORS=0`, `NAMIDB_HTTP_COMPACT_PARAMS=0`, `NAMIDB_HTTP_VERSION_HEADER=0`, `NAMIDB_HTTP_OVERSIZE_DRAIN_BYTES=0`, `NAMIDB_HTTP_READ_BODY=legacy`, `NAMIDB_JSON_TEMPORAL_LEGACY=1` |
  | Bolt | `NAMIDB_BOLT_AUTOCOMMIT_BOOKMARK=0`, `NAMIDB_BOLT_BOOKMARK_FORMAT=legacy` |
  | Cypher | `NAMIDB_CYPHER_VALUE_FUNCTIONS=0`, `NAMIDB_IN_TRANSACTIONS=0`, `NAMIDB_CALL_AFTER_CLAUSES=0`, `NAMIDB_CALL_AFTER_WRITE=0`, `NAMIDB_VECTOR_SUBSCRIPT=0`, `NAMIDB_SCHEMA_LIST_LIVE_ONLY=0`, `NAMIDB_SCHEMA_LIST_SEED=0` |
  | Planner | `NAMIDB_ANCHOR_SELECTIVITY=0`, `NAMIDB_CORRELATED_LOOKUP=0`, `NAMIDB_CORRELATED_BATCH=0`, `NAMIDB_SUBQUERY_LIMIT_PUSHDOWN=0`, `NAMIDB_EARLY_ROW_CAP=0`, `NAMIDB_IN_PARAM_SETS=0`, `NAMIDB_AGGREGATE_ACCOUNTING=0`, `NAMIDB_AGGREGATE_EXPAND_STREAM=0`, `NAMIDB_UNWIND_KEEP_LOOKUPS=0`, `NAMIDB_EXPAND_SCAN_TARGETS=0` |
  | Rows and pagination | `NAMIDB_ROW_PIPELINE=legacy`, `NAMIDB_LATE_TOPN=legacy`, `NAMIDB_ORDERED_PREFIX=legacy`, `NAMIDB_KEYSET_SEEK=legacy` |
  | Traversals | `NAMIDB_GRAPH_EXEC_LEGACY=1` (all of: `NAMIDB_VARLEN_LEVEL=0`, `NAMIDB_EXPAND_MULTIHOP_STUB=0`, `NAMIDB_EXPAND_CAP_EXIT=0`, `NAMIDB_EXPAND_SUBWINDOWS=0`, `NAMIDB_EXPAND_PROJECTION=0`, `NAMIDB_SEMI_JOIN_SEMI_MODE=0`, `NAMIDB_SEMI_APPLY_CAPPED=0`, `NAMIDB_DECORRELATE_COST_GATE=0`, `NAMIDB_TRAVERSAL_BATCH=0`, `NAMIDB_REL_PAGE_LATE=0`), `NAMIDB_EXISTENCE_PROBE_MAX_LABELS=8` |
  | Lookups and filters | `NAMIDB_LOAD_AWARE=0`, `NAMIDB_FILTER_MEMBERSHIP_SPECULATION=on`, `NAMIDB_EQUALITY_SIDECAR_EARLY_DECLINE=0`, `NAMIDB_FILTER_MEMBERSHIP_SEEK_MULTI_VALUE=0`, `NAMIDB_COOPERATIVE_SLICE_US=0`, `NAMIDB_SNAPSHOT_CACHE_BATCH_EVICT=0` |
  | Full-text | `NAMIDB_SEARCH_LIMIT_PUSHDOWN=0`, `NAMIDB_SEARCH_EARLY_RESULT_LIMIT=0`, `NAMIDB_SEARCH_NODE_PROJECTION=0`, `NAMIDB_SEARCH_UNBOUNDED_FILTER_INDEX=0`, `NAMIDB_TEXT_FILTER_MEMBER_SCORE=0`, `NAMIDB_TEXT_SEGMENT_OPEN=serial`, `NAMIDB_TEXT_SEGMENT_SEARCH=serial`, `NAMIDB_TEXT_READER_CACHE=0`, `NAMIDB_TEXT_PREFIX_EXPAND=serial`, `NAMIDB_TEXT_PREFETCH=legacy`, `NAMIDB_TEXT_PREFIX_STEM_COMPLETION=0`, `NAMIDB_TEXT_STOPWORD_GAPS=0` |
  | Vector | `NAMIDB_VECTOR_FILTER_LEGACY=1`, `NAMIDB_VECTOR_RERANK_WAVES=0`, `NAMIDB_VECTOR_RERANK_COALESCE=0`, `NAMIDB_VECTOR_FINE_COALESCE=0`, `NAMIDB_VECTOR_RECONCILE_FANOUT=1`, `NAMIDB_SEARCH_RESERVE_INTERRUPTIBLE=0`, `NAMIDB_RANGE_READ_INTERRUPTIBLE=0`, `NAMIDB_HYBRID_PARALLEL_LEGS=0`, `NAMIDB_VECTOR_FILTER_EXACT=0`, `NAMIDB_VECTOR_FILTER_NATIVE_CHECK=0`, `NAMIDB_VECTOR_FILTER_SIZING=0`, `NAMIDB_VECTOR_MEMBER_PROBE=0`, `NAMIDB_VECTOR_HYDRATE_PIPELINE=0`, `NAMIDB_VECTOR_SKIP_EXACT_RESCORE=0`, `NAMIDB_VECTOR_FILTER_PAGE_MASK=0` |
  | Open and claim | `NAMIDB_DEFERRED_CLAIM=0`, `NAMIDB_POINTER_RESOLVE=list`, `NAMIDB_CLAIM_ADVISORY=inline`, `NAMIDB_FENCE_PROBE=list`, `NAMIDB_CLAIM_WAL_FLOOR_HISTORY=0`, `NAMIDB_CAS_LOSS_RESOLVE=list` |
  | Warm state | `NAMIDB_WARM_YIELD=0`, `NAMIDB_WARM_PUBLISHED=0`, `NAMIDB_WARM_SIDECARS=0`, `NAMIDB_SINGLE_TENANT_WARM=0`, `NAMIDB_PERSISTED_NODE_CACHE=0`, `NAMIDB_PREFETCH_NODE_FANOUT=1`, `NAMIDB_RECLAIM_TRIM_FIRST=0`, `NAMIDB_STORE_KEEPALIVE_SECS=0` |
  | Object store | `NAMIDB_STORE_MAX_INFLIGHT_READS=0`, `NAMIDB_STORE_MAX_INFLIGHT_WRITES=0`, `NAMIDB_STORE_FOREGROUND_READS=0`, `NAMIDB_STORE_CLIENT_POOL=v354` |
  | On-disk range cache | `NAMIDB_NVME_CACHE_DIRECT_IO=off`, `NAMIDB_NVME_CACHE_MEMORY_FIRST=0`, `NAMIDB_NVME_CACHE_SPAN_DISK_ONLY=0`, `NAMIDB_NVME_CACHE_SIZING=v354`, `NAMIDB_NVME_CACHE_DEGRADE=0`, `NAMIDB_RANGE_CACHE_PROBE_CONCURRENCY=1`, `NAMIDB_RANGE_CACHE_INTERRUPTIBLE_READS=0` |
  | Builds and manifests | `NAMIDB_SEARCH_BUILD_CHECKPOINT_SECS=0`, `NAMIDB_VECTOR_BUILD_CHECKPOINT=0`, `NAMIDB_SEARCH_BUILD_OPEN_SWEEP=0`, `NAMIDB_SEARCH_BUILD_ONE_BASE_PER_PASS=0`, `NAMIDB_MANIFEST_NDV_FOLD=0`, `NAMIDB_COMPACT_INPUT_NDV_FOLD_TOLERANT=0`, `NAMIDB_COMPACTION_SIDECARS_OFF_RUNTIME=0` |
  | Replicas and followers (new in 3.6; each restores an earlier 3.6 behaviour) | `NAMIDB_REPLICATION_HEAD=0`, `NAMIDB_FOLLOWER_INCREMENTAL=0`, `NAMIDB_FOLLOWER_HEAD_CHECK=list`, `NAMIDB_FOLLOWER_CACHES=0`, `NAMIDB_FOLLOWER_CACHE_CARRY=0`, `NAMIDB_FOLLOWER_CACHE_SHED=0`, `NAMIDB_FOLLOWER_LINEAGE_CHECK=0`, `NAMIDB_FOLLOWER_PARALLEL_META_KEYS_ONLY=0`, `NAMIDB_REPLICA_CARRY_TOLERATES_PARALLEL_SEQ=0`, `NAMIDB_REPLICA_CONFIRM_AT_LOOKUP=0`, `NAMIDB_REPLICA_SNAPSHOT_AGE=0`, `NAMIDB_REPLICA_STALE_AT_RESPONSE=0`, `NAMIDB_REPLICA_STALE_ERRORS=0`, `NAMIDB_REPLICA_STORE_SILENCE=0`, `NAMIDB_REPLICA_REFUSE_WRITES_EARLY=0`, `NAMIDB_REPLICA_RELEASE_FIRST=0`, `NAMIDB_REPLICA_HEAD_WAIT_CAP=0`, `NAMIDB_REPLICA_ROUTE_SELF_WRITER=1`, `NAMIDB_REPLICA_WRITE_BEGIN=read` |
  | Fixes inside 3.6 features (each restores an earlier 3.6 behaviour, for diagnosis only) | `NAMIDB_CONCURRENT_WRITES_FINAL_LIMITS=1`, `NAMIDB_CONCURRENT_WRITES_LOG_FAIR_SHARE=0`, `NAMIDB_CONCURRENT_WRITES_SCAN_MEMO_SKIPS=0`, `NAMIDB_STAGED_DURING_COMMIT_REQUEST_EXEMPT=0`, `NAMIDB_STAGED_DURING_COMMIT_ROLLBACK_RELEASE=0`, `NAMIDB_STAGED_DURING_COMMIT_FAIR_SHARE=0`, `NAMIDB_DROP_KEEPS_COMMIT_ERROR=0`, `NAMIDB_EDGE_ROW_SETTLE_DROP_BATCH=0`, `NAMIDB_ROLLBACK_PARALLEL_TYPES=0`, `NAMIDB_PARALLEL_TYPES_FROM_FOLD=0`, `NAMIDB_PARALLEL_EDGES_STAGED_PER_REQUEST=0`, `NAMIDB_PARALLEL_EDGE_META_DROP_WHEN_OFF=0`, `NAMIDB_PARALLEL_EDGE_META_RECLAIM=0`, `NAMIDB_FLUSH_TOLERATES_PARALLEL_SEQ=0`, `NAMIDB_GROUP_COMMIT_INLINE_AFTER_MS=0`, `NAMIDB_GROUP_COMMIT_INLINE_SKIP_IN_FLIGHT=0`, `NAMIDB_EQUALITY_MULTI_FLATTEN=0`, `NAMIDB_TX_NUMERIC_FORK_SCANS=0`, `NAMIDB_PROJECT_CREDIT=legacy`, `NAMIDB_WARM_SIDECAR_NAV_DEFER=0`, `NAMIDB_CLAIM_WAL_LIST=full`, `NAMIDB_CLAIM_STALL_PROBE=0`, `NAMIDB_CLAIM_ADOPTED_BASE=0`, `NAMIDB_PREPARED_ORPHAN_PROBE=0`, `NAMIDB_STORE_COMMIT_BYPASS=0`, `NAMIDB_NODE_SIMILARITY_HYDRATE=0`, `NAMIDB_VECTOR_MEMBER_PROBE_DENSE=0`, `NAMIDB_VECTOR_MEMBER_PROBE_MAX_SELECTIVITY=1` |

### Known limitations

- **Still slower than 3.5.5 on some first touches.** Against 3.5.5 on the
  same store over a high-latency object store, these shapes remain slower;
  every one returns identical rows:
  - the first range-filtered vector search after an open can take about
    twice as long (about 1.9 s against 1.0 s in our measurement): the
    open-time warm-up of full-text metadata and sidecar leaves pushes the
    vector code blocks out of a small RAM tier. A larger range cache avoids
    it;
  - right after an open, the second filtered full-text search over a broad
    filter can take seconds where 3.5.5 answered in tens of milliseconds (the
    first is at parity);
  - a repeated filtered label-scan aggregate (count with a property filter)
    is about 25-30 % slower in CPU when fully cached;
  - a few searches run 10-25 % slower while the background warm-up of an
    open or of a new flush is still running;
  - a unique `CREATE` batch into a growing label right after the writer's own
    flush is about 10-20 % slower; on a replica or a freshly restarted writer
    it reads cold as before.
- **Typed 413s for memory are not instant.** A statement that exceeds its
  memory budget or the row cap is now refused sooner than in 3.5.5, but a
  large one can still take several seconds before the typed 413.
- **Memory under concurrency.** 3.6 completes more concurrent heavy queries
  than 3.5.5 instead of refusing them, so the process's peak resident memory
  sits at its configured ceiling (`NAMIDB_MEMORY_MAX_BYTES`), where the
  governor stops the largest running query. The fresh-object cache
  (`NAMIDB_FRESH_OBJECT_CACHE_BYTES`, 64 MiB) and the parallel-relationship
  sidecar cache (64 MiB) sit outside the range-cache budget; both are
  cleared on reclaim.
- **No replica promotion.** A replica cannot become the primary; a primary
  is started as a primary. Sending writes to the primary is up to the client
  (a `neo4j://` routing driver with `NAMIDB_REPLICA_PRIMARY_BOLT_ADDRESS` set,
  or a gateway). A driver connected with `bolt://` straight to a replica
  retries a managed write transaction on `NotALeader` until its retry time
  runs out.
- **Writes that keep the single writer.** Explicit Bolt transactions, DDL,
  and the write shapes listed under **Write path** as keeping the writer
  serialize as in 3.5.5. Any rollback or DDL in a database makes every
  in-flight concurrent statement of that database re-run.
- **Many relationships on one pair.** Every `CREATE`, `SET` or `DELETE` of a
  relationship of a parallel pair rewrites the pair's whole row, so the bytes
  written for thousands of relationships on one pair grow quadratically; the
  per-pair and byte caps turn that into a typed refusal.

## [3.5.5] - 2026-11-27

### Fixed

- **A node compaction over a deep L0 backlog no longer grows until the
  process is killed.** One merge took every L0 SST of a bucket at once, and
  each input it had finished reading kept its Parquet decoder (dictionary
  pages, column buffers) and body mapping until the whole merge ended, so the
  merge's heap grew with every input it consumed. With a few hundred L0 files
  of wide rows (embeddings, long texts) that working set exceeded a 3 GiB
  container and the merge never finished; every restart started it over.
  Now:
  - an input releases its decoder and mapping as soon as it is exhausted
    (`NAMIDB_COMPACTION_RELEASE_EXHAUSTED_INPUTS=0` restores the old
    behaviour);
  - one pass takes at most `NAMIDB_COMPACTION_MAX_L0_INPUTS` L0 files
    (default 32; `0` = no cap). A deeper backlog is merged one run at a time
    back into L0 (the run of consecutive files with the fewest bytes, so an
    earlier run's output is not rewritten while smaller runs remain); once at
    most the cap remain, the usual merge drains them into L1. Reads stay
    exactly last-writer-wins: L0 LSN ranges are disjoint, so a run's output
    takes its place in LSN order, and a run keeps its tombstones. When L0 LSN
    ranges overlap, the whole L0 merges as before;
  - an open node row group is closed at `NAMIDB_NODE_SST_ROW_GROUP_MAX_BYTES`
    of encoded data (default 32 MiB; `0` = row count only), and the rows a
    writer buffers before encoding are bounded by
    `NAMIDB_COMPACTION_MERGE_CHUNK_BYTES` (default 8 MiB; `0` = row count
    only). Readers take row groups from the footer, so the format is
    unchanged.
  Counted as `namidb_compaction_bounded_total{event="tiered_l0_merge"|
  "input_released"|"row_group_byte_bound"}`, with the cap in force as
  `namidb_compaction_max_l0_inputs`.
- **Maintenance gives way at the memory ceiling instead of being killed.**
  The memory governor could only stop queries; a merge or index build kept
  allocating past the ceiling. The governor now publishes its samples to the
  maintenance threads: over the reclaim threshold they work at half speed,
  and at the ceiling they stop. A pass still at the ceiling after
  `NAMIDB_COMPACTION_PRESSURE_PAUSE` (default 10 s) gives its memory back and
  is retried later with half the L0 fan-in (restored as passes complete), and
  a long pass does not start while the process is at its ceiling.
  A loop that cannot give its pass up (a vector or full-text base build)
  keeps running at the ceiling after the pause, but throttled as over the
  reclaim threshold, and it stops again at the next ceiling.
  `NAMIDB_COMPACTION_MEMORY_GATE=0` turns this off. Counted as
  `namidb_maintenance_memory_gate_total{event="throttle"|"pause"|"deferral"}`
  and `namidb_compactions_total{status="deferred"}`.
- **No relief flush on top of a running compaction.** When reclaiming caches
  left the process over its reclaim threshold, the governor asked every
  namespace to flush its memtable, which built another SST beside the merge
  and added one more L0 file for it. A namespace whose own node, edge or
  search-base merge is preparing now skips that flush (its memtable keeps its
  own hard bound); every other namespace still flushes.
  `NAMIDB_PRESSURE_FLUSH_DURING_COMPACTION=1` restores the flush. Counted as
  `namidb_relief_flush_skipped_total`.
- **Writes get real backpressure from L0 debt.** Past `NAMIDB_WRITE_STALL_L0`
  a committed write was only delayed by 50 ms, which a serial client barely
  notices, so L0 could grow without bound. At `NAMIDB_WRITE_HARD_STALL_L0`
  L0 files in one bucket (default 64; `0` = off) a data write now waits,
  without holding the writer, for compaction to bring L0 back under the
  bound, and answers the retryable `503` of a writer-lock timeout (now with
  `Retry-After`) when that does not happen within `NAMIDB_WRITER_LOCK_TIMEOUT`.
  Explicit Bolt transactions wait at `BEGIN` like any data write. Schema DDL
  and maintenance are not held back. The bound is armed only when a reactive
  compaction pass can drain L0 below it: a flush interval above zero and a
  `--compaction-l0-trigger` (flag or env) between 1 and the bound. Otherwise
  it is off, as in 3.5.4, and a startup line says so. An HTTP write waits in
  its handler, so a client that disconnects or times out ends the wait and
  its write never runs; `NAMIDB_HTTP_WRITE_WAIT_IN_HANDLER=0` waits inside
  the detached write task as before. Counted as
  `namidb_write_hard_stall_total{outcome="waited"|"refused"}` and
  `namidb_write_wait_abandoned_total`.
- **A batch lookup over many overlapping SSTs holds one wave of results.**
  A batch write that looks up thousands of nodes by id probed every
  overlapping node SST before folding any result, so it held the encoded and
  decoded versions found in all of them at once, outside any memory account.
  Probes now run eight SSTs at a time and each wave is folded before the next
  starts; the governor's stop of the statement takes effect between waves.
  `NAMIDB_BATCH_LOOKUP_WAVES=0` restores probing everything first. Counted as
  `namidb_batch_lookup_probe_waves_total`. The rows a write's property lookup
  builds (each with its looked-up node) are also charged to the statement's
  memory budget as they are added, including the rows after the last
  1024-row check; `NAMIDB_WRITE_LOOKUP_METER=0` leaves them uncharged, as in
  3.5.4. Counted as `namidb_write_lookup_memory_stops_total`.
- **A label count right after an open is not left without its seed.** A
  label's background count seed requested while another seed was running
  was dropped, so the label kept paying the exact reconciliation; the
  request is now kept for a later commit (`NAMIDB_COUNT_SEED_REREQUEST=0`
  drops it as before; counted as `namidb_count_seed_rerequests_total`). An
  uncached label count can also
  wait for (and speed up) the label's own seed, which reads only that
  label, instead of reconciling every node of every label:
  `NAMIDB_COUNT_WAIT_FOR_SEED=1` (off by default, since the one
  reconciliation caches every label's count together). Counted as
  `namidb_label_count_route_total{route="seed"|"label_scan"}`.
- **The open-time metadata prefetch stops under memory pressure.** It only
  warms caches, so once the process is over its reclaim threshold it now
  stops rather than compete with the statements and the compaction that
  follow an open. `NAMIDB_PREFETCH_MEMORY_GATE=0` keeps it running. Counted as
  `namidb_prefetch_pressure_stops_total`.

## [3.5.4] - 2026-11-22

### Fixed

- **A search filter resolved through the property index is kept across
  statements.** 3.5.3 builds the membership set of a selective equality or
  `IN` filter from the property's postings, but kept such a set only for the
  statement that built it. Every later statement with the same filter looked
  the postings and each candidate node up again. On an object store whose
  range cache is under pressure, that meant hundreds of remote reads per
  statement for a filter that 3.5.2 answered from its kept column set: a
  filtered `search.bm25` over a few thousand candidates took 5-7 s per
  statement instead of under 1.5 s. Index-built sets are now kept like
  column-built ones. A set is cached per snapshot (any committed write
  changes the key), kept across flushes by patching the rows written since,
  and carried across compactions. A writer session, epoch, schema or index
  definition change starts it over. A set already kept for a filter, built
  either way, is reused before the index is asked. With the index route
  turned off (`NAMIDB_FILTER_MEMBERSHIP_SEEK_CAP=0`), a kept index-built set
  is not used and the filter's columns are read instead. Answers are
  unchanged.
- **A filter that admits a large share of its label reads its columns
  instead of looking each candidate up.** The index route of 3.5.3 took any
  equality or `IN` conjunct whose postings held at most
  `NAMIDB_FILTER_MEMBERSHIP_SEEK_CAP` nodes (4096), whatever the size of the
  label. Each candidate costs a lookup of its current version, so on a cold
  remote cache a conjunct admitting 2 400 of 30 000 nodes took four times
  the remote reads of a column read, and about 9 s instead of under 2 s, the
  first time the filter was seen. A seek now also stays within a share of
  the label's flushed population, taken from the manifest with no I/O:
  `population / NAMIDB_FILTER_MEMBERSHIP_SEEK_POPULATION_DIVISOR` (default
  64, never below 256 candidates, `0` turns the share off). When the
  manifest knows no population, the fixed cap alone applies, as before.
  Selective filters on large labels keep the index route.
  Deciding a seek costs a probe of the property's index in every SST, and
  a seek over that share declines only after its probes. On such a label
  (one small enough for the share, not the fixed cap, to bound the seek),
  the filter's columns are now read while the seek decides. A seek that
  serves drops the read unfinished; one that declines answers from it, so a
  first sighting costs about what one route costs, not both in turn. The
  read runs inside the statement, under its memory limit and deadline.
  Larger labels keep the routes in turn, so a served seek there reads
  nothing more.
- **An equality-index lookup probes its SSTs together.** A lookup reads a
  few dependent ranges from each SST's index. 3.5.3 read one SST after the
  other, so a lookup over five SSTs cost five chains of round trips on a
  cold remote cache, about 1 s even when no node matched. Up to
  `NAMIDB_EQUALITY_SIDECAR_PROBE_CONCURRENCY` SSTs (default 8) are now
  probed at once, and the results are merged in the same order as before.
  The process also remembers the length of each value's posting in the
  index files it has probed (they never change), in a bounded memo of a few
  MiB. A lookup over its candidate cap is then declined from those lengths,
  with no read. Answers are unchanged.
- **A compaction no longer stalls filtered search on a large label.** A
  kept filter membership set is carried to the corpus a compaction
  produces. 3.5.3 and earlier did so by reading the row keys of every new
  SST. On a large label with a cold range cache, that read could take
  longer than the query deadline, and a carry that never finishes is never
  kept. If a compaction landed while a filter's set was being built, every
  later statement with that filter retried the carry and timed out until
  the engine restarted. A compaction that only rewrote rows the set already
  reflects is now carried without any read: every input and every output
  SST is at or below the set's watermark. A carry or patch that does read
  new rows runs once per kept set, in the background, on no statement's
  deadline. A statement waits at most
  `NAMIDB_FILTER_MEMBERSHIP_CARRY_WAIT_MS` for it (default 1000). After
  that wait, the statement resolves the filter whole, as for a filter seen
  for the first time. It does the same while a failed carry backs off (5 s,
  doubling up to 5 min). Background carries never starve reads:
  - At most `NAMIDB_FILTER_MEMBERSHIP_CARRY_MAX` run at once (default 2).
    A carry over the cap is not queued.
  - A carry holds a memory account of its own, with the same per-query
    limit, shared pool and process ceiling as a statement. The account is
    released when the carry ends. A carry is not started while the
    process is at its ceiling.
  - The starting statement's deadline, cancel or disconnect does not stop
    the carry.
  - It pauses between reads while statements run, at the index-build duty
    cycle.
  - A carry toward a corpus that a newer one replaced is cancelled once.
  - Closing a namespace cancels its carries.
  - A carry does not keep an engine from idle-stop. Stopping aborts it
    safely, because it only fills a process cache.

  Answers are unchanged.
- **The engine no longer aborts with the on-disk range-cache tier on.** With
  `NAMIDB_NVME_CACHE_PATH` set, a lookup of a small range (below the
  device's minimum entry size, kept in memory only) could join an in-flight
  read-through of the same range across the hybrid cache and its memory
  tier. The two carry different fetch contexts, so the cache library
  panicked with `fetch context type mismatch`, and a release build aborts
  on a panic. Each range now reaches the cache through a single tier,
  chosen by its length, for lookups, read-throughs and inserts alike.
  `foyer` is updated from 0.22.3 to 0.22.6, which fixes eviction-list
  bookkeeping when concurrent fetches return a record that is already
  resident. Under concurrent load, the on-disk tier of 3.5.3 and earlier
  could therefore also return wrong bytes for a cached range. The default
  RAM-only configuration was not affected by either defect.

### Added

- `namidb_filter_membership_seek_total{outcome="cached"}`: statements an
  index-built membership set answered without a new index lookup.
- `namidb_filter_membership_seek_total{outcome="declined_budget"}`: seeks
  declined by the label-relative budget, whose filters read their columns.
- `NAMIDB_FILTER_MEMBERSHIP_SEEK_POPULATION_DIVISOR` (default 64).
- `namidb_filter_membership_carry_total{outcome="started"|"failed"|"cancelled"|"carry_deferred"}`:
  background carries of kept filter membership sets, failed and cancelled
  attempts, and statements that answered without the kept set. A statement
  answers without it while its carry is in flight, backing off, over the
  cap, or refused at the memory ceiling.
- `NAMIDB_FILTER_MEMBERSHIP_CARRY_WAIT_MS` (default 1000) and
  `NAMIDB_FILTER_MEMBERSHIP_CARRY_MAX` (default 2).
- `namidb_filter_membership_seek_total{outcome="speculative_used"|"speculative_dropped"}`:
  column reads started next to a seek, used because the seek declined or
  dropped because it served.
- `namidb_equality_sidecar_probe_total{outcome="probed"|"memo_declined"}`:
  equality-index probes issued, and capped lookups declined from remembered
  posting lengths.
- `NAMIDB_EQUALITY_SIDECAR_PROBE_CONCURRENCY` (default 8).

### Changed

- `foyer` 0.22.3 -> 0.22.6 (range cache).
- **Minimum supported Rust version is now 1.91** (was 1.85), as `foyer`
  0.22.6 requires. Building from source, including the Python sdist, needs
  Rust 1.91 or newer. The container image builds with Rust 1.91.1.

### Known issues

- The first statement that sees a new value of a filter on a small label,
  where the property index declines the seek for the label's budget, can be
  about 7 % slower than in 3.5.2. The column read that answers it runs next to
  the declined seek and shares the statement's thread with it. Later
  statements with the same filter reuse the kept set and are unaffected.
  `NAMIDB_FILTER_MEMBERSHIP_SEEK_CAP=0` restores the 3.5.2 timing, but it
  turns the property-index route off for every filter.

## [3.5.3] - 2026-11-21

### Added

- **Panic records survive the process.** The server installs a panic hook at
  startup. Release builds abort on panic, and an abort under concurrent search
  load left no message once the container was gone. Every panic now logs
  `panic: <message>` at ERROR with the thread, `file:line:col` and a forced
  backtrace. With `NAMIDB_PANIC_LOG=<path>` set, the hook also appends the
  same record, with a UTC timestamp and the pid, to that file in one
  `O_APPEND` write. Past 16 MiB the file rotates once to `<path>.1`. The
  default hook still prints to stderr. Point the variable at a persistent
  volume that is not emptied at start: a spool directory is not one. A stack
  overflow or an allocation failure aborts without a panic, so it still
  reaches only stderr.

### Changed

- **Selective equality filters resolve through the property index.** A
  search filter (`search.bm25`, `search.vector`, `search.hybrid`) whose
  equality or `IN`
  conjunct is on a property with a RANGE index now builds its membership
  set from that property's equality postings instead of reading the
  filter's column over the whole label. Each candidate is confirmed on its
  current version (unflushed rows, deletes, moved values and a write
  transaction's own rows included), and any other conjunct is evaluated on
  exactly those nodes, so results are unchanged. A selective equality
  filter on a high-cardinality indexed property used to pay a full column
  read for every new value (its cache key is the bound value); it now
  costs one posting lookup and the confirmation of the nodes it admits.
  Numbers keep Cypher equality (`1 = 1.0`); inside a write transaction a
  numeric value takes the column read as before. The route serves a set
  of at most `NAMIDB_FILTER_MEMBERSHIP_SEEK_CAP` nodes (default 4096, `0`
  disables it); a larger posting, or a filter without an indexed equality
  conjunct, keeps the column read and its cross-statement cache. Counted
  by `namidb_filter_membership_seek_total{outcome="served"|"declined"}`.
- **A filtered vector search that its first round under-fills ranks the
  filter's members from the index's codes.** `search.vector` (and the
  dense leg of `search.hybrid`) with a filter the vector index cannot apply
  itself, for example a range on an unindexed property, over-fetches from
  the index and widens up to four rounds before an exact scan of every
  node. When the filter admits more nodes than the exact flat route takes
  but sits far from the query, those rounds found few or none of them and
  the scan of every node ran into the query timeout. After one under-filled
  round, the search now ranks exactly the filter's members from every
  page's RaBitQ codes, re-ranks the best of them with the stored vectors,
  and merges unflushed writes as before: one pass over the codes, whatever
  the members' distance to the query. Scores are exact; a member is missed
  only on an estimate error about four times the codes' stated bound.
  Bases without RaBitQ codes keep widening. `NAMIDB_VECTOR_MEMBER_SCAN_AFTER_ROUNDS`
  (default 1, `0` disables it) sets the round; counted by
  `namidb_vector_member_scan_total`.

### Fixed

- **`namidb_search_index_builds_in_flight` covers the upload and install.**
  A search index base build (a new index's activation, a native-filter
  rebuild, a RaBitQ backfill, a base folded from segments, the full-text
  re-analysis) stayed registered only while it built, so the gauge read 0
  for the seconds its output was still uploading and installing, and an
  idle stop in that window threw the upload away. The registration now
  lasts until the output is installed (or discarded).
- **The int8 cosine scorer's code norm could overflow.** A lane summed
  `i32` squares of the codes, and with every code at -128 (possible in a
  decoded page, never written by the quantizer) it reached exactly 2^31 at the
  largest accepted dimension (1,048,576). Debug builds panicked there and
  release builds scored NaN. The lanes are unsigned now, and results do not
  change for any other input.
- **A path walk into a bound endpoint stops at its deadline.** A
  variable-length pattern that binds its path (`MATCH q = (a)-[*1..10]-(b)`
  with `a` and `b` bound, in its plain, `CALL` subquery and `LIMIT` forms) and
  an `allShortestPaths` that binds its path read the node reached at every
  hop with one point lookup. The walk probed its deadline only every 4,096
  edges, and the lookup on the ranged route (large SSTs) did not probe at
  all, so when each lookup cost milliseconds the query ran for minutes past
  its timeout, and kept a core busy after the client had gone. The point
  lookup now probes the deadline and the cancel flag, so the walk stops
  within one lookup of either.
- **A deadline inside a storage read is a timeout, not a 500.** When the
  query deadline fired inside a batch property lookup (`UNWIND $ids AS i
  MATCH (n:Doc {id: i})`, a key join), the vector search's fresh delta, a
  write's commit or a schema procedure, the error skipped the conversion to
  the executor's timeout. HTTP answered 500 with
  `Neo.TransientError.General.DatabaseUnavailable` and no `code`, and Bolt
  sent the same transient code, which drivers retry automatically. Every
  storage error now goes through that conversion, and both protocols also map
  a storage timeout that reaches them directly to the timeout: HTTP 504
  `timeout` and `Neo.ClientError.Transaction.TransactionTimedOut`. Turning
  the lookups' results into rows now probes the deadline too, so a key join
  over many rows answers close to its timeout.
- **Loops over a list bound in an earlier `WITH` are linear.** UNWIND,
  `reduce`, list comprehensions and `all`/`any`/`none`/`single` copied the
  whole row once per element, and the row still held the list. The work was
  quadratic: `WITH range(1, 20000) AS xs UNWIND xs AS x RETURN count(x)` ran
  out of a 2.6 GB query budget, and a `reduce` over 40,000 items took 13 s
  against 14 ms with the list inline. The expression loops now reuse one scope.
  An UNWIND whose source list nothing later reads moves the list out of the
  row. A list that is still read stays bound on every row as before, and its
  copies are now charged to the memory budget often enough to stop a large
  one within a few rows.
- **A flat vector scan stops near its deadline, and a zero cosine query
  answers at once.** The scan of a label's embeddings decodes a whole SST, row
  group by row group, before its visitor sees the first row, and only the
  visitor probed the deadline, so a flat cosine `ORDER BY ... LIMIT` with a
  3 s timeout got its 504 after about 26 s. The label visit now probes before
  each SST and each row group. A cosine search with an all-zero query vector
  has no answer (cosine is undefined for it, and every candidate was already
  dropped), but it still scanned the whole label to return nothing. It now
  returns no rows without reading anything.
- **A pattern comprehension inside a predicate is `unsupported`.** Only a
  top-level projection item is planned as a pattern comprehension. One nested
  in a `WHERE` (`WHERE size([(n)-[:R]->() | 1]) > 0`) reached evaluation and
  answered 400 `eval_error`, with text about internal operators. It now
  answers 400 `unsupported` (Bolt `Neo.ClientError.Statement.NotSupported`), as
  the same comprehension nested inside a `RETURN` expression already did. An
  `EXISTS` left in a position the planner does not handle answers the same way.
- **A background count seed keeps a full count vector installed beside it.**
  When the exact node counts were not known, a label count started a
  background seed for that label and then reconciled the whole corpus. If the
  reconciliation's complete vector was installed while the seed was finishing,
  the seed could write its own partial counts over it. The counts stayed
  exact, but the next count of another label, or of all nodes, scanned the
  corpus again. The seed now merges into the cell's current contents under its
  lock, so it never replaces or downgrades a vector installed meanwhile.

### Tests

- The vector kernels (int8 navigation scores and norm, RaBitQ rotation, sign
  coding and lookup-table code dot, the tail scorer's int8 dot, the core
  asymmetric dot) are checked against scalar references. The checks cover
  lengths 0 to 2100, every lane-tail class, unaligned slices and mismatched
  buffer lengths. They are bit-exact where the summation order is fixed.
  These kernels are portable Rust with no architecture-specific code.
  CI also runs them on amd64 at `opt-level = 3`, where the compiler
  vectorises them, and logs the x86 features the runner reports.

## [3.5.2] - 2026-11-21

### Changed

- **Background builds yield to queries.** Every background build (the
  Search-LSM base builds behind a vector or full-text index — new
  indexes, native-filter rebuilds after a property index or constraint
  DDL, RaBitQ backfills, the full-text re-analysis —, segment merges and
  node compactions, including the automatic property-index sidecars) now
  runs on build slots and yields while a statement runs. The lower thread
  priority alone (nice +10) only orders threads that compete for the same
  core: under a container CPU quota a build kept running on the other core
  beside the query. At most `NAMIDB_INDEX_BUILD_THREADS` build threads run
  at once (default half the CPUs, at least one), and while a statement runs
  a build works in 4 ms slices at `NAMIDB_INDEX_BUILD_DUTY_PERCENT` of the
  time (default 20; 100 turns yielding off); with nothing running it uses
  the whole CPU. Builds take longer while the engine is busy.
- **`CREATE INDEX` no longer stops writes.** For a property the schema does
  not type yet, the type was inferred by decoding the whole label under the
  writer lock (a minute on 386k rows of 1024-dimension embeddings, every
  write answered `writer is busy` meanwhile). It is now read from one row,
  projected to that property, on the published snapshot before the writer
  lock is taken; the commit re-validates it against the manifest it builds
  on and looks it up again when the property's definition changed in
  between. `CREATE CONSTRAINT … IS UNIQUE` validates existing rows decoding
  only the constrained properties.
- **A schema DDL is never lost to the HTTP request ceiling.** `CREATE INDEX`,
  `CREATE CONSTRAINT` and composite indexes run on a task of their own: when
  the request is cut (408 at the request ceiling, a client that
  disconnects), the statement still reaches its outcome, `SHOW INDEXES` /
  `SHOW CONSTRAINTS` show a committed one, and the server logs it. Before,
  the cut request dropped the statement with nothing committed.
- **Interrupted rebuilds resume soon after a restart.** When a namespace
  opens with maintenance work already due (a base rebuild a restart
  interrupted, a RaBitQ backfill, a `BUILDING` index, a full-text
  re-analysis), the first maintenance pass runs 20 s after the open instead
  of one maintenance interval (300 s by default) later; with no writes,
  nothing else triggered it.
- **A write no longer turns the next full-text search into a corpus scan.**
  Until the memtable was flushed (about 30 s), any unflushed document of an
  indexed label made `search.bm25`, the text leg of `search.hybrid` and the
  filtered variants scan every node of the label (seconds per query on a
  large label, under a steady write load every query). The index now
  serves, with the unflushed documents merged in: the index's versions of
  rewritten, deleted or relabeled documents are dropped, the corpus
  statistics (document count, average length, document frequencies) are
  corrected for both sides, and each unflushed document is scored, and its
  native filter values checked, from its memtable values. The answer is
  exactly the scan's, ids and scores, also inside a transaction that sees
  its own writes. Past `NAMIDB_SEARCH_FRESH_TEXT_MAX_DOCS` unflushed
  documents of the label (default 5 000), or when one changes a `prefix*`
  expansion, the read still takes the exact scan; an overflow is counted
  (`namidb_search_text_fresh_total{outcome="overflow"}`), logged once per
  snapshot, and requests an early flush, which restores the native route.
- **A write no longer makes the next filtered search re-read the label.**
  The set of nodes a property filter admits was cached per snapshot, so
  every write invalidated it and the next filtered `search.vector`,
  `search.bm25` or `search.hybrid` re-read the filter's columns of the whole
  label. The set is now cached per flushed corpus and patched with the
  unflushed rows, evaluated on their memtable values
  (`NAMIDB_FILTER_MEMBERSHIP_FRESH_MAX_ROWS`, default 50 000).
- **A flush or a compaction no longer makes the next filtered search
  re-read the label.** The flushed corpus's filter set was recomputed from
  the filter's columns of the whole label whenever a flush or a compaction
  published a new manifest (seconds on a large label, every 30 s under a
  steady write load). The set now carries across manifests: a flush
  re-evaluates the ids of the new SSTs' rows on their newest version, a
  compaction of rows the set reflects keeps it, and a compaction that also
  merged unseen rows re-evaluates those plus any member it may have
  dropped with a tombstone. It is recomputed after a restart, a fencing or
  a schema, label or index change, and for a snapshot older than every
  kept set. Counted by `namidb_filter_membership_total{path}` (`reused`,
  `carried`, `patched`, `recomputed`).
- **Filtered and new-query search latency.** On a 386k × 1024
  production-shaped synthetic namespace with 20–40 ms simulated store
  latency, a never-seen hybrid search with a property filter on a
  non-indexed boolean went from 17 s to 1.4 s (repeat: 7.2 s to 0.7 s), an
  unfiltered BM25 k=20 query from 8.9 s to 1.3 s and a hybrid search joined
  to its parent nodes from 13.9 s to 1.5 s. Results are unchanged.
  - **MaxScore for BM25.** Query terms are split into essential and
    non-essential by their per-block score bounds; documents are discovered
    only from the essential terms, and the non-essential posting blocks a
    surviving candidate needs are fetched in batches that grow after the
    first one sets the score threshold. Every FT4 segment uses
    it, including deltas and multi-segment generations, which previously
    always took the exhaustive scorer. `NAMIDB_TEXT_MAXSCORE=0` restores
    the block-max window scorer.
  - **Coalesced posting reads.** Posting blocks are fetched as a few large
    reads instead of one request per block, each block served from the range
    cache when already cached. Before scoring, every query term's whole
    posting list (when at most 1 MiB) or first read-ahead window is read in
    one round, so a many-term query no longer pays one round trip per term
    window (`NAMIDB_TEXT_FIRST_ROUND=0` turns this off).
  - **Full-text metadata warmed at open.** Opening a namespace now also
    loads each full-text segment's term dictionary, document table and
    version table into the range cache, then the head of each posting list
    in descending document frequency (checksum-validated, together at most a
    quarter of its memory budget; `NAMIDB_TEXT_METADATA_PREFETCH=0` turns
    it off), so a new query reads mostly its remaining posting blocks and
    rows. With the NVMe tier on, the warm-up's coalesced reads (and the
    vector code tier's) are also kept on the device as whole spans (their
    small blocks alone stay in memory only), so after a restart they are
    served locally.
  - **The BM25 scorer yields.** Its scoring loops hand the worker back
    every few thousand documents, so a long scoring loop does not hold back
    the other leg of a hybrid search or other tasks on that worker.
  - **Filter membership.** A search `filter:` on properties the search index
    cannot apply natively is resolved once per statement by a column-only
    scan of the filtered properties and shared by both legs of a hybrid
    search. It is cached across statements for the same node data, keyed by
    the resolved filter including bound `$param` values
    (`NAMIDB_FILTER_CACHE_MAX_BYTES`, default 64 MiB). The BM25 widening loop
    and the vector rescore drop non-members before reading any record, and
    the first round of both legs is sized from the filter's selectivity
    instead of a fixed ×8. Statements with staged writes are not cached.
  - **Hybrid leg depth.** `search.hybrid` asks each leg for `max(k, 40)`
    candidates with RRF fusion (measured top-k overlap with the previous
    `8 × k` default: 1.0 at k=20, 0.9975 at k=40, 0.986 at k=200) and keeps
    `8 × k` for linear fusion, whose min-max normalisation depends on depth. A new
    `depth` option sets it explicitly; `k_dense` / `k_sparse` still override
    each leg.
- **Index lookups no longer hydrate a wide posting.** An equality or range
  predicate on an indexed property that matches a large share of its label
  took the index and resolved every matching node by id — over a 386k-node
  label, a value matching 38k nodes ran past the 30 s timeout where the
  column scan takes 2–6 s. The numeric range route now takes the index only
  for windows up to 1/100 of the label (was 1/8), and the planner keeps the
  scan instead of a posting lookup when the property's distinct-value
  estimate predicts more than 1% of the label per value. Selective lookups
  (`{id: …}` and the like) still seek, and so does a bare `LIMIT` over the
  predicate, which confirms only the first rows of the posting.
- **Graph neighbourhood statements answer in about a second.** A statement
  that expands each of many seed nodes in a correlated subquery
  (`UNWIND $ids ... CALL { WITH n OPTIONAL MATCH (n)-[r]->(m) ... LIMIT $per }`,
  the shape a graph explorer issues) ran the subquery for one seed after the
  other, read the relationship types of an untyped pattern one after the
  other, and re-opened edge SST readers on every lookup once their fence
  indexes outgrew the small per-snapshot cache. Over 800 seeds and ten
  relationship types that took 6 s warm and timed out cold. Now:
  - correlated subqueries whose per-row work is bounded (single-hop
    expansions, lookups by id, filters, projections, limits, per-row
    aggregation) run up to 64 rows at a time (`NAMIDB_APPLY_CONCURRENCY`, 1
    restores the serial loop); the output is the same rows in the same order;
  - the relationship types of an untyped pattern are read concurrently;
  - opened edge SST readers are shared by every snapshot of the process
    (`NAMIDB_EDGE_READER_CACHE_MAX_BYTES`, by default 1/32 of the cache
    budget, at most 64 MiB);
  - a limited single-hop expansion to an unlabelled endpoint that only needs
    its identity proves the existence of as many endpoints as the limit asks
    for, then doubles the window only on a shortfall, instead of 512 at once;
  - that existence proof no longer hydrates every endpoint when node SSTs
    overlap (any update rewrites nodes into a newer SST) or the memtable
    holds nodes: each id is resolved at its newest version from the bloom
    filters, label sidecars and node locators, and only what they cannot
    settle (an unlabelled node, a tombstone, a node in the memtable) is
    read.
- **Faster namespace open.** The writer claim runs alongside the memtable
  recovery instead of before it, WAL segments are read ahead in parallel,
  and the metadata prefetch also opens every edge SST reader and bloom
  filter. Each open logs its phases (`opened namespace writer`).
- **`SET n.a = ..., n.b = ...` writes the node once.** Consecutive property
  assignments to one node in a SET clause now produce one full-record write
  instead of one per assignment, halving the log and memtable bytes of a
  two-property update of a node that carries large vector or text
  properties. Each right-hand side still sees the assignments before it.
- **Maintenance yields the CPU to queries.** Compaction merges and search
  index builds run on dedicated threads at a lower scheduling priority
  (`NAMIDB_BACKGROUND_NICE`, default 10; 0 keeps the normal priority), so a
  query gets the CPU first while a merge or build runs.

- **`search.hybrid` fusion options are validated together.** `alpha` (the
  vector leg's weight in the linear blend, `[0, 1]`) now selects
  `fusion: 'linear'` when `fusion` is omitted; it was silently ignored by the
  default RRF before. `alpha` with `fusion: 'rrf'` and `rrf_k` with
  `fusion: 'linear'` are rejected; a non-string `fusion` is rejected instead
  of falling back to RRF; and every option error, an unknown `fusion`
  included, is raised before either leg runs. The README documents both
  modes, including the per-leg min-max normalisation of `'linear'`.
- Vector bases written before this release are rebuilt once, through the
  existing memory-gated, one-at-a-time base rebuild, after a query first
  opens them. Until the new base installs, the old one serves through its
  int8 pages.
- **Procedure options are checked strictly.** `search.bm25` rejects unknown
  keys with the list of valid ones, like the other `search.*` and `algo.*`
  procedures; giving both `text_property` and `text_properties`, or a
  non-string `fusion`, is an error.
- **Whole-graph grouped counts no longer enumerate paths.** `count(*)` /
  `count(x)` grouped by one node of a linear chain (`MATCH (d:Doc)<-[:R]-(x)
  RETURN d.title, count(x) ORDER BY ... LIMIT 5`, a per-document section
  count, a three-hop grouped count) is now folded from each edge type's live
  edge list as path counts per node, instead of building one row per path and
  grouping them. Endpoint labels and existence are proven exactly as the
  traversal proved them, so the result is unchanged; property-based
  differential tests compare it with the naive plan over randomized graphs
  with deletes, self-loops, multi-label nodes and unflushed edges.
  `NAMIDB_PATH_COUNT=0` turns the rewrite off. The fold's working state
  (edge lists, per-node path counts) is charged to the query's memory
  budget, so a count over a graph larger than the budget fails with a
  memory error instead of growing past it. Aggregations that only
  `count`/`sum` now fold each group as rows arrive rather than retaining
  their input.
- **Anchor choice no longer depends on how the pattern is written.**
  `MATCH (x)-[:R]->(d:Doc {code: $c})` plans like
  `MATCH (d:Doc {code: $c})<-[:R]-(x)`: an unlabelled source is costed as the
  whole graph, so an indexed pin on the other side anchors the walk. A
  variable-length hop toward a pinned node (`(x)-[:R*1..2]->(d:Doc {code:
  $c})`) and a pin on a property without an index (a filtered scan of the
  pinned label) anchor the same way when cheaper.
- **`shortestPath` between two bound nodes is faster.** The
  meet-in-the-middle search expands the side whose next level reads fewer
  adjacency entries, reads a level's adjacency lists concurrently (order
  preserved), and hydrates the path's interior nodes in one batched read
  instead of one uncached point read each — a single interior node of a
  corpus with large text and embedding properties used to cost seconds.

### Added

- **Accent-insensitive full-text search.** New full-text indexes, the flat
  `search.bm25` scan and the `bm25()` scalar fold text and queries the same
  way (Unicode NFKD, combining marks removed, case folded, plus `ß`, `æ`,
  `œ`, `ø`, `ł` and similar letters), so `pension` finds `pensión`. CJK,
  Hangul and kana are unchanged. `CREATE FULLTEXT INDEX ... OPTIONS
  {analyzer: 'exact'}` (or `indexConfig: {`fulltext.analyzer`: 'exact'}`)
  keeps the previous lowercase-only matching; unknown options are errors.
- **Existing full-text indexes are migrated in the background.** An index
  created by an earlier release keeps its analyzer, and queries against it
  are analyzed the same way, until a background rebuild swaps in the folded
  index with one commit:
  - the rebuild runs in a task of its own beside the compaction worker, one
    per process at a time: L0 merges, delta consolidations and other base
    builds keep running during it, and the orphan sweep keeps every object
    younger than the rebuild;
  - writes to the index's documents during the rebuild are re-tokenized by a
    catch-up delta that reads only the documents they touched, and is
    installed with the new base, so a namespace that keeps writing still
    migrates (the last, short catch-up runs under the writer lock);
  - while it runs it and every other base build share the index-build memory
    budget (half each), and the corpus scan returns the pages it has read to
    the kernel, so its resident memory stays near the budget instead of
    growing by the size of the node SSTs;
  - a pre-folding index waiting for its rebuild gets no base rebuild with
    the old analyzer (a 3.4.x FT3 base is migrated to FT4 by the same
    rebuild, not twice);
  - after five failed attempts the process stops retrying that index until
    restart and lets routine maintenance rebuild it with its old analyzer.
  `NAMIDB_TEXT_REANALYSIS=off` disables it. Releases 3.4.3 to 3.5.1 open the
  new data; they serve a folded index by exact scan until their next flush
  rebuilds it with their own analyzer (checked by
  `tests/compat/old_binaries_open_new_data.sh`).
- **Automatic property indexes.** A read whose search filter or `WHERE`
  equality/range had to scan a label because the property has no index now
  queues an ordinary property index for it in the background: one build at a
  time, at most `NAMIDB_AUTO_INDEX_MAX_PER_NAMESPACE` (default 8) per
  namespace, only for labels with at least `NAMIDB_AUTO_INDEX_MIN_NODES`
  (default 10000) nodes. They are listed by `SHOW INDEXES` as
  `auto_index_<label>_<property>`; an explicit `CREATE INDEX` on the same
  property adopts it. A string or boolean property of a label that carries a
  vector or full-text index is never indexed automatically, because that
  would rebuild the search index; those cases are logged and counted
  (`namidb_auto_index_total{outcome="skipped_search_rebuild"}`).
  `NAMIDB_AUTO_INDEX=0` turns the feature off. The marker is an optional
  manifest field: 3.5.1, 3.5.0 and 3.4.3 open such a manifest and see a plain
  index.
- **`search.vector` takes an index name**: `{index: 'name', query, k}` in the map
  form, or the positional `search.vector(indexName, k, queryVector [, {ef,
  filter}])` of `db.index.vector.queryNodes`. An unknown option, a missing
  argument or a wrong argument type answers with the accepted forms, and
  common spellings from other APIs (`vector`, `top_k`, ...) name the option
  they mean. The options map of `db.index.vector.queryNodes` rejects unknown
  keys too.
- **`CALL search.vector|bm25|hybrid(...) YIELD *`** (and `db.index.vector.queryNodes`) binds `node` and `score`; other procedures answer `YIELD *` with an error asking for the column names.
- **`NAMIDB_PREOPEN_NAMESPACES`** (multi-tenant): a comma-separated list of
  namespaces the server opens in the background as it starts, so their
  writer claim, recovery and metadata prefetch happen before the first
  request instead of during it. A name with no data is skipped, never
  created.
- `bench/mixed_concurrency.py`: a mixed read workload of 18 query shapes
  (BM25, vector, hybrid, search-then-filter, anchored 1-3 hop traversals,
  GraphRAG chains) at increasing concurrency, reporting throughput,
  percentiles, errors, `Retry-After` coverage and peak RSS; it can also
  write a synthetic corpus of the shape it expects.
- `bench/rollback_compat.sh`: opens data written by a new server with older
  release binaries (reads compared, a write accepted) and back.

- **RaBitQ navigation for vector bases.** A vector base now carries a
  1-bit RaBitQ code per row (codes plus three factors: 140 bytes at
  1,024 dimensions instead of the 1,044-byte int8 row). A query scores the
  probed pages from these codes, picks candidates with the estimator's
  error bound, and re-ranks them with the exact `f32` rows in two waves
  (the best estimates first, then only candidates whose bound still reaches
  the exact `k`-th score), so scores stay exact. Bases with the section
  probe at least 128 pages instead of 64. On a 386k × 1024
  production-shaped synthetic namespace overlap@10 is 0.987 (int8 at its
  default: 0.984); on a harder anisotropic set 0.976 (int8: 0.938), with
  lower cold latency than int8. The code tier is about 1/7.5 of the int8
  tier's memory and counts against `NAMIDB_CACHE_MAX_BYTES` like any cached
  range. See `docs/architecture/object-native-storage.md`.
- When a namespace opens, the metadata prefetch also warms each vector
  base's RaBitQ code, id and filter blocks into the range cache (within
  half of its RAM budget), with a few 8 MiB ranged reads.

### Compatibility

- The RaBitQ section sits between the exact pages and the footer of the
  same `NAMIVG05` object, behind a fixed 32-byte locator. The footer,
  trailer, manifest and sidecars are unchanged, and 3.5.1, 3.5.0 and 3.4.3
  read bases written by this release through their int8 pages. Rolling
  back needs no action and does not trigger rebuilds.

### Fixed

- **Concurrent vector searches no longer run one at a time.** A vector
  search sizes how many pages it fetches per round trip (navigation batches
  and rerank waves, up to 64 pages) from the shared search workspace, and
  reserves that much for its whole run. It sized them against the entire
  pool, so one search reserved nearly all of the default 256 MiB pool of a
  2-CPU server, and 258 MiB (a quarter, once the 64-page cap applied) of the
  1 GiB pool on 8 CPUs. Every other vector or hybrid search queued behind
  it while the CPUs were idle. Most reservations waited (78-81% on 2
  CPUs, 43% on 8), and an 8-CPU server used under two of its cores.
  Batches beyond one page are now sized against one search's share of the
  pool: the capacity divided by the default read concurrency (two per CPU,
  at least four), so every admitted read can hold its share at once. A
  search whose single-page plan is larger than its share still runs with
  that plan, within the whole pool, as before. Only the number of round
  trips changes; hits, order and scores are identical. With
  `bench/mixed_concurrency.py` on a busy machine (so the numbers are
  noisy): on 2 CPUs the mixed workload went from 12.7 to 17.0 q/s at C=4
  and from 11.3 to 19.7 q/s at C=16, and vector-only from 4.4 to 6.9 q/s
  at C=4 and from 4.4 to 7.0 q/s at C=16 (medians of three alternating
  runs), with no reservation waiting (78% before). On 8 CPUs the mixed
  workload went from 21.6 to 30-44 q/s at C=16, from 24.4 to 38-43 q/s at
  C=32 and from 18.5 to 41-44 q/s at C=64. Single-stream throughput and
  per-shape latency are unchanged within the noise.
- **Warm-up span reads share in-flight fetches and skip cached blocks.**
  The open-time warm-ups (the vector code tier, and the coalesced reads of
  the full-text metadata) read their blocks in large spans, and a cold span
  bypassed the range cache's single-flight: overlapping warm-ups of one
  segment each issued their own span GET, a query missing the same blocks
  meanwhile fetched each one separately, and the vector code tier
  downloaded blocks already cached as blocks again. Each block now goes
  through the cache's single-flight read, and its fetch is one shared GET
  of the span (kept as a span entry on the NVMe tier as before), issued
  only if a block actually misses. In the tests: overlapping warm-ups of
  one segment went from 8 span GETs to 1, a warm-up of cached blocks from 1
  to 0, and a warm-up racing a query over 64 blocks from 65 GETs to 1.
- **`CREATE INDEX` and uniqueness constraints no longer stop search on the
  label.** An equality index or constraint on a Bool/String property of a
  label with a vector or full-text index changes the indexes' native-filter
  set. That retired their generations outright: every `search.vector`,
  `search.bm25` and `search.hybrid` on the label then scanned it (or failed
  with `index_building` past the scan budget) until both indexes were rebuilt
  from scratch, minutes on a large label. Now the serving generations stay:
  - the DDL re-signs them in place (no second generation is started),
    so they keep answering every query, and writes keep reaching them; a
    filter on the new property is applied as a residual until the rebuild;
  - one background base rebuild, through the usual memory-gated path with
    progress logs and `/v0/health`, adds the new filter and swaps in
    atomically; a restart resumes it, and the old segments go to the orphan
    sweep;
  - `SHOW INDEXES` keeps the index `ONLINE` at 100% and shows the rebuild in
    `migrationPercent`;
  - a constraint that removes a property from the filter set needs no
    rebuild, and a filter whose values exceed the per-segment distinct cap
    is recorded as omitted instead of requesting rebuilds forever.

  If you roll back below 3.5.2 while a filter rebuild is in flight, search on
  that index falls back to a scan until the rebuild finishes on 3.5.2. Wait
  for `SHOW INDEXES` to show `migrationPercent` null before downgrading.
- **Cold top-k hydration reads only the records it needs.** Hydrating a few
  hundred search hits rounded each scattered node record up to a 256 KiB
  cache page, sixteen at a time, and probed each node SST's record index one
  after the other. Scattered batches now read their exact ranges
  concurrently, and the SSTs are probed eight at a time.
- **Reconciling a large full-text top-k takes fewer round trips.** The
  search version table was probed 64 pages at a time, one batch after
  another; at k=300 that is hundreds of 24 KiB pages. Four batches now run
  at once.
- **A full-text index built by 3.4.x keeps serving after the upgrade and is
  migrated in the background.** Such an index can have a base in the format
  before FT4. The first 3.5 flush that touched its label appended an FT4
  delta, and no reader accepted that mix: every `search.bm25` and
  `search.hybrid` scanned the label instead (running into the query timeout
  on a large one), `SHOW INDEXES` reported the index `BUILDING` at 0%, and
  the base rebuild that repairs it waited for gigabytes of deltas. Now:
  - the old base and its FT4 deltas are searched together natively, with
    BM25 statistics over the whole snapshot, so the answers and scores are
    exactly those of a rebuilt FT4 base;
  - every such base (also one with no deltas) is rebuilt as FT4 by the next
    compaction pass, one base build at a time under the usual memory
    admission, and any other index generation that only a scan could serve
    is rebuilt the same way, whatever its delta debt; the rebuilt base is
    readable by 3.4.x and 3.5.x engines alike;
  - `SHOW INDEXES` reports such an index `ONLINE` and shows the migration in
    a new trailing column, `migrationPercent` (null when no migration is
    pending); `BUILDING` is reported only for an index that cannot serve yet,
    with a percentage that moves;
  - an index left `BUILDING` (also after a restart, or with no writes since)
    is always scheduled for its build, and base builds log their start,
    every 10%, and their end with the index name and elapsed time;
    `/v0/health` lists them under `search_builds_in_flight` and `/v0/metrics`
    exports `namidb_search_index_build_percent`;
  - a search over an index that is still `BUILDING` scans at most 50 000
    nodes of the label (`NAMIDB_SEARCH_BUILDING_SCAN_MAX_DOCS`, 0 for no
    bound) and otherwise fails at once with a retryable `index_building`
    error (HTTP 503) naming the index, its state and progress, instead of
    waiting for the query timeout.
- **Backups of large namespaces no longer fail on long object reads.** A
  snapshot copy read every object as one GET, throttled by the upload behind
  it, so a multi-GB SST kept a single request open for minutes. The object
  store client's per-request timeout cut it every 30 seconds, and the client's
  body retries share one budget per object, so the object, and the whole
  backup with it, failed after about three minutes of streaming; the retry
  then started from zero. Objects larger than one part are now read as 8 MiB
  ranged requests, each read completely and retried on its own (up to six
  attempts, pinned to the object's ETag), and a failed object is logged with
  its path, size and elapsed time.
- **A retried backup resumes.** `POST /v0/admin/backup` with `force` (how a
  retry into the same destination is sent) keeps the destination objects a
  previous attempt already finished, matched by path and size, instead of
  copying the whole snapshot again. Restores still replace everything.
- **Full-text search uses its block-max scorer on a complete first delta.**
  A full-text index whose only segment is the generation's first delta (the
  index built by flushes, never consolidated into a base) was not recognised
  as holding the whole corpus once any later flush had touched no indexed
  text (an embedding backfill, writes to other labels). Every `search.bm25`
  and every sparse leg of `search.hybrid` then took the exhaustive scorer,
  decoding every posting of every query term, frequent terms included. Such a
  segment, and a base followed by such proven-empty flushes, now serve from
  the block-max exact top-k, with identical results.
- **Full-text scoring does far less work per posting.** Each posting block
  created and released its own decompression context (a fresh allocation and
  release of its window every block); every posting allocated a list of its
  token positions, although only terms inside a phrase need them; and the
  scorer re-measured its working set by walking every decoded posting of
  every query term after each scored document. Blocks now decompress through
  one reused context per thread, positions are kept only for phrase terms,
  and each block's size is measured once when it loads. Scores and results
  are unchanged.
- **A low-degree hop over many rows resolves its endpoints together.** An
  Expand proved the target label of, or hydrated, each input row's
  endpoints on their own, so joining every row of a ranked search to its
  parent node (`CALL search.hybrid(...) YIELD node MATCH (p:P)-[:R]->(node)`)
  paid a few dependent store reads per row. For a single hop whose
  adjacency is already read ahead per window of input rows, the endpoints of
  the whole window (up to 4,096) are now resolved in one call; the rows are
  unchanged.
- **Full-text posting lists are read ahead.** Postings of all query terms
  are consumed together in document order, so each term fetched its posting
  list one cache page at a time, each fetch a dependent object-store round
  trip. A term whose next block is not resident now reads its following
  contiguous blocks in the same request (up to 1 MiB per term and 8 MiB per
  query, held in the search workspace reservation); blocks the block-max
  scorer then skips are dropped unread.
- **Full-text dictionary lookups run concurrently.** Each query term's
  dictionary block was fetched after the previous one, one object-store round
  trip per term before the first posting was read.
- **The dense leg of `search.hybrid` no longer loads its candidates.** It
  loaded every one of its `8 × k` vector candidates in full (properties,
  text and embedding) although only the fused top `k` are returned and those
  are loaded again; the cost grew linearly with `k`. Candidates are now
  carried as identity and score, and only the fused results are loaded.
- **Filtered search answers selective filters without widening.**
  `search.bm25` and `search.hybrid` with a `filter` the full-text index cannot
  apply natively widened a ranked prefix, loading every candidate to test the
  filter, up to 65,536 candidates and then a scan of the whole corpus; a
  one-value equality on a property without an index ran into the query
  timeout on a few hundred thousand documents. A filter that admits at most
  4,096 nodes (found through a property index, or a scan of the filter's own
  property columns that stops as soon as the filter proves broad) is now
  answered by scoring exactly those nodes with the index's corpus-wide
  statistics. Broad filters keep the widening route, which still returns
  exactly `k` matching rows or all of them, and are recognised as broad from
  an id-ordered prefix of the label when its node runs overlap (the bounded
  column scan could not stop early there). Results equal the exact scan's.
- **Concurrent reads run concurrently.** A 2-CPU server ran about one
  query at a time: four concurrent clients each waited about four times the
  single-query latency, and from eight clients on the read gate turned
  queries away with 503 after five seconds. Profiles showed the CPUs mostly
  idle, the work stuck in four places:
  - **glibc's allocator.** The official image limited glibc to two arenas
    (`MALLOC_ARENA_MAX=2`) and set `MALLOC_TRIM_THRESHOLD_`, which also froze
    glibc's mmap threshold at 128 KiB. Every query thread fought over two
    arena locks, and every buffer of 128 KiB or more (pages, postings,
    zstd contexts) became an mmap/munmap pair plus page faults under the
    process-wide mm lock; system time was about as large as user time. The server
    binary now allocates through mimalloc (per-thread heaps, freed pages
    returned on a short delay, `mi_collect` on memory-pressure reclaim), and
    the image no longer sets `MALLOC_TRIM_THRESHOLD_`.
  - **The blocking-pool queue lock.** A `file://` store read every range in
    two blocking-pool hops (open, then read), and each hop takes Tokio's
    single blocking-pool mutex from an async worker. With a few hundred
    range reads per query the two async workers of a 2-CPU server spent
    most of their time waiting for that mutex. Ranged reads are now one
    `pread` on dedicated I/O threads fed by small per-group queues
    (`NAMIDB_LOCAL_IO_THREADS`), with metadata, ETag and preconditions
    identical to `LocalFileSystem`.
  - **A fixed 256 MiB search workspace.** Every concurrent BM25/vector
    search reserves its scoring workspace from one shared pool; on an
    8-CPU server a third or more of the searches queued on it while CPUs
    were idle. The default now grows with the CPUs: 128 MiB per CPU, at
    least 256 MiB (unchanged up to two CPUs), at most 2 GiB and an eighth of
    `NAMIDB_MEMORY_MAX_BYTES`, and the official image no longer pins it to
    256 MiB. `NAMIDB_SEARCH_WORKSPACE_MAX_BYTES` still overrides it.
  - **Admission.** At most `max(4, CPUs)` reads ran and the rest were
    refused after 5 s, without `Retry-After`. Reads now default to two per
    CPU (counted from the container's CPU quota) and wait in a fair queue
    for request memory, a slot and then execution memory headroom (the
    process below its ceiling and room in the shared query working-memory
    pool) instead of being refused on one resident-set sample. One deadline
    set when the request arrives covers all of it:
    `NAMIDB_QUERY_ADMISSION_WAIT_MS` (30 s), capped at half the read
    timeout (15 s by default). After it: 503 with `code: "overloaded"` or
    `"memory_pressure"` and `Retry-After`. Every overload refusal now
    carries `Retry-After`. The read timeout now counts from the request's
    arrival, so queueing plus execution never exceeds it and a client or
    proxy that waits for the read timeout hears back first. A Bolt
    statement inside an explicit transaction checks memory once and never
    waits (the transaction holds the writer); an auto-commit RUN's wait
    ends on `RESET` or disconnect.
  The async runtime uses one worker per CPU the cgroup grants and keeps
  idle blocking threads for 60 s instead of 10 s. Measured with
  `bench/mixed_concurrency.py` on a 2-CPU / 6 GiB container over a local
  store of about 8 GB: at 16 concurrent clients, 1.98 to 8.44 queries/s and
  31% to 0% errors; at 64 clients, 82% to 0% errors; peak RSS under 2 GiB.

- **`shortestPath` no longer steps through a deleted node.** A dangling
  edge whose endpoint was deleted (older data, or the embedded
  `tombstone_node` API) could make the bidirectional search return a path
  through a node that no longer exists. The returned path's interior is now
  proven to exist; a dead node is excluded and the search re-run.
- **Zero-hop variable-length matches read every property they return.** In
  `MATCH (x)-[:R*0..2]->(d:Doc) WHERE d.k = 3 RETURN x.name`, the zero-hop
  row binds `d` to `x`'s own node, but `x`'s scan decoded only the columns
  read through `x`; a property read only through `d` (or the other way
  round) came back NULL, so filters on it dropped rows or returned NULLs.
  The two ends of a variable-length hop that can match at zero hops
  (a minimum of 0 or a parameter) now decode the union of their columns.

## [3.5.1] - 2026-11-18

### Fixed

- **`search.hybrid` hydrates its fused results in one batch.** It looked up
  each fused hit on its own, so every hit found only by the full-text leg
  cost a separate walk over the label's node runs; on a cold cache a top-10
  over a few hundred thousand documents exceeded the query timeout while
  each leg alone answered in seconds. The results are unchanged.
- **Presence counts no longer read property values.** `count(n.p)` and
  `WHERE n.p IS NOT NULL ... count(...)` on a label the count ledger had not
  seeded yet scanned the label with the property projected. With overlapping
  node SSTs that scan kept every matching row, vector included, until the
  newest version of each node was known, and the background seed that ran it
  had no memory budget: one count over a few hundred thousand embedded nodes
  could hold gigabytes. The seed now merges the memtable and node SSTs by id
  and keeps only (id, version, present) per row, read from the property
  pages' row state, column validity, or a skipping walk of the schemaless
  cells. Its working set is reserved from the search workspace; when it
  cannot answer within it, the seed gives up and the count runs as a scan
  under the query's own memory budget. A label count seeds only the label,
  not every vector-indexed property on it. Measured on 386k nodes with
  1024-dimension embeddings and overlapping SSTs: the first
  `IS NOT NULL` count peaked at 0.6 GB resident instead of 2.5 GB, and later
  counts answer in under 10 ms.

### Changed

- **Vector bases are partitioned by k-means.** The clustered vector base split
  every node into equal-count slabs along one principal direction. In 1024
  dimensions such slabs scatter a query's true neighbours over many leaves,
  so ranking leaf centroids could not find them and a wider `ef` helped only
  slowly. Cosine and Euclidean bases now split each node by nearest centroid
  of a k-means model (k-means++ seeding, spherical for cosine) trained on a
  bounded hash sample of at most 8192 rows, with up to 64 children per node;
  the rows are assigned in one streaming pass, within the same build memory
  budget. Dot-product bases keep direction splits. The file format is
  unchanged, so earlier releases read the new bases.

  Every cosine or Euclidean base written before this release is rebuilt once
  by the background compactor, from its own segments and within the same
  input bound as any vector rebuild; queries are served from the old base
  until the new one is installed. Measured on 386k 1024-dimension
  embeddings at 6 GiB / 2 CPU: recall@10 against exact search of new query
  vectors went from 0.70 to 0.975 at the default `ef` and from 0.86 to 0.981
  at `ef: 400`; a warm top-10 took 97 ms at p50. The one-time rebuild took
  4.4 minutes, peaked at 2.5 GB resident and 4.8 GB of spool, and all 98
  queries issued during it succeeded.

- **Opening a namespace no longer scans data.** 3.5.0 seeded the count
  ledger of every vector-indexed label when a namespace opened, which read
  every page of its vector property (about 1.5 GB for 386k 1024-dimension
  embeddings) while the first queries after a start or wake waited for the
  same object store. The ledger is now seeded on the first count that needs
  it; a seed nobody is waiting for reads at low priority, two ranges at a
  time, and yields the store to queries. `NAMIDB_COUNT_SEED_ON_OPEN=1`
  restores seeding at open.

- **Faster first queries after a start or wake.** When a namespace opens,
  the engine now reads in the background what its first queries would
  otherwise fetch one round trip at a time: node SST footers, every vector
  and full-text index's segment metadata (centroid and routing levels,
  dictionaries) and the upper levels of each exact node-record index. It
  reads metadata only; `NAMIDB_PREFETCH=0` disables it. Opening a clustered
  vector base reads its header, trailer and footer in one round trip instead
  of three, search objects, which are never rewritten, are stat'ed once per
  process instead of once per query, and claiming the writer on open reuses
  the manifest it just loaded. Base rebuilds run one at a time per process.

- **Vector queries read less and wait less on object storage.** Navigation
  pages and the index pages of point lookups are cached as whole blocks and
  the rows of the exact re-rank in 16 KiB pages, instead of rounding every
  read up to a 256 KiB cache page. A query reads its navigation pages in one wave of up to 64 and
  its re-rank rows in one wave of up to 64 pages, instead of waves of 16 and
  8. Measured on 386k 1024-dimension embeddings at 6 GiB / 2 CPU with 20 to
  40 ms of injected object-store latency, top-10 with node properties: a
  warm query took 277 ms at p50 instead of 485 ms, and the first query
  after a restart, including opening the namespace, 0.94 s at p50 instead
  of 1.3 to 2.6 s.

- **The persistent range cache survives a restart.** Its keys named the
  object store by a per-process counter, so a restarted engine never found
  what the previous process had written to disk. Keys now name the store by
  what it addresses. Entries smaller than 64 KiB are cached in memory only
  instead of not at all: with the disk tier on, every block and re-rank read
  missed the cache. The cache opens when the server starts rather than on
  the first query, and no longer keeps a tombstone log, whose page-by-page
  replay delayed the first query after a start by 1.4 s on an 8 GiB device.
  With an 8 GiB disk tier in the measurement above, the first query after a
  restart took 0.82 s at p50 and a warm query 262 ms.

- **Vector queries probe at least 64 leaves.** The clustered vector base
  probed `ef / 4` leaves with a floor of 24, which found a document's own
  embedding in about 86% of self-queries on real text embeddings at the
  default `ef`. The floor is now 64, which found it in all of them. A warm
  top-10 costs about 30 ms more on 386k 1024-dimension vectors.

## [3.5.0] - 2026-11-18

### Changed

- **Label and presence counts are answered from metadata.**
  `MATCH (n:L) RETURN count(n)`, `MATCH (n:L) WHERE n.p IS NOT NULL RETURN
  count(n)` and `MATCH (n:L) RETURN count(n.p)` read an exact per-label,
  per-property presence ledger kept by the writer instead of decoding the
  label. The ledger is seeded in the background when a namespace opens (for
  labels with a vector index, and their vector properties) or on the first
  such count, rolled forward over the commits
  that land while it is seeded, and kept exact at every commit and flush.
  Other predicates still take the exact path, and a count the ledger cannot
  prove exact never comes from it.
- **Unindexed writes are searched without scanning them.** Vector search
  keeps an int8 code of every unflushed embedding of an indexed property,
  maintained at commit. A query bounds each one's exact score from its code
  and decodes and scores in f32 only those that can still reach the top-k;
  it no longer decodes the whole unflushed tail, nor asks the index for
  `k + tail` candidates. Flushed vector deltas get the same treatment: an
  int8 code of each row is kept resident (64 MiB per process by default,
  `NAMIDB_VECTOR_CODE_CACHE_BYTES`, cleared under memory pressure; codes in
  use are never evicted to admit others, and the first query of a delta
  builds its codes during the exact scan it runs anyway), and only the pages
  holding rows that can reach the top-k are read and scored. Hits and scores
  are unchanged: every returned score is still the exact f32 score, and the
  same rows win.
- **Vector search re-ranks by reading single rows.** The exact f32 pages
  and the navigation pages of a vector base are now written uncompressed
  inside standard zstd frames (raw blocks), so a query reads just the
  candidate rows it re-ranks instead of decompressing every probed page
  whole. Each row read this way must agree with the checksummed int8 code
  it was ranked by, or its page is read whole under the page checksum.
  Navigation pages decode with one bulk call and a direct decoder, and
  approximate scores run in fixed lanes the compiler vectorises. On a
  60k-vector, 1024-dimension index a warm top-10 went from 360 ms to 43 ms
  and a cold one from 475 ms to 294 ms. Bases written by earlier releases
  are read as before (with the faster decode) until compaction rewrites
  them; hits and exact scores are unchanged.
- **Vector search with a selective metadata filter reads only what the
  filter admits.** When a filter (`search.vector({… filter: {ley: $ley}})`
  or a `WHERE` on node properties) is not one the index can apply and admits
  few nodes, the filter is evaluated on its own columns first and only the
  admitted nodes (up to 4,096) are read whole and scored exactly. Equality
  and `IN` conditions on properties with a range index take their ids from
  the index instead. It used to
  widen the index search through rounds that each read their whole
  over-fetch, then scan every node of the label in full. Results are the
  same exact top-k.
- **Full-text search stays on its index while unflushed writes leave the
  indexed text alone.** Any unflushed write to a label, even an
  embedding-only `SET`, used to send `search.bm25` on that label to the exact
  scan of every document until the next flush. The writer now tracks, per
  full-text index, the unflushed rows whose label membership or indexed
  values differ from the version the index covers; rows outside that set are
  served from the index. A write that does change indexed text still takes
  the exact path until it is flushed.
- Count seeds run on a dedicated background runtime, so a seed still in
  flight when a caller's runtime shuts down cannot wedge the shared
  object-range cache.
- No incompatible on-disk format change. A store written by this release
  opens with 3.4.x and back: the raw-block exact pages are ordinary zstd
  frames to an earlier reader.

## [3.4.3] - 2026-11-18

### Added

- **`POST /v0/admin/sweep`** runs the orphan sweep now and returns its
  report, including what the store holds (`store_sst_bytes`,
  `store_wal_bytes`, `store_manifest_bytes`) and how much of it is live
  (`live_sst_bytes`, `live_wal_bytes`). With `"exact_window": true` it reads
  every manifest version in the restore point window and reclaims the garbage
  written inside it (failed uploads, abandoned compaction outputs), which the
  periodic sweep keeps until the window moves past it. `min_age_secs` (never
  below 600) and `dry_run` are optional. Multi-tenant:
  `/:namespace/v0/admin/sweep`. `/metrics` adds `namidb_store_bytes{kind}`
  and `namidb_store_live_bytes`, updated by every sweep.
- **`NAMIDB_SWEEP_SUPERSEDED_MIN_AGE`** (`--sweep-superseded-min-age`,
  default `1h`, capped at `NAMIDB_SWEEP_MIN_AGE`). See below.

### Fixed

- **Superseded data is reclaimed after an hour, not a day.** Compaction
  inputs merged away, replaced search segments, flushed WAL segments and the
  manifest versions that referenced them waited out `NAMIDB_SWEEP_MIN_AGE`
  (24 h) like any unreferenced object, so a namespace that rebuilt large
  search indexes held a day of rewrites. The sweep now reads each manifest
  version it retires: what that version references and no retained version
  does was installed once (it cannot be an upload whose commit is in flight),
  so it is deleted once the version has been superseded for
  `NAMIDB_SWEEP_SUPERSEDED_MIN_AGE`, objects first and the manifest version
  last. Objects that no version ever referenced still wait
  `NAMIDB_SWEEP_MIN_AGE`.
- **A compaction pass that loses its install deletes its uploads.** A pass
  abandoned on a precondition, or the part of a plan an install dropped, left
  its finished outputs (often GBs of rebuilt search segments) for the sweep;
  inside a restore point window the periodic sweep kept them until the window
  moved past. The pass now deletes them right away. Any other install error
  is ambiguous, so its uploads are still left to the sweep.
- **Full-text builds write their scratch data once.** The external sort
  behind a full-text base build and a full-text compaction merged its spilled
  runs pairwise, level by level, so every spilled byte was rewritten once per
  level: a build that spilled 18 runs wrote about 5x its data to the spool
  disk, and large rebuilds wrote tens of GB. The runs are now merged once, by
  a bounded k-way merge (up to 64 runs at a time, with read buffers inside the
  build's memory budget) that streams straight into the index, so scratch
  stays about 1x the data and the build reads it once. Only builds with more
  runs than the fan-in fold their smallest runs first. The index bytes are
  unchanged.
- **Vector bases are rebuilt from their segments.** A vector index's
  clustered base was rebuilt by scanning every node table of the namespace.
  When the node tables exceeded `NAMIDB_SEARCH_LSM_VECTOR_BASE_MAX_INPUT_BYTES`
  (half the memory limit), for example a few hundred thousand documents with
  a few KB of text each, the base was never rebuilt and every query scanned
  the flat deltas in full; when it did run it held hundreds of MB of node
  tables. Base and delta segments keep every vector at full precision with
  its version record, so the base is now assembled from them alone: version
  tables merged by node id, no node read, and the rebuild reads roughly the
  index's own size instead of the namespace's. The output is byte-for-byte the
  node-scan build. The input cap now applies to the index's segments, so the
  delta-row trigger works whatever the size of the node tables. Indexes still
  being built over existing nodes, and any segment that cannot be merged,
  keep the node scan.
- **An index DDL during a compaction no longer throws the compaction away.**
  When a DDL retired a search index's generation while a compaction pass was
  building it (`DROP INDEX`, a drop and re-create under the same name, or a
  property index that changes a full-text index's native filters), the
  install abandoned the whole pass ("generation ... disappeared"), including
  the finished builds of every other index in it, which then had to be
  redone. Only the retired generation's compaction is dropped now; the rest
  installs, and its upload is discarded.
- **A superseded flush no longer holds every write for minutes.** After two
  consecutive off-lock flushes were superseded (for example an index
  activation landing during one build and an index DDL during the next), the
  flush loop flushed the whole memtable under the writer lock, whatever its
  size, and every write waited for the full-text and vector deltas to build:
  writes timed out after 30 s. The locked flush now runs only once the
  memtable is at its hard bound, when writes are held back anyway, or after
  eight consecutive supersedes as the progress guarantee; until then a
  superseded flush is retried off the lock.

## [3.4.2] - 2026-11-17

### Added

- **`SHOW INDEXES` reports each index's state.** Two new columns: `state`
  (`ONLINE`, or `BUILDING` while a vector or full-text index cannot serve
  searches natively yet) and `populationPercent` (100 when online, otherwise
  the progress of the build that activates it). `/metrics` adds
  `namidb_search_indexes{kind,state}` and
  `namidb_search_index_builds_in_flight`.

### Fixed

- **A vector index created after its embeddings were loaded activates and
  indexes them.** Embeddings written while no vector index covered the
  property are stored as plain numeric lists. When the index was created
  afterwards, the build skipped those lists, the generation stayed
  `Building`, and every background compaction of the namespace was abandoned
  ("Building Search-LSM ... has partial coverage for the selected Nodes
  inputs"). A k=1 vector search then scanned the whole label and could fail
  its memory budget (413). The activation build now reads a numeric list of
  the index's declared dimension as an embedding (other lengths are still
  skipped), a Building generation is activated by a physical base build, and
  an index created on an idle namespace starts building at the next flush
  tick instead of waiting for a write. Nothing has to be reloaded: the index
  activates on its own after the upgrade.
- **A vector search while its index is building stays bounded.** The exact
  scan a search falls back to keeps only the best `k` candidates and streams
  just the embedding column (or reconciles the label in batches while node
  versions overlap), so its memory no longer grows with the label. When that
  scan exceeds the query timeout the error says the index is building and how
  far it is (HTTP 503 `index_building`, a transient error for drivers),
  instead of a timeout or a 413.
- **Full-text compaction merges postings instead of rebuilding them.** A
  Search-LSM compaction of FT4 segments read every node it covered back from
  the node tables and re-tokenized it, so its time and scratch space grew with
  the corpus (several GB of spool per pass on a few hundred thousand
  documents) and it fell behind sustained ingestion. FT4 segments are now
  merged directly: version tables by node id, postings per term and per
  filter value, with no node read and no re-tokenizing. The cost is linear in
  the merged segments, and the output is byte-for-byte what a fresh build
  writes, so the format is unchanged.
- **Compactions are no longer abandoned by unrelated writes.** A Nodes merge
  rebuilds only the search indexes that need it, and its install precondition
  is per index: when a flush appended to an index the merge was rebuilding,
  only that index's rebuild is dropped, while the merge and every other index
  install. A physical search compaction checks only the segments it replaces.
  In 3.4.1 either change abandoned the whole compaction ("physically replaced
  Search-LSM generation changed after prepare"), and under sustained writes
  the same work was redone and abandoned on every pass.
- **New and changed indexes leave `Building` under sustained writes.** An
  index created over existing nodes, or whose filter catalog changed, is now
  activated by a physical base build that rebases over the flushes landing
  meanwhile. In 3.4.1 it stayed `Building`, gained one segment per flush up to
  the ceiling and then held flushes back. A schema change that makes one
  index stale now restarts only that index, not every one.
- **A delta consolidation survives a base build installing first.** The
  delta runs that consolidate segments past a base build in flight (or past
  the activation of a `Building` index) were abandoned when that base
  installed before them ("did not advance append-only from the captured
  prefix"). They now rebase after the new base, where their segments still
  are. A `Building` index's per-flush deltas are merged while it waits for
  its activation.
- **Schema changes no longer abandon unrelated compactions.** Any schema or
  index-catalog change since a compaction's prepare abandoned it, including
  a new label or property first written by a data write. A search-segment
  consolidation now depends only on its own index's generation, and a Nodes
  or edge merge only on what its outputs carry (the rewritten labels' and
  edge types' definitions, indexed-property sidecars, composite indexes,
  constraints) and on the indexes it rebuilt; an index created meanwhile
  does not invalidate it.
- **Writes no longer wait behind a long flush build.** When the memtable
  reached the stall threshold during an off-lock flush, the flush took the
  writer lock and held it until its build and upload finished, so on a slow
  store every write queued for minutes (a 175 s write was measured) and
  failed at the 30 s write timeout. The memtable's hard bound now holds
  writes back instead, without the writer lock. A flush superseded by DDL is
  retried off-lock before it falls back to flushing under the lock.
- **Embedding-only writes do no full-text work.** A write that changes only
  non-indexed properties (`MATCH (a:Doc {id: r.id}) SET a.embedding = r.v`)
  is no longer tokenized, writes no full-text segment and triggers no
  full-text rebuild.
- **Delta consolidation keeps running during long compactions.** Search delta
  runs now also run every 5 s while a base build or Nodes merge is in flight,
  leaving alone the segments that build replaces.
- **Memory: the memtable has a hard bound.** Past the stall threshold a write
  was only delayed, so while flushes could not install (an index at its
  segment ceiling) a sustained loader grew the memtable, and the process's
  anonymous memory, without limit until the memory ceiling rejected every
  query. Writes now wait for a flush once the memtable reaches a quarter of
  `NAMIDB_MEMORY_MAX_BYTES`, and fail as a retryable 503 "writer is busy" if
  none makes room in time. When a reclaim pass leaves the process over its
  ceiling with caches already dropped, the server flushes the memtables
  instead of waiting for the next periodic flush.
- **Memory: the ceiling counts only memory the process cannot give back.**
  The query-memory guard and the pressure sampler measured total resident
  memory, which includes file-backed pages of the compaction spool and of
  mapped segment files that the kernel reclaims on demand. A large compaction
  made the guard stop or reject queries ("memory pressure") although the heap
  was well below the ceiling. On Linux they now read `RssAnon + RssShmem`.
- **Range page cache share.** The RAM page tier requests 1.5 GiB instead of
  512 MiB in the cache split, about a third of `NAMIDB_CACHE_MAX_BYTES`
  instead of 15%. The total cache bound is unchanged.
- **Corrected: 3.4.1 vector recall.** The 3.4.1 notes gave recall@10 ~0.99
  for clustered bases at the default `ef`. Measured on a 1024-dimension
  corpus of a few hundred thousand vectors, recall@10 is ~0.955 at `ef=64`;
  raise `ef` for more.

## [3.4.1] - 2026-11-16

### Fixed

- **Server: a flush is never refused by a search index's segment cap.** Under
  sustained writes a full-text or vector index could reach
  `NAMIDB_SEARCH_LSM_MAX_SEGMENTS` (8) faster than compaction freed it; each
  flush then failed with "search index '…' has N active segments", the
  memtable filled, writes stalled with 503 "writer is busy" and vector
  loading slowed sharply. Now:
  - the server's off-lock flush goes past the configured ceiling (default
    now 24) up to 32, the most any reader (3.3.x included) accepts, instead
    of failing; only at 32 does it wait, a few seconds, and it never waits
    for a whole compaction pass;
  - an embedded `WriterSession::flush` at the ceiling consolidates that
    index's deltas first (bounded and search-only) and then succeeds;
  - the server compacts in three passes, each installed on its own: search
    delta runs first (short, proportional to the deltas), then search base
    rebuilds, then node tables; none holds the writer, and a slow pass no
    longer delays the delta consolidation behind it;
  - delta compaction is size-tiered, so each row is rewritten O(log n) times
    instead of on every pass;
  - an off-lock flush whose base gained only a compaction meanwhile is
    rebased onto it instead of being redone under the writer lock;
  - a flush tokenizes each full-text document once instead of three times
    per index, and skips documents whose indexed text did not change;
  - the ceiling is checked before any search segment is built.
- **Vector search over large flat deltas.** Vectors loaded through flushes
  stayed in flat exact deltas that every query scanned in full (seconds per
  query at a few hundred thousand 1024-dimension rows). A vector index now
  rebuilds its clustered base once its deltas hold
  `NAMIDB_SEARCH_LSM_VECTOR_BASE_DELTA_ROWS` (32768) rows, or when it goes
  idle, as long as the rebuild's input fits
  `NAMIDB_SEARCH_LSM_VECTOR_BASE_MAX_INPUT_BYTES` (half the memory limit).
  Clustered-base readers are reused across queries, and the pages a query
  reranks or scans are fetched concurrently in waves instead of one round
  trip each.
- **Vector search recall on large clustered bases.** A clustered base split
  its rows along one coordinate at a time and probed 4 leaf pages per query
  at the default `ef`. In high dimensions a single coordinate separates
  natural clusters poorly, so a query's true neighbours were spread over many
  512-row leaves (recall@10 ~0.35 at 1024 dimensions). Cosine and Euclidean
  bases are now split along the principal direction of a bounded 256-row
  sample (dot-product bases keep the per-coordinate split), and a query
  probes `max(ef / 4, 24)` pages, fetched concurrently: recall@10 ~0.99 on
  the same corpus. Bases written by earlier versions stay readable and pick
  up the better layout at their next rebuild.
- **Range page cache share.** The RAM tier for immutable object ranges
  (quantized vector pages, postings, paged indexes) requests 512 MiB instead
  of 64 MiB, so it gets about 15% of `NAMIDB_CACHE_MAX_BYTES` rather than 2%.
  The total cache bound is unchanged.
- **Docs: the per-query memory default.** `NAMIDB_QUERY_MEMORY_MAX_BYTES=auto`
  is 50% of the process ceiling (`NAMIDB_MEMORY_MAX_BYTES`) and 25% of the
  available memory only when there is no ceiling; the server README now says
  so everywhere, and the startup log prints the ceiling next to the budget.

## [3.4.0] - 2026-11-16

Includes every fix in 3.3.3.

### Added

- **Python: per-query memory limits.** Every `Client.cypher` / `acypher`
  statement now runs under a working-memory budget and a process ceiling,
  so one bad query can no longer take all of the machine's memory. A
  statement that needs more raises the new `namidb.QueryMemoryError` (a
  `MemoryError` subclass with `scope`, `required_bytes` and `limit_bytes`)
  instead of growing. `Client(query_memory_max_bytes=...)` /
  `NAMIDB_QUERY_MEMORY_MAX_BYTES` bound one statement (default `auto`: 25% of
  the memory available to the process, physical or cgroup), `cypher(...,
  max_memory_bytes=...)` overrides it per call, and
  `Client(memory_max_bytes=...)` / `NAMIDB_MEMORY_MAX_BYTES` (default `auto`:
  80%) stops a running statement once the process's resident memory reaches
  it, with the client's concurrent statements sharing 75% of it. `0`
  disables a limit.
- **Python: query cancellation.** `namidb.CancelToken` stops a running
  statement from any thread (`cypher(..., cancel=token)` /
  `acypher(..., cancel=token)`, then `token.cancel()`), raising the new
  `namidb.QueryCancelledError`. Ctrl-C while `cypher` waits now stops the
  statement and raises `KeyboardInterrupt` within milliseconds; before, it
  was only noticed once the statement finished (94 s on a long
  variable-length path count). Cancelling an `acypher` task
  (`task.cancel()`, `asyncio.wait_for`) stops the statement's work too. Each
  statement runs on a worker thread of its own.

- **Manifests record their storage format.** Every manifest version now
  carries `storage_format`: the format its writer used (`version`), the
  oldest format a reader needs (`min_reader_version`), the oldest format a
  writer needs (`min_writer_version`), and the release that wrote it
  (`written_by`). Format 1 is the NamiDB 2.x layout, format 2 the 3.x one.
  A manifest that needs a newer reader is refused on load with "namespace
  was written in storage format N by namidb X ...; upgrade NamiDB to open
  it", by every reader, writer, backup and sweep, before anything is
  claimed or deleted; one that needs a newer writer opens read-only only,
  and stalled-commit repair neither publishes nor deletes a newer
  release's interrupted commit.
  Until now nothing marked the format, so a release could open, rewrite
  and sweep data from a newer one. Manifests written by 3.3.1 and older
  carry no stamp; for those the format is inferred from the node SST
  footers and WAL headers. Releases up to 3.3.1 ignore the field, so they
  still open what this release writes. See
  `docs/architecture/storage-format.md`.
- **`namidb migrate` and Python `Client.migrate()` rewrite NamiDB 2.x node
  SSTs into the current layout.** A namespace compacted by 2.x keeps its
  embeddings as JSON text inside the node SSTs until something rewrites
  them, and a lone, fully compacted SST was never rewritten. The migration
  rewrites each such SST with exactly the same rows at the same level, reads
  the new SST back and compares it with the old one row by row, and swaps
  it in with its own manifest commit. A crash, an error or Ctrl-C keeps
  every SST it finished; running it again resumes with the rest. Reads,
  writes and compactions keep running meanwhile: in Python a compaction,
  including the one a `flush()` triggers, waits for at most the SST being
  rewritten. `namidb migrate --dry-run` and
  `Client.storage_format()` report the stamp and how many node SSTs, rows
  and bytes are still in the 2.x layout; `migrate(progress=...)` reports
  each SST. On a store of 20,000 `:Doc` nodes with 384-float embeddings
  written and compacted by 2.6.19, the migration took 7.3 s, shrank the
  node SST from 37.1 MB to 28.6 MB, and cut the CPU time of
  `MATCH (d:Doc) WHERE d.kind = 'call' RETURN d` (2,858 whole nodes) from
  1.81 s to 1.15 s (median of 7); projections that leave the embedding
  out did not change.
- **Server: a namespace in a newer storage format answers 409.** In
  multi-tenant mode, `/{ns}/v0/cypher`, `/health` and the admin routes
  answer `409` with `code: "unsupported_storage_format"` and the release
  that wrote it, instead of a retryable `503`, and leave the namespace
  untouched; the other namespaces keep serving. 3.3.1 opened such a
  namespace, claimed it and dropped the newer release's fields from the
  manifest. `GET /v0/version` now reports `storage_format`, the newest
  format the server reads.
- `CompactionBasis::legacy_node_ssts`,
  `CompactionBasis::prepare_node_layout_migration`,
  `WriterSession::open_with_options` with `FormatUpgrade`, and
  `inspect_storage_format` in `namidb-storage`.

- **`namidb-bench serve` and `namidb-bench http-load`** (feature `http-load`):
  the real HTTP server on a store with simulated object-store latency (default
  20-40 ms per request, with request counters per operation), and a client
  that replays a field workload (`field-report`), measures sustained document
  and vector loads (`bulk`, `vectors`), and measures vector search recall@k
  and p50/p95 latency against brute-force ground truth on synthetic clustered
  vectors (`vector-search`). Run `serve` in a memory-limited cgroup to measure
  a container size.

- `namidb-bench graph-shape-generate` writes a deterministic hub-shaped graph
  (2.4M nodes by default: four `:Device` hubs, the largest holding 1.7M
  `ON_DEVICE` edges, 2,958 `:Call` nodes, 64-float embeddings) straight into a
  namespace, or as NDJSON that `bench/load_ndjson.py` loads through any
  released Python package, to compare layouts written by older releases.
  `namidb-bench graph-shape-query` times a read query against it and reports
  the plan, rows, run times and peak RSS. See `bench/README.md`.

### Changed

- **Server: `NAMIDB_QUERY_MEMORY_MAX_BYTES=auto` bounds queries without a
  process ceiling.** With `NAMIDB_MEMORY_MAX_BYTES` at its default `0`,
  `auto` used to disable the per-query budget, so one query could grow
  until the kernel killed the process. It is now 25% of the memory
  available to the process (physical memory, or a smaller cgroup limit);
  with a ceiling it stays 50% of it. Set `0` for the old behaviour.
- **Server: reads run on threads of their own.** An auto-commit read (HTTP
  and Bolt) no longer executes on an async runtime worker, so a long or
  CPU-heavy query cannot starve health checks and other queries: with one
  runtime worker, a trivial query next to an endless one used to wait for
  it, and now answers in milliseconds. A read inside a Bolt explicit
  transaction hands its worker's other connections to the rest of the
  runtime while it runs. Concurrency stays bounded by
  `NAMIDB_MAX_CONCURRENT_QUERIES`.

- **Python: opening a NamiDB 2.x namespace for writing needs
  `upgrade=True`.** `Client(uri)` claimed the namespace and wrote whatever
  came next in the 3.x format, after which 2.x could no longer read any of
  it ("node SST schema does not match the declared node schema"), with no
  warning. It now raises the new `namidb.StorageFormatError` before
  touching anything when the namespace's data can still be read by 2.x.
  Open it with `read_only=True` to read it as it is, or take a backup and
  pass `upgrade=True` once; the stamp that open writes records the upgrade,
  so later opens need no flag. Namespaces already written by 3.x open as
  before. The server, the CLI and the Rust `WriterSession::open` keep
  opening such namespaces, as before.

### Changed — write throughput on remote object stores

- **A write no longer re-reads the size of every SST sidecar it touches
  (#212).** Snapshots kept the HEAD answers of the SST objects they read for
  their own lifetime only, and the writer publishes a new snapshot after every
  commit, so each write (and each read after it) paid one HEAD round trip per
  sidecar it probed, under the writer lock. SST objects are create-only and
  never change, so their HEAD is now kept per process, bounded by
  `NAMIDB_CREATE_ONLY_HEAD_CACHE_MAX_ENTRIES` (default 16384, `0` turns it
  off), dropped with the namespace's caches and after any failed read of the
  object. On a store with 20-40 ms per request and 60 SSTs, a point read went
  from 243 ms to 7 ms, creating 400 relationships from 828 ms to 157 ms and
  re-running a 500-row `MERGE` from 617 ms to 342 ms.
- **A commit waits two object-store round trips instead of three.** The
  advisory `current.json` PUT no longer runs after the pointer is created: the
  next commit sends it together with its own pointer create, and every flush
  (and the Python client's `close()`) sends it too, so an idle writer settles
  it within one flush interval. The version is durable and found by readers as
  soon as its pointer exists; the sweep keeps every pointer at or above the
  version `current.json` names, so a lagging advisory still resolves. An owed
  advisory is sent only while it is still the newest version (after the next
  commit's Create-only manifest body landed, or when the next pointer does not
  exist yet), so a writer fenced by a successor never rolls `current.json`
  back below versions the successor committed.
- **The periodic flush no longer holds the writer while it builds and uploads
  SSTs.** It takes the writer only to commit the pending batch and checkpoint
  the memtable, and again to commit the manifest that adds the new SSTs.
  Encoding the node and edge SSTs, building the vector and full-text deltas and
  uploading them all run with the writer free, so writes keep committing (and
  are not rejected at the writer-lock timeout) while a large memtable is
  flushed. Rows written during the flush stay in the memtable and their WAL
  segments; a flush whose base changed meanwhile (a compaction or DDL
  committed) is discarded and the next one runs under the writer. The
  memtable stays bounded meanwhile: once writes made during the build bring
  it to `NAMIDB_MEMTABLE_STALL_BYTES`, the flush takes the writer back until
  it installs, so further writes wait as they did behind the synchronous
  flush instead of growing it by a short stall per write. With a
  full-text and a vector index on the loaded label, a document load and a
  vector load running at the same time went from 79 to 535 documents/s and
  from 5.9 to 66 vectors/s (1 GiB container, 20-40 ms per store request).
- **The Python client's `flush()` requests a search compaction too.** Like
  the server's flush loop since 3.3.2, it now compacts after a flush when a
  vector or full-text index has enough delta segments to merge, not only on
  the L0 trigger, so a long local load into an indexed label does not reach
  the segment cap. In the server, a flush whose off-lock build fails (for
  example at the cap) requests a compaction straight away.
- **The memtable is sized to the process memory limit.** With
  `NAMIDB_MEMORY_MAX_BYTES` set (`auto` follows the container limit, as the
  bundled compose file does), the memtable flush trigger is capped at 1/16 of
  it and the write stall at 1/8. The defaults, 64 MiB and 256 MiB, suit a
  host with several GiB; in a 1 GiB container a 256 MiB memtable plus the copy
  a flush keeps while it uploads left little for compaction and the requests
  in flight. An explicit setting is capped the same way, and the server logs
  the values it uses. `namidb_server::memtable_thresholds_within` computes
  them.
- **Large `UNWIND` batches fit in one request.** `/v0/cypher` accepts JSON
  bodies up to `NAMIDB_HTTP_MAX_BODY_BYTES` (`--http-max-body-bytes`, default
  16 MiB, was a fixed 2 MiB), enough for several hundred 1024-dimension
  embeddings per request. Each request still reserves about 16x its size of
  working memory before its JSON is decoded, and a request without a
  `Content-Length` reserves 16x the limit; with `NAMIDB_MEMORY_MAX_BYTES` set,
  the limit is therefore capped so one maximum-size request reserves at most a
  quarter of it (never below the old 2 MiB), and the server logs the value it
  uses. A larger body gets 413 with the setting's name in the message.
- **Faster full-text delta builds.** The external sorters of the full-text
  builders grew their buffers by one record per term occurrence, which cost a
  reallocation per token of every indexed document at flush; they now grow
  geometrically within the same memory budget.

### Fixed

- **A long chain of operators fails to parse instead of crashing the
  process.** A generated `WHERE n.k = 0 OR n.k = 1 OR ...` (or `1 + 1 +
  ...`) is parsed in a loop but builds a tree one level deep per operator,
  and planning, evaluating and dropping it recursed once per level: about
  10,000 terms overflowed the 16 MiB query thread stack and aborted the
  whole server or Python process. An expression may now be at most 2,048
  operator levels deep (the operators of each chain plus the deepest
  operand nested in it); past that it fails with a parse error that
  suggests `x IN $values`. Long lists of small expressions are not
  affected.
- **A query stops when its client goes away.** An HTTP client that
  disconnected (or the HTTP request timeout) left its read running to
  completion; the read now stops at its next cooperative check, within
  milliseconds. A Bolt `RESET` or `GOODBYE` sent while a statement runs
  interrupts it, as in Neo4j: the statement fails and the session returns
  to READY, where the `RESET` used to be read only after the statement had
  finished.
- **Storage reads count toward the query's memory budget.** The per-query
  budget only saw rows once an operator returned them, so the rows a scan
  or lookup decoded were invisible until it finished: `MATCH (n:L) RETURN
  DISTINCT n.p`, a projected scan, or an expansion into a hub whose
  neighbours are looked up in batches could hold the whole label in memory
  before the budget noticed (memory grew with the data, not with the
  budget). Scans, projected scans, batched node lookups and edge scans now
  charge the rows they keep as they decode them, a scan with a predicate
  keeps only the rows that can match (the last-write-wins result is
  unchanged), and a label scan's Parquet fallback decodes a bounded run of
  rows at a time. Every cooperative check also consults the budget, and an
  embedded client re-samples the process's resident memory there. A
  "query of death" suite (cartesian products, unbounded variable-length
  paths, `collect()` / `ORDER BY` / DISTINCT / grouping over everything,
  huge `UNWIND` and `range()`, hub expansions) asserts that each stops with
  the memory error while the real heap stays within a few batches of the
  budget.
- **Python: a long expression no longer aborts the process.** Statements
  now run on the client's worker threads, whose default 2 MiB stack
  overflowed on a left-deep chain of about a thousand operands (`1 + 1 +
  ...`, a generated `OR` list) that the calling thread used to run. Those
  threads now get 16 MiB, as do the server's runtime threads, where the
  same statement could abort the whole server.
- **Python: the process ceiling no longer wedges a client.** Memory a
  finished or stopped statement freed stays resident until the allocator
  returns it, so after one statement reached `memory_max_bytes` every later
  statement stopped at its first check. The probe now asks the allocator to
  return free pages (at most once a second) before deciding the process is
  still at its ceiling.
- **Server: an abandoned read keeps its admission slot until it stops.** A
  read whose client disconnected released `NAMIDB_MAX_CONCURRENT_QUERIES`
  (and the namespace and scan gates) at once while its thread ran on to the
  next cooperative check, so clients that disconnected over and over could
  keep more reads running than the gates allow.

- **A label written in `WHERE` no longer scans every node.**
  `MATCH (n:Device)` read only the `:Device` nodes, but
  `MATCH (n) WHERE n:Device` planned a scan of every node of every label
  (`NodeScan label=*` under `Filter(__label_eq(n, 'Device'))`), and so did
  `n:A OR n:B` and the `(n:A|B)` pattern. On a 2.4M-node graph each of those
  went past 6 GB of memory within half a minute; they now answer in 0.2 to
  630 ms under 170 MB (`count` of a label from `WHERE n:Device` in 0.2 ms, as
  from the pattern). The planner now plans them from labels:
  - a label conjunct scopes the scan to that label. With several (`n:A:B`,
    `n:A AND n:B`) it scans the one with the fewest nodes and keeps the others
    as filters, as it keeps `NOT n:L` and any other predicate;
  - a disjunction in which every branch requires a label (`n:A OR n:B`,
    `(n:A AND n.x > 1) OR n:B`, `(n:A|B)`) becomes a `UNION ALL` of label
    scans whose branches are disjoint (branch *i* drops the nodes an earlier
    branch already returned), so nothing is returned twice and no
    de-duplication state is needed. A pattern predicate on such a variable
    (`WHERE (n:A OR n:B) AND (n)-[:R]->()`) stays a correlated check per
    row: decorrelating it would build its inner side from one branch's label
    and drop the other branch's rows;
  - `WHERE m:L` on the far end of a single hop becomes that hop's own label
    check, so it is proved before the neighbour is read.

  It applies to any pattern variable, after `WITH` and inside `OPTIONAL
  MATCH`. A predicate that can hold for a node without any particular label
  (`NOT n:L` alone, `n:A OR n.x = 1`) still scans every node, since there is
  no label to start from.
- **`WHERE (n:A OR n:B)` and `WHERE (n:A AND n.x = 1)` parse.** A
  parenthesised predicate that opened with a label test was taken for a
  pattern and failed with "expected `)`, found `OR`". Such a parenthesis is
  now tried as a pattern and as an expression, and the outcome at each
  position is remembered, so the parse time no longer doubles with every
  level those parentheses nest (tried naively, a 1 KB query of nested
  `(n)--(m {a: …} x)` would take 2^depth steps before execution and its
  timeout even began).
- **A hop from an id-pinned hub starts at the other end.**
  `MATCH (d:Device)<-[:ON_DEVICE]-(c:Call) WHERE elementId(d) IN $ids` always
  started at the pinned nodes and walked every one of their edges, checking
  each neighbour for `:Call`. When the pinned node is a hub (here 1.7M
  `ON_DEVICE` edges against 2,958 `:Call` nodes) it now scans `:Call`, follows
  each call's edge to its device and keeps the pinned ones. The choice is
  costed from the edge type's per-direction average degree and the label's
  node count, and the scan must be at least 4x cheaper; with missing
  statistics, an untyped hop or an unlabelled far end the pinned start stays.
  Anchor inversion, which re-anchors a scan at an id-pinned target, asks the
  same question, so the two rewrites never undo each other. With the two
  fixes below, that query went from 5.8 s to 1.3 s on a 2.4M-node graph, and
  the `WHERE elementId(d) IN $ids AND c:Call` spelling, which ran for more
  than 150 s, takes 1.5 s.
- **A projected scan of a small label reads each property page once.** A
  scan that names the properties it needs (`MATCH (c:Call) RETURN c.ts`) over
  a compacted node SST with property pages probed the pages once per
  ~1,000-row Parquet batch, for the members of the label in that batch. A
  label of a few thousand nodes spread over a 2.4M-row SST paid a page read
  per member: `MATCH (c:Call) RETURN c.ts, c.duration` (2,958 rows) took
  6.9 s, longer than returning the whole nodes, and takes 0.9 s now. The
  members of up to 65,536 rows share one probe, and on a compacted SST with
  no newer versions the rows outside the label are no longer kept as shadow
  entries. A store whose node SST was written by 2.x, with the embeddings in
  the overflow JSON, gets the same gain (9.7 s to 1.1 s); returning whole
  nodes still costs more there (1.3 s against 0.8 s for the 2,958 `:Call`
  nodes), since every embedding is parsed from JSON text.
- **An Expand over many seeds reads their first hop concurrently.** Each
  seed's adjacency read is a few dependent range reads of the edge SST, about
  0.35 ms each on local disk and more on object storage, and seeds were read
  one after another: 2,958 calls following one `ON_DEVICE` edge each spent
  over a second waiting on reads. When the edge SSTs' degree histograms bound
  every partner list by 1,024, the first hop of all seeds is now read with 16
  reads in flight, within the operator's existing 1M-edge memo budget; a run
  of hubs is still read one at a time. A single-hop Expand-Into (both ends
  already bound) runs its edge probes the same way. The reads run ahead one
  window of 4,096 input rows at a time, so the read-ahead state is bounded
  by the window, never by the size of the operator's input.
- **A hop to a node an earlier clause bound starts from that node.**
  `MATCH (c:Call) MATCH (d)<-[:ON_DEVICE]-(c)` (or `… WITH c MATCH …`, or
  inside `OPTIONAL MATCH`) planned a scan of every node for `d`, a cross
  product with every `c` row, and an edge probe per pair: rows × nodes work
  and memory before anything was pruned. The hop now walks each `c`'s own
  edges. With a labelled far end (`(d:Device)`) it does so only when the
  edge type's average degree from the bound side is no larger than the
  label's node count; an id seek or index lookup on the far end, and a
  literal property filter folded into its scan, keep the plan as before.
## [3.3.3] - 2026-11-16

### Fixed

- **`MERGE` on a key with a RANGE index but no `UNIQUE` constraint no longer
  scans the whole label, and hydrates the nodes it matches in batches.** A
  loader statement such as
  `UNWIND $rows AS r MERGE (a:Article {id: r.id}) SET a += r WITH a, r
  MATCH (n:Act {id: r.act_id}) MERGE (n)-[:HAS_ARTICLE]->(a)` paid two
  costs that grew with the stored corpus:
  - The first lookup of a non-unique indexed key inside a write filled the
    writer's transactional postings by reading every node of the label with
    every column (all of a large text corpus), before it could answer the
    first row. The same happened to the `MATCH` after `WITH` once the
    statement had staged writes. When the statement hit the write timeout
    the half-built map was dropped, so every retry started again.
  - Every row whose key already existed was hydrated with its own targeted
    SST read, which decodes a whole row group.

  On a remote object store a 300-row batch of existing ids took longer than
  the 30 s write timeout, and smaller batches did too. Both lookups now
  resolve all the batch's keys at once through the equality sidecars (one
  posting probe per SST, plus the memtable), seed exactly those keys into the
  transactional postings, and hydrate the matches in one row-group-aware
  batch. The answers stay exact for keys repeated in the batch, for changes
  staged earlier in the transaction, and after a rollback. A `UNIQUE`
  constraint was already on the fast path and is unchanged. A statement with
  only a few keys (one-row auto-commits) still builds the complete map once,
  which then answers every later statement, but it reads only the indexed
  column instead of every property.

## [3.3.2] - 2026-11-15

### Fixed

- **A bulk load into a label with search indexes no longer wedges every
  flush of the namespace.** Two shapes made the periodic flush fail on every
  attempt, so the memtable could only grow, writes queued behind the
  retried flush (write timeouts, then memory-pressure rejections) and the
  process could finally be killed for memory, replaying the same writes on
  restart:
  - *More distinct values of a native search filter than the per-segment
    cap.* An explicitly indexed, non-unique Bool/String property on the
    label of a full-text or vector index (for example a `CREATE INDEX` on
    `n.id` without a `UNIQUE` constraint) is a native search filter. A flush
    or compaction that saw more than 4096 distinct values of it failed with
    `text v4 filter property id exceeds explicit distinct-value cap 4096`
    (or `vector native filter 'id' exceeds 4096 distinct values`). The
    segment now omits that property whole and advertises only the filters
    it carries completely; a filtered search on the omitted property takes
    the exact fallback path, as it does for any segment without the filter.
    Low-cardinality filters in the same segment stay native.
  - *One large document.* The full-text builder refused any document whose
    conservative tokenization estimate (64 bytes per byte of text, before
    plus after image) exceeded a per-record workspace carved from
    `NAMIDB_INDEX_BUILD_MEMORY_BYTES` divided across every search index of
    the namespace — about 100 KiB of text with a 128 MiB budget and five
    indexes — with `one text v4 mutation can require more than the
    N-byte per-record workspace`. Such a document is now indexed (the sort
    buffer still spills within its budget) and reported in a warning. A
    single node mutation larger than the flush's before-image chunk budget
    likewise forms a chunk of its own instead of failing the flush.
- **A search index at its segment cap no longer stalls flushes until the
  next compaction tick.** Each flush adds a delta segment to every changed
  full-text or vector index and refuses to add one past
  `NAMIDB_SEARCH_LSM_MAX_SEGMENTS` (8), failing with `search index '…' has 8
  active segments … compact it before flushing another delta`. The server
  requested a compaction after a flush only when the L0 high-water mark
  tripped, so under a sustained load into a search-indexed label every flush
  failed until the periodic compaction ran (up to its interval), and writes
  queued behind the retried flush. The flush loop now requests a compaction
  whenever a search index has enough delta segments to merge, including
  right after a flush refused at the cap.


## [3.3.1] - 2026-11-05

### Fixed

- **Group commit: a write that changes nothing no longer fails at the write
  timeout.** With `--group-commit-window` above zero, a write statement that
  staged no mutation (a `MERGE` that matched an existing node,
  `UNWIND [] AS x CREATE (:X)`, a `DELETE` or `SET` that matched nothing)
  joined a group commit that never ran. It waited the whole
  `NAMIDB_WRITE_TIMEOUT` and then failed with HTTP 500 / a Bolt `FAILURE`,
  GQLSTATUS `50N42`, "group commit still in flight past the write timeout;
  outcome unknown". With the write timeout at `0s`, a Bolt write never
  answered. Such a write now answers as soon as it has run, on HTTP and
  Bolt, single- and multi-tenant.
- **Group commit: a write whose rows a flush commits is answered at once.**
  `WriterSession::flush` commits the staged batch before it writes SSTs.
  When the periodic flush, the memtable-size flush trigger or
  `POST /v0/admin/flush` took the writer inside the group window, the rows
  became durable but nothing answered their writes: each failed at the write
  timeout with the same `50N42` error although its data was stored. It hit
  any write whose group window a flush tick fell into, so it tended to show
  up next to the periodic L0 compaction, whose ticks line up with flush
  ticks (the default 5 min compaction interval is ten 30 s flush intervals);
  compaction itself holds the writer only briefly and was not the cause.
  The flush now commits the group and answers its writes before it starts.
  A Bolt `BEGIN` that took the writer while grouped writes were staged had
  the same effect on `COMMIT`, and on `ROLLBACK` (or a failed statement) it
  discarded those other connections' rows; `BEGIN` now commits and answers
  them first.
- **Group commit never reports dropped rows as committed.** A grouped write
  whose staged rows were dropped before any commit (a writer session
  reopened after a fence or a poisoned commit, or a discarded batch) waited
  until the write timeout, and a later group commit at a higher LSN could
  answer it as committed although its rows were never stored. Every pass of
  the committer now settles the registered writes against the writer's
  durable watermark and drop count: a write whose rows are durable gets its
  ACK, and a write whose rows were dropped fails at once with "the write was
  rolled back before it became durable (the writer dropped its staged
  batch); it was not applied and can be retried". It is a transient error:
  HTTP 503 with `code: "write_rolled_back"` and
  `Neo.TransientError.General.DatabaseUnavailable` on HTTP and Bolt, so
  drivers retry it. `WriterSession` gains `durable_lsn()` and
  `dropped_batches()` for this.

## [3.3.0] - 2026-11-03

### Added

- **Restore points: point-in-time backups.** A new
  `--restore-point-retention` / `NAMIDB_RESTORE_POINT_RETENTION` (default
  `0`, off; e.g. `24h`, `7d`) keeps every committed manifest version of that
  window restorable. The maintenance loop keeps a restore point window lease
  (`manifest/pins/restore-points.json`) before each sweep, and the sweep then
  keeps every manifest body in the window plus every SST, side-car and WAL
  object those versions reference, so no later write, delete, flush,
  compaction or sweep breaks a retained point. `POST /v0/admin/backup` (and
  the multi-tenant `/:namespace/v0/admin/backup`) takes `as_of`: an RFC 3339
  instant, resolved to the newest version committed at or before it, or a
  manifest version as a JSON integer. The copy is the namespace row for row
  as of that point. Its response adds `source_created_at`. New
  `GET /v0/admin/restore-points` (multi-tenant:
  `/:namespace/v0/admin/restore-points`, which does not open the namespace)
  returns the window's `earliest` and `latest` points and pages of points,
  newest first (`limit`, `before`, `next_before`). Errors carry a `code`:
  `invalid_as_of` and `as_of_in_future` (400), `restore_point_unavailable`
  (404, with the window's bounds) and `namespace_not_found` (404). Storage
  grows by what the namespace writes during the window; see
  `docs/architecture/restore-points.md`. The server refuses to boot with a
  retention but `NAMIDB_COMPACTION_INTERVAL=0s`. Each sweep logs
  `restore_window_retained` / `restore_window_bytes`. The CLI gains
  `namidb restore-points --from <uri>` and `namidb backup --as-of <instant>`.

### Changed

- Retention pin leases carry a scope (`floor`, `point` or `window`). A
  backup now pins only the version it copies (`point`) instead of every
  version from it to current, so a backup of an old restore point does not
  make each sweep load every manifest in between. Leases without a scope are
  floors, as before; an older release reads every lease as a floor, which
  keeps strictly more, so mixed-version janitors stay safe.

### Fixed

- **The query timeout and the admin cancel now stop a cartesian product
  mid-operator.** A cross product does no storage reads, so the only
  cooperative probe it reached was the operator boundary:
  `MATCH (a:N), (b:N) RETURN count(*)` over 3,000 nodes ran for more than
  40 s under `--query-timeout 1s` and ignored `POST
  /v0/admin/queries/{id}/cancel`. Every operator loop that does CPU work over
  already-materialised rows now probes the deadline and the cancel flag,
  amortised to one check per 1,024 rows: the cross product (flat and
  factorised), hash joins and semi-joins (build, probe and fan-out), an
  uncorrelated `Apply` (itself a product), filter, projection, `DISTINCT`,
  grouping and aggregation (`count(DISTINCT)`, `collect()`, percentiles),
  `ORDER BY` key evaluation and bounded top-k, factorised leaf
  materialisation, pattern comprehensions, the worst-case-optimal multiway
  join, the graph-algorithm projection, and `reduce` / list comprehensions /
  list quantifiers. A guarded `ORDER BY` over more than 16,384 rows sorts in
  runs and merges them with probes in between, with an identical, stable
  result. The query fails with the existing timeout (HTTP 504, Bolt
  `TransactionTimedOut`) or cancelled (HTTP 409, Bolt `Transaction.Terminated`) error within
  milliseconds of the deadline or cancel. Expand, variable-length paths,
  `shortestPath`, `UNWIND`, `range()`, vector, full-text and hybrid search
  and the graph algorithms already probed both inside their loops (#207).
  A new criterion bench, `cargo bench -p namidb-query --bench cpu_operators`,
  times these loops with and without a deadline in scope.

### Documentation

- Engine READMEs brought in line with the code: the Bolt listener
  negotiates 4.4, 5.0, 5.4 and 5.7 (5.7 adds the GQLSTATUS failure fields);
  `NAMIDB_EDGE_POINT_MAX_ENTRY_BYTES` / `NAMIDB_EDGE_POINT_MAX_SST_BYTES`
  default to `0` (unlimited) and a positive limit fails the build rather than
  dropping the sidecar; `NAMIDB_VECTOR_FILTER_MAX_DISTINCT` and
  `NAMIDB_VECTOR_FILTER_MAX_BYTES` were documented but never read, so they
  are removed (the per-property limit is a fixed 4,096 distinct values; only
  `NAMIDB_VECTOR_FILTER_ID_CANDIDATE_CAP` is configurable); and the
  `namidb-mcp` README lists all 14 tools (it showed 10).

## [3.2.1] - 2026-11-02

### Fixed

- **A running query's working memory is now bounded (#203).** Admission
  under `NAMIDB_MEMORY_MAX_BYTES` only sampled RSS when a query started, so
  one admitted read that materialised a large result (a 600k-row `UNWIND` in
  a 384 MiB container) grew until the kernel OOM-killed the process and every
  in-flight request with it. Each statement (HTTP and Bolt, reads and writes)
  now runs under a working-memory budget set by the new
  `--query-memory-max-bytes` / `NAMIDB_QUERY_MEMORY_MAX_BYTES` (default
  `auto`: 50% of `NAMIDB_MEMORY_MAX_BYTES`, off when that is `0`; an exact
  byte count also works without a ceiling; `0` disables). The executor
  charges materialised rows at every operator boundary and meters the
  producers that can outgrow their input mid-flight (`UNWIND`, expand and
  variable-length traversal, projection, joins, cross products,
  aggregation and `collect()`, `DISTINCT`, sorting, `range()`), using
  conservative estimates of the heap the rows really occupy, on the flat and
  the factorised (`NAMIDB_FACTORIZE=1`) executor alike. The HTTP response
  body's copies of the result are charged too; for a write they are charged
  before the commit, so a write whose response would not fit is rolled back.
  Bolt buffers a result until the client pulls it, and the statement keeps
  its budget until the last row is pulled or the stream is discarded, reset
  or closed. All running queries also reserve from a shared pool of 75% of
  the ceiling (a query running alone always gets its full budget), and a
  growing query re-samples RSS every 16 MiB. A query over its own budget fails with HTTP
  413 `code: "query_memory_limit"` / Bolt
  `Neo.ClientError.Statement.ResourceLimitExceeded` (GQLSTATUS `54000`; not
  retryable unchanged). A query stopped because the pool is full or the
  process reached its ceiling fails with HTTP 503 `code: "memory_pressure"` /
  Bolt `Neo.TransientError.General.DatabaseUnavailable` (`53000`;
  retryable). `NAMIDB_QUERY_ROW_CAP` is unchanged and still applies on its
  own. New metrics: `namidb_query_memory_limit_bytes`,
  `namidb_query_memory_pool_bytes{kind}`,
  `namidb_query_memory_stops_total{reason}`. Embedded Rust callers can scope
  a `namidb_query::QueryMemoryBudget` with `with_query_memory`.

### Changed

- The HTTP 503 for a query refused at memory admission now carries
  `code: "memory_pressure"`, `neo4j_code` and `gql_status`, like every
  other executor error body. The `error` text is unchanged.
- The row cap now also applies to the result of a few lookup and `DISTINCT`
  paths that returned early and skipped the per-operator guard.

## [3.2.0] - 2026-10-31

### Added

- **`POST /:namespace/v0/admin/restore` for `--multi-tenant` servers.**
  Restores a backup into a namespace that does not exist yet, through the
  server's own store. Until now a multi-tenant server on S3 had no working
  restore: it keeps namespaces at the bucket root, and `namidb restore`
  resolves every `s3://` URI under `<prefix or tenants>/<ns>/`. The body is
  `{"from": uri, "version"?: u64, "verify"?: bool}` and the response
  `{source_version, objects_copied, bytes_copied}`, like admin backup. It
  needs a read-write token and `--backup-target-uri`, which `from` must sit
  inside, and it shares the backup single-flight. There is no fencing, so
  the target must be fresh: 409 when it is open or being opened, is already
  being restored, or has a manifest pointer. While the copy runs, requests
  that would open the target get a 503. A missing source or version is a
  404. The unprefixed `/v0/admin/restore` resolves the namespace from
  `X-NamiDB-Namespace` or `--default-namespace`. Single-tenant servers have
  no restore route. A busy multi-tenant admin backup now says "another
  backup or restore is already running". Retrying a failed or
  interrupted restore is safe as long as nothing opened the target in
  between (route no traffic to it until the restore succeeds): the
  restore deletes an interrupted attempt's leftovers under a target that has
  no pointer, a failed copy (a `verify` mismatch included) deletes what it
  wrote, and the copy runs on its own task, so a dropped request does not
  abandon it. 404 means only a missing source pointer or version; an object
  missing from the backup mid-copy is a 500, as for backup.

### Security

- **`--backup-target-uri` is enforced on parsed URIs, not as a string
  prefix.** Admin backup `to` (single- and multi-tenant) and restore `from`
  must now use the prefix's scheme and bucket, stay at or below its path
  with no `.`, `..` or empty segments (percent-encoded forms included), and
  repeat its query parameters with the same values, adding only `ns`.
  Before, `file:///backups/../data?ns=x` resolved outside the prefix (on a
  multi-tenant `file://` store, into another tenant's live namespace), and
  any `&endpoint=`, `&allow_http=` or `&service_account=` after the prefix
  was honoured. On `file://`, the path must also resolve inside the
  prefix's directory. **Upgrade note:** put the store options in the
  prefix (`s3://bucket/backups?endpoint=…&region=…&allow_http=true`) and
  have clients repeat them; a request that adds or changes one is now
  refused with 403.

### Fixed

- **Opening a namespace that has a manifest body but no pointer adopts that
  body.** `ManifestStore::bootstrap` used to write the pointer to the
  existing `v0` and then serve an empty manifest, so a backup or restore
  interrupted between its `v0` and its pointer was shadowed by the first
  commit. A `v0` is written only after every object it names, so it is now
  loaded and served.
- **Numeric keys are indexed when the constraint or index is declared
  before the data** ([#200](https://github.com/namidb/namidb/issues/200)).
  `CREATE CONSTRAINT … IS UNIQUE` or `CREATE INDEX` on a label with no rows
  had nothing to infer a type from and declared the property `Utf8`. That
  placeholder then read as a String declaration forever: the equality
  sidecar filed no numeric key, `numeric_complete` stayed false, and every
  integer or float equality took the label scan (`SCAN FALLBACK (numeric
  postings 0/N SSTs)`) through any number of flushes and compactions. On
  20,000 nodes that was 5 lookups/s instead of 208. Such a declaration is
  now marked `type_pending`. The writer records the type of the first
  durable value written to it (staged rows, rolled-back writes and WAL
  replay included) and the next flush commits it as a schema change before
  building SSTs, so the "schema first, then load" order routes through the
  index like the "data first" one. As with any DDL that changes a label's
  String/Bool filter set, a vector or fulltext index on that label rebuilds
  once when the placeholder resolves to a non-String type. A pending placeholder also no longer
  wins the String tie-break in the shared sidecar, which had disabled the
  numeric index of a same-named property on other labels. Manifests without
  pending declarations serialize unchanged. A namespace whose 3.1.0
  manifest already committed the placeholder keeps its `Utf8` declaration
  (nothing in it tells a placeholder from a real one); reload it into a
  fresh namespace to get the numeric index.

## [3.1.0] - 2026-10-29

### Changed

- **Vectors, bytes and number lists go through the WAL and the memtable in
  binary.** A node record that carries one is now written as the binary
  exact record that `__binary_props` and the `.nloc2` tags 3/4 already use,
  instead of JSON text. Float bits are kept exactly, NaN payloads included.
  For 2,000 nodes with 1,024-float embeddings, WAL bytes went from 23.07 MB
  to 8.43 MB, upsert plus commit from 117 ms to 11 ms and flush from about
  610 ms to 315 ms. Records without such values stay JSON. The WAL format
  version is now 2: older JSON payloads and v0/v1 segments still decode,
  and 3.0.0 refuses the new segments (and ignores a memtable snapshot of
  this version), so flush before going back to 3.0.0.

- **A bare `LIMIT` over an expand no longer re-reads its seeds.** The seed
  pull grows its rounds (64 nodes, then four times more each round), and
  each round used to restart the node scan from the first id, so when few
  seeds expanded the rounds read 1.33 to 2.33 times a full pass. The
  limited node scan now takes the last seed id and starts after it:
  disjoint SSTs and leading row groups at or below it are skipped, the
  merge of overlapping SSTs and the memtable start past it, and label
  postings seek to it. On 6,000 nodes with one matching edge, the pull over
  overlapping SSTs went from 11,440 seed rows to 6,000. The cutoff that
  turned a labelled or filtered pull over overlapping SSTs into one full
  scan after 4,096 seeds is gone.

- **An `OPTIONAL MATCH` that names no outer variable runs once.**
  `MATCH (a:A) OPTIONAL MATCH (z:Z)-[:R]->(w) RETURN a, z` ran its pattern
  once per `a`; it now runs it once and gives its rows, or the NULL row,
  to every `a`. With 50 `a` rows and 4 `:Z` nodes the label rows read went
  from 250 to 54. A pattern or `WHERE` that reads an outer variable still
  runs per row.

- **`iter_edge_type` and `scan_edge_type(limit=)` no longer read the whole
  edge type first.** The edge cursor reads each forward SST about 1,024
  edges at a time, with just those rows' property pages. On a 16 MB edge
  SST the first batch of 1,024 edges reads 0.6 MB instead of 16 MB, and
  memory stays at about one chunk per SST. A full walk still reads each
  byte once with the default page cache (about 4 times with the RAM page
  cache off, since each chunk rounds its reads to 64 KiB pages). Edge SSTs
  written before 2.1.0 keep their single full read. The edge iterator now
  keeps its snapshot's files alive until it is dropped, like the node
  iterator.

- **Mid-sized label scans reconcile only the label's ids.** The first pass
  of the two-pass label scan put every stored node id into its
  last-writer-wins map. It now reads the label postings first and skips
  rows of ids no posting names. It still decodes the structural columns of
  every row. On 220k nodes over two overlapping SSTs, counting a 1/32 label
  went from 48 ms to 15 ms, a 1/8 label from 52 ms to 26 ms and a 1/4
  label from 57 ms to 40 ms; reading one property of a 1/4 label went from
  108 ms to 89 ms. Labels over half the rows keep the old pass, since
  there the postings cost what they save.

### Fixed

- **Deleting nodes turned the label postings route off until compaction.**
  A flush that only deletes nodes writes no label index, so the reader
  could not tell whether that SST held a member, and every postings route
  fell back to the structural scan. An SST whose rows are all tombstones
  is now known from its manifest stats to hold no live node, and its
  tombstones no longer count toward the label share that picks the route.

## [3.0.0] - 2026-10-29

### Breaking

- **`CALL algo.*` rejects option keys it does not read.** `algo.pagerank`,
  `algo.louvain`, `algo.label_propagation`, `algo.fastRP` and
  `algo.shortest_path` used to drop unknown keys, so `{dampng: 0.9}` ran
  with the default damping. They now fail with the list of allowed options,
  like the projection-only procedures already did. A query that passes a
  stray key, for example `algo.louvain({seed: 1})`, now errors; drop the key.
  The check runs before the graph is built, so it fails fast.

- **`algo.shortest_path` returns a fourth column, `path`.** A `YIELD` that
  names its columns is unaffected, but a call without `YIELD`, or a client
  that reads columns by position or count, now sees `node_id`, `distance`,
  `hops`, `path`.

- **Python `merge_nodes` now merges.** It used to replace the whole node,
  so a second call carrying only some keys dropped every other property,
  and a node with labels `A` and `B` merged under `A` lost `B`. Each row is
  now merged into the stored node: unmentioned keys are kept, a `None`
  value removes the key, and the label is added to the node's labels. Rows
  that repeat an id in one call merge in order. The stored nodes are read in
  one batch per call, not one point read per row. The old replace behaviour
  lives on as the new `put_nodes`, which skips the read and is the faster
  choice for a first load. In `put_nodes` the last row for an id wins, and
  unique constraints are checked against each id's final value only.

- **Python bulk rows take the node id from `_id`.** That matches `n._id` in
  Cypher, and leaves `id` free to be an ordinary property. Rows keyed by
  `id` alone still work, and the `id` value is now also stored as a
  property, so `n.id` and `WHERE n.id = $id` find the node instead of
  returning null.

- **Node SSTs and their exact record sidecars use a new format that 2.x
  cannot read.** Embeddings and other numeric arrays moved out of the
  overflow JSON (see Changed). Nothing in the manifest marks the change, so
  a 2.x binary or wheel still opens a store that 3.0 has written to or
  compacted, but any node read that touches an SST written or compacted by
  3.0 fails with a `corrupted artefact at ...` error (a node SST schema or
  column count mismatch, or `unknown exact node record encoding`), and its
  compaction fails too. A downgrade therefore needs a backup taken before
  the upgrade. Stores written by 2.x open and read as
  before. Their SSTs move to the new format when compaction merges them
  with newer data; a bucket that is already one fully compacted SST keeps
  the old layout until then.
- **A MATCH no longer binds one relationship twice.** Queries whose pattern
  could walk the same relationship more than once now return fewer rows.
  See the entry under Fixed.

- **An OPTIONAL MATCH matches its whole pattern or nothing.** A pattern with
  more than one hop, a `WHERE`, or inline properties used to keep the part
  that matched and pad the rest, or drop the row. Such queries now return
  the rows Cypher does. See the entry under Fixed.

### Added

- **macOS x86_64 Python wheel.** Intel Macs and x86_64 Pythons on Apple
  silicon (a Rosetta terminal, `python3-intel64`) found no matching wheel,
  fell back to the sdist and failed without a Rust toolchain. The release
  now ships a `macosx_*_x86_64` wheel, cross-built on the arm64 runner and
  smoke-tested under Rosetta.

- **`algo.shortest_path` takes an optional `target`.** It used to ignore
  `target` and return the distance to every reachable node. With a target it
  returns one row (none when it is unreachable) with `node_id`, `distance`,
  `hops` and `path`, the source to target node sequence with labels and
  properties. In the default direction the search runs on the stored
  adjacency without loading the projected graph, so it only reads the part
  of the graph it explores before reaching the target; an unreachable target
  still explores everything reachable from the source. With `direction:
  'reverse'` or `'undirected'` it builds the projected graph first, like the
  untargeted call.
  A null `target` is treated as no target. Without a target, `path` is null
  and the other columns are unchanged. The MCP `graph_algorithm` tool takes
  the same `target` for `shortest_path` and returns the route; a `target`
  that is not a string is rejected.

- **`Client.sweep(min_age_secs=60, dry_run=False)`** in the Python client
  deletes objects no manifest version references any more and reports what
  it removed. `aborted_by_pin` in the report is true when a pin lease landed
  mid-sweep and nothing was deleted, so the sweep should be run again.

- **Python: `Client(uri, read_only=True)` reads a namespace without taking
  it from its writer.** Opening any `Client` used to claim the writer
  epoch, so a notebook that only wanted to look at the data fenced the
  process loading it. A read-only client loads the current manifest,
  replays the unflushed WAL so it sees every commit, and holds a retention
  lease, renewed in the background, so the writer's cleanup keeps its
  files. `refresh()` moves it to the newest commit, and a read on a
  version more than an hour old, or whose lease may have expired,
  refreshes on its own so a forgotten reader cannot hold back cleanup
  forever. `close()` (or a `with` block) drops the lease, and a read after
  that reloads the newest version under a new one. A read that times out
  while the client renews or refreshes leaves no lease behind and drops
  none another read still needs. Every mutator
  raises `PermissionError`. The storage side is
  `namidb_storage::ReaderSession`.

- **Python: `timeout_ms` and `max_rows` on `cypher` / `acypher`.** Both
  are keyword-only and off by default. They raise the new
  `namidb.QueryTimeoutError` (a `TimeoutError`) and
  `namidb.QueryRowCapError` (a `RuntimeError`). The timeout also bounds
  a write's wait for the client's lock behind another write, a read-only
  client's refresh, and a write's commit. A timed-out write is
  discarded, not committed.

- **Python: `limit=` on `scan_label`, `scan_label_arrow` and
  `scan_edge_type`, plus `iter_label` / `iter_edge_type`.** The iterators
  are lazy: `next(iter(c.iter_label("Artifact")))` used to decode all
  1.87M rows before the first one came back, and now reads one batch of
  1,024. Each step pulls the next batch with the GIL released, resuming
  the id-ordered merge of the memtable and every node SST where the last
  one stopped, so a batch reads the id, tombstone, lsn and label columns
  of the row groups it reaches and point-reads only the rows it returns.
  This holds on overlapping SSTs too. An SST whose label counts rule the
  label out, and whose versions are all older than any of the label's, is
  skipped, so a small label written after a big load does not walk the big
  one first. Walking the whole label reads each stored
  record about once. An iterator reads from the version that was current
  when it was created, and keeps that version's files alive against
  compaction and sweeps until it is dropped (on a `read_only` client,
  `close()` drops those leases too), so writes that land meanwhile do not
  show up half way through. A step that fails ends the iterator: later
  steps raise again instead of resuming after the lost batch. The `scan_*`
  calls stay lists. An edge iterator, and `scan_edge_type(limit=)`, still
  read the type's SST files and decode their property strings in full
  when they start, since edge SSTs have no ranged scan yet, and the
  iterator holds them until it is dropped; only the JSON parsing and the
  dicts are done per batch. Storage callers get the same through
  `Snapshot::label_scan_cursor` and `Snapshot::edge_scan_cursor`. The
  limited scan over overlapping SSTs that these share now also stops on a
  query timeout between row groups.

- **`--fence-policy` (`NAMIDB_FENCE_POLICY`) decides what a fenced writer
  does.** Until now a server whose namespace was claimed by another process
  always reopened, which takes the epoch back and fences the other process
  in turn. Two pods on one namespace during a rolling deploy kept doing that
  to each other, failing in-flight writes and replaying the WAL on every
  round. `steal` (the default) keeps the old behavior. `yield` leaves the
  namespace to the new owner and reports the writer degraded, so readiness
  goes 503 and the orchestrator stops routing writes there. A yielded writer
  stays down for the life of the process (or of the open namespace in
  `--multi-tenant` mode), even when a later flush or write on it fails with
  a different error. A poisoned session or a plain CAS loss still reopens
  under both policies, but under `yield` that reopen yields instead when
  another process already holds a newer epoch. That includes a claim caught
  halfway, which shows up on this side as a CAS loss rather than a fence.

- **`NAMIDB_MAX_CONCURRENT_QUERIES_PER_NAMESPACE` caps reads per
  namespace.** The read admission gate is process-wide, so in
  `--multi-tenant` mode one busy tenant could hold every permit and make the
  others queue into the retryable "too many concurrent queries" error. With
  this set, each namespace also gets its own cap, taken before the global
  one and inside the same admission window. Off (`0`) by default. The
  rejection names whichever of the two gates was full.

### Changed

- **Embeddings are stored in binary, not as JSON text.** A vector, an int8
  vector, a byte string or a list of numbers (what a Python list of floats
  becomes through a Cypher parameter) used to be written into the node's
  `__overflow_json` column, so a 1,024-float embedding was about 20 KB of
  decimal text that every read of the row parsed, whether or not it asked
  for the embedding. Node SSTs now carry those values in a new
  `__binary_props` column, in the same binary encoding the property pages
  use, and the footer lists which names the column holds. A projection that
  names none of them (`RETURN c.kind`) never reads the column, and one that
  does reads the floats without parsing text. The exact records behind point
  lookups and label postings (`.nloc2`) moved to the same binary encoding.

  The overflow JSON itself is now parsed selectively under a projection:
  keys that were not asked for are skipped without building a value, which
  also speeds up SSTs written by 2.x that still hold embeddings there. Those
  SSTs keep reading as before, alongside new ones, with the newest version
  of each node winning. Compaction writes them in binary when it merges
  them with newer SSTs; a lone, fully compacted 2.x SST is left as it is,
  since rewriting a multi-gigabyte vector corpus only to change its layout
  would cost more than it saves.

  On a 200k-node store with 4,096 1,024-float embeddings, reading the
  `name` of those 4,096 nodes through their exact records took 53 MB of
  reads and 193 ms in the 2.x layout and takes 45 MB and 58 ms now. Through
  the property pages, the default when they exist, it was already 60 ms.

- **An unindexed vector search reads only the embedding until it has its
  top k.** `search.vector`, `search.hybrid`, `db.index.vector.queryNodes`
  and an `ORDER BY cosine_similarity(...) LIMIT k` query without a usable
  vector index used to load every node of the label in full before
  ranking. Without a filter they now read only the vector property and load
  the k winners whole afterwards. With a filter they still load every node,
  since the filter may read any property. On 400 nodes with 32 KB of text
  each, a k of 1 went from 8 MB read to under 3.3 MB.

- **A projected scan of a small label over overlapping node SSTs no longer
  reads every node SST.** `MATCH (d:Device) RETURN d.name` and
  `RETURN id(d)` took the two-pass label scan, whose first pass reads the
  id, lsn and label columns of every node in the store. A label holding at
  most 1/64 of the node rows now resolves its members through the label
  postings and reads only their records. Measured on 220k nodes in two
  overlapping SSTs with 128 Ki-row groups and 9 devices: `RETURN d.name`
  went from 48 ms to 0.5 ms and `RETURN id(d)` from 41 ms to 0.5 ms, both now
  reading one block per device per SST. `scan_label('Device')` was already
  on that route and takes 0.6 ms. Larger labels keep the two-pass scan,
  whose second pass decodes properties for the label's own rows only.
  That is why node SSTs are still not split by label: on these numbers the
  remaining cost of a label read is the structural pass of a mid-sized
  label, about 40 ms per 220k nodes, not other labels' properties.

- **Namespace names can contain `_`.** `forensic_case` used to be rejected
  as an invalid namespace. The first character still has to be `[a-z0-9]`.

- **`memory://` takes `?ns=` like the other schemes.** `memory://?ns=acme`
  and `memory://acme?ns=acme` both open `acme`. A URI whose host and `?ns=`
  disagree, or that carries any other parameter (say a mistyped `?nss=`),
  now fails with a clear error instead of an invalid-character one.

- **Label scans over overlapping node SSTs no longer load whole SST files.**
  A denser label, or a projected scan that is better served by property
  pages, now runs in two passes. The first reads only the id, tombstone,
  lsn and label columns of each SST and settles which version of each id
  wins. The second reads properties for the winning rows of the label only:
  from property pages for a projected scan, or from Parquet with a row
  selection that skips every other page. Counts and `RETURN id(n)` style
  scans stop after the first pass. Any mismatch between the passes falls
  back to the full reconciliation. This also covers the BM25 and hybrid
  search label walks. `SstCache::label_selected_node_rows()` reports how
  many label rows had their properties read, here or from property pages.

- **The embedded Python client now compacts and reclaims space on its own.**
  It has no maintenance loop like the server, so L0 SSTs piled up until
  someone called `compact()`, and even then nothing was deleted: merged-away
  L0 files and flushed WAL segments stayed on disk for good. `flush()` now
  runs a compaction pass once a bucket holds `compaction_l0_trigger` L0 SSTs
  (default 8, `0` turns it off), and every applied pass is followed by a
  sweep of objects written more than `auto_sweep_min_age_secs` ago (default
  60, `None` turns it off). The age counts from when a file was written, so
  it is no grace period for a reader in another process. A
  `read_only=True` client is safe while it can write its retention lease
  under `manifest/pins/`, since every sweep honours it. One on read-only
  credentials gets no lease, and a server or the CLI reading the same
  directory holds none: turn the auto sweep off while one of those reads
  the graph.

- **Compaction scratch for a `file://` Python client goes under
  `<root>/.namidb-spool`.** It used to land in `/var/tmp` unless
  `NAMIDB_SPOOL_DIR` was set, which filled the system disk on large graphs.
  Pass `spool_dir=` to put it elsewhere. Text and vector index builds now
  honour the same directory instead of `/var/tmp` or `$TMPDIR`. The setting
  is process-wide and each new client resets it, and a spool dir that was
  deleted falls back to the default instead of failing every flush.

- **A compaction triggered by `flush()` that fails is a `RuntimeWarning`.**
  The flush is already durable at that point, so raising would tell a
  retrying caller its data was lost.

- **`scan_label_arrow` no longer emits two `id` columns.** A node loaded
  with the legacy `id` key keeps `id` as a property, which clashed with the
  metadata `id` column and made `table["id"]` raise. A property that only
  repeats the node id (in any UUID spelling, upper case included) is
  dropped from the table, and any other property
  named like a metadata column comes back as `property.<key>`.

- **Bolt read transactions no longer take the writer lock.** Neo4j drivers
  send every managed read (`session.execute_read`) as `BEGIN {mode: "r"}`,
  but the server ignored the access mode and held the writer lock for the
  whole transaction. Driver reads queued behind each other and behind every
  write, and failed with a busy error after `--writer-lock-timeout`. A read
  access mode transaction now reads the snapshot published at BEGIN without
  touching the writer, and a write inside it fails with
  `Neo.ClientError.Statement.AccessMode`. Write mode transactions are
  unchanged. In `--multi-tenant` mode a namespace with an open read
  transaction is never evicted as idle, so a reopened copy of it cannot
  compact and sweep files that the transaction's snapshot still reads.
  Embedders get a new `Backend::begin_tx_on_mode` method whose default
  ignores the mode, so other backends keep working as before.

### Fixed

- **A float could come back one bit off.** Node properties pass through
  JSON on their way from the WAL to a flush and into the Parquet rows a
  compaction writes, and the JSON parser could round a 17-digit double to
  its neighbour. Point lookups and property pages keep the exact value, so
  one embedding could read back with different bits on a lookup and on a
  scan. Floats are now parsed exactly. The exact parser costs about 9 ns
  more per float, which did not show up in a flush or a compaction of
  4,096 nodes with 1,024-float embeddings (both about 15 s either way).

- **A MATCH could bind the same relationship to two of its relationship
  variables.** Cypher requires every relationship in one MATCH pattern to
  be a different relationship, but each hop only kept its own variable
  length walk from repeating an edge. `MATCH (a)-[:K]-(b)-[:K]-(c)` walked
  every edge out and straight back, so a 2-hop chain counted each `a = c`
  return trip, and `MATCH (a)-[:K]->(b), (x)-[:K]->(y)` paired every edge
  with itself. Every relationship of a MATCH clause, named or anonymous and
  across its comma-separated parts, now differs from the others, in the
  flat and factorized executors and in the WCOJ join, including
  variable-length hops mixed with fixed ones. An `OPTIONAL MATCH` applies
  the rule inside its own pattern and pads NULLs when it rules out every
  match, and so does a pattern in `WHERE`, `EXISTS(...)` or a pattern
  comprehension. Separate MATCH clauses still do not constrain each other,
  as in Cypher.

  This changes results: such queries now return fewer rows, the ones a
  Cypher database returns. Hops whose types cannot overlap are not
  compared. With `NAMIDB_WCOJ=1`, two comma-separated cyclic parts that
  share an edge type now run on the regular join, since the second has to
  check the first part's relationships.

- **An `OPTIONAL MATCH` kept half a match.** Each hop of the pattern was
  optional on its own, so `MATCH (a) OPTIONAL MATCH (a)<-[:K]-(b)-[:K]->(x)`
  returned `b` with a NULL `x` for every `b` that had no second hop, next to
  the full matches, instead of the full matches alone or one row with `b`
  and `x` both NULL. The same split hit a `WHERE` on the OPTIONAL MATCH,
  which dropped the row when it ruled out every match instead of padding
  it, inline properties on the far node (`(b {n: 1})`), which were ignored,
  and a pattern that starts at a new node (`OPTIONAL MATCH (z:Missing)`),
  which dropped the row. Such a pattern now runs as a plain MATCH for each
  incoming row, and the row is kept once with every new variable NULL when
  it finds nothing. That works after a write clause too (`MERGE (a) WITH a
  OPTIONAL MATCH ...`), its `WHERE` and an `id()` or index pin on its new
  start are used as in a plain MATCH, and a bare `LIMIT` above it stops
  reading its input once it has enough rows. A single hop from a bound node
  with none of those still runs as before.

- **A chained `OPTIONAL MATCH` failed when an earlier one found nothing.**
  `OPTIONAL MATCH (a)-[:R]->(b) OPTIONAL MATCH (b)-[:S]->(c)` raised
  "Expand source `b` is not a Node" for every row where `b` was NULL. A NULL
  source now pads the rest of the pattern with NULLs under `OPTIONAL MATCH`
  and yields no rows under a plain `MATCH`, in the flat, shortest path and
  factorized executors alike. Other non-node sources still raise the error.

- **`MATCH (x)-->(y) RETURN x, y LIMIT 10` read every node before the first
  edge.** A bare `LIMIT` over an expand from an unlabelled (or labelled)
  scan ran the scan in full to feed the expand, which on a 2.4M node graph
  was enough to get the process killed for memory. The scan is now pulled in
  growing prefixes (64 nodes, then four times more each round) until the
  limit is filled, and the rows are the same ones, in the same order, as
  before. This also works while nodes sit in the memtable or node SSTs
  overlap (with random ids, such as uuid5, any store with more than one node
  SST): a limited scan there merges the SSTs in id order, reading only the
  id, tombstone, lsn and label columns plus the columns a pushed down filter
  tests (from property pages when the SST has them, so a filter on a small
  property does not read the embeddings), keeps the newest version of each
  id, tests the filter on that version, and stops once it has the rows it
  needs. It then reads the properties of those rows only, from the SST row
  that won, so a node the filter rejects costs no point read. A labelled
  scan still tries the label postings first, and a filter on an indexed
  number the range index, which now confirms candidates in id order and
  stops at the limit instead of looking up the whole matching window. Each
  round of the seed pull restarts the scan from the first id, so when few
  seeds expand the rounds read between about 1.3 and 2.3 times what one
  full pass would. A labelled or filtered seed pull over overlapping SSTs
  still makes its round after 4,096 seeds one full scan, since the postings
  and the range index redo their whole prefix each round. Resuming each
  round after the last seed would avoid both but is not done yet.

- **The query row cap did not bound memory for a node scan.** With a row cap
  in scope (`NAMIDB_QUERY_ROW_CAP` on the server), `MATCH (n) RETURN n`
  loaded every node and only then reported the cap. The scan now stops one
  row past the cap and fails with the same error, in the flat and factorized
  executors. On node SSTs that overlap, filtered and labelled scans go
  through the same id-ordered merge as a `LIMIT`, so they also stop one row
  past the cap and hold no more rows than that. When the manifest
  shows the scan cannot reach the cap, it keeps the plain read, so the SST
  body is still cached across queries. A `LIMIT` that the first seeds of an
  expand already fill no longer trips a row cap smaller than the seed batch.

- **`OPTIONAL MATCH p = ...` did not give a NULL `p` when nothing matched.**
  A variable-length or `shortestPath` path was left unbound, so `RETURN p`
  failed with "binding `p` not bound", and a fixed-length path came back as
  a path holding NULL elements. Both are now NULL.

- **`WHERE id(n) IN $ids` scanned the whole label.** Only `id(n) = $x` was
  turned into a point lookup, and only when it was the entire `WHERE`. An
  `IN` list, an id equality next to another condition (including an inline
  `{k: v}` on the first node of a longer pattern), and the
  `UNWIND $ids AS x MATCH (n) WHERE id(n) = x` workaround all fell back to
  a full scan plus filter. They now seek each id, and the ids of one lookup
  are resolved in a single batched read instead of one cold read per id.

  An id seek now behaves exactly like the filter it replaces: a null, a
  non-string or a malformed id matches no node instead of failing the
  query, and only the lowercase id string that `id()` returns matches. An
  upper-case or braced UUID, or a node passed where its id was meant
  (`WHERE id(b) = m`), used to find the node through `id(n) = $x` while the
  same value found nothing in any other spelling of the query. One
  difference remains: `id(n) IN $ids` with a value that is not a list
  fails with an UNWIND error, as Neo4j also rejects it, where the scan
  returned no rows.

  `MATCH (n:L {_id: $x})` still accepts any UUID spelling and a node, like
  `CREATE (n:L {_id: $x})` does, but a null or malformed `_id` now matches
  nothing instead of failing the query.

- **`RETURN id(t)` decoded every expanded neighbour.** A target used only
  through `count(t)` or `count(id(t))` already skipped loading its row, but
  projecting `id(t)` or `elementId(t)` counted as reading the whole node, so
  listing the ids around a hub decoded the properties of every neighbour.
  It now takes the same id-only route. A target that a later pattern
  matches again with a label (`MATCH (m)-->(p) MATCH (c)-->(p:Person)`) is
  still loaded, since that label check needs the node's real labels; the
  id-only route used to drop every such row, which `count(p)` and
  `count(*)` already did before this release. When the later pattern starts
  at that alias (`MATCH (m)-->(p) MATCH (p:Person)`), its labels and inline
  properties used to be ignored, so rows for nodes that are not a Person
  came back. They now filter the bound node; under `OPTIONAL MATCH` a node
  that does not match keeps the row with the new variables NULL.

- **A pattern pinned by `id()` on its last node started from the first.**
  `MATCH (i:Identifier)-[:R]->(d:Device) WHERE id(d) = $id` scanned every
  `Identifier` and expanded forward, while the reversed spelling answered
  at once. The planner already re-anchored a pattern at a target pinned by
  an indexed property; it now does the same for `id(d) = ...` and
  `id(d) IN ...`, with or without a label on the target, unless a literal
  id list is longer than the label it would replace scanning. A longer chain
  of single hops is re-anchored at whichever node is pinned:
  `MATCH (i)-[:R]->(d)-[:S]->(p) WHERE id(p) = $id` starts at `p` and walks
  both hops backwards, and with `WHERE id(d) = $id` it starts at `d`, walks
  back to `i` and forward to `p`, also when only `id(...)` or `labels(...)`
  are returned. Labels, relationship filters, relationship uniqueness and a
  named path (`MATCH q = ...`) give the same rows as the written order. A
  chain with a variable-length or `OPTIONAL` hop keeps its written order.

- **A labelled hop decoded every neighbour to check its label.** When the
  query read a property of the target (`-[:R]->(t:Device) RETURN t.name`),
  each distinct neighbour was loaded first and the label was tested after,
  so a hub with 1.7M neighbours decoded 1.7M rows even if a handful were
  devices. A single hop now proves the label from the label index and
  loads only the nodes that carry it, and skips the others without a read
  even when the hop is too wide to keep its neighbours in memory. This also
  holds when node SSTs overlap, as they do once a store has more than one
  level: each neighbour is checked against the label index of the newest
  SST that can hold it, and the SST's node locator tells a newer version
  that is not a match from one that is not there, so a small recent flush
  without a bloom filter does not send every neighbour to the point reader.
  Only unflushed writes are read whole. If the overlapping SSTs also share
  a range of LSNs, every neighbour is read as before. Variable-length hops
  still visit every neighbour, since the label only decides which ones are
  results.

- **`id(n)`, `labels(n)` and `count(n)` decoded every property of `n`.** The
  planner treated any use of a node variable inside a function or an
  aggregate as a read of the whole node, so `WITH labels(n) AS l, count(*)
  AS c, collect(id(n))[0..1] AS s` parsed the overflow JSON (embeddings
  included) of every row it scanned. These calls now read only the id and
  label columns. `keys(n)`, `properties(n)` and a bare `n` still load
  everything.

- **A label scan on a store with more than one node SST decoded every node
  in the store.** Node ids are random, so two node SSTs always overlap in key
  range, and every label accelerator turned itself off. The fallback then
  parsed the overflow JSON of every row of every label and kept a full view
  of each one in memory before filtering by label. Reading 9 `:Device` nodes
  out of 2.8M took 23 s and 12.5 GB.

  The fallback now checks the label first. A row outside the label is kept
  only as a marker for last-writer-wins, so a newer version that dropped the
  label still hides the older one, and its properties are never decoded.
  The same applies to property-page projections.

- **`MATCH (n:L) RETURN n LIMIT k` and `count` read the whole store once
  there was more than one node SST.** The LIMIT prefix scan and the label
  index both required node SSTs with disjoint key ranges and an empty
  memtable, which a store with more than one level never has. They now work
  with overlap too: the label postings of every SST and the memtable ids
  that carry the label are merged in id order, each candidate resolves to
  its newest version, and versions that lost the label or were deleted are
  skipped. A LIMIT stops as soon as it has its rows and no longer fetches a
  full page of candidates first. Each skipped candidate makes the next batch
  of lookups larger, and on a dense label a LIMIT that keeps hitting stale
  postings (say after a bulk relabel) gives up and uses the id-ordered merge
  described above. Scans, filtered LIMITs and LIMITs above 4,096 rows take
  this route only when the label is at most a quarter of the node rows,
  memtable included, since each candidate is a full record lookup and a
  filter may reject them all. That includes the hidden limit a row cap adds
  to a node scan, so a capped query over a dense label is not looked up one
  record at a time. Counts and other unbounded id-only scans take it only
  for a label of at most 1/64 of the node rows; otherwise the first pass of
  the two-pass scan answers them without reading any property.

  Still open: a flush that only deletes nodes carries no label counts, which
  turns this route off until compaction. Node SSTs are still not split by
  label (see the label scan entry under Changed for why that was not
  needed).

- **Keywords work as property keys, map keys and aliases.** `RETURN e.by`,
  `SET n.end = 1`, `{order: 1}`, `RETURN x AS by` and
  `CREATE INDEX ON :Evt(order)` used to fail with E003 because `by`, `end`
  and `order` are reserved words. A word right after `.`, before `:` in a
  map, after `AS` or in an index property list can only be a name, so it is
  now read as one, spelled exactly as written. Variables and labels still
  need backticks (`` MATCH (`order`) ``), and so does a later reference to a
  keyword alias. A bare backtick-quoted variable now names its column
  without the backticks, like Neo4j: `` RETURN `order` `` gives a column
  `order` and `` RETURN `my node` `` a column `my node` (it used to be
  `` `my node` ``, backticks included).

- **`CALL algo.*` failed when a projected label or edge type had no data
  yet.** An edge type that was never declared and had no edges, or a label
  with no nodes, made the whole call error with `unknown edge type` /
  `unknown label`, so a pipeline could not name a type before ingest reached
  it. Such a label or type now just contributes no nodes or edges.

- **Re-upserting a node with its own unique value raised a constraint
  error.** The low-level Python writes (`upsert_node`,
  `upsert_node_with_labels`, `merge_nodes`) checked uniqueness as if the
  node were new, so writing a node again with an unchanged unique property,
  or listing the same id twice in one batch, conflicted with itself. The
  node's own row is now excluded from the check.

- **Python calls held the GIL for their whole duration.** A long query or
  WAL replay froze every other Python thread. Every blocking call now
  releases the GIL while it waits.

- **Python reads were serialised behind the writer lock.** `cypher` reads,
  `lookup_node`, `scan_*` and edge lookups held the writer mutex for the
  whole query, so two threads could not read at once, a long read stalled
  every write, and a bulk load stalled every read. Reads now run on the
  latest committed snapshot without the lock. Write statements are
  planned again under the lock.
  `sweep()` and the sweep after a compaction take their horizon from the
  oldest snapshot a read in the same process still holds, so they never
  delete files an in-flight read in another thread needs.

- **The external policy endpoint now receives the namespace.** The PDP
  request was documented with an `input.namespace` field, but nothing ever
  set it, so an OPA policy could not tell tenants apart. Queries and schema
  commands now carry the namespace they run against, over HTTP and Bolt.
  `AuthzHook::check` and `check_schema` take the namespace as a new
  argument.

- **A slow cold open no longer stalls every other tenant.** In
  `--multi-tenant` mode the registry held its map lock for the whole open of
  a new namespace (pointer resolve, segment listing, WAL replay) and for the
  wait on an evicted writer. Every request to every other namespace queued
  behind it, including ones that were already open. Each namespace now opens
  on its own slot, so only requests for the namespace being opened wait, and
  concurrent first requests for it still share one writer. An evicted
  namespace is still fully quiesced before anything reopens it.

## [2.6.19] - 2026-09-16

### Fixed

- **The numeric range index did nothing in the configuration NamiDB ships.**
  With `NAMIDB_LEGACY_PROPERTY_INDEX_MAX_BYTES=0` — the documented default
  and the one the container sets — a flush writes the paged body as the
  descriptor's own path and leaves the optional `paged` sidecar field empty.
  The range route read only that field, so it declined on the first SST for
  every numeric range query. Everything 2.6.15 through 2.6.18 added was
  inert for any operator following the README; ranges kept scanning exactly
  as before.

  The equality route never had the hole, and the range route now resolves
  the body the same way it does.

- **An empty memtable capped the range route at 256 candidates.** The budget
  divided the memtable's row count by a non-zero constant, so the "no
  memtable information" branch was unreachable and a settled store — where
  the memtable holds nothing — always derived zero, floored to 256. A
  1,000-row window over a 100,000-row label was handed to the scan despite
  being 31x faster through the index.

  Selectivity is now measured against everything the snapshot can account
  for, SSTs and memtable together, and the leaf-page bound is derived from
  that same budget instead of being a fixed number that silently became the
  binding one.

  Measured on a 100,000-row label: 100 rows 0.56 ms against 166 ms, 1,000
  rows 4.9 ms against 152 ms, 5,000 rows 32 ms against 162 ms. Windows past
  the budget decline to the scan at parity.

## [2.6.18] - 2026-09-11

### Fixed

- **A numeric range over a label that has not been flushed yet was served by
  the index and hydrated row by row, at twice the cost of the scan.** On
  60,000 memtable-resident rows, `WHERE v.idx > 30000` (matching half) took
  130.7 ms against the scan's 69.0 ms. It now declines and costs 66.8 ms.
  Selective windows are unaffected: 6.0 ms against 42.2 ms for nine rows.

  The route decides whether a window is selective enough by comparing it to
  the label's live row count, which it summed from SST descriptors. Before
  the first flush there are none, so the sum was zero — and zero was read as
  "no information, allow it" rather than "no information, be careful". That
  is not a rare state: it is every store between a bulk load and its first
  flush, which is exactly when the first query tends to arrive.

  The memtable's own size now bounds the route. Scanning a memtable is
  cheaper than scanning SSTs — it is already decoded and in memory — so the
  bar for using an index there is higher, not lower.

- `NAMIDB_NUMERIC_RANGE_MAX_CANDIDATES=0` now disables the range route
  instead of aborting the process (2.6.17 shipped this; recorded here
  because the release notes for it were incomplete).

## [2.6.17] - 2026-09-11

### Fixed

- **An indexed numeric range matching a large share of its label was still
  slower than the scan it falls back to.** 2.6.16 removed one half of the
  waste; this removes the half that actually dominated. On 60,000 rows,
  `WHERE v.idx > 30000` (matching half) went from 147 ms to 133 ms against
  an unindexed twin's 146 ms — from twice the scan's cost to slightly under
  it. Selective ranges are unchanged and remain 480x-1700x faster.

  The route bounded how many POSTINGS it would collect before declining,
  which bounds what the caller hydrates. But the cost of deciding to decline
  is the leaf walk itself — one sequential ranged read per page — and on a
  high-cardinality property a window matching half the label spans dozens of
  pages. The walk is now bounded in pages as well, so declining costs a
  fixed handful of reads whatever the window contains. A selective window
  touches one or two pages and is unaffected.

- `NAMIDB_NUMERIC_RANGE_MAX_CANDIDATES=0` now disables the range route
  instead of aborting the process. The label-relative cap clamped into an
  empty range, which panics — and release builds abort on panic, so a
  configuration value could take the server down at startup of the first
  range query.

## [2.6.16] - 2026-09-11

### Fixed

- **An indexed numeric range matching a large share of its label became
  slower than the plain scan it falls back to.** Found verifying 2.6.15
  against the published wheel: on 60,000 rows, `WHERE v.idx > 30000`
  (matching half) took 137 ms through the indexed property against 68 ms
  through an unindexed twin holding identical values. Selective ranges were
  unaffected and remain ~10x faster.

  The range reader stops its leaf walk as soon as the window exceeds what
  the caller will accept — but it then fetched the posting bodies for
  everything it had already selected, which the caller discards. On a
  high-cardinality property that is one external read PER KEY. It now
  returns as soon as it knows the window overflowed, so declining costs the
  leaf walk it had already paid for and nothing more.

## [2.6.15] - 2026-09-11

### Performance

- **A range predicate on an indexed numeric property is now served by the
  index instead of reading every row.** `WHERE n.amount > 1000`,
  `WHERE n.fecha >= ... AND n.fecha < ...`, `WHERE n.stock < 5` — the shapes
  a retail or clinical schema is built on — were completely insensitive to
  selectivity: on 160,000 rows, a predicate matching NOTHING cost 0.311 s and
  one matching half cost 0.340 s.

  | query | before | after |
  |---|---|---|
  | `WHERE t.idx > 999999` (0 rows) | 0.311 s | 0.000068 s |
  | `WHERE t.idx < -5` (0 rows) | 0.399 s | 0.000053 s |
  | `WHERE t.idx > 159990` (9 rows) | 0.292 s | 0.000109 s |
  | `WHERE t.idx > 1000 AND t.idx < 1100` (99 rows) | ~0.4 s | 0.000527 s |
  | `WHERE t.idx > 80000` (79,999 rows) | 0.340 s | scan, declined |

  The equality sidecar is a range-readable B+tree and its numeric key is
  order-preserving, so a key window is a value window: the reader descends
  once to the lower bound and walks the leaf level forward, reading the
  matching keys rather than the corpus.

  Candidates are confirmed with the same evaluator the scan uses, so the two
  routes cannot disagree — necessary, because the candidate set is
  deliberately a superset (the key is lossy above 2^53, a posting can name a
  stale version, and a raw string key can fall inside the numeric window).

  The route declines, and the scan runs as before, whenever it cannot be
  authoritative or cannot win: an unindexed property, a sidecar without
  numeric coverage, an open write transaction, or a window too wide relative
  to the label. That threshold scales with the label's live row count, which
  the manifest already carries.

  A range on an UNINDEXED property is unchanged and still reads every row.
  Node SSTs carry no per-property columns and the property pages carry no
  value statistics, so there is nothing to prune on; closing that is a
  storage-format change.

### Fixed

- **A negative literal bound never reached storage as a predicate.**
  `WHERE n.amount < -5` parses the sign as a unary operator, and predicate
  pushdown accepted only bare literals, so every negative bound — a
  temperature, a delta, a debit — was left entirely to the residual filter.
  `-i64::MIN` still is, rather than wrapping into a positive bound.

## [2.6.14] - 2026-09-11

### Performance

- **`CREATE INDEX` on a numeric property now accelerates equality.** It was
  accepted and did nothing: `MATCH (t {num: 12345})` scanned the whole label
  while the identical `MATCH (t {txt: '12345'})` served from the posting
  index. On 160,000 rows carrying the same key both ways, with an index
  declared on both, that was 1.603 s against 0.001 s — **1600x, purely
  because the property was numeric**. EXPLAIN said so in plain text:
  *"numeric equality is not posting-indexed; only String/Bool are"*. For a
  retail or clinical schema — quantities, prices, amounts, numeric product
  codes, foreign keys — that is most of the schema.

  Numeric equality is now served by the same sidecars a string key uses.
  Measured in-process against the route it used to take, on 160k rows:
  525 ms scan against 80 us index.

  `5` and `5.0` are one Cypher value, so both encode to one canonical key
  and share a posting. Above 2^53 that key is lossy and distinct integers
  can collide; every candidate is re-confirmed with Cypher equality before
  it reaches a result, so the collision costs a wasted candidate and never a
  wrong row.

  The key is also order-preserving, so the range-readable sidecar it lives
  in can later be positioned by value for `WHERE n.amount > x`. Raw IEEE-754
  bits sort negatives backwards, which an equality probe never notices —
  and which would have foreclosed every ordered read over those postings
  once the format was in the wild.

### Fixed

- **`POST /v0/admin/compact` returned 500 right after a `CREATE INDEX`** —
  which is exactly when an operator reaches for it, to materialize the index
  the DDL just declared.

  `CREATE INDEX` schedules its own backfill pass. The admin drain runs its
  passes outside the scheduler's admission, so the two ran concurrently, the
  DDL pass won the manifest install, and the drain's prepared plan named an
  input the winner had already merged away. Storage abandons such a plan
  with a precondition the compactor already labels "a competing compaction
  won the install race" — the drain reported it as a hard error whenever it
  happened on the first pass.

  Losing that race is not a failure: the merge was performed by whoever won.
  The drain now re-prepares against the manifest they left, bounded, and
  reports `races_lost` in its summary. The abandon messages also name the
  basis and manifest versions now, and distinguish a lost race from an input
  that changed and from a duplicated id.

### Compatibility

- Numeric coverage is recorded per sidecar in a new optional manifest field.
  Existing SSTs report no numeric coverage and keep the scan route until a
  compaction pass backfills their postings, which the DDL-backfill trigger
  now schedules; EXPLAIN reports the interim state as
  `numeric postings {covered}/{total} SSTs`. A rolled-back reader ignores
  the field and probes the widened sidecar exactly as completely as before.
- A property declared numeric on one label and textual on another keeps the
  scan route for numeric equality, so ordered string reads over the same
  sidecar stay correct.
- Numeric equality inside a write transaction also keeps the scan route: the
  transactional overlay distinguishes `5` from `5.0`, and a scan there sees
  the same uncommitted writes.

## [2.6.13] - 2026-09-10

### Performance

- **An expansion whose target carries no label no longer decodes a full row
  per endpoint.** The label-membership sidecar proves "carries label L", and
  an unlabelled target has no label to prove — so `MATCH (a)-[:R]->()` fell
  back to hydrating every endpoint purely to establish that it existed. At
  degree 160,000 with ~1 KB targets, `count(*)` over `()` took 2.23 s
  against 0.55 s for the labelled spelling; it now takes 0.53 s.

  Existence is proven by `try_batch_nodes_exist`, which ORs across the
  labels each descriptor actually holds — a node can never carry zero
  labels, since `CREATE (n {p: 1})` without one is rejected. It fails
  CLOSED: any descriptor that cannot be probed, a wide-schema descriptor
  past an 8-label bound, or an id no descriptor claims all fall back to
  hydration, because a descriptor skipped by mistake is a missing row
  rather than a slow one.

  The proof cannot be skipped: a dangling edge would become a phantom row.
  Cypher can no longer create one — a bare `DELETE` of a connected node is
  refused — but older data and the embedded `tombstone_node` API can still
  hold them.


## [2.6.12] - 2026-09-10

### Fixed

- **A `WHERE` comparing an integer property to a float literal — or a float
  property to an integer literal — silently returned NO ROWS.**
  `WHERE n.amount > 0` over a float column matched nothing, while
  `RETURN n.amount > 0` on the same row returned true: the same comparison
  disagreeing with itself depending on whether it was a filter or an
  expression. Affected `=`, `<`, `<=`, `>`, `>=` and `IN`, on both the
  memtable and the flushed-SST paths.

  Cypher compares numbers across Int and Float, and the executor already
  did (`is_equal` uses `(x as f64) == y`, `compare` uses
  `(x as f64).partial_cmp(y)`). The scan-side evaluator had no cross-numeric
  arms, so every mixed comparison fell through to "incomparable", which
  every caller resolves as `false`. It now mirrors the executor exactly.

  This also showed up as a route divergence: the same predicate matched
  through a composite index (which canonicalises numeric members to f64)
  and did not match through the single-property path, so adding an
  unrelated `AND` conjunct changed the answer.

  Row-group pruning shared the gap but was already fail-safe there — an
  incomparable pair resolved to `MaybePresent`, so it never over-pruned. It
  now compares, so a mixed predicate can also skip row groups.


## [2.6.11] - 2026-09-10

### Performance

- **An expansion target referenced only for its identity is no longer fully
  hydrated.** `count(t)`, `count(DISTINCT t)` and `count(id(t))` read nothing
  but the node id, yet any mention of the alias forced every column to be
  materialised. At degree 160,000 with ~1 KB targets they cost 2.2 s against
  0.55 s for the same query with the target unreferenced; they now cost
  0.55-0.64 s, a 3.5-4x improvement.

  The admitted forms are a WHITELIST, deliberately shallow: `count(x)` counts
  non-null occurrences, `count(DISTINCT x)` dedups on a fingerprint whose node
  arm is the id alone, and `id(x)` reads the id. An identity-only form nested
  inside a larger expression, a count over a property, or an alias that is
  ALSO read for a value anywhere in the statement all keep the full path — a
  new expression form must be added to the whitelist deliberately and can
  never inherit the fast path by omission.


## [2.6.10] - 2026-09-10

### Fixed

- **Deleting a connected node without `DETACH` now returns 409, not 500.** The
  error was raised as a runtime fault, so it fell to the unclassified arm and
  surfaced as `HTTP 500` with `Neo.DatabaseError` — a permanent caller mistake
  reported as a transient server fault. Retry middleware retried it forever,
  and it counted against server error budgets. It is now a constraint
  violation: `409 Conflict`,
  `Neo.ClientError.Schema.ConstraintValidationFailed`, `gql_status 23000` —
  exactly Neo4j's classification for this case. The message, which already
  named the remedy, is unchanged.

### Performance

- **`LIMIT` now bounds an expansion's work instead of costing the full
  traversal.** A pushed-down limit was checked only at the seed boundary, so
  the hop loop collected every partner and hydrated all of them before the
  truncation happened above the operator: at degree 160,000 with ~1 KB
  targets, `LIMIT 1` cost 2.04 s — the same as counting all 160,000 rows.
  Endpoints are now hydrated in consecutive windows, the per-edge loop runs
  over exactly one window, and another window is taken only if the limit is
  still unmet. `LIMIT 1` is 0.32 s and `LIMIT 25` is 0.31 s, a 6.5x
  improvement; a limit larger than the available rows costs what it always
  did.

  The window cannot simply truncate the endpoint list: the per-edge loop
  rejects edges on many paths (label mismatch, membership, the trail rule,
  visited pruning, an absent node), so hydrating "the first N" would return
  FEWER rows than requested. Windows are consecutive and re-entered until
  the limit is met, so the result stays an order-preserving prefix of the
  uncapped one. Restricted to single-hop, non-back-reference expansions
  outside shortest-path and endpoint-BFS modes, whose pruning state depends
  on observing a whole level.

  Verified live on a hub with 30,000 rejected neighbours among 40,000: every
  limit from 1 to beyond the total returns exactly `min(limit, total)` rows
  and matches the uncapped prefix.


## [2.6.9] - 2026-09-10

### Fixed

- **A relationship type written twice in an alternation no longer doubles
  every row.** `-[:E|E]->` returned each matching row once per listed type;
  `-[:A|B|A]->` returned the `:A` rows twice. A type alternation is a SET —
  RFC-024 defines the output as "one row per matching PATH, not one row per
  tuple", and a path is a sequence of actual edges, so writing a type twice
  cannot create a second edge. Both executors union one partner list per
  listed type, so the list is now deduplicated at lowering, preserving
  first-seen order. Genuine alternation, parallel-edge multiplicity and
  flat/WCOJ parity are unchanged.

  The likely way to hit this was never hand-written Cypher but a query
  builder joining a type list that was not itself deduplicated.


## [2.6.8] - 2026-09-10

### Fixed

- **`any()` / `all()` / `none()` / `single()` and list comprehensions over a
  target's property returned nothing.** The reference collector grouped
  quantifiers and list comprehensions with the closed pattern forms
  (`Exists`, `PatternComprehension`), whose binding reads genuinely happen
  inside their own sub-plan. A quantifier is not one of those — it is a plain
  list operation over a host binding. So `WHERE any(x IN t.tags WHERE x =
  'a')` never registered `t`, the expansion bound it as an id-only stub with
  no properties, `t.tags` read as null, and the predicate matched NOTHING. A
  silently empty result, not an error. `size(t.tags)` and `t.name` were
  unaffected, which is why this went unnoticed.
- **A `*0..n` pattern lost rows when its source carried more labels than the
  pattern named.** The zero-hop arm decides whether the source is itself a
  result by reading the labels off the row, and an id-only stub carries only
  the labels the previous expansion asked for. A node labelled `:T:U` bound
  by `->(t:T)` therefore failed `-[:S*0..2]->(u:U)` at zero hops and vanished
  from the result. An alias consumed as a zero-hop source is now excluded
  from the stub optimisation.


## [2.6.7] - 2026-09-10

### Fixed

- **An expansion whose neighbours carry mixed labels no longer does one
  uncached node read per edge.** This reverts a regression introduced in
  2.6.4. `batch_lookup_nodes` sweeps by id but FILTERS its output by the
  label it is given, so a batch asking for `:Green` drops every `:Red`
  neighbour; those ids are then absent from the materialisation map and the
  miss branch added in 2.6.4 falls through to `lookup_node_by_id`, the one
  node read with no cache tier. On a 40k-degree hub split evenly between two
  labels, `-[:N]->(t:Green) RETURN count(t)` went past a 120s deadline where
  2.6.3 answered in 0.22 s; it now takes 0.24 s. The expand batch asks for no
  label and re-proves the label itself, per edge, against the view it gets.
- The same filter was the whole cost of a variable-length traversal, since
  every hop shared the pattern's FINAL target label and therefore resolved
  nothing at intermediate hops. Measured on a 200x200 fan-out, 40,000 paths:
  `-[:A|B*2..2]->(x:LEAF)` 5.3 s to **0.21 s**, `-[:A|B*1..2]->(x:LEAF)`
  6.0 s to 0.22 s, and `-[:A|B*2..2]->(x:MID)` — a label matching nothing at
  the final hop — from exceeding the deadline to 0.16 s. Variable-length now
  matches the explicitly-spelled chain (0.13 s) rather than trailing it.


## [2.6.6] - 2026-09-10

### Fixed

- **Variable-length traversals of two hops or more no longer read one node
  per edge.** The batched endpoint materialisation was restricted to single
  hops, so every multi-hop traversal fell back to an authoritative point read
  per edge. On a 300x300 fan-out (90,000 paths), `-[:A|B*2..2]->` and
  `-[:A|B*1..2]->` both exceeded a 120s deadline; they now take 1.7s and
  0.4s, matching the explicitly-spelled two-hop form. The batch resolves by
  id across every node descriptor, so it describes nodes of any label — the
  property that made the single-hop restriction unnecessary. The far-end
  label still gates only whether a node is a RESULT, never whether it may be
  traversed.
- An expansion no longer builds a frontier on its final hop. The frontier
  feeds the next round, so on the last hop every entry is discarded
  immediately — after a deep clone of the row, its trail and its
  relationship list, per matched edge. This was already avoided for
  single-hop expansions; it is the same waste for the same reason at
  `hop == max`.


## [2.6.5] - 2026-09-10

### Fixed

- **A pattern with an anonymous intermediate node returned wrong rows.**
  `MATCH (a)-[:X]->()-[:Y]->(b)` re-anchored its second hop on the last
  NAMED binding instead of the anonymous node, so it planned and executed
  as `MATCH (a)-[:X]->() , (a)-[:Y]->(b)` — the one-hop neighbours crossed
  with themselves. The answers looked plausible, which is what made this
  dangerous: on a fixture where the correct result is `[Carol, Dave]` the
  engine returned `[Bob, Bob, Carol, Carol]`, and when the two hops used
  different relationship types it silently returned nothing at all. The
  chain now advances on the alias the hop actually bound, anonymous or
  not. This affects every release that supported multi-hop patterns.


## [2.6.4] - 2026-09-10

### Fixed

- **An expand whose target carries no label no longer reads one node per
  edge.** The 2.6.2 fan-out fix let a single hop consume its own prewarmed
  batch instead of re-reading each endpoint through the shared node cache,
  but it was gated on the target being labelled — so `(a)-[:R]->(x)` and
  `(a)-[:R]->()`, among the most common patterns in Cypher, kept the old
  per-edge path. On a 197k-degree hub the unlabelled and anonymous forms
  timed out at 300s where the labelled form took 3.5s; all three now cost
  about 2.8s and return the same rows. `batch_lookup_nodes` resolves ids
  across every node descriptor and uses its label argument only to
  namespace cache keys, so an empty label is a complete id-primary batch.
- A batch miss during expansion now falls back to the authoritative point
  reader instead of skipping the edge, so a batch that under-reports can
  no longer drop rows silently.


## [2.6.3] - 2026-09-09

### Added

- `POST /v0/admin/compact` drains L0 completely and blocks until the drain has
  landed, with `POST /:namespace/v0/admin/compact` and default-namespace twins.
  Background compaction is deliberately incremental (one bucket per tick),
  which is right in steady state and wrong right after a bulk load: an L0 left
  hundreds of files deep makes the next load an order of magnitude slower, and
  there was no way to ask the server to catch up. Write-role gated,
  single-flighted on its own permit, and registered outside the HTTP request
  timeout because a real drain runs for minutes. Responds with a JSON summary
  (`passes`, `l0_before`, `l0_after`, `source_ssts_removed`,
  `new_ssts_written`, `manifest_version`, `truncated`, and `error` when a pass
  failed after earlier ones had already committed).
- Compaction metrics gained an `admin` trigger label, so operator-requested
  drains are attributable in `/v0/metrics` alongside `periodic`/`reactive`/`ddl`.

### Fixed

- **Result columns now follow the `RETURN` clause instead of being sorted by
  name.** Rows are a `BTreeMap`, and every surface derived its column list by
  iterating one, so `RETURN 3 AS c, 1 AS a, 2 AS b` reported `[a, b, c]`. Bolt
  is positional by protocol and the Python client's `to_arrow`/`to_pandas`/
  `to_polars` carry the order into a dataframe, so any client reading a result
  positionally received the wrong column. The order is now taken from the
  plan's projection and applied defensively — it can only reorder, never
  rename or drop. HTTP, Bolt, the embedded Python client and the CLI now share
  one implementation. Statements with no rows report the result shape instead
  of an empty column list.
- Sustained memory-pressure rejection now logs at ERROR and names the
  longest-running in-flight statements. A run of refusals that lasts is an
  outage rather than a spike, and previously every pressure diagnostic was a
  WARN phrased without the words an operator greps for, so a memory-driven
  restart looked like a process that died for no reason. The refused query is
  usually innocent; the statements already inside are what hold the memory.
- A feature-gated compaction test called
  `node_descriptor_needs_non_record_migration` with a stale argument count.
  Only the `vector-index`+`text-index` job compiled it, so it broke that job
  across several commits while the default jobs stayed green; clippy now
  type-checks that feature combination too.


## [2.6.2] - 2026-09-09

**Fixed**
- A predicate on a WITH-renamed property stranded the index anchor and
  forced a full-label scan: `MATCH (v:VENTA)-[:R]->(p:PRODUCTO) WITH v,
  p.cod_item AS c WHERE c = '…'` planned a scan of every VENTA, while the
  identical query written with the equality inside the pattern anchored
  at PRODUCTO and finished instantly (sixth field report: the scan form
  ran 120s+ and took the process with it). Predicate pushdown now
  substitutes a projection alias back to the expression it binds and
  pushes the rewritten conjunct below the projection, so the existing
  anchor machinery sees it on the next fixpoint round. Computed aliases
  and DISTINCT projections are deliberately not substituted.
- Reverse expansion into a very high-degree node failed as a CLIFF, not a
  slowdown (instant at degree ~3.9k, fatal at ~53k) — and enabling
  `NAMIDB_ADJACENCY` made it arrive EARLIER. The hop prewarmed all
  distinct endpoints into the shared node cache and then re-read each one
  through it; once the endpoint set outgrew that cache the FIFO eviction
  discarded the prewarm's own earliest entries before the per-edge loop
  reached them, collapsing the hit rate to ~0% and leaving tens of
  thousands of sequential cold point reads. Three changes: a single-hop
  labelled expansion now consumes its own materialisation directly
  (bounded by `NAMIDB_EXPAND_TARGET_VIEW_BUDGET`, default 250k
  endpoints), `batch_lookup_nodes` resolves in chunks
  (`NAMIDB_BATCH_LOOKUP_CHUNK`, default 8192) so peak memory no longer
  scales with fan-out, and a single-hop expansion stops deep-cloning
  every matched row into a frontier that is never read.
- Two request deadlines overlapped silently: the outer HTTP ceiling
  (120s, env-only) could sit BELOW `--query-timeout`, so a query
  configured for 300s still died at 120s with a 408 instead of its own
  504. The ceiling is now a documented flag (`--http-request-timeout`,
  `0s` disables), its default is derived so it can never truncate the
  configured query/write budgets, and setting it at or below them warns
  at boot.

## [2.6.1] - 2026-09-09

**Fixed**
- A label-disjunction source defeated the anchor inversion: `MATCH
  (o:OFERTA|PROMOCION)-[:VIGENTE_EN]->(f:FECHA {fecha: X})` re-scanned
  the WHOLE namespace and walked every edge per date (a fifth field
  report measured 20s per date — worse than the unanchored 156s form),
  because the disjunction lowers to an unlabeled scan behind an OR
  label filter the pass refused to cost. The inversion now sees through
  a PURE label disjunction (its selectivity is the sum of the disjunct
  labels — as knowable as a labeled scan), anchors at the dated target,
  and re-attaches the OR filter over the anchor's small neighbourhood.
  Arbitrary source filters still block the inversion as before.
- `count(DISTINCT p)` deep-cloned the whole node value — property map,
  embedding vectors and all — once per input row just to fingerprint 16
  bytes of identity (~1GB of transient allocation on a 160k-row
  aggregation over vector-bearing nodes). Bare-variable aggregate
  arguments now borrow the row's binding; dedup semantics are unchanged
  and were already by IDENTITY (same node id with different property
  maps is one distinct entity — now pinned by test). The fifth field
  report's 230s/117s `count(DISTINCT ...)` deaths themselves were the
  pre-2.6.0 per-row lookup pathology (fixed in 2.6.0 by #168/#169) —
  verified unreproducible on 2.6.0 across cardinalities, value shapes,
  and storage tiers.

## [2.6.0] - 2026-09-09

**Added**
- Schema introspection now works on every surface: `CALL db.labels()`,
  `CALL db.relationshipTypes()`, `CALL db.propertyKeys()`, and
  `CALL db.schema.visualization()` are dispatched in the query engine
  (previously the first three existed only as a Bolt connection shim and
  HTTP/Python/CLI/MCP got "unknown procedure namespace `db`";
  visualization existed nowhere). Served from manifest-cheap snapshot
  data — no scans; visualization emits virtual nodes with stable ids so
  tooling can diff successive draws; propertyKeys includes unflushed
  memtable data. The CLI also gained `SHOW CONSTRAINTS` / `SHOW INDEXES`
  interception (previously errored).

**Added**
- Server-side read admission (fourth field report, item 64): every read
  acquires a process-wide concurrency permit
  (`NAMIDB_MAX_CONCURRENT_QUERIES`, default `max(4, cores)`, `0`
  disables) with a bounded queue wait
  (`NAMIDB_QUERY_ADMISSION_WAIT_MS`, default 5000) before executing;
  waiting past the window returns a retryable 503 (Bolt: transient
  error) naming the knob — nine parallel large aggregations used to
  exhaust a container that handled them serialized, with nothing
  bounding them. The scan gate stays nested inside; writes are
  unaffected (they serialize on the writer); Bolt admission waits are
  raced against client disconnect.

**Fixed**
- `file://` stores on macOS bind mounts (Docker Desktop's gRPC-FUSE) no
  longer fail reads with `Request precondition failure`. The local
  backend's ETag is stat-derived (`{inode:x}-{mtime:x}-{size:x}`) and
  gRPC-FUSE churns the synthetic inode even for unmodified files, so the
  `If-Match` pin on every SST range read rejected healthy data. Local
  objects are create-only (written once under a fresh UUID name, never
  modified), so `file://` reads now pin the immutable path instead of the
  ETag — the shared range cache stays on, keyed per store instance.
  `NAMIDB_LOCAL_ETAG_PIN=1` restores the previous ETag pin.
- A dying server could exit 0 in near silence (fourth field report,
  item 61). Shutdown is now attributed: the signal handler logs
  SIGINT/SIGTERM at WARN with resident/max memory bytes and the
  rejected-query count on the same line, so "shutdown under memory
  pressure" is greppable. The shutdown channel closing without a real
  signal — previously indistinguishable from a clean SIGTERM — now logs
  at ERROR and exits nonzero, and a failed signal-handler registration
  is logged once and never mistaken for a received signal. In-flight
  Bolt sessions, which used to be abandoned the moment HTTP finished
  draining, are drained behind a bounded permit barrier (25s, with the
  abandoned count logged on timeout) before the process may return.
  Memory-governor admission rejections, previously mute 503s/Bolt
  failures, log at WARN rate-limited to one line per second, and a boot
  with the governor disabled inside a container that has a finite
  cgroup memory limit now warns to set `NAMIDB_MEMORY_MAX_BYTES=auto`.
- Non-unique `CREATE INDEX` point lookups were ~70x slower than unique
  constraints on identical data (fourth field report: 14.1ms vs 0.2ms,
  33min vs 47s for a 160k-fact load — and the load-time churn inflated
  the store 8.4x). The labeled non-unique equality arm now batches the
  WHOLE statement like the unique arm always did (one claimant pass, one
  multi-value sidecar probe per SST, one batched confirm), and pinned
  sidecar sources are cached per snapshot so repeated probes stop paying
  a fresh HEAD each. Results are unchanged, including duplicate lookup
  values and mixed-type UNWIND lists.
- A topology-only reverse expansion into a high-degree node could run
  for minutes (53k-degree: >300s): with no CSR cache configured, the
  fallback hydrated O(degree) property rows per probe for edges whose
  properties the query never reads, and the expand executor re-fetched
  the full partner list for EVERY input row binding the same node
  (159,804 rows x 53,473 degree never terminated). Topology mode now
  serves from a slim identity merge (no property hydration), and the
  expand operator memoizes partner lists across its input rows (bounded
  at 1M memoized edges; Arc-shared, so a repeated tail is O(1)). The
  boot log also explains `adjacency_cache_bytes=0` (the CSR tier is
  opt-in via NAMIDB_ADJACENCY) instead of looking like a budget bug.
- `SHOW INDEXES` returned `[]` on a database whose only declarations are
  unique constraints, so tooling could not discover the keys. A
  single-property unique constraint IS index-backed (one equality
  sidecar); it now appears as its backing `RANGE` index under the
  constraint's name. Composite unique constraints stay absent on
  purpose: they are enforced by tuple scan on write and have no backing
  lookup structure to advertise.

- The search DDL now accepts the Neo4j 5 spellings alongside the native
  syntax, so tutorials and driver snippets paste in unchanged:
  `CREATE VECTOR INDEX name FOR (n:Label) ON n.prop OPTIONS {indexConfig:
  {vector.dimensions: 768, vector.similarity_function: 'cosine'}}`
  (keys bare or backtick-quoted, with or without the `indexConfig`
  wrapper) and `CREATE FULLTEXT INDEX name FOR (n:Label) ON EACH
  [n.title, n.body]`. Both dialects parse to the identical clause, so
  `IF NOT EXISTS`, `SHOW INDEXES`, and the drop statements behave the
  same regardless of the spelling used. An unknown OPTIONS key errors
  naming the supported ones; an OPTIONS map missing the dimension or
  similarity function errors with both spelled out instead of guessing.
- A build compiled without `vector-index`/`text-index` now rejects the
  corresponding CREATE/DROP statements with a message naming the missing
  build feature (and noting the official Docker image and release
  binaries include it), instead of a misleading "must be the sole
  statement" complaint on a statement that was already sole.


**Changed**
- `--write-timeout` (`NAMIDB_WRITE_TIMEOUT`) gains its own 60s default
  instead of inheriting the 30s `--query-timeout`: a legitimate bulk-load
  statement outlives any sane read budget, and since 2.5.0 the durability
  tail is deadline-bounded on its own, so the write timeout no longer
  needs to double as that safety net. For bulk loads, set
  `NAMIDB_WRITE_TIMEOUT=0s` (unbounded) or chunk the writes; `0s` keeps
  meaning disabled.

## [2.5.1] - 2026-08-30

**Fixed**
- A single `UNWIND range(1, N)` read could OOM-kill the whole process:
  `range()` materialised its full list and the unwind loop expanded every
  row BEFORE the row cap was evaluated, so on a 4 GB container ~3M rows
  errored cleanly, ~4M dropped the connection, and ~5M died with exit
  137 — a full write outage from one statement. Two guards close the
  class: when a row cap is in scope, `range()` longer than the cap is
  rejected before it allocates (with the interrupt taxonomy preserved —
  a timeout/cancel that fires inside a long range build surfaces as
  timeout/cancelled, not an argument error), and the unwind expansion
  checks the cap incrementally so memory is bounded at cap + one stride
  for any N. Embedded/CLI use without a scoped cap is unchanged.
- The item-59 deferred hazard is closed: the HTTP write section (lock →
  stage → commit → recovery) now runs on a shielded task, so the request
  TimeoutLayer firing or the client disconnecting can no longer drop the
  handler future mid-durability — the commit reaches its definite
  outcome, the snapshot republishes, and the writer is released cleanly
  even when nobody is left to read the response. The admin cancel flag
  is re-scoped onto the shielded task, so item-56 cancellation still
  works.
- Multi-tenant deployments gained the unprefixed
  (`X-NamiDB-Namespace`/default-namespace) twins of
  `/v0/admin/queries[/:id/cancel]` — polling the bare path returned 404
  while every other admin route accepted the header form.


## [2.5.0] - 2026-08-29

**Added**
- Operators can now see and kill in-flight queries: `GET /v0/admin/queries`
  lists them (id, protocol, namespace, sanitized statement, elapsed) and
  `POST /v0/admin/queries/:id/cancel` aborts one at the executor's
  cooperative probe points — the same ~hundred sites the query timeout
  uses, covering reads and writes over HTTP and Bolt, single- and
  multi-tenant (namespace-scoped: a tenant token can neither see nor
  cancel another tenant's queries). A cancelled write surfaces
  "query cancelled by administrator" (HTTP 409 `cancelled`,
  Bolt `Neo.TransientError.Transaction.Terminated`), discards its staged
  batch through the same recovery path an error takes, and leaves the
  writer immediately usable. Both routes sit behind auth and the
  write-role gate; statement text never reaches unauthenticated
  `/v0/metrics`. Found along the way: a bare giant `UNWIND range(...)`
  expansion had no cooperative probes at all — it could neither time out
  nor be cancelled; the loops now probe like every other operator.
- The static auth tokens file hot-reloads: the server re-reads
  `--auth-tokens-file` on `--auth-tokens-reload-interval` (default 10s,
  `0s` disables) and swaps the token set atomically, so onboarding or
  rotating a tenant's token no longer restarts every namespace. Change
  detection is content-compare (rename-safe); a malformed, truncated, or
  emptied file keeps the last good set serving — a reload can never
  widen access or flip auth open. Revocation applies to new requests and
  new Bolt LOGONs immediately; live single-tenant Bolt sessions keep
  their LOGON principal (documented in docs/multi-tenancy.md).

**Fixed**
- A write's durability tail (WAL PUT + manifest body PUT + pointer CAS +
  orphan retries) ran OUTSIDE the scope of both `--write-timeout` and
  `--writer-lock-timeout` on every foreground path — and Bolt has no
  outer request timeout, which is how a production log showed a
  24.5-minute write completing with status ok under 30s timeouts (a
  store stall or retry storm that eventually succeeded). The commit now
  probes the deadline (and the admin cancel flag) at its DETERMINATE
  boundaries — before any object write, and before the orphan-WAL
  retry — with the pending batch preserved on abort; it is never
  interrupted between the WAL PUT and the pointer CAS, so outcomes stay
  definite. The HTTP write deadline scope now covers the commit, Bolt
  re-arms it around its commits, the group-commit ACK wait is bounded
  by the write deadline (elapsing yields an honest
  outcome-unknown error without cancelling the committer), commits
  slower than 10s log a warn naming the durability tail, and optional
  `NAMIDB_STORE_REQUEST_TIMEOUT` / `NAMIDB_STORE_RETRY_TIMEOUT` /
  `NAMIDB_STORE_MAX_RETRIES` bound individual object-store ops
  (defaults unchanged).
- The Bolt per-message decode guard rejected legitimate small-row
  batches: its fixed allowance was 64 KiB on top of 8x the message's own
  wire size, so ~889 single-key row maps (~13x heap-to-wire
  amplification) failed while larger multi-field rows passed at any
  count — and because the limit tracked each message's size, the
  reported maximum looked like it moved between runs. The fixed
  allowance is now 2 MiB, a documented client contract: any message
  whose estimated decoded heap fits 2 MiB always decodes regardless of
  shape (roughly 11,000 tiny row maps), stable across runs. The
  shared Bolt memory semaphore's base charge moved in lockstep, and the
  rejection now reports actionable units — estimated decoded bytes, the
  limit, the message's wire size, and the formula — instead of
  "decoded Map heap length". Amplification attacks stay rejected
  (declared lengths still require bytes actually present on the wire).
- Server boolean flags now accept `1/0/true/false/yes/no/on/off` on the
  CLI (`--multi-tenant=1`) and through their env vars
  (`NAMIDB_MULTI_TENANT=1`, `NAMIDB_NO_AUTH=1`, `NAMIDB_SWEEP_DELETE=0`)
  — previously only the literal strings `true`/`false` parsed, and
  `--multi-tenant=true` was rejected outright. Unrecognized values stay
  hard errors, so junk can never silently disable auth.
- Multi-tenant mode no longer demands `?ns=` in `--store`: the value was
  parsed, validated, and thrown away (an operator writing `?ns=main`
  silently got fallback namespace `default`). The parameter is now
  optional; if present it is ignored with a boot warning naming
  `--default-namespace` as the real source of the fallback tenant.

## [2.4.1] - 2026-08-28

**Fixed**
- `EXPLAIN` in the CLI's `run` and the embedded Python client rendered
  nothing and silently EXECUTED the query — an `EXPLAIN CREATE ...`
  wrote data (the same trap the HTTP surface fixed in 2.1.3). Both now
  return the identical rendering the server serves: the optimized plan
  against the real catalog plus the `# route:` physical-access footer.
  The footer also learned the composite tuple route
  (`# route: L.(a, b) → index (tuple lookup; ...)`), including the
  memtable and scan-fallback coverage states.

## [2.4.0] - 2026-08-28

**Added**
- Composite indexes: `CREATE INDEX [name] [IF NOT EXISTS] FOR (n:Label)
  ON (n.a, n.b, ...)` now builds a real tuple posting index instead of
  falling back to a scan. Declarations are schema DDL (durable in the
  manifest, visible in `SHOW INDEXES`, accepted over HTTP, Bolt, and the
  CLI); flush materializes one paged `tuple -> [node ids]` sidecar per
  declared index and DDL-triggered compaction backfills pre-existing
  SSTs. The planner routes `WHERE n.a = ... AND n.b = ...` conjuncts
  (any order; extras stay as residual filters) through the new
  `NodeByPropertyTuple` operator, with a unique-property conjunct still
  taking priority and an exact scan fallback whenever coverage or
  freshness cannot be proven — results never depend on the sidecar.
  Numeric members follow Cypher equality (`30 = 30.0` matches through
  the index). Route observability:
  `namidb_tuple_lookup_route_total{route="native"|"fallback"}` on
  `/metrics`.
- `shortestPath` on a single bound pair now runs a bidirectional
  meet-in-the-middle BFS (exactness kept via the classical stopping
  criterion): the frontier is O(deg^(d/2)) per side instead of
  O(deg^d). Multi-target groups, `allShortestPaths`, `min >= 2`, and
  self-pairs keep the unidirectional visited BFS; the executor stamps
  the route in telemetry (`shortest_bidirectional`) so tests and
  operators can prove it engages.
- The admin backup endpoint now serves multi-tenant deployments:
  `/:namespace/v0/admin/backup` (and the header-routed unprefixed form)
  with the same destination allowlist, a process-wide single-flight,
  namespace-scoped token enforcement, and per-namespace source paths
  resolved without opening the namespace (cold namespaces stay cold).
- `namidb run` accepts `;`-separated multi-statement scripts: statements
  split outside strings/backticks/comments, run sequentially against one
  session, and stop at the first error (reported with its position). The
  CLI also gained schema DDL support — `CREATE CONSTRAINT` and
  `CREATE INDEX` now execute as schema commands (previously the CLI
  could not run DDL at all) — so a pasted schema-bootstrap script works
  end to end.
- Group commit now covers multi-tenant namespaces: the registry spawns
  one committer per namespace (cancelled on eviction, stragglers failed
  rather than hung), `--group-commit-window` applies to the multi-tenant
  HTTP and Bolt write paths, and grouping stays per-namespace.

**Fixed**
- A manifest pointer-CAS transport failure could falsify a negative ACK:
  the client was told the write failed, but the dangling WAL segment +
  manifest body were later (correctly, by crash semantics) published by
  the stalled-commit repair — silently resurrecting rows the caller
  believed rejected. The writer now RESOLVES the indeterminate outcome
  before reporting: if the pointer landed (proven by version + fence
  writer id + the segment's content hash) the commit is adopted and
  ACKed as success; if definitively absent, the orphan body and WAL
  segment are deleted first so the negative ACK stays true forever; only
  when the store keeps failing does the session poison, with an error
  message that explicitly says the write may become durable after
  recovery. Found by the new RFC-034 shared-fate fault-injection test;
  the hazard predates group commit (the inline commit path had it too).

## [2.3.0] - 2026-08-28

**Added**
- Group commit (RFC-034): `--group-commit-window` /
  `NAMIDB_GROUP_COMMIT_WINDOW` (default `0s` = off, inline commits exactly
  as before) coalesces concurrently arriving writes into one WAL append +
  one manifest CAS. Writes ACK only after the group's commit is durable
  and the snapshot republished (read-your-own-writes preserved); a
  statement failure rolls back alone; grouped writes share fate on a
  commit failure. Lifts the interactive write floor — previously ~1
  commit-round-trip per request (~309 nodes/s at 3 ms RTT in the field
  report) — to roughly group-size per round-trip. Single-tenant only.
- Multi-tenant Bolt: with `--multi-tenant`, the Bolt listener now starts
  and statements route to the namespace named by the driver's
  `database=` session parameter (the Bolt `db` field of RUN/BEGIN),
  falling back to `--default-namespace`. Namespace-scoped tokens are
  enforced per statement exactly like the HTTP middleware
  (`Neo.ClientError.Security.Forbidden` outside the scope), and an
  explicit transaction is pinned to the database named at BEGIN. The
  2.2.x startup refusal of `--bolt-listen` + `--multi-tenant` is gone.
- `POST /v0/admin/backup`: copy a live, point-in-time snapshot of the
  namespace to an operator-allowlisted destination (retention-pin lease;
  no writer pause). Disabled unless `--backup-target-uri` /
  `NAMIDB_BACKUP_TARGET_URI` allowlists destinations — the server's
  ambient cloud credentials write wherever the request says, so the
  allowlist is the security boundary. Restore stays CLI-only (offline
  destination required). Single-tenant only.
- GQLSTATUS on the Bolt wire: protocol 5.7 is negotiated, and FAILURE
  metadata carries `gql_status` (per-family, mirroring the HTTP
  taxonomy), `description`, `diagnostic_record`, and `neo4j_code`.
  GQL-aware drivers now show e.g. `57014` for a timeout instead of the
  `50N42` polyfill. Older protocol versions keep the exact legacy
  FAILURE shape.
- `shortestPath` seed grouping: consecutive seed rows sharing a source
  (the all-pairs `MATCH (a), (b)` shape) run one multi-target BFS
  instead of one identical BFS per row.

**Fixed**
- `nodes(p)` on a `shortestPath` binding returned the endpoint value at
  every intermediate hop (a 2-hop path came back as
  `["n0", "n2", "n2"]`). The trail now carries the node actually
  reached at each hop.

## [2.2.1] - 2026-08-28

Found smoke-testing the released 2.2.0 artifacts against a dense graph.

**Fixed**
- `RETURN DISTINCT <endpoint> ORDER BY <endpoint key>` over a
  variable-length pattern hung: the bare-ORDER-BY lowering places the
  sort between the distinct projection and the expand, so the 2.2.0
  endpoint-BFS eligibility missed the shape and fell back to the
  exponential path enumeration. The BFS now looks through that sandwich
  and re-applies the sort to its output.
- `RETURN DISTINCT x ORDER BY x` returned fingerprint order, not value
  order (e.g. `[10, 1, 20, 2]` for ascending) — the DISTINCT dedup
  silently re-sorted its input by an internal fingerprint whose
  lexicographic order diverges from value order. Long-standing bug,
  predates 2.2.0; dedup is now order-preserving (first occurrence).
- The query deadline and row cap now fire INSIDE a single seed's
  variable-length expansion (per hop and every few thousand edges, in
  both executors). Previously both were probed only at seed boundaries,
  so one seed's dense enumeration burned unbounded time and memory —
  a 30 s query budget was simply ignored by a six-hop expansion over a
  20-node complete graph.

## [2.2.0] - 2026-08-28

Closes the second production field report (12 findings against 2.1.4).

**Breaking**
- Secure by default: the server now **refuses to start** when no auth
  source is configured (`--auth-token` / `NAMIDB_AUTH_TOKEN`,
  `--auth-tokens-file`, or a JWT config). Pass `--no-auth` /
  `NAMIDB_NO_AUTH=1` to explicitly run open for local development.
  Previously a missing token silently booted an anonymous read-write
  server behind a log line.
- `--bolt-listen` together with `--multi-tenant` now fails at startup.
  The multi-tenant serve path never started the Bolt listener, so the
  combination silently dropped the Bolt port; Bolt is single-namespace
  (run one single-tenant server per namespace). Docs now carry the
  HTTP-only caveat at every multi-tenant routing mention.
- `shortestPath` endpoints must be bound by a previous `MATCH`; an
  unbound endpoint is now a lowering error. Previously it was silently
  accepted and returned ONE arbitrary reachable node per seed instead
  of one row per (src, dst) pair.
- `'text' + <map/node/list/...>` is now a type error instead of
  concatenating the internal Debug representation into the result
  (silent data corruption); the same applies to `toString()` on
  non-scalar values. String `+` still coerces numbers, booleans, and
  temporals (temporals render as ISO-8601). List `+` gains proper
  Cypher semantics: `list + list` concatenates, `list + element`
  appends, `element + list` prepends.
- Bolt: query timeouts and result-limit errors now carry their own
  FAILURE codes (`Neo.ClientError.Transaction.TransactionTimedOut`,
  `Neo.ClientError.Statement.ResourceLimitExceeded`) instead of
  `Neo.ClientError.Statement.ArgumentError`; deterministic search-cap
  errors are no longer the auto-retried
  `Neo.TransientError.General.DatabaseUnavailable`. Clients that
  string-matched the old codes should switch to the new ones.

**Added**
- `reduce(acc = init, x IN list | expr)` — the canonical Cypher fold.
  `reduce` stays usable as a plain identifier (soft keyword).
- Statistical aggregates: `stdev`, `stdevp`, `percentileCont`,
  `percentileDisc` (with `DISTINCT` support on the stdev family,
  NULL-skipping, and typed errors on non-numeric input).
- Machine-readable error taxonomy on HTTP: every statement failure now
  carries `neo4j_code` and `gql_status` fields alongside `code`
  (per-family GQLSTATUS/SQLSTATE-class values — `42001` syntax, `0A000`
  unsupported, `22000` evaluation, `57014` timeout, `54000` result
  limits, `53000` transient pressure; table in the server README).
  Runtime evaluation errors (division by zero, missing `$param`) are
  now 400 `eval_error` instead of a bare 500.
- `RETURN DISTINCT <endpoint> [LIMIT n]` over a variable-length pattern
  now runs as a visited-set BFS instead of enumerating every path:
  each node is expanded once per seed and emitted once, and the LIMIT
  stops the traversal early. Previously `DISTINCT ... LIMIT 200` cost
  exactly the same as counting all paths (exponential in hops).
- `shortestPath` with a minimum bound (`*2..N`) now prunes its frontier
  (`(node, hop)` dedup) instead of enumerating every walk — the shape
  previously hung on realistic graphs.

**Fixed**
- The official Docker image pre-creates `/var/lib/namidb` owned by its
  non-root uid (65532), so a named volume mounted at the canonical
  `file://` store path inherits the right ownership instead of
  crash-looping with `Permission denied`. Bind mounts (and named
  volumes created root-owned by older images) still need a one-time
  `chown -R 65532:65532` — now documented.
- `namidb backup` help no longer demands a quiescent source: the copy
  has been live-safe since the retention-pin lease design (point-in-time
  snapshot at the pinned manifest version; the janitor honours the
  lease; the residual race fails loudly instead of truncating).
- The stale claim that coordination uses "S3 conditional writes
  (`If-Match`, `If-None-Match`, ETag)" is corrected everywhere: the
  commit path depends on exactly one primitive — PUT-if-absent
  (`If-None-Match: *`, RFC-029). `If-Match` is NOT required, which
  re-qualifies stores that only implement the create precondition. The
  README now states the object-store requirement explicitly.

## [2.1.4] - 2026-08-17

**Added**
- Admission gate for concurrent full scans: queries whose plan contains a
  full `NodeScan` now acquire one of `NAMIDB_MAX_CONCURRENT_SCANS`
  permits (default 4; `0` disables) before executing, on HTTP and Bolt.
  Index lookups and expand chains are unaffected. Previously up to 1024
  concurrent scans could each materialize an entire label — in field
  testing, parallel 1M-row scans collapsed aggregate throughput to
  ~2 requests/s at 8 GB RSS while evicting every point-lookup cache
  working set. Worst-case scan memory is now `permits x largest-label`
  and indexed traffic keeps its cache locality.

**Fixed**
- The from-source install instructions now include
  `--features vector-index,text-index`: the official binaries, image,
  and wheels always shipped both, but a bare
  `cargo install --path crates/namidb-server` produced a server that
  rejects `CREATE VECTOR INDEX` / `CREATE FULLTEXT INDEX`.

## [2.1.3] - 2026-08-17

**Fixed**
- A disk-full (or unwritable-spool) flush no longer wedges the namespace
  permanently. Previously the flush retried a doomed O(corpus) build in a
  loop while holding the writer lock: every write got "writer is busy"
  forever, stuck admin/DDL requests exhausted the global HTTP concurrency
  cap until even reads and health checks hung, and only a restart
  recovered. Now the namespace degrades to read-only with a typed 507
  (`namespace degraded: ...`) on every write surface, reads keep serving
  the last committed state, `/v0/health` carries the reason, flush
  retries back off 30 s, and the first successful flush clears the state
  — self-healing once the disk frees, no restart.

**Added**
- `CREATE CONSTRAINT` / `CREATE INDEX` on already-loaded data now takes
  effect immediately: the DDL schedules the compaction pass that
  materializes the posting sidecars on pre-existing SSTs (visible as
  `namidb_compactions_total{trigger="ddl"}`). Previously the index only
  materialized on the next periodic compaction tick — or never, with
  periodic compaction disabled.
- The server now serves `EXPLAIN [RAW] [VERBOSE]` over HTTP and Bolt:
  the optimized plan against the live catalog, one row per line, without
  executing the query (previously the prefix was silently ignored and
  the query ran). A `# route:` footer states the physical access path
  per index lookup — index with sidecar coverage, memtable, scan
  fallback, or the numeric-equality caveat.
- `namidb_property_lookup_route_total{route="native"|"fallback"}` on
  `/v0/metrics`: silent index-to-scan demotions in property lookups are
  now observable, mirroring `namidb_search_route_total`.

## [2.1.2] - 2026-08-17

**Fixed**
- The first large flush no longer stalls all writes for hours on
  string-heavy indexed data: the property-posting spool called `fsync`
  once per distinct indexed value (O(rows) ext4 journal commits when
  values are per-row distinct, e.g. names), crawling at KB/s while
  holding the writer lock. The per-value fsync is gone — the scratch is
  an anonymous deleted temp file whose bytes are checksummed end-to-end
  into the index, and disk-full errors still surface at the builder's
  amortized sync. A 5M-record live load that previously wedged at ~265k
  rows now completes in 210 seconds with flushes finishing in ~20 s.

## [2.1.1] - 2026-08-16

**Fixed**
- Property DDL (`CREATE CONSTRAINT` / `CREATE INDEX` on an existing
  property) no longer wedges maintenance: schema commits now retire
  search-LSM generations whose catalog signature the DDL invalidated, and
  the flush validator treats a pure signature mismatch as staleness
  (rebuild) instead of a fatal invariant. Previously flush and compaction
  looped on the invariant error and search degraded to flat scans until a
  manual intervention.

**Performance**
- The optimizer now anchors a single-hop pattern at its selective
  endpoint regardless of the direction it was written:
  `MATCH (p:Person)-[w:WORKS_AT]->(c:Company {cid: 0})` plans the same
  index lookup + inverse expansion as the hand-anchored
  `(c {cid: 0})<-[w]-(p)` form. On the 200k-node validation dataset this
  takes the written-forward form from ~18 s (cold timeout) to instant.

## [2.1.0] - 2026-08-16: Incremental vector and full-text indexes

### Production-hardening campaign

Between the feature freeze and this release the engine went through a
systematic 25 TB readiness campaign (`docs/testing/25tb-readiness.md`): every
blocker and high-priority item closed, with the notable fixes below.

**Fixed**
- Compaction no longer wedges after `DROP` + `CREATE` INDEX: install exempted
  the states its own rebuild replaces from coverage validation.
- Traversal partner lists hydrate edge properties by row range instead of
  fetching the whole edge SST body per cold lookup.
- 2.0.6-interop markers are minted with the catalog signatures the downgrade
  paths accept, and an unadoptable base now falls back to a full rebuild
  instead of stalling on flat scan.
- Variable-length relationship aliases (`[rs:KNOWS*1..2]`) bind the
  openCypher relationship list, not the last hop.
- `search.vector` / `search.hybrid` reject unknown option keys (a typoed
  `filter` no longer runs unfiltered), and HTTP integer params beyond the
  64-bit signed range are rejected instead of silently degrading to floats.
- `UNION` branches must return the same column names in the same order.
- Shared-cache keys carry a per-store-instance token, closing a cross-store
  page collision.

**Performance**
- The immutable RAM page cache now defaults on (carved out of
  `NAMIDB_CACHE_MAX_BYTES`, no new memory bound).
- `count(r)` answers from manifest statistics in the compacted steady state.
- Vector segments are searched concurrently per coordinator round; FT4
  dictionary blocks are cached per reader.

**Observability & operations**
- `namidb_search_route_total{kind,route}` on `/v0/metrics` exposes whether
  search serves natively or fell back to flat scans.
- A nightly workflow runs the bounded-memory builder soaks, a million-row
  Search-LSM lifecycle soak, and a full ingest/search/backup cycle against
  LocalStack S3. `docs/testing/preload-runbook.md` documents the manual
  validation against a real bucket before any large production load.


Vector and full-text indexes are maintained as an immutable **base plus ordered
delta segments** committed in the same manifest CAS as the `Nodes` SSTs they
cover, replacing the full-corpus rebuild that previously ran only during a
deepest single-scope merge. A search generation is usable only when the manifest
proves that every visible `Nodes` SST is covered by a materialized segment or a
`ProvenEmpty` marker; anything unproven selects the authoritative flat scan and
is never read as an empty result. See `docs/architecture/search-lsm.md` for the
full correctness contract.

**Compatibility scope.** 2.1.0 reads 2.0.6 stores. A pre-existing full-corpus
`.vg`/`.ft` body is adopted in place as the base of a new generation, so no
reindex is required. HTTP, Bolt, CLI, Python and existing index definitions
remain compatible.

**Rolling back to 2.0.6 keeps answers correct but degrades search to an exact
scan.** Once a 2.1.0 writer commits a delta it publishes a compatibility barrier
over that index. A 2.0.6 reader cannot decode the barrier body and takes its
existing optional-accelerator fallback, so vector and full-text queries continue
to return correct results — computed by flat scan rather than served from the
index, and therefore far slower — until the index is rebuilt under 2.0.6. This
is deliberate: the base alone no longer reflects the committed deltas, so
serving from it would return stale answers instead of slow ones.

### Added — Search LSM

- **Incremental delta segments.** Each flush prepares at most one VG6/FT4 delta
  per registered index from the before/after images of that flush, so index
  maintenance no longer scans the whole node corpus. Every non-empty delta
  carries a sorted `NodeId -> version` table, letting updates, deletes,
  relabels, removal of the indexed property and native-filter changes shadow
  older payloads without mutating published objects.
- **Globally exact BM25 across segments.** Delta segments store signed corpus
  statistic changes, and every segment is scored with the same reconstructed
  global `N`, `avgdl` and per-query-term `df`, rather than re-deriving
  statistics per segment.
- **Range-readable object-native formats.** Vector and text bodies, node
  property pages and the paged adjacency index are fetched by byte range with
  page-local native filters, so a query reads the pages it needs instead of a
  whole body.
- **`object-native acceptance` CI gate.** A deterministic corpus exercises the
  physical formats with caching disabled, cold and warm, and fails on parity
  loss, post-`k` filtering, unexpected body reads, or a warm cache that still
  reaches the object store.

### Fixed

- **Zero-norm vectors under Cosine are no longer indexed inconsistently.** The
  delta classifier and the base compaction winner stream now apply the same
  membership rule as the flat scan and the V5 builders. Previously an all-zero
  embedding was written as a live delta payload and served with score `0.0`,
  displacing a legitimate neighbour the flat scan would have returned, and it
  made base compaction fail its input-count invariant.
- **Correlated `MERGE` accepts duplicate keys within one batch.** The per-chunk
  overlay only records keys whose row actually staged a mutation, so a `MERGE`
  that matched an existing node with no `ON MATCH` or trailing `SET` no longer
  fails the statement when the same key recurs.
- **Vector search through a search generation prunes again.** The coordinator
  probed every page of a clustered V5 base, which built the IVF index and then
  read past it — a KNN query cost the whole corpus. It now derives its probe
  budget from `ef` through the same policy as the direct route, so the two
  cannot drift. `eligible_rows_seen` is only accepted as an exhaustion proof
  when the probe actually covered every page, and a segment that comes up short
  widens its page budget rather than re-running an identical scan.
- **BM25 across segments no longer materialises every match.** Each segment was
  asked for its complete match set regardless of `LIMIT`, and a generation whose
  matches exceeded the materialisation cap fell back to a full node scan. Scores
  come from reconciled global statistics and are therefore comparable across
  segments, so a bounded over-fetch with refill returns the same top `k`.
- **Segment lookups within one query run concurrently.** Document-frequency
  reconciliation, prefix expansion and version-table winner probes issued one
  dependent object-store round trip per segment, per term, before anything could
  be scored. They are now issued as ordered waves; every fold stays in segment
  order, so results are unchanged.
- **The `object-native acceptance` gate compiles and runs.** It referenced an
  unbound identifier and no CI job built it, so the gate had never executed.
  The workflow now type-checks the bench before running it, and enforces a
  recall floor and a cold bytes-read ceiling instead of only structural
  assertions that could not fail.
- **The object-range page cache no longer strands callers across runtimes.**
  A RAM-only cache was built as a Foyer *hybrid* cache with no device, and a
  hybrid cache starts background workers on whichever runtime first builds it.
  Because the tier is reached through a process-global cell, any host that
  creates and drops runtimes — an embedded caller opening one per call, or a
  test binary — left every later user awaiting workers that no longer existed.
  A memory-only tier is now a pure in-memory cache with no workers and no
  runtime affinity; the hybrid path is unchanged and still requires NVMe.

### Changed — configuration

- `validate_cache_configuration` rejects a malformed value on every exact-byte
  memory rail it owns, so the official server fails to start instead of
  silently selecting a much larger default. A malformed
  `NAMIDB_RAM_PAGE_CACHE_MAX_BYTES` no longer resolves to zero, which had
  disabled an explicitly requested cache tier.
- `NAMIDB_INDEX_BUILD_MEMORY_BYTES` is documented with both of its defaults:
  256 MiB on the compaction rebuild path and 64 MiB for per-flush delta
  builders. One explicit setting overrides both.

## [2.0.6] - 2026-07-26: Bounded existing-node vector updates

This patch removes the retained multi-megabyte working set behind
`MATCH/MERGE ... SET` updates of existing vector-bearing nodes and bounds the
remaining compaction and object-store paths for long legal-corpus loads.

**Compatibility scope.** 2.0.6 reads 2.0.5 stores and migrates settled node
SSTs online. The `.nloc2` exact-record extension keeps the 2.0.5 node-locator
body as its prefix, so a rollback reader continues to use the ordinal locator
and safely ignores the appended accelerator. HTTP, Bolt, CLI, Python and
existing vector/full-text index definitions remain compatible.

### Fixed — existing-node updates and memory

- **Point updates no longer hydrate a wide Parquet page.** Current node SSTs
  append a checksummed, range-readable `NodeId -> compressed exact record`
  B+tree to the compatible locator body. Existing-node updates fetch only the
  requested records and do not open the Parquet footer or decompress the
  unrelated 1 MiB `__overflow_json` page.
- **Write-only Cypher no longer retains internal result rows.** An explicit
  execution-only result sink consumes every write but does not accumulate the
  matched nodes, `UNWIND` maps or 1,024d embeddings for Bolt/HTTP to discard.
  `WITH`, `UNWIND`, filters, ordering and aggregations are still evaluated, so
  expression errors retain atomic rollback semantics.
- **Flushes return free allocator arenas to the OS.** Admin flush drops the
  writer lock before running `malloc_trim` on glibc and keeps a process-wide
  owned permit through the blocking trim even if the HTTP request disconnects.
  Empty flushes skip the trim.
- **Exact-record construction is disk-backed.** Variable-size locator values
  and node Parquet output stream through anonymous files in
  `NAMIDB_SPOOL_DIR`; completed Parquet output is exposed through an immutable
  mmap, while B+tree pages, Arrow batches and multipart windows stay bounded
  instead of coexisting with a corpus-sized heap buffer. Flush encoding,
  compression and spool writeback run on the blocking pool. A process-wide
  single-flight permit remains owned by that blocking task after request
  cancellation, so repeated retries cannot accumulate detached corpus-sized
  builds. `sync_data` on Parquet and exact-record spools surfaces
  delayed-allocation failures and makes their pages reclaimable before object
  upload.

### Changed — compaction and object storage

- Every compaction input is file-mapped. Remote objects, including a large
  fan-in of individually small L0 files, first stream to disk, synchronise
  writeback and then mmap; local file-store bodies map directly.
- Node merge cursors are lazy, retain at most 64 decoded rows per active
  source, and activate sources only when their manifest `min_key` reaches the
  heap frontier. The complete L0 backlog still drains in one pass and winner
  order remains `(NodeId asc, LSN desc, source order)`.
- A settled 2.0.5 L1 migrates by attaching a fresh `.nloc2` sidecar without
  rewriting its Parquet body. Physical-only node migrations preserve fresh
  vector/FTS bodies, IDs and durable build generations rather than cloning and
  rebuilding the search corpus.
- Flush and offline attach admit at most four independent object uploads, with
  at most eight 5 MiB multipart parts per object. All siblings drain after an
  error, and a cancellation-safe multipart guard aborts unfinished uploads on
  task eviction; complete unreferenced objects remain janitor-reclaimable.
- The official image creates a writable disk-backed
  `/var/tmp/namidb-spool`, and the example Compose deployment mounts a
  dedicated volume there. Bare deployments can override
  `NAMIDB_SPOOL_DIR`.

### Changed — Bolt and release delivery

- Authenticated Bolt messages now default to a configurable 64 MiB ceiling
  (`NAMIDB_BOLT_MAX_MESSAGE_BYTES`), admitting 2,000-row batches of 1,024d
  vectors that exceeded the previous fixed 16 MiB cap. The unauthenticated
  path remains fixed at 64 KiB, and oversized authenticated frames receive an
  explicit `FAILURE` diagnostic before their connection closes.
- PackStream decoding now enforces a cumulative heap/cardinality budget across
  nested lists, maps and structs, caps aggregate chunk prefetch, and transfers
  RUN parameters without avoidable full-tree clones. Malicious container
  lengths cannot turn one bounded wire message into an unbounded allocation.
- Authenticated connections now share a process-wide, two-phase Bolt working
  budget (`NAMIDB_BOLT_MEMORY_BUDGET_BYTES`). Partial frames reserve
  `64 KiB + 2 × wire bytes` with fail-fast growth; only a complete data frame
  upgrades atomically to `64 KiB + 16 × wire bytes` before decode. A stalled
  client therefore retains only its bounded framing allocation and cannot
  monopolise a global ingress lock. Temporary exhaustion is retryable, partial
  frames have a configurable deadline
  (`NAMIDB_BOLT_PARTIAL_MESSAGE_TIMEOUT`, default 120 s), and small
  PULL/DISCARD/transaction-reset controls remain available under pressure.
- With `NAMIDB_MEMORY_MAX_BYTES`, pre-decode admission now holds an RAII
  reservation for the request's projected working set through execution.
  Concurrent frames cannot all race through the same sampled RSS headroom.
  Every transition to Bolt `FAILED` also rolls back an open transaction and
  releases pending result rows before its writer and timeout protections could
  be stranded.
- Bolt results stay as runtime rows until demanded by `PULL`; each page is
  converted with ownership transfer, while `DISCARD` drops rows without
  expanding vectors into PackStream values. Duplicate projection names retain
  their prior semantics, and stream completion/RESET returns the backing row
  allocation immediately.
- PyPI's post-publication integrity gate now treats an initial version-JSON
  `404` as propagation lag and keeps polling. A successful five-file OIDC
  upload no longer leaves the workflow red during the brief visibility window.

## [2.0.5] - 2026-07-26: Indexed incremental graph reads and native vector filters

This patch removes corpus-sized work from existing-key node `MERGE`, filtered
listings, label counts and metadata-filtered vector search. It also adds an
RSS-aware admission rail for long-running loaders. Existing Parquet, manifest,
property-sidecar and search-index data remain readable; the new accelerators
are optional and fall back to the 2.0.4 paths if they are absent or swept
during a rollback.

**Compatibility scope.** 2.0.5 reads 2.0.4 stores and preserves the released
HTTP/Bolt, CLI, container and Python surfaces. The workspace-only Rust crates
remain unpublished; git/path consumers constructing low-level `Manifest`,
`SstDescriptor`, property-index descriptors, `VectorGraphBody` or
`SharedAppState`, or exhaustively matching storage `Error`, must update for the
new accelerator and memory metadata.

### Changed — graph and listing performance

- **Existing-key node `MERGE` is page-addressed end to end.** Batched unique
  probes use fixed-page equality B+trees to resolve `key -> NodeId`, then a
  companion `NodeId -> physical ordinal` locator and Parquet offset indexes
  hydrate only the matching rows. A 783k-id / 2k-interleaved regression asserts
  sublinear index reads; unrelated labels no longer determine the cost of
  re-merging a small label such as `Materia`.
- **Correlated existing-node updates use one lookup per `UNWIND` batch.**
  `UNWIND $rows ... MATCH (n:Label {key: row.key}) SET ...` seeds the requested
  unique String keys from the same sidecar path, reconciles only the bounded
  transaction overlay and applies every mutation to already-hydrated IDs.
  Misses, duplicate keys, rollback and read-your-own-writes remain exact; a
  node-mutating plan no longer populates its transactional map by scanning the
  label before the first row.
- **Committed-memtable claimants carry forward incrementally.** Once a
  `(label, property)` equality map is warm, each auto-commit applies only the
  final changed rows to persistent posting maps instead of rescanning every
  node accumulated since the last flush. Unrelated cached pairs are untouched,
  embedding payloads are not retained by the accelerator, and old snapshots
  pin their physical memtable generation across commits, pressure clears and
  flushes.
- **Label-agnostic correlated anchors are batched too.**
  `UNWIND ... MATCH (n {key: row.key})-[r]->(:Label) DELETE r` deduplicates all
  keys into one multi-key equality probe per SST and one node hydration batch.
  Direct global `MATCH (n {key: row.key}) SET/DELETE n` uses that same batch
  path instead of scanning once per input row.
  Input duplicates, misses, cross-label fan-out, tombstones, renames and
  read-your-own-writes remain exact; an empty expand no longer pays thousands
  of sequential point reads before discovering that no relationship exists.
- **Bound relationship `MERGE` has a range-readable exact-point index.**
  Current forward edge SSTs carry an optional checksummed
  `(source, target) -> {LSN, tombstone, properties}` B+tree, and correlated
  endpoint pairs are probed together rather than reopening the CSR for every
  row. `NAMIDB_EDGE_POINT_MAX_ENTRY_BYTES` and
  `NAMIDB_EDGE_POINT_MAX_SST_BYTES` make admission all-or-nothing; oversized,
  absent, stale or corrupt sidecars fall back to the authoritative CSR without
  changing relationship identity or results.
- **Compacted 2.0.4 stores migrate automatically.** A lone L1 node SST is
  rewritten once to add paged property accelerators and the node locator.
  Oversized keys, missing/corrupt optional objects and old-reader janitor
  sweeps select the exact legacy fallback instead of failing the namespace or
  looping maintenance.
- **Rolling upgrades keep the unique-key fast path.** Completeness is decided
  per SST, so a legacy label-scoped `unique` sidecar and a current id-primary
  equality sidecar can jointly answer one lookup. The legacy single-owner map
  is accepted only for its exact non-empty label scope; candidates from both
  formats are last-write-wins confirmed without populating the scan fallback.
- **Label counts avoid node materialisation.** Unfiltered `count(*)` and
  `count(n)` over a node scan use manifest label cardinalities when physical
  ranges prove them authoritative. Overlapping/write-active layouts reconcile
  once, cache the exact total/per-label vector by logical generation, and
  carry it across commits with checked old/new label deltas. Immutable
  snapshots pin their generation's count cell, so a concurrent commit,
  pressure clear, flush or DDL transition cannot make an older reader observe
  a newer total or rescan the corpus.
- **Secondary filters and pagination consume bounded prefixes.** String/Bool
  equality postings support indexed `WHERE ... LIMIT`, while ascending
  indexed String ordering reads only `SKIP + LIMIT` candidates. Global
  id-primary postings widen geometrically when their first pages belong to
  other labels, and rolling manifests merge legacy unique and current equality
  cursors before last-write-wins confirmation instead of dropping to a label
  scan. A conservative capped scan also stops early for unindexed predicates
  only when disjoint immutable ranges prove that doing so is last-write-wins
  exact.
- **Global mixed-type sidecars are complete for supported scalar values.**
  Reusing a property name as Bool and String across labels no longer lets the
  synthetic schema omit one type and turn an existing unique key into a false
  miss.

### Changed — vector search

- **`search.vector` and `db.index.vector.queryNodes` filter before `k`.**
  Indexed String/Bool equality and `IN` groups are stored as bounded adaptive
  ordinal postings inside the v4 `.vg` body and intersected during ANN
  retrieval. Rejected vectors remain navigation waypoints but never consume a
  result slot or require node hydration.
- Sparse postings use sorted `u32` ordinals and dense values use bitmaps.
  `NAMIDB_VECTOR_FILTER_MAX_DISTINCT` and
  `NAMIDB_VECTOR_FILTER_MAX_BYTES` bound each build; crossing either omits the
  whole property, never a truncated posting. Legacy/high-cardinality bodies
  retain bounded sidecar eligibility plus adaptive widening and the exact
  fallback, so filters cannot silently under-fill `k`.
- Search build markers include the indexed metadata schema. Creating,
  dropping or recreating a filter property index therefore triggers exactly
  one necessary vector rebuild, including empty and all-tombstoned corpora,
  without repeated maintenance work. An authoritative deterministic vector or
  FTS build rejection is also recorded for its exact catalog signature and
  node-LSN generation: reads remain on the exact fallback, while unchanged
  idle maintenance no longer rewrites the same L1 forever. A catalog or node
  generation change retries the build.
- **Filtered hybrid BM25 no longer under-fills its sparse leg.** Authoritative
  FTS results widen geometrically under
  `NAMIDB_HYBRID_TEXT_FILTER_CANDIDATE_CAP` and evaluate the predicate before
  sparse top-k. Reaching the cap selects an exact two-pass flat fallback, so
  the setting bounds fast-path hydration without changing results.
- Natural KNN preserves Cypher's filter boundary: a source `WHERE` runs before
  embedding evaluation and before `k`, while a filter placed above
  `ORDER BY ... LIMIT` remains post-k and may return a short page. The
  optimizer no longer merges those two meanings or refills a filtered ranked
  page from lower positions.

### Changed — memory and operations

- **`NAMIDB_MEMORY_MAX_BYTES` observes total process RSS/working set.** At 90%
  the server clears shared caches plus weakly registered, reconstructible
  property/constraint maps and asks glibc to release free arenas. At the
  configured ceiling it rejects new HTTP/Bolt Cypher work with a retryable
  error while leaving `COMMIT`/`ROLLBACK` available to release staged state.
- **A valid search index that cannot fit no longer triggers an unbounded
  corpus scan.** Decoded `.vg` and `.ft` bodies share one reserved pool; a
  conservative footprint above its capacity returns retryable HTTP 503/Bolt
  `DatabaseUnavailable` with the required and assigned bytes. Consequently
  `NAMIDB_CACHE_MAX_BYTES=0` disables serving persisted vector/full-text
  indexes as well as retention. Missing, stale or corrupt optional indexes
  still use their exact correctness fallback.
- **Pressure relief no longer waits for the next request.** A process-wide
  500 ms watchdog runs the same single-flight cache reclamation. Both watchdog
  and foreground pressure winners execute cache destruction and `malloc_trim`
  on Tokio's blocking pool rather than an async serving worker. Authenticated
  `/v0/admin/flush` remains available while Cypher admission is closed and is
  serialized process-wide; multi-tenant hard pressure flushes only an
  already-open namespace instead of allocating a cold writer. Maintenance
  flushes are excluded from the ordinary HTTP timeout, and a storage-layer
  cancellation guard restores a frozen memtable synchronously if the client
  disconnects during an object-store PUT; the process-wide request cap still
  bounds callers waiting for the flush gate.
- **Evicted namespace cache guards are bounded without reopening a race.**
  `SstCache` retains at most 4096 deny tombstones, looked up allocation-free
  from the canonical `/sst/` path prefix, so a late decode for a retained
  eviction cannot repopulate dead state and namespace churn cannot grow the
  registry indefinitely. An authoritative empty manifest also retains an
  empty live-set rule across pressure clears, closing the same late-decode race
  after compaction removes the final immutable object.
- The official Compose example exposes an optional
  `NAMIDB_CONTAINER_MEMORY_LIMIT` cgroup limit. The RSS setting is an admission
  rail, not a replacement for OS containment of an already-running query.
- The official image now embeds the BSL license, OCI version/revision labels
  and a TLS/listen-aware liveness probe. Release preflights exercise the full
  native OS/architecture matrix before tagging, and GNU/Linux archives are
  gated at a `GLIBC_2.35` baseline on both x86_64 and arm64. Its builder pins
  Rust 1.85.1 instead of letting the workspace's local `stable` override
  silently replace the declared container toolchain.
- Release actions are pinned to immutable commits. GitHub verifies the exact
  16-asset archive/checksum set before making a draft public, and PyPI accepts
  resumable uploads only when any pre-existing file is byte-identical before
  verifying the final five-file release. Docker now creates and validates the
  immutable version in GHCR and Docker Hub before promoting rolling tags;
  historical dispatches cannot move `latest`, `X` or `X.Y` backwards.
- Paged sidecars are built by streaming borrowed maps/postings rather than
  cloning the corpus. Sidecar-seeded transactional maps are dropped after
  flush, and pressure reclamation no longer leaves writer-local fallback maps
  resident indefinitely.
- Documentation now distinguishes the exact retained-cache budget from total
  RSS and explains why one manifest/pointer version per durable commit creates
  temporary, janitor-reclaimable history during a bulk load.

### Fixed

- Repeated node or relationship `SET`/`REMOVE` operations now refresh the
  writer-private last-write-wins value before evaluating the next mutation and
  keep every alias of the same entity coherent. A materialised `UNWIND` batch
  can no longer overwrite an earlier patch with its stale input row.
- Memtable snapshots are checksummed and bound to the manifest's exact WAL
  descriptor closure. Legacy, truncated, corrupt or stale snapshots are cache
  misses followed by authoritative WAL replay; the v2 wire retains the public
  bincode prefix so a 2.0.4 rollback also falls back cleanly.
- Offline SST attachment carries a stable complete label dictionary and
  rejects conflicting id/name maps before the first object-store PUT.
- Vector graph decode validates dimensions, finite numeric state, graph
  ordinals, unique IDs and metadata postings before constructing the ANN
  search space. Corrupt optional bodies select the exact flat fallback.
- Optional `.vg`, `.ft` and equality-index objects removed by a rollback or
  older-reader janitor are treated as unavailable accelerators, including
  filtered vector, BM25, hybrid, label-scoped singular/batch property lookups
  and capped-posting paths. Missing/corrupt objects fall back to the
  authoritative exact scan; a valid index that exceeds its decoded-cache
  allocation still returns `CacheCapacity`, while network, authentication and
  timeout errors remain visible.
- Cache-pressure clearing removes tracked Foyer entries individually so both
  resident values and byte accounting reach zero while stale-path admission
  guards remain active.

## [2.0.4] - 2026-07-25: Batched relationship loading and bounded caches

This patch removes the remaining per-row endpoint work from idempotent
relationship loads and places every shared retained-cache tier under one
process-wide admission budget. The public API and on-disk formats remain
compatible.

### Changed — performance

- **Correlated relationship endpoints resolve once per batch.** Each unique
  `NodeByPropertyValue` operator now collects all String keys from an `UNWIND`,
  reads the unique/equality sidecars and committed memtable once, and confirms
  the deduplicated node ids with one row-group-vectorized lookup. Input order,
  duplicate keys and missing endpoints are preserved. The same path serves
  read-only queries and relationship writes.
- **Relationship-only writes keep the committed node index path enabled.**
  Plan routing distinguishes proven relationship aliases in `MERGE`, `SET`
  and `REMOVE` from node mutations. Consequently the common
  `MATCH a` + `MATCH b` + `MERGE (a)-[r:T {key: ...}]->(b) SET r...` loader
  performs exactly two endpoint batches instead of thousands of sequential
  awaits or a transactional node-index population.
- **Node views stay warm throughout edge loads.** A logical node generation
  now advances on committed node mutations, but survives edge-only commits
  and representation-only flushes. Reopened writers seed it from the durable
  manifest version, retaining cache isolation without throwing away endpoint
  locality after every edge batch.
- **The exact relationship seek remains the physical existence index.**
  Bound `(type, source, target)` probes continue to select source ranges
  through the descriptor index, binary-search the partner CSR block and
  decode only the winning property stream. A 20k-node/10k-edge debug fixture
  measured property-bearing idempotent `MERGE` at about 0.135 ms per edge,
  versus the reported 15 ms per edge before endpoint batching.

### Changed — memory and operations

- **`NAMIDB_CACHE_MAX_BYTES` caps shared retained caches.** The exact-byte
  setting defaults to 1 GiB; `0` disables all shared caches. Existing per-tier
  MiB knobs remain compatible ceilings and are scaled proportionally and
  deterministically when their sum exceeds the aggregate maximum.
- **Oversized entries are rejected before retention.** SST bodies, Arrow row
  groups, property sidecars, metadata, edge readers/streams, blooms, decoded
  vector/full-text indexes, deep `NodeView` values and CSR adjacency all use
  weighted admission. Foyer tiers use one shard, eliminating the previous
  per-shard oversized-entry multiplication.
- **Large search indexes fail safe before allocation.** Vector and full-text
  bodies that cannot fit their assigned decoded tier are not downloaded and
  decoded merely to be discarded; the query selects its existing exact flat
  fallback instead.
- **Cache pressure is observable.** Prometheus now exports
  `namidb_cache_max_bytes`, `namidb_cache_capacity_bytes` and
  `namidb_cache_resident_bytes`. The official container sets bounded glibc
  arena/trim defaults so temporary vector, BM25 and compaction working sets do
  not remain resident across many worker threads.

### Fixed

- Legacy node SSTs without property sidecars pay at most one label scan for a
  complete batch map, rather than one scan per requested key.
- Stale sidecar claimants are batch-confirmed against the current node view,
  preserving tombstone, rename, relabel and last-LSN-wins semantics.
- A single cache value larger than its tier can no longer remain resident
  above the configured budget; oversized adjacency remains queryable but is
  returned uncached.

## [2.0.3] - 2026-07-25: Exact relationship probes

This patch removes degree-dependent work from bound relationship probes,
reduces manifest and search-path overhead, and gives the published Python
distribution the same persistent vector/full-text index lifecycle as the
server. The on-disk formats and existing APIs remain compatible; the Python
compaction methods are additive.

### Changed — performance

- **Bound relationship `MERGE` uses an exact endpoint-pair seek.** When both
  endpoints are already bound, forward and inverse edge SSTs binary-search the
  endpoint key and then the partner inside its CSR block instead of decoding
  and filtering the endpoint's full degree. Anonymous propertyless `MERGE`
  uses an existence-only probe; property-bearing matches decode only the live
  winner's property bundle. Expand-Into and the final WCOJ edge-membership
  check share the same path.
- **Manifest candidate selection is indexed by kind, scope, level and key
  range.** Disjoint leveled ranges use binary search and overlapping L0 or
  legacy ranges use interval trees, reducing each point read from a manifest
  scan to O(levels · log SSTs + overlaps). Exact edge candidates are visited
  newest-LSN first so an authoritative winner can skip older bodies.
- **High-degree edge blocks retain a corpus-independent point-probe bound.**
  The dense/split skew threshold is fixed at 1,024 partners; dense UUID blocks
  use fixed-width binary search and split blocks stop once their sorted range
  passes the target.
- **ANN visited state scales with the work performed.** One-off Vamana queries
  use sparse visited marks rather than allocating and clearing a corpus-sized
  bit vector. Index construction reuses one dense epoch array across all
  refinement searches, removing an O(N²) stream of zero-fill writes.
- **Vector and BM25 result hydration is batched.** ANN and int8 rescoring fetch
  candidates in 64-node groups; BM25 uses 256-node groups and projects only
  requested text properties on the flat path. Hydrated `NodeView`s are
  consumed directly instead of being looked up and cloned a second time, with
  deadline checks before every cold batch.
- **PyPI wheels now include persistent Vamana and full-text indexes.** Embedded
  Python supports `CREATE`/`DROP VECTOR INDEX`, `CREATE`/`DROP FULLTEXT INDEX`,
  `compact()` and `acompact()`. Compaction prepares object reads, merges, index
  builds and immutable uploads outside the writer mutex, then holds it only
  for the validated manifest install.

### Fixed

- **Exact relationship reads preserve last-LSN-wins across every layer.**
  Memtable, staged overlay, overlapping SST upserts and tombstones reconcile
  before properties are decoded; a newer deletion cannot resurrect an older
  edge and a later upsert can safely restore it.
- **Search never combines incompatible index generations.** Vector and
  full-text reads require one authoritative immutable body. Zero or multiple
  generations select the flat fallback, avoiding stale vector membership and
  BM25 scores computed from incompatible corpus statistics.
- **Bound Expand-Into validates the live target label.** Flat and factorized
  execution now reject a pre-bound endpoint with the wrong label, handle NULL
  correctly, and preserve OPTIONAL MATCH null-padding.
- **Relationship `MERGE` compares every persisted property type.** Bytes,
  f32/int8 vectors, dates, datetimes, nested lists/maps and explicit NULLs
  participate in the implicit match; int8 vectors round-trip back to storage
  rather than being dropped during runtime-to-core conversion.
- **Descriptor-index fixtures cannot silently drift in debug builds.** A
  fingerprint covers every structural SST field and rejects snapshots whose
  manifest was mutated without rebuilding the paired index. A deterministic
  differential matrix checks indexed candidates against a linear reference
  across kinds, scopes, levels, overlaps, gaps and inclusive key boundaries.
- **Factorized execution parity tests now read their staged fixture.** The
  suite uses the writer overlay snapshot, so label, NULL and OPTIONAL
  assertions exercise real rows instead of an accidentally empty committed
  snapshot.

## [2.0.2] - 2026-07-25: Sustained bulk graph loads

This patch keeps idempotent multi-million-row graph loads on indexed paths,
drains compaction backlog without starving foreground writes, and bounds the
decoded read working set. The public API and on-disk format are unchanged.

### Changed — performance

- **Node `MERGE` now performs the same index seek as an explicit `MATCH`.**
  Correlated `UNWIND … MERGE (n:Label {key: row.key})` plans preserve the outer
  binding while probing the unique/equality sidecar, instead of converting the
  implicit existence check into a growing label scan. Label-free indexed
  equality probes use the global id-primary posting index and preserve
  cross-label duplicates; every canonical scalar type is rechecked with
  Cypher equality semantics.
- **Read-your-own-writes lookups stay indexed throughout large transactions.**
  The writer maintains its staged memtable incrementally, so every overlay
  snapshot is O(1) instead of replaying the growing pending WAL. Transactional
  postings cover both unique and non-unique indexed properties across
  `MERGE` and correlated `MATCH … SET/DELETE`, including commit, rollback,
  relabel, value-change and tombstone transitions.
- **Relationship `MERGE` probes only the bound endpoint's SST range.**
  Idempotent edge batches no longer rebuild a manifest-versioned whole-type CSR
  after every commit. Persisted relationship properties remain available for
  pattern matching and `ON MATCH SET`, so the sparse route is both bounded and
  semantically identical to an in-memory match.
- **Keyed relationship sweeps stay proportional to the requested keys and
  matched edges.** `UNWIND … MATCH (n {key})-[r]->(:Label) DELETE r` uses one
  indexed anchor lookup per key, exact typed/source memtable edge ranges, and
  sparse source-keyed SST identity ranges when relationship properties are not
  read. The 2,000-key regression covers both the zero-match path and a real
  deletion without materialising the complete relationship type.
- **One compaction pass consumes the complete captured L0 backlog.** Planning
  scales beyond the former three-file-shaped workload and folds every eligible
  L0 in each bucket into the leveled output, avoiding repeated passes whose
  read amplification grew with a heavy loader.
- **Compaction is single-flight and prepared off the writer lock.** Periodic
  and reactive triggers coalesce per namespace; input reads, merge/index
  rebuilds, and immutable object uploads run concurrently with foreground
  writes, followed by a short validated manifest install. A trigger received
  during a pass schedules one fresh follow-up so L0 files created meanwhile
  are drained without maintenance-task storms.
- **Decoded graph and search caches have process-wide byte budgets.** Property
  posting sidecars, graph metadata/readers/streams and vector/FTS indexes use
  weighted eviction with configurable budgets. Manifest publication retires
  superseded immutable paths, and namespace eviction removes that tenant's
  decoded entries so old snapshots cannot repopulate dead cache state.

### Fixed

- **Prepared compaction cannot publish across DDL drift.** Install validates
  the schema plus vector and full-text index catalogs captured by the prepare;
  concurrent data commits and flushes remain valid and their newer L0 files
  survive the install.
- **Aborted batches keep warm unique indexes correct.** The transactional
  unique-key map journals only touched nodes, restores them on rollback, and
  advances its baseline on commit instead of forcing a corpus rescan. Node
  commits invalidate stale property maps by generation, while edge-only
  commits and rollbacks keep unaffected maps hot.
- **Namespace retirement fences stale maintenance work.** Eviction marks the
  old incarnation retired, cancels and joins its flush/compaction tasks, and
  quiesces its writer before a replacement session can claim the namespace,
  preventing zombie recovery from fencing the new writer.
- **Bolt disconnects cancel reversible write application.** The session keeps
  reading with cancellation-safe framing while `RUN` executes, preserves
  pipelined partial frames, discards a partially staged batch on EOF, and
  releases the single writer. A durability commit that has already begun still
  runs to a definite outcome before the guard is released.
- **Traversal labels are verified from the live endpoint.** An edge type's
  declared source/destination labels are no longer treated as proof for raw
  writes that the storage API does not yet validate, preventing false-positive
  matches without changing the on-disk format.
- **Compaction pressure is observable.** Metrics separate prepare,
  install-wait and install-hold time, report per-trigger outcomes and L0/SST
  backlog, and attribute writer-lock waits across HTTP, Bolt, flush and
  maintenance paths.

## [2.0.1] - 2026-07-23: Indexed MERGE and search correctness

This patch removes the last quadratic path from idempotent bulk graph loads,
hardens index fallbacks, and improves large-object uploads without changing
the public API or on-disk format.

### Changed — performance

- **`MERGE` node existence checks use indexed candidates.** `_id`, declared
  single/composite unique keys (including keys on a secondary label), and
  non-unique string equality indexes now select candidates through point or
  transactional index probes before applying the complete pattern as a
  residual. A 500-row `UNWIND … MERGE` populates a unique-key map once per
  writer and then stays O(1) per row across commits and memtable flushes,
  instead of scanning the growing label for every row.
- **Label-agnostic node resolution is one id-primary point read.** Typeless
  graph expansion and node-by-id operations no longer repeat the same storage
  lookup once for every observed label.
- **Typeless node scans reconcile the physical node stream once.** `MATCH (n)`
  and label-free vector fallbacks no longer fan out across labels, so
  multi-label nodes appear exactly once and unlabeled nodes remain visible.
- **Persisted vector/FTS freshness is label-scoped without serving stale
  results.** New index descriptors retain the exact member NodeId range, so a
  newer SST proven to contain only another label can stay on the indexed path
  when its IDs are disjoint. Relabels, deletes, same-label writes, legacy
  descriptors, and ambiguous metadata still force the exact fallback.
- **Large compaction outputs use concurrent multipart upload.** Node/edge SSTs,
  vector and full-text indexes, bloom filters, and property sidecars at least
  5 MiB use the multipart protocol with 5 MiB chunks, bounded concurrency, and
  explicit abort on part/completion failure. Small immutable objects retain
  `PutMode::Create`; manifest CAS and commit durability are unchanged.

### Fixed

- **Unique-key `MERGE` is no longer O(N²).** Both existing and new keys take
  the same warm transactional index path, and node/relationship parameter-map
  properties now participate in the implicit match instead of being ignored.
  Numeric keys probe both integer and float encodings to retain Cypher's
  cross-type equality without giving up the indexed path; only ambiguous
  integral floats beyond the exact 53-bit range use the safe scan fallback.
- **Relationship `_id` handling is consistent.** Both inline and parameter-map
  relationship properties reject the node-only reserved `_id` slot in
  `CREATE` and `MERGE`.
- **Unique property sidecars resolve value reassignment correctly.** Reads
  confirm every historical claimant against its current node view instead of
  treating an SST's unrelated `max_lsn` as the posting's LSN and potentially
  hiding the live owner.
- **Vector search never drops persisted neighbours after index corruption.**
  Missing, legacy, or undecodable `.vg` data now explicitly selects the exact
  flat fallback even when fresh delta rows alone could fill `k`.
- **BM25 field semantics are stable across index freshness.** Requested
  property names are sorted and deduplicated for both indexed and flat paths,
  preventing fallback-only phrase/order changes or duplicate-field score
  inflation.
- **Release artifacts are version- and license-checked before publication.**
  GitHub binaries, four Python wheels plus the sdist, and multi-architecture
  Docker manifests now share a release metadata gate. Python distributions
  carry PEP 639 license metadata and the complete repository license.
- **The declared Rust 1.85 MSRV is reproducible again.** The object-store,
  Arrow table-rendering, and URL/IDNA ICU dependency lines are pinned to their
  final Rust-1.85-compatible releases, so local builds and the `rust:1.85`
  official image do not resolve crates that require newer language syntax.

## [2.0.0] - 2026-07-03: Enterprise-grade hardening — durability, resilience, and search completeness

A deep audit of the vector / text / graph search stack and the enterprise
durability path, followed by the full remediation. The major version marks the
milestone — the engine is now hardened for critical multi-tenant workloads —
**not** a breaking API change: everything that worked on 1.5.0 keeps working,
so the **Breaking** section is intentionally empty. New surfaces are additive
and new tuning knobs default to safe values.

### Added

- **`DROP VECTOR INDEX <name> [IF EXISTS]`** and **`DROP INDEX <name> [IF
  EXISTS]`** (drops a fulltext index) — a mis-created index is no longer
  permanent. The descriptor and the index's SSTs are removed in one manifest
  commit (the janitor reclaims the bodies), writes constrained by a
  wrong-dimension vector index are immediately un-bricked, and the freed
  `(label, properties)` slot can be re-created corrected. Wired through HTTP,
  Bolt, and the authz hook, mirroring the `CREATE` path.
- **Louvain and Brandes betweenness** — `CALL algo.louvain()` (modularity
  community detection, reports the partition's modularity) and `CALL
  algo.betweenness()` (bridge-node centrality), both deterministic and
  deadline-aware. Also exposed through the MCP `graph_algorithm` tool.
- **Graph projections on every `algo.*`.** An optional `{labels, edge_types,
  direction: 'natural'|'reverse'|'undirected'}` map restricts a procedure to the
  induced subgraph (unknown labels/types error rather than silently projecting
  nothing) — the canonical Neo4j GDS graph-projection workflow.
- **Phrase and prefix full-text queries.** The `search.bm25` query string now
  understands quoted `"exact phrase"` (position-adjacency, backed by positional
  postings in the new `.ft` v2 format) and trailing-`*` prefixes (vocabulary
  expansion), with identical semantics on the index path and the flat-scan
  fallback. Plain-term queries are byte-for-byte unchanged.
- **Demand-driven Bolt result streaming.** `RUN` answers `SUCCESS {fields}` only;
  each `PULL {n}` emits at most `n` records and reports `has_more` while rows
  remain, and `DISCARD` drops the remainder unsent — so a driver's `fetch_size`
  finally bounds what is buffered in flight instead of the server materialising
  and streaming the whole result at `RUN` time.
- **Writer health in the readiness probe.** `/v0/health` now reports `writer:
  "ok" | "degraded"` (plus a reason) and returns 503 while the writer is
  fenced/poisoned and the automatic reopen has not yet landed, so an orchestrator
  stops routing writes to a server that can only fail them. A lock-free read-side
  fence probe degrades readiness when a peer writer's epoch has fenced this node
  — a zombie replica no longer serves stale reads behind a green health check.
- **Byte-based flush + write backpressure knobs.** `NAMIDB_MEMTABLE_FLUSH_BYTES`
  (default 64 MiB) triggers a flush as soon as a committed write crosses it, and
  `NAMIDB_MEMTABLE_STALL_BYTES` (default 256 MiB) stalls writes until the flush
  catches up — bounding the un-flushed working set by bytes, not just the wall
  clock, so a burst loader cannot OOM the process between flush ticks.
  `/v0/health` exposes the live memtable size.
- **Bounded writer-lock acquisition.** `NAMIDB_WRITER_LOCK_TIMEOUT` (default 30s)
  caps how long a foreground write / DDL / admin flush / Bolt `BEGIN` waits for
  the writer mutex before failing fast with 503 (or a transient Bolt error), so a
  stuck or long-held writer no longer grows an unbounded request queue.
  Background tasks keep waiting as long as it takes.
- **Consistent online backups.** A backup now holds a persistent retention pin
  (a lease object under `manifest/pins/`, renewed as it copies) that the janitor
  honours, so a concurrent compaction + sweep can no longer delete objects out
  from under a running backup. Object copies stream via multipart instead of
  buffering each object whole in memory.

### Changed — performance

- **Compaction runs off the writer lock.** Split into a `prepare` phase
  (downloads, k-way merge, index rebuilds, and all object PUTs — off-lock) and a
  brief `install` phase that only re-takes the lock for the fence-checked
  manifest CAS. A multi-second compaction no longer blocks every concurrent
  write, and an abandoned prepare's bodies (at immutable UUID paths) are
  reclaimed by the orphan sweep.
- **Streaming compaction merge.** The merge is now a k-way streaming merge over
  per-source row-group cursors (only winning rows are materialised, into bounded
  chunks; sidecar / label-stats / vector / text builders observe the winner
  stream) instead of materialising the entire merged level in RAM, so peak
  compaction memory no longer scales with the level budget up to OOM.
- **O(1) published-memtable snapshots.** The memtable is a persistent
  `imbl::OrdMap`; publishing the read snapshot on every commit is now structural
  sharing instead of a full tree clone (which grew per-commit cost linearly with
  memtable size, quadratically across a flush interval, under the writer lock).
- **O(1) unique-constraint checks.** A per-writer transactional index replaces
  the full-label scan per written row, so constraint-bearing bulk writes are no
  longer O(N²); the sidecar fast-path scoping bug that disabled it in any
  multi-label deployment is fixed.
- **MIPS-correct dot-metric vector search.** Dot indexes are built and navigated
  over MIPS-augmented vectors, so the large-norm vectors that dominate a true
  inner-product top-k are actually surfaced (plain cosine navigation missed
  them). int8 index hits are rescored with the exact f32 metric, so served
  scores and top-k membership match the flat scan.
- **Faster graph & lookup paths.** Triangle counting is the compact-forward
  `O(E^1.5)` algorithm (was quadratic in hub degree); `shortestPath` /
  `allShortestPaths` use a per-seed visited-set BFS (was enumerating every walk);
  whole-graph `algo.*` builds do one label-agnostic id pass (was one full-store
  pass per label); `batch_lookup_nodes` prunes to the needed row groups with a
  byte-budgeted decoded cache (was decoding whole node SSTs into an unbounded
  per-snapshot cache); decoded `.vg`/`.ft` indexes are cached process-wide.
- **Multi-tenant cache memory is bounded.** The SST / node-view / adjacency
  caches are process-wide shared instances with global byte budgets (was a
  per-namespace budget each, so 100 namespaces could hold ~125 GiB); cache keys
  carry the namespace so tenants never collide, and eviction prunes the evicted
  namespace's entries.

### Fixed

- **A fenced or poisoned writer now recovers automatically.** Previously a single
  transient CAS/fence failure — or a second replica pointed at the same bucket —
  left every subsequent write failing forever while `/v0/health` still reported
  ok. All write paths, DDL handlers, flush ticks, and compaction-install paths
  now reopen the session in place (bounded retries), and health reports degraded
  until it lands.
- **Interrupted commits no longer wedge a namespace.** A crash between the
  manifest body PUT and the pointer CAS left an orphan body that blocked every
  future writer claim. `WriterSession::open` now repairs the stall — adopting the
  orphan when its WAL segment is durable and **content-verified** (an xxh3 in the
  descriptor proves the durable segment is ours, so a fenced peer's segment with
  a coinciding LSN can never be adopted, which would have committed
  negatively-acked writes), otherwise deleting it.
- **WAL segments and stale memtable snapshots are garbage-collected.** They were
  never deleted — unbounded object-store growth and an ever-growing cold-open
  `LIST` on every namespace. The janitor now reclaims dead WAL segments (under
  the same retention-horizon + min-age safety rule as SSTs) and superseded
  snapshots.
- **Multi-tenant namespace eviction no longer leaks.** Evicting a namespace now
  cancels its flush/compaction tasks (previously zombie tasks kept an `Arc` to
  the whole state — memtable and ~1 GiB of caches — alive forever and raced the
  namespace's next incarnation as a second writer).
- **Full-text index no longer disabled by an unrelated write.** The freshness
  gate is label-scoped: a write to a different label no longer turns every
  `search.bm25` into an `O(corpus)` flat scan; exact index-vs-flat parity is
  preserved by probing dirty ids against the index's document set.
- **Bolt decode is bounded** (a depth guard stops a pre-auth stack-overflow
  abort), the pre-delete pin re-check closes a mid-sweep backup race, and a batch
  of query-correctness fixes (relationship-uniqueness in variable-length expand,
  `LIMIT $k`, `DISTINCT` before `LIMIT`, `fingerprint_value` collisions, NULL
  ordering, self-loop double-counting, `SET` from a stale row clone,
  unique-sidecar re-verification) round out the audit.

## [1.5.0] - 2026-06-26: Vector search hardening — filtering, idempotent DDL, dimension safety

### Added

- **Structured `filter` on the KNN procedures.** `search.vector`,
  `search.hybrid`, and `db.index.vector.queryNodes` now take a `filter` map and
  compile it into the index-side predicate path — the same over-fetch + exact
  flat fallback the natural `MATCH … WHERE … ORDER BY score` form gets — instead
  of post-filtering an already-truncated top-`k` (which could starve a sparse
  tenant in a shared index to zero results). Qdrant-style shape: a scalar is
  equality, a list is `IN`, and a `{ gte, gt, lte, lt, eq, ne }` map is a range,
  AND-combined across keys (e.g. `filter: { tenant_id: $t, tier: [1, 2, 3] }`).
- **`CREATE VECTOR INDEX … IF NOT EXISTS`** and **`CREATE FULLTEXT INDEX …
  IF NOT EXISTS`** — re-declaring an index is now an idempotent no-op success
  instead of an "already exists" error (matching `CREATE INDEX` / `CREATE
  CONSTRAINT`), over both HTTP and Bolt. The int8-requires-cosine check is never
  suppressed.
- **Tunable beam width on the natural form.** A reserved, namespaced
  `$__vector_ef` parameter widens (or narrows) the Vamana beam for the
  operator-form filtered ANN, so a filtered query can finally trade recall for
  latency — previously only the procedures exposed `ef`. Explicitly **non-stable**
  (see RFC-036 for the first-class `OPTIONS { ef }` surface that supersedes it).
- **Prebuilt HTTP server binary.** Each GitHub Release now ships a
  `namidb-server-<tag>-<target>` archive built with `--features
  vector-index,text-index`, so `CREATE VECTOR INDEX` / `CREATE FULLTEXT INDEX`
  and index-backed KNN/BM25 work out of the box without building from source. A
  feature-on CI job now exercises the vector/text code paths that the default
  build compiles out, and the Docker image is built with the features on.
- **RFC-030** (the DiskANN/Vamana vector index, previously cited in code but
  undocumented) plus design RFCs **031** (ANN benchmark methodology, with
  reproducible recall/latency numbers), **032** (true pre-filtering /
  filtered-DiskANN), **033** (rich properties + named/sparse/multi-vector),
  **034** (writer concurrency), **035** (incremental index maintenance), and
  **036** (first-class `ef` surface); a `docs/multi-tenancy.md` operator guide.

### Changed

- **Filtered ANN adaptively widens before falling back to a flat scan.** A
  selective `WHERE` / `filter` no longer over-fetches a single fixed ×8 and then
  drops to an `O(n)` flat scan: the index fetch grows geometrically
  (×8 → ×32 → ×128 → ×512) until enough candidates survive the predicate, so a
  moderately selective filter is served from the index. The exact flat scan
  remains the ground-truth fallback. No-filter queries are unchanged.
- **Hybrid sparse leg no longer starves a filter.** With a `filter` present, the
  BM25 leg fetches a much deeper ranking (`k × 512`, matching the dense leg's
  maximum widening depth) before applying the predicate at fusion, rather than
  truncating to `k_sparse` first — so a filter-matching document ranked past
  `k_sparse` is no longer dropped. The depth is bounded (not the whole corpus) to
  avoid a resource cliff on a common query term. `linear` fusion's score
  calibration is window-sensitive under filtering; the default RRF fusion is
  rank-based and unaffected.

### Fixed

- **Zero-magnitude query vector divergence (cosine).** A zero-magnitude query
  made `cosine_similarity` undefined; the flat path correctly returned no rows
  (3-valued-logic `NULL`), but the index path returned `k` rows scored `0.0`,
  breaking the invariant that the index returns exactly what the flat scan would.
  The index path now agrees (empty) for a zero cosine query. Dot/L2 remain
  well-defined on a zero query.

### Changed — behaviour

- **Write-time embedding dimension enforcement.** When a vector index covers a
  `(label, property)`, writing an embedding of the wrong dimension to that
  property is now **rejected** (`ExecError::Constraint`) instead of being silently
  accepted — a single mismatched row previously poisoned the entire `.vg` build,
  permanently dropping every query for that index to the flat scan. A
  correct-dimension *bare list* (`embedding = [f, …]`, no `vector()`) is coerced
  to a dense vector so it is actually indexed rather than silently skipped at
  build time. Enforcement is scoped to the property a write touches (a `SET` of
  an unrelated property on a node with a legacy wrong-dimension embedding still
  succeeds), and a label-add validates the existing embedding against the gained
  label's index. Pre-existing rows are not retro-validated.

## [1.4.0] - 2026-06-23: World-class vector & graph — hybrid search, full-metric ANN, int8, FastRP

### Added

- **Hybrid search — `CALL search.hybrid({…})`.** Fuses a dense (vector KNN) and
  a sparse (BM25) retrieval into one ranking. Default fusion is **Reciprocal
  Rank Fusion** (RRF, k=60) — rank-based, so it needs no score calibration across
  the cosine and BM25 scales (the same default Elasticsearch / Weaviate / Qdrant /
  pgvector ship); `fusion: 'linear'` does a weighted min-max blend (`alpha` on the
  dense leg). Each leg independently serves from its index or its exact flat scan,
  so hybrid is freshness-equivalent to running the two separately and fusing.
  Configure either or both legs: `query_vector`+`vector_property` (dense),
  `query_text`+`text_property(ies)` (sparse), plus `k`, `ef`, `rrf_k`, `alpha`,
  `metric`.
- **`CALL search.vector({…})`** — vector KNN as an ergonomic procedure, with a
  tunable `ef` beam width (recall vs latency), mirroring `search.bm25`.
- **Neo4j-compatible `CALL db.index.vector.queryNodes(indexName, k, queryVector
  [, {ef}])`** — resolves the index by name and serves it through the same path.
- **FastRP structural embeddings — `CALL algo.fastRP({dimension, iterations,
  iteration_weights, normalization_strength, seed})`.** Turns pure graph structure
  into dense f32 embeddings (Fast Random Projection) with no model or external
  service. The output is exactly the `(node, embedding)` shape the vector index
  ingests, so "find structurally similar nodes" becomes a vector KNN over a `.vg`
  built from the graph itself. Deterministic for a fixed seed, near-linear,
  cancellable.
- **All three vector metrics now serve from the Vamana index.** Previously only
  `cosine` used the `.vg`; `dot_product` and `euclidean_distance` fell back to the
  O(n) flat scan. The `.vg` now stores the **original (un-normalised) vectors**
  and reranks candidates with the **true metric**, so the index score equals the
  flat scan's exactly (cosine similarity / raw dot, higher = closer; L2 distance,
  lower = closer). `euclidean` navigates with a new L2 space; `cosine`/`dot`
  navigate with cosine. (`.vg` format bumped; old `.vg` files are skipped and
  rebuilt by compaction.)
- **int8 quantization for vector indexes** — `CREATE VECTOR INDEX … WITH
  {quantization: int8}`. Stores per-vector int8 codes + a scale instead of full
  f32 (~4× smaller `.vg`, the DiskANN memory/storage win for object-storage-first
  indexes where the whole index is fetched per search). Cosine-only (the
  scale-invariant int8 space); recall stays above ~0.80 and the score is the
  quantized cosine. Opt-in per index; the default stays full-precision f32.

### Fixed

- **CRITICAL — a partial compaction silently truncated the vector/text index.**
  The `.vg`/`.ft` rebuild ran on every node merge from the *merged subset* and
  unconditionally dropped the prior index, so a shallow L0+L1 sweep deleted the
  deep index that covered L2/L3 — permanent recall loss vs the flat scan, with no
  error. The rebuild now runs only on an **authoritative** (deepest-level) merge
  that spans the full label corpus; the freshness gate is now LSN-based
  (`index_outrun_by_nodes`), so a newer `Nodes` SST at *any* level (not just L0)
  makes the read fall back to the exact flat scan until an authoritative rebuild.
- **CRITICAL — a `WHERE` predicate could be silently dropped from an indexed KNN.**
  When predicate pushdown folded a filter into `NodeScan.predicates` before the
  vector rewrite ran, the rewrite discarded those predicates. The rewrite now
  refuses to fire when the scan carries pushed predicates (the flat path keeps and
  honours them); the common filtered-ANN case (a `Filter` above the scan) is
  unaffected.
- **HIGH — a dimension-mismatched query returned silently-wrong results from the
  index** (a prefix-scored cosine) where the flat path errors. The index path now
  validates the query dimension and falls back to the flat scan (which raises the
  canonical mismatch error).
- **HIGH — `ORDER BY` with no `LIMIT` (k = u64::MAX) panicked** the executor via a
  `Vec::with_capacity` overflow; such plans are no longer rewritten to the index.
- **`euclidean_distance` KNN was rewritten in the wrong direction.** The rewrite
  required `DESC` (farthest-k) and never fired for the correct nearest-first `ASC`
  euclidean query; it now matches the metric's natural direction.
- The KNN→`VectorSearch` rewrite now reaches a KNN nested in a UNION branch, a
  `CALL {}` subquery, a join, or an aggregate (previously only top-level shapes).
- A `.vg` decoded from a corrupt/foreign body with an out-of-range entry point
  **panicked** the search; `decode` now validates the graph and the read path
  skips an undecodable `.vg` (→ flat scan) instead of erroring the query.
- The indexed-KNN materialisation loop now polls the query deadline (a filtered
  ANN can do up to `k×8` cold node lookups), and a plain-KNN flat fallback now
  materialises the full node so a `RETURN d.<prop>` is no longer null.
- **PageRank produced negative (and >1) scores** when a node's out-edges mixed
  signs but summed positive — a negative edge injected negative mass. Negative
  weights are now treated as absent (PageRank is defined for non-negative
  weights).
- **`algo.wcc` assigned non-deterministic component ids** (HashMap iteration
  order); ids are now assigned in node-insertion order, like `label_propagation`.
- `Int8Space::query_distance` returned distance 0 (a false perfect match) for a
  zero-vs-nonzero pair; it now returns 1.0, matching the f32 / pair-distance
  convention.

## [1.3.0] - 2026-06-22: Vector search reaches the index — filtered and fresh

### Fixed

- **The Vamana vector index (`vector-index`) was never used by Cypher queries.**
  The optimizer's KNN → `VectorSearch` rewrite only matched the non-terminal
  `WITH d ORDER BY cosine_similarity(d.emb, $q) DESC LIMIT k` shape (projection
  *inside* the `TopN`). The natural, common form — a terminal
  `RETURN d.x AS t, cosine_similarity(d.emb, $q) AS score ORDER BY score DESC
  LIMIT k` — lowers with the projection *outside* the `TopN`, which the matcher
  did not recognize, so every vector query silently fell back to the O(n) flat
  scan. The result-equivalence tests passed regardless, because the flat
  fallback is exact. The matcher now handles both shapes (preserving the outer
  projection on top of the new `VectorSearch`), so an indexed KNN actually serves
  from the `.vg`. A new test asserts the optimized plan contains `VectorSearch`,
  and the `ann-bench` harness reports it end-to-end. The index serves **cosine**
  KNN; dot-product and Euclidean still use the exact flat scan (the index would
  return a score on a different scale than the flat path).
- The freshness gate for both the vector and BM25 (`text-index`) indexes tested
  `scope == label` for an L0 `Nodes` delta, but node SSTs are id-primary (one SST
  spans every label, flushed with an empty scope), so the check never matched —
  a node flushed to L0 but not yet compacted into the index was invisible to the
  indexed read (neither in the index nor the cleared memtable), silently
  returning a stale top-k. The gate now detects any L0 node delta and falls back
  to the exact flat scan for that window.

### Added

- **Filtered ANN.** A `WHERE` on the KNN candidate set — a label/property
  predicate or a `cosine_similarity(...) >= t` threshold — that references only
  the searched binding is now folded into the `VectorSearch` as a residual
  `post_filter` and evaluated per candidate, instead of disabling the index
  rewrite. The index over-fetches so the filter can't starve the top-k, and
  falls back to the exact flat scan when a selective filter leaves fewer than `k`
  survivors. This is the entity-resolution pattern (vector + label filter +
  similarity threshold) served from the index. A predicate touching another
  binding still bails to the flat path, unchanged.
- **Index freshness.** The indexed KNN path unions the committed-memtable and
  staged-overlay delta that the `.vg` has not yet absorbed: freshly written /
  updated embeddings are merged into the candidate set and re-scored, while ids
  that were tombstoned, lost the indexed label, or dropped their embedding are
  suppressed. While an un-compacted L0 node delta exists the path falls back to
  the exact flat scan (mirroring the BM25 text index). A node written after the
  last compaction is visible to the index search immediately, so the ANN answer
  stays equivalent to the flat scan instead of going stale until the next compaction.
- **`namidb-bench ann-bench`** (gated behind the crate's new `vector-index`
  feature): builds a real `.vg` by compaction and measures the Vamana index's
  recall@k against the exact flat KNN plus index-vs-scan latency, over clustered
  or uniform synthetic embeddings. It also reports `cypher_index_path_reachable`
  — whether a plain KNN Cypher query is rewritten to the indexed path — so the
  reachability fix above stays regression-tested from the outside.

## [1.2.0] - 2026-06-21: Composite constraints, IF NOT EXISTS, and SHOW

### Added

- Composite (multi-property) uniqueness constraints:
  `CREATE CONSTRAINT [name] FOR (n:Label) REQUIRE (n.a, n.b, …) IS UNIQUE`.
  The tuple is unique per label; a node is exempt unless every listed property is
  present and non-null (matching Cypher semantics). Enforced on `CREATE`,
  `MERGE`-create and `SET` against the read-your-own-writes overlay, and the
  existing data is validated when the constraint is declared (a pre-existing
  duplicate tuple is rejected). Single-property uniqueness is unchanged — it
  still sets the planner point-lookup hint and emits the equality sidecar.
- `IF NOT EXISTS` on `CREATE CONSTRAINT` and `CREATE INDEX`: re-declaring an
  existing object is a no-op success instead of an error. Without it, declaring a
  constraint that already exists (by name or by the same label + property set) is
  now rejected, matching Neo4j.
- Optional names on constraints are recorded; `SHOW CONSTRAINTS` and
  `SHOW INDEXES` list the declared schema objects (columns `name`, `type`,
  `entityType`, `labelsOrTypes`, `properties`). Available over HTTP, Bolt, and
  the embedded Python client.
- The embedded Python client now executes `CREATE CONSTRAINT` / `CREATE INDEX` /
  `SHOW …` directly (intercepted before planning), so schema DDL no longer
  requires a Bolt/HTTP round-trip.

## [1.1.0] - 2026-06-21: Cypher DDL, subqueries, FOREACH, and pattern extensions

### Fixed

- `nodes(path)` over a variable-length path now carries the **start** node's full
  properties, not just its id. Previously projection pushdown pruned the source
  scan (since only `nodes(p)` referenced it), so the first path node came back
  with NULL properties and a predicate like `all(x IN nodes(p) WHERE x.age >= 1)`
  wrongly filtered the path out.

### Added

- Open-ended and parameterised variable-length relationships. `*` (any length),
  `*N..` (N or more) and `*..M` now parse, lifting the previous requirement of an
  explicit upper bound; an open upper bound is clamped to a hop cap
  (`UNBOUNDED_VAR_LENGTH_CAP`, 64) at execution. A bound may also be a query
  parameter — `*1..$n`, `*$n`, `*$a..$b` — resolved per execution, so the same
  plan traverses to a depth chosen at call time. (`shortestPath` still requires a
  statically finite bound.)
- Inline label disjunction in node patterns: `(n:A|B)` matches a node carrying
  ANY of the listed labels (vs `(n:A:B)`, which still requires ALL). Works on a
  scanned node, on an expand target `(a)-[:R]->(b:A|B)`, and as a WHERE-position
  predicate; the two separators may not be mixed. (An OPTIONAL-MATCH target with
  `|` is not supported yet.)
- `EXISTS(…)` / `EXISTS { … }` in a `WITH … WHERE` or `RETURN`-position `WHERE`
  now hoists to a SemiApply like a `MATCH … WHERE` does, instead of failing at
  evaluation.
- `CALL { <subquery> }` — subquery blocks, both uncorrelated and correlated.
  Uncorrelated: a self-contained `RETURN`-terminated query whose result rows
  combine (cartesian) with the enclosing scope and whose `RETURN` columns become
  outer bindings — so `CALL { MATCH … RETURN count(*) AS c }` brings an aggregate
  into the outer query. Correlated (`CALL { WITH <bound vars> … }`): the leading
  `WITH` imports outer bindings and the subquery runs once per outer row (a
  lateral join via the new `Apply` operator), e.g. per-row neighbour expansion or
  top-N. The importing `WITH` must be a bare pass-through of bound variables.
  Subquery bodies expose only their RETURN columns to the outer scope; a body
  without a RETURN leaks nothing. A `UNION` / `UNION ALL` inside the block is
  supported for the uncorrelated form (`CALL { MATCH … RETURN x UNION MATCH …
  RETURN x }`). A correlated subquery body may also write — `MATCH (a) CALL { WITH
  a CREATE (a)-[:R]->(:X) }` runs the write once per outer row. (UNION in a
  correlated subquery is still unsupported.)
- `EXISTS { MATCH … [WHERE …] }` — the Neo4j 5 existential subquery form, in
  addition to the existing `EXISTS(pattern)` function. Correlated on outer
  bindings, supports an inner `WHERE` (and nested `EXISTS`), and `NOT EXISTS {…}`.
  Lowers to the same SemiApply operator, so it runs on both executor paths.
- `FOREACH (x IN list | <update clauses>)` — run side-effecting updates
  (CREATE / SET / MERGE / REMOVE / DELETE, and nested FOREACH) once per list
  element. It is a pass-through over its input rows (a clause after FOREACH keeps
  the same cardinality), so it covers both the bulk-write idiom
  `FOREACH (x IN $rows | CREATE …)` and per-matched-row updates. A read-modify-
  write on a node bound by the outer clause accumulates across iterations
  (`SET c.n = c.n + i`). The body is restricted to updating clauses (a read
  clause inside FOREACH is rejected at planning).
- `CREATE CONSTRAINT [name] FOR (n:Label) REQUIRE n.prop IS UNIQUE` (and the
  legacy `ON (n:Label) ASSERT …`) and `CREATE INDEX [name] FOR (n:Label) ON
  (n.prop)` (and legacy `ON :Label(prop)`) — schema DDL in Cypher for uniqueness
  constraints and secondary indexes, instead of only the programmatic schema
  API. A unique constraint validates existing data first (rejects creation with
  409-style "duplicate" if already violated) and then the write path enforces it
  on `CREATE`/`MERGE`/`SET`; a duplicate now returns **409 Conflict**. Both are
  always-on (no Cargo feature), intercepted on HTTP and Bolt, gated by the
  read-only/`AuthzHook` policy, and rejected inside a transaction.
- Cypher path functions `nodes(path)` and `relationships(path)`, and the list
  quantifier predicates `all`/`any`/`none`/`single(x IN list WHERE pred)`.
  Together they express intermediate-node filtering, e.g. a per-tenant guard
  `WHERE all(t IN [a.tenant, b.tenant] WHERE t = $t)`.
- `CALL search.bm25({label, text_property | text_properties, query, k?})` —
  full BM25 lexical search with **real IDF**. It scans the label's text
  property, builds corpus statistics (document count, average length, per-term
  document frequency) in one pass, then weights rare query terms above common
  ones — the signal the per-row `bm25(text, query)` scalar (IDF = 1.0) cannot
  see. Yields `node` + `score`, ordered by relevance. The MCP `hybrid_search`
  lexical channel now ranks through it, so hybrid results reflect true term
  rarity. The corpus-free scalar remains for inline use.
- `CREATE FULLTEXT INDEX <name> ON :Label(prop[, prop…])` — a **persistent
  inverted index** for BM25, behind the new `text-index` Cargo feature (default
  off; byte-identical when disabled). It is built during compaction (an inverted
  index of postings + corpus statistics, mirroring the vector index), and
  `CALL search.bm25` answers from it automatically when its `(label, properties)`
  match — touching only documents that contain the query terms instead of
  re-scanning the corpus — falling back to the flat scan otherwise. The index
  reflects the compacted corpus and is rebuilt on each compaction.

### Fixed

- Variable-length paths to a labelled far end now traverse through intermediate
  nodes of other labels: `(s:Service)-[:R*1..n]->(a:Algorithm)` previously
  returned empty whenever the intermediate hops were not themselves `Algorithm`
  (the far-end label filter pruned the frontier instead of just the result), and
  `shortestPath` to a labelled target shared the bug. The label now constrains
  results, not traversal.
- Path-binding plan analysis: a `WHERE`/`RETURN` over `p` from a variable-length
  `MATCH p = …` no longer mis-binds. The Expand's `path_binding` is now counted
  as a produced alias (so predicate pushdown keeps a `p`-referencing filter above
  it) and the factorised executor materialises the trail instead of dropping it.

## [1.0.0] - 2026-06-20: first stable release

First stable release. The on-disk format, the Cypher surface, the HTTP/Bolt
servers, and the embedded Python/Rust APIs are now covered by semantic
versioning.

### Added

- Graph algorithms expanded from 2 to 7 procedures, exposed identically
  through Cypher `CALL algo.*` and the MCP `graph_algorithm` tool:
  - `algo.degree` — in/out/total degree centrality.
  - `algo.scc` — strongly connected components (iterative Tarjan, no
    recursion limit on deep graphs).
  - `algo.triangle_count` — triangles per node plus the local clustering
    coefficient.
  - `algo.label_propagation` — community detection (asynchronous,
    deterministic label propagation).
  - `algo.shortest_path` — single-source shortest paths, BFS (hop count) by
    default or Dijkstra over non-negative `weight`s with `{weighted: true}`.
  Every kernel has a cancellable variant that honours the query deadline, so
  a heavy `CALL` on a large graph stays interruptible. Output rows and the
  MCP ranking/grouping use deterministic tie-breaks.

### Changed

- The project is now developed and released by NamiDB, Inc.

## [0.18.1] - 2026-06-20: ownership and durability

### Fixed

- s3b versioned-pointer forward probe is now fail-closed when its scan window
  is exhausted (a stale pointer is never served), and `bootstrap()` recovers a
  half-written namespace instead of wedging.

### Changed

- Ownership and licensing updated to NamiDB, Inc.

## [0.18.0] - 2026-06-15: Cypher write ergonomics and bulk-load

### Added

- `SET n += {map}` (merge) and `SET n = {map}` (replace). The map forms
  previously parsed but errored at execution. `+=` merges the map into the
  node or relationship (a null value removes a key); `=` replaces the whole
  property set. Uniqueness and NOT NULL are checked against the final set, so
  a `=` that drops a required column is rejected rather than committed.
- `datetime()` and `date()` constructors. No-arg returns the current UTC
  instant / today, a single ISO-8601 string parses to the same. Previously
  every temporal constructor fell through to "not supported in v0".
- Label predicate in `WHERE`: `WHERE n:Label`, `n:A:B`, and `NOT n:Person`,
  reusing the existing label-membership builtin.
- Bulk-load edges from Parquet: `load_edges` in the storage loader plus
  Python `Client.load_parquet_nodes` / `load_parquet_edges`, the
  file-to-graph fast path with no per-row dict construction. The loader was
  nodes-only.

### Changed

- Variable-length paths are now allowed under `OPTIONAL MATCH`. Lowering and
  the walker already handled the combination, only the parser rejected it.

### Fixed

- `UNWIND list AS row MATCH (a {x: row.a}), (b {x: row.b})` now propagates the
  row binding across comma-separated pattern parts, so the canonical bulk-edge
  load (look up both endpoints per row, then CREATE the edge) runs in one
  round-trip instead of failing with "binding row not bound".
- The Python low-level bulk API (`upsert_node`, `upsert_node_with_labels`,
  `merge_nodes`) now enforces declared unique constraints, the same check the
  Cypher CREATE path runs, instead of committing duplicate unique-property
  values silently.

## [0.17.0] - 2026-06-14: int8 vector storage and scoring

### Added

- int8 vector storage. A new `Int8Vector(dim)` property type stores an
  embedding as one `FixedSizeBinary(4 + dim)` column: a 4-byte per-vector f32
  scale followed by the int8 codes (`x_i ≈ code_i * scale`), 4x smaller than
  `FloatVector`. Writing an f32 vector to an int8 column quantizes it on the
  fly with a per-vector max-abs scale, which 0.16.0's `namidb-bench
  vector-recall` harness measured at recall@10 around 0.98 to 0.99 at dim 256
  and 1536.
- The similarity builtins (`cosine_similarity`, `dot_product`,
  `euclidean_distance`) and `size()` now accept a stored int8 vector, scoring
  an f32 query against it by dequantizing on the fly (the asymmetric case:
  f32 query, int8 stored), with f64 accumulation. Encoding is fixed per
  property, so compaction never sees a mixed f32/int8 column. Declaring an
  int8 column goes through the programmatic / offline-builder schema path for
  now; a vault-load `--quantize` opt-in is a follow-up.

## [0.16.0] - 2026-06-13: read-your-own-writes traversals, int8 quantizer foundation, writer-lock and space-leak fixes

### Added

- MCP `vector_search` gains an optional `where` argument: a Cypher predicate
  over the matched node that pre-filters the candidate set *before* cosine
  ranking, so a metadata-constrained semantic search returns the true top-k
  within the filter instead of post-filtering (and truncating) the global
  top-k. Still read-only.
- A traversal that runs directly above a write in one statement now sees the
  edge that write just staged. `CREATE (a)-[:R]->(b) WITH a MATCH (a)-[:R]->(x)
  RETURN x` previously failed with a "write operators require execute_write"
  error and committed nothing; it now stages the write and expands over the
  read-your-own-writes overlay, returning `b`. Closes the last RFC-026 Q1 gap.
- `namidb-bench vector-recall`: a harness that measures int8 quantization
  recall@k and latency against exact f32, plus a per-vector int8 quantizer in
  `namidb-core` (`quantize_i8` / `dequantize_i8`, max-abs scale so the full
  int8 range is used at any dimension). Foundation for int8 vector storage; no
  on-disk format change yet.

### Changed

- MCP `vector_search` memoises the query embedding (keyed by embedder id +
  text) and the namespace's stored embedder id, so a query repeated in a RAG
  loop is embedded once — one API call instead of N for a remote embedder —
  and the embedder-mismatch guard no longer runs an extra lookup per search.
- The server now applies soft write-stall backpressure by default
  (`--write-stall-l0` defaults to `24`, three times the reactive-compaction
  trigger). Before, backpressure was off, so a writer could outrun compaction
  and let L0 grow unbounded, inflating read amplification. It is invisible
  under normal load and only delays a committed write under sustained
  overload; set `--write-stall-l0 0` to restore the old unbounded behaviour.

### Fixed

- A Bolt statement that failed inside an explicit transaction (for example a
  mid-transaction query timeout) left the session holding the global writer
  lock. A `RESET` after the failure recovered the session to a usable state but
  never released the writer, so one client could wedge every other write on the
  server until its connection closed. The transaction is now rolled back as
  soon as an in-transaction statement fails, and `RESET`/`GOODBYE` release it
  from the failed state too.
- The orphan sweep now reclaims superseded manifest snapshots
  (`manifest/v{N}.json`) below the retention horizon. Before, every commit,
  flush, and compaction wrote an immutable manifest snapshot that was never
  deleted, so the `manifest/` prefix grew by one object per write forever:
  unbounded space amplification independent of how much data was stored.

## [0.15.0] - 2026-06-10: production hardening — write timeouts, NOT NULL, backup/restore, token roles, bounded top-k

### Breaking

- Server-initiated writes are now bounded by a wall-clock timeout that
  defaults to `--query-timeout` (30s). Before this, writes ran unbounded; a
  bulk load or large `MERGE`/`DELETE` that takes longer than the budget now
  aborts and rolls back. To keep the old unbounded behaviour set
  `--write-timeout 0s` / `NAMIDB_WRITE_TIMEOUT=0s`, or raise the budget to a
  value that fits the workload. Embedded callers are unaffected: the bare
  `execute_write` / `execute_write_staged` stay unbounded.
- A property a label declares `nullable = false` is now enforced on write,
  where before the flag was advisory. A `CREATE` that omits it or sets it to
  `NULL`, a `SET p = NULL`, a `REMOVE p`, or adding the declaring label to a
  node that lacks the value are all rejected with a constraint error. Schemas
  that declared `nullable = false` without supplying the value on every write
  will now see those writes fail; mark the property nullable, or supply a
  value. Enforcement is node-only and pure (no extra read): edges still carry
  no declared-property validation.

### Added

- Write-query timeout. A write statement now honours a wall-clock deadline,
  so a runaway `MERGE`/`DELETE` is aborted instead of pinning the single
  writer of a namespace. The deadline rides the same cooperative
  cancellation the read path uses, and a write that overruns has its pending
  batch discarded, so nothing partial is committed. Configure it with
  `--write-timeout` / `NAMIDB_WRITE_TIMEOUT`; it defaults to the read budget
  (`--query-timeout`), and `0s` opts a write back into running unbounded. It
  applies to HTTP and Bolt auto-commit statements and to each statement of a
  Bolt explicit transaction. Embedded callers reach it through the new
  `execute_write_with_deadline` / `execute_write_staged_with_deadline`; the
  existing `execute_write` / `execute_write_staged` stay unbounded.
- NOT NULL constraint enforcement. Declaring a property `nullable = false`
  now makes it a hard write-time invariant, alongside the existing unique
  constraint, so a label's required properties cannot be left null through
  `CREATE`, `SET`, `REMOVE`, `MERGE`, or a label addition. Violations surface
  as `ExecError::Constraint` (HTTP 4xx / Bolt failure), the same path unique
  violations take.
- Consistent backup and restore. `namidb backup --from <uri> --to <uri>`
  copies a point-in-time snapshot of a namespace: it pins a manifest version
  and copies its closure (the manifest, every SST and its bloom / unique /
  equality / label-index side-cars, and the WAL segments still needed for
  recovery). Every one of those objects is immutable once written, so the
  snapshot is consistent by construction rather than a racy `aws s3 sync`.
  `namidb restore --from <uri> --to <uri>` is the same copy in the recovery
  direction. The destination is left as a self-contained, openable namespace
  (renumbered to a fresh version 0). `--version N` pins a specific committed
  version; `--force` overwrites a destination that already holds a namespace.
  Also exposed as the library function
  `namidb_storage::copy_namespace_snapshot`. Run against a quiescent source;
  there is no `FREEZE` yet, so a concurrent compaction plus orphan sweep
  could delete a pinned object mid-copy.
- Per-token roles and multiple tokens. A new `--auth-tokens-file` /
  `NAMIDB_AUTH_TOKENS_FILE` points at a JSON file of tokens, each granting
  `read-only` or `read-write`:

  ```json
  { "tokens": [
      { "name": "ci",        "token": "…", "role": "read-write" },
      { "name": "dashboard", "token": "…", "role": "read-only"  }
  ] }
  ```

  A read-only token may run reads but is refused on any write or admin flush,
  over both HTTP (`403 Forbidden`) and Bolt (`Neo.ClientError.Security.
  Forbidden`). Keeping secrets in a file also keeps them out of the process
  arguments. The existing single `--auth-token` still works and grants
  read-write; the tokens file takes precedence when both are set.
  Per-namespace token scoping is deferred until multi-namespace routing
  exists (the server serves one namespace today).

### Changed

- Bounded top-k for `ORDER BY ... LIMIT`. When a limit bounds the result to
  `k = skip + limit` rows and `k` is smaller than the number of candidates,
  the `TopN` operator now keeps only the `k` best in a max-heap instead of
  materialising and sorting every candidate: O(n log k) time and O(k) memory
  rather than O(n log n) and O(n). This is the hot path for K-nearest-neighbour
  vector search (`ORDER BY cosine_similarity(n.embedding, $q) DESC LIMIT k`),
  which previously sorted the whole scanned set. Results are identical to the
  full sort, ties included. (The flat O(n) scan and uncompressed f32 vectors
  remain; int8 quantization and an ANN index are the next steps.)

## [0.14.0] - 2026-06-07: vector search and embeddings, TLS, Prometheus metrics, leveled-lite compaction

### Added

- Vector search. Three scalar similarity/distance builtins,
  `cosine_similarity`, `dot_product` and `euclidean_distance`, operate on a
  stored vector property or a numeric `$param` array, so K-nearest-neighbour
  search is expressible through the existing scan + `ORDER BY` + `LIMIT` path:
  `MATCH (n:Note) WHERE n.embedding IS NOT NULL RETURN n ORDER BY
  cosine_similarity(n.embedding, $q) DESC LIMIT 10`, with the `WHERE` clause
  acting as a pre-filter on the candidate set. NULL propagates, a
  zero-magnitude vector makes cosine NULL, and a dimension mismatch is a clear
  error; `size()` returns a vector's dimension.
- Embeddings on vault load. `load-vault --embed` (and the MCP server by
  default) computes a text embedding for each note and stores it as an
  `embedding` property, so semantic search works over an Obsidian vault. The
  default embedder is local, deterministic and dependency-free (a hashing
  embedder; lexical similarity). Build with `--features remote-embedder` and
  set `NAMIDB_EMBEDDER=remote` plus `NAMIDB_EMBED_PROVIDER` (openai, voyage,
  cohere, gemini or jina) and an API key to embed with a real model instead;
  the load batches notes into one request per call. Each note is stamped with
  the embedder identity, and a search refuses (rather than ranking wrongly) if
  the namespace was embedded by a different model than the one querying it; a
  sync that would switch the embedder is likewise refused.
- MCP `vector_search` tool: semantic K-NN over the vault. It takes
  natural-language query text, embeds it server-side with the same embedder
  that indexed the notes, and returns the closest notes by cosine similarity.
- Read-your-own-writes for edges (RFC-026 edge overlay). A traversal that
  runs after an edge is staged in the same transaction now sees that edge:
  every edge read path (`out_edges` / `in_edges` over both the SST scan and
  the CSR adjacency, plus the WCOJ `sorted_partners` and the edge-type scan
  and count) merges the writer's staged batch last-LSN-wins, so a staged
  upsert is traversable and a staged tombstone hides a committed edge. This
  completes the node overlay shipped in 0.13.0; a read against a plain
  committed snapshot is unchanged, and reads outside a write context have
  nothing staged and pay nothing. Running a read pipeline directly above a
  write within one statement (`CREATE (a)-[:R]->(b) WITH a MATCH
  (a)-[:R]->(x)`) is still a follow-up: the staged edge is visible to a later
  statement or an in-transaction read, not to an expand stacked on the same
  statement's write.
- Operability: a lock-free liveness probe, graceful `SIGTERM`, and a container
  healthcheck. A new unauthenticated `GET /v0/livez` answers without taking any
  lock or reading namespace state, so a long write or compaction (which holds
  the writer lock) no longer makes a liveness probe hang and get the server
  killed; `GET /v0/health` now reports the published snapshot's version and
  epoch without the writer lock too. The server drains on `SIGTERM` (what
  `docker stop`, systemd and Kubernetes send), not only on Ctrl-C: a shared
  signal stops the HTTP server and the Bolt listener together. A `Dockerfile`
  ships with a `HEALTHCHECK` targeting `/v0/livez`.
- TLS on the serving path (`--tls-cert` / `--tls-key`, env `NAMIDB_TLS_CERT` /
  `NAMIDB_TLS_KEY`). One PEM certificate chain and key enable rustls on both
  the HTTP REST API (HTTPS, served via `axum-server`) and the Bolt listener
  (a TLS handshake in front of the same session loop, since the Bolt session
  is generic over its transport). The `ring` crypto provider is selected
  explicitly, so the build needs no aws-lc-rs C toolchain. Both `--tls-cert`
  and `--tls-key` must be set together; with neither the server stays
  plaintext exactly as before, and the graceful-shutdown drain works on both
  the TLS and plaintext paths.
- Prometheus metrics and a slow-query log. A new unauthenticated `GET
  /v0/metrics` renders the process query metrics in the Prometheus text
  exposition format: `namidb_queries_total` and `namidb_query_duration_seconds`
  (a latency histogram), both split by protocol (`http` / `bolt`) and read vs
  write, plus `namidb_queries_in_flight`, `namidb_slow_queries_total`,
  `namidb_build_info` and `namidb_uptime_seconds`. The registry is a small
  hand-rolled set of lock-free atomic counters, so the hot path stays
  allocation-free and pulls in no new dependency. Both serving paths feed one
  shared registry, and the stopwatch stops before the optional write-stall
  sleep, so backpressure is not counted as query latency; Bolt schema
  introspection probes are not counted as queries. Separately,
  `--slow-query-threshold` (env `NAMIDB_SLOW_QUERY_THRESHOLD`, default `1s`,
  `0s` disables) logs any query at or above that wall-clock at WARN with its
  protocol, kind, status, elapsed and statement text. The statement text only,
  never its parameters, which can carry sensitive values.

### Changed

- Leveled-lite compaction (RFC-027 P4). Compaction keeps one SST per `(kind,
  scope, level)` across L1..Lk with a per-level byte budget
  (`NAMIDB_COMPACTION_BASE_BYTES` / `NAMIDB_COMPACTION_LEVEL_RATIO`, defaults
  8 MiB / 10). New L0s drain into L1, and a merge cascades into a deeper level
  only when the accumulated bytes exceed that level's budget, so the large
  base levels are rewritten rarely. This bounds write amplification, the cost
  the previous full-bucket compaction traded for its space bound, while space
  and read amplification stay bounded. Tombstone and superseded-version GC now
  runs only on the merge whose output is the bucket's deepest occupied level,
  where the LSM invariant (a shallower level holds the newer LSN for a key)
  guarantees the dropped tombstone shadows nothing.

### Fixed

- Unique constraints are enforced for non-string properties. A property
  declared unique is now checked on `CREATE` and `SET` regardless of type,
  not only for strings: a duplicate integer, float, bool, date or other value
  is rejected with a constraint error, the same as a duplicate string. String
  values keep using the `O(log N)` property index; other types fall back to a
  label scan and a typed-value compare (a typed index is a later
  optimisation). The check reads through the read-your-own-writes overlay, so
  an intra-batch duplicate is caught too.
- The read-query timeout now cancels cooperatively inside the storage decode,
  not only at query operator boundaries. The deadline rides a task-local in
  `namidb-storage`, so the CPU-bound SST body fetch and the per-batch /
  per-row decode and merge loops probe it and abort a single long-running
  operator (for example a large scan or a big leveled SST decode) mid-flight
  with a timeout, instead of pinning a worker until the operator returns.
  Untimed reads, writes and compaction are unaffected (the probe is a no-op
  when no deadline is in scope).

## [0.13.0] - 2026-06-07: read-your-own-writes for nodes, compaction space reclamation, query timeout and row cap

### Added

- Unique constraint enforcement on `SET`. A property declared unique is now
  enforced when an existing node's value changes through `SET`, not only on
  `CREATE`: a `SET` that would collide with another node's value for that
  property is rejected with a constraint-validation error, while rewriting a
  node's own value (or a no-op write) is allowed. The check reads through the
  read-your-own-writes overlay, so a value staged earlier in the same
  uncommitted batch is considered too.
- Read query timeout (`NAMIDB_QUERY_TIMEOUT` / `--query-timeout`, default
  `30s`, `0s` disables). A single HTTP or Bolt read, including a read
  inside an open transaction, is bounded by a wall-clock deadline checked
  at operator boundaries and inside the scan and expand loops; a query
  that runs past it aborts with a timeout error instead of pinning a
  worker. Writes are bounded by the transaction lifecycle, not by this.
- Read query row cap (`NAMIDB_QUERY_ROW_CAP` / `--query-row-cap`, default
  `0` = unlimited). Bounds the rows any single read-query operator may
  materialise; a query whose operator output would exceed the cap aborts
  with a row-cap error. The multiplicative cross product is rejected
  before it builds, and a runaway expansion fails fast mid-loop, so a
  pathological query cannot blow up memory first.
- Reactive compaction trigger and soft write stall (RFC-027 P5).
  `NAMIDB_COMPACTION_L0_TRIGGER` (default `8`) compacts a bucket as soon
  as a flush leaves it with that many L0 SSTs, instead of waiting for the
  periodic compaction tick, so read amplification stays bounded under
  sustained writes. `NAMIDB_WRITE_STALL_L0` (default `0` = off) with
  `NAMIDB_WRITE_STALL_DELAY` (default `50ms`) applies backpressure to a
  committed write when L0 climbs past the threshold, so the writer cannot
  outrun compaction without bound.

### Changed

- Compaction reclaims tombstones and superseded versions (RFC-027 P3).
  Each compaction is now full-bucket: it merges a bucket's existing L1
  with its new L0s into a single L1, so the result is the bucket's only
  SST at the new version and a key whose newest version is a tombstone (or
  a fully-deleted node/edge) is dropped entirely instead of carried
  forever. A reader pinned at an older version still observes the delete
  through the retained source bodies. This bounds on-disk size for
  delete- and update-heavy workloads; the cost is a full-bucket rewrite
  (write amplification), which leveled compaction will later bound.
- Orphan sweep is now reference-counted and snapshot-horizon aware
  (RFC-027), and enabled by default. It keeps every object referenced by
  any manifest version from the retention horizon (the oldest version a
  live reader is pinned to) up to current, then deletes the rest, so it
  reclaims compaction inputs and failed-commit orphans without a
  wall-clock guess and can never delete a body a live reader still needs.
  `min_age` stays as a small secondary guard for the body-PUT-then-CAS
  race; `NAMIDB_SWEEP_DELETE=false` keeps a dry-run available.

### Fixed

- Read-your-own-writes within a statement and an open transaction
  (RFC-026, node overlay). A read sub-plan that runs after a write in the
  same statement or transaction now sees the staged rows, so `CREATE` then
  `MATCH`, `MERGE` after `CREATE`, and duplicate detection inside one
  uncommitted batch all return the right result instead of reading the
  pre-call committed snapshot. Reads outside a write context are
  unchanged. Staged edges are not yet visible to traversals; that is a
  follow-up.

### Breaking

- The orphan sweep deletes by default (`NAMIDB_SWEEP_DELETE` now defaults
  to `true`); the retention horizon makes that safe. Set it to `false` to
  keep the previous dry-run behaviour. The `namidb_storage::sweep_orphans`
  function gained a `retention_horizon` parameter.

---

## [0.12.0] - 2026-06-05: multi-label nodes, secondary indexes, per-label stats, pluggable Bolt auth, and a hardening pass

This release reconciles two lines that forked at 0.11.0 and advanced in
parallel: the published 0.11.x tags (pluggable Bolt auth, the logoff hook,
variable-length path bindings) and main (multi-label nodes, the secondary
equality index, per-label statistics). They are unified here, and releases
are cut from `main` from now on. The intervening 0.11.0, 0.11.1 and 0.11.2
tags shipped without changelog entries; their changes are folded below.

### Added

- **Multi-label nodes, end-to-end.** A node carries a set of labels rather
  than one. New `LabelId`/`LabelDictionary` in the core, an id-primary
  storage core that keeps the label set per node, Cypher that matches on any
  subset of labels, intersection-aware cardinality for multi-label `MATCH`,
  and Python bindings that read and write the label set.
- **Secondary equality index for non-unique properties.** Indexed properties
  that are not declared unique now get a value to node-set index (storage
  half), and the planner uses it for equality predicates instead of scanning.
- **Per-label property statistics (RFC-025, Phase 1).** Statistics are kept
  per `(label, property)` so selectivity estimation no longer blends
  unrelated labels.
- **Pluggable Bolt authenticator.** Embedders can supply a custom
  `Authenticator` instead of the built-in open/token schemes, plus a
  `Backend::logoff` hook so they can drop per-connection identity on `LOGOFF`.
- **Variable-length path bindings.** `MATCH p = (a)-[*1..2]->(b) RETURN p`
  now binds the whole path to `p`.
- **Real Bolt transactions.** `BEGIN`/`COMMIT`/`ROLLBACK` run as genuine
  multi-statement transactions over the single-writer session.
- **Background compaction scheduler.** A server task runs L0->L1 compaction
  and orphan sweep on a tick.
- **GUI client support.** G.V()/gdotv support (Neo4j connection type, write
  counters, elementId point lookup) and Memgraph schema-introspection
  procedures for GUI clients.
- **Query surface.** `timestamp()` (epoch milliseconds), standard string,
  math and list scalar builtins, `SKIP`/`LIMIT $parameter` resolution at
  execution time, and synthesised bindings for anonymous elements in a
  bound path.
- **Unique constraint enforcement on CREATE.** A property declared unique is
  now enforced on write: creating a node whose unique string property
  duplicates an existing value is rejected (over Bolt as
  `Neo.ClientError.Schema.ConstraintValidationFailed`) instead of silently
  upserting. `MERGE`'s create branch inherits the check.

### Fixed

- **Read-after-write through the property index.** `commit_batch` now resets
  the cross-snapshot property index, the same way `flush` and `attach_ssts`
  already did. Before this, a node committed without a flush could be
  invisible to `lookup_node_by_property` once that `(label, property)` pair
  had been warmed, returning stale or missing rows. Covered by a regression
  test.
- **Failed writes no longer leak into the next commit.** A write statement
  that errored after staging some mutations left them in the shared writer's
  pending batch, where the next write's commit sealed them. The pending batch
  is now discarded on a staged-execution error and always on ROLLBACK.
- **Crash durability on the local backend.** Writes through the local
  filesystem backend now fsync the file and its parent directory (and the
  multipart path on completion), so a committed write survives an OS crash or
  power loss. Previously the backend relied on `LocalFileSystem`'s tmp+rename
  with no fsync, so self-hosted (non-S3) deployments were not crash-safe.
- Python bindings adapted to the `NodeView` label set.

### Security

- **Bolt RESET no longer bypasses authentication.** A client could complete
  the handshake and then send `RESET` to reach the READY state without
  `HELLO`/`LOGON`, running queries unauthenticated even with a token
  configured. RESET now only recovers an already-authenticated session.
- **Parser recursion is bounded.** Deeply nested input (thousands of nested
  parens, lists or maps) could overflow the stack and abort the whole
  process. Expression nesting past a fixed depth is now rejected with a parse
  error, which also bounds the expression evaluator.

---

## [0.10.0] - 2026-05-31: Live incremental sync (--watch, frontmatter links and aliases, nested tags)

### Added

- **Incremental vault sync.** `sync_vault`/`sync_graph` parse the vault, read
  the prior `content_hash` state through a column projection, and re-index only
  what changed. Unchanged notes are not re-written and their bodies are never
  loaded; edges and tags are reconciled exactly as a prune-load. The contract is
  asserted directly: after a sync the graph is byte-identical to a fresh
  prune-load of the same disk state, across add/modify/delete/unchanged with
  link, embed and tag changes, with placeholders on and off. `VaultSyncOutcome`
  reports the change counts.
- **Live `--watch` in the CLI and MCP server.** `namidb load-vault --watch
  <dir>` does an initial mirrored sync, then watches the vault (debounced 400ms)
  and re-syncs on every change until Ctrl-C, so the graph stays a live index.
  The MCP server gains `--watch` (requires `--vault`): a background task
  re-syncs incrementally on each change and republishes the snapshot, so agent
  reads keep flowing while the graph updates under them. A missed or coalesced
  filesystem event never desyncs the graph, because each sync re-walks and
  re-hashes the vault rather than trusting the event.
- **Nested tags as a `:SUBTAG_OF` hierarchy.** A nested tag like `#area/db` now
  materializes its ancestor `:Tag` nodes (`area`) and a child-to-parent
  `:SUBTAG_OF` edge per level, so the tag tree is a real sub-graph an agent can
  traverse. The note stays `:TAGGED` to the leaf it wrote. Prune and the
  incremental sync reconcile `:SUBTAG_OF` like the other edge types. The load
  outcome gains `subtag_edges` and `subtag_edges_pruned` (surfaced in the CLI
  and Python).
- **MCP tag-tree queries.** `notes_by_tag` now returns notes carrying the tag or
  any tag nested under it (`area` also returns notes tagged `area/db`), matched
  by name prefix. A new `subtags` tool lists a tag's immediate children via the
  `:SUBTAG_OF` edges, so an agent can walk the tag tree. The `cypher` tool
  description and the tool list note `:SUBTAG_OF`.
- **Frontmatter wikilinks as `LINKS_TO` edges.** A frontmatter property whose
  value is wholly a `[[Note]]` wikilink (or a list of them, for example `up:
  "[[Parent]]"`) now produces a `LINKS_TO` edge alongside body links, the way
  Obsidian links frontmatter properties. A value that merely contains `[[...]]`
  inside prose or a code snippet does not grow a spurious edge, and the `tags`
  property is never scanned.
- **Frontmatter `aliases` resolve links.** A note's `aliases` list now registers
  alternate names, so `[[U-R]]` anywhere resolves to the note aliased "U-R"
  instead of dangling. A real note key always wins over an alias, and the first
  note in path order wins an alias clash. Resolution covers links and embeds.
  The load outcome gains `aliases_registered` (surfaced in the CLI and Python).

### Changed

- **Latin diacritics folded in note-name resolution.** Note-name matching now
  folds the Latin-1 accented letters to their base (`á` to `a`, `ñ` to `n`, `ü`
  to `u`, and so on) before lowercasing, so `[[Matías]]` resolves to
  `matias.md` and accented and unaccented spellings collapse to one note, which
  is what a Spanish or Western European vault needs. ASCII names are unaffected.
- **MCP reads serve from a published snapshot.** Read queries no longer take the
  writer lock for the whole `execute()`; the server holds an
  `Arc<SnapshotCell>`, publishes the committed state after each commit, and
  serves reads from that snapshot without the lock. A vault load or sync no
  longer blocks every agent read for its duration. No behavior change for reads.

### Fixed

- **Duplicate-key frontmatter no longer drops the whole note.** A doubled
  top-level key (for example two `tags:`) made the YAML parser reject the entire
  document, silently dropping the note's title, role and everything else.
  Recovery is now scoped to exactly that error: regroup by top-level key, keep
  the last value (the way Obsidian resolves duplicates), and re-parse once. Any
  other malformed YAML still yields no properties, and a note that already
  parsed is never affected.
- **Non-string frontmatter `title` is kept as a string** instead of being
  coerced or dropped.
- **Engine-reserved frontmatter keys are dropped on ingest**, so a vault cannot
  overwrite the engine's own node properties.
- **Engine-owned frontmatter keys are not scanned for links**, so the body
  property the engine adds is never double-scanned for wikilinks.
- **The `placeholders` flag is exposed on the MCP loader** to match the CLI and
  Python loaders, and placeholder stubs are kept out of the note-listing tools.

### Breaking

- **Notes with accented names get a new `NodeId`.** Because a note's id derives
  from its normalized (now diacritics-folded) key, a vault that was indexed
  before this release must be reloaded or synced to rebuild the index. ASCII-only
  vaults are unaffected.

---

## [0.9.0] - 2026-05-30: Obsidian fidelity (markdown links, tags, embeds, placeholders)

### Added

- **Markdown links as graph edges.** Standard markdown links `[text](note.md)`
  to a local `.md`/`.markdown` file now produce a `LINKS_TO` edge alongside
  `[[wikilinks]]`, resolved by basename (percent-decoded). External URLs,
  mail/other schemes, anchors and non-markdown files are ignored, and a
  destination that does not reduce to a clean note name is skipped rather than
  creating a dangling edge. Docs-style vaults (and the repo's own `MEMORY.md`
  index, which uses `[Title](file.md)`) become fully connected.
- **Inline `#tags` collected into the `tags` property.** Inline tags in a
  note body (excluding code, headings and URLs; nested `#area/topic` kept;
  `#123` is not a tag) are merged with any frontmatter `tags` into one
  deduplicated `tags` list. A frontmatter `tags` value that is not a string or
  list is left untouched, and non-string list items are preserved.
- **Tags as graph nodes.** Each distinct tag becomes a shared `:Tag` node (one
  per name, matched case-sensitively), linked from a note by a `:TAGGED` edge,
  so tag traversals run on the graph: `MATCH (n:Note)-[:TAGGED]->(:Tag
  {name:$t})` for "notes tagged X", or `(:Note)-[:TAGGED]->(:Tag)<-[:TAGGED]-(o)`
  for "notes that share a tag". Prune reconciles stale tag nodes and edges too.
  Exposed via the load outcome (`tags_loaded`, `tag_links`, `tags_pruned`,
  `tag_links_pruned`) in the CLI and Python client.
- **MCP tag tools.** The local MCP server gains `list_tags`, `notes_by_tag`
  (accepts the tag with or without a leading `#`) and `tags_of`, so an agent
  can traverse the tag graph without writing Cypher. The `cypher` tool's
  description now names the `:Note`/`:Tag` and `:LINKS_TO`/`:TAGGED` schema.
- **Embeds as a distinct edge type.** An embed `![[note]]` now produces an
  `EMBEDS` edge instead of `LINKS_TO`, so "what does this note embed" is its
  own relation. Reference traversals span both: the MCP `backlinks`, `neighbors`
  and `orphans` tools now match `[:LINKS_TO|:EMBEDS]`, so embeds still count as
  references (an embedder is a backlink, an embed-only note is not an orphan).
  The load outcome gains `embeds_resolved`, `embeds_dangling` and
  `embeds_pruned`, surfaced in the CLI and Python client.
- **Placeholder nodes for unresolved references (opt-in).** With
  `--placeholders` (CLI) / `placeholders=True` (Python) /
  `LoadOptions::placeholders`, a link or embed whose target has no real note
  gets a stub `:Note` (`placeholder: true`, no `path`/`body`) and a real edge,
  so unresolved references show in the graph like Obsidian. The stub's id is
  the one the real note would have, so creating that note later upserts over
  the stub. Prune keeps stubs that are still referenced and tombstones the
  rest. The load outcome gains `placeholders_created`. Default off, so existing
  behavior (count dangling, no node) is unchanged.

### Changed

### Fixed

### Breaking

---

## [0.8.0] - 2026-05-30: vault prune, name resolution, and prebuilt binaries

### Added

- **`prune` for vault loads.** Re-loading a vault can now mirror it instead of
  merging: with prune enabled the loader tombstones notes and links the vault
  no longer contains, so the graph stays a faithful, rebuildable index rather
  than accumulating stale nodes and edges. Exposed as `LoadOptions::prune`, the
  CLI `--prune` flag, and the Python `Client.load_vault(prune=...)` argument;
  the local MCP server mirrors on load. The default load stays additive.
- **Resolve notes by name in the MCP server.** The vault loader stores a
  normalized `key` property on each note, and the `backlinks`, `neighbors` and
  `get_note` tools now resolve their argument by that key as well as by exact
  title or path. An agent can address a note as `User Role`, `user-role` or
  `user_role` regardless of the file stem's casing or separators.
- **Prebuilt `namidb` and `namidb-mcp` binaries.** A `release-binaries`
  workflow builds standalone binaries for Linux (x86_64, aarch64), macOS
  (arm64) and Windows (x86_64) on every `v*` tag and attaches them to the
  GitHub Release, so the CLI and MCP server run without a Rust toolchain.
- **Offline SST builder and `attach_ssts`.** Build SST files offline (outside a
  live `WriterSession`) and attach them to a namespace's manifest via
  `attach_ssts` (RFC-023 tasks 4/5).

### Changed

### Fixed

### Breaking

---

## [0.7.0] - 2026-05-30: markdown vault ingest + local MCP server

### Added

- **Markdown vault ingest (`namidb-markdown`).** Load an Obsidian-style
  vault of `.md` files into a graph: each note becomes a `Note` node,
  each `[[wikilink]]` a `LINKS_TO` edge, and YAML frontmatter becomes
  node properties. The raw note body is kept as a `body` property, so the
  files stay the source of truth and the graph is a derived, rebuildable
  index. Wikilinks resolve by normalized basename (kebab, snake, and
  spaces collapse to one key), links inside fenced or inline code are
  excluded, and node ids are derived with BLAKE3 so re-ingesting a vault
  is idempotent.
- **`namidb load-vault` (CLI).** Load a vault into any namespace, with
  `--store`, `--namespace`, `--label`, and `--edge-type`.
- **`Client.load_vault` (Python).** Load a vault from the Python client;
  it commits the load and returns a dict of counts.
- **Local MCP server (`namidb-mcp`).** A Model Context Protocol server
  (JSON-RPC 2.0 over stdio) that exposes a namespace to an agent as
  read-only graph tools: `list_notes`, `get_note`, `backlinks`,
  `neighbors`, `orphans`, `search`, and a read-only `cypher`. Point it at
  a loaded namespace or pass `--vault` to load one on startup.

### Changed

### Fixed

### Breaking

---

## [0.6.0] - 2026-05-28: edge-type-count pushdown + orphan-segment durability

### Added

- **Edge-type-count pushdown.** A global `count(*)` / `count(r)` over a
  directed, single-hop, unfiltered typed expand
  (`MATCH ()-[r:T]->() RETURN count(r)`) is now answered straight from the
  edge index via a new `EdgeTypeCount` operator, skipping the `NodeScan` +
  `Expand` over every node. The rewrite is conservative: a labelled or
  predicated source, a target label, an undirected, variable-length,
  optional, or `shortestPath` expand, an untyped edge, `GROUP BY`, or a
  count over anything but the relationship binding all fall back to the
  ordinary plan. `EXPLAIN` renders the operator.
- **`Snapshot::count_edge_type`.** Counts live edges of a type by merging
  the memtable and forward SSTs (last-writer-wins, tombstones pruned)
  without decoding edge property streams.

### Changed

- **The server caches the optimizer `StatsCatalog` per manifest version**
  instead of rebuilding it on every read query. Every commit bumps the
  version, so a version match is enough to keep the cache valid.

### Fixed

- **Intra-session orphan WAL recovery.** When a prior commit left a WAL
  segment durable but failed before the manifest commit, an in-session
  retry of `commit_batch` no longer wedges on a repeated `Precondition`.
  It re-picks a fresh seq and retries once, recovering when the manifest
  body slot is still free and otherwise terminating with a clean
  `ManifestCommitCas` that poisons the session for a drop-and-reopen.
- **`claim_writer` no longer hangs on an orphan manifest body.** A body
  written at `version + 1` whose pointer CAS failed transiently used to
  spin `claim_writer` forever. It now bounds the stall and returns the new
  `OrphanManifestBody` error.

### Breaking

- None.

---

## [0.5.1] - 2026-05-27: Value::Bytes JSON round-trip

### Fixed

- **`Value::Bytes` round-trips through `__overflow_json` again.** The
  serialiser wrote bytes as an untagged JSON array (`[0, 1, 2]`); the
  deserialiser's `visit_seq` could not tell that apart from a
  `Vec<f32>` vector and silently turned the blob into a float vector
  on the way back. The smoke test `test_property_types_roundtrip`
  caught the regression at release time. Fixed by tagging bytes as
  `{"$bytes": [0, 1, 2]}` (matching the `$date` / `$datetime` /
  `$list` / `$map` shapes already in this module). Old SST bodies
  that still encode bytes untagged keep decoding as `Vec<f32>` —
  forward compatible, no backfill required.

### Breaking

- (pre-1.0 semver-relax) Newly-written `Value::Bytes` use the tagged
  JSON wire shape. Downstream services that parsed the bytes-as-array
  shape directly must accept the tagged form going forward. SST
  bodies written before 0.5.1 keep working through the legacy
  untagged path.

---

## [0.5.0] - 2026-05-26: cloud-readiness sweep

### Added

- **`profile_query_tree` with per-operator runtime stats.** PROFILE
  now reports `rows_returned` and `elapsed_us` on every operator in
  the returned `ExplainNode`, not only the root. Plumbed through a
  `ProfileCollector` scoped on `tokio::task_local!` so a plain
  `execute` (no scope) keeps its baseline cost. Times are inclusive
  (parent includes children). Per-op `attribute_profiles` walks the
  plan and explain trees in lockstep, keying by stable `LogicalPlan`
  pointer.
- **`profile.rs` module** exposing `ProfileCollector`,
  `profile_query_tree`, `ProfileError`, plus `RuntimeStats` on
  `ExplainNode` (`Option<RuntimeStats>` field, `#[serde(skip)]` when
  absent so existing EXPLAIN JSON payloads stay byte-compatible).
- **Structured `ExplainNode` tree** alongside the existing string
  renderer (`explain_tree`, `explain_tree_verbose`,
  `explain_query_tree*`). The cloud worker / CLI consume the
  `Serialize` shape directly without depending on `serde_json` from
  this crate.
- **`pagination.rs`: offset cursors (`v1`).** `Cursor`, `CursorError`,
  `paginate_plan`, `next_cursor`. Wire shape `v1:<decimal-skip>`.
  Wraps the plan in a `TopN { skip, limit }` and is the
  zero-assumptions default the dashboard's paginated tables hit.
- **`pagination.rs`: keyset cursors (`v2`).** `CursorKeyset` with
  `encode` / `decode`, `paginate_plan_keyset`, `next_cursor_keyset`.
  Rewrites the plan into `WHERE alias._id > cursor.last_id ORDER BY
  alias._id ASC LIMIT page_size` so deep pages stay flat in cost.
  Plan-hash mismatch must reject the request — documented as caller
  contract.
- **`plan_cache.rs`: plan-cache helpers.** `query_text_hash` produces
  a stable xxh3-64 fingerprint of a Cypher query with whitespace
  normalised. `parse_lower_optimize(text, catalog)` is the one-shot
  entry point the cache wraps. Cache key layout the caller is
  expected to wire up: `format!("{ENGINE_VERSION}:{hash}")`.
- **`LogicalPlan` + AST: `Serialize` / `Deserialize` derives.**
  Every node (LogicalPlan, AggregateExpr, CreateElement, SetOp,
  RemoveOp, ShortestMode, OrderKey, Expression, Literal, MapLiteral,
  PatternProperties, NodePattern, RelationshipPattern, …) plus
  `SourceSpan` and storage `ScanPredicate` derive serde. Cross-process
  plan caches (Redis, R2, Supabase) can round-trip a cached plan
  byte-for-byte.
- **`Snapshot::observed_edge_endpoints`.** For declared edge types
  the endpoints come straight from `EdgeTypeDef`. For undeclared
  types we sample one upserted edge per type and resolve its
  endpoint labels via the memtable's `NodeId → label` map with a
  `lookup_node` fallback for SST-resident endpoints. Carries an
  `inferred` flag.
- **`Snapshot::observed_property_types_for_label`** + new
  `PropertyColumnStats::observed_data_type`. Merges the declared
  `LabelDef` with SST `PropertyColumnStats` so the schema response
  reports property types even when the namespace skipped
  `SchemaBuilder`.
- **`Value::List(Vec<Value>)` and `Value::Map(BTreeMap<String, Value>)`**
  in `namidb-core`. JSON-tagged as `{"$list": [...]}` and `{"$map":
  {...}}` so the typing survives a `__overflow_json` round-trip and
  bare JSON arrays keep decoding as `Vec<f32>`. The executor accepts
  list and map runtime values; declared columns stay scalar-only
  (separate RFC).
- **`CREATE (n:L $params)`: parameter-as-map property spread.** New
  `PatternProperties` enum on `NodePattern` / `RelationshipPattern`
  (`Literal` | `Parameter`). `CreateElement` grows a
  `properties_spread: Option<Expression>` the executor merges into
  the new node / edge at runtime. Explicit literal entries still
  win on key collisions. MATCH / MERGE patterns accept the syntax
  too but lower rejects them today with a clear pointer to the
  WHERE alternative.
- **`expect_in(token, ctx)` helper in the parser** + contextual
  `help:` line on six closing-token sites (node pattern,
  relationship pattern, map literal, function call arguments, list
  literal, `CASE` expression). `E001` payloads now say "while parsing
  node pattern" instead of the bare token name.
- **`Cursor`'s namespace got namesake structured `ExplainNode`
  variants** (`explain_query_raw_tree`, `explain_query_raw_tree_verbose`)
  so callers can render the pre-optimise plan in the same shape as
  the optimised one.
- **`MemtableSnapshotFile` cold-start fast path** +
  `WriterSession::write_memtable_snapshot_now()` and the
  `NAMIDB_MEMTABLE_SNAPSHOT_EVERY` env var. The writer auto-writes
  the bincode snapshot every N commits when the env var is set; a
  cold-starting writer always tries the snapshot path before WAL
  replay. Best-effort: failed snapshot writes log and continue.

### Changed

- **`commit_batch` pipelines the WAL append with the manifest body
  PUT.** `ManifestStore::commit` split into `put_body` +
  `cas_pointer`; `WriterSession::commit_batch` runs the WAL append
  and the manifest body PUT under `tokio::join!`, then `cas_pointer`
  once both are durable. Critical path drops from three round-trips
  to two (`max(WAL, body) + CAS`).
- **`scan_node_for_id` consults `observed_labels`** instead of the
  declared label map only. The typeless Expand path no longer
  silently drops every neighbour for namespaces that skipped
  `SchemaBuilder`.
- **MERGE `find_merge_matches` accepts back-references on both sides.**
  `MATCH (a), (b) MERGE (a)-[r:KNOWS]->(b)` now succeeds instead of
  erroring with "MERGE head `a` not found"; the rel binding (`r`) is
  populated on the resulting row too. The matcher classifies each
  pattern position as `Fresh` (scan + filter) vs `BackReference`
  (constrain by existing NodeId) and chooses accordingly.

### Fixed

- **`MATCH ()-[r:T]->()` and `MATCH (a)-[r]->(b)` return their edges.**
  `scan_node_for_id` walked the declared label map and dropped every
  neighbour when the namespace had no `SchemaBuilder`, returning 0
  rows. `observed_labels` covers the same surface as
  `resolve_edge_types` already does on the edge-type side.
- **MERGE pattern accepts back-referenced sources / tails.** See the
  *Changed* entry above; tracked as the same bug from two angles.
- **`CREATE (n:L $params)` works.** The parser accepted only literal
  `{...}` maps; the lowerer rejected anything else. New
  `PatternProperties` enum + `properties_spread` field through the
  pipeline.
- **Parse errors name the production.** "expected `)`, found `RETURN`"
  now ships a `help: while parsing node pattern` line; same for
  relationship pattern, map literal, function call arguments, list
  literal, and `CASE`.
- **Schema response carries edge endpoints / property types.** The
  cloud worker can answer `/schema` without falling back to a
  client-side sample. (Engine side; cloud handler picks this up
  separately.)
- **`Value::List` / `Value::Map` storable.** "only scalars are
  storable in v0" stops being a wall for tag-style lists and
  metadata maps.
- **`__overflow_json` round-trips list + map values.** The serde
  visitor learned `$list` / `$map` tags so a stored value comes back
  as the same `Value` variant it went in as.

### Breaking

- (pre-1.0 semver-relax) `Value` and `LogicalPlan` are wider:
  exhaustive matches downstream need new arms for the new variants
  (`Value::List`, `Value::Map`, `LogicalPlan::Merge`'s
  `properties_spread` field on `CreateElement::Node/Rel`).
- `NodePattern.properties` and `RelationshipPattern.properties`
  changed from `Option<MapLiteral>` to `Option<PatternProperties>`.
  External AST consumers must add the new enum arms.

### Earlier in this release window (previously in `[Unreleased]`)

The items below landed between 0.4.1 and the 0.5.0 tag and were
already in `main` ahead of this session; they ride along in 0.5.0.

#### Added

- **Worst-case optimal join via leapfrog triejoin (RFC-024).** Cyclic
  Cypher patterns that used to expand as a chain of binary `HashJoin`
  / `Expand` operators now fold into a single `LogicalPlan::
  MultiwayJoin` that runs Veldhuizen 2014 leapfrog over the sorted
  partner lists `Snapshot::sorted_partners` produces. The new path
  is opt-in via `NAMIDB_WCOJ=1` (and requires `NAMIDB_FACTORIZE=1`);
  when off, the planner stays on the existing binary chain so
  behaviour is unchanged for production. The detection pass at
  `optimize::multiway_join` walks the plan top-down, harvests a
  contiguous `Expand` chain rooted at a labelled `NodeScan`, runs
  union-find to spot a cycle, and emits the `MultiwayJoin`; chains
  that don't satisfy the v0 preconditions (variable-length,
  `rel_alias` set, undirected edges, missing target label, mid-chain
  `Filter` with user predicates) silently fall back to the binary
  plan. The executor binds variables in the heuristic ordering
  produced by `variable_ordering` (head NodeScan first, rest by
  constraint-graph degree), leapfrog-intersects the per-constraint
  partner lists at each level, and at the leaf scales the per-tuple
  WCOJ set to the per-path multiset binary emits via
  `count_edge_multiplicity` so `RETURN a, b, c` (no `DISTINCT`) gets
  the same row count from both paths.
- **Relationship type alternation `[:A|:B|...]` (RFC-024 §Q1).** The
  lowering at `lower.rs:877` no longer rejects alternation;
  `LogicalPlan::Expand.edge_type` and
  `EdgeConstraint.edge_types` now carry a non-empty
  `Vec<String>` of accepted types. The non-cyclic executor unions
  partner lists across the listed types through the existing
  per-type iteration in `neighbours_of_any`; the cyclic executor
  uses a new `MergeSortedUnion` primitive to fold per-type lists
  into one ascending stream before the outer leapfrog intersection.
  Singleton `[:KNOWS]` keeps working bit-identically;
  `[:KNOWS|:LIKES|:FOLLOWS]` now matches across all listed types.
  An exhaustive sweep
  (`exec_alternation::multiway_join_alternation_per_path_count_matches
  _binary_in_all_cases`) covers every single-type / mixed /
  all-both pair combination on a triangle and asserts WCOJ and
  binary row counts agree exactly.
- **AGM-tight cost model for `MultiwayJoin` (RFC-024 §Cost model).**
  `cost::cardinality::agm_bound_rows` returns the Atserias-Grohe-Marx
  upper bound for the cyclic match's output. For the shapes the v0
  detection pass actually produces (triangle, k-clique, k-cycle,
  triangle-with-dangling-edge, K_{m,n}) the greedy
  `w_e = 1 / min(deg(from), deg(to))` is the LP optimum exactly;
  for irregular shapes it remains a guaranteed upper bound. Per-edge
  cardinality sums catalog `edge_count` across the alternation set,
  and the result is clipped from above by the cartesian product of
  per-variable label counts so tiny graphs don't get
  astronomically pessimistic estimates. 9 closed-form unit tests
  in `cost::cardinality::tests` (triangle, K_4, 4-cycle, alternation
  sum, dangling-edge, cartesian clip, no-stats fallback, two-var
  single-edge, regression vs the prior naïve formula).
- **`exec::leapfrog::MergeSortedUnion`** — k-way ascending dedup
  union via min-heap, the companion to `LeapfrogIntersect`. 11 unit
  tests cover passthrough, disjoint interleave, dedup, empty
  inputs, zero iterators, identical lists, dense overlap, the
  alternation-in-cycle composition, five-iterator rotating minima,
  and `collect()` vs iterative drain parity.
- **`Snapshot::sorted_partners`** in `namidb-storage`. Returns the
  partner `NodeId`s for `(edge_type, key, direction)` sorted
  ascending, merging the CSR adjacency cache (or SST fallback)
  with the memtable overlay last-LSN-wins. Drops tombstones at the
  same key. This is the storage primitive WCOJ leapfrogs over.
- **`shortestPath` and `allShortestPaths` (RFC-023).** The parser
  accepts the wrapping function form
  (`MATCH p = shortestPath((a)-[*..N]-(b))`), the lower validates
  the v0 rules (path binding required, single hop, finite upper
  bound, both endpoints in scope), and the executor terminates the
  BFS in `execute_expand` at the hop where the back-reference target
  first appears. `shortestPath` emits one row per (source, target)
  pair; `allShortestPaths` emits every distinct path of the minimum
  length and stops the BFS at that hop. The variable-length parser
  also accepts the `*..M` form (min defaults to 1) so `-[:KNOWS*..15]-`
  matches the Neo4j surface. `length(p)` now answers correctly on
  `RuntimeValue::Path` (number of hops). Closes the LDBC SNB
  Interactive IC13 and IC14 parser gap: 15/15 fixtures round-trip.
  Design in [RFC-023](docs/rfc/023-shortest-path.md). 5 new
  end-to-end tests in
  `crates/namidb-query/tests/exec_shortest_path.rs`.
- **Concurrent reads without the writer mutex (RFC-021).** Reads no
  longer take `state.writer.lock()`. A new `OwnedSnapshot` carries an
  `Arc<MemtableSnapshot>` plus the manifest, object store, and the
  cross-snapshot caches; multiple readers share it through a
  `SnapshotCell` (`std::sync::Mutex<Arc<OwnedSnapshot>>`). Writes
  refresh the cell after each successful `commit_batch` / `flush`,
  so subsequent reads see the latest durable state. Snapshot
  isolation, the single-writer-per-namespace invariant from RFC-001,
  and the Bolt bookmark format all stay intact. Integration test
  `crates/namidb-server/tests/concurrent_reads.rs` measures a ~7x
  fan-out at 8 readers on a 4-core box (~1x before this change).
  Design in [RFC-021](docs/rfc/021-concurrent-reads.md).
- **`MemtableSnapshot`** in `namidb-storage`: a read-only,
  point-in-time view of a `Memtable` with the same iter / get /
  iter_label / iter_edge_type surface. Snapshots own their memtable
  view via `Arc` instead of borrowing from the writer.
- **`OwnedSnapshot`, `SnapshotCell`, `WriterSession::owned_snapshot`**
  in `namidb-storage::read`. The cell lives in
  `namidb_server::AppState` so HTTP and Bolt share one published
  snapshot per process.
- **`Value::Date(i32)` and `Value::DateTime(i64)`** in `namidb-core`,
  with custom serde that tags them as `{"$date": <days>}` and
  `{"$datetime": <us>}` on JSON so the typing survives a round-trip
  through `__overflow_json` (undeclared properties). Declared
  columns of type `Date32` and `TimestampMicrosUtc` now decode to
  these variants instead of the previous lossy `Value::I64`, and
  the executor's `runtime_to_core` + `node_runtime_props_to_core`
  pass them through. The flush-side `PropertyBuilder` learns the
  two new match arms. Closes the limit found while smoke-testing
  Bolt: `datetime()` parameters from a Neo4j driver now persist and
  read back as `neo4j.time.DateTime` / `neo4j.time.Date` instead of
  raw integers.
- **Bolt protocol listener** in `namidb-server`. Opt-in via
  `--bolt-listen 0.0.0.0:7687` (or `NAMIDB_BOLT_LISTEN`). Speaks Bolt
  4.4 / 5.0 / 5.4 so the official Neo4j drivers (Python, Java,
  JavaScript, .NET, Go, Rust) connect unmodified through
  `bolt://host:7687`. The HTTP and Bolt listeners share one
  `WriterSession` per process and the same `--auth-token`. Design in
  [RFC-022](docs/rfc/022-bolt-protocol.md); see
  `crates/namidb-bolt` for the codec, handshake and state machine
  and `crates/namidb-server/src/bolt.rs` for the wiring.
- **`namidb-bolt` crate.** PackStream encoder/decoder, chunked
  framing, handshake (`0x6060B017` magic + four 4-byte version
  offers, with the `range` form supported), full request /
  response message vocabulary (HELLO / LOGON / LOGOFF / RUN / PULL /
  DISCARD / BEGIN / COMMIT / ROLLBACK / RESET / ROUTE / TELEMETRY /
  GOODBYE), a `Session` driver around a `Backend` trait, and a
  total `RuntimeValue` ↔ Bolt `Value` mapping including Node /
  Relationship / UnboundRelationship / Path / Date / LocalDateTime.
  Covered by 43 unit tests (including proptest round-trips) plus a
  two-test integration suite in
  `crates/namidb-server/tests/bolt_integration.rs` that drives a
  real `namidb-server` instance through the Bolt 5.4 handshake,
  authenticates, and round-trips CREATE / MATCH.
- **`tests/bolt_neo4j_driver_smoke.py`** — manual smoke script that
  connects the official `neo4j` PyPI driver to a running
  `namidb-server` and verifies a CREATE / MATCH round-trip end to end.

#### Changed
- `namidb_server::Config` gained `bolt_listen: Option<SocketAddr>`.
  When unset the server stays HTTP-only (the previous behaviour).

#### Fixed
- **WCOJ leaf-multiplicity matches binary per-path semantics.**
  Before, `MultiwayJoin` emitted one row per `(a, b, c, ...)` tuple
  regardless of how many type combinations or parallel edges
  actually closed the cycle, because `Snapshot::sorted_partners`
  collapses partners to a set. The fix walks `out_edges` /
  `in_edges` per listed type at the leaf and multiplies the counts
  across constraints, so `RETURN a, b, c` without `DISTINCT` gets
  the same row count from the WCOJ and the binary paths even on
  alternation queries that match multiple edge types between the
  same pair of nodes.
- **`namidb-py::value_to_py` handles `Date` / `DateTime`.** The
  Python binding's value mapping kept an exhaustive match against
  the original 7 `Value` variants and stopped compiling after
  `Date(i32)` / `DateTime(i64)` landed in `namidb-core`. Mirror
  the conversion the runtime-value path already does: turn
  `Date(days)` into a `chrono::NaiveDate` and `DateTime(micros)`
  into a `chrono::DateTime<Utc>` so the caller gets a real
  `datetime.date` / `datetime.datetime` from pyo3.

#### Breaking
- (none) — Bolt is opt-in. Existing `Config` construction sites need
  to add `bolt_listen: None` for source compatibility.

---

## [0.4.1] - 2026-05-19: vector() + reproducible Docker build

Small follow-up to 0.4.0 driven by an end-to-end run against the
published Docker image: one packaging fix that was blocking a clean
`docker build`, and one Cypher surface that was blocking the only
test in the E2E battery that did not pass on 0.4.0 (vector
properties).

### Added
- **`vector()` Cypher builtin.** Lifts a numeric list literal or
  parameter into a first-class `Vector(Vec<f32>)`, the only shape that
  round-trips through `runtime_to_core` into `CoreValue::Vec` and the
  Parquet column writer (`crates/namidb-query/src/exec/expr.rs`,
  `crates/namidb-query/src/exec/writer.rs`). Accepts homogeneous
  `[Integer | Float]` lists (ints are coerced to `f32`) and propagates
  `NULL`. Non-numeric or non-list arguments produce a typed
  `EvalError` that names the offending element index. Bare list
  literals (e.g. `[0.1, 0.2]`) still error with `only scalars are
  storable in v0`. The constructor is the explicit opt-in. Engine
  vector capability has existed since v0.3 but lacked a Cypher entry
  point; the missing surface was flagged by an E2E run against the
  Docker image.

### Fixed
- **Track `Cargo.lock` in the repository.** The workspace ships
  distributable binaries (`namidb-server`, `namidb-cli`); the lockfile
  is required by `crates/namidb-server/Dockerfile` (its `COPY
  Cargo.toml Cargo.lock` line) and by anyone wanting reproducible
  release builds. Previously `.gitignore` excluded `Cargo.lock`, so
  the documented `docker build` recipe failed on a fresh clone unless
  the user ran `cargo generate-lockfile` first.

---

## [0.4.0] - 2026-05-19: engine perf sweep

Performance gains over 0.3.0 (LDBC SNB SF1, M-series laptop, 30 warm
runs x 3 params; reproducible from `scripts/bench_publish/`):

- Cold IC09 SF1: 9.0 s to 170 ms (52x), from `batch_lookup_nodes` +
  decoded RecordBatch cache + persisted unique-property sidecar +
  skip intermediate target materialise in chained Expand.
- Cold IC02 SF1: 720 ms to 51 ms (17x), from the sidecar property
  index + decoded batches cache.
- Engine warm vs Kùzu: NamiDB now beats Kùzu warm on every IC02 / 07
  / 08 / 09 (3-4x on IC02 and IC08).
- Bulk-write to R2: 5.5 K to 31.9 K elem/s (laptop, 5.5x) and 51.5 K
  elem/s in-region (9x) via 5 MiB multipart upload at 8-way
  concurrency.

Workspace tests: ~700 passing across storage / query / server /
bench / control / gateway / worker / CLI crates.

### Added

- **`Snapshot::batch_lookup_nodes(label, &[NodeId])`** materialises
  many node views in one pass over the candidate SST set. Last-LSN
  merge across memtable + SSTs preserves consistency; `NodeViewCache`
  and `SstCache` populate on the way out
  (`crates/namidb-storage/src/read.rs`,
  `crates/namidb-query/src/exec/walker.rs`).
- **Persisted unique-property index sidecar.**
  `SstDescriptor.unique_property_indices` + a bincode sidecar
  alongside every Node SST. `lookup_node_by_property` resolves the
  point query with one bincode decode per candidate SST instead of
  scanning the full label. Re-emitted on L0 to L1 compaction so the
  fast path survives the merge (`crates/namidb-storage/src/flush.rs`,
  `compact.rs`, `manifest.rs`, `read.rs`,
  `crates/namidb-query/src/cost/stats.rs`).
- **`PropertyDef::unique: bool` schema flag + planner rewrite.**
  `Filter(NodeScan {label})` with an equality on a unique property is
  rewritten to `NodeByPropertyValue` for SST-level pushdown. New
  optimizer pass `crates/namidb-query/src/optimize/unique_lookup.rs`;
  schema in `crates/namidb-core/src/schema.rs`.
- **In-memory property index on the write session.** Closes the
  warm-path gap on repeated unique-property lookups before flush
  (new file `crates/namidb-storage/src/property_index.rs`,
  `ingest.rs`, `lib.rs`, `read.rs`).
- **Intra-snapshot decoded RecordBatch cache** keyed by SST path.
  `decoded_node_sst_batches: Mutex<HashMap<path, Arc<Vec<RecordBatch>>>>`
  amortises the per-call Parquet decode across N `batch_lookup_nodes`
  invocations inside a single query (`crates/namidb-storage/src/read.rs`).
- **Multipart PUT for SST bodies >= 4 MiB on flush.**
  `flush::put_object` switches to `object_store::buffered::BufWriter`
  (5 MiB parts, 8 in flight). Small bodies keep the single-PUT +
  `PutMode::Create` collision protection
  (`crates/namidb-storage/src/flush.rs`).
- **`namidb-bench load`.** Write-throughput timing for Bench D
  (`crates/namidb-bench/src/main.rs`).

### Changed

- **Chained `Expand` skips intermediate target materialise** when the
  target alias is only consumed as the next `Expand`'s source.
  `walker::PlanRouting` extended with a target-alias-references-out
  check (`crates/namidb-query/src/exec/walker.rs`,
  `crates/namidb-query/src/cost/cardinality.rs`,
  `crates/namidb-query/src/cost/selectivity.rs`,
  `crates/namidb-query/src/optimize/join_conversion.rs`,
  `crates/namidb-query/src/plan/explain.rs`).

### Fixed

- The bench loader declares `id` as a user property so the LDBC
  IC02 / 07 / 08 / 09 fixtures bind rows correctly under the v0.3.0
  `id` to `_id` semantics (`crates/namidb-bench/src/loader.rs`).

### Breaking

- (none)

---

## [0.3.0] - 2026-05-18: Cypher v0.2.1 limitation sweep

Closes the six query-engine limitations documented in the v0.2.1
README (`MATCH (n)` rejected, MERGE with relationship broken, `id`
reserved, etc.). One of them, the `id` reservation, is breaking; see
**Breaking** below.

### Fixed

- **#5** `lower::combine` now emits `CrossProduct` between two
  non-Empty plans instead of dropping the earlier one, so
  `MATCH (a:A) MATCH (b:B) CREATE (a)-[:R]->(b)` finally propagates
  both bindings to `CREATE` (`crates/namidb-query/src/plan/lower.rs`).
- **#2** `find_merge_matches` indexes the `Vec<CreateElement>` by
  alias instead of positionally, so `MERGE (a)-[r:R]->(b)` works
  against the CREATE-shaped pattern the lowerer produces
  (`crates/namidb-query/src/exec/writer.rs`).
- **#4 / #6** `execute_expand` (and its factor sibling) accept
  `edge_type=None` and fan out across every type observable through
  the snapshot, so `MATCH (a)-[r]->(b)` and `-[*1..N]->` work without
  an explicit relationship type. Backed by a new
  `Snapshot::observed_edge_types` that unions declared schema +
  memtable + persisted SSTs, needed because the declared schema is
  empty for namespaces that never went through `SchemaBuilder`
  (`crates/namidb-storage/src/read.rs`,
  `crates/namidb-query/src/exec/walker.rs`).
- **#3** `LogicalPlan::NodeScan.label` becomes `Option<String>`;
  walker resolves the set via `Snapshot::observed_labels` so
  `MATCH (n)` without a label predicate fans out across every label.
  Cardinality falls back to `catalog.total_nodes()`; `EXPLAIN`
  renders `label=*`. The id-lookup branch (`{_id: $x}`, see Breaking)
  still requires an explicit label because `NodeById` needs a
  specific column family (`crates/namidb-query/src/plan/logical.rs`,
  `crates/namidb-query/src/plan/lower.rs`,
  `crates/namidb-query/src/exec/walker.rs`, and cascade).

### Breaking

- **#1 `id` is now a user property; the internal NodeId moves to
  `_id`.** Previously `id` hijacked Cypher map literals as the
  internal NodeId sigil: a `CREATE (n:Foo {id: $uuid})` parsed
  `$uuid` as a `NodeId` and refused to persist `id` as a property.
  After this release, `id` is treated like any other property; the
  internal NodeId is addressed via `_id`. The Cypher `id(n)`
  function keeps returning the internal NodeId for callers that want
  it.

  **Migration.** Anywhere a query passes `{id: $uuid}` to refer to
  the internal NodeId, rename the key to `{_id: $uuid}`. Likewise
  `n.id` (accessor) becomes `n._id` when you want the NodeId, or
  `id(n)` for the function form. Reading `n.id` now returns the user
  property (or `Null` when absent). Failures are loud rather than
  silent: a wrong UUID lands as a plain `Filter` over a missing
  property and returns no rows rather than throwing.

  Behavioural pivots:
  - `CREATE (n:Foo {_id: $uuid, id: 'external-42'})` assigns the
    storage NodeId from `_id` and persists `id` in the property map.
  - `MATCH (n:Foo {_id: $uuid})` lowers to `NodeById`; `{id: ...}`
    falls through to `NodeScan + Filter`.
  - `n._id` and `id(n)` materialise the internal NodeId; `n.id`
    reads the user-owned property (or `Null`).

  Sites updated alongside the engine change: every LDBC fixture in
  `crates/namidb-query/tests/fixtures/`, the optimizer's
  decorrelation join-key
  (`crates/namidb-query/src/optimize/decorrelation.rs`), and the
  integration tests in `exec_writes`, `exec_match_expand`,
  `cost_smoke`, `exec_ldbc_snb`.

---

## [0.2.1] - 2026-05-18: CI fix

Tag `py-v0.2.0` built every wheel and the sdist, but the smoke-test
job (`pytest` against the installed wheel) flagged three stale
expectations and the publish step was skipped, so nothing reached
PyPI. `0.2.1` ships the same code with the test expectations brought
up to date.

### Fixed

- `crates/namidb-py/tests/test_uri.py`: three tests were asserting
  the *pre-0.2.0* contract (`file://`, `gs://`, `az://` raise
  `ValueError`). Replaced with:
  - `test_file_uri_round_trip`: full CREATE / MATCH against a
    temp-dir-backed namespace, exercising the new
    `LocalFileObjectStore` end-to-end from Python.
  - `test_gs_uri_missing_namespace_raises`,
    `test_az_uri_missing_container_raises`,
    `test_az_uri_missing_namespace_raises`: grammar checks that
    surface before the GCS / Azure client is built, so they don't
    need real cloud credentials on CI runners.

---

## [0.2.0] - 2026-05-18: self-host story

### Added

- **`file://` storage backend** with full manifest CAS via per-namespace
  `flock` + atomic `rename(2)` (`namidb-storage::local::LocalFileObjectStore`).
  Previously rejected with a `ValueError`; now a first-class durable
  backend. Works in CI fixtures, single-machine deployments, and
  anywhere a real bucket is overkill.
- **`gs://` storage backend** for Google Cloud Storage. Credentials
  via `GOOGLE_APPLICATION_CREDENTIALS` or `?service_account=` query
  parameter. Previously rejected as "planned"; now stable.
- **`az://` storage backend** for Azure Blob Storage. Credentials via
  the standard `AZURE_STORAGE_*` env vars; supports the Azurite
  emulator via `?use_emulator=true`. Previously rejected as "planned";
  now stable.
- **`namidb-server` crate and binary.** Rust HTTP daemon exposing a
  REST API over any backend. Endpoints: `POST /v0/cypher`,
  `GET /v0/health`, `GET /v0/version`, `POST /v0/admin/flush`. Bearer
  token auth (`--auth-token`), periodic memtable flush
  (`--flush-interval`), multi-stage Dockerfile, full two-way
  JSON/Cypher type mapping for Node / Rel / Path values.
- **`docker-compose.yml`** at the repo root: a copy-paste recipe that
  brings up MinIO + bucket-init + `namidb-server` and exposes an
  authenticated graph database on `:8080`.
- **Shared URI parser** (`namidb-storage::uri::parse_uri`) used by
  the Python client, the CLI, and the server.
- **Architecture and deployment diagrams** as native SVGs, with
  matching dark-mode variants (`*-dark.svg`) selected by GitHub
  automatically via `<picture media="(prefers-color-scheme: dark)">`.
  System-font stack only; the dark palette swaps the slate ink for
  a near-white on `#0f172a` ground and brightens the accent teal
  to `#5eb5c8` for legibility.

### Changed

- **CLI `namidb run` learns `--store <uri>`.** Accepts any supported
  scheme (`memory://`, `file://`, `s3://`, `gs://`, `az://`) for
  durable runs. Defaults to `memory://default` when omitted, preserving
  the previous one-shot ephemeral UX.
- **Python `namidb.Client(uri)`** now delegates URI parsing to the shared
  Rust implementation. `PyValueError` is raised on malformed URIs and
  `PyRuntimeError` on backend-init failures; messages unchanged.
- **README** reorganised into an S3-first self-host guide: the hero
  line ("Your graph database lives in your S3 bucket"), a "The shape"
  paragraph, AWS S3 / Cloudflare R2 as starred backends, MinIO and the
  others tucked into collapsible sections, and a new Roadmap section.
- **`clap`** workspace feature set now includes `env` so server flags
  can be supplied via `NAMIDB_*` env vars.

### Fixed

- `plan::explain::tests::explain_renders_full_chain` indent
  expectation aligned with the tree-renderer's per-depth indentation.

### Breaking

- (none). Every previously-rejected scheme now returns a working
  client instead of a `ValueError`; all existing `memory://` and
  `s3://` URIs continue to work unchanged.

---

## [0.1.0] - initial public release

First public release of the NamiDB engine under
[Business Source License 1.1](LICENSE) (Change Date: 2029-05-18,
Change License: Apache License 2.0).

### Engine

- Cypher / GQL parser covering a strict subset of GQL (ISO/IEC
  39075:2024) + openCypher 9. End-to-end execution of LDBC SNB
  Interactive Complex Read queries IC01-IC12.
- Writes via Cypher: `CREATE`, `MERGE`, `SET`, `DELETE`, `DETACH
  DELETE`, `REMOVE`. Durable on `commit_batch` (WAL append + manifest
  CAS).
- Cost-based optimizer with predicate pushdown, projection pushdown,
  join reorder, hash-join conversion, hash semi-join (`EXISTS`
  decorrelation), and Parquet row-group pruning.
- Morsel-driven vectorized executor with optional factorized
  intermediate representation (RFC-017) for path-heavy queries.

### Storage

- Columnar storage on object storage: Parquet node SSTs, custom
  edge-SST format with CSR adjacency (RFC-002), zstd compression,
  bloom filters, fence-pointer indices.
- Coordination-free correctness: single-writer-per-namespace with
  epoch fencing via manifest CAS. Conditional writes (`If-Match`,
  `If-None-Match`) replace external consensus.
- Tiered caches: process-wide `AdjacencyCache` (CSR), `NodeViewCache`,
  and `SstCache` (decoded body + edge property streams + reader).
  Cross-snapshot reuse with `Arc`-shared, byte-budgeted memory.

### Clients

- Python bindings (`pip install namidb`), abi3 wheels for Linux
  (x86_64 + aarch64), macOS (arm64) and Windows (x86_64). Intel macOS
  installs via sdist. Sync + async (`acypher`). Arrow / pandas /
  polars output. `s3://` and `memory://` URIs.
- CLI: `namidb parse`, `namidb explain --verbose`, `namidb run`.

### Project

- Workspace of 8 crates (`namidb-core`, `-storage`, `-graph`,
  `-query`, `-cli`, `-py`, `-bench`, façade `namidb`).
- 18 design RFCs in [`docs/rfc/`](./docs/rfc/) covering storage
  engine, SST format, read path, Cypher subset, logical plan IR,
  write clauses, cost-based optimizer, predicate pushdown, hash join,
  Parquet predicate pushdown, hash semi-join, projection pushdown,
  join reorder, factorization, CSR adjacency, NodeView cache, and
  edge SST caches.
- LDBC-shaped synthetic benchmark harness with a paired Kùzu runner
  under [`bench/`](./bench/).

[Unreleased]: https://github.com/namidb/namidb/compare/v3.8.0...HEAD
[3.8.0]: https://github.com/namidb/namidb/compare/v3.7.0...v3.8.0
[3.7.0]: https://github.com/namidb/namidb/compare/v3.6.1...v3.7.0
[3.6.1]: https://github.com/namidb/namidb/compare/v3.6.0...v3.6.1
[3.6.0]: https://github.com/namidb/namidb/compare/v3.5.5...v3.6.0
[3.5.5]: https://github.com/namidb/namidb/compare/v3.5.4...v3.5.5
[3.5.4]: https://github.com/namidb/namidb/compare/v3.5.3...v3.5.4
[3.5.3]: https://github.com/namidb/namidb/compare/v3.5.2...v3.5.3
[3.5.2]: https://github.com/namidb/namidb/compare/v3.5.1...v3.5.2
[3.5.1]: https://github.com/namidb/namidb/compare/v3.5.0...v3.5.1
[3.5.0]: https://github.com/namidb/namidb/compare/v3.4.3...v3.5.0
[3.4.3]: https://github.com/namidb/namidb/compare/v3.4.2...v3.4.3
[3.4.2]: https://github.com/namidb/namidb/compare/v3.4.1...v3.4.2
[3.4.1]: https://github.com/namidb/namidb/compare/v3.4.0...v3.4.1
[3.4.0]: https://github.com/namidb/namidb/compare/v3.3.3...v3.4.0
[3.3.3]: https://github.com/namidb/namidb/compare/v3.3.2...v3.3.3
[3.3.2]: https://github.com/namidb/namidb/compare/v3.3.1...v3.3.2
[3.3.1]: https://github.com/namidb/namidb/compare/v3.3.0...v3.3.1
[3.3.0]: https://github.com/namidb/namidb/compare/v3.2.1...v3.3.0
[3.2.1]: https://github.com/namidb/namidb/compare/v3.2.0...v3.2.1
[3.2.0]: https://github.com/namidb/namidb/compare/v3.1.0...v3.2.0
[3.1.0]: https://github.com/namidb/namidb/compare/v3.0.0...v3.1.0
[3.0.0]: https://github.com/namidb/namidb/compare/v2.6.19...v3.0.0
[2.6.19]: https://github.com/namidb/namidb/compare/v2.6.18...v2.6.19
[2.6.18]: https://github.com/namidb/namidb/compare/v2.6.17...v2.6.18
[2.6.17]: https://github.com/namidb/namidb/compare/v2.6.16...v2.6.17
[2.6.16]: https://github.com/namidb/namidb/compare/v2.6.15...v2.6.16
[2.6.15]: https://github.com/namidb/namidb/compare/v2.6.14...v2.6.15
[2.6.14]: https://github.com/namidb/namidb/compare/v2.6.13...v2.6.14
[2.6.13]: https://github.com/namidb/namidb/compare/v2.6.12...v2.6.13
[2.6.12]: https://github.com/namidb/namidb/compare/v2.6.11...v2.6.12
[2.6.11]: https://github.com/namidb/namidb/compare/v2.6.10...v2.6.11
[2.6.10]: https://github.com/namidb/namidb/compare/v2.6.9...v2.6.10
[2.6.9]: https://github.com/namidb/namidb/compare/v2.6.8...v2.6.9
[2.6.8]: https://github.com/namidb/namidb/compare/v2.6.7...v2.6.8
[2.6.7]: https://github.com/namidb/namidb/compare/v2.6.6...v2.6.7
[2.6.6]: https://github.com/namidb/namidb/compare/v2.6.5...v2.6.6
[2.6.5]: https://github.com/namidb/namidb/compare/v2.6.4...v2.6.5
[2.6.4]: https://github.com/namidb/namidb/compare/v2.6.3...v2.6.4
[2.6.3]: https://github.com/namidb/namidb/compare/v2.6.2...v2.6.3
[2.6.2]: https://github.com/namidb/namidb/compare/v2.6.1...v2.6.2
[2.6.1]: https://github.com/namidb/namidb/compare/v2.6.0...v2.6.1
[2.6.0]: https://github.com/namidb/namidb/compare/v2.5.1...v2.6.0
[2.5.1]: https://github.com/namidb/namidb/compare/v2.5.0...v2.5.1
[2.5.0]: https://github.com/namidb/namidb/compare/v2.4.1...v2.5.0
[2.4.1]: https://github.com/namidb/namidb/compare/v2.4.0...v2.4.1
[2.4.0]: https://github.com/namidb/namidb/compare/v2.3.0...v2.4.0
[2.3.0]: https://github.com/namidb/namidb/compare/v2.2.1...v2.3.0
[2.2.1]: https://github.com/namidb/namidb/compare/v2.2.0...v2.2.1
[2.2.0]: https://github.com/namidb/namidb/compare/v2.1.4...v2.2.0
[2.1.4]: https://github.com/namidb/namidb/compare/v2.1.3...v2.1.4
[2.1.3]: https://github.com/namidb/namidb/compare/v2.1.2...v2.1.3
[2.1.2]: https://github.com/namidb/namidb/compare/v2.1.1...v2.1.2
[2.1.1]: https://github.com/namidb/namidb/compare/v2.1.0...v2.1.1
[2.1.0]: https://github.com/namidb/namidb/compare/v2.0.6...v2.1.0
[2.0.6]: https://github.com/namidb/namidb/compare/v2.0.5...v2.0.6
[2.0.5]: https://github.com/namidb/namidb/compare/v2.0.4...v2.0.5
[2.0.4]: https://github.com/namidb/namidb/compare/v2.0.3...v2.0.4
[2.0.3]: https://github.com/namidb/namidb/compare/v2.0.2...v2.0.3
[2.0.2]: https://github.com/namidb/namidb/compare/v2.0.1...v2.0.2
[2.0.1]: https://github.com/namidb/namidb/compare/v2.0.0...v2.0.1
[2.0.0]: https://github.com/namidb/namidb/releases/tag/v2.0.0
[0.13.0]: https://github.com/namidb/namidb/releases/tag/v0.13.0
[0.4.1]: https://github.com/namidb/namidb/releases/tag/v0.4.1
[0.4.0]: https://github.com/namidb/namidb/releases/tag/v0.4.0
[0.3.0]: https://github.com/namidb/namidb/releases/tag/v0.3.0
[0.2.1]: https://github.com/namidb/namidb/releases/tag/v0.2.1
[0.2.0]: https://github.com/namidb/namidb/releases/tag/v0.2.0
[0.1.0]: https://github.com/namidb/namidb/releases/tag/v0.1.0
