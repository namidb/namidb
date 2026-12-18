# Memory guard (3.8)

`NAMIDB_MEMORY_MAX_BYTES` sets a process memory ceiling. Up to 3.7 the
engine compared the process's resident set (RSS) with it: at the ceiling new
statements were refused with 503 `memory_pressure`, and running ones were
stopped as they grew.

The resident set also holds memory that nobody uses any more. mimalloc keeps
freed pages committed for its purge delay (10 s in the server), and the free
pages of a thread's heap stay in that heap until the thread allocates or
collects again. On small engines that retained memory was a large share of
the ceiling, so a quiet engine refused statements, and a burst of a few
search statements stopped the others, for memory that was already free.

From 3.8 the guard compares the **memory in use**:

```
in use = live heap bytes + shared resident pages (RssShmem) + boot baseline
```

- **Live heap bytes**: a counting wrapper around the global allocator adds
  each allocation and subtracts each free. A thread keeps a small running
  delta and adds it to one of 64 process counters only when it passes
  16 KiB, so the cost is one thread-local add, one compare and one store per
  allocation and per free, inside the allocator entry every allocation and
  free already calls (see "Cost").
- **RssShmem**: shared memory the process maps (counted as it is, as before).
- **Boot baseline**: what was resident outside the heap once the engine had
  started (its code, thread stacks, the allocator's own tables), measured
  once at start-up as anonymous resident memory minus the live heap. It
  goes stale as the process runs (more threads, more stacks); the RSS
  backstop below covers what it misses.

The guard value is `min(in use, RSS)`: memory in use never counts above what
is resident.

## What happens at the ceiling

| condition | answer |
|---|---|
| in use under the ceiling, RSS under it | admitted |
| in use under the ceiling, RSS at or above it | the allocator returns its free memory (a purge, below), RSS is sampled again, and the statement is admitted |
| in use at or above the ceiling | refused, 503 `memory_pressure`, `details.basis: "in_use"` |
| RSS at or above 105% of the ceiling, after a purge | refused, 503 `memory_pressure`, `details.basis: "rss_backstop"` |

A running statement that grows samples the same way. When the ceiling is
reached, only the **largest** running statement (by working memory charged
to its budget) is stopped, so one search that grew past its share no longer
takes the small statements beside it down. If memory is still at the
ceiling one second later, any statement that grows is stopped, as in 3.7.

The reclaim watchdog (every 500 ms) clears the reconstructible caches when
the guard value reaches the reclaim threshold: 90% of the ceiling, 85% on a
small engine. When only RSS is that high, it purges instead of clearing the
caches. When RSS is at or above the backstop, RSS decides, as on the `rss`
basis: the caches are cleared, because a purge cannot bring down what it
does not see (pages that still hold one live block, memory outside the
counted heap).

The shared analyses of unflushed full-text documents (3.8, see
`NAMIDB_SEARCH_FRESH_TEXT_SHARED_MAX_BYTES` in the README) are part of the
memory in use, bounded together by that setting, and the reclaim drops the
current one with the other memtable caches, as well as the newest one the
writer holds for reads of later memtables: the next read past the
fresh-document bound builds it again. A held analysis that a background
flush outlives keeps the memtable it was built over, flushed rows included;
those rows are charged to the same setting while it is held (with no room
for them it is not held). A read whose analysis that setting refused takes
the exact scan without decoding the memtable again only while the analyses
hold at least what they held when it was refused; once others are dropped,
the next read tries to build it.

The 503 body keeps `details.reason: "process_ceiling"` and adds
`details.basis` (`in_use`, `rss` or `rss_backstop`) and
`details.rss_bytes`. `details.resident_bytes` is the measure the guard
compared, which on the `in_use` basis is the memory in use.

### Nothing running

Over the ceiling with no statement running (none registered, none being
planned), waiting cannot help: nothing will end and give memory back. The
watchdog's reclaim runs (it also empties the statement caches, below), and
if the process is still over the ceiling the guard admits **one statement
at a time** (`namidb_memory_idle_admissions_total`); its later checks in the
same request let it through, and it still runs under its own budget and the
running-statement stop. It does not open a namespace that is not open
(recovering one only adds memory): that request gets the 503. The readiness probe (`/v0/health`,
`/<db>/v0/health` of an open namespace) reports memory pressure only while
something is running. Before 3.8.0, an engine whose memory stayed over the
ceiling after its statements ended refused every statement, `RETURN 1`
included, and its readiness probe for as long as it idled.

An HTTP request takes this one admission only once its body has arrived:
it reads the body first, so a client slow to send its body does not hold
every other statement off while the probe, seeing nothing running, says
ready. The bodies read this way share 4 MiB in all. A body takes its whole
read limit (its declared size, at most 4 MiB) when its first byte arrives,
all or nothing: a client that has sent nothing holds nothing, and bodies
that each fit never hold the 4 MiB between them half read. A client that
starts its body and stalls holds its share, and may keep other
over-ceiling HTTP statements waiting, until its admission wait ends. The read ends
with the request's admission wait (`NAMIDB_QUERY_ADMISSION_WAIT_MS`, at
most half the read timeout): a body not complete by then is refused with
`503 memory_pressure`, the connection is closed, and its bytes are given
back. A body whose limit does not fit what is left of the 4 MiB waits for
room within that same wait, holding nothing. A request with no declared size (chunked) or a
size over 4 MiB may read 1 MiB of its body this way and is refused with
`503 memory_pressure` if the body is longer. Each refusal is what every
statement over the ceiling got before 3.8.0; no request takes the
admission before its body.
A Bolt message is admitted whole, so it never waits on the client.

Idle admission needs the per-query budget: the running-statement stop is
part of it. With `NAMIDB_QUERY_MEMORY_MAX_BYTES=0` a statement admitted
this way could grow until the kernel killed the process, so there is no
idle admission then: an engine over its ceiling refuses, and its
readiness probe reports the pressure, as in 3.7.0.

## Statement caches and planning

A statement's parse and plan are kept per namespace for reuse. A plan can
be far larger than its text, though since planning is linear not by much: a
cached 1,000-step `MATCH` (5 KB) takes about 0.8 MB (before 3.8.0 every
pair of a pattern's relationships was listed, and a 1,500-step plan held
about 200 MB). The caches of all namespaces now share one budget, measured as
each entry is built (the bytes the building thread kept): a sixteenth of the
ceiling, between 4 and 64 MiB (64 MiB without a ceiling;
`NAMIDB_STATEMENT_CACHE_MAX_BYTES` sets it). An entry larger than a quarter
of it is served but not kept, older entries are given up for newer ones, and
a reclaim at the ceiling empties every cache (they are rebuilt on use). The
analysis kept with a cached plan (which operators read what) is about as
large as the plan: once the plans given up add up to the budget, or at a
reclaim, those analyses are forgotten too
(`namidb_plan_analyses_forgotten_total`).

Planning cannot be stopped half way the way a running statement is, so it is
admitted before it starts, from an estimate read from the parse: 16 KiB per
relationship step of the statement's read patterns, what the planner itself
charges against the per-query budget (a step measures about 2 KB):

- statements being planned at once may take, together, the query pool (75%
  of the ceiling) or the planner's own floor (320 MiB, 20,480 steps) when
  that is larger, but never more than 80% of the ceiling, so at every ceiling
  many 2,048-step patterns (32 MiB each) plan at once (four 1,500-step
  patterns on a 1.6 GB ceiling are admitted together);
- a planning also starts only when the memory in use plus its estimate stays
  under the ceiling;
- a statement waits in line (first come, first served) within its admission
  window, then gets a retryable 503 `memory_pressure` with
  `details.reason: "planning"`; one whose planning alone is past the limit
  gets 413 `query_memory_limit` at once.

Plans estimated under 1 MiB (64 steps) are not counted. A statement that is expensive to
plan (about 128 relationship steps in one clause, 512 steps or 256 clauses in
all), like any statement of 8 KiB or more, is planned off the request
workers, whatever its text size, so the
health probes and other connections keep being served.

## Purges

A purge asks mimalloc to give back the free memory it keeps
(`mi_collect`) and the C allocator to trim (`malloc_trim`). mimalloc
collects a thread's heap only on that thread, so a purge moves a process
epoch and every runtime thread collects once when it sees the epoch move:

- a blocking thread at the end of each statement it ran,
- an async worker when it parks,
- any runtime thread when it stops,
- and, while no statement runs, idle blocking threads are woken with a short
  task that collects (a sweep).

Purges run:

- at admission or in a running statement, when RSS but not in use is at the
  ceiling (at most once a second),
- from the watchdog, when retained memory (RSS minus in use) is more than
  `NAMIDB_MEMORY_PURGE_RETAINED_PERCENT` of the ceiling (10%), at most once
  every 5 s, while the allocator returns freed memory at once (from 80% of
  the ceiling resident, or on a small engine from 40% of it in use; then it
  also reaches the idle blocking threads, with fewer tasks than there are
  idle threads, so the pool does not grow; far from
  the ceiling such a purge made the next reads fault their memory in again,
  and on a large engine whose retained memory sat in huge pages it returned
  nothing every 5 s for as long as the engine was idle),
- from the watchdog, once per idle period, after
  `NAMIDB_MEMORY_PURGE_IDLE_MS` with no statement running or started (a
  statement that started and ended between two watchdog ticks counts) and
  at least 32 MiB (or 1% of the ceiling) retained. The default is 2 s under
  an 8 GiB ceiling and off at 8 GiB and above (or with
  `NAMIDB_MEMORY_SMALL_PLAN=0`): the next statement takes fresh pages from
  the kernel on every thread, which 3.7 never made it do. On those engines
  retained memory under `NAMIDB_MEMORY_PURGE_RETAINED_PERCENT` of the
  ceiling is not returned while the process is idle.

`namidb_memory_purges_total{trigger="reclaim|probe|idle|retained"}` counts
them.

## Small engines

A ceiling under 8 GiB makes a small engine. Unless `NAMIDB_MEMORY_SMALL_PLAN=0`:

| setting | small engine | otherwise |
|---|---|---|
| freed memory returned at once (purge delay 0) | from 40% of the ceiling in use (`NAMIDB_ALLOCATOR_PROMPT_IN_USE_PERCENT`), until under 25% in use or no RSS sample at 60% of the ceiling for 60 s; or from 80% resident until under 75% | from 80% resident until under 75% |
| mimalloc purge delay otherwise (`MIMALLOC_PURGE_DELAY` still wins) | 10 s | 10 s |
| a statement's guaranteed share of the shared query pool | min(per-query budget / 8, pool / 16, 64 MiB) | min(per-query budget / 8, pool / 8) |
| cache reclaim threshold | 85% of the ceiling | 90% |
| idle runtime thread kept for (`NAMIDB_RUNTIME_THREAD_KEEP_ALIVE_MS`) | 60 s | 60 s |
| transparent huge pages (`MIMALLOC_ALLOW_THP` still wins) | under a 2 GiB ceiling off for the process; from 2 GiB off while freed memory is returned at once, the kernel's setting otherwise | the kernel's setting |

Huge pages are off because, where the kernel's mode is `always`, the
allocator's heap is backed by 2 MiB pages: a 64 KiB stretch it gives back
and touches again costs a whole 2 MiB page, so resident memory stays far
above the memory in use and no purge brings it down. On a 1 GiB engine
taking 100 vector rows a second that held 826-1,002 MiB resident with
9-121 MiB in use; the guard refused every statement until the kernel
killed the process.

Freed memory goes back at once by the memory in use, not by the size of the
ceiling, because what the delay keeps depends on how fast the process
frees memory and how much room the ceiling leaves above what is in use. A
1 GiB engine taking 768-dimensional vector rows at 100 a second holds
26-75% of its ceiling in use and frees 30-60 MB a second; with a 1 s delay
the allocator held 50-140 MiB of freed memory it had not given back yet,
resident memory reached 864 MiB (the backstop is 860 MiB) and 25
statements got a retryable 503 in 60 minutes. An engine that mostly reads
holds little in use (14-130 MiB of a 921 MiB ceiling for a blob-scanning
read), and returning its freed memory at once only makes the next read
fault it in again: the 3.8 release candidates did that at any level (delay
0 at a ceiling of 1 GiB or less, 1 s up to 8 GiB), and that read took 2.1x
3.7.0's time at 921 MiB (about 71,000 page faults per read against
8,000-16,000) and 30-45% longer at 1.6-6.4 GiB. 3.8.0 keeps 3.7.0's 10 s
delay, returns freed memory at once from 40% of the ceiling in use, and
runs the busy retained purge only in prompt-return mode, where it also
collects the heaps of idle blocking threads (bounded so that the pool does
not grow: an unbounded sweep took it from 36 to 129 threads).

The mode started by the memory in use lasts while the memory in use stays
within 15 points of the threshold and RSS reached 60% of the ceiling in
the last minute: a write load whose memory in use swings with each vector
base build stays in it, and a read load leaves it once RSS settles. Very
small ceilings are the exception: on a 410 MiB ceiling one blob-scanning
read holds about 27% of it, so the read itself can start the mode and
the next reads keep it (CHANGELOG, Known limits).

Measured on one machine against two copies of 3.7.0 built by the same
toolchain (every engine on its own core, at the same time; CHANGELOG,
Fixed and Known limits): the blob-scanning read was level with 3.7.0 at
921 MiB (fresh and warm store), 1.6 GiB and 6.4 GiB, and averaged
87-147 ms against 87-100 ms at 410 MiB (level in two of five runs);
point reads took 0.27-0.28 ms at the median against 0.23-0.24 ms; vector
search at `k` = 100 was 17-33% faster than 3.7.0 at the median and
13-27% at p99 in 1 GiB and 2 GiB containers. The sustained vector write load on
a 1 GiB container (60 minutes, 100 rows a second): 360,100 rows in each
run, no write refused, no process killed; RSS peaked at 720-811 MiB in
seven runs, three of them at the defaults (the build before this rule:
777 MiB beside them), and in four of them (one at the defaults) 1-7
running queries got a retryable 503 at the 860 MiB
backstop, during a large leveled compaction that overlaps vector base
builds. On a 2 GiB
container the same load holds 15-38% of the ceiling in use and stays out
of the mode unless RSS reaches 80% of the ceiling: RSS peaked at
1,309 MiB (80% of the ceiling) and nothing was refused.

At every ceiling a concurrent write's fork reserves at most 1/16 of the
ceiling for its projected growth (it reserved up to the whole projection
before). The per-query `auto` budget (`NAMIDB_QUERY_MEMORY_MAX_BYTES`) is
half the ceiling at every ceiling, as in 3.7 (a 3.8 candidate used a quarter
under an 8 GiB ceiling, which refused statements 3.7.0 answered at
those ceilings).

## Settings

| variable | default | meaning |
|---|---|---|
| `NAMIDB_MEMORY_GUARD_BASIS` | `in_use` | `in_use`: guard the memory in use, with the 105% RSS backstop. `rss`: the 3.7 guard on RSS alone; the allocator wrapper keeps counting (an inlined thread-local add per allocation and per free, cheaper than checking the switch there), but nothing reads the count. Any other value stops the start-up. |
| `NAMIDB_MEMORY_SMALL_PLAN` | on | `0` keeps the large-engine defaults under 8 GiB. |
| `NAMIDB_RUNTIME_THREAD_KEEP_ALIVE_MS` | 60 s, as in 3.7.0 | How long an idle blocking-pool thread is kept. The 3.8.0 release candidates used 10 s under an 8 GiB ceiling, so that an exiting thread gave its heap back sooner; a read load that keeps starting threads then faulted its heaps in again. In prompt-return mode the busy retained purge reaches idle threads instead. |
| `NAMIDB_ALLOCATOR_PROMPT_IN_USE_PERCENT` | `40` under an 8 GiB ceiling, off at 8 GiB and above or with `NAMIDB_MEMORY_SMALL_PLAN=0` | Share of the ceiling in use from which freed memory goes back at once. Started that way, it lasts while the memory in use stays within 15 points of it (at least 1%) and RSS reached 60% of the ceiling within the last minute, or while RSS is over 75%. `0`: only the 80% RSS rule. Needs the `in_use` basis. |
| `NAMIDB_MEMORY_PURGE_IDLE_MS` | `2000` under an 8 GiB ceiling, off at 8 GiB and above or with `NAMIDB_MEMORY_SMALL_PLAN=0` | Idle time (no statement running or started) before the once-per-idle-period purge; `0` turns it off. |
| `NAMIDB_MEMORY_PURGE_RETAINED_PERCENT` | `10` | Retained memory (RSS minus in use), as a share of the ceiling, above which the watchdog purges while freed memory goes back at once. `0` turns it off. |
| `NAMIDB_STATEMENT_CACHE_MAX_BYTES` | 1/16 of the ceiling, 4-64 MiB (64 MiB without one) | Process-wide budget of the parse and plan caches (3.8). `0` keeps nothing; `NAMIDB_STATEMENT_CACHE=off` turns the caches off. |

The live bound of read admission (`NAMIDB_READ_LIVE_MEMORY_PERCENT`, 3.8)
compares the same memory in use minus the caches.

## Metrics

- `namidb_memory_guard_basis{basis}`: 1 for the basis in force.
- `namidb_memory_in_use_bytes`: the guard's measure (the last sample).
- `namidb_memory_allocator_retained_bytes`: RSS minus in use.
- `namidb_memory_live_heap_bytes`, `namidb_memory_in_use_baseline_bytes`:
  the parts of in use.
- `namidb_memory_guard_refusals_total{stage="admission|running",basis}`:
  refusals and stops by the measure that reached its limit.
- `namidb_memory_purges_total{trigger}`,
  `namidb_memory_purge_thread_collects_total`,
  `namidb_memory_purge_sweep_tasks_total`.
- `namidb_memory_idle_admissions_total`: statements admitted one at a time
  over the ceiling while nothing was running.
- `namidb_statement_cache_bytes`, `namidb_statement_cache_budget_bytes`,
  `namidb_statement_cache_not_kept_total`,
  `namidb_statement_cache_clears_total`,
  `namidb_plan_analyses_forgotten_total`: the statement caches.
- `namidb_planning_reserved_bytes`, `namidb_planning_capacity_bytes`,
  `namidb_planning_refusals_total{reason="busy|too_large"}`: the planning
  admission.

`namidb_memory_resident_bytes`, `namidb_memory_rejected_queries_total` and
`namidb_query_memory_stops_total{reason}` are unchanged.

## Cost

The count's fast path (a thread-local add, a compare and a store) is
inlined into the allocator entry (`__rust_alloc`, `__rust_dealloc`) that
every allocation and free calls; a thread's first count (which picks
its counter and arranges the flush at thread exit) and every flush are out
of line. A block of up to 64 KiB (and a reallocation between such sizes)
is counted before the allocator is called, so the entry ends in a jump to
the allocator and keeps no stack frame, as the free always did; a larger
block is counted after the call, and only when it succeeded. A small
allocation the allocator refuses (the process is out of memory) therefore
stays counted: at most 64 KiB per refusal. Counting after the call on
every allocation had kept a frame there, about 4 % of the instructions of
a bulk `CREATE` of 300,000 nodes (user-space instructions of the server,
the same build with and without the counter). Inlining all of it grew the server's code from 45.8 to 62.6 MiB;
the inlined fast path adds about 3.3 MB (36.1 to 39.5 MB of code).

An earlier 3.8 build kept the whole wrapper out of line: one more call, a
stack frame and a check of the on/off switch per allocation and per free.
CPU-bound statements that allocate per row (string building, list
building, a projection per row) then ran 9-22% slower than 3.7.0 with the
same compiler. With the fast path inlined, and with fewer allocations per
row in the evaluator (function names, string `+`, binding names), they ran
6-25% faster than 3.7.0 in the same measurement; the numbers are in the
CHANGELOG under **Changed**. Counting runs whatever `NAMIDB_MEMORY_GUARD_BASIS` says: with
`rss` nothing reads the count, and checking the switch at every allocation
would cost more than the add.

Vector search throughput was measured with the out-of-line wrapper (k=10,
200,000 Cohere 768-d vectors, 64 connections, engine on 16 cores, 3 rounds
of 30 s each, rotating order) and has not been measured again with the
inlined fast path:

| build | statements/s (mean of 3) |
|---|---|
| 3.8 before this guard | 2,487 |
| this guard, counting on (`in_use`) | 2,516 |
| this guard with `rss` (that out-of-line wrapper checked the switch and skipped the count; the inlined one counts with `rss` too) | 2,491 |

The spread between rounds was about 2%, so the cost is below what this
measures.

## Measured

All on 2 CPUs, local file store, sequential or closed-loop HTTP clients on
other cores. Baseline ("before"): the 3.8 build before this guard; "after":
this guard before idle admission (above) was added; the tiny-ceiling rows
were not measured again since.

Tiny ceilings, 50,000 NQ passages with a full-text index, 60 sequential
`search.bm25` k=40 then 20 `RETURN 1`, admission window 1 s:

| ceiling | before: BM25 / RETURN 1 answered | after |
|---|---|---|
| 20,000,000 B | 0/60, 18/20 | 0/60, 0/20 (`rss_backstop`) |
| 64 MiB | 6/60, 20/20 | 60/60, 20/20 |
| 128, 256, 512 MiB | 60/60, 20/20 | 60/60, 20/20 |

A 20 MB ceiling is under the process's own footprint: the idle resident set
stays at 21.3-21.9 MB with the caches cleared, above the 21 MB backstop, so
that guard refused every statement where the old one let most `RETURN 1`
through when RSS dipped under 20 MB. With idle admission an engine kept
over its ceiling at rest answers one statement at a time instead (checked
on a test machine with a 4 MiB ceiling, in use 7.6 MB at rest: every
sequential `RETURN 1` and eight concurrent ones were answered, the
readiness probe answered 200, and a statement collecting 171 MB was
stopped by the per-query budget with 413; 3.7.0 answered 503 to all of
them and to the probe). On the same setup a client that sent its headers
and held its body for 12 s no longer blocked the others: 12 of 12
`RETURN 1` sent meanwhile were answered (the build before the body-first
read refused 2 of 2 with 503 while the probe said 200). With
`NAMIDB_QUERY_MEMORY_MAX_BYTES=0` the engine refused everything with 503
and the probe answered 503, as 3.7.0 does, where that build had admitted
a statement collecting 514 MB and been killed for memory. Give the
process at least 64 MiB.

A 6 GiB container (ceiling 4.8 GiB, `NAMIDB_CACHE_MAX_BYTES` 1.5 GiB),
200,000 passages with embeddings, closed loop for 60 s:

| clients | before: refusals, peak / final RSS | after |
|---|---|---|
| 4 hybrid k=40 + 1 chained OPTIONAL MATCH | 0, 1,888 / 1,792 MiB | 0, 1,375 / 1,212 MiB (in use at most 801 MiB) |
| 8 hybrid k=40 + 2 chained OPTIONAL MATCH | 0, 1,733 / 1,658 MiB | 0, 1,663 / 1,409 MiB |

The baseline refused nothing here either, so the refusals reported earlier
at this size did not reproduce with this data.

After a 20 s burst of 8 hybrid k=40 clients on the same engine (measured
while the busy retained purge ran at any level, before 3.8.0 limited it to
the prompt-return mode; the idle purge after 2 s without statements is
unchanged):

| | at the burst's end | +1 s | +5 s | +30 s |
|---|---|---|---|---|
| before, RSS | 1,078 MiB | 1,083 | 1,025 | 937 |
| after, RSS | 943 MiB | 860 | 860 | 730 |
| after, in use | 483 MiB | 494 | 473 | 421 |

About 300 MiB of resident memory above what is in use stayed after more
purges. It is most likely pages that still hold a live block, which
mimalloc cannot return (not verified). In a separate run with 512 MiB and
50,000 passages, `MIMALLOC_PURGE_DELAY=0` left 51 MB of it against 85 MB
with the small-engine 1 s delay (one run each).
