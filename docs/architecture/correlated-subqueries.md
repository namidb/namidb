# Correlated subqueries and OPTIONAL MATCH

A correlated subplan reads the row it runs for: `CALL (x) { ... }`,
`COUNT { }`, `COLLECT { }`, `EXISTS { }`, pattern comprehensions and a
whole-pattern `OPTIONAL MATCH` (one whose pattern must match as a whole, for
example because it has a `WHERE`). The planner lowers each to an `Apply`
whose subplan starts from an `Argument` holding the imported variables. A
plain run executes the subplan once per input row. The executor avoids that
in several ways; this page says which, how to see which one ran, and how to
turn each off.

## Routes, in the order they are tried

1. **Procedure rows** (`CALL proc(...)` after other clauses): rows with equal
   arguments share one invocation (`namidb_plan_route_total{route="procedure_apply_calls"}`).
2. **Id-only chain walk** (`OPTIONAL MATCH` over a chain read above only by
   identity, such as `WHERE f IN friends`): the chain is walked over node
   ids for all rows at once. Under a `LIMIT` (3.8) the rows are walked 1,024
   at a time and the walk stops at the limit. Switch: `NAMIDB_ID_CHAINS=0`.
   Counter: `namidb_id_chain_total`.
3. **Hash join** (an `OPTIONAL MATCH` or `CALL` whose subplan is filters over
   single hops from the imported row): the chain runs once per distinct key
   (the imported variables the chain reads), and each input row probes its
   key's rows. The subplan's top `WHERE` predicates are split (3.8): the
   leading predicates that read only the chain's own variables and
   parameters are evaluated once per chain row (the build side,
   `event="build_evaluations"`), the rest once per probed pair
   (`event="probe_evaluations"`). Under a `LIMIT` (3.8) probing stops at the
   limit. A window whose chain run or build-side predicate fails is answered
   row by row, so errors are the row-by-row path's. Switch:
   `NAMIDB_APPLY_HASH_JOIN=0`. Counter: `namidb_apply_join_total`.
4. **Row loops.** A subplan whose per-row work is bounded runs up to
   `NAMIDB_APPLY_CONCURRENCY` (default 64) rows at once, others one after the
   other. In both loops (the concurrent one since 3.8) a row whose imported
   values equal an earlier row's takes that row's answer: from the statement
   memo, or from a run already in flight. Answers are consumed in input
   order and the `LIMIT` is checked before each row, so no row past the limit
   raises an error, and a shared run's error surfaces at the first row that
   imported those values, as without reuse. Switch: `NAMIDB_SUBQUERY_MEMO=0`.
   Counters: `namidb_apply_subplan_runs_total{path, outcome="run"|"reused"}`
   and `namidb_subquery_memo_total`.

The statement memo exists only for read statements, holds at most
`NAMIDB_SUBQUERY_MEMO_BYTES` (64 MiB) and never more than a quarter of the
query memory budget's headroom, never memoises a subplan that calls a
procedure, writes or calls a volatile function (`rand()`, the clock), and
stops keying a subplan whose rows hardly ever repeat.

## What is imported

`CALL (x, y) { ... }` imports exactly the listed variables. `EXISTS`, `COUNT`,
`COLLECT` and pattern comprehensions import the outer variables they name. A
whole-pattern `OPTIONAL MATCH` imports (3.8) the outer variables its pattern,
inline property maps and `WHERE` name (every outer variable when its `WHERE`
holds a subquery body the analysis does not look into). Two rows that agree
on the imported values get the same answer, so the fewer variables are
imported, the more rows share one run.

## Metrics

| metric | labels | meaning |
|---|---|---|
| `namidb_apply_join_total` | `event="rows"` | input rows answered through the hash join |
| | `event="build_evaluations"` | WHERE predicates evaluated once per chain row |
| | `event="probe_evaluations"` | WHERE predicates evaluated per (input row, chain row) pair |
| `namidb_subquery_memo_total` | `event="hits"`, `"stores"` | subquery answers reused / kept by the statement memo (hits include rows that shared a run in flight) |
| | `event="end_sets"`, `"end_skips"` | bound-end partner sets read / pair probes answered from them |
| | `event="batched_rows"` | outer rows answered by one batched `[NOT] EXISTS` run |
| `namidb_id_chain_total` | `event="walked"`, `"reused"` | start nodes walked / walks reused from the memo |
| | `event="semi_rows"`, `"optional_rows"`, `"tail_rows"` | outer rows answered by each id-chain route |
| | `event="declined"` | chains the id route declined |
| `namidb_apply_subplan_runs_total` | `path="concurrent"\|"serial"`, `outcome="run"\|"reused"` | rows of the row loops that ran the subplan, or took an earlier row's answer |

To see which route answered a statement, read the counters before and after
running it alone.
