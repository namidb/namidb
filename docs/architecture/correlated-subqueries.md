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

1. **Procedure rows** (`CALL proc(...)` after other clauses, and every
   `OPTIONAL CALL proc(...)` since 3.8): rows with equal arguments share one
   invocation (`namidb_plan_route_total{route="procedure_apply_calls"}`). An
   `OPTIONAL CALL` with constant arguments runs the procedure once for the
   whole statement. Its `YIELD … WHERE` is evaluated here, on the input row
   merged with each record.
2. **Id-only chain walk** (`OPTIONAL MATCH` over a chain read above only by
   identity, such as `WHERE f IN friends`): the chain is walked over node
   ids for all rows at once. Under a `LIMIT` (3.8) the rows are walked 1,024
   at a time and the walk stops at the limit. Switch: `NAMIDB_ID_CHAINS=0`.
   Counter: `namidb_id_chain_total`. With an `IN` test on the chain's last
   node (3.8, the *late proof*), only the paths ending on a node some row's
   list names are kept, and only their nodes are proved (label or existence)
   once the last hop is read, instead of every node the walk reaches (LDBC
   Interactive 5's `OPTIONAL MATCH (friend)<-[:HAS_CREATOR]-(post)
   <-[:CONTAINER_OF]-(forum) WHERE friend IN friends` proved every post of
   every forum). The same paths survive in the same order: a path is kept
   exactly when every node on it passes, and the lists are plain variables
   or parameters, so reading them for every row raises nothing. A correlated
   `[NOT] EXISTS` over a chain that ends on a bound node is walked the same
   way, with the bound node's partners as the filter. Switch:
   `NAMIDB_ID_CHAIN_LATE_PROOF=0`. Counter:
   `namidb_id_chain_late_proof_total`. Walking the last hop backwards from
   the listed nodes and meeting in the middle was tried and measured slower
   (the reverse `HAS_CREATOR` reads cost more than the forward walk saves).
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
4. **Batched list comprehension** (3.8): a list comprehension whose
   predicate reads the graph, `[p IN posts WHERE (p)-[:HAS_TAG]->()
   <-[:HAS_INTEREST]-(person)]` (LDBC Interactive 10), is hoisted as an
   `Apply` over `Aggregate` (no grouping key) over row-local stages
   (`Filter`, non-distinct projections, at least one `[NOT] EXISTS`) over
   `UNWIND` over `Argument`. Its subplan holds an `UNWIND`, so it used to run
   on the serial loop: one run per row, each with a `[NOT] EXISTS` batch over
   that row's elements only. Now a window of up to 1,024 rows (or 16,384
   elements) is unwound at once, each element tagged with its row, the
   stages run once over every element of the window (the `[NOT] EXISTS`
   batch and its id-only route see them all), and each row's surviving
   elements are aggregated in their order, with the same aggregate code. An
   aggregate without grouping key gives one row per run, also for an empty
   list, so every row gets the row its own run would give; under a `LIMIT`
   only the rows within it run. A window whose batched run fails (an element
   whose predicate raises, a memory stop) is answered again by the serial
   loop, so errors are the row-by-row path's; a timeout or a cancellation is
   final. Switch: `NAMIDB_BATCHED_LIST_PATTERNS=0`. Counter:
   `namidb_batched_list_total`.
5. **Row loops.** A subplan whose per-row work is bounded runs up to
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

## OPTIONAL CALL (3.8)

`OPTIONAL CALL` (Neo4j 5.24) is to `CALL` what `OPTIONAL MATCH` is to
`MATCH`: an input row the call answers with no row is kept once, with the
call's columns NULL; other rows are joined with every answer row, and the
variables bound before the call are never changed.

- `OPTIONAL CALL proc(...) YIELD a, b [WHERE p]` lowers to
  `Apply { input, Filter(p)? over CallProcedure, optional: [a, b] }`. The
  `YIELD … WHERE` belongs to the optional part, like the `WHERE` of an
  `OPTIONAL MATCH`: a row whose records it all rejects is kept with NULLs
  (a plain `CALL … YIELD … WHERE` filters the joined rows, so such a row
  disappears). `YIELD` is required, and the arguments and the `WHERE` may
  not hold a subquery or pattern comprehension (compute it in a `WITH`
  first).
- `OPTIONAL CALL { … }`, `OPTIONAL CALL (x) { … }`, `OPTIONAL CALL (*) { … }`
  lower to `Apply { input, body, optional: RETURN columns }`, correlated or
  not. An uncorrelated body runs once and its answer is reused. A body that
  aggregates without grouping keys always answers one row, so
  `OPTIONAL CALL (l) { MATCH (l)-->(x) RETURN count(x) AS n }` gives 0, not
  NULL, as in Neo4j. A body that writes, a body without `RETURN` and
  `IN TRANSACTIONS` are refused (HTTP 400).
- As the first clause the input is one empty row, so an empty answer is one
  row of NULLs.

## CALL subqueries that write (3.8)

A `CALL` subquery whose body writes runs once for each incoming row,
whether it imports variables or not (`Apply`; a read-only body that imports
nothing still runs once and is reused, as a `CrossProduct`). The write
executor runs a body of updating clauses only through its FOREACH body
route and any other body (one that matches, filters, projects or returns)
through the general write executor, seeded with the row, so its reads see
the statement's earlier writes.

- A body without `RETURN` is a unit subquery. Lowering marks it with a
  `DiscardResult` root under the `Apply` (EXPLAIN shows it). Each outer row
  is kept exactly once and unchanged, whether the body yields no row, one
  or many, and none of the body's variables reach the outer row: a body
  variable named like an outer one it did not import is a different
  variable. As the first clause, a unit body that may yield other than one
  row runs under an `Apply` over one empty row.
- A body with `RETURN` adds one row per returned row, with the returned
  columns only.
- Before 3.8 the rows of a unit body were merged into the outer row:
  `MATCH (p:L) WITH p, 1 AS x CALL (x) { MATCH (p:P {i: x}) CREATE ... }
  RETURN p.name` saw the body's `p`, and a `CREATE` right after the call
  found the body's anonymous node bound under its own internal name and
  created nothing (rQ13-2).

## What is imported

`CALL (x, y) { ... }` imports exactly the listed variables. `CALL (*) { ... }`
(3.8) makes every outer variable visible to the body but imports only the
user-visible ones the body names (every one of them when the body holds a
`*` projection): the Argument copies each imported value for every run, and
a large list the body never reads would be copied for nothing. Internal
names (anonymous pattern elements, hoisted subquery columns) are never
imported. As in Neo4j, no `CALL` subquery body (`CALL { … }`, an importing
`WITH`, `CALL (x)`, `CALL (*)`, optional or not, every `UNION` part) may
`RETURN` a column named like a user-visible outer variable: the statement is
refused (`DoubleBinding`; 3.8, rQ13-1; 3.7.0 let a non-optional call replace
the outer value). `RETURN *` leaves out the names the body imported, since
their values are the outer ones, so an `OPTIONAL CALL` pads only the call's
new columns. `CALL (*) { … } IN TRANSACTIONS` imports the
variables bound before it that the body names. `EXISTS`, `COUNT`,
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
| `namidb_id_chain_late_proof_total` | | id-only chain walks that kept only the paths whose last node can match and proved only their nodes (3.8) |
| `namidb_batched_list_total` | `event="rows"`, `"windows"`, `"fallback"` | rows answered by the batched list comprehension, its batched runs, windows handed back to the serial loop (3.8) |

To see which route answered a statement, read the counters before and after
running it alone.

## Pattern comprehensions and subquery expressions by position (3.8)

A pattern comprehension that is a whole `RETURN` / `WITH` item becomes a
`PatternList`. Anywhere else, a pattern comprehension, `COUNT { }`,
`COLLECT { }` and `EXISTS { }` (or a pattern predicate) are hoisted into an
`Apply` that runs before the clause that uses them, in these positions:
`WHERE`, `RETURN`, `WITH`, `ORDER BY`, `UNWIND`, `SET`, and since 3.8 also
procedure arguments (`CALL search.bm25({query: head([(d)-->(x) | x.t])})`,
which needs `YIELD`), `CREATE` and `MERGE` property maps, `MERGE … ON
CREATE / ON MATCH SET`, inline `MATCH` property maps and `FOREACH` lists;
inside `CASE`, function arguments and list comprehensions too.

- An inline `MATCH` property value holding one, `(n {k: <value>})`, is the
  conjunct `n.k = <value>` of the clause's `WHERE`, so it may read the
  pattern's own variables. A variable-length relationship's map is left as
  it is.
- In `CREATE` and `MERGE` the value is computed before the clause writes,
  as the clause's other expressions are, so it may read only variables
  bound before the clause (a value that reads one the clause introduces is
  refused with a message that says so; compute it in a `WITH` after the
  clause and `SET` it).
- `size([pattern | e])` and `size(COLLECT { … RETURN e })` are planned as
  `COUNT { … }` over the same body: the per-row list is never built, and
  `e` is still evaluated for every match, so its errors stay.
- What is left is a `reduce()` body, the clauses inside a `FOREACH` body and
  `DELETE` targets; the error names them.

## Collected lists read by identity (3.8)

`OPTIONAL MATCH (friend)<-[:HAS_CREATOR]-(post:Post) WITH friend,
collect(post) AS posts` followed only by `size(posts)` and a comprehension
over `posts` whose predicate walks from each element (LDBC Interactive 10)
never reads a property, a label or the whole value of a post, yet each post
used to be hydrated with all its properties, because a `collect(x)` argument
counted as a full reference. Such a target now binds as the id-only stub
(its labels or existence are still proved, see
`should_skip_target_materialize`) when every value that may hold its node is
read only in a way the stub answers exactly as the node:

- `size(e)`, `e IS [NOT] NULL`, `count(e)`, `id(v)` and `elementId(v)`,
  `=`, `<>` and `IN` (nodes compare by id), as values of their own;
- the source of an Expand, the target of an Expand-Into without labels;
- passing the value on: a bare name, a list literal, `collect()`, a `CASE`
  branch, an index or a slice, a comprehension over it (its variable is then
  followed too), `UNWIND`, a projection.

Any other read of one of those names (a property, `labels()`, `keys()`,
`properties()`, any other function or operator, a sort or grouping key, a
result column, a write) keeps the target hydrated. Names are followed across
the whole plan, subqueries included, without scoping, which can only keep a
target hydrated. Switch: `NAMIDB_ID_LISTS=0`. The effect shows in
`namidb_expand_hydrated_nodes_total`.
