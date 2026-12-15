# Traversal shapes (3.8)

Four changes that make the common LDBC-style traversal shapes cheaper
without changing an answer, its order or an error. Each has a switch that
restores 3.7, and each reports on `/v0/metrics`.

## Distinct endpoints of a variable-length hop

`MATCH (p)-[:KNOWS*1..2]-(f) ... WITH DISTINCT f` asks for each reachable
endpoint once. Enumerating every trail costs the number of paths (for a
person with 400 friends, tens of thousands of rows at depth two) while the
answer only needs the endpoints. Since 2.2 (NDB-04) the engine walks each
endpoint once per seed with a visited set (the "endpoint BFS") when the
`DISTINCT` sits directly on the hop, reads only the endpoint, and the range
starts at 0 or 1. 3.8 widens that route.

### Filters between (`NAMIDB_ENDPOINT_BFS_FILTERS`, default on)

LDBC Interactive 5 and 11 write `WHERE NOT person = friend` between the hop
and the `DISTINCT`, which kept 3.7 on the path enumeration. A Filter whose
predicates read only the endpoint, the seed row's bindings, parameters and
literals (deterministic, no subquery, not the relationship list) gives the
same answer for every path from one seed to one endpoint. It becomes the
BFS's emission check: evaluated once per (seed, endpoint) with the same
evaluator, so an error surfaces as the Filter's would, and before the
cross-seed deduplication, so an endpoint one seed rejects can still be
emitted for another.

### Row-local operators between (`NAMIDB_ENDPOINT_DISTINCT_CHAIN`, default on)

LDBC Interactive 10 reads

```
MATCH (person)-[:KNOWS*2..2]-(friend), (friend)-[:IS_LOCATED_IN]->(city)
WHERE NOT friend = person AND NOT (friend)-[:KNOWS]-(person)
WITH person, city, friend, datetime({epochMillis: friend.birthday}) AS birthday
WHERE ...birthday...
WITH DISTINCT friend, city, person
```

Between the `DISTINCT` and the hop sit a single hop, an anti-join, a
projection and a filter, and the `DISTINCT` keys include the seed and the
city. Each of those operators is row-local and deterministic: its output for
a row depends only on that row. Rows of the plain enumeration that differ
only by the (anonymous, unread) trail carry the same bindings, so they
produce the same rows above, and the `DISTINCT` keeps the first occurrence of
each key. So the hop can hand the operators above one row per (seed,
endpoint), in the order the plain enumeration first reaches each endpoint
from that seed, and the result is the same, in the same order.

The look-through accepts Filters, non-distinct projections, single hops
(not shortest paths, no path binding), correlated `[NOT] EXISTS` and its
decorrelated hash semi-join, with every expression deterministic
(`rand()`, `randomUUID()`, `timestamp()`, the `*.realtime/statement/
transaction` clocks and a temporal constructor that does not pin its instant
are not) and read-only subplans. The relationship list must be anonymous,
the `DISTINCT` must drop every other binding, and there is no pushed LIMIT
or looked-through sort. The operators above run unchanged: the hop's rows
are handed to its plan node when the operators above ask for it.

For a range from 0 or 1 the per-seed walk is the endpoint BFS (without the
cross-seed deduplication, since the keys may read the seed). For an exact
length of two (`*2..2`), which the BFS cannot serve (an endpoint first seen at
depth one may also end a trail of length two), every trail
`a -e1- y -e2- z` with `e1 != e2` and neither relationship one the row's
other pattern parts bound is enumerated over relationship identities only:
the same adjacency reads as the plain path (same order and multiplicity),
through middle nodes that exist, keeping each seed's first arrival at each
endpoint. Only the distinct endpoints are resolved and bound, with the
properties the statement reads. Seeds go 256 at a time.

### Two fixes to the 3.7 endpoint BFS

* The BFS claimed a node's slot in a level before the trail check. The walk
  back to the seed along the relationship it had left by claimed the seed's
  slot, and the valid return through a second relationship between the same
  two nodes was dropped: the seed was missing as its own endpoint, or came
  late, from another seed. The slot is now claimed after the trail check.
* Under a pushed LIMIT the BFS counted an endpoint once per seed that
  reached it, and could stop with fewer distinct rows than asked for.
  Emission is now deduplicated across seeds by endpoint id whenever the
  `DISTINCT` reads only the endpoint.

Undirected, the BFS proved the seed is its own endpoint only through two
relationships between the seed and one neighbour: a longer cycle back to
the seed (a triangle under `*1..3`) was pruned by the visited set, so
`MATCH (a)-[:R*1..3]-(f) RETURN DISTINCT f` missed `a` itself (3.7 too). When an undirected range of three hops or more has not emitted
the seed, it is now decided once per seed: a self-loop or two
relationships to one neighbour, or else a closed trail found by one
labelled BFS from the seed's neighbours in the graph without the seed (two
searches from different first relationships that meet, or reach each
other's start, within `max - 2` further hops). The seed is then emitted as
its own endpoint, its path the trail found (`namidb_traversal_shapes`
counts these as seed cycles). The 3.8 routes still take an undirected
range past two hops only when a Filter on the way drops the seed (`NOT a =
f`, `a <> f`).

`namidb_endpoint_distinct_total{route}` counts the statements each route
served: `bfs` (3.7 shape), `bfs_filtered`, `chain_bfs`, `chain_exact2`.

## Tolerant copies of filters on computed aliases (`NAMIDB_PUSHDOWN_COMPUTED`, default on)

A filter on an alias a `WITH` computes (`birthday` above) could not move
below the projection, so the hops and anti-joins under it ran on every row.
When every alias the conjunct reads is an identity binding or a computed one
whose definition is deterministic, the optimizer substitutes the
definitions and pushes a copy down as `__keep_on_error(<conjunct>)`: it drops
a row only when the conjunct is `false` or `null` there, and keeps it when
the evaluation raises (or yields another kind). The original filter stays
above the projection, unchanged, so a row the copy drops is one the original
would drop and a row on which the copy raises still reaches the original,
which raises as before. The copy descends like any conjunct (never across a
`DISTINCT` or an aggregate) and is placed once, however many optimizer rounds
run. No copy is placed when it would stop right above an `UNWIND` that binds
what it reads and the projection computes nothing but what the filter reads
(`UNWIND range(1, 1000000) AS i WITH i * 2 + 1 AS x WHERE x % 3 = 0`): there
it would filter no operator's input and only evaluate the conjunct a second
time on every row. When the projection also computes other values (`WITH i %
10 AS x, [i, toString(i)] AS l WHERE x = 0`), the copy is placed: it spares
computing them on the rows it drops. EXPLAIN shows it as `(prefilter) (...)`
on the Filter that holds it. `namidb_pushdown_computed_copies_total` counts the copies planned (a cached
plan counts once).

## Binary DISTINCT and grouping keys (`NAMIDB_ID_FINGERPRINTS`, default on)

`DISTINCT` and the streamed grouping identified each row or group by a
`String` built per row: node ids formatted as hyphenated hex, integers in
decimal, one temporary `String` per value. Keys are now bytes written into
one reused buffer: a tag per value, then the raw 16 bytes of a node id, the
8 bytes of an integer, one byte for a boolean; every other value appends its
`String` fingerprint, length-prefixed. Every part is self-delimiting, so two
keys are equal exactly when the values are equal under the old relation
(integers and floats stay distinct, `-0.0` equals `0.0`, nodes compare by
id). Sets and maps of keys hash with xxh3 seeded per process, so a key
already seen allocates nothing. A grouping still hands its groups out in the
old `String` order, built once per group at the end.
