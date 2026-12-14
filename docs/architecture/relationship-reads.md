# Relationship predicates and values on the adjacency read (3.8)

`MATCH (friend)<-[m:HAS_MEMBER]-(forum) WHERE m.joinDate > $minDate`
(LDBC Interactive 5), `MATCH (p)-[w:WORK_AT]->(c) WHERE w.workFrom < $year`
(Interactive 11) and every application query of the form `WHERE r.prop ...`
used to read each relationship with its whole property map, resolve and bind
its far node, build a row, and only then let the `Filter` above drop most of
those rows. Two changes cut that work. Neither changes an answer, its order,
or an error; both are decided once per `Expand` from the plan.

## Projection (`NAMIDB_REL_PROJECTION`, default on)

A relationship variable the statement reads only as `r.key` (or by identity:
`id(r)`, `elementId(r)`, `count(r)`, a bare `DELETE r`) is read with only those
keys. The analysis is the one that projects node bindings
(`optimize::projection_pushdown::required_node_properties`): any use of the
variable as a whole keeps every property — `RETURN r`, `properties(r)`,
`keys(r)`, `r{.*}`, `type(r)`, `startNode(r)` / `endNode(r)`, a comparison of
`r`, `WITH r`, `collect(r)`, a `SET` / `REMOVE` on it, a subquery or procedure
argument. A path binding and a variable-length relationship list are always
read whole.

The storage read takes an `EdgeProjection`
(`Snapshot::out_edges_via_sst_projected`, `in_edges_via_sst_projected`,
`batch_edge_lookup_via_sst_projected`): it loads only the declared property
streams it keeps, fills only the kept keys from the decoded overflow pages
(a shredded page reads only those columns; a page kept as maps clones only
those values), and keeps the reserved parallel-relationship property until
the row's relationships are expanded. The views are those of the whole read,
in the same order, with fewer properties. The exact-pair probe of an
Expand-Into reads the row whole and the projection is applied after.

## Prefilter (`NAMIDB_REL_PREFILTER`, default on)

The leading run of `Filter`s right above a single-hop, non-`OPTIONAL` `Expand`
whose predicates read the relationship only as `r.key` — with literals,
parameters and deterministic functions, never `r._id` — is evaluated on each
relationship as soon as it is read, before its far node is resolved. A
relationship whose predicates are not all `true` is dropped there. One whose
evaluation raises an error is kept, so the `Filter`, which stays in the plan
and runs again on the rows left, raises it as before. Only a prefix of the
`Filter`s is pushed, so no `Filter` below a pushed one could have raised an
error on a dropped row. `OPTIONAL` hops are not filtered (the `Filter` above
may keep a padded row). The predicates are compiled as the endpoint
prefilter's (`exec::endpoint_prefilter`): comparisons, `IN` and
`IS [NOT] NULL` against constants decided on the stored values with the
comparison functions `evaluate` uses; anything else through `evaluate` on a
scratch binding holding exactly the relationship's values of the keys read.

Routes that apply both: the row `Expand`, the streamed pipeline
(`exec::stream_pipe`), the fused expand aggregate and the columnar aggregate
(`exec::col_agg`, the route of `WITH forum, collect(friend)` in
Interactive 5). Other routes read relationships as in 3.7.

## Metrics

- `namidb_rel_prefilter_edges_total{outcome="kept"|"dropped"}`: relationships
  the pushed predicates decided.
- `namidb_rel_projection_expands_total`: `Expand`s that read their
  relationships projected.

## Where a warm relationship-property read spends its time (3.8, Q11)

A hop that reads a relationship property (`[w:WORK_AT]` with `w.workFrom` in
LDBC Interactive 11, `[l:LIKES]` with `l.creationDate` in Interactive 7)
cannot use the in-memory CSR adjacency, which holds only the far node ids: it
looks the source keys up in the edge SSTs (`batch_edge_lookup_via_sst_projected`
→ `PagedEdgeReader::lookup_many`). Even with every page in the RAM range cache,
each lookup re-verifies the 64 KiB checksum pages it touches (`xxh3_64`) and
builds the range-cache key of each page read, because the cache hands out
bytes, not verified pages. A sampling profile of the warm statement on SF1
(30 cores, file store) put the SST lookups at 24-29% of the statement, of which
checksum verification is 2.4% (ic11) and 4.3% (ic7) and the cache key and
lookup 2.7% and 5.2%. Skipping the verification (an experiment, not shipped)
saved 0.4-0.7 ms of ic11's 14 ms and 0.6-1.1 ms of ic7's 14 ms (two builds,
two rounds each).

This is the remaining structural gap to Neo4j on these two queries (test-machine
measurement, Neo4j 2026.10.2 over HTTP on the same cores: ic7 12.3 ms, ic11
10.7 ms p50, against 14.7 ms and 13.7 ms in 3.8): Neo4j reads a relationship's
properties from a fixed-size record in its page cache with no per-read
checksum, while NamiDB's relationship properties live in immutable,
checksummed SST pages behind a cache keyed by object and range. Closing it
needs a verified-page tier (the range cache remembering that a page was
verified, or a bounded per-reader memo of verified pages, accounted as a
cache tier) and relationship properties carried next to the CSR adjacency;
both are left for a later release. The other half of the difference is
per-row work in the executor (binding maps, row values and the reference
counts they copy), which 3.8 trims but does not remove.

A second measurement on the same machine (full LDBC SF1, the first 20
official parameters, warm, NamiDB pinned to 12 cores and Neo4j to 14, each
over HTTP and over Bolt with the Neo4j 5.28 Python driver) puts 3.8 at
ic7 16.7 ms and ic11 14.9 ms p50 against Neo4j's 12.3-12.5 ms and
12.8-13.0 ms: per parameter 1.33-1.36x and 1.11x Neo4j's time, behind on
every parameter. The first measurement gave NamiDB 30 cores.

## Interactive 4 (3.8)

Interactive 4 (`(person)-[:KNOWS]-(friend)<-[:HAS_CREATOR]-(post:Post)
-[:HAS_TAG]->(tag)`, `WITH DISTINCT tag, post`, two `CASE` sums per tag,
top 10) reads no relationship property, so the gap above does not explain it,
and it was not counted among the queries behind Neo4j until 3.8. On the
machine (setup as above) it is about level with Neo4j on the pooled median and
behind on the heavy parameters: 3.8 7.6 ms p50 against Neo4j's 7.4 ms over
HTTP and 7.3 ms over Bolt, per parameter 1.04x (HTTP) and 1.06x (Bolt) at the
median, from 0.85x to 1.27x, ahead on 9 of 20 parameters over HTTP; the
heaviest parameters take 10.8-11.1 ms against Neo4j's 8.7-9.0 ms. NamiDB over
Bolt was about 4% slower than over HTTP on this statement. (Neo4j was measured
in a separate session; the same NamiDB build moved by up to 10% between
sessions on the shared test machine.)

A sampling profile of the warm statement (frame-pointer build of 3.8 before
the change below, 20 s) puts
80% of it in the columnar grouping route (`col_agg::Run::expand`): 24% binds
the `Post` endpoints (cached node views, the label proof that drops the
`Comment`s `HAS_CREATOR` also reaches, one shared row value per post), 28%
evaluates the `DISTINCT` key and the two `CASE` expressions row by row through
the expression tree, 13% folds the sums, and about 10% is atomic increments
and decrements, mostly the reference counts of the shared node values (out
of line on the arm64 build). 3.8 changes two hash sets on this route
from SipHash to the node-id hasher and to xxh3 (the endpoints a hop proved
lack the target label, and the `DISTINCT` keys): ic4 5% faster per parameter
(faster on 20 of 20), ic4's `DISTINCT` stage alone 3%, other statements
unchanged. What remains is per-row work in the executor: NamiDB binds a
reference-counted value per post and evaluates expression trees row by row,
where Neo4j's slotted runtime carries node ids in fixed slots and reads only
the property a row asks for. Closing that needs a vectorised expression path
(or id-only rows hydrated per property) in the grouping route, a larger
executor change left for a later release; no storage change is involved.
