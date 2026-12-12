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
