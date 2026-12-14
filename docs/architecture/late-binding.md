# Late binding across groupings and top-k (3.8)

`NAMIDB_LATE_BIND` (default on; `0` restores 3.7). Code:
`crates/namidb-query/src/exec/late_bind.rs`; the hooks are in
`walker::execute_inner_with_routing` and `walker::execute_topn_window`.

## The problem

An Expand binds its target with the properties the whole statement reads
(`projection_pushdown::required_node_properties`), on every row it
produces. LDBC Interactive 7 groups every like of a person's messages by
the liker and keeps each liker's latest like:

```
MATCH (person:Person {id: $personId})<-[:HAS_CREATOR]-(message:Message)<-[like:LIKES]-(liker:Person)
WITH liker, message, like.creationDate AS likeTime, person
ORDER BY likeTime DESC, toInteger(message.id) ASC
WITH liker, head(collect({msg: message, likeTime: likeTime})) AS latestLike, person
RETURN liker.id, liker.firstName, liker.lastName, latestLike.msg.content, ...
ORDER BY likeCreationDate DESC, toInteger(personId) ASC LIMIT 20
```

3.7 read every liker with `id`, `firstName` and `lastName`, and every
message whole (it is put in a map, which the projection analysis counts as a
whole-value use, so its `content` was decoded too), on every like row. Below
the grouping nothing reads more than the liker's identity and `message.id`.

## What changes

For each Expand target `x` on the plan's main chain (`Filter`, `Project`,
`Aggregate`, `TopN`, `Distinct`, `Expand`, `Unwind`, and `Apply` /
`SemiApply` through their input), the analysis follows every value that may
hold `x`'s node upward, with where the node sits in it: the alias, a group
key, a map key (`{msg: message}`), a list from `collect()` or a `FirstBy`
fold, `head()` / `last()` / an index of such a list, an `UNWIND` element.
Below the place it picks, each such value may be read only

* by identity: `=`, `<>`, `IN`, `IS [NOT] NULL`, `count()`, `id()` /
  `elementId()`, a group key, `DISTINCT`, the source of a further hop, a
  correlated subquery that reads it the same way;
* through property reads, which are then bound below.

Anything else (labels, `keys()`, `properties()`, the whole value handed to a
function or returned, a dynamic property, a write, a zero-length hop, a path)
ends the walk. Places to hydrate:

* above a grouping where the node is a group key or inside a `FirstBy`
  argument (one node per group; a `collect()` keeps every node, so it is not
  a place);
* above a top-k with a LIMIT;
* on the input of a top-k with a LIMIT whose keys read the node (it ranks
  the rows it holds after hydrating them; see below).

A top-k right above the node's own expansion with only Filters and plain
projections between is left to the paged and streamed routes
(`exec::rel_page`, `exec::stream_pipe`), which already bind only the window,
and a top-k over a trailing hop whose keys read only what is bound below the
hop to `optimize::topn_below_expand`, which ranks the hop's input first.
Of the places found, the highest one that reads no more properties than the
lowest is taken. `x` is then bound below it with only those properties (as
an id-only stub when there are none; its Expand still proves its labels or
existence), and the rows at the place are rewritten by one batched read of
the distinct nodes they hold, with the properties the plain path binds and
the full label set: the same value the plain path binds.

For Interactive 7: the liker is a stub below the grouping and is hydrated in
the rows the final top-k ranks (it sorts by `liker.id`); the message is
bound with `id` only (the sort key of the fold) and is hydrated whole inside
`latestLike` in the twenty returned rows.

### A top-k that hydrates the rows it ranks

The top-k reads its input materialised (its streamed and paged routes would
evaluate the keys on stubs). Before hydrating, when its leading keys read no
late node and the keys after them cannot raise (variables, parameters,
literals, property reads, `toInteger` / `toFloat` of those), the rows
strictly behind the `skip + limit`-th best leading-key value are left out:
they cannot reach the window. Rows tied on the leading keys stay, and the
order among the rest is decided as before (stable, ties by input position).
Interactive 5 ranks forums by `postCount DESC, forum.id ASC`, so only the
forums at or above the twentieth count are read.

The materialised input may hold at most 64 times the window (`skip +
limit`) and at least 16,384 rows. A larger input, or one that passes the
row cap or the memory budget, sends the top-k back to its 3.7 routes (a
bounded heap) with the analysis without late binding (kept with the plan
for that case). A top-k that falls back pays for the abandoned try, and
the row bound does not bound its memory well: an operator's rows are
counted when it hands them up, after it built them, so a try can grow far
past the bound, up to the memory budget. Measured on a test machine (test
profile, `MATCH (a)-[:K]->(b)-[:K]->(c) ... ORDER BY b.mid DESC, c.name
LIMIT 3`, one fallback each): about 30,000 two-hop rows, peak 22.8 MB
against 3.9 MB with late binding off and 55 ms against 32-36 ms, under a
32 MiB budget and under a 64 GiB one; about 100,000 rows, 34.5 MB
against 13.1 MB and 157 ms against 129 ms. On the LDBC SF1 Interactive
complex reads (20 official parameters each) nothing falls back. A byte
bound on the try (at most 8 MiB more charged than before it) was tried
and dropped: it counted 216 fallbacks over 280 IC statements on a fresh
server and made IC10 and IC11 slower (pass medians 57 -> 80 ms and 14.5 ->
27.6 ms). The charged total also counts storage reads and node values, not
only the try's rows (not broken down further). A limit set on the
statement's shared budget would also leak between the concurrent runs of a
correlated subquery. The bound is a row cap over every operator
of the input, so it does not apply when the input ends (through Filters and
plain projections) in a grouping or a `DISTINCT`, as in Interactive 5: no
3.7 route streams such an input into a heap, they all materialise it, so
the late route holds nothing more, and bounding it sent ic5 through the
fallback, which did the work twice (ic5 p50 461 -> 701 ms on the test machine before
this was seen). The 3.7 route starts from the budget as it
stood before the try, since the budget's refusal is sticky (a stop for
process memory pressure stands), so a statement the streamed route
answered is still answered (`namidb_late_bind_total{event="fallbacks"}`). The batched list route forgets a memory refusal the same way
before its serial loop answers a window.

## Exactness

* A stub answers every read allowed below the place as the node does: nodes
  compare, group and deduplicate by id, and an Expand reads only the source
  id.
* Properties read below the place are bound there as the plain path binds
  them; above it every value that may hold the node holds the node exactly
  as the plain path binds it.
* Hydration happens where the executor hands an operator's rows to the one
  above, which every route takes: no route consumes a grouping or a top-k
  from inside a larger fused shape. The factorised executor
  (`NAMIDB_FACTORIZE=1`) and the write executor use the analysis without
  late binding.
* Within one snapshot a proven node cannot vanish; if the read does not
  return it, the statement fails rather than answer with a stub.
* Only read-only plans without UNION, procedures, vector search, pattern
  lists or multiway joins, and only an alias that one Expand binds and
  nothing else rebinds.

## Observability

* `EXPLAIN` adds one footer line per late alias, for example
  `# late binding: liker bound as an id-only stub below TopN, hydrated in the rows it ranks (firstName, id, lastName)`.
* `namidb_late_bind_total{event="hydrations"|"nodes"|"rows"|"pruned"|"fallbacks"}`.
  Late hydrations are also counted in `namidb_expand_hydrated_nodes_total`,
  where the Expand would have counted them.

## Measured (3.8, test machine, LDBC SF1 subset with posts and comments)

Release builds, server pinned to 30 cores of a shared 96-core arm64 host,
the first 10 official parameters, base = the build before late binding.

| statement | warm, file store (median) | first run, store +20 ms per request (sum of 5 parameters x 2 rounds) | repeated runs, store +20 ms (median) |
|---|---|---|---|
| Interactive 2 | 144 -> 106 ms | 46.9 -> 46.4 s | 20.2 -> 20.3 ms |
| Interactive 4 | 14.0 -> 14.5 ms | 2.76 -> 2.77 s | 21.3 -> 22.5 ms |
| Interactive 5 | 780 -> 777 ms | 86.8 -> 64.8 s | 1,243 -> 1,304 ms |
| Interactive 7 | 31.1 -> 25.2 ms | 15.8 -> 13.7 s | 136 -> 76 ms |
| Interactive 10 | 124 -> 120 ms | 35.4 -> 37.0 s | 531 -> 270 ms |
| Interactive 11 | 23.6 -> 17.5 ms | 1.19 -> 0.81 s | 18.6 -> 14.1 ms |

Interactive 1, 6, 12 and 14 are unchanged, and every statement with
`NAMIDB_LATE_BIND=0` is within noise of the base. The answers of all 210
statement x parameter pairs of Interactive 1-14 and Short 1-7 are the same.
The one cost: a hydration is a read that depends on the operator below it,
so on a store with request latency a statement whose late nodes miss the
cache pays one more dependent request (Interactive 5's twenty ranked
forums: about 5% of its repeated-run time on the +20 ms store).
