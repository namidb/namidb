# Object-native storage contract

## Decision

NamiDB can serve a ten-million-node property graph, vector search, and full
text search with object storage as the durable source of truth and without
keeping an `O(corpus)` data structure in DRAM. It cannot, and does not claim
to, run with literally zero memory. Query state, decoded pages, result heaps,
network buffers, the active write batch, and a small amount of routing
metadata must be resident while work is in flight.

The production contract is therefore:

- R2/S3 contains every durable WAL, manifest, graph, vector, text, and
  secondary-index artifact.
- Local NVMe and RAM contain only reconstructible, byte-bounded cache entries
  and bounded transient workspaces.
- A cold query is valid without preloading a namespace. It performs immutable,
  generation-pinned range reads and may be slower than a warm query.
- No reader, builder, flush, or compaction path may materialize the corpus,
  all vectors, all postings, all edges, or all index values in memory.
- A configured bound is enforced before allocation. Exceeding it returns a
  deterministic error or applies backpressure; it never silently drops an
  accelerator and falls back to an `O(N)` scan.

This is the same broad separation used by object-native search systems:
durable blob storage, a local SSD cache for locality, and memory for the
hottest pages and active query state. Turbopuffer publicly describes direct
small range reads on a cold namespace and RAM/NVMe as caches rather than the
authoritative database.[^tpuf-architecture]

## Why the physical indexes differ

One object layout is not optimal for all three workloads.

### Vectors

Graph ANN structures are excellent when their navigation graph is local, but
each dependent hop can become another high-latency object-store request.
NamiDB's object-native vector format instead uses a bounded hierarchical
centroid/routing layer and independently range-readable cluster pages:

1. descend the centroid hierarchy, reading at most one bounded batch per
   visited level;
2. select clusters, incorporating cluster-level attribute summaries;
3. fetch selected cluster pages in one bounded parallel batch;
4. apply exact row-level native filters and score compact per-row
   representations while decoding;
5. fetch full-precision vectors only for a bounded candidate set and rerank it
   with the requested metric;
6. widen deterministically when stale Search-LSM candidates or selective
   filters underfill `k`.

SPANN separates a small centroid structure from large posting lists on
secondary storage.[^spann] SPFresh adds local partition split/merge and
boundary reassignment so updates do not require recurring global
rebuilds.[^spfresh] Those are the relevant ideas; NamiDB's on-disk wire,
manifest lineage, and update reconciliation remain NamiDB-specific.

Turbopuffer's 2026 ANN v3 description independently reinforces the same
hierarchical-clustering and approximation/refinement shape: hierarchy bounds
cold object-store round trips, compact vectors narrow the candidates, and
full-precision vectors are fetched only for exact reranking.[^tpuf-ann-v3]
Since 3.5.2, a base also carries a RaBitQ navigation tier (one bit per
rotated dimension).[^rabitq] It is an optional section of the same base
object; the section's layout and compatibility rules are in
[storage-format.md](storage-format.md). The int8 navigation pages stay in
the base, so older releases and bases built before 3.5.2 keep serving
through them.

#### RaBitQ navigation tier

Per page, each row is coded against the page's center, the dequantized leaf
centroid scaled by a per-page least-squares factor. The residual is rotated
by a seeded randomized Hadamard transform (four rounds of sign flips, a
permutation and a blockwise normalized Walsh-Hadamard transform; the
dimension is padded to a multiple of 64) and stored as its sign bits plus
three `f32` factors. Cosine rows and queries are normalized first.

Up to 3.7 a query rotated `q - c` once per probed page and scored every row
of the page from a 256-entry `f32` lookup table per code byte. Since 3.8
(`NAMIDB_VECTOR_FASTSCAN`, on by default) the rotation's linearity is used:
`P(q - c) = Pq - Pc`, so the query is rotated once per search and each page
contributes its rotated center `Pc`. A page is decoded once into a scan page
(code block checksummed, codes transposed into blocks of 32 rows, factors as
`f32`, `Pc`) and kept in the cache tier `vector_scan_pages`
(`NAMIDB_VECTOR_SCAN_CACHE_BYTES`, default a sixteenth of
`NAMIDB_CACHE_MAX_BYTES`, in addition to it; clock eviction across readers,
emptied by the memory guard), so a resident page costs neither a range-cache
lookup nor a CRC per query. A page the tier cannot hold is scanned the 3.7
way: decoding it for a single search costs more than the scan saves. Per page the query builds 16-entry tables per
4-bit group of `P(q - c)`, exactly (`f32`) and quantized to bytes; the
quantized tables score 32 rows at a time with byte shuffles (`tbl` on
aarch64, `vpshufb` on x86-64 when the CPU has AVX2, chosen at run time; a
portable loop otherwise; all three return the same sums). The quantization
error has a computed bound per page, and a row is skipped only when its
quantized estimate cannot reach `τ` even with that bound added; every other
row is scored from the exact table. Skipped rows are rows the exact table
rejects too, so the candidates and their estimates are those of the exact
table, and the bound below is unchanged (no widening). The RaBitQ estimator is
unbiased, and its error is bounded by `ε0 · |r| · sqrt(1 - α²) / α ·
|q - c| / sqrt(D - 1)` with confidence set by `ε0` (1.9 by default:
about 94% per pair; the unit tests check the observed failure rate of
every metric at 128, 1,024 and 1,536 dimensions). Candidate selection is
driven by that bound: `τ` is the `k`-th largest lower bound seen, and a row
stays a candidate while its upper bound reaches `τ`. The candidates
(capped at 8 × the int8 re-rank budget, keeping the highest estimates) are
re-ranked with exact `f32` rows read from the raw exact pages, so the
returned scores are exact. Native filters apply before `k`, from per-page
filter blocks that only filtered queries read.

The re-rank runs in two waves. The best `rerank_factor · k` estimates (80
for `k = 10`) are re-ranked first; their exact scores give a `k`-th best
quality far tighter than `τ`, and a remaining candidate is read only while
its upper bound still reaches it (the same bound that admitted it). The
first wave is also a safety net: the code bound is probabilistic (a few rows
in a hundred fall outside it at `ε0 = 1.9`), and a row of the first wave is
read whether or not its bound holds. 3.8 measured smaller first waves
(`NAMIDB_VECTOR_RERANK_FIRST=half|bound`): at `k = 100` on a synthetic
200k × 768 set `bound` re-ranks 425 rows instead of 799, with recall@k
0.1-0.5% lower. On the real Cohere 200k × 768 set `half` (the best `4k`
estimates plus the bound-reaching candidates, for `k >= 32`) re-ranks 423
rows instead of 676 at `k = 100` for recall@100 0.966 instead of 0.967.
An earlier 3.8 build made `half` the default; the release verification measured it
less accurate than 3.7.0 (through the server over one Cohere 200k index,
recall@100 0.9667 at `k = 100` against 3.7.0's 0.9682; over the first
20,000 rows the exact top 32 for 91 % of queries against 99.7 %; on a
40,000-row 8-dimension store it missed neighbours at `k >= 32` that 3.7.0
returns), so 3.8.0 keeps 3.7's `8k` first wave by default and `half` is
opt-in. A page
stored at exactly the raw-frame length of its rows is read as raw without
first reading its frame header; every row is checked against its code, and
a page whose rows do not check out is re-read whole. Since 3.8 a re-ranked
row is scored in one pass: its exact score and the quality the bound is
compared with come from the same sums, in the same order as before (so the
same bits), and the check against its code sums in four lanes without a
division per coordinate. The four-lane `f64` loops (the page's `Pq - Pc`
and its sums, the row check) run with NEON on aarch64 and with AVX2 on
x86-64 CPUs that have it, chosen at run time; they add the same lanes in
the same order as the portable loop and fuse no multiply-add, so every CPU
returns the same bits.

A base with the section probed at least 128 leaf pages in 3.7 (`ef / 4`
above that; below `ef = 64` the same floor, unless the opt-in
`NAMIDB_VECTOR_EF_NARROWS_PROBE=1` shrinks it in proportion, so `ef: 16`
probes 32 pages; `NAMIDB_VECTOR_PROBE_FLOOR_ROWS` replaces the page floor
with a floor in rows), twice the int8 floor, because a probed page costs a 140-byte code row
per row instead of a 1,044-byte int8 row. 3.8.0 keeps that floor for every
`k` and every `ef` by default. 3.8 measured an opt-in alternative
(`NAMIDB_VECTOR_PROBE_FLOOR_ROWS=fast`) for a search for fewer than 32
neighbours: a floor in rows, 28,000 rows of the
nearest leaves at `ef = 64`, scaled with `ef` and never wider than the
128-page floor, calibrated on the real Cohere 200k × 768 set (1,000 queries,
exact top-100) against recall@10 at `k = 10`: 3.7's floor probed 39.9k rows
for recall@10 0.984 at `k = 10`; 28k rows give 0.971 at `k = 10` and recall@20
0.964 at `k = 20`. A search for 32 or more neighbours keeps the 128-page
width, because 28k rows cut recall@k to 0.953 at `k = 50` (0.973 at the 3.7
width with the `half` first wave; recall@100 0.965 at `k = 100`). The Neo4j
HNSW index measured 0.955 recall@10 and 0.942 recall@100 on the same set in
a three-node load test of 3.7.0. Single thread, warm p50 (`rabitq-eval`, test machine), 3.7's
probe and wave against `fast` with `half`: 1.08 to 0.87-0.88 ms at `k = 10`,
2.20 to 1.61-1.63 ms at `k = 50`, 3.44 to 2.35-2.39 ms at `k = 100`. It is
not the default because it answers less accurately than 3.7.0 (recall@10 at
`k = 10` 0.970 against 3.7.0's 0.983 through the server over one index), and
it does not probe whole a store of more than 28,000 rows in at most 128
leaves, which the page floor probes whole.
Measured under a simulated 30 ms object store, 200 queries, `k = 10` (3.7
floor):

| Set | Tier, pages probed | overlap@10 | Re-ranked rows, mean / p95 | Warm p50 | Cold p50 |
| --- | --- | ---: | ---: | ---: | ---: |
| 386k × 1024 production-shaped | int8, 64 | 0.984 | 80 / 80 | 7.4 ms | 305 ms |
| | RaBitQ, 128 | 0.987 | 119 / 323 | 13.7 ms | 342 ms |
| 400k × 1024 anisotropic, near-duplicates | int8, 64 | 0.938 | 80 / 80 | 16.0 ms | 473 ms |
| | RaBitQ, 128 | 0.976 | 53 / 80 | 17.0 ms | 339 ms |

The cold column reads the code blocks from the store. When a namespace
opens, the server's metadata prefetch also warms each opened base's code,
id and filter blocks into the range cache (within half of its RAM budget):
the section stores them contiguously, so they arrive in 8 MiB ranged reads
(about 190 requests and 1.1 s for the 110 MB of the first set, instead of a
request per page), and a query then reads only its re-rank rows.

#### Memory per million vectors

| Per 1M vectors | 1,024-d | 1,536-d |
| --- | ---: | ---: |
| RaBitQ code tier (codes + factors, `D/8 + 12` B/row) | 140 MB | 204 MB |
| int8 navigation tier it replaces (`D + 20` B/row) | 1,044 MB | 1,556 MB |
| Reader metadata (centroid tree, page and section directories) | 6–22 MB | 9–33 MB |
| Resident for warm navigation (code tier + metadata) | 146–162 MB | 213–237 MB |
| Whole base object (exact `f32`, int8 pages, section, footer) | ~5.32 GB | ~7.9 GB |

Reader metadata depends on rows per page: 22 MB per million vectors with
pages of about 80 rows (the 386k namespace above), 6 MB with pages of
about 270 rows (a 1M-row synthetic set).

The code tier is not pinned. Code blocks are read through the same range
source as every other block, and the immutable object-range cache keys
them by their exact ranges. Their bytes therefore count against
`NAMIDB_CACHE_MAX_BYTES` (the RAM page cache inside it) and are evicted
like any cached range. A namespace whose code tier fits comfortably in the
page cache serves warm probes from RAM; a larger one degrades to reading
code blocks from the object store, which is still about 1/7.5 of the bytes
int8 navigation reads. The decoded section directory (56 bytes per page) is
part of the reader metadata, which the open-reader cache weighs against
its search-index share of the same budget. During a build, the section directory counts toward
`NAMIDB_INDEX_BUILD_MEMORY_BYTES` and the encoded page blocks are spooled
to the build scratch directory, not held in memory.

`VectorV5Reader::prefetch_resident_codes(max_bytes)` reads every code
block of a base into the cache after a namespace opens, and does nothing
when the code tier is larger than the share it is given.

Native filtering is part of candidate generation, not a post-filter. Each
filterable value has both cluster-level summaries and exact local bitmaps.
This lets the planner skip irrelevant clusters and still return `k` matching
rows when they exist. The address model is `(cluster, local ordinal)`, matching
the central idea in object-native filtered ANN designs.[^tpuf-filtering]

### Full text

Full text uses a sparse term dictionary and independently checksummed,
compressed posting blocks. Blocks have a target posting count rather than
being tied to vector clusters. This avoids thousands of tiny objects/ranges
for Zipfian vocabularies; fixed-size posting blocks are also the direction
reported by Turbopuffer's second-generation FTS design.[^tpuf-fts]

Every block carries enough impact metadata for a resumable Block-Max
WAND/MaxScore cursor. Snapshot-wide `N`, total document length, and signed
per-term document-frequency deltas are reconciled before scoring; using
segment-local IDF would change ranking after every incremental update. Until
an unseen-score upper bound proves safe early termination, the implementation
must use an exact exhaustive fallback rather than return an approximate BM25
ordering. WAND/MaxScore and auxiliary document-length data are established
inverted-index techniques.[^pisa]

The canonical target is 256 postings per normal block, with explicit byte
limits for pathological positions. Delta coding is required; SIMD bitpacking
is a performance optimization that may replace the scalar codec without
changing term/block boundaries or BM25 results. This mirrors the fixed
128–512 posting envelope described for Turbopuffer FTS v2 while keeping
NamiDB's checksum and Search-LSM contracts independent.[^tpuf-fts]

Positions are stored for phrase queries. Prefix expansion is deterministic
and bounded. Builders external-sort occurrences and stream positions,
postings, term entries, dictionaries, and filters through temporary files;
one common term or one large document cannot create an unbounded `Vec`.

### Property graph

Nodes are row-grouped Parquet plus range-readable exact-node, label, unique,
equality, and ordered-property sidecars. Edges are chunked ordered adjacency
in both directions (CSR and CSC semantics), with:

- paged topology, offsets, LSNs, and tombstones;
- exact `(source, type, destination)` point lookup;
- separately addressable property records;
- checksummed pages and a footer bound to the immutable object generation.

GraphAr likewise chunks vertices and edges, supports source- and
destination-aligned adjacency, and separates property groups so irrelevant
columns need not be read.[^graphar] NamiDB uses that physical principle, but
retains its own transactional LSN and tombstone semantics.

High degree is not a license to build a full in-memory adjacency cache. Normal
traversal merges sorted paged SST slices with the bounded memtable delta. A CSR
cache remains an explicit latency optimization, disabled in the low-memory
profile and charged to the process-wide cache budget when enabled.

## Incremental consistency: Search-LSM

Every committed node mutation receives one monotonically ordered search event.
Vector and text indexes contain an immutable base plus bounded immutable delta
segments. A segment stores:

- its exact event ranges and node-SST coverage;
- a sorted version table of `(NodeId, LSN, operation, fingerprint, ordinal)`;
- complete after-images or explicit suppress/tombstone records;
- exact before/after statistic deltas;
- complete native-filter postings;
- a footer bound to catalog signature, generation, segment reference, and
  content hashes.

A query probes version tables newest-to-oldest in batches and accepts only the
snapshot winner for a `NodeId`. Stale ANN or BM25 candidates are discarded and
the segment cursors widen until `k` live winners are proven or every source is
exhausted. Equal-LSN disagreement is corruption, not an arbitrary tie break.

Flush publishes node data, search deltas (or a proven-empty range), and the
next manifest in one CAS. Search compaction consolidates deltas or rebuilds a
base using external runs. A hard live-segment limit applies write
backpressure, so query read amplification cannot grow without bound.

## Memory hierarchy and accounting

The memory limit is a composition of explicit pools, not one optimistic cache
number:

```text
total process ceiling
  ├─ retained object/page/decoded caches
  │    ├─ RAM pages
  │    ├─ cache metadata and admission rules
  │    ├─ optional node views
  │    └─ optional adjacency pages/CSR
  ├─ concurrent search workspace
  ├─ Bolt frame/decode headroom
  ├─ active memtable and transaction
  ├─ one flush or compaction build chunk
  └─ runtime/allocator/native-library reserve
```

`NAMIDB_CACHE_MAX_BYTES` bounds retained caches, including their deep payload
and metadata. It does not mean RSS. `NAMIDB_MEMORY_MAX_BYTES` is the independent
RSS/working-set admission ceiling. The watchdog clears reconstructible caches
at pressure, rejects new work at the hard limit, and never treats `flush` as
memory-free: flush and compaction have their own serialization and workspace
gates.

### Elastic cache budget (3.8)

The plan in `cache_budget` gives each tier a fixed share of
`NAMIDB_CACHE_MAX_BYTES`. A workload rarely needs every tier at once: in a
full-text load test, 17 GiB of the 24 GiB cache maximum sat idle, most of it in the empty node-view and CSR shares, while the
range tier was full. Since 3.8 a governor
thread (`cache_governor`) lets four tiers lend and borrow inside the same sum:
the RAM tier of the range cache (resized through the same lock and capacity
word as the NVMe index reservation), decoded full-text blocks, node views
(on a replica, its followers' private caches) and CSR adjacency.

Every second (`NAMIDB_CACHE_REBALANCE_MS`) a tier is hungry when it holds at
least 90 % of its capacity and missed at least `max(16, lookups / 100)`
lookups since the last tick (16 when it is below its planned share), or when
it refused a CSR that fits its planned share (its demand). A hungry tier
below its planned share borrows first; otherwise the hungry tier with the
highest miss cost (misses times a fixed weight: 8 for a range page, 4 for a
CSR, 1 for a decode) does. It gets up to 2 % of the cache maximum, from, in
order: bytes no tier holds (given up by idle decay); when it is below its
planned share, the bytes of tiers above theirs, evicting if need be; the free
room of the other tiers, never below a tier's floor of a quarter of its share
or below its demand. A lender keeps the capacity its entries would fill to
85 % at their peak of the last 30 s (or of two dead-generation sweep
periods, when `NAMIDB_NODE_CACHE_DEAD_SWEEP_SECS` is above 15), below the
90 % that makes a tier full,
so lending alone never makes a lender hungry again (it takes a share back
only when its entries grow); the window spans several dead-generation
sweeps, so a tier whose use saw-tooths (superseded node views dropped every
5 s) is not lent out on each dip. The sum of the targets never exceeds the
sum of the shares. A lender whose entries grow to fill what it kept and that
starts missing takes its share back through the second rule, only what
brings its fill back to 85 % (at most a step; a refused CSR takes what it
needs), so what it takes back is not lent again on the next tick; nothing
else moves, so the system settles instead of oscillating. Targets are reported as the tiers' capacities and as
`namidb_cache_tier_target_bytes`.

Idle ageing (`NAMIDB_CACHE_IDLE_SECS`, 900 s): node views, decoded text blocks
and CSRs carry the epoch of their last use, and a sweep every quarter period
evicts those unused for the whole period while the tier holds more than its
floor. The range RAM tier cannot stamp entries, so once per period its target
drops by a tenth of its share (to its floor) while it missed at most one
lookup in a thousand; the bytes go to the unassigned pool.

Node views are keyed by the logical node-data generation. A node commit moves
later snapshots to a higher one, so every older view is dead once the
snapshots that were open finish, but 3.7 kept them until capacity eviction. A
sweep every `NAMIDB_NODE_CACHE_DEAD_SWEEP_SECS` (5 s) drops the views whose
generation is below the highest one the previous sweep saw for the same
namespace (writer and flushed-corpus generations apart); a snapshot still open
one interval later re-reads what it needs.

Under memory pressure the watchdog first sheds part of these tiers (the least
valuable first, at most half of each, `namidb_memory_reclaim_passes_total
{outcome="shed"}`) and clears every cache only when that is not enough.

A replica process (`--role replica`) creates no process-wide node-view cache:
its followers' private caches divide the node-view share between them, inside
the maximum, instead of each taking a share on top of it (`replica_node_views`
reports `budget="cache_max"` there). Id-only search (`RETURN node.id`) still
reads whole records into the node views: the projected route declines top-k
hit sets (a sparse read of 10-40 rows is cheaper than their property pages),
so `NAMIDB_SEARCH_HYDRATE_PROJECTED=1`, which tries it first, is opt-in; on a
replica those views now stay inside the cache maximum.

### Search workspace (3.8)

Every object-native search reserves its transient memory (compressed ranges,
decoded pages, candidate heaps) from one process-wide byte pool,
`NAMIDB_SEARCH_WORKSPACE_MAX_BYTES`, before it reads. A reservation has two
parts:

- **Required bytes**: one page of each kind (navigation codes, an exact
  re-rank page), the posting cursors' current blocks and read-ahead windows,
  the smallest MaxScore fetch round (1 MiB), candidate heaps and filters. They
  are reserved through a fair FIFO semaphore and may wait, up to the
  statement's deadline (then `Timeout`) or until it is cancelled.
- **Read-ahead**: navigation batches and re-rank waves beyond one page, VG6
  scan waves beyond one page, MaxScore fetch rounds beyond 1 MiB and the first
  posting round. It is taken only from workspace that is free at that moment,
  never waited for, and never from the pool's last planning share
  (`capacity / (2 x CPUs, at least 4)`), so the next search finds room for
  its required bytes. The segments one index search reads at once
  (`search.vector`, `search.bm25`, each leg of `search.hybrid`) hold at most
  one planning share of read-ahead together. A search granted less runs
  smaller batches; batch sizes change how many pages one store round trip
  fetches, never which pages are scored, so results are identical.

`NAMIDB_SEARCH_READAHEAD_WAIT=1` restores 3.7, where a search waited for its
read-ahead too: with a few concurrent hybrid searches on a 2-CPU engine
(256 MiB pool, about 110 MiB wanted per hybrid) most of them queued behind
each other's read-ahead. Metrics: `namidb_search_workspace_readahead_trimmed_total`,
`namidb_search_workspace_readahead_bytes_total{kind="wanted"|"granted"}`,
`namidb_search_workspace_wait_seconds` (a histogram of the waits for required
bytes) and `namidb_search_hybrid_seconds{part="dense"|"sparse"|"hydrate"|"total"}`.

The persistent range cache is keyed by namespace, immutable path, generation
token, and canonical page range. A reader performs one `HEAD`, pins ETag,
version, or create-only identity, and sends that precondition with every
bounded range request. RAM and NVMe eviction never affects correctness.

Sizing of the range cache (3.8). Its RAM side is the range-page assignment
inside `NAMIDB_CACHE_MAX_BYTES` (by default at least a quarter of the
maximum). With an NVMe tier, that assignment also holds Foyer's two write
buffers and the RAM of Foyer's persistent hash index, about 128 bytes per
device entry. 3.7 reserved the index for a device full of its smallest
entries, whatever the device held: a 3.4 TB device took 6.7 GB of a 15.4 GB
assignment while it held 28 GB, and the graph pages that no longer fitted
in RAM were read again from the object store. 3.8 reserves what the index
holds (the entry count or the measured tables, plus a quarter, plus 64 MiB
of headroom) and resizes the RAM tier as the device fills, never past the
full-device bound; at start, a device whose full bound and buffers would
take more than half of the assignment is lowered to that half. The RAM tier
evicts with S3-FIFO (a hit is a shared lock and a counter bump instead of
an LRU move under the shard's write lock) over 64 shards.

How the counters read (3.8). A read too small for the device (a node record,
a 4 KiB index page) is backed by the device-sized span around it; when the
span is on the device, the read is a `disk_hit`. 3.7 counted such a read as
a miss and an object-store fetch, so `namidb_range_cache_lookups_total
{outcome="disk_hit"}` stayed 0 while the device answered about half of the
misses, and `namidb_range_cache_remote_fetches_total` (23,798 in one 40 s
graph run) was twice the object-store reads (12,250). Now a remote fetch is
one object-store read: a read that joins a span or a coalesced run another
read is fetching is a miss but not a fetch of its own, and a lookup is
counted once even when a coalesced read probes before it reads through.

Small reads on the NVMe tier (3.8). Device entries are at least 64 KiB, so
posting blocks (about 5 KB), vector re-rank pages (16 KiB), index pages and
node records live in the RAM tier only. Each object is therefore cut into
device extents at fixed offsets: `NAMIDB_NVME_CACHE_EXTENT_BYTES` long
(default 64 KiB, never below the device's smallest entry), the last one also
taking the object's tail. A small read that misses RAM looks up the
extent(s) that hold it on the device; the device read does not admit the
extent to the RAM tier, and only the small entry itself is kept there. A
store read of small entries (a coalesced posting-block span, a fine-page
run, an exact read) is widened to extent boundaries, at most one extent on
each side, and the extents that hold the requested entries are written to
the device only. Every reader of a byte uses one device key for it. 3.7
backed only exact small reads, with spans widened around each read (a read
that crossed a 64 KiB boundary got a 128 KiB span holding the same bytes as
two 64 KiB ones), read each device span through the RAM tier (evicting
resident small entries for bytes that were dropped right after), and never
used the device for coalesced posting-block or fine-page reads, so those
went back to the object store after every RAM eviction and every restart.
`NAMIDB_NVME_CACHE_SMALL_ENTRY_EXTENTS=off` restores 3.7;
`namidb_range_cache_extent_lookups_total{outcome}` counts the lookups.

Restarts keep the device (3.8). Foyer's block engine took an entry's
sequence number before handing the entry to its flusher, so two threads
could deliver entries to a block out of sequence order. Recovery stops
reading a block at the first entry whose sequence is lower than the one
before it (that is how it recognises the stale tail of a reused block), so
every entry written after such a pair was lost on restart: in a test with
eight threads writing 192 entries, 18 to 110 of them were gone after each
of 40 restarts. The vendored foyer-storage takes the sequence and submits
under one lock per flusher; the same test lost none in 80 restarts.

## Ten-million-node deployment envelope

Capacity depends more on embeddings, edge density, indexed text, and
concurrency than on node count alone. For planning, calculate durable data
before choosing compute:

```text
raw vector bytes = vector_count × dimensions × bytes_per_component
raw endpoint bytes = edge_count × 32
text/posting bytes = corpus-dependent; measure on a representative sample
object-store reserve >= live artifacts + compaction output + WAL + migration
local scratch >= largest compaction input/output working set
```

For ten million 1,024-dimensional `f32` vectors, raw vectors alone are about
40.96 GB decimal (38.15 GiB), before IDs, filters, routing, and checksums. Int8
payloads are about one quarter of that, with a recall/precision trade-off that
must pass the workload gate. The graph may be much smaller or much larger than
the vectors depending on edge density.

A practical initial single-query-node profile is:

- 8–16 vCPU;
- 16–32 GiB RAM with a deliberately smaller NamiDB process ceiling;
- 250–500 GB local NVMe for cache plus build/compaction scratch;
- R2/S3 capacity for at least two complete generations plus WAL and 30% safety
  margin;
- one or more stateless query replicas when concurrency, not corpus size,
  requires them.

This is an operating starting point, not a minimum encoded in the engine. A
low-concurrency deployment can use substantially less RAM by shrinking RAM
cache and search workspace, accepting colder latency. It still needs enough
memory for one query's selected vector/text/graph pages and result heap. A
high-QPS deployment buys RAM/NVMe to improve hit rate; object storage reduces
durable storage cost, not the laws of active working sets.

## Release gates

The object-native release is blocked until all of these pass:

1. **Correctness**
   - update/delete/relabel winners agree with an exact node scan;
   - filtered vector search returns `k` matches when `k` exist;
   - BM25 IDs and scores agree with an exact global-stat scorer;
   - graph forward/inverse traversal and exact edge properties agree with the
     mutation log;
   - object replacement, truncated ranges, bad checksums, and manifest/footer
     drift fail closed.
2. **Boundedness**
   - builders report and enforce peak logical workspace;
   - a high-degree vertex, common term, giant property, and selective filter do
     not allocate proportional to the corpus;
   - cache metadata falls after natural eviction;
   - 1M and 10M capacity runs remain below configured RSS and scratch limits.
3. **Object-store behavior**
   - one metadata pin per object reader;
   - no unplanned full-object GET on native paths;
   - at most 16 in-flight range requests per batch;
   - cold fetched-byte ratio and request count meet the checked benchmark
     thresholds;
   - multipart cancellation aborts incomplete uploads.
4. **Updates and maintenance**
   - correlated `MATCH`/`MERGE` uses batch point probes;
   - one compaction pass drains its captured L0 backlog;
   - expensive compaction runs outside the foreground writer lock;
   - live search-segment count is hard-bounded.
5. **Compatibility and release**
   - legacy V5/V3 and graph wires have exact fallback or a tested migration;
   - format version, changelog, Docker, Python wheel, SBOM, provenance, and
     immutable tag all refer to the same commit;
   - the release is published only after the complete CI and benchmark matrix.

[^tpuf-architecture]: <https://turbopuffer.com/docs/architecture>
[^tpuf-filtering]: <https://turbopuffer.com/blog/native-filtering>
[^tpuf-fts]: <https://turbopuffer.com/blog/fts-v2-postings>
[^rabitq]: Jianyang Gao and Cheng Long, "RaBitQ: Quantizing High-Dimensional Vectors with a Theoretical Error Bound for Approximate Nearest Neighbor Search", SIGMOD 2024.
[^tpuf-ann-v3]: <https://turbopuffer.com/blog/ann-v3>
[^spann]: <https://arxiv.org/abs/2111.08566>
[^spfresh]: <https://arxiv.org/abs/2410.14452>
[^pisa]: <https://pisa.readthedocs.io/en/stable/query_index.html>
[^graphar]: <https://graphar.apache.org/docs/specification/format/>
