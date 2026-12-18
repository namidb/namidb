<div align="center">

<p>
  <img src=".assets/namidb_3.png" alt="NamiDB — the bucket is the database" width="820" />
</p>

# NamiDB

### A graph database that lives in your S3 bucket — with vectors, full-text, and your Obsidian vault built in.

Point it at a bucket (or a local folder, or nothing at all), write Cypher, and you have a property graph with vector search and hybrid retrieval. The same engine embeds in Python, runs as an HTTP/Bolt server, and speaks the Model Context Protocol so your agents can query it directly.

[![License: BSL 1.1](https://img.shields.io/badge/License-BSL%201.1-1f6feb.svg)](LICENSE)
[![Rust](https://img.shields.io/badge/Rust-1.91%2B-dea584.svg?logo=rust&logoColor=white)](https://www.rust-lang.org)
[![PyPI](https://img.shields.io/badge/PyPI-namidb-3776ab.svg?logo=pypi&logoColor=white)](https://pypi.org/project/namidb/)
[![Docker Hub](https://img.shields.io/docker/v/namidb/namidb-server?sort=semver&label=Docker&logo=docker&logoColor=white&color=2496ed)](https://hub.docker.com/r/namidb/namidb-server)
[![Website](https://img.shields.io/badge/Website-namidb.com-0a7ea4.svg)](https://namidb.com)
[![Docs](https://img.shields.io/badge/Docs-docs.namidb.com-0a7ea4.svg)](https://docs.namidb.com)

[**Website**](https://namidb.com) · [**Documentation**](https://docs.namidb.com) · [**RFCs**](./docs/rfc/) · [**Request early access**](https://namidb.com)

</div>

---

NamiDB is a graph engine built on object storage. You write Cypher; it lays your nodes and edges out as columnar files in a bucket, and that bucket is the only source of truth. No Raft, no ZooKeeper, no separate metadata service — just the bucket. The same engine ships embedded as a Python or Rust library, as a standalone server, and as an MCP server for agents.

What you get out of the box:

- **A property graph** you query with Cypher / GQL — `CALL { … }` subqueries (correlated and uncorrelated), `EXISTS { … }`, `FOREACH`, label disjunction `(n:A|B)`, and open-ended / parameterised variable-length paths (`*`, `*1..$n`).
- **Schema when you want it** — `CREATE CONSTRAINT` for uniqueness (single- *and* multi-property), `NOT NULL`, and `CREATE INDEX` for equality lookups on one property or a composite tuple, with `IF NOT EXISTS` and `SHOW CONSTRAINTS` / `SHOW INDEXES`. Schema-optional: the engine enforces only what you declare.
- **Vector search** — store embeddings as node properties and rank with
  `cosine_similarity`, or build a range-readable clustered ANN index for
  cosine, dot, *and* Euclidean. Full-precision vectors are fetched only for a
  bounded rerank set; optional int8 navigation/data codes reduce the large
  payload by about 4×. Reachable from idiomatic Cypher KNN or
  `CALL search.vector` / Neo4j-style `db.index.vector.queryNodes`.
- **Hybrid search** — BM25 lexical + dense vector, fused with Reciprocal Rank Fusion (or a weighted blend), in one `CALL search.hybrid`.
- **Graph algorithms** — connected components (weak & strong), PageRank, degree & betweenness centrality, triangle count, community detection (label propagation *and* Louvain modularity), shortest paths, and FastRP structural embeddings over `CALL algo.*`, each with an optional `{labels, edge_types, direction}` subgraph projection.
- **Obsidian / Markdown ingestion** — turn a folder of notes into a live graph (wikilinks, embeds, tags, frontmatter) in one command.
- **Auth that's real** — static tokens, OIDC/JWT, per-namespace scoping, and an external policy hook (OPA).

<br />

## 60-second start (no credentials, nothing to install but pip)

```bash
pip install namidb
```

```python
import namidb

# Ephemeral, in-process. Swap the URI for s3://… / file://… when you're ready.
db = namidb.Client("memory://demo")

db.cypher("CREATE (a:Person {name: 'Alice', age: 30})")
db.cypher("CREATE (b:Person {name: 'Bob',   age: 25})")
db.cypher("""
  MATCH (a:Person {name: 'Alice'}), (b:Person {name: 'Bob'})
  CREATE (a)-[:KNOWS {since: 2020}]->(b)
""")

rows = db.cypher(
    "MATCH (p:Person) WHERE p.age >= $min RETURN p.name AS name, p.age AS age",
    params={"min": 18},
).rows()
print(rows)   # [{'name': 'Alice', 'age': 30}, {'name': 'Bob', 'age': 25}]
```

Writes are durable the moment `cypher()` returns. Want a DataFrame instead? `.to_pandas()`, `.to_polars()`, or `.to_arrow()` on any result.

<br />

## Make it persistent (one line changes)

The URI is the whole config. Everything else stays identical.

```python
# Local folder — great for a single machine.
db = namidb.Client("file:///var/lib/namidb?ns=prod")

# AWS S3 — durability is whatever S3 gives you.
db = namidb.Client("s3://my-bucket/data?ns=prod&region=us-west-2")

# Cloudflare R2 — no egress fees, same code.
db = namidb.Client(
    "s3://my-bucket?ns=prod"
    "&endpoint=https://<ACCOUNT_ID>.r2.cloudflarestorage.com&region=auto"
)
```

Credentials come from the standard env vars (`AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, …); IAM roles on EC2/EKS/Lambda just work. Kill the process, start it on another machine pointed at the same URI — the graph is still there, because the bucket *is* the database.

For production object-store deployments, configure a bucket lifecycle rule
that aborts incomplete multipart uploads after a short retention window.
NamiDB aborts recoverable upload failures itself; the lifecycle rule covers
process or host termination while S3/R2 still owns uploaded parts.

| Scheme | Backend |
|---|---|
| `s3://<bucket>[/<prefix>]?ns=<ns>` | AWS S3, Cloudflare R2, MinIO, Tigris, LocalStack — anything S3-compatible |
| `gs://<bucket>?ns=<ns>` | Google Cloud Storage |
| `az://<account>/<container>?ns=<ns>` | Azure Blob Storage |
| `file:///abs/dir?ns=<ns>` | Local filesystem (Create-only pointer CAS via `O_CREAT\|O_EXCL`) |
| `memory://<ns>` | In-process, ephemeral — for tests and demos |

**Object store requirements.** NamiDB needs exactly one conditional-write
capability from the bucket: **PUT-if-absent** (`If-None-Match: *`) — the
compare-and-swap behind every manifest, pointer, and WAL commit (RFC-029).
AWS S3 (native since Aug 2024), GCS, Azure Blob, Cloudflare R2, Tigris, and
current MinIO all support it. Conditional *overwrite* (`If-Match`) is **not**
required for writes. An "S3-compatible" service that ignores
`If-None-Match: *` preconditions cannot host NamiDB safely — two writers
could both believe they committed. Eventually-consistent LIST is tolerated
(the versioned pointer probe closes that window).

<br />

## Quick win: your Obsidian vault as a graph

Turn a folder of Markdown into a queryable graph in one command. Wikilinks `[[...]]` become `LINKS_TO` edges, `![[...]]` embeds become `EMBEDS`, `#tags` become a `:Tag` tree (`:TAGGED` / `:SUBTAG_OF`), and YAML frontmatter becomes node properties. Add `--embed` and every note also gets a vector you can search semantically.

```bash
# Build the CLI once.
cargo build --release -p namidb-cli

# Ingest a vault into a durable namespace, with embeddings.
./target/release/namidb load-vault \
  --store "file:///var/lib/namidb?ns=vault" \
  --embed \
  ./path/to/your/vault
```

Now query it like any graph:

```bash
# What links to a note?
./target/release/namidb run --store "file:///var/lib/namidb?ns=vault" \
  "MATCH (n:Note {title: 'Project X'})<-[:LINKS_TO]-(m:Note) RETURN m.title"

# Notes that share a tag.
./target/release/namidb run --store "file:///var/lib/namidb?ns=vault" \
  "MATCH (n:Note)-[:TAGGED]->(:Tag {name: 'research'}) RETURN n.title"
```

Re-run with `--prune` to mirror the vault (delete notes you removed) or `--watch` to keep the graph live as you edit. The default `--embed` uses a fast offline embedder; for real semantic quality, build with `--features remote-embedder` and set `NAMIDB_EMBED_PROVIDER` (`openai` | `voyage` | `cohere` | `gemini` | `jina`) plus the matching API key.

<br />

## Quick win: graph algorithms

Run analytics over the whole graph with `CALL algo.<name>()`. Every procedure yields one row per node, so you compose it with `YIELD` / `RETURN` / `ORDER BY` like any other query — no separate analytics job, no export.

```cypher
-- Which notes are the hubs? (authority via PageRank)
CALL algo.pagerank() YIELD node_id, score
RETURN node_id, score ORDER BY score DESC LIMIT 10;

-- Most-connected notes (degree centrality).
CALL algo.degree() YIELD node_id, in_degree, out_degree, degree
RETURN node_id, degree ORDER BY degree DESC LIMIT 10;

-- Communities, and clusters of mutual reachability.
CALL algo.label_propagation() YIELD node_id, community RETURN node_id, community;
CALL algo.wcc() YIELD node_id, component RETURN node_id, component;   -- undirected
CALL algo.scc() YIELD node_id, component RETURN node_id, component;   -- directed cycles

-- How tightly knit is each node? (triangles + clustering coefficient)
CALL algo.triangle_count() YIELD node_id, triangles, coefficient RETURN *;

-- Hop distance from a starting node (BFS; pass weighted: true for Dijkstra).
CALL algo.shortest_path({source: "<node-uuid>"}) YIELD node_id, distance, hops RETURN *;
-- Add a target to stop there and get the node sequence. Edges follow their
-- stored direction unless you pass direction: 'undirected'.
CALL algo.shortest_path({source: "<node-uuid>", target: "<node-uuid>"})
YIELD distance, hops, path RETURN *;

-- Modularity communities (Louvain) and bridge nodes (Brandes betweenness).
CALL algo.louvain() YIELD node_id, community RETURN node_id, community;
CALL algo.betweenness() YIELD node_id, score RETURN node_id, score ORDER BY score DESC LIMIT 10;

-- Structural embeddings from pure graph shape (FastRP) — no model, no service.
-- The output is a FloatVector, ready to store and serve from a vector index:
-- "find structurally similar nodes" becomes a KNN over the graph itself.
CALL algo.fastRP({dimension: 256, iterations: 4, seed: 42}) YIELD node_id, embedding
RETURN node_id, embedding;

-- Every algo.* takes an optional graph projection: restrict to labels /
-- edge types (the induced subgraph) and pick the orientation.
CALL algo.pagerank({labels: ['Person'], edge_types: ['KNOWS'], direction: 'undirected'})
YIELD node_id, score RETURN node_id, score ORDER BY score DESC LIMIT 10;
```

The full set: `wcc`, `scc`, `pagerank`, `degree`, `triangle_count`, `label_propagation`, `louvain`, `betweenness`, `shortest_path`, `fastRP`. They run exact (no sampling), are deterministic, and honour the query deadline, so a heavy call on a large graph is interruptible. The same algorithms are one call away for agents through the MCP `graph_algorithm` tool.

<br />

## Quick win: constraints, schema & richer Cypher

Declare just the invariants you care about — the engine enforces them on write and leaves everything else schema-less. Uniqueness can span several properties, equality indexes speed up point lookups, and `IF NOT EXISTS` makes a migration script idempotent.

```cypher
-- Uniqueness on a single property…
CREATE CONSTRAINT user_email IF NOT EXISTS
  FOR (u:User) REQUIRE u.email IS UNIQUE;

-- …or on a tuple (composite): no two configs share (tenant, name, parameterSet).
CREATE CONSTRAINT cfg_uq IF NOT EXISTS
  FOR (c:Config) REQUIRE (c.tenant, c.name, c.parameterSet) IS UNIQUE;

-- An equality index for fast point lookups.
CREATE INDEX FOR (d:Doc) ON (d.slug);

-- …or a composite index: `WHERE d.tenant = $t AND d.slug = $s` (either
-- order) routes through one tuple lookup instead of a scan.
CREATE INDEX doc_ts IF NOT EXISTS FOR (d:Doc) ON (d.tenant, d.slug);

-- Introspect what's declared.
SHOW CONSTRAINTS;
SHOW INDEXES;
```

A write that violates a uniqueness constraint is rejected (HTTP `409 Conflict`); a composite constraint applies only when every listed property is present. The same `SHOW` / `CREATE CONSTRAINT` commands work over HTTP, Bolt, and the embedded Python client.

The query language goes well beyond basic `MATCH` — subqueries, existential checks, per-row updates, and flexible patterns all compose like any other clause:

```cypher
-- Correlated subquery: the 3 most-liked posts per author, in one query.
MATCH (a:Author)
CALL { WITH a MATCH (a)-[:WROTE]->(p:Post) RETURN p.title AS title ORDER BY p.likes DESC LIMIT 3 }
RETURN a.name AS author, title;

-- Existential filter + conditional per-row write (the FOREACH idiom).
MATCH (u:User) WHERE NOT EXISTS { MATCH (u)-[:HAS]->(:Profile) }
FOREACH (x IN [1] | CREATE (u)-[:HAS]->(:Profile {created: true}));

-- Any-of labels, plus a parameterised variable-length path.
MATCH (n:Person|Org)-[:KNOWS*1..$hops]->(m) RETURN DISTINCT m;
```

<br />

## Quick win: vector & hybrid search

Store embeddings as a `list[float]` property and rank with the built-in distance functions — no extra service:

```python
db = namidb.Client("file:///var/lib/namidb?ns=docs")

db.cypher(
    "CREATE (:Doc {title: $t, embedding: $v})",
    params={"t": "intro", "v": [0.1, 0.2, 0.3]},
)

# K-nearest by cosine similarity.
hits = db.cypher(
    """
    MATCH (d:Doc)
    RETURN d.title AS title, cosine_similarity(d.embedding, $q) AS score
    ORDER BY score DESC LIMIT 5
    """,
    params={"q": [0.1, 0.2, 0.25]},
).rows()
```

For large collections, promote it to a range-readable clustered ANN index so
the optimizer can route to a bounded set of object pages instead of scanning
or loading the vector corpus. Build the server with `--features vector-index`
(or grab the prebuilt server binary — see below), then:

```cypher
CREATE VECTOR INDEX doc_emb IF NOT EXISTS ON :Doc(embedding) METRIC cosine DIMENSION 3;
```

`IF NOT EXISTS` goes between the name and `ON`, so re-running the statement is a no-op when the index already exists — the same idempotent-migration story as `CREATE CONSTRAINT` / `CREATE INDEX`.

All three metrics are served from the index — `cosine` and `dot_product` (rank `… DESC`, higher is closer) and `euclidean_distance` (rank `… ASC`, lower is closer) — and the indexed score equals the flat scan's exactly. For large corpora, add `WITH { quantization: int8 }` to store the vectors as int8 (~4× smaller index, cosine-only). Or call it as a procedure with a tunable beam width, including the Neo4j-compatible form:

```cypher
CALL search.vector({label: 'Doc', property: 'embedding', query: $q, k: 5, ef: 200}) YIELD node, score;
CALL search.vector({index: 'doc_emb', query: $q, k: 5}) YIELD node, score;
CALL search.vector('doc_emb', 5, $q) YIELD node, score;
CALL db.index.vector.queryNodes('doc_emb', 5, $q) YIELD node, score;
```

The map form names the vectors either by `label` and `property` or by the
index name in `index` (which also supplies the index's metric unless `metric`
is given). Its options are `index`, `label`, `property`, `query`, `k`
(default 10), `ef`, `metric` and `filter`; any other key is rejected with the
accepted forms in the error, so a misspelt `filter` never runs unfiltered. The
positional form `search.vector(indexName, k, queryVector [, {ef, filter}])` is
the same call as `db.index.vector.queryNodes`. `YIELD *` binds every output
column (`node`, `score`) under its own name; the search procedures and `db.index.vector.queryNodes` accept it.

`search.vector`, `search.bm25`, `search.hybrid`, and
`db.index.vector.queryNodes` all take an optional `filter` map. This is the
right tool for current/tenant-scoped retrieval inside a shared index:

```cypher
-- Optional but recommended: equality/IN metadata indexes become native
-- pre-filters for vector retrieval (typed scalars include BOOLEAN).
CREATE INDEX IF NOT EXISTS FOR (d:Doc) ON (d.tenant_id);

CALL search.vector({
  label: 'Doc', property: 'embedding', query: $q, k: 5,
  filter: { tenant_id: $t }
}) YIELD node, score;

CALL search.bm25({
  label: 'Doc', text_properties: ['title', 'body'], query: $text, k: 10,
  filter: { tenant_id: $t, vigente: true }
}) YIELD node, score;

-- queryNodes carries it (with `ef`) in the optional 4th map.
CALL db.index.vector.queryNodes('doc_emb', 5, $q, { ef: 200, filter: { tenant_id: $t } }) YIELD node, score;
```

A scalar value means equality (`tenant_id = $t`), a list means `IN` (`{ tier: [1, 2, 3] }` → `tier IN [1, 2, 3]`), and a `{ gte, gt, lte, lt, eq, ne }` map is a range (`{ score: { gte: 0.5 } }`) — keys AND-combine. On `search.vector` and `db.index.vector.queryNodes`, the filter is applied before the returned `k`, so a selective predicate does not merely truncate a shared unfiltered top-k.

Idiomatic KNN receives the same pre-`k` treatment: `MATCH (d:Doc) WHERE
d.vigente = true AND d.ambito IN $ambitos RETURN d ORDER BY
cosine_similarity(d.embedding, $q) DESC LIMIT 50` carries lossless String/Bool
equality groups into the `.vg` postings. Unique-property and `elementId`
predicates remain cheaper exact point seeks; unsupported conjuncts stay as
residual checks with adaptive widening and exact fallback.

For indexed string and boolean equality/`IN` conjuncts, authoritative compaction embeds complete postings directly in the `.vg` as vector ordinals: sparse values use sorted `u32`s and high-frequency/dense postings use bitmaps. A query ORs alternatives and ANDs properties inside the decoded vector body, before metric reranking and before `k`; rejected nodes can still guide ANN navigation, but their full records and a corpus-sized NodeId set are never hydrated. An absent value under a materialised property is an exact empty slice; an absent property means “unsupported” and retains the residual path.

The posting build never truncates and is bounded by a fixed `4096` distinct values per property (not configurable); its working set spills to the index spool under `NAMIDB_INDEX_BUILD_MEMORY_BYTES`. Legacy v3 bodies and properties without a posting first try a complete equality-sidecar result capped by `NAMIDB_VECTOR_FILTER_ID_CANDIDATE_CAP` (default `8192` IDs), then use adaptive widening plus the exact scan fallback. Unindexed, numeric, and range predicates follow that residual path too, so an index changes cost, not results. (`1 = 1.0` is valid Cypher, so numeric prefiltering cannot safely probe only one typed posting.) `YIELD node WHERE …` is not the procedure-filter syntax—put `filter: {...}` in the argument map as above (a later `WITH node WHERE …` remains an ordinary post-filter).

Recall is tunable. The procedures take a first-class `ef` beam width (shown above); the natural `MATCH … ORDER BY cosine_similarity(…)` form has no syntax for it, so it reads a reserved `$__vector_ef` param. An explicit value replaces the default beam and is clamped to at least the requested candidate count; values below the default `64` can trade recall for latency. `$__vector_ef` is a **non-stable** knob — expect it to be superseded by an `OPTIONS { ef }` clause.

FT4 stores the same complete String/Bool equality/`IN` postings alongside each
incremental text segment. `search.bm25` and the sparse leg of `search.hybrid`
intersect them before sparse top-k while reconstructing `N`, average document
length and every query-term `df` globally, before filtering. Unsupported
range/negative predicates widen the ranked prefix geometrically up to
`NAMIDB_HYBRID_TEXT_FILTER_CANDIDATE_CAP`; if that is not enough, an exact
two-pass scorer takes over. Selective filters therefore cannot shorten a page
merely because ineligible documents ranked first, and the cap bounds fast-path
hydration rather than recall.

A few correctness details worth knowing. When a vector index covers a property, embeddings are dimension-checked on write: a wrong-dimension value is rejected, and a correct-dimension bare `list[float]` is coerced to a dense vector so it actually enters the index. Embeddings written as bare lists *before* the index existed are indexed too: the build reads a numeric list of the declared dimension as an embedding and skips any other length. `SHOW INDEXES` reports each vector and full-text index `ONLINE`, or `BUILDING` with a `populationPercent` while an index created over existing data is being built; a full-text index built by an engine before 3.5 stays `ONLINE` while a background rebuild moves its base to the current format, and a vector or full-text index whose label gains or loses a native-filter property (`CREATE INDEX`, a uniqueness constraint) stays `ONLINE` while a background rebuild adds the new filter, with that rebuild's progress in `migrationPercent` (null otherwise). And cosine is undefined for a zero-magnitude vector — `cosine_similarity` returns NULL and that row drops out of a KNN — a contract the index enforces too, so the indexed result equals the flat scan's row-for-row.

For lexical relevance, `CALL search.bm25(...)` ranks documents with full BM25 — real IDF (rare query terms outweigh common ones), term-frequency saturation, and corpus-derived length normalization:

```cypher
CALL search.bm25({label: 'Doc', text_properties: ['title', 'body'], query: 'graph storage', k: 10})
YIELD node, score
RETURN node.title AS title, score ORDER BY score DESC;
```

The query string understands quoted **phrases** and trailing-`*` **prefixes** alongside plain terms — `'"graph database" stor*'` requires the exact adjacent phrase and expands the prefix over the vocabulary — with identical semantics on the index path and the flat-scan fallback.

By default this scans the label and computes corpus statistics on the fly. For large collections, register a persistent inverted index so the same query answers from precomputed postings instead of re-scanning — build the server with `--features text-index` (or use the prebuilt server, below), then:

```cypher
CREATE FULLTEXT INDEX doc_ft IF NOT EXISTS ON :Doc(title, body);
```

`IF NOT EXISTS` sits between the name and `ON` here too, keeping migration scripts idempotent.

Matching is **accent- and case-insensitive**: text and queries are analyzed identically (Unicode NFKD, combining marks removed, case folded, plus `ß`→`ss`, `æ`→`ae`, `œ`→`oe`, `ø`→`o`, `ł`→`l` and similar letters), so `pension`, `PENSIÓN` and `pensión` are one term, while CJK, Hangul and kana keep their characters. To match accents exactly, opt out per index:

```cypher
CREATE FULLTEXT INDEX code_ft ON :Doc(code) OPTIONS {analyzer: 'exact'};
-- Neo4j spelling: OPTIONS {indexConfig: {`fulltext.analyzer`: 'exact'}}
```

An unknown option or analyzer name is rejected. Indexes created before 3.5.2 keep their lowercase-only analyzer — queries against them are analyzed the same way, so their results do not change — and are rebuilt with accent folding in the background, one at a time per process, beside routine compaction; the old index serves until the rebuilt one is swapped in with a single commit, together with a catch-up of the writes made to its documents during the rebuild. `NAMIDB_TEXT_REANALYSIS=off` disables that rebuild. On a rollback to an earlier release, such an index answers by exact scan until that release's next flush rebuilds it with its own analyzer; results stay correct, and an explicit `analyzer: 'exact'` is forgotten by the older release (the index is folded again after the next upgrade).

`SHOW INDEXES` tells which analyzer each full-text index serves with (`analyzer`) and how it got it (`analyzerState`): `CHOSEN`, `LEGACY` (created before 3.5.2: it serves `exact` and waits for that rebuild), `PENDING` (an `ALTER` waits for its rebuild), or, on the server running the rebuild, `MIGRATING`, `MIGRATION_FAILED` (five failed attempts; the process retries after a restart or an `ALTER`) and `MIGRATION_OFF`. Its `options` column holds the full configuration (`fulltext.analyzer`, `fulltext.stopwords`, …). To change an index's analyzer without dropping it (3.8):

```cypher
ALTER FULLTEXT INDEX doc_ft SET OPTIONS {analyzer: 'folded'};
ALTER FULLTEXT INDEX doc_ft SET OPTIONS {analyzer: 'spanish', stopwords: true};
ALTER FULLTEXT INDEX legacy_ft SET OPTIONS {analyzer: 'exact'};  -- keep exact, stop the migration
```

The index keeps answering with its current analyzer while the same background rebuild builds it with the new one, then switches in one commit; an index that is not online yet switches at once. Options left out keep their current value. With `NAMIDB_TEXT_REANALYSIS=off` an `ALTER` that changes the analyzer is refused. A release before 3.8 forgets a change that is still pending.

The first base is built during migration/compaction. Subsequent node flushes
publish immutable FT4 deltas and their exact update/delete suppress records in
the same manifest commit; `CALL search.bm25` uses the active base+delta
generation automatically when its `(label, properties)` match. Any incomplete
coverage or corrupt/missing segment falls back atomically to the exact scan.

A mis-created index is not permanent: `DROP INDEX doc_ft [IF EXISTS]` removes a fulltext index and `DROP VECTOR INDEX doc_emb [IF EXISTS]` a vector one — the descriptor and the index's SSTs go in one commit, writes constrained by a wrong-dimension vector index are immediately un-bricked, and the freed `(label, properties)` slot can be re-created corrected.

**Hybrid search** fuses both channels natively — `CALL search.hybrid(...)` runs the dense (vector KNN) and sparse (BM25) retrievals and combines them with **Reciprocal Rank Fusion** (the default; `fusion: 'linear'` for a weighted blend). Each leg serves from its index or its exact flat scan, so the result is always fresh:

```cypher
CALL search.hybrid({
  label: 'Doc',
  query_text: 'graph storage', text_properties: ['title', 'body'],
  query_vector: $q,             vector_property: 'embedding',
  k: 10
}) YIELD node, score
RETURN node.title AS title, score ORDER BY score DESC;
```

**Fusion modes.** `fusion` is `'rrf'` (the default) or `'linear'`:

- **`'rrf'` — Reciprocal Rank Fusion.** Each leg contributes `1 / (rrf_k + rank)` (rank is 1-based within that leg) for every node it returns, and the fused score is the sum. Only ranks matter, so the cosine and BM25 scales never need calibrating. `rrf_k` (default `60`, must be `> 0`) flattens (larger) or sharpens (smaller) the preference for top ranks. `alpha` is not accepted with `'rrf'`.
- **`'linear'` — weighted blend of normalised scores.** Each leg's scores are min-max normalised **within that leg's own result list** (its best hit → 1, its worst → 0; a leg whose hits all tie, or that has a single hit, maps them to 1), and the fused score is `alpha · vector + (1 − alpha) · bm25`; a node missing from a leg contributes 0 there. `alpha` is the **vector (dense) leg's weight**, a number in `[0, 1]` (default `0.5`; `1` = vector only, `0` = BM25 only). Passing `alpha` without `fusion` selects `'linear'`; `rrf_k` is not accepted with `'linear'`.

Each leg first retrieves `8 × k` candidates (override with `k_dense` / `k_sparse`) so a node ranked well by one leg but just outside the other's window still contributes.

```cypher
// Default: reciprocal rank fusion.
CALL search.hybrid({label: 'Doc', query_text: $text, text_property: 'body',
                    query_vector: $q, vector_property: 'embedding', k: 10})
YIELD node, score RETURN node.title, score;

// Linear blend weighted 70 % on the vector leg, 30 % on BM25.
CALL search.hybrid({label: 'Doc', query_text: $text, text_property: 'body',
                    query_vector: $q, vector_property: 'embedding', k: 10,
                    fusion: 'linear', alpha: 0.7})
YIELD node, score RETURN node.title, score;
```

**Filters.** `filter` (on `search.vector`, `search.bm25` and `search.hybrid`) is a map of node-property conditions: a scalar is equality, a list is `IN`, and `{eq|ne|gt|gte|lt|lte|in: value}` combine with AND. Every leg returns exactly its `k` best *matching* nodes, or all of them when fewer match — a filter never trims an already-truncated top-k. How a filter is applied depends on its selectivity: equality groups the index stores natively are applied inside the index; a filter that admits few nodes (found through a property index, or a bounded scan of the filter's own property columns) is answered by scoring exactly those nodes; a broad filter is applied during retrieval, widening the candidate depth until `k` matches are found or the index is exhausted, with the exact scan as the last resort.

There's also a per-row `bm25(text, query)` scalar for inline use when you don't need corpus-wide IDF, and the MCP `hybrid_search` tool exposes the same fusion to agents.

The full vector-index design — freshness gating, all three metrics, int8 quantization, and the index-vs-flat equivalence — is [RFC-030](./docs/rfc/030-vector-index.md); the multi-tenant filtered-ANN pre-filtering path behind the `filter` argument is [RFC-032](./docs/rfc/032-filtered-ann-prefiltering.md).

<br />

## Quick win: plug it into your agents (MCP)

NamiDB ships an MCP server (`namidb-mcp`) that exposes a namespace to any MCP client over stdio. Point it at a vault or a durable namespace and your agent gets graph traversal, tag queries, vector + hybrid search, and graph algorithms — read-only by design.

```bash
cargo build --release -p namidb-mcp
```

Drop this into your MCP client config (e.g. Claude Desktop's `mcpServers`):

```json
{
  "mcpServers": {
    "namidb": {
      "command": "/abs/path/to/target/release/namidb-mcp",
      "args": ["--store", "file:///var/lib/namidb?ns=vault"]
    }
  }
}
```

Or load a vault on startup and keep it live: `"args": ["--vault", "./my-vault", "--watch"]`.

The tools it exposes:

| Tool | What it does |
|---|---|
| `list_notes`, `get_note`, `search` | List, fetch, and substring-search notes |
| `backlinks`, `neighbors`, `orphans` | Graph traversal — what links here, N-hop neighbours, dangling notes |
| `list_tags`, `notes_by_tag`, `subtags`, `tags_of` | Tag queries over the `:Tag` tree |
| `vector_search` | Semantic K-NN by cosine similarity |
| `hybrid_search` | BM25 lexical + semantic, fused with reciprocal rank fusion |
| `graph_algorithm` | Run `wcc`/`scc`/`pagerank`/`degree`/`betweenness`/`triangle_count`/`label_propagation`/`louvain`/`shortest_path` over a subgraph |
| `cypher` | Read-only Cypher escape hatch |

<br />

## Run it as a server (HTTP + Bolt)

The official image is on [Docker Hub](https://hub.docker.com/r/namidb/namidb-server) (multi-arch: `linux/amd64` + `linux/arm64`), built with vector + full-text search on:

```bash
# Official image, plain HTTP on :8080.
docker run --rm -p 8080:8080 \
  -e AWS_ACCESS_KEY_ID -e AWS_SECRET_ACCESS_KEY \
  -e NAMIDB_AUTH_TOKEN="$(openssl rand -hex 32)" \
  namidb/namidb-server:3 --store "s3://my-bucket?ns=prod&region=us-west-2"
```

A token (or `--no-auth`) is required: since 2.2.0 the server refuses to boot
with no auth configured instead of silently serving open. For a local
`file://` store, mount a **named volume** at `/var/lib/namidb` — the image
pre-creates it owned by its non-root uid (65532), so the volume inherits the
right ownership. A **bind mount** needs a one-time
`chown -R 65532:65532 <hostdir>` first (that also fixes named volumes created
root-owned by images before 2.2.0):

```bash
docker run --rm -p 8080:8080 -v namidb-data:/var/lib/namidb \
  -e NAMIDB_AUTH_TOKEN=... \
  namidb/namidb-server:3 --store "file:///var/lib/namidb?ns=prod"
```

FUSE-backed bind mounts (macOS Docker Desktop's gRPC-FUSE, some network
filesystems) are tolerated for `file://` stores: local objects are written
exactly once under fresh UUID names, so reads pin the immutable path rather
than sending `If-Match` on the stat-derived ETag — whose synthetic inode
field such filesystems churn even for unmodified files, which used to fail
reads with `Request precondition failure`. Set `NAMIDB_LOCAL_ETAG_PIN=1` to
restore the ETag pin (e.g. if something other than NamiDB rewrites files
under the store directory in place).

For a full self-hosted stack (server + MinIO as the bucket) see [`docker-compose.yml`](docker-compose.yml). Or run it from source:

```bash
# Plain HTTP on :8080. --no-auth is for local dev only;
# set --auth-token / NAMIDB_AUTH_TOKEN before exposing the port.
cargo run --release -p namidb-server -- --no-auth --store "s3://my-bucket?ns=prod&region=us-west-2"
```

```bash
curl -s localhost:8080/v0/cypher \
  -H 'content-type: application/json' \
  -d '{"query":"RETURN 1 + 41 AS n"}'
# {"columns":["n"],"rows":[{"n":42}]}
```

Add `"stats": true` to a single read statement to get what it cost besides its wall time in a `namidb-statement-stats` response header (3.8), in microseconds: `cpu_us` (the statement's own thread), `workspace_wait_us` (search workspace), `store_wait_us` (object-store read permits) and `object_gate_wait_us` (a pinned object's 16 ranged / 128 small reads in flight). The same costs of every read statement are exported as `namidb_read_statement_cpu_seconds`, `namidb_read_statement_wait_seconds{kind}` and `namidb_range_object_gate_wait_seconds{gate}`.

Add `--bolt-listen 0.0.0.0:7687` and point any Neo4j driver or `cypher-shell` at `bolt://localhost:7687`. Both protocols share one writer per namespace, so they never disagree. In single-tenant mode Bolt serves the `?ns=` of `--store`; under `--multi-tenant` (since 2.3.0) statements route to the namespace named by the driver's `database=` session parameter (the Bolt `db` field), with the same token namespace scoping HTTP enforces. Bolt keeps a fixed 64 KiB pre-authentication ceiling and defaults authenticated messages to 64 MiB. Before growing or decoding a data frame, all connections share a weighted memory budget and the server checks current RSS plus the request's projected working set. Nested PackStream values also have one cumulative decoded-heap/cardinality budget — with a guaranteed floor: any message whose estimated decoded heap fits 2 MiB always decodes regardless of shape (roughly 11,000 tiny single-key row maps), so batch writers can size batches in advance. Result values are converted only as each `PULL` page demands them.

**Auth and authorization.** A bearer token is required by default — the server refuses to boot with no auth source configured; `--no-auth` is the explicit opt-out for local development. JWT and PDP stay optional:

```bash
cargo run --release -p namidb-server --features jwt,pdp,vector-index -- \
  --store "s3://my-bucket?ns=prod" \
  --bolt-listen 0.0.0.0:7687 \
  --auth-token "$NAMIDB_AUTH_TOKEN" \                       # static bearer token
  --jwt-jwks-url "https://issuer/.well-known/jwks.json" \   # OIDC/JWT, group → role
  --jwt-namespaces-claim tenants \                          # scope a token to namespaces (enforced on HTTP and Bolt)
  --pdp-url "http://opa:8181/v1/data/namidb/allow"          # external policy (OPA), fail-closed
```

| Flag (env var) | What it does |
|---|---|
| `--store` (`NAMIDB_STORE`) | Storage URI. Required. |
| `--listen` (`NAMIDB_LISTEN`) | HTTP bind, default `0.0.0.0:8080`. |
| `--bolt-listen` (`NAMIDB_BOLT_LISTEN`) | Enable the Bolt listener (e.g. `0.0.0.0:7687`). |
| `--bolt-max-message-bytes` (`NAMIDB_BOLT_MAX_MESSAGE_BYTES`) | Authenticated Bolt message cap, default 64 MiB; the pre-auth cap stays fixed at 64 KiB. |
| `--auth-token` / `--auth-tokens-file` | Static bearer token(s) with per-token roles + namespace scopes. One of these (or a JWT config) is required unless `--no-auth` is set. |
| `--no-auth` (`NAMIDB_NO_AUTH`) | Explicitly run without authentication (anonymous read-write). Without it, a boot with no auth configured fails instead of silently serving open. |
| `--jwt-*` *(feature `jwt`)* | Validate OIDC JWTs against a JWKS, map a group claim to a role, scope by a namespaces claim. |
| `--pdp-url` *(feature `pdp`)* | Send each query to an OPA-style policy endpoint; deny unless it allows (fail-closed). |
| `--multi-tenant` / `--default-namespace` | Serve many namespaces: HTTP routes by path (`/<ns>/v0/cypher`) or the `X-NamiDB-Namespace` header; Bolt (since 2.3.0) routes by the driver's `database=` session parameter. |

> Build features: `jwt` (OIDC), `pdp` (external policy), `vector-index` (`CREATE VECTOR INDEX`), `text-index` (`CREATE FULLTEXT INDEX`). Omit them for a smaller binary; the default build is static-token auth only.
>
> **Prebuilt server binary.** Each GitHub Release ships a `namidb-server-<tag>-<target>` archive built with `--features vector-index,text-index`, so `CREATE VECTOR INDEX` / `CREATE FULLTEXT INDEX` work out of the box — the [official Docker image](https://hub.docker.com/r/namidb/namidb-server) is the same configuration. The `namidb` and `namidb-mcp` archives are feature-light — no optional features — so build the server from source with your own `--features` set when you also want `jwt`/`pdp` or a slimmer binary.
>
> Linux GNU archives are built natively on Ubuntu 22.04 for both x86_64 and
> arm64, and the release gate rejects symbols newer than `GLIBC_2.35`. Use the
> official container or build from source when targeting an older libc.

<br />

## Embed it in Rust

```rust
use namidb_query::{execute, lower, parse, Params};
use namidb_storage::{parse_uri, WriterSession};

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let (store, paths) = parse_uri("memory://demo")?;        // or file://, s3://, gs://, az://
    let mut writer = WriterSession::open(store, paths).await?;

    // ... upsert nodes / edges, then commit_batch ...

    let snap  = writer.snapshot();
    let query = parse("MATCH (a:Person) RETURN count(*) AS n")?;
    let rows  = execute(&lower(&query)?, &snap, &Params::new()).await?;
    println!("{rows:?}");
    Ok(())
}
```

The embedded Rust API is currently an unpublished, low-level workspace
surface. The example above uses `namidb-query` and `namidb-storage` directly;
git/path consumers should pin an exact revision and expect those APIs to evolve.
The [`namidb`](./crates/namidb/) façade currently re-exports only
`namidb-core`; it is not yet the complete embedded-engine API.

<br />

## CLI cheatsheet

```bash
# One-shot query against any backend.
namidb run --store "file:///var/lib/namidb?ns=prod" "MATCH (p:Person) RETURN count(*) AS n"

# Ingest an Obsidian / Markdown vault (see the quick win above).
namidb load-vault --store "s3://bucket?ns=vault" --embed --prune ./vault

# Inspect a plan without touching storage.
namidb explain --verbose "MATCH (a:Person)-[:KNOWS]->(b) RETURN b LIMIT 20"

# Consistent backup / restore of a namespace (copy between URIs).
namidb backup  --from "s3://bucket?ns=prod"      --to "file:///snapshots/prod"
namidb restore --from "file:///snapshots/prod"   --to "s3://bucket?ns=restored"

# Storage format of a namespace; rewrite NamiDB 2.x SSTs into the current one.
namidb migrate --store "file:///var/lib/namidb?ns=prod" --dry-run
```

See [`crates/namidb-cli/README.md`](./crates/namidb-cli/README.md) for every subcommand.

<br />

## Architecture

<p align="center">
  <img src=".assets/namidb_2.png" alt="NamiDB — the oracle of graphs" width="820" />
</p>

```
┌─────────────────────────────────────────────────────────────────────┐
│  Cypher · GQL (ISO/IEC 39075:2024)                                   │
│  Cost-based optimizer · Morsel-driven executor · Factorization       │
│  Vector / hybrid search · Graph algorithms (CALL algo.*)             │
├─────────────────────────────────────────────────────────────────────┤
│  Paged graph/property SSTs · Clustered ANN · Block-Max full text     │
├─────────────────────────────────────────────────────────────────────┤
│  Graph LSM · Search-LSM · WAL · Manifest CAS                         │
│  Bounded range cache (RAM + optional NVMe) · bounded workspaces      │
├─────────────────────────────────────────────────────────────────────┤
│  S3 · R2 · GCS · Azure Blob · MinIO · Tigris · Local FS             │
└─────────────────────────────────────────────────────────────────────┘
```

Design proposals live in [`docs/rfc/`](./docs/rfc/) — start with [RFC-001](./docs/rfc/001-storage-engine.md) (storage engine) and [RFC-002](./docs/rfc/002-sst-format.md) (SST format).

<br />

## Configuration

The defaults cover ordinary graph workloads. Size search-index memory
explicitly for large vector or full-text corpora. The durability, range-read,
cache, and admission guarantees are specified in the
[object-native storage contract](./docs/architecture/object-native-storage.md).

| Env var | Default | What it does |
|---|---|---|
| `NAMIDB_CACHE_MAX_BYTES` | `1073741824` (1 GiB) | Process-wide admission ceiling for cache-accounted payloads and metadata shared by SST, decoded, object-range page, node-view, and adjacency caches. `0` disables all shared caches; malformed values fail server startup. |
| `NAMIDB_SEARCH_INDEX_CACHE_MAX_BYTES` | unset (proportional) | Exact-byte reservation, carved out of `NAMIDB_CACHE_MAX_BYTES`, for one shared decoded `.vg`/`.ft` eviction pool. Empty means unset; malformed values fail server startup. |
| `NAMIDB_CACHE_PATH_REGISTRY_BUDGET_MIB` | `32` | Requested ceiling for SST path/admission metadata, including resident-path tracking and authoritative manifest rules. It is scaled inside `NAMIDB_CACHE_MAX_BYTES`; natural Foyer evictions remove their metadata synchronously, and exhaustion fails cache admission closed. |
| `NAMIDB_EDGE_READER_CACHE_MAX_BYTES` | 1/32 of the cache budget, at most 64 MiB | Process-wide byte bound of opened edge-SST readers (footer and fence index) shared by every snapshot. `0` disables the shared cache. |
| `NAMIDB_EDGE_PROPERTY_PAGE_CACHE_MAX_BYTES` | 1/16 of the cache budget, at most 256 MiB | Process-wide byte bound of decoded relationship property pages (each page decoded and parsed once, shared by every snapshot; in addition to `NAMIDB_CACHE_MAX_BYTES`, released by the memory guard's reclaim). `0` disables it. |
| `NAMIDB_NODE_PROPERTY_MAX_PROPERTIES` | `65536` | Most distinct node property names one namespace may hold: one node SST spans every label, and its property page catalog holds at most this many names, in at most `NAMIDB_NODE_PROPERTY_MAX_CATALOG_BYTES` (16 MiB; 92 bytes plus the name each), each 1 to `NAMIDB_NODE_PROPERTY_MAX_NAME_BYTES` (1,024) bytes long. Since 3.8 a node write that would pass any of these is refused before it is staged, with 400 `eval_error` naming the limit and the setting (`details.limit`, `details.setting`; Bolt `Neo.ClientError.Statement.ArgumentError`); 3.7 acknowledged it, and every later flush and compaction of the namespace then failed. Such a namespace opens, reads and flushes in 3.8 (that node SST is written without property pages, and `/v0/health` reports it as `stored_values`); new names are refused there until the extra properties are removed. The same holds for node values past the property page limits (nested past 32 levels, a Map key past 1,024 bytes, more than 1,000,000 elements or 64 MiB) and for relationship values nested past 127 JSON levels: a new one is refused with 400, while one an earlier release acknowledged reads back as written at any depth it was acknowledged, flushes, compacts and survives a restart, and updates of the record's other properties or labels are accepted (the value is carried unchanged). A name no node holds any more is freed at the next flush when only unflushed writes held it, or at the next compaction when it was already flushed (near the limit each flush and compaction recounts the names the stored rows hold). |
| `NAMIDB_REL_PROJECTION` | on | 3.8: a relationship variable the statement reads only as `r.key` is read with only those properties (declared property streams it does not read are not fetched, no whole map per relationship). Any use of the whole relationship (`RETURN r`, `properties(r)`, `type(r)`, `WITH r`, a write) reads it whole. `0` reads every relationship whole, as in 3.7. See `docs/architecture/relationship-reads.md`. |
| `NAMIDB_REL_PREFILTER` | on | 3.8: the `WHERE` predicates right after a single-hop, non-`OPTIONAL` relationship pattern that read only the relationship's properties (`WHERE m.joinDate > $d`) are decided on each relationship as it is read, before its far node is looked up; the filter still runs above, and a predicate that raises an error keeps the row so the error is raised as before. `0` restores 3.7. |
| `NAMIDB_EQUALITY_LABEL_PREFILTER` / `NAMIDB_EQUALITY_LABEL_PREFILTER_PAGED` | on / off | 3.8: an equality lookup with two or more candidates drops those of other labels using the label sidecars already resident and loads the others in the background (a single candidate is confirmed by its record, as in 3.7). `NAMIDB_EQUALITY_LABEL_PREFILTER=0` turns it off; `NAMIDB_EQUALITY_LABEL_PREFILTER_PAGED=1` reads the sidecar before the confirm (the first 3.8 build's default). |
| `NAMIDB_EQUALITY_CONFIRM_BATCH` | one batch | 3.8: candidates of an equality lookup confirmed per batched read; `256` gives the 3.7 behaviour. |
| `NAMIDB_BATCH_LOOKUP_SMALL_FAN_OUT` | `32` | 3.8: record locators of SSTs a batched lookup of 64 nodes or fewer probes at once (3.7: 8; below 8 counts as 8). |
| `NAMIDB_SIBLING_LOOKUP_MERGE` / `NAMIDB_CORRELATED_SINGLE_HYDRATION` | on / on | 3.8: the endpoint `MATCH`es of one batch resolve their key lists (numeric or String) in one batched lookup, and a correlated batch lookup does not read the nodes it matched a second time. `0` turns each off. |
| `NAMIDB_ENDPOINT_BFS_FILTERS` | on | 3.8: a `DISTINCT` over the endpoint of a variable-length hop with `WHERE` predicates between them that read only the endpoint, the seed row, parameters and literals (`WHERE NOT person = friend`) walks each endpoint once per seed, deciding the predicates as the endpoint is reached, instead of enumerating every path. `0` restores 3.7. See `docs/architecture/traversal-shapes.md`. |
| `NAMIDB_ENDPOINT_DISTINCT_CHAIN` | on | 3.8: the same when row-local, deterministic operators (single hops, `[NOT] EXISTS`, projections, filters) sit between the `DISTINCT` and the hop and the `DISTINCT` keys read the seed or columns those operators bind (LDBC Interactive 10); an exact length of two (`*2..2`) enumerates trails by relationship identity and binds only the distinct endpoints. `0` restores 3.7. |
| `NAMIDB_PUSHDOWN_COMPUTED` | on | 3.8: a `WHERE` on an alias a `WITH` computes (`datetime({epochMillis: f.birthday}) AS birthday`) also gets a copy, with the definition substituted, pushed below the projection (not right above an `UNWIND` that binds what it reads when the `WITH` computes nothing else, where it would only evaluate the filter twice; with other computed values the copy spares computing them on the rows it drops); the copy keeps a row on which it raises, and the original filter stays above, so answers and errors are unchanged. EXPLAIN shows it as `(prefilter)`. `0` restores 3.7. |
| `NAMIDB_ID_FINGERPRINTS` | on | 3.8: `DISTINCT` and the streamed grouping key rows by bytes written into one reused buffer (raw 128-bit node ids, 8-byte integers) instead of a `String` per row; same equality, same group order. `0` restores 3.7. |
| `NAMIDB_BATCHED_LIST_PATTERNS` | on | 3.8: a list comprehension whose predicate reads the graph (`[p IN posts WHERE (p)-[:HAS_TAG]->()<-[:HAS_INTEREST]-(person)]`, LDBC Interactive 10) is answered for a window of up to 1,024 rows at once: their lists are unwound together and the predicate's `[NOT] EXISTS` runs once over all their elements, instead of once per row. A window whose batched run raises is answered row by row, so errors are unchanged. `0` restores 3.7. See `docs/architecture/correlated-subqueries.md`. |
| `NAMIDB_ID_LISTS` | on | 3.8: an expansion target gathered by `collect()` whose lists are read only by identity (`size()`, `IS NULL`, `IN`, `=`, the source of a further hop, a comprehension over them that reads its elements the same way) is bound as an id-only stub (labels or existence still proved) instead of being hydrated with all its properties. `0` restores 3.7. |
| `NAMIDB_ID_CHAIN_LATE_PROOF` | on | 3.8: an id-only chain walk for `OPTIONAL MATCH ... WHERE x IN list` on the chain's last node (LDBC Interactive 5), or for a `[NOT] EXISTS` that ends on a bound node, keeps only the paths whose last node can match and proves (labels or existence) only their nodes, instead of every node it reaches. Same paths, same order. `0` restores 3.7. |
| `NAMIDB_LATE_BIND` | on | 3.8: an expansion target read below a grouping or a `LIMIT`ed `ORDER BY` only by identity or through a few properties (LDBC Interactive 7's liker and message, 11's friend and company, 5's forum) is bound there with only those properties (as an id-only stub when none, labels still proved) and hydrated with everything the statement reads in the rows that operator hands up, or in the rows a `LIMIT`ed `ORDER BY` that reads it ranks. Same values, same order, same errors. EXPLAIN adds a `# late binding:` line per alias. `0` restores 3.7. See `docs/architecture/late-binding.md`. |
| `NAMIDB_STATEMENT_OVERHEAD_METRICS` | on | 3.8: record `namidb_statement_overhead_seconds{phase}`, where each HTTP read spends its time (intake, parse, params, plan, admit, hop, exec, body). `0` stops recording. Separately, a storage-free statement (`RETURN 1`) with at most 64 KiB of parameters runs on the connection's worker in the inline-read slots once a run of it with parameters of the same size (the same power of two) finished within the inline budget (four in a row after a slow one), and only when its cost follows the size of its parameters (no `=~`, and only functions audited as size-following: `split`, `bm25`, `normalize` and `valueType` never run inline); `NAMIDB_HTTP_INLINE_READ_US=0` turns that off with the other inline reads. |
| `NAMIDB_APPLY_CONCURRENCY` | `64` | Correlated subquery runs (`CALL { WITH ... }`) in flight at once, for subqueries whose per-row work is bounded (single-hop expansions, lookups by id, filters, projections, limits, per-row aggregation). `1` runs them one after the other. Either way, rows whose imported values repeat share one run (3.8; `NAMIDB_SUBQUERY_MEMO=0` turns the reuse off). |
| `NAMIDB_BACKGROUND_NICE` | `10` | Nice increment (0–19) of the threads that run compaction merges and search index builds, so queries get the CPU first. `0` keeps the normal priority. Linux only. |
| `NAMIDB_PREOPEN_NAMESPACES` | unset | Multi-tenant only: comma-separated namespaces the server opens in the background at start (writer claim, recovery, metadata prefetch). Names without data are skipped, never created. |
| `NAMIDB_RAM_PAGE_CACHE_MAX_BYTES` | the larger of `1610612736` (1.5 GiB) and a quarter of `NAMIDB_CACHE_MAX_BYTES` (3.8; 3.7 asked for 1.5 GiB whatever the maximum) requested, fitted proportionally into `NAMIDB_CACHE_MAX_BYTES` with the other tiers | Requested RAM assignment for immutable object-range pages, carved out of `NAMIDB_CACHE_MAX_BYTES` rather than added to it. Every paged read path — vector, full-text, property index and edge adjacency — serves point lookups from small ranges and benefits from this tier. In hybrid mode this includes both Foyer write buffers and the RAM reserved for the NVMe tier's persistent hash index (see `NAMIDB_NVME_CACHE_INDEX_RESERVATION`); only the remainder is resident page capacity. A sixteenth of the assignment goes to decoded index pages and an eighth to decoded full-text blocks. |
| `NAMIDB_NVME_CACHE_PATH` | unset | Enables the persistent local range-cache tier. Must be paired with `NAMIDB_NVME_CACHE_MAX_BYTES`; the directory is process-exclusive and reconstructible from object storage. |
| `NAMIDB_NVME_CACHE_MAX_BYTES` | unset | Exact Foyer filesystem-device capacity. It is independent of the RAM ceiling and never defaults to a percentage of the filesystem. |
| `NAMIDB_RANGE_CACHE_NAMESPACE` | `memory-only`; required with NVMe | Stable, non-secret deployment + bucket/store identity mixed into every persistent cache key. A persistent cache refuses to start without it, preventing cross-bucket hits when an NVMe path is reused. |
| `NAMIDB_RANGE_CACHE_PAGE_BYTES` | `262144` (256 KiB) | Aligned remote-read/cache page. Overlapping reads of the same generation coalesce onto the same single-flight page key. |
| `NAMIDB_RANGE_CACHE_MAX_ENTRY_BYTES` | `4194304` (4 MiB) | Largest immutable range admitted to RAM/NVMe. |
| `NAMIDB_NVME_CACHE_MIN_ENTRY_BYTES` | `65536` (64 KiB) | Smallest entry written to the NVMe tier; smaller reads are served from the device-sized span around them. The persistent index costs about 128 bytes of RAM per entry, so a full device of minimum-size entries needs `capacity / min_entry × 128` bytes. If that bound and both write buffers would take more than half of the range-page assignment, the device capacity is lowered at start (3.8: half; 3.7 lowered it only when it did not fit at all) and a warning names this setting and `NAMIDB_RAM_PAGE_CACHE_MAX_BYTES`. |
| `NAMIDB_NVME_CACHE_SMALL_ENTRY_EXTENTS` | `on` | `on` (3.8): reads smaller than the NVMe tier's smallest entry (posting blocks, vector re-rank pages, index pages, node records) that miss RAM are served from the aligned device extent that holds them, without admitting the extent to RAM; store reads of small entries are widened to extent boundaries and those extents are written to the device only, so a RAM eviction or a restart costs a device read instead of an object-store GET. `off` restores 3.7 (spans around exact small reads only; coalesced posting-block and fine-page reads never used the device). Counted by `namidb_range_cache_extent_lookups_total{outcome}`. Needs `NAMIDB_NVME_CACHE_SMALL_READ_SPANS` on (the default). |
| `NAMIDB_NVME_CACHE_EXTENT_BYTES` | `65536` (64 KiB) | Length of a device extent (3.8); never below `NAMIDB_NVME_CACHE_MIN_ENTRY_BYTES`. Every small read served from the device reads its whole extent, so a larger extent costs device bandwidth per hit. |
| `NAMIDB_NVME_CACHE_INDEX_RESERVATION` | `used` | `used` (3.8): the RAM reserved for the NVMe tier's persistent index follows what the index holds (128 bytes per entry or the measured tables, plus a quarter, plus 64 MiB of headroom, never more than the full-device bound), so the RAM page tier keeps its assignment while the device is mostly empty and shrinks only as it fills. `full` restores 3.7, which always reserved the bound for a device full of minimum-size entries (6.7 GB of a 15.4 GB assignment for a 3.4 TB device holding 28 GB). `namidb_range_cache_bytes{kind="persistent_index_estimate"}` is the reservation in effect, `kind="persistent_index_full_estimate"` the bound, and `namidb_range_cache_nvme_index_entries` the entries. |
| `NAMIDB_RANGE_CACHE_EVICTION` | `auto` | Eviction of the range cache's RAM tier (3.8). `auto`: `s3fifo` in front of an object store (`s3://`, `gs://`, `az://`: a miss is a request with the store's latency, and S3-FIFO's higher hit ratio wins) at every size; in front of a local store (`file://`, `memory://`, or a kind the process did not record) `s3fifo` when the tier is at least 256 MiB when the cache opens, `lru` below (a small tier misses most lookups, and S3-FIFO's eviction holds the shard's write lock long enough that readers wait). `s3fifo`: a hit takes its shard's read lock and bumps a counter, and a small probation queue keeps pages read once (scans, warm-up) from pushing out pages read again. `lru` is 3.7's policy, where every hit and every release of a hit took the shard's write lock. The trade below 256 MiB: on a local store at 16-64 connections LRU answered 8-36 % more `k = 100` vector searches than S3-FIFO, but behind an object store with 20 ms latency at 1-16 connections (Cohere 40k, a 1 GiB engine on 3 cores) S3-FIFO was 5-12 % faster and issued 11-18 % fewer object-store reads per statement (its hit ratio was higher); both were far above 3.7.0, which is why `auto` keeps S3-FIFO in front of an object store. The server takes the kind of store from `--store`, an embedding from the first database it opens; the log line `opened immutable object-range cache` reports `range_cache_store` and `range_cache_eviction`. With a local store and an NVMe tier, `auto` chooses from the RAM tier as it is at open, before the persistent index reservation (`used`) has shrunk, so an engine whose full-device index bound leaves less than 256 MiB at open uses LRU even if its tier later grows past it; set the policy explicitly there. |
| `NAMIDB_RANGE_CACHE_SHARDS` | `64` (3.7: 8) | Most independently locked parts of the range cache's RAM tier (1-1024); fewer when the tier cannot give each part at least one largest entry. |
| `NAMIDB_NVME_CACHE_BLOCK_BYTES` | `16777216` (16 MiB) | Foyer disk eviction unit and serialized-entry ceiling. The device must hold at least eight blocks. |
| `NAMIDB_NVME_CACHE_WRITE_BUFFER_BYTES` | one quarter of the effective page-cache RAM, capped at 16 MiB | Size of each Foyer active/rotating disk write buffer. Two such buffers are deducted from the page-cache RAM assignment rather than added to it. |
| `NAMIDB_OPEN_SCAN_INLINE` | off | `1` makes a namespace open count the property names of the rows it replays from the WAL and check their stored values before it returns (and so before the server listens), as 3.8.0 release candidates did. Off, that walk runs on a thread of its own while the server already serves reads; the first write or flush waits for it, and `/v0/health` reports `stored_values` once it ends. |
| `NAMIDB_COUNT_SEED_ON_OPEN` | off | `1` seeds the count ledger of vector-indexed labels (and the presence of their vector properties) in the background as soon as a namespace opens. Off, the first count that needs the ledger seeds it on demand. |
| `NAMIDB_PREFETCH` | on | When a namespace opens (first request after a start or wake), read in the background what its first queries would otherwise fetch one round trip at a time: up to 256 node SST footers and every vector and full-text index generation's segment metadata (centroid and routing levels, dictionaries, object stats). Metadata only, held by the caches above. `0`/`false`/`off` disables it. |
| `NAMIDB_READY_MAX_WAIT` | `60s` | 3.8: the longest the open-time warm-up holds `/v0/health?ready=warm` (503 `warming` until the read metadata, the vector codes, the full-text metadata and the label count seeds are done). Past it, or when a phase fails, the probe answers 200 with `warm.state` `timed_out` or `failed`. The plain `/v0/health` does not wait. See [readiness](./docs/readiness.md). |
| `NAMIDB_WARM_COUNT_SEED_MAX_ROWS` | `50000000` | 3.8: labels whose count the manifest cannot answer are counted during the warm-up, smallest first, when their node SSTs hold at most this many rows (an upper bound). `0` turns the open-time seeds off; statements still seed a label the first time they count it. |
| `NAMIDB_WARM_COUNT_SEED_MAX_BYTES` | `8589934592` (8 GiB) | 3.8: the same bound in SST bytes attributable to the label. |
| `NAMIDB_WARM_COUNT_SEED_MAX_WAIT` | `20s` | 3.8: the longest the open-time count seeds hold readiness. A seed running then finishes in the background; labels not started are left to the statements that count them. |
| `NAMIDB_WARM_COUNT_RECONCILE_MAX_ROWS` | `5000000` | 3.8, read replicas: a replica has no background count seeds, so its warm-up runs once the reconciliation the first counting statement would run (every node's id and labels, about 100 bytes a node while it runs), when the namespace holds at most this many node rows. `0` turns it off. |
| `NAMIDB_WARM_COUNT_RECONCILE_MAX_BYTES` | ceiling / 16 (512 MiB without a ceiling) | 3.8, read replicas: the memory account of that reconciliation. It stops, installing no count, past these bytes of kept rows or under memory pressure, and the counts are left to statements (which run it under their own budget). |
| `NAMIDB_SEARCH_WORKSPACE_MAX_BYTES` | 128 MiB per CPU, at least 256 MiB, at most 2 GiB and 1/8 of `NAMIDB_MEMORY_MAX_BYTES` | Process-wide fair semaphore for compressed ranges, decoded posting/vector pages, candidate heaps and other transient object-native search memory. The bytes a search cannot do without wait behind the shared cap (up to the statement's deadline); since 3.8 its read-ahead (vector batches and re-rank waves beyond one page, MaxScore fetch rounds beyond 1 MiB, the first posting round) is taken only from workspace that is free, never waited for, never from the pool's last planning share, and the segments of one index search share one planning share of it. A single query that cannot fit fails explicitly without reducing accuracy. |
| `NAMIDB_SEARCH_READAHEAD_WAIT` | off | `1` makes searches wait for their read-ahead workspace like for the rest (3.7 behaviour). |
| `NAMIDB_SEARCH_MAX_RESULT_BYTES` | `67108864` (64 MiB) | Materialised-result ceiling for legacy unbounded (`k = None`) FTS APIs. Crossing it is an explicit error, never silent truncation; finite `k` stays bounded by its heap. |
| `NAMIDB_BM25_MAX_DOCUMENT_BYTES` | `1048576` (1 MiB) | Maximum UTF-8 bytes across one document's configured string fields in the exact BM25 fallback. Tokenization is streaming, but the unique-term map reserves a conservative 160× document allowance together with result memory; raise this and `NAMIDB_SEARCH_WORKSPACE_MAX_BYTES` together with matching process headroom. |
| `NAMIDB_SEARCH_TEXT_MAX_TERMS` | `0` (no limit) | Opt-in: most distinct analysed terms (phrase words included; each prefix `foo*` counts once, not its up to 64 expansions, on every route) one full-text search (`search.bm25`, the sparse leg of `search.hybrid`) may score; `0` (the default, as in 3.7) sets no limit. Above it the statement fails before any posting is read with the storage error `SearchQueryTooExpensive` (422 `query_too_expensive`; deterministic: change the query, do not retry). |
| `NAMIDB_SEARCH_FRESH_TEXT_MAX_DOCS` | `5000` | Unflushed documents of an indexed label one full-text read merges into the index answer by itself; past it the reads of a committed memtable share one analysis of its unflushed documents (3.8, carried from commit to commit and across background flushes), and an early flush is requested. Reads that cannot share it (native filter groups, inside a transaction, over the bound below) take the exact scan past it. |
| `NAMIDB_SEARCH_FRESH_TEXT_SHARED_MAX_BYTES` | 1/8 of `NAMIDB_MEMORY_MAX_BYTES`, or 1 GiB without it | 3.8: most memory the shared analyses of unflushed full-text documents may hold together, their shadowed ids included, and the memtable rows a background flush released that the newest analysis a writer holds still keeps (`namidb_search_text_fresh_analysis_bytes`). An analysis that would pass it is not built; its reads take the exact scan past `NAMIDB_SEARCH_FRESH_TEXT_MAX_DOCS` until the flush, as in 3.7.0. |
| `NAMIDB_SEARCH_FRESH_TEXT_PRUNE` | `1` | 3.8: a top-`k` full-text read (no member list) scores only the unflushed documents of the shared analysis that can rank in its top `k` (rarest terms first, the common ones added only to the documents already found; same hits and score bits). `0` scores every unflushed document that carries a query term, as earlier 3.8 builds did. |
| `NAMIDB_SEARCH_TEXT_MAX_WALK_BYTES` | `0` (no limit) | Opt-in: most compressed posting bytes of one index segment that a multi-term search scored by the block-max window scorer may walk (a quoted phrase, more terms than `NAMIDB_TEXT_MAXSCORE_MAX_TERMS`, or `NAMIDB_TEXT_MAXSCORE=0`); `0` (the default, as in 3.7) sets no limit. Above it the search fails with `SearchQueryTooExpensive` before reading postings. MaxScore searches are not bounded by it. |
| `NAMIDB_TEXT_MAXSCORE_MAX_TERMS` | `256` | Most distinct terms a full-text search scores with MaxScore, which skips the long posting lists of common words (3.7: fixed at 64; a 65-term query walked every list). Accepted range 2-4096. `NAMIDB_TEXT_MAXSCORE=0` still turns MaxScore off. |
| `NAMIDB_TEXT_BULK_SCORER` | on | MaxScore scores its essential terms window by window (up to 4,096 ordinals, cut at block ends) and skips a window whose block bounds cannot reach the top-k threshold without reading it (3.8). `0`/`false`/`off`/`no` restores 3.7's document-at-a-time merge. Hits and scores are identical either way. |
| `NAMIDB_TEXT_QUERY_PREFETCH_BYTES` | 64 MiB, at most 1/8 of the search workspace | When a search scored by the window scorer has at most this many posting bytes in a segment, all of them are read in its first store round (charged to the search workspace); `0` turns it off. |
| `NAMIDB_MEMORY_MAX_BYTES` | `0` (disabled); `auto` in the official Compose example | Server-only process memory admission ceiling. Since 3.8 the guard compares the memory in use (live heap + shared pages + start-up baseline) and keeps RSS at 105% as a backstop; see `docs/memory-guard.md`. An exact byte count is accepted; `auto` selects 90% of a finite cgroup limit and fails startup if no hard limit exists. A 500 ms watchdog clears reconstructible caches at 90% of the resulting rail even without incoming work; at the ceiling new Cypher receives a retryable 503/Bolt transient error until memory falls. |
| `NAMIDB_QUERY_MEMORY_MAX_BYTES` | `auto`: 50% of `NAMIDB_MEMORY_MAX_BYTES` (45% of a container's limit when that is `auto`), or 25% of the memory available to the process (physical memory, or a smaller cgroup limit) only when that is `0` | Working-memory budget of one running query: materialised rows plus sort, grouping, `collect()`, DISTINCT and cross-product state, the rows a storage scan or lookup decodes for it, estimated conservatively as they grow, plus the HTTP body's copies of the result (charged before a write commits); a Bolt result keeps its budget until it is pulled. Over budget the query fails with 413 `query_memory_limit` (Bolt `ResourceLimitExceeded`) instead of the process being OOM-killed. The budget also bounds planning, at 16 KiB per relationship step of the statement's patterns: a statement past it is refused with the same 413 before it is planned; this planning bound is never below 320 MiB (20,480 steps, ten times the 2,048 the parser accepts), so in practice the parse limit is the limit. Since 3.8, with a ceiling, statements being planned at once share at most the query pool or that floor, never more than 80% of the ceiling; a statement waits in line for it within its admission window (then 503 `memory_pressure`, `reason: planning`), see `docs/memory-guard.md`. With a ceiling, running queries also share a pool of 75% of it and re-sample RSS as they grow; hitting either fails the query with a retryable 503 `memory_pressure`. An exact byte count works without a ceiling; `0` disables (and with it the 3.8 idle admission over the ceiling, which relies on this budget to stop a statement: an engine over its ceiling then refuses, as in 3.7.0). |
| `NAMIDB_NODE_CHARGE` | `once` | How the per-query working-memory budget counts a node value that many rows, lists or operator states hold. `once` (3.8): the node's labels and properties are charged once, when the statement first sizes it, and credited when its last holder drops it; each holder counts only its reference. Charges and credits gather in a per-thread delta that reaches the statement's ledger every 64 KiB, so a check misses less than 64 KiB per other thread working on the statement. `holder`: every holder is charged the whole node, as in 3.7 (10,000 rows holding one node with a 1 MiB property were estimated at 10 GiB). The HTTP response's copies are always charged per holder, since the JSON body copies the node for every row. |
| `NAMIDB_STATEMENT_CACHE_MAX_BYTES` | 1/16 of `NAMIDB_MEMORY_MAX_BYTES`, 4-64 MiB (64 MiB without a ceiling) | 3.8: process-wide budget of the per-namespace parse and plan caches, measured as each entry is built; an entry over a quarter of it is served but not kept, and a reclaim at the ceiling empties them. `0` keeps nothing; `NAMIDB_STATEMENT_CACHE=off` turns the caches off. |
| `NAMIDB_MEMORY_GUARD_BASIS` | `in_use` | What `NAMIDB_MEMORY_MAX_BYTES` is compared with (3.8). `in_use`: live heap bytes counted by the allocator wrapper plus shared resident pages plus the start-up baseline; RSS at the ceiling makes the allocator return its free memory first, and RSS at 105% of the ceiling refuses. `rss`: the 3.7 guard on RSS alone (the allocator wrapper still counts, an inlined thread-local add per allocation and per free that is cheaper than checking the switch, but nothing reads the count; the in-use rule of `NAMIDB_ALLOCATOR_PROMPT_IN_USE_PERCENT` then does not apply, so a small engine returns freed memory at once only from 80% RSS, and a 1 GiB engine under a sustained write load loses the protection measured with `in_use`). Any other value stops the start-up. |
| `NAMIDB_MEMORY_SMALL_PLAN` | on | Under an 8 GiB ceiling: the allocator returns freed memory at once while 30% of the ceiling or more is in use (`NAMIDB_ALLOCATOR_PROMPT_IN_USE_PERCENT`; otherwise it keeps it for mimalloc's 10 s purge delay, as 3.7.0 did, and `MIMALLOC_PURGE_DELAY` wins), guaranteed pool share at most 64 MiB, cache reclaim at 85%, idle runtime threads kept 10 s, transparent huge pages off for the process (`MIMALLOC_ALLOW_THP=1` keeps them). `0` keeps the large-engine defaults. |
| `NAMIDB_MEMORY_PURGE_IDLE_MS` | `2000` under an 8 GiB ceiling, off at 8 GiB and above or with `NAMIDB_MEMORY_SMALL_PLAN=0` | After this long with no statement running or started, the allocator's free memory is returned once (when at least 32 MiB or 1% of the ceiling is retained). `0` turns it off. |
| `NAMIDB_MEMORY_PURGE_RETAINED_PERCENT` | `10` | While the allocator returns freed memory at once (from 80% of the ceiling resident, or from `NAMIDB_ALLOCATOR_PROMPT_IN_USE_PERCENT` in use), the watchdog also returns the allocator's free memory when RSS minus the memory in use is above this share of the ceiling (at most every 5 s). `0` turns it off. |
| `NAMIDB_RUNTIME_THREAD_KEEP_ALIVE_MS` | 10 s under an 8 GiB ceiling, else 60 s | How long an idle blocking-pool thread is kept before it exits and gives its heap back. `60000` makes a read-heavy small engine that stays far from its ceiling level with 3.7.0; near the ceiling under heavy writes it holds more memory (see `docs/memory-guard.md`). |
| `NAMIDB_ALLOCATOR_PROMPT_IN_USE_PERCENT` | `30` under an 8 GiB ceiling, off at 8 GiB and above or with `NAMIDB_MEMORY_SMALL_PLAN=0` | Share of the ceiling in use (the `in_use` guard basis) from which freed memory goes back to the operating system at once, until the memory in use is 5 points under it (at least 1% of the ceiling) and RSS is under 75% of the ceiling. A sustained write load near a small ceiling stays there; a read load that holds less than this share in use keeps its freed memory for the next statement. An engine whose caches alone hold this share (for example with a cache budget of about 31% of the ceiling) stays in prompt return, and a read that reuses much working memory is then up to about 2x slower than on 3.7.0 (see the CHANGELOG Known limits). `0` turns it off (only the 80% RSS rule of `NAMIDB_ALLOCATOR_PRESSURE_RETURN` remains). |
| `NAMIDB_BOLT_MEMORY_BUDGET_BYTES` | half of `NAMIDB_MEMORY_MAX_BYTES`, or `1073807360` (~1 GiB) when that governor is disabled | Process-wide admission budget shared by framed, decoded, converted and prefetched authenticated Bolt data. An incomplete frame holds `64 KiB + 2 × wire body bytes`; at its terminator a data frame must atomically upgrade to `64 KiB + 16 × wire body bytes` or fail retryably. Use smaller batches or raise this only with matching process/cgroup headroom. |
| `NAMIDB_BOLT_PARTIAL_MESSAGE_TIMEOUT` | `120s` | Deadline from the first byte of an authenticated partial frame through framing/budget admission. `0s` disables it; a completely idle connection holds no message-memory permit and has no partial-frame deadline. |
| `NAMIDB_CORRELATED_WRITE_CHUNK_ROWS` | `128` (hard-clamped to `1024`) | Existing-node rows point-probed and hydrated at once for a write-only `UNWIND … MATCH (n {unique_key: …}) SET …`. The request parameters remain caller-owned, while old wide node values (including embeddings) are released one bounded chunk at a time. |
| `NAMIDB_SPOOL_DIR` | `/var/tmp` on Unix; native temp directory elsewhere; `/var/tmp/namidb-spool` in the official image | Disk directory for corpus-sized exact-node values and remote compaction inputs. Size it for all compacted inputs plus the new Parquet and exact-record outputs (roughly 3× the compacted live node bytes; commonly 12–15 GiB per million 1024d nodes, with extra headroom for superseded versions). The embedded Python client defaults to `<root>/.namidb-spool` for `file://` URIs and takes a `spool_dir=` argument. |
| `NAMIDB_PANIC_LOG` | unset | File that every panic is appended to (UTC timestamp, pid, thread, `file:line:col`, message, backtrace) before the process aborts, with one `O_APPEND` write per record. It rotates once to `<path>.1` past 16 MiB. Put it on a persistent volume that outlives the container and is not emptied at start (not the spool). Panics are always logged at ERROR and printed to stderr as well. |
| `NAMIDB_INDEX_BUILD_SPOOL_DIR` | compaction spool, then `NAMIDB_SPOOL_DIR` | Dedicated disk directory for external FTS/vector sort runs and immutable output bodies. |
| `NAMIDB_INDEX_DDL_FLUSH_FIRST` | on | `CREATE FULLTEXT INDEX` / `CREATE VECTOR INDEX` first flushes the memtable, so the index's base build starts with the DDL and covers every row. `0`/`false`/`off` restores the 3.7 behaviour (the build starts after the next flush). |
| `NAMIDB_INDEX_DDL_FLUSH_MAX_BYTES` | `134217728` (128 MiB) | Largest memtable the DDL above flushes; a larger one is left to the background flush. The flush is built without holding the writer, so writes go on meanwhile; this bounds how long the DDL statement takes. |
| `NAMIDB_SEARCH_FIRST_BUILD_LANE` | on | Builds the first base of a newly created full-text or vector index beside a busy compaction worker instead of after its current pass. |
| `NAMIDB_SEARCH_BASE_FETCH_CONCURRENCY` | `8` (1 to 64) | Nodes SST bodies a full-text or vector base build fetches at once (at most 1 GiB in flight). |
| `NAMIDB_SEARCH_BUILD_CHECKPOINT_MIN_BYTES` | `2147483648` (2 GiB) | Base builds whose indexed label holds fewer Nodes bytes than this write no durable checkpoints; `0` checkpoints every base build. |
| `NAMIDB_INDEX_BUILD_MEMORY_BYTES` | `268435456` (256 MiB) on the compaction rebuild path; `67108864` (64 MiB) for per-flush Search-LSM delta builders | Aggregate logical memory ceiling used by external search-index builders; corpus-sized state spills to the index spool. One explicit setting overrides both paths, so size it for the larger full-corpus rebuild. |
| `NAMIDB_VECTOR_BUILD_THREADS` | the build slots, at most 8 | 3.8: threads of an external vector (V5) base build; `1` builds serially. A build gets no more threads than `NAMIDB_INDEX_BUILD_MEMORY_BYTES` funds; the artifact is byte for byte the serial one. |
| `NAMIDB_INDEX_BUILD_DUTY_ADAPTIVE` | on | 3.8: while statements run, maintenance runs at the higher of the configured duty and the CPU the statements leave idle less 10%. `0` keeps the fixed duty. |
| `NAMIDB_COMPACTION_BUCKET_CONCURRENCY` / `NAMIDB_COMPACTION_FETCH_CONCURRENCY` | the build slots, at most 4 / `8` | 3.8: node and edge buckets of one compaction pass merged at once, and input SSTs each merge fetches at once (3.7: one bucket, one input at a time). |
| `NAMIDB_COMPACTION_WRITE_PRESSURE_FIRST` | on | 3.8: under write pressure (L0 at the soft stall, or half the hard bound) a compaction pass runs first builds, then node and edge merges, then the other search work, and plans no opportunistic vector rebuild. `0` keeps the 3.7 order. |
| `NAMIDB_COMPACTION_TIERED_DRAIN` | off | 3.8, opt-in: a bucket over `NAMIDB_COMPACTION_MAX_L0_INPUTS` that still holds an earlier tiered output merges its oldest run into the levels instead of tiering another run back into L0. |
| `NAMIDB_COMPACTION_KEY_RANGE_PARTITIONS` / `NAMIDB_COMPACTION_PARTITION_BYTES` | off / `268435456` (256 MiB) | 3.8, opt-in: node and relationship merges take only the level SSTs whose key ranges overlap their L0s and write one SST beside the others, coalescing neighbours up to the partition size, where that rewrites fewer bytes. 3.7.0 reads such levels and merges them back. |
| `NAMIDB_SEARCH_LSM_MAX_SEGMENTS` | `24` | Live-segment ceiling per active vector/full-text generation. Values must be at least `2` and are capped at `32`, the most any reader accepts. A flush is never refused by it: an embedded `flush()` first consolidates the index's deltas (a bounded, search-only compaction that never merges node tables); the server's off-lock flush goes past it, up to `32`, while the server runs that consolidation first in its next compaction pass. Only at `32` does a flush wait (a few seconds) for it. An exactly proven-empty event needs no slot. |
| `NAMIDB_SEARCH_LSM_COMPACT_SEGMENTS` | `min(MAX_SEGMENTS - 2, 4)`, at least `2` | Size-tiered delta compaction: the newest this-many deltas are consolidated in one delta-only pass once none of them is more than twice the newer ones combined (deltas under 1 MiB always qualify), so a consolidated delta waits for peers of its size and each row is rewritten O(log n) times instead of on every pass. With twice this many segments the newest run is merged whatever its sizes. |
| `NAMIDB_SEARCH_LSM_VECTOR_BASE_DELTA_ROWS` | `32768` | Rebuilds a vector index's clustered (IVF) base once its flat exact deltas hold this many mutation rows, because every query scans flat deltas in full. An idle index (no new delta for 60 s) also folds any tail of at least 1024 rows and 1/64 of its base. Must be positive. |
| `NAMIDB_SEARCH_LSM_VECTOR_BASE_GROWTH_PERCENT` | `25` | 3.8: a vector base rebuild is due at the larger of `NAMIDB_SEARCH_LSM_VECTOR_BASE_DELTA_ROWS` and this share of the base, so a large base is no longer rebuilt every 32k rows. `0` keeps the 3.7 rule. |
| `NAMIDB_SEARCH_LSM_VECTOR_BASE_MAX_DELTA_ROWS` | derived | 3.8: the most rows the flat tail of a vector index may hold; past it a rebuild is planned even under write pressure. Unset, it is derived per index from what the two caches below hold at its dimension (75 % of it, never below 3.7's 32,768 rows nor above 131,072): 32,768 at 768 and 1,024 dimensions with their defaults, 131,072 at 128. Every query scans the tail exactly, and a tail larger than the caches is re-scored from pages (measured, 768 dimensions: about 0.3 s p50 at 65,536 rows and 0.75 s at 131,072, against 23 ms at 32,768), so set it only together with the caches. The caches are shared by every vector index of the engine, so the derived cap assumes one busy vector index per engine. With a large base at 128 dimensions a tail near 131,072 rows answers a static query about 0.5 ms slower than 3.7.0's largest tail did (faster over a rebuild cycle); `65536` caps that. |
| `NAMIDB_VECTOR_CODE_CACHE_BYTES` / `NAMIDB_VECTOR_DELTA_EXACT_CACHE_BYTES` | `67108864` (64 MiB) / `134217728` (128 MiB) | Process-wide budgets of the resident codes and decoded f32 rows of the flat vector tail (budgets of their own, outside `NAMIDB_CACHE_MAX_BYTES`, emptied under memory pressure; a segment a compaction merged away leaves them at once). The default flat-tail cap is derived from them, so raising them lets the tail grow (up to 131,072 rows) before a rebuild; `512 MiB` / `1 GiB` held a 131,072-row tail at 768 dimensions (54-63 ms p50). `NAMIDB_VECTOR_DELTA_EXACT_CACHE_BYTES=0` keeps no rows (the 3.7 page re-score) and the 3.7 tail bound. |
| `NAMIDB_SEARCH_LSM_VECTOR_BASE_MAX_INPUT_BYTES` | half the process's cgroup memory limit; unbounded without one | Largest total of Nodes SST bytes the rebuild above may read: a base rebuild holds a large share of its input in memory, so past this size flat deltas are kept (queries stay exact, only slower) rather than risking the memory limit. |
| `NAMIDB_SEARCH_LSM_BASE_COMPACT_BYTES` | `8589934592` (8 GiB) | Triggers a full authoritative Base rebuild when accumulated **Delta** descriptor bytes reach the threshold. The existing Base size is deliberately excluded, so a large clean Base does not rebuild forever. Must be positive. |
| `NAMIDB_SEARCH_LSM_BASE_STALE_PERCENT` | `800` | Triggers a full Base rebuild when accumulated Delta mutations reach this percentage of the current live corpus (`800` = 8×). Must be positive. |
| `NAMIDB_SEARCH_LSM_FORCE_BASE_COMPACTION` | `false` | Boolean one-shot debt-repayment trigger. It rebuilds only when Delta/proven-empty debt exists; a clean singleton Base remains idle. A `ShadowOnly` segment always schedules Base repair independently of this flag. |
| `NAMIDB_SIDECAR_SORT_MEMORY_BYTES` | `8388608` (8 MiB) | Per-collector external-sort buffer for unique, equality and label sidecars (minimum 64 KiB). Checksummed runs merge with bounded fan-in; corpus-sized keys/postings live on the spool, not in RAM. |
| `NAMIDB_LEGACY_PROPERTY_INDEX_MAX_BYTES` | `0` (disabled) | Rolling-downgrade-only cap for also emitting the old monolithic bincode property sidecar. Current writers emit authoritative PagedV2 directly; a positive value enables the legacy mirror and fails the build if it would cross the cap. |
| `NAMIDB_ADJACENCY` | ON (unset) | In-memory CSR adjacency shared across snapshots, keyed by the immutable edge SSTs of each relationship type and direction, so commits that do not flush or compact that type keep it. Graph expansions that do not read relationship properties use it once it is built; it is built in the background after repeated demand (incrementally after a flush), and until then the paged SST path answers. Its share of `NAMIDB_CACHE_MAX_BYTES` is requested as the larger of 512 MiB and a quarter of that maximum unless `NAMIDB_ADJACENCY_BUDGET_MIB` is set; a type whose CSR does not fit stays on the paged path. `0`/`off` disables it; `1`/`on` also routes property-bearing edge reads of the embedded API through it and builds inline. |
| `NAMIDB_NODE_CACHE` | ON | Cross-snapshot `NodeView` lookup cache. |
| `NAMIDB_NODE_CACHE_BUDGET_MIB` | unset: a quarter of `NAMIDB_CACHE_MAX_BYTES`, reserved before the other tiers are fitted into the rest | Explicit node-view cache request in MiB; when set, it is fitted proportionally with the other tiers' requests (the 3.6 plan, where 256 MiB was the default request and got about 65 MiB of the 1 GiB default). |
| `NAMIDB_CACHE_ELASTIC` | on | Elastic cache budget (3.8): the RAM range pages, decoded full-text blocks, node views and CSR adjacency lend unused room to a tier that is full and missing, inside `NAMIDB_CACHE_MAX_BYTES`, never below a quarter of a tier's planned share, and a lender takes its share back when it needs it. `off` keeps the fixed 3.7 shares (and the range tier's idle decay off); a replica process still divides one node-view share between its followers (3.7 gave each follower a share; only the 3.7.0 image does that). |
| `NAMIDB_CACHE_REBALANCE_MS` | `1000` | Interval of the elastic cache budget's rebalancing tick; one tick moves at most 2 % of the cache maximum. |
| `NAMIDB_CACHE_IDLE_SECS` | `900` | Idle ageing (3.8): node views, decoded text blocks and CSRs not used for this long are evicted (a sweep every quarter of it) while their tier holds more than a quarter of its share, and the RAM range tier's target drops by a tenth of its share per idle period, to that quarter, while it misses at most one lookup in a thousand. `0` turns idle ageing off. |
| `NAMIDB_NODE_CACHE_DEAD_SWEEP_SECS` | `5` | Interval of the sweep that drops node views of superseded node-data generations (3.8; 3.7 kept them until capacity eviction). `0` turns it off. The elastic cache budget judges what a tier may lend by its peak over the last 30 s or two sweep periods, whichever is longer. |
| `NAMIDB_CACHE_RECLAIM_SHED` | on | Under memory pressure, shed part of the elastic cache tiers (least valuable first, at most half of each) before clearing every cache (3.8). `0` clears them all at once, as 3.7 did. |
| `NAMIDB_SEARCH_HYDRATE_PROJECTED` | off | `1`: search procedures whose statement reads only some properties of a hit (`RETURN node.id`) try the projected route first, which neither decodes nor caches the whole record when it accepts (3.8). Off by default: for top-k hit sets the route usually declines (a sparse read of a few rows is cheaper than their property pages) and the attempt costs a few percent of CPU. |
| `NAMIDB_NODE_CACHE_EVICTION` | `s3fifo` | Node-view cache eviction. The default keeps views that are hit again over views a scan touched once (a small probation queue, a main queue and remembered keys); `fifo` restores the 3.6 first-in-first-out order. |
| `NAMIDB_NODE_CACHE_SHARDS` | one per 4 MiB of node-view capacity, at most 64 | Independently locked parts of the node-view cache (a power of two, 1 to 256); `1` is one lock for the whole cache. |
| `NAMIDB_SNAPSHOT_NODE_CACHE_MAX_BYTES` | min(`1048576`, `NAMIDB_CACHE_MAX_BYTES / 64`) | Exact-byte ceiling for the short-lived node-view cache owned by one active snapshot/query. `0` disables this L1 without disabling the shared cache. |
| `NAMIDB_SNAPSHOT_ROW_GROUP_CACHE_MAX_BYTES` | min(`1048576`, `NAMIDB_CACHE_MAX_BYTES / 64`) | Exact-byte ceiling for decoded Parquet row groups retained by one snapshot when no shared SST cache is attached. At most two groups are retained; an oversized group is used once and released. |
| `NAMIDB_SNAPSHOT_EDGE_READER_CACHE_MAX_BYTES` | min(`1048576`, `NAMIDB_CACHE_MAX_BYTES / 64`) | Exact-byte ceiling for range-reader metadata retained by one graph snapshot, additionally capped at 32 immutable edge objects. Data pages remain in the shared RAM/NVMe range cache. |
| `NAMIDB_SST_CACHE` | ON | Raw SST body and decoded SST cache tiers. |
| `NAMIDB_FACTORIZE` | OFF | Factorized intermediate results in the executor. |
| `NAMIDB_VECTOR_FILTER_ID_CANDIDATE_CAP` | `8192` | Maximum complete sidecar IDs used lazily when a `.vg` cannot apply any filter group; `0` disables this fallback. |
| `NAMIDB_VECTOR_NATIVE_SKIP_MEMBERSHIP` | ON | Filtered vector search (3.8): a filter the vector index decides natively (every conjunct a String/Bool equality or `IN` on a property the index keeps postings for) is answered without building its exact member set, which only re-checked native hits and, the first time a value was seen after a restart, read the filter's column over the whole label. Up to `NAMIDB_VECTOR_NATIVE_DELTA_HYDRATE_MAX` (default `4096`) unflushed rows; above that, or if a native round under-fills and the member scan is needed, the set is built as before. Counted by `namidb_filter_membership_skipped_total{reason}`. `0` (or `NAMIDB_VECTOR_FILTER_LEGACY=1`) restores 3.7. |
| `NAMIDB_VECTOR_MEMBER_SCAN_EXACT` | OFF | 3.8, opt-in: `1` (or `true`, `on`) makes the member scan of a filtered vector search (the pass over every page's RaBitQ codes that answers a filter whose members an ANN probe keeps missing) return the exact top-`k` of its members. By default, as in 3.7, it re-ranks the rows whose estimate, widened by twice the code's statistical error bound, can still reach the `k`-th best; that bound fails now and then, and a true top-`k` member is then missed (21 of 57,600 searches at 16 dimensions in one test). With `1` the bound is the one that cannot fail (the code's error times the query's distance from the page centre) and every row it admits is re-ranked, with no cap on their count: more rows are read and scored exactly (on synthetic sets 2-10 times as many at 16-64 dimensions and 1.8-5.1 times the member scan's warm latency, 1.5-2.3 times cold; at 384 dimensions 3.9 times the rows and 2.8 times the latency), and the candidate list can grow past the search workspace's planned share for a large tight member cluster. Other routes (the native filter, the member probe, the exact flat route) are unchanged. |
| `NAMIDB_FILTER_MEMBERSHIP_BACKGROUND` | ON | A filter's member set over the flushed corpus is built once per process on a background task, never by the statement itself: every statement that needs it waits for that one build until its own deadline, and a statement that times out leaves the build running, so the next statement is answered from it. `0` restores 3.7 (each statement reads the column itself and loses the read at its timeout). |
| `NAMIDB_FILTER_MEMBERSHIP_BUILDS_MAX` | `2` | Background member-set builds (and, separately, property partitions) that read at once; further builds queue. |
| `NAMIDB_FILTER_MEMBERSHIP_BUILD_TIMEOUT` | `300s` | Deadline of one background build; a build that fails or times out backs off before it is retried. |
| `NAMIDB_FILTER_MEMBERSHIP_QUEUE_MAX` / `NAMIDB_FILTER_MEMBERSHIP_QUEUE_MAX_PER_NAMESPACE` | `64` / `16` | 3.8: background filter-set builds waiting to start (in the process / per namespace; at least 1). Past the bound a statement reads its filter set itself, as in 3.7. Builds start in arrival order, their deadline counts from the queue, and a build is cancelled when every statement waiting for it has gone. |
| `NAMIDB_FILTER_PARTITION_MAX_VALUES` | `1024` | A single String/Bool equality or `IN` filter that has to read its column builds the property's partition instead: one pass collects every value's members, so each later value of that property needs no read. A property with more values (or whose partition exceeds `NAMIDB_FILTER_CACHE_MAX_BYTES`) is abandoned and each value is read on its own. `0` turns partitions off. |
| `NAMIDB_WARM_FILTER_SETS` | ON | At open, after the existing warm-up, build the partition of every vector index's native filter properties, so the first filtered search after a restart (when it needs a member set) reads no column. It is the `filter_sets` warm-up phase: `/v0/health?ready=warm` waits for it for at most `NAMIDB_WARM_FILTER_SETS_MAX_WAIT` (default `20s`), then it goes on in the background. Skips labels over `NAMIDB_WARM_FILTER_SETS_MAX_ROWS` (default `2000000`) rows. |
| `NAMIDB_VECTOR_PROBE_FLOOR_ROWS` | unset (`pages`) | Probe width of a vector index with RaBitQ codes. Unset (or `pages`, `0`): 3.7's floor of 128 leaves for every `k` (`ef / 4` leaves above `ef = 512`; below `ef = 64` the same floor unless `NAMIDB_VECTOR_EF_NARROWS_PROBE=1`). `fast` (opt-in, with `NAMIDB_VECTOR_RERANK_FIRST=half` the faster, less accurate setting of earlier 3.8 builds): a search for fewer than 32 neighbours probes at least 28,000 rows of the leaves nearest the query at `ef = 64`, scaled with `ef` both ways and never wider than the 128-leaf floor; a search for 32 or more (a filtered search's over-fetch counts) keeps the 128-leaf width. On the real Cohere 200k x 768 set through the server, over one index, `fast` + `half` gave recall@k 0.980 / 0.970 / 0.960 at `k` = 1 / 10 / 31 against 0.989 / 0.983 / 0.979 for the default and 3.7.0 (same answers), for 9-23 % more queries per second at `k = 10`. Not calibrated on a larger set. A number sets a floor in rows (narrowed by `ef` below 64, not capped). `NAMIDB_VECTOR_MIN_NPROBE`, when set, keeps its page floor. |
| `NAMIDB_VECTOR_EF_NARROWS_PROBE` | unset | 3.8, opt-in: `1` lets an `ef` below 64 narrow the probe floor of a vector search in proportion (`ef: 16` probes a quarter of it): faster and less accurate. Unset, as in 3.7, an `ef` below 64 probes and answers what `ef` 64 does. Over the Cohere 200k x 768 index 3.7.0 built, recall@10 at `k = 10`: 0.984 by default at any `ef` up to 64; with the narrowing 0.950 at `ef` 32 and 0.885 at `ef` 16. |
| `NAMIDB_VECTOR_RERANK_FIRST` | `legacy` | First exact re-rank wave of a `k <= 128` vector search: `legacy` (the default; also `3.7` or `off`) re-ranks 3.7's best `8k` estimates; `half` (opt-in) re-ranks the best `4k` plus every candidate whose code bound reaches the `k`-th best estimate for `k >= 32` (3.7's `8k` below); `bound` (opt-in) re-ranks `max(2k, k + 16)` plus the bound-reaching candidates. The smaller waves re-rank fewer rows but miss the rows whose probabilistic code bound failed: over one Cohere 200k index `half` gave recall@100 0.9667 against 0.9682 for `legacy` and 3.7.0; on the first 20,000 Cohere rows, which the default probes whole, it returned the exact top 32 for 91 % of queries against 99.7 %; and on a 40,000-row 8-dimension store it missed neighbours at `k` >= 32 that 3.7.0 and `legacy` return. Case and surrounding spaces are ignored; any other value logs a warning and keeps `legacy`. |
| `NAMIDB_VECTOR_FASTSCAN` | ON | RaBitQ vector probe (3.8): the query is rotated once per search and each probed page is scanned with 4-bit lookup tables quantized to bytes (NEON on aarch64, AVX2 when the x86-64 CPU has it, a portable loop otherwise); rows the quantized estimate cannot place are skipped and the rest are scored with the exact table, so the candidates are those of the exact table. The rotated-once estimates match 3.7's per-page table only up to float rounding: a rare query can re-rank a slightly different candidate set, and returned scores stay exact (on the Cohere 200k x 768 set, 1,000 queries at each `k` from 1 to 100, the answers were the same as with `0`, and over an index 3.7.0 built the same as 3.7.0's). `0`/`off`/`false` restores the 3.7 per-page rotation and byte table (with the default probe floor and first re-rank wave, the 3.7 vector path for `ef >= 64`). |
| `NAMIDB_VECTOR_SCAN_CACHE_BYTES` | `NAMIDB_CACHE_MAX_BYTES / 16` | Exact-byte budget of the decoded RaBitQ scan pages (cache tier `vector_scan_pages`, in addition to `NAMIDB_CACHE_MAX_BYTES`): a probed page kept there is scanned without reading or checksumming its code block again. About 120 bytes per 768-d row (24 MB for 200k rows, measured). Pages not used since the clock's last pass are evicted first; the memory guard's cache reclamation empties it. A page the tier cannot hold (and every page with `0`) is scanned the 3.7 way, since decoding a page for one search costs more than it saves. |
| `NAMIDB_HYBRID_TEXT_FILTER_CANDIDATE_CAP` | `65536` | Maximum authoritative FTS candidates hydrated while refilling a filtered hybrid sparse leg; reaching it switches to the exact flat fallback. |
| `NAMIDB_EDGE_POINT_MAX_ENTRY_BYTES` | `0` (unlimited) | Optional hard ceiling for one complete relationship record in an exact `(source,target)` point sidecar. A positive limit is enforced explicitly by flush/compaction; crossing it fails the build rather than silently omitting `.epidx`. |
| `NAMIDB_EDGE_POINT_MAX_SST_BYTES` | `0` (unlimited) | Optional hard ceiling for one complete exact-edge sidecar per forward SST. A positive limit is enforced explicitly by flush/compaction; crossing it fails the build rather than silently dropping the accelerator. |
| `NAMIDB_EDGE_DECODE_MAX_BYTES` | `67108864` (64 MiB) | Maximum materialised adjacency bytes for a single legacy partner block. Larger supernodes require paged expansion; corrupt degrees are rejected before allocation. |
| `NAMIDB_EMBED_PROVIDER` | unset | Remote embedder for `load-vault --embed` (`openai`/`voyage`/`cohere`/`gemini`/`jina`; needs `--features remote-embedder`). |

The caches are **process-wide** — one shared set across every namespace, so a
busy tenant cannot multiply the memory limit. `NAMIDB_CACHE_MAX_BYTES` is the
aggregate hard-admission ceiling for cache-accounted entry weights. Allocator
and hash-table costs are included through conservative per-entry weights, and
SST path/manifest metadata has its own bounded tier. Values retained by an
active query after cache eviction remain request working-set bytes rather than
cache residency. The legacy per-tier knobs remain compatible ceilings; when
their sum is larger than the aggregate maximum, NamiDB scales every active
ceiling proportionally and deterministically. No single cache entry is
admitted when its deep estimated weight exceeds its assigned tier.

Current V5/VG6 vector and FT3/FT4 full-text readers do **not** put the corpus in
that decoded-index pool. They retain bounded routing/dictionary metadata and
fetch immutable pages through the shared RAM/NVMe range cache while charging
candidate heaps and decoded pages to `NAMIDB_SEARCH_WORKSPACE_MAX_BYTES`.
Consequently a ten-million-vector namespace does not require a
ten-million-vector RAM cache: smaller cache/workspace settings trade warm
latency and concurrency for more range reads, not correctness. Literally zero
RAM is still impossible because active query state, network buffers, the
memtable, and bounded metadata must live somewhere.

`NAMIDB_SEARCH_INDEX_CACHE_MAX_BYTES` remains the shared pool for legacy
monolithic `.vg`/`.ft` readers. Unused text capacity is available to vectors
and vice versa; an explicit reservation is carved out of, and never increases,
`NAMIDB_CACHE_MAX_BYTES`. Admission estimates serialized expansion before a
full-body GET/decode. If a valid monolithic index does not fit, NamiDB returns
HTTP 500 with `code: "search_index_cache_capacity"` (not retryable: a
configuration problem; Bolt `DatabaseError`) instead of silently selecting an
`O(corpus)` scan. Missing,
stale, legacy-unsupported, or corrupt optional indexes retain their
correctness-preserving exact fallback.

Keep additional headroom outside the cache budget for memtables, active
queries, compaction, allocator metadata, and the RSS admission rail described
below. The legacy knobs are
`NAMIDB_SST_CACHE_BUDGET_MIB` (256), `NAMIDB_DECODED_NODE_RG_CACHE_BUDGET_MIB`
(256), `NAMIDB_SST_METADATA_CACHE_BUDGET_MIB` (64),
`NAMIDB_EDGE_STREAM_CACHE_BUDGET_MIB` (256),
`NAMIDB_EDGE_READER_CACHE_BUDGET_MIB` (256),
`NAMIDB_PROPERTY_SIDECAR_CACHE_BUDGET_MIB` (512),
`NAMIDB_BLOOM_FILTER_CACHE_BUDGET_MIB` (64),
`NAMIDB_TEXT_INDEX_CACHE_BUDGET_MIB` (512), and
`NAMIDB_VECTOR_INDEX_CACHE_BUDGET_MIB` (512),
`NAMIDB_CACHE_PATH_REGISTRY_BUDGET_MIB` (32), plus the existing
`NAMIDB_NODE_CACHE_*` and `NAMIDB_ADJACENCY_*` pools. Legacy values are MiB;
the two search-index requests are combined into the shared pool when no
explicit reservation is set. `NAMIDB_CACHE_MAX_BYTES` and
`NAMIDB_SEARCH_INDEX_CACHE_MAX_BYTES` are expressed as exact bytes.
When the requests do not fit the maximum, each tier gets a share in
proportion to its request, but since 3.8 never less than a working floor
(or its own smaller request): raw SST bodies and edge readers
`min(128 MiB, max/16)`, SST metadata and bloom filters `min(64 MiB, max/32)`,
the path registry `min(32 MiB, max/64)` and the decoded search indexes
`min(256 MiB, max/8)`, where `max` is what is left for the proportional tiers
after the projected-read, node-view and explicit search reservations. The
floors are logged at start. An explicit budget below its floor is honoured
with a warning and `namidb_cache_tier_below_floor{tier} 1`;
`namidb_cache_tier_floor_bytes{tier}` reports the floors and
`namidb_cache_tier_oversize_rejections_total{tier}` the entries a tier refused
because a single entry was larger than the tier.
This ceiling covers retained cache entries; memtables, active query rows,
transient flush/compaction work, and writer-local reconstructible
property/uniqueness maps are separate. Those writer-local maps are not charged
to `NAMIDB_CACHE_MAX_BYTES`; an RSS pressure pass clears them
through weak registrations, without extending a namespace's lifetime. The
official image also bounds glibc allocation arenas so dropped large-index
working sets are returned instead of accumulating per-thread arenas.
Authenticated Bolt framing is admitted before a large body allocation or
PackStream decode. A partial frame grows a fail-fast raw-memory lease at
`64 KiB + 2× wire bytes`; once its terminator arrives, a non-control frame must
atomically upgrade that same lease to the `64 KiB + 16× wire bytes` decoded
working set. The shared `NAMIDB_BOLT_MEMORY_BUDGET_BYTES` lease follows the
message through parameter conversion, execution and RUN prefetch. An early
RSS admission also takes a process-wide RAII reservation for that projected
headroom through request handling, followed by the ordinary execution-time
check to cover unrelated allocations.
Small bounded pressure-relief controls (`PULL`, `DISCARD`, `COMMIT`,
`ROLLBACK`, `RESET`, `GOODBYE`, `LOGOFF`) bypass data admission so clients can
drain results, release a transaction or recover under pressure. No task waits
while holding partial permits, and the partial-frame timeout releases a
slowloris's bounded raw-memory lease.
Node Parquet outputs, exact-record values and remote compaction inputs stream
through anonymous files in `NAMIDB_SPOOL_DIR`; only bounded Arrow batches,
compact B+tree pages and multipart windows remain in RAM. The files are
synced before mmap/upload so delayed allocation errors surface early and dirty
pages can be reclaimed, then unlinked/removed automatically on success,
failure, or process exit. Corpus-sized flush builds are process-wide
single-flight even if their caller disconnects. Do not
point this at a RAM-backed `/tmp`/`tmpfs` for large vector corpora. During a
full-backlog node compaction, every mapped input coexists with the new Parquet
output and its exact-record value spool. Provision local disk for
`sum(inputs) + parquet_output + exact_record_output` — roughly 3× the compacted
live node bytes, plus headroom for superseded versions. The official image
defaults to `/var/tmp/namidb-spool`, and the example Compose file mounts a
dedicated volume there.
Current node SSTs pair Parquet with a rollback-compatible `.nloc2` sidecar:
the 2.0.5 `NodeId → row ordinal` tree remains its prefix, followed by a
range-readable `NodeId → compressed exact record` tree. Point updates fetch
that record instead of hydrating an unrelated wide Parquet page. Compaction
maps both local inputs and remote spools, activates each source only when its
manifest key range reaches the merge frontier, and retains at most 64 decoded
rows per active node source. Upgrading a settled 2.0.5 SST can therefore attach
only `.nloc2`; fresh `.vg` vector and `.ft` full-text generations, their object
IDs and durable build markers remain unchanged.
For a process-wide server safety rail, set `NAMIDB_MEMORY_MAX_BYTES` above the
cache budget and expected memtable/compaction headroom. The value may be an
exact byte count or `auto`; the latter takes 90% of a finite cgroup v2/v1 hard
limit and refuses to start without one, rather than guessing from shared host
RAM. It measures RSS on
Linux/macOS and working set on Windows, reclaims shared caches and writer-local
reconstructible maps at 90%, and stops admitting new Cypher work at the
configured byte ceiling. Queries that are already running are bounded by the
per-query working-memory budget (`NAMIDB_QUERY_MEMORY_MAX_BYTES`, by default
half of this ceiling, with a shared pool of three quarters of it for all
running queries) and stop with a typed 413/503 rather than growing until the
kernel kills the process. Without a ceiling the per-query budget still
defaults to a quarter of the memory available to the process, so a single
query can never take the whole machine. A process-wide 500 ms watchdog performs the same
single-flight reclamation while the server is idle or a background
flush/compaction is running; reclamation no longer waits for the next request.
Authenticated `POST /v0/admin/flush` remains available as a pressure-relief
operation and is serialized process-wide. The route is outside the ordinary
HTTP timeout and the storage task survives client disconnection, so an
operator cannot strand a memtable halfway through a relief flush; the global
request cap still bounds callers waiting for it. In multi-tenant mode, a
hard-pressure flush may target an already-open namespace, but will not recover
a cold namespace that has no live memtable to release. Flush and compaction
can temporarily amplify memory, so this rail does not replace an OS-enforced
container/cgroup limit or correctly-sized headroom for an already-running
operation. The official Compose example supplies a 4 GiB hard limit and uses
`auto`, so both safeguards are active by default there. The admission governor belongs to
`namidb-server`; the embedded Python client has its own per-query limits
(see [`crates/namidb-py/README.md`](./crates/namidb-py/README.md)).

Authenticated `POST /v0/admin/compact` is the companion catch-up operation: it
drains L0 completely and blocks until the drain has landed, rather than waiting
for the incremental periodic scheduler. Run it after a bulk load. Background
compaction is deliberately one bucket per tick, which is right for steady state
and wrong immediately after an ingest: an L0 left hundreds of files deep makes
the *next* load an order of magnitude slower, because every write re-reads a
taller stack. The response is a JSON summary — `passes`, `l0_before`,
`l0_after`, `source_ssts_removed`, `new_ssts_written`, `manifest_version`, and
`truncated` (true only when the drain hit its 128-pass bound and should be run
again). Like flush, the route sits outside the HTTP request timeout — a real
drain legitimately runs for minutes — is gated on the write role, and shares
the same process-wide single-flight permit, so a second caller gets `503` with
a retryable message instead of preparing the same merges twice. The
multi-tenant twins are `POST /:namespace/v0/admin/compact` and the
default-namespace `POST /v0/admin/compact`. For example, pair
`NAMIDB_MEMORY_MAX_BYTES=3758096384` (3.5 GiB admission) with
`docker run --memory=4g ...` (4 GiB hard containment).

One immutable manifest body and one versioned pointer are intentionally
written per durable commit. During a long load, hundreds of small versions
(for example, 345 versions / 36 MiB) are therefore normal temporary history,
not an unbounded leak. The background janitor removes manifest and pointer
versions below the oldest live-reader horizon once
`NAMIDB_SWEEP_MIN_AGE` has elapsed (24 h by default), provided periodic
maintenance is enabled (`NAMIDB_COMPACTION_INTERVAL` is non-zero) and
`NAMIDB_SWEEP_DELETE=true`. With deletion disabled the same pass is dry-run
only. The horizon protects readers exactly; the age window protects a body
uploaded just before its CAS, so lower it only when that object-store race
window is well understood.

To keep that history on purpose, set `NAMIDB_RESTORE_POINT_RETENTION` (e.g.
`7d`): every committed version of the window stays restorable, `GET
/v0/admin/restore-points` lists them, and `POST /v0/admin/backup` with
`"as_of": "<RFC 3339 instant>"` copies the namespace exactly as it was then.
The cost is what the namespace writes during the window; see
[`docs/architecture/restore-points.md`](./docs/architecture/restore-points.md).

The server also takes durability/backpressure knobs for critical workloads:

| Flag (env var) | Default | What it does |
|---|---|---|
| `--memtable-flush-bytes` (`NAMIDB_MEMTABLE_FLUSH_BYTES`) | 64 MiB, at most 1/16 of `NAMIDB_MEMORY_MAX_BYTES` | Flush as soon as a committed write crosses this — bounds the un-flushed working set by bytes, not just the flush interval. |
| `--memtable-stall-bytes` (`NAMIDB_MEMTABLE_STALL_BYTES`) | 256 MiB, at most 1/8 of `NAMIDB_MEMORY_MAX_BYTES` | Soft write backpressure so a burst loader can't OOM the process between flushes. |
| `--writer-lock-timeout` (`NAMIDB_WRITER_LOCK_TIMEOUT`) | 30s | Cap how long a foreground write/DDL waits for the writer; a stuck writer returns 503 fast instead of growing an unbounded queue. |
| `--query-timeout` (`NAMIDB_QUERY_TIMEOUT`) | 30s | Wall-clock budget for a single read query (HTTP and Bolt), counted from when the statement arrived, so time spent in the admission queue is part of it; a runaway scan aborts with a timeout error instead of pinning a worker. `0s` = unbounded. |
| `--write-timeout` (`NAMIDB_WRITE_TIMEOUT`) | 60s | Wall-clock budget for a single write statement — its own default, deliberately larger than the read budget. For a bulk load, set `NAMIDB_WRITE_TIMEOUT=0s` (unbounded) or chunk the writes into smaller statements. `0s` = unbounded. |
| `--fence-policy` (`NAMIDB_FENCE_POLICY`) | `steal` | What a writer does when another process claims its namespace. `steal` reopens and takes it back, which suits a single server. `yield` leaves it to the new owner and keeps the writer degraded until the process (or, in multi-tenant mode, the namespace) is opened again; use it when a control plane decides which node owns each namespace. |
| `NAMIDB_COMMIT_ACK` (3.8) | `pointer` | Where a write commit is acknowledged. `pointer` waits for the manifest pointer create, as in 3.7 (two object-store round trips). `body` acknowledges once the WAL segment and the manifest body have landed (one round trip), and creates the pointer right after. A writer that dies in between loses nothing, because the next claim publishes the pointer. In `body` mode, manifests are stamped storage format 5, which 3.7 refuses; before rolling back, start 3.8 once in `pointer` mode. Any other value stops the start-up. See [`docs/commit-ack.md`](./docs/commit-ack.md). |
| `NAMIDB_SWEEP_IDLE_WAIT` (3.8, env only) | `30s` | How long a periodic orphan sweep waits after it is due (a process starved of CPU can start it later). It waits for compaction to go idle, then (the last 5 s of this wait, at least 5 s) for the steps in flight to install so it runs between two compaction steps, the next step waiting for it; if a step still runs then, the sweep runs beside it, keeping what the steps in flight read and write (see `NAMIDB_SWEEP_BESIDE_STEPS`). Before 3.8 it waited for idle without a limit, so under sustained ingest it never ran and superseded objects piled up in the store. `0s` never waits for idle. |
| `NAMIDB_SWEEP_BESIDE_STEPS` (3.8, env only) | on | A periodic orphan sweep that did not get the maintenance gate between two compaction steps runs beside the steps in flight: it keeps the objects of their basis manifests and every unreferenced SST object younger than the oldest step plus 15 minutes (the step's age counts a forward wall-clock step too), and leaves `build/` and restore point thinning alone. `0` waits for the gate without a bound (behind one long Nodes merge, minutes). |
| `NAMIDB_SWEEP_BUSY_BUDGET` (3.8, env only) | `5s` | How long a periodic orphan sweep that runs between two compaction steps (or beside them) goes on; the next tick resumes it. Such a sweep deletes up to 16 objects at once and starts no retired-manifest load past the middle of the budget. The next step waits for it, so this bounds that wait; listing the store (not cut short) and the loads and deletions in flight at the budget can run past it, as can a process starved of CPU. `0s` removes the budget. |
| `--restore-point-retention` (`NAMIDB_RESTORE_POINT_RETENTION`) | 0 (off) | Keep every committed version of this long (e.g. `24h`, `7d`) restorable for a point-in-time backup (`as_of`). Storage grows by what the namespace writes in the window. Needs `NAMIDB_COMPACTION_INTERVAL` above zero. |
| `--http-max-body-bytes` (`NAMIDB_HTTP_MAX_BODY_BYTES`) | 16 MiB, at most what makes one request reserve 1/4 of `NAMIDB_MEMORY_MAX_BYTES` (never below 2 MiB) | Largest JSON body `/v0/cypher` accepts; larger requests get 413. 16 MiB holds several hundred 1024-dimension embeddings per request. Each request reserves about 16x its size of working memory before its JSON is decoded (16x the limit when it has no `Content-Length`), so with a small `NAMIDB_MEMORY_MAX_BYTES` send fewer large requests at a time. |
| `NAMIDB_CREATE_ONLY_HEAD_CACHE_MAX_ENTRIES` (env only) | 16384 | How many object-size answers (HEADs) of immutable SST objects the process keeps, so a write or read does not re-HEAD the same SST sidecars after every commit. `0` disables it. |
| `NAMIDB_MAX_CONCURRENT_QUERIES` (env only) | two per CPU, at least 4, adaptive | Reads that execute at once. CPUs are counted from the container's CPU quota, not the host's cores. Reads beyond this wait in a fair (first come, first served) admission queue. `0` disables the gate. Unset, the gate grows while reads queue with the CPUs idle (up to `NAMIDB_ADAPTIVE_READ_SLOTS_MAX`, 8 x the default, at least 32) and shrinks back; set, it is a fixed limit (`NAMIDB_ADAPTIVE_READ_SLOTS=1` keeps adapting). |
| `NAMIDB_ADMISSION_EARLY_REFUSE` (env only) | off | `1`: refuse a read at once (503 `overloaded`, `reason: expected_wait`) when the queue's measured drain rate says it cannot be admitted within its window. `NAMIDB_READ_QUEUE_MAX` (0: none) is a hard queue bound; `NAMIDB_READ_QUEUE_COLD_MAX` (0: none) bounds the queue while the meter has no rate (after a start, or after 10 s without the gate saturated); without them the window decides, as in 3.7. The same switch bounds the wait for a scan permit by the window (503 `overloaded`, `gate: scan`) and lets the long-read class (`gate: long`) and the live-memory bound (`memory_pressure`, `live_memory`) refuse at the end of the window; off, a read waits for its scan permit as in 3.7 (bounded by its time limit and the HTTP request ceiling) and one that waited out its window for a long-read permit or live memory is admitted. Off by default: on, it refused reads that 3.7.0 waited for and answered. |
| `NAMIDB_LONG_READ_SLOTS` / `NAMIDB_LONG_READ_MS` (env only) | 0 (off, as in 3.7; one per CPU with `NAMIDB_ADMISSION_EARLY_REFUSE=1`) / 100 | Statements that recently held their slot longer than `NAMIDB_LONG_READ_MS` share this many slots (plus the adaptive extra), so short statements keep a reserve. Off when `NAMIDB_MAX_CONCURRENT_QUERIES` is set; `0` turns it off. |
| `NAMIDB_READ_LIVE_MEMORY_PERCENT` (env only) | 80 | When resident memory outside the caches reaches this share of the memory the process may use, new reads wait for running ones, at most their admission window, and are then admitted (with `NAMIDB_ADMISSION_EARLY_REFUSE=1` they get 503 `memory_pressure`, `reason: live_memory`). `0` turns it off. |
| `NAMIDB_HTTP_SHED` / `NAMIDB_HTTP_LISTEN_BACKLOG` (env only) | off / 4096 | By default a request over `NAMIDB_HTTP_MAX_CONCURRENCY` (1024) waits for a permit without a bound, as in 3.7; `1` makes it wait at most `NAMIDB_QUERY_ADMISSION_WAIT_MS` and then refuses it (503 `overloaded`, `gate: http`). The backlog is the HTTP and Bolt accept queue. |
| `NAMIDB_HTTP_ADMIN_MAX_CONCURRENCY` (env only) | 64 | The operator routes (`/v0/admin/...`: flush, compact, sweep, backup, restore points, restore, queries, cancel) are outside the Cypher request cap, so they answer while it is full; this many run at once and the rest wait. |
| `NAMIDB_QUERY_ADMISSION_WAIT_MS` (env only) | 30000, as in 3.7, capped at half of `--query-timeout` | How long a statement waits in the admission queue, in total, for request memory, a slot and execution memory headroom (the process below `NAMIDB_MEMORY_MAX_BYTES`, room in the shared query working-memory pool) before it is refused with a retryable 503 (`code: "overloaded"` or `"memory_pressure"`) carrying `Retry-After`. Never more than half the read timeout, so a statement admitted late still has half its budget. Statements inside a Bolt explicit transaction never wait for memory. Over the memory ceiling with nothing running (3.8 idle admission), an HTTP request's body must also arrive within this wait, or it is refused (503 `memory_pressure`). |
| `NAMIDB_LOCAL_IO_THREADS` (env only) | eight per CPU, 8 to 64 | Threads that serve ranged reads of a `file://` store. |
| `NAMIDB_MAX_CONCURRENT_QUERIES_PER_NAMESPACE` (env only) | 0 (off) | In `--multi-tenant` mode, cap the concurrent reads of each namespace inside the process-wide read gate (`NAMIDB_MAX_CONCURRENT_QUERIES`), so one busy tenant cannot take every permit. |
| `NAMIDB_LOAD_AWARE` (env only) | on | The server counts running and queued reads and samples its own CPU use every 250 ms (from its cgroup inside a container, else from the process), and reports the result as `namidb_reads_admitted`, `namidb_reads_queued`, `namidb_cpu_busy_ratio` and `namidb_load_pressure{level}` on `/v0/metrics`. `0` stops the sampling and reports the level as idle at all times. |

A poisoned writer, or a fenced one under the default `steal` policy, reopens itself automatically, and `/v0/health` reports `writer: degraded` (503) until it recovers. Under `--fence-policy=yield` a fenced writer does not reopen and stays degraded. Either way a rolling deploy or an accidental second replica on the same bucket drains cleanly instead of serving stale reads behind a green check.

### Concurrent queries and overload

A burst of queries queues instead of failing. Each read first waits until
the process is below its memory ceiling and the shared query working-memory
pool has room, takes its scan permit (`NAMIDB_MAX_CONCURRENT_SCANS`) when it
scans a large label, and then takes a slot of `NAMIDB_MAX_CONCURRENT_QUERIES`
(two per CPU by default, more while reads wait on the object store with the
CPUs idle). Waiters are served in arrival order. One deadline, set when the
request arrives, covers every stage of the wait except the scan permit's,
which, as in 3.7, only the statement's time limit and the HTTP request
ceiling bound (`NAMIDB_ADMISSION_EARLY_REFUSE=1` puts it under the deadline too):
`NAMIDB_QUERY_ADMISSION_WAIT_MS` (30 s), but never more than half of
`--query-timeout` (with `NAMIDB_ADMISSION_EARLY_REFUSE=1`, also never more
than half of a smaller `timeout_ms`). A statement still waiting then is refused with a 503 and
a `Retry-After` header sized from the queue's drain rate (1-30 s plus
jitter); with `NAMIDB_ADMISSION_EARLY_REFUSE=1`, a statement that, at the
rate the queue drains, could not be admitted in time is refused at once
instead of after the wait. Every
retryable refusal carries `Retry-After` and no other answer does (see
[docs/error-contract.md](docs/error-contract.md) for every code and the
admission rules). The read timeout counts from arrival too, so a
client or proxy that bounds a request by the read timeout always hears back
from the server before its own deadline: an answer, a 504 for a statement
that ran out of time, or a 503 to retry. A client that disconnects while
queued leaves the line at once. Statements inside a Bolt explicit
transaction check memory once and never wait for it: the transaction holds
the single writer, and the memory it staged cannot drop before `COMMIT`.

The official server binary uses mimalloc as its allocator, so
`MALLOC_ARENA_MAX` only affects C libraries that call glibc's `malloc`
directly. The image no longer sets `MALLOC_TRIM_THRESHOLD_`: it froze
glibc's mmap threshold at 128 KiB, so every zstd decompression context
became an mmap/munmap pair. Do not set it. The memory governor's reclaim
asks mimalloc to return free pages at once.

### Long and heavy queries

Every read runs on a thread of its own, outside the async runtime that
serves connections, so a long or CPU-heavy query shares the CPU with the
others instead of pinning a runtime worker: health checks and short queries
keep answering while it runs, and concurrency stays bounded by
`NAMIDB_MAX_CONCURRENT_QUERIES`. A running read stops at its next
cooperative check (every few thousand rows, inside storage decode loops
too), typically within milliseconds, when any of these happens:

- its `--query-timeout` (`NAMIDB_QUERY_TIMEOUT`) passes (HTTP 504, Bolt
  `TransactionTimedOut`);
- it needs more working memory than `NAMIDB_QUERY_MEMORY_MAX_BYTES`, or the
  shared pool or process ceiling is reached (413 / retryable 503);
- an operator cancels it with `POST /v0/admin/queries/:id/cancel`;
- the HTTP client disconnects, or the HTTP request timeout
  (`NAMIDB_HTTP_REQUEST_TIMEOUT`) fires;
- the Bolt client sends `RESET` or `GOODBYE`, or closes the connection (the
  statement fails and `RESET` returns the session to READY, as in Neo4j).

A read inside a Bolt explicit transaction borrows the transaction and runs
on its connection's worker, which hands its other connections to the rest
of the runtime for the duration; it is stopped by the same limits.

### Where the time goes

`/v0/metrics` splits a write statement into phases,
`namidb_write_phase_seconds{protocol,phase}`: `resolve` (looking up the
endpoints and unique keys it matches; part of the next two), `execute` (the
plan on a private fork), `stage` (the plan on the writer), `fork_apply`
(applying a fork's writes to the writer) and `commit_wait` (waiting for the
durable commit, alone or in a group). `namidb_commit_io_seconds{part}` splits
each commit into its write-ahead-log PUT, manifest body PUT and pointer
compare-and-swap; `namidb_writer_lock_hold_seconds{purpose}` is how long
statements, flushes and compactions hold the single writer;
`namidb_store_request_seconds{class,size}` is the latency of every
object-store request (a GET until its body is read). Compaction logs one
`compaction bucket merged` line per merged bucket with its GET, merge and
PUT time, and a full-text or vector index build logs each of its phases and
how long it waited after its `CREATE ... INDEX`. With
`RUST_LOG=info,namidb::search_timing=debug` every BM25 stage logs its time
and object-store reads; with `namidb::write_timing=debug` every write logs
its phases. The slow-query warning (`--slow-query-threshold`) carries both.

`NAMIDB_STORE_MAX_INFLIGHT_READS` (default `clamp(32 x CPUs, 64, 1024)`) caps
concurrent object-store reads; `namidb_store_waits_total{class="read"}`
counts the reads that waited for a slot. `NAMIDB_STORE_OBJECT_RANGE_READS`
(default 16) caps the concurrent range reads of one SST object and
`NAMIDB_STORE_OBJECT_SMALL_READS` (default 128) its concurrent block reads
(point-index probes, record confirms);
`namidb_store_object_cap_waits_total{cap}` counts the reads that waited for
each. A malformed `NAMIDB_SEARCH_LSM_*` setting stops the server at start-up
with the variable's name.

<br />

## Repository layout

```
crates/
├── namidb-core/        # Common types, errors, schema
├── namidb-storage/     # LSM, WAL, manifest CAS, SST, URI parser, file:// CAS
├── namidb-graph/       # Property columns, CSR adjacency, graph algorithm kernels
├── namidb-ann/         # DiskANN / Vamana vector index
├── namidb-query/       # Cypher / GQL parser, optimizer, executor, BM25
├── namidb-bolt/        # Bolt wire protocol (PackStream, handshake, state machine)
├── namidb-markdown/    # Obsidian / Markdown vault → graph (+ embedders)
├── namidb-cli/         # `namidb` command-line tool
├── namidb-py/          # Python bindings (PyO3 + maturin)
├── namidb-server/      # `namidb-server` HTTP + Bolt daemon (auth, JWT, PDP)
├── namidb-mcp/         # `namidb-mcp` Model Context Protocol server
├── namidb-bench/       # LDBC-shaped synthetic bench harness
└── namidb/             # Public façade crate
```

<br />

## Documentation

| Resource | Where |
|---|---|
| Website | [namidb.com](https://namidb.com) |
| Reference docs & guides | [docs.namidb.com](https://docs.namidb.com) |
| **Engine internals (technical report)** | [`docs/ARCHITECTURE.md`](./docs/ARCHITECTURE.md) |
| Design RFCs | [`docs/rfc/`](./docs/rfc/) |
| Python bindings | [`crates/namidb-py/README.md`](./crates/namidb-py/README.md) |
| HTTP / Bolt server | [`crates/namidb-server/README.md`](./crates/namidb-server/README.md) |
| MCP server | [`crates/namidb-mcp/README.md`](./crates/namidb-mcp/README.md) |
| CLI | [`crates/namidb-cli/README.md`](./crates/namidb-cli/README.md) |

<br />

## Contributing

We develop in the open. Read [`CONTRIBUTING.md`](./CONTRIBUTING.md) and the RFCs in [`docs/rfc/`](./docs/rfc/) before you start — anything non-trivial goes through an RFC first.

<br />

## License

NamiDB is licensed under the [**Business Source License 1.1**](LICENSE).

- Free for development, testing, internal production use, and anything that doesn't compete with a hosted NamiDB offering from the Licensor.
- The Change License is **Apache License 2.0**. Conversion occurs on
  **May 18, 2029**, or on the fourth anniversary of a specific version's first
  public distribution if that is earlier, exactly as stated in [`LICENSE`](LICENSE).
- A separate commercial license is available if you need to embed or redistribute NamiDB outside what BSL allows, including running it as a hosted database service. Reach us at [`info@namidb.com`](mailto:info@namidb.com).

<br />

---

<div align="center">

<img src=".assets/logo_namidb.png" alt="NamiDB" width="120" />

### The bucket is the database.

<sub>NamiDB is built by <a href="https://namidb.com"><b>NamiDB, Inc.</b></a>, Delaware, USA.</sub><br />
<sub>© 2026 NamiDB, Inc. All rights reserved.</sub>

</div>
