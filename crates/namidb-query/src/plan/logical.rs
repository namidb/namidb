//! Logical plan IR.
//!
//! See [`docs/rfc/008-logical-plan-ir.md`](../../../../docs/rfc/008-logical-plan-ir.md).

use namidb_storage::sst::predicates::ScanPredicate;
use serde::{Deserialize, Serialize};

use crate::parser::{Expression, OrderDirection, RelationshipDirection, RelationshipLength};

/// Shortest-path variant attached to [`LogicalPlan::Expand`]. See
/// RFC-023.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum ShortestMode {
    /// Regular variable-length traversal — emit every reachable
    /// row.
    #[default]
    None,
    /// `shortestPath((a)-[*..N]-(b))` — at most one row per
    /// (source, target) pair, emitted at the first hop the target
    /// appears.
    First,
    /// `allShortestPaths(...)` — every distinct path of the minimum
    /// length.
    All,
}

/// Vector distance metric for [`LogicalPlan::VectorSearch`] (RFC-030). Mirrors
/// the builtins `cosine_similarity` / `dot_product` / `euclidean_distance` —
/// the optimizer matches a query's distance function against this to decide
/// whether a `VectorIndexDescriptor` can serve the lookup.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum VectorDistance {
    Cosine,
    Dot,
    Euclidean,
}

impl VectorDistance {
    /// The builtin Cypher function name that computes this metric.
    pub fn builtin_name(self) -> &'static str {
        match self {
            VectorDistance::Cosine => "cosine_similarity",
            VectorDistance::Dot => "dot_product",
            VectorDistance::Euclidean => "euclidean_distance",
        }
    }
}

/// Tree of relational/graph operators produced by lowering the AST and
/// consumed by the executor. See RFC-008.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum LogicalPlan {
    /// Scan all nodes carrying `label`. `predicates` is the list of
    /// single-column conjunctive predicates pushed by `optimize`
    /// (RFC-013) — empty when lowering, populated when a `Filter`
    /// directly above carried conjuncts the storage layer can use for
    /// row-group pruning. `projection` (RFC-015) is `None` when the
    /// query references the binding as a whole or no projection
    /// analysis ran; `Some(cols)` ⇒ storage decodes only those
    /// property columns plus the engine columns.
    NodeScan {
        /// `Some(label)` restricts the scan to one label; `None`
        /// fans out across every label observable through the
        /// snapshot (`Snapshot::observed_labels`). Lowering produces
        /// `None` for `MATCH (n)` without a label predicate.
        label: Option<String>,
        alias: String,
        predicates: Vec<ScanPredicate>,
        projection: Option<Vec<String>>,
    },

    /// Point-lookup by id. Lowering emits this for an inline `{_id: <expr>}`
    /// filter on a node pattern, and `optimize::unique_lookup` emits it for
    /// `WHERE elementId(n) = <expr>` / `WHERE id(n) = <expr>`. The id
    /// expression is evaluated against each row from `input` (typically
    /// `Empty`). `label = Some(L)` scopes the lookup to one column family;
    /// `label = None` (the unlabelled `MATCH (n) WHERE elementId(n) = ...`
    /// shape a GUI fetch uses) fans out across every observed label.
    NodeById {
        input: Box<LogicalPlan>,
        label: Option<String>,
        alias: String,
        id: Expression,
    },

    /// Point-lookup by a *unique* user property (RFC-pending). Lowering
    /// emits this when the AST contains an inline filter
    /// `{<unique_prop>: <expr>}` on a node pattern AND the property is
    /// declared `unique` in the schema. The executor calls
    /// `Snapshot::lookup_node_by_property(label, property, value)` —
    /// O(log n) or better depending on the storage-side index. Falls
    /// back to NodeScan + Filter when no unique property is matched on
    /// the pattern.
    NodeByPropertyValue {
        input: Box<LogicalPlan>,
        /// Explicit label scope, or the internal empty-string sentinel for a
        /// label-agnostic posting lookup over id-primary node SSTs.
        label: String,
        alias: String,
        property: String,
        value: Expression,
        /// `false`: a *unique* property — at most one match, resolved
        /// through the unique sidecar (point lookup). `true`: a non-unique
        /// `indexed` property — fan out one row per match, resolved through
        /// the equality posting-list sidecar.
        multi: bool,
    },

    /// Fan-out lookup through a declared composite equality index
    /// (`CREATE INDEX ON :L(a, b)`). `optimize::composite_lookup` emits
    /// this when a scan's top-level equality conjuncts cover EVERY member
    /// of a declared index; the executor probes
    /// `Snapshot::indexed_node_ids_by_property_tuple` and keeps an exact
    /// scan fallback for freshness declines, so results never depend on
    /// sidecar coverage.
    NodeByPropertyTuple {
        input: Box<LogicalPlan>,
        /// Explicit label scope (the declared index's label).
        label: String,
        alias: String,
        /// Members in DECLARATION order — the tuple key layout, which is
        /// why the rewrite reorders the matched conjuncts to the index
        /// definition rather than source order.
        properties: Vec<String>,
        /// Member value expressions, aligned with `properties`.
        values: Vec<Expression>,
    },

    /// Expand `source` across an edge to produce `target_alias`.
    Expand {
        input: Box<LogicalPlan>,
        source: String,
        /// Edge type filter. `None` matches any observed type
        /// (`MATCH (a)-[]->(b)`); a non-empty `Some(vec)` restricts the
        /// traversal to the listed types. The executor unions the
        /// partner lists across all listed types. `Some(vec![])` is
        /// invariant-violating — the lowering refuses to produce it and
        /// callers may panic on `vec.first().unwrap()` if they get one.
        ///
        /// Cypher `[:A]` lowers to `Some(vec!["A"])`; alternation
        /// `[:A|:B|:C]` lowers to `Some(vec!["A","B","C"])`.
        edge_type: Option<Vec<String>>,
        direction: RelationshipDirection,
        rel_alias: Option<String>,
        target_alias: String,
        /// Labels declared on the target node pattern. Empty means no label
        /// constraint; a non-empty set is CONJUNCTIVE — the matched neighbour
        /// must carry every listed label (`(a)-[:R]->(b:A:B)`). The executor
        /// uses the first as the `lookup_node` / CF scan hint and then confirms
        /// the full set, which lets OPTIONAL MATCH preserve a NULL row when a
        /// neighbour carries only some of the labels.
        target_labels: Vec<String>,
        length: Option<RelationshipLength>,
        /// `true` for `OPTIONAL MATCH`: emit a row with `target=NULL`
        /// when no neighbour matches.
        optional: bool,
        /// `true` when `target_alias` was already bound in scope before
        /// this Expand (LDBC IC01-shaped path-existence patterns:
        /// `MATCH (p), (f) ... MATCH (p)-[:KNOWS*1..3]-(f)`). The
        /// executor must NOT overwrite the existing binding; instead,
        /// at every emission point it asserts the discovered tail node
        /// is identical to the bound target. Variable-length traversals
        /// still explore the frontier freely, but only paths that
        /// terminate at the existing target survive.
        back_reference: bool,
        /// `None` for an ordinary `[*min..max]` traversal. `Some(...)`
        /// for `shortestPath((a)-[*..N]-(b))` (`First`) or
        /// `allShortestPaths(...)` (`All`); the executor terminates
        /// the BFS at the hop that first reaches `target_alias`. See
        /// RFC-023.
        shortest: ShortestMode,
        /// When `shortest != None` and the user bound the path
        /// (`MATCH p = shortestPath(...)`), the executor materialises
        /// the alternating Node / Rel trail into the named runtime
        /// variable so `length(p)` etc. work. `None` for ordinary
        /// expands.
        path_binding: Option<String>,
        /// Relationship bindings from the same MATCH clause, bound before
        /// this hop, whose relationships this hop must not reuse (Cypher
        /// relationship uniqueness). Each names a relationship or, for a
        /// variable-length hop, a list of them; NULL binds nothing. An
        /// anonymous relationship that takes part gets an internal
        /// `__anonr<N>` alias so the row carries it. Separate MATCH clauses
        /// never constrain each other, so this only ever names relationships
        /// of the clause that produced the hop. Held as a pointer into one
        /// shared chain per clause (see [`crate::plan::unique_rels`]), so
        /// a pattern's plan grows linearly with its steps.
        unique_rels: crate::plan::UniqueRels,
    },

    /// Selection predicate.
    Filter {
        input: Box<LogicalPlan>,
        predicate: Expression,
    },

    /// Projection (RETURN / WITH).
    Project {
        input: Box<LogicalPlan>,
        items: Vec<ProjectionItem>,
        distinct: bool,
        /// `true` for RETURN — drops every non-projected binding. `false`
        /// for WITH (keeps bindings live so the next clause can reference
        /// them, even if the parser doesn't materialise that yet).
        discard_input_bindings: bool,
    },

    /// Terminal result sink for a top-level statement without `RETURN`.
    ///
    /// The child is still consumed completely so every write side effect runs,
    /// but none of its internal bindings/cardinality becomes a user-visible
    /// result row. Keeping this as an explicit operator prevents the executor
    /// and Bolt adapter from retaining and serialising large bound values (most
    /// notably embeddings) for write-only statements.
    DiscardResult { input: Box<LogicalPlan> },

    /// Aggregate (group_by + aggregation expressions).
    Aggregate {
        input: Box<LogicalPlan>,
        group_by: Vec<(Expression, String)>,
        aggregations: Vec<(String, AggregateExpr)>,
    },

    /// Sort + skip + limit fused. Pure sort: `skip=Const(0),
    /// limit=Const(u64::MAX)`. Pure limit: `keys.is_empty()`.
    TopN {
        input: Box<LogicalPlan>,
        keys: Vec<OrderKey>,
        skip: RowCount,
        limit: RowCount,
    },

    /// Distinct across every visible binding.
    Distinct { input: Box<LogicalPlan> },

    /// UNION (set) or UNION ALL (multiset).
    Union {
        left: Box<LogicalPlan>,
        right: Box<LogicalPlan>,
        all: bool,
    },

    /// Expand a list expression to one row per element.
    Unwind {
        input: Box<LogicalPlan>,
        list: Expression,
        alias: String,
    },

    /// Single empty driver row — used when the query starts with `UNWIND`
    /// or with a leading `WITH` literal.
    Empty,

    /// Cartesian product of `left` × `right`. Used to combine pattern
    /// parts inside a multi-pattern `MATCH ... , ... ` clause where the
    /// parts share no binding. Naïve nested-loop in v0; hash join when
    /// shared bindings exist arrives.
    CrossProduct {
        left: Box<LogicalPlan>,
        right: Box<LogicalPlan>,
    },

    /// Inner hash equi-join (RFC-012). Build a hash table over
    /// `build`'s rows keyed by each `JoinKey::build_side`; stream
    /// `probe` and look up matches via `JoinKey::probe_side`. Emit one
    /// row per match with bindings from both sides combined.
    ///
    /// `residual` is any non-equi predicate left over from the
    /// pre-conversion Filter (e.g. `a.z >= b.w` in
    /// `WHERE a.x = b.y AND a.z >= b.w`). Evaluated 3VL on the joined
    /// row; False / NULL drop the row.
    HashJoin {
        build: Box<LogicalPlan>,
        probe: Box<LogicalPlan>,
        on: Vec<JoinKey>,
        residual: Option<Expression>,
    },

    /// Decorrelated semi-join (RFC-014). Functionally
    /// equivalent to `SemiApply` but executes the subplan as `inner`
    /// ONCE (not per outer row) and builds a key set; the outer
    /// (`outer`) is probed against the set.
    ///
    /// `outer` bindings flow through to the output; `inner` bindings
    /// are dropped (semi-join semantics — only the existence of a
    /// match matters).
    ///
    /// `negated = true` ⇒ keep outer rows that have NO inner match
    /// (`NOT EXISTS`).
    HashSemiJoin {
        outer: Box<LogicalPlan>,
        inner: Box<LogicalPlan>,
        on: Vec<JoinKey>,
        negated: bool,
        /// Non-equi predicate evaluated on the joined row (outer ∪
        /// build's full row recovered from a side map). Optional —
        /// the rewriter ships `None` in v0.
        residual: Option<Expression>,
    },

    /// Placeholder for "the outer scope provides these bindings". Used
    /// as the leaf of a SemiApply/PatternList subplan when the inner
    /// pattern references variables bound in the outer query. Executor
    /// materialises a single row containing the outer bindings.
    Argument { bindings: Vec<String> },

    /// Existential / anti-existential semi-join. For each row produced
    /// by `input`, evaluate `subplan` parametrised by the row's
    /// bindings; keep the row iff the subplan yields at least one row
    /// (`negated=false`) or zero rows (`negated=true`).
    ///
    /// Lowering rule: `Exists(pattern)` predicates that appear at the
    /// AND-root of a WHERE expression are extracted to a chain of
    /// SemiApply operators; the residual predicates remain in `Filter`.
    SemiApply {
        input: Box<LogicalPlan>,
        subplan: Box<LogicalPlan>,
        negated: bool,
    },

    /// Correlated lateral join — the row-producing sibling of [`Self::SemiApply`].
    /// For each row from `input`, execute `subplan` with that row as the outer
    /// correlation (its `Argument` leaf injects the imported bindings), then emit
    /// the input row combined with each subplan row. An input row whose subplan
    /// yields nothing contributes no output (inner join). Emitted for a
    /// correlated `CALL { WITH … }` subquery.
    ///
    /// With `optional: Some(bindings)` it is a left outer join instead: an
    /// input row whose subplan yields nothing is kept once, with those
    /// bindings set to NULL. Emitted for an `OPTIONAL MATCH` whose pattern
    /// has to match as a whole (several hops, a `WHERE`, inline
    /// properties), which per-hop optional Expands cannot express.
    Apply {
        input: Box<LogicalPlan>,
        subplan: Box<LogicalPlan>,
        optional: Option<Vec<String>>,
    },

    /// Materialise a pattern comprehension `[(a)-[]->(b) WHERE p | proj]`
    /// into a list-valued binding. For each row from `input`, execute
    /// `subplan` parametrised by the row, evaluate `projection` on each
    /// inner row, and bind the resulting list to `alias` on the outer row.
    PatternList {
        input: Box<LogicalPlan>,
        subplan: Box<LogicalPlan>,
        projection: Expression,
        alias: String,
    },

    // ─── Write-path operators (RFC-009) ────────────────────────
    /// `CREATE (a:Person {name: 'Ada'})-[r:KNOWS]->(b:Person {...})` —
    /// drives `input` (often `Empty` when standalone) and for each row
    /// materialises the listed elements in order. Newly created nodes
    /// and relationships are bound on the row under their aliases.
    Create {
        input: Box<LogicalPlan>,
        elements: Vec<CreateElement>,
    },

    /// `MERGE (pattern) [ON MATCH SET ...] [ON CREATE SET ...]` — try to
    /// MATCH the pattern; if at least one row matches, apply
    /// `on_match_sets`; otherwise CREATE the pattern and apply
    /// `on_create_sets`. The single pattern variant of v0 contains a
    /// single node or one node + one rel + one node chain.
    Merge {
        input: Box<LogicalPlan>,
        pattern: Vec<CreateElement>,
        on_match_sets: Vec<SetOp>,
        on_create_sets: Vec<SetOp>,
    },

    /// `SET a.prop = value` / `SET a = {...}` / `SET a += {...}` /
    /// `SET a:Label`. For each row from `input`, apply every `SetOp`.
    Set {
        input: Box<LogicalPlan>,
        items: Vec<SetOp>,
    },

    /// `REMOVE a.prop` / `REMOVE a:Label`. For each row, drop the named
    /// property or label from the bound node/rel.
    Remove {
        input: Box<LogicalPlan>,
        items: Vec<RemoveOp>,
    },

    /// `DELETE a, b` / `DETACH DELETE a`. For each row, tombstone the
    /// referenced node(s)/rel(s). With `detach=true`, nodes are first
    /// stripped of their incident edges across every edge type known
    /// to the manifest schema.
    Delete {
        input: Box<LogicalPlan>,
        targets: Vec<Expression>,
        detach: bool,
    },

    /// `FOREACH (x IN list | <update clauses>)` — for each element of `list`
    /// (re-evaluated per input row), bind `x` and run the side-effecting `body`
    /// (CREATE / SET / MERGE / REMOVE / DELETE / nested FOREACH). Pass-through:
    /// the `input` rows flow out unchanged, so a clause after FOREACH sees the
    /// same cardinality; `body` produces no rows of its own. `body` bottoms out
    /// in an `Empty`/`Argument` leaf the executor seeds with the per-element row.
    Foreach {
        input: Box<LogicalPlan>,
        variable: String,
        list: Expression,
        body: Box<LogicalPlan>,
    },

    /// Worst-case optimal multiway join (RFC-024). Emitted by the
    /// `multiway_join` optimiser pass when it detects a cyclic
    /// constraint graph in a subtree of `Expand` / `HashJoin`
    /// operators. The executor walks `ordering` left to right; at each
    /// level it intersects, via leapfrog triejoin, the
    /// `sorted_partners` lists of every `EdgeConstraint` that ties the
    /// current variable to one already bound.
    ///
    /// `MultiwayJoin` is a leaf in [`Self::children`]: the operator
    /// drives its own reads from the snapshot rather than streaming a
    /// `FactorRowSet` through an inner plan. Inherited bindings would
    /// flow through `factorize_required = true` plus the upstream
    /// arena once we land non-leaf MultiwayJoin shapes; the v0 pass
    /// only rewrites contiguous leaf subtrees.
    MultiwayJoin {
        vars: Vec<NodeBinding>,
        edges: Vec<EdgeConstraint>,
        /// Permutation over `vars`. `ordering[0]` is the variable
        /// bound first (outer-most level of the trie); subsequent
        /// entries are the trie descent order.
        ordering: Vec<usize>,
        /// Always `true` in v0; the executor refuses to run when
        /// `NAMIDB_FACTORIZE=0` (the binary plan stays the
        /// `Vec<Row>`-shaped fallback). Reserved for a follow-up
        /// flat-path WCOJ.
        factorize_required: bool,
        /// Pairs of indices into `edges` whose relationships must differ
        /// (Cypher relationship uniqueness within one MATCH clause; see
        /// `Expand::unique_rels`). Empty when no two constraints can share a
        /// relationship.
        distinct_edges: Vec<(usize, usize)>,
    },

    /// Direct global count of edges by type, bypassing `NodeScan +
    /// Expand`. Emitted by the `edge_count_pushdown` optimiser pass when
    /// it detects a global `count(*)` / `count(r)` (no GROUP BY) over a
    /// directed, single-hop, unfiltered `Expand` of one or more edge
    /// types whose source is an unfiltered `NodeScan`. The executor sums
    /// [`namidb_storage::read::Snapshot::count_edge_type`] over
    /// `edge_types` (each edge belongs to exactly one type, so the
    /// per-type counts are disjoint) and emits a single row binding
    /// `output` to the total.
    ///
    /// A leaf in [`Self::children`]: it drives its own reads.
    EdgeTypeCount {
        /// One or more edge types to count (alternation `[:A|:B]` lists
        /// every branch). Never empty.
        edge_types: Vec<String>,
        /// Output column the count is bound to — the alias of the
        /// aggregation this pass replaced (`count(r) AS n` ⇒ `"n"`).
        output: String,
    },

    /// Grouped path count over a linear chain of single hops, answered from
    /// whole-edge-type topology instead of by enumerating paths. Emitted by
    /// the `path_count` optimiser pass for an `Aggregate` whose every
    /// aggregation is a plain `count(*)` / `count(<chain binding>)` over
    /// `NodeScan(v0) -> Expand(v1) -> ... -> Expand(vk)` and whose grouping
    /// keys read only ONE chain node, `nodes[group]`.
    ///
    /// The executor reads each hop's live `(src, dst)` pairs once and folds
    /// path counts from both ends of the chain toward the group node
    /// (`L(v) * R(v)`), proving every endpoint's existence and labels exactly
    /// as the replaced Expands do. It then emits one row per group-node
    /// value with a non-zero count — the group node's binding plus `output`
    /// holding the number of chain matches through it — and the `Aggregate`
    /// above sums `output` per group. With `group: None` it emits a single
    /// row holding the total (none when it is zero).
    ///
    /// A leaf in [`Self::children`]: it drives its own reads.
    PathCount {
        /// Chain nodes `v0..vk`; `nodes.len() == hops.len() + 1`.
        nodes: Vec<PathCountNode>,
        /// `hops[i]` connects `nodes[i]` to `nodes[i + 1]`.
        hops: Vec<PathCountHop>,
        /// Index into `nodes` of the node each output row binds; `None`
        /// for a global count.
        group: Option<usize>,
        /// Property projection used when the group node is materialised
        /// (same meaning as `NodeScan::projection`).
        projection: Option<Vec<String>>,
        /// Output column holding the per-row match count.
        output: String,
    },

    /// Approximate-nearest-neighbour lookup over a node-label embedding
    /// property (RFC-030, `vector-index`). A leaf operator: it drives its own
    /// reads — the flat path (`NodeScan` of `label`, per-row distance, sort,
    /// take `k`) when no backing `VectorIndexDescriptor` exists, or the
    /// DiskANN/Vamana graph when one does. Emits `k` rows binding `alias` to
    /// each hit NodeId and `score_alias` to the (lower-is-closer) distance to
    /// the query. The optimizer rewrites a matching KNN shape into this only
    /// when an index is available; otherwise the flat shape already ranks
    /// correctly, so this variant is produced solely by the `vector_search`
    /// rewrite (feature-gated call site).
    VectorSearch {
        /// `Some(label)` scopes the scan/index to one label; `None` fans out
        /// across every label carrying `property` (flat path only — an index is
        /// per-label, so the rewrite requires a label).
        label: Option<String>,
        /// Binding for the hit node id in each output row.
        alias: String,
        /// Embedding property holding the vector.
        property: String,
        /// Query vector expression (evaluated to a FloatVector at run time).
        query: Expression,
        /// How many nearest rows to emit.
        k: RowCount,
        /// Distance metric / builtin to rank by.
        distance: VectorDistance,
        /// Output column for the (lower-is-closer) distance score.
        score_alias: String,
        /// Source predicate captured from a `WHERE` below the ranking `TopN`.
        /// It is evaluated against `alias` before the exact fallback reads or
        /// scores the embedding, and before `k` is applied. The historical field
        /// name is retained for plan compatibility; a `Filter` above `TopN` is
        /// never stored here because it has post-k semantics and remains a
        /// separate logical operator. Always references only the searched
        /// binding; `None` when there is no source filter. (RFC-030 filtered ANN.)
        post_filter: Option<Expression>,
    },
    /// `CALL <ns>.<name>([args]) [YIELD …]` — invoke a built-in graph
    /// procedure (RFC-008 PR1). A source leaf: no input, yields one row per
    /// procedure output record (e.g. one row per node for `algo.wcc` /
    /// `algo.pagerank`). The executor dispatches on `(namespace, name)`.
    CallProcedure {
        namespace: Option<String>,
        name: String,
        args: Vec<Expression>,
        /// `(source_column, binding_name)` pairs; empty → emit the procedure's
        /// canonical columns verbatim.
        yield_items: Vec<(String, String)>,
        /// The `SKIP` + `LIMIT` of a `TopN` that keeps a prefix of this
        /// procedure's best-first output (set by
        /// [`crate::optimize::procedure_limit`], `search.bm25` only). The
        /// procedure ranks no further than `skip + limit`; the `TopN` above
        /// still applies both, so the hint changes cost, never rows.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        limit_hint: Option<ProcedureLimitHint>,
        /// How much of a search procedure's `node` column the statement
        /// reads (set by projection pushdown). `All` binds whole nodes, as
        /// before 3.6.
        #[serde(default, skip_serializing_if = "ProcNodeProjection::is_all")]
        node_projection: ProcNodeProjection,
    },
}

/// How much of a search procedure's `node` column a statement reads.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum ProcNodeProjection {
    /// Every property: a bare `node` reaches the client, a write, `keys()`,
    /// `properties()`, a map projection, a list, a comparison, ...
    #[default]
    All,
    /// The column is never read.
    Unused,
    /// Only its identity and labels (`id()`, `elementId()`, `labels()`,
    /// `count(node)`).
    Structural,
    /// Identity, labels and these properties (sorted, distinct).
    Props(Vec<String>),
}

impl ProcNodeProjection {
    pub fn is_all(&self) -> bool {
        matches!(self, ProcNodeProjection::All)
    }

    /// A requirement covering both.
    pub fn union(&self, other: &ProcNodeProjection) -> ProcNodeProjection {
        use ProcNodeProjection::*;
        match (self, other) {
            (All, _) | (_, All) => All,
            (Unused, x) | (x, Unused) => x.clone(),
            (Structural, x) | (x, Structural) => x.clone(),
            (Props(a), Props(b)) => {
                let mut keys: Vec<String> = a.iter().chain(b).cloned().collect();
                keys.sort();
                keys.dedup();
                Props(keys)
            }
        }
    }

    /// The EXPLAIN spelling; `None` for `All`.
    pub fn describe(&self) -> Option<String> {
        match self {
            ProcNodeProjection::All => None,
            ProcNodeProjection::Unused => Some("unused".into()),
            ProcNodeProjection::Structural => Some("structural".into()),
            ProcNodeProjection::Props(keys) => Some(format!("props({})", keys.join(","))),
        }
    }
}

/// The row window a statement reads from a ranking procedure's output.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ProcedureLimitHint {
    pub skip: RowCount,
    pub limit: RowCount,
}

/// One participating variable in a [`LogicalPlan::MultiwayJoin`]
/// (RFC-024). Carries the alias the executor binds, the optional
/// label that scopes its NodeScan, and any predicates harvested from
/// `Filter` nodes the detection pass folded into the join.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct NodeBinding {
    pub alias: String,
    pub label: Option<String>,
    pub predicates: Vec<ScanPredicate>,
}

/// One node of a [`LogicalPlan::PathCount`] chain.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PathCountNode {
    pub alias: String,
    /// Conjunctive label constraint (`NodeScan::label` for `v0`, the
    /// Expand's `target_labels` for the rest). Empty = any existing node.
    pub labels: Vec<String>,
    /// Scan predicates pushed onto `v0`'s `NodeScan`; always empty for the
    /// other nodes (the rewrite declines any filter on them).
    pub predicates: Vec<ScanPredicate>,
}

/// One hop of a [`LogicalPlan::PathCount`] chain.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PathCountHop {
    /// `None` = every observed edge type (an untyped single hop).
    pub edge_type: Option<Vec<String>>,
    /// Direction of travel from `nodes[i]` to `nodes[i + 1]`.
    pub direction: RelationshipDirection,
}

/// One edge constraint in a [`LogicalPlan::MultiwayJoin`]
/// (RFC-024). `from_idx` and `to_idx` index into
/// `MultiwayJoin.vars`; for each listed `edge_type` the executor reads
/// `Snapshot::sorted_partners(edge_type, vars[from_idx], direction)`
/// and merge-unions the lists before feeding the result into the
/// leapfrog intersection with the other constraints at this trie level.
///
/// `edge_types` is always non-empty; the detection pass refuses
/// untyped edges (`MATCH (a)-[]-(b)`) because the resulting union
/// would be `O(observed_types * deg)` and the cost model has no way
/// to bound it. Cypher alternation `[:A|:B|:C]` populates the vector
/// with all listed types in source order.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct EdgeConstraint {
    pub from_idx: usize,
    pub to_idx: usize,
    pub edge_types: Vec<String>,
    pub direction: RelationshipDirection,
}

impl LogicalPlan {
    /// Iterate over the direct child plans (0 to 2). Useful for
    /// rewriters and EXPLAIN walkers.
    pub fn children(&self) -> Vec<&LogicalPlan> {
        match self {
            LogicalPlan::NodeScan { .. }
            | LogicalPlan::Empty
            | LogicalPlan::Argument { .. }
            | LogicalPlan::MultiwayJoin { .. }
            | LogicalPlan::EdgeTypeCount { .. }
            | LogicalPlan::PathCount { .. }
            | LogicalPlan::VectorSearch { .. }
            | LogicalPlan::CallProcedure { .. } => {
                vec![]
            }
            LogicalPlan::NodeById { input, .. }
            | LogicalPlan::NodeByPropertyValue { input, .. }
            | LogicalPlan::NodeByPropertyTuple { input, .. }
            | LogicalPlan::Expand { input, .. }
            | LogicalPlan::Filter { input, .. }
            | LogicalPlan::Project { input, .. }
            | LogicalPlan::DiscardResult { input }
            | LogicalPlan::Aggregate { input, .. }
            | LogicalPlan::TopN { input, .. }
            | LogicalPlan::Distinct { input }
            | LogicalPlan::Unwind { input, .. } => vec![input.as_ref()],
            LogicalPlan::Union { left, right, .. } | LogicalPlan::CrossProduct { left, right } => {
                vec![left.as_ref(), right.as_ref()]
            }
            LogicalPlan::HashJoin { build, probe, .. } => {
                vec![build.as_ref(), probe.as_ref()]
            }
            LogicalPlan::HashSemiJoin { outer, inner, .. } => {
                vec![outer.as_ref(), inner.as_ref()]
            }
            LogicalPlan::SemiApply { input, subplan, .. } => {
                vec![input.as_ref(), subplan.as_ref()]
            }
            LogicalPlan::Apply { input, subplan, .. } => {
                vec![input.as_ref(), subplan.as_ref()]
            }
            LogicalPlan::PatternList { input, subplan, .. } => {
                vec![input.as_ref(), subplan.as_ref()]
            }
            LogicalPlan::Create { input, .. }
            | LogicalPlan::Merge { input, .. }
            | LogicalPlan::Set { input, .. }
            | LogicalPlan::Remove { input, .. }
            | LogicalPlan::Delete { input, .. } => vec![input.as_ref()],
            LogicalPlan::Foreach { input, body, .. } => vec![input.as_ref(), body.as_ref()],
        }
    }

    /// Mutable twin of [`Self::children`], in the same order. Lets a rewrite
    /// that only cares about a few operator shapes walk the whole tree
    /// without restating every variant.
    pub fn children_mut(&mut self) -> Vec<&mut LogicalPlan> {
        match self {
            LogicalPlan::NodeScan { .. }
            | LogicalPlan::Empty
            | LogicalPlan::Argument { .. }
            | LogicalPlan::MultiwayJoin { .. }
            | LogicalPlan::EdgeTypeCount { .. }
            | LogicalPlan::PathCount { .. }
            | LogicalPlan::VectorSearch { .. }
            | LogicalPlan::CallProcedure { .. } => vec![],
            LogicalPlan::NodeById { input, .. }
            | LogicalPlan::NodeByPropertyValue { input, .. }
            | LogicalPlan::NodeByPropertyTuple { input, .. }
            | LogicalPlan::Expand { input, .. }
            | LogicalPlan::Filter { input, .. }
            | LogicalPlan::Project { input, .. }
            | LogicalPlan::DiscardResult { input }
            | LogicalPlan::Aggregate { input, .. }
            | LogicalPlan::TopN { input, .. }
            | LogicalPlan::Distinct { input }
            | LogicalPlan::Unwind { input, .. }
            | LogicalPlan::Create { input, .. }
            | LogicalPlan::Merge { input, .. }
            | LogicalPlan::Set { input, .. }
            | LogicalPlan::Remove { input, .. }
            | LogicalPlan::Delete { input, .. } => vec![input.as_mut()],
            LogicalPlan::Union { left, right, .. } | LogicalPlan::CrossProduct { left, right } => {
                vec![left.as_mut(), right.as_mut()]
            }
            LogicalPlan::HashJoin { build, probe, .. } => vec![build.as_mut(), probe.as_mut()],
            LogicalPlan::HashSemiJoin { outer, inner, .. } => vec![outer.as_mut(), inner.as_mut()],
            LogicalPlan::SemiApply { input, subplan, .. }
            | LogicalPlan::Apply { input, subplan, .. }
            | LogicalPlan::PatternList { input, subplan, .. } => {
                vec![input.as_mut(), subplan.as_mut()]
            }
            LogicalPlan::Foreach { input, body, .. } => vec![input.as_mut(), body.as_mut()],
        }
    }

    /// True if `self` (or any descendant) is a write-side operator.
    /// CLI dispatch and tooling use this to decide between
    /// `execute(plan, &Snapshot, _)` and
    /// `execute_write(plan, &mut WriterSession, _)`.
    pub fn contains_write(&self) -> bool {
        matches!(
            self,
            LogicalPlan::Create { .. }
                | LogicalPlan::Merge { .. }
                | LogicalPlan::Set { .. }
                | LogicalPlan::Remove { .. }
                | LogicalPlan::Delete { .. }
                | LogicalPlan::Foreach { .. }
        ) || self.children().iter().any(|c| c.contains_write())
    }

    /// Short operator name used by EXPLAIN headers.
    pub fn operator_name(&self) -> &'static str {
        match self {
            LogicalPlan::NodeScan { .. } => "NodeScan",
            LogicalPlan::NodeById { .. } => "NodeById",
            LogicalPlan::NodeByPropertyValue { .. } => "NodeByPropertyValue",
            LogicalPlan::NodeByPropertyTuple { .. } => "NodeByPropertyTuple",
            LogicalPlan::Expand { optional, .. } => {
                if *optional {
                    "OptionalExpand"
                } else {
                    "Expand"
                }
            }
            LogicalPlan::Filter { .. } => "Filter",
            LogicalPlan::Project { distinct, .. } => {
                if *distinct {
                    "ProjectDistinct"
                } else {
                    "Project"
                }
            }
            LogicalPlan::DiscardResult { .. } => "DiscardResult",
            LogicalPlan::Aggregate { .. } => "Aggregate",
            LogicalPlan::TopN { .. } => "TopN",
            LogicalPlan::Distinct { .. } => "Distinct",
            LogicalPlan::Union { all, .. } => {
                if *all {
                    "UnionAll"
                } else {
                    "Union"
                }
            }
            LogicalPlan::Unwind { .. } => "Unwind",
            LogicalPlan::Foreach { .. } => "Foreach",
            LogicalPlan::Empty => "Empty",
            LogicalPlan::CrossProduct { .. } => "CrossProduct",
            LogicalPlan::HashJoin { .. } => "HashJoin",
            LogicalPlan::HashSemiJoin { negated, .. } => {
                if *negated {
                    "AntiHashSemiJoin"
                } else {
                    "HashSemiJoin"
                }
            }
            LogicalPlan::Argument { .. } => "Argument",
            LogicalPlan::SemiApply { negated, .. } => {
                if *negated {
                    "AntiSemiApply"
                } else {
                    "SemiApply"
                }
            }
            LogicalPlan::Apply { optional, .. } => {
                if optional.is_some() {
                    "OptionalApply"
                } else {
                    "Apply"
                }
            }
            LogicalPlan::PatternList { .. } => "PatternList",
            LogicalPlan::Create { .. } => "Create",
            LogicalPlan::Merge { .. } => "Merge",
            LogicalPlan::Set { .. } => "Set",
            LogicalPlan::Remove { .. } => "Remove",
            LogicalPlan::Delete { detach, .. } => {
                if *detach {
                    "DetachDelete"
                } else {
                    "Delete"
                }
            }
            LogicalPlan::MultiwayJoin { .. } => "MultiwayJoin",
            LogicalPlan::EdgeTypeCount { .. } => "EdgeTypeCount",
            LogicalPlan::PathCount { .. } => "PathCount",
            LogicalPlan::VectorSearch { .. } => "VectorSearch",
            LogicalPlan::CallProcedure { .. } => "CallProcedure",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ProjectionItem {
    pub expression: Expression,
    pub alias: String,
}

/// The statement's output columns, in the order the `RETURN` clause wrote
/// them.
///
/// A row is a `BTreeMap`, so reading the column list off a row yields
/// LEXICOGRAPHIC order: `RETURN 3 AS c, 1 AS a, 2 AS b` reported `[a, b, c]`.
/// Every client that indexes a result positionally — Bolt is positional by
/// protocol, and Arrow/pandas conversion carries the order into a dataframe —
/// silently read the wrong column. The plan is the only place the clause
/// order survives, so take it from there.
///
/// Descends from the root only through nodes that cannot change the top-level
/// binding set, and returns `None` for anything else (writes, bare
/// `DiscardResult` statements), leaving the caller on its existing fallback.
pub fn output_columns(plan: &LogicalPlan) -> Option<Vec<String>> {
    match plan {
        // Only a RETURN projection describes the whole result. A WITH
        // (`discard_input_bindings: false`) deliberately keeps the input's
        // bindings live alongside its own, so its item list is a subset of
        // the row and naming it as the result would drop columns.
        LogicalPlan::Project {
            items,
            discard_input_bindings: true,
            ..
        } => Some(items.iter().map(|item| item.alias.clone()).collect()),
        // `CALL … YIELD a, b` binds the yielded names in clause order. An
        // empty yield list means "the procedure's canonical columns", which
        // are not known here, so the caller keeps its fallback.
        LogicalPlan::CallProcedure { yield_items, .. } if !yield_items.is_empty() => Some(
            yield_items
                .iter()
                .map(|(_source, binding)| binding.clone())
                .collect(),
        ),
        // Ordering, deduplication and filtering rearrange or drop rows; none
        // of them adds, removes or renames a column.
        LogicalPlan::TopN { input, .. }
        | LogicalPlan::Distinct { input, .. }
        | LogicalPlan::Filter { input, .. } => output_columns(input),
        // Both arms of a union project the same columns; the left one names
        // them.
        LogicalPlan::Union { left, .. } => output_columns(left),
        _ => None,
    }
}

/// One equi-join pair for [`LogicalPlan::HashJoin`].
///
/// `build_side` is evaluated on each row of the build subtree to
/// compute the hash key; `probe_side` is evaluated on each probe row
/// to look up matches. Each expression references only aliases
/// produced by its respective subtree.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct JoinKey {
    pub build_side: Expression,
    pub probe_side: Expression,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct OrderKey {
    pub expression: Expression,
    pub direction: OrderDirection,
}

/// A `SKIP` / `LIMIT` row count: a plan-time constant, or a `$param`
/// resolved at execution time. The param *name* is part of the plan (not
/// its value), so a cached plan is reused across parameter sets and only
/// the executor reads the bound value. Optimizations that need the concrete
/// count (e.g. limit pushdown) must treat `Param` conservatively as
/// "unknown" via [`RowCount::as_const`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum RowCount {
    Const(u64),
    Param(String),
}

impl RowCount {
    /// The count when it is known at plan time. `Param` returns `None`, so a
    /// caller that needs a numeric bound falls back to a conservative
    /// default (`0` for a skip, "unbounded" for a limit).
    pub fn as_const(&self) -> Option<u64> {
        match self {
            RowCount::Const(n) => Some(*n),
            RowCount::Param(_) => None,
        }
    }
}

/// Aggregate function applied inside an `Aggregate` operator.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum AggregateExpr {
    /// `count(*)` if `arg = None`; `count(expr)` otherwise.
    Count {
        arg: Option<Expression>,
        distinct: bool,
    },
    Sum {
        arg: Expression,
        distinct: bool,
    },
    Avg {
        arg: Expression,
        distinct: bool,
    },
    Min {
        arg: Expression,
    },
    Max {
        arg: Expression,
    },
    Collect {
        arg: Expression,
        distinct: bool,
    },
    /// `stdev(expr)` — sample standard deviation (n-1 denominator);
    /// `population` selects the `stdevp` form (n denominator).
    Stdev {
        arg: Expression,
        distinct: bool,
        population: bool,
    },
    /// `percentileCont(expr, p)` (`continuous: true`, linear interpolation)
    /// / `percentileDisc(expr, p)` (nearest-rank). `percentile` must
    /// evaluate to a number in `0.0..=1.0`.
    Percentile {
        arg: Expression,
        percentile: Expression,
        continuous: bool,
    },
    /// 3.7: `head(collect(arg))` over input sorted by `keys`, folded without
    /// the sort (a per-group arg-min). The value is a list holding the `arg`
    /// of the group's first row in key order whose `arg` is not null (ties
    /// keep the earliest input row, as the stable sort did), or an empty list
    /// when every `arg` is null, so the `head()` above it reads exactly what
    /// it read from the sorted `collect()`. Never written by the lowering:
    /// only `optimize::first_by` produces it, from a pure sort under a
    /// grouping whose collected list is read through `head()` alone.
    FirstBy {
        arg: Expression,
        keys: Vec<OrderKey>,
    },
}

/// One element of a `CREATE` / `MERGE` pattern.
///
/// `Node` introduces a fresh node bound under `alias`; `Rel` connects
/// two already-bound aliases via an edge of the given type and
/// direction. RFC-009 §"Operadores nuevos".
///
/// `properties_spread` carries an optional `$param` reference for the
/// `CREATE (n:L $params)` bulk-insert idiom. When `Some`, the runtime
/// evaluates the expression to a map and merges its entries into the
/// node / edge being created. Explicit `properties` win on key
/// collisions, matching the conventional spread semantics.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum CreateElement {
    Node {
        alias: String,
        /// Full label set to stamp on the new node (`CREATE (n:A:B)`).
        /// Non-empty; written in one `upsert_node_with_labels`.
        labels: Vec<String>,
        properties: Vec<(String, Expression)>,
        properties_spread: Option<Expression>,
    },
    Rel {
        alias: Option<String>,
        edge_type: String,
        source_alias: String,
        target_alias: String,
        direction: RelationshipDirection,
        properties: Vec<(String, Expression)>,
        properties_spread: Option<Expression>,
    },
}

impl CreateElement {
    pub fn alias(&self) -> Option<&str> {
        match self {
            CreateElement::Node { alias, .. } => Some(alias.as_str()),
            CreateElement::Rel { alias, .. } => alias.as_deref(),
        }
    }
}

/// One `SET` operation. RFC-009 §"Operadores nuevos".
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum SetOp {
    Property {
        target_alias: String,
        key: String,
        value: Expression,
    },
    Replace {
        target_alias: String,
        value: Expression,
    },
    Merge {
        target_alias: String,
        value: Expression,
    },
    Labels {
        target_alias: String,
        labels: Vec<String>,
    },
}

impl SetOp {
    pub fn target_alias(&self) -> &str {
        match self {
            SetOp::Property { target_alias, .. }
            | SetOp::Replace { target_alias, .. }
            | SetOp::Merge { target_alias, .. }
            | SetOp::Labels { target_alias, .. } => target_alias,
        }
    }
}

/// One `REMOVE` operation. RFC-009 §"Operadores nuevos".
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum RemoveOp {
    Property {
        target_alias: String,
        key: String,
    },
    Labels {
        target_alias: String,
        labels: Vec<String>,
    },
}

impl AggregateExpr {
    /// Canonical name of the aggregate function (`"count"`, `"sum"`, ...).
    pub fn function_name(&self) -> &'static str {
        match self {
            AggregateExpr::Count { .. } => "count",
            AggregateExpr::Sum { .. } => "sum",
            AggregateExpr::Avg { .. } => "avg",
            AggregateExpr::Min { .. } => "min",
            AggregateExpr::Max { .. } => "max",
            AggregateExpr::Collect { .. } => "collect",
            AggregateExpr::Stdev {
                population: false, ..
            } => "stdev",
            AggregateExpr::Stdev {
                population: true, ..
            } => "stdevp",
            AggregateExpr::Percentile {
                continuous: true, ..
            } => "percentileCont",
            AggregateExpr::Percentile {
                continuous: false, ..
            } => "percentileDisc",
            AggregateExpr::FirstBy { .. } => "collect",
        }
    }

    pub fn distinct(&self) -> bool {
        match self {
            AggregateExpr::Count { distinct, .. }
            | AggregateExpr::Sum { distinct, .. }
            | AggregateExpr::Avg { distinct, .. }
            | AggregateExpr::Stdev { distinct, .. }
            | AggregateExpr::Collect { distinct, .. } => *distinct,
            AggregateExpr::Min { .. }
            | AggregateExpr::Max { .. }
            | AggregateExpr::Percentile { .. }
            | AggregateExpr::FirstBy { .. } => false,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::parser::{ExpressionKind, Identifier, Literal, SourceSpan};

    fn lit(n: i64) -> Expression {
        Expression {
            kind: ExpressionKind::Literal(Literal::Integer(n)),
            span: SourceSpan::point(0),
        }
    }

    #[test]
    fn operator_names_match_explain_expectation() {
        let scan = LogicalPlan::NodeScan {
            label: Some("Person".into()),
            alias: "a".into(),
            predicates: vec![],
            projection: None,
        };
        assert_eq!(scan.operator_name(), "NodeScan");
        assert_eq!(scan.children().len(), 0);
    }

    #[test]
    fn filter_exposes_input_as_child() {
        let scan = LogicalPlan::NodeScan {
            label: Some("Person".into()),
            alias: "a".into(),
            predicates: vec![],
            projection: None,
        };
        let filter = LogicalPlan::Filter {
            input: Box::new(scan.clone()),
            predicate: lit(1),
        };
        assert_eq!(filter.operator_name(), "Filter");
        assert_eq!(filter.children().len(), 1);
        assert_eq!(filter.children()[0], &scan);
    }

    #[test]
    fn union_exposes_both_children() {
        let s = LogicalPlan::NodeScan {
            label: Some("L".into()),
            alias: "a".into(),
            predicates: vec![],
            projection: None,
        };
        let u = LogicalPlan::Union {
            left: Box::new(s.clone()),
            right: Box::new(s.clone()),
            all: true,
        };
        assert_eq!(u.operator_name(), "UnionAll");
        assert_eq!(u.children().len(), 2);
    }

    #[test]
    fn aggregate_expr_helpers() {
        let count_star = AggregateExpr::Count {
            arg: None,
            distinct: false,
        };
        let count_distinct = AggregateExpr::Count {
            arg: Some(lit(1)),
            distinct: true,
        };
        let min = AggregateExpr::Min { arg: lit(2) };
        assert_eq!(count_star.function_name(), "count");
        assert!(!count_star.distinct());
        assert!(count_distinct.distinct());
        assert_eq!(min.function_name(), "min");
        assert!(!min.distinct());
    }

    #[test]
    fn write_operator_names_and_children() {
        let dummy_input = LogicalPlan::Empty;
        let create = LogicalPlan::Create {
            input: Box::new(dummy_input.clone()),
            elements: vec![],
        };
        assert_eq!(create.operator_name(), "Create");
        assert_eq!(create.children().len(), 1);

        let delete = LogicalPlan::Delete {
            input: Box::new(dummy_input.clone()),
            targets: vec![],
            detach: false,
        };
        assert_eq!(delete.operator_name(), "Delete");
        let detach = LogicalPlan::Delete {
            input: Box::new(dummy_input.clone()),
            targets: vec![],
            detach: true,
        };
        assert_eq!(detach.operator_name(), "DetachDelete");

        let set = LogicalPlan::Set {
            input: Box::new(dummy_input.clone()),
            items: vec![],
        };
        assert_eq!(set.operator_name(), "Set");
        assert_eq!(set.children().len(), 1);
    }

    #[test]
    fn create_element_alias_helper() {
        let node = CreateElement::Node {
            alias: "a".into(),
            labels: vec!["Person".into()],
            properties: vec![],
            properties_spread: None,
        };
        assert_eq!(node.alias(), Some("a"));
        let rel = CreateElement::Rel {
            alias: None,
            edge_type: "KNOWS".into(),
            source_alias: "a".into(),
            target_alias: "b".into(),
            direction: crate::parser::RelationshipDirection::Right,
            properties: vec![],
            properties_spread: None,
        };
        assert_eq!(rel.alias(), None);
    }

    #[test]
    fn set_op_target_alias_helper() {
        let p = SetOp::Property {
            target_alias: "a".into(),
            key: "name".into(),
            value: lit(1),
        };
        assert_eq!(p.target_alias(), "a");
        let l = SetOp::Labels {
            target_alias: "b".into(),
            labels: vec!["X".into()],
        };
        assert_eq!(l.target_alias(), "b");
    }

    #[test]
    fn hash_join_exposes_build_and_probe_as_children() {
        let l = LogicalPlan::NodeScan {
            label: Some("Person".into()),
            alias: "a".into(),
            predicates: vec![],
            projection: None,
        };
        let r = LogicalPlan::NodeScan {
            label: Some("Person".into()),
            alias: "b".into(),
            predicates: vec![],
            projection: None,
        };
        let plan = LogicalPlan::HashJoin {
            build: Box::new(l.clone()),
            probe: Box::new(r.clone()),
            on: vec![JoinKey {
                build_side: lit(1),
                probe_side: lit(2),
            }],
            residual: None,
        };
        assert_eq!(plan.operator_name(), "HashJoin");
        assert_eq!(plan.children().len(), 2);
        assert_eq!(plan.children()[0], &l);
        assert_eq!(plan.children()[1], &r);
        assert!(!plan.contains_write());
    }

    #[test]
    fn projection_item_holds_alias() {
        let item = ProjectionItem {
            expression: Expression {
                kind: ExpressionKind::Variable(Identifier::new("a", SourceSpan::point(0))),
                span: SourceSpan::point(0),
            },
            alias: "n".into(),
        };
        assert_eq!(item.alias, "n");
    }

    fn project_of(aliases: &[&str], input: LogicalPlan) -> LogicalPlan {
        LogicalPlan::Project {
            input: Box::new(input),
            items: aliases
                .iter()
                .map(|alias| ProjectionItem {
                    expression: Expression {
                        kind: ExpressionKind::Variable(Identifier::new(
                            *alias,
                            SourceSpan::point(0),
                        )),
                        span: SourceSpan::point(0),
                    },
                    alias: (*alias).to_string(),
                })
                .collect(),
            distinct: false,
            discard_input_bindings: true,
        }
    }

    /// `RETURN 3 AS c, 1 AS a, 2 AS b` must report `[c, a, b]`. Reading the
    /// list off a row's `BTreeMap` reported `[a, b, c]`, so every positional
    /// client read the wrong column.
    #[test]
    fn output_columns_follow_the_return_clause_not_the_alphabet() {
        let plan = project_of(&["c", "a", "b"], LogicalPlan::Empty);
        assert_eq!(
            output_columns(&plan),
            Some(vec!["c".to_string(), "a".to_string(), "b".to_string()])
        );
    }

    /// Ordering, deduplication and filtering sit above the projection without
    /// touching the column set, so the clause order must survive them.
    #[test]
    fn output_columns_see_through_row_only_wrappers() {
        let project = project_of(&["zeta", "alpha"], LogicalPlan::Empty);
        let sorted = LogicalPlan::TopN {
            input: Box::new(project),
            keys: vec![],
            skip: RowCount::Const(0),
            limit: RowCount::Const(10),
        };
        let deduped = LogicalPlan::Distinct {
            input: Box::new(sorted),
        };
        assert_eq!(
            output_columns(&deduped),
            Some(vec!["zeta".to_string(), "alpha".to_string()])
        );
    }

    /// A plan with no projection (a bare write) has no clause order to report;
    /// the caller keeps its row-derived fallback rather than inventing one.
    #[test]
    fn output_columns_are_absent_without_a_projection() {
        assert_eq!(output_columns(&LogicalPlan::Empty), None);
    }
}
