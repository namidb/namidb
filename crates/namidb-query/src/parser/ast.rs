//! Cypher AST types.
//!
//! Every node carries a `span: SourceSpan` so downstream layers (logical
//! plan, executor, EXPLAIN) can reach back to source
//! positions for error reporting.
//!
//! The shapes follow openCypher 9 with the GQL ISO/IEC 39075:2024 naming
//! where the two diverge. The v0 subset is declared in RFC-004.

use serde::{Deserialize, Serialize};

use super::error::SourceSpan;

// ────────────────────────────────────────────────────────────────────
// Top-level
// ────────────────────────────────────────────────────────────────────

/// A whole query — one or more single-queries joined by `UNION` / `UNION ALL`.
///
/// - `explain`: user wrote `EXPLAIN <query>`. The SERVER honours it
/// (HTTP and Bolt): the optimized plan tree is rendered and returned —
/// one row per line plus a `# route:` footer stating the physical
/// access path per index lookup — and nothing executes. The embedded
/// `execute*` functions do NOT consult this flag; a library caller
/// renders via [`crate::plan::explain`] themselves.
/// - `explain_verbose`: user wrote `EXPLAIN VERBOSE <query>`. Implies
/// `explain`. The plan is rendered with per-operator cardinality
/// estimates from the [`StatsCatalog`] (RFC-010).
///
/// [`StatsCatalog`]: crate::cost::StatsCatalog
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Query {
    pub head: SingleQuery,
    pub tail: Vec<UnionPart>,
    pub explain: bool,
    pub explain_verbose: bool,
    /// `EXPLAIN RAW [VERBOSE]` — skips the optimizer pipeline and
    /// renders the plan exactly as the lowering produced it. Useful for
    /// debugging the lowering and for verifying that the optimizer did
    /// something (RFC-011 §6.2).
    pub explain_raw: bool,
    pub span: SourceSpan,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct UnionPart {
    pub all: bool,
    pub query: SingleQuery,
    pub span: SourceSpan,
}

/// A linear sequence of clauses sharing one scope chain.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SingleQuery {
    pub clauses: Vec<Clause>,
    pub span: SourceSpan,
}

// ────────────────────────────────────────────────────────────────────
// Clauses
// ────────────────────────────────────────────────────────────────────

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum Clause {
    Match(MatchClause),
    Return(ReturnClause),
    With(WithClause),
    Where(WhereClause),
    Unwind(UnwindClause),
    Create(CreateClause),
    Merge(MergeClause),
    Set(SetClause),
    Remove(RemoveClause),
    Delete(DeleteClause),
    /// `CREATE VECTOR INDEX` — schema DDL (RFC-030). Always present as a
    /// variant (per the codebase convention); the parse arm and the
    /// out-of-band server execution are gated behind the `vector-index`
    /// Cargo feature. Unlike the read/write clauses it never lowers to a
    /// `LogicalPlan` — the server intercepts it via
    /// [`Query::as_create_vector_index`].
    CreateVectorIndex(CreateVectorIndexClause),
    /// `CREATE FULLTEXT INDEX` — schema DDL for the persistent BM25 index.
    /// Always present as a variant; the parse arm and the out-of-band server
    /// execution are gated behind the `text-index` Cargo feature. Like
    /// `CreateVectorIndex` it never lowers to a `LogicalPlan` — the server
    /// intercepts it via [`Query::as_create_fulltext_index`].
    CreateFulltextIndex(CreateFulltextIndexClause),
    /// `DROP VECTOR INDEX <name> [IF EXISTS]` — schema DDL, the undo of
    /// `CREATE VECTOR INDEX`. Like its create counterpart it never lowers to
    /// a `LogicalPlan`; the server intercepts it via
    /// [`Query::as_drop_vector_index`].
    DropVectorIndex(DropVectorIndexClause),
    /// `DROP INDEX <name> [IF EXISTS]` (also spelled `DROP FULLTEXT INDEX`) —
    /// schema DDL, the undo of `CREATE FULLTEXT INDEX`. Never lowered; the
    /// server intercepts it via [`Query::as_drop_fulltext_index`].
    DropFulltextIndex(DropFulltextIndexClause),
    /// `ALTER FULLTEXT INDEX <name> SET OPTIONS {analyzer: …, stopwords: …}`
    /// (3.8) — schema DDL that switches a full-text index's analyzer without
    /// dropping it. Never lowered; the server intercepts it via
    /// [`Query::as_alter_fulltext_index`].
    AlterFulltextIndex(AlterFulltextIndexClause),
    /// `CREATE CONSTRAINT … IS UNIQUE` — schema DDL declaring a uniqueness
    /// constraint. Always a variant; intercepted out-of-band by the server via
    /// [`Query::as_create_constraint`] (never lowered).
    CreateConstraint(CreateConstraintClause),
    /// `DROP CONSTRAINT name [IF EXISTS]` / `DROP CONSTRAINT ON (n:L) ASSERT
    /// n.p IS UNIQUE` — the undo of `CREATE CONSTRAINT`. Intercepted
    /// out-of-band via [`Query::as_drop_constraint`] (never lowered).
    DropConstraint(DropConstraintClause),
    /// `CREATE INDEX … ON …` — schema DDL declaring a secondary (equality)
    /// index. Intercepted via [`Query::as_create_index`].
    CreateIndex(CreateIndexClause),
    /// `SHOW CONSTRAINTS` / `SHOW INDEXES` — schema introspection. Intercepted
    /// out-of-band via [`Query::as_show_schema`] (never lowered).
    ShowSchema(ShowSchemaClause),
    /// `FOREACH (x IN list | <update clauses>)` — run the side-effecting inner
    /// clauses once per list element.
    Foreach(ForeachClause),
    /// `CALL { <subquery> }` — run an (uncorrelated) subquery and combine its
    /// result rows with the outer scope. The subquery is a self-contained
    /// `RETURN`-terminated query.
    CallSubquery(CallSubqueryClause),
    /// `CALL <ns>.<name>([args]) [YIELD …]` — invoke a built-in procedure
    /// (RFC-008 PR1). A leading source clause: it introduces bindings (the
    /// YIELD columns) like `MATCH` does. Always-on (graph algorithms are
    /// core, not experimental), so unlike `CreateVectorIndex` this one
    /// lowers to a `LogicalPlan::CallProcedure` and the executor runs it.
    Call(CallClause),
}

impl Clause {
    pub fn span(&self) -> SourceSpan {
        match self {
            Clause::Match(c) => c.span,
            Clause::Return(c) => c.span,
            Clause::With(c) => c.span,
            Clause::Where(c) => c.span,
            Clause::Unwind(c) => c.span,
            Clause::Create(c) => c.span,
            Clause::Merge(c) => c.span,
            Clause::Set(c) => c.span,
            Clause::Remove(c) => c.span,
            Clause::Delete(c) => c.span,
            Clause::CreateVectorIndex(c) => c.span,
            Clause::CreateFulltextIndex(c) => c.span,
            Clause::DropVectorIndex(c) => c.span,
            Clause::DropFulltextIndex(c) => c.span,
            Clause::AlterFulltextIndex(c) => c.span,
            Clause::CreateConstraint(c) => c.span,
            Clause::DropConstraint(c) => c.span,
            Clause::CreateIndex(c) => c.span,
            Clause::ShowSchema(c) => c.span,
            Clause::Foreach(c) => c.span,
            Clause::CallSubquery(c) => c.span,
            Clause::Call(c) => c.span,
        }
    }
}

impl Query {
    /// If this query is a standalone `CREATE VECTOR INDEX` statement — the
    /// sole clause, no `UNION`, no `EXPLAIN` prefix — return it.
    ///
    /// `CREATE VECTOR INDEX` is schema DDL, not a read or a row write, so the
    /// server intercepts it *before* planning (it never builds a
    /// `LogicalPlan`). This accessor is the hook that lets the server tell a
    /// DDL query apart from an ordinary one without re-walking the AST. Any
    /// other shape (a `RETURN` after it, a `UNION`, an `EXPLAIN` prefix)
    /// falls through to the normal plan path, where the lowerer rejects it.
    pub fn as_create_vector_index(&self) -> Option<&CreateVectorIndexClause> {
        if self.tail.is_empty() && !self.explain && self.head.clauses.len() == 1 {
            if let Clause::CreateVectorIndex(c) = &self.head.clauses[0] {
                return Some(c);
            }
        }
        None
    }

    /// `CREATE FULLTEXT INDEX` interception hook (mirrors
    /// [`as_create_vector_index`](Self::as_create_vector_index)): `Some` only
    /// when the DDL is the sole statement (no `RETURN`/`UNION`/`EXPLAIN`).
    pub fn as_create_fulltext_index(&self) -> Option<&CreateFulltextIndexClause> {
        if self.tail.is_empty() && !self.explain && self.head.clauses.len() == 1 {
            if let Clause::CreateFulltextIndex(c) = &self.head.clauses[0] {
                return Some(c);
            }
        }
        None
    }

    /// `DROP VECTOR INDEX` interception hook (mirrors
    /// [`as_create_vector_index`](Self::as_create_vector_index)): `Some` only
    /// when the DDL is the sole statement (no `RETURN`/`UNION`/`EXPLAIN`).
    pub fn as_drop_vector_index(&self) -> Option<&DropVectorIndexClause> {
        if self.tail.is_empty() && !self.explain && self.head.clauses.len() == 1 {
            if let Clause::DropVectorIndex(c) = &self.head.clauses[0] {
                return Some(c);
            }
        }
        None
    }

    /// `DROP INDEX` / `DROP FULLTEXT INDEX` interception hook (mirrors
    /// [`as_create_fulltext_index`](Self::as_create_fulltext_index)): `Some`
    /// only when the DDL is the sole statement.
    pub fn as_drop_fulltext_index(&self) -> Option<&DropFulltextIndexClause> {
        if self.tail.is_empty() && !self.explain && self.head.clauses.len() == 1 {
            if let Clause::DropFulltextIndex(c) = &self.head.clauses[0] {
                return Some(c);
            }
        }
        None
    }

    /// `ALTER FULLTEXT INDEX` interception hook: `Some` only when the DDL is
    /// the sole statement.
    pub fn as_alter_fulltext_index(&self) -> Option<&AlterFulltextIndexClause> {
        if self.tail.is_empty() && !self.explain && self.head.clauses.len() == 1 {
            if let Clause::AlterFulltextIndex(c) = &self.head.clauses[0] {
                return Some(c);
            }
        }
        None
    }

    /// `CREATE CONSTRAINT … IS UNIQUE` interception hook: `Some` only when the
    /// DDL is the sole statement.
    pub fn as_create_constraint(&self) -> Option<&CreateConstraintClause> {
        if self.tail.is_empty() && !self.explain && self.head.clauses.len() == 1 {
            if let Clause::CreateConstraint(c) = &self.head.clauses[0] {
                return Some(c);
            }
        }
        None
    }

    /// `DROP CONSTRAINT` interception hook: `Some` only when the DDL is the
    /// sole statement.
    pub fn as_drop_constraint(&self) -> Option<&DropConstraintClause> {
        if self.tail.is_empty() && !self.explain && self.head.clauses.len() == 1 {
            if let Clause::DropConstraint(c) = &self.head.clauses[0] {
                return Some(c);
            }
        }
        None
    }

    /// `CREATE INDEX … ON …` interception hook: `Some` only when the DDL is the
    /// sole statement.
    pub fn as_create_index(&self) -> Option<&CreateIndexClause> {
        if self.tail.is_empty() && !self.explain && self.head.clauses.len() == 1 {
            if let Clause::CreateIndex(c) = &self.head.clauses[0] {
                return Some(c);
            }
        }
        None
    }

    /// `SHOW CONSTRAINTS` / `SHOW INDEXES` interception hook: `Some` only when
    /// the command is the sole statement.
    pub fn as_show_schema(&self) -> Option<&ShowSchemaClause> {
        if self.tail.is_empty() && !self.explain && self.head.clauses.len() == 1 {
            if let Clause::ShowSchema(c) = &self.head.clauses[0] {
                return Some(c);
            }
        }
        None
    }

    /// `… CALL { … } IN TRANSACTIONS [OF n ROWS]` interception hook (3.6):
    /// `Some((prefix, call))` when the statement is a single query whose LAST
    /// clause is a batched-transaction CALL subquery. `prefix` is every clause
    /// before it (the driving query). The server runs the prefix once and the
    /// subquery in batches, each batch its own transaction.
    pub fn as_call_in_transactions(&self) -> Option<(&[Clause], &CallSubqueryClause)> {
        if !self.tail.is_empty() || self.explain {
            return None;
        }
        let (last, prefix) = self.head.clauses.split_last()?;
        match last {
            Clause::CallSubquery(cs) if cs.in_transactions.is_some() => Some((prefix, cs)),
            _ => None,
        }
    }

    /// Whether any clause of this statement (at any nesting) is a
    /// `CALL { … } IN TRANSACTIONS`.
    pub fn has_call_in_transactions(&self) -> bool {
        fn in_clauses(clauses: &[Clause]) -> bool {
            clauses.iter().any(|c| match c {
                Clause::CallSubquery(cs) => {
                    cs.in_transactions.is_some() || cs.query.has_call_in_transactions()
                }
                Clause::Foreach(f) => in_clauses(&f.body),
                _ => false,
            })
        }
        in_clauses(&self.head.clauses) || self.tail.iter().any(|p| in_clauses(&p.query.clauses))
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MatchClause {
    pub optional: bool,
    pub patterns: Vec<PatternPart>,
    pub where_: Option<Expression>,
    pub span: SourceSpan,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ReturnClause {
    pub distinct: bool,
    pub items: Vec<ProjectionItem>,
    pub order_by: Vec<OrderItem>,
    pub skip: Option<Expression>,
    pub limit: Option<Expression>,
    pub span: SourceSpan,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct WithClause {
    pub distinct: bool,
    pub items: Vec<ProjectionItem>,
    pub order_by: Vec<OrderItem>,
    pub skip: Option<Expression>,
    pub limit: Option<Expression>,
    pub where_: Option<Expression>,
    pub span: SourceSpan,
}

/// Free-standing `WHERE` is illegal in Cypher — `WHERE` lives inside `MATCH`
/// or `WITH`. We keep `WhereClause` only to centralise the lowered form once
/// hits; the parser never emits it directly.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct WhereClause {
    pub predicate: Expression,
    pub span: SourceSpan,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct UnwindClause {
    pub list: Expression,
    pub alias: Identifier,
    pub span: SourceSpan,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CreateClause {
    pub patterns: Vec<PatternPart>,
    pub span: SourceSpan,
}

/// Distance metric named in `CREATE VECTOR INDEX ... METRIC <m>` (RFC-030).
///
/// This is the parser's own vocabulary so the AST stays free of storage
/// types; the server converts it to `namidb_storage::manifest::VectorMetric`
/// when it builds the [`VectorIndexDescriptor`]. The three values mirror the
/// vector-distance builtins (`cosine_similarity`, `dot_product`,
/// `euclidean_distance`).
///
/// [`VectorIndexDescriptor`]: namidb_storage::manifest::VectorIndexDescriptor
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum VectorMetric {
    Cosine,
    Dot,
    Euclidean,
}

impl VectorMetric {
    /// `cosine` / `dot` / `euclidean` (case-insensitive) → the metric, else `None`.
    pub fn from_keyword(word: &str) -> Option<Self> {
        match word.to_ascii_lowercase().as_str() {
            "cosine" => Some(VectorMetric::Cosine),
            "dot" => Some(VectorMetric::Dot),
            "euclidean" => Some(VectorMetric::Euclidean),
            _ => None,
        }
    }

    /// Canonical source spelling (for [`fmt::Display`](std::fmt::Display)).
    pub fn as_keyword(self) -> &'static str {
        match self {
            VectorMetric::Cosine => "cosine",
            VectorMetric::Dot => "dot",
            VectorMetric::Euclidean => "euclidean",
        }
    }
}

/// On-disk vector quantization named in `CREATE VECTOR INDEX … WITH
/// {quantization: …}`. Parser vocabulary, converted to
/// `namidb_storage::manifest::VectorQuantization` by the server.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum VectorQuantization {
    /// Full-precision f32 vectors (default).
    #[default]
    None,
    /// Per-vector int8 codes + scale (~4× smaller, cosine-only).
    Int8,
}

impl VectorQuantization {
    /// `none` / `int8` (case-insensitive) → the variant, else `None`.
    pub fn from_keyword(word: &str) -> Option<Self> {
        match word.to_ascii_lowercase().as_str() {
            "none" => Some(VectorQuantization::None),
            "int8" => Some(VectorQuantization::Int8),
            _ => None,
        }
    }

    /// Canonical source spelling (for [`fmt::Display`](std::fmt::Display)).
    pub fn as_keyword(self) -> &'static str {
        match self {
            VectorQuantization::None => "none",
            VectorQuantization::Int8 => "int8",
        }
    }
}

/// `CREATE VECTOR INDEX <name> ON :<Label>(<property>) METRIC <m>
/// DIMENSION <n> [WITH {r, l_build, alpha, quantization}]` (RFC-030), or the
/// Neo4j 5 spelling `… FOR (<var>:<Label>) ON <var>.<property> OPTIONS {…}`
/// — both parse to this clause.
///
/// A standalone schema command: the parser only emits it as the sole clause
/// of a query, and the server executes it out-of-band (see
/// [`Query::as_create_vector_index`]) — it never becomes a `LogicalPlan`. The
/// Vamana build parameters (`r`, `l_build`, `alpha`) are optional overrides;
/// `None` means "use the engine defaults".
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CreateVectorIndexClause {
    pub name: Identifier,
    pub label: Identifier,
    pub property: Identifier,
    pub dim: u32,
    pub metric: VectorMetric,
    /// Optional `WITH {r: …}` override of the Vamana max out-degree.
    pub r: Option<usize>,
    /// Optional `WITH {l_build: …}` override of the Vamana build beam.
    pub l_build: Option<usize>,
    /// Optional `WITH {alpha: …}` override of the Vamana diversification.
    pub alpha: Option<f32>,
    /// `WITH {quantization: int8}` → store int8 codes (cosine-only); default `None`.
    pub quantization: VectorQuantization,
    /// `CREATE VECTOR INDEX <name> IF NOT EXISTS …` — a duplicate is a no-op
    /// success instead of an "already exists" error. Mirrors
    /// [`CreateIndexClause::if_not_exists`].
    pub if_not_exists: bool,
    pub span: SourceSpan,
}

/// `CREATE FULLTEXT INDEX <name> ON :<Label>(<prop1>[, <prop2>, …])`, or the
/// Neo4j 5 spelling `… FOR (<var>:<Label>) ON EACH [<var>.<prop1>, …]` —
/// both parse to this clause.
///
/// A standalone schema command for the persistent BM25 index: the parser only
/// emits it as the sole clause of a query, and the server executes it
/// out-of-band (see [`Query::as_create_fulltext_index`]) — it never becomes a
/// `LogicalPlan`. The listed properties are concatenated per document at build
/// time; order does not affect BM25 scores.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CreateFulltextIndexClause {
    pub name: Identifier,
    pub label: Identifier,
    pub properties: Vec<Identifier>,
    /// `CREATE FULLTEXT INDEX <name> IF NOT EXISTS …` — a duplicate is a no-op
    /// success instead of an "already exists" error.
    pub if_not_exists: bool,
    /// `OPTIONS {analyzer: 'exact' | 'folded' | 'standard' | 'spanish' |
    /// 'english', stopwords: <bool>}` (or the Neo4j spelling
    /// `OPTIONS {indexConfig: {`fulltext.analyzer`: …}}`). `None` means the
    /// default, accent-folding analyzer.
    #[serde(default)]
    pub analyzer: Option<namidb_storage::text::TextAnalyzer>,
    pub span: SourceSpan,
}

/// `DROP VECTOR INDEX <name> [IF EXISTS]`.
///
/// The undo of [`CreateVectorIndexClause`]: a standalone schema command the
/// server executes out-of-band (see [`Query::as_drop_vector_index`]) — it
/// never becomes a `LogicalPlan`. Dropping removes the manifest descriptor
/// (and its `.vg` SSTs), which is the remedy for a misconfigured index — e.g.
/// a wrong `DIMENSION` that rejects every write to the property.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DropVectorIndexClause {
    pub name: Identifier,
    /// `DROP VECTOR INDEX <name> IF EXISTS` — a missing index is a no-op
    /// success instead of a "does not exist" error.
    pub if_exists: bool,
    pub span: SourceSpan,
}

/// `DROP INDEX <name> [IF EXISTS]`, also spelled
/// `DROP FULLTEXT INDEX <name> [IF EXISTS]`.
///
/// The undo of [`CreateFulltextIndexClause`]: a standalone schema command the
/// server executes out-of-band (see [`Query::as_drop_fulltext_index`]) — it
/// never becomes a `LogicalPlan`. Dropping removes the manifest descriptor
/// (and its `.ft` SSTs), so `CALL search.bm25` falls back to the exact flat
/// scan and the `(label, properties)` slot can be re-created.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DropFulltextIndexClause {
    pub name: Identifier,
    /// `DROP INDEX <name> IF EXISTS` — a missing index is a no-op success
    /// instead of a "does not exist" error.
    pub if_exists: bool,
    pub span: SourceSpan,
}

/// `ALTER FULLTEXT INDEX <name> SET OPTIONS {analyzer: …, stopwords: …}` (3.8).
///
/// The options accept the same keys and spellings as
/// [`CreateFulltextIndexClause`]'s (`analyzer`, `stopwords`, the Neo4j
/// `indexConfig: {`fulltext.analyzer`: …}` nesting), and at least one of
/// `analyzer` / `stopwords`. A key left out keeps the index's current value
/// (see [`Self::resolve`]). A standalone schema command the server executes
/// out-of-band (see [`Query::as_alter_fulltext_index`]).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AlterFulltextIndexClause {
    pub name: Identifier,
    /// The analyzer named in the options (`None` keeps the current one).
    /// Never a stop-word variant: `stopwords` carries that choice.
    pub analyzer: Option<namidb_storage::text::TextAnalyzer>,
    /// `stopwords: true | false` (`None` keeps the current choice).
    pub stopwords: Option<bool>,
    pub span: SourceSpan,
}

impl AlterFulltextIndexClause {
    /// The analyzer this ALTER asks for, given the one the index uses now.
    ///
    /// A key the options leave out keeps the current value: `{stopwords:
    /// true}` adds stop-word removal to the current language analyzer, and
    /// `{analyzer: 'english'}` keeps the current stop-word choice when
    /// moving between language analyzers. When the result is the current
    /// analyzer's language and stop-word choice, the current analyzer itself
    /// is returned (an index built with the 3.6-rc stop-word analyzer
    /// without position gaps keeps it), so such an ALTER changes nothing.
    /// `Err` with a message when the options ask for stop words on an
    /// analyzer without a language.
    pub fn resolve(
        &self,
        current: namidb_storage::text::TextAnalyzer,
    ) -> Result<namidb_storage::text::TextAnalyzer, String> {
        let base = self.analyzer.unwrap_or(current);
        let stopwords = match self.stopwords {
            Some(on) => on,
            None => current.stopwords() && base.is_language(),
        };
        let target = if base.is_language() {
            base.with_stopwords(stopwords)
                .expect("a language analyzer has stop-word variants")
        } else if stopwords {
            return Err(format!(
                "full-text option `stopwords` needs a language analyzer ('spanish' or \
                 'english'); index `{}` would use '{}'",
                self.name.name,
                base.as_str()
            ));
        } else {
            base
        };
        if target.as_str() == current.as_str() && target.stopwords() == current.stopwords() {
            return Ok(current);
        }
        Ok(target)
    }
}

/// `CREATE CONSTRAINT [name] [IF NOT EXISTS] FOR (n:Label) REQUIRE (n.p, …) IS
/// UNIQUE` (and the legacy `ON (n:Label) ASSERT …` form). A standalone schema
/// command executed out-of-band by the server (see
/// [`Query::as_create_constraint`]). `properties` holds one entry for a
/// single-property constraint and several for a composite one.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CreateConstraintClause {
    pub name: Option<Identifier>,
    pub label: Identifier,
    pub properties: Vec<Identifier>,
    pub if_not_exists: bool,
    pub span: SourceSpan,
}

/// `DROP CONSTRAINT name [IF EXISTS]`, or by definition:
/// `DROP CONSTRAINT [name] [IF EXISTS] ON (n:Label) ASSERT n.p IS UNIQUE`
/// (also `FOR … REQUIRE …`, and a parenthesized composite list). A standalone
/// schema command executed out-of-band by the server (see
/// [`Query::as_drop_constraint`]). `label` is `None` (and `properties` empty)
/// for the by-name form; with both a name and a target they must agree.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DropConstraintClause {
    pub name: Option<Identifier>,
    pub label: Option<Identifier>,
    pub properties: Vec<Identifier>,
    /// A missing constraint is a no-op success instead of an error.
    pub if_exists: bool,
    pub span: SourceSpan,
}

/// `CREATE INDEX [name] [IF NOT EXISTS] FOR (n:Label) ON (n.a[, n.b, …])`
/// (and the legacy `ON :Label(a[, b, …])` form). A standalone schema
/// command executed out-of-band by the server (see
/// [`Query::as_create_index`]). One property = the classic equality index;
/// two or more = a composite (tuple) index in declaration order.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CreateIndexClause {
    pub name: Option<Identifier>,
    /// The node label, or the relationship type when `relationship`.
    pub label: Identifier,
    /// Properties in declaration order. Length >= 1.
    pub properties: Vec<Identifier>,
    pub if_not_exists: bool,
    pub span: SourceSpan,
    /// `CREATE INDEX FOR ()-[r:T]-() ON (r.p)`: a relationship-property
    /// index on type `label`.
    #[serde(default)]
    pub relationship: bool,
}

/// Which schema objects a `SHOW` statement lists.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ShowKind {
    /// `SHOW CONSTRAINTS` (and the singular `SHOW CONSTRAINT`).
    Constraints,
    /// `SHOW INDEXES` (and the singular `SHOW INDEX`).
    Indexes,
}

/// `SHOW CONSTRAINTS` / `SHOW INDEXES` — schema introspection. A standalone
/// read-only command answered out-of-band by the server from the manifest
/// schema (see [`Query::as_show_schema`]); it never lowers to a `LogicalPlan`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ShowSchemaClause {
    pub kind: ShowKind,
    pub span: SourceSpan,
}

/// `FOREACH (<variable> IN <list> | <clause>…)`. The inner clauses are
/// updating clauses (CREATE / SET / MERGE / REMOVE / DELETE / nested FOREACH);
/// they run once per element of `list` with `variable` bound, for side effects
/// only.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ForeachClause {
    pub variable: Identifier,
    pub list: Expression,
    pub body: Vec<Clause>,
    pub span: SourceSpan,
}

/// `CALL { <subquery> }` — a subquery block. `query` is a self-contained
/// `RETURN`-terminated query (which may itself be a `UNION`); its result rows
/// are combined with the enclosing scope, and its `RETURN` columns become outer
/// bindings.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CallSubqueryClause {
    pub query: Query,
    /// `IN TRANSACTIONS [OF n ROWS]` (3.6): run the subquery in batches of
    /// `n` outer rows, each batch its own transaction. `None` for a plain
    /// `CALL { … }`.
    #[serde(default)]
    pub in_transactions: Option<InTransactions>,
    /// `OPTIONAL CALL { … }` (3.8): an outer row whose subquery yields no
    /// row is kept once, with the subquery's RETURN columns set to NULL.
    #[serde(default)]
    pub optional: bool,
    /// `CALL (*) { … }` (3.8): the body sees every variable of the outer
    /// scope. Only the ones it names are imported. (`CALL (a, b) { … }` is
    /// held as a body that starts with `WITH a, b`.)
    #[serde(default)]
    pub import_all: bool,
    pub span: SourceSpan,
}

/// The `IN TRANSACTIONS [OF <n> ROW[S]]` suffix of a CALL subquery.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct InTransactions {
    /// The batch size expression (an integer literal or a parameter);
    /// `None` uses the default (1000 rows, as in Neo4j).
    pub batch_rows: Option<Expression>,
    pub span: SourceSpan,
}

/// `CALL <namespace>.<name>([args]) [YIELD <items>]` (RFC-008 PR1) — invoke a
/// built-in procedure (`algo.wcc`, `algo.pagerank`, …) and yield its result
/// rows. A leading source clause: it introduces bindings (the YIELD columns)
/// like `MATCH`. `YIELD` is optional — without it the procedure's canonical
/// output columns are emitted.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CallClause {
    /// Procedure namespace (before the dot), e.g. `algo`. `None` for an
    /// unqualified call.
    pub namespace: Option<String>,
    /// Procedure name (after the dot, or the whole call).
    pub name: String,
    /// Positional argument expressions (may be empty).
    pub args: Vec<Expression>,
    /// `YIELD` projection items; empty when `YIELD` was omitted.
    pub yield_items: Vec<YieldItem>,
    /// `YIELD … WHERE <pred>` (3.6): a filter over the yielded rows.
    #[serde(default)]
    pub where_: Option<Expression>,
    /// `OPTIONAL CALL` (3.8): an input row the procedure yields no record
    /// for (or none that passes `YIELD … WHERE`) is kept once, with the
    /// YIELD columns set to NULL.
    #[serde(default)]
    pub optional: bool,
    pub span: SourceSpan,
}

/// One `YIELD` column: a procedure output name, optionally renamed with `AS`.
/// Unlike a projection item, YIELD columns are plain names (no expressions).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct YieldItem {
    /// The procedure's output column name being selected.
    pub name: Identifier,
    /// Optional `AS <alias>` rename.
    pub alias: Option<Identifier>,
    pub span: SourceSpan,
}

impl YieldItem {
    /// The binding name this item produces in downstream scope: the alias if
    /// given, else the column name itself.
    pub fn binding_name(&self) -> &str {
        self.alias
            .as_ref()
            .map(|a| a.name.as_str())
            .unwrap_or(&self.name.name)
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MergeClause {
    pub pattern: PatternPart,
    pub actions: Vec<MergeAction>,
    pub span: SourceSpan,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MergeAction {
    pub on: MergeTrigger,
    pub sets: Vec<SetItem>,
    pub span: SourceSpan,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum MergeTrigger {
    Match,
    Create,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SetClause {
    pub items: Vec<SetItem>,
    pub span: SourceSpan,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum SetItem {
    /// `a.prop = value`
    Property {
        target: PropertyAccess,
        value: Expression,
        span: SourceSpan,
    },
    /// `a = {prop: value, ...}` — replace all properties.
    Replace {
        target: Identifier,
        value: Expression,
        span: SourceSpan,
    },
    /// `a += {prop: value, ...}` — merge.
    Merge {
        target: Identifier,
        value: Expression,
        span: SourceSpan,
    },
    /// `a:Label[:Label...]` — add labels.
    Labels {
        target: Identifier,
        labels: Vec<Identifier>,
        span: SourceSpan,
    },
}

impl SetItem {
    pub fn span(&self) -> SourceSpan {
        match self {
            SetItem::Property { span, .. }
            | SetItem::Replace { span, .. }
            | SetItem::Merge { span, .. }
            | SetItem::Labels { span, .. } => *span,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RemoveClause {
    pub items: Vec<RemoveItem>,
    pub span: SourceSpan,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum RemoveItem {
    Property(PropertyAccess),
    Labels {
        target: Identifier,
        labels: Vec<Identifier>,
        span: SourceSpan,
    },
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DeleteClause {
    pub detach: bool,
    pub targets: Vec<Expression>,
    pub span: SourceSpan,
}

// ────────────────────────────────────────────────────────────────────
// Projection
// ────────────────────────────────────────────────────────────────────

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ProjectionItem {
    pub expression: Expression,
    pub alias: Option<Identifier>,
    pub span: SourceSpan,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct OrderItem {
    pub expression: Expression,
    pub direction: OrderDirection,
    pub span: SourceSpan,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum OrderDirection {
    Asc,
    Desc,
}

// ────────────────────────────────────────────────────────────────────
// Patterns
// ────────────────────────────────────────────────────────────────────

/// A pattern part is one chain `(a)-[r]->(b)-[s]->(c) ...` optionally bound
/// to a path variable: `p = (a)-[r]->(b)`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PatternPart {
    pub binding: Option<Identifier>,
    pub element: PatternElement,
    pub span: SourceSpan,
    /// `Some(...)` when the pattern part is wrapped in
    /// `shortestPath(...)` or `allShortestPaths(...)`. Lower
    /// translates this into the `shortest` field on
    /// [`crate::plan::LogicalPlan::Expand`]. See RFC-023.
    pub shortest_path: Option<ShortestPathMode>,
}

/// Shortest-path variant a [`PatternPart`] was wrapped in.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ShortestPathMode {
    /// `shortestPath(...)` — one path per (source, target) pair.
    First,
    /// `allShortestPaths(...)` — every path of the minimum length.
    All,
}

/// A pattern element starts with a node and alternates relationship→node.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PatternElement {
    pub head: NodePattern,
    pub chain: Vec<(RelationshipPattern, NodePattern)>,
    pub span: SourceSpan,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct NodePattern {
    pub binding: Option<Identifier>,
    pub labels: Vec<Identifier>,
    /// `true` when the labels were written with `|` (disjunction, `(n:A|B)` —
    /// matches a node carrying ANY of them) rather than `:` (conjunction,
    /// `(n:A:B)` — ALL of them). Always `false` for zero or one label.
    pub label_disjunction: bool,
    pub properties: Option<PatternProperties>,
    pub span: SourceSpan,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RelationshipPattern {
    pub direction: RelationshipDirection,
    pub binding: Option<Identifier>,
    /// Type alternation, e.g. `:KNOWS|:LIKES`. Empty = no type filter.
    pub types: Vec<Identifier>,
    pub length: Option<RelationshipLength>,
    pub properties: Option<PatternProperties>,
    pub span: SourceSpan,
}

/// Properties section of a [`NodePattern`] / [`RelationshipPattern`].
///
/// The classic Cypher form is an inline map: `(n:Person {name: 'a'})`.
/// We also accept a single `$param` reference, e.g. `(n:Person $props)`,
/// which is the standard bulk-insert idiom. The runtime is expected to
/// supply a map value for the parameter; at lower time we cannot know
/// the keys, so the executor expands the map into properties when it
/// sees the parameter spread.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum PatternProperties {
    Literal(MapLiteral),
    Parameter { name: String, span: SourceSpan },
}

impl PatternProperties {
    pub fn span(&self) -> SourceSpan {
        match self {
            PatternProperties::Literal(m) => m.span,
            PatternProperties::Parameter { span, .. } => *span,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum RelationshipDirection {
    /// `-->`
    Right,
    /// `<--`
    Left,
    /// `--`
    Both,
}

/// `*1..3` — variable-length range. Bounds are inclusive. An open upper bound
/// (`*`, `*N..`, `*..` with no max) is encoded as `max == u32::MAX`; the
/// executor clamps it to [`UNBOUNDED_VAR_LENGTH_CAP`] hops.
///
/// A bound may instead come from a query parameter (`*1..$n`, `*$n`): then
/// `min_param` / `max_param` hold the parameter name and the matching `min` /
/// `max` field is a placeholder until the executor resolves it.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RelationshipLength {
    pub min: u32,
    pub max: u32,
    pub min_param: Option<String>,
    pub max_param: Option<String>,
}

impl RelationshipLength {
    /// A fixed (parameter-free) range. Convenience for tests and rewrites.
    pub fn fixed(min: u32, max: u32) -> Self {
        Self {
            min,
            max,
            min_param: None,
            max_param: None,
        }
    }

    /// Whether either bound is supplied by a parameter (resolved at execution).
    pub fn has_param(&self) -> bool {
        self.min_param.is_some() || self.max_param.is_some()
    }
}

/// Hop cap applied to an open-ended variable-length traversal (`*`, `*N..`).
/// A finite traversal that would otherwise be unbounded stops here; an explicit
/// bound (`*1..1000`) is always honoured as written.
pub const UNBOUNDED_VAR_LENGTH_CAP: u32 = 64;

// ────────────────────────────────────────────────────────────────────
// Expressions
// ────────────────────────────────────────────────────────────────────

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Expression {
    pub kind: ExpressionKind,
    pub span: SourceSpan,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum ExpressionKind {
    Literal(Literal),
    Variable(Identifier),
    Parameter(String),
    Property(Box<PropertyAccess>),
    Index {
        target: Box<Expression>,
        index: Box<Expression>,
    },
    Range {
        target: Box<Expression>,
        from: Option<Box<Expression>>,
        to: Option<Box<Expression>>,
    },
    Unary {
        op: UnaryOp,
        expr: Box<Expression>,
    },
    Binary {
        op: BinaryOp,
        left: Box<Expression>,
        right: Box<Expression>,
    },
    In {
        item: Box<Expression>,
        list: Box<Expression>,
    },
    StringTest {
        op: StringOp,
        target: Box<Expression>,
        pattern: Box<Expression>,
    },
    IsNull {
        expr: Box<Expression>,
        negated: bool,
    },
    FunctionCall {
        name: QualifiedName,
        args: Vec<Expression>,
        distinct: bool,
    },
    Case {
        scrutinee: Option<Box<Expression>>,
        branches: Vec<CaseBranch>,
        otherwise: Option<Box<Expression>>,
    },
    Exists(Box<PatternElement>),
    /// `EXISTS { MATCH <patterns> [WHERE <pred>] }` (Neo4j 5 subquery form).
    /// A boolean: true when the (optionally outer-correlated) inner MATCH
    /// produces at least one row. The single [`MatchClause`] covers multiple
    /// comma-separated patterns and an inner `WHERE`.
    ExistsSubquery(Box<MatchClause>),
    /// `COUNT { … }` / `COLLECT { … }` subquery expressions (3.6). Lowering
    /// hoists them into a correlated `Apply` whose subplan aggregates the
    /// subquery's rows; one never reaches the evaluator in a lowered plan.
    Subquery(Box<SubqueryExpression>),
    List(Vec<Expression>),
    Map(MapLiteral),
    ListComprehension(Box<ListComprehension>),
    PatternComprehension(Box<PatternComprehension>),
    /// List quantifier predicate: `all(x IN list WHERE pred)` and its
    /// `any`/`none`/`single` siblings. Returns a boolean.
    Quantifier(Box<Quantifier>),
    /// `reduce(acc = init, x IN list | expr)` — fold `list` into a single
    /// value: `acc` starts at `init` and is rebound to `expr` per element.
    Reduce(Box<Reduce>),
    /// `*` projection placeholder. Reserved — RFC-004 §Open question Q1.
    Star,
}

/// Which subquery expression a [`SubqueryExpression`] is.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum SubqueryKind {
    /// `COUNT { … }` — the number of rows the subquery produces.
    Count,
    /// `COLLECT { … RETURN x }` — the list of the single returned column,
    /// in row order, nulls included.
    Collect,
}

/// `COUNT { <body> }` / `COLLECT { <body> }`. `query` is the body as a
/// query: the bare-pattern form `COUNT { (a)-->(b) WHERE … }` is held as a
/// single `MATCH` clause. Outer variables are visible inside the body.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SubqueryExpression {
    pub kind: SubqueryKind,
    pub query: Query,
    pub span: SourceSpan,
}

/// Which list quantifier a [`Quantifier`] expresses.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum QuantifierKind {
    /// `all(x IN list WHERE pred)` — true iff every element satisfies `pred`.
    All,
    /// `any(x IN list WHERE pred)` — true iff at least one does.
    Any,
    /// `none(x IN list WHERE pred)` — true iff no element does.
    None,
    /// `single(x IN list WHERE pred)` — true iff exactly one does.
    Single,
}

/// `<kind>(<variable> IN <list> WHERE <predicate>)`. Binds `variable` over each
/// element of `list` and evaluates `predicate`, aggregating per [`QuantifierKind`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Quantifier {
    pub kind: QuantifierKind,
    pub variable: Identifier,
    pub list: Expression,
    pub predicate: Expression,
    pub span: SourceSpan,
}

/// `reduce(<accumulator> = <init>, <variable> IN <list> | <expression>)`.
/// `accumulator` and `variable` are local bindings scoped to `expression`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Reduce {
    pub accumulator: Identifier,
    pub init: Expression,
    pub variable: Identifier,
    pub list: Expression,
    pub expression: Expression,
    pub span: SourceSpan,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PropertyAccess {
    pub target: Expression,
    pub key: Identifier,
    pub span: SourceSpan,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CaseBranch {
    pub when: Expression,
    pub then: Expression,
    pub span: SourceSpan,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ListComprehension {
    pub variable: Identifier,
    pub list: Expression,
    pub predicate: Option<Expression>,
    pub projection: Option<Expression>,
    pub span: SourceSpan,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PatternComprehension {
    pub binding: Option<Identifier>,
    pub pattern: PatternElement,
    pub predicate: Option<Expression>,
    pub projection: Expression,
    pub span: SourceSpan,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum Literal {
    Integer(i64),
    Float(f64),
    String(String),
    Boolean(bool),
    Null,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MapLiteral {
    pub entries: Vec<(Identifier, Expression)>,
    pub span: SourceSpan,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum UnaryOp {
    Neg,
    Not,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum BinaryOp {
    Add,
    Sub,
    Mul,
    Div,
    Mod,
    Pow,
    And,
    Or,
    Xor,
    Eq,
    Ne,
    Lt,
    Gt,
    Le,
    Ge,
    RegexMatch,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum StringOp {
    StartsWith,
    EndsWith,
    Contains,
}

// ────────────────────────────────────────────────────────────────────
// Identifier
// ────────────────────────────────────────────────────────────────────

#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Identifier {
    pub name: String,
    pub span: SourceSpan,
    /// True iff the source text used backticks.
    pub quoted: bool,
}

impl Identifier {
    pub fn new(name: impl Into<String>, span: SourceSpan) -> Self {
        Self {
            name: name.into(),
            span,
            quoted: false,
        }
    }

    pub fn quoted(name: impl Into<String>, span: SourceSpan) -> Self {
        Self {
            name: name.into(),
            span,
            quoted: true,
        }
    }
}

/// A name with optional namespace, e.g. `count`, `date.truncate`. Used for
/// function calls. v0 keeps the namespace open-ended; the grammar only
/// recognises `name` and `name.name`.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct QualifiedName {
    pub segments: Vec<Identifier>,
    pub span: SourceSpan,
}

impl QualifiedName {
    pub fn single(id: Identifier) -> Self {
        let span = id.span;
        Self {
            segments: vec![id],
            span,
        }
    }

    /// Joins the segments into the source representation `a.b.c`.
    pub fn joined(&self) -> String {
        self.segments
            .iter()
            .map(|s| s.name.as_str())
            .collect::<Vec<_>>()
            .join(".")
    }
}

/// Pre-order walk over `expr` and the sub-expressions written inside it
/// (not into the bodies of nested subqueries or patterns).
pub fn visit_expression_tree(expr: &Expression, f: &mut dyn FnMut(&Expression)) {
    use ExpressionKind as K;
    f(expr);
    match &expr.kind {
        K::Property(p) => visit_expression_tree(&p.target, f),
        K::Index { target, index } => {
            visit_expression_tree(target, f);
            visit_expression_tree(index, f);
        }
        K::Range { target, from, to } => {
            visit_expression_tree(target, f);
            for e in [from, to].into_iter().flatten() {
                visit_expression_tree(e, f);
            }
        }
        K::Unary { expr, .. } | K::IsNull { expr, .. } => visit_expression_tree(expr, f),
        K::Binary { left, right, .. } => {
            visit_expression_tree(left, f);
            visit_expression_tree(right, f);
        }
        K::In { item, list } => {
            visit_expression_tree(item, f);
            visit_expression_tree(list, f);
        }
        K::StringTest {
            target, pattern, ..
        } => {
            visit_expression_tree(target, f);
            visit_expression_tree(pattern, f);
        }
        K::FunctionCall { args, .. } => args.iter().for_each(|a| visit_expression_tree(a, f)),
        K::Case {
            scrutinee,
            branches,
            otherwise,
        } => {
            if let Some(s) = scrutinee {
                visit_expression_tree(s, f);
            }
            for b in branches {
                visit_expression_tree(&b.when, f);
                visit_expression_tree(&b.then, f);
            }
            if let Some(o) = otherwise {
                visit_expression_tree(o, f);
            }
        }
        K::List(items) => items.iter().for_each(|e| visit_expression_tree(e, f)),
        K::Map(m) => m
            .entries
            .iter()
            .for_each(|(_, v)| visit_expression_tree(v, f)),
        K::ListComprehension(lc) => {
            visit_expression_tree(&lc.list, f);
            if let Some(p) = &lc.predicate {
                visit_expression_tree(p, f);
            }
            if let Some(p) = &lc.projection {
                visit_expression_tree(p, f);
            }
        }
        K::Quantifier(q) => {
            visit_expression_tree(&q.list, f);
            visit_expression_tree(&q.predicate, f);
        }
        K::Reduce(r) => {
            visit_expression_tree(&r.init, f);
            visit_expression_tree(&r.list, f);
            visit_expression_tree(&r.expression, f);
        }
        K::Exists(_)
        | K::ExistsSubquery(_)
        | K::Subquery(_)
        | K::PatternComprehension(_)
        | K::Variable(_)
        | K::Parameter(_)
        | K::Literal(_)
        | K::Star => {}
    }
}
