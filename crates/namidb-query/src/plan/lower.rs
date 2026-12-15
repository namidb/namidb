//! Lowering AST → [`LogicalPlan`].
//!
//! See RFC-008 §"Lowering rules".
//!
//! Scope tracking is minimal: we keep a `BTreeSet<String>` of
//! visible bindings and emit `LowerError::BindingNotFound` when an
//! expression references an unknown name. A full type-checking semantic
//! analyzer arrives alongside aggregate detection / WITH `*`.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use super::logical::{
    AggregateExpr, CreateElement, LogicalPlan, OrderKey, ProjectionItem, RemoveOp, RowCount, SetOp,
    ShortestMode,
};
use crate::parser::{
    self as ast, BinaryOp, Clause, Expression, ExpressionKind, ForeachClause, Literal, MatchClause,
    NodePattern, PatternElement, PatternPart, PatternProperties,
    ProjectionItem as AstProjectionItem, QualifiedName, Query, RelationshipPattern, ReturnClause,
    SingleQuery, SourceSpan, UnaryOp, UnwindClause, WithClause,
};

// 3.6 fcy: COUNT { } / COLLECT { } subquery expressions and the
// CALL { } IN TRANSACTIONS batch plan.
mod subquery_expr;
pub use subquery_expr::set_endpoint_value_hoist_for_tests;
pub use subquery_expr::{
    in_transactions_imports, in_transactions_imports_in, lower_in_transactions_batch,
    InTransactionsImport, IN_TRANSACTIONS_ROWS_PARAM,
};

/// Error returned by [`lower`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LowerError {
    pub kind: LowerErrorKind,
    pub message: String,
    pub span: SourceSpan,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LowerErrorKind {
    /// Reference to a binding that is not in scope.
    BindingNotFound,
    /// Binding declared twice in the same scope.
    DoubleBinding,
    /// Feature recognised by the parser but not yet implementable.
    UnsupportedFeature,
    /// Pattern shape the lowerer cannot translate yet.
    InvalidPattern,
    /// Top-level union mixed with non-union clauses in unsupported way.
    InvalidUnion,
    /// The plan would need more memory than a query may use: its
    /// relationship-uniqueness pairs (quadratic in the relationships of one
    /// MATCH pattern) past [`set_plan_memory_limit`].
    PlanMemoryLimit,
}

/// Estimated bytes of planning memory per relationship-uniqueness pair: the
/// lowered plan and the optimizer's copies of it each hold one name per
/// pair. Measured as resident memory on 1,376 and 2,048 relationship steps
/// (290-315 bytes per pair) and a 2,048-part EXISTS (about 165).
pub const PLAN_BYTES_PER_UNIQUE_PAIR: u64 = 320;

/// The planning bound is never below this (unless it is off): 3.7.0 planned
/// patterns of up to 1,376 steps (above that it overflowed its stack), about
/// 946,000 pairs, whatever the query budget; a small budget (no memory
/// ceiling on a host of 1 GiB gives 256 MiB) must not refuse them now.
/// 320 MiB admits one pattern of up to 1,448 relationships.
pub const PLAN_MEMORY_FLOOR_BYTES: u64 = 320 * 1024 * 1024;

static PLAN_PAIR_LIMIT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

thread_local! {
    static PLAN_PAIRS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// Bound the planning memory of one statement to `bytes` (the per-query
/// memory budget, raised to [`PLAN_MEMORY_FLOOR_BYTES`]; `0` = no bound,
/// the default). A statement whose relationship-uniqueness pairs would need
/// more is refused while it is lowered ([`LowerErrorKind::PlanMemoryLimit`]),
/// before the plan and its optimizer copies are built.
pub fn set_plan_memory_limit(bytes: usize) {
    let bytes = match bytes as u64 {
        0 => 0,
        b => b.max(PLAN_MEMORY_FLOOR_BYTES),
    };
    PLAN_PAIR_LIMIT.store(
        bytes / PLAN_BYTES_PER_UNIQUE_PAIR,
        std::sync::atomic::Ordering::Relaxed,
    );
}

/// Count `pairs` more uniqueness pairs of the statement being lowered.
fn charge_unique_pairs(pairs: usize, span: SourceSpan) -> Result<(), LowerError> {
    let limit = PLAN_PAIR_LIMIT.load(std::sync::atomic::Ordering::Relaxed);
    let total = PLAN_PAIRS.with(|cell| {
        let total = cell.get().saturating_add(pairs as u64);
        cell.set(total);
        total
    });
    if limit > 0 && total > limit {
        return Err(LowerError::new(
            LowerErrorKind::PlanMemoryLimit,
            format!(
                "the plan needs more than {} bytes, the query memory budget (at least {} \
                 for planning): its patterns keep more than {limit} pairs of relationships \
                 distinct (about {} bytes each); \
                 split the pattern into several MATCH clauses or raise \
                 NAMIDB_QUERY_MEMORY_MAX_BYTES",
                limit * PLAN_BYTES_PER_UNIQUE_PAIR,
                PLAN_MEMORY_FLOOR_BYTES,
                PLAN_BYTES_PER_UNIQUE_PAIR
            ),
            span,
        ));
    }
    Ok(())
}

impl LowerError {
    fn new(kind: LowerErrorKind, msg: impl Into<String>, span: SourceSpan) -> Self {
        Self {
            kind,
            message: msg.into(),
            span,
        }
    }
}

impl fmt::Display for LowerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:?}: {} at {}", self.kind, self.message, self.span)
    }
}

impl std::error::Error for LowerError {}

/// Lower a parsed Query into a `LogicalPlan` tree.
pub fn lower(query: &Query) -> Result<LogicalPlan, LowerError> {
    PLAN_PAIRS.with(|cell| cell.set(0));
    lower_query(query, true)
}

/// Lower a query and optionally expose its top-level result stream.
///
/// `lower` passes `true`. An uncorrelated `CALL { ... }` body passes `false`
/// because unit-subquery cardinality is consumed by its enclosing Apply /
/// CrossProduct rather than being a Bolt/HTTP result boundary.
fn lower_query(query: &Query, expose_result: bool) -> Result<LogicalPlan, LowerError> {
    let exposes_rows = single_query_exposes_rows(&query.head);
    if query
        .tail
        .iter()
        .any(|part| single_query_exposes_rows(&part.query) != exposes_rows)
    {
        return Err(LowerError::new(
            LowerErrorKind::InvalidUnion,
            "UNION branches must either all expose result rows or all be write-only",
            query.span,
        ));
    }
    if exposes_rows {
        if let Some(head_columns) = single_query_column_names(&query.head) {
            for part in &query.tail {
                let Some(columns) = single_query_column_names(&part.query) else {
                    continue;
                };
                if columns != head_columns {
                    return Err(LowerError::new(
                        LowerErrorKind::InvalidUnion,
                        format!(
                            "UNION branches must return the same column names in the same \
                             order: first branch returns [{}], a later branch returns [{}]",
                            head_columns.join(", "),
                            columns.join(", ")
                        ),
                        part.query.span,
                    ));
                }
            }
        }
    }
    let mut acc = lower_single_query(&query.head)?;
    for part in &query.tail {
        let right = lower_single_query(&part.query)?;
        acc = LogicalPlan::Union {
            left: Box::new(acc),
            right: Box::new(right),
            all: part.all,
        };
    }
    if query.tail.iter().any(|p| !p.all) {
        // UNION (non-ALL) implies a final Distinct over the combined output.
        acc = LogicalPlan::Distinct {
            input: Box::new(acc),
        };
    }
    // Standalone read procedures intentionally expose their YIELD stream
    // without requiring a trailing RETURN. Only a statement that actually
    // contains a write needs the side-effect-only result boundary.
    if expose_result && !exposes_rows && acc.contains_write() {
        Ok(LogicalPlan::DiscardResult {
            input: Box::new(acc),
        })
    } else {
        Ok(acc)
    }
}

fn query_exposes_rows(query: &Query) -> bool {
    single_query_exposes_rows(&query.head)
        && query
            .tail
            .iter()
            .all(|part| single_query_exposes_rows(&part.query))
}

fn single_query_exposes_rows(query: &SingleQuery) -> bool {
    match query.clauses.last() {
        Some(Clause::Return(_) | Clause::Call(_)) => true,
        Some(Clause::CallSubquery(call)) => query_exposes_rows(&call.query),
        _ => false,
    }
}

/// The output column names of a single UNION branch, in order — `None` when
/// the final clause's shape cannot be derived syntactically (write-only
/// branches, CALL without YIELD, subquery composition), in which case the
/// branch is not validated against the head.
fn single_query_column_names(query: &SingleQuery) -> Option<Vec<String>> {
    match query.clauses.last()? {
        Clause::Return(ret) => Some(
            ret.items
                .iter()
                .map(|item| {
                    item.alias
                        .as_ref()
                        .map(|alias| alias.name.clone())
                        .unwrap_or_else(|| canonical_alias(&item.expression))
                })
                .collect(),
        ),
        Clause::Call(call) if !call.yield_items.is_empty() => Some(
            call.yield_items
                .iter()
                .map(|item| item.binding_name().to_string())
                .collect(),
        ),
        _ => None,
    }
}

fn lower_single_query(query: &SingleQuery) -> Result<LogicalPlan, LowerError> {
    let mut ctx = LowerCtx::new();
    lower_clause_seq(&query.clauses, &mut ctx, None, query.span)
}

/// Lower a sequence of clauses onto an optional `initial` plan, threading
/// `ctx`. Used both for a top-level single query (fresh ctx, no initial plan)
/// and for a correlated subquery body (ctx pre-seeded with the imported
/// bindings, `initial` an `Argument` carrying them).
fn lower_clause_seq(
    clauses: &[Clause],
    ctx: &mut LowerCtx,
    initial: Option<LogicalPlan>,
    span: SourceSpan,
) -> Result<LogicalPlan, LowerError> {
    let mut plan: Option<LogicalPlan> = initial;

    for clause in clauses {
        match clause {
            Clause::Match(m) => {
                let p = lower_match(m, plan, ctx)?;
                plan = Some(p);
            }
            Clause::Where(_) => {
                return Err(LowerError::new(
                    LowerErrorKind::InvalidPattern,
                    "free-standing WHERE clause should be attached to MATCH or WITH",
                    clause.span(),
                ));
            }
            Clause::Return(r) => {
                let base = plan.take().unwrap_or(LogicalPlan::Empty);
                plan = Some(lower_return(r, base, ctx)?);
            }
            Clause::With(w) => {
                let base = plan.take().unwrap_or(LogicalPlan::Empty);
                plan = Some(lower_with(w, base, ctx)?);
            }
            Clause::Unwind(u) => {
                let base = plan.take().unwrap_or(LogicalPlan::Empty);
                plan = Some(subquery_expr::lower_unwind_hoisting(u, base, ctx)?);
            }
            Clause::Create(c) => {
                let base = plan.take().unwrap_or(LogicalPlan::Empty);
                plan = Some(subquery_expr::lower_create_hoisting(c, base, ctx)?);
            }
            Clause::Merge(m) => {
                let base = plan.take().unwrap_or(LogicalPlan::Empty);
                plan = Some(subquery_expr::lower_merge_hoisting(m, base, ctx)?);
            }
            Clause::Set(s) => {
                let base = require_input(plan.take(), clause.span())?;
                plan = Some(subquery_expr::lower_set_hoisting(s, base, ctx)?);
            }
            Clause::Remove(r) => {
                let base = require_input(plan.take(), clause.span())?;
                plan = Some(lower_remove(r, base, ctx)?);
            }
            Clause::Delete(d) => {
                let base = require_input(plan.take(), clause.span())?;
                plan = Some(lower_delete(d, base, ctx)?);
            }
            Clause::Foreach(fe) => {
                // Standalone FOREACH (no preceding clause) drives off one empty
                // row, like a bare CREATE.
                let base = plan.take().unwrap_or(LogicalPlan::Empty);
                plan = Some(subquery_expr::lower_foreach_hoisting(fe, base, ctx)?);
            }
            // `CREATE VECTOR INDEX` is schema DDL, not a query operator: the
            // server intercepts a standalone one before lowering (see
            // `Query::as_create_vector_index`). With the feature compiled in,
            // reaching this arm means the DDL was combined with other clauses
            // or lowered directly via the library API — reject it rather than
            // silently dropping it. With the feature compiled OUT the server
            // hook does not exist, so even a sole statement lands here: name
            // the missing build feature instead of implying a mis-combined
            // query (the official images/binaries ship with both features).
            Clause::CreateVectorIndex(_) => {
                return Err(LowerError::new(
                    LowerErrorKind::UnsupportedFeature,
                    if cfg!(feature = "vector-index") {
                        "CREATE VECTOR INDEX is a schema command and must be the \
                         sole statement; it cannot be lowered to a query plan"
                    } else {
                        "this server was built without the vector-index feature; \
                         the official Docker image and release binaries include \
                         it — rebuild with --features vector-index"
                    },
                    clause.span(),
                ));
            }
            Clause::CreateFulltextIndex(_) => {
                return Err(LowerError::new(
                    LowerErrorKind::UnsupportedFeature,
                    if cfg!(feature = "text-index") {
                        "CREATE FULLTEXT INDEX is a schema command and must be the \
                         sole statement; it cannot be lowered to a query plan"
                    } else {
                        "this server was built without the text-index feature; \
                         the official Docker image and release binaries include \
                         it — rebuild with --features text-index"
                    },
                    clause.span(),
                ));
            }
            Clause::DropVectorIndex(_) => {
                return Err(LowerError::new(
                    LowerErrorKind::UnsupportedFeature,
                    if cfg!(feature = "vector-index") {
                        "DROP VECTOR INDEX is a schema command and must be the \
                         sole statement; it cannot be lowered to a query plan"
                    } else {
                        "this server was built without the vector-index feature; \
                         the official Docker image and release binaries include \
                         it — rebuild with --features vector-index"
                    },
                    clause.span(),
                ));
            }
            Clause::DropFulltextIndex(_) => {
                return Err(LowerError::new(
                    LowerErrorKind::UnsupportedFeature,
                    if cfg!(feature = "text-index") {
                        "DROP INDEX is a schema command and must be the sole \
                         statement; it cannot be lowered to a query plan"
                    } else {
                        "this server was built without the text-index feature; \
                         the official Docker image and release binaries include \
                         it — rebuild with --features text-index"
                    },
                    clause.span(),
                ));
            }
            Clause::AlterFulltextIndex(_) => {
                return Err(LowerError::new(
                    LowerErrorKind::UnsupportedFeature,
                    if cfg!(feature = "text-index") {
                        "ALTER FULLTEXT INDEX is a schema command and must be the sole \
                         statement; it cannot be lowered to a query plan"
                    } else {
                        "this server was built without the text-index feature; \
                         the official Docker image and release binaries include \
                         it — rebuild with --features text-index"
                    },
                    clause.span(),
                ));
            }
            Clause::CreateConstraint(_) => {
                return Err(LowerError::new(
                    LowerErrorKind::UnsupportedFeature,
                    "CREATE CONSTRAINT is a schema command and must be the sole \
                     statement; it cannot be lowered to a query plan",
                    clause.span(),
                ));
            }
            Clause::DropConstraint(_) => {
                return Err(LowerError::new(
                    LowerErrorKind::UnsupportedFeature,
                    "DROP CONSTRAINT is a schema command and must be the sole \
                     statement; it cannot be lowered to a query plan",
                    clause.span(),
                ));
            }
            Clause::CreateIndex(_) => {
                return Err(LowerError::new(
                    LowerErrorKind::UnsupportedFeature,
                    "CREATE INDEX is a schema command and must be the sole \
                     statement; it cannot be lowered to a query plan",
                    clause.span(),
                ));
            }
            Clause::ShowSchema(_) => {
                return Err(LowerError::new(
                    LowerErrorKind::UnsupportedFeature,
                    "SHOW CONSTRAINTS / SHOW INDEXES is a schema command and must \
                     be the sole statement; it cannot be lowered to a query plan",
                    clause.span(),
                ));
            }
            // 3.8: `OPTIONAL CALL proc(...) YIELD ...` — a left outer join
            // of every input row with the procedure's records.
            Clause::Call(c) if c.optional => {
                let base = plan.take();
                plan = Some(lower_optional_call(c, base, ctx, clause.span())?);
            }
            // 3.8: a pattern comprehension or a COUNT / COLLECT / EXISTS
            // subquery in the procedure's arguments.
            Clause::Call(c)
                if subquery_expr::call_args_hoistable(c)
                    && (plan.is_none()
                        || crate::exec::plan_routes::enabled(
                            crate::exec::plan_routes::Route::CallAfterClauses,
                        )) =>
            {
                if let Some(base) = &plan {
                    if base.contains_write() {
                        return Err(LowerError::new(
                            LowerErrorKind::UnsupportedFeature,
                            "a CALL after a write clause cannot hold a pattern comprehension \
                             or a subquery in its arguments; compute it in a WITH first",
                            clause.span(),
                        ));
                    }
                }
                let base = plan.take();
                plan = Some(subquery_expr::lower_call_hoisting(c, base, ctx)?);
            }
            Clause::Call(c) => {
                // CALL is a source clause (like MATCH). As the first clause it
                // is a leaf; after MATCH / WITH / UNWIND (3.6) it runs once per
                // input row, its arguments read from that row, and each row is
                // joined with the procedure's records (`Apply`). With
                // `NAMIDB_CALL_AFTER_CLAUSES=0` a later CALL is rejected.
                match plan.take() {
                    None => plan = Some(lower_call(c, ctx)?),
                    // 3.6 c-call: after a write clause too, over the
                    // statement's own staged writes (`NAMIDB_CALL_AFTER_WRITE=0`
                    // refuses it again).
                    Some(base)
                        if (!base.contains_write()
                            || crate::exec::plan_routes::enabled(
                                crate::exec::plan_routes::Route::CallAfterWrite,
                            ))
                            && crate::exec::plan_routes::enabled(
                                crate::exec::plan_routes::Route::CallAfterClauses,
                            ) =>
                    {
                        // Without YIELD the procedure's canonical columns
                        // would silently replace bound variables of the
                        // same name.
                        if c.yield_items.is_empty() {
                            return Err(LowerError::new(
                                LowerErrorKind::InvalidPattern,
                                "a CALL after other clauses must name its columns with YIELD",
                                clause.span(),
                            ));
                        }
                        // 3.6 c-call: after a write, only the procedures that
                        // read the staged rows exactly like a MATCH (search,
                        // graph algorithms). Schema introspection lists the
                        // committed schema and runs as its own statement.
                        if base.contains_write()
                            && !crate::exec::procedure_writes::describable(
                                c.namespace.as_deref(),
                                &c.name,
                            )
                        {
                            return Err(LowerError::new(
                                LowerErrorKind::UnsupportedFeature,
                                "only search.* and algo.* procedures can follow a write \
                                 clause; run this CALL as its own statement",
                                clause.span(),
                            ));
                        }
                        for arg in &c.args {
                            check_expression_bindings(arg, ctx)?;
                        }
                        // `YIELD … WHERE` goes above the Apply, where the
                        // outer row is merged in: the predicate may read it.
                        let call = lower_call_procedure(c, ctx)?;
                        let applied = LogicalPlan::Apply {
                            input: Box::new(base),
                            subplan: Box::new(call),
                            optional: None,
                        };
                        plan = Some(yield_where(c, applied, ctx)?);
                    }
                    Some(_) => {
                        return Err(LowerError::new(
                            LowerErrorKind::InvalidPattern,
                            "CALL must be the first clause in a query",
                            clause.span(),
                        ));
                    }
                }
            }
            Clause::CallSubquery(cs) => {
                let base = plan.take();
                let (subplan, produced, correlated) = lower_call_subquery(cs, ctx)?;
                if cs.optional {
                    // 3.8 `OPTIONAL CALL { … }`: a row the body answers with
                    // no row is kept once, its RETURN columns NULL. An
                    // uncorrelated body (no Argument) runs once and its
                    // answer is reused for every row.
                    check_optional_call_body(cs, &subplan)?;
                    // Only the call's own columns are padded: a variable
                    // bound before the call keeps its value on a row the
                    // body answers with no row. `lower_call_subquery`
                    // already refuses or drops an outer name, so this only
                    // guards a case it would miss.
                    let pad: Vec<String> = produced
                        .iter()
                        .filter(|a| !ctx.bindings.contains(*a))
                        .cloned()
                        .collect();
                    for a in &produced {
                        ctx.bindings.insert(a.clone());
                    }
                    plan = Some(LogicalPlan::Apply {
                        input: Box::new(base.unwrap_or(LogicalPlan::Empty)),
                        subplan: Box::new(subplan),
                        optional: Some(pad),
                    });
                    continue;
                }
                // The subquery's RETURN columns become outer bindings; its
                // internal bindings stay local.
                for a in produced {
                    ctx.bindings.insert(a);
                }
                let writes = subplan.contains_write();
                let unit = writes && !query_exposes_rows(&cs.query);
                plan = Some(match base {
                    // A correlated subquery needs an outer row; without a
                    // preceding clause it degenerates to its (uncorrelated)
                    // self. A unit body always goes under an `Apply` with a
                    // `DiscardResult` root, also when it is updating-only:
                    // it then answers one row whatever it yields, and none
                    // of its bindings (named or the anonymous `__anon…`
                    // names its own scope gave its elements) reach a
                    // following CREATE / MERGE / FOREACH, which would
                    // otherwise see a name already bound and create
                    // nothing (rQ13-2).
                    None if unit => LogicalPlan::Apply {
                        input: Box::new(LogicalPlan::Empty),
                        subplan: Box::new(unit_call_body(subplan)),
                        optional: None,
                    },
                    None => subplan,
                    // A body that writes runs once per outer row, correlated
                    // or not (openCypher: a CALL subquery is executed for
                    // each incoming row). A unit body (no RETURN) is marked
                    // by a `DiscardResult` root: the Apply then keeps each
                    // outer row once, unchanged, whatever the body yields,
                    // and none of the body's variables reach the outer row
                    // (rQ13-2).
                    Some(b) if correlated || writes => LogicalPlan::Apply {
                        input: Box::new(b),
                        subplan: Box::new(if unit {
                            unit_call_body(subplan)
                        } else {
                            subplan
                        }),
                        optional: None,
                    },
                    Some(b) => LogicalPlan::CrossProduct {
                        left: Box::new(b),
                        right: Box::new(subplan),
                    },
                });
            }
        }
    }

    plan.ok_or_else(|| {
        LowerError::new(
            LowerErrorKind::InvalidPattern,
            "query produced no operators",
            span,
        )
    })
}

fn require_input(p: Option<LogicalPlan>, span: SourceSpan) -> Result<LogicalPlan, LowerError> {
    p.ok_or_else(|| {
        LowerError::new(
            LowerErrorKind::InvalidPattern,
            "this clause requires a preceding MATCH/WITH/UNWIND",
            span,
        )
    })
}

/// Lower a `CALL { … }` subquery block to `(subplan, produced_bindings,
/// correlated)`. The body's RETURN columns are `produced_bindings`.
///
/// Uncorrelated: the body is self-contained, lowered in a fresh scope; the
/// caller combines it with the outer rows via `CrossProduct`. Correlated (a
/// leading `WITH` importing outer bindings): the body is rooted at an `Argument`
/// carrying the imports and the caller wraps it in an `Apply` (per-outer-row
/// lateral join).
fn lower_call_subquery(
    cs: &ast::CallSubqueryClause,
    outer_ctx: &LowerCtx,
) -> Result<(LogicalPlan, Vec<String>, bool), LowerError> {
    if cs.import_all {
        // 3.8 `CALL (*) { … }`: every outer variable is in the body's scope,
        // so a RETURN column may not reuse one of their names (Neo4j's
        // rule). Only the variables the body names are imported: the
        // Argument copies each imported value for every run, and a large
        // list the body never reads would be copied for nothing.
        check_returns_not_outer(cs, outer_ctx)?;
        check_call_returns(cs, outer_ctx)?;
        let imports = call_all_imports(&cs.query, &outer_ctx.bindings);
        if !imports.is_empty() {
            if !cs.query.tail.is_empty() {
                return Err(LowerError::new(
                    LowerErrorKind::UnsupportedFeature,
                    "a correlated CALL subquery (CALL (x), CALL (*) or an importing WITH) \
                     cannot use UNION yet",
                    cs.span,
                ));
            }
            let mut sub = LowerCtx::new();
            for name in &imports {
                sub.bindings.insert(name.clone());
            }
            let base = LogicalPlan::Argument {
                bindings: imports.clone(),
            };
            let subplan = lower_clause_seq(&cs.query.head.clauses, &mut sub, Some(base), cs.span)?;
            let produced = subquery_produced(&cs.query.head, &subplan);
            let produced = settle_produced(cs, produced, outer_ctx, &imports)?;
            return Ok((subplan, produced, true));
        }
        // Names no outer variable: an uncorrelated body (below).
    } else {
        check_call_returns(cs, outer_ctx)?;
    }
    if let Some(Clause::With(w)) = cs.query.head.clauses.first() {
        let imports_outer = w.items.iter().any(|it| {
            matches!(&it.expression.kind, ExpressionKind::Variable(v)
                if outer_ctx.bindings.contains(&v.name))
        });
        if imports_outer {
            if !cs.query.tail.is_empty() {
                return Err(LowerError::new(
                    LowerErrorKind::UnsupportedFeature,
                    "a correlated CALL subquery (CALL (x), CALL (*) or an importing WITH) \
                     cannot use UNION yet",
                    cs.span,
                ));
            }
            // The importing WITH must be a pure pass-through of bound variables.
            let pure = w.where_.is_none()
                && w.order_by.is_empty()
                && w.skip.is_none()
                && w.limit.is_none()
                && !w.distinct
                && w.items.iter().all(|it| {
                    it.alias.is_none() && matches!(&it.expression.kind, ExpressionKind::Variable(_))
                });
            if !pure {
                return Err(LowerError::new(
                    LowerErrorKind::UnsupportedFeature,
                    "the importing WITH of a correlated CALL subquery may only list \
                     already-bound variables (no aliases, WHERE, ORDER BY, SKIP, LIMIT or DISTINCT)",
                    w.span,
                ));
            }
            let imports: Vec<String> = w
                .items
                .iter()
                .map(|it| match &it.expression.kind {
                    ExpressionKind::Variable(v) => v.name.clone(),
                    _ => unreachable!("verified pure above"),
                })
                .collect();
            for name in &imports {
                if !outer_ctx.bindings.contains(name) {
                    return Err(LowerError::new(
                        LowerErrorKind::InvalidPattern,
                        "CALL subquery imports a variable that is not bound in the outer query",
                        w.span,
                    ));
                }
            }
            let mut sub = LowerCtx::new();
            for name in &imports {
                sub.bindings.insert(name.clone());
            }
            let base = LogicalPlan::Argument {
                bindings: imports.clone(),
            };
            let subplan =
                lower_clause_seq(&cs.query.head.clauses[1..], &mut sub, Some(base), cs.span)?;
            let produced = subquery_produced(&cs.query.head, &subplan);
            let produced = settle_produced(cs, produced, outer_ctx, &imports)?;
            return Ok((subplan, produced, true));
        }
    }
    // Uncorrelated: lower the (possibly UNION) body as a self-contained query.
    let subplan = lower_query(&cs.query, false)?;
    let produced = subquery_produced(&cs.query.head, &subplan);
    let produced = settle_produced(cs, produced, outer_ctx, &[])?;
    Ok((subplan, produced, false))
}

/// Every CALL subquery form (`CALL { … }`, an importing `WITH`, `CALL (x)`
/// and `CALL (*)`, optional or not): a RETURN column may not be named like a
/// variable bound before the call (Neo4j: "variable already declared"). The
/// column would replace the outer value, and an `OPTIONAL CALL` would pad
/// the outer variable with NULL on a row the body answers with no row.
/// `RETURN *` is settled by [`settle_produced`].
fn check_call_returns(
    cs: &ast::CallSubqueryClause,
    outer_ctx: &LowerCtx,
) -> Result<(), LowerError> {
    let parts = std::iter::once(&cs.query.head).chain(cs.query.tail.iter().map(|p| &p.query));
    for part in parts {
        let Some(Clause::Return(r)) = part.clauses.last() else {
            continue;
        };
        for item in &r.items {
            let name = match (&item.alias, &item.expression.kind) {
                (Some(alias), _) => alias.name.clone(),
                (None, ExpressionKind::Star) => continue,
                (None, _) => canonical_alias(&item.expression),
            };
            if outer_ctx.bindings.contains(&name) && !is_internal_binding(&name) {
                return Err(outer_return_error(&name, item.span));
            }
        }
    }
    Ok(())
}

/// The columns a CALL subquery adds to the outer row. A name `RETURN *`
/// expanded to that is an imported variable is dropped: the body cannot
/// rebind it, so its value is the outer one, and keeping it would let an
/// `OPTIONAL CALL` pad it with NULL. Any other outer name is refused, as
/// [`check_call_returns`] refuses a named column.
fn settle_produced(
    cs: &ast::CallSubqueryClause,
    produced: Vec<String>,
    outer_ctx: &LowerCtx,
    imports: &[String],
) -> Result<Vec<String>, LowerError> {
    let mut kept = Vec::with_capacity(produced.len());
    for name in produced {
        if !outer_ctx.bindings.contains(&name) || is_internal_binding(&name) {
            kept.push(name);
        } else if !imports.contains(&name) {
            return Err(outer_return_error(&name, cs.span));
        }
    }
    Ok(kept)
}

fn outer_return_error(name: &str, span: SourceSpan) -> LowerError {
    LowerError::new(
        LowerErrorKind::DoubleBinding,
        format!(
            "variable `{name}` is already declared in the outer scope, so a CALL \
             subquery cannot RETURN a column of that name (rename the column)"
        ),
        span,
    )
}

/// The bindings a CALL subquery exposes to the enclosing scope: its trailing
/// RETURN columns only. A body that does not end in RETURN (a write-only unit
/// subquery, say) exposes nothing — so the subquery's internal bindings never
/// leak into the outer query.
fn subquery_produced(query: &SingleQuery, subplan: &LogicalPlan) -> Vec<String> {
    if matches!(query.clauses.last(), Some(Clause::Return(_))) {
        crate::optimize::produced_aliases(subplan)
            .into_iter()
            .collect()
    } else {
        Vec::new()
    }
}

/// The subplan of a unit CALL subquery (a body that writes and has no
/// RETURN) under its `Apply`: a `DiscardResult` root marks it, so the write
/// executor runs the body once per outer row and keeps that row once,
/// unchanged, merging none of the body's variables (openCypher: a unit
/// subquery does not change the number of outer rows, and its variables are
/// local to it).
pub(crate) fn unit_call_body(subplan: LogicalPlan) -> LogicalPlan {
    LogicalPlan::DiscardResult {
        input: Box::new(subplan),
    }
}

/// Whether `name` is one of lowering's own bindings (anonymous pattern
/// elements, hoisted subquery columns, aggregate slots), which a user never
/// wrote and `CALL (*)` must not import.
fn is_internal_binding(name: &str) -> bool {
    if name.starts_with(' ') {
        return true;
    }
    ["__anonr", "__anonm", "__anon", "__pc", "__agg"]
        .iter()
        .any(|stem| {
            name.strip_prefix(stem)
                .is_some_and(|rest| !rest.is_empty() && rest.bytes().all(|b| b.is_ascii_digit()))
        })
}

/// The outer variables a `CALL (*) { … }` body imports: the user-visible
/// ones it names, or all of them when the body holds something the name
/// walk does not see into (a `*` projection, a schema clause).
fn call_all_imports(body: &Query, outer: &BTreeSet<String>) -> Vec<String> {
    let mut named = BTreeSet::new();
    crate::optimize::visit_query_names(body, &mut named);
    let all = named.contains(crate::optimize::OPAQUE_ALIAS);
    outer
        .iter()
        .filter(|b| !is_internal_binding(b))
        .filter(|b| all || named.contains(*b))
        .cloned()
        .collect()
}

/// The variables a `CALL (*) { … } IN TRANSACTIONS` body imports, given
/// the variables bound before it.
pub(crate) fn call_all_imports_after(body: &Query, outer: &BTreeSet<String>) -> Vec<String> {
    call_all_imports(body, outer)
}

/// The user-visible bindings in scope after `clauses` (a statement prefix),
/// or the lowering error those clauses raise.
pub fn bindings_after_clauses(clauses: &[Clause]) -> Result<BTreeSet<String>, LowerError> {
    let mut ctx = LowerCtx::new();
    if !clauses.is_empty() {
        let span = clauses[0].span();
        lower_clause_seq(clauses, &mut ctx, None, span)?;
    }
    Ok(ctx
        .bindings
        .into_iter()
        .filter(|b| !is_internal_binding(b))
        .collect())
}

/// `CALL (*) { … RETURN x }` with `x` an outer variable: Neo4j refuses the
/// RETURN, since the body already sees `x`.
fn check_returns_not_outer(
    cs: &ast::CallSubqueryClause,
    outer_ctx: &LowerCtx,
) -> Result<(), LowerError> {
    let parts = std::iter::once(&cs.query.head).chain(cs.query.tail.iter().map(|p| &p.query));
    for part in parts {
        let Some(Clause::Return(r)) = part.clauses.last() else {
            continue;
        };
        for item in &r.items {
            let name = match (&item.alias, &item.expression.kind) {
                (Some(alias), _) => alias.name.clone(),
                (None, ExpressionKind::Star) => continue,
                (None, _) => canonical_alias(&item.expression),
            };
            if outer_ctx.bindings.contains(&name) && !is_internal_binding(&name) {
                return Err(LowerError::new(
                    LowerErrorKind::DoubleBinding,
                    format!(
                        "variable `{name}` is already declared in the outer scope; \
                         CALL (*) imports it, so the subquery cannot RETURN it again \
                         (rename the column)"
                    ),
                    item.span,
                ));
            }
        }
    }
    Ok(())
}

/// What `OPTIONAL CALL { … }` refuses: a body that writes (the row it
/// would pad has no write to undo) and `IN TRANSACTIONS`, and a body with
/// no RETURN (nothing to pad: Neo4j requires one for a read-only body).
fn check_optional_call_body(
    cs: &ast::CallSubqueryClause,
    subplan: &LogicalPlan,
) -> Result<(), LowerError> {
    if cs.in_transactions.is_some() {
        return Err(LowerError::new(
            LowerErrorKind::UnsupportedFeature,
            "OPTIONAL CALL { … } IN TRANSACTIONS is not supported; drop OPTIONAL",
            cs.span,
        ));
    }
    if subplan.contains_write() {
        return Err(LowerError::new(
            LowerErrorKind::UnsupportedFeature,
            "an OPTIONAL CALL { … } subquery cannot write; use CALL { … } for a \
             subquery that writes",
            cs.span,
        ));
    }
    if !query_exposes_rows(&cs.query) {
        return Err(LowerError::new(
            LowerErrorKind::InvalidPattern,
            "an OPTIONAL CALL { … } subquery must end with RETURN",
            cs.span,
        ));
    }
    Ok(())
}

/// 3.8 `OPTIONAL CALL proc(...) YIELD ... [WHERE ...]`: `Apply { input,
/// Filter?(CallProcedure), optional: YIELD names }`. The YIELD WHERE sits
/// inside the optional part, as an OPTIONAL MATCH's WHERE does: a row whose
/// records it all rejects is kept once with NULLs. As the first clause the
/// input is the one empty row, so an empty answer is one NULL row.
fn lower_optional_call(
    c: &ast::CallClause,
    base: Option<LogicalPlan>,
    ctx: &mut LowerCtx,
    span: SourceSpan,
) -> Result<LogicalPlan, LowerError> {
    if c.yield_items.is_empty() {
        return Err(LowerError::new(
            LowerErrorKind::InvalidPattern,
            "OPTIONAL CALL must name the procedure's columns with YIELD",
            span,
        ));
    }
    if let Some(base) = &base {
        if !crate::exec::plan_routes::enabled(crate::exec::plan_routes::Route::CallAfterClauses)
            || (base.contains_write()
                && !crate::exec::plan_routes::enabled(
                    crate::exec::plan_routes::Route::CallAfterWrite,
                ))
        {
            return Err(LowerError::new(
                LowerErrorKind::InvalidPattern,
                "CALL must be the first clause in a query",
                span,
            ));
        }
        if base.contains_write()
            && !crate::exec::procedure_writes::describable(c.namespace.as_deref(), &c.name)
        {
            return Err(LowerError::new(
                LowerErrorKind::UnsupportedFeature,
                "only search.* and algo.* procedures can follow a write \
                 clause; run this CALL as its own statement",
                span,
            ));
        }
    }
    for arg in &c.args {
        check_expression_bindings(arg, ctx)?;
    }
    if c.args
        .iter()
        .any(subquery_expr::contains_hoistable_subquery)
        || c.where_
            .as_ref()
            .is_some_and(subquery_expr::contains_hoistable_subquery)
    {
        return Err(LowerError::new(
            LowerErrorKind::UnsupportedFeature,
            "OPTIONAL CALL cannot hold a subquery, pattern predicate or pattern \
             comprehension in its arguments or YIELD … WHERE; compute it in a WITH \
             before the call",
            span,
        ));
    }
    let outer: BTreeSet<String> = ctx.bindings.clone();
    let mut subplan = lower_call_procedure(c, ctx)?;
    if let Some(pred) = &c.where_ {
        check_expression_bindings(pred, ctx)?;
        subplan = LogicalPlan::Filter {
            input: Box::new(subplan),
            predicate: pred.clone(),
        };
    }
    let pad = ctx
        .bindings
        .iter()
        .filter(|b| !outer.contains(*b))
        .cloned()
        .collect();
    Ok(LogicalPlan::Apply {
        input: Box::new(base.unwrap_or(LogicalPlan::Empty)),
        subplan: Box::new(subplan),
        optional: Some(pad),
    })
}

/// Lower a `CALL` source clause to a `CallProcedure` leaf. Normalises the
/// YIELD items into `(source_column, binding_name)` and introduces the
/// binding names so a following `RETURN`/`WITH` can see them.
fn lower_call(c: &ast::CallClause, ctx: &mut LowerCtx) -> Result<LogicalPlan, LowerError> {
    let plan = lower_call_procedure(c, ctx)?;
    yield_where(c, plan, ctx)
}

/// The `CallProcedure` of a CALL clause, its YIELD columns introduced,
/// without its `YIELD … WHERE`.
fn lower_call_procedure(
    c: &ast::CallClause,
    ctx: &mut LowerCtx,
) -> Result<LogicalPlan, LowerError> {
    let yield_items: Vec<(String, String)> = c
        .yield_items
        .iter()
        .map(|y| (y.name.name.clone(), y.binding_name().to_string()))
        .collect();
    for (_, bind) in &yield_items {
        ctx.introduce(bind, c.span)?;
    }
    let plan = LogicalPlan::CallProcedure {
        namespace: c.namespace.clone(),
        name: c.name.clone(),
        args: c.args.clone(),
        yield_items,
        limit_hint: None,
        node_projection: Default::default(),
    };
    Ok(plan)
}

/// 3.6 fcy: `YIELD … WHERE <pred>` filters the yielded rows, like a
/// `WITH * WHERE <pred>` right after the call (over `plan`, which binds the
/// YIELD columns and, for a later CALL, the outer row).
fn yield_where(
    c: &ast::CallClause,
    plan: LogicalPlan,
    ctx: &mut LowerCtx,
) -> Result<LogicalPlan, LowerError> {
    match &c.where_ {
        Some(pred) => {
            check_expression_bindings(pred, ctx)?;
            attach_where(plan, pred, ctx)
        }
        None => Ok(plan),
    }
}

// ─────────────────────────── lowering ctx ────────────────────────────

struct LowerCtx {
    bindings: BTreeSet<String>,
    /// Monotonic source of internal binding names for anonymous path
    /// elements (see [`LowerCtx::fill_anonymous_path_bindings`]). Never
    /// reset, so names stay unique across clauses.
    anon_counter: usize,
    /// Relationships bound so far by the MATCH clause being lowered, with
    /// their types (empty = any), for relationship uniqueness. `None`
    /// outside a MATCH pattern.
    clause_rels: Option<Vec<(String, Vec<String>)>>,
    /// Every `__anon<N>` below this is in `bindings` (see
    /// [`anonymous_alias`]); reset wherever a binding is removed, so the
    /// search for the first unused name does not restart at 0 for each
    /// anonymous node of a long pattern (quadratic in the parts).
    anon_floor: usize,
}

impl LowerCtx {
    fn new() -> Self {
        Self {
            bindings: BTreeSet::new(),
            anon_counter: 0,
            clause_rels: None,
            anon_floor: 0,
        }
    }

    /// Cypher relationship uniqueness: two relationships of one MATCH
    /// clause never bind the same relationship. Returns `parts` with an
    /// internal `__anonr<N>` alias on every anonymous relationship whose
    /// types overlap another one of the clause, so the hops after it can
    /// compare against it (see `Expand::unique_rels`). shortestPath parts
    /// are left out. A variable-length hop is only named when a later hop
    /// needs it: binding its relationship list sends it to the flat
    /// executor, and anchor inversion, which may need the other order,
    /// never moves a variable-length hop.
    fn name_unique_rels(&mut self, parts: &[PatternPart]) -> Vec<PatternPart> {
        let mut out = parts.to_vec();
        let all: Vec<Vec<String>> = out
            .iter()
            .filter(|p| p.shortest_path.is_none())
            .flat_map(|p| p.element.chain.iter().map(|(rel, _)| rel_type_names(rel)))
            .collect();
        let mut at = 0;
        for part in out.iter_mut().filter(|p| p.shortest_path.is_none()) {
            for (rel, _) in part.element.chain.iter_mut() {
                let mine = at;
                at += 1;
                let later_only = rel.length.is_some();
                let shared = all.iter().enumerate().any(|(i, t)| {
                    (i > mine || (i < mine && !later_only)) && rel_types_overlap(t, &all[mine])
                });
                if rel.binding.is_none() && shared {
                    let name = loop {
                        let n = self.anon_counter;
                        self.anon_counter += 1;
                        let name = format!("__anonr{n}");
                        if !self.bindings.contains(&name) {
                            break name;
                        }
                    };
                    rel.binding = Some(ast::Identifier::new(name, rel.span));
                }
            }
        }
        out
    }

    /// A fresh internal binding name. The leading space can never appear
    /// in a user-written identifier, so it cannot collide with a real
    /// binding (and reads as internal if it ever surfaces).
    fn fresh_anon(&mut self, span: SourceSpan) -> ast::Identifier {
        let n = self.anon_counter;
        self.anon_counter += 1;
        ast::Identifier::new(format!(" anon{n}"), span)
    }

    /// Return a copy of `elem` with every anonymous head node,
    /// relationship, and target node given a fresh internal binding.
    ///
    /// A *bound* path (`p = ...`) must address each element so
    /// [`build_path_constructor`] can assemble it. Clients like gdotv
    /// write path bindings with anonymous elements — `p = ()-[]->()` for
    /// the default graph view, `p = ()-[r]-()` for edge expansion — which
    /// would otherwise be rejected. Synthesising bindings makes those
    /// behave exactly like the explicitly-aliased form.
    fn fill_anonymous_path_bindings(&mut self, elem: &PatternElement) -> PatternElement {
        let mut out = elem.clone();
        if out.head.binding.is_none() {
            out.head.binding = Some(self.fresh_anon(out.head.span));
        }
        for (rel, target) in out.chain.iter_mut() {
            if rel.binding.is_none() {
                rel.binding = Some(self.fresh_anon(rel.span));
            }
            if target.binding.is_none() {
                target.binding = Some(self.fresh_anon(target.span));
            }
        }
        out
    }

    fn introduce(&mut self, name: &str, span: SourceSpan) -> Result<(), LowerError> {
        if !self.bindings.insert(name.to_string()) {
            return Err(LowerError::new(
                LowerErrorKind::DoubleBinding,
                format!("binding `{}` is already in scope", name),
                span,
            ));
        }
        Ok(())
    }

    /// `MATCH ... (a) ...` allows reusing an already-bound name as a back-
    /// reference (no new binding, just constraint). Used by patterns that
    /// reference previously bound variables.
    fn introduce_or_reuse(&mut self, name: &str) {
        self.bindings.insert(name.to_string());
    }

    fn ensure(&self, name: &str, span: SourceSpan) -> Result<(), LowerError> {
        if self.bindings.contains(name) {
            Ok(())
        } else {
            Err(LowerError::new(
                LowerErrorKind::BindingNotFound,
                format!("binding `{}` is not in scope", name),
                span,
            ))
        }
    }

    fn reset_to(&mut self, names: impl IntoIterator<Item = String>) {
        self.bindings = names.into_iter().collect();
        self.anon_floor = 0;
    }
}

// ─────────────────────────── MATCH ───────────────────────────────────

fn lower_match(
    m: &MatchClause,
    input: Option<LogicalPlan>,
    ctx: &mut LowerCtx,
) -> Result<LogicalPlan, LowerError> {
    // Lower each comma-separated pattern part against the accumulated plan.
    // Threading the carried plan (rather than lowering a later part against
    // an empty input and cross-joining the two subtrees) is what keeps OUTER
    // bindings in scope for every part: a fresh node still cross-products
    // with the input via `combine`, but its inline-property filters that
    // reference an outer binding (e.g. `MATCH (a {x: row.a}), (b {y: row.b})`
    // driven by an UNWIND `row`) are lifted ABOVE the join and stay bound.
    // A part whose head re-uses an already-bound alias reuses that binding
    // instead of emitting a new scan (see `lower_node_pattern_head`).
    // 3.8: inline property values holding a pattern comprehension or a
    // subquery move to the WHERE, which hoists them.
    let moved = subquery_expr::move_hoistable_inline_properties(m, ctx);
    let m = moved.as_ref().unwrap_or(m);
    let patterns = split_shortest_path_endpoints(&m.patterns, ctx);
    let patterns = ctx.name_unique_rels(&patterns);
    if m.optional && !optional_per_hop(m, &patterns, ctx) {
        // The pattern matches as a whole or not at all: lower it as a plain
        // MATCH over the outer row and keep the row with NULLs when it
        // yields nothing.
        let outer: Vec<String> = ctx.bindings.iter().cloned().collect();
        // A pattern that names no outer variable gets an empty Argument,
        // which `apply_rows` reads as "run once for every row". 3.8: the
        // Argument imports only the outer variables the pattern and its
        // WHERE name (all of them when a subquery body there is not
        // analysed), so rows that differ only in a variable the pattern
        // never reads share one subplan answer (the statement memo keys on
        // the imported values).
        let named = crate::optimize::match_clause_aliases(&patterns, m.where_.as_ref());
        let opaque = named.contains(crate::optimize::OPAQUE_ALIAS);
        let imported: Vec<String> = outer
            .iter()
            .filter(|b| opaque || named.contains(*b))
            .cloned()
            .collect();
        let argument = LogicalPlan::Argument {
            bindings: if outer.iter().any(|b| named.contains(b)) {
                imported
            } else {
                Vec::new()
            },
        };
        let subplan = lower_match_body(m, &patterns, Some(argument), false, ctx)?;
        let pad = ctx
            .bindings
            .iter()
            .filter(|b| !outer.contains(b))
            .cloned()
            .collect();
        return Ok(LogicalPlan::Apply {
            input: Box::new(input.unwrap_or(LogicalPlan::Empty)),
            subplan: Box::new(subplan),
            optional: Some(pad),
        });
    }
    lower_match_body(m, &patterns, input, m.optional, ctx)
}

/// `p = shortestPath((a:L {k: 1})-[*]-(b:L {k: 2}))` declares its endpoints
/// inline; the shortest-path operator needs them bound beforehand. Split
/// each endpoint that carries labels or properties, is anonymous, or is not
/// bound yet into its own pattern part ahead of the path, and leave the
/// path naming the variables: `(a:L {k: 1}), (b:L {k: 2}), p =
/// shortestPath((a)-[*]-(b))`, which is the same match.
fn split_shortest_path_endpoints(parts: &[PatternPart], ctx: &mut LowerCtx) -> Vec<PatternPart> {
    if !parts.iter().any(|p| p.shortest_path.is_some()) {
        return parts.to_vec();
    }
    let mut bound: BTreeSet<String> = ctx.bindings.clone();
    let mut out = Vec::with_capacity(parts.len() + 2);
    for part in parts {
        if part.shortest_path.is_none() || part.element.chain.len() != 1 {
            bound.extend(crate::optimize::match_clause_aliases(
                std::slice::from_ref(part),
                None,
            ));
            out.push(part.clone());
            continue;
        }
        let mut part = part.clone();
        let (_, target) = &mut part.element.chain[0];
        for node in [&mut part.element.head, target] {
            let needs_split = node.binding.is_none()
                || !node.labels.is_empty()
                || node.properties.is_some()
                || node
                    .binding
                    .as_ref()
                    .is_some_and(|b| !bound.contains(&b.name));
            if !needs_split {
                continue;
            }
            let binding = match &node.binding {
                Some(b) => b.clone(),
                None => ctx.fresh_anon(node.span),
            };
            let mut declared = node.clone();
            declared.binding = Some(binding.clone());
            bound.insert(binding.name.clone());
            out.push(PatternPart {
                binding: None,
                element: PatternElement {
                    head: declared,
                    chain: Vec::new(),
                    span: node.span,
                },
                span: node.span,
                shortest_path: None,
            });
            *node = NodePattern {
                binding: Some(binding),
                labels: Vec::new(),
                label_disjunction: false,
                properties: None,
                span: node.span,
            };
        }
        bound.extend(crate::optimize::match_clause_aliases(
            std::slice::from_ref(&part),
            None,
        ));
        out.push(part);
    }
    out
}

fn lower_match_body(
    m: &MatchClause,
    patterns: &[PatternPart],
    input: Option<LogicalPlan>,
    optional: bool,
    ctx: &mut LowerCtx,
) -> Result<LogicalPlan, LowerError> {
    let outer_rels = ctx.clause_rels.replace(Vec::new());
    let mut plan = input;
    let mut where_ = m.where_.clone();
    if let Some(w) = where_.as_mut() {
        let introduced: BTreeSet<String> = crate::optimize::match_clause_aliases(patterns, None)
            .into_iter()
            .filter(|a| !ctx.bindings.contains(a))
            .collect();
        add_implied_in_lists(w, &introduced);
    }
    // Columns the endpoint hoist adds for this `WHERE` only.
    let mut hoisted_endpoints = Vec::new();
    if let Some(w) = where_.as_mut() {
        if let Some(p) = plan.take() {
            plan = Some(subquery_expr::hoist_bound_endpoints(
                w,
                p,
                ctx,
                &mut hoisted_endpoints,
            )?);
        }
    }
    for part in patterns {
        for part in anchor_at_bound_node(part, where_.as_ref(), ctx) {
            plan = Some(lower_pattern_part(&part, plan, optional, ctx)?);
        }
    }
    ctx.clause_rels = outer_rels;
    let mut plan = plan.expect("MATCH must have ≥ 1 pattern part");
    if let Some(pred) = &where_ {
        check_expression_bindings(pred, ctx)?;
        plan = attach_where(plan, pred, ctx)?;
    }
    for name in hoisted_endpoints {
        ctx.bindings.remove(&name);
        ctx.anon_floor = 0;
    }
    Ok(plan)
}

/// `(a)-[:R]->(b)<-[:S]-(c)` with `a` new and unlabelled and `b` already
/// bound starts at `a`: lowering scans every node for every input row and
/// keeps the ones that reach `b`, which is a cross product of the input with
/// the whole graph. Start at the first bound node
/// instead: walk back to the head with each hop inverted, then continue
/// forward from the bound node, as two parts of the same `MATCH`
/// (`(b)<-[:R]-(a), (b)<-[:S]-(c)`). The matches are the same and each
/// relationship keeps its stored endpoints, so the rows are the same; only
/// their order can differ.
///
/// Only for a head without labels, which would scan every node (a labelled
/// head is left to the cost-based `anchor_choice` pass). Also left alone: a
/// named path or shortest path (the path is built head first), a
/// variable-length hop on the inverted side (its relationship list is in
/// pattern order), and a head with inline properties or a `WHERE` pin on
/// its id, which a point seek serves better than the walk.
fn anchor_at_bound_node(
    part: &PatternPart,
    where_: Option<&ast::Expression>,
    ctx: &LowerCtx,
) -> Vec<PatternPart> {
    let unchanged = || vec![part.clone()];
    if part.binding.is_some() || part.shortest_path.is_some() {
        return unchanged();
    }
    let elem = &part.element;
    let head = &elem.head;
    let head_bound = head
        .binding
        .as_ref()
        .is_some_and(|b| ctx.bindings.contains(&b.name));
    // A labelled head is a label scan; whether walking from the bound node
    // reads less depends on degrees, which `anchor_choice` weighs with
    // statistics for a single hop. An unlabelled head reads every node, and
    // the walk always wins.
    if head_bound || head.properties.is_some() || !head.labels.is_empty() {
        return unchanged();
    }
    if let Some(name) = head.binding.as_ref().map(|b| b.name.as_str()) {
        if where_.is_some_and(|w| where_pins_id_of(w, name)) {
            return unchanged();
        }
    }
    let Some(k) = elem.chain.iter().position(|(_, node)| {
        node.binding
            .as_ref()
            .is_some_and(|b| ctx.bindings.contains(&b.name))
    }) else {
        return unchanged();
    };
    // Hops `0..=k` lead from the head to the bound node `chain[k].1`.
    if elem.chain[..=k].iter().any(|(rel, _)| rel.length.is_some()) {
        return unchanged();
    }
    let anchor = elem.chain[k].1.clone();
    let mut back = Vec::with_capacity(k + 1);
    for i in (0..=k).rev() {
        let mut rel = elem.chain[i].0.clone();
        rel.direction = match rel.direction {
            ast::RelationshipDirection::Right => ast::RelationshipDirection::Left,
            ast::RelationshipDirection::Left => ast::RelationshipDirection::Right,
            ast::RelationshipDirection::Both => ast::RelationshipDirection::Both,
        };
        let node = if i == 0 {
            head.clone()
        } else {
            elem.chain[i - 1].1.clone()
        };
        back.push((rel, node));
    }
    let mut out = vec![PatternPart {
        binding: None,
        element: PatternElement {
            head: anchor.clone(),
            chain: back,
            span: elem.span,
        },
        span: part.span,
        shortest_path: None,
    }];
    if k + 1 < elem.chain.len() {
        out.push(PatternPart {
            binding: None,
            element: PatternElement {
                head: NodePattern {
                    binding: anchor.binding.clone(),
                    labels: Vec::new(),
                    label_disjunction: false,
                    properties: None,
                    span: anchor.span,
                },
                chain: elem.chain[k + 1..].to_vec(),
                span: elem.span,
            },
            span: part.span,
            shortest_path: None,
        });
    }
    out
}

/// Whether a top-level conjunct of `where_` pins the id of `name`
/// (`id(n) = x`, `elementId(n) IN xs`), which a point seek serves better
/// than a walk. (A property comparison cannot anchor an unlabelled node.)
fn where_pins_id_of(where_: &ast::Expression, name: &str) -> bool {
    use ast::ExpressionKind as K;
    let reads = |e: &ast::Expression| match &e.kind {
        K::FunctionCall { name: f, args, .. } => {
            f.segments.len() == 1
                && matches!(
                    f.segments[0].name.to_ascii_lowercase().as_str(),
                    "id" | "elementid"
                )
                && args
                    .first()
                    .is_some_and(|a| matches!(&a.kind, K::Variable(v) if v.name == name))
        }
        _ => false,
    };
    match &where_.kind {
        K::Binary {
            op: BinaryOp::And,
            left,
            right,
        } => where_pins_id_of(left, name) || where_pins_id_of(right, name),
        K::Binary {
            op: BinaryOp::Eq,
            left,
            right,
        } => reads(left) || reads(right),
        K::In { item, .. } => reads(item),
        _ => false,
    }
}

/// Whether an `OPTIONAL MATCH` can run as optional Expands, each padding
/// NULLs on its own. That is only the whole-pattern answer for one hop
/// from a bound node with nothing else to check: a second hop, a `WHERE`,
/// inline properties or a label on the bound start can rule out a match
/// after the first hop already bound its target.
fn optional_per_hop(m: &MatchClause, patterns: &[PatternPart], ctx: &LowerCtx) -> bool {
    let [part] = patterns else {
        return false;
    };
    let elem = &part.element;
    let [(_, target)] = elem.chain.as_slice() else {
        return false;
    };
    m.where_.is_none()
        && elem
            .head
            .binding
            .as_ref()
            .is_some_and(|b| ctx.bindings.contains(&b.name))
        && elem.head.labels.is_empty()
        && elem.head.properties.is_none()
        && target.properties.is_none()
        && !(match_rel_properties_enabled() && elem.chain[0].0.properties.is_some())
        && !target.label_disjunction
}

/// `NAMIDB_MATCH_REL_PROPERTIES=0` restores the 3.5.5 behaviour of ignoring
/// an inline property map on a MATCH relationship (`-[r:T {p: 1}]->`).
fn match_rel_properties_enabled() -> bool {
    !std::env::var("NAMIDB_MATCH_REL_PROPERTIES").is_ok_and(|v| {
        matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "0" | "false" | "no" | "off"
        )
    })
}

/// Split a WHERE predicate into a SemiApply chain (for top-level
/// `EXISTS(pattern)` / `NOT EXISTS(pattern)` terms in the AND-tree) plus
/// a residual Filter for the rest. The order of SemiApply nodes follows
/// the order the terms appear in the source.
fn attach_where(
    input: LogicalPlan,
    pred: &Expression,
    ctx: &mut LowerCtx,
) -> Result<LogicalPlan, LowerError> {
    let mut plan = input;
    let mut residuals: Vec<Expression> = Vec::new();
    for term in collect_and_terms(pred) {
        match classify_exists_term(&term) {
            Some((source, negated)) => {
                let subplan = match source {
                    ExistsSource::Pattern(pattern) => lower_exists_subplan(&pattern, ctx)?,
                    ExistsSource::Subquery(mc) => lower_exists_subquery_block(&mc, ctx)?,
                };
                plan = LogicalPlan::SemiApply {
                    input: Box::new(plan),
                    subplan: Box::new(subplan),
                    negated,
                };
            }
            None => residuals.push(term),
        }
    }
    // 3.6 fcy: terms holding COUNT { } / COLLECT { } run after the plain
    // ones, so the subqueries only run for rows the cheap terms keep.
    let (with_subqueries, residuals): (Vec<_>, Vec<_>) = residuals
        .into_iter()
        .partition(subquery_expr::contains_hoistable_subquery);
    if let Some(residual) = rebuild_and_chain(residuals) {
        plan = LogicalPlan::Filter {
            input: Box::new(plan),
            predicate: residual,
        };
    }
    if !with_subqueries.is_empty() {
        plan = subquery_expr::filter_with_subqueries(plan, with_subqueries, ctx)?;
    }
    Ok(plan)
}

/// `WHERE (a.id = $x AND b.id = $y) OR (a.id = $y AND b.id = $x)` keeps
/// only rows whose `a.id` is `$x` or `$y`, but no single conjunct says so, so
/// nothing anchors `a` and the whole pattern is enumerated before the `OR`
/// filters it (the pattern comprehensions of IC14). For every property of a
/// variable this `MATCH` introduces that each disjunct of a top-level `OR`
/// pins with an equality, add the implied `a.id IN [$x, $y]` as one more
/// conjunct, which the lookup rules can anchor on. The `OR` stays: the new
/// conjunct holds whenever it does, so the rows kept are the same. Only
/// equalities with a stable right side (literals, parameters, variables,
/// property reads, `id`, `elementId`, `startNode`, `endNode`) are used.
fn add_implied_in_lists(where_: &mut Expression, introduced: &BTreeSet<String>) {
    fn or_terms(expr: &Expression, out: &mut Vec<Expression>) {
        match &expr.kind {
            ExpressionKind::Binary {
                op: BinaryOp::Or,
                left,
                right,
            } => {
                or_terms(left, out);
                or_terms(right, out);
            }
            _ => out.push(expr.clone()),
        }
    }
    fn stable(expr: &Expression) -> bool {
        match &expr.kind {
            ExpressionKind::Literal(_)
            | ExpressionKind::Parameter(_)
            | ExpressionKind::Variable(_) => true,
            ExpressionKind::Property(p) => stable(&p.target),
            ExpressionKind::FunctionCall {
                name,
                args,
                distinct: false,
            } => {
                name.segments.len() == 1
                    && matches!(
                        name.segments[0].name.to_ascii_lowercase().as_str(),
                        "id" | "elementid" | "startnode" | "endnode"
                    )
                    && args.iter().all(stable)
            }
            _ => false,
        }
    }
    // `(variable, key) -> value` for each `v.k = value` conjunct.
    fn pins(
        disjunct: &Expression,
        introduced: &BTreeSet<String>,
    ) -> BTreeMap<(String, String), Expression> {
        let mut out = BTreeMap::new();
        for term in collect_and_terms(disjunct) {
            let ExpressionKind::Binary {
                op: BinaryOp::Eq,
                left,
                right,
            } = &term.kind
            else {
                continue;
            };
            for (side, value) in [(left, right), (right, left)] {
                let ExpressionKind::Property(p) = &side.kind else {
                    continue;
                };
                let ExpressionKind::Variable(v) = &p.target.kind else {
                    continue;
                };
                if !introduced.contains(&v.name)
                    || !stable(value)
                    || crate::optimize::expression_aliases(value).contains(&v.name)
                {
                    continue;
                }
                out.entry((v.name.clone(), p.key.name.clone()))
                    .or_insert_with(|| (**value).clone());
            }
        }
        out
    }
    const MAX_DISJUNCTS: usize = 16;
    let mut implied = Vec::new();
    for term in collect_and_terms(where_) {
        let mut disjuncts = Vec::new();
        or_terms(&term, &mut disjuncts);
        if disjuncts.len() < 2 || disjuncts.len() > MAX_DISJUNCTS {
            continue;
        }
        let per: Vec<_> = disjuncts.iter().map(|d| pins(d, introduced)).collect();
        for ((var, key), first) in &per[0] {
            let k = (var.clone(), key.clone());
            let mut values = vec![first.clone()];
            if !per[1..].iter().all(|m| match m.get(&k) {
                Some(v) => {
                    values.push(v.clone());
                    true
                }
                None => false,
            }) {
                continue;
            }
            let span = term.span;
            implied.push(Expression {
                kind: ExpressionKind::In {
                    item: Box::new(Expression {
                        kind: ExpressionKind::Property(Box::new(ast::PropertyAccess {
                            target: Expression {
                                kind: ExpressionKind::Variable(ast::Identifier::new(
                                    var.clone(),
                                    span,
                                )),
                                span,
                            },
                            key: ast::Identifier::new(key.clone(), span),
                            span,
                        })),
                        span,
                    }),
                    list: Box::new(Expression {
                        kind: ExpressionKind::List(values),
                        span,
                    }),
                },
                span,
            });
        }
    }
    if implied.is_empty() {
        return;
    }
    let mut terms = implied;
    terms.extend(collect_and_terms(where_));
    if let Some(rebuilt) = rebuild_and_chain(terms) {
        *where_ = rebuilt;
    }
}

fn collect_and_terms(expr: &Expression) -> Vec<Expression> {
    match &expr.kind {
        ExpressionKind::Binary {
            op: BinaryOp::And,
            left,
            right,
        } => {
            let mut v = collect_and_terms(left);
            v.extend(collect_and_terms(right));
            v
        }
        _ => vec![expr.clone()],
    }
}

/// The body of an EXISTS-family WHERE term: either a single inline pattern
/// (`EXISTS(p)`) or a subquery block (`EXISTS { MATCH … }`).
enum ExistsSource {
    Pattern(PatternElement),
    Subquery(Box<MatchClause>),
}

fn classify_exists_term(term: &Expression) -> Option<(ExistsSource, bool)> {
    match &term.kind {
        ExpressionKind::Exists(p) => Some((ExistsSource::Pattern(p.as_ref().clone()), false)),
        ExpressionKind::ExistsSubquery(mc) => Some((ExistsSource::Subquery(mc.clone()), false)),
        ExpressionKind::Unary {
            op: UnaryOp::Not,
            expr,
        } => match &expr.kind {
            ExpressionKind::Exists(p) => Some((ExistsSource::Pattern(p.as_ref().clone()), true)),
            ExpressionKind::ExistsSubquery(mc) => Some((ExistsSource::Subquery(mc.clone()), true)),
            _ => None,
        },
        _ => None,
    }
}

fn rebuild_and_chain(terms: Vec<Expression>) -> Option<Expression> {
    let mut iter = terms.into_iter();
    let first = iter.next()?;
    Some(iter.fold(first, |acc, next| {
        let span = SourceSpan::new(acc.span.start, next.span.end);
        Expression {
            kind: ExpressionKind::Binary {
                op: BinaryOp::And,
                left: Box::new(acc),
                right: Box::new(next),
            },
            span,
        }
    }))
}

/// Lower an `EXISTS(pattern)` subplan. The pattern's back-references to
/// outer bindings are resolved against `outer_ctx`; new bindings
/// introduced by the pattern remain local to the subplan.
fn lower_exists_subplan(
    elem: &PatternElement,
    outer_ctx: &LowerCtx,
) -> Result<LogicalPlan, LowerError> {
    let mut sub = LowerCtx::new();
    sub.bindings = outer_ctx.bindings.clone();
    sub.anon_floor = 0;
    lower_unique_element(elem, &mut sub)
}

/// Make the correlation `Argument` of a subplan carry every outer variable
/// the subplan names, not only the one it starts from. A pattern predicate
/// lowers to `Argument[a] -> Expand(a -> b)`, and when `b` is bound outside
/// too the Expand checks the edge against the row's `b` (a back-reference);
/// an Argument that copied only `a` left `b` unbound, so `WHERE NOT
/// (a)--(b)` with both ends bound failed with an internal error. The names
/// are added after lowering, so the Argument's first binding stays the
/// pattern's source.
fn widen_argument(plan: &mut LogicalPlan, outer: &BTreeSet<String>, named: &BTreeSet<String>) {
    if let LogicalPlan::Argument { bindings } = plan {
        if !bindings.is_empty() {
            for name in named.iter().filter(|n| outer.contains(*n)) {
                if !bindings.contains(name) {
                    bindings.push(name.clone());
                }
            }
        }
        return;
    }
    for child in plan.children_mut() {
        widen_argument(child, outer, named);
    }
}

/// Lower a lone pattern element (a WHERE pattern predicate, `EXISTS(...)`,
/// a pattern comprehension) with relationship uniqueness across its hops,
/// as `lower_match` gives a MATCH clause.
fn lower_unique_element(
    elem: &PatternElement,
    ctx: &mut LowerCtx,
) -> Result<LogicalPlan, LowerError> {
    lower_unique_element_reading(elem, &BTreeSet::new(), ctx)
}

/// [`lower_unique_element`] for a subplan whose rows must also carry the
/// outer variables in `reads` (a pattern comprehension's `WHERE` and
/// projection read them from the subplan's rows).
fn lower_unique_element_reading(
    elem: &PatternElement,
    reads: &BTreeSet<String>,
    ctx: &mut LowerCtx,
) -> Result<LogicalPlan, LowerError> {
    let part = PatternPart {
        binding: None,
        element: elem.clone(),
        span: elem.span,
        shortest_path: None,
    };
    let part = ctx.name_unique_rels(&[part]).remove(0);
    let outer_rels = ctx.clause_rels.replace(Vec::new());
    let outer = ctx.bindings.clone();
    let mut named = crate::optimize::match_clause_aliases(std::slice::from_ref(&part), None);
    named.extend(reads.iter().cloned());
    let input = outer_seed(&part.element.head, &outer, &named);
    let plan = lower_pattern_element(&part.element, input, false, ShortestMode::None, ctx);
    ctx.clause_rels = outer_rels;
    let mut plan = plan?;
    widen_argument(&mut plan, &outer, &named);
    Ok(plan)
}

/// 3.7: the correlation `Argument` for a subplan whose first node is new
/// but which names outer variables further on (`exists((:A)-->(b))`,
/// `[(m)-->(b) | m]`, `EXISTS { MATCH (m)-->(x) WHERE m.k = b.k }`). Such a
/// subplan started from a bare scan whose rows held only its own
/// variables, so the walk's back-reference to `b`, or a `WHERE` reading
/// it, failed with an internal error. It now starts from the outer row
/// crossed with the scan, as a whole-pattern `OPTIONAL MATCH` does. `None`
/// when the first node is bound (its `Argument` is widened instead) or
/// nothing outer is named.
fn outer_seed(
    head: &NodePattern,
    outer: &BTreeSet<String>,
    named: &BTreeSet<String>,
) -> Option<LogicalPlan> {
    if head
        .binding
        .as_ref()
        .is_some_and(|b| outer.contains(&b.name))
    {
        return None;
    }
    let bindings: Vec<String> = outer
        .iter()
        .filter(|b| named.contains(*b))
        .cloned()
        .collect();
    (!bindings.is_empty()).then_some(LogicalPlan::Argument { bindings })
}

/// Lower an `EXISTS { MATCH … }` subquery block. Outer bindings are seeded so
/// back-references resolve (correlated via the SemiApply outer row); bindings
/// introduced inside the block stay local. The block's own `WHERE` is lowered
/// by `lower_match`, so a nested EXISTS inside it hoists recursively.
fn lower_exists_subquery_block(
    mc: &MatchClause,
    outer_ctx: &LowerCtx,
) -> Result<LogicalPlan, LowerError> {
    let mut sub = LowerCtx::new();
    sub.bindings = outer_ctx.bindings.clone();
    sub.anon_floor = 0;
    let named = crate::optimize::match_clause_aliases(&mc.patterns, mc.where_.as_ref());
    let input = mc
        .patterns
        .first()
        .and_then(|part| outer_seed(&part.element.head, &outer_ctx.bindings, &named));
    let mut plan = lower_match(mc, input, &mut sub)?;
    widen_argument(&mut plan, &outer_ctx.bindings, &named);
    Ok(plan)
}

/// Lower the subplan of a pattern comprehension. Like `lower_exists_subplan`
/// but also folds the comprehension's `predicate` as a Filter on top so
/// the projection step only sees rows that satisfy it.
fn lower_pattern_comprehension_subplan(
    pc: &ast::PatternComprehension,
    outer_ctx: &LowerCtx,
) -> Result<LogicalPlan, LowerError> {
    let mut sub = LowerCtx::new();
    sub.bindings = outer_ctx.bindings.clone();
    sub.anon_floor = 0;
    // The WHERE and the projection run on the subplan's rows: the outer
    // variables they read travel in its Argument.
    let mut reads = crate::optimize::expression_aliases(&pc.projection);
    if let Some(pred) = &pc.predicate {
        reads.extend(crate::optimize::expression_aliases(pred));
    }
    let mut plan = lower_unique_element_reading(&pc.pattern, &reads, &mut sub)?;
    if let Some(pred) = &pc.predicate {
        plan = LogicalPlan::Filter {
            input: Box::new(plan),
            predicate: pred.clone(),
        };
    }
    Ok(plan)
}

/// Hoist top-level `PatternComprehension` items into a chain of
/// `PatternList` operators wrapping `input`. Each hoisted comprehension
/// is replaced in the projection by a synthetic `__pcN` variable. A nested
/// `PatternComprehension` (an operand, a function argument) is left to
/// `subquery_expr::hoist_in_projection`, which plans it as a correlated
/// `COLLECT { … }`.
fn hoist_pattern_comprehensions(
    items: Vec<AstProjectionItem>,
    mut plan: LogicalPlan,
    ctx: &mut LowerCtx,
) -> Result<(Vec<AstProjectionItem>, LogicalPlan), LowerError> {
    let mut new_items = Vec::with_capacity(items.len());
    let mut counter = ctx
        .bindings
        .iter()
        .filter(|b| b.starts_with("__pc"))
        .count();
    // 3.7: a comprehension whose `WHERE` or projection reads the graph
    // itself (a pattern predicate, `EXISTS`, `COUNT { }`, a nested
    // comprehension, `startNode()`) was refused: a `PatternList`
    // evaluates both row by row. It now takes the nested path below.
    let row_by_row = |pc: &ast::PatternComprehension| {
        !subquery_expr::contains_hoistable_subquery(&pc.projection)
            && !pc
                .predicate
                .as_ref()
                .is_some_and(subquery_expr::contains_hoistable_subquery)
    };
    for item in items {
        let hoisted = match &item.expression.kind {
            ExpressionKind::PatternComprehension(pc) if row_by_row(pc) => Some(pc),
            _ => None,
        };
        if let Some(pc) = hoisted {
            let alias = format!("__pc{}", counter);
            counter += 1;
            let subplan = lower_pattern_comprehension_subplan(pc, ctx)?;
            plan = LogicalPlan::PatternList {
                input: Box::new(plan),
                subplan: Box::new(subplan),
                projection: pc.projection.clone(),
                alias: alias.clone(),
            };
            ctx.bindings.insert(alias.clone());
            let span = item.expression.span;
            new_items.push(AstProjectionItem {
                expression: Expression {
                    kind: ExpressionKind::Variable(ast::Identifier::new(alias, span)),
                    span,
                },
                alias: item.alias,
                span: item.span,
            });
        } else {
            // A nested one is hoisted with the subquery expressions
            // (`subquery_expr::hoist_in_projection`).
            new_items.push(item);
        }
    }
    Ok((new_items, plan))
}

fn lower_pattern_part(
    part: &PatternPart,
    input: Option<LogicalPlan>,
    optional: bool,
    ctx: &mut LowerCtx,
) -> Result<LogicalPlan, LowerError> {
    let shortest = part
        .shortest_path
        .map(|m| match m {
            ast::ShortestPathMode::First => ShortestMode::First,
            ast::ShortestPathMode::All => ShortestMode::All,
        })
        .unwrap_or(ShortestMode::None);
    if shortest != ShortestMode::None {
        validate_shortest_path_pattern_v0(part, &part.element, ctx)?;
        // shortestPath: the executor materialises the path trail
        // directly into the named binding, so the lower does NOT
        // emit a Project + build_path_constructor (which would
        // produce a static node list). We thread the path name
        // through to the Expand so the walker can populate it.
        if let Some(path_bind) = &part.binding {
            ctx.introduce(&path_bind.name, path_bind.span)?;
            let plan = lower_pattern_element(&part.element, input, optional, shortest, ctx)?;
            return Ok(attach_path_binding(plan, &path_bind.name));
        }
        return lower_pattern_element(&part.element, input, optional, shortest, ctx);
    }
    if let Some(path_bind) = &part.binding {
        // Anonymous path elements (`p = ()-[]->()`, `p = ()-[r]-()`) get
        // fresh internal bindings so the path can be assembled; without
        // this the lower rejects them. See `fill_anonymous_path_bindings`.
        let element = ctx.fill_anonymous_path_bindings(&part.element);
        let plan = lower_pattern_element(&element, input, optional, shortest, ctx)?;
        ctx.introduce(&path_bind.name, path_bind.span)?;
        // A variable-length path binding (`p = (a)-[*1..3]->(b)`) can't be
        // assembled statically — the hop count varies per match. Thread the
        // name to the Expand so the walker materialises the trail directly,
        // exactly like shortestPath above: the executor builds the trail
        // whenever `path_binding` is set (see `materialise_trail` in the
        // walker), not only in shortestPath mode.
        if element.chain.iter().any(|(rel, _)| rel.length.is_some()) {
            return Ok(attach_path_binding(plan, &path_bind.name));
        }
        let path_expr = build_path_constructor(&element, path_bind.span);
        return Ok(LogicalPlan::Project {
            input: Box::new(plan),
            items: vec![ProjectionItem {
                expression: path_expr,
                alias: path_bind.name.clone(),
            }],
            distinct: false,
            discard_input_bindings: false,
        });
    }
    lower_pattern_element(&part.element, input, optional, shortest, ctx)
}

/// Walk the plan top-down until the first `Expand` and set its
/// `path_binding`. Used by `lower_pattern_part` to communicate the
/// path variable name to the executor for shortestPath.
fn attach_path_binding(plan: LogicalPlan, name: &str) -> LogicalPlan {
    match plan {
        LogicalPlan::Expand {
            input,
            source,
            edge_type,
            direction,
            rel_alias,
            target_alias,
            target_labels,
            length,
            optional,
            back_reference,
            shortest,
            path_binding: _,
            unique_rels,
        } => LogicalPlan::Expand {
            input,
            source,
            edge_type,
            direction,
            rel_alias,
            target_alias,
            target_labels,
            length,
            optional,
            back_reference,
            shortest,
            path_binding: Some(name.to_string()),
            unique_rels,
        },
        LogicalPlan::Filter { input, predicate } => LogicalPlan::Filter {
            input: Box::new(attach_path_binding(*input, name)),
            predicate,
        },
        other => other,
    }
}

fn validate_shortest_path_pattern_v0(
    part: &PatternPart,
    elem: &PatternElement,
    ctx: &LowerCtx,
) -> Result<(), LowerError> {
    // 1. path binding required.
    if part.binding.is_none() {
        return Err(LowerError::new(
            LowerErrorKind::UnsupportedFeature,
            "shortestPath / allShortestPaths require a path variable \
             (e.g. `MATCH p = shortestPath(...)`)",
            part.span,
        ));
    }
    // 2. Single relationship hop.
    if elem.chain.len() != 1 {
        return Err(LowerError::new(
            LowerErrorKind::UnsupportedFeature,
            "shortestPath accepts a single relationship hop; \
             split multi-leg paths across separate MATCH clauses",
            part.span,
        ));
    }
    let (rel, target) = &elem.chain[0];
    // 3. A variable-length relationship. An open upper bound (`*`, `*0..`,
    //    `*1..`) searches breadth-first until the target is reached or the
    //    reachable graph is exhausted (each node is expanded once), under the
    //    query's deadline and memory limit; with a lower bound of 2 or more
    //    it is capped at `UNBOUNDED_VAR_LENGTH_CAP` hops like any open
    //    variable-length pattern.
    match &rel.length {
        Some(l) if l.max_param.is_none() => {}
        Some(_) => {
            return Err(LowerError::new(
                LowerErrorKind::UnsupportedFeature,
                "shortestPath does not take a parameter as its upper bound; \
                 write the bound as a number or leave it open (`*`)",
                rel.span,
            ));
        }
        None => {
            return Err(LowerError::new(
                LowerErrorKind::UnsupportedFeature,
                "shortestPath needs a variable-length relationship (e.g. `-[*]-` or `-[*..15]-`)",
                rel.span,
            ));
        }
    }
    // 4. Both endpoints named, so the executor's back-reference path
    // identifies the targets. Their values come from a prior MATCH
    // clause in the query.
    if elem.head.binding.is_none() {
        return Err(LowerError::new(
            LowerErrorKind::UnsupportedFeature,
            "shortestPath source must reference a previously bound node \
             (e.g. `MATCH (a:Person ...) MATCH p = shortestPath((a)-[*..15]-(b))`)",
            elem.head.span,
        ));
    }
    if target.binding.is_none() {
        return Err(LowerError::new(
            LowerErrorKind::UnsupportedFeature,
            "shortestPath target must reference a previously bound node",
            target.span,
        ));
    }
    // 5. Both endpoints PREVIOUSLY bound, not merely named. An unbound
    //    endpoint used to be silently accepted; `First` mode then returned
    //    ONE arbitrary reachable node per seed instead of one row per
    //    (src, dst) pair — an openCypher divergence that read as data loss
    //    in the field (NDB-09). Erroring here makes the v0 contract loud.
    for ident in [
        elem.head.binding.as_ref().expect("checked above"),
        target.binding.as_ref().expect("checked above"),
    ] {
        if !ctx.bindings.contains(&ident.name) {
            return Err(LowerError::new(
                LowerErrorKind::UnsupportedFeature,
                format!(
                    "shortestPath endpoint `{}` must be bound by a previous MATCH in v0 \
                     (e.g. `MATCH (a:...), (b:...) MATCH p = shortestPath((a)-[*..15]-(b))`)",
                    ident.name
                ),
                ident.span,
            ));
        }
    }
    Ok(())
}

fn build_path_constructor(elem: &PatternElement, span: SourceSpan) -> Expression {
    let mut args: Vec<Expression> = Vec::with_capacity(1 + 2 * elem.chain.len());
    let head_name = elem.head.binding.as_ref().expect("validated").name.clone();
    args.push(var_expression(&head_name, span));
    for (rel, target) in &elem.chain {
        // The caller fills anonymous elements first (see
        // `fill_anonymous_path_bindings`), so the null literal below is
        // only a fallback; `__path` turns any NULL element into a NULL path.
        if let Some(b) = &rel.binding {
            args.push(var_expression(&b.name, span));
        } else {
            args.push(null_expression(span));
        }
        if let Some(b) = &target.binding {
            args.push(var_expression(&b.name, span));
        } else {
            args.push(null_expression(span));
        }
    }
    Expression {
        kind: ExpressionKind::FunctionCall {
            name: QualifiedName::single(ast::Identifier::new("__path", span)),
            args,
            distinct: false,
        },
        span,
    }
}

fn null_expression(span: SourceSpan) -> Expression {
    Expression {
        kind: ExpressionKind::Literal(crate::parser::Literal::Null),
        span,
    }
}

fn var_expression(name: &str, span: SourceSpan) -> Expression {
    Expression {
        kind: ExpressionKind::Variable(ast::Identifier::new(name, span)),
        span,
    }
}

fn lower_pattern_element(
    elem: &PatternElement,
    input: Option<LogicalPlan>,
    optional: bool,
    shortest: ShortestMode,
    ctx: &mut LowerCtx,
) -> Result<LogicalPlan, LowerError> {
    let mut plan = lower_node_pattern_head(&elem.head, input, optional, ctx)?;
    // Track the source binding for the next relationship explicitly. The
    // head alias is the source for the first hop; each subsequent target
    // becomes the source for the hop after it. This works even when the
    // accumulated plan top is a Project / TopN / Aggregate from a
    // preceding WITH clause — `previous_source` only sees the plan
    // shape and would otherwise reject those operators.
    let mut current_source = elem.head.binding.as_ref().map(|b| b.name.clone());
    for (rel, target) in &elem.chain {
        let (next_plan, bound_target) = lower_rel_node(
            plan,
            current_source.as_deref(),
            &elem.head,
            rel,
            target,
            optional,
            shortest,
            ctx,
        )?;
        plan = next_plan;
        // After this rel the target becomes the source for the next hop —
        // including when it is ANONYMOUS. `lower_rel_node` generates the
        // binding for `()`, so only it knows the name; keeping the previous
        // named binding here re-anchored the next hop on the wrong node and
        // silently returned the wrong rows (`(a)-[:X]->()-[:Y]->(b)` became
        // `(a)-[:Y]->(b)`). The old code assumed chains terminate at named
        // bindings, which is not true of a very ordinary pattern.
        current_source = Some(bound_target);
    }
    Ok(plan)
}

fn lower_node_pattern_head(
    head: &NodePattern,
    input: Option<LogicalPlan>,
    optional: bool,
    ctx: &mut LowerCtx,
) -> Result<LogicalPlan, LowerError> {
    // Back-reference path: if `(a)` re-uses an already bound `a`, no new
    // scan is emitted and a label is not required. Labels and inline
    // properties written on it still filter the bound node, the same way
    // they do on a back-referenced Expand target. `optional` is only set on
    // the per-hop OPTIONAL MATCH path, where `optional_per_hop` already
    // ruled out labels and properties on the head; any other OPTIONAL MATCH
    // is lowered here as a plain MATCH inside an Apply that pads NULLs.
    if let Some(binding) = &head.binding {
        if ctx.bindings.contains(&binding.name) {
            let alias = &binding.name;
            let mut plan = input.unwrap_or_else(|| LogicalPlan::Argument {
                bindings: vec![alias.clone()],
            });
            if optional {
                return Ok(plan);
            }
            match &head.properties {
                None => {}
                Some(PatternProperties::Literal(map)) => {
                    for (key, val) in map.entries.iter() {
                        plan = LogicalPlan::Filter {
                            input: Box::new(plan),
                            predicate: build_eq(alias, &key.name, val.clone(), head.span),
                        };
                    }
                }
                Some(PatternProperties::Parameter { span, .. }) => {
                    return Err(LowerError::new(
                        LowerErrorKind::UnsupportedFeature,
                        "$params spread in a MATCH pattern is not supported yet; list the keys explicitly in WHERE",
                        *span,
                    ));
                }
            }
            if head.label_disjunction && head.labels.len() > 1 {
                return Ok(wrap_label_filters(plan, alias, head, head.span));
            }
            let labels: Vec<String> = head.labels.iter().map(|l| l.name.clone()).collect();
            return Ok(wrap_extra_label_filters(plan, alias, &labels, head.span));
        }
    }
    let label = optional_primary_label(head);
    let extra_labels = pattern_extra_labels(head);
    let alias = head
        .binding
        .as_ref()
        .map(|b| b.name.clone())
        .unwrap_or_else(|| anonymous_alias(ctx));
    ctx.introduce(&alias, head.span)?;

    // Detect inline `{_id: $param}` filter and lower to NodeById.
    // The `id` key is reserved for user properties; only `_id` (the
    // explicit internal-NodeId sigil) triggers the fast point lookup.
    if let Some(PatternProperties::Parameter { span, .. }) = &head.properties {
        return Err(LowerError::new(
            LowerErrorKind::UnsupportedFeature,
            "$params spread in a MATCH pattern is not supported yet; list the keys explicitly in WHERE",
            *span,
        ));
    }
    if let Some(PatternProperties::Literal(map)) = &head.properties {
        if let Some(id_expr) = map
            .entries
            .iter()
            .find(|(k, _)| k.name == "_id")
            .map(|(_, v)| v.clone())
        {
            // NodeById requires a label (single-label CF lookup). Reject
            // typeless `MATCH ({_id: $x})` here — the user should write
            // `MATCH (n:Label {_id: $x})` to use the fast point lookup.
            let label = label.ok_or_else(|| {
                LowerError::new(
                    LowerErrorKind::UnsupportedFeature,
                    "_id-lookup requires an explicit label (e.g. `MATCH (n:Label {_id: $x})`)",
                    head.span,
                )
            })?;
            // Map must contain ONLY `_id` — any extra props become Filter.
            let extra_filters: Vec<_> = map
                .entries
                .iter()
                .filter(|(k, _)| k.name != "_id")
                .cloned()
                .collect();
            let inner_input = input.unwrap_or(LogicalPlan::Empty);
            let mut plan = LogicalPlan::NodeById {
                input: Box::new(inner_input),
                label: Some(label.to_string()),
                alias: alias.clone(),
                id: id_expr,
            };
            for (key, val) in extra_filters {
                let pred = build_eq(&alias, &key.name, val, head.span);
                plan = LogicalPlan::Filter {
                    input: Box::new(plan),
                    predicate: pred,
                };
            }
            let _ = optional; // OPTIONAL on NodeById not meaningful in v0.
            return Ok(wrap_extra_label_filters(
                plan,
                &alias,
                &extra_labels,
                head.span,
            ));
        }
        // Map without `_id`: build NodeScan, join with the carried-in
        // input (e.g. an UNWIND that introduces outer-row bindings the
        // map filter references) and then layer the per-prop Filters on
        // top of the joined plan. Doing the Filters BELOW the join would
        // hide the outer bindings (the right side of CrossProduct sees
        // only its own subtree), which is the root cause of B1.
        //
        // Filter pushdown is then free to re-sink predicates that don't
        // reference outer bindings — RFC-014 §"Predicate pushdown".
        let scan = LogicalPlan::NodeScan {
            label: label.map(str::to_string),
            alias: alias.clone(),
            predicates: vec![],
            projection: None,
        };
        let mut plan = combine(input, scan);
        for (key, val) in map.entries.iter() {
            let pred = build_eq(&alias, &key.name, val.clone(), head.span);
            plan = LogicalPlan::Filter {
                input: Box::new(plan),
                predicate: pred,
            };
        }
        return Ok(wrap_label_filters(plan, &alias, head, head.span));
    }

    let scan = LogicalPlan::NodeScan {
        label: label.map(str::to_string),
        alias: alias.clone(),
        predicates: vec![],
        projection: None,
    };
    Ok(wrap_label_filters(
        combine(input, scan),
        &alias,
        head,
        head.span,
    ))
}

#[allow(clippy::too_many_arguments)]
fn lower_rel_node(
    input: LogicalPlan,
    explicit_source: Option<&str>,
    _head: &NodePattern,
    rel: &RelationshipPattern,
    target: &NodePattern,
    optional: bool,
    shortest: ShortestMode,
    ctx: &mut LowerCtx,
) -> Result<(LogicalPlan, String), LowerError> {
    // Prefer the explicit source (passed by `lower_pattern_element`,
    // which tracks the chain head + each target as the next source).
    // Fall back to inspecting the plan shape only if the chain didn't
    // name a head.
    let source = match explicit_source {
        Some(name) if ctx.bindings.contains(name) => name.to_string(),
        _ => previous_source(&input)?,
    };
    let _ = ctx; // ctx no longer needed; reserved for label resolution.
                 // `[:A|:B|:C]` lowers to a non-empty Vec; `[]` (untyped) lowers to
                 // None. The executor unions the partner lists across listed types
                 // (RFC-024 §"Open questions" Q1).
                 // An alternation is a SET of types — RFC-024 defines the output as "one
                 // row per matching PATH, not one row per tuple", and a path is a sequence
                 // of actual edges. Both executors union one partner list per LISTED type,
                 // so a type written twice (`[:E|E]`) traversed the same edge twice and
                 // doubled every row. Deduplicate here, preserving first-seen order, so the
                 // flat and WCOJ paths both see a set.
    let edge_type: Option<Vec<String>> = match rel.types.as_slice() {
        [] => None,
        types => {
            let mut seen = std::collections::BTreeSet::new();
            Some(
                types
                    .iter()
                    .map(|t| t.name.clone())
                    .filter(|name| seen.insert(name.clone()))
                    .collect(),
            )
        }
    };
    // An inline property map on the relationship is a filter on it, so an
    // anonymous relationship gets an internal binding to filter on.
    let rel_filters: Vec<(ast::Identifier, Expression)> = match &rel.properties {
        Some(_) if !match_rel_properties_enabled() => Vec::new(),
        None => Vec::new(),
        Some(PatternProperties::Literal(map)) => map
            .entries
            .iter()
            .map(|(key, val)| (key.clone(), val.clone()))
            .collect(),
        Some(PatternProperties::Parameter { span, .. }) => {
            return Err(LowerError::new(
                LowerErrorKind::UnsupportedFeature,
                "$params spread in a MATCH pattern is not supported yet; list the keys explicitly in WHERE",
                *span,
            ));
        }
    };
    // `optional` is only set for a per-hop OPTIONAL expand, which
    // `optional_per_hop` never picks for a relationship with a map (an
    // OPTIONAL MATCH with one runs as an optional Apply over a plain MATCH);
    // the check stays as a guard.
    if !rel_filters.is_empty() && (rel.length.is_some() || optional) {
        return Err(LowerError::new(
            LowerErrorKind::UnsupportedFeature,
            "an inline property map on a variable-length relationship is not supported yet; filter it in WHERE",
            rel.span,
        ));
    }
    let rel_alias = match (&rel.binding, rel_filters.is_empty()) {
        (Some(b), _) => Some(b.name.clone()),
        (None, true) => None,
        (None, false) => Some(ctx.fresh_anon(rel.span).name),
    };
    if let Some(name) = &rel_alias {
        ctx.introduce(name, rel.span)?;
    }
    // Relationship uniqueness against the hops this clause bound earlier.
    let mut unique_rels = Vec::new();
    if let (Some(scope), ShortestMode::None) = (ctx.clause_rels.as_mut(), shortest) {
        let types = rel_type_names(rel);
        let pairs = scope
            .iter()
            .filter(|(_, other)| rel_types_overlap(other, &types))
            .count();
        charge_unique_pairs(pairs, rel.span)?;
        unique_rels = scope
            .iter()
            .filter(|(_, other)| rel_types_overlap(other, &types))
            .map(|(name, _)| name.clone())
            .collect();
        if let Some(name) = &rel_alias {
            scope.push((name.clone(), types));
        }
    }
    let target_alias = target
        .binding
        .as_ref()
        .map(|b| b.name.clone())
        .unwrap_or_else(|| anonymous_alias(ctx));
    let target_already_bound = ctx.bindings.contains(&target_alias);
    if !target_already_bound {
        ctx.introduce(&target_alias, target.span)?;
    } else {
        // Back-reference; reusing existing binding. Lowering still emits
        // an Expand but downstream the executor checks identity.
        ctx.introduce_or_reuse(&target_alias);
    }

    // The target's full label set is carried on the Expand and enforced
    // conjunctively inside the executor (the matched neighbour must carry every
    // listed label). Putting the check inside the Expand is what lets OPTIONAL
    // MATCH preserve a NULL row when a neighbour carries only some of the
    // labels — a post-expand filter would instead drop the row.
    if target.label_disjunction && optional {
        return Err(LowerError::new(
            LowerErrorKind::UnsupportedFeature,
            "a `|` label disjunction on the target of an OPTIONAL MATCH is not supported yet",
            target.span,
        ));
    }
    // A `|`-disjunction target carries OR semantics, which the Expand's
    // (conjunctive) target_labels cannot express — match any neighbour here and
    // apply the disjunction as a post-expand filter below.
    let target_labels = if target.label_disjunction {
        Vec::new()
    } else {
        target
            .labels
            .iter()
            .map(|l| l.name.clone())
            .collect::<Vec<_>>()
    };
    let mut plan = LogicalPlan::Expand {
        input: Box::new(input),
        source,
        edge_type,
        direction: rel.direction,
        rel_alias,
        target_alias: target_alias.clone(),
        target_labels,
        length: rel.length.clone(),
        optional,
        back_reference: target_already_bound,
        shortest,
        path_binding: None,
        unique_rels,
    };
    if let Some(name) = plan_rel_alias(&plan) {
        for (key, val) in &rel_filters {
            plan = LogicalPlan::Filter {
                input: Box::new(plan),
                predicate: build_eq(&name, &key.name, val.clone(), rel.span),
            };
        }
    }
    // Property checks on the target still ride as post-expand filters for the
    // non-OPTIONAL case (label checks are handled by the Expand above).
    if !optional {
        match &target.properties {
            None => {}
            Some(PatternProperties::Literal(map)) => {
                for (key, val) in map.entries.iter() {
                    let pred = build_eq(&target_alias, &key.name, val.clone(), target.span);
                    plan = LogicalPlan::Filter {
                        input: Box::new(plan),
                        predicate: pred,
                    };
                }
            }
            Some(PatternProperties::Parameter { span, .. }) => {
                return Err(LowerError::new(
                    LowerErrorKind::UnsupportedFeature,
                    "$params spread in a MATCH pattern is not supported yet; list the keys explicitly in WHERE",
                    *span,
                ));
            }
        }
        // `(a)-[:R]->(b:A|B)`: keep only neighbours carrying any listed label.
        if target.label_disjunction && target.labels.len() > 1 {
            plan = LogicalPlan::Filter {
                input: Box::new(plan),
                predicate: build_label_disjunction(&target_alias, &target.labels, target.span),
            };
        }
    }
    Ok((plan, target_alias))
}

fn plan_rel_alias(plan: &LogicalPlan) -> Option<String> {
    match plan {
        LogicalPlan::Expand { rel_alias, .. } => rel_alias.clone(),
        _ => None,
    }
}

fn rel_type_names(rel: &RelationshipPattern) -> Vec<String> {
    rel.types.iter().map(|t| t.name.clone()).collect()
}

/// Whether two relationship patterns can match the same relationship by
/// type. No types means any type.
fn rel_types_overlap(a: &[String], b: &[String]) -> bool {
    a.is_empty() || b.is_empty() || a.iter().any(|t| b.contains(t))
}

fn previous_source(plan: &LogicalPlan) -> Result<String, LowerError> {
    // The "source" of an Expand is the most recently introduced binding
    // that exists in scope. We compute it by inspecting the plan shape.
    match plan {
        LogicalPlan::NodeScan { alias, .. } | LogicalPlan::NodeById { alias, .. } => {
            Ok(alias.clone())
        }
        LogicalPlan::Expand { target_alias, .. } => Ok(target_alias.clone()),
        LogicalPlan::Filter { input, .. } | LogicalPlan::SemiApply { input, .. } => {
            previous_source(input)
        }
        LogicalPlan::Argument { bindings } if !bindings.is_empty() => {
            Ok(bindings.last().unwrap().clone())
        }
        LogicalPlan::CrossProduct { right, .. } => previous_source(right),
        _ => Err(LowerError::new(
            LowerErrorKind::InvalidPattern,
            "cannot identify source binding for relationship expansion",
            SourceSpan::point(0),
        )),
    }
}

/// The pattern's primary label (the first), used as the scan / CF hint.
/// `MATCH (n:A:B)` scans by `A`; the remaining labels become conjunctive
/// `__label_eq` filters (see [`wrap_extra_label_filters`]). `None` for an
/// unlabelled pattern.
fn optional_primary_label(node: &NodePattern) -> Option<&str> {
    // For `|`-disjunction the labels are an OR predicate, NOT a scan label —
    // using the first as the scan label would wrongly restrict to it.
    if node.label_disjunction {
        return None;
    }
    node.labels.first().map(|l| l.name.as_str())
}

/// Build `__label_eq(alias, A) OR __label_eq(alias, B) OR …` for a `(x:A|B)`
/// disjunction node.
fn build_label_disjunction(
    alias: &str,
    labels: &[ast::Identifier],
    span: SourceSpan,
) -> Expression {
    let mut acc: Option<Expression> = None;
    for l in labels {
        let call = build_label_eq(alias, &l.name, span);
        acc = Some(match acc {
            None => call,
            Some(prev) => Expression {
                kind: ExpressionKind::Binary {
                    op: BinaryOp::Or,
                    left: Box::new(prev),
                    right: Box::new(call),
                },
                span,
            },
        });
    }
    acc.expect("a label disjunction has at least one label")
}

/// Apply the node's label constraints on top of its scan: an OR filter for a
/// `|`-disjunction node, otherwise the conjunctive extra-label filters.
fn wrap_label_filters(
    plan: LogicalPlan,
    alias: &str,
    node: &NodePattern,
    span: SourceSpan,
) -> LogicalPlan {
    if node.label_disjunction && node.labels.len() > 1 {
        LogicalPlan::Filter {
            input: Box::new(plan),
            predicate: build_label_disjunction(alias, &node.labels, span),
        }
    } else {
        wrap_extra_label_filters(plan, alias, &pattern_extra_labels(node), span)
    }
}

/// Labels beyond the primary one. `MATCH (n:A:B)` yields `["B"]`; these are
/// required on top of the primary-label scan (conjunctive set semantics).
fn pattern_extra_labels(node: &NodePattern) -> Vec<String> {
    node.labels.iter().skip(1).map(|l| l.name.clone()).collect()
}

/// Wrap `plan` in a `__label_eq(alias, label)` Filter for each extra label so
/// a multi-label pattern only keeps nodes carrying ALL of them.
fn wrap_extra_label_filters(
    plan: LogicalPlan,
    alias: &str,
    extra_labels: &[String],
    span: SourceSpan,
) -> LogicalPlan {
    extra_labels
        .iter()
        .fold(plan, |acc, label| LogicalPlan::Filter {
            input: Box::new(acc),
            predicate: build_label_eq(alias, label, span),
        })
}

fn anonymous_alias(ctx: &mut LowerCtx) -> String {
    // Returns the first unused `__anon<N>` name without inserting it. The
    // caller is responsible for `ctx.introduce(&alias, span)?` immediately
    // afterwards, which makes the name visible for subsequent calls. The
    // search starts at `anon_floor` (every name below it is bound), so the
    // names are the same as a search from 0 would give.
    for i in ctx.anon_floor..usize::MAX {
        let candidate = format!("__anon{}", i);
        if !ctx.bindings.contains(&candidate) {
            ctx.anon_floor = i;
            return candidate;
        }
    }
    unreachable!("astronomical alias exhaustion")
}

// ─────────────────────────── RETURN / WITH ───────────────────────────

fn lower_return(
    r: &ReturnClause,
    input: LogicalPlan,
    ctx: &mut LowerCtx,
) -> Result<LogicalPlan, LowerError> {
    lower_projection(
        &r.items,
        r.distinct,
        &r.order_by,
        &r.skip,
        &r.limit,
        None,
        input,
        ctx,
        /*discard*/ true,
    )
}

fn lower_with(
    w: &WithClause,
    input: LogicalPlan,
    ctx: &mut LowerCtx,
) -> Result<LogicalPlan, LowerError> {
    lower_projection(
        &w.items,
        w.distinct,
        &w.order_by,
        &w.skip,
        &w.limit,
        w.where_.as_ref(),
        input,
        ctx,
        /*discard*/ true,
    )
}

#[allow(clippy::too_many_arguments)]
fn lower_projection(
    items: &[AstProjectionItem],
    distinct: bool,
    order_by: &[ast::OrderItem],
    skip: &Option<Expression>,
    limit: &Option<Expression>,
    where_: Option<&Expression>,
    input: LogicalPlan,
    ctx: &mut LowerCtx,
    discard_input_bindings: bool,
) -> Result<LogicalPlan, LowerError> {
    let items_owned = expand_star_items(items, ctx)?;
    let (items_owned, input) = hoist_pattern_comprehensions(items_owned, input, ctx)?;
    // 3.6 fcy: COUNT { } / COLLECT { } in the items (and ORDER BY keys).
    let (items_owned, order_owned, input) =
        subquery_expr::hoist_in_projection(items_owned, order_by, input, ctx)?;
    let order_by: &[ast::OrderItem] = &order_owned;
    let items: &[AstProjectionItem] = &items_owned;

    // Validate item expressions reference live bindings. The WHERE
    // attached to a WITH (`WITH ... AS countries WHERE size(countries)
    // = 2`) is validated AFTER the projection aliases land in scope —
    // see the post-`reset_to` check further down.
    for item in items {
        check_expression_bindings(&item.expression, ctx)?;
    }

    // Resolve aliases per item up-front so the order can reference either
    // the original expression or its alias.
    let aliases: Vec<String> = items
        .iter()
        .map(|i| {
            i.alias
                .as_ref()
                .map(|a| a.name.clone())
                .unwrap_or_else(|| canonical_alias(&i.expression))
        })
        .collect();

    // Hoist every aggregate call (including those nested inside scalar
    // functions like `head(collect(x))`) into a synthetic `__aggN`
    // alias. The rewritten item expression references the synthetic
    // alias by variable, and the Aggregate operator materialises it.
    let (extracted_aggs, items_rewritten) = extract_aggregates_in_items(items)?;
    let has_aggs = !extracted_aggs.is_empty();

    // After hoisting, an item is a *group key* iff its rewritten
    // expression contains no `__aggN` reference. Group keys carry their
    // alias onto the row produced by Aggregate.
    let group_keys: GroupKeys = if has_aggs {
        items_rewritten
            .iter()
            .zip(aliases.iter())
            .filter(|(item, _)| !contains_agg_variable(&item.expression))
            .map(|(item, alias)| (item.expression.clone(), alias.clone()))
            .collect()
    } else {
        Vec::new()
    };

    let mut plan = input;
    if has_aggs {
        plan = LogicalPlan::Aggregate {
            input: Box::new(plan),
            group_by: group_keys.clone(),
            aggregations: extracted_aggs.clone(),
        };
    }

    // ORDER BY substitution: when a key references an alias defined in
    // this projection, swap it for the rewritten item expression so
    // TopN can be evaluated on the row that exists *before* the final
    // Project (pre-Project for non-agg queries; post-Aggregate, pre-
    // Project for agg queries — in both cases the row carries the
    // rewritten expression's free variables, not the alias itself).
    let alias_map: BTreeMap<String, Expression> = items_rewritten
        .iter()
        .zip(aliases.iter())
        .map(|(item, alias)| (alias.clone(), item.expression.clone()))
        .collect();
    // `keep_as_var` lists aliases that already live on the row reaching
    // TopN, i.e. group keys of the Aggregate. Everything else gets
    // substituted back to its rewritten expression so TopN can evaluate
    // it against the pre-Project row.
    let keep_as_var: BTreeSet<String> = if has_aggs {
        items_rewritten
            .iter()
            .zip(aliases.iter())
            .filter(|(item, _)| !contains_agg_variable(&item.expression))
            .map(|(_, alias)| alias.clone())
            .collect()
    } else {
        BTreeSet::new()
    };

    // xCompat-3: once a projection aggregates (or dedupes before a SKIP /
    // LIMIT), ORDER BY sees only its columns. A key that names a projected
    // expression (`RETURN b.id, count(r) ORDER BY b.id`, also when the item
    // has an alias) reads that column, as in Cypher; it used to be
    // evaluated against the row that no longer binds `b`.
    let projected: Vec<(String, String)> = items
        .iter()
        .zip(aliases.iter())
        .map(|(item, alias)| (item.expression.to_string(), alias.clone()))
        .collect();
    let alias_names: BTreeSet<String> = aliases.iter().cloned().collect();
    let order_by_columns: Vec<ast::OrderItem> = order_by
        .iter()
        .map(|k| ast::OrderItem {
            expression: resolve_projected(&k.expression, &projected, &alias_names),
            ..k.clone()
        })
        .collect();
    let order_by_for_topn: &[ast::OrderItem] = if has_aggs {
        &order_by_columns
    } else {
        order_by
    };
    let order_keys: Vec<OrderKey> = order_by_for_topn
        .iter()
        .map(|k| OrderKey {
            expression: substitute_aliases(&k.expression, &alias_map, &keep_as_var),
            direction: k.direction,
        })
        .collect();
    let skip_rc = optional_row_count(skip)?.unwrap_or(RowCount::Const(0));
    let limit_rc = optional_row_count(limit)?.unwrap_or(RowCount::Const(u64::MAX));

    // Build the Project items. For group-key items under aggregation
    // the alias already lives on the row, so we project `Variable(alias)`.
    // For agg-containing items (e.g. `head(__agg0)`) we keep the
    // rewritten expression so it is evaluated on the post-aggregate row.
    // For non-agg queries we project the rewritten expression directly.
    let projection_items: Vec<ProjectionItem> = items_rewritten
        .iter()
        .zip(aliases.iter())
        .map(|(item, alias)| {
            let agg_inside = contains_agg_variable(&item.expression);
            if has_aggs && !agg_inside {
                ProjectionItem {
                    expression: Expression {
                        kind: ExpressionKind::Variable(ast::Identifier::new(
                            alias.clone(),
                            item.expression.span,
                        )),
                        span: item.expression.span,
                    },
                    alias: alias.clone(),
                }
            } else {
                ProjectionItem {
                    expression: item.expression.clone(),
                    alias: alias.clone(),
                }
            }
        })
        .collect();

    let has_limit_or_skip = skip_rc != RowCount::Const(0) || limit_rc != RowCount::Const(u64::MAX);
    let has_topn = !order_keys.is_empty() || has_limit_or_skip;

    if distinct && !has_aggs && has_limit_or_skip {
        // Cypher DISTINCT semantics: project → dedupe → order → skip/limit. The
        // dedup must run BEFORE skip/limit. Stacking TopN under Project (the
        // non-distinct layout below) truncates to `limit` rows and only THEN
        // dedupes, under-returning whenever the pre-dedup stream has duplicates
        // (`UNWIND [1,1,1,2,3] AS x RETURN DISTINCT x LIMIT 2` returned [1], not
        // [1,2]). So build Project{distinct} first and wrap it in TopN.
        //
        // Only when a SKIP/LIMIT is actually present: for a bare `ORDER BY`
        // (no skip/limit) dedupe and ordering commute, so the legacy layout
        // below is already correct AND still lets ORDER BY reference a
        // pre-projection variable (e.g. `RETURN DISTINCT n.title AS title
        // ORDER BY n.title`) — which this reordered layout cannot, since those
        // bindings are gone after the projection.
        plan = LogicalPlan::Project {
            input: Box::new(plan),
            items: projection_items,
            distinct,
            discard_input_bindings,
        };
        // After DISTINCT the pre-projection bindings are gone, so ORDER BY may
        // only reference the projected output columns — keep alias references
        // as variables on the deduped row rather than substituting them back to
        // their (now absent) free variables.
        let all_aliases: BTreeSet<String> = aliases.iter().cloned().collect();
        let order_keys_over_output: Vec<OrderKey> = order_by_columns
            .iter()
            .map(|k| OrderKey {
                expression: substitute_aliases(&k.expression, &alias_map, &all_aliases),
                direction: k.direction,
            })
            .collect();
        plan = LogicalPlan::TopN {
            input: Box::new(plan),
            keys: order_keys_over_output,
            skip: skip_rc,
            limit: limit_rc,
        };
    } else {
        if has_topn {
            plan = LogicalPlan::TopN {
                input: Box::new(plan),
                keys: order_keys,
                skip: skip_rc,
                limit: limit_rc,
            };
        }

        plan = LogicalPlan::Project {
            input: Box::new(plan),
            items: projection_items,
            distinct,
            discard_input_bindings,
        };
    }

    if discard_input_bindings {
        ctx.reset_to(aliases.iter().cloned());
    } else {
        for name in &aliases {
            ctx.introduce_or_reuse(name);
        }
    }

    if let Some(pred) = where_ {
        // Validate after the projection aliases are visible — IC03 et
        // al. reference WITH-introduced names from the trailing WHERE.
        check_expression_bindings(pred, ctx)?;
        // Route through attach_where so `EXISTS { … }` / `EXISTS(pattern)` terms
        // in a WITH/RETURN WHERE hoist to SemiApply (like a MATCH WHERE) instead
        // of reaching evaluate() as an un-hoisted Filter predicate.
        plan = attach_where(plan, pred, ctx)?;
    }

    Ok(plan)
}

/// xCompat-3: replaces every sub-expression of `expr` that is a projected
/// item's expression (`projected`: its canonical text, fully parenthesised,
/// and its alias) by that item's column. A bare variable that is itself a
/// column name is the column already and stays. The bodies of
/// comprehensions, quantifiers and `reduce` bind their own variable, so
/// only their list (evaluated in the projection's scope) is resolved.
fn resolve_projected(
    expr: &Expression,
    projected: &[(String, String)],
    aliases: &BTreeSet<String>,
) -> Expression {
    use ExpressionKind::*;
    let span = expr.span;
    if let Variable(id) = &expr.kind {
        if aliases.contains(&id.name) {
            return expr.clone();
        }
    }
    if !matches!(expr.kind, Literal(_) | Parameter(_)) {
        let text = expr.to_string();
        if let Some((_, alias)) = projected.iter().find(|(t, _)| *t == text) {
            return Expression {
                kind: Variable(ast::Identifier::new(alias.clone(), span)),
                span,
            };
        }
    }
    let r = |e: &Expression| resolve_projected(e, projected, aliases);
    let rb = |e: &Expression| Box::new(resolve_projected(e, projected, aliases));
    let new_kind = match &expr.kind {
        Property(p) => Property(Box::new(ast::PropertyAccess {
            target: r(&p.target),
            key: p.key.clone(),
            span: p.span,
        })),
        Index { target, index } => Index {
            target: rb(target),
            index: rb(index),
        },
        Unary { op, expr: inner } => Unary {
            op: *op,
            expr: rb(inner),
        },
        Binary { op, left, right } => Binary {
            op: *op,
            left: rb(left),
            right: rb(right),
        },
        In { item, list } => In {
            item: rb(item),
            list: rb(list),
        },
        StringTest {
            op,
            target,
            pattern,
        } => StringTest {
            op: *op,
            target: rb(target),
            pattern: rb(pattern),
        },
        IsNull {
            expr: inner,
            negated,
        } => IsNull {
            expr: rb(inner),
            negated: *negated,
        },
        FunctionCall {
            name,
            args,
            distinct,
        } => FunctionCall {
            name: name.clone(),
            args: args.iter().map(r).collect(),
            distinct: *distinct,
        },
        Case {
            scrutinee,
            branches,
            otherwise,
        } => Case {
            scrutinee: scrutinee.as_deref().map(rb),
            branches: branches
                .iter()
                .map(|b| ast::CaseBranch {
                    when: r(&b.when),
                    then: r(&b.then),
                    span: b.span,
                })
                .collect(),
            otherwise: otherwise.as_deref().map(rb),
        },
        List(items) => List(items.iter().map(r).collect()),
        _ => return expr.clone(),
    };
    Expression {
        kind: new_kind,
        span,
    }
}

/// Substitute references to projection aliases for the original (or
/// rewritten) item expression. `keep_as_var` lists alias names that
/// must be left as plain variables — typically because they are
/// already materialised on the row (e.g. group keys after Aggregate).
pub(crate) fn substitute_aliases(
    expr: &Expression,
    alias_map: &BTreeMap<String, Expression>,
    keep_as_var: &BTreeSet<String>,
) -> Expression {
    use ExpressionKind::*;
    let span = expr.span;
    let new_kind = match &expr.kind {
        Variable(id) => {
            if keep_as_var.contains(&id.name) {
                return expr.clone();
            }
            if let Some(orig) = alias_map.get(&id.name) {
                let mut cloned = orig.clone();
                cloned.span = span;
                return cloned;
            }
            return expr.clone();
        }
        Property(p) => Property(Box::new(ast::PropertyAccess {
            target: substitute_aliases(&p.target, alias_map, keep_as_var),
            key: p.key.clone(),
            span: p.span,
        })),
        Unary { op, expr: inner } => Unary {
            op: *op,
            expr: Box::new(substitute_aliases(inner, alias_map, keep_as_var)),
        },
        Binary { op, left, right } => Binary {
            op: *op,
            left: Box::new(substitute_aliases(left, alias_map, keep_as_var)),
            right: Box::new(substitute_aliases(right, alias_map, keep_as_var)),
        },
        IsNull {
            expr: inner,
            negated,
        } => IsNull {
            expr: Box::new(substitute_aliases(inner, alias_map, keep_as_var)),
            negated: *negated,
        },
        In { item, list } => In {
            item: Box::new(substitute_aliases(item, alias_map, keep_as_var)),
            list: Box::new(substitute_aliases(list, alias_map, keep_as_var)),
        },
        FunctionCall {
            name,
            args,
            distinct,
        } => FunctionCall {
            name: name.clone(),
            args: args
                .iter()
                .map(|a| substitute_aliases(a, alias_map, keep_as_var))
                .collect(),
            distinct: *distinct,
        },
        _ => return expr.clone(),
    };
    Expression {
        kind: new_kind,
        span,
    }
}

/// Walk projection items and hoist every aggregate function call into
/// a synthetic `__aggN` alias. Returns the list of (alias, AggregateExpr)
/// extractions plus the rewritten items whose aggregate sub-expressions
/// have been replaced by `Variable(__aggN)`.
fn extract_aggregates_in_items(
    items: &[AstProjectionItem],
) -> Result<(Aggregations, Vec<AstProjectionItem>), LowerError> {
    let mut aggs: Aggregations = Vec::new();
    let mut out = Vec::with_capacity(items.len());
    for item in items {
        let new_expr = walk_extract_agg(&item.expression, &mut aggs)?;
        out.push(AstProjectionItem {
            expression: new_expr,
            alias: item.alias.clone(),
            span: item.span,
        });
    }
    Ok((aggs, out))
}

fn walk_extract_agg(expr: &Expression, aggs: &mut Aggregations) -> Result<Expression, LowerError> {
    // If this node itself is an aggregate call, hoist it.
    if let Some(agg) = try_aggregate(expr)? {
        let alias = format!("__agg{}", aggs.len());
        let span = expr.span;
        aggs.push((alias.clone(), agg));
        return Ok(Expression {
            kind: ExpressionKind::Variable(ast::Identifier::new(alias, span)),
            span,
        });
    }
    // Otherwise recurse into children.
    use ExpressionKind::*;
    let span = expr.span;
    let new_kind = match &expr.kind {
        Property(p) => Property(Box::new(ast::PropertyAccess {
            target: walk_extract_agg(&p.target, aggs)?,
            key: p.key.clone(),
            span: p.span,
        })),
        Index { target, index } => Index {
            target: Box::new(walk_extract_agg(target, aggs)?),
            index: Box::new(walk_extract_agg(index, aggs)?),
        },
        Range { target, from, to } => Range {
            target: Box::new(walk_extract_agg(target, aggs)?),
            from: match from {
                Some(e) => Some(Box::new(walk_extract_agg(e, aggs)?)),
                None => None,
            },
            to: match to {
                Some(e) => Some(Box::new(walk_extract_agg(e, aggs)?)),
                None => None,
            },
        },
        Unary { op, expr: inner } => Unary {
            op: *op,
            expr: Box::new(walk_extract_agg(inner, aggs)?),
        },
        Binary { op, left, right } => Binary {
            op: *op,
            left: Box::new(walk_extract_agg(left, aggs)?),
            right: Box::new(walk_extract_agg(right, aggs)?),
        },
        In { item, list } => In {
            item: Box::new(walk_extract_agg(item, aggs)?),
            list: Box::new(walk_extract_agg(list, aggs)?),
        },
        StringTest {
            op,
            target,
            pattern,
        } => StringTest {
            op: *op,
            target: Box::new(walk_extract_agg(target, aggs)?),
            pattern: Box::new(walk_extract_agg(pattern, aggs)?),
        },
        IsNull {
            expr: inner,
            negated,
        } => IsNull {
            expr: Box::new(walk_extract_agg(inner, aggs)?),
            negated: *negated,
        },
        FunctionCall {
            name,
            args,
            distinct,
        } => FunctionCall {
            name: name.clone(),
            args: args
                .iter()
                .map(|a| walk_extract_agg(a, aggs))
                .collect::<Result<_, _>>()?,
            distinct: *distinct,
        },
        Case {
            scrutinee,
            branches,
            otherwise,
        } => Case {
            scrutinee: match scrutinee {
                Some(s) => Some(Box::new(walk_extract_agg(s, aggs)?)),
                None => None,
            },
            branches: branches
                .iter()
                .map(|b| {
                    Ok::<_, LowerError>(ast::CaseBranch {
                        when: walk_extract_agg(&b.when, aggs)?,
                        then: walk_extract_agg(&b.then, aggs)?,
                        span: b.span,
                    })
                })
                .collect::<Result<_, _>>()?,
            otherwise: match otherwise {
                Some(e) => Some(Box::new(walk_extract_agg(e, aggs)?)),
                None => None,
            },
        },
        List(items) => List(
            items
                .iter()
                .map(|it| walk_extract_agg(it, aggs))
                .collect::<Result<_, _>>()?,
        ),
        Map(m) => Map(ast::MapLiteral {
            entries: m
                .entries
                .iter()
                .map(|(k, v)| Ok::<_, LowerError>((k.clone(), walk_extract_agg(v, aggs)?)))
                .collect::<Result<_, _>>()?,
            ..m.clone()
        }),
        // The list of a comprehension, quantifier or reduce is evaluated in
        // the projection's scope, so an aggregate there (`[x IN collect(v)
        // WHERE x > 0]`) is the projection's own; the bodies bind their own
        // variable and are left alone.
        ListComprehension(lc) => ListComprehension(Box::new(ast::ListComprehension {
            list: walk_extract_agg(&lc.list, aggs)?,
            ..(**lc).clone()
        })),
        Quantifier(q) => Quantifier(Box::new(ast::Quantifier {
            list: walk_extract_agg(&q.list, aggs)?,
            ..(**q).clone()
        })),
        Reduce(r) => Reduce(Box::new(ast::Reduce {
            init: walk_extract_agg(&r.init, aggs)?,
            list: walk_extract_agg(&r.list, aggs)?,
            ..(**r).clone()
        })),
        _ => return Ok(expr.clone()),
    };
    Ok(Expression {
        kind: new_kind,
        span,
    })
}

fn contains_agg_variable(expr: &Expression) -> bool {
    match &expr.kind {
        ExpressionKind::Variable(id) => id.name.starts_with("__agg"),
        ExpressionKind::Property(p) => contains_agg_variable(&p.target),
        ExpressionKind::Index { target, index } => {
            contains_agg_variable(target) || contains_agg_variable(index)
        }
        ExpressionKind::Range { target, from, to } => {
            contains_agg_variable(target)
                || from.as_ref().is_some_and(|e| contains_agg_variable(e))
                || to.as_ref().is_some_and(|e| contains_agg_variable(e))
        }
        ExpressionKind::Unary { expr, .. } => contains_agg_variable(expr),
        ExpressionKind::Binary { left, right, .. } => {
            contains_agg_variable(left) || contains_agg_variable(right)
        }
        ExpressionKind::In { item, list } => {
            contains_agg_variable(item) || contains_agg_variable(list)
        }
        ExpressionKind::StringTest {
            target, pattern, ..
        } => contains_agg_variable(target) || contains_agg_variable(pattern),
        ExpressionKind::IsNull { expr, .. } => contains_agg_variable(expr),
        ExpressionKind::FunctionCall { args, .. } => args.iter().any(contains_agg_variable),
        ExpressionKind::Case {
            scrutinee,
            branches,
            otherwise,
        } => {
            scrutinee.as_ref().is_some_and(|e| contains_agg_variable(e))
                || branches
                    .iter()
                    .any(|b| contains_agg_variable(&b.when) || contains_agg_variable(&b.then))
                || otherwise.as_ref().is_some_and(|e| contains_agg_variable(e))
        }
        ExpressionKind::List(items) => items.iter().any(contains_agg_variable),
        ExpressionKind::Map(m) => m.entries.iter().any(|(_, v)| contains_agg_variable(v)),
        ExpressionKind::ListComprehension(lc) => contains_agg_variable(&lc.list),
        ExpressionKind::Quantifier(q) => contains_agg_variable(&q.list),
        ExpressionKind::Reduce(r) => {
            contains_agg_variable(&r.init) || contains_agg_variable(&r.list)
        }
        _ => false,
    }
}

fn canonical_alias(expr: &Expression) -> String {
    // A bare variable keeps its name even when written in backticks, so
    // `RETURN \`order\`` yields a column called `order`.
    if let ExpressionKind::Variable(id) = &expr.kind {
        return id.name.clone();
    }
    // Strip the canonical Display form down to a single line and use as
    // alias for anonymous projections.
    expr.to_string()
}

/// Expand any `*` projection item into one item per visible, named
/// binding in the current scope. Anonymous bindings (`__anon*`,
/// introduced by patterns without an explicit variable) are skipped —
/// they are not user-addressable. Non-`*` items are preserved verbatim.
///
/// RFC-004 §Open question Q1 — `RETURN *` resolution for v0.
fn expand_star_items(
    items: &[AstProjectionItem],
    ctx: &LowerCtx,
) -> Result<Vec<AstProjectionItem>, LowerError> {
    if !items
        .iter()
        .any(|i| matches!(i.expression.kind, ExpressionKind::Star))
    {
        return Ok(items.to_vec());
    }
    let mut out = Vec::with_capacity(items.len());
    for item in items {
        if matches!(item.expression.kind, ExpressionKind::Star) {
            if item.alias.is_some() {
                return Err(LowerError::new(
                    LowerErrorKind::InvalidPattern,
                    "`*` projection cannot carry an alias",
                    item.expression.span,
                ));
            }
            let span = item.expression.span;
            let visible: Vec<&String> = ctx
                .bindings
                .iter()
                .filter(|b| !b.starts_with("__anon"))
                .collect();
            if visible.is_empty() {
                return Err(LowerError::new(
                    LowerErrorKind::InvalidPattern,
                    "`*` projection requires at least one named binding in scope",
                    span,
                ));
            }
            for name in visible {
                let id = ast::Identifier::new(name.clone(), span);
                out.push(AstProjectionItem {
                    expression: Expression {
                        kind: ExpressionKind::Variable(id.clone()),
                        span,
                    },
                    alias: Some(id),
                    span,
                });
            }
        } else {
            out.push(item.clone());
        }
    }
    Ok(out)
}

fn optional_row_count(expr: &Option<Expression>) -> Result<Option<RowCount>, LowerError> {
    match expr {
        None => Ok(None),
        Some(e) => match &e.kind {
            ExpressionKind::Literal(Literal::Integer(n)) if *n >= 0 => {
                Ok(Some(RowCount::Const(*n as u64)))
            }
            ExpressionKind::Literal(Literal::Integer(_)) => Err(LowerError::new(
                LowerErrorKind::InvalidPattern,
                "SKIP / LIMIT must be a non-negative integer literal or a $parameter",
                e.span,
            )),
            // A `$param` is carried into the plan by name and resolved at
            // execution time, so the cached plan is reused across params.
            ExpressionKind::Parameter(name) => Ok(Some(RowCount::Param(name.clone()))),
            _ => Err(LowerError::new(
                LowerErrorKind::InvalidPattern,
                "SKIP / LIMIT must be a non-negative integer literal or a $parameter",
                e.span,
            )),
        },
    }
}

type GroupKeys = Vec<(Expression, String)>;
type Aggregations = Vec<(String, AggregateExpr)>;

fn try_aggregate(expr: &Expression) -> Result<Option<AggregateExpr>, LowerError> {
    let (name, args, distinct) = match &expr.kind {
        ExpressionKind::FunctionCall {
            name,
            args,
            distinct,
        } => (name, args.clone(), *distinct),
        _ => return Ok(None),
    };
    let canonical = name.joined().to_ascii_lowercase();
    match canonical.as_str() {
        "count" => match args.as_slice() {
            [] => Ok(Some(AggregateExpr::Count {
                arg: None,
                distinct,
            })),
            [single] if matches!(single.kind, ExpressionKind::Star) => {
                Ok(Some(AggregateExpr::Count {
                    arg: None,
                    distinct,
                }))
            }
            [single] => Ok(Some(AggregateExpr::Count {
                arg: Some(single.clone()),
                distinct,
            })),
            _ => Err(LowerError::new(
                LowerErrorKind::InvalidPattern,
                "count takes 0 or 1 argument",
                expr.span,
            )),
        },
        "sum" => single_arg(name, &args, expr.span).map(|arg| {
            Some(AggregateExpr::Sum {
                arg: arg.clone(),
                distinct,
            })
        }),
        "avg" => single_arg(name, &args, expr.span).map(|arg| {
            Some(AggregateExpr::Avg {
                arg: arg.clone(),
                distinct,
            })
        }),
        "min" => single_arg(name, &args, expr.span)
            .map(|arg| Some(AggregateExpr::Min { arg: arg.clone() })),
        "max" => single_arg(name, &args, expr.span)
            .map(|arg| Some(AggregateExpr::Max { arg: arg.clone() })),
        "collect" => single_arg(name, &args, expr.span).map(|arg| {
            Some(AggregateExpr::Collect {
                arg: arg.clone(),
                distinct,
            })
        }),
        "stdev" => single_arg(name, &args, expr.span).map(|arg| {
            Some(AggregateExpr::Stdev {
                arg: arg.clone(),
                distinct,
                population: false,
            })
        }),
        "stdevp" => single_arg(name, &args, expr.span).map(|arg| {
            Some(AggregateExpr::Stdev {
                arg: arg.clone(),
                distinct,
                population: true,
            })
        }),
        "percentilecont" => two_arg(name, &args, expr.span).map(|(arg, p)| {
            Some(AggregateExpr::Percentile {
                arg: arg.clone(),
                percentile: p.clone(),
                continuous: true,
            })
        }),
        "percentiledisc" => two_arg(name, &args, expr.span).map(|(arg, p)| {
            Some(AggregateExpr::Percentile {
                arg: arg.clone(),
                percentile: p.clone(),
                continuous: false,
            })
        }),
        _ => Ok(None),
    }
}

fn single_arg<'a>(
    name: &QualifiedName,
    args: &'a [Expression],
    span: SourceSpan,
) -> Result<&'a Expression, LowerError> {
    match args {
        [single] => Ok(single),
        _ => Err(LowerError::new(
            LowerErrorKind::InvalidPattern,
            format!("{} takes exactly 1 argument", name.joined()),
            span,
        )),
    }
}

fn two_arg<'a>(
    name: &QualifiedName,
    args: &'a [Expression],
    span: SourceSpan,
) -> Result<(&'a Expression, &'a Expression), LowerError> {
    match args {
        [first, second] => Ok((first, second)),
        _ => Err(LowerError::new(
            LowerErrorKind::InvalidPattern,
            format!("{} takes exactly 2 arguments", name.joined()),
            span,
        )),
    }
}

// ─────────────────────────── UNWIND ──────────────────────────────────

/// Lower a `FOREACH (x IN list | body)`. The body's leaf is an `Argument`
/// carrying the outer bindings plus the loop variable; the executor seeds it
/// with each per-element row. The loop variable is scoped to the body only.
fn lower_foreach(
    fe: &ForeachClause,
    input: LogicalPlan,
    ctx: &mut LowerCtx,
) -> Result<LogicalPlan, LowerError> {
    // The list is evaluated in the outer scope.
    check_expression_bindings(&fe.list, ctx)?;

    let mut body_bindings: Vec<String> = ctx.bindings.iter().cloned().collect();
    body_bindings.push(fe.variable.name.clone());

    // Introduce the loop variable for the body's binding checks, remembering
    // whether it was newly added so we can scope it back out afterwards.
    let newly_introduced = ctx.bindings.insert(fe.variable.name.clone());

    let mut body: LogicalPlan = LogicalPlan::Argument {
        bindings: body_bindings,
    };
    for clause in &fe.body {
        body = lower_update_clause(clause, body, ctx)?;
    }

    if newly_introduced {
        ctx.bindings.remove(&fe.variable.name);
        ctx.anon_floor = 0;
    }

    Ok(LogicalPlan::Foreach {
        input: Box::new(input),
        variable: fe.variable.name.clone(),
        list: fe.list.clone(),
        body: Box::new(body),
    })
}

/// Lower one clause inside a FOREACH body. Only updating clauses are allowed.
fn lower_update_clause(
    clause: &Clause,
    base: LogicalPlan,
    ctx: &mut LowerCtx,
) -> Result<LogicalPlan, LowerError> {
    match clause {
        Clause::Create(c) => lower_create(c, base, ctx),
        Clause::Merge(m) => lower_merge(m, base, ctx),
        Clause::Set(s) => lower_set(s, base, ctx),
        Clause::Remove(r) => lower_remove(r, base, ctx),
        Clause::Delete(d) => lower_delete(d, base, ctx),
        Clause::Foreach(fe) => lower_foreach(fe, base, ctx),
        other => Err(LowerError::new(
            LowerErrorKind::UnsupportedFeature,
            "FOREACH body may only contain CREATE, SET, MERGE, REMOVE, DELETE, or a nested FOREACH",
            other.span(),
        )),
    }
}

fn lower_unwind(
    u: &UnwindClause,
    input: LogicalPlan,
    ctx: &mut LowerCtx,
) -> Result<LogicalPlan, LowerError> {
    check_expression_bindings(&u.list, ctx)?;
    ctx.introduce(&u.alias.name, u.alias.span)?;
    Ok(LogicalPlan::Unwind {
        input: Box::new(input),
        list: u.list.clone(),
        alias: u.alias.name.clone(),
    })
}

// ─────────────────────────── CREATE / MERGE ──────────────────────────

fn lower_create(
    c: &ast::CreateClause,
    input: LogicalPlan,
    ctx: &mut LowerCtx,
) -> Result<LogicalPlan, LowerError> {
    let mut elements = Vec::new();
    for part in &c.patterns {
        if part.binding.is_some() {
            return Err(LowerError::new(
                LowerErrorKind::UnsupportedFeature,
                "path bindings inside CREATE are not yet supported",
                part.span,
            ));
        }
        lower_create_pattern_element(&part.element, &mut elements, ctx)?;
    }
    Ok(LogicalPlan::Create {
        input: Box::new(input),
        elements,
    })
}

fn lower_create_pattern_element(
    elem: &PatternElement,
    out: &mut Vec<CreateElement>,
    ctx: &mut LowerCtx,
) -> Result<(), LowerError> {
    let head_alias = lower_create_node(&elem.head, out, ctx)?;
    let mut source = head_alias;
    for (rel, target) in &elem.chain {
        let target_alias = lower_create_node(target, out, ctx)?;
        let alias = match &rel.binding {
            Some(b) => {
                ctx.introduce(&b.name, b.span)?;
                Some(b.name.clone())
            }
            None => None,
        };
        let edge_type = match rel.types.as_slice() {
            [single] => single.name.clone(),
            _ => {
                return Err(LowerError::new(
                    LowerErrorKind::InvalidPattern,
                    "CREATE relationship must have exactly one type",
                    rel.span,
                ));
            }
        };
        if matches!(rel.direction, ast::RelationshipDirection::Both) {
            return Err(LowerError::new(
                LowerErrorKind::InvalidPattern,
                "CREATE relationship must be directed (use `->` or `<-`)",
                rel.span,
            ));
        }
        if rel.length.is_some() {
            return Err(LowerError::new(
                LowerErrorKind::InvalidPattern,
                "CREATE does not accept variable-length patterns",
                rel.span,
            ));
        }
        let (properties, properties_spread) = lower_pattern_properties(&rel.properties);
        out.push(CreateElement::Rel {
            alias,
            edge_type,
            source_alias: source.clone(),
            target_alias: target_alias.clone(),
            direction: rel.direction,
            properties,
            properties_spread,
        });
        source = target_alias;
    }
    Ok(())
}

/// Convert the parser's optional [`PatternProperties`] into the
/// `(properties, properties_spread)` pair that `CreateElement` stores.
/// A literal map fans out into key/value entries; a `$param` reference
/// becomes the spread expression and entries stay empty. Used by both
/// node and relationship CREATE paths so the executor sees one shape.
fn lower_pattern_properties(
    props: &Option<ast::PatternProperties>,
) -> (Vec<(String, ast::Expression)>, Option<ast::Expression>) {
    match props {
        None => (Vec::new(), None),
        Some(ast::PatternProperties::Literal(map)) => (
            map.entries
                .iter()
                .map(|(k, v)| (k.name.clone(), v.clone()))
                .collect(),
            None,
        ),
        Some(ast::PatternProperties::Parameter { name, span }) => (
            Vec::new(),
            Some(ast::Expression {
                kind: ast::ExpressionKind::Parameter(name.clone()),
                span: *span,
            }),
        ),
    }
}

fn lower_create_node(
    node: &NodePattern,
    out: &mut Vec<CreateElement>,
    ctx: &mut LowerCtx,
) -> Result<String, LowerError> {
    // Back-reference: reuse an already-bound alias instead of producing a new node.
    if let Some(binding) = &node.binding {
        if ctx.bindings.contains(&binding.name) {
            return Ok(binding.name.clone());
        }
    }
    let alias = match &node.binding {
        Some(b) => {
            ctx.introduce(&b.name, b.span)?;
            b.name.clone()
        }
        None => {
            let candidate = anonymous_alias(ctx);
            ctx.introduce(&candidate, node.span)?;
            candidate
        }
    };
    let labels: Vec<String> = match node.labels.as_slice() {
        [] => {
            return Err(LowerError::new(
                LowerErrorKind::InvalidPattern,
                "CREATE node must carry at least one label",
                node.span,
            ));
        }
        ls => ls.iter().map(|l| l.name.clone()).collect(),
    };
    let (properties, properties_spread) = lower_pattern_properties(&node.properties);
    out.push(CreateElement::Node {
        alias: alias.clone(),
        labels,
        properties,
        properties_spread,
    });
    Ok(alias)
}

fn lower_merge(
    m: &ast::MergeClause,
    input: LogicalPlan,
    ctx: &mut LowerCtx,
) -> Result<LogicalPlan, LowerError> {
    if m.pattern.binding.is_some() {
        return Err(LowerError::new(
            LowerErrorKind::UnsupportedFeature,
            "path bindings inside MERGE are not yet supported",
            m.pattern.span,
        ));
    }
    let mut elements = Vec::new();
    lower_create_pattern_element(&m.pattern.element, &mut elements, ctx)?;
    let mut on_match_sets = Vec::new();
    let mut on_create_sets = Vec::new();
    for action in &m.actions {
        for item in &action.sets {
            let op = lower_set_item(item, ctx)?;
            match action.on {
                ast::MergeTrigger::Match => on_match_sets.push(op),
                ast::MergeTrigger::Create => on_create_sets.push(op),
            }
        }
    }
    Ok(LogicalPlan::Merge {
        input: Box::new(input),
        pattern: elements,
        on_match_sets,
        on_create_sets,
    })
}

// ─────────────────────────── SET / REMOVE / DELETE ────────────────────

fn lower_set(
    s: &ast::SetClause,
    input: LogicalPlan,
    ctx: &mut LowerCtx,
) -> Result<LogicalPlan, LowerError> {
    let mut items = Vec::with_capacity(s.items.len());
    for item in &s.items {
        items.push(lower_set_item(item, ctx)?);
    }
    Ok(LogicalPlan::Set {
        input: Box::new(input),
        items,
    })
}

fn lower_set_item(item: &ast::SetItem, ctx: &LowerCtx) -> Result<SetOp, LowerError> {
    match item {
        ast::SetItem::Property { target, value, .. } => {
            let alias = property_root_alias(target)?;
            ctx.ensure(&alias, target.target.span)?;
            check_expression_bindings(value, ctx)?;
            Ok(SetOp::Property {
                target_alias: alias,
                key: target.key.name.clone(),
                value: value.clone(),
            })
        }
        ast::SetItem::Replace { target, value, .. } => {
            ctx.ensure(&target.name, target.span)?;
            check_expression_bindings(value, ctx)?;
            Ok(SetOp::Replace {
                target_alias: target.name.clone(),
                value: value.clone(),
            })
        }
        ast::SetItem::Merge { target, value, .. } => {
            ctx.ensure(&target.name, target.span)?;
            check_expression_bindings(value, ctx)?;
            Ok(SetOp::Merge {
                target_alias: target.name.clone(),
                value: value.clone(),
            })
        }
        ast::SetItem::Labels { target, labels, .. } => {
            ctx.ensure(&target.name, target.span)?;
            Ok(SetOp::Labels {
                target_alias: target.name.clone(),
                labels: labels.iter().map(|l| l.name.clone()).collect(),
            })
        }
    }
}

fn property_root_alias(access: &ast::PropertyAccess) -> Result<String, LowerError> {
    match &access.target.kind {
        ExpressionKind::Variable(id) => Ok(id.name.clone()),
        _ => Err(LowerError::new(
            LowerErrorKind::UnsupportedFeature,
            "SET target must be a direct binding property (e.g. `a.prop = ...`)",
            access.span,
        )),
    }
}

fn lower_remove(
    r: &ast::RemoveClause,
    input: LogicalPlan,
    ctx: &mut LowerCtx,
) -> Result<LogicalPlan, LowerError> {
    let mut items = Vec::with_capacity(r.items.len());
    for item in &r.items {
        items.push(match item {
            ast::RemoveItem::Property(access) => {
                let alias = property_root_alias(access)?;
                ctx.ensure(&alias, access.target.span)?;
                RemoveOp::Property {
                    target_alias: alias,
                    key: access.key.name.clone(),
                }
            }
            ast::RemoveItem::Labels { target, labels, .. } => {
                ctx.ensure(&target.name, target.span)?;
                RemoveOp::Labels {
                    target_alias: target.name.clone(),
                    labels: labels.iter().map(|l| l.name.clone()).collect(),
                }
            }
        });
    }
    Ok(LogicalPlan::Remove {
        input: Box::new(input),
        items,
    })
}

fn lower_delete(
    d: &ast::DeleteClause,
    input: LogicalPlan,
    ctx: &mut LowerCtx,
) -> Result<LogicalPlan, LowerError> {
    for target in &d.targets {
        check_expression_bindings(target, ctx)?;
    }
    Ok(LogicalPlan::Delete {
        input: Box::new(input),
        targets: d.targets.clone(),
        detach: d.detach,
    })
}

// ─────────────────────────── helpers ─────────────────────────────────

fn check_expression_bindings(expr: &Expression, ctx: &LowerCtx) -> Result<(), LowerError> {
    match &expr.kind {
        ExpressionKind::Variable(id) => ctx.ensure(&id.name, id.span),
        ExpressionKind::Property(p) => check_expression_bindings(&p.target, ctx),
        ExpressionKind::Parameter(_) | ExpressionKind::Literal(_) | ExpressionKind::Star => Ok(()),
        ExpressionKind::Index { target, index } => {
            check_expression_bindings(target, ctx)?;
            check_expression_bindings(index, ctx)
        }
        ExpressionKind::Range { target, from, to } => {
            check_expression_bindings(target, ctx)?;
            if let Some(e) = from {
                check_expression_bindings(e, ctx)?;
            }
            if let Some(e) = to {
                check_expression_bindings(e, ctx)?;
            }
            Ok(())
        }
        ExpressionKind::Unary { expr, .. } => check_expression_bindings(expr, ctx),
        ExpressionKind::Binary { left, right, .. } => {
            check_expression_bindings(left, ctx)?;
            check_expression_bindings(right, ctx)
        }
        ExpressionKind::In { item, list } => {
            check_expression_bindings(item, ctx)?;
            check_expression_bindings(list, ctx)
        }
        ExpressionKind::StringTest {
            target, pattern, ..
        } => {
            check_expression_bindings(target, ctx)?;
            check_expression_bindings(pattern, ctx)
        }
        ExpressionKind::IsNull { expr, .. } => check_expression_bindings(expr, ctx),
        ExpressionKind::FunctionCall { args, .. } => {
            for a in args {
                check_expression_bindings(a, ctx)?;
            }
            Ok(())
        }
        ExpressionKind::Case {
            scrutinee,
            branches,
            otherwise,
        } => {
            if let Some(s) = scrutinee {
                check_expression_bindings(s, ctx)?;
            }
            for b in branches {
                check_expression_bindings(&b.when, ctx)?;
                check_expression_bindings(&b.then, ctx)?;
            }
            if let Some(e) = otherwise {
                check_expression_bindings(e, ctx)?;
            }
            Ok(())
        }
        ExpressionKind::Exists(_) | ExpressionKind::ExistsSubquery(_) => {
            // Pattern predicates are validated semantically (they
            // need their own scope visit). For now we accept them blind.
            Ok(())
        }
        // Validated when its body is lowered (3.6 fcy).
        ExpressionKind::Subquery(_) => Ok(()),
        ExpressionKind::List(items) => {
            for it in items {
                check_expression_bindings(it, ctx)?;
            }
            Ok(())
        }
        ExpressionKind::Map(m) => {
            for (_, v) in &m.entries {
                check_expression_bindings(v, ctx)?;
            }
            Ok(())
        }
        ExpressionKind::ListComprehension(lc) => {
            check_expression_bindings(&lc.list, ctx)?;
            // The bound variable is local — we don't add it to ctx because
            // the caller's scope shouldn't see it.
            Ok(())
        }
        ExpressionKind::Quantifier(q) => {
            // Only the list is checked against the outer scope; the predicate
            // references the quantifier's local variable, not yet in ctx.
            check_expression_bindings(&q.list, ctx)
        }
        ExpressionKind::Reduce(r) => {
            // init and list run in the outer scope; the body references the
            // local accumulator/variable, not yet in ctx.
            check_expression_bindings(&r.init, ctx)?;
            check_expression_bindings(&r.list, ctx)
        }
        ExpressionKind::PatternComprehension(_) => Ok(()),
    }
}

fn build_eq(alias: &str, key: &str, value: Expression, span: SourceSpan) -> Expression {
    let target = Expression {
        kind: ExpressionKind::Variable(ast::Identifier::new(alias, span)),
        span,
    };
    let property = Expression {
        kind: ExpressionKind::Property(Box::new(ast::PropertyAccess {
            target,
            key: ast::Identifier::new(key, span),
            span,
        })),
        span,
    };
    Expression {
        kind: ExpressionKind::Binary {
            op: ast::BinaryOp::Eq,
            left: Box::new(property),
            right: Box::new(value),
        },
        span,
    }
}

pub(crate) fn build_label_eq(alias: &str, label: &str, span: SourceSpan) -> Expression {
    // `labels(alias) STARTS WITH label`? No — semantics want label
    // membership. We encode as a pseudo-call `__label_eq(alias, "Label")`
    // and let the executor short-circuit. Future RFC may add an explicit
    // `labels(x)` runtime function.
    let target = Expression {
        kind: ExpressionKind::Variable(ast::Identifier::new(alias, span)),
        span,
    };
    let lit = Expression {
        kind: ExpressionKind::Literal(Literal::String(label.to_string())),
        span,
    };
    Expression {
        kind: ExpressionKind::FunctionCall {
            name: QualifiedName::single(ast::Identifier::new("__label_eq", span)),
            args: vec![target, lit],
            distinct: false,
        },
        span,
    }
}

fn combine(prev: Option<LogicalPlan>, current: LogicalPlan) -> LogicalPlan {
    match prev {
        None => current,
        Some(prev_plan) => match (prev_plan, current) {
            (LogicalPlan::Empty, c) => c,
            (p, LogicalPlan::Empty) => p,
            (p, c) => LogicalPlan::CrossProduct {
                left: Box::new(p),
                right: Box::new(c),
            },
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::parser::parse;

    fn lp(src: &str) -> LogicalPlan {
        let q = parse(src).expect("parse");
        lower(&q).expect("lower")
    }

    fn result_input(plan: &LogicalPlan) -> &LogicalPlan {
        match plan {
            LogicalPlan::DiscardResult { input } => input,
            other => other,
        }
    }

    fn err(src: &str) -> LowerErrorKind {
        let q = parse(src).expect("parse");
        lower(&q).expect_err("expected error").kind
    }

    #[test]
    fn match_return_lowers_to_project_over_nodescan() {
        let p = lp("MATCH (a:Person) RETURN a");
        match p {
            LogicalPlan::Project { input, items, .. } => {
                assert_eq!(items.len(), 1);
                assert_eq!(items[0].alias, "a");
                assert!(matches!(*input, LogicalPlan::NodeScan { .. }));
            }
            other => panic!("expected Project, got {:?}", other),
        }
    }

    #[test]
    fn write_without_return_lowers_to_explicit_result_sink() {
        let p = lp("UNWIND $rows AS row \
             MATCH (a:Articulo {key: row.key}) \
             SET a.embedding = row.embedding, a.titulo = row.titulo");
        match p {
            LogicalPlan::DiscardResult { input } => {
                assert!(
                    matches!(*input, LogicalPlan::Set { .. }),
                    "expected terminal SET under DiscardResult, got {input:?}"
                );
            }
            other => panic!("expected DiscardResult, got {other:?}"),
        }
    }

    #[test]
    fn return_query_does_not_get_a_result_sink() {
        let p = lp("UNWIND $rows AS row \
             MATCH (a:Articulo {key: row.key}) \
             SET a.embedding = row.embedding \
             RETURN a.key AS key");
        assert!(
            matches!(p, LogicalPlan::Project { .. }),
            "RETURN must stay the result-producing boundary, got {p:?}"
        );
        assert!(
            !p.children()
                .iter()
                .any(|child| matches!(child, LogicalPlan::DiscardResult { .. })),
            "RETURN plan must not contain a top-level result sink: {p:?}"
        );
    }

    #[test]
    fn write_only_call_body_keeps_unit_subquery_cardinality() {
        let p = lp("CALL { CREATE (:Audit {key: 'x'}) } RETURN 1 AS ok");

        // A DiscardResult on the outer row path would end the statement's
        // rows at the body (RETURN answering nothing). The unit body's own
        // DiscardResult is allowed only as the root of an `Apply` subplan,
        // where it answers the outer row once whatever the body yields.
        fn discard_off_an_apply_subplan(plan: &LogicalPlan) -> bool {
            match plan {
                LogicalPlan::DiscardResult { .. } => true,
                LogicalPlan::Apply { input, subplan, .. } => {
                    discard_off_an_apply_subplan(input)
                        || match subplan.as_ref() {
                            LogicalPlan::DiscardResult { input: body } => {
                                discard_off_an_apply_subplan(body)
                            }
                            other => discard_off_an_apply_subplan(other),
                        }
                }
                other => other
                    .children()
                    .iter()
                    .any(|child| discard_off_an_apply_subplan(child)),
            }
        }

        assert!(
            matches!(p, LogicalPlan::Project { .. }),
            "RETURN must stay the result-producing boundary, got {p:?}"
        );
        assert!(
            !discard_off_an_apply_subplan(&p),
            "a write-only CALL body is a unit subquery, not a result boundary: {p:?}"
        );
    }

    #[test]
    fn top_level_write_only_call_gets_a_result_sink() {
        let p = lp("CALL { CREATE (:Audit {key: 'x'}) }");
        assert!(
            matches!(p, LogicalPlan::DiscardResult { .. }),
            "a top-level unit subquery with only side effects must not leak its unit row: {p:?}"
        );
    }

    #[test]
    fn standalone_read_procedure_still_exposes_yield_rows() {
        let p = lp("CALL algo.pagerank() YIELD node_id, score");
        assert!(
            matches!(p, LogicalPlan::CallProcedure { .. }),
            "a standalone read procedure exposes YIELD without RETURN: {p:?}"
        );
    }

    #[test]
    fn union_cannot_mix_result_producing_and_write_only_branches() {
        assert_eq!(
            err("RETURN 1 AS value UNION CREATE (:Audit {key: 'x'})"),
            LowerErrorKind::InvalidUnion
        );
    }

    #[test]
    fn match_with_underscore_id_lookup_lowers_to_node_by_id() {
        // The internal NodeId sigil is `_id` (Bug #1 rename). The legacy
        // plain `id` key is no longer reserved.
        let p = lp("MATCH (a:Person {_id: $personId}) RETURN a");
        match p {
            LogicalPlan::Project { input, .. } => match *input {
                LogicalPlan::NodeById { label, alias, .. } => {
                    assert_eq!(label.as_deref(), Some("Person"));
                    assert_eq!(alias, "a");
                }
                other => panic!("expected NodeById, got {:?}", other),
            },
            _ => panic!("expected Project"),
        }
    }

    #[test]
    fn match_with_plain_id_property_lowers_to_filter_not_node_by_id() {
        // Regression for Bug #1: `id` is a user property now. `{id: ...}`
        // must NOT trigger a NodeById point-lookup; it should fall through
        // to NodeScan + Filter so the engine treats it like any other prop.
        let p = lp("MATCH (a:Person {id: 'external-42'}) RETURN a");
        fn has_node_by_id(plan: &LogicalPlan) -> bool {
            match plan {
                LogicalPlan::NodeById { .. } => true,
                _ => plan.children().iter().any(|c| has_node_by_id(c)),
            }
        }
        assert!(
            !has_node_by_id(&p),
            "expected no NodeById in plan for plain `id` property, got {:?}",
            p,
        );
    }

    #[test]
    fn return_with_order_and_limit_lowers_to_project_over_top_n() {
        // Plan order: NodeScan → TopN(keys, limit=10) → Project(items)
        // — see RFC-008 §"Lowering rules". TopN evalúa keys contra
        // bindings originales (pre-Project) o aliases sustituidos.
        let p = lp("MATCH (a:Person) RETURN a.name AS n ORDER BY a.age DESC LIMIT 10");
        match p {
            LogicalPlan::Project { input, .. } => match *input {
                LogicalPlan::TopN {
                    keys, skip, limit, ..
                } => {
                    assert_eq!(skip, RowCount::Const(0));
                    assert_eq!(limit, RowCount::Const(10));
                    assert_eq!(keys.len(), 1);
                }
                other => panic!("expected TopN under Project, got {:?}", other),
            },
            other => panic!("expected Project, got {:?}", other),
        }
    }

    #[test]
    fn skip_limit_parameters_lower_to_row_count_param() {
        // `SKIP $s LIMIT $l` carries the param names into the plan (resolved
        // at execution time), instead of being rejected as it was in v0.
        let p = lp("MATCH (a:Person) RETURN a SKIP $s LIMIT $l");
        match p {
            LogicalPlan::Project { input, .. } => match *input {
                LogicalPlan::TopN { skip, limit, .. } => {
                    assert_eq!(skip, RowCount::Param("s".into()));
                    assert_eq!(limit, RowCount::Param("l".into()));
                }
                other => panic!("expected TopN under Project, got {:?}", other),
            },
            other => panic!("expected Project, got {:?}", other),
        }
    }

    #[test]
    fn where_lowers_to_filter() {
        let p = lp("MATCH (a:Person) WHERE a.age > 18 RETURN a");
        match p {
            LogicalPlan::Project { input, .. } => match *input {
                LogicalPlan::Filter { .. } => {}
                other => panic!("expected Filter under Project, got {:?}", other),
            },
            _ => panic!(),
        }
    }

    /// `(a)-[:X]->()-[:Y]->(b)`: the SECOND hop must source from the
    /// anonymous middle node, not from the last NAMED binding.
    ///
    /// The chain tracked `current_source` from explicit bindings only and
    /// left it unchanged for an anonymous target, so the next hop
    /// re-anchored on the previous named node: `(r)-[:A]->()-[:B]->(l)`
    /// planned as `Expand(r -A-> __anon0)` then `Expand(r -B-> l)`, which
    /// is the query `(r)-[:B]->(l)` — a silently WRONG answer (0 rows on a
    /// graph with 15 matches), not a slow one.
    #[test]
    fn anonymous_middle_node_is_the_next_hops_source() {
        let p = lp("MATCH (r:Root)-[:A]->()-[:B]->(l:Leaf) RETURN l");
        // Walk down to the two Expands, skipping Filter/Project wrappers.
        fn find_expands(plan: &LogicalPlan, out: &mut Vec<(String, String)>) {
            if let LogicalPlan::Expand {
                source,
                target_alias,
                input,
                ..
            } = plan
            {
                out.push((source.clone(), target_alias.clone()));
                find_expands(input, out);
                return;
            }
            for child in plan.children() {
                find_expands(child, out);
            }
        }
        let mut expands = Vec::new();
        find_expands(&p, &mut expands);
        assert_eq!(expands.len(), 2, "expected two hops, got {expands:?}");
        // Outermost first: the (?, l) hop, then the (r, anon) hop.
        let (outer_source, outer_target) = &expands[0];
        let (inner_source, inner_target) = &expands[1];
        assert_eq!(outer_target, "l");
        assert_eq!(inner_source, "r");
        assert_ne!(
            outer_source, "r",
            "the second hop must not re-anchor on the head; that is the bug"
        );
        assert_eq!(
            outer_source, inner_target,
            "the second hop must source from the anonymous node the first hop bound"
        );
    }

    #[test]
    fn expand_chain_two_hops() {
        let p = lp("MATCH (a:Person)-[:KNOWS]->(b:Person)-[:LIKES]->(c:Person) RETURN c");
        // Project → TopN absent → Project → Expand(b→c) → Expand(a→b) → NodeScan(a)
        match p {
            LogicalPlan::Project { input, .. } => match *input {
                LogicalPlan::Filter { input, .. } => match *input {
                    LogicalPlan::Expand { target_alias, .. } => assert_eq!(target_alias, "c"),
                    other => panic!("expected Expand under Filter, got {:?}", other),
                },
                LogicalPlan::Expand { target_alias, .. } => assert_eq!(target_alias, "c"),
                other => panic!("expected Expand/Filter under Project, got {:?}", other),
            },
            _ => panic!(),
        }
    }

    #[test]
    fn binding_not_in_scope_errors() {
        let kind = err("MATCH (a:Person) RETURN b");
        assert_eq!(kind, LowerErrorKind::BindingNotFound);
    }

    #[test]
    fn create_clause_lowers_to_create_operator() {
        let p = lp("CREATE (a:Person {name: 'Ada'}) RETURN a");
        // Top: Project, then Create over Empty.
        match p {
            LogicalPlan::Project { input, .. } => match *input {
                LogicalPlan::Create { input, elements } => {
                    assert!(matches!(*input, LogicalPlan::Empty));
                    assert_eq!(elements.len(), 1);
                    match &elements[0] {
                        CreateElement::Node {
                            alias,
                            labels,
                            properties,
                            properties_spread,
                        } => {
                            assert_eq!(alias, "a");
                            assert_eq!(labels.first().map(String::as_str), Some("Person"));
                            assert_eq!(properties.len(), 1);
                            assert_eq!(properties[0].0, "name");
                            assert!(properties_spread.is_none());
                        }
                        other => panic!("expected Node, got {:?}", other),
                    }
                }
                other => panic!("expected Create, got {:?}", other),
            },
            other => panic!("expected Project, got {:?}", other),
        }
    }

    #[test]
    fn match_then_create_chains_plans() {
        let p = lp("MATCH (a:Person {id: $aid}), (b:Person {id: $bid}) \
 CREATE (a)-[:KNOWS]->(b)");
        // Walk the tree; the last operator should be Create.
        fn walk_to_create(plan: &LogicalPlan) -> Option<&LogicalPlan> {
            if matches!(plan, LogicalPlan::Create { .. }) {
                Some(plan)
            } else {
                plan.children().iter().find_map(|c| walk_to_create(c))
            }
        }
        let create = walk_to_create(&p).expect("Create operator");
        match create {
            LogicalPlan::Create { elements, .. } => {
                // Two back-ref nodes (a, b) reused → no new Node elements
                // for them. The chain emits the Rel element only.
                assert!(
                    elements
                        .iter()
                        .any(|e| matches!(e, CreateElement::Rel { .. })),
                    "expected a Rel CreateElement: {:?}",
                    elements
                );
            }
            _ => unreachable!(),
        }
    }

    #[test]
    fn set_clause_lowers_to_set_op() {
        let p = lp("MATCH (a:Person) SET a.age = 36");
        match result_input(&p) {
            LogicalPlan::Set { items, .. } => {
                assert_eq!(items.len(), 1);
                match &items[0] {
                    SetOp::Property {
                        target_alias, key, ..
                    } => {
                        assert_eq!(target_alias, "a");
                        assert_eq!(key, "age");
                    }
                    other => panic!("expected SetOp::Property, got {:?}", other),
                }
            }
            other => panic!("expected Set, got {:?}", other),
        }
    }

    #[test]
    fn detach_delete_clause_lowers_with_flag() {
        let p = lp("MATCH (a:Person) DETACH DELETE a");
        match result_input(&p) {
            LogicalPlan::Delete {
                detach, targets, ..
            } => {
                assert!(detach);
                assert_eq!(targets.len(), 1);
            }
            other => panic!("expected Delete, got {:?}", other),
        }
    }

    #[test]
    fn remove_clause_lowers_to_remove_op() {
        let p = lp("MATCH (a:Person) REMOVE a.age");
        match result_input(&p) {
            LogicalPlan::Remove { items, .. } => {
                assert_eq!(items.len(), 1);
                assert!(matches!(items[0], RemoveOp::Property { .. }));
            }
            other => panic!("expected Remove, got {:?}", other),
        }
    }

    #[test]
    fn merge_clause_lowers_with_actions() {
        let p = lp("MERGE (a:Person {id: $id}) \
 ON CREATE SET a.firstSeen = 1 \
 ON MATCH SET a.lastSeen = 1");
        match result_input(&p) {
            LogicalPlan::Merge {
                pattern,
                on_create_sets,
                on_match_sets,
                ..
            } => {
                assert_eq!(pattern.len(), 1);
                assert_eq!(on_create_sets.len(), 1);
                assert_eq!(on_match_sets.len(), 1);
            }
            other => panic!("expected Merge, got {:?}", other),
        }
    }

    #[test]
    fn merge_multi_hop_lowers_with_all_endpoints_and_rels() {
        // B2: a MERGE pattern with multiple hops must lower every node
        // and every relationship in the chain.
        let p = lp(
            "MERGE (a:Person {externalId: 1})-[r1:KNOWS]->(b:Person {externalId: 2})\
             -[r2:KNOWS]->(c:Person {externalId: 3})",
        );
        let pattern = match result_input(&p) {
            LogicalPlan::Merge { pattern, .. } => pattern,
            other => panic!("expected Merge, got {:?}", other),
        };
        let mut node_aliases: Vec<&str> = pattern
            .iter()
            .filter_map(|e| match e {
                CreateElement::Node { alias, .. } => Some(alias.as_str()),
                _ => None,
            })
            .collect();
        node_aliases.sort();
        assert_eq!(node_aliases, vec!["a", "b", "c"]);
        let mut rel_aliases: Vec<&str> = pattern
            .iter()
            .filter_map(|e| match e {
                CreateElement::Rel { alias: Some(a), .. } => Some(a.as_str()),
                _ => None,
            })
            .collect();
        rel_aliases.sort();
        assert_eq!(rel_aliases, vec!["r1", "r2"]);
    }

    #[test]
    fn merge_with_relationship_lowers_to_node_rel_node_set() {
        // Regression: MERGE (a)-[r]->(b) must lower a triple containing
        // a head Node, a tail Node, and a Rel linking their aliases.
        // The order inside `pattern` follows the CREATE-friendly layout
        // (so apply_create can resolve endpoints sequentially); the
        // MERGE executor reads by alias, not by position.
        let p = lp("MERGE (a:Person {externalId: 1})-[r:KNOWS]->(b:Person {externalId: 2})");
        let pattern = match result_input(&p) {
            LogicalPlan::Merge { pattern, .. } => pattern,
            other => panic!("expected Merge, got {:?}", other),
        };
        assert_eq!(pattern.len(), 3, "pattern: {:?}", pattern);
        let mut node_aliases: Vec<&str> = pattern
            .iter()
            .filter_map(|e| match e {
                CreateElement::Node { alias, .. } => Some(alias.as_str()),
                _ => None,
            })
            .collect();
        node_aliases.sort();
        assert_eq!(node_aliases, vec!["a", "b"]);
        let rel = pattern
            .iter()
            .find_map(|e| match e {
                CreateElement::Rel {
                    source_alias,
                    target_alias,
                    edge_type,
                    ..
                } => Some((
                    source_alias.as_str(),
                    target_alias.as_str(),
                    edge_type.as_str(),
                )),
                _ => None,
            })
            .expect("Rel element present");
        assert_eq!(rel, ("a", "b", "KNOWS"));
    }

    #[test]
    fn unwind_introduces_alias() {
        let p = lp("UNWIND [1, 2, 3] AS x RETURN x");
        match p {
            LogicalPlan::Project { input, .. } => {
                assert!(matches!(*input, LogicalPlan::Unwind { .. }));
            }
            _ => panic!(),
        }
    }

    #[test]
    fn unwind_alias_binds_in_following_match_pattern() {
        // B1: `UNWIND … AS x MATCH (n {id: x})` — the unwind alias must
        // be visible to the property filter on the following MATCH; if it
        // isn't, lowering fails with "unknown identifier `x`".
        let _p = lp("UNWIND ['a', 'b'] AS uid MATCH (n:Person {id: uid}) RETURN n");
    }

    #[test]
    fn unwind_alias_binds_in_match_with_where() {
        let _p = lp("UNWIND ['a', 'b'] AS uid MATCH (n:Person) WHERE n.id = uid RETURN n");
    }

    #[test]
    fn unwind_alias_binds_in_match_with_id_filter() {
        let _p = lp("UNWIND [$ids] AS uid MATCH (n:Person {_id: uid}) RETURN n");
    }

    #[test]
    fn unwind_alias_binds_in_chained_match_expand() {
        let _p = lp("UNWIND ['a'] AS uid MATCH (n:Person {id: uid})-[:KNOWS]->(m:Person) RETURN m");
    }

    #[test]
    fn aggregate_count_inserts_aggregate_node() {
        let p = lp("MATCH (a:Person)-[:KNOWS]->(b:Person) RETURN a, count(b) AS friends");
        match p {
            LogicalPlan::Project { input, items, .. } => {
                // Top-level Project carries the user-visible alias.
                let aliases: Vec<&str> = items.iter().map(|i| i.alias.as_str()).collect();
                assert!(aliases.contains(&"friends"));
                match *input {
                    LogicalPlan::Aggregate { aggregations, .. } => {
                        assert_eq!(aggregations.len(), 1);
                        // The synthetic alias name is an implementation detail.
                        assert!(aggregations[0].0.starts_with("__agg"));
                        assert!(matches!(aggregations[0].1, AggregateExpr::Count { .. }));
                    }
                    other => panic!("expected Aggregate, got {:?}", other),
                }
            }
            _ => panic!(),
        }
    }

    #[test]
    fn pattern_comprehension_hoists_to_pattern_list() {
        let p = lp("MATCH (a:Person) \
 RETURN a, [(a)-[:KNOWS]->(b:Person) | b.name] AS friends");
        // Top: Project; below: PatternList wrapping NodeScan(a).
        let inner = match p {
            LogicalPlan::Project { input, items, .. } => {
                let aliases: Vec<&str> = items.iter().map(|i| i.alias.as_str()).collect();
                assert!(aliases.contains(&"friends"));
                *input
            }
            other => panic!("expected Project, got {:?}", other),
        };
        match inner {
            LogicalPlan::PatternList {
                alias,
                input,
                subplan,
                ..
            } => {
                assert!(alias.starts_with("__pc"));
                assert!(matches!(*input, LogicalPlan::NodeScan { .. }));
                fn has_argument(plan: &LogicalPlan) -> bool {
                    matches!(plan, LogicalPlan::Argument { .. })
                        || plan.children().iter().any(|c| has_argument(c))
                }
                assert!(has_argument(&subplan));
            }
            other => panic!("expected PatternList, got {:?}", other),
        }
    }

    #[test]
    fn pattern_comprehension_with_predicate_lowers_with_filter() {
        let p = lp("MATCH (a:Person) \
 RETURN a, [(a)-[:KNOWS]->(b:Person) WHERE b.age > 30 | b.name] AS f");
        let inner = match p {
            LogicalPlan::Project { input, .. } => *input,
            _ => panic!(),
        };
        match inner {
            LogicalPlan::PatternList { subplan, .. } => {
                fn has_filter(plan: &LogicalPlan) -> bool {
                    matches!(plan, LogicalPlan::Filter { .. })
                        || plan.children().iter().any(|c| has_filter(c))
                }
                assert!(has_filter(&subplan));
            }
            _ => panic!(),
        }
    }

    #[test]
    fn nested_pattern_comprehension_lowers_to_apply() {
        // A pattern comprehension inside another expression is hoisted into
        // a correlated Apply like a top-level one (it used to be refused).
        let p = lp("MATCH (a:Person) \
 RETURN size([(a)-[:KNOWS]->(b:Person) | b.name]) AS friend_count");
        let LogicalPlan::Project { input, .. } = p else {
            panic!("expected Project, got {p:?}");
        };
        assert!(matches!(*input, LogicalPlan::Apply { .. }), "{input:?}");
    }

    #[test]
    fn exists_predicate_lowers_to_semiapply() {
        let p = lp("MATCH (a:Person) WHERE EXISTS((a)-[:KNOWS]->(b:Person)) RETURN a");
        // Project -> SemiApply{!neg} -> NodeScan(a)
        let inner = match p {
            LogicalPlan::Project { input, .. } => *input,
            other => panic!("expected Project, got {:?}", other),
        };
        match inner {
            LogicalPlan::SemiApply {
                input,
                subplan,
                negated,
            } => {
                assert!(!negated);
                assert!(matches!(*input, LogicalPlan::NodeScan { .. }));
                // The subplan should start (somewhere) with Argument(a).
                fn has_argument_with(plan: &LogicalPlan, want: &str) -> bool {
                    match plan {
                        LogicalPlan::Argument { bindings } => bindings.iter().any(|b| b == want),
                        _ => plan.children().iter().any(|c| has_argument_with(c, want)),
                    }
                }
                assert!(has_argument_with(&subplan, "a"));
            }
            other => panic!("expected SemiApply, got {:?}", other),
        }
    }

    #[test]
    fn not_exists_predicate_lowers_to_anti_semiapply() {
        let p = lp("MATCH (a:Person) WHERE NOT EXISTS((a)-[:KNOWS]->(b:Person)) RETURN a");
        let inner = match p {
            LogicalPlan::Project { input, .. } => *input,
            other => panic!("expected Project, got {:?}", other),
        };
        match inner {
            LogicalPlan::SemiApply { negated, .. } => assert!(negated),
            other => panic!("expected SemiApply, got {:?}", other),
        }
    }

    #[test]
    fn exists_and_residual_predicate_lower_to_semiapply_plus_filter() {
        let p =
            lp("MATCH (a:Person) WHERE EXISTS((a)-[:KNOWS]->(b:Person)) AND a.age > 18 RETURN a");
        // Expected order: Project -> Filter(a.age > 18) -> SemiApply -> NodeScan(a)
        let inner = match p {
            LogicalPlan::Project { input, .. } => *input,
            other => panic!("expected Project, got {:?}", other),
        };
        match inner {
            LogicalPlan::Filter { input, .. } => match *input {
                LogicalPlan::SemiApply { .. } => {}
                other => panic!("expected SemiApply under Filter, got {:?}", other),
            },
            other => panic!("expected Filter on top, got {:?}", other),
        }
    }

    #[test]
    fn multiple_exists_terms_chain_semiapplies() {
        let p = lp("MATCH (a:Person) \
 WHERE EXISTS((a)-[:KNOWS]->(b:Person)) AND EXISTS((a)-[:LIKES]->(c:Person)) \
 RETURN a");
        let inner = match p {
            LogicalPlan::Project { input, .. } => *input,
            other => panic!("expected Project, got {:?}", other),
        };
        match inner {
            LogicalPlan::SemiApply { input, .. } => match *input {
                LogicalPlan::SemiApply { .. } => {}
                other => panic!("expected nested SemiApply, got {:?}", other),
            },
            other => panic!("expected outer SemiApply, got {:?}", other),
        }
    }

    #[test]
    fn return_star_expands_to_all_visible_bindings() {
        let p = lp("MATCH (a:Person)-[:KNOWS]->(b:Person) RETURN *");
        match p {
            LogicalPlan::Project { items, .. } => {
                let aliases: Vec<&str> = items.iter().map(|i| i.alias.as_str()).collect();
                assert!(aliases.contains(&"a"), "missing a in {:?}", aliases);
                assert!(aliases.contains(&"b"), "missing b in {:?}", aliases);
                assert_eq!(items.len(), 2);
            }
            other => panic!("expected Project, got {:?}", other),
        }
    }

    #[test]
    fn return_star_skips_anonymous_bindings() {
        let p = lp("MATCH (a:Person)-[:KNOWS]->(:Person) RETURN *");
        match p {
            LogicalPlan::Project { items, .. } => {
                let aliases: Vec<&str> = items.iter().map(|i| i.alias.as_str()).collect();
                assert_eq!(aliases, vec!["a"]);
            }
            other => panic!("expected Project, got {:?}", other),
        }
    }

    #[test]
    fn return_star_alone_with_no_visible_bindings_errors() {
        let kind = err("MATCH (:Person) RETURN *");
        assert_eq!(kind, LowerErrorKind::InvalidPattern);
    }

    #[test]
    fn return_star_mixed_with_explicit_item() {
        let p = lp("MATCH (a:Person)-[:KNOWS]->(b:Person) RETURN *, a.name AS n");
        match p {
            LogicalPlan::Project { items, .. } => {
                let aliases: Vec<&str> = items.iter().map(|i| i.alias.as_str()).collect();
                assert!(aliases.contains(&"a"));
                assert!(aliases.contains(&"b"));
                assert!(aliases.contains(&"n"));
                assert_eq!(items.len(), 3);
            }
            _ => panic!(),
        }
    }

    #[test]
    fn optional_match_marks_expand_optional() {
        let p = lp("MATCH (a:Person) OPTIONAL MATCH (a)-[:KNOWS]->(b:Person) RETURN a, b");
        // top is Project; under it is OptionalExpand or Filter wrapping it.
        let project_input = match p {
            LogicalPlan::Project { input, .. } => *input,
            other => panic!("expected Project, got {:?}", other),
        };
        fn has_optional_expand(plan: &LogicalPlan) -> bool {
            match plan {
                LogicalPlan::Expand { optional: true, .. } => true,
                _ => plan.children().iter().any(|c| has_optional_expand(c)),
            }
        }
        assert!(has_optional_expand(&project_input));
    }

    #[test]
    fn match_without_label_lowers_to_typeless_node_scan() {
        // Regression for Bug #3: `MATCH (n)` (no label predicate) used to
        // be rejected by `require_single_label`. Lowering must now produce
        // a `NodeScan { label: None, ... }` so the executor can fan out
        // across observed labels.
        let p = lp("MATCH (n) RETURN n");
        let project_input = match p {
            LogicalPlan::Project { input, .. } => *input,
            other => panic!("expected Project, got {:?}", other),
        };
        match project_input {
            LogicalPlan::NodeScan { label, alias, .. } => {
                assert!(
                    label.is_none(),
                    "expected typeless NodeScan, got label={:?}",
                    label
                );
                assert_eq!(alias, "n");
            }
            other => panic!("expected NodeScan under Project, got {:?}", other),
        }
    }

    #[test]
    fn two_match_clauses_lower_to_cross_product() {
        // Two separate MATCH clauses with no shared binding must join via
        // CrossProduct so downstream clauses (CREATE/RETURN) see both
        // sides of bindings. Regression: `combine` used to drop `prev`.
        let p = lp("MATCH (a:Person) MATCH (b:Person) RETURN a, b");
        let project_input = match p {
            LogicalPlan::Project { input, .. } => *input,
            other => panic!("expected Project, got {:?}", other),
        };
        fn has_cross_product(plan: &LogicalPlan) -> bool {
            match plan {
                LogicalPlan::CrossProduct { .. } => true,
                _ => plan.children().iter().any(|c| has_cross_product(c)),
            }
        }
        assert!(
            has_cross_product(&project_input),
            "expected CrossProduct under Project, got {:?}",
            project_input,
        );
    }
}
