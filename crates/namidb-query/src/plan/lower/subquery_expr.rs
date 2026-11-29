//! 3.6 fcy: `COUNT { … }` / `COLLECT { … }` subquery expressions, and the
//! per-batch plan of `CALL { … } IN TRANSACTIONS`.
//!
//! A subquery expression is planned with the existing correlated-`Apply`
//! machinery: its body is lowered on an `Argument` carrying the outer
//! variables it names, an aggregate (`count(*)` / `collect`) is put on top,
//! and the `Apply` adds that one aggregate column to every outer row (an
//! aggregate with no grouping key yields exactly one row, also over an empty
//! body). The expression itself is replaced by a reference to the column.

use super::*;

/// `true` when `expr` holds a COUNT/COLLECT subquery in a position the
/// hoist reaches (see [`hoist_subqueries`]).
pub(super) fn contains_hoistable_subquery(expr: &Expression) -> bool {
    let mut found = false;
    visit_hoistable(expr, &mut |_| found = true);
    found
}

fn visit_hoistable(expr: &Expression, f: &mut dyn FnMut(&ast::SubqueryExpression)) {
    use ExpressionKind as K;
    match &expr.kind {
        K::Subquery(sq) => f(sq),
        K::Property(p) => visit_hoistable(&p.target, f),
        K::Index { target, index } => {
            visit_hoistable(target, f);
            visit_hoistable(index, f);
        }
        K::Range { target, from, to } => {
            visit_hoistable(target, f);
            for e in [from, to].into_iter().flatten() {
                visit_hoistable(e, f);
            }
        }
        K::Unary { expr, .. } | K::IsNull { expr, .. } => visit_hoistable(expr, f),
        K::Binary { left, right, .. } => {
            visit_hoistable(left, f);
            visit_hoistable(right, f);
        }
        K::In { item, list } => {
            visit_hoistable(item, f);
            visit_hoistable(list, f);
        }
        K::StringTest {
            target, pattern, ..
        } => {
            visit_hoistable(target, f);
            visit_hoistable(pattern, f);
        }
        K::FunctionCall { args, .. } => args.iter().for_each(|a| visit_hoistable(a, f)),
        K::Case {
            scrutinee,
            branches,
            otherwise,
        } => {
            if let Some(s) = scrutinee {
                visit_hoistable(s, f);
            }
            for b in branches {
                visit_hoistable(&b.when, f);
                visit_hoistable(&b.then, f);
            }
            if let Some(o) = otherwise {
                visit_hoistable(o, f);
            }
        }
        K::List(items) => items.iter().for_each(|e| visit_hoistable(e, f)),
        K::Map(m) => m.entries.iter().for_each(|(_, v)| visit_hoistable(v, f)),
        // Only the parts evaluated in the OUTER scope: a subquery inside the
        // body of a comprehension / quantifier / reduce may name its local
        // variable, so it cannot run once per outer row.
        K::ListComprehension(lc) => visit_hoistable(&lc.list, f),
        K::Quantifier(q) => visit_hoistable(&q.list, f),
        K::Reduce(r) => {
            visit_hoistable(&r.init, f);
            visit_hoistable(&r.list, f);
        }
        K::Exists(_)
        | K::ExistsSubquery(_)
        | K::PatternComprehension(_)
        | K::Variable(_)
        | K::Parameter(_)
        | K::Literal(_)
        | K::Star => {}
    }
}

/// Replace every hoistable COUNT/COLLECT subquery in `expr` by a reference
/// to a fresh column, wrapping `plan` in one correlated `Apply` per
/// subquery. The fresh column names are added to `ctx.bindings` and to
/// `introduced`.
pub(super) fn hoist_subqueries(
    expr: &mut Expression,
    mut plan: LogicalPlan,
    ctx: &mut LowerCtx,
    introduced: &mut Vec<String>,
) -> Result<LogicalPlan, LowerError> {
    use ExpressionKind as K;
    if let K::Subquery(sq) = &expr.kind {
        let (subplan, alias, replacement) = lower_subquery_expression(sq, ctx)?;
        plan = LogicalPlan::Apply {
            input: Box::new(plan),
            subplan: Box::new(subplan),
            optional: None,
        };
        ctx.bindings.insert(alias.clone());
        introduced.push(alias);
        *expr = replacement;
        return Ok(plan);
    }
    let mut children: Vec<&mut Expression> = Vec::new();
    match &mut expr.kind {
        K::Property(p) => children.push(&mut p.target),
        K::Index { target, index } => {
            children.push(target);
            children.push(index);
        }
        K::Range { target, from, to } => {
            children.push(target);
            if let Some(e) = from {
                children.push(e);
            }
            if let Some(e) = to {
                children.push(e);
            }
        }
        K::Unary { expr, .. } | K::IsNull { expr, .. } => children.push(expr),
        K::Binary { left, right, .. } => {
            children.push(left);
            children.push(right);
        }
        K::In { item, list } => {
            children.push(item);
            children.push(list);
        }
        K::StringTest {
            target, pattern, ..
        } => {
            children.push(target);
            children.push(pattern);
        }
        K::FunctionCall { args, .. } => children.extend(args.iter_mut()),
        K::Case {
            scrutinee,
            branches,
            otherwise,
        } => {
            if let Some(s) = scrutinee {
                children.push(s);
            }
            for b in branches.iter_mut() {
                children.push(&mut b.when);
                children.push(&mut b.then);
            }
            if let Some(o) = otherwise {
                children.push(o);
            }
        }
        K::List(items) => children.extend(items.iter_mut()),
        K::Map(m) => children.extend(m.entries.iter_mut().map(|(_, v)| v)),
        K::ListComprehension(lc) => children.push(&mut lc.list),
        K::Quantifier(q) => children.push(&mut q.list),
        K::Reduce(r) => {
            children.push(&mut r.init);
            children.push(&mut r.list);
        }
        _ => {}
    }
    for child in children {
        if contains_hoistable_subquery(child) {
            plan = hoist_subqueries(child, plan, ctx, introduced)?;
        }
    }
    Ok(plan)
}

/// A fresh internal name. The leading space never appears in a user
/// identifier, so it cannot collide with a real binding.
fn fresh_name(ctx: &mut LowerCtx, stem: &str) -> String {
    loop {
        let n = ctx.anon_counter;
        ctx.anon_counter += 1;
        let name = format!(" {stem}{n}");
        if !ctx.bindings.contains(&name) {
            return name;
        }
    }
}

fn var(name: &str, span: SourceSpan) -> Expression {
    Expression {
        kind: ExpressionKind::Variable(ast::Identifier::new(name, span)),
        span,
    }
}

fn return_to_with(r: &ReturnClause) -> WithClause {
    WithClause {
        distinct: r.distinct,
        items: r.items.clone(),
        order_by: r.order_by.clone(),
        skip: r.skip.clone(),
        limit: r.limit.clone(),
        where_: None,
        span: r.span,
    }
}

/// Lower one subquery expression to `(subplan, column, replacement)`: the
/// correlated subplan producing exactly one row with `column`, and the
/// expression that takes the subquery's place in the outer expression.
fn lower_subquery_expression(
    sq: &ast::SubqueryExpression,
    ctx: &mut LowerCtx,
) -> Result<(LogicalPlan, String, Expression), LowerError> {
    let span = sq.span;
    let word = match sq.kind {
        ast::SubqueryKind::Count => "COUNT",
        ast::SubqueryKind::Collect => "COLLECT",
    };
    if !sq.query.tail.is_empty() {
        return Err(LowerError::new(
            LowerErrorKind::UnsupportedFeature,
            format!("UNION inside a {word} {{ … }} subquery is not supported yet"),
            span,
        ));
    }
    // The outer variables the body names: imported through the Argument so
    // the body's patterns back-reference them (outer scope is visible in a
    // subquery expression). A body clause the alias walk does not look
    // inside imports every outer variable.
    let mut named = BTreeSet::new();
    crate::optimize::visit_query_aliases(&sq.query, &mut named);
    let all = named.contains(crate::optimize::OPAQUE_ALIAS);
    let imports: Vec<String> = ctx
        .bindings
        .iter()
        .filter(|b| all || named.contains(*b))
        .cloned()
        .collect();
    let column = fresh_name(ctx, "sq");
    let mut clauses = sq.query.head.clauses.clone();
    let count_star = Expression {
        kind: ExpressionKind::FunctionCall {
            name: QualifiedName::single(ast::Identifier::new("count", span)),
            args: vec![Expression {
                kind: ExpressionKind::Star,
                span,
            }],
            distinct: false,
        },
        span,
    };
    let (aggregate, replacement) = match sq.kind {
        ast::SubqueryKind::Count => {
            if let Some(last) = clauses.last_mut() {
                if let Clause::Return(r) = last {
                    *last = Clause::With(return_to_with(r));
                }
            }
            (count_star, var(&column, span))
        }
        ast::SubqueryKind::Collect => {
            let Some(Clause::Return(r)) = clauses.last() else {
                return Err(LowerError::new(
                    LowerErrorKind::InvalidPattern,
                    "a COLLECT { … } subquery must end with RETURN of exactly one column",
                    span,
                ));
            };
            let [item] = r.items.as_slice() else {
                return Err(LowerError::new(
                    LowerErrorKind::InvalidPattern,
                    "a COLLECT { … } subquery must RETURN exactly one column",
                    r.span,
                ));
            };
            if matches!(item.expression.kind, ExpressionKind::Star) {
                return Err(LowerError::new(
                    LowerErrorKind::InvalidPattern,
                    "a COLLECT { … } subquery must RETURN exactly one column, not *",
                    r.span,
                ));
            }
            let value = match &item.alias {
                Some(alias) => alias.name.clone(),
                None => fresh_name(ctx, "cv"),
            };
            let mut with = return_to_with(r);
            with.items = vec![AstProjectionItem {
                expression: item.expression.clone(),
                alias: Some(ast::Identifier::new(value.clone(), item.span)),
                span: item.span,
            }];
            *clauses.last_mut().expect("checked above") = Clause::With(with);
            // `collect([v])` keeps a row whose value is null (a one-element
            // list is never null); the replacement unwraps each element, so
            // the list holds one entry per row, nulls included, in order.
            let wrapped = Expression {
                kind: ExpressionKind::List(vec![var(&value, span)]),
                span,
            };
            let aggregate = Expression {
                kind: ExpressionKind::FunctionCall {
                    name: QualifiedName::single(ast::Identifier::new("collect", span)),
                    args: vec![wrapped],
                    distinct: false,
                },
                span,
            };
            let element = fresh_name(ctx, "cx");
            let replacement = Expression {
                kind: ExpressionKind::ListComprehension(Box::new(ast::ListComprehension {
                    variable: ast::Identifier::new(element.clone(), span),
                    list: var(&column, span),
                    predicate: None,
                    projection: Some(Expression {
                        kind: ExpressionKind::Index {
                            target: Box::new(var(&element, span)),
                            index: Box::new(Expression {
                                kind: ExpressionKind::Literal(Literal::Integer(0)),
                                span,
                            }),
                        },
                        span,
                    }),
                    span,
                })),
                span,
            };
            (aggregate, replacement)
        }
    };
    clauses.push(Clause::Return(ReturnClause {
        distinct: false,
        items: vec![AstProjectionItem {
            expression: aggregate,
            alias: Some(ast::Identifier::new(column.clone(), span)),
            span,
        }],
        order_by: Vec::new(),
        skip: None,
        limit: None,
        span,
    }));
    let mut sub = LowerCtx::new();
    sub.bindings = imports.iter().cloned().collect();
    sub.anon_counter = ctx.anon_counter;
    let subplan = lower_clause_seq(
        &clauses,
        &mut sub,
        Some(LogicalPlan::Argument { bindings: imports }),
        span,
    )?;
    ctx.anon_counter = ctx.anon_counter.max(sub.anon_counter);
    if subplan.contains_write() {
        return Err(LowerError::new(
            LowerErrorKind::InvalidPattern,
            format!("a {word} {{ … }} subquery cannot write"),
            span,
        ));
    }
    Ok((subplan, column, replacement))
}

/// The residual WHERE terms that hold subquery expressions: hoist them over
/// `plan` and filter on the result. The hoisted columns leave scope again
/// once the filter has consumed them.
pub(super) fn filter_with_subqueries(
    mut plan: LogicalPlan,
    terms: Vec<Expression>,
    ctx: &mut LowerCtx,
) -> Result<LogicalPlan, LowerError> {
    let mut introduced = Vec::new();
    let mut rewritten = Vec::with_capacity(terms.len());
    for mut term in terms {
        plan = hoist_subqueries(&mut term, plan, ctx, &mut introduced)?;
        rewritten.push(term);
    }
    if let Some(predicate) = rebuild_and_chain(rewritten) {
        plan = LogicalPlan::Filter {
            input: Box::new(plan),
            predicate,
        };
    }
    for name in introduced {
        ctx.bindings.remove(&name);
    }
    Ok(plan)
}

/// Hoist the subqueries of an UNWIND list over `input`.
pub(super) fn lower_unwind_hoisting(
    u: &UnwindClause,
    input: LogicalPlan,
    ctx: &mut LowerCtx,
) -> Result<LogicalPlan, LowerError> {
    if !contains_hoistable_subquery(&u.list) {
        return lower_unwind(u, input, ctx);
    }
    let mut u = u.clone();
    let mut introduced = Vec::new();
    let input = hoist_subqueries(&mut u.list, input, ctx, &mut introduced)?;
    let plan = lower_unwind(&u, input, ctx)?;
    for name in introduced {
        ctx.bindings.remove(&name);
    }
    Ok(plan)
}

/// Hoist the subqueries of SET values over `input`.
pub(super) fn lower_set_hoisting(
    s: &ast::SetClause,
    input: LogicalPlan,
    ctx: &mut LowerCtx,
) -> Result<LogicalPlan, LowerError> {
    let has = s.items.iter().any(|item| match item {
        ast::SetItem::Property { value, .. }
        | ast::SetItem::Replace { value, .. }
        | ast::SetItem::Merge { value, .. } => contains_hoistable_subquery(value),
        ast::SetItem::Labels { .. } => false,
    });
    if !has {
        return lower_set(s, input, ctx);
    }
    let mut s = s.clone();
    let mut introduced = Vec::new();
    let mut input = input;
    for item in s.items.iter_mut() {
        match item {
            ast::SetItem::Property { value, .. }
            | ast::SetItem::Replace { value, .. }
            | ast::SetItem::Merge { value, .. } => {
                input = hoist_subqueries(value, input, ctx, &mut introduced)?;
            }
            ast::SetItem::Labels { .. } => {}
        }
    }
    let plan = lower_set(&s, input, ctx)?;
    for name in introduced {
        ctx.bindings.remove(&name);
    }
    Ok(plan)
}

/// Hoist the subqueries of RETURN / WITH items (and, when the projection
/// does not aggregate, of its ORDER BY keys) over `input`.
pub(super) fn hoist_in_projection(
    items: Vec<AstProjectionItem>,
    order_by: &[ast::OrderItem],
    input: LogicalPlan,
    ctx: &mut LowerCtx,
) -> Result<(Vec<AstProjectionItem>, Vec<ast::OrderItem>, LogicalPlan), LowerError> {
    let mut order_by = order_by.to_vec();
    let items_have = items
        .iter()
        .any(|i| contains_hoistable_subquery(&i.expression));
    let order_has = order_by
        .iter()
        .any(|k| contains_hoistable_subquery(&k.expression));
    if !items_have && !order_has {
        return Ok((items, order_by, input));
    }
    let mut items = items;
    let mut plan = input;
    let mut introduced = Vec::new();
    for item in items.iter_mut() {
        if contains_hoistable_subquery(&item.expression) {
            // Keep the column name the user sees: an un-aliased item is
            // named after its source text, not after the hoisted column.
            if item.alias.is_none() {
                item.alias = Some(ast::Identifier::new(
                    canonical_alias(&item.expression),
                    item.expression.span,
                ));
            }
            plan = hoist_subqueries(&mut item.expression, plan, ctx, &mut introduced)?;
        }
    }
    if order_has {
        let (aggregates, _) = extract_aggregates_in_items(&items)?;
        if !aggregates.is_empty() {
            return Err(LowerError::new(
                LowerErrorKind::UnsupportedFeature,
                "COUNT { … } / COLLECT { … } in ORDER BY of an aggregating projection \
                 is not supported; project it as a column and order by that",
                order_by
                    .iter()
                    .find(|k| contains_hoistable_subquery(&k.expression))
                    .map(|k| k.expression.span)
                    .unwrap_or(SourceSpan::point(0)),
            ));
        }
        // The keys' subqueries are lowered over the projection's INPUT, so
        // a body naming a column the projection introduces (`… AS k`, or an
        // alias that shadows an input variable) would resolve it against
        // the input. ORDER BY sees the projected column first: refuse
        // instead of answering from the wrong binding.
        let projected: BTreeSet<&str> = items
            .iter()
            .filter_map(|item| {
                let alias = item.alias.as_ref()?;
                let pass_through = matches!(&item.expression.kind,
                    ExpressionKind::Variable(v) if v.name == alias.name);
                (!pass_through).then_some(alias.name.as_str())
            })
            .collect();
        if !projected.is_empty() {
            for key in &order_by {
                let mut clash: Option<String> = None;
                visit_hoistable(&key.expression, &mut |sq| {
                    let mut named = BTreeSet::new();
                    crate::optimize::visit_query_aliases(&sq.query, &mut named);
                    if clash.is_none() {
                        clash = if named.contains(crate::optimize::OPAQUE_ALIAS) {
                            projected.iter().next().map(|s| s.to_string())
                        } else {
                            projected
                                .iter()
                                .find(|p| named.contains(**p))
                                .map(|s| s.to_string())
                        };
                    }
                });
                if let Some(name) = clash {
                    return Err(LowerError::new(
                        LowerErrorKind::UnsupportedFeature,
                        format!(
                            "COUNT {{ … }} / COLLECT {{ … }} in ORDER BY cannot read `{name}`, \
                             a column introduced by the projection; use WITH to project it \
                             first and order the next clause by the subquery"
                        ),
                        key.expression.span,
                    ));
                }
            }
        }
        for key in order_by.iter_mut() {
            if contains_hoistable_subquery(&key.expression) {
                plan = hoist_subqueries(&mut key.expression, plan, ctx, &mut introduced)?;
            }
        }
    }
    // The projection resets the scope to its own columns, which drops the
    // hoisted ones.
    Ok((items, order_by, plan))
}

// ───────────────────── CALL { … } IN TRANSACTIONS ─────────────────────

/// Parameter carrying one batch's outer rows (a list of maps, one entry per
/// imported variable) into [`lower_in_transactions_batch`]'s plan. The
/// leading space keeps it out of reach of user parameters (`$name` never
/// contains a space).
pub const IN_TRANSACTIONS_ROWS_PARAM: &str = " itx_rows";

/// The binding of the current batch row in that plan.
const ITX_ROW: &str = " itx_row";

/// One imported variable of a `CALL { … } IN TRANSACTIONS` body.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InTransactionsImport {
    pub name: String,
    /// The outer value is a node: the batch re-reads it by id under the
    /// writer, so the body sees the node as it is NOW (an earlier batch or
    /// another writer may have changed it since the driving query ran). A
    /// row whose node was deleted meanwhile is skipped.
    pub node: bool,
    /// Some outer rows hold null here (only meaningful with `node`): those
    /// rows run the body with null, so the column is re-read row by row
    /// instead of in one batched lookup.
    pub nullable: bool,
}

/// The imported variables of an IN TRANSACTIONS body, in order: the names of
/// its importing `WITH` (or of a `CALL (a, b)` scope), empty for an
/// uncorrelated body.
pub fn in_transactions_imports(call: &ast::CallSubqueryClause) -> Vec<String> {
    match call.query.head.clauses.first() {
        Some(Clause::With(w))
            if w.items.iter().all(|it| {
                it.alias.is_none() && matches!(it.expression.kind, ExpressionKind::Variable(_))
            }) =>
        {
            w.items
                .iter()
                .filter_map(|it| match &it.expression.kind {
                    ExpressionKind::Variable(v) => Some(v.name.clone()),
                    _ => None,
                })
                .collect()
        }
        _ => Vec::new(),
    }
}

/// Lower one batch of `CALL { body } IN TRANSACTIONS`: the outer rows arrive
/// as the list parameter [`IN_TRANSACTIONS_ROWS_PARAM`], one map per row
/// keyed by import name (a node as its element id); node imports are
/// re-read by id (see [`InTransactionsImport::node`]); then the body runs
/// once per row, exactly as the plain
/// `CALL { body }` would, and the result is discarded.
pub fn lower_in_transactions_batch(
    call: &ast::CallSubqueryClause,
    imports: &[InTransactionsImport],
) -> Result<LogicalPlan, LowerError> {
    let span = call.span;
    if !call.query.tail.is_empty() {
        return Err(LowerError::new(
            LowerErrorKind::UnsupportedFeature,
            "CALL { … UNION … } IN TRANSACTIONS is not supported",
            span,
        ));
    }
    if matches!(call.query.head.clauses.last(), Some(Clause::Return(_))) {
        return Err(LowerError::new(
            LowerErrorKind::UnsupportedFeature,
            "a CALL { … } IN TRANSACTIONS subquery cannot RETURN rows yet; \
             drop the RETURN (the response reports the write counters)",
            span,
        ));
    }
    let row = var(ITX_ROW, span);
    let mut plan = LogicalPlan::Unwind {
        input: Box::new(LogicalPlan::Empty),
        list: Expression {
            kind: ExpressionKind::Parameter(IN_TRANSACTIONS_ROWS_PARAM.to_string()),
            span,
        },
        alias: ITX_ROW.to_string(),
    };
    let field = |name: &str| Expression {
        kind: ExpressionKind::Property(Box::new(ast::PropertyAccess {
            target: row.clone(),
            key: ast::Identifier::new(name, span),
            span,
        })),
        span,
    };
    let scalars: Vec<ProjectionItem> = imports
        .iter()
        .filter(|i| !i.node)
        .map(|i| ProjectionItem {
            expression: field(&i.name),
            alias: i.name.clone(),
        })
        .collect();
    if !scalars.is_empty() {
        plan = LogicalPlan::Project {
            input: Box::new(plan),
            items: scalars,
            distinct: false,
            discard_input_bindings: false,
        };
    }
    for import in imports.iter().filter(|i| i.node && !i.nullable) {
        // One batched id lookup for the whole batch; a deleted node drops
        // its row.
        plan = LogicalPlan::NodeById {
            input: Box::new(plan),
            label: None,
            alias: import.name.clone(),
            id: field(&import.name),
        };
    }
    for import in imports.iter().filter(|i| i.node && i.nullable) {
        // A null keeps its row (the body runs with null), so look up row by
        // row: an absent node pads null instead of dropping the row.
        plan = LogicalPlan::Apply {
            input: Box::new(plan),
            subplan: Box::new(LogicalPlan::NodeById {
                input: Box::new(LogicalPlan::Argument {
                    bindings: vec![ITX_ROW.to_string()],
                }),
                label: None,
                alias: import.name.clone(),
                id: field(&import.name),
            }),
            optional: Some(vec![import.name.clone()]),
        };
    }
    let mut ctx = LowerCtx::new();
    ctx.bindings.insert(ITX_ROW.to_string());
    for import in imports {
        ctx.bindings.insert(import.name.clone());
    }
    let plain = ast::CallSubqueryClause {
        query: call.query.clone(),
        in_transactions: None,
        span,
    };
    let (subplan, _, correlated) = lower_call_subquery(&plain, &ctx)?;
    let subplan = if correlated {
        subplan
    } else {
        // An uncorrelated body still runs once per outer row.
        let mut sub = LowerCtx::new();
        lower_clause_seq(
            &call.query.head.clauses,
            &mut sub,
            Some(LogicalPlan::Argument {
                bindings: Vec::new(),
            }),
            span,
        )?
    };
    Ok(LogicalPlan::DiscardResult {
        input: Box::new(LogicalPlan::Apply {
            input: Box::new(plan),
            subplan: Box::new(subplan),
            optional: None,
        }),
    })
}
