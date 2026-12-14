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

/// `true` when `expr` holds something lowering must hoist out of row-by-row
/// evaluation (see [`hoist_subqueries`]): a COUNT/COLLECT subquery, an
/// EXISTS or pattern predicate, a pattern comprehension, or a list
/// comprehension / quantifier whose body holds one of these.
pub(super) fn contains_hoistable_subquery(expr: &Expression) -> bool {
    hoistable(expr)
}

/// A form that reads the graph and so cannot be evaluated row by row.
fn is_graph_expression(expr: &Expression) -> bool {
    matches!(
        expr.kind,
        ExpressionKind::Subquery(_)
            | ExpressionKind::Exists(_)
            | ExpressionKind::ExistsSubquery(_)
            | ExpressionKind::PatternComprehension(_)
    ) || endpoint_call(expr).is_some()
}

/// `startNode(r)` (`Some(true)`) or `endNode(r)` (`Some(false)`). A
/// relationship value holds its endpoints' ids only, so the node is read
/// from the graph, by a `NodeById` lookup the call is hoisted into.
fn endpoint_call(expr: &Expression) -> Option<bool> {
    let ExpressionKind::FunctionCall {
        name,
        args,
        distinct: false,
    } = &expr.kind
    else {
        return None;
    };
    if args.len() != 1 || name.segments.len() != 1 {
        return None;
    }
    match name.segments[0].name.to_ascii_lowercase().as_str() {
        "startnode" => Some(true),
        "endnode" => Some(false),
        _ => None,
    }
}

/// Hoist every `startNode(x)` / `endNode(x)` in `where_` whose argument
/// reads only variables bound before the `MATCH` onto `plan`, the `MATCH`'s
/// input, so each is looked up once per input row instead of once per
/// pattern match (IC14 compares the ends of a path relationship with the
/// nodes of a pattern comprehension). The hoisted columns are pushed to
/// `introduced`: the caller takes them out of scope once the `WHERE` has
/// read them, so `WITH *` / `RETURN *` do not see them.
///
/// 3.7: `startNode(r).key` hoists the property value rather than the node,
/// so each match row carries a scalar instead of a copy of the node, and
/// within one `WHERE` the same call on the same variable (`startNode(r)`,
/// `startNode(r).id`) is looked up once and shared
/// (`NAMIDB_ENDPOINT_VALUE_HOIST=0` hoists every call as a node, as before).
pub(super) fn hoist_bound_endpoints(
    where_: &mut Expression,
    plan: LogicalPlan,
    ctx: &mut LowerCtx,
    introduced: &mut Vec<String>,
) -> Result<LogicalPlan, LowerError> {
    let mut shared = Vec::new();
    hoist_bound_endpoints_shared(where_, plan, ctx, introduced, &mut shared)
}

thread_local! {
    static ENDPOINT_VALUE_TEST_SWITCH: std::cell::Cell<Option<bool>> =
        const { std::cell::Cell::new(None) };
}

/// Override `NAMIDB_ENDPOINT_VALUE_HOIST` on the CURRENT thread (`None`
/// restores the process setting). For differential tests.
pub fn set_endpoint_value_hoist_for_tests(on: Option<bool>) {
    ENDPOINT_VALUE_TEST_SWITCH.with(|cell| cell.set(on));
}

fn endpoint_value_hoist() -> bool {
    static PROCESS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    ENDPOINT_VALUE_TEST_SWITCH
        .with(std::cell::Cell::get)
        .unwrap_or_else(|| {
            *PROCESS.get_or_init(|| {
                std::env::var("NAMIDB_ENDPOINT_VALUE_HOIST")
                    .map(|raw| {
                        !matches!(
                            raw.trim().to_ascii_lowercase().as_str(),
                            "0" | "false" | "off" | "no"
                        )
                    })
                    .unwrap_or(true)
            })
        })
}

/// `startNode(x)` / `endNode(x)` with `x` reading only bound variables:
/// `Some((start, sharing key))`, the key set when `x` is a plain variable
/// (the same call then always reads the same value within one `WHERE`).
fn bound_endpoint_call(expr: &Expression, ctx: &LowerCtx) -> Option<(bool, Option<String>)> {
    let start = endpoint_call(expr)?;
    let ExpressionKind::FunctionCall { args, .. } = &expr.kind else {
        unreachable!("checked")
    };
    let bound = !hoistable(&args[0])
        && crate::optimize::expression_aliases(&args[0])
            .iter()
            .all(|a| ctx.bindings.contains(a));
    if !bound {
        return None;
    }
    let key = match &args[0].kind {
        ExpressionKind::Variable(v) => {
            Some(format!("{}({})", if start { "s" } else { "e" }, v.name))
        }
        _ => None,
    };
    Some((start, key))
}

fn hoist_bound_endpoints_shared(
    where_: &mut Expression,
    mut plan: LogicalPlan,
    ctx: &mut LowerCtx,
    introduced: &mut Vec<String>,
    shared: &mut Vec<(String, String)>,
) -> Result<LogicalPlan, LowerError> {
    let value_hoist = endpoint_value_hoist();
    if value_hoist {
        if let ExpressionKind::Property(p) = &where_.kind {
            if let Some((start, key)) = bound_endpoint_call(&p.target, ctx) {
                let key = key.map(|k| format!("{k}.{}", p.key.name));
                if let Some((_, alias)) = shared.iter().find(|(k, _)| Some(k) == key.as_ref()) {
                    *where_ = var(alias, where_.span);
                    return Ok(plan);
                }
                let span = where_.span;
                let ExpressionKind::FunctionCall { args, .. } = &p.target.kind else {
                    unreachable!("checked")
                };
                let arg = args[0].clone();
                let property_key = p.key.clone();
                let imports: Vec<String> = crate::optimize::expression_aliases(&arg)
                    .into_iter()
                    .filter(|a| ctx.bindings.contains(a))
                    .collect();
                let node_alias = fresh_name(ctx, "end");
                let value_alias = fresh_name(ctx, "endv");
                let id_fn = if start { " startnodeid" } else { " endnodeid" };
                let lookup = LogicalPlan::NodeById {
                    input: Box::new(LogicalPlan::Argument { bindings: imports }),
                    label: None,
                    alias: node_alias.clone(),
                    id: Expression {
                        kind: ExpressionKind::FunctionCall {
                            name: ast::QualifiedName {
                                segments: vec![ast::Identifier::new(id_fn, span)],
                                span,
                            },
                            args: vec![arg],
                            distinct: false,
                        },
                        span,
                    },
                };
                // Only the value leaves the subplan: the node is read for it
                // and dropped. A missing node finds no row and pads null, as
                // `null.key` is null.
                let subplan = LogicalPlan::Project {
                    input: Box::new(lookup),
                    items: vec![ProjectionItem {
                        expression: Expression {
                            kind: ExpressionKind::Property(Box::new(ast::PropertyAccess {
                                target: var(&node_alias, span),
                                key: property_key,
                                span,
                            })),
                            span,
                        },
                        alias: value_alias.clone(),
                    }],
                    distinct: false,
                    discard_input_bindings: true,
                };
                plan = LogicalPlan::Apply {
                    input: Box::new(plan),
                    subplan: Box::new(subplan),
                    optional: Some(vec![value_alias.clone()]),
                };
                ctx.bindings.insert(value_alias.clone());
                introduced.push(value_alias.clone());
                if let Some(key) = key {
                    shared.push((key, value_alias.clone()));
                }
                *where_ = var(&value_alias, span);
                return Ok(plan);
            }
        }
    }
    if let Some((_, key)) = bound_endpoint_call(where_, ctx) {
        if value_hoist {
            if let Some((_, alias)) = shared.iter().find(|(k, _)| Some(k) == key.as_ref()) {
                *where_ = var(alias, where_.span);
                return Ok(plan);
            }
        }
        plan = hoist_subqueries(where_, plan, ctx, introduced)?;
        if let (true, Some(key), ExpressionKind::Variable(v)) = (value_hoist, key, &where_.kind) {
            shared.push((key, v.name.clone()));
        }
        return Ok(plan);
    }
    use ExpressionKind as K;
    let mut children: Vec<&mut Expression> = Vec::new();
    match &mut where_.kind {
        K::Property(p) => children.push(&mut p.target),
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
        K::List(items) => children.extend(items.iter_mut()),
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
        _ => {}
    }
    for child in children {
        plan = hoist_bound_endpoints_shared(child, plan, ctx, introduced, shared)?;
    }
    Ok(plan)
}

/// `true` when a graph form occurs anywhere in `expr`, loop bodies
/// included.
fn contains_graph_expression(expr: &Expression) -> bool {
    let mut found = false;
    ast::visit_expression_tree(expr, &mut |e| {
        found |= is_graph_expression(e);
    });
    found
}

/// `true` when `expr` names an aggregate function anywhere.
fn contains_aggregate(expr: &Expression) -> bool {
    let mut found = false;
    ast::visit_expression_tree(expr, &mut |e| {
        if let ExpressionKind::FunctionCall { name, .. } = &e.kind {
            found |= matches!(
                name.joined().to_ascii_lowercase().as_str(),
                "count"
                    | "sum"
                    | "avg"
                    | "min"
                    | "max"
                    | "collect"
                    | "stdev"
                    | "stdevp"
                    | "percentilecont"
                    | "percentiledisc"
            );
        }
    });
    found
}

/// A list comprehension whose body reads the graph, rewritten by
/// [`hoist_comprehension`]. Its list must not aggregate: the rewrite
/// evaluates the list before the projection's aggregation.
fn rewritable_comprehension(lc: &ast::ListComprehension) -> bool {
    let body_reads_graph = lc.predicate.as_ref().is_some_and(contains_graph_expression)
        || lc
            .projection
            .as_ref()
            .is_some_and(contains_graph_expression);
    body_reads_graph && !contains_aggregate(&lc.list)
}

fn rewritable_quantifier(q: &ast::Quantifier) -> bool {
    contains_graph_expression(&q.predicate) && !contains_aggregate(&q.list)
}

fn hoistable(expr: &Expression) -> bool {
    use ExpressionKind as K;
    match &expr.kind {
        K::Subquery(_) | K::Exists(_) | K::ExistsSubquery(_) | K::PatternComprehension(_) => true,
        K::ListComprehension(lc) => hoistable(&lc.list) || rewritable_comprehension(lc),
        K::Quantifier(q) => hoistable(&q.list) || rewritable_quantifier(q),
        K::Reduce(r) => hoistable(&r.init) || hoistable(&r.list),
        K::Property(p) => hoistable(&p.target),
        K::Index { target, index } => hoistable(target) || hoistable(index),
        K::Range { target, from, to } => {
            hoistable(target) || [from, to].into_iter().flatten().any(|e| hoistable(e))
        }
        K::Unary { expr, .. } | K::IsNull { expr, .. } => hoistable(expr),
        K::Binary { left, right, .. } => hoistable(left) || hoistable(right),
        K::In { item, list } => hoistable(item) || hoistable(list),
        K::StringTest {
            target, pattern, ..
        } => hoistable(target) || hoistable(pattern),
        K::FunctionCall { args, .. } => endpoint_call(expr).is_some() || args.iter().any(hoistable),
        K::Case {
            scrutinee,
            branches,
            otherwise,
        } => {
            scrutinee.as_deref().is_some_and(hoistable)
                || branches
                    .iter()
                    .any(|b| hoistable(&b.when) || hoistable(&b.then))
                || otherwise.as_deref().is_some_and(hoistable)
        }
        K::List(items) => items.iter().any(hoistable),
        K::Map(m) => m.entries.iter().any(|(_, v)| hoistable(v)),
        K::Variable(_) | K::Parameter(_) | K::Literal(_) | K::Star => false,
    }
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
    let span = expr.span;
    // 3.8: `size([pattern | e])` / `size(COLLECT { … RETURN e })` is the
    // number of rows the body yields: count them instead of building a list
    // per outer row only to measure it (`e` is still evaluated per row by
    // the COUNT body, so its errors stay).
    if let Some(count) = size_as_count(expr, ctx) {
        *expr = count;
    }
    let as_subquery = match &expr.kind {
        K::Subquery(sq) => Some((**sq).clone()),
        // `EXISTS(pattern)`, a bare pattern predicate and `EXISTS { … }`
        // outside a WHERE conjunct (`RETURN NOT (a)--(b) AS isNew`,
        // `WHERE x OR (a)--(b)`): a count of at most one match, compared
        // with zero.
        K::Exists(element) => Some(exists_as_count(
            ast::MatchClause {
                optional: false,
                patterns: vec![ast::PatternPart {
                    binding: None,
                    element: (**element).clone(),
                    span: element.span,
                    shortest_path: None,
                }],
                where_: None,
                span,
            },
            span,
        )),
        K::ExistsSubquery(mc) => Some(exists_as_count((**mc).clone(), span)),
        // A pattern comprehension that is not a whole projection item (those
        // become a `PatternList`): `COLLECT { MATCH p WHERE w RETURN e }`.
        K::PatternComprehension(pc) => Some(pattern_comprehension_as_collect(pc, ctx)),
        _ => None,
    };
    if let Some(start) = endpoint_call(expr) {
        // `startNode(r)`: a `NodeById` of `r`'s start node, correlated on
        // the variables `r` reads; a null or non-relationship argument
        // finds nothing and pads null.
        let K::FunctionCall { args, .. } = &mut expr.kind else {
            unreachable!("checked")
        };
        if hoistable(&args[0]) {
            plan = hoist_subqueries(&mut args[0], plan, ctx, introduced)?;
        }
        let arg = args[0].clone();
        let imports: Vec<String> = crate::optimize::expression_aliases(&arg)
            .into_iter()
            .filter(|a| ctx.bindings.contains(a))
            .collect();
        let alias = fresh_name(ctx, "end");
        let id_fn = if start { " startnodeid" } else { " endnodeid" };
        let subplan = LogicalPlan::NodeById {
            input: Box::new(LogicalPlan::Argument { bindings: imports }),
            label: None,
            alias: alias.clone(),
            id: Expression {
                kind: K::FunctionCall {
                    name: ast::QualifiedName {
                        segments: vec![ast::Identifier::new(id_fn, span)],
                        span,
                    },
                    args: vec![arg],
                    distinct: false,
                },
                span,
            },
        };
        plan = LogicalPlan::Apply {
            input: Box::new(plan),
            subplan: Box::new(subplan),
            optional: Some(vec![alias.clone()]),
        };
        ctx.bindings.insert(alias.clone());
        introduced.push(alias.clone());
        *expr = var(&alias, span);
        return Ok(plan);
    }
    if let Some(sq) = as_subquery {
        let is_exists = matches!(expr.kind, K::Exists(_) | K::ExistsSubquery(_));
        let (subplan, alias, replacement) = lower_subquery_expression(&sq, ctx)?;
        plan = LogicalPlan::Apply {
            input: Box::new(plan),
            subplan: Box::new(subplan),
            optional: None,
        };
        ctx.bindings.insert(alias.clone());
        introduced.push(alias);
        *expr = if is_exists {
            Expression {
                kind: K::Binary {
                    op: BinaryOp::Gt,
                    left: Box::new(replacement),
                    right: Box::new(Expression {
                        kind: K::Literal(Literal::Integer(0)),
                        span,
                    }),
                },
                span,
            }
        } else {
            replacement
        };
        return Ok(plan);
    }
    if let K::Quantifier(q) = &expr.kind {
        if rewritable_quantifier(q) {
            // `kind(x IN L WHERE P)` is `kind(b IN [x IN L | P] WHERE b)`: a
            // quantifier depends only on its predicate's values, so compute
            // them with the comprehension rewrite below.
            let b = fresh_name(ctx, "qb");
            let rewritten = Expression {
                kind: K::Quantifier(Box::new(ast::Quantifier {
                    kind: q.kind,
                    variable: ast::Identifier::new(b.clone(), span),
                    list: Expression {
                        kind: K::ListComprehension(Box::new(ast::ListComprehension {
                            variable: q.variable.clone(),
                            list: q.list.clone(),
                            predicate: None,
                            projection: Some(q.predicate.clone()),
                            span,
                        })),
                        span,
                    },
                    predicate: var(&b, span),
                    span,
                })),
                span,
            };
            *expr = rewritten;
            let K::Quantifier(q) = &mut expr.kind else {
                unreachable!("just built")
            };
            return hoist_subqueries(&mut q.list, plan, ctx, introduced);
        }
    }
    if let K::ListComprehension(lc) = &mut expr.kind {
        if rewritable_comprehension(lc) {
            return hoist_comprehension(expr, plan, ctx, introduced);
        }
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

/// `size(<pattern comprehension>)` or `size(COLLECT { … RETURN e })` as
/// the equivalent `COUNT { … }` (see [`hoist_subqueries`]); `None` for
/// anything else. A COLLECT whose RETURN is not one column keeps its own
/// error.
fn size_as_count(expr: &Expression, ctx: &mut LowerCtx) -> Option<Expression> {
    use ExpressionKind as K;
    let K::FunctionCall {
        name,
        args,
        distinct: false,
    } = &expr.kind
    else {
        return None;
    };
    if !name.joined().eq_ignore_ascii_case("size") {
        return None;
    }
    let [arg] = args.as_slice() else {
        return None;
    };
    let query = match &arg.kind {
        K::PatternComprehension(pc) => pattern_comprehension_as_collect(pc, ctx).query,
        K::Subquery(sq) if sq.kind == ast::SubqueryKind::Collect => {
            let one_column = sq.query.tail.is_empty()
                && matches!(sq.query.head.clauses.last(), Some(Clause::Return(r))
                    if r.items.len() == 1
                        && !matches!(r.items[0].expression.kind, K::Star));
            if !one_column {
                return None;
            }
            sq.query.clone()
        }
        _ => return None,
    };
    Some(Expression {
        kind: K::Subquery(Box::new(ast::SubqueryExpression {
            kind: ast::SubqueryKind::Count,
            query,
            span: arg.span,
        })),
        span: expr.span,
    })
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

fn single_query(clauses: Vec<Clause>, span: SourceSpan) -> ast::Query {
    ast::Query {
        head: ast::SingleQuery { clauses, span },
        tail: Vec::new(),
        explain: false,
        explain_verbose: false,
        explain_raw: false,
        span,
    }
}

fn return_one(
    expression: Expression,
    alias: String,
    limit: Option<i64>,
    span: SourceSpan,
) -> Clause {
    Clause::Return(ReturnClause {
        distinct: false,
        items: vec![AstProjectionItem {
            expression,
            alias: Some(ast::Identifier::new(alias, span)),
            span,
        }],
        order_by: Vec::new(),
        skip: None,
        limit: limit.map(|n| Expression {
            kind: ExpressionKind::Literal(Literal::Integer(n)),
            span,
        }),
        span,
    })
}

/// `EXISTS { MATCH … }` as `COUNT { MATCH … RETURN 1 LIMIT 1 }`: the count
/// is 1 when a match exists, and the subquery stops at the first one.
fn exists_as_count(mc: ast::MatchClause, span: SourceSpan) -> ast::SubqueryExpression {
    let one = Expression {
        kind: ExpressionKind::Literal(Literal::Integer(1)),
        span,
    };
    ast::SubqueryExpression {
        kind: ast::SubqueryKind::Count,
        query: single_query(
            vec![
                Clause::Match(mc),
                return_one(one, " one".to_string(), Some(1), span),
            ],
            span,
        ),
        span,
    }
}

/// `[p = (a)-->(b) WHERE w | e]` as `COLLECT { MATCH p = (a)-->(b) WHERE w
/// RETURN e }`: one element per match.
fn pattern_comprehension_as_collect(
    pc: &ast::PatternComprehension,
    ctx: &mut LowerCtx,
) -> ast::SubqueryExpression {
    let span = pc.span;
    let mc = ast::MatchClause {
        optional: false,
        patterns: vec![ast::PatternPart {
            binding: pc.binding.clone(),
            element: pc.pattern.clone(),
            span: pc.pattern.span,
            shortest_path: None,
        }],
        where_: pc.predicate.clone(),
        span,
    };
    let value = fresh_name(ctx, "pv");
    ast::SubqueryExpression {
        kind: ast::SubqueryKind::Collect,
        query: single_query(
            vec![
                Clause::Match(mc),
                return_one(pc.projection.clone(), value, None, span),
            ],
            span,
        ),
        span,
    }
}

/// Hoist a list comprehension whose body reads the graph,
/// `[x IN L WHERE P | E]`, as a correlated subquery over the elements:
///
/// ```text
/// CASE WHEN l IS NULL THEN NULL
///      ELSE COLLECT { UNWIND l AS x WITH * WHERE P RETURN E } END
/// ```
///
/// where `l` is a fresh column holding `L`, computed once per row. UNWIND
/// keeps the list's order and duplicates and the subquery keeps its rows'
/// order, so the result is the comprehension's element for element. The
/// subquery does not import an outer `x`: the comprehension variable
/// shadows it.
fn hoist_comprehension(
    expr: &mut Expression,
    mut plan: LogicalPlan,
    ctx: &mut LowerCtx,
    introduced: &mut Vec<String>,
) -> Result<LogicalPlan, LowerError> {
    use ExpressionKind as K;
    let span = expr.span;
    let K::ListComprehension(lc) = &mut expr.kind else {
        unreachable!("caller checked the kind")
    };
    if hoistable(&lc.list) {
        plan = hoist_subqueries(&mut lc.list, plan, ctx, introduced)?;
    }
    let list_column = fresh_name(ctx, "lcl");
    plan = LogicalPlan::Project {
        input: Box::new(plan),
        items: vec![ProjectionItem {
            expression: lc.list.clone(),
            alias: list_column.clone(),
        }],
        distinct: false,
        discard_input_bindings: false,
    };
    ctx.bindings.insert(list_column.clone());
    introduced.push(list_column.clone());

    let element = lc.variable.clone();
    let mut clauses = vec![Clause::Unwind(UnwindClause {
        list: var(&list_column, span),
        alias: element.clone(),
        span,
    })];
    if let Some(predicate) = &lc.predicate {
        clauses.push(Clause::With(WithClause {
            distinct: false,
            items: vec![AstProjectionItem {
                expression: Expression {
                    kind: K::Star,
                    span,
                },
                alias: None,
                span,
            }],
            order_by: Vec::new(),
            skip: None,
            limit: None,
            where_: Some(predicate.clone()),
            span,
        }));
    }
    let projection = lc
        .projection
        .clone()
        .unwrap_or_else(|| var(&element.name, span));
    let value = fresh_name(ctx, "lcv");
    clauses.push(return_one(projection, value, None, span));
    let sq = ast::SubqueryExpression {
        kind: ast::SubqueryKind::Collect,
        query: single_query(clauses, span),
        span,
    };
    let (mut subplan, column, replacement) =
        lower_subquery_expression_excluding(&sq, ctx, std::slice::from_ref(&element.name))?;
    // 3.7: only the UNWIND reads the list column inside the subquery; the
    // `WITH *` above it must not carry the whole list on every element's
    // row (quadratic in the list's length), so the UNWIND can take it out.
    drop_list_column_copy(&mut subplan, &list_column);
    plan = LogicalPlan::Apply {
        input: Box::new(plan),
        subplan: Box::new(subplan),
        optional: None,
    };
    ctx.bindings.insert(column.clone());
    introduced.push(column);
    *expr = Expression {
        kind: K::Case {
            scrutinee: None,
            branches: vec![ast::CaseBranch {
                when: Expression {
                    kind: K::IsNull {
                        expr: Box::new(var(&list_column, span)),
                        negated: false,
                    },
                    span,
                },
                then: Expression {
                    kind: K::Literal(Literal::Null),
                    span,
                },
                span,
            }],
            otherwise: Some(Box::new(replacement)),
        },
        span,
    };
    Ok(plan)
}

/// Remove the `list_column = list_column` item of every row-replacing
/// projection in `plan`: the hoisted comprehension's `WITH *` copies its
/// fresh list column, which nothing but the UNWIND below it reads.
fn drop_list_column_copy(plan: &mut LogicalPlan, list_column: &str) {
    if let LogicalPlan::Project {
        items,
        discard_input_bindings: true,
        distinct: false,
        ..
    } = plan
    {
        items.retain(|item| {
            !(item.alias == list_column
                && matches!(&item.expression.kind,
                    ExpressionKind::Variable(ident) if ident.name == list_column))
        });
    }
    for child in plan.children_mut() {
        drop_list_column_copy(child, list_column);
    }
}

/// Lower one subquery expression to `(subplan, column, replacement)`: the
/// correlated subplan producing exactly one row with `column`, and the
/// expression that takes the subquery's place in the outer expression.
fn lower_subquery_expression(
    sq: &ast::SubqueryExpression,
    ctx: &mut LowerCtx,
) -> Result<(LogicalPlan, String, Expression), LowerError> {
    lower_subquery_expression_excluding(sq, ctx, &[])
}

/// [`lower_subquery_expression`] that does not import the outer variables
/// named in `exclude` (the body binds its own).
fn lower_subquery_expression_excluding(
    sq: &ast::SubqueryExpression,
    ctx: &mut LowerCtx,
    exclude: &[String],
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
        .filter(|b| !exclude.contains(*b))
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

// ───────────── 3.8: the remaining positions of subquery expressions ─────────────

/// The pattern property-map values of `element` (node and relationship
/// maps written inline), mutable.
fn element_property_values(element: &mut PatternElement) -> Vec<&mut Expression> {
    fn map_values(props: &mut Option<PatternProperties>) -> Vec<&mut Expression> {
        match props {
            Some(PatternProperties::Literal(m)) => m.entries.iter_mut().map(|(_, v)| v).collect(),
            _ => Vec::new(),
        }
    }
    let mut out = map_values(&mut element.head.properties);
    for (rel, node) in element.chain.iter_mut() {
        out.extend(map_values(&mut rel.properties));
        out.extend(map_values(&mut node.properties));
    }
    out
}

/// The variables a pattern binds that are not in scope yet.
fn new_pattern_bindings(parts: &[PatternPart], ctx: &LowerCtx) -> BTreeSet<String> {
    let mut out = BTreeSet::new();
    for part in parts {
        let element = &part.element;
        let names = std::iter::once(&part.binding)
            .chain(std::iter::once(&element.head.binding))
            .chain(
                element
                    .chain
                    .iter()
                    .flat_map(|(rel, node)| [&rel.binding, &node.binding]),
            );
        for name in names.flatten() {
            if !ctx.bindings.contains(&name.name) {
                out.insert(name.name.clone());
            }
        }
    }
    out
}

/// Hoist the subqueries of `value` over `plan` (as [`hoist_subqueries`]),
/// refusing a value that reads one of `new`, the variables the clause
/// itself introduces: they do not exist yet where the subquery runs.
fn hoist_clause_value(
    value: &mut Expression,
    plan: LogicalPlan,
    ctx: &mut LowerCtx,
    introduced: &mut Vec<String>,
    new: &BTreeSet<String>,
    what: &str,
) -> Result<LogicalPlan, LowerError> {
    if !contains_hoistable_subquery(value) {
        return Ok(plan);
    }
    if let Some(name) = crate::optimize::expression_aliases(value)
        .into_iter()
        .find(|name| new.contains(name))
    {
        return Err(LowerError::new(
            LowerErrorKind::UnsupportedFeature,
            format!(
                "a pattern comprehension or COUNT / COLLECT / EXISTS subquery in {what} \
                 cannot read `{name}`, which the same clause introduces; compute the value \
                 in a WITH after the clause and SET it"
            ),
            value.span,
        ));
    }
    hoist_subqueries(value, plan, ctx, introduced)
}

/// 3.8: CREATE whose property maps hold pattern comprehensions or
/// COUNT / COLLECT / EXISTS subqueries: they run over the input, before
/// the CREATE writes (a clause does not see its own writes).
pub(super) fn lower_create_hoisting(
    c: &ast::CreateClause,
    input: LogicalPlan,
    ctx: &mut LowerCtx,
) -> Result<LogicalPlan, LowerError> {
    let has = c.patterns.iter().any(|part| {
        let mut element = part.element.clone();
        element_property_values(&mut element)
            .into_iter()
            .any(|v| contains_hoistable_subquery(v))
    });
    if !has {
        return lower_create(c, input, ctx);
    }
    let new = new_pattern_bindings(&c.patterns, ctx);
    let mut c = c.clone();
    let mut introduced = Vec::new();
    let mut plan = input;
    for part in c.patterns.iter_mut() {
        for value in element_property_values(&mut part.element) {
            plan = hoist_clause_value(
                value,
                plan,
                ctx,
                &mut introduced,
                &new,
                "a CREATE property map",
            )?;
        }
    }
    let plan = lower_create(&c, plan, ctx)?;
    for name in introduced {
        ctx.bindings.remove(&name);
    }
    Ok(plan)
}

/// 3.8: MERGE whose pattern property maps or ON CREATE / ON MATCH SET
/// values hold pattern comprehensions or subqueries: they run over the
/// input, before the MERGE (so they may read only variables bound before
/// it).
pub(super) fn lower_merge_hoisting(
    m: &ast::MergeClause,
    input: LogicalPlan,
    ctx: &mut LowerCtx,
) -> Result<LogicalPlan, LowerError> {
    let mut probe = m.pattern.element.clone();
    let in_pattern = element_property_values(&mut probe)
        .into_iter()
        .any(|v| contains_hoistable_subquery(v));
    let in_actions = m
        .actions
        .iter()
        .flat_map(|a| a.sets.iter())
        .any(|item| match item {
            ast::SetItem::Property { value, .. }
            | ast::SetItem::Replace { value, .. }
            | ast::SetItem::Merge { value, .. } => contains_hoistable_subquery(value),
            ast::SetItem::Labels { .. } => false,
        });
    if !in_pattern && !in_actions {
        return lower_merge(m, input, ctx);
    }
    let new = new_pattern_bindings(std::slice::from_ref(&m.pattern), ctx);
    let mut m = m.clone();
    let mut introduced = Vec::new();
    let mut plan = input;
    for value in element_property_values(&mut m.pattern.element) {
        plan = hoist_clause_value(
            value,
            plan,
            ctx,
            &mut introduced,
            &new,
            "a MERGE property map",
        )?;
    }
    for action in m.actions.iter_mut() {
        for item in action.sets.iter_mut() {
            match item {
                ast::SetItem::Property { value, .. }
                | ast::SetItem::Replace { value, .. }
                | ast::SetItem::Merge { value, .. } => {
                    plan = hoist_clause_value(
                        value,
                        plan,
                        ctx,
                        &mut introduced,
                        &new,
                        "MERGE ON CREATE / ON MATCH SET",
                    )?;
                }
                ast::SetItem::Labels { .. } => {}
            }
        }
    }
    let plan = lower_merge(&m, plan, ctx)?;
    for name in introduced {
        ctx.bindings.remove(&name);
    }
    Ok(plan)
}

/// 3.8: the list of a FOREACH holding a pattern comprehension or a
/// subquery.
pub(super) fn lower_foreach_hoisting(
    fe: &ast::ForeachClause,
    input: LogicalPlan,
    ctx: &mut LowerCtx,
) -> Result<LogicalPlan, LowerError> {
    if !contains_hoistable_subquery(&fe.list) {
        return lower_foreach(fe, input, ctx);
    }
    let mut fe = fe.clone();
    let mut introduced = Vec::new();
    let input = hoist_subqueries(&mut fe.list, input, ctx, &mut introduced)?;
    let plan = lower_foreach(&fe, input, ctx)?;
    for name in introduced {
        ctx.bindings.remove(&name);
    }
    Ok(plan)
}

/// Whether a CALL's arguments need hoisting (3.8).
pub(super) fn call_args_hoistable(c: &ast::CallClause) -> bool {
    c.args.iter().any(contains_hoistable_subquery)
}

/// 3.8: `CALL proc(<args holding a pattern comprehension or subquery>)
/// YIELD …`. The subqueries run over `input` (the one empty row for a
/// leading CALL), the procedure then runs once per distinct argument tuple
/// (`exec::procedure_apply`), and a projection drops the hoisted columns
/// again (a CALL can end the statement).
pub(super) fn lower_call_hoisting(
    c: &ast::CallClause,
    input: Option<LogicalPlan>,
    ctx: &mut LowerCtx,
) -> Result<LogicalPlan, LowerError> {
    if c.yield_items.is_empty() {
        return Err(LowerError::new(
            LowerErrorKind::InvalidPattern,
            "a CALL whose arguments hold a pattern comprehension or a subquery must \
             name its columns with YIELD",
            c.span,
        ));
    }
    let outer: Vec<String> = ctx.bindings.iter().cloned().collect();
    let mut c = c.clone();
    let mut introduced = Vec::new();
    let mut plan = input.unwrap_or(LogicalPlan::Empty);
    for arg in c.args.iter_mut() {
        if contains_hoistable_subquery(arg) {
            plan = hoist_subqueries(arg, plan, ctx, &mut introduced)?;
        }
    }
    for arg in &c.args {
        check_expression_bindings(arg, ctx)?;
    }
    let call = lower_call_procedure(&c, ctx)?;
    let applied = LogicalPlan::Apply {
        input: Box::new(plan),
        subplan: Box::new(call),
        optional: None,
    };
    let mut plan = yield_where(&c, applied, ctx)?;
    for name in &introduced {
        ctx.bindings.remove(name);
    }
    // Keep what was in scope before the CALL, then the YIELD columns in
    // clause order.
    let mut keep: Vec<String> = outer
        .into_iter()
        .filter(|b| !introduced.contains(b))
        .collect();
    for y in &c.yield_items {
        let name = y.binding_name().to_string();
        if !keep.contains(&name) {
            keep.push(name);
        }
    }
    plan = LogicalPlan::Project {
        input: Box::new(plan),
        items: keep
            .into_iter()
            .map(|name| ProjectionItem {
                expression: var(&name, c.span),
                alias: name,
            })
            .collect(),
        distinct: false,
        discard_input_bindings: true,
    };
    Ok(plan)
}

/// 3.8: an inline MATCH property map whose value holds a pattern
/// comprehension or a subquery, `(n {k: <value>})`, is the conjunct
/// `n.k = <value>` of the clause's WHERE (an anonymous element gets an
/// internal name). The WHERE hoists it like any other conjunct, after the
/// pattern, so the value may read variables the pattern binds. A
/// variable-length relationship's map constrains every hop and stays.
/// `None` when nothing needs to move.
pub(super) fn move_hoistable_inline_properties(
    m: &MatchClause,
    ctx: &mut LowerCtx,
) -> Option<MatchClause> {
    fn takes(props: &Option<PatternProperties>) -> bool {
        matches!(props, Some(PatternProperties::Literal(map))
            if map.entries.iter().any(|(_, v)| contains_hoistable_subquery(v)))
    }
    let wanted = m.patterns.iter().any(|part| {
        part.shortest_path.is_none()
            && (takes(&part.element.head.properties)
                || part.element.chain.iter().any(|(rel, node)| {
                    (rel.length.is_none() && takes(&rel.properties)) || takes(&node.properties)
                }))
    });
    if !wanted {
        return None;
    }
    let mut m = m.clone();
    let mut terms: Vec<Expression> = Vec::new();
    fn move_out(
        binding: &mut Option<ast::Identifier>,
        props: &mut Option<PatternProperties>,
        span: SourceSpan,
        ctx: &mut LowerCtx,
        terms: &mut Vec<Expression>,
    ) {
        let Some(PatternProperties::Literal(map)) = props else {
            return;
        };
        if !map
            .entries
            .iter()
            .any(|(_, v)| contains_hoistable_subquery(v))
        {
            return;
        }
        if binding.is_none() {
            // `__anon…` names stay out of `RETURN *` and `CALL (*)`.
            let name = loop {
                let n = ctx.anon_counter;
                ctx.anon_counter += 1;
                let name = format!("__anonm{n}");
                if !ctx.bindings.contains(&name) {
                    break name;
                }
            };
            *binding = Some(ast::Identifier::new(name, span));
        }
        let name = binding.clone().expect("named above");
        let (moved, kept): (Vec<_>, Vec<_>) = std::mem::take(&mut map.entries)
            .into_iter()
            .partition(|(_, v)| contains_hoistable_subquery(v));
        map.entries = kept;
        for (key, value) in moved {
            terms.push(Expression {
                span: value.span,
                kind: ExpressionKind::Binary {
                    op: BinaryOp::Eq,
                    left: Box::new(Expression {
                        span: key.span,
                        kind: ExpressionKind::Property(Box::new(ast::PropertyAccess {
                            target: var(&name.name, key.span),
                            key: key.clone(),
                            span: key.span,
                        })),
                    }),
                    right: Box::new(value),
                },
            });
        }
        if map.entries.is_empty() {
            *props = None;
        }
    }
    for part in m.patterns.iter_mut().filter(|p| p.shortest_path.is_none()) {
        let head = &mut part.element.head;
        move_out(
            &mut head.binding,
            &mut head.properties,
            head.span,
            ctx,
            &mut terms,
        );
        for (rel, node) in part.element.chain.iter_mut() {
            if rel.length.is_none() {
                move_out(
                    &mut rel.binding,
                    &mut rel.properties,
                    rel.span,
                    ctx,
                    &mut terms,
                );
            }
            move_out(
                &mut node.binding,
                &mut node.properties,
                node.span,
                ctx,
                &mut terms,
            );
        }
    }
    if let Some(w) = m.where_.take() {
        terms.insert(0, w);
    }
    m.where_ = rebuild_and_chain(terms);
    Some(m)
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

/// [`in_transactions_imports`] that also knows the statement's prefix (the
/// clauses before the CALL): `CALL (*) { … } IN TRANSACTIONS` (3.8) imports
/// the prefix's variables that its body names.
pub fn in_transactions_imports_in(
    prefix: &[Clause],
    call: &ast::CallSubqueryClause,
) -> Result<Vec<String>, LowerError> {
    if !call.import_all {
        return Ok(in_transactions_imports(call));
    }
    let outer = bindings_after_clauses(prefix)?;
    Ok(call_all_imports_after(&call.query, &outer))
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
        optional: false,
        import_all: call.import_all,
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
    // A unit body: each batch row is kept once and the body's variables
    // stay local to it (rQ13-2), as for the plain `CALL { body }`.
    let subplan = if subplan.contains_write() {
        super::unit_call_body(subplan)
    } else {
        subplan
    };
    Ok(LogicalPlan::DiscardResult {
        input: Box::new(LogicalPlan::Apply {
            input: Box::new(plan),
            subplan: Box::new(subplan),
            optional: None,
        }),
    })
}
