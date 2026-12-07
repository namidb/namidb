//! Projection pushdown / column pruning (RFC-015 §3).
//!
//! Analyses the plan top-down to compute, per alias, the set of
//! property keys actually accessed. Walks back bottom-up to annotate
//! each `NodeScan` with `projection = Some(cols)` when the bindings
//! for that alias are referenced ONLY via `Property(alias, key)`. When
//! a bare `Variable(alias)` appears anywhere (e.g. `RETURN a`), the
//! alias falls back to `RequiredProps::All` and the NodeScan keeps
//! `projection = None` (storage reads every declared column).
//!
//! Idempotent: re-running on a plan that already has projections
//! produces the same result.

use std::collections::{BTreeMap, BTreeSet};

use crate::parser::ast::{
    CaseBranch, Expression, ExpressionKind, MapLiteral, NodePattern, PatternElement,
    PatternProperties, RelationshipPattern, UnaryOp,
};
use crate::plan::logical::{
    AggregateExpr, CreateElement, LogicalPlan, ProcNodeProjection, RemoveOp, SetOp,
};

/// Required-properties tracker for a single alias.
#[derive(Clone, Debug, PartialEq, Eq)]
enum RequiredProps {
    /// Specific set of property keys accessed (`alias.key`).
    Set(BTreeSet<String>),
    /// At least one expression accessed the binding as a whole
    /// (`Variable(alias)`), so every column must survive.
    All,
}

impl RequiredProps {
    fn add_key(&mut self, key: &str) {
        if let Self::Set(s) = self {
            s.insert(key.to_string());
        }
    }
}

#[derive(Default, Clone, Debug)]
struct RequiredSet {
    by_alias: BTreeMap<String, RequiredProps>,
    /// Treat a `WITH x` / `WITH x AS y` item as passing the binding on
    /// rather than reading it whole: `y`'s requirements become `x`'s
    /// (`renames`, unified after collection). Only the search-procedure
    /// projection uses this; scan projections keep the 3.5.4 rule.
    with_passthrough: bool,
    renames: Vec<(String, String)>,
    /// The statement's result projections (by address): their items reach
    /// the client, so a bare variable there is read whole.
    result_projections: std::collections::HashSet<usize>,
}

impl RequiredSet {
    fn record_property(&mut self, alias: &str, key: &str) {
        self.by_alias
            .entry(alias.to_string())
            .and_modify(|p| p.add_key(key))
            .or_insert_with(|| {
                let mut s = BTreeSet::new();
                s.insert(key.to_string());
                RequiredProps::Set(s)
            });
    }

    fn record_all(&mut self, alias: &str) {
        self.by_alias
            .entry(alias.to_string())
            .and_modify(|p| *p = RequiredProps::All)
            .or_insert(RequiredProps::All);
    }

    /// Give every alias in each `(a, b)` pair the union of both aliases'
    /// requirements, to a fixpoint (pairs can chain: `a*0..`b`*0..`c`).
    fn unify(&mut self, pairs: &[(String, String)]) {
        if pairs.is_empty() {
            return;
        }
        loop {
            let mut changed = false;
            for (a, b) in pairs {
                let merged = match (self.by_alias.get(a), self.by_alias.get(b)) {
                    (None, None) => continue,
                    (Some(x), None) | (None, Some(x)) => x.clone(),
                    (Some(RequiredProps::All), _) | (_, Some(RequiredProps::All)) => {
                        RequiredProps::All
                    }
                    (Some(RequiredProps::Set(x)), Some(RequiredProps::Set(y))) => {
                        RequiredProps::Set(x.union(y).cloned().collect())
                    }
                };
                for alias in [a, b] {
                    if self.by_alias.get(alias) != Some(&merged) {
                        self.by_alias.insert(alias.clone(), merged.clone());
                        changed = true;
                    }
                }
            }
            if !changed {
                break;
            }
        }
    }

    /// The binding is used, but only through structural columns (its id
    /// and labels), which every scan decodes regardless of the projection.
    fn record_touch(&mut self, alias: &str) {
        self.by_alias
            .entry(alias.to_string())
            .or_insert_with(|| RequiredProps::Set(BTreeSet::new()));
    }
}

/// Apply projection pushdown to `plan`. Returns a plan where every
/// `NodeScan` whose alias is referenced exclusively via PropertyAccess
/// carries `projection = Some(cols)`.
pub fn apply_projection_pushdown(plan: LogicalPlan) -> LogicalPlan {
    let required = compute_required(&plan);
    let mut plan = rewrite(plan, &required);
    annotate_procedure_projections(&mut plan);
    plan
}

/// Environment switch of the search-procedure node projection
/// (`NAMIDB_SEARCH_NODE_PROJECTION=0`: every ranked node is bound whole).
pub const NODE_PROJECTION_ENV: &str = "NAMIDB_SEARCH_NODE_PROJECTION";

/// Procedures whose `node` column is a ranked hit the executor hydrates.
fn projects_node_column(namespace: Option<&str>, name: &str) -> bool {
    matches!(
        (namespace, name),
        (Some("search"), "bm25" | "vector" | "hybrid") | (Some("db.index.vector"), "queryNodes")
    )
}

/// Set each search procedure's `node_projection` from what the statement
/// reads of its `node` binding. Recomputed from scratch on every run, so it
/// is idempotent and follows later rewrites.
fn annotate_procedure_projections(plan: &mut LogicalPlan) {
    let enabled = namidb_storage::search_query_telemetry::env_flag(NODE_PROJECTION_ENV, true);
    let req = if enabled {
        let mut req = RequiredSet {
            with_passthrough: true,
            ..Default::default()
        };
        collect_result_projections(plan, &mut req.result_projections);
        collect_from_plan(plan, &mut req);
        let mut shared = std::mem::take(&mut req.renames);
        collect_zero_hop_aliases(plan, &mut shared);
        req.unify(&shared);
        // Bindings that reach the client without a RETURN projection
        // (`CALL ... YIELD node` as the whole statement) are read whole.
        mark_streamed_procedure_bindings(plan, &mut req);
        Some(req)
    } else {
        None
    };
    set_procedure_projections(plan, req.as_ref());
}

/// The projections whose rows are the statement's result: the first
/// binding-discarding projection on every path down from the root (the
/// RETURN of each UNION branch).
fn collect_result_projections(plan: &LogicalPlan, out: &mut std::collections::HashSet<usize>) {
    match plan {
        LogicalPlan::Project {
            discard_input_bindings: true,
            ..
        } => {
            out.insert(plan as *const LogicalPlan as usize);
        }
        LogicalPlan::Aggregate { .. } | LogicalPlan::DiscardResult { .. } => {}
        other => {
            for child in other.children() {
                collect_result_projections(child, out);
            }
        }
    }
}

/// The binding of a procedure's canonical `node` column, if it is bound.
fn node_binding(yield_items: &[(String, String)]) -> Option<&str> {
    if yield_items.is_empty() {
        return Some("node");
    }
    yield_items
        .iter()
        .find(|(source, _)| source == "node")
        .map(|(_, bind)| bind.as_str())
}

/// Record `All` for the `node` bindings of every procedure whose rows reach
/// the result without passing a RETURN projection, an aggregation or a
/// result sink.
fn mark_streamed_procedure_bindings(plan: &LogicalPlan, req: &mut RequiredSet) {
    match plan {
        LogicalPlan::Project {
            discard_input_bindings: true,
            ..
        }
        | LogicalPlan::Aggregate { .. }
        | LogicalPlan::DiscardResult { .. } => {}
        LogicalPlan::CallProcedure { yield_items, .. } => {
            if let Some(binding) = node_binding(yield_items) {
                req.record_all(binding);
            }
        }
        other => {
            for child in other.children() {
                mark_streamed_procedure_bindings(child, req);
            }
        }
    }
}

fn set_procedure_projections(plan: &mut LogicalPlan, req: Option<&RequiredSet>) {
    if let LogicalPlan::CallProcedure {
        namespace,
        name,
        yield_items,
        node_projection,
        ..
    } = plan
    {
        *node_projection = match req {
            Some(req) if projects_node_column(namespace.as_deref(), name) => {
                match node_binding(yield_items) {
                    None => ProcNodeProjection::Unused,
                    Some(binding) => match req.by_alias.get(binding) {
                        None => ProcNodeProjection::Unused,
                        Some(RequiredProps::All) => ProcNodeProjection::All,
                        Some(RequiredProps::Set(keys)) if keys.is_empty() => {
                            ProcNodeProjection::Structural
                        }
                        Some(RequiredProps::Set(keys)) => {
                            ProcNodeProjection::Props(keys.iter().cloned().collect())
                        }
                    },
                }
            }
            _ => ProcNodeProjection::All,
        };
    }
    for child in plan.children_mut() {
        set_procedure_projections(child, req);
    }
}

/// Per node alias, the properties `plan` reads: `Some(keys)` when every
/// use of the alias is a property access (or an identity/label touch), and
/// `None` when the alias is used whole anywhere (`RETURN n`, `collect(n)`,
/// `properties(n)`, `n = m`, `WITH n AS m`, writes, path bindings, pattern
/// bindings in subqueries) or reaches an expression this analysis does not
/// see into (procedure arguments, vector-search queries). Aliases never
/// referenced are absent. Aliases that repeat across scopes or UNION
/// branches get the union of their uses, which only ever keeps more.
///
/// The executor uses it to bind Expand targets and id/property lookups
/// with only the properties the statement can observe.
pub fn required_node_properties(plan: &LogicalPlan) -> BTreeMap<String, Option<BTreeSet<String>>> {
    let required = compute_required(plan);
    let mut out: BTreeMap<String, Option<BTreeSet<String>>> = required
        .by_alias
        .into_iter()
        .map(|(alias, props)| {
            let keys = match props {
                RequiredProps::Set(keys) => Some(keys),
                RequiredProps::All => None,
            };
            (alias, keys)
        })
        .collect();
    let mut opaque = BTreeSet::new();
    collect_opaque_aliases(plan, &mut opaque);
    for alias in opaque {
        out.insert(alias, None);
    }
    out
}

/// Aliases read by expressions `collect_from_plan` does not visit.
fn collect_opaque_aliases(plan: &LogicalPlan, out: &mut BTreeSet<String>) {
    match plan {
        LogicalPlan::CallProcedure { args, .. } => {
            for arg in args {
                out.extend(crate::optimize::expression_aliases(arg));
            }
        }
        LogicalPlan::VectorSearch {
            alias,
            query,
            post_filter,
            ..
        } => {
            out.insert(alias.clone());
            out.extend(crate::optimize::expression_aliases(query));
            if let Some(filter) = post_filter {
                out.extend(crate::optimize::expression_aliases(filter));
            }
        }
        _ => {}
    }
    for child in plan.children() {
        collect_opaque_aliases(child, out);
    }
}

fn compute_required(plan: &LogicalPlan) -> RequiredSet {
    let mut req = RequiredSet::default();
    collect_from_plan(plan, &mut req);
    let mut shared = Vec::new();
    collect_zero_hop_aliases(plan, &mut shared);
    req.unify(&shared);
    req
}

/// `(source, target)` alias pairs of every variable-length Expand that may
/// match at zero hops (`*0..n`, or a parameter minimum). The zero-hop row
/// binds the target to the source's own node value, so whatever projection
/// the source's scan decoded is all the target can read: the two aliases
/// must share one requirement set. A back-reference target is bound
/// upstream and keeps its own value.
fn collect_zero_hop_aliases(plan: &LogicalPlan, out: &mut Vec<(String, String)>) {
    if let LogicalPlan::Expand {
        source,
        target_alias,
        length: Some(length),
        back_reference: false,
        ..
    } = plan
    {
        if length.min == 0 || length.min_param.is_some() {
            out.push((source.clone(), target_alias.clone()));
        }
    }
    for child in plan.children() {
        collect_zero_hop_aliases(child, out);
    }
}

/// Walk the entire plan, harvesting every expression's property
/// references. Subplans of SemiApply / HashSemiJoin / PatternList are
/// visited too (their NodeScans get their own projections).
fn collect_from_plan(plan: &LogicalPlan, req: &mut RequiredSet) {
    match plan {
        LogicalPlan::NodeScan {
            predicates, alias, ..
        } => {
            // Predicates already pushed need their columns to survive.
            for p in predicates {
                req.record_property(alias, p.column());
            }
        }
        LogicalPlan::NodeById { input, id, .. } => {
            collect_from_plan(input, req);
            collect_from_expr(id, req);
        }
        LogicalPlan::NodeByPropertyValue {
            input,
            alias,
            property,
            value,
            ..
        } => {
            collect_from_plan(input, req);
            // The lookup property column must survive projection pushdown
            // — `lookup_node_by_property_via_scan` reads it back to verify
            // the exact-equality match.
            req.record_property(alias, property);
            collect_from_expr(value, req);
        }
        LogicalPlan::NodeByPropertyTuple {
            input,
            alias,
            properties,
            values,
            ..
        } => {
            collect_from_plan(input, req);
            // Every member column must survive — the executor re-confirms
            // the full tuple against the hydrated view.
            for property in properties {
                req.record_property(alias, property);
            }
            for value in values {
                collect_from_expr(value, req);
            }
        }
        LogicalPlan::Expand {
            input,
            source,
            path_binding,
            target_alias,
            back_reference,
            ..
        } => {
            // A bound target (and a zero-hop source) is checked against the
            // pattern's labels: a search procedure must bind its real labels.
            if req.with_passthrough && *back_reference {
                req.record_touch(target_alias);
            }
            // The source binding must expose its `id` for traversal —
            // the executor reads `row.get(source).id` to call
            // `out_edges` / `in_edges`. Record `id` defensively so the
            // outer NodeScan keeps `id` (which is the engine `node_id`
            // column — always included by the engine-column carve-out;
            // belt-and-suspenders).
            req.record_property(source, "id");
            // A path-binding Expand copies the source node into the materialised
            // trail (`nodes(p)`), where any property may later be read — so keep
            // ALL of the source node's properties, not just `id`. (Traversed
            // nodes are re-fetched whole by id, so only the source needs this.)
            if path_binding.is_some() {
                req.record_all(source);
            }
            collect_from_plan(input, req);
        }
        LogicalPlan::Filter { input, predicate } => {
            collect_from_expr(predicate, req);
            collect_from_plan(input, req);
        }
        LogicalPlan::Project {
            input,
            items,
            distinct,
            discard_input_bindings: _,
        } => {
            // `WITH node AS a` hands the binding on: `a`'s readers decide
            // what `node` must carry. A result or DISTINCT projection reads
            // it whole.
            let passthrough = req.with_passthrough
                && !*distinct
                && !req
                    .result_projections
                    .contains(&(plan as *const LogicalPlan as usize));
            for it in items {
                if passthrough {
                    if let ExpressionKind::Variable(id) = &it.expression.kind {
                        req.renames.push((id.name.clone(), it.alias.clone()));
                        continue;
                    }
                }
                collect_from_expr(&it.expression, req);
            }
            collect_from_plan(input, req);
        }
        LogicalPlan::DiscardResult { input } => collect_from_plan(input, req),
        LogicalPlan::Aggregate {
            input,
            group_by,
            aggregations,
        } => {
            for (e, _) in group_by {
                collect_from_expr(e, req);
            }
            for (_, agg) in aggregations {
                collect_from_aggregate(agg, req);
            }
            collect_from_plan(input, req);
        }
        LogicalPlan::TopN { input, keys, .. } => {
            for k in keys {
                collect_from_expr(&k.expression, req);
            }
            collect_from_plan(input, req);
        }
        LogicalPlan::Distinct { input } => collect_from_plan(input, req),
        LogicalPlan::Union { left, right, .. } => {
            collect_from_plan(left, req);
            collect_from_plan(right, req);
        }
        LogicalPlan::Unwind { input, list, .. } => {
            collect_from_expr(list, req);
            collect_from_plan(input, req);
        }
        LogicalPlan::CrossProduct { left, right } => {
            collect_from_plan(left, req);
            collect_from_plan(right, req);
        }
        LogicalPlan::HashJoin {
            build,
            probe,
            on,
            residual,
        } => {
            for jk in on {
                collect_from_expr(&jk.build_side, req);
                collect_from_expr(&jk.probe_side, req);
            }
            if let Some(r) = residual {
                collect_from_expr(r, req);
            }
            collect_from_plan(build, req);
            collect_from_plan(probe, req);
        }
        LogicalPlan::HashSemiJoin {
            outer,
            inner,
            on,
            residual,
            ..
        } => {
            for jk in on {
                collect_from_expr(&jk.build_side, req);
                collect_from_expr(&jk.probe_side, req);
            }
            if let Some(r) = residual {
                collect_from_expr(r, req);
            }
            collect_from_plan(outer, req);
            collect_from_plan(inner, req);
        }
        LogicalPlan::SemiApply { input, subplan, .. } => {
            collect_from_plan(input, req);
            collect_from_plan(subplan, req);
        }
        LogicalPlan::Apply { input, subplan, .. } => {
            collect_from_plan(input, req);
            collect_from_plan(subplan, req);
        }
        LogicalPlan::PatternList {
            input,
            subplan,
            projection,
            ..
        } => {
            collect_from_expr(projection, req);
            collect_from_plan(input, req);
            collect_from_plan(subplan, req);
        }
        // 3.6 fpl: a CALL after other clauses reads bound properties in
        // its arguments; a scan below must keep decoding them.
        LogicalPlan::CallProcedure { args, .. } => {
            for arg in args {
                collect_from_expr(arg, req);
            }
        }
        LogicalPlan::Argument { .. }
        | LogicalPlan::Empty
        | LogicalPlan::EdgeTypeCount { .. }
        | LogicalPlan::PathCount { .. }
        | LogicalPlan::VectorSearch { .. } => {}
        LogicalPlan::MultiwayJoin { vars, .. } => {
            // The executor reads `id` for every variable to drive the
            // leapfrog trie. Predicates on those variables are folded
            // into `NodeBinding.predicates` by the detection pass so
            // they already mark their own columns.
            for v in vars {
                req.record_property(&v.alias, "id");
                for p in &v.predicates {
                    req.record_property(&v.alias, p.column());
                }
            }
        }
        // Writes: every binding visible to a write may be materialised
        // by the writer. Mark them All defensively. v0 doesn't push
        // projection through writes; we just collect from subtree.
        LogicalPlan::Create { input, elements } => {
            collect_from_plan(input, req);
            for e in elements {
                collect_from_create_element(e, req);
            }
        }
        LogicalPlan::Merge {
            input,
            pattern,
            on_match_sets,
            on_create_sets,
        } => {
            collect_from_plan(input, req);
            for e in pattern {
                collect_from_create_element(e, req);
            }
            for s in on_match_sets.iter().chain(on_create_sets.iter()) {
                collect_from_set_op(s, req);
            }
        }
        LogicalPlan::Set { input, items } => {
            collect_from_plan(input, req);
            for s in items {
                collect_from_set_op(s, req);
            }
        }
        LogicalPlan::Remove { input, items } => {
            collect_from_plan(input, req);
            for r in items {
                collect_from_remove_op(r, req);
            }
        }
        LogicalPlan::Delete { input, targets, .. } => {
            collect_from_plan(input, req);
            // 3.6 fd: a bare `DELETE n` reads only n's id, so its scan need
            // not decode n's property columns (NAMIDB_DELETE_BATCH=0 reverts).
            let identity_only = crate::exec::delete_batch::enabled();
            for t in targets {
                match &t.kind {
                    ExpressionKind::Variable(id) if identity_only => req.record_touch(&id.name),
                    _ => collect_from_expr(t, req),
                }
            }
        }
        LogicalPlan::Foreach {
            input, list, body, ..
        } => {
            collect_from_plan(input, req);
            collect_from_expr(list, req);
            collect_from_plan(body, req);
        }
    }
}

fn collect_from_aggregate(agg: &AggregateExpr, req: &mut RequiredSet) {
    match agg {
        // `count(n)` / `count(DISTINCT n)` see only whether `n` is null and
        // its id.
        AggregateExpr::Count {
            arg:
                Some(Expression {
                    kind: ExpressionKind::Variable(id),
                    ..
                }),
            ..
        } => req.record_touch(&id.name),
        AggregateExpr::Count { arg: Some(e), .. }
        | AggregateExpr::Sum { arg: e, .. }
        | AggregateExpr::Avg { arg: e, .. }
        | AggregateExpr::Min { arg: e }
        | AggregateExpr::Max { arg: e }
        | AggregateExpr::Stdev { arg: e, .. }
        | AggregateExpr::Collect { arg: e, .. } => collect_from_expr(e, req),
        AggregateExpr::Percentile {
            arg, percentile, ..
        } => {
            collect_from_expr(arg, req);
            collect_from_expr(percentile, req);
        }
        AggregateExpr::FirstBy { arg, keys } => {
            collect_from_expr(arg, req);
            for k in keys {
                collect_from_expr(&k.expression, req);
            }
        }
        AggregateExpr::Count { arg: None, .. } => {}
    }
}

fn collect_from_create_element(e: &CreateElement, req: &mut RequiredSet) {
    match e {
        CreateElement::Node { properties, .. } => {
            for (_, v) in properties {
                collect_from_expr(v, req);
            }
        }
        CreateElement::Rel {
            properties,
            source_alias,
            target_alias,
            ..
        } => {
            req.record_all(source_alias);
            req.record_all(target_alias);
            for (_, v) in properties {
                collect_from_expr(v, req);
            }
        }
    }
}

fn collect_from_set_op(s: &SetOp, req: &mut RequiredSet) {
    match s {
        SetOp::Property {
            target_alias,
            key: _,
            value,
        } => {
            req.record_all(target_alias);
            collect_from_expr(value, req);
        }
        SetOp::Replace {
            target_alias,
            value,
        }
        | SetOp::Merge {
            target_alias,
            value,
        } => {
            req.record_all(target_alias);
            collect_from_expr(value, req);
        }
        SetOp::Labels { target_alias, .. } => req.record_all(target_alias),
    }
}

fn collect_from_remove_op(r: &RemoveOp, req: &mut RequiredSet) {
    match r {
        RemoveOp::Property { target_alias, .. } | RemoveOp::Labels { target_alias, .. } => {
            req.record_all(target_alias);
        }
    }
}

/// Walk an expression tree harvesting alias.key pairs into `req`. A
/// bare `Variable(alias)` (or a subquery binding) records `All` for
/// that alias.
fn collect_from_expr(expr: &Expression, req: &mut RequiredSet) {
    match &expr.kind {
        ExpressionKind::Variable(id) => req.record_all(&id.name),
        ExpressionKind::Property(pa) => {
            // Drill through arbitrary `target` shapes but only treat the
            // top-level `target.key` chain as a property reference when
            // the inner target is a bare Variable.
            match &pa.target.kind {
                ExpressionKind::Variable(id) => req.record_property(&id.name, &pa.key.name),
                _ => {
                    // Compound target (e.g. `node(a).key`); fall back to
                    // recording all aliases the target references.
                    collect_from_expr(&pa.target, req);
                }
            }
        }
        ExpressionKind::Literal(_) | ExpressionKind::Parameter(_) | ExpressionKind::Star => {}
        ExpressionKind::Index { target, index } => {
            collect_from_expr(target, req);
            collect_from_expr(index, req);
        }
        ExpressionKind::Range { target, from, to } => {
            collect_from_expr(target, req);
            if let Some(f) = from {
                collect_from_expr(f, req);
            }
            if let Some(t) = to {
                collect_from_expr(t, req);
            }
        }
        ExpressionKind::Unary {
            op: UnaryOp::Not,
            expr,
        }
        | ExpressionKind::Unary {
            op: UnaryOp::Neg,
            expr,
        } => collect_from_expr(expr, req),
        ExpressionKind::Binary { op: _, left, right } => {
            collect_from_expr(left, req);
            collect_from_expr(right, req);
        }
        ExpressionKind::In { item, list } => {
            collect_from_expr(item, req);
            collect_from_expr(list, req);
        }
        ExpressionKind::StringTest {
            target, pattern, ..
        } => {
            collect_from_expr(target, req);
            collect_from_expr(pattern, req);
        }
        ExpressionKind::IsNull { expr, .. } => collect_from_expr(expr, req),
        ExpressionKind::FunctionCall { name, args, .. } => {
            // 3.6 fcy: a map projection without `.*` reads only the keys its
            // entries name (each a `target.key` entry, visited below).
            if let ([segment], [target, include_all, rest @ ..]) =
                (name.segments.as_slice(), args.as_slice())
            {
                if segment.name == crate::parser::grammar::MAP_PROJECT_FN
                    && matches!(
                        include_all.kind,
                        ExpressionKind::Literal(crate::parser::ast::Literal::Boolean(false))
                    )
                {
                    if let ExpressionKind::Variable(id) = &target.kind {
                        req.record_touch(&id.name);
                        for a in rest {
                            collect_from_expr(a, req);
                        }
                        return;
                    }
                }
            }
            // `id(n)`, `elementId(n)` and `labels(n)` read no property.
            // `keys(n)` and `properties(n)` do, and stay `All` below.
            if let ([segment], [arg]) = (name.segments.as_slice(), args.as_slice()) {
                if let ExpressionKind::Variable(id) = &arg.kind {
                    let fname = segment.name.to_ascii_lowercase();
                    if matches!(fname.as_str(), "id" | "elementid" | "labels") {
                        req.record_touch(&id.name);
                        return;
                    }
                }
            }
            for a in args {
                collect_from_expr(a, req);
            }
        }
        ExpressionKind::Case {
            scrutinee,
            branches,
            otherwise,
        } => {
            if let Some(s) = scrutinee {
                collect_from_expr(s, req);
            }
            for CaseBranch { when, then, .. } in branches {
                collect_from_expr(when, req);
                collect_from_expr(then, req);
            }
            if let Some(o) = otherwise {
                collect_from_expr(o, req);
            }
        }
        ExpressionKind::Exists(pe) => collect_from_pattern_element(pe, req),
        ExpressionKind::ExistsSubquery(mc) => {
            for part in &mc.patterns {
                collect_from_pattern_element(&part.element, req);
            }
            if let Some(w) = &mc.where_ {
                collect_from_expr(w, req);
            }
        }
        // 3.6 fcy: hoisted by lowering, never in a lowered plan; if one
        // were, every alias its body names is needed whole.
        ExpressionKind::Subquery(sq) => {
            let mut names = BTreeSet::new();
            crate::optimize::visit_query_aliases(&sq.query, &mut names);
            for n in names {
                req.record_all(&n);
            }
        }
        ExpressionKind::List(xs) => {
            for x in xs {
                collect_from_expr(x, req);
            }
        }
        ExpressionKind::Map(m) => collect_from_map(m, req),
        ExpressionKind::ListComprehension(lc) => {
            collect_from_expr(&lc.list, req);
            if let Some(p) = &lc.predicate {
                collect_from_expr(p, req);
            }
            if let Some(p) = &lc.projection {
                collect_from_expr(p, req);
            }
        }
        ExpressionKind::Quantifier(q) => {
            collect_from_expr(&q.list, req);
            collect_from_expr(&q.predicate, req);
        }
        ExpressionKind::Reduce(r) => {
            collect_from_expr(&r.init, req);
            collect_from_expr(&r.list, req);
            collect_from_expr(&r.expression, req);
        }
        ExpressionKind::PatternComprehension(pc) => {
            collect_from_pattern_element(&pc.pattern, req);
            if let Some(p) = &pc.predicate {
                collect_from_expr(p, req);
            }
            collect_from_expr(&pc.projection, req);
        }
    }
}

fn collect_from_pattern_element(pe: &PatternElement, req: &mut RequiredSet) {
    collect_from_node_pattern(&pe.head, req);
    for (rel, node) in &pe.chain {
        collect_from_rel_pattern(rel, req);
        collect_from_node_pattern(node, req);
    }
}

fn collect_from_node_pattern(np: &NodePattern, req: &mut RequiredSet) {
    if let Some(b) = &np.binding {
        // Pattern binding inside subquery references the alias as a whole.
        req.record_all(&b.name);
    }
    if let Some(p) = &np.properties {
        collect_from_pattern_properties(p, req);
    }
}

fn collect_from_rel_pattern(rp: &RelationshipPattern, req: &mut RequiredSet) {
    if let Some(b) = &rp.binding {
        req.record_all(&b.name);
    }
    if let Some(p) = &rp.properties {
        collect_from_pattern_properties(p, req);
    }
}

fn collect_from_pattern_properties(p: &PatternProperties, req: &mut RequiredSet) {
    match p {
        PatternProperties::Literal(m) => collect_from_map(m, req),
        PatternProperties::Parameter { .. } => {
            // `$param` references no variable bindings.
        }
    }
}

fn collect_from_map(m: &MapLiteral, req: &mut RequiredSet) {
    for (_, v) in &m.entries {
        collect_from_expr(v, req);
    }
}

/// Rewrite each NodeScan to carry `projection = Some(sorted_cols)`
/// when its alias is fully RequiredProps::Set in `req`. Otherwise
/// leave `projection` unchanged (lowering's None).
fn rewrite(plan: LogicalPlan, req: &RequiredSet) -> LogicalPlan {
    match plan {
        LogicalPlan::NodeScan {
            label,
            alias,
            predicates,
            projection,
        } => {
            let new_projection = match req.by_alias.get(&alias) {
                Some(RequiredProps::Set(cols)) => {
                    // Sort alphabetically for deterministic EXPLAIN.
                    let mut v: Vec<String> = cols.iter().cloned().collect();
                    v.sort();
                    Some(v)
                }
                Some(RequiredProps::All) => None,
                None => {
                    // Alias never referenced — keep `None` (read all) so
                    // dead-code aliases stay literally identical. The
                    // optimizer may have removed all uses upstream.
                    None
                }
            };
            // Prefer the freshly-computed projection but never widen an
            // existing one (rewriter is idempotent over its own output).
            let final_projection = match (projection, new_projection) {
                (Some(existing), Some(new)) => Some(intersect_sorted(&existing, &new)),
                (Some(existing), None) => Some(existing),
                (None, new) => new,
            };
            LogicalPlan::NodeScan {
                label,
                alias,
                predicates,
                projection: final_projection,
            }
        }
        LogicalPlan::NodeById {
            input,
            label,
            alias,
            id,
        } => LogicalPlan::NodeById {
            input: Box::new(rewrite(*input, req)),
            label,
            alias,
            id,
        },
        LogicalPlan::NodeByPropertyValue {
            input,
            label,
            alias,
            property,
            value,
            multi,
        } => LogicalPlan::NodeByPropertyValue {
            input: Box::new(rewrite(*input, req)),
            label,
            alias,
            property,
            value,
            multi,
        },
        LogicalPlan::NodeByPropertyTuple {
            input,
            label,
            alias,
            properties,
            values,
        } => LogicalPlan::NodeByPropertyTuple {
            input: Box::new(rewrite(*input, req)),
            label,
            alias,
            properties,
            values,
        },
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
            path_binding,
            unique_rels,
        } => LogicalPlan::Expand {
            input: Box::new(rewrite(*input, req)),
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
            path_binding,
            unique_rels,
        },
        LogicalPlan::Filter { input, predicate } => LogicalPlan::Filter {
            input: Box::new(rewrite(*input, req)),
            predicate,
        },
        LogicalPlan::Project {
            input,
            items,
            distinct,
            discard_input_bindings,
        } => LogicalPlan::Project {
            input: Box::new(rewrite(*input, req)),
            items,
            distinct,
            discard_input_bindings,
        },
        LogicalPlan::DiscardResult { input } => LogicalPlan::DiscardResult {
            input: Box::new(rewrite(*input, req)),
        },
        LogicalPlan::Aggregate {
            input,
            group_by,
            aggregations,
        } => LogicalPlan::Aggregate {
            input: Box::new(rewrite(*input, req)),
            group_by,
            aggregations,
        },
        LogicalPlan::TopN {
            input,
            keys,
            skip,
            limit,
        } => LogicalPlan::TopN {
            input: Box::new(rewrite(*input, req)),
            keys,
            skip,
            limit,
        },
        LogicalPlan::Distinct { input } => LogicalPlan::Distinct {
            input: Box::new(rewrite(*input, req)),
        },
        LogicalPlan::Union { left, right, all } => LogicalPlan::Union {
            left: Box::new(rewrite(*left, req)),
            right: Box::new(rewrite(*right, req)),
            all,
        },
        LogicalPlan::Unwind { input, list, alias } => LogicalPlan::Unwind {
            input: Box::new(rewrite(*input, req)),
            list,
            alias,
        },
        LogicalPlan::CrossProduct { left, right } => LogicalPlan::CrossProduct {
            left: Box::new(rewrite(*left, req)),
            right: Box::new(rewrite(*right, req)),
        },
        LogicalPlan::HashJoin {
            build,
            probe,
            on,
            residual,
        } => LogicalPlan::HashJoin {
            build: Box::new(rewrite(*build, req)),
            probe: Box::new(rewrite(*probe, req)),
            on,
            residual,
        },
        LogicalPlan::HashSemiJoin {
            outer,
            inner,
            on,
            negated,
            residual,
        } => LogicalPlan::HashSemiJoin {
            outer: Box::new(rewrite(*outer, req)),
            inner: Box::new(rewrite(*inner, req)),
            on,
            negated,
            residual,
        },
        LogicalPlan::SemiApply {
            input,
            subplan,
            negated,
        } => LogicalPlan::SemiApply {
            input: Box::new(rewrite(*input, req)),
            subplan: Box::new(rewrite(*subplan, req)),
            negated,
        },
        LogicalPlan::Apply {
            input,
            subplan,
            optional,
        } => LogicalPlan::Apply {
            input: Box::new(rewrite(*input, req)),
            subplan: Box::new(rewrite(*subplan, req)),
            optional,
        },
        LogicalPlan::PatternList {
            input,
            subplan,
            projection,
            alias,
        } => LogicalPlan::PatternList {
            input: Box::new(rewrite(*input, req)),
            subplan: Box::new(rewrite(*subplan, req)),
            projection,
            alias,
        },
        LogicalPlan::Argument { .. }
        | LogicalPlan::Empty
        | LogicalPlan::MultiwayJoin { .. }
        | LogicalPlan::EdgeTypeCount { .. }
        | LogicalPlan::PathCount { .. }
        | LogicalPlan::VectorSearch { .. }
        | LogicalPlan::CallProcedure { .. } => plan,
        LogicalPlan::Create { input, elements } => LogicalPlan::Create {
            input: Box::new(rewrite(*input, req)),
            elements,
        },
        LogicalPlan::Merge {
            input,
            pattern,
            on_match_sets,
            on_create_sets,
        } => LogicalPlan::Merge {
            input: Box::new(rewrite(*input, req)),
            pattern,
            on_match_sets,
            on_create_sets,
        },
        LogicalPlan::Set { input, items } => LogicalPlan::Set {
            input: Box::new(rewrite(*input, req)),
            items,
        },
        LogicalPlan::Remove { input, items } => LogicalPlan::Remove {
            input: Box::new(rewrite(*input, req)),
            items,
        },
        LogicalPlan::Delete {
            input,
            targets,
            detach,
        } => LogicalPlan::Delete {
            input: Box::new(rewrite(*input, req)),
            targets,
            detach,
        },
        LogicalPlan::Foreach {
            input,
            variable,
            list,
            body,
        } => LogicalPlan::Foreach {
            input: Box::new(rewrite(*input, req)),
            variable,
            list,
            body,
        },
    }
}

fn intersect_sorted(a: &[String], b: &[String]) -> Vec<String> {
    let set_a: BTreeSet<&String> = a.iter().collect();
    let mut out: Vec<String> = b.iter().filter(|x| set_a.contains(x)).cloned().collect();
    out.sort();
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::parser::ast::{BinaryOp, Identifier, Literal, PropertyAccess};
    use crate::parser::SourceSpan;
    use crate::plan::logical::ProjectionItem;

    fn span() -> SourceSpan {
        SourceSpan::point(0)
    }
    fn ident(name: &str) -> Identifier {
        Identifier {
            name: name.into(),
            span: span(),
            quoted: false,
        }
    }
    fn property(alias: &str, key: &str) -> Expression {
        Expression {
            kind: ExpressionKind::Property(Box::new(PropertyAccess {
                target: Expression {
                    kind: ExpressionKind::Variable(ident(alias)),
                    span: span(),
                },
                key: ident(key),
                span: span(),
            })),
            span: span(),
        }
    }
    fn variable(alias: &str) -> Expression {
        Expression {
            kind: ExpressionKind::Variable(ident(alias)),
            span: span(),
        }
    }
    fn scan(label: &str, alias: &str) -> LogicalPlan {
        LogicalPlan::NodeScan {
            label: Some(label.into()),
            alias: alias.into(),
            predicates: Vec::new(),
            projection: None,
        }
    }
    /// The projection of the scan of `alias` after pushdown over `q`.
    fn scan_projection(q: &str, alias: &str) -> Option<Vec<String>> {
        fn find(plan: &LogicalPlan, alias: &str) -> Option<Option<Vec<String>>> {
            if let LogicalPlan::NodeScan {
                alias: a,
                projection,
                ..
            } = plan
            {
                if a == alias {
                    return Some(projection.clone());
                }
            }
            plan.children().into_iter().find_map(|c| find(c, alias))
        }
        let plan = crate::plan::lower(&crate::parser::parse(q).unwrap()).unwrap();
        find(&apply_projection_pushdown(plan), alias).expect("scan of alias")
    }

    #[test]
    fn id_and_labels_only_project_no_properties() {
        for q in [
            "MATCH (n) RETURN id(n) AS i",
            "MATCH (n:L) RETURN elementId(n) AS i, labels(n) AS l",
            "MATCH (n) WITH labels(n) AS l, count(*) AS c, collect(id(n))[0..1] AS s \
             RETURN l, c, s",
            "MATCH (n:L) RETURN count(n) AS c, count(DISTINCT n) AS d",
        ] {
            assert_eq!(scan_projection(q, "n"), Some(vec![]), "{q}");
        }
        assert_eq!(
            scan_projection("MATCH (n:L) RETURN id(n) AS i, n.name AS name", "n"),
            Some(vec!["name".to_string()])
        );
    }

    #[test]
    fn zero_hop_var_length_shares_one_projection() {
        // At zero hops `x` is `d`'s own value, so `d`'s scan must decode
        // what either alias reads.
        let cols = |v: &[&str]| Some(v.iter().map(|c| c.to_string()).collect::<Vec<_>>());
        assert_eq!(
            scan_projection(
                "MATCH (d:B) WHERE d.k = 4 MATCH (d)-[:R*0..1]-(x) RETURN x.name AS x",
                "d"
            ),
            cols(&["id", "k", "name"])
        );
        assert_eq!(
            scan_projection(
                "MATCH (x)-[:R*0..2]->(d:A) WHERE d.k = 3 RETURN x.name AS x",
                "x"
            ),
            cols(&["id", "k", "name"])
        );
        assert_eq!(
            scan_projection("MATCH (d:B)-[:R*$lo..1]-(x) RETURN x.name AS x", "d"),
            cols(&["id", "name"])
        );
        // A bare far alias needs every column of the near scan.
        assert_eq!(
            scan_projection("MATCH (d:B)-[:R*0..1]-(x) RETURN d.k AS k, x", "d"),
            None
        );
        // One or more hops: the far end is fetched on its own.
        assert_eq!(
            scan_projection(
                "MATCH (d:B)-[:R*1..2]-(x) RETURN d.k AS k, x.name AS n",
                "d"
            ),
            cols(&["id", "k"])
        );
    }

    #[test]
    fn keys_and_bare_variable_still_project_all() {
        for q in [
            "MATCH (n:L) RETURN keys(n) AS k",
            "MATCH (n:L) RETURN properties(n) AS p, id(n) AS i",
            "MATCH (n:L) RETURN id(n) AS i, n",
            "MATCH (n:L) RETURN collect(n) AS ns",
            "MATCH (n:L) WITH n, id(n) AS i RETURN n.x AS x, i",
        ] {
            assert_eq!(scan_projection(q, "n"), None, "{q}");
        }
    }

    fn project_only(input: LogicalPlan, items: Vec<(Expression, &str)>) -> LogicalPlan {
        LogicalPlan::Project {
            input: Box::new(input),
            items: items
                .into_iter()
                .map(|(e, a)| ProjectionItem {
                    expression: e,
                    alias: a.into(),
                })
                .collect(),
            distinct: false,
            discard_input_bindings: true,
        }
    }

    #[test]
    fn project_property_yields_named_projection() {
        // RETURN a.firstName over NodeScan(Person, a)
        let plan = project_only(scan("Person", "a"), vec![(property("a", "firstName"), "x")]);
        let out = apply_projection_pushdown(plan);
        match out {
            LogicalPlan::Project { input, .. } => match *input {
                LogicalPlan::NodeScan { projection, .. } => {
                    assert_eq!(projection, Some(vec!["firstName".into()]));
                }
                other => panic!("expected NodeScan under Project, got {:?}", other),
            },
            other => panic!("expected Project at root, got {:?}", other),
        }
    }

    #[test]
    fn bare_variable_yields_no_projection() {
        // RETURN a → bare alias, every column required.
        let plan = project_only(scan("Person", "a"), vec![(variable("a"), "all")]);
        let out = apply_projection_pushdown(plan);
        match out {
            LogicalPlan::Project { input, .. } => match *input {
                LogicalPlan::NodeScan { projection, .. } => {
                    assert!(
                        projection.is_none(),
                        "bare variable should not produce a projection, got {projection:?}",
                    );
                }
                other => panic!("expected NodeScan, got {:?}", other),
            },
            other => panic!("expected Project at root, got {:?}", other),
        }
    }

    #[test]
    fn multiple_property_accesses_aggregate_to_set() {
        // RETURN a.x, a.y → projection [x, y] (alphabetical).
        let plan = project_only(
            scan("Person", "a"),
            vec![(property("a", "y"), "y"), (property("a", "x"), "x")],
        );
        let out = apply_projection_pushdown(plan);
        match out {
            LogicalPlan::Project { input, .. } => match *input {
                LogicalPlan::NodeScan { projection, .. } => {
                    assert_eq!(projection, Some(vec!["x".into(), "y".into()]));
                }
                other => panic!("expected NodeScan, got {:?}", other),
            },
            _ => panic!(),
        }
    }

    #[test]
    fn rewriter_is_idempotent() {
        let plan = project_only(scan("Person", "a"), vec![(property("a", "firstName"), "x")]);
        let once = apply_projection_pushdown(plan);
        let twice = apply_projection_pushdown(once.clone());
        assert_eq!(once, twice);
    }

    #[test]
    fn predicate_columns_get_included() {
        // Filter(a.age > 30) over NodeScan; projection should retain `age`.
        let pred = Expression {
            kind: ExpressionKind::Binary {
                op: BinaryOp::Gt,
                left: Box::new(property("a", "age")),
                right: Box::new(Expression {
                    kind: ExpressionKind::Literal(Literal::Integer(30)),
                    span: span(),
                }),
            },
            span: span(),
        };
        let plan = LogicalPlan::Project {
            input: Box::new(LogicalPlan::Filter {
                input: Box::new(scan("Person", "a")),
                predicate: pred,
            }),
            items: vec![ProjectionItem {
                expression: property("a", "firstName"),
                alias: "name".into(),
            }],
            distinct: false,
            discard_input_bindings: true,
        };
        let out = apply_projection_pushdown(plan);
        // Walk down to NodeScan and verify both `age` and `firstName`
        // ended up in the projection (alphabetical).
        fn find_node_scan(p: &LogicalPlan) -> Option<&Option<Vec<String>>> {
            match p {
                LogicalPlan::NodeScan { projection, .. } => Some(projection),
                _ => p.children().iter().find_map(|c| find_node_scan(c)),
            }
        }
        let proj = find_node_scan(&out).cloned().flatten();
        assert_eq!(proj, Some(vec!["age".into(), "firstName".into()]));
    }

    #[test]
    fn unrelated_alias_keeps_none() {
        // Reference `a.firstName` only — alias `b`'s NodeScan stays `None`.
        let plan = project_only(
            LogicalPlan::CrossProduct {
                left: Box::new(scan("Person", "a")),
                right: Box::new(scan("Message", "b")),
            },
            vec![(property("a", "firstName"), "x")],
        );
        let out = apply_projection_pushdown(plan);
        fn walk(plan: &LogicalPlan, out: &mut Vec<(String, Option<Vec<String>>)>) {
            if let LogicalPlan::NodeScan {
                alias, projection, ..
            } = plan
            {
                out.push((alias.clone(), projection.clone()));
            }
            for c in plan.children() {
                walk(c, out);
            }
        }
        let mut scans = Vec::new();
        walk(&out, &mut scans);
        let a = scans.iter().find(|(a, _)| a == "a").unwrap();
        let b = scans.iter().find(|(a, _)| a == "b").unwrap();
        assert_eq!(a.1, Some(vec!["firstName".into()]));
        // alias `b` not referenced → None (read all). Note: if `b` is
        // wholly unused the optimizer may drop the side later; v0 keeps
        // it.
        assert!(b.1.is_none());
    }
}

#[cfg(test)]
mod procedure_projection_tests {
    use super::*;
    use crate::cost::StatsCatalog;

    static ENV: std::sync::Mutex<()> = std::sync::Mutex::new(());

    const BM25: &str = "CALL search.bm25({label: 'Doc', text_property: 'body', query: 'x'})";

    fn projections(plan: &LogicalPlan, out: &mut Vec<ProcNodeProjection>) {
        if let LogicalPlan::CallProcedure {
            node_projection, ..
        } = plan
        {
            out.push(node_projection.clone());
        }
        for child in plan.children() {
            projections(child, out);
        }
    }

    fn projection(cypher: &str) -> ProcNodeProjection {
        let _guard = ENV.lock().unwrap_or_else(|p| p.into_inner());
        let query = crate::parse(cypher).unwrap_or_else(|e| panic!("{cypher}: {e:?}"));
        let plan = crate::optimize::optimize(crate::lower(&query).unwrap(), &StatsCatalog::empty());
        let mut out = Vec::new();
        projections(&plan, &mut out);
        assert_eq!(out.len(), 1, "{cypher}");
        out.pop().unwrap()
    }

    fn props(keys: &[&str]) -> ProcNodeProjection {
        ProcNodeProjection::Props(keys.iter().map(|key| key.to_string()).collect())
    }

    #[test]
    fn an_unread_node_is_not_bound() {
        for cypher in [
            format!("{BM25} YIELD node RETURN count(*) AS n"),
            format!("{BM25} YIELD node, score RETURN score"),
            format!("{BM25} YIELD score RETURN score"),
            format!("{BM25} YIELD node, score RETURN max(score) AS best, count(*) AS n"),
        ] {
            assert_eq!(projection(&cypher), ProcNodeProjection::Unused, "{cypher}");
        }
    }

    #[test]
    fn identity_reads_bind_identity_and_labels() {
        for cypher in [
            format!("{BM25} YIELD node RETURN id(node) AS i"),
            format!("{BM25} YIELD node RETURN elementId(node) AS i"),
            format!("{BM25} YIELD node RETURN labels(node) AS l"),
            format!("{BM25} YIELD node RETURN count(node) AS n"),
            format!("{BM25} YIELD node AS d RETURN count(DISTINCT d) AS n"),
        ] {
            assert_eq!(
                projection(&cypher),
                ProcNodeProjection::Structural,
                "{cypher}"
            );
        }
    }

    #[test]
    fn property_reads_bind_those_properties() {
        assert_eq!(
            projection(&format!("{BM25} YIELD node RETURN node.title AS t")),
            props(&["title"])
        );
        assert_eq!(
            projection(&format!(
                "{BM25} YIELD node, score WITH node, score WHERE node.n > 3 RETURN node.title AS t, score"
            )),
            props(&["n", "title"])
        );
        assert_eq!(
            projection(&format!("{BM25} YIELD node RETURN collect(node.id) AS ids")),
            props(&["id"])
        );
        assert_eq!(
            projection(&format!(
                "{BM25} YIELD node AS d RETURN d.title AS t ORDER BY d.n"
            )),
            props(&["n", "title"])
        );
        // Through WITH renames.
        assert_eq!(
            projection(&format!(
                "{BM25} YIELD node, score WITH node AS d, score LIMIT 5 RETURN d.title AS t"
            )),
            props(&["title"])
        );
        assert_eq!(
            projection(&format!(
                "{BM25} YIELD node WITH node WITH node AS x RETURN x.title AS t, id(x) AS i"
            )),
            props(&["title"])
        );
    }

    #[test]
    fn whole_node_reads_bind_the_whole_node() {
        for cypher in [
            format!("{BM25} YIELD node RETURN node"),
            format!("{BM25} YIELD node, score RETURN node, score ORDER BY score DESC LIMIT 3"),
            format!("{BM25} YIELD node RETURN properties(node) AS p"),
            format!("{BM25} YIELD node RETURN keys(node) AS k"),
            format!("{BM25} YIELD node RETURN [node] AS l"),
            format!("{BM25} YIELD node RETURN collect(node) AS c"),
            format!("{BM25} YIELD node WITH node AS d RETURN d"),
            format!("{BM25} YIELD node WITH DISTINCT node RETURN node.title AS t"),
            format!("{BM25} YIELD node RETURN DISTINCT node"),
            format!("{BM25} YIELD node, score"),
            BM25.to_string(),
            format!("{BM25} YIELD node SET node.seen = true"),
            format!("{BM25} YIELD node WITH node WHERE node:Other RETURN node.title AS t"),
        ] {
            assert_eq!(projection(&cypher), ProcNodeProjection::All, "{cypher}");
        }
    }

    #[test]
    fn the_other_search_procedures_are_annotated_too() {
        assert_eq!(
            projection(
                "CALL search.vector({label: 'Doc', property: 'emb', query: [1.0, 0.0], k: 5}) \
                 YIELD node RETURN node.title AS t"
            ),
            props(&["title"])
        );
        assert_eq!(
            projection(
                "CALL db.index.vector.queryNodes('doc_emb', 5, [1.0, 0.0]) YIELD node, score \
                 RETURN id(node) AS i, score"
            ),
            ProcNodeProjection::Structural
        );
        assert_eq!(
            projection(
                "CALL search.hybrid({label: 'Doc', query_text: 'x', text_property: 'body', \
                 query_vector: [1.0, 0.0], property: 'emb', k: 5}) YIELD node RETURN count(*) AS n"
            ),
            ProcNodeProjection::Unused
        );
    }

    #[test]
    fn the_switch_restores_whole_nodes() {
        let cypher = format!("{BM25} YIELD node RETURN node.title AS t");
        let _guard = ENV.lock().unwrap_or_else(|p| p.into_inner());
        std::env::set_var(NODE_PROJECTION_ENV, "0");
        let query = crate::parse(&cypher).unwrap();
        let plan = crate::optimize::optimize(crate::lower(&query).unwrap(), &StatsCatalog::empty());
        std::env::remove_var(NODE_PROJECTION_ENV);
        let mut out = Vec::new();
        projections(&plan, &mut out);
        assert_eq!(out, vec![ProcNodeProjection::All]);
        let text = crate::plan::explain::explain(&crate::optimize::optimize(
            crate::lower(&query).unwrap(),
            &StatsCatalog::empty(),
        ));
        assert!(text.contains("node=props(title)"), "{text}");
    }
}
