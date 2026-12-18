//! Expand targets collected into lists read only by identity (3.8).
//!
//! LDBC ic10 collects every post of a friend, `OPTIONAL MATCH
//! (friend)<-[:HAS_CREATOR]-(post:Post) WITH friend, collect(post) AS posts`,
//! and then reads the list only through `size(posts)` and a comprehension
//! whose predicate walks from each element: `[p IN posts WHERE
//! (p)-[:HAS_TAG]->()<-[:HAS_INTEREST]-(person)]`, itself read only by
//! `size()`. No property, label or whole value of a post is ever read, yet
//! 3.7 hydrated every post (all of its properties) because a `collect(x)`
//! argument counted as a full reference.
//!
//! This analysis admits such a target to the id-only stub (the Expand still
//! proves every candidate's labels or existence, see
//! `should_skip_target_materialize`). It follows the values that may hold
//! the target's node — the alias, the lists `collect()` builds from it, the
//! names those lists are projected or unwound into, the elements a
//! comprehension or an index takes from them — and requires every read of
//! any of them to be one that a stub answers exactly as the hydrated node:
//!
//! * `size(e)`, `e IS [NOT] NULL`, `count(e)`, `id(v)` / `elementId(v)`,
//!   `=` / `<>` and `IN` (nodes compare by id), as values of their own;
//! * the source of an Expand (it reads the id), the target of an Expand-Into
//!   without labels (it compares ids);
//! * passing the value on: a bare name, a list literal, `collect()`, a
//!   `CASE` branch, an index or a slice, a comprehension over it (its
//!   variable then holds such a value; its predicate and projection must
//!   read it only as above), `UNWIND`.
//!
//! Anything else that reads one of those names (a property, `labels()`,
//! `keys()`, `properties()`, a function the list does not whitelist, a sort
//! or grouping key, a write, a result column that hands the value to the
//! client) keeps the target hydrated. Names are tracked across the whole
//! plan, subqueries included, without scoping: a name reused for another
//! value is followed too, which can only keep a target hydrated. This is a
//! whitelist: a form must be added on purpose.
//!
//! `NAMIDB_ID_LISTS=0` restores 3.7.

use std::cell::Cell;
use std::collections::BTreeSet;
use std::sync::OnceLock;

use crate::parser::{BinaryOp, Expression, ExpressionKind};
use crate::plan::logical::{AggregateExpr, LogicalPlan};

/// Environment switch; `0` / `off` / `false` restores 3.7.
pub const ID_LISTS_ENV: &str = "NAMIDB_ID_LISTS";

thread_local! {
    static OVERRIDE: Cell<Option<bool>> = const { Cell::new(None) };
}

/// Override the switch on the CURRENT thread (`None` restores the process
/// setting). For differential tests.
pub fn set_for_tests(on: Option<bool>) {
    OVERRIDE.with(|cell| cell.set(on));
}

/// Whether the analysis is on.
pub fn enabled() -> bool {
    if let Some(forced) = OVERRIDE.with(Cell::get) {
        return forced;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| !namidb_storage::background::env_flag_off(ID_LISTS_ENV))
}

/// How an expression treats the tracked values.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Use {
    /// Its value holds no tracked node, and it read tracked values only by
    /// identity (or not at all).
    Clean,
    /// Its value may hold a tracked node (directly or inside lists).
    Carries,
    /// It reads a tracked value in a way a stub could answer differently.
    Unsafe,
}

fn join(a: Use, b: Use) -> Use {
    match (a, b) {
        (Use::Unsafe, _) | (_, Use::Unsafe) => Use::Unsafe,
        (Use::Carries, _) | (_, Use::Carries) => Use::Carries,
        _ => Use::Clean,
    }
}

/// The Expand targets of `plan` that some `collect()` gathers and whose
/// values are read only by identity (see the module docs). Empty when the
/// analysis is off or the plan writes.
pub(crate) fn identity_list_aliases(plan: &LogicalPlan) -> BTreeSet<String> {
    let mut out = BTreeSet::new();
    if !enabled() || plan.contains_write() {
        return out;
    }
    let mut candidates = BTreeSet::new();
    collect_candidates(plan, &mut candidates);
    for candidate in candidates {
        if only_identity(plan, &candidate) {
            out.insert(candidate);
        }
    }
    out
}

/// Expand targets (new nodes, single hop, no path) that a `collect()` of the
/// bare alias reads somewhere.
fn collect_candidates(plan: &LogicalPlan, out: &mut BTreeSet<String>) {
    let mut targets = BTreeSet::new();
    let mut collected = BTreeSet::new();
    fn walk(plan: &LogicalPlan, targets: &mut BTreeSet<String>, collected: &mut BTreeSet<String>) {
        match plan {
            LogicalPlan::Expand {
                target_alias,
                back_reference: false,
                path_binding: None,
                length,
                ..
            } if length.as_ref().is_none_or(|l| {
                l.min == 1 && l.max == 1 && l.min_param.is_none() && l.max_param.is_none()
            }) =>
            {
                targets.insert(target_alias.clone());
            }
            LogicalPlan::Aggregate { aggregations, .. } => {
                for (_, agg) in aggregations {
                    if let AggregateExpr::Collect { arg, .. } = agg {
                        if let ExpressionKind::Variable(v) = &arg.kind {
                            collected.insert(v.name.to_string());
                        }
                    }
                }
            }
            _ => {}
        }
        for child in plan.children() {
            walk(child, targets, collected);
        }
    }
    walk(plan, &mut targets, &mut collected);
    out.extend(targets.intersection(&collected).cloned());
}

/// Whether every value that may hold `alias`'s node is read only by
/// identity, the result columns included.
fn only_identity(plan: &LogicalPlan, alias: &str) -> bool {
    let mut tracked: BTreeSet<String> = BTreeSet::new();
    tracked.insert(alias.to_string());
    // Grow the tracked names to a fixed point, then check once more with
    // the final set (a name tracked late may be read early in the walk).
    for _ in 0..64 {
        let before = tracked.len();
        if !visit(plan, &mut tracked) {
            return false;
        }
        if tracked.len() == before {
            return result_columns_clean(plan, &tracked);
        }
    }
    false
}

/// The columns the statement returns carry no tracked value.
fn result_columns_clean(plan: &LogicalPlan, tracked: &BTreeSet<String>) -> bool {
    match plan {
        LogicalPlan::Project {
            items,
            discard_input_bindings: true,
            ..
        } => items
            .iter()
            .all(|item| classify(&item.expression, tracked) == Use::Clean),
        LogicalPlan::Aggregate {
            group_by,
            aggregations,
            ..
        } => {
            group_by
                .iter()
                .all(|(e, _)| classify(e, tracked) == Use::Clean)
                && aggregations
                    .iter()
                    .all(|(_, agg)| aggregate_use(agg, tracked) == Use::Clean)
        }
        LogicalPlan::TopN { input, .. }
        | LogicalPlan::Distinct { input }
        | LogicalPlan::Filter { input, .. } => result_columns_clean(input, tracked),
        LogicalPlan::Union { left, right, .. } => {
            result_columns_clean(left, tracked) && result_columns_clean(right, tracked)
        }
        _ => false,
    }
}

/// One pass over `plan`: add the names that come to hold tracked values;
/// `false` on a read a stub could answer differently.
fn visit(plan: &LogicalPlan, tracked: &mut BTreeSet<String>) -> bool {
    let reads_tracked = |e: &Expression, tracked: &BTreeSet<String>| -> bool {
        let read = crate::optimize::expression_aliases(e);
        read.contains(crate::optimize::OPAQUE_ALIAS) || read.iter().any(|a| tracked.contains(a))
    };
    let here = match plan {
        LogicalPlan::Filter { predicate, .. } => classify(predicate, tracked) != Use::Unsafe,
        LogicalPlan::Project { items, .. } => {
            let mut ok = true;
            for item in items {
                match classify(&item.expression, tracked) {
                    Use::Unsafe => ok = false,
                    Use::Carries => {
                        tracked.insert(item.alias.clone());
                    }
                    Use::Clean => {}
                }
            }
            ok
        }
        LogicalPlan::Aggregate {
            group_by,
            aggregations,
            ..
        } => {
            let mut ok = group_by.iter().all(|(e, _)| !reads_tracked(e, tracked));
            for (alias, agg) in aggregations {
                match aggregate_use(agg, tracked) {
                    Use::Unsafe => ok = false,
                    Use::Carries => {
                        tracked.insert(alias.clone());
                    }
                    Use::Clean => {}
                }
            }
            ok
        }
        LogicalPlan::Unwind { list, alias, .. } => match classify(list, tracked) {
            Use::Unsafe => false,
            Use::Carries => {
                tracked.insert(alias.clone());
                true
            }
            Use::Clean => true,
        },
        LogicalPlan::Expand {
            source,
            length,
            target_alias,
            target_labels,
            back_reference,
            ..
        } => {
            // The source is read by id, except by a zero-length hop, which
            // reads its labels; an Expand-Into compares the bound target by
            // id unless it checks labels on it.
            let source_ok = !tracked.contains(source) || length.as_ref().is_none_or(|l| l.min > 0);
            let target_ok =
                !(*back_reference && tracked.contains(target_alias)) || target_labels.is_empty();
            source_ok && target_ok
        }
        LogicalPlan::TopN { keys, .. } => {
            keys.iter().all(|k| !reads_tracked(&k.expression, tracked))
        }
        LogicalPlan::NodeById { id, .. } => !reads_tracked(id, tracked),
        LogicalPlan::NodeByPropertyValue { value, .. } => !reads_tracked(value, tracked),
        LogicalPlan::NodeByPropertyTuple { values, .. } => {
            values.iter().all(|v| !reads_tracked(v, tracked))
        }
        LogicalPlan::VectorSearch {
            query, post_filter, ..
        } => {
            !reads_tracked(query, tracked)
                && post_filter
                    .as_ref()
                    .is_none_or(|f| !reads_tracked(f, tracked))
        }
        LogicalPlan::CallProcedure { args, .. } => args.iter().all(|a| !reads_tracked(a, tracked)),
        LogicalPlan::Foreach { list, .. } => !reads_tracked(list, tracked),
        LogicalPlan::HashJoin { on, residual, .. }
        | LogicalPlan::HashSemiJoin { on, residual, .. } => {
            on.iter().all(|k| {
                !reads_tracked(&k.build_side, tracked) && !reads_tracked(&k.probe_side, tracked)
            }) && residual.as_ref().is_none_or(|r| !reads_tracked(r, tracked))
        }
        LogicalPlan::PatternList { projection, .. } => !reads_tracked(projection, tracked),
        // Operators that read no expression of their own (rows are passed
        // on whole, compared by identity, or joined structurally).
        LogicalPlan::Distinct { .. }
        | LogicalPlan::Union { .. }
        | LogicalPlan::CrossProduct { .. }
        | LogicalPlan::SemiApply { .. }
        | LogicalPlan::Apply { .. }
        | LogicalPlan::NodeScan { .. }
        | LogicalPlan::Empty
        | LogicalPlan::Argument { .. }
        | LogicalPlan::EdgeTypeCount { .. }
        | LogicalPlan::PathCount { .. } => true,
        // Anything else (writes, joins this analysis does not model).
        _ => false,
    };
    here && plan
        .children()
        .into_iter()
        .all(|child| visit(child, tracked))
}

/// How an aggregate treats the tracked values.
fn aggregate_use(agg: &AggregateExpr, tracked: &BTreeSet<String>) -> Use {
    match agg {
        AggregateExpr::Count { arg: None, .. } => Use::Clean,
        // Counting and DISTINCT read only presence and identity.
        AggregateExpr::Count { arg: Some(e), .. } => match classify(e, tracked) {
            Use::Unsafe => Use::Unsafe,
            _ => Use::Clean,
        },
        AggregateExpr::Collect { arg, .. } => classify(arg, tracked),
        AggregateExpr::Sum { arg, .. }
        | AggregateExpr::Avg { arg, .. }
        | AggregateExpr::Min { arg }
        | AggregateExpr::Max { arg }
        | AggregateExpr::Stdev { arg, .. } => clean_or_unsafe(arg, tracked),
        AggregateExpr::Percentile {
            arg, percentile, ..
        } => join(
            clean_or_unsafe(arg, tracked),
            clean_or_unsafe(percentile, tracked),
        ),
        AggregateExpr::FirstBy { arg, keys } => {
            keys.iter().fold(clean_or_unsafe(arg, tracked), |acc, key| {
                join(acc, clean_or_unsafe(&key.expression, tracked))
            })
        }
    }
}

/// `Clean` when `expr` reads no tracked name, else `Unsafe` (for positions
/// that read values, not identities).
fn clean_or_unsafe(expr: &Expression, tracked: &BTreeSet<String>) -> Use {
    let read = crate::optimize::expression_aliases(expr);
    if read.contains(crate::optimize::OPAQUE_ALIAS) || read.iter().any(|a| tracked.contains(a)) {
        Use::Unsafe
    } else {
        Use::Clean
    }
}

/// How `expr` treats the tracked values.
fn classify(expr: &Expression, tracked: &BTreeSet<String>) -> Use {
    use ExpressionKind as K;
    {
        let read = crate::optimize::expression_aliases(expr);
        if !read.contains(crate::optimize::OPAQUE_ALIAS)
            && !read.iter().any(|a| tracked.contains(a))
        {
            return Use::Clean;
        }
    }
    match &expr.kind {
        K::Variable(v) => {
            if tracked.contains(v.name.as_str()) {
                Use::Carries
            } else {
                Use::Clean
            }
        }
        K::Literal(_) | K::Parameter(_) => Use::Clean,
        K::IsNull { expr, .. } => match classify(expr, tracked) {
            Use::Unsafe => Use::Unsafe,
            _ => Use::Clean,
        },
        K::FunctionCall {
            name,
            args,
            distinct: false,
        } if name.segments.len() == 1 && args.len() == 1 => {
            let f = name.segments[0].name.to_ascii_lowercase();
            match f.as_str() {
                // The length of a list (or of a string or a path that holds
                // no tracked node): a stub is one element like the node.
                "size" => match classify(&args[0], tracked) {
                    Use::Unsafe => Use::Unsafe,
                    _ => Use::Clean,
                },
                // The id a stub carries.
                "id" | "elementid" => match &args[0].kind {
                    K::Variable(_) => Use::Clean,
                    _ => Use::Unsafe,
                },
                _ => Use::Unsafe,
            }
        }
        K::Binary { op, left, right } => {
            let (l, r) = (classify(left, tracked), classify(right, tracked));
            if l == Use::Unsafe || r == Use::Unsafe {
                return Use::Unsafe;
            }
            match op {
                // Nodes compare by id; a boolean holds no node.
                BinaryOp::Eq | BinaryOp::Ne => Use::Clean,
                BinaryOp::And | BinaryOp::Or | BinaryOp::Xor => Use::Clean,
                _ => Use::Unsafe,
            }
        }
        K::Unary { op, expr } => match (op, classify(expr, tracked)) {
            (crate::parser::UnaryOp::Not, Use::Clean) => Use::Clean,
            _ => Use::Unsafe,
        },
        K::In { item, list } => {
            if classify(item, tracked) == Use::Unsafe || classify(list, tracked) == Use::Unsafe {
                Use::Unsafe
            } else {
                Use::Clean
            }
        }
        K::List(items) => items
            .iter()
            .fold(Use::Clean, |acc, item| join(acc, classify(item, tracked))),
        K::Index { target, index } => {
            if classify(index, tracked) != Use::Clean {
                return Use::Unsafe;
            }
            match classify(target, tracked) {
                Use::Unsafe => Use::Unsafe,
                // An element of a list that may hold tracked nodes.
                _ => Use::Carries,
            }
        }
        K::Range { target, from, to } => {
            if [from, to]
                .into_iter()
                .flatten()
                .any(|e| classify(e, tracked) != Use::Clean)
            {
                return Use::Unsafe;
            }
            classify(target, tracked)
        }
        K::Case {
            scrutinee,
            branches,
            otherwise,
        } => {
            if scrutinee
                .as_ref()
                .is_some_and(|s| classify(s, tracked) != Use::Clean)
            {
                return Use::Unsafe;
            }
            let mut out = Use::Clean;
            for branch in branches {
                if classify(&branch.when, tracked) != Use::Clean {
                    return Use::Unsafe;
                }
                out = join(out, classify(&branch.then, tracked));
            }
            if let Some(otherwise) = otherwise {
                out = join(out, classify(otherwise, tracked));
            }
            out
        }
        K::ListComprehension(lc) => {
            let list = classify(&lc.list, tracked);
            if list == Use::Unsafe {
                return Use::Unsafe;
            }
            let mut inner = tracked.clone();
            let variable = lc.variable.name.to_string();
            if list == Use::Carries {
                inner.insert(variable.clone());
            } else {
                inner.remove(&variable);
            }
            if lc
                .predicate
                .as_ref()
                .is_some_and(|p| classify(p, &inner) == Use::Unsafe)
            {
                return Use::Unsafe;
            }
            match &lc.projection {
                Some(projection) => classify(projection, &inner),
                None => list,
            }
        }
        _ => Use::Unsafe,
    }
}
