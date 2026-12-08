//! 3.7: paths read only through `length()`.
//!
//! A path binding (`p = (a)-[:R*1..3]-(b)`, `shortestPath(...)`) makes its
//! Expand read every relationship with its properties: the path value owns
//! its relationship values, and `RETURN p` must show them. When the statement
//! reads the path only as `length(p)`, nothing ever looks at those values,
//! and the hops can be read from the topology alone (the in-memory adjacency
//! where it exists) like any other unbound hop. The path is still built, with
//! the same nodes and relationships in the same order, so its length and the
//! rows it produces do not change.
//!
//! The analysis is conservative: every path name that appears in the plan
//! anywhere other than as the single argument of `length()` or as the
//! operand of `IS NULL` / `IS NOT NULL` (in the
//! expressions this module rewrites: projections, filters, aggregates, sort
//! keys) keeps the full read. `NAMIDB_LENGTH_ONLY_PATHS=0` turns it off.

use std::collections::BTreeSet;

use crate::parser::{Expression, ExpressionKind, Literal};
use crate::plan::logical::{AggregateExpr, LogicalPlan};

thread_local! {
    static TEST_SWITCH: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Override `NAMIDB_LENGTH_ONLY_PATHS` on the CURRENT thread (`None`
/// restores the process setting). For tests.
pub fn set_enabled_for_tests(on: Option<bool>) {
    TEST_SWITCH.with(|cell| cell.set(on));
}

/// `NAMIDB_LENGTH_ONLY_PATHS` (on by default).
pub fn enabled() -> bool {
    static PROCESS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    TEST_SWITCH.with(std::cell::Cell::get).unwrap_or_else(|| {
        *PROCESS.get_or_init(|| {
            std::env::var("NAMIDB_LENGTH_ONLY_PATHS")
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

/// The path bindings of `plan` read only through `length()` (or not at all).
pub(crate) fn length_only_paths(plan: &LogicalPlan) -> BTreeSet<String> {
    let mut paths = BTreeSet::new();
    collect_path_bindings(plan, &mut paths);
    if paths.is_empty() || !enabled() {
        return BTreeSet::new();
    }
    // Every `length(p)` replaced by a literal: whatever still names `p` reads
    // the path value itself.
    let mut stripped = plan.clone();
    strip_plan(&mut stripped, &paths);
    let mut refs = BTreeSet::new();
    crate::exec::walker::collect_plan_referenced_variables(&stripped, &mut refs);
    paths.retain(|p| !refs.contains(p));
    paths
}

fn collect_path_bindings(plan: &LogicalPlan, out: &mut BTreeSet<String>) {
    if let LogicalPlan::Expand {
        path_binding: Some(p),
        ..
    } = plan
    {
        out.insert(p.clone());
    }
    for child in plan.children() {
        collect_path_bindings(child, out);
    }
}

fn strip_plan(plan: &mut LogicalPlan, paths: &BTreeSet<String>) {
    match plan {
        LogicalPlan::Project { items, .. } => {
            for item in items.iter_mut() {
                strip(&mut item.expression, paths);
            }
        }
        LogicalPlan::Filter { predicate, .. } => strip(predicate, paths),
        LogicalPlan::TopN { keys, .. } => {
            for key in keys.iter_mut() {
                strip(&mut key.expression, paths);
            }
        }
        LogicalPlan::Aggregate {
            group_by,
            aggregations,
            ..
        } => {
            for (expr, _) in group_by.iter_mut() {
                strip(expr, paths);
            }
            for (_, agg) in aggregations.iter_mut() {
                match agg {
                    AggregateExpr::Count { arg: Some(e), .. }
                    | AggregateExpr::Sum { arg: e, .. }
                    | AggregateExpr::Avg { arg: e, .. }
                    | AggregateExpr::Min { arg: e }
                    | AggregateExpr::Max { arg: e }
                    | AggregateExpr::Stdev { arg: e, .. }
                    | AggregateExpr::Collect { arg: e, .. } => strip(e, paths),
                    // Anything else keeps its references (conservative).
                    _ => {}
                }
            }
        }
        _ => {}
    }
    for child in plan.children_mut() {
        strip_plan(child, paths);
    }
}

/// `length(<path>)` with a single bare-variable argument naming a path.
fn is_path_length(expr: &Expression, paths: &BTreeSet<String>) -> bool {
    let ExpressionKind::FunctionCall {
        name,
        args,
        distinct: false,
    } = &expr.kind
    else {
        return false;
    };
    name.segments.len() == 1
        && name.segments[0].name.eq_ignore_ascii_case("length")
        && matches!(args.as_slice(), [Expression { kind: ExpressionKind::Variable(id), .. }]
            if paths.contains(&id.name))
}

/// `<path> IS NULL` / `<path> IS NOT NULL` on a bare path variable: only
/// whether the path matched, which the topology read decides the same way.
fn is_path_null_test(expr: &Expression, paths: &BTreeSet<String>) -> bool {
    matches!(&expr.kind, ExpressionKind::IsNull { expr: inner, .. }
        if matches!(&inner.kind, ExpressionKind::Variable(id) if paths.contains(&id.name)))
}

fn strip(expr: &mut Expression, paths: &BTreeSet<String>) {
    if is_path_length(expr, paths) || is_path_null_test(expr, paths) {
        expr.kind = ExpressionKind::Literal(Literal::Null);
        return;
    }
    match &mut expr.kind {
        ExpressionKind::FunctionCall { args, .. } => {
            for a in args.iter_mut() {
                strip(a, paths);
            }
        }
        ExpressionKind::Binary { left, right, .. } => {
            strip(left, paths);
            strip(right, paths);
        }
        ExpressionKind::Unary { expr, .. } | ExpressionKind::IsNull { expr, .. } => {
            strip(expr, paths)
        }
        ExpressionKind::Case {
            scrutinee,
            branches,
            otherwise,
        } => {
            if let Some(s) = scrutinee {
                strip(s, paths);
            }
            for b in branches.iter_mut() {
                strip(&mut b.when, paths);
                strip(&mut b.then, paths);
            }
            if let Some(o) = otherwise {
                strip(o, paths);
            }
        }
        ExpressionKind::List(items) => {
            for e in items.iter_mut() {
                strip(e, paths);
            }
        }
        ExpressionKind::Map(map) => {
            for (_, v) in map.entries.iter_mut() {
                strip(v, paths);
            }
        }
        // Everything else keeps its references (conservative).
        _ => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cost::StatsCatalog;

    fn paths_of(query: &str) -> BTreeSet<String> {
        let plan = crate::optimize::optimize(
            crate::plan::lower(&crate::parser::parse(query).unwrap()).unwrap(),
            &StatsCatalog::empty(),
        );
        length_only_paths(&plan)
    }

    #[test]
    fn only_length_reads_qualify() {
        let one = |q: &str| paths_of(q).into_iter().collect::<Vec<_>>();
        assert_eq!(
            one(
                "MATCH (a:P {k: 1}), (b:P {f: 'x'}) MATCH p = shortestPath((a)-[:R*1..3]-(b)) \
                 WITH min(length(p)) AS d, b RETURN d, b.k"
            ),
            vec!["p".to_string()]
        );
        assert_eq!(
            one("MATCH p = (a:P)-[:R*1..2]->(b) WHERE length(p) > 1 RETURN b.k, length(p) + 1"),
            vec!["p".to_string()]
        );
        // Whether the path matched is not a read of its value.
        assert_eq!(
            one(
                "MATCH (a:P {k: 1}), (b:P {k: 2}) OPTIONAL MATCH p = shortestPath((a)-[:R*]-(b)) \
                 RETURN CASE p IS NULL WHEN true THEN -1 ELSE length(p) END AS d"
            ),
            vec!["p".to_string()]
        );
        assert_eq!(
            one("MATCH p = (a:P)-[:R*1..2]->(b) WHERE p IS NOT NULL RETURN length(p)"),
            vec!["p".to_string()]
        );
        for q in [
            "MATCH p = (a:P)-[:R*1..2]->(b) RETURN p",
            "MATCH p = (a:P)-[:R*1..2]->(b) RETURN length(p), relationships(p)",
            "MATCH p = (a:P)-[:R*1..2]->(b) RETURN [r IN relationships(p) | r.w] AS ws",
            "MATCH p = (a:P)-[:R*1..2]->(b) WITH p RETURN nodes(p)",
            "MATCH p = (a:P)-[:R*1..2]->(b) RETURN collect(p)",
            "MATCH p = (a:P)-[:R*1..2]->(b) RETURN size(p)",
            "MATCH p = (a:P)-[:R*1..2]->(b) RETURN coalesce(p, 1) IS NULL",
        ] {
            assert!(paths_of(q).is_empty(), "{q}");
        }
    }
}
