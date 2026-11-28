//! Correlated index lookups across a cross product (3.6).
//!
//! `MATCH (x:A ...) MATCH (y:B) WHERE y.uid = x.prop` (or
//! `MATCH (y:B {uid: x.prop, kind: 'k'})`, or `y.uid IN x.list`) lowers to a
//! cross product of the two patterns under the equality. When `B.uid` is
//! unique or equality-indexed the cheap plan is to look `y` up per bound `x`
//! row; `unique_lookup` does that only when `y`'s side is a bare scan and
//! the equality sits right on the cross product as lowered. Everywhere else
//! the equality reached the cross product only after pushdown (a `WHERE`
//! over a longer pattern) or `y`'s scan carried pushed predicates, and join
//! conversion, which runs in the same round, turned the shape into a hash
//! join that scans all of `B`.
//!
//! This pass runs between pushdown and join conversion and handles those
//! shapes: a `Filter` over a `CrossProduct` whose one side is a chain of
//! `Expand` / `Filter` operators over a `NodeScan` of `y`, with a conjunct
//! `y.<indexed> = <expr over the other side>` or
//! `y.<indexed> IN <list over the other side>`. The scan is replaced by a
//! `NodeByPropertyValue` whose input is the other side (the executor
//! batches the probes of all bound rows), the scan's pushed predicates
//! become a filter over the lookup, and the chain above the scan is kept
//! as it was. An `IN` list unwinds its distinct non-null elements into a
//! hidden binding the lookup reads, and the `IN` itself stays on top as the
//! exact check, so a list with duplicates or NULLs yields what the filter
//! yields.
//!
//! The hash join is kept when statistics say the bound side is much larger
//! than `B` (probing every bound row would cost more than one scan of `B`).
//! `NAMIDB_CORRELATED_LOOKUP=0` turns the pass off.

use std::collections::BTreeSet;

use crate::cost::StatsCatalog;
use crate::parser::ast::{
    BinaryOp, Expression, ExpressionKind, Identifier, PropertyAccess, QualifiedName,
};
use crate::plan::LogicalPlan;

use super::unique_lookup::extract_indexed_conjunct;
use super::{and_chain, expression_aliases, produced_aliases, split_and_terms};

/// The bound side must be estimated at most this many times the looked-up
/// label before the per-row lookup replaces the hash join.
const DRIVER_MARGIN: f64 = 4.0;

/// Internal function the `IN` route unwinds: distinct non-null elements.
pub(crate) const IN_KEYS_FUNCTION: &str = "__in_keys";

pub fn apply_correlated_lookup(mut plan: LogicalPlan, catalog: &StatsCatalog) -> LogicalPlan {
    if !crate::exec::plan_routes::enabled(crate::exec::plan_routes::Route::CorrelatedLookup) {
        return plan;
    }
    visit(&mut plan, catalog);
    plan
}

fn visit(plan: &mut LogicalPlan, catalog: &StatsCatalog) {
    for child in plan.children_mut() {
        visit(child, catalog);
    }
    if let Some(rewritten) = try_correlate(plan, catalog) {
        *plan = rewritten;
    }
}

fn try_correlate(plan: &LogicalPlan, catalog: &StatsCatalog) -> Option<LogicalPlan> {
    let LogicalPlan::Filter { input, predicate } = plan else {
        return None;
    };
    let LogicalPlan::CrossProduct { left, right } = input.as_ref() else {
        return None;
    };
    try_side(predicate, left, right, catalog).or_else(|| try_side(predicate, right, left, catalog))
}

/// The operators of a lookup side above its scan, top-down.
enum SideOp<'p> {
    Expand(&'p LogicalPlan),
    Filter(&'p Expression),
}

fn try_side(
    predicate: &Expression,
    driver: &LogicalPlan,
    side: &LogicalPlan,
    catalog: &StatsCatalog,
) -> Option<LogicalPlan> {
    let mut ops: Vec<SideOp<'_>> = Vec::new();
    let mut cursor = side;
    let (label, alias, scan_predicates) = loop {
        match cursor {
            LogicalPlan::Expand { input, .. } => {
                ops.push(SideOp::Expand(cursor));
                cursor = input;
            }
            LogicalPlan::Filter { input, predicate } => {
                ops.push(SideOp::Filter(predicate));
                cursor = input;
            }
            LogicalPlan::NodeScan {
                label,
                alias,
                predicates,
                ..
            } => break (label, alias, predicates),
            _ => return None,
        }
    };
    let driver_aliases = produced_aliases(driver);
    if driver_aliases.is_empty() || driver_aliases.contains(alias) {
        return None;
    }
    let lookup = find_lookup(predicate, alias, label.as_deref(), &driver_aliases, catalog)?;
    if driver_too_large(driver, lookup.label.as_str(), catalog) {
        return None;
    }
    crate::exec::plan_routes::record_correlated_lookup(lookup.in_list);
    let span = predicate.span;
    let (lookup_input, value) = match &lookup.in_list_expr {
        Some(list) => {
            let slot = format!("__inkey_{alias}");
            let unwind = LogicalPlan::Unwind {
                input: Box::new(driver.clone()),
                list: Expression {
                    span: list.span,
                    kind: ExpressionKind::FunctionCall {
                        name: QualifiedName::single(Identifier::new(IN_KEYS_FUNCTION, list.span)),
                        args: vec![list.clone()],
                        distinct: false,
                    },
                },
                alias: slot.clone(),
            };
            (
                unwind,
                Expression {
                    span,
                    kind: ExpressionKind::Variable(Identifier::new(slot, span)),
                },
            )
        }
        None => (driver.clone(), lookup.value.clone()),
    };
    let mut rebuilt = LogicalPlan::NodeByPropertyValue {
        input: Box::new(lookup_input),
        label: lookup.label,
        alias: alias.clone(),
        property: lookup.property,
        value,
        multi: lookup.multi,
    };
    let pushed: Vec<Expression> = scan_predicates
        .iter()
        .map(|p| crate::cost::selectivity::scan_predicate_to_expression(p, alias))
        .collect();
    if let Some(pushed) = and_chain(pushed) {
        rebuilt = LogicalPlan::Filter {
            input: Box::new(rebuilt),
            predicate: pushed,
        };
    }
    for op in ops.into_iter().rev() {
        rebuilt = match op {
            SideOp::Filter(predicate) => LogicalPlan::Filter {
                input: Box::new(rebuilt),
                predicate: predicate.clone(),
            },
            SideOp::Expand(expand) => {
                let mut expand = expand.clone();
                if let LogicalPlan::Expand { input, .. } = &mut expand {
                    *input = Box::new(rebuilt);
                }
                expand
            }
        };
    }
    Some(match lookup.residual {
        Some(residual) => LogicalPlan::Filter {
            input: Box::new(rebuilt),
            predicate: residual,
        },
        None => rebuilt,
    })
}

struct Lookup {
    label: String,
    property: String,
    value: Expression,
    multi: bool,
    residual: Option<Expression>,
    in_list: bool,
    in_list_expr: Option<Expression>,
}

/// The best correlated equality on `alias` (unique before posting, as
/// `unique_lookup` ranks them), else a correlated `IN` on an indexed
/// property.
fn find_lookup(
    predicate: &Expression,
    alias: &str,
    label: Option<&str>,
    driver_aliases: &BTreeSet<String>,
    catalog: &StatsCatalog,
) -> Option<Lookup> {
    // Only correlated equalities: an uncorrelated one was pushed into the
    // scan and is `unique_lookup`'s.
    let correlated_terms: Vec<Expression> = split_and_terms(predicate);
    let eq = extract_indexed_conjunct(predicate, alias, label, catalog, Some(driver_aliases))
        .filter(|indexed| !expression_aliases(&indexed.value).is_empty());
    if let Some(indexed) = eq {
        return Some(Lookup {
            label: indexed.label,
            property: indexed.property,
            value: indexed.value,
            multi: indexed.multi,
            residual: indexed.residual,
            in_list: false,
            in_list_expr: None,
        });
    }
    for term in &correlated_terms {
        let ExpressionKind::In { item, list } = &term.kind else {
            continue;
        };
        let Some(property) = property_of(item, alias) else {
            continue;
        };
        let list_aliases = expression_aliases(list);
        if list_aliases.is_empty() || !list_aliases.is_subset(driver_aliases) {
            continue;
        }
        // Ask the equality rule whether `alias.property` is lookup-indexed,
        // with the list standing in for the value.
        let probe = Expression {
            span: term.span,
            kind: ExpressionKind::Binary {
                op: BinaryOp::Eq,
                left: item.clone(),
                right: list.clone(),
            },
        };
        let Some(indexed) =
            extract_indexed_conjunct(&probe, alias, label, catalog, Some(driver_aliases))
        else {
            continue;
        };
        debug_assert_eq!(indexed.property, property);
        return Some(Lookup {
            label: indexed.label,
            property: indexed.property,
            value: (**list).clone(),
            multi: indexed.multi,
            // The IN stays as the exact check over the looked-up rows.
            residual: Some(predicate.clone()),
            in_list: true,
            in_list_expr: Some((**list).clone()),
        });
    }
    None
}

fn property_of(expr: &Expression, alias: &str) -> Option<String> {
    let ExpressionKind::Property(access) = &expr.kind else {
        return None;
    };
    let PropertyAccess { target, key, .. } = access.as_ref();
    match &target.kind {
        ExpressionKind::Variable(id) if id.name == alias => Some(key.name.clone()),
        _ => None,
    }
}

/// Whether the statistics say the bound side is so much larger than the
/// looked-up label that one scan of the label (the hash join) is cheaper
/// than a probe per bound row. Unknown sizes keep the lookup.
fn driver_too_large(driver: &LogicalPlan, label: &str, catalog: &StatsCatalog) -> bool {
    let label_rows = if label.is_empty() {
        catalog.total_nodes()
    } else {
        catalog.label(label).map_or(0, |stats| stats.node_count)
    };
    if label_rows == 0 {
        return false;
    }
    let driver_rows = crate::cost::estimate(driver, catalog).rows;
    driver_rows > label_rows as f64 * DRIVER_MARGIN
}
