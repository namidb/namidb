//! 3.7: `ORDER BY ... WITH g, head(collect(x))` as a per-group arg-min.
//!
//! The idiom "the latest/first `x` of each group" is written as a sort
//! followed by a grouping that keeps the head of a collected list:
//!
//! ```cypher
//! MATCH ... WITH g, x, k ORDER BY k DESC
//! WITH g, head(collect(x)) AS latest
//! ```
//!
//! Lowered literally it sorts every input row and then builds, per group, a
//! list of every `x`, only to keep its first element. This pass folds the
//! sort into the aggregate instead: [`AggregateExpr::FirstBy`] keeps, per
//! group, the `x` of the row whose sort keys come first, so the input
//! streams through the aggregate without being held, sorted or collected.
//!
//! The rewrite applies to
//!
//! ```text
//! Project [.., a = head(__aggN), ..]        (the lowering's consumer)
//!   Aggregate group=[..] aggs=[__aggN = collect(x), count(..)..]
//!     (Project (not DISTINCT) | Filter)*
//!       TopN keys=[k..] skip=0 limit=none   (a pure sort)
//!         input
//! ```
//!
//! and only when the answer cannot change:
//!
//! * every collected list is read by the Project above through `head()`
//!   alone, and every other aggregate is a `count` (whose value does not
//!   depend on row order; `sum`/`avg` of floats, `min`/`max` between equal
//!   values of different types, and any other `collect` do, so they keep
//!   the sort);
//! * the sort is a pure sort (no SKIP, no LIMIT), so it removes no row;
//! * groups are emitted in key-fingerprint order whatever the input order
//!   (`execute_aggregate`, `StreamFold`), so dropping the sort does not
//!   move them;
//! * ties: the sort is stable and `FirstBy` replaces its kept row only on a
//!   strictly smaller key under the sort's own comparison, so among equal
//!   keys both keep the earliest input row;
//! * `collect()` skips nulls, and so does `FirstBy`; a group whose values
//!   are all null yields an empty list, whose `head()` is null, as before;
//! * the keys are evaluated for every row, as the sort did, and the
//!   collected argument for every row unless it cannot fail
//!   ([`arg_cannot_fail`]), so the same errors are raised; a Filter between
//!   the sort and the grouping is allowed only when no key can fail, since
//!   the sort also evaluated its keys on the rows that Filter drops.
//!
//! The keys are evaluated where the sort evaluated them: when Projects sit
//! between the sort and the aggregate, the lowest one also computes each key
//! into a fresh column and the ones above pass it on.
//!
//! `NAMIDB_FIRST_BY_AGGREGATE=0` turns the rewrite off.

use std::collections::BTreeSet;

use crate::parser::{Expression, ExpressionKind, Identifier};
use crate::plan::logical::{AggregateExpr, LogicalPlan, OrderKey, ProjectionItem, RowCount};

thread_local! {
    static TEST_SWITCH: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Override `NAMIDB_FIRST_BY_AGGREGATE` on the CURRENT thread (`None`
/// restores the process setting). For tests.
pub fn set_enabled_for_tests(on: Option<bool>) {
    TEST_SWITCH.with(|cell| cell.set(on));
}

/// `NAMIDB_FIRST_BY_AGGREGATE` (on by default).
pub fn enabled() -> bool {
    static PROCESS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    TEST_SWITCH.with(std::cell::Cell::get).unwrap_or_else(|| {
        *PROCESS.get_or_init(|| {
            std::env::var("NAMIDB_FIRST_BY_AGGREGATE")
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

/// Rewrite every qualifying sort + `head(collect())` grouping in `plan`.
pub fn apply_first_by(mut plan: LogicalPlan) -> LogicalPlan {
    if enabled() {
        visit(&mut plan);
    }
    plan
}

/// Whether evaluating `expr` can never raise an error: literals, parameters,
/// bound variables, and list / map literals of those. `FirstBy` evaluates
/// such an argument only for the rows that beat the kept one.
pub fn arg_cannot_fail(expr: &Expression) -> bool {
    match &expr.kind {
        ExpressionKind::Literal(_) | ExpressionKind::Parameter(_) | ExpressionKind::Variable(_) => {
            true
        }
        ExpressionKind::List(items) => items.iter().all(arg_cannot_fail),
        ExpressionKind::Map(map) => map.entries.iter().all(|(_, v)| arg_cannot_fail(v)),
        _ => false,
    }
}

/// [`arg_cannot_fail`], plus property reads of such an expression (a
/// property of a non-map value reads as null; it never raises).
fn key_cannot_fail(expr: &Expression) -> bool {
    match &expr.kind {
        ExpressionKind::Property(access) => key_cannot_fail(&access.target),
        _ => arg_cannot_fail(expr),
    }
}

fn visit(plan: &mut LogicalPlan) {
    for child in plan.children_mut() {
        visit(child);
    }
    rewrite(plan);
}

/// `head(<name>)` or `<name>[0]`: the first element of a bare variable,
/// which reads the same from the one-element list `FirstBy` produces as from
/// the whole sorted list (null when it is empty).
fn head_of(expr: &Expression) -> Option<&str> {
    fn bare(e: &Expression) -> Option<&str> {
        match &e.kind {
            ExpressionKind::Variable(id) => Some(id.name.as_str()),
            _ => None,
        }
    }
    match &expr.kind {
        ExpressionKind::FunctionCall {
            name,
            args,
            distinct: false,
        } if name.segments.len() == 1 && name.segments[0].name.eq_ignore_ascii_case("head") => {
            match args.as_slice() {
                [arg] => bare(arg),
                _ => None,
            }
        }
        ExpressionKind::Index { target, index }
            if matches!(
                index.kind,
                ExpressionKind::Literal(crate::parser::ast::Literal::Integer(0))
            ) =>
        {
            bare(target)
        }
        _ => None,
    }
}

fn rewrite(plan: &mut LogicalPlan) {
    let LogicalPlan::Project { input, items, .. } = plan else {
        return;
    };
    let LogicalPlan::Aggregate {
        input: agg_input,
        aggregations,
        ..
    } = input.as_mut()
    else {
        return;
    };
    // Which collected lists the Project reads, and that it reads each of
    // them only through `head()`.
    let mut heads = BTreeSet::new();
    for (alias, agg) in aggregations.iter() {
        match agg {
            AggregateExpr::Collect { .. } if alias.starts_with("__agg") => {
                for item in items.iter() {
                    if !super::expression_aliases(&item.expression).contains(alias) {
                        continue;
                    }
                    if head_of(&item.expression) != Some(alias.as_str()) {
                        return;
                    }
                }
                heads.insert(alias.clone());
            }
            AggregateExpr::Count { .. } => {}
            _ => return,
        }
    }
    if heads.is_empty() {
        return;
    }
    // Down to the sort through row-wise operators only.
    let mut cur: &LogicalPlan = agg_input;
    let mut filtered = false;
    loop {
        match cur {
            LogicalPlan::Project {
                input,
                distinct: false,
                ..
            } => cur = input,
            LogicalPlan::Filter { input, .. } => {
                filtered = true;
                cur = input;
            }
            LogicalPlan::TopN {
                keys,
                skip: RowCount::Const(0),
                limit: RowCount::Const(u64::MAX),
                ..
            } if !keys.is_empty() => {
                // The sort evaluated its keys on every row, including the
                // rows a Filter above it then drops; once folded, the keys
                // are evaluated only on the rows that pass. So a Filter in
                // between is allowed only when no key can fail, or a key
                // that raised an error on a dropped row would now answer.
                if filtered && !keys.iter().all(|key| key_cannot_fail(&key.expression)) {
                    return;
                }
                break;
            }
            _ => return,
        }
    }
    // Fresh columns for the keys, for when a Project sits in between.
    let mut taken = BTreeSet::new();
    crate::exec::walker::collect_plan_referenced_variables(agg_input, &mut taken);
    collect_defined_aliases(agg_input, &mut taken);
    let names = Names { taken, next: 0 };
    let (sort_keys, computed) = take_chain(agg_input, &names);
    let keys: Vec<OrderKey> = if computed {
        sort_keys
            .iter()
            .enumerate()
            .map(|(i, k)| OrderKey {
                expression: variable(&names.get(i)),
                direction: k.direction,
            })
            .collect()
    } else {
        sort_keys
    };
    for (alias, agg) in aggregations.iter_mut() {
        if !heads.contains(alias) {
            continue;
        }
        if let AggregateExpr::Collect { arg, .. } = agg {
            *agg = AggregateExpr::FirstBy {
                arg: arg.clone(),
                keys: keys.clone(),
            };
        }
    }
}

/// The fresh key columns `__fb<n>`, skipping names already in the subtree.
struct Names {
    taken: BTreeSet<String>,
    next: usize,
}

impl Names {
    /// The `i`-th fresh name (deterministic for a given `taken`).
    fn get(&self, i: usize) -> String {
        let mut n = self.next;
        let mut found = 0usize;
        loop {
            let name = format!("__fb{n}");
            n += 1;
            if self.taken.contains(&name) {
                continue;
            }
            if found == i {
                return name;
            }
            found += 1;
        }
    }
}

/// Take the sort out of the chain under the aggregate (the shape was checked
/// by the caller) and return its keys, plus whether a Project above it now
/// computes them into the fresh columns (the lowest Project computes them,
/// every Project above passes them on).
fn take_chain(slot: &mut Box<LogicalPlan>, names: &Names) -> (Vec<OrderKey>, bool) {
    match slot.as_mut() {
        LogicalPlan::Filter { input, .. } => take_chain(input, names),
        LogicalPlan::Project { input, items, .. } => {
            let (keys, computed) = take_chain(input, names);
            for (i, k) in keys.iter().enumerate() {
                let name = names.get(i);
                items.push(ProjectionItem {
                    expression: if computed {
                        variable(&name)
                    } else {
                        k.expression.clone()
                    },
                    alias: name,
                });
            }
            (keys, true)
        }
        LogicalPlan::TopN { .. } => {
            let LogicalPlan::TopN { input, keys, .. } =
                std::mem::replace(slot.as_mut(), LogicalPlan::Empty)
            else {
                unreachable!("matched a TopN");
            };
            **slot = *input;
            (keys, false)
        }
        _ => unreachable!("the caller checked the chain down to the sort"),
    }
}

fn collect_defined_aliases(plan: &LogicalPlan, out: &mut BTreeSet<String>) {
    match plan {
        LogicalPlan::Project { items, .. } => {
            out.extend(items.iter().map(|item| item.alias.clone()));
        }
        LogicalPlan::Aggregate {
            group_by,
            aggregations,
            ..
        } => {
            out.extend(group_by.iter().map(|(_, alias)| alias.clone()));
            out.extend(aggregations.iter().map(|(alias, _)| alias.clone()));
        }
        _ => {}
    }
    for child in plan.children() {
        collect_defined_aliases(child, out);
    }
}

fn variable(name: &str) -> Expression {
    Expression {
        kind: ExpressionKind::Variable(Identifier {
            name: name.to_string(),
            span: crate::parser::SourceSpan::point(0),
            quoted: false,
        }),
        span: crate::parser::SourceSpan::point(0),
    }
}
