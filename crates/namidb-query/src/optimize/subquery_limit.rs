//! 3.6 c-plan: move a `LIMIT` below the subqueries that add one column per
//! row.
//!
//! `MATCH (n:L) RETURN n.id, COUNT { (n)-->() } AS c LIMIT 5` lowers to
//! `TopN(limit 5, Apply(NodeScan(n), count subplan))`: the count runs for
//! every `n` and only then are five rows kept. A subquery whose plan ends in
//! an aggregate without grouping keys (`COUNT { }`, `COLLECT { }`, a
//! correlated `CALL { ... RETURN count(*) AS c }`) yields exactly one row per
//! input row, and so does a pattern comprehension (`PatternList`). Such an
//! operator keeps its input rows one for one and in order, so
//!
//! ```text
//! TopN(keys, skip, limit, Apply1(Apply2(X)))  ==  Apply1(Apply2(TopN(keys, skip, limit, X)))
//! ```
//!
//! whenever the sort keys read only bindings `X` produces (none of the
//! subqueries' columns): the rows `X` contributes, their order (a stable
//! sort over the same keys) and the skip/limit window are the same on both
//! sides. The subqueries then run for at most `skip + limit` rows.
//!
//! Only a bounded `TopN` moves (a pure `ORDER BY` without `LIMIT` gains
//! nothing). A plan that writes is left alone: a side effect in a
//! subquery (or anywhere in the query part) runs for every row whatever the
//! `LIMIT`, and running the subquery for `skip + limit` rows only would drop
//! the other writes. `NAMIDB_SUBQUERY_LIMIT_PUSHDOWN=0` disables the pass.

use std::collections::BTreeSet;

use crate::exec::plan_limits::{self, Switch};
use crate::optimize::{expression_aliases, produced_aliases, OPAQUE_ALIAS};
use crate::plan::logical::{LogicalPlan, RowCount};

/// Apply the rewrite everywhere in `plan`. Idempotent: a moved `TopN` sits
/// on the chain's input, which is not a one-row subquery chain.
pub fn apply_subquery_limit_pushdown(mut plan: LogicalPlan) -> LogicalPlan {
    if plan_limits::enabled(Switch::SubqueryLimit) && !plan.contains_write() {
        rewrite(&mut plan);
    }
    plan
}

fn rewrite(plan: &mut LogicalPlan) {
    for child in plan.children_mut() {
        rewrite(child);
    }
    let Some(depth) = movable_depth(plan) else {
        return;
    };
    let LogicalPlan::TopN {
        input,
        keys,
        skip,
        limit,
    } = std::mem::replace(plan, LogicalPlan::Empty)
    else {
        unreachable!("movable_depth only accepts a TopN");
    };
    // Peel the chain top-down, keeping each operator's own parts.
    let mut shells = Vec::with_capacity(depth);
    let mut cursor = *input;
    for _ in 0..depth {
        cursor = match cursor {
            LogicalPlan::Apply {
                input,
                subplan,
                optional,
            } => {
                shells.push(Shell::Apply { subplan, optional });
                *input
            }
            LogicalPlan::PatternList {
                input,
                subplan,
                projection,
                alias,
            } => {
                shells.push(Shell::PatternList {
                    subplan,
                    projection,
                    alias,
                });
                *input
            }
            _ => unreachable!("movable_depth only counts one-row subqueries"),
        };
    }
    let mut rebuilt = LogicalPlan::TopN {
        input: Box::new(cursor),
        keys,
        skip,
        limit,
    };
    for shell in shells.into_iter().rev() {
        rebuilt = shell.wrap(rebuilt);
    }
    *plan = rebuilt;
    plan_limits::record_subquery_limit_pushed();
}

/// How many one-row subqueries the `TopN` at `plan` can move below, or
/// `None` when it cannot move.
fn movable_depth(plan: &LogicalPlan) -> Option<usize> {
    let LogicalPlan::TopN {
        input, keys, limit, ..
    } = plan
    else {
        return None;
    };
    if *limit == RowCount::Const(u64::MAX) {
        return None;
    }
    let mut depth = 0usize;
    let mut introduced: BTreeSet<String> = BTreeSet::new();
    let mut cursor: &LogicalPlan = input;
    loop {
        match cursor {
            LogicalPlan::Apply { input, subplan, .. }
                if one_row(subplan) && !subplan.contains_write() =>
            {
                introduced.extend(produced_aliases(subplan));
                cursor = input;
            }
            LogicalPlan::PatternList {
                input,
                alias,
                subplan,
                ..
            } if !subplan.contains_write() => {
                introduced.insert(alias.clone());
                cursor = input;
            }
            _ => break,
        }
        depth += 1;
    }
    if depth == 0 {
        return None;
    }
    let available = produced_aliases(cursor);
    for key in keys {
        let read = expression_aliases(&key.expression);
        if read.contains(OPAQUE_ALIAS)
            || !read.is_subset(&available)
            || !read.is_disjoint(&introduced)
        {
            return None;
        }
    }
    Some(depth)
}

/// Whether `plan` yields exactly one row whatever its correlation: an
/// aggregate without grouping keys (also over an empty input), under
/// projections.
pub(crate) fn one_row(plan: &LogicalPlan) -> bool {
    match plan {
        LogicalPlan::Project { input, .. } => one_row(input),
        LogicalPlan::Aggregate { group_by, .. } => group_by.is_empty(),
        LogicalPlan::EdgeTypeCount { .. } => true,
        _ => false,
    }
}

/// One peeled chain operator without its input.
enum Shell {
    Apply {
        subplan: Box<LogicalPlan>,
        optional: Option<Vec<String>>,
    },
    PatternList {
        subplan: Box<LogicalPlan>,
        projection: crate::parser::ast::Expression,
        alias: String,
    },
}

impl Shell {
    fn wrap(self, input: LogicalPlan) -> LogicalPlan {
        match self {
            Shell::Apply { subplan, optional } => LogicalPlan::Apply {
                input: Box::new(input),
                subplan,
                optional,
            },
            Shell::PatternList {
                subplan,
                projection,
                alias,
            } => LogicalPlan::PatternList {
                input: Box::new(input),
                subplan,
                projection,
                alias,
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cost::StatsCatalog;

    fn plan_of(cypher: &str, on: bool) -> LogicalPlan {
        let off: &[Switch] = if on { &[] } else { &[Switch::SubqueryLimit] };
        plan_limits::set_for_tests(Some(off));
        let query = crate::parse(cypher).unwrap_or_else(|e| panic!("{cypher}: {e:?}"));
        let plan = crate::optimize::optimize(crate::lower(&query).unwrap(), &StatsCatalog::empty());
        plan_limits::set_for_tests(None);
        plan
    }

    /// The first `TopN` met walking down from the root, and whether an
    /// `Apply` / `PatternList` sits above it.
    fn topn_below_apply(plan: &LogicalPlan, seen_apply: bool) -> Option<bool> {
        match plan {
            LogicalPlan::TopN { .. } => Some(seen_apply),
            LogicalPlan::Apply { input, .. } | LogicalPlan::PatternList { input, .. } => {
                topn_below_apply(input, true)
            }
            other => other
                .children()
                .into_iter()
                .find_map(|child| topn_below_apply(child, seen_apply)),
        }
    }

    #[test]
    fn a_bare_limit_moves_below_a_count_subquery() {
        let q = "MATCH (n:A) RETURN n.k AS k, COUNT { MATCH (n)-->() } AS c LIMIT 5";
        assert_eq!(topn_below_apply(&plan_of(q, true), false), Some(true));
        assert_eq!(topn_below_apply(&plan_of(q, false), false), Some(false));
    }

    #[test]
    fn an_order_on_input_columns_moves_too() {
        let q = "MATCH (n:A) RETURN n.k AS k, COUNT { MATCH (n)-->() } AS c ORDER BY k LIMIT 5";
        assert_eq!(topn_below_apply(&plan_of(q, true), false), Some(true));
    }

    #[test]
    fn an_order_on_the_subquery_column_stays() {
        let q =
            "MATCH (n:A) RETURN n.k AS k, COUNT { MATCH (n)-->() } AS c ORDER BY c DESC LIMIT 5";
        assert_eq!(topn_below_apply(&plan_of(q, true), false), Some(false));
    }

    #[test]
    fn a_pure_order_by_stays() {
        let q = "MATCH (n:A) RETURN n.k AS k, COUNT { MATCH (n)-->() } AS c ORDER BY k";
        assert_eq!(topn_below_apply(&plan_of(q, true), false), Some(false));
    }

    /// A subquery that writes must run for every outer row: the `LIMIT`
    /// stays above it (PCSB-1).
    #[test]
    fn a_writing_subquery_keeps_the_limit_above_it() {
        for q in [
            "MATCH (n:A) CALL { WITH n CREATE (:B {k: n.k}) RETURN count(*) AS c } \
             RETURN n.k AS k, c LIMIT 5",
            "MATCH (n:A) CALL { WITH n SET n.done = true RETURN count(*) AS c } \
             RETURN n.k AS k, c LIMIT 1",
            "MATCH (n:A) CALL { WITH n MERGE (:B {k: n.k}) RETURN count(*) AS c } \
             RETURN n.k AS k, c SKIP 1 LIMIT 2",
            "MATCH (n:A) WITH n, n.k AS k CALL { WITH n CREATE (:B) RETURN count(*) AS c } \
             RETURN k, c ORDER BY k LIMIT 5",
            "MATCH (n:A) SET n.seen = true WITH n \
             RETURN n.k AS k, COUNT { MATCH (n)-->() } AS c LIMIT 5",
        ] {
            assert_eq!(
                topn_below_apply(&plan_of(q, true), false),
                Some(false),
                "{q}"
            );
        }
    }

    #[test]
    fn the_pass_is_idempotent() {
        let q = "MATCH (n:A) RETURN n.k AS k, COLLECT { MATCH (n)-->(m) RETURN m.k } AS ks, \
                 COUNT { MATCH (n)-->() } AS c SKIP 2 LIMIT 3";
        let once = plan_of(q, true);
        plan_limits::set_for_tests(Some(&[]));
        let twice = apply_subquery_limit_pushdown(once.clone());
        plan_limits::set_for_tests(None);
        assert_eq!(once, twice);
    }
}
