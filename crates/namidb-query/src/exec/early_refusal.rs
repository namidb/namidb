//! 3.6 c-plan: refuse a read whose result provably exceeds the row cap
//! before it runs.
//!
//! The executor is eager: the root operator hands back every result row,
//! and [`check_row_cap`](super::limits::check_row_cap) refuses an operator
//! output above the cap. So a statement whose result is known to hold more
//! rows than the cap can only end in [`ExecError::RowCap`], after reading
//! (and paying for) everything up to that point: `MATCH (n:L) RETURN n.k`
//! over a label above the cap read the whole label first.
//!
//! [`refuse_over_row_cap`] computes a lower bound of the result's row count
//! from the plan's shape and the exact live node counts storage already
//! holds without reading data ([`Snapshot::cached_node_count`]): a whole
//! label scan yields exactly its node count, a projection or a one-row
//! subquery keeps its input's rows, `UNION ALL` adds, a cartesian product
//! multiplies, `OPTIONAL MATCH` keeps at least its input rows, and a `SKIP`
//! / `LIMIT` window is applied. Every other operator (filters, joins,
//! aggregates, expansions, unknown counts) contributes 0, so the bound is
//! never above the real result. When it is above the cap the statement is
//! refused at once with the same error it would have reached.
//!
//! `NAMIDB_EARLY_ROW_CAP=0` turns the check off.

use namidb_storage::Snapshot;

use super::expr::Params;
use super::walker::ExecError;
use crate::exec::plan_limits::{self, Switch};
use crate::plan::logical::{LogicalPlan, RowCount};

/// `Err(RowCap)` when a row cap is set and the result of `plan` provably
/// holds more rows than it.
pub(crate) fn refuse_over_row_cap(
    plan: &LogicalPlan,
    snapshot: &Snapshot<'_>,
    params: &Params,
    row_cap: Option<usize>,
) -> Result<(), ExecError> {
    let Some(cap) = row_cap else {
        return Ok(());
    };
    if !plan_limits::enabled(Switch::EarlyRowCap) {
        return Ok(());
    }
    let bound = result_rows_lower_bound(plan, snapshot, params);
    if bound > u64::try_from(cap).unwrap_or(u64::MAX) {
        plan_limits::record_early_row_cap_refused();
        return Err(ExecError::RowCap(cap));
    }
    Ok(())
}

/// Rows `plan` yields at least (0 when nothing is known).
pub(crate) fn result_rows_lower_bound(
    plan: &LogicalPlan,
    snapshot: &Snapshot<'_>,
    params: &Params,
) -> u64 {
    let bound = |child: &LogicalPlan| result_rows_lower_bound(child, snapshot, params);
    match plan {
        LogicalPlan::NodeScan {
            label, predicates, ..
        } if predicates.is_empty() => snapshot.cached_node_count(label.as_deref()).unwrap_or(0),
        LogicalPlan::Project {
            input,
            distinct: false,
            ..
        } => bound(input),
        // DISTINCT keeps at least one row of a non-empty input.
        LogicalPlan::Project {
            input,
            distinct: true,
            ..
        }
        | LogicalPlan::Distinct { input } => bound(input).min(1),
        LogicalPlan::Union {
            left,
            right,
            all: true,
        } => bound(left).saturating_add(bound(right)),
        LogicalPlan::Union {
            left,
            right,
            all: false,
        } => bound(left).max(bound(right)).min(1),
        LogicalPlan::CrossProduct { left, right } => bound(left).saturating_mul(bound(right)),
        LogicalPlan::TopN {
            input, skip, limit, ..
        } => {
            // An unresolvable SKIP could skip everything; an unresolvable
            // LIMIT could keep nothing.
            let Some(skip) = row_count(skip, params) else {
                return 0;
            };
            let Some(limit) = row_count(limit, params) else {
                return 0;
            };
            bound(input).saturating_sub(skip).min(limit)
        }
        // One row per input row (a COUNT / COLLECT subquery, a pattern
        // comprehension), or at least one (a whole-pattern OPTIONAL MATCH
        // pads a row the pattern rejects).
        LogicalPlan::Apply {
            input,
            subplan,
            optional,
        } if optional.is_some() || crate::optimize::subquery_limit::one_row(subplan) => {
            bound(input)
        }
        LogicalPlan::PatternList { input, .. } => bound(input),
        // OPTIONAL MATCH pads every input row the hop does not match.
        LogicalPlan::Expand {
            input,
            optional: true,
            ..
        } => bound(input),
        LogicalPlan::Aggregate { group_by, .. } if group_by.is_empty() => 1,
        _ => 0,
    }
}

fn row_count(count: &RowCount, params: &Params) -> Option<u64> {
    match count {
        RowCount::Const(n) => Some(*n),
        RowCount::Param(name) => match params.get(name) {
            Some(crate::exec::RuntimeValue::Integer(n)) => u64::try_from(*n).ok(),
            _ => None,
        },
    }
}
