//! `CALL <procedure>(...)` after `MATCH` / `WITH` / `UNWIND` (3.6).
//!
//! Lowering turns a CALL that follows other clauses into
//! `Apply { input, subplan: CallProcedure }`. When the procedure's arguments
//! read the input row (`MATCH (d:Doc) CALL search.bm25({query: d.title, ...})`),
//! the procedure runs once per distinct argument tuple of the input rows:
//!
//! - The input is taken in windows of [`WINDOW_ROWS`] rows. Inside a window,
//!   rows whose arguments evaluate to the same values share one invocation,
//!   and the invocations of retrieval procedures (`search.*`,
//!   `db.index.vector.*`) run [`RETRIEVAL_CONCURRENCY`] at a time; graph
//!   algorithms, which build a projection of the graph each, run one at a
//!   time.
//! - Each input row is emitted once per record its invocation returned, in
//!   input order, exactly as the per-row `Apply` loop would.
//! - The deadline and cancellation are probed per row and per record, the
//!   merged rows are metered against the working-memory budget, and the
//!   transient charges of a finished window are released before the next.
//!
//! The procedure itself never sees the row: each argument that reads it is
//! evaluated against the row and handed to the procedure as a hidden
//! parameter, so the procedure bodies evaluate their arguments exactly as
//! they do for a leading CALL.

use std::collections::HashMap;

use futures::future::BoxFuture;
use futures::stream::{FuturesOrdered, StreamExt};
use namidb_storage::Snapshot;

use super::expr::{evaluate, Params};
use super::row::Row;
use super::value::RuntimeValue;
use super::walker::{execute_inner_with_routing, ExecError, PlanRouting};
use crate::parser::{Expression, ExpressionKind};
use crate::plan::LogicalPlan;

/// Input rows planned together: their distinct argument tuples are run, then
/// merged and released, before the next window starts.
const WINDOW_ROWS: usize = 64;

/// Invocations of one window in flight at once for retrieval procedures.
const RETRIEVAL_CONCURRENCY: usize = 4;

/// Prefix of the hidden parameters that carry a row's argument values.
const ARG_PARAM_PREFIX: &str = "__call_arg_";

/// Whether any of `args` reads a variable (and so needs a row to evaluate).
pub(crate) fn args_read_row(args: &[Expression]) -> bool {
    args.iter()
        .any(|arg| !crate::optimize::expression_aliases(arg).is_empty())
}

/// A `CallProcedure` whose arguments read the input row.
pub(crate) fn is_row_procedure(plan: &LogicalPlan) -> bool {
    matches!(plan, LogicalPlan::CallProcedure { args, .. } if args_read_row(args))
}

/// 3.8: the subplan of an `OPTIONAL CALL proc(...) YIELD ... [WHERE ...]`,
/// `Filter*(CallProcedure)`, whatever its arguments read. Every such
/// subplan runs here: the YIELD WHERE may read the input row, which the
/// procedure's records do not carry.
pub(crate) fn is_optional_procedure(plan: &LogicalPlan) -> bool {
    match plan {
        LogicalPlan::Filter { input, .. } => is_optional_procedure(input),
        LogicalPlan::CallProcedure { .. } => true,
        _ => false,
    }
}

/// The `CallProcedure` under the filters of `plan`, and the filters'
/// predicates in evaluation order (innermost first).
fn peel_filters(plan: &LogicalPlan) -> (&LogicalPlan, Vec<&Expression>) {
    let mut predicates = Vec::new();
    let mut cursor = plan;
    while let LogicalPlan::Filter { input, predicate } = cursor {
        predicates.push(predicate);
        cursor = input;
    }
    predicates.reverse();
    (cursor, predicates)
}

/// `args` with each argument that reads `row` replaced by a hidden parameter
/// holding its value for that row, and the parameters to run them with.
/// `None` when no argument reads the row.
pub(crate) fn bind_args(
    args: &[Expression],
    row: &Row,
    params: &Params,
) -> Result<Option<(Vec<Expression>, Params)>, ExecError> {
    if !args_read_row(args) {
        return Ok(None);
    }
    let mut bound_params = params.clone();
    let mut bound = Vec::with_capacity(args.len());
    for (index, arg) in args.iter().enumerate() {
        if crate::optimize::expression_aliases(arg).is_empty() {
            bound.push(arg.clone());
            continue;
        }
        let value = evaluate(arg, row, params)?;
        let name = format!("{ARG_PARAM_PREFIX}{index}");
        bound_params.insert(name.clone(), value);
        bound.push(Expression {
            span: arg.span,
            kind: ExpressionKind::Parameter(name),
        });
    }
    Ok(Some((bound, bound_params)))
}

/// The argument values of `row` that make two rows share one invocation.
fn invocation_key(args: &[Expression], row: &Row, params: &Params) -> Result<String, ExecError> {
    let mut key = String::new();
    for arg in args {
        if crate::optimize::expression_aliases(arg).is_empty() {
            continue;
        }
        let value = evaluate(arg, row, params)?;
        key.push_str(&format!("{value:?}"));
        key.push('\u{1f}');
    }
    Ok(key)
}

/// The per-row `Apply` of a procedure whose arguments read the row, or of
/// an `OPTIONAL CALL` (`optional`: the YIELD names a row without a record
/// gets as NULL). See the module docs.
#[allow(clippy::too_many_arguments)]
pub(crate) async fn apply_procedure_rows(
    rows: Vec<Row>,
    subplan: &LogicalPlan,
    optional: Option<&[String]>,
    snapshot: &Snapshot<'_>,
    params: &Params,
    routing: &PlanRouting,
    cap: Option<usize>,
) -> Result<Vec<Row>, ExecError> {
    let (call, predicates) = peel_filters(subplan);
    let LogicalPlan::CallProcedure {
        namespace, args, ..
    } = call
    else {
        return Err(ExecError::Runtime(
            "procedure apply over a non-procedure subplan".into(),
        ));
    };
    let subplan = call;
    // Arguments that read nothing: one invocation answers every row of the
    // statement, not one per window.
    let constant = !args_read_row(args);
    let mut constant_records: Option<Vec<Row>> = None;
    let concurrency = match namespace.as_deref() {
        Some("search") | Some("db.index.vector") => RETRIEVAL_CONCURRENCY,
        _ => 1,
    };
    let mut out = Vec::with_capacity(rows.len());
    let mark = crate::exec::memory::frame_base();
    let mut meter = crate::exec::memory::GrowthMeter::new();
    let mut guard = crate::exec::limits::DeadlineProbe::new();
    let total_rows = rows.len();
    let mut calls = 0usize;
    let mut start = 0usize;
    while start < rows.len() {
        crate::exec::limits::check_deadline()?;
        if cap.is_some_and(|cap| out.len() >= cap) {
            break;
        }
        meter.observe(&out)?;
        crate::exec::memory::restore(mark);
        let end = start.saturating_add(WINDOW_ROWS).min(rows.len());
        let window = &rows[start..end];
        // Distinct argument tuples of the window, each with the first row
        // that produced it (the row the invocation evaluates against).
        let mut slot_of_key: HashMap<String, usize> = HashMap::new();
        let mut representatives: Vec<usize> = Vec::new();
        let mut slots: Vec<usize> = Vec::with_capacity(window.len());
        for (offset, row) in window.iter().enumerate() {
            guard.tick()?;
            let key = invocation_key(args, row, params)?;
            let next = representatives.len();
            let slot = *slot_of_key.entry(key).or_insert(next);
            if slot == next {
                representatives.push(offset);
            }
            slots.push(slot);
        }
        let mut results: Vec<Vec<Row>> = Vec::with_capacity(representatives.len());
        if constant {
            if constant_records.is_none() {
                calls = calls.saturating_add(1);
                constant_records = Some(
                    execute_inner_with_routing(
                        subplan,
                        snapshot,
                        params,
                        Some(&window[0]),
                        routing,
                    )
                    .await?,
                );
            }
            results.push(constant_records.clone().unwrap_or_default());
        } else {
            calls = calls.saturating_add(representatives.len());
        }
        let mut pending: FuturesOrdered<BoxFuture<'_, Result<Vec<Row>, ExecError>>> =
            FuturesOrdered::new();
        let mut started = 0usize;
        while results.len() < representatives.len() {
            while started < representatives.len() && pending.len() < concurrency {
                pending.push_back(execute_inner_with_routing(
                    subplan,
                    snapshot,
                    params,
                    Some(&window[representatives[started]]),
                    routing,
                ));
                started += 1;
            }
            match pending.next().await {
                Some(records) => results.push(records?),
                None => break,
            }
        }
        'rows: for (row, slot) in window.iter().zip(&slots) {
            let mut matched = false;
            for record in &results[*slot] {
                guard.tick()?;
                if cap.is_some_and(|cap| out.len() >= cap) {
                    break 'rows;
                }
                let mut merged = row.clone();
                for (k, v) in &record.bindings {
                    merged.set(k.clone(), v.clone());
                }
                // `OPTIONAL CALL … YIELD … WHERE`: the filter belongs to the
                // optional part and sees the input row.
                let mut keep = true;
                for predicate in &predicates {
                    if evaluate(predicate, &merged, params)?.as_bool() != Some(true) {
                        keep = false;
                        break;
                    }
                }
                if keep {
                    matched = true;
                    out.push(merged);
                }
            }
            if !matched {
                if let Some(pad) = optional {
                    if cap.is_some_and(|cap| out.len() >= cap) {
                        break 'rows;
                    }
                    let mut padded = row.clone();
                    for name in pad {
                        padded.set(name.clone(), RuntimeValue::Null);
                    }
                    out.push(padded);
                }
            }
            meter.observe(&out)?;
        }
        start = end;
    }
    crate::exec::plan_routes::record_procedure_apply(total_rows, calls);
    Ok(out)
}
