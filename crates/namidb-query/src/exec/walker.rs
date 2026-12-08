//! Tree-walking executor.
//!
//! Eager `Vec<Row>` semantics. Single-threaded. No optimizer. Plugs into
//! `namidb_storage::Snapshot` for `lookup_node`, `out_edges`, `in_edges`
//! and `scan_label`.
//!
//! See RFC-008 §"API del executor".

use std::cmp::Ordering;
use std::collections::{BTreeSet, HashMap};
use std::fmt;

use std::sync::Arc;

use futures::future::BoxFuture;
use futures::FutureExt;
use namidb_core::id::NodeId;
use namidb_core::value::Value as CoreValue;
use namidb_storage::sst::predicates::eval_against_value;
use namidb_storage::{EdgeDirection, EdgeView, NeighbourIds, Snapshot};

use super::expr::{evaluate, is_equal, order_for_sort, EvalError, Params};
use super::factor::{factorize_enabled, FactorArena, FactorIdx, FactorRowSet, Slot};
use super::leapfrog::{LeapfrogIntersect, SortedSliceIter};
use super::row::Row;
use super::value::{NodeValue, RelValue, RuntimeValue};

pub mod all_shortest;
pub mod lower_bound;
pub mod node_similarity;
use crate::parser::{Expression, ExpressionKind, RelationshipDirection, SourceSpan};
use crate::plan::logical::{
    AggregateExpr, EdgeConstraint, LogicalPlan, NodeBinding, OrderKey, ProcNodeProjection,
    ProjectionItem, RowCount,
};

/// Top-level error produced by the executor. Wraps `EvalError`,
/// storage errors and structural runtime mismatches.
#[derive(Debug)]
pub enum ExecError {
    Eval(EvalError),
    Storage(namidb_storage::Error),
    Runtime(String),
    /// A declared schema constraint (e.g. a unique property) was violated by
    /// a write. Maps to `Neo.ClientError.Schema.ConstraintValidationFailed`.
    Constraint(String),
    /// A read query ran past its wall-clock deadline (the server's
    /// configured query timeout). Surfaced from the scan / expand loops and
    /// at operator boundaries; never raised when no deadline is in scope.
    Timeout,
    /// The query was cancelled by an administrator (the server's cancel
    /// flag, probed at the same cooperative sites as the deadline). Never
    /// raised when no flag is in scope.
    Cancelled,
    /// A read query tried to materialise more rows in one operator than the
    /// server's configured row cap allows. Carries the cap. Never raised
    /// when no cap is in scope.
    RowCap(usize),
    /// The query's estimated working memory exceeded its per-query budget,
    /// the shared query-memory pool, or the process ceiling (issue #203).
    /// Only raised when a [`crate::exec::memory::QueryMemoryBudget`] is in
    /// scope. [`crate::exec::memory::QueryMemoryExceeded::is_transient`]
    /// tells a deterministic budget overrun from pressure that a retry can
    /// outlast.
    MemoryLimit(crate::exec::memory::QueryMemoryExceeded),
    /// A vector search whose index exists but is still building (it cannot
    /// serve natively yet) ran out of time on the exact scan it falls back
    /// to. Carries the message with the index's progress. Transient: the
    /// same search succeeds natively once the index is online.
    IndexBuilding(String),
}

impl fmt::Display for ExecError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ExecError::Eval(e) => write!(f, "{}", e),
            ExecError::Storage(e) => write!(f, "storage: {}", e),
            ExecError::Runtime(m) => write!(f, "runtime: {}", m),
            ExecError::Constraint(m) => write!(f, "constraint violation: {}", m),
            ExecError::Timeout => write!(f, "query exceeded the configured timeout"),
            ExecError::Cancelled => write!(f, "query cancelled by administrator"),
            ExecError::RowCap(cap) => {
                write!(f, "query exceeded the configured row cap of {cap}")
            }
            ExecError::MemoryLimit(exceeded) => write!(f, "{exceeded}"),
            ExecError::IndexBuilding(message) => write!(f, "{message}"),
        }
    }
}

impl std::error::Error for ExecError {}

impl ExecError {
    /// `true` if this error is a deliberately-unsupported feature (unknown
    /// function, unimplemented expression form) rather than an internal bug.
    /// Transports use this to surface a typed "not supported" error instead
    /// of a bare 500 / generic storage/eval bucket.
    pub fn is_unsupported(&self) -> bool {
        matches!(
            self,
            ExecError::Eval(e) if e.kind == super::expr::EvalErrorKind::Unsupported
        )
    }
}

impl From<EvalError> for ExecError {
    fn from(e: EvalError) -> Self {
        // Interrupts that fired INSIDE expression evaluation keep the same
        // taxonomy as every other probe site (409 cancelled / 504 timeout),
        // instead of masquerading as a client argument error.
        match e.kind {
            crate::exec::expr::EvalErrorKind::Timeout => ExecError::Timeout,
            crate::exec::expr::EvalErrorKind::Cancelled => ExecError::Cancelled,
            crate::exec::expr::EvalErrorKind::MemoryLimit(exceeded) => {
                ExecError::MemoryLimit(exceeded)
            }
            _ => ExecError::Eval(e),
        }
    }
}

impl From<namidb_storage::Error> for ExecError {
    fn from(e: namidb_storage::Error) -> Self {
        match e {
            // Storage raises its own Timeout when a query's deadline fires
            // mid-decode (cooperative cancellation); surface it as the
            // executor's Timeout, not a generic storage error.
            namidb_storage::Error::Timeout => ExecError::Timeout,
            // The query's memory hook refused a storage read's rows (or a
            // probe saw the process at its ceiling): report the figures the
            // budget recorded.
            namidb_storage::Error::MemoryLimit => crate::exec::memory::scoped_memory_error(),
            other => ExecError::Storage(other),
        }
    }
}

/// Resolve a `SKIP` / `LIMIT` [`RowCount`] to a concrete `u64` at execution
/// time. A `$param` must bind to a non-negative integer; `what` names the
/// clause (`"SKIP"` / `"LIMIT"`) for the error message.
pub(crate) fn resolve_row_count(
    rc: &RowCount,
    params: &Params,
    what: &str,
) -> Result<u64, ExecError> {
    match rc {
        RowCount::Const(n) => Ok(*n),
        RowCount::Param(name) => match params.get(name) {
            Some(RuntimeValue::Integer(n)) if *n >= 0 => Ok(*n as u64),
            Some(RuntimeValue::Integer(_)) => Err(ExecError::Runtime(format!(
                "{what} parameter `${name}` must be non-negative"
            ))),
            Some(other) => Err(ExecError::Runtime(format!(
                "{what} parameter `${name}` must be an integer, got {}",
                other.type_name()
            ))),
            None => Err(ExecError::Runtime(format!(
                "{what} parameter `${name}` not provided"
            ))),
        },
    }
}

/// Do not eagerly reserve memory proportional to a query-controlled
/// `LIMIT`/`SKIP`/`k`. The collection may still grow to the number of rows
/// actually produced, but an enormous bound cannot trigger an allocation
/// before the first candidate exists.
const MAX_EAGER_QUERY_CAPACITY: usize = 64;

/// How many rows a producer loop pushes between two working-memory meter
/// checks (#203). The meter estimates only the rows pushed since the last
/// check, so this bounds the latency of a check, not its total cost.
const METER_STRIDE: usize = 1024;

#[inline]
fn query_initial_capacity(requested: usize, available: usize) -> usize {
    requested.min(available).min(MAX_EAGER_QUERY_CAPACITY)
}

#[inline]
pub(crate) fn row_count_as_usize(value: u64) -> usize {
    usize::try_from(value).unwrap_or(usize::MAX)
}

#[inline]
pub(crate) fn row_window_bound(skip: u64, limit: u64) -> usize {
    row_count_as_usize(skip).saturating_add(row_count_as_usize(limit))
}

/// Execute `plan` against `snapshot`, returning all result rows.
///
/// Dispatches to the flat-row path or the factorised path depending on
/// [`factorize_enabled`] (env var `NAMIDB_FACTORIZE`). Both paths emit
/// the same row set; the factor path defers materialisation and avoids
/// the per-edge `BTreeMap` clone in multi-hop Expand chains (RFC-017).
pub async fn execute(
    plan: &LogicalPlan,
    snapshot: &Snapshot<'_>,
    params: &Params,
) -> Result<Vec<Row>, ExecError> {
    namidb_core::profile_scope!("walker::execute");
    // 3.7: correlated subquery answers and bound-end edge sets are reused
    // within this one read statement (see `subquery_memo`).
    crate::exec::subquery_memo::scope(snapshot, async {
        if factorize_enabled() {
            execute_factor_path(plan, snapshot, params).await
        } else {
            execute_flat_path(plan, snapshot, params).await
        }
    })
    .await
}

/// Like [`execute`], but bounded by an optional wall-clock `deadline` and
/// an optional `row_cap` (the maximum rows any single operator may
/// materialise).
///
/// The server derives both from its read query timeout and row cap. When
/// set, the executor returns [`ExecError::Timeout`] if a long scan / expand
/// or the operator dispatch crosses the deadline, or [`ExecError::RowCap`]
/// if an operator would exceed the cap. `None`/`None` is unbounded and
/// behaves exactly like [`execute`].
pub async fn execute_with_limits(
    plan: &LogicalPlan,
    snapshot: &Snapshot<'_>,
    params: &Params,
    deadline: Option<std::time::Instant>,
    row_cap: Option<usize>,
) -> Result<Vec<Row>, ExecError> {
    // 3.6 c-plan: a result that provably holds more rows than the cap is
    // refused before any of it is read.
    crate::exec::early_refusal::refuse_over_row_cap(plan, snapshot, params, row_cap)?;
    crate::exec::limits::with_limits(
        deadline,
        row_cap,
        crate::exec::in_sets::with_param_sets(params, execute(plan, snapshot, params)),
    )
    .await
}

/// Always-flat entry point — bypasses the `NAMIDB_FACTORIZE` env check.
/// Used by parity tests to compare the two paths side-by-side without
/// global env mutation.
pub async fn execute_flat_path(
    plan: &LogicalPlan,
    snapshot: &Snapshot<'_>,
    params: &Params,
) -> Result<Vec<Row>, ExecError> {
    let routing = crate::exec::routing_cache::routing(plan);
    execute_inner_with_routing(plan, snapshot, params, None, &routing).await
}

/// Always-factor entry point — bypasses the `NAMIDB_FACTORIZE` env check.
/// Executes the factor plan recursively and materialises every leaf into
/// a flat `Row` at the root sink. Used by parity tests.
pub async fn execute_factor_path(
    plan: &LogicalPlan,
    snapshot: &Snapshot<'_>,
    params: &Params,
) -> Result<Vec<Row>, ExecError> {
    let routing = crate::exec::routing_cache::routing(plan);
    let mem_base = crate::exec::memory::frame_base();
    let set = execute_factor_inner_with_routing(plan, snapshot, params, None, &routing).await?;
    crate::exec::limits::check_row_cap(set.cardinality())?;
    // Every factor operator settles its set; the root's rows are metered as
    // they are materialised and replace the set's charge (#203).
    let rows = materialize_metered(set)?;
    if let Some(base) = mem_base {
        crate::exec::memory::settle(base, &rows, crate::exec::memory::OutputKind::Replaced)?;
    }
    Ok(rows)
}

pub(crate) fn execute_inner_with_routing<'a>(
    plan: &'a LogicalPlan,
    snapshot: &'a Snapshot<'_>,
    params: &'a Params,
    outer: Option<&'a Row>,
    routing: &'a PlanRouting,
) -> BoxFuture<'a, Result<Vec<Row>, ExecError>> {
    async move {
        // Deadline guard (read query timeout): one cheap check per operator
        // invocation, so a deeply recursive plan is bounded between operators
        // even before the long scan / expand loops below check it themselves.
        crate::exec::limits::check_deadline()?;
        // PROFILE hook: when the caller wrapped this `execute` in a
        // `ProfileCollector` scope, time every operator and stash the
        // result against its node pointer. The pointer is stable for
        // the duration of one `execute` because the plan is borrowed
        // for `'a` and not mutated; `profile_query_tree` consults the
        // same collector to attribute stats per operator.
        let profile_start = crate::profile::collector_present().then(std::time::Instant::now);
        let mem_base = crate::exec::memory::frame_base();
        // 3.7: nothing an earlier operator handed over can reach this
        // boundary; only what this operator hands over as it returns.
        crate::exec::memory::clear_handed();
        // 3.6 fpl: a memory stop names the operator it happened in.
        let result = execute_operator(plan, snapshot, params, outer, routing)
            .await
            .map_err(|e| crate::exec::memory::attribute(e, plan.operator_name(), None));
        // Row-cap guard: bound the rows any single operator hands up. This
        // covers every operator uniformly (NodeScan, Expand, CrossProduct,
        // HashJoin, Unwind, ...); the most explosive producers also fail
        // fast before fully materialising (see CrossProduct's pre-check and
        // the Expand accumulation loop).
        if let Ok(rows) = &result {
            if let Err(e) = crate::exec::limits::check_row_cap(rows.len()) {
                crate::exec::memory::clear_handed();
                return Err(e);
            }
            // Working-memory guard (#203): charge the finished output and
            // release the inputs it was built from. Growth meters inside the
            // big producers already failed fast if the operator outgrew the
            // budget mid-flight; this boundary check covers every operator.
            if let Some(base) = mem_base {
                // 3.6 c-plan: an aggregate's memory stop counts the rows it
                // read (set where it folds them), not the groups it built.
                let produced =
                    (!matches!(plan, LogicalPlan::Aggregate { .. })).then_some(rows.len());
                // 3.7: an operator whose meter counted its rows as it built
                // them handed that tally over; it replaces the estimate.
                crate::exec::memory::settle_operator(
                    base,
                    rows,
                    operator_output_kind(plan),
                    plan as *const LogicalPlan as *const (),
                )
                .map_err(|e| crate::exec::memory::attribute(e, plan.operator_name(), produced))?;
            }
        }
        crate::exec::memory::clear_handed();
        if let Some(start) = profile_start {
            if let Ok(rows) = &result {
                crate::profile::record_op(plan, start.elapsed(), rows.len() as u64);
            }
        }
        result
    }
    .boxed()
}

/// How an operator's output relates to its inputs, for the working-memory
/// boundary in [`execute_inner_with_routing`]. Operators that only move or
/// drop input rows are not re-estimated; everything that builds new rows is.
fn operator_output_kind(plan: &LogicalPlan) -> crate::exec::memory::OutputKind {
    use crate::exec::memory::OutputKind;
    match plan {
        LogicalPlan::Filter { .. }
        | LogicalPlan::SemiApply { .. }
        | LogicalPlan::HashSemiJoin { .. }
        | LogicalPlan::Union { all: true, .. } => OutputKind::Moved,
        LogicalPlan::TopN { .. } | LogicalPlan::Distinct { .. } | LogicalPlan::Union { .. } => {
            OutputKind::Replaced
        }
        // A consuming projection frees each input row as it projects it.
        LogicalPlan::Project {
            distinct: false, ..
        } if crate::exec::pipeline::row_pipeline_enabled() => OutputKind::Replaced,
        // 3.6 fpl: a streamed aggregate folds and drops each input row, so
        // its peak is the larger of input and output, not their sum.
        LogicalPlan::Aggregate { aggregations, .. }
            if aggregate_accounting_enabled()
                && (aggregations_stream(aggregations) || aggregations_fold(aggregations)) =>
        {
            OutputKind::Replaced
        }
        _ => OutputKind::Additive,
    }
}

/// 3.6 fpl: [`crate::exec::plan_routes::Route::AggregateAccounting`].
pub(crate) fn aggregate_accounting_enabled() -> bool {
    crate::exec::plan_routes::enabled(crate::exec::plan_routes::Route::AggregateAccounting)
}

/// The operator dispatch behind [`execute_inner_with_routing`], kept apart so
/// an arm that returns early still passes through the boundary guards.
fn execute_operator<'a>(
    plan: &'a LogicalPlan,
    snapshot: &'a Snapshot<'_>,
    params: &'a Params,
    outer: Option<&'a Row>,
    routing: &'a PlanRouting,
) -> BoxFuture<'a, Result<Vec<Row>, ExecError>> {
    async move {
        match plan {
            LogicalPlan::Empty => Ok(vec![Row::new()]),

            LogicalPlan::Argument { bindings } => {
                let outer = outer.ok_or_else(|| {
                    ExecError::Runtime(
 "Argument operator requires an outer row from a containing SemiApply / PatternList".into(),
 )
                })?;
                let mut row = Row::new();
                for name in bindings {
                    if let Some(v) = outer.get(name) {
                        row.set(name.clone(), v.clone());
                    }
                }
                Ok(vec![row])
            }

            LogicalPlan::SemiApply {
                input,
                subplan,
                negated,
            } => {
                let rows =
                    execute_inner_with_routing(input, snapshot, params, outer, routing).await?;
                if rows.len() > 1
                    && crate::exec::subquery_memo::batch_enabled()
                    && semi_batchable(subplan)
                {
                    return semi_apply_batched(rows, subplan, *negated, snapshot, params, routing)
                        .await;
                }
                if crate::exec::graph_routes::enabled(
                    crate::exec::graph_routes::Switch::SemiApplyCapped,
                ) {
                    return semi_apply_capped(rows, subplan, *negated, snapshot, params, routing)
                        .await;
                }
                let mut out = Vec::with_capacity(rows.len());
                let mark = crate::exec::memory::frame_base();
                for row in rows {
                    let key = crate::exec::subquery_memo::key_for(
                        snapshot,
                        subplan,
                        crate::exec::subquery_memo::MemoKind::Exists,
                        &row,
                        None,
                    );
                    let memoised = key
                        .as_ref()
                        .and_then(|key| crate::exec::subquery_memo::lookup(snapshot, key));
                    let matched =
                        if let Some(crate::exec::subquery_memo::Memoised::Exists(matched)) =
                            memoised
                        {
                            matched
                        } else {
                            let sub_rows = execute_inner_with_routing(
                                subplan,
                                snapshot,
                                params,
                                Some(&row),
                                routing,
                            )
                            .await?;
                            let matched = !sub_rows.is_empty();
                            // The per-row subquery output is dropped right here.
                            drop(sub_rows);
                            if let Some(key) = key {
                                crate::exec::subquery_memo::store(
                                    snapshot,
                                    key,
                                    crate::exec::subquery_memo::Memoised::Exists(matched),
                                );
                            }
                            matched
                        };
                    crate::exec::memory::restore(mark);
                    let keep = if *negated { !matched } else { matched };
                    if keep {
                        out.push(row);
                    }
                }
                Ok(out)
            }

            LogicalPlan::Apply {
                input,
                subplan,
                optional,
            } => {
                let rows =
                    execute_inner_with_routing(input, snapshot, params, outer, routing).await?;
                apply_rows_keep(
                    rows,
                    subplan,
                    optional.as_deref(),
                    snapshot,
                    params,
                    routing,
                    None,
                    routing.carry_keep(plan),
                )
                .await
            }

            LogicalPlan::Create { .. }
            | LogicalPlan::Merge { .. }
            | LogicalPlan::Set { .. }
            | LogicalPlan::Remove { .. }
            | LogicalPlan::Delete { .. }
            | LogicalPlan::Foreach { .. } => Err(ExecError::Runtime(
                "write operators require execute_write(plan, &mut WriterSession, params)"
                    .to_string(),
            )),

            LogicalPlan::MultiwayJoin { .. } => Err(ExecError::Runtime(
                "MultiwayJoin requires the factorised executor; \
                 set NAMIDB_FACTORIZE=1 (RFC-024)"
                    .to_string(),
            )),

            LogicalPlan::VectorSearch {
                label,
                alias,
                property,
                query,
                k,
                distance,
                score_alias,
                post_filter,
            } => {
                flat_vector_search(
                    snapshot,
                    label.as_deref(),
                    alias,
                    property,
                    query,
                    k,
                    *distance,
                    score_alias,
                    post_filter.as_ref(),
                    params,
                )
                .await
            }

            LogicalPlan::CallProcedure {
                namespace,
                name,
                args,
                yield_items,
                limit_hint,
                node_projection,
            } => {
                let hints = ProcedureHints {
                    limit_hint: limit_hint.as_ref(),
                    node_projection,
                };
                // 3.6 fpl: a CALL after other clauses reads its arguments from
                // the row it runs for (see `procedure_apply`).
                let bound = match outer {
                    Some(row) => crate::exec::procedure_apply::bind_args(args, row, params)?,
                    None => None,
                };
                let (args, params) = match &bound {
                    Some((args, bound_params)) => (args.as_slice(), bound_params),
                    None => (args.as_slice(), params),
                };
                flat_call_procedure(
                    namespace.as_deref(),
                    name,
                    args,
                    yield_items,
                    &hints,
                    snapshot,
                    params,
                )
                .await
            }

            LogicalPlan::PatternList {
                input,
                subplan,
                projection,
                alias,
            } => {
                let rows =
                    execute_inner_with_routing(input, snapshot, params, outer, routing).await?;
                let mut out = Vec::with_capacity(rows.len());
                let mark = crate::exec::memory::frame_base();
                let mut meter = crate::exec::memory::GrowthMeter::new();
                let mut guard = crate::exec::limits::DeadlineProbe::new();
                for row in rows {
                    let key = crate::exec::subquery_memo::key_for(
                        snapshot,
                        subplan,
                        crate::exec::subquery_memo::MemoKind::List,
                        &row,
                        Some(projection),
                    );
                    let memoised = key
                        .as_ref()
                        .and_then(|key| crate::exec::subquery_memo::lookup(snapshot, key));
                    let list = if let Some(crate::exec::subquery_memo::Memoised::List(list)) =
                        memoised
                    {
                        guard.tick()?;
                        list.as_ref().clone()
                    } else {
                        let inner_rows = execute_inner_with_routing(
                            subplan,
                            snapshot,
                            params,
                            Some(&row),
                            routing,
                        )
                        .await?;
                        let mut list = Vec::with_capacity(inner_rows.len());
                        for inner in inner_rows {
                            guard.tick()?;
                            list.push(evaluate(projection, &inner, params)?);
                        }
                        if let Some(key) = key {
                            crate::exec::subquery_memo::store(
                                snapshot,
                                key,
                                crate::exec::subquery_memo::Memoised::List(Arc::new(list.clone())),
                            );
                        }
                        list
                    };
                    // The inner rows are gone; the list they produced is
                    // metered as part of this operator's output instead.
                    crate::exec::memory::restore(mark);
                    if meter.active() {
                        meter.add(crate::exec::memory::estimate_values_bytes(&list))?;
                    }
                    let mut new_row = row;
                    new_row.set(alias.clone(), RuntimeValue::List(list));
                    out.push(new_row);
                }
                Ok(out)
            }

            LogicalPlan::NodeScan {
                label,
                alias,
                predicates,
                projection,
            } => {
                let limit = row_cap_scan_limit(snapshot, label.as_deref());
                if let Some(all) = pushed_scan_predicates(plan, predicates) {
                    return scan_nodes_with_runtime_predicates(
                        snapshot,
                        label.as_deref(),
                        alias,
                        &all,
                        projection.as_deref(),
                        limit,
                    )
                    .await;
                }
                scan_nodes(
                    snapshot,
                    label.as_deref(),
                    alias,
                    predicates,
                    projection.as_deref(),
                    limit,
                )
                .await
            }

            LogicalPlan::NodeById {
                input,
                label,
                alias,
                id,
            } => {
                let input_rows =
                    execute_inner_with_routing(input, snapshot, params, outer, routing).await?;
                let keep = routing.target_projection(alias, None);
                let mut keyed = Vec::with_capacity(input_rows.len());
                for row in input_rows {
                    if let Some(node_id) = seek_node_id(&evaluate(id, &row, params)?) {
                        keyed.push((row, node_id));
                    }
                }
                let ids: Vec<NodeId> = keyed.iter().map(|(_, node_id)| *node_id).collect();
                let found = snapshot
                    .batch_lookup_nodes(label.as_deref().unwrap_or(""), &ids)
                    .await?;
                let mut out = Vec::with_capacity(keyed.len());
                let mut guard = crate::exec::limits::DeadlineProbe::new();
                for ((mut row, _), view) in keyed.into_iter().zip(found) {
                    guard.tick()?;
                    if let Some(view) = view {
                        row.set(alias.clone(), projected_node(view, keep));
                        out.push(row);
                    }
                }
                Ok(out)
            }

            LogicalPlan::NodeByPropertyTuple {
                input,
                label,
                alias,
                properties,
                values,
            } => {
                let input_rows =
                    execute_inner_with_routing(input, snapshot, params, outer, routing).await?;
                let keep = routing.target_projection(alias, None);
                let mut out = Vec::new();
                for row in input_rows {
                    let member_values = values
                        .iter()
                        .map(|value| evaluate(value, &row, params))
                        .collect::<Result<Vec<_>, _>>()?;
                    for view in lookup_nodes_by_property_tuple_via_scan(
                        snapshot,
                        label,
                        properties,
                        &member_values,
                    )
                    .await?
                    {
                        let mut new_row = row.clone();
                        new_row.set(alias.clone(), projected_node(view, keep));
                        out.push(new_row);
                    }
                }
                Ok(out)
            }

            LogicalPlan::NodeByPropertyValue {
                input,
                label,
                alias,
                property,
                value,
                multi,
            } => {
                let input_rows =
                    execute_inner_with_routing(input, snapshot, params, outer, routing).await?;
                let keep = routing.target_projection(alias, None);

                if *multi && label.is_empty() {
                    // A label-agnostic correlated lookup may fan out across
                    // equal values held by different labels. Evaluate the
                    // complete input first, then resolve every String value in
                    // one storage batch. The storage result is aligned to the
                    // String subsequence (including duplicate values/misses);
                    // NULL and unsupported runtime types retain their exact
                    // existing semantics below without disturbing alignment.
                    let evaluated_rows = input_rows
                        .into_iter()
                        .map(|row| {
                            let lookup_value = evaluate(value, &row, params)?;
                            Ok::<_, ExecError>((row, lookup_value))
                        })
                        .collect::<Result<Vec<_>, _>>()?;
                    let string_values = evaluated_rows
                        .iter()
                        .filter_map(|(_, lookup_value)| match lookup_value {
                            RuntimeValue::String(value) => Some(value.clone()),
                            _ => None,
                        })
                        .collect::<Vec<_>>();
                    let batch_results = if string_values.is_empty() {
                        Vec::new()
                    } else {
                        snapshot
                            .batch_lookup_nodes_by_property_any_label(property, &string_values)
                            .await
                            .map_err(ExecError::from)?
                    };
                    if batch_results.len() != string_values.len() {
                        return Err(ExecError::Runtime(format!(
                            "batch property lookup returned {} results for {} values",
                            batch_results.len(),
                            string_values.len()
                        )));
                    }

                    let mut batch_results = batch_results.into_iter();
                    let mut out = Vec::new();
                    let mut guard = crate::exec::limits::DeadlineProbe::new();
                    // 3.6 fpl: one scan fallback for all declined values.
                    let mut memo = crate::exec::correlated_probe::ProbeMemo::default();
                    for (row, lookup_value) in evaluated_rows {
                        guard.tick()?;
                        let matches = match lookup_value {
                            RuntimeValue::String(_) => batch_results.next().ok_or_else(|| {
                                ExecError::Runtime(
                                    "batch property lookup result alignment was lost".into(),
                                )
                            })?,
                            RuntimeValue::Null => Vec::new(),
                            other => {
                                memo.lookup(snapshot, label, property, &other, false)
                                    .await?
                            }
                        };
                        for view in matches {
                            let mut new_row = row.clone();
                            new_row.set(alias.clone(), projected_node(view, keep));
                            out.push(new_row);
                        }
                    }
                    return Ok(out);
                }

                if !*multi {
                    // Correlated unique String probes share one storage pass.
                    // Evaluate every RHS before I/O so an expression error
                    // cannot leave a partially-consumed lookup batch.
                    let evaluated_rows = input_rows
                        .into_iter()
                        .map(|row| {
                            let lookup_value = evaluate(value, &row, params)?;
                            Ok::<_, ExecError>((row, lookup_value))
                        })
                        .collect::<Result<Vec<_>, _>>()?;
                    let string_values = evaluated_rows
                        .iter()
                        .filter_map(|(_, lookup_value)| match lookup_value {
                            RuntimeValue::String(value) => Some(value.clone()),
                            _ => None,
                        })
                        .collect::<Vec<_>>();
                    let batch_results = if string_values.is_empty() {
                        Vec::new()
                    } else {
                        snapshot
                            .batch_lookup_nodes_by_property(label, property, &string_values)
                            .await
                            .map_err(ExecError::from)?
                    };
                    if batch_results.len() != string_values.len() {
                        return Err(ExecError::Runtime(format!(
                            "batch property lookup returned {} results for {} values",
                            batch_results.len(),
                            string_values.len()
                        )));
                    }

                    let mut batch_results = batch_results.into_iter();
                    let mut out = Vec::with_capacity(evaluated_rows.len());
                    // Materialising each found node is the costly step once
                    // the lookup batch is in: probe the guards as it runs.
                    let mut guard = crate::exec::limits::DeadlineProbe::new();
                    // 3.6 fpl: one scan fallback for all declined values.
                    let mut memo = crate::exec::correlated_probe::ProbeMemo::default();
                    let prefetched = memo
                        .prefetch(
                            snapshot,
                            label,
                            property,
                            evaluated_rows.iter().map(|(_, value)| value),
                        )
                        .await?;
                    for (row, lookup_value) in evaluated_rows {
                        guard.tick()?;
                        let found = if matches!(&lookup_value, RuntimeValue::String(_)) {
                            batch_results.next().ok_or_else(|| {
                                ExecError::Runtime(
                                    "batch property lookup result alignment was lost".into(),
                                )
                            })?
                        } else if let Some(views) = prefetched.matches(&lookup_value, true) {
                            views.into_iter().next()
                        } else {
                            memo.lookup(snapshot, label, property, &lookup_value, true)
                                .await?
                                .into_iter()
                                .next()
                        };
                        if let Some(view) = found {
                            let mut new_row = row;
                            new_row.set(alias.clone(), projected_node(view, keep));
                            out.push(new_row);
                        }
                    }
                    return Ok(out);
                }

                // Labeled non-unique String lookups batch the WHOLE input:
                // one claimant pass + one multi-value probe per SST + one
                // batched confirm, mirroring the unique arm (item 63 — the
                // per-row loop was 70x slower on identical data). Non-String
                // values keep the per-row exact route below.
                let batched_multi: Option<Vec<Vec<namidb_storage::NodeView>>> =
                    if *multi && !label.is_empty() {
                        let string_values: Vec<String> = input_rows
                            .iter()
                            .filter_map(|row| match evaluate(value, row, params) {
                                Ok(RuntimeValue::String(s)) => Some(s),
                                _ => None,
                            })
                            .collect();
                        if string_values.is_empty() {
                            None
                        } else {
                            Some(
                                snapshot
                                    .batch_lookup_nodes_by_property_multi(
                                        label,
                                        property,
                                        &string_values,
                                    )
                                    .await
                                    .map_err(ExecError::from)?,
                            )
                        }
                    } else {
                        None
                    };
                let mut batched_multi = batched_multi.map(|groups| groups.into_iter());

                let mut out = Vec::with_capacity(input_rows.len());
                let mut guard = crate::exec::limits::DeadlineProbe::new();
                // 3.6 fpl: one scan fallback for all declined values.
                let mut memo = crate::exec::correlated_probe::ProbeMemo::default();
                // Non-String values of a labeled lookup: resolved through
                // the index in batches up front.
                let prefetched = if *multi && !label.is_empty() {
                    let evaluated = input_rows
                        .iter()
                        .filter_map(|row| evaluate(value, row, params).ok())
                        .collect::<Vec<_>>();
                    memo.prefetch(snapshot, label, property, evaluated.iter())
                        .await?
                } else {
                    Default::default()
                };
                for row in input_rows {
                    guard.tick()?;
                    let lookup_val = evaluate(value, &row, params)?;
                    if *multi {
                        // Non-unique indexed property: fan out one row per
                        // matching node.
                        let views = match (&lookup_val, &mut batched_multi) {
                            (RuntimeValue::String(_), Some(groups)) => {
                                groups.next().ok_or_else(|| {
                                    ExecError::Runtime(
                                        "batched property lookup alignment was lost".into(),
                                    )
                                })?
                            }
                            _ => match prefetched.matches(&lookup_val, false) {
                                Some(views) => views,
                                None => {
                                    memo.lookup(snapshot, label, property, &lookup_val, false)
                                        .await?
                                }
                            },
                        };
                        for view in views {
                            let mut new_row = row.clone();
                            new_row.set(alias.clone(), projected_node(view, keep));
                            out.push(new_row);
                        }
                    } else if let Some(view) =
                        lookup_node_by_property_via_scan(snapshot, label, property, &lookup_val)
                            .await?
                    {
                        let mut new_row = row;
                        new_row.set(alias.clone(), projected_node(view, keep));
                        out.push(new_row);
                    }
                }
                Ok(out)
            }

            LogicalPlan::Filter { input, predicate } => {
                let rows = match scan_under_filter(input, predicate, params) {
                    // 3.7: the label scan right below takes the filter's
                    // simple property-versus-parameter conjuncts and tests
                    // them before it builds a node. It still runs as its own
                    // operator (row cap, memory, profile), and the filter
                    // still runs above it.
                    Some(pushed) => {
                        SCAN_PUSHED
                            .scope(
                                (input.as_ref() as *const LogicalPlan as usize, pushed),
                                execute_inner_with_routing(input, snapshot, params, outer, routing),
                            )
                            .await?
                    }
                    None => {
                        execute_inner_with_routing(input, snapshot, params, outer, routing).await?
                    }
                };
                let mut out = Vec::with_capacity(rows.len());
                let mut guard = crate::exec::limits::DeadlineProbe::new();
                for row in rows {
                    guard.tick()?;
                    let v = evaluate(predicate, &row, params)?;
                    if v.as_bool() == Some(true) {
                        out.push(row);
                    }
                }
                Ok(out)
            }

            LogicalPlan::Project {
                input,
                items,
                distinct,
                discard_input_bindings,
            } => {
                // NDB-04: DISTINCT over endpoint-only projections of a
                // var-length expand runs as a visited-set BFS instead of
                // the exponential trail enumeration.
                if *distinct {
                    if let Some(rows) = try_execute_endpoint_distinct_project(
                        input,
                        items,
                        *discard_input_bindings,
                        snapshot,
                        params,
                        outer,
                        routing,
                        None,
                    )
                    .await?
                    {
                        return Ok(rows);
                    }
                }
                let rows =
                    execute_inner_with_routing(input, snapshot, params, outer, routing).await?;
                let (projected, tally) = if crate::exec::pipeline::row_pipeline_enabled() {
                    project_rows_owned_tallied(rows, items, *discard_input_bindings, params)?
                } else {
                    (
                        project_rows(&rows, items, *discard_input_bindings, params)?,
                        None,
                    )
                };
                if *distinct {
                    dedup_rows(projected)
                } else {
                    crate::exec::memory::hand_off(
                        plan as *const LogicalPlan as *const (),
                        &projected,
                        tally,
                    );
                    Ok(projected)
                }
            }

            LogicalPlan::DiscardResult { input } => {
                let _ = execute_inner_with_routing(input, snapshot, params, outer, routing).await?;
                Ok(Vec::new())
            }

            LogicalPlan::TopN {
                input,
                keys,
                skip,
                limit,
            } => {
                // Resolve `$param` SKIP/LIMIT against the bound params before
                // anything reads them numerically.
                let skip = resolve_row_count(skip, params, "SKIP")?;
                let limit = resolve_row_count(limit, params, "LIMIT")?;
                // LIMIT-pushdown: with no ORDER BY (keys empty) and a finite
                // limit, the child only needs its first `skip + limit` rows.
                // Run it under a row budget (`execute_capped`) so an
                // Expand/NodeScan can stop early instead of materialising its
                // full output before we truncate. Any plan shape the budget
                // can't safely cross falls back to full execution inside
                // `execute_capped`, so the worst case equals today's
                // behaviour. The sort/skip/take below are unchanged — they
                // still truncate the (possibly over-shooting) result exactly.
                if !keys.is_empty() && limit != u64::MAX {
                    // The indexed prefix returns the window itself, ordered
                    // and with SKIP applied.
                    if let Some(rows) = try_indexed_ordered_node_prefix(
                        input, keys, snapshot, params, skip, limit, routing,
                    )
                    .await?
                    {
                        return Ok(rows);
                    }
                    // Any other key over a label scan: read the key columns
                    // only, keep a bounded heap, hydrate the window.
                    if let Some(rows) = super::late_topn::try_late_hydrated_topn(
                        input,
                        keys,
                        snapshot,
                        params,
                        row_count_as_usize(skip),
                        row_count_as_usize(limit),
                        &routing.row_label_aliases,
                    )
                    .await?
                    {
                        return Ok(rows);
                    }
                }
                // 3.7: a chain of expansions streams through its Filters
                // and Projects into a bounded heap (single hops are left to
                // the paged route below first).
                if limit != u64::MAX {
                    if let Some(rows) = super::stream_pipe::try_streamed_topn(
                        input,
                        keys,
                        row_count_as_usize(skip),
                        row_count_as_usize(limit),
                        snapshot,
                        params,
                        outer,
                        routing,
                        true,
                    )
                    .await?
                    {
                        return Ok(rows);
                    }
                }
                // 3.6 ftrav: a paged single hop hydrates only its page.
                if let Some(rows) = super::rel_page::try_late_page(
                    input, keys, skip, limit, snapshot, params, outer, routing,
                )
                .await?
                {
                    return Ok(rows);
                }
                // 3.7: stream an expansion through its Filters into a bounded
                // heap, binding the endpoints of the window only.
                if limit != u64::MAX {
                    if let Some(rows) = super::stream_pipe::try_streamed_topn(
                        input,
                        keys,
                        row_count_as_usize(skip),
                        row_count_as_usize(limit),
                        snapshot,
                        params,
                        outer,
                        routing,
                        false,
                    )
                    .await?
                    {
                        return Ok(rows);
                    }
                }
                let mut rows = if keys.is_empty() && limit != u64::MAX {
                    let cap = row_window_bound(skip, limit);
                    execute_capped(input, snapshot, params, outer, routing, cap).await?
                } else {
                    execute_inner_with_routing(input, snapshot, params, outer, routing).await?
                };
                if !keys.is_empty() {
                    // Bounded top-k when a finite LIMIT keeps fewer rows than the
                    // input has: O(n log k) heap instead of a full O(n log n)
                    // sort of every row (identical result — same stable order).
                    let bound = row_count_as_usize(skip).saturating_add(if limit == u64::MAX {
                        usize::MAX
                    } else {
                        row_count_as_usize(limit)
                    });
                    if bound != usize::MAX && bound < rows.len() {
                        rows = bounded_topk(rows, keys, params, bound)?;
                    } else {
                        sort_rows(&mut rows, keys, params)?;
                    }
                }
                let skip = row_count_as_usize(skip);
                if skip >= rows.len() {
                    return Ok(Vec::new());
                }
                let mut iter = rows.into_iter().skip(skip);
                let take = if limit == u64::MAX {
                    usize::MAX
                } else {
                    row_count_as_usize(limit)
                };
                let mut out = Vec::with_capacity(take.min(64));
                for _ in 0..take {
                    match iter.next() {
                        Some(r) => out.push(r),
                        None => break,
                    }
                }
                Ok(out)
            }

            LogicalPlan::Distinct { input } => {
                let rows =
                    execute_inner_with_routing(input, snapshot, params, outer, routing).await?;
                dedup_rows(rows)
            }

            LogicalPlan::Union { left, right, all } => {
                let mut l =
                    execute_inner_with_routing(left, snapshot, params, outer, routing).await?;
                let r = execute_inner_with_routing(right, snapshot, params, outer, routing).await?;
                l.extend(r);
                if *all {
                    Ok(l)
                } else {
                    dedup_rows(l)
                }
            }

            LogicalPlan::CrossProduct { left, right } => {
                let l = execute_inner_with_routing(left, snapshot, params, outer, routing).await?;
                let r = execute_inner_with_routing(right, snapshot, params, outer, routing).await?;
                // Pre-check the multiplicative size before building the
                // product Vec, so a runaway cross product aborts instead of
                // allocating `l.len() * r.len()` rows first.
                crate::exec::limits::check_row_cap(l.len().saturating_mul(r.len()))?;
                cross_product(l, r)
            }

            LogicalPlan::HashJoin {
                build,
                probe,
                on,
                residual,
            } => {
                // Build phase: materialise hash table over build-side keys.
                // We use the existing row fingerprint machinery as the
                // key — it is the same canonical form used by Distinct,
                // so semantics match Cypher 3VL elsewhere.
                let build_rows =
                    execute_inner_with_routing(build, snapshot, params, outer, routing).await?;
                let mut table: std::collections::HashMap<Vec<String>, Vec<Row>> =
                    std::collections::HashMap::new();
                // Build, probe and the joined-row fan-out are pure CPU over
                // materialised rows: probe the deadline / cancel inside them.
                let mut guard = crate::exec::limits::DeadlineProbe::new();
                for row in build_rows {
                    guard.tick()?;
                    let mut key = Vec::with_capacity(on.len());
                    let mut has_null = false;
                    for jk in on {
                        let v = evaluate(&jk.build_side, &row, params)?;
                        if matches!(v, RuntimeValue::Null) {
                            has_null = true;
                            break;
                        }
                        key.push(fingerprint_value(&v));
                    }
                    if has_null {
                        continue; // NULL key never matches (3VL).
                    }
                    table.entry(key).or_default().push(row);
                }
                // Probe phase: stream probe-side, look up each row, emit
                // joined tuples passing residual.
                let probe_rows =
                    execute_inner_with_routing(probe, snapshot, params, outer, routing).await?;
                let mut out = Vec::new();
                let mut meter = crate::exec::memory::GrowthMeter::new();
                for prow in probe_rows {
                    guard.tick()?;
                    // One probe row can join many build rows; account the
                    // joined rows pushed for the previous one (#203).
                    meter.observe(&out)?;
                    let mut key = Vec::with_capacity(on.len());
                    let mut has_null = false;
                    for jk in on {
                        let v = evaluate(&jk.probe_side, &prow, params)?;
                        if matches!(v, RuntimeValue::Null) {
                            has_null = true;
                            break;
                        }
                        key.push(fingerprint_value(&v));
                    }
                    if has_null {
                        continue;
                    }
                    if let Some(matches) = table.get(&key) {
                        for brow in matches {
                            guard.tick()?;
                            let mut combined = brow.clone();
                            for (k, v) in &prow.bindings {
                                combined.bindings.insert(k.clone(), v.clone());
                            }
                            if let Some(res) = residual {
                                // False / NULL silently drop the joined row.
                                if let RuntimeValue::Bool(true) = evaluate(res, &combined, params)?
                                {
                                    out.push(combined);
                                }
                            } else {
                                out.push(combined);
                            }
                        }
                    }
                }
                Ok(out)
            }

            LogicalPlan::HashSemiJoin {
                outer: outer_plan,
                inner: inner_plan,
                on,
                negated,
                residual,
            } => {
                // Build phase: execute inner ONCE (no outer correlation),
                // hash each row by the JoinKey::build_side fingerprint.
                let inner_rows = match semi_join_build(
                    inner_plan,
                    on,
                    residual.as_ref(),
                    snapshot,
                    params,
                    outer,
                    routing,
                )
                .await?
                {
                    Some(rows) => rows,
                    None => {
                        execute_inner_with_routing(inner_plan, snapshot, params, outer, routing)
                            .await?
                    }
                };
                let mut key_set: std::collections::HashSet<Vec<String>> =
                    std::collections::HashSet::new();
                let mut residual_index: std::collections::HashMap<Vec<String>, Vec<Row>> =
                    std::collections::HashMap::new();
                let mut guard = crate::exec::limits::DeadlineProbe::new();
                for row in inner_rows {
                    guard.tick()?;
                    let mut key = Vec::with_capacity(on.len());
                    let mut has_null = false;
                    for jk in on {
                        let v = evaluate(&jk.build_side, &row, params)?;
                        if matches!(v, RuntimeValue::Null) {
                            has_null = true;
                            break;
                        }
                        key.push(fingerprint_value(&v));
                    }
                    if has_null {
                        continue;
                    }
                    if residual.is_some() {
                        residual_index.entry(key.clone()).or_default().push(row);
                    }
                    key_set.insert(key);
                }

                // Probe phase: stream outer, lookup, emit per (matched,
                // negated) truth table.
                let outer_rows =
                    execute_inner_with_routing(outer_plan, snapshot, params, outer, routing)
                        .await?;
                let mut out = Vec::with_capacity(outer_rows.len());
                for orow in outer_rows {
                    guard.tick()?;
                    let mut key = Vec::with_capacity(on.len());
                    let mut has_null = false;
                    for jk in on {
                        let v = evaluate(&jk.probe_side, &orow, params)?;
                        if matches!(v, RuntimeValue::Null) {
                            has_null = true;
                            break;
                        }
                        key.push(fingerprint_value(&v));
                    }
                    let matched = if has_null {
                        false
                    } else if let Some(res) = residual {
                        // Residual semantics: at least one inner row whose
                        // residual evaluates to true.
                        match residual_index.get(&key) {
                            Some(inner_rows) => {
                                let mut any = false;
                                for irow in inner_rows {
                                    guard.tick()?;
                                    let mut combined = irow.clone();
                                    for (k, v) in &orow.bindings {
                                        combined.bindings.insert(k.clone(), v.clone());
                                    }
                                    if let RuntimeValue::Bool(true) =
                                        evaluate(res, &combined, params)?
                                    {
                                        any = true;
                                        break;
                                    }
                                }
                                any
                            }
                            None => false,
                        }
                    } else {
                        key_set.contains(&key)
                    };
                    let keep = if *negated { !matched } else { matched };
                    if keep {
                        out.push(orow);
                    }
                }
                Ok(out)
            }

            LogicalPlan::Unwind { input, list, alias } => {
                let rows =
                    execute_inner_with_routing(input, snapshot, params, outer, routing).await?;
                let mut out = Vec::new();
                let mut meter = crate::exec::memory::GrowthMeter::new();
                // 3.6: drop the bindings nothing above reads before copying
                // the row onto every element (liveness, `unwind_keep`).
                let keep = if crate::exec::pipeline::row_pipeline_enabled() {
                    routing.unwind_keep(plan)
                } else {
                    None
                };
                if keep.is_some() {
                    namidb_storage::row_route::record_row(
                        namidb_storage::row_route::RowRoute::UnwindPruned,
                    );
                }
                // `UNWIND xs AS x` where nothing after reads `xs`: take the
                // list out of the row rather than copy it onto every
                // element's row (quadratic in the list's length).
                let consumed = match &list.kind {
                    crate::parser::ExpressionKind::Variable(ident)
                        if keep.map_or_else(
                            || routing.unwind_consumes(&ident.name),
                            |keep| !keep.contains(&ident.name),
                        ) =>
                    {
                        Some(ident.name.as_str())
                    }
                    _ => None,
                };
                for mut row in rows {
                    // A huge `UNWIND range(...)` is a pure-CPU expansion with
                    // no scan underneath — without a probe here it could
                    // neither time out nor be cancelled (found by the item-56
                    // cancel test).
                    crate::exec::limits::check_deadline()?;
                    let v = match consumed.and_then(|name| row.bindings.remove(name)) {
                        Some(v) => v,
                        None => evaluate(list, &row, params)?,
                    };
                    if let Some(keep) = keep {
                        row.bindings.retain(|name, _| keep.contains(name));
                    }
                    match v {
                        RuntimeValue::List(items) => {
                            // The list's buffer stays allocated until the
                            // loop has moved every item out.
                            let buffer = items
                                .capacity()
                                .saturating_mul(std::mem::size_of::<RuntimeValue>());
                            meter.add(buffer)?;
                            // Every element's row is a copy of this one, so
                            // charge the copies often enough that a wide row
                            // (one still holding a large list) meets the
                            // budget after a few copies, not a thousand.
                            let observe_every = if meter.active() {
                                let row_bytes =
                                    crate::exec::memory::estimate_row_bytes(&row).max(1);
                                (crate::exec::memory::METER_FLUSH_BYTES / row_bytes)
                                    .clamp(1, namidb_storage::cancel::CHECK_STRIDE)
                            } else {
                                namidb_storage::cancel::CHECK_STRIDE
                            };
                            for item in items {
                                if out.len() % namidb_storage::cancel::CHECK_STRIDE == 0 {
                                    crate::exec::limits::check_deadline()?;
                                    // Incremental: the cap must bound MEMORY,
                                    // not merely veto the result after the
                                    // full expansion materialised (item 60 —
                                    // the post-loop check let a 4 GB
                                    // container OOM between 3M and 5M rows).
                                    crate::exec::limits::check_row_cap(out.len())?;
                                }
                                if out.len() % observe_every == 0 {
                                    // A row cap counts rows, not bytes: the
                                    // working-memory budget bounds wide or
                                    // numerous rows under the cap (#203).
                                    meter.observe(&out)?;
                                }
                                let mut new_row = row.clone();
                                new_row.set(alias.clone(), item);
                                out.push(new_row);
                            }
                            meter.release(buffer);
                        }
                        RuntimeValue::Null => {} // empty unwind
                        _ => {
                            return Err(ExecError::Runtime(format!(
                                "UNWIND requires a list; got {}",
                                v.type_name()
                            )))
                        }
                    }
                }
                Ok(out)
            }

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
            } => {
                let mut rows =
                    execute_inner_with_routing(input, snapshot, params, outer, routing).await?;
                // 3.7: bindings nothing above reads are not copied onto
                // every expanded row (a collected list, above all).
                if let Some(keep) = routing.carry_keep(plan) {
                    for row in &mut rows {
                        carry_retain(row, Some(keep));
                    }
                }
                let length = resolve_length(length, params)?;
                // 3.7: the expansion's meter hands its tally of the rows to
                // this operator's boundary.
                let mut tally = None;
                let rows = execute_expand_projected_into(
                    rows,
                    source,
                    edge_type.as_deref(),
                    *direction,
                    rel_alias.as_deref(),
                    target_alias,
                    target_labels,
                    length.clone(),
                    *optional,
                    *back_reference,
                    *shortest,
                    path_binding.as_deref(),
                    unique_rels,
                    snapshot,
                    routing.edge_read_mode(rel_alias.as_deref(), path_binding.as_deref()),
                    should_skip_target_materialize(
                        routing,
                        target_alias,
                        path_binding.as_deref(),
                        length,
                        *back_reference,
                    ),
                    None,
                    false,
                    routing.target_projection(target_alias, path_binding.as_deref()),
                    None,
                    None,
                    None,
                    Some(&mut tally),
                )
                .await?;
                crate::exec::memory::hand_off(
                    plan as *const LogicalPlan as *const (),
                    &rows,
                    tally,
                );
                Ok(rows)
            }

            LogicalPlan::Aggregate {
                input,
                group_by,
                aggregations,
            } => {
                if let Some(rows) =
                    try_metadata_node_count(input, group_by, aggregations, snapshot).await?
                {
                    Ok(rows)
                } else if let Some(rows) = try_fused_unwind_aggregate(
                    input,
                    group_by,
                    aggregations,
                    snapshot,
                    params,
                    outer,
                    routing,
                )
                .await?
                {
                    Ok(rows)
                } else if let Some(rows) =
                    try_fused_scan_aggregate(input, group_by, aggregations, snapshot, params)
                        .await?
                {
                    Ok(rows)
                } else if let Some((rows, tally)) = try_fused_expand_aggregate(
                    input,
                    group_by,
                    aggregations,
                    snapshot,
                    params,
                    outer,
                    routing,
                )
                .await?
                {
                    // 3.7: the fold's meter counted the groups' rows.
                    crate::exec::memory::hand_off(
                        plan as *const LogicalPlan as *const (),
                        &rows,
                        tally,
                    );
                    Ok(rows)
                } else if let Some(rows) = super::stream_pipe::try_streamed_aggregate(
                    input,
                    group_by,
                    aggregations,
                    snapshot,
                    params,
                    outer,
                    routing,
                )
                .await?
                {
                    Ok(rows)
                } else {
                    let rows =
                        execute_inner_with_routing(input, snapshot, params, outer, routing).await?;
                    // 3.6 c-plan: a memory stop names the rows it had read.
                    let read = rows.len();
                    // 3.6 fpl: the input was charged at its operator
                    // boundary, and this operator settles its own output.
                    if aggregations_stream(aggregations) || aggregations_fold(aggregations) {
                        execute_aggregate_streaming_tallied(
                            rows,
                            group_by,
                            aggregations,
                            params,
                            true,
                        )
                        .map(|(rows, tally)| {
                            crate::exec::memory::hand_off(
                                plan as *const LogicalPlan as *const (),
                                &rows,
                                tally,
                            );
                            rows
                        })
                    } else {
                        execute_aggregate(rows, group_by, aggregations, params)
                    }
                    .map_err(|e| crate::exec::memory::attribute(e, "Aggregate", Some(read)))
                }
            }

            LogicalPlan::PathCount {
                nodes,
                hops,
                group,
                projection,
                output,
            } => {
                crate::exec::path_count::execute_path_count(
                    snapshot,
                    nodes,
                    hops,
                    *group,
                    projection.as_deref(),
                    output,
                )
                .await
            }

            LogicalPlan::EdgeTypeCount { edge_types, output } => {
                // Sum the live edge count of each listed type. Every edge
                // belongs to exactly one type, so per-type counts are
                // disjoint — no cross-type dedup. This reads only the edge
                // index of each type, skipping the NodeScan + Expand the
                // `edge_count_pushdown` pass replaced.
                let mut total: i64 = 0;
                for et in edge_types {
                    total += snapshot.count_edge_type(et).await? as i64;
                }
                Ok(vec![
                    Row::new().with(output.clone(), RuntimeValue::Integer(total))
                ])
            }
        }
    }
    .boxed()
}

/// Execute `plan` under an order-insensitive row budget `cap`, used ONLY
/// by the `TopN`-with-empty-keys path (a bare `LIMIT`/`SKIP`, no
/// `ORDER BY`). It honours the cap in the three operators where a prefix
/// of the output is a valid prefix of the full result:
///   * non-`DISTINCT` `Project` — 1:1, order-preserving → pass cap through;
///   * `Expand` — 1:N, order-preserving → run its own input UNCAPPED (a
///     zero-edge seed yields no rows and must not starve the budget), or,
///     over a `NodeScan`, pull growing seed prefixes until the budget
///     fills; stop the expansion at a seed boundary once `out.len() >= cap`;
///   * `NodeScan` — leaf → stop after `cap` rows (counter is global across
///     labels; predicates are pre-applied so truncation is safe).
/// EVERY other operator drops, reorders, dedups, expands-by-data, or
/// aggregates rows, so a prefix would be wrong — the catch-all delegates
/// to the uncapped [`execute_inner_with_routing`], which makes
/// "worst case == identical to today" true by construction. The budget is
/// valid only because no order is imposed; it is dropped the instant any
/// order-imposing / cardinality-altering operator is crossed (the
/// catch-all enforces this — nothing not whitelisted keeps the cap).
pub(crate) fn execute_capped<'a>(
    plan: &'a LogicalPlan,
    snapshot: &'a Snapshot<'_>,
    params: &'a Params,
    outer: Option<&'a Row>,
    routing: &'a PlanRouting,
    cap: usize,
) -> BoxFuture<'a, Result<Vec<Row>, ExecError>> {
    async move {
        match plan {
            LogicalPlan::Project {
                input,
                items,
                distinct: false,
                discard_input_bindings,
            } => {
                let rows = execute_capped(input, snapshot, params, outer, routing, cap).await?;
                project_rows(&rows, items, *discard_input_bindings, params)
            }

            // DISTINCT endpoints of a var-length expand (NDB-04): the
            // endpoint BFS dedups globally, so the LIMIT budget crosses the
            // distinct projection exactly. Any other distinct shape falls
            // through to full execution (a capped prefix of a shrinking
            // projection could under-produce).
            LogicalPlan::Project {
                input,
                items,
                distinct: true,
                discard_input_bindings,
            } => {
                if let Some(rows) = try_execute_endpoint_distinct_project(
                    input,
                    items,
                    *discard_input_bindings,
                    snapshot,
                    params,
                    outer,
                    routing,
                    Some(cap),
                )
                .await?
                {
                    return Ok(rows);
                }
                execute_inner_with_routing(plan, snapshot, params, outer, routing).await
            }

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
            } => {
                let resolved = resolve_length(length, params)?;
                let edge_read_mode =
                    routing.edge_read_mode(rel_alias.as_deref(), path_binding.as_deref());
                let skip_target_materialize = should_skip_target_materialize(
                    routing,
                    target_alias,
                    path_binding.as_deref(),
                    resolved.clone(),
                    *back_reference,
                );
                // A NodeScan seed source is pulled in growing rounds instead
                // of in full: `MATCH (x)-->(y) LIMIT 10` over millions of
                // nodes must not materialise every node first. Each round
                // resumes the id-ordered scan after the last seed of the one
                // before, so `out` stays the same prefix as the uncapped
                // result, edgeless seeds cannot starve the budget, and the
                // rounds read every seed once in all. Memtable nodes and
                // overlapping SSTs are merged in id order by the limited
                // scan, so they stop early too. Any other input, or the
                // full-body diagnostic read mode, runs uncapped once.
                let seed_scan = match input.as_ref() {
                    LogicalPlan::NodeScan {
                        label,
                        alias,
                        predicates,
                        projection,
                    } if snapshot.node_scan_stops_early() => {
                        Some((label.as_deref(), alias, predicates, projection.as_deref()))
                    }
                    _ => None,
                };
                // Seeds pulled once the round is done.
                let mut want = seed_scan.map(|_| cap.max(64));
                let row_cap = crate::exec::limits::scoped_row_cap();
                let mut out: Vec<Row> = Vec::new();
                let mut seen = 0usize;
                let mut last_seed: Option<NodeId> = None;
                let mut scan_time = std::time::Duration::ZERO;
                loop {
                    let (fresh, exhausted) = match (seed_scan, want) {
                        (Some((label, alias, predicates, projection)), Some(w)) => {
                            // One seed past the row cap is enough to tell
                            // "more seeds" from "exhausted".
                            let w = row_cap.map_or(w, |rc| w.min(rc.saturating_add(1)));
                            crate::exec::limits::check_deadline()?;
                            let start = std::time::Instant::now();
                            let nodes = snapshot
                                .scan_nodes_with_optional_label_limited(
                                    label,
                                    predicates,
                                    projection,
                                    w - seen,
                                    last_seed,
                                )
                                .await?;
                            scan_time += start.elapsed();
                            let exhausted = nodes.len() < w - seen;
                            seen += nodes.len();
                            crate::profile::record_op(input, scan_time, seen as u64);
                            if let Some(node) = nodes.last() {
                                last_seed = Some(node.id);
                            }
                            let rows = nodes
                                .into_iter()
                                .map(|n| {
                                    Row::new().with(
                                        alias,
                                        RuntimeValue::Node(Arc::new(NodeValue::from(n))),
                                    )
                                })
                                .collect();
                            (rows, exhausted)
                        }
                        _ => (
                            execute_inner_with_routing(input, snapshot, params, outer, routing)
                                .await?,
                            true,
                        ),
                    };
                    let mut expanded = execute_expand_projected(
                        fresh,
                        source,
                        edge_type.as_deref(),
                        *direction,
                        rel_alias.as_deref(),
                        target_alias,
                        target_labels,
                        resolved.clone(),
                        *optional,
                        *back_reference,
                        *shortest,
                        path_binding.as_deref(),
                        unique_rels,
                        snapshot,
                        edge_read_mode,
                        skip_target_materialize,
                        Some(cap - out.len()),
                        false,
                        routing.target_projection(target_alias, path_binding.as_deref()),
                        None,
                    )
                    .await?;
                    out.append(&mut expanded);
                    if out.len() >= cap || exhausted {
                        return Ok(out);
                    }
                    // The budget is still open and more seeds remain, so
                    // the next round would pull past the seeds so far.
                    crate::exec::limits::check_row_cap(seen)?;
                    want = want.map(|w| w.saturating_mul(4));
                }
            }

            LogicalPlan::NodeByPropertyValue {
                input,
                label,
                alias,
                property,
                value,
                multi: true,
            } => {
                // Keep the input uncapped because an outer row may have no
                // matches. The equality posting itself can safely confirm
                // only the remaining prefix requested by the enclosing LIMIT.
                let input_rows =
                    execute_inner_with_routing(input, snapshot, params, outer, routing).await?;
                let keep = routing.target_projection(alias, None);
                let mut out = Vec::with_capacity(cap.min(input_rows.len()));
                for row in input_rows {
                    if out.len() >= cap {
                        break;
                    }
                    let lookup_value = evaluate(value, &row, params)?;
                    let remaining = cap - out.len();
                    let views = lookup_nodes_by_property_via_scan_limited(
                        snapshot,
                        label,
                        property,
                        &lookup_value,
                        remaining,
                    )
                    .await?;
                    for view in views {
                        let mut new_row = row.clone();
                        new_row.set(alias.clone(), projected_node(view, keep));
                        out.push(new_row);
                    }
                }
                Ok(out)
            }

            LogicalPlan::NodeScan {
                label,
                alias,
                predicates,
                projection,
            } => {
                if let Some(all) = pushed_scan_predicates(plan, predicates) {
                    return scan_nodes_with_runtime_predicates(
                        snapshot,
                        label.as_deref(),
                        alias,
                        &all,
                        projection.as_deref(),
                        Some(cap),
                    )
                    .await;
                }
                scan_nodes(
                    snapshot,
                    label.as_deref(),
                    alias,
                    predicates,
                    projection.as_deref(),
                    Some(cap),
                )
                .await
            }

            // An OPTIONAL MATCH keeps every input row at least once (matched
            // or padded), so `cap` input rows already fill the budget.
            LogicalPlan::Apply {
                input,
                subplan,
                optional: Some(pad),
            } => {
                let rows = execute_capped(input, snapshot, params, outer, routing, cap).await?;
                apply_rows_keep(
                    rows,
                    subplan,
                    Some(pad),
                    snapshot,
                    params,
                    routing,
                    Some(cap),
                    routing.carry_keep(plan),
                )
                .await
            }

            // Cap unsafe to push through this operator — run it in full.
            other => execute_inner_with_routing(other, snapshot, params, outer, routing).await,
        }
    }
    .boxed()
}

/// The per-row half of a correlated `Apply`: run `subplan` once per input
/// row with that row as the correlation, and emit the row combined with
/// each subplan row. With `optional` (a whole-pattern OPTIONAL MATCH) a row
/// the subplan rejects is kept once with the `optional` aliases set to NULL.
/// `cap` stops once that many rows are out, for a LIMIT above. A subplan
/// that reads nothing from the row runs once and its rows are reused.
pub(crate) async fn apply_rows(
    rows: Vec<Row>,
    subplan: &LogicalPlan,
    optional: Option<&[String]>,
    snapshot: &Snapshot<'_>,
    params: &Params,
    routing: &PlanRouting,
    cap: Option<usize>,
) -> Result<Vec<Row>, ExecError> {
    apply_rows_keep(
        rows, subplan, optional, snapshot, params, routing, cap, None,
    )
    .await
}

/// [`apply_rows`] whose output rows carry only `keep` (the bindings read
/// above the Apply, see `PlanRouting::carry_keep`; `None` = every binding).
#[allow(clippy::too_many_arguments)]
pub(crate) async fn apply_rows_keep(
    rows: Vec<Row>,
    subplan: &LogicalPlan,
    optional: Option<&[String]>,
    snapshot: &Snapshot<'_>,
    params: &Params,
    routing: &PlanRouting,
    cap: Option<usize>,
    keep: Option<&BTreeSet<String>>,
) -> Result<Vec<Row>, ExecError> {
    // 3.6 fpl: rows with equal procedure arguments share one invocation.
    if optional.is_none() && crate::exec::procedure_apply::is_row_procedure(subplan) {
        return crate::exec::procedure_apply::apply_procedure_rows(
            rows, subplan, snapshot, params, routing, cap,
        )
        .await;
    }
    // 3.7: a chain of hops answers many rows as one hash join.
    if cap.is_none() && rows.len() > 1 && crate::exec::apply_join::enabled() {
        if let Some(shape) = crate::exec::apply_join::shape(subplan) {
            return crate::exec::apply_join::apply_hash_join(
                rows, subplan, &shape, optional, snapshot, params, routing, keep,
            )
            .await;
        }
    }
    let correlated = reads_outer_row(subplan);
    let concurrency = apply_concurrency();
    if correlated && concurrency > 1 && rows.len() > 1 && bounded_per_row(subplan) {
        return apply_rows_concurrent(
            rows,
            subplan,
            optional,
            snapshot,
            params,
            routing,
            cap,
            concurrency,
            keep,
        )
        .await;
    }
    let mut out = Vec::with_capacity(rows.len());
    let mut shared: Option<Vec<Row>> = None;
    // A correlated subquery runs once per input row: release each run's
    // output once it is merged, and meter the merged rows instead (#203).
    let mark = crate::exec::memory::frame_base();
    let mut meter = crate::exec::memory::GrowthMeter::new();
    let mut guard = crate::exec::limits::DeadlineProbe::new();
    for row in rows {
        guard.tick()?;
        if cap.is_some_and(|cap| out.len() >= cap) {
            break;
        }
        meter.observe(&out)?;
        if correlated {
            crate::exec::memory::restore(mark);
        }
        let fresh: Arc<Vec<Row>>;
        let sub_rows: &[Row] = if correlated {
            let key = crate::exec::subquery_memo::key_for(
                snapshot,
                subplan,
                crate::exec::subquery_memo::MemoKind::Rows,
                &row,
                None,
            );
            let memoised = key
                .as_ref()
                .and_then(|key| crate::exec::subquery_memo::lookup(snapshot, key));
            fresh = if let Some(crate::exec::subquery_memo::Memoised::Rows(rows)) = memoised {
                rows
            } else {
                let rows = Arc::new(
                    execute_inner_with_routing(subplan, snapshot, params, Some(&row), routing)
                        .await?,
                );
                if let Some(key) = key {
                    crate::exec::subquery_memo::store(
                        snapshot,
                        key,
                        crate::exec::subquery_memo::Memoised::Rows(Arc::clone(&rows)),
                    );
                }
                rows
            };
            &fresh
        } else {
            if shared.is_none() {
                shared = Some(
                    execute_inner_with_routing(
                        subplan,
                        snapshot,
                        params,
                        Some(&Row::new()),
                        routing,
                    )
                    .await?,
                );
            }
            shared.as_deref().unwrap_or_default()
        };
        if sub_rows.is_empty() {
            if let Some(pad) = optional {
                let mut padded = row;
                carry_retain(&mut padded, keep);
                for name in pad {
                    padded.set(name.clone(), RuntimeValue::Null);
                }
                out.push(padded);
            }
            continue;
        }
        // An uncorrelated subplan reuses one result for every input row,
        // which makes this loop a cross product: probe inside it.
        for s in sub_rows {
            guard.tick()?;
            out.push(carry_merge(&row, s, keep));
        }
    }
    Ok(out)
}

/// [`apply_rows`] with one subplan run per row (never the 3.7 hash join):
/// the answer for a window the join hands back. A cap no output reaches
/// keeps the join out.
#[allow(clippy::too_many_arguments)]
pub(crate) fn apply_rows_per_row<'a>(
    rows: Vec<Row>,
    subplan: &'a LogicalPlan,
    optional: Option<&'a [String]>,
    snapshot: &'a Snapshot<'_>,
    params: &'a Params,
    routing: &'a PlanRouting,
    keep: Option<&'a BTreeSet<String>>,
) -> BoxFuture<'a, Result<Vec<Row>, ExecError>> {
    apply_rows_keep(
        rows,
        subplan,
        optional,
        snapshot,
        params,
        routing,
        Some(usize::MAX),
        keep,
    )
    .boxed()
}

/// Whether an Apply or Expand output keeps binding `name`: everything
/// without a liveness set, else what is read above plus the executor's own
/// hidden bindings (a leading space).
fn carries(keep: Option<&BTreeSet<String>>, name: &str) -> bool {
    keep.is_none_or(|keep| name.starts_with(' ') || keep.contains(name))
}

/// Drop from `row` the bindings nothing above reads (see [`carries`]).
pub(crate) fn carry_retain(row: &mut Row, keep: Option<&BTreeSet<String>>) {
    if keep.is_some() {
        row.bindings.retain(|name, _| carries(keep, name));
    }
}

/// A copy of `row` with only the bindings read above (see [`carries`]).
fn carry_clone(row: &Row, keep: Option<&BTreeSet<String>>) -> Row {
    if keep.is_none() {
        return row.clone();
    }
    let mut out = Row::new();
    for (k, v) in &row.bindings {
        if carries(keep, k) {
            out.bindings.insert(k.clone(), v.clone());
        }
    }
    out
}

/// An Apply output row: `row` with `sub`'s bindings set on it, both cut to
/// what is read above (see [`carries`]).
pub(crate) fn carry_merge(row: &Row, sub: &Row, keep: Option<&BTreeSet<String>>) -> Row {
    let mut merged = carry_clone(row, keep);
    for (k, v) in &sub.bindings {
        if carries(keep, k) {
            merged.set(k.clone(), v.clone());
        }
    }
    merged
}

/// The build side of a `HashSemiJoin` in semi mode, when its shape allows.
///
/// The decorrelated inner side of `[NOT] EXISTS` is `Filter* (Expand(..))`.
/// Run as is, it emits one row per matching EDGE, so a big label holds |E|
/// rows (and can meet the row cap) to answer a per-node question. When the
/// join keys only read bindings from below the Expand, one surviving row
/// per Expand input row decides the same key set: the Expand runs in
/// semi mode ([`SemiProbe`]) with the Filters evaluated inside it, and the
/// build side holds at most one row per input row. `None` when the shape
/// does not qualify (a residual, an OPTIONAL or shortest-path Expand, a key
/// over what the Expand binds), or with `NAMIDB_SEMI_JOIN_SEMI_MODE=0`.
#[allow(clippy::too_many_arguments)]
async fn semi_join_build(
    inner: &LogicalPlan,
    on: &[crate::plan::logical::JoinKey],
    residual: Option<&Expression>,
    snapshot: &Snapshot<'_>,
    params: &Params,
    outer: Option<&Row>,
    routing: &PlanRouting,
) -> Result<Option<Vec<Row>>, ExecError> {
    if residual.is_some()
        || !crate::exec::graph_routes::enabled(crate::exec::graph_routes::Switch::SemiJoinSemiMode)
    {
        return Ok(None);
    }
    let mut filters: Vec<&Expression> = Vec::new();
    let mut node = inner;
    while let LogicalPlan::Filter { input, predicate } = node {
        filters.push(predicate);
        node = input;
    }
    let LogicalPlan::Expand {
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
    } = node
    else {
        return Ok(None);
    };
    if *optional || *shortest != crate::plan::ShortestMode::None {
        return Ok(None);
    }
    let bound_here: BTreeSet<&str> = [
        (!*back_reference).then_some(target_alias.as_str()),
        rel_alias.as_deref(),
        path_binding.as_deref(),
    ]
    .into_iter()
    .flatten()
    .collect();
    let keys_read_below = on.iter().all(|key| {
        crate::optimize::expression_aliases(&key.build_side)
            .iter()
            .all(|alias| !bound_here.contains(alias.as_str()))
    });
    if !keys_read_below {
        return Ok(None);
    }
    // Stacked Filters apply bottom-up.
    filters.reverse();
    let rows = execute_inner_with_routing(input, snapshot, params, outer, routing).await?;
    let length = resolve_length(length, params)?;
    let probe = SemiProbe { filters, params };
    let out = execute_expand_projected(
        rows,
        source,
        edge_type.as_deref(),
        *direction,
        rel_alias.as_deref(),
        target_alias,
        target_labels,
        length.clone(),
        *optional,
        *back_reference,
        *shortest,
        path_binding.as_deref(),
        unique_rels,
        snapshot,
        routing.edge_read_mode(rel_alias.as_deref(), path_binding.as_deref()),
        should_skip_target_materialize(
            routing,
            target_alias,
            path_binding.as_deref(),
            length,
            *back_reference,
        ),
        None,
        false,
        routing.target_projection(target_alias, path_binding.as_deref()),
        Some(&probe),
    )
    .await?;
    crate::exec::graph_routes::record_semi_join_semi_build();
    Ok(Some(out))
}

/// Correlated `[NOT] EXISTS`: keep each outer row whose subplan has (or,
/// negated, lacks) at least one row.
///
/// Each probe asks the subplan for its FIRST row only ([`exists_probe`]),
/// and up to `NAMIDB_APPLY_CONCURRENCY` probes are in flight at once (fewer
/// when one probe is not a bounded amount of work), so k outer rows cost k
/// overlapping first-match probes instead of k complete subplan runs one
/// after the other. Output keeps the input order.
async fn semi_apply_capped(
    rows: Vec<Row>,
    subplan: &LogicalPlan,
    negated: bool,
    snapshot: &Snapshot<'_>,
    params: &Params,
    routing: &PlanRouting,
) -> Result<Vec<Row>, ExecError> {
    use futures::stream::{FuturesOrdered, StreamExt};
    /// Probes in flight when one probe may be an unbounded traversal.
    const UNBOUNDED_PROBE_CONCURRENCY: usize = 8;
    let concurrency = if bounded_per_row(subplan) {
        apply_concurrency()
    } else {
        apply_concurrency().min(UNBOUNDED_PROBE_CONCURRENCY)
    };
    crate::exec::graph_routes::record_semi_apply_capped(rows.len());
    let mut keep = vec![false; rows.len()];
    let mark = crate::exec::memory::frame_base();
    let mut guard = crate::exec::limits::DeadlineProbe::new();
    let segment = concurrency.saturating_mul(4).max(1);
    let mut next = 0usize;
    while next < rows.len() {
        guard.tick()?;
        crate::exec::memory::restore(mark);
        let end = next.saturating_add(segment).min(rows.len());
        let mut window: FuturesOrdered<BoxFuture<'_, Result<bool, ExecError>>> =
            FuturesOrdered::new();
        let mut started = next;
        let mut consumed = next;
        while consumed < end {
            while started < end && started - consumed < concurrency {
                window.push_back(memo_exists_probe(
                    subplan,
                    snapshot,
                    params,
                    &rows[started],
                    routing,
                ));
                started += 1;
            }
            let Some(matched) = window.next().await else {
                break;
            };
            keep[consumed] = matched? != negated;
            consumed += 1;
        }
        next = end;
    }
    crate::exec::memory::restore(mark);
    Ok(rows
        .into_iter()
        .zip(keep)
        .filter_map(|(row, keep)| keep.then_some(row))
        .collect())
}

/// Hidden binding that carries an outer row's position through a batched
/// `SemiApply` subplan ([`semi_apply_batched`]).
const SEMI_BATCH_ROW: &str = " semi_batch_row";
/// Outer rows per batched `SemiApply` run.
const SEMI_BATCH_WINDOW: usize = 1024;

/// Outer rows of one batched `SemiApply` window that import equal values:
/// their memo key, those values, and the rows' positions.
type SemiBatchGroup = (
    Option<crate::exec::subquery_memo::MemoKey>,
    Vec<Option<RuntimeValue>>,
    Vec<usize>,
);

/// The `Argument` bindings of a `SemiApply` subplan that can run for many
/// outer rows at once: single-hop, non-optional Expands (one to three) and
/// Filters over one `Argument`, whose top Expand joins two bound nodes
/// (Expand-Into). Every operator of such a chain maps each input row to
/// rows that keep its bindings, so one run over a batch of argument rows,
/// each tagged with its outer row, yields exactly the union of the per-row
/// runs; and since the top hop only checks bound pairs, the batch's
/// intermediate rows stay within the per-row fan-out of the lower hops.
fn semi_batchable(subplan: &LogicalPlan) -> bool {
    fn chain(plan: &LogicalPlan) -> Option<usize> {
        match plan {
            LogicalPlan::Argument { bindings } if !bindings.is_empty() => Some(0),
            LogicalPlan::Filter { input, .. } => chain(input),
            LogicalPlan::Expand {
                input,
                length,
                optional: false,
                shortest: crate::plan::ShortestMode::None,
                path_binding: None,
                ..
            } if length.as_ref().is_none_or(|l| {
                l.min == 1 && l.max == 1 && l.min_param.is_none() && l.max_param.is_none()
            }) =>
            {
                chain(input).map(|n| n + 1)
            }
            _ => None,
        }
    }
    let mut top = subplan;
    while let LogicalPlan::Filter { input, .. } = top {
        top = input;
    }
    matches!(
        top,
        LogicalPlan::Expand {
            back_reference: true,
            ..
        }
    ) && chain(subplan).is_some_and(|n| (1..=3).contains(&n))
}

/// The `Argument` bindings at the leaf of a [`semi_batchable`] chain.
fn semi_batch_bindings(plan: &LogicalPlan) -> &[String] {
    match plan {
        LogicalPlan::Argument { bindings } => bindings,
        LogicalPlan::Filter { input, .. } | LogicalPlan::Expand { input, .. } => {
            semi_batch_bindings(input)
        }
        _ => &[],
    }
}

/// Run a [`semi_batchable`] chain over `batch` (its argument rows), with the
/// same operator calls the per-row run makes.
pub(crate) fn run_semi_chain<'a>(
    plan: &'a LogicalPlan,
    batch: Vec<Row>,
    snapshot: &'a Snapshot<'_>,
    params: &'a Params,
    routing: &'a PlanRouting,
) -> BoxFuture<'a, Result<Vec<Row>, ExecError>> {
    async move {
        match plan {
            LogicalPlan::Argument { .. } => Ok(batch),
            LogicalPlan::Filter { input, predicate } => {
                let rows = run_semi_chain(input, batch, snapshot, params, routing).await?;
                let mut out = Vec::with_capacity(rows.len());
                let mut guard = crate::exec::limits::DeadlineProbe::new();
                for row in rows {
                    guard.tick()?;
                    if evaluate(predicate, &row, params)?.as_bool() == Some(true) {
                        out.push(row);
                    }
                }
                Ok(out)
            }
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
            } => {
                let rows = run_semi_chain(input, batch, snapshot, params, routing).await?;
                crate::exec::limits::check_row_cap(rows.len())?;
                let length = resolve_length(length, params)?;
                execute_expand_projected(
                    rows,
                    source,
                    edge_type.as_deref(),
                    *direction,
                    rel_alias.as_deref(),
                    target_alias,
                    target_labels,
                    length.clone(),
                    *optional,
                    *back_reference,
                    *shortest,
                    path_binding.as_deref(),
                    unique_rels,
                    snapshot,
                    routing.edge_read_mode(rel_alias.as_deref(), path_binding.as_deref()),
                    should_skip_target_materialize(
                        routing,
                        target_alias,
                        path_binding.as_deref(),
                        length,
                        *back_reference,
                    ),
                    None,
                    false,
                    routing.target_projection(target_alias, path_binding.as_deref()),
                    None,
                )
                .await
            }
            other => Err(ExecError::Runtime(format!(
                "batched SemiApply cannot run {}",
                other.operator_name()
            ))),
        }
    }
    .boxed()
}

/// Correlated `[NOT] EXISTS` over a [`semi_batchable`] subplan: the outer
/// rows are answered a window at a time by ONE run of the subplan over all
/// of the window's distinct argument rows, instead of one probe per row, so
/// the hops read their edges for the whole window together (and the
/// Expand-Into hop probes pairs in bulk). Rows whose imported bindings the
/// statement already answered take the memoised answer. A window whose
/// batched run fails (a predicate that errors on a row the per-row probe
/// would not have reached) is answered by the per-row probes instead, so
/// errors are exactly the per-row path's. Output keeps the input order.
async fn semi_apply_batched(
    rows: Vec<Row>,
    subplan: &LogicalPlan,
    negated: bool,
    snapshot: &Snapshot<'_>,
    params: &Params,
    routing: &PlanRouting,
) -> Result<Vec<Row>, ExecError> {
    use crate::exec::subquery_memo::{key_for, lookup, store, MemoKind, Memoised};
    let bindings = semi_batch_bindings(subplan);
    let mut matched = vec![false; rows.len()];
    let mark = crate::exec::memory::frame_base();
    let mut start = 0usize;
    while start < rows.len() {
        crate::exec::limits::check_deadline()?;
        crate::exec::memory::restore(mark);
        let end = start.saturating_add(SEMI_BATCH_WINDOW).min(rows.len());
        // Per distinct imported values: the rows that share them.
        let mut groups: Vec<SemiBatchGroup> = Vec::new();
        let mut by_hash: HashMap<u64, Vec<usize>> = HashMap::new();
        for (index, row) in rows.iter().enumerate().take(end).skip(start) {
            let key = key_for(snapshot, subplan, MemoKind::Exists, row, None);
            if let Some(Memoised::Exists(answer)) =
                key.as_ref().and_then(|key| lookup(snapshot, key))
            {
                matched[index] = answer;
                continue;
            }
            let values: Vec<Option<RuntimeValue>> =
                bindings.iter().map(|name| row.get(name).cloned()).collect();
            let bucket = by_hash
                .entry(crate::exec::subquery_memo::values_hash(&values))
                .or_default();
            if let Some(&group) = bucket.iter().find(|&&group| groups[group].1 == values) {
                groups[group].2.push(index);
                continue;
            }
            bucket.push(groups.len());
            groups.push((key, values, vec![index]));
        }
        drop(by_hash);
        if groups.is_empty() {
            start = end;
            continue;
        }
        let batch: Vec<Row> = groups
            .iter()
            .enumerate()
            .map(|(group, (_, _, members))| {
                let outer = &rows[members[0]];
                let mut row = Row::new();
                for name in bindings {
                    if let Some(v) = outer.get(name) {
                        row.set(name.clone(), v.clone());
                    }
                }
                row.set(
                    SEMI_BATCH_ROW.to_string(),
                    RuntimeValue::Integer(group as i64),
                );
                row
            })
            .collect();
        let answers: Vec<bool> = match run_semi_chain(subplan, batch, snapshot, params, routing)
            .await
        {
            Ok(out) => {
                let mut hit = vec![false; groups.len()];
                for row in &out {
                    if let Some(RuntimeValue::Integer(group)) = row.get(SEMI_BATCH_ROW) {
                        if let Some(slot) = hit.get_mut(*group as usize) {
                            *slot = true;
                        }
                    }
                }
                hit
            }
            Err(ExecError::Timeout) => return Err(ExecError::Timeout),
            Err(_) => {
                crate::exec::memory::restore(mark);
                let mut per_row = Vec::with_capacity(groups.len());
                for (_, _, members) in &groups {
                    per_row.push(
                        exists_probe(subplan, snapshot, params, &rows[members[0]], routing).await?,
                    );
                }
                per_row
            }
        };
        let answered: usize = groups.iter().map(|(_, _, members)| members.len()).sum();
        crate::exec::subquery_memo::record_batched(answered);
        for ((key, _, members), answer) in groups.into_iter().zip(answers) {
            for index in members {
                matched[index] = answer;
            }
            if let Some(key) = key {
                store(snapshot, key, Memoised::Exists(answer));
            }
        }
        start = end;
    }
    crate::exec::memory::restore(mark);
    Ok(rows
        .into_iter()
        .zip(matched)
        .filter_map(|(row, matched)| (matched != negated).then_some(row))
        .collect())
}

/// [`exists_probe`] through the statement's subquery memo: rows whose
/// imported bindings were already probed reuse that answer.
fn memo_exists_probe<'a>(
    subplan: &'a LogicalPlan,
    snapshot: &'a Snapshot<'_>,
    params: &'a Params,
    row: &'a Row,
    routing: &'a PlanRouting,
) -> BoxFuture<'a, Result<bool, ExecError>> {
    use crate::exec::subquery_memo::{key_for, lookup, store, MemoKind, Memoised};
    async move {
        let key = key_for(snapshot, subplan, MemoKind::Exists, row, None);
        if let Some(Memoised::Exists(matched)) = key.as_ref().and_then(|key| lookup(snapshot, key))
        {
            return Ok(matched);
        }
        let matched = exists_probe(subplan, snapshot, params, row, routing).await?;
        if let Some(key) = key {
            store(snapshot, key, Memoised::Exists(matched));
        }
        Ok(matched)
    }
    .boxed()
}

/// Whether `subplan`, correlated on `row`, yields at least one row.
fn exists_probe<'a>(
    subplan: &'a LogicalPlan,
    snapshot: &'a Snapshot<'_>,
    params: &'a Params,
    row: &'a Row,
    routing: &'a PlanRouting,
) -> BoxFuture<'a, Result<bool, ExecError>> {
    async move {
        let rows = capped_prefix(subplan, snapshot, params, Some(row), routing, 1).await?;
        Ok(!rows.is_empty())
    }
    .boxed()
}

/// A prefix of `plan`'s output holding at least `min(cap, total)` rows.
///
/// [`execute_capped`] plus a capped `Filter`: the filter's input runs under
/// growing caps (`cap`, 16·cap, 256·cap, …) until `cap` rows pass or the
/// input is exhausted. Each round re-runs a prefix of the same input, so the
/// rows that pass are a prefix of the uncapped filtered stream; the cost of
/// the rounds before the last is a geometric fraction of the last. Used for
/// existence probes, where it lets `EXISTS { (n)-->(m) WHERE m.p = 1 }`
/// stop at the first qualifying neighbour.
fn capped_prefix<'a>(
    plan: &'a LogicalPlan,
    snapshot: &'a Snapshot<'_>,
    params: &'a Params,
    outer: Option<&'a Row>,
    routing: &'a PlanRouting,
    cap: usize,
) -> BoxFuture<'a, Result<Vec<Row>, ExecError>> {
    async move {
        const GROWTH: usize = 16;
        let LogicalPlan::Filter { input, predicate } = plan else {
            return execute_capped(plan, snapshot, params, outer, routing, cap).await;
        };
        let mut round = cap.max(1);
        loop {
            crate::exec::limits::check_deadline()?;
            let rows = capped_prefix(input, snapshot, params, outer, routing, round).await?;
            let exhausted = rows.len() < round;
            let mut out = Vec::new();
            let mut guard = crate::exec::limits::DeadlineProbe::new();
            for row in rows {
                guard.tick()?;
                if evaluate(predicate, &row, params)?.as_bool() == Some(true) {
                    out.push(row);
                    if out.len() >= cap {
                        return Ok(out);
                    }
                }
            }
            if exhausted {
                return Ok(out);
            }
            round = round.saturating_mul(GROWTH);
        }
    }
    .boxed()
}

/// Correlated subquery runs in flight at once (`NAMIDB_APPLY_CONCURRENCY`,
/// default 64; 1 runs them one after the other).
fn apply_concurrency() -> usize {
    static VALUE: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *VALUE.get_or_init(|| {
        std::env::var("NAMIDB_APPLY_CONCURRENCY")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(64)
            .max(1)
    })
}

/// Whether one run of a correlated subplan is a bounded amount of work:
/// only single-hop expansions, lookups by id, filters, projections, limits
/// and per-row aggregation, with no nested subquery, variable-length or
/// shortest-path traversal and no write. Only such subplans run
/// concurrently ([`apply_rows_concurrent`]): their per-row state is small,
/// so running many at once cannot multiply a large working set.
fn bounded_per_row(plan: &LogicalPlan) -> bool {
    let here = match plan {
        LogicalPlan::Argument { .. }
        | LogicalPlan::NodeById { .. }
        | LogicalPlan::Filter { .. }
        | LogicalPlan::Project { .. }
        | LogicalPlan::TopN { .. }
        | LogicalPlan::Distinct { .. }
        | LogicalPlan::Aggregate { .. } => true,
        LogicalPlan::Expand {
            length,
            shortest,
            path_binding,
            ..
        } => {
            *shortest == crate::plan::ShortestMode::None
                && path_binding.is_none()
                && length
                    .as_ref()
                    .is_none_or(|length| length.max <= 1 && length.max_param.is_none())
        }
        _ => false,
    };
    here && plan.children().into_iter().all(bounded_per_row)
}

/// [`apply_rows`] for a correlated subplan over several input rows: up to
/// `concurrency` per-row runs are in flight at once, so their object reads
/// overlap instead of queuing one row after the other (`UNWIND $ids ...
/// CALL { WITH n MATCH (n)-[r]->(m) ... LIMIT k }` paid every row's reads in
/// sequence). Output order is the input order, exactly as the serial loop
/// produces it.
#[allow(clippy::too_many_arguments)]
async fn apply_rows_concurrent(
    rows: Vec<Row>,
    subplan: &LogicalPlan,
    optional: Option<&[String]>,
    snapshot: &Snapshot<'_>,
    params: &Params,
    routing: &PlanRouting,
    cap: Option<usize>,
    concurrency: usize,
    keep: Option<&BTreeSet<String>>,
) -> Result<Vec<Row>, ExecError> {
    use futures::stream::{FuturesOrdered, StreamExt};

    let mut out = Vec::with_capacity(rows.len());
    let mark = crate::exec::memory::frame_base();
    let mut meter = crate::exec::memory::GrowthMeter::new();
    let mut guard = crate::exec::limits::DeadlineProbe::new();
    // A sliding window: a finished row's slot is refilled at once, so one
    // slow row (a cold read chain) does not hold the other slots idle the
    // way a fixed chunk does. The rows are merged in input order. Every
    // `segment` rows the window drains and the transient memory charges of
    // the finished runs are released, as the serial loop does per row.
    let segment = concurrency.saturating_mul(4).max(1);
    let mut next = 0usize;
    while next < rows.len() {
        guard.tick()?;
        if cap.is_some_and(|cap| out.len() >= cap) {
            break;
        }
        meter.observe(&out)?;
        crate::exec::memory::restore(mark);
        let end = next.saturating_add(segment).min(rows.len());
        let mut window: FuturesOrdered<BoxFuture<'_, Result<Vec<Row>, ExecError>>> =
            FuturesOrdered::new();
        let mut started = next;
        let mut consumed = next;
        while consumed < end {
            let capped = cap.is_some_and(|cap| out.len() >= cap);
            while !capped && started < end && started - consumed < concurrency {
                // 3.6 c-plan (PCSB-5): the runs share the budget's storage
                // counter; a streamed wave in one must not release another's.
                window.push_back(
                    crate::exec::memory::with_concurrent_siblings(execute_inner_with_routing(
                        subplan,
                        snapshot,
                        params,
                        Some(&rows[started]),
                        routing,
                    ))
                    .boxed(),
                );
                started += 1;
            }
            let Some(sub_rows) = window.next().await else {
                break;
            };
            let row = &rows[consumed];
            consumed += 1;
            if cap.is_some_and(|cap| out.len() >= cap) {
                continue;
            }
            let sub_rows = sub_rows?;
            if sub_rows.is_empty() {
                if let Some(pad) = optional {
                    let mut padded = carry_clone(row, keep);
                    for name in pad {
                        padded.set(name.clone(), RuntimeValue::Null);
                    }
                    out.push(padded);
                }
                continue;
            }
            for s in &sub_rows {
                guard.tick()?;
                out.push(carry_merge(row, s, keep));
            }
        }
        next = end;
    }
    Ok(out)
}

/// Whether `plan` reads its correlation row: only a non-empty `Argument`
/// does. A nested apply's subplan gets its own row, so only its input counts.
fn reads_outer_row(plan: &LogicalPlan) -> bool {
    match plan {
        LogicalPlan::Argument { bindings } => !bindings.is_empty(),
        // 3.6 fpl: a CALL after other clauses whose arguments read the row.
        LogicalPlan::CallProcedure { args, .. } => {
            crate::exec::procedure_apply::args_read_row(args)
        }
        LogicalPlan::SemiApply { input, .. }
        | LogicalPlan::Apply { input, .. }
        | LogicalPlan::PatternList { input, .. } => reads_outer_row(input),
        _ => plan.children().into_iter().any(reads_outer_row),
    }
}

/// Scan limit that keeps a leaf node scan under the scoped row cap: one row
/// past the cap, so the operator guard still reports RowCap but the scan never
/// holds more than cap + 1 nodes. `None` without a cap, or when the manifest
/// proves the scan cannot reach it: the plain scan keeps caching the SST body,
/// which the ranged limited read does not.
fn row_cap_scan_limit(snapshot: &Snapshot<'_>, label: Option<&str>) -> Option<usize> {
    let cap = crate::exec::limits::scoped_row_cap()?;
    let count = snapshot
        .metadata_node_count(label)
        .or_else(|| label.and_then(|_| snapshot.metadata_node_count(None)));
    if count.is_some_and(|count| count <= cap as u64) {
        return None;
    }
    Some(cap.saturating_add(1))
}

tokio::task_local! {
    /// The scan predicates a `Filter` hands the `NodeScan` directly below it
    /// (keyed by that scan's plan node), for the length of that scan.
    static SCAN_PUSHED: (usize, Vec<namidb_storage::sst::predicates::ScanPredicate>);
}

/// The conjuncts of a `Filter` directly over a label `NodeScan` that
/// compare one property of the scanned alias with a parameter (or a
/// literal) in a form the storage scan can test: `=`, `<`, `<=`, `>`, `>=`,
/// `IN`, `IS [NOT] NULL` (3.7). The plan cannot carry them, since parameter
/// values are known only at run time. `None` when no conjunct qualifies or
/// `NAMIDB_SCAN_PREDICATE_FIRST=0`.
///
/// The storage scan applies them with the semantics it applies to the
/// plan's own predicates, which the planner already treats as exact; the
/// filter above stays the authority all the same.
fn scan_under_filter(
    input: &LogicalPlan,
    predicate: &Expression,
    params: &Params,
) -> Option<Vec<namidb_storage::sst::predicates::ScanPredicate>> {
    let LogicalPlan::NodeScan {
        label: Some(_),
        alias,
        ..
    } = input
    else {
        return None;
    };
    if !namidb_storage::read::scan_predicate_first_enabled() {
        return None;
    }
    let mut conjuncts = Vec::new();
    collect_and_conjuncts(predicate, &mut conjuncts);
    let mut pushed = Vec::new();
    for conjunct in conjuncts {
        let Some(bound) = bind_parameters_as_literals(conjunct, params) else {
            continue;
        };
        if let Some(scan) =
            crate::optimize::parquet_pushdown::try_into_scan_predicate(&bound, alias)
        {
            pushed.push(scan);
        }
    }
    (!pushed.is_empty()).then_some(pushed)
}

/// The scan's own predicates plus those its `Filter` handed it (see
/// [`scan_under_filter`]), when it handed any to this scan node.
fn pushed_scan_predicates(
    plan: &LogicalPlan,
    predicates: &[namidb_storage::sst::predicates::ScanPredicate],
) -> Option<Vec<namidb_storage::sst::predicates::ScanPredicate>> {
    let key = plan as *const LogicalPlan as usize;
    SCAN_PUSHED
        .try_with(|(scan, pushed)| {
            (*scan == key).then(|| predicates.iter().chain(pushed).cloned().collect())
        })
        .ok()
        .flatten()
}

fn collect_and_conjuncts<'e>(expr: &'e Expression, out: &mut Vec<&'e Expression>) {
    match &expr.kind {
        ExpressionKind::Binary {
            op: crate::parser::ast::BinaryOp::And,
            left,
            right,
        } => {
            collect_and_conjuncts(left, out);
            collect_and_conjuncts(right, out);
        }
        _ => out.push(expr),
    }
}

/// `expr` with each parameter operand of a comparison, `IN` list or
/// `IS [NOT] NULL` replaced by the literal of its value: an integer, float,
/// string or boolean, or a list of them for `IN`. `None` when the
/// expression has no such shape or a value has no literal form (null, a
/// temporal value, a map, a node), so the conjunct is left to the filter.
fn bind_parameters_as_literals(expr: &Expression, params: &Params) -> Option<Expression> {
    use crate::parser::ast::Literal;
    fn literal(value: &RuntimeValue) -> Option<Literal> {
        Some(match value {
            RuntimeValue::Integer(n) => Literal::Integer(*n),
            RuntimeValue::Float(f) => Literal::Float(*f),
            RuntimeValue::String(s) => Literal::String(s.clone()),
            RuntimeValue::Bool(b) => Literal::Boolean(*b),
            _ => return None,
        })
    }
    let operand = |side: &Expression, list: bool| -> Option<Expression> {
        let ExpressionKind::Parameter(name) = &side.kind else {
            return Some(side.clone());
        };
        let value = params.get(name)?;
        let kind = match (value, list) {
            (RuntimeValue::List(items), true) => ExpressionKind::List(
                items
                    .iter()
                    .map(|item| {
                        literal(item).map(|lit| Expression {
                            kind: ExpressionKind::Literal(lit),
                            span: side.span,
                        })
                    })
                    .collect::<Option<Vec<_>>>()?,
            ),
            (_, true) => return None,
            (value, false) => ExpressionKind::Literal(literal(value)?),
        };
        Some(Expression {
            kind,
            span: side.span,
        })
    };
    let kind = match &expr.kind {
        ExpressionKind::Binary { op, left, right } => ExpressionKind::Binary {
            op: *op,
            left: Box::new(operand(left, false)?),
            right: Box::new(operand(right, false)?),
        },
        ExpressionKind::In { item, list } => ExpressionKind::In {
            item: item.clone(),
            list: Box::new(operand(list, true)?),
        },
        ExpressionKind::IsNull { .. } => expr.kind.clone(),
        _ => return None,
    };
    Some(Expression {
        kind,
        span: expr.span,
    })
}

/// [`scan_nodes`] for a scan whose predicates include ones taken from the
/// filter above it at run time: those are not recorded as automatic-index
/// candidates (the plan's own scan predicates are, as before).
async fn scan_nodes_with_runtime_predicates(
    snapshot: &Snapshot<'_>,
    label: Option<&str>,
    alias: &str,
    predicates: &[namidb_storage::sst::predicates::ScanPredicate],
    projection: Option<&[String]>,
    limit: Option<usize>,
) -> Result<Vec<Row>, ExecError> {
    let nodes = scan_node_views_inner(snapshot, label, predicates, projection, limit).await?;
    Ok(nodes
        .into_iter()
        .map(|n| Row::new().with(alias, RuntimeValue::Node(Arc::new(NodeValue::from(n)))))
        .collect())
}

/// Leaf `NodeScan`: one row per live node, binding `alias`. With `limit`
/// the storage scan stops after that many rows (a scan-order prefix).
pub(crate) async fn scan_nodes(
    snapshot: &Snapshot<'_>,
    label: Option<&str>,
    alias: &str,
    predicates: &[namidb_storage::sst::predicates::ScanPredicate],
    projection: Option<&[String]>,
    limit: Option<usize>,
) -> Result<Vec<Row>, ExecError> {
    let nodes = scan_node_views(snapshot, label, predicates, projection, limit).await?;
    Ok(nodes
        .into_iter()
        .map(|n| Row::new().with(alias, RuntimeValue::Node(Arc::new(NodeValue::from(n)))))
        .collect())
}

/// Record the equality/range columns a label scan filters on for automatic
/// indexing (see [`super::auto_index`]).
fn note_scanned_predicates(
    snapshot: &Snapshot<'_>,
    label: &str,
    predicates: &[namidb_storage::sst::predicates::ScanPredicate],
) {
    use namidb_storage::sst::predicates::ScanPredicate;
    for predicate in predicates {
        if matches!(
            predicate,
            ScanPredicate::Eq { .. }
                | ScanPredicate::In { .. }
                | ScanPredicate::Lt { .. }
                | ScanPredicate::LtEq { .. }
                | ScanPredicate::Gt { .. }
                | ScanPredicate::GtEq { .. }
        ) {
            super::auto_index::note_unindexed(snapshot, label, predicate.column());
        }
    }
}

/// Record a search filter's equality groups for automatic indexing.
fn note_filter_groups(snapshot: &Snapshot<'_>, label: &str, groups: &[(String, Vec<CoreValue>)]) {
    for (property, _) in groups {
        super::auto_index::note_unindexed(snapshot, label, property);
    }
}

pub(crate) async fn scan_node_views(
    snapshot: &Snapshot<'_>,
    label: Option<&str>,
    predicates: &[namidb_storage::sst::predicates::ScanPredicate],
    projection: Option<&[String]>,
    limit: Option<usize>,
) -> Result<Vec<namidb_storage::NodeView>, ExecError> {
    if let Some(label) = label {
        note_scanned_predicates(snapshot, label, predicates);
    }
    scan_node_views_inner(snapshot, label, predicates, projection, limit).await
}

async fn scan_node_views_inner(
    snapshot: &Snapshot<'_>,
    label: Option<&str>,
    predicates: &[namidb_storage::sst::predicates::ScanPredicate],
    projection: Option<&[String]>,
    limit: Option<usize>,
) -> Result<Vec<namidb_storage::NodeView>, ExecError> {
    Ok(match (label, limit) {
        (Some(label), Some(limit)) => {
            snapshot
                .scan_label_with_predicates_and_projection_limited(
                    label, predicates, projection, limit,
                )
                .await?
        }
        (Some(label), None) => {
            snapshot
                .scan_label_with_predicates_and_projection(label, predicates, projection)
                .await?
        }
        (None, Some(limit)) => {
            snapshot
                .scan_all_nodes_with_predicates_and_projection_limited(
                    predicates, projection, limit,
                )
                .await?
        }
        (None, None) => {
            snapshot
                .scan_all_nodes_with_predicates_and_projection(predicates, projection)
                .await?
        }
    })
}

// ───────────────────────── Expand ────────────────────────────────────

/// NDB-04: `RETURN DISTINCT <endpoint-only projections> [LIMIT n]` over a
/// variable-length Expand. When every projected expression reads ONLY the
/// expand's target binding, path multiplicity and seed identity are erased
/// by the DISTINCT — so the exponential trail enumeration can be replaced
/// by a visited-set BFS that emits each endpoint once (see `endpoint_bfs`
/// in [`execute_expand`]). Returns `None` when the shape does not apply;
/// the caller falls back to the ordinary path.
#[allow(clippy::too_many_arguments)]
async fn try_execute_endpoint_distinct_project(
    input: &LogicalPlan,
    items: &[crate::plan::ProjectionItem],
    discard_input_bindings: bool,
    snapshot: &Snapshot<'_>,
    params: &Params,
    outer: Option<&Row>,
    routing: &PlanRouting,
    cap: Option<usize>,
) -> Result<Option<Vec<Row>>, ExecError> {
    // The bare-ORDER-BY lowering places `TopN{keys}` BETWEEN the distinct
    // projection and the Expand (project → order → dedupe; dedup_rows is
    // order-preserving so the sort survives). Look through it when its keys
    // also read only the endpoint — the sort is re-applied to the BFS
    // output below. Defensive: only the no-skip/no-limit shape, which is
    // all that layout is ever built for.
    let empty_keys: &[crate::plan::OrderKey] = &[];
    let (input, sort_keys) = match input {
        LogicalPlan::TopN {
            input: topn_input,
            keys,
            skip: crate::plan::RowCount::Const(0),
            limit: crate::plan::RowCount::Const(u64::MAX),
        } if !keys.is_empty() => (topn_input.as_ref(), keys.as_slice()),
        other => (other, empty_keys),
    };
    if !sort_keys.is_empty() && cap.is_some() {
        return Ok(None);
    }
    let LogicalPlan::Expand {
        input: expand_input,
        source,
        edge_type,
        direction,
        rel_alias,
        target_alias,
        target_labels,
        length,
        optional: false,
        back_reference: false,
        shortest: crate::plan::ShortestMode::None,
        path_binding: None,
        unique_rels,
    } = input
    else {
        return Ok(None);
    };
    if length.is_none() {
        return Ok(None);
    }
    // Multiplicity is only unobservable when the projection (and any
    // looked-through sort key) reads nothing but the endpoint — any other
    // referenced binding (the seed, a rel list) re-introduces per-path /
    // per-seed visibility.
    let mut referenced: BTreeSet<String> = BTreeSet::new();
    for item in items {
        collect_referenced_variables(&item.expression, &mut referenced);
    }
    for key in sort_keys {
        collect_referenced_variables(&key.expression, &mut referenced);
    }
    if referenced.is_empty() || !referenced.iter().all(|name| name == target_alias) {
        return Ok(None);
    }
    let resolved = resolve_length(length, params)?;
    let (min, max) = resolved.as_ref().map(|l| (l.min, l.max)).unwrap_or((1, 1));
    if min > 1 || max <= 1 {
        // A larger minimum needs longer-than-first-visit walks (first-visit
        // dedup would under-return); a single hop has no multiplicity to
        // erase.
        return Ok(None);
    }
    let rows = execute_inner_with_routing(expand_input, snapshot, params, outer, routing).await?;
    let expanded = execute_expand_projected(
        rows,
        source,
        edge_type.as_deref(),
        *direction,
        rel_alias.as_deref(),
        target_alias,
        target_labels,
        resolved.clone(),
        false,
        false,
        crate::plan::ShortestMode::None,
        None,
        unique_rels,
        snapshot,
        routing.edge_read_mode(rel_alias.as_deref(), None),
        should_skip_target_materialize(routing, target_alias, None, resolved, false),
        cap,
        true,
        routing.target_projection(target_alias, None),
        None,
    )
    .await?;
    let mut expanded = expanded;
    if !sort_keys.is_empty() {
        sort_rows(&mut expanded, sort_keys, params)?;
    }
    let projected = project_rows(&expanded, items, discard_input_bindings, params)?;
    Ok(Some(dedup_rows(projected)?))
}

/// Clamp an open-ended variable-length upper bound (`max == u32::MAX`, from a
/// `*` / `*N..` pattern) to the configured hop cap. A finite bound passes
/// through unchanged.
fn clamp_hop_max(max: u32) -> u32 {
    if max == u32::MAX {
        crate::parser::ast::UNBOUNDED_VAR_LENGTH_CAP
    } else {
        max
    }
}

/// Read a variable-length bound supplied as a query parameter (`*1..$n`) as a
/// non-negative hop count.
fn resolve_hop_param(name: &str, params: &Params) -> Result<u32, ExecError> {
    match params.get(name) {
        Some(RuntimeValue::Integer(n)) if *n >= 0 => Ok(*n as u32),
        Some(RuntimeValue::Integer(_)) => Err(ExecError::Runtime(format!(
            "variable-length bound `${name}` must be non-negative"
        ))),
        Some(other) => Err(ExecError::Runtime(format!(
            "variable-length bound `${name}` must be an integer, got {}",
            other.type_name()
        ))),
        None => Err(ExecError::Runtime(format!(
            "variable-length bound parameter `${name}` not provided"
        ))),
    }
}

/// Substitute any parameter bounds in `length` with their runtime values,
/// yielding a fixed range the expand executors can consume directly.
pub(crate) fn resolve_length(
    length: &Option<crate::parser::RelationshipLength>,
    params: &Params,
) -> Result<Option<crate::parser::RelationshipLength>, ExecError> {
    let Some(l) = length else { return Ok(None) };
    let min = match &l.min_param {
        Some(p) => resolve_hop_param(p, params)?,
        None => l.min,
    };
    let max = match &l.max_param {
        Some(p) => resolve_hop_param(p, params)?,
        None => l.max,
    };
    if max < min {
        return Err(ExecError::Runtime(format!(
            "variable-length range resolves to *{min}..{max} (max < min)"
        )));
    }
    Ok(Some(crate::parser::RelationshipLength::fixed(min, max)))
}

/// Semi-join mode of an Expand (the build side of a decorrelated
/// `[NOT] EXISTS`): per input row, emit only the first row that passes
/// `filters` (the Filters stacked on the Expand, applied bottom-up), then
/// stop that row's traversal. The join only reads keys bound below the
/// Expand, so one surviving row per input row decides the same key set.
pub(crate) struct SemiProbe<'a> {
    filters: Vec<&'a Expression>,
    params: &'a Params,
}

impl SemiProbe<'_> {
    fn passes(&self, row: &Row) -> Result<bool, ExecError> {
        for filter in &self.filters {
            if evaluate(filter, row, self.params)?.as_bool() != Some(true) {
                return Ok(false);
            }
        }
        Ok(true)
    }
}

/// [`execute_expand_projected`] binding whole target nodes.
#[allow(clippy::too_many_arguments)]
pub(crate) async fn execute_expand(
    rows: Vec<Row>,
    source: &str,
    edge_type: Option<&[String]>,
    direction: RelationshipDirection,
    rel_alias: Option<&str>,
    target_alias: &str,
    target_labels: &[String],
    length: Option<crate::parser::RelationshipLength>,
    optional: bool,
    back_reference: bool,
    shortest: crate::plan::ShortestMode,
    path_binding: Option<&str>,
    unique_rels: &[String],
    snapshot: &Snapshot<'_>,
    edge_read_mode: EdgeReadMode,
    skip_target_materialize: bool,
    cap: Option<usize>,
    endpoint_distinct: bool,
) -> Result<Vec<Row>, ExecError> {
    execute_expand_projected(
        rows,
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
        snapshot,
        edge_read_mode,
        skip_target_materialize,
        cap,
        endpoint_distinct,
        None,
        None,
    )
    .await
}

/// One Expand over `rows`. `projection` lists the target properties the
/// statement reads (`None` binds whole nodes); see
/// `PlanRouting::target_projection`.
#[allow(clippy::too_many_arguments)]
pub(crate) async fn execute_expand_projected(
    rows: Vec<Row>,
    source: &str,
    edge_type: Option<&[String]>,
    direction: RelationshipDirection,
    rel_alias: Option<&str>,
    target_alias: &str,
    target_labels: &[String],
    length: Option<crate::parser::RelationshipLength>,
    optional: bool,
    back_reference: bool,
    shortest: crate::plan::ShortestMode,
    path_binding: Option<&str>,
    unique_rels: &[String],
    snapshot: &Snapshot<'_>,
    edge_read_mode: EdgeReadMode,
    skip_target_materialize: bool,
    cap: Option<usize>,
    endpoint_distinct: bool,
    projection: Option<&BTreeSet<String>>,
    semi: Option<&SemiProbe<'_>>,
) -> Result<Vec<Row>, ExecError> {
    execute_expand_projected_into(
        rows,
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
        snapshot,
        edge_read_mode,
        skip_target_materialize,
        cap,
        endpoint_distinct,
        projection,
        semi,
        None,
        None,
        None,
    )
    .await
}

// 3.6 c-plan
/// Where a streamed Expand hands each row it produces (see
/// [`try_fused_expand_aggregate`]).
pub(crate) type ExpandSink<'s> = dyn FnMut(Row) -> Result<(), ExecError> + Send + 's;

/// A streamed Expand's consumer that only reads each row (3.7, see
/// `exec::id_pipe`): the row is valid for the call only.
pub(crate) type ExpandSinkRef<'s> = dyn FnMut(&Row) -> Result<(), ExecError> + Send + 's;

/// Where a streamed Expand hands each row it produces.
pub(crate) enum ExpandEmit<'a, 's> {
    /// The consumer takes every row.
    Owned(&'a mut ExpandSink<'s>),
    /// The consumer only reads each row: a single hop then binds every edge
    /// into one reused row per input row instead of a copy per edge
    /// (`exec::id_pipe`).
    Borrowed(&'a mut ExpandSinkRef<'s>),
}

impl ExpandEmit<'_, '_> {
    fn emit(&mut self, row: Row) -> Result<(), ExecError> {
        match self {
            ExpandEmit::Owned(sink) => sink(row),
            ExpandEmit::Borrowed(sink) => sink(&row),
        }
    }

    fn emit_ref(&mut self, row: &Row) -> Result<(), ExecError> {
        match self {
            ExpandEmit::Owned(sink) => sink(row.clone()),
            ExpandEmit::Borrowed(sink) => sink(row),
        }
    }

    fn borrowed(&self) -> bool {
        matches!(self, ExpandEmit::Borrowed(_))
    }
}

/// [`execute_expand_projected`] that, with `sink`, hands every row of the
/// single-hop path to `sink` as it is produced instead of collecting it, and
/// hydrates the endpoints in waves of
/// [`plan_limits::aggregate_expand_wave`](crate::exec::plan_limits::aggregate_expand_wave)
/// edges. The returned rows are the ones the routes that do not stream
/// produced (none on the single-hop path); a caller folds them after the
/// streamed ones, which keeps the emission order.
#[allow(clippy::too_many_arguments)]
pub(crate) async fn execute_expand_projected_into(
    rows: Vec<Row>,
    source: &str,
    edge_type: Option<&[String]>,
    direction: RelationshipDirection,
    rel_alias: Option<&str>,
    target_alias: &str,
    target_labels: &[String],
    length: Option<crate::parser::RelationshipLength>,
    optional: bool,
    back_reference: bool,
    shortest: crate::plan::ShortestMode,
    path_binding: Option<&str>,
    unique_rels: &[String],
    snapshot: &Snapshot<'_>,
    edge_read_mode: EdgeReadMode,
    skip_target_materialize: bool,
    cap: Option<usize>,
    endpoint_distinct: bool,
    projection: Option<&BTreeSet<String>>,
    semi: Option<&SemiProbe<'_>>,
    mut sink: Option<ExpandEmit<'_, '_>>,
    prefilter: Option<&dyn namidb_storage::read::ProjectedNodeFilter>,
    tally_out: Option<&mut Option<crate::exec::memory::RowsTally>>,
) -> Result<Vec<Row>, ExecError> {
    namidb_core::profile_scope!("walker::execute_expand");
    // The label set every id-only endpoint stub of this hop carries,
    // built once and shared.
    let stub_labels: namidb_storage::LabelSet = Arc::new(target_labels.iter().cloned().collect());
    let edge_types = resolve_edge_types(snapshot, edge_type);
    let min = length.as_ref().map(|l| l.min).unwrap_or(1);
    let raw_max = length.as_ref().map(|l| l.max).unwrap_or(1);
    // A shortest path with an open upper bound and a lower bound of at most
    // one searches breadth-first with a visited set, so it ends once the
    // target is reached or the reachable graph is exhausted: no hop cap.
    let max = if shortest != crate::plan::ShortestMode::None && min <= 1 {
        raw_max
    } else {
        clamp_hop_max(raw_max)
    };
    // openCypher: an alias on a variable-length pattern (`[r:KNOWS*1..2]`,
    // any starred range — `*1..1` included) binds the LIST of traversed
    // relationships; only the unstarred fixed form binds a scalar.
    let bind_rel_list = length.is_some();
    // Endpoint-distinct BFS (NDB-04): when the DISTINCT projection above
    // reads ONLY the endpoint binding, path multiplicity and seed identity
    // are unobservable, so the deg^hop trail enumeration collapses to a
    // visited-set BFS — each node expanded once per seed, emitted once
    // globally. Conditions re-checked defensively; the caller
    // (`try_execute_endpoint_distinct_project`) guarantees them.
    let endpoint_bfs = endpoint_distinct
        && shortest == crate::plan::ShortestMode::None
        && !back_reference
        && path_binding.is_none()
        && !optional
        && min <= 1;
    // Cross-seed emission dedup for the endpoint BFS. It is what makes a
    // pushed LIMIT budget (`cap`) exact: the capped prefix of a
    // globally-deduped stream is a prefix of the uncapped DISTINCT result.
    let mut emitted: std::collections::HashSet<NodeId> = std::collections::HashSet::new();
    // In-seed budget exit (3.6). Not for shortest-path modes, whose
    // emission is decided per level.
    let cap_exit = cap.is_some()
        && shortest == crate::plan::ShortestMode::None
        && crate::exec::graph_routes::enabled(crate::exec::graph_routes::Switch::CapExit);

    // Seed-grouped shortest path (NDB-09 follow-up): consecutive seed rows
    // sharing a source (the CrossProduct's row-major (a, b) pairs) run ONE
    // multi-target BFS instead of one identical BFS per row — a 24k-pair
    // workload previously redid the whole-graph BFS 24k times. Lowering
    // guarantees back_reference for shortest mode; the uncapped requirement
    // keeps the LIMIT-pushdown prefix semantics untouched.
    if shortest != crate::plan::ShortestMode::None && back_reference && cap.is_none() {
        return execute_expand_shortest_grouped(
            rows,
            source,
            &edge_types,
            direction,
            rel_alias,
            target_alias,
            target_labels,
            min,
            max,
            optional,
            shortest,
            path_binding,
            snapshot,
            edge_read_mode,
        )
        .await;
    }

    if level_var_length_eligible(cap, shortest, endpoint_bfs, max, &edge_types) {
        return execute_expand_level_window(
            rows,
            source,
            &edge_types,
            direction,
            rel_alias,
            target_alias,
            target_labels,
            min,
            max,
            optional,
            back_reference,
            path_binding,
            unique_rels,
            snapshot,
            edge_read_mode,
            skip_target_materialize,
            projection,
            semi,
            tally_out,
        )
        .await;
    }

    let mut out = Vec::new();
    // Partner-list memo shared across ALL input rows of this operator
    // invocation (item 62): a workload whose rows repeatedly bind the same
    // high-degree tail used to re-fetch and re-materialise the full partner
    // list per row — 159,804 rows x degree 53,473 never terminated. Edge
    // types, direction, and read mode are constant per operator, so the
    // tail alone keys it; Arc sharing keeps a memo hit O(1). Bounded by
    // total memoized edges so a scan across millions of DISTINCT tails
    // cannot hold the whole graph resident.
    const NEIGHBOUR_MEMO_MAX_EDGES: usize = 1_000_000;
    let mut neighbour_memo: HashMap<NodeId, Arc<Vec<EdgeView>>> = HashMap::new();
    let mut neighbour_memo_edges: usize = 0;
    // Each adjacency read or Expand-Into probe is a few dependent range reads
    // of the edge SST; one seed after the other they add up to a
    // millisecond-scale wait per seed (2,958 seeds of a degree-1 hop took
    // over a second). Read the first hop of the seeds ahead with bounded
    // concurrency instead, one window of input rows at a time, so the
    // read-ahead state stays bounded by the window whatever the input size;
    // see `prefetch_seed_neighbours` / `prefetch_exact_edges`.
    let mut exact_memo: HashMap<(NodeId, NodeId), Vec<EdgeView>> = HashMap::new();
    // 3.6 ftrav: under a pushed-down LIMIT the seeds were read one at a
    // time (an adjacency read and an endpoint resolution per seed, so a
    // LIMIT over a few hundred frontier nodes paid a few hundred dependent
    // round trips). They are now read ahead too, in windows that start at
    // one concurrent round of seeds and double, with the endpoints resolved
    // per window up to a budget that also starts near the remaining LIMIT
    // and doubles; the per-row loop and its emission order are unchanged.
    let traversal_batch =
        crate::exec::traversal_work::enabled(crate::exec::traversal_work::Switch::TraversalBatch);
    let capped_read_ahead = traversal_batch
        && cap.is_some()
        && shortest == crate::plan::ShortestMode::None
        && !back_reference
        && rows.len() > 1;
    let prefetch = (cap.is_none() && shortest == crate::plan::ShortestMode::None && rows.len() > 1)
        || capped_read_ahead;
    let exact_prefetch = prefetch && back_reference && max == 1;
    let degree_bound = if prefetch && !exact_prefetch && !edge_types.is_empty() {
        persisted_degree_bound(snapshot, &edge_types, direction)
    } else {
        None
    };
    // 3.6 ftrav: no persisted file of these edge types (every edge is in
    // the memtable, e.g. just ingested): the adjacency is resident, but the
    // endpoints were still resolved one seed at a time. Read the window
    // ahead under the hub edge budget, so the endpoints batch.
    let memtable_edges = traversal_batch
        && prefetch
        && !exact_prefetch
        && !edge_types.is_empty()
        && degree_bound.is_none();
    let mut capped_window = SEED_PREFETCH_CONCURRENCY;
    let mut capped_target_budget = cap.map_or(0, |cap| cap.saturating_mul(4).max(512));
    // A hub anywhere in the edge type (3.5.4: no read-ahead at all, so every
    // seed also resolved its endpoints alone). With sub-windows on, the
    // window is still read ahead, fewer reads at a time and up to an edge
    // budget per window, so the non-hub seeds batch their endpoints.
    let hub_read_ahead = degree_bound.is_some_and(|bound| bound > SEED_PREFETCH_MAX_DEGREE)
        && max == 1
        && !back_reference
        && crate::exec::graph_routes::enabled(crate::exec::graph_routes::Switch::SubWindows);
    let mut seed_prefetch = (degree_bound.is_some()
        && (degree_bound.is_some_and(|bound| bound <= SEED_PREFETCH_MAX_DEGREE) || hub_read_ahead))
        || memtable_edges;
    let mut prefetched_until = 0usize;
    // Accounts `out` and both memos: the neighbour memo can hold up to
    // NEIGHBOUR_MEMO_MAX_EDGES edges with their properties, which a query's
    // memory limit must see.
    let mut meter = crate::exec::memory::GrowthMeter::new();
    let mut exact_memo_bytes = 0usize;
    let mut rows = rows;
    // Endpoints of the current seed window, resolved once for all of its
    // seeds; see `window_expand_targets`.
    // 3.7: the properties the consumer keeps of each endpoint, when the hop
    // binds the endpoint itself (one hop, no path, not a back-reference):
    // the endpoint reads then decode only those (`prepare_expand_targets`).
    let endpoint_projection = projection.filter(|_| {
        max == 1
            && min == 1
            && !back_reference
            && path_binding.is_none()
            && shortest == crate::plan::ShortestMode::None
            && !skip_target_materialize
    });
    // 3.7: endpoint filters pushed into the projected read, for a hop that
    // drops the rows of a refused endpoint (not OPTIONAL).
    let prefilter = prefilter.filter(|_| endpoint_projection.is_some() && !optional);
    let mut window_targets: Option<WindowTargets> = None;
    // 3.6 c-plan: once the hop has resolved a large share of its target
    // label batch by batch, read the label's projected columns once and
    // answer every later endpoint from them (see `exec::expand_scan`).
    let mut scan_plan = crate::exec::expand_scan::ScanTargetsPlan::new(
        snapshot,
        target_labels,
        projection,
        max == 1
            && min == 1
            && !back_reference
            && shortest == crate::plan::ShortestMode::None
            && path_binding.is_none()
            && !endpoint_bfs,
        skip_target_materialize,
        cap.is_some(),
        rows.len(),
    );
    let mut scanned_targets: Option<HashMap<NodeId, namidb_storage::NodeView>> = None;
    // 3.7 (`exec::id_pipe`): a single hop whose consumer only reads its rows
    // binds every edge of an input row into one reused copy of that row,
    // instead of a copy of the input row per edge that the consumer then
    // drops. The rows it sees, and their order, are the same.
    let scratch_mode = sink.as_ref().is_some_and(ExpandEmit::borrowed)
        && crate::exec::id_pipe::enabled()
        && min == 1
        && max == 1
        && !bind_rel_list
        && !back_reference
        && path_binding.is_none()
        && semi.is_none()
        && shortest == crate::plan::ShortestMode::None
        && cap.is_none()
        && !endpoint_bfs;
    // 3.7: endpoint row values built from the hop's views, shared by the
    // rows that reach the same endpoint. Only for a single hop whose rows
    // are collected: they hold every value the map holds, while a streamed
    // consumer drops its rows (and a wave its views) as it goes, and a map
    // of its own values measured no faster.
    let share_views = sink.is_none()
        && crate::exec::id_pipe::enabled()
        && min == 1
        && max == 1
        && shortest == crate::plan::ShortestMode::None
        && path_binding.is_none();
    let mut shared_views: crate::exec::id_hash::IdMap<RuntimeValue> =
        crate::exec::id_hash::id_map(0);
    // 3.7: a single hop moves each step's row into its last use instead of
    // copying it (see the per-edge loop).
    let moves_rows = crate::exec::id_pipe::enabled()
        && min == 1
        && max == 1
        && shortest == crate::plan::ShortestMode::None
        && path_binding.is_none();
    for row_index in 0..rows.len() {
        if row_index >= prefetched_until {
            window_targets = None;
        }
        if row_index >= prefetched_until
            && scanned_targets.is_none()
            && scan_plan
                .as_ref()
                .is_some_and(|plan| plan.due(row_index, rows.len()))
        {
            if let Some(plan) = scan_plan.as_mut() {
                if let Some((map, bytes)) = plan.scan(snapshot).await? {
                    meter.add(bytes)?;
                    scanned_targets = Some(map);
                }
            }
        }
        if row_index >= prefetched_until && (exact_prefetch || seed_prefetch) {
            let window_len = if cap.is_some() {
                capped_window
            } else {
                SEED_PREFETCH_WINDOW
            };
            let mut window_end = row_index.saturating_add(window_len).min(rows.len());
            let window = &rows[row_index..window_end];
            if exact_prefetch {
                // The previous window's probes are dropped with it.
                exact_memo.clear();
                meter.release(exact_memo_bytes);
                exact_memo = prefetch_exact_edges(
                    window,
                    source,
                    target_alias,
                    &edge_types,
                    direction,
                    snapshot,
                    edge_read_mode,
                )
                .await?;
                if meter.active() {
                    exact_memo_bytes = exact_memo
                        .values()
                        .map(|edges| estimate_edges_bytes(edges))
                        .fold(0usize, usize::saturating_add);
                    meter.add(exact_memo_bytes)?;
                }
            } else {
                seed_prefetch = prefetch_seed_neighbours(
                    window,
                    source,
                    &edge_types,
                    direction,
                    snapshot,
                    edge_read_mode,
                    &mut neighbour_memo,
                    &mut neighbour_memo_edges,
                    NEIGHBOUR_MEMO_MAX_EDGES,
                    &mut meter,
                    hub_read_ahead || memtable_edges,
                    degree_bound.filter(|_| hub_read_ahead),
                )
                .await?;
                if seed_prefetch && max == 1 && !back_reference && scanned_targets.is_none() {
                    let (targets, cut) = window_expand_targets(
                        window,
                        source,
                        direction,
                        snapshot,
                        &neighbour_memo,
                        target_labels,
                        skip_target_materialize,
                        cap.is_some().then_some(capped_target_budget),
                        endpoint_projection,
                        prefilter,
                    )
                    .await?;
                    if let (Some(plan), Some(window)) = (scan_plan.as_mut(), targets.as_ref()) {
                        for (covered, resolved) in &window.subs {
                            plan.observe(resolved, covered.len());
                        }
                    }
                    window_targets = targets;
                    // A capped window cut at its endpoint budget: the next
                    // window starts at the first seed left out (at least one
                    // seed further, which resolves its own endpoints).
                    if let Some(cut) = cut {
                        window_end = row_index.saturating_add(cut.max(1)).min(window_end);
                    }
                }
                if cap.is_some() {
                    crate::exec::traversal_work::record_capped_batched_window();
                    capped_window = capped_window.saturating_mul(2).min(SEED_PREFETCH_WINDOW);
                    capped_target_budget = capped_target_budget.saturating_mul(2);
                }
            }
            prefetched_until = window_end;
        }
        let row = std::mem::take(&mut rows[row_index]);
        // Deadline + row-cap guards: a multi-seed (or variable-length)
        // expansion is the most expensive operator, so bound it at every
        // seed boundary and fail fast before `out` grows past the cap.
        crate::exec::limits::check_deadline()?;
        crate::exec::limits::check_row_cap(out.len())?;
        meter.observe(&out)?;
        // LIMIT-pushdown budget (set only via `execute_capped`, never on
        // the normal path). Checked at the seed boundary BEFORE processing
        // the next input row, so every consumed seed contributes its
        // COMPLETE edge set and `out` stays an order-preserving prefix of
        // the uncapped result. `cap == Some(0)` returns empty immediately.
        if let Some(cap) = cap {
            if out.len() >= cap {
                break;
            }
        }
        let starting = match row.get(source) {
            Some(RuntimeValue::Node(n)) => n.id,
            // A NULL source (padded by an earlier OPTIONAL MATCH) matches
            // nothing: OPTIONAL pads again, a plain MATCH drops the row.
            Some(RuntimeValue::Null) => {
                if optional {
                    let padded = optional_null_row(
                        row,
                        rel_alias,
                        target_alias,
                        back_reference,
                        path_binding,
                    );
                    match sink.as_mut() {
                        Some(sink) => sink.emit(padded)?,
                        None => out.push(padded),
                    }
                }
                continue;
            }
            _ => {
                return Err(ExecError::Runtime(format!(
                    "Expand source `{}` is not a Node",
                    source
                )))
            }
        };

        let bound_rels = bound_rel_keys(unique_rels.iter().map(|name| row.get(name)));

        // Back-reference: read the existing binding once. The
        // traversal explores the frontier freely; only paths whose
        // tail matches `existing_target_id` are kept as results.
        let (existing_target_id, bound_target_matches_labels): (Option<NodeId>, bool) =
            if back_reference {
                match row.get(target_alias) {
                    Some(RuntimeValue::Node(n)) => (
                        Some(n.id),
                        target_labels.iter().all(|label| n.labels.contains(label)),
                    ),
                    // A NULL back-reference cannot satisfy a relationship pattern,
                    // including a zero-hop variable-length pattern.
                    Some(RuntimeValue::Null) => (None, false),
                    other => {
                        return Err(ExecError::Runtime(format!(
                            "Expand back-reference target `{}` is not a Node (got {:?})",
                            target_alias, other
                        )))
                    }
                }
            } else {
                (None, true)
            };

        // Zero-length patterns (`*0..n`): the source node itself
        // counts as a valid match at hop 0. Emit it before stepping
        // out; downstream filters / target labels still apply.
        let mut hop_results: Vec<Row> = Vec::new();
        let mut hop_meter = crate::exec::memory::GrowthMeter::new();
        let mut matched_any = false;
        // Semi-join mode: a surviving zero-hop row already decides the seed.
        let mut zero_decides = false;
        if min == 0 {
            let mut zero_row = row.clone();
            if !back_reference {
                // The target_alias must be bound for downstream
                // operators that read it. Materialise the source as
                // the target (graph-theoretic identity at hop 0).
                if let Some(RuntimeValue::Node(n)) = row.get(source) {
                    zero_row.set(target_alias.to_string(), RuntimeValue::Node(n.clone()));
                }
            }
            if let Some(name) = rel_alias {
                // No edge traversed at hop 0 → the alias is the empty list
                // (openCypher: a variable-length alias is always a list).
                zero_row.set(name, RuntimeValue::List(Vec::new()));
            }
            // At hop 0 the source node IS the far end, so the pattern's target
            // labels constrain it: `(a)-[:R*0..n]->(x:Label)` may bind the
            // source as `x` only if the source itself carries every target
            // label. Without this, `*0..` returned wrongly-labelled hop-0 rows
            // (the label check for hops ≥1 lives in the traversal, which hop 0
            // skips).
            let source_has_target_labels = match row.get(source) {
                Some(RuntimeValue::Node(n)) => target_labels.iter().all(|l| n.labels.contains(l)),
                _ => target_labels.is_empty(),
            };
            let zero_keeps = bound_target_matches_labels
                && source_has_target_labels
                && match existing_target_id {
                    Some(existing) => starting == existing,
                    None => true,
                };
            let zero_keeps = zero_keeps
                && match semi {
                    Some(semi) => semi.passes(&zero_row)?,
                    None => true,
                };
            if zero_keeps && (!endpoint_bfs || emitted.insert(starting)) {
                hop_results.push(zero_row);
                matched_any = true;
                zero_decides = semi.is_some();
            }
        }

        // Materialise the BFS trail only when shortestPath asked for
        // it. The head node opens the trail; each Expand hop appends
        // a Rel + a target Node so `RuntimeValue::Path` can be
        // assembled on the hit row (RFC-023).
        let materialise_trail = path_binding.is_some();
        let initial_trail = if materialise_trail {
            match row.get(source) {
                Some(RuntimeValue::Node(n)) => {
                    vec![RuntimeValue::Node(n.clone())]
                }
                _ => Vec::new(),
            }
        } else {
            Vec::new()
        };
        let mut frontier: Vec<Step> = if bound_target_matches_labels {
            vec![Step {
                tail: starting,
                row: row.clone(),
                trail: initial_trail,
                rels: Vec::new(),
                rel_values: Vec::new(),
                alt: false,
            }]
        } else {
            Vec::new()
        };
        // Shortest-mode BFS pruning (RFC-023): a node reached at an earlier
        // hop cannot lie on a shortest path discovered later, and every prefix
        // of an unweighted shortest path is itself a shortest path — so
        // dropping re-visits preserves ALL shortest paths while bounding the
        // frontier at O(V) per level. The unpruned frontier enumerates every
        // WALK from the seed (deg^hop entries, each a full Row + trail clone),
        // which blows up exponentially on realistic average-degree graphs.
        // `First` mode additionally keeps a single walk per node within a
        // level (only one path per target is emitted anyway). Only engaged
        // for `min <= 1`: a larger minimum needs longer-than-shortest walks,
        // which the exhaustive frontier still provides.
        let bfs_prune = shortest != crate::plan::ShortestMode::None && min <= 1;
        let prune_visits = bfs_prune || endpoint_bfs;
        // Shortest-mode pruning pre-visits the seed (a path back to it is
        // never shortest); the endpoint BFS must NOT — the seed can be its
        // own endpoint through a cycle within [min..max].
        let mut visited: std::collections::HashSet<NodeId> = if bfs_prune {
            std::collections::HashSet::from([starting])
        } else {
            std::collections::HashSet::new()
        };
        // `*2..N` shortestPath needs walks longer than the shortest, which
        // node-visited pruning would drop; dedup the frontier on (node, hop)
        // instead so it stays O(V) per level rather than deg^hop. First-mode
        // only: allShortestPaths must keep every distinct same-length path.
        // The kept walk at (node, hop) can be trail-blocked where a dropped
        // one was not; 3.7 detects that and searches again (`lower_bound`).
        let mut hop_keyed_prune = shortest == crate::plan::ShortestMode::First && min >= 2;
        let mut visited_at_hop: std::collections::HashSet<(NodeId, u32)> =
            std::collections::HashSet::new();
        // 3.7: an exact search for a lower bound of 2 or more (see
        // `lower_bound`). `allShortestPaths` first finds the target's
        // shortest length with the `First` search (`probing`), then
        // enumerates every trail of that length.
        let exact_lower = shortest != crate::plan::ShortestMode::None
            && min >= 2
            && max > 1
            && lower_bound::enabled();
        let mut probing = exact_lower
            && shortest == crate::plan::ShortestMode::All
            && existing_target_id.is_some()
            && semi.is_none();
        let mut mode = if probing {
            crate::plan::ShortestMode::First
        } else {
            shortest
        };
        let mut keyed: Option<lower_bound::KeyedLevels> = None;
        if exact_lower {
            // A semi-join's predicate sees the path: keep every walk.
            hop_keyed_prune = mode == crate::plan::ShortestMode::First && semi.is_none();
            keyed = hop_keyed_prune
                .then(|| lower_bound::KeyedLevels::new(lower_bound::FIRST_CAP, starting));
        }
        let restart_frontier = exact_lower.then(|| frontier.clone());
        let mut max_run = max;
        let hop_start = min.max(1);
        let _ = hop_start;
        let mut cap_met = false;
        let mut seed_done = false;
        if zero_decides {
            frontier.clear();
        }
        let mut hop: u32 = 0;
        while hop < max_run {
            hop += 1;
            if frontier.is_empty() {
                break;
            }
            // A single seed's expansion can dwarf the whole result set (a
            // dense 6-hop enumeration is millions of walks), so the deadline
            // and row cap must fire INSIDE the traversal too — the
            // seed-boundary checks alone let one seed burn unbounded time
            // and memory before erroring (field-found: a K20 `*1..6`
            // DISTINCT query hung past the 30 s budget).
            crate::exec::limits::check_deadline()?;
            crate::exec::limits::check_row_cap(out.len() + hop_results.len() + frontier.len())?;
            // Working memory of one seed's traversal: the rows emitted so
            // far plus the live frontier, which is rebuilt every hop (#203).
            if meter.active() {
                hop_meter.observe(&hop_results)?;
                let frontier_bytes = frontier
                    .iter()
                    .map(|step| crate::exec::memory::estimate_row_bytes(&step.row))
                    .fold(0usize, usize::saturating_add);
                crate::exec::memory::check_transient(
                    meter
                        .bytes()
                        .saturating_add(hop_meter.bytes())
                        .saturating_add(frontier_bytes),
                )?;
            }
            let mut guard_tick: u32 = 0;
            // The reused row of `scratch_mode`, the step it belongs to, and
            // the step whose row was moved out (`moves_rows`).
            let mut scratch = Row::new();
            let mut scratch_for: Option<usize> = None;
            let mut taken_step: Option<usize> = None;
            let mut next_frontier = Vec::new();
            let mut probe_len: Option<u32> = None;
            let mut level_seen: std::collections::HashSet<NodeId> =
                std::collections::HashSet::new();
            // Phase 1: pre-collect neighbours for every step so we can
            // batch-prewarm `Snapshot::lookup_node` once per hop (Fix #3b).
            // Without this, each (step, edge) pair issues its own
            // `lookup_node` SST decode — the dominant cost in cold IC09
            // (2 k+ uncached lookups × 4.2 ms each in the SF1 profile).
            let mut step_neighbours: Vec<(Step, Arc<Vec<EdgeView>>)> =
                Vec::with_capacity(frontier.len());
            // Cooperative cancellation for the loops below that only touch
            // memoised adjacency or already-hydrated targets (no storage
            // read, so no storage probe): over a hub's neighbourhood they
            // ran for seconds after a cancel.
            let mut probe = crate::exec::limits::DeadlineProbe::new();
            // 3.6 ftrav: the frontier's adjacency was read one tail after
            // the other (a two-hop neighbourhood with a few hundred
            // frontier nodes paid a few hundred dependent round trips in the
            // endpoint BFS of `RETURN DISTINCT` and under a LIMIT). Read the
            // tails the memo lacks as one concurrent, type-major pass first;
            // the loop below consumes them in frontier order as before.
            let mut level_lists: HashMap<NodeId, Arc<Vec<EdgeView>>> = HashMap::new();
            if traversal_batch && !(back_reference && max == 1) && frontier.len() > 1 {
                let mut seen_tails = std::collections::HashSet::new();
                let missing: Vec<NodeId> = frontier
                    .iter()
                    .map(|step| step.tail)
                    .filter(|tail| !neighbour_memo.contains_key(tail) && seen_tails.insert(*tail))
                    .collect();
                if missing.len() > 1 {
                    let lists = read_level_neighbours(
                        snapshot,
                        &edge_types,
                        direction,
                        &missing,
                        edge_read_mode,
                    )
                    .await?;
                    for (tail, list) in missing.into_iter().zip(lists) {
                        let list = Arc::new(list);
                        if neighbour_memo_edges.saturating_add(list.len())
                            <= NEIGHBOUR_MEMO_MAX_EDGES
                        {
                            if meter.active() {
                                meter.add(estimate_edges_bytes(&list))?;
                            }
                            neighbour_memo_edges += list.len();
                            neighbour_memo.insert(tail, list);
                        } else {
                            level_lists.insert(tail, list);
                        }
                    }
                }
            }
            for step in frontier.drain(..) {
                probe.tick()?;
                let neighbours: Arc<Vec<EdgeView>> = if back_reference && max == 1 {
                    Arc::new(match existing_target_id {
                        Some(target) if exact_memo.contains_key(&(step.tail, target)) => {
                            exact_memo[&(step.tail, target)].clone()
                        }
                        Some(target) => {
                            exact_edges_between_any(
                                snapshot,
                                &edge_types,
                                direction,
                                step.tail,
                                target,
                                edge_read_mode,
                            )
                            .await?
                        }
                        None => Vec::new(),
                    })
                } else if let Some(hit) = neighbour_memo.get(&step.tail) {
                    Arc::clone(hit)
                } else if let Some(hit) = level_lists.get(&step.tail) {
                    Arc::clone(hit)
                } else {
                    let fetched = Arc::new(
                        neighbours_of_any(
                            snapshot,
                            &edge_types,
                            direction,
                            step.tail,
                            edge_read_mode,
                        )
                        .await?,
                    );
                    if neighbour_memo_edges.saturating_add(fetched.len())
                        <= NEIGHBOUR_MEMO_MAX_EDGES
                    {
                        if meter.active() {
                            meter.add(estimate_edges_bytes(&fetched))?;
                        }
                        neighbour_memo_edges += fetched.len();
                        neighbour_memo.insert(step.tail, Arc::clone(&fetched));
                    }
                    fetched
                };
                step_neighbours.push((step, neighbours));
            }
            // Phase 2, in WAVES when a pushed-down LIMIT is in play.
            //
            // Hydrating every endpoint before emitting anything makes
            // `LIMIT 1` cost what the whole traversal costs: at degree
            // 160k that is ~2.0s where the adjacency read alone is 0.65s.
            // But the cap CANNOT simply truncate the endpoint list: the
            // per-edge loop below rejects edges on a dozen paths (label
            // mismatch, membership, the trail rule, visited pruning, an
            // absent node), so hydrating "the first N" and stopping
            // UNDERFILLS whenever one is rejected — fewer rows than asked
            // for, a wrong answer rather than a slow one.
            //
            // So: hydrate a window, run the per-edge loop over exactly that
            // window, and take another window only if the cap is still
            // unmet. Windows are consecutive, so `out` stays an
            // order-preserving prefix of the uncapped result. The window
            // doubles, bounding the number of hydration round-trips at
            // log(degree) while keeping the first one small.
            //
            // Restricted to the shape where a window is provably
            // independent: `max == 1` (one round, so nothing carries into a
            // next hop), no back-reference, no shortest-path mode and no
            // endpoint BFS (all three carry pruning state whose meaning
            // depends on seeing a whole level).
            let total_edges: usize = step_neighbours.iter().map(|(_, n)| n.len()).sum();
            // 3.6 c-plan: a streamed Expand (rows folded as they are
            // produced) hydrates in fixed waves too, so it holds one wave of
            // endpoint views at a time instead of every endpoint of a hub.
            let sink_waves = sink.is_some()
                && max == 1
                && !back_reference
                && shortest == crate::plan::ShortestMode::None
                && !endpoint_bfs;
            let wave_hydration = (cap.is_some()
                && max == 1
                && !back_reference
                && shortest == crate::plan::ShortestMode::None
                && !endpoint_bfs)
                || sink_waves;
            let mut wave_start = 0usize;
            // An identity-only, unlabelled endpoint is only proven to exist,
            // and is rejected only when it was deleted, so the first window
            // is exactly the cap: a seed under `LIMIT 4` proves four
            // endpoints, not 512 (each proof can be a node-record read when
            // the node SSTs overlap or the memtable holds nodes). A shortfall
            // doubles the window as usual. Labelled or hydrated endpoints
            // keep the wider first window, where rejections are common.
            let identity_endpoints = skip_target_materialize && target_labels.is_empty();
            let mut wave_size = match cap {
                Some(cap) if wave_hydration && identity_endpoints => cap.max(1),
                Some(cap) if wave_hydration => cap.saturating_mul(4).max(512),
                _ if sink_waves => crate::exec::plan_limits::aggregate_expand_wave(),
                _ => total_edges,
            };
            while wave_start < total_edges || wave_start == 0 {
                let wave_end = wave_start.saturating_add(wave_size).min(total_edges);
                // Storage charges the endpoint views it hydrates for this
                // wave; a streamed wave drops them before the next one.
                let wave_storage_mark =
                    sink_waves.then(crate::exec::memory::storage_retained_bytes);
                // 3.7: a seed whose whole partner list the seed window
                // resolved is covered: its endpoints need no collecting to
                // check that.
                let listed_hit = if moves_rows && !back_reference && step_neighbours.len() == 1 {
                    window_targets
                        .as_ref()
                        .and_then(|window| window.for_seed_list(starting, &step_neighbours[0].1))
                } else {
                    None
                };
                // Collect the endpoints of THIS window only.
                let mut unique_targets: Vec<NodeId> = Vec::new();
                let mut seen_targets = crate::exec::id_hash::id_set(0);
                if !back_reference && listed_hit.is_none() {
                    let mut edge_index = 0usize;
                    for (step, ns) in step_neighbours.iter() {
                        for edge in ns.iter() {
                            probe.tick()?;
                            let i = edge_index;
                            edge_index += 1;
                            if i < wave_start {
                                continue;
                            }
                            if i >= wave_end {
                                break;
                            }
                            let tid = partner_id(edge, direction, step.tail);
                            if seen_targets.insert(tid) {
                                unique_targets.push(tid);
                            }
                        }
                        if edge_index >= wave_end {
                            break;
                        }
                    }
                }
                // Either prove endpoint labels through the compact
                // `(LabelId,NodeId)` sidecar (identity-only target), or
                // prewarm the ordinary point cache for this window. This
                // keeps work proportional to touched endpoints and avoids
                // hydrating large vectors solely to evaluate `(:Label)`.
                let window_hit = listed_hit.or_else(|| {
                    window_targets
                        .as_ref()
                        .and_then(|window| window.for_seed(starting, &unique_targets))
                });
                let own_targets;
                let target_membership = match window_hit {
                    Some(targets) => targets,
                    None => {
                        own_targets = match scanned_targets.as_ref() {
                            // 3.6 c-plan: answered by the label scan.
                            Some(map) => {
                                crate::exec::expand_scan::targets_from_scan(map, &unique_targets)
                            }
                            None => {
                                let resolved = prepare_expand_targets_filtered(
                                    snapshot,
                                    target_labels,
                                    &unique_targets,
                                    skip_target_materialize,
                                    true,
                                    max > 1,
                                    endpoint_projection,
                                    prefilter,
                                )
                                .await?;
                                if let Some(plan) = scan_plan.as_mut() {
                                    plan.observe(&resolved, unique_targets.len());
                                }
                                resolved
                            }
                        };
                        &own_targets
                    }
                };
                // Flattened so a window is a plain slice of the (step, edge)
                // sequence. `shortest == First` breaking out of this loop is
                // what the per-step break did before: once a hit is found in
                // that mode the whole BFS for this seed stops.
                let mut edge_index = 0usize;
                'wave_edges: for (step_index, (step, ns)) in step_neighbours.iter_mut().enumerate()
                {
                    let step_edges = ns.len();
                    for (edge_pos, edge) in ns.iter().enumerate() {
                        let i = edge_index;
                        edge_index += 1;
                        if i < wave_start {
                            continue;
                        }
                        if i >= wave_end {
                            break 'wave_edges;
                        }
                        // Periodic in-loop guard: the (step × edge) space is the
                        // deg^hop blowup itself, so probe the budgets every few
                        // thousand edges rather than once per hop.
                        guard_tick = guard_tick.wrapping_add(1);
                        if guard_tick.is_multiple_of(4096) {
                            crate::exec::limits::check_deadline()?;
                            crate::exec::limits::check_row_cap(
                                out.len() + hop_results.len() + next_frontier.len(),
                            )?;
                        }
                        if reuses_bound_rel(&bound_rels, edge) {
                            continue;
                        }
                        let target_id = partner_id(edge, direction, step.tail);
                        if prune_visits {
                            // Reached at an earlier level → any path through it now
                            // is longer than shortest (endpoint BFS: already
                            // expanded and emitted at its first level); skip both
                            // as a result and as a frontier extension.
                            if visited.contains(&target_id) {
                                continue;
                            }
                            // One walk per node per level suffices for `First` and
                            // for the endpoint BFS; `All` keeps every same-level
                            // arrival (each is a distinct shortest path).
                            if (shortest == crate::plan::ShortestMode::First || endpoint_bfs)
                                && !level_seen.insert(target_id)
                            {
                                continue;
                            }
                        }
                        // Cypher relationship uniqueness (trail semantics): a
                        // relationship may appear at most once per matched path.
                        // Skip an edge already traversed on this path so a
                        // variable-length pattern cannot walk the same edge back
                        // (e.g. `-[:R*2..2]-` over a single edge → a-r-b-r-a). Only
                        // enforced for multi-hop expansions; a single hop can never
                        // repeat a relationship. The identity is the STORED edge
                        // `(edge_type, src, dst)`, so a Both-direction traversal of
                        // the same edge in either orientation collapses to one key.
                        let edge_key = if max > 1 {
                            Some((edge.edge_type.clone(), edge.src, edge.dst, edge.ordinal))
                        } else {
                            None
                        };
                        if let Some(k) = &edge_key {
                            if step.rels.contains(k) {
                                if let Some(keyed) = keyed.as_mut() {
                                    keyed.blocked(step.alt, step.tail, target_id, k);
                                }
                                continue;
                            }
                        }
                        // (node, hop) dedup AFTER the trail check, so a walk the
                        // trail rule rejects cannot consume the slot a valid
                        // alternative arrival needed.
                        if hop_keyed_prune {
                            let kept = match (keyed.as_mut(), &edge_key) {
                                (Some(keyed), Some(k)) => keyed.arrive(target_id, k),
                                _ => visited_at_hop.insert((target_id, hop)),
                            };
                            if !kept {
                                continue;
                            }
                        }
                        // Back-reference fast path: skip the lookup_node
                        // (the binding's NodeView is already on the row).
                        // For non-back-reference, fetch the view so we
                        // can populate / label-filter.
                        // The far-end label(s) constrain which reached nodes are
                        // RESULTS — not which may be traversed THROUGH. For a
                        // multi-hop (`*`) expansion we therefore traverse every
                        // existing neighbour and let `target_is_result` gate the hit.
                        // Pruning the frontier on a label mismatch (the pre-fix bug)
                        // made `(s)-[:R*1..n]->(a:Label)` return empty whenever the
                        // intermediate nodes were not themselves `Label`.
                        let mut target_is_result = true;
                        // 3.7: the endpoint's shared row value (`ExpandTargets::Bound`).
                        let mut target_bound: Option<&RuntimeValue> = None;
                        let target_view_opt = if back_reference {
                            None
                        } else if skip_target_materialize {
                            match target_membership {
                                ExpandTargets::Membership(membership) => {
                                    if !membership.get(&target_id).copied().unwrap_or(false) {
                                        continue;
                                    }
                                }
                                ExpandTargets::Traversal(state) => match state.get(&target_id) {
                                    Some((true, is_result)) => target_is_result = *is_result,
                                    _ => continue,
                                },
                                _ => continue,
                            }
                            None
                        } else if let ExpandTargets::Bound(values, rejected) = target_membership {
                            match values.get(&target_id) {
                                None if rejected.contains(&target_id) => continue,
                                Some(value) => {
                                    let matches = matches!(
                                        value,
                                        RuntimeValue::Node(node)
                                            if target_labels.iter().all(|l| node.labels.contains(l))
                                    );
                                    if !matches {
                                        if max == 1 {
                                            continue;
                                        }
                                        target_is_result = false;
                                    }
                                    target_bound = Some(value);
                                    None
                                }
                                // As for `Views`: the point reader decides.
                                None => match expand_point_read(snapshot, target_id).await? {
                                    Some(v) => {
                                        let matches =
                                            target_labels.iter().all(|l| v.labels.contains(l));
                                        if !matches && max == 1 {
                                            continue;
                                        }
                                        target_is_result = matches;
                                        Some(std::borrow::Cow::Owned(v))
                                    }
                                    None => continue,
                                },
                            }
                        } else if let ExpandTargets::Views(views, rejected) = target_membership {
                            // The hop's own materialisation answers directly, so a
                            // large fan-out no longer depends on cache retention.
                            // The batch resolves by id across every descriptor, so
                            // it describes nodes of ANY label — which is what lets
                            // a multi-hop traversal use it too.
                            match views.get(&target_id) {
                                // Proven not to carry the label (single hop).
                                None if rejected.contains(&target_id) => continue,
                                Some(v) => {
                                    if target_labels.iter().all(|l| v.labels.contains(l)) {
                                        Some(std::borrow::Cow::Borrowed(v))
                                    } else if max > 1 {
                                        // Multi-hop: the far-end label decides
                                        // whether this node is a RESULT, never
                                        // whether it may be traversed. Pruning the
                                        // frontier on a mismatch is what made
                                        // `(s)-[:R*1..n]->(a:L)` return empty when
                                        // the intermediates were not themselves L.
                                        target_is_result = false;
                                        Some(std::borrow::Cow::Borrowed(v))
                                    } else {
                                        continue;
                                    }
                                }
                                // Absent from the batch is NOT absent from the
                                // graph: fall back to the authoritative point
                                // reader so a batch that under-reports can never
                                // drop a real row.
                                None => match expand_point_read(snapshot, target_id).await? {
                                    Some(v) => {
                                        let matches =
                                            target_labels.iter().all(|l| v.labels.contains(l));
                                        if !matches && max == 1 {
                                            continue;
                                        }
                                        target_is_result = matches;
                                        Some(std::borrow::Cow::Owned(v))
                                    }
                                    None => continue,
                                },
                            }
                        } else if matches!(target_membership, ExpandTargets::Cold(rejected) if rejected.contains(&target_id))
                        {
                            // Proven not to carry the label (single hop, over budget).
                            continue;
                        } else if let Some(label) = target_labels.first() {
                            if max > 1 {
                                // Multi-hop: traverse through any existing node; the
                                // far-end label gates only whether it is a result.
                                match expand_point_read(snapshot, target_id).await? {
                                    Some(v) => {
                                        target_is_result =
                                            target_labels.iter().all(|l| v.labels.contains(l));
                                        Some(std::borrow::Cow::Owned(v))
                                    }
                                    None => continue,
                                }
                            } else {
                                // Single hop: the target IS the result, so a label
                                // mismatch excludes the edge (no traversal beyond it).
                                // Conjunctive multi-label: must carry EVERY label.
                                crate::exec::graph_routes::record_expand_hydration(1);
                                match snapshot.lookup_node(label, target_id).await? {
                                    Some(v)
                                        if target_labels.iter().all(|l| v.labels.contains(l)) =>
                                    {
                                        Some(std::borrow::Cow::Owned(v))
                                    }
                                    _ => continue,
                                }
                            }
                        } else {
                            match expand_point_read(snapshot, target_id).await? {
                                Some(v) => Some(std::borrow::Cow::Owned(v)),
                                None => continue,
                            }
                        };
                        // Only a bound relationship or a path trail reads it.
                        let rel_value = (rel_alias.is_some() || materialise_trail)
                            .then(|| RuntimeValue::Rel(Box::new(RelValue::from(edge.clone()))));
                        let mut new_row = match scratch_for.take() {
                            // Every binding this hop sets is set again below.
                            Some(at) if scratch_mode && at == step_index => {
                                std::mem::take(&mut scratch)
                            }
                            // 3.7: a single hop's step feeds no later level,
                            // so its row moves into the reused row, or into
                            // the row of its last edge, instead of a copy.
                            _ if moves_rows
                                && taken_step != Some(step_index)
                                && (scratch_mode || edge_pos + 1 == step_edges) =>
                            {
                                taken_step = Some(step_index);
                                std::mem::take(&mut step.row)
                            }
                            _ if taken_step == Some(step_index) => {
                                return Err(ExecError::Runtime(
                                    "Expand: a moved input row was read again".into(),
                                ));
                            }
                            _ => step.row.clone(),
                        };
                        let mut new_rel_values = step.rel_values.clone();
                        if bind_rel_list {
                            if rel_alias.is_some() {
                                new_rel_values.extend(rel_value.clone());
                            }
                        } else if let Some(name) = rel_alias {
                            // A fixed single relationship (`[r:KNOWS]`, no `*`)
                            // binds the scalar relationship.
                            if let Some(rel_value) = &rel_value {
                                new_row.set(name, rel_value.clone());
                            }
                        }
                        // For shortestPath trail materialisation we need a
                        // target NodeValue regardless of `skip_target_materialize`.
                        // Compute it once below and reuse for both the row binding
                        // and the trail.
                        let target_node_value: Option<NodeValue> =
                            if let Some(RuntimeValue::Node(node)) = target_bound {
                                materialise_trail.then(|| node.as_ref().clone())
                            } else if let Some(view) = target_view_opt.as_ref() {
                                // Only the path trail needs the whole node
                                // (the row binding below is projected).
                                materialise_trail.then(|| NodeValue::from(view.as_ref().clone()))
                            } else if back_reference {
                                if materialise_trail && Some(target_id) != existing_target_id {
                                    // The trail must carry the node actually
                                    // reached at THIS hop. The pre-bound value is
                                    // only correct at the final target; reusing
                                    // it for intermediates made `nodes(p)` repeat
                                    // the endpoint (["n0", "n2", "n2"]).
                                    scan_node_for_id(snapshot, target_id)
                                        .await?
                                        .map(NodeValue::from)
                                } else {
                                    // Back-reference uses the pre-bound NodeView
                                    // from the existing target_alias on the row.
                                    match row.get(target_alias) {
                                        Some(RuntimeValue::Node(n)) => Some(n.as_ref().clone()),
                                        _ => None,
                                    }
                                }
                            } else if skip_target_materialize {
                                Some(NodeValue {
                                    id: target_id,
                                    labels: stub_labels.clone(),
                                    properties: std::collections::BTreeMap::new(),
                                })
                            } else {
                                None
                            };

                        if let Some(value) = target_bound {
                            new_row.set(target_alias.to_string(), value.clone());
                        } else if let Some(view) = target_view_opt {
                            new_row.set(
                                target_alias.to_string(),
                                match view {
                                    // 3.7: one row value per endpoint, shared
                                    // by the rows that reach it.
                                    std::borrow::Cow::Borrowed(view) if share_views => {
                                        match shared_views.get(&target_id) {
                                            Some(value) => value.clone(),
                                            None => {
                                                let value = projected_node_ref(view, projection);
                                                if shared_views.len() < SHARED_VIEW_VALUES_MAX {
                                                    // The rows hold the value;
                                                    // the map adds its entry.
                                                    meter.add(SHARED_VIEW_ENTRY_BYTES)?;
                                                    shared_views.insert(target_id, value.clone());
                                                }
                                                value
                                            }
                                        }
                                    }
                                    std::borrow::Cow::Borrowed(view) => {
                                        projected_node_ref(view, projection)
                                    }
                                    std::borrow::Cow::Owned(view) => {
                                        projected_node(view, projection)
                                    }
                                },
                            );
                        } else if skip_target_materialize && !back_reference {
                            // id-only stub: enough for the next Expand to read
                            // `.id`; `label` is preserved so RuntimeValue::Node
                            // still type-checks for downstream Expand source reads.
                            if let Some(nv) = &target_node_value {
                                new_row.set(
                                    target_alias.to_string(),
                                    RuntimeValue::Node(Arc::new(nv.clone())),
                                );
                            }
                        }
                        // Back-reference: the binding stays at the
                        // original existing target; new_row already
                        // carries it from row.clone() above.
                        if scratch_mode {
                            // One hop (`min == max == 1`): this edge's row is
                            // a result, read by the consumer in place.
                            let keeps = bound_target_matches_labels
                                && target_is_result
                                && existing_target_id.is_none_or(|existing| existing == target_id);
                            if keeps {
                                matched_any = true;
                                if let Some(sink) = sink.as_mut() {
                                    sink.emit_ref(&new_row)?;
                                }
                            }
                            scratch = new_row;
                            scratch_for = Some(step_index);
                            continue;
                        }
                        let mut new_trail = step.trail.clone();
                        if materialise_trail {
                            new_trail.extend(rel_value);
                            if let Some(nv) = target_node_value {
                                new_trail.push(RuntimeValue::Node(Arc::new(nv)));
                            } else {
                                new_trail.push(RuntimeValue::Null);
                            }
                        }
                        let mut new_rels = step.rels.clone();
                        if let Some(k) = &edge_key {
                            new_rels.push(k.clone());
                        }
                        // The frontier feeds the NEXT round, so on the last hop
                        // every entry is dead on arrival — and each one costs a
                        // DEEP clone of the row (every binding, whole node values
                        // included), its trail and its relationship list, per
                        // matched edge. This was fixed for `max == 1` after a
                        // 53k-degree hub turned it into hundreds of MB of pure
                        // waste (sixth field report); `hop == max` is the same
                        // waste for exactly the same reason, and a `*1..2` over a
                        // 300x300 fan-out spent longer building the doomed
                        // frontier than answering the query.
                        if hop < max_run {
                            next_frontier.push(Step {
                                tail: target_id,
                                row: new_row.clone(),
                                trail: new_trail.clone(),
                                rels: new_rels,
                                rel_values: new_rel_values.clone(),
                                alt: step.alt,
                            });
                        }
                        if hop >= min.max(1) {
                            let keeps = bound_target_matches_labels
                                && target_is_result
                                && match existing_target_id {
                                    Some(existing) => target_id == existing,
                                    None => true,
                                };
                            if keeps && probing {
                                // The shortest length is `hop`; the
                                // enumeration below emits the paths.
                                probe_len = Some(hop);
                                break 'wave_edges;
                            }
                            if keeps {
                                let mut hit_row = new_row;
                                if bind_rel_list {
                                    if let Some(name) = rel_alias {
                                        hit_row.set(
                                            name.to_string(),
                                            RuntimeValue::List(new_rel_values.clone()),
                                        );
                                    }
                                }
                                if let Some(name) = path_binding {
                                    hit_row.set(name.to_string(), RuntimeValue::Path(new_trail));
                                }
                                if let Some(semi) = semi {
                                    if !semi.passes(&hit_row)? {
                                        continue;
                                    }
                                }
                                matched_any = true;
                                match sink.as_mut() {
                                    // 3.6 c-plan: streamed, never collected.
                                    Some(sink) => sink.emit(hit_row)?,
                                    None => hop_results.push(hit_row),
                                }
                                // shortestPath: at most one row per
                                // (source, target). Stop the whole BFS
                                // for this seed row.
                                if mode == crate::plan::ShortestMode::First {
                                    break 'wave_edges;
                                }
                                // Semi-join build side: this seed's key is
                                // decided by its first surviving row.
                                if semi.is_some() {
                                    seed_done = true;
                                    break 'wave_edges;
                                }
                                // A pushed-down budget met inside the seed:
                                // emission within a seed is hop-major and
                                // deterministic, so what is out is a prefix
                                // of the uncapped stream. Stop here instead
                                // of enumerating the rest of the
                                // neighbourhood.
                                if cap_exit
                                    && cap.is_some_and(|c| out.len() + hop_results.len() >= c)
                                {
                                    cap_met = true;
                                    break 'wave_edges;
                                }
                            }
                        }
                    }
                }
                wave_start = wave_end;
                if let Some(mark) = wave_storage_mark {
                    crate::exec::memory::release_storage_since(mark);
                }
                if !wave_hydration || wave_start >= total_edges {
                    break;
                }
                if mode == crate::plan::ShortestMode::First && (matched_any || probe_len.is_some())
                {
                    break;
                }
                if let Some(c) = cap {
                    if out.len() + hop_results.len() >= c {
                        break;
                    }
                }
                if !sink_waves {
                    wave_size = wave_size.saturating_mul(2);
                }
            }
            if cap_met {
                crate::exec::graph_routes::record_cap_exit();
                break;
            }
            if seed_done {
                break;
            }
            // shortestPath: hit found this hop → don't extend the
            // frontier into hop+1.
            // allShortestPaths: hit found this hop → emit every
            // row of this length (already done above), then stop.
            if matched_any && shortest != crate::plan::ShortestMode::None {
                break;
            }
            // Endpoint BFS under a pushed LIMIT: globally-deduped emission
            // makes the budget exact, so stop expanding once this seed's
            // results satisfy it (the level already emitted may overshoot a
            // little; TopN truncates exactly).
            if endpoint_bfs {
                if let Some(c) = cap {
                    if out.len() + hop_results.len() >= c {
                        break;
                    }
                }
            }
            if prune_visits {
                // Seal the level: everything reached this hop is now at its
                // final (minimal) depth. Deferred to level end so `All` mode
                // admits every same-level arrival above.
                for step in &next_frontier {
                    visited.insert(step.tail);
                }
            }
            if let Some(length) = probe_len {
                // `allShortestPaths`: enumerate every trail of the length
                // the exact search found, and no longer ones.
                probing = false;
                mode = shortest;
                hop_keyed_prune = false;
                keyed = None;
                max_run = length;
                frontier = restart_frontier.clone().unwrap_or_default();
                hop = 0;
                continue;
            }
            if let Some(levels) = keyed.as_mut() {
                let exact = levels.seal();
                if existing_target_id
                    .is_some_and(|target| levels.unreachable(std::iter::once(&target)))
                {
                    // Every node this search can reach was reached, and not
                    // the target: there is no path.
                    break;
                }
                levels.next_level();
                if !exact {
                    // A dropped walk may have reached a state the kept one
                    // could not: search again keeping more walks per state,
                    // then every walk.
                    keyed = lower_bound::escalate(levels.cap(), starting);
                    hop_keyed_prune = keyed.is_some();
                    visited_at_hop.clear();
                    frontier = restart_frontier.clone().unwrap_or_default();
                    hop = 0;
                    continue;
                }
                for step in next_frontier.iter_mut() {
                    step.alt |= levels.flags(step.tail);
                }
            }
            frontier = next_frontier;
            if frontier.is_empty() {
                break;
            }
        }

        if matched_any {
            out.append(&mut hop_results);
        } else if optional {
            let padded =
                optional_null_row(row, rel_alias, target_alias, back_reference, path_binding);
            match sink.as_mut() {
                Some(sink) => sink.emit(padded)?,
                None => out.push(padded),
            }
        }
    }
    if let Some(tally_out) = tally_out {
        *tally_out = meter.tally(&out);
    }
    Ok(out)
}

/// Endpoint row values one hop shares between its rows (see
/// `execute_expand_projected_into`).
const SHARED_VIEW_VALUES_MAX: usize = 65_536;

/// What one entry of that map adds to the rows that hold its value.
const SHARED_VIEW_ENTRY_BYTES: usize = 2 * std::mem::size_of::<(NodeId, RuntimeValue)>();

/// Seeds of a variable-length expansion run level by level together.
const LEVEL_SEED_WINDOW: usize = SEED_PREFETCH_WINDOW;

/// Smallest seed window the adaptive halving goes down to.
const LEVEL_SEED_WINDOW_MIN: usize = 16;

/// Distinct frontier tails whose adjacency one level chunk reads.
const LEVEL_CHUNK_TAILS: usize = 4_096;

/// Edges one level chunk holds outside the operator's neighbour memo.
const LEVEL_CHUNK_EDGES: usize = 1_000_000;

/// Tails per batched adjacency read inside a level chunk.
const LEVEL_READ_BATCH: usize = 256;

/// Frontier steps (over the whole window) past which the next window is
/// halved.
const LEVEL_FRONTIER_SOFT_STEPS: usize = 1_000_000;

/// A relationship's stored identity, with its type as an index into the
/// operator's edge types (no String per traversed edge), and its ordinal
/// among parallel relationships of one (type, start, end), so a path may
/// use each of two parallel relationships once (3.6 fedge).
type LevelEdgeKey = (u16, NodeId, NodeId, u32);

/// One walk of a level-synchronous expansion: which seed it started from,
/// where it is, and what it carries. No row: rows are built only for
/// emitted results.
struct LevelStep {
    seed: u32,
    tail: NodeId,
    rels: Vec<LevelEdgeKey>,
    rel_values: Vec<RuntimeValue>,
    trail: Vec<RuntimeValue>,
}

impl LevelStep {
    fn estimated_bytes(&self) -> usize {
        std::mem::size_of::<Self>()
            .saturating_add(
                self.rels
                    .capacity()
                    .saturating_mul(std::mem::size_of::<LevelEdgeKey>()),
            )
            .saturating_add(crate::exec::memory::estimate_values_bytes(&self.rel_values))
            .saturating_add(crate::exec::memory::estimate_values_bytes(&self.trail))
    }
}

/// Per-seed state of a level-synchronous window.
struct LevelSeed {
    row: Row,
    /// `None`: the source is NULL (an OPTIONAL MATCH above padded it).
    starting: Option<NodeId>,
    bound_rels: Vec<EdgeIdentity>,
    existing_target_id: Option<NodeId>,
    bound_target_matches_labels: bool,
    results: Vec<Row>,
    matched_any: bool,
    frontier: usize,
    /// Semi-join mode: the seed has its surviving row.
    done: bool,
}

/// Whether [`execute_expand_level_window`] runs this expansion.
fn level_var_length_eligible(
    cap: Option<usize>,
    shortest: crate::plan::ShortestMode,
    endpoint_bfs: bool,
    max: u32,
    edge_types: &[String],
) -> bool {
    cap.is_none()
        && shortest == crate::plan::ShortestMode::None
        && !endpoint_bfs
        && max > 1
        && edge_types.len() <= usize::from(u16::MAX)
        && crate::exec::graph_routes::enabled(crate::exec::graph_routes::Switch::LevelVarLength)
}

/// Variable-length expansion, level by level over a window of seeds.
///
/// The per-seed loop of [`execute_expand`] reads every frontier tail's
/// adjacency one after the other and resolves each hop's endpoints once per
/// seed: S seeds of k hops cost about S·k dependent storage calls. Here a
/// window of seeds advances together: each level reads the distinct tails
/// of the whole window with [`read_level_neighbours`] (concurrent,
/// type-major) and resolves the level's distinct endpoints in a few batched
/// calls, so the cost is about k·S/window batched rounds.
///
/// Rows are identical to the per-seed loop, in the same order: each seed
/// keeps its own result buffer, filled hop by hop in frontier order
/// (the window's frontier is seed-major and is rebuilt in order), and the
/// buffers are appended seed by seed. Only uncapped, non-shortest,
/// non-endpoint-BFS expansions come here.
#[allow(clippy::too_many_arguments)]
async fn execute_expand_level_window(
    mut rows: Vec<Row>,
    source: &str,
    edge_types: &[String],
    direction: RelationshipDirection,
    rel_alias: Option<&str>,
    target_alias: &str,
    target_labels: &[String],
    min: u32,
    max: u32,
    optional: bool,
    back_reference: bool,
    path_binding: Option<&str>,
    unique_rels: &[String],
    snapshot: &Snapshot<'_>,
    edge_read_mode: EdgeReadMode,
    skip_target_materialize: bool,
    projection: Option<&BTreeSet<String>>,
    semi: Option<&SemiProbe<'_>>,
    tally_out: Option<&mut Option<crate::exec::memory::RowsTally>>,
) -> Result<Vec<Row>, ExecError> {
    // The label set every id-only endpoint stub of this hop carries,
    // built once and shared.
    let stub_labels: namidb_storage::LabelSet = Arc::new(target_labels.iter().cloned().collect());
    const NEIGHBOUR_MEMO_MAX_EDGES: usize = 1_000_000;
    let materialise_trail = path_binding.is_some();
    let type_index: HashMap<&str, u16> = edge_types
        .iter()
        .enumerate()
        .map(|(index, name)| (name.as_str(), index as u16))
        .collect();
    let edge_key = |edge: &EdgeView| -> LevelEdgeKey {
        (
            type_index
                .get(edge.edge_type.as_str())
                .copied()
                .unwrap_or(u16::MAX),
            edge.src,
            edge.dst,
            edge.ordinal,
        )
    };
    let target_cap = if skip_target_materialize {
        SUBWINDOW_MEMBERSHIP_TARGETS
    } else {
        SUBWINDOW_VIEW_TARGETS
    };
    // 3.7: without a path binding a level's endpoints are bound with the
    // kept properties only (results) or only traversed, so they are read
    // through the projected route; a path binds whole nodes.
    let level_projection =
        projection.filter(|_| !materialise_trail && !back_reference && !skip_target_materialize);
    let mut out: Vec<Row> = Vec::new();
    let mut meter = crate::exec::memory::GrowthMeter::new();
    let mut memo: HashMap<NodeId, Arc<Vec<EdgeView>>> = HashMap::new();
    let mut memo_edges = 0usize;
    let mut window = LEVEL_SEED_WINDOW;
    let mut start = 0usize;
    let mut probe = crate::exec::limits::DeadlineProbe::new();
    while start < rows.len() {
        crate::exec::limits::check_deadline()?;
        crate::exec::limits::check_row_cap(out.len())?;
        meter.observe(&out)?;
        let end = start.saturating_add(window).min(rows.len());
        crate::exec::graph_routes::record_varlen_level_window();

        // Seed states, in input order.
        let mut seeds: Vec<LevelSeed> = Vec::with_capacity(end - start);
        for row in rows[start..end].iter_mut() {
            let row = std::mem::take(row);
            let starting = match row.get(source) {
                Some(RuntimeValue::Node(n)) => Some(n.id),
                Some(RuntimeValue::Null) => None,
                _ => {
                    return Err(ExecError::Runtime(format!(
                        "Expand source `{}` is not a Node",
                        source
                    )))
                }
            };
            let bound_rels = bound_rel_keys(unique_rels.iter().map(|name| row.get(name)));
            let (existing_target_id, bound_target_matches_labels) = if back_reference {
                match row.get(target_alias) {
                    Some(RuntimeValue::Node(n)) => (
                        Some(n.id),
                        target_labels.iter().all(|label| n.labels.contains(label)),
                    ),
                    Some(RuntimeValue::Null) => (None, false),
                    other => {
                        return Err(ExecError::Runtime(format!(
                            "Expand back-reference target `{}` is not a Node (got {:?})",
                            target_alias, other
                        )))
                    }
                }
            } else {
                (None, true)
            };
            seeds.push(LevelSeed {
                row,
                starting,
                bound_rels,
                existing_target_id,
                bound_target_matches_labels,
                results: Vec::new(),
                matched_any: false,
                frontier: 0,
                done: false,
            });
        }
        start = end;

        let mut results_total = 0usize;
        let mut results_bytes = 0usize;
        let mut frontier: Vec<LevelStep> = Vec::new();
        for (index, seed) in seeds.iter_mut().enumerate() {
            let Some(starting) = seed.starting else {
                continue;
            };
            if min == 0 {
                // Hop 0, exactly as the per-seed loop: the source is its own
                // far end and must carry every target label.
                let mut zero_row = seed.row.clone();
                if !back_reference {
                    if let Some(RuntimeValue::Node(n)) = seed.row.get(source) {
                        zero_row.set(target_alias.to_string(), RuntimeValue::Node(n.clone()));
                    }
                }
                if let Some(name) = rel_alias {
                    zero_row.set(name, RuntimeValue::List(Vec::new()));
                }
                let source_has_target_labels = match seed.row.get(source) {
                    Some(RuntimeValue::Node(n)) => {
                        target_labels.iter().all(|l| n.labels.contains(l))
                    }
                    _ => target_labels.is_empty(),
                };
                let zero_keeps = seed.bound_target_matches_labels
                    && source_has_target_labels
                    && seed
                        .existing_target_id
                        .is_none_or(|existing| starting == existing);
                let zero_keeps = zero_keeps
                    && match semi {
                        Some(semi) => semi.passes(&zero_row)?,
                        None => true,
                    };
                if zero_keeps {
                    if meter.active() {
                        let bytes = crate::exec::memory::estimate_row_bytes(&zero_row);
                        results_bytes = results_bytes.saturating_add(bytes);
                        meter.add(bytes)?;
                    }
                    seed.results.push(zero_row);
                    seed.matched_any = true;
                    seed.done = semi.is_some();
                    results_total += 1;
                }
            }
            if seed.bound_target_matches_labels && !seed.done {
                let trail = if materialise_trail {
                    match seed.row.get(source) {
                        Some(RuntimeValue::Node(n)) => vec![RuntimeValue::Node(n.clone())],
                        _ => Vec::new(),
                    }
                } else {
                    Vec::new()
                };
                frontier.push(LevelStep {
                    seed: index as u32,
                    tail: starting,
                    rels: Vec::new(),
                    rel_values: Vec::new(),
                    trail,
                });
                seed.frontier = 1;
            }
        }

        let mut peak_frontier = frontier.len();
        let mut frontier_bytes = 0usize;
        for hop in 1..=max {
            if frontier.is_empty() {
                break;
            }
            crate::exec::limits::check_deadline()?;
            let widest_seed = seeds.iter().map(|seed| seed.frontier).max().unwrap_or(0);
            crate::exec::limits::check_row_cap(out.len() + results_total + widest_seed)?;
            if meter.active() {
                meter.release(frontier_bytes);
                frontier_bytes = frontier
                    .iter()
                    .map(LevelStep::estimated_bytes)
                    .fold(0usize, usize::saturating_add);
                meter.add(frontier_bytes)?;
                crate::exec::memory::check_transient(meter.bytes())?;
            }
            for seed in seeds.iter_mut() {
                seed.frontier = 0;
            }
            let mut next: Vec<LevelStep> = Vec::new();
            let mut chunk_start = 0usize;
            while chunk_start < frontier.len() {
                // One chunk: the next steps whose distinct tails fit the
                // chunk, with their adjacency read in batches.
                let mut local: HashMap<NodeId, Arc<Vec<EdgeView>>> = HashMap::new();
                let mut local_bytes = 0usize;
                let mut chunk_tails: std::collections::HashSet<NodeId> =
                    std::collections::HashSet::new();
                let mut chunk_edges = 0usize;
                let mut chunk_end = chunk_start;
                while chunk_end < frontier.len()
                    && chunk_tails.len() < LEVEL_CHUNK_TAILS
                    && chunk_edges < LEVEL_CHUNK_EDGES
                {
                    // Collect the next batch of unread tails.
                    let mut batch: Vec<NodeId> = Vec::new();
                    let mut batch_end = chunk_end;
                    while batch_end < frontier.len()
                        && batch.len() < LEVEL_READ_BATCH
                        && chunk_tails.len() < LEVEL_CHUNK_TAILS
                    {
                        let tail = frontier[batch_end].tail;
                        if chunk_tails.insert(tail) && !memo.contains_key(&tail) {
                            batch.push(tail);
                        }
                        batch_end += 1;
                    }
                    if !batch.is_empty() {
                        crate::exec::graph_routes::record_varlen_level_read();
                        let lists = read_level_neighbours(
                            snapshot,
                            edge_types,
                            direction,
                            &batch,
                            edge_read_mode,
                        )
                        .await?;
                        for (tail, list) in batch.into_iter().zip(lists) {
                            chunk_edges = chunk_edges.saturating_add(list.len());
                            let list = Arc::new(list);
                            if memo_edges.saturating_add(list.len()) <= NEIGHBOUR_MEMO_MAX_EDGES {
                                if meter.active() {
                                    meter.add(estimate_edges_bytes(&list))?;
                                }
                                memo_edges += list.len();
                                memo.insert(tail, list);
                            } else {
                                if meter.active() {
                                    let bytes = estimate_edges_bytes(&list);
                                    local_bytes = local_bytes.saturating_add(bytes);
                                    meter.add(bytes)?;
                                }
                                local.insert(tail, list);
                            }
                        }
                    }
                    chunk_end = batch_end;
                }
                let list_of = |tail: &NodeId| -> Arc<Vec<EdgeView>> {
                    memo.get(tail)
                        .or_else(|| local.get(tail))
                        .cloned()
                        .unwrap_or_default()
                };

                // Sub-chunks: consecutive steps whose distinct endpoints fit
                // one resolution call.
                let mut sub_start = chunk_start;
                while sub_start < chunk_end {
                    let mut endpoints: Vec<NodeId> = Vec::new();
                    let mut seen: std::collections::HashSet<NodeId> =
                        std::collections::HashSet::new();
                    let mut sub_end = sub_start;
                    while sub_end < chunk_end {
                        let step = &frontier[sub_end];
                        let list = list_of(&step.tail);
                        if !back_reference {
                            let fresh = list
                                .iter()
                                .map(|edge| partner_id(edge, direction, step.tail))
                                .filter(|id| !seen.contains(id))
                                .collect::<std::collections::HashSet<_>>();
                            if sub_end > sub_start && endpoints.len() + fresh.len() > target_cap {
                                break;
                            }
                            for edge in list.iter() {
                                probe.tick()?;
                                let id = partner_id(edge, direction, step.tail);
                                if seen.insert(id) {
                                    endpoints.push(id);
                                }
                            }
                        }
                        sub_end += 1;
                    }
                    let targets = if back_reference {
                        ExpandTargets::Cold(Default::default())
                    } else {
                        prepare_expand_targets(
                            snapshot,
                            target_labels,
                            &endpoints,
                            skip_target_materialize,
                            true,
                            true,
                            level_projection,
                        )
                        .await?
                    };
                    drop(endpoints);
                    drop(seen);

                    for step in &frontier[sub_start..sub_end] {
                        let seed_index = step.seed as usize;
                        if seeds[seed_index].done {
                            continue;
                        }
                        let list = list_of(&step.tail);
                        for edge in list.iter() {
                            probe.tick()?;
                            let seed = &seeds[seed_index];
                            if seed.done {
                                break;
                            }
                            if reuses_bound_rel(&seed.bound_rels, edge) {
                                continue;
                            }
                            let target_id = partner_id(edge, direction, step.tail);
                            let key = edge_key(edge);
                            if step.rels.contains(&key) {
                                continue;
                            }
                            // Far-end labels decide RESULTS, never traversal.
                            let mut target_is_result = true;
                            let mut point_view: Option<namidb_storage::NodeView> = None;
                            let target_view: Option<&namidb_storage::NodeView> = if back_reference {
                                None
                            } else if skip_target_materialize {
                                match &targets {
                                    ExpandTargets::Traversal(state) => {
                                        match state.get(&target_id) {
                                            Some((true, is_result)) => {
                                                target_is_result = *is_result
                                            }
                                            _ => continue,
                                        }
                                    }
                                    ExpandTargets::Membership(membership) => {
                                        // Existence-only answer (no labels to
                                        // prove): a member is a result.
                                        if !membership.get(&target_id).copied().unwrap_or(false) {
                                            continue;
                                        }
                                    }
                                    _ => continue,
                                }
                                None
                            } else {
                                let batched = match &targets {
                                    ExpandTargets::Views(views, _) => views.get(&target_id),
                                    _ => None,
                                };
                                match batched {
                                    Some(view) => {
                                        target_is_result =
                                            target_labels.iter().all(|l| view.labels.contains(l));
                                        Some(view)
                                    }
                                    // Absent from the batch (or no batch): the
                                    // authoritative point reader decides.
                                    None => match expand_point_read(snapshot, target_id).await? {
                                        Some(view) => {
                                            target_is_result = target_labels
                                                .iter()
                                                .all(|l| view.labels.contains(l));
                                            point_view = Some(view);
                                            point_view.as_ref()
                                        }
                                        None => continue,
                                    },
                                }
                            };
                            let seed = &seeds[seed_index];
                            let keeps = hop >= min.max(1)
                                && seed.bound_target_matches_labels
                                && target_is_result
                                && seed
                                    .existing_target_id
                                    .is_none_or(|existing| target_id == existing);
                            let extend = hop < max;
                            if !keeps && !extend {
                                continue;
                            }
                            let rel_value = (rel_alias.is_some() || materialise_trail)
                                .then(|| RuntimeValue::Rel(Box::new(RelValue::from(edge.clone()))));
                            let mut rel_values = step.rel_values.clone();
                            if rel_alias.is_some() {
                                if let Some(rel) = &rel_value {
                                    rel_values.push(rel.clone());
                                }
                            }
                            let stub = || NodeValue {
                                id: target_id,
                                labels: stub_labels.clone(),
                                properties: std::collections::BTreeMap::new(),
                            };
                            let mut trail = Vec::new();
                            if materialise_trail {
                                trail = step.trail.clone();
                                if let Some(rel) = rel_value {
                                    trail.push(rel);
                                }
                                let node = if let Some(view) = target_view {
                                    Some(NodeValue::from(view.clone()))
                                } else if back_reference {
                                    if Some(target_id) != seed.existing_target_id {
                                        expand_point_read(snapshot, target_id)
                                            .await?
                                            .map(NodeValue::from)
                                    } else {
                                        match seed.row.get(target_alias) {
                                            Some(RuntimeValue::Node(n)) => Some(n.as_ref().clone()),
                                            _ => None,
                                        }
                                    }
                                } else if skip_target_materialize {
                                    Some(stub())
                                } else {
                                    None
                                };
                                trail.push(match node {
                                    Some(node) => RuntimeValue::Node(Arc::new(node)),
                                    None => RuntimeValue::Null,
                                });
                            }
                            if keeps {
                                let seed = &seeds[seed_index];
                                let mut hit = seed.row.clone();
                                if let Some(view) = target_view {
                                    hit.set(
                                        target_alias.to_string(),
                                        projected_node_ref(view, projection),
                                    );
                                } else if skip_target_materialize && !back_reference {
                                    hit.set(
                                        target_alias.to_string(),
                                        RuntimeValue::Node(Arc::new(stub())),
                                    );
                                }
                                if let Some(name) = rel_alias {
                                    hit.set(
                                        name.to_string(),
                                        RuntimeValue::List(rel_values.clone()),
                                    );
                                }
                                if let Some(name) = path_binding {
                                    let path = if extend {
                                        trail.clone()
                                    } else {
                                        std::mem::take(&mut trail)
                                    };
                                    hit.set(name.to_string(), RuntimeValue::Path(path));
                                }
                                let passes = match semi {
                                    Some(semi) => semi.passes(&hit)?,
                                    None => true,
                                };
                                if passes {
                                    if meter.active() {
                                        let bytes = crate::exec::memory::estimate_row_bytes(&hit);
                                        results_bytes = results_bytes.saturating_add(bytes);
                                        meter.add(bytes)?;
                                    }
                                    let seed = &mut seeds[seed_index];
                                    seed.results.push(hit);
                                    seed.matched_any = true;
                                    // Semi-join build side: the seed's key is
                                    // decided; nothing more to walk for it.
                                    seed.done = semi.is_some();
                                    results_total += 1;
                                }
                                if results_total.is_multiple_of(4096) {
                                    crate::exec::limits::check_row_cap(out.len() + results_total)?;
                                }
                            }
                            if extend && !seeds[seed_index].done {
                                let mut rels = Vec::with_capacity(step.rels.len() + 1);
                                rels.extend_from_slice(&step.rels);
                                rels.push(key);
                                next.push(LevelStep {
                                    seed: step.seed,
                                    tail: target_id,
                                    rels,
                                    rel_values,
                                    trail,
                                });
                                seeds[seed_index].frontier += 1;
                                if next.len().is_multiple_of(4096) {
                                    let widest =
                                        seeds.iter().map(|seed| seed.frontier).max().unwrap_or(0);
                                    crate::exec::limits::check_row_cap(
                                        out.len() + results_total + widest,
                                    )?;
                                }
                            }
                            drop(point_view);
                        }
                    }
                    sub_start = sub_end;
                }
                if local_bytes > 0 {
                    meter.release(local_bytes);
                }
                drop(local);
                chunk_start = chunk_end;
            }
            frontier = next;
            peak_frontier = peak_frontier.max(frontier.len());
        }
        drop(frontier);
        meter.release(frontier_bytes);
        meter.release(results_bytes);

        // 3.7: the kept rows were estimated one by one as they were built
        // (`results_bytes`); the meter adopts that count instead of walking
        // them again. Padded rows are estimated as they are added.
        let mut kept_bytes = results_bytes;
        for seed in seeds {
            if seed.matched_any {
                out.extend(seed.results);
            } else if optional {
                let padded = optional_null_row(
                    seed.row,
                    rel_alias,
                    target_alias,
                    back_reference,
                    path_binding,
                );
                if meter.active() {
                    kept_bytes =
                        kept_bytes.saturating_add(crate::exec::memory::estimate_row_bytes(&padded));
                }
                out.push(padded);
            }
        }
        meter.adopt(&out, kept_bytes);
        // Adaptive window: a window whose frontier ran wide hands a smaller
        // one to the next seeds.
        if peak_frontier > LEVEL_FRONTIER_SOFT_STEPS {
            window = (window / 2).max(LEVEL_SEED_WINDOW_MIN);
        }
    }
    meter.observe(&out)?;
    if let Some(tally_out) = tally_out {
        *tally_out = meter.tally(&out);
    }
    Ok(out)
}

/// Bind a hydrated node keeping only the properties in `keep` (all of them
/// with `None`), counting what the projection left out.
pub(crate) fn projected_node(
    view: namidb_storage::NodeView,
    keep: Option<&BTreeSet<String>>,
) -> RuntimeValue {
    if let Some(keep) = keep {
        record_projection(&view, keep);
    }
    RuntimeValue::Node(Arc::new(NodeValue::from_owned_projected(view, keep)))
}

/// [`projected_node`] for a borrowed view (only the kept values are cloned).
fn projected_node_ref(
    view: &namidb_storage::NodeView,
    keep: Option<&BTreeSet<String>>,
) -> RuntimeValue {
    if let Some(keep) = keep {
        record_projection(view, keep);
    }
    RuntimeValue::Node(Arc::new(NodeValue::from_view_projected(view, keep)))
}

fn record_projection(view: &namidb_storage::NodeView, keep: &BTreeSet<String>) {
    let dropped = view
        .properties
        .keys()
        .filter(|key| !keep.contains(*key))
        .count();
    crate::exec::graph_routes::record_projected_binding(dropped);
}

/// [`scan_node_for_id`] for one expansion endpoint, counted as a hydration.
async fn expand_point_read(
    snapshot: &Snapshot<'_>,
    id: NodeId,
) -> Result<Option<namidb_storage::NodeView>, ExecError> {
    crate::exec::graph_routes::record_expand_hydration(1);
    scan_node_for_id(snapshot, id).await
}

/// The row an OPTIONAL Expand emits for a seed with no match: the
/// relationship, the target (unless it was already bound) and the path
/// binding all become NULL.
fn optional_null_row(
    mut row: Row,
    rel_alias: Option<&str>,
    target_alias: &str,
    back_reference: bool,
    path_binding: Option<&str>,
) -> Row {
    if let Some(name) = rel_alias {
        row.set(name, RuntimeValue::Null);
    }
    if !back_reference {
        row.set(target_alias, RuntimeValue::Null);
    }
    if let Some(name) = path_binding {
        row.set(name, RuntimeValue::Null);
    }
    row
}

/// Flip a pattern direction for the reverse side of a bidirectional BFS.
fn flip_direction(direction: RelationshipDirection) -> RelationshipDirection {
    match direction {
        RelationshipDirection::Right => RelationshipDirection::Left,
        RelationshipDirection::Left => RelationshipDirection::Right,
        RelationshipDirection::Both => RelationshipDirection::Both,
    }
}

/// Approximate bytes one reached node costs the bidirectional search: its
/// visited entry and its parent entry with the edge that reached it.
const BIDIRECTIONAL_ENTRY_BYTES: usize = 160;

/// Meet-in-the-middle BFS for one `(src, dst)` pair in `First` mode.
/// Expands, each round, the side whose next level reads fewer adjacency
/// entries (the reverse side flips the pattern direction), records first-arrival parents per side, and keeps
/// expanding until the classical stopping criterion (`df + db >= best
/// total`) proves the best meet is exactly shortest. A shortest walk is
/// necessarily simple, so relationship-uniqueness holds by construction.
/// Returns the `(trail, rel_values)` hit, or `None` when unreachable
/// within `max` hops.
#[allow(clippy::too_many_arguments)]
async fn bidirectional_first_path(
    snapshot: &Snapshot<'_>,
    edge_types: &[String],
    direction: RelationshipDirection,
    src: NodeId,
    dst: NodeId,
    max: u32,
    edge_read_mode: EdgeReadMode,
    materialise_trail: bool,
    src_value: Option<RuntimeValue>,
    dst_value: Option<NodeValue>,
) -> Result<Option<(Vec<RuntimeValue>, Vec<RuntimeValue>)>, ExecError> {
    use std::collections::{HashMap, HashSet};

    // A path only runs through nodes that exist: an edge whose far end was
    // deleted (a dangling edge left by older data or the embedded
    // `tombstone_node` API) is not a step. Proving every frontier node
    // would cost one existence read per reached node; instead the search
    // proves the interior of the path it returns (a handful of ids, read
    // in one batch — and read anyway when the trail is materialised). A
    // dead interior node is excluded and the search re-run, so the answer
    // is the shortest path over live nodes; each re-run excludes at least
    // one more node, and the common case runs once.
    let mut dead: HashSet<NodeId> = HashSet::new();
    let (nodes, edges, mut hydrated) = loop {
        let Some((nodes, edges)) = bidirectional_search(
            snapshot,
            edge_types,
            direction,
            src,
            dst,
            max,
            edge_read_mode,
            &dead,
        )
        .await?
        else {
            return Ok(None);
        };
        // A shortest walk is simple: the interior never holds src or dst.
        let interior: Vec<NodeId> = nodes[1..nodes.len() - 1].to_vec();
        let mut hydrated: HashMap<NodeId, namidb_storage::NodeView> = HashMap::new();
        let mut newly_dead = Vec::new();
        if materialise_trail {
            // One batched read through the shared node tier rather than
            // one uncached point read per node. 3.6.1: the bound target is
            // read whole with it, as the unidirectional search reads every
            // node it reaches: the row's value of a target bound by an
            // earlier MATCH carries only the properties that statement
            // reads elsewhere (projection pushdown keeps the source whole
            // for `nodes(p)`, not the target), so `nodes(p)` ended on a node
            // without its properties.
            let mut wanted = interior.clone();
            wanted.push(dst);
            let views = snapshot.batch_lookup_nodes("", &wanted).await?;
            for (id, view) in wanted.iter().zip(views) {
                match view {
                    Some(view) => {
                        hydrated.insert(*id, view);
                    }
                    // A bound target that reads as absent keeps its row
                    // value; only the interior proves liveness here.
                    None if *id == dst => {}
                    None => newly_dead.push(*id),
                }
            }
        } else if !interior.is_empty() {
            match prepare_expand_targets(snapshot, &[], &interior, true, false, false, None).await?
            {
                ExpandTargets::Membership(live) => {
                    newly_dead.extend(
                        interior
                            .iter()
                            .copied()
                            .filter(|id| !live.get(id).copied().unwrap_or(false)),
                    );
                }
                _ => {
                    return Err(ExecError::Runtime(
                        "shortest path existence proof returned materialised views".into(),
                    ))
                }
            }
        }
        if newly_dead.is_empty() {
            break (nodes, edges, hydrated);
        }
        dead.extend(newly_dead);
    };

    let rel_values: Vec<RuntimeValue> = edges
        .into_iter()
        .map(|edge| RuntimeValue::Rel(Box::new(RelValue::from(edge))))
        .collect();
    let trail = if materialise_trail {
        let mut trail = Vec::with_capacity(nodes.len() * 2 - 1);
        for (index, node) in nodes.iter().enumerate() {
            if index > 0 {
                trail.push(rel_values[index - 1].clone());
            }
            let value = if *node == src {
                src_value.clone()
            } else if *node == dst {
                match hydrated.remove(node) {
                    Some(view) => Some(RuntimeValue::Node(Arc::new(NodeValue::from(view)))),
                    None => dst_value.clone().map(|nv| RuntimeValue::Node(Arc::new(nv))),
                }
            } else {
                hydrated
                    .remove(node)
                    .map(|view| RuntimeValue::Node(Arc::new(NodeValue::from(view))))
            };
            trail.push(value.unwrap_or(RuntimeValue::Null));
        }
        trail
    } else {
        Vec::new()
    };
    Ok(Some((trail, rel_values)))
}

/// One meet-in-the-middle search for [`bidirectional_first_path`], never
/// stepping onto a node in `dead`. Returns the path's nodes (src first) and
/// edges, or `None` when `dst` is unreachable within `max` hops.
#[allow(clippy::too_many_arguments)]
async fn bidirectional_search(
    snapshot: &Snapshot<'_>,
    edge_types: &[String],
    direction: RelationshipDirection,
    src: NodeId,
    dst: NodeId,
    max: u32,
    edge_read_mode: EdgeReadMode,
    dead: &std::collections::HashSet<NodeId>,
) -> Result<Option<(Vec<NodeId>, Vec<EdgeView>)>, ExecError> {
    use std::collections::HashMap;
    struct Side {
        depth: u32,
        frontier: Vec<NodeId>,
        visited: HashMap<NodeId, u32>,
        parents: HashMap<NodeId, (NodeId, EdgeView)>,
        /// Partner reads per expanded node on this side's last level: the
        /// estimate of what expanding the next level costs.
        edges_per_node: f64,
    }
    impl Side {
        fn new(start: NodeId) -> Self {
            Side {
                depth: 0,
                frontier: vec![start],
                visited: HashMap::from([(start, 0)]),
                parents: HashMap::new(),
                edges_per_node: 1.0,
            }
        }
        /// Estimated adjacency entries the next level reads.
        fn next_cost(&self) -> f64 {
            self.frontier.len() as f64 * self.edges_per_node.max(1.0)
        }
    }
    #[allow(clippy::too_many_arguments)]
    async fn expand_level(
        side: &mut Side,
        other: &Side,
        snapshot: &Snapshot<'_>,
        edge_types: &[String],
        dir: RelationshipDirection,
        edge_read_mode: EdgeReadMode,
        best: &mut Option<(u32, NodeId)>,
        dead: &std::collections::HashSet<NodeId>,
    ) -> Result<(), ExecError> {
        let new_depth = side.depth + 1;
        let mut next = Vec::new();
        let mut edges_read = 0usize;
        // The level's adjacency is read concurrently but handed back in
        // frontier order (and type order per node), so the parents
        // recorded — and the path returned — are exactly those of a
        // one-at-a-time expansion.
        let frontier = std::mem::take(&mut side.frontier);
        let lists =
            read_level_neighbours(snapshot, edge_types, dir, &frontier, edge_read_mode).await?;
        for (node, neighbours) in frontier.iter().copied().zip(lists) {
            edges_read += neighbours.len();
            for edge in neighbours {
                let partner = partner_id(&edge, dir, node);
                if side.visited.contains_key(&partner) || dead.contains(&partner) {
                    continue;
                }
                side.visited.insert(partner, new_depth);
                side.parents.insert(partner, (node, edge));
                if let Some(&other_depth) = other.visited.get(&partner) {
                    let total = new_depth + other_depth;
                    if best.is_none_or(|(current, _)| total < current) {
                        *best = Some((total, partner));
                    }
                }
                next.push(partner);
            }
        }
        side.edges_per_node = edges_read as f64 / frontier.len().max(1) as f64;
        side.frontier = next;
        side.depth = new_depth;
        Ok(())
    }

    let mut fwd = Side::new(src);
    let mut bwd = Side::new(dst);
    let flipped = flip_direction(direction);
    let mut best: Option<(u32, NodeId)> = None;
    loop {
        // An open upper bound can walk a whole component: keep the search
        // under the query's deadline and working-memory budget.
        crate::exec::limits::check_deadline()?;
        crate::exec::memory::check_transient(
            (fwd.parents.len() + bwd.parents.len())
                .saturating_mul(BIDIRECTIONAL_ENTRY_BYTES)
                .saturating_add((fwd.frontier.len() + bwd.frontier.len()).saturating_mul(16)),
        )?;
        let reach = fwd.depth.saturating_add(bwd.depth);
        if let Some((total, _)) = best {
            if reach >= total {
                break;
            }
        }
        if reach >= max || fwd.frontier.is_empty() || bwd.frontier.is_empty() {
            break;
        }
        // Expand the side whose next level reads fewer partner entries:
        // node count alone hides that one frontier node may be a hub with
        // thousands of edges while the other side's dozen nodes have a few.
        if fwd.next_cost() <= bwd.next_cost() {
            expand_level(
                &mut fwd,
                &bwd,
                snapshot,
                edge_types,
                direction,
                edge_read_mode,
                &mut best,
                dead,
            )
            .await?;
        } else {
            expand_level(
                &mut bwd,
                &fwd,
                snapshot,
                edge_types,
                flipped,
                edge_read_mode,
                &mut best,
                dead,
            )
            .await?;
        }
    }
    let Some((total, meet)) = best else {
        return Ok(None);
    };
    if total > max || total == 0 {
        return Ok(None);
    }

    // Reconstruct src -> dst: walk parents from the meet outward on both
    // sides. The reverse side's edges were traversed against the pattern
    // direction, but carry their STORED orientation, so the rel values are
    // correct as-is.
    let mut nodes: Vec<NodeId> = vec![meet];
    let mut edges: Vec<EdgeView> = Vec::new();
    let mut cursor = meet;
    while cursor != src {
        let (parent, edge) = fwd
            .parents
            .get(&cursor)
            .expect("forward parent chain")
            .clone();
        edges.push(edge);
        nodes.push(parent);
        cursor = parent;
    }
    nodes.reverse();
    edges.reverse();
    let mut cursor = meet;
    while cursor != dst {
        let (parent, edge) = bwd
            .parents
            .get(&cursor)
            .expect("backward parent chain")
            .clone();
        edges.push(edge);
        nodes.push(parent);
        cursor = parent;
    }
    debug_assert_eq!(edges.len() as u32, total);
    Ok(Some((nodes, edges)))
}

/// Seed-grouped shortestPath/allShortestPaths execution: one pruned
/// multi-target BFS per run of consecutive seed rows sharing a source node,
/// serving every bound target of the run. Row order (and therefore output
/// order) is preserved — hits are emitted per seed row in input order.
///
/// Semantics mirror the per-seed loop in [`execute_expand`]: `First` emits
/// one row per (src, dst) at dst's first-reached level; `All` emits every
/// arrival at dst's first-reached level; trail (`p`) and rel-list bindings
/// are materialised per hit, with the trail carrying the ACTUAL node
/// reached at each hop.
#[allow(clippy::too_many_arguments)]
async fn execute_expand_shortest_grouped(
    rows: Vec<Row>,
    source: &str,
    edge_types: &[String],
    direction: RelationshipDirection,
    rel_alias: Option<&str>,
    target_alias: &str,
    target_labels: &[String],
    min: u32,
    max: u32,
    optional: bool,
    shortest: crate::plan::ShortestMode,
    path_binding: Option<&str>,
    snapshot: &Snapshot<'_>,
    edge_read_mode: EdgeReadMode,
) -> Result<Vec<Row>, ExecError> {
    namidb_core::profile_scope!("walker::execute_expand_shortest_grouped");
    use std::collections::{HashMap, HashSet};
    let materialise_trail = path_binding.is_some();
    // One emitted path per hit: its trail and its relationship list.
    type PathHit = (Vec<RuntimeValue>, Vec<RuntimeValue>);
    // A hit found by the BFS: the nodes it passes after the source and its
    // relationships. The trail's node values are looked up only for the
    // paths that are returned: looking up every node the search reaches
    // (one storage read each, in sequence) made a search with two or more
    // targets take seconds per level.
    type PendingHit = (Vec<NodeId>, Vec<RuntimeValue>);
    let mut node_cache: HashMap<NodeId, RuntimeValue> = HashMap::new();
    let mut out: Vec<Row> = Vec::new();
    let mut meter = crate::exec::memory::GrowthMeter::new();
    let mut i = 0usize;
    while i < rows.len() {
        crate::exec::limits::check_deadline()?;
        crate::exec::limits::check_row_cap(out.len())?;
        meter.observe(&out)?;
        let starting = match rows[i].get(source) {
            Some(RuntimeValue::Node(n)) => n.id,
            Some(RuntimeValue::Null) => {
                if optional {
                    out.push(optional_null_row(
                        rows[i].clone(),
                        rel_alias,
                        target_alias,
                        true,
                        path_binding,
                    ));
                }
                i += 1;
                continue;
            }
            _ => {
                return Err(ExecError::Runtime(format!(
                    "Expand source `{}` is not a Node",
                    source
                )))
            }
        };
        let mut j = i + 1;
        while j < rows.len() {
            match rows[j].get(source) {
                Some(RuntimeValue::Node(n)) if n.id == starting => j += 1,
                _ => break,
            }
        }
        let run = &rows[i..j];

        // Per-row bound target, mirroring the ungrouped back-reference
        // handling (NULL target = no match; label mismatch = no match).
        let mut row_targets: Vec<Option<NodeId>> = Vec::with_capacity(run.len());
        let mut remaining: HashSet<NodeId> = HashSet::new();
        for row in run {
            match row.get(target_alias) {
                Some(RuntimeValue::Node(n)) => {
                    if target_labels.iter().all(|l| n.labels.contains(l)) {
                        remaining.insert(n.id);
                        row_targets.push(Some(n.id));
                    } else {
                        row_targets.push(None);
                    }
                }
                Some(RuntimeValue::Null) => row_targets.push(None),
                other => {
                    return Err(ExecError::Runtime(format!(
                        "Expand back-reference target `{}` is not a Node (got {:?})",
                        target_alias, other
                    )))
                }
            }
        }

        // Hits per target: (trail, rel_values) per emitted path.
        let mut hits: HashMap<NodeId, Vec<PathHit>> = HashMap::new();
        let mut pending: HashMap<NodeId, Vec<PendingHit>> = HashMap::new();
        let initial_trail = if materialise_trail {
            match run[0].get(source) {
                Some(RuntimeValue::Node(n)) => vec![RuntimeValue::Node(n.clone())],
                _ => Vec::new(),
            }
        } else {
            Vec::new()
        };
        // Zero hop: the source is its own (label-checked, since `remaining`
        // only holds label-ok targets) endpoint. Its shortest length is 0,
        // so it takes no longer hit.
        if min == 0 && remaining.remove(&starting) {
            hits.entry(starting)
                .or_default()
                .push((initial_trail.clone(), Vec::new()));
        }

        // NDB-09 final follow-up: ONE bound pair in `First` mode takes the
        // bidirectional meet-in-the-middle BFS — O(deg^(d/2)) frontier per
        // side instead of O(deg^d) — with exactness guaranteed by the
        // classical stopping criterion (expand until df + db >= best meet).
        // Multi-target groups, `All` mode, `min >= 2`, and self-pairs keep
        // the unidirectional visited BFS below.
        if shortest == crate::plan::ShortestMode::First
            && min <= 1
            && max > 1
            && remaining.len() == 1
        {
            let target = *remaining.iter().next().expect("len checked");
            if target != starting {
                namidb_storage::route_telemetry::record_shortest_bidirectional();
                let src_value = run[0].get(source).cloned();
                let dst_value = run.iter().find_map(|row| match row.get(target_alias) {
                    Some(RuntimeValue::Node(n)) if n.id == target => Some(n.as_ref().clone()),
                    _ => None,
                });
                if let Some(hit) = bidirectional_first_path(
                    snapshot,
                    edge_types,
                    direction,
                    starting,
                    target,
                    max,
                    edge_read_mode,
                    materialise_trail,
                    src_value,
                    dst_value,
                )
                .await?
                {
                    hits.insert(target, vec![hit]);
                }
                // Found or not, the pair is answered: the unidirectional
                // loop below exits immediately on an empty `remaining`.
                remaining.clear();
            }
        }

        struct PathState {
            tail: NodeId,
            /// The nodes after the source.
            nodes: Vec<NodeId>,
            rels: Vec<EdgeIdentity>,
            /// The relationship values, when the trail or the relationship
            /// list is bound.
            rel_values: Vec<RuntimeValue>,
            /// See [`Step::alt`].
            alt: bool,
        }
        let bfs_prune = min <= 1;
        // 3.7: an exact search for a lower bound of 2 or more (see
        // `lower_bound`): `keyed_cap` walks per (node, hop) state, `None`
        // for every walk. `allShortestPaths` first finds each target's
        // shortest length with the `First` search (`probing`), then
        // enumerates every trail of that length.
        let exact_lower = min >= 2 && max > 1 && lower_bound::enabled();
        let all_lower = exact_lower && shortest == crate::plan::ShortestMode::All;
        let mut probing = all_lower;
        let mut keyed_cap: Option<u32> = exact_lower.then_some(lower_bound::FIRST_CAP);
        let mut lengths: HashMap<NodeId, u32> = HashMap::new();
        let bind_rels = rel_alias.is_some();
        let keep_rel_values = bind_rels || materialise_trail;
        // A path only runs through nodes that exist: an edge whose far end
        // was deleted (a dangling edge left by older data or the embedded
        // `tombstone_node` API) is not a step. As in the bidirectional
        // search, the interior of the returned paths is proved (in one
        // batch, read anyway when the trail is materialised); a dead
        // interior node is excluded and the run's search repeated, so every
        // answer is a shortest path over live nodes. Each repeat excludes at
        // least one more node, and the common case runs once.
        let mut dead: HashSet<NodeId> = HashSet::new();
        let run_targets = remaining.clone();
        loop {
            remaining.clone_from(&run_targets);
            pending.clear();
            let mode = if probing {
                crate::plan::ShortestMode::First
            } else {
                shortest
            };
            let hop_keyed_prune = if exact_lower {
                mode == crate::plan::ShortestMode::First && keyed_cap.is_some()
            } else {
                shortest == crate::plan::ShortestMode::First && min >= 2
            };
            let mut keyed = match keyed_cap {
                Some(cap) if exact_lower && hop_keyed_prune => {
                    Some(lower_bound::KeyedLevels::new(cap, starting))
                }
                _ => None,
            };
            let max_run = if all_lower && !probing {
                remaining.retain(|target| lengths.contains_key(target));
                lengths.values().copied().max().unwrap_or(0)
            } else {
                max
            };
            let mut restart = false;
            let mut visited: HashSet<NodeId> = if bfs_prune {
                HashSet::from([starting])
            } else {
                HashSet::new()
            };
            let mut visited_at_hop: HashSet<(NodeId, u32)> = HashSet::new();
            let mut frontier: Vec<PathState> = vec![PathState {
                tail: starting,
                nodes: Vec::new(),
                rels: Vec::new(),
                rel_values: Vec::new(),
                alt: false,
            }];
            // `All` for one pair: a node-level meet-in-the-middle search and
            // an enumeration of the shortest-path graph, emitting the same
            // paths in the same order without one state per partial path.
            if shortest == crate::plan::ShortestMode::All
                && bfs_prune
                && remaining.len() == 1
                && !remaining.contains(&starting)
                && all_shortest::enabled()
            {
                let target = *remaining.iter().next().expect("len checked");
                let found = all_shortest::all_shortest_paths(
                    snapshot,
                    edge_types,
                    direction,
                    starting,
                    target,
                    max,
                    edge_read_mode,
                    &dead,
                    keep_rel_values,
                    out.len(),
                )
                .await?;
                if !found.is_empty() {
                    pending.insert(target, found);
                }
                remaining.clear();
                frontier.clear();
            }
            for hop in 1..=max_run {
                if remaining.is_empty() || frontier.is_empty() {
                    break;
                }
                crate::exec::limits::check_deadline()?;
                crate::exec::limits::check_row_cap(out.len() + frontier.len())?;
                if meter.active() {
                    let frontier_bytes = frontier
                        .iter()
                        .map(|state| {
                            crate::exec::memory::estimate_values_bytes(&state.rel_values)
                                .saturating_add(state.nodes.len() * std::mem::size_of::<NodeId>())
                        })
                        .fold(0usize, usize::saturating_add);
                    crate::exec::memory::check_transient(
                        meter.bytes().saturating_add(frontier_bytes),
                    )?;
                }
                let mut guard_tick: u32 = 0;
                let mut next_frontier: Vec<PathState> = Vec::new();
                let mut level_seen: HashSet<NodeId> = HashSet::new();
                let mut level_hit: HashSet<NodeId> = HashSet::new();
                // The last level of a bounded search only has to find the
                // remaining targets among the frontier's partners. With fewer
                // targets than frontier nodes, read the targets' adjacency (the
                // pattern reversed) and match it against the frontier: the same
                // arrivals, taken in the order the frontier's own reads would
                // have produced them (frontier position, then relationship type,
                // then the frontier node's outgoing half before its incoming
                // one, then stored order), so the same paths are returned. A
                // target the forward step would skip is left out the same way:
                // a visited one (the source itself, which stays among the
                // targets of its own row when the lower bound is 1) and one
                // proven dead. Any other remaining target was never reached,
                // so no relationship of its own can already be on a path.
                if bfs_prune && hop == max && hop > 1 && remaining.len() < frontier.len() {
                    let flipped = flip_direction(direction);
                    let mut targets: Vec<NodeId> = remaining
                        .iter()
                        .copied()
                        .filter(|target| !visited.contains(target) && !dead.contains(target))
                        .collect();
                    targets.sort_unstable();
                    let mut by_tail: HashMap<NodeId, Vec<usize>> = HashMap::new();
                    for (index, state) in frontier.iter().enumerate() {
                        by_tail.entry(state.tail).or_default().push(index);
                    }
                    type Arrival = ((usize, usize, bool, usize), NodeId, EdgeView);
                    let mut arrivals: Vec<Arrival> = Vec::new();
                    for (type_index, edge_type) in edge_types.iter().enumerate() {
                        let lists = read_level_neighbours(
                            snapshot,
                            std::slice::from_ref(edge_type),
                            flipped,
                            &targets,
                            edge_read_mode,
                        )
                        .await?;
                        for (target, list) in targets.iter().copied().zip(lists) {
                            for (position, edge) in list.into_iter().enumerate() {
                                let tail = partner_id(&edge, flipped, target);
                                let Some(indices) = by_tail.get(&tail) else {
                                    continue;
                                };
                                let incoming_half = edge.src != tail;
                                for &index in indices {
                                    arrivals.push((
                                        (index, type_index, incoming_half, position),
                                        target,
                                        edge.clone(),
                                    ));
                                }
                            }
                        }
                    }
                    arrivals.sort_by_key(|(rank, _, _)| *rank);
                    for ((index, ..), target, edge) in arrivals {
                        if !remaining.contains(&target) {
                            continue;
                        }
                        let state = &frontier[index];
                        let mut new_nodes = state.nodes.clone();
                        new_nodes.push(target);
                        let mut new_rel_values = state.rel_values.clone();
                        if keep_rel_values {
                            new_rel_values.push(RuntimeValue::Rel(Box::new(RelValue::from(edge))));
                        }
                        pending
                            .entry(target)
                            .or_default()
                            .push((new_nodes, new_rel_values));
                        if shortest == crate::plan::ShortestMode::First {
                            remaining.remove(&target);
                        } else {
                            level_hit.insert(target);
                        }
                    }
                    for target in level_hit {
                        remaining.remove(&target);
                    }
                    break;
                }
                let mut step_neighbours: Vec<(PathState, Vec<EdgeView>)> =
                    Vec::with_capacity(frontier.len());
                {
                    // Read the level's adjacency with several reads in flight;
                    // `buffered` keeps frontier order, so emission order is
                    // unchanged.
                    let tails: Vec<NodeId> = frontier.iter().map(|state| state.tail).collect();
                    let lists = read_level_neighbours(
                        snapshot,
                        edge_types,
                        direction,
                        &tails,
                        edge_read_mode,
                    )
                    .await?;
                    step_neighbours.extend(frontier.drain(..).zip(lists));
                }
                for (state, neighbours) in step_neighbours {
                    for edge in neighbours {
                        guard_tick = guard_tick.wrapping_add(1);
                        if guard_tick.is_multiple_of(4096) {
                            crate::exec::limits::check_deadline()?;
                            crate::exec::limits::check_row_cap(out.len() + next_frontier.len())?;
                        }
                        let target_id = partner_id(&edge, direction, state.tail);
                        if dead.contains(&target_id) {
                            continue;
                        }
                        // Trail semantics first, then the frontier dedups (same
                        // ordering rationale as the per-seed loop).
                        let edge_key = if max > 1 {
                            Some((edge.edge_type.clone(), edge.src, edge.dst, edge.ordinal))
                        } else {
                            None
                        };
                        if let Some(k) = &edge_key {
                            if state.rels.contains(k) {
                                if let Some(keyed) = keyed.as_mut() {
                                    keyed.blocked(state.alt, state.tail, target_id, k);
                                }
                                continue;
                            }
                        }
                        if bfs_prune {
                            if visited.contains(&target_id) {
                                continue;
                            }
                            if shortest == crate::plan::ShortestMode::First
                                && !level_seen.insert(target_id)
                            {
                                continue;
                            }
                        }
                        if hop_keyed_prune {
                            let kept = match (keyed.as_mut(), &edge_key) {
                                (Some(keyed), Some(k)) => keyed.arrive(target_id, k),
                                _ => visited_at_hop.insert((target_id, hop)),
                            };
                            if !kept {
                                continue;
                            }
                        }
                        let mut new_nodes = state.nodes.clone();
                        new_nodes.push(target_id);
                        let mut new_rel_values = state.rel_values.clone();
                        if keep_rel_values {
                            new_rel_values.push(RuntimeValue::Rel(Box::new(RelValue::from(edge))));
                        }
                        let mut new_rels = state.rels.clone();
                        if let Some(k) = edge_key {
                            new_rels.push(k);
                        }
                        if hop >= min.max(1) && remaining.contains(&target_id) {
                            pending
                                .entry(target_id)
                                .or_default()
                                .push((new_nodes.clone(), new_rel_values.clone()));
                            level_hit.insert(target_id);
                            if mode == crate::plan::ShortestMode::First {
                                // One path per (src, dst); later arrivals (even
                                // same-level) are surplus.
                                remaining.remove(&target_id);
                            }
                        }
                        next_frontier.push(PathState {
                            tail: target_id,
                            nodes: new_nodes,
                            rels: new_rels,
                            rel_values: new_rel_values,
                            alt: state.alt,
                        });
                    }
                }
                if mode == crate::plan::ShortestMode::All {
                    // Seal this level's finds: every arrival at the target's
                    // first-reached level was emitted; longer paths are not
                    // shortest.
                    for t in level_hit {
                        remaining.remove(&t);
                    }
                }
                if bfs_prune {
                    for state in &next_frontier {
                        visited.insert(state.tail);
                    }
                }
                if let Some(levels) = keyed.as_mut() {
                    // A dropped walk may have reached a state the kept one
                    // could not: search again keeping more walks per state,
                    // then every walk (below).
                    let exact = levels.seal();
                    if levels.unreachable(remaining.iter()) {
                        // Every node this search can reach was reached, and
                        // none of the targets left: they have no path.
                        break;
                    }
                    levels.next_level();
                    if !exact && !remaining.is_empty() {
                        restart = true;
                        break;
                    }
                    for state in next_frontier.iter_mut() {
                        state.alt |= levels.flags(state.tail);
                    }
                }
                frontier = next_frontier;
            }
            if restart {
                keyed_cap =
                    lower_bound::escalate(keyed_cap.unwrap_or(lower_bound::FIRST_CAP), starting)
                        .map(|levels| levels.cap());
                continue;
            }

            // The nodes of every returned path of the run are read in one batch
            // through the shared node tier, as the bidirectional search reads
            // its path: one point read per node, in sequence, cost a source
            // with a few dozen targets most of a second. Without a trail only
            // the interior's existence is read.
            let mut seen: HashSet<NodeId> = HashSet::new();
            let interior: Vec<NodeId> = pending
                .values()
                .flat_map(|found| {
                    found.iter().flat_map(|(nodes, _)| {
                        nodes[..nodes.len().saturating_sub(1)].iter().copied()
                    })
                })
                .filter(|id| seen.insert(*id))
                .collect();
            let mut newly_dead: Vec<NodeId> = Vec::new();
            if materialise_trail {
                let wanted: Vec<NodeId> = pending
                    .values()
                    .flat_map(|found| found.iter().flat_map(|(nodes, _)| nodes.last().copied()))
                    .chain(interior.iter().copied())
                    .filter(|id| !node_cache.contains_key(id))
                    .collect::<std::collections::BTreeSet<NodeId>>()
                    .into_iter()
                    .collect();
                let views = snapshot.batch_lookup_nodes("", &wanted).await?;
                for (id, view) in wanted.into_iter().zip(views) {
                    let value = match view {
                        Some(view) => RuntimeValue::Node(Arc::new(NodeValue::from(view))),
                        None => RuntimeValue::Null,
                    };
                    node_cache.insert(id, value);
                }
                newly_dead.extend(
                    interior
                        .iter()
                        .copied()
                        .filter(|id| matches!(node_cache.get(id), Some(RuntimeValue::Null))),
                );
            } else if !interior.is_empty() {
                match prepare_expand_targets(snapshot, &[], &interior, true, false, false, None)
                    .await?
                {
                    ExpandTargets::Membership(live) => newly_dead.extend(
                        interior
                            .iter()
                            .copied()
                            .filter(|id| !live.get(id).copied().unwrap_or(false)),
                    ),
                    _ => {
                        return Err(ExecError::Runtime(
                            "shortest path existence proof returned materialised views".into(),
                        ))
                    }
                }
            }
            if !newly_dead.is_empty() {
                dead.extend(newly_dead);
                // Lengths found through a dead node no longer hold.
                probing = all_lower;
                keyed_cap = exact_lower.then_some(lower_bound::FIRST_CAP);
                continue;
            }
            if probing {
                // `allShortestPaths`: every target's shortest length is
                // known; enumerate the trails of exactly that length.
                lengths = pending
                    .iter()
                    .filter_map(|(target, found)| {
                        found
                            .first()
                            .map(|(nodes, _)| (*target, nodes.len() as u32))
                    })
                    .collect();
                pending.clear();
                probing = false;
                if lengths.is_empty() {
                    break;
                }
                continue;
            }
            break;
        }

        // Build the returned paths: the ACTUAL node reached at each hop (a
        // pre-bound endpoint value is only correct at the endpoint).
        for (target, found) in pending {
            let list = hits.entry(target).or_default();
            for (nodes, rel_values) in found {
                let mut trail = Vec::new();
                if materialise_trail {
                    trail.reserve(1 + 2 * nodes.len());
                    trail.extend(initial_trail.iter().cloned());
                    for (node, rel) in nodes.iter().zip(&rel_values) {
                        trail.push(rel.clone());
                        let value = match node_cache.get(node) {
                            Some(v) => v.clone(),
                            None => {
                                let v = match scan_node_for_id(snapshot, *node).await? {
                                    Some(v) => RuntimeValue::Node(Arc::new(NodeValue::from(v))),
                                    None => RuntimeValue::Null,
                                };
                                node_cache.insert(*node, v.clone());
                                v
                            }
                        };
                        trail.push(value);
                    }
                }
                let rels = if bind_rels { rel_values } else { Vec::new() };
                list.push((trail, rels));
            }
        }

        // Emit per seed row in input order.
        for (row, target) in run.iter().zip(row_targets) {
            let row_hits = target.and_then(|t| hits.get(&t));
            match row_hits {
                Some(list) if !list.is_empty() => {
                    for (trail, rel_values) in list {
                        let mut hit = row.clone();
                        if let Some(name) = rel_alias {
                            hit.set(name.to_string(), RuntimeValue::List(rel_values.clone()));
                        }
                        if let Some(name) = path_binding {
                            hit.set(name.to_string(), RuntimeValue::Path(trail.clone()));
                        }
                        out.push(hit);
                    }
                }
                _ if optional => {
                    out.push(optional_null_row(
                        row.clone(),
                        rel_alias,
                        target_alias,
                        true,
                        path_binding,
                    ));
                }
                _ => {}
            }
        }
        i = j;
    }
    Ok(out)
}

#[derive(Clone)]
struct Step {
    tail: NodeId,
    row: Row,
    /// Path materialisation trail for RFC-023 `shortestPath`. Empty
    /// when the Expand doesn't need to materialise a path (the
    /// common case). The trail alternates Node, Rel, Node, Rel, ...
    /// — for shortestPath we only fill it when `path_binding` is
    /// `Some(_)`.
    trail: Vec<RuntimeValue>,
    /// Relationships already traversed on THIS path, as stored edge
    /// identities `(edge_type, src, dst)`. Enforces Cypher relationship
    /// uniqueness (trail semantics): a variable-length path may not reuse a
    /// relationship, so `-[:R*2..2]-` cannot walk one edge out and back. Only
    /// populated for multi-hop expansions (`max > 1`); left empty on the
    /// single-hop hot path, where reuse is impossible.
    rels: Vec<EdgeIdentity>,
    /// The path's relationship values in traversal order. openCypher binds a
    /// variable-length alias (`[r:KNOWS*1..2]`) to the LIST of traversed
    /// relationships, never to one hop. Populated only when the pattern
    /// declares an alias.
    rel_values: Vec<RuntimeValue>,
    /// A state on this walk's way had arrivals the `(node, hop)`-keyed
    /// frontier dropped (see [`lower_bound`]).
    alt: bool,
}

/// Flat (no-index) top-k vector search over `label`'s `property` embeddings
/// (RFC-030). Scans every node of `label` (or all labels when `None`), scoring
/// each against `query`, and emits the `k` best as rows binding `alias` to the
/// node and `score_alias` to the metric value. This is the universal fallback
/// for [`LogicalPlan::VectorSearch`]; the `vector-index` feature adds an
/// index-backed path (Step 8) that calls this only when no descriptor matches.
///
/// The scan projects only the embedding column, so a large label costs one
/// decoded column per node rather than the whole property map. Candidates with
/// `CALL algo.<name>() [YIELD …]` — run a built-in graph procedure over the
/// full snapshot and emit one row per result record (RFC-008 PR1).
///
/// The kernels in `namidb_graph::algo` operate on an in-memory `Graph`; this
/// builds that graph from the snapshot — every node via `scan_label` (so
/// isolated nodes keep their own component / get a score) and every edge via
/// `scan_edge_type` (which carries properties, for edge weights) — runs the
/// kernel, then projects the canonical output columns to the YIELD bindings
/// (or the canonical names when `YIELD` was omitted).
/// What the plan around a `CALL` lets the procedure skip (3.6): how many of
/// its best-first rows the statement reads at most, and how much of its
/// `node` column.
#[derive(Debug, Clone, Copy)]
struct ProcedureHints<'a> {
    limit_hint: Option<&'a crate::plan::logical::ProcedureLimitHint>,
    node_projection: &'a ProcNodeProjection,
}

impl ProcedureHints<'_> {
    /// `skip + limit` of the hint, resolved against `params`; `None` when
    /// there is no hint or it bounds nothing.
    fn row_bound(&self, params: &Params) -> Result<Option<usize>, ExecError> {
        let Some(hint) = self.limit_hint else {
            return Ok(None);
        };
        let skip = resolve_row_count(&hint.skip, params, "SKIP")?;
        let limit = resolve_row_count(&hint.limit, params, "LIMIT")?;
        if limit == u64::MAX {
            return Ok(None);
        }
        Ok(usize::try_from(skip.saturating_add(limit)).ok())
    }
}

#[allow(clippy::too_many_arguments)]
async fn flat_call_procedure(
    namespace: Option<&str>,
    name: &str,
    args: &[Expression],
    yield_items: &[(String, String)],
    hints: &ProcedureHints<'_>,
    snapshot: &Snapshot<'_>,
    params: &Params,
) -> Result<Vec<Row>, ExecError> {
    // The `search` namespace holds text-retrieval procedures, which scan a
    // label's text property rather than the edge graph. Dispatch them before
    // the (potentially expensive) algo-graph build below.
    if namespace == Some("search") {
        return flat_search_procedure(name, args, yield_items, hints, snapshot, params).await;
    }
    // The relationship-index seek the optimizer emits (never user-written).
    if namespace == Some(crate::optimize::rel_index_seek::PROC_NAMESPACE)
        && name == crate::optimize::rel_index_seek::PROC_NAME
    {
        return super::rel_index::rel_index_endpoints(args, yield_items, snapshot, params).await;
    }
    // Neo4j-compatible `CALL db.index.vector.queryNodes(indexName, k, queryVector)`.
    if namespace == Some("db.index.vector") {
        return db_index_vector_procedure(name, args, yield_items, hints, snapshot, params).await;
    }
    // Neo4j-compatible schema introspection. These serve every surface
    // (HTTP, Bolt, embedded Python, CLI, MCP) from the same manifest-cheap
    // observed_* snapshot methods the Bolt pre-parse shim uses, so a GUI
    // that draws the schema no longer needs the graph model out of band.
    if matches!(namespace, Some("db") | Some("db.schema")) {
        return db_schema_procedure(namespace, name, args, yield_items, snapshot).await;
    }
    if !matches!(namespace, Some("algo") | None) {
        return Err(proc_unsupported(format!(
            "unknown procedure namespace `{}` \
             (supported: `algo`, `db`, `db.schema`, `db.index.vector`, `search`)",
            namespace.unwrap_or("")
        )));
    }

    // 3.6 ftxt: node similarity reads its own projection (source and
    // neighbour labels instead of an induced label filter).
    if matches!(
        name,
        "nodeSimilarity" | "node_similarity" | "nodesimilarity"
    ) {
        return node_similarity::node_similarity_procedure(args, yield_items, snapshot, params)
            .await;
    }

    // Shared projection options ({labels, edge_types, direction}) restrict the
    // graph build. Each arm parses its own options BEFORE building the graph,
    // so a typo or an unknown procedure fails without a full-store scan.
    let projection = algo_projection(args, params)?;

    // Canonical output: column names + one RuntimeValue per column per row.
    let (cols, raw): (Vec<&'static str>, Vec<Vec<RuntimeValue>>) = match name {
        "wcc" => {
            require_projection_only("wcc", args, params)?;
            let graph = snapshot_to_algo_graph(snapshot, &projection).await?;
            // Poll the query deadline mid-computation so a runaway CALL on a
            // huge graph is interruptible, not just at the operator boundary.
            let comps = namidb_graph::algo::weakly_connected_components_cancellable(
                &graph,
                &namidb_storage::cancel::deadline_exceeded,
            )
            .map_err(|_| ExecError::Timeout)?;
            let mut entries: Vec<(NodeId, usize)> = comps.assignment.into_iter().collect();
            // Deterministic order: by component id, then by node id.
            entries.sort_by(|a, b| a.1.cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
            let raw = entries
                .into_iter()
                .map(|(id, c)| vec![node_runtime(id), RuntimeValue::Integer(c as i64)])
                .collect();
            (vec!["node_id", "component"], raw)
        }
        "pagerank" => {
            let opts = pagerank_options(args, params)?;
            let graph = snapshot_to_algo_graph(snapshot, &projection).await?;
            let pr = namidb_graph::algo::pagerank_cancellable(
                &graph,
                &opts,
                &namidb_storage::cancel::deadline_exceeded,
            )
            .map_err(|_| ExecError::Timeout)?;
            let mut entries: Vec<(NodeId, f64)> = pr.scores.into_iter().collect();
            // Descending by score, then by node id for stability.
            entries.sort_by(|a, b| {
                b.1.partial_cmp(&a.1)
                    .unwrap_or(Ordering::Equal)
                    .then_with(|| a.0.cmp(&b.0))
            });
            let raw = entries
                .into_iter()
                .map(|(id, s)| vec![node_runtime(id), RuntimeValue::Float(s)])
                .collect();
            (vec!["node_id", "score"], raw)
        }
        "degree" => {
            require_projection_only("degree", args, params)?;
            let graph = snapshot_to_algo_graph(snapshot, &projection).await?;
            let deg = namidb_graph::algo::degrees_cancellable(
                &graph,
                &namidb_storage::cancel::deadline_exceeded,
            )
            .map_err(|_| ExecError::Timeout)?;
            let mut ids: Vec<NodeId> = graph.nodes().to_vec();
            // Deterministic: by total degree desc, then node id.
            ids.sort_by(|a, b| deg.total(b).cmp(&deg.total(a)).then_with(|| a.cmp(b)));
            let raw = ids
                .into_iter()
                .map(|id| {
                    vec![
                        node_runtime(id),
                        RuntimeValue::Integer(deg.in_degree.get(&id).copied().unwrap_or(0) as i64),
                        RuntimeValue::Integer(deg.out_degree.get(&id).copied().unwrap_or(0) as i64),
                        RuntimeValue::Integer(deg.total(&id) as i64),
                    ]
                })
                .collect();
            (vec!["node_id", "in_degree", "out_degree", "degree"], raw)
        }
        "scc" => {
            require_projection_only("scc", args, params)?;
            let graph = snapshot_to_algo_graph(snapshot, &projection).await?;
            let comps = namidb_graph::algo::strongly_connected_components_cancellable(
                &graph,
                &namidb_storage::cancel::deadline_exceeded,
            )
            .map_err(|_| ExecError::Timeout)?;
            let mut entries: Vec<(NodeId, usize)> = comps.assignment.into_iter().collect();
            entries.sort_by(|a, b| a.1.cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
            let raw = entries
                .into_iter()
                .map(|(id, c)| vec![node_runtime(id), RuntimeValue::Integer(c as i64)])
                .collect();
            (vec!["node_id", "component"], raw)
        }
        "triangle_count" => {
            require_projection_only("triangle_count", args, params)?;
            let graph = snapshot_to_algo_graph(snapshot, &projection).await?;
            let tri = namidb_graph::algo::triangle_count_cancellable(
                &graph,
                &namidb_storage::cancel::deadline_exceeded,
            )
            .map_err(|_| ExecError::Timeout)?;
            let mut ids: Vec<NodeId> = graph.nodes().to_vec();
            // Deterministic: by triangle count desc, then node id.
            ids.sort_by(|a, b| {
                let ta = tri.per_node.get(a).copied().unwrap_or(0);
                let tb = tri.per_node.get(b).copied().unwrap_or(0);
                tb.cmp(&ta).then_with(|| a.cmp(b))
            });
            let raw = ids
                .into_iter()
                .map(|id| {
                    vec![
                        node_runtime(id),
                        RuntimeValue::Integer(tri.per_node.get(&id).copied().unwrap_or(0) as i64),
                        RuntimeValue::Float(tri.coefficient.get(&id).copied().unwrap_or(0.0)),
                    ]
                })
                .collect();
            (vec!["node_id", "triangles", "coefficient"], raw)
        }
        "label_propagation" => {
            let max_iters = label_propagation_options(args, params)?;
            let graph = snapshot_to_algo_graph(snapshot, &projection).await?;
            let comm = namidb_graph::algo::label_propagation_cancellable(
                &graph,
                max_iters,
                &namidb_storage::cancel::deadline_exceeded,
            )
            .map_err(|_| ExecError::Timeout)?;
            let mut entries: Vec<(NodeId, usize)> = comm.assignment.into_iter().collect();
            entries.sort_by(|a, b| a.1.cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
            let raw = entries
                .into_iter()
                .map(|(id, c)| vec![node_runtime(id), RuntimeValue::Integer(c as i64)])
                .collect();
            (vec!["node_id", "community"], raw)
        }
        "shortest_path" => {
            let (source, target, weighted) = shortest_path_options(args, params)?;
            let cols = vec!["node_id", "distance", "hops", "path"];
            // With a target: one row (or none when unreachable) carrying the
            // node sequence. It returns nodes only; for relationships use
            // `MATCH p = shortestPath(...)` instead.
            if let Some(target) = target {
                // The natural direction searches the snapshot adjacency
                // without building the projected graph. Reverse/undirected
                // need in-edge probes, and an in-edge probe scans every
                // unflushed edge of the type, once per settled node, so those
                // build the graph once instead.
                let found = if projection.direction == AlgoDirection::Natural {
                    snapshot_shortest_path(snapshot, &projection, source, target, weighted).await?
                } else {
                    let graph = snapshot_to_algo_graph(snapshot, &projection).await?;
                    if weighted && graph.has_negative_weight() {
                        return Err(proc_unsupported(NEGATIVE_WEIGHT_ERROR));
                    }
                    namidb_graph::algo::shortest_path_to_cancellable(
                        &graph,
                        source,
                        target,
                        weighted,
                        &namidb_storage::cancel::deadline_exceeded,
                    )
                    .map_err(|_| ExecError::Timeout)?
                };
                let mut raw = Vec::new();
                if let Some((dist, path)) = found {
                    let hops = path.len() as i64 - 1;
                    // The path is short and usually read for properties, so
                    // hydrate its nodes (node_id stays an id-only node).
                    let mut nodes = Vec::with_capacity(path.len());
                    for id in path {
                        nodes.push(match scan_node_for_id(snapshot, id).await? {
                            Some(view) => RuntimeValue::Node(Arc::new(NodeValue::from(view))),
                            None => node_runtime(id),
                        });
                    }
                    raw.push(vec![
                        node_runtime(target),
                        RuntimeValue::Float(dist),
                        RuntimeValue::Integer(hops),
                        RuntimeValue::List(nodes),
                    ]);
                }
                return project_proc_rows("algo.shortest_path", &cols, raw, yield_items);
            }
            let graph = snapshot_to_algo_graph(snapshot, &projection).await?;
            // Dijkstra is unsound with negative weights; reject the query rather
            // than silently skipping those edges and returning wrong distances
            // (matches Neo4j GDS, which validates non-negative weights).
            if weighted && graph.has_negative_weight() {
                return Err(proc_unsupported(NEGATIVE_WEIGHT_ERROR));
            }
            let sp = namidb_graph::algo::shortest_paths_cancellable(
                &graph,
                source,
                weighted,
                &namidb_storage::cancel::deadline_exceeded,
            )
            .map_err(|_| ExecError::Timeout)?;
            let mut entries: Vec<(NodeId, f64)> = sp.distance.into_iter().collect();
            // Ascending by distance, then node id.
            entries.sort_by(|a, b| {
                a.1.partial_cmp(&b.1)
                    .unwrap_or(Ordering::Equal)
                    .then_with(|| a.0.cmp(&b.0))
            });
            let raw = entries
                .into_iter()
                .map(|(id, dist)| {
                    vec![
                        node_runtime(id),
                        RuntimeValue::Float(dist),
                        RuntimeValue::Integer(sp.hops.get(&id).copied().unwrap_or(0) as i64),
                        // Paths are only built for a single `target`.
                        RuntimeValue::Null,
                    ]
                })
                .collect();
            (cols, raw)
        }
        "fastRP" | "fast_rp" | "fastrp" => {
            let opts = fastrp_options(args, params)?;
            let graph = snapshot_to_algo_graph(snapshot, &projection).await?;
            let result = namidb_graph::algo::fast_rp_cancellable(
                &graph,
                &opts,
                &namidb_storage::cancel::deadline_exceeded,
            )
            .map_err(|_| ExecError::Timeout)?;
            // Deterministic order by node id; the embedding is a FloatVector
            // ready to ingest straight into a vector index.
            let mut entries: Vec<(NodeId, Vec<f32>)> = result.embeddings.into_iter().collect();
            entries.sort_by_key(|e| e.0);
            let raw = entries
                .into_iter()
                .map(|(id, emb)| vec![node_runtime(id), RuntimeValue::Vector(emb)])
                .collect();
            (vec!["node_id", "embedding"], raw)
        }
        "louvain" => {
            let opts = louvain_options(args, params)?;
            let graph = snapshot_to_algo_graph(snapshot, &projection).await?;
            let res = namidb_graph::algo::louvain_cancellable(
                &graph,
                &opts,
                &namidb_storage::cancel::deadline_exceeded,
            )
            .map_err(|_| ExecError::Timeout)?;
            let mut entries: Vec<(NodeId, usize)> = res.assignment.into_iter().collect();
            entries.sort_by(|a, b| a.1.cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
            let raw = entries
                .into_iter()
                .map(|(id, c)| vec![node_runtime(id), RuntimeValue::Integer(c as i64)])
                .collect();
            (vec!["node_id", "community"], raw)
        }
        "betweenness" => {
            require_projection_only("betweenness", args, params)?;
            let graph = snapshot_to_algo_graph(snapshot, &projection).await?;
            let res = namidb_graph::algo::betweenness_cancellable(
                &graph,
                &namidb_storage::cancel::deadline_exceeded,
            )
            .map_err(|_| ExecError::Timeout)?;
            // Raw Brandes counts each s→t dependency once per direction, so an
            // undirected projection doubles every score; halve back to the
            // conventional undirected centrality.
            let scale = if projection.direction == AlgoDirection::Undirected {
                0.5
            } else {
                1.0
            };
            let mut entries: Vec<(NodeId, f64)> = res
                .scores
                .into_iter()
                .map(|(id, s)| (id, s * scale))
                .collect();
            // Descending by score, then by node id for stability.
            entries.sort_by(|a, b| {
                b.1.partial_cmp(&a.1)
                    .unwrap_or(Ordering::Equal)
                    .then_with(|| a.0.cmp(&b.0))
            });
            let raw = entries
                .into_iter()
                .map(|(id, s)| vec![node_runtime(id), RuntimeValue::Float(s)])
                .collect();
            (vec!["node_id", "score"], raw)
        }
        other => {
            return Err(proc_unsupported(format!(
                "unknown procedure `algo.{other}` (supported: algo.wcc, algo.scc, \
                 algo.pagerank, algo.degree, algo.triangle_count, \
                 algo.label_propagation, algo.louvain, algo.betweenness, \
                 algo.shortest_path, algo.fastRP, algo.nodeSimilarity)"
            )));
        }
    };

    project_proc_rows(&format!("algo.{name}"), &cols, raw, yield_items)
}

/// Deterministic virtual node id for one schema entity, so
/// `db.schema.visualization()` emits stable ids across calls and releases
/// without touching storage. Plain FNV-1a folded into 128 bits.
fn virtual_schema_node_id(label: &str) -> NodeId {
    let mut lo: u64 = 0xcbf2_9ce4_8422_2325;
    let mut hi: u64 = 0x8422_2325_cbf2_9ce4;
    for b in label.bytes() {
        lo = (lo ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3);
        hi = (hi ^ u64::from(b).rotate_left(17)).wrapping_mul(0x0000_0100_0000_01b3);
    }
    NodeId::from_uuid(uuid::Uuid::from_u64_pair(hi, lo))
}

/// `CALL db.*` / `CALL db.schema.*` — Neo4j-style schema introspection.
/// All manifest-cheap (label dict, schema, SST scopes; one sampled edge per
/// type for endpoint inference); no data scans.
async fn db_schema_procedure(
    namespace: Option<&str>,
    name: &str,
    args: &[Expression],
    yield_items: &[(String, String)],
    snapshot: &Snapshot<'_>,
) -> Result<Vec<Row>, ExecError> {
    let qualified = format!("{}.{name}", namespace.unwrap_or(""));
    if !args.is_empty() {
        return Err(proc_unsupported(format!(
            "procedure `{qualified}` takes no arguments"
        )));
    }
    let (cols, raw): (Vec<&'static str>, Vec<Vec<RuntimeValue>>) = match (namespace, name) {
        // 3.6 fddl (B4): names with live elements (or a schema object), not
        // every name ever interned.
        (Some("db"), "labels") => (
            vec!["label"],
            snapshot
                .listed_label_names()
                .into_iter()
                .map(|l| vec![RuntimeValue::String(l)])
                .collect(),
        ),
        (Some("db"), "relationshipTypes") => (
            vec!["relationshipType"],
            snapshot
                .listed_edge_type_names()
                .into_iter()
                .map(|t| vec![RuntimeValue::String(t)])
                .collect(),
        ),
        (Some("db"), "propertyKeys") => (
            vec!["propertyKey"],
            snapshot
                .observed_property_keys()
                .await
                .map_err(ExecError::from)?
                .into_iter()
                .map(|k| vec![RuntimeValue::String(k)])
                .collect(),
        ),
        (Some("db.schema"), "visualization") => {
            let schema = &snapshot.manifest().manifest.schema;
            let nodes: Vec<RuntimeValue> = snapshot
                .listed_labels()
                .into_iter()
                .map(|listed| {
                    let label = listed.name.clone();
                    let mut properties = std::collections::BTreeMap::new();
                    properties.insert("name".to_string(), RuntimeValue::String(label.clone()));
                    if listed.is_empty() {
                        // Kept for its constraint/index; no live node.
                        properties.insert("empty".to_string(), RuntimeValue::Bool(true));
                    }
                    let indexes: Vec<RuntimeValue> = schema
                        .labels
                        .get(&label)
                        .map(|def| {
                            def.properties
                                .iter()
                                .filter(|p| p.indexed)
                                .map(|p| RuntimeValue::String(p.name.clone()))
                                .collect()
                        })
                        .unwrap_or_default();
                    let constraints: Vec<RuntimeValue> = schema
                        .constraints()
                        .iter()
                        .filter(|c| c.label == label)
                        .map(|c| RuntimeValue::String(c.name.clone()))
                        .collect();
                    properties.insert("indexes".to_string(), RuntimeValue::List(indexes));
                    properties.insert("constraints".to_string(), RuntimeValue::List(constraints));
                    RuntimeValue::Node(Arc::new(NodeValue {
                        id: virtual_schema_node_id(&label),
                        labels: BTreeSet::from([label]).into(),
                        properties,
                    }))
                })
                .collect();
            let endpoints = snapshot
                .observed_edge_endpoints()
                .await
                .map_err(ExecError::from)?;
            let listed_types: BTreeSet<String> =
                snapshot.listed_edge_type_names().into_iter().collect();
            let relationships: Vec<RuntimeValue> = endpoints
                .into_iter()
                .filter(|e| listed_types.contains(&e.edge_type))
                .filter_map(|e| {
                    // A rel needs both endpoint labels; a type whose sample
                    // could not be resolved is omitted rather than pointed
                    // at a fabricated label.
                    let src = e.src_label?;
                    let dst = e.dst_label?;
                    Some(RuntimeValue::Rel(Box::new(RelValue {
                        edge_type: e.edge_type,
                        src: virtual_schema_node_id(&src),
                        dst: virtual_schema_node_id(&dst),
                        properties: std::collections::BTreeMap::new(),
                        ordinal: 0,
                    })))
                })
                .collect();
            (
                vec!["nodes", "relationships"],
                vec![vec![
                    RuntimeValue::List(nodes),
                    RuntimeValue::List(relationships),
                ]],
            )
        }
        _ => {
            return Err(proc_unsupported(format!(
                "unknown procedure `{qualified}` (available: db.labels, \
                 db.relationshipTypes, db.propertyKeys, db.schema.visualization)"
            )));
        }
    };
    project_proc_rows(&qualified, &cols, raw, yield_items)
}

/// Project a procedure's canonical columns (`cols`) and per-row values (`raw`)
/// onto the caller's YIELD bindings — or the canonical names when YIELD is
/// omitted. Shared by every `CALL` procedure. `qualified` is the full procedure
/// name (e.g. `algo.wcc`, `search.bm25`) for error messages.
fn project_proc_rows(
    qualified: &str,
    cols: &[&str],
    raw: Vec<Vec<RuntimeValue>>,
    yield_items: &[(String, String)],
) -> Result<Vec<Row>, ExecError> {
    let projection: Vec<(usize, String)> = if yield_items.is_empty() {
        cols.iter()
            .enumerate()
            .map(|(i, c)| (i, c.to_string()))
            .collect()
    } else {
        let mut out = Vec::with_capacity(yield_items.len());
        for (src, bind) in yield_items {
            match cols.iter().position(|c| *c == src.as_str()) {
                Some(i) => out.push((i, bind.clone())),
                None => {
                    return Err(proc_unsupported(format!(
                        "procedure `{qualified}` has no output column `{src}` \
                         (available: {})",
                        cols.join(", ")
                    )));
                }
            }
        }
        out
    };

    let mut rows = Vec::with_capacity(raw.len());
    for record in raw {
        let mut row = Row::new();
        for (i, bind) in &projection {
            row = row.with(bind.clone(), record[*i].clone());
        }
        rows.push(row);
    }
    Ok(rows)
}

fn proc_unsupported(msg: impl Into<String>) -> ExecError {
    ExecError::Eval(EvalError::unsupported(msg, SourceSpan::point(0)))
}

/// `CALL search.<name>(...)` — text-retrieval procedures over a label's text
/// property. Currently `search.bm25`.
async fn flat_search_procedure(
    name: &str,
    args: &[Expression],
    yield_items: &[(String, String)],
    hints: &ProcedureHints<'_>,
    snapshot: &Snapshot<'_>,
    params: &Params,
) -> Result<Vec<Row>, ExecError> {
    match name {
        "bm25" => bm25_search(args, yield_items, hints, snapshot, params).await,
        "vector" => vector_search_procedure(args, yield_items, hints, snapshot, params).await,
        "hybrid" => hybrid_search_procedure(args, yield_items, hints, snapshot, params).await,
        other => Err(proc_unsupported(format!(
            "unknown procedure `search.{other}` \
             (supported: search.bm25, search.vector, search.hybrid)"
        ))),
    }
}

/// Full BM25 with real IDF (hybrid search Layer C). Scans `label`'s text
/// property/properties, builds corpus statistics (document count, average
/// length, per-query-term document frequency) in one pass, then scores every
/// candidate document with [`text_scoring::bm25_term_score`] and an IDF derived
/// from the corpus. Yields `node` (the matched node) + `score`, ordered by
/// score descending. Unlike the per-row `bm25()` scalar, this weights rare
/// terms above common ones. The query string supports quoted phrases
/// (`'"graph database"'` — the words must be adjacent) and trailing-`*`
/// prefixes (`'data*'`), interpreted identically by the index path and the
/// flat scan.
///
/// `CALL search.bm25({label: 'Note', text_properties: ['body','title'],
/// query: $q, k: 10, filter: {vigente: true}})`
async fn bm25_search(
    args: &[Expression],
    yield_items: &[(String, String)],
    hints: &ProcedureHints<'_>,
    snapshot: &Snapshot<'_>,
    params: &Params,
) -> Result<Vec<Row>, ExecError> {
    let mut options = bm25_search_args(args, params)?;
    // A LIMIT over this call's best-first rows (optionally ordered by its own
    // score, descending) reads only its first `skip + limit` rows, and the
    // exact top `n` is the first `n` rows of the full ranking: rank no
    // further. The TopN above still cuts and sorts.
    if let Some(bound) = hints.row_bound(params)? {
        if options.k.is_none_or(|k| bound < k) {
            options.k = Some(bound);
            namidb_storage::search_query_telemetry::record_limit_hint_applied();
        }
    }
    let filter = proc_opt_filter(options.filter.as_ref())?;
    let native_prefilter = proc_vector_prefilter(options.filter.as_ref());
    let filter_properties = options
        .filter
        .as_ref()
        .and_then(|filter| match filter {
            RuntimeValue::Map(properties) => Some(properties.keys().cloned().collect::<Vec<_>>()),
            _ => None,
        })
        .unwrap_or_default();
    let ranked = match (filter.as_ref(), options.k) {
        (None, k) => {
            bm25_ranked(snapshot, &options.label, &options.props, &options.query, k).await?
        }
        (Some(filter), Some(k)) => {
            // The indexed path widens before applying the residual predicate,
            // so a selective filter cannot starve a pre-truncated sparse top-k.
            // Once FT4 native groups are available this same helper gives them
            // first refusal and retains this exact path for unsupported terms.
            bm25_ranked_filtered(
                snapshot,
                &options.label,
                &options.props,
                &options.query,
                k,
                (filter, params, &filter_properties),
                &native_prefilter.groups,
            )
            .await?
        }
        (Some(filter), None) => {
            // An unbounded filtered result has no finite widening target:
            // the full-text index serves it when it can prove the survivors
            // exactly, else the exact two-pass scorer does. Corpus
            // statistics stay unfiltered on every route.
            let mut props = options.props.clone();
            props.sort();
            props.dedup();
            let parsed = crate::exec::text_scoring::parse_query_with(
                text_analyzer_for(snapshot, &options.label, &props),
                &options.query,
            );
            bm25_ranked_filtered_unbounded(
                snapshot,
                &options.label,
                &props,
                &parsed,
                (filter, params, &filter_properties),
                &native_prefilter.groups,
            )
            .await?
        }
    };

    // Bind each ranked id as far as the statement reads its node (the whole
    // node when it may read anything). A deleted document resolves to None
    // and is dropped.
    let ids: Vec<NodeId> = ranked.iter().map(|(id, _)| *id).collect();
    let projection = effective_node_projection(hints.node_projection);
    let nodes = hydrate_ranked(snapshot, &options.label, &ids, &projection).await?;
    let mut raw = Vec::with_capacity(ranked.len());
    for ((_, score), node) in ranked.iter().zip(nodes) {
        if let Some(node) = node {
            raw.push(vec![
                RuntimeValue::Node(Arc::new(node)),
                RuntimeValue::Float(*score),
            ]);
        }
    }
    project_proc_rows("search.bm25", &["node", "score"], raw, yield_items)
}

/// Every filter survivor of an unbounded `search.bm25` ranking, best first
/// (score descending, `NodeId` ascending), or the result-limit error when
/// they exceed the materialised-result cap.
///
/// 3.5.4 always answered this with the two-pass scan of the label. When an
/// ONLINE full-text index serves `(label, props)` the index now answers it,
/// each route exact on its own:
///
/// 1. native filter groups: the index applies the String/Bool equality/IN
///    groups inside its postings (an eligibility superset) and the whole
///    filter is re-checked on the survivors;
/// 2. a selective filter: the few admitted nodes are scored directly with
///    the index's corpus statistics ([`bm25_selective_filtered`]);
/// 3. the unfiltered ranking intersected with the filter's membership set;
/// 4. the unfiltered ranking with the filter evaluated on the hits, bound
///    with only the filter's properties ([`hydrate_ranked`]).
///
/// The unfiltered ranking (routes 3 and 4) and the group-filtered one may
/// exceed the cap while the filter's survivors do not: the exact scan
/// decides those, as it did before. So does an index that refers to a node
/// that no longer resolves. `NAMIDB_SEARCH_UNBOUNDED_FILTER_INDEX=0` keeps
/// the scan for every call.
async fn bm25_ranked_filtered_unbounded(
    snapshot: &Snapshot<'_>,
    label: &str,
    props: &[String],
    parsed: &crate::exec::text_scoring::TextQuery,
    filter: (&Expression, &Params, &[String]),
    native_groups: &[(String, Vec<CoreValue>)],
) -> Result<Vec<(NodeId, f64)>, ExecError> {
    use namidb_storage::search_query_telemetry::{record_unbounded_filter, UnboundedFilterRoute};
    #[cfg(feature = "text-index")]
    if namidb_storage::search_query_telemetry::unbounded_filter_index_enabled()
        && !parsed.is_empty()
    {
        if let Some((route, hits)) =
            bm25_unbounded_filtered_index(snapshot, label, props, parsed, filter, native_groups)
                .await?
        {
            record_unbounded_filter(route);
            return Ok(hits);
        }
    }
    #[cfg(not(feature = "text-index"))]
    let _ = native_groups;
    record_unbounded_filter(UnboundedFilterRoute::Scan);
    bm25_ranked_flat(snapshot, label, props, parsed, None, Some(filter)).await
}

/// The index routes of [`bm25_ranked_filtered_unbounded`]; `None` hands the
/// call to the exact scan.
#[cfg(feature = "text-index")]
async fn bm25_unbounded_filtered_index(
    snapshot: &Snapshot<'_>,
    label: &str,
    props: &[String],
    parsed: &crate::exec::text_scoring::TextQuery,
    filter: (&Expression, &Params, &[String]),
    native_groups: &[(String, Vec<CoreValue>)],
) -> Result<
    Option<(
        namidb_storage::search_query_telemetry::UnboundedFilterRoute,
        Vec<(NodeId, f64)>,
    )>,
    ExecError,
> {
    use namidb_storage::search_query_telemetry::UnboundedFilterRoute;
    let (filter_expression, params, filter_properties) = filter;
    for property in filter_properties {
        super::auto_index::note_unindexed(snapshot, label, property);
    }
    let Some(index_name) = snapshot
        .manifest()
        .manifest
        .text_indexes
        .iter()
        .find(|descriptor| descriptor.matches(label, props))
        .map(|descriptor| descriptor.name.clone())
    else {
        return Ok(None);
    };
    if building_text_scan(snapshot, label, props).is_some() {
        return Ok(None);
    }
    // The ranking exceeded the cap before the filter: whether the survivors
    // fit is the exact scan's call.
    fn unfiltered<T>(outcome: namidb_storage::Result<Option<T>>) -> Result<Option<T>, ExecError> {
        match outcome {
            Ok(found) => Ok(found),
            Err(namidb_storage::Error::SearchResultLimitExceeded { .. }) => Ok(None),
            Err(error) => Err(error.into()),
        }
    }

    // 1. Native groups, then the whole filter on what they admitted.
    if !native_groups.is_empty() {
        if let Some(hits) = unfiltered(
            snapshot
                .text_search_filter_groups(&index_name, label, parsed, None, native_groups)
                .await,
        )? {
            let survivors =
                residual_filter_survivors(snapshot, label, hits, filter_expression, params).await?;
            return within_unbounded_cap(
                survivors.map(|hits| (UnboundedFilterRoute::NativeGroups, hits)),
            );
        }
    }
    // 2. A selective filter: score the admitted nodes.
    if let Some(hits) = bm25_selective_filtered(
        snapshot,
        label,
        props,
        parsed,
        &index_name,
        usize::MAX,
        (filter_expression, params),
        native_groups,
    )
    .await?
    {
        return within_unbounded_cap(Some((UnboundedFilterRoute::Selective, hits)));
    }
    // 3 / 4. The unfiltered ranking, then the filter.
    let Some(hits) = unfiltered(snapshot.text_search(&index_name, label, parsed, None).await)?
    else {
        return Ok(None);
    };
    let membership =
        if namidb_storage::search_query_telemetry::unbounded_filter_membership_enabled() {
            filter_membership(snapshot, label, "node", "", filter_expression, params).await?
        } else {
            None
        };
    if let Some(membership) = membership {
        let mut survivors = Vec::new();
        for (position, (id, score)) in hits.into_iter().enumerate() {
            if position % 4096 == 0 {
                crate::exec::limits::check_deadline()?;
            }
            if membership.contains(&id) {
                survivors.push((id, score));
            }
        }
        return within_unbounded_cap(Some((UnboundedFilterRoute::Membership, survivors)));
    }
    within_unbounded_cap(
        residual_filter_survivors(snapshot, label, hits, filter_expression, params)
            .await?
            .map(|hits| (UnboundedFilterRoute::Residual, hits)),
    )
}

/// The ranked `hits` whose node passes `filter`, in rank order, binding only
/// the properties the filter reads (the whole node when that is unknown).
/// `None` when a hit no longer resolves to a node: the index and the node
/// store disagree, and the exact scan recomputes from the nodes.
#[cfg(feature = "text-index")]
async fn residual_filter_survivors(
    snapshot: &Snapshot<'_>,
    label: &str,
    hits: Vec<(NodeId, f64)>,
    filter: &Expression,
    params: &Params,
) -> Result<Option<Vec<(NodeId, f64)>>, ExecError> {
    let projection = match filter_property_projection(filter, "node") {
        Some(keys) => ProcNodeProjection::Props(keys.into_iter().collect()),
        None => ProcNodeProjection::All,
    };
    let ids: Vec<NodeId> = hits.iter().map(|(id, _)| *id).collect();
    let nodes = hydrate_ranked(snapshot, label, &ids, &projection).await?;
    let mut survivors = Vec::new();
    for (position, ((id, score), node)) in hits.into_iter().zip(nodes).enumerate() {
        if position % 4096 == 0 {
            crate::exec::limits::check_deadline()?;
        }
        let Some(node) = node else {
            return Ok(None);
        };
        let mut row = Row::new();
        row.set("node".to_string(), RuntimeValue::Node(Arc::new(node)));
        if evaluate(filter, &row, params)?.as_bool() == Some(true) {
            survivors.push((id, score));
        }
    }
    Ok(Some(survivors))
}

/// The unbounded result-limit check on a filtered result: its survivors are
/// the answer, so more than the cap is the exact scan's 413 as well.
#[cfg(feature = "text-index")]
#[allow(clippy::type_complexity)]
fn within_unbounded_cap<R>(
    found: Option<(R, Vec<(NodeId, f64)>)>,
) -> Result<Option<(R, Vec<(NodeId, f64)>)>, ExecError> {
    use namidb_storage::search_workspace::{
        estimated_text_result_bytes, search_max_result_bytes, search_max_text_result_hits,
    };
    if let Some((_, hits)) = found.as_ref() {
        if hits.len() > search_max_text_result_hits() {
            return Err(namidb_storage::Error::SearchResultLimitExceeded {
                index_kind: "full-text",
                estimated_bytes: estimated_text_result_bytes(hits.len()),
                limit_bytes: search_max_result_bytes(),
            }
            .into());
        }
    }
    Ok(found)
}

/// Ranked hits at or above which a search procedure binds its nodes from one
/// projected column scan of the label rather than point lookups
/// (`NAMIDB_SEARCH_HYDRATE_COLUMN_MIN`, default 4096).
fn search_hydrate_column_min() -> usize {
    std::env::var("NAMIDB_SEARCH_HYDRATE_COLUMN_MIN")
        .ok()
        .and_then(|value| value.trim().parse().ok())
        .unwrap_or(4096)
}

/// The column scan also needs at least `label_rows / ratio` hits
/// (`NAMIDB_SEARCH_HYDRATE_COLUMN_RATIO`, default 32; 0 disables the column
/// route).
fn search_hydrate_column_ratio() -> usize {
    std::env::var("NAMIDB_SEARCH_HYDRATE_COLUMN_RATIO")
        .ok()
        .and_then(|value| value.trim().parse().ok())
        .unwrap_or(32)
}

/// The projection a search procedure applies to its `node` column: the
/// plan's, or [`ProcNodeProjection::All`] when
/// `NAMIDB_SEARCH_NODE_PROJECTION=0` (every ranked node bound whole, as
/// 3.5.4 did; also honoured by a plan cached before the switch flipped).
fn effective_node_projection(projection: &ProcNodeProjection) -> ProcNodeProjection {
    use crate::optimize::projection_pushdown::NODE_PROJECTION_ENV;
    if namidb_storage::search_query_telemetry::env_flag(NODE_PROJECTION_ENV, true) {
        projection.clone()
    } else {
        ProcNodeProjection::All
    }
}

/// How a hit set of `hits` ids is hydrated under a non-`All` projection.
fn hydrate_mode_for(
    snapshot: &Snapshot<'_>,
    label: &str,
    hits: usize,
    projection: &ProcNodeProjection,
) -> namidb_storage::search_query_telemetry::HydrateMode {
    use namidb_storage::search_query_telemetry::HydrateMode;
    match projection {
        ProcNodeProjection::All => return HydrateMode::All,
        ProcNodeProjection::Unused => return HydrateMode::Unused,
        ProcNodeProjection::Structural | ProcNodeProjection::Props(_) => {}
    }
    let ratio = search_hydrate_column_ratio();
    if ratio == 0 || hits == 0 {
        return HydrateMode::Point;
    }
    let label_rows =
        usize::try_from(snapshot.label_population_estimate(label)).unwrap_or(usize::MAX);
    let threshold = search_hydrate_column_min().max(label_rows / ratio);
    if hits < threshold {
        return HydrateMode::Point;
    }
    // A layout with overlapping node versions (or unflushed nodes) scans
    // by reconciling the projected label in memory; keep that bounded.
    const RECONCILED_SCAN_MAX_ROWS: usize = 1 << 20;
    if !snapshot.node_scan_is_disjoint() && label_rows > RECONCILED_SCAN_MAX_ROWS {
        return HydrateMode::Point;
    }
    HydrateMode::Column
}

/// Bind the ranked `ids` of `label` as nodes, as far as `projection` says the
/// statement reads them. The result is index-aligned with `ids`; `None`
/// marks a node that no longer exists (it is dropped from the result, as it
/// always was).
///
/// * `All`: every property, by batched point lookups (3.5.4).
/// * `Unused`: the binding is never read, so only its liveness under
///   `label` is proved, from the label sidecars when they can prove it.
/// * `Structural` / `Props`: id, labels and the named properties; by point
///   lookups for few hits, else by one scan of the label that decodes only
///   the named columns (the scan reconciles unflushed and overlapping
///   versions exactly like the point reader).
async fn hydrate_ranked(
    snapshot: &Snapshot<'_>,
    label: &str,
    ids: &[NodeId],
    projection: &ProcNodeProjection,
) -> Result<Vec<Option<NodeValue>>, ExecError> {
    use namidb_storage::search_query_telemetry::{record_hydrate, HydrateMode};
    const POINT_BATCH: usize = 256;
    const EXIST_BATCH: usize = 4096;
    let mode = hydrate_mode_for(snapshot, label, ids.len(), projection);
    record_hydrate(mode, ids.len());
    let mut meter = crate::exec::memory::GrowthMeter::new();
    let mut out: Vec<Option<NodeValue>> = Vec::with_capacity(ids.len());
    match mode {
        HydrateMode::All => {
            for chunk in ids.chunks(POINT_BATCH) {
                crate::exec::limits::check_deadline()?;
                let views = snapshot.batch_lookup_nodes(label, chunk).await?;
                out.extend(views.into_iter().map(|view| view.map(NodeValue::from)));
            }
            return Ok(out);
        }
        HydrateMode::Unused => {
            // The point reader is label-scoped: a hit is live when its node
            // still carries the searched label.
            let label_scope = [label.to_string()];
            for chunk in ids.chunks(EXIST_BATCH) {
                crate::exec::limits::check_deadline()?;
                match snapshot
                    .try_batch_nodes_have_labels(&label_scope, chunk)
                    .await?
                {
                    Some(exists) => {
                        for (id, exists) in chunk.iter().zip(exists) {
                            out.push(exists.then(|| NodeValue {
                                id: *id,
                                labels: BTreeSet::from([label.to_string()]).into(),
                                properties: std::collections::BTreeMap::new(),
                            }));
                        }
                    }
                    None => {
                        // Existence cannot be proved from the sidecars here:
                        // read the nodes, keeping no property.
                        let views = snapshot.batch_lookup_nodes(label, chunk).await?;
                        out.extend(
                            views
                                .into_iter()
                                .map(|view| view.map(|view| keys_projected_node(view, &[]))),
                        );
                    }
                }
                if meter.active() {
                    meter.add(chunk.len().saturating_mul(UNUSED_NODE_BYTES))?;
                }
            }
            return Ok(out);
        }
        HydrateMode::Point | HydrateMode::Column => {}
    }
    let keys: Vec<String> = match projection {
        ProcNodeProjection::Props(keys) => keys.clone(),
        _ => Vec::new(),
    };
    if mode == HydrateMode::Point {
        for chunk in ids.chunks(POINT_BATCH) {
            crate::exec::limits::check_deadline()?;
            let views = snapshot.batch_lookup_nodes(label, chunk).await?;
            for view in views {
                let node = view.map(|view| keys_projected_node(view, &keys));
                if meter.active() {
                    if let Some(node) = node.as_ref() {
                        meter.add(estimate_node_bytes(node))?;
                    }
                }
                out.push(node);
            }
            // The full records decoded for this batch are gone; only the
            // projected nodes stay.
            crate::exec::memory::release_storage_rows();
        }
        return Ok(out);
    }
    // Column: one projected scan of the label, each hit dropped into its
    // rank slot.
    let rank: std::collections::HashMap<NodeId, u32> = ids
        .iter()
        .enumerate()
        .map(|(slot, id)| (*id, u32::try_from(slot).unwrap_or(u32::MAX)))
        .collect();
    if meter.active() {
        meter.add(ids.len().saturating_mul(COLUMN_SLOT_BYTES))?;
    }
    out.resize_with(ids.len(), || None);
    let mut since_check = 0usize;
    snapshot
        .visit_label_with_projection(label, &keys, |view| -> Result<(), ExecError> {
            since_check += 1;
            if since_check >= 4096 {
                since_check = 0;
                crate::exec::limits::check_deadline()?;
            }
            let Some(slot) = rank.get(&view.id) else {
                return Ok(());
            };
            let node = keys_projected_node(view, &keys);
            if meter.active() {
                meter.add(estimate_node_bytes(&node))?;
            }
            out[*slot as usize] = Some(node);
            Ok(())
        })
        .await?;
    // A hit the label scan did not visit (deleted since ranking, or no
    // longer carrying the label) resolves exactly as the point route would.
    let missing: Vec<usize> = (0..ids.len()).filter(|slot| out[*slot].is_none()).collect();
    for chunk in missing.chunks(POINT_BATCH) {
        crate::exec::limits::check_deadline()?;
        let chunk_ids: Vec<NodeId> = chunk.iter().map(|slot| ids[*slot]).collect();
        let views = snapshot.batch_lookup_nodes(label, &chunk_ids).await?;
        for (slot, view) in chunk.iter().zip(views) {
            if let Some(view) = view {
                let node = keys_projected_node(view, &keys);
                if meter.active() {
                    meter.add(estimate_node_bytes(&node))?;
                }
                out[*slot] = Some(node);
            }
        }
    }
    Ok(out)
}

/// Retained bytes of one unread node binding (id, one label, no property).
const UNUSED_NODE_BYTES: usize = 96;
/// Rank-map entry plus result slot of the column route, per hit.
const COLUMN_SLOT_BYTES: usize = 48;

/// A node with only `keys` of its properties (no property for an empty
/// list).
fn keys_projected_node(view: namidb_storage::NodeView, keys: &[String]) -> NodeValue {
    NodeValue::from_owned_filtered(view, |name| keys.iter().any(|key| key == name))
}

/// Retained bytes of a projected node: its slot, labels and properties.
fn estimate_node_bytes(node: &NodeValue) -> usize {
    let labels: usize = node.labels.iter().map(|label| 48 + label.len()).sum();
    let properties: usize = node
        .properties
        .iter()
        .map(|(key, value)| 64 + key.len() + crate::exec::memory::estimate_value_bytes(value))
        .sum();
    UNUSED_NODE_BYTES + labels + properties
}

/// The vector search materialisation a projection needs: whole nodes only
/// when the statement may read any property.
fn vector_materialization(projection: &ProcNodeProjection) -> VectorRowMaterialization {
    if projection.is_all() {
        VectorRowMaterialization::WholeNode
    } else {
        VectorRowMaterialization::IdentityOnly
    }
}

/// Bind the `node` of identity-only vector rows per `projection`, in rank
/// order. A row whose node a residual filter already hydrated keeps it,
/// minus the properties the statement does not read. `None` when an
/// identity-only hit no longer resolves: the caller re-ranks with whole
/// nodes so the result still holds `k` live hits.
async fn bind_vector_nodes(
    snapshot: &Snapshot<'_>,
    label: &str,
    rows: Vec<Row>,
    projection: &ProcNodeProjection,
) -> Result<Option<Vec<Row>>, ExecError> {
    if projection.is_all() {
        return Ok(Some(rows));
    }
    // An identity-only node carries no label; a hydrated node always has one.
    let mut identity_ids = Vec::new();
    let mut identity_rows = Vec::new();
    for (position, row) in rows.iter().enumerate() {
        if let Some(RuntimeValue::Node(node)) = row.get("node") {
            if node.labels.is_empty() {
                identity_ids.push(node.id);
                identity_rows.push(position);
            }
        }
    }
    let hydrated = hydrate_ranked(snapshot, label, &identity_ids, projection).await?;
    let mut hydrated: std::collections::HashMap<usize, Option<NodeValue>> =
        identity_rows.into_iter().zip(hydrated).collect();
    let keys: &[String] = match projection {
        ProcNodeProjection::Props(keys) => keys,
        _ => &[],
    };
    let mut out = Vec::with_capacity(rows.len());
    for (position, mut row) in rows.into_iter().enumerate() {
        match hydrated.remove(&position) {
            Some(Some(node)) => row.set("node".to_string(), RuntimeValue::Node(Arc::new(node))),
            Some(None) => return Ok(None),
            None => {
                if let Some(RuntimeValue::Node(node)) = row.bindings.get_mut("node") {
                    Arc::make_mut(node)
                        .properties
                        .retain(|name, _| keys.iter().any(|key| key == name));
                }
            }
        }
        out.push(row);
    }
    Ok(Some(out))
}

/// Full BM25 ranking as `(NodeId, score)` best-first (score desc, `NodeId` asc on
/// ties) — the retrieval core shared by `search.bm25` and the sparse leg of
/// `search.hybrid`. Serves from a registered full-text index when one covers
/// `(label, props)` and is authoritative for the corpus, else the exact flat
/// scan; either way the result is freshness-equivalent to the flat scan. `k`
/// caps the result (`None` = all). The empty-query case returns an empty vec.
///
/// The query string carries syntax beyond bag-of-words, parsed once by
/// [`text_scoring::parse_query`] and interpreted identically here and in the
/// index (`TextIndex::search_query`): quoted phrases are a hard adjacency
/// constraint on candidacy (a passing document scores the phrase's tokens as
/// ordinary terms), and a trailing-`*` prefix expands to the
/// lexicographically-first [`text_scoring::PREFIX_EXPANSION_LIMIT`] corpus
/// terms carrying it, scored normally.
async fn bm25_ranked(
    snapshot: &Snapshot<'_>,
    label: &str,
    props: &[String],
    query: &str,
    k: Option<usize>,
) -> Result<Vec<(NodeId, f64)>, ExecError> {
    use crate::exec::text_scoring::parse_query_with;

    // TextIndexDescriptor canonicalises its property set (sorted + deduped)
    // before compaction concatenates the document fields. Apply the identical
    // canonical order to the request before both index matching and the flat
    // fallback. Otherwise a request such as ['title', 'body'] could use the
    // index's "body title" token order while the first fresh write switches it
    // to a flat "title body" corpus, changing cross-field phrase matches and
    // duplicate-field BM25 scores solely because index freshness changed.
    let mut props = props.to_vec();
    props.sort();
    props.dedup();

    // Parse with the analyzer of the index that covers (label, props) so the
    // index path and the flat fallback below agree on every term.
    let parsed = parse_query_with(text_analyzer_for(snapshot, label, &props), query);
    if parsed.is_empty() {
        return Ok(Vec::new());
    }

    // (`text-index`): serve from a registered full-text index that covers
    // (label, props); `text_search` merges unflushed documents in exactly, and
    // returns None (→ flat scan) when it cannot.
    #[cfg(feature = "text-index")]
    {
        let index_name = snapshot
            .manifest()
            .manifest
            .text_indexes
            .iter()
            .find(|d| d.matches(label, &props))
            .map(|d| d.name.clone());
        if let Some(index_name) = index_name {
            if let Some(hits) = snapshot.text_search(&index_name, label, &parsed, k).await? {
                return Ok(hits);
            }
        }
    }

    bm25_ranked_flat(snapshot, label, &props, &parsed, k, None).await
}

/// The analyzer a BM25 request over `(label, props)` must use: the one of the
/// registered full-text index covering exactly that property set (an index
/// created before 3.5.2 keeps the lowercase-only analyzer until it is
/// rebuilt), else the folded default. `props` must be canonical (sorted,
/// deduplicated).
fn text_analyzer_for(
    snapshot: &Snapshot<'_>,
    label: &str,
    props: &[String],
) -> namidb_storage::text::TextAnalyzer {
    snapshot
        .manifest()
        .manifest
        .text_indexes
        .iter()
        .find(|descriptor| descriptor.matches(label, props))
        .map(|descriptor| descriptor.effective_analyzer())
        .unwrap_or_default()
}

/// Exact flat BM25 fallback with an optional procedure filter.
///
/// Corpus statistics are always computed from every searchable document:
/// filtering must not change BM25's `N`, average length, or term document
/// frequencies. Candidate filtering and scoring happen in a second pass. When
/// `k` is finite, periodic pruning keeps the ranking workspace at `O(k)`.
/// Compacted snapshots are visited twice by projected Parquet row group, so
/// neither pass materialises the corpus; transient overlapping snapshots use
/// the storage layer's exact reconciliation fallback. Each document is
/// tokenized field-by-field into one unique-term map under the configured
/// document ceiling, and one process-wide reservation covers that workspace
/// together with the retained result ranking.
async fn bm25_ranked_flat(
    snapshot: &Snapshot<'_>,
    label: &str,
    props: &[String],
    parsed: &crate::exec::text_scoring::TextQuery,
    k: Option<usize>,
    filter: Option<(&Expression, &Params, &[String])>,
) -> Result<Vec<(NodeId, f64)>, ExecError> {
    if k == Some(0) || parsed.is_empty() {
        return Ok(Vec::new());
    }

    // A full-text index that covers this search but is not online yet (an
    // index created over existing nodes, or one whose catalog changed) makes
    // this scan the only route until it activates. Bound it instead of
    // letting it run into the query timeout on a large label.
    #[cfg(feature = "text-index")]
    let building = building_text_scan(snapshot, label, props);
    #[cfg(not(feature = "text-index"))]
    let building: Option<BuildingTextScan> = None;
    let result =
        bm25_ranked_flat_scan(snapshot, label, props, parsed, k, filter, building.as_ref()).await;
    match (result, building) {
        (Err(ExecError::Timeout), Some(building)) => Err(ExecError::IndexBuilding(
            building.message("the query timeout"),
        )),
        (result, _) => result,
    }
}

/// A BM25 scan standing in for a full-text index that is not online yet.
#[derive(Debug, Clone)]
struct BuildingTextScan {
    index: String,
    label: String,
    props: Vec<String>,
    percent: f64,
    /// Documents the scan may visit before it fails.
    max_documents: usize,
}

impl BuildingTextScan {
    fn message(&self, exceeded: &str) -> String {
        format!(
            "full-text index `{}` on :{}({}) is BUILDING ({:.0}% done) and cannot serve \
             search.bm25 or search.hybrid yet. Until it is ONLINE a search scans every :{} \
             node, and that scan exceeded {exceeded}. Retry when SHOW INDEXES reports the \
             index ONLINE.",
            self.index,
            self.label,
            self.props.join(", "),
            self.percent,
            self.label,
        )
    }
}

/// Documents a BM25 scan standing in for a BUILDING full-text index may
/// visit (`NAMIDB_SEARCH_BUILDING_SCAN_MAX_DOCS`, default 50 000; 0 removes
/// the bound and leaves only the query timeout).
#[cfg(feature = "text-index")]
fn building_text_scan_max_documents() -> usize {
    const DEFAULT: usize = 50_000;
    match std::env::var("NAMIDB_SEARCH_BUILDING_SCAN_MAX_DOCS") {
        Ok(value) => match value.trim().parse::<usize>() {
            Ok(0) => usize::MAX,
            Ok(value) => value,
            Err(_) => DEFAULT,
        },
        Err(_) => DEFAULT,
    }
}

/// The registered full-text index covering `(label, props)` when it exists
/// but cannot serve natively yet, with its build progress.
#[cfg(feature = "text-index")]
fn building_text_scan(
    snapshot: &Snapshot<'_>,
    label: &str,
    props: &[String],
) -> Option<BuildingTextScan> {
    use namidb_storage::search_progress::{index_state, IndexState};
    let manifest = &snapshot.manifest().manifest;
    let descriptor = manifest
        .text_indexes
        .iter()
        .find(|descriptor| descriptor.matches(label, props))?;
    let (state, percent) = index_state(
        manifest,
        namidb_storage::search_lsm::SearchLsmKind::Text,
        &descriptor.name,
    );
    (state == IndexState::Building).then(|| BuildingTextScan {
        index: descriptor.name.clone(),
        label: label.to_string(),
        props: props.to_vec(),
        percent,
        max_documents: building_text_scan_max_documents(),
    })
}

async fn bm25_ranked_flat_scan(
    snapshot: &Snapshot<'_>,
    label: &str,
    props: &[String],
    parsed: &crate::exec::text_scoring::TextQuery,
    k: Option<usize>,
    filter: Option<(&Expression, &Params, &[String])>,
    building: Option<&BuildingTextScan>,
) -> Result<Vec<(NodeId, f64)>, ExecError> {
    use crate::exec::text_scoring::{bm25_term_score, PREFIX_EXPANSION_LIMIT};
    use namidb_storage::search_workspace::{
        bm25_max_document_bytes, estimated_bm25_document_workspace_bytes,
        estimated_text_result_bytes, reserve_search_workspace, search_max_result_bytes,
        search_max_text_result_hits,
    };
    use std::collections::{BTreeMap, HashMap};

    let maximum_unbounded_hits = search_max_text_result_hits();
    let retained_limit = k.unwrap_or_else(|| maximum_unbounded_hits.saturating_add(1));
    let max_document_bytes = bm25_max_document_bytes();
    let result_workspace_bytes = estimated_text_result_bytes(retained_limit);
    let document_workspace_bytes = estimated_bm25_document_workspace_bytes(max_document_bytes);
    // Acquire one permit for the result ranking plus the largest admitted
    // document. Reserving them independently can deadlock a query against its
    // own first permit when each request fits but their sum does not.
    let combined_workspace_bytes = result_workspace_bytes.saturating_add(document_workspace_bytes);
    let _query_workspace =
        reserve_search_workspace("exact full-text fallback", combined_workspace_bytes).await?;

    // Decode only text + filter properties. The procedure filter is a map of
    // node-property conditions, so this is sufficient for exact evaluation and
    // avoids pulling unrelated embeddings/blobs into the corpus fallback.
    let mut projection: BTreeSet<String> = props.iter().cloned().collect();
    if let Some((_, _, filter_properties)) = filter {
        projection.extend(filter_properties.iter().cloned());
    }
    let projection: Vec<String> = projection.into_iter().collect();
    let fixed: Vec<String> = parsed.base_terms().into_iter().map(String::from).collect();
    let mut n_docs = 0usize;
    let mut total_len = 0usize;
    let mut df = vec![0usize; fixed.len()];
    // Keep only the lexicographically-first expansion terms for each prefix
    // while counting document frequency. The previous global map retained
    // every matching corpus term even though only PREFIX_EXPANSION_LIMIT can
    // affect the query plan.
    let mut expanded_df = vec![BTreeMap::<String, usize>::new(); parsed.prefixes.len()];
    let mut since_check = 0usize;
    let mut visited = 0usize;

    // Pass one: corpus-wide statistics, deliberately before applying `filter`.
    // It visits every node of the label, so it alone enforces the budget of a
    // scan standing in for a BUILDING index; pass two visits the same nodes.
    snapshot
        .visit_label_with_projection(label, &projection, |view| -> Result<(), ExecError> {
            since_check += 1;
            if since_check >= 4096 {
                since_check = 0;
                crate::exec::limits::check_deadline()?;
            }
            visited += 1;
            if let Some(building) = building.filter(|building| visited > building.max_documents) {
                return Err(ExecError::IndexBuilding(building.message(&format!(
                    "its budget of {} documents (NAMIDB_SEARCH_BUILDING_SCAN_MAX_DOCS)",
                    building.max_documents
                ))));
            }
            let mut counts: HashMap<String, u32> = HashMap::new();
            let Some(document_len) =
                visit_bm25_document(parsed.analyzer, &view, props, max_document_bytes, |term| {
                    increment_bm25_term(&mut counts, term);
                    Ok::<(), ExecError>(())
                })?
            else {
                return Ok(());
            };
            n_docs = n_docs.saturating_add(1);
            total_len = total_len.saturating_add(document_len);
            for (index, term) in fixed.iter().enumerate() {
                if counts.contains_key(term.as_str()) {
                    df[index] = df[index].saturating_add(1);
                }
            }
            for term in counts.keys().map(String::as_str) {
                for (prefix, selected) in parsed.prefixes.iter().zip(&mut expanded_df) {
                    if !term.starts_with(prefix.as_str()) {
                        continue;
                    }
                    if let Some(term_df) = selected.get_mut(term) {
                        *term_df = term_df.saturating_add(1);
                        continue;
                    }
                    if selected.len() < PREFIX_EXPANSION_LIMIT {
                        selected.insert(term.to_string(), 1);
                        continue;
                    }
                    let displaces_last = selected
                        .last_key_value()
                        .is_some_and(|(last, _)| term < last.as_str());
                    if displaces_last {
                        let last = selected
                            .last_key_value()
                            .map(|(last, _)| last.clone())
                            .expect("full prefix expansion has a last term");
                        selected.remove(&last);
                        selected.insert(term.to_string(), 1);
                    }
                }
            }
            Ok(())
        })
        .await?;

    let avg_len = if n_docs > 0 {
        total_len as f64 / n_docs as f64
    } else {
        1.0
    };

    // Deterministic scored-term order, identical to the persisted text index.
    let mut scored_terms: BTreeMap<String, f64> = BTreeMap::new();
    for (index, term) in fixed.iter().enumerate() {
        scored_terms.insert(
            term.clone(),
            namidb_storage::text::bm25_term_idf(term, n_docs, df[index]),
        );
    }
    let mut expanded_max_df = 0usize;
    for selected in expanded_df {
        for (term, term_df) in selected {
            expanded_max_df = expanded_max_df.max(term_df);
            let idf = namidb_storage::text::bm25_term_idf(&term, n_docs, term_df);
            scored_terms.entry(term).or_insert(idf);
        }
    }

    // An unbounded search without phrases or a filter matches every document
    // that holds any scored term (BM25 IDF is positive, so each such
    // document scores above zero): at least the largest document frequency.
    // Past the cap that is the same 413 pass two would end with.
    let early_limit =
        k.is_none() && namidb_storage::search_query_telemetry::early_result_limit_enabled();
    if early_limit && filter.is_none() && parsed.phrases.is_empty() {
        let max_df = df.iter().copied().max().unwrap_or(0).max(expanded_max_df);
        if max_df > maximum_unbounded_hits {
            namidb_storage::search_query_telemetry::record_early_limit(
                namidb_storage::search_query_telemetry::EarlyLimitRoute::ScanDocumentFrequency,
            );
            return Err(namidb_storage::Error::SearchResultLimitExceeded {
                index_kind: "full-text",
                estimated_bytes: estimated_text_result_bytes(max_df),
                limit_bytes: search_max_result_bytes(),
            }
            .into());
        }
    }

    let rank_limit = retained_limit;
    let initial_capacity = query_initial_capacity(retained_limit, retained_limit);
    let mut ranked: Vec<(NodeId, f64)> = Vec::with_capacity(initial_capacity);
    let prune_at = rank_limit
        .saturating_mul(2)
        .max(rank_limit.saturating_add(1));
    let phrase_plan = Bm25PhrasePlan::new(&parsed.phrases);
    since_check = 0;

    // Pass two: apply the residual filter before selecting the sparse top-k.
    snapshot
        .visit_label_with_projection(label, &projection, |view| -> Result<(), ExecError> {
            since_check += 1;
            if since_check >= 4096 {
                since_check = 0;
                crate::exec::limits::check_deadline()?;
            }
            let id = view.id;
            let analysis = if let Some((filter, params, _)) = filter {
                // Preserve the historical ordering: nodes with no searchable
                // string fields never evaluate the residual filter. This
                // preflight also rejects an oversized document before any
                // token/count allocation.
                if bm25_document_bytes(&view, props, max_document_bytes)?.is_none() {
                    return Ok(());
                }
                let mut row = Row::new();
                row.set(
                    "node".to_string(),
                    RuntimeValue::Node(Arc::new(NodeValue::from(view))),
                );
                if evaluate(filter, &row, params)?.as_bool() != Some(true) {
                    return Ok(());
                }
                let node = match row.get("node") {
                    Some(RuntimeValue::Node(node)) => node.as_ref(),
                    _ => unreachable!("the residual-filter row always contains its node"),
                };
                analyse_bm25_document(
                    parsed.analyzer,
                    node,
                    props,
                    max_document_bytes,
                    &phrase_plan,
                )?
            } else {
                analyse_bm25_document(
                    parsed.analyzer,
                    &view,
                    props,
                    max_document_bytes,
                    &phrase_plan,
                )?
            };
            let Some(analysis) = analysis else {
                return Ok(());
            };
            if !analysis.phrases_match {
                return Ok(());
            }
            let mut score = 0.0;
            for (term, idf) in &scored_terms {
                let tf = analysis.counts.get(term.as_str()).copied().unwrap_or(0);
                score += bm25_term_score(*idf, tf, analysis.document_len, avg_len);
            }
            if score > 0.0 {
                ranked.push((id, score));
                // Each document is visited once, so an unbounded search
                // knows it is past the cap at its first extra hit.
                if early_limit && ranked.len() > maximum_unbounded_hits {
                    namidb_storage::search_query_telemetry::record_early_limit(
                        namidb_storage::search_query_telemetry::EarlyLimitRoute::ScanOverflow,
                    );
                    return Err(namidb_storage::Error::SearchResultLimitExceeded {
                        index_kind: "full-text",
                        estimated_bytes: estimated_text_result_bytes(ranked.len()),
                        limit_bytes: search_max_result_bytes(),
                    }
                    .into());
                }
                if ranked.len() >= prune_at {
                    sort_bm25_hits(&mut ranked);
                    ranked.truncate(rank_limit);
                }
            }
            Ok(())
        })
        .await?;

    sort_bm25_hits(&mut ranked);
    ranked.truncate(retained_limit);
    if k.is_none() && ranked.len() > maximum_unbounded_hits {
        return Err(namidb_storage::Error::SearchResultLimitExceeded {
            index_kind: "full-text",
            estimated_bytes: estimated_text_result_bytes(ranked.len()),
            limit_bytes: search_max_result_bytes(),
        }
        .into());
    }
    Ok(ranked)
}

fn sort_bm25_hits(hits: &mut [(NodeId, f64)]) {
    hits.sort_by(|left, right| {
        right
            .1
            .total_cmp(&left.1)
            .then_with(|| left.0.cmp(&right.0))
    });
}

#[cfg(feature = "text-index")]
const DEFAULT_HYBRID_TEXT_FILTER_CANDIDATE_CAP: usize = 65_536;

#[cfg(feature = "text-index")]
fn hybrid_text_filter_candidate_cap() -> usize {
    std::env::var("NAMIDB_HYBRID_TEXT_FILTER_CANDIDATE_CAP")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(DEFAULT_HYBRID_TEXT_FILTER_CANDIDATE_CAP)
}

/// Default of [`text_member_score_max_ids`].
#[cfg(feature = "text-index")]
const TEXT_MEMBER_SCORE_MAX_IDS: usize = 65_536;

/// Most filter members the capped sparse leg scores by point lookups
/// (`NAMIDB_TEXT_FILTER_MEMBER_SCORE_MAX_IDS`, default 65,536): each member
/// is a whole-node lookup, so a broad filter on a large label (a quarter of
/// millions of documents) keeps 3.5.5's two-pass projected scan instead.
/// Read on every use (a rare fallback), so tests can change it.
#[cfg(feature = "text-index")]
fn text_member_score_max_ids() -> usize {
    std::env::var("NAMIDB_TEXT_FILTER_MEMBER_SCORE_MAX_IDS")
        .ok()
        .and_then(|value| value.trim().parse().ok())
        .unwrap_or(TEXT_MEMBER_SCORE_MAX_IDS)
}

/// Largest filter-admitted set the filtered sparse leg scores directly
/// (`NAMIDB_HYBRID_TEXT_FILTER_SELECTIVE_CAP`, `0` disables the route). Never
/// above the bounded eligibility scan's own cap.
#[cfg(feature = "text-index")]
fn hybrid_text_filter_selective_cap() -> usize {
    std::env::var("NAMIDB_HYBRID_TEXT_FILTER_SELECTIVE_CAP")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(FILTERED_FLAT_ELIGIBLE_CAP)
        .min(FILTERED_FLAT_ELIGIBLE_CAP)
}

/// Filtered sparse retrieval for `search.hybrid`.
///
/// FT4 first applies every complete String/Bool equality/IN group inside its
/// postings. A filter it cannot apply that admits few nodes (a property index
/// or a bounded scan of the filter's own columns says so) is answered by
/// scoring exactly those nodes with the index's corpus statistics
/// ([`bm25_selective_filtered`]). An authoritative text index is then widened geometrically and
/// each newly exposed prefix slice is hydrated exactly once for any residual
/// range/negative predicate. The configured cap bounds indexed candidates and
/// object-store hydration; reaching it without `target` survivors falls back
/// to the exact two-pass scorer instead of returning a short page. Thus the cap
/// changes cost, never results.
// Only the `text-index` path can push these groups into a native filter; the
// exact fallback below re-derives them from the residual filter expression.
#[cfg_attr(not(feature = "text-index"), allow(unused_variables))]
async fn bm25_ranked_filtered(
    snapshot: &Snapshot<'_>,
    label: &str,
    props: &[String],
    query: &str,
    target: usize,
    filter: (&Expression, &Params, &[String]),
    native_groups: &[(String, Vec<CoreValue>)],
) -> Result<Vec<(NodeId, f64)>, ExecError> {
    use crate::exec::text_scoring::parse_query_with;

    let (filter, params, filter_properties) = filter;
    // `filter_properties` are the keys of the procedure's equality map.
    for property in filter_properties {
        super::auto_index::note_unindexed(snapshot, label, property);
    }
    if target == 0 {
        return Ok(Vec::new());
    }
    let mut props = props.to_vec();
    props.sort();
    props.dedup();
    let parsed = parse_query_with(text_analyzer_for(snapshot, label, &props), query);
    if parsed.is_empty() {
        return Ok(Vec::new());
    }

    // Why the exact scan below answers, for the fallback counter.
    #[cfg_attr(not(feature = "text-index"), allow(unused_mut))]
    let mut fallback = super::vector_routes::TextFallback::NoIndex;
    #[cfg(feature = "text-index")]
    {
        let index_name = snapshot
            .manifest()
            .manifest
            .text_indexes
            .iter()
            .find(|descriptor| descriptor.matches(label, &props))
            .map(|descriptor| descriptor.name.clone());
        let candidate_cap = hybrid_text_filter_candidate_cap();
        // A BUILDING index goes straight to the bounded exact scan below:
        // no membership scan of the whole label before a budgeted refusal.
        let building = building_text_scan(snapshot, label, &props).is_some();
        if index_name.is_some() {
            if building {
                fallback = super::vector_routes::TextFallback::Building;
            } else if candidate_cap < target {
                fallback = super::vector_routes::TextFallback::CandidateCap;
            }
        }
        if let Some(index_name) = index_name.filter(|_| candidate_cap >= target && !building) {
            const OVERFETCH_BASE: usize = 8;
            const WIDEN_GROWTH: usize = 4;
            const HYDRATE_BATCH: usize = 256;

            // A property-only filter is checked against its membership set
            // (read once from the filter's columns, shared and cached), so a
            // candidate costs a lookup, not a record hydration; the set's
            // selectivity sizes the first round so one round usually does.
            let membership = filter_membership(snapshot, label, "node", "", filter, params).await?;
            // 3.6 c-v2: a small member set is ranked inside the postings,
            // restricted to its members: exact in one pass, nothing hydrated.
            let mut member_mask_tried = false;
            if let Some(membership) = membership
                .as_ref()
                .filter(|membership| membership.ids.len() <= FILTERED_FLAT_ELIGIBLE_CAP)
            {
                member_mask_tried = true;
                if let Some(hits) =
                    bm25_member_masked(snapshot, label, &parsed, &index_name, target, membership)
                        .await?
                {
                    return Ok(hits);
                }
            }
            let first_round = match membership.as_ref() {
                Some(membership) => {
                    ((target as f64 / membership.selectivity()) * 1.5).ceil() as usize
                }
                None => target.saturating_mul(OVERFETCH_BASE),
            };
            let mut fetch = first_round.max(target).min(candidate_cap);
            let mut processed_prefix = 0usize;
            let mut survivors = Vec::with_capacity(query_initial_capacity(target, candidate_cap));
            let mut use_groups = !native_groups.is_empty();
            // Groups the index cannot apply natively are decided below on the
            // first round; a purely residual filter is checked for
            // selectivity right away.
            if !use_groups {
                if let Some(hits) = bm25_selective_filtered(
                    snapshot,
                    label,
                    &props,
                    &parsed,
                    &index_name,
                    target,
                    (filter, params),
                    native_groups,
                )
                .await?
                {
                    return Ok(hits);
                }
            }

            loop {
                let hits = if use_groups {
                    match snapshot
                        .text_search_filter_groups(
                            &index_name,
                            label,
                            &parsed,
                            Some(fetch),
                            native_groups,
                        )
                        .await?
                    {
                        // Group refusal is decided from index metadata, so it
                        // can only happen before anything served. The plain
                        // route stays authoritative for the unfiltered top-k
                        // and the residual predicate re-checks every group
                        // equality, so retry natively before surrendering the
                        // whole query to the flat scorer (mirrors the vector
                        // leg's `native_groups_supported` downgrade).
                        None if processed_prefix == 0 => {
                            use_groups = false;
                            if let Some(hits) = bm25_selective_filtered(
                                snapshot,
                                label,
                                &props,
                                &parsed,
                                &index_name,
                                target,
                                (filter, params),
                                native_groups,
                            )
                            .await?
                            {
                                return Ok(hits);
                            }
                            snapshot
                                .text_search(&index_name, label, &parsed, Some(fetch))
                                .await?
                        }
                        refused_or_served => refused_or_served,
                    }
                } else {
                    snapshot
                        .text_search(&index_name, label, &parsed, Some(fetch))
                        .await?
                };
                let Some(hits) = hits else {
                    break;
                };
                if hits.len() < processed_prefix {
                    // An immutable index prefix cannot shrink between rounds.
                    // Treat an anomalous body/cache transition as unavailable
                    // and let the flat scorer remain the authority.
                    break;
                }
                let exhausted = hits.len() < fetch;
                if let Some(membership) = membership.as_ref() {
                    for (id, score) in &hits[processed_prefix..] {
                        if membership.contains(id) {
                            survivors.push((*id, *score));
                            if survivors.len() == target {
                                return Ok(survivors);
                            }
                        }
                    }
                }
                let hydrate_from = if membership.is_some() {
                    hits.len()
                } else {
                    processed_prefix
                };
                for chunk in hits[hydrate_from..].chunks(HYDRATE_BATCH) {
                    crate::exec::limits::check_deadline()?;
                    let ids: Vec<NodeId> = chunk.iter().map(|(id, _)| *id).collect();
                    let hydrated = snapshot.batch_lookup_nodes(label, &ids).await?;
                    for ((id, score), view) in chunk.iter().zip(hydrated) {
                        let Some(view) = view else {
                            // The supposedly authoritative index references a
                            // missing node. Recompute from the node corpus.
                            super::vector_routes::record_text_fallback(
                                super::vector_routes::TextFallback::MissingNode,
                            );
                            return bm25_ranked_flat(
                                snapshot,
                                label,
                                &props,
                                &parsed,
                                Some(target),
                                Some((filter, params, filter_properties)),
                            )
                            .await;
                        };
                        let mut row = Row::new();
                        row.set(
                            "node".to_string(),
                            RuntimeValue::Node(Arc::new(NodeValue::from(view))),
                        );
                        if evaluate(filter, &row, params)?.as_bool() == Some(true) {
                            survivors.push((*id, *score));
                            if survivors.len() == target {
                                return Ok(survivors);
                            }
                        }
                    }
                }
                processed_prefix = hits.len();
                if exhausted {
                    return Ok(survivors);
                }
                // 3.6 c-v2: the ranked prefix under-filled; rank the members
                // themselves instead of widening it.
                if !member_mask_tried {
                    if let Some(membership) = membership.as_ref() {
                        member_mask_tried = true;
                        if let Some(hits) = bm25_member_masked(
                            snapshot,
                            label,
                            &parsed,
                            &index_name,
                            target,
                            membership,
                        )
                        .await?
                        {
                            return Ok(hits);
                        }
                    }
                }
                if fetch >= candidate_cap {
                    fallback = super::vector_routes::TextFallback::CandidateCap;
                    break;
                }
                let widened = fetch.saturating_mul(WIDEN_GROWTH).min(candidate_cap);
                if widened <= fetch {
                    fallback = super::vector_routes::TextFallback::CandidateCap;
                    break;
                }
                fetch = widened;
            }
            // The capped prefix of the ranking did not hold `target`
            // members (the text and the filter are anti-correlated). A
            // known member set that is a small share of the label is
            // scored exactly instead of scanning every document twice.
            if fallback == super::vector_routes::TextFallback::CandidateCap
                && super::vector_routes::text_member_score_enabled()
                && hybrid_text_filter_selective_cap() > 0
            {
                if let Some(membership) = membership.as_ref().filter(|membership| {
                    membership.ids.len().saturating_mul(4) <= membership.visited
                        && membership.ids.len() <= text_member_score_max_ids()
                }) {
                    if let Some(hits) = bm25_score_admitted(
                        snapshot,
                        label,
                        &props,
                        &parsed,
                        &index_name,
                        target,
                        (filter, params),
                        &membership.ids,
                    )
                    .await?
                    {
                        super::vector_routes::record_text_fallback(
                            super::vector_routes::TextFallback::MemberScored,
                        );
                        return Ok(hits);
                    }
                }
            }
        }
    }

    super::vector_routes::record_text_fallback(fallback);
    bm25_ranked_flat(
        snapshot,
        label,
        &props,
        &parsed,
        Some(target),
        Some((filter, params, filter_properties)),
    )
    .await
}

/// Largest member set the filtered text ranking restricts the postings to
/// (`NAMIDB_TEXT_FILTER_MEMBER_MASK_MAX_IDS`, default 262,144): the ids are
/// copied once per search and mapped to each segment's ordinals.
#[cfg(feature = "text-index")]
fn text_member_mask_max_ids() -> usize {
    static MAX: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *MAX.get_or_init(|| {
        std::env::var("NAMIDB_TEXT_FILTER_MEMBER_MASK_MAX_IDS")
            .ok()
            .and_then(|value| value.trim().parse().ok())
            .unwrap_or(1 << 18)
    })
}

/// 3.6 c-v2: the filtered top-`target` of a full-text ranking whose filter
/// has a known member set, from the index restricted to those members
/// (each FT4 segment's postings ANDed with an ordinal mask of its member
/// documents). The set is exact for the snapshot, unflushed writes
/// included, so every hit passes the filter and the result is exactly the
/// first `target` members of the unfiltered ranking (the scores are the
/// index's: corpus statistics stay unfiltered). `None` when the switch is
/// off (`NAMIDB_TEXT_FILTER_MEMBER_MASK=0`), the set is too large, or the
/// index cannot serve it; the caller keeps its widening route.
#[cfg(feature = "text-index")]
async fn bm25_member_masked(
    snapshot: &Snapshot<'_>,
    label: &str,
    parsed: &crate::exec::text_scoring::TextQuery,
    index_name: &str,
    target: usize,
    membership: &FilterMembership,
) -> Result<Option<Vec<(NodeId, f64)>>, ExecError> {
    if !namidb_storage::search_tiers::text_member_mask_enabled()
        || membership.ids.len() > text_member_mask_max_ids()
    {
        return Ok(None);
    }
    let hits = snapshot
        .text_search_members(index_name, label, parsed, target, &membership.ids)
        .await?;
    if hits.is_some() {
        super::vector_routes::record_text_fallback(super::vector_routes::TextFallback::MemberMask);
    }
    Ok(hits)
}

/// Selective-filter route of the filtered sparse leg: when the filter admits
/// few nodes (resolved from a property index or a bounded scan of the
/// filter's own columns, never whole rows), score exactly those nodes with
/// the index's corpus-wide statistics instead of widening a ranked prefix
/// until enough of it survives. A one-in-ten-thousand filter otherwise
/// hydrates the whole widening budget and then rescans the corpus.
///
/// Scores equal the index's and the exact scan's: the same expanded terms,
/// IDF over the whole corpus, length normalisation and phrase constraint.
/// `None` when the filter is not selective or the index cannot supply
/// statistics; the caller keeps its widening route.
#[cfg(feature = "text-index")]
#[allow(clippy::too_many_arguments)]
async fn bm25_selective_filtered(
    snapshot: &Snapshot<'_>,
    label: &str,
    props: &[String],
    parsed: &crate::exec::text_scoring::TextQuery,
    index_name: &str,
    target: usize,
    filter: (&Expression, &Params),
    native_groups: &[(String, Vec<CoreValue>)],
) -> Result<Option<Vec<(NodeId, f64)>>, ExecError> {
    let (filter, params) = filter;
    let cap = hybrid_text_filter_selective_cap();
    if cap == 0 {
        return Ok(None);
    }
    let Some(eligible) =
        selective_filter_eligible(snapshot, label, "node", "", filter, native_groups, params)
            .await?
    else {
        return Ok(None);
    };
    if eligible.len() > cap {
        return Ok(None);
    }
    if eligible.is_empty() {
        return Ok(Some(Vec::new()));
    }
    bm25_score_admitted(
        snapshot,
        label,
        props,
        parsed,
        index_name,
        target,
        (filter, params),
        &eligible,
    )
    .await
}

/// Score exactly the nodes `ids` (a superset of what `filter` admits; the
/// filter is re-evaluated on each) with the index's corpus-wide statistics:
/// the same scores the index and the exact scan give. Streams the ids in
/// batches and keeps at most a few times `target` candidates, so memory is
/// bounded whatever the set's size. `None` when the index cannot supply the
/// statistics.
#[cfg(feature = "text-index")]
#[allow(clippy::too_many_arguments)]
async fn bm25_score_admitted(
    snapshot: &Snapshot<'_>,
    label: &str,
    props: &[String],
    parsed: &crate::exec::text_scoring::TextQuery,
    index_name: &str,
    target: usize,
    filter: (&Expression, &Params),
    ids: &[NodeId],
) -> Result<Option<Vec<(NodeId, f64)>>, ExecError> {
    use crate::exec::text_scoring::bm25_term_score;
    use futures::stream::{self, StreamExt};
    use namidb_storage::search_workspace::bm25_max_document_bytes;
    use std::collections::BTreeMap;

    let (filter, params) = filter;
    if ids.is_empty() || target == 0 {
        return Ok(Some(Vec::new()));
    }
    let Some((expanded, stats)) = snapshot
        .text_query_corpus_stats(index_name, label, parsed)
        .await?
    else {
        return Ok(None);
    };
    let n_docs = usize::try_from(stats.document_count).unwrap_or(usize::MAX);
    let avg_len = namidb_storage::text::avg_len(stats.total_document_len, n_docs);
    let mut scored_terms: BTreeMap<String, f64> = BTreeMap::new();
    for term in expanded.base_terms() {
        let Some(df) = stats.document_frequency.get(term) else {
            return Ok(None);
        };
        scored_terms.insert(
            term.to_string(),
            namidb_storage::text::bm25_term_idf(
                term,
                n_docs,
                usize::try_from(*df).unwrap_or(usize::MAX),
            ),
        );
    }
    let phrase_plan = Bm25PhrasePlan::new(&expanded.phrases);
    let max_document_bytes = bm25_max_document_bytes();

    const SCORE_BATCH: usize = 256;
    const SCORE_FANOUT: usize = 4;
    let mut batches = stream::iter(
        ids.chunks(SCORE_BATCH)
            .map(|chunk| snapshot.batch_lookup_nodes(label, chunk))
            .collect::<Vec<_>>(),
    )
    .buffered(SCORE_FANOUT);
    let mut ranked: Vec<(NodeId, f64)> = Vec::new();
    // Ranking is a total order (score, then id), so cutting the candidates
    // to the best `target` now and then keeps the final top-`target` exact.
    let keep = target.saturating_mul(4).max(1024);
    while let Some(views) = batches.next().await {
        let views = views?;
        if ranked.len() > keep {
            sort_bm25_hits(&mut ranked);
            ranked.truncate(target);
        }
        for view in views.into_iter().flatten() {
            crate::exec::limits::check_deadline()?;
            if bm25_document_bytes(&view, props, max_document_bytes)?.is_none() {
                continue;
            }
            let id = view.id;
            let mut row = Row::new();
            row.set(
                "node".to_string(),
                RuntimeValue::Node(Arc::new(NodeValue::from(view))),
            );
            if evaluate(filter, &row, params)?.as_bool() != Some(true) {
                continue;
            }
            let Some(RuntimeValue::Node(node)) = row.get("node") else {
                unreachable!("the residual-filter row always contains its node");
            };
            let Some(analysis) = analyse_bm25_document(
                parsed.analyzer,
                node.as_ref(),
                props,
                max_document_bytes,
                &phrase_plan,
            )?
            else {
                continue;
            };
            if !analysis.phrases_match {
                continue;
            }
            let mut score = 0.0;
            for (term, idf) in &scored_terms {
                let tf = analysis.counts.get(term.as_str()).copied().unwrap_or(0);
                score += bm25_term_score(*idf, tf, analysis.document_len, avg_len);
            }
            if score > 0.0 {
                ranked.push((id, score));
            }
        }
        crate::exec::memory::release_storage_rows();
    }
    sort_bm25_hits(&mut ranked);
    ranked.truncate(target);
    Ok(Some(ranked))
}

/// Borrow the configured string fields from either the storage view used by
/// an unfiltered scan or the executor node used while evaluating a residual
/// filter.
trait Bm25TextDocument {
    fn bm25_text_field(&self, property: &str) -> Option<&str>;
}

impl Bm25TextDocument for namidb_storage::NodeView {
    fn bm25_text_field(&self, property: &str) -> Option<&str> {
        match self.properties.get(property) {
            Some(namidb_core::Value::Str(text)) => Some(text),
            _ => None,
        }
    }
}

impl Bm25TextDocument for NodeValue {
    fn bm25_text_field(&self, property: &str) -> Option<&str> {
        match self.properties.get(property) {
            Some(RuntimeValue::String(text)) => Some(text),
            _ => None,
        }
    }
}

/// Validate one logical BM25 document before tokenization. String properties
/// are measured without concatenating them; separators inserted by the old
/// `join(" ")` never contributed a token.
fn bm25_document_bytes(
    document: &impl Bm25TextDocument,
    props: &[String],
    max_document_bytes: usize,
) -> Result<Option<usize>, ExecError> {
    let mut found_string = false;
    let mut document_bytes = 0usize;
    for property in props {
        if let Some(text) = document.bm25_text_field(property) {
            found_string = true;
            document_bytes = document_bytes.saturating_add(text.len());
        }
    }
    if !found_string {
        return Ok(None);
    }
    if document_bytes > max_document_bytes {
        return Err(namidb_storage::Error::SearchDocumentLimitExceeded {
            operation: "exact full-text fallback",
            document_bytes,
            limit_bytes: max_document_bytes,
        }
        .into());
    }
    Ok(Some(document_bytes))
}

/// Stream the configured properties as one logical token sequence. Calling the
/// tokenizer once per field is exactly equivalent to the old space-join:
/// alphanumeric runs cannot merge across fields, while phrase state held by the
/// caller remains adjacent across the separator.
fn visit_bm25_document(
    analyzer: namidb_storage::text::TextAnalyzer,
    document: &impl Bm25TextDocument,
    props: &[String],
    max_document_bytes: usize,
    mut visitor: impl FnMut(&str) -> Result<(), ExecError>,
) -> Result<Option<usize>, ExecError> {
    if bm25_document_bytes(document, props, max_document_bytes)?.is_none() {
        return Ok(None);
    }

    let mut document_len = 0usize;
    let mut tokens_since_deadline_check = 0usize;
    for property in props {
        if let Some(text) = document.bm25_text_field(property) {
            document_len = document_len.saturating_add(
                namidb_storage::text::try_visit_tokens_with(analyzer, text, |token| {
                    tokens_since_deadline_check += 1;
                    if tokens_since_deadline_check >= 4_096 {
                        tokens_since_deadline_check = 0;
                        crate::exec::limits::check_deadline()?;
                    }
                    visitor(token)
                })?,
            );
        }
    }
    Ok(Some(document_len))
}

fn increment_bm25_term(counts: &mut std::collections::HashMap<String, u32>, term: &str) {
    if let Some(count) = counts.get_mut(term) {
        *count = count.saturating_add(1);
    } else {
        counts.insert(term.to_owned(), 1);
    }
}

/// KMP tables are query-sized and built once; each document then carries only
/// one progress integer and one match bit per required phrase.
struct Bm25PhrasePlan<'a> {
    phrases: &'a [Vec<String>],
    failures: Vec<Vec<usize>>,
}

impl<'a> Bm25PhrasePlan<'a> {
    fn new(phrases: &'a [Vec<String>]) -> Self {
        let failures = phrases
            .iter()
            .map(|phrase| {
                let mut failure = vec![0usize; phrase.len()];
                for index in 1..phrase.len() {
                    let mut prefix_len = failure[index - 1];
                    while prefix_len > 0 && phrase[index] != phrase[prefix_len] {
                        prefix_len = failure[prefix_len - 1];
                    }
                    if phrase[index] == phrase[prefix_len] {
                        prefix_len += 1;
                    }
                    failure[index] = prefix_len;
                }
                failure
            })
            .collect();
        Self { phrases, failures }
    }

    fn start(&self) -> Bm25PhraseState<'_, 'a> {
        Bm25PhraseState {
            plan: self,
            progress: vec![0usize; self.phrases.len()],
            found: self
                .phrases
                .iter()
                .map(|phrase| phrase.is_empty())
                .collect(),
        }
    }
}

struct Bm25PhraseState<'plan, 'query> {
    plan: &'plan Bm25PhrasePlan<'query>,
    progress: Vec<usize>,
    found: Vec<bool>,
}

impl Bm25PhraseState<'_, '_> {
    fn observe(&mut self, token: &str) {
        for index in 0..self.plan.phrases.len() {
            if self.found[index] {
                continue;
            }
            let phrase = &self.plan.phrases[index];
            let failure = &self.plan.failures[index];
            let mut matched = self.progress[index];
            while matched > 0 && phrase[matched] != token {
                matched = failure[matched - 1];
            }
            if phrase[matched] == token {
                matched += 1;
            }
            if matched == phrase.len() {
                self.found[index] = true;
                matched = failure[matched - 1];
            }
            self.progress[index] = matched;
        }
    }

    fn all_match(&self) -> bool {
        self.found.iter().all(|found| *found)
    }
}

struct Bm25DocumentAnalysis {
    document_len: usize,
    counts: std::collections::HashMap<String, u32>,
    phrases_match: bool,
}

fn analyse_bm25_document(
    analyzer: namidb_storage::text::TextAnalyzer,
    document: &impl Bm25TextDocument,
    props: &[String],
    max_document_bytes: usize,
    phrase_plan: &Bm25PhrasePlan<'_>,
) -> Result<Option<Bm25DocumentAnalysis>, ExecError> {
    let mut counts = std::collections::HashMap::new();
    let mut phrase_state = phrase_plan.start();
    let Some(document_len) =
        visit_bm25_document(analyzer, document, props, max_document_bytes, |term| {
            phrase_state.observe(term);
            increment_bm25_term(&mut counts, term);
            Ok(())
        })?
    else {
        return Ok(None);
    };
    Ok(Some(Bm25DocumentAnalysis {
        document_len,
        counts,
        phrases_match: phrase_state.all_match(),
    }))
}

#[cfg(test)]
mod bm25_document_streaming_tests {
    use super::*;
    use std::collections::{BTreeMap, BTreeSet};

    fn document(body: &str, title: &str) -> namidb_storage::NodeView {
        namidb_storage::NodeView {
            id: NodeId::new(),
            labels: BTreeSet::from(["Note".to_string()]).into(),
            properties: BTreeMap::from([
                (
                    "body".to_string(),
                    namidb_core::Value::Str(body.to_string()),
                ),
                (
                    "title".to_string(),
                    namidb_core::Value::Str(title.to_string()),
                ),
            ])
            .into(),
            lsn: 1,
            schema_version: 1,
        }
    }

    fn strings(items: &[&str]) -> Vec<String> {
        items.iter().map(|item| (*item).to_string()).collect()
    }

    #[test]
    fn streamed_fields_match_space_join_and_phrases_cross_fields() {
        let document = document("alpha alpha 東京", "beta 大学");
        let props = strings(&["body", "title"]);
        let expected = crate::exec::text_scoring::tokenize("alpha alpha 東京 beta 大学");
        let mut streamed = Vec::new();
        let length =
            visit_bm25_document(Default::default(), &document, &props, usize::MAX, |token| {
                streamed.push(token.to_owned());
                Ok(())
            })
            .unwrap()
            .unwrap();
        assert_eq!(streamed, expected);
        assert_eq!(length, expected.len());

        let phrases = vec![
            strings(&["alpha", "alpha", "東京"]),
            strings(&["alpha", "東京", "beta"]),
            strings(&["東京", "beta", "大学"]),
        ];
        let plan = Bm25PhrasePlan::new(&phrases);
        let analysis =
            analyse_bm25_document(Default::default(), &document, &props, usize::MAX, &plan)
                .unwrap()
                .unwrap();
        assert!(analysis.phrases_match);
        assert_eq!(
            analysis.phrases_match,
            phrases
                .iter()
                .all(|phrase| { crate::exec::text_scoring::contains_phrase(&expected, phrase) })
        );
        assert_eq!(analysis.counts.get("alpha"), Some(&2));

        // The old join inserts a separator, so it never manufactures the
        // cross-field CJK bigram `京大`.
        let contiguous_cjk = vec![strings(&["東京", "京大", "大学"])];
        let plan = Bm25PhrasePlan::new(&contiguous_cjk);
        assert!(
            !analyse_bm25_document(Default::default(), &document, &props, usize::MAX, &plan)
                .unwrap()
                .unwrap()
                .phrases_match
        );
    }

    #[test]
    fn document_limit_fails_before_tokenization() {
        let document = document("1234", "5678");
        let error = visit_bm25_document(
            Default::default(),
            &document,
            &strings(&["body", "title"]),
            7,
            |_| -> Result<(), ExecError> { panic!("an oversized document must not emit a token") },
        )
        .unwrap_err();
        assert!(matches!(
            error,
            ExecError::Storage(namidb_storage::Error::SearchDocumentLimitExceeded {
                operation: "exact full-text fallback",
                document_bytes: 8,
                limit_bytes: 7,
            })
        ));
    }
}

#[derive(Debug)]
struct Bm25SearchArgs {
    label: String,
    props: Vec<String>,
    query: String,
    k: Option<usize>,
    filter: Option<RuntimeValue>,
}

/// Resolve `search.bm25` options from its single required map argument:
/// `{label, query, text_property | text_properties, k?, filter?}`.
/// Every option `search.bm25` reads.
const BM25_OPTION_KEYS: &[&str] = &[
    "label",
    "query",
    "text_property",
    "text_properties",
    "k",
    "filter",
];

fn bm25_search_args(args: &[Expression], params: &Params) -> Result<Bm25SearchArgs, ExecError> {
    let map = match args {
        [arg] => match evaluate(arg, &Row::new(), params)? {
            RuntimeValue::Map(m) => m,
            _ => {
                return Err(proc_unsupported(
                    "search.bm25 expects a single map argument, e.g. \
                     {label: 'Note', text_property: 'body', query: $q}",
                ));
            }
        },
        _ => {
            return Err(proc_unsupported(
                "search.bm25 requires one map argument, e.g. \
                 {label: 'Note', text_property: 'body', query: $q}",
            ));
        }
    };

    // A typo like `qurey` or `filtre` must fail the call, never run with a
    // default (an ignored `filter` would silently widen the result).
    reject_unknown_keys("search.bm25", &map, BM25_OPTION_KEYS)?;

    let want_str = |v: &RuntimeValue| match v {
        RuntimeValue::String(s) => Some(s.clone()),
        _ => None,
    };

    let label = map
        .get("label")
        .and_then(want_str)
        .ok_or_else(|| proc_unsupported("search.bm25 requires a `label` string"))?;
    let query = map
        .get("query")
        .and_then(want_str)
        .ok_or_else(|| proc_unsupported("search.bm25 requires a `query` string"))?;

    // Either a single `text_property` or a list `text_properties`, not both.
    if map.contains_key("text_properties") && map.contains_key("text_property") {
        return Err(proc_unsupported(
            "search.bm25 takes either `text_property` or `text_properties`, not both",
        ));
    }
    let props: Vec<String> = match (map.get("text_properties"), map.get("text_property")) {
        (Some(RuntimeValue::List(items)), _) => {
            let mut out = Vec::with_capacity(items.len());
            for it in items {
                match want_str(it) {
                    Some(s) => out.push(s),
                    None => {
                        return Err(proc_unsupported(
                            "search.bm25 `text_properties` must be a list of strings",
                        ));
                    }
                }
            }
            if out.is_empty() {
                return Err(proc_unsupported(
                    "search.bm25 `text_properties` must be non-empty",
                ));
            }
            out
        }
        (Some(_), _) => {
            return Err(proc_unsupported(
                "search.bm25 `text_properties` must be a list of strings",
            ));
        }
        (None, Some(v)) => match want_str(v) {
            Some(s) => vec![s],
            None => {
                return Err(proc_unsupported(
                    "search.bm25 `text_property` must be a string",
                ));
            }
        },
        (None, None) => {
            return Err(proc_unsupported(
                "search.bm25 requires `text_property` (string) or `text_properties` (list)",
            ));
        }
    };

    let k =
        match map.get("k") {
            None => None,
            Some(v) => Some(as_usize(v).ok_or_else(|| {
                proc_unsupported("search.bm25 `k` must be a non-negative integer")
            })?),
        };

    Ok(Bm25SearchArgs {
        label,
        props,
        query,
        k,
        filter: map.get("filter").cloned(),
    })
}

/// Single required map argument for a procedure: `CALL proc({...})`.
fn proc_single_map(
    args: &[Expression],
    params: &Params,
    proc: &str,
    allowed_keys: &[&str],
) -> Result<std::collections::BTreeMap<String, RuntimeValue>, ExecError> {
    let map = match args {
        [arg] => match evaluate(arg, &Row::new(), params)? {
            RuntimeValue::Map(m) => m,
            _ => {
                return Err(proc_unsupported(format!(
                    "{proc} expects a single map argument"
                )))
            }
        },
        _ => {
            return Err(proc_unsupported(format!(
                "{proc} requires one map argument"
            )))
        }
    };
    // A typo like `filtre` or `Filter` must not silently run UNFILTERED —
    // that is a data-exposure hazard, not a convenience. Reject any key the
    // procedure will not read.
    reject_unknown_keys(proc, &map, allowed_keys)?;
    Ok(map)
}

/// Fail a procedure call whose option map has a key outside `allowed_keys`.
fn reject_unknown_keys(
    proc: &str,
    map: &std::collections::BTreeMap<String, RuntimeValue>,
    allowed_keys: &[&str],
) -> Result<(), ExecError> {
    if let Some(unknown) = map.keys().find(|key| !allowed_keys.contains(&key.as_str())) {
        return Err(proc_unsupported(format!(
            "{proc} does not recognise the option `{unknown}`; allowed options: {}",
            allowed_keys.join(", ")
        )));
    }
    Ok(())
}

/// A map value as an owned `String`, or `None` if it is not a string.
fn proc_str(v: &RuntimeValue) -> Option<String> {
    match v {
        RuntimeValue::String(s) => Some(s.clone()),
        _ => None,
    }
}

/// Coerce a map value into an f32 query vector: a `vector()`/int8 vector, or a
/// Cypher list of numbers.
fn runtime_to_f32_vec(v: &RuntimeValue) -> Option<Vec<f32>> {
    match v {
        RuntimeValue::Vector(x) => Some(x.clone()),
        RuntimeValue::Vector8 { codes, scale } => {
            Some(codes.iter().map(|&c| c as f32 * *scale).collect())
        }
        RuntimeValue::List(items) => {
            let mut out = Vec::with_capacity(items.len());
            for it in items {
                match it {
                    RuntimeValue::Float(f) => out.push(*f as f32),
                    RuntimeValue::Integer(n) => out.push(*n as f32),
                    _ => return None,
                }
            }
            Some(out)
        }
        _ => None,
    }
}

/// Parse an optional `metric` map value into a [`VectorDistance`] (default cosine).
fn proc_metric(
    v: Option<&RuntimeValue>,
) -> Result<crate::plan::logical::VectorDistance, ExecError> {
    use crate::plan::logical::VectorDistance;
    match v {
        None => Ok(VectorDistance::Cosine),
        Some(RuntimeValue::String(s)) => match s.to_ascii_lowercase().as_str() {
            "cosine" => Ok(VectorDistance::Cosine),
            "dot" | "dot_product" => Ok(VectorDistance::Dot),
            "euclidean" | "l2" => Ok(VectorDistance::Euclidean),
            other => Err(proc_unsupported(format!(
                "unknown metric `{other}` (cosine|dot|euclidean)"
            ))),
        },
        Some(_) => Err(proc_unsupported("`metric` must be a string")),
    }
}

/// Map storage `VectorMetric` (from a registered index descriptor) to the
/// engine's `VectorDistance`.
fn storage_metric_to_distance(
    m: namidb_storage::manifest::VectorMetric,
) -> crate::plan::logical::VectorDistance {
    use crate::plan::logical::VectorDistance;
    use namidb_storage::manifest::VectorMetric;
    match m {
        VectorMetric::Cosine => VectorDistance::Cosine,
        VectorMetric::Dot => VectorDistance::Dot,
        VectorMetric::Euclidean => VectorDistance::Euclidean,
    }
}

/// Extract `(NodeId, score)` from `vector_search_rows` / procedure rows (bound to
/// `node` + `score`), for fusion.
fn rows_to_id_score(rows: &[Row]) -> Vec<(NodeId, f64)> {
    rows.iter()
        .filter_map(|r| {
            let id = match r.get("node") {
                Some(RuntimeValue::Node(n)) => n.id,
                _ => return None,
            };
            let score = match r.get("score") {
                Some(RuntimeValue::Float(f)) => *f,
                Some(RuntimeValue::Integer(i)) => *i as f64,
                _ => return None,
            };
            Some((id, score))
        })
        .collect()
}

/// Wrap an [`ExpressionKind`](crate::parser::ast::ExpressionKind) into an
/// [`Expression`] at a synthetic span (the predicate is engine-built, not parsed).
fn mk_filter_expr(kind: crate::parser::ast::ExpressionKind, sp: SourceSpan) -> Expression {
    Expression { kind, span: sp }
}

/// `alias.key` property-access expression over the bound node binding.
fn proc_prop_access(alias: &str, key: &str, sp: SourceSpan) -> Expression {
    use crate::parser::ast::{ExpressionKind, Identifier, PropertyAccess};
    let target = mk_filter_expr(ExpressionKind::Variable(Identifier::new(alias, sp)), sp);
    mk_filter_expr(
        ExpressionKind::Property(Box::new(PropertyAccess {
            target,
            key: Identifier::new(key, sp),
            span: sp,
        })),
        sp,
    )
}

/// Convert a `filter` operand [`RuntimeValue`] into a literal/list [`Expression`].
fn proc_value_expr(v: &RuntimeValue, sp: SourceSpan) -> Result<Expression, ExecError> {
    use crate::parser::ast::{ExpressionKind, Literal};
    let kind = match v {
        // A null comparison is 3VL-undefined (never true), so `filter: {k: null}`
        // would silently match zero rows. The filter DSL has no IS NULL operator,
        // so reject null outright rather than produce a useless empty result.
        RuntimeValue::Null => {
            return Err(proc_unsupported(
                "`filter` values cannot be null (a null comparison matches no rows); \
                 omit the key instead",
            ))
        }
        RuntimeValue::Bool(b) => ExpressionKind::Literal(Literal::Boolean(*b)),
        RuntimeValue::Integer(n) => ExpressionKind::Literal(Literal::Integer(*n)),
        RuntimeValue::Float(f) => ExpressionKind::Literal(Literal::Float(*f)),
        RuntimeValue::String(s) => ExpressionKind::Literal(Literal::String(s.clone())),
        RuntimeValue::List(items) => {
            let mut out = Vec::with_capacity(items.len());
            for it in items {
                out.push(proc_value_expr(it, sp)?);
            }
            ExpressionKind::List(out)
        }
        _ => {
            return Err(proc_unsupported(
                "`filter` values must be scalars (string/number/bool) or lists of them",
            ))
        }
    };
    Ok(mk_filter_expr(kind, sp))
}

/// One `filter` term: a `{ op: value }` map → the matching comparison, else a
/// bare scalar → equality. Operators: `eq`, `ne`, `gt`, `gte`, `lt`, `lte`, `in`.
fn proc_filter_term(
    alias: &str,
    key: &str,
    val: &RuntimeValue,
    sp: SourceSpan,
) -> Result<Expression, ExecError> {
    use crate::parser::ast::{BinaryOp, ExpressionKind};
    match val {
        // `{ op: value, … }` condition map → each operator AND-combined (so a
        // range is `{ gte: 10, lt: 100 }`). `in` works here too when the filter
        // arrives via a `$param` (runtime map keys are plain strings, not parsed).
        RuntimeValue::Map(opmap) => {
            if opmap.is_empty() {
                return Err(proc_unsupported(format!(
                    "`filter` `{key}`: a condition map needs at least one operator \
                     (eq|ne|gt|gte|lt|lte|in)"
                )));
            }
            let mut acc: Option<Expression> = None;
            for (op, operand) in opmap {
                let term = proc_filter_op(alias, key, op, operand, sp)?;
                acc = Some(match acc {
                    None => term,
                    Some(prev) => mk_filter_expr(
                        ExpressionKind::Binary {
                            op: BinaryOp::And,
                            left: Box::new(prev),
                            right: Box::new(term),
                        },
                        sp,
                    ),
                });
            }
            Ok(acc.expect("non-empty condition map"))
        }
        // A bare list → membership (`tenant_id: ['a', 'b']` ⇒ `n.tenant_id IN […]`).
        // Shorthand for `{ in: [...] }`.
        RuntimeValue::List(_) => {
            let list = proc_value_expr(val, sp)?;
            Ok(mk_filter_expr(
                ExpressionKind::In {
                    item: Box::new(proc_prop_access(alias, key, sp)),
                    list: Box::new(list),
                },
                sp,
            ))
        }
        // A bare scalar → equality.
        _ => {
            let rhs = proc_value_expr(val, sp)?;
            Ok(mk_filter_expr(
                ExpressionKind::Binary {
                    op: BinaryOp::Eq,
                    left: Box::new(proc_prop_access(alias, key, sp)),
                    right: Box::new(rhs),
                },
                sp,
            ))
        }
    }
}

/// One `prop op operand` predicate inside a condition map.
fn proc_filter_op(
    alias: &str,
    key: &str,
    op: &str,
    operand: &RuntimeValue,
    sp: SourceSpan,
) -> Result<Expression, ExecError> {
    use crate::parser::ast::{BinaryOp, ExpressionKind};
    let prop = proc_prop_access(alias, key, sp);
    if op.eq_ignore_ascii_case("in") {
        if !matches!(operand, RuntimeValue::List(_)) {
            return Err(proc_unsupported(format!(
                "`filter` `{key}.in` must be a list"
            )));
        }
        let list = proc_value_expr(operand, sp)?;
        return Ok(mk_filter_expr(
            ExpressionKind::In {
                item: Box::new(prop),
                list: Box::new(list),
            },
            sp,
        ));
    }
    let binop = match op.to_ascii_lowercase().as_str() {
        "eq" => BinaryOp::Eq,
        "ne" => BinaryOp::Ne,
        "gt" => BinaryOp::Gt,
        "gte" => BinaryOp::Ge,
        "lt" => BinaryOp::Lt,
        "lte" => BinaryOp::Le,
        other => {
            return Err(proc_unsupported(format!(
                "`filter` `{key}`: unknown operator `{other}` (eq|ne|gt|gte|lt|lte|in)"
            )))
        }
    };
    let rhs = proc_value_expr(operand, sp)?;
    Ok(mk_filter_expr(
        ExpressionKind::Binary {
            op: binop,
            left: Box::new(prop),
            right: Box::new(rhs),
        },
        sp,
    ))
}

/// Build a `post_filter` [`Expression`] from a procedure `filter` map argument so
/// the KNN procedures get the SAME index over-fetch + flat-scan fallback the
/// natural `MATCH … WHERE` form gets — instead of post-filtering an already
/// truncated top-k (which can starve a sparse tenant in a shared index to zero
/// results). Built against the bound node `alias` and handed to
/// [`vector_search_rows`] as its `post_filter`.
///
/// Shape (Qdrant-like; keys AND-combine):
/// - `{ tenant_id: "t1", status: "active" }` → `n.tenant_id = "t1" AND n.status = "active"`
/// - `{ tier: [1, 2, 3] }`                    → `n.tier IN [1, 2, 3]` (a list value ⇒ membership)
/// - `{ score: { gte: 0.5 }, region: { ne: "eu" } }` → `n.score >= 0.5 AND n.region <> "eu"`
///
/// A scalar value ⇒ equality, a list value ⇒ `IN`, a `{ op: value }` map ⇒ the
/// AND of its operators (`eq|ne|gt|gte|lt|lte|in`), inline or from a `$param`.
fn proc_filter_expr(filter: &RuntimeValue, alias: &str) -> Result<Expression, ExecError> {
    use crate::parser::ast::{BinaryOp, ExpressionKind};
    let map = match filter {
        RuntimeValue::Map(m) => m,
        _ => {
            return Err(proc_unsupported(
                "`filter` must be a map of property → value or { op: value }",
            ))
        }
    };
    if map.is_empty() {
        return Err(proc_unsupported("`filter` must not be empty"));
    }
    let sp = SourceSpan::point(0);
    let mut conj: Option<Expression> = None;
    for (key, val) in map {
        let term = proc_filter_term(alias, key, val, sp)?;
        conj = Some(match conj {
            None => term,
            Some(acc) => mk_filter_expr(
                ExpressionKind::Binary {
                    op: BinaryOp::And,
                    left: Box::new(acc),
                    right: Box::new(term),
                },
                sp,
            ),
        });
    }
    Ok(conj.expect("a non-empty filter map yields at least one term"))
}

/// Parse an optional `filter` map value into a `post_filter` over the `node`
/// binding (shared by the vector / hybrid / queryNodes procedures).
fn proc_opt_filter(v: Option<&RuntimeValue>) -> Result<Option<Expression>, ExecError> {
    match v {
        None => Ok(None),
        Some(f) => Ok(Some(proc_filter_expr(f, "node")?)),
    }
}

/// Convert a procedure-filter scalar into the storage equality-index value.
///
/// Keep this intentionally narrower than the general runtime value conversion:
/// the native prefilter currently accepts String/Bool only. Cypher numeric
/// equality deliberately crosses I64/F64 (`1 = 1.0`), while the typed sidecar
/// keeps those encodings distinct; using just one posting would be an unsafe
/// subset. Numeric filters therefore retain the residual widening/fallback
/// path until a dual-encoding probe is available.
fn proc_filter_core_scalar(value: &RuntimeValue) -> Option<CoreValue> {
    match value {
        RuntimeValue::Bool(v) => Some(CoreValue::Bool(*v)),
        RuntimeValue::String(v) => Some(CoreValue::Str(v.clone())),
        _ => None,
    }
}

/// Equality/IN groups extractable from one property condition.
///
/// The outer vector is conjunctive and each inner vector is an OR-list. Thus
/// `{eq: 3, in: [2, 3]}` yields `[[3], [2, 3]]`. Range/negative operators stay
/// as residual expressions; using any indexed equality conjunct still gives a
/// safe eligibility *superset* for the complete predicate.
fn proc_filter_index_groups(condition: &RuntimeValue) -> Vec<Vec<CoreValue>> {
    let alternatives = |value: &RuntimeValue| match value {
        RuntimeValue::List(items) => items
            .iter()
            .map(proc_filter_core_scalar)
            .collect::<Option<Vec<_>>>(),
        scalar => proc_filter_core_scalar(scalar).map(|v| vec![v]),
    };
    match condition {
        RuntimeValue::Map(ops) => ops
            .iter()
            .filter_map(|(op, value)| {
                if op.eq_ignore_ascii_case("eq") {
                    // `eq` preserves ordinary Cypher value equality. In
                    // particular, `{eq: ['a', 'b']}` compares a list-valued
                    // property with that list; it is NOT membership. Treating
                    // it as an OR posting would exclude a runtime List stored
                    // under a schemaless/mixed String declaration before the
                    // residual predicate can confirm it.
                    proc_filter_core_scalar(value).map(|value| vec![value])
                } else if op.eq_ignore_ascii_case("in") {
                    alternatives(value)
                } else {
                    None
                }
            })
            .collect(),
        other => alternatives(other).into_iter().collect(),
    }
}

#[cfg(feature = "vector-index")]
const DEFAULT_VECTOR_FILTER_ID_CANDIDATE_CAP: usize = 8_192;

#[cfg(feature = "vector-index")]
fn vector_filter_id_candidate_cap() -> usize {
    std::env::var("NAMIDB_VECTOR_FILTER_ID_CANDIDATE_CAP")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(DEFAULT_VECTOR_FILTER_ID_CANDIDATE_CAP)
}

/// Native filter plan carried to the decoded `.vg`.
///
/// `groups` are compact typed values, never a corpus-sized NodeId set.
#[derive(Debug, Default)]
struct ProcVectorPrefilter {
    groups: Vec<(String, Vec<CoreValue>)>,
}

/// Extract String/Bool equality/IN groups for ordinal postings.
///
/// This phase intentionally performs no storage read. The decoded `.vg` gets
/// first refusal; only `Unsupported` lazily opens equality sidecars for a
/// bounded legacy/high-cardinality fallback.
fn proc_vector_prefilter(filter: Option<&RuntimeValue>) -> ProcVectorPrefilter {
    let Some(RuntimeValue::Map(properties)) = filter else {
        return ProcVectorPrefilter::default();
    };
    let mut plan = ProcVectorPrefilter::default();
    for (property, condition) in properties {
        for alternatives in proc_filter_index_groups(condition) {
            plan.groups.push((property.clone(), alternatives.clone()));
        }
    }
    plan
}

/// Extract native posting groups from a natural Cypher predicate.
///
/// Only conjunctions of `alias.property = <literal-or-param>` and
/// `alias.property IN <literal-or-param-list>` participate. String/Bool are the
/// only lossless sidecar encodings; mixed or numeric alternatives stay purely
/// residual because Cypher numeric equality crosses integer/float encodings.
/// The full predicate is always evaluated after hydration, so this plan is only
/// an eligibility superset and cannot change query semantics.
fn natural_vector_prefilter(
    filter: &Expression,
    alias: &str,
    params: &Params,
) -> ProcVectorPrefilter {
    use crate::parser::ast::BinaryOp;

    fn static_value(expr: &Expression, params: &Params) -> Option<RuntimeValue> {
        let is_static = match &expr.kind {
            ExpressionKind::Literal(_) | ExpressionKind::Parameter(_) => true,
            ExpressionKind::List(items) => items.iter().all(|item| {
                matches!(
                    &item.kind,
                    ExpressionKind::Literal(_) | ExpressionKind::Parameter(_)
                )
            }),
            _ => false,
        };
        is_static
            .then(|| evaluate(expr, &Row::new(), params).ok())
            .flatten()
    }

    fn property_on_alias<'a>(expr: &'a Expression, alias: &str) -> Option<&'a str> {
        let ExpressionKind::Property(access) = &expr.kind else {
            return None;
        };
        let ExpressionKind::Variable(target) = &access.target.kind else {
            return None;
        };
        (target.name == alias).then_some(access.key.name.as_str())
    }

    fn collect(
        expr: &Expression,
        alias: &str,
        params: &Params,
        groups: &mut Vec<(String, Vec<CoreValue>)>,
    ) {
        match &expr.kind {
            ExpressionKind::Binary {
                op: BinaryOp::And,
                left,
                right,
            } => {
                collect(left, alias, params, groups);
                collect(right, alias, params, groups);
            }
            ExpressionKind::Binary {
                op: BinaryOp::Eq,
                left,
                right,
            } => {
                let candidate = property_on_alias(left, alias)
                    .map(|property| (property, right.as_ref()))
                    .or_else(|| {
                        property_on_alias(right, alias).map(|property| (property, left.as_ref()))
                    });
                let Some((property, value_expr)) = candidate else {
                    return;
                };
                let Some(value) = static_value(value_expr, params)
                    .as_ref()
                    .and_then(proc_filter_core_scalar)
                else {
                    return;
                };
                groups.push((property.to_string(), vec![value]));
            }
            ExpressionKind::In { item, list } => {
                let Some(property) = property_on_alias(item, alias) else {
                    return;
                };
                let Some(RuntimeValue::List(values)) = static_value(list, params) else {
                    return;
                };
                let Some(alternatives) = values
                    .iter()
                    .map(proc_filter_core_scalar)
                    .collect::<Option<Vec<_>>>()
                else {
                    return;
                };
                groups.push((property.to_string(), alternatives));
            }
            _ => {}
        }
    }

    let mut plan = ProcVectorPrefilter::default();
    collect(filter, alias, params, &mut plan.groups);
    plan
}

/// Lazily resolve a small, complete sidecar eligibility set when `.vg` could
/// apply none of the groups. The capped storage probe rejects an oversized
/// posting before candidate hydration.
#[cfg(feature = "vector-index")]
async fn resolve_capped_filter_eligibility(
    snapshot: &Snapshot<'_>,
    label: &str,
    groups: &[(String, Vec<CoreValue>)],
) -> Result<Option<BTreeSet<NodeId>>, ExecError> {
    let candidate_cap = vector_filter_id_candidate_cap();
    if candidate_cap == 0 {
        return Ok(None);
    }
    let mut eligibility: Option<BTreeSet<NodeId>> = None;
    for (property, alternatives) in groups {
        if alternatives.is_empty() {
            return Ok(Some(BTreeSet::new()));
        }
        let mut group = BTreeSet::new();
        let mut complete = true;
        for value in alternatives {
            // A smaller remaining cap is conservative if alternatives overlap:
            // declining this optimization is safe; a partial set is not.
            let remaining = candidate_cap.saturating_sub(group.len());
            match snapshot
                .indexed_node_ids_by_property_value_capped(label, property, value, remaining)
                .await?
            {
                Some(ids) => {
                    group.extend(ids);
                    if group.len() > candidate_cap {
                        complete = false;
                        break;
                    }
                }
                None => {
                    complete = false;
                    break;
                }
            }
        }
        if !complete {
            continue;
        }
        eligibility = Some(match eligibility {
            None => group,
            Some(current) => current.intersection(&group).copied().collect(),
        });
        if eligibility.as_ref().is_some_and(BTreeSet::is_empty) {
            return Ok(eligibility);
        }
    }
    Ok(eligibility)
}

/// `CALL search.vector({label, property, query, k?, ef?, metric?, filter?}) YIELD
/// node, score` — vector KNN served from the Vamana index (or the exact flat
/// scan), with a tunable `ef` beam width (recall vs latency) and an optional
/// `filter`. Indexed scalar equality/IN conjuncts become a native `.vg`
/// eligibility set applied before `k`; residual predicates retain adaptive
/// widening + the exact fallback. The ergonomic, EXPLAIN-free counterpart to
/// the optimizer's KNN rewrite.
async fn vector_search_procedure(
    args: &[Expression],
    yield_items: &[(String, String)],
    hints: &ProcedureHints<'_>,
    snapshot: &Snapshot<'_>,
    params: &Params,
) -> Result<Vec<Row>, ExecError> {
    // `search.vector(indexName, k, queryVector [, {ef, filter}])` is the
    // positional form of `db.index.vector.queryNodes`.
    if args.len() >= 2 {
        return db_index_vector_call("search.vector", args, yield_items, hints, snapshot, params)
            .await;
    }
    let map = match args {
        [arg] => match evaluate(arg, &Row::new(), params)? {
            RuntimeValue::Map(m) => m,
            _ => {
                return Err(proc_unsupported(format!(
                    "search.vector expects a map argument; {SEARCH_VECTOR_SIGNATURE}"
                )))
            }
        },
        _ => {
            return Err(proc_unsupported(format!(
                "search.vector needs arguments; {SEARCH_VECTOR_SIGNATURE}"
            )))
        }
    };
    reject_unknown_vector_keys(&map)?;
    let (label, property, index_metric) = match map.get("index") {
        Some(value) => {
            let index_name = proc_str(value)
                .ok_or_else(|| proc_unsupported("search.vector `index` must be a string"))?;
            let (label, property, metric) = resolve_vector_index(snapshot, &index_name)?;
            // `label`/`property` next to `index` must name the same index.
            for (key, expected) in [("label", &label), ("property", &property)] {
                if let Some(given) = map.get(key) {
                    if proc_str(given).as_ref() != Some(expected) {
                        return Err(proc_unsupported(format!(
                            "search.vector: index `{index_name}` is on {label}.{property}, \
                             which the `{key}` option contradicts; pass either `index` or \
                             `label` and `property`"
                        )));
                    }
                }
            }
            (label, property, Some(metric))
        }
        None => {
            let label = map.get("label").and_then(proc_str).ok_or_else(|| {
                proc_unsupported(format!(
                    "search.vector requires a `label` string (or an `index` name); \
                     {SEARCH_VECTOR_SIGNATURE}"
                ))
            })?;
            let property = map.get("property").and_then(proc_str).ok_or_else(|| {
                proc_unsupported(format!(
                    "search.vector requires a `property` string (or an `index` name); \
                     {SEARCH_VECTOR_SIGNATURE}"
                ))
            })?;
            (label, property, None)
        }
    };
    let qv = map
        .get("query")
        .and_then(runtime_to_f32_vec)
        .ok_or_else(|| {
            proc_unsupported("search.vector requires a `query` vector (list or vector())")
        })?;
    let k = match map.get("k") {
        None => 10,
        Some(v) => as_usize(v)
            .ok_or_else(|| proc_unsupported("search.vector `k` must be a non-negative integer"))?,
    };
    let ef = match map.get("ef") {
        None => None,
        Some(v) => Some(as_usize(v).ok_or_else(|| {
            proc_unsupported("search.vector `ef` must be a non-negative integer")
        })?),
    };
    // An index named by `index` scores with its own metric unless the call
    // asks for another one.
    let distance = match (map.get("metric"), index_metric) {
        (None, Some(metric)) => metric,
        (given, _) => proc_metric(given)?,
    };
    let pf = proc_opt_filter(map.get("filter"))?;
    let prefilter = proc_vector_prefilter(map.get("filter"));
    let projection = effective_node_projection(hints.node_projection);

    let q = RuntimeValue::Vector(qv);
    let mut materialize = vector_materialization(&projection);
    let rows = loop {
        let rows = vector_search_rows(
            snapshot,
            Some(&label),
            "node",
            &property,
            &q,
            SourceSpan::point(0),
            k,
            distance,
            "score",
            pf.as_ref(),
            Some(&prefilter),
            ef,
            params,
            materialize,
        )
        .await?;
        match bind_vector_nodes(snapshot, &label, rows, &projection).await? {
            Some(rows) => break rows,
            // A hit vanished between ranking and binding: rank again with
            // whole nodes, which refills `k` past it (3.5.4 semantics).
            None => materialize = VectorRowMaterialization::WholeNode,
        }
    };
    let raw: Vec<Vec<RuntimeValue>> = rows
        .into_iter()
        .map(|r| {
            vec![
                r.get("node").cloned().unwrap_or(RuntimeValue::Null),
                r.get("score").cloned().unwrap_or(RuntimeValue::Null),
            ]
        })
        .collect();
    project_proc_rows("search.vector", &["node", "score"], raw, yield_items)
}

/// `CALL db.index.vector.queryNodes(indexName, k, queryVector [, {ef, filter}])
/// YIELD node, score` — Neo4j-compatible vector KNN. Resolves the index by NAME
/// (its descriptor supplies the label, property, and metric), then serves it
/// through the same path as `search.vector`. The optional 4th map may carry an
/// `ef` beam width and/or the same native/residual `filter`.
async fn db_index_vector_procedure(
    name: &str,
    args: &[Expression],
    yield_items: &[(String, String)],
    hints: &ProcedureHints<'_>,
    snapshot: &Snapshot<'_>,
    params: &Params,
) -> Result<Vec<Row>, ExecError> {
    if name != "queryNodes" {
        return Err(proc_unsupported(format!(
            "unknown procedure `db.index.vector.{name}` (supported: queryNodes)"
        )));
    }
    db_index_vector_call(
        "db.index.vector.queryNodes",
        args,
        yield_items,
        hints,
        snapshot,
        params,
    )
    .await
}

/// The signatures `search.vector` accepts, quoted by its errors.
const SEARCH_VECTOR_SIGNATURE: &str = "use search.vector({label: 'L', property: 'p', \
     query: $vector, k: 10}), search.vector({index: 'name', query: $vector, k: 10}) \
     (options: ef, metric, filter), or search.vector('index name', 10, $vector \
     [, {ef: 64, filter: {...}}])";

/// Options of the map form of `search.vector`.
const SEARCH_VECTOR_OPTIONS: &[&str] = &[
    "index", "label", "property", "query", "k", "ef", "metric", "filter",
];

/// Reject an unknown `search.vector` option, naming the option a common
/// spelling from other vector APIs means.
fn reject_unknown_vector_keys(
    map: &std::collections::BTreeMap<String, RuntimeValue>,
) -> Result<(), ExecError> {
    let Some(unknown) = map
        .keys()
        .find(|key| !SEARCH_VECTOR_OPTIONS.contains(&key.as_str()))
    else {
        return Ok(());
    };
    let hint = match unknown.to_ascii_lowercase().as_str() {
        "vector" | "embedding" | "query_vector" | "queryvector" => " (did you mean `query`?)",
        "top_k" | "topk" | "limit" | "n" | "size" => " (did you mean `k`?)",
        "index_name" | "indexname" | "name" => " (did you mean `index`?)",
        "where" | "filters" | "prefilter" => " (did you mean `filter`?)",
        "similarity" | "distance" | "similarity_function" => " (did you mean `metric`?)",
        _ => "",
    };
    Err(proc_unsupported(format!(
        "search.vector does not recognise the option `{unknown}`{hint}; allowed options: {}; \
         {SEARCH_VECTOR_SIGNATURE}",
        SEARCH_VECTOR_OPTIONS.join(", ")
    )))
}

/// A vector index by name: `(label, property, metric)`.
fn resolve_vector_index(
    snapshot: &Snapshot<'_>,
    index_name: &str,
) -> Result<(String, String, crate::plan::logical::VectorDistance), ExecError> {
    let indexes = &snapshot.manifest().manifest.vector_indexes;
    if let Some(d) = indexes.iter().find(|d| d.name == index_name) {
        return Ok((
            d.label.clone(),
            d.property.clone(),
            storage_metric_to_distance(d.metric),
        ));
    }
    let mut names: Vec<&str> = indexes.iter().map(|d| d.name.as_str()).collect();
    names.sort_unstable();
    names.dedup();
    Err(proc_unsupported(if names.is_empty() {
        format!("no vector index named `{index_name}` (this database has no vector index)")
    } else {
        format!(
            "no vector index named `{index_name}` (vector indexes: {})",
            names.join(", ")
        )
    }))
}

/// `queryNodes(indexName, k, queryVector [, {ef, filter}])`, shared by
/// `db.index.vector.queryNodes` and the positional `search.vector`.
async fn db_index_vector_call(
    proc: &str,
    args: &[Expression],
    yield_items: &[(String, String)],
    hints: &ProcedureHints<'_>,
    snapshot: &Snapshot<'_>,
    params: &Params,
) -> Result<Vec<Row>, ExecError> {
    let signature = format!("{proc}(indexName, k, queryVector [, {{ef: 64, filter: {{...}}}}])");
    if !(3..=4).contains(&args.len()) {
        return Err(proc_unsupported(if proc == "search.vector" {
            format!(
                "search.vector takes one map or three/four arguments; {SEARCH_VECTOR_SIGNATURE}"
            )
        } else {
            format!("expected {signature}")
        }));
    }
    let index_name = match evaluate(&args[0], &Row::new(), params)? {
        RuntimeValue::String(s) => s,
        _ => {
            return Err(proc_unsupported(format!(
                "{proc}: the first argument (indexName) must be a string; expected {signature}"
            )))
        }
    };
    let k = as_usize(&evaluate(&args[1], &Row::new(), params)?).ok_or_else(|| {
        proc_unsupported(format!(
            "{proc}: the second argument (k) must be a non-negative integer; expected {signature}"
        ))
    })?;
    let qv = runtime_to_f32_vec(&evaluate(&args[2], &Row::new(), params)?).ok_or_else(|| {
        proc_unsupported(format!(
            "{proc}: the third argument (queryVector) must be a list of numbers or vector(); \
             expected {signature}"
        ))
    })?;
    // The optional 4th map carries `ef` (beam width) and/or `filter`. Preserve
    // the runtime map as well as its residual expression: equality/IN terms
    // can be resolved through typed metadata postings after the index name
    // supplies the label.
    let (ef, pf, filter_value) = match args.get(3) {
        None => (None, None, None),
        Some(a) => match evaluate(a, &Row::new(), params)? {
            RuntimeValue::Map(m) => {
                // A misspelt `filter` must not run unfiltered.
                reject_unknown_keys(proc, &m, &["ef", "filter"])?;
                let ef = match m.get("ef") {
                    Some(value) => Some(as_usize(value).ok_or_else(|| {
                        proc_unsupported(format!(
                            "{proc} option `ef` must be a non-negative integer"
                        ))
                    })?),
                    None => None,
                };
                let pf = proc_opt_filter(m.get("filter"))?;
                let filter_value = m.get("filter").cloned();
                (ef, pf, filter_value)
            }
            _ => {
                return Err(proc_unsupported(format!(
                    "{proc}: the optional fourth argument must be a map; expected {signature}"
                )));
            }
        },
    };

    let (label, property, distance) = resolve_vector_index(snapshot, &index_name)?;
    let prefilter = proc_vector_prefilter(filter_value.as_ref());
    let projection = effective_node_projection(hints.node_projection);

    let q = RuntimeValue::Vector(qv);
    let mut materialize = vector_materialization(&projection);
    let rows = loop {
        let rows = vector_search_rows(
            snapshot,
            Some(&label),
            "node",
            &property,
            &q,
            SourceSpan::point(0),
            k,
            distance,
            "score",
            pf.as_ref(),
            Some(&prefilter),
            ef,
            params,
            materialize,
        )
        .await?;
        match bind_vector_nodes(snapshot, &label, rows, &projection).await? {
            Some(rows) => break rows,
            // A hit vanished between ranking and binding: rank again with
            // whole nodes, which refills `k` past it (3.5.4 semantics).
            None => materialize = VectorRowMaterialization::WholeNode,
        }
    };
    let raw: Vec<Vec<RuntimeValue>> = rows
        .into_iter()
        .map(|r| {
            vec![
                r.get("node").cloned().unwrap_or(RuntimeValue::Null),
                r.get("score").cloned().unwrap_or(RuntimeValue::Null),
            ]
        })
        .collect();
    project_proc_rows(proc, &["node", "score"], raw, yield_items)
}

/// Resolve the sparse leg's text properties from a `search.hybrid` map:
/// `text_properties` (non-empty list) or `text_property` (string).
fn hybrid_text_props(
    map: &std::collections::BTreeMap<String, RuntimeValue>,
) -> Result<Vec<String>, ExecError> {
    if map.contains_key("text_properties") && map.contains_key("text_property") {
        return Err(proc_unsupported(
            "search.hybrid takes either `text_property` or `text_properties`, not both",
        ));
    }
    match (map.get("text_properties"), map.get("text_property")) {
        (Some(RuntimeValue::List(items)), _) => {
            let mut out = Vec::with_capacity(items.len());
            for it in items {
                match proc_str(it) {
                    Some(s) => out.push(s),
                    None => {
                        return Err(proc_unsupported(
                            "search.hybrid `text_properties` must be a list of strings",
                        ))
                    }
                }
            }
            if out.is_empty() {
                return Err(proc_unsupported(
                    "search.hybrid `text_properties` must be non-empty",
                ));
            }
            Ok(out)
        }
        (Some(_), _) => Err(proc_unsupported(
            "search.hybrid `text_properties` must be a list of strings",
        )),
        (None, Some(v)) => proc_str(v)
            .map(|s| vec![s])
            .ok_or_else(|| proc_unsupported("search.hybrid `text_property` must be a string")),
        (None, None) => Err(proc_unsupported(
            "search.hybrid sparse leg requires `text_property` or `text_properties`",
        )),
    }
}

/// Default per-leg depth of `search.hybrid`.
///
/// RRF scores a document by its rank in each leg, so a document ranked low
/// in both legs cannot climb into the fused top `k`. On a 386k-document
/// corpus, against an `8k` depth: depth 40 kept the whole fused top-20 (as
/// did 20 and 100), depth `k` kept 0.9975 of the top-40 and 0.986 of the
/// top-200. `max(k, 40)` is the shallowest depth that met 0.98 at every
/// measured `k`, with margin at small `k`. Linear fusion min-max normalises
/// each leg over its own hits, so the depth moves every normalised score;
/// it needed `8k` for the same overlap and keeps it.
fn hybrid_default_depth(fusion_mode: &str, k: usize) -> usize {
    const RRF_MIN_DEPTH: usize = 40;
    const LINEAR_OVERFETCH: usize = 8;
    if fusion_mode == "linear" {
        k.saturating_mul(LINEAR_OVERFETCH).max(k)
    } else {
        k.max(RRF_MIN_DEPTH)
    }
}

/// Fewest fused candidates `search.hybrid` hydrates per batch: a filter that
/// rejects some of the first `k` then costs one more batch, not one per miss.
const HYBRID_HYDRATE_MIN_BATCH: usize = 16;

/// `CALL search.hybrid({label, query_text?, text_property(ies)?, query_vector?,
/// vector_property?, k?, depth?, k_dense?, k_sparse?, ef?, fusion?, rrf_k?, alpha?, metric?,
/// filter?}) YIELD node, score` — fuse a dense (vector KNN) and a sparse (BM25) retrieval into one
/// ranking. Default fusion is Reciprocal Rank Fusion (rank-based, needs no score
/// calibration across the two scales); `fusion: 'linear'` does a weighted
/// min-max blend (`alpha` on the dense leg). Each leg independently serves from
/// its index or falls back to its exact flat scan, so hybrid is
/// freshness-equivalent to running the two separately and fusing. At least one
/// leg must be configured.
async fn hybrid_search_procedure(
    args: &[Expression],
    yield_items: &[(String, String)],
    hints: &ProcedureHints<'_>,
    snapshot: &Snapshot<'_>,
    params: &Params,
) -> Result<Vec<Row>, ExecError> {
    use crate::exec::fusion;

    let map = proc_single_map(
        args,
        params,
        "search.hybrid",
        &[
            "label",
            "query_text",
            "text_property",
            "text_properties",
            "query_vector",
            "vector_property",
            "k",
            "k_dense",
            "k_sparse",
            "depth",
            "ef",
            "fusion",
            "rrf_k",
            "alpha",
            "metric",
            "filter",
        ],
    )?;
    let label = map
        .get("label")
        .and_then(proc_str)
        .ok_or_else(|| proc_unsupported("search.hybrid requires a `label` string"))?;
    let k = match map.get("k") {
        None => 10,
        Some(v) => as_usize(v)
            .ok_or_else(|| proc_unsupported("search.hybrid `k` must be a non-negative integer"))?,
    };
    let ef = match map.get("ef") {
        None => None,
        Some(v) => Some(as_usize(v).ok_or_else(|| {
            proc_unsupported("search.hybrid `ef` must be a non-negative integer")
        })?),
    };
    let distance = proc_metric(map.get("metric"))?;
    // Optional `filter`: applied to the dense leg as native typed eligibility
    // where possible plus a residual expression, AND to the fused output (so a
    // sparse-only BM25 hit that fails the predicate is dropped too).
    let pf = proc_opt_filter(map.get("filter"))?;
    let filter_properties: Vec<String> = match map.get("filter") {
        Some(RuntimeValue::Map(properties)) => properties.keys().cloned().collect(),
        _ => Vec::new(),
    };
    let prefilter = proc_vector_prefilter(map.get("filter"));
    // `fusion`: 'rrf' (default) or 'linear'. `alpha` is the linear blend's
    // weight on the dense (vector) leg, so it selects linear fusion when
    // `fusion` is omitted and contradicts an explicit 'rrf'; `rrf_k` is the
    // reciprocal-rank constant and only means something to RRF.
    let fusion_mode = match map.get("fusion") {
        None if map.contains_key("alpha") => "linear".to_string(),
        None => "rrf".to_string(),
        Some(value) => proc_str(value)
            .map(|mode| mode.to_ascii_lowercase())
            .ok_or_else(|| {
                proc_unsupported("search.hybrid `fusion` must be the string 'rrf' or 'linear'")
            })?,
    };
    match fusion_mode.as_str() {
        "rrf" if map.contains_key("alpha") => {
            return Err(proc_unsupported(
                "search.hybrid `alpha` weights the linear blend (alpha on the vector leg, \
                 1 - alpha on the BM25 leg) and cannot be combined with `fusion: 'rrf'`; \
                 use `fusion: 'linear', alpha: <0..1>` or drop `alpha`",
            ))
        }
        "linear" if map.contains_key("rrf_k") => {
            return Err(proc_unsupported(
                "search.hybrid `rrf_k` is the reciprocal-rank constant of `fusion: 'rrf'` \
                 and cannot be combined with `fusion: 'linear'`; use `alpha` to weight the \
                 linear blend",
            ))
        }
        "rrf" | "linear" => {}
        other => {
            return Err(proc_unsupported(format!(
                "search.hybrid `fusion` must be 'rrf' or 'linear', got '{other}'"
            )))
        }
    }
    // A present-but-wrong-type tuning value is an error, not a silent default.
    let opt_f64 = |key: &str| -> Result<Option<f64>, ExecError> {
        match map.get(key) {
            None => Ok(None),
            Some(v) => Ok(Some(as_f64(v).ok_or_else(|| {
                proc_unsupported(format!("search.hybrid `{key}` must be a number"))
            })?)),
        }
    };
    let opt_usize = |key: &str| -> Result<Option<usize>, ExecError> {
        match map.get(key) {
            None => Ok(None),
            Some(v) => Ok(Some(as_usize(v).ok_or_else(|| {
                proc_unsupported(format!(
                    "search.hybrid `{key}` must be a non-negative integer"
                ))
            })?)),
        }
    };
    let rrf_k = opt_f64("rrf_k")?.unwrap_or(fusion::DEFAULT_RRF_K);
    if rrf_k <= 0.0 {
        return Err(proc_unsupported("search.hybrid `rrf_k` must be > 0"));
    }
    let alpha = opt_f64("alpha")?.unwrap_or(0.5);
    if !(0.0..=1.0).contains(&alpha) {
        return Err(proc_unsupported(format!(
            "search.hybrid `alpha` must be a number in [0, 1] (the vector leg's weight in \
             `fusion: 'linear'`; 1 = vector only, 0 = BM25 only), got {alpha}"
        )));
    }
    // Per-leg depth: how many hits each leg retrieves before fusion. `depth`
    // sets both legs, `k_dense` / `k_sparse` set one; anything deeper than
    // the default only matters for the few documents ranked near the
    // fusion cutoff.
    let depth = match opt_usize("depth")? {
        Some(depth) => depth.max(k),
        None => hybrid_default_depth(&fusion_mode, k),
    };
    let k_dense = opt_usize("k_dense")?.unwrap_or(depth);
    let k_sparse = opt_usize("k_sparse")?.unwrap_or(depth);

    // A dense leg needs BOTH keys; supplying exactly one is a mistake, not a
    // silently-disabled leg.
    let has_qvec = map.contains_key("query_vector");
    let has_vprop = map.contains_key("vector_property");
    if has_qvec != has_vprop {
        return Err(proc_unsupported(
            "search.hybrid dense leg needs both `query_vector` and `vector_property`",
        ));
    }
    let dense_configured = has_qvec && has_vprop;
    let sparse_configured = map.contains_key("query_text");
    if !dense_configured && !sparse_configured {
        return Err(proc_unsupported(
            "search.hybrid needs a dense leg (query_vector + vector_property) \
             and/or a sparse leg (query_text + text_property/properties)",
        ));
    }

    // Parse both legs' inputs before running either, so a malformed option
    // fails before any I/O.
    let dense_input = if dense_configured {
        let qv = map
            .get("query_vector")
            .and_then(runtime_to_f32_vec)
            .ok_or_else(|| {
                proc_unsupported("search.hybrid `query_vector` must be a list or vector()")
            })?;
        let vprop = map
            .get("vector_property")
            .and_then(proc_str)
            .ok_or_else(|| proc_unsupported("search.hybrid `vector_property` must be a string"))?;
        Some((RuntimeValue::Vector(qv), vprop))
    } else {
        None
    };
    let sparse_input = if sparse_configured {
        let qtext = map
            .get("query_text")
            .and_then(proc_str)
            .ok_or_else(|| proc_unsupported("search.hybrid `query_text` must be a string"))?;
        Some((qtext, hybrid_text_props(&map)?))
    } else {
        None
    };

    let started = std::time::Instant::now();
    // The legs are independent: run them concurrently, so a new query waits
    // for the slower leg's store round trips rather than for their sum.
    // Dense leg (vector KNN), best-first.
    let mut dense_route = None;
    let dense_leg = async {
        let Some((q, vprop)) = dense_input.as_ref() else {
            return Ok::<_, ExecError>((Vec::new(), std::time::Duration::ZERO));
        };
        let rows = vector_search_rows_routed(
            snapshot,
            Some(&label),
            "node",
            vprop,
            q,
            SourceSpan::point(0),
            k_dense,
            distance,
            "score",
            pf.as_ref(),
            Some(&prefilter),
            ef,
            params,
            VectorRowMaterialization::IdentityOnly,
            &mut dense_route,
        )
        .await?;
        Ok((rows_to_id_score(&rows), started.elapsed()))
    };
    // Sparse leg (BM25), best-first. A closure, so a second thread can
    // build it (3.6 c-v2 parallel legs); it captures only shared references.
    let sparse_leg = {
        let (sparse_input, pf, label, filter_properties, prefilter) =
            (&sparse_input, &pf, &label, &filter_properties, &prefilter);
        move || async move {
            let Some((qtext, props)) = sparse_input.as_ref() else {
                return Ok::<_, ExecError>((Vec::new(), std::time::Duration::ZERO));
            };
            // Apply the residual predicate before the sparse leg's own top-k.
            // Indexed retrieval widens adaptively under a configurable candidate
            // cap, then falls back to an exact filtered corpus scan if the cap
            // cannot produce `k_sparse` survivors. A cap therefore changes the
            // fast-path cost, never recall.
            let hits = if let Some(filter) = pf.as_ref() {
                bm25_ranked_filtered(
                    snapshot,
                    label,
                    props,
                    qtext,
                    k_sparse,
                    (filter, params, filter_properties),
                    &prefilter.groups,
                )
                .await?
            } else {
                bm25_ranked(snapshot, label, props, qtext, Some(k_sparse)).await?
            };
            Ok((hits, started.elapsed()))
        }
    };
    // 3.6 c-v2: with idle CPU the sparse leg runs on a second thread, so
    // the legs' CPU sections overlap too (see `parallel_legs`).
    let parallel =
        dense_input.is_some() && sparse_input.is_some() && super::parallel_legs::choose_parallel();
    let ((dense, dense_elapsed), (sparse, sparse_elapsed)) = if parallel {
        with_eligibility_memo(async {
            let (dense, sparse) = super::parallel_legs::run_pair(dense_leg, sparse_leg);
            Ok::<_, ExecError>((dense?, sparse?))
        })
        .await?
    } else {
        with_eligibility_memo(futures::future::try_join(dense_leg, sparse_leg())).await?
    };

    let legs_done = std::time::Instant::now();
    // Both legs are filtered before fusion. RRF therefore uses ranks within the
    // eligible population, and linear normalization is no longer skewed by
    // high-scoring ineligible sparse documents.
    let fused = if fusion_mode == "linear" {
        fusion::linear(&[&dense, &sparse], &[alpha, 1.0 - alpha])
    } else {
        fusion::rrf(&[&dense, &sparse], rrf_k)
    };

    // Materialise the fused candidates in rank order. The residual filter is
    // checked again defensively after hydration; normal candidates have already
    // passed it in their respective retrieval leg.
    //
    // Hydrate in rank-order batches: one `batch_lookup_nodes` call resolves a
    // whole window of sparse-leg ids together (the dense leg's nodes are
    // already in the snapshot's node cache). Looking ids up one at a time made
    // each sparse-only hit a separate cold walk over every node run, so a
    // fused top-10 cost ten sequential object-store walks.
    //
    // The statement may read only part of each node; the defensive filter
    // re-check reads the filter's properties, so those are bound too and
    // dropped again afterwards.
    let projection = effective_node_projection(hints.node_projection);
    let hydrate_projection = match pf.as_ref() {
        Some(_) => projection.union(&ProcNodeProjection::Props({
            let mut keys = filter_properties.clone();
            keys.sort();
            keys.dedup();
            keys
        })),
        None => projection.clone(),
    };
    let kept_keys: Option<Vec<String>> = match &projection {
        ProcNodeProjection::All => None,
        ProcNodeProjection::Props(keys) => Some(keys.clone()),
        ProcNodeProjection::Unused | ProcNodeProjection::Structural => Some(Vec::new()),
    };
    let mut raw = Vec::with_capacity(k.min(fused.len()));
    let mut next = 0usize;
    while raw.len() < k && next < fused.len() {
        crate::exec::limits::check_deadline()?;
        let window = (k - raw.len()).max(HYBRID_HYDRATE_MIN_BATCH);
        let end = next.saturating_add(window).min(fused.len());
        let chunk = &fused[next..end];
        next = end;
        let ids: Vec<NodeId> = chunk.iter().map(|(id, _)| *id).collect();
        let nodes = hydrate_ranked(snapshot, &label, &ids, &hydrate_projection).await?;
        for ((_, score), node) in chunk.iter().zip(nodes) {
            if raw.len() >= k {
                break;
            }
            let Some(mut node) = node else { continue };
            if let Some(pf) = pf.as_ref() {
                let mut row = Row::new();
                row.set("node".to_string(), RuntimeValue::Node(Arc::new(node)));
                row.set("score".to_string(), RuntimeValue::Float(*score));
                if evaluate(pf, &row, params)?.as_bool() != Some(true) {
                    continue;
                }
                let Some(RuntimeValue::Node(checked)) = row.bindings.remove("node") else {
                    unreachable!("the filter row binds its node");
                };
                node = Arc::unwrap_or_clone(checked);
            }
            if let Some(keys) = kept_keys.as_ref() {
                node.properties.retain(|name, _| keys.contains(name));
            }
            raw.push(vec![
                RuntimeValue::Node(Arc::new(node)),
                RuntimeValue::Float(*score),
            ]);
        }
    }
    tracing::debug!(
        target: "namidb::search_timing",
        k,
        k_dense,
        k_sparse,
        dense_hits = dense.len(),
        sparse_hits = sparse.len(),
        dense_ms = dense_elapsed.as_secs_f64() * 1e3,
        sparse_ms = sparse_elapsed.as_secs_f64() * 1e3,
        hydrate_ms = legs_done.elapsed().as_secs_f64() * 1e3,
        dense_route = dense_route.map_or("unfiltered", |route| route.as_str()),
        parallel_legs = parallel,
        "search.hybrid timing"
    );
    project_proc_rows("search.hybrid", &["node", "score"], raw, yield_items)
}

/// A `node_id` YIELD value: a node carrying just its id (labels/properties
/// empty — the procedure output is about identity + score/component).
fn node_runtime(id: NodeId) -> RuntimeValue {
    RuntimeValue::Node(Arc::new(NodeValue {
        id,
        labels: BTreeSet::new().into(),
        properties: std::collections::BTreeMap::new(),
    }))
}

/// How projected edges enter the algo graph (Neo4j GDS "orientation"): as
/// stored, reversed, or both ways.
#[derive(Clone, Copy, PartialEq, Eq)]
enum AlgoDirection {
    Natural,
    Reverse,
    Undirected,
}

/// The shared graph-projection options every `algo.*` procedure accepts in its
/// option map: `{labels: [...], edge_types: [...], direction: 'natural'}`.
/// `None` filters mean "everything observed" — the whole-graph behaviour when
/// no projection is given.
struct AlgoProjection {
    labels: Option<Vec<String>>,
    edge_types: Option<Vec<String>>,
    direction: AlgoDirection,
}

impl Default for AlgoProjection {
    fn default() -> Self {
        Self {
            labels: None,
            edge_types: None,
            direction: AlgoDirection::Natural,
        }
    }
}

/// Extract the shared projection keys from a procedure's single-map argument.
/// Non-map argument shapes yield the default projection — the per-procedure
/// option parsers own their validation and error messages.
fn algo_projection(args: &[Expression], params: &Params) -> Result<AlgoProjection, ExecError> {
    let mut proj = AlgoProjection::default();
    let [arg] = args else { return Ok(proj) };
    let RuntimeValue::Map(map) = evaluate(arg, &Row::new(), params)? else {
        return Ok(proj);
    };
    if let Some(v) = map.get("labels") {
        proj.labels = Some(string_list(v).ok_or_else(|| {
            proc_unsupported("algo projection `labels` must be a non-empty list of strings")
        })?);
    }
    if let Some(v) = map.get("edge_types") {
        proj.edge_types = Some(string_list(v).ok_or_else(|| {
            proc_unsupported("algo projection `edge_types` must be a non-empty list of strings")
        })?);
    }
    if let Some(v) = map.get("direction") {
        let s = match v {
            RuntimeValue::String(s) => s.as_str(),
            _ => "",
        };
        proj.direction = match s.to_ascii_lowercase().as_str() {
            "natural" => AlgoDirection::Natural,
            "reverse" => AlgoDirection::Reverse,
            "undirected" => AlgoDirection::Undirected,
            _ => {
                return Err(proc_unsupported(
                    "algo projection `direction` must be 'natural', 'reverse', or 'undirected'",
                ));
            }
        };
    }
    Ok(proj)
}

fn string_list(v: &RuntimeValue) -> Option<Vec<String>> {
    let RuntimeValue::List(items) = v else {
        return None;
    };
    if items.is_empty() {
        return None;
    }
    items
        .iter()
        .map(|it| match it {
            RuntimeValue::String(s) => Some(s.clone()),
            _ => None,
        })
        .collect()
}

/// Validate that a procedure with no algorithm-specific options was called
/// either bare or with a map carrying only the shared projection keys.
fn require_projection_only(
    name: &str,
    args: &[Expression],
    params: &Params,
) -> Result<(), ExecError> {
    match args {
        [] => Ok(()),
        [arg] => {
            let map = match evaluate(arg, &Row::new(), params)? {
                RuntimeValue::Map(m) => m,
                _ => {
                    return Err(proc_unsupported(format!(
                        "algo.{name} accepts only a projection map argument, \
                         e.g. {{labels: ['Person']}}"
                    )));
                }
            };
            reject_unknown_algo_options(name, &map, &[])
        }
        _ => Err(proc_unsupported(format!(
            "algo.{name} takes at most one (map) argument"
        ))),
    }
}

/// Reject any key an `algo.*` option map neither projects on nor reads as one
/// of the procedure's `own` options: a typo like `dampng` or `traget` must
/// fail the call, not run silently with the default.
fn reject_unknown_algo_options(
    name: &str,
    map: &std::collections::BTreeMap<String, RuntimeValue>,
    own: &[&str],
) -> Result<(), ExecError> {
    let allowed: Vec<&str> = own
        .iter()
        .chain(&["labels", "edge_types", "direction"])
        .copied()
        .collect();
    reject_unknown_keys(&format!("algo.{name}"), map, &allowed)
}

/// Build an in-memory `algo::Graph` from the snapshot: the projected nodes
/// (isolates included) and the projected edges (with an optional `weight`
/// property), oriented per `projection.direction`.
async fn snapshot_to_algo_graph(
    snapshot: &Snapshot<'_>,
    projection: &AlgoProjection,
) -> Result<namidb_graph::algo::Graph, ExecError> {
    let mut g = namidb_graph::algo::Graph::new();
    match &projection.labels {
        // No label filter: ONE label-agnostic id pass over the whole store.
        // The per-label loop repeated the same full memtable+SST merge once
        // per observed label — O(labels × nodes) for every CALL algo.*.
        None => {
            for id in snapshot.scan_all_node_ids().await? {
                g.add_node(id);
            }
        }
        // A label with no nodes yet projects nothing rather than failing the
        // call: a pipeline can name labels before the data lands.
        Some(ls) => {
            for label in ls {
                // Only the node ids are needed: an EMPTY property projection
                // skips decoding every declared property column and the
                // per-row __overflow_json parse.
                for n in snapshot
                    .scan_label_with_predicates_and_projection(label, &[], Some(&[]))
                    .await?
                {
                    g.add_node(n.id);
                }
            }
        }
    }
    // A label filter projects the *induced* subgraph: an edge survives only
    // when both endpoints survived the node projection (GDS semantics).
    let projected: Option<std::collections::HashSet<NodeId>> = projection
        .labels
        .as_ref()
        .map(|_| g.nodes().iter().copied().collect());
    // Same for edge types: one with no edges scans empty and adds nothing.
    let edge_types = match &projection.edge_types {
        Some(ts) => ts.clone(),
        None => snapshot.observed_edge_types(),
    };
    // Projecting every edge into the in-memory graph is CPU-only after the
    // scan returns; probe it like the algorithm kernels themselves.
    let mut guard = crate::exec::limits::DeadlineProbe::new();
    for et in &edge_types {
        for e in snapshot.scan_edge_type(et).await? {
            guard.tick()?;
            if let Some(keep) = &projected {
                if !keep.contains(&e.src) || !keep.contains(&e.dst) {
                    continue;
                }
            }
            let w = e.properties.get("weight").and_then(numeric_weight);
            match projection.direction {
                AlgoDirection::Natural => g.add_edge(e.src, e.dst, w),
                AlgoDirection::Reverse => g.add_edge(e.dst, e.src, w),
                AlgoDirection::Undirected => {
                    g.add_edge(e.src, e.dst, w);
                    // A self-loop is the same edge both ways — add it once.
                    if e.src != e.dst {
                        g.add_edge(e.dst, e.src, w);
                    }
                }
            }
        }
    }
    Ok(g)
}

const NEGATIVE_WEIGHT_ERROR: &str =
    "algo.shortest_path with weighted:true does not support negative edge weights";

/// `algo.shortest_path` to one `target`, run straight against the snapshot
/// adjacency instead of a projected `algo::Graph`: BFS (Dijkstra when
/// `weighted`) that reads only the neighbourhoods it settles and stops at the
/// target, so a nearby target costs a few edge lookups, not a scan of every
/// node and edge. Same projection as [`snapshot_to_algo_graph`]: induced on
/// `labels`, limited to `edge_types`, oriented by `direction`, weighted by a
/// numeric `weight` (1.0 when absent). A negative weight errors only when the
/// search reaches that edge. Returns the distance and the node sequence, both
/// endpoints included, or `None` when the target is unreachable or either
/// endpoint is outside the projection.
// Known limit: the search is one-sided, so a far or unreachable target still
// walks the whole reachable component one lookup at a time. Go bidirectional
// if that shows up on real graphs. Only the natural direction routes here
// (see the caller): in-edge probes over unflushed edges are linear scans.
async fn snapshot_shortest_path(
    snapshot: &Snapshot<'_>,
    projection: &AlgoProjection,
    source: NodeId,
    target: NodeId,
    weighted: bool,
) -> Result<Option<(f64, Vec<NodeId>)>, ExecError> {
    async fn projected(
        snapshot: &Snapshot<'_>,
        labels: Option<&[String]>,
        id: NodeId,
    ) -> Result<bool, ExecError> {
        let Some(view) = scan_node_for_id(snapshot, id).await? else {
            return Ok(false);
        };
        Ok(labels.is_none_or(|ls| view.labels.iter().any(|l| ls.contains(l))))
    }
    let labels = projection.labels.as_deref();
    if !projected(snapshot, labels, source).await? || !projected(snapshot, labels, target).await? {
        return Ok(None);
    }
    let edge_types = match &projection.edge_types {
        Some(ts) => ts.clone(),
        None => snapshot.observed_edge_types(),
    };
    let direction = match projection.direction {
        AlgoDirection::Natural => RelationshipDirection::Right,
        AlgoDirection::Reverse => RelationshipDirection::Left,
        AlgoDirection::Undirected => RelationshipDirection::Both,
    };
    let mode = if weighted {
        EdgeReadMode::Properties
    } else {
        EdgeReadMode::Topology
    };

    let mut dist: HashMap<NodeId, f64> = HashMap::from([(source, 0.0)]);
    let mut parent: HashMap<NodeId, NodeId> = HashMap::new();
    let mut outside: std::collections::HashSet<NodeId> = std::collections::HashSet::new();
    // Min-heap on distance. Distances are never negative, so the bit pattern
    // of the f64 orders the same as the value. With unit weights this pops
    // in BFS order.
    let mut heap =
        std::collections::BinaryHeap::from([std::cmp::Reverse((0f64.to_bits(), source))]);
    'search: while let Some(std::cmp::Reverse((bits, u))) = heap.pop() {
        let d = f64::from_bits(bits);
        if d > dist[&u] {
            continue; // stale entry
        }
        if u == target {
            break; // popped means settled
        }
        namidb_storage::cancel::check()?;
        for et in &edge_types {
            for e in neighbours_of(snapshot, et, direction, u, mode).await? {
                let v = if e.src == u { e.dst } else { e.src };
                let w = if weighted {
                    e.properties
                        .get("weight")
                        .and_then(numeric_weight)
                        .unwrap_or(1.0)
                } else {
                    1.0
                };
                // Projection first: an edge leaving the projection is not
                // part of the graph, so its weight must not fail the call.
                if outside.contains(&v) {
                    continue;
                }
                if labels.is_some()
                    && !dist.contains_key(&v)
                    && !projected(snapshot, labels, v).await?
                {
                    outside.insert(v);
                    continue;
                }
                if w < 0.0 {
                    return Err(proc_unsupported(NEGATIVE_WEIGHT_ERROR));
                }
                let nd = d + w;
                // A non-finite distance never relaxes, as in the kernel: a NaN
                // would let the parent map form a cycle. Stored weights are
                // JSON, where NaN reads back as null, so this is a backstop.
                if !nd.is_finite() || nd >= dist.get(&v).copied().unwrap_or(f64::INFINITY) {
                    continue;
                }
                dist.insert(v, nd);
                parent.insert(v, u);
                // Unit weights: the first time BFS reaches the target is final.
                if v == target && !weighted {
                    break 'search;
                }
                heap.push(std::cmp::Reverse((nd.to_bits(), v)));
            }
        }
    }

    let Some(&d) = dist.get(&target) else {
        return Ok(None);
    };
    let mut path = vec![target];
    let mut at = target;
    while let Some(&p) = parent.get(&at) {
        path.push(p);
        at = p;
    }
    path.reverse();
    Ok(Some((d, path)))
}

fn numeric_weight(v: &namidb_core::Value) -> Option<f64> {
    match v {
        namidb_core::Value::F64(x) => Some(*x),
        namidb_core::Value::I64(x) => Some(*x as f64),
        _ => None,
    }
}

/// Resolve `algo.pagerank` options from its optional single map argument:
/// `CALL algo.pagerank({damping: 0.9, max_iterations: 50, tolerance: 1e-6})`.
/// Omitted keys keep the engine defaults; wrong types are rejected.
fn pagerank_options(
    args: &[Expression],
    params: &Params,
) -> Result<namidb_graph::algo::PageRankOptions, ExecError> {
    let mut opts = namidb_graph::algo::PageRankOptions::default();
    match args {
        [] => {}
        [arg] => {
            let val = evaluate(arg, &Row::new(), params)?;
            let map = match val {
                RuntimeValue::Map(m) => m,
                _ => {
                    return Err(proc_unsupported(
                        "algo.pagerank expects a single map argument, e.g. {damping: 0.9}",
                    ));
                }
            };
            reject_unknown_algo_options(
                "pagerank",
                &map,
                &["damping", "max_iterations", "tolerance"],
            )?;
            if let Some(d) = map.get("damping") {
                opts.damping = as_f64(d)
                    .ok_or_else(|| proc_unsupported("algo.pagerank `damping` must be a number"))?;
            }
            if let Some(m) = map.get("max_iterations") {
                opts.max_iterations = as_usize(m).ok_or_else(|| {
                    proc_unsupported(
                        "algo.pagerank `max_iterations` must be a non-negative integer",
                    )
                })?;
            }
            if let Some(t) = map.get("tolerance") {
                opts.tolerance = as_f64(t).ok_or_else(|| {
                    proc_unsupported("algo.pagerank `tolerance` must be a number")
                })?;
            }
        }
        _ => {
            return Err(proc_unsupported(
                "algo.pagerank takes at most one (map) argument",
            ));
        }
    }
    Ok(opts)
}

/// Resolve `algo.fastRP` options from an optional map:
/// `{dimension?, iterations?, iteration_weights?, normalization_strength?, seed?}`.
/// `iterations: k` sets the default `[0, 1, …, 1]` weights of length `k+1`; an
/// explicit `iteration_weights` list overrides that.
fn fastrp_options(
    args: &[Expression],
    params: &Params,
) -> Result<namidb_graph::algo::FastRpOptions, ExecError> {
    let mut opts = namidb_graph::algo::FastRpOptions::default();
    match args {
        [] => {}
        [arg] => {
            let map = match evaluate(arg, &Row::new(), params)? {
                RuntimeValue::Map(m) => m,
                _ => {
                    return Err(proc_unsupported(
                        "algo.fastRP expects a single map argument, e.g. {dimension: 256}",
                    ))
                }
            };
            reject_unknown_algo_options(
                "fastRP",
                &map,
                &[
                    "dimension",
                    "normalization_strength",
                    "seed",
                    "iterations",
                    "iteration_weights",
                ],
            )?;
            if let Some(v) = map.get("dimension") {
                opts.dimension = as_usize(v).ok_or_else(|| {
                    proc_unsupported("algo.fastRP `dimension` must be a non-negative integer")
                })?;
            }
            if let Some(v) = map.get("normalization_strength") {
                opts.normalization_strength = as_f64(v).ok_or_else(|| {
                    proc_unsupported("algo.fastRP `normalization_strength` must be a number")
                })? as f32;
            }
            if let Some(v) = map.get("seed") {
                opts.seed = as_usize(v).ok_or_else(|| {
                    proc_unsupported("algo.fastRP `seed` must be a non-negative integer")
                })? as u64;
            }
            if let Some(v) = map.get("iterations") {
                let iters = as_usize(v).ok_or_else(|| {
                    proc_unsupported("algo.fastRP `iterations` must be a non-negative integer")
                })?;
                opts.iteration_weights = std::iter::once(0.0)
                    .chain(std::iter::repeat_n(1.0, iters))
                    .collect();
            }
            if let Some(v) = map.get("iteration_weights") {
                match v {
                    RuntimeValue::List(items) => {
                        let mut w = Vec::with_capacity(items.len());
                        for it in items {
                            w.push(as_f64(it).ok_or_else(|| {
                                proc_unsupported(
                                    "algo.fastRP `iteration_weights` must be a list of numbers",
                                )
                            })? as f32);
                        }
                        if w.is_empty() {
                            return Err(proc_unsupported(
                                "algo.fastRP `iteration_weights` must be non-empty",
                            ));
                        }
                        opts.iteration_weights = w;
                    }
                    _ => {
                        return Err(proc_unsupported(
                            "algo.fastRP `iteration_weights` must be a list of numbers",
                        ))
                    }
                }
            }
            if opts.dimension == 0 {
                return Err(proc_unsupported("algo.fastRP `dimension` must be >= 1"));
            }
        }
        _ => {
            return Err(proc_unsupported(
                "algo.fastRP takes at most one (map) argument",
            ));
        }
    }
    Ok(opts)
}

/// Resolve `algo.label_propagation` options from its optional single map arg:
/// `CALL algo.label_propagation({max_iterations: 20})`. Omitted → the engine
/// default iteration cap.
fn label_propagation_options(args: &[Expression], params: &Params) -> Result<usize, ExecError> {
    let mut max_iters = namidb_graph::algo::LABEL_PROPAGATION_DEFAULT_ITERS;
    match args {
        [] => {}
        [arg] => {
            let map = match evaluate(arg, &Row::new(), params)? {
                RuntimeValue::Map(m) => m,
                _ => {
                    return Err(proc_unsupported(
                        "algo.label_propagation expects a single map argument, e.g. {max_iterations: 20}",
                    ));
                }
            };
            reject_unknown_algo_options("label_propagation", &map, &["max_iterations"])?;
            if let Some(m) = map.get("max_iterations") {
                max_iters = as_usize(m).ok_or_else(|| {
                    proc_unsupported(
                        "algo.label_propagation `max_iterations` must be a non-negative integer",
                    )
                })?;
            }
        }
        _ => {
            return Err(proc_unsupported(
                "algo.label_propagation takes at most one (map) argument",
            ));
        }
    }
    Ok(max_iters)
}

/// Resolve `algo.louvain` options from its optional single map argument:
/// `CALL algo.louvain({max_levels: 5, max_iterations: 10, tolerance: 1e-4})`.
/// The shared projection keys are parsed separately.
fn louvain_options(
    args: &[Expression],
    params: &Params,
) -> Result<namidb_graph::algo::LouvainOptions, ExecError> {
    let mut opts = namidb_graph::algo::LouvainOptions::default();
    match args {
        [] => {}
        [arg] => {
            let map = match evaluate(arg, &Row::new(), params)? {
                RuntimeValue::Map(m) => m,
                _ => {
                    return Err(proc_unsupported(
                        "algo.louvain expects a single map argument, e.g. {max_levels: 5}",
                    ));
                }
            };
            reject_unknown_algo_options(
                "louvain",
                &map,
                &["max_levels", "max_iterations", "tolerance"],
            )?;
            if let Some(v) = map.get("max_levels") {
                opts.max_levels = as_usize(v).ok_or_else(|| {
                    proc_unsupported("algo.louvain `max_levels` must be a non-negative integer")
                })?;
            }
            if let Some(v) = map.get("max_iterations") {
                opts.max_iterations = as_usize(v).ok_or_else(|| {
                    proc_unsupported("algo.louvain `max_iterations` must be a non-negative integer")
                })?;
            }
            if let Some(v) = map.get("tolerance") {
                opts.tolerance = as_f64(v)
                    .ok_or_else(|| proc_unsupported("algo.louvain `tolerance` must be a number"))?;
            }
        }
        _ => {
            return Err(proc_unsupported(
                "algo.louvain takes at most one (map) argument",
            ));
        }
    }
    Ok(opts)
}

/// Resolve `algo.shortest_path` options from its required single map arg:
/// `CALL algo.shortest_path({source: "<uuid>", target: "<uuid>", weighted: true})`.
/// `source` is required and `target` optional (each a node-id string or a node
/// value); `weighted` defaults to false (BFS hop count) and, when true, runs
/// Dijkstra over non-negative `weight`s.
fn shortest_path_options(
    args: &[Expression],
    params: &Params,
) -> Result<(NodeId, Option<NodeId>, bool), ExecError> {
    let map = match args {
        [arg] => match evaluate(arg, &Row::new(), params)? {
            RuntimeValue::Map(m) => m,
            _ => {
                return Err(proc_unsupported(
                    "algo.shortest_path expects a single map argument, e.g. {source: \"<uuid>\"}",
                ));
            }
        },
        _ => {
            return Err(proc_unsupported(
                "algo.shortest_path requires one map argument with a `source`, e.g. {source: \"<uuid>\"}",
            ));
        }
    };
    reject_unknown_algo_options("shortest_path", &map, &["source", "target", "weighted"])?;
    let node_arg = |key: &str| -> Result<Option<NodeId>, ExecError> {
        match map.get(key) {
            // A null `$target` parameter means "no target", like an omitted key.
            None | Some(RuntimeValue::Null) => Ok(None),
            Some(RuntimeValue::String(s)) => s.parse::<NodeId>().map(Some).map_err(|_| {
                proc_unsupported(format!(
                    "algo.shortest_path `{key}` is not a valid node id: {s}"
                ))
            }),
            Some(RuntimeValue::Node(n)) => Ok(Some(n.id)),
            Some(_) => Err(proc_unsupported(format!(
                "algo.shortest_path `{key}` must be a node-id string or a node"
            ))),
        }
    };
    let source = node_arg("source")?.ok_or_else(|| {
        proc_unsupported("algo.shortest_path requires a `source` (node-id string or node)")
    })?;
    let target = node_arg("target")?;
    let weighted = match map.get("weighted") {
        None => false,
        Some(RuntimeValue::Bool(b)) => *b,
        Some(_) => {
            return Err(proc_unsupported(
                "algo.shortest_path `weighted` must be a boolean",
            ));
        }
    };
    Ok((source, target, weighted))
}

fn as_f64(v: &RuntimeValue) -> Option<f64> {
    match v {
        RuntimeValue::Float(x) => Some(*x),
        RuntimeValue::Integer(x) => Some(*x as f64),
        _ => None,
    }
}

fn as_usize(v: &RuntimeValue) -> Option<usize> {
    match v {
        RuntimeValue::Integer(x) => usize::try_from(*x).ok(),
        _ => None,
    }
}

/// a missing/NULL embedding or a zero-magnitude vector (undefined cosine) are
/// dropped.
#[allow(clippy::too_many_arguments)]
async fn flat_vector_search(
    snapshot: &Snapshot<'_>,
    label: Option<&str>,
    alias: &str,
    property: &str,
    query: &Expression,
    k: &RowCount,
    distance: crate::plan::logical::VectorDistance,
    score_alias: &str,
    source_filter: Option<&Expression>,
    params: &Params,
) -> Result<Vec<Row>, ExecError> {
    // The query expression carries no row bindings (literal vector or $param);
    // evaluate it once against an empty row.
    let q = evaluate(query, &Row::new(), params)?;
    // Resolve the LIMIT the same way TopN does: a parameterized `LIMIT $k` must
    // use the bound value, not a hardcoded default. The apply_vector_search
    // rewrite deletes the TopN that would otherwise have resolved the param, so
    // if this fell back to `unwrap_or(10)` a `LIMIT $k` silently returned 10
    // rows regardless of $k. Errors on a missing/invalid $k, exactly like TopN.
    let limit = row_count_as_usize(resolve_row_count(k, params, "LIMIT")?);
    // The natural/operator form has no syntax for the beam width, so it reads a
    // reserved, namespaced param `$__vector_ef` to tune recall vs latency on the
    // filtered-ANN path (the procedures take a first-class `ef`). It is the
    // recall/latency dial: a larger value widens the beam (more recall, more
    // latency), a smaller one narrows it — clamped downstream only to `≥ kprime`
    // (`e.max(kprime)`), so for a small `k` a value below the default 64 yields a
    // narrower-than-default beam (lower recall). It changes neither correctness of
    // a *selective* filter (one that under-fills `k` and forces the exact flat
    // fallback) nor a result the engine already calls exact; but for a
    // non-selective filter or a plain KNN, a narrower beam can return a different,
    // lower-recall approximate top-k — like any ANN beam knob. Absent, the index
    // default applies. NON-STABLE knob — superseded by a future `OPTIONS { ef }`
    // surface (RFC-036). Namespaced to avoid clashing with a user's own `$ef`.
    let ef_search = params.get("__vector_ef").and_then(as_usize);
    // Extract safe String/Bool equality groups from natural Cypher. The full
    // expression stays as the authoritative residual, while these groups let a
    // v4 `.vg` intersect ordinal postings before ANN truncates to k.
    let prefilter = source_filter.map(|filter| natural_vector_prefilter(filter, alias, params));
    vector_search_rows(
        snapshot,
        label,
        alias,
        property,
        &q,
        query.span,
        limit,
        distance,
        score_alias,
        source_filter,
        prefilter.as_ref(),
        ef_search,
        params,
        VectorRowMaterialization::WholeNode,
    )
    .await
}

/// How much of each vector hit a caller needs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum VectorRowMaterialization {
    /// The whole node is bound (a projection may read any property).
    WholeNode,
    /// Only the node's identity and the score; the caller hydrates what it
    /// keeps. A residual filter still hydrates the candidates it evaluates.
    IdentityOnly,
}

/// Core of the vector KNN: serve a pre-evaluated query vector `q` from the
/// Vamana index when one applies (freshness-equivalent to the flat scan), else
/// the exact flat scan. `ef_search` overrides the index beam width (`None` =
/// default). `prefilter`, when present, carries compact String/Bool equality
/// groups evaluated as ordinal postings inside `.vg`, plus an optional bounded
/// ID fallback for legacy/high-cardinality bodies. Shared by the `VectorSearch`
/// operator and the `search.vector` / `search.hybrid` procedures. Emits rows
/// binding the node to `alias` and the metric score to `score_alias`.
#[allow(clippy::too_many_arguments)]
async fn vector_search_rows(
    snapshot: &Snapshot<'_>,
    label: Option<&str>,
    alias: &str,
    property: &str,
    q: &RuntimeValue,
    span: SourceSpan,
    limit: usize,
    distance: crate::plan::logical::VectorDistance,
    score_alias: &str,
    source_filter: Option<&Expression>,
    prefilter: Option<&ProcVectorPrefilter>,
    ef_search: Option<usize>,
    params: &Params,
    materialize: VectorRowMaterialization,
) -> Result<Vec<Row>, ExecError> {
    let mut route = None;
    vector_search_rows_routed(
        snapshot,
        label,
        alias,
        property,
        q,
        span,
        limit,
        distance,
        score_alias,
        source_filter,
        prefilter,
        ef_search,
        params,
        materialize,
        &mut route,
    )
    .await
}

/// [`vector_search_rows`], also reporting the route that answered a
/// filtered search (`None` for an unfiltered one).
#[allow(clippy::too_many_arguments)]
async fn vector_search_rows_routed(
    snapshot: &Snapshot<'_>,
    label: Option<&str>,
    alias: &str,
    property: &str,
    q: &RuntimeValue,
    span: SourceSpan,
    limit: usize,
    distance: crate::plan::logical::VectorDistance,
    score_alias: &str,
    source_filter: Option<&Expression>,
    prefilter: Option<&ProcVectorPrefilter>,
    ef_search: Option<usize>,
    params: &Params,
    materialize: VectorRowMaterialization,
    route_out: &mut Option<crate::exec::vector_routes::Route>,
) -> Result<Vec<Row>, ExecError> {
    use crate::exec::expr::vector_score;
    use crate::exec::vector_routes::{self, Route};
    // A filtered search records the route that answered it once, here.
    #[cfg_attr(not(feature = "vector-index"), allow(unused_mut))]
    let mut note = VectorRouteNote::default();
    let filtered = source_filter.is_some();
    let mut record = |note: &VectorRouteNote| {
        if filtered {
            let route = note.route.unwrap_or(Route::Flat);
            vector_routes::record_route(route, note.rounds);
            *route_out = Some(route);
        }
    };
    if let (Some(label), Some(plan)) = (label, prefilter) {
        note_filter_groups(snapshot, label, &plan.groups);
    }

    // A non-finite query component makes every distance undefined; NaN
    // ordering would silently produce garbage ranking on the flat route and
    // arbitrary pruning on the indexed one. One typed error, before route
    // selection, keeps both routes identical.
    if let Some(components) = runtime_to_f32_vec(q) {
        if components.iter().any(|component| !component.is_finite()) {
            return Err(ExecError::Runtime(
                "vector query contains a non-finite component (NaN or \
                 infinity)"
                    .into(),
            ));
        }
        // A zero-magnitude query has no cosine with any vector, so every
        // candidate is dropped and the answer is empty on every route. Say
        // so now instead of scanning the whole label to find out.
        if distance == crate::plan::logical::VectorDistance::Cosine
            && !components.is_empty()
            && components.iter().all(|component| *component == 0.0)
        {
            return Ok(Vec::new());
        }
    }

    // The flat path's selective-filter eligibility, once computed (by the
    // index path when its first round under-fills): `Some(None)` means the
    // filter is not property-only or admits too many nodes.
    #[cfg_attr(not(feature = "vector-index"), allow(unused_mut))]
    let mut flat_eligible: Option<Option<Vec<NodeId>>> = None;

    // RFC-030 (`vector-index`): serve from the Vamana index when one exists for
    // (label, property, metric). Falls through to the flat scan otherwise (and
    // also when a residual filter is too selective for the index to satisfy).
    #[cfg(feature = "vector-index")]
    {
        if let Some(rows) = try_index_search(
            snapshot,
            label,
            alias,
            property,
            q,
            limit,
            distance,
            score_alias,
            source_filter,
            prefilter,
            span,
            ef_search,
            params,
            &mut flat_eligible,
            materialize,
            &mut note,
        )
        .await?
        {
            record(&note);
            return Ok(rows);
        }
    }
    // The flat routes below: the one the index path chose (`note.route`
    // names it), or the exact scan of the label.
    record(&note);
    #[cfg(not(feature = "vector-index"))]
    let _ = (ef_search, prefilter.map(|plan| &plan.groups));

    // The result binds the WHOLE node to `alias`: a downstream projection
    // (`RETURN d.title`) or a procedure's `YIELD node` may read any property.
    // Without a source filter nothing but the embedding is read before the
    // top-k is known, so the scan reads only the embedding and the winners are
    // loaded whole afterwards, like the index path does. A source filter may
    // read any property, so it still needs whole nodes up front.
    let score_only = source_filter.is_none();
    let projection: Option<Vec<String>> = score_only.then(|| vec![property.to_string()]);

    // Only the best `limit` candidates are kept while the scan streams, so the
    // working set is k rows plus one scan batch whatever the label's size. A
    // corpus-sized candidate list (every embedding of the label decoded at
    // once) is what made a k=1 search fail its memory budget on a large label
    // whose vector index was still building.
    let mut top = VectorTopK::new(limit);
    let mut consider = |n: namidb_storage::NodeView| -> Result<(), ExecError> {
        crate::exec::limits::check_deadline()?;
        let id = n.id;
        let node = NodeValue::from(n);
        // This predicate belongs to the source below TopN. Evaluate it before
        // even reading/scoring the embedding: a row excluded by metadata must
        // not make the KNN fail because its embedding is malformed.
        let mut row = Row::new();
        row.set(alias.to_string(), RuntimeValue::Node(Arc::new(node)));
        if let Some(filter) = source_filter {
            if evaluate(filter, &row, params)?.as_bool() != Some(true) {
                return Ok(());
            }
        }
        let Some(RuntimeValue::Node(node)) = row.get(alias) else {
            unreachable!("vector source row must bind its node")
        };
        let Some(emb) = node.properties.get(property) else {
            return Ok(());
        };
        let Some((score, higher_is_better)) = vector_score(distance, emb, q, span)? else {
            return Ok(());
        };
        let sort_key = if higher_is_better { -score } else { score };
        // A score-only candidate is reloaded whole once it wins; dropping its
        // decoded embedding now keeps a kept candidate as small as its id.
        let row = if score_only { Row::new() } else { row };
        top.offer(sort_key, id, score, row);
        Ok(())
    };
    let scan: Result<(), ExecError> = async {
        // A source filter that reads only properties of the node is first
        // evaluated on those columns alone. When it admits few nodes, only
        // they are read whole and scored; a selective filter no longer reads
        // every node of the label in full.
        if let (Some(label_name), Some(filter)) = (label, source_filter) {
            let eligible = match flat_eligible.take() {
                Some(known) => known,
                None => {
                    let groups = prefilter.map_or(&[][..], |plan| plan.groups.as_slice());
                    selective_filter_eligible(
                        snapshot, label_name, alias, property, filter, groups, params,
                    )
                    .await?
                }
            };
            if let Some(eligible) = eligible {
                use futures::stream::{self, StreamExt};
                // At most `FILTERED_FLAT_ELIGIBLE_CAP` ids: a few batches,
                // fetched with a small overlap instead of one after another.
                let mut batches = stream::iter(
                    eligible
                        .chunks(VECTOR_FLAT_SCAN_BATCH)
                        .map(|chunk| snapshot.batch_lookup_nodes(label_name, chunk))
                        .collect::<Vec<_>>(),
                )
                .buffered(FILTERED_FLAT_LOOKUP_FANOUT);
                while let Some(views) = batches.next().await {
                    for view in views?.into_iter().flatten() {
                        consider(view)?;
                    }
                    crate::exec::memory::release_storage_rows();
                }
                return Ok(());
            }
        }
        match label {
            Some(label_name) if score_only && snapshot.node_scan_is_disjoint() => {
                // Compacted layout: stream only the embedding column, one row
                // group at a time.
                let projection = projection.clone().unwrap_or_default();
                snapshot
                    .visit_label_with_projection::<_, ExecError>(label_name, &projection, |view| {
                        consider(view)
                    })
                    .await?;
            }
            Some(label_name) => {
                // Overlapping node versions (a backfill rewrote nodes that are not
                // merged yet) or a source filter: reconcile one id-ordered batch
                // at a time instead of materialising the label.
                let mut cursor = snapshot.label_scan_cursor(label_name).await?;
                loop {
                    let mut batch = cursor.next_batch(snapshot, VECTOR_FLAT_SCAN_BATCH).await?;
                    if batch.is_empty() {
                        break;
                    }
                    for mut view in batch.drain(..) {
                        if let Some(requested) = &projection {
                            Arc::make_mut(&mut view.properties)
                                .retain(|name, _| requested.iter().any(|r| r == name));
                        }
                        consider(view)?;
                    }
                    // Only the top-k candidates outlive the batch.
                    crate::exec::memory::release_storage_rows();
                }
            }
            None => {
                for n in snapshot
                    .scan_all_nodes_with_predicates_and_projection(&[], projection.as_deref())
                    .await?
                {
                    consider(n)?;
                }
            }
        }
        Ok(())
    }
    .await;
    if matches!(scan, Err(ExecError::Timeout)) {
        if let Some(message) = building_vector_index_message(snapshot, label, property, distance) {
            return Err(ExecError::IndexBuilding(message));
        }
    }
    scan?;
    let mut scored = top.into_sorted();
    if score_only && materialize == VectorRowMaterialization::IdentityOnly {
        for (_, id, _, row) in scored.iter_mut() {
            row.set(alias.to_string(), node_runtime(*id));
        }
    } else if score_only {
        let ids: Vec<NodeId> = scored.iter().map(|(_, id, _, _)| *id).collect();
        let views = snapshot
            .batch_lookup_nodes(label.unwrap_or(""), &ids)
            .await?;
        for ((_, _, _, row), view) in scored.iter_mut().zip(views) {
            if let Some(view) = view {
                row.set(
                    alias.to_string(),
                    RuntimeValue::Node(Arc::new(NodeValue::from(view))),
                );
            }
        }
    }

    // Build rows in rank order. The source filter already ran before scoring,
    // so truncation takes the top-k of the filtered source.
    let mut out = Vec::with_capacity(query_initial_capacity(limit, scored.len()));
    for (_sort_key, _id, score, mut row) in scored {
        row.set(score_alias.to_string(), RuntimeValue::Float(score));
        out.push(row);
    }
    Ok(out)
}

/// When a vector index covers `(label, property, distance)` but is still
/// building, the message a flat-scan timeout is reported with: which index,
/// how far its build is, and when to retry.
fn building_vector_index_message(
    snapshot: &Snapshot<'_>,
    label: Option<&str>,
    property: &str,
    distance: crate::plan::logical::VectorDistance,
) -> Option<String> {
    use crate::plan::logical::VectorDistance;
    use namidb_storage::manifest::VectorMetric;
    use namidb_storage::search_progress::{index_state, IndexState};
    let label = label?;
    let metric = match distance {
        VectorDistance::Cosine => VectorMetric::Cosine,
        VectorDistance::Dot => VectorMetric::Dot,
        VectorDistance::Euclidean => VectorMetric::Euclidean,
    };
    let manifest = &snapshot.manifest().manifest;
    let descriptor = manifest
        .vector_indexes
        .iter()
        .find(|descriptor| descriptor.matches(label, property, metric))?;
    let (state, percent) = index_state(
        manifest,
        namidb_storage::search_lsm::SearchLsmKind::Vector,
        &descriptor.name,
    );
    (state == IndexState::Building).then(|| {
        format!(
            "vector index `{}` on :{label}({property}) is BUILDING ({percent:.0}% done). Until it \
             is ONLINE a vector search scans every :{label} node, and that scan exceeded the query \
             timeout. Retry when SHOW INDEXES reports the index ONLINE.",
            descriptor.name
        )
    })
}

/// Nodes reconciled per batch by the flat vector scan's cursor.
const VECTOR_FLAT_SCAN_BATCH: usize = 256;

/// Batches of a selective filter's eligible ids the flat vector route looks
/// up concurrently.
/// Id-ordered prefix [`filtered_flat_eligible`] evaluates first when node runs
/// overlap: a filter admitting at least a quarter of the label is proven broad
/// there without reconciling the whole label.
const FILTERED_FLAT_SAMPLE_ROWS: usize = 4 * FILTERED_FLAT_ELIGIBLE_CAP;

const FILTERED_FLAT_LOOKUP_FANOUT: usize = 4;

/// At most this many nodes admitted by a property-only source filter are
/// read whole by the flat vector scan; a less selective filter scans whole
/// nodes as before.
const FILTERED_FLAT_ELIGIBLE_CAP: usize = 4096;
/// Indexed equality filters the vector index cannot apply natively that admit
/// at most this many nodes skip the index search entirely.
#[cfg(feature = "vector-index")]
const FILTERED_FLAT_FIRST_CAP: usize = 1024;

/// The properties of `alias` that `filter` reads, when it reads nothing else
/// of the node: property accesses `alias.p`, literals and parameters combined
/// by operators, `IN`, string tests and null tests. `None` for anything else
/// (the bare node, a function call, another variable, a subquery), so a
/// filter evaluated on just these properties is the same filter.
pub(crate) fn filter_property_projection(
    filter: &Expression,
    alias: &str,
) -> Option<BTreeSet<String>> {
    fn visit(expr: &Expression, alias: &str, out: &mut BTreeSet<String>) -> bool {
        match &expr.kind {
            ExpressionKind::Literal(_) | ExpressionKind::Parameter(_) => true,
            ExpressionKind::Property(access) => match &access.target.kind {
                ExpressionKind::Variable(id) if id.name == alias => {
                    out.insert(access.key.name.clone());
                    true
                }
                _ => false,
            },
            ExpressionKind::Unary { expr, .. } | ExpressionKind::IsNull { expr, .. } => {
                visit(expr, alias, out)
            }
            ExpressionKind::Binary { left, right, .. } => {
                visit(left, alias, out) && visit(right, alias, out)
            }
            ExpressionKind::In { item, list } => visit(item, alias, out) && visit(list, alias, out),
            ExpressionKind::StringTest {
                target, pattern, ..
            } => visit(target, alias, out) && visit(pattern, alias, out),
            ExpressionKind::List(items) => items.iter().all(|item| visit(item, alias, out)),
            _ => false,
        }
    }
    let mut out = BTreeSet::new();
    (visit(filter, alias, &mut out) && !out.is_empty()).then_some(out)
}

/// Ids that contain every node a selective `filter` admits, or `None` when no
/// cheap proof of a small set exists. First from equality/IN groups served by
/// property indexes (a superset of the admitted nodes, since the groups are
/// conjuncts of the filter), then by evaluating a property-only filter on its
/// own columns. The caller re-evaluates the whole filter on each node.
/// Eligibility sets computed once per statement and shared by the legs of a
/// hybrid search: both legs ask for the same `(label, filter)` set, and
/// without the memo each would read the filter's columns on its own.
type EligibilityMemo =
    Arc<std::sync::Mutex<HashMap<String, Arc<tokio::sync::OnceCell<Option<Arc<Vec<NodeId>>>>>>>>;

tokio::task_local! {
    static ELIGIBILITY_MEMO: EligibilityMemo;
}

/// Run `fut` with a fresh eligibility memo in scope (see [`EligibilityMemo`]).
async fn with_eligibility_memo<F: std::future::Future>(fut: F) -> F::Output {
    let fut = MEMBERSHIP_MEMO.scope(MembershipMemo::default(), fut);
    ELIGIBILITY_MEMO
        .scope(EligibilityMemo::default(), fut)
        .await
}

/// The statement's eligibility and membership memos in scope, captured to
/// be shared by a hybrid leg running on another thread (3.6 c-v2, see
/// [`super::parallel_legs`]): both legs then still resolve one filter set
/// once.
pub(crate) struct StatementMemos {
    eligibility: Option<EligibilityMemo>,
    membership: Option<MembershipMemo>,
}

impl StatementMemos {
    pub(crate) fn capture() -> Self {
        Self {
            eligibility: ELIGIBILITY_MEMO.try_with(Arc::clone).ok(),
            membership: MEMBERSHIP_MEMO.try_with(Arc::clone).ok(),
        }
    }

    /// Run `fut` with the captured memos in scope (the same maps).
    pub(crate) async fn scope<F: std::future::Future>(self, fut: F) -> F::Output {
        let fut = async move {
            match self.membership {
                Some(memo) => MEMBERSHIP_MEMO.scope(memo, fut).await,
                None => fut.await,
            }
        };
        match self.eligibility {
            Some(memo) => ELIGIBILITY_MEMO.scope(memo, fut).await,
            None => fut.await,
        }
    }
}

async fn selective_filter_eligible(
    snapshot: &Snapshot<'_>,
    label: &str,
    alias: &str,
    vector_property: &str,
    filter: &Expression,
    groups: &[(String, Vec<CoreValue>)],
    params: &Params,
) -> Result<Option<Vec<NodeId>>, ExecError> {
    note_filter_groups(snapshot, label, groups);
    // A filter on the vector property is declined by one leg and not the
    // other, so it never shares a memo entry.
    let shareable = filter_property_projection(filter, alias)
        .is_some_and(|properties| !properties.contains(vector_property));
    // The key is the resolved filter: procedure filters arrive as literal
    // values already; a `$param` the expression still references is keyed by
    // its bound value, so one statement shape with other values is another
    // entry.
    let key = shareable.then(|| {
        let mut key = format!("{label}\u{0}{alias}\u{0}{filter:?}\u{0}{groups:?}");
        if key.contains("Parameter(") {
            let bound: Vec<String> = params
                .iter()
                .filter(|(name, _)| key.contains(&format!("Parameter({name:?})")))
                .map(|(name, value)| format!("{name:?}={value:?}"))
                .collect();
            for value in bound {
                key.push('\u{0}');
                key.push_str(&value);
            }
        }
        key
    });
    // Across statements only when the snapshot names its node data (no
    // staged writes in front of the search).
    let snapshot_key = key.as_ref().and_then(|key| {
        snapshot
            .node_data_identity()
            .map(|identity| (identity, key.clone()))
    });
    if let Some(snapshot_key) = &snapshot_key {
        if let Some(shared) = eligibility_cache_get(snapshot_key) {
            return Ok(shared.map(|ids| ids.as_ref().clone()));
        }
    }
    let cell = key.and_then(|key| {
        ELIGIBILITY_MEMO
            .try_with(|memo| {
                memo.lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .entry(key)
                    .or_default()
                    .clone()
            })
            .ok()
    });
    let Some(cell) = cell else {
        let ids = selective_filter_eligible_uncached(
            snapshot,
            label,
            alias,
            vector_property,
            filter,
            groups,
            params,
        )
        .await?;
        if let Some(snapshot_key) = snapshot_key {
            eligibility_cache_put(snapshot_key, ids.clone().map(Arc::new));
        }
        return Ok(ids);
    };
    let shared = cell
        .get_or_try_init(|| async {
            selective_filter_eligible_uncached(
                snapshot,
                label,
                alias,
                vector_property,
                filter,
                groups,
                params,
            )
            .await
            .map(|ids| ids.map(Arc::new))
        })
        .await?;
    if let Some(snapshot_key) = snapshot_key {
        eligibility_cache_put(snapshot_key, shared.clone());
    }
    Ok(shared.as_ref().map(|ids| ids.as_ref().clone()))
}

/// `((namespace, manifest version, node generation), filter key)`.
type EligibilityCacheKey = (namidb_storage::NodeDataIdentity, String);

/// Eligibility sets of recent statements, reused by a later statement over
/// the same node data with the same literal filter. A few dozen entries of
/// at most [`FILTERED_FLAT_ELIGIBLE_CAP`] ids each.
const ELIGIBILITY_CACHE_ENTRIES: usize = 64;

#[allow(clippy::type_complexity)]
fn eligibility_cache() -> &'static std::sync::Mutex<
    std::collections::VecDeque<(EligibilityCacheKey, Option<Arc<Vec<NodeId>>>)>,
> {
    static CACHE: std::sync::OnceLock<
        std::sync::Mutex<
            std::collections::VecDeque<(EligibilityCacheKey, Option<Arc<Vec<NodeId>>>)>,
        >,
    > = std::sync::OnceLock::new();
    CACHE.get_or_init(Default::default)
}

static ELIGIBILITY_CACHE_HITS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Statements that reused a cached filter eligibility set (process total).
#[doc(hidden)]
pub fn eligibility_cache_hits() -> u64 {
    ELIGIBILITY_CACHE_HITS.load(std::sync::atomic::Ordering::Relaxed)
}

fn eligibility_cache_get(key: &EligibilityCacheKey) -> Option<Option<Arc<Vec<NodeId>>>> {
    let mut cache = eligibility_cache()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let position = cache.iter().position(|(cached, _)| cached == key)?;
    ELIGIBILITY_CACHE_HITS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let entry = cache.remove(position)?;
    let value = entry.1.clone();
    cache.push_back(entry);
    Some(value)
}

fn eligibility_cache_put(key: EligibilityCacheKey, value: Option<Arc<Vec<NodeId>>>) {
    let mut cache = eligibility_cache()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some(position) = cache.iter().position(|(cached, _)| *cached == key) {
        cache.remove(position);
    }
    cache.push_back((key, value));
    while cache.len() > ELIGIBILITY_CACHE_ENTRIES {
        cache.pop_front();
    }
}

/// The `label` nodes a property-only filter admits, read once from the
/// filter's own columns (never whole records), in id order. Residual filter
/// checks of search candidates become a lookup in it instead of a node
/// hydration, and its size gives the filter's selectivity.
pub(crate) struct FilterMembership {
    ids: Arc<Vec<NodeId>>,
    /// Live `label` nodes the scan visited (for a set resolved through a
    /// property index, the label's population as the manifest counts it).
    #[cfg_attr(
        not(any(feature = "vector-index", feature = "text-index")),
        allow(dead_code)
    )]
    visited: usize,
    /// Resolved through a property index ([`seek_filter_membership`]) rather
    /// than read from the filter's columns. Cached across statements like a
    /// column set (resolving it again pays a posting read and a lookup per
    /// candidate, remote fetches on a cold object-store cache), but answered
    /// from the cache only while the index route is enabled.
    from_index: bool,
}

// Only the index-backed search legs consult the set by id.
#[cfg_attr(
    not(any(feature = "vector-index", feature = "text-index")),
    allow(dead_code)
)]
impl FilterMembership {
    fn contains(&self, id: &NodeId) -> bool {
        self.ids.binary_search(id).is_ok()
    }

    /// Admitted share of the label, at least one node's worth.
    fn selectivity(&self) -> f64 {
        (self.ids.len().max(1) as f64 / self.visited.max(1) as f64).min(1.0)
    }

    fn bytes(&self) -> usize {
        self.ids.len().saturating_mul(std::mem::size_of::<NodeId>()) + 64
    }
}

type MembershipMemo = Arc<
    std::sync::Mutex<HashMap<String, Arc<tokio::sync::OnceCell<Option<Arc<FilterMembership>>>>>>,
>;

tokio::task_local! {
    static MEMBERSHIP_MEMO: MembershipMemo;
}

/// Largest membership set kept (`NAMIDB_FILTER_MEMBERSHIP_MAX_IDS`, default
/// 4M ids = 64 MiB); a filter admitting more falls back to hydrating.
fn filter_membership_max_ids() -> usize {
    static MAX: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *MAX.get_or_init(|| {
        std::env::var("NAMIDB_FILTER_MEMBERSHIP_MAX_IDS")
            .ok()
            .and_then(|value| value.trim().parse().ok())
            .unwrap_or(4 << 20)
    })
}

/// Bytes the cross-statement membership cache holds at most
/// (`NAMIDB_FILTER_CACHE_MAX_BYTES`, default 64 MiB; 0 disables it).
fn filter_cache_max_bytes() -> usize {
    static MAX: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *MAX.get_or_init(|| {
        std::env::var("NAMIDB_FILTER_CACHE_MAX_BYTES")
            .ok()
            .and_then(|value| value.trim().parse().ok())
            .unwrap_or(64 << 20)
    })
}

/// Resolved key of a property-only filter: label, alias, the expression
/// and the bound value of every `$param` it references.
fn resolved_filter_key(label: &str, alias: &str, filter: &Expression, params: &Params) -> String {
    let mut key = format!("{label}\u{0}{alias}\u{0}{filter:?}");
    if key.contains("Parameter(") {
        let bound: Vec<String> = params
            .iter()
            .filter(|(name, _)| key.contains(&format!("Parameter({name:?})")))
            .map(|(name, value)| format!("{name:?}={value:?}"))
            .collect();
        for value in bound {
            key.push('\u{0}');
            key.push_str(&value);
        }
    }
    key
}

type MembershipCacheKey = (namidb_storage::NodeDataIdentity, String);

#[allow(clippy::type_complexity)]
fn membership_cache() -> &'static std::sync::Mutex<(
    std::collections::VecDeque<(MembershipCacheKey, Option<Arc<FilterMembership>>)>,
    usize,
)> {
    static CACHE: std::sync::OnceLock<
        std::sync::Mutex<(
            std::collections::VecDeque<(MembershipCacheKey, Option<Arc<FilterMembership>>)>,
            usize,
        )>,
    > = std::sync::OnceLock::new();
    CACHE.get_or_init(Default::default)
}

fn membership_entry_bytes(
    value: &Option<Arc<FilterMembership>>,
    key: &MembershipCacheKey,
) -> usize {
    value.as_ref().map_or(0, |m| m.bytes()) + key.1.len() + 64
}

fn membership_cache_get(key: &MembershipCacheKey) -> Option<Option<Arc<FilterMembership>>> {
    let mut guard = membership_cache()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let (entries, _) = &mut *guard;
    let position = entries.iter().position(|(cached, _)| cached == key)?;
    let entry = entries.remove(position)?;
    let value = entry.1.clone();
    entries.push_back(entry);
    ELIGIBILITY_CACHE_HITS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    Some(value)
}

fn membership_cache_put(key: MembershipCacheKey, value: Option<Arc<FilterMembership>>) {
    let budget = filter_cache_max_bytes();
    let bytes = membership_entry_bytes(&value, &key);
    if bytes > budget {
        return;
    }
    let mut guard = membership_cache()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let (entries, used) = &mut *guard;
    if let Some(position) = entries.iter().position(|(cached, _)| *cached == key) {
        if let Some((old_key, old)) = entries.remove(position) {
            *used = used.saturating_sub(membership_entry_bytes(&old, &old_key));
        }
    }
    *used += bytes;
    entries.push_back((key, value));
    while *used > budget {
        let Some((old_key, old)) = entries.pop_front() else {
            break;
        };
        *used = used.saturating_sub(membership_entry_bytes(&old, &old_key));
    }
}

/// [`FilterMembership`] of a property-only `filter` over `label`: shared by
/// the legs of one statement, and cached across statements over the same
/// node data (see [`Snapshot::node_data_identity`]). `None` when the filter
/// reads more than node properties (or the vector property) or admits more
/// than [`filter_membership_max_ids`] nodes.
async fn filter_membership(
    snapshot: &Snapshot<'_>,
    label: &str,
    alias: &str,
    vector_property: &str,
    filter: &Expression,
    params: &Params,
) -> Result<Option<Arc<FilterMembership>>, ExecError> {
    let Some(properties) = filter_property_projection(filter, alias)
        .filter(|properties| vector_property.is_empty() || !properties.contains(vector_property))
    else {
        return Ok(None);
    };
    let key = resolved_filter_key(label, alias, filter, params);
    let snapshot_key = snapshot
        .node_data_identity()
        .map(|identity| (identity, key.clone()));
    if let Some(snapshot_key) = &snapshot_key {
        if let Some(cached) = membership_cache_get(snapshot_key) {
            // A set the index route built is not an answer once that route
            // is turned off (`NAMIDB_FILTER_MEMBERSHIP_SEEK_CAP=0`): the
            // column read below replaces it.
            let from_index = cached.as_ref().is_some_and(|m| m.from_index);
            if !(from_index && filter_membership_seek_cap() == 0) {
                if from_index {
                    MEMBERSHIP_SEEK_CACHED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                }
                return Ok(cached);
            }
        }
    }
    let fresh_key = key.clone();
    let compute = || async {
        // A set kept for this filter across flushes (built from the columns
        // or through the index) is carried or patched before anything is
        // looked up; a filter seen for the first time resolves through a
        // property index when an equality/IN conjunct is served by one
        // (`compute_fresh_filter_membership`).
        compute_fresh_filter_membership(
            snapshot,
            label,
            alias,
            &properties,
            filter,
            params,
            &fresh_key,
        )
        .await
    };
    let cell = MEMBERSHIP_MEMO
        .try_with(|memo| {
            memo.lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .entry(key)
                .or_default()
                .clone()
        })
        .ok();
    let membership = match cell {
        Some(cell) => cell.get_or_try_init(compute).await?.clone(),
        None => compute().await?,
    };
    // The key names the node data exactly (a committed mutation or a new
    // manifest version changes it), so a set from either route stays valid
    // for as long as the key matches.
    if let Some(snapshot_key) = snapshot_key {
        membership_cache_put(snapshot_key, membership.clone());
    }
    Ok(membership)
}

/// Largest set [`seek_filter_membership`] resolves through a property index
/// (`NAMIDB_FILTER_MEMBERSHIP_SEEK_CAP`, `0` disables the route), default
/// [`FILTERED_FLAT_ELIGIBLE_CAP`].
///
/// Every candidate the seek confirms is looked up whole, so the cap bounds
/// that hydration. At or below [`FILTERED_FLAT_ELIGIBLE_CAP`] every consumer
/// of the set treats the filter as selective and scores exactly those nodes
/// (the selective sparse route, the flat vector route), so the lookups the
/// seek pays are the ones the consumer pays next, from the node cache. Above
/// it a consumer only asks the set `contains`, and one read of the filter's
/// columns, kept across statements, costs less than thousands of lookups per
/// statement.
fn filter_membership_seek_cap() -> usize {
    static CAP: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let cap = *CAP.get_or_init(|| {
        std::env::var("NAMIDB_FILTER_MEMBERSHIP_SEEK_CAP")
            .ok()
            .and_then(|value| value.trim().parse().ok())
            .unwrap_or(FILTERED_FLAT_ELIGIBLE_CAP)
    });
    if MEMBERSHIP_SEEK_DISABLED.load(std::sync::atomic::Ordering::Relaxed) {
        return 0;
    }
    match SEEK_CAP_OVERRIDE.load(std::sync::atomic::Ordering::Relaxed) {
        usize::MAX => cap,
        overridden => overridden,
    }
}

/// `usize::MAX`: no test override of the seek cap.
static SEEK_CAP_OVERRIDE: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(usize::MAX);

/// Test hook: the fixed seek cap (`None` restores the configured one).
/// Process-wide; tests that use it must not run concurrently with others.
#[doc(hidden)]
pub fn set_filter_membership_seek_cap_for_tests(cap: Option<usize>) {
    SEEK_CAP_OVERRIDE.store(
        cap.unwrap_or(usize::MAX),
        std::sync::atomic::Ordering::Relaxed,
    );
}

/// Smallest population-relative seek budget: below it either route is cheap.
const FILTER_MEMBERSHIP_SEEK_MIN_BUDGET: usize = 256;

/// `u64::MAX`: no test override of the population divisor.
static SEEK_POPULATION_DIVISOR_OVERRIDE: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(u64::MAX);

/// The share of a label a seek may examine is `1 / divisor`
/// (`NAMIDB_FILTER_MEMBERSHIP_SEEK_POPULATION_DIVISOR`, default 64; `0`
/// leaves only the fixed cap). Measured on a remote object store, a candidate
/// lookup costs about a third of a fetch and a column read about
/// `population / 150` fetches, so the routes break even near 1/50.
fn filter_membership_seek_population_divisor() -> u64 {
    let overridden = SEEK_POPULATION_DIVISOR_OVERRIDE.load(std::sync::atomic::Ordering::Relaxed);
    if overridden != u64::MAX {
        return overridden;
    }
    static DIVISOR: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *DIVISOR.get_or_init(|| {
        std::env::var("NAMIDB_FILTER_MEMBERSHIP_SEEK_POPULATION_DIVISOR")
            .ok()
            .and_then(|value| value.trim().parse().ok())
            .unwrap_or(64)
    })
}

/// Candidates a seek may examine: the fixed `cap`, lowered to a share of a
/// known label `population` (never below
/// [`FILTER_MEMBERSHIP_SEEK_MIN_BUDGET`]).
#[doc(hidden)]
pub fn filter_membership_seek_budget(cap: usize, population: Option<u64>, divisor: u64) -> usize {
    match population {
        Some(population) if divisor > 0 => {
            let share = usize::try_from(population / divisor).unwrap_or(usize::MAX);
            cap.min(share.max(FILTER_MEMBERSHIP_SEEK_MIN_BUDGET))
        }
        _ => cap,
    }
}

/// Test hook: the population divisor (`None` restores the configured one).
/// Process-wide; tests that use it must not run concurrently with others.
#[doc(hidden)]
pub fn set_filter_membership_seek_population_divisor(divisor: Option<u64>) {
    SEEK_POPULATION_DIVISOR_OVERRIDE.store(
        divisor.unwrap_or(u64::MAX),
        std::sync::atomic::Ordering::Relaxed,
    );
}

/// Under-filled widening rounds after which a filtered vector search with a
/// known membership scores the members exactly from the index's codes
/// (`Snapshot::try_vector_search_members`) instead of widening further.
/// `NAMIDB_VECTOR_MEMBER_SCAN_AFTER_ROUNDS`, default 1; `0` disables it.
///
/// One code pass costs about what probing every leaf costs, whatever the
/// members' distance to the query; each further widening round costs a wider
/// probe and, past the last round, an exact scan of every node. A member set
/// that the first, selectivity-sized round under-fills is small or far from
/// the query, and further rounds rarely fill it.
#[cfg(feature = "vector-index")]
fn vector_member_scan_after_rounds() -> usize {
    if VECTOR_MEMBER_SCAN_DISABLED.load(std::sync::atomic::Ordering::Relaxed) {
        return 0;
    }
    static ROUNDS: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *ROUNDS.get_or_init(|| {
        std::env::var("NAMIDB_VECTOR_MEMBER_SCAN_AFTER_ROUNDS")
            .ok()
            .and_then(|value| value.trim().parse().ok())
            .unwrap_or(1)
    })
}

static VECTOR_MEMBER_SCANS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static VECTOR_MEMBER_SCAN_DISABLED: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// Whether the member routes (the 3.6 member probe and the 3.5.3 member
/// scan) may answer; [`set_vector_member_scan_enabled`] turns both off.
#[cfg(feature = "vector-index")]
fn vector_member_routes_enabled() -> bool {
    !VECTOR_MEMBER_SCAN_DISABLED.load(std::sync::atomic::Ordering::Relaxed)
}

/// Largest node batch the index route hydrates (or re-scores) in one call
/// when the hydration pipeline is on.
#[cfg(feature = "vector-index")]
const VECTOR_HYDRATE_CHUNK: usize = 1024;

/// Which route answered one vector search and how many index probes it
/// made, for the route counters and the hybrid timing log.
#[derive(Debug, Default, Clone, Copy)]
struct VectorRouteNote {
    #[cfg_attr(not(feature = "vector-index"), allow(dead_code))]
    route: Option<crate::exec::vector_routes::Route>,
    #[cfg_attr(not(feature = "vector-index"), allow(dead_code))]
    rounds: usize,
}

/// Whether `filter` holds a conjunct that is not a lossless String/Bool
/// equality group (what [`natural_vector_prefilter`] extracts): a range, a
/// numeric equality, a negation, a disjunction... Only such a residual can
/// dilute a probe the index restricts by its native groups.
#[cfg(feature = "vector-index")]
fn filter_has_residual(filter: &Expression, alias: &str, params: &Params) -> bool {
    use crate::parser::ast::BinaryOp;
    match &filter.kind {
        ExpressionKind::Binary {
            op: BinaryOp::And,
            left,
            right,
        } => filter_has_residual(left, alias, params) || filter_has_residual(right, alias, params),
        _ => natural_vector_prefilter(filter, alias, params).groups.len() != 1,
    }
}

/// Turn the member scan off or back on process-wide (the widening route then
/// answers alone; for differential tests and benchmarks). Off also turns off
/// the 3.6 member probe.
pub fn set_vector_member_scan_enabled(enabled: bool) {
    VECTOR_MEMBER_SCAN_DISABLED.store(!enabled, std::sync::atomic::Ordering::Relaxed);
}

/// Filtered vector searches answered by a member scan since process start.
pub fn vector_member_scans() -> u64 {
    VECTOR_MEMBER_SCANS.load(std::sync::atomic::Ordering::Relaxed)
}

static MEMBERSHIP_SEEK_DISABLED: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);
static MEMBERSHIP_SEEK_SERVED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// Statements a set the index route built answered without a new seek (from
/// the per-snapshot cache, or carried or patched across flushes).
static MEMBERSHIP_SEEK_CACHED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static MEMBERSHIP_SEEK_DECLINED: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);
/// Seeks declined because the label-relative budget, lower than the fixed
/// cap, was exceeded: the columns were read instead.
static MEMBERSHIP_SEEK_DECLINED_BUDGET: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

/// Statements a set the index route built answered without a new seek: from
/// the per-snapshot cache, or carried or patched across flushes and
/// compactions.
#[doc(hidden)]
pub fn filter_membership_seek_cache_hits() -> u64 {
    MEMBERSHIP_SEEK_CACHED.load(std::sync::atomic::Ordering::Relaxed)
}

/// Seeks declined by the label-relative budget (process total).
#[doc(hidden)]
pub fn filter_membership_seek_budget_declines() -> u64 {
    MEMBERSHIP_SEEK_DECLINED_BUDGET.load(std::sync::atomic::Ordering::Relaxed)
}

/// Filter membership sets `(resolved through a property index, declined by
/// it and read from the filter's columns instead)` (process totals; budget
/// declines are counted apart). A filter with no equality/IN conjunct is
/// counted in neither.
#[doc(hidden)]
pub fn filter_membership_seeks() -> (u64, u64) {
    use std::sync::atomic::Ordering::Relaxed;
    (
        MEMBERSHIP_SEEK_SERVED.load(Relaxed),
        MEMBERSHIP_SEEK_DECLINED.load(Relaxed),
    )
}

/// Test hook: turn the property-index membership route off (`false`) or back
/// on, process-wide, so a test can compare it with the column read on the
/// same snapshot. Tests that use it must not run concurrently with others.
#[doc(hidden)]
pub fn set_filter_membership_seek_enabled(enabled: bool) {
    MEMBERSHIP_SEEK_DISABLED.store(!enabled, std::sync::atomic::Ordering::Relaxed);
}

/// The equality/IN conjuncts of a filter a property index can seek: `(the
/// property, its alternatives)` per conjunct, in filter order, and whether
/// the filter is nothing but one such conjunct.
struct FilterSeekPlan {
    groups: Vec<(String, Vec<CoreValue>)>,
    single_group: bool,
}

/// A literal the equality sidecars key the way Cypher equality compares it.
/// Numbers are included: storage keys `I64(1)` and `F64(1.0)` alike (they are
/// one Cypher value), confirms each candidate with Cypher equality, and
/// declines the probe where it cannot honour that (a sidecar predating
/// numeric postings, or a write transaction's overlay, which keys them
/// apart). NaN equals nothing and has no key. `null` equals nothing either;
/// storage answers it with no ids.
fn seek_probe_value(value: &RuntimeValue) -> Option<CoreValue> {
    match value {
        RuntimeValue::Null => Some(CoreValue::Null),
        RuntimeValue::String(text) => Some(CoreValue::Str(text.clone())),
        other => indexable_probe_value(other),
    }
}

fn filter_seek_plan(filter: &Expression, alias: &str, params: &Params) -> Option<FilterSeekPlan> {
    use crate::parser::ast::BinaryOp;

    fn conjuncts<'a>(expr: &'a Expression, out: &mut Vec<&'a Expression>) {
        match &expr.kind {
            ExpressionKind::Binary {
                op: BinaryOp::And,
                left,
                right,
            } => {
                conjuncts(left, out);
                conjuncts(right, out);
            }
            _ => out.push(expr),
        }
    }
    fn property<'a>(expr: &'a Expression, alias: &str) -> Option<&'a str> {
        let ExpressionKind::Property(access) = &expr.kind else {
            return None;
        };
        let ExpressionKind::Variable(target) = &access.target.kind else {
            return None;
        };
        (target.name == alias).then_some(access.key.name.as_str())
    }
    fn constant(expr: &Expression, params: &Params) -> Option<RuntimeValue> {
        let literal = |expr: &Expression| {
            matches!(
                &expr.kind,
                ExpressionKind::Literal(_) | ExpressionKind::Parameter(_)
            )
        };
        let constant = match &expr.kind {
            ExpressionKind::List(items) => items.iter().all(literal),
            _ => literal(expr),
        };
        constant
            .then(|| evaluate(expr, &Row::new(), params).ok())
            .flatten()
    }

    let mut terms = Vec::new();
    conjuncts(filter, &mut terms);
    let mut groups = Vec::new();
    for term in &terms {
        let group = match &term.kind {
            ExpressionKind::Binary {
                op: BinaryOp::Eq,
                left,
                right,
            } => property(left, alias)
                .map(|p| (p, right.as_ref()))
                .or_else(|| property(right, alias).map(|p| (p, left.as_ref())))
                .and_then(|(p, value)| {
                    let value = seek_probe_value(&constant(value, params)?)?;
                    Some((p.to_string(), vec![value]))
                }),
            ExpressionKind::In { item, list } => property(item, alias).and_then(|p| {
                let RuntimeValue::List(values) = constant(list, params)? else {
                    return None;
                };
                let values = values
                    .iter()
                    .map(seek_probe_value)
                    .collect::<Option<Vec<_>>>()?;
                Some((p.to_string(), values))
            }),
            _ => None,
        };
        groups.extend(group);
    }
    (!groups.is_empty()).then_some(FilterSeekPlan {
        single_group: terms.len() == 1 && groups.len() == 1,
        groups,
    })
}

/// [`FilterMembership`] of a property-only `filter` resolved through a
/// property index instead of a read of the filter's columns over the whole
/// label: the nodes one of its equality/IN conjuncts admits, from that
/// property's equality postings, each confirmed on its current version (so
/// unflushed rows, deletes, moved values and a transaction's own writes are
/// all seen), with the rest of the filter evaluated on exactly those nodes.
///
/// The conjunct is a superset of what the whole filter admits, so the set is
/// exact. The first conjunct whose postings hold at most
/// [`filter_membership_seek_cap`] nodes is used. `None` (the caller reads the
/// columns) when the filter has no such conjunct: none indexed, a posting
/// set over the cap, or a probe storage cannot serve exactly.
async fn seek_filter_membership(
    snapshot: &Snapshot<'_>,
    label: &str,
    alias: &str,
    properties: &BTreeSet<String>,
    filter: &Expression,
    params: &Params,
) -> Result<Option<Arc<FilterMembership>>, ExecError> {
    use std::sync::atomic::Ordering::Relaxed;
    let cap = filter_membership_seek_cap();
    if cap == 0 || label.is_empty() {
        return Ok(None);
    }
    let Some(plan) = filter_seek_plan(filter, alias, params) else {
        return Ok(None);
    };
    // Each candidate costs a lookup of its current version, a column read
    // costs in proportion to the label: past a share of the label the read
    // is cheaper. The population comes from the manifest only; when it is
    // unknown the fixed cap alone applies.
    let budget = filter_membership_seek_budget(
        cap,
        snapshot.manifest_label_population(label),
        filter_membership_seek_population_divisor(),
    );
    let started = std::time::Instant::now();
    let failure: std::sync::Mutex<Option<ExecError>> = std::sync::Mutex::new(None);
    let examined = std::sync::atomic::AtomicUsize::new(0);
    let keep = |view: &namidb_storage::NodeView| -> bool {
        examined.fetch_add(1, Relaxed);
        if !view.labels.contains(label) {
            return false;
        }
        if plan.single_group {
            // Storage confirmed the equality itself: that is the filter.
            return true;
        }
        let projected = namidb_storage::NodeView {
            id: view.id,
            labels: view.labels.clone(),
            properties: properties
                .iter()
                .filter_map(|p| view.properties.get(p).map(|v| (p.clone(), v.clone())))
                .collect::<std::collections::BTreeMap<_, _>>()
                .into(),
            lsn: view.lsn,
            schema_version: view.schema_version,
        };
        let mut row = Row::new();
        row.set(
            alias.to_string(),
            RuntimeValue::Node(Arc::new(NodeValue::from(projected))),
        );
        match evaluate(filter, &row, params) {
            Ok(value) => value.as_bool() == Some(true),
            Err(error) => {
                failure
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .get_or_insert(error.into());
                false
            }
        }
    };
    let forecast = filter_membership_speculation() != FilterMembershipSpeculation::On;
    for (property, alternatives) in &plan.groups {
        crate::exec::limits::check_deadline()?;
        if forecast
            && group_forecast(snapshot, label, property, alternatives, budget)
                == SeekForecast::Declines
        {
            // Postings this process already knows put the conjunct over the
            // budget (or its index cannot answer): the lookups would decline
            // when they reached that value. Skip the probes before it.
            MEMBERSHIP_SEEK_FORECAST_SKIPS.fetch_add(1, Relaxed);
            continue;
        }
        examined.store(0, Relaxed);
        let mut ids: Vec<NodeId> = Vec::new();
        let mut complete = true;
        if alternatives.len() > 1 && filter_membership_seek_multi_value() {
            // One lookup for all the alternatives: each sidecar is probed
            // once, and the budget bounds their postings together.
            MEMBERSHIP_SEEK_MULTI_VALUE.fetch_add(1, Relaxed);
            match snapshot
                .indexed_node_ids_by_property_values_capped_where(
                    label,
                    property,
                    alternatives,
                    budget,
                    &keep,
                )
                .await?
            {
                Some(found) => ids = found,
                None => complete = false,
            }
        } else {
            for value in alternatives {
                // A posting over the remaining budget declines before any
                // lookup.
                let remaining = budget.saturating_sub(examined.load(Relaxed));
                match snapshot
                    .indexed_node_ids_by_property_value_capped_where(
                        label, property, value, remaining, &keep,
                    )
                    .await?
                {
                    Some(found) => ids.extend(found),
                    None => {
                        complete = false;
                        break;
                    }
                }
            }
        }
        if let Some(error) = failure
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .take()
        {
            return Err(error);
        }
        if !complete {
            continue;
        }
        ids.sort_unstable();
        ids.dedup();
        MEMBERSHIP_SEEK_SERVED.fetch_add(1, Relaxed);
        let population = usize::try_from(snapshot.label_population_estimate(label))
            .unwrap_or(usize::MAX)
            .max(ids.len());
        tracing::debug!(
            target: "namidb::search_timing",
            label,
            property = %property,
            admitted = ids.len(),
            population,
            ms = started.elapsed().as_secs_f64() * 1e3,
            "filter membership resolved through a property index"
        );
        return Ok(Some(Arc::new(FilterMembership {
            ids: Arc::new(ids),
            visited: population,
            from_index: true,
        })));
    }
    if budget < cap {
        // The label-relative budget, not the fixed cap, was the bound.
        MEMBERSHIP_SEEK_DECLINED_BUDGET.fetch_add(1, Relaxed);
    } else {
        MEMBERSHIP_SEEK_DECLINED.fetch_add(1, Relaxed);
    }
    Ok(None)
}

static MEMBERSHIP_SPECULATIVE_USED: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);
static MEMBERSHIP_SPECULATIVE_DROPPED: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

/// Speculative column reads started next to an index seek: `(used, because
/// the seek declined; dropped, because the seek served)` (process totals).
#[doc(hidden)]
pub fn filter_membership_seek_speculation() -> (u64, u64) {
    use std::sync::atomic::Ordering::Relaxed;
    (
        MEMBERSHIP_SPECULATIVE_USED.load(Relaxed),
        MEMBERSHIP_SPECULATIVE_DROPPED.load(Relaxed),
    )
}

static MEMBERSHIP_SPECULATION_SKIPPED_LOAD: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);
static MEMBERSHIP_SPECULATION_SKIPPED_OFF: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);
static MEMBERSHIP_SPECULATION_SKIPPED_KNOWN_SERVES: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);
static MEMBERSHIP_SPECULATION_SKIPPED_KNOWN_DECLINES: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);
static MEMBERSHIP_SEEK_FORECAST_SKIPS: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);
/// Wall time speculative column reads ran before a serving seek dropped
/// them, in nanoseconds.
static MEMBERSHIP_SPECULATIVE_DROPPED_NANOS: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

/// Process totals of speculative column reads not started where the label
/// allowed one, and of seek conjuncts skipped from known posting lengths.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct FilterMembershipSpeculationSkips {
    /// The process was loaded ([`namidb_storage::load::speculation_allowed`]).
    pub load: u64,
    /// `NAMIDB_FILTER_MEMBERSHIP_SPECULATION=off`.
    pub off: u64,
    /// Known posting lengths showed the seek would serve.
    pub known_serves: u64,
    /// Known posting lengths showed the seek would decline (so the column
    /// read runs at once, alone).
    pub known_declines: u64,
    /// Seek conjuncts skipped without probing because known posting lengths
    /// put them over the budget.
    pub seek_conjuncts_skipped: u64,
}

#[doc(hidden)]
pub fn filter_membership_speculation_skips() -> FilterMembershipSpeculationSkips {
    use std::sync::atomic::Ordering::Relaxed;
    FilterMembershipSpeculationSkips {
        load: MEMBERSHIP_SPECULATION_SKIPPED_LOAD.load(Relaxed),
        off: MEMBERSHIP_SPECULATION_SKIPPED_OFF.load(Relaxed),
        known_serves: MEMBERSHIP_SPECULATION_SKIPPED_KNOWN_SERVES.load(Relaxed),
        known_declines: MEMBERSHIP_SPECULATION_SKIPPED_KNOWN_DECLINES.load(Relaxed),
        seek_conjuncts_skipped: MEMBERSHIP_SEEK_FORECAST_SKIPS.load(Relaxed),
    }
}

/// Seconds speculative column reads ran before the seek next to them served
/// and they were dropped (process total): the work speculation threw away.
#[doc(hidden)]
pub fn filter_membership_speculative_dropped_seconds() -> f64 {
    MEMBERSHIP_SPECULATIVE_DROPPED_NANOS.load(std::sync::atomic::Ordering::Relaxed) as f64 / 1e9
}

static MEMBERSHIP_SEEK_MULTI_VALUE: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

/// IN conjuncts a filter membership seek looked up as one multi-value lookup
/// (process total).
#[doc(hidden)]
pub fn filter_membership_seek_multi_value_lookups() -> u64 {
    MEMBERSHIP_SEEK_MULTI_VALUE.load(std::sync::atomic::Ordering::Relaxed)
}

/// Test override of [`filter_membership_seek_multi_value`]: 0 none, 1 on,
/// 2 off.
static MEMBERSHIP_SEEK_MULTI_VALUE_OVERRIDE: std::sync::atomic::AtomicU8 =
    std::sync::atomic::AtomicU8::new(0);

/// Test hook: force the multi-value IN lookup on or off (`None` restores
/// `NAMIDB_FILTER_MEMBERSHIP_SEEK_MULTI_VALUE`).
#[doc(hidden)]
pub fn set_filter_membership_seek_multi_value_for_tests(enabled: Option<bool>) {
    MEMBERSHIP_SEEK_MULTI_VALUE_OVERRIDE.store(
        match enabled {
            None => 0,
            Some(true) => 1,
            Some(false) => 2,
        },
        std::sync::atomic::Ordering::Relaxed,
    );
}

/// Whether a seek looks an IN conjunct up as one lookup for all its values
/// (`NAMIDB_FILTER_MEMBERSHIP_SEEK_MULTI_VALUE`, default on; `0`/`off` looks
/// the values up one after the other, as 3.5.4 did).
fn filter_membership_seek_multi_value() -> bool {
    match MEMBERSHIP_SEEK_MULTI_VALUE_OVERRIDE.load(std::sync::atomic::Ordering::Relaxed) {
        1 => return true,
        2 => return false,
        _ => {}
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(
            std::env::var("NAMIDB_FILTER_MEMBERSHIP_SEEK_MULTI_VALUE")
                .ok()
                .map(|value| value.trim().to_ascii_lowercase())
                .as_deref(),
            Some("0" | "off" | "false" | "no")
        )
    })
}

/// What the posting lengths this process already knows say about a seek.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SeekForecast {
    /// It serves (barring a probe error): every posting of a conjunct is
    /// known and they fit the budget together.
    Serves,
    /// It declines: every conjunct has a value whose known postings alone
    /// exceed the budget, or that its index cannot answer.
    Declines,
    /// Not known without probing.
    Unknown,
}

/// [`SeekForecast`] of one conjunct (`property` IN `alternatives`).
///
/// The seek looks the alternatives up in turn, each capped at what the
/// budget has left, and a capped lookup declines once the postings it would
/// merge exceed its cap. So one alternative whose known postings alone
/// exceed the budget declines the conjunct whatever the others hold, and
/// alternatives whose postings are all known and sum to at most the budget
/// never exceed what is left for each. When the alternatives are looked up
/// as one multi-value lookup, it also declines once the known postings of
/// its distinct keys together exceed the budget.
fn group_forecast(
    snapshot: &Snapshot<'_>,
    label: &str,
    property: &str,
    alternatives: &[CoreValue],
    budget: usize,
) -> SeekForecast {
    use namidb_storage::PostingBound;
    let mut total = 0usize;
    // Postings of the distinct posting keys (the multi-value lookup probes
    // `1` and `1.0`, or a repeated value, once).
    let mut at_least = 0usize;
    let mut keys: Vec<String> = Vec::new();
    let mut all_known = true;
    for value in alternatives {
        let bound = snapshot.equality_posting_bound(label, property, value);
        let first_of_key = match namidb_storage::cache::encode_equality_property_value(value) {
            Some(key) if !keys.contains(&key) => {
                keys.push(key);
                true
            }
            _ => false,
        };
        match bound {
            PostingBound::Unavailable => return SeekForecast::Declines,
            PostingBound::Known(n) | PostingBound::AtLeast(n) if n > budget => {
                return SeekForecast::Declines;
            }
            PostingBound::Known(n) => {
                total = total.saturating_add(n);
                if first_of_key {
                    at_least = at_least.saturating_add(n);
                }
            }
            PostingBound::AtLeast(n) => {
                if first_of_key {
                    at_least = at_least.saturating_add(n);
                }
                all_known = false;
            }
            PostingBound::Unknown => all_known = false,
        }
    }
    // One lookup for all the alternatives declines on their summed postings.
    if keys.len() > 1 && filter_membership_seek_multi_value() && at_least > budget {
        return SeekForecast::Declines;
    }
    if all_known && total <= budget {
        SeekForecast::Serves
    } else {
        SeekForecast::Unknown
    }
}

/// [`SeekForecast`] of a whole seek: it serves when some conjunct serves
/// (the seek tries them in order and takes the first that completes), and
/// declines when every conjunct declines.
fn seek_forecast(
    snapshot: &Snapshot<'_>,
    label: &str,
    plan: &FilterSeekPlan,
    budget: usize,
) -> SeekForecast {
    let mut all_decline = true;
    for (property, alternatives) in &plan.groups {
        match group_forecast(snapshot, label, property, alternatives, budget) {
            SeekForecast::Serves => return SeekForecast::Serves,
            SeekForecast::Declines => {}
            SeekForecast::Unknown => all_decline = false,
        }
    }
    if all_decline {
        SeekForecast::Declines
    } else {
        SeekForecast::Unknown
    }
}

/// When a speculative column read may start next to a seek
/// (`NAMIDB_FILTER_MEMBERSHIP_SPECULATION`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum FilterMembershipSpeculation {
    /// Only while the process has spare CPU (the default).
    Auto = 0,
    /// Whenever the label allows it, whatever the load (3.5.4).
    On = 1,
    /// Never: the routes always run one after the other (3.5.3).
    Off = 2,
}

impl FilterMembershipSpeculation {
    fn parse(raw: Option<&str>) -> Self {
        match raw
            .map(|value| value.trim().to_ascii_lowercase())
            .as_deref()
        {
            Some("on" | "1" | "true" | "always") => Self::On,
            Some("off" | "0" | "false" | "never") => Self::Off,
            _ => Self::Auto,
        }
    }
}

/// Test override of [`filter_membership_speculation`]: 0 none, else mode + 1.
static MEMBERSHIP_SPECULATION_OVERRIDE: std::sync::atomic::AtomicU8 =
    std::sync::atomic::AtomicU8::new(0);

/// Test hook: force the speculation mode (`None` restores the env knob).
#[doc(hidden)]
pub fn set_filter_membership_speculation_for_tests(mode: Option<FilterMembershipSpeculation>) {
    MEMBERSHIP_SPECULATION_OVERRIDE.store(
        mode.map_or(0, |mode| mode as u8 + 1),
        std::sync::atomic::Ordering::Relaxed,
    );
}

fn filter_membership_speculation() -> FilterMembershipSpeculation {
    match MEMBERSHIP_SPECULATION_OVERRIDE.load(std::sync::atomic::Ordering::Relaxed) {
        1 => return FilterMembershipSpeculation::Auto,
        2 => return FilterMembershipSpeculation::On,
        3 => return FilterMembershipSpeculation::Off,
        _ => {}
    }
    static MODE: std::sync::OnceLock<FilterMembershipSpeculation> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| {
        FilterMembershipSpeculation::parse(
            std::env::var("NAMIDB_FILTER_MEMBERSHIP_SPECULATION")
                .ok()
                .as_deref(),
        )
    })
}

/// Whether a filter's column read starts together with its index seek.
///
/// Only where the label-relative budget, not the fixed cap, bounds the seek:
/// the label is small enough that its column read is cheap, and the seek may
/// decline after its posting probes. Reading the columns meanwhile hides the
/// probes' round trips behind the read the decline needs anyway. On a larger
/// label (or one of unknown size) the fixed cap binds, and a speculative read
/// would cost real egress and memory for every first sighting the seek
/// serves, so the routes run one after the other as before.
///
/// The read is optional work: a served seek throws it away. With
/// `NAMIDB_FILTER_MEMBERSHIP_SPECULATION=auto` (the default) it starts only
/// when the outcome is unknown and the process has spare CPU:
/// - posting lengths this process already knows (sidecars are immutable)
///   may show the seek serves (no read needed) or declines (it then declines
///   without probing, and the read runs alone at once);
/// - under load the routes run in turn, which costs a declined seek its
///   probes' round trips but no CPU another statement needs.
///
/// `on` speculates whenever the label allows (3.5.4), `off` never.
fn speculate_column_read(
    snapshot: &Snapshot<'_>,
    label: &str,
    alias: &str,
    filter: &Expression,
    params: &Params,
) -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    let cap = filter_membership_seek_cap();
    let divisor = filter_membership_seek_population_divisor();
    if cap == 0 || divisor == 0 || label.is_empty() {
        return false;
    }
    let Some(population) = snapshot.manifest_label_population(label) else {
        return false;
    };
    let budget = filter_membership_seek_budget(cap, Some(population), divisor);
    if budget >= cap {
        return false;
    }
    let Some(plan) = filter_seek_plan(filter, alias, params) else {
        return false;
    };
    match filter_membership_speculation() {
        FilterMembershipSpeculation::On => true,
        FilterMembershipSpeculation::Off => {
            MEMBERSHIP_SPECULATION_SKIPPED_OFF.fetch_add(1, Relaxed);
            false
        }
        FilterMembershipSpeculation::Auto => {
            match seek_forecast(snapshot, label, &plan, budget) {
                SeekForecast::Serves => {
                    MEMBERSHIP_SPECULATION_SKIPPED_KNOWN_SERVES.fetch_add(1, Relaxed);
                    return false;
                }
                SeekForecast::Declines => {
                    MEMBERSHIP_SPECULATION_SKIPPED_KNOWN_DECLINES.fetch_add(1, Relaxed);
                    return false;
                }
                SeekForecast::Unknown => {}
            }
            let allowed = namidb_storage::load::speculation_allowed();
            if !allowed {
                MEMBERSHIP_SPECULATION_SKIPPED_LOAD.fetch_add(1, Relaxed);
            }
            allowed
        }
    }
}

/// A future with the wall time spent inside its `poll` summed (and the
/// longest single poll kept) when `timed`; a plain pass-through otherwise.
/// Boxed, so it is `Unpin` and its numbers stay readable after a race.
struct PollTimer<F> {
    inner: std::pin::Pin<Box<F>>,
    timed: bool,
    total: std::time::Duration,
    longest: std::time::Duration,
    polls: u64,
}

impl<F: std::future::Future> PollTimer<F> {
    fn new(inner: F, timed: bool) -> Self {
        Self {
            inner: Box::pin(inner),
            timed,
            total: std::time::Duration::ZERO,
            longest: std::time::Duration::ZERO,
            polls: 0,
        }
    }
}

impl<F: std::future::Future> std::future::Future for PollTimer<F> {
    type Output = F::Output;

    fn poll(
        mut self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<F::Output> {
        if !self.timed {
            return self.inner.as_mut().poll(cx);
        }
        let start = std::time::Instant::now();
        let output = self.inner.as_mut().poll(cx);
        let spent = start.elapsed();
        self.total += spent;
        self.longest = self.longest.max(spent);
        self.polls += 1;
        output
    }
}

/// The `namidb::search_timing` line of one speculative race: the wall time,
/// and each racer's time inside `poll`, longest poll and poll count. A
/// column read whose longest poll is far above a few milliseconds holds the
/// thread while the seek's fetches wait; a seek whose poll time is close to
/// the column read's slowdown costs it its own CPU.
fn log_speculative_race<A, B>(
    label: &str,
    outcome: &str,
    started: std::time::Instant,
    seek: &PollTimer<A>,
    column: &PollTimer<B>,
) {
    if !seek.timed {
        return;
    }
    let ms = |d: std::time::Duration| d.as_secs_f64() * 1e3;
    tracing::debug!(
        target: "namidb::search_timing",
        label,
        outcome,
        wall_ms = ms(started.elapsed()),
        seek_poll_ms = ms(seek.total),
        seek_max_poll_ms = ms(seek.longest),
        seek_polls = seek.polls,
        column_poll_ms = ms(column.total),
        column_max_poll_ms = ms(column.longest),
        column_polls = column.polls,
        "speculative filter membership race"
    );
}

/// A filter's membership resolved whole: through a property index when an
/// equality/IN conjunct is served by one, otherwise from the filter's
/// columns. The flag is `true` when the columns answered.
///
/// Where [`speculate_column_read`] allows, both routes start together (in this
/// statement's task, under its memory account, deadline and cancel scope):
/// the seek's answer wins and the column read is dropped unfinished; a
/// declined seek takes the column read's answer.
async fn seek_or_column_membership(
    snapshot: &Snapshot<'_>,
    label: &str,
    alias: &str,
    properties: &BTreeSet<String>,
    filter: &Expression,
    params: &Params,
) -> Result<(Option<Arc<FilterMembership>>, bool), ExecError> {
    use std::sync::atomic::Ordering::Relaxed;
    if !speculate_column_read(snapshot, label, alias, filter, params) {
        if let Some(membership) =
            seek_filter_membership(snapshot, label, alias, properties, filter, params).await?
        {
            return Ok((Some(membership), false));
        }
        let membership =
            compute_filter_membership(snapshot, label, alias, properties, filter, params).await?;
        return Ok((membership, true));
    }
    // With the `namidb::search_timing` debug target on, each racer's time
    // inside `poll` is measured: both share this statement's thread, so the
    // split shows which one holds it while the other's I/O is ready.
    let timed = tracing::enabled!(target: "namidb::search_timing", tracing::Level::DEBUG);
    let mut seek = PollTimer::new(
        seek_filter_membership(snapshot, label, alias, properties, filter, params),
        timed,
    );
    let mut column = PollTimer::new(
        compute_filter_membership(snapshot, label, alias, properties, filter, params),
        timed,
    );
    let started = std::time::Instant::now();
    let mut column_done = None;
    let mut column_ran = None;
    loop {
        tokio::select! {
            biased;
            seeked = &mut seek => {
                if let Some(membership) = seeked? {
                    MEMBERSHIP_SPECULATIVE_DROPPED.fetch_add(1, Relaxed);
                    let wasted = column_ran.unwrap_or_else(|| started.elapsed());
                    MEMBERSHIP_SPECULATIVE_DROPPED_NANOS.fetch_add(
                        u64::try_from(wasted.as_nanos()).unwrap_or(u64::MAX),
                        Relaxed,
                    );
                    log_speculative_race(label, "dropped", started, &seek, &column);
                    return Ok((Some(membership), false));
                }
                MEMBERSHIP_SPECULATIVE_USED.fetch_add(1, Relaxed);
                let membership = match column_done {
                    Some(done) => done,
                    None => (&mut column).await,
                };
                log_speculative_race(label, "used", started, &seek, &column);
                return Ok((membership?, true));
            }
            read = &mut column, if column_done.is_none() => {
                column_ran = Some(started.elapsed());
                column_done = Some(read);
            }
        }
    }
}

/// Unflushed rows a membership set is patched with instead of rescanned
/// (`NAMIDB_FILTER_MEMBERSHIP_FRESH_MAX_ROWS`, default 50 000).
fn filter_membership_fresh_max_rows() -> usize {
    static MAX: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *MAX.get_or_init(|| {
        std::env::var("NAMIDB_FILTER_MEMBERSHIP_FRESH_MAX_ROWS")
            .ok()
            .and_then(|value| value.trim().parse().ok())
            .unwrap_or(50_000)
    })
}

/// The membership of the snapshot's corpus, unflushed rows included.
///
/// The set over the flushed corpus comes from [`persisted_filter_membership`]
/// (kept across flushes and compactions); each snapshot then re-evaluates only
/// its unflushed rows (from their memtable or transaction-overlay values) on
/// top of it.
async fn compute_fresh_filter_membership(
    snapshot: &Snapshot<'_>,
    label: &str,
    alias: &str,
    properties: &BTreeSet<String>,
    filter: &Expression,
    params: &Params,
    key: &str,
) -> Result<Option<Arc<FilterMembership>>, ExecError> {
    let unflushed = snapshot.unflushed_node_ids();
    let Some(lineage) = snapshot
        .node_data_lineage()
        .filter(|_| unflushed.len() <= filter_membership_fresh_max_rows())
    else {
        // No set can be kept across statements for this snapshot (staged
        // writes, or more unflushed rows than a patch reads): resolve it
        // whole, through the index when it serves the filter.
        return Ok(
            seek_or_column_membership(snapshot, label, alias, properties, filter, params)
                .await?
                .0,
        );
    };
    let base = match persisted_filter_membership(
        snapshot, lineage, key, label, alias, properties, filter, params,
    )
    .await?
    {
        Kept::Set(base) => base,
        Kept::Deferred => {
            // The kept set is being carried in the background (or its carry
            // backs off after failing): this statement resolves the filter
            // whole, as for a filter seen for the first time.
            return Ok(seek_or_column_membership(
                snapshot, label, alias, properties, filter, params,
            )
            .await?
            .0);
        }
    };
    let Some(base) = base else {
        return Ok(None);
    };
    if unflushed.is_empty() {
        return Ok(Some(base));
    }
    let (ids, visited_fresh) = patch_membership_ids(
        snapshot, &base.ids, &unflushed, label, alias, filter, params, false,
    )
    .await?;
    if ids.len() > filter_membership_max_ids() {
        return Ok(None);
    }
    Ok(Some(Arc::new(FilterMembership {
        ids: Arc::new(ids),
        // Selectivity only sizes search rounds: the flushed count plus the
        // unflushed label rows bounds the live label from above.
        visited: base.visited.saturating_add(visited_fresh),
        from_index: base.from_index,
    })))
}

/// `base` with every id of `changed` (sorted) re-evaluated on its version
/// in `snapshot`: removed, then re-admitted when that version carries
/// `label` and passes `filter`. Also returns how many of them carry `label`.
/// `pace`: background work (a carry), which yields to statements.
#[allow(clippy::too_many_arguments)]
async fn patch_membership_ids(
    snapshot: &Snapshot<'_>,
    base: &[NodeId],
    changed: &[NodeId],
    label: &str,
    alias: &str,
    filter: &Expression,
    params: &Params,
    pace: bool,
) -> Result<(Vec<NodeId>, usize), ExecError> {
    let mut admitted = Vec::new();
    let mut visited = 0usize;
    for chunk in changed.chunks(256) {
        crate::exec::limits::check_deadline()?;
        let started = std::time::Instant::now();
        let views = snapshot.batch_lookup_nodes(label, chunk).await?;
        if pace {
            let held =
                (base.len() + changed.len() + admitted.len()) * std::mem::size_of::<NodeId>();
            carry_pace(started.elapsed(), held).await?;
        }
        for view in views.into_iter().flatten() {
            if !view.labels.contains(label) {
                continue;
            }
            visited += 1;
            let id = view.id;
            let mut row = Row::new();
            row.set(
                alias.to_string(),
                RuntimeValue::Node(Arc::new(NodeValue::from(view))),
            );
            if evaluate(filter, &row, params)?.as_bool() == Some(true) {
                admitted.push(id);
            }
        }
    }
    let mut ids = base
        .iter()
        .copied()
        .filter(|id| changed.binary_search(id).is_err())
        .collect::<Vec<_>>();
    ids.extend(admitted);
    ids.sort_unstable();
    ids.dedup();
    Ok((ids, visited))
}

/// A membership set over one flushed corpus, and what it was computed over:
/// the highest row LSN of its node SSTs (the watermark) and those SSTs.
struct PersistedMembership {
    membership: Option<Arc<FilterMembership>>,
    watermark: u64,
    /// Every node SST, sorted by id.
    ssts: Vec<namidb_storage::NodeSstSpan>,
}

impl PersistedMembership {
    fn bytes(&self) -> usize {
        self.membership.as_ref().map_or(0, |m| m.bytes())
            + self.ssts.len() * std::mem::size_of::<namidb_storage::NodeSstSpan>()
            + 64
    }
}

type PersistedMembershipKey = (namidb_storage::NodeDataLineage, String);

/// How [`persisted_filter_membership`] answered: the cached set as is, carried
/// across a compaction, patched with newer rows, or recomputed.
static MEMBERSHIP_REUSED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static MEMBERSHIP_CARRIED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static MEMBERSHIP_PATCHED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static MEMBERSHIP_RECOMPUTED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// SSTs whose row keys a carry or patch read from storage (process total).
static SST_ROW_KEY_READS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// SSTs whose row keys a carry or patch read from storage (process total).
#[doc(hidden)]
pub fn filter_membership_sst_key_reads() -> u64 {
    SST_ROW_KEY_READS.load(std::sync::atomic::Ordering::Relaxed)
}

/// Flushed-corpus filter membership sets served `(reused, carried across a
/// compaction, patched with newer rows, recomputed)` (process totals).
#[doc(hidden)]
pub fn filter_membership_paths() -> (u64, u64, u64, u64) {
    use std::sync::atomic::Ordering::Relaxed;
    (
        MEMBERSHIP_REUSED.load(Relaxed),
        MEMBERSHIP_CARRIED.load(Relaxed),
        MEMBERSHIP_PATCHED.load(Relaxed),
        MEMBERSHIP_RECOMPUTED.load(Relaxed),
    )
}

/// Sets kept per filter: the newest and the one before, so a read pinned on
/// the previous flushed corpus while a newer one is patched still finds its
/// own.
const PERSISTED_MEMBERSHIP_VERSIONS: usize = 2;

#[allow(clippy::type_complexity)]
fn persisted_membership_cache() -> &'static std::sync::Mutex<(
    std::collections::VecDeque<(PersistedMembershipKey, Arc<PersistedMembership>)>,
    usize,
)> {
    static CACHE: std::sync::OnceLock<
        std::sync::Mutex<(
            std::collections::VecDeque<(PersistedMembershipKey, Arc<PersistedMembership>)>,
            usize,
        )>,
    > = std::sync::OnceLock::new();
    CACHE.get_or_init(Default::default)
}

/// The cached set of `key` with the highest watermark at or below
/// `watermark`: never one computed over rows newer than the reader's corpus.
fn persisted_membership_get(
    key: &PersistedMembershipKey,
    watermark: u64,
) -> Option<Arc<PersistedMembership>> {
    let mut guard = persisted_membership_cache()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let (entries, _) = &mut *guard;
    let position = entries
        .iter()
        .enumerate()
        .filter(|(_, (cached, entry))| cached == key && entry.watermark <= watermark)
        .max_by_key(|(_, (_, entry))| entry.watermark)
        .map(|(position, _)| position)?;
    let entry = entries.remove(position)?;
    let value = entry.1.clone();
    entries.push_back(entry);
    Some(value)
}

/// Insert a new set (never mutating one a reader may hold), keeping the
/// [`PERSISTED_MEMBERSHIP_VERSIONS`] highest watermarks of `key`, within
/// the `NAMIDB_FILTER_CACHE_MAX_BYTES` budget (least recently used first).
fn persisted_membership_put(key: PersistedMembershipKey, value: Arc<PersistedMembership>) {
    let budget = filter_cache_max_bytes();
    let bytes = value.bytes() + key.1.len() + 64;
    if bytes > budget {
        return;
    }
    let entry_bytes = |key: &PersistedMembershipKey, value: &PersistedMembership| {
        value.bytes() + key.1.len() + 64
    };
    let mut guard = persisted_membership_cache()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let (entries, used) = &mut *guard;
    // Same watermark: the newer SST list replaces the older one.
    if let Some(position) = entries
        .iter()
        .position(|(cached, entry)| *cached == key && entry.watermark == value.watermark)
    {
        if let Some((old_key, old)) = entries.remove(position) {
            *used = used.saturating_sub(entry_bytes(&old_key, &old));
        }
    }
    *used += bytes;
    entries.push_back((key.clone(), value));
    let mut watermarks = entries
        .iter()
        .filter(|(cached, _)| *cached == key)
        .map(|(_, entry)| entry.watermark)
        .collect::<Vec<_>>();
    if watermarks.len() > PERSISTED_MEMBERSHIP_VERSIONS {
        watermarks.sort_unstable_by(|a, b| b.cmp(a));
        let floor = watermarks[PERSISTED_MEMBERSHIP_VERSIONS - 1];
        let mut kept = std::collections::VecDeque::with_capacity(entries.len());
        for (cached, entry) in entries.drain(..) {
            if cached == key && entry.watermark < floor {
                *used = used.saturating_sub(entry_bytes(&cached, &entry));
            } else {
                kept.push_back((cached, entry));
            }
        }
        *entries = kept;
    }
    while *used > budget {
        let Some((old_key, old)) = entries.pop_front() else {
            break;
        };
        *used = used.saturating_sub(entry_bytes(&old_key, &old));
    }
}

/// `(node id, lsn)` of every row of a node SST, by SST id: shared by every
/// filter whose set a new SST patches, within the filter cache budget.
#[allow(clippy::type_complexity)]
fn sst_keys_cache() -> &'static std::sync::Mutex<(
    std::collections::VecDeque<(uuid::Uuid, Arc<Vec<(NodeId, u64)>>)>,
    usize,
)> {
    static CACHE: std::sync::OnceLock<
        std::sync::Mutex<(
            std::collections::VecDeque<(uuid::Uuid, Arc<Vec<(NodeId, u64)>>)>,
            usize,
        )>,
    > = std::sync::OnceLock::new();
    CACHE.get_or_init(Default::default)
}

async fn sst_row_keys(
    snapshot: &Snapshot<'_>,
    sst: uuid::Uuid,
) -> Result<Arc<Vec<(NodeId, u64)>>, ExecError> {
    let entry_bytes =
        |keys: &Vec<(NodeId, u64)>| keys.len() * std::mem::size_of::<(NodeId, u64)>() + 64;
    {
        let mut guard = sst_keys_cache()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let (entries, _) = &mut *guard;
        if let Some(position) = entries.iter().position(|(id, _)| *id == sst) {
            if let Some(entry) = entries.remove(position) {
                let keys = entry.1.clone();
                entries.push_back(entry);
                return Ok(keys);
            }
        }
    }
    SST_ROW_KEY_READS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let keys = Arc::new(snapshot.node_sst_row_keys(sst).await?);
    let budget = filter_cache_max_bytes();
    let bytes = entry_bytes(&keys);
    if bytes <= budget {
        let mut guard = sst_keys_cache()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let (entries, used) = &mut *guard;
        if !entries.iter().any(|(id, _)| *id == sst) {
            *used += bytes;
            entries.push_back((sst, keys.clone()));
            while *used > budget {
                let Some((_, old)) = entries.pop_front() else {
                    break;
                };
                *used = used.saturating_sub(entry_bytes(&old));
            }
        }
    }
    Ok(keys)
}

/// The membership of the snapshot's flushed corpus, kept across flushes and
/// compactions instead of re-read per manifest.
///
/// A cached set records `W`, the highest row LSN of the node SSTs it was
/// computed over, and those SSTs. Every row keeps the LSN of its write
/// (compaction copies the winner's), so against a newer corpus:
///
/// - every row written after `W` is in an SST the set has not seen (all of
///   its SSTs end at or below `W`), with an LSN above `W`: its id is
///   re-evaluated on its newest version, which flips a changed value and
///   drops a deleted or relabeled node;
/// - a member can otherwise leave only when the SST holding its row is
///   merged away and a newer tombstone dropped with it: every member inside
///   a removed SST's key range that no new SST holds is re-evaluated too.
///
/// With nothing to re-evaluate the set carries as is (a compaction of rows it
/// reflects). It is recomputed when no set is cached for the lineage
/// (writer session, epoch, schema and index definitions) at or below the
/// reader's watermark, or when SSTs of older rows appear without any SST
/// leaving (an attach).
#[allow(clippy::too_many_arguments)]
async fn persisted_filter_membership(
    snapshot: &Snapshot<'_>,
    lineage: namidb_storage::NodeDataLineage,
    key: &str,
    label: &str,
    alias: &str,
    properties: &BTreeSet<String>,
    filter: &Expression,
    params: &Params,
) -> Result<Kept, ExecError> {
    use std::sync::atomic::Ordering::Relaxed;
    let mut ssts = snapshot.persisted_node_ssts();
    ssts.sort_unstable_by_key(|span| span.id);
    let watermark = ssts.iter().map(|span| span.max_lsn).max().unwrap_or(0);
    let cache_key = (lineage, key.to_string());
    let persisted = snapshot.persisted_only();
    // A set the index route built is not an answer once that route is turned
    // off: the column read below replaces it.
    let seek_off = filter_membership_seek_cap() == 0;
    let cached = persisted_membership_get(&cache_key, watermark)
        .filter(|cached| !(seek_off && cached.membership.as_ref().is_some_and(|m| m.from_index)));
    if let Some(cached) = cached {
        if cached.membership.as_ref().is_some_and(|m| m.from_index) {
            MEMBERSHIP_SEEK_CACHED.fetch_add(1, Relaxed);
        }
        let in_list = |list: &[namidb_storage::NodeSstSpan], id: uuid::Uuid| {
            list.binary_search_by_key(&id, |span| span.id).is_ok()
        };
        let removed = cached
            .ssts
            .iter()
            .filter(|span| !in_list(&ssts, span.id))
            .collect::<Vec<_>>();
        let added = ssts
            .iter()
            .filter(|span| !in_list(&cached.ssts, span.id))
            .collect::<Vec<_>>();
        // Every row at or below `W` was in the set's SSTs, so a new SST of
        // such rows is a rewrite of removed ones; with nothing removed it is
        // an attach of rows the set never saw.
        let attach =
            removed.is_empty() && added.iter().any(|span| span.max_lsn <= cached.watermark);
        // SSTs gone and every new one at or below `W`: a compaction rewrote
        // only rows the set already reflects, so the newest version of each
        // row, and the set, are unchanged. Carried without reading the new
        // SSTs' keys: on a large label that read can outlast a statement,
        // and a carry that never finishes is never kept.
        // A compaction output keeps its inputs' high-water LSN, so one that
        // consumed a newer row (a tombstone dropped with the row it shadows
        // included) is above `W`; the removed SSTs are checked as well.
        let rewrite_only = carry_is_rewrite_only(&removed, &added, cached.watermark);
        tracing::debug!(
            target: "namidb::search_timing",
            label,
            removed = removed.len(),
            added = added.len(),
            attach,
            rewrite_only,
            from = cached.watermark,
            to = watermark,
            "filter membership kept for an earlier corpus"
        );
        if !attach {
            if removed.is_empty() && added.is_empty() {
                MEMBERSHIP_REUSED.fetch_add(1, Relaxed);
                return Ok(Kept::Set(cached.membership.clone()));
            }
            if cached.membership.is_none() {
                // Too large to keep: it stays declined until a recompute.
                MEMBERSHIP_CARRIED.fetch_add(1, Relaxed);
                persisted_membership_put(
                    cache_key,
                    Arc::new(PersistedMembership {
                        membership: None,
                        watermark,
                        ssts,
                    }),
                );
                return Ok(Kept::Set(None));
            }
            if rewrite_only {
                MEMBERSHIP_CARRIED.fetch_add(1, Relaxed);
                tracing::debug!(
                    target: "namidb::search_timing",
                    label,
                    added = added.len(),
                    removed = removed.len(),
                    from = cached.watermark,
                    to = watermark,
                    "filter membership carried over a rewrite of seen rows"
                );
                persisted_membership_put(
                    cache_key,
                    Arc::new(PersistedMembership {
                        membership: cached.membership.clone(),
                        watermark,
                        ssts,
                    }),
                );
                return Ok(Kept::Set(cached.membership.clone()));
            }
            // Newer rows to read: a background job, so no statement waits
            // past a short grace on it (see `carry_in_background`).
            let job = CarryJob {
                persisted: snapshot.persisted_only(),
                removed: removed.into_iter().copied().collect(),
                added: added.into_iter().copied().collect(),
                cached: cached.clone(),
                ssts,
                watermark,
                cache_key,
                label: label.to_string(),
                alias: alias.to_string(),
                filter: filter.clone(),
                params: params.clone(),
            };
            return Ok(carry_in_background(job).await);
        }
    }
    // Nothing kept for this lineage: the flushed corpus through the index
    // when it serves the filter, else its columns. Either set is kept and
    // carried forward the same way.
    if tracing::enabled!(target: "namidb::search_timing", tracing::Level::DEBUG) {
        let kept = persisted_membership_cache()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .0
            .iter()
            .filter(|(cached, _)| cached.1 == cache_key.1)
            .map(|(cached, entry)| {
                format!(
                    "lineage_match={} watermark={}",
                    cached.0 == cache_key.0,
                    entry.watermark
                )
            })
            .collect::<Vec<_>>();
        tracing::debug!(
            target: "namidb::search_timing",
            label,
            watermark,
            ssts = ssts.len(),
            ?kept,
            "filter membership not kept for this corpus"
        );
    }
    let (membership, from_columns) =
        seek_or_column_membership(&persisted, label, alias, properties, filter, params).await?;
    if from_columns {
        MEMBERSHIP_RECOMPUTED.fetch_add(1, Relaxed);
    }
    persisted_membership_put(
        cache_key,
        Arc::new(PersistedMembership {
            membership: membership.clone(),
            watermark,
            ssts,
        }),
    );
    Ok(Kept::Set(membership))
}

/// Whether a change of flushed corpus from `removed` to `added` SSTs only
/// rewrote rows at or below `watermark`: then the newest version of every
/// row, and any set computed at `watermark`, are unchanged. Both sides are
/// checked: a merge that consumed a newer row (a tombstone dropped together
/// with the row it shadows) leaves no trace of it in its outputs' rows, only
/// in its inputs.
fn carry_is_rewrite_only(
    removed: &[&namidb_storage::NodeSstSpan],
    added: &[&namidb_storage::NodeSstSpan],
    watermark: u64,
) -> bool {
    !removed.is_empty()
        && removed.iter().all(|span| span.max_lsn <= watermark)
        && added.iter().all(|span| span.max_lsn <= watermark)
}

/// What [`persisted_filter_membership`] answers: the flushed corpus's set
/// (`None` when too large to keep), or `Deferred` while a carry or patch of
/// the kept set runs in the background (or backs off after failing).
enum Kept {
    Set(Option<Arc<FilterMembership>>),
    Deferred,
}

/// A carry or patch of a kept set to a newer flushed corpus, owned so it
/// can run off the statement.
struct CarryJob {
    persisted: Snapshot<'static>,
    cached: Arc<PersistedMembership>,
    removed: Vec<namidb_storage::NodeSstSpan>,
    added: Vec<namidb_storage::NodeSstSpan>,
    ssts: Vec<namidb_storage::NodeSstSpan>,
    watermark: u64,
    cache_key: PersistedMembershipKey,
    label: String,
    alias: String,
    filter: Expression,
    params: Params,
}

enum CarryState {
    /// In flight toward the corpus at `watermark`; `done` turns `true` when
    /// it settles, `cancel` stops it at its next probe.
    Running {
        id: u64,
        watermark: u64,
        /// How many carries this one replaced as stale, in a row.
        restarts: u32,
        done: tokio::sync::watch::Receiver<bool>,
        cancel: Arc<std::sync::atomic::AtomicBool>,
    },
    /// Failed `failures` times in a row; not retried before `retry_at`.
    Failed {
        failures: u32,
        retry_at: std::time::Instant,
    },
}

#[allow(clippy::type_complexity)]
fn carry_states() -> &'static std::sync::Mutex<Vec<(PersistedMembershipKey, CarryState)>> {
    static STATES: std::sync::OnceLock<
        std::sync::Mutex<Vec<(PersistedMembershipKey, CarryState)>>,
    > = std::sync::OnceLock::new();
    STATES.get_or_init(Default::default)
}

/// How long a statement waits on a carry before answering without it
/// (`NAMIDB_FILTER_MEMBERSHIP_CARRY_WAIT_MS`, default 1000). A patch after a
/// flush reads one small SST and settles well within it.
fn filter_membership_carry_wait() -> std::time::Duration {
    let overridden = CARRY_WAIT_MS_OVERRIDE.load(std::sync::atomic::Ordering::Relaxed);
    let ms = if overridden != u64::MAX {
        overridden
    } else {
        static WAIT: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
        *WAIT.get_or_init(|| {
            std::env::var("NAMIDB_FILTER_MEMBERSHIP_CARRY_WAIT_MS")
                .ok()
                .and_then(|value| value.trim().parse().ok())
                .unwrap_or(1000)
        })
    };
    std::time::Duration::from_millis(ms)
}

/// Most carries in flight at once across the engine
/// (`NAMIDB_FILTER_MEMBERSHIP_CARRY_MAX`, default 2, `0` keeps every carry
/// deferred). A carry over the cap is not queued: its statements answer
/// without the kept set, and a later statement starts it when a slot is
/// free.
fn filter_membership_carry_max() -> usize {
    let overridden = CARRY_MAX_OVERRIDE.load(std::sync::atomic::Ordering::Relaxed);
    if overridden != u64::MAX {
        return usize::try_from(overridden).unwrap_or(usize::MAX);
    }
    static MAX: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *MAX.get_or_init(|| {
        std::env::var("NAMIDB_FILTER_MEMBERSHIP_CARRY_MAX")
            .ok()
            .and_then(|value| value.trim().parse().ok())
            .unwrap_or(2)
    })
}

/// Cancel every carry of `namespace_prefix` (the namespace closes) and drop
/// its kept sets and back-off records. A carry only fills a process cache,
/// so stopping one at any point loses nothing durable.
pub fn cancel_filter_membership_carries(namespace_prefix: &str) {
    let mut states = carry_states()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    states.retain(|((lineage, _), state)| {
        if lineage.0.as_ref() != namespace_prefix {
            return true;
        }
        if let CarryState::Running { cancel, .. } = state {
            cancel.store(true, std::sync::atomic::Ordering::Relaxed);
        }
        false
    });
    drop(states);
    let mut guard = persisted_membership_cache()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let (entries, used) = &mut *guard;
    entries.retain(|(key, entry)| {
        let keep = key.0 .0.as_ref() != namespace_prefix;
        if !keep {
            *used = used.saturating_sub(entry.bytes());
        }
        keep
    });
}

/// Back-off after `failures` failed carries in a row: 5 s doubling to 5 min.
fn carry_backoff(failures: u32) -> std::time::Duration {
    let base = match CARRY_BACKOFF_MS_OVERRIDE.load(std::sync::atomic::Ordering::Relaxed) {
        u64::MAX => 5_000,
        ms => ms,
    };
    std::time::Duration::from_millis(
        base.saturating_mul(1u64 << failures.saturating_sub(1).min(6))
            .min(300_000),
    )
}

static CARRY_WAIT_MS_OVERRIDE: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(u64::MAX);
static CARRY_BACKOFF_MS_OVERRIDE: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(u64::MAX);
static CARRY_MAX_OVERRIDE: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(u64::MAX);
static CARRY_IDS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static CARRY_CANCELLED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static CARRY_TEST_DELAY_MS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static CARRY_TEST_FAIL: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static CARRY_STARTED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static CARRY_DEFERRED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static CARRY_FAILED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Test hook: the carry wait, back-off base and concurrency cap (`None`
/// restores the defaults), an injected delay before each background carry,
/// and whether it fails. Process-wide; tests that use it must not run
/// concurrently.
#[doc(hidden)]
pub fn set_filter_membership_carry_for_tests(
    wait_ms: Option<u64>,
    backoff_ms: Option<u64>,
    max: Option<u64>,
    delay_ms: u64,
    fail: bool,
) {
    use std::sync::atomic::Ordering::Relaxed;
    CARRY_MAX_OVERRIDE.store(max.unwrap_or(u64::MAX), Relaxed);
    CARRY_WAIT_MS_OVERRIDE.store(wait_ms.unwrap_or(u64::MAX), Relaxed);
    CARRY_BACKOFF_MS_OVERRIDE.store(backoff_ms.unwrap_or(u64::MAX), Relaxed);
    CARRY_TEST_DELAY_MS.store(delay_ms, Relaxed);
    CARRY_TEST_FAIL.store(fail, Relaxed);
}

/// Background carry totals (process-wide).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct FilterMembershipCarries {
    /// Carries started.
    pub started: u64,
    /// Statements that answered without the kept set: its carry was in
    /// flight, backing off, over the concurrency cap, or refused at the
    /// memory ceiling.
    pub deferred: u64,
    /// Carries that failed (each starts a back-off).
    pub failed: u64,
    /// Carries stopped because a newer corpus replaced theirs or the
    /// namespace closed.
    pub cancelled: u64,
}

#[doc(hidden)]
pub fn filter_membership_carries() -> FilterMembershipCarries {
    use std::sync::atomic::Ordering::Relaxed;
    FilterMembershipCarries {
        started: CARRY_STARTED.load(Relaxed),
        deferred: CARRY_DEFERRED.load(Relaxed),
        failed: CARRY_FAILED.load(Relaxed),
        cancelled: CARRY_CANCELLED.load(Relaxed),
    }
}

/// Test hook: whether any background carry is in flight or backing off.
#[doc(hidden)]
pub fn filter_membership_carry_pending() -> bool {
    carry_states()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .iter()
        .any(|(_, state)| matches!(state, CarryState::Running { .. }))
}

/// Run `job` once per kept set (single flight), on a task of its own that no
/// statement deadline bounds, and wait at most
/// [`filter_membership_carry_wait`] for it. A carry that settles in time
/// answers; otherwise the statement answers without the kept set
/// (`Kept::Deferred`). A finished carry is kept like any other set, so a
/// later statement finds it.
///
/// Background work must not starve reads:
/// - at most [`filter_membership_carry_max`] carries run at once; one over
///   the cap is not started (nor queued);
/// - a carry holds a memory account of its own, with the starting
///   statement's per-query limit, shared pool and process probe, so it stops
///   at the same ceilings and returns its reservation when it ends; it is
///   not started while the process is at its ceiling;
/// - its cancel token is its own: the starting statement's deadline,
///   cancel or disconnect does not stop it;
/// - it pauses between reads while statements run, as index builds do;
/// - a failed carry backs off before it is tried again;
/// - a carry toward a corpus a newer one replaced is cancelled once (a
///   second replacement lets the running one finish, so a steady stream of
///   flushes cannot keep a carry from ever finishing), and every carry of a
///   namespace is cancelled when the namespace closes.
///
/// A carry does not count as maintenance for idle-stop: stopping the engine
/// aborts it, which is safe because it only fills a process cache.
async fn carry_in_background(job: CarryJob) -> Kept {
    use std::sync::atomic::Ordering::Relaxed;
    let key = job.cache_key.clone();
    let watermark = job.watermark;
    // The carry outlives the statement that starts it, so it takes an
    // account of its own (same limit, pool and probe), not this one's.
    let account =
        crate::exec::memory::current_query_memory().map(|budget| budget.background_account());
    let receiver = {
        let mut states = carry_states()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let position = states.iter().position(|(cached, _)| *cached == key);
        // `Ok(receiver)`: wait on it; `Err((failures, restarts))`: start
        // one; `None`: answer without the kept set now.
        let decision = match position.map(|position| &states[position].1) {
            Some(CarryState::Running {
                watermark: running,
                done,
                ..
            }) if *running == watermark => Some(Ok(done.clone())),
            Some(CarryState::Running {
                watermark: running,
                restarts,
                cancel,
                ..
            }) if *running < watermark && *restarts == 0 => {
                cancel.store(true, Relaxed);
                Some(Err((0, 1)))
            }
            Some(CarryState::Running { .. }) => None,
            Some(CarryState::Failed { retry_at, .. }) if std::time::Instant::now() < *retry_at => {
                None
            }
            Some(CarryState::Failed { failures, .. }) => Some(Err((*failures, 0))),
            None => Some(Err((0, 0))),
        };
        let running = states
            .iter()
            .filter(|(cached, state)| *cached != key && matches!(state, CarryState::Running { .. }))
            .count();
        match decision {
            None => None,
            Some(Ok(receiver)) => Some(receiver),
            Some(Err(_)) if running >= filter_membership_carry_max() => None,
            Some(Err(_)) if account.as_ref().is_some_and(|a| a.at_process_ceiling()) => None,
            Some(Err((failures, restarts))) => {
                if let Some(position) = position {
                    states.remove(position);
                }
                let id = CARRY_IDS.fetch_add(1, Relaxed);
                let cancel = Arc::new(std::sync::atomic::AtomicBool::new(false));
                let (sender, receiver) = tokio::sync::watch::channel(false);
                states.push((
                    key.clone(),
                    CarryState::Running {
                        id,
                        watermark,
                        restarts,
                        done: receiver.clone(),
                        cancel: cancel.clone(),
                    },
                ));
                CARRY_STARTED.fetch_add(1, Relaxed);
                let task_key = key.clone();
                tokio::spawn(async move {
                    use futures::FutureExt;
                    // Its own cancel token and memory account: the starting
                    // statement's deadline, cancel or disconnect does not
                    // reach it (task-locals do not cross `spawn`), and the
                    // account's reservation returns when it ends, however.
                    let run = namidb_storage::cancel::with_cancel_flag(
                        cancel.clone(),
                        crate::exec::memory::with_query_memory(account, run_carry(job)),
                    );
                    let outcome = std::panic::AssertUnwindSafe(run)
                        .catch_unwind()
                        .await
                        .unwrap_or_else(|_| Err(ExecError::Runtime("carry panicked".into())));
                    let mut states = carry_states()
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    states.retain(|(cached, state)| {
                        !(*cached == task_key
                            && matches!(state, CarryState::Running { id: running, .. } if *running == id))
                    });
                    let ours = !states.iter().any(|(cached, _)| *cached == task_key);
                    match outcome {
                        Ok(()) => {}
                        Err(_) if cancel.load(Relaxed) => {
                            CARRY_CANCELLED.fetch_add(1, Relaxed);
                        }
                        Err(error) => {
                            CARRY_FAILED.fetch_add(1, Relaxed);
                            let failures = failures.saturating_add(1);
                            tracing::warn!(
                                %error,
                                failures,
                                "filter membership carry failed; answering without the kept set"
                            );
                            if ours {
                                states.push((
                                    task_key,
                                    CarryState::Failed {
                                        failures,
                                        retry_at: std::time::Instant::now()
                                            + carry_backoff(failures),
                                    },
                                ));
                            }
                        }
                    }
                    drop(states);
                    let _ = sender.send(true);
                });
                Some(receiver)
            }
        }
    };
    if let Some(mut receiver) = receiver {
        // Never past the statement's own deadline.
        let wait = namidb_storage::cancel::current_deadline().map_or(
            filter_membership_carry_wait(),
            |deadline| {
                filter_membership_carry_wait()
                    .min(deadline.saturating_duration_since(std::time::Instant::now()))
            },
        );
        let settled = tokio::time::timeout(wait, receiver.wait_for(|done| *done)).await;
        if matches!(settled, Ok(Ok(_))) {
            if let Some(kept) =
                persisted_membership_get(&key, watermark).filter(|kept| kept.watermark == watermark)
            {
                return Kept::Set(kept.membership.clone());
            }
        }
    }
    CARRY_DEFERRED.fetch_add(1, Relaxed);
    Kept::Deferred
}

/// Between two reads of a carry: charge the `held` bytes it keeps to its
/// account, stop if cancelled or over a memory ceiling, and while
/// statements run, pause for `worked` scaled by the maintenance duty cycle
/// (see [`namidb_storage::background`]).
async fn carry_pace(worked: std::time::Duration, held: usize) -> Result<(), ExecError> {
    crate::exec::memory::hold_bytes(held)?;
    crate::exec::limits::check_deadline()?;
    namidb_storage::background::yield_to_foreground(worked).await;
    crate::exec::limits::check_deadline()
}

/// The carry or patch itself: the keys of the new SSTs name the rows newer
/// than the kept set's watermark (and, after a merge, members that vanished
/// from the merged key ranges); those are re-evaluated on their newest
/// version and the result is kept for the new corpus.
async fn run_carry(job: CarryJob) -> Result<(), ExecError> {
    use std::sync::atomic::Ordering::Relaxed;
    let delay = CARRY_TEST_DELAY_MS.load(Relaxed);
    let until = std::time::Instant::now() + std::time::Duration::from_millis(delay);
    while std::time::Instant::now() < until {
        crate::exec::limits::check_deadline()?;
        tokio::time::sleep(std::time::Duration::from_millis(10)).await;
    }
    if CARRY_TEST_FAIL.load(Relaxed) {
        return Err(ExecError::Runtime("injected carry failure".into()));
    }
    let CarryJob {
        persisted,
        cached,
        removed,
        added,
        ssts,
        watermark,
        cache_key,
        label,
        alias,
        filter,
        params,
    } = job;
    let (label, alias) = (label.as_str(), alias.as_str());
    let mut changed = Vec::new();
    let mut present = Vec::new();
    for span in &added {
        let started = std::time::Instant::now();
        let keys = sst_row_keys(&persisted, span.id).await?;
        let held = (changed.len() + present.len() + keys.len()) * std::mem::size_of::<NodeId>()
            + cached.bytes();
        carry_pace(started.elapsed(), held).await?;
        debug_assert!(
            span.min_lsn <= cached.watermark || keys.iter().all(|(_, lsn)| *lsn > cached.watermark),
            "an SST whose min_lsn is above the watermark holds an older row"
        );
        changed.extend(
            keys.iter()
                .filter(|(_, lsn)| *lsn > cached.watermark)
                .map(|(id, _)| *id),
        );
        if !removed.is_empty() {
            present.extend(keys.iter().map(|(id, _)| *id));
        }
    }
    if let (Some(base), false) = (&cached.membership, removed.is_empty()) {
        present.sort_unstable();
        present.dedup();
        let in_removed_range = |id: &NodeId| {
            let bytes = *id.as_bytes();
            removed
                .iter()
                .any(|span| span.min_key <= bytes && bytes <= span.max_key)
        };
        changed.extend(
            base.ids
                .iter()
                .copied()
                .filter(|id| in_removed_range(id) && present.binary_search(id).is_err()),
        );
    }
    changed.sort_unstable();
    changed.dedup();
    let membership = match &cached.membership {
        Some(base) if !changed.is_empty() => {
            // Newest version of each id: the flushed corpus merges every
            // SST, so a newer row always wins.
            let (ids, visited) = patch_membership_ids(
                &persisted, &base.ids, &changed, label, alias, &filter, &params, true,
            )
            .await?;
            (ids.len() <= filter_membership_max_ids()).then(|| {
                Arc::new(FilterMembership {
                    visited: base.visited.max(ids.len()).max(visited),
                    ids: Arc::new(ids),
                    from_index: base.from_index,
                })
            })
        }
        other => other.clone(),
    };
    let counter = if changed.is_empty() {
        &MEMBERSHIP_CARRIED
    } else {
        &MEMBERSHIP_PATCHED
    };
    counter.fetch_add(1, Relaxed);
    tracing::debug!(
        target: "namidb::search_timing",
        label,
        changed = changed.len(),
        added = added.len(),
        removed = removed.len(),
        from = cached.watermark,
        to = watermark,
        "filter membership carried forward"
    );
    persisted_membership_put(
        cache_key,
        Arc::new(PersistedMembership {
            membership,
            watermark,
            ssts,
        }),
    );
    Ok(())
}

/// Test hook: the `label` nodes a procedure-style `filter` map admits on
/// `snapshot`, from the cross-flush membership path (`exact == false`) or
/// from a full read of the filter's columns (`exact == true`). `None` when
/// the filter is not a property-only filter or admits too many nodes.
#[doc(hidden)]
pub async fn filter_membership_ids_for_tests(
    snapshot: &Snapshot<'_>,
    label: &str,
    filter: &RuntimeValue,
    exact: bool,
) -> Result<Option<Vec<NodeId>>, ExecError> {
    let alias = "node";
    let expression = proc_filter_expr(filter, alias)?;
    let params = Params::new();
    let Some(properties) = filter_property_projection(&expression, alias) else {
        return Ok(None);
    };
    let membership = if exact {
        compute_filter_membership(snapshot, label, alias, &properties, &expression, &params).await?
    } else {
        let key = resolved_filter_key(label, alias, &expression, &params);
        compute_fresh_filter_membership(
            snapshot,
            label,
            alias,
            &properties,
            &expression,
            &params,
            &key,
        )
        .await?
    };
    Ok(membership.map(|membership| membership.ids.as_ref().clone()))
}

/// Test hook: the `label` nodes a procedure-style `filter` map admits on
/// `snapshot`, resolved through a property index. `None` when that route
/// declines (the caller would read the filter's columns).
#[doc(hidden)]
pub async fn filter_membership_seek_ids_for_tests(
    snapshot: &Snapshot<'_>,
    label: &str,
    filter: &RuntimeValue,
) -> Result<Option<Vec<NodeId>>, ExecError> {
    let alias = "node";
    let expression = proc_filter_expr(filter, alias)?;
    let params = Params::new();
    let Some(properties) = filter_property_projection(&expression, alias) else {
        return Ok(None);
    };
    Ok(
        seek_filter_membership(snapshot, label, alias, &properties, &expression, &params)
            .await?
            .map(|membership| membership.ids.as_ref().clone()),
    )
}

async fn compute_filter_membership(
    snapshot: &Snapshot<'_>,
    label: &str,
    alias: &str,
    properties: &BTreeSet<String>,
    filter: &Expression,
    params: &Params,
) -> Result<Option<Arc<FilterMembership>>, ExecError> {
    enum Visit {
        Overflow,
        Failed(ExecError),
    }
    impl From<namidb_storage::Error> for Visit {
        fn from(error: namidb_storage::Error) -> Self {
            Visit::Failed(error.into())
        }
    }
    let started = std::time::Instant::now();
    let projection: Vec<String> = properties.iter().cloned().collect();
    let max_ids = filter_membership_max_ids();
    let mut admitted: Vec<NodeId> = Vec::new();
    let mut visited = 0usize;
    let result = snapshot
        .visit_label_with_projection::<_, Visit>(label, &projection, |view| {
            crate::exec::limits::check_deadline().map_err(Visit::Failed)?;
            visited += 1;
            let id = view.id;
            let mut row = Row::new();
            row.set(
                alias.to_string(),
                RuntimeValue::Node(Arc::new(NodeValue::from(view))),
            );
            if evaluate(filter, &row, params)
                .map_err(|e| Visit::Failed(e.into()))?
                .as_bool()
                == Some(true)
            {
                if admitted.len() == max_ids {
                    return Err(Visit::Overflow);
                }
                admitted.push(id);
            }
            Ok(())
        })
        .await;
    match result {
        Ok(()) => {}
        Err(Visit::Overflow) => return Ok(None),
        Err(Visit::Failed(error)) => return Err(error),
    }
    admitted.sort_unstable();
    admitted.dedup();
    tracing::debug!(
        target: "namidb::search_timing",
        label,
        visited,
        admitted = admitted.len(),
        ms = started.elapsed().as_secs_f64() * 1e3,
        "filter membership"
    );
    Ok(Some(Arc::new(FilterMembership {
        ids: Arc::new(admitted),
        visited,
        from_index: false,
    })))
}

async fn selective_filter_eligible_uncached(
    snapshot: &Snapshot<'_>,
    label: &str,
    alias: &str,
    vector_property: &str,
    filter: &Expression,
    groups: &[(String, Vec<CoreValue>)],
    params: &Params,
) -> Result<Option<Vec<NodeId>>, ExecError> {
    if !groups.is_empty() {
        #[cfg(feature = "vector-index")]
        if let Some(ids) = resolve_capped_filter_eligibility(snapshot, label, groups).await? {
            if ids.len() <= FILTERED_FLAT_ELIGIBLE_CAP {
                return Ok(Some(ids.into_iter().collect()));
            }
        }
    }
    // One read of the filter's own columns answers both the selective case
    // (few ids) and, kept as a membership set, the broad one.
    if let Some(membership) =
        filter_membership(snapshot, label, alias, vector_property, filter, params).await?
    {
        return Ok((membership.ids.len() <= FILTERED_FLAT_ELIGIBLE_CAP)
            .then(|| membership.ids.as_ref().clone()));
    }
    if !groups.is_empty() {
        if let Some(predicates) = string_group_predicates(groups) {
            // Storage evaluates the conjuncts on their columns and returns ids
            // only; no node is decoded for the filter.
            let views = snapshot
                .scan_label_with_predicates_and_projection_limited(
                    label,
                    &predicates,
                    Some(&[]),
                    FILTERED_FLAT_ELIGIBLE_CAP + 1,
                )
                .await?;
            if views.len() > FILTERED_FLAT_ELIGIBLE_CAP {
                return Ok(None);
            }
            let mut ids: Vec<NodeId> = views.into_iter().map(|view| view.id).collect();
            ids.sort_unstable();
            ids.dedup();
            return Ok(Some(ids));
        }
    }
    filtered_flat_eligible(snapshot, label, alias, vector_property, filter, params).await
}

/// Equality/IN groups as storage scan predicates, when every value is a
/// string or a boolean: those compare the same in storage and in Cypher
/// (numbers do not: `1 = 1.0` holds in Cypher). The groups are conjuncts of
/// the filter, so the ids they admit contain every node the filter admits.
fn string_group_predicates(
    groups: &[(String, Vec<CoreValue>)],
) -> Option<Vec<namidb_storage::sst::predicates::ScanPredicate>> {
    use namidb_storage::sst::predicates::ScanPredicate;
    use namidb_storage::sst::stats::StatScalar;
    groups
        .iter()
        .map(|(property, values)| {
            let mut scalars = values
                .iter()
                .map(|value| match value {
                    CoreValue::Str(text) => Some(StatScalar::Utf8(text.clone())),
                    CoreValue::Bool(flag) => Some(StatScalar::Bool(*flag)),
                    _ => None,
                })
                .collect::<Option<Vec<_>>>()?;
            Some(if scalars.len() == 1 {
                ScanPredicate::Eq {
                    column: property.clone(),
                    value: scalars.pop().expect("one value"),
                }
            } else {
                ScanPredicate::In {
                    column: property.clone(),
                    values: scalars,
                }
            })
        })
        .collect()
}

/// Ids of the `label` nodes admitted by a property-only `filter`, read from
/// the filter's columns alone, in id order. `None` when the filter reads more
/// than node properties (or the embedding), or admits more than
/// [`FILTERED_FLAT_ELIGIBLE_CAP`] nodes; the caller then scans whole nodes.
async fn filtered_flat_eligible(
    snapshot: &Snapshot<'_>,
    label: &str,
    alias: &str,
    vector_property: &str,
    filter: &Expression,
    params: &Params,
) -> Result<Option<Vec<NodeId>>, ExecError> {
    // A filter on the embedding itself would read every embedding twice.
    let Some(properties) = filter_property_projection(filter, alias)
        .filter(|properties| !properties.contains(vector_property))
    else {
        return Ok(None);
    };
    let projection: Vec<String> = properties.into_iter().collect();
    // With overlapping node runs the visitor below reconciles the whole label
    // before its first callback, so it cannot stop early. Evaluate an
    // id-ordered prefix first: a filter that already admits more than the
    // cap there is broad, and a label shorter than the prefix is answered by
    // it outright.
    if !snapshot.node_scan_is_disjoint() {
        let sample = snapshot
            .scan_label_with_predicates_and_projection_limited(
                label,
                &[],
                Some(&projection),
                FILTERED_FLAT_SAMPLE_ROWS,
            )
            .await?;
        let complete = sample.len() < FILTERED_FLAT_SAMPLE_ROWS;
        let mut admitted: Vec<NodeId> = Vec::new();
        for view in sample {
            crate::exec::limits::check_deadline()?;
            let id = view.id;
            let mut row = Row::new();
            row.set(
                alias.to_string(),
                RuntimeValue::Node(Arc::new(NodeValue::from(view))),
            );
            if evaluate(filter, &row, params)?.as_bool() == Some(true) {
                if admitted.len() == FILTERED_FLAT_ELIGIBLE_CAP {
                    return Ok(None);
                }
                admitted.push(id);
            }
        }
        if complete {
            admitted.sort_unstable();
            admitted.dedup();
            return Ok(Some(admitted));
        }
    }
    // Stops the column scan at the first admitted node past the cap: a broad
    // filter is known to be broad after `cap / selectivity` rows, not after
    // reading the whole label.
    enum Visit {
        Overflow,
        Failed(ExecError),
    }
    impl From<namidb_storage::Error> for Visit {
        fn from(error: namidb_storage::Error) -> Self {
            Visit::Failed(error.into())
        }
    }
    let mut eligible: Vec<NodeId> = Vec::new();
    let visited = snapshot
        .visit_label_with_projection::<_, Visit>(label, &projection, |view| {
            crate::exec::limits::check_deadline().map_err(Visit::Failed)?;
            let id = view.id;
            let mut row = Row::new();
            row.set(
                alias.to_string(),
                RuntimeValue::Node(Arc::new(NodeValue::from(view))),
            );
            if evaluate(filter, &row, params)
                .map_err(|e| Visit::Failed(e.into()))?
                .as_bool()
                == Some(true)
            {
                if eligible.len() == FILTERED_FLAT_ELIGIBLE_CAP {
                    return Err(Visit::Overflow);
                }
                eligible.push(id);
            }
            Ok(())
        })
        .await;
    match visited {
        Ok(()) => {}
        Err(Visit::Overflow) => return Ok(None),
        Err(Visit::Failed(error)) => return Err(error),
    }
    eligible.sort_unstable();
    eligible.dedup();
    Ok(Some(eligible))
}

/// The `limit` best flat-scan candidates, ranked like the index path:
/// ascending sort key ("lower is better"), then `NodeId`.
struct VectorTopK {
    limit: usize,
    heap: std::collections::BinaryHeap<VectorCandidate>,
}

struct VectorCandidate {
    sort_key: f64,
    id: NodeId,
    score: f64,
    row: Row,
}

impl PartialEq for VectorCandidate {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == std::cmp::Ordering::Equal
    }
}

impl Eq for VectorCandidate {}

impl PartialOrd for VectorCandidate {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for VectorCandidate {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.sort_key
            .total_cmp(&other.sort_key)
            .then_with(|| self.id.cmp(&other.id))
    }
}

impl VectorTopK {
    fn new(limit: usize) -> Self {
        Self {
            limit,
            heap: std::collections::BinaryHeap::with_capacity(limit.min(4096).saturating_add(1)),
        }
    }

    fn offer(&mut self, sort_key: f64, id: NodeId, score: f64, row: Row) {
        if self.limit == 0 {
            return;
        }
        let candidate = VectorCandidate {
            sort_key,
            id,
            score,
            row,
        };
        if self.heap.len() < self.limit {
            self.heap.push(candidate);
        } else if self
            .heap
            .peek()
            .is_some_and(|worst| candidate.cmp(worst) == std::cmp::Ordering::Less)
        {
            self.heap.pop();
            self.heap.push(candidate);
        }
    }

    /// `(sort_key, id, score, row)` best first.
    fn into_sorted(self) -> Vec<(f64, NodeId, f64, Row)> {
        self.heap
            .into_sorted_vec()
            .into_iter()
            .map(|candidate| {
                (
                    candidate.sort_key,
                    candidate.id,
                    candidate.score,
                    candidate.row,
                )
            })
            .collect()
    }
}

/// One member-probe round of [`try_index_search`]: probe like an
/// unfiltered search of `search_k`, offering only the rows `admit` accepts.
/// Every hit is a member (no dilution, no post-filter), and fresh writes are
/// scored from the delta, so their persisted versions never take a slot.
/// Native `groups` still prune pages. Returns the hits, whether every page
/// was probed, and whether they are provably every admitted persisted
/// vector; `None` when the index cannot run it (the caller's rounds answer).
#[cfg(feature = "vector-index")]
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
async fn member_probe_round(
    snapshot: &Snapshot<'_>,
    index_name: &str,
    qv: &[f32],
    search_k: usize,
    ef_search: Option<usize>,
    groups: &[(String, Vec<CoreValue>)],
    admit: &(dyn Fn(&NodeId) -> bool + Send + Sync),
) -> Result<Option<(Vec<(NodeId, f32)>, bool, bool)>, ExecError> {
    let ef = match ef_search {
        Some(e) => e.max(search_k),
        None => search_k.max(64),
    };
    crate::exec::vector_routes::record_index_fetch(search_k);
    let Some(namidb_storage::VectorFilterSearch::Applied {
        hits,
        eligible_count,
        ..
    }) = snapshot
        .try_vector_search_where(index_name, qv, search_k, ef, groups, Some(admit), false)
        .await?
    else {
        return Ok(None);
    };
    // A finite eligible count means every page was probed.
    let all_probed = eligible_count != usize::MAX;
    let complete = all_probed
        && (eligible_count == 0 || (eligible_count <= search_k && hits.len() == eligible_count));
    Ok(Some((hits, all_probed, complete)))
}

/// RFC-030 (`vector-index`): serve a `VectorSearch` from the Vamana index when
/// one is registered for `(label, property, metric)`. Returns `Ok(None)` when
/// no index applies (no label, euclidean metric, or no descriptor) so the
/// caller falls through to the flat scan.
#[cfg(feature = "vector-index")]
#[allow(clippy::too_many_arguments)]
async fn try_index_search(
    snapshot: &Snapshot<'_>,
    label: Option<&str>,
    alias: &str,
    property: &str,
    q: &RuntimeValue,
    k: usize,
    distance: crate::plan::logical::VectorDistance,
    score_alias: &str,
    source_filter: Option<&Expression>,
    prefilter: Option<&ProcVectorPrefilter>,
    span: SourceSpan,
    ef_search: Option<usize>,
    params: &Params,
    flat_eligible: &mut Option<Option<Vec<NodeId>>>,
    materialize: VectorRowMaterialization,
    note: &mut VectorRouteNote,
) -> Result<Option<Vec<Row>>, ExecError> {
    use crate::exec::expr::vector_score;
    use crate::exec::vector_routes::{self, Route, Switch};
    use crate::plan::logical::VectorDistance;
    use namidb_storage::manifest::VectorMetric;

    let Some(label) = label else {
        return Ok(None);
    };
    let metric = match distance {
        VectorDistance::Cosine => VectorMetric::Cosine,
        VectorDistance::Dot => VectorMetric::Dot,
        VectorDistance::Euclidean => VectorMetric::Euclidean,
    };
    // All three metrics now serve from the index: the `.vg` stores the original
    // vectors and reranks with the true metric, so the returned score equals the
    // flat path's (cosine similarity / raw dot / L2 distance), and the freshness
    // merge below scores deltas with the same `vector_score(distance, …)`.
    let (index_name, index_dim, index_int8) = {
        let desc = snapshot
            .manifest()
            .manifest
            .vector_indexes
            .iter()
            .find(|d| d.matches(label, property, metric));
        match desc {
            Some(d) => (
                d.name.clone(),
                d.dim as usize,
                d.quantization == namidb_storage::manifest::VectorQuantization::Int8,
            ),
            None => return Ok(None),
        }
    };

    // Freshness: a persisted `Nodes` SST newer than the index (flushed or
    // partially-merged but not yet folded in by an authoritative compaction)
    // means the `.vg` cannot see the full corpus — fall back to the exact flat
    // scan for that window (LSN-based; mirrors `text_search`).
    if snapshot.index_outrun_by_nodes(&index_name, namidb_storage::manifest::SstKind::VectorGraph) {
        return Ok(None);
    }

    // Coerce the query to f32 for the index search.
    let qv: Vec<f32> = match q {
        RuntimeValue::Vector(v) => v.clone(),
        RuntimeValue::Vector8 { codes, scale } => {
            codes.iter().map(|&c| c as f32 * *scale).collect()
        }
        _ => return Ok(None),
    };
    // Dimension parity with the index: a wrong-length query would otherwise be
    // silently prefix-scored by the index. Fall back to the flat scan, which
    // raises the canonical `vector dimension mismatch` error — same behaviour as
    // when no index exists.
    if qv.len() != index_dim {
        return Ok(None);
    }
    // A zero-magnitude query makes cosine undefined. The flat path's
    // `vector_score(Cosine, …)` returns `None` for every candidate (drop), so the
    // correct answer is empty — but the index rerank's `metric_score` returns a
    // similarity of 0.0 instead of dropping, which would diverge. Fall through to
    // the flat scan (the single source of truth) so the index path agrees with the
    // `cosine_similarity` builtin. Dot/L2 are well-defined on a zero query, so the
    // guard is cosine-only (mirrors `build_body`'s cosine-only zero-vector skip).
    if metric == VectorMetric::Cosine && qv.iter().all(|x| *x == 0.0) {
        return Ok(None);
    }
    let filter_groups = prefilter.map_or(&[][..], |plan| plan.groups.as_slice());
    if filter_groups
        .iter()
        .any(|(_, alternatives)| alternatives.is_empty())
    {
        // `IN []` is identically false regardless of index/materialisation.
        note.route = Some(Route::Empty);
        return Ok(Some(Vec::new()));
    }

    // Fresh memtable/overlay delta the index has not absorbed: `Some(vec)` is a
    // live embedding to merge in, `None` suppresses a now-stale id (tombstoned,
    // label removed, or embedding dropped) so the merge stays equal to the flat
    // scan (RFC-030 freshness).
    //
    // Unfiltered, the memtable's own top-k is enough: storage keeps an int8
    // tail of the memtable per index and hands back the exact embeddings of
    // only the rows that can reach it, plus the set of superseded ids.
    let fresh = if source_filter.is_none() {
        snapshot
            .vector_fresh_candidates(label, property, &qv, k)
            .map_err(ExecError::from)?
    } else {
        None
    };
    let delta: Vec<(NodeId, Option<Vec<f32>>)> = if fresh.is_some() {
        Vec::new()
    } else {
        snapshot
            .vector_fresh_delta(label, property)
            .map_err(ExecError::from)?
    };
    let delta_set: BTreeSet<NodeId> = delta.iter().map(|(id, _)| *id).collect();
    let delta_contains = |id: &NodeId| match &fresh {
        Some(fresh) => fresh.contains(id),
        None => delta_set.contains(id),
    };
    let delta_len = fresh.as_ref().map_or(delta_set.len(), |fresh| fresh.len());

    // Pre-score the freshness delta ONCE: a delta's score is independent of the
    // fetch width, so the widening loop below only re-queries the index — it never
    // re-scores the delta. All three metrics serve from the index; an f32 index
    // reranks with the true metric so its score equals the flat path's, and the
    // delta's `vector_score(metric, …)` is on the same scale and orientation. An
    // int8 index's hits are likewise rescored with the true f32 metric below, so
    // both halves of the merge are exact — no quantize round-trip needed.
    let higher_is_better = !matches!(distance, VectorDistance::Euclidean);
    let q_rv = RuntimeValue::Vector(qv.clone());
    let mut delta_candidates_materialized_completely = true;
    let mut delta_scored: Vec<(f64, NodeId)> = Vec::with_capacity(delta.len());
    // A property-only residual filter is decided by its membership set (read
    // once from the filter's columns): candidates are filtered before the
    // int8 rescore and never hydrated just to test the predicate.
    let membership = match source_filter {
        Some(filter) => filter_membership(snapshot, label, alias, property, filter, params).await?,
        None => None,
    };
    if let (Some(_), Some(membership)) = (source_filter, membership.as_ref()) {
        for (id, embedding) in delta
            .into_iter()
            .filter_map(|(id, embedding)| embedding.map(|embedding| (id, embedding)))
        {
            if !membership.contains(&id) {
                continue;
            }
            let emb_rv = RuntimeValue::Vector(embedding);
            if let Some((score, _higher)) = vector_score(distance, &emb_rv, &q_rv, span)? {
                delta_scored.push((score, id));
            }
        }
    } else if let Some(filter) = source_filter {
        // A fresh vector has not necessarily reached the persisted index and
        // therefore cannot benefit from its metadata postings. Hydrate it
        // first and apply the source predicate before vector_score, matching
        // the exact fallback's error and filtering order.
        const DELTA_FILTER_BATCH: usize = 64;
        let live_delta: Vec<(NodeId, Vec<f32>)> = delta
            .into_iter()
            .filter_map(|(id, embedding)| embedding.map(|embedding| (id, embedding)))
            .collect();
        for chunk in live_delta.chunks(DELTA_FILTER_BATCH) {
            crate::exec::limits::check_deadline()?;
            let ids: Vec<NodeId> = chunk.iter().map(|(id, _)| *id).collect();
            let hydrated = snapshot.batch_lookup_nodes(label, &ids).await?;
            for ((id, embedding), view) in chunk.iter().zip(hydrated) {
                let Some(view) = view else {
                    delta_candidates_materialized_completely = false;
                    continue;
                };
                let mut row = Row::new();
                row.set(
                    alias.to_string(),
                    RuntimeValue::Node(Arc::new(NodeValue::from(view))),
                );
                if evaluate(filter, &row, params)?.as_bool() != Some(true) {
                    continue;
                }
                let emb_rv = RuntimeValue::Vector(embedding.clone());
                if let Some((score, _higher)) = vector_score(distance, &emb_rv, &q_rv, span)? {
                    delta_scored.push((score, *id));
                }
            }
        }
    } else {
        let live: Box<dyn Iterator<Item = (NodeId, Vec<f32>)>> = match fresh.as_ref() {
            Some(fresh) => Box::new(fresh.candidates.iter().cloned()),
            None => Box::new(
                delta
                    .into_iter()
                    .filter_map(|(id, embedding)| embedding.map(|embedding| (id, embedding))),
            ),
        };
        for (id, emb) in live.map(|(id, v)| (id, Some(v))) {
            if let Some(v) = emb {
                let emb_rv = RuntimeValue::Vector(v);
                if let Some((score, _higher)) = vector_score(distance, &emb_rv, &q_rv, span)? {
                    delta_scored.push((score, id));
                }
            }
        }
    }

    // Adaptive iterative widening: start at the historical ×8 over-fetch, then grow
    // `kprime`/`ef` geometrically (×4) whenever a residual source filter leaves
    // fewer than k survivors, BEFORE the O(n) flat fallback — so a moderately
    // selective filter (the multi-tenant shared-index case) is served from the
    // index, not a flat scan every query. With no filter it is exactly one round at
    // mult=1: an exact top-k cannot under-fill from selectivity.
    const OVERFETCH_BASE: usize = 8;
    const WIDEN_GROWTH: usize = 4;
    const MAX_WIDEN_ROUNDS: usize = 4; // mult = 8, 32, 128, 512
                                       // int8 hits are rescored with the exact f32 metric before truncation, so
                                       // fetch a wider pool than k even without a filter: membership then depends
                                       // on true scores, confining the quantization error to beam recall.
    const INT8_RESCORE_POOL: usize = 4;
    let widen = source_filter.is_some();
    // The probe width of an int8 descriptor stays `INT8_RESCORE_POOL * k`
    // whether or not its hits are re-scored below: only the hydration is
    // skipped, never the candidates the index is asked for (3.5.5's recall).
    let int8_pool = if index_int8 { INT8_RESCORE_POOL } else { 1 };
    // An int8 descriptor over an index that already re-ranks with its stored
    // f32 rows (every clustered base and Search-LSM delta) returns exact
    // scores: re-scoring its hits from hydrated nodes would only repeat them.
    let index_int8 = if index_int8 && vector_routes::enabled(Switch::SkipExactRescore) {
        let exact = snapshot
            .vector_scores_exact(&index_name)
            .await
            .unwrap_or(false);
        if exact {
            vector_routes::record_rescore_skipped();
        }
        !exact
    } else {
        index_int8
    };
    // Whether the index can apply every equality group natively, asked from
    // its metadata before any probe: `Some(false)` skips the native probe a
    // legacy base would only refuse after running it whole.
    let groups_native =
        if widen && !filter_groups.is_empty() && vector_routes::enabled(Switch::NativeCheck) {
            snapshot
                .vector_filter_groups_native(&index_name, filter_groups)
                .await?
        } else {
            None
        };
    // The filter is exactly its native groups: the index's own postings
    // decide it, so neither the exact member set nor a member probe can do
    // better than the native probe.
    let index_decides_filter = !filter_groups.is_empty()
        && groups_native != Some(false)
        && !source_filter.is_some_and(|filter| filter_has_residual(filter, alias, params));
    // Whether a member probe may answer this filter at all.
    let member_probe_eligible = membership.as_ref().is_some_and(|membership| {
        widen
            && !index_decides_filter
            && vector_routes::enabled(Switch::MemberProbe)
            && vector_member_routes_enabled()
            // A broad filter fills `k` on the diluted round, which reads no
            // id blocks: probing its members only costs more.
            && (membership.selectivity() < vector_routes::member_probe_max_selectivity()
                || vector_routes::member_probe_max_selectivity() >= 1.0)
    });
    let mut max_rounds = if widen { MAX_WIDEN_ROUNDS } else { 1 };
    let mut mult = if let Some(membership) = membership.as_ref().filter(|_| widen) {
        // A known selectivity sizes the first round (`k / selectivity`, half
        // again as margin) instead of the blind ×8; an under-filled round
        // still widens below.
        let sized = (1.5 / membership.selectivity().max(f64::MIN_POSITIVE)).ceil();
        let floor = int8_pool;
        let applied_natively = !filter_groups.is_empty() && groups_native != Some(false);
        // 3.6 r3 (ab2-01/03): where a member route (the 3.5.5 member scan,
        // or the member probe in its place) stands behind an under-filled
        // round, the first round keeps 3.5.5's x8. Sizing assumes members
        // spread like the selectivity, but members cluster near their own
        // queries far more often (the x8 round then fills at 3.5.5's
        // cost), and an x8 round that under-fills hands over to the member
        // route, which needs no sized round before it. With the member
        // probe first (`NAMIDB_VECTOR_MEMBER_PROBE_FIRST=1`) the sizing is
        // 3.6.0-rc3's.
        let member_route_behind = !vector_routes::member_probe_first()
            && vector_member_routes_enabled()
            && vector_member_scan_after_rounds() > 0;
        if sized > OVERFETCH_BASE as f64
            && !applied_natively
            && !member_route_behind
            && vector_routes::enabled(Switch::BlindSizing)
        {
            // Nothing restricts the probe to eligible rows, so the x8 round
            // would dilute below `k` and only widen afterwards: start at the
            // first widening step that reaches the sized fetch, with the
            // rounds left from there (the final beam never narrows).
            let (step, rounds) = vector_routes::first_blind_step_at_least(sized.min(1e9) as usize);
            max_rounds = rounds;
            step.max(floor)
        } else {
            (sized.min(OVERFETCH_BASE as f64) as usize).max(floor)
        }
    } else if widen {
        OVERFETCH_BASE
    } else {
        int8_pool
    };
    // `None` means the first v4 posting probe has not happened; `Some(true)`
    // means repeat it as `ef` widens; `Some(false)` skips straight to the lazy
    // capped-sidecar/unfiltered fallback on later rounds.
    let mut native_groups_supported = if filter_groups.is_empty() || groups_native == Some(false) {
        Some(false)
    } else {
        None
    };

    // A filter with a known member set the index does not decide on its own.
    if let Some(membership) = membership
        .as_ref()
        .filter(|_| widen && !index_decides_filter)
    {
        let exact_cap = vector_routes::exact_set_cap();
        if exact_cap > 0 && flat_eligible.is_none() {
            // The set is exact and includes unflushed writes: no member,
            // no answer, and nothing to probe.
            if membership.ids.is_empty() {
                note.route = Some(Route::Empty);
                return Ok(Some(Vec::new()));
            }
            // Few members: scoring exactly those nodes beats any index
            // round, which still probes, re-ranks and dilutes its fetch.
            if membership.ids.len() <= exact_cap {
                *flat_eligible = Some(Some(membership.ids.as_ref().clone()));
                note.route = Some(Route::MembershipFlat);
                return Ok(None);
            }
        }
    }
    // The persisted hits of a round prepared outside the loop (a member
    // probe or a member scan), whether nothing wider exists, whether they
    // are provably every admitted persisted vector, and the route.
    #[allow(clippy::type_complexity)]
    let mut prepared_round: Option<(Vec<(NodeId, f32)>, bool, bool, Route)> = None;
    // 3.6 r3 (ab2-03): by default the member probe does not run at all;
    // the 3.5.5 route answers. The 3.5.5 first round (native groups or the
    // diluted over-fetch, a probe of about the unfiltered width) runs
    // first, and the 3.5.5 member scan follows a round that under-fills.
    // A dense member probe sees as many members as an unfiltered probe sees
    // rows, so it reads about `first_round_rows / selectivity` rows: as a
    // first round (3.6.0-rc3) it paid that even where the 3.5.5 first round
    // fills `k` (members cluster near their own queries far more often than
    // the selectivity predicts), and in the member scan's place it read as
    // many rows as the scan (every row for a filter of a few percent) at a
    // higher cost per row. The statistics at hand (member count,
    // selectivity) cannot tell the rare base where it reads fewer rows.
    // `NAMIDB_VECTOR_MEMBER_PROBE_FIRST=1` probes members first (3.6.0-rc3);
    // `NAMIDB_VECTOR_MEMBER_PROBE_DEFERRED=1` lets the member probe take the
    // member scan's place (see `vector_routes::member_probe_deferred`).
    let mut member_probe_deferred = member_probe_eligible && vector_routes::member_probe_deferred();
    // Whether the member probe took the first round's place (probe-first).
    let mut member_probe_was_first = false;
    if member_probe_eligible && vector_routes::member_probe_first() {
        member_probe_deferred = false;
        if let Some(membership) = membership.as_ref() {
            let admit = |id: &NodeId| membership.contains(id) && !delta_contains(id);
            note.rounds += 1;
            if let Some((hits, all_probed, complete)) = member_probe_round(
                snapshot,
                &index_name,
                &qv,
                k.saturating_mul(int8_pool),
                ef_search,
                if groups_native == Some(true) {
                    filter_groups
                } else {
                    &[][..]
                },
                &admit,
            )
            .await?
            {
                prepared_round = Some((hits, all_probed, complete, Route::MemberProbe));
                member_probe_was_first = true;
            }
            // `Unsupported` / unavailable: the rounds below answer as before.
        }
    }
    let mut capped_eligibility_resolved = false;
    let mut capped_eligibility: Option<BTreeSet<NodeId>> = None;

    // A fresh write supersedes its persisted version, so persisted hits for
    // delta ids are dropped below. Over-fetching by the whole delta keeps
    // `k * mult` survivors in the worst case, but under a write burst the
    // delta holds thousands of ids that are mostly NOT among the persisted
    // hits (a backfill gives nodes their first embedding), and asking the
    // index for `k + |delta|` hits with a beam that wide made every query
    // cost O(memtable). Ask for `k * mult` first and redo the round with the
    // full over-fetch only when superseded hits actually left fewer than
    // `k * mult` survivors; an accepted round therefore carries exactly the
    // guarantee the full over-fetch gave.
    let mut delta_overfetch = 0_usize;
    let mut rounds_left = max_rounds;
    // Under-filled rounds so far ([`vector_member_scan_after_rounds`]).
    let mut underfilled_rounds = 0_usize;
    let mut member_scanned = false;
    while rounds_left > 0 {
        let round_started = std::time::Instant::now();
        let kprime = k
            .saturating_mul(mult)
            .saturating_add(delta_overfetch)
            .max(k);
        // Beam width ≥ the fetch count so the beam can actually surface `kprime`
        // candidates. A user `$__vector_ef` is clamped only to `≥ kprime`, so for a
        // small `kprime` it can sit below the no-override default of 64 (a narrower
        // beam, lower recall); it is the recall/latency dial, not a one-way raise.
        // Correctness for a selective filter is still guaranteed by the flat
        // fallback below, regardless of the beam.
        let ef = match ef_search {
            Some(e) => e.max(kprime),
            None => kprime.max(64),
        };
        if prepared_round.is_none() {
            vector_routes::record_index_fetch(kprime);
        }
        // `search_k` is counted among posting-eligible members, before the
        // residual expression. It grows with the widening round so a second,
        // unsupported conjunct does not force an immediate flat scan.
        let search_k = kprime;
        let native = if prepared_round.is_some() || native_groups_supported == Some(false) {
            None
        } else {
            note.rounds += 1;
            match snapshot
                .try_vector_search_filter_groups(&index_name, &qv, search_k, ef, filter_groups)
                .await?
            {
                None => return Ok(None),
                Some(namidb_storage::VectorFilterSearch::Applied {
                    hits,
                    point_count,
                    eligible_count,
                }) => {
                    native_groups_supported = Some(true);
                    // Equality with `eligible_count` proves that every persisted
                    // vector admitted by the native postings was enumerated.
                    // Merely widening `ef` to the corpus size stops further ANN
                    // work, but is not itself a completeness proof: a malformed
                    // or disconnected graph may still return fewer candidates.
                    let persisted_complete = eligible_count == 0
                        || (eligible_count <= search_k && hits.len() == eligible_count);
                    let exhausted =
                        persisted_complete || u64::try_from(ef).unwrap_or(u64::MAX) >= point_count;
                    Some((hits, exhausted, persisted_complete))
                }
                Some(namidb_storage::VectorFilterSearch::Unsupported) => {
                    native_groups_supported = Some(false);
                    None
                }
            }
        };
        if native.is_none()
            && prepared_round.is_none()
            && native_groups_supported == Some(false)
            && !filter_groups.is_empty()
            && !capped_eligibility_resolved
        {
            capped_eligibility =
                resolve_capped_filter_eligibility(snapshot, label, filter_groups).await?;
            capped_eligibility_resolved = true;
            // This is a complete snapshot-wide sidecar result (including the
            // fresh overlay), so empty proves there can be no residual match.
            if capped_eligibility.as_ref().is_some_and(BTreeSet::is_empty) {
                note.route = Some(Route::Empty);
                return Ok(Some(Vec::new()));
            }
            // Few admitted nodes: scoring them exactly beats an index search
            // restricted to them, which still probes, reads and re-ranks its
            // over-fetch (and widens when they sit far from the query).
            if let Some(ids) = capped_eligibility.as_ref() {
                if source_filter.is_some()
                    && flat_eligible.is_none()
                    && ids.len() <= FILTERED_FLAT_FIRST_CAP
                {
                    *flat_eligible = Some(Some(ids.iter().copied().collect()));
                    note.route = Some(Route::CappedFlat);
                    return Ok(None);
                }
            }
        }
        // Hits of a member route never contain a fresh (delta) id.
        let mut from_members = false;
        let mut round_route = if widen { Route::Diluted } else { Route::Flat };
        let (raw_hits, index_exhausted, persisted_candidates_complete) =
            if let Some((hits, exhausted, complete, route)) = prepared_round.take() {
                from_members = true;
                round_route = route;
                (hits, exhausted, complete)
            } else if let Some(applied) = native {
                round_route = Route::Native;
                applied
            } else if let Some(eligible) = capped_eligibility.as_ref() {
                round_route = Route::CappedIndex;
                note.rounds += 1;
                let Some((hits, point_count)) = snapshot
                    .try_vector_search_filtered(&index_name, &qv, search_k, ef, eligible)
                    .await?
                else {
                    // A missing or corrupt `.vg` is not an empty persisted corpus.
                    return Ok(None);
                };
                // The sidecar set is complete for the snapshot, but it may include
                // nodes without an indexable vector. Only seeing every sidecar id in
                // the `.vg` proves the persisted candidate universe is complete.
                let persisted_complete = eligible.is_empty()
                    || (eligible.len() <= search_k && hits.len() == eligible.len());
                let exhausted =
                    persisted_complete || u64::try_from(ef).unwrap_or(u64::MAX) >= point_count;
                (hits, exhausted, persisted_complete)
            } else {
                note.rounds += 1;
                let Some((hits, point_count)) = snapshot
                    .try_vector_search_with_point_count(&index_name, &qv, kprime, ef)
                    .await?
                else {
                    return Ok(None);
                };
                // The decoded body, rather than fallible manifest metadata, supplies
                // the exact cardinality. Returning every point proves that `k` simply
                // exceeds the persisted vector corpus.
                let persisted_complete =
                    usize::try_from(point_count).is_ok_and(|count| hits.len() == count);
                // Unfiltered: fewer hits than asked means the index is drained.
                let exhausted = persisted_complete || hits.len() < kprime;
                (hits, exhausted, persisted_complete)
            };
        let probe_ms = round_started.elapsed().as_secs_f64() * 1e3;
        if delta_overfetch == 0 && delta_len > 0 && !index_exhausted && !from_members {
            let survivors = raw_hits
                .iter()
                .filter(|(id, _)| !delta_contains(id))
                .count();
            if survivors < k.saturating_mul(mult) {
                delta_overfetch = delta_len;
                continue;
            }
        }

        // int8 rescore (RFC-030): the index returned the QUANTIZED cosine, so
        // rescore every candidate with the true f32 metric from its stored
        // embedding BEFORE ranking/truncation — served scores and top-k
        // membership then match the flat scan, and a node scores identically
        // before vs after compaction folds it into the index. The materialise
        // loop below reuses the fetched views, so the lookups are not wasted.
        let raw_hits = match membership.as_ref() {
            Some(membership) => raw_hits
                .into_iter()
                .filter(|(id, _)| membership.contains(id))
                .collect::<Vec<_>>(),
            None => raw_hits,
        };
        let mut candidates_materialized_completely = delta_candidates_materialized_completely;
        let mut rescored_views: std::collections::HashMap<NodeId, NodeValue> =
            std::collections::HashMap::new();
        let pipelined = vector_routes::enabled(Switch::HydratePipeline);
        let hits: Vec<(NodeId, f64)> = if index_int8 {
            use futures::stream::{self, StreamExt};
            let mut exact = Vec::with_capacity(raw_hits.len());
            // Every candidate is re-scored before ranking, so the lookups
            // are independent: large chunks, two in flight, in order.
            let rescore_batch = if pipelined { VECTOR_HYDRATE_CHUNK } else { 64 };
            let chunk_ids: Vec<Vec<NodeId>> = raw_hits
                .chunks(rescore_batch)
                .map(|raw_chunk| raw_chunk.iter().map(|(id, _)| *id).collect())
                .collect();
            let mut lookups = stream::iter(
                chunk_ids
                    .into_iter()
                    .map(|ids| async move {
                        vector_routes::record_hydrate_call(ids.len());
                        snapshot.batch_lookup_nodes(label, &ids).await
                    })
                    .collect::<Vec<_>>(),
            )
            .buffered(if pipelined { 2 } else { 1 });
            for raw_chunk in raw_hits.chunks(rescore_batch) {
                crate::exec::limits::check_deadline()?;
                let hydrated = lookups
                    .next()
                    .await
                    .expect("one lookup per re-score chunk")?;
                for ((id, _quantized), view) in raw_chunk.iter().zip(hydrated) {
                    crate::exec::limits::check_deadline()?;
                    // A fresh upsert/tombstone deliberately supersedes this
                    // persisted hit. Its current embedding (or suppression) is
                    // already represented by `delta_scored`/`delta_ids`.
                    if delta_contains(id) {
                        continue;
                    }
                    let Some(view) = view else {
                        candidates_materialized_completely = false;
                        continue;
                    };
                    let node = NodeValue::from(view);
                    let Some(emb) = node.properties.get(property) else {
                        candidates_materialized_completely = false;
                        continue;
                    };
                    if let Some((s, _higher)) = vector_score(distance, emb, &q_rv, span)? {
                        exact.push((*id, s));
                        rescored_views.insert(*id, node);
                    } else {
                        candidates_materialized_completely = false;
                    }
                }
            }
            exact
        } else {
            raw_hits.into_iter().map(|(id, s)| (id, s as f64)).collect()
        };

        // Merge: deduped index hits not superseded by the delta, plus the
        // pre-scored delta. `seen` starts from the delta ids each round so a
        // superseded hit is dropped. The set also remains a defensive dedup
        // boundary for malformed index bodies; storage rejects manifests with
        // multiple full-corpus vector generations.
        let mut seen: BTreeSet<NodeId> = BTreeSet::new();
        let mut scored: Vec<(f64, NodeId)> = Vec::with_capacity(hits.len() + delta_scored.len());
        for (id, score) in hits {
            if !delta_contains(&id) && seen.insert(id) {
                scored.push((score, id));
            }
        }
        scored.extend(delta_scored.iter().copied());
        if higher_is_better {
            scored.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        } else {
            scored.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        }

        // Materialise in rank order, applying the residual filter; take up to k.
        // Per-candidate deadline probe: a widened filtered ANN can do many cold
        // node lookups and must stay interruptible the way the flat scan is.
        let mut out = Vec::with_capacity(query_initial_capacity(k, scored.len()));
        // A caller that needs only identities and scores (the hybrid dense
        // leg, which hydrates its fused top-k itself) skips hydration when no
        // residual predicate has to read the node: the hits already carry
        // exact scores (an int8 index was rescored from hydrated views above).
        if materialize == VectorRowMaterialization::IdentityOnly
            && (source_filter.is_none() || membership.is_some())
        {
            for &(score, id) in scored.iter().take(k) {
                let mut row = Row::new();
                row.set(alias.to_string(), node_runtime(id));
                row.set(score_alias.to_string(), RuntimeValue::Float(score));
                out.push(row);
            }
        }
        const HYDRATE_BATCH: usize = 64;
        let hydrate_candidates: &[(f64, NodeId)] = if out.is_empty() { &scored } else { &[] };
        // Which candidates to hydrate, in rank order. 3.5.5 (the pipeline
        // switch off): 64 at a time, one call after another. Pipelined: when
        // every hydrated candidate is emitted (no filter, or one its member
        // set already decided), exactly the missing rows, in chunks of up to
        // `VECTOR_HYDRATE_CHUNK` with two calls in flight; when the filter
        // must read the node, windows growing 64, 128, ... 1024 (at most
        // twice what is needed). Rows and order are identical.
        let filter_reads_nodes = source_filter.is_some() && membership.is_none();
        let mut next_candidate = 0_usize;
        let mut grow = HYDRATE_BATCH;
        'batches: while out.len() < k && next_candidate < hydrate_candidates.len() {
            use futures::stream::{self, StreamExt};
            crate::exec::limits::check_deadline()?;
            let (window_len, chunk_len) = if !pipelined {
                (HYDRATE_BATCH, HYDRATE_BATCH)
            } else if filter_reads_nodes {
                let window = grow;
                grow = grow.saturating_mul(2).min(VECTOR_HYDRATE_CHUNK);
                (window, VECTOR_HYDRATE_CHUNK)
            } else {
                (k - out.len(), VECTOR_HYDRATE_CHUNK)
            };
            let window_end = next_candidate
                .saturating_add(window_len.max(1))
                .min(hydrate_candidates.len());
            let window = &hydrate_candidates[next_candidate..window_end];
            next_candidate = window_end;
            let chunk_ids: Vec<Vec<NodeId>> = window
                .chunks(chunk_len)
                .map(|batch| {
                    batch
                        .iter()
                        .map(|(_, id)| *id)
                        .filter(|id| !rescored_views.contains_key(id))
                        .collect()
                })
                .collect();
            let mut lookups = stream::iter(
                chunk_ids
                    .into_iter()
                    .map(|ids| async move {
                        if !ids.is_empty() {
                            vector_routes::record_hydrate_call(ids.len());
                        }
                        let views = snapshot.batch_lookup_nodes(label, &ids).await;
                        (ids, views)
                    })
                    .collect::<Vec<_>>(),
            )
            .buffered(if pipelined { 2 } else { 1 });
            for batch in window.chunks(chunk_len) {
                crate::exec::limits::check_deadline()?;
                let (ids, hydrated) = lookups
                    .next()
                    .await
                    .expect("one lookup per hydration chunk");
                let hydrated = hydrated?;
                let mut hydrated_by_id: std::collections::HashMap<NodeId, NodeValue> = ids
                    .into_iter()
                    .zip(hydrated)
                    .filter_map(|(id, view)| view.map(|view| (id, NodeValue::from(view))))
                    .collect();
                for &(score, id) in batch {
                    if out.len() >= k {
                        break 'batches;
                    }
                    crate::exec::limits::check_deadline()?;
                    let node_value = match rescored_views.remove(&id) {
                        Some(nv) => nv,
                        None => match hydrated_by_id.remove(&id) {
                            Some(view) => view,
                            None => {
                                candidates_materialized_completely = false;
                                continue;
                            }
                        },
                    };
                    let mut row = Row::new();
                    row.set(alias.to_string(), RuntimeValue::Node(Arc::new(node_value)));
                    row.set(score_alias.to_string(), RuntimeValue::Float(score));
                    // Fresh-delta rows already passed the source predicate
                    // before scoring. Persisted hits still need the
                    // authoritative residual check after hydration (native
                    // postings may cover only part of the expression).
                    if let Some(filter) = source_filter {
                        if !delta_contains(&id)
                            && evaluate(filter, &row, params)?.as_bool() != Some(true)
                        {
                            continue;
                        }
                    }
                    out.push(row);
                }
            }
        }

        tracing::debug!(
            target: "namidb::search_timing",
            k,
            kprime,
            ef,
            route = round_route.as_str(),
            rounds = note.rounds,
            rows = out.len(),
            probe_ms,
            materialize_ms = round_started.elapsed().as_secs_f64() * 1e3 - probe_ms,
            "vector index round timing"
        );
        if out.len() >= k {
            note.route = Some(round_route);
            return Ok(Some(out));
        }
        // Every persisted eligible vector plus every fresh delta/tombstone was
        // reconciled and hydrated successfully. Fewer than k rows now proves the
        // snapshot itself has a short exact page; a corpus scan cannot add one.
        if persisted_candidates_complete && candidates_materialized_completely {
            note.route = Some(round_route);
            return Ok(Some(out));
        }
        // ANN exhaustion without the proof above (limited/disconnected search,
        // missing hydration, or a sidecar set containing non-vector nodes) still
        // needs the flat ground truth. Widening cannot improve a drained beam.
        if index_exhausted {
            break;
        }
        // A filter that under-fills the first round may be selective. When it
        // reads only node properties and admits few nodes, scoring exactly
        // those (the flat path) is cheaper than widening: every widened round
        // hydrates its whole over-fetch to evaluate the filter.
        if let Some(filter) = source_filter {
            if flat_eligible.is_none() {
                let eligible = selective_filter_eligible(
                    snapshot,
                    label,
                    alias,
                    property,
                    filter,
                    filter_groups,
                    params,
                )
                .await?;
                let selective = eligible.is_some();
                *flat_eligible = Some(eligible);
                if selective {
                    note.route = Some(Route::SelectiveFlat);
                    return Ok(None);
                }
            }
        }
        // A known membership the ANN probe keeps missing (its members sit far
        // from the query, or the filter admits too few for an over-fetch to
        // reach): score exactly the members, from the index's codes, instead
        // of widening towards the exact scan of every node.
        underfilled_rounds += 1;
        let scan_after = vector_member_scan_after_rounds();
        // 3.6 r3 (ab2-03): a deferred member probe answers where the member
        // scan would (see `member_probe_deferred`); a probe that under-fills
        // still gets the member scan below on its own round.
        if member_probe_deferred
            && !member_scanned
            && scan_after > 0
            && underfilled_rounds >= scan_after
            && round_route != Route::MemberProbe
        {
            member_probe_deferred = false;
            if let Some(membership) = membership.as_ref() {
                vector_routes::record_member_probe_deferred();
                let admit = |id: &NodeId| membership.contains(id) && !delta_contains(id);
                note.rounds += 1;
                if let Some((hits, all_probed, complete)) = member_probe_round(
                    snapshot,
                    &index_name,
                    &qv,
                    k.saturating_mul(int8_pool),
                    ef_search,
                    if groups_native == Some(true) {
                        filter_groups
                    } else {
                        &[][..]
                    },
                    &admit,
                )
                .await?
                {
                    prepared_round = Some((hits, all_probed, complete, Route::MemberProbe));
                    continue;
                }
            }
        }
        if !member_scanned && scan_after > 0 && underfilled_rounds >= scan_after {
            if let Some(membership) = membership.as_ref() {
                member_scanned = true;
                // Fresh writes are scored from the delta; their persisted
                // versions are superseded, so they never take a slot here.
                let admit = |id: &NodeId| membership.contains(id) && !delta_contains(id);
                note.rounds += 1;
                if let Some((hits, _point_count, complete)) = snapshot
                    .try_vector_search_members(&index_name, &qv, k, &admit)
                    .await?
                {
                    VECTOR_MEMBER_SCANS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    // Every persisted member was ranked: nothing wider exists.
                    prepared_round = Some((hits, true, complete, Route::MemberScan));
                    continue;
                }
            }
        }
        // An under-filled member probe used none of the widening rounds:
        // the first (sized) round still runs at its own width. A deferred
        // probe ran after that round, so the rounds widen as before.
        if round_route == Route::MemberProbe && member_probe_was_first {
            member_probe_was_first = false;
            continue;
        }
        mult = mult.saturating_mul(WIDEN_GROWTH);
        rounds_left -= 1;
    }

    // Fewer than k survivors even after widening (a selective source filter, or
    // index hits whose nodes vanished) — fall back to the exact flat scan: it
    // applies the same filter to every node and is the ground truth, never short.
    Ok(None)
}

/// Resolve the set of edge types an `Expand` operator must traverse.
///
/// `Some(types)` → traverse only the listed types (union for
/// alternation `[:A|:B]`). `None` (pattern wrote `-[r]->` without
/// a type label) → enumerate every edge type observable through the
/// snapshot (declared schema + memtable + persisted SSTs). Cost grows
/// linearly with the observed type count — EXPLAIN surfaces this so
/// users can opt back into typed expansion.
pub(crate) fn resolve_edge_types(
    snapshot: &Snapshot<'_>,
    edge_type: Option<&[String]>,
) -> Vec<String> {
    match edge_type {
        Some(types) => types.to_vec(),
        None => snapshot.observed_edge_types(),
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum EdgeReadMode {
    /// Topology-only read that may use the process-wide CSR cache.
    Topology,
    /// Full relationship value: source-keyed SST range plus properties.
    Properties,
    /// Bare `DELETE r`: source-keyed SST range without property decoding.
    SparseIdentity,
}

/// One BFS level's adjacency: `nodes[i]`'s partners over `edge_types`, in
/// type order — exactly [`neighbours_of_any`] per node. Reads run
/// `SEED_PREFETCH_CONCURRENCY` at a time and go type by type over the whole
/// level: a snapshot keeps only a few dozen edge-file readers open, and
/// node-major reads of a multi-type pattern cycle every type's files per
/// node, reopening each reader (footer and key array) on every read.
async fn read_level_neighbours(
    snapshot: &Snapshot<'_>,
    edge_types: &[String],
    direction: RelationshipDirection,
    nodes: &[NodeId],
    mode: EdgeReadMode,
) -> Result<Vec<Vec<EdgeView>>, ExecError> {
    use futures::stream::{self, StreamExt};
    let mut lists: Vec<Vec<EdgeView>> = vec![Vec::new(); nodes.len()];
    let concurrency = crate::exec::traversal_work::read_concurrency(SEED_PREFETCH_CONCURRENCY);
    for edge_type in edge_types {
        if batched_neighbours(snapshot, edge_type, nodes.len(), mode) {
            let mut offset = 0;
            for chunk in nodes.chunks(EDGE_BATCH_KEYS) {
                crate::exec::limits::check_deadline()?;
                let read = neighbours_of_many(snapshot, edge_type, direction, chunk, mode).await?;
                for (index, edges) in read.into_iter().enumerate() {
                    lists[offset + index].extend(edges);
                }
                offset += chunk.len();
            }
            continue;
        }
        let mut reads = stream::iter(nodes.iter().copied().enumerate())
            .map(|(index, node)| async move {
                neighbours_of(snapshot, edge_type, direction, node, mode)
                    .await
                    .map(|edges| (index, edges))
            })
            .buffered(concurrency);
        while let Some(read) = reads.next().await {
            crate::exec::limits::check_deadline()?;
            let (index, edges) = read?;
            lists[index].extend(edges);
        }
    }
    Ok(lists)
}

/// Keys one batched adjacency read ([`neighbours_of_many`]) asks for at once.
const EDGE_BATCH_KEYS: usize = 256;

/// Whether `count` nodes' adjacency along `edge_type` in `mode` is read with
/// one batched storage call ([`neighbours_of_many`]) instead of one read per
/// node. Identity reads of types with parallel rows stay per node;
/// `NAMIDB_EDGE_BATCH=0` turns it off.
fn batched_neighbours(
    snapshot: &Snapshot<'_>,
    edge_type: &str,
    count: usize,
    mode: EdgeReadMode,
) -> bool {
    count > 1
        && namidb_storage::edge_batch_enabled()
        && match mode {
            EdgeReadMode::Topology => true,
            EdgeReadMode::SparseIdentity => !snapshot.edge_type_has_parallel_rows(edge_type),
            EdgeReadMode::Properties => true,
        }
}

/// [`neighbours_of`] of every node in `nodes` (same order, same results),
/// read with one batched storage call per direction: a resident CSR answers
/// every node, otherwise each edge SST page is read once for the batch. Only
/// for the modes [`batched_neighbours`] admits.
async fn neighbours_of_many(
    snapshot: &Snapshot<'_>,
    edge_type: &str,
    direction: RelationshipDirection,
    nodes: &[NodeId],
    mode: EdgeReadMode,
) -> Result<Vec<Vec<EdgeView>>, ExecError> {
    let read = |dir: EdgeDirection| async move {
        let lists: Vec<Vec<EdgeView>> = if mode == EdgeReadMode::SparseIdentity {
            snapshot
                .batch_sorted_partners_via_sst(edge_type, nodes, dir)
                .await?
                .into_iter()
                .zip(nodes)
                .map(|(partners, node)| {
                    partners
                        .into_iter()
                        .map(|partner| {
                            let (src, dst) = match dir {
                                EdgeDirection::Forward => (*node, partner),
                                EdgeDirection::Inverse => (partner, *node),
                            };
                            EdgeView {
                                edge_type: edge_type.to_string(),
                                src,
                                dst,
                                properties: Default::default(),
                                lsn: 0,
                                ordinal: 0,
                            }
                        })
                        .collect()
                })
                .collect()
        } else if mode == EdgeReadMode::Properties {
            snapshot
                .batch_edge_lookup_via_sst(edge_type, nodes, dir)
                .await?
                .into_iter()
                .map(|view| view.edges)
                .collect()
        } else {
            snapshot
                .batch_edge_lookup_topology(edge_type, nodes, dir)
                .await?
                .into_iter()
                .map(|view| view.edges)
                .collect()
        };
        Ok::<_, ExecError>(lists)
    };
    match direction {
        RelationshipDirection::Right => read(EdgeDirection::Forward).await,
        RelationshipDirection::Left => read(EdgeDirection::Inverse).await,
        // Self-loops are dropped from the in half, as in `both_halves`.
        RelationshipDirection::Both => {
            let (outgoing, incoming) = if crate::exec::traversal_work::enabled(
                crate::exec::traversal_work::Switch::TraversalBatch,
            ) {
                futures::try_join!(read(EdgeDirection::Forward), read(EdgeDirection::Inverse))?
            } else {
                let outgoing = read(EdgeDirection::Forward).await?;
                (outgoing, read(EdgeDirection::Inverse).await?)
            };
            Ok(outgoing
                .into_iter()
                .zip(incoming)
                .map(|(mut out, incoming)| {
                    out.extend(incoming.into_iter().filter(|edge| edge.src != edge.dst));
                    out
                })
                .collect())
        }
    }
}

/// The partner of `edge` seen from `node`: the other end, or `node` itself
/// for a self-loop.
#[cfg_attr(not(test), allow(dead_code))]
fn partner_from(node: NodeId, edge: &EdgeView) -> NodeId {
    if edge.src == node {
        edge.dst
    } else {
        edge.src
    }
}

/// 3.7: [`read_level_neighbours`] as partner ids: node `i`'s ids are the
/// partner ([`partner_from`]) of each relationship that call returns for
/// `nodes[i]`, in the same order and with the same multiplicity. A topology
/// read answered by a resident CSR builds no [`EdgeView`] (see
/// [`Snapshot::batch_neighbour_ids`]). For callers that only follow the
/// partners (no relationship value, no relationship property).
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) async fn read_level_neighbour_ids(
    snapshot: &Snapshot<'_>,
    edge_types: &[String],
    direction: RelationshipDirection,
    nodes: &[NodeId],
    mode: EdgeReadMode,
) -> Result<NeighbourIds, ExecError> {
    use futures::stream::{self, StreamExt};
    let concurrency = crate::exec::traversal_work::read_concurrency(SEED_PREFETCH_CONCURRENCY);
    let mut per_type: Vec<NeighbourIds> = Vec::with_capacity(edge_types.len());
    for edge_type in edge_types {
        let mut ids = NeighbourIds::with_keys(nodes.len());
        if batched_neighbours(snapshot, edge_type, nodes.len(), mode) {
            for chunk in nodes.chunks(EDGE_BATCH_KEYS) {
                crate::exec::limits::check_deadline()?;
                let read =
                    neighbour_ids_of_many(snapshot, edge_type, direction, chunk, mode).await?;
                ids.extend_keys(&read);
            }
        } else {
            let mut reads = stream::iter(nodes.iter().copied())
                .map(|node| async move {
                    neighbours_of(snapshot, edge_type, direction, node, mode)
                        .await
                        .map(|edges| (node, edges))
                })
                .buffered(concurrency);
            while let Some(read) = reads.next().await {
                crate::exec::limits::check_deadline()?;
                let (node, edges) = read?;
                ids.ids
                    .extend(edges.iter().map(|edge| partner_from(node, edge)));
                ids.close_key();
            }
        }
        per_type.push(ids);
    }
    if per_type.len() == 1 {
        return Ok(per_type.pop().expect("one type"));
    }
    // Type order within each node, as `read_level_neighbours`.
    let mut out = NeighbourIds::with_keys(nodes.len());
    for i in 0..nodes.len() {
        for ids in &per_type {
            out.ids.extend_from_slice(ids.of(i));
        }
        out.close_key();
    }
    Ok(out)
}

/// 3.7: [`neighbours_of_many`] as partner ids ([`partner_from`] of each
/// relationship, same order and multiplicity), for the modes
/// [`batched_neighbours`] admits.
#[cfg_attr(not(test), allow(dead_code))]
async fn neighbour_ids_of_many(
    snapshot: &Snapshot<'_>,
    edge_type: &str,
    direction: RelationshipDirection,
    nodes: &[NodeId],
    mode: EdgeReadMode,
) -> Result<NeighbourIds, ExecError> {
    let read = |dir: EdgeDirection| async move {
        let ids = match mode {
            EdgeReadMode::SparseIdentity => {
                let mut ids = NeighbourIds::with_keys(nodes.len());
                for partners in snapshot
                    .batch_sorted_partners_via_sst(edge_type, nodes, dir)
                    .await?
                {
                    ids.ids.extend(partners);
                    ids.close_key();
                }
                ids
            }
            EdgeReadMode::Properties => {
                let mut ids = NeighbourIds::with_keys(nodes.len());
                for (view, node) in snapshot
                    .batch_edge_lookup_via_sst(edge_type, nodes, dir)
                    .await?
                    .into_iter()
                    .zip(nodes)
                {
                    ids.ids
                        .extend(view.edges.iter().map(|edge| partner_from(*node, edge)));
                    ids.close_key();
                }
                ids
            }
            EdgeReadMode::Topology => snapshot.batch_neighbour_ids(edge_type, nodes, dir).await?,
        };
        Ok::<_, ExecError>(ids)
    };
    match direction {
        RelationshipDirection::Right => read(EdgeDirection::Forward).await,
        RelationshipDirection::Left => read(EdgeDirection::Inverse).await,
        // Self-loops are dropped from the in half, as in `neighbours_of_many`.
        RelationshipDirection::Both => {
            let (outgoing, incoming) = if crate::exec::traversal_work::enabled(
                crate::exec::traversal_work::Switch::TraversalBatch,
            ) {
                futures::try_join!(read(EdgeDirection::Forward), read(EdgeDirection::Inverse))?
            } else {
                let outgoing = read(EdgeDirection::Forward).await?;
                (outgoing, read(EdgeDirection::Inverse).await?)
            };
            let mut out = NeighbourIds::with_keys(nodes.len());
            out.ids.reserve(outgoing.ids.len() + incoming.ids.len());
            for (i, node) in nodes.iter().enumerate() {
                out.ids.extend_from_slice(outgoing.of(i));
                out.ids
                    .extend(incoming.of(i).iter().filter(|partner| *partner != node));
                out.close_key();
            }
            Ok(out)
        }
    }
}

async fn neighbours_of_any(
    snapshot: &Snapshot<'_>,
    edge_types: &[String],
    direction: RelationshipDirection,
    node: NodeId,
    mode: EdgeReadMode,
) -> Result<Vec<EdgeView>, ExecError> {
    if edge_types.len() == 1 {
        return neighbours_of(snapshot, &edge_types[0], direction, node, mode).await;
    }
    // An untyped pattern reads every relationship type of the namespace:
    // issue the per-type reads together (in type order, so the result order
    // is unchanged) instead of one dependent chain of object reads after the
    // other.
    let mut all = Vec::new();
    for chunk in edge_types.chunks(EDGE_TYPE_READ_CONCURRENCY) {
        let mut reads: Vec<BoxFuture<'_, Result<Vec<EdgeView>, ExecError>>> =
            Vec::with_capacity(chunk.len());
        for et in chunk {
            reads.push(neighbours_of(snapshot, et, direction, node, mode).boxed());
        }
        for edges in futures::future::try_join_all(reads).await? {
            all.extend(edges);
        }
    }
    Ok(all)
}

/// Per-type adjacency reads of one node in flight at once.
const EDGE_TYPE_READ_CONCURRENCY: usize = 16;

/// Reads of one Expand's first hop in flight at once.
const SEED_PREFETCH_CONCURRENCY: usize = 16;

/// Largest partner list, per seed, that [`prefetch_seed_neighbours`] reads
/// ahead. Above it the seeds are read one at a time as before, so a run of
/// hubs never holds `SEED_PREFETCH_CONCURRENCY` huge lists at once.
const SEED_PREFETCH_MAX_DEGREE: u64 = 1_024;

/// Upper bound of the partner count any one node can have over `edge_types`
/// in `direction` across the persisted edge SSTs: the sum of every matching
/// SST's maximum degree. Memtable edges are not counted (they are already
/// resident). `None` when no SST of those types exists.
fn persisted_degree_bound(
    snapshot: &Snapshot<'_>,
    edge_types: &[String],
    direction: RelationshipDirection,
) -> Option<u64> {
    use namidb_storage::manifest::{KindSpecificStats, SstKind};
    let wanted = |kind: SstKind| match direction {
        RelationshipDirection::Right => kind == SstKind::EdgesFwd,
        RelationshipDirection::Left => kind == SstKind::EdgesInv,
        RelationshipDirection::Both => matches!(kind, SstKind::EdgesFwd | SstKind::EdgesInv),
    };
    let mut bound: Option<u64> = None;
    for desc in &snapshot.manifest().manifest.ssts {
        if !wanted(desc.kind) || !edge_types.contains(&desc.scope) {
            continue;
        }
        let KindSpecificStats::Edges {
            degree_histogram, ..
        } = &desc.kind_specific
        else {
            continue;
        };
        bound = Some(
            bound
                .unwrap_or(0)
                .saturating_add(degree_histogram.max_degree),
        );
    }
    bound
}

/// Input rows of one Expand whose first hop is read ahead at a time. The
/// read-ahead state (the window's distinct seeds or endpoint pairs, and the
/// probe results of the Expand-Into form) is bounded by this, not by the
/// operator's input size.
const SEED_PREFETCH_WINDOW: usize = 4_096;

/// Read the first-hop adjacency of every distinct seed in `rows` (one window
/// of an Expand's input) with [`SEED_PREFETCH_CONCURRENCY`] reads in flight,
/// into the Expand's neighbour memo. The caller only asks when the edge
/// statistics bound every seed's partner list by
/// [`SEED_PREFETCH_MAX_DEGREE`]. Stops at the memo's edge budget; seeds left
/// out are read on demand by the per-row loop, exactly as without the
/// prefetch. The memo is keyed by node alone, so a later hop reuses an entry
/// just like the loop's own memo hits. Returns `false` once the budget is
/// spent, so later windows do not read ahead only to discard.
#[allow(clippy::too_many_arguments)]
async fn prefetch_seed_neighbours(
    rows: &[Row],
    source: &str,
    edge_types: &[String],
    direction: RelationshipDirection,
    snapshot: &Snapshot<'_>,
    mode: EdgeReadMode,
    memo: &mut HashMap<NodeId, Arc<Vec<EdgeView>>>,
    memo_edges: &mut usize,
    max_memo_edges: usize,
    meter: &mut crate::exec::memory::GrowthMeter,
    hubs: bool,
    hub_degree_bound: Option<u64>,
) -> Result<bool, ExecError> {
    use futures::stream::{self, StreamExt};
    // With hubs in the edge type, fewer lists are in flight at once and the
    // window stops reading ahead past an edge budget (the rest of its seeds
    // read on demand, as without the read-ahead); the next window reads
    // ahead again.
    let (concurrency, window_budget) = if hubs {
        (HUB_PREFETCH_CONCURRENCY, HUB_PREFETCH_WINDOW_EDGES)
    } else {
        (
            crate::exec::traversal_work::read_concurrency(SEED_PREFETCH_CONCURRENCY),
            usize::MAX,
        )
    };
    let mut window_edges = 0usize;
    let mut seen = std::collections::HashSet::new();
    let seeds: Vec<NodeId> = rows
        .iter()
        .filter_map(|row| match row.get(source) {
            Some(RuntimeValue::Node(n)) => Some(n.id),
            _ => None,
        })
        .filter(|id| !memo.contains_key(id) && seen.insert(*id))
        .collect();
    if seeds.len() < 2 {
        return Ok(true);
    }
    if !hubs
        && edge_types
            .iter()
            .all(|edge_type| batched_neighbours(snapshot, edge_type, seeds.len(), mode))
    {
        // One batched read per edge type and chunk of seeds; the lists are
        // taken in seed order under the same budgets as the per-seed reads.
        for chunk in seeds.chunks(EDGE_BATCH_KEYS) {
            crate::exec::limits::check_deadline()?;
            let mut lists: Vec<Vec<EdgeView>> = vec![Vec::new(); chunk.len()];
            for edge_type in edge_types {
                let read = neighbours_of_many(snapshot, edge_type, direction, chunk, mode).await?;
                for (list, edges) in lists.iter_mut().zip(read) {
                    list.extend(edges);
                }
            }
            for (id, edges) in chunk.iter().copied().zip(lists) {
                if memo_edges.saturating_add(edges.len()) > max_memo_edges {
                    return Ok(false);
                }
                if meter.active() {
                    meter.add(estimate_edges_bytes(&edges))?;
                }
                *memo_edges += edges.len();
                memo.insert(id, Arc::new(edges));
            }
        }
        return Ok(true);
    }
    // 3.7: with hubs in the edge type the seeds were read one at a time
    // (four in flight), each paying its own index, offset and property-page
    // reads. When the persisted degree bound lets a batch's worst case fit
    // the window's edge budget, read them in batches of that many seeds
    // instead: at most one batch of lists is held at once, and the memo and
    // window budgets apply exactly as below. `NAMIDB_HUB_BATCH=0` turns it
    // off.
    if let Some(batch) = hub_batch_keys(hub_degree_bound) {
        if hubs
            && edge_types
                .iter()
                .all(|edge_type| batched_neighbours(snapshot, edge_type, seeds.len(), mode))
        {
            HUB_BATCHES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            for chunk in seeds.chunks(batch) {
                crate::exec::limits::check_deadline()?;
                let mut lists: Vec<Vec<EdgeView>> = vec![Vec::new(); chunk.len()];
                for edge_type in edge_types {
                    let read =
                        neighbours_of_many(snapshot, edge_type, direction, chunk, mode).await?;
                    for (list, edges) in lists.iter_mut().zip(read) {
                        list.extend(edges);
                    }
                }
                for (id, edges) in chunk.iter().copied().zip(lists) {
                    if memo_edges.saturating_add(edges.len()) > max_memo_edges {
                        return Ok(false);
                    }
                    if meter.active() {
                        meter.add(estimate_edges_bytes(&edges))?;
                    }
                    *memo_edges += edges.len();
                    window_edges = window_edges.saturating_add(edges.len());
                    memo.insert(id, Arc::new(edges));
                }
                if window_edges >= window_budget {
                    break;
                }
            }
            return Ok(true);
        }
    }
    let mut reads = stream::iter(seeds)
        .map(|id| async move {
            neighbours_of_any(snapshot, edge_types, direction, id, mode)
                .await
                .map(|edges| (id, edges))
        })
        .buffered(concurrency);
    while let Some(read) = reads.next().await {
        crate::exec::limits::check_deadline()?;
        let (id, edges) = read?;
        if memo_edges.saturating_add(edges.len()) > max_memo_edges {
            return Ok(false);
        }
        if meter.active() {
            meter.add(estimate_edges_bytes(&edges))?;
        }
        *memo_edges += edges.len();
        window_edges = window_edges.saturating_add(edges.len());
        memo.insert(id, Arc::new(edges));
        if window_edges >= window_budget {
            break;
        }
    }
    Ok(true)
}

/// Partner lists in flight at once when the edge type holds hubs.
const HUB_PREFETCH_CONCURRENCY: usize = 4;

/// Fewest seeds per batch worth batching a hub window for; below it the
/// seeds are read one at a time, [`HUB_PREFETCH_CONCURRENCY`] in flight.
const HUB_BATCH_MIN_KEYS: usize = 8;

/// Hub windows read in batches ([`hub_batch_keys`]), process-wide.
static HUB_BATCHES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Hub windows [`prefetch_seed_neighbours`] read in batches so far.
pub fn hub_batch_windows() -> u64 {
    HUB_BATCHES.load(std::sync::atomic::Ordering::Relaxed)
}

thread_local! {
    static HUB_BATCH_TEST_OVERRIDE: std::cell::Cell<Option<bool>> =
        const { std::cell::Cell::new(None) };
}

/// Turn the hub batches on or off on the CURRENT thread (`None` restores
/// the process setting). For differential tests on a current-thread runtime.
pub fn set_hub_batch_for_tests(on: Option<bool>) {
    HUB_BATCH_TEST_OVERRIDE.with(|cell| cell.set(on));
}

fn hub_batch_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    HUB_BATCH_TEST_OVERRIDE
        .with(std::cell::Cell::get)
        .unwrap_or_else(|| {
            *ON.get_or_init(|| {
                !std::env::var("NAMIDB_HUB_BATCH")
                    .map(|raw| matches!(raw.trim(), "0" | "false" | "off" | "no"))
                    .unwrap_or(false)
            })
        })
}

/// Seeds per batch of a hub window whose partner lists are bounded by
/// `degree_bound` each: as many as fit [`HUB_PREFETCH_WINDOW_EDGES`] in the
/// worst case, at most [`EDGE_BATCH_KEYS`]. `None` when fewer than
/// [`HUB_BATCH_MIN_KEYS`] fit, the bound is unknown, or the batches are off.
fn hub_batch_keys(degree_bound: Option<u64>) -> Option<usize> {
    let bound = usize::try_from(degree_bound?.max(1)).unwrap_or(usize::MAX);
    let keys = (HUB_PREFETCH_WINDOW_EDGES / bound).min(EDGE_BATCH_KEYS);
    (keys >= HUB_BATCH_MIN_KEYS && hub_batch_enabled()).then_some(keys)
}

/// Edges one window reads ahead when the edge type holds hubs.
const HUB_PREFETCH_WINDOW_EDGES: usize = 262_144;

/// Endpoints resolved together for one seed window at most. Beyond it each
/// seed resolves its own endpoints as before (the 3.5.4 window rule, kept
/// with `NAMIDB_EXPAND_SUBWINDOWS=0`).
const SEED_WINDOW_TARGETS_MAX: usize = 4_096;

/// Endpoints of one sub-window when the hop only proves membership or
/// existence (one bool per id).
const SUBWINDOW_MEMBERSHIP_TARGETS: usize = 65_536;

/// Endpoints of one sub-window when the hop hydrates them: the views are
/// held until the sub-window's seeds are done, so this stays the 3.5.4
/// window size.
const SUBWINDOW_VIEW_TARGETS: usize = SEED_WINDOW_TARGETS_MAX;

/// The endpoint batches of one seed window: consecutive groups of seeds
/// (sub-windows) whose endpoints were resolved with one call each.
pub(crate) struct WindowTargets {
    subs: Vec<(crate::exec::id_hash::IdSet, ExpandTargets)>,
    /// Seed id -> the sub-window that resolved its endpoints.
    seed_sub: crate::exec::id_hash::IdMap<usize>,
    /// 3.7: seed id -> the partner list whose endpoints its sub-window
    /// resolved (held, so the identity below cannot be reused).
    seed_lists: crate::exec::id_hash::IdMap<Arc<Vec<EdgeView>>>,
}

impl WindowTargets {
    /// The resolved endpoints for a row whose seed is `seed` and whose hop
    /// reaches `targets`, when one sub-window covers them all.
    fn for_seed(&self, seed: NodeId, targets: &[NodeId]) -> Option<&ExpandTargets> {
        let (covered, resolved) = &self.subs[*self.seed_sub.get(&seed)?];
        targets
            .iter()
            .all(|id| covered.contains(id))
            .then_some(resolved)
    }

    /// [`Self::for_seed`] for a row whose hop walks `list`: when it is the
    /// very list the seed's sub-window resolved, every endpoint it reaches
    /// is covered (3.7).
    fn for_seed_list(&self, seed: NodeId, list: &Arc<Vec<EdgeView>>) -> Option<&ExpandTargets> {
        if !Arc::ptr_eq(self.seed_lists.get(&seed)?, list) {
            return None;
        }
        Some(&self.subs[*self.seed_sub.get(&seed)?].1)
    }
}

/// Resolve the endpoints of a whole seed window of a single hop at once.
///
/// [`prepare_expand_targets`] ran per seed, so a low-degree hop over many
/// seeds (every row of a ranked search joined to its parent, say) paid its
/// label-membership proof or node hydration as a few dependent reads per
/// seed. The window's partner lists are already memoised by
/// [`prefetch_seed_neighbours`]; their union is resolved here with the
/// hop's own arguments. Every answer [`ExpandTargets`] gives is per
/// endpoint id, so each seed reads the shared result exactly as it would its
/// own.
///
/// The seeds are walked in order and cut into sub-windows whenever the
/// union of their endpoints would pass the batch size
/// ([`SUBWINDOW_MEMBERSHIP_TARGETS`] for an identity-only hop,
/// [`SUBWINDOW_VIEW_TARGETS`] when the endpoints are hydrated), one call
/// per sub-window. 3.5.4 gave up on the whole window past 4,096 endpoints,
/// so a window of degree-14 seeds paid one call per seed. A seed whose own
/// list does not fit, or that is not in the memo, resolves alone as before.
/// Returns `None` when the window has fewer than two seeds.
#[allow(clippy::too_many_arguments)]
async fn window_expand_targets(
    rows: &[Row],
    source: &str,
    direction: RelationshipDirection,
    snapshot: &Snapshot<'_>,
    memo: &HashMap<NodeId, Arc<Vec<EdgeView>>>,
    target_labels: &[String],
    skip_target_materialize: bool,
    target_budget: Option<usize>,
    endpoint_projection: Option<&BTreeSet<String>>,
    prefilter: Option<&dyn namidb_storage::read::ProjectedNodeFilter>,
) -> Result<(Option<WindowTargets>, Option<usize>), ExecError> {
    let sub_windows =
        crate::exec::graph_routes::enabled(crate::exec::graph_routes::Switch::SubWindows);
    let cap = if !sub_windows {
        SEED_WINDOW_TARGETS_MAX
    } else if skip_target_materialize {
        SUBWINDOW_MEMBERSHIP_TARGETS
    } else {
        SUBWINDOW_VIEW_TARGETS
    };
    let mut seeds = crate::exec::id_hash::id_set(rows.len());
    // Sub-windows under construction: (covered, targets in order, seeds).
    let mut groups: Vec<(crate::exec::id_hash::IdSet, Vec<NodeId>, Vec<NodeId>)> =
        vec![Default::default()];
    // The partner list each seed added to its group covers.
    let mut lists: crate::exec::id_hash::IdMap<Arc<Vec<EdgeView>>> =
        crate::exec::id_hash::id_map(rows.len());
    // 3.6 ftrav: endpoints taken so far, against `target_budget` (a capped
    // window). The window is cut before the row whose seed would pass the
    // budget; the cut is returned so the caller starts its next window there.
    let mut taken = 0usize;
    let mut cut: Option<usize> = None;
    for (row_index, row) in rows.iter().enumerate() {
        let Some(RuntimeValue::Node(seed)) = row.get(source) else {
            continue;
        };
        if !seeds.insert(seed.id) {
            continue;
        }
        let Some(edges) = memo.get(&seed.id) else {
            continue;
        };
        let mut fresh: Vec<NodeId> = Vec::new();
        {
            let (covered, _, _) = groups.last().expect("one group");
            let mut local = crate::exec::id_hash::id_set(edges.len());
            for edge in edges.iter() {
                let target = partner_id(edge, direction, seed.id);
                if !covered.contains(&target) && local.insert(target) {
                    fresh.push(target);
                }
            }
        }
        if target_budget.is_some_and(|budget| taken.saturating_add(fresh.len()) > budget) {
            seeds.remove(&seed.id);
            cut = Some(row_index);
            break;
        }
        let current_len = groups.last().map_or(0, |group| group.1.len());
        if current_len + fresh.len() > cap {
            if !sub_windows {
                // 3.5.4: one window or none.
                return Ok((None, cut));
            }
            // Recompute against a new (empty) group: every partner is
            // fresh there.
            let mut local = crate::exec::id_hash::id_set(edges.len());
            fresh = edges
                .iter()
                .map(|edge| partner_id(edge, direction, seed.id))
                .filter(|target| local.insert(*target))
                .collect();
            // This seed's list alone is over the batch size: it resolves
            // on its own, as before.
            if fresh.len() > cap {
                continue;
            }
            groups.push(Default::default());
        }
        let group = groups.last_mut().expect("one group");
        taken = taken.saturating_add(fresh.len());
        for target in fresh {
            group.0.insert(target);
            group.1.push(target);
        }
        group.2.push(seed.id);
        lists.insert(seed.id, Arc::clone(edges));
    }
    if seeds.len() < 2 {
        return Ok((None, cut));
    }
    let mut out = WindowTargets {
        subs: Vec::with_capacity(groups.len()),
        seed_sub: crate::exec::id_hash::id_map(seeds.len()),
        seed_lists: crate::exec::id_hash::id_map(seeds.len()),
    };
    for (covered, targets, group_seeds) in groups {
        if targets.is_empty() || group_seeds.is_empty() {
            continue;
        }
        crate::exec::limits::check_deadline()?;
        let resolved = prepare_expand_targets_filtered(
            snapshot,
            target_labels,
            &targets,
            skip_target_materialize,
            true,
            false,
            endpoint_projection,
            prefilter,
        )
        .await?;
        if sub_windows {
            crate::exec::graph_routes::record_expand_subwindow();
        }
        let index = out.subs.len();
        for seed in group_seeds {
            out.seed_sub.insert(seed, index);
            if let Some(list) = lists.remove(&seed) {
                out.seed_lists.insert(seed, list);
            }
        }
        out.subs.push((covered, resolved));
    }
    if out.subs.is_empty() {
        return Ok((None, cut));
    }
    Ok((Some(out), cut))
}

/// Estimated heap footprint of a memoised partner list, for the query's
/// working-memory account.
fn estimate_edges_bytes(edges: &[EdgeView]) -> usize {
    edges.iter().map(EdgeView::estimated_bytes).fold(
        std::mem::size_of_val(edges).saturating_add(64),
        usize::saturating_add,
    )
}

/// Run the Expand-Into probe of every row of `rows` (one window of a
/// single-hop, back-referencing Expand's input) with
/// [`SEED_PREFETCH_CONCURRENCY`] probes in flight. Each probe is a point read
/// whatever the endpoints' degrees, and returns at most one edge per type and
/// direction, so the map holds at most a window's worth of small entries.
async fn prefetch_exact_edges(
    rows: &[Row],
    source: &str,
    target: &str,
    edge_types: &[String],
    direction: RelationshipDirection,
    snapshot: &Snapshot<'_>,
    mode: EdgeReadMode,
) -> Result<HashMap<(NodeId, NodeId), Vec<EdgeView>>, ExecError> {
    use futures::stream::{self, StreamExt};
    let mut seen = std::collections::HashSet::new();
    let pairs: Vec<(NodeId, NodeId)> = rows
        .iter()
        .filter_map(|row| match (row.get(source), row.get(target)) {
            (Some(RuntimeValue::Node(from)), Some(RuntimeValue::Node(to))) => {
                Some((from.id, to.id))
            }
            _ => None,
        })
        .filter(|pair| seen.insert(*pair))
        .collect();
    let mut out = HashMap::with_capacity(pairs.len());
    if pairs.len() < 2 {
        return Ok(out);
    }
    let mut probes = stream::iter(pairs)
        .map(|(from, to)| async move {
            exact_edges_between_any(snapshot, edge_types, direction, from, to, mode)
                .await
                .map(|edges| ((from, to), edges))
        })
        .buffered(SEED_PREFETCH_CONCURRENCY);
    while let Some(probe) = probes.next().await {
        crate::exec::limits::check_deadline()?;
        let (pair, edges) = probe?;
        out.insert(pair, edges);
    }
    Ok(out)
}

/// Exact Expand-Into probe for a pattern whose two endpoint aliases are
/// already bound. Physical edge identity is `(type, src, dst)`, so a
/// single-hop MATCH must not enumerate either endpoint's full adjacency just
/// to discard every partner except `to`.
async fn exact_edges_between_any(
    snapshot: &Snapshot<'_>,
    edge_types: &[String],
    direction: RelationshipDirection,
    from: NodeId,
    to: NodeId,
    mode: EdgeReadMode,
) -> Result<Vec<EdgeView>, ExecError> {
    let mut out = Vec::with_capacity(edge_types.len());
    for edge_type in edge_types {
        // 3.7: when many rows probe against the same endpoint, its partner
        // set (read once per statement) rules out the pairs it lacks.
        if bound_end_rules_out(snapshot, edge_type, direction, from, to).await? {
            continue;
        }
        match direction {
            RelationshipDirection::Right => {
                out.extend(exact_edge(snapshot, edge_type, from, to, mode).await?);
            }
            RelationshipDirection::Left => {
                out.extend(exact_edge(snapshot, edge_type, to, from, mode).await?);
            }
            RelationshipDirection::Both => {
                out.extend(exact_edge(snapshot, edge_type, from, to, mode).await?);
                // `neighbours_of(Both)` yields a self-loop only from its
                // forward half; keep the same multiplicity/order here.
                if from != to {
                    out.extend(exact_edge(snapshot, edge_type, to, from, mode).await?);
                }
            }
        }
    }
    Ok(out)
}

/// Whether a statement-scoped bound-end set proves that no `edge_type`
/// relationship joins `from` and `to` in `direction` (seen from `from`).
/// Either endpoint's set may answer; see [`crate::exec::subquery_memo`].
async fn bound_end_rules_out(
    snapshot: &Snapshot<'_>,
    edge_type: &str,
    direction: RelationshipDirection,
    from: NodeId,
    to: NodeId,
) -> Result<bool, ExecError> {
    fn code(direction: RelationshipDirection) -> u8 {
        match direction {
            RelationshipDirection::Right => 0,
            RelationshipDirection::Left => 1,
            RelationshipDirection::Both => 2,
        }
    }
    let reversed = match direction {
        RelationshipDirection::Right => RelationshipDirection::Left,
        RelationshipDirection::Left => RelationshipDirection::Right,
        RelationshipDirection::Both => RelationshipDirection::Both,
    };
    // The back-referenced end (`to`) first: it is the one a pattern
    // predicate keeps fixed while the other end varies per row.
    for (end, partner, seen_from_end) in [(to, from, reversed), (from, to, direction)] {
        let ruled_out = crate::exec::subquery_memo::proves_no_edge(
            snapshot,
            edge_type,
            code(seen_from_end),
            end,
            partner,
            || {
                neighbours_of(
                    snapshot,
                    edge_type,
                    seen_from_end,
                    end,
                    EdgeReadMode::Topology,
                )
                .boxed()
            },
        )
        .await?;
        if ruled_out {
            return Ok(true);
        }
    }
    Ok(false)
}

async fn exact_edge(
    snapshot: &Snapshot<'_>,
    edge_type: &str,
    src: NodeId,
    dst: NodeId,
    mode: EdgeReadMode,
) -> Result<Vec<EdgeView>, ExecError> {
    // Every relationship of the pair: parallel relationships are distinct
    // matches. A type that never held parallel rows has at most one.
    if mode == EdgeReadMode::Properties {
        return snapshot
            .lookup_edge_instances_via_sst(edge_type, src, dst)
            .await
            .map_err(ExecError::from);
    }
    if snapshot.edge_type_has_parallel_rows(edge_type) {
        // 3.6 c-edges: identity from the multiplicity metadata (the
        // property path when it is incomplete).
        return snapshot
            .lookup_edge_instances_topology(edge_type, src, dst)
            .await
            .map_err(ExecError::from);
    }
    // 3.7: the resident CSR answers before the files are probed.
    let exists = match snapshot.contains_edge_via_csr(edge_type, src, dst).await? {
        Some(exists) => exists,
        None => snapshot.contains_edge_via_sst(edge_type, src, dst).await?,
    };
    if !exists {
        return Ok(Vec::new());
    }
    Ok(vec![EdgeView {
        edge_type: edge_type.to_string(),
        src,
        dst,
        properties: Default::default(),
        lsn: 0,
        ordinal: 0,
    }])
}

async fn neighbours_of(
    snapshot: &Snapshot<'_>,
    edge_type: &str,
    direction: RelationshipDirection,
    node: NodeId,
    mode: EdgeReadMode,
) -> Result<Vec<EdgeView>, ExecError> {
    // Plan-aware routing (RFC-018 §4): when the rel binding the Expand
    // produces is consumed downstream as a whole value or as `r.prop`, we
    // force the SST path so `EdgeView.properties` is populated. A bare
    // `DELETE r` also uses the source-keyed SST path, but only decodes the
    // relationship identity: rebuilding a whole-type CSR after every
    // manifest-changing delete batch would be O(total edges) per batch.
    // Unreferenced topology-only expands retain the default CSR dispatch.
    if mode == EdgeReadMode::Properties {
        return match direction {
            RelationshipDirection::Right => {
                Ok(snapshot.out_edges_via_sst(edge_type, node).await?.edges)
            }
            RelationshipDirection::Left => {
                Ok(snapshot.in_edges_via_sst(edge_type, node).await?.edges)
            }
            // A self-loop (src == dst == node) is in BOTH out and in edges;
            // out_edges already yielded it, so `both_halves` drops it from the
            // in half or an undirected match returns/counts it twice.
            RelationshipDirection::Both => {
                both_halves(
                    async {
                        Ok::<_, ExecError>(snapshot.out_edges_via_sst(edge_type, node).await?.edges)
                    },
                    async {
                        Ok::<_, ExecError>(snapshot.in_edges_via_sst(edge_type, node).await?.edges)
                    },
                )
                .await
            }
        };
    }
    if mode == EdgeReadMode::SparseIdentity {
        return match direction {
            RelationshipDirection::Right => {
                identity_edges_via_sst(snapshot, edge_type, node, EdgeDirection::Forward).await
            }
            RelationshipDirection::Left => {
                identity_edges_via_sst(snapshot, edge_type, node, EdgeDirection::Inverse).await
            }
            RelationshipDirection::Both => {
                both_halves(
                    identity_edges_via_sst(snapshot, edge_type, node, EdgeDirection::Forward),
                    identity_edges_via_sst(snapshot, edge_type, node, EdgeDirection::Inverse),
                )
                .await
            }
        };
    }
    // Topology mode: CSR when attached, else the SLIM identity fallback —
    // never the property-hydrating SST path (item 62: an O(deg) property
    // decode per probe on a 53k-degree node, for edges whose properties
    // this mode is guaranteed never to read).
    match direction {
        RelationshipDirection::Right => Ok(snapshot
            .edge_lookup_topology(edge_type, node, EdgeDirection::Forward)
            .await?
            .edges),
        RelationshipDirection::Left => Ok(snapshot
            .edge_lookup_topology(edge_type, node, EdgeDirection::Inverse)
            .await?
            .edges),
        // Self-loops are dropped from the in half — the forward half already
        // yielded them (see the via_sst path above).
        RelationshipDirection::Both => {
            both_halves(
                async {
                    Ok::<_, ExecError>(
                        snapshot
                            .edge_lookup_topology(edge_type, node, EdgeDirection::Forward)
                            .await?
                            .edges,
                    )
                },
                async {
                    Ok::<_, ExecError>(
                        snapshot
                            .edge_lookup_topology(edge_type, node, EdgeDirection::Inverse)
                            .await?
                            .edges,
                    )
                },
            )
            .await
        }
    }
}

// 3.6 ftrav
/// An undirected adjacency read: the outgoing half, then the incoming half
/// without self-loops (the outgoing half already holds them). The halves
/// were read one after the other, two dependent round trips per node; they
/// now run together (`NAMIDB_TRAVERSAL_BATCH=0` keeps them sequential). The
/// result order is the same either way.
async fn both_halves<O, I>(outgoing: O, incoming: I) -> Result<Vec<EdgeView>, ExecError>
where
    O: std::future::Future<Output = Result<Vec<EdgeView>, ExecError>>,
    I: std::future::Future<Output = Result<Vec<EdgeView>, ExecError>>,
{
    let (mut out, incoming) = if crate::exec::traversal_work::enabled(
        crate::exec::traversal_work::Switch::TraversalBatch,
    ) {
        futures::try_join!(outgoing, incoming)?
    } else {
        let out = outgoing.await?;
        (out, incoming.await?)
    };
    out.extend(incoming.into_iter().filter(|edge| edge.src != edge.dst));
    Ok(out)
}

async fn identity_edges_via_sst(
    snapshot: &Snapshot<'_>,
    edge_type: &str,
    node: NodeId,
    direction: EdgeDirection,
) -> Result<Vec<EdgeView>, ExecError> {
    if snapshot.edge_type_has_parallel_rows(edge_type) {
        // Partner lists collapse parallel relationships: 3.6 c-edges expands
        // them from the multiplicity metadata (the row path, one view and
        // ordinal per relationship, when it is incomplete).
        return Ok(snapshot
            .identity_edge_instances_via_sst(edge_type, node, direction)
            .await?);
    }
    let partners = snapshot
        .sorted_partners_via_sst(edge_type, node, direction)
        .await?;
    Ok(partners
        .into_iter()
        .map(|partner| {
            let (src, dst) = match direction {
                EdgeDirection::Forward => (node, partner),
                EdgeDirection::Inverse => (partner, node),
            };
            EdgeView {
                edge_type: edge_type.to_string(),
                src,
                dst,
                properties: Default::default(),
                // Runtime relationship values do not expose LSN, and a
                // tombstone is keyed solely by (type, src, dst).
                lsn: 0,
                ordinal: 0,
            }
        })
        .collect())
}

/// Stored identities `(edge_type, src, dst)` of the relationships an
/// Expand's `unique_rels` bindings hold: a relationship, or each element of
/// a variable-length hop's list. NULL (an unmatched OPTIONAL hop) holds none.
fn bound_rel_keys<'v>(
    values: impl IntoIterator<Item = Option<&'v RuntimeValue>>,
) -> Vec<EdgeIdentity> {
    fn push(v: &RuntimeValue, out: &mut Vec<EdgeIdentity>) {
        match v {
            RuntimeValue::Rel(r) => out.push((r.edge_type.clone(), r.src, r.dst, r.ordinal)),
            RuntimeValue::List(items) => items.iter().for_each(|i| push(i, out)),
            _ => {}
        }
    }
    let mut out = Vec::new();
    for v in values.into_iter().flatten() {
        push(v, &mut out);
    }
    out
}

/// Cypher relationship uniqueness across the hops of one MATCH clause:
/// `edge` is one of the relationships an earlier hop already bound.
fn reuses_bound_rel(bound: &[EdgeIdentity], edge: &EdgeView) -> bool {
    bound.iter().any(|(t, s, d, o)| {
        *s == edge.src && *d == edge.dst && *o == edge.ordinal && *t == edge.edge_type
    })
}

fn partner_id(edge: &EdgeView, direction: RelationshipDirection, source: NodeId) -> NodeId {
    match direction {
        RelationshipDirection::Right => edge.dst,
        RelationshipDirection::Left => edge.src,
        RelationshipDirection::Both => {
            if edge.src == source {
                edge.dst
            } else {
                edge.src
            }
        }
    }
}

/// Prepare one hop's endpoint checks.
///
/// For an identity-only labelled target, prefer the SST-bound label B+tree and
/// retain only one boolean per distinct endpoint. If that optional accelerator
/// cannot prove completeness, one batched ordinary point lookup preserves the
/// exact dangling-node/label semantics. For value-consuming targets this
/// merely prewarms the point cache, including typeless expansions that
/// previously repeated one cold lookup per relationship.
/// What [`prepare_expand_targets`] resolved for one hop.
pub(crate) enum ExpandTargets {
    /// Identity-only route: membership per distinct endpoint (3.7: hashed
    /// like the hop's other endpoint maps, `exec::id_hash`).
    Membership(crate::exec::id_hash::IdMap<bool>),
    /// Value-consuming route: the hop's endpoint views, materialised ONCE
    /// and consumed directly. Previously this batch was thrown away and
    /// every edge re-read its endpoint through the shared node cache —
    /// which collapsed once a hop's distinct targets outgrew that cache,
    /// because eviction is FIFO and the prewarm evicted its own earliest
    /// entries before the per-edge loop reached them (sixth field report:
    /// instant at degree 3.8k, fatal at 53k — a step function at a capacity
    /// boundary, arriving EARLIER when the CSR cache is enabled because
    /// that shrinks the node cache's share of the budget). The set holds the
    /// endpoints a single hop proved lack the target label, so their edges
    /// are skipped without reading the node.
    Views(
        crate::exec::id_hash::IdMap<namidb_storage::NodeView>,
        std::collections::HashSet<NodeId>,
    ),
    /// 3.7: a single hop whose consumer keeps only some of the endpoint's
    /// properties. Each endpoint's row value, built once from its projected
    /// view by moving the kept values (the view is not kept beside it), is
    /// shared by every row that reaches the endpoint: binding it copies a
    /// pointer. The set is as in `Views`.
    Bound(
        crate::exec::id_hash::IdMap<RuntimeValue>,
        std::collections::HashSet<NodeId>,
    ),
    /// Nothing prepared: each edge resolves its own endpoint, except the
    /// endpoints a single hop already proved lack the target label.
    Cold(std::collections::HashSet<NodeId>),
    /// Identity-only route of a variable-length hop: per distinct endpoint,
    /// whether it EXISTS (may be traversed through) and whether it is a
    /// RESULT (carries every target label). Nothing is hydrated.
    Traversal(HashMap<NodeId, (bool, bool)>),
}

/// [`prepare_expand_targets`] for an identity-only target of a
/// variable-length hop: prove existence and the target labels from the
/// label sidecars, falling back to one batched hydration when they decline.
async fn traversal_targets(
    snapshot: &Snapshot<'_>,
    target_labels: &[String],
    unique_targets: &[NodeId],
) -> Result<ExpandTargets, ExecError> {
    let hydrate_all = |views: Vec<Option<namidb_storage::NodeView>>| {
        ExpandTargets::Traversal(
            unique_targets
                .iter()
                .copied()
                .zip(views)
                .map(|(id, view)| {
                    let exists = view.is_some();
                    let is_result = view.is_some_and(|view| {
                        target_labels
                            .iter()
                            .all(|label| view.labels.contains(label))
                    });
                    (id, (exists, is_result))
                })
                .collect(),
        )
    };
    let members: Option<Vec<bool>> = if target_labels.is_empty() {
        None
    } else {
        match snapshot
            .try_batch_nodes_have_labels(target_labels, unique_targets)
            .await?
        {
            Some(members) => Some(members),
            None => {
                crate::exec::graph_routes::record_expand_hydration(unique_targets.len());
                let views = snapshot.batch_lookup_nodes("", unique_targets).await?;
                return Ok(hydrate_all(views));
            }
        }
    };
    if members
        .as_ref()
        .is_some_and(|members| members.len() != unique_targets.len())
    {
        return Err(ExecError::Runtime(
            "batched endpoint membership returned a misaligned result".into(),
        ));
    }
    // A member is a live node; only the others need an existence proof.
    let unproved: Vec<NodeId> = match &members {
        Some(members) => unique_targets
            .iter()
            .copied()
            .zip(members.iter())
            .filter(|(_, member)| !**member)
            .map(|(id, _)| id)
            .collect(),
        None => unique_targets.to_vec(),
    };
    let present: Vec<bool> = match snapshot.try_batch_nodes_exist(&unproved).await? {
        Some(present) if present.len() == unproved.len() => present,
        Some(_) => {
            return Err(ExecError::Runtime(
                "batched endpoint existence returned a misaligned result".into(),
            ))
        }
        None => {
            crate::exec::graph_routes::record_expand_hydration(unproved.len());
            snapshot
                .batch_lookup_nodes("", &unproved)
                .await?
                .into_iter()
                .map(|view| view.is_some())
                .collect()
        }
    };
    let mut state: HashMap<NodeId, (bool, bool)> = HashMap::with_capacity(unique_targets.len());
    for (id, exists) in unproved.into_iter().zip(present) {
        state.insert(id, (exists, exists && target_labels.is_empty()));
    }
    if let Some(members) = members {
        for (id, member) in unique_targets.iter().copied().zip(members) {
            if member {
                state.insert(id, (true, true));
            }
        }
    }
    crate::exec::graph_routes::record_multihop_stub_level();
    Ok(ExpandTargets::Traversal(state))
}

/// Upper bound on endpoint views held for one hop. Beyond it the batch is
/// skipped entirely rather than materialised and thrown away: a set that
/// large cannot be retained by any cache either, so the per-edge path is
/// the honest route and the churn is pure loss.
fn expand_target_view_budget() -> usize {
    std::env::var("NAMIDB_EXPAND_TARGET_VIEW_BUDGET")
        .ok()
        .and_then(|raw| raw.parse::<usize>().ok())
        .unwrap_or(250_000)
}

/// Environment switch for [`ExpandTargets::Bound`]; `0` / `off` / `false`
/// keeps the projected endpoint views and builds each row's value from its
/// view, as before.
pub(crate) const SHARED_ENDPOINT_VALUES_ENV: &str = "NAMIDB_SHARED_ENDPOINT_VALUES";

static SHARED_ENDPOINT_VALUES_OVERRIDE: std::sync::atomic::AtomicU8 =
    std::sync::atomic::AtomicU8::new(0);

/// Force [`ExpandTargets::Bound`] on or off for the process (`None` = the
/// environment). For differential tests.
pub fn set_shared_endpoint_values_for_tests(enabled: Option<bool>) {
    SHARED_ENDPOINT_VALUES_OVERRIDE.store(
        match enabled {
            None => 0,
            Some(true) => 1,
            Some(false) => 2,
        },
        std::sync::atomic::Ordering::Relaxed,
    );
}

static SHARED_ENDPOINT_VALUE_BATCHES: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

/// Endpoint batches answered as shared row values
/// ([`ExpandTargets::Bound`]) since process start.
pub fn shared_endpoint_value_batches() -> u64 {
    SHARED_ENDPOINT_VALUE_BATCHES.load(std::sync::atomic::Ordering::Relaxed)
}

fn shared_endpoint_values_enabled() -> bool {
    match SHARED_ENDPOINT_VALUES_OVERRIDE.load(std::sync::atomic::Ordering::Relaxed) {
        1 => return true,
        2 => return false,
        _ => {}
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !namidb_storage::background::env_flag_off(SHARED_ENDPOINT_VALUES_ENV))
}

#[allow(clippy::too_many_arguments)]
pub(crate) async fn prepare_expand_targets(
    snapshot: &Snapshot<'_>,
    target_labels: &[String],
    unique_targets: &[NodeId],
    skip_target_materialize: bool,
    views_usable: bool,
    multi_hop: bool,
    endpoint_projection: Option<&BTreeSet<String>>,
) -> Result<ExpandTargets, ExecError> {
    prepare_expand_targets_filtered(
        snapshot,
        target_labels,
        unique_targets,
        skip_target_materialize,
        views_usable,
        multi_hop,
        endpoint_projection,
        None,
    )
    .await
}

/// [`prepare_expand_targets`] whose projected route also evaluates
/// `prefilter` on the decoded property pages (see
/// `exec::endpoint_prefilter`): an endpoint it refuses is rejected like one
/// that lacks the target labels. Only for a hop whose consumer applies the
/// same predicates to what passes.
#[allow(clippy::too_many_arguments)]
pub(crate) async fn prepare_expand_targets_filtered(
    snapshot: &Snapshot<'_>,
    target_labels: &[String],
    unique_targets: &[NodeId],
    skip_target_materialize: bool,
    views_usable: bool,
    multi_hop: bool,
    endpoint_projection: Option<&BTreeSet<String>>,
    prefilter: Option<&dyn namidb_storage::read::ProjectedNodeFilter>,
) -> Result<ExpandTargets, ExecError> {
    if unique_targets.is_empty() {
        return Ok(if skip_target_materialize {
            ExpandTargets::Membership(crate::exec::id_hash::id_map(0))
        } else {
            ExpandTargets::Cold(Default::default())
        });
    }
    if skip_target_materialize && multi_hop {
        return traversal_targets(snapshot, target_labels, unique_targets).await;
    }
    if skip_target_materialize {
        // No labels to prove: prove EXISTENCE instead. A dangling edge must
        // not become a phantom row, and while Cypher can no longer create one
        // (a bare DELETE of a connected node is refused), older data and the
        // embedded `tombstone_node` API can still hold them.
        if target_labels.is_empty() {
            if let Some(present) = snapshot.try_batch_nodes_exist(unique_targets).await? {
                if present.len() != unique_targets.len() {
                    return Err(ExecError::Runtime(
                        "batched endpoint existence returned a misaligned result".into(),
                    ));
                }
                return Ok(ExpandTargets::Membership(
                    unique_targets.iter().copied().zip(present).collect(),
                ));
            }
            // Fail-closed: hydrate and let the per-edge loop decide.
            crate::exec::graph_routes::record_expand_hydration(unique_targets.len());
            let views = snapshot.batch_lookup_nodes("", unique_targets).await?;
            return Ok(ExpandTargets::Membership(
                unique_targets
                    .iter()
                    .copied()
                    .zip(views.into_iter().map(|view| view.is_some()))
                    .collect(),
            ));
        }
        let matches = match snapshot
            .try_batch_nodes_have_labels(target_labels, unique_targets)
            .await?
        {
            Some(matches) => matches,
            None => {
                let label = target_labels.first().map_or("", String::as_str);
                crate::exec::graph_routes::record_expand_hydration(unique_targets.len());
                snapshot
                    .batch_lookup_nodes(label, unique_targets)
                    .await?
                    .into_iter()
                    .map(|view| {
                        view.is_some_and(|view| {
                            target_labels
                                .iter()
                                .all(|label| view.labels.contains(label))
                        })
                    })
                    .collect()
            }
        };
        if matches.len() != unique_targets.len() {
            return Err(ExecError::Runtime(
                "batched endpoint membership returned a misaligned result".into(),
            ));
        }
        return Ok(ExpandTargets::Membership(
            unique_targets.iter().copied().zip(matches).collect(),
        ));
    }

    // 3.7: a single hop whose consumer keeps only some of the endpoint's
    // properties reads just those (`Snapshot::try_batch_lookup_nodes_projected`):
    // the views it returns carry every label, so they decide the target
    // labels here, and an endpoint they do not return is absent. Neither the
    // node caches nor the label sidecar are consulted; nothing is decoded
    // beyond the kept properties. `NAMIDB_PROJECTED_NODE_READS=0` restores
    // the path below.
    // 3.7: the same for the levels of a variable-length expansion without a
    // path binding (`execute_expand_level_window`): every existing endpoint
    // is returned, whatever its labels (they decide results, not
    // traversal), and no filter is pushed (the walk goes through nodes a
    // filter on the results would refuse).
    let prefilter = prefilter.filter(|_| !multi_hop);
    if let Some(keep) = endpoint_projection {
        if (!multi_hop || crate::exec::endpoint_prefilter::projected_var_length_enabled())
            && views_usable
            && unique_targets.len() <= expand_target_view_budget()
            && namidb_storage::read::projected_node_reads_enabled()
        {
            // `None`: the route would read whole records; the path below
            // does that better (label proof first, cached views).
            if let Some(fetched) = snapshot
                .try_batch_lookup_nodes_projected_filtered(unique_targets, keep, prefilter)
                .await?
            {
                crate::exec::graph_routes::record_expand_hydration(unique_targets.len());
                let mut rejected = std::collections::HashSet::new();
                // One shared row value per endpoint is for a single hop: the
                // levels of a variable-length expansion walk through every
                // endpoint, whatever its labels, and take views.
                if shared_endpoint_values_enabled() && !multi_hop {
                    let mut values = crate::exec::id_hash::id_map(unique_targets.len());
                    for (id, view) in unique_targets.iter().copied().zip(fetched) {
                        match view {
                            Some(view) if target_labels.iter().all(|l| view.labels.contains(l)) => {
                                values.insert(id, projected_node(view, Some(keep)));
                            }
                            _ => {
                                rejected.insert(id);
                            }
                        }
                    }
                    SHARED_ENDPOINT_VALUE_BATCHES
                        .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    return Ok(ExpandTargets::Bound(values, rejected));
                }
                let mut views = crate::exec::id_hash::id_map(unique_targets.len());
                for (id, view) in unique_targets.iter().copied().zip(fetched) {
                    match view {
                        Some(view)
                            if multi_hop
                                || target_labels.iter().all(|l| view.labels.contains(l)) =>
                        {
                            views.insert(id, view);
                        }
                        _ => {
                            rejected.insert(id);
                        }
                    }
                }
                return Ok(ExpandTargets::Views(views, rejected));
            }
        }
    }

    // `batch_lookup_nodes` sweeps by id across every node descriptor, but it
    // FILTERS its output by the label it is given (read.rs: `.filter(|v|
    // label.is_empty() || v.labels.contains(label))`) — an empty label is the
    // only way to ask for "whatever is there".
    //
    // That distinction is the whole cost of a multi-hop traversal. Every hop
    // shares the pattern's FINAL target label, so asking for it at an
    // INTERMEDIATE hop drops every endpoint: the batch comes back all-None,
    // the Views map is empty, and each traversed edge falls through to
    // `scan_node_for_id` — `lookup_node_by_id`, the one node read with no
    // cache tier, which re-decodes a whole Parquet row group per call. It
    // never warms up, and it costs more the fatter the neighbouring rows are.
    //
    // A multi-hop expansion therefore asks for no label at all. Nothing is
    // lost: the consumer re-proves the label per edge against the view it
    // gets, which is also what decides result-vs-traversal at `max > 1`.
    // ALWAYS ask for no label, single hop or not. The consumer re-proves the
    // label per edge against the view it receives, so the batch's own filter
    // adds nothing — and it costs a great deal: a neighbour of a different
    // label is dropped from the batch, and an absent id then falls through to
    // `scan_node_for_id`, one uncached point read PER EDGE. On a 40k-degree
    // hub whose neighbours are half `:VERDE` and half `:ROJO`,
    // `-[:N]->(t:VERDE) RETURN count(t)` spent longer than the 120s deadline
    // paying that toll for every `:ROJO` neighbour. With no label the batch
    // returns every endpoint, a miss means genuinely absent, and the fallback
    // becomes the rare path it was written to be.
    let label = "";
    // A single hop's target label decides the edge, so prove it on the
    // compact label sidecar first and hydrate only the members: a hub whose
    // neighbours mostly carry other labels no longer decodes every one of
    // them. Multi-hop traverses THROUGH non-members and needs them all.
    let mut rejected = std::collections::HashSet::new();
    let members: Vec<NodeId>;
    let uncached: Vec<NodeId>;
    let mut candidates = unique_targets;
    // Endpoints whose views the node caches already hold are decided by the
    // labels of those views: they are exactly what the batched lookup below
    // would return, so neither the label sidecar nor the lookup is asked
    // about them again. On a warm expansion this is most of the endpoints.
    let mut known: crate::exec::id_hash::IdMap<namidb_storage::NodeView> =
        crate::exec::id_hash::id_map(0);
    if !multi_hop && !target_labels.is_empty() && views_usable {
        let mut rest = Vec::new();
        for (id, cached) in unique_targets
            .iter()
            .copied()
            .zip(snapshot.cached_node_views(unique_targets))
        {
            match cached {
                Some(Some(view)) => {
                    if target_labels
                        .iter()
                        .all(|label| view.labels.contains(label))
                    {
                        known.insert(id, view);
                    } else {
                        rejected.insert(id);
                    }
                }
                Some(None) => {
                    rejected.insert(id);
                }
                None => rest.push(id),
            }
        }
        if !known.is_empty() || !rejected.is_empty() {
            uncached = rest;
            candidates = &uncached;
        }
    }
    if !multi_hop && !target_labels.is_empty() && !candidates.is_empty() {
        let probed = candidates;
        if let Some(matches) = snapshot
            .try_batch_nodes_have_labels(target_labels, probed)
            .await?
        {
            if matches.len() != probed.len() {
                return Err(ExecError::Runtime(
                    "batched endpoint membership returned a misaligned result".into(),
                ));
            }
            let mut kept = Vec::new();
            for (id, is_member) in probed.iter().copied().zip(matches) {
                if is_member {
                    kept.push(id);
                } else {
                    rejected.insert(id);
                }
            }
            members = kept;
            candidates = &members;
        }
    }
    // The endpoints decided from cached views are counted as hydrated, as
    // they were when the batched lookup below served them from the cache.
    crate::exec::graph_routes::record_expand_hydration(candidates.len() + known.len());
    if !views_usable || candidates.len() + known.len() > expand_target_view_budget() {
        let _ = snapshot.batch_lookup_nodes(label, candidates).await?;
        return Ok(ExpandTargets::Cold(rejected));
    }
    let fetched = snapshot.batch_lookup_nodes(label, candidates).await?;
    let mut views = known;
    views.extend(
        candidates
            .iter()
            .copied()
            .zip(fetched)
            .filter_map(|(id, view)| view.map(|view| (id, view))),
    );
    Ok(ExpandTargets::Views(views, rejected))
}

/// Decide whether an Expand target may be represented by an id-only stub.
///
/// The decision never trusts `EdgeTypeDef` endpoint declarations. It is
/// enabled for an unconsumed (or identity-only) single-hop target, labelled
/// or not, and [`prepare_expand_targets`] still proves every candidate —
/// against the label-membership sidecar when there is a label, against the
/// existence sidecar when there is not, and against the authoritative point
/// reader whenever either declines.
pub(crate) fn should_skip_target_materialize(
    routing: &PlanRouting,
    target_alias: &str,
    path_binding: Option<&str>,
    length: Option<crate::parser::RelationshipLength>,
    back_reference: bool,
) -> bool {
    !back_reference
        && path_binding.is_none()
        // An UNLABELLED target may take the stub too: `prepare_expand_targets`
        // proves existence through `try_batch_nodes_exist` instead of through
        // label membership, and falls back to hydration when it cannot.
        // Without this, `MATCH (a)-[:R]->() RETURN count(*)` paid a full row
        // decode per endpoint purely to establish that the endpoint is there —
        // 2.2s against 0.55s for the labelled spelling at degree 160k.
        && (!routing.referenced_aliases.contains(target_alias)
            || routing.identity_only_aliases.contains(target_alias))
        && !routing.row_label_aliases.contains(target_alias)
        // 3.6: a variable-length target takes the stub too; its hops prove
        // existence (to traverse) and the target labels (to emit) by id
        // (`ExpandTargets::Traversal`). NAMIDB_EXPAND_MULTIHOP_STUB=0 keeps
        // the 3.5.4 single-hop-only rule.
        && (length.as_ref().is_none_or(|length| length.max == 1)
            || crate::exec::graph_routes::enabled(
                crate::exec::graph_routes::Switch::MultiHopStub,
            ))
}

/// Aliases whose every reference reads only the node's identity.
///
/// The id-only stub binds EMPTY properties and only the labels its own
/// Expand asked for, so an alias may take it either by being unreferenced or
/// by being referenced ONLY in positions that read nothing else. This is a
/// WHITELIST, deliberately shallow: a form must be added to it on purpose and
/// can never inherit the fast path by omission, and an identity-only form
/// NESTED inside a larger expression counts as a full-value reference.
/// Over-collecting into `full` is the safe direction — it costs a hydration,
/// where under-collecting returns nulls for real values.
///
/// The admitted forms, and why each reads only the id:
/// * `count(x)` — counts non-null occurrences; a stub is non-null exactly
///   where the node is.
/// * `count(DISTINCT x)` — dedups on `fingerprint_value`, whose node arm is
///   `N{id};` (walker.rs, `fingerprint_into`): id alone, no properties, no
///   labels.
/// * `count(id(x))` — `id()` reads the id, which the stub carries correctly.
/// * a projected `id(x)` / `elementId(x)` item (`RETURN id(x)`), for the same
///   reason. A bare `RETURN x` returns the whole node and stays a full
///   reference.
fn collect_identity_only_aliases(
    plan: &LogicalPlan,
    all_refs: &BTreeSet<String>,
) -> BTreeSet<String> {
    // `full` is the ordinary reference walk with identity-only counts
    // suppressed; `identity` is just those counts. An alias qualifies only if
    // it appears in the second and never in the first.
    let mut full: BTreeSet<String> = BTreeSet::new();
    // 3.6 fd: a bare `DELETE x` reads only x's identity, so a deleted Expand
    // target binds as a stub instead of hydrating every property first.
    let delete_identity = crate::exec::delete_batch::enabled();
    collect_plan_references(plan, &mut full, !delete_identity, true, false);
    let mut identity: BTreeSet<String> = BTreeSet::new();
    collect_identity_count_args(plan, &mut identity);
    if delete_identity {
        crate::exec::delete_batch::collect_bare_delete_targets(plan, &mut identity);
    }
    // Referenced, seen at least once in an identity-only position, and never
    // anywhere else.
    identity
        .into_iter()
        .filter(|a| all_refs.contains(a) && !full.contains(a))
        .collect()
}

/// The bare alias an identity-only aggregate argument reads, if it is one.
fn identity_only_count_arg(expr: &Expression) -> Option<String> {
    use crate::parser::ExpressionKind;
    match &expr.kind {
        ExpressionKind::Variable(ident) => Some(ident.name.to_string()),
        _ => identity_call_arg(expr),
    }
}

/// The alias `id(<variable>)` / `elementId(<variable>)` reads, and nothing
/// else: any other function, or any argument that is not a bare variable, is
/// a full-value reference.
fn identity_call_arg(expr: &Expression) -> Option<String> {
    use crate::parser::ExpressionKind;
    let ExpressionKind::FunctionCall {
        name,
        args,
        distinct,
    } = &expr.kind
    else {
        return None;
    };
    // Unqualified calls only: a namespaced call is a different function and
    // must not inherit the fast path.
    let is_id = name.segments.len() == 1
        && (name.segments[0].name.eq_ignore_ascii_case("id")
            || name.segments[0].name.eq_ignore_ascii_case("elementid"))
        && args.len() == 1
        && !*distinct;
    if !is_id {
        return None;
    }
    match &args[0].kind {
        ExpressionKind::Variable(ident) => Some(ident.name.to_string()),
        _ => None,
    }
}

/// The aliases read by identity-only aggregate arguments and projections.
fn collect_identity_count_args(plan: &LogicalPlan, out: &mut BTreeSet<String>) {
    use crate::plan::logical::AggregateExpr;
    match plan {
        LogicalPlan::Aggregate { aggregations, .. } => {
            for (_alias, agg) in aggregations {
                if let AggregateExpr::Count { arg: Some(e), .. } = agg {
                    if let Some(alias) = identity_only_count_arg(e) {
                        out.insert(alias);
                    }
                }
            }
        }
        LogicalPlan::Project { items, .. } => {
            out.extend(
                items
                    .iter()
                    .filter_map(|item| identity_call_arg(&item.expression)),
            );
        }
        _ => {}
    }
    for child in plan.children() {
        collect_identity_count_args(child, out);
    }
}

/// Collect every alias whose labels a later Expand reads off the bound row:
/// the source of a `*0..n` Expand, and the target of a labelled
/// back-reference Expand (`MATCH (m)-->(p) MATCH (c)-->(p:Person)`).
fn collect_row_label_aliases(plan: &LogicalPlan, out: &mut BTreeSet<String>) {
    if let LogicalPlan::Expand {
        source,
        length,
        target_alias,
        target_labels,
        back_reference,
        ..
    } = plan
    {
        if length.as_ref().is_some_and(|l| l.min == 0) {
            out.insert(source.clone());
        }
        if *back_reference && !target_labels.is_empty() {
            out.insert(target_alias.clone());
        }
    }
    for child in plan.children() {
        collect_row_label_aliases(child, out);
    }
}

/// Resolve a node when the logical operator carries no label constraint.
///
/// Nodes are physically id-primary and the stored row carries its complete
/// label set, so this is one point read. The previous implementation
/// trial-probed `lookup_node(label, id)` for every observed label, repeating
/// the same SST lookup O(label_count) times (including labels only retained in
/// the historical dictionary) on typeless expands and NodeById lookups.
pub(crate) async fn scan_node_for_id(
    snapshot: &Snapshot<'_>,
    id: NodeId,
) -> Result<Option<namidb_storage::NodeView>, ExecError> {
    snapshot
        .lookup_node_by_id(id)
        .await
        .map_err(ExecError::from)
}

// ───────────────────────── Project ───────────────────────────────────

pub(crate) fn project_rows(
    rows: &[Row],
    items: &[ProjectionItem],
    discard_input_bindings: bool,
    params: &Params,
) -> Result<Vec<Row>, ExecError> {
    let mut out = Vec::with_capacity(rows.len());
    let mut meter = crate::exec::memory::GrowthMeter::new();
    let mut guard = crate::exec::limits::DeadlineProbe::new();
    for row in rows {
        guard.tick()?;
        let mut new_row = if discard_input_bindings {
            Row::new()
        } else {
            row.clone()
        };
        for item in items {
            let v = evaluate(&item.expression, row, params)?;
            new_row.set(item.alias.clone(), v);
        }
        out.push(new_row);
        if out.len() % METER_STRIDE == 0 {
            meter.observe(&out)?;
        }
    }
    meter.observe(&out)?;
    Ok(out)
}

/// How [`project_rows_owned`] produces one projection item.
#[derive(Clone, Copy)]
enum ProjectMove<'p> {
    /// Evaluate against the input row (borrowing).
    Evaluate,
    /// `RETURN x`: move the binding out of the consumed row.
    Binding(&'p str),
    /// `RETURN a.k`: move the property out of the consumed node / map.
    Property(&'p str, &'p str),
}

/// Plan the moves of a discarding projection: an item that is a bare
/// variable, or a property of one, may take its value out of the input row
/// when no other item reads that variable. `None` when an item reads through
/// a form whose reads are not visible (then every item is evaluated).
fn plan_project_moves(items: &[ProjectionItem]) -> Option<Vec<ProjectMove<'_>>> {
    let mut reads: std::collections::HashMap<&str, usize> = std::collections::HashMap::new();
    for item in items {
        let mut names = Vec::new();
        if !crate::exec::expr::collect_free_names(&item.expression, &mut names) {
            return None;
        }
        for name in names {
            *reads.entry(name).or_default() += 1;
        }
    }
    let read_once = |name: &str| reads.get(name).copied() == Some(1);
    Some(
        items
            .iter()
            .map(|item| match &item.expression.kind {
                ExpressionKind::Variable(var) if read_once(&var.name) => {
                    ProjectMove::Binding(var.name.as_str())
                }
                ExpressionKind::Property(access) => match &access.target.kind {
                    ExpressionKind::Variable(var) if read_once(&var.name) => {
                        ProjectMove::Property(var.name.as_str(), access.key.name.as_str())
                    }
                    _ => ProjectMove::Evaluate,
                },
                _ => ProjectMove::Evaluate,
            })
            .collect(),
    )
}

/// [`project_rows`] that consumes its input (3.6): each input row is freed
/// as soon as it is projected, so the operator peaks at about
/// `max(input, output)` instead of `input + output`, and a discarding
/// projection (`WITH a.text AS t`) moves bare bindings and properties of
/// bindings no other item reads out of the row instead of copying them. The
/// rows are identical to [`project_rows`]'s; which error surfaces first can
/// differ when several items fail.
pub(crate) fn project_rows_owned(
    rows: Vec<Row>,
    items: &[ProjectionItem],
    discard_input_bindings: bool,
    params: &Params,
) -> Result<Vec<Row>, ExecError> {
    project_rows_owned_tallied(rows, items, discard_input_bindings, params).map(|(rows, _)| rows)
}

/// [`project_rows_owned`] with its meter's tally of the rows, for the
/// operator boundary (3.7).
fn project_rows_owned_tallied(
    rows: Vec<Row>,
    items: &[ProjectionItem],
    discard_input_bindings: bool,
    params: &Params,
) -> Result<(Vec<Row>, Option<crate::exec::memory::RowsTally>), ExecError> {
    namidb_storage::row_route::record_row(namidb_storage::row_route::RowRoute::OwnedProjection);
    let moves = if discard_input_bindings {
        plan_project_moves(items)
    } else {
        None
    };
    let mut out = Vec::with_capacity(rows.len());
    let mut meter = crate::exec::memory::GrowthMeter::new();
    let mut guard = crate::exec::limits::DeadlineProbe::new();
    // Input bytes freed and not yet credited: they offset the output's
    // growth, since the inputs' charge is still on the budget. Credited
    // before each check (3.6 gate 3, FIELD2-6): a few wide rows (a carried
    // `collect()` list) never reached a stride, and the final check counted
    // each list twice.
    let mut freed = 0usize;
    let mut values: Vec<Option<RuntimeValue>> = Vec::with_capacity(items.len());
    // 3.7: the input rows of each stride are estimated together before it
    // starts (one walk, each node they share sized once); the credit at
    // every check is the same sum as estimating them one by one.
    let batch_credit = meter.active() && crate::exec::memory::meter_carry_enabled();
    let mut rows = rows.into_iter();
    let mut index = 0usize;
    loop {
        if batch_credit && index.is_multiple_of(METER_STRIDE) {
            let ahead = rows.as_slice();
            freed = freed.saturating_add(crate::exec::memory::estimate_rows_heap(
                &ahead[..ahead.len().min(METER_STRIDE)],
            ));
        }
        let Some(row) = rows.next() else {
            break;
        };
        index += 1;
        guard.tick()?;
        if meter.active() && !batch_credit {
            freed = freed.saturating_add(crate::exec::memory::estimate_row_bytes(&row));
        }
        out.push(project_row_owned(
            row,
            items,
            discard_input_bindings,
            moves.as_deref(),
            params,
            &mut values,
        )?);
        if out.len() % METER_STRIDE == 0 {
            meter.observe_crediting(&out, &mut freed)?;
        }
    }
    meter.observe_crediting(&out, &mut freed)?;
    let tally = meter.tally(&out);
    Ok((out, tally))
}

/// One row of a streamed pipeline's per-row projection (3.7): the row is
/// projected in place, with no copy of it, no one-row vector and no meter.
/// The row is that of [`project_rows`] over a one-row slice (every item is
/// evaluated against the input row, in order, before any is bound), and
/// under a budget a row whose estimate reaches
/// [`METER_FLUSH_BYTES`](crate::exec::memory::METER_FLUSH_BYTES) is checked
/// exactly as that one-row meter checked it. `NAMIDB_METER_CARRY=0` runs
/// [`project_rows`] per row, as before.
pub(crate) fn project_row_streamed(
    row: Row,
    items: &[ProjectionItem],
    discard_input_bindings: bool,
    params: &Params,
) -> Result<Row, ExecError> {
    if !crate::exec::memory::meter_carry_enabled() {
        return Ok(project_rows(
            std::slice::from_ref(&row),
            items,
            discard_input_bindings,
            params,
        )?
        .pop()
        .expect("a projection keeps one row per row"));
    }
    let mut values = Vec::with_capacity(items.len());
    let row = project_row_owned(
        row,
        items,
        discard_input_bindings,
        None,
        params,
        &mut values,
    )?;
    if crate::exec::memory::memory_scoped() {
        // The one-row meter: the row's heap plus its one-slot buffer.
        let bytes = crate::exec::memory::estimate_row_bytes(&row)
            .saturating_add(crate::exec::memory::alloc_bytes(std::mem::size_of::<Row>()));
        if bytes >= crate::exec::memory::METER_FLUSH_BYTES {
            crate::exec::memory::check_transient(bytes)?;
        }
    }
    Ok(row)
}

/// One row of [`project_rows_owned`]: `moves` from [`plan_project_moves`]
/// (discarding projections only), `values` a reusable scratch buffer.
fn project_row_owned(
    mut row: Row,
    items: &[ProjectionItem],
    discard_input_bindings: bool,
    moves: Option<&[ProjectMove<'_>]>,
    params: &Params,
    values: &mut Vec<Option<RuntimeValue>>,
) -> Result<Row, ExecError> {
    values.clear();
    match moves {
        Some(moves) => {
            for (item, how) in items.iter().zip(moves) {
                values.push(match how {
                    ProjectMove::Evaluate => Some(evaluate(&item.expression, &row, params)?),
                    _ => None,
                });
            }
            for ((item, how), slot) in items.iter().zip(moves).zip(values.iter_mut()) {
                let taken = match how {
                    ProjectMove::Evaluate => continue,
                    ProjectMove::Binding(name) => row.bindings.remove(*name),
                    ProjectMove::Property(name, key) => row
                        .bindings
                        .remove(*name)
                        .map(|target| crate::exec::expr::property_take(target, key)),
                };
                *slot = Some(match taken {
                    Some(value) => value,
                    // Unbound: evaluate for the exact error.
                    None => evaluate(&item.expression, &row, params)?,
                });
            }
        }
        None => {
            for item in items {
                values.push(Some(evaluate(&item.expression, &row, params)?));
            }
        }
    }
    let mut new_row = if discard_input_bindings {
        Row::new()
    } else {
        row
    };
    for (item, value) in items.iter().zip(values.drain(..)) {
        new_row.set(
            item.alias.clone(),
            value.expect("every projection item produced a value"),
        );
    }
    Ok(new_row)
}

// ───────────────────────── Sort / Distinct ───────────────────────────

/// Serve `TopN(NodeScan)` for one ascending String property from its equality
/// sidecar, returning exactly the rows of the `skip..skip + limit` window
/// (SKIP already applied). Returns `None` for every shape/storage state where
/// the ordinary executor must retain control.
///
/// Only the window is materialised (3.6): when the scan's projection reads
/// nothing but the sort key, the rows are built from the confirmed postings
/// with no hydration at all; otherwise only the `limit` window ids are
/// hydrated, trimmed to the projection, and checked against their postings
/// (a disagreement discards the indexed answer for the exact scan). 3.5.4
/// hydrated every one of the `skip + limit` ids in full and skipped after
/// (`NAMIDB_ORDERED_PREFIX=legacy` restores that).
async fn try_indexed_ordered_node_prefix(
    input: &LogicalPlan,
    keys: &[OrderKey],
    snapshot: &Snapshot<'_>,
    params: &Params,
    skip: u64,
    limit: u64,
    routing: &PlanRouting,
) -> Result<Option<Vec<Row>>, ExecError> {
    use namidb_storage::row_route::{record_ordered, OrderedPrefixRoute};
    use namidb_storage::OrderedPrefixMode;
    if keys.len() != 1 || !matches!(keys[0].direction, crate::parser::OrderDirection::Asc) {
        return Ok(None);
    }
    // Keyset pagination: range bounds on the sort key, pushed into the scan
    // (literals) or left in a filter right above it (parameters).
    let (scan, filter) = match input {
        LogicalPlan::Filter { input, predicate } => (input.as_ref(), Some(predicate)),
        other => (other, None),
    };
    let LogicalPlan::NodeScan {
        label: Some(label),
        alias,
        predicates,
        projection,
    } = scan
    else {
        return Ok(None);
    };
    let ExpressionKind::Property(access) = &keys[0].expression.kind else {
        return Ok(None);
    };
    let ExpressionKind::Variable(target) = &access.target.kind else {
        return Ok(None);
    };
    if target.name != *alias {
        return Ok(None);
    }
    let property = access.key.name.as_str();
    let range = if predicates.is_empty() && filter.is_none() {
        None
    } else {
        if !super::pipeline::keyset_enabled() {
            return Ok(None);
        }
        let mut range = namidb_storage::OrderedKeyRange::default();
        for predicate in predicates {
            if !keyset_scan_bound(predicate, property, &mut range) {
                return Ok(None);
            }
        }
        if let Some(predicate) = filter {
            if !keyset_filter_bounds(predicate, alias, property, params, &mut range)? {
                return Ok(None);
            }
        }
        Some(range)
    };
    let bound = row_window_bound(skip, limit);
    let mode = OrderedPrefixMode::from_env();
    let entries = match &range {
        None => {
            snapshot
                .ordered_node_entries_by_string_property(label, property, bound, mode)
                .await?
        }
        Some(range) => {
            snapshot
                .ordered_node_entries_by_string_property_in_range(
                    label, property, range, bound, mode,
                )
                .await?
        }
    };
    let Some(entries) = entries else {
        return Ok(None);
    };
    if range.is_some() {
        record_ordered(OrderedPrefixRoute::KeysetPage, 1);
    }
    if mode == OrderedPrefixMode::Legacy {
        // 3.5.4: hydrate the whole prefix, let the caller skip.
        let ids: Vec<NodeId> = entries.into_iter().map(|(_, id)| id).collect();
        let views = snapshot.batch_lookup_nodes(label, &ids).await?;
        if views.iter().any(Option::is_none) {
            return Ok(None);
        }
        let rows: Vec<Row> = views
            .into_iter()
            .flatten()
            .map(|view| {
                Row::new().with(
                    alias.clone(),
                    RuntimeValue::Node(Arc::new(NodeValue::from(view))),
                )
            })
            .collect();
        return Ok(Some(
            rows.into_iter()
                .skip(row_count_as_usize(skip))
                .take(row_count_as_usize(limit))
                .collect(),
        ));
    }
    let start = row_count_as_usize(skip).min(entries.len());
    let window = &entries[start..];
    // Projection pushdown sets `Some(P)` only when the alias is read solely
    // as `alias.key` for keys in P, so a P inside {sort key} is answered by
    // the postings themselves. The label set is then just the scanned label,
    // which only a row-label read (`*0..` source, labelled back-reference)
    // could observe — those aliases stay hydrated.
    let key_only = projection
        .as_ref()
        .is_some_and(|cols| cols.iter().all(|col| col == property))
        && !routing.row_label_aliases.contains(alias.as_str());
    if key_only {
        let keep_key = projection
            .as_ref()
            .is_some_and(|cols| cols.iter().any(|col| col == property));
        let rows: Vec<Row> = window
            .iter()
            .map(|(value, id)| {
                let mut properties = std::collections::BTreeMap::new();
                if keep_key {
                    properties.insert(property.to_string(), RuntimeValue::String(value.clone()));
                }
                Row::new().with(
                    alias.clone(),
                    RuntimeValue::Node(Arc::new(NodeValue {
                        id: *id,
                        labels: BTreeSet::from([label.clone()]).into(),
                        properties,
                    })),
                )
            })
            .collect();
        record_ordered(OrderedPrefixRoute::KeyOnlyRows, rows.len());
        return Ok(Some(rows));
    }
    let ids: Vec<NodeId> = window.iter().map(|(_, id)| *id).collect();
    let views = snapshot.batch_lookup_nodes(label, &ids).await?;
    let mut rows = Vec::with_capacity(views.len());
    for ((value, _), view) in window.iter().zip(views) {
        let Some(view) = view else {
            record_ordered(OrderedPrefixRoute::BackstopMismatch, 1);
            return Ok(None);
        };
        // Integrity backstop: the posting proved this row; the hydrated
        // version must still carry the posting's value.
        if !matches!(view.properties.get(property), Some(CoreValue::Str(current)) if current == value)
        {
            record_ordered(OrderedPrefixRoute::BackstopMismatch, 1);
            return Ok(None);
        }
        let mut node = NodeValue::from(view);
        if let Some(cols) = projection {
            node.properties
                .retain(|key, _| cols.iter().any(|col| col == key));
        }
        rows.push(Row::new().with(alias.clone(), RuntimeValue::Node(Arc::new(node))));
    }
    record_ordered(OrderedPrefixRoute::WindowRows, rows.len());
    Ok(Some(rows))
}

/// Tighten `range` with a String bound `op value` (`op` as written with the
/// property on the left).
fn tighten_keyset_range(
    range: &mut namidb_storage::OrderedKeyRange,
    op: crate::parser::BinaryOp,
    value: String,
) -> bool {
    use crate::parser::BinaryOp;
    let (lower, inclusive) = match op {
        BinaryOp::Gt => (true, false),
        BinaryOp::Ge => (true, true),
        BinaryOp::Lt => (false, false),
        BinaryOp::Le => (false, true),
        _ => return false,
    };
    let slot = if lower {
        &mut range.lower
    } else {
        &mut range.upper
    };
    let tighter = match slot.as_ref() {
        None => true,
        Some((current, current_inclusive)) => {
            let ord = value.cmp(current);
            let ord = if lower { ord } else { ord.reverse() };
            ord == Ordering::Greater || (ord == Ordering::Equal && *current_inclusive && !inclusive)
        }
    };
    if tighter {
        *slot = Some((value, inclusive));
    }
    true
}

/// A scan predicate the keyset route can serve: a String range bound on the
/// sort key.
fn keyset_scan_bound(
    predicate: &namidb_storage::sst::predicates::ScanPredicate,
    property: &str,
    range: &mut namidb_storage::OrderedKeyRange,
) -> bool {
    use crate::parser::BinaryOp;
    use namidb_storage::sst::predicates::ScanPredicate;
    use namidb_storage::sst::stats::StatScalar;
    let (op, column, value) = match predicate {
        ScanPredicate::Gt { column, value } => (BinaryOp::Gt, column, value),
        ScanPredicate::GtEq { column, value } => (BinaryOp::Ge, column, value),
        ScanPredicate::Lt { column, value } => (BinaryOp::Lt, column, value),
        ScanPredicate::LtEq { column, value } => (BinaryOp::Le, column, value),
        _ => return false,
    };
    let (StatScalar::Utf8(value) | StatScalar::LargeUtf8(value)) = value else {
        return false;
    };
    column == property && tighten_keyset_range(range, op, value.clone())
}

/// A residual filter the keyset route can serve: a conjunction of
/// `alias.property <op> <literal or parameter>` comparisons whose values are
/// Strings. `Ok(false)` for anything else (including a NULL or non-String
/// bound, which the exact path answers).
fn keyset_filter_bounds(
    predicate: &Expression,
    alias: &str,
    property: &str,
    params: &Params,
    range: &mut namidb_storage::OrderedKeyRange,
) -> Result<bool, ExecError> {
    use crate::parser::BinaryOp;
    let ExpressionKind::Binary { op, left, right } = &predicate.kind else {
        return Ok(false);
    };
    if *op == BinaryOp::And {
        return Ok(keyset_filter_bounds(left, alias, property, params, range)?
            && keyset_filter_bounds(right, alias, property, params, range)?);
    }
    let is_key = |expr: &Expression| {
        matches!(&expr.kind, ExpressionKind::Property(access)
            if access.key.name == property
                && matches!(&access.target.kind, ExpressionKind::Variable(v) if v.name == alias))
    };
    let is_constant = |expr: &Expression| {
        matches!(
            expr.kind,
            ExpressionKind::Literal(_) | ExpressionKind::Parameter(_)
        )
    };
    let (left, right) = (left.as_ref(), right.as_ref());
    let (op, constant) = if is_key(left) && is_constant(right) {
        (*op, right)
    } else if is_key(right) && is_constant(left) {
        let flipped = match op {
            BinaryOp::Gt => BinaryOp::Lt,
            BinaryOp::Ge => BinaryOp::Le,
            BinaryOp::Lt => BinaryOp::Gt,
            BinaryOp::Le => BinaryOp::Ge,
            _ => return Ok(false),
        };
        (flipped, left)
    } else {
        return Ok(false);
    };
    let RuntimeValue::String(value) = evaluate(constant, &Row::new(), params)? else {
        return Ok(false);
    };
    Ok(tighten_keyset_range(range, op, value))
}

pub(crate) fn sort_rows(
    rows: &mut Vec<Row>,
    keys: &[OrderKey],
    params: &Params,
) -> Result<(), ExecError> {
    // Pre-compute key values for each row to avoid re-evaluating during
    // comparisons.
    let mut keyed: Vec<(Vec<RuntimeValue>, Row)> = Vec::with_capacity(rows.len());
    // The sort keys and the keyed buffer are new allocations on top of the
    // rows (#203).
    let mut meter = crate::exec::memory::GrowthMeter::new();
    meter.add(
        keyed
            .capacity()
            .saturating_mul(std::mem::size_of::<(Vec<RuntimeValue>, Row)>()),
    )?;
    let mut guard = crate::exec::limits::DeadlineProbe::new();
    for row in rows.drain(..) {
        guard.tick()?;
        let mut row_keys = Vec::with_capacity(keys.len());
        for k in keys {
            row_keys.push(evaluate(&k.expression, &row, params)?);
        }
        if meter.active() {
            meter.add(crate::exec::memory::estimate_values_bytes(&row_keys))?;
        }
        keyed.push((row_keys, row));
    }
    // A guarded sort merges runs into a second buffer of the same shape.
    if crate::exec::limits::sort_merges_runs(keyed.len()) {
        meter.add(
            keyed
                .len()
                .saturating_mul(std::mem::size_of::<(Vec<RuntimeValue>, Row)>()),
        )?;
    }
    crate::exec::limits::sort_by_interruptible(&mut keyed, |(av, _), (bv, _)| {
        compare_keys(av, bv, keys)
    })?;
    *rows = keyed.into_iter().map(|(_, r)| r).collect();
    Ok(())
}

fn compare_keys(a: &[RuntimeValue], b: &[RuntimeValue], keys: &[OrderKey]) -> Ordering {
    for (i, k) in keys.iter().enumerate() {
        let desc = matches!(k.direction, crate::parser::OrderDirection::Desc);
        let o = order_for_sort(&a[i], &b[i], desc);
        if o != Ordering::Equal {
            return o;
        }
    }
    Ordering::Equal
}

/// Heap element for the bounded top-k path of `TopN`. Orders by the same
/// per-key direction `compare_keys` uses (`descs[i]` is true when ORDER BY key
/// `i` is `DESC`), then breaks ties by `pos` — the element's position in the
/// input — so a max-heap that keeps the `k` smallest reproduces the stable
/// full-sort's first `k` exactly, ties and all. The heap's `peek` is the worst
/// kept candidate, evicted when a better one arrives.
struct TopNItem {
    vals: Vec<RuntimeValue>,
    leaf: crate::exec::FactorIdx,
    pos: usize,
    descs: std::sync::Arc<[bool]>,
}

impl Ord for TopNItem {
    fn cmp(&self, other: &Self) -> Ordering {
        for (i, &desc) in self.descs.iter().enumerate() {
            let o = order_for_sort(&self.vals[i], &other.vals[i], desc);
            if o != Ordering::Equal {
                return o;
            }
        }
        // Stable tiebreak: earlier input position sorts first.
        self.pos.cmp(&other.pos)
    }
}
impl PartialOrd for TopNItem {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl PartialEq for TopNItem {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}
impl Eq for TopNItem {}

/// Flat-path bounded top-k heap element: like [`TopNItem`] but carries the full
/// [`Row`] instead of a factor leaf. Same key-then-position ordering.
struct FlatTopNItem {
    vals: Vec<RuntimeValue>,
    pos: usize,
    row: Row,
    descs: std::sync::Arc<[bool]>,
}
impl Ord for FlatTopNItem {
    fn cmp(&self, other: &Self) -> Ordering {
        for (i, &desc) in self.descs.iter().enumerate() {
            let o = order_for_sort(&self.vals[i], &other.vals[i], desc);
            if o != Ordering::Equal {
                return o;
            }
        }
        self.pos.cmp(&other.pos)
    }
}
impl PartialOrd for FlatTopNItem {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl PartialEq for FlatTopNItem {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}
impl Eq for FlatTopNItem {}

/// Return the `bound` best rows for `keys`, already ordered, using an
/// `O(n log bound)` bounded max-heap instead of a full `O(n log n)` sort — the
/// standard `ORDER BY … LIMIT k` optimization (e.g. a KNN fallback over a 1M-row
/// label materialised only `k` rows' worth of keyed state, not 1M). Ties break
/// by input position, reproducing the stable full sort's first `bound` rows.
pub(crate) fn bounded_topk(
    rows: Vec<Row>,
    keys: &[OrderKey],
    params: &Params,
    bound: usize,
) -> Result<Vec<Row>, ExecError> {
    use std::collections::BinaryHeap;
    if bound == 0 {
        return Ok(Vec::new());
    }
    let descs: std::sync::Arc<[bool]> = keys
        .iter()
        .map(|k| matches!(k.direction, crate::parser::OrderDirection::Desc))
        .collect();
    let mut heap: BinaryHeap<FlatTopNItem> =
        BinaryHeap::with_capacity(query_initial_capacity(bound, rows.len()));
    let mut guard = crate::exec::limits::DeadlineProbe::new();
    for (pos, row) in rows.into_iter().enumerate() {
        guard.tick()?;
        let mut vals = Vec::with_capacity(keys.len());
        for k in keys {
            vals.push(evaluate(&k.expression, &row, params)?);
        }
        let item = FlatTopNItem {
            vals,
            pos,
            row,
            descs: descs.clone(),
        };
        // Max-heap: the root is the worst kept row. Avoid the old transient
        // `bound + 1` element (and its overflow-prone eager reservation).
        if heap.len() < bound {
            heap.push(item);
        } else if &item < heap.peek().expect("positive bound keeps a heap item") {
            heap.pop();
            heap.push(item);
        }
    }
    let mut items = heap.into_vec();
    items.sort();
    Ok(items.into_iter().map(|it| it.row).collect())
}

pub(crate) fn cross_product(left: Vec<Row>, right: Vec<Row>) -> Result<Vec<Row>, ExecError> {
    if left.is_empty() || right.is_empty() {
        return Ok(Vec::new());
    }
    // Every output row clones one left and one right row, so the product
    // costs about |R| copies of the left side plus |L| copies of the right.
    // Check that before allocating it (#203).
    if crate::exec::memory::memory_scoped() {
        let left_bytes = crate::exec::memory::estimate_row_vec_bytes(&left);
        let right_bytes = crate::exec::memory::estimate_row_vec_bytes(&right);
        crate::exec::memory::check_transient(
            left_bytes
                .saturating_mul(right.len())
                .saturating_add(right_bytes.saturating_mul(left.len())),
        )?;
    }
    // `|L| x |R|` can exceed what the process can ever allocate (two
    // 100k-row sides make 10^10 rows): reserving it up front aborted the
    // whole process instead of failing the query. Reserve a bounded start,
    // grow fallibly, and account the rows as they are produced, so the
    // product stops at the query's memory budget or row cap, or with an
    // error when an allocation is refused.
    let total = left
        .len()
        .checked_mul(right.len())
        .ok_or_else(|| cross_product_too_large(left.len(), right.len(), usize::MAX))?;
    let mut out: Vec<Row> = Vec::new();
    out.try_reserve_exact(total.min(METER_STRIDE))
        .map_err(|_| cross_product_too_large(left.len(), right.len(), total))?;
    let mut meter = crate::exec::memory::GrowthMeter::new();
    // The product is pure CPU with no storage read underneath, so without
    // an in-loop probe `MATCH (a:N), (b:N)` ran to completion past the
    // query timeout and an admin cancel.
    let mut guard = crate::exec::limits::DeadlineProbe::new();
    for l in &left {
        for r in &right {
            guard.tick()?;
            if out.len().is_multiple_of(METER_STRIDE) {
                crate::exec::limits::check_row_cap(out.len())?;
                meter.observe(&out)?;
            }
            if out.len() == out.capacity() {
                let grow = out.len().min(total - out.len()).max(1);
                out.try_reserve(grow)
                    .map_err(|_| cross_product_too_large(left.len(), right.len(), total))?;
            }
            let mut merged = l.clone();
            for (k, v) in &r.bindings {
                merged.set(k.clone(), v.clone());
            }
            out.push(merged);
        }
    }
    Ok(out)
}

/// The error for a cross product whose row buffer could not be allocated:
/// the query's memory limit when one is in scope, otherwise a plain error
/// naming the product's size.
fn cross_product_too_large(left: usize, right: usize, total: usize) -> ExecError {
    if crate::exec::memory::memory_scoped() {
        let needed = total.saturating_mul(std::mem::size_of::<Row>());
        if let Err(error) = crate::exec::memory::check_transient(needed) {
            return error;
        }
        return crate::exec::memory::scoped_memory_error();
    }
    ExecError::Runtime(format!(
        "cross product of {left} x {right} rows is too large to allocate; \
         add a join predicate, LIMIT or aggregation"
    ))
}

pub(crate) fn dedup_rows(rows: Vec<Row>) -> Result<Vec<Row>, ExecError> {
    // ORDER-PRESERVING first-occurrence dedup. The previous
    // sort-by-fingerprint + dedup silently re-ordered its input, which
    // broke the `RETURN DISTINCT x ORDER BY x` lowering (TopN under
    // Project{distinct}): `[10, 2, 1, 20]` came back as `[10, 1, 20, 2]`
    // because "I10;" < "I2;" lexicographically. Deduping on a fingerprint
    // set keeps the incoming (deterministic) order and the same equality
    // relation.
    let mut seen: std::collections::HashSet<String> =
        std::collections::HashSet::with_capacity(rows.len());
    // The fingerprint set is transient state the size of the input (#203).
    let mut meter = crate::exec::memory::GrowthMeter::new();
    meter.add(
        seen.capacity()
            .saturating_mul(std::mem::size_of::<String>() + 8),
    )?;
    let mut out = Vec::with_capacity(rows.len().min(MAX_EAGER_QUERY_CAPACITY));
    let mut guard = crate::exec::limits::DeadlineProbe::new();
    for row in rows {
        guard.tick()?;
        let fingerprint = row_fingerprint(&row);
        meter.add(fingerprint.capacity().saturating_add(32))?;
        if seen.insert(fingerprint) {
            out.push(row);
        }
    }
    Ok(out)
}

fn row_fingerprint(row: &Row) -> String {
    let mut out = String::new();
    for (k, v) in &row.bindings {
        out.push_str(k);
        out.push('=');
        out.push_str(&fingerprint_value(v));
        out.push(';');
    }
    out
}

/// Content-faithful equality key for DISTINCT, GROUP BY, and hash-join
/// build/probe keys. Two [`RuntimeValue`]s must map to the same string iff they
/// are equal. Every variable-length payload is length-prefixed so distinct
/// values cannot collide through a shared separator (the old `,`-joined form
/// made `["a,s:b"]` and `["a","b"]` identical), and Float/Vector/Bytes encode
/// full content — the old length-only encoding collapsed every same-dimension
/// vector, every same-length byte string, and floats differing past 10 decimals
/// into one group / one join bucket.
fn fingerprint_value(v: &RuntimeValue) -> String {
    let mut out = String::new();
    fingerprint_into(&mut out, v);
    out
}

fn fingerprint_into(out: &mut String, v: &RuntimeValue) {
    use std::fmt::Write;
    match v {
        RuntimeValue::Null => out.push_str("Z;"),
        RuntimeValue::Bool(b) => {
            out.push('B');
            out.push(if *b { '1' } else { '0' });
        }
        RuntimeValue::Integer(n) => {
            let _ = write!(out, "I{n};");
        }
        RuntimeValue::Float(f) => {
            // Full-precision, exact: bit pattern (with -0.0 canonicalised to
            // +0.0 so the two compare equal, as `==` does). Beats `{:.10}`,
            // which merged values differing past the 10th decimal.
            let bits = if *f == 0.0 { 0u64 } else { f.to_bits() };
            let _ = write!(out, "F{bits:016x};");
        }
        RuntimeValue::String(s) => {
            // Length-prefixed content: self-delimiting, so no separator in the
            // string can be confused with a structural one.
            let _ = write!(out, "S{}:", s.len());
            out.push_str(s);
        }
        RuntimeValue::Bytes(b) => {
            let _ = write!(out, "Y{}:", b.len());
            for byte in b {
                let _ = write!(out, "{byte:02x}");
            }
        }
        RuntimeValue::Vector(vec) => {
            // Full component content (bit-exact), not just the dimension.
            let _ = write!(out, "V{}:", vec.len());
            for x in vec {
                let _ = write!(out, "{:08x}", x.to_bits());
            }
        }
        RuntimeValue::Vector8 { codes, scale } => {
            let _ = write!(out, "W{:08x}:{}:", scale.to_bits(), codes.len());
            for c in codes {
                let _ = write!(out, "{:02x}", *c as u8);
            }
        }
        RuntimeValue::List(items) => {
            let _ = write!(out, "L{}:", items.len());
            for it in items {
                fingerprint_into(out, it);
            }
        }
        RuntimeValue::Map(m) => {
            let _ = write!(out, "M{}:", m.len());
            for (k, val) in m {
                let _ = write!(out, "{}=", k.len());
                out.push_str(k);
                fingerprint_into(out, val);
            }
        }
        // A node's id is its identity; an edge's identity is (type, src, dst)
        // — the storage key for edges — with the type length-prefixed.
        RuntimeValue::Node(n) => {
            let _ = write!(out, "N{};", n.id);
        }
        RuntimeValue::Rel(r) => {
            let _ = write!(
                out,
                "R{}:{}{}>{};",
                r.edge_type.len(),
                r.edge_type,
                r.src,
                r.dst
            );
            // A parallel relationship differs from the first of its pair
            // only by ordinal; the first keeps the 3.5.5 fingerprint.
            if r.ordinal != 0 {
                let _ = write!(out, "#{};", r.ordinal);
            }
        }
        RuntimeValue::Date(d) => {
            let _ = write!(out, "D{d};");
        }
        RuntimeValue::DateTime(d) => {
            let _ = write!(out, "T{d};");
        }
        // 3.6 value kinds. A TIME fingerprints by its UTC instant so values
        // `=` calls equal group together.
        RuntimeValue::Duration(d) => {
            let _ = write!(out, "U{},{},{},{};", d.months, d.days, d.seconds, d.nanos);
        }
        RuntimeValue::Time { nanos, offset } => {
            let utc = nanos - offset.unwrap_or(0) as i64 * 1_000_000_000;
            let _ = write!(out, "H{}{utc};", if offset.is_some() { 'z' } else { 'l' });
        }
        RuntimeValue::Point(p) => {
            let bits = |f: f64| if f == 0.0 { 0u64 } else { f.to_bits() };
            let _ = write!(
                out,
                "G{}:{:016x}:{:016x}:{};",
                p.srid,
                bits(p.x),
                bits(p.y),
                p.z.map_or(String::new(), |z| format!("{:016x}", bits(z)))
            );
        }
        RuntimeValue::Path(items) => {
            let _ = write!(out, "P{}:", items.len());
            for it in items {
                fingerprint_into(out, it);
            }
        }
    }
}

// ───────────────────────── Aggregate ─────────────────────────────────

/// Fast path for a global `count(*)` / `count(n)` directly over an
/// unfiltered node scan, and for the presence counts
/// `MATCH (n:L) WHERE n.p IS NOT NULL RETURN count(n)` and
/// `MATCH (n:L) RETURN count(n.p)`. Storage serves a compacted/disjoint
/// corpus from manifest label counts, and every other case from the writer's
/// exact node-count ledger (seeded once in the background, then kept exact by
/// every commit), falling back to exact LSM reconciliation whenever neither
/// can prove the answer.
async fn try_metadata_node_count(
    input: &LogicalPlan,
    group_by: &[(Expression, String)],
    aggregations: &[(String, AggregateExpr)],
    snapshot: &Snapshot<'_>,
) -> Result<Option<Vec<Row>>, ExecError> {
    if !group_by.is_empty() || aggregations.len() != 1 {
        return Ok(None);
    }
    let LogicalPlan::NodeScan {
        label,
        alias,
        predicates,
        ..
    } = input
    else {
        return Ok(None);
    };
    let (output, AggregateExpr::Count { arg, distinct }) = &aggregations[0] else {
        return Ok(None);
    };
    // `count(n)` / `count(*)` count rows; `count(n.p)` counts rows whose `p`
    // is not null. DISTINCT is a no-op for `n` (one row per node) but not
    // for `n.p` (equal values collapse).
    let counted_property = match arg.as_ref().map(|arg| &arg.kind) {
        None => None,
        Some(ExpressionKind::Variable(id)) if id.name == *alias => None,
        Some(ExpressionKind::Property(property)) if !*distinct => match &property.target.kind {
            ExpressionKind::Variable(id) if id.name == *alias => Some(property.key.name.clone()),
            _ => return Ok(None),
        },
        Some(_) => return Ok(None),
    };
    let filtered_property = match predicates.as_slice() {
        [] => None,
        [namidb_storage::sst::predicates::ScanPredicate::IsNotNull { column }] => {
            Some(column.clone())
        }
        _ => return Ok(None),
    };
    let present = match (counted_property, filtered_property) {
        (None, None) => None,
        (Some(property), None) | (None, Some(property)) => Some(property),
        (Some(counted), Some(filtered)) if counted == filtered => Some(counted),
        (Some(_), Some(_)) => return Ok(None),
    };
    let count = match (label.as_deref(), present) {
        (label, None) => snapshot.count_nodes(label).await?,
        (Some(label), Some(property)) => {
            snapshot.count_nodes_with_property(label, &property).await?
        }
        (None, Some(_)) => return Ok(None),
    };
    let count = i64::try_from(count)
        .map_err(|_| ExecError::Runtime("node count exceeds Cypher INTEGER range".into()))?;
    Ok(Some(vec![
        Row::new().with(output.clone(), RuntimeValue::Integer(count))
    ]))
}

/// Running state of one streamed aggregation (see
/// [`execute_aggregate_streaming`]).
enum StreamAcc {
    Count(i64),
    Sum {
        any: bool,
        is_float: bool,
        int: i64,
        float: f64,
    },
    // 3.6 r: folds with the exact arithmetic and tie rules of
    // `aggregate_over`, so the row-retaining path is not needed for them.
    CountDistinct {
        n: i64,
        seen: BTreeSet<String>,
    },
    /// `sum(DISTINCT ..)` (`seen` set) through `sum_values`' arithmetic.
    SumExact {
        seen: Option<BTreeSet<String>>,
        sum: SumState,
    },
    Avg {
        seen: Option<BTreeSet<String>>,
        sum: SumState,
        n: usize,
    },
    Min(Option<RuntimeValue>),
    Max(Option<RuntimeValue>),
    Collect {
        seen: Option<BTreeSet<String>>,
        items: Vec<RuntimeValue>,
    },
    /// 3.7 `AggregateExpr::FirstBy`: the sort keys and value of the best row
    /// so far; `pure` when the argument cannot fail, so it is evaluated only
    /// for a row that beats the kept one.
    FirstBy {
        best: Option<(Vec<RuntimeValue>, RuntimeValue)>,
        pure: bool,
    },
}

/// Running state of [`sum_values`]: the same arithmetic, in the same order,
/// with the same errors.
#[derive(Default)]
struct SumState {
    is_float: bool,
    int: i64,
    float: f64,
}

impl SumState {
    fn add(&mut self, v: &RuntimeValue) -> Result<(), ExecError> {
        match v {
            RuntimeValue::Integer(n) => {
                if self.is_float {
                    self.float += *n as f64;
                } else {
                    // Silent wrap-around would return a plausible wrong number
                    // at exactly the corpus sizes where sums get large.
                    self.int = self.int.checked_add(*n).ok_or_else(|| {
                        ExecError::Runtime(
                            "integer overflow in sum(); cast an operand with                              toFloat() to aggregate beyond 64-bit range"
                                .into(),
                        )
                    })?;
                }
            }
            RuntimeValue::Float(f) => {
                if !self.is_float {
                    self.float = self.int as f64;
                    self.is_float = true;
                }
                self.float += *f;
            }
            _ => {
                return Err(ExecError::Runtime(format!(
                    "sum/avg requires numeric values, got {}",
                    v.type_name()
                )))
            }
        }
        Ok(())
    }

    fn value(&self) -> RuntimeValue {
        if self.is_float {
            RuntimeValue::Float(self.float)
        } else {
            RuntimeValue::Integer(self.int)
        }
    }
}

/// `true` when `v` was seen before (DISTINCT); records it otherwise and adds
/// the bytes the set grew by to `grown`.
fn seen_before(seen: &mut Option<BTreeSet<String>>, v: &RuntimeValue, grown: &mut usize) -> bool {
    let Some(seen) = seen else {
        return false;
    };
    let fp = fingerprint_value(v);
    let bytes = fp.capacity().saturating_add(64);
    if seen.insert(fp) {
        *grown = grown.saturating_add(bytes);
        false
    } else {
        true
    }
}

impl StreamAcc {
    fn new(agg: &AggregateExpr) -> Self {
        let seen = |distinct: bool| distinct.then(BTreeSet::new);
        match agg {
            AggregateExpr::Sum {
                distinct: false, ..
            } => StreamAcc::Sum {
                any: false,
                is_float: false,
                int: 0,
                float: 0.0,
            },
            AggregateExpr::Sum { distinct: true, .. } => StreamAcc::SumExact {
                seen: seen(true),
                sum: SumState::default(),
            },
            AggregateExpr::Count {
                distinct: true,
                arg: Some(_),
            } => StreamAcc::CountDistinct {
                n: 0,
                seen: BTreeSet::new(),
            },
            AggregateExpr::Avg { distinct, .. } => StreamAcc::Avg {
                seen: seen(*distinct),
                sum: SumState::default(),
                n: 0,
            },
            AggregateExpr::Min { .. } => StreamAcc::Min(None),
            AggregateExpr::Max { .. } => StreamAcc::Max(None),
            AggregateExpr::Collect { distinct, .. } => StreamAcc::Collect {
                seen: seen(*distinct),
                items: Vec::new(),
            },
            AggregateExpr::FirstBy { arg, .. } => StreamAcc::FirstBy {
                best: None,
                pure: crate::optimize::first_by::arg_cannot_fail(arg),
            },
            _ => StreamAcc::Count(0),
        }
    }

    /// Fold one row; returns the bytes of state it added (DISTINCT sets,
    /// collected values, a new min / max).
    fn update(
        &mut self,
        agg: &AggregateExpr,
        row: &Row,
        params: &Params,
    ) -> Result<usize, ExecError> {
        let mut grown = 0usize;
        match (self, agg) {
            (StreamAcc::Count(n), AggregateExpr::Count { arg, .. }) => {
                let counted = match arg {
                    None => true,
                    Some(e) => !evaluate_agg_arg(e, row, params)?.is_null(),
                };
                if counted {
                    *n += 1;
                }
            }
            (
                StreamAcc::Sum {
                    any,
                    is_float,
                    int,
                    float,
                },
                AggregateExpr::Sum { arg, .. },
            ) => {
                // Same arithmetic, in the same order, as `sum_values` over
                // the non-null values.
                match evaluate_agg_arg(arg, row, params)?.as_ref() {
                    RuntimeValue::Null => {}
                    RuntimeValue::Integer(v) => {
                        *any = true;
                        if *is_float {
                            *float += *v as f64;
                        } else {
                            *int = int.checked_add(*v).ok_or_else(|| {
                                ExecError::Runtime(
                                    "integer overflow in sum(); cast an operand with \
                                     toFloat() to aggregate beyond 64-bit range"
                                        .into(),
                                )
                            })?;
                        }
                    }
                    RuntimeValue::Float(v) => {
                        *any = true;
                        if !*is_float {
                            *float = *int as f64;
                            *is_float = true;
                        }
                        *float += *v;
                    }
                    other => {
                        return Err(ExecError::Runtime(format!(
                            "sum/avg requires numeric values, got {}",
                            other.type_name()
                        )))
                    }
                }
            }
            (StreamAcc::CountDistinct { n, seen }, AggregateExpr::Count { arg: Some(e), .. }) => {
                let v = evaluate_agg_arg(e, row, params)?;
                if !v.is_null() {
                    let fp = fingerprint_value(&v);
                    let bytes = fp.capacity().saturating_add(64);
                    if seen.insert(fp) {
                        *n += 1;
                        grown = bytes;
                    }
                }
            }
            (StreamAcc::SumExact { seen, sum }, AggregateExpr::Sum { arg, .. }) => {
                let v = evaluate_agg_arg(arg, row, params)?;
                if !v.is_null() && !seen_before(seen, &v, &mut grown) {
                    sum.add(&v)?;
                }
            }
            (StreamAcc::Avg { seen, sum, n }, AggregateExpr::Avg { arg, .. }) => {
                let v = evaluate_agg_arg(arg, row, params)?;
                if !v.is_null() && !seen_before(seen, &v, &mut grown) {
                    sum.add(&v)?;
                    *n += 1;
                }
            }
            (StreamAcc::Min(best), AggregateExpr::Min { arg }) => {
                let v = evaluate_agg_arg(arg, row, params)?;
                // `Iterator::min_by`: the kept value is replaced only when it
                // compares Greater, so the first of equal minima wins.
                if !v.is_null()
                    && best
                        .as_ref()
                        .is_none_or(|kept| order_for_sort(kept, &v, false) == Ordering::Greater)
                {
                    let v = v.into_owned();
                    grown = crate::exec::memory::estimate_value_bytes(&v);
                    *best = Some(v);
                }
            }
            (StreamAcc::Max(best), AggregateExpr::Max { arg }) => {
                let v = evaluate_agg_arg(arg, row, params)?;
                // `Iterator::max_by`: replaced unless the kept value compares
                // Greater, so the last of equal maxima wins.
                if !v.is_null()
                    && best
                        .as_ref()
                        .is_none_or(|kept| order_for_sort(kept, &v, false) != Ordering::Greater)
                {
                    let v = v.into_owned();
                    grown = crate::exec::memory::estimate_value_bytes(&v);
                    *best = Some(v);
                }
            }
            (StreamAcc::Collect { seen, items }, AggregateExpr::Collect { arg, .. }) => {
                let v = evaluate_agg_arg(arg, row, params)?;
                if !v.is_null() && !seen_before(seen, &v, &mut grown) {
                    let v = v.into_owned();
                    grown = grown.saturating_add(crate::exec::memory::estimate_value_bytes(&v));
                    items.push(v);
                }
            }
            (StreamAcc::FirstBy { best, pure }, AggregateExpr::FirstBy { arg, keys }) => {
                grown = first_by_step(best, *pure, arg, keys, row, params)?;
            }
            _ => {
                return Err(ExecError::Runtime(
                    "streamed aggregate state mismatch".into(),
                ))
            }
        }
        Ok(grown)
    }

    fn finish(self) -> RuntimeValue {
        match self {
            StreamAcc::Count(n) | StreamAcc::CountDistinct { n, .. } => RuntimeValue::Integer(n),
            StreamAcc::Sum { any: false, .. } => RuntimeValue::Integer(0),
            StreamAcc::Sum {
                is_float: true,
                float,
                ..
            } => RuntimeValue::Float(float),
            StreamAcc::Sum { int, .. } => RuntimeValue::Integer(int),
            StreamAcc::SumExact { sum, .. } => sum.value(),
            StreamAcc::Avg { n: 0, .. } => RuntimeValue::Null,
            StreamAcc::Avg { sum, n, .. } => match sum.value() {
                RuntimeValue::Integer(t) => RuntimeValue::Float(t as f64 / n as f64),
                RuntimeValue::Float(f) => RuntimeValue::Float(f / n as f64),
                _ => RuntimeValue::Null,
            },
            StreamAcc::Min(v) | StreamAcc::Max(v) => v.unwrap_or(RuntimeValue::Null),
            StreamAcc::Collect { items, .. } => RuntimeValue::List(items),
            StreamAcc::FirstBy { best, .. } => {
                RuntimeValue::List(best.map(|(_, v)| vec![v]).unwrap_or_default())
            }
        }
    }
}

/// `execute_aggregate` for aggregations that fold one row at a time —
/// non-distinct `count` and `sum`. Each input row is folded into its group's
/// running state and dropped, so the operator holds one entry per GROUP
/// instead of every input row: a whole-graph `count(*)` grouped by a key
/// keeps a few thousand accumulators, not millions of rows. Groups are
/// emitted in the same fingerprint order as the row-retaining path.
fn execute_aggregate_streaming(
    rows: Vec<Row>,
    group_by: &[(Expression, String)],
    aggregations: &[(String, AggregateExpr)],
    params: &Params,
    release_input: bool,
) -> Result<Vec<Row>, ExecError> {
    execute_aggregate_streaming_tallied(rows, group_by, aggregations, params, release_input)
        .map(|(rows, _)| rows)
}

/// [`execute_aggregate_streaming`] with the fold's tally of its rows (3.7).
fn execute_aggregate_streaming_tallied(
    rows: Vec<Row>,
    group_by: &[(Expression, String)],
    aggregations: &[(String, AggregateExpr)],
    params: &Params,
    release_input: bool,
) -> Result<(Vec<Row>, Option<crate::exec::memory::RowsTally>), ExecError> {
    let mut fold = StreamFold::new(group_by, aggregations, params);
    // 3.6 fpl: each folded row is dropped right away; stop charging it, so a
    // `collect()` is not held to input plus output at once. Only where the
    // rows were charged at an operator boundary that this operator settles.
    let release = release_input && fold.meter.active() && aggregate_accounting_enabled();
    let mut consumed = 0usize;
    for row in rows {
        fold.fold(&row)?;
        if release {
            consumed = consumed.saturating_add(crate::exec::memory::estimate_row_bytes(&row));
            if consumed >= crate::exec::memory::METER_FLUSH_BYTES {
                crate::exec::memory::exchange(std::mem::take(&mut consumed), 0)?;
            }
        }
    }
    if release {
        crate::exec::memory::exchange(consumed, 0)?;
        crate::exec::plan_routes::record_aggregate_input_released();
    }
    fold.finish_tallied()
}

/// Whether every aggregation folds one row at a time (non-distinct `count`
/// and `sum`), i.e. [`StreamFold`] can serve the aggregate.
pub(crate) fn aggregations_stream(aggregations: &[(String, AggregateExpr)]) -> bool {
    !aggregations.is_empty()
        && aggregations.iter().all(|(_, a)| {
            matches!(
                a,
                AggregateExpr::Count {
                    distinct: false,
                    ..
                } | AggregateExpr::Sum {
                    distinct: false,
                    ..
                }
            )
        })
}

/// Whether every aggregation has an exact streamed fold (3.6): `count`,
/// `sum`, `avg`, `min`, `max` and `collect`, DISTINCT or not. Only with the
/// row pipeline on; `stdev` and `percentile` keep the row-retaining path.
pub(crate) fn aggregations_fold(aggregations: &[(String, AggregateExpr)]) -> bool {
    crate::exec::pipeline::row_pipeline_enabled()
        && !aggregations.is_empty()
        && aggregations.iter().all(|(_, a)| {
            matches!(
                a,
                AggregateExpr::Count { .. }
                    | AggregateExpr::Sum { .. }
                    | AggregateExpr::Avg { .. }
                    | AggregateExpr::Min { .. }
                    | AggregateExpr::Max { .. }
                    | AggregateExpr::Collect { .. }
                    | AggregateExpr::FirstBy { .. }
            )
        })
}

/// Fold one row into a `FirstBy` state (see `AggregateExpr::FirstBy`): the
/// row replaces the kept one when its keys sort strictly before the kept
/// keys under `compare_keys` (the sort's own comparison, so equal keys keep
/// the earlier row, as the stable sort did) and its argument is not null.
/// The keys are evaluated for every row, as the sort did; a `pure` argument
/// only for a row that beats the kept one, any other for every row, as
/// `collect()` did. Returns the bytes the state grew by.
fn first_by_step(
    best: &mut Option<(Vec<RuntimeValue>, RuntimeValue)>,
    pure: bool,
    arg: &Expression,
    keys: &[OrderKey],
    row: &Row,
    params: &Params,
) -> Result<usize, ExecError> {
    let mut vals = Vec::with_capacity(keys.len());
    for k in keys {
        vals.push(evaluate(&k.expression, row, params)?);
    }
    let better = best
        .as_ref()
        .is_none_or(|(kept, _)| compare_keys(&vals, kept, keys) == Ordering::Less);
    if !better && pure {
        return Ok(0);
    }
    let v = evaluate_agg_arg(arg, row, params)?;
    if !better || v.is_null() {
        return Ok(0);
    }
    let v = v.into_owned();
    let bytes = crate::exec::memory::estimate_value_bytes(&v)
        .saturating_add(crate::exec::memory::estimate_values_bytes(&vals));
    let before = best.as_ref().map_or(0, |(k, v)| {
        crate::exec::memory::estimate_value_bytes(v)
            .saturating_add(crate::exec::memory::estimate_values_bytes(k))
    });
    *best = Some((vals, v));
    Ok(bytes.saturating_sub(before))
}

/// The streamed grouping state of [`execute_aggregate_streaming`]: rows are
/// folded one at a time by reference, so a caller can fold rows it never
/// materialises (the fused UNWIND below).
pub(crate) struct StreamFold<'a> {
    group_by: &'a [(Expression, String)],
    aggregations: &'a [(String, AggregateExpr)],
    params: &'a Params,
    groups: std::collections::BTreeMap<String, (Vec<RuntimeValue>, Vec<StreamAcc>)>,
    pub(crate) meter: crate::exec::memory::GrowthMeter,
    guard: crate::exec::limits::DeadlineProbe,
    /// 3.7: the current row's group fingerprint and key values, reused from
    /// row to row so a row of a known group allocates neither.
    scratch_key: String,
    scratch_vals: Vec<RuntimeValue>,
}

impl<'a> StreamFold<'a> {
    pub(crate) fn new(
        group_by: &'a [(Expression, String)],
        aggregations: &'a [(String, AggregateExpr)],
        params: &'a Params,
    ) -> Self {
        StreamFold {
            group_by,
            aggregations,
            params,
            groups: std::collections::BTreeMap::new(),
            meter: crate::exec::memory::GrowthMeter::new(),
            guard: crate::exec::limits::DeadlineProbe::new(),
            scratch_key: String::new(),
            scratch_vals: Vec::new(),
        }
    }

    /// Groups held so far.
    pub(crate) fn group_count(&self) -> usize {
        self.groups.len()
    }

    pub(crate) fn fold(&mut self, row: &Row) -> Result<(), ExecError> {
        self.guard.tick()?;
        let params = self.params;
        if crate::exec::memory::meter_carry_enabled() {
            // 3.7: the fingerprint is built in a reused buffer and a known
            // group is found by it without allocating; only a new group
            // builds its key, exactly as below.
            self.scratch_key.clear();
            self.scratch_vals.clear();
            for (expr, _) in self.group_by {
                let v = evaluate(expr, row, params)?;
                fingerprint_into(&mut self.scratch_key, &v);
                self.scratch_key.push('|');
                self.scratch_vals.push(v);
            }
            if let Some(group) = self.groups.get_mut(self.scratch_key.as_str()) {
                let mut grown = 0usize;
                for (acc, (_, agg)) in group.1.iter_mut().zip(self.aggregations) {
                    grown = grown.saturating_add(acc.update(agg, row, params)?);
                }
                if grown > 0 {
                    self.meter.add(grown)?;
                }
                return Ok(());
            }
            let mut key_vals = Vec::with_capacity(self.group_by.len());
            let mut fingerprint = String::new();
            for v in self.scratch_vals.drain(..) {
                fingerprint.push_str(&fingerprint_value(&v));
                fingerprint.push('|');
                key_vals.push(v);
            }
            return self.fold_into(fingerprint, key_vals, row);
        }
        let mut key_vals = Vec::with_capacity(self.group_by.len());
        let mut fingerprint = String::new();
        for (expr, _) in self.group_by {
            let v = evaluate(expr, row, params)?;
            fingerprint.push_str(&fingerprint_value(&v));
            fingerprint.push('|');
            key_vals.push(v);
        }
        self.fold_into(fingerprint, key_vals, row)
    }

    /// Fold `row` into the group `fingerprint` (key values `key_vals`),
    /// creating the group when it is new.
    fn fold_into(
        &mut self,
        fingerprint: String,
        key_vals: Vec<RuntimeValue>,
        row: &Row,
    ) -> Result<(), ExecError> {
        let params = self.params;
        let group = match self.groups.entry(fingerprint) {
            std::collections::btree_map::Entry::Occupied(entry) => entry.into_mut(),
            std::collections::btree_map::Entry::Vacant(entry) => {
                if self.meter.active() {
                    self.meter.add(
                        entry
                            .key()
                            .capacity()
                            .saturating_add(crate::exec::memory::estimate_values_bytes(&key_vals))
                            .saturating_add(AGGREGATE_GROUP_OVERHEAD_BYTES),
                    )?;
                }
                let accs = self
                    .aggregations
                    .iter()
                    .map(|(_, a)| StreamAcc::new(a))
                    .collect();
                entry.insert((key_vals, accs))
            }
        };
        let mut grown = 0usize;
        for (acc, (_, agg)) in group.1.iter_mut().zip(self.aggregations) {
            grown = grown.saturating_add(acc.update(agg, row, params)?);
        }
        if grown > 0 {
            self.meter.add(grown)?;
        }
        Ok(())
    }

    pub(crate) fn finish(self) -> Result<Vec<Row>, ExecError> {
        self.finish_tallied().map(|(rows, _)| rows)
    }

    /// [`Self::finish`] with the meter's tally of the groups' rows, for the
    /// operator boundary (3.7).
    pub(crate) fn finish_tallied(
        mut self,
    ) -> Result<(Vec<Row>, Option<crate::exec::memory::RowsTally>), ExecError> {
        if self.groups.is_empty() && self.group_by.is_empty() {
            let mut row = Row::new();
            for (alias, agg) in self.aggregations {
                row.set(alias.clone(), aggregate_over(&[], agg, self.params)?);
            }
            return Ok((vec![row], None));
        }
        let mut out = Vec::with_capacity(self.groups.len());
        for (_, (key_vals, accs)) in std::mem::take(&mut self.groups) {
            self.guard.tick()?;
            let mut row = Row::new();
            for ((_, alias), v) in self.group_by.iter().zip(key_vals) {
                row.set(alias.clone(), v);
            }
            for ((alias, _), acc) in self.aggregations.iter().zip(accs) {
                row.set(alias.clone(), acc.finish());
            }
            out.push(row);
        }
        if aggregate_accounting_enabled() {
            // 3.6 fpl: the groups' state was moved into `out`; count it
            // once, as output, not once as state and again as output.
            let state = self.meter.bytes();
            self.meter.release(state);
        }
        self.meter.observe(&out)?;
        let tally = self.meter.tally(&out);
        Ok((out, tally))
    }
}

// 3.6 r (2c-i): fused UNWIND -> streamed aggregate.
/// `... UNWIND list AS x RETURN <keys>, <aggregates>` (every aggregate with
/// an exact streamed fold, see [`aggregations_fold`]): fold each element
/// straight into the aggregate instead of materialising one row per element.
/// The source row is bound once and the element written into it in place, so
/// a list still read by the aggregate (`size(xs)`, `xs[i]`) is never copied
/// per element. Same errors, row-cap and deadline probes as the two-step
/// path: the cap counts the elements the UNWIND would have produced.
/// `None` when the shape does not fuse.
async fn try_fused_unwind_aggregate(
    input: &LogicalPlan,
    group_by: &[(Expression, String)],
    aggregations: &[(String, AggregateExpr)],
    snapshot: &Snapshot<'_>,
    params: &Params,
    outer: Option<&Row>,
    routing: &PlanRouting,
) -> Result<Option<Vec<Row>>, ExecError> {
    if !aggregations_fold(aggregations) {
        return Ok(None);
    }
    let LogicalPlan::Unwind {
        input: source,
        list,
        alias,
    } = input
    else {
        return Ok(None);
    };
    let rows = execute_inner_with_routing(source, snapshot, params, outer, routing).await?;
    namidb_storage::row_route::record_row(namidb_storage::row_route::RowRoute::FusedAggregate);
    let mut fold = StreamFold::new(group_by, aggregations, params);
    let mut produced = 0usize;
    for mut row in rows {
        crate::exec::limits::check_deadline()?;
        match evaluate(list, &row, params)? {
            RuntimeValue::List(items) => {
                for item in items {
                    if produced.is_multiple_of(namidb_storage::cancel::CHECK_STRIDE) {
                        crate::exec::limits::check_deadline()?;
                        crate::exec::limits::check_row_cap(produced)?;
                    }
                    row.set(alias.clone(), item);
                    fold.fold(&row)?;
                    produced += 1;
                }
            }
            RuntimeValue::Null => {}
            v => {
                return Err(ExecError::Runtime(format!(
                    "UNWIND requires a list; got {}",
                    v.type_name()
                )))
            }
        }
    }
    fold.finish().map(Some)
}

// 3.6 c-plan
/// `MATCH (a)-[:R]->(b) [WHERE ...] RETURN <keys>, <aggregates>` (every
/// aggregate with an exact streamed fold, a single-hop Expand under at most
/// a chain of Filters): fold each expanded row as the Expand produces it
/// instead of materialising every row first. The Expand hydrates its
/// endpoints in waves of `NAMIDB_AGGREGATE_EXPAND_WAVE` edges and drops each
/// wave's views before the next, so a `collect()` over a hub's neighbours
/// holds what it gathers plus one wave, not every expanded row (each a copy
/// of the seed row plus the endpoint) on top of it. Rows are folded in the
/// order the Expand emits them and the Filters run in plan order on each
/// row, so the result is that of the two-step path. The row cap counts the
/// groups the fold holds (3.7; 3.6 counted the rows the Expand produced and
/// refused an aggregate over more rows than the cap although none was held:
/// `NAMIDB_AGGREGATE_HELD_ROW_CAP=0` restores that).
/// `None` when the shape does not fuse (`NAMIDB_AGGREGATE_EXPAND_STREAM=0`,
/// or `NAMIDB_AGGREGATE_ACCOUNTING=0`).
async fn try_fused_expand_aggregate(
    input: &LogicalPlan,
    group_by: &[(Expression, String)],
    aggregations: &[(String, AggregateExpr)],
    snapshot: &Snapshot<'_>,
    params: &Params,
    outer: Option<&Row>,
    routing: &PlanRouting,
) -> Result<Option<(Vec<Row>, Option<crate::exec::memory::RowsTally>)>, ExecError> {
    if !crate::exec::plan_limits::enabled(crate::exec::plan_limits::Switch::ExpandAggregateStream)
        || !aggregate_accounting_enabled()
        || !(aggregations_stream(aggregations) || aggregations_fold(aggregations))
    {
        return Ok(None);
    }
    let mut filters: Vec<&Expression> = Vec::new();
    let mut cursor = input;
    while let LogicalPlan::Filter { input, predicate } = cursor {
        filters.push(predicate);
        cursor = input;
    }
    let LogicalPlan::Expand {
        input: seeds,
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
    } = cursor
    else {
        return Ok(None);
    };
    if length.is_some()
        || *back_reference
        || *shortest != crate::plan::ShortestMode::None
        || path_binding.is_some()
    {
        return Ok(None);
    }
    // 3.7 (`exec::id_pipe`): seeds that are themselves a chain of hops are
    // left to the streamed pipeline, which runs the whole chain in chunks
    // and filters each hop's rows in place instead of materialising them.
    if crate::exec::id_pipe::enabled() && super::stream_pipe::streams_chain(seeds) {
        return Ok(None);
    }
    // Stacked Filters apply bottom-up.
    filters.reverse();
    let rows = execute_inner_with_routing(seeds, snapshot, params, outer, routing).await?;
    crate::exec::plan_limits::record_expand_aggregate_streamed();
    let mut fold = StreamFold::new(group_by, aggregations, params);
    let mut produced = 0usize;
    // The fold's state moved into the charged total as it grows, so the
    // Expand's own meters and the storage reads see it too.
    let mut charged = 0usize;
    // 3.7: the row cap counts what the fold holds (its groups), not the
    // rows streaming through it; the memory budget bounds the rest.
    // `NAMIDB_AGGREGATE_HELD_ROW_CAP=0` counts the streamed rows as 3.6 did.
    let held_cap =
        crate::exec::plan_limits::enabled(crate::exec::plan_limits::Switch::AggregateHeldRowCap);
    // 3.7 (`exec::id_pipe`): the fold only reads each row.
    let mut process = |row: &Row| -> Result<(), ExecError> {
        if produced.is_multiple_of(namidb_storage::cancel::CHECK_STRIDE) {
            crate::exec::limits::check_row_cap(if held_cap {
                fold.group_count()
            } else {
                produced
            })?;
        }
        produced += 1;
        for predicate in &filters {
            if evaluate(predicate, row, params)?.as_bool() != Some(true) {
                return Ok(());
            }
        }
        fold.fold(row)?;
        let grown = fold.meter.bytes();
        if grown >= crate::exec::memory::METER_FLUSH_BYTES {
            crate::exec::memory::exchange(0, grown)?;
            fold.meter.release(grown);
            charged = charged.saturating_add(grown);
        }
        Ok(())
    };
    let projection = routing.target_projection(target_alias, None);
    let skip_materialize = should_skip_target_materialize(routing, target_alias, None, None, false);
    // 3.7: the leading Filters over the endpoint's own properties also run
    // on the decoded property pages (`exec::endpoint_prefilter`).
    let prefilter = if skip_materialize {
        None
    } else {
        crate::exec::endpoint_prefilter::EndpointPrefilter::build(
            &filters,
            target_alias,
            projection,
            params,
        )
    };
    let borrowed = crate::exec::id_pipe::enabled();
    if borrowed {
        crate::exec::id_pipe::record_borrowed_run();
    }
    let streamed = {
        let mut owned;
        let emit = if borrowed {
            let sink: &mut ExpandSinkRef<'_> = &mut process;
            ExpandEmit::Borrowed(sink)
        } else {
            owned = |row: Row| process(&row);
            let sink: &mut ExpandSink<'_> = &mut owned;
            ExpandEmit::Owned(sink)
        };
        execute_expand_projected_into(
            rows,
            source,
            edge_type.as_deref(),
            *direction,
            rel_alias.as_deref(),
            target_alias,
            target_labels,
            None,
            *optional,
            false,
            *shortest,
            None,
            unique_rels,
            snapshot,
            routing.edge_read_mode(rel_alias.as_deref(), None),
            skip_materialize,
            None,
            false,
            projection,
            None,
            Some(emit),
            prefilter
                .as_ref()
                .map(|filter| filter as &dyn namidb_storage::read::ProjectedNodeFilter),
            None,
        )
        .await
    };
    let outcome = streamed.and_then(|leftover| {
        for row in &leftover {
            process(row)?;
        }
        Ok(())
    });
    let read = produced;
    outcome
        .and_then(|()| crate::exec::limits::check_row_cap(if held_cap { 0 } else { read }))
        .map_err(|e| crate::exec::memory::attribute(e, "Aggregate", Some(read)))?;
    // `finish` accounts the groups once, as output (and the operator
    // boundary checks them against the row cap).
    crate::exec::memory::exchange(charged, 0)?;
    fold.finish_tallied().map(Some)
}

/// `NAMIDB_FUSED_SCAN_VISIT=1`: a fused scan aggregate with no pushed
/// predicate streams the label through the charged SST visitor
/// (3.6.0-rc1). Off by default: on a label with a large text property that
/// visitor took 1.2-1.75x the time of the slim label scan the operator path
/// (and 3.5.5) reads, which the fold now consumes too; rows, row cap and
/// deadline are the same either way.
fn fused_scan_visit_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        matches!(
            std::env::var("NAMIDB_FUSED_SCAN_VISIT").as_deref(),
            Ok("1" | "true" | "on")
        )
    })
}

/// One stage of [`try_fused_scan_aggregate`], innermost first.
enum ScanFoldStage<'p> {
    Filter(&'p Expression),
    Project {
        items: &'p [ProjectionItem],
        discard: bool,
        moves: Option<Vec<ProjectMove<'p>>>,
    },
}

// 3.6 r (2c-i): label scan -> WHERE / WITH chain -> streamed aggregate.
/// `MATCH (a:L) [WHERE ..] [WITH <exprs> [WHERE ..]]* RETURN <keys>,
/// <aggregates>` (see [`aggregations_fold`]): each scanned node runs
/// through the filters and the (non-DISTINCT) projections and is folded
/// into the aggregate at once, so
/// neither the scanned rows nor any projected intermediate is materialised.
/// With no pushed predicates the label is streamed from storage
/// (`visit_label_with_projection`); otherwise the slim scan is consumed row
/// by row. Same rows, row cap (the scan's rows are counted) and deadline as
/// the operator-at-a-time path; with several failing rows the first error
/// reported can differ. `None` when the shape does not fuse.
async fn try_fused_scan_aggregate(
    input: &LogicalPlan,
    group_by: &[(Expression, String)],
    aggregations: &[(String, AggregateExpr)],
    snapshot: &Snapshot<'_>,
    params: &Params,
) -> Result<Option<Vec<Row>>, ExecError> {
    if !aggregations_fold(aggregations) {
        return Ok(None);
    }
    let mut stages = Vec::new();
    let mut current = input;
    loop {
        match current {
            LogicalPlan::Filter { input, predicate } => {
                stages.push(ScanFoldStage::Filter(predicate));
                current = input;
            }
            LogicalPlan::Project {
                input,
                items,
                distinct: false,
                discard_input_bindings,
            } => {
                stages.push(ScanFoldStage::Project {
                    items,
                    discard: *discard_input_bindings,
                    moves: if *discard_input_bindings {
                        plan_project_moves(items)
                    } else {
                        None
                    },
                });
                current = input;
            }
            _ => break,
        }
    }
    let LogicalPlan::NodeScan {
        label: Some(label),
        alias,
        predicates,
        projection: Some(columns),
    } = current
    else {
        return Ok(None);
    };
    stages.reverse();
    namidb_storage::row_route::record_row(namidb_storage::row_route::RowRoute::FusedScanAggregate);
    let mut fold = StreamFold::new(group_by, aggregations, params);
    let mut values: Vec<Option<RuntimeValue>> = Vec::new();
    let mut scanned = 0usize;
    let mut push = |view: namidb_storage::NodeView| -> Result<(), ExecError> {
        if scanned.is_multiple_of(namidb_storage::cancel::CHECK_STRIDE) {
            crate::exec::limits::check_deadline()?;
            crate::exec::limits::check_row_cap(scanned)?;
        }
        scanned += 1;
        let mut row = Row::new().with(
            alias.clone(),
            RuntimeValue::Node(Arc::new(NodeValue::from(view))),
        );
        for stage in &stages {
            match stage {
                ScanFoldStage::Filter(predicate) => {
                    if evaluate(predicate, &row, params)?.as_bool() != Some(true) {
                        return Ok(());
                    }
                }
                ScanFoldStage::Project {
                    items,
                    discard,
                    moves,
                } => {
                    row = project_row_owned(
                        row,
                        items,
                        *discard,
                        moves.as_deref(),
                        params,
                        &mut values,
                    )?;
                }
            }
        }
        fold.fold(&row)
    };
    if predicates.is_empty() && fused_scan_visit_enabled() {
        // Charged: the decoded SSTs wait for the fold uncharged otherwise,
        // so a grouping fold could sit at its budget while several SSTs'
        // worth of decoded values sat beside it.
        snapshot
            .visit_label_with_projection_charged::<_, ExecError>(label, columns, &mut push)
            .await?;
    } else {
        // Same scan limit as the plain NodeScan: past the row cap the scan
        // stops at cap + 1 rows and the check below reports the cap.
        let views = scan_node_views(
            snapshot,
            Some(label.as_str()),
            predicates,
            Some(columns.as_slice()),
            row_cap_scan_limit(snapshot, Some(label.as_str())),
        )
        .await?;
        for view in views {
            push(view)?;
        }
    }
    // Ends the closure's borrow of `scanned`.
    #[allow(clippy::drop_non_drop)]
    drop(push);
    crate::exec::limits::check_row_cap(scanned)?;
    fold.finish().map(Some)
}

pub(crate) fn execute_aggregate(
    rows: Vec<Row>,
    group_by: &[(Expression, String)],
    aggregations: &[(String, AggregateExpr)],
    params: &Params,
) -> Result<Vec<Row>, ExecError> {
    use std::collections::BTreeMap;
    if aggregations_stream(aggregations) || aggregations_fold(aggregations) {
        return execute_aggregate_streaming(rows, group_by, aggregations, params, false);
    }

    let mut groups: BTreeMap<String, (Vec<RuntimeValue>, Vec<Row>)> = BTreeMap::new();
    // Grouping state on top of the (moved) input rows: one key, its values
    // and a row-pointer slot per group (#203). The aggregated output, which
    // is where `collect()` lists live, is metered below and charged at the
    // operator boundary.
    let mut meter = crate::exec::memory::GrowthMeter::new();
    // Grouping and per-group folding are pure CPU over materialised rows:
    // probe the deadline / cancel per row (amortised).
    let mut guard = crate::exec::limits::DeadlineProbe::new();
    for row in rows {
        guard.tick()?;
        let mut key_vals = Vec::with_capacity(group_by.len());
        let mut fingerprint = String::new();
        for (expr, _) in group_by {
            let v = evaluate(expr, &row, params)?;
            fingerprint.push_str(&fingerprint_value(&v));
            fingerprint.push('|');
            key_vals.push(v);
        }
        let group = match groups.entry(fingerprint) {
            std::collections::btree_map::Entry::Occupied(entry) => entry.into_mut(),
            std::collections::btree_map::Entry::Vacant(entry) => {
                if meter.active() {
                    meter.add(
                        entry
                            .key()
                            .capacity()
                            .saturating_add(crate::exec::memory::estimate_values_bytes(&key_vals))
                            .saturating_add(AGGREGATE_GROUP_OVERHEAD_BYTES),
                    )?;
                }
                entry.insert((key_vals, Vec::new()))
            }
        };
        group.1.push(row);
    }
    // Empty input + no group keys: emit one row of "empty group" so that
    // `RETURN count(*)` over zero rows yields `0`.
    if groups.is_empty() && group_by.is_empty() {
        let mut row = Row::new();
        for (alias, agg) in aggregations {
            row.set(alias.clone(), aggregate_over(&[], agg, params)?);
        }
        return Ok(vec![row]);
    }

    let mut out = Vec::with_capacity(groups.len());
    for (_, (key_vals, group_rows)) in groups {
        // Each group is folded by `aggregate_over`, whose per-row loops
        // probe on their own; this covers many tiny groups.
        guard.tick()?;
        let mut row = Row::new();
        for ((_, alias), v) in group_by.iter().zip(key_vals) {
            row.set(alias.clone(), v);
        }
        for (alias, agg) in aggregations {
            row.set(alias.clone(), aggregate_over(&group_rows, agg, params)?);
        }
        out.push(row);
        meter.observe(&out)?;
    }
    Ok(out)
}

/// Per-group bookkeeping of [`execute_aggregate`] beyond the key and its
/// values: the B-tree slot, the group's row vector and its first growth.
const AGGREGATE_GROUP_OVERHEAD_BYTES: usize = 160;

fn aggregate_over(
    rows: &[Row],
    agg: &AggregateExpr,
    params: &Params,
) -> Result<RuntimeValue, ExecError> {
    match agg {
        AggregateExpr::Count { arg, distinct } => match arg {
            None => Ok(RuntimeValue::Integer(rows.len() as i64)),
            Some(e) => {
                let mut count: i64 = 0;
                let mut seen = BTreeSet::new();
                let mut guard = crate::exec::limits::DeadlineProbe::new();
                for row in rows {
                    guard.tick()?;
                    let v = evaluate_agg_arg(e, row, params)?;
                    if v.is_null() {
                        continue;
                    }
                    if *distinct {
                        let fp = fingerprint_value(&v);
                        if seen.insert(fp) {
                            count += 1;
                        }
                    } else {
                        count += 1;
                    }
                }
                Ok(RuntimeValue::Integer(count))
            }
        },
        AggregateExpr::Sum { arg, distinct } => {
            let vals = collect_non_null(rows, arg, *distinct, params)?;
            sum_values(&vals)
        }
        AggregateExpr::Avg { arg, distinct } => {
            let vals = collect_non_null(rows, arg, *distinct, params)?;
            if vals.is_empty() {
                return Ok(RuntimeValue::Null);
            }
            let total = sum_values(&vals)?;
            match total {
                RuntimeValue::Integer(n) => Ok(RuntimeValue::Float(n as f64 / vals.len() as f64)),
                RuntimeValue::Float(f) => Ok(RuntimeValue::Float(f / vals.len() as f64)),
                _ => Ok(RuntimeValue::Null),
            }
        }
        AggregateExpr::Min { arg } => {
            let vals = collect_non_null(rows, arg, false, params)?;
            Ok(vals
                .into_iter()
                .min_by(|a, b| order_for_sort(a, b, false))
                .unwrap_or(RuntimeValue::Null))
        }
        AggregateExpr::Max { arg } => {
            let vals = collect_non_null(rows, arg, false, params)?;
            Ok(vals
                .into_iter()
                .max_by(|a, b| order_for_sort(a, b, false))
                .unwrap_or(RuntimeValue::Null))
        }
        AggregateExpr::Collect { arg, distinct } => {
            let vals = collect_non_null(rows, arg, *distinct, params)?;
            Ok(RuntimeValue::List(vals))
        }
        AggregateExpr::FirstBy { arg, keys } => {
            let pure = crate::optimize::first_by::arg_cannot_fail(arg);
            let mut best = None;
            let mut guard = crate::exec::limits::DeadlineProbe::new();
            for row in rows {
                guard.tick()?;
                first_by_step(&mut best, pure, arg, keys, row, params)?;
            }
            Ok(RuntimeValue::List(
                best.map(|(_, v)| vec![v]).unwrap_or_default(),
            ))
        }
        AggregateExpr::Stdev {
            arg,
            distinct,
            population,
        } => {
            let vals = collect_non_null(rows, arg, *distinct, params)?;
            let name = if *population { "stdevp" } else { "stdev" };
            let nums = numeric_values(&vals, name)?;
            match nums.len() {
                0 => Ok(RuntimeValue::Null),
                1 => Ok(RuntimeValue::Float(0.0)),
                n => {
                    let mean = nums.iter().sum::<f64>() / n as f64;
                    let ss: f64 = nums.iter().map(|v| (v - mean) * (v - mean)).sum();
                    let denom = if *population {
                        n as f64
                    } else {
                        (n - 1) as f64
                    };
                    Ok(RuntimeValue::Float((ss / denom).sqrt()))
                }
            }
        }
        AggregateExpr::Percentile {
            arg,
            percentile,
            continuous,
        } => {
            let vals = collect_non_null(rows, arg, false, params)?;
            if vals.is_empty() {
                return Ok(RuntimeValue::Null);
            }
            let p = percentile_fraction(rows, percentile, params)?;
            let name = if *continuous {
                "percentileCont"
            } else {
                "percentileDisc"
            };
            // Both forms require numeric values (Neo4j parity), even though
            // the discrete form returns one of the inputs unchanged.
            let nums = numeric_values(&vals, name)?;
            if *continuous {
                let mut nums = nums;
                crate::exec::limits::sort_by_interruptible(&mut nums, |a, b| {
                    a.partial_cmp(b).unwrap_or(Ordering::Equal)
                })?;
                let rank = p * (nums.len() - 1) as f64;
                let lo = rank.floor() as usize;
                let hi = rank.ceil() as usize;
                let frac = rank - lo as f64;
                Ok(RuntimeValue::Float(nums[lo] + (nums[hi] - nums[lo]) * frac))
            } else {
                let mut sorted = vals;
                crate::exec::limits::sort_by_interruptible(&mut sorted, |a, b| {
                    order_for_sort(a, b, false)
                })?;
                // Nearest-rank: 1-based ceil(p * n), clamped into range so
                // p = 0.0 yields the minimum.
                let n = sorted.len();
                let idx = ((p * n as f64).ceil() as usize).clamp(1, n) - 1;
                Ok(sorted.swap_remove(idx))
            }
        }
    }
}

/// Coerce aggregate inputs to `f64`, erroring on non-numeric values.
fn numeric_values(vals: &[RuntimeValue], fname: &str) -> Result<Vec<f64>, ExecError> {
    vals.iter()
        .map(|v| match v {
            RuntimeValue::Integer(n) => Ok(*n as f64),
            RuntimeValue::Float(f) => Ok(*f),
            other => Err(ExecError::Runtime(format!(
                "{fname}() requires numeric values, got {}",
                other.type_name()
            ))),
        })
        .collect()
}

/// Evaluate and validate the percentile argument (a number in `0.0..=1.0`).
/// Evaluated against the group's first row, so a non-constant expression
/// resolves per group like any other aggregate argument would.
fn percentile_fraction(rows: &[Row], e: &Expression, params: &Params) -> Result<f64, ExecError> {
    let default_row = Row::new();
    let row = rows.first().unwrap_or(&default_row);
    let p = match evaluate(e, row, params)? {
        RuntimeValue::Integer(n) => n as f64,
        RuntimeValue::Float(f) => f,
        other => {
            return Err(ExecError::Runtime(format!(
                "percentile must be a number between 0.0 and 1.0, got {}",
                other.type_name()
            )))
        }
    };
    if p.is_nan() || !(0.0..=1.0).contains(&p) {
        return Err(ExecError::Runtime(format!(
            "percentile must be between 0.0 and 1.0, got {p}"
        )));
    }
    Ok(p)
}

/// Evaluate an aggregate argument, BORROWING the row's binding when the
/// expression is a bare variable. `count(DISTINCT p)` used to deep-clone
/// the whole `NodeValue` — property map, embedding vectors and all — once
/// per input row just to fingerprint 16 bytes of identity (fifth field
/// report follow-up; ~1GB of transient allocation on a 160k-row
/// aggregation over vector-bearing nodes). The fallback preserves
/// `evaluate`'s exact semantics for every other shape.
fn evaluate_agg_arg<'r>(
    arg: &Expression,
    row: &'r Row,
    params: &'r Params,
) -> Result<std::borrow::Cow<'r, RuntimeValue>, ExecError> {
    // Borrows a bound value, a parameter, a stored property or a list
    // element (3.6); computes anything else.
    Ok(crate::exec::expr::evaluate_ref(arg, row, params)?)
}

fn collect_non_null(
    rows: &[Row],
    arg: &Expression,
    distinct: bool,
    params: &Params,
) -> Result<Vec<RuntimeValue>, ExecError> {
    let mut out = Vec::with_capacity(rows.len());
    let mut seen = BTreeSet::new();
    // `collect()` (and every aggregate built on this) clones each kept value
    // into one list: meter it as it grows (#203).
    let mut meter = crate::exec::memory::GrowthMeter::new();
    meter.add(
        out.capacity()
            .saturating_mul(std::mem::size_of::<RuntimeValue>()),
    )?;
    let mut guard = crate::exec::limits::DeadlineProbe::new();
    for row in rows {
        guard.tick()?;
        let v = evaluate_agg_arg(arg, row, params)?;
        if v.is_null() {
            continue;
        }
        if distinct {
            let fp = fingerprint_value(&v);
            if meter.active() {
                meter.add(fp.capacity().saturating_add(64))?;
            }
            if !seen.insert(fp) {
                continue;
            }
        }
        // Only kept values pay the clone; distinct-dropped duplicates never
        // materialise an owned copy.
        let v = v.into_owned();
        if meter.active() {
            meter.add(crate::exec::memory::estimate_value_bytes(&v))?;
        }
        out.push(v);
    }
    Ok(out)
}

fn sum_values(vals: &[RuntimeValue]) -> Result<RuntimeValue, ExecError> {
    let mut sum = SumState::default();
    for v in vals {
        sum.add(v)?;
    }
    if vals.is_empty() {
        // openCypher: `sum` over zero rows is 0, unlike avg/min/max which are
        // NULL. `Avg` handles its own empty case before calling here.
        return Ok(RuntimeValue::Integer(0));
    }
    Ok(sum.value())
}

// ───────────────────────── NodeId conversion ─────────────────────────

/// The id a `NodeById` seek looks up for `value`. It reads a key the way
/// `CREATE (n {_id: ...})` does (a Node value, any UUID spelling), so the
/// `{_id: ...}` sigil finds what it created. A null or a value that names no
/// node matches nothing instead of failing the query. A seek planned from
/// `WHERE id(n) = ...` keeps that comparison on top to stay exact.
fn seek_node_id(value: &RuntimeValue) -> Option<NodeId> {
    match value {
        RuntimeValue::String(s) => uuid::Uuid::parse_str(s).ok().map(NodeId::from_uuid),
        RuntimeValue::Node(n) => Some(n.id),
        _ => None,
    }
}

pub(crate) fn node_id_from_value(v: &RuntimeValue, span: SourceSpan) -> Result<NodeId, ExecError> {
    match v {
        RuntimeValue::String(s) => match uuid::Uuid::parse_str(s) {
            Ok(u) => Ok(NodeId::from_uuid(u)),
            Err(e) => Err(ExecError::Eval(EvalError::new(
                format!("invalid NodeId `{}`: {}", s, e),
                span,
            ))),
        },
        RuntimeValue::Node(n) => Ok(n.id),
        _ => Err(ExecError::Eval(EvalError::new(
            format!(
                "NodeId must be a UUID string or Node, got {}",
                v.type_name()
            ),
            span,
        ))),
    }
}

/// Lookup a node by a unique user property. String values take the storage
/// equality-index path; other values scan and then confirm exact Cypher
/// equality before first-match short-circuiting.
///
/// The confirmation is correctness-critical. Storage scan predicates use
/// strict physical types, while Cypher considers (for example) integer `1`
/// equal to float `1.0`; and types without a `StatScalar` representation
/// cannot be predicate-pruned at all. Returning the first decoded row without
/// checking its property would bind an unrelated node.
pub(crate) async fn lookup_node_by_property_via_scan(
    snapshot: &Snapshot<'_>,
    label: &str,
    property: &str,
    value: &RuntimeValue,
) -> Result<Option<namidb_storage::NodeView>, ExecError> {
    // `prop = NULL` is NULL (not true) under Cypher three-valued logic.
    // This guard is especially important for correlated lookups driven by an
    // UNWIND row: falling through to the generic scan below would otherwise
    // take the label's first node for a NULL key.
    if value.is_null() {
        return Ok(None);
    }

    // String values keep the specialised unique lookup path (including its
    // cross-snapshot complete-index cache).
    if let RuntimeValue::String(s) = value {
        if label.is_empty() {
            return snapshot
                .lookup_nodes_by_property_any_label(property, s)
                .await
                .map(|nodes| nodes.into_iter().next())
                .map_err(ExecError::from);
        }
        return snapshot
            .lookup_node_by_property(label, property, s)
            .await
            .map_err(ExecError::from);
    }

    // Scalar-v1 equality sidecars cover the other scalar types, numerics
    // included: `I64(1)` and `F64(1.0)` are one Cypher value and encode to
    // one canonical key, and storage declines the route wherever it cannot
    // honour that (a sidecar predating numeric harvesting, or the
    // transactional overlay, which keys them apart).
    if let Some(core) = indexable_probe_value(value) {
        if let Some(ids) = snapshot
            .indexed_node_ids_by_property_value(label, property, &core)
            .await
            .map_err(ExecError::from)?
        {
            if label.is_empty() {
                for id in ids {
                    if let Some(view) = snapshot
                        .lookup_node_by_id(id)
                        .await
                        .map_err(ExecError::from)?
                    {
                        if node_property_equals(&view, property, value) {
                            return Ok(Some(view));
                        }
                    }
                }
            } else {
                let views = snapshot
                    .batch_lookup_nodes(label, &ids)
                    .await
                    .map_err(ExecError::from)?;
                return Ok(views.into_iter().flatten().next());
            }
            return Ok(None);
        }
    }

    // Until typed equality sidecars exist, a strict storage predicate is not a
    // safe pre-filter for numeric values: it would exclude an I64 row queried
    // with the Cypher-equal F64 value (and vice versa). Scan the requested
    // scope and apply the query evaluator's equality semantics below.
    let candidates = if label.is_empty() {
        snapshot
            .scan_all_nodes_with_predicates_and_projection(&[], None)
            .await
            .map_err(ExecError::from)?
    } else {
        snapshot.scan_label(label).await.map_err(ExecError::from)?
    };
    Ok(candidates
        .into_iter()
        .find(|view| node_property_equals(view, property, value)))
}

/// Multi-match variant of [`lookup_node_by_property_via_scan`] for a
/// non-unique `indexed` property: returns every node carrying `value`. A
/// String key resolves through the equality posting-list sidecar; other
/// scalar types fall back to a full label scan filtered by exact value
/// (no typed sidecar yet).
pub(crate) async fn lookup_nodes_by_property_via_scan(
    snapshot: &Snapshot<'_>,
    label: &str,
    property: &str,
    value: &RuntimeValue,
) -> Result<Vec<namidb_storage::NodeView>, ExecError> {
    if value.is_null() {
        return Ok(Vec::new());
    }
    if let RuntimeValue::String(s) = value {
        if label.is_empty() {
            return snapshot
                .lookup_nodes_by_property_any_label(property, s)
                .await
                .map_err(ExecError::from);
        }
        return snapshot
            .lookup_nodes_by_property(label, property, s)
            .await
            .map_err(ExecError::from);
    }
    if let Some(core) = indexable_probe_value(value) {
        if let Some(ids) = snapshot
            .indexed_node_ids_by_property_value(label, property, &core)
            .await
            .map_err(ExecError::from)?
        {
            if label.is_empty() {
                let mut out = Vec::with_capacity(ids.len());
                for id in ids {
                    if let Some(view) = snapshot
                        .lookup_node_by_id(id)
                        .await
                        .map_err(ExecError::from)?
                    {
                        out.push(view);
                    }
                }
                return Ok(out);
            }
            return snapshot
                .batch_lookup_nodes(label, &ids)
                .await
                .map(|views| views.into_iter().flatten().collect())
                .map_err(ExecError::from);
        }
    }
    let all = if label.is_empty() {
        snapshot
            .scan_all_nodes_with_predicates_and_projection(&[], None)
            .await
            .map_err(ExecError::from)?
    } else {
        snapshot.scan_label(label).await.map_err(ExecError::from)?
    };
    Ok(all
        .into_iter()
        .filter(|view| node_property_equals(view, property, value))
        .collect())
}

/// Bounded multi-match lookup used by bare `LIMIT` pushdown.
///
/// Indexed non-numeric scalar predicates confirm and hydrate at most `limit`
/// live candidates. Unsupported or legacy cases retain the exact full-scan
/// fallback and truncate only after evaluating Cypher equality.
async fn lookup_nodes_by_property_via_scan_limited(
    snapshot: &Snapshot<'_>,
    label: &str,
    property: &str,
    value: &RuntimeValue,
    limit: usize,
) -> Result<Vec<namidb_storage::NodeView>, ExecError> {
    if limit == 0 || value.is_null() {
        return Ok(Vec::new());
    }
    let core = match value {
        RuntimeValue::String(value) => Some(namidb_core::Value::Str(value.clone())),
        other => indexable_probe_value(other),
    };
    if let Some(core) = core {
        if let Some(ids) = snapshot
            .indexed_node_ids_by_property_value_limited(label, property, &core, limit)
            .await
            .map_err(ExecError::from)?
        {
            if label.is_empty() {
                let mut out = Vec::with_capacity(ids.len());
                for id in ids {
                    if let Some(view) = snapshot
                        .lookup_node_by_id(id)
                        .await
                        .map_err(ExecError::from)?
                    {
                        out.push(view);
                    }
                }
                return Ok(out);
            }
            return snapshot
                .batch_lookup_nodes(label, &ids)
                .await
                .map(|views| views.into_iter().flatten().collect())
                .map_err(ExecError::from);
        }
    }

    let mut rows = lookup_nodes_by_property_via_scan(snapshot, label, property, value).await?;
    rows.truncate(limit);
    Ok(rows)
}

/// Compare one materialised property with a lookup value using the same
/// equality relation as the Cypher expression evaluator.
fn node_property_equals(
    view: &namidb_storage::NodeView,
    property: &str,
    value: &RuntimeValue,
) -> bool {
    view.properties
        .get(property)
        .map(|stored| is_equal(&RuntimeValue::from(stored.clone()), value))
        .unwrap_or(false)
}

/// Convert the scalar types whose physical equality is identical to Cypher's
/// equality into a storage-index probe. Numeric values are excluded because
/// Cypher intentionally compares integers and floats across physical types.
/// Resolve a composite tuple lookup: the declared-index posting route when
/// storage can serve it authoritatively, the exact scan otherwise. Mirrors
/// [`lookup_nodes_by_property_via_scan`]'s contract — results NEVER depend
/// on sidecar coverage, only the route taken does.
pub(crate) async fn lookup_nodes_by_property_tuple_via_scan(
    snapshot: &Snapshot<'_>,
    label: &str,
    properties: &[String],
    values: &[RuntimeValue],
) -> Result<Vec<namidb_storage::NodeView>, ExecError> {
    // `member = NULL` is NULL (never true) under three-valued logic.
    if values.iter().any(RuntimeValue::is_null) {
        return Ok(Vec::new());
    }
    let core: Option<Vec<namidb_core::Value>> =
        values.iter().map(tuple_member_core_value).collect();
    if let Some(core) = core {
        if let Some(ids) = snapshot
            .indexed_node_ids_by_property_tuple(label, properties, &core)
            .await
            .map_err(ExecError::from)?
        {
            if label.is_empty() {
                let mut out = Vec::with_capacity(ids.len());
                for id in ids {
                    if let Some(view) = snapshot
                        .lookup_node_by_id(id)
                        .await
                        .map_err(ExecError::from)?
                    {
                        out.push(view);
                    }
                }
                return Ok(out);
            }
            return snapshot
                .batch_lookup_nodes(label, &ids)
                .await
                .map(|views| views.into_iter().flatten().collect())
                .map_err(ExecError::from);
        }
    }
    // Exact fallback: Cypher equality per member over the scan.
    let all = if label.is_empty() {
        snapshot
            .scan_all_nodes_with_predicates_and_projection(&[], None)
            .await
            .map_err(ExecError::from)?
    } else {
        snapshot.scan_label(label).await.map_err(ExecError::from)?
    };
    Ok(all
        .into_iter()
        .filter(|view| {
            properties
                .iter()
                .zip(values)
                .all(|(property, value)| node_property_equals(view, property, value))
        })
        .collect())
}

/// Scalar runtime value -> storable core value for a tuple member probe.
/// Unlike [`indexable_probe_value`], a String is included: a tuple key is
/// self-delimiting, so a String member cannot alias a tagged one, and the
/// single-property path has a dedicated String entry point already.
fn tuple_member_core_value(value: &RuntimeValue) -> Option<namidb_core::Value> {
    match value {
        RuntimeValue::Bool(value) => Some(namidb_core::Value::Bool(*value)),
        RuntimeValue::Integer(value) => Some(namidb_core::Value::I64(*value)),
        RuntimeValue::Float(value) => Some(namidb_core::Value::F64(*value)),
        RuntimeValue::String(value) => Some(namidb_core::Value::Str(value.clone())),
        RuntimeValue::Bytes(value) => Some(namidb_core::Value::Bytes(value.clone())),
        RuntimeValue::Date(value) => Some(namidb_core::Value::Date(*value)),
        RuntimeValue::DateTime(value) => Some(namidb_core::Value::DateTime(*value)),
        _ => None,
    }
}

/// The non-String probe values storage can answer from an equality posting
/// index. Anything returning `None` here is left to the label scan.
///
/// Numbers belong here: a numeric-declared property files one canonical key
/// per numeric value, so `{amount: 12345}` is served by the same posting
/// lookup a String key gets instead of scanning the label. A sidecar that
/// predates numeric harvesting reports its own incompleteness
/// (`numeric_complete`) and storage falls back to the scan on its own.
pub(crate) fn indexable_probe_value(value: &RuntimeValue) -> Option<namidb_core::Value> {
    match value {
        RuntimeValue::Bool(value) => Some(namidb_core::Value::Bool(*value)),
        RuntimeValue::Integer(value) => Some(namidb_core::Value::I64(*value)),
        // NaN equals nothing in Cypher, and has no canonical key. Leave it to
        // the scan rather than encode it into a posting it cannot match.
        RuntimeValue::Float(value) if !value.is_nan() => Some(namidb_core::Value::F64(*value)),
        RuntimeValue::Date(value) => Some(namidb_core::Value::Date(*value)),
        RuntimeValue::DateTime(value) => Some(namidb_core::Value::DateTime(*value)),
        RuntimeValue::Bytes(value) => Some(namidb_core::Value::Bytes(value.clone())),
        _ => None,
    }
}

// ────────────────────────── Factor path ────────────────────────
//
// `execute_factor_inner` mirrors `execute_inner` but operates on
// `FactorRowSet`. Only the operators whose chained execution benefits
// from factorisation are reimplemented here (Expand and the operators
// that typically sit on its input/output edges in IC02/IC09 plans:
// Empty, NodeScan, NodeById, Filter, Project intermediate). Operators
// not yet ported execute the flat path on a materialised input and wrap
// the result via `FactorRowSet::from_flat`. This keeps initial scope small while
// proving the factor harness end-to-end; later iterations will port the binary
// operators (CrossProduct, HashJoin) and later iterations will port sinks.

pub(crate) fn execute_factor_inner_with_routing<'a>(
    plan: &'a LogicalPlan,
    snapshot: &'a Snapshot<'_>,
    params: &'a Params,
    outer: Option<&'a Row>,
    routing: &'a PlanRouting,
) -> BoxFuture<'a, Result<FactorRowSet, ExecError>> {
    async move {
        // Deadline guard (read query timeout): one check per factor-path
        // operator invocation, mirroring the flat path.
        crate::exec::limits::check_deadline()?;
        // Working-memory guard (#203), the factor twin of the flat
        // boundary: charge the operator's finished set (its whole arena)
        // and release the inputs it was built from.
        let mem_base = crate::exec::memory::frame_base();
        let set = execute_factor_operator(plan, snapshot, params, outer, routing).await?;
        if let Some(base) = mem_base {
            crate::exec::memory::settle_factor(base, &set, factor_output_kind(plan))?;
        }
        Ok(set)
    }
    .boxed()
}

/// How a factorised operator's set relates to its inputs, for the
/// working-memory boundary in [`execute_factor_inner_with_routing`].
/// Operators that extend or filter their input's arena, or rebuild a set
/// from rows moved out of it, replace the input; the ones that build new
/// rows next to their input (projections, UNWIND, aggregation, leaves) add
/// to it.
fn factor_output_kind(plan: &LogicalPlan) -> crate::exec::memory::OutputKind {
    use crate::exec::memory::OutputKind;
    match plan {
        LogicalPlan::Filter { .. } => OutputKind::Moved,
        LogicalPlan::Expand { .. }
        | LogicalPlan::NodeById { .. }
        | LogicalPlan::NodeByPropertyValue { .. }
        | LogicalPlan::CrossProduct { .. }
        | LogicalPlan::HashJoin { .. }
        | LogicalPlan::HashSemiJoin { .. }
        | LogicalPlan::SemiApply { .. }
        | LogicalPlan::TopN { .. }
        | LogicalPlan::Distinct { .. }
        | LogicalPlan::Union { .. } => OutputKind::Replaced,
        // A consuming projection frees each materialised input row.
        LogicalPlan::Project {
            distinct: false, ..
        } if crate::exec::pipeline::row_pipeline_enabled() => OutputKind::Replaced,
        _ => OutputKind::Additive,
    }
}

/// Materialise every leaf of a factorised input for a flat operator,
/// metering the copy as it grows: a set whose leaves share deep chains can
/// be far smaller than its rows (#203). The set is dropped and its charge
/// swapped for the rows', which stay charged until the operator settles.
fn materialize_metered(set: FactorRowSet) -> Result<Vec<Row>, ExecError> {
    if !crate::exec::memory::memory_scoped() {
        if !namidb_storage::cancel::guarded() {
            return Ok(set.materialize_all(None));
        }
        // Materialising a cross product's leaves is the product's row
        // copy: probe the guards while it runs.
        let mut guard = crate::exec::limits::DeadlineProbe::new();
        let mut rows = Vec::with_capacity(set.leaves.len());
        for &leaf in &set.leaves {
            guard.tick()?;
            rows.push(set.arena.materialize(leaf, None));
        }
        return Ok(rows);
    }
    let set_bytes = crate::exec::memory::estimate_factor_set_bytes(&set);
    let rows = materialize_leaves_metered(&set.arena, set.leaves.iter().copied())?;
    drop(set);
    crate::exec::memory::exchange(
        set_bytes,
        crate::exec::memory::estimate_row_vec_bytes(&rows),
    )?;
    Ok(rows)
}

/// Materialise `leaves` of `arena` into rows, checking the copy against the
/// working-memory budget as it grows (#203). The rows are transient here;
/// the caller's boundary charges whatever it keeps.
fn materialize_leaves_metered(
    arena: &FactorArena,
    leaves: impl Iterator<Item = FactorIdx>,
) -> Result<Vec<Row>, ExecError> {
    // Check the row buffer before allocating it at its exact size.
    let capacity = leaves.size_hint().0;
    crate::exec::memory::check_transient(capacity.saturating_mul(std::mem::size_of::<Row>()))?;
    let mut rows = Vec::with_capacity(capacity);
    let mut meter = crate::exec::memory::GrowthMeter::new();
    let mut guard = crate::exec::limits::DeadlineProbe::new();
    for leaf in leaves {
        guard.tick()?;
        rows.push(arena.materialize(leaf, None));
        if rows.len() % METER_STRIDE == 0 {
            meter.observe(&rows)?;
        }
    }
    Ok(rows)
}

/// The operator dispatch behind [`execute_factor_inner_with_routing`], kept
/// apart so an arm that returns early still passes through the boundary.
fn execute_factor_operator<'a>(
    plan: &'a LogicalPlan,
    snapshot: &'a Snapshot<'_>,
    params: &'a Params,
    outer: Option<&'a Row>,
    routing: &'a PlanRouting,
) -> BoxFuture<'a, Result<FactorRowSet, ExecError>> {
    async move {
        match plan {
            // Operators that benefit directly: keep everything factorised.
            LogicalPlan::Empty => Ok(FactorRowSet::singleton_root()),

            // VectorSearch is a leaf that drives its own read; run the flat
            // fallback and wrap it (no factorisation benefit for a top-k scan).
            LogicalPlan::VectorSearch {
                label,
                alias,
                property,
                query,
                k,
                distance,
                score_alias,
                post_filter,
            } => {
                let rows = flat_vector_search(
                    snapshot,
                    label.as_deref(),
                    alias,
                    property,
                    query,
                    k,
                    *distance,
                    score_alias,
                    post_filter.as_ref(),
                    params,
                )
                .await?;
                Ok(FactorRowSet::from_flat(rows))
            }

            // CallProcedure is a source leaf; run the flat helper and wrap it.
            LogicalPlan::CallProcedure {
                namespace,
                name,
                args,
                yield_items,
                limit_hint,
                node_projection,
            } => {
                let hints = ProcedureHints {
                    limit_hint: limit_hint.as_ref(),
                    node_projection,
                };
                let rows = flat_call_procedure(
                    namespace.as_deref(),
                    name,
                    args,
                    yield_items,
                    &hints,
                    snapshot,
                    params,
                )
                .await?;
                Ok(FactorRowSet::from_flat(rows))
            }

            LogicalPlan::NodeScan {
                label,
                alias,
                predicates,
                projection,
            } => {
                // NodeScan produces N independent rows — emit each as a
                // direct child of root. No clone path; one FactorNode per
                // result. Typeless scans use the label-agnostic storage pass so
                // multi-label nodes are emitted once.
                let mut set = FactorRowSet::singleton_root();
                let root = set.arena.root();
                let alias_arc: Arc<str> = Arc::from(alias.as_str());
                let mut leaves: Vec<crate::exec::FactorIdx> = Vec::new();
                let nodes = scan_node_views(
                    snapshot,
                    label.as_deref(),
                    predicates,
                    projection.as_deref(),
                    row_cap_scan_limit(snapshot, label.as_deref()),
                )
                .await?;
                // The factor path only checks the cap on its final rows, so a
                // truncated scan must fail here rather than drop nodes.
                crate::exec::limits::check_row_cap(nodes.len())?;
                for n in nodes {
                    let slot = Slot {
                        name: alias_arc.clone(),
                        value: RuntimeValue::Node(Arc::new(NodeValue::from(n))),
                    };
                    leaves.push(set.arena.push(root, vec![slot]));
                }
                set.leaves = leaves;
                Ok(set)
            }

            LogicalPlan::NodeById {
                input,
                label,
                alias,
                id,
            } => {
                let input_set =
                    execute_factor_inner_with_routing(input, snapshot, params, outer, routing)
                        .await?;
                let alias_arc: Arc<str> = Arc::from(alias.as_str());
                let keep = routing.target_projection(alias, None);
                let mut out_leaves = Vec::new();
                // We need a temporary materialised row per leaf to evaluate
                // `id` (which is an Expression over bindings). Building
                // the row only includes the bindings the Expression
                // references is a future optimisation;
                // materialising the whole chain is correct now. The rows
                // are read from the arena before it is extended, so it is
                // not cloned: a copy would double the input's memory
                // outside the working-memory budget (#203).
                let mut next_arena = input_set.arena;
                let mut keyed = Vec::with_capacity(input_set.leaves.len());
                for leaf in input_set.leaves {
                    let row = next_arena.materialize(leaf, None);
                    if let Some(node_id) = seek_node_id(&evaluate(id, &row, params)?) {
                        keyed.push((leaf, node_id));
                    }
                }
                let ids: Vec<NodeId> = keyed.iter().map(|(_, node_id)| *node_id).collect();
                let found = snapshot
                    .batch_lookup_nodes(label.as_deref().unwrap_or(""), &ids)
                    .await?;
                for ((leaf, _), view) in keyed.into_iter().zip(found) {
                    if let Some(view) = view {
                        let slot = Slot {
                            name: alias_arc.clone(),
                            value: projected_node(view, keep),
                        };
                        out_leaves.push(next_arena.push(leaf, vec![slot]));
                    }
                }
                Ok(FactorRowSet {
                    arena: next_arena,
                    leaves: out_leaves,
                })
            }

            // Composite tuple lookup: not factor-ported yet — run the flat
            // implementation and wrap the result.
            LogicalPlan::NodeByPropertyTuple { .. } => {
                let rows =
                    execute_inner_with_routing(plan, snapshot, params, outer, routing).await?;
                Ok(FactorRowSet::from_flat(rows))
            }

            LogicalPlan::NodeByPropertyValue {
                input,
                label,
                alias,
                property,
                value,
                multi,
            } => {
                let input_set =
                    execute_factor_inner_with_routing(input, snapshot, params, outer, routing)
                        .await?;
                let alias_arc: Arc<str> = Arc::from(alias.as_str());
                let keep = routing.target_projection(alias, None);
                let mut out_leaves = Vec::new();
                // Read before extending, so no arena copy (see NodeById).
                let mut next_arena = input_set.arena;
                let evaluated_leaves = input_set
                    .leaves
                    .into_iter()
                    .map(|leaf| {
                        let row = next_arena.materialize(leaf, None);
                        let lookup_val = evaluate(value, &row, params)?;
                        Ok::<_, ExecError>((leaf, lookup_val))
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                let batch_results = if *multi && label.is_empty() {
                    let string_values = evaluated_leaves
                        .iter()
                        .filter_map(|(_, lookup_value)| match lookup_value {
                            RuntimeValue::String(value) => Some(value.clone()),
                            _ => None,
                        })
                        .collect::<Vec<_>>();
                    let results = if string_values.is_empty() {
                        Vec::new()
                    } else {
                        snapshot
                            .batch_lookup_nodes_by_property_any_label(property, &string_values)
                            .await
                            .map_err(ExecError::from)?
                    };
                    if results.len() != string_values.len() {
                        return Err(ExecError::Runtime(format!(
                            "batch property lookup returned {} results for {} values",
                            results.len(),
                            string_values.len()
                        )));
                    }
                    Some(results.into_iter())
                } else {
                    None
                };
                let mut batch_results = batch_results;
                for (leaf, lookup_val) in evaluated_leaves {
                    if let Some(results) = &mut batch_results {
                        let matches = match lookup_val {
                            RuntimeValue::String(_) => results.next().ok_or_else(|| {
                                ExecError::Runtime(
                                    "batch property lookup result alignment was lost".into(),
                                )
                            })?,
                            RuntimeValue::Null => Vec::new(),
                            other => {
                                lookup_nodes_by_property_via_scan(snapshot, label, property, &other)
                                    .await?
                            }
                        };
                        for view in matches {
                            let slot = Slot {
                                name: alias_arc.clone(),
                                value: projected_node(view, keep),
                            };
                            out_leaves.push(next_arena.push(leaf, vec![slot]));
                        }
                        continue;
                    }
                    if *multi {
                        for view in lookup_nodes_by_property_via_scan(
                            snapshot,
                            label,
                            property,
                            &lookup_val,
                        )
                        .await?
                        {
                            let slot = Slot {
                                name: alias_arc.clone(),
                                value: projected_node(view, keep),
                            };
                            out_leaves.push(next_arena.push(leaf, vec![slot]));
                        }
                    } else if let Some(view) =
                        lookup_node_by_property_via_scan(snapshot, label, property, &lookup_val)
                            .await?
                    {
                        let slot = Slot {
                            name: alias_arc.clone(),
                            value: projected_node(view, keep),
                        };
                        out_leaves.push(next_arena.push(leaf, vec![slot]));
                    }
                }
                if batch_results.is_some_and(|mut results| results.next().is_some()) {
                    return Err(ExecError::Runtime(
                        "batch property lookup returned extra results".into(),
                    ));
                }
                Ok(FactorRowSet {
                    arena: next_arena,
                    leaves: out_leaves,
                })
            }

            LogicalPlan::Filter { input, predicate } => {
                let input_set =
                    execute_factor_inner_with_routing(input, snapshot, params, outer, routing)
                        .await?;
                let mut out_leaves = Vec::with_capacity(input_set.leaves.len());
                let mut guard = crate::exec::limits::DeadlineProbe::new();
                for &leaf in &input_set.leaves {
                    guard.tick()?;
                    // Materialise full row to evaluate predicate. Column-
                    // aware materialise is a follow-up; today we accept the
                    // O(depth) walk + transient Row alloc per leaf.
                    let row = input_set.arena.materialize(leaf, None);
                    let v = evaluate(predicate, &row, params)?;
                    if v.as_bool() == Some(true) {
                        out_leaves.push(leaf);
                    }
                }
                Ok(FactorRowSet {
                    arena: input_set.arena,
                    leaves: out_leaves,
                })
            }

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
            } => {
                let input_set =
                    execute_factor_inner_with_routing(input, snapshot, params, outer, routing)
                        .await?;
                let length = resolve_length(length, params)?;
                // The factor expand executor does not materialise a path binding
                // (`p`), a shortestPath trail, or the per-path relationship
                // LIST a starred alias binds (`[rs:KNOWS*1..2]` — its arena
                // slots would resolve to the last hop only). Route those to
                // the flat executor (which does) and re-wrap — otherwise `p`
                // / `nodes(p)` / `rs` downstream of a factorised
                // variable-length expand is unbound or wrongly scalar.
                if path_binding.is_some()
                    || !matches!(shortest, crate::plan::ShortestMode::None)
                    || (length.is_some() && rel_alias.is_some())
                {
                    let rows = materialize_metered(input_set)?;
                    let out = execute_expand_projected(
                        rows,
                        source,
                        edge_type.as_deref(),
                        *direction,
                        rel_alias.as_deref(),
                        target_alias,
                        target_labels,
                        length,
                        *optional,
                        *back_reference,
                        *shortest,
                        path_binding.as_deref(),
                        unique_rels,
                        snapshot,
                        routing.edge_read_mode(rel_alias.as_deref(), path_binding.as_deref()),
                        false,
                        None,
                        false,
                        routing.target_projection(target_alias, path_binding.as_deref()),
                        None,
                    )
                    .await?;
                    return Ok(FactorRowSet::from_flat(out));
                }
                execute_expand_factor(
                    input_set,
                    source,
                    edge_type.as_deref(),
                    *direction,
                    rel_alias.as_deref(),
                    target_alias,
                    target_labels,
                    length.clone(),
                    *optional,
                    *back_reference,
                    unique_rels,
                    snapshot,
                    routing.edge_read_mode(rel_alias.as_deref(), path_binding.as_deref()),
                    should_skip_target_materialize(
                        routing,
                        target_alias,
                        path_binding.as_deref(),
                        length,
                        *back_reference,
                    ),
                    routing.target_projection(target_alias, path_binding.as_deref()),
                )
                .await
            }

            LogicalPlan::CrossProduct { left, right } => {
                let l = execute_factor_inner_with_routing(left, snapshot, params, outer, routing)
                    .await?;
                let r = execute_factor_inner_with_routing(right, snapshot, params, outer, routing)
                    .await?;
                cross_product_factor(l, r)
            }

            LogicalPlan::HashJoin {
                build,
                probe,
                on,
                residual,
            } => {
                hash_join_factor(
                    build,
                    probe,
                    on,
                    residual.as_ref(),
                    snapshot,
                    params,
                    outer,
                    routing,
                )
                .await
            }

            LogicalPlan::HashSemiJoin {
                outer: outer_plan,
                inner: inner_plan,
                on,
                negated,
                residual,
            } => {
                hash_semi_join_factor(
                    outer_plan,
                    inner_plan,
                    on,
                    *negated,
                    residual.as_ref(),
                    snapshot,
                    params,
                    outer,
                    routing,
                )
                .await
            }

            // Operators not yet ported to the factor path: execute flat
            // and wrap. The wrap inserts one FactorNode per result row,
            // each as a direct child of root; downstream operators continue
            // Sinks / pass-through operators: recurse children via the
            // factor path (so multi-hop Expand chains underneath stay
            // factorised), then materialise at the operator boundary and
            // re-use the existing flat helpers. v0 strategy — later iterations add
            // true factor-native versions (heap-by-lookup_binding for
            // TopN, fingerprint group-by without full materialise, etc.).
            LogicalPlan::Project {
                input,
                items,
                distinct,
                discard_input_bindings,
            } => {
                // NDB-04: DISTINCT over endpoint-only projections of a
                // var-length expand runs as a visited-set BFS instead of
                // the exponential trail enumeration.
                if *distinct {
                    if let Some(rows) = try_execute_endpoint_distinct_project(
                        input,
                        items,
                        *discard_input_bindings,
                        snapshot,
                        params,
                        outer,
                        routing,
                        None,
                    )
                    .await?
                    {
                        return Ok(FactorRowSet::from_flat(rows));
                    }
                }
                let input_set =
                    execute_factor_inner_with_routing(input, snapshot, params, outer, routing)
                        .await?;
                let input_rows = materialize_metered(input_set)?;
                let projected = if crate::exec::pipeline::row_pipeline_enabled() {
                    project_rows_owned(input_rows, items, *discard_input_bindings, params)?
                } else {
                    project_rows(&input_rows, items, *discard_input_bindings, params)?
                };
                let rows = if *distinct {
                    dedup_rows(projected)?
                } else {
                    projected
                };
                Ok(FactorRowSet::from_flat(rows))
            }

            LogicalPlan::DiscardResult { input } => {
                let _ = execute_factor_inner_with_routing(input, snapshot, params, outer, routing)
                    .await?;
                Ok(FactorRowSet::from_flat(Vec::new()))
            }

            LogicalPlan::TopN {
                input,
                keys,
                skip,
                limit,
            } => {
                // TopN heap-native over the arena. Instead of
                // materialising every leaf and then sorting / taking, we:
                // 1. Compute each ORDER BY key per leaf using a thin row
                // that holds only the bindings the key expressions
                // reference (collected statically). Avoids cloning
                // unrelated NodeValue properties for IC09-shaped
                // queries (1500 leaves × 3 unused NodeValues =
                // ~4500 RuntimeValue clones avoided).
                // 2. Sort the (key_vals, leaf) pairs.
                // 3. Materialise the full row only for the `skip..skip+limit`
                // window — 20 materialisations for `LIMIT 20`
                // regardless of input cardinality.
                let skip = resolve_row_count(skip, params, "SKIP")?;
                let limit = resolve_row_count(limit, params, "LIMIT")?;
                if !keys.is_empty() && limit != u64::MAX {
                    // Same windowed indexed prefix as the flat TopN arm.
                    if let Some(rows) = try_indexed_ordered_node_prefix(
                        input, keys, snapshot, params, skip, limit, routing,
                    )
                    .await?
                    {
                        return Ok(FactorRowSet::from_flat(rows));
                    }
                    if let Some(rows) = super::late_topn::try_late_hydrated_topn(
                        input,
                        keys,
                        snapshot,
                        params,
                        row_count_as_usize(skip),
                        row_count_as_usize(limit),
                        &routing.row_label_aliases,
                    )
                    .await?
                    {
                        return Ok(FactorRowSet::from_flat(rows));
                    }
                }
                let input_set = if keys.is_empty() && limit != u64::MAX {
                    let cap = row_window_bound(skip, limit);
                    FactorRowSet::from_flat(
                        execute_capped(input, snapshot, params, outer, routing, cap).await?,
                    )
                } else {
                    execute_factor_inner_with_routing(input, snapshot, params, outer, routing)
                        .await?
                };

                // Empty keys: stable order, just skip+take + materialise.
                if keys.is_empty() {
                    let skip = row_count_as_usize(skip);
                    if skip >= input_set.cardinality() {
                        return Ok(FactorRowSet::from_flat(Vec::new()));
                    }
                    let take = if limit == u64::MAX {
                        usize::MAX
                    } else {
                        row_count_as_usize(limit)
                    };
                    let rows = materialize_leaves_metered(
                        &input_set.arena,
                        input_set.leaves.iter().copied().skip(skip).take(take),
                    )?;
                    return Ok(FactorRowSet::from_flat(rows));
                }

                // Variables referenced by ANY of the ORDER BY expressions.
                let mut needed: BTreeSet<String> = BTreeSet::new();
                for k in keys {
                    collect_referenced_variables(&k.expression, &mut needed);
                }

                // Bounded top-k fast path. When a `LIMIT` bounds the result to
                // `k = skip + limit` rows and `k < n`, keep only the `k` best in
                // a max-heap whose top is the worst kept candidate: O(n log k)
                // time and O(k) memory instead of materialising and sorting all
                // `n` keyed rows. This is the hot path for KNN
                // (`ORDER BY cosine_similarity(...) DESC LIMIT k`). The position
                // tiebreak makes the result identical to the full sort below.
                if limit != u64::MAX {
                    let k = row_window_bound(skip, limit);
                    if k > 0 && k < input_set.cardinality() {
                        let descs: std::sync::Arc<[bool]> = std::sync::Arc::from(
                            keys.iter()
                                .map(|key| {
                                    matches!(key.direction, crate::parser::OrderDirection::Desc)
                                })
                                .collect::<Vec<bool>>(),
                        );
                        let mut heap: std::collections::BinaryHeap<TopNItem> =
                            std::collections::BinaryHeap::with_capacity(query_initial_capacity(
                                k,
                                input_set.cardinality(),
                            ));
                        let mut guard = crate::exec::limits::DeadlineProbe::new();
                        for (pos, &leaf) in input_set.leaves.iter().enumerate() {
                            guard.tick()?;
                            let mut thin_row = Row::new();
                            for var_name in &needed {
                                if let Some(v) = input_set.arena.lookup_binding(leaf, var_name) {
                                    thin_row.set(var_name.clone(), v.clone());
                                }
                            }
                            let mut key_vals = Vec::with_capacity(keys.len());
                            for key in keys {
                                key_vals.push(evaluate(&key.expression, &thin_row, params)?);
                            }
                            let item = TopNItem {
                                vals: key_vals,
                                leaf,
                                pos,
                                descs: descs.clone(),
                            };
                            if heap.len() < k {
                                heap.push(item);
                            } else if &item < heap.peek().expect("heap full so non-empty") {
                                // `item` sorts before the current worst kept.
                                heap.pop();
                                heap.push(item);
                            }
                        }
                        let mut kept = heap.into_vec();
                        kept.sort_unstable();
                        let rows = materialize_leaves_metered(
                            &input_set.arena,
                            kept.into_iter()
                                .skip(row_count_as_usize(skip))
                                .take(row_count_as_usize(limit))
                                .map(|it| it.leaf),
                        )?;
                        return Ok(FactorRowSet::from_flat(rows));
                    }
                }

                let mut keyed: Vec<(Vec<RuntimeValue>, crate::exec::FactorIdx)> =
                    Vec::with_capacity(input_set.cardinality());
                // The sort keys are new allocations next to the arena, as in
                // the flat `sort_rows` (#203).
                let mut meter = crate::exec::memory::GrowthMeter::new();
                meter.add(keyed.capacity().saturating_mul(std::mem::size_of::<(
                    Vec<RuntimeValue>,
                    crate::exec::FactorIdx,
                )>()))?;
                let mut guard = crate::exec::limits::DeadlineProbe::new();
                for &leaf in &input_set.leaves {
                    guard.tick()?;
                    // Thin row: only the bindings the keys actually read.
                    let mut thin_row = Row::new();
                    for var_name in &needed {
                        if let Some(v) = input_set.arena.lookup_binding(leaf, var_name) {
                            thin_row.set(var_name.clone(), v.clone());
                        }
                    }
                    let mut key_vals = Vec::with_capacity(keys.len());
                    for k in keys {
                        key_vals.push(evaluate(&k.expression, &thin_row, params)?);
                    }
                    if meter.active() {
                        meter.add(crate::exec::memory::estimate_values_bytes(&key_vals))?;
                    }
                    keyed.push((key_vals, leaf));
                }

                // A guarded sort merges runs into a second buffer.
                if crate::exec::limits::sort_merges_runs(keyed.len()) {
                    meter.add(keyed.len().saturating_mul(std::mem::size_of::<(
                        Vec<RuntimeValue>,
                        crate::exec::FactorIdx,
                    )>()))?;
                }
                crate::exec::limits::sort_by_interruptible(&mut keyed, |(av, _), (bv, _)| {
                    compare_keys(av, bv, keys)
                })?;

                let skip = row_count_as_usize(skip);
                if skip >= keyed.len() {
                    return Ok(FactorRowSet::from_flat(Vec::new()));
                }
                let take = if limit == u64::MAX {
                    usize::MAX
                } else {
                    row_count_as_usize(limit)
                };
                let rows = materialize_leaves_metered(
                    &input_set.arena,
                    keyed
                        .into_iter()
                        .skip(skip)
                        .take(take)
                        .map(|(_, leaf)| leaf),
                )?;
                Ok(FactorRowSet::from_flat(rows))
            }

            LogicalPlan::Distinct { input } => {
                let input_set =
                    execute_factor_inner_with_routing(input, snapshot, params, outer, routing)
                        .await?;
                let rows = materialize_metered(input_set)?;
                Ok(FactorRowSet::from_flat(dedup_rows(rows)?))
            }

            LogicalPlan::Union { left, right, all } => {
                let l = execute_factor_inner_with_routing(left, snapshot, params, outer, routing)
                    .await?;
                let r = execute_factor_inner_with_routing(right, snapshot, params, outer, routing)
                    .await?;
                let mut rows = materialize_metered(l)?;
                rows.extend(materialize_metered(r)?);
                let out = if *all { rows } else { dedup_rows(rows)? };
                Ok(FactorRowSet::from_flat(out))
            }

            LogicalPlan::Unwind { input, list, alias } => {
                let input_set =
                    execute_factor_inner_with_routing(input, snapshot, params, outer, routing)
                        .await?;
                let input_rows = materialize_metered(input_set)?;
                let mut out = Vec::new();
                // Same working-memory meter as the flat Unwind arm (#203).
                let mut meter = crate::exec::memory::GrowthMeter::new();
                // Same liveness pruning as the flat Unwind arm (3.6).
                let keep = if crate::exec::pipeline::row_pipeline_enabled() {
                    routing.unwind_keep(plan)
                } else {
                    None
                };
                if keep.is_some() {
                    namidb_storage::row_route::record_row(
                        namidb_storage::row_route::RowRoute::UnwindPruned,
                    );
                }
                let consumed = match (&list.kind, keep) {
                    (crate::parser::ExpressionKind::Variable(ident), Some(keep))
                        if !keep.contains(&ident.name) =>
                    {
                        Some(ident.name.as_str())
                    }
                    _ => None,
                };
                for mut row in input_rows {
                    // Same cancellation probes as the flat Unwind arm.
                    crate::exec::limits::check_deadline()?;
                    let v = match consumed.and_then(|name| row.bindings.remove(name)) {
                        Some(v) => v,
                        None => evaluate(list, &row, params)?,
                    };
                    if let Some(keep) = keep {
                        row.bindings.retain(|name, _| keep.contains(name));
                    }
                    match v {
                        RuntimeValue::List(items) => {
                            // The list's buffer stays allocated until the
                            // loop has moved every item out.
                            let buffer = items
                                .capacity()
                                .saturating_mul(std::mem::size_of::<RuntimeValue>());
                            meter.add(buffer)?;
                            for item in items {
                                if out.len() % namidb_storage::cancel::CHECK_STRIDE == 0 {
                                    crate::exec::limits::check_deadline()?;
                                    // Incremental: the cap must bound MEMORY,
                                    // not merely veto the result after the
                                    // full expansion materialised (item 60 —
                                    // the post-loop check let a 4 GB
                                    // container OOM between 3M and 5M rows).
                                    crate::exec::limits::check_row_cap(out.len())?;
                                    meter.observe(&out)?;
                                }
                                let mut new_row = row.clone();
                                new_row.set(alias.clone(), item);
                                out.push(new_row);
                            }
                            meter.release(buffer);
                        }
                        RuntimeValue::Null => {}
                        _ => {
                            return Err(ExecError::Runtime(format!(
                                "UNWIND requires a list; got {}",
                                v.type_name()
                            )));
                        }
                    }
                }
                // UNWIND amplifies each input row into its list, so guard the
                // output (the flat path is bounded by the per-operator check).
                crate::exec::limits::check_row_cap(out.len())?;
                Ok(FactorRowSet::from_flat(out))
            }

            LogicalPlan::Aggregate {
                input,
                group_by,
                aggregations,
            } => {
                if let Some(rows) =
                    try_metadata_node_count(input, group_by, aggregations, snapshot).await?
                {
                    Ok(FactorRowSet::from_flat(rows))
                } else if let Some(rows) = try_fused_unwind_aggregate(
                    input,
                    group_by,
                    aggregations,
                    snapshot,
                    params,
                    outer,
                    routing,
                )
                .await?
                {
                    // Same fused fold as the flat arm (its source runs flat).
                    Ok(FactorRowSet::from_flat(rows))
                } else if let Some(rows) =
                    try_fused_scan_aggregate(input, group_by, aggregations, snapshot, params)
                        .await?
                {
                    Ok(FactorRowSet::from_flat(rows))
                } else {
                    let input_set =
                        execute_factor_inner_with_routing(input, snapshot, params, outer, routing)
                            .await?;
                    let rows = materialize_metered(input_set)?;
                    let agg_rows = execute_aggregate(rows, group_by, aggregations, params)?;
                    Ok(FactorRowSet::from_flat(agg_rows))
                }
            }

            // Correlated subplan operators: the outer row is threaded into
            // the inner execute. Inner planning is read-once but the outer
            // may bind ad-hoc fields, so we materialise the outer per row
            // to thread it through
            // `execute_inner_with_routing(subplan, ..., Some(row), routing)`.
            LogicalPlan::SemiApply {
                input,
                subplan,
                negated,
            } => {
                let input_set =
                    execute_factor_inner_with_routing(input, snapshot, params, outer, routing)
                        .await?;
                let rows = materialize_metered(input_set)?;
                let mut out = Vec::with_capacity(rows.len());
                // Release each per-row subquery's output as the flat arm
                // does, or every evaluation's charge would accumulate (#203).
                let mark = crate::exec::memory::frame_base();
                for row in rows {
                    let sub_rows =
                        execute_inner_with_routing(subplan, snapshot, params, Some(&row), routing)
                            .await?;
                    let matched = !sub_rows.is_empty();
                    drop(sub_rows);
                    crate::exec::memory::restore(mark);
                    let keep = if *negated { !matched } else { matched };
                    if keep {
                        out.push(row);
                    }
                }
                Ok(FactorRowSet::from_flat(out))
            }

            LogicalPlan::Apply {
                input,
                subplan,
                optional,
            } => {
                let input_set =
                    execute_factor_inner_with_routing(input, snapshot, params, outer, routing)
                        .await?;
                let rows = materialize_metered(input_set)?;
                let out = apply_rows(
                    rows,
                    subplan,
                    optional.as_deref(),
                    snapshot,
                    params,
                    routing,
                    None,
                )
                .await?;
                Ok(FactorRowSet::from_flat(out))
            }

            LogicalPlan::PatternList {
                input,
                subplan,
                projection,
                alias,
            } => {
                let input_set =
                    execute_factor_inner_with_routing(input, snapshot, params, outer, routing)
                        .await?;
                let rows = materialize_metered(input_set)?;
                let mut out = Vec::with_capacity(rows.len());
                // As the flat arm: release each per-row subquery's output and
                // meter the lists built from it instead (#203).
                let mark = crate::exec::memory::frame_base();
                let mut meter = crate::exec::memory::GrowthMeter::new();
                let mut guard = crate::exec::limits::DeadlineProbe::new();
                for row in rows {
                    let inner_rows =
                        execute_inner_with_routing(subplan, snapshot, params, Some(&row), routing)
                            .await?;
                    let mut list = Vec::with_capacity(inner_rows.len());
                    for inner in inner_rows {
                        guard.tick()?;
                        list.push(evaluate(projection, &inner, params)?);
                    }
                    crate::exec::memory::restore(mark);
                    if meter.active() {
                        meter.add(crate::exec::memory::estimate_values_bytes(&list))?;
                    }
                    let mut new_row = row;
                    new_row.set(alias.clone(), RuntimeValue::List(list));
                    out.push(new_row);
                }
                Ok(FactorRowSet::from_flat(out))
            }

            LogicalPlan::Argument { bindings } => {
                let outer = outer.ok_or_else(|| {
                    ExecError::Runtime(
 "Argument operator requires an outer row from a containing SemiApply / PatternList".into(),
 )
                })?;
                let mut row = Row::new();
                for name in bindings {
                    if let Some(v) = outer.get(name) {
                        row.set(name.clone(), v.clone());
                    }
                }
                Ok(FactorRowSet::from_flat(vec![row]))
            }

            // Write operators must go through execute_write. Surface a
            // clear error if they reach the read executor regardless of
            // path.
            LogicalPlan::Create { .. }
            | LogicalPlan::Merge { .. }
            | LogicalPlan::Set { .. }
            | LogicalPlan::Remove { .. }
            | LogicalPlan::Delete { .. }
            | LogicalPlan::Foreach { .. } => Err(ExecError::Runtime(
                "write operators require execute_write(plan, &mut WriterSession, params)"
                    .to_string(),
            )),

            LogicalPlan::PathCount {
                nodes,
                hops,
                group,
                projection,
                output,
            } => Ok(FactorRowSet::from_flat(
                crate::exec::path_count::execute_path_count(
                    snapshot,
                    nodes,
                    hops,
                    *group,
                    projection.as_deref(),
                    output,
                )
                .await?,
            )),

            LogicalPlan::EdgeTypeCount { edge_types, output } => {
                // Same per-type sum as the flat path. The edge-count pushdown
                // pass runs unconditionally in optimize(), so this leaf reaches
                // the factor executor too; erroring here regressed a common
                // `RETURN count(r)` query for every NAMIDB_FACTORIZE=1 deployment.
                let mut total: i64 = 0;
                for et in edge_types {
                    total += snapshot.count_edge_type(et).await? as i64;
                }
                Ok(FactorRowSet::from_flat(vec![
                    Row::new().with(output.clone(), RuntimeValue::Integer(total))
                ]))
            }

            LogicalPlan::MultiwayJoin {
                vars,
                edges,
                ordering,
                factorize_required,
                distinct_edges,
            } => {
                if !*factorize_required {
                    return Err(ExecError::Runtime(
                        "MultiwayJoin v0 requires factorize_required=true".to_string(),
                    ));
                }
                if outer.is_some() {
                    return Err(ExecError::Runtime(
                        "MultiwayJoin v0 cannot run under a correlated subplan; \
                         detection pass should skip subtrees referenced from Argument"
                            .to_string(),
                    ));
                }
                execute_multiway_join_factor(vars, edges, ordering, distinct_edges, snapshot).await
            }
        }
    }
    .boxed()
}

/// A relationship's identity `(edge_type, src, dst, ordinal)` — the key for Cypher
/// relationship uniqueness in variable-length expansion.
type EdgeIdentity = (String, NodeId, NodeId, u32);

/// A factor-path expansion frontier entry: the factor node the path was reached
/// under, its tail node, and the relationships already traversed on the path
/// (for relationship-uniqueness; empty on the single-hop path).
type FactorFrontierEntry = (crate::exec::FactorIdx, NodeId, Vec<EdgeIdentity>);

// Pointer-based Expand that avoids the per-edge `BTreeMap` clone in
// walker.rs:544 / 554. Each surviving (parent_leaf, edge, target) tuple
// produces one new `FactorNode` carrying just the rel and target slots;
// inherited bindings (source row + any prior Expand levels) stay implicit
// via the parent chain.
#[allow(clippy::too_many_arguments)]
async fn execute_expand_factor(
    input: FactorRowSet,
    source: &str,
    edge_type: Option<&[String]>,
    direction: RelationshipDirection,
    rel_alias: Option<&str>,
    target_alias: &str,
    target_labels: &[String],
    length: Option<crate::parser::RelationshipLength>,
    optional: bool,
    back_reference: bool,
    unique_rels: &[String],
    snapshot: &Snapshot<'_>,
    edge_read_mode: EdgeReadMode,
    skip_target_materialize: bool,
    projection: Option<&BTreeSet<String>>,
) -> Result<FactorRowSet, ExecError> {
    // The label set every id-only endpoint stub of this hop carries,
    // built once and shared.
    let stub_labels: namidb_storage::LabelSet = Arc::new(target_labels.iter().cloned().collect());
    namidb_core::profile_scope!("walker::execute_expand_factor");
    let edge_types = resolve_edge_types(snapshot, edge_type);
    let min = length.as_ref().map(|l| l.min).unwrap_or(1);
    let max = clamp_hop_max(length.as_ref().map(|l| l.max).unwrap_or(1));

    let FactorRowSet {
        mut arena,
        leaves: input_leaves,
    } = input;
    let target_arc: Arc<str> = Arc::from(target_alias);
    let rel_arc: Option<Arc<str>> = rel_alias.map(Arc::from);

    let mut out_leaves: Vec<crate::exec::FactorIdx> = Vec::new();
    // The nodes this expansion adds to the arena, metered as they are
    // pushed like the flat `execute_expand`'s rows (#203).
    let mut meter = crate::exec::memory::GrowthMeter::new();

    for parent_leaf in input_leaves {
        // Deadline + row-cap guards, mirroring the flat `execute_expand`:
        // a factor-path expansion is just as able to run long or to build
        // an unbounded arena, so bound it at every seed boundary.
        crate::exec::limits::check_deadline()?;
        crate::exec::limits::check_row_cap(out_leaves.len())?;
        // Read the source binding from the chain. lookup_binding walks
        // root-ward without materialising the whole row.
        let starting = match arena.lookup_binding(parent_leaf, source) {
            Some(RuntimeValue::Node(n)) => n.id,
            // NULL source: same rule as the flat `execute_expand`.
            Some(RuntimeValue::Null) => {
                if optional {
                    let slots = optional_null_slots(&rel_arc, &target_arc, back_reference);
                    out_leaves.push(arena.push(parent_leaf, slots));
                }
                continue;
            }
            Some(_) => {
                return Err(ExecError::Runtime(format!(
                    "Expand source `{}` is not a Node",
                    source
                )))
            }
            None => {
                return Err(ExecError::Runtime(format!(
                    "Expand source `{}` is not bound in the input row",
                    source
                )))
            }
        };

        let bound_rels = bound_rel_keys(
            unique_rels
                .iter()
                .map(|name| arena.lookup_binding(parent_leaf, name)),
        );

        // Back-reference: pull the existing target id once. Only paths
        // ending at this id survive emission.
        let (existing_target_id, bound_target_matches_labels): (Option<NodeId>, bool) =
            if back_reference {
                match arena.lookup_binding(parent_leaf, target_alias) {
                    Some(RuntimeValue::Node(n)) => (
                        Some(n.id),
                        target_labels.iter().all(|label| n.labels.contains(label)),
                    ),
                    Some(RuntimeValue::Null) => (None, false),
                    other => {
                        return Err(ExecError::Runtime(format!(
                            "Expand back-reference target `{}` is not a Node (got {:?})",
                            target_alias, other
                        )))
                    }
                }
            } else {
                (None, true)
            };

        let mut hop_outputs_for_this_input: Vec<crate::exec::FactorIdx> = Vec::new();
        let mut matched_any = false;

        if min == 0 {
            // hop=0 — emit a leaf with the source itself as target (or
            // skip the target binding entirely under back_reference).
            let mut slots: Vec<Slot> = Vec::with_capacity(2);
            if let Some(name) = &rel_arc {
                slots.push(Slot {
                    name: name.clone(),
                    value: RuntimeValue::Null,
                });
            }
            // Hop 0 binds the source as the far end, so it must carry every
            // target label (mirrors the flat-path zero-hop fix).
            let source_has_target_labels = match arena.lookup_binding(parent_leaf, source) {
                Some(RuntimeValue::Node(n)) => target_labels.iter().all(|l| n.labels.contains(l)),
                _ => target_labels.is_empty(),
            };
            if !back_reference {
                if let Some(RuntimeValue::Node(n)) = arena.lookup_binding(parent_leaf, source) {
                    slots.push(Slot {
                        name: target_arc.clone(),
                        value: RuntimeValue::Node(n.clone()),
                    });
                }
            }
            let zero_keeps = bound_target_matches_labels
                && source_has_target_labels
                && match existing_target_id {
                    Some(existing) => starting == existing,
                    None => true,
                };
            if zero_keeps {
                let new_idx = arena.push(parent_leaf, slots);
                hop_outputs_for_this_input.push(new_idx);
                matched_any = true;
            }
        }

        // Frontier holds (factor_idx_for_this_hop, tail_id). At each hop
        // we expand neighbours and push a new FactorNode under the prior
        // frontier entry, NOT under the original parent_leaf. That keeps
        // per-step bindings (rel and intermediate target_alias) attached
        // to the correct chain for variable-length paths.
        // Third tuple element: relationships traversed on this path, as stored
        // edge identities `(edge_type, src, dst)`, for Cypher relationship
        // uniqueness (trail semantics). Only populated for multi-hop
        // expansions; empty on the single-hop path where reuse is impossible.
        let mut frontier: Vec<FactorFrontierEntry> = if bound_target_matches_labels {
            vec![(parent_leaf, starting, Vec::new())]
        } else {
            Vec::new()
        };

        for hop in 1..=max {
            // In-loop budget guards, mirroring `execute_expand`: one seed's
            // deg^hop enumeration must hit the deadline / row cap instead of
            // burning unbounded time and memory before the per-seed check.
            crate::exec::limits::check_deadline()?;
            crate::exec::limits::check_row_cap(
                out_leaves.len() + hop_outputs_for_this_input.len() + frontier.len(),
            )?;
            let mut guard_tick: u32 = 0;
            let mut next_frontier: Vec<FactorFrontierEntry> = Vec::new();
            // Phase 1: pre-collect neighbours per frontier entry so the
            // batch prewarm below can populate L1 with one SST decode
            // (Fix #3b — same rationale as the flat path).
            let mut step_neighbours: Vec<(FactorFrontierEntry, Vec<EdgeView>)> =
                Vec::with_capacity(frontier.len());
            let mut unique_targets: Vec<NodeId> = Vec::new();
            let mut seen_targets: std::collections::HashSet<NodeId> =
                std::collections::HashSet::new();
            for (cur_parent, tail, rels) in frontier.drain(..) {
                let neighbours = if back_reference && max == 1 {
                    match existing_target_id {
                        Some(target) => {
                            exact_edges_between_any(
                                snapshot,
                                &edge_types,
                                direction,
                                tail,
                                target,
                                edge_read_mode,
                            )
                            .await?
                        }
                        None => Vec::new(),
                    }
                } else {
                    neighbours_of_any(snapshot, &edge_types, direction, tail, edge_read_mode)
                        .await?
                };
                if !back_reference {
                    for edge in &neighbours {
                        let tid = partner_id(edge, direction, tail);
                        if seen_targets.insert(tid) {
                            unique_targets.push(tid);
                        }
                    }
                }
                step_neighbours.push(((cur_parent, tail, rels), neighbours));
            }
            let target_membership = prepare_expand_targets(
                snapshot,
                target_labels,
                &unique_targets,
                skip_target_materialize,
                true,
                max > 1,
                None,
            )
            .await?;
            for ((cur_parent, tail, rels), neighbours) in step_neighbours {
                for edge in neighbours {
                    guard_tick = guard_tick.wrapping_add(1);
                    if guard_tick.is_multiple_of(4096) {
                        crate::exec::limits::check_deadline()?;
                        crate::exec::limits::check_row_cap(
                            out_leaves.len()
                                + hop_outputs_for_this_input.len()
                                + next_frontier.len(),
                        )?;
                    }
                    if reuses_bound_rel(&bound_rels, &edge) {
                        continue;
                    }
                    let target_id = partner_id(&edge, direction, tail);
                    // Cypher relationship uniqueness (trail semantics): skip an
                    // edge already traversed on this path so `-[:R*2..2]-` can't
                    // walk one edge out and back. Only enforced for multi-hop.
                    let edge_key = if max > 1 {
                        Some((edge.edge_type.clone(), edge.src, edge.dst, edge.ordinal))
                    } else {
                        None
                    };
                    if let Some(k) = &edge_key {
                        if rels.contains(k) {
                            continue;
                        }
                    }
                    // Far-end label(s) gate RESULTS, not traversal: for a
                    // multi-hop expansion, traverse through any node and let
                    // `target_is_result` decide the hit (see the flat-path fix).
                    let mut target_is_result = true;
                    let target_view_opt = if back_reference {
                        None
                    } else if skip_target_materialize {
                        match &target_membership {
                            ExpandTargets::Membership(membership) => {
                                if !membership.get(&target_id).copied().unwrap_or(false) {
                                    continue;
                                }
                            }
                            ExpandTargets::Traversal(state) => match state.get(&target_id) {
                                Some((true, is_result)) => target_is_result = *is_result,
                                _ => continue,
                            },
                            _ => continue,
                        }
                        None
                    } else if let ExpandTargets::Views(views, rejected) = &target_membership {
                        // The hop's own materialisation answers directly, so a
                        // large fan-out no longer depends on cache retention.
                        // The batch resolves by id across every descriptor, so
                        // it describes nodes of ANY label — which is what lets
                        // a multi-hop traversal use it too.
                        match views.get(&target_id) {
                            // Proven not to carry the label (single hop).
                            None if rejected.contains(&target_id) => continue,
                            Some(v) => {
                                if target_labels.iter().all(|l| v.labels.contains(l)) {
                                    Some(v.clone())
                                } else if max > 1 {
                                    // Multi-hop: the far-end label decides
                                    // whether this node is a RESULT, never
                                    // whether it may be traversed. Pruning the
                                    // frontier on a mismatch is what made
                                    // `(s)-[:R*1..n]->(a:L)` return empty when
                                    // the intermediates were not themselves L.
                                    target_is_result = false;
                                    Some(v.clone())
                                } else {
                                    continue;
                                }
                            }
                            // Absent from the batch is NOT absent from the
                            // graph: fall back to the authoritative point
                            // reader so a batch that under-reports can never
                            // drop a real row.
                            None => match scan_node_for_id(snapshot, target_id).await? {
                                Some(v) => {
                                    let matches =
                                        target_labels.iter().all(|l| v.labels.contains(l));
                                    if !matches && max == 1 {
                                        continue;
                                    }
                                    target_is_result = matches;
                                    Some(v)
                                }
                                None => continue,
                            },
                        }
                    } else if matches!(&target_membership, ExpandTargets::Cold(rejected) if rejected.contains(&target_id))
                    {
                        // Proven not to carry the label (single hop, over budget).
                        continue;
                    } else if let Some(label) = target_labels.first() {
                        if max > 1 {
                            match scan_node_for_id(snapshot, target_id).await? {
                                Some(v) => {
                                    target_is_result =
                                        target_labels.iter().all(|l| v.labels.contains(l));
                                    Some(v)
                                }
                                None => continue,
                            }
                        } else {
                            // Single hop: label mismatch excludes the edge.
                            // Conjunctive multi-label: must carry EVERY label.
                            match snapshot.lookup_node(label, target_id).await? {
                                Some(v) if target_labels.iter().all(|l| v.labels.contains(l)) => {
                                    Some(v)
                                }
                                _ => continue,
                            }
                        }
                    } else {
                        match scan_node_for_id(snapshot, target_id).await? {
                            Some(v) => Some(v),
                            None => continue,
                        }
                    };
                    let mut slots: Vec<Slot> = Vec::with_capacity(2);
                    if let Some(name) = &rel_arc {
                        slots.push(Slot {
                            name: name.clone(),
                            value: RuntimeValue::Rel(Box::new(RelValue::from(edge))),
                        });
                    }
                    if let Some(view) = target_view_opt {
                        slots.push(Slot {
                            name: target_arc.clone(),
                            value: projected_node(view, projection),
                        });
                    } else if skip_target_materialize && !back_reference {
                        // Membership/existence was proven in the batched
                        // sidecar phase; retain only what a chained Expand
                        // needs for its source-id read.
                        slots.push(Slot {
                            name: target_arc.clone(),
                            value: RuntimeValue::Node(Arc::new(NodeValue {
                                id: target_id,
                                labels: stub_labels.clone(),
                                properties: std::collections::BTreeMap::new(),
                            })),
                        });
                    }
                    if meter.active() {
                        meter.add(crate::exec::memory::estimate_factor_slots_bytes(&slots))?;
                    }
                    // One arena push per (parent, edge) pair. NO Row clone.
                    let new_idx = arena.push(cur_parent, slots);
                    let mut new_rels = rels.clone();
                    if let Some(k) = edge_key {
                        new_rels.push(k);
                    }
                    next_frontier.push((new_idx, target_id, new_rels));
                    if hop >= min.max(1) {
                        let keeps = bound_target_matches_labels
                            && target_is_result
                            && match existing_target_id {
                                Some(existing) => target_id == existing,
                                None => true,
                            };
                        if keeps {
                            hop_outputs_for_this_input.push(new_idx);
                            matched_any = true;
                        }
                    }
                }
            }
            frontier = next_frontier;
            if frontier.is_empty() {
                break;
            }
        }

        if matched_any {
            out_leaves.append(&mut hop_outputs_for_this_input);
        } else if optional {
            let slots = optional_null_slots(&rel_arc, &target_arc, back_reference);
            out_leaves.push(arena.push(parent_leaf, slots));
        }
    }

    Ok(FactorRowSet {
        arena,
        leaves: out_leaves,
    })
}

/// Factor-path twin of [`optional_null_row`]: NULL slots for the rel and
/// (unless already bound) the target, so OPTIONAL MATCH semantics survive.
fn optional_null_slots(
    rel_arc: &Option<Arc<str>>,
    target_arc: &Arc<str>,
    back_reference: bool,
) -> Vec<Slot> {
    let mut slots: Vec<Slot> = Vec::with_capacity(2);
    if let Some(name) = rel_arc {
        slots.push(Slot {
            name: name.clone(),
            value: RuntimeValue::Null,
        });
    }
    if !back_reference {
        slots.push(Slot {
            name: target_arc.clone(),
            value: RuntimeValue::Null,
        });
    }
    slots
}

// Worst-case optimal multiway join (RFC-024).
//
// Walks `ordering` left to right. At each level, builds the candidate
// list for the current variable by:
//
// - level 0: scan_label over the outer variable's label, with predicates
//   pushed down to storage.
// - level >0: leapfrog-intersect the `sorted_partners` lists of every
//   already-bound variable connected to this one by an `EdgeConstraint`.
//   Each surviving id is dereferenced via `lookup_node` so we can apply
//   the label filter and the in-binding predicates before recursing.
//
// At the bottom of the descent the executor pushes a single FactorNode
// under the arena root carrying one Slot per variable. No Row clones
// in the inner loop — only the final emit allocates.
fn execute_multiway_join_factor<'a>(
    vars: &'a [NodeBinding],
    edges: &'a [EdgeConstraint],
    ordering: &'a [usize],
    distinct: &'a [(usize, usize)],
    snapshot: &'a Snapshot<'_>,
) -> BoxFuture<'a, Result<FactorRowSet, ExecError>> {
    async move {
        namidb_core::profile_scope!("walker::execute_multiway_join_factor");
        if vars.is_empty() {
            return Ok(FactorRowSet::singleton_root());
        }
        if ordering.len() != vars.len() {
            return Err(ExecError::Runtime(format!(
                "MultiwayJoin: ordering length {} does not match vars length {}",
                ordering.len(),
                vars.len(),
            )));
        }
        let mut state = MultiwayState {
            arena: FactorArena::new(),
            leaves: Vec::new(),
            bound: vec![None; vars.len()],
            materialised: vec![None; vars.len()],
            meter: crate::exec::memory::GrowthMeter::new(),
            probe: crate::exec::limits::DeadlineProbe::new(),
        };
        descend_multiway(&mut state, 0, vars, edges, ordering, distinct, snapshot).await?;
        Ok(FactorRowSet {
            arena: state.arena,
            leaves: state.leaves,
        })
    }
    .boxed()
}

struct MultiwayState {
    arena: FactorArena,
    leaves: Vec<FactorIdx>,
    bound: Vec<Option<NodeId>>,
    materialised: Vec<Option<NodeValue>>,
    /// Working memory of the leaves pushed so far (#203).
    meter: crate::exec::memory::GrowthMeter,
    /// Deadline / cancel probe shared by every search node.
    probe: crate::exec::limits::DeadlineProbe,
}

fn descend_multiway<'a>(
    state: &'a mut MultiwayState,
    level: usize,
    vars: &'a [NodeBinding],
    edges: &'a [EdgeConstraint],
    ordering: &'a [usize],
    distinct: &'a [(usize, usize)],
    snapshot: &'a Snapshot<'_>,
) -> BoxFuture<'a, Result<(), ExecError>> {
    async move {
        // Amortised probe per WCOJ search node: a cyclic pattern over a
        // dense graph can descend millions of times inside this one
        // operator.
        state.probe.tick()?;
        if level == ordering.len() {
            // Per-tuple multiplicity to match Cypher's per-path semantics
            // (and the binary executor): for each constraint, count how
            // many edges actually exist between the bound endpoints
            // across the constraint's alternation set, then emit
            // `prod_e mult_e` copies of the leaf. With single-type
            // single-edge constraints the multiplicity is 1 and the
            // arena ends up with one leaf per tuple (the original WCOJ
            // set-semantics behaviour); with `[:A|:B]` or parallel
            // edges of the same type the row count tracks the binary
            // path's `Vec<EdgeView>` fan-out exactly.
            // Under relationship uniqueness two constraints may not pick
            // the same stored edge, so count the distinct choices instead
            // of taking the plain product.
            let mut copies: usize = 1;
            let mut choices: Vec<Vec<(&str, NodeId, NodeId, u32)>> = Vec::new();
            for e in edges {
                let from = state.bound[e.from_idx].ok_or_else(|| {
                    ExecError::Runtime("MultiwayJoin: from_idx not bound at leaf level".into())
                })?;
                let to = state.bound[e.to_idx].ok_or_else(|| {
                    ExecError::Runtime("MultiwayJoin: to_idx not bound at leaf level".into())
                })?;
                let found =
                    existing_edges_between(snapshot, from, to, &e.edge_types, e.direction).await?;
                copies = copies.saturating_mul(found.len());
                choices.push(found);
                if copies == 0 {
                    // The leapfrog said this constraint's partner list
                    // contained `to`, but a re-scan of the SST/CSR
                    // found zero edges. The only way this happens is a
                    // tombstone slipped between the two reads — drop
                    // the tuple, which matches what the binary path
                    // would do.
                    return Ok(());
                }
            }
            if !distinct.is_empty() {
                copies = count_distinct_choices(&choices, distinct, &mut Vec::new());
                if copies == 0 {
                    return Ok(());
                }
            }
            // Build the leaf bindings once; push `copies` references
            // into the leaf list. `materialize_all` walks each leaf
            // index independently, so pushing the same index N times
            // yields N identical rows without N times the arena work.
            let root = state.arena.root();
            let mut slots: Vec<Slot> = Vec::with_capacity(vars.len());
            for (i, v) in vars.iter().enumerate() {
                let value = state
                    .materialised
                    .get(i)
                    .and_then(|m| m.clone())
                    .ok_or_else(|| {
                        ExecError::Runtime(format!(
                            "MultiwayJoin: variable `{}` not materialised at leaf level",
                            v.alias
                        ))
                    })?;
                slots.push(Slot::new(
                    Arc::<str>::from(v.alias.as_str()),
                    RuntimeValue::Node(Arc::new(value)),
                ));
            }
            if state.meter.active() {
                let bytes = crate::exec::memory::estimate_factor_slots_bytes(&slots)
                    .saturating_add(copies.saturating_mul(std::mem::size_of::<FactorIdx>()));
                state.meter.add(bytes)?;
            }
            let leaf = state.arena.push(root, slots);
            for _ in 0..copies {
                state.leaves.push(leaf);
            }
            return Ok(());
        }

        let var_idx = ordering[level];
        let var = &vars[var_idx];

        // Gather the (bound_partner, storage_direction, edge_type) tuples
        // that constrain this variable to the prefix bound so far.
        // One source entry per (bound_neighbour, storage_direction,
        // edge_types_for_this_constraint). For a constraint with type
        // alternation `[:A|:B]` the executor fetches `sorted_partners`
        // once per listed type and merges them via `MergeSortedUnion`
        // into a single ascending list before the outer leapfrog
        // intersects across constraints.
        let mut sources: Vec<(NodeId, EdgeDirection, &[String])> = Vec::new();
        for e in edges {
            let (bound_idx, bound_is_from) =
                if e.from_idx == var_idx && state.bound[e.to_idx].is_some() {
                    (e.to_idx, false)
                } else if e.to_idx == var_idx && state.bound[e.from_idx].is_some() {
                    (e.from_idx, true)
                } else {
                    continue;
                };
            let dir = relationship_to_edge_direction(e.direction, bound_is_from)?;
            sources.push((
                state.bound[bound_idx].unwrap(),
                dir,
                e.edge_types.as_slice(),
            ));
        }

        if sources.is_empty() {
            // Level 0: outer scan. Pushes the label predicate to storage.
            if level != 0 {
                return Err(ExecError::Runtime(format!(
                    "MultiwayJoin: variable `{}` at level {} has no edge to a prior variable; \
                     planner emitted an unconnected ordering",
                    var.alias, level
                )));
            }
            let label = var.label.as_deref().ok_or_else(|| {
                ExecError::Runtime(format!(
                    "MultiwayJoin v0: outer variable `{}` requires a label",
                    var.alias
                ))
            })?;
            note_scanned_predicates(snapshot, label, &var.predicates);
            let nodes = snapshot
                .scan_label_with_predicates_and_projection(label, &var.predicates, None)
                .await?;
            for view in nodes {
                let id = view.id;
                state.bound[var_idx] = Some(id);
                state.materialised[var_idx] = Some(NodeValue::from(view));
                descend_multiway(state, level + 1, vars, edges, ordering, distinct, snapshot)
                    .await?;
            }
        } else {
            // Per-constraint partner list. For single-type constraints
            // we just call `sorted_partners` once; for alternation we
            // call it per type and union via `MergeSortedUnion` (the
            // output is sorted ascending without duplicates, which is
            // what `LeapfrogIntersect` needs).
            let mut lists: Vec<Vec<NodeId>> = Vec::with_capacity(sources.len());
            for (src, dir, edge_types) in &sources {
                if edge_types.len() == 1 {
                    lists.push(snapshot.sorted_partners(&edge_types[0], *src, *dir).await?);
                } else {
                    let mut per_type: Vec<Vec<NodeId>> = Vec::with_capacity(edge_types.len());
                    for et in *edge_types {
                        per_type.push(snapshot.sorted_partners(et, *src, *dir).await?);
                    }
                    let iters: Vec<SortedSliceIter<'_>> =
                        per_type.iter().map(|l| SortedSliceIter::new(l)).collect();
                    lists.push(crate::exec::MergeSortedUnion::new(iters).collect());
                }
            }
            let iters: Vec<SortedSliceIter<'_>> = lists
                .iter()
                .map(|l| SortedSliceIter::new(l.as_slice()))
                .collect();
            let mut lf = LeapfrogIntersect::new(iters);
            // Drain into a Vec up front so the borrow of `lists` ends
            // before the per-candidate await below moves us back to the
            // executor and would otherwise hold the slice across an await.
            let mut candidates: Vec<NodeId> = Vec::new();
            while let Some(k) = lf.key() {
                candidates.push(k);
                lf.next();
            }
            drop(lf);
            drop(lists);

            for cand_id in candidates {
                let view_opt = if let Some(label) = &var.label {
                    snapshot.lookup_node(label, cand_id).await?
                } else {
                    scan_node_for_id(snapshot, cand_id).await?
                };
                let view = match view_opt {
                    Some(v) => v,
                    None => continue,
                };
                if !var.predicates.is_empty() {
                    let matches = var.predicates.iter().all(|p| {
                        let val = view.properties.get(p.column());
                        eval_against_value(p, val)
                    });
                    if !matches {
                        continue;
                    }
                }
                state.bound[var_idx] = Some(cand_id);
                state.materialised[var_idx] = Some(NodeValue::from(view));
                descend_multiway(state, level + 1, vars, edges, ordering, distinct, snapshot)
                    .await?;
            }
        }

        state.bound[var_idx] = None;
        state.materialised[var_idx] = None;
        Ok(())
    }
    .boxed()
}

/// The edges of any type in `edge_types` that actually connect `from` to
/// `to` in the given direction, as stored identities. Their count is used by
/// the WCOJ leaf emission to scale per-tuple set semantics back up to
/// per-path multiset semantics (the binary executor's native shape).
///
/// The storage identity is `(edge_type, src, dst)`, hence each type contributes
/// at most one relationship for the endpoint pair. Use exact existence probes
/// rather than rescanning a full degree at every WCOJ leaf.
async fn existing_edges_between<'t>(
    snapshot: &Snapshot<'_>,
    from: NodeId,
    to: NodeId,
    edge_types: &'t [String],
    direction: RelationshipDirection,
) -> Result<Vec<(&'t str, NodeId, NodeId, u32)>, ExecError> {
    let mut found = Vec::new();
    for et in edge_types {
        let (src, dst) = match direction {
            RelationshipDirection::Right => (from, to),
            RelationshipDirection::Left => (to, from),
            RelationshipDirection::Both => {
                return Err(ExecError::Runtime(
                    "MultiwayJoin v0: undirected edges not supported".into(),
                ));
            }
        };
        if snapshot.edge_type_has_parallel_rows(et) {
            // One choice per parallel relationship of the pair.
            for edge in snapshot
                .lookup_edge_instances_topology(et, src, dst)
                .await?
            {
                found.push((et.as_str(), src, dst, edge.ordinal));
            }
        } else if snapshot.contains_edge_via_sst(et, src, dst).await? {
            found.push((et.as_str(), src, dst, 0));
        }
    }
    Ok(found)
}

/// Ways to pick one edge per constraint from `choices` such that every
/// `distinct` pair picks two different edges. `picked` holds the choices
/// made for the constraints before `picked.len()`.
fn count_distinct_choices<'t>(
    choices: &[Vec<(&'t str, NodeId, NodeId, u32)>],
    distinct: &[(usize, usize)],
    picked: &mut Vec<(&'t str, NodeId, NodeId, u32)>,
) -> usize {
    let i = picked.len();
    if i == choices.len() {
        return 1;
    }
    let mut total = 0;
    for &edge in &choices[i] {
        let clashes = distinct.iter().any(|&(a, b)| {
            let other = if a == i {
                b
            } else if b == i {
                a
            } else {
                return false;
            };
            other < i && picked[other] == edge
        });
        if !clashes {
            picked.push(edge);
            total += count_distinct_choices(choices, distinct, picked);
            picked.pop();
        }
    }
    total
}

/// Translate the Cypher-side `RelationshipDirection` carried by an
/// `EdgeConstraint` into the storage-side `EdgeDirection` that
/// `Snapshot::sorted_partners` expects.
///
/// `bound_is_from = true` means the variable already bound at this
/// step matches the constraint's `from_idx`; the partner we want is
/// at `to_idx`. The conversion table:
///
/// | constraint dir | bound = from | bound = to |
/// |:-:|:-:|:-:|
/// | `Right` (`from -> to`) | `Forward` | `Inverse` |
/// | `Left`  (`from <- to`) | `Inverse` | `Forward` |
/// | `Both`                 | error in v0 |
fn relationship_to_edge_direction(
    dir: RelationshipDirection,
    bound_is_from: bool,
) -> Result<EdgeDirection, ExecError> {
    match (dir, bound_is_from) {
        (RelationshipDirection::Right, true) => Ok(EdgeDirection::Forward),
        (RelationshipDirection::Right, false) => Ok(EdgeDirection::Inverse),
        (RelationshipDirection::Left, true) => Ok(EdgeDirection::Inverse),
        (RelationshipDirection::Left, false) => Ok(EdgeDirection::Forward),
        (RelationshipDirection::Both, _) => Err(ExecError::Runtime(
            "MultiwayJoin v0: undirected edges (`-[]-`) are not supported; \
             cycle detection pass should canonicalise to Right or Left"
                .to_string(),
        )),
    }
}

// Cross product of two factorised sets. RFC-017 §3.2.2.
//
// For each (left_leaf, right_leaf) pair we materialise the right chain
// into a flat row of bindings, then push one "bridge" `FactorNode`
// under `left_leaf` carrying those bindings as slots. The left chain
// stays fully factorised; only the right side is flattened-per-pair.
//
// This is the bridge variant from RFC-017 §3.2.2 (vs. `splice_under`
// which would re-parent the entire right arena once and break per-pair
// independence). Bridge keeps the arena topologically simple — every
// chain still has one parent — at the cost of materialising the right
// row once per output leaf.
fn cross_product_factor(
    left: FactorRowSet,
    right: FactorRowSet,
) -> Result<FactorRowSet, ExecError> {
    if left.leaves.is_empty() || right.leaves.is_empty() {
        return Ok(FactorRowSet {
            arena: left.arena,
            leaves: Vec::new(),
        });
    }
    // Pre-check the multiplicative size before building, mirroring the flat
    // path, so a runaway cross product aborts instead of allocating first.
    crate::exec::limits::check_row_cap(left.leaves.len().saturating_mul(right.leaves.len()))?;
    // Same for the working-memory budget (#203): every left leaf gets one
    // bridge node per right leaf carrying a copy of that leaf's chain.
    if crate::exec::memory::memory_scoped() {
        let right_chains = right
            .leaves
            .iter()
            .map(|&r| crate::exec::memory::estimate_factor_chain_bytes(&right.arena, r))
            .fold(0usize, usize::saturating_add);
        let pairs = left.leaves.len().saturating_mul(right.leaves.len());
        crate::exec::memory::check_transient(
            right_chains
                .saturating_mul(left.leaves.len())
                .saturating_add(pairs.saturating_mul(std::mem::size_of::<FactorIdx>())),
        )?;
    }
    let FactorRowSet {
        mut arena,
        leaves: left_leaves,
    } = left;

    // Fallible and bounded, as in the flat product: reserving `|L| x |R|`
    // up front aborted the process when the allocation was refused.
    let total = left_leaves
        .len()
        .checked_mul(right.leaves.len())
        .ok_or_else(|| {
            cross_product_too_large(left_leaves.len(), right.leaves.len(), usize::MAX)
        })?;
    let mut out_leaves: Vec<FactorIdx> = Vec::new();
    out_leaves
        .try_reserve_exact(total.min(METER_STRIDE))
        .map_err(|_| cross_product_too_large(left_leaves.len(), right.leaves.len(), total))?;
    // Same in-loop deadline / cancel probe as the flat product.
    let mut guard = crate::exec::limits::DeadlineProbe::new();
    for &l in &left_leaves {
        for &r in &right.leaves {
            guard.tick()?;
            if out_leaves.len() == out_leaves.capacity() {
                let grow = out_leaves.len().min(total - out_leaves.len()).max(1);
                out_leaves.try_reserve(grow).map_err(|_| {
                    cross_product_too_large(left_leaves.len(), right.leaves.len(), total)
                })?;
            }
            let r_row = right.arena.materialize(r, None);
            let mut slots: Vec<Slot> = Vec::with_capacity(r_row.bindings.len());
            for (name, value) in r_row.bindings {
                // Skip names the left chain already binds — Cypher
                // cross-products only arise between disconnected pattern
                // parts, so the intersection should be empty, but be
                // defensive: `arena.lookup_binding` already returns the
                // ancestor value and shadowing would silently drop the
                // duplicate, so dropping here just avoids arena bloat.
                if arena.lookup_binding(l, &name).is_some() {
                    continue;
                }
                slots.push(Slot::new(Arc::from(name.as_str()), value));
            }
            out_leaves.push(arena.push(l, slots));
        }
    }
    Ok(FactorRowSet {
        arena,
        leaves: out_leaves,
    })
}

// Hash join: build side materialises to flat (the hash table requires
// indexable rows), probe side stays factorised. Per (probe_leaf,
// matched_build_row) we push one bridge FactorNode under `probe_leaf`
// with build's bindings as slots. RFC-017 §3.2.3.
//
// Residual predicate is evaluated on the materialised combined row;
// failing rows leave an orphan node in the arena (harmless — never
// referenced again) but do not appear in `out_leaves`.
#[allow(clippy::too_many_arguments)]
async fn hash_join_factor(
    build_plan: &LogicalPlan,
    probe_plan: &LogicalPlan,
    on: &[crate::plan::logical::JoinKey],
    residual: Option<&Expression>,
    snapshot: &Snapshot<'_>,
    params: &Params,
    outer: Option<&Row>,
    routing: &PlanRouting,
) -> Result<FactorRowSet, ExecError> {
    // Build phase: execute factor, materialise, hash by build_side key.
    let build_set =
        execute_factor_inner_with_routing(build_plan, snapshot, params, outer, routing).await?;
    crate::exec::limits::check_row_cap(build_set.cardinality())?;
    let build_rows = materialize_metered(build_set)?;
    let mut table: std::collections::HashMap<Vec<String>, Vec<Row>> =
        std::collections::HashMap::new();
    // Same in-loop deadline / cancel probes as the flat join.
    let mut guard = crate::exec::limits::DeadlineProbe::new();
    for row in build_rows {
        guard.tick()?;
        let mut key = Vec::with_capacity(on.len());
        let mut has_null = false;
        for jk in on {
            let v = evaluate(&jk.build_side, &row, params)?;
            if matches!(v, RuntimeValue::Null) {
                has_null = true;
                break;
            }
            key.push(fingerprint_value(&v));
        }
        if has_null {
            continue;
        }
        table.entry(key).or_default().push(row);
    }

    // Probe phase: stream factor, look up, emit per matched build row.
    let probe_set =
        execute_factor_inner_with_routing(probe_plan, snapshot, params, outer, routing).await?;
    let FactorRowSet {
        mut arena,
        leaves: probe_leaves,
    } = probe_set;
    let mut out_leaves = Vec::new();
    // One probe leaf can join many build rows, each a new bridge node
    // carrying a copy of the build row: meter them as the flat join does
    // its joined rows (#203).
    let mut meter = crate::exec::memory::GrowthMeter::new();
    for probe_leaf in probe_leaves {
        guard.tick()?;
        let probe_row = arena.materialize(probe_leaf, None);
        let mut key = Vec::with_capacity(on.len());
        let mut has_null = false;
        for jk in on {
            let v = evaluate(&jk.probe_side, &probe_row, params)?;
            if matches!(v, RuntimeValue::Null) {
                has_null = true;
                break;
            }
            key.push(fingerprint_value(&v));
        }
        if has_null {
            continue;
        }
        if let Some(matches) = table.get(&key) {
            for brow in matches {
                guard.tick()?;
                let mut slots: Vec<Slot> = Vec::with_capacity(brow.bindings.len());
                for (name, value) in &brow.bindings {
                    if arena.lookup_binding(probe_leaf, name).is_some() {
                        continue;
                    }
                    slots.push(Slot::new(Arc::from(name.as_str()), value.clone()));
                }
                if meter.active() {
                    meter.add(crate::exec::memory::estimate_factor_slots_bytes(&slots))?;
                }
                let new_idx = arena.push(probe_leaf, slots);
                if let Some(res) = residual {
                    let combined = arena.materialize(new_idx, None);
                    if let RuntimeValue::Bool(true) = evaluate(res, &combined, params)? {
                        out_leaves.push(new_idx);
                    }
                // else: orphan node; arena holds it but we don't expose
                // a leaf to it. Acceptable for v0 — would matter only
                // for memory-bound queries that exercise this path
                // intensively.
                } else {
                    out_leaves.push(new_idx);
                }
            }
        }
    }
    Ok(FactorRowSet {
        arena,
        leaves: out_leaves,
    })
}

// Hash semi-join: outer survives, inner is a set lookup. No bindings
// flow from inner to outer (asymmetric — RFC-016 documented the no-swap
// rule). Implementation mirrors the flat path: build inner key_set
// (plus residual_index if residual present), probe outer, retain by the
// (matched XOR negated) truth table. No new FactorNodes added — just
// `leaves` filtering. RFC-017 §3.2.3.
#[allow(clippy::too_many_arguments)]
async fn hash_semi_join_factor(
    outer_plan: &LogicalPlan,
    inner_plan: &LogicalPlan,
    on: &[crate::plan::logical::JoinKey],
    negated: bool,
    residual: Option<&Expression>,
    snapshot: &Snapshot<'_>,
    params: &Params,
    outer: Option<&Row>,
    routing: &PlanRouting,
) -> Result<FactorRowSet, ExecError> {
    // Build inner: factor → materialise → hash by build_side.
    let inner_set =
        execute_factor_inner_with_routing(inner_plan, snapshot, params, outer, routing).await?;
    crate::exec::limits::check_row_cap(inner_set.cardinality())?;
    let inner_rows = materialize_metered(inner_set)?;
    let mut key_set: std::collections::HashSet<Vec<String>> = std::collections::HashSet::new();
    let mut residual_index: std::collections::HashMap<Vec<String>, Vec<Row>> =
        std::collections::HashMap::new();
    let mut guard = crate::exec::limits::DeadlineProbe::new();
    for row in inner_rows {
        guard.tick()?;
        let mut key = Vec::with_capacity(on.len());
        let mut has_null = false;
        for jk in on {
            let v = evaluate(&jk.build_side, &row, params)?;
            if matches!(v, RuntimeValue::Null) {
                has_null = true;
                break;
            }
            key.push(fingerprint_value(&v));
        }
        if has_null {
            continue;
        }
        if residual.is_some() {
            residual_index.entry(key.clone()).or_default().push(row);
        }
        key_set.insert(key);
    }

    // Probe outer: factor stream, retain leaf iff truth table says so.
    let outer_set =
        execute_factor_inner_with_routing(outer_plan, snapshot, params, outer, routing).await?;
    let FactorRowSet {
        arena,
        leaves: outer_leaves,
    } = outer_set;
    let mut out_leaves = Vec::with_capacity(outer_leaves.len());
    for outer_leaf in outer_leaves {
        guard.tick()?;
        let outer_row = arena.materialize(outer_leaf, None);
        let mut key = Vec::with_capacity(on.len());
        let mut has_null = false;
        for jk in on {
            let v = evaluate(&jk.probe_side, &outer_row, params)?;
            if matches!(v, RuntimeValue::Null) {
                has_null = true;
                break;
            }
            key.push(fingerprint_value(&v));
        }
        let matched = if has_null {
            false
        } else if let Some(res) = residual {
            match residual_index.get(&key) {
                Some(irows) => {
                    let mut any = false;
                    for irow in irows {
                        guard.tick()?;
                        let mut combined = irow.clone();
                        for (k, v) in &outer_row.bindings {
                            combined.bindings.insert(k.clone(), v.clone());
                        }
                        if let RuntimeValue::Bool(true) = evaluate(res, &combined, params)? {
                            any = true;
                            break;
                        }
                    }
                    any
                }
                None => false,
            }
        } else {
            key_set.contains(&key)
        };
        let keep = if negated { !matched } else { matched };
        if keep {
            out_leaves.push(outer_leaf);
        }
    }
    Ok(FactorRowSet {
        arena,
        leaves: out_leaves,
    })
}

// Helper: collect the set of variable bindings an Expression
// reads, so factor sinks can build a "thin" row carrying only those
// bindings instead of materialising the full chain per leaf.
//
// Conservative: any expression form that closes over its own pattern
// (Exists, ListComprehension, PatternComprehension) contributes nothing
// — these forms are handled by the SemiApply / PatternList branches in
// `execute_factor_inner`, not by the sink. `Star` and `Parameter` and
// `Literal` similarly read no host binding.
pub(crate) fn collect_referenced_variables(expr: &Expression, out: &mut BTreeSet<String>) {
    use crate::parser::ExpressionKind;
    match &expr.kind {
        ExpressionKind::Variable(ident) => {
            out.insert(ident.name.to_string());
        }
        ExpressionKind::Property(pa) => {
            collect_referenced_variables(&pa.target, out);
        }
        ExpressionKind::Index { target, index } => {
            collect_referenced_variables(target, out);
            collect_referenced_variables(index, out);
        }
        ExpressionKind::Range { target, from, to } => {
            collect_referenced_variables(target, out);
            if let Some(e) = from {
                collect_referenced_variables(e, out);
            }
            if let Some(e) = to {
                collect_referenced_variables(e, out);
            }
        }
        ExpressionKind::Unary { expr, .. } => collect_referenced_variables(expr, out),
        ExpressionKind::Binary { left, right, .. } => {
            collect_referenced_variables(left, out);
            collect_referenced_variables(right, out);
        }
        ExpressionKind::In { item, list } => {
            collect_referenced_variables(item, out);
            collect_referenced_variables(list, out);
        }
        ExpressionKind::StringTest {
            target, pattern, ..
        } => {
            collect_referenced_variables(target, out);
            collect_referenced_variables(pattern, out);
        }
        ExpressionKind::IsNull { expr, .. } => collect_referenced_variables(expr, out),
        ExpressionKind::FunctionCall { args, .. } => {
            for arg in args {
                collect_referenced_variables(arg, out);
            }
        }
        ExpressionKind::Case {
            scrutinee,
            branches,
            otherwise,
        } => {
            if let Some(s) = scrutinee {
                collect_referenced_variables(s, out);
            }
            for b in branches {
                collect_referenced_variables(&b.when, out);
                collect_referenced_variables(&b.then, out);
            }
            if let Some(o) = otherwise {
                collect_referenced_variables(o, out);
            }
        }
        ExpressionKind::List(items) => {
            for e in items {
                collect_referenced_variables(e, out);
            }
        }
        ExpressionKind::Map(map) => {
            for (_k, v) in &map.entries {
                collect_referenced_variables(v, out);
            }
        }
        // reduce() is evaluated by the plain expression engine (never routed
        // to a pattern branch), so the sink must carry everything its init,
        // list, and body read. The local accumulator/variable are shadowed
        // per element; collecting a same-named host binding over-collects,
        // which is the safe direction for a thin row.
        ExpressionKind::Reduce(r) => {
            collect_referenced_variables(&r.init, out);
            collect_referenced_variables(&r.list, out);
            collect_referenced_variables(&r.expression, out);
        }
        // `any`/`all`/`none`/`single` and a list comprehension are plain list
        // operations over a HOST binding, evaluated by the expression engine —
        // not closed pattern forms. Grouping them with `Exists` meant
        // `WHERE any(x IN t.tags WHERE x = 'a')` never registered `t`, so the
        // Expand bound it as an id-only stub with no properties, `t.tags` read
        // as null, and the predicate silently matched nothing.
        //
        // The local element variable shadows any same-named host binding, so
        // collecting it over-collects — the safe direction for a thin row, and
        // the same trade `reduce()` above already makes.
        ExpressionKind::Quantifier(q) => {
            collect_referenced_variables(&q.list, out);
            collect_referenced_variables(&q.predicate, out);
        }
        ExpressionKind::ListComprehension(lc) => {
            collect_referenced_variables(&lc.list, out);
            if let Some(p) = &lc.predicate {
                collect_referenced_variables(p, out);
            }
            if let Some(p) = &lc.projection {
                collect_referenced_variables(p, out);
            }
        }
        // Closed pattern forms — the binding reads they perform live
        // inside their own sub-plan, not in the host expression.
        ExpressionKind::Exists(_)
        | ExpressionKind::ExistsSubquery(_)
        | ExpressionKind::Subquery(_)
        | ExpressionKind::PatternComprehension(_)
        | ExpressionKind::Literal(_)
        | ExpressionKind::Parameter(_)
        | ExpressionKind::Star => {}
    }
}

// ─────────────────── Plan-aware routing ─────────────────────
//
// RFC-018 §4 documented a properties caveat: with the slim CSR
// adjacency on, `EdgeView.properties` for SST-sourced edges comes back
// empty. The mitigation promised here is that the walker inspects the
// query plan; any `Expand` whose `rel_alias` is consumed as a whole value or
// through `r.prop` routes through the full-property SST path on a per-call-site
// basis. Identity-only uses (`DELETE r`) take the sparse SST path, while
// genuinely unreferenced aliases retain the topology-only CSR route.
//
// The analysis is a single visit at every public entry point. It
// reuses [`collect_referenced_variables`] for the per-expression work
// — `r.prop` already lands `r` in the set, which is exactly the
// invariant we need (whole-rel returns must also see populated
// properties, so they take the SST path too).
//
// The same reference set can eventually drive target-materialise skipping for
// chained Expands, but that optimisation is currently fenced off. EdgeTypeDef
// declares intended endpoint labels while low-level/raw writes do not enforce
// them, so the declaration is not proof that an adjacent live node carries the
// requested label. Every candidate retains its point lookup and label check.
#[derive(Debug, Default, Clone)]
pub(crate) struct PlanRouting {
    referenced_aliases: BTreeSet<String>,
    /// Aliases whose full value (including a relationship's property map) is
    /// consumed downstream. This intentionally excludes a bare `DELETE r`:
    /// deleting a relationship only needs its `(type, src, dst)` identity.
    value_referenced_aliases: BTreeSet<String>,
    /// Aliases every one of whose references reads only the node's
    /// IDENTITY, never a property, a label or the whole value. Such a target
    /// can be bound as an id-only stub even though it IS referenced.
    identity_only_aliases: BTreeSet<String>,
    /// Aliases whose labels a later Expand reads off the ROW: the SOURCE of
    /// a zero-length variable-length pattern (`*0..n`), which decides whether
    /// the source itself is a result, and the TARGET of a labelled
    /// back-reference, which checks the bound node against its labels. An
    /// id-only stub carries only the labels its own Expand asked for, not the
    /// node's real set. A node labelled `:T:U` bound by `->(t:T)` would
    /// therefore fail `-[:S*0..2]->(u:U)` at zero hops, and `->(p)` followed
    /// by `MATCH (c)-->(p:Person)` would fail the label check, silently losing
    /// the row. These aliases must be materialised.
    row_label_aliases: BTreeSet<String>,
    /// A node-mutating write invalidates the committed property cache at
    /// commit. Correlated indexed reads in such a statement must therefore
    /// use the writer-private transactional postings map so a sequence of
    /// one-row auto-commits does not re-scan the growing memtable each time.
    /// Edge-only DELETE/CREATE plans keep this false and retain SST-sidecar
    /// point reads for sparse sweeps.
    transactional_property_reads: bool,
    /// Variables that are the bare list of exactly one UNWIND and are read
    /// nowhere else in the statement, which returns only what its final
    /// projection names. That UNWIND may move the list out of each input row
    /// instead of copying it onto every element's row: a 20,000-item list
    /// would otherwise be copied 20,000 times.
    dead_unwind_sources: BTreeSet<String>,
    // 3.6 r
    /// Per UNWIND node (keyed by its address in the analysed plan): the
    /// bindings anything above it reads. The UNWIND drops every other binding
    /// before copying its row onto each element, so a list (or node) that
    /// nothing downstream reads is not copied once per element. Absent when
    /// the UNWIND sits under an operator that needs the whole row (DISTINCT,
    /// joins, Expand, subqueries, writes) or under a root that returns
    /// whatever its rows bind.
    unwind_keep: HashMap<usize, BTreeSet<String>>,
    /// Per node alias, the properties the statement reads (`None` = all),
    /// from the projection-pushdown analysis
    /// (`projection_pushdown::required_node_properties`). Expand targets and
    /// id / property lookups bind only those.
    node_projection: std::collections::BTreeMap<String, Option<BTreeSet<String>>>,
    /// 3.7: path bindings the statement reads only through `length()`
    /// (`exec::path_length`): their hops read topology, not properties.
    length_only_paths: BTreeSet<String>,
}

impl PlanRouting {
    pub(crate) fn analyze(plan: &LogicalPlan) -> Self {
        let mut refs: BTreeSet<String> = BTreeSet::new();
        collect_plan_referenced_variables(plan, &mut refs);
        let mut value_refs: BTreeSet<String> = BTreeSet::new();
        collect_plan_value_referenced_variables(plan, &mut value_refs);
        let mut row_label_aliases: BTreeSet<String> = BTreeSet::new();
        collect_row_label_aliases(plan, &mut row_label_aliases);
        let identity_only_aliases = collect_identity_only_aliases(plan, &refs);
        Self {
            identity_only_aliases,
            referenced_aliases: refs,
            value_referenced_aliases: value_refs,
            row_label_aliases,
            transactional_property_reads: plan_requires_transactional_property_reads(plan),
            dead_unwind_sources: collect_dead_unwind_sources(plan),
            unwind_keep: collect_unwind_keep(plan),
            node_projection: if crate::exec::graph_routes::enabled(
                crate::exec::graph_routes::Switch::TargetProjection,
            ) {
                crate::optimize::projection_pushdown::required_node_properties(plan)
            } else {
                std::collections::BTreeMap::new()
            },
            length_only_paths: crate::exec::path_length::length_only_paths(plan),
        }
    }

    // 3.6 ftrav
    /// This routing with `alias` bound as an id-only expansion stub, for a
    /// paged expansion that hydrates only its page (`exec::rel_page`).
    /// `None` when the alias already takes the stub (nothing to save) or a
    /// later operator reads its labels off the row (a stub carries only the
    /// labels its Expand asked for).
    pub(crate) fn with_stub_target(&self, alias: &str) -> Option<PlanRouting> {
        let already_stub =
            !self.referenced_aliases.contains(alias) || self.identity_only_aliases.contains(alias);
        if already_stub || self.row_label_aliases.contains(alias) {
            return None;
        }
        let mut routing = self.clone();
        routing.identity_only_aliases.insert(alias.to_string());
        Some(routing)
    }

    /// Whether a later operator reads `alias`'s labels off the row (see
    /// `row_label_aliases`).
    pub(crate) fn reads_row_labels(&self, alias: &str) -> bool {
        self.row_label_aliases.contains(alias)
    }

    /// 3.7: the bindings the rows of the Expand or Apply node `plan` must
    /// keep: what the operators above read (same liveness pass as
    /// `unwind_keep`; `NAMIDB_CARRY_LIVENESS=0` turns it off).
    pub(crate) fn carry_keep(&self, plan: &LogicalPlan) -> Option<&BTreeSet<String>> {
        if self.unwind_keep.is_empty() {
            return None;
        }
        match plan {
            LogicalPlan::Expand { .. } | LogicalPlan::Apply { .. } => {
                self.unwind_keep.get(&(plan as *const LogicalPlan as usize))
            }
            _ => None,
        }
    }

    /// The bindings the UNWIND node `plan` must keep (see `unwind_keep`).
    fn unwind_keep(&self, plan: &LogicalPlan) -> Option<&BTreeSet<String>> {
        if self.unwind_keep.is_empty() {
            return None;
        }
        self.unwind_keep.get(&(plan as *const LogicalPlan as usize))
    }

    /// The properties to keep on a node bound to `alias`, or `None` to keep
    /// all of them: a path binding owns whole nodes, and an alias the
    /// analysis did not see, or saw used whole, keeps everything.
    pub(crate) fn target_projection(
        &self,
        alias: &str,
        path_binding: Option<&str>,
    ) -> Option<&BTreeSet<String>> {
        if path_binding.is_some() {
            return None;
        }
        self.node_projection.get(alias)?.as_ref()
    }

    /// Whether the UNWIND over the bare variable `name` is its last reader
    /// (see `dead_unwind_sources`).
    fn unwind_consumes(&self, name: &str) -> bool {
        self.dead_unwind_sources.contains(name)
    }

    pub(crate) fn transactional_property_reads(&self) -> bool {
        self.transactional_property_reads
    }

    pub(crate) fn edge_read_mode(
        &self,
        rel_alias: Option<&str>,
        path_binding: Option<&str>,
    ) -> EdgeReadMode {
        // A path value owns its relationship values. Even when the explicit
        // relationship alias is not returned, `RETURN p` must observe the
        // persisted property maps rather than a slim CSR projection. A path
        // read only through `length()` (3.7) never shows them.
        if path_binding.is_some_and(|p| !self.length_only_paths.contains(p)) {
            return EdgeReadMode::Properties;
        }
        let Some(alias) = rel_alias else {
            return EdgeReadMode::Topology;
        };
        if self.value_referenced_aliases.contains(alias) {
            EdgeReadMode::Properties
        } else if self.referenced_aliases.contains(alias) {
            // The only reference deliberately absent from value refs is a
            // bare DELETE target. Keep it source-keyed and sparse instead of
            // rebuilding the manifest-versioned whole-type CSR.
            EdgeReadMode::SparseIdentity
        } else {
            EdgeReadMode::Topology
        }
    }
}

fn plan_requires_transactional_property_reads(plan: &LogicalPlan) -> bool {
    use crate::plan::logical::CreateElement;

    let mutating_here = match plan {
        LogicalPlan::Set { input, items } => {
            let (relationship_aliases, node_aliases) = plan_value_alias_kinds(input);
            set_ops_may_mutate_node(items, &relationship_aliases, &node_aliases)
        }
        LogicalPlan::Remove { input, items } => {
            let (relationship_aliases, node_aliases) = plan_value_alias_kinds(input);
            remove_ops_may_mutate_node(items, &relationship_aliases, &node_aliases)
        }
        LogicalPlan::Merge {
            input,
            pattern,
            on_match_sets,
            on_create_sets,
        } => {
            let (mut relationship_aliases, mut node_aliases) = plan_value_alias_kinds(input);
            let mut creates_node = false;
            for element in pattern {
                match element {
                    CreateElement::Node { alias, .. } => {
                        creates_node = true;
                        node_aliases.insert(alias.clone());
                    }
                    CreateElement::Rel {
                        alias,
                        source_alias,
                        target_alias,
                        ..
                    } => {
                        if let Some(alias) = alias {
                            relationship_aliases.insert(alias.clone());
                        }
                        // Relationship endpoints are proven node bindings even
                        // when the input shape did not materialise them through
                        // a NodeScan/NodeByPropertyValue operator.
                        node_aliases.insert(source_alias.clone());
                        node_aliases.insert(target_alias.clone());
                    }
                }
            }
            creates_node
                || set_ops_may_mutate_node(on_match_sets, &relationship_aliases, &node_aliases)
                || set_ops_may_mutate_node(on_create_sets, &relationship_aliases, &node_aliases)
        }
        LogicalPlan::Create { elements, .. } => elements
            .iter()
            .any(|element| matches!(element, CreateElement::Node { .. })),
        LogicalPlan::Delete {
            input,
            targets,
            detach,
        } => {
            // A proven bare relationship DELETE is the legal-loader sweep hot
            // path and does not invalidate node-property caches. DETACH or an
            // unknown/non-relationship target is conservatively node-mutating:
            // node tombstones reset committed property caches at commit.
            let mut relationship_aliases = BTreeSet::new();
            let mut node_aliases = BTreeSet::new();
            collect_plan_relationship_aliases(input, &mut relationship_aliases);
            collect_plan_node_aliases(input, &mut node_aliases);
            *detach
                || !targets.iter().all(|target| match &target.kind {
                    ExpressionKind::Variable(id) => {
                        relationship_aliases.contains(&id.name) && !node_aliases.contains(&id.name)
                    }
                    _ => false,
                })
        }
        _ => false,
    };
    mutating_here
        || plan
            .children()
            .iter()
            .any(|child| plan_requires_transactional_property_reads(child))
}

fn plan_value_alias_kinds(plan: &LogicalPlan) -> (BTreeSet<String>, BTreeSet<String>) {
    let mut relationship_aliases = BTreeSet::new();
    let mut node_aliases = BTreeSet::new();
    collect_plan_relationship_aliases(plan, &mut relationship_aliases);
    collect_plan_node_aliases(plan, &mut node_aliases);
    (relationship_aliases, node_aliases)
}

fn alias_is_proven_relationship(
    alias: &str,
    relationship_aliases: &BTreeSet<String>,
    node_aliases: &BTreeSet<String>,
) -> bool {
    relationship_aliases.contains(alias) && !node_aliases.contains(alias)
}

fn set_ops_may_mutate_node(
    items: &[crate::plan::logical::SetOp],
    relationship_aliases: &BTreeSet<String>,
    node_aliases: &BTreeSet<String>,
) -> bool {
    use crate::plan::logical::SetOp;

    items.iter().any(|item| match item {
        SetOp::Labels { .. } => true,
        SetOp::Property { target_alias, .. }
        | SetOp::Replace { target_alias, .. }
        | SetOp::Merge { target_alias, .. } => {
            !alias_is_proven_relationship(target_alias, relationship_aliases, node_aliases)
        }
    })
}

fn remove_ops_may_mutate_node(
    items: &[crate::plan::logical::RemoveOp],
    relationship_aliases: &BTreeSet<String>,
    node_aliases: &BTreeSet<String>,
) -> bool {
    use crate::plan::logical::RemoveOp;

    items.iter().any(|item| match item {
        RemoveOp::Labels { .. } => true,
        RemoveOp::Property { target_alias, .. } => {
            !alias_is_proven_relationship(target_alias, relationship_aliases, node_aliases)
        }
    })
}

fn collect_plan_relationship_aliases(plan: &LogicalPlan, out: &mut BTreeSet<String>) {
    use crate::plan::logical::CreateElement;

    match plan {
        LogicalPlan::Expand {
            rel_alias: Some(alias),
            ..
        } => {
            out.insert(alias.clone());
        }
        LogicalPlan::Create { elements, .. } => {
            for element in elements {
                if let CreateElement::Rel {
                    alias: Some(alias), ..
                } = element
                {
                    out.insert(alias.clone());
                }
            }
        }
        LogicalPlan::Merge { pattern, .. } => {
            for element in pattern {
                if let CreateElement::Rel {
                    alias: Some(alias), ..
                } = element
                {
                    out.insert(alias.clone());
                }
            }
        }
        _ => {}
    }
    for child in plan.children() {
        collect_plan_relationship_aliases(child, out);
    }
}

fn collect_plan_node_aliases(plan: &LogicalPlan, out: &mut BTreeSet<String>) {
    use crate::plan::logical::CreateElement;

    match plan {
        LogicalPlan::NodeScan { alias, .. }
        | LogicalPlan::NodeById { alias, .. }
        | LogicalPlan::NodeByPropertyValue { alias, .. }
        | LogicalPlan::VectorSearch { alias, .. } => {
            out.insert(alias.clone());
        }
        LogicalPlan::Expand { target_alias, .. } => {
            out.insert(target_alias.clone());
        }
        LogicalPlan::MultiwayJoin { vars, .. } => {
            out.extend(vars.iter().map(|binding| binding.alias.clone()));
        }
        LogicalPlan::Create { elements, .. } => {
            for element in elements {
                match element {
                    CreateElement::Node { alias, .. } => {
                        out.insert(alias.clone());
                    }
                    CreateElement::Rel {
                        source_alias,
                        target_alias,
                        ..
                    } => {
                        out.insert(source_alias.clone());
                        out.insert(target_alias.clone());
                    }
                }
            }
        }
        LogicalPlan::Merge { pattern, .. } => {
            for element in pattern {
                match element {
                    CreateElement::Node { alias, .. } => {
                        out.insert(alias.clone());
                    }
                    CreateElement::Rel {
                        source_alias,
                        target_alias,
                        ..
                    } => {
                        out.insert(source_alias.clone());
                        out.insert(target_alias.clone());
                    }
                }
            }
        }
        _ => {}
    }
    for child in plan.children() {
        collect_plan_node_aliases(child, out);
    }
}

pub(crate) fn collect_plan_referenced_variables(plan: &LogicalPlan, out: &mut BTreeSet<String>) {
    collect_plan_references(plan, out, true, false, false);
}

/// Same plan walk as [`collect_plan_referenced_variables`], except a bare
/// `DELETE <alias>` is treated as an identity-only use. Every other expression
/// remains conservative and requires the full value.
fn collect_plan_value_referenced_variables(plan: &LogicalPlan, out: &mut BTreeSet<String>) {
    collect_plan_references(plan, out, false, false, false);
}

/// `skip_bare_unwind_lists` leaves out the list of an UNWIND that is a bare
/// variable (`UNWIND xs AS x`), for the analysis that asks who else reads it.
fn collect_plan_references(
    plan: &LogicalPlan,
    out: &mut BTreeSet<String>,
    delete_needs_full_value: bool,
    skip_identity_counts: bool,
    skip_bare_unwind_lists: bool,
) {
    use crate::plan::logical::{AggregateExpr, CreateElement, RemoveOp};

    match plan {
        LogicalPlan::Filter { predicate, .. } => {
            collect_referenced_variables(predicate, out);
        }
        LogicalPlan::Project { items, .. } => {
            for it in items {
                // A projected `id(x)` reads only the identity, like the
                // identity-only counts below.
                if skip_identity_counts && identity_call_arg(&it.expression).is_some() {
                    continue;
                }
                collect_referenced_variables(&it.expression, out);
            }
        }
        LogicalPlan::TopN { keys, .. } => {
            for k in keys {
                collect_referenced_variables(&k.expression, out);
            }
        }
        LogicalPlan::Aggregate {
            group_by,
            aggregations,
            ..
        } => {
            for (e, _alias) in group_by {
                collect_referenced_variables(e, out);
            }
            for (_alias, agg) in aggregations {
                match agg {
                    // `count(x)` / `count(DISTINCT x)` / `count(id(x))` read
                    // only the node's IDENTITY, so under `skip_identity_counts`
                    // they contribute no VALUE reference. Split out of the
                    // shared arm below, which does read values.
                    AggregateExpr::Count { arg: Some(e), .. }
                        if skip_identity_counts && identity_only_count_arg(e).is_some() => {}
                    AggregateExpr::Count { arg: Some(e), .. }
                    | AggregateExpr::Sum { arg: e, .. }
                    | AggregateExpr::Avg { arg: e, .. }
                    | AggregateExpr::Min { arg: e }
                    | AggregateExpr::Max { arg: e }
                    | AggregateExpr::Stdev { arg: e, .. }
                    | AggregateExpr::Collect { arg: e, .. } => {
                        collect_referenced_variables(e, out);
                    }
                    AggregateExpr::Percentile {
                        arg, percentile, ..
                    } => {
                        collect_referenced_variables(arg, out);
                        collect_referenced_variables(percentile, out);
                    }
                    AggregateExpr::FirstBy { arg, keys } => {
                        collect_referenced_variables(arg, out);
                        for key in keys {
                            collect_referenced_variables(&key.expression, out);
                        }
                    }
                    AggregateExpr::Count { arg: None, .. } => {}
                }
            }
        }
        LogicalPlan::NodeById { id, .. } => {
            collect_referenced_variables(id, out);
        }
        LogicalPlan::NodeByPropertyValue { value, .. } => {
            collect_referenced_variables(value, out);
        }
        LogicalPlan::NodeByPropertyTuple { values, .. } => {
            for value in values {
                collect_referenced_variables(value, out);
            }
        }
        LogicalPlan::VectorSearch {
            query, post_filter, ..
        } => {
            collect_referenced_variables(query, out);
            if let Some(filter) = post_filter {
                collect_referenced_variables(filter, out);
            }
        }
        LogicalPlan::CallProcedure { args, .. } => {
            for a in args {
                collect_referenced_variables(a, out);
            }
        }
        LogicalPlan::Unwind { list, .. } => {
            let bare = matches!(list.kind, crate::parser::ExpressionKind::Variable(_));
            if !(skip_bare_unwind_lists && bare) {
                collect_referenced_variables(list, out);
            }
        }
        LogicalPlan::Foreach { list, .. } => {
            // The body (a child) is walked by the generic children() recursion
            // below; here we only add the list's outer references.
            collect_referenced_variables(list, out);
        }
        LogicalPlan::HashJoin { on, residual, .. } => {
            for k in on {
                collect_referenced_variables(&k.build_side, out);
                collect_referenced_variables(&k.probe_side, out);
            }
            if let Some(r) = residual {
                collect_referenced_variables(r, out);
            }
        }
        LogicalPlan::HashSemiJoin { on, residual, .. } => {
            for k in on {
                collect_referenced_variables(&k.build_side, out);
                collect_referenced_variables(&k.probe_side, out);
            }
            if let Some(r) = residual {
                collect_referenced_variables(r, out);
            }
        }
        LogicalPlan::PatternList { projection, .. } => {
            collect_referenced_variables(projection, out);
        }
        LogicalPlan::Create { elements, .. } => {
            for el in elements {
                match el {
                    CreateElement::Node { properties, .. }
                    | CreateElement::Rel { properties, .. } => {
                        for (_k, e) in properties {
                            collect_referenced_variables(e, out);
                        }
                    }
                }
            }
        }
        LogicalPlan::Merge {
            pattern,
            on_match_sets,
            on_create_sets,
            ..
        } => {
            for el in pattern {
                match el {
                    CreateElement::Node { properties, .. }
                    | CreateElement::Rel { properties, .. } => {
                        for (_k, e) in properties {
                            collect_referenced_variables(e, out);
                        }
                    }
                }
            }
            for s in on_match_sets.iter().chain(on_create_sets.iter()) {
                visit_set_op(s, out);
            }
        }
        LogicalPlan::Set { items, .. } => {
            for s in items {
                visit_set_op(s, out);
            }
        }
        LogicalPlan::Remove { items, .. } => {
            for r in items {
                match r {
                    RemoveOp::Property { target_alias, .. }
                    | RemoveOp::Labels { target_alias, .. } => {
                        out.insert(target_alias.clone());
                    }
                }
            }
        }
        LogicalPlan::Delete { targets, .. } => {
            for e in targets {
                if delete_needs_full_value
                    || !matches!(&e.kind, crate::parser::ExpressionKind::Variable(_))
                {
                    collect_referenced_variables(e, out);
                }
            }
        }
        LogicalPlan::Expand { .. }
        | LogicalPlan::DiscardResult { .. }
        | LogicalPlan::Distinct { .. }
        | LogicalPlan::Union { .. }
        | LogicalPlan::CrossProduct { .. }
        | LogicalPlan::SemiApply { .. }
        | LogicalPlan::Apply { .. }
        | LogicalPlan::NodeScan { .. }
        | LogicalPlan::Empty
        | LogicalPlan::Argument { .. }
        | LogicalPlan::MultiwayJoin { .. }
        | LogicalPlan::EdgeTypeCount { .. }
        | LogicalPlan::PathCount { .. } => {}
    }

    for child in plan.children() {
        collect_plan_references(
            child,
            out,
            delete_needs_full_value,
            skip_identity_counts,
            skip_bare_unwind_lists,
        );
    }
}

/// See `PlanRouting::dead_unwind_sources`. Conservative: a name used as the
/// bare list of more than one UNWIND, or read anywhere else (a projection,
/// `RETURN *` once lowered, a subquery import, a predicate, a write), stays
/// bound; so does everything when the result could carry bindings its final
/// projection does not name.
fn collect_dead_unwind_sources(plan: &LogicalPlan) -> BTreeSet<String> {
    use std::collections::BTreeMap;

    fn count_bare_sources(plan: &LogicalPlan, out: &mut BTreeMap<String, usize>) {
        if let LogicalPlan::Unwind { list, .. } = plan {
            if let crate::parser::ExpressionKind::Variable(ident) = &list.kind {
                *out.entry(ident.name.clone()).or_default() += 1;
            }
        }
        for child in plan.children() {
            count_bare_sources(child, out);
        }
    }
    // Rows reach the client only through a RETURN projection, an aggregate
    // or a write's discarded result; any other root hands back whatever its
    // rows bind.
    fn result_names_its_columns(plan: &LogicalPlan) -> bool {
        match plan {
            LogicalPlan::Project {
                discard_input_bindings: true,
                ..
            }
            | LogicalPlan::Aggregate { .. }
            | LogicalPlan::DiscardResult { .. } => true,
            LogicalPlan::TopN { input, .. }
            | LogicalPlan::Distinct { input }
            | LogicalPlan::Filter { input, .. } => result_names_its_columns(input),
            LogicalPlan::Union { left, right, .. } => {
                result_names_its_columns(left) && result_names_its_columns(right)
            }
            _ => false,
        }
    }
    if !result_names_its_columns(plan) {
        return BTreeSet::new();
    }
    let mut sources = BTreeMap::new();
    count_bare_sources(plan, &mut sources);
    if sources.is_empty() {
        return BTreeSet::new();
    }
    let mut read_elsewhere = BTreeSet::new();
    collect_plan_references(plan, &mut read_elsewhere, true, false, true);
    sources
        .into_iter()
        .filter(|(name, uses)| *uses == 1 && !read_elsewhere.contains(name))
        .map(|(name, _)| name)
        .collect()
}

/// Whether the statement rooted at `plan` returns only what its final
/// projection names: rows reach the client only through a RETURN projection,
/// an aggregate or a write's discarded result; any other root hands back
/// whatever its rows bind.
fn plan_result_names_its_columns(plan: &LogicalPlan) -> bool {
    match plan {
        LogicalPlan::Project {
            discard_input_bindings: true,
            ..
        }
        | LogicalPlan::Aggregate { .. }
        | LogicalPlan::DiscardResult { .. } => true,
        LogicalPlan::TopN { input, .. }
        | LogicalPlan::Distinct { input }
        | LogicalPlan::Filter { input, .. } => plan_result_names_its_columns(input),
        LogicalPlan::Union { left, right, .. } => {
            plan_result_names_its_columns(left) && plan_result_names_its_columns(right)
        }
        _ => false,
    }
}

/// See `PlanRouting::unwind_keep`. A top-down liveness pass: `live` is the
/// set of bindings read above the current operator (`None` = everything).
/// Only order- and multiplicity-preserving operators that read named
/// bindings propagate a set; every other operator hands its children `None`,
/// so the analysis is conservative by construction.
fn collect_unwind_keep(plan: &LogicalPlan) -> HashMap<usize, BTreeSet<String>> {
    fn read(expr: &Expression, live: &mut Option<BTreeSet<String>>) {
        let Some(set) = live else {
            return;
        };
        let mut names = Vec::new();
        if crate::exec::expr::collect_free_names(expr, &mut names) {
            set.extend(names.into_iter().map(str::to_string));
        } else {
            *live = None;
        }
    }
    fn aggregate_reads(agg: &AggregateExpr, live: &mut Option<BTreeSet<String>>) {
        match agg {
            AggregateExpr::Count { arg, .. } => {
                if let Some(arg) = arg {
                    read(arg, live);
                }
            }
            AggregateExpr::Sum { arg, .. }
            | AggregateExpr::Avg { arg, .. }
            | AggregateExpr::Min { arg }
            | AggregateExpr::Max { arg }
            | AggregateExpr::Collect { arg, .. }
            | AggregateExpr::Stdev { arg, .. } => read(arg, live),
            AggregateExpr::Percentile {
                arg, percentile, ..
            } => {
                read(arg, live);
                read(percentile, live);
            }
            AggregateExpr::FirstBy { arg, keys } => {
                read(arg, live);
                for key in keys {
                    read(&key.expression, live);
                }
            }
        }
    }
    fn walk(
        plan: &LogicalPlan,
        live: Option<BTreeSet<String>>,
        out: &mut HashMap<usize, BTreeSet<String>>,
    ) {
        match plan {
            LogicalPlan::Project {
                input,
                items,
                distinct,
                discard_input_bindings,
            } => {
                // DISTINCT over the whole row compares every input binding.
                let mut child = if *distinct && !*discard_input_bindings {
                    None
                } else if *discard_input_bindings {
                    Some(BTreeSet::new())
                } else {
                    live
                };
                for item in items {
                    read(&item.expression, &mut child);
                }
                walk(input, child, out);
            }
            LogicalPlan::Aggregate {
                input,
                group_by,
                aggregations,
            } => {
                let mut child = Some(BTreeSet::new());
                for (expr, _) in group_by {
                    read(expr, &mut child);
                }
                for (_, agg) in aggregations {
                    aggregate_reads(agg, &mut child);
                }
                walk(input, child, out);
            }
            LogicalPlan::Filter { input, predicate } => {
                let mut child = live;
                read(predicate, &mut child);
                walk(input, child, out);
            }
            LogicalPlan::TopN { input, keys, .. } => {
                let mut child = live;
                for key in keys {
                    read(&key.expression, &mut child);
                }
                walk(input, child, out);
            }
            LogicalPlan::Unwind { input, list, alias } => {
                if let Some(keep) = &live {
                    out.insert(plan as *const LogicalPlan as usize, keep.clone());
                }
                let mut child = live.map(|mut set| {
                    set.remove(alias);
                    set
                });
                read(list, &mut child);
                walk(input, child, out);
            }
            LogicalPlan::Union {
                left,
                right,
                all: true,
            } => {
                walk(left, live.clone(), out);
                walk(right, live, out);
            }
            // 3.7: `[NOT] EXISTS` keeps or drops its input rows whole; the
            // input must also keep what the subplan imports from each row.
            LogicalPlan::SemiApply { input, subplan, .. } => {
                let imports = crate::exec::subquery_memo::imported_bindings(subplan);
                let child = match (live, imports) {
                    (Some(mut set), Some(imports)) => {
                        set.extend(imports);
                        Some(set)
                    }
                    _ => None,
                };
                walk(input, child, out);
                walk(subplan, None, out);
            }
            // 3.7: a hop adds its target (and relationship) to each row and
            // passes every other binding through; it reads its source, a
            // bound target, a re-used relationship and the relationships it
            // must differ from. Its rows keep what is live above plus those.
            LogicalPlan::Expand {
                input,
                source,
                rel_alias,
                target_alias,
                shortest: crate::plan::ShortestMode::None,
                path_binding: None,
                unique_rels,
                ..
            } if crate::exec::apply_join::carry_enabled() => {
                let child = live.map(|mut set| {
                    set.insert(source.clone());
                    set.insert(target_alias.clone());
                    if let Some(rel) = rel_alias {
                        set.insert(rel.clone());
                    }
                    set.extend(unique_rels.iter().cloned());
                    set
                });
                if let Some(keep) = &child {
                    out.insert(plan as *const LogicalPlan as usize, keep.clone());
                }
                walk(input, child, out);
            }
            // 3.7: a correlated subquery adds its subplan's bindings to each
            // input row; the input must also keep what the subplan imports.
            // Its output rows keep what is live above.
            LogicalPlan::Apply { input, subplan, .. }
                if crate::exec::apply_join::carry_enabled() =>
            {
                if let Some(keep) = &live {
                    out.insert(plan as *const LogicalPlan as usize, keep.clone());
                }
                let imports = crate::exec::subquery_memo::imported_bindings(subplan);
                let child = match (live, imports) {
                    (Some(mut set), Some(imports)) => {
                        set.extend(imports);
                        Some(set)
                    }
                    _ => None,
                };
                walk(input, child, out);
                walk(subplan, None, out);
            }
            // 3.6 c-plan: a per-row node lookup (`UNWIND ... MATCH (b:L {k:
            // x})`) reads its key expressions and adds its alias to each
            // row; every other binding passes through untouched. Its alias
            // stays live too, so a row that already binds it keeps it.
            LogicalPlan::NodeById { input, id, .. } if lookups_pass_liveness() => {
                let mut child = live;
                read(id, &mut child);
                walk(input, child, out);
            }
            LogicalPlan::NodeByPropertyValue { input, value, .. } if lookups_pass_liveness() => {
                let mut child = live;
                read(value, &mut child);
                walk(input, child, out);
            }
            LogicalPlan::NodeByPropertyTuple { input, values, .. } if lookups_pass_liveness() => {
                let mut child = live;
                for value in values {
                    read(value, &mut child);
                }
                walk(input, child, out);
            }
            other => {
                for child in other.children() {
                    walk(child, None, out);
                }
            }
        }
    }
    fn lookups_pass_liveness() -> bool {
        crate::exec::plan_limits::enabled(crate::exec::plan_limits::Switch::UnwindThroughLookups)
    }
    let mut out = HashMap::new();
    let root = plan_result_names_its_columns(plan).then(BTreeSet::new);
    walk(plan, root, &mut out);
    out
}

fn visit_set_op(s: &crate::plan::logical::SetOp, out: &mut BTreeSet<String>) {
    use crate::plan::logical::SetOp;
    match s {
        SetOp::Property {
            target_alias,
            value,
            ..
        }
        | SetOp::Replace {
            target_alias,
            value,
        }
        | SetOp::Merge {
            target_alias,
            value,
        } => {
            out.insert(target_alias.clone());
            collect_referenced_variables(value, out);
        }
        SetOp::Labels { target_alias, .. } => {
            out.insert(target_alias.clone());
        }
    }
}

#[cfg(test)]
mod tests {

    #[test]
    fn a_carry_is_blind_only_when_every_removed_and_added_sst_is_at_or_below_the_watermark() {
        let span = |max_lsn| namidb_storage::NodeSstSpan {
            id: uuid::Uuid::new_v4(),
            min_lsn: 1,
            max_lsn,
            min_key: [0; 16],
            max_key: [0xff; 16],
            row_count: 1,
        };
        let (old, newer) = (span(10), span(11));
        let below = span(9);
        assert!(super::carry_is_rewrite_only(&[&old], &[&below], 10));
        // A merge that dropped a newer tombstone with the row it shadows:
        // its output shows nothing above the watermark, its input does.
        assert!(!super::carry_is_rewrite_only(
            &[&old, &newer],
            &[&below],
            10
        ));
        assert!(!super::carry_is_rewrite_only(&[&old], &[&newer], 10));
        // Nothing removed is a flush, not a rewrite.
        assert!(!super::carry_is_rewrite_only(&[], &[&below], 10));
    }
    use super::*;
    use namidb_core::id::{NamespaceId, NodeId};
    use namidb_core::value::Value as CoreValue;
    use namidb_storage::{NamespacePaths, NodeWriteRecord, WriterSession};
    use object_store::memory::InMemory;
    use object_store::ObjectStore;
    use std::collections::BTreeMap;
    use std::sync::Arc;

    #[test]
    fn query_controlled_bounds_do_not_drive_eager_allocations() {
        assert_eq!(
            query_initial_capacity(usize::MAX, usize::MAX),
            MAX_EAGER_QUERY_CAPACITY
        );
        assert_eq!(query_initial_capacity(usize::MAX, 3), 3);
        assert_eq!(query_initial_capacity(2, usize::MAX), 2);
        assert_eq!(row_window_bound(u64::MAX, u64::MAX), usize::MAX);
    }

    #[test]
    fn node_id_from_string_value() {
        let id = NodeId::new();
        let v = RuntimeValue::String(id.to_string());
        let parsed = node_id_from_value(&v, SourceSpan::point(0)).unwrap();
        assert_eq!(parsed, id);
    }

    #[test]
    fn vector_prefilter_never_narrows_cross_typed_numeric_equality() {
        // Runtime equality treats I64(1) and F64(1.0) as equal, while ScalarV1
        // postings intentionally retain their physical type. Until the
        // prefilter probes every numerically-equivalent encoding, it must leave
        // numbers to the residual path rather than form an incomplete id set.
        assert!(proc_filter_core_scalar(&RuntimeValue::Integer(1)).is_none());
        assert!(proc_filter_core_scalar(&RuntimeValue::Float(1.0)).is_none());
        assert_eq!(
            proc_filter_core_scalar(&RuntimeValue::Bool(true)),
            Some(CoreValue::Bool(true))
        );
        assert_eq!(
            proc_filter_core_scalar(&RuntimeValue::String("live".into())),
            Some(CoreValue::Str("live".into()))
        );
    }

    #[test]
    fn natural_vector_prefilter_extracts_only_lossless_static_groups() {
        fn find_filter(plan: &LogicalPlan) -> Option<&Expression> {
            if let LogicalPlan::Filter { predicate, .. } = plan {
                return Some(predicate);
            }
            plan.children().into_iter().find_map(find_filter)
        }

        let query = crate::parser::parse(
            "MATCH (d:Doc) \
             WHERE d.kind = $kind AND d.vigente IN [true, false] AND d.year = 2024 \
             RETURN d",
        )
        .unwrap();
        let plan = crate::plan::lower(&query).unwrap();
        let filter = find_filter(&plan).expect("lowered MATCH keeps its predicate");
        let mut params = Params::new();
        params.insert("kind".into(), RuntimeValue::String("laboral".into()));

        let prefilter = natural_vector_prefilter(filter, "d", &params);
        assert_eq!(
            prefilter.groups,
            vec![
                ("kind".to_string(), vec![CoreValue::Str("laboral".into())]),
                (
                    "vigente".to_string(),
                    vec![CoreValue::Bool(true), CoreValue::Bool(false)]
                ),
            ],
            "numeric equality stays residual because Cypher equates integer and float"
        );
    }

    #[test]
    /// Nodes and rels fingerprint by IDENTITY, never by deep value: the
    /// same node id with different property maps (one carrying a large
    /// vector) is ONE distinct entity — `count(DISTINCT p)` must not
    /// clone or compare property maps (fifth field report follow-up).
    fn identity_fingerprint_ignores_properties() {
        let id = namidb_core::id::NodeId::new();
        let slim = RuntimeValue::Node(Arc::new(NodeValue {
            id,
            labels: std::collections::BTreeSet::from(["A".to_string()]).into(),
            properties: BTreeMap::new(),
        }));
        let mut fat_props = BTreeMap::new();
        fat_props.insert(
            "embedding".to_string(),
            RuntimeValue::Vector(vec![0.5; 768]),
        );
        let fat = RuntimeValue::Node(Arc::new(NodeValue {
            id,
            labels: std::collections::BTreeSet::from(["A".to_string()]).into(),
            properties: fat_props,
        }));
        assert_eq!(fingerprint_value(&slim), fingerprint_value(&fat));
        let other = RuntimeValue::Node(Arc::new(NodeValue {
            id: namidb_core::id::NodeId::new(),
            labels: std::collections::BTreeSet::new().into(),
            properties: BTreeMap::new(),
        }));
        assert_ne!(fingerprint_value(&slim), fingerprint_value(&other));
    }

    #[test]
    fn fingerprint_is_content_faithful_and_collision_free() {
        // Distinct same-length vectors must NOT share a fingerprint (the old
        // length-only encoding collapsed them → wrong count(DISTINCT)/GROUP BY).
        let v1 = RuntimeValue::Vector(vec![1.0, 2.0]);
        let v2 = RuntimeValue::Vector(vec![3.0, 4.0]);
        assert_ne!(fingerprint_value(&v1), fingerprint_value(&v2));
        assert_eq!(
            fingerprint_value(&v1),
            fingerprint_value(&RuntimeValue::Vector(vec![1.0, 2.0]))
        );

        // Distinct same-length byte strings (e.g. two 2-byte hashes).
        let b1 = RuntimeValue::Bytes(vec![0x01, 0x02]);
        let b2 = RuntimeValue::Bytes(vec![0x03, 0x04]);
        assert_ne!(fingerprint_value(&b1), fingerprint_value(&b2));

        // Floats differing past the 10th decimal must be distinct.
        let f1 = RuntimeValue::Float(1.000_000_000_01);
        let f2 = RuntimeValue::Float(1.000_000_000_02);
        assert_ne!(fingerprint_value(&f1), fingerprint_value(&f2));
        // +0.0 and -0.0 compare equal, so they must share a fingerprint.
        assert_eq!(
            fingerprint_value(&RuntimeValue::Float(0.0)),
            fingerprint_value(&RuntimeValue::Float(-0.0))
        );

        // Separator collision: a string containing the old separators must not
        // collide with a differently-structured list.
        let l1 = RuntimeValue::List(vec![RuntimeValue::String("a,s:b".into())]);
        let l2 = RuntimeValue::List(vec![
            RuntimeValue::String("a".into()),
            RuntimeValue::String("b".into()),
        ]);
        assert_ne!(fingerprint_value(&l1), fingerprint_value(&l2));
    }

    #[test]
    fn node_id_from_non_uuid_string_errors() {
        let v = RuntimeValue::String("not-a-uuid".into());
        let err = node_id_from_value(&v, SourceSpan::point(0)).unwrap_err();
        assert!(matches!(err, ExecError::Eval(_)));
    }

    #[tokio::test]
    async fn factor_node_scan_stops_one_row_past_the_row_cap() {
        let cache = namidb_storage::SstCache::new(8 * 1024 * 1024);
        let mut caches = namidb_storage::SessionCaches::none();
        caches.sst_cache = Some(cache.clone());
        let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let paths = NamespacePaths::new("tenants", NamespaceId::new("factor-row-cap").unwrap());
        let mut writer = WriterSession::open_with_caches(store, paths, caches)
            .await
            .unwrap();
        for _ in 0..50 {
            writer
                .upsert_node("Item", NodeId::new(), &NodeWriteRecord::default())
                .unwrap();
        }
        writer.commit_batch().await.unwrap();
        writer
            .flush(namidb_core::schema::Schema::empty())
            .await
            .unwrap();
        let snapshot = writer.snapshot();
        let plan =
            crate::plan::lower(&crate::parser::parse("MATCH (n) RETURN n").unwrap()).unwrap();

        let err = crate::exec::limits::with_limits(
            None,
            Some(2),
            execute_factor_path(&plan, &snapshot, &Params::new()),
        )
        .await
        .expect_err("a factor scan over the row cap must abort");
        assert!(matches!(err, ExecError::RowCap(2)), "got {err:?}");
        assert_eq!(cache.limited_node_scan_output_rows(), 3);
    }

    #[tokio::test]
    async fn non_string_property_lookup_confirms_candidate_and_numeric_equality() {
        let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let paths = NamespacePaths::new(
            "tenants",
            NamespaceId::new("query-typed-property-lookup").unwrap(),
        );
        let mut writer = WriterSession::open(store, paths).await.unwrap();

        // Deterministic ids make the non-match sort before the match. The old
        // fallback returned `.next()` from this scan and therefore bound
        // `wrong_date` for a lookup of day 22.
        let wrong_date: NodeId = "00000000-0000-0000-0000-000000000001".parse().unwrap();
        let right_date: NodeId = "00000000-0000-0000-0000-000000000002".parse().unwrap();
        for (id, day) in [(wrong_date, 11_i32), (right_date, 22_i32)] {
            writer
                .upsert_node(
                    "Event",
                    id,
                    &NodeWriteRecord {
                        properties: BTreeMap::from([("day".into(), CoreValue::Date(day))]),
                        schema_version: 1,
                        ..Default::default()
                    },
                )
                .unwrap();
        }

        let wrong_number: NodeId = "00000000-0000-0000-0000-000000000003".parse().unwrap();
        let right_number: NodeId = "00000000-0000-0000-0000-000000000004".parse().unwrap();
        for (id, number) in [(wrong_number, 1_i64), (right_number, 2_i64)] {
            writer
                .upsert_node(
                    "Metric",
                    id,
                    &NodeWriteRecord {
                        properties: BTreeMap::from([("number".into(), CoreValue::I64(number))]),
                        schema_version: 1,
                        ..Default::default()
                    },
                )
                .unwrap();
        }
        writer.commit_batch().await.unwrap();

        let snapshot = writer.snapshot();
        let date =
            lookup_node_by_property_via_scan(&snapshot, "Event", "day", &RuntimeValue::Date(22))
                .await
                .unwrap()
                .expect("the exact date-key row");
        assert_eq!(date.id, right_date);

        let numeric = lookup_node_by_property_via_scan(
            &snapshot,
            "Metric",
            "number",
            &RuntimeValue::Float(2.0),
        )
        .await
        .unwrap()
        .expect("Cypher equality must match integer 2 with float 2.0");
        assert_eq!(numeric.id, right_number);

        let all_numeric = lookup_nodes_by_property_via_scan(
            &snapshot,
            "Metric",
            "number",
            &RuntimeValue::Float(2.0),
        )
        .await
        .unwrap();
        assert_eq!(
            all_numeric.iter().map(|node| node.id).collect::<Vec<_>>(),
            vec![right_number],
            "single- and multi-match fallbacks must share Cypher numeric equality"
        );
    }

    #[test]
    fn delete_relationship_needs_identity_but_not_properties() {
        let query = crate::parser::parse(
            "MATCH (n:Source)-[r:REL]->(t:Target) \
             DELETE r",
        )
        .unwrap();
        let plan = crate::plan::lower(&query).unwrap();
        let routing = PlanRouting::analyze(&plan);

        assert_eq!(
            routing.edge_read_mode(Some("r"), None),
            EdgeReadMode::SparseIdentity,
            "DELETE r must use a source-keyed identity lookup, never a whole-type CSR rebuild"
        );
        assert!(
            should_skip_target_materialize(&routing, "t", None, None, false),
            "an unconsumed labelled endpoint should use batched membership instead of hydration"
        );

        let consumed = routing_for(
            "MATCH (n:Source)-[r:REL]->(t:Target) \
             RETURN t",
        );
        assert!(
            !should_skip_target_materialize(&consumed, "t", None, None, false),
            "returning the target requires its full property value"
        );
    }

    fn routing_for(query: &str) -> PlanRouting {
        let query = crate::parser::parse(query).unwrap();
        let plan = crate::plan::lower(&query).unwrap();
        PlanRouting::analyze(&plan)
    }

    #[test]
    fn routing_node_merge_requires_transactional_property_reads() {
        let routing = routing_for("MERGE (n:Account {key: 'a'}) RETURN n");
        assert!(
            routing.transactional_property_reads(),
            "a node MERGE can create or mutate a node and must retain RYOW lookups"
        );
    }

    #[test]
    fn routing_relationship_merge_with_relationship_sets_is_edge_only() {
        let routing = routing_for(
            "MATCH (a:Account), (b:Account) \
             MERGE (a)-[r:LINKS]->(b) \
             ON MATCH SET r.seen = true \
             ON CREATE SET r.created = true",
        );
        assert!(
            !routing.transactional_property_reads(),
            "a relationship-only MERGE and relationship SETs do not invalidate node indices"
        );
    }

    #[test]
    fn routing_relationship_set_and_remove_are_edge_only() {
        let set_routing = routing_for("MATCH (a:Account)-[r:LINKS]->(b:Account) SET r.seen = true");
        assert!(
            !set_routing.transactional_property_reads(),
            "SET on a proven relationship alias must retain committed node-index reads"
        );

        let remove_routing = routing_for("MATCH (a:Account)-[r:LINKS]->(b:Account) REMOVE r.seen");
        assert!(
            !remove_routing.transactional_property_reads(),
            "REMOVE on a proven relationship alias must retain committed node-index reads"
        );
    }

    #[test]
    fn routing_node_set_and_remove_require_transactional_property_reads() {
        let set_routing = routing_for("MATCH (n:Account) SET n.seen = true");
        assert!(
            set_routing.transactional_property_reads(),
            "SET on a node alias must use RYOW property lookups"
        );

        let remove_routing = routing_for("MATCH (n:Account) REMOVE n.seen");
        assert!(
            remove_routing.transactional_property_reads(),
            "REMOVE on a node alias must use RYOW property lookups"
        );
    }

    #[test]
    fn fingerprint_distinguishes_distinct_values() {
        let a = fingerprint_value(&RuntimeValue::Integer(1));
        let b = fingerprint_value(&RuntimeValue::Integer(2));
        let c = fingerprint_value(&RuntimeValue::String("1".into()));
        assert_ne!(a, b);
        assert_ne!(a, c);
    }

    #[test]
    fn sum_integers_yields_integer() {
        let v = sum_values(&[RuntimeValue::Integer(1), RuntimeValue::Integer(2)]).unwrap();
        assert_eq!(v, RuntimeValue::Integer(3));
    }

    // ── Cooperative cancellation inside CPU-only operator loops ──────────

    fn int_rows(alias: &str, n: i64) -> Vec<Row> {
        (0..n)
            .map(|i| Row::new().with(alias, RuntimeValue::Integer(i % 97)))
            .collect()
    }

    fn var(name: &str) -> Expression {
        let sp = SourceSpan::point(0);
        mk_filter_expr(
            ExpressionKind::Variable(crate::parser::ast::Identifier::new(name, sp)),
            sp,
        )
    }

    /// Run `f` with the query deadline (or the cancel flag) already fired, so
    /// the first amortised probe inside the operator loop must stop it.
    async fn fired<T>(cancel: bool, f: impl FnOnce() -> Result<T, ExecError>) -> ExecError {
        let result = if cancel {
            let flag = Arc::new(std::sync::atomic::AtomicBool::new(true));
            namidb_storage::cancel::with_cancel_flag(flag, async { f() }).await
        } else {
            let past = std::time::Instant::now() - std::time::Duration::from_millis(1);
            namidb_storage::cancel::with_deadline(Some(past), async { f() }).await
        };
        match result {
            Ok(_) => panic!("operator ignored a fired guard"),
            Err(e) => e,
        }
    }

    #[tokio::test]
    async fn cross_product_stops_at_the_row_cap_without_reserving_the_product() {
        // 4,000 x 4,000 rows: reserving the whole product up front is 16M
        // rows of buffer before the first one exists. Growing on demand
        // lets the row cap stop it after a few thousand.
        let left = int_rows("a", 4_000);
        let right = int_rows("b", 4_000);
        let e = crate::exec::limits::with_limits(None, Some(5_000), async {
            cross_product(left, right)
        })
        .await
        .expect_err("product past the row cap");
        assert!(matches!(e, ExecError::RowCap(5_000)), "{e:?}");
    }

    #[tokio::test]
    async fn cross_product_stops_at_the_memory_budget_while_it_grows() {
        // A product past a small budget fails the query with a memory
        // error instead of allocating.
        let left = int_rows("a", 2_000);
        let right = int_rows("b", 2_000);
        let budget = Arc::new(crate::exec::memory::QueryMemoryBudget::new(256 * 1024));
        let e = crate::exec::memory::with_query_memory(Some(budget), async {
            cross_product(left, right)
        })
        .await
        .expect_err("product past the memory budget");
        assert!(matches!(e, ExecError::MemoryLimit(_)), "{e:?}");
        // Without any limit the product is still exact.
        let rows = cross_product(int_rows("a", 300), int_rows("b", 200)).unwrap();
        assert_eq!(rows.len(), 60_000);
    }

    #[tokio::test]
    async fn cpu_operators_stop_on_a_fired_deadline_or_cancel() {
        let params = Params::new();
        let left = int_rows("a", 3_000);
        let right = int_rows("b", 3_000);
        let keys = vec![OrderKey {
            expression: var("a"),
            direction: crate::parser::OrderDirection::Desc,
        }];
        let items = vec![ProjectionItem {
            expression: var("a"),
            alias: "x".into(),
        }];
        let count_a = vec![(
            "n".to_string(),
            AggregateExpr::Count {
                arg: Some(var("a")),
                distinct: true,
            },
        )];
        let group_a = [(var("a"), "a".to_string())];
        let collect = vec![(
            "c".to_string(),
            AggregateExpr::Collect {
                arg: var("a"),
                distinct: false,
            },
        )];
        let percentile = vec![(
            "p".to_string(),
            AggregateExpr::Percentile {
                arg: var("a"),
                percentile: mk_filter_expr(
                    ExpressionKind::Literal(crate::parser::ast::Literal::Float(0.5)),
                    SourceSpan::point(0),
                ),
                continuous: true,
            },
        )];
        for cancel in [false, true] {
            let expected = |e: &ExecError| {
                if cancel {
                    matches!(e, ExecError::Cancelled)
                } else {
                    matches!(e, ExecError::Timeout)
                }
            };
            let e = fired(cancel, || cross_product(left.clone(), right.clone())).await;
            assert!(expected(&e), "cross_product: {e:?}");
            let e = fired(cancel, || dedup_rows(left.clone())).await;
            assert!(expected(&e), "dedup_rows: {e:?}");
            let e = fired(cancel, || project_rows(&left, &items, true, &params)).await;
            assert!(expected(&e), "project_rows: {e:?}");
            let e = fired(cancel, || {
                let mut rows = left.clone();
                sort_rows(&mut rows, &keys, &params)
            })
            .await;
            assert!(expected(&e), "sort_rows: {e:?}");
            let e = fired(cancel, || bounded_topk(left.clone(), &keys, &params, 5)).await;
            assert!(expected(&e), "bounded_topk: {e:?}");
            for (group, aggs) in [
                (&[][..], &count_a),
                (&group_a[..], &count_a),
                (&[][..], &collect),
                (&[][..], &percentile),
            ] {
                let e = fired(cancel, || {
                    execute_aggregate(left.clone(), group, aggs, &params)
                })
                .await;
                assert!(expected(&e), "execute_aggregate: {e:?}");
            }
            let factor = |rows: &[Row]| FactorRowSet::from_flat(rows.to_vec());
            let e = fired(cancel, || {
                cross_product_factor(factor(&left[..100]), factor(&right[..100]))
            })
            .await;
            assert!(expected(&e), "cross_product_factor: {e:?}");
            let e = fired(cancel, || materialize_metered(factor(&left))).await;
            assert!(expected(&e), "materialize_metered: {e:?}");
        }
        // Unguarded, the same operators run to completion.
        assert_eq!(
            cross_product(left[..50].to_vec(), right[..40].to_vec())
                .unwrap()
                .len(),
            2_000
        );
        let mut rows = left.clone();
        sort_rows(&mut rows, &keys, &params).unwrap();
        assert_eq!(rows.len(), 3_000);
    }

    #[test]
    fn sum_mixed_promotes_to_float() {
        let v = sum_values(&[RuntimeValue::Integer(1), RuntimeValue::Float(2.5)]).unwrap();
        assert_eq!(v, RuntimeValue::Float(3.5));
    }
}

#[cfg(test)]
mod identity_only_tests {
    use super::*;
    use crate::plan::lower;

    fn routing_for(q: &str) -> PlanRouting {
        let parsed = crate::parser::parse(q).unwrap();
        let plan = lower(&parsed).unwrap();
        PlanRouting::analyze(&plan)
    }

    #[test]
    fn identity_only_classification() {
        for (q, alias, expect) in [
            ("MATCH (a:P)-[:E]->(b:Q) RETURN count(b) AS c", "b", true),
            (
                "MATCH (a:P)-[:E]->(b:Q) RETURN count(id(b)) AS c",
                "b",
                true,
            ),
            (
                "MATCH (a:P)-[:E]->(b:Q) RETURN count(DISTINCT b) AS c",
                "b",
                true,
            ),
            ("MATCH (a:P)-[:E]->(b:Q) RETURN count(b.n) AS c", "b", false),
            (
                "MATCH (a:P)-[:E]->(b:Q) RETURN count(b) AS c, max(b.n) AS m",
                "b",
                false,
            ),
            ("MATCH (a:P)-[:E]->(b:Q) RETURN b.n AS n", "b", false),
            ("MATCH (a:P)-[:E]->(b:Q) RETURN id(b) AS i", "b", true),
            (
                "MATCH (a:P)-[:E]->(b:Q) RETURN elementId(b) AS i",
                "b",
                true,
            ),
            (
                "MATCH (a:P)-[:E]->(b:Q) RETURN id(b) AS i, b.n AS n",
                "b",
                false,
            ),
            ("MATCH (a:P)-[:E]->(b:Q) RETURN b", "b", false),
            ("MATCH (a:P)-[:E]->(b:Q) RETURN id(b) + '' AS i", "b", false),
            (
                "MATCH (a:P)-[:E]->(b:Q) WITH b RETURN id(b) AS i",
                "b",
                false,
            ),
            (
                "MATCH (a:P)-[:E]->(b:Q) RETURN id(b) AS i ORDER BY b.n",
                "b",
                false,
            ),
        ] {
            let r = routing_for(q);
            assert_eq!(
                r.identity_only_aliases.contains(alias),
                expect,
                "`{alias}` in `{q}`: identity_only={:?} referenced={:?}",
                r.identity_only_aliases,
                r.referenced_aliases
            );
        }
    }
}

#[cfg(test)]
mod neighbour_id_tests {
    use super::*;
    use namidb_core::id::{NamespaceId, NodeId};
    use namidb_core::schema::{EdgeTypeDef, LabelDef, SchemaBuilder};
    use namidb_storage::{
        AdjacencyCache, EdgeWriteRecord, NamespacePaths, SessionCaches, WriterSession,
    };
    use object_store::memory::InMemory;
    use object_store::ObjectStore;
    use std::sync::Arc;

    fn node(i: u16) -> NodeId {
        let mut b = [0u8; 16];
        b[..2].copy_from_slice(&i.to_be_bytes());
        b[15] = 3;
        NodeId::from_uuid(uuid::Uuid::from_bytes(b))
    }

    /// The id siblings return the partner of every relationship the view
    /// reads return, in the same order and multiplicity (self-loops once for
    /// an undirected read), over files, a resident CSR, the memtable and
    /// every mode, with the CSR fast path on and off.
    #[tokio::test]
    async fn neighbour_ids_are_the_partners_of_the_neighbour_views() {
        let mut caches = SessionCaches::none();
        caches.adjacency_cache = Some(Arc::new(AdjacencyCache::new(64 * 1024 * 1024)));
        let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let paths = NamespacePaths::new("tenants", NamespaceId::new("neighbour-ids").unwrap());
        let mut writer = WriterSession::open_with_caches(store, paths, caches)
            .await
            .unwrap();
        let mut schema = SchemaBuilder::new()
            .label(LabelDef {
                name: "P".into(),
                properties: vec![],
            })
            .unwrap();
        for et in ["A", "B"] {
            schema = schema
                .edge_type(EdgeTypeDef {
                    name: et.into(),
                    src_label: "P".into(),
                    dst_label: "P".into(),
                    properties: vec![],
                })
                .unwrap();
        }
        let schema = schema.build();
        let mut state = 0x51_7cc1_b727_220a_u64;
        let mut next = move |bound: u64| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state % bound
        };
        const N: u64 = 30;
        for round in 0..3 {
            for _ in 0..90 {
                let et = ["A", "B"][next(2) as usize];
                let src = node(next(N) as u16);
                // Some self-loops.
                let dst = if next(9) == 0 {
                    src
                } else {
                    node(next(N) as u16)
                };
                if round > 0 && next(4) == 0 {
                    writer.tombstone_edge(et, src, dst).unwrap();
                } else {
                    writer
                        .upsert_edge(et, src, dst, &EdgeWriteRecord::default())
                        .unwrap();
                }
            }
            writer.commit_batch().await.unwrap();
            // The last round stays in the memtable.
            if round < 2 {
                writer.flush(schema.clone()).await.unwrap();
            }
        }
        let snapshot = writer.snapshot();
        // Make both CSRs of both types resident.
        for et in ["A", "B"] {
            snapshot.out_edges_via_csr(et, node(0)).await.unwrap();
            snapshot.in_edges_via_csr(et, node(0)).await.unwrap();
        }
        let mut nodes: Vec<NodeId> = (0..N as u16 + 2).map(node).collect();
        nodes.extend([node(4), node(4), node(1)]);
        let both = vec!["A".to_string(), "B".to_string()];
        let one = vec!["B".to_string()];
        for edge_types in [&both, &one] {
            for direction in [
                RelationshipDirection::Right,
                RelationshipDirection::Left,
                RelationshipDirection::Both,
            ] {
                for mode in [
                    EdgeReadMode::Topology,
                    EdgeReadMode::SparseIdentity,
                    EdgeReadMode::Properties,
                ] {
                    let mut previous: Option<(Vec<Vec<EdgeView>>, NeighbourIds)> = None;
                    for fast in [true, false] {
                        namidb_storage::set_csr_fast_partners_for_tests(Some(fast));
                        let views =
                            read_level_neighbours(&snapshot, edge_types, direction, &nodes, mode)
                                .await
                                .unwrap();
                        let ids = read_level_neighbour_ids(
                            &snapshot, edge_types, direction, &nodes, mode,
                        )
                        .await
                        .unwrap();
                        let one_node = read_level_neighbour_ids(
                            &snapshot,
                            edge_types,
                            direction,
                            &nodes[3..4],
                            mode,
                        )
                        .await
                        .unwrap();
                        assert_eq!(ids.keys(), nodes.len());
                        for (i, node) in nodes.iter().enumerate() {
                            let want: Vec<NodeId> = views[i]
                                .iter()
                                .map(|edge| partner_from(*node, edge))
                                .collect();
                            assert_eq!(
                                ids.of(i),
                                want.as_slice(),
                                "{edge_types:?} {direction:?} {mode:?} fast {fast} node {i}"
                            );
                        }
                        assert_eq!(one_node.of(0), ids.of(3));
                        if let Some((views_on, ids_on)) = previous.take() {
                            assert_eq!(views, views_on, "{direction:?} {mode:?}");
                            assert_eq!(ids, ids_on, "{direction:?} {mode:?}");
                        }
                        previous = Some((views, ids));
                    }
                    namidb_storage::set_csr_fast_partners_for_tests(None);
                }
            }
        }
    }
}
