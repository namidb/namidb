//! Graph-reading list comprehensions answered for many rows at once (3.8).
//!
//! A list comprehension whose body reads the graph,
//! `[p IN posts WHERE (p)-[:HAS_TAG]->()<-[:HAS_INTEREST]-(person)]` (LDBC
//! ic10), is hoisted as a correlated `COLLECT { UNWIND l AS p WITH * WHERE
//! ... RETURN p }`: an `Apply` whose subplan is an `Aggregate` with no
//! grouping key over per-element stages over `Unwind` over `Argument`. The
//! subplan holds an `Unwind`, so it is not a bounded per-row run and 3.7 ran
//! it on the serial loop: one subplan run per outer row, each with its own
//! `[NOT] EXISTS` batch over that row's elements only. With distinct outer
//! rows (ic10's friends) the statement memo cannot help, so a window of
//! hundreds of rows paid hundreds of sequential neighbour reads.
//!
//! This route unwinds the lists of a whole window of outer rows at once, each
//! element row tagged with its outer row's position, runs the per-element
//! stages ONCE over all of them (the `[NOT] EXISTS` stage through the same
//! [`semi_apply_rows`] the operator uses, so its batched and id-only routes
//! now see every element of the window), then folds each outer row's
//! surviving elements, in their order, with the same aggregate code.
//!
//! Why the answer is the per-row path's, row for row:
//!
//! * The stages admitted are row-local: `Filter`, a non-distinct projection
//!   and `[NOT] EXISTS`. Each maps one input row to at most one output row,
//!   in input order (a discarding projection gets the tag back by hand; no
//!   expression can name it), and its answer for a row does not depend on
//!   the other rows. So
//!   the rows tagged `i` after the stages are exactly, and in the same order,
//!   the rows the subplan's stages produce for outer row `i` alone.
//! * An aggregate with no grouping key gives one row per run, also for an
//!   empty input (`collect` gives `[]`, `count` 0), so each outer row yields
//!   exactly the row its own run yields (the projections above the aggregate
//!   then run on that row), merged as the serial loop merges it.
//!   Under a cap (a LIMIT above) only the first `cap` outer rows are run.
//! * Errors: a window whose batched run fails (an element whose predicate
//!   errors, a memory stop) is answered again by the serial loop, which
//!   raises exactly the per-row error, at the row where it would surface. A
//!   timeout or a cancellation is final.
//!
//! `NAMIDB_BATCHED_LIST_PATTERNS=0` restores the serial loop. The route
//! counts outer rows it answered and windows it handed back
//! (`namidb_batched_list_rows_total`).

use std::cell::Cell;
use std::collections::BTreeSet;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;

use namidb_storage::Snapshot;

use super::expr::{evaluate, Params};
use super::row::Row;
use super::value::RuntimeValue;
use super::walker::{
    carry_merge, execute_aggregate, execute_inner_with_routing, project_rows, semi_apply_rows,
    ExecError, PlanRouting,
};
use crate::plan::logical::{AggregateExpr, LogicalPlan};

/// Environment switch; `0` / `off` / `false` restores the serial loop.
pub const BATCHED_LIST_ENV: &str = "NAMIDB_BATCHED_LIST_PATTERNS";

/// Hidden binding that carries an element row's outer row position. The
/// leading space keeps it out of every user-visible scope.
const TAG: &str = " batched_list_row";

/// Most outer rows one window holds.
const WINDOW_ROWS: usize = 1024;
/// A window closes once its unwound element rows reach this many.
const WINDOW_ELEMENTS: usize = 16 * 1024;

thread_local! {
    static OVERRIDE: Cell<Option<bool>> = const { Cell::new(None) };
}

/// Override the switch on the CURRENT thread (`None` restores the process
/// setting). For differential tests.
pub fn set_for_tests(on: Option<bool>) {
    OVERRIDE.with(|cell| cell.set(on));
}

/// Whether the batched route is on.
pub fn enabled() -> bool {
    if let Some(forced) = OVERRIDE.with(Cell::get) {
        return forced;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| !namidb_storage::background::env_flag_off(BATCHED_LIST_ENV))
}

static ROWS: AtomicU64 = AtomicU64::new(0);
static WINDOWS: AtomicU64 = AtomicU64::new(0);
static FALLBACK: AtomicU64 = AtomicU64::new(0);

/// `(outer rows answered by the batched route, windows it ran, windows it
/// handed back to the serial loop after a failed batched run)` since process
/// start.
pub fn counters() -> (u64, u64, u64) {
    (
        ROWS.load(Ordering::Relaxed),
        WINDOWS.load(Ordering::Relaxed),
        FALLBACK.load(Ordering::Relaxed),
    )
}

/// A per-element stage of the subplan.
enum Stage<'p> {
    Filter(&'p crate::parser::Expression),
    /// A projection; `true` when it discards its input bindings (the tag is
    /// carried over by hand).
    Project(&'p [crate::plan::logical::ProjectionItem], bool),
    Semi {
        subplan: &'p LogicalPlan,
        negated: bool,
    },
}

/// The pieces of a subplan this route runs.
struct Shape<'p> {
    /// Projections over the aggregate's row (innermost first).
    after: Vec<(&'p [crate::plan::logical::ProjectionItem], bool)>,
    aggregations: &'p [(String, AggregateExpr)],
    /// Innermost first.
    stages: Vec<Stage<'p>>,
    /// The `Unwind` over `Argument` at the leaf.
    unwind: &'p LogicalPlan,
}

/// The [`Shape`] `subplan` has: projections over an `Aggregate` with no
/// grouping key over row-local stages (at least one `[NOT] EXISTS`) over
/// `Unwind` over `Argument`.
fn shape(subplan: &LogicalPlan) -> Option<Shape<'_>> {
    let mut after = Vec::new();
    let mut top = subplan;
    while let LogicalPlan::Project {
        input,
        items,
        distinct: false,
        discard_input_bindings,
    } = top
    {
        after.push((items.as_slice(), *discard_input_bindings));
        top = input;
    }
    after.reverse();
    let LogicalPlan::Aggregate {
        input,
        group_by,
        aggregations,
    } = top
    else {
        return None;
    };
    if !group_by.is_empty() || aggregations.is_empty() {
        return None;
    }
    let mut stages = Vec::new();
    let mut node: &LogicalPlan = input;
    let unwind = loop {
        match node {
            LogicalPlan::Filter { input, predicate } => {
                stages.push(Stage::Filter(predicate));
                node = input;
            }
            LogicalPlan::Project {
                input,
                items,
                distinct: false,
                discard_input_bindings,
            } => {
                stages.push(Stage::Project(items, *discard_input_bindings));
                node = input;
            }
            LogicalPlan::SemiApply {
                input,
                subplan,
                negated,
            } => {
                stages.push(Stage::Semi {
                    subplan,
                    negated: *negated,
                });
                node = input;
            }
            LogicalPlan::Unwind { input, alias, .. } => {
                let LogicalPlan::Argument { bindings } = input.as_ref() else {
                    return None;
                };
                if bindings.is_empty() || alias == TAG {
                    return None;
                }
                break node;
            }
            _ => return None,
        }
    };
    if !stages.iter().any(|s| matches!(s, Stage::Semi { .. })) {
        return None;
    }
    stages.reverse();
    Some(Shape {
        after,
        aggregations,
        stages,
        unwind,
    })
}

/// Whether [`try_apply`] may take `subplan` (the plan alone decides).
pub(crate) fn applies(subplan: &LogicalPlan) -> bool {
    enabled() && shape(subplan).is_some()
}

/// What [`try_apply`] made of its rows.
pub(crate) enum Outcome {
    /// The serial loop's output.
    Answered(Vec<Row>),
    /// The route does not apply; every row is handed back, in order.
    Declined(Vec<Row>),
}

/// A non-optional correlated `Apply` over a hoisted graph-reading list
/// comprehension (see the module docs): the serial loop's output, computed a
/// window of outer rows at a time. `fallback` answers a window whose batched
/// run failed (the serial loop, with no cap: the window is already within
/// it).
#[allow(clippy::too_many_arguments)]
pub(crate) async fn try_apply<'a, F>(
    rows: Vec<Row>,
    subplan: &'a LogicalPlan,
    snapshot: &'a Snapshot<'_>,
    params: &'a Params,
    routing: &'a PlanRouting,
    cap: Option<usize>,
    keep: Option<&'a BTreeSet<String>>,
    fallback: F,
) -> Result<Outcome, ExecError>
where
    F: Fn(Vec<Row>) -> futures::future::BoxFuture<'a, Result<Vec<Row>, ExecError>>,
{
    if !enabled() || rows.len() < 2 {
        return Ok(Outcome::Declined(rows));
    }
    let Some(shape) = shape(subplan) else {
        return Ok(Outcome::Declined(rows));
    };
    // Each outer row yields exactly one row: rows past the cap never run.
    let mut rows = rows;
    if let Some(cap) = cap {
        rows.truncate(cap);
    }
    let mut out: Vec<Row> = Vec::with_capacity(rows.len());
    let mut meter = crate::exec::memory::GrowthMeter::new();
    let mark = crate::exec::memory::frame_base();
    let mut pending = rows.into_iter().peekable();
    while pending.peek().is_some() {
        crate::exec::limits::check_deadline()?;
        crate::exec::memory::restore(mark);
        // Fill a window: unwind each outer row's list (the subplan's own
        // Unwind over Argument, correlated on that row).
        let mut window: Vec<Row> = Vec::new();
        let mut elements: Vec<Row> = Vec::new();
        let mut unwind_failed = false;
        while let Some(row) = pending.peek() {
            if window.len() >= WINDOW_ROWS || elements.len() >= WINDOW_ELEMENTS {
                break;
            }
            match execute_inner_with_routing(shape.unwind, snapshot, params, Some(row), routing)
                .await
            {
                Ok(unwound) => {
                    let tag = RuntimeValue::Integer(window.len() as i64);
                    for mut element in unwound {
                        element.set(TAG.to_string(), tag.clone());
                        elements.push(element);
                    }
                }
                Err(e) if final_error(&e) => return Err(e),
                // rQ78-1: a memory refusal is sticky; the serial loop below
                // needs it forgotten (a process-pressure one stands).
                Err(e) if !crate::exec::memory::recover_for_fallback(&e, mark) => return Err(e),
                Err(_) => unwind_failed = true,
            }
            window.push(pending.next().expect("peeked"));
            if unwind_failed {
                break;
            }
        }
        let batched = if unwind_failed {
            None
        } else {
            match run_window(&shape, elements, window.len(), snapshot, params, routing).await {
                Ok(answers) => Some(answers),
                Err(e) if final_error(&e) => return Err(e),
                Err(e) if !crate::exec::memory::recover_for_fallback(&e, mark) => return Err(e),
                Err(_) => None,
            }
        };
        match batched {
            Some(answers) => {
                WINDOWS.fetch_add(1, Ordering::Relaxed);
                ROWS.fetch_add(window.len() as u64, Ordering::Relaxed);
                for (row, sub_rows) in window.iter().zip(answers) {
                    for sub in &sub_rows {
                        out.push(carry_merge(row, sub, keep));
                    }
                }
            }
            None => {
                FALLBACK.fetch_add(1, Ordering::Relaxed);
                crate::exec::memory::restore(mark);
                out.extend(fallback(window).await?);
            }
        }
        meter.observe(&out)?;
    }
    crate::exec::memory::restore(mark);
    Ok(Outcome::Answered(out))
}

/// Errors that end the statement whatever route answers it.
fn final_error(e: &ExecError) -> bool {
    matches!(e, ExecError::Timeout | ExecError::Cancelled)
}

/// The stages and the aggregate over one window's tagged element rows: the
/// subplan's rows for each of the window's `outer` rows, in order.
async fn run_window(
    shape: &Shape<'_>,
    elements: Vec<Row>,
    outer: usize,
    snapshot: &Snapshot<'_>,
    params: &Params,
    routing: &PlanRouting,
) -> Result<Vec<Vec<Row>>, ExecError> {
    let mut rows = elements;
    for stage in &shape.stages {
        if rows.is_empty() {
            break;
        }
        rows = match stage {
            Stage::Filter(predicate) => {
                let mut kept = Vec::with_capacity(rows.len());
                let mut guard = crate::exec::limits::DeadlineProbe::new();
                for row in rows {
                    guard.tick()?;
                    if evaluate(predicate, &row, params)?.as_bool() == Some(true) {
                        kept.push(row);
                    }
                }
                kept
            }
            Stage::Project(items, discard) => {
                let mut projected = project_rows(&rows, items, *discard, params)?;
                if *discard {
                    for (out, row) in projected.iter_mut().zip(&rows) {
                        if let Some(tag) = row.get(TAG) {
                            out.set(TAG.to_string(), tag.clone());
                        }
                    }
                }
                projected
            }
            Stage::Semi { subplan, negated } => {
                semi_apply_rows(rows, subplan, *negated, snapshot, params, routing).await?
            }
        };
    }
    // Each outer row's surviving elements, in order.
    let mut groups: Vec<Vec<Row>> = (0..outer).map(|_| Vec::new()).collect();
    for mut row in rows {
        let Some(RuntimeValue::Integer(tag)) = row.get(TAG).cloned() else {
            return Err(ExecError::Runtime(
                "batched list comprehension lost a row's tag".into(),
            ));
        };
        row.bindings.remove(TAG);
        let slot = usize::try_from(tag)
            .ok()
            .and_then(|tag| groups.get_mut(tag))
            .ok_or_else(|| {
                ExecError::Runtime("batched list comprehension tag out of range".into())
            })?;
        slot.push(row);
    }
    let mut answers = Vec::with_capacity(outer);
    for group in groups {
        let mut rows = execute_aggregate(group, &[], shape.aggregations, params)?;
        for (items, discard) in &shape.after {
            rows = project_rows(&rows, items, *discard, params)?;
        }
        answers.push(rows);
    }
    Ok(answers)
}
