//! Streamed expansions under a top-k or an aggregate (3.7).
//!
//! `MATCH (a)-[:R]->(b) WHERE <filter> RETURN ... ORDER BY <keys> LIMIT k`
//! and `... WITH x, <expr> AS y RETURN x, sum(y)` used to materialise every
//! row of the expansion before the `Filter`, the `TopN` and the `Aggregate`
//! above it ran, so an expansion of more rows than the row cap was refused
//! even when the answer was twenty rows, and every endpoint was bound with
//! every property the statement reads (long text included) to keep k.
//!
//! Here the plan between the operator and the first operator that is not a
//! per-row stage is run as a pipeline. The stages are `Filter`, non-distinct
//! `Project` and single-hop `Expand`, innermost first; the operator below
//! them (the base) runs as before. The outermost Expand hands every row it
//! produces to a sink (the same streamed Expand the fused aggregate uses)
//! that applies the stages above it and feeds the row to the consumer: a
//! heap bounded by `skip + limit`, or the streamed aggregate fold. An Expand
//! below it runs over its input in chunks, so what is held at any time is
//! one chunk of its output, never the whole expansion.
//!
//! Late materialisation under a top-k: when only Filters sit between the
//! outermost Expand and the TopN, and those Filters and the sort keys read
//! the Expand's endpoint only through property access, the endpoint is
//! bound with just those properties (or as an id-only stub when they read
//! none) while the heap is built; the rows that survive are then bound as
//! the plain path binds them, by one batched read of their endpoints.
//!
//! Exactness: every stage is per row and an Expand emits the rows of each
//! input row together and in input order, so the concatenated chunk outputs
//! are the plain path's rows in the plain path's order. The heap breaks key
//! ties by that position, like `bounded_topk`, and the fold is the one the
//! plain aggregate runs. Rows the pipeline streams are not held, so they are
//! not counted against the row cap; a chunk's own expansion still is, and
//! the deadline and the memory budget apply throughout.
//! `NAMIDB_STREAM_PIPE=0` restores the materialising path.
//!
//! 3.7 (`exec::id_pipe`): the consumers only read the rows of the outermost
//! Expand, which binds every edge into one reused copy of its input row; the
//! stages above it run on that borrowed row, a top-k copies a row only when
//! it enters the heap, and the fold copies what it keeps.

use std::borrow::Cow;
use std::cell::Cell;
use std::cmp::Ordering;
use std::collections::{BTreeSet, BinaryHeap, HashMap};
use std::sync::atomic::{AtomicU64, Ordering as AtomicOrdering};
use std::sync::OnceLock;

use futures::future::BoxFuture;
use futures::FutureExt;
use namidb_core::id::NodeId;
use namidb_storage::read::ProjectedNodeFilter;
use namidb_storage::Snapshot;

use super::endpoint_prefilter::{EndpointPrefilter, TopKCut};
use super::expr::{evaluate, order_for_sort, Params};
use super::row::Row;
use super::value::RuntimeValue;
use super::walker::{
    aggregate_accounting_enabled, aggregations_fold, aggregations_stream,
    execute_expand_projected_into, execute_inner_with_routing, project_row_streamed,
    projected_node, should_skip_target_materialize, ExecError, ExpandEmit, ExpandSink,
    ExpandSinkRef, PlanRouting, StreamFold,
};
use crate::parser::{Expression, ExpressionKind, RelationshipDirection};
use crate::plan::logical::{AggregateExpr, LogicalPlan, OrderKey, ProjectionItem};
use crate::plan::ShortestMode;

/// Environment switch; `0` / `off` / `false` disables the pipeline.
pub const STREAM_PIPE_ENV: &str = "NAMIDB_STREAM_PIPE";

thread_local! {
    static OVERRIDE: Cell<Option<bool>> = const { Cell::new(None) };
}

/// Whether the streamed pipeline is on for this thread.
pub fn stream_pipe_enabled() -> bool {
    if let Some(forced) = OVERRIDE.with(Cell::get) {
        return forced;
    }
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        !matches!(
            std::env::var(STREAM_PIPE_ENV)
                .ok()
                .map(|raw| raw.trim().to_ascii_lowercase())
                .as_deref(),
            Some("0" | "off" | "false" | "legacy")
        )
    })
}

/// Force the pipeline on or off for the calling thread (`None` restores the
/// process setting), for differential tests.
pub fn set_stream_pipe_for_tests(enabled: Option<bool>) {
    OVERRIDE.with(|cell| cell.set(enabled));
}

static TOPN_RUNS: AtomicU64 = AtomicU64::new(0);
static TOPN_LATE_RUNS: AtomicU64 = AtomicU64::new(0);
static AGGREGATE_RUNS: AtomicU64 = AtomicU64::new(0);

/// Times the pipeline served a top-k, a top-k with late endpoint binding,
/// and an aggregate, since the process started (for route tests).
pub fn stream_pipe_counts() -> (u64, u64, u64) {
    (
        TOPN_RUNS.load(AtomicOrdering::Relaxed),
        TOPN_LATE_RUNS.load(AtomicOrdering::Relaxed),
        AGGREGATE_RUNS.load(AtomicOrdering::Relaxed),
    )
}

/// Input rows of the first chunk of an inner Expand.
const FIRST_CHUNK_ROWS: usize = 1_024;
/// Chunks of an inner Expand stay near this many output rows.
const CHUNK_TARGET_OUTPUT: usize = 131_072;
const MAX_CHUNK_ROWS: usize = 16_384;
/// Endpoints one hydration read asks for.
const HYDRATE_CHUNK: usize = 4_096;

struct ExpandStage<'p> {
    source: &'p str,
    edge_type: Option<&'p [String]>,
    direction: RelationshipDirection,
    rel_alias: Option<&'p str>,
    target_alias: &'p str,
    target_labels: &'p [String],
    optional: bool,
    back_reference: bool,
    unique_rels: &'p crate::plan::UniqueRels,
}

enum Stage<'p> {
    Filter(&'p Expression),
    Project {
        items: &'p [ProjectionItem],
        discard: bool,
    },
    Expand(ExpandStage<'p>),
}

/// The pipeline under an operator: the base and the stages, innermost
/// first. At least one Expand; the outermost one is not a back-reference.
struct Pipe<'p> {
    base: &'p LogicalPlan,
    stages: Vec<Stage<'p>>,
    /// Index of the outermost Expand in `stages`.
    last_expand: usize,
}

fn pipe_of(plan: &LogicalPlan) -> Option<Pipe<'_>> {
    let mut stages = Vec::new();
    let mut cursor = plan;
    loop {
        match cursor {
            LogicalPlan::Filter { input, predicate } => {
                stages.push(Stage::Filter(predicate));
                cursor = input;
            }
            LogicalPlan::Project {
                input,
                items,
                distinct: false,
                discard_input_bindings,
            } => {
                stages.push(Stage::Project {
                    items,
                    discard: *discard_input_bindings,
                });
                cursor = input;
            }
            LogicalPlan::Expand {
                input,
                source,
                edge_type,
                direction,
                rel_alias,
                target_alias,
                target_labels,
                length: None,
                optional,
                back_reference,
                shortest: ShortestMode::None,
                path_binding: None,
                unique_rels,
            } => {
                stages.push(Stage::Expand(ExpandStage {
                    source,
                    edge_type: edge_type.as_deref(),
                    direction: *direction,
                    rel_alias: rel_alias.as_deref(),
                    target_alias,
                    target_labels,
                    optional: *optional,
                    back_reference: *back_reference,
                    unique_rels,
                }));
                cursor = input;
            }
            _ => break,
        }
    }
    stages.reverse();
    let last_expand = stages
        .iter()
        .rposition(|stage| matches!(stage, Stage::Expand(_)))?;
    if let Stage::Expand(expand) = &stages[last_expand] {
        if expand.back_reference {
            return None;
        }
    }
    Some(Pipe {
        base: cursor,
        stages,
        last_expand,
    })
}

/// Whether `plan` is a chain of hops the pipeline runs (3.7): the fused
/// single-hop aggregate leaves seeds of that shape to
/// [`try_streamed_aggregate`].
pub(crate) fn streams_chain(plan: &LogicalPlan) -> bool {
    stream_pipe_enabled() && pipe_of(plan).is_some()
}

/// How the outermost Expand binds its endpoint.
#[derive(Clone, Copy)]
struct LastBinding<'r> {
    skip_materialize: bool,
    projection: Option<&'r BTreeSet<String>>,
    /// 3.7: a streamed top-k's running cut over the endpoint.
    cut: Option<&'r TopKCut<'r>>,
}

/// Apply the per-row stages `stages` to `row`; `None` when a Filter drops it.
fn apply_row_stages(
    stages: &[Stage<'_>],
    row: Row,
    params: &Params,
) -> Result<Option<Row>, ExecError> {
    let mut row = row;
    for stage in stages {
        match stage {
            Stage::Filter(predicate) => {
                if evaluate(predicate, &row, params)?.as_bool() != Some(true) {
                    return Ok(None);
                }
            }
            Stage::Project { items, discard } => {
                row = project_row_streamed(row, items, *discard, params)?;
            }
            Stage::Expand(_) => unreachable!("only per-row stages are applied row by row"),
        }
    }
    Ok(Some(row))
}

/// [`apply_row_stages`] over a row the caller keeps: a Filter reads it in
/// place and only a projection builds a row of its own (3.7).
fn apply_row_stages_ref<'r>(
    stages: &[Stage<'_>],
    row: &'r Row,
    params: &Params,
) -> Result<Option<Cow<'r, Row>>, ExecError> {
    let mut row = Cow::Borrowed(row);
    for stage in stages {
        match stage {
            Stage::Filter(predicate) => {
                if evaluate(predicate, &row, params)?.as_bool() != Some(true) {
                    return Ok(None);
                }
            }
            Stage::Project { items, discard } => {
                row = Cow::Owned(match row {
                    Cow::Borrowed(row) if *discard => project_borrowed(row, items, params)?,
                    row => project_row_streamed(row.into_owned(), items, *discard, params)?,
                });
            }
            Stage::Expand(_) => unreachable!("only per-row stages are applied row by row"),
        }
    }
    Ok(Some(row))
}

/// A projection that discards the input bindings, over a row the caller
/// keeps: the row [`project_row_streamed`] builds from a copy of it (every
/// item evaluated against the input row, in order, before any is bound, and
/// the same one-row memory check), without the copy.
fn project_borrowed(
    row: &Row,
    items: &[ProjectionItem],
    params: &Params,
) -> Result<Row, ExecError> {
    if !crate::exec::memory::meter_carry_enabled() {
        return project_row_streamed(row.clone(), items, true, params);
    }
    let mut values = Vec::with_capacity(items.len());
    for item in items {
        values.push(evaluate(&item.expression, row, params)?);
    }
    let mut out = Row::new();
    for (item, value) in items.iter().zip(values) {
        out.set(item.alias.clone(), value);
    }
    if crate::exec::memory::memory_scoped() {
        let bytes = crate::exec::memory::estimate_row_bytes(&out)
            .saturating_add(crate::exec::memory::alloc_bytes(std::mem::size_of::<Row>()));
        if bytes >= crate::exec::memory::METER_FLUSH_BYTES {
            crate::exec::memory::check_transient(bytes)?;
        }
    }
    Ok(out)
}

/// 3.7 (`exec::id_chain`): the stages from `at` are two or more hops up to
/// the outermost Expand, Filters, then a projection that discards the
/// input and reads nothing the hops bind. Every row one input row yields
/// then projects to the same row, so the hops are walked by id and that
/// row is handed on once per path whose Filters hold. `false` when the
/// shape or the walk declines (nothing was handed on).
#[allow(clippy::too_many_arguments)]
async fn id_chain_tail(
    pipe: &Pipe<'_>,
    at: usize,
    rows: &[Row],
    snapshot: &Snapshot<'_>,
    params: &Params,
    last: LastBinding<'_>,
    sink: &mut ExpandSinkRef<'_>,
) -> Result<bool, ExecError> {
    use crate::exec::id_chain::{self, ChainHop, EndBinding};
    use crate::exec::subquery_memo::volatile_expression;
    if !id_chain::enabled() || last.cut.is_some() || rows.is_empty() {
        return Ok(false);
    }
    let mut hops: Vec<ChainHop<'_>> = Vec::new();
    for stage in &pipe.stages[at..=pipe.last_expand] {
        let Stage::Expand(expand) = stage else {
            return Ok(false);
        };
        if expand.optional || expand.back_reference {
            return Ok(false);
        }
        hops.push(ChainHop {
            source: expand.source,
            edge_type: expand.edge_type,
            direction: expand.direction,
            rel_alias: expand.rel_alias,
            target_alias: expand.target_alias,
            target_labels: expand.target_labels,
            unique_rels: expand.unique_rels,
        });
    }
    if hops.len() < 2 || !id_chain::chain_ok(&hops) {
        return Ok(false);
    }
    let mut filters: Vec<&Expression> = Vec::new();
    let mut next = pipe.last_expand + 1;
    while let Some(Stage::Filter(predicate)) = pipe.stages.get(next) {
        filters.push(predicate);
        next += 1;
    }
    let Some(Stage::Project {
        items,
        discard: true,
    }) = pipe.stages.get(next)
    else {
        return Ok(false);
    };
    let end_alias = hops[hops.len() - 1].target_alias;
    let bound = id_chain::chain_bound(&hops);
    let mut not_end = bound.clone();
    not_end.remove(end_alias);
    let end_only: BTreeSet<&str> = [end_alias].into_iter().collect();
    if filters
        .iter()
        .any(|f| !id_chain::reads_none_of(f, &not_end) || volatile_expression(f))
        || items.iter().any(|item| {
            !id_chain::reads_none_of(&item.expression, &bound)
                || volatile_expression(&item.expression)
        })
    {
        return Ok(false);
    }
    let after = &pipe.stages[next..];
    for stage in &after[1..] {
        let volatile = match stage {
            Stage::Filter(predicate) => volatile_expression(predicate),
            Stage::Project { items, .. } => items
                .iter()
                .any(|item| volatile_expression(&item.expression)),
            Stage::Expand(_) => true,
        };
        if volatile {
            return Ok(false);
        }
    }
    let end = if filters
        .iter()
        .all(|f| id_chain::reads_none_of(f, &end_only))
    {
        EndBinding::Unread
    } else if last.skip_materialize {
        EndBinding::Stub
    } else {
        EndBinding::Projected(last.projection)
    };
    let mut probe = crate::exec::limits::DeadlineProbe::new();
    id_chain::count_paths(
        snapshot,
        &hops,
        rows,
        &filters,
        end,
        params,
        |row, _, paths| {
            if let Some(out) = apply_row_stages_ref(after, row, params)? {
                for _ in 0..paths {
                    probe.tick()?;
                    sink(&out)?;
                }
            }
            Ok(())
        },
    )
    .await
}

/// Run the stages from `at` over `rows`, handing every final row to `sink`
/// in the plain path's order.
#[allow(clippy::too_many_arguments)]
fn run_stages<'a>(
    pipe: &'a Pipe<'a>,
    at: usize,
    rows: Vec<Row>,
    snapshot: &'a Snapshot<'_>,
    params: &'a Params,
    routing: &'a PlanRouting,
    last: LastBinding<'a>,
    sink: &'a mut ExpandSinkRef<'_>,
) -> BoxFuture<'a, Result<(), ExecError>> {
    async move {
        let mut rows = rows;
        let mut at = at;
        // Per-row stages below the next Expand.
        while at < pipe.stages.len() && !matches!(pipe.stages[at], Stage::Expand(_)) {
            let next = pipe.stages[at..]
                .iter()
                .position(|stage| matches!(stage, Stage::Expand(_)))
                .map_or(pipe.stages.len(), |offset| at + offset);
            let mut kept = Vec::with_capacity(rows.len());
            let mut guard = crate::exec::limits::DeadlineProbe::new();
            for row in rows {
                guard.tick()?;
                if let Some(row) = apply_row_stages(&pipe.stages[at..next], row, params)? {
                    kept.push(row);
                }
            }
            rows = kept;
            at = next;
        }
        if at >= pipe.stages.len() {
            for row in &rows {
                sink(row)?;
            }
            return Ok(());
        }
        // 3.7 (`exec::id_chain`): a chain whose rows leave as constants is
        // counted by id.
        if id_chain_tail(pipe, at, &rows, snapshot, params, last, &mut *sink).await? {
            return Ok(());
        }
        let Stage::Expand(expand) = &pipe.stages[at] else {
            unreachable!("the loop above stops at an Expand");
        };
        // 3.7: the Filters right after this Expand that read only the
        // endpoint's properties also run on its decoded property pages.
        let leading_filters = |from: usize| -> Vec<&Expression> {
            pipe.stages[from..]
                .iter()
                .map_while(|stage| match stage {
                    Stage::Filter(predicate) => Some(*predicate),
                    _ => None,
                })
                .collect()
        };
        // 3.8 (`exec::rel_prefilter`): the hop's relationship read, with the
        // same leading Filters decided on each relationship as it is read.
        let rel_filters = leading_filters(at + 1);
        let rel_read = crate::exec::rel_prefilter::RelRead::build(
            expand.rel_alias,
            true,
            expand.optional,
            routing.edge_read_mode(expand.rel_alias, None),
            routing.rel_projection(expand.rel_alias, None),
            &rel_filters,
            params,
        );
        if at == pipe.last_expand {
            let after = &pipe.stages[at + 1..];
            let prefilter = if last.skip_materialize {
                None
            } else {
                EndpointPrefilter::build_with_cut(
                    &leading_filters(at + 1),
                    expand.target_alias,
                    last.projection,
                    params,
                    last.cut,
                )
            };
            let mut forward = |row: &Row| -> Result<(), ExecError> {
                if let Some(row) = apply_row_stages_ref(after, row, params)? {
                    sink(&row)?;
                }
                Ok(())
            };
            let borrowed = crate::exec::id_pipe::enabled();
            // 3.7 (`exec::late_expand`): under a top-k's cut the rows enter
            // the hop in growing chunks, so the cut the heap set on the
            // earlier chunks prunes the endpoint reads of the later ones.
            let mut chunks = super::late_expand::CutChunks::new(rows, last.cut.is_some());
            let mut first = true;
            while let Some(rows) = chunks.next_chunk(first) {
                first = false;
                crate::exec::limits::check_deadline()?;
                let leftover = {
                    // 3.7 (`exec::id_pipe`): the stages above and the consumer
                    // only read the hop's rows.
                    let mut owned;
                    let emit = if borrowed {
                        let forward: &mut ExpandSinkRef<'_> = &mut forward;
                        ExpandEmit::Borrowed(forward)
                    } else {
                        owned = |row: Row| forward(&row);
                        let owned: &mut ExpandSink<'_> = &mut owned;
                        ExpandEmit::Owned(owned)
                    };
                    let expanded = execute_expand_projected_into(
                        rows,
                        expand.source,
                        expand.edge_type,
                        expand.direction,
                        expand.rel_alias,
                        expand.target_alias,
                        expand.target_labels,
                        None,
                        expand.optional,
                        false,
                        ShortestMode::None,
                        None,
                        expand.unique_rels,
                        snapshot,
                        routing.edge_read_mode(expand.rel_alias, None),
                        last.skip_materialize,
                        None,
                        false,
                        last.projection,
                        None,
                        Some(emit),
                        prefilter
                            .as_ref()
                            .map(|filter| filter as &dyn ProjectedNodeFilter),
                        None,
                        rel_read.as_ref(),
                        None,
                    );
                    expanded.await?
                };
                for row in &leftover {
                    forward(row)?;
                }
            }
            return Ok(());
        }
        // An inner Expand: run it chunk by chunk and stream each chunk on.
        let skip_materialize = should_skip_target_materialize(
            routing,
            expand.target_alias,
            None,
            None,
            expand.back_reference,
        );
        let projection = routing.target_projection(expand.target_alias, None);
        let prefilter = if skip_materialize {
            None
        } else {
            EndpointPrefilter::build(
                &leading_filters(at + 1),
                expand.target_alias,
                projection,
                params,
            )
        };
        // 3.7 (`exec::id_pipe`): the Filters right after this Expand read its
        // rows in place, and only the rows they keep are copied into the
        // chunk handed on (the stages after the Filters start from there).
        let after_filters = leading_filters(at + 1);
        let borrowed = crate::exec::id_pipe::enabled() && !after_filters.is_empty();
        let mut chunk = FIRST_CHUNK_ROWS;
        let mut rest = rows.into_iter().peekable();
        while rest.peek().is_some() {
            crate::exec::limits::check_deadline()?;
            let input: Vec<Row> = rest.by_ref().take(chunk).collect();
            let seeds = input.len();
            let prefilter = prefilter
                .as_ref()
                .map(|filter| filter as &dyn ProjectedNodeFilter);
            let (produced, next, out) = if borrowed {
                let mut kept: Vec<Row> = Vec::new();
                let mut meter = crate::exec::memory::GrowthMeter::new();
                let mut seen = 0usize;
                let mut keep = |row: &Row| -> Result<(), ExecError> {
                    seen += 1;
                    for predicate in &after_filters {
                        if evaluate(predicate, row, params)?.as_bool() != Some(true) {
                            return Ok(());
                        }
                    }
                    kept.push(row.clone());
                    if kept.len().is_multiple_of(1_024) {
                        crate::exec::limits::check_row_cap(kept.len())?;
                        meter.observe(&kept)?;
                    }
                    Ok(())
                };
                let leftover = {
                    let sink: &mut ExpandSinkRef<'_> = &mut keep;
                    execute_expand_projected_into(
                        input,
                        expand.source,
                        expand.edge_type,
                        expand.direction,
                        expand.rel_alias,
                        expand.target_alias,
                        expand.target_labels,
                        None,
                        expand.optional,
                        expand.back_reference,
                        ShortestMode::None,
                        None,
                        expand.unique_rels,
                        snapshot,
                        routing.edge_read_mode(expand.rel_alias, None),
                        skip_materialize,
                        None,
                        false,
                        projection,
                        None,
                        Some(ExpandEmit::Borrowed(sink)),
                        prefilter,
                        None,
                        rel_read.as_ref(),
                        None,
                    )
                    .await?
                };
                for row in &leftover {
                    keep(row)?;
                }
                crate::exec::limits::check_row_cap(kept.len())?;
                meter.observe(&kept)?;
                (kept, at + 1 + after_filters.len(), seen)
            } else {
                let produced = execute_expand_projected_into(
                    input,
                    expand.source,
                    expand.edge_type,
                    expand.direction,
                    expand.rel_alias,
                    expand.target_alias,
                    expand.target_labels,
                    None,
                    expand.optional,
                    expand.back_reference,
                    ShortestMode::None,
                    None,
                    expand.unique_rels,
                    snapshot,
                    routing.edge_read_mode(expand.rel_alias, None),
                    skip_materialize,
                    None,
                    false,
                    projection,
                    None,
                    None,
                    prefilter,
                    None,
                    rel_read.as_ref(),
                    None,
                )
                .await?;
                let out = produced.len();
                (produced, at + 1, out)
            };
            run_stages(
                pipe, next, produced, snapshot, params, routing, last, &mut *sink,
            )
            .await?;
            // Keep the next chunk's output near the target.
            chunk = if out > CHUNK_TARGET_OUTPUT {
                (chunk / 2).max(1)
            } else if out.saturating_mul(4) < CHUNK_TARGET_OUTPUT && seeds == chunk {
                chunk.saturating_mul(2).min(MAX_CHUNK_ROWS)
            } else {
                chunk
            };
        }
        Ok(())
    }
    .boxed()
}

/// Expression forms whose reads are all visible to [`endpoint_properties`].
fn plain(expr: &Expression) -> bool {
    match &expr.kind {
        ExpressionKind::Literal(_) | ExpressionKind::Variable(_) | ExpressionKind::Parameter(_) => {
            true
        }
        ExpressionKind::Property(access) => plain(&access.target),
        ExpressionKind::Index { target, index } => plain(target) && plain(index),
        ExpressionKind::Range { target, from, to } => {
            plain(target) && from.as_deref().is_none_or(plain) && to.as_deref().is_none_or(plain)
        }
        ExpressionKind::Unary { expr, .. } | ExpressionKind::IsNull { expr, .. } => plain(expr),
        ExpressionKind::Binary { left, right, .. } => plain(left) && plain(right),
        ExpressionKind::In { item, list } => plain(item) && plain(list),
        ExpressionKind::StringTest {
            target, pattern, ..
        } => plain(target) && plain(pattern),
        ExpressionKind::FunctionCall { args, .. } => args.iter().all(plain),
        ExpressionKind::Case {
            scrutinee,
            branches,
            otherwise,
        } => {
            scrutinee.as_deref().is_none_or(plain)
                && branches.iter().all(|b| plain(&b.when) && plain(&b.then))
                && otherwise.as_deref().is_none_or(plain)
        }
        ExpressionKind::List(items) => items.iter().all(plain),
        ExpressionKind::Map(map) => map.entries.iter().all(|(_, v)| plain(v)),
        _ => false,
    }
}

/// Add to `out` the properties of `alias` that `expr` reads; `false` when
/// `expr` reads `alias` other than through `alias.key`, or holds a form
/// whose reads are not visible.
fn endpoint_properties(expr: &Expression, alias: &str, out: &mut BTreeSet<String>) -> bool {
    fn visit(expr: &Expression, alias: &str, out: &mut BTreeSet<String>) -> bool {
        match &expr.kind {
            ExpressionKind::Literal(_) | ExpressionKind::Parameter(_) => true,
            ExpressionKind::Variable(id) => id.name != alias,
            ExpressionKind::Property(access) => match &access.target.kind {
                ExpressionKind::Variable(id) if id.name == alias => {
                    out.insert(access.key.name.clone());
                    true
                }
                _ => visit(&access.target, alias, out),
            },
            ExpressionKind::Index { target, index } => {
                visit(target, alias, out) && visit(index, alias, out)
            }
            ExpressionKind::Range { target, from, to } => {
                visit(target, alias, out)
                    && from.as_deref().is_none_or(|e| visit(e, alias, out))
                    && to.as_deref().is_none_or(|e| visit(e, alias, out))
            }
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
            ExpressionKind::FunctionCall { args, .. } => {
                args.iter().all(|arg| visit(arg, alias, out))
            }
            ExpressionKind::Case {
                scrutinee,
                branches,
                otherwise,
            } => {
                scrutinee.as_deref().is_none_or(|e| visit(e, alias, out))
                    && branches
                        .iter()
                        .all(|b| visit(&b.when, alias, out) && visit(&b.then, alias, out))
                    && otherwise.as_deref().is_none_or(|e| visit(e, alias, out))
            }
            ExpressionKind::List(items) => items.iter().all(|item| visit(item, alias, out)),
            ExpressionKind::Map(map) => map.entries.iter().all(|(_, v)| visit(v, alias, out)),
            _ => false,
        }
    }
    plain(expr) && visit(expr, alias, out)
}

/// Heap element: key values, plain-path position, the row.
struct Item {
    vals: Vec<RuntimeValue>,
    pos: usize,
    row: Row,
    descs: std::sync::Arc<[bool]>,
}
/// The heap order of two items' keys and positions.
fn key_order(
    vals: &[RuntimeValue],
    pos: usize,
    other_vals: &[RuntimeValue],
    other_pos: usize,
    descs: &[bool],
) -> Ordering {
    for (i, &desc) in descs.iter().enumerate() {
        let o = order_for_sort(&vals[i], &other_vals[i], desc);
        if o != Ordering::Equal {
            return o;
        }
    }
    pos.cmp(&other_pos)
}

impl Ord for Item {
    fn cmp(&self, other: &Self) -> Ordering {
        key_order(&self.vals, self.pos, &other.vals, other.pos, &self.descs)
    }
}
impl PartialOrd for Item {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl PartialEq for Item {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}
impl Eq for Item {}

/// `TopN { keys, skip, limit }` over a streamed pipeline, or `None` when the
/// shape does not qualify (the caller runs the plain path). Returns the
/// window, SKIP applied. With `chains_only`, only pipelines of two or more
/// Expands (the caller tries the paged single hop of `exec::rel_page` next,
/// then this route again for the single hops that one leaves).
#[allow(clippy::too_many_arguments)]
pub(crate) async fn try_streamed_topn(
    input: &LogicalPlan,
    keys: &[OrderKey],
    skip: usize,
    limit: usize,
    snapshot: &Snapshot<'_>,
    params: &Params,
    outer: Option<&Row>,
    routing: &PlanRouting,
    chains_only: bool,
) -> Result<Option<Vec<Row>>, ExecError> {
    // `NAMIDB_REL_PAGE_LATE=0` (the 3.5.5 paged-expansion path) turns the
    // late-binding routes of a top-k over an expansion off together.
    if !stream_pipe_enabled()
        || !super::traversal_work::enabled(super::traversal_work::Switch::RelPageLate)
        || keys.is_empty()
        || limit == usize::MAX
    {
        return Ok(None);
    }
    let bound = skip.saturating_add(limit);
    if bound == 0 || bound == usize::MAX {
        return Ok(None);
    }
    let Some(pipe) = pipe_of(input) else {
        return Ok(None);
    };
    let expands = pipe
        .stages
        .iter()
        .filter(|stage| matches!(stage, Stage::Expand(_)))
        .count();
    if chains_only && expands < 2 {
        return Ok(None);
    }
    let Stage::Expand(last) = &pipe.stages[pipe.last_expand] else {
        unreachable!("last_expand indexes an Expand");
    };
    let target = last.target_alias;
    let plain_skip = should_skip_target_materialize(routing, target, None, None, false);
    let plain_projection = routing.target_projection(target, None);
    // Late binding: only Filters above the outermost Expand, and they and
    // the keys read the endpoint by property only.
    let mut slim: Option<BTreeSet<String>> = None;
    if !plain_skip && !routing.reads_row_labels(target) {
        let mut props = BTreeSet::new();
        let filters_ok = pipe.stages[pipe.last_expand + 1..]
            .iter()
            .all(|stage| match stage {
                Stage::Filter(predicate) => endpoint_properties(predicate, target, &mut props),
                _ => false,
            });
        if filters_ok
            && keys
                .iter()
                .all(|key| endpoint_properties(&key.expression, target, &mut props))
        {
            slim = Some(props);
        }
    }
    // 3.7: keys that read only the endpoint's properties give the read a
    // running cut (`exec::endpoint_prefilter::TopKCut`).
    let cut = match &slim {
        Some(props) if !props.is_empty() => {
            let keyed: Vec<(&Expression, bool)> = keys
                .iter()
                .map(|k| {
                    (
                        &k.expression,
                        matches!(k.direction, crate::parser::OrderDirection::Desc),
                    )
                })
                .collect();
            TopKCut::new(&keyed, target)
        }
        _ => None,
    };
    let last_binding = match &slim {
        Some(props) if props.is_empty() => LastBinding {
            skip_materialize: true,
            projection: None,
            cut: None,
        },
        Some(props) => LastBinding {
            skip_materialize: false,
            projection: Some(props),
            cut: cut.as_ref(),
        },
        None => LastBinding {
            skip_materialize: plain_skip,
            projection: plain_projection,
            cut: None,
        },
    };

    let base = execute_inner_with_routing(pipe.base, snapshot, params, outer, routing).await?;
    TOPN_RUNS.fetch_add(1, AtomicOrdering::Relaxed);
    if crate::exec::id_pipe::enabled() {
        crate::exec::id_pipe::record_borrowed_run();
    }
    let descs: std::sync::Arc<[bool]> = keys
        .iter()
        .map(|k| matches!(k.direction, crate::parser::OrderDirection::Desc))
        .collect();
    let mut heap: BinaryHeap<Item> = BinaryHeap::with_capacity(bound.min(4_096));
    let mut pos = 0usize;
    // The heap holds up to `skip + limit` rows: while it grows, it counts
    // against the row cap and the memory budget like the rows the plain
    // path would have materialised (a large SKIP keeps every skipped row).
    let mut meter = crate::exec::memory::GrowthMeter::new();
    // The row is copied only when it enters the heap (3.7).
    let mut push = |row: &Row| -> Result<(), ExecError> {
        let mut vals = Vec::with_capacity(keys.len());
        for key in keys {
            vals.push(evaluate(&key.expression, row, params)?);
        }
        if heap.len() < bound {
            crate::exec::limits::check_row_cap(heap.len() + 1)?;
            meter.add(crate::exec::memory::estimate_row_bytes(row))?;
        }
        let at = pos;
        pos += 1;
        let changed = if heap.len() < bound {
            heap.push(Item {
                vals,
                pos: at,
                row: row.clone(),
                descs: descs.clone(),
            });
            true
        } else {
            let worst = heap.peek().expect("a positive bound keeps a heap item");
            if key_order(&vals, at, &worst.vals, worst.pos, &descs) == Ordering::Less {
                heap.pop();
                heap.push(Item {
                    vals,
                    pos: at,
                    row: row.clone(),
                    descs: descs.clone(),
                });
                true
            } else {
                false
            }
        };
        if changed && heap.len() == bound {
            if let (Some(cut), Some(worst)) = (cut.as_ref(), heap.peek()) {
                cut.tighten(&worst.vals);
            }
        }
        Ok(())
    };
    {
        let sink: &mut ExpandSinkRef<'_> = &mut push;
        run_stages(
            &pipe,
            0,
            base,
            snapshot,
            params,
            routing,
            last_binding,
            sink,
        )
        .await?;
    }
    let mut items = heap.into_vec();
    items.sort();
    let mut window: Vec<Row> = items.into_iter().skip(skip).map(|it| it.row).collect();
    if slim.is_some() {
        // Bind the survivors' endpoints exactly as the plain path does.
        let mut ids: Vec<NodeId> = Vec::new();
        let mut seen = std::collections::HashSet::new();
        for row in &window {
            if let Some(RuntimeValue::Node(n)) = row.get(target) {
                if seen.insert(n.id) {
                    ids.push(n.id);
                }
            }
        }
        let mut views: HashMap<NodeId, namidb_storage::NodeView> =
            HashMap::with_capacity(ids.len());
        for chunk in ids.chunks(HYDRATE_CHUNK) {
            crate::exec::limits::check_deadline()?;
            // 3.7: a projected binding reads only the properties it keeps.
            let fetched = match plain_projection {
                Some(keep) => snapshot.batch_lookup_nodes_projected(chunk, keep).await?,
                None => snapshot.batch_lookup_nodes("", chunk).await?,
            };
            for (id, view) in chunk.iter().zip(fetched) {
                // Proven by the expansion; a disagreement takes the plain path.
                let Some(view) = view else {
                    return Ok(None);
                };
                views.insert(*id, view);
            }
        }
        for row in &mut window {
            let id = match row.get(target) {
                Some(RuntimeValue::Node(n)) => n.id,
                _ => continue,
            };
            row.set(
                target.to_string(),
                projected_node(views[&id].clone(), plain_projection),
            );
        }
        TOPN_LATE_RUNS.fetch_add(1, AtomicOrdering::Relaxed);
    }
    Ok(Some(window))
}

/// `Aggregate { group_by, aggregations }` over a streamed pipeline, or
/// `None` when the shape does not qualify. Only the shapes the fused
/// single-hop aggregate does not take reach here (a Project among the
/// stages, or more than one Expand).
pub(crate) async fn try_streamed_aggregate(
    input: &LogicalPlan,
    group_by: &[(Expression, String)],
    aggregations: &[(String, AggregateExpr)],
    snapshot: &Snapshot<'_>,
    params: &Params,
    outer: Option<&Row>,
    routing: &PlanRouting,
) -> Result<Option<Vec<Row>>, ExecError> {
    if !stream_pipe_enabled()
        || !crate::exec::plan_limits::enabled(
            crate::exec::plan_limits::Switch::ExpandAggregateStream,
        )
        || !aggregate_accounting_enabled()
        || !(aggregations_stream(aggregations) || aggregations_fold(aggregations))
    {
        return Ok(None);
    }
    let Some(pipe) = pipe_of(input) else {
        return Ok(None);
    };
    // A single hop under Filters only is the fused aggregate's shape: leave
    // it to that route.
    let fused_shape = pipe.last_expand == 0
        && pipe.stages[1..]
            .iter()
            .all(|stage| matches!(stage, Stage::Filter(_)));
    if fused_shape {
        return Ok(None);
    }
    let Stage::Expand(last) = &pipe.stages[pipe.last_expand] else {
        unreachable!("last_expand indexes an Expand");
    };
    let last_binding = LastBinding {
        cut: None,
        skip_materialize: should_skip_target_materialize(
            routing,
            last.target_alias,
            None,
            None,
            false,
        ),
        projection: routing.target_projection(last.target_alias, None),
    };
    let base = execute_inner_with_routing(pipe.base, snapshot, params, outer, routing).await?;
    AGGREGATE_RUNS.fetch_add(1, AtomicOrdering::Relaxed);
    if crate::exec::id_pipe::enabled() {
        crate::exec::id_pipe::record_borrowed_run();
    }
    let mut fold = StreamFold::new(group_by, aggregations, params);
    let mut read = 0usize;
    // The fold's state moves into the charged total as it grows, so the
    // Expand's meters and the storage reads see it too.
    let mut charged = 0usize;
    let outcome = {
        let mut process = |row: &Row| -> Result<(), ExecError> {
            read += 1;
            fold.fold(row)?;
            let grown = fold.meter.bytes();
            if grown >= crate::exec::memory::METER_FLUSH_BYTES {
                crate::exec::memory::exchange(0, grown)?;
                fold.meter.release(grown);
                charged = charged.saturating_add(grown);
            }
            Ok(())
        };
        let sink: &mut ExpandSinkRef<'_> = &mut process;
        run_stages(
            &pipe,
            0,
            base,
            snapshot,
            params,
            routing,
            last_binding,
            sink,
        )
        .await
    };
    outcome.map_err(|e| crate::exec::memory::attribute(e, "Aggregate", Some(read)))?;
    // `finish` accounts the groups once, as output.
    crate::exec::memory::exchange(charged, 0)?;
    fold.finish().map(Some)
}
