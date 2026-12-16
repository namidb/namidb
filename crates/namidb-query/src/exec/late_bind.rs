//! Late binding across `Aggregate` and `TopN` (3.8).
//!
//! LDBC ic7 groups every like of a person's messages by the liker and keeps
//! each liker's latest like (`WITH liker, head(collect({msg: message, ...}))`),
//! then returns twenty rows. 3.7 bound every liker with the properties the
//! final projection reads, and every message whole (it is put in a map, so
//! the projection analysis sees a whole-value use), on every like row,
//! although nothing below the grouping reads more than `message.id` (a sort
//! key) and the identity of the liker.
//!
//! This analysis finds, for an Expand target `x` on the plan's main chain,
//! the highest grouping or top-k (`R`) below which `x` is read only
//! * by identity: a grouping key, `=` / `<>` / `IN`, `IS [NOT] NULL`,
//!   `count()`, `id()` / `elementId()`, `DISTINCT`, the source of a further
//!   hop, a correlated subquery that reads it the same way;
//! * by passing its value on: a bare name, a map or list literal, `collect()`,
//!   the argument of a `FirstBy` fold, `head()` / `last()` / an index of
//!   such a list, a key of such a map, `UNWIND`;
//! * through property reads, whose properties are then bound below `R`.
//!
//! `x` is then bound below `R` with only the properties read there (as an
//! id-only stub when there are none: its Expand still proves its labels or
//! its existence), and the rows `R` hands up are hydrated by one batched read
//! of the distinct nodes they hold, with the properties the plain path binds
//! (`projection_pushdown::required_node_properties`). Each value that may
//! hold `x`'s node is tracked with its shape (the node, a list of them, a map
//! key holding one), so a node inside `latestLike.msg` is hydrated too.
//! Among several candidate operators, the highest one that adds no property
//! read is taken (ic7: the liker is hydrated above the grouping, not above
//! the top-k, because the top-k sorts by `liker.id`).
//!
//! Exactness: a stub answers every identity read as the node does (nodes
//! compare, group and deduplicate by id), the properties read below `R` are
//! bound as the plain path binds them, and above `R` every value that may
//! hold the node holds the node exactly as the plain path binds it (the same
//! projected read, full label set). Within one snapshot a proven node cannot
//! vanish; if the read does not return it the statement fails rather than
//! answer with a stub.
//!
//! Only read-only plans, on the flat executor; only the main chain of
//! single-input operators (`Filter`, `Project`, `Aggregate`, `TopN`,
//! `Distinct`, `Expand`, `Unwind`, `Apply` / `SemiApply` through their
//! input), and only an alias that one Expand binds and nothing else rebinds.
//! Anything else keeps the plain binding. The hydration runs where the
//! executor hands `R`'s rows to the operator above
//! (`walker::execute_inner_with_routing`), which every route takes: no route
//! consumes a grouping or a top-k from inside a larger fused shape.
//!
//! `NAMIDB_LATE_BIND=0` restores 3.7.

use std::cell::Cell;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;

use namidb_core::id::NodeId;
use namidb_storage::Snapshot;

use super::row::Row;
use super::value::RuntimeValue;
use super::walker::{projected_node, ExecError};
use crate::parser::{BinaryOp, Expression, ExpressionKind, Literal};
use crate::plan::logical::{AggregateExpr, LogicalPlan, RowCount};

/// Environment switch; `0` / `off` / `false` restores 3.7.
pub const LATE_BIND_ENV: &str = "NAMIDB_LATE_BIND";

thread_local! {
    static OVERRIDE: Cell<Option<bool>> = const { Cell::new(None) };
}

/// Override the switch on the CURRENT thread (`None` restores the process
/// setting). For differential tests.
pub fn set_for_tests(on: Option<bool>) {
    OVERRIDE.with(|cell| cell.set(on));
}

/// Whether late binding is on.
pub fn enabled() -> bool {
    if let Some(forced) = OVERRIDE.with(Cell::get) {
        return forced;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| !namidb_storage::background::env_flag_off(LATE_BIND_ENV))
}

static HYDRATIONS: AtomicU64 = AtomicU64::new(0);
static HYDRATED_NODES: AtomicU64 = AtomicU64::new(0);
static ROWS_SEEN: AtomicU64 = AtomicU64::new(0);
static PRUNED_ROWS: AtomicU64 = AtomicU64::new(0);
static FALLBACKS: AtomicU64 = AtomicU64::new(0);

/// Process totals of late binding.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LateBindCounts {
    /// Hydrations run (one per alias per operator and statement).
    pub hydrations: u64,
    /// Distinct nodes they read.
    pub nodes: u64,
    /// Rows they rewrote.
    pub rows: u64,
    /// Rows a top-k left out before hydrating, by its leading keys.
    pub pruned: u64,
    /// Top-ks that went back to their plain routes because the input they
    /// would rank passed [`materialise_bound`], the row cap or the memory
    /// budget.
    pub fallbacks: u64,
}

/// See [`LateBindCounts`].
pub fn late_bind_counts() -> LateBindCounts {
    LateBindCounts {
        hydrations: HYDRATIONS.load(Ordering::Relaxed),
        nodes: HYDRATED_NODES.load(Ordering::Relaxed),
        rows: ROWS_SEEN.load(Ordering::Relaxed),
        pruned: PRUNED_ROWS.load(Ordering::Relaxed),
        fallbacks: FALLBACKS.load(Ordering::Relaxed),
    }
}

/// rQ78-1: input rows a top-k that ranks late-bound nodes may materialise:
/// a multiple of its window, and at least [`MATERIALISE_MIN_ROWS`]. Past
/// that, it takes its 3.7 routes (a bounded heap) with the plain bindings,
/// so a large input costs at most this many rows of extra work and memory
/// instead of being held whole.
pub(crate) fn materialise_bound(skip: u64, limit: u64) -> usize {
    super::walker::row_count_as_usize(skip)
        .saturating_add(super::walker::row_count_as_usize(limit))
        .saturating_mul(MATERIALISE_WINDOW_FACTOR)
        .max(MATERIALISE_MIN_ROWS)
}

/// See [`materialise_bound`].
pub(crate) const MATERIALISE_MIN_ROWS: usize = 16_384;

/// See [`materialise_bound`].
pub(crate) const MATERIALISE_WINDOW_FACTOR: usize = 64;

/// Whether a top-k's input ends, through Filters and plain projections, in
/// an operator that holds all of its rows anyway: a grouping or a
/// `DISTINCT` (`ORDER BY count(*) DESC LIMIT k`, LDBC ic5). No 3.7 route
/// streams such an input into a bounded heap (they need a scan or an
/// expansion on top), they materialise it whole as well, so ranking it
/// late holds nothing more and [`materialise_bound`] does not apply. The
/// bound is a row cap on every operator of the input, so applying it here
/// stopped the groupings' own inputs and sent the statement through its
/// fallback, which did the whole work again (ic5 +40% on the box).
pub(crate) fn input_held_whole(input: &LogicalPlan) -> bool {
    let mut op = input;
    loop {
        match op {
            LogicalPlan::Filter { input, .. }
            | LogicalPlan::Project {
                input,
                distinct: false,
                ..
            } => op = input,
            LogicalPlan::Aggregate { .. }
            | LogicalPlan::Distinct { .. }
            | LogicalPlan::Project { distinct: true, .. } => return true,
            _ => return false,
        }
    }
}

pub(crate) fn record_fallback() {
    FALLBACKS.fetch_add(1, Ordering::Relaxed);
}

/// Where a tracked node sits inside a value.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Shape {
    /// The value is the node (or null).
    Node,
    /// A list whose elements have this shape (other elements are skipped).
    List(Box<Shape>),
    /// A map whose listed keys have these shapes.
    Map(BTreeMap<String, Shape>),
}

/// One alias to hydrate in the rows an operator hands up.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Hydration {
    pub(crate) alias: String,
    /// The properties the plain path binds (`None`: all of them).
    pub(crate) keep: Option<BTreeSet<String>>,
    /// The bindings that may hold the node there, with where it sits.
    pub(crate) carriers: Vec<(String, Shape)>,
    /// The properties bound below the operator (empty: id-only stub).
    pub(crate) below: BTreeSet<String>,
    /// The operator the hydration follows (or precedes), for EXPLAIN.
    pub(crate) after: &'static str,
    /// The hydration runs on the input of a top-k, before it ranks (its
    /// keys read the node), instead of on the rows it hands up.
    pub(crate) before: bool,
}

/// The analysis of one plan.
#[derive(Clone, Debug, Default)]
pub(crate) struct LatePlan {
    /// Per operator (by its address in the analysed plan): the hydrations of
    /// the rows it hands up.
    pub(crate) hooks: HashMap<usize, Vec<Hydration>>,
    /// Per top-k input operator (by address): the hydrations of the rows the
    /// top-k ranks, which it then reads materialised (see
    /// `walker::execute_topn_window`).
    pub(crate) pre_hooks: HashMap<usize, Vec<Hydration>>,
    /// Per late alias: the properties bound below its operator.
    pub(crate) below: BTreeMap<String, BTreeSet<String>>,
}

impl LatePlan {
    pub(crate) fn is_empty(&self) -> bool {
        self.hooks.is_empty() && self.pre_hooks.is_empty()
    }

    /// The hydrations of the rows the top-k over `input` ranks.
    pub(crate) fn pre_hook(&self, input: &LogicalPlan) -> Option<&[Hydration]> {
        if self.pre_hooks.is_empty() {
            return None;
        }
        self.pre_hooks
            .get(&(input as *const LogicalPlan as usize))
            .map(Vec::as_slice)
    }

    /// Every planned hydration.
    pub(crate) fn all(&self) -> impl Iterator<Item = &Hydration> {
        self.hooks.values().chain(self.pre_hooks.values()).flatten()
    }

    pub(crate) fn hook(&self, plan: &LogicalPlan) -> Option<&[Hydration]> {
        if self.hooks.is_empty() {
            return None;
        }
        self.hooks
            .get(&(plan as *const LogicalPlan as usize))
            .map(Vec::as_slice)
    }
}

/// Longest main chain [`analyze`] looks at (operators from the root down).
const MAX_SPINE: usize = 512;

/// Plan late bindings for `plan`. `node_projection` is the projection
/// analysis the Expand targets are bound with (an alias it does not list is
/// not read and needs nothing); `row_label_aliases` are aliases whose labels
/// a later Expand reads off the row (never late).
pub(crate) fn analyze(
    plan: &LogicalPlan,
    node_projection: &BTreeMap<String, Option<BTreeSet<String>>>,
    row_label_aliases: &BTreeSet<String>,
) -> LatePlan {
    let mut out = LatePlan::default();
    if !enabled() || plan.contains_write() || unsupported(plan) {
        return out;
    }
    let spine = spine_of(plan);
    // Each candidate walks the operators above its binding, so the analysis
    // is quadratic in the spine: a plan this long (a pattern of hundreds of
    // steps; written ones have a few) binds its nodes as usual.
    if spine.len() > MAX_SPINE {
        return out;
    }
    // Counted once for the whole plan: asking per spine hop walked the plan
    // once per hop (quadratic in a long pattern).
    let binder_counts = binders(plan);
    for (i, op) in spine.iter().enumerate() {
        let LogicalPlan::Expand {
            target_alias,
            back_reference: false,
            path_binding: None,
            shortest: crate::plan::ShortestMode::None,
            length,
            ..
        } = op
        else {
            continue;
        };
        if length
            .as_ref()
            .is_some_and(|l| l.min == 0 || l.min_param.is_some())
        {
            continue;
        }
        let alias = target_alias.as_str();
        if row_label_aliases.contains(alias) || out.below.contains_key(alias) {
            continue;
        }
        // Not read at all: it is already an id-only stub.
        let Some(keep) = node_projection.get(alias) else {
            continue;
        };
        if binder_counts.get(alias).copied().unwrap_or(0) != 1 {
            continue;
        }
        if let Some((at, before, below, carriers)) = choose(&spine[..i], alias) {
            if keep.as_ref().is_some_and(|keep| keep.is_subset(&below)) {
                continue; // nothing left to defer
            }
            let hook = spine[at];
            out.below.insert(alias.to_string(), below.clone());
            let hydration = Hydration {
                alias: alias.to_string(),
                keep: keep.clone(),
                carriers: carriers.into_iter().collect(),
                below,
                after: hook.operator_name(),
                before,
            };
            if before {
                // Keyed by the top-k's input (the next operator down).
                out.pre_hooks
                    .entry(spine[at + 1] as *const LogicalPlan as usize)
                    .or_default()
                    .push(hydration);
            } else {
                out.hooks
                    .entry(hook as *const LogicalPlan as usize)
                    .or_default()
                    .push(hydration);
            }
        }
    }
    out
}

/// Plans that hold an operator whose bindings this analysis does not model
/// anywhere (a name such an operator introduces could shadow a late alias).
fn unsupported(plan: &LogicalPlan) -> bool {
    matches!(
        plan,
        LogicalPlan::Union { .. }
            | LogicalPlan::CallProcedure { .. }
            | LogicalPlan::VectorSearch { .. }
            | LogicalPlan::MultiwayJoin { .. }
            | LogicalPlan::PatternList { .. }
    ) || plan.children().into_iter().any(unsupported)
}

/// The main chain from the root down: each operator's row input.
fn spine_of(plan: &LogicalPlan) -> Vec<&LogicalPlan> {
    let mut out = vec![plan];
    let mut at = plan;
    while let LogicalPlan::Filter { input, .. }
    | LogicalPlan::Project { input, .. }
    | LogicalPlan::Aggregate { input, .. }
    | LogicalPlan::TopN { input, .. }
    | LogicalPlan::Distinct { input }
    | LogicalPlan::Expand { input, .. }
    | LogicalPlan::Unwind { input, .. }
    | LogicalPlan::Apply { input, .. }
    | LogicalPlan::SemiApply { input, .. } = at
    {
        let next = input.as_ref();
        out.push(next);
        at = next;
    }
    out
}

/// For each alias, how many operators anywhere in `plan` give it a new
/// value (a bare `alias AS alias` pass-through does not count).
fn binders(plan: &LogicalPlan) -> HashMap<&str, usize> {
    fn passthrough(e: &Expression, alias: &str) -> bool {
        matches!(&e.kind, ExpressionKind::Variable(v) if v.name == alias)
    }
    fn visit<'p>(plan: &'p LogicalPlan, out: &mut HashMap<&'p str, usize>) {
        let mut bind = |alias: &'p str| *out.entry(alias).or_default() += 1;
        match plan {
            LogicalPlan::Expand {
                target_alias,
                back_reference,
                rel_alias,
                path_binding,
                ..
            } => {
                if !*back_reference {
                    bind(target_alias);
                }
                if let Some(r) = rel_alias {
                    bind(r);
                }
                if let Some(p) = path_binding {
                    bind(p);
                }
            }
            LogicalPlan::NodeScan { alias: a, .. }
            | LogicalPlan::NodeById { alias: a, .. }
            | LogicalPlan::NodeByPropertyValue { alias: a, .. }
            | LogicalPlan::NodeByPropertyTuple { alias: a, .. }
            | LogicalPlan::Unwind { alias: a, .. } => bind(a),
            LogicalPlan::Project { items, .. } => {
                for it in items {
                    if !passthrough(&it.expression, &it.alias) {
                        bind(&it.alias);
                    }
                }
            }
            LogicalPlan::Aggregate {
                group_by,
                aggregations,
                ..
            } => {
                for (e, a) in group_by {
                    if !passthrough(e, a) {
                        bind(a);
                    }
                }
                for (a, _) in aggregations {
                    bind(a);
                }
            }
            _ => {}
        }
        for child in plan.children() {
            visit(child, out);
        }
    }
    let mut out = HashMap::new();
    visit(plan, &mut out);
    out
}

type Carriers = BTreeMap<String, Shape>;

/// A place to hydrate: the operator (index into the chain above the
/// binding), whether before it (a top-k's input), the properties read below
/// that place, and the bindings holding the node there.
type Candidate = (usize, bool, BTreeSet<String>, Carriers);

/// The place where `alias` is hydrated (see [`Candidate`]). `above` runs
/// from the root down to the operator right above the binding Expand.
fn choose(above: &[&LogicalPlan], alias: &str) -> Option<Candidate> {
    let mut carriers: Carriers = BTreeMap::new();
    carriers.insert(alias.to_string(), Shape::Node);
    let mut reads = BTreeSet::new();
    let mut candidates: Vec<Candidate> = Vec::new();
    // Whether an operator other than a Filter or a plain projection sits
    // between the binding and the operator: a top-k right above its
    // expansion is the paged and streamed routes' shape (`exec::rel_page`,
    // `exec::stream_pipe`), which bind only the window already.
    let mut crossed = false;
    for j in (0..above.len()).rev() {
        let op = above[j];
        // A top-k whose keys read the node can hydrate the rows it ranks:
        // they are often far fewer than the expansion bound (ic11).
        // A top-k over a trailing hop whose keys read only what is bound
        // below the hop is left to `optimize::topn_below_expand`, which
        // ranks the hop's input and expands only the window.
        let limited_topk = crossed
            && matches!(op, LogicalPlan::TopN { input, keys, limit, .. }
                if !keys.is_empty()
                    && !matches!(limit, RowCount::Const(u64::MAX))
                    && crate::optimize::topn_below_expand::trailing_expand(input, keys).is_none());
        if limited_topk {
            candidates.push((j, true, reads.clone(), carriers.clone()));
        }
        if step(op, &mut carriers, &mut reads).is_err() {
            break;
        }
        if carriers.is_empty() {
            break;
        }
        let reduces = match op {
            // A grouping keeps one node per group when the node is a key or
            // the argument of a FirstBy fold; a `collect()` keeps them all,
            // so hydrating its lists saves nothing.
            LogicalPlan::Aggregate { aggregations, .. } => {
                !aggregations.iter().any(|(name, agg)| {
                    matches!(agg, AggregateExpr::Collect { .. }) && carriers.contains_key(name)
                })
            }
            LogicalPlan::TopN { limit, .. } => {
                crossed && !matches!(limit, RowCount::Const(u64::MAX))
            }
            _ => false,
        };
        if reduces {
            candidates.push((j, false, reads.clone(), carriers.clone()));
        }
        crossed |= !matches!(
            op,
            LogicalPlan::Filter { .. }
                | LogicalPlan::Project {
                    distinct: false,
                    ..
                }
        );
    }
    // The highest place that reads no more than the lowest one.
    let first_reads = candidates.first()?.2.clone();
    candidates
        .into_iter()
        .take_while(|(_, _, r, _)| *r == first_reads)
        .last()
}

/// Not expressible by this analysis: the node must be bound as usual.
#[derive(Debug)]
struct Opaque;

/// Follow the tracked values through one operator of the main chain.
fn step(
    op: &LogicalPlan,
    carriers: &mut Carriers,
    reads: &mut BTreeSet<String>,
) -> Result<(), Opaque> {
    match op {
        LogicalPlan::Filter { predicate, .. } => none(eval(predicate, carriers, reads)?),
        LogicalPlan::TopN { keys, .. } => {
            for key in keys {
                none(eval(&key.expression, carriers, reads)?)?;
            }
            Ok(())
        }
        LogicalPlan::Distinct { .. } => Ok(()),
        LogicalPlan::Project {
            items,
            distinct,
            discard_input_bindings,
            ..
        } => {
            let mut next = BTreeMap::new();
            for item in items {
                if let Some(shape) = eval(&item.expression, carriers, reads)? {
                    if *distinct && shape != Shape::Node {
                        return Err(Opaque);
                    }
                    next.insert(item.alias.clone(), shape);
                }
            }
            if !*discard_input_bindings {
                for item in items {
                    carriers.remove(&item.alias);
                }
                next.extend(std::mem::take(carriers));
            }
            *carriers = next;
            Ok(())
        }
        LogicalPlan::Aggregate {
            group_by,
            aggregations,
            ..
        } => {
            let mut next = BTreeMap::new();
            for (expr, name) in group_by {
                match eval(expr, carriers, reads)? {
                    None => {}
                    // Groups are keyed by node id.
                    Some(Shape::Node) => {
                        next.insert(name.clone(), Shape::Node);
                    }
                    Some(_) => return Err(Opaque),
                }
            }
            for (name, agg) in aggregations {
                match agg {
                    AggregateExpr::Count { arg: None, .. } => {}
                    // Presence and identity only.
                    AggregateExpr::Count { arg: Some(e), .. } => {
                        eval(e, carriers, reads)?;
                    }
                    AggregateExpr::Collect { arg, distinct } => {
                        if let Some(shape) = eval(arg, carriers, reads)? {
                            if *distinct && shape != Shape::Node {
                                return Err(Opaque);
                            }
                            next.insert(name.clone(), Shape::List(Box::new(shape)));
                        }
                    }
                    AggregateExpr::FirstBy { arg, keys } => {
                        for key in keys {
                            none(eval(&key.expression, carriers, reads)?)?;
                        }
                        if let Some(shape) = eval(arg, carriers, reads)? {
                            next.insert(name.clone(), Shape::List(Box::new(shape)));
                        }
                    }
                    AggregateExpr::Sum { arg, .. }
                    | AggregateExpr::Avg { arg, .. }
                    | AggregateExpr::Min { arg }
                    | AggregateExpr::Max { arg }
                    | AggregateExpr::Stdev { arg, .. } => none(eval(arg, carriers, reads)?)?,
                    AggregateExpr::Percentile {
                        arg, percentile, ..
                    } => {
                        none(eval(arg, carriers, reads)?)?;
                        none(eval(percentile, carriers, reads)?)?;
                    }
                }
            }
            *carriers = next;
            Ok(())
        }
        LogicalPlan::Expand {
            source,
            target_alias,
            rel_alias,
            path_binding,
            back_reference,
            target_labels,
            length,
            ..
        } => {
            hop_ok(
                source,
                target_alias,
                rel_alias.as_deref(),
                path_binding.as_deref(),
                *back_reference,
                target_labels,
                length.as_ref(),
                carriers,
            )?;
            // A fresh target rebinds nothing tracked (checked above).
            Ok(())
        }
        LogicalPlan::Unwind { list, alias, .. } => {
            match eval(list, carriers, reads)? {
                Some(Shape::List(element)) => {
                    carriers.insert(alias.clone(), *element);
                }
                Some(_) => return Err(Opaque),
                None => {
                    carriers.remove(alias);
                }
            }
            Ok(())
        }
        LogicalPlan::Apply { subplan, .. } | LogicalPlan::SemiApply { subplan, .. } => {
            subplan_ok(subplan, carriers)
        }
        _ => Err(Opaque),
    }
}

#[allow(clippy::too_many_arguments)]
fn hop_ok(
    source: &str,
    target_alias: &str,
    rel_alias: Option<&str>,
    path_binding: Option<&str>,
    back_reference: bool,
    target_labels: &[String],
    length: Option<&crate::parser::RelationshipLength>,
    carriers: &Carriers,
) -> Result<(), Opaque> {
    if let Some(shape) = carriers.get(source) {
        // The source is read by id, except by a zero-length hop (labels) or
        // a path binding (the whole node).
        if *shape != Shape::Node
            || length.is_some_and(|l| l.min == 0 || l.min_param.is_some())
            || path_binding.is_some()
        {
            return Err(Opaque);
        }
    }
    if carriers.contains_key(target_alias) {
        // An Expand-Into compares the bound target by id, unless it checks
        // labels on it; a fresh binding would shadow a tracked name.
        if !back_reference || !target_labels.is_empty() {
            return Err(Opaque);
        }
    }
    if rel_alias.is_some_and(|r| carriers.contains_key(r))
        || path_binding.is_some_and(|p| carriers.contains_key(p))
    {
        return Err(Opaque);
    }
    Ok(())
}

/// A correlated subplan may read the tracked values only by identity: no
/// property, no value handed on, no name of its own shadowing one.
fn subplan_ok(plan: &LogicalPlan, carriers: &Carriers) -> Result<(), Opaque> {
    let clean = |e: &Expression| -> Result<(), Opaque> {
        let mut reads = BTreeSet::new();
        match eval(e, carriers, &mut reads)? {
            None if reads.is_empty() => Ok(()),
            _ => Err(Opaque),
        }
    };
    let fresh = |name: &str| -> Result<(), Opaque> {
        if carriers.contains_key(name) {
            Err(Opaque)
        } else {
            Ok(())
        }
    };
    match plan {
        LogicalPlan::Argument { .. } | LogicalPlan::Empty | LogicalPlan::Distinct { .. } => {}
        LogicalPlan::Filter { predicate, .. } => clean(predicate)?,
        LogicalPlan::TopN { keys, .. } => {
            for key in keys {
                clean(&key.expression)?;
            }
        }
        LogicalPlan::Project { items, .. } => {
            for item in items {
                clean(&item.expression)?;
                fresh(&item.alias)?;
            }
        }
        LogicalPlan::Aggregate {
            group_by,
            aggregations,
            ..
        } => {
            for (e, name) in group_by {
                clean(e)?;
                fresh(name)?;
            }
            for (name, agg) in aggregations {
                fresh(name)?;
                match agg {
                    AggregateExpr::Count { arg: None, .. } => {}
                    AggregateExpr::Count { arg: Some(e), .. }
                    | AggregateExpr::Sum { arg: e, .. }
                    | AggregateExpr::Avg { arg: e, .. }
                    | AggregateExpr::Min { arg: e }
                    | AggregateExpr::Max { arg: e }
                    | AggregateExpr::Stdev { arg: e, .. }
                    | AggregateExpr::Collect { arg: e, .. } => clean(e)?,
                    AggregateExpr::Percentile {
                        arg, percentile, ..
                    } => {
                        clean(arg)?;
                        clean(percentile)?;
                    }
                    AggregateExpr::FirstBy { arg, keys } => {
                        clean(arg)?;
                        for key in keys {
                            clean(&key.expression)?;
                        }
                    }
                }
            }
        }
        LogicalPlan::Expand {
            source,
            target_alias,
            rel_alias,
            path_binding,
            back_reference,
            target_labels,
            length,
            ..
        } => hop_ok(
            source,
            target_alias,
            rel_alias.as_deref(),
            path_binding.as_deref(),
            *back_reference,
            target_labels,
            length.as_ref(),
            carriers,
        )?,
        LogicalPlan::Unwind { list, alias, .. } => {
            clean(list)?;
            fresh(alias)?;
        }
        LogicalPlan::NodeScan { alias, .. } => fresh(alias)?,
        LogicalPlan::NodeById { id, alias, .. } => {
            clean(id)?;
            fresh(alias)?;
        }
        LogicalPlan::NodeByPropertyValue { value, alias, .. } => {
            clean(value)?;
            fresh(alias)?;
        }
        LogicalPlan::NodeByPropertyTuple { values, alias, .. } => {
            for v in values {
                clean(v)?;
            }
            fresh(alias)?;
        }
        LogicalPlan::HashJoin { on, residual, .. }
        | LogicalPlan::HashSemiJoin { on, residual, .. } => {
            for key in on {
                clean(&key.build_side)?;
                clean(&key.probe_side)?;
            }
            if let Some(r) = residual {
                clean(r)?;
            }
        }
        LogicalPlan::CrossProduct { .. }
        | LogicalPlan::Apply { .. }
        | LogicalPlan::SemiApply { .. } => {}
        _ => return Err(Opaque),
    }
    for child in plan.children() {
        subplan_ok(child, carriers)?;
    }
    Ok(())
}

fn none(shape: Option<Shape>) -> Result<(), Opaque> {
    match shape {
        None => Ok(()),
        Some(_) => Err(Opaque),
    }
}

/// Where `expr`'s value may hold the tracked node (`None`: it holds none),
/// adding the node properties it reads to `reads`; `Opaque` when it reads a
/// tracked value in a way a stub could answer differently.
fn eval(
    expr: &Expression,
    carriers: &Carriers,
    reads: &mut BTreeSet<String>,
) -> Result<Option<Shape>, Opaque> {
    use ExpressionKind as K;
    {
        let names = crate::optimize::expression_aliases(expr);
        if !names.contains(crate::optimize::OPAQUE_ALIAS)
            && !names.iter().any(|n| carriers.contains_key(n))
        {
            return Ok(None);
        }
    }
    match &expr.kind {
        K::Variable(v) => Ok(carriers.get(v.name.as_str()).cloned()),
        K::Literal(_) | K::Parameter(_) => Ok(None),
        K::Property(access) => match eval(&access.target, carriers, reads)? {
            Some(Shape::Node) => {
                reads.insert(access.key.name.clone());
                Ok(None)
            }
            Some(Shape::Map(keys)) => Ok(keys.get(access.key.name.as_str()).cloned()),
            Some(Shape::List(_)) => Err(Opaque),
            None => Ok(None),
        },
        K::Index { target, index } => {
            none(eval(index, carriers, reads)?)?;
            match eval(target, carriers, reads)? {
                Some(Shape::List(element)) => Ok(Some(*element)),
                Some(Shape::Map(keys)) => match &index.kind {
                    K::Literal(Literal::String(key)) => Ok(keys.get(key.as_str()).cloned()),
                    _ => Err(Opaque),
                },
                // A dynamic property of the node: which one is not known.
                Some(Shape::Node) => Err(Opaque),
                None => Ok(None),
            }
        }
        K::FunctionCall {
            name,
            args,
            distinct,
        } => {
            let mut shapes = Vec::with_capacity(args.len());
            for arg in args {
                shapes.push(eval(arg, carriers, reads)?);
            }
            if shapes.iter().all(Option::is_none) {
                return Ok(None);
            }
            if *distinct || name.segments.len() != 1 || args.len() != 1 {
                return Err(Opaque);
            }
            let f = name.segments[0].name.to_ascii_lowercase();
            match (f.as_str(), shapes.pop().flatten()) {
                ("head" | "last", Some(Shape::List(element))) => Ok(Some(*element)),
                ("id" | "elementid", Some(Shape::Node)) => Ok(None),
                ("size", Some(Shape::List(_))) => Ok(None),
                _ => Err(Opaque),
            }
        }
        K::Binary { op, left, right } => {
            let l = eval(left, carriers, reads)?;
            let r = eval(right, carriers, reads)?;
            if l.is_none() && r.is_none() {
                return Ok(None);
            }
            // Nodes compare by id.
            let node_or_none = |s: &Option<Shape>| matches!(s, None | Some(Shape::Node));
            if matches!(op, BinaryOp::Eq | BinaryOp::Ne) && node_or_none(&l) && node_or_none(&r) {
                Ok(None)
            } else {
                Err(Opaque)
            }
        }
        K::In { item, list } => {
            let i = eval(item, carriers, reads)?;
            let l = eval(list, carriers, reads)?;
            let item_ok = matches!(i, None | Some(Shape::Node));
            let list_ok = match &l {
                None => true,
                Some(Shape::List(element)) => **element == Shape::Node,
                Some(_) => false,
            };
            if item_ok && list_ok {
                Ok(None)
            } else {
                Err(Opaque)
            }
        }
        K::IsNull { expr, .. } => {
            eval(expr, carriers, reads)?;
            Ok(None)
        }
        K::Unary { expr, .. } => {
            none(eval(expr, carriers, reads)?)?;
            Ok(None)
        }
        K::StringTest {
            target, pattern, ..
        } => {
            none(eval(target, carriers, reads)?)?;
            none(eval(pattern, carriers, reads)?)?;
            Ok(None)
        }
        K::Map(map) => {
            let mut keys = BTreeMap::new();
            for (key, value) in &map.entries {
                if let Some(shape) = eval(value, carriers, reads)? {
                    keys.insert(key.name.clone(), shape);
                }
            }
            Ok((!keys.is_empty()).then_some(Shape::Map(keys)))
        }
        K::List(items) => {
            let mut element: Option<Shape> = None;
            for item in items {
                if let Some(shape) = eval(item, carriers, reads)? {
                    match &element {
                        None => element = Some(shape),
                        Some(seen) if *seen == shape => {}
                        Some(_) => return Err(Opaque),
                    }
                }
            }
            Ok(element.map(|e| Shape::List(Box::new(e))))
        }
        K::Case {
            scrutinee,
            branches,
            otherwise,
        } => {
            if let Some(s) = scrutinee {
                none(eval(s, carriers, reads)?)?;
            }
            for branch in branches {
                none(eval(&branch.when, carriers, reads)?)?;
                none(eval(&branch.then, carriers, reads)?)?;
            }
            if let Some(o) = otherwise {
                none(eval(o, carriers, reads)?)?;
            }
            Ok(None)
        }
        _ => Err(Opaque),
    }
}

/// Hydrate the late aliases of `hydrations` in `rows` (see the module docs).
pub(crate) async fn hydrate(
    mut rows: Vec<Row>,
    hydrations: &[Hydration],
    snapshot: &Snapshot<'_>,
) -> Result<Vec<Row>, ExecError> {
    const CHUNK: usize = 4_096;
    for h in hydrations {
        let mut ids: Vec<NodeId> = Vec::new();
        let mut seen = super::id_hash::id_set(0);
        for row in &rows {
            for (name, shape) in &h.carriers {
                if let Some(value) = row.get(name) {
                    collect_ids(value, shape, &mut ids, &mut seen);
                }
            }
        }
        HYDRATIONS.fetch_add(1, Ordering::Relaxed);
        ROWS_SEEN.fetch_add(rows.len() as u64, Ordering::Relaxed);
        if ids.is_empty() {
            continue;
        }
        let mut nodes: super::id_hash::IdMap<RuntimeValue> = super::id_hash::id_map(ids.len());
        for chunk in ids.chunks(CHUNK) {
            crate::exec::limits::check_deadline()?;
            let views = match &h.keep {
                Some(keep) => snapshot.batch_lookup_nodes_projected(chunk, keep).await?,
                None => snapshot.batch_lookup_nodes("", chunk).await?,
            };
            for (id, view) in chunk.iter().zip(views) {
                let Some(view) = view else {
                    return Err(ExecError::Runtime(format!(
                        "late binding: node {id} of `{}` was proven but cannot be read",
                        h.alias
                    )));
                };
                nodes.insert(*id, projected_node(view, h.keep.as_ref()));
            }
        }
        HYDRATED_NODES.fetch_add(ids.len() as u64, Ordering::Relaxed);
        // The same work the Expand would have counted had it bound them.
        crate::exec::graph_routes::record_expand_hydration(ids.len());
        for row in &mut rows {
            for (name, shape) in &h.carriers {
                if let Some(value) = row.bindings.get_mut(name) {
                    replace_nodes(value, shape, &nodes);
                }
            }
        }
    }
    Ok(rows)
}

/// Before a top-k hydrates the rows it ranks: when its leading keys read no
/// late node and the keys after them cannot raise, the rows strictly behind
/// the `skip + limit`-th best leading-key value cannot reach the window, so
/// they are left out before the hydration. Rows tied on the leading keys are
/// kept, and the rank of the rest is decided as before. The leading keys
/// raise exactly what the top-k would raise evaluating them on every row;
/// the later ones raise nothing.
pub(crate) fn prune_for_window(
    rows: Vec<Row>,
    keys: &[crate::plan::logical::OrderKey],
    skip: u64,
    limit: u64,
    hydrations: &[Hydration],
    params: &super::expr::Params,
) -> Result<Vec<Row>, ExecError> {
    if limit == u64::MAX {
        return Ok(rows);
    }
    let bound = super::walker::row_count_as_usize(skip)
        .saturating_add(super::walker::row_count_as_usize(limit));
    if bound == 0 || rows.len() <= bound {
        return Ok(rows);
    }
    let late_names: BTreeSet<&str> = hydrations
        .iter()
        .flat_map(|h| h.carriers.iter().map(|(name, _)| name.as_str()))
        .collect();
    let reads_late = |e: &Expression| {
        let names = crate::optimize::expression_aliases(e);
        names.contains(crate::optimize::OPAQUE_ALIAS)
            || names.iter().any(|n| late_names.contains(n.as_str()))
    };
    let leading = keys
        .iter()
        .take_while(|k| !reads_late(&k.expression))
        .count();
    if leading == 0
        || !keys[leading..]
            .iter()
            .all(|k| key_cannot_fail(&k.expression))
    {
        return Ok(rows);
    }
    let prefix = &keys[..leading];
    let mut guard = crate::exec::limits::DeadlineProbe::new();
    let mut values: Vec<Vec<RuntimeValue>> = Vec::with_capacity(rows.len());
    for row in &rows {
        guard.tick()?;
        let mut v = Vec::with_capacity(leading);
        for k in prefix {
            v.push(super::expr::evaluate(&k.expression, row, params)?);
        }
        values.push(v);
    }
    let mut order: Vec<usize> = (0..rows.len()).collect();
    order.select_nth_unstable_by(bound - 1, |&a, &b| {
        super::walker::compare_keys(&values[a], &values[b], prefix)
    });
    let threshold = values[order[bound - 1]].clone();
    let before = rows.len();
    let kept: Vec<Row> = rows
        .into_iter()
        .zip(values)
        .filter(|(_, v)| {
            super::walker::compare_keys(v, &threshold, prefix) != std::cmp::Ordering::Greater
        })
        .map(|(row, _)| row)
        .collect();
    PRUNED_ROWS.fetch_add((before - kept.len()) as u64, Ordering::Relaxed);
    Ok(kept)
}

/// Whether evaluating `expr` can never raise: literals, parameters,
/// variables, property reads of those (a property of a value that is not a
/// node, relationship or map is null), and `toInteger` / `toFloat` of those
/// (null for what they cannot convert).
fn key_cannot_fail(expr: &Expression) -> bool {
    match &expr.kind {
        ExpressionKind::Literal(_) | ExpressionKind::Parameter(_) | ExpressionKind::Variable(_) => {
            true
        }
        ExpressionKind::Property(access) => key_cannot_fail(&access.target),
        ExpressionKind::FunctionCall {
            name,
            args,
            distinct: false,
        } if name.segments.len() == 1 && args.len() == 1 => {
            let f = name.segments[0].name.to_ascii_lowercase();
            matches!(f.as_str(), "tointeger" | "tofloat") && key_cannot_fail(&args[0])
        }
        _ => false,
    }
}

fn collect_ids(
    value: &RuntimeValue,
    shape: &Shape,
    ids: &mut Vec<NodeId>,
    seen: &mut super::id_hash::IdSet,
) {
    match (shape, value) {
        (Shape::Node, RuntimeValue::Node(node)) => {
            if seen.insert(node.id) {
                ids.push(node.id);
            }
        }
        (Shape::List(element), RuntimeValue::List(items)) => {
            for item in items {
                collect_ids(item, element, ids, seen);
            }
        }
        (Shape::Map(keys), RuntimeValue::Map(entries)) => {
            for (key, inner) in keys {
                if let Some(v) = entries.get(key) {
                    collect_ids(v, inner, ids, seen);
                }
            }
        }
        _ => {}
    }
}

fn replace_nodes(
    value: &mut RuntimeValue,
    shape: &Shape,
    nodes: &super::id_hash::IdMap<RuntimeValue>,
) {
    match (shape, value) {
        (Shape::Node, value @ RuntimeValue::Node(_)) => {
            let RuntimeValue::Node(node) = &*value else {
                return;
            };
            if let Some(hydrated) = nodes.get(&node.id) {
                *value = hydrated.clone();
            }
        }
        (Shape::List(element), RuntimeValue::List(items)) => {
            for item in items {
                replace_nodes(item, element, nodes);
            }
        }
        (Shape::Map(keys), RuntimeValue::Map(entries)) => {
            for (key, inner) in keys {
                if let Some(v) = entries.get_mut(key) {
                    replace_nodes(v, inner, nodes);
                }
            }
        }
        _ => {}
    }
}

/// The `EXPLAIN` footer lines of the late bindings of `plan`.
pub fn explain_notes(plan: &LogicalPlan) -> Vec<String> {
    let routing = crate::exec::walker::PlanRouting::analyze(plan);
    let mut notes: Vec<&Hydration> = routing.late_plan().all().collect();
    notes.sort_by(|a, b| a.alias.cmp(&b.alias));
    notes
        .into_iter()
        .map(|h| {
            let below = if h.below.is_empty() {
                "as an id-only stub".to_string()
            } else {
                format!(
                    "with {}",
                    h.below.iter().cloned().collect::<Vec<_>>().join(", ")
                )
            };
            let keep = match &h.keep {
                Some(keep) => keep.iter().cloned().collect::<Vec<_>>().join(", "),
                None => "all properties".to_string(),
            };
            if h.before {
                format!(
                    "# late binding: {} bound {below} below {}, hydrated in the rows it ranks ({keep})",
                    h.alias, h.after
                )
            } else {
                format!(
                    "# late binding: {} bound {below} below {}, hydrated above it ({keep})",
                    h.alias, h.after
                )
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn plan(q: &str) -> LogicalPlan {
        crate::optimize::optimize(
            crate::plan::lower(&crate::parser::parse(q).unwrap()).unwrap(),
            &crate::cost::StatsCatalog::empty(),
        )
    }

    fn late(q: &str) -> Vec<Hydration> {
        set_for_tests(Some(true));
        let p = plan(q);
        let routing = crate::exec::walker::PlanRouting::analyze(&p);
        let mut out: Vec<Hydration> = routing.late_plan().all().cloned().collect();
        out.sort_by(|a, b| a.alias.cmp(&b.alias));
        set_for_tests(None);
        out
    }

    const IC7: &str = "MATCH (person:Person {id: $personId})<-[:HAS_CREATOR]-(message:Message)<-[like:LIKES]-(liker:Person) \
        WITH liker, message, like.creationDate AS likeTime, person \
        ORDER BY likeTime DESC, toInteger(message.id) ASC \
        WITH liker, head(collect({msg: message, likeTime: likeTime})) AS latestLike, person \
        RETURN liker.id AS personId, liker.firstName AS personFirstName, liker.lastName AS personLastName, \
          latestLike.likeTime AS likeCreationDate, latestLike.msg.id AS commentOrPostId, \
          coalesce(latestLike.msg.content, latestLike.msg.imageFile) AS commentOrPostContent, \
          toInteger(floor(toFloat(latestLike.likeTime - latestLike.msg.creationDate)/1000.0)/60.0) AS minutesLatency, \
          not((liker)-[:KNOWS]-(person)) AS isNew \
        ORDER BY likeCreationDate DESC, toInteger(personId) ASC LIMIT 20";

    #[test]
    fn ic7_defers_the_liker_past_the_grouping_and_the_message_past_the_top_k() {
        let l = late(IC7);
        assert_eq!(l.len(), 2, "{l:#?}");
        let liker = &l[0];
        assert_eq!(liker.alias, "liker");
        assert!(
            liker.below.is_empty(),
            "the liker is a stub below the grouping"
        );
        // The final top-k sorts by `liker.id`: it hydrates the groups it ranks.
        assert_eq!(liker.after, "TopN");
        assert!(liker.before);
        assert_eq!(liker.carriers, vec![("liker".to_string(), Shape::Node)]);
        let message = &l[1];
        assert_eq!(message.alias, "message");
        assert_eq!(message.below, BTreeSet::from(["id".to_string()]));
        assert_eq!(message.after, "TopN");
        assert_eq!(message.keep, None, "read through a map: bound whole");
        let mut map = BTreeMap::new();
        map.insert("msg".to_string(), Shape::Node);
        assert_eq!(
            message.carriers,
            vec![("latestLike".to_string(), Shape::Map(map))]
        );
    }

    #[test]
    fn a_plan_longer_than_the_spine_bound_binds_its_nodes_as_usual() {
        // Hops in front of a grouping that defers its key: deferred while
        // the main chain is short, bound as usual past the bound (the
        // analysis walks the chain above every binding).
        let with_hops = |hops: usize| {
            let mut q = String::from("MATCH (a:A {k: 1})-[:R]->(b:B)");
            for i in 0..hops {
                q.push_str(&format!("-[:S]->(c{i})"));
            }
            q.push_str(" WITH b, count(*) AS c RETURN b.name AS n, c ORDER BY c DESC LIMIT 5");
            q
        };
        assert_eq!(late(&with_hops(2)).len(), 1);
        let long = with_hops(MAX_SPINE);
        let late_long = std::thread::Builder::new()
            .stack_size(crate::STATEMENT_THREAD_STACK_BYTES)
            .spawn(move || late(&long))
            .unwrap()
            .join()
            .unwrap();
        assert!(late_long.is_empty(), "{late_long:#?}");
    }

    #[test]
    fn a_property_read_below_every_grouping_keeps_the_plain_binding() {
        // Every property the statement reads is read below the grouping.
        let l = late(
            "MATCH (a:A {k: 1})-[:R]->(b:B) WITH b, b.name AS n RETURN b.name AS x, count(*) AS c",
        );
        assert!(l.is_empty(), "{l:#?}");
    }

    #[test]
    fn a_label_or_whole_value_read_below_the_grouping_keeps_the_plain_binding() {
        assert!(
            late("MATCH (a:A {k: 1})-[:R]->(b) WITH b WHERE b:X RETURN b.name, count(*)")
                .is_empty()
        );
        assert!(late("MATCH (a:A {k: 1})-[:R]->(b) WITH b, labels(b) AS l, count(*) AS c RETURN b.name, l, c").is_empty());
        assert!(
            late("MATCH (a:A {k: 1})-[:R]->(b) WITH b, keys(b) AS k RETURN b.name, count(k)")
                .is_empty()
        );
    }

    #[test]
    fn a_grouping_key_is_deferred_and_sorted_keys_join_the_hydration() {
        let l = late("MATCH (a:A {k: 1})-[:R]->(b:B) WITH b, count(*) AS c RETURN b.name AS n, c ORDER BY c DESC LIMIT 5");
        assert_eq!(l.len(), 1, "{l:#?}");
        assert!(l[0].below.is_empty());
        // The top-k sorts by the count only: the node waits for its rows.
        assert_eq!(l[0].after, "TopN");
    }

    #[test]
    fn a_top_k_defers_what_its_keys_do_not_read() {
        // Keys over a trailing hop that read only what is bound below it:
        // `optimize::topn_below_expand` ranks the hop's input, so the key
        // is bound below and the rest waits for the window.
        let l = late("MATCH (a:A {k: 1})-[:R]->(b:B)-[:S]->(c:C) RETURN b.name AS n, b.size AS s ORDER BY s DESC LIMIT 5");
        assert_eq!(l.len(), 1, "{l:#?}");
        assert_eq!(l[0].below, BTreeSet::from(["size".to_string()]));
        assert_eq!(l[0].after, "TopN");
        assert!(!l[0].before);
        // A key that rule does not take: the top-k hydrates the rows it
        // ranks.
        let l = late("MATCH (a:A {k: 1})-[:R]->(b:B)-[:S]->(c:C) RETURN b.name AS n, b.size AS s ORDER BY toInteger(s) DESC LIMIT 5");
        assert_eq!(l.len(), 1, "{l:#?}");
        assert!(l[0].below.is_empty());
        assert_eq!(l[0].after, "TopN");
        assert!(l[0].before);
        // Right above its own expansion: the paged / streamed routes' shape.
        let l = late("MATCH (a:A {k: 1})-[:R]->(b:B) RETURN b.name AS n, b.size AS s ORDER BY s DESC LIMIT 5");
        assert!(l.is_empty(), "{l:#?}");
    }

    #[test]
    fn collected_lists_alone_are_not_hydrated_late() {
        // Every collected node survives the grouping: nothing to save.
        let l = late("MATCH (a:A {k: 1})-[:R]->(b:B) WITH a, collect(b) AS bs RETURN a.k, [x IN bs | x.name] AS ns");
        assert!(l.is_empty(), "{l:#?}");
    }

    #[test]
    fn writes_unions_and_switch_off_plan_nothing() {
        assert!(late(
            "MATCH (a:A {k: 1})-[:R]->(b:B) WITH b, count(*) AS c SET b.c = c RETURN b.name"
        )
        .is_empty());
        assert!(late("MATCH (a:A {k: 1})-[:R]->(b:B) WITH b, count(*) AS c RETURN b.name AS n UNION MATCH (z:Z) RETURN z.name AS n").is_empty());
        set_for_tests(Some(false));
        let p = plan("MATCH (a:A {k: 1})-[:R]->(b:B) WITH b, count(*) AS c RETURN b.name AS n, c");
        assert!(crate::exec::walker::PlanRouting::analyze(&p)
            .late_plan()
            .is_empty());
        set_for_tests(None);
    }

    #[test]
    fn a_subquery_reading_a_property_keeps_the_plain_binding_but_identity_reads_pass() {
        // EXISTS reads the node by identity only (the source of its hop).
        let l = late(
            "MATCH (a:A {k: 1})-[:R]->(b:B) WITH b, count(*) AS c \
                      RETURN b.name AS n, c, EXISTS { (b)-[:S]->(:Z) } AS e",
        );
        assert_eq!(l.len(), 1, "{l:#?}");
        // A subquery reading a property of b below the grouping.
        let l = late(
            "MATCH (a:A {k: 1})-[:R]->(b:B) WHERE EXISTS { (b)-[:S]->(z:Z) WHERE z.v = b.v } \
                      WITH b, count(*) AS c RETURN b.name AS n, c",
        );
        assert!(l.is_empty(), "{l:#?}");
    }

    #[test]
    fn a_rebound_alias_is_left_alone() {
        let l =
            late("MATCH (a:A {k: 1})-[:R]->(b:B) WITH count(*) AS c MATCH (b:B) RETURN b.name, c");
        assert!(l.is_empty(), "{l:#?}");
    }

    #[test]
    fn collected_nodes_read_through_head_are_hydrated_above_the_top_k() {
        let l = late(
            "MATCH (a:A {k: 1})-[:R]->(b:B) WITH a, collect(b) AS bs \
                      RETURN head(bs).name AS n, a.k AS k ORDER BY k LIMIT 3",
        );
        assert_eq!(l.len(), 1, "{l:#?}");
        assert_eq!(l[0].after, "TopN");
        assert_eq!(
            l[0].carriers,
            vec![("bs".to_string(), Shape::List(Box::new(Shape::Node)))]
        );
    }
}
