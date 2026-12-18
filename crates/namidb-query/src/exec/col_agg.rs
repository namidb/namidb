//! Columnar expand-to-aggregate (3.7).
//!
//! `MATCH (a)-[:R]->(b)<-[:S]-(c) WHERE <filters> [WITH DISTINCT ...]
//! [WITH <exprs>] RETURN <keys>, <aggregates>`: a chain of single hops whose
//! rows only feed an aggregate. The row path builds a row per expanded edge
//! (a copy of the seed row plus the endpoint's node value, its property map
//! included), runs the filters on it, projects and deduplicates it, and folds
//! it into the aggregate. Here the chain runs over node ids instead:
//!
//! * each hop reads its partner ids in batches from the adjacency
//!   ([`read_level_neighbour_ids`]: the resident CSR, the memtable and the
//!   edge files, with the same last-write-wins rule, order and multiplicity
//!   as the Expand's own read);
//! * endpoints are resolved a wave at a time, in the order the paths reach
//!   them, by the same batched endpoint read the Expand uses
//!   ([`prepare_expand_targets_filtered`]: label proof, projected property
//!   read with version reconciliation and the hop's endpoint filters pushed
//!   in, or an id-only stub), or from one projected scan of the label once a
//!   hop has read a large share of it (`exec::expand_scan`). Each hop keeps
//!   the node values it built in a bounded memo, shared by every path that
//!   reaches the same endpoint;
//! * a filter that reads only the hop's endpoint, parameters and seed values
//!   is decided once per endpoint (and per distinct value of the seed
//!   bindings it reads), not once per edge;
//! * a path is a seed index plus the ids of its endpoints. One reused row per
//!   seed is bound to the values a later stage reads, only when a stage reads
//!   them; a `DISTINCT` over node values keys on their ids;
//! * the surviving paths are folded into the same streamed aggregate
//!   ([`StreamFold`]) the row path uses, so groups, their order, the values
//!   kept for the keys and every aggregate's arithmetic are the row path's.
//!
//! Exactness: paths are produced depth first, a parent's children in the
//! order of its partner list, so the fold sees the rows the row path would
//! produce, in the same order (which `collect()` keeps). Every filter, the
//! projection and the fold run through the ordinary evaluator over values
//! built exactly as the Expand builds them. The shape is decided before any
//! work: anything else (variable length, OPTIONAL before the last hop,
//! back-references, paths, several relationship types on one hop, types
//! with parallel relationships, undirected hops, a relationship variable read
//! past its own hop, graph reads inside an expression) keeps the row path. A
//! relationship variable a hop's filter (or, on the last hop, a later stage)
//! reads is read with the relationships' properties, as the Expand reads it.
//! The route runs only where the streamed pipeline would
//! (`NAMIDB_STREAM_PIPE`). The row cap counts the
//! groups held (as the fused aggregate does), the deadline is probed per
//! edge, and the endpoint values, the DISTINCT keys and the pending paths
//! are charged to the statement's memory budget.
//!
//! `NAMIDB_COLUMNAR_AGGREGATE=0` restores the row path.

use std::cell::Cell;
use std::collections::{BTreeSet, HashMap, HashSet};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

use namidb_core::id::NodeId;
use namidb_storage::{EdgeDirection, EdgeView, NeighbourIds, Snapshot};

use super::expr::{evaluate, Params};
use super::row::Row;
use super::value::{NodeValue, RelValue, RuntimeValue};
use super::walker::{
    aggregate_accounting_enabled, aggregations_fold, aggregations_stream,
    collect_referenced_variables, execute_inner_with_routing, fingerprint_into,
    prepare_expand_targets_filtered, projected_node, read_level_neighbour_ids,
    should_skip_target_materialize, EdgeReadMode, ExecError, ExpandTargets, PlanRouting,
    StreamFold,
};
use crate::parser::{Expression, ExpressionKind, RelationshipDirection};
use crate::plan::logical::{AggregateExpr, LogicalPlan, ProjectionItem};
use crate::plan::ShortestMode;

/// Environment switch; `0` / `off` / `false` keeps the row path.
pub const COLUMNAR_AGGREGATE_ENV: &str = "NAMIDB_COLUMNAR_AGGREGATE";

thread_local! {
    static OVERRIDE: Cell<Option<bool>> = const { Cell::new(None) };
}

/// Whether the columnar expand-to-aggregate is on for this thread.
pub fn columnar_aggregate_enabled() -> bool {
    if let Some(forced) = OVERRIDE.with(Cell::get) {
        return forced;
    }
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| !namidb_storage::background::env_flag_off(COLUMNAR_AGGREGATE_ENV))
}

/// Force the columnar aggregate on or off for the calling thread (`None`
/// restores the process setting), for differential tests.
pub fn set_columnar_aggregate_for_tests(enabled: Option<bool>) {
    OVERRIDE.with(|cell| cell.set(enabled));
}

static RUNS: AtomicU64 = AtomicU64::new(0);

/// Aggregates the columnar route answered since the process started.
pub fn columnar_aggregate_runs() -> u64 {
    RUNS.load(Ordering::Relaxed)
}

/// The partners from path `i`'s position `at` on, in the order the paths
/// reach them, up to `wave` of them (the streamed Expand's wave,
/// `NAMIDB_AGGREGATE_EXPAND_WAVE`).
fn window_ids(
    sources: &[Option<usize>],
    neighbours: &NeighbourIds,
    i: usize,
    at: usize,
    wave: usize,
) -> Vec<NodeId> {
    let mut out = Vec::with_capacity(wave);
    for (j, key) in sources.iter().enumerate().skip(i) {
        let Some(key) = key else {
            continue;
        };
        let from = if j == i { at } else { neighbours.offsets[*key] };
        let to = neighbours.offsets[*key + 1];
        let take = (to - from).min(wave - out.len());
        out.extend_from_slice(&neighbours.ids[from..from + take]);
        if out.len() >= wave {
            break;
        }
    }
    out
}

/// Seed rows one unit of work starts from.
const SEED_CHUNK: usize = 1_024;
/// A hop stops producing paths for later hops past this many and hands them
/// on before it continues with the rest of its input.
const CHILD_LIMIT: usize = 65_536;
/// Endpoints one batched endpoint read asks for.
const RESOLVE_CHUNK: usize = 4_096;
/// Sources one batched read of relationships with their properties asks for.
const EDGE_READ_CHUNK: usize = 1_024;
/// Endpoint values one hop keeps at most; past it the map starts over.
const VALUE_MEMO_MAX: usize = 1 << 20;
/// Bytes of endpoint values one hop's memo holds before it starts over,
/// unless most endpoints the hop reached were already in it.
const VALUE_MEMO_MAX_BYTES: usize = 1 << 20;
/// Endpoints a hop reaches before its memo's repeat rate is trusted.
const REPEAT_PROBES: u64 = 4_096;
/// The bound for a memo most of whose endpoints repeat (it is charged to
/// the statement's memory budget like the rest of the route's state).
const VALUE_MEMO_REPEAT_MAX_BYTES: usize = 64 << 20;

thread_local! {
    static MEMO_BYTES_OVERRIDE: Cell<Option<usize>> = const { Cell::new(None) };
}

/// The memo bound for a hop that reached `probes` endpoints, `misses` of
/// them not yet in its memo.
fn value_memo_max_bytes(probes: u64, misses: u64) -> usize {
    if let Some(bytes) = MEMO_BYTES_OVERRIDE.with(Cell::get) {
        return bytes;
    }
    if misses.saturating_mul(2) < probes {
        VALUE_MEMO_REPEAT_MAX_BYTES
    } else {
        VALUE_MEMO_MAX_BYTES
    }
}

/// Bound each hop's endpoint memo to `bytes` on the calling thread (`None`
/// restores the default; `Some(0)` also decides every filter per edge), for
/// differential tests.
#[doc(hidden)]
pub fn set_columnar_memo_bytes_for_tests(bytes: Option<usize>) {
    MEMO_BYTES_OVERRIDE.with(|cell| cell.set(bytes));
}
/// Charged per remembered endpoint or decision, on top of its value.
const ENTRY_BYTES: usize = 48;

/// One hop of the chain.
struct Hop<'p> {
    source: &'p str,
    edge_type: &'p str,
    edge_types: &'p [String],
    direction: RelationshipDirection,
    target: &'p str,
    target_labels: &'p [String],
    /// The relationship variable, when an expression of this hop (or, on
    /// the last hop, a later stage) reads it: each edge is then read with
    /// its properties and bound as the Expand binds it.
    rel_alias: Option<&'p str>,
    read_mode: EdgeReadMode,
    /// OPTIONAL (last hop only): a source none of whose edges survives
    /// yields one row with the endpoint null.
    optional: bool,
    /// The relationships this hop's must differ from (Cypher relationship
    /// uniqueness): an earlier hop of the chain, or a relationship the seed
    /// rows bind.
    distinct_from: Vec<RelRef>,
    filters: Vec<HopFilter<'p>>,
}

enum RelRef {
    Hop(usize),
    Seed(String),
}

struct HopFilter<'p> {
    predicate: &'p Expression,
    /// `Some(seed variables)`: the predicate reads only this hop's endpoint
    /// (through property access or identity), parameters, literals and
    /// these seed bindings, and calls no function, so its value is decided
    /// once per endpoint and distinct value of those bindings.
    memo: Option<Vec<String>>,
}

enum Tail<'p> {
    Filter(&'p Expression),
    Project(&'p [ProjectionItem]),
    Distinct(&'p [ProjectionItem]),
}

struct Shape<'p> {
    base: &'p LogicalPlan,
    hops: Vec<Hop<'p>>,
    tail: Vec<Tail<'p>>,
}

/// The expressions an aggregate evaluates, or `None` for one this route
/// does not fold.
fn aggregate_expressions(agg: &AggregateExpr) -> Option<Vec<&Expression>> {
    Some(match agg {
        AggregateExpr::Count { arg, .. } => arg.iter().collect(),
        AggregateExpr::Sum { arg, .. }
        | AggregateExpr::Avg { arg, .. }
        | AggregateExpr::Min { arg }
        | AggregateExpr::Max { arg }
        | AggregateExpr::Collect { arg, .. } => vec![arg],
        AggregateExpr::FirstBy { arg, keys } => std::iter::once(arg)
            .chain(keys.iter().map(|k| &k.expression))
            .collect(),
        _ => return None,
    })
}

/// Whether `expr` can be evaluated row by row over the values this route
/// binds: no graph read (pattern predicates, subqueries, comprehensions over
/// patterns, `startNode` / `endNode`).
fn evaluable(expr: &Expression) -> bool {
    let mut ok = true;
    crate::parser::ast::visit_expression_tree(expr, &mut |e| match &e.kind {
        ExpressionKind::Subquery(_)
        | ExpressionKind::Exists(_)
        | ExpressionKind::ExistsSubquery(_)
        | ExpressionKind::PatternComprehension(_) => ok = false,
        ExpressionKind::FunctionCall { name, .. } => {
            if matches!(
                name.joined().to_ascii_lowercase().as_str(),
                "startnode" | "endnode"
            ) {
                ok = false;
            }
        }
        _ => {}
    });
    ok
}

/// Whether `expr` is a pure function of `alias` (read through property
/// access or as a whole) and of variables bound outside the chain: only
/// literals, parameters, variables, property access on `alias`, operators,
/// `IN`, `IS NULL`, string tests, `CASE`, lists and maps.
fn memoisable(expr: &Expression, alias: &str) -> bool {
    let mut ok = true;
    crate::parser::ast::visit_expression_tree(expr, &mut |e| match &e.kind {
        ExpressionKind::Literal(_)
        | ExpressionKind::Variable(_)
        | ExpressionKind::Parameter(_)
        | ExpressionKind::Unary { .. }
        | ExpressionKind::Binary { .. }
        | ExpressionKind::In { .. }
        | ExpressionKind::IsNull { .. }
        | ExpressionKind::StringTest { .. }
        | ExpressionKind::Case { .. }
        | ExpressionKind::List(_)
        | ExpressionKind::Map(_) => {}
        ExpressionKind::Property(pa) => match &pa.target.kind {
            ExpressionKind::Variable(v) if v.name.as_str() == alias => {}
            _ => ok = false,
        },
        _ => ok = false,
    });
    ok
}

fn vars_of(expr: &Expression) -> BTreeSet<String> {
    let mut out = BTreeSet::new();
    collect_referenced_variables(expr, &mut out);
    out
}

/// Whether `plan` is a hop this route runs (`last`: the hop the tail
/// stages follow, which alone may be OPTIONAL).
fn hop_eligible(
    plan: &LogicalPlan,
    last: bool,
    snapshot: &Snapshot<'_>,
    routing: &PlanRouting,
) -> bool {
    let LogicalPlan::Expand {
        edge_type: Some(types),
        direction,
        rel_alias,
        length: None,
        optional,
        back_reference: false,
        shortest: ShortestMode::None,
        path_binding: None,
        ..
    } = plan
    else {
        return false;
    };
    types.len() == 1
        && (last || !*optional)
        && *direction != RelationshipDirection::Both
        && !snapshot.edge_type_has_parallel_rows(&types[0])
        && matches!(
            routing.edge_read_mode(rel_alias.as_deref(), None),
            EdgeReadMode::Topology | EdgeReadMode::Properties
        )
}

fn shape_of<'p>(
    input: &'p LogicalPlan,
    group_by: &'p [(Expression, String)],
    aggregations: &'p [(String, AggregateExpr)],
    snapshot: &Snapshot<'_>,
    routing: &PlanRouting,
) -> Option<Shape<'p>> {
    // The per-row stages above the last hop, outermost first.
    let mut tail = Vec::new();
    let mut cursor = input;
    loop {
        match cursor {
            LogicalPlan::Filter { input, predicate } => {
                tail.push(Tail::Filter(predicate));
                cursor = input;
            }
            LogicalPlan::Project {
                input,
                items,
                distinct,
                discard_input_bindings: true,
            } => {
                tail.push(if *distinct {
                    Tail::Distinct(items)
                } else {
                    Tail::Project(items)
                });
                cursor = input;
            }
            _ => break,
        }
    }
    tail.reverse();
    let LogicalPlan::Expand {
        optional: last_optional,
        ..
    } = cursor
    else {
        return None;
    };
    // A Filter right above the last hop belongs to it (decided per edge),
    // unless the hop is OPTIONAL: it then also sees the padded rows.
    let mut last_filters = Vec::new();
    while !*last_optional && matches!(tail.first(), Some(Tail::Filter(_))) {
        if let Tail::Filter(predicate) = tail.remove(0) {
            last_filters.push(predicate);
        }
    }
    // The hops and the Filters between them, outermost first.
    let mut chain: Vec<&'p LogicalPlan> = Vec::new();
    let mut node = cursor;
    while let LogicalPlan::Filter { input, .. } | LogicalPlan::Expand { input, .. } = node {
        chain.push(node);
        node = input;
    }
    chain.reverse();
    // The longest run of eligible hops ending at the last one.
    let mut start = None;
    let top = chain.len() - 1;
    for (at, step) in chain.iter().enumerate().rev() {
        if let LogicalPlan::Expand { .. } = step {
            if hop_eligible(step, at == top, snapshot, routing) {
                start = Some(at);
            } else {
                break;
            }
        }
    }
    let start = start?;
    let LogicalPlan::Expand { input: base, .. } = chain[start] else {
        return None;
    };
    let mut hops: Vec<Hop<'p>> = Vec::new();
    let mut rel_aliases: Vec<Option<&'p str>> = Vec::new();
    for step in &chain[start..] {
        match step {
            LogicalPlan::Filter { predicate, .. } => {
                hops.last_mut()?.filters.push(HopFilter {
                    predicate,
                    memo: None,
                });
            }
            LogicalPlan::Expand {
                source,
                edge_type: Some(types),
                direction,
                rel_alias,
                target_alias,
                target_labels,
                unique_rels,
                optional,
                ..
            } => {
                let distinct_from = unique_rels
                    .iter()
                    .filter(|name| Some(name.as_str()) != rel_alias.as_deref())
                    .map(|name| {
                        match rel_aliases
                            .iter()
                            .position(|alias| *alias == Some(name.as_str()))
                        {
                            Some(hop) => RelRef::Hop(hop),
                            None => RelRef::Seed(name.clone()),
                        }
                    })
                    .collect();
                rel_aliases.push(rel_alias.as_deref());
                hops.push(Hop {
                    source,
                    edge_type: &types[0],
                    edge_types: types,
                    direction: *direction,
                    target: target_alias,
                    target_labels,
                    rel_alias: None,
                    read_mode: routing.edge_read_mode(rel_alias.as_deref(), None),
                    optional: *optional,
                    distinct_from,
                    filters: Vec::new(),
                });
            }
            _ => return None,
        }
    }
    let last = hops.last_mut()?;
    for predicate in last_filters {
        last.filters.push(HopFilter {
            predicate,
            memo: None,
        });
    }
    // Every expression the route evaluates.
    let mut exprs: Vec<&Expression> = Vec::new();
    for hop in &hops {
        exprs.extend(hop.filters.iter().map(|f| f.predicate));
    }
    for stage in &tail {
        match stage {
            Tail::Filter(p) => exprs.push(p),
            Tail::Project(items) | Tail::Distinct(items) => {
                exprs.extend(items.iter().map(|i| &i.expression))
            }
        }
    }
    exprs.extend(group_by.iter().map(|(e, _)| e));
    for (_, agg) in aggregations {
        exprs.extend(aggregate_expressions(agg)?);
    }
    if !exprs.iter().all(|e| evaluable(e)) {
        return None;
    }
    // A relationship variable is bound per edge, so only the expressions
    // evaluated with the edge may read it: its own hop's filters, and on the
    // last hop the stages after it. Its hop then reads the edges with their
    // properties (as the Expand does for a variable it binds).
    let last_at = hops.len() - 1;
    for (at, alias) in rel_aliases.iter().enumerate() {
        let Some(alias) = alias else {
            continue;
        };
        let mut later: BTreeSet<String> = BTreeSet::new();
        for hop in &hops[at + 1..] {
            for f in &hop.filters {
                collect_referenced_variables(f.predicate, &mut later);
            }
        }
        if at != last_at {
            for e in exprs
                .iter()
                .skip(hops.iter().map(|h| h.filters.len()).sum::<usize>())
            {
                collect_referenced_variables(e, &mut later);
            }
        }
        if later.contains(*alias) {
            return None;
        }
        let mut own: BTreeSet<String> = BTreeSet::new();
        for f in &hops[at].filters {
            collect_referenced_variables(f.predicate, &mut own);
        }
        if at == last_at {
            for e in exprs
                .iter()
                .skip(hops.iter().map(|h| h.filters.len()).sum::<usize>())
            {
                collect_referenced_variables(e, &mut own);
            }
        }
        if own.contains(*alias) {
            if hops[at].read_mode != EdgeReadMode::Properties {
                return None;
            }
            hops[at].rel_alias = Some(alias);
        }
    }
    // An unread relationship is read as topology only.
    if hops
        .iter()
        .any(|h| h.rel_alias.is_none() && h.read_mode != EdgeReadMode::Topology)
    {
        return None;
    }
    // A hop's endpoint is a new binding, distinct from every other one of
    // the chain.
    let targets: Vec<&str> = hops.iter().map(|h| h.target).collect();
    let unique: HashSet<&str> = targets.iter().copied().collect();
    if unique.len() != targets.len()
        || rel_aliases
            .iter()
            .flatten()
            .any(|alias| unique.contains(alias))
    {
        return None;
    }
    let chain_names: HashSet<&str> = targets
        .iter()
        .copied()
        .chain(rel_aliases.iter().flatten().copied())
        .collect();
    for hop in &mut hops {
        let target = hop.target;
        for filter in &mut hop.filters {
            let vars = vars_of(filter.predicate);
            let chain_vars: Vec<&String> = vars
                .iter()
                .filter(|v| chain_names.contains(v.as_str()))
                .collect();
            if chain_vars.len() == 1
                && chain_vars[0] == target
                && memoisable(filter.predicate, target)
            {
                filter.memo = Some(
                    vars.iter()
                        .filter(|v| v.as_str() != target)
                        .cloned()
                        .collect(),
                );
            }
        }
    }
    Some(Shape { base, hops, tail })
}

/// The edge identity Cypher relationship uniqueness compares.
type EdgeKey<'a> = (&'a str, NodeId, NodeId);

/// Seed-binding fingerprints to class numbers, and the class of the seed
/// last asked about (`(seed, class)`).
type SeedClasses = (HashMap<String, u32>, Option<(u32, u32)>);

/// Per-hop execution state.
struct HopState<'r> {
    /// 3.8 (`exec::rel_prefilter`): the relationship read of a hop that
    /// binds its relationship variable: the projected properties and the
    /// leading Filters decided on each relationship as it is read.
    rel_read: Option<crate::exec::rel_prefilter::RelRead<'r>>,
    skip: bool,
    projection: Option<&'r BTreeSet<String>>,
    /// The hop's filters over the endpoint's own properties, run on the
    /// decoded property pages by the endpoint read (as the Expand pushes
    /// them): an endpoint they refuse is never built.
    prefilter: Option<crate::exec::endpoint_prefilter::EndpointPrefilter<'r>>,
    /// The hop's switch to one projected scan of its target label, as a
    /// single-hop Expand switches (`exec::expand_scan`): decided at the
    /// hop's first endpoint read (`None` until then).
    scan_plan: Option<Option<crate::exec::expand_scan::ScanTargetsPlan>>,
    /// The scanned label, once read: later endpoints are answered from it.
    scanned: Option<HashMap<NodeId, namidb_storage::NodeView>>,
    /// Paths this hop has run, and paths handed to it so far (the rate the
    /// scan decision extrapolates from).
    ran: usize,
    handed: usize,
    /// What `values` holds, every node counted in full: what the memo's
    /// bound is checked against (3.8: as in 3.7).
    memo_bytes: usize,
    /// What `values` holds, as charged to the budget (3.8: node values are
    /// charged once to the statement's node ledger, so they count only
    /// their reference here).
    memo_charged: usize,
    /// Endpoints the hop reached, and those of them not in its memo.
    probes: u64,
    misses: u64,
    stub_labels: namidb_storage::LabelSet,
    /// Each endpoint seen so far: its node value, or `None` when the hop
    /// drops it (absent, or without the target labels).
    values: crate::exec::id_hash::IdMap<Option<RuntimeValue>>,
    /// The memoised filters' decisions, per (seed class, endpoint).
    /// Indexed by filter, then by seed class.
    decided: Vec<Vec<crate::exec::id_hash::IdMap<bool>>>,
    /// How many of the hop's filters, from the first, are memoised: those
    /// already decided for an endpoint are checked before it is bound.
    leading_memo: usize,
    /// Per memoised filter: seed-binding fingerprints to class numbers, and
    /// the current seed's class.
    classes: Vec<SeedClasses>,
    /// Whether the endpoint is bound before this hop's per-edge filters.
    bind_self: bool,
    /// Earlier hops' endpoints bound for this hop's filters and later.
    bind_earlier: Vec<usize>,
}

/// A batch of paths through the first `width` hops: seed indexes and the
/// endpoint ids of each path, `width` per path.
struct Paths {
    seeds: Vec<u32>,
    ids: Vec<NodeId>,
    width: usize,
}

impl Paths {
    fn len(&self) -> usize {
        self.seeds.len()
    }
    fn is_empty(&self) -> bool {
        self.seeds.is_empty()
    }
    fn bytes(&self) -> usize {
        self.seeds.len() * 4 + self.ids.len() * std::mem::size_of::<NodeId>()
    }
    fn ids_of(&self, i: usize) -> &[NodeId] {
        &self.ids[i * self.width..(i + 1) * self.width]
    }
}

/// `Aggregate { group_by, aggregations }` over a chain of hops, run over
/// node ids (see the module documentation), or `None` when the plan is not
/// of that shape. Returns the groups and the meter's tally of them, like the
/// fused aggregate.
pub(crate) async fn try_columnar_aggregate(
    input: &LogicalPlan,
    group_by: &[(Expression, String)],
    aggregations: &[(String, AggregateExpr)],
    snapshot: &Snapshot<'_>,
    params: &Params,
    outer: Option<&Row>,
    routing: &PlanRouting,
) -> Result<Option<(Vec<Row>, Option<crate::exec::memory::RowsTally>)>, ExecError> {
    // The route folds as the streamed pipeline does (the row cap counts the
    // groups held), so it runs only where that pipeline would.
    if !columnar_aggregate_enabled()
        || !crate::exec::stream_pipe::stream_pipe_enabled()
        || !crate::exec::plan_limits::enabled(
            crate::exec::plan_limits::Switch::ExpandAggregateStream,
        )
        || !aggregate_accounting_enabled()
        || !(aggregations_stream(aggregations) || aggregations_fold(aggregations))
    {
        return Ok(None);
    }
    // A chain whose rows leave as constants is counted by id in the streamed
    // aggregate (`exec::id_chain`), which beats a fold per path.
    if crate::exec::id_chain::enabled() && crate::exec::id_chain::streamed_tail_shape(input) {
        return Ok(None);
    }
    let Some(shape) = shape_of(input, group_by, aggregations, snapshot, routing) else {
        return Ok(None);
    };
    let seeds = execute_inner_with_routing(shape.base, snapshot, params, outer, routing).await?;
    RUNS.fetch_add(1, Ordering::Relaxed);
    let mut run = Run::new(&shape, group_by, aggregations, params, routing);
    let outcome = run.execute(&shape, &seeds, snapshot).await;
    let read = run.produced;
    let charged = run.charged;
    let state = run.state.bytes();
    run.state.release(state);
    outcome
        .and_then(|()| crate::exec::limits::check_row_cap(if run.held_cap { 0 } else { read }))
        .map_err(|e| crate::exec::memory::attribute(e, "Aggregate", Some(read)))?;
    crate::exec::memory::exchange(charged.saturating_add(run.state_charged), 0)?;
    run.fold.finish_tallied().map(Some)
}

struct Run<'a> {
    fold: StreamFold<'a>,
    params: &'a Params,
    states: Vec<HopState<'a>>,
    /// Rows that reached the fold's input (after the tail stages' filters).
    produced: usize,
    /// The fold's state already moved into the statement's charged total.
    charged: usize,
    /// This route's own state (endpoint values, decisions, DISTINCT keys,
    /// pending paths); moved into the charged total as it grows.
    state: crate::exec::memory::GrowthMeter,
    state_charged: usize,
    held_cap: bool,
    /// Keyed with xxh3 (`fast_keys`), not SipHash: on LDBC ic4 the
    /// `DISTINCT tag, post` set is a few percent of the statement.
    distinct: Vec<HashSet<Vec<Cell2>, crate::exec::fast_keys::KeyBuildHasher>>,
    tail_rows: Vec<Row>,
    guard: crate::exec::limits::DeadlineProbe,
}

/// One DISTINCT key cell: a node's id, or another value's fingerprint.
#[derive(PartialEq, Eq, Hash)]
enum Cell2 {
    Node(NodeId),
    Other(Box<str>),
}

impl<'a> Run<'a> {
    fn new(
        shape: &Shape<'a>,
        group_by: &'a [(Expression, String)],
        aggregations: &'a [(String, AggregateExpr)],
        params: &'a Params,
        routing: &'a PlanRouting,
    ) -> Self {
        // What each stage from a hop on reads, outside the memoised filters.
        let mut later: BTreeSet<String> = BTreeSet::new();
        for stage in &shape.tail {
            match stage {
                Tail::Filter(p) => later.extend(vars_of(p)),
                Tail::Project(items) | Tail::Distinct(items) => {
                    for item in items.iter() {
                        later.extend(vars_of(&item.expression));
                    }
                }
            }
        }
        for (e, _) in group_by {
            later.extend(vars_of(e));
        }
        for (_, agg) in aggregations {
            for e in aggregate_expressions(agg).unwrap_or_default() {
                later.extend(vars_of(e));
            }
        }
        let mut needs: Vec<BTreeSet<String>> = vec![BTreeSet::new(); shape.hops.len()];
        for (at, hop) in shape.hops.iter().enumerate().rev() {
            for filter in &hop.filters {
                if filter.memo.is_none() {
                    later.extend(vars_of(filter.predicate));
                }
            }
            needs[at] = later.clone();
        }
        let states = shape
            .hops
            .iter()
            .enumerate()
            .map(|(at, hop)| {
                let skip = should_skip_target_materialize(routing, hop.target, None, None, false);
                let projection = routing.target_projection(hop.target, None);
                let predicates: Vec<&'a Expression> =
                    hop.filters.iter().map(|f| f.predicate).collect();
                HopState {
                    rel_read: if hop.rel_alias.is_some() {
                        crate::exec::rel_prefilter::RelRead::build(
                            hop.rel_alias,
                            true,
                            hop.optional,
                            hop.read_mode,
                            routing.rel_projection(hop.rel_alias, None),
                            &predicates,
                            params,
                        )
                    } else {
                        None
                    },
                    skip,
                    projection,
                    prefilter: if skip || hop.optional {
                        None
                    } else {
                        crate::exec::endpoint_prefilter::EndpointPrefilter::build(
                            &predicates,
                            hop.target,
                            projection,
                            params,
                        )
                    },
                    scan_plan: None,
                    scanned: None,
                    ran: 0,
                    handed: 0,
                    memo_bytes: 0,
                    memo_charged: 0,
                    probes: 0,
                    misses: 0,
                    stub_labels: hop.target_labels.iter().cloned().collect(),
                    values: crate::exec::id_hash::id_map(0),
                    decided: hop.filters.iter().map(|_| Vec::new()).collect(),
                    leading_memo: hop.filters.iter().take_while(|f| f.memo.is_some()).count(),
                    classes: hop.filters.iter().map(|_| (HashMap::new(), None)).collect(),
                    bind_self: needs[at].contains(hop.target),
                    bind_earlier: (0..at)
                        .filter(|earlier| needs[at].contains(shape.hops[*earlier].target))
                        .collect(),
                }
            })
            .collect();
        let tail_rows = shape.tail.iter().map(|_| Row::new()).collect();
        let distinct = shape.tail.iter().map(|_| HashSet::default()).collect();
        Run {
            fold: StreamFold::new(group_by, aggregations, params),
            params,
            states,
            produced: 0,
            charged: 0,
            state: crate::exec::memory::GrowthMeter::new(),
            state_charged: 0,
            held_cap: crate::exec::plan_limits::enabled(
                crate::exec::plan_limits::Switch::AggregateHeldRowCap,
            ),
            distinct,
            tail_rows,
            guard: crate::exec::limits::DeadlineProbe::new(),
        }
    }

    /// Charge `bytes` of this route's state.
    fn charge(&mut self, bytes: usize) -> Result<(), ExecError> {
        if !self.state.active() {
            return Ok(());
        }
        self.state.add(bytes)?;
        let grown = self.state.bytes();
        if grown >= crate::exec::memory::METER_FLUSH_BYTES {
            crate::exec::memory::exchange(0, grown)?;
            self.state.release(grown);
            self.state_charged = self.state_charged.saturating_add(grown);
        }
        Ok(())
    }

    /// Give back `bytes` charged by [`Self::charge`].
    fn discharge(&mut self, bytes: usize) -> Result<(), ExecError> {
        if !self.state.active() {
            return Ok(());
        }
        let local = bytes.min(self.state.bytes());
        self.state.release(local);
        let flushed = (bytes - local).min(self.state_charged);
        if flushed > 0 {
            crate::exec::memory::exchange(flushed, 0)?;
            self.state_charged -= flushed;
        }
        Ok(())
    }

    async fn execute(
        &mut self,
        shape: &Shape<'_>,
        seeds: &[Row],
        snapshot: &Snapshot<'_>,
    ) -> Result<(), ExecError> {
        let mut stack: Vec<(usize, Paths)> = Vec::new();
        let chunks: Vec<Paths> = (0..seeds.len())
            .collect::<Vec<_>>()
            .chunks(SEED_CHUNK)
            .map(|chunk| Paths {
                seeds: chunk.iter().map(|i| *i as u32).collect(),
                ids: Vec::new(),
                width: 0,
            })
            .collect();
        if let Some(first) = self.states.first_mut() {
            first.handed = seeds.len();
        }
        for chunk in chunks.into_iter().rev() {
            stack.push((0, chunk));
        }
        let mut scratch = Row::new();
        let mut scratch_seed: Option<u32> = None;
        while let Some((hop, paths)) = stack.pop() {
            crate::exec::limits::check_deadline()?;
            let held = paths.bytes();
            let count = paths.len();
            let (rest, children) = self
                .expand(
                    shape,
                    hop,
                    paths,
                    seeds,
                    snapshot,
                    &mut scratch,
                    &mut scratch_seed,
                )
                .await?;
            let left = rest.as_ref().map_or(0, Paths::len);
            self.states[hop].ran += count - left;
            // The paths handed on are charged until their hop runs.
            if let Some(rest) = rest {
                self.charge(rest.bytes())?;
                stack.push((hop, rest));
            }
            if let Some(children) = children {
                self.states[hop + 1].handed += children.len();
                self.charge(children.bytes())?;
                stack.push((hop + 1, children));
            }
            self.state.release(held.min(self.state.bytes()));
        }
        Ok(())
    }

    /// The id of `alias` on path `i`: an earlier hop's endpoint or a seed
    /// binding (`None`: a null seed binding, which matches nothing).
    fn source_id(
        shape: &Shape<'_>,
        hop: usize,
        paths: &Paths,
        i: usize,
        seeds: &[Row],
    ) -> Result<Option<NodeId>, ExecError> {
        let source = shape.hops[hop].source;
        if let Some(at) = shape.hops[..hop].iter().position(|h| h.target == source) {
            return Ok(Some(paths.ids_of(i)[at]));
        }
        match seeds[paths.seeds[i] as usize].get(source) {
            Some(RuntimeValue::Node(n)) => Ok(Some(n.id)),
            Some(RuntimeValue::Null) => Ok(None),
            _ => Err(ExecError::Runtime(format!(
                "Expand source `{}` is not a Node",
                source
            ))),
        }
    }

    /// Read hop `hop`'s target label once when the hop has resolved enough
    /// of it endpoint by endpoint, and the paths still ahead (at the rate
    /// seen so far, through the hops before it) would resolve much more.
    async fn maybe_scan(
        &mut self,
        hop: usize,
        labels: &[String],
        snapshot: &Snapshot<'_>,
    ) -> Result<(), ExecError> {
        if self.states[hop].scanned.is_some() {
            return Ok(());
        }
        // Paths this hop will run in all: what it was handed, scaled by
        // the share of their sources the hops before it have run.
        let mut total = self.states[hop].handed as f64;
        for earlier in &self.states[..hop] {
            if earlier.ran > 0 {
                total *= (earlier.handed as f64 / earlier.ran as f64).max(1.0);
            }
        }
        let total = (total as usize).max(self.states[hop].handed).max(2);
        let state = &mut self.states[hop];
        if state.scan_plan.is_none() {
            state.scan_plan = Some(crate::exec::expand_scan::ScanTargetsPlan::new(
                snapshot,
                labels,
                state.projection,
                true,
                state.skip,
                false,
                total,
            ));
        }
        let ran = state.ran;
        let Some(Some(plan)) = state.scan_plan.as_mut() else {
            return Ok(());
        };
        if !plan.due(ran, total) {
            return Ok(());
        }
        if let Some((map, bytes)) = plan.scan(snapshot).await? {
            self.states[hop].scanned = Some(map);
            self.charge(bytes)?;
        }
        Ok(())
    }

    /// The memo pays off where endpoints repeat (a few tags or forums
    /// reached from many paths); endpoints seen once would only pile up, so
    /// past its bounds it starts over and its charge is given back. Only
    /// where no path still to run reads a value it holds.
    fn trim_memo(&mut self, hop: usize, adding: usize) -> Result<(), ExecError> {
        if self.states[hop].values.len() + adding > VALUE_MEMO_MAX
            || self.states[hop].memo_bytes
                > value_memo_max_bytes(self.states[hop].probes, self.states[hop].misses)
        {
            let state = &mut self.states[hop];
            state.values = crate::exec::id_hash::id_map(0);
            state.memo_bytes = 0;
            let bytes = std::mem::take(&mut state.memo_charged);
            self.discharge(bytes)?;
        }
        Ok(())
    }

    /// Resolve every endpoint of `partners` hop `hop` has not seen
    /// (`may_trim`: the memo may start over first).
    async fn resolve(
        &mut self,
        shape: &Shape<'_>,
        hop: usize,
        partners: &[NodeId],
        snapshot: &Snapshot<'_>,
        may_trim: bool,
    ) -> Result<(), ExecError> {
        if may_trim {
            self.trim_memo(hop, partners.len())?;
        }
        // Unseen endpoints are entered at once (as dropped) and filled in
        // below, so each partner costs one probe.
        let mut fresh: Vec<NodeId> = Vec::new();
        {
            let values = &mut self.states[hop].values;
            values.reserve(partners.len().min(RESOLVE_CHUNK));
            for id in partners {
                if let std::collections::hash_map::Entry::Vacant(slot) = values.entry(*id) {
                    slot.insert(None);
                    fresh.push(*id);
                }
            }
        }
        let state = &mut self.states[hop];
        state.probes += partners.len() as u64;
        state.misses += fresh.len() as u64;
        let labels = shape.hops[hop].target_labels;
        if fresh.is_empty() {
            return Ok(());
        }
        self.maybe_scan(hop, labels, snapshot).await?;
        for chunk in fresh.chunks(RESOLVE_CHUNK) {
            crate::exec::limits::check_deadline()?;
            let state = &self.states[hop];
            let (skip, projection) = (state.skip, state.projection);
            // The views storage reports for this chunk are dropped once
            // they are values, which the memo charges itself.
            let mark = crate::exec::memory::storage_retained_bytes();
            let targets = if let Some(map) = &state.scanned {
                crate::exec::expand_scan::targets_from_scan(map, chunk)
            } else {
                let prefilter = state
                    .prefilter
                    .as_ref()
                    .map(|f| f as &dyn namidb_storage::read::ProjectedNodeFilter);
                let targets = prepare_expand_targets_filtered(
                    snapshot, labels, chunk, skip, true, false, projection, prefilter,
                )
                .await?;
                if let Some(Some(plan)) = self.states[hop].scan_plan.as_mut() {
                    plan.observe(&targets, chunk.len());
                }
                targets
            };
            let stub = |state: &HopState<'_>, id: NodeId| {
                RuntimeValue::Node(Arc::new(NodeValue::new(
                    id,
                    state.stub_labels.clone(),
                    crate::exec::value::NodeProps::new(),
                )))
            };
            let has_labels =
                |labels_of: &BTreeSet<String>| labels.iter().all(|label| labels_of.contains(label));
            let mut resolved: Vec<(NodeId, Option<RuntimeValue>)> = Vec::with_capacity(chunk.len());
            match targets {
                ExpandTargets::Membership(members) => {
                    for id in chunk {
                        let member = members.get(id).copied().unwrap_or(false);
                        resolved.push((*id, member.then(|| stub(&self.states[hop], *id))));
                    }
                }
                ExpandTargets::Bound(mut values, _) => {
                    for id in chunk {
                        resolved.push((*id, values.remove(id)));
                    }
                }
                ExpandTargets::Views(mut views, _) => {
                    for id in chunk {
                        let value = views
                            .remove(id)
                            .filter(|view| has_labels(&view.labels))
                            .map(|view| projected_node(view, projection));
                        resolved.push((*id, value));
                    }
                }
                // Only for a variable-length hop, which never runs here.
                ExpandTargets::Traversal(_) => {
                    return Err(ExecError::Runtime(
                        "columnar aggregate: unexpected traversal endpoints".into(),
                    ))
                }
                ExpandTargets::Cold(rejected) => {
                    let wanted: Vec<NodeId> = chunk
                        .iter()
                        .copied()
                        .filter(|id| !rejected.contains(id))
                        .collect();
                    let views = snapshot.batch_lookup_nodes("", &wanted).await?;
                    let mut found: crate::exec::id_hash::IdMap<namidb_storage::NodeView> =
                        crate::exec::id_hash::id_map(wanted.len());
                    for (id, view) in wanted.iter().copied().zip(views) {
                        if let Some(view) = view {
                            found.insert(id, view);
                        }
                    }
                    for id in chunk {
                        let value = found
                            .remove(id)
                            .filter(|view| has_labels(&view.labels))
                            .map(|view| {
                                if skip {
                                    stub(&self.states[hop], *id)
                                } else {
                                    projected_node(view, projection)
                                }
                            });
                        resolved.push((*id, value));
                    }
                }
            }
            let (mut bytes, mut held) = (0usize, 0usize);
            for (id, value) in resolved {
                if let Some(value) = &value {
                    bytes = bytes.saturating_add(crate::exec::memory::estimate_value_bytes(value));
                    held = held.saturating_add(
                        crate::exec::memory::estimate_value_bytes_per_holder(value),
                    );
                }
                bytes = bytes.saturating_add(ENTRY_BYTES);
                held = held.saturating_add(ENTRY_BYTES);
                self.states[hop].values.insert(id, value);
            }
            self.states[hop].memo_bytes += held;
            self.states[hop].memo_charged += bytes;
            crate::exec::memory::release_storage_since(mark);
            self.charge(bytes)?;
        }
        Ok(())
    }

    /// Run hop `hop` over `paths`. Returns the paths it did not reach yet
    /// (to run after the paths it produced) and the paths it produced for
    /// the next hop; the last hop feeds the fold instead.
    #[allow(clippy::too_many_arguments)]
    async fn expand(
        &mut self,
        shape: &Shape<'_>,
        hop: usize,
        paths: Paths,
        seeds: &[Row],
        snapshot: &Snapshot<'_>,
        scratch: &mut Row,
        scratch_seed: &mut Option<u32>,
    ) -> Result<(Option<Paths>, Option<Paths>), ExecError> {
        let spec = &shape.hops[hop];
        let last = hop + 1 == shape.hops.len();
        // The distinct sources, in first-seen order.
        let mut sources: Vec<Option<usize>> = Vec::with_capacity(paths.len());
        let mut keys: Vec<NodeId> = Vec::new();
        let mut key_at: crate::exec::id_hash::IdMap<usize> = crate::exec::id_hash::id_map(0);
        for i in 0..paths.len() {
            sources.push(Self::source_id(shape, hop, &paths, i, seeds)?.map(|id| {
                *key_at.entry(id).or_insert_with(|| {
                    keys.push(id);
                    keys.len() - 1
                })
            }));
        }
        // With a relationship variable to bind, the relationships are read
        // with their properties, as the Expand reads them for its variable.
        let (neighbours, edges) = if spec.read_mode == EdgeReadMode::Properties {
            let direction = match spec.direction {
                RelationshipDirection::Left => EdgeDirection::Inverse,
                _ => EdgeDirection::Forward,
            };
            let mut ids = NeighbourIds::with_keys(keys.len());
            let mut edges: Vec<EdgeView> = Vec::new();
            let rel_read = self.states[hop].rel_read.as_ref();
            for chunk in keys.chunks(EDGE_READ_CHUNK) {
                crate::exec::limits::check_deadline()?;
                for (list, key) in snapshot
                    .batch_edge_lookup_via_sst_projected(
                        spec.edge_type,
                        chunk,
                        direction,
                        rel_read.and_then(|rel| rel.projection()),
                    )
                    .await?
                    .into_iter()
                    .zip(chunk)
                {
                    for edge in list.edges {
                        // 3.8: a relationship the hop's leading Filters
                        // refuse never reaches its endpoint's resolution.
                        if rel_read.is_some_and(|rel| !rel.keeps(&edge)) {
                            continue;
                        }
                        ids.ids
                            .push(if edge.src == *key { edge.dst } else { edge.src });
                        edges.push(edge);
                    }
                    ids.close_key();
                }
            }
            (ids, edges)
        } else {
            let ids = read_level_neighbour_ids(
                snapshot,
                spec.edge_types,
                spec.direction,
                &keys,
                EdgeReadMode::Topology,
            )
            .await?;
            (ids, Vec::new())
        };
        let neighbour_bytes = neighbours.ids.len() * std::mem::size_of::<NodeId>()
            + edges
                .iter()
                .map(|e| {
                    std::mem::size_of::<EdgeView>()
                        + e.edge_type.len()
                        + e.properties.len() * ENTRY_BYTES
                })
                .sum::<usize>();
        self.charge(neighbour_bytes)?;
        // The paths this hop produced earlier have all run (they sit above
        // the rest of its paths on the stack): its memo may start over.
        self.trim_memo(hop, 0)?;
        // Endpoints are resolved a window at a time, in the order the paths
        // reach them; the last hop's memo may start over between windows,
        // an earlier hop's only between calls (its produced paths read it).
        let wave = crate::exec::plan_limits::aggregate_expand_wave();
        let mut flat = 0usize;
        let mut window_end = 0usize;
        let mut children = Paths {
            seeds: Vec::new(),
            ids: Vec::new(),
            width: hop + 1,
        };
        let mut rest = None;
        for (i, source_key) in sources.iter().copied().enumerate() {
            if source_key.is_none() && !spec.optional {
                continue;
            }
            let seed = paths.seeds[i];
            if *scratch_seed != Some(seed) {
                *scratch = seeds[seed as usize].clone();
                *scratch_seed = Some(seed);
            }
            let prefix = paths.ids_of(i);
            for &earlier in &self.states[hop].bind_earlier {
                if let Some(Some(value)) = self.states[earlier].values.get(&prefix[earlier]) {
                    scratch.set(shape.hops[earlier].target, value.clone());
                }
            }
            let Some(key) = source_key else {
                // OPTIONAL over a null source: one padded row.
                self.emit_padded(shape, hop, scratch)?;
                continue;
            };
            let mut matched = false;
            let source = keys[key];
            // The seed rows' relationships this hop must differ from.
            let seed_rels: Vec<(String, NodeId, NodeId, u32)> = if spec
                .distinct_from
                .iter()
                .any(|r| matches!(r, RelRef::Seed(_)))
            {
                let row = &seeds[seed as usize];
                seed_rel_keys(spec.distinct_from.iter().filter_map(|r| match r {
                    RelRef::Seed(name) => Some(row.get(name)),
                    RelRef::Hop(_) => None,
                }))
            } else {
                Vec::new()
            };
            for at in neighbours.offsets[key]..neighbours.offsets[key + 1] {
                self.guard.tick()?;
                if flat >= window_end {
                    let window = window_ids(&sources, &neighbours, i, at, wave);
                    window_end = flat + window.len();
                    self.resolve(shape, hop, &window, snapshot, last).await?;
                }
                flat += 1;
                let partner = neighbours.ids[at];
                // Memoised leading filters already decided for this
                // endpoint: a refusal costs no binding (an endpoint the hop
                // drops is never decided, so it is not refused here).
                if self.states[hop].leading_memo > 0
                    && self.repeats(hop)
                    && self.refused_early(shape, hop, seed, seeds, partner)?
                {
                    continue;
                }
                let Some(Some(value)) = self.states[hop].values.get(&partner) else {
                    continue;
                };
                let edge = edge_key(spec.edge_type, spec.direction, source, partner);
                if self.reuses_rel(shape, hop, &paths, i, seeds, &edge, &seed_rels)? {
                    continue;
                }
                let value = value.clone();
                if self.states[hop].bind_self {
                    scratch.set(spec.target, value.clone());
                }
                if let (Some(alias), Some(edge)) = (spec.rel_alias, edges.get(at)) {
                    scratch.set(
                        alias,
                        RuntimeValue::Rel(Box::new(RelValue::from(edge.clone()))),
                    );
                }
                if !self.filters_pass(shape, hop, seed, seeds, partner, &value, scratch)? {
                    continue;
                }
                matched = true;
                if last {
                    self.emit(shape, scratch)?;
                } else {
                    children.seeds.push(seed);
                    children.ids.extend_from_slice(prefix);
                    children.ids.push(partner);
                }
            }
            if spec.optional && !matched {
                self.emit_padded(shape, hop, scratch)?;
            }
            if !last && children.len() >= CHILD_LIMIT && i + 1 < paths.len() {
                rest = Some(Paths {
                    seeds: paths.seeds[i + 1..].to_vec(),
                    ids: paths.ids[(i + 1) * paths.width..].to_vec(),
                    width: paths.width,
                });
                break;
            }
        }
        self.state.release(neighbour_bytes.min(self.state.bytes()));
        let children = (!last && !children.is_empty()).then_some(children);
        Ok((rest, children))
    }

    /// Whether the edge `edge` of hop `hop` on path `i` is one an earlier hop
    /// of the path, or the seed row, already bound.
    #[allow(clippy::too_many_arguments)]
    fn reuses_rel(
        &self,
        shape: &Shape<'_>,
        hop: usize,
        paths: &Paths,
        i: usize,
        seeds: &[Row],
        edge: &EdgeKey<'_>,
        seed_rels: &[(String, NodeId, NodeId, u32)],
    ) -> Result<bool, ExecError> {
        for rel in &shape.hops[hop].distinct_from {
            if let RelRef::Hop(other) = rel {
                let earlier = &shape.hops[*other];
                if earlier.edge_type != edge.0 {
                    continue;
                }
                let Some(from) = Self::source_id(shape, *other, paths, i, seeds)? else {
                    continue;
                };
                let to = paths.ids_of(i)[*other];
                let key = edge_key(earlier.edge_type, earlier.direction, from, to);
                if key == *edge {
                    return Ok(true);
                }
            }
        }
        Ok(seed_rels
            .iter()
            .any(|(t, s, d, o)| *o == 0 && *s == edge.1 && *d == edge.2 && t == edge.0))
    }

    /// Whether hop `hop`'s endpoints repeat: until it has reached a few
    /// thousand, assumed; then, whether most were already in its memo.
    fn repeats(&self, hop: usize) -> bool {
        // A test bound of 0 keeps nothing, decisions included.
        if MEMO_BYTES_OVERRIDE.with(Cell::get) == Some(0) {
            return false;
        }
        let state = &self.states[hop];
        state.probes < REPEAT_PROBES || state.misses.saturating_mul(2) < state.probes
    }

    /// Whether a leading memoised filter of hop `hop` already refused
    /// `partner` for this seed's class (the filters before it are memoised
    /// too, so none of them could have raised an error first).
    fn refused_early(
        &mut self,
        shape: &Shape<'_>,
        hop: usize,
        seed: u32,
        seeds: &[Row],
        partner: NodeId,
    ) -> Result<bool, ExecError> {
        for at in 0..self.states[hop].leading_memo {
            let Some(seed_vars) = &shape.hops[hop].filters[at].memo else {
                break;
            };
            let class = self.seed_class(hop, at, seed, seeds, seed_vars)?;
            match self.states[hop].decided[at]
                .get(class as usize)
                .and_then(|map| map.get(&partner))
            {
                Some(false) => return Ok(true),
                Some(true) => {}
                None => break,
            }
        }
        Ok(false)
    }

    /// Hop `hop`'s filters over the edge to `partner` (bound in `scratch`
    /// when a non-memoised filter or a later stage reads it).
    #[allow(clippy::too_many_arguments)]
    fn filters_pass(
        &mut self,
        shape: &Shape<'_>,
        hop: usize,
        seed: u32,
        seeds: &[Row],
        partner: NodeId,
        value: &RuntimeValue,
        scratch: &mut Row,
    ) -> Result<bool, ExecError> {
        let spec = &shape.hops[hop];
        for (at, filter) in spec.filters.iter().enumerate() {
            let pass = match &filter.memo {
                None => evaluate(filter.predicate, scratch, self.params)?.as_bool() == Some(true),
                // Endpoints that do not repeat gain nothing from a decision
                // kept for them: decided per edge, as the row path does.
                Some(_) if !self.repeats(hop) => {
                    if !self.states[hop].bind_self {
                        scratch.set(spec.target, value.clone());
                    }
                    evaluate(filter.predicate, scratch, self.params)?.as_bool() == Some(true)
                }
                Some(seed_vars) => {
                    let class = self.seed_class(hop, at, seed, seeds, seed_vars)?;
                    let maps = &mut self.states[hop].decided[at];
                    if maps.len() <= class as usize {
                        maps.resize_with(class as usize + 1, || crate::exec::id_hash::id_map(0));
                    }
                    if let Some(decided) = maps[class as usize].get(&partner) {
                        *decided
                    } else {
                        if !self.states[hop].bind_self {
                            scratch.set(spec.target, value.clone());
                        }
                        let decided = evaluate(filter.predicate, scratch, self.params)?.as_bool()
                            == Some(true);
                        self.states[hop].decided[at][class as usize].insert(partner, decided);
                        self.charge(ENTRY_BYTES)?;
                        decided
                    }
                }
            };
            if !pass {
                return Ok(false);
            }
        }
        Ok(true)
    }

    /// The class of `seed` for memoised filter `at` of hop `hop`: seeds whose
    /// bindings `seed_vars` fingerprint the same share it.
    fn seed_class(
        &mut self,
        hop: usize,
        at: usize,
        seed: u32,
        seeds: &[Row],
        seed_vars: &[String],
    ) -> Result<u32, ExecError> {
        let (classes, current) = &mut self.states[hop].classes[at];
        if let Some((for_seed, class)) = *current {
            if for_seed == seed {
                return Ok(class);
            }
        }
        let row = &seeds[seed as usize];
        let mut key = String::new();
        for var in seed_vars {
            match row.get(var) {
                Some(value) => exact_key_into(&mut key, value),
                None => key.push('-'),
            }
            key.push('|');
        }
        let next = classes.len() as u32;
        let bytes = key.len().saturating_add(ENTRY_BYTES);
        let class = *classes.entry(key).or_insert(next);
        *current = Some((seed, class));
        if class == next {
            self.charge(bytes)?;
        }
        Ok(class)
    }

    /// The row an OPTIONAL last hop yields for a source without a surviving
    /// edge: its endpoint (and relationship) null.
    fn emit_padded(
        &mut self,
        shape: &Shape<'_>,
        hop: usize,
        scratch: &mut Row,
    ) -> Result<(), ExecError> {
        let spec = &shape.hops[hop];
        scratch.set(spec.target, RuntimeValue::Null);
        if let Some(alias) = spec.rel_alias {
            scratch.set(alias, RuntimeValue::Null);
        }
        self.emit(shape, scratch)
    }

    /// The tail stages over a complete path bound in `scratch`, then the
    /// fold.
    fn emit(&mut self, shape: &Shape<'_>, scratch: &Row) -> Result<(), ExecError> {
        // `None`: the scratch row; `Some(k)`: the row stage `k` projected.
        let mut current: Option<usize> = None;
        for (k, stage) in shape.tail.iter().enumerate() {
            let row = match current {
                None => scratch,
                Some(at) => &self.tail_rows[at],
            };
            match stage {
                Tail::Filter(predicate) => {
                    if evaluate(predicate, row, self.params)?.as_bool() != Some(true) {
                        return Ok(());
                    }
                }
                Tail::Project(items) | Tail::Distinct(items) => {
                    let mut values = Vec::with_capacity(items.len());
                    for item in items.iter() {
                        values.push(evaluate(&item.expression, row, self.params)?);
                    }
                    if let Tail::Distinct(_) = stage {
                        let key: Vec<Cell2> = values
                            .iter()
                            .map(|v| match v {
                                RuntimeValue::Node(n) => Cell2::Node(n.id),
                                other => {
                                    let mut fp = String::new();
                                    fingerprint_into(&mut fp, other);
                                    Cell2::Other(fp.into_boxed_str())
                                }
                            })
                            .collect();
                        let bytes = key
                            .iter()
                            .map(|c| match c {
                                Cell2::Node(_) => 24,
                                Cell2::Other(s) => 24 + s.len(),
                            })
                            .sum::<usize>()
                            .saturating_add(ENTRY_BYTES);
                        if !self.distinct[k].insert(key) {
                            return Ok(());
                        }
                        self.charge(bytes)?;
                    }
                    let mut out = std::mem::take(&mut self.tail_rows[k]);
                    for (item, value) in items.iter().zip(values) {
                        out.set(item.alias.as_str(), value);
                    }
                    self.tail_rows[k] = out;
                    current = Some(k);
                }
            }
        }
        let row = match current {
            None => scratch,
            Some(at) => &self.tail_rows[at],
        };
        if self
            .produced
            .is_multiple_of(namidb_storage::cancel::CHECK_STRIDE)
        {
            crate::exec::limits::check_row_cap(if self.held_cap {
                self.fold.group_count()
            } else {
                self.produced
            })?;
        }
        self.produced += 1;
        self.fold.fold(row)?;
        let grown = self.fold.meter.bytes();
        if grown >= crate::exec::memory::METER_FLUSH_BYTES {
            crate::exec::memory::exchange(0, grown)?;
            self.fold.meter.release(grown);
            self.charged = self.charged.saturating_add(grown);
        }
        Ok(())
    }
}

/// A key for `value` that two values share only when every expression
/// over them evaluates alike. [`fingerprint_into`] is the grouping identity,
/// which calls `-0.0` and `0.0` (and TIME values with one instant at
/// different offsets) the same; a memoised filter can still tell them apart
/// (`1.0 / x`, `'a' + x`), so the seed class keeps their exact form.
fn exact_key_into(out: &mut String, value: &RuntimeValue) {
    use std::fmt::Write;
    match value {
        RuntimeValue::Float(f) => {
            let _ = write!(out, "f{:016x};", f.to_bits());
        }
        RuntimeValue::Time { nanos, offset } => {
            let _ = write!(out, "h{nanos}:{offset:?};");
        }
        RuntimeValue::Point(p) => {
            let _ = write!(
                out,
                "g{}:{:016x}:{:016x}:{:?};",
                p.srid,
                p.x.to_bits(),
                p.y.to_bits(),
                p.z.map(f64::to_bits)
            );
        }
        RuntimeValue::List(items) | RuntimeValue::Path(items) => {
            let _ = write!(out, "l{}:", items.len());
            for item in items {
                exact_key_into(out, item);
            }
        }
        RuntimeValue::Map(map) => {
            let _ = write!(out, "m{}:", map.len());
            for (k, item) in map {
                let _ = write!(out, "{}=", k.len());
                out.push_str(k);
                exact_key_into(out, item);
            }
        }
        other => fingerprint_into(out, other),
    }
}

/// The identity of the edge between `source` and `partner` of a hop.
fn edge_key(
    edge_type: &str,
    direction: RelationshipDirection,
    source: NodeId,
    partner: NodeId,
) -> EdgeKey<'_> {
    match direction {
        RelationshipDirection::Left => (edge_type, partner, source),
        _ => (edge_type, source, partner),
    }
}

/// The relationships `values` bind (a relationship, or a list of them).
fn seed_rel_keys<'v>(
    values: impl IntoIterator<Item = Option<&'v RuntimeValue>>,
) -> Vec<(String, NodeId, NodeId, u32)> {
    fn push(v: &RuntimeValue, out: &mut Vec<(String, NodeId, NodeId, u32)>) {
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
