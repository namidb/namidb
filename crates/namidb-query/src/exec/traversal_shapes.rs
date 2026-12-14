//! Distinct endpoints of a variable-length hop through more plan shapes
//! (3.8).
//!
//! A `DISTINCT` above a variable-length Expand erases how many paths reach
//! each endpoint, so the engine can walk each endpoint once per seed
//! (NDB-04's endpoint BFS) instead of enumerating every trail. 3.7 took that
//! route only when the `DISTINCT` sat directly on the Expand, read nothing but
//! the endpoint, and the range started at 0 or 1. Two switches widen it:
//!
//! * **Filters** (`NAMIDB_ENDPOINT_BFS_FILTERS`, default on). Filters between
//!   the `DISTINCT` and the Expand (`WHERE NOT person = friend` in LDBC ic5
//!   and ic11) become an emission check: a predicate that reads only the
//!   endpoint, the seed row's bindings, parameters and literals gives the
//!   same answer for every path from one seed to one endpoint, so it is
//!   evaluated once per (seed, endpoint) pair, with the same `evaluate`, its
//!   errors surfacing as the Filter's would. An endpoint a predicate rejects
//!   for one seed can still be emitted for another. Emission is deduplicated
//!   across seeds by endpoint id, which also makes a pushed LIMIT exact (3.7
//!   counted an endpoint again for each seed that reached it and could stop
//!   short).
//! * **Chains** (`NAMIDB_ENDPOINT_DISTINCT_CHAIN`, default on). Between the
//!   `DISTINCT` and the Expand may sit any run of row-local, deterministic
//!   operators: Filters, non-distinct projections, single hops, `[NOT]
//!   EXISTS` (correlated or decorrelated). Each one's output for a row
//!   depends only on that row, and rows of the plain path that differ only by
//!   the trail taken carry the same bindings once the anonymous relationship
//!   list is unread, so they produce the same rows above. The `DISTINCT` keys
//!   may then read the seed and what those operators bind (LDBC ic10:
//!   `WITH DISTINCT friend, city, person`). The Expand is run as a per-seed
//!   distinct endpoint walk, its rows are handed to the unchanged operators
//!   above it, and the `DISTINCT` keeps the first occurrence of each key, in
//!   the plain path's order: each endpoint is emitted at the first position
//!   the plain path reaches it from that seed.
//!
//!   The chain route also covers an exact length of two (`*2..2`, ic10), which
//!   the BFS cannot (an endpoint first seen at depth one may also end a trail
//!   of length two): every trail `a -e1- y -e2- z` with `e1 != e2` is
//!   enumerated over relationship identities only, in the plain path's order,
//!   keeping the first occurrence of each `z` per seed; only the distinct
//!   endpoints are resolved and bound.
//!
//! Neither route changes an answer, its order or an error; each counts how
//! often it served (`namidb_endpoint_distinct_total`).

use std::cell::Cell;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;

use crate::parser::ast::{visit_expression_tree, ExpressionKind, Literal};
use crate::parser::Expression;
use crate::plan::LogicalPlan;

/// Environment switch of the filter look-through; `0` restores 3.7.
pub const ENDPOINT_BFS_FILTERS_ENV: &str = "NAMIDB_ENDPOINT_BFS_FILTERS";
/// Environment switch of the chain look-through and the exact length two;
/// `0` restores 3.7.
pub const ENDPOINT_DISTINCT_CHAIN_ENV: &str = "NAMIDB_ENDPOINT_DISTINCT_CHAIN";

thread_local! {
    static FILTERS_OVERRIDE: Cell<Option<bool>> = const { Cell::new(None) };
    static CHAIN_OVERRIDE: Cell<Option<bool>> = const { Cell::new(None) };
}

/// Whether Filters above a variable-length Expand become an emission check.
pub fn bfs_filters_enabled() -> bool {
    if let Some(forced) = FILTERS_OVERRIDE.with(Cell::get) {
        return forced;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| !namidb_storage::background::env_flag_off(ENDPOINT_BFS_FILTERS_ENV))
}

/// Whether row-local operators between a `DISTINCT` and a variable-length
/// Expand are looked through.
pub fn chain_enabled() -> bool {
    if let Some(forced) = CHAIN_OVERRIDE.with(Cell::get) {
        return forced;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| !namidb_storage::background::env_flag_off(ENDPOINT_DISTINCT_CHAIN_ENV))
}

/// Force the filter look-through on or off for the calling thread (`None`
/// restores the process setting), for differential tests.
pub fn set_bfs_filters_for_tests(enabled: Option<bool>) {
    FILTERS_OVERRIDE.with(|cell| cell.set(enabled));
}

/// Force the chain look-through on or off for the calling thread (`None`
/// restores the process setting), for differential tests.
pub fn set_chain_for_tests(enabled: Option<bool>) {
    CHAIN_OVERRIDE.with(|cell| cell.set(enabled));
}

/// Which distinct-endpoint route answered.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EndpointRoute {
    /// The 3.7 endpoint BFS, nothing between it and the `DISTINCT`.
    Bfs,
    /// The endpoint BFS with Filters as its emission check.
    BfsFiltered,
    /// A chain of row-local operators over a per-seed endpoint BFS.
    ChainBfs,
    /// A chain (possibly empty) over the exact-length-two endpoint walk.
    ChainExact2,
}

impl EndpointRoute {
    /// Label of `namidb_endpoint_distinct_total{route}`.
    pub fn label(self) -> &'static str {
        match self {
            EndpointRoute::Bfs => "bfs",
            EndpointRoute::BfsFiltered => "bfs_filtered",
            EndpointRoute::ChainBfs => "chain_bfs",
            EndpointRoute::ChainExact2 => "chain_exact2",
        }
    }

    /// Every route, in label order.
    pub const ALL: [EndpointRoute; 4] = [
        EndpointRoute::Bfs,
        EndpointRoute::BfsFiltered,
        EndpointRoute::ChainBfs,
        EndpointRoute::ChainExact2,
    ];
}

static ROUTES: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

thread_local! {
    static THREAD_ROUTES: Cell<[u64; 4]> = const { Cell::new([0; 4]) };
}

pub(crate) fn record(route: EndpointRoute) {
    ROUTES[route as usize].fetch_add(1, Ordering::Relaxed);
    THREAD_ROUTES.with(|cell| {
        let mut counts = cell.get();
        counts[route as usize] += 1;
        cell.set(counts);
    });
}

/// Statements answered by each route since the process started.
pub fn route_counters() -> [(EndpointRoute, u64); 4] {
    EndpointRoute::ALL.map(|route| (route, ROUTES[route as usize].load(Ordering::Relaxed)))
}

/// Times `route` answered on THIS thread (a current-thread test runtime runs
/// the whole statement on the test thread).
pub fn thread_route_count(route: EndpointRoute) -> u64 {
    THREAD_ROUTES.with(|cell| cell.get()[route as usize])
}

static SEED_CYCLES: AtomicU64 = AtomicU64::new(0);

thread_local! {
    static THREAD_SEED_CYCLES: Cell<u64> = const { Cell::new(0) };
}

/// rQ46-1: the undirected endpoint BFS emitted a seed as its own endpoint
/// through a cycle its visited set had pruned.
pub(crate) fn record_seed_cycle() {
    SEED_CYCLES.fetch_add(1, Ordering::Relaxed);
    THREAD_SEED_CYCLES.with(|cell| cell.set(cell.get() + 1));
}

/// Seeds emitted as their own endpoint through such a cycle, since the
/// process started.
pub fn seed_cycle_count() -> u64 {
    SEED_CYCLES.load(Ordering::Relaxed)
}

/// [`seed_cycle_count`] on THIS thread.
pub fn thread_seed_cycle_count() -> u64 {
    THREAD_SEED_CYCLES.with(|cell| cell.get())
}

// ─── plan analysis ───────────────────────────────────────────────────────

/// Whether `expr` gives the same value whenever it is evaluated on the same
/// row within one statement, and reads no subquery or pattern.
///
/// Conservative: `rand()`, `randomUUID()`, `timestamp()`, the
/// `*.realtime/statement/transaction` clocks, and a temporal constructor
/// without an argument that fixes the instant (no argument, or a map with
/// none of the keys that pin it) are not.
pub(crate) fn deterministic(expr: &Expression) -> bool {
    let mut ok = true;
    visit_expression_tree(expr, &mut |e| {
        if !ok {
            return;
        }
        match &e.kind {
            ExpressionKind::Exists(_)
            | ExpressionKind::ExistsSubquery(_)
            | ExpressionKind::Subquery(_)
            | ExpressionKind::PatternComprehension(_)
            | ExpressionKind::Star => ok = false,
            ExpressionKind::FunctionCall { name, args, .. }
                if !deterministic_call(&name.joined(), args) =>
            {
                ok = false
            }
            _ => {}
        }
    });
    ok
}

fn deterministic_call(name: &str, args: &[Expression]) -> bool {
    let lower = name.to_ascii_lowercase();
    if matches!(lower.as_str(), "rand" | "randomuuid" | "timestamp") {
        return false;
    }
    if let Some((_, last)) = lower.rsplit_once('.') {
        return !matches!(last, "realtime" | "statement" | "transaction");
    }
    let pinning: &[&str] = match lower.as_str() {
        "date" | "datetime" | "localdatetime" => {
            &["year", "epochmillis", "epochseconds", "date", "datetime"]
        }
        "time" | "localtime" => &["hour", "time", "datetime", "localtime", "localdatetime"],
        _ => return true,
    };
    match args {
        [arg] => match &arg.kind {
            ExpressionKind::Literal(Literal::String(_)) => true,
            ExpressionKind::Map(map) => map
                .entries
                .iter()
                .any(|(key, _)| pinning.contains(&key.name.to_ascii_lowercase().as_str())),
            _ => false,
        },
        _ => false,
    }
}

/// Whether `expr` names `name` anywhere (subquery bodies included).
fn mentions(expr: &Expression, name: &str) -> bool {
    crate::optimize::expression_aliases(expr).contains(name)
}

/// The Filters between a `DISTINCT` and a variable-length Expand qualify as
/// an emission check: deterministic, no subquery, and none reads the
/// relationship list or the path the Expand binds.
pub(crate) fn emission_filters_ok(
    predicates: &[&Expression],
    rel_alias: Option<&str>,
    path_binding: Option<&str>,
) -> bool {
    predicates.iter().all(|predicate| {
        deterministic(predicate)
            && rel_alias.is_none_or(|name| !mentions(predicate, name))
            && path_binding.is_none_or(|name| !mentions(predicate, name))
    })
}

/// Whether the walk may hand the endpoint BFS a range that reaches past two
/// hops. Undirected, the BFS's own walk proves the seed is its own endpoint
/// only through a self-loop or two relationships between the seed and one
/// neighbour: a longer cycle back to the seed is pruned by the visited set.
/// A separate check (`seed_closed_trail` in the walker) decides the longer
/// cycles after each seed's walk, against the seed's row; a Filter that
/// sits above the walk (the chain route) cannot see that row, so the 3.8
/// routes still take an undirected range past two hops only when a Filter
/// on the way drops the seed as endpoint (`NOT a = f`, `a <> f`).
pub(crate) fn walk_ok(
    direction: crate::parser::RelationshipDirection,
    max: u32,
    filters: &[&Expression],
    source: &str,
    target: &str,
) -> bool {
    max <= 2
        || direction != crate::parser::RelationshipDirection::Both
        || filters.iter().any(|f| excludes_seed(f, source, target))
}

/// `predicate` (one of its AND terms) is `NOT a = f`, `NOT f = a`, `a <> f`
/// or `f <> a` for the seed `a` and the endpoint `f`.
fn excludes_seed(predicate: &Expression, source: &str, target: &str) -> bool {
    use crate::parser::ast::{BinaryOp, UnaryOp};
    let var = |e: &Expression, name: &str| matches!(&e.kind, ExpressionKind::Variable(id) if id.name == name);
    let pair = |l: &Expression, r: &Expression| {
        (var(l, source) && var(r, target)) || (var(l, target) && var(r, source))
    };
    crate::optimize::split_and_terms(predicate)
        .iter()
        .any(|term| match &term.kind {
            ExpressionKind::Binary {
                op: BinaryOp::Ne,
                left,
                right,
            } => pair(left, right),
            ExpressionKind::Unary {
                op: UnaryOp::Not,
                expr,
            } => matches!(
                &expr.kind,
                ExpressionKind::Binary { op: BinaryOp::Eq, left, right } if pair(left, right)
            ),
            _ => false,
        })
}

/// The operators from `top` down to the first variable-length Expand, top
/// first, and that Expand; `None` when an operator on the way is not one the
/// look-through knows (see the module documentation).
pub(crate) fn chain_to_var_length(top: &LogicalPlan) -> Option<(Vec<&LogicalPlan>, &LogicalPlan)> {
    let mut chain = Vec::new();
    let mut node = top;
    loop {
        match node {
            LogicalPlan::Expand {
                length: Some(_), ..
            } => return Some((chain, node)),
            LogicalPlan::Filter { input, .. }
            | LogicalPlan::Project {
                input,
                distinct: false,
                ..
            }
            | LogicalPlan::Expand {
                input,
                length: None,
                ..
            }
            | LogicalPlan::SemiApply { input, .. } => {
                chain.push(node);
                node = input;
            }
            LogicalPlan::HashSemiJoin { outer, .. } => {
                chain.push(node);
                node = outer;
            }
            _ => return None,
        }
    }
}

/// Whether every operator of `chain` is row-local and deterministic, so rows
/// equal in everything they carry produce equal rows above. Single hops
/// must not be shortest-path searches or bind a path; subplans may not
/// write or call procedures, and every expression in them is checked too.
pub(crate) fn chain_ok(chain: &[&LogicalPlan]) -> bool {
    chain.iter().all(|op| match op {
        LogicalPlan::Filter { predicate, .. } => deterministic(predicate),
        LogicalPlan::Project { items, .. } => {
            items.iter().all(|item| deterministic(&item.expression))
        }
        LogicalPlan::Expand {
            length: None,
            shortest: crate::plan::ShortestMode::None,
            path_binding: None,
            ..
        } => true,
        LogicalPlan::Expand { .. } => false,
        LogicalPlan::SemiApply { subplan, .. } => subplan_ok(subplan),
        LogicalPlan::HashSemiJoin {
            inner,
            on,
            residual,
            ..
        } => {
            subplan_ok(inner)
                && on
                    .iter()
                    .all(|key| deterministic(&key.build_side) && deterministic(&key.probe_side))
                && residual.as_ref().is_none_or(deterministic)
        }
        _ => false,
    })
}

/// A read-only subplan whose expressions are all deterministic.
fn subplan_ok(plan: &LogicalPlan) -> bool {
    let own = match plan {
        LogicalPlan::Create { .. }
        | LogicalPlan::Merge { .. }
        | LogicalPlan::Set { .. }
        | LogicalPlan::Remove { .. }
        | LogicalPlan::Delete { .. }
        | LogicalPlan::Foreach { .. }
        | LogicalPlan::CallProcedure { .. }
        | LogicalPlan::VectorSearch { .. }
        | LogicalPlan::MultiwayJoin { .. } => false,
        LogicalPlan::Filter { predicate, .. } => deterministic(predicate),
        LogicalPlan::Project { items, .. } => {
            items.iter().all(|item| deterministic(&item.expression))
        }
        LogicalPlan::Unwind { list, .. } => deterministic(list),
        LogicalPlan::TopN { keys, .. } => keys.iter().all(|key| deterministic(&key.expression)),
        LogicalPlan::Aggregate {
            group_by,
            aggregations,
            ..
        } => {
            group_by.iter().all(|(e, _)| deterministic(e))
                && aggregations.iter().all(|(_, agg)| {
                    let text = format!("{agg:?}").to_ascii_lowercase();
                    !["\"rand\"", "\"randomuuid\"", "\"timestamp\"", "realtime"]
                        .iter()
                        .any(|needle| text.contains(needle))
                })
        }
        _ => true,
    };
    own && plan.children().into_iter().all(subplan_ok)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn expr(text: &str) -> Expression {
        let q = crate::parser::parse(&format!("RETURN {text} AS x")).expect("parses");
        let clauses = &q.head.clauses;
        let crate::parser::ast::Clause::Return(ret) = &clauses[clauses.len() - 1] else {
            panic!("RETURN")
        };
        ret.items[0].expression.clone()
    }

    #[test]
    fn temporal_constructors_are_deterministic_only_when_pinned() {
        assert!(deterministic(&expr("datetime({epochMillis: 5})")));
        assert!(deterministic(&expr("date('2020-01-01')")));
        assert!(deterministic(&expr(
            "datetime({epochMillis: n.b}).month = $m"
        )));
        assert!(!deterministic(&expr("datetime()")));
        assert!(!deterministic(&expr("datetime({timezone: 'UTC'})")));
        assert!(!deterministic(&expr("date.realtime()")));
        assert!(!deterministic(&expr("rand() < 0.5")));
        assert!(!deterministic(&expr("timestamp()")));
        assert!(deterministic(&expr("toInteger(n.x) + 1")));
        assert!(!deterministic(&expr("EXISTS { MATCH (n)--() }")));
    }
}
