//! 3.7: a correlated `Apply` over a chain of hops, answered as a left-outer
//! (or inner) hash join instead of one subplan run per input row.
//!
//! An `OPTIONAL MATCH` whose pattern must match as a whole lowers to
//! `Apply { optional: Some(..) }`: for every input row the subplan (Filters
//! over single-hop Expands over an `Argument`) runs once, and an input row
//! the subplan rejects is kept once with the pattern's new aliases set to
//! NULL. With many input rows that is many small walks, each re-reading its
//! edges alone and copying every imported binding (a collected list
//! included) into every row it expands.
//!
//! Here the input rows are taken a window at a time:
//!
//! * the chain below the subplan's top Filters runs ONCE over the window's
//!   distinct values of the bindings the chain itself reads (the join key),
//!   each argument row tagged with its key group, so the hops read their
//!   edges for the whole window together and the chain's rows carry only
//!   the key bindings;
//! * the chain's rows are hashed by key group (the build side) and every
//!   input row of the window probes its group;
//! * the subplan's top Filters are the join's residual. 3.8: its longest
//!   leading run of predicates that read no lent binding (the build part:
//!   they read only the chain row and parameters, `b.num <= 2`) is
//!   evaluated ONCE per chain row on the build side, and only the rest
//!   (the probe part, `f IN fs`) on each probed pair, exactly as the
//!   subplan would have (the chain row plus the imported bindings the
//!   residual reads, in the same order). Keeping a prefix keeps the per-pair
//!   evaluation order; a build predicate that errors sends its window to the
//!   per-row runs, so the error is the per-row one;
//! * a probe that keeps no pair emits the input row once with the
//!   pattern's aliases NULL (left-outer), or nothing (inner join).
//!
//! Every operator of such a chain maps each argument row to rows that keep
//! its bindings, so one run over the window's argument rows yields exactly
//! the union of the per-row runs. Output order is the per-row order: input
//! rows in order, each followed by its group's rows in the chain's order.
//! A window whose chain run fails with an evaluation error (a predicate that
//! errors on a row a per-row run would not have reached) or meets the row
//! cap is answered by the per-row runs instead, so errors stay the per-row
//! path's. `NAMIDB_APPLY_HASH_JOIN=0` turns the join off.
//!
//! Under a LIMIT (3.8) the join stops probing once the cap is reached, as
//! the per-row loop stops before its next input row, and a window it hands
//! to the per-row runs gets only the cap that is left, so no error from a
//! row past the cap surfaces.

use std::cell::Cell;
use std::collections::{BTreeSet, HashMap};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;

use namidb_storage::Snapshot;

use super::expr::{evaluate, Params};
use super::row::Row;
use super::value::RuntimeValue;
use super::walker::{ExecError, PlanRouting};
use crate::parser::Expression;
use crate::plan::logical::LogicalPlan;
use crate::plan::ShortestMode;

/// Hidden binding that carries an argument row's key group through the
/// chain (a leading space: no Cypher identifier can name it).
const GROUP: &str = " apply_join_group";

/// Distinct key groups of the first chain run. Later windows double while
/// a run stays under [`SMALL_RUN_ROWS`] chain rows (up to
/// [`MAX_WINDOW_GROUPS`]) and halve once one passes [`LARGE_RUN_ROWS`], so a
/// window of high-degree keys holds a bounded build side.
const FIRST_WINDOW_GROUPS: usize = 16;
const MAX_WINDOW_GROUPS: usize = 1024;
const SMALL_RUN_ROWS: usize = 16 * 1024;
const LARGE_RUN_ROWS: usize = 64 * 1024;

/// Input rows answered through the join (for tests and metrics).
static JOINED_ROWS: AtomicU64 = AtomicU64::new(0);
/// Build-side predicate evaluations (one per chain row and predicate).
static BUILD_EVALS: AtomicU64 = AtomicU64::new(0);
/// Probe-side predicate evaluations (one per probed pair and predicate).
static PROBE_EVALS: AtomicU64 = AtomicU64::new(0);

thread_local! {
    static TEST_SWITCH: Cell<Option<bool>> = const { Cell::new(None) };
}

/// Override the switch on the CURRENT thread (`None` restores the process
/// setting). For differential tests.
pub fn set_for_tests(on: Option<bool>) {
    TEST_SWITCH.with(|cell| cell.set(on));
}

/// Input rows answered through the join since the process started.
pub fn joined_rows() -> u64 {
    JOINED_ROWS.load(Ordering::Relaxed)
}

/// `(input rows answered through the join, build-side predicate
/// evaluations, probe-side predicate evaluations)` since the process
/// started (3.8).
pub fn counters() -> (u64, u64, u64) {
    (
        JOINED_ROWS.load(Ordering::Relaxed),
        BUILD_EVALS.load(Ordering::Relaxed),
        PROBE_EVALS.load(Ordering::Relaxed),
    )
}

thread_local! {
    static CARRY_TEST_SWITCH: Cell<Option<bool>> = const { Cell::new(None) };
}

/// Override [`carry_enabled`] on the CURRENT thread (`None` restores the
/// process setting). For differential tests.
pub fn set_carry_for_tests(on: Option<bool>) {
    CARRY_TEST_SWITCH.with(|cell| cell.set(on));
}

/// Whether Expand and Apply rows drop the bindings nothing above reads
/// (`NAMIDB_CARRY_LIVENESS`, default on): a collected list carried into a
/// walk is otherwise copied onto every row the walk produces.
pub(crate) fn carry_enabled() -> bool {
    static PROCESS: OnceLock<bool> = OnceLock::new();
    CARRY_TEST_SWITCH
        .with(Cell::get)
        .unwrap_or_else(|| *PROCESS.get_or_init(|| env_on("NAMIDB_CARRY_LIVENESS")))
}

fn env_on(name: &str) -> bool {
    std::env::var(name).map_or(true, |raw| {
        !matches!(
            raw.trim().to_ascii_lowercase().as_str(),
            "0" | "false" | "off" | "no"
        )
    })
}

/// Whether a correlated `Apply` over a chain may run as a hash join
/// (`NAMIDB_APPLY_HASH_JOIN`, default on).
pub(crate) fn enabled() -> bool {
    static PROCESS: OnceLock<bool> = OnceLock::new();
    TEST_SWITCH
        .with(Cell::get)
        .unwrap_or_else(|| *PROCESS.get_or_init(|| env_on("NAMIDB_APPLY_HASH_JOIN")))
}

/// A subplan the join can answer.
pub(crate) struct Shape<'a> {
    /// The subplan below its top Filters: Filters and single-hop Expands
    /// over one `Argument`.
    chain: &'a LogicalPlan,
    /// The top Filters' predicates, innermost first (the order a per-row
    /// run evaluates them in).
    residual: Vec<&'a Expression>,
    /// How many leading `residual` predicates read no lent binding: they
    /// are evaluated once per chain row on the build side (3.8).
    build: usize,
    /// The `Argument` bindings the chain reads: the join key.
    keys: Vec<String>,
    /// The other `Argument` bindings the residual reads, lent to each
    /// probed pair from its input row.
    lent: Vec<String>,
}

/// The [`Shape`] of `subplan`, or `None` when it is not a chain the join
/// answers exactly.
pub(crate) fn shape(subplan: &LogicalPlan) -> Option<Shape<'_>> {
    let mut residual = Vec::new();
    let mut chain = subplan;
    while let LogicalPlan::Filter { input, predicate } = chain {
        residual.push(predicate);
        chain = input;
    }
    residual.reverse();
    let mut read: BTreeSet<String> = BTreeSet::new();
    let (bindings, hops) = walk_chain(chain, &mut read)?;
    if hops == 0 {
        return None;
    }
    let keys: Vec<String> = bindings
        .iter()
        .filter(|b| read.contains(*b))
        .cloned()
        .collect();
    let mut residual_reads: BTreeSet<String> = BTreeSet::new();
    for predicate in &residual {
        residual_reads.extend(crate::optimize::expression_aliases(predicate));
    }
    let lent: Vec<String> = bindings
        .iter()
        .filter(|b| !read.contains(*b) && residual_reads.contains(*b))
        .cloned()
        .collect();
    let build = build_prefix(&residual, &lent);
    Some(Shape {
        chain,
        residual,
        build,
        keys,
        lent,
    })
}

/// The length of the longest leading run of `residual` whose predicates
/// read none of `lent` (3.8). A prefix, not every such predicate, so a
/// probed pair still evaluates its predicates in the per-row order.
fn build_prefix(residual: &[&Expression], lent: &[String]) -> usize {
    residual
        .iter()
        .take_while(|predicate| {
            let reads = crate::optimize::expression_aliases(predicate);
            !lent.iter().any(|name| reads.contains(name))
        })
        .count()
}

/// Whether `row` passes every build-side predicate (3.8), evaluated in
/// order with the per-row short circuit.
fn build_holds(
    shape: &Shape<'_>,
    row: &Row,
    params: &Params,
) -> Result<bool, super::expr::EvalError> {
    for predicate in &shape.residual[..shape.build] {
        BUILD_EVALS.fetch_add(1, Ordering::Relaxed);
        match evaluate(predicate, row, params)? {
            RuntimeValue::Bool(true) => {}
            _ => return Ok(false),
        }
    }
    Ok(true)
}

/// The leaf `Argument`'s bindings and the number of hops of a chain, with
/// every alias the chain's operators read collected into `read`; `None` for
/// any other operator.
fn walk_chain<'a>(
    plan: &'a LogicalPlan,
    read: &mut BTreeSet<String>,
) -> Option<(&'a [String], usize)> {
    match plan {
        LogicalPlan::Argument { bindings } => Some((bindings, 0)),
        LogicalPlan::Filter { input, predicate } => {
            read.extend(crate::optimize::expression_aliases(predicate));
            walk_chain(input, read)
        }
        LogicalPlan::Expand {
            input,
            source,
            rel_alias,
            target_alias,
            length,
            optional: false,
            shortest: ShortestMode::None,
            path_binding: None,
            unique_rels,
            ..
        } if length.as_ref().is_none_or(|l| {
            l.min == 1 && l.max == 1 && l.min_param.is_none() && l.max_param.is_none()
        }) =>
        {
            read.insert(source.clone());
            read.insert(target_alias.clone());
            if let Some(rel) = rel_alias {
                read.insert(rel.clone());
            }
            read.extend(unique_rels.iter().cloned());
            walk_chain(input, read).map(|(bindings, hops)| (bindings, hops + 1))
        }
        _ => None,
    }
}

/// Answer `rows` through the join: `optional` pads an input row the
/// subplan rejects (left-outer), `None` drops it (inner). `cap` stops before
/// the next input row once that many rows are out (a LIMIT above), exactly
/// where the per-row loop stops.
#[allow(clippy::too_many_arguments)]
pub(crate) async fn apply_hash_join(
    mut rows: Vec<Row>,
    subplan: &LogicalPlan,
    shape: &Shape<'_>,
    optional: Option<&[String]>,
    snapshot: &Snapshot<'_>,
    params: &Params,
    routing: &PlanRouting,
    keep: Option<&std::collections::BTreeSet<String>>,
    cap: Option<usize>,
) -> Result<Vec<Row>, ExecError> {
    let capped = |out: &Vec<Row>| cap.is_some_and(|cap| out.len() >= cap);
    // A hop target only the residual reads, by identity, and nothing above
    // keeps, binds as an id-only stub instead of a hydrated node.
    let stubbed = keep.and_then(|keep| stub_routing(shape, keep, routing));
    let chain_routing = stubbed.as_ref().unwrap_or(routing);
    let mut out = Vec::with_capacity(rows.len());
    let mark = crate::exec::memory::frame_base();
    let mut meter = crate::exec::memory::GrowthMeter::new();
    let mut guard = crate::exec::limits::DeadlineProbe::new();
    let mut start = 0usize;
    let mut window_groups = FIRST_WINDOW_GROUPS;
    while start < rows.len() {
        if capped(&out) {
            break;
        }
        crate::exec::limits::check_deadline()?;
        meter.observe(&out)?;
        // The window: input rows from `start` until `window_groups` distinct
        // keys are seen. `member_group[i - start]` is row i's group.
        let mut groups: Vec<Vec<Option<RuntimeValue>>> = Vec::new();
        let mut by_hash: HashMap<u64, Vec<usize>> = HashMap::new();
        let mut member_group: Vec<usize> = Vec::new();
        let mut end = start;
        while end < rows.len() {
            let values: Vec<Option<RuntimeValue>> = shape
                .keys
                .iter()
                .map(|name| rows[end].get(name).cloned())
                .collect();
            let bucket = by_hash
                .entry(crate::exec::subquery_memo::values_hash(&values))
                .or_default();
            if let Some(&group) = bucket.iter().find(|&&group| groups[group] == values) {
                member_group.push(group);
                end += 1;
                continue;
            }
            if groups.len() == window_groups {
                break;
            }
            bucket.push(groups.len());
            member_group.push(groups.len());
            groups.push(values);
            end += 1;
        }
        drop(by_hash);
        let batch: Vec<Row> = groups
            .iter()
            .enumerate()
            .map(|(group, values)| {
                let mut row = Row::new();
                for (name, value) in shape.keys.iter().zip(values) {
                    if let Some(v) = value {
                        row.set(name.clone(), v.clone());
                    }
                }
                row.set(GROUP.to_string(), RuntimeValue::Integer(group as i64));
                row
            })
            .collect();
        drop(groups);
        let chain = match super::walker::run_semi_chain(
            shape.chain,
            batch,
            snapshot,
            params,
            chain_routing,
        )
        .await
        {
            // 3.8: the build-side predicates, once per chain row.
            Ok(chain_rows) => filter_build(shape, chain_rows, params, &mut guard),
            Err(e) => Err(e),
        };
        let chain_rows = match chain {
            Ok(chain_rows) => chain_rows,
            Err(ExecError::Eval(_)) | Err(ExecError::RowCap(_)) => {
                // Per-row runs answer this window, with their own errors,
                // under the cap that is left.
                crate::exec::memory::restore(mark);
                let window: Vec<Row> = rows[start..end].iter_mut().map(std::mem::take).collect();
                let left = cap.map(|cap| cap.saturating_sub(out.len()));
                let answered = super::walker::apply_rows_per_row(
                    window, subplan, optional, snapshot, params, routing, keep, left,
                )
                .await?;
                out.extend(answered);
                start = end;
                continue;
            }
            Err(other) => return Err(other),
        };
        let mut chain_meter = crate::exec::memory::GrowthMeter::new();
        chain_meter.finish(&chain_rows)?;
        if chain_rows.len() > LARGE_RUN_ROWS {
            window_groups = (window_groups / 2).max(1);
        } else if chain_rows.len() < SMALL_RUN_ROWS {
            window_groups = (window_groups * 2).min(MAX_WINDOW_GROUPS);
        }
        // Build side: the chain's rows by key group, in the chain's order.
        let mut built: Vec<Vec<Row>> =
            vec![Vec::new(); member_group.iter().max().map_or(0, |m| m + 1)];
        for mut row in chain_rows {
            if let Some(RuntimeValue::Integer(group)) = row.bindings.remove(GROUP) {
                if let Some(slot) = built.get_mut(group as usize) {
                    slot.push(row);
                }
            }
        }
        // Probe: every input row of the window, in order.
        let mut probed = 0usize;
        for (offset, &group) in member_group.iter().enumerate() {
            if capped(&out) {
                break;
            }
            probed += 1;
            let index = start + offset;
            meter.observe(&out)?;
            let mut matched = false;
            for candidate in built[group].iter_mut() {
                guard.tick()?;
                if !residual_holds(shape, candidate, &mut rows[index], params)? {
                    continue;
                }
                out.push(super::walker::carry_merge(&rows[index], candidate, keep));
                matched = true;
            }
            if !matched {
                if let Some(pad) = optional {
                    let mut padded = std::mem::take(&mut rows[index]);
                    super::walker::carry_retain(&mut padded, keep);
                    for name in pad {
                        padded.set(name.clone(), RuntimeValue::Null);
                    }
                    out.push(padded);
                }
            }
        }
        JOINED_ROWS.fetch_add(probed as u64, Ordering::Relaxed);
        crate::exec::memory::restore(mark);
        start = end;
    }
    meter.finish(&out)?;
    Ok(out)
}

/// The chain rows that pass the build-side predicates (3.8); an evaluation
/// error is returned as is, for the caller's per-row fallback.
fn filter_build(
    shape: &Shape<'_>,
    chain_rows: Vec<Row>,
    params: &Params,
    guard: &mut crate::exec::limits::DeadlineProbe,
) -> Result<Vec<Row>, ExecError> {
    if shape.build == 0 {
        return Ok(chain_rows);
    }
    let mut kept = Vec::with_capacity(chain_rows.len());
    for row in chain_rows {
        guard.tick()?;
        if build_holds(shape, &row, params)? {
            kept.push(row);
        }
    }
    Ok(kept)
}

/// `routing` with the chain's hop targets bound as id-only stubs where
/// that cannot change an answer: the target is not one of the imported
/// bindings, nothing above the Apply keeps it (`keep`), no Filter inside
/// the chain reads it, and the residual reads it only by identity (`x IN
/// list`, `x = y`, `x <> y`, which compare nodes by id). `None` when no
/// target qualifies.
fn stub_routing(
    shape: &Shape<'_>,
    keep: &BTreeSet<String>,
    routing: &PlanRouting,
) -> Option<PlanRouting> {
    let mut targets = Vec::new();
    let mut filtered: BTreeSet<String> = BTreeSet::new();
    let mut plan = shape.chain;
    loop {
        match plan {
            LogicalPlan::Filter { input, predicate } => {
                filtered.extend(crate::optimize::expression_aliases(predicate));
                plan = input;
            }
            LogicalPlan::Expand {
                input,
                target_alias,
                back_reference: false,
                ..
            } => {
                targets.push(target_alias);
                plan = input;
            }
            LogicalPlan::Expand { input, .. } => plan = input,
            _ => break,
        }
    }
    let mut stubbed: Option<PlanRouting> = None;
    for target in targets {
        if keep.contains(target)
            || filtered.contains(target)
            || shape.keys.contains(target)
            || shape.lent.contains(target)
            || !shape
                .residual
                .iter()
                .all(|predicate| reads_only_identity(predicate, target))
        {
            continue;
        }
        let base = stubbed.as_ref().unwrap_or(routing);
        if let Some(next) = base.with_stub_target(target) {
            stubbed = Some(next);
        }
    }
    stubbed
}

/// Whether every read of `alias` in `expr` reads only its identity: an
/// `alias IN <list>`, or an `=` / `<>` with `alias` on one side, the other
/// side not reading it, under AND / OR / XOR / NOT.
fn reads_only_identity(expr: &Expression, alias: &str) -> bool {
    use crate::parser::ast::{BinaryOp, UnaryOp};
    use crate::parser::ExpressionKind;
    let is_alias =
        |e: &Expression| matches!(&e.kind, ExpressionKind::Variable(i) if i.name == alias);
    let mentions = |e: &Expression| crate::optimize::expression_aliases(e).contains(alias);
    match &expr.kind {
        ExpressionKind::In { item, list } if is_alias(item) => !mentions(list),
        ExpressionKind::Binary {
            op: BinaryOp::Eq | BinaryOp::Ne,
            left,
            right,
        } if is_alias(left) || is_alias(right) => {
            let other = if is_alias(left) { right } else { left };
            !mentions(other)
        }
        ExpressionKind::Binary {
            op: BinaryOp::And | BinaryOp::Or | BinaryOp::Xor,
            left,
            right,
        } => reads_only_identity(left, alias) && reads_only_identity(right, alias),
        ExpressionKind::Unary {
            op: UnaryOp::Not,
            expr,
        } => reads_only_identity(expr, alias),
        _ => !mentions(expr),
    }
}

/// Whether the residual holds for one probed pair. The imported bindings it
/// reads are moved from the input row into the chain row for the check and
/// back after it, so a collected list is never copied per pair.
fn residual_holds(
    shape: &Shape<'_>,
    candidate: &mut Row,
    input: &mut Row,
    params: &Params,
) -> Result<bool, ExecError> {
    let probe = &shape.residual[shape.build..];
    if probe.is_empty() {
        return Ok(true);
    }
    let mut present: Vec<&str> = Vec::with_capacity(shape.lent.len());
    for name in &shape.lent {
        if let Some((key, value)) = input.bindings.remove_entry(name.as_str()) {
            candidate.bindings.insert(key, value);
            present.push(name);
        }
    }
    let mut verdict = Ok(true);
    for predicate in probe {
        PROBE_EVALS.fetch_add(1, Ordering::Relaxed);
        match evaluate(predicate, candidate, params) {
            Ok(RuntimeValue::Bool(true)) => {}
            Ok(_) => {
                verdict = Ok(false);
                break;
            }
            Err(e) => {
                verdict = Err(e.into());
                break;
            }
        }
    }
    for name in present {
        if let Some((key, value)) = candidate.bindings.remove_entry(name) {
            input.bindings.insert(key, value);
        }
    }
    verdict
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The optimised subplan of the first OPTIONAL Apply of `query`.
    fn optional_subplan(query: &str) -> LogicalPlan {
        fn find(plan: &LogicalPlan) -> Option<&LogicalPlan> {
            if let LogicalPlan::Apply {
                subplan,
                optional: Some(_),
                ..
            } = plan
            {
                return Some(subplan);
            }
            plan.children().into_iter().find_map(find)
        }
        let plan = crate::optimize(
            crate::lower(&crate::parse(query).unwrap()).unwrap(),
            &crate::StatsCatalog::empty(),
        );
        find(&plan).expect("an OPTIONAL Apply").clone()
    }

    /// The residual predicates of `query`'s join shape, as text, split into
    /// (build, probe).
    fn split(query: &str) -> (Vec<String>, Vec<String>) {
        let subplan = optional_subplan(query);
        let shape = shape(&subplan).expect("a join shape");
        let text = |p: &&Expression| {
            crate::optimize::expression_aliases(p)
                .into_iter()
                .collect::<Vec<_>>()
                .join(",")
        };
        (
            shape.residual[..shape.build].iter().map(text).collect(),
            shape.residual[shape.build..].iter().map(text).collect(),
        )
    }

    #[test]
    fn a_predicate_over_the_chain_row_alone_is_evaluated_on_the_build_side() {
        let (build, probe) = split(
            "MATCH (l:L) OPTIONAL MATCH (l)-[:T]->(a) \
             OPTIONAL MATCH (l)-[:T]->(b) WHERE b.num <= 2 RETURN count(*)",
        );
        assert_eq!(build, vec!["b".to_string()]);
        assert!(probe.is_empty(), "{probe:?}");
    }

    #[test]
    fn a_predicate_over_a_lent_binding_stays_on_the_probe_side() {
        let (build, probe) = split(
            "MATCH (g:G)<-[:M]-(f) WITH g, collect(f) AS fs \
             OPTIONAL MATCH (g)-[:O]->(q)-[:C]->(x) WHERE x IN fs RETURN count(q)",
        );
        assert!(build.is_empty(), "{build:?}");
        assert_eq!(probe.len(), 1);
        assert!(probe[0].contains("fs"), "{probe:?}");
    }

    #[test]
    fn only_a_leading_run_goes_to_the_build_side() {
        let residual_of = |query: &str| {
            let subplan = optional_subplan(query);
            let shape = shape(&subplan).expect("a join shape");
            (shape.residual.len(), shape.build, shape.lent.clone())
        };
        // Whatever order the optimiser leaves the conjuncts in, the build
        // part is exactly the leading predicates that read no lent binding.
        for query in [
            "MATCH (a:P) MATCH (a)-[:K]->(c) WITH a, collect(c) AS fs \
             OPTIONAL MATCH (a)-[:K]->(b) WHERE b.w <= 2 AND b IN fs RETURN count(b)",
            "MATCH (a:P) MATCH (a)-[:K]->(c) WITH a, collect(c) AS fs \
             OPTIONAL MATCH (a)-[:K]->(b) WHERE b IN fs AND b.w <= 2 RETURN count(b)",
        ] {
            let subplan = optional_subplan(query);
            let shape = shape(&subplan).expect("a join shape");
            let (len, build, lent) = residual_of(query);
            assert_eq!(lent, vec!["fs".to_string()], "{query}");
            let expected = shape
                .residual
                .iter()
                .take_while(|p| !crate::optimize::expression_aliases(p).contains("fs"))
                .count();
            assert_eq!(build, expected, "{query}");
            assert!(
                build < len,
                "{query}: the `IN fs` test is never on the build side"
            );
        }
    }

    #[test]
    fn build_prefix_stops_at_the_first_lent_read() {
        let parse_where = |text: &str| {
            let query = crate::parse(&format!("MATCH (b) WHERE {text} RETURN b")).unwrap();
            let crate::parser::ast::Clause::Match(m) = &query.head.clauses[0] else {
                panic!("a MATCH");
            };
            m.where_.clone().unwrap()
        };
        let lent = vec!["fs".to_string()];
        let own = parse_where("b.num <= 2");
        let other = parse_where("b.w = 1");
        let uses = parse_where("b IN fs");
        assert_eq!(build_prefix(&[&own, &other], &lent), 2);
        assert_eq!(build_prefix(&[&own, &uses, &other], &lent), 1);
        assert_eq!(build_prefix(&[&uses, &own], &lent), 0);
        assert_eq!(build_prefix(&[], &lent), 0);
    }
}
