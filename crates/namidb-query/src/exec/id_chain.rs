//! Id-only correlated chains (3.7).
//!
//! A correlated subplan that walks a chain of single hops from a node its
//! outer row binds, and whose answer needs only the identities the chain
//! reaches, used to run as rows: every hop bound its endpoint (a node value,
//! often with its properties), copied the outer row into every expanded
//! row, and the consumer then threw almost all of it away. Three consumers
//! take the id route here instead:
//!
//! * a correlated `[NOT] EXISTS` whose chain ends on a bound node
//!   (`semi_apply_batched`): the outer rows' starts are walked by id, the
//!   bound end's partners over the last hop are read once into a set, and a
//!   row matches when one reached node is in it;
//! * an `OPTIONAL MATCH` chain over its argument whose Filters only test
//!   `x IN <list>` on the chain's nodes, and whose new aliases are read
//!   above only by identity (`apply_rows_keep`): each list becomes an id set
//!   once per outer row, and a kept alias is bound as the id-only stub the
//!   Expand itself would bind;
//! * a streamed chain under an aggregate (a pattern comprehension or a
//!   `COUNT`) whose rows leave through a projection of values the chain
//!   does not bind (`stream_pipe::run_stages`): every row of one outer row
//!   is then the same row, so only the number of paths whose Filters hold
//!   matters. The Filters run once per distinct end node, with that node
//!   bound as the hop binds it, and the projected row is handed on once per
//!   path.
//!
//! The walk reads each level's partners with the id-only neighbour read
//! (`read_level_neighbour_ids`: the order and multiplicity of the row path's
//! read) and proves each reached node's labels (or, unlabelled, existence)
//! in one batch, as the Expand's id-only stub route does. Paths keep the row
//! path's order (outer row, then each hop's partners in read order).
//!
//! Relationship uniqueness: two hops whose types can coincide could walk
//! the same relationship, which the row path may refuse. A relationship
//! joins exactly one pair of nodes, so when no walked path holds two such
//! hops over the same pair of nodes no relationship repeats and every path
//! is one the row path keeps; if one does, the id route declines and the
//! row path answers. A hop that must differ from a relationship bound
//! outside the chain also declines.
//!
//! The statement memo (`subquery_memo`, read statements only) keeps each
//! start node's walk per chain, so a start that many outer rows (or both
//! sides of many relationships) reach is walked once per statement. Entries
//! count against the memo's byte cap; past it a walk is simply not kept.
//! A walk is bounded by [`MAX_PATHS`] paths and checked against the query's
//! memory budget and deadline; over the bound the id route declines.
//! `NAMIDB_ID_CHAINS=0` restores the row paths.

use std::cell::Cell;
use std::collections::{BTreeSet, HashMap};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

use namidb_core::id::NodeId;
use namidb_storage::Snapshot;

use super::expr::{evaluate, Params};
use super::row::Row;
use super::value::{NodeValue, RuntimeValue};
use super::walker::{
    prepare_expand_targets, projected_node, read_level_neighbour_ids, resolve_edge_types,
    EdgeReadMode, ExecError, ExpandTargets, PlanRouting,
};
use crate::parser::{Expression, ExpressionKind, RelationshipDirection};
use crate::plan::logical::LogicalPlan;
use crate::plan::ShortestMode;

/// Environment switch; `0` / `off` / `false` restores the row paths.
pub const ID_CHAINS_ENV: &str = "NAMIDB_ID_CHAINS";

/// Most hops one chain may have.
const MAX_HOPS: usize = 6;
/// Most paths one walk may hold (over every start it walks).
const MAX_PATHS: usize = 1 << 22;

thread_local! {
    static TEST_SWITCH: Cell<Option<bool>> = const { Cell::new(None) };
}

/// Override the switch on the CURRENT thread (`None` restores the process
/// setting). For differential tests.
pub fn set_for_tests(on: Option<bool>) {
    TEST_SWITCH.with(|cell| cell.set(on));
}

/// Whether the id route is on.
pub(crate) fn enabled() -> bool {
    if let Some(on) = TEST_SWITCH.with(Cell::get) {
        return on;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| !namidb_storage::background::env_flag_off(ID_CHAINS_ENV))
}

static WALKED: AtomicU64 = AtomicU64::new(0);
static REUSED: AtomicU64 = AtomicU64::new(0);
static SEMI_ROWS: AtomicU64 = AtomicU64::new(0);
static OPTIONAL_ROWS: AtomicU64 = AtomicU64::new(0);
static TAIL_ROWS: AtomicU64 = AtomicU64::new(0);
static DECLINED: AtomicU64 = AtomicU64::new(0);
static LATE_PROOF: AtomicU64 = AtomicU64::new(0);

/// Environment switch of the late proof (3.8); `0` / `off` / `false`
/// proves every node a walk reaches, as 3.7.
pub const ID_CHAIN_LATE_PROOF_ENV: &str = "NAMIDB_ID_CHAIN_LATE_PROOF";

thread_local! {
    static LATE_PROOF_SWITCH: Cell<Option<bool>> = const { Cell::new(None) };
}

/// Override the late-proof switch on the CURRENT thread (`None` restores
/// the process setting). For differential tests.
pub fn set_late_proof_for_tests(on: Option<bool>) {
    LATE_PROOF_SWITCH.with(|cell| cell.set(on));
}

fn late_proof_enabled() -> bool {
    if let Some(on) = LATE_PROOF_SWITCH.with(Cell::get) {
        return on;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| !namidb_storage::background::env_flag_off(ID_CHAIN_LATE_PROOF_ENV))
}

/// Chain walks run with the late proof (a window of OPTIONAL rows, or a
/// batch of `[NOT] EXISTS` rows) since process start (3.8).
pub fn late_proof_counter() -> u64 {
    LATE_PROOF.load(Ordering::Relaxed)
}

/// `(start nodes walked, walks reused from the statement memo, outer rows
/// answered by the [NOT] EXISTS route, by the OPTIONAL route, by the
/// streamed-tail route, chains the id route declined)` since process start.
pub fn counters() -> (u64, u64, u64, u64, u64, u64) {
    (
        WALKED.load(Ordering::Relaxed),
        REUSED.load(Ordering::Relaxed),
        SEMI_ROWS.load(Ordering::Relaxed),
        OPTIONAL_ROWS.load(Ordering::Relaxed),
        TAIL_ROWS.load(Ordering::Relaxed),
        DECLINED.load(Ordering::Relaxed),
    )
}

fn declined<T>() -> Option<T> {
    DECLINED.fetch_add(1, Ordering::Relaxed);
    None
}

/// One single hop of a chain.
#[derive(Clone, Copy)]
pub(crate) struct ChainHop<'p> {
    pub source: &'p str,
    pub edge_type: Option<&'p [String]>,
    pub direction: RelationshipDirection,
    pub rel_alias: Option<&'p str>,
    pub target_alias: &'p str,
    pub target_labels: &'p [String],
    pub unique_rels: &'p crate::plan::UniqueRels,
}

/// The hop an `Expand` operator is, when it is a plain single hop (not
/// optional, not a shortest path, no path binding). `back_reference` is
/// returned beside it.
pub(crate) fn hop_of(plan: &LogicalPlan) -> Option<(ChainHop<'_>, bool, &LogicalPlan)> {
    let LogicalPlan::Expand {
        input,
        source,
        edge_type,
        direction,
        rel_alias,
        target_alias,
        target_labels,
        length,
        optional: false,
        back_reference,
        shortest: ShortestMode::None,
        path_binding: None,
        unique_rels,
    } = plan
    else {
        return None;
    };
    let single = length
        .as_ref()
        .is_none_or(|l| l.min == 1 && l.max == 1 && l.min_param.is_none() && l.max_param.is_none());
    if !single {
        return None;
    }
    Some((
        ChainHop {
            source,
            edge_type: edge_type.as_deref(),
            direction: *direction,
            rel_alias: rel_alias.as_deref(),
            target_alias,
            target_labels,
            unique_rels,
        },
        *back_reference,
        input,
    ))
}

/// Whether `hops` (innermost first) form one chain the walk can run: each
/// hop leaves from the previous hop's target, every target is new, and
/// every relationship a hop must differ from is one of the chain's own.
pub(crate) fn chain_ok(hops: &[ChainHop<'_>]) -> bool {
    if hops.is_empty() || hops.len() > MAX_HOPS {
        return false;
    }
    let rels: BTreeSet<&str> = hops.iter().filter_map(|hop| hop.rel_alias).collect();
    let mut seen: BTreeSet<&str> = BTreeSet::new();
    seen.insert(hops[0].source);
    for (i, hop) in hops.iter().enumerate() {
        if i > 0 && hop.source != hops[i - 1].target_alias {
            return false;
        }
        if !seen.insert(hop.target_alias) {
            return false;
        }
        if hop
            .unique_rels
            .iter()
            .any(|name| !rels.contains(name.as_str()))
        {
            return false;
        }
    }
    true
}

/// Whether the streamed aggregate's id-chain tail (`stream_pipe`'s
/// `id_chain_tail`) can take an aggregate over `input`, as far as the plan
/// alone decides: (outermost first) per-row Filters and Projects that call
/// nothing volatile, one Project that discards its input and reads nothing
/// the chain binds, Filters that read no chain binding but the last
/// endpoint, then two or more contiguous plain hops that form one chain, with
/// no further hop below them. The columnar aggregate (`exec::col_agg`)
/// leaves such a plan to that route, which counts the paths per distinct end
/// node instead of folding a row per path.
pub(crate) fn streamed_tail_shape(input: &LogicalPlan) -> bool {
    use crate::exec::subquery_memo::volatile_expression;
    // The per-row stages above the chain, outermost first.
    let mut stack: Vec<&LogicalPlan> = Vec::new();
    let mut cursor = input;
    while let LogicalPlan::Filter { input, .. } | LogicalPlan::Project { input, .. } = cursor {
        stack.push(cursor);
        cursor = input;
    }
    let mut filters: Vec<&Expression> = Vec::new();
    while let Some(&top) = stack.last() {
        let LogicalPlan::Filter { predicate, .. } = top else {
            break;
        };
        filters.push(predicate);
        stack.pop();
    }
    let Some(LogicalPlan::Project {
        items,
        distinct: false,
        discard_input_bindings: true,
        ..
    }) = stack.pop()
    else {
        return false;
    };
    for stage in &stack {
        let volatile = match stage {
            LogicalPlan::Filter { predicate, .. } => volatile_expression(predicate),
            LogicalPlan::Project {
                items,
                distinct: false,
                ..
            } => items
                .iter()
                .any(|item| volatile_expression(&item.expression)),
            _ => true,
        };
        if volatile {
            return false;
        }
    }
    let mut hops: Vec<ChainHop<'_>> = Vec::new();
    while let Some((hop, back_reference, input)) = hop_of(cursor) {
        if back_reference {
            return false;
        }
        hops.push(hop);
        cursor = input;
    }
    hops.reverse();
    if hops.len() < 2 || !chain_ok(&hops) {
        return false;
    }
    // No further hop below the chain that a streamed pipe would join to it.
    loop {
        match cursor {
            LogicalPlan::Filter { input, .. } | LogicalPlan::Project { input, .. } => {
                cursor = input;
            }
            LogicalPlan::Expand { .. } => return false,
            _ => break,
        }
    }
    let end_alias = hops[hops.len() - 1].target_alias;
    let bound = chain_bound(&hops);
    let mut not_end = bound.clone();
    not_end.remove(end_alias);
    filters
        .iter()
        .all(|f| reads_none_of(f, &not_end) && !volatile_expression(f))
        && items.iter().all(|item| {
            reads_none_of(&item.expression, &bound) && !volatile_expression(&item.expression)
        })
}

/// Whether two hops' relationship types can name one relationship.
fn types_overlap(a: Option<&[String]>, b: Option<&[String]>) -> bool {
    match (a, b) {
        (Some(a), Some(b)) => a.iter().any(|t| b.contains(t)),
        _ => true,
    }
}

/// The aliases a chain binds (targets and relationship aliases).
pub(crate) fn chain_bound<'p>(hops: &[ChainHop<'p>]) -> BTreeSet<&'p str> {
    hops.iter()
        .flat_map(|hop| std::iter::once(hop.target_alias).chain(hop.rel_alias))
        .collect()
}

/// Whether `expr` reads none of `names` (and nothing this walk cannot see).
pub(crate) fn reads_none_of(expr: &Expression, names: &BTreeSet<&str>) -> bool {
    let read = crate::optimize::expression_aliases(expr);
    !read.contains(crate::optimize::OPAQUE_ALIAS)
        && read.iter().all(|alias| !names.contains(alias.as_str()))
}

/// Every path a chain walks from one start node, in the row path's order.
pub(crate) struct Walked {
    /// Nodes per path (the chain's hop count).
    width: usize,
    /// `ids[p * width + k]` is the node hop `k` of path `p` reaches.
    ids: Vec<NodeId>,
    /// Distinct last nodes, in first-reached order, with their path counts.
    ends: Vec<(NodeId, u64)>,
}

impl Walked {
    /// Number of paths.
    pub(crate) fn paths(&self) -> usize {
        self.ids.len().checked_div(self.width).unwrap_or(0)
    }

    /// The nodes of path `p`, hop by hop.
    pub(crate) fn path(&self, p: usize) -> &[NodeId] {
        &self.ids[p * self.width..(p + 1) * self.width]
    }

    /// Distinct last nodes with their path counts.
    pub(crate) fn ends(&self) -> &[(NodeId, u64)] {
        &self.ends
    }

    /// Bytes the walk holds (for the statement memo).
    pub(crate) fn bytes(&self) -> usize {
        self.ids
            .capacity()
            .saturating_mul(std::mem::size_of::<NodeId>())
            .saturating_add(
                self.ends
                    .capacity()
                    .saturating_mul(std::mem::size_of::<(NodeId, u64)>()),
            )
            .saturating_add(64)
    }
}

/// What a chain's walk depends on besides its start: each hop's types,
/// direction and target labels (the statement memo's key; aliases do not
/// change a walk).
fn chain_signature(hops: &[ChainHop<'_>]) -> String {
    let mut sig = String::new();
    for hop in hops {
        sig.push_str(&format!(
            "{:?}|{:?}|{:?};",
            hop.edge_type, hop.direction, hop.target_labels
        ));
    }
    sig
}

/// Walk `hops` from every node of `starts`: one [`Walked`] per start, in
/// `starts` order. `None` when the id route declines (a repeated
/// relationship may be on a path, the walk is too large, or the endpoint
/// proof declines).
///
/// With `prove_last` false the last hop's nodes are not proved (the caller
/// proves them when it binds them): its paths then end on every partner.
pub(crate) async fn walk(
    snapshot: &Snapshot<'_>,
    hops: &[ChainHop<'_>],
    starts: &[NodeId],
    prove_last: bool,
) -> Result<Option<Vec<Arc<Walked>>>, ExecError> {
    let mut key = chain_signature(hops);
    if !prove_last {
        key.push_str("unproved");
    }
    let mut out: Vec<Option<Arc<Walked>>> = Vec::with_capacity(starts.len());
    let mut todo: Vec<NodeId> = Vec::new();
    let mut todo_at: HashMap<NodeId, usize> = HashMap::new();
    for start in starts {
        let known = super::subquery_memo::chain_lookup(snapshot, &key, *start);
        if known.is_some() {
            REUSED.fetch_add(1, Ordering::Relaxed);
        } else if !todo_at.contains_key(start) {
            todo_at.insert(*start, todo.len());
            todo.push(*start);
        }
        out.push(known);
    }
    if !todo.is_empty() {
        let Some(fresh) = walk_fresh(snapshot, hops, &todo, prove_last, None).await? else {
            return Ok(None);
        };
        WALKED.fetch_add(todo.len() as u64, Ordering::Relaxed);
        let fresh: Vec<Arc<Walked>> = fresh.into_iter().map(Arc::new).collect();
        for (start, walked) in todo.iter().zip(&fresh) {
            super::subquery_memo::chain_store(snapshot, &key, *start, Arc::clone(walked));
        }
        for (slot, start) in out.iter_mut().zip(starts) {
            if slot.is_none() {
                *slot = Some(Arc::clone(&fresh[todo_at[start]]));
            }
        }
    }
    Ok(Some(out.into_iter().map(|w| w.expect("filled")).collect()))
}

/// With `end_in` (3.8, the late proof): only paths whose last node is in
/// it are kept, and no node is proved while walking; once the last hop is
/// read, the nodes of the kept paths are proved level by level and a path
/// through a node that fails is dropped. The same paths survive, in the
/// same order, as when every reached node is proved before the next hop
/// (a path is kept exactly when each of its nodes passes); only nodes off
/// every kept path go unproved. Reading the partners of a node that would
/// have failed its proof (a deleted node whose relationships remain) reads
/// relationships the proof then drops. `prove_last` must be true with it.
async fn walk_fresh(
    snapshot: &Snapshot<'_>,
    hops: &[ChainHop<'_>],
    starts: &[NodeId],
    prove_last: bool,
    end_in: Option<&crate::exec::id_hash::IdSet>,
) -> Result<Option<Vec<Walked>>, ExecError> {
    let late = end_in.is_some();
    // Hop pairs that could walk one relationship twice.
    let mut pairs: Vec<(usize, usize)> = Vec::new();
    for j in 0..hops.len() {
        for i in 0..j {
            if types_overlap(hops[i].edge_type, hops[j].edge_type) {
                pairs.push((i, j));
            }
        }
    }
    // Level k holds the paths after hop k: their last node and the path of
    // level k - 1 they extend (level 0 extends the start at that index).
    let mut levels: Vec<(Vec<NodeId>, Vec<u32>)> = Vec::with_capacity(hops.len());
    let mut total = 0usize;
    for (k, hop) in hops.iter().enumerate() {
        crate::exec::limits::check_deadline()?;
        let tails: &[NodeId] = if k == 0 { starts } else { &levels[k - 1].0 };
        let mut unique: Vec<NodeId> = Vec::new();
        let mut index: crate::exec::id_hash::IdMap<usize> =
            crate::exec::id_hash::id_map(tails.len());
        for tail in tails {
            index.entry(*tail).or_insert_with(|| {
                unique.push(*tail);
                unique.len() - 1
            });
        }
        let edge_types = resolve_edge_types(snapshot, hop.edge_type);
        let partners = read_level_neighbour_ids(
            snapshot,
            &edge_types,
            hop.direction,
            &unique,
            EdgeReadMode::Topology,
        )
        .await?;
        if partners.keys() != unique.len() {
            return Err(ExecError::Runtime(
                "id-only neighbour read returned a misaligned result".into(),
            ));
        }
        let mut reached: Vec<NodeId> = Vec::new();
        {
            let mut seen = crate::exec::id_hash::id_set(partners.ids.len());
            for id in &partners.ids {
                if seen.insert(*id) {
                    reached.push(*id);
                }
            }
        }
        let members = if !late && (prove_last || k + 1 < hops.len()) {
            match prove_members(snapshot, hop.target_labels, &reached).await? {
                Some(members) => Some(members),
                None => return Ok(declined()),
            }
        } else {
            None
        };
        let mut nodes: Vec<NodeId> = Vec::new();
        let mut parents: Vec<u32> = Vec::new();
        let mut probe = crate::exec::limits::DeadlineProbe::new();
        for (p, tail) in tails.iter().enumerate() {
            probe.tick()?;
            for partner in partners.of(index[tail]) {
                if members
                    .as_ref()
                    .is_some_and(|m| !m.get(partner).copied().unwrap_or(false))
                {
                    continue;
                }
                if k + 1 == hops.len() && end_in.is_some_and(|ends| !ends.contains(partner)) {
                    continue;
                }
                let parent = u32::try_from(p).map_err(|_| {
                    ExecError::Runtime("id-only chain level exceeds u32 paths".into())
                })?;
                // A relationship joins one pair of nodes: hops over the
                // same pair may have walked one relationship twice.
                for &(i, j) in &pairs {
                    if j != k {
                        continue;
                    }
                    let (a, b) = pair_at(&levels, starts, i, k, parent);
                    let (c, d) = (*tail, *partner);
                    if (a == c && b == d) || (a == d && b == c) {
                        return Ok(declined());
                    }
                }
                nodes.push(*partner);
                parents.push(parent);
            }
        }
        total = total.saturating_add(nodes.len());
        if total > MAX_PATHS {
            return Ok(declined());
        }
        crate::exec::memory::check_transient(total.saturating_mul(12))?;
        levels.push((nodes, parents));
    }
    let last = levels.len() - 1;
    if late {
        // The late proof: the nodes on the kept paths, level by level.
        let mut used: Vec<Vec<bool>> = levels.iter().map(|(n, _)| vec![false; n.len()]).collect();
        used[last].iter_mut().for_each(|u| *u = true);
        for level in (1..=last).rev() {
            for at in 0..levels[level].0.len() {
                if used[level][at] {
                    let parent = levels[level].1[at] as usize;
                    used[level - 1][parent] = true;
                }
            }
        }
        let mut ok: Vec<Vec<bool>> = Vec::with_capacity(levels.len());
        for (level, (nodes, parents)) in levels.iter().enumerate() {
            crate::exec::limits::check_deadline()?;
            let mut ids: Vec<NodeId> = Vec::new();
            let mut seen = crate::exec::id_hash::id_set(0);
            for (at, id) in nodes.iter().enumerate() {
                if used[level][at] && seen.insert(*id) {
                    ids.push(*id);
                }
            }
            let Some(members) = prove_members(snapshot, hops[level].target_labels, &ids).await?
            else {
                return Ok(declined());
            };
            let row: Vec<bool> = nodes
                .iter()
                .enumerate()
                .map(|(at, id)| {
                    used[level][at]
                        && members.get(id).copied().unwrap_or(false)
                        && (level == 0 || ok[level - 1][parents[at] as usize])
                })
                .collect();
            ok.push(row);
        }
        let (nodes, parents) = &mut levels[last];
        let keep = &ok[last];
        let mut at = 0usize;
        nodes.retain(|_| {
            at += 1;
            keep[at - 1]
        });
        let mut at = 0usize;
        parents.retain(|_| {
            at += 1;
            keep[at - 1]
        });
    }
    // Paths per start, in order: the last level's paths are grouped by their
    // start already (each level extends the previous one in order).
    let width = hops.len();
    let mut root_of_last: Vec<u32> = levels[last].1.clone();
    for level in (0..last).rev() {
        for slot in root_of_last.iter_mut() {
            *slot = levels[level].1[*slot as usize];
        }
    }
    let mut out: Vec<Walked> = starts
        .iter()
        .map(|_| Walked {
            width,
            ids: Vec::new(),
            ends: Vec::new(),
        })
        .collect();
    let mut chain = vec![0u32; width];
    for (p, root) in root_of_last.iter().enumerate() {
        let mut at = p as u32;
        for level in (0..=last).rev() {
            chain[level] = at;
            at = levels[level].1[at as usize];
        }
        let walked = &mut out[*root as usize];
        for (level, at) in chain.iter().enumerate() {
            walked.ids.push(levels[level].0[*at as usize]);
        }
    }
    for walked in &mut out {
        let mut position: crate::exec::id_hash::IdMap<usize> = crate::exec::id_hash::id_map(0);
        for p in 0..walked.paths() {
            let end = walked.ids[p * width + width - 1];
            match position.get(&end) {
                Some(&at) => walked.ends[at].1 += 1,
                None => {
                    position.insert(end, walked.ends.len());
                    walked.ends.push((end, 1));
                }
            }
        }
        walked.ids.shrink_to_fit();
        walked.ends.shrink_to_fit();
    }
    Ok(Some(out))
}

/// [`walk`] with every node proved, keeping only the paths whose last node
/// is in `end_in` (3.8, the late proof of [`walk_fresh`]). Not memoised:
/// the filter belongs to one window of rows.
async fn walk_filtered(
    snapshot: &Snapshot<'_>,
    hops: &[ChainHop<'_>],
    starts: &[NodeId],
    end_in: &crate::exec::id_hash::IdSet,
) -> Result<Option<Vec<Arc<Walked>>>, ExecError> {
    let mut unique: Vec<NodeId> = Vec::new();
    let mut slot: crate::exec::id_hash::IdMap<usize> = crate::exec::id_hash::id_map(starts.len());
    for start in starts {
        slot.entry(*start).or_insert_with(|| {
            unique.push(*start);
            unique.len() - 1
        });
    }
    if unique.is_empty() {
        return Ok(Some(Vec::new()));
    }
    let Some(fresh) = walk_fresh(snapshot, hops, &unique, true, Some(end_in)).await? else {
        return Ok(None);
    };
    WALKED.fetch_add(unique.len() as u64, Ordering::Relaxed);
    LATE_PROOF.fetch_add(1, Ordering::Relaxed);
    let fresh: Vec<Arc<Walked>> = fresh.into_iter().map(Arc::new).collect();
    Ok(Some(
        starts
            .iter()
            .map(|start| Arc::clone(&fresh[slot[start]]))
            .collect(),
    ))
}

/// The late proof's filter for one window of OPTIONAL rows (3.8): the nodes
/// any row's list names, for an `IN` test on the chain's last node. A path
/// whose last node is in none of them fails that test on every row. `None`
/// when no test reads the last node, the switch is off, or a list cannot be
/// read (lists are plain variables or parameters, so reading them for
/// every row raises nothing the per-path test would not).
fn late_proof_filter(
    tests: &[InTest<'_>],
    hops: usize,
    rows: &[Row],
    params: &Params,
) -> Option<crate::exec::id_hash::IdSet> {
    if !late_proof_enabled() {
        return None;
    }
    let test = tests.iter().find(|test| test.hop + 1 == hops)?;
    let mut ends = crate::exec::id_hash::id_set(0);
    for row in rows {
        let value = evaluate(test.list, row, params).ok()?;
        ends.extend(node_ids_in(&value));
    }
    Some(ends)
}

/// Whether each of `ids` exists and carries `labels` (existence alone for
/// none), as the Expand's id-only route proves it; answers the statement
/// already has are reused. `None` when the proof declines.
async fn prove_members(
    snapshot: &Snapshot<'_>,
    labels: &[String],
    ids: &[NodeId],
) -> Result<Option<crate::exec::id_hash::IdMap<bool>>, ExecError> {
    let question = format!("member {labels:?}");
    let known = super::subquery_memo::members_lookup(snapshot, &question, ids);
    let mut out = crate::exec::id_hash::id_map(ids.len());
    let mut unknown: Vec<NodeId> = Vec::new();
    match &known {
        Some(known) => {
            for (id, answer) in ids.iter().zip(known) {
                match answer {
                    Some(member) => {
                        out.insert(*id, *member);
                    }
                    None => unknown.push(*id),
                }
            }
        }
        None => unknown.extend_from_slice(ids),
    }
    if unknown.is_empty() {
        return Ok(Some(out));
    }
    let ExpandTargets::Membership(members) =
        prepare_expand_targets(snapshot, labels, &unknown, true, true, false, None).await?
    else {
        return Ok(None);
    };
    let mut fresh = Vec::with_capacity(unknown.len());
    for id in unknown {
        let member = members.get(&id).copied().unwrap_or(false);
        out.insert(id, member);
        fresh.push((id, member));
    }
    if known.is_some() {
        super::subquery_memo::members_store(snapshot, &question, &fresh);
    }
    Ok(Some(out))
}

/// The two nodes hop `i` joins on the path that `parent` (a path of level
/// `k - 1`, or a start when `k == 0`) continues.
fn pair_at(
    levels: &[(Vec<NodeId>, Vec<u32>)],
    starts: &[NodeId],
    i: usize,
    k: usize,
    parent: u32,
) -> (NodeId, NodeId) {
    // Walk up from level k - 1 to level i, then read the node before it.
    let mut at = parent;
    let mut level = k - 1;
    while level > i {
        at = levels[level].1[at as usize];
        level -= 1;
    }
    let to = levels[i].0[at as usize];
    let before = levels[i].1[at as usize];
    let from = if i == 0 {
        starts[before as usize]
    } else {
        levels[i - 1].0[before as usize]
    };
    (from, to)
}

/// The id-only stub an Expand binds for an endpoint it does not hydrate.
pub(crate) fn stub_node(id: NodeId, labels: &[String]) -> RuntimeValue {
    let labels: namidb_storage::LabelSet = labels.iter().cloned().collect();
    RuntimeValue::Node(Arc::new(NodeValue::new(
        id,
        labels,
        crate::exec::value::NodeProps::new(),
    )))
}

/// The node id a binding holds: `Ok(None)` for null (no paths), `Err(())`
/// for anything else (the row path decides what that means).
fn bound_id(value: Option<&RuntimeValue>) -> Result<Option<NodeId>, ()> {
    match value {
        Some(RuntimeValue::Node(node)) => Ok(Some(node.id)),
        Some(RuntimeValue::Null) => Ok(None),
        _ => Err(()),
    }
}

// ─── [NOT] EXISTS over a chain that ends on a bound node ────────────────

/// A correlated `[NOT] EXISTS` subplan the id route answers: single hops
/// (no Filter) over one `Argument`, the top hop joining the chain to a
/// bound node (Expand-Into), the others reaching new nodes.
pub(crate) struct IntoChain<'p> {
    hops: Vec<ChainHop<'p>>,
    into: ChainHop<'p>,
}

/// The [`IntoChain`] `subplan` is, if it is one.
pub(crate) fn into_chain(subplan: &LogicalPlan) -> Option<IntoChain<'_>> {
    if !enabled() {
        return None;
    }
    let (into, back_reference, mut below) = hop_of(subplan)?;
    if !back_reference || !into.target_labels.is_empty() || into.rel_alias.is_some() {
        return None;
    }
    let mut hops = Vec::new();
    let bindings = loop {
        match below {
            LogicalPlan::Argument { bindings } => break bindings,
            other => {
                let (hop, back_reference, input) = hop_of(other)?;
                if back_reference {
                    return None;
                }
                hops.push(hop);
                below = input;
            }
        }
    };
    hops.reverse();
    if hops.is_empty() || !chain_ok(&hops) {
        return None;
    }
    if into.source != hops[hops.len() - 1].target_alias {
        return None;
    }
    // The chain must not repeat a relationship through the Into hop either:
    // keep its types apart from every other hop's.
    if hops
        .iter()
        .any(|hop| types_overlap(hop.edge_type, into.edge_type))
        || !into.unique_rels.is_empty()
    {
        return None;
    }
    let names: BTreeSet<&str> = bindings.iter().map(String::as_str).collect();
    if !names.contains(hops[0].source) || !names.contains(into.target_alias) {
        return None;
    }
    if hops.iter().any(|hop| {
        names.contains(hop.target_alias) || hop.rel_alias.is_some_and(|r| names.contains(r))
    }) {
        return None;
    }
    Some(IntoChain { hops, into })
}

fn reversed(direction: RelationshipDirection) -> RelationshipDirection {
    match direction {
        RelationshipDirection::Right => RelationshipDirection::Left,
        RelationshipDirection::Left => RelationshipDirection::Right,
        RelationshipDirection::Both => RelationshipDirection::Both,
    }
}

impl IntoChain<'_> {
    /// Whether the subplan has a row for each of `rows` (the imported
    /// bindings of one outer row each). `None` when the id route declines.
    pub(crate) async fn exists(
        &self,
        snapshot: &Snapshot<'_>,
        rows: &[&Row],
    ) -> Result<Option<Vec<bool>>, ExecError> {
        let mut starts = Vec::with_capacity(rows.len());
        let mut ends = Vec::with_capacity(rows.len());
        for row in rows {
            match (
                bound_id(row.get(self.hops[0].source)),
                bound_id(row.get(self.into.target_alias)),
            ) {
                (Ok(Some(start)), Ok(Some(end))) => {
                    starts.push(start);
                    ends.push(end);
                }
                _ => return Ok(declined()),
            }
        }
        // The bound ends' partners over the Into hop, seen from the end (a
        // walk of the reversed hop, so the statement memo keeps them too).
        let back = ChainHop {
            source: self.into.target_alias,
            edge_type: self.into.edge_type,
            direction: reversed(self.into.direction),
            rel_alias: None,
            target_alias: self.into.source,
            target_labels: &[],
            unique_rels: &crate::plan::unique_rels::NO_UNIQUE_RELS,
        };
        let mut unique: Vec<NodeId> = Vec::new();
        let mut slot: crate::exec::id_hash::IdMap<usize> = crate::exec::id_hash::id_map(0);
        for end in &ends {
            slot.entry(*end).or_insert_with(|| {
                unique.push(*end);
                unique.len() - 1
            });
        }
        let Some(partners) = walk(snapshot, &[back], &unique, false).await? else {
            return Ok(None);
        };
        let sets: Vec<crate::exec::id_hash::IdSet> = partners
            .iter()
            .map(|walked| walked.ends().iter().map(|(id, _)| *id).collect())
            .collect();
        // 3.8: a reached node outside every partner set matches no row, so
        // the chain is walked with the late proof (only the paths ending in
        // a set, only their nodes proved; see `walk_fresh`).
        let walks = if late_proof_enabled() {
            let mut union = crate::exec::id_hash::id_set(0);
            for set in &sets {
                union.extend(set.iter().copied());
            }
            walk_filtered(snapshot, &self.hops, &starts, &union).await?
        } else {
            walk(snapshot, &self.hops, &starts, true).await?
        };
        let Some(walks) = walks else {
            return Ok(None);
        };
        let mut out = Vec::with_capacity(rows.len());
        let mut probe = crate::exec::limits::DeadlineProbe::new();
        for (walked, end) in walks.iter().zip(&ends) {
            probe.tick()?;
            let set = &sets[slot[end]];
            out.push(walked.ends().iter().any(|(id, _)| set.contains(id)));
        }
        SEMI_ROWS.fetch_add(rows.len() as u64, Ordering::Relaxed);
        Ok(Some(out))
    }
}

// ─── OPTIONAL MATCH over a chain, read above by identity ────────────────

/// One `x IN <list>` test of the chain's node `x` (hop index) against a
/// list the outer row gives.
struct InTest<'p> {
    hop: usize,
    list: &'p Expression,
}

/// The `IN` tests of a conjunction, or `None` when it holds anything else.
fn in_tests<'p>(
    predicate: &'p Expression,
    hops: &[ChainHop<'_>],
    bound: &BTreeSet<&str>,
    out: &mut Vec<InTest<'p>>,
) -> bool {
    match &predicate.kind {
        ExpressionKind::Binary {
            op: crate::parser::BinaryOp::And,
            left,
            right,
        } => in_tests(left, hops, bound, out) && in_tests(right, hops, bound, out),
        ExpressionKind::In { item, list } => {
            let ExpressionKind::Variable(var) = &item.kind else {
                return false;
            };
            let Some(hop) = hops
                .iter()
                .position(|hop| hop.target_alias == var.name.as_str())
            else {
                return false;
            };
            // A variable or a parameter: reading it cannot fail, so the
            // order the tests are read in cannot change an error.
            let plain = matches!(
                list.kind,
                ExpressionKind::Variable(_) | ExpressionKind::Parameter(_)
            );
            if !plain || !reads_none_of(list, bound) {
                return false;
            }
            out.push(InTest { hop, list });
            true
        }
        _ => false,
    }
}

/// Input rows walked per window when a cap (a LIMIT above) may stop the
/// Apply early (3.8): no start past the window that reaches the cap is read.
const CAPPED_WINDOW_ROWS: usize = 1024;

/// What [`optional_apply`] made of its rows.
pub(crate) enum OptionalOutcome {
    /// The per-row path's output.
    Answered(Vec<Row>),
    /// The id route declined; every row is handed back, in order.
    Declined(Vec<Row>),
    /// Under a cap, a later window declined: `out` answers the rows before
    /// `rest`, which the caller answers another way (3.8).
    Partial { out: Vec<Row>, rest: Vec<Row> },
}

/// `OPTIONAL MATCH` (an optional `Apply`) over an id-only chain: the output
/// of the per-row path, or the rows back when the id route declines. `cap`
/// stops before the next input row once that many rows are out, as the
/// per-row loop does.
#[allow(clippy::too_many_arguments)]
pub(crate) async fn optional_apply(
    rows: Vec<Row>,
    subplan: &LogicalPlan,
    pad: &[String],
    snapshot: &Snapshot<'_>,
    params: &Params,
    routing: &PlanRouting,
    keep: Option<&BTreeSet<String>>,
    cap: Option<usize>,
) -> Result<OptionalOutcome, ExecError> {
    use OptionalOutcome::{Answered, Declined, Partial};
    if !enabled() || rows.len() < 2 {
        return Ok(Declined(rows));
    }
    let Some(keep) = keep else {
        return Ok(Declined(rows));
    };
    // Filters over single hops over one Argument.
    let mut filters: Vec<&Expression> = Vec::new();
    let mut node = subplan;
    while let LogicalPlan::Filter { input, predicate } = node {
        filters.push(predicate);
        node = input;
    }
    let mut hops: Vec<ChainHop<'_>> = Vec::new();
    let bindings = loop {
        match node {
            LogicalPlan::Argument { bindings } => break bindings,
            other => {
                let Some((hop, back_reference, input)) = hop_of(other) else {
                    return Ok(Declined(rows));
                };
                if back_reference {
                    return Ok(Declined(rows));
                }
                hops.push(hop);
                node = input;
            }
        }
    };
    hops.reverse();
    if !chain_ok(&hops) || !bindings.iter().any(|b| b == hops[0].source) {
        return Ok(Declined(rows));
    }
    let bound = chain_bound(&hops);
    if bindings.iter().any(|b| bound.contains(b.as_str())) {
        return Ok(Declined(rows));
    }
    // What the rows above read of the chain: stubs only, no relationships.
    let mut stubs: Vec<(usize, &str)> = Vec::new();
    for (k, hop) in hops.iter().enumerate() {
        if hop.rel_alias.is_some_and(|rel| keep.contains(rel)) {
            return Ok(Declined(rows));
        }
        if keep.contains(hop.target_alias) {
            if !super::walker::should_skip_target_materialize(
                routing,
                hop.target_alias,
                None,
                None,
                false,
            ) {
                return Ok(Declined(rows));
            }
            stubs.push((k, hop.target_alias));
        }
    }
    let mut tests: Vec<InTest<'_>> = Vec::new();
    if !filters
        .iter()
        .all(|filter| in_tests(filter, &hops, &bound, &mut tests))
    {
        return Ok(Declined(rows));
    }
    // Without a cap every start is walked at once; under one, a window of
    // rows at a time, so the walk stops with the rows (3.8).
    let window = if cap.is_some() {
        CAPPED_WINDOW_ROWS
    } else {
        usize::MAX
    };
    let capped = |out: &Vec<Row>| cap.is_some_and(|cap| out.len() >= cap);
    let mut pending = rows;
    let mut answered_any = false;
    let mut out: Vec<Row> = Vec::with_capacity(pending.len().min(window));
    let mut meter = crate::exec::memory::GrowthMeter::new();
    let mut probe = crate::exec::limits::DeadlineProbe::new();
    let hand_back = |answered_any: bool, out: Vec<Row>, rest: Vec<Row>| {
        if answered_any {
            Partial { out, rest }
        } else {
            Declined(rest)
        }
    };
    while !pending.is_empty() {
        if capped(&out) {
            return Ok(Answered(out));
        }
        let take = pending.len().min(window);
        let mut starts: Vec<Option<NodeId>> = Vec::with_capacity(take);
        for row in &pending[..take] {
            match bound_id(row.get(hops[0].source)) {
                Ok(start) => starts.push(start),
                Err(()) => return Ok(hand_back(answered_any, out, pending)),
            }
        }
        let present: Vec<NodeId> = starts.iter().flatten().copied().collect();
        // 3.8 (LDBC ic5): with a list test on the last node, only paths
        // ending on a listed node can be kept: walk with that filter and
        // prove only those paths' nodes.
        let end_in = late_proof_filter(&tests, hops.len(), &pending[..take], params);
        let walks = match &end_in {
            Some(filter) => walk_filtered(snapshot, &hops, &present, filter).await?,
            None => walk(snapshot, &hops, &present, true).await?,
        };
        let Some(walks) = walks else {
            return Ok(hand_back(answered_any, out, pending));
        };
        answered_any = true;
        let rest = pending.split_off(take);
        let window_rows = std::mem::replace(&mut pending, rest);
        let mut walks = walks.into_iter();
        for (row, start) in window_rows.into_iter().zip(starts) {
            if capped(&out) {
                return Ok(Answered(out));
            }
            OPTIONAL_ROWS.fetch_add(1, Ordering::Relaxed);
            probe.tick()?;
            meter.observe(&out)?;
            let walked = match start {
                Some(_) => walks.next().expect("one walk per present start"),
                None => Arc::new(Walked {
                    width: hops.len(),
                    ids: Vec::new(),
                    ends: Vec::new(),
                }),
            };
            // Each list is read once per outer row, and only when a path
            // reaches its test (as the per-path Filter would).
            let mut sets: Vec<Option<crate::exec::id_hash::IdSet>> =
                (0..tests.len()).map(|_| None).collect();
            let mut base: Option<Row> = None;
            let mut matched = false;
            for p in 0..walked.paths() {
                probe.tick()?;
                let path = walked.path(p);
                let mut holds = true;
                for (t, test) in tests.iter().enumerate() {
                    if sets[t].is_none() {
                        let list = evaluate(test.list, &row, params)?;
                        sets[t] = Some(node_ids_in(&list));
                    }
                    if !sets[t]
                        .as_ref()
                        .is_some_and(|s| s.contains(&path[test.hop]))
                    {
                        holds = false;
                        break;
                    }
                }
                if !holds {
                    continue;
                }
                matched = true;
                let base = base.get_or_insert_with(|| {
                    let mut kept = row.clone();
                    super::walker::carry_retain(&mut kept, Some(keep));
                    kept
                });
                let mut merged = base.clone();
                for (k, alias) in &stubs {
                    merged.set(*alias, stub_node(path[*k], hops[*k].target_labels));
                }
                out.push(merged);
            }
            if !matched {
                let mut padded = row;
                super::walker::carry_retain(&mut padded, Some(keep));
                for name in pad {
                    padded.set(name.clone(), RuntimeValue::Null);
                }
                out.push(padded);
            }
        }
    }
    meter.observe(&out)?;
    Ok(Answered(out))
}

/// The ids of the nodes a list holds; empty for anything that is not a
/// list. `n IN list` is true exactly when `n`'s id is among them (a node
/// equals only a node with its id, and nothing else).
fn node_ids_in(list: &RuntimeValue) -> crate::exec::id_hash::IdSet {
    match list {
        RuntimeValue::List(items) => items
            .iter()
            .filter_map(|item| match item {
                RuntimeValue::Node(node) => Some(node.id),
                _ => None,
            })
            .collect(),
        _ => crate::exec::id_hash::id_set(0),
    }
}

// ─── streamed chains whose rows leave as constants ──────────────────────

/// How the chain's last node is bound for the Filters that read it.
pub(crate) enum EndBinding<'r> {
    /// Not read: the Filters do not name it.
    Unread,
    /// The id-only stub.
    Stub,
    /// A node value with these properties (`None`: all of them).
    Projected(Option<&'r BTreeSet<String>>),
}

/// The streamed-tail route: for each of `rows`, the number of chain paths
/// from its start whose `filters` hold with the chain's last node bound
/// (`end`), handed to `emit` with the row's index (rows with no such path
/// are not handed on). `false` when the id route declines; nothing was
/// emitted then.
#[allow(clippy::too_many_arguments)]
pub(crate) async fn count_paths(
    snapshot: &Snapshot<'_>,
    hops: &[ChainHop<'_>],
    rows: &[Row],
    filters: &[&Expression],
    end: EndBinding<'_>,
    params: &Params,
    mut emit: impl FnMut(&Row, usize, u64) -> Result<(), ExecError>,
) -> Result<bool, ExecError> {
    let mut starts: Vec<Option<NodeId>> = Vec::with_capacity(rows.len());
    for row in rows {
        match bound_id(row.get(hops[0].source)) {
            Ok(start) => starts.push(start),
            Err(()) => {
                DECLINED.fetch_add(1, Ordering::Relaxed);
                return Ok(false);
            }
        }
    }
    let present: Vec<NodeId> = starts.iter().flatten().copied().collect();
    // A bound end is proved when it is bound (`end_values`).
    let prove_last = !matches!(end, EndBinding::Projected(_));
    let Some(walks) = walk(snapshot, hops, &present, prove_last).await? else {
        return Ok(false);
    };
    let last = hops[hops.len() - 1];
    // The end nodes' values, once each.
    let values: Option<crate::exec::id_hash::IdMap<RuntimeValue>> = match end {
        EndBinding::Unread => None,
        EndBinding::Stub => {
            let mut values = crate::exec::id_hash::id_map(0);
            for walked in &walks {
                for (id, _) in walked.ends() {
                    values
                        .entry(*id)
                        .or_insert_with(|| stub_node(*id, last.target_labels));
                }
            }
            Some(values)
        }
        EndBinding::Projected(keep) => {
            let mut ids: Vec<NodeId> = Vec::new();
            let mut seen = crate::exec::id_hash::id_set(0);
            for walked in &walks {
                for (id, _) in walked.ends() {
                    if seen.insert(*id) {
                        ids.push(*id);
                    }
                }
            }
            let question = format!("value {:?} {:?}", last.target_labels, keep);
            let known = super::subquery_memo::values_lookup(snapshot, &question, &ids);
            let mut values = crate::exec::id_hash::id_map(ids.len());
            let mut unknown: Vec<NodeId> = Vec::new();
            match &known {
                Some(known) => {
                    for (id, answer) in ids.iter().zip(known) {
                        match answer {
                            Some(Some(value)) => {
                                values.insert(*id, value.clone());
                            }
                            Some(None) => {}
                            None => unknown.push(*id),
                        }
                    }
                }
                None => unknown = ids,
            }
            if !unknown.is_empty() {
                let Some(fresh) = end_values(snapshot, last.target_labels, &unknown, keep).await?
                else {
                    return Ok(declined().unwrap_or(false));
                };
                let mut kept = Vec::with_capacity(unknown.len());
                for id in unknown {
                    let value = fresh.get(&id).cloned();
                    if let Some(value) = &value {
                        values.insert(id, value.clone());
                    }
                    kept.push((id, value));
                }
                if known.is_some() {
                    super::subquery_memo::values_store(snapshot, &question, kept);
                }
            }
            Some(values)
        }
    };
    TAIL_ROWS.fetch_add(rows.len() as u64, Ordering::Relaxed);
    let mut walks = walks.into_iter();
    let mut probe = crate::exec::limits::DeadlineProbe::new();
    for (index, (row, start)) in rows.iter().zip(starts).enumerate() {
        probe.tick()?;
        if start.is_none() {
            continue;
        }
        let walked = walks.next().expect("one walk per present start");
        if walked.ends().is_empty() {
            continue;
        }
        let mut total: u64 = 0;
        if filters.is_empty() {
            total = walked.ends().iter().map(|(_, n)| *n).sum();
        } else {
            let mut scratch = row.clone();
            for (id, n) in walked.ends() {
                probe.tick()?;
                if let Some(values) = &values {
                    let Some(value) = values.get(id) else {
                        continue;
                    };
                    scratch.set(last.target_alias, value.clone());
                }
                let mut holds = true;
                for filter in filters {
                    if evaluate(filter, &scratch, params)?.as_bool() != Some(true) {
                        holds = false;
                        break;
                    }
                }
                if holds {
                    total = total.saturating_add(*n);
                }
            }
        }
        if total > 0 {
            emit(row, index, total)?;
        }
    }
    Ok(true)
}

/// The values a single hop binds for those of `ids` that exist and carry
/// `labels`, with the `keep` projection (the others are left out). `None`
/// when a node is neither resolved nor proved absent by the batch (the row
/// path's point read then decides).
async fn end_values(
    snapshot: &Snapshot<'_>,
    labels: &[String],
    ids: &[NodeId],
    keep: Option<&BTreeSet<String>>,
) -> Result<Option<crate::exec::id_hash::IdMap<RuntimeValue>>, ExecError> {
    let mut out = crate::exec::id_hash::id_map(ids.len());
    match prepare_expand_targets(snapshot, labels, ids, false, true, false, keep).await? {
        ExpandTargets::Bound(values, rejected) => {
            for id in ids {
                match values.get(id) {
                    Some(value @ RuntimeValue::Node(node)) => {
                        if labels.iter().all(|l| node.labels.contains(l)) {
                            out.insert(*id, value.clone());
                        }
                    }
                    None if rejected.contains(id) => {}
                    _ => return Ok(None),
                }
            }
        }
        ExpandTargets::Views(views, rejected) => {
            for id in ids {
                match views.get(id) {
                    Some(view) => {
                        if labels.iter().all(|l| view.labels.contains(l)) {
                            out.insert(*id, projected_node(view.clone(), keep));
                        }
                    }
                    None if rejected.contains(id) => {}
                    None => return Ok(None),
                }
            }
        }
        _ => return Ok(None),
    }
    Ok(Some(out))
}
