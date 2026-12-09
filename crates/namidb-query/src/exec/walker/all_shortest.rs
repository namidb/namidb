//! `allShortestPaths` for one `(source, target)` pair by a meet-in-the-middle
//! search over nodes, then an enumeration of the shortest-path graph.
//!
//! The grouped search ([`super::execute_expand_shortest_grouped`]) walks an
//! `All`-mode pattern one path state per partial path: every level clones
//! each path's node and relationship lists and reads the adjacency of every
//! state's tail, duplicates included, until the level that reaches the
//! target. For one pair this module instead:
//!
//! 1. expands whole levels from both ends (the side whose next level reads
//!    fewer adjacency entries first, the reverse side with the pattern
//!    direction flipped), keeping one distance per node and side, and stops
//!    after the first level that reaches a node the other side holds. With
//!    whole levels that level fixes the shortest length `L = df + db`
//!    exactly: before it no node was held by both sides, so `L > df + db`,
//!    and a node it reaches is at most `db` from the other end;
//! 2. keeps, on the source side, the nodes whose relationships lead to the
//!    meeting level, and on the target side reads the pattern-direction
//!    adjacency of the nodes on the way down (each step lowers the distance
//!    to the target by one);
//! 3. enumerates the paths depth first, taking each node's relationships in
//!    the order the level read returns them (type order, then stored order).
//!    That is the order in which the path-state search emits them (its
//!    frontier is ordered by the same positions, level by level), so the
//!    rows and their order are unchanged.
//!
//! A shortest path never repeats a node, so relationship uniqueness holds by
//! construction. Nodes in `dead` are never stepped on; the caller proves the
//! interior of the returned paths and repeats the search without the nodes
//! it finds dead, as for the path-state search.
//!
//! `NAMIDB_ALL_SHORTEST_BIDIRECTIONAL=0` keeps the path-state search.

use std::cell::Cell;
use std::collections::HashSet;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;

use namidb_core::id::NodeId;
use namidb_storage::{EdgeView, Snapshot};

use super::{flip_direction, partner_id, read_level_neighbours, EdgeReadMode, ExecError};
use crate::exec::id_hash::{id_map, id_set, IdMap, IdSet};
use crate::exec::value::{RelValue, RuntimeValue};
use crate::parser::RelationshipDirection;

thread_local! {
    static TEST_SWITCH: Cell<Option<bool>> = const { Cell::new(None) };
}

/// Override the switch on the CURRENT thread (`None` restores the process
/// setting). For differential tests.
pub fn set_switch_for_tests(on: Option<bool>) {
    TEST_SWITCH.with(|cell| cell.set(on));
}

/// Whether one-pair `allShortestPaths` takes this search
/// (`NAMIDB_ALL_SHORTEST_BIDIRECTIONAL`, on by default).
pub(crate) fn enabled() -> bool {
    static PROCESS: OnceLock<bool> = OnceLock::new();
    TEST_SWITCH.with(Cell::get).unwrap_or_else(|| {
        *PROCESS.get_or_init(|| {
            std::env::var("NAMIDB_ALL_SHORTEST_BIDIRECTIONAL")
                .map(|raw| {
                    !matches!(
                        raw.trim().to_ascii_lowercase().as_str(),
                        "0" | "false" | "off" | "no"
                    )
                })
                .unwrap_or(true)
        })
    })
}

static SEARCHES: AtomicU64 = AtomicU64::new(0);

/// Searches this process ran by this route (for tests).
pub fn searches() -> u64 {
    SEARCHES.load(Ordering::Relaxed)
}

/// Approximate bytes per reached node (distance entry, frontier slot) and per
/// kept relationship (its view and the shortest-path graph entry).
const NODE_BYTES: usize = 64;
const EDGE_BYTES: usize = 160;

struct Side {
    depth: u32,
    frontier: Vec<NodeId>,
    dist: IdMap<u32>,
    /// The nodes of each level, in the order they were reached.
    levels: Vec<Vec<NodeId>>,
    /// Adjacency read per expanded node (kept on the source side only).
    lists: IdMap<Vec<EdgeView>>,
    kept_edges: usize,
    edges_per_node: f64,
}

impl Side {
    fn new(start: NodeId) -> Self {
        let mut dist = id_map(1);
        dist.insert(start, 0);
        Side {
            depth: 0,
            frontier: vec![start],
            dist,
            levels: vec![vec![start]],
            lists: id_map(0),
            kept_edges: 0,
            edges_per_node: 1.0,
        }
    }

    fn next_cost(&self) -> f64 {
        self.frontier.len() as f64 * self.edges_per_node.max(1.0)
    }
}

/// Expand one whole level of `side`; `true` when it reached a node `other`
/// holds.
#[allow(clippy::too_many_arguments)]
async fn expand_level(
    side: &mut Side,
    other: &Side,
    keep_lists: bool,
    snapshot: &Snapshot<'_>,
    edge_types: &[String],
    dir: RelationshipDirection,
    edge_read_mode: EdgeReadMode,
    dead: &HashSet<NodeId>,
) -> Result<bool, ExecError> {
    let new_depth = side.depth + 1;
    let frontier = std::mem::take(&mut side.frontier);
    let lists = read_level_neighbours(snapshot, edge_types, dir, &frontier, edge_read_mode).await?;
    let mut next = Vec::new();
    let mut edges_read = 0usize;
    let mut met = false;
    for (node, neighbours) in frontier.iter().copied().zip(lists) {
        edges_read += neighbours.len();
        for edge in &neighbours {
            let partner = partner_id(edge, dir, node);
            if side.dist.contains_key(&partner) || dead.contains(&partner) {
                continue;
            }
            side.dist.insert(partner, new_depth);
            met |= other.dist.contains_key(&partner);
            next.push(partner);
        }
        if keep_lists {
            side.kept_edges += neighbours.len();
            side.lists.insert(node, neighbours);
        }
    }
    side.edges_per_node = edges_read as f64 / frontier.len().max(1) as f64;
    side.levels.push(next.clone());
    side.frontier = next;
    side.depth = new_depth;
    Ok(met)
}

/// Every shortest path from `src` to `dst` (`src != dst`) of at most `max`
/// hops, never through a node of `dead`: per path the nodes after `src` and,
/// when `keep_rel_values`, its relationship values. Empty when `dst` is not
/// reachable within `max`. `emitted` is the caller's row count, for the
/// row cap.
#[allow(clippy::too_many_arguments)]
pub(super) async fn all_shortest_paths(
    snapshot: &Snapshot<'_>,
    edge_types: &[String],
    direction: RelationshipDirection,
    src: NodeId,
    dst: NodeId,
    max: u32,
    edge_read_mode: EdgeReadMode,
    dead: &HashSet<NodeId>,
    keep_rel_values: bool,
    emitted: usize,
) -> Result<Vec<(Vec<NodeId>, Vec<RuntimeValue>)>, ExecError> {
    SEARCHES.fetch_add(1, Ordering::Relaxed);
    let mut fwd = Side::new(src);
    let mut bwd = Side::new(dst);
    let flipped = flip_direction(direction);
    loop {
        crate::exec::limits::check_deadline()?;
        crate::exec::memory::check_transient(
            (fwd.dist.len() + bwd.dist.len())
                .saturating_mul(NODE_BYTES)
                .saturating_add(fwd.kept_edges.saturating_mul(EDGE_BYTES)),
        )?;
        let reach = fwd.depth.saturating_add(bwd.depth);
        if reach >= max || fwd.frontier.is_empty() || bwd.frontier.is_empty() {
            return Ok(Vec::new());
        }
        let met = if fwd.next_cost() <= bwd.next_cost() {
            expand_level(
                &mut fwd,
                &bwd,
                true,
                snapshot,
                edge_types,
                direction,
                edge_read_mode,
                dead,
            )
            .await?
        } else {
            expand_level(
                &mut bwd,
                &fwd,
                false,
                snapshot,
                edge_types,
                flipped,
                edge_read_mode,
                dead,
            )
            .await?
        };
        if met {
            break;
        }
    }
    let f = fwd.depth;
    let b = bwd.depth;
    let total = f + b;

    // The shortest-path graph: per node, its relationships onto the next
    // node of some shortest path, in read order.
    let mut dag: IdMap<Vec<(EdgeView, NodeId)>> = id_map(0);
    // Source side: a node at depth i < f leads on when one of its
    // relationships reaches a node of depth i + 1 that does; at depth f the
    // nodes that lead on are those the target side holds at depth b.
    let mut leads: IdSet = fwd.levels[f as usize]
        .iter()
        .copied()
        .filter(|node| bwd.dist.get(node) == Some(&b))
        .collect();
    for depth in (0..f).rev() {
        let mut level_leads = id_set(0);
        for node in &fwd.levels[depth as usize] {
            let Some(list) = fwd.lists.get(node) else {
                continue;
            };
            let next: Vec<(EdgeView, NodeId)> = list
                .iter()
                .filter_map(|edge| {
                    let partner = partner_id(edge, direction, *node);
                    (fwd.dist.get(&partner) == Some(&(depth + 1)) && leads.contains(&partner))
                        .then(|| (edge.clone(), partner))
                })
                .collect();
            if !next.is_empty() {
                level_leads.insert(*node);
                dag.insert(*node, next);
            }
        }
        leads = level_leads;
    }
    drop(fwd.lists);
    // Target side: from the meeting level down, each step onto a node one
    // closer to the target, read in the pattern direction.
    let mut layer: Vec<NodeId> = fwd.levels[f as usize]
        .iter()
        .copied()
        .filter(|node| bwd.dist.get(node) == Some(&b))
        .collect();
    for position in f..total {
        crate::exec::limits::check_deadline()?;
        let want = total - position - 1;
        let lists =
            read_level_neighbours(snapshot, edge_types, direction, &layer, edge_read_mode).await?;
        let mut next_layer = Vec::new();
        let mut seen = id_set(0);
        for (node, list) in layer.iter().copied().zip(lists) {
            let next: Vec<(EdgeView, NodeId)> = list
                .into_iter()
                .filter_map(|edge| {
                    let partner = partner_id(&edge, direction, node);
                    (bwd.dist.get(&partner) == Some(&want)).then_some((edge, partner))
                })
                .collect();
            for (_, partner) in &next {
                if seen.insert(*partner) {
                    next_layer.push(*partner);
                }
            }
            if !next.is_empty() {
                dag.insert(node, next);
            }
        }
        layer = next_layer;
    }

    // Depth-first enumeration in read order.
    let mut out: Vec<(Vec<NodeId>, Vec<RuntimeValue>)> = Vec::new();
    let mut stack: Vec<(NodeId, usize)> = vec![(src, 0)];
    let mut nodes: Vec<NodeId> = Vec::with_capacity(total as usize);
    let mut edges: Vec<&EdgeView> = Vec::with_capacity(total as usize);
    let mut out_bytes = 0usize;
    while let Some(&(node, index)) = stack.last() {
        if stack.len() - 1 == total as usize {
            debug_assert_eq!(node, dst);
            let rel_values = if keep_rel_values {
                edges
                    .iter()
                    .map(|edge| RuntimeValue::Rel(Box::new(RelValue::from((*edge).clone()))))
                    .collect()
            } else {
                Vec::new()
            };
            out_bytes = out_bytes
                .saturating_add(crate::exec::memory::estimate_values_bytes(&rel_values))
                .saturating_add(nodes.len() * std::mem::size_of::<NodeId>());
            out.push((nodes.clone(), rel_values));
            if out.len().is_multiple_of(1024) {
                crate::exec::limits::check_deadline()?;
                crate::exec::limits::check_row_cap(emitted + out.len())?;
                crate::exec::memory::check_transient(out_bytes)?;
            }
            stack.pop();
            nodes.pop();
            edges.pop();
            continue;
        }
        match dag.get(&node).and_then(|next| next.get(index)) {
            Some((edge, partner)) => {
                if let Some(top) = stack.last_mut() {
                    top.1 = index + 1;
                }
                nodes.push(*partner);
                edges.push(edge);
                stack.push((*partner, 0));
            }
            None => {
                stack.pop();
                if !stack.is_empty() {
                    nodes.pop();
                    edges.pop();
                }
            }
        }
    }
    crate::exec::limits::check_row_cap(emitted + out.len())?;
    Ok(out)
}
