//! 3.7: the single-pair bidirectional shortest-path search over partner ids.
//!
//! [`super::bidirectional_search`] expands, level by level, the side of a
//! `shortestPath` pair whose next level reads fewer adjacency entries. Its
//! levels used to be read as relationship values: one [`EdgeView`] per
//! adjacency entry, with its type name copied into it, built and dropped for
//! every relationship of every frontier node, although the search only
//! follows partners and records, per reached node, the node it came from.
//!
//! When the search walks the topology with compact parents (the default:
//! `NAMIDB_SHORTEST_TOPOLOGY` on), this module reads each level as partner
//! ids through [`Snapshot::batch_neighbour_ids`], which a resident adjacency
//! answers without building a value per relationship. Every reached node
//! records its depth, its predecessor, the pattern's type position and which
//! end the predecessor is; the relationships are rebuilt only for the path
//! returned, exactly as the compact parents of the value search rebuild
//! them.
//!
//! The partner lists are those the value search reads, in the same order and
//! with the same multiplicity (type order per node; for an undirected
//! pattern the outgoing half, then the incoming half without self-loops), so
//! the nodes are reached in the same order, the same side is expanded at
//! every round, the same meeting node is chosen and the same path is
//! returned among those of equal length. It is used only when no pattern
//! type holds parallel relationships (whose parallel ordinal the path must
//! keep) and batched adjacency reads are on; otherwise the value search
//! runs. The working-memory check and the deadline are the value search's.
//!
//! `NAMIDB_ID_BFS=0` keeps the value search.

use std::cell::Cell;
use std::collections::HashSet;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;

use namidb_core::id::NodeId;
use namidb_storage::{EdgeDirection, EdgeView, NeighbourIds, Snapshot};

use super::{flip_direction, ExecError, BIDIRECTIONAL_ENTRY_BYTES, EDGE_BATCH_KEYS};
use crate::exec::id_hash::{id_map, IdMap};
use crate::parser::RelationshipDirection;

thread_local! {
    static TEST_SWITCH: Cell<Option<bool>> = const { Cell::new(None) };
}

/// Override `NAMIDB_ID_BFS` on the CURRENT thread (`None` restores the
/// process setting). For differential tests.
pub fn set_switch_for_tests(on: Option<bool>) {
    TEST_SWITCH.with(|cell| cell.set(on));
}

/// Whether single-pair shortest-path searches read partner ids
/// (`NAMIDB_ID_BFS`, on by default).
pub(crate) fn enabled() -> bool {
    static PROCESS: OnceLock<bool> = OnceLock::new();
    TEST_SWITCH.with(Cell::get).unwrap_or_else(|| {
        *PROCESS.get_or_init(|| !namidb_storage::background::env_flag_off("NAMIDB_ID_BFS"))
    })
}

static SEARCHES: AtomicU64 = AtomicU64::new(0);

/// Searches that ran over partner ids (for tests).
pub fn searches() -> u64 {
    SEARCHES.load(Ordering::Relaxed)
}

/// Whether [`search`] answers a pair over `edge_types`: switched on, batched
/// adjacency reads on, and no type holding parallel relationships.
pub(super) fn applies(snapshot: &Snapshot<'_>, edge_types: &[String]) -> bool {
    enabled()
        && namidb_storage::edge_batch_enabled()
        && u32::try_from(edge_types.len()).is_ok()
        && !edge_types
            .iter()
            .any(|edge_type| snapshot.edge_type_has_parallel_rows(edge_type))
}

/// How a node was first reached on one side.
struct Reached {
    depth: u32,
    /// The node it was reached from (itself for a side's start).
    parent: NodeId,
    /// The first position of the relationship's type in the pattern's types.
    type_index: u32,
    /// Whether `parent` is the relationship's stored source.
    parent_is_src: bool,
}

struct Side {
    depth: u32,
    frontier: Vec<NodeId>,
    reached: IdMap<Reached>,
    /// Partner reads per expanded node on this side's last level: the
    /// estimate of what expanding the next level costs.
    edges_per_node: f64,
}

impl Side {
    fn new(start: NodeId) -> Self {
        let mut reached = id_map(1);
        reached.insert(
            start,
            Reached {
                depth: 0,
                parent: start,
                type_index: 0,
                parent_is_src: false,
            },
        );
        Side {
            depth: 0,
            frontier: vec![start],
            reached,
            edges_per_node: 1.0,
        }
    }

    fn next_cost(&self) -> f64 {
        self.frontier.len() as f64 * self.edges_per_node.max(1.0)
    }

    /// The relationship `node` was reached by, and the node before it, as
    /// the value search's compact parents rebuild it.
    fn step_to(
        &self,
        node: NodeId,
        start: NodeId,
        edge_types: &[String],
    ) -> Option<(NodeId, EdgeView)> {
        if node == start {
            return None;
        }
        let reached = self.reached.get(&node)?;
        let (src, dst) = if reached.parent_is_src {
            (reached.parent, node)
        } else {
            (node, reached.parent)
        };
        Some((
            reached.parent,
            EdgeView {
                edge_type: edge_types[reached.type_index as usize].clone(),
                src,
                dst,
                properties: Default::default(),
                lsn: 0,
                ordinal: 0,
            },
        ))
    }
}

/// `nodes`' partner ids along `edge_type` in stored direction `dir`, read in
/// batches of [`EDGE_BATCH_KEYS`] as the value search reads them.
async fn read_half(
    snapshot: &Snapshot<'_>,
    edge_type: &str,
    nodes: &[NodeId],
    dir: EdgeDirection,
) -> Result<NeighbourIds, ExecError> {
    if nodes.len() <= EDGE_BATCH_KEYS {
        crate::exec::limits::check_deadline()?;
        return Ok(snapshot.batch_neighbour_ids(edge_type, nodes, dir).await?);
    }
    let mut ids = NeighbourIds::with_keys(nodes.len());
    for chunk in nodes.chunks(EDGE_BATCH_KEYS) {
        crate::exec::limits::check_deadline()?;
        let read = snapshot.batch_neighbour_ids(edge_type, chunk, dir).await?;
        ids.extend_keys(&read);
    }
    Ok(ids)
}

/// One type's halves of a level: outgoing (`Right`, `Both`) and incoming
/// (`Left`, `Both`).
type Halves = (Option<NeighbourIds>, Option<NeighbourIds>);

async fn read_type(
    snapshot: &Snapshot<'_>,
    edge_type: &str,
    direction: RelationshipDirection,
    nodes: &[NodeId],
) -> Result<Halves, ExecError> {
    Ok(match direction {
        RelationshipDirection::Right => (
            Some(read_half(snapshot, edge_type, nodes, EdgeDirection::Forward).await?),
            None,
        ),
        RelationshipDirection::Left => (
            None,
            Some(read_half(snapshot, edge_type, nodes, EdgeDirection::Inverse).await?),
        ),
        RelationshipDirection::Both => {
            let (outgoing, incoming) = if crate::exec::traversal_work::enabled(
                crate::exec::traversal_work::Switch::TraversalBatch,
            ) {
                futures::try_join!(
                    read_half(snapshot, edge_type, nodes, EdgeDirection::Forward),
                    read_half(snapshot, edge_type, nodes, EdgeDirection::Inverse)
                )?
            } else {
                let outgoing =
                    read_half(snapshot, edge_type, nodes, EdgeDirection::Forward).await?;
                (
                    outgoing,
                    read_half(snapshot, edge_type, nodes, EdgeDirection::Inverse).await?,
                )
            };
            (Some(outgoing), Some(incoming))
        }
    })
}

/// Expand one level of `side`, recording first arrivals and the best meet
/// with `other`.
#[allow(clippy::too_many_arguments)]
async fn expand_level(
    side: &mut Side,
    other: &Side,
    snapshot: &Snapshot<'_>,
    edge_types: &[String],
    type_positions: &[u32],
    dir: RelationshipDirection,
    best: &mut Option<(u32, NodeId)>,
    dead: &HashSet<NodeId>,
) -> Result<(), ExecError> {
    let new_depth = side.depth + 1;
    let frontier = std::mem::take(&mut side.frontier);
    let mut per_type: Vec<Halves> = Vec::with_capacity(edge_types.len());
    for edge_type in edge_types {
        per_type.push(read_type(snapshot, edge_type, dir, &frontier).await?);
    }
    let undirected = dir == RelationshipDirection::Both;
    let check_dead = !dead.is_empty();
    let mut next = Vec::new();
    let mut edges_read = 0usize;
    let mut visit = |partner: NodeId,
                     node: NodeId,
                     type_index: u32,
                     parent_is_src: bool,
                     next: &mut Vec<NodeId>| {
        if check_dead && dead.contains(&partner) {
            return;
        }
        let std::collections::hash_map::Entry::Vacant(slot) = side.reached.entry(partner) else {
            return;
        };
        slot.insert(Reached {
            depth: new_depth,
            parent: node,
            type_index,
            parent_is_src,
        });
        if let Some(other_reached) = other.reached.get(&partner) {
            let total = new_depth + other_reached.depth;
            if best.is_none_or(|(current, _)| total < current) {
                *best = Some((total, partner));
            }
        }
        next.push(partner);
    };
    for (i, node) in frontier.iter().copied().enumerate() {
        for ((outgoing, incoming), type_index) in per_type.iter().zip(type_positions) {
            if let Some(outgoing) = outgoing {
                let partners = outgoing.of(i);
                edges_read += partners.len();
                for partner in partners.iter().copied() {
                    // An outgoing relationship's stored source is `node`.
                    visit(partner, node, *type_index, true, &mut next);
                }
            }
            if let Some(incoming) = incoming {
                for partner in incoming.of(i).iter().copied() {
                    // An undirected pattern takes a self-loop once, from
                    // the outgoing half.
                    if undirected && partner == node {
                        continue;
                    }
                    edges_read += 1;
                    // A self-loop of a `Left` pattern is `node` itself,
                    // reached already.
                    visit(partner, node, *type_index, false, &mut next);
                }
            }
        }
    }
    side.edges_per_node = edges_read as f64 / frontier.len().max(1) as f64;
    side.frontier = next;
    side.depth = new_depth;
    Ok(())
}

/// [`super::bidirectional_search`] over partner ids (see the module docs):
/// the same path, nodes (src first) and rebuilt relationships, or `None`
/// when `dst` is unreachable within `max` hops.
#[allow(clippy::too_many_arguments)]
pub(super) async fn search(
    snapshot: &Snapshot<'_>,
    edge_types: &[String],
    direction: RelationshipDirection,
    src: NodeId,
    dst: NodeId,
    max: u32,
    dead: &HashSet<NodeId>,
) -> Result<Option<(Vec<NodeId>, Vec<EdgeView>)>, ExecError> {
    SEARCHES.fetch_add(1, Ordering::Relaxed);
    // The value search records the first position of a relationship's type.
    let type_positions: Vec<u32> = edge_types
        .iter()
        .map(|edge_type| {
            edge_types
                .iter()
                .position(|t| t == edge_type)
                .and_then(|i| u32::try_from(i).ok())
                .unwrap_or(0)
        })
        .collect();
    let mut fwd = Side::new(src);
    let mut bwd = Side::new(dst);
    let flipped = flip_direction(direction);
    let mut best: Option<(u32, NodeId)> = None;
    loop {
        crate::exec::limits::check_deadline()?;
        crate::exec::memory::check_transient(
            (fwd.reached.len() + bwd.reached.len())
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
        if fwd.next_cost() <= bwd.next_cost() {
            expand_level(
                &mut fwd,
                &bwd,
                snapshot,
                edge_types,
                &type_positions,
                direction,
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
                &type_positions,
                flipped,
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
    // src -> meet from the forward parents, then meet -> dst from the
    // backward ones; the relationships keep their stored orientation.
    let mut nodes: Vec<NodeId> = vec![meet];
    let mut edges: Vec<EdgeView> = Vec::with_capacity(total as usize);
    let mut cursor = meet;
    while let Some((parent, edge)) = fwd.step_to(cursor, src, edge_types) {
        edges.push(edge);
        nodes.push(parent);
        cursor = parent;
    }
    nodes.reverse();
    edges.reverse();
    let mut cursor = meet;
    while let Some((parent, edge)) = bwd.step_to(cursor, dst, edge_types) {
        edges.push(edge);
        nodes.push(parent);
        cursor = parent;
    }
    if edges.len() as u32 != total || nodes.first() != Some(&src) || nodes.last() != Some(&dst) {
        return Err(ExecError::Runtime(
            "shortest path parent chain does not join its ends".into(),
        ));
    }
    Ok(Some((nodes, edges)))
}
