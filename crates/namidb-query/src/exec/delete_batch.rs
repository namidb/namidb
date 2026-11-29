//! Batched `DELETE` / `DETACH DELETE` (3.6).
//!
//! The per-row route deleted each node on its own: for every row it listed
//! the observed edge types (a walk over the whole memtable and the staged
//! batch), and for each type and direction took a fresh read-your-own-writes
//! snapshot and ran a full `out_edges` / `in_edges` lookup that hydrated the
//! properties of every edge it found. An inverse probe also walked every
//! memtable edge of the type, including the tombstones the delete itself had
//! staged, so a large delete grew quadratically.
//!
//! This route evaluates every row first, stages the relationship targets,
//! and then resolves the incident edges of up to `NAMIDB_DELETE_BATCH_NODES`
//! nodes at a time with one identity-only
//! [`namidb_storage::Snapshot::batch_incident_edges`] call per edge type and
//! direction, before staging the edge and node tombstones in bulk.
//!
//! Semantics kept: a node that still has relationships is refused without
//! DETACH (same error, same edge-type order); counts are exact (a node or
//! relationship reached by several rows, or a self-loop, counts once); node
//! tombstones go through `tombstone_node`, which releases unique keys in
//! the same statement. Relationship targets are staged before the node
//! check, as in Neo4j, which validates at the end of the statement:
//! `MATCH (a)-[r]->() DELETE a, r` deletes both.
//!
//! `NAMIDB_DELETE_BATCH=0` restores the 3.5.5 per-row route.

use std::collections::HashSet;
use std::sync::atomic::{AtomicU64, Ordering};

use namidb_core::id::NodeId;
use namidb_storage::{EdgeDirection, WriterSession};

use super::expr::{evaluate, Params};
use super::row::Row;
use super::value::RuntimeValue;
use super::walker::ExecError;
use super::writer::WriteOutcome;
use crate::parser::{Expression, ExpressionKind};

const ENABLED_ENV: &str = "NAMIDB_DELETE_BATCH";
const BATCH_NODES_ENV: &str = "NAMIDB_DELETE_BATCH_NODES";
const DEFAULT_BATCH_NODES: usize = 1024;
const MAX_BATCH_NODES: usize = 16_384;
/// Discovered edge identities held at once. Past it they are tombstoned and
/// the next passes run on a fresh snapshot, which sees those tombstones.
const FLUSH_EDGES: usize = 262_144;
/// Bytes a held edge identity is charged: type index + two ids + slack.
const EDGE_IDENTITY_BYTES: usize = 48;

static STATEMENTS: AtomicU64 = AtomicU64::new(0);
static NODES: AtomicU64 = AtomicU64::new(0);
static EDGES: AtomicU64 = AtomicU64::new(0);

/// Process-wide counters of the batched delete route.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DeleteBatchStats {
    /// DELETE operators executed by the batched route.
    pub operators: u64,
    /// Nodes it tombstoned.
    pub nodes: u64,
    /// Relationships it tombstoned (targets and detached edges).
    pub edges: u64,
}

/// Current values of the batched delete counters.
pub fn delete_batch_stats() -> DeleteBatchStats {
    DeleteBatchStats {
        operators: STATEMENTS.load(Ordering::Relaxed),
        nodes: NODES.load(Ordering::Relaxed),
        edges: EDGES.load(Ordering::Relaxed),
    }
}

/// Whether DELETE takes the batched route (`NAMIDB_DELETE_BATCH`, default
/// on; `0`, `false`, `off` or `no` select the 3.5.5 per-row route).
pub(crate) fn enabled() -> bool {
    std::env::var(ENABLED_ENV).map_or(true, |value| {
        !matches!(
            value.trim().to_ascii_lowercase().as_str(),
            "0" | "false" | "off" | "no"
        )
    })
}

fn batch_nodes() -> usize {
    std::env::var(BATCH_NODES_ENV)
        .ok()
        .and_then(|value| value.trim().parse::<usize>().ok())
        .filter(|value| *value > 0)
        .unwrap_or(DEFAULT_BATCH_NODES)
        .min(MAX_BATCH_NODES)
}

fn bad_target(value: &RuntimeValue) -> ExecError {
    ExecError::Runtime(format!(
        "DELETE target must be a Node, Relationship or NULL, got {}",
        value.type_name()
    ))
}

/// Apply `DELETE targets` (or `DETACH DELETE`) for every row of `rows`.
pub(crate) async fn apply_delete_rows(
    targets: &[Expression],
    detach: bool,
    rows: &[Row],
    writer: &mut WriterSession,
    params: &Params,
    outcome: &mut WriteOutcome,
) -> Result<(), ExecError> {
    namidb_storage::deferred_counters::add(&STATEMENTS, 1); // 3.6 c-write: FMW-7
                                                            // 1. Evaluate every target. Relationships are staged at once (a memtable
                                                            // insert each); nodes are collected, distinct, in first-seen order.
    let mut nodes: Vec<NodeId> = Vec::new();
    let mut seen_nodes: HashSet<NodeId> = HashSet::new();
    // Keyed by the relationship's identity, ordinal included (3.6 fedge:
    // parallel relationships of one pair are distinct targets).
    let mut seen_rels: HashSet<(String, NodeId, NodeId, u32)> = HashSet::new();
    // 3.6 c-edges: relationship targets of types holding parallel rows read
    // each pair's row once (one snapshot per chunk of rows) and stage it
    // once, inside a write scope closed before the node pass.
    let rel_aliases: Vec<&str> = targets
        .iter()
        .filter_map(|target| match &target.kind {
            ExpressionKind::Variable(id) => Some(id.name.as_str()),
            _ => None,
        })
        .collect();
    writer.begin_edge_row_scope();
    let staged = Box::pin(stage_targets(
        targets,
        &rel_aliases,
        rows,
        writer,
        params,
        outcome,
        &mut nodes,
        &mut seen_nodes,
        &mut seen_rels,
    ))
    .await;
    crate::exec::edge_row_batch::end_scope(writer, staged)?;
    drop(seen_rels);
    drop(seen_nodes);
    if nodes.is_empty() {
        return Ok(());
    }

    // 2. Nodes, a batch at a time: resolve their incident edges in one pass
    // per edge type and direction, then stage the tombstones.
    let edge_types = writer.observed_edge_types();
    for chunk in nodes.chunks(batch_nodes()) {
        crate::exec::limits::check_deadline()?;
        let mut keys = chunk.to_vec();
        keys.sort_unstable();
        resolve_incident_edges(&keys, &edge_types, detach, writer, outcome).await?;
        for (index, id) in chunk.iter().enumerate() {
            if index % namidb_storage::cancel::CHECK_STRIDE == 0 {
                crate::exec::limits::check_deadline()?;
            }
            // The label argument is vestigial: a tombstone is keyed by id.
            writer
                .tombstone_node(String::new(), *id)
                .map_err(ExecError::from)?;
            outcome.nodes_deleted += 1;
        }
        namidb_storage::deferred_counters::add(&NODES, chunk.len() as u64);
    }
    Ok(())
}

/// Phase 1 of [`apply_delete_rows`]: evaluate every target, stage the
/// relationship targets, collect the node targets.
#[allow(clippy::too_many_arguments)]
async fn stage_targets(
    targets: &[Expression],
    rel_aliases: &[&str],
    rows: &[Row],
    writer: &mut WriterSession,
    params: &Params,
    outcome: &mut WriteOutcome,
    nodes: &mut Vec<NodeId>,
    seen_nodes: &mut HashSet<NodeId>,
    seen_rels: &mut HashSet<(String, NodeId, NodeId, u32)>,
) -> Result<(), ExecError> {
    for (index, row) in rows.iter().enumerate() {
        if index % crate::exec::edge_row_batch::CHUNK_ROWS == 0 {
            let end = (index + crate::exec::edge_row_batch::CHUNK_ROWS).min(rows.len());
            writer.settle_edge_rows().map_err(ExecError::from)?;
            crate::exec::edge_row_batch::preload_bound_rels(rel_aliases, &rows[index..end], writer)
                .await?;
        }
        if index % namidb_storage::cancel::CHECK_STRIDE == 0 {
            crate::exec::limits::check_deadline()?;
        }
        for target in targets {
            // A bare variable is read in place: cloning the bound node would
            // copy its whole property map just to read its id.
            let owned;
            let value = match &target.kind {
                ExpressionKind::Variable(id) if row.get(&id.name).is_some() => {
                    row.get(&id.name).expect("checked above")
                }
                _ => {
                    owned = evaluate(target, row, params)?;
                    &owned
                }
            };
            match value {
                RuntimeValue::Node(n) => {
                    if seen_nodes.insert(n.id) {
                        nodes.push(n.id);
                    }
                }
                RuntimeValue::Rel(r) => {
                    if seen_rels.insert((r.edge_type.clone(), r.src, r.dst, r.ordinal)) {
                        // Exactly this relationship: a parallel one of the
                        // same pair survives (a type without parallel rows is
                        // a plain tombstone). One already gone counts nothing,
                        // as on the per-row route.
                        let live = writer
                            .delete_edge_instance(&r.edge_type, r.src, r.dst, r.ordinal)
                            .await
                            .map_err(ExecError::from)?;
                        if live {
                            outcome.edges_deleted += 1;
                            namidb_storage::deferred_counters::add(&EDGES, 1);
                        }
                    }
                }
                // Cypher: DELETE NULL is a no-op.
                RuntimeValue::Null => {}
                other => return Err(bad_target(other)),
            }
        }
    }
    Ok(())
}

/// With `detach`, stage a tombstone for every live edge incident to `keys`;
/// without it, refuse the delete if there is one.
async fn resolve_incident_edges(
    keys: &[NodeId],
    edge_types: &[String],
    detach: bool,
    writer: &mut WriterSession,
    outcome: &mut WriteOutcome,
) -> Result<(), ExecError> {
    let passes: Vec<(usize, EdgeDirection)> = (0..edge_types.len())
        .flat_map(|t| [(t, EdgeDirection::Forward), (t, EdgeDirection::Inverse)])
        .collect();
    let mut next = 0;
    while next < passes.len() {
        let mut found: Vec<(usize, NodeId, NodeId)> = Vec::new();
        let mut removed_counts: Vec<u64>;
        {
            // One snapshot for as many passes as fit. An edge between two
            // nodes of the batch shows up from both ends (and a self-loop
            // from both directions); the sort + dedup below removes those
            // repeats, and a pass after a flush runs on a snapshot that
            // already sees the flushed tombstones.
            let snapshot = writer.overlay_snapshot();
            while next < passes.len() && found.len() < FLUSH_EDGES {
                crate::exec::limits::check_deadline()?;
                let (t, direction) = passes[next];
                next += 1;
                let pairs = snapshot
                    .batch_incident_edges(&edge_types[t], keys, direction)
                    .await
                    .map_err(ExecError::from)?;
                if pairs.is_empty() {
                    continue;
                }
                if !detach {
                    // openCypher/Neo4j contract: deleting a connected node
                    // without DETACH is the caller's error (409 /
                    // ConstraintValidationFailed), never a silent commit of
                    // dangling edges.
                    return Err(ExecError::Constraint(format!(
                        "cannot DELETE a node that still has relationships \
                         (found {}); use DETACH DELETE to remove the \
                         node and its relationships",
                        edge_types[t]
                    )));
                }
                crate::exec::memory::check_transient(
                    (found.len() + pairs.len()).saturating_mul(EDGE_IDENTITY_BYTES),
                )?;
                found.extend(pairs.into_iter().map(|(src, dst)| (t, src, dst)));
            }
            found.sort_unstable();
            found.dedup();
            // 3.6 fedge + c-edges: a physical row of a type that holds
            // parallel relationships may carry several; the tombstone removes
            // them all, and each counts (as on the per-row route, which
            // expands them). One batched count per such type on this same
            // snapshot; other types are one relationship per row, unread.
            removed_counts = vec![1; found.len()];
            let mut start = 0;
            while start < found.len() {
                let t = found[start].0;
                let end = start + found[start..].partition_point(|edge| edge.0 == t);
                if snapshot.edge_type_has_parallel_rows(&edge_types[t]) {
                    let pairs: Vec<(NodeId, NodeId)> = found[start..end]
                        .iter()
                        .map(|(_, src, dst)| (*src, *dst))
                        .collect();
                    let counts = snapshot
                        .batch_edge_instance_counts(&edge_types[t], &pairs)
                        .await
                        .map_err(ExecError::from)?;
                    removed_counts[start..end].copy_from_slice(&counts);
                }
                start = end;
            }
        }
        for (index, ((t, src, dst), removed)) in found.into_iter().zip(removed_counts).enumerate() {
            if index % namidb_storage::cancel::CHECK_STRIDE == 0 {
                crate::exec::limits::check_deadline()?;
            }
            writer
                .tombstone_edge(edge_types[t].clone(), src, dst)
                .map_err(ExecError::from)?;
            outcome.edges_deleted += removed;
            namidb_storage::deferred_counters::add(&EDGES, removed);
        }
    }
    Ok(())
}

/// The aliases a `DELETE` names as bare variables, anywhere in `plan`. They
/// read only the bound value's identity (a node or relationship id).
pub(crate) fn collect_bare_delete_targets(
    plan: &crate::plan::logical::LogicalPlan,
    out: &mut std::collections::BTreeSet<String>,
) {
    if let crate::plan::logical::LogicalPlan::Delete { targets, .. } = plan {
        for target in targets {
            if let ExpressionKind::Variable(id) = &target.kind {
                out.insert(id.name.clone());
            }
        }
    }
    for child in plan.children() {
        collect_bare_delete_targets(child, out);
    }
}
