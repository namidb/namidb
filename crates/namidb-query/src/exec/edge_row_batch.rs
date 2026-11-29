//! Relationship-row work of a write operator, batched (3.6 c-edges).
//!
//! `CREATE`, `SET r`, `REMOVE r.p` and `DELETE r` on a relationship type
//! that may hold parallel relationships read the pair's physical row before
//! they write it. The operators below open a storage write scope around
//! their row loop (see `namidb_storage::WriterSession::begin_edge_row_scope`)
//! and, per chunk of input rows, preload the rows of every pair the chunk
//! touches with one committed snapshot and one filtered probe per edge type.
//! Each relationship write then changes the cached row in place, and the
//! scope stages each changed row once when the chunk ends.
//!
//! A pair this statement proved new (an endpoint created by it) is not
//! probed at all, and with `NAMIDB_PARALLEL_EDGES=0` on a type that never
//! held parallel rows nothing is read (the 3.5.5 blind upsert).
//! `NAMIDB_EDGE_ROW_BATCH=0` disables scopes and preloads.

use std::collections::{BTreeMap, BTreeSet};

use namidb_core::id::NodeId;
use namidb_storage::{EdgeRowPreload, WriterSession};

use super::row::Row;
use super::value::RuntimeValue;
use super::walker::ExecError;
use super::writer::WriteOutcome;
use crate::parser::RelationshipDirection;
use crate::plan::logical::CreateElement;

/// Input rows one preload covers; the scope stages its changed rows after
/// each chunk, so the decoded rows held stay bounded.
pub(crate) const CHUNK_ROWS: usize = 4096;

type PairGroups = BTreeMap<String, BTreeSet<(NodeId, NodeId)>>;

fn into_groups(groups: PairGroups) -> Vec<(String, Vec<(NodeId, NodeId)>)> {
    groups
        .into_iter()
        .map(|(edge_type, pairs)| (edge_type, pairs.into_iter().collect()))
        .collect()
}

/// Whether a `CREATE` operator over `elements` runs in a scope. A node
/// element that may carry an explicit `_id` reads the overlay per row (to
/// refuse a collision); with relationship rows waiting in the scope such a
/// read would have to encode them, so those operators keep the per-row
/// route.
pub(crate) fn create_scope_eligible(elements: &[CreateElement]) -> bool {
    let mut rels = false;
    for element in elements {
        match element {
            CreateElement::Node {
                properties,
                properties_spread,
                ..
            } => {
                if properties_spread.is_some() || properties.iter().any(|(key, _)| key == "_id") {
                    return false;
                }
            }
            CreateElement::Rel { .. } => rels = true,
        }
    }
    rels
}

/// Preload the rows of every relationship `elements` will create for `rows`
/// between nodes the rows already bind (pairs with an endpoint this
/// statement created are new by construction and are not probed).
pub(crate) async fn preload_create(
    elements: &[CreateElement],
    rows: &[Row],
    writer: &mut WriterSession,
    outcome: &WriteOutcome,
) -> Result<(), ExecError> {
    let parallel = namidb_storage::parallel_edges::enabled();
    let mut groups = PairGroups::new();
    for element in elements {
        let CreateElement::Rel {
            edge_type,
            source_alias,
            target_alias,
            direction,
            ..
        } = element
        else {
            continue;
        };
        if !parallel && !writer.edge_type_has_parallel_rows(edge_type) {
            // The 3.5.5 blind upsert reads nothing.
            continue;
        }
        // A node element of the same pattern creates its alias unless the
        // row already binds it.
        for row in rows {
            let (Some(RuntimeValue::Node(a)), Some(RuntimeValue::Node(b))) =
                (row.get(source_alias), row.get(target_alias))
            else {
                continue;
            };
            let (src, dst) = match direction {
                RelationshipDirection::Right => (a.id, b.id),
                RelationshipDirection::Left => (b.id, a.id),
                RelationshipDirection::Both => continue,
            };
            if outcome.created_node_ids.contains(&src) || outcome.created_node_ids.contains(&dst) {
                continue;
            }
            groups
                .entry(edge_type.clone())
                .or_default()
                .insert((src, dst));
        }
    }
    if groups.is_empty() {
        return Ok(());
    }
    writer
        .preload_edge_rows(&into_groups(groups), EdgeRowPreload::Existence)
        .await
        .map_err(ExecError::from)
}

/// Preload the rows of the relationships bound under `aliases` in `rows`
/// whose type may hold parallel rows (`SET r ...`, `REMOVE r.p`, `DELETE r`).
/// A type without parallel rows writes relationship 0 blind and needs none.
pub(crate) async fn preload_bound_rels(
    aliases: &[&str],
    rows: &[Row],
    writer: &mut WriterSession,
) -> Result<(), ExecError> {
    let mut groups = PairGroups::new();
    for row in rows {
        for alias in aliases {
            if let Some(RuntimeValue::Rel(r)) = row.get(alias) {
                if writer.edge_type_has_parallel_rows(&r.edge_type) {
                    groups
                        .entry(r.edge_type.clone())
                        .or_default()
                        .insert((r.src, r.dst));
                }
            }
        }
    }
    if groups.is_empty() {
        return Ok(());
    }
    writer
        .preload_edge_rows(&into_groups(groups), EdgeRowPreload::Rows)
        .await
        .map_err(ExecError::from)
}

/// Close a scope after its operator ran: the changed rows are staged on
/// success and on failure alike (as the per-row route staged them as it
/// went; a failed statement's request is rolled back by its caller).
pub(crate) fn end_scope<T>(
    writer: &mut WriterSession,
    result: Result<T, ExecError>,
) -> Result<T, ExecError> {
    let closed = writer.end_edge_row_scope().map_err(ExecError::from);
    match result {
        Ok(value) => closed.map(|()| value),
        Err(error) => Err(error),
    }
}
