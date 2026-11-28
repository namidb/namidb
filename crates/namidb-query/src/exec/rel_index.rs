//! Executor side of the relationship-property index seek
//! (`optimize::rel_index_seek`): the internal procedure
//! `__namidb.rel_index_endpoints(type, property, dir, op, values…)` yields
//! one row per distinct node at the anchored end of a candidate relationship.
//!
//! Candidates are a superset (stale postings, lossy numeric keys, inclusive
//! bounds): the plan's Filter above the Expand re-checks the predicate. When
//! the index declines, the procedure falls back to the type's relationships
//! (the cost the scan plan would have paid), never to a wrong answer.

use std::collections::BTreeSet;

use namidb_core::id::NodeId;
use namidb_core::value::Value as CoreValue;
use namidb_storage::rel_index::{bounds_range, equality_range, RelKeyRange};
use namidb_storage::Snapshot;

use super::expr::{evaluate, Params};
use super::row::Row;
use super::value::RuntimeValue;
use super::walker::ExecError;
use crate::parser::Expression;

fn text_arg(args: &[Expression], i: usize, params: &Params) -> Result<String, ExecError> {
    match args
        .get(i)
        .map(|a| evaluate(a, &Row::new(), params))
        .transpose()?
    {
        Some(RuntimeValue::String(s)) => Ok(s),
        _ => Err(ExecError::Runtime(format!(
            "rel_index_endpoints: argument {i} must be a string"
        ))),
    }
}

fn value_arg(args: &[Expression], i: usize, params: &Params) -> Result<RuntimeValue, ExecError> {
    match args.get(i) {
        Some(expr) => Ok(evaluate(expr, &Row::new(), params)?),
        None => Err(ExecError::Runtime(format!(
            "rel_index_endpoints: missing argument {i}"
        ))),
    }
}

fn core(value: &RuntimeValue) -> Option<CoreValue> {
    super::writer::runtime_value_to_core(value).ok()
}

/// What the probe must cover. `Ranges(vec![])` matches nothing (a NULL
/// comparison); `Unindexable` means the value has no index key, so every
/// relationship of the type is a candidate.
enum Probe {
    Ranges(Vec<RelKeyRange>),
    Unindexable,
}

fn probe_for(op: &str, args: &[Expression], params: &Params) -> Result<Probe, ExecError> {
    match op {
        "eq" => {
            let value = value_arg(args, 4, params)?;
            if matches!(value, RuntimeValue::Null) {
                return Ok(Probe::Ranges(Vec::new()));
            }
            Ok(match core(&value).as_ref().and_then(equality_range) {
                Some(range) => Probe::Ranges(vec![range]),
                None => Probe::Unindexable,
            })
        }
        "in" => {
            let list = match value_arg(args, 4, params)? {
                RuntimeValue::List(items) => items,
                RuntimeValue::Null => return Ok(Probe::Ranges(Vec::new())),
                _ => return Ok(Probe::Unindexable),
            };
            let mut ranges = Vec::with_capacity(list.len());
            for item in &list {
                if matches!(item, RuntimeValue::Null) {
                    continue;
                }
                match core(item).as_ref().and_then(equality_range) {
                    Some(range) => ranges.push(range),
                    None => return Ok(Probe::Unindexable),
                }
            }
            Ok(Probe::Ranges(ranges))
        }
        "range" => {
            let lower = value_arg(args, 4, params)?;
            let upper = value_arg(args, 5, params)?;
            let lower = (!matches!(lower, RuntimeValue::Null)).then(|| core(&lower));
            let upper = (!matches!(upper, RuntimeValue::Null)).then(|| core(&upper));
            if matches!(lower, Some(None)) || matches!(upper, Some(None)) {
                return Ok(Probe::Unindexable);
            }
            let (lower, upper) = (lower.flatten(), upper.flatten());
            Ok(match bounds_range(lower.as_ref(), upper.as_ref()) {
                Some(range) => Probe::Ranges(vec![range]),
                None => Probe::Unindexable,
            })
        }
        other => Err(ExecError::Runtime(format!(
            "rel_index_endpoints: unknown operator `{other}`"
        ))),
    }
}

/// `CALL __namidb.rel_index_endpoints(...)`, as the optimizer emits it.
pub(crate) async fn rel_index_endpoints(
    args: &[Expression],
    yield_items: &[(String, String)],
    snapshot: &Snapshot<'_>,
    params: &Params,
) -> Result<Vec<Row>, ExecError> {
    let edge_type = text_arg(args, 0, params)?;
    let property = text_arg(args, 1, params)?;
    let dir = text_arg(args, 2, params)?;
    let op = text_arg(args, 3, params)?;
    let probe = probe_for(&op, args, params)?;
    let pairs: Vec<(NodeId, NodeId)> = match &probe {
        Probe::Ranges(ranges) if ranges.is_empty() => Vec::new(),
        Probe::Ranges(ranges) => {
            match snapshot
                .relationship_index_candidates(&edge_type, &property, ranges)
                .await?
            {
                Some(pairs) => pairs,
                None => all_pairs(snapshot, &edge_type).await?,
            }
        }
        Probe::Unindexable => all_pairs(snapshot, &edge_type).await?,
    };
    let mut nodes: BTreeSet<NodeId> = BTreeSet::new();
    for (src, dst) in pairs {
        match dir.as_str() {
            "out" => {
                nodes.insert(src);
            }
            "in" => {
                nodes.insert(dst);
            }
            _ => {
                nodes.insert(src);
                nodes.insert(dst);
            }
        }
    }
    let bind = yield_items
        .first()
        .map(|(_, bind)| bind.clone())
        .unwrap_or_else(|| "node_id".to_string());
    let mut rows = Vec::with_capacity(nodes.len());
    let mut probe = crate::exec::limits::DeadlineProbe::new();
    for id in nodes {
        probe.tick()?;
        rows.push(Row::new().with(bind.clone(), RuntimeValue::String(id.0.to_string())));
    }
    Ok(rows)
}

async fn all_pairs(
    snapshot: &Snapshot<'_>,
    edge_type: &str,
) -> Result<Vec<(NodeId, NodeId)>, ExecError> {
    Ok(snapshot
        .live_edge_pairs(edge_type)
        .await?
        .into_iter()
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect())
}
