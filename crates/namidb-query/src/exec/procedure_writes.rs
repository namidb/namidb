//! 3.6 c-call: procedures inside write statements.
//!
//! `CREATE ... WITH ... CALL search.bm25(...) YIELD ...` (and a CALL inside
//! `CALL { }` after a write) runs the procedure over the statement's own
//! staged writes: the write executor hands the procedure to the read-only
//! walker on the read-your-own-writes overlay snapshot, the same snapshot a
//! `MATCH` after a write reads, and the search and graph-projection reads
//! merge that overlay exactly as they merge unflushed rows.
//!
//! On a concurrent-write fork (3.6 fmw) a procedure is a scan read: a
//! search over label `L` depends on every node labelled `L` (its BM25
//! statistics and vector neighbourhood depend on all of them), and a graph
//! algorithm depends on every node and relationship of its projection.
//! [`note_reads`] records exactly that in the fork's read set, so a
//! concurrent write that adds, changes, relabels or deletes such a node (or
//! writes such a relationship) conflicts the statement, which is retried or
//! re-run the pessimistic way. A procedure whose reads cannot be described
//! marks the fork unsupported.
//!
//! Switches: `NAMIDB_CALL_AFTER_WRITE=0` refuses a CALL after a write clause
//! again (the earlier 3.6 lowering error); `NAMIDB_CONCURRENT_PROCEDURES=0`
//! keeps every statement with a procedure on the pessimistic path.

use std::sync::atomic::{AtomicU64, Ordering};

use namidb_storage::WriterSession;

use super::expr::{evaluate, Params};
use super::row::Row;
use super::value::RuntimeValue;
use crate::parser::{Expression, ExpressionKind};
use crate::plan::LogicalPlan;

static AFTER_WRITE: AtomicU64 = AtomicU64::new(0);
static FORK_READS: AtomicU64 = AtomicU64::new(0);
static FORK_WHOLE_GRAPH: AtomicU64 = AtomicU64::new(0);

/// Counters for `/v0/metrics`.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct ProcedureWriteCounters {
    /// Procedure operators a write statement ran over its own staged writes.
    pub after_write: u64,
    /// Procedure operators whose reads a concurrent-write fork recorded.
    pub fork_reads: u64,
    /// Of those, the ones recorded as a read of every node (no label could
    /// be resolved, or an algorithm without a label projection).
    pub fork_whole_graph: u64,
}

/// Snapshot of the counters.
pub fn counters() -> ProcedureWriteCounters {
    ProcedureWriteCounters {
        after_write: AFTER_WRITE.load(Ordering::Relaxed),
        fork_reads: FORK_READS.load(Ordering::Relaxed),
        fork_whole_graph: FORK_WHOLE_GRAPH.load(Ordering::Relaxed),
    }
}

/// Whether a fork can describe what procedure `namespace.name` reads:
/// the search procedures (a scan of their label) and the graph algorithms
/// (a scan of their projection). Schema introspection and the optimizer's
/// relationship-index seek stay pessimistic.
pub(crate) fn describable(namespace: Option<&str>, name: &str) -> bool {
    match namespace {
        Some("search") => matches!(name, "bm25" | "vector" | "hybrid"),
        Some("db.index.vector") => name == "queryNodes",
        Some("algo") | None => true,
        _ => false,
    }
}

/// Whether the procedure route on forks is on (`NAMIDB_CONCURRENT_PROCEDURES`).
pub(crate) fn on_forks() -> bool {
    crate::exec::plan_routes::enabled(crate::exec::plan_routes::Route::ConcurrentProcedures)
}

/// Called by the write executor right before it hands `plan` to the
/// read-only walker: count the procedures that run over staged writes and,
/// on a fork, record what each procedure reads. Nothing to do (one check)
/// for a plan without procedures on the writer before any write.
pub(crate) fn note_reads(writer: &WriterSession, plan: &LogicalPlan, params: &Params) {
    let fork = writer.is_concurrent_fork();
    let after_write = writer.pending_len() > 0;
    if !fork && !after_write {
        return;
    }
    let mut stack = vec![plan];
    while let Some(node) = stack.pop() {
        if let LogicalPlan::CallProcedure {
            namespace,
            name,
            args,
            ..
        } = node
        {
            if after_write {
                AFTER_WRITE.fetch_add(1, Ordering::Relaxed);
            }
            if fork {
                note_procedure(writer, namespace.as_deref(), name, args, params);
            }
        }
        stack.extend(node.children());
    }
}

/// The nodes a procedure reads.
enum NodeScope {
    Labels(Vec<String>),
    All,
}

fn note_procedure(
    writer: &WriterSession,
    namespace: Option<&str>,
    name: &str,
    args: &[Expression],
    params: &Params,
) {
    if !describable(namespace, name) || !on_forks() {
        writer.note_concurrent_unsupported("procedure");
        return;
    }
    FORK_READS.fetch_add(1, Ordering::Relaxed);
    let (nodes, edges): (NodeScope, Option<Option<Vec<String>>>) = match namespace {
        Some("search") if name == "vector" && args.len() >= 2 => {
            (index_scope(writer, positional_str(args, params)), None)
        }
        Some("search") if name == "vector" => {
            let scope = match map_str(args, "index", params) {
                Some(index) => index_scope(writer, Some(index)),
                None => label_scope(map_str(args, "label", params)),
            };
            (scope, None)
        }
        Some("search") => (label_scope(map_str(args, "label", params)), None),
        Some("db.index.vector") => (index_scope(writer, positional_str(args, params)), None),
        // Graph algorithms: their projection's nodes and relationships.
        _ if matches!(
            name,
            "nodeSimilarity" | "node_similarity" | "nodesimilarity"
        ) =>
        {
            (NodeScope::All, Some(None))
        }
        _ => {
            let labels = map_str_list(args, "labels", params);
            let edge_types = map_str_list(args, "edge_types", params);
            (
                labels.map_or(NodeScope::All, NodeScope::Labels),
                Some(edge_types),
            )
        }
    };
    match nodes {
        NodeScope::Labels(labels) if !labels.is_empty() => {
            for label in &labels {
                writer.note_concurrent_label_scan(label);
            }
        }
        _ => {
            FORK_WHOLE_GRAPH.fetch_add(1, Ordering::Relaxed);
            writer.note_concurrent_node_scan();
        }
    }
    match edges {
        None => {}
        Some(Some(types)) if !types.is_empty() => {
            for edge_type in &types {
                writer.note_concurrent_edge_scan(Some(edge_type));
            }
        }
        Some(_) => writer.note_concurrent_edge_scan(None),
    }
}

fn label_scope(label: Option<String>) -> NodeScope {
    match label {
        Some(label) => NodeScope::Labels(vec![label]),
        None => NodeScope::All,
    }
}

/// The label of vector index `index`; every node when it is unknown.
fn index_scope(writer: &WriterSession, index: Option<String>) -> NodeScope {
    let Some(index) = index else {
        return NodeScope::All;
    };
    writer
        .vector_indexes()
        .iter()
        .find(|descriptor| descriptor.name == index)
        .map_or(NodeScope::All, |descriptor| {
            NodeScope::Labels(vec![descriptor.label.clone()])
        })
}

/// Value of `key` in the procedure's single map argument, when it can be
/// evaluated without a row (a literal or a parameter). An argument that
/// reads the bound row is resolved per entry, so `{label: 'Doc', query:
/// d.title}` still names its label.
fn map_entry(args: &[Expression], key: &str, params: &Params) -> Option<RuntimeValue> {
    let [arg] = args else { return None };
    match &arg.kind {
        ExpressionKind::Map(map) => {
            let (_, expr) = map.entries.iter().find(|(k, _)| k.name == key)?;
            evaluate(expr, &Row::new(), params).ok()
        }
        _ => match evaluate(arg, &Row::new(), params).ok()? {
            RuntimeValue::Map(map) => map.get(key).cloned(),
            _ => None,
        },
    }
}

fn map_str(args: &[Expression], key: &str, params: &Params) -> Option<String> {
    match map_entry(args, key, params)? {
        RuntimeValue::String(s) => Some(s),
        _ => None,
    }
}

/// A list of strings under `key`; `None` when absent or not resolvable
/// (the caller then reads everything).
fn map_str_list(args: &[Expression], key: &str, params: &Params) -> Option<Vec<String>> {
    match map_entry(args, key, params)? {
        RuntimeValue::List(items) if !items.is_empty() => items
            .into_iter()
            .map(|item| match item {
                RuntimeValue::String(s) => Some(s),
                _ => None,
            })
            .collect(),
        _ => None,
    }
}

/// The first positional argument as a string (an index name).
fn positional_str(args: &[Expression], params: &Params) -> Option<String> {
    match evaluate(args.first()?, &Row::new(), params).ok()? {
        RuntimeValue::String(s) => Some(s),
        _ => None,
    }
}
