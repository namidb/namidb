//! 3.6 fmw: concurrent write statements, query side.
//!
//! A write statement whose plan is made only of the operators below runs
//! against a concurrent-write fork of the writer (see
//! [`namidb_storage::concurrent`]) instead of holding the writer for its
//! whole execution. Each of those operators is executed by the write
//! executor (never delegated to the read-only walker), and each records in
//! the fork the logical predicate its result depends on:
//!
//! * `NodeById`: the node, found or not;
//! * `NodeByPropertyValue` / `NodeByPropertyTuple`: the `(label, property,
//!   value)` predicate (its first member for a tuple) and every node found;
//! * `MERGE`: per row, the key predicate of every unbound pattern node (or
//!   its `_id`), every bound node and its adjacency when the pattern has a
//!   relationship, and every node and relationship matched;
//! * writes: the storage layer adds every written key (a replaced version,
//!   a deleted node's adjacency, a claimed unique value) itself.
//!
//! * 3.6 c-call: a search procedure or graph algorithm: a scan of its
//!   label (or of every node) and, for an algorithm, of its relationship
//!   types (see [`super::procedure_writes`]).
//!
//! Everything else — label scans, expansions, joins, other subqueries and
//! procedures, vector search, counts, a MERGE without a key — keeps the
//! pessimistic path. A statement that discovers at run time that it read
//! something it cannot describe marks the fork unsupported and is re-run
//! pessimistically.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use namidb_core::value::Value as CoreValue;
use namidb_storage::{ForkOutcome, WriterSession};

use super::expr::Params;
use super::row::Row;
use super::value::RuntimeValue;
use super::walker::ExecError;
use super::writer::{execute_write_staged_reporting, WriteOutcome, WriteProgress};
use crate::plan::logical::{CreateElement, LogicalPlan, RemoveOp, SetOp};

/// Why `plan` cannot run against a fork, or `None` when it can.
pub fn concurrent_ineligibility(plan: &LogicalPlan) -> Option<&'static str> {
    match plan {
        LogicalPlan::Empty | LogicalPlan::Argument { .. } => None,
        LogicalPlan::Unwind { input, .. }
        | LogicalPlan::Project { input, .. }
        | LogicalPlan::DiscardResult { input }
        | LogicalPlan::Filter { input, .. }
        | LogicalPlan::TopN { input, .. }
        | LogicalPlan::Distinct { input }
        | LogicalPlan::Aggregate { input, .. }
        | LogicalPlan::NodeById { input, .. }
        | LogicalPlan::NodeByPropertyValue { input, .. }
        | LogicalPlan::NodeByPropertyTuple { input, .. }
        | LogicalPlan::Create { input, .. }
        | LogicalPlan::Set { input, .. }
        | LogicalPlan::Remove { input, .. }
        | LogicalPlan::Delete { input, .. } => concurrent_ineligibility(input),
        LogicalPlan::Merge { input, pattern, .. } => {
            if pattern
                .iter()
                .filter(|element| matches!(element, CreateElement::Rel { .. }))
                .count()
                > 1
            {
                return Some("MERGE of a multi-hop pattern");
            }
            concurrent_ineligibility(input)
        }
        LogicalPlan::Union { left, right, .. } | LogicalPlan::CrossProduct { left, right } => {
            concurrent_ineligibility(left).or_else(|| concurrent_ineligibility(right))
        }
        LogicalPlan::Foreach { input, body, .. } => {
            concurrent_ineligibility(input).or_else(|| concurrent_ineligibility(body))
        }
        // A correlated CALL subquery that writes runs through the write
        // executor; a read-only Apply is delegated to the walker.
        LogicalPlan::Apply { input, subplan, .. } if subplan.contains_write() => {
            concurrent_ineligibility(input).or_else(|| concurrent_ineligibility(subplan))
        }
        // 3.6 c-call: a read-only Apply over a writing input runs the input
        // here and hands the subplan to the walker; any other read-only Apply
        // and a procedure leaf are handed to the walker whole. Only procedures
        // (recorded as scan reads when handed over) and row operators may be
        // in what the walker runs: it records nothing itself.
        LogicalPlan::Apply { input, subplan, .. }
            if input.contains_write() && super::procedure_writes::on_forks() =>
        {
            concurrent_ineligibility(input).or_else(|| delegated_ineligibility(subplan))
        }
        LogicalPlan::Apply { .. } | LogicalPlan::CallProcedure { .. }
            if super::procedure_writes::on_forks() =>
        {
            delegated_ineligibility(plan)
        }
        LogicalPlan::NodeScan { .. } => Some("label scan"),
        LogicalPlan::Expand { .. } => Some("relationship traversal"),
        LogicalPlan::HashJoin { .. } | LogicalPlan::HashSemiJoin { .. } => Some("join"),
        LogicalPlan::SemiApply { .. } | LogicalPlan::Apply { .. } => Some("subquery"),
        LogicalPlan::PatternList { .. } => Some("pattern comprehension"),
        LogicalPlan::MultiwayJoin { .. } => Some("multiway join"),
        LogicalPlan::EdgeTypeCount { .. } | LogicalPlan::PathCount { .. } => Some("count"),
        LogicalPlan::VectorSearch { .. } => Some("vector search"),
        LogicalPlan::CallProcedure { .. } => Some("procedure"),
        #[allow(unreachable_patterns)]
        _ => Some("operator"),
    }
}

/// 3.6 c-call: why a read-only subtree the write executor hands whole to the
/// walker cannot run on a fork. The walker records no read, so the subtree
/// may hold only row operators and procedures whose reads
/// [`super::procedure_writes::note_reads`] records when it is handed over.
fn delegated_ineligibility(plan: &LogicalPlan) -> Option<&'static str> {
    match plan {
        LogicalPlan::Empty | LogicalPlan::Argument { .. } => None,
        LogicalPlan::Unwind { input, .. }
        | LogicalPlan::Project { input, .. }
        | LogicalPlan::Filter { input, .. }
        | LogicalPlan::TopN { input, .. }
        | LogicalPlan::Distinct { input }
        | LogicalPlan::Aggregate { input, .. } => delegated_ineligibility(input),
        LogicalPlan::Apply { input, subplan, .. } => {
            delegated_ineligibility(input).or_else(|| delegated_ineligibility(subplan))
        }
        LogicalPlan::Union { left, right, .. } | LogicalPlan::CrossProduct { left, right } => {
            delegated_ineligibility(left).or_else(|| delegated_ineligibility(right))
        }
        LogicalPlan::CallProcedure {
            namespace, name, ..
        } if super::procedure_writes::describable(namespace.as_deref(), name) => None,
        LogicalPlan::CallProcedure { .. } => Some("procedure"),
        _ => Some("subquery"),
    }
}

/// Labels a plan writes or looks up by key. A fork refuses to populate an
/// index with a label scan; when it had to for one of these labels before,
/// the statement goes straight to the pessimistic path.
pub fn concurrent_plan_labels(plan: &LogicalPlan) -> Vec<&str> {
    fn walk<'a>(plan: &'a LogicalPlan, out: &mut Vec<&'a str>) {
        match plan {
            LogicalPlan::NodeByPropertyValue { label, .. }
            | LogicalPlan::NodeByPropertyTuple { label, .. } => out.push(label.as_str()),
            LogicalPlan::NodeById {
                label: Some(label), ..
            } => out.push(label.as_str()),
            LogicalPlan::Create { elements, .. } => element_labels(elements, out),
            LogicalPlan::Merge { pattern, .. } => element_labels(pattern, out),
            LogicalPlan::Set { items, .. } => {
                for item in items {
                    if let SetOp::Labels { labels, .. } = item {
                        out.extend(labels.iter().map(String::as_str));
                    }
                }
            }
            LogicalPlan::Remove { items, .. } => {
                for item in items {
                    if let RemoveOp::Labels { labels, .. } = item {
                        out.extend(labels.iter().map(String::as_str));
                    }
                }
            }
            _ => {}
        }
        // `children()` already holds a FOREACH body and an Apply subplan:
        // walking them once more made the walk exponential in the nesting
        // (a statement of 32 nested FOREACH ran for minutes).
        for child in plan.children() {
            walk(child, out);
        }
    }
    fn element_labels<'a>(elements: &'a [CreateElement], out: &mut Vec<&'a str>) {
        for element in elements {
            if let CreateElement::Node { labels, .. } = element {
                out.extend(labels.iter().map(String::as_str));
            }
        }
    }
    let mut out = Vec::new();
    walk(plan, &mut out);
    out.sort_unstable();
    out.dedup();
    out
}

/// The storable scalar a lookup value compares equal to, for a read-set
/// key. `None` when it can equal no stored value (NULL, a node, a path).
/// Non-scalars map to one shared class (see the storage canonicalisation).
fn lookup_core(value: &RuntimeValue) -> Option<CoreValue> {
    Some(match value {
        RuntimeValue::Null
        | RuntimeValue::Node(_)
        | RuntimeValue::Rel(_)
        | RuntimeValue::Path(_) => return None,
        RuntimeValue::Bool(b) => CoreValue::Bool(*b),
        RuntimeValue::Integer(n) => CoreValue::I64(*n),
        RuntimeValue::Float(f) => CoreValue::F64(*f),
        RuntimeValue::String(s) => CoreValue::Str(s.clone()),
        _ => CoreValue::List(Vec::new()),
    })
}

/// Record a `(label, property) = value` lookup (any label when `label` is
/// empty). A no-op on the writer.
pub(crate) fn note_lookup(
    writer: &WriterSession,
    label: &str,
    property: &str,
    value: &RuntimeValue,
) {
    if !writer.is_concurrent_fork() {
        return;
    }
    if let Some(core) = lookup_core(value) {
        writer.note_concurrent_property(label, property, &core);
    }
}

/// Record every node bound under `alias` in `rows`.
pub(crate) fn note_bound_nodes(writer: &WriterSession, rows: &[Row], alias: &str) {
    if !writer.is_concurrent_fork() {
        return;
    }
    for row in rows {
        if let Some(RuntimeValue::Node(node)) = row.get(alias) {
            writer.note_concurrent_node(node.id);
        }
    }
}

/// One unbound MERGE node's materialised predicate.
pub(crate) struct MergeNodeKey<'a> {
    pub(crate) labels: &'a [String],
    pub(crate) properties: &'a BTreeMap<String, CoreValue>,
    pub(crate) explicit_id: Option<namidb_core::id::NodeId>,
}

/// Record the predicate of one unbound MERGE node: its `_id`, or the first
/// non-NULL property under its first label (a superset of the conjunctive
/// pattern). A key-less node (`MERGE (n:L)`) is a label scan: unsupported.
pub(crate) fn note_merge_node(writer: &WriterSession, key: MergeNodeKey<'_>) {
    if !writer.is_concurrent_fork() {
        return;
    }
    if let Some(id) = key.explicit_id {
        writer.note_concurrent_node(id);
        return;
    }
    let label = key.labels.first().map(String::as_str).unwrap_or("");
    match key.properties.iter().find(|(_, value)| !value.is_null()) {
        Some((property, value)) => writer.note_concurrent_property(label, property, value),
        None if key.properties.is_empty() => {
            writer.note_concurrent_unsupported("MERGE without a key property")
        }
        // Every key is NULL: the pattern matches nothing whatever the state.
        None => {}
    }
}

/// How one statement ran against a fork.
#[allow(
    clippy::large_enum_variant,
    reason = "one value per statement, moved once from the fork to the writer"
)]
pub enum ConcurrentRun {
    /// Executed: validate and apply `set`, then answer with `outcome`.
    Ready {
        outcome: WriteOutcome,
        set: namidb_storage::ConcurrentWriteSet,
    },
    /// The fork cannot decide this statement: run it pessimistically.
    /// `reason` is `"error"`, `"timeout"`, `"memory"` or what the fork
    /// reported it could not describe.
    Fallback { reason: String },
    /// A failure the pessimistic path would meet too (a cancel, the
    /// statement's own memory cap): answer it. Nothing was staged on the
    /// writer.
    Failed {
        error: ExecError,
        progress: WriteProgress,
    },
}

/// What a failed fork attempt means for the statement.
///
/// Only a cancel, and a stop by the statement's own memory cap, are final:
/// the writer would meet them too. A timeout of the optimistic attempt (its
/// deadline is a share of the statement's, spent before the writer was
/// held) and a stop by the shared pool or the process ceiling (other
/// statements, other forks among them, hold that memory) are decided by the
/// pessimistic run, which gets a fresh deadline and budget and runs alone
/// under the writer, as in 3.5.5. Other errors (a constraint, a runtime
/// error) are decided by the pessimistic run too, against the latest state.
/// `NAMIDB_CONCURRENT_WRITES_FINAL_LIMITS=1` makes every timeout and memory
/// stop final again (the earlier 3.6 behaviour).
fn fork_failure_reason(error: &ExecError) -> Option<&'static str> {
    use super::memory::QueryMemoryScope;
    let legacy = std::env::var("NAMIDB_CONCURRENT_WRITES_FINAL_LIMITS")
        .is_ok_and(|value| value.trim() == "1");
    match error {
        ExecError::Cancelled => None,
        ExecError::Timeout if legacy => None,
        ExecError::Timeout => Some("timeout"),
        ExecError::MemoryLimit(_) if legacy => None,
        ExecError::MemoryLimit(exceeded) => match exceeded.scope {
            QueryMemoryScope::Query => None,
            QueryMemoryScope::Shared | QueryMemoryScope::Process => Some("memory"),
        },
        _ => Some("error"),
    }
}

/// Run `plan` against `fork` (from [`WriterSession::fork_for_concurrent_write`])
/// and turn it into its write set. The caller scopes the memory budget and
/// the cancel flag; `deadline` bounds the apply.
pub async fn run_in_fork(
    plan: &LogicalPlan,
    fork: WriterSession,
    params: &Params,
    deadline: Option<Instant>,
) -> ConcurrentRun {
    run_in_fork_reporting(plan, fork, params, deadline).await.0
}

/// [`run_in_fork`], also returning how far the statement got when the fork
/// stopped on an error it hands to the writer (3.6 r3-write: a fork that ran
/// out of the statement's one deadline answers the timeout with it).
pub async fn run_in_fork_reporting(
    plan: &LogicalPlan,
    fork: WriterSession,
    params: &Params,
    deadline: Option<Instant>,
) -> (ConcurrentRun, Option<WriteProgress>) {
    // 3.6 c-write (FMW-7): route counters bumped by this attempt are
    // buffered with its write set and count only if the writer applies it.
    let deferred = std::sync::Arc::new(namidb_storage::deferred_counters::Deferred::default());
    // 3.8 W1: the plan run on a fork is the statement's `execute` phase.
    namidb_storage::op_timing::timed_phase(
        namidb_storage::op_timing::WritePhase::Execute,
        namidb_storage::deferred_counters::scope(
            deferred,
            run_in_fork_scoped(plan, fork, params, deadline),
        ),
    )
    .await
}

async fn run_in_fork_scoped(
    plan: &LogicalPlan,
    mut fork: WriterSession,
    params: &Params,
    deadline: Option<Instant>,
) -> (ConcurrentRun, Option<WriteProgress>) {
    let staged = execute_write_staged_reporting(plan, &mut fork, params, deadline).await;
    let outcome = match staged {
        Ok(outcome) => outcome,
        Err((error, progress)) => {
            if let Some(reason) = fork.concurrent_unsupported() {
                return (ConcurrentRun::Fallback { reason }, None);
            }
            return match fork_failure_reason(&error) {
                None => (ConcurrentRun::Failed { error, progress }, None),
                Some(reason) => (
                    ConcurrentRun::Fallback {
                        reason: reason.into(),
                    },
                    Some(progress),
                ),
            };
        }
    };
    let run = match fork.into_concurrent_write_set() {
        Ok(ForkOutcome::Ready(set)) => ConcurrentRun::Ready { outcome, set },
        Ok(ForkOutcome::Unsupported(reason)) => ConcurrentRun::Fallback { reason },
        Err(_) => ConcurrentRun::Fallback {
            reason: "error".into(),
        },
    };
    (run, None)
}

/// A statement executed against a fork, ready for the writer.
pub struct Prepared {
    pub outcome: WriteOutcome,
    pub set: namidb_storage::ConcurrentWriteSet,
}

static PREPARED_APPLIED: AtomicU64 = AtomicU64::new(0);
static PREPARED_LATE_CONFLICTS: AtomicU64 = AtomicU64::new(0);

/// `(applied, late_conflicts)`: prepared write sets applied on the writer,
/// and those that no longer validated when the writer applied them (the
/// statement then executed on the writer).
pub fn prepared_stats() -> (u64, u64) {
    (
        PREPARED_APPLIED.load(Ordering::Relaxed),
        PREPARED_LATE_CONFLICTS.load(Ordering::Relaxed),
    )
}

/// Stage one statement on the writer (the caller holds it): apply its
/// prepared write set when nothing it read has changed, else execute it the
/// pessimistic way, against the latest state. On `Err` the request may have
/// staged a prefix: roll it back as for any failed statement.
#[allow(clippy::result_large_err)] // cold failure path; the progress rides with the error
pub async fn stage_write_prepared(
    prepared: Option<Prepared>,
    plan: &LogicalPlan,
    writer: &mut WriterSession,
    params: &Params,
    deadline: Option<Instant>,
) -> Result<WriteOutcome, (ExecError, WriteProgress)> {
    if let Some(Prepared { outcome, set }) = prepared {
        // 3.8 W1: re-validating and staging a fork's write set under the
        // writer is the statement's `fork_apply` phase.
        let applying = Instant::now();
        let applied = writer.apply_concurrent_write_set(&set);
        namidb_storage::op_timing::add_phase(
            namidb_storage::op_timing::WritePhase::ForkApply,
            applying.elapsed(),
        );
        match applied {
            Ok(Ok(_)) => {
                PREPARED_APPLIED.fetch_add(1, Ordering::Relaxed);
                return Ok(outcome);
            }
            Ok(Err(conflict)) => {
                PREPARED_LATE_CONFLICTS.fetch_add(1, Ordering::Relaxed);
                if selftest_enabled() {
                    // Single-threaded: nothing can have conflicted.
                    return Err((
                        ExecError::Runtime(format!(
                            "concurrent write self-test conflicted ({})",
                            conflict.as_str()
                        )),
                        WriteProgress::of(&outcome),
                    ));
                }
            }
            Err(e) => return Err((ExecError::from(e), WriteProgress::of(&outcome))),
        }
    }
    // 3.8 W1: running the plan on the writer is the `stage` phase.
    namidb_storage::op_timing::timed_phase(
        namidb_storage::op_timing::WritePhase::Stage,
        execute_write_staged_reporting(plan, writer, params, deadline),
    )
    .await
}

/// `NAMIDB_CONCURRENT_WRITES_SELFTEST=1`: the library's auto-commit write
/// entry points run every eligible statement through a fork, its write set
/// and the validated apply (single-threaded, so it never conflicts). Off by
/// default; it exists to run the whole write test-suite through the
/// concurrent path and compare it with the direct one.
pub(crate) fn selftest_enabled() -> bool {
    std::env::var("NAMIDB_CONCURRENT_WRITES_SELFTEST").is_ok_and(|value| value == "1")
}

#[cfg(test)]
mod tests {
    use super::concurrent_plan_labels;

    /// 3.8: the walk visits each nested FOREACH body once (it visited each
    /// twice, 2^depth in all, and a write statement of 32 nested FOREACH
    /// clauses never finished).
    #[test]
    fn plan_labels_walk_nested_foreach_once() {
        let depth = 64;
        let src = format!(
            "CREATE (n:Outer) {}CREATE (:Inner){}",
            (0..depth)
                .map(|i| format!("FOREACH (x{i} IN [1] | "))
                .collect::<String>(),
            ")".repeat(depth)
        );
        let query = crate::parse(&src).expect("parses");
        let plan = crate::plan::lower::lower(&query).expect("lowers");
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let labels: Vec<String> = concurrent_plan_labels(&plan)
                .into_iter()
                .map(str::to_string)
                .collect();
            let _ = tx.send(labels);
        });
        let labels = rx
            .recv_timeout(std::time::Duration::from_secs(60))
            .expect("the walk finishes");
        assert_eq!(labels, ["Inner", "Outer"]);
    }
}
