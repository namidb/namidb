//! 3.6 fmw: concurrent auto-commit write statements.
//!
//! A write statement used to hold its namespace's writer from the first row
//! it read to its last staged mutation, so concurrent writers queued behind
//! one another. Here an eligible auto-commit statement (HTTP, or a Bolt RUN
//! outside an explicit transaction) instead:
//!
//! 1. takes the writer briefly to fork it — a private session over the
//!    committed and staged state, registered in the namespace's footprint
//!    log ([`namidb_storage::concurrent`]);
//! 2. releases the writer and executes against the fork, recording the
//!    predicates it reads and buffering its writes;
//! 3. retakes the writer, validates that nothing it read was written since
//!    the fork, and stages its writes through the ordinary chokepoints —
//!    then commits exactly as any statement (group commit or inline).
//!
//! A conflict re-runs the statement on a new fork (`NAMIDB_WRITE_CONFLICT_RETRIES`,
//! default 2) and then runs it the 3.5.5 way, holding the writer. So do DDL,
//! explicit transactions, plans outside the whitelist in
//! [`namidb_query::exec::concurrent`], statements that would need a label
//! scan to populate an index, and anything a fork reports it cannot
//! describe. `NAMIDB_CONCURRENT_WRITES=0` restores 3.5.5 exactly;
//! `NAMIDB_CONCURRENT_WRITES_MAX` (default 64) bounds the forks in flight per
//! namespace (beyond it statements wait for the writer, as before).

use std::future::Future;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Instant;

use namidb_query::exec::concurrent::{self as query, ConcurrentRun, Prepared};
use namidb_query::exec::ExecError;
use namidb_query::{LogicalPlan, Params, QueryMemoryBudget, WriteProgress};
use namidb_storage::{ConcurrentConflict, SnapshotCell, WriterSession};
use tokio::sync::OwnedMutexGuard;

fn env_usize(name: &str, default: usize) -> usize {
    std::env::var(name)
        .ok()
        .and_then(|value| value.trim().parse().ok())
        .unwrap_or(default)
}

/// `NAMIDB_CONCURRENT_WRITES` (default on; `0` = 3.5.5 single-writer
/// execution).
pub(crate) fn enabled() -> bool {
    std::env::var("NAMIDB_CONCURRENT_WRITES").map_or(true, |value| value.trim() != "0")
}

/// `NAMIDB_CONCURRENT_WRITES_MAX`: forks in flight per namespace (default
/// 64; `0` disables; 3.6.0-rc1 had 16). At 16, 32 small-MERGE clients sent a
/// third of their statements to the writer on admission, which made 32
/// clients slower than 16 and their p99 worse than 3.5.5.
pub(crate) fn max_in_flight() -> usize {
    env_usize("NAMIDB_CONCURRENT_WRITES_MAX", DEFAULT_MAX_IN_FLIGHT)
}

/// Default of [`max_in_flight`].
const DEFAULT_MAX_IN_FLIGHT: usize = 64;

/// `NAMIDB_WRITE_CONFLICT_RETRIES`: re-runs after a conflict before the
/// pessimistic path (default 2).
pub(crate) fn conflict_retries() -> usize {
    env_usize("NAMIDB_WRITE_CONFLICT_RETRIES", 2)
}

// ─── Counters ────────────────────────────────────────────────────────────

static RETRIES: AtomicU64 = AtomicU64::new(0);
static CONFLICT_KEY: AtomicU64 = AtomicU64::new(0);
static CONFLICT_EPOCH: AtomicU64 = AtomicU64::new(0);
static CONFLICT_LOG: AtomicU64 = AtomicU64::new(0);
static IN_FLIGHT: AtomicU64 = AtomicU64::new(0);
static GROUP_BATCHES: AtomicU64 = AtomicU64::new(0);
static GROUP_BATCH_MEMBERS: AtomicU64 = AtomicU64::new(0);
static GROUP_BATCH_MAX: AtomicU64 = AtomicU64::new(0);

/// Why a write statement ran the pessimistic way.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Fallback {
    /// The plan has an operator outside the whitelist.
    Plan,
    /// One of its labels needed a population scan in an earlier fork.
    IndexScan,
    /// `NAMIDB_CONCURRENT_WRITES_MAX` forks were already in flight.
    Admission,
    /// The fork reported a read it cannot describe.
    Unsupported,
    /// The fork failed (a constraint, a runtime error): the writer decides.
    Error,
    /// The write set did not fit the statement's memory budget.
    Budget,
    /// Every retry conflicted.
    Retries,
}

impl Fallback {
    pub(crate) const ALL: [Fallback; 7] = [
        Fallback::Plan,
        Fallback::IndexScan,
        Fallback::Admission,
        Fallback::Unsupported,
        Fallback::Error,
        Fallback::Budget,
        Fallback::Retries,
    ];

    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Fallback::Plan => "plan",
            Fallback::IndexScan => "index_scan",
            Fallback::Admission => "admission",
            Fallback::Unsupported => "unsupported",
            Fallback::Error => "error",
            Fallback::Budget => "budget",
            Fallback::Retries => "retries",
        }
    }
}

static FALLBACKS: [AtomicU64; 7] = [
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
];

fn note_fallback(reason: Fallback) {
    FALLBACKS[reason as usize].fetch_add(1, Ordering::Relaxed);
}

fn note_conflict(conflict: ConcurrentConflict) {
    match conflict {
        ConcurrentConflict::Key => &CONFLICT_KEY,
        ConcurrentConflict::Epoch => &CONFLICT_EPOCH,
        ConcurrentConflict::LogOverflow => &CONFLICT_LOG,
    }
    .fetch_add(1, Ordering::Relaxed);
}

/// Record one group commit that acknowledged `members` requests.
pub(crate) fn note_group_batch(members: u64) {
    if members == 0 {
        return;
    }
    GROUP_BATCHES.fetch_add(1, Ordering::Relaxed);
    GROUP_BATCH_MEMBERS.fetch_add(members, Ordering::Relaxed);
    GROUP_BATCH_MAX.fetch_max(members, Ordering::Relaxed);
}

/// Counter snapshot for `/metrics`.
pub(crate) struct ConcurrentWriteMetrics {
    /// Statements whose prepared write set the writer applied.
    pub(crate) optimistic: u64,
    /// Re-runs after a conflict.
    pub(crate) retries: u64,
    /// `(cause, count)` of conflicts found when the writer was retaken.
    pub(crate) conflicts: [(&'static str, u64); 3],
    /// Prepared write sets that no longer validated at the apply itself.
    pub(crate) late_conflicts: u64,
    /// `(reason, count)` of statements run the pessimistic way.
    pub(crate) fallbacks: Vec<(&'static str, u64)>,
    /// Statements executing against a fork right now.
    pub(crate) in_flight: u64,
    /// Group commits, requests they acknowledged, and the largest group.
    pub(crate) group_batches: u64,
    pub(crate) group_batch_members: u64,
    pub(crate) group_batch_max: u64,
}

pub(crate) fn metrics() -> ConcurrentWriteMetrics {
    let (applied, late_conflicts) = query::prepared_stats();
    ConcurrentWriteMetrics {
        optimistic: applied,
        retries: RETRIES.load(Ordering::Relaxed),
        conflicts: [
            ("key", CONFLICT_KEY.load(Ordering::Relaxed)),
            ("epoch", CONFLICT_EPOCH.load(Ordering::Relaxed)),
            ("log_overflow", CONFLICT_LOG.load(Ordering::Relaxed)),
        ],
        late_conflicts,
        fallbacks: Fallback::ALL
            .iter()
            .map(|reason| {
                (
                    reason.as_str(),
                    FALLBACKS[*reason as usize].load(Ordering::Relaxed),
                )
            })
            .collect(),
        in_flight: IN_FLIGHT.load(Ordering::Relaxed),
        group_batches: GROUP_BATCHES.load(Ordering::Relaxed),
        group_batch_members: GROUP_BATCH_MEMBERS.load(Ordering::Relaxed),
        group_batch_max: GROUP_BATCH_MAX.load(Ordering::Relaxed),
    }
}

struct InFlight;

impl InFlight {
    fn enter() -> Self {
        IN_FLIGHT.fetch_add(1, Ordering::Relaxed);
        InFlight
    }
}

impl Drop for InFlight {
    fn drop(&mut self) {
        IN_FLIGHT.fetch_sub(1, Ordering::Relaxed);
    }
}

// ─── The optimistic phase ────────────────────────────────────────────────

/// Where the optimistic phase left a statement.
pub(crate) enum Prephase {
    /// The writer is held again. With `prepared`, the statement executed on
    /// a fork and its write set validated a moment ago: stage it with
    /// [`query::stage_write_prepared`] (which re-validates and, on a late
    /// conflict, executes the statement on the writer instead). Without, run
    /// the statement the pessimistic way. `budget` is the statement's memory
    /// budget either way (the prepared one still holds its write set).
    Locked {
        writer: OwnedMutexGuard<WriterSession>,
        prepared: Option<Prepared>,
        budget: Option<Arc<QueryMemoryBudget>>,
    },
    /// The writer could not be retaken in time. Nothing was staged.
    Busy,
    /// The statement failed in a way the writer would too (timeout, cancel,
    /// memory). Nothing was staged.
    Failed {
        error: ExecError,
        progress: WriteProgress,
        budget: Option<Arc<QueryMemoryBudget>>,
    },
}

fn cancel_raised() -> bool {
    namidb_storage::cancel::current_cancel_flag().is_some_and(|flag| flag.load(Ordering::Acquire))
}

/// Run `plan` optimistically when it is eligible. Takes the held `writer`
/// and hands back the plan and parameters with the outcome. `relock` retakes
/// the writer (bounded; `None` when it timed out or the namespace was
/// retired); `new_budget` makes a fresh statement memory budget, one per
/// attempt so a re-run is not charged for the one before.
pub(crate) async fn prepare<R, F>(
    writer: OwnedMutexGuard<WriterSession>,
    plan: LogicalPlan,
    params: Params,
    deadline: Option<Instant>,
    snapshot: &SnapshotCell,
    new_budget: impl Fn() -> Option<Arc<QueryMemoryBudget>>,
    mut relock: R,
) -> (Prephase, LogicalPlan, Params)
where
    R: FnMut() -> F,
    F: Future<Output = Option<OwnedMutexGuard<WriterSession>>>,
{
    let max = max_in_flight();
    if !enabled() || max == 0 {
        let budget = new_budget();
        return (
            Prephase::Locked {
                writer,
                prepared: None,
                budget,
            },
            plan,
            params,
        );
    }
    if query::concurrent_ineligibility(&plan).is_some() {
        note_fallback(Fallback::Plan);
        let budget = new_budget();
        return (
            Prephase::Locked {
                writer,
                prepared: None,
                budget,
            },
            plan,
            params,
        );
    }
    let labels: Vec<String> = query::concurrent_plan_labels(&plan)
        .into_iter()
        .map(str::to_string)
        .collect();
    let retries = conflict_retries();
    let mut writer = writer;
    let mut plan = plan;
    let mut params = params;
    let mut attempt = 0usize;
    let reason = loop {
        let label_refs: Vec<&str> = labels.iter().map(String::as_str).collect();
        if writer.concurrent_log().needs_scan(&label_refs) {
            break Fallback::IndexScan;
        }
        if writer.concurrent_log().live_forks() >= max {
            break Fallback::Admission;
        }
        let fork = match writer.fork_for_concurrent_write() {
            Ok(fork) => fork,
            Err(_) => break Fallback::Error,
        };
        // The fork reads the objects of this manifest: keep them from the
        // janitor until it is done.
        let pin = snapshot.pin_version(writer.manifest_version());
        drop(writer);
        let budget = new_budget();
        let (returned_plan, returned_params, run) = {
            let _in_flight = InFlight::enter();
            crate::statement::run_write_off_runtime({
                let budget = budget.clone();
                async move {
                    let run = namidb_query::with_query_memory(
                        budget,
                        query::run_in_fork(&plan, fork, &params, deadline),
                    )
                    .await;
                    (plan, params, run)
                }
            })
            .await
        };
        drop(pin);
        plan = returned_plan;
        params = returned_params;
        let (outcome, set) = match run {
            ConcurrentRun::Ready { outcome, set } => (outcome, set),
            ConcurrentRun::Failed { error, progress } => {
                return (
                    Prephase::Failed {
                        error,
                        progress,
                        budget,
                    },
                    plan,
                    params,
                );
            }
            ConcurrentRun::Fallback { reason } => {
                let reason = if reason == "error" {
                    Fallback::Error
                } else {
                    Fallback::Unsupported
                };
                match relock().await {
                    Some(held) => writer = held,
                    None => return (Prephase::Busy, plan, params),
                }
                break reason;
            }
        };
        // The buffered write set is the statement's working memory too.
        let over_budget = budget
            .as_deref()
            .is_some_and(|budget| budget.charge(set.bytes()).is_err());
        if cancel_raised() {
            return (
                Prephase::Failed {
                    error: ExecError::Cancelled,
                    progress: WriteProgress::of(&outcome),
                    budget,
                },
                plan,
                params,
            );
        }
        match relock().await {
            Some(held) => writer = held,
            None => return (Prephase::Busy, plan, params),
        }
        if over_budget {
            break Fallback::Budget;
        }
        match writer.validate_concurrent_write_set(&set) {
            Ok(()) => {
                return (
                    Prephase::Locked {
                        writer,
                        prepared: Some(Prepared { outcome, set }),
                        budget,
                    },
                    plan,
                    params,
                );
            }
            Err(conflict) => {
                note_conflict(conflict);
                drop(set);
                if attempt >= retries {
                    break Fallback::Retries;
                }
                attempt += 1;
                RETRIES.fetch_add(1, Ordering::Relaxed);
            }
        }
    };
    note_fallback(reason);
    let budget = new_budget();
    (
        Prephase::Locked {
            writer,
            prepared: None,
            budget,
        },
        plan,
        params,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fallback_reasons_index_their_counters() {
        for (index, reason) in Fallback::ALL.iter().enumerate() {
            assert_eq!(*reason as usize, index);
        }
        assert_eq!(Fallback::ALL.len(), FALLBACKS.len());
    }

    use std::collections::BTreeMap;

    use namidb_core::id::{NamespaceId, NodeId};
    use namidb_core::schema::{DataType, LabelDef, PropertyDef, SchemaBuilder};
    use namidb_core::value::Value as CoreValue;
    use namidb_query::cost::StatsCatalog;
    use namidb_query::RuntimeValue;
    use namidb_storage::{NamespacePaths, NodeWriteRecord};
    use object_store::memory::InMemory;
    use object_store::ObjectStore;

    const MERGE_INC: &str =
        "MERGE (i:Item {k: $k}) ON CREATE SET i.n = 1 ON MATCH SET i.n = i.n + 1";
    const SET_INC: &str = "MATCH (i:Item {k: $k}) SET i.n = i.n + 1";
    const CREATE_DOC: &str = "CREATE (:Doc {key: $key, by: $task})";
    const UNWIND_DOCS: &str = "UNWIND $keys AS key CREATE (:Doc {key: key, by: $task})";

    fn paths(name: &str) -> NamespacePaths {
        NamespacePaths::new("tenants", NamespaceId::new(name).unwrap())
    }

    async fn open(store: Arc<dyn ObjectStore>, name: &str) -> WriterSession {
        let mut writer = WriterSession::open(store, paths(name)).await.unwrap();
        let schema = SchemaBuilder::new()
            .label(LabelDef {
                name: "Item".into(),
                properties: vec![
                    PropertyDef::new("k", DataType::Utf8, false)
                        .unwrap()
                        .with_unique(true),
                    PropertyDef::new("n", DataType::Int64, true).unwrap(),
                ],
            })
            .unwrap()
            .label(LabelDef {
                name: "Doc".into(),
                properties: vec![
                    PropertyDef::new("key", DataType::Utf8, false)
                        .unwrap()
                        .with_unique(true),
                    PropertyDef::new("by", DataType::Int64, true).unwrap(),
                ],
            })
            .unwrap()
            .build();
        writer
            .upsert_node(
                "Item",
                NodeId::new(),
                &NodeWriteRecord {
                    properties: BTreeMap::from([
                        ("k".into(), CoreValue::Str("seed".into())),
                        ("n".into(), CoreValue::I64(0)),
                    ]),
                    schema_version: 1,
                    ..Default::default()
                },
            )
            .unwrap();
        writer.commit_batch().await.unwrap();
        writer.flush(schema).await.unwrap();
        writer
    }

    fn plan_for(writer: &WriterSession, text: &str) -> LogicalPlan {
        let snapshot = writer.snapshot();
        let catalog = StatsCatalog::from_manifest(&snapshot.manifest().manifest);
        drop(snapshot);
        namidb_query::plan(&namidb_query::parse(text).unwrap(), &catalog).unwrap()
    }

    /// `(Item k -> n, Doc key -> by)`.
    async fn state(writer: &WriterSession) -> (BTreeMap<String, i64>, BTreeMap<String, i64>) {
        let snapshot = writer.snapshot();
        let mut items = BTreeMap::new();
        for node in snapshot.scan_label("Item").await.unwrap() {
            let (Some(CoreValue::Str(k)), Some(CoreValue::I64(n))) =
                (node.properties.get("k"), node.properties.get("n"))
            else {
                panic!("malformed item {:?}", node.properties);
            };
            assert!(items.insert(k.clone(), *n).is_none(), "duplicate item {k}");
        }
        let mut docs = BTreeMap::new();
        for node in snapshot.scan_label("Doc").await.unwrap() {
            let (Some(CoreValue::Str(key)), Some(CoreValue::I64(by))) =
                (node.properties.get("key"), node.properties.get("by"))
            else {
                panic!("malformed doc {:?}", node.properties);
            };
            assert!(
                docs.insert(key.clone(), *by).is_none(),
                "duplicate doc {key}"
            );
        }
        (items, docs)
    }

    struct Committed {
        text: &'static str,
        params: Params,
        increments: u64,
        optimistic: bool,
        outcome: (u64, u64),
        /// The counter's value right after this commit (counter statements).
        after: Option<i64>,
    }

    async fn counter(writer: &WriterSession, params: &Params) -> Option<i64> {
        let Some(RuntimeValue::String(k)) = params.get("k") else {
            return None;
        };
        let snapshot = writer.snapshot();
        snapshot
            .scan_label("Item")
            .await
            .unwrap()
            .into_iter()
            .find(|node| node.properties.get("k") == Some(&CoreValue::Str(k.clone())))
            .and_then(|node| match node.properties.get("n") {
                Some(CoreValue::I64(n)) => Some(*n),
                _ => None,
            })
    }

    /// Many concurrent writers over overlapping keys through the real
    /// optimistic phase: the final state equals a serial replay of the
    /// acknowledged statements in commit order, no unique key is held twice,
    /// no increment is lost, and every acknowledged write is back after a
    /// reopen.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn concurrent_writers_match_a_serial_replay_in_commit_order() {
        if !enabled() {
            // `NAMIDB_CONCURRENT_WRITES=0`: there is nothing concurrent to test.
            return;
        }
        let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let writer = open(Arc::clone(&store), "fmw-stress").await;
        let snapshot = Arc::new(SnapshotCell::new(writer.owned_snapshot()));
        let plans = Arc::new(
            [MERGE_INC, SET_INC, CREATE_DOC, UNWIND_DOCS]
                .into_iter()
                .map(|text| (text, plan_for(&writer, text)))
                .collect::<BTreeMap<_, _>>(),
        );
        let writer = Arc::new(tokio::sync::Mutex::new(writer));
        let log = Arc::new(std::sync::Mutex::new(Vec::<Committed>::new()));
        let before = metrics();
        let tasks = 8u64;
        let rounds = 40u64;
        let mut handles = Vec::new();
        for task in 0..tasks {
            let (writer, snapshot, plans, log) = (
                Arc::clone(&writer),
                Arc::clone(&snapshot),
                Arc::clone(&plans),
                Arc::clone(&log),
            );
            handles.push(tokio::spawn(async move {
                let mut seed = 0x9e37_79b9_7f4a_7c15u64 ^ (task + 1).wrapping_mul(0x2545_f491);
                let mut next = move || {
                    seed ^= seed << 13;
                    seed ^= seed >> 7;
                    seed ^= seed << 17;
                    seed
                };
                for round in 0..rounds {
                    let pick = next() % 10;
                    let mut params = Params::new();
                    let text = match pick {
                        0..=3 => {
                            params.insert(
                                "k".into(),
                                RuntimeValue::String(format!("k{}", next() % 4)),
                            );
                            MERGE_INC
                        }
                        4..=5 => {
                            params.insert(
                                "k".into(),
                                RuntimeValue::String(format!("k{}", next() % 5)),
                            );
                            SET_INC
                        }
                        6..=8 => {
                            // A small key space: some creates collide.
                            params.insert(
                                "key".into(),
                                RuntimeValue::String(format!("d{}", next() % 60)),
                            );
                            CREATE_DOC
                        }
                        _ => {
                            let keys = (0..20)
                                .map(|i| RuntimeValue::String(format!("t{task}-{round}-{i}")))
                                .collect();
                            params.insert("keys".into(), RuntimeValue::List(keys));
                            UNWIND_DOCS
                        }
                    };
                    params.insert("task".into(), RuntimeValue::Integer(task as i64));
                    let plan = plans[text].clone();
                    let held = Arc::clone(&writer).lock_owned().await;
                    let relock_writer = Arc::clone(&writer);
                    let (prephase, plan, params) = prepare(
                        held,
                        plan,
                        params,
                        None,
                        &snapshot,
                        || None,
                        || {
                            let writer = Arc::clone(&relock_writer);
                            async move { Some(writer.lock_owned().await) }
                        },
                    )
                    .await;
                    let Prephase::Locked {
                        mut writer,
                        prepared,
                        ..
                    } = prephase
                    else {
                        panic!("the optimistic phase cannot fail here");
                    };
                    let optimistic = prepared.is_some();
                    match query::stage_write_prepared(prepared, &plan, &mut writer, &params, None)
                        .await
                    {
                        Ok(outcome) => {
                            writer.commit_batch().await.unwrap();
                            snapshot.store(writer.owned_snapshot());
                            let after = counter(&writer, &params).await;
                            // Acknowledged, in commit order (still held).
                            log.lock().unwrap().push(Committed {
                                text,
                                params,
                                increments: match text {
                                    MERGE_INC => 1,
                                    SET_INC => outcome.properties_set,
                                    _ => 0,
                                },
                                optimistic,
                                outcome: (outcome.nodes_created, outcome.properties_set),
                                after,
                            });
                        }
                        Err((error, _)) => {
                            writer.discard_batch();
                            assert_eq!(text, CREATE_DOC, "{error}");
                            assert!(matches!(error, ExecError::Constraint(_)), "{error}");
                        }
                    }
                }
            }));
        }
        for handle in handles {
            handle.await.unwrap();
        }
        let after = metrics();
        let writer = Arc::try_unwrap(writer).ok().unwrap().into_inner();
        let (items, docs) = state(&writer).await;

        // Serial replay in commit order, the pessimistic way.
        let log = std::mem::take(&mut *log.lock().unwrap());
        let mut replay = open(Arc::new(InMemory::new()), "fmw-replay").await;
        let mut increments = 0;
        for (index, committed) in log.iter().enumerate() {
            let plan = plan_for(&replay, committed.text);
            let outcome = namidb_query::execute_write(&plan, &mut replay, &committed.params)
                .await
                .unwrap_or_else(|e| panic!("replay of {} failed: {e}", committed.text));
            assert_eq!(
                (
                    outcome.nodes_created,
                    outcome.properties_set,
                    counter(&replay, &committed.params).await
                ),
                (committed.outcome.0, committed.outcome.1, committed.after),
                "commit #{index} ({}, {:?}, optimistic: {}) differs from its serial replay",
                committed.text,
                committed.params,
                committed.optimistic,
            );
            increments += committed.increments;
        }
        assert_eq!(state(&replay).await, (items.clone(), docs.clone()));
        // No lost update: every acknowledged increment is in the counters.
        assert_eq!(items.values().sum::<i64>() as u64, increments);

        // Every acknowledged write is durable: reopen from the WAL/manifest.
        // Prune the process-wide caches first, as the registry does before
        // it reopens a namespace: a memory-pressure pass from a concurrently
        // running test can advance the old session's node generation past
        // the manifest version the reopened session starts from.
        drop(writer);
        namidb_storage::prune_shared_caches(&paths("fmw-stress"));
        let reopened = WriterSession::open(store, paths("fmw-stress"))
            .await
            .unwrap();
        assert_eq!(state(&reopened).await, (items, docs));
        assert!(
            after.optimistic > before.optimistic,
            "no statement ran optimistically"
        );
        eprintln!(
            "fmw stress: {} commits, optimistic +{}, retries +{}, conflicts {:?} -> {:?}, \
             fallbacks {:?}",
            log.len(),
            after.optimistic - before.optimistic,
            after.retries - before.retries,
            before.conflicts,
            after.conflicts,
            after.fallbacks,
        );
    }

    #[test]
    fn group_batches_track_mean_and_max() {
        let before = metrics();
        note_group_batch(3);
        note_group_batch(0);
        let after = metrics();
        assert_eq!(after.group_batches - before.group_batches, 1);
        assert_eq!(after.group_batch_members - before.group_batch_members, 3);
        assert!(after.group_batch_max >= 3);
    }
}
