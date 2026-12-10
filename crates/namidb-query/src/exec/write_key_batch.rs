//! Batched point lookups by non-String keys inside a write (3.6 gate r3,
//! FIELD2-2 / F5).
//!
//! A correlated `MATCH (n:L {k: row.k})` inside a write statement resolves
//! a String key for the whole input at once: one probe pass over the
//! equality sidecars, then one batched node read. Every other key type (an
//! integer, a float, a boolean, a date) was resolved one input row at a
//! time: a unique-index probe, then a point read of the candidate. After a
//! flush that point read is one serial ranged GET per row, and an integer
//! unique probe a concurrent-write fork could not answer gave the fork up
//! (`unsupported`, then `index_scan` for later statements).
//!
//! Here the non-String keys of one operator take the String route:
//!
//! - without a transactional overlay (no staged node mutation, no RYOW
//!   routing) the committed equality sidecars answer every distinct value in
//!   one batched multi-value lookup ([`ProbeMemo::prefetch`], the read
//!   path's correlated batch), and the matches come back in one batched node
//!   read;
//! - with one, the writer's unique index is seeded for the whole batch first
//!   (`prime_unique_keys`, as a batched `MERGE` does), every row's probe is
//!   then an in-memory hit, and the candidates are confirmed with one
//!   batched node read.
//!
//! Results are exactly the per-row route's: the same Cypher equality
//! confirms every candidate, a unique lookup keeps the same winner (highest
//! LSN, then lowest id), and any value the batch cannot answer (no
//! complete sidecar, too many postings, an integer past 2^53, a list) is
//! left to the per-row route. `NAMIDB_WRITE_KEY_BATCH=0` restores the
//! per-row route for every non-String key.

use std::collections::{BTreeSet, HashMap};

use namidb_core::id::NodeId;
use namidb_core::value::Value as CoreValue;
use namidb_storage::{NodeView, Snapshot, UniqueProbe, WriterSession};

use super::correlated_probe::{probe_key, ProbeMemo};

/// 3.8 W2: see `correlated_probe` (`NAMIDB_CORRELATED_SINGLE_HYDRATION`).
#[doc(hidden)]
pub use super::correlated_probe::set_single_hydration_for_tests;
use super::expr::is_equal;
use super::value::RuntimeValue;
use super::walker::ExecError;
use crate::parser::Expression;

thread_local! {
    static TEST_OVERRIDE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Override [`enabled`] on the CURRENT thread (`None` restores the process
/// setting). For differential tests on a current-thread runtime.
#[doc(hidden)]
pub fn set_enabled_for_tests(on: Option<bool>) {
    TEST_OVERRIDE.with(|cell| cell.set(on));
}

/// `NAMIDB_WRITE_KEY_BATCH` (default on).
pub(crate) fn enabled() -> bool {
    if let Some(on) = TEST_OVERRIDE.with(std::cell::Cell::get) {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(
            std::env::var("NAMIDB_WRITE_KEY_BATCH").as_deref(),
            Ok("0" | "false" | "off")
        )
    })
}

static BATCHES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static VALUES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// `(batches, values answered)` of the non-String write lookup batch.
pub fn stats() -> (u64, u64) {
    use std::sync::atomic::Ordering::Relaxed;
    (BATCHES.load(Relaxed), VALUES.load(Relaxed))
}

fn note(values: usize) {
    use std::sync::atomic::Ordering::Relaxed;
    BATCHES.fetch_add(1, Relaxed);
    VALUES.fetch_add(values as u64, Relaxed);
}

/// A value this batch handles: not a String (those have their own batch),
/// not null (matches nothing), and with an exact equality-class key.
fn batchable(value: &RuntimeValue) -> Option<String> {
    if matches!(value, RuntimeValue::String(_)) || value.is_null() {
        return None;
    }
    probe_key(value)
}

/// The answers of one operator's batch, by equality-class key. A value
/// without an entry takes the per-row route.
#[derive(Default)]
pub(crate) struct UniqueAnswers {
    by_key: HashMap<String, Option<NodeView>>,
}

impl UniqueAnswers {
    /// The node a unique lookup of `value` binds, or `None` when the batch
    /// did not answer it (the caller asks the per-row route).
    pub(crate) fn get(&self, value: &RuntimeValue) -> Option<Option<NodeView>> {
        self.by_key.get(&batchable(value)?).cloned()
    }
}

/// The per-row route's winner among `views` (all Cypher-equal to the
/// looked-up value): the highest LSN, then the lowest id.
fn winner<'v>(views: impl Iterator<Item = &'v NodeView>) -> Option<NodeView> {
    let mut best: Option<&NodeView> = None;
    for view in views {
        let replace = best.is_none_or(|current| {
            view.lsn > current.lsn || (view.lsn == current.lsn && view.id < current.id)
        });
        if replace {
            best = Some(view);
        }
    }
    best.cloned()
}

/// Resolve the non-String values of a declared-unique `(label, property)`
/// lookup inside a write. `use_transactional` and `snapshot` are the
/// operator's own (see `snapshot_for_write_read`).
#[allow(clippy::too_many_arguments)]
pub(crate) async fn resolve_unique<'v>(
    writer: &WriterSession,
    snapshot: &Snapshot<'_>,
    label: &str,
    property: &str,
    value_expr: &Expression,
    use_transactional: bool,
    values: impl Iterator<Item = &'v RuntimeValue>,
) -> Result<UniqueAnswers, ExecError> {
    let mut answers = UniqueAnswers::default();
    if !enabled() || label.is_empty() {
        return Ok(answers);
    }
    let declared_unique = writer.schema().label(label).is_some_and(|def| {
        def.properties
            .iter()
            .any(|prop| prop.name == property && prop.unique)
    });
    if !declared_unique {
        return Ok(answers);
    }
    // One representative per equality class: `1` and `1.0` bind the same
    // node on the per-row route (both probe both strict variants).
    let mut distinct: Vec<(String, &RuntimeValue)> = Vec::new();
    let mut seen = std::collections::HashSet::new();
    for value in values {
        if let Some(key) = batchable(value) {
            if seen.insert(key.clone()) {
                distinct.push((key, value));
            }
        }
    }
    // A lone value gains nothing over the per-row route.
    if distinct.len() < 2 {
        return Ok(answers);
    }

    if !use_transactional {
        let mut memo = ProbeMemo::default();
        let prefetched = memo
            .prefetch(
                snapshot,
                label,
                property,
                distinct.iter().map(|(_, value)| *value),
            )
            .await?;
        for (key, value) in &distinct {
            if let Some(views) = prefetched.matches(value, false) {
                answers.by_key.insert(key.clone(), winner(views.iter()));
            }
        }
        note(answers.by_key.len());
        return Ok(answers);
    }

    // 3.8 W1: the `resolve` phase (the other branch's prefetch times
    // itself).
    let _resolve = namidb_storage::op_timing::PhaseTimer::start(
        namidb_storage::op_timing::WritePhase::Resolve,
    );
    // RYOW: seed the writer's unique index for the whole batch (one batched
    // sidecar probe, the staged overlay applied on top), so each row's
    // probe below is an index hit rather than a point seed or a label scan.
    let mut cores: Vec<(String, &RuntimeValue, CoreValue)> = Vec::with_capacity(distinct.len());
    for (key, value) in distinct {
        if let Ok(core) = super::writer::runtime_to_core(value, value_expr) {
            cores.push((key, value, core));
        }
    }
    let tuples: Vec<Vec<CoreValue>> = cores
        .iter()
        .map(|(_, _, core)| vec![core.clone()])
        .collect();
    let names = vec![property.to_string()];
    writer
        .prime_unique_keys(label, &names, &tuples)
        .await
        .map_err(ExecError::from)?;
    let mut candidates: Vec<(String, &RuntimeValue, Vec<NodeId>)> = Vec::with_capacity(cores.len());
    'values: for (key, value, core) in cores {
        let tuple = vec![(property.to_string(), core)];
        let Some(variants) = super::writer::merge_unique_probe_variants(&tuple) else {
            continue;
        };
        let mut ids = Vec::new();
        for variant in variants {
            let refs: Vec<(&str, &CoreValue)> = variant
                .iter()
                .map(|(name, value)| (name.as_str(), value))
                .collect();
            match writer
                .unique_probe(label, &refs, None)
                .await
                .map_err(ExecError::from)?
            {
                UniqueProbe::Conflict(id) => ids.push(id),
                UniqueProbe::NoConflict => {}
                // The per-row route's scan answers this value.
                UniqueProbe::Unindexable => continue 'values,
            }
        }
        candidates.push((key, value, ids));
    }
    let ids: Vec<NodeId> = candidates
        .iter()
        .flat_map(|(_, _, ids)| ids.iter().copied())
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    let views: HashMap<NodeId, NodeView> = if ids.is_empty() {
        HashMap::new()
    } else {
        let resolved = snapshot
            .batch_lookup_nodes(label, &ids)
            .await
            .map_err(ExecError::from)?;
        ids.into_iter()
            .zip(resolved)
            .filter_map(|(id, view)| view.map(|view| (id, view)))
            .collect()
    };
    for (key, value, ids) in candidates {
        let confirmed = ids.iter().filter_map(|id| views.get(id)).filter(|view| {
            view.properties
                .get(property)
                .is_some_and(|stored| is_equal(&RuntimeValue::from(stored.clone()), value))
        });
        answers.by_key.insert(key, winner(confirmed));
    }
    note(answers.by_key.len());
    Ok(answers)
}

/// The matches of a NON-unique (`indexed`) lookup's non-String values,
/// resolved in one batch when the snapshot has no transactional overlay.
/// `None` per value the batch did not answer.
pub(crate) struct MultiAnswers {
    prefetched: Option<super::correlated_probe::Prefetched>,
}

impl MultiAnswers {
    pub(crate) fn get(&self, value: &RuntimeValue) -> Option<Vec<NodeView>> {
        batchable(value)?;
        self.prefetched.as_ref()?.matches(value, false)
    }
}

/// See [`MultiAnswers`].
pub(crate) async fn resolve_multi<'v>(
    snapshot: &Snapshot<'_>,
    label: &str,
    property: &str,
    use_transactional: bool,
    values: impl Iterator<Item = &'v RuntimeValue>,
) -> Result<MultiAnswers, ExecError> {
    if !enabled() || label.is_empty() || use_transactional {
        return Ok(MultiAnswers { prefetched: None });
    }
    let values: Vec<&RuntimeValue> = values.filter(|value| batchable(value).is_some()).collect();
    if values.len() < 2 {
        return Ok(MultiAnswers { prefetched: None });
    }
    let mut memo = ProbeMemo::default();
    let prefetched = memo
        .prefetch(snapshot, label, property, values.into_iter())
        .await?;
    note(prefetched.answered_len());
    Ok(MultiAnswers {
        prefetched: Some(prefetched),
    })
}
