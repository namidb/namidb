//! Node `MERGE` lookup without a covering unique key (3.6 fddl, field item
//! F8).
//!
//! `MERGE (n:L {k: v})` decides match-or-create from the pattern. With a
//! unique constraint on the key the writer answers it from its transactional
//! unique index, and a `CREATE INDEX` String key from its postings (both in
//! `writer.rs`). Every other pattern used to materialise the whole label —
//! every node with every property — once per MERGE row, so on a label of any
//! size the statement ran out of its memory budget or its deadline: in
//! practice MERGE needed a unique constraint.
//!
//! This lookup answers those patterns with bounded work:
//!
//! 1. a property index on one of the pattern's keys (any indexable type
//!    whose physical equality is Cypher equality: String, Bool, Date,
//!    DateTime, Bytes) gives the candidate ids;
//! 2. otherwise one label scan that reads only the pattern's key columns, with
//!    the key equalities pushed to storage (row-group pruning and per-row
//!    filtering), returns only the matching ids.
//!
//! The candidates are then read in one batch and the caller applies the full
//! pattern (labels and every property) as before, so the answer is the one
//! the whole-label scan gave. The lookups run on the writer's read-your-own-
//! writes overlay, so a node created by an earlier row of the same statement
//! is matched. Under the writer lock nothing else changes the label while the
//! statement runs, so match-or-create is race-free within the statement.
//! Without a constraint the engine does not prevent duplicates created by
//! other means (plain `CREATE`, or a MERGE on a different key); as in
//! openCypher every matching node is matched and each gets `ON MATCH SET`.
//!
//! `NAMIDB_MERGE_UNKEYED_LOOKUP=0` restores the whole-label scan (3.5.5).

use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;

use namidb_core::id::NodeId;
use namidb_core::value::Value as CoreValue;
use namidb_storage::sst::predicates::ScanPredicate;
use namidb_storage::sst::stats::StatScalar;
use namidb_storage::{NodeView, Snapshot};

use super::runtime_values_equal;
use crate::exec::value::RuntimeValue;
use crate::exec::walker::ExecError;

static INDEX: AtomicU64 = AtomicU64::new(0);
static PUSHDOWN_SCAN: AtomicU64 = AtomicU64::new(0);
static PROJECTED_SCAN: AtomicU64 = AtomicU64::new(0);
static FULL_SCAN: AtomicU64 = AtomicU64::new(0);

/// Routes taken by node MERGE lookups that no unique key covers.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MergeLookupStats {
    /// Candidates from a property index.
    pub index: u64,
    /// Key-column label scan with pushed equalities.
    pub pushdown_scan: u64,
    /// Key-column label scan, equality applied after the read (no key value
    /// could be pushed).
    pub projected_scan: u64,
    /// Whole-label scan (knob off, an unlabelled or property-less pattern, or
    /// a null key value).
    pub full_scan: u64,
}

/// Process-wide [`MergeLookupStats`] (metrics).
pub fn merge_lookup_stats() -> MergeLookupStats {
    MergeLookupStats {
        index: INDEX.load(Ordering::Relaxed),
        pushdown_scan: PUSHDOWN_SCAN.load(Ordering::Relaxed),
        projected_scan: PROJECTED_SCAN.load(Ordering::Relaxed),
        full_scan: FULL_SCAN.load(Ordering::Relaxed),
    }
}

fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(
            std::env::var("NAMIDB_MERGE_UNKEYED_LOOKUP")
                .map(|value| value.trim().to_ascii_lowercase())
                .as_deref(),
            Ok("0" | "false" | "off" | "no")
        )
    })
}

/// The caller fell back to the whole-label scan.
pub(super) fn note_full_scan() {
    namidb_storage::deferred_counters::add(&FULL_SCAN, 1);
}

/// A storage-index probe for a value whose physical equality is Cypher
/// equality. Numbers are excluded: Cypher matches `1` and `1.0`, a posting
/// keyed by one physical type does not.
fn index_probe_value(value: &RuntimeValue) -> Option<CoreValue> {
    match value {
        RuntimeValue::String(s) => Some(CoreValue::Str(s.clone())),
        RuntimeValue::Bool(b) => Some(CoreValue::Bool(*b)),
        RuntimeValue::Date(d) => Some(CoreValue::Date(*d)),
        RuntimeValue::DateTime(m) => Some(CoreValue::DateTime(*m)),
        RuntimeValue::Bytes(b) => Some(CoreValue::Bytes(b.clone())),
        _ => None,
    }
}

/// An equality storage can push into the scan. Storage compares integers and
/// floats across types the way Cypher does; NaN equals nothing.
fn pushed_equality(column: &str, value: &RuntimeValue) -> Option<ScanPredicate> {
    let value = match value {
        RuntimeValue::String(s) => StatScalar::Utf8(s.clone()),
        RuntimeValue::Bool(b) => StatScalar::Bool(*b),
        RuntimeValue::Integer(n) => StatScalar::Int64(*n),
        RuntimeValue::Float(f) if !f.is_nan() => StatScalar::Float64(*f),
        _ => return None,
    };
    Some(ScanPredicate::Eq {
        column: column.to_string(),
        value,
    })
}

/// Candidate nodes (full views, in id order) for a node MERGE on `label`
/// whose `expected` properties no unique key covers. A superset of the
/// matches: the caller applies the complete pattern. `None` means this
/// lookup does not apply and the caller keeps the whole-label scan.
pub(super) async fn unkeyed_merge_candidates(
    snap: &Snapshot<'_>,
    label: &str,
    expected: &BTreeMap<String, RuntimeValue>,
) -> Result<Option<Vec<NodeView>>, ExecError> {
    if !enabled()
        || label.is_empty()
        || expected.is_empty()
        // A null key round-trips through MERGE as a stored value; keep the
        // exact legacy comparison for it.
        || expected.values().any(RuntimeValue::is_null)
    {
        return Ok(None);
    }

    // 1. A property index on one of the keys.
    for (property, value) in expected {
        let Some(probe) = index_probe_value(value) else {
            continue;
        };
        if let Some(ids) = snap
            .indexed_node_ids_by_property_value(label, property, &probe)
            .await
            .map_err(ExecError::from)?
        {
            namidb_storage::deferred_counters::add(&INDEX, 1);
            let ids: BTreeSet<NodeId> = ids.into_iter().collect();
            return hydrate(snap, label, ids).await.map(Some);
        }
    }

    // 2. A label scan of the key columns only, equalities pushed down.
    let projection: Vec<String> = expected.keys().cloned().collect();
    let predicates: Vec<ScanPredicate> = expected
        .iter()
        .filter_map(|(property, value)| pushed_equality(property, value))
        .collect();
    if predicates.is_empty() {
        namidb_storage::deferred_counters::add(&PROJECTED_SCAN, 1);
    } else {
        namidb_storage::deferred_counters::add(&PUSHDOWN_SCAN, 1);
    }
    let views = snap
        .scan_label_with_predicates_and_projection(label, &predicates, Some(&projection))
        .await
        .map_err(ExecError::from)?;
    let ids: BTreeSet<NodeId> = views
        .into_iter()
        .filter(|view| {
            expected.iter().all(|(property, value)| {
                view.properties.get(property).is_some_and(|stored| {
                    runtime_values_equal(&RuntimeValue::from(stored.clone()), value)
                })
            })
        })
        .map(|view| view.id)
        .collect();
    hydrate(snap, label, ids).await.map(Some)
}

/// Read the candidates' full views in one batch, in id order.
async fn hydrate(
    snap: &Snapshot<'_>,
    label: &str,
    ids: BTreeSet<NodeId>,
) -> Result<Vec<NodeView>, ExecError> {
    if ids.is_empty() {
        return Ok(Vec::new());
    }
    let ids: Vec<NodeId> = ids.into_iter().collect();
    Ok(snap
        .batch_lookup_nodes(label, &ids)
        .await
        .map_err(ExecError::from)?
        .into_iter()
        .flatten()
        .collect())
}
