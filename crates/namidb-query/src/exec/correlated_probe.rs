//! Correlated property lookups whose value the equality index cannot serve
//! (3.6).
//!
//! A `NodeByPropertyValue` over bound rows resolves String keys through the
//! batched index routes. Any other key (an integer, a float, a date) goes
//! through the scalar equality sidecar when storage can honour it, and
//! otherwise fell back to a scan of the whole label — once per bound row,
//! so a lookup driven by a few thousand rows read the label a few thousand
//! times. [`ProbeMemo`] keeps that fallback to one pass per statement
//! operator: the first declined value reads only the looked-up property of
//! every node of the label, every value is then answered from that map, and
//! only the matching nodes are loaded whole. Results are exactly the
//! per-row fallback's (the same Cypher equality decides every match).
//! `NAMIDB_CORRELATED_LOOKUP=0` restores the per-row scan.

use std::collections::HashMap;

use namidb_core::id::NodeId;
use namidb_storage::{NodeView, Snapshot};

use super::expr::is_equal;
use super::value::RuntimeValue;
use super::walker::ExecError;

/// The looked-up property of every node of the label, by equality key.
struct ScannedValues {
    /// Nodes whose stored value has an exact key.
    by_key: HashMap<String, Vec<(NodeId, RuntimeValue)>>,
    /// Nodes whose stored value has none (compared one by one).
    unkeyed: Vec<(NodeId, RuntimeValue)>,
}

/// Per-operator memo of the scan fallback. See the module docs.
#[derive(Default)]
pub(crate) struct ProbeMemo {
    scanned: Option<ScannedValues>,
    /// Storage declined the index route once: later values go straight to
    /// the scanned map, which answers every value exactly.
    declined: bool,
}

/// Key under which two values are Cypher-equal exactly when their keys are
/// equal; `None` for values compared pairwise instead (large or non-finite
/// numerics, lists, maps, bytes).
fn probe_key(value: &RuntimeValue) -> Option<String> {
    const EXACT: f64 = 9_007_199_254_740_992.0; // 2^53
    match value {
        RuntimeValue::String(s) => Some(format!("s{s}")),
        RuntimeValue::Bool(b) => Some(format!("b{b}")),
        RuntimeValue::Integer(i) if (*i as f64).abs() < EXACT => Some(format!("n{i}")),
        RuntimeValue::Float(f) if f.is_finite() && f.fract() == 0.0 && f.abs() < EXACT => {
            Some(format!("n{}", *f as i64))
        }
        RuntimeValue::Float(f) if f.is_finite() && f.fract() != 0.0 => {
            Some(format!("f{}", f.to_bits()))
        }
        RuntimeValue::Date(d) => Some(format!("D{d}")),
        RuntimeValue::DateTime(t) => Some(format!("T{t}")),
        _ => None,
    }
}

impl ProbeMemo {
    /// The nodes a correlated lookup of `value` binds: the first match only
    /// when `first_only` (a unique property). Same results as
    /// `lookup_node(s)_by_property_via_scan`; only the fallback differs.
    pub(crate) async fn lookup(
        &mut self,
        snapshot: &Snapshot<'_>,
        label: &str,
        property: &str,
        value: &RuntimeValue,
        first_only: bool,
    ) -> Result<Vec<NodeView>, ExecError> {
        use super::walker::{
            indexable_probe_value, lookup_node_by_property_via_scan,
            lookup_nodes_by_property_via_scan,
        };
        if !enabled() || matches!(value, RuntimeValue::String(_)) || value.is_null() {
            return if first_only {
                Ok(
                    lookup_node_by_property_via_scan(snapshot, label, property, value)
                        .await?
                        .into_iter()
                        .collect(),
                )
            } else {
                lookup_nodes_by_property_via_scan(snapshot, label, property, value).await
            };
        }
        if let Some(core) = indexable_probe_value(value).filter(|_| !self.declined) {
            if let Some(ids) = snapshot
                .indexed_node_ids_by_property_value(label, property, &core)
                .await?
            {
                let mut out = Vec::new();
                if label.is_empty() {
                    for id in ids {
                        if let Some(view) = snapshot.lookup_node_by_id(id).await? {
                            let matches = view.properties.get(property).is_some_and(|stored| {
                                is_equal(&RuntimeValue::from(stored.clone()), value)
                            });
                            if matches {
                                out.push(view);
                                if first_only {
                                    break;
                                }
                            }
                        }
                    }
                } else {
                    out = snapshot
                        .batch_lookup_nodes(label, &ids)
                        .await?
                        .into_iter()
                        .flatten()
                        .collect();
                    if first_only {
                        out.truncate(1);
                    }
                }
                return Ok(out);
            }
        }
        self.declined = true;
        let mut found = self.scan_matches(snapshot, label, property, value).await?;
        if first_only {
            found.truncate(1);
        }
        Ok(found)
    }

    /// Every node of `label` (every node when `label` is empty) whose
    /// `property` equals `value`, for a value the index route declined.
    pub(crate) async fn scan_matches(
        &mut self,
        snapshot: &Snapshot<'_>,
        label: &str,
        property: &str,
        value: &RuntimeValue,
    ) -> Result<Vec<NodeView>, ExecError> {
        if value.is_null() {
            return Ok(Vec::new());
        }
        if self.scanned.is_none() {
            self.scanned = Some(scan_values(snapshot, label, property).await?);
            crate::exec::plan_routes::record_correlated_scan_shared();
        }
        let scanned = self.scanned.as_ref().expect("scanned above");
        let mut ids: Vec<NodeId> = Vec::new();
        let unkeyed = scanned.unkeyed.iter();
        match probe_key(value) {
            // A keyed value equals only values under the same key: an
            // unkeyed stored value is a large or non-finite number or a
            // composite, never Cypher-equal to a keyed one.
            Some(key) => {
                for (id, stored) in scanned.by_key.get(&key).into_iter().flatten() {
                    if is_equal(stored, value) {
                        ids.push(*id);
                    }
                }
            }
            None => {
                let mut guard = crate::exec::limits::DeadlineProbe::new();
                for (id, stored) in scanned.by_key.values().flatten().chain(unkeyed) {
                    guard.tick()?;
                    if is_equal(stored, value) {
                        ids.push(*id);
                    }
                }
            }
        }
        if ids.is_empty() {
            return Ok(Vec::new());
        }
        if label.is_empty() {
            let mut out = Vec::with_capacity(ids.len());
            for id in ids {
                if let Some(view) = snapshot.lookup_node_by_id(id).await? {
                    out.push(view);
                }
            }
            return Ok(out);
        }
        Ok(snapshot
            .batch_lookup_nodes(label, &ids)
            .await?
            .into_iter()
            .flatten()
            .collect())
    }
}

async fn scan_values(
    snapshot: &Snapshot<'_>,
    label: &str,
    property: &str,
) -> Result<ScannedValues, ExecError> {
    let projection = [property.to_string()];
    let views = if label.is_empty() {
        snapshot
            .scan_all_nodes_with_predicates_and_projection(&[], Some(&projection))
            .await?
    } else {
        snapshot
            .scan_label_with_predicates_and_projection(label, &[], Some(&projection))
            .await?
    };
    let mut scanned = ScannedValues {
        by_key: HashMap::new(),
        unkeyed: Vec::new(),
    };
    let mut guard = crate::exec::limits::DeadlineProbe::new();
    // The map lives for the whole operator, beside its output: it counts
    // against the query's working-memory budget (a label larger than the
    // budget stops cleanly, as the hash join build it replaces did).
    let mut meter = super::memory::GrowthMeter::new();
    const ENTRY: usize = std::mem::size_of::<(NodeId, RuntimeValue)>();
    // A new key: its String, the map slot (key + Vec) and the Vec's buffer.
    const SLOT: usize = std::mem::size_of::<(String, Vec<(NodeId, RuntimeValue)>)>() + 16;
    for view in views {
        guard.tick()?;
        let Some(stored) = view.properties.get(property) else {
            continue;
        };
        let stored = RuntimeValue::from(stored.clone());
        if stored.is_null() {
            continue;
        }
        // Vec growth doubles: count each entry's slot twice, once for
        // itself and once for the spare capacity a doubling keeps.
        let mut bytes = 2 * ENTRY + super::memory::estimate_value_bytes(&stored);
        match probe_key(&stored) {
            Some(key) => match scanned.by_key.get_mut(&key) {
                Some(entries) => entries.push((view.id, stored)),
                None => {
                    bytes += SLOT + key.capacity();
                    scanned.by_key.insert(key, vec![(view.id, stored)]);
                }
            },
            None => scanned.unkeyed.push((view.id, stored)),
        }
        meter.add(bytes)?;
    }
    Ok(scanned)
}

/// Whether the memo replaces the per-row scan fallback.
pub(crate) fn enabled() -> bool {
    crate::exec::plan_routes::enabled(crate::exec::plan_routes::Route::CorrelatedLookup)
}
