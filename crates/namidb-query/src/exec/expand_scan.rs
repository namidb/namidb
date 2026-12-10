//! 3.6 c-plan: resolve a large single-hop Expand's endpoints from one
//! projected scan of their label.
//!
//! A single hop that reads a few properties of its labelled endpoints
//! (`MATCH (a:A)-[:R]->(b:B) WHERE b.k = a.k RETURN count(*)`) resolves them
//! window by window with `batch_lookup_nodes`, which decodes each endpoint's
//! WHOLE row (every column, long text and vectors included) to keep the few
//! properties the statement reads. When the hop visits most of the label,
//! reading only those columns of the whole label once is far less work.
//!
//! [`ScanTargetsPlan`] decides it from what the hop has already done: once
//! it has resolved at least 1/8 of the label one batch at a time, and the
//! seeds still ahead (at the rate seen so far) would resolve at least 1/4
//! more, the label's projected columns are read once
//! (`visit_label_with_projection`, exact at the snapshot) into a map, and
//! every later endpoint is answered from it: a member keeps its projected
//! view, anything else does not carry the label (the hop rejects it exactly
//! as it rejected a batch view without the label).
//!
//! The map's size is estimated up front from the projected size of the
//! endpoints already resolved, and capped while it is built at
//! `NAMIDB_EXPAND_SCAN_TARGETS_MAX_BYTES` (default 512 MiB) and half of the
//! query's remaining memory budget; a scan over the cap is dropped and the
//! hop goes on batch by batch, as before. While it is built the map is
//! checked against the query's budget (and reserved from the shared pool)
//! every few thousand views, so concurrent statements see it; a refusal
//! drops it the same way. The route is taken only where storage streams
//! the label SST by SST: with nodes in the memtable or overlapping node
//! SSTs (a store being written to) the scan would first materialise the
//! whole label, uncharged, before the cap could stop it (PCSB-3).
//! `NAMIDB_EXPAND_SCAN_TARGETS=0` turns the route off.

use std::collections::{BTreeSet, HashMap, HashSet};
use std::sync::OnceLock;

use namidb_core::id::NodeId;
use namidb_storage::{NodeView, Snapshot};

use super::walker::{ExecError, ExpandTargets};
use crate::exec::plan_limits::{self, Switch};

/// Labels smaller than this resolve in a few batches anyway.
const MIN_LABEL_NODES: u64 = 16_384;
/// Endpoints whose projected size is sampled for the up-front estimate.
const SAMPLE_VIEWS: usize = 512;
/// Hash-map slot and control bytes per entry, on top of the view.
const MAP_ENTRY_OVERHEAD: usize = 48;

fn max_scan_bytes() -> usize {
    if let Some(max) = crate::exec::plan_limits::expand_scan_max_bytes_for_tests() {
        return max;
    }
    static MAX: OnceLock<usize> = OnceLock::new();
    *MAX.get_or_init(|| {
        std::env::var("NAMIDB_EXPAND_SCAN_TARGETS_MAX_BYTES")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(512 * 1024 * 1024)
    })
}

/// When and how a hop switches to one projected scan of its target label.
pub(crate) struct ScanTargetsPlan {
    label: String,
    projection: Vec<String>,
    keep: BTreeSet<String>,
    label_nodes: u64,
    resolved: u64,
    sample_bytes: usize,
    sample_views: usize,
    tried: bool,
}

impl ScanTargetsPlan {
    /// The plan for a hop, or `None` when the hop cannot use the route:
    /// it must be a single hop (no back-reference, no shortest path, no
    /// pushed LIMIT) that hydrates labelled endpoints and reads only some
    /// of their properties, over a label whose exact size storage knows.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        snapshot: &Snapshot<'_>,
        target_labels: &[String],
        projection: Option<&BTreeSet<String>>,
        single_hop: bool,
        skip_target_materialize: bool,
        capped: bool,
        seeds: usize,
    ) -> Option<Self> {
        if !plan_limits::enabled(Switch::ExpandScanTargets)
            || !single_hop
            || skip_target_materialize
            || capped
            || seeds < 2
        {
            return None;
        }
        let keep = projection?.clone();
        let label = target_labels.first()?.clone();
        let label_nodes = snapshot.cached_node_count(Some(&label))?;
        if label_nodes < MIN_LABEL_NODES || !snapshot.label_projection_streams() {
            return None;
        }
        Some(Self {
            projection: keep.iter().cloned().collect(),
            keep,
            label,
            label_nodes,
            resolved: 0,
            sample_bytes: 0,
            sample_views: 0,
            tried: false,
        })
    }

    /// Account endpoints the hop just resolved one batch at a time.
    pub(crate) fn observe(&mut self, targets: &ExpandTargets, count: usize) {
        self.resolved = self.resolved.saturating_add(count as u64);
        match targets {
            ExpandTargets::Views(views, _) => {
                for view in views.values() {
                    if self.sample_views >= SAMPLE_VIEWS {
                        break;
                    }
                    self.sample_bytes = self
                        .sample_bytes
                        .saturating_add(projected_bytes(view, &self.keep));
                    self.sample_views += 1;
                }
            }
            // Already projected to the kept properties.
            ExpandTargets::Bound(values, _) => {
                for value in values.values() {
                    if self.sample_views >= SAMPLE_VIEWS {
                        break;
                    }
                    self.sample_bytes = self
                        .sample_bytes
                        .saturating_add(projected_value_bytes(value));
                    self.sample_views += 1;
                }
            }
            _ => {}
        }
    }

    /// Whether to scan now, before the seed at `seed_index` of `seeds`.
    pub(crate) fn due(&self, seed_index: usize, seeds: usize) -> bool {
        if self.tried || seed_index == 0 || self.sample_views == 0 {
            return false;
        }
        let done = self.resolved;
        if done.saturating_mul(8) < self.label_nodes {
            return false;
        }
        let ahead = (seeds.saturating_sub(seed_index)) as u64;
        let expected = done.saturating_mul(ahead) / seed_index as u64;
        expected.saturating_mul(4) >= self.label_nodes
    }

    /// Read the label's projected columns once. `Ok(None)` when the map
    /// would not fit its allowance (the hop goes on batch by batch); the
    /// returned bytes are what the map holds, for the caller's meter.
    pub(crate) async fn scan(
        &mut self,
        snapshot: &Snapshot<'_>,
    ) -> Result<Option<(HashMap<NodeId, NodeView>, usize)>, ExecError> {
        self.tried = true;
        let allowance = match crate::exec::memory::budget_headroom() {
            Some(headroom) => max_scan_bytes().min(headroom / 2),
            None => max_scan_bytes(),
        };
        let per_view = self.sample_bytes / self.sample_views.max(1) + MAP_ENTRY_OVERHEAD;
        let estimate = usize::try_from(self.label_nodes)
            .unwrap_or(usize::MAX)
            .saturating_mul(per_view);
        if estimate > allowance {
            plan_limits::record_expand_scan_targets(true);
            return Ok(None);
        }
        let mut map: HashMap<NodeId, NodeView> =
            HashMap::with_capacity(usize::try_from(self.label_nodes).unwrap_or(0).min(1 << 22));
        let mut bytes = 0usize;
        let mut over = false;
        let mut since_check = 0usize;
        let label = self.label.clone();
        let outcome = snapshot
            .visit_label_with_projection(
                &label,
                &self.projection,
                |view| -> Result<(), ExecError> {
                    since_check += 1;
                    let stride = since_check >= 4096;
                    if stride {
                        since_check = 0;
                        crate::exec::limits::check_deadline()?;
                    }
                    if over {
                        return Ok(());
                    }
                    bytes = bytes.saturating_add(view.estimated_bytes() + MAP_ENTRY_OVERHEAD);
                    // The map held so far must fit the query's budget and
                    // the shared pool now, not only once it is finished.
                    if bytes > allowance || (stride && !crate::exec::memory::transient_fits(bytes))
                    {
                        over = true;
                        map = HashMap::new();
                        return Ok(());
                    }
                    map.insert(view.id, view);
                    Ok(())
                },
            )
            .await;
        outcome?;
        if over {
            plan_limits::record_expand_scan_targets(true);
            return Ok(None);
        }
        plan_limits::record_expand_scan_targets(false);
        Ok(Some((map, bytes)))
    }
}

/// The endpoints `targets` as answered by the scanned label `map`: members
/// keep their (projected) view, every other id is proven not to carry the
/// label.
pub(crate) fn targets_from_scan(
    map: &HashMap<NodeId, NodeView>,
    targets: &[NodeId],
) -> ExpandTargets {
    let mut views = crate::exec::id_hash::id_map(targets.len());
    let mut rejected = HashSet::new();
    for id in targets {
        match map.get(id) {
            Some(view) => {
                views.insert(*id, view.clone());
            }
            None => {
                rejected.insert(*id);
            }
        }
    }
    ExpandTargets::Views(views, rejected)
}

/// The estimated bytes of an endpoint value already kept to its properties
/// (the counterpart of [`projected_bytes`] for `ExpandTargets::Bound`).
fn projected_value_bytes(value: &crate::exec::value::RuntimeValue) -> usize {
    // Per holder (3.8): the scan decision compares the endpoints' own size
    // with the label's, whatever the node ledger charged.
    std::mem::size_of::<NodeView>()
        .saturating_add(crate::exec::memory::estimate_value_bytes_per_holder(value))
}

/// Estimated bytes of `view` kept to the `keep` properties.
fn projected_bytes(view: &NodeView, keep: &BTreeSet<String>) -> usize {
    let projected = NodeView {
        id: view.id,
        labels: view.labels.clone(),
        properties: view
            .properties
            .iter()
            .filter(|(key, _)| keep.contains(*key))
            .map(|(key, value)| (key.clone(), value.clone()))
            .collect::<std::collections::BTreeMap<_, _>>()
            .into(),
        lsn: view.lsn,
        schema_version: view.schema_version,
    };
    projected.estimated_bytes()
}
