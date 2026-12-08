//! 3.7: shortest-path searches walk the topology only.
//!
//! A `shortestPath` / `allShortestPaths` whose path or relationship list is
//! read as a value (`RETURN p`, `relationships(p)`, `r.w`) used to read every
//! relationship the search touched with its properties: the property-keyed
//! edge files, a property map per relationship, at every level of the search,
//! although only the relationships of the returned paths are ever shown. The
//! search now reads partner ids alone (the in-memory adjacency where it is
//! resident, the slim partner read of the edge files otherwise) and, once the
//! paths are chosen, reads the full value of just the relationships on them,
//! by exact `(type, source, target)` lookups batched per type.
//!
//! The topology and the property reads of one snapshot list the same
//! relationships in the same order (type order, then partner order, then the
//! parallel ordinal), so the search visits the same nodes in the same order,
//! picks the same paths among those of equal length, and returns the same
//! rows. A relationship the exact lookup cannot find (which would mean the
//! two reads disagree) is not papered over: the caller repeats the search
//! reading properties, as before.
//!
//! `NAMIDB_SHORTEST_TOPOLOGY=0` reads properties during the search again.

use std::cell::Cell;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;

use namidb_core::id::NodeId;
use namidb_storage::Snapshot;

use super::ExecError;
use crate::exec::value::{RelValue, RuntimeValue};

thread_local! {
    static TEST_SWITCH: Cell<Option<bool>> = const { Cell::new(None) };
}

/// Override `NAMIDB_SHORTEST_TOPOLOGY` on the CURRENT thread (`None`
/// restores the process setting). For differential tests.
pub fn set_switch_for_tests(on: Option<bool>) {
    TEST_SWITCH.with(|cell| cell.set(on));
}

/// Whether shortest-path searches read topology only and fetch the
/// relationships of the returned paths afterwards
/// (`NAMIDB_SHORTEST_TOPOLOGY`, on by default).
pub(crate) fn enabled() -> bool {
    static PROCESS: OnceLock<bool> = OnceLock::new();
    TEST_SWITCH.with(Cell::get).unwrap_or_else(|| {
        *PROCESS.get_or_init(|| {
            std::env::var("NAMIDB_SHORTEST_TOPOLOGY")
                .map(|raw| {
                    !matches!(
                        raw.trim().to_ascii_lowercase().as_str(),
                        "0" | "false" | "off" | "no"
                    )
                })
                .unwrap_or(true)
        })
    })
}

static SEARCHES: AtomicU64 = AtomicU64::new(0);
static FETCHED: AtomicU64 = AtomicU64::new(0);
static FALLBACKS: AtomicU64 = AtomicU64::new(0);

/// Shortest-path searches that walked the topology only (for tests).
pub fn searches() -> u64 {
    SEARCHES.load(Ordering::Relaxed)
}

/// Relationships read whole for returned paths (for tests).
pub fn fetched() -> u64 {
    FETCHED.load(Ordering::Relaxed)
}

/// Searches repeated with property reads because an exact lookup missed a
/// relationship the topology listed (for tests; expected to stay 0).
pub fn fallbacks() -> u64 {
    FALLBACKS.load(Ordering::Relaxed)
}

pub(super) fn note_search() {
    SEARCHES.fetch_add(1, Ordering::Relaxed);
}

pub(super) fn note_fallback() {
    FALLBACKS.fetch_add(1, Ordering::Relaxed);
}

/// A found path: the nodes after its source and its relationship values.
type FoundPath = (Vec<NodeId>, Vec<RuntimeValue>);

/// The relationship lists of a search's pending paths, for
/// [`fill_relationships`].
pub(super) fn pending_rel_lists<K>(
    pending: &mut HashMap<K, Vec<FoundPath>>,
) -> Vec<&mut Vec<RuntimeValue>> {
    pending
        .values_mut()
        .flat_map(|found| found.iter_mut().map(|(_, rels)| rels))
        .collect()
}

/// Identity of one relationship: type, stored source, stored target,
/// parallel ordinal.
type RelKey = (String, NodeId, NodeId, u32);

/// Replace every relationship value in `lists` (read from the topology, so
/// without properties) by its full value, read with one batched exact lookup
/// per relationship type over the distinct `(source, target)` pairs. Values
/// other than relationships are left alone. `Ok(false)` when some
/// relationship was not found (nothing is replaced then); the caller repeats
/// its search reading properties.
pub(super) async fn fill_relationships(
    snapshot: &Snapshot<'_>,
    lists: Vec<&mut Vec<RuntimeValue>>,
) -> Result<bool, ExecError> {
    // Distinct pairs per type, in first-seen order.
    type Pairs = (Vec<(NodeId, NodeId)>, HashSet<(NodeId, NodeId)>);
    let mut pairs: BTreeMap<String, Pairs> = BTreeMap::new();
    for list in &lists {
        for value in list.iter() {
            if let RuntimeValue::Rel(rel) = value {
                let (order, seen) = pairs.entry(rel.edge_type.clone()).or_default();
                if seen.insert((rel.src, rel.dst)) {
                    order.push((rel.src, rel.dst));
                }
            }
        }
    }
    if pairs.is_empty() {
        return Ok(true);
    }
    let mut full: HashMap<RelKey, RelValue> = HashMap::new();
    for (edge_type, (order, _)) in pairs {
        crate::exec::limits::check_deadline()?;
        let instances = snapshot
            .batch_lookup_edge_instances_via_sst(&edge_type, &order)
            .await?;
        for ((src, dst), views) in order.into_iter().zip(instances) {
            for view in views {
                if view.src != src || view.dst != dst || view.edge_type != edge_type {
                    return Ok(false);
                }
                let key = (edge_type.clone(), src, dst, view.ordinal);
                full.insert(key, RelValue::from(view));
            }
        }
    }
    // Every relationship must be found before anything is replaced.
    for list in &lists {
        for value in list.iter() {
            if let RuntimeValue::Rel(rel) = value {
                let key = (rel.edge_type.clone(), rel.src, rel.dst, rel.ordinal);
                if !full.contains_key(&key) {
                    return Ok(false);
                }
            }
        }
    }
    let mut filled = 0u64;
    for list in lists {
        for value in list.iter_mut() {
            if let RuntimeValue::Rel(rel) = value {
                let key = (
                    std::mem::take(&mut rel.edge_type),
                    rel.src,
                    rel.dst,
                    rel.ordinal,
                );
                let found = full.get(&key).expect("checked above").clone();
                **rel = found;
                filled += 1;
            }
        }
    }
    FETCHED.fetch_add(filled, Ordering::Relaxed);
    Ok(true)
}
