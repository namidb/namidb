//! Schema name listings (`db.labels()`, `db.relationshipTypes()`, the GUI
//! schema procedures): which observed names still have live elements.
//!
//! [`Snapshot::observed_labels`] and [`Snapshot::observed_edge_types`] report
//! every name the namespace ever saw: the label dictionary is append-only and
//! an edge SST of tombstones keeps its type as a scope until compaction drops
//! it. That is right for the executors that fan out over them (a typeless scan
//! must not skip a label), but a schema listing then keeps a name forever
//! after its last node or relationship was deleted.
//!
//! The listing here decides from live counts, with no scan in the request:
//!
//! * a label's exact live count, when this snapshot already knows it (the
//!   writer's per-generation count cell, or manifest metadata in the
//!   compacted case);
//! * otherwise an upper bound from metadata: when no node SST can hold the
//!   label (its per-label posting counts are zero) and no live memtable node
//!   carries it, it has no live node;
//! * otherwise the name stays listed (never hide a name that may be live), and
//!   a background count seed is requested so a later listing knows.
//!
//! Edge types use the same upper bound (live rows in the type's SSTs, live
//! memtable winners); a type whose SSTs still hold live rows stays listed
//! until compaction reconciles its tombstones.
//!
//! A name that still has a schema object on it (a constraint, an index, a
//! declared definition) is always listed, flagged empty when it has no live
//! element. `NAMIDB_SCHEMA_LIST_LIVE_ONLY=0` restores the 3.5.5 listing (every
//! observed name).

use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;

use namidb_core::NodeId;

use super::{node_sst_can_contain_label, spawn_count_seed, Snapshot};
use crate::flush::NodeWriteRecord;
use crate::manifest::{KindSpecificStats, SstKind};
use crate::memtable::{MemKey, MemOp};

/// Whether a listed name has live elements at the snapshot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NameLiveness {
    /// At least one live node / relationship.
    Live,
    /// Proven to have none.
    Empty,
    /// Not known without a scan; listed conservatively.
    Unknown,
}

/// One entry of a schema name listing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ListedName {
    pub name: String,
    pub liveness: NameLiveness,
    /// A schema object (constraint, index, declared definition) names it.
    pub defined: bool,
}

impl ListedName {
    /// Listed but proven to have no live element (kept for its schema
    /// object).
    pub fn is_empty(&self) -> bool {
        self.liveness == NameLiveness::Empty
    }
}

static NAMES_HIDDEN: AtomicU64 = AtomicU64::new(0);
static NAMES_KEPT_UNKNOWN: AtomicU64 = AtomicU64::new(0);
static NAMES_KEPT_DEFINED_EMPTY: AtomicU64 = AtomicU64::new(0);

/// Listing outcomes since start: names hidden as empty, names kept because
/// their liveness was unknown, and empty names kept for a schema object.
pub fn schema_listing_stats() -> (u64, u64, u64) {
    (
        NAMES_HIDDEN.load(Ordering::Relaxed),
        NAMES_KEPT_UNKNOWN.load(Ordering::Relaxed),
        NAMES_KEPT_DEFINED_EMPTY.load(Ordering::Relaxed),
    )
}

/// `NAMIDB_SCHEMA_LIST_LIVE_ONLY=0` lists every observed name (3.5.5).
fn live_only() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| !crate::background::env_flag_off("NAMIDB_SCHEMA_LIST_LIVE_ONLY"))
}

/// `NAMIDB_SCHEMA_LIST_SEED=0`: never request a background count seed for a
/// label whose liveness is unknown.
fn seed_unknown() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| !crate::background::env_flag_off("NAMIDB_SCHEMA_LIST_SEED"))
}

fn record(entries: &[ListedName], observed: usize) {
    let listed = entries.len();
    NAMES_HIDDEN.fetch_add(observed.saturating_sub(listed) as u64, Ordering::Relaxed);
    for entry in entries {
        match entry.liveness {
            NameLiveness::Unknown => {
                NAMES_KEPT_UNKNOWN.fetch_add(1, Ordering::Relaxed);
            }
            NameLiveness::Empty => {
                NAMES_KEPT_DEFINED_EMPTY.fetch_add(1, Ordering::Relaxed);
            }
            NameLiveness::Live => {}
        }
    }
}

impl Snapshot<'_> {
    /// Labels a schema listing shows, in name order: every observed label
    /// with (or possibly with) a live node, plus every label a schema object
    /// names (flagged empty when it has no live node).
    pub fn listed_labels(&self) -> Vec<ListedName> {
        let observed = self.observed_labels();
        let defined = self.labels_with_schema_objects();
        if !live_only() {
            return observed
                .into_iter()
                .map(|name| ListedName {
                    defined: defined.contains(&name),
                    name,
                    liveness: NameLiveness::Unknown,
                })
                .collect();
        }
        let mut memtable_labels: Option<BTreeSet<String>> = None;
        let mut unknown: BTreeSet<String> = BTreeSet::new();
        let mut out = Vec::with_capacity(observed.len());
        for name in &observed {
            let liveness = match self.known_label_count(name) {
                Some(0) => NameLiveness::Empty,
                Some(_) => NameLiveness::Live,
                // An SST may hold it: listed either way, so the memtable
                // (decoded only when it can decide) is not read.
                None if !self.no_node_sst_can_hold(name) => {
                    unknown.insert(name.clone());
                    NameLiveness::Unknown
                }
                None => {
                    let in_memtable = memtable_labels
                        .get_or_insert_with(|| self.memtable_live_labels())
                        .contains(name);
                    if in_memtable {
                        NameLiveness::Live
                    } else {
                        NameLiveness::Empty
                    }
                }
            };
            let is_defined = defined.contains(name);
            if liveness == NameLiveness::Empty && !is_defined {
                continue;
            }
            out.push(ListedName {
                name: name.clone(),
                liveness,
                defined: is_defined,
            });
        }
        if !unknown.is_empty() && seed_unknown() {
            // Count the unknown labels in the background (deduplicated with
            // any seed already running) so a later listing knows them.
            if let Some(owned) = self.owned_for_count_seed() {
                let _ = spawn_count_seed(owned, unknown, BTreeSet::new());
            }
        }
        record(&out, observed.len());
        out
    }

    /// Names of [`Self::listed_labels`].
    pub fn listed_label_names(&self) -> Vec<String> {
        self.listed_labels().into_iter().map(|l| l.name).collect()
    }

    /// Relationship types a schema listing shows, in name order: every
    /// observed type with (or possibly with) a live relationship, plus every
    /// declared type.
    pub fn listed_edge_types(&self) -> Vec<ListedName> {
        let observed = self.observed_edge_types();
        let declared = &self.manifest.manifest.schema.edge_types;
        if !live_only() {
            return observed
                .into_iter()
                .map(|name| ListedName {
                    defined: declared.contains_key(&name),
                    name,
                    liveness: NameLiveness::Unknown,
                })
                .collect();
        }
        let mut out = Vec::with_capacity(observed.len());
        for name in &observed {
            let liveness = self.edge_type_liveness(name);
            let is_defined = declared.contains_key(name);
            if liveness == NameLiveness::Empty && !is_defined {
                continue;
            }
            out.push(ListedName {
                name: name.clone(),
                liveness,
                defined: is_defined,
            });
        }
        record(&out, observed.len());
        out
    }

    /// Names of [`Self::listed_edge_types`].
    pub fn listed_edge_type_names(&self) -> Vec<String> {
        self.listed_edge_types()
            .into_iter()
            .map(|t| t.name)
            .collect()
    }

    /// The exact live count of `label` when this snapshot knows it without a
    /// scan: the writer's count cell for this generation, or the manifest
    /// metadata of a compacted layout.
    fn known_label_count(&self, label: &str) -> Option<u64> {
        if let Some(count) = self
            .exact_node_counts
            .as_ref()
            .and_then(|counts| counts.count(Some(label)))
        {
            return Some(count);
        }
        if let (Some(cache), Some(generation)) = (
            self.property_index_cache.as_ref(),
            self.property_index_generation,
        ) {
            if let Some(count) = cache.node_count_at(Some(label), generation) {
                return Some(count);
            }
        }
        self.metadata_node_count(Some(label))
    }

    /// Labels carried by a live memtable winner (committed or staged).
    fn memtable_live_labels(&self) -> BTreeSet<String> {
        let mut winners: BTreeMap<NodeId, (u64, Option<&bytes::Bytes>)> = BTreeMap::new();
        for (key, entry) in self.node_entries() {
            let MemKey::Node { id } = key else {
                continue;
            };
            if winners.get(id).is_some_and(|(lsn, _)| *lsn >= entry.lsn) {
                continue;
            }
            let payload = match &entry.op {
                MemOp::Upsert(payload) => Some(payload),
                MemOp::Tombstone => None,
            };
            winners.insert(*id, (entry.lsn, payload));
        }
        let dict = &self.manifest.manifest.label_dict;
        let mut labels = BTreeSet::new();
        for (_, payload) in winners.into_values() {
            let Some(payload) = payload else { continue };
            // An undecodable record proves nothing: report every label as
            // possibly live rather than hide one.
            let Ok(record) = NodeWriteRecord::decode(payload) else {
                return self.observed_labels().into_iter().collect();
            };
            for id in record.labels {
                if let Some(name) = dict.name(namidb_core::LabelId::new(id)) {
                    labels.insert(name.to_string());
                }
            }
        }
        labels
    }

    /// True when no node SST of this snapshot can hold a node of `label`
    /// (manifest metadata only).
    fn no_node_sst_can_hold(&self, label: &str) -> bool {
        let manifest = &self.manifest.manifest;
        !self
            .manifest
            .index
            .node_descriptors()
            .into_iter()
            .any(|idx| {
                manifest.ssts[idx].row_count > 0 && node_sst_can_contain_label(manifest, idx, label)
            })
    }

    /// Liveness of one relationship type from the memtable winners and the
    /// live-row counts of its SSTs (metadata only).
    fn edge_type_liveness(&self, edge_type: &str) -> NameLiveness {
        let mut winners: BTreeMap<(NodeId, NodeId), (u64, bool)> = BTreeMap::new();
        for (key, entry) in self.edge_mem_entries_for_type(edge_type) {
            let MemKey::Edge { src, dst, .. } = key else {
                continue;
            };
            if winners
                .get(&(*src, *dst))
                .is_some_and(|(lsn, _)| *lsn >= entry.lsn)
            {
                continue;
            }
            winners.insert(
                (*src, *dst),
                (entry.lsn, matches!(entry.op, MemOp::Upsert(_))),
            );
        }
        if winners.values().any(|(_, live)| *live) {
            return NameLiveness::Live;
        }
        let sst_may_hold = self.manifest.manifest.ssts.iter().any(|sst| {
            matches!(sst.kind, SstKind::EdgesFwd | SstKind::EdgesInv)
                && sst.scope == edge_type
                && match &sst.kind_specific {
                    KindSpecificStats::Edges {
                        tombstone_count, ..
                    } => sst.row_count > *tombstone_count,
                    // Unknown stats: assume it may hold live rows.
                    _ => true,
                }
        });
        if sst_may_hold {
            NameLiveness::Unknown
        } else {
            NameLiveness::Empty
        }
    }

    /// Labels named by a schema object: an index or uniqueness flag on one
    /// of its properties, a constraint, a composite index, a vector or
    /// full-text index.
    fn labels_with_schema_objects(&self) -> BTreeSet<String> {
        let manifest = &self.manifest.manifest;
        let schema = &manifest.schema;
        let mut out: BTreeSet<String> = schema
            .labels
            .iter()
            .filter(|(_, def)| def.properties.iter().any(|p| p.indexed || p.unique))
            .map(|(name, _)| name.clone())
            .collect();
        out.extend(schema.constraints.iter().map(|c| c.label.clone()));
        out.extend(schema.indexes.iter().map(|i| i.label.clone()));
        out.extend(manifest.vector_indexes.iter().map(|v| v.label.clone()));
        out.extend(manifest.text_indexes.iter().map(|t| t.label.clone()));
        out
    }
}
