//! In-memory write buffer between a successful WAL append and a future SST
//! flush.
//!
//! Single-writer model: a [`Memtable`] is owned by exactly one writer task,
//! so we get away with an unsynchronised map. The map is a persistent
//! [`imbl::OrdMap`], so publishing a read snapshot on every commit is O(1)
//! structural sharing instead of a full tree clone. Reads come through the
//! same task, or through immutable snapshots.
//!
//! ## Semantics
//!
//! - Each ([`MemKey`]) maps to the latest [`MemEntry`] that was applied.
//! - A later `apply` with the same key replaces the value; the byte-size
//! accounting is updated accordingly.
//! - Tombstones (deletes) are stored as [`MemOp::Tombstone`]. They are kept
//! until they are merged into an SST, so subsequent reads correctly see
//! "absent" rather than the stale pre-delete value when the memtable is
//! later combined with cold SSTs at read time.
//! - The memtable does **not** know about the WAL. The writer is expected to
//! call [`Memtable::apply`] only after the WAL append for that record has
//! returned success.

use imbl::{OrdMap, OrdSet};
use std::ops::Bound;

use bytes::Bytes;
use serde::{Deserialize, Serialize};

use namidb_core::NodeId;

/// Key into the memtable.
///
/// Nodes are keyed by `id` alone (id-primary): a node's label set rides in the
/// value (the encoded `NodeWriteRecord`), not the key, so the same id is one
/// row regardless of how many labels it carries. Edges still key by
/// `(edge_type, src, dst)`. Node keys sort before edge keys (variant order),
/// and within nodes by `id`, which keeps flush output id-ascending for free.
#[derive(Debug, Clone, PartialEq, Eq, Ord, PartialOrd, Hash, Serialize, Deserialize)]
pub enum MemKey {
    Node {
        id: NodeId,
    },
    Edge {
        edge_type: String,
        src: NodeId,
        dst: NodeId,
    },
}

impl MemKey {
    /// Scope string used by the flush/manifest layer. Nodes are no longer
    /// partitioned by label, so their scope is empty; edges scope by type.
    pub fn scope(&self) -> &str {
        match self {
            MemKey::Node { .. } => "",
            MemKey::Edge { edge_type, .. } => edge_type,
        }
    }
    fn approx_bytes(&self) -> usize {
        match self {
            MemKey::Node { .. } => 16,
            MemKey::Edge { edge_type, .. } => edge_type.len() + 32,
        }
    }
}

/// Operation stored against a [`MemKey`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MemOp {
    Upsert(Bytes),
    Tombstone,
}

impl MemOp {
    fn approx_bytes(&self) -> usize {
        match self {
            MemOp::Upsert(b) => b.len(),
            MemOp::Tombstone => 0,
        }
    }
}

/// Value stored against a [`MemKey`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MemEntry {
    pub lsn: u64,
    pub op: MemOp,
}

/// In-memory write buffer.
///
/// `Memtable` is the writer-side, mutable form: the writer keeps a
/// single instance and applies records into it. Readers consume the
/// memtable through a [`MemtableSnapshot`] taken at a well-defined
/// moment (commit_batch / flush) and shared via `Arc` so multiple
/// concurrent reads see the same point-in-time view without holding
/// any writer lock. See RFC-021.
///
/// `Clone` is O(1) (persistent map): a read-only follower forks the memtable
/// it serves, applies a refresh to the fork, and publishes it only once the
/// whole refresh succeeded.
#[derive(Debug, Default, Clone)]
pub struct Memtable {
    inner: OrdMap<MemKey, MemEntry>,
    /// Every relationship key of `inner`, seen from its destination (see
    /// [`InEdgeKey`]). Kept in step with `inner` by every mutation, and
    /// shared with each published snapshot like `inner` (O(1) clone).
    in_edges: OrdSet<InEdgeKey>,
    bytes: usize,
    /// How many keys of `inner` are node rows (`MemKey::Node`, live or
    /// deleted): exactly `iter_nodes().count()`, kept in step with `inner`
    /// by every mutation so that sizing estimates read it in O(1) instead of
    /// walking every buffered node row.
    node_rows: usize,
}

/// A memtable relationship key ordered by `(edge_type, dst, src)`: the
/// index an inverse (per-destination) read walks. `MemKey` itself orders
/// relationships by `(edge_type, src, dst)`, so without it every inverse
/// read of a type scanned all of that type's buffered relationships.
/// 3.7, in memory only: nothing written changes.
pub type InEdgeKey = (String, NodeId, NodeId);

fn in_edge_key(key: &MemKey) -> Option<InEdgeKey> {
    match key {
        MemKey::Node { .. } => None,
        MemKey::Edge {
            edge_type,
            src,
            dst,
        } => Some((edge_type.clone(), *dst, *src)),
    }
}

/// Whether `inner` holds any relationship of `edge_type` (live or deleted):
/// one ordered probe.
fn holds_edge_type(inner: &OrdMap<MemKey, MemEntry>, edge_type: &str) -> bool {
    let start = MemKey::Edge {
        edge_type: edge_type.to_string(),
        src: NodeId::from_uuid(uuid::Uuid::nil()),
        dst: NodeId::from_uuid(uuid::Uuid::nil()),
    };
    matches!(
        inner.get_next(&start),
        Some((MemKey::Edge { edge_type: et, .. }, _)) if et == edge_type
    )
}

/// Whether `inner` holds a relationship of `edge_type` leaving `src`.
fn holds_out_edge(inner: &OrdMap<MemKey, MemEntry>, edge_type: &str, src: NodeId) -> bool {
    let start = MemKey::Edge {
        edge_type: edge_type.to_string(),
        src,
        dst: NodeId::from_uuid(uuid::Uuid::nil()),
    };
    matches!(
        inner.get_next(&start),
        Some((MemKey::Edge { edge_type: et, src: s, .. }, _)) if et == edge_type && *s == src
    )
}

/// Whether `in_edges` holds a relationship of `edge_type` entering `dst`.
fn holds_in_edge(in_edges: &OrdSet<InEdgeKey>, edge_type: &str, dst: NodeId) -> bool {
    let start: InEdgeKey = (
        edge_type.to_string(),
        dst,
        NodeId::from_uuid(uuid::Uuid::nil()),
    );
    matches!(in_edges.get_next(&start), Some((et, d, _)) if et == edge_type && *d == dst)
}

/// The entries of `inner` for relationships of `edge_type` entering `dst`,
/// in source order (the order a filtered [`Memtable::iter_edge_type`] walk
/// yields them), found through `in_edges`.
fn in_edges_of<'a>(
    inner: &'a OrdMap<MemKey, MemEntry>,
    in_edges: &'a OrdSet<InEdgeKey>,
    edge_type: &'a str,
    dst: NodeId,
) -> impl Iterator<Item = (&'a MemKey, &'a MemEntry)> + 'a {
    let start: InEdgeKey = (
        edge_type.to_string(),
        dst,
        NodeId::from_uuid(uuid::Uuid::nil()),
    );
    let end: InEdgeKey = (
        edge_type.to_string(),
        dst,
        NodeId::from_uuid(uuid::Uuid::max()),
    );
    in_edges
        .range((Bound::Included(start), Bound::Included(end)))
        .filter_map(move |(et, d, s)| {
            inner.get_key_value(&MemKey::Edge {
                edge_type: et.clone(),
                src: *s,
                dst: *d,
            })
        })
}

impl Memtable {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn len(&self) -> usize {
        self.inner.len()
    }
    pub fn is_empty(&self) -> bool {
        self.inner.is_empty()
    }

    /// Best-effort byte size; used by the writer to decide when to flush.
    pub fn bytes_estimate(&self) -> usize {
        self.bytes
    }

    /// Apply a single mutation. Returns the previous [`MemEntry`] if the key
    /// was already present (mostly useful for tests / metrics).
    pub fn apply(&mut self, key: MemKey, lsn: u64, op: MemOp) -> Option<MemEntry> {
        let new_bytes = key.approx_bytes() + op.approx_bytes() + 24 /* MemEntry overhead */;
        let prev = self.inner.insert(key.clone(), MemEntry { lsn, op });
        if prev.is_none() {
            if let Some(in_key) = in_edge_key(&key) {
                self.in_edges.insert(in_key);
            } else {
                self.node_rows += 1;
            }
        }
        let old_bytes = prev
            .as_ref()
            .map(|e| key.approx_bytes() + e.op.approx_bytes() + 24)
            .unwrap_or(0);
        self.bytes = self.bytes + new_bytes - old_bytes;
        prev
    }

    pub fn get(&self, key: &MemKey) -> Option<&MemEntry> {
        self.inner.get(key)
    }

    /// Iterate every entry in key order. Cheap; the memtable owns the keys.
    pub fn iter(&self) -> impl Iterator<Item = (&MemKey, &MemEntry)> {
        self.inner.iter()
    }

    /// Iterate every node entry (all `MemKey::Node`) in id order. Nodes sort
    /// before edges and the read path filters by decoding each value's label
    /// set, since the label is no longer in the key.
    pub fn iter_nodes(&self) -> impl Iterator<Item = (&MemKey, &MemEntry)> {
        let start = MemKey::Node {
            id: NodeId::from_uuid(uuid::Uuid::nil()),
        };
        let end = MemKey::Node {
            id: NodeId::from_uuid(uuid::Uuid::max()),
        };
        self.inner
            .range((Bound::Included(start), Bound::Included(end)))
    }

    /// Iterate entries restricted to a single edge type.
    pub fn iter_edge_type<'a>(
        &'a self,
        edge_type: &'a str,
    ) -> impl Iterator<Item = (&'a MemKey, &'a MemEntry)> + 'a {
        let start = MemKey::Edge {
            edge_type: edge_type.to_string(),
            src: NodeId::from_uuid(uuid::Uuid::nil()),
            dst: NodeId::from_uuid(uuid::Uuid::nil()),
        };
        let end = MemKey::Edge {
            edge_type: edge_type.to_string(),
            src: NodeId::from_uuid(uuid::Uuid::max()),
            dst: NodeId::from_uuid(uuid::Uuid::max()),
        };
        self.inner
            .range((Bound::Included(start), Bound::Included(end)))
    }

    /// Iterate only outgoing edges for one `(edge_type, src)` prefix.
    pub fn iter_out_edges<'a>(
        &'a self,
        edge_type: &'a str,
        src: NodeId,
    ) -> impl Iterator<Item = (&'a MemKey, &'a MemEntry)> + 'a {
        let start = MemKey::Edge {
            edge_type: edge_type.to_string(),
            src,
            dst: NodeId::from_uuid(uuid::Uuid::nil()),
        };
        let end = MemKey::Edge {
            edge_type: edge_type.to_string(),
            src,
            dst: NodeId::from_uuid(uuid::Uuid::max()),
        };
        self.inner
            .range((Bound::Included(start), Bound::Included(end)))
    }

    /// Swap out the contents into a frozen [`FrozenMemtable`], leaving `self`
    /// empty. Used right before SST flush so writers can keep accepting
    /// records while the previous batch is being written out.
    pub fn freeze(&mut self) -> FrozenMemtable {
        let inner = std::mem::take(&mut self.inner);
        let bytes = std::mem::take(&mut self.bytes);
        self.in_edges = OrdSet::new();
        self.node_rows = 0;
        FrozenMemtable { inner, bytes }
    }

    /// Copy the current contents into a [`FrozenMemtable`] WITHOUT draining
    /// them: O(1), the persistent map shares structure with the live one.
    ///
    /// This is the off-lock flush's freeze. The rows stay in the live
    /// memtable, so every read keeps seeing them while their SSTs are built
    /// and uploaded without the writer lock; once the manifest that adds those
    /// SSTs is committed, [`release_flushed`](Self::release_flushed) drops
    /// exactly the entries the flush covered.
    pub fn checkpoint(&self) -> FrozenMemtable {
        FrozenMemtable {
            inner: self.inner.clone(),
            bytes: self.bytes,
        }
    }

    /// Drop every entry a committed flush of `flushed` made durable in SSTs:
    /// those whose key still holds the very version (same LSN) the checkpoint
    /// saw. A key re-written after the checkpoint carries a higher LSN and
    /// stays, so no write made while the flush ran is lost.
    pub fn release_flushed(&mut self, flushed: &FrozenMemtable) -> usize {
        let mut released = 0usize;
        for (key, entry) in flushed.inner.iter() {
            let same_version = self
                .inner
                .get(key)
                .is_some_and(|live| live.lsn == entry.lsn);
            if same_version {
                if let Some(removed) = self.inner.remove(key) {
                    self.forget_removed_key(key);
                    let bytes = key.approx_bytes() + removed.op.approx_bytes() + 24;
                    self.bytes = self.bytes.saturating_sub(bytes);
                    released += 1;
                }
            }
        }
        if self.inner.is_empty() {
            self.bytes = 0;
        }
        released
    }

    /// Drop every entry whose latest write carries an LSN at or below `lsn`,
    /// returning how many were dropped.
    ///
    /// For a read-only follower that mirrors the writer's memtable from the
    /// WAL: once a flush retires the WAL segments up to `lsn` from the
    /// manifest, every entry whose newest write sits in one of them is held
    /// by an SST of that same manifest, exactly as the writer's own
    /// [`release_flushed`](Self::release_flushed) drops them. An entry
    /// written again later (a higher LSN, in a kept segment) stays. LSNs
    /// ascend with the WAL segment sequence, which the caller checks.
    /// O(entries), once per flush the follower observes, no I/O.
    pub fn release_through_lsn(&mut self, lsn: u64) -> usize {
        let doomed: Vec<MemKey> = self
            .inner
            .iter()
            .filter(|(_, entry)| entry.lsn <= lsn)
            .map(|(key, _)| key.clone())
            .collect();
        for key in &doomed {
            if let Some(removed) = self.inner.remove(key) {
                self.forget_removed_key(key);
                let bytes = key.approx_bytes() + removed.op.approx_bytes() + 24;
                self.bytes = self.bytes.saturating_sub(bytes);
            }
        }
        if self.inner.is_empty() {
            self.bytes = 0;
        }
        doomed.len()
    }

    /// Restore a previously [`freeze`](Self::freeze)d batch back into the live
    /// memtable after a **failed** flush. The frozen entries were drained out
    /// of the live memtable but never made durable in an SST (the manifest CAS
    /// never committed), so they must stay visible and be retried by the next
    /// flush — otherwise the next *successful* flush clears their WAL segment
    /// references and the acked writes are lost forever.
    ///
    /// Newest-wins by LSN: any key the live memtable re-wrote at a higher LSN
    /// while the flush was in flight is kept as-is; the frozen entry is applied
    /// only where the key is absent or the frozen LSN is newer. (In the
    /// single-writer model the live memtable is empty across the flush await,
    /// so this merge is usually a straight re-insert, but keeping the LSN check
    /// makes it correct regardless.)
    pub fn restore(&mut self, frozen: FrozenMemtable) {
        for (key, entry) in frozen.inner {
            let keep = match self.inner.get(&key) {
                Some(existing) => existing.lsn < entry.lsn,
                None => true,
            };
            if keep {
                self.apply(key, entry.lsn, entry.op);
            }
        }
    }

    /// Build an immutable [`MemtableSnapshot`] of the current state.
    ///
    /// O(1): the persistent `OrdMap` shares structure between the live
    /// memtable and every published snapshot, so this no longer deep-clones
    /// the whole tree on every commit (which made per-commit cost grow
    /// linearly with memtable size — quadratic over a flush interval — while
    /// holding the writer lock). Later writes copy-on-write only the tree
    /// chunks they touch; values are `Bytes` (refcounted), so a chunk copy
    /// never duplicates payloads. Readers consume the snapshot via
    /// `Arc<MemtableSnapshot>` (RFC-021).
    pub fn snapshot_view(&self) -> MemtableSnapshot {
        MemtableSnapshot {
            inner: self.inner.clone(),
            in_edges: self.in_edges.clone(),
            node_rows: self.node_rows,
        }
    }

    /// Keep the secondary structures in step after `key` was removed from
    /// `inner`.
    fn forget_removed_key(&mut self, key: &MemKey) {
        if let Some(in_key) = in_edge_key(key) {
            self.in_edges.remove(&in_key);
        } else {
            self.node_rows = self.node_rows.saturating_sub(1);
        }
        if self.inner.is_empty() {
            self.in_edges = OrdSet::new();
            self.node_rows = 0;
        }
    }

    /// Node rows buffered (live or deleted, any label): exactly
    /// `iter_nodes().count()`, in O(1).
    pub fn node_row_count(&self) -> usize {
        self.node_rows
    }

    /// Whether any relationship of `edge_type` is buffered (live or deleted).
    pub fn has_edge_type(&self, edge_type: &str) -> bool {
        holds_edge_type(&self.inner, edge_type)
    }

    /// Whether a relationship of `edge_type` leaving `src` is buffered.
    pub fn has_out_edges(&self, edge_type: &str, src: NodeId) -> bool {
        holds_out_edge(&self.inner, edge_type, src)
    }

    /// Whether a relationship of `edge_type` entering `dst` is buffered.
    pub fn has_in_edges(&self, edge_type: &str, dst: NodeId) -> bool {
        holds_in_edge(&self.in_edges, edge_type, dst)
    }

    /// The buffered relationships of `edge_type` entering `dst`, in source
    /// order: exactly [`Self::iter_edge_type`] filtered to `dst`, without
    /// walking the type's other relationships.
    pub fn iter_in_edges<'a>(
        &'a self,
        edge_type: &'a str,
        dst: NodeId,
    ) -> impl Iterator<Item = (&'a MemKey, &'a MemEntry)> + 'a {
        in_edges_of(&self.inner, &self.in_edges, edge_type, dst)
    }
}

/// Immutable, read-only view of a memtable at a point in time.
///
/// Built by [`Memtable::snapshot_view`] and shared across concurrent
/// readers via `Arc`. Exposes the same read API a `&Memtable` did
/// (`iter`, `get`, `iter_nodes`, `iter_edge_type`), with no mutation
/// surface. See RFC-021.
#[derive(Debug, Default, Clone)]
pub struct MemtableSnapshot {
    inner: OrdMap<MemKey, MemEntry>,
    in_edges: OrdSet<InEdgeKey>,
    /// [`Memtable::node_row_count`] when the view was taken.
    node_rows: usize,
}

impl MemtableSnapshot {
    /// Empty snapshot. Used as the initial value of the published cell
    /// before any commit has happened.
    pub fn empty() -> Self {
        Self::default()
    }

    /// Whether `other` is this very snapshot (or a clone of it): the same
    /// rows, by identity, not by comparison.
    #[cfg(feature = "text-index")]
    pub(crate) fn same_rows(&self, other: &Self) -> bool {
        self.inner.ptr_eq(&other.inner)
    }

    pub fn len(&self) -> usize {
        self.inner.len()
    }
    pub fn is_empty(&self) -> bool {
        self.inner.is_empty()
    }

    pub fn get(&self, key: &MemKey) -> Option<&MemEntry> {
        self.inner.get(key)
    }

    pub fn iter(&self) -> impl Iterator<Item = (&MemKey, &MemEntry)> {
        self.inner.iter()
    }

    /// Node rows of this view (live or deleted, any label): exactly
    /// `iter_nodes().count()`, in O(1).
    pub fn node_row_count(&self) -> usize {
        self.node_rows
    }

    /// Iterate every node entry (all `MemKey::Node`) in id order. The read
    /// path decodes each value's label set to filter by label.
    pub fn iter_nodes(&self) -> impl Iterator<Item = (&MemKey, &MemEntry)> {
        let start = MemKey::Node {
            id: NodeId::from_uuid(uuid::Uuid::nil()),
        };
        let end = MemKey::Node {
            id: NodeId::from_uuid(uuid::Uuid::max()),
        };
        self.inner
            .range((Bound::Included(start), Bound::Included(end)))
    }

    /// Whether `other` holds the very same node rows (same ids, same
    /// versions): true across commits that wrote only relationships. Shared
    /// subtrees are skipped, so this costs about the rows that differ.
    #[cfg(feature = "text-index")]
    pub(crate) fn same_node_rows(&self, other: &Self) -> bool {
        self.node_changes_to(other).next().is_none()
    }

    /// Every node row that differs between `self` and `newer`, as
    /// `(id, entry here, entry in newer)` (`None` = absent). Subtrees the two
    /// snapshots share are skipped, so two snapshots a few commits apart
    /// cost about the rows those commits wrote, not the memtable's size.
    pub(crate) fn node_changes_to<'a>(
        &'a self,
        newer: &'a MemtableSnapshot,
    ) -> impl Iterator<Item = (NodeId, Option<&'a MemEntry>, Option<&'a MemEntry>)> + 'a {
        self.inner.diff(&newer.inner).filter_map(|item| match item {
            imbl::ordmap::DiffItem::Add(MemKey::Node { id }, new) => Some((*id, None, Some(new))),
            imbl::ordmap::DiffItem::Remove(MemKey::Node { id }, old) => {
                Some((*id, Some(old), None))
            }
            imbl::ordmap::DiffItem::Update {
                old: (MemKey::Node { id }, old),
                new: (_, new),
            } => Some((*id, Some(old), Some(new))),
            _ => None,
        })
    }

    pub fn iter_edge_type<'a>(
        &'a self,
        edge_type: &'a str,
    ) -> impl Iterator<Item = (&'a MemKey, &'a MemEntry)> + 'a {
        let start = MemKey::Edge {
            edge_type: edge_type.to_string(),
            src: NodeId::from_uuid(uuid::Uuid::nil()),
            dst: NodeId::from_uuid(uuid::Uuid::nil()),
        };
        let end = MemKey::Edge {
            edge_type: edge_type.to_string(),
            src: NodeId::from_uuid(uuid::Uuid::max()),
            dst: NodeId::from_uuid(uuid::Uuid::max()),
        };
        self.inner
            .range((Bound::Included(start), Bound::Included(end)))
    }

    /// Iterate only outgoing edges for one `(edge_type, src)` prefix.
    pub fn iter_out_edges<'a>(
        &'a self,
        edge_type: &'a str,
        src: NodeId,
    ) -> impl Iterator<Item = (&'a MemKey, &'a MemEntry)> + 'a {
        let start = MemKey::Edge {
            edge_type: edge_type.to_string(),
            src,
            dst: NodeId::from_uuid(uuid::Uuid::nil()),
        };
        let end = MemKey::Edge {
            edge_type: edge_type.to_string(),
            src,
            dst: NodeId::from_uuid(uuid::Uuid::max()),
        };
        self.inner
            .range((Bound::Included(start), Bound::Included(end)))
    }
}

impl MemtableSnapshot {
    /// [`Memtable::has_edge_type`] of this view.
    pub fn has_edge_type(&self, edge_type: &str) -> bool {
        holds_edge_type(&self.inner, edge_type)
    }

    /// [`Memtable::has_out_edges`] of this view.
    pub fn has_out_edges(&self, edge_type: &str, src: NodeId) -> bool {
        holds_out_edge(&self.inner, edge_type, src)
    }

    /// [`Memtable::has_in_edges`] of this view.
    pub fn has_in_edges(&self, edge_type: &str, dst: NodeId) -> bool {
        holds_in_edge(&self.in_edges, edge_type, dst)
    }

    /// [`Memtable::iter_in_edges`] of this view.
    pub fn iter_in_edges<'a>(
        &'a self,
        edge_type: &'a str,
        dst: NodeId,
    ) -> impl Iterator<Item = (&'a MemKey, &'a MemEntry)> + 'a {
        in_edges_of(&self.inner, &self.in_edges, edge_type, dst)
    }
}

/// An immutable, ordered snapshot of a memtable, ready to be turned into
/// SSTs.
#[derive(Debug, Clone)]
pub struct FrozenMemtable {
    inner: OrdMap<MemKey, MemEntry>,
    bytes: usize,
}

impl FrozenMemtable {
    pub fn len(&self) -> usize {
        self.inner.len()
    }
    pub fn is_empty(&self) -> bool {
        self.inner.is_empty()
    }
    pub fn bytes_estimate(&self) -> usize {
        self.bytes
    }
    pub fn iter(&self) -> impl Iterator<Item = (&MemKey, &MemEntry)> {
        self.inner.iter()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn checkpoint_then_release_keeps_writes_made_after_the_checkpoint() {
        let mut mt = Memtable::new();
        let a = MemKey::Node { id: nid(1) };
        let b = MemKey::Node { id: nid(2) };
        let c = MemKey::Node { id: nid(3) };
        mt.apply(a.clone(), 1, MemOp::Upsert(Bytes::from_static(b"a1")));
        mt.apply(b.clone(), 2, MemOp::Upsert(Bytes::from_static(b"b2")));
        let checkpoint = mt.checkpoint();
        assert_eq!(mt.len(), 2, "a checkpoint drains nothing");
        // Written while the flush runs: `b` again, and a new `c`.
        mt.apply(b.clone(), 3, MemOp::Upsert(Bytes::from_static(b"b3")));
        mt.apply(c.clone(), 4, MemOp::Tombstone);
        assert_eq!(mt.release_flushed(&checkpoint), 1);
        assert!(mt.get(&a).is_none(), "the flushed version is released");
        assert_eq!(mt.get(&b).map(|e| e.lsn), Some(3), "a newer version stays");
        assert_eq!(mt.get(&c).map(|e| e.lsn), Some(4));
        let mut expected = Memtable::new();
        expected.apply(b, 3, MemOp::Upsert(Bytes::from_static(b"b3")));
        expected.apply(c, 4, MemOp::Tombstone);
        assert_eq!(mt.bytes_estimate(), expected.bytes_estimate());
    }

    fn nid(byte: u8) -> NodeId {
        NodeId::from_uuid(uuid::Uuid::from_bytes([byte; 16]))
    }

    /// The per-destination index answers exactly what a filtered walk of
    /// the type answers, through applies, deletions, checkpoint releases,
    /// follower releases, freeze and restore, on the live memtable and on
    /// every published snapshot.
    #[test]
    fn in_edge_index_matches_a_filtered_type_walk() {
        fn check(mt: &Memtable) {
            let snap = mt.snapshot_view();
            for edge_type in ["A", "B", "C"] {
                let typed = mt.iter_edge_type(edge_type).next().is_some();
                assert_eq!(mt.has_edge_type(edge_type), typed);
                assert_eq!(snap.has_edge_type(edge_type), typed);
                for byte in 0..12u8 {
                    let node = nid(byte);
                    let walked: Vec<(MemKey, MemEntry)> = mt
                        .iter_edge_type(edge_type)
                        .filter(|(k, _)| matches!(k, MemKey::Edge { dst, .. } if *dst == node))
                        .map(|(k, e)| (k.clone(), e.clone()))
                        .collect();
                    let indexed: Vec<(MemKey, MemEntry)> = mt
                        .iter_in_edges(edge_type, node)
                        .map(|(k, e)| (k.clone(), e.clone()))
                        .collect();
                    let from_snapshot: Vec<(MemKey, MemEntry)> = snap
                        .iter_in_edges(edge_type, node)
                        .map(|(k, e)| (k.clone(), e.clone()))
                        .collect();
                    assert_eq!(walked, indexed, "{edge_type} -> {byte}");
                    assert_eq!(walked, from_snapshot, "{edge_type} -> {byte}");
                    assert_eq!(mt.has_in_edges(edge_type, node), !walked.is_empty());
                    assert_eq!(snap.has_in_edges(edge_type, node), !walked.is_empty());
                    let out = mt.iter_out_edges(edge_type, node).next().is_some();
                    assert_eq!(mt.has_out_edges(edge_type, node), out);
                    assert_eq!(snap.has_out_edges(edge_type, node), out);
                }
            }
            assert_eq!(
                mt.in_edges.len(),
                mt.iter()
                    .filter(|(k, _)| matches!(k, MemKey::Edge { .. }))
                    .count(),
                "the index holds exactly the relationship keys"
            );
        }
        // Small deterministic pseudo-random sequence.
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = move |bound: u64| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state % bound
        };
        let mut mt = Memtable::new();
        let mut lsn = 0u64;
        let mut checkpoint = None;
        for step in 0..1500 {
            lsn += 1;
            let edge_type = ["A", "B", "C"][next(3) as usize];
            let key = if next(8) == 0 {
                MemKey::Node {
                    id: nid(next(12) as u8),
                }
            } else {
                MemKey::Edge {
                    edge_type: edge_type.into(),
                    src: nid(next(12) as u8),
                    dst: nid(next(12) as u8),
                }
            };
            let op = if next(4) == 0 {
                MemOp::Tombstone
            } else {
                MemOp::Upsert(Bytes::from_static(b"e"))
            };
            mt.apply(key, lsn, op);
            match step % 97 {
                10 => checkpoint = Some(mt.checkpoint()),
                40 => {
                    if let Some(flushed) = checkpoint.take() {
                        mt.release_flushed(&flushed);
                    }
                }
                60 => {
                    mt.release_through_lsn(lsn.saturating_sub(30));
                }
                80 => {
                    let frozen = mt.freeze();
                    check(&mt);
                    if next(2) == 0 {
                        mt.restore(frozen);
                    }
                }
                _ => {}
            }
            if step % 7 == 0 {
                check(&mt);
            }
        }
        check(&mt);
        // A follower forks the memtable (clone) and keeps it in step too.
        let mut fork = mt.clone();
        lsn += 1;
        fork.apply(
            MemKey::Edge {
                edge_type: "A".into(),
                src: nid(1),
                dst: nid(2),
            },
            lsn,
            MemOp::Tombstone,
        );
        check(&fork);
        check(&mt);
    }

    #[test]
    fn snapshot_view_is_structural_sharing_not_a_clone() {
        // Publishing on every commit must be O(1): two views with no write
        // in between share the same root, and a published view is immune to
        // later writes (copy-on-write on the touched chunks only).
        let mut mt = Memtable::new();
        for i in 0..500u16 {
            let mut b = [0u8; 16];
            b[14..16].copy_from_slice(&i.to_be_bytes());
            mt.apply(
                MemKey::Node {
                    id: NodeId::from_uuid(uuid::Uuid::from_bytes(b)),
                },
                u64::from(i) + 1,
                MemOp::Upsert(Bytes::from_static(b"v")),
            );
        }
        let a = mt.snapshot_view();
        let b = mt.snapshot_view();
        assert!(
            a.inner.ptr_eq(&b.inner),
            "no-write views must share the root"
        );

        mt.apply(MemKey::Node { id: nid(255) }, 1000, MemOp::Tombstone);
        assert_eq!(a.len(), 500, "published view unaffected by later writes");
        assert_eq!(mt.len(), 501);
    }

    #[test]
    fn upsert_replaces_previous_value() {
        let mut mt = Memtable::new();
        let key = MemKey::Node { id: nid(1) };
        let prev = mt.apply(key.clone(), 1, MemOp::Upsert(Bytes::from_static(b"v1")));
        assert!(prev.is_none());

        let prev = mt.apply(
            key.clone(),
            2,
            MemOp::Upsert(Bytes::from_static(b"v2-longer")),
        );
        assert!(prev.is_some());
        assert_eq!(prev.unwrap().op, MemOp::Upsert(Bytes::from_static(b"v1")));

        let got = mt.get(&key).unwrap();
        assert_eq!(got.lsn, 2);
        assert_eq!(got.op, MemOp::Upsert(Bytes::from_static(b"v2-longer")));
    }

    #[test]
    fn tombstone_overrides_upsert() {
        let mut mt = Memtable::new();
        let key = MemKey::Node { id: nid(1) };
        mt.apply(key.clone(), 1, MemOp::Upsert(Bytes::from_static(b"v1")));
        mt.apply(key.clone(), 2, MemOp::Tombstone);
        assert_eq!(mt.get(&key).unwrap().op, MemOp::Tombstone);
    }

    #[test]
    fn bytes_estimate_tracks_replacements_and_deletes() {
        let mut mt = Memtable::new();
        let key = MemKey::Node { id: nid(1) };
        mt.apply(key.clone(), 1, MemOp::Upsert(Bytes::from_static(b"v1")));
        let after_first = mt.bytes_estimate();
        mt.apply(
            key.clone(),
            2,
            MemOp::Upsert(Bytes::from_static(b"v2_is_longer_than_v1")),
        );
        assert!(mt.bytes_estimate() > after_first);
        mt.apply(key.clone(), 3, MemOp::Tombstone);
        // Tombstone reclaims the payload bytes but keeps the key entry, so
        // the new estimate must be smaller than after the long upsert.
        assert!(mt.bytes_estimate() < after_first + 20);
    }

    #[test]
    fn iter_yields_keys_in_order() {
        let mut mt = Memtable::new();
        let keys = [
            MemKey::Node { id: nid(3) },
            MemKey::Node { id: nid(1) },
            MemKey::Node { id: nid(2) },
        ];
        for (i, k) in keys.iter().enumerate() {
            mt.apply(k.clone(), i as u64, MemOp::Upsert(Bytes::from_static(b"x")));
        }
        let observed: Vec<u8> = mt
            .iter()
            .map(|(k, _)| match k {
                MemKey::Node { id, .. } => id.as_bytes()[0],
                MemKey::Edge { .. } => unreachable!(),
            })
            .collect();
        assert_eq!(observed, vec![1, 2, 3]);
    }

    #[test]
    fn iter_nodes_and_edge_type_scope_correctly() {
        let mut mt = Memtable::new();
        mt.apply(
            MemKey::Node { id: nid(1) },
            1,
            MemOp::Upsert(Bytes::from_static(b"a")),
        );
        mt.apply(
            MemKey::Node { id: nid(2) },
            2,
            MemOp::Upsert(Bytes::from_static(b"b")),
        );
        mt.apply(
            MemKey::Edge {
                edge_type: "KNOWS".into(),
                src: nid(1),
                dst: nid(3),
            },
            3,
            MemOp::Upsert(Bytes::from_static(b"c")),
        );
        mt.apply(
            MemKey::Edge {
                edge_type: "KNOWS".into(),
                src: nid(2),
                dst: nid(3),
            },
            4,
            MemOp::Upsert(Bytes::from_static(b"d")),
        );
        mt.apply(
            MemKey::Edge {
                edge_type: "OTHER".into(),
                src: nid(1),
                dst: nid(3),
            },
            5,
            MemOp::Upsert(Bytes::from_static(b"e")),
        );

        // Nodes are no longer scoped by label in the key; iter_nodes yields
        // every node entry regardless of label (two distinct ids inserted).
        assert_eq!(mt.iter_nodes().count(), 2);
        assert_eq!(mt.iter_edge_type("KNOWS").count(), 2);
        assert_eq!(mt.iter_edge_type("OTHER").count(), 1);
        assert_eq!(mt.iter_out_edges("KNOWS", nid(1)).count(), 1);
        assert_eq!(mt.iter_out_edges("KNOWS", nid(2)).count(), 1);
        assert_eq!(mt.iter_out_edges("KNOWS", nid(3)).count(), 0);

        let snapshot = mt.snapshot_view();
        assert_eq!(snapshot.iter_edge_type("KNOWS").count(), 2);
        assert_eq!(snapshot.iter_out_edges("KNOWS", nid(1)).count(), 1);
    }

    #[test]
    fn restore_reinstates_frozen_batch_after_failed_flush() {
        // Simulate a failed flush: freeze drains the memtable, then restore
        // puts the batch back so the acked rows stay visible and can be
        // retried. Without this a transient flush error silently drops them.
        let mut mt = Memtable::new();
        for i in 0..4 {
            mt.apply(
                MemKey::Node { id: nid(i) },
                i as u64,
                MemOp::Upsert(Bytes::from_static(b"v")),
            );
        }
        let bytes_before = mt.bytes_estimate();
        let frozen = mt.freeze();
        assert_eq!(mt.len(), 0, "freeze drains the live memtable");
        mt.restore(frozen);
        assert_eq!(mt.len(), 4, "restore reinstates every frozen row");
        assert_eq!(
            mt.bytes_estimate(),
            bytes_before,
            "byte accounting restored"
        );
        for i in 0..4 {
            assert!(mt.get(&MemKey::Node { id: nid(i) }).is_some());
        }
    }

    #[test]
    fn restore_keeps_newest_by_lsn_on_conflict() {
        // If the live memtable re-wrote a key at a higher LSN while the flush
        // was in flight, restore must NOT clobber it with the stale frozen
        // entry; a lower-LSN frozen entry loses to the live one and a
        // higher-LSN frozen entry wins over an absent/older live one.
        let key = MemKey::Node { id: nid(1) };
        let mut mt = Memtable::new();
        mt.apply(key.clone(), 5, MemOp::Upsert(Bytes::from_static(b"frozen")));
        let frozen = mt.freeze();
        // Live memtable advanced this key to a newer LSN post-freeze.
        mt.apply(
            key.clone(),
            9,
            MemOp::Upsert(Bytes::from_static(b"live-newer")),
        );
        mt.restore(frozen);
        let e = mt.get(&key).unwrap();
        assert_eq!(e.lsn, 9, "live newer LSN wins");
        assert_eq!(e.op, MemOp::Upsert(Bytes::from_static(b"live-newer")));

        // Reverse: frozen entry is newer than the live one → frozen wins.
        let key2 = MemKey::Node { id: nid(2) };
        let mut mt2 = Memtable::new();
        mt2.apply(
            key2.clone(),
            20,
            MemOp::Upsert(Bytes::from_static(b"frozen-new")),
        );
        let frozen2 = mt2.freeze();
        mt2.apply(
            key2.clone(),
            3,
            MemOp::Upsert(Bytes::from_static(b"live-old")),
        );
        mt2.restore(frozen2);
        assert_eq!(mt2.get(&key2).unwrap().lsn, 20, "frozen newer LSN wins");
    }

    #[test]
    fn freeze_resets_memtable_and_returns_data() {
        let mut mt = Memtable::new();
        for i in 0..5 {
            mt.apply(
                MemKey::Node { id: nid(i) },
                i as u64,
                MemOp::Upsert(Bytes::from_static(b"x")),
            );
        }
        let snapshot = mt.freeze();
        assert_eq!(snapshot.len(), 5);
        assert_eq!(mt.len(), 0);
        assert_eq!(mt.bytes_estimate(), 0);
        // Snapshot is iterable and preserves ordering.
        let mut prev: Option<&MemKey> = None;
        for (k, _) in snapshot.iter() {
            if let Some(p) = prev {
                assert!(p < k);
            }
            prev = Some(k);
        }
    }

    /// The O(1) node-row count equals a walk of the node rows through every
    /// mutation path: inserts, updates (a label change rewrites the row's
    /// value under the same key), deletions, checkpoint releases, follower
    /// releases, freeze and restore, on the live memtable and on every
    /// published snapshot.
    mod node_row_count {
        use super::*;
        use proptest::prelude::*;

        #[derive(Debug, Clone)]
        enum Op {
            UpsertNode(u8, u8),
            DeleteNode(u8),
            UpsertEdge(u8, u8),
            DeleteEdge(u8, u8),
            Checkpoint,
            ReleaseCheckpoint,
            ReleaseThroughLsn(u8),
            FreezeThenRestore(bool),
        }

        fn op() -> impl Strategy<Value = Op> {
            prop_oneof![
                6 => (0u8..24, any::<u8>()).prop_map(|(n, v)| Op::UpsertNode(n, v)),
                3 => (0u8..24).prop_map(Op::DeleteNode),
                3 => (0u8..12, 0u8..12).prop_map(|(a, b)| Op::UpsertEdge(a, b)),
                1 => (0u8..12, 0u8..12).prop_map(|(a, b)| Op::DeleteEdge(a, b)),
                1 => Just(Op::Checkpoint),
                1 => Just(Op::ReleaseCheckpoint),
                1 => any::<u8>().prop_map(Op::ReleaseThroughLsn),
                1 => any::<bool>().prop_map(Op::FreezeThenRestore),
            ]
        }

        fn id(byte: u8) -> NodeId {
            NodeId::from_uuid(uuid::Uuid::from_bytes([byte; 16]))
        }

        fn check(mt: &Memtable, snaps: &[(MemtableSnapshot, usize)]) {
            let walked = mt.iter_nodes().count();
            assert_eq!(mt.node_row_count(), walked);
            let snap = mt.snapshot_view();
            assert_eq!(snap.node_row_count(), walked);
            assert_eq!(snap.iter_nodes().count(), walked);
            // Earlier snapshots keep the count of their own moment.
            for (old, count) in snaps {
                assert_eq!(old.node_row_count(), *count);
                assert_eq!(old.iter_nodes().count(), *count);
            }
        }

        proptest! {
            #![proptest_config(ProptestConfig::with_cases(256))]
            #[test]
            fn equals_a_walk_of_the_node_rows(ops in proptest::collection::vec(op(), 1..160)) {
                let mut mt = Memtable::new();
                let mut lsn = 0u64;
                let mut checkpoint: Option<FrozenMemtable> = None;
                let mut snaps: Vec<(MemtableSnapshot, usize)> = Vec::new();
                for op in ops {
                    lsn += 1;
                    match op {
                        Op::UpsertNode(n, v) => {
                            mt.apply(MemKey::Node { id: id(n) }, lsn, MemOp::Upsert(Bytes::from(vec![v; 3])));
                        }
                        Op::DeleteNode(n) => {
                            mt.apply(MemKey::Node { id: id(n) }, lsn, MemOp::Tombstone);
                        }
                        Op::UpsertEdge(a, b) => {
                            mt.apply(
                                MemKey::Edge { edge_type: "E".into(), src: id(a), dst: id(b) },
                                lsn,
                                MemOp::Upsert(Bytes::from_static(b"e")),
                            );
                        }
                        Op::DeleteEdge(a, b) => {
                            mt.apply(
                                MemKey::Edge { edge_type: "E".into(), src: id(a), dst: id(b) },
                                lsn,
                                MemOp::Tombstone,
                            );
                        }
                        Op::Checkpoint => checkpoint = Some(mt.checkpoint()),
                        Op::ReleaseCheckpoint => {
                            if let Some(flushed) = checkpoint.take() {
                                mt.release_flushed(&flushed);
                            }
                        }
                        Op::ReleaseThroughLsn(back) => {
                            mt.release_through_lsn(lsn.saturating_sub(u64::from(back) % 32));
                        }
                        Op::FreezeThenRestore(write_between) => {
                            let frozen = mt.freeze();
                            assert_eq!(mt.node_row_count(), 0);
                            if write_between {
                                lsn += 1;
                                mt.apply(MemKey::Node { id: id(200) }, lsn, MemOp::Tombstone);
                            }
                            mt.restore(frozen);
                        }
                    }
                    check(&mt, &snaps);
                    if snaps.len() < 8 {
                        snaps.push((mt.snapshot_view(), mt.iter_nodes().count()));
                    }
                }
            }
        }
    }
}
