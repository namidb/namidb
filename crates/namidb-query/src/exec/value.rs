//! Runtime values handled by the executor.
//!
//! `RuntimeValue` is richer than `namidb-core::Value` because Cypher
//! needs lists, maps, nodes and relationships as first-class. See
//! RFC-008 §"Tipo runtime: RuntimeValue".

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use namidb_core::id::NodeId;
use namidb_core::value::Value as CoreValue;
use namidb_storage::{EdgeView, NodeView};

pub use super::node_props::{NodeProps, PropKey};

/// 3.7: how a JSON transport spells a non-finite float, which JSON numbers
/// cannot hold: `"NaN"`, `"Infinity"` or `"-Infinity"` (the strings Neo4j's
/// HTTP API and Jackson write). `None` for a finite float, and for every
/// float under `NAMIDB_JSON_NONFINITE_NULL=1`, which restores the 3.6 null.
pub fn json_non_finite(f: f64) -> Option<&'static str> {
    static NULL: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if f.is_finite()
        || *NULL.get_or_init(|| {
            std::env::var("NAMIDB_JSON_NONFINITE_NULL").is_ok_and(|v| {
                matches!(
                    v.trim().to_ascii_lowercase().as_str(),
                    "1" | "on" | "true" | "yes"
                )
            })
        })
    {
        return None;
    }
    Some(if f.is_nan() {
        "NaN"
    } else if f > 0.0 {
        "Infinity"
    } else {
        "-Infinity"
    })
}

/// A value produced or consumed by the executor.
#[derive(Debug, Clone, PartialEq)]
pub enum RuntimeValue {
    Null,
    Bool(bool),
    Integer(i64),
    Float(f64),
    String(String),
    List(Vec<RuntimeValue>),
    Map(BTreeMap<String, RuntimeValue>),
    Node(Arc<NodeValue>),
    Rel(Box<RelValue>),
    /// Days since 1970-01-01. Cypher `date()`.
    Date(i32),
    /// Microseconds since 1970-01-01T00:00:00Z. Cypher `datetime()` UTC.
    DateTime(i64),
    /// Raw bytes — carried through but no arithmetic.
    Bytes(Vec<u8>),
    /// Float-vector — carried through but no arithmetic in v0.
    Vector(Vec<f32>),
    /// Int8-quantized vector: int8 codes plus the per-vector f32 scale
    /// (`x_i ≈ codes_i * scale`). Stays int8 in memory to keep the 4x size
    /// win; the asymmetric scorer reads it directly and presentation paths
    /// dequantize to floats on the way out.
    Vector8 {
        codes: Vec<i8>,
        scale: f32,
    },
    /// Alternating sequence `Node, Rel, Node, Rel, ..., Node` produced
    /// by binding a pattern part `p = (a)-[r]->(b)`. RFC-009 §"Path
    /// binding (caso simple)". Variable-length paths land.
    Path(Vec<RuntimeValue>),
    /// Cypher DURATION (`duration()`, `duration.between`). Boxed so the
    /// enum stays small. Stored as its ISO-8601 string.
    Duration(Box<crate::exec::temporal::CypherDuration>),
    /// Cypher TIME (`offset = Some(seconds)`) or LOCALTIME (`None`):
    /// nanoseconds since midnight. Stored as its ISO-8601 string.
    Time {
        nanos: i64,
        offset: Option<i32>,
    },
    /// Cypher POINT (`point({x, y})`, `point({latitude, longitude})`).
    /// Stored as the map `{crs, srid, x, y[, z]}`.
    Point(Box<crate::exec::spatial::CypherPoint>),
}

impl RuntimeValue {
    pub fn is_null(&self) -> bool {
        matches!(self, RuntimeValue::Null)
    }

    /// `true` for `true`-ish boolean. `Null`/anything else returns `None`
    /// (three-valued logic: caller decides whether to treat as `false`
    /// or propagate NULL).
    pub fn as_bool(&self) -> Option<bool> {
        match self {
            RuntimeValue::Bool(b) => Some(*b),
            _ => None,
        }
    }

    /// Type tag used in error messages (`"INTEGER"`, `"FLOAT"`, `"NODE"`).
    pub fn type_name(&self) -> &'static str {
        match self {
            RuntimeValue::Null => "NULL",
            RuntimeValue::Bool(_) => "BOOLEAN",
            RuntimeValue::Integer(_) => "INTEGER",
            RuntimeValue::Float(_) => "FLOAT",
            RuntimeValue::String(_) => "STRING",
            RuntimeValue::List(_) => "LIST",
            RuntimeValue::Map(_) => "MAP",
            RuntimeValue::Node(_) => "NODE",
            RuntimeValue::Rel(_) => "RELATIONSHIP",
            RuntimeValue::Date(_) => "DATE",
            RuntimeValue::DateTime(_) => "DATETIME",
            RuntimeValue::Bytes(_) => "BYTES",
            RuntimeValue::Vector(_) => "VECTOR",
            RuntimeValue::Vector8 { .. } => "VECTOR",
            RuntimeValue::Path(_) => "PATH",
            RuntimeValue::Duration(_) => "DURATION",
            RuntimeValue::Time {
                offset: Some(_), ..
            } => "TIME",
            RuntimeValue::Time { offset: None, .. } => "LOCAL TIME",
            RuntimeValue::Point(_) => "POINT",
        }
    }
}

#[derive(Clone, PartialEq)]
pub struct NodeValue {
    pub id: NodeId,
    /// Full label set the node carries. A node may have zero or more labels;
    /// `MATCH (n:A:B)` requires all listed labels to be present, `labels(n)`
    /// returns the whole set, and the writer round-trips it via
    /// `upsert_node_with_labels`.
    /// Shared with the storage view it was read from (see
    /// [`namidb_storage::LabelSet`]).
    pub labels: namidb_storage::LabelSet,
    /// 3.7: one vector of entries sorted by key string, keys interned (see
    /// [`NodeProps`]); behaves as the `BTreeMap<String, RuntimeValue>` it
    /// replaces.
    pub properties: NodeProps,
    /// 3.7: the node's heap estimate, computed once by the working-memory
    /// accounting (`exec::memory`) instead of walking its properties for
    /// every row and every operator that holds it. A copy starts unknown;
    /// code that changes a node in place calls [`NodeValue::properties_mut`]
    /// or [`NodeHeapMemo::forget`]. Not part of the value: ignored by
    /// equality and `Debug`.
    ///
    /// 3.8: it also carries the node's charge on the working-memory budget
    /// of the statement that built it (see [`NodeHeapMemo`]).
    pub heap: NodeHeapMemo,
}

impl std::fmt::Debug for NodeValue {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("NodeValue")
            .field("id", &self.id)
            .field("labels", &self.labels)
            .field("properties", &self.properties)
            .finish()
    }
}

/// The remembered heap estimate of a [`NodeValue`] (0 = not computed; a
/// node's estimate is never 0). Cloning yields an unknown memo, so a copy
/// made to be changed (`Arc::make_mut` on a shared node) never inherits a
/// size; equality ignores it.
///
/// 3.8 (Q2): a node built while a statement's working-memory budget is in
/// scope also carries that statement's node ledger
/// ([`crate::exec::memory::NodeLedger`]). The accounting then charges the
/// node's heap to the ledger once, the first time it sizes the node, and
/// the drop of the node (its last `Arc`) credits it back; the rows, lists
/// and operator states that hold the node count only their reference to
/// it. A copy is a new allocation: it is charged again, to the budget in
/// scope where it is made. `NAMIDB_NODE_CHARGE=holder` builds nodes without
/// a ledger, which charges every holder the whole node, as 3.7 did.
pub struct NodeHeapMemo {
    size: std::sync::atomic::AtomicUsize,
    /// Bytes this node has charged to `ledger` (0 without one).
    charged: std::sync::atomic::AtomicUsize,
    /// The statement ledger the node charges: a slot number and generation,
    /// not a reference (see [`crate::exec::memory::NodeLedger`] for the
    /// cost per node).
    ledger: Option<crate::exec::memory::NodeLedgerTicket>,
}

impl Default for NodeHeapMemo {
    /// An unknown size, and the node ledger of the budget in scope (none
    /// outside a statement, or with `NAMIDB_NODE_CHARGE=holder`).
    #[inline]
    fn default() -> Self {
        NodeHeapMemo::with_ledger(crate::exec::memory::ambient_node_ledger())
    }
}

impl NodeHeapMemo {
    #[inline]
    fn with_ledger(ledger: Option<crate::exec::memory::NodeLedgerTicket>) -> Self {
        NodeHeapMemo {
            size: std::sync::atomic::AtomicUsize::new(0),
            charged: std::sync::atomic::AtomicUsize::new(0),
            ledger,
        }
    }

    /// A memo with no node ledger: the node is charged to every holder, as
    /// in 3.7, whatever budget is in scope.
    pub fn per_holder() -> Self {
        NodeHeapMemo::with_ledger(None)
    }

    #[inline]
    pub fn get(&self) -> Option<usize> {
        match self.size.load(std::sync::atomic::Ordering::Relaxed) {
            0 => None,
            bytes => Some(bytes),
        }
    }

    #[inline]
    pub fn set(&self, bytes: usize) {
        self.size.store(bytes, std::sync::atomic::Ordering::Relaxed);
    }

    /// Drop the remembered estimate (the node changed in place). What the
    /// node charged stays charged until it is sized again, which charges or
    /// credits the difference.
    #[inline]
    pub fn forget(&mut self) {
        *self.size.get_mut() = 0;
    }

    /// Whether the node is charged once to a statement's node ledger (its
    /// holders then count only their reference to it).
    #[inline]
    pub fn charged_once(&self) -> bool {
        self.ledger.is_some()
    }

    /// Bytes the node has charged to its ledger.
    #[inline]
    pub fn charged_bytes(&self) -> usize {
        self.charged.load(std::sync::atomic::Ordering::Acquire)
    }

    /// Bring the node's charge on its ledger to `bytes` (its heap as just
    /// sized): the first sizing charges it, a later one after an in-place
    /// change charges or credits the difference. No-op without a ledger.
    #[inline]
    pub(crate) fn charge(&self, bytes: usize) {
        if let Some(ledger) = self.ledger {
            crate::exec::memory::charge_node(ledger, &self.charged, bytes);
        }
    }
}

impl Drop for NodeHeapMemo {
    #[inline]
    fn drop(&mut self) {
        if let Some(ledger) = self.ledger {
            crate::exec::memory::credit_node(ledger, *self.charged.get_mut());
        }
    }
}

impl Clone for NodeHeapMemo {
    /// A copy is a new node: unknown size, nothing charged yet, and the
    /// ledger of the budget in scope where it is made (the original's when
    /// none is in scope).
    #[inline]
    fn clone(&self) -> Self {
        NodeHeapMemo::with_ledger(crate::exec::memory::copy_node_ledger(self.ledger))
    }
}

impl PartialEq for NodeHeapMemo {
    #[inline]
    fn eq(&self, _: &Self) -> bool {
        true
    }
}

impl std::fmt::Debug for NodeHeapMemo {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("NodeHeapMemo")
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct RelValue {
    pub edge_type: String,
    pub src: NodeId,
    pub dst: NodeId,
    pub properties: BTreeMap<String, RuntimeValue>,
    /// Which relationship of the `(edge_type, src, dst)` pair this is (0 for
    /// the first). Part of the relationship's identity: parallel
    /// relationships of one type between the same nodes differ only here.
    pub ordinal: u32,
}

impl RelValue {
    /// The `elementId(r)` / Bolt `element_id` string. The first relationship
    /// of a pair keeps the 3.5.5 form `<type>-<src>-><dst>`; a parallel one
    /// appends `#<ordinal>`.
    pub fn element_id(&self) -> String {
        if self.ordinal == 0 {
            format!("{}-{}->{}", self.edge_type, self.src.0, self.dst.0)
        } else {
            format!(
                "{}-{}->{}#{}",
                self.edge_type, self.src.0, self.dst.0, self.ordinal
            )
        }
    }

    /// The legacy `id(r)` string: `<src>:<dst>`, plus `:<ordinal>` for a
    /// parallel relationship.
    pub fn legacy_id(&self) -> String {
        if self.ordinal == 0 {
            format!("{}:{}", self.src, self.dst)
        } else {
            format!("{}:{}:{}", self.src, self.dst, self.ordinal)
        }
    }

    /// Same relationship (type, endpoints and ordinal).
    pub fn same_identity(&self, other: &RelValue) -> bool {
        self.ordinal == other.ordinal
            && self.src == other.src
            && self.dst == other.dst
            && self.edge_type == other.edge_type
    }
}

impl From<NodeView> for NodeValue {
    fn from(v: NodeView) -> Self {
        let room = v.properties.len();
        NodeValue::from_owned_kept(v, |_| true, Some(room))
    }
}

impl NodeValue {
    /// A node value (its heap estimate not yet computed).
    pub fn new(id: NodeId, labels: namidb_storage::LabelSet, properties: NodeProps) -> Self {
        NodeValue {
            id,
            labels,
            properties,
            heap: NodeHeapMemo::default(),
        }
    }

    /// The properties, to change in place: the remembered heap estimate is
    /// dropped.
    #[inline]
    pub fn properties_mut(&mut self) -> &mut NodeProps {
        self.heap.forget();
        &mut self.properties
    }

    /// A node value carrying only the properties in `keep` (all of them
    /// with `None`). Id and labels are always whole (the label set is
    /// shared, not copied). Only the kept values are cloned and converted,
    /// into one vector in key order (both sources are sorted).
    pub fn from_view_projected(view: &NodeView, keep: Option<&BTreeSet<String>>) -> Self {
        let properties = match keep {
            None => {
                let mut props = NodeProps::with_capacity(view.properties.len());
                for (key, value) in view.properties.entries() {
                    props.push_sorted(key.clone(), RuntimeValue::from(value.clone()));
                }
                props
            }
            Some(keep) => {
                let mut props = NodeProps::with_capacity(keep.len().min(view.properties.len()));
                for key in keep {
                    if let Some((key, value)) = view.properties.get_entry(key) {
                        props.push_sorted(key.clone(), RuntimeValue::from(value.clone()));
                    }
                }
                props
            }
        };
        NodeValue {
            heap: Default::default(),
            id: view.id,
            labels: view.labels.clone(),
            properties,
        }
    }

    /// [`Self::from_view_projected`] for an owned view: when no one else
    /// holds its properties (a fresh decode) the kept values are moved and
    /// the rest dropped unconverted; when they are shared (a node-cache hit)
    /// only the kept ones are cloned.
    pub fn from_owned_projected(view: NodeView, keep: Option<&BTreeSet<String>>) -> Self {
        match keep {
            None => NodeValue::from(view),
            Some(keep) if keep.len() < view.properties.len() / 4 => {
                // A few of many: look them up instead of walking the map.
                NodeValue::from_view_projected(&view, Some(keep))
            }
            Some(keep) => {
                let room = keep.len().min(view.properties.len());
                NodeValue::from_owned_kept(view, |key| keep.contains(key), Some(room))
            }
        }
    }

    /// The node value of `view` with the properties `keep` accepts.
    pub fn from_owned_filtered(view: NodeView, keep: impl Fn(&str) -> bool) -> Self {
        NodeValue::from_owned_kept(view, keep, None)
    }

    /// [`Self::from_owned_filtered`], with room for `room` entries reserved
    /// up front when the caller knows how many at most are kept (otherwise
    /// the vector grows as entries are kept).
    fn from_owned_kept(view: NodeView, keep: impl Fn(&str) -> bool, room: Option<usize>) -> Self {
        let mut properties = NodeProps::with_capacity(room.unwrap_or(0));
        match view.properties.try_unwrap() {
            Ok(owned) => {
                // 3.8: the view's keys are already interned; move them over.
                for (key, value) in owned.into_entries() {
                    if keep(key.as_str()) {
                        properties.push_sorted(key, RuntimeValue::from(value));
                    }
                }
            }
            Err(shared) => {
                for (key, value) in shared.entries() {
                    if keep(key.as_str()) {
                        properties.push_sorted(key.clone(), RuntimeValue::from(value.clone()));
                    }
                }
            }
        }
        NodeValue {
            heap: Default::default(),
            id: view.id,
            labels: view.labels,
            properties,
        }
    }
}

impl From<EdgeView> for RelValue {
    fn from(v: EdgeView) -> Self {
        RelValue {
            edge_type: v.edge_type,
            src: v.src,
            dst: v.dst,
            properties: v
                .properties
                .into_iter()
                .map(|(k, val)| (k, RuntimeValue::from(val)))
                .collect(),
            ordinal: v.ordinal,
        }
    }
}

impl From<CoreValue> for RuntimeValue {
    fn from(v: CoreValue) -> Self {
        match v {
            CoreValue::Null => RuntimeValue::Null,
            CoreValue::Bool(b) => RuntimeValue::Bool(b),
            CoreValue::I64(n) => RuntimeValue::Integer(n),
            CoreValue::F64(f) => RuntimeValue::Float(f),
            CoreValue::Str(s) => RuntimeValue::String(s),
            CoreValue::Bytes(b) => RuntimeValue::Bytes(b),
            CoreValue::Vec(v) => RuntimeValue::Vector(v),
            CoreValue::VecI8 { codes, scale } => RuntimeValue::Vector8 { codes, scale },
            CoreValue::Date(d) => RuntimeValue::Date(d),
            CoreValue::DateTime(m) => RuntimeValue::DateTime(m),
            CoreValue::List(items) => {
                RuntimeValue::List(items.into_iter().map(RuntimeValue::from).collect())
            }
            CoreValue::Map(entries) => RuntimeValue::Map(
                entries
                    .into_iter()
                    .map(|(k, v)| (k, RuntimeValue::from(v)))
                    .collect(),
            ),
            // A value a release before 3.8 stored nested past the storage
            // decode cut: read back as the tree it was written as. Only a
            // value deeper than any release could acknowledge (past
            // `STORED_JSON_EXPAND_MAX_NESTING`) is not expanded; it reads
            // as null and the server logs it.
            CoreValue::Stored(stored) => match stored.expand() {
                Ok(value) => RuntimeValue::from(value),
                Err(error) => {
                    tracing::warn!(%error, "a stored value could not be read back");
                    RuntimeValue::Null
                }
            },
        }
    }
}

impl From<bool> for RuntimeValue {
    fn from(b: bool) -> Self {
        RuntimeValue::Bool(b)
    }
}

impl From<i64> for RuntimeValue {
    fn from(n: i64) -> Self {
        RuntimeValue::Integer(n)
    }
}

impl From<i32> for RuntimeValue {
    fn from(n: i32) -> Self {
        RuntimeValue::Integer(n as i64)
    }
}

impl From<f64> for RuntimeValue {
    fn from(f: f64) -> Self {
        RuntimeValue::Float(f)
    }
}

impl From<String> for RuntimeValue {
    fn from(s: String) -> Self {
        RuntimeValue::String(s)
    }
}

impl From<&str> for RuntimeValue {
    fn from(s: &str) -> Self {
        RuntimeValue::String(s.to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn type_names_are_uppercase() {
        assert_eq!(RuntimeValue::Null.type_name(), "NULL");
        assert_eq!(RuntimeValue::Integer(0).type_name(), "INTEGER");
        assert_eq!(RuntimeValue::String("a".into()).type_name(), "STRING");
    }

    #[test]
    fn from_core_value_passes_through_scalars() {
        assert_eq!(
            RuntimeValue::from(CoreValue::I64(42)),
            RuntimeValue::Integer(42)
        );
        assert_eq!(
            RuntimeValue::from(CoreValue::Str("ok".into())),
            RuntimeValue::String("ok".into())
        );
        assert_eq!(RuntimeValue::from(CoreValue::Null), RuntimeValue::Null);
    }

    fn sample_node() -> NodeValue {
        NodeValue {
            heap: Default::default(),
            id: NodeId::new(),
            labels: ["Person".to_string()]
                .into_iter()
                .collect::<std::collections::BTreeSet<_>>()
                .into(),
            properties: [
                ("name".to_string(), RuntimeValue::String("Ann".into())),
                ("age".to_string(), RuntimeValue::Integer(41)),
            ]
            .into_iter()
            .collect(),
        }
    }

    /// 3.7: a node value is shared between the rows that hold it. A copy is
    /// a reference, equality is still by content, and a change made through
    /// one holder (`Arc::make_mut`) is never seen by another.
    #[test]
    fn shared_node_values_copy_on_write() {
        let node = sample_node();
        let a = RuntimeValue::Node(Arc::new(node.clone()));
        let mut b = a.clone();
        match (&a, &b) {
            (RuntimeValue::Node(x), RuntimeValue::Node(y)) => assert!(Arc::ptr_eq(x, y)),
            _ => unreachable!(),
        }
        assert_eq!(a, b);
        assert_eq!(a, RuntimeValue::Node(Arc::new(node)));
        if let RuntimeValue::Node(n) = &mut b {
            Arc::make_mut(n)
                .properties
                .insert("age".into(), RuntimeValue::Integer(42));
        }
        assert_ne!(a, b);
        match &a {
            RuntimeValue::Node(n) => {
                assert_eq!(n.properties.get("age"), Some(&RuntimeValue::Integer(41)))
            }
            _ => unreachable!(),
        }
    }

    #[test]
    fn is_null_only_for_null() {
        assert!(RuntimeValue::Null.is_null());
        assert!(!RuntimeValue::Bool(false).is_null());
        assert!(!RuntimeValue::Integer(0).is_null());
    }

    #[test]
    fn as_bool_distinguishes_null_from_false() {
        assert_eq!(RuntimeValue::Bool(true).as_bool(), Some(true));
        assert_eq!(RuntimeValue::Bool(false).as_bool(), Some(false));
        assert_eq!(RuntimeValue::Null.as_bool(), None);
        assert_eq!(RuntimeValue::Integer(0).as_bool(), None);
    }
}
