//! Parallel relationships: several relationships of one type between the
//! same two nodes.
//!
//! The physical edge key stays `(edge_type, src, dst)` everywhere (memtable,
//! WAL, edge SSTs, CSR), so a store that never holds two relationships of one
//! type between the same pair is byte-for-byte what 3.5.5 wrote. The first
//! relationship of a pair (ordinal 0) keeps its properties in the row as
//! before. Every further relationship of the pair rides inside the same row,
//! under the reserved property [`PARALLEL_PROPERTY`]:
//!
//! ```text
//! { "next": <next ordinal>, "primary": <ordinal 0 alive>,
//!   "edges": [ { "ordinal": k, "properties": { ... } }, ... ] }
//! ```
//!
//! Ordinals are not reused while the pair holds a relationship, so
//! `(type, src, dst, ordinal)` is a stable, distinct relationship identity.
//! Once every relationship of a pair is deleted the row is a tombstone and a
//! later `CREATE` starts again at ordinal 0 (ids of deleted relationships
//! may be reused, as in Neo4j). Readers expand such a row into one
//! [`EdgeView`] per live relationship ([`expand_views`]); the reserved
//! property never reaches a caller.
//!
//! Gating: the first commit that writes a parallel relationship of type `T`
//! records `T` in [`crate::manifest::Manifest::parallel_edge_types`] and
//! raises the manifest's `min_reader_version` / `min_writer_version` to
//! [`PARALLEL_EDGES_MIN_FORMAT`]. A 3.5.5 binary (format 2) refuses such a
//! namespace on load with `NewerStorageFormat` instead of serving the
//! reserved property as data. Topology-only read paths (CSR, partner lists,
//! counts) cannot see the multiplicity, so for a flagged type the snapshot
//! routes them through the property path and expands.

use std::collections::BTreeMap;

use namidb_core::Value;

use crate::error::{Error, Result};
use crate::read::EdgeView;

/// Reserved edge-row property carrying the relationships after the first.
pub const PARALLEL_PROPERTY: &str = "__namidb_parallel";

/// `NAMIDB_PARALLEL_EDGES` (default OFF since the 3.6 release review). Off
/// keeps the 3.5.5 write behaviour: a second `CREATE` of `(a)-[:T]->(b)`
/// replaces the first, and the namespace keeps the format the 3.5.5 rollback
/// image opens. `1`/`on` opts in: the first parallel relationship of a type
/// raises the namespace's storage format to 3 for good (a 3.5.5 binary then
/// refuses it). Reads always understand parallel rows already written, and
/// a `CREATE` with the knob off on such a pair replaces only its first
/// relationship (the others are kept).
pub const PARALLEL_EDGES_ENV: &str = "NAMIDB_PARALLEL_EDGES";

/// `NAMIDB_PARALLEL_EDGES_MAX_ROW_BYTES` (default 4 MiB): largest encoded
/// physical row (every relationship of one pair) a write may stage.
pub const PARALLEL_EDGES_MAX_ROW_BYTES_ENV: &str = "NAMIDB_PARALLEL_EDGES_MAX_ROW_BYTES";

/// `NAMIDB_PARALLEL_EDGES_MAX_STAGED_BYTES` (default 128 MiB): most bytes of
/// rewritten parallel rows one uncommitted batch may stage. Every `CREATE`,
/// `SET` or `DELETE` of one relationship of a parallel pair rewrites the
/// whole row and the batch keeps every version until commit (WAL record
/// plus overlay payload, about twice this figure resident), so many
/// relationships between one pair in one statement cost O(n^2) bytes; this
/// turns that into a typed refusal instead of unbounded memory.
pub const PARALLEL_EDGES_MAX_STAGED_BYTES_ENV: &str = "NAMIDB_PARALLEL_EDGES_MAX_STAGED_BYTES";

const DEFAULT_MAX_ROW_BYTES: usize = 4 << 20;
const DEFAULT_MAX_STAGED_BYTES: usize = 128 << 20;

/// `NAMIDB_PARALLEL_EDGES_MAX_PER_PAIR` (default 4096): most relationships of
/// one type one pair of nodes may hold. Every relationship of a pair lives in
/// one row, so this bounds the row a write rewrites.
pub const PARALLEL_EDGES_MAX_ENV: &str = "NAMIDB_PARALLEL_EDGES_MAX_PER_PAIR";

const DEFAULT_MAX_PER_PAIR: usize = 4096;

/// Storage format a namespace needs once it holds a parallel relationship.
pub const PARALLEL_EDGES_MIN_FORMAT: u32 = 3;

/// Whether `CREATE` adds a new relationship next to an existing one of the
/// same type between the same nodes.
pub fn enabled() -> bool {
    matches!(
        std::env::var(PARALLEL_EDGES_ENV)
            .map(|value| value.trim().to_ascii_lowercase())
            .as_deref(),
        Ok("1" | "true" | "on" | "yes")
    )
}

fn env_bytes(name: &str, default: usize) -> usize {
    std::env::var(name)
        .ok()
        .and_then(|raw| raw.trim().parse::<usize>().ok())
        .filter(|cap| *cap >= 1)
        .unwrap_or(default)
}

/// Cap on one encoded parallel row ([`PARALLEL_EDGES_MAX_ROW_BYTES_ENV`]).
pub fn max_row_bytes() -> usize {
    env_bytes(PARALLEL_EDGES_MAX_ROW_BYTES_ENV, DEFAULT_MAX_ROW_BYTES)
}

/// Cap on rewritten parallel-row bytes per batch
/// ([`PARALLEL_EDGES_MAX_STAGED_BYTES_ENV`]).
pub fn max_staged_bytes() -> usize {
    env_bytes(
        PARALLEL_EDGES_MAX_STAGED_BYTES_ENV,
        DEFAULT_MAX_STAGED_BYTES,
    )
}

/// Cap on relationships of one type between one pair of nodes.
pub fn max_per_pair() -> usize {
    std::env::var(PARALLEL_EDGES_MAX_ENV)
        .ok()
        .and_then(|raw| raw.trim().parse::<usize>().ok())
        .filter(|cap| *cap >= 1)
        .unwrap_or(DEFAULT_MAX_PER_PAIR)
}

static CREATES_FIRST: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static CREATES_PARALLEL: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static TOPOLOGY_REROUTES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Count one instance-aware `CREATE` (`parallel`: it joined an existing pair).
pub fn note_create(parallel: bool) {
    let counter = if parallel {
        &CREATES_PARALLEL
    } else {
        &CREATES_FIRST
    };
    // 3.6 c-write (FMW-7): a discarded fork attempt does not count.
    crate::deferred_counters::add(counter, 1);
}

/// Count one topology-only read that took the property path because its
/// edge type holds parallel rows.
pub(crate) fn note_topology_reroute() {
    TOPOLOGY_REROUTES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

/// `(first-of-pair creates checked, parallel creates, topology reroutes)`
/// since process start.
pub fn stats() -> (u64, u64, u64) {
    use std::sync::atomic::Ordering::Relaxed;
    (
        CREATES_FIRST.load(Relaxed),
        CREATES_PARALLEL.load(Relaxed),
        TOPOLOGY_REROUTES.load(Relaxed),
    )
}

/// Whether a user-supplied relationship property name is reserved.
pub fn is_reserved_property(name: &str) -> bool {
    name == PARALLEL_PROPERTY
}

/// Decoded form of one physical edge row.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct ParallelRow {
    /// Ordinal 0, when it is still live.
    pub primary: Option<BTreeMap<String, Value>>,
    /// Ordinals >= 1, ascending.
    pub extra: Vec<(u32, BTreeMap<String, Value>)>,
    /// Next ordinal to hand out (>= 1).
    pub next: u32,
}

impl ParallelRow {
    /// A row holding just the first relationship of a pair.
    pub fn single(properties: BTreeMap<String, Value>) -> Self {
        Self {
            primary: Some(properties),
            extra: Vec::new(),
            next: 1,
        }
    }

    /// Split a stored property map into its relationships.
    pub fn from_properties(mut properties: BTreeMap<String, Value>) -> Result<Self> {
        let Some(reserved) = properties.remove(PARALLEL_PROPERTY) else {
            return Ok(Self::single(properties));
        };
        let Value::Map(meta) = reserved else {
            return Err(Error::invariant("parallel relationship row is not a map"));
        };
        let next = match meta.get("next") {
            Some(Value::I64(n)) if *n >= 1 && *n <= i64::from(u32::MAX) => *n as u32,
            _ => return Err(Error::invariant("parallel relationship row lacks `next`")),
        };
        let primary_alive = !matches!(meta.get("primary"), Some(Value::Bool(false)));
        let mut extra = Vec::new();
        if let Some(Value::List(edges)) = meta.get("edges") {
            for edge in edges {
                let Value::Map(edge) = edge else {
                    return Err(Error::invariant("parallel relationship entry is not a map"));
                };
                let ordinal = match edge.get("ordinal") {
                    Some(Value::I64(n)) if *n >= 1 && *n < i64::from(next) => *n as u32,
                    _ => {
                        return Err(Error::invariant(
                            "parallel relationship entry has an invalid ordinal",
                        ))
                    }
                };
                let props = match edge.get("properties") {
                    Some(Value::Map(props)) => props.clone(),
                    None => BTreeMap::new(),
                    Some(_) => {
                        return Err(Error::invariant(
                            "parallel relationship entry properties are not a map",
                        ))
                    }
                };
                extra.push((ordinal, props));
            }
        }
        extra.sort_by_key(|(ordinal, _)| *ordinal);
        extra.dedup_by_key(|(ordinal, _)| *ordinal);
        Ok(Self {
            primary: primary_alive.then_some(properties),
            extra,
            next,
        })
    }

    /// Live relationships in the row.
    pub fn len(&self) -> usize {
        usize::from(self.primary.is_some()) + self.extra.len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Whether the row needs the reserved property: anything beyond a lone
    /// ordinal-0 relationship, and any row that ever handed out an ordinal
    /// (it keeps `next`, so an id like `T-src->dst#1` is never reused while
    /// the pair has a relationship; FMT-6).
    pub fn is_parallel(&self) -> bool {
        !self.extra.is_empty() || self.primary.is_none() || self.next > 1
    }

    /// Properties of one relationship, if live.
    pub fn get(&self, ordinal: u32) -> Option<&BTreeMap<String, Value>> {
        if ordinal == 0 {
            return self.primary.as_ref();
        }
        self.extra
            .iter()
            .find(|(o, _)| *o == ordinal)
            .map(|(_, props)| props)
    }

    /// Add a relationship; returns its ordinal.
    pub fn push(&mut self, properties: BTreeMap<String, Value>) -> Result<u32> {
        let ordinal = self.next;
        self.next = self
            .next
            .checked_add(1)
            .ok_or_else(|| Error::precondition("relationship ordinal space exhausted"))?;
        self.extra.push((ordinal, properties));
        Ok(ordinal)
    }

    /// Replace one live relationship's properties. `false` when absent.
    pub fn set(&mut self, ordinal: u32, properties: BTreeMap<String, Value>) -> bool {
        if ordinal == 0 {
            if self.primary.is_none() {
                return false;
            }
            self.primary = Some(properties);
            return true;
        }
        match self.extra.iter_mut().find(|(o, _)| *o == ordinal) {
            Some((_, props)) => {
                *props = properties;
                true
            }
            None => false,
        }
    }

    /// Remove one relationship. `false` when it was not live.
    pub fn remove(&mut self, ordinal: u32) -> bool {
        if ordinal == 0 {
            return self.primary.take().is_some();
        }
        let before = self.extra.len();
        self.extra.retain(|(o, _)| *o != ordinal);
        self.extra.len() != before
    }

    /// Stored property map for the row, or `None` when no relationship is
    /// left (the caller writes a tombstone). A lone ordinal-0 relationship
    /// encodes exactly as 3.5.5 did (no reserved property).
    pub fn into_properties(self) -> Option<BTreeMap<String, Value>> {
        if self.is_empty() {
            return None;
        }
        if !self.is_parallel() {
            return self.primary;
        }
        let primary_alive = self.primary.is_some();
        let mut properties = self.primary.unwrap_or_default();
        let edges = self
            .extra
            .into_iter()
            .map(|(ordinal, props)| {
                let mut entry = BTreeMap::new();
                entry.insert("ordinal".to_string(), Value::I64(i64::from(ordinal)));
                entry.insert("properties".to_string(), Value::Map(props));
                Value::Map(entry)
            })
            .collect();
        let mut meta = BTreeMap::new();
        meta.insert("next".to_string(), Value::I64(i64::from(self.next)));
        meta.insert("primary".to_string(), Value::Bool(primary_alive));
        meta.insert("edges".to_string(), Value::List(edges));
        properties.insert(PARALLEL_PROPERTY.to_string(), Value::Map(meta));
        Some(properties)
    }
}

/// Whether a stored property map is a parallel row.
pub fn is_parallel_properties(properties: &BTreeMap<String, Value>) -> bool {
    properties.contains_key(PARALLEL_PROPERTY)
}

/// Append the relationships a stored row holds to `out`. A row without the
/// reserved property is pushed unchanged (ordinal 0). A malformed reserved
/// property is an invariant error rather than a silently wrong answer.
pub fn expand_into(view: EdgeView, out: &mut Vec<EdgeView>) -> Result<()> {
    if !is_parallel_properties(&view.properties) {
        out.push(view);
        return Ok(());
    }
    let EdgeView {
        edge_type,
        src,
        dst,
        properties,
        lsn,
        ordinal: _,
    } = view;
    let row = ParallelRow::from_properties(properties)?;
    if let Some(primary) = row.primary {
        out.push(EdgeView {
            edge_type: edge_type.clone(),
            src,
            dst,
            properties: primary,
            lsn,
            ordinal: 0,
        });
    }
    for (ordinal, properties) in row.extra {
        out.push(EdgeView {
            edge_type: edge_type.clone(),
            src,
            dst,
            properties,
            lsn,
            ordinal,
        });
    }
    Ok(())
}

/// [`expand_into`] over a whole list, in order. Free when no row of the list
/// is parallel.
pub fn expand_views(views: Vec<EdgeView>) -> Result<Vec<EdgeView>> {
    if !views
        .iter()
        .any(|view| is_parallel_properties(&view.properties))
    {
        return Ok(views);
    }
    let mut out = Vec::with_capacity(views.len() + 4);
    for view in views {
        expand_into(view, &mut out)?;
    }
    Ok(out)
}

/// The first live relationship of a stored row (lowest ordinal), with the
/// reserved property stripped. What an "is there a `T` between these two"
/// point lookup returns.
pub fn first_of(view: EdgeView) -> Result<Option<EdgeView>> {
    if !is_parallel_properties(&view.properties) {
        return Ok(Some(view));
    }
    let mut out = Vec::new();
    expand_into(view, &mut out)?;
    Ok(out.into_iter().next())
}

/// Live relationship count of a stored row.
pub fn instance_count(properties: &BTreeMap<String, Value>) -> Result<u64> {
    if !is_parallel_properties(properties) {
        return Ok(1);
    }
    Ok(ParallelRow::from_properties(properties.clone())?.len() as u64)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn props(k: &str, v: i64) -> BTreeMap<String, Value> {
        let mut m = BTreeMap::new();
        m.insert(k.to_string(), Value::I64(v));
        m
    }

    #[test]
    fn single_row_round_trips_without_reserved_property() {
        let row = ParallelRow::single(props("w", 1));
        let stored = row.clone().into_properties().unwrap();
        assert_eq!(stored, props("w", 1));
        assert_eq!(ParallelRow::from_properties(stored).unwrap(), row);
    }

    #[test]
    fn push_remove_and_ordinals_are_never_reused() {
        let mut row = ParallelRow::single(props("w", 1));
        assert_eq!(row.push(props("w", 2)).unwrap(), 1);
        assert_eq!(row.push(props("w", 3)).unwrap(), 2);
        assert!(row.remove(0));
        assert!(!row.remove(0));
        let stored = row.clone().into_properties().unwrap();
        assert!(stored.contains_key(PARALLEL_PROPERTY));
        let mut back = ParallelRow::from_properties(stored).unwrap();
        assert_eq!(back, row);
        assert_eq!(back.len(), 2);
        assert_eq!(back.push(props("w", 4)).unwrap(), 3);
        assert!(back.remove(1) && back.remove(2) && back.remove(3));
        assert!(back.into_properties().is_none());
        // Ordinal 0 left alone keeps `next`.
        let mut row = ParallelRow::single(props("w", 1));
        row.push(props("w", 2)).unwrap();
        assert!(row.remove(1));
        let stored = row.into_properties().unwrap();
        let mut back = ParallelRow::from_properties(stored).unwrap();
        assert_eq!(back.len(), 1);
        assert_eq!(back.push(props("w", 3)).unwrap(), 2);
    }

    #[test]
    fn expand_yields_one_view_per_relationship() {
        let mut row = ParallelRow::single(props("w", 1));
        row.push(props("w", 2)).unwrap();
        let view = EdgeView {
            edge_type: "R".into(),
            src: namidb_core::NodeId::new(),
            dst: namidb_core::NodeId::new(),
            properties: row.into_properties().unwrap(),
            lsn: 7,
            ordinal: 0,
        };
        let out = expand_views(vec![view]).unwrap();
        assert_eq!(out.len(), 2);
        assert_eq!(out[0].ordinal, 0);
        assert_eq!(out[1].ordinal, 1);
        assert_eq!(out[1].properties, props("w", 2));
        assert!(out
            .iter()
            .all(|v| !v.properties.contains_key(PARALLEL_PROPERTY)));
    }
}
