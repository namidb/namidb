//! Multiplicity metadata of parallel relationships (3.6 c-edges, DMS-4).
//!
//! A physical edge row of a type that holds parallel relationships may carry
//! several relationships (see [`crate::parallel_edges`]). Topology-only
//! reads (counts, live pairs, CSR / partner-list expansion) never decode a
//! row's properties, so on their own they see one relationship per row.
//! This module keeps what they need next to each edge SST instead:
//!
//! * every forward and inverse edge SST that holds at least one row carrying
//!   the reserved property gets a small sidecar, attached to its descriptor
//!   as an equality-index entry named [`DESCRIPTOR_PROPERTY`] (so janitor,
//!   backup and restore track it like any other sidecar). Its
//!   `distinct_values` is the number of reserved rows in the SST; its body
//!   lists, sorted by `(src, dst)`, every row whose live relationships are
//!   not just ordinal 0, with the row's LSN and live ordinals;
//! * [`crate::manifest::Manifest::parallel_edge_meta`] names the flagged
//!   types whose SSTs this build maintains: for such a type an SST without
//!   the sidecar holds no reserved row. A type flagged by an older 3.6
//!   build has no entry until compaction has given every one of its SSTs a
//!   sidecar (the backfill) and adopts it.
//!
//! A reader resolves the winning version of a pair (memtable first, then the
//! newest SST version by LSN) and takes the ordinals of the sidecar entry
//! with that exact `(src, dst, lsn)`; a winner with no such entry holds one
//! relationship (ordinal 0). Without usable metadata the reader keeps the
//! 3.6 property-path reroute.
//!
//! When the last reserved row of a type is gone from every SST and no WAL
//! segment that wrote one is still unflushed, the compaction that observes
//! it removes the type from `parallel_edge_types` (and this map): the type
//! is plain again.
//!
//! Knobs: `NAMIDB_PARALLEL_EDGE_META=0` writes no sidecar and reads none
//! (every flagged type takes the property path, as before);
//! `NAMIDB_PARALLEL_EDGES_UNFLAG=0` keeps flags sticky.

use std::collections::{BTreeMap, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use bytes::Bytes;
use namidb_core::Value;
use serde::{Deserialize, Serialize};
use uuid::Uuid;

use crate::error::{Error, Result};
use crate::manifest::{EqualityIndexDescriptor, Manifest, SstDescriptor, SstKind};
use crate::parallel_edges::{ParallelRow, PARALLEL_PROPERTY};
use crate::paths::NamespacePaths;
use crate::sst::edges::writer::EdgeRecord;
use crate::sst::edges::EdgeDirection;

/// `NAMIDB_PARALLEL_EDGE_META` (default on).
pub const PARALLEL_EDGE_META_ENV: &str = "NAMIDB_PARALLEL_EDGE_META";
/// `NAMIDB_PARALLEL_EDGES_UNFLAG` (default on).
pub const PARALLEL_EDGES_UNFLAG_ENV: &str = "NAMIDB_PARALLEL_EDGES_UNFLAG";
/// `NAMIDB_PARALLEL_EDGE_META_CACHE_BYTES` (default 64 MiB): parsed sidecars
/// kept in memory, process-wide.
pub const PARALLEL_EDGE_META_CACHE_ENV: &str = "NAMIDB_PARALLEL_EDGE_META_CACHE_BYTES";

/// `NAMIDB_PARALLEL_EDGE_META_DROP_WHEN_OFF` (default on, 3.6 cf-edges).
pub const PARALLEL_EDGE_META_DROP_WHEN_OFF_ENV: &str = "NAMIDB_PARALLEL_EDGE_META_DROP_WHEN_OFF";

/// Reserved equality-descriptor name of the sidecar.
pub const DESCRIPTOR_PROPERTY: &str = "__namidb_par";

const MAGIC: &[u8; 8] = b"NPARMET1";
const DEFAULT_CACHE_BYTES: usize = 64 << 20;

pub fn enabled() -> bool {
    !crate::background::env_flag_off(PARALLEL_EDGE_META_ENV)
}

fn unflag_enabled() -> bool {
    !crate::background::env_flag_off(PARALLEL_EDGES_UNFLAG_ENV)
}

/// Whether an equality descriptor name is this module's sidecar.
pub fn is_descriptor_property(name: &str) -> bool {
    name == DESCRIPTOR_PROPERTY
}

/// Per flagged type: this build maintains its SSTs' sidecars.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ParallelEdgeMeta {
    /// WAL segment of the last commit that staged a reserved row of the
    /// type; the type cannot be unflagged while that segment is unflushed.
    #[serde(default)]
    pub last_seq: u64,
}

static SIDECARS_WRITTEN: AtomicU64 = AtomicU64::new(0);
static META_ANSWERS: AtomicU64 = AtomicU64::new(0);
static META_FALLBACKS: AtomicU64 = AtomicU64::new(0);
static TYPES_UNFLAGGED: AtomicU64 = AtomicU64::new(0);
static TYPES_ADOPTED: AtomicU64 = AtomicU64::new(0);
static PAIRS_RESOLVED: AtomicU64 = AtomicU64::new(0);
static FEATURE_ORPHANS_ADOPTED: AtomicU64 = AtomicU64::new(0);
static CLAIMS_DROPPED: AtomicU64 = AtomicU64::new(0);
static NARROW_FALLBACKS: AtomicU64 = AtomicU64::new(0);

/// Process-wide counters of this module.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ParallelMetaStats {
    /// Sidecars written by flushes and compactions.
    pub sidecars_written: u64,
    /// Topology reads of flagged types answered from the metadata.
    pub meta_answers: u64,
    /// Topology reads of flagged types that fell back to the property path
    /// (metadata missing, disabled or unreadable).
    pub meta_fallbacks: u64,
    /// Types returned to the plain representation.
    pub types_unflagged: u64,
    /// Types flagged by an older build adopted after the backfill.
    pub types_adopted: u64,
    /// Candidate pairs whose winning version was resolved.
    pub pairs_resolved: u64,
    /// Interrupted commits (manifest body without pointer) adopted at claim
    /// whose body raised the namespace's feature format (FMT-7).
    pub feature_orphans_adopted: u64,
    /// 3.6 cf-edges: maintenance claims dropped by a manifest written with
    /// `NAMIDB_PARALLEL_EDGE_META=0` (PE-2).
    pub claims_dropped: u64,
    /// 3.6 cf-edges: single-pair / single-node reads that took the property
    /// path because the type's sidecars are not cached and too large to
    /// fetch for one read (PE-3).
    pub narrow_fallbacks: u64,
}

pub fn stats() -> ParallelMetaStats {
    ParallelMetaStats {
        sidecars_written: SIDECARS_WRITTEN.load(Ordering::Relaxed),
        meta_answers: META_ANSWERS.load(Ordering::Relaxed),
        meta_fallbacks: META_FALLBACKS.load(Ordering::Relaxed),
        types_unflagged: TYPES_UNFLAGGED.load(Ordering::Relaxed),
        types_adopted: TYPES_ADOPTED.load(Ordering::Relaxed),
        pairs_resolved: PAIRS_RESOLVED.load(Ordering::Relaxed),
        feature_orphans_adopted: FEATURE_ORPHANS_ADOPTED.load(Ordering::Relaxed),
        claims_dropped: CLAIMS_DROPPED.load(Ordering::Relaxed),
        narrow_fallbacks: NARROW_FALLBACKS.load(Ordering::Relaxed),
    }
}

/// An orphan manifest body (`orphan`, the interrupted commit on top of
/// `base`) was adopted. When it raised the feature format (its commit wrote
/// the namespace's first parallel relationship), say so: an older release
/// refuses the namespace from here on, as it would have after the commit.
pub(crate) fn note_orphan_adopted(base: &Manifest, orphan: &Manifest) {
    let before = crate::format::required_feature_format(base);
    let after = crate::format::required_feature_format(orphan);
    if after > before {
        FEATURE_ORPHANS_ADOPTED.fetch_add(1, Ordering::Relaxed);
        tracing::warn!(
            version = orphan.version,
            format = after,
            parallel_edge_types = orphan.parallel_edge_types.len(),
            "adopted interrupted commit raised the storage feature format"
        );
    }
}

pub(crate) fn note_answer() {
    META_ANSWERS.fetch_add(1, Ordering::Relaxed);
}

pub(crate) fn note_fallback() {
    META_FALLBACKS.fetch_add(1, Ordering::Relaxed);
}

pub(crate) fn note_narrow_fallback() {
    NARROW_FALLBACKS.fetch_add(1, Ordering::Relaxed);
}

pub(crate) fn note_resolved(pairs: usize) {
    PAIRS_RESOLVED.fetch_add(pairs as u64, Ordering::Relaxed);
}

/// The sidecar descriptor of `desc`, if it carries one.
pub fn descriptor(desc: &SstDescriptor) -> Option<&EqualityIndexDescriptor> {
    desc.equality_property_indices
        .iter()
        .find(|index| is_descriptor_property(&index.property))
}

/// Whether `bytes` (a JSON edge payload or overflow object) may hold the
/// reserved property: a cheap filter before any decode.
pub(crate) fn may_hold_reserved(bytes: &[u8]) -> bool {
    let needle = PARALLEL_PROPERTY.as_bytes();
    bytes.windows(needle.len()).any(|window| window == needle)
}

/// Live ordinals of a stored property map: `None` for a row without the
/// reserved property (one relationship, ordinal 0).
pub(crate) fn live_ordinals(properties: BTreeMap<String, Value>) -> Result<Option<Vec<u32>>> {
    if !crate::parallel_edges::is_parallel_properties(&properties) {
        return Ok(None);
    }
    let row = ParallelRow::from_properties(properties)?;
    let mut out = Vec::with_capacity(row.len());
    if row.primary.is_some() {
        out.push(0);
    }
    out.extend(row.extra.iter().map(|(ordinal, _)| *ordinal));
    Ok(Some(out))
}

// ── Manifest bookkeeping ────────────────────────────────────────────────

/// `edge_type` was just added to `parallel_edge_types` by this build.
pub(crate) fn note_flagged(manifest: &mut Manifest, edge_type: &str) {
    if enabled() {
        manifest
            .parallel_edge_meta
            .entry(edge_type.to_string())
            .or_default();
    }
}

/// 3.6 cf-edges (PE-2): with the knob off this process writes SSTs without
/// sidecars, so every manifest it writes stops claiming maintenance
/// (`parallel_edge_meta` is cleared). A maintained type's SST without a
/// sidecar is trusted to hold no reserved row; once the knob is back on the
/// types go through the backfill again before they are trusted (or
/// unflagged). `NAMIDB_PARALLEL_EDGE_META_DROP_WHEN_OFF=0` keeps the
/// entries (the earlier behaviour).
pub(crate) fn drop_claims_when_disabled(next: &mut Manifest) {
    if next.parallel_edge_meta.is_empty()
        || enabled()
        || crate::background::env_flag_off(PARALLEL_EDGE_META_DROP_WHEN_OFF_ENV)
    {
        return;
    }
    CLAIMS_DROPPED.fetch_add(next.parallel_edge_meta.len() as u64, Ordering::Relaxed);
    next.parallel_edge_meta.clear();
}

/// A commit at WAL segment `seq` staged reserved rows of `types`.
pub(crate) fn note_commit<'a>(
    manifest: &mut Manifest,
    types: impl IntoIterator<Item = &'a String>,
    seq: u64,
) {
    for edge_type in types {
        if let Some(meta) = manifest.parallel_edge_meta.get_mut(edge_type) {
            meta.last_seq = meta.last_seq.max(seq);
        }
    }
}

/// 3.6 cf-writes (WP-3): `NAMIDB_REPLICA_CARRY_TOLERATES_PARALLEL_SEQ`
/// (default on): a replica keeps its carried caches across a commit that
/// only moved a maintained type's `last_seq` (every commit that writes a
/// parallel relationship does); readers use only which types are
/// maintained. `0` compares the whole map (3.6 pre-fix).
pub(crate) fn same_maintained_types(
    a: &BTreeMap<String, ParallelEdgeMeta>,
    b: &BTreeMap<String, ParallelEdgeMeta>,
) -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    let tolerant = *ON.get_or_init(|| {
        !crate::background::env_flag_off("NAMIDB_REPLICA_CARRY_TOLERATES_PARALLEL_SEQ")
    });
    if tolerant {
        a.keys().eq(b.keys())
    } else {
        a == b
    }
}

fn type_ssts<'a>(
    manifest: &'a Manifest,
    edge_type: &'a str,
) -> impl Iterator<Item = &'a SstDescriptor> {
    manifest.ssts.iter().filter(move |desc| {
        matches!(desc.kind, SstKind::EdgesFwd | SstKind::EdgesInv) && desc.scope == edge_type
    })
}

/// Flagged types whose SSTs still need the sidecar backfill (flagged by an
/// older build, not adopted yet).
pub(crate) fn backfill_types(manifest: &Manifest) -> std::collections::BTreeSet<String> {
    if !enabled() {
        return Default::default();
    }
    manifest
        .parallel_edge_types
        .iter()
        .filter(|edge_type| !manifest.parallel_edge_meta.contains_key(*edge_type))
        .cloned()
        .collect()
}

/// Whether an edge bucket of `edge_type` must be rewritten to give its SSTs
/// the sidecar (the compaction backfill trigger).
pub(crate) fn needs_backfill(manifest: &Manifest, sources: &[&SstDescriptor]) -> bool {
    let Some(first) = sources.first() else {
        return false;
    };
    enabled()
        && manifest.has_parallel_edges(&first.scope)
        && !manifest.parallel_edge_meta.contains_key(&first.scope)
        && sources.iter().any(|desc| descriptor(desc).is_none())
}

/// After a compaction replaced SSTs in `next`: adopt the flagged types every
/// SST of which now carries the sidecar, and return to plain every adopted
/// type no SST of which holds a reserved row any more, once no unflushed
/// WAL segment can hold one. Returns the types unflagged.
pub(crate) fn settle_after_compaction(next: &mut Manifest) -> Vec<String> {
    if !enabled() {
        return Vec::new();
    }
    let mut unflagged = Vec::new();
    for edge_type in next.parallel_edge_types.clone() {
        if !next.parallel_edge_meta.contains_key(&edge_type) {
            if type_ssts(next, &edge_type).all(|desc| descriptor(desc).is_some()) {
                // Rows still only in the WAL were written by whatever build
                // wrote them; wait for every segment present now.
                let last_seq = next.wal_segments.iter().map(|s| s.seq).max().unwrap_or(0);
                next.parallel_edge_meta
                    .insert(edge_type.clone(), ParallelEdgeMeta { last_seq });
                TYPES_ADOPTED.fetch_add(1, Ordering::Relaxed);
                tracing::info!(edge_type = %edge_type, "parallel relationship metadata adopted");
            } else {
                continue;
            }
        }
        if !unflag_enabled() {
            continue;
        }
        let last_seq = next.parallel_edge_meta[&edge_type].last_seq;
        let clean = type_ssts(next, &edge_type)
            .all(|desc| descriptor(desc).is_none_or(|index| index.distinct_values == 0));
        let wal_clear = !next
            .wal_segments
            .iter()
            .any(|segment| segment.seq <= last_seq);
        if clean && wal_clear {
            next.parallel_edge_types.retain(|t| *t != edge_type);
            next.parallel_edge_meta.remove(&edge_type);
            TYPES_UNFLAGGED.fetch_add(1, Ordering::Relaxed);
            tracing::info!(edge_type = %edge_type, "relationship type holds no parallel rows any more");
            unflagged.push(edge_type);
        }
    }
    unflagged
}

// ── Sidecar writer ──────────────────────────────────────────────────────

/// Streaming harvester of one edge SST's sidecar, fed the records the SST
/// keeps (in any order).
#[derive(Debug)]
pub(crate) struct ParallelMetaCollector {
    declared: Vec<String>,
    direction: EdgeDirection,
    /// Write a sidecar even with no reserved row (the backfill).
    force: bool,
    reserved_rows: u64,
    entries: Vec<Entry>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Entry {
    pub(crate) src: [u8; 16],
    pub(crate) dst: [u8; 16],
    pub(crate) lsn: u64,
    pub(crate) ordinals: Box<[u32]>,
}

impl ParallelMetaCollector {
    /// `None` with the knob off.
    pub(crate) fn new(declared: &[String], direction: EdgeDirection, force: bool) -> Option<Self> {
        enabled().then(|| Self {
            declared: declared.to_vec(),
            direction,
            force,
            reserved_rows: 0,
            entries: Vec::new(),
        })
    }

    pub(crate) fn observe(&mut self, record: &EdgeRecord) -> Result<()> {
        if record.tombstone {
            return Ok(());
        }
        let in_overflow = record
            .overflow_json
            .as_deref()
            .is_some_and(|json| may_hold_reserved(json.as_bytes()));
        let in_declared = self.declared.iter().any(|name| name == PARALLEL_PROPERTY);
        if !in_overflow && !in_declared {
            return Ok(());
        }
        let mut properties: BTreeMap<String, Value> = match &record.overflow_json {
            Some(json) => crate::flush::json_from_str_deep(json)?,
            None => BTreeMap::new(),
        };
        for (name, encoded) in self.declared.iter().zip(&record.declared_properties) {
            if let Some(encoded) = encoded {
                properties.insert(name.clone(), crate::flush::json_from_str_deep(encoded)?);
            }
        }
        let Some(ordinals) = live_ordinals(properties)? else {
            return Ok(());
        };
        self.reserved_rows += 1;
        if ordinals.as_slice() != [0] {
            let (src, dst) = match self.direction {
                EdgeDirection::Forward => (record.key_id, record.partner_id),
                EdgeDirection::Inverse => (record.partner_id, record.key_id),
            };
            self.entries.push(Entry {
                src,
                dst,
                lsn: record.lsn,
                ordinals: ordinals.into_boxed_slice(),
            });
        }
        Ok(())
    }

    /// The descriptor and body, or `None` when the SST needs no sidecar.
    pub(crate) fn finish(
        mut self,
        paths: &NamespacePaths,
        level: u32,
        sst_id: &Uuid,
        edge_type: &str,
    ) -> Option<(EqualityIndexDescriptor, object_store::path::Path, Bytes)> {
        if self.reserved_rows == 0 && !self.force {
            return None;
        }
        self.entries.sort_by_key(|e| (e.src, e.dst, e.lsn));
        let body = encode(self.reserved_rows, &self.entries);
        let file_name = format!(
            "{}-{}-{}.parmeta",
            crate::flush::uuid_path_id(sst_id),
            self.direction.path_tag(),
            edge_type,
        );
        let path = paths.sst_object(level, &file_name);
        let descriptor = EqualityIndexDescriptor {
            property: DESCRIPTOR_PROPERTY.to_string(),
            path: crate::flush::relative_sst_path(level, &file_name),
            size_bytes: body.len() as u64,
            distinct_values: self.reserved_rows,
            key_encoding: Default::default(),
            mixed_type_complete: true,
            numeric_complete: true,
            format: Default::default(),
            paged: None,
            // Not a property posting list: nothing may try to page it.
            paged_build_unsupported: true,
        };
        SIDECARS_WRITTEN.fetch_add(1, Ordering::Relaxed);
        Some((descriptor, path, body))
    }
}

fn encode(reserved_rows: u64, entries: &[Entry]) -> Bytes {
    let mut out = Vec::with_capacity(32 + entries.len() * 48);
    out.extend_from_slice(MAGIC);
    out.extend_from_slice(&reserved_rows.to_le_bytes());
    out.extend_from_slice(&(entries.len() as u64).to_le_bytes());
    for entry in entries {
        out.extend_from_slice(&entry.src);
        out.extend_from_slice(&entry.dst);
        out.extend_from_slice(&entry.lsn.to_le_bytes());
        out.extend_from_slice(&(entry.ordinals.len() as u32).to_le_bytes());
        for ordinal in entry.ordinals.iter() {
            out.extend_from_slice(&ordinal.to_le_bytes());
        }
    }
    let checksum = xxhash_rust::xxh3::xxh3_64(&out);
    out.extend_from_slice(&checksum.to_le_bytes());
    Bytes::from(out)
}

// ── Sidecar reader ──────────────────────────────────────────────────────

/// One parsed sidecar.
#[derive(Debug, Default)]
pub(crate) struct ParTable {
    // Read by the unit tests (the header's reserved-row count).
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) reserved_rows: u64,
    pub(crate) entries: Vec<Entry>,
}

impl ParTable {
    pub(crate) fn decode(path: &str, bytes: &[u8]) -> Result<Self> {
        let corrupt = |detail: &str| Error::Corrupted {
            path: path.to_string(),
            detail: format!("parallel relationship metadata: {detail}"),
        };
        if bytes.len() < 32 || &bytes[..8] != MAGIC {
            return Err(corrupt("bad header"));
        }
        let (payload, tail) = bytes.split_at(bytes.len() - 8);
        let checksum = u64::from_le_bytes(tail.try_into().expect("8 bytes"));
        if xxhash_rust::xxh3::xxh3_64(payload) != checksum {
            return Err(corrupt("checksum mismatch"));
        }
        let u64_at = |at: usize| -> Result<u64> {
            payload
                .get(at..at + 8)
                .map(|raw| u64::from_le_bytes(raw.try_into().expect("8 bytes")))
                .ok_or_else(|| corrupt("truncated"))
        };
        let reserved_rows = u64_at(8)?;
        let count = usize::try_from(u64_at(16)?).map_err(|_| corrupt("entry count"))?;
        let mut at = 24;
        let mut entries = Vec::with_capacity(count.min(payload.len() / 44));
        for _ in 0..count {
            let head = payload
                .get(at..at + 44)
                .ok_or_else(|| corrupt("truncated"))?;
            let src: [u8; 16] = head[..16].try_into().expect("16 bytes");
            let dst: [u8; 16] = head[16..32].try_into().expect("16 bytes");
            let lsn = u64::from_le_bytes(head[32..40].try_into().expect("8 bytes"));
            let n = u32::from_le_bytes(head[40..44].try_into().expect("4 bytes")) as usize;
            at += 44;
            let raw = payload
                .get(at..at + n * 4)
                .ok_or_else(|| corrupt("truncated"))?;
            at += n * 4;
            let ordinals: Box<[u32]> = raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|chunk| u32::from_le_bytes(*chunk))
                .collect();
            entries.push(Entry {
                src,
                dst,
                lsn,
                ordinals,
            });
        }
        if at != payload.len() {
            return Err(corrupt("trailing bytes"));
        }
        Ok(Self {
            reserved_rows,
            entries,
        })
    }

    /// The entry of `(src, dst)` written at `lsn`.
    pub(crate) fn find(&self, src: &[u8; 16], dst: &[u8; 16], lsn: u64) -> Option<&Entry> {
        let key = (*src, *dst, lsn);
        self.entries
            .binary_search_by(|entry| (entry.src, entry.dst, entry.lsn).cmp(&key))
            .ok()
            .map(|at| &self.entries[at])
    }

    /// Whether any entry names `(src, dst)`.
    pub(crate) fn names_pair(&self, src: &[u8; 16], dst: &[u8; 16]) -> bool {
        let at = self
            .entries
            .partition_point(|entry| (entry.src, entry.dst) < (*src, *dst));
        self.entries
            .get(at)
            .is_some_and(|entry| entry.src == *src && entry.dst == *dst)
    }

    pub(crate) fn approx_bytes(&self) -> usize {
        64 + self
            .entries
            .iter()
            .map(|entry| 64 + entry.ordinals.len() * 4)
            .sum::<usize>()
    }
}

struct TableCache {
    tables: BTreeMap<String, Arc<ParTable>>,
    order: VecDeque<String>,
    bytes: usize,
}

fn cache() -> &'static Mutex<TableCache> {
    static CACHE: OnceLock<Mutex<TableCache>> = OnceLock::new();
    CACHE.get_or_init(|| {
        Mutex::new(TableCache {
            tables: BTreeMap::new(),
            order: VecDeque::new(),
            bytes: 0,
        })
    })
}

/// `(budget, resident)` bytes of the parsed-sidecar cache, for the per-tier
/// cache metrics ([`crate::cache_tiers`]).
pub fn cache_bytes() -> (usize, usize) {
    let resident = cache()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .bytes;
    (cache_budget(), resident)
}

fn cache_budget() -> usize {
    std::env::var(PARALLEL_EDGE_META_CACHE_ENV)
        .ok()
        .and_then(|raw| raw.trim().parse::<usize>().ok())
        .unwrap_or(DEFAULT_CACHE_BYTES)
}

/// A parsed sidecar from the process-wide cache (sidecar objects are
/// immutable, so the absolute path is the identity).
pub(crate) fn cached_table(absolute: &str) -> Option<Arc<ParTable>> {
    cache().lock().unwrap().tables.get(absolute).cloned()
}

/// 3.6 gate r4 (v4-guard-mem): drop every parsed sidecar, from the memory
/// governor's reclaim ([`crate::clear_shared_caches`]). The tables are
/// reconstructible (re-read from their immutable objects on the next use),
/// and this cache sits outside the cache budget, so without this a process
/// under pressure kept up to its 64 MiB. `NAMIDB_PARALLEL_EDGE_META_RECLAIM=0`
/// keeps them across a reclaim (3.6.0-rc4). Returns the bytes released.
pub(crate) fn clear_cache_for_reclaim() -> usize {
    if crate::background::env_flag_off("NAMIDB_PARALLEL_EDGE_META_RECLAIM") {
        return 0;
    }
    let mut cache = cache()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let freed = cache.bytes;
    cache.tables.clear();
    cache.order.clear();
    cache.bytes = 0;
    freed
}

/// Bytes the parsed-sidecar cache holds now.
#[doc(hidden)]
pub fn cached_bytes() -> usize {
    cache()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .bytes
}

pub(crate) fn remember_table(absolute: &str, table: Arc<ParTable>) {
    let budget = cache_budget();
    let size = table.approx_bytes();
    if size > budget {
        return;
    }
    let mut cache = cache().lock().unwrap();
    if cache.tables.contains_key(absolute) {
        return;
    }
    while cache.bytes + size > budget {
        let Some(oldest) = cache.order.pop_front() else {
            break;
        };
        if let Some(evicted) = cache.tables.remove(&oldest) {
            cache.bytes = cache.bytes.saturating_sub(evicted.approx_bytes());
        }
    }
    cache.bytes += size;
    cache.order.push_back(absolute.to_string());
    cache.tables.insert(absolute.to_string(), table);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn record(src: u8, dst: u8, lsn: u64, properties: BTreeMap<String, Value>) -> EdgeRecord {
        EdgeRecord {
            key_id: [src; 16],
            partner_id: [dst; 16],
            lsn,
            tombstone: false,
            declared_properties: Vec::new(),
            overflow_json: if properties.is_empty() {
                None
            } else {
                Some(serde_json::to_string(&properties).unwrap())
            },
        }
    }

    fn parallel(n: usize) -> BTreeMap<String, Value> {
        let mut row = ParallelRow::single(BTreeMap::new());
        for _ in 1..n {
            row.push(BTreeMap::new()).unwrap();
        }
        row.into_properties().unwrap()
    }

    #[test]
    fn collector_round_trips_entries_and_reserved_rows() {
        let mut collector = ParallelMetaCollector::new(&[], EdgeDirection::Forward, false).unwrap();
        collector
            .observe(&record(1, 2, 5, BTreeMap::new()))
            .unwrap();
        collector.observe(&record(1, 3, 6, parallel(3))).unwrap();
        // A row that handed out an ordinal but holds only ordinal 0 again
        // is reserved (FMT-6) but not an entry.
        let mut single = ParallelRow::single(BTreeMap::new());
        let ordinal = single.push(BTreeMap::new()).unwrap();
        assert!(single.remove(ordinal));
        collector
            .observe(&record(2, 1, 7, single.into_properties().unwrap()))
            .unwrap();
        let paths =
            NamespacePaths::new("tenants", namidb_core::id::NamespaceId::new("ns").unwrap());
        let (desc, _path, body) = collector
            .finish(&paths, 0, &Uuid::nil(), "R")
            .expect("reserved rows need a sidecar");
        assert_eq!(desc.distinct_values, 2);
        let table = ParTable::decode("t", &body).unwrap();
        assert_eq!(table.reserved_rows, 2);
        assert_eq!(table.entries.len(), 1);
        assert_eq!(
            &*table.find(&[1; 16], &[3; 16], 6).unwrap().ordinals,
            &[0, 1, 2]
        );
        assert!(table.find(&[1; 16], &[3; 16], 5).is_none());
        assert!(table.names_pair(&[1; 16], &[3; 16]));
        assert!(!table.names_pair(&[1; 16], &[2; 16]));
    }

    #[test]
    fn plain_sst_gets_no_sidecar_unless_forced() {
        let mut collector = ParallelMetaCollector::new(&[], EdgeDirection::Inverse, false).unwrap();
        collector
            .observe(&record(1, 2, 5, BTreeMap::new()))
            .unwrap();
        let paths =
            NamespacePaths::new("tenants", namidb_core::id::NamespaceId::new("ns").unwrap());
        assert!(collector.finish(&paths, 0, &Uuid::nil(), "R").is_none());
        let forced = ParallelMetaCollector::new(&[], EdgeDirection::Inverse, true).unwrap();
        let (desc, _, body) = forced.finish(&paths, 0, &Uuid::nil(), "R").unwrap();
        assert_eq!(desc.distinct_values, 0);
        assert_eq!(ParTable::decode("t", &body).unwrap().entries.len(), 0);
    }

    #[test]
    fn inverse_entries_are_keyed_by_src_dst() {
        let mut collector = ParallelMetaCollector::new(&[], EdgeDirection::Inverse, false).unwrap();
        // Inverse record: key = dst (9), partner = src (4).
        collector.observe(&record(9, 4, 3, parallel(2))).unwrap();
        let paths =
            NamespacePaths::new("tenants", namidb_core::id::NamespaceId::new("ns").unwrap());
        let (_, _, body) = collector.finish(&paths, 0, &Uuid::nil(), "R").unwrap();
        let table = ParTable::decode("t", &body).unwrap();
        assert!(table.find(&[4; 16], &[9; 16], 3).is_some());
    }

    /// 3.6 gate r4: a governor reclaim empties the parsed-sidecar cache.
    #[test]
    fn reclaim_empties_the_table_cache() {
        let table = Arc::new(ParTable {
            reserved_rows: 0,
            entries: Vec::new(),
        });
        remember_table("r4-reclaim/one", table.clone());
        assert!(cached_table("r4-reclaim/one").is_some());
        assert!(cached_bytes() >= table.approx_bytes());
        clear_cache_for_reclaim();
        assert!(cached_table("r4-reclaim/one").is_none());
        assert_eq!(cached_bytes(), 0);
    }

    #[test]
    fn corrupt_body_is_refused() {
        let body = encode(1, &[]);
        let mut bad = body.to_vec();
        bad[9] ^= 1;
        assert!(ParTable::decode("t", &bad).is_err());
        assert!(ParTable::decode("t", &body[..10]).is_err());
    }
}
